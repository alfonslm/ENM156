"""
What a model with more microphones sees: microphone 0's frames exactly as
denoiser/pipeline.py makes them for a normal model, then for each other
microphone

  its short log1p magnitudes (the levels differ a little), and
  the cosine and sine of its phase relative to microphone 0's, per bin: how
  much later the sound arrived, which is where the direction is

With twomic.loop the model's own last output frame comes at the end: its
compressed spectrum and its log1p magnitudes, like microphone 0's.

The output is the normal model's, for microphone 0, so the project's targets,
loss and synthesis are used unchanged. Waveforms are (..., mics, samples), with
the microphones of twomic.mics in that order.
"""
import random

import torch
import torch.nn.functional as F

from denoiser import pipeline
from denoiser.features import analysis, compress, from_frames, magnitude, synthesis, to_frames
from denoiser.nets import TCN


def n_inputs(cfg):
    others = len(cfg["twomic"]["mics"]) - 1 + bool(cfg["twomic"]["loop"])
    return pipeline.io_sizes(cfg)[0] + 3 * pipeline.n_freq(cfg) * others


def other_mic_frames(spec, reference):
    """Two (..., F, T) spectra -> (..., T, 3F). A bin with no sound gives zeros."""
    cross = spec * reference.conj()
    turn = cross / cross.abs().clamp(min=1e-12)
    return torch.cat([torch.log1p(spec.abs()), turn.real, turn.imag], dim=-2).transpose(-1, -2)


def features(wavs, cfg):
    """Microphone 0's short spectrum (..., F, T) and the input frames (..., T, n_inputs), the loop's not included."""
    spec, x = pipeline.features(wavs[..., 0, :], cfg)
    others = [other_mic_frames(analysis(wavs[..., m, :], cfg["stft"]["n_fft"], cfg["stft"]), spec)
              for m in range(1, len(cfg["twomic"]["mics"]))]
    return spec, torch.cat([x, *others], dim=-1)


def own_frames(spec, cfg):
    """The model's output spectrum (..., F, T) as it hears it, (..., T, 3F)."""
    return torch.cat([to_frames(compress(spec, cfg["model"]["compress"])),
                      torch.log1p(spec.abs()).transpose(-1, -2)], dim=-1)


def passes(model, x, spec, cfg, count):
    """The loop for training: the whole clip `count` times, each time with the
    output of the time before, one frame later (silence the first time). Only
    the last one is learned from. -> (output frames, all input frames)"""
    heard = x.new_zeros(*x.shape[:-1], 3 * pipeline.n_freq(cfg))
    for left in reversed(range(count)):
        full = torch.cat([x, heard], dim=-1)
        if not left:
            return model(full), full
        with torch.no_grad():
            out = pipeline.output_spec(model(full), full, spec, cfg)
            heard = F.pad(own_frames(out, cfg), (0, 0, 1, 0))[..., :-1, :]


def frame_by_frame(model, x, spec, cfg):
    """The loop as it runs live. -> (output frames, all input frames)"""
    step = Stepper(model)
    heard, preds, inputs = x.new_zeros(*x.shape[:-2], 1, 3 * pipeline.n_freq(cfg)), [], []
    for t in range(x.shape[-2]):
        inputs.append(torch.cat([x[..., t:t + 1, :], heard], dim=-1))
        preds.append(step(inputs[-1]))
        heard = own_frames(pipeline.output_spec(preds[-1], inputs[-1], spec[..., t:t + 1], cfg), cfg)
    return torch.cat(preds, dim=-2), torch.cat(inputs, dim=-2)


class Stepper:
    """Runs a network one frame (..., 1, n_in) at a time, after silence. A TCN
    block keeps the frames its convolution looks back on."""

    def __init__(self, model):
        self.model, self.tcn, self.past = model, isinstance(model, TCN), None
        if not self.tcn and model.context > 1:
            raise SystemExit(f"twomic.loop can't run a {type(model).__name__} frame by frame")

    def __call__(self, x):
        if not self.tcn:
            return self.model(x)
        net, h = self.model, self.model.inp(x.reshape(-1, 1, x.shape[-1]).transpose(1, 2))
        if self.past is None:
            # what whole clips start with: each block's input during silence before the recording
            quiet = net.inp(h.new_zeros(len(h), x.shape[-1], net.context))
            self.past = []
            for block in net.blocks:
                self.past.append(quiet[..., -block.trim:])
                quiet = block(quiet)
        for i, block in enumerate(net.blocks):
            window = torch.cat([self.past[i], h], dim=-1)
            self.past[i], h = window[..., 1:], block(window)
        y = net.out_act(net.out(F.relu(net.norm(h)))).transpose(1, 2)
        return y.reshape(*x.shape[:-1], y.shape[-1])


def late_size(cfg):
    """How many numbers per frame the late network gives."""
    own = cfg["twomic"]
    return 2 * (2 * own["late_bins"]) ** 2 * own["late_taps"] if own["late_taps"] else pipeline.io_sizes(cfg)[1]


def low_past(heard, first, cfg):
    """(..., T, n): the low bins of the last twomic.late_taps frames, of the sound heard and of the first output."""
    taps, bins = cfg["twomic"]["late_taps"], cfg["twomic"]["late_bins"]
    low = torch.cat([to_frames(s[..., :bins, :]) for s in (heard, first)], dim=-1)  # (..., T, 4 bins)
    return torch.stack([F.pad(low, (0, 0, k, 0))[..., :low.shape[-2], :] for k in range(taps)], dim=-2).flatten(-2)


def mixed(weights, heard, first, cfg):
    """The late output of twomic.late_taps, (..., F, T): each low bin's real and
    imaginary part is a weighted sum of all in low_past. The weights (..., T, late_size) are the network's."""
    bins = cfg["twomic"]["late_bins"]
    out = torch.einsum("...ti,...toi->...to", low_past(heard, first, cfg), weights.unflatten(-1, (2 * bins, -1)))
    return F.pad(from_frames(out), (0, 0, 0, heard.shape[-2] - bins))


def add_late(pred, x, spec, cfg):
    """model.TwoOutputs' output -> the spectra (..., F, T) of both outputs, to be added.
    The late one was made from the frame twomic.late_frames ago and works on that
    frame's spectrum (and with late_taps on those before it), so adding them here is the
    same as playing the second sound that much later. It isn't compressed: near silence,
    where the late output starts, a compressed one would hardly learn."""
    first, late = pred.split([pipeline.io_sizes(cfg)[1], late_size(cfg)], dim=-1)
    shift = cfg["twomic"]["late_frames"]
    first = pipeline.output_spec(first, x, spec, cfg)
    heard, before = (F.pad(s, (shift, 0))[..., :spec.shape[-1]] for s in (spec, first))
    if cfg["twomic"]["late_taps"]:
        return first, mixed(late, heard, before.detach(), cfg)
    return first, from_frames(pipeline.bound_mask(late, cfg["model"]["mask_bound"])) * heard


def sum_loss(out, target, cfg):
    """pipeline.loss_fn for a finished spectrum: only the sum is judged."""
    est = to_frames(out * (out.real ** 2 + out.imag ** 2 + 1e-8) ** ((cfg["model"]["compress"] - 1) / 2))
    w = cfg["model"]["mag_weight"]
    return (1 - w) * F.mse_loss(est, target) + w * F.mse_loss(magnitude(est), magnitude(target))


def run_model(model, wavs, cfg):
    """Noisy (..., mics, samples) -> microphone 0 denoised (..., samples), and
    the model's output and input frames, for the frame loss. With
    twomic.late_channels the finished spectrum instead of the output frames."""
    spec, x = features(wavs, cfg)
    if cfg["twomic"]["late_channels"]:
        out = sum(add_late(model(x), x, spec, cfg))
        return synthesis(out, cfg["stft"], wavs.shape[-1]), out, x
    if not cfg["twomic"]["loop"]:
        pred = model(x)
    elif model.training:
        pred, x = passes(model, x, spec, cfg, random.randint(1, cfg["twomic"]["loop_passes"]))
    else:
        pred, x = frame_by_frame(model, x, spec, cfg)
    return synthesis(pipeline.output_spec(pred, x, spec, cfg), cfg["stft"], wavs.shape[-1]), pred, x


def enhance(model, wavs, cfg):
    return run_model(model, wavs, cfg)[0]
