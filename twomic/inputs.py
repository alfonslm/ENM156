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

import numpy as np
import torch
import torch.nn.functional as F

from denoiser import pipeline
from denoiser.features import analysis, compress, synthesis, to_frames
from denoiser.nets import TCN

from .hum import remove_hum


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


def run_model(model, wavs, cfg):
    """Noisy (..., mics, samples) -> microphone 0 denoised (..., samples), and
    the model's output and input frames, for the frame loss."""
    spec, x = features(wavs, cfg)
    if not cfg["twomic"]["loop"]:
        pred = model(x)
    elif model.training:
        pred, x = passes(model, x, spec, cfg, random.randint(1, cfg["twomic"]["loop_passes"]))
    else:
        pred, x = frame_by_frame(model, x, spec, cfg)
    return synthesis(pipeline.output_spec(pred, x, spec, cfg), cfg["stft"], wavs.shape[-1]), pred, x


def enhance(model, wavs, cfg):
    """Whole recordings (..., mics, samples), through the hum filter first if the model has one. Training
    doesn't come here: its scenes are filtered beforehand (train.py)."""
    if cfg["twomic"]["hum_filter"]:
        flat = wavs.reshape(-1, *wavs.shape[-2:]).cpu().numpy()
        wavs = torch.from_numpy(np.stack([remove_hum(w, cfg["data"]["sample_rate"]) for w in flat])).to(wavs).view(wavs.shape)
    return run_model(model, wavs, cfg)[0]
