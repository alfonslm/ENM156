"""
What the stereo model sees and gives, its networks and their checkpoints.
Waveforms are (..., 2 M, samples): the M microphones of stereo.mics at the left
ear, front to rear, and then those at the right ear.

Each ear's sound is its front microphone's with a complex mask, as in
denoiser/pipeline.py, so an ear's own noisy sound is what it is cleaned from.
The other microphones only help to choose the mask. The network sees

  both front microphones' frames, as the normal model sees its microphone,
  each other microphone against its ear's front one, as twomic/inputs.py does, and
  the phase of the right front microphone against the left front one,

and gives both ears' masks at once. With stereo.mix = true it also gives, for
each ear, a mask for every other microphone it hears, and the masked
microphones are added up: that way noise can cancel out, which a mask on one
microphone can't do.
 With stereo.connected = false it sees one
ear's microphones, gives that ear's mask, and runs once per ear with the
same weights.
"""
import copy

import torch
import torch.nn as nn

from denoiser import model as mono, pipeline
from denoiser.config import MODEL_SECTIONS, merge
from denoiser.features import analysis as one_analysis, decompress, from_frames, synthesis, to_frames
from twomic.inputs import other_mic_frames

MIX_BOUND = 4.0  # limit on the size of the masks of the microphones that are added


def heard(wavs, cfg):
    """The microphones of stereo.mics out of a recording (2 x all of an ear's, samples)."""
    mics, each = cfg["stereo"]["mics"], len(wavs) // 2
    if max(mics) >= each:
        raise SystemExit(f"the recording has {each} microphones per ear, numbered from 0; stereo.mics is {mics}")
    return wavs[[ear * each + m for ear in range(2) for m in mics]]


def n_inputs(cfg):
    bins = pipeline.n_freq(cfg)
    own = pipeline.io_sizes(cfg)[0] + 3 * bins * (len(cfg["stereo"]["mics"]) - 1)
    return 2 * own + 2 * bins if cfg["stereo"]["connected"] else own


def analysis(wavs, stft):
    """features.analysis for any number of dimensions in front of the samples; the original takes one."""
    spec = one_analysis(wavs.reshape(-1, wavs.shape[-1]), stft["n_fft"], stft)
    return spec.reshape(*wavs.shape[:-1], *spec.shape[1:])


def n_heard(cfg):
    """Microphones an ear's sound can be made from."""
    return len(cfg["stereo"]["mics"]) * (2 if cfg["stereo"]["connected"] else 1)


def n_outputs(cfg):
    masks = n_heard(cfg) if cfg["stereo"]["mix"] else 1
    return 2 * pipeline.n_freq(cfg) * masks * (2 if cfg["stereo"]["connected"] else 1)


def features(wavs, cfg):
    """The front microphones' short spectra (..., 2, F, T) and frames (..., 2, T, n), and
    what the network sees: (..., T, n_inputs), or (..., 2, T, n_inputs) with an ear each."""
    each = len(cfg["stereo"]["mics"])
    fronts = wavs[..., ::each, :]
    front, own = (part.reshape(*fronts.shape[:-1], *part.shape[1:])
                  for part in pipeline.features(fronts.reshape(-1, fronts.shape[-1]), cfg))
    others = [other_mic_frames(analysis(wavs[..., m::each, :], cfg["stft"]), front) for m in range(1, each)]
    ears = torch.cat([own, *others], dim=-1)
    if not cfg["stereo"]["connected"]:
        return front, own, ears
    left, right = front.unbind(-3)
    between = other_mic_frames(right, left)[..., pipeline.n_freq(cfg):]  # its levels are in its own frames
    return front, own, torch.cat([*ears.unbind(-3), between], dim=-1)


def others_added(masks, wavs, cfg):
    """What stereo.mix adds to each front microphone: every other microphone
    the ear hears times its mask, (..., 2, F, T). masks: (..., 2, T, 2 F each)."""
    each, stft = len(cfg["stereo"]["mics"]), cfg["stft"]
    spec = analysis(wavs, stft)
    ears = [spec[..., :each, :, :], spec[..., each:, :, :]]
    if cfg["stereo"]["connected"]:  # an ear's own microphones first, then the other's
        ears = [torch.cat(pair, dim=-3) for pair in (ears, ears[::-1])]
    others = torch.stack([ear[..., 1:, :, :] for ear in ears], dim=-4)  # (..., 2, others, F, T)
    parts = torch.stack(masks.chunk(others.shape[-3], dim=-1), dim=-3)
    return (others * from_frames(pipeline.bound_mask(parts, MIX_BOUND))).sum(-3)


def run_model(model, wavs, cfg):
    """Noisy (..., 2 M, samples) -> both ears denoised (..., 2, samples), and
    their compressed frames (..., 2, T, 2 F), for the frame loss."""
    front, own, x = features(wavs, cfg)
    pred, power = model(x), cfg["model"]["compress"]
    if cfg["stereo"]["connected"]:
        pred = torch.stack(pred.chunk(2, dim=-1), dim=-3)
    size = 2 * pipeline.n_freq(cfg)
    frames = pipeline.masked(pred[..., :size], own, cfg)
    spec = decompress(from_frames(frames), power)
    if cfg["stereo"]["mix"] and n_heard(cfg) > 1:
        spec = spec + others_added(pred[..., size:], wavs, cfg)
        # compress(), but with a finite gradient where the microphones cancel to nothing
        frames = to_frames(spec * (spec.real ** 2 + spec.imag ** 2 + 1e-5) ** ((power - 1) / 2))
    return synthesis(spec, cfg["stft"], wavs.shape[-1]), frames


def enhance(model, wavs, cfg):
    return run_model(model, wavs, cfg)[0]


def make_model(cfg):
    """The project's MLP or TCN with other first and last layers."""
    kind, mics = cfg["model"]["type"], cfg["stereo"]["mics"]
    if not mics or mics[0] != 0 or len(set(mics)) < len(mics) or min(mics) < 0:
        raise SystemExit(f"stereo.mics must be different microphones, the first of them 0, got {mics!r}")
    if kind not in ("mlp", "tcn"):
        raise SystemExit(f"stereo supports model.type mlp and tcn, not {kind!r}")
    if not pipeline.is_complex(cfg) or cfg["model"]["filterbank"]:
        raise SystemExit('stereo needs model.output = "complex_mask" and no model.filterbank')
    model, size, bins = mono.make_model(cfg), n_inputs(cfg), pipeline.n_freq(cfg)
    if kind == "tcn":
        model.inp = nn.Conv1d(size, model.inp.out_channels, 1)
    else:
        model.net[0] = nn.Linear(size, model.net[0].out_features)
    outputs = n_outputs(cfg)
    if outputs != 2 * bins:
        if kind == "tcn":
            last = model.out = nn.Conv1d(model.out.in_channels, outputs, 1)
        else:
            last = model.net[-2] = nn.Linear(model.net[-2].in_features, outputs)
        with torch.no_grad():  # starts near a mask of 1 on an ear's own front microphone, and none of the others
            last.bias.zero_()
            for first in range(0, outputs, outputs // 2 if cfg["stereo"]["connected"] else outputs):
                last.bias[first:first + bins] = 1
    return model


def describe(cfg):
    how = "both ears connected" if cfg["stereo"]["connected"] else "each ear on its own"
    how += ", microphones mixed" if cfg["stereo"]["mix"] else ""
    at = ", ".join(f"{cfg['scene']['places'][m] * 1000:g}" for m in cfg["stereo"]["mics"])
    return f"microphones at {at} mm per ear, {how}, {n_inputs(cfg)} inputs: {mono.describe_model(cfg)}"


def save_checkpoint(model, cfg, path, **info):
    config = {s: cfg[s] for s in MODEL_SECTIONS + ("scene", "target")} | {
        "stereo": {k: cfg["stereo"][k] for k in ("mics", "connected", "mix", "target")},
        "data": {"sample_rate": cfg["data"]["sample_rate"]}}
    mono.write_checkpoint({"config": config, "state_dict": model.state_dict(), "info": info}, path)


def load_checkpoint(path, cfg, device):
    """(model, cfg with the checkpoint's settings)"""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if "stereo" not in checkpoint.get("config", {}):
        raise SystemExit(f"{path} is not a stereo model")
    stored, cfg = mono.stored_defaults(checkpoint["config"]), copy.deepcopy(cfg)
    if stored["data"]["sample_rate"] != cfg["data"]["sample_rate"]:
        raise SystemExit(f"{path} was trained at {stored['data']['sample_rate']} Hz, "
                         f"configured {cfg['data']['sample_rate']} Hz")
    merge(cfg, stored)
    model = make_model(cfg)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), cfg


class CheckpointSaver(mono.CheckpointSaver):
    """The project's, writing the checkpoints with save_checkpoint above."""

    def _save(self, model, cfg, path, epoch, score):
        save_checkpoint(model, cfg, path, epoch=epoch, **{self.metric: score})
        self.last = (epoch, path)
        print(f"  saved {path.name}")

    def finish(self, model, cfg, path, epoch, score):
        if self.last is None:  # the last epoch isn't in a checkpoint yet
            save_checkpoint(model, cfg, path, epoch=epoch, **{self.metric: score})
            print(f"Saved model to {path}")
        else:
            super().finish(model, cfg, path, epoch, score)
