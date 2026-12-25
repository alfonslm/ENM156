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

and gives both ears' masks at once. With stereo.connected = false it sees one
ear's microphones, gives that ear's mask, and runs once per ear with the
same weights.
"""
import copy

import torch
import torch.nn as nn

from denoiser import model as mono, pipeline
from denoiser.config import MODEL_SECTIONS, merge
from denoiser.features import analysis as one_analysis, synthesis
from twomic.inputs import other_mic_frames

EARS = ("left", "right")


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


def run_model(model, wavs, cfg):
    """Noisy (..., 2 M, samples) -> both ears denoised (..., 2, samples), and per
    ear the masks and the frames they are for, (..., 2, T, n), for the frame loss."""
    front, own, x = features(wavs, cfg)
    pred = model(x)
    if cfg["stereo"]["connected"]:
        pred = torch.stack(pred.chunk(2, dim=-1), dim=-3)
    return synthesis(pipeline.output_spec(pred, own, front, cfg), cfg["stft"], wavs.shape[-1]), pred, own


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
    if cfg["stereo"]["connected"]:
        if kind == "tcn":
            last = model.out = nn.Conv1d(model.out.in_channels, 4 * bins, 1)
        else:
            last = model.net[-2] = nn.Linear(model.net[-2].in_features, 4 * bins)
        with torch.no_grad():  # starts near a mask of 1, as the project's do
            last.bias.copy_(torch.tensor([1.0, 0.0, 1.0, 0.0]).repeat_interleave(bins))
    return model


def describe(cfg):
    how = "both ears connected" if cfg["stereo"]["connected"] else "each ear on its own"
    at = ", ".join(f"{cfg['scene']['places'][m] * 1000:g}" for m in cfg["stereo"]["mics"])
    return f"microphones at {at} mm per ear, {how}, {n_inputs(cfg)} inputs: {mono.describe_model(cfg)}"


def save_checkpoint(model, cfg, path, **info):
    config = {s: cfg[s] for s in MODEL_SECTIONS + ("scene", "target")} | {
        "stereo": {k: cfg["stereo"][k] for k in ("mics", "connected", "target")},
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
