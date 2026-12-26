"""
The project's networks with a wider first layer for the other microphones, and
their checkpoints. With twomic.bands the network sees the levels and the
direction merged into a few bands, narrow at low frequencies and wide at high
ones, instead of every STFT bin; the frames twomic/inputs.py makes and the
output stay as they are.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from denoiser import model as mono, pipeline
from denoiser.config import MODEL_SECTIONS, merge

from .inputs import late_size, n_inputs


def band_matrix(n_freq, bands, sr):
    """(n_freq, at most `bands`) of 0 and 1: the band each bin belongs to. The
    bands are equally wide on the mel scale; those narrower than a bin drop out."""
    mel = torch.log1p(torch.linspace(0, sr / 2, n_freq, dtype=torch.float64) / 700)
    band = (mel / mel[-1] * bands).long().clamp(max=bands - 1)
    return nn.functional.one_hot(band.unique(return_inverse=True)[1]).float()


class MergedBands(nn.Module):
    """A network behind a merge of its input frames. A band's level is the
    log1p of the root of its bins' summed power, and its direction the phase of
    their summed cross-spectrum, so loud bins count most. The other
    microphones' levels are left out. A complex mask's noisy spectrum, which
    the output needs bin by bin, is passed on as it is."""

    def __init__(self, cfg, build):
        super().__init__()
        own, sr, self.n_freq = cfg["twomic"], cfg["data"]["sample_rate"], pipeline.n_freq(cfg)
        self.spectrum = 2 * self.n_freq if pipeline.is_complex(cfg) else 0
        self.levels = 2 if cfg["stft"]["long_factor"] else 1
        self.register_buffer("bands", band_matrix(self.n_freq, own["bands"], sr), persistent=False)
        size = self.spectrum + self.levels * self.bands.shape[1]
        others = len(own["mics"]) - 1
        self.register_buffer("direction_bands", band_matrix(self.n_freq, own["direction_bands"], sr) if others else None,
                             persistent=False)
        size += 2 * others * self.direction_bands.shape[1] if others else 0
        self.model = build(size)
        self.context = self.model.context

    def merge(self, x):
        spectrum, x = x[..., :self.spectrum], x[..., self.spectrum:]
        parts = x.split(self.n_freq, dim=-1)
        mags = [torch.expm1(part) for part in parts[:self.levels]]
        out = [spectrum] + [torch.log1p((mag ** 2 @ self.bands).sqrt()) for mag in mags]
        for m in range(self.levels, len(parts), 3):
            level, cos, sin = parts[m:m + 3]
            weight = mags[0] * torch.expm1(level)
            real, imag = weight * cos @ self.direction_bands, weight * sin @ self.direction_bands
            size = torch.sqrt(real ** 2 + imag ** 2).clamp(min=1e-12)
            out += [real / size, imag / size]
        return torch.cat(out, dim=-1)

    def forward(self, x):
        return self.model(self.merge(x))

    def forward_valid(self, x):
        return self.model.forward_valid(self.merge(x))


def check_bands(cfg):
    own = cfg["twomic"]
    if len(own["mics"]) > 1 and own["direction_bands"] < 1:
        raise SystemExit("twomic.bands needs twomic.direction_bands above 0, to compare the microphones by")
    if pipeline.is_complex(cfg) and not cfg["model"]["mag_input"]:
        raise SystemExit("twomic.bands merges the level input, so it needs model.mag_input = true")


def make_model(cfg):
    kind, mics = cfg["model"]["type"], cfg["twomic"]["mics"]
    if not mics or mics[0] != 0 or len(set(mics)) < len(mics) or min(mics) < 0:
        raise SystemExit(f"twomic.mics must be different microphones, the first of them 0, got {mics!r}")
    if kind == "snn":
        raise SystemExit('model.type = "snn" is trained with train_pesq.py, on one microphone')
    if cfg["model"]["filterbank"]:
        raise SystemExit("model.filterbank has no phase to compare microphones by; it must be empty here")
    if cfg["twomic"]["loop"] and cfg["twomic"]["bands"]:
        raise SystemExit("twomic.loop doesn't work with twomic.bands")
    if cfg["twomic"]["late_channels"]:
        return TwoOutputs(cfg)
    if cfg["twomic"]["bands"]:
        check_bands(cfg)
        return MergedBands(cfg, lambda size: with_inputs(size, cfg))
    return mono.make_model(cfg) if len(mics) == 1 and not cfg["twomic"]["loop"] else (
        with_inputs(n_inputs(cfg), cfg))


class TwoOutputs(nn.Module):
    """The normal network and a second one on the same input, whose output is
    added twomic.late_frames later (inputs.add_late). Their masks come out side
    by side, the late one's shifted to the frame it plays in."""

    def __init__(self, cfg):
        super().__init__()
        own = cfg["twomic"]
        if cfg["model"]["type"] != "tcn" or not pipeline.is_complex(cfg) or own["loop"] or own["bands"]:
            raise SystemExit('twomic.late_channels needs model.type = "tcn" and model.output = "complex_mask", '
                             "without twomic.loop and twomic.bands")
        if own["late_frames"] < 0:
            raise SystemExit("twomic.late_frames can't be negative")
        self.shift = own["late_frames"]
        self.first = with_inputs(n_inputs(cfg), cfg)
        late = copy.deepcopy(cfg)
        late["tcn"]["channels"] = own["late_channels"]
        self.late = with_inputs(n_inputs(cfg), late)
        if own["late_taps"]:
            self.late.out = nn.Conv1d(own["late_channels"], late_size(cfg), 1)
            nn.init.zeros_(self.late.out.weight)
            n = late_size(cfg) // (2 * own["late_bins"])
            self.register_buffer("evened", torch.eye(n))  # see train.even_out
        nn.init.zeros_(self.late.out.bias)  # starts out nearly silent

    def forward(self, x):
        late = self.late(x)
        if hasattr(self, "evened"):
            late = (late.unflatten(-1, (-1, len(self.evened))) @ self.evened).flatten(-2)
        late = nn.functional.pad(late, (0, 0, self.shift, 0))[..., :x.shape[-2], :]
        return torch.cat([self.first(x), late], dim=-1)


def with_late(one, cfg):
    """model.TwoOutputs for the trained one-output model `one`: its network is
    the first, and where the late one has the same size it starts from it too."""
    model = make_model(cfg)
    model.first.load_state_dict(one.state_dict())
    ours = model.late.state_dict()
    model.late.load_state_dict({k: one.state_dict()[k] if not k.startswith("out.") and v.shape == one.state_dict()[k].shape
                                else v for k, v in ours.items()})
    return model


def with_inputs(size, cfg):
    """The project's network with a first layer for `size` inputs."""
    model = mono.make_model(cfg)
    if cfg["model"]["type"] == "tcn":
        model.inp = nn.Conv1d(size, model.inp.out_channels, 1)
    else:
        model.net[0] = nn.Linear(size, model.net[0].out_features)
    return model


def describe(cfg):
    own, one = cfg["twomic"], mono.describe_model(cfg)
    if own["bands"]:
        model = make_model(cfg)
        size = model.merge(torch.zeros(1, n_inputs(cfg))).shape[-1]
        one = f"{size} inputs merged into bands: {one}"
    elif len(own["mics"]) > 1 or own["loop"]:
        one = f"{n_inputs(cfg)} inputs: {one}"
    if own["loop"]:
        one = f"hears its own last frame, {one}"
    if own["late_channels"]:
        ms = own["late_frames"] * cfg["stft"]["hop"] / cfg["data"]["sample_rate"] * 1000
        one += f"; plus a second output {ms:g} ms later, {own['late_channels']} channels"
        if own["late_taps"]:
            one += f", mixed from the last {own['late_taps']} frames' {own['late_bins']} lowest bins"
    if len(own["mics"]) == 1:
        return f"one microphone: {one}"
    places = [cfg["scene"]["places"][m] for m in own["mics"]]
    at = ["/".join(f"{x * 1000:g}" for x in np.atleast_1d(p)) for p in places]
    return f"{len(at)} microphones at {', '.join(at)} mm, {one}"


def save_checkpoint(model, cfg, path, **info):
    """As the project's, plus the microphones and the scenes the model was trained for."""
    config = {s: cfg[s] for s in MODEL_SECTIONS + ("scene",)} | {
        "twomic": {k: cfg["twomic"][k] for k in ("mics", "bands", "direction_bands", "target", "loop", "late_channels", "late_frames", "late_taps",
                                                "late_bins")},
        "data": {"sample_rate": cfg["data"]["sample_rate"]}}
    mono.write_checkpoint({"config": config, "state_dict": model.state_dict(), "info": info}, path)


def load_checkpoint(path, cfg, device):
    """(model, cfg with the checkpoint's settings). Also loads the project's own checkpoints, as one microphone."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = copy.deepcopy(cfg)
    if "twomic" not in checkpoint.get("config", {}):
        cfg["twomic"]["mics"] = [0]
        return mono.load_checkpoint(path, cfg, device, checkpoint=checkpoint)
    stored = mono.stored_defaults(checkpoint["config"])
    trained_at = stored.pop("data", {}).get("sample_rate", cfg["data"]["sample_rate"])
    if trained_at != cfg["data"]["sample_rate"]:
        raise SystemExit(f"{path} was trained at {trained_at} Hz, configured {cfg['data']['sample_rate']} Hz")
    stored["twomic"].setdefault("loop", False)  # saved before there was one
    stored["twomic"].setdefault("late_channels", 0)
    stored["twomic"].setdefault("late_taps", 0)
    if isinstance(stored["twomic"]["mics"], int):  # saved when it was how many, with one spacing
        stored["twomic"]["mics"] = list(range(stored["twomic"]["mics"]))
        stored["scene"]["places"] = [0.0, stored["scene"].pop("spacing")]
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
