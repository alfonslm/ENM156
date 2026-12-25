"""The project's networks with a wider first layer for the second microphone, and their checkpoints."""
import copy

import torch
import torch.nn as nn

from denoiser import model as mono
from denoiser.config import MODEL_SECTIONS, merge

from .inputs import n_inputs


def make_model(cfg):
    mics, kind = cfg["twomic"]["mics"], mono.model_type(cfg)
    if mics not in (1, 2):
        raise SystemExit(f"twomic.mics must be 1 or 2, got {mics!r}")
    if kind == "snn":
        raise SystemExit('model.type = "snn" is trained with train_pesq.py, on one microphone')
    if cfg["model"]["filterbank"]:
        raise SystemExit("model.filterbank has no phase to compare two microphones by; it must be empty here")
    model = mono.make_model(cfg)
    if mics == 2:
        if kind == "tcn":
            model.inp = nn.Conv1d(n_inputs(cfg), model.inp.out_channels, 1)
        else:
            model.net[0] = nn.Linear(n_inputs(cfg), model.net[0].out_features)
    return model


def describe(cfg):
    one = mono.describe_model(cfg)
    if cfg["twomic"]["mics"] == 1:
        return f"one microphone: {one}"
    return f"two microphones {cfg['scene']['spacing'] * 1000:.1f} mm apart, {n_inputs(cfg)} inputs: {one}"


def save_checkpoint(model, cfg, path):
    """As the project's, plus the microphones and the scenes the model was trained for."""
    config = {s: cfg[s] for s in MODEL_SECTIONS + ("scene",)} | {"twomic": {"mics": cfg["twomic"]["mics"]}}
    torch.save({"config": config, "state_dict": model.state_dict()}, path)


def load_checkpoint(path, cfg, device):
    """(model, cfg with the checkpoint's settings). Also loads the project's own checkpoints, as one microphone."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = copy.deepcopy(cfg)
    if "twomic" not in checkpoint.get("config", {}):
        cfg["twomic"]["mics"] = 1
        return mono.load_checkpoint(path, cfg, device)
    merge(cfg, checkpoint["config"])
    model = make_model(cfg)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), cfg


class CheckpointSaver(mono.CheckpointSaver):
    def _save(self, model, cfg, path):
        save_checkpoint(model, cfg, path)
        print(f"  saved {path.name}")
