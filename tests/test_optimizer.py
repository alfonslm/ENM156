"""
Checks denoiser.model.make_optimizer (train.optimizer, train.weight_decay): the default settings
train exactly as plain Adam did, weight decay reaches the weight matrices only, "adam" and "adamw"
apply it differently, and an unknown optimizer name is refused.

  .venv/bin/python tests/test_optimizer.py
"""
import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from denoiser.config import load_config, merge, read_toml  # noqa: E402
from denoiser.model import make_model, make_optimizer  # noqa: E402
from denoiser.pipeline import io_sizes  # noqa: E402

failures: list[str] = []


def check(ok: bool, description: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {description}")
    if not ok:
        failures.append(description)


def config(**train: object) -> dict:
    """config.toml's defaults (not config.local.toml) with a small spiking network, which has
    per-neuron parameters besides its weights and biases, and `train` merged into [train]."""
    cfg = read_toml(ROOT / "config.toml")
    small = {"stft": {"n_fft": 128, "hop": 80, "long_factor": 0},
             "model": {"type": "snn", "output": "mask", "filterbank": ""},
             "snn": {"hidden": [12, 8]},
             "train": train}
    return merge(cfg, copy.deepcopy(small))


def trained(cfg: dict, optimizer: torch.optim.Optimizer | None = None, steps: int = 3) -> dict[str, torch.Tensor]:
    """The parameters of a fresh model (the same initial weights every time) after a few steps
    on fixed random inputs, with make_optimizer's optimizer or the one given."""
    torch.manual_seed(0)
    model = make_model(cfg)
    opt = optimizer(model) if optimizer else make_optimizer(model, cfg["train"])
    x = torch.randn(2, 20, io_sizes(cfg)[0])
    for _ in range(steps):
        opt.zero_grad()
        model(x).pow(2).mean().backward()
        opt.step()
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def main() -> None:
    cfg = config()
    model = make_model(cfg)
    decayed, plain = make_optimizer(model, config(weight_decay=0.1)["train"]).param_groups
    check(all(p.dim() >= 2 for p in decayed["params"]) and all(p.dim() < 2 for p in plain["params"]),
          "weight matrices are in one group, biases and per-neuron values in the other")
    check(len(decayed["params"]) + len(plain["params"]) == len(list(model.parameters())),
          "every parameter is in exactly one group")
    check(decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0,
          "only the group of weight matrices has the weight decay")
    check(any(p.dim() < 2 and "bias" not in name for name, p in model.named_parameters()),
          "the test model has per-neuron parameters besides biases")

    # The default settings must reproduce runs from before the setting existed.
    before = trained(cfg, lambda m: torch.optim.Adam(m.parameters(), lr=cfg["train"]["lr"]))
    default = trained(cfg)
    check(all(torch.equal(before[name], default[name]) for name in before),
          "the default settings give exactly plain Adam's weights")

    adam = trained(config(optimizer="adam", weight_decay=0.1))
    adamw = trained(config(optimizer="adamw", weight_decay=0.1))
    matrices = [name for name, p in default.items() if p.dim() >= 2]
    check(all(not torch.equal(adamw[name], default[name]) for name in matrices),
          "adamw with weight decay changes every weight matrix")
    check(any(not torch.equal(adam[name], adamw[name]) for name in matrices),
          "adam and adamw apply the weight decay differently")
    no_decay = trained(config(optimizer="adamw"))
    check(all(torch.equal(no_decay[name], default[name]) for name in default),
          "adamw without weight decay equals adam")

    try:
        load_config(['train.optimizer="adam_w"'])
        refused = False
    except SystemExit:
        refused = True
    check(refused, "an unknown optimizer name is refused")

    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
