"""
Lets a training that was cut off carry on from its last finished epoch
(twomic.resume and stereo.resume): resume.pt in the output folder holds all
that the next epoch depends on, so on the same machine the result is the one
an uncut training gives. The scenes must be the same ones.
"""
import json
import os
import random

import torch

# where a run reads and writes doesn't change what it trains
PLACES = {"scenes_dir", "output_dir", "resume"}


def settings_of(cfg):
    """The settings the training depends on, as text to compare."""
    return {f"{section}.{key}": json.dumps(value) for section, values in cfg.items() if section != "data"
            for key, value in values.items() if key not in PLACES}


class Progress:
    """resume.pt of one training. `order` is the list the scenes are shuffled by."""

    def __init__(self, on, out_dir, cfg):
        self.on, self.path, self.settings = on, out_dir / "resume.pt", settings_of(cfg)

    @property
    def log(self):
        """What log_output() continues the log of, or '' for a new training."""
        return str(self.path) if self.on and self.path.exists() else ""

    def load(self, model, opt, saver, order):
        """Puts everything back as it was; returns how many epochs are done."""
        if not self.log:
            return 0
        saved = torch.load(self.path, map_location="cpu", weights_only=True)
        other = sorted(k for k in saved["settings"].keys() | self.settings.keys()
                       if saved["settings"].get(k) != self.settings.get(k))
        if other or len(saved["order"]) != len(order):
            raise SystemExit(f"{self.path} is from a training with other {', '.join(other) or 'scenes'}; "
                             "delete it to start over")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        saver.best = [(score, epoch, saver.out_dir / name) for score, epoch, name in saved["best"]]
        order[:] = saved["order"]
        random.setstate(saved["random"])
        torch.set_rng_state(saved["torch"])
        if saved["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(saved["cuda"])
        print(f"Carrying on after epoch {saved['epoch']}", flush=True)
        return saved["epoch"]

    def save(self, model, opt, saver, order, epoch):
        if not self.on:
            return
        part = self.path.with_name("resume.pt.tmp")
        torch.save({"epoch": epoch, "settings": self.settings, "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "best": [(score, at, path.name) for score, at, path in saver.best], "order": order,
                    "random": random.getstate(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, part)
        os.replace(part, self.path)  # a cut-off while writing leaves the one before
        print(f"  saved {self.path.name}", flush=True)

    def finished(self):
        if self.on:
            self.path.unlink(missing_ok=True)
