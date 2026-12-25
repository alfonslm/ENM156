"""
Trains the stereo denoiser on the scenes of stereo/make_scenes.py. As in
twomic/train.py each batch is a piece of pesq.crop_seconds of pesq.batch_size
scenes, [train] sets the rest, and the loss is how much of the speech is
understood (ESTOI) and the frames' distance to the target, here the mean of
both ears, plus the error in the differences between the ears.

  .venv/bin/python -m stereo.train --set model.type=tcn --set model.mask_bound=1.5 \\
      --set stft.n_fft=128 --set stft.hop=64
  .venv/bin/python -m stereo.train --set stereo.connected=false ...      # each ear on its own
"""
import argparse
import random

import numpy as np
import torch

from denoiser.config import (add_config_args, describe_device, get_device, log_output, print_config,
                             resolve_path)
from denoiser.data import load_pairs, release_freed_memory
from denoiser.model import LrSchedule, clip_gradients, describe_grad_norms, make_optimizer
from denoiser.pipeline import loss_fn, target_frames
from twomic.resume import Progress
from twomic.train import as_float, to_int16

from .model import CheckpointSaver, analysis, describe, heard, load_checkpoint, make_model, run_model
from .settings import load_settings
from .space import space_errors
from .target import processed

TARGETS = ("clean", "processed")
AT_ONCE = 32  # scenes made into targets together


def load_scenes(cfg, split, max_scenes):
    """Yields (every microphone (2 x an ear's, samples), clean (2, samples)) as int16."""
    folder = resolve_path(cfg["stereo"]["scenes_dir"])
    files = sorted(folder.glob(f"{split}-*.parquet"))
    if not files:
        raise SystemExit(f"No {split}-*.parquet files in {folder}: make some with stereo/make_scenes.py "
                         "and set stereo.scenes_dir")
    for noisy, clean in load_pairs(files, max_scenes, cfg["data"]["sample_rate"], dtype="int16"):
        if noisy.ndim != 2 or noisy.shape[1] % 2 or clean.ndim != 2:
            raise SystemExit(f"{folder} doesn't hold recordings of both ears; make some with stereo/make_scenes.py")
        yield noisy.T, clean.T


def with_target(scenes, cfg):
    """load_scenes() -> [(the microphones of stereo.mics, stereo.target (2, samples))] as int16. Reads
    a few scenes at a time, so what isn't used isn't kept."""
    kind = cfg["stereo"]["target"]
    if kind not in TARGETS:
        raise SystemExit(f"stereo.target must be one of {TARGETS}, got {kind!r}")
    if kind == "clean":
        return [(heard(n, cfg), c.copy()) for n, c in scenes]
    out, waiting = [], []

    def finish():
        together = len({c.shape for _, c in waiting}) == 1
        groups = [waiting] if together else [[pair] for pair in waiting]
        for group in groups:
            targets = processed(np.stack([as_float(c) for _, c in group]), cfg)
            out.extend((n, to_int16(t)) for (n, _), t in zip(group, targets))
        waiting.clear()

    for noisy, clean in scenes:
        waiting.append((heard(noisy, cfg), clean))
        if len(waiting) == AT_ONCE:
            finish()
    if waiting:
        finish()
    return out


def batch_of(scenes, crop, device):
    """Pieces of `crop` samples from random places: (B, 2 M, crop) and (B, 2, crop)."""
    starts = [random.randrange(n.shape[1] - crop + 1) for n, _ in scenes]
    pieces = [(n[:, s:s + crop], t[:, s:s + crop]) for s, (n, t) in zip(starts, scenes)]
    return tuple(torch.from_numpy(as_float(np.stack(part))).to(device) for part in zip(*pieces))


class Loss:
    """The loss on a batch, and its terms for the log."""

    def __init__(self, cfg, device):
        self.cfg, self.own, self.estoi = cfg, cfg["stereo"], None
        if not (self.own["clarity_weight"] or self.own["frame_weight"]):
            raise SystemExit("stereo.clarity_weight and stereo.frame_weight are both 0: nothing to train on")
        if self.own["clarity_weight"]:
            from torch_stoi import NegSTOILoss
            self.estoi = NegSTOILoss(sample_rate=cfg["data"]["sample_rate"], extended=True).to(device)

    def __call__(self, model, noisy, target):
        est, pred, x = run_model(model, noisy, self.cfg)
        stft, own = self.cfg["stft"], self.own
        wanted = analysis(target, stft)
        terms = {"frames": loss_fn(pred, x, target_frames(wanted, self.cfg), self.cfg)}
        total = own["frame_weight"] * terms["frames"] / own["frame_scale"]
        if self.estoi is not None:
            terms["estoi"] = -self.estoi(est.flatten(0, 1), target.flatten(0, 1)).mean()
            total = total + own["clarity_weight"] * (1 - terms["estoi"]) / own["clarity_scale"]
        terms["ear_db"], terms["ear_phase"] = space_errors(analysis(est, stft), wanted)
        if own["space_weight"]:
            total = total + own["space_weight"] / 2 * (terms["ear_db"] / own["level_scale"]
                                                       + terms["ear_phase"] / own["phase_scale"])
        return total, terms


def validate(model, scenes, criterion, device):
    """Mean loss and terms over whole scenes, one at a time."""
    sums = {}
    with torch.no_grad():
        for noisy, target in scenes:
            loss, terms = criterion(model, *(torch.from_numpy(as_float(w))[None].to(device) for w in (noisy, target)))
            for name, value in {"loss": loss, **terms}.items():
                sums[name] = sums.get(name, 0.0) + value.item() / len(scenes)
    return sums


def train(cfg):
    tr = cfg["train"]
    out_dir = resolve_path(cfg["stereo"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = Progress(cfg["stereo"]["resume"], out_dir, cfg)
    log_output(out_dir / "log.txt", progress.log or tr["init_from"])
    if tr["seed"] >= 0:
        random.seed(tr["seed"])
        torch.manual_seed(tr["seed"])
    device = get_device(cfg)
    print(f"Using device: {describe_device(device)}")
    if tr["init_from"]:
        model, cfg = load_checkpoint(resolve_path(tr["init_from"]), cfg, device)
    else:
        model = make_model(cfg).to(device)
    print_config(cfg, ("stereo", "target", "scene", "stft", "model", "tcn", "train", "pesq"))
    print(describe(cfg))
    scenes, val = (with_target(load_scenes(cfg, split, tr[f"max_{split}"]), cfg) for split in ("train", "val"))
    release_freed_memory()
    crop, size = round(cfg["pesq"]["crop_seconds"] * cfg["data"]["sample_rate"]), cfg["pesq"]["batch_size"]
    scenes = [s for s in scenes if s[0].shape[1] >= crop]
    if len(scenes) < size:
        raise SystemExit(f"{len(scenes)} training scenes of at least pesq.crop_seconds don't fill a batch of {size}")
    print(f"  train: {len(scenes)} scenes   val: {len(val)} scenes\n"
          f"  {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)
    opt, criterion = make_optimizer(model, tr), Loss(cfg, device)
    saver = CheckpointSaver(tr["save_checkpoints"], out_dir, higher_is_better=False, metric="val_loss")
    batches = range(0, len(scenes) - size + 1, size)
    schedule, order = LrSchedule(tr, len(batches)), list(range(len(scenes)))
    done_before = progress.load(model, opt, saver, order)
    step = done_before * len(batches)
    for epoch in range(done_before + 1, tr["epochs"] + 1):
        model.train()
        random.shuffle(order)
        sums, grad_norms, skipped = {}, [], 0
        for i in batches:
            noisy, target = batch_of([scenes[n] for n in order[i:i + size]], crop, device)
            lr = schedule.set(opt, step)
            step += 1
            opt.zero_grad()
            loss, terms = criterion(model, noisy, target)
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            norm = clip_gradients(model, tr["grad_clip"])
            if not torch.isfinite(norm):
                skipped += 1
                continue
            grad_norms.append(norm)
            opt.step()
            for name, value in {"train_loss": loss, **terms}.items():
                sums[name] = sums.get(name, 0.0) + value.item()
        model.eval()
        scored = validate(model, val, criterion, device)
        done = max(1, len(batches) - skipped)
        print(f"epoch {epoch:3d}  " + "  ".join(f"{name}={value / done:.5f}" for name, value in sums.items())
              + "".join(f"  val_{name}={value:.5f}" for name, value in scored.items())
              + f"  lr={lr:.1e}" + describe_grad_norms(grad_norms, tr["grad_clip"])
              + (f"  (skipped {skipped} non-finite batches)" if skipped else ""), flush=True)
        saver.epoch_done(model, cfg, epoch, scored["loss"])
        if epoch < tr["epochs"]:
            progress.save(model, opt, saver, order, epoch)
    saver.finish(model, cfg, out_dir / "model.pt", tr["epochs"], scored["loss"])
    progress.finished()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    train(load_settings(ap.parse_args().set))


if __name__ == "__main__":
    main()
