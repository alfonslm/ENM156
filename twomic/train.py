"""
Trains a denoiser on scenes recorded by two microphones (made by
twomic/make_scenes.py). The two-microphone counterpart of src/train.py: the same
networks, loss, schedule and [train] settings, with twomic/inputs.py's input.
twomic.mics = 1 trains on the first microphone only, to compare with.

  .venv/bin/python -m twomic.train --set twomic.scenes_dir=/path/to/scenes --set model.output=mask
  .venv/bin/python -m twomic.train --set twomic.mics=1 --set twomic.output_dir=runs/onemic ...

train.clean_share and the sample clips of src/train.py aren't used.
"""
import argparse

import torch

from denoiser.config import (add_config_args, describe_device, get_device, log_output, print_config,
                             resolve_path)
from denoiser.data import epoch_crops, gather_segments, load_pairs, release_freed_memory, stack_waves
from denoiser.model import LrSchedule, clip_gradients, describe_grad_norms, make_optimizer
from denoiser.pipeline import loss_fn

from .inputs import segment_frames
from .model import CheckpointSaver, describe, load_checkpoint, make_model
from .settings import load_settings


def load_scenes(cfg, split, max_scenes):
    """[(microphones (samples, 2), clean (samples,))] as int16, from twomic.scenes_dir."""
    folder = resolve_path(cfg["twomic"]["scenes_dir"])
    files = sorted(folder.glob(f"{split}-*.parquet"))
    if not files:
        raise SystemExit(f"No {split}-*.parquet files in {folder}: make some with twomic/make_scenes.py "
                         "and set twomic.scenes_dir")
    scenes = list(load_pairs(files, max_scenes, cfg["data"]["sample_rate"], dtype="int16"))
    if scenes[0][0].ndim != 2 or scenes[0][0].shape[1] != 2:
        raise SystemExit(f"{folder} holds one-microphone recordings; twomic needs those of twomic/make_scenes.py")
    return scenes


def as_float(wav):
    return wav.astype("float32") / 32768 if wav.dtype == "int16" else wav


def stack_scenes(scenes, cfg, device):
    """One data.Waves per microphone the model uses."""
    waves = [stack_waves(((as_float(noisy[:, m]), as_float(clean)) for noisy, clean in scenes), cfg, device)
             for m in range(cfg["twomic"]["mics"])]
    return [w._replace(clean=waves[0].clean) for w in waves]


def crop_batch(waves, clips, first, crop, history, cfg, device):
    """src/train.py's crop_batch for a Waves per microphone."""
    start = first - history
    segments = [gather_segments(w, clips, start, history + crop, cfg, device) for w in waves]
    x, y = segment_frames([noisy for noisy, _ in segments], segments[0][1], start, cfg)
    return x, y[:, history:]


def evaluate_loss(model, waves, cfg, device):
    """Mean loss over all frames, one whole scene at a time."""
    total, zero, frames = 0.0, torch.zeros(1, dtype=torch.long), waves[0].frames
    with torch.no_grad():
        for i, n in enumerate(frames.tolist()):
            x, y = crop_batch(waves, torch.tensor([i]), zero, n, 0, cfg, device)
            total += loss_fn(model(x), x, y, cfg).item() * n
    return total / int(frames.sum())


def train(cfg):
    tr = cfg["train"]
    out_dir = resolve_path(cfg["twomic"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_output(out_dir / "log.txt", tr["init_from"])
    if tr["seed"] >= 0:
        torch.manual_seed(tr["seed"])
    device, audio_device = get_device(cfg), get_device(cfg, "audio_device")
    print(f"Using device: {describe_device(device)}")
    if tr["init_from"]:
        model, cfg = load_checkpoint(resolve_path(tr["init_from"]), cfg, device)
    else:
        model = make_model(cfg).to(device)
    print_config(cfg, ("twomic", "scene", "stft", "model", "train"))
    print(describe(cfg))
    waves, val = (stack_scenes(load_scenes(cfg, split, tr[f"max_{split}"]), cfg, audio_device)
                  for split in ("train", "val"))
    release_freed_memory()
    frames, crop, history = waves[0].frames, tr["crop_frames"], model.context - 1
    print(f"  train: {len(frames)} scenes, {int(frames.sum())} frames   val: {len(val[0].frames)} scenes\n"
          f"  {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    opt = make_optimizer(model, tr)
    saver = CheckpointSaver(tr["save_checkpoints"], out_dir, higher_is_better=False, metric="val_loss")
    per_batch = max(1, tr["batch_size"] // crop)
    schedule, step = LrSchedule(tr, -(-int((frames // crop).sum()) // per_batch)), 0
    for epoch in range(1, tr["epochs"] + 1):
        model.train()
        clips, firsts = epoch_crops(frames, crop)
        total, grad_norms, skipped = 0.0, [], 0
        for i in range(0, len(clips), per_batch):
            c, f = clips[i:i + per_batch], firsts[i:i + per_batch]
            x, y = crop_batch(waves, c, f, crop, history, cfg, device)
            lr = schedule.set(opt, step)
            step += 1
            opt.zero_grad()
            loss = loss_fn(model.forward_valid(x), x[:, history:], y, cfg)
            loss.backward()
            total += loss.item() * len(c)
            norm = clip_gradients(model, tr["grad_clip"])
            if tr["grad_clip"] > 0 and not torch.isfinite(norm):  # clipping can't fix it: inf * 0 = nan
                skipped += 1
                continue
            grad_norms.append(norm)
            opt.step()
        model.eval()
        val_loss = evaluate_loss(model, val, cfg, device)
        print(f"epoch {epoch:3d}  train_loss={total / len(clips):.5f}  val_loss={val_loss:.5f}  lr={lr:.1e}"
              + describe_grad_norms(grad_norms, tr["grad_clip"])
              + (f"  (skipped {skipped} non-finite batches)" if skipped else ""))
        saver.epoch_done(model, cfg, epoch, val_loss)
    saver.finish(model, cfg, out_dir / "model.pt", tr["epochs"], val_loss)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    train(load_settings(ap.parse_args().set))


if __name__ == "__main__":
    main()
