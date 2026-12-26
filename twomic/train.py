"""
Trains a denoiser on scenes recorded by a few microphones (made by
twomic/make_scenes.py). Like src/train_pesq.py each batch is a piece of
pesq.crop_seconds of pesq.batch_size scenes, and [train] sets the rest; the
loss is twomic's own: how much of the speech is understood (ESTOI), the
frames' distance to twomic.target and, if asked for, the SNR against it, over
the whole or apart for speech and pauses (twomic.speech_weight, pause_weight),
and a penalty for speech that says something else (twomic.words_weight). twomic.mics = [0]
trains on the first microphone only, to compare with.

  .venv/bin/python -m twomic.train --set twomic.scenes_dir=/path/to/scenes
  .venv/bin/python -m twomic.train --set twomic.mics=[0] --set twomic.output_dir=runs/onemic ...

The sample clips of src/train_pesq.py aren't made.
"""
import argparse
import random

import numpy as np
import torch
from torch.nn.functional import ctc_loss

from denoiser.config import (add_config_args, describe_device, get_device, log_output, print_config,
                             resolve_path)
from denoiser.data import load_pairs, release_freed_memory
from denoiser.features import analysis, synthesis
from denoiser.model import LrSchedule, clip_gradients, describe_grad_norms, make_optimizer
from denoiser.pipeline import loss_fn, target_frames

from .inputs import add_late, features, low_past, run_model, sum_loss
from .model import CheckpointSaver, describe, load_checkpoint, make_model, with_late
from .resume import Progress
from .settings import load_settings
from .target import training_target

TARGETS = ("clean", "processed")
AT_ONCE = 64  # scenes made into targets together
VAL_AT_ONCE = 25  # validation scenes run through a loop together


def load_scenes(cfg, split, max_scenes, only_used=False):
    """[(microphones (samples, mics), clean (samples,))] as int16, from
    twomic.scenes_dir. only_used keeps twomic.mics alone, to save memory."""
    folder, wanted = resolve_path(cfg["twomic"]["scenes_dir"]), cfg["twomic"]["mics"]
    files = sorted(folder.glob(f"{split}-*.parquet"))
    if not files:
        raise SystemExit(f"No {split}-*.parquet files in {folder}: make some with twomic/make_scenes.py "
                         "and set twomic.scenes_dir")
    scenes = []
    for noisy, clean in load_pairs(files, max_scenes, cfg["data"]["sample_rate"], dtype="int16"):
        if noisy.ndim != 2:
            raise SystemExit(f"{folder} holds one-microphone recordings; twomic needs those of twomic/make_scenes.py")
        if noisy.shape[1] <= max(wanted):
            raise SystemExit(f"{folder} was recorded with {noisy.shape[1]} microphones, numbered from 0; "
                             f"twomic.mics is {wanted}")
        scenes.append((noisy[:, wanted] if only_used else noisy, clean))
    return scenes


def as_float(wav):
    return wav.astype("float32") / 32768 if wav.dtype == "int16" else wav


def to_int16(wav):
    return (wav * 32768).round().clip(-32768, 32767).astype("int16")


def with_target(scenes, cfg):
    """load_scenes(only_used=True) -> [(microphones (mics, samples), clean, twomic.target)] as int16."""
    if cfg["twomic"]["target"] not in TARGETS:
        raise SystemExit(f"twomic.target must be one of {TARGETS}, got {cfg['twomic']['target']!r}")
    if cfg["twomic"]["target"] == "clean":
        return [(n.T, c, c) for n, c in scenes]
    out = []
    for i in range(0, len(scenes), AT_ONCE):
        some = scenes[i:i + AT_ONCE]
        targets = training_target([as_float(c) for _, c in some], cfg)
        out += [(n.T, c, to_int16(t)) for (n, c), t in zip(some, targets)]
    return out


def batch_of(scenes, crop, device):
    """Pieces of `crop` samples from random places: (B, mics, crop), (B, crop) and (B, crop)."""
    starts = [random.randrange(n.shape[1] - crop + 1) for n, _, _ in scenes]
    pieces = [(n[:, s:s + crop], c[s:s + crop], t[s:s + crop]) for s, (n, c, t) in zip(starts, scenes)]
    return tuple(torch.from_numpy(as_float(np.stack(part))).to(device) for part in zip(*pieces))


def swap_in_clean(noisy, clean, share):
    """data.swap_in_clean for several microphones: all of them get the same
    clean speech."""
    if share <= 0:
        return noisy
    swap = torch.rand(len(noisy), device=noisy.device) < share
    return torch.where(swap[:, None, None], clean[:, None], noisy)


def soft_snr(est, target, goal):
    """dB of the target over what differs from it, per clip; never above goal,
    so clips that are nearly right don't outweigh the others."""
    power = target.pow(2).sum(-1) + 1e-8
    return 10 * torch.log10(power / ((est - target).pow(2).sum(-1) + 10 ** (-goal / 10) * power))


def speech_and_pauses(est, target, n, speech_range, goal):
    """Two scores in dB that need no model of hearing, each the mean over
    the frames of n samples it applies to:

    speech  the target over what differs from it, frame by frame, so quiet
            speech counts as much as loud. Silence scores 0
    pauses  how far what differs from the target there (the noise that is
            left) stays below the clip's speech

    A frame is speech if the target in it is at most speech_range dB below its
    loudest frame. Never above goal, as in soft_snr."""
    def power(wav):
        return wav[..., :wav.shape[-1] // n * n].unflatten(-1, (-1, n)).pow(2).mean(-1)

    voice = power(target)
    speech = (voice > voice.amax(-1, keepdim=True) * 10 ** (-speech_range / 10)).float()
    level = (voice * speech).sum(-1, keepdim=True) / speech.sum(-1, keepdim=True).clamp(min=1)
    against = torch.where(speech > 0, voice, level) + 1e-10
    db = 10 * torch.log10(against / (power(est - target) + 10 ** (-goal / 10) * against))
    pause = 1 - speech
    return tuple((db * part).sum() / part.sum().clamp(min=1) for part in (speech, pause))


def below(wav, edge, sr):
    """The part of a sound below `edge` Hz, fading out over the half octave above it, without a shift in time."""
    n = 2 * wav.shape[-1]  # twice as long, so its end doesn't reach its start
    octaves = torch.log2(torch.fft.rfftfreq(n, 1 / sr, device=wav.device).clamp(min=1) / edge)
    return torch.fft.irfft(torch.fft.rfft(wav, n) * (1 - 2 * octaves).clamp(0, 1), n)[..., :wav.shape[-1]]


def late_role(late, first, target, edge, sr, goal):
    """What twomic.late_reward pays the late output for, in dB: the SNR of the
    sum below `edge`. The first output is taken as it is and gets nothing for it."""
    return soft_snr(below(first.detach() + late, edge, sr), below(target, edge, sr), goal).mean()


def even_out(model, scenes, cfg, device):
    """Sets how the late network's weights apply to the past frames (TwoOutputs.evened).
    Neighbouring frames of low sound are nearly equal, so cancelling it takes large
    weights of opposite signs, which training hardly finds. Here the weights apply to
    combinations of the frames that are unrelated and equally strong in `scenes`."""
    rows = []
    with torch.no_grad():
        for noisy, _, _ in scenes[:200]:
            spec, x = features(torch.from_numpy(as_float(noisy))[None].to(device), cfg)
            first, _ = add_late(model(x), x, spec, cfg)
            rows.append(low_past(spec, first, cfg)[0, ::7])
    rows = torch.cat(rows).double()
    power, ways = torch.linalg.eigh(rows.T @ rows / len(rows))
    even = ways * (power.clamp(min=0) + 1e-4 * power[-1]) ** -0.5
    model.evened.copy_(even.T * power.mean() ** 0.5)


class WrongWords:
    """How badly speech fits what a trained recognizer hears in the target:
    -log probability of the target's letters, in their order, per letter. A
    target without letters asks for silence, so invented speech costs too."""

    def __init__(self, recognizer):
        self.recognizer = recognizer.eval().requires_grad_(False)

    def __call__(self, est, target):
        with torch.no_grad():
            heard = self.recognizer(target)[0].argmax(-1)  # (B, frames); letter 0 is CTC's blank
        letters = [h[h != 0] for h in map(torch.unique_consecutive, heard)]
        lengths = torch.tensor([len(x) for x in letters], device=est.device)
        log_p = self.recognizer(est)[0].float().log_softmax(-1).transpose(0, 1)
        frames = torch.full((len(est),), len(log_p), device=est.device)
        cost = ctc_loss(log_p, torch.cat(letters), frames, lengths, reduction="none", zero_infinity=True)
        return (cost / lengths.clamp(min=1)).mean()


def make_recognizer(sample_rate):
    from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H as bundle
    if sample_rate != bundle.sample_rate:
        raise SystemExit(f"twomic.words_weight needs data.sample_rate = {bundle.sample_rate:.0f}")
    return bundle.get_model()


class Loss:
    """twomic's loss on a batch, and its terms for the log."""

    def __init__(self, cfg, device):
        self.cfg, self.own, self.estoi, self.words = cfg, cfg["twomic"], None, None
        if not any(self.own[f"{term}_weight"] for term in ("clarity", "frame", "snr", "speech", "pause", "words")):
            raise SystemExit("twomic.clarity_weight, frame_weight, snr_weight, speech_weight, pause_weight and "
                             "words_weight are all 0: nothing to train on")
        if self.own["late_reward"] and not self.own["late_channels"]:
            raise SystemExit("twomic.late_reward needs a late output (twomic.late_channels)")
        if self.own["clarity_weight"]:
            from torch_stoi import NegSTOILoss
            self.estoi = NegSTOILoss(sample_rate=cfg["data"]["sample_rate"], extended=True).to(device)
        if self.own["words_weight"]:
            self.words = WrongWords(make_recognizer(cfg["data"]["sample_rate"]).to(device))

    def __call__(self, model, noisy, target):
        stft, own, late = self.cfg["stft"], self.own, None
        if own["late_reward"]:
            spec, x = features(noisy, self.cfg)
            first, late = add_late(model(x), x, spec, self.cfg)
            pred = first + late
            first, late = (synthesis(part, stft, noisy.shape[-1]) for part in (first, late))
            est = first + late
        else:
            est, pred, x = run_model(model, noisy, self.cfg)
        goal = target_frames(analysis(target, stft["n_fft"], stft), self.cfg)
        terms = {"frames": sum_loss(pred, goal, self.cfg) if own["late_channels"] else loss_fn(pred, x, goal, self.cfg)}
        total = own["frame_weight"] * terms["frames"] / own["frame_scale"]
        if self.estoi is not None:
            terms["estoi"] = -self.estoi(est, target).mean()
            total = total + own["clarity_weight"] * (1 - terms["estoi"]) / own["clarity_scale"]
        if own["snr_weight"]:
            terms["snr"] = soft_snr(est, target, own["snr_goal"]).mean()
            total = total + own["snr_weight"] * (own["snr_goal"] - terms["snr"]) / own["snr_scale"]
        if own["speech_weight"] or own["pause_weight"]:
            scores = speech_and_pauses(est, target, round(own["speech_frame"] * self.cfg["data"]["sample_rate"]),
                                       own["speech_range"], own["snr_goal"])
            for name, value in zip(("speech", "pause"), scores):
                terms[name] = value
                total = total + own[f"{name}_weight"] * (own["snr_goal"] - value) / own["snr_scale"]
        if late is not None:
            terms["late_low"] = late_role(late, first, target, own["late_range"], self.cfg["data"]["sample_rate"],
                                          own["snr_goal"])
            total = total + own["late_reward"] * (own["snr_goal"] - terms["late_low"]) / own["snr_scale"]
        if self.words is not None:
            terms["words"] = self.words(est, target)
            total = total + own["words_weight"] * terms["words"] / own["words_scale"]
        return total, terms


def validate(model, scenes, criterion, device):
    """Mean loss over whole scenes, one at a time; with twomic.loop many at a
    time, since that runs frame by frame."""
    total = 0.0
    with torch.no_grad():
        if criterion.own["loop"] and len({n.shape for n, _, _ in scenes}) == 1:
            for i in range(0, len(scenes), VAL_AT_ONCE):
                some = scenes[i:i + VAL_AT_ONCE]
                noisy, target = (torch.from_numpy(as_float(np.stack(w))).to(device) for w in list(zip(*some))[::2])
                total += criterion(model, noisy, target)[0].item() * len(some)
            return total / len(scenes)
        for noisy, _, target in scenes:
            total += criterion(model, *(torch.from_numpy(as_float(w))[None].to(device) for w in (noisy, target)))[0].item()
    return total / len(scenes)


def train(cfg):
    tr = cfg["train"]
    out_dir = resolve_path(cfg["twomic"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = Progress(cfg["twomic"]["resume"], out_dir, cfg)
    log_output(out_dir / "log.txt", progress.log or tr["init_from"])
    if tr["seed"] >= 0:
        random.seed(tr["seed"])
        torch.manual_seed(tr["seed"])
    device, fresh = get_device(cfg), False
    print(f"Using device: {describe_device(device)}")
    if tr["init_from"]:
        asked = {k: v for k, v in cfg["twomic"].items() if k in ("late_channels", "late_frames", "late_taps", "late_bins")}
        model, cfg = load_checkpoint(resolve_path(tr["init_from"]), cfg, device)
        if asked["late_channels"] and not cfg["twomic"]["late_channels"]:
            cfg["twomic"].update(asked)
            model, fresh = with_late(model, cfg).to(device), True
    else:
        model = make_model(cfg).to(device)
    print_config(cfg, ("twomic", "target", "scene", "stft", "model", "tcn", "train", "pesq"))
    print(describe(cfg))
    scenes, val = (with_target(load_scenes(cfg, split, tr[f"max_{split}"], only_used=True), cfg) for split in ("train", "val"))
    release_freed_memory()
    crop, size = round(cfg["pesq"]["crop_seconds"] * cfg["data"]["sample_rate"]), cfg["pesq"]["batch_size"]
    scenes = [s for s in scenes if s[0].shape[1] >= crop]
    if len(scenes) < size:
        raise SystemExit(f"{len(scenes)} training scenes of at least pesq.crop_seconds don't fill a batch of {size}")
    print(f"  train: {len(scenes)} scenes   val: {len(val)} scenes\n"
          f"  {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    if cfg["twomic"]["late_only"]:
        if not cfg["twomic"]["late_channels"] or not tr["init_from"]:
            raise SystemExit("twomic.late_only needs a late output (twomic.late_channels) and a trained first one "
                             "(train.init_from)")
        model.first.requires_grad_(False)
    if cfg["twomic"]["late_taps"] and cfg["twomic"]["late_channels"] and (fresh or not tr["init_from"]):
        even_out(model, scenes, cfg, device)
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
            noisy, clean, target = batch_of([scenes[n] for n in order[i:i + size]], crop, device)
            noisy = swap_in_clean(noisy, clean, tr["clean_share"])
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
        val_loss = validate(model, val, criterion, device)
        done = max(1, len(batches) - skipped)
        print(f"epoch {epoch:3d}  " + "  ".join(f"{name}={value / done:.5f}" for name, value in sums.items())
              + f"  val_loss={val_loss:.5f}  lr={lr:.1e}" + describe_grad_norms(grad_norms, tr["grad_clip"])
              + (f"  (skipped {skipped} non-finite batches)" if skipped else ""), flush=True)
        saver.epoch_done(model, cfg, epoch, val_loss)
        if epoch < tr["epochs"]:
            progress.save(model, opt, saver, order, epoch)
    saver.finish(model, cfg, out_dir / "model.pt", tr["epochs"], val_loss)
    progress.finished()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    train(load_settings(ap.parse_args().set))


if __name__ == "__main__":
    main()
