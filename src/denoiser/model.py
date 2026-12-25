"""Building the network the settings ask for, and checkpoints that
remember the settings they were trained with."""
import copy
import math
import sys
from typing import Any
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import MODEL_SECTIONS, SETTINGS, UNCHECKED, check_kind, check_range, merge, resolve_path
from .nets import MLP, TCN
from .filterbank import describe_filterbank
from .snn.nets import LIFNet
from .pipeline import check_stft, filterbank, hop, io_sizes, is_complex, n_freq, out_activation


def make_model(cfg):
    check_stft(cfg)
    n_in, n_out = io_sizes(cfg)
    act = out_activation(cfg)
    if cfg["model"]["type"] == "tcn":
        tcn = cfg["tcn"]
        model = TCN(n_in, n_out, tcn["channels"], tcn["kernel"], tuple(tcn["dilations"]), act)
        last = model.out
    elif cfg["model"]["type"] == "snn":
        snn = cfg["snn"]
        model = LIFNet(n_in, n_out, tuple(snn["hidden"]), snn["recurrent"], snn["decay"], snn["readout_decay"],
                       snn["learn_decay"], snn["threshold"], snn["surrogate_slope"], snn["steps_per_frame"], act,
                       snn["skip"], snn["norm"], snn["init_gain"], snn["spiking"], snn["surrogate"])
        last = model
    else:
        model = MLP(n_in, n_out, tuple(cfg["model"]["hidden"]), act)
        last = model.net[-2]
    if is_complex(cfg):
        # Start out close to a mask of 1 + 0j, i.e. passing the noisy audio
        # through: a mask near 0 would give near-silent output, where the
        # PESQ loss isn't finite
        with torch.no_grad():
            last.bias[:n_freq(cfg)] = 1
            last.bias[n_freq(cfg):] = 0
    return model


def describe_net(cfg):
    n_in, n_out = io_sizes(cfg)
    if cfg["model"]["type"] == "tcn":
        tcn = cfg["tcn"]
        history = (tcn["kernel"] - 1) * sum(tcn["dilations"])
        ms = history * hop(cfg) / cfg["data"]["sample_rate"] * 1000
        return (f"tcn {n_in} -> {tcn['channels']} channels x {len(tcn['dilations'])} blocks "
                f"(dilations {tcn['dilations']}) -> {n_out}, sees {history + 1} frames "
                f"({ms:.0f} ms of history)")
    if cfg["model"]["type"] == "snn":
        snn = cfg["snn"]
        return (f"snn {n_in} -> {' -> '.join(map(str, snn['hidden']))} {'spiking' if snn['spiking'] else 'smooth (not spiking)'} neurons"
                f"{' (recurrent)' if snn['recurrent'] else ''}{', skip connections' if snn['skip'] else ''}"
                f"{', normalised' if snn['norm'] else ''} -> {n_out}, "
                f"{snn['steps_per_frame']} time step(s) per frame")
    return f"mlp {n_in} -> {' -> '.join(map(str, cfg['model']['hidden']))} -> {n_out}"


def describe_model(cfg):
    stft = cfg["stft"]
    sr = cfg["data"]["sample_rate"]
    bank = filterbank(cfg)
    if bank is not None:
        fb = {"filters": bank.enc.out_channels, "kernel": bank.kernel, "stride": bank.stride, "relu": bank.relu}
        return (f"{cfg['model']['output']} {describe_net(cfg)}; frozen "
                f"{describe_filterbank(fb, sr)} from {cfg['model']['filterbank']}")
    long = (f", long window {stft['n_fft'] * stft['long_factor']} samples "
            f"({stft['n_fft'] * stft['long_factor'] / sr * 1000:.0f} ms)" if stft["long_factor"] else "")
    return (f"{cfg['model']['output']} {describe_net(cfg)}; "
            f"{'causal' if stft['causal'] else 'centred'} frames of {stft['n_fft']} samples "
            f"({stft['n_fft'] / sr * 1000:.0f} ms), hop {stft['hop']}{long}")


def save_checkpoint(model, cfg, path, **info):
    """Writes the model and the settings needed to rebuild it, plus `info`
    (e.g. epoch=, val_PESQ=) to say which model it is (see write_checkpoint)."""
    stored = {s: cfg[s] for s in MODEL_SECTIONS}
    stored["data"] = {"sample_rate": cfg["data"]["sample_rate"]}  # the rate it was trained at
    write_checkpoint({"config": stored, "state_dict": model.state_dict(), "info": info}, path)


def write_checkpoint(checkpoint: dict[str, Any], path: str | Path) -> None:
    """Writes `checkpoint` under a temporary name and then renames it, so an
    interrupted save never leaves a half-written checkpoint, and a file linked
    to this path (see CheckpointSaver.finish) is replaced, not changed."""
    tmp = write_temporary(checkpoint, path)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)  # only still there if the rename failed


def temporary_name(path: str | Path, kind: str) -> Path:
    """A name next to `path` that is new each time, so two saves to one path at
    once never use the same one."""
    path = Path(path)
    return path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.{kind}")


def write_temporary(checkpoint: dict[str, Any], path: str | Path) -> Path:
    """Writes `checkpoint` under a temporary name next to `path` and returns
    that name. A failed save removes the file."""
    tmp = temporary_name(path, "tmp")
    try:
        with open(tmp, "xb") as f:
            torch.save(checkpoint, f)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp


def link_unless_taken(source: Path, path: Path) -> bool:
    """Gives the file `source` the name `path` too, unless a file has that
    name: a hard link never replaces one, unlike a rename. Returns whether it did."""
    try:
        os.link(source, path)
    except FileExistsError:
        return False
    return True


def checkpoint_info(path: str | Path) -> dict[str, Any]:
    """A checkpoint's info (epoch, validation score, test scores, ...), without
    building the model. An old checkpoint that holds only weights has none: {}."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint.get("info", {}) if "state_dict" in checkpoint else {}


@dataclass(frozen=True)
class ReadCheckpoint:
    """A checkpoint as load_for_scores read it, to build the model from
    (load_checkpoint's `checkpoint`) and to write back with save_test_scores."""
    path: Path  # the file itself: a symlink is followed
    checkpoint: dict[str, Any]
    stamp: tuple[int, int, int]  # the file's inode, mtime and size when it was read


def file_stamp(stat: os.stat_result) -> tuple[int, int, int]:
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def load_for_scores(path: str | Path) -> ReadCheckpoint:
    """Reads the checkpoint at `path` once, for the evaluation and for
    save_test_scores, so the scores are stored with the weights that were
    scored. Stops before the evaluation rather than after it for an old
    checkpoint that holds only weights (it has no place for them), and for a
    folder where it can't make a hard link (save_test_scores needs one)."""
    path = Path(path).resolve()
    with open(path, "rb") as f:
        stamp = file_stamp(os.fstat(f.fileno()))
        checkpoint = torch.load(f, map_location="cpu", weights_only=True)
    if "state_dict" not in checkpoint:
        raise SystemExit(f"{path} holds only weights (an old checkpoint): it can't store test scores")
    probe = temporary_name(path, "link")
    try:
        os.link(path, probe)
    except OSError as e:
        raise SystemExit(f"Can't make a hard link in {path.parent} ({e}), so the test scores can't be stored there")
    probe.unlink()
    return ReadCheckpoint(path, checkpoint, stamp)


def save_test_scores(read: ReadCheckpoint, test: dict[str, Any]) -> bool:
    """Writes the checkpoint `read` back with info["test"] = test; everything
    else in it stays as it was. Returns False, and leaves the file as it is,
    if it isn't the one that was read any more (e.g. a training run saved a
    newer model to it), so a newer checkpoint is never replaced by the older
    one, also when it's saved while this runs: the file is moved aside and
    compared, and the new one only takes its name if no other file took it
    meanwhile. For that moment the name is missing."""
    path = read.path
    tmp = write_temporary({**read.checkpoint, "info": {**read.checkpoint.get("info", {}), "test": test}}, path)
    aside = temporary_name(path, "aside")
    try:
        try:
            os.rename(path, aside)
        except FileNotFoundError:
            return False
        if file_stamp(os.stat(aside)) != read.stamp:
            link_unless_taken(aside, path)  # a newer one: back in its place, unless an even newer one took it
            return False
        return link_unless_taken(tmp, path)
    finally:
        if aside.exists() and not os.path.lexists(path):  # stopped before the name was given back
            link_unless_taken(aside, path)
        tmp.unlink(missing_ok=True)
        aside.unlink(missing_ok=True)


class CheckpointSaver:
    """Saves checkpoints during training, after each epoch's validation,
    besides the final model.pt. train.save_checkpoints picks which:
      0 = none, 1 = every epoch (epoch_NNN.pt), 2 = the best so far (best.pt),
      3 = the 3 best (best_epoch_NNN.pt; the worst of them is deleted)
    `higher_is_better` says which way the validation score `metric` goes. A
    score that isn't a number (nan, inf: a run that broke down) is never the
    best. Each file records its epoch and score (checkpoint["info"])."""

    MODES = (0, 1, 2, 3)
    PATTERNS = {1: "epoch_*.pt", 2: "best.pt", 3: "best_epoch_*.pt"}

    def __init__(self, mode, out_dir, higher_is_better, metric="val", keep=3):
        if mode not in self.MODES:
            raise SystemExit(f"train.save_checkpoints must be one of {self.MODES}, got {mode!r}")
        self.mode, self.out_dir, self.keep, self.metric = mode, Path(out_dir), keep, metric
        self.sign = 1 if higher_is_better else -1
        self.best = []  # (score, epoch, path) of the checkpoints kept, best first
        self.last = None  # (epoch, path) of the file holding the latest epoch's model, if saved
        old = sorted(self.out_dir.glob(self.PATTERNS[mode])) if mode else []
        if old:
            print(f"Note: {self.out_dir} already has {', '.join(p.name for p in old)} from an earlier run; "
                  f"files this run doesn't overwrite are left as they are")

    def better(self, score, than):
        """Whether `score` is better than `than` (None: nothing yet)."""
        if not math.isfinite(score):
            return False
        return than is None or not math.isfinite(than) or self.sign * score > self.sign * than

    def epoch_done(self, model, cfg, epoch, score):
        self.last = None
        if self.mode == 1:
            self._save(model, cfg, self.out_dir / f"epoch_{epoch:03d}.pt", epoch, score)
        elif self.mode == 2:
            if self.better(score, self.best[0][0] if self.best else None):
                self.best = [(score, epoch, self.out_dir / "best.pt")]
                self._save(model, cfg, self.best[0][2], epoch, score)
        elif self.mode == 3:
            if self.better(score, None if len(self.best) < self.keep else self.best[-1][0]):
                path = self.out_dir / f"best_epoch_{epoch:03d}.pt"
                self._save(model, cfg, path, epoch, score)
                self.best.append((score, epoch, path))
                self.best.sort(key=lambda b: -self.sign * b[0])
                for _, _, old in self.best[self.keep:]:
                    old.unlink(missing_ok=True)
                del self.best[self.keep:]

    def finish(self, model, cfg, path, epoch, score):
        """Writes the final model to `path`. If the last epoch's model is
        already in a checkpoint (it was the best, or every epoch is kept),
        `path` becomes a second name of that file (a hard link, or a copy
        where the file system has none) instead of a second copy of it."""
        path = Path(path)
        if self.last is not None and self.last[0] == epoch and self.last[1].exists():
            tmp = path.with_name(path.name + ".tmp")
            tmp.unlink(missing_ok=True)
            try:
                os.link(self.last[1], tmp)
            except OSError:
                shutil.copyfile(self.last[1], tmp)
            os.replace(tmp, path)
            print(f"Saved model to {path} (the same file as {self.last[1].name}: the last epoch was kept)")
        else:
            save_checkpoint(model, cfg, path, epoch=epoch, **{self.metric: score})
            print(f"Saved model to {path}")
        if self.mode in (2, 3) and self.best:
            print("  best: " + ", ".join(f"{p.name} = epoch {e} ({self.metric} {s:.4f})"
                                        for s, e, p in self.best))

    def _save(self, model, cfg, path, epoch, score):
        save_checkpoint(model, cfg, path, epoch=epoch, **{self.metric: score})
        self.last = (epoch, path)
        print(f"  saved {path.name}")


def make_optimizer(model: torch.nn.Module, train: dict[str, Any]) -> torch.optim.Optimizer:
    """The optimizer of the [train] settings: train.optimizer ("adam" or "adamw") at train.lr.
    train.weight_decay applies to the weight matrices only (parameters with two or more
    dimensions). Biases and per-neuron values, such as the spiking neurons' learned decays, are
    left alone: decaying those would push every neuron toward forgetting."""
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": matrices, "weight_decay": train["weight_decay"]},
              {"params": others, "weight_decay": 0.0}]
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    return optimizers[train["optimizer"]](groups, lr=train["lr"])


def clip_gradients(model: torch.nn.Module, max_norm: float) -> torch.Tensor:
    """Total norm of the gradients (2-norm over all of them) before any clipping, as a 0-dim
    tensor on the gradients' device, so reading it doesn't wait for the GPU at every step.
    max_norm > 0 scales them down to that norm when they're larger; 0 only measures, so the
    gradients and the run stay exactly as without it. A non-finite norm can't be clipped
    (max_norm / inf = 0, and inf * 0 = nan): the caller skips that step instead."""
    if max_norm > 0:
        return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))


def describe_grad_norms(norms: list[torch.Tensor], max_norm: float) -> str:
    """'grad_norm=1.23' for an epoch's norms, plus the share of clipped batches when clipping
    is on. The norms are read back here, once per epoch."""
    if not norms:
        return ""
    values = torch.stack([n.detach().float().cpu() for n in norms])
    text = f"  grad_norm={values.mean().item():.3g}"
    if max_norm > 0:
        text += f" (clipped {(values > max_norm).float().mean().item():.0%})"
    return text


class LrSchedule:
    """The lr of each training step (batch), from the [train] settings:
    first warmup_steps rising linearly to lr, then
      "step": StepLR, lr times lr_gamma every lr_step epochs (lr_step = 0: constant)
      "wsd":  warmup-stable-decay, lr until the last decay_share of the steps,
              then a cosine down to lr_end at the last step"""

    def __init__(self, tr, steps_per_epoch):
        self.tr, self.steps_per_epoch = tr, steps_per_epoch
        self.total = tr["epochs"] * steps_per_epoch
        self.decay_start = self.total - round(self.total * tr["decay_share"])

    def lr(self, step):
        tr = self.tr
        if step < tr["warmup_steps"]:
            return tr["lr"] * (step + 1) / tr["warmup_steps"]
        if tr["lr_schedule"] == "step":
            epoch = step // self.steps_per_epoch
            return tr["lr"] * tr["lr_gamma"] ** (epoch // tr["lr_step"] if tr["lr_step"] else 0)
        if step < self.decay_start:
            return tr["lr"]
        t = (step + 1 - self.decay_start) / (self.total - self.decay_start)  # just above 0 .. 1
        return tr["lr_end"] + (tr["lr"] - tr["lr_end"]) * 0.5 * (1 + math.cos(math.pi * t))

    def set(self, opt, step):
        """Sets step's lr on the optimizer and returns it."""
        lr = self.lr(step)
        for group in opt.param_groups:
            group["lr"] = lr
        return lr


def stored_defaults(stored: dict[str, Any]) -> dict[str, Any]:
    """Fills in, in place, the model settings a checkpoint's stored config lacks because it was
    saved before they existed, with the values it was trained with. Returns stored."""
    stored["model"].setdefault("type", "mlp")  # saved before there was a choice
    # complex_mask checkpoints from before these settings: real/imag input only, no limit
    stored["model"].setdefault("mag_input", False)
    stored["model"].setdefault("mask_bound", 0)
    stored["model"].setdefault("filterbank", "")  # saved before it could replace the STFT
    return stored


def load_checkpoint(path: str | Path, cfg: dict[str, Any], device: torch.device,
                    checked: bool = True, adopt_rate: bool = False,
                    checkpoint: dict[str, Any] | None = None) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuilds the model from a checkpoint. Its stored settings replace the
    stft/model settings of cfg; returns (model, cfg used). Stops if a stored
    setting has a value SETTINGS doesn't allow. With checked=False
    (--unchecked-settings) a number outside its limits only gives a warning,
    to load a checkpoint saved before that limit; a wrong type or choice stops.
    Stops if the checkpoint was trained at another sample rate than cfg's, since
    the caller reads its audio at cfg's rate; with adopt_rate=True cfg takes the
    checkpoint's rate instead (for a caller that reads its audio after loading).
    Older checkpoints don't store the rate and keep cfg's. `checkpoint`: the
    file's contents, if they were read already (left unchanged); `path` then
    only names it in messages."""
    if checkpoint is None:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    else:
        checkpoint = copy.deepcopy(checkpoint)  # the settings below are changed in place
    cfg = copy.deepcopy(cfg)
    if "state_dict" in checkpoint:
        stored = stored_defaults(checkpoint["config"])
        # these settings skip load_config, so they're checked here; settings that no longer exist are left alone
        wrong_kind: list[str] = []
        out_of_range: list[str] = []
        for section, keys in stored.items():
            for key, value in keys.items():
                setting = SETTINGS.get(section, {}).get(key)
                if setting is None:
                    continue
                name = f"{section}.{key}"
                if problem := check_kind(name, value, setting):
                    wrong_kind.append(problem)
                elif problem := check_range(name, value, setting):
                    out_of_range.append(problem)
        if wrong_kind or (out_of_range and checked):
            hint = "" if wrong_kind else f"\n(to load it anyway, run with {UNCHECKED})"
            raise SystemExit(f"{path} holds settings SETTINGS doesn't allow:\n  "
                             + "\n  ".join([*wrong_kind, *out_of_range]) + hint)
        if out_of_range:
            print(f"Warning, {path} holds settings SETTINGS doesn't allow:\n  " + "\n  ".join(out_of_range),
                  file=sys.stderr)
        trained_at = stored.pop("data", {}).get("sample_rate", cfg["data"]["sample_rate"])
        if trained_at != cfg["data"]["sample_rate"]:
            if not adopt_rate:
                raise SystemExit(f"{path} was trained at {trained_at} Hz, configured {cfg['data']['sample_rate']} Hz: "
                                 f"pass --set data.sample_rate={trained_at}")
            print(f"{path} was trained at {trained_at} Hz: using that rate, not the configured "
                  f"{cfg['data']['sample_rate']} Hz")
            cfg["data"]["sample_rate"] = trained_at
        merge(cfg, stored)
        state = checkpoint["state_dict"]
    else:
        state = legacy_settings(dict(checkpoint), cfg)
    model = make_model(cfg)
    model.load_state_dict(state)
    return model.to(device), cfg


def initial_model(cfg: dict[str, Any], device: torch.device, path: str,
                  checked: bool = True) -> tuple[torch.nn.Module, dict[str, Any]]:
    """The model a training run starts from: a fresh one if path is "", else
    that checkpoint, whose stft/model settings then replace cfg's (the
    features have to match the ones it was trained on). Returns (model, cfg).
    `checked` as in load_checkpoint; stops if it was trained at another sample rate."""
    if not path:
        return make_model(cfg).to(device), cfg
    print(f"Starting from {path} (its stft/model settings replace the configured ones)")
    return load_checkpoint(resolve_path(path), cfg, device, checked)


def legacy_settings(state, cfg):
    """Checkpoints from the old main*.py scripts only hold weights. Their
    settings are inferred from the layer sizes (all used centred frames);
    the hop isn't stored anywhere, so it is taken from cfg."""
    weights = [w for name, w in state.items() if name.endswith(".weight")]
    n_in, n_out = weights[0].shape[1], weights[-1].shape[0]
    long_factor = int(state.pop("long_factor", 0))  # main_memory.py stored it as a buffer
    if long_factor:
        output, n_freq = "magnitude", n_out
    elif n_in == n_out and n_out % 2 == 0:
        output, n_freq = "complex_mask", n_out // 2
    else:
        output, n_freq = "magnitude", n_out
    merge(cfg, {
        "stft": {"n_fft": 2 * (n_freq - 1), "long_factor": long_factor, "causal": False},
        "model": {"type": "mlp", "output": output, "hidden": [w.shape[0] for w in weights[:-1]],
                  "mag_input": False, "mask_bound": 0},
    })
    print(f"  old checkpoint without settings: assuming hop {cfg['stft']['hop']} "
          f"(pass --set stft.hop=... if it was trained with another)")
    return state
