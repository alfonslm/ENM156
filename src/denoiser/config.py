"""
Settings layers, lowest precedence first:
  1. config.toml (shared defaults)
  2. config.local.toml (personal, git-ignored)
  3. --config FILE and --set section.key=value, in the order given

Every layer is checked against SETTINGS: unknown settings and invalid values stop
the run (SystemExit). --unchecked-settings lets unknown settings through with a
warning, for one run, to try a setting before adding it to SETTINGS and config.toml.
It is a flag, never a setting, so it can't stay on by mistake. It never lets an
invalid value of a setting in SETTINGS through, so code can rely on those values.

A training run saves its settings to config.toml in its output folder, so
--config runs/<run>/config.toml repeats its settings.
"""
import argparse
import difflib
import json
import math
import os
import re
import shlex
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import torch

from .snn.neurons import SURROGATES


@dataclass(frozen=True, slots=True)
class Setting:
    """Constraints on accepted values of a setting.
      kind     type or tuple of types when several are allowed; float accepts int, int rejects bool
      item     for a list: the type of each element
      choices  tuple of allowed values for Enum-like behaviour
      minimum  lowest value for a number, or each number in a list (inclusive)
      maximum  highest value for a number, or each number in a list (inclusive)
      check    checks any other handmade rule, returns a problem message or None"""
    kind: type | tuple[type, ...]
    item: type | None = None
    choices: tuple[object, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    check: Callable[[Any], str | None] | None = None


def _is_kind(value: object, kind: type | tuple[type, ...]) -> bool:
    for k in kind if isinstance(kind, tuple) else (kind,):
        if k is float:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return True
        elif k is int:
            if isinstance(value, int) and not isinstance(value, bool):
                return True
        elif isinstance(value, k):
            return True
    return False


def _kind_name(kind: type | tuple[type, ...]) -> str:
    return " or ".join(k.__name__ for k in (kind if isinstance(kind, tuple) else (kind,)))


def check_value(path: str, value: object, setting: Setting) -> str | None:
    """What is wrong with `value` for the setting `path` ("section.key"), or None if it's valid."""
    return check_kind(path, value, setting) or check_range(path, value, setting)


def check_kind(path: str, value: object, setting: Setting) -> str | None:
    """The type and choices part of check_value. Nothing lets these problems through."""
    if not _is_kind(value, setting.kind):
        return f"{path} must be {_kind_name(setting.kind)}, got {value!r} ({type(value).__name__})"
    if isinstance(value, list) and setting.item is not None:
        for i, element in enumerate(value):
            if not _is_kind(element, setting.item):
                return (f"{path}[{i}] must be {_kind_name(setting.item)}, "
                        f"got {element!r} ({type(element).__name__})")
    if setting.choices is not None and value not in setting.choices:
        return f"{path} must be one of {', '.join(map(repr, setting.choices))}, got {value!r}"
    return None


def check_range(path: str, value: object, setting: Setting) -> str | None:
    """The limits part of check_value (finite, minimum, maximum, the setting's own check),
    for a value check_kind accepts."""
    for number in value if isinstance(value, list) else (value,):
        if not isinstance(number, (int, float)) or isinstance(number, bool):
            continue
        if isinstance(number, float) and not math.isfinite(number):  # nan, inf; an int is always finite
            return f"{path} must be a finite number, got {number!r}"
        if setting.minimum is not None and number < setting.minimum:
            return f"{path} must be at least {setting.minimum}, got {number!r}"
        if setting.maximum is not None and number > setting.maximum:
            return f"{path} must be at most {setting.maximum}, got {number!r}"
    if setting.check is not None and (problem := setting.check(value)):
        return f"{path} {problem}, got {value!r}"
    return None


def positive(value: float) -> str | None:
    return None if value > 0 else "must be greater than 0"


def blank_or_count(value: int | str) -> str | None:
    """For a clip count where "" means all, like 0 does."""
    return None if value == "" or isinstance(value, int) else 'must be a number or ""'


MODEL_TYPES = ("mlp", "tcn", "snn")
OUTPUTS = ("magnitude", "mask", "complex_mask")
LR_SCHEDULES = ("step", "wsd")
OPTIMIZERS = ("adam", "adamw")
CHECKPOINT_MODES = (0, 1, 2, 3)

# Every setting there is, by [section] and key, and the values it may hold.
# The defaults, and what each setting does, are in config.toml.
SETTINGS: dict[str, dict[str, Setting]] = {
    "data": {
        "voicebank_dir": Setting(str),
        "train_dir": Setting(str),
        "val_dir": Setting(str),
        "test_dir": Setting(str),
        "dns4_dir": Setting(str),
        "dnsmos_model": Setting(str),
        "sample_rate": Setting(int, minimum=1),
        "audio_cache": Setting(str),
        "device": Setting(str),
        "audio_device": Setting(str),
        "vram_fraction": Setting(float, maximum=1, check=positive),
    },
    "stft": {
        "n_fft": Setting(int, minimum=2),
        "hop": Setting(int, minimum=1),
        "long_factor": Setting(int, minimum=0),
        "causal": Setting(bool),
    },
    "model": {
        "type": Setting(str, choices=MODEL_TYPES),
        "hidden": Setting(list, item=int, minimum=1),
        "output": Setting(str, choices=OUTPUTS),
        "compress": Setting(float, check=positive),
        "mag_weight": Setting(float, minimum=0, maximum=1),
        "mag_input": Setting(bool),
        "mask_bound": Setting(float, minimum=0),
        "filterbank": Setting(str),
    },
    "tcn": {
        "channels": Setting(int, minimum=1),
        "kernel": Setting(int, minimum=1),
        "dilations": Setting(list, item=int, minimum=1),
    },
    "snn": {
        "hidden": Setting(list, item=int, minimum=1),
        "recurrent": Setting(bool),
        "decay": Setting(float, minimum=0, maximum=1),  # the neurons clamp it to 0.0001..0.9999
        "readout_decay": Setting(float, minimum=0, maximum=1),
        "learn_decay": Setting(bool),
        "threshold": Setting(float, check=positive),
        "surrogate_slope": Setting(float, check=positive),
        "surrogate": Setting(str, choices=SURROGATES),
        "steps_per_frame": Setting(int, minimum=1),
        "skip": Setting(bool),
        "norm": Setting(bool),
        "init_gain": Setting(float, check=positive),
        "spiking": Setting(bool),
        "rate_weight": Setting(float, minimum=0),
    },
    "train": {
        "epochs": Setting(int, minimum=1),
        "lr": Setting(float, check=positive),
        "optimizer": Setting(str, choices=OPTIMIZERS),
        "weight_decay": Setting(float, minimum=0),
        "lr_schedule": Setting(str, choices=LR_SCHEDULES),
        "warmup_steps": Setting(int, minimum=0),
        "lr_step": Setting(int, minimum=0),
        "lr_gamma": Setting(float, check=positive),
        "decay_share": Setting(float, minimum=0, maximum=1),
        "lr_end": Setting(float, minimum=0),
        "batch_size": Setting(int, minimum=1),
        "crop_frames": Setting(int, minimum=1),
        "grad_clip": Setting(float, minimum=0),
        "max_train": Setting(int, minimum=0),
        "max_val": Setting(int, minimum=0),
        "train_every": Setting(int, minimum=1),
        "val_every": Setting(int, minimum=1),
        "seed": Setting(int, minimum=-1),
        "clean_share": Setting(float, minimum=0, maximum=1),
        "num_samples": Setting(int, minimum=0),
        "output_dir": Setting(str),
        "save_checkpoints": Setting(int, choices=CHECKPOINT_MODES),
        "init_from": Setting(str),
    },
    "filterbank": {
        "filters": Setting(int, minimum=1),
        "kernel": Setting(int, minimum=1),
        "stride": Setting(int, minimum=1),
        "relu": Setting(bool),
        "epochs": Setting(int, minimum=1),
        "lr": Setting(float, check=positive),
        "lr_end": Setting(float, check=positive),  # the lr decay divides by lr and takes a root
        "batch_size": Setting(int, minimum=1),
        "crop_seconds": Setting(float, check=positive),
        "max_train": Setting((int, str), minimum=0, check=blank_or_count),
        "max_val": Setting((int, str), minimum=0, check=blank_or_count),
        "pesq_weight": Setting(float, minimum=0),
        "output_dir": Setting(str),
    },
    "mix": {
        "vctk_dir": Setting(str),
        "demand_dir": Setting(str),
        "voicebank_logs": Setting(str),
        "vctk_mic": Setting(str, choices=("mic1", "mic2")),
        "vctk_level": Setting(float),
        "seconds": Setting(float, check=positive),
        "snr_min": Setting(float),
        "snr_max": Setting(float),
        "voicebank_passes": Setting(int, minimum=1),
        "vctk_passes": Setting(int, minimum=1),
        "val_speakers": Setting(int, minimum=0),
        "val_noise_share": Setting(float, minimum=0, maximum=1),
        "pause_min": Setting(float, minimum=0),
        "pause_max": Setting(float, minimum=0),
        "crossfade": Setting(float, minimum=0),
        "seed": Setting(int),
    },
    "pesq": {
        "pesq_weight": Setting(float, minimum=0),
        "mse_weight": Setting(float, minimum=0),
        "mse_scale": Setting(float, check=positive),  # divides the MSE term
        "stoi_weight": Setting(float, minimum=0),
        "stoi_scale": Setting(float, check=positive),
        "init_from": Setting(str),
        "batch_size": Setting(int, minimum=1),
        "crop_seconds": Setting(float, check=positive),
        "crop_step": Setting(float, check=positive),
    },
    "energy": {  # pJ per operation, for evaluate.py's cost estimate (src/denoiser/snn/stats.py)
        "mac": Setting(float, minimum=0),
        "synop": Setting(float, minimum=0),
        "neuron_update": Setting(float, minimum=0),
        "fft_mac": Setting(float, minimum=0),
        "memory_bit": Setting(float, minimum=0),
    },
}


def find_root() -> Path:
    """The repository: the closest folder above this file that holds config.toml."""
    for folder in Path(__file__).resolve().parents:
        if (folder / "config.toml").is_file():
            return folder
    raise FileNotFoundError(f"no config.toml in any folder above {Path(__file__).resolve()}")


ROOT = find_root()
GLOBAL_CONFIG = ROOT / "config.toml"
LOCAL_CONFIG = ROOT / "config.local.toml"
MODEL_SECTIONS = ("stft", "model", "tcn", "snn")  # what a checkpoint stores to rebuild the model (plus data.sample_rate)


def merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Overrides `base` with `overrides` in place, section by section, and returns it."""
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def _did_you_mean(name: str, known: Sequence[str], form: str = "{}") -> str:
    close = difflib.get_close_matches(name, known, n=1)
    return f"; did you mean {form.format(close[0])}?" if close else ""


@dataclass(frozen=True, slots=True)
class Problem:
    """One problem in a layer of settings.
      message  what is wrong and where it came from
      unknown  True for a setting or section SETTINGS doesn't have, which UNCHECKED
               lets through; every other problem always stops the run"""
    message: str
    unknown: bool = False


def _is_bare(name: str) -> bool:
    """Whether `name` can be written to a run's config.toml as it is."""
    return re.fullmatch(r"[A-Za-z0-9_-]+", name) is not None


def _is_plain(value: object) -> bool:
    """Whether `value` is a string, a number, true/false, or a list of those."""
    if isinstance(value, list):
        return all(_is_plain(element) for element in value)
    return isinstance(value, (bool, int, float, str))


def _check_unknown(path: str, key: str, value: object, source: str) -> str | None:
    """What stops the unknown setting `path` from being saved in a run's config.toml, or None."""
    if not _is_bare(key):
        return f"{path} can't be a setting name: only letters, digits, _ and - (from {source})"
    if not _is_plain(value):
        return (f"{path} must be a string, a number, true/false or a list of those, "
                f"got {value!r} (from {source})")
    return None


def check_layer(layer: Mapping[str, Any], source: str) -> list[Problem]:
    """Problems in one layer (a file or --set item), in the order found, each naming its
    source: unknown sections and settings (with the closest real name), values SETTINGS
    doesn't allow, and names or values a run's config.toml can't hold."""
    paths = [f"{section}.{key}" for section, keys in SETTINGS.items() for key in keys]
    problems: list[Problem] = []
    for section, keys in layer.items():
        if not isinstance(keys, dict):
            problems.append(Problem(
                f"{section} must be a [section] of settings, not a single value (from {source})"))
            continue
        known = SETTINGS.get(section)
        if known is None:
            suggestion = _did_you_mean(section, list(SETTINGS), "[{}]")
            problems.append(Problem(f"unknown section [{section}] (from {source}){suggestion}", unknown=True))
            if not _is_bare(section):
                problems.append(Problem(
                    f"[{section}] can't be a section name: only letters, digits, _ and - (from {source})"))
        for key, value in keys.items():
            path = f"{section}.{key}"
            if known is None or key not in known:
                if known is not None:
                    suggestion = _did_you_mean(path, paths)
                    problems.append(Problem(f"unknown setting {path} (from {source}){suggestion}", unknown=True))
                if problem := _check_unknown(path, key, value, source):
                    problems.append(Problem(problem))
            elif isinstance(value, dict):
                problems.append(Problem(f"{path} is a single setting, not a [section] (from {source})"))
            elif problem := check_value(path, value, known[key]):
                problems.append(Problem(f"{problem} (from {source})"))
    return problems


def parse_set(item: str) -> dict[str, dict[str, Any]]:
    """'train.epochs=5' -> {'train': {'epochs': 5}}. Values are read as TOML
    (numbers, true/false, lists), anything else as a plain string."""
    key, _, value = item.partition("=")
    section, _, name = key.strip().partition(".")
    if not name:
        raise SystemExit(f"--set needs section.key=value, got {item!r}")
    try:
        value = tomllib.loads(f"v = {value}")["v"]
    except tomllib.TOMLDecodeError:
        value = value.strip()
    return {section: {name: value}}


# --set, --config and --unchecked-settings all go into one list (args.set), which keeps their order
# load_config(args.set) uses these marks to tell them apart:
CONFIG_FILE_MARK = "@"
UNCHECKED = "--unchecked-settings"


def read_toml(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def read_layers(overrides: Sequence[str]) -> list[tuple[dict[str, Any], str]]:
    """Every layer of settings, in the order they apply, each with where it came from."""
    layers = [(read_toml(GLOBAL_CONFIG), GLOBAL_CONFIG.name)]
    if LOCAL_CONFIG.exists():
        layers.append((read_toml(LOCAL_CONFIG), LOCAL_CONFIG.name))
    for item in overrides:
        if item == UNCHECKED:
            continue
        if item.startswith(CONFIG_FILE_MARK):
            file = item[len(CONFIG_FILE_MARK):].strip()
            if not file:
                raise SystemExit("--config: missing file path")
            path = resolve_path(file)
            if not path.is_file():
                raise SystemExit(f"--config: no such file {path}")
            layers.append((read_toml(path), f"--config {file}"))
        else:
            layers.append((parse_set(item), f"--set {item}"))
    return layers


def load_config(overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Merged settings of every layer (see the module docstring). Stops with SystemExit
    listing every problem. If UNCHECKED is in `overrides`, unknown settings and sections
    are printed as warnings instead, and only the other problems stop it."""
    layers = read_layers(overrides)
    problems = [problem for layer, source in layers for problem in check_layer(layer, source)]
    unchecked = UNCHECKED in overrides
    warnings = [problem.message for problem in problems if problem.unknown and unchecked]
    stopping = [problem.message for problem in problems if not (problem.unknown and unchecked)]
    if warnings:
        print("Warning, these settings would stop a checked run:\n  " + "\n  ".join(warnings),
              file=sys.stderr)
    if stopping and unchecked:
        raise SystemExit(f"Problems with the settings that {UNCHECKED} doesn't let through:\n  "
                         + "\n  ".join(stopping))
    if stopping:
        can_try = all(problem.unknown for problem in problems)  # the flag would let every problem through
        hint = f"\n(to try settings that aren't in SETTINGS yet, run with {UNCHECKED})" if can_try else ""
        raise SystemExit("Problems with the settings:\n  " + "\n  ".join(stopping) + hint)
    cfg: dict[str, Any] = {}
    for layer, _ in layers:
        merge(cfg, layer)
    return cfg


def add_config_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="Override a setting for this run, e.g. --set train.epochs=5 (repeatable).")
    ap.add_argument("--config", action="append", dest="set", metavar="FILE",
                    type=lambda path: CONFIG_FILE_MARK + path,
                    help="Read settings from a TOML file, e.g. experiments/snn-1x256.toml or a run's "
                         "config.toml (repeatable; applied in order with --set).")
    ap.add_argument(UNCHECKED, action="append_const", dest="set", const=UNCHECKED,
                    help="Let settings that aren't in SETTINGS through with a warning, for this run only: "
                         "to try a setting before adding it to SETTINGS and config.toml. An invalid value "
                         "of a setting that is in SETTINGS always stops the run.")


# Machine-specific settings (paths, GPU), saved only as comments in a run's config.toml.
MACHINE_SETTINGS: dict[str, tuple[str, ...]] = {
    "data": ("voicebank_dir", "train_dir", "val_dir", "test_dir", "dns4_dir", "dnsmos_model", "audio_cache",
             "device", "audio_device", "vram_fraction"),
    "mix": ("vctk_dir", "demand_dir", "voicebank_logs"),
}
# Also saved only as comments, so loading a run's settings can't overwrite that run.
OUTPUT_SETTINGS: dict[str, tuple[str, ...]] = {"train": ("output_dir",), "filterbank": ("output_dir",)}


def toml_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # a JSON string is a valid TOML basic string
    if isinstance(value, list):
        return f"[{', '.join(toml_value(v) for v in value)}]"
    raise TypeError(f"can't write {value!r} ({type(value).__name__}) as a TOML value")


def save_run_config(cfg: Mapping[str, Any], path: Path) -> None:
    """Writes the settings of a run to `path` as TOML that --config can load:
    every section and key, except the machine and output settings above,
    which are listed as comments instead."""
    left_out = dict(MACHINE_SETTINGS)
    for section, keys in OUTPUT_SETTINGS.items():
        left_out[section] = left_out.get(section, ()) + keys

    lines = [
        f"# Settings of this run, written {datetime.now():%Y-%m-%d %H:%M} by:",
        f"#   {command_line()}",
        "# Repeat it with --config <this file> --set <section>.output_dir=<a new folder>.",
        "# Left out because they belong to the machine or the run folder (set your own):",
    ]
    for section, keys in left_out.items():
        values = cfg.get(section)
        if not isinstance(values, dict):
            continue
        for key in keys:
            if key in values:
                lines.append(f"#   {section}.{key} = {toml_value(home_as_tilde(values[key]))}")

    for section, values in cfg.items():
        if not isinstance(values, dict):
            raise TypeError(f"setting {section!r} is not in a [section]")
        lines.extend(["", f"[{section}]"])
        for key, value in values.items():
            if key not in left_out.get(section, ()):
                lines.append(f"{key} = {toml_value(value)}")
    Path(path).write_text("\n".join(lines) + "\n")


def home_as_tilde(value: object) -> object:
    """A path under the home folder as ~/..., so a shared config.toml doesn't carry your user name."""
    if isinstance(value, str) and Path(value).is_relative_to(Path.home()):
        rel = Path(value).relative_to(Path.home()).as_posix()
        return "~" if rel == "." else f"~/{rel}"
    return value


def command_line() -> str:
    """The command this process was started with, ready to paste."""
    return shlex.join([Path(sys.executable).name, *sys.argv])


def print_config(cfg: Mapping[str, Any], sections: Sequence[str]) -> None:
    for section in sections:
        print(f"  [{section}] " + json.dumps(cfg[section])[1:-1])


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


class _Tee:
    """Writes to a stream (stdout, stderr) and a log file at once."""

    def __init__(self, stream: TextIO, file: TextIO) -> None:
        self.stream, self.file = stream, file

    def write(self, text: str) -> None:
        self.stream.write(text)
        self.file.write(text)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


def log_output(path: str | Path, init_from: str = "") -> None:
    """Copy everything printed from here on (stdout and stderr) to path,
    replacing an older log there, like model.pt is replaced. The log starts
    with the command the run was started with. A run that
    starts from a checkpoint (init_from) begins its log with the log.txt
    next to that checkpoint, so the log covers the model's whole training;
    if that log can't be read, the new log starts on its own. Each run's part
    of the log begins with a ===== line saying when it started."""
    previous, problem = "", ""
    if init_from:
        try:  # read before opening path: it can be the same file
            previous = (resolve_path(init_from).parent / "log.txt").read_text()
        except (OSError, UnicodeDecodeError) as e:
            problem = f"{type(e).__name__}: {e}"
    file = open(path, "w", buffering=1)  # line-buffered: a crash still leaves the log
    now = f"{datetime.now():%Y-%m-%d %H:%M}"
    if previous:
        file.write(previous.rstrip("\n") + f"\n\n===== continued from {init_from} at {now} =====\n\n")
    else:
        file.write(f"===== started at {now} =====\n\n")
    file.write(f"command: {command_line()}\n\n")
    sys.stdout, sys.stderr = _Tee(sys.stdout, file), _Tee(sys.stderr, file)
    if problem:
        print(f"Couldn't add the log of {init_from}'s run ({problem}); this log starts here")


def get_device(cfg: Mapping[str, Any], key: str = "device") -> torch.device:
    """The torch device data.<key> names. A GPU is capped at data.vram_fraction
    of its memory, so going over it is an out-of-memory error instead of the
    driver moving memory out to RAM, which stalls the GPU and the desktop.
    On an AMD GPU it also hides MIOpen's warnings, unless MIOPEN_LOG_LEVEL is set."""
    name = cfg["data"][key] or cfg["data"]["device"]
    device = torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and torch.version.hip:
        # For each new convolution shape, MIOpen warns about every algorithm it
        # skips because PyTorch gave it no scratch memory. The one it picks
        # instead is as fast (issue #48), so show only errors (level 3);
        # MIOPEN_LOG_LEVEL=4 brings the warnings back.
        os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")
    if device.type == "cuda" and cfg["data"]["vram_fraction"] < 1:
        torch.cuda.set_per_process_memory_fraction(cfg["data"]["vram_fraction"], device.index or 0)
    return device


def describe_device(device: torch.device) -> str:
    return f"{device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
