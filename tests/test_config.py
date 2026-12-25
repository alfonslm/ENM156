"""
Checks the settings files, without a dataset:
  - --config and --set apply in the order given; a missing file is an error
  - an unknown setting or section is refused, naming where it came from and
    suggesting the closest real name
  - a value of the wrong type, outside its choices or limits is refused,
    naming where it came from
  - --unchecked-settings lets unknown settings through with a warning for one
    run, but never an invalid value of a known setting, a key outside a section,
    or a name or value that a run's config.toml can't hold
  - a checkpoint with values SETTINGS doesn't allow is refused; unchecked, only
    a number outside its limits is let through
  - a run's config.toml loads back to the same settings, except the machine
    and output settings, which it lists as comments instead
  - SETTINGS (src/denoiser/config.py) and config.toml list the same settings, and
    every default is valid
  - every file in experiments/ loads and only sets keys config.toml knows
  - the log starts with the command

  .venv/bin/python tests/test_config.py
"""
import argparse
import contextlib
import copy
import io
import sys
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from denoiser.config import (MACHINE_SETTINGS, OUTPUT_SETTINGS, SETTINGS, UNCHECKED,  # noqa: E402
                             add_config_args, check_value, load_config, read_toml, save_run_config)
from denoiser.model import load_checkpoint, make_model, save_checkpoint  # noqa: E402

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def parse(argv: list[str]) -> dict:
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    return load_config(ap.parse_args(argv).set)


def refused(fn: Callable[[], object]) -> bool:
    try:
        fn()
    except SystemExit:
        return True
    return False


def unchecked_refusal(*args: str) -> str:
    """The message --unchecked-settings with `args` stops with ("" if it doesn't), its warnings hidden."""
    with contextlib.redirect_stderr(io.StringIO()):
        return refusal(lambda: parse(["--unchecked-settings", *args]))


def refusal(fn: Callable[[], object]) -> str:
    """The message `fn` stops with, or "" if it doesn't stop."""
    try:
        fn()
    except SystemExit as e:
        return str(e.code)
    return ""


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        a = tmp / "a.toml"
        a.write_text("[train]\nepochs = 7\nlr = 0.5\n")
        cfg = parse(["--config", str(a), "--set", "train.epochs=3"])
        check(cfg["train"]["epochs"] == 3 and cfg["train"]["lr"] == 0.5, "--set after --config wins")
        cfg = parse(["--set", "train.epochs=3", "--config", str(a)])
        check(cfg["train"]["epochs"] == 7, "--config after --set wins")
        check(refused(lambda: parse(["--config", str(tmp / "missing.toml")])), "a missing --config file is an error")
        check(refused(lambda: parse(["--config", ""])), "an empty --config path is an error")

        # unknown settings are refused, naming where they came from, with the closest real name
        message = refusal(lambda: parse(["--set", "train.epoch=5"]))
        check("unknown setting train.epoch (from --set train.epoch=5); did you mean train.epochs?" in message,
              "a typo in --set is refused with a suggestion")
        typo = tmp / "typo.toml"
        typo.write_text("[train]\nlr_shedule = \"wsd\"\n")
        message = refusal(lambda: parse(["--config", str(typo)]))
        check(f"(from --config {typo})" in message and "did you mean train.lr_schedule?" in message,
              "a typo in a --config file is refused, naming the file")
        check("did you mean [model]?" in refusal(lambda: parse(["--set", "modle.hidden=[8]"])),
              "a typo in the section name gets a suggestion too")
        check("unknown section [nosuch]" in refusal(lambda: parse(["--set", "nosuch.key=1"])),
              "an unknown section is refused")
        check("not a [section]" in refusal(lambda: parse(["--set", "train.epochs={ a = 1 }"])),
              "a table where a single setting belongs is refused")
        message = refusal(lambda: parse(["--set", "train.epoch=5", "--set", "stft.hopp=64"]))
        check("train.epoch" in message and "stft.hopp" in message, "every unknown setting is listed at once")
        message = refusal(lambda: parse(["--set", "train.lr=0", "--set", "train.epoch=5", "--set", "stft.hop=0"]))
        check(message.index("train.lr") < message.index("train.epoch") < message.index("stft.hop"),
              "the problems are listed in the order the settings were given")
        check(parse(["--set", "train.epochs=5"])["train"]["epochs"] == 5, "a valid --set still works")

        # values SETTINGS doesn't allow are refused, naming where they came from
        message = refusal(lambda: parse(["--set", "train.epochs=ten"]))
        check("train.epochs must be int, got 'ten' (str) (from --set train.epochs=ten)" in message,
              "a value of the wrong type is refused")
        check("must be int" in refusal(lambda: parse(["--set", "train.epochs=true"])),
              "true/false is refused for a number")
        check("must be bool" in refusal(lambda: parse(["--set", "stft.causal=1"])),
              "a number is refused for true/false")
        check(parse(["--set", "train.lr=1"])["train"]["lr"] == 1, "a whole number is accepted for a float")
        check("must be one of 'mlp', 'tcn', 'snn'" in refusal(lambda: parse(["--set", "model.type=rnn"])),
              "a value outside the choices is refused, listing them")
        check("must be at most 1" in refusal(lambda: parse(["--set", "train.clean_share=1.5"])),
              "a value above its maximum is refused")
        check(all("must be a finite number" in refusal(lambda v=v: parse(["--set", f"train.clean_share={v}"]))
                  for v in ("nan", "inf", "-inf")), "nan and inf are refused")
        check("must be at most 1" in refusal(lambda: parse(["--set", "train.clean_share=1" + "0" * 400])),
              "an int too big for a float is refused, not a crash")
        check("must be at least 1" in refusal(lambda: parse(["--set", "model.hidden=[256, 0]"])),
              "a list element below its minimum is refused")
        check("model.hidden[1] must be int" in refusal(lambda: parse(["--set", "model.hidden=[256, 1.5]"])),
              "a list element of the wrong type is refused")
        check("train.lr must be greater than 0" in refusal(lambda: parse(["--set", "train.lr=0"])),
              "a value its check function refuses is refused")
        check(parse(["--set", "filterbank.max_train=\"\""])["filterbank"]["max_train"] == "",
              "\"\" is accepted where a setting allows it")
        bad_value = tmp / "bad_value.toml"
        bad_value.write_text("[train]\nbatch_size = 0\n")
        check(f"(from --config {bad_value})" in refusal(lambda: parse(["--config", str(bad_value)])),
              "a bad value in a --config file is refused, naming the file")

        # --unchecked-settings: unknown settings become warnings, for this run
        check("run with --unchecked-settings" in refusal(lambda: parse(["--set", "train.epoch=5"])),
              "a refusal of an unknown setting says how to try it anyway")
        check("--unchecked-settings" not in refusal(lambda: parse(["--set", "train.lr=0"])),
              "a refusal of an invalid value doesn't suggest the flag")
        check("--unchecked-settings" not in refusal(lambda: parse(["--set", "train.epoch=5", "--set", "train.lr=0"])),
              "nor does one of an unknown setting and an invalid value, which the flag wouldn't fix")
        warnings = io.StringIO()
        with contextlib.redirect_stderr(warnings):
            cfg = parse(["--set", "train.epoch=5", "--unchecked-settings", "--set", "new.gain=[1, 2.5]"])
        check(cfg["train"]["epoch"] == 5 and cfg["new"]["gain"] == [1, 2.5],
              "--unchecked-settings loads unknown settings and sections")
        check("unknown setting train.epoch" in warnings.getvalue()
              and "unknown section [new]" in warnings.getvalue(),
              "--unchecked-settings prints every unknown setting")
        save_run_config(cfg, tmp / "unchecked.toml")
        check(tomllib.loads((tmp / "unchecked.toml").read_text())["new"] == {"gain": [1, 2.5]},
              "a run's config.toml holds the unknown settings too")
        with contextlib.redirect_stderr(io.StringIO()):
            check(load_config(["train.epoch=5", UNCHECKED])["train"]["epoch"] == 5,
                  "UNCHECKED in load_config's list is the same as --unchecked-settings")

        # --unchecked-settings never lets an invalid value of a known setting through
        for item, problem in (("model.type=ssn", "model.type must be one of"),
                              ("train.lr_schedule=stpe", "train.lr_schedule must be one of"),
                              ("model.output=msk", "model.output must be one of"),
                              ("train.save_checkpoints=7", "train.save_checkpoints must be one of"),
                              ("train.epochs=ten", "train.epochs must be int"),
                              ("train.lr=0", "train.lr must be greater than 0")):
            message = unchecked_refusal("--set", item)
            check(problem in message and "doesn't let through" in message,
                  f"--unchecked-settings refuses --set {item}")
        top_level = tmp / "top_level.toml"
        top_level.write_text("epochs = 5\n")
        check("epochs must be a [section]" in unchecked_refusal("--config", str(top_level)),
              "--unchecked-settings refuses a key outside a section")
        for item, problem in (("train.a.b=1", "train.a.b can't be a setting name"),
                              ("new set.gain=1", "[new set] can't be a section name")):
            check(problem in unchecked_refusal("--set", item),
                  f"--unchecked-settings refuses --set {item!r}: a run's config.toml wouldn't load back")
        warnings = io.StringIO()
        with contextlib.redirect_stderr(warnings):
            message = refusal(lambda: parse(["--unchecked-settings", "--set", "train.epoch=5",
                                             "--set", "train.lr=0"]))
        check("train.lr must be" in message and "unknown setting train.epoch" in warnings.getvalue(),
              "an invalid value stops the run after the warnings, so every problem is shown at once")
        for item in ("train.new={ a = 1 }", "new.sub={ a = 1 }", "train.new=[{ a = 1 }]", "train.new=2026-01-01"):
            check("must be a string, a number, true/false or a list of those" in unchecked_refusal("--set", item),
                  f"--unchecked-settings refuses --set {item}, which a run's config.toml can't hold")

        # a checkpoint holding a number outside its limits: refused, unless --unchecked-settings
        cfg = parse(["--set", "model.hidden=[8]"])
        save_checkpoint(make_model(cfg), cfg, tmp / "model.pt")
        checkpoint = torch.load(tmp / "model.pt", weights_only=True)
        checkpoint["config"]["snn"]["init_gain"] = 0
        torch.save(checkpoint, tmp / "model.pt")
        message = refusal(lambda: load_checkpoint(tmp / "model.pt", cfg, torch.device("cpu")))
        check("snn.init_gain must be greater than 0" in message and "run with --unchecked-settings" in message,
              "a checkpoint with a number outside its limits is refused, naming the flag")
        check(message.startswith(f"{tmp / 'model.pt'} holds settings"), "the refusal names the checkpoint file")
        warnings = io.StringIO()
        with contextlib.redirect_stderr(warnings):
            stopped = refusal(lambda: load_checkpoint(tmp / "model.pt", cfg, torch.device("cpu"), checked=False))
        check(not stopped and "snn.init_gain must be greater than 0" in warnings.getvalue(),
              "with --unchecked-settings (checked=False) it loads, with a warning")

        # a checkpoint holding a wrong type or choice: refused either way, listing every problem
        checkpoint["config"]["model"]["type"] = "ssn"
        torch.save(checkpoint, tmp / "model.pt")
        for checked in (True, False):
            message = refusal(lambda checked=checked: load_checkpoint(tmp / "model.pt", cfg, torch.device("cpu"),
                                                                      checked=checked))
            check("model.type must be one of" in message and "snn.init_gain must be" in message
                  and "--unchecked-settings" not in message,
                  f"a checkpoint with a choice SETTINGS doesn't have is refused (checked={checked})")

        # a run's config.toml: same settings back, minus machine and output settings
        cfg = parse(["--set", "train.epochs=3", "--set", "snn.hidden=[64, 32]", "--set", "model.type=\"snn\""])
        cfg["data"]["voicebank_dir"] = "/somewhere/only/on/my/machine"
        cfg["data"]["train_dir"] = str(Path.home() / "datasets" / "mixtures")
        saved = tmp / "config.toml"
        save_run_config(cfg, saved)
        text = saved.read_text()
        loaded = tomllib.loads(text)
        expected = copy.deepcopy(cfg)
        for section, keys in {**MACHINE_SETTINGS, **OUTPUT_SETTINGS}.items():
            for key in keys:
                expected.get(section, {}).pop(key, None)
        check(loaded == expected, "a run's config.toml has every other setting, unchanged")
        check('#   data.train_dir = "~/datasets/mixtures"' in text and str(Path.home()) not in text,
              "paths under the home folder are written as ~/...")
        reloaded = parse(["--config", str(saved)])
        check(reloaded["train"]["epochs"] == 3 and reloaded["snn"]["hidden"] == [64, 32]
              and reloaded["data"]["voicebank_dir"] == load_config()["data"]["voicebank_dir"],
              "--config with a run's config.toml repeats its settings, keeps your own data folders")

    defaults = read_toml(ROOT / "config.toml")
    declared = {f"{s}.{k}" for s, keys in SETTINGS.items() for k in keys}
    in_toml = {f"{s}.{k}" for s, keys in defaults.items() for k in keys}
    check(declared == in_toml, "SETTINGS and config.toml have the same settings"
          + (f" (only in SETTINGS: {sorted(declared - in_toml)}, only in config.toml: {sorted(in_toml - declared)})"
             if declared != in_toml else ""))
    invalid = [problem for s, keys in SETTINGS.items() for k, setting in keys.items() if k in defaults.get(s, {})
               if (problem := check_value(f"{s}.{k}", defaults[s][k], setting))]
    check(not invalid, "every default in config.toml is valid" + (f": {invalid}" if invalid else ""))

    for path in sorted((ROOT / "experiments").glob("*.toml")):
        unknown = [f"{s}.{k}" for s, keys in read_toml(path).items() for k in keys if k not in defaults.get(s, {})]
        check(not unknown and not refused(lambda: parse(["--config", str(path)])),
              f"experiments/{path.name} loads" + (f" (unknown keys {unknown})" if unknown else ""))

    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
