"""The settings: config.toml's plus the sections of stereo/settings.toml. Both can be changed with --set."""
import difflib
from pathlib import Path

from denoiser.config import CONFIG_FILE_MARK, UNCHECKED, Setting, check_kind, load_config, merge, parse_set, read_toml

FILE = Path(__file__).resolve().parent / "settings.toml"


def check_own(own, update, source):
    """Refuses a setting that settings.toml doesn't have, or of another type than its default there."""
    for section, values in update.items():
        for key, value in values.items():
            name = f"{section}.{key}"
            if key not in own[section]:
                near = difflib.get_close_matches(key, own[section], n=1)
                hint = f"; did you mean {section}.{near[0]}?" if near else ""
                raise SystemExit(f"unknown setting {name} in stereo/settings.toml (from {source}){hint}")
            kind = type(own[section][key])
            if problem := check_kind(name, value, Setting(kind, item=float if kind is list else None)):
                raise SystemExit(f"{problem} (from {source})")


def load_settings(overrides=()):
    own = read_toml(FILE)
    ours = [item for item in overrides if item != UNCHECKED and not item.startswith(CONFIG_FILE_MARK)
            and next(iter(parse_set(item))) in own]
    for item in ours:
        update = parse_set(item)
        check_own(own, update, f"--set {item}")
        merge(own, update)
    return {**load_config([item for item in overrides if item not in ours]), **own}
