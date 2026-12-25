"""
The settings: config.toml's as every script here reads them, plus the
sections of twomic/settings.toml. Both can be changed with --set.
"""
import tomllib
from pathlib import Path

from denoiser.config import check_known, load_config, merge, parse_set

FILE = Path(__file__).resolve().parent / "settings.toml"


def load_settings(overrides=()):
    with open(FILE, "rb") as f:
        own = tomllib.load(f)
    # a section neither file has goes to load_config, which refuses it
    ours = [item for item in overrides if next(iter(parse_set(item))) in own]
    for item in ours:
        update = parse_set(item)
        try:
            check_known(own, update, f"--set {item}")
        except SystemExit as e:
            raise SystemExit(str(e).replace("config.toml", "twomic/settings.toml")) from None
        merge(own, update)
    return {**load_config([item for item in overrides if item not in ours]), **own}
