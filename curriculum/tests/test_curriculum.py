"""
Checks the noise score on made-up sounds, that a scene's distinct sound ends up
in the target, and that the scores say what they should about perfect, untouched
and silent outputs. No dataset is needed.

  .venv/bin/python curriculum/tests/test_curriculum.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from curriculum.get_sounds import coloured, event  # noqa: E402
from curriculum.noisiness import background_ratio, noisiness  # noqa: E402
from curriculum.score import FLOOR, score  # noqa: E402
from twomic.scene import NoisePool, make_scene, scene_parts  # noqa: E402
from twomic.settings import load_settings  # noqa: E402

SR = 16000
rng = np.random.default_rng(0)


def clang(seconds=1.0):
    """Something metal hit once: tones that die out."""
    t = np.arange(round(seconds * SR)) / SR
    return sum(np.sin(2 * np.pi * f * t) * np.exp(-t * d) for f, d in ((700, 6), (1730, 8), (3110, 12))) / 3


def talk(seconds=4.0):
    """Tones that come and go like syllables, with longer pauses."""
    t = np.arange(round(seconds * SR)) / SR
    return 0.1 * sum(np.sin(2 * np.pi * f * t) for f in (200, 400, 1200, 2400)) * (np.sin(2 * np.pi * 1.5 * t) > 0.5)


def steady_noise_is_noise():
    return all(noisiness(coloured(5 * SR, slope, rng), SR) > 0.95 for slope in (0, 1, 2))


def clang_is_not():
    wav = 0.001 * rng.normal(size=5 * SR)
    wav[SR:2 * SR] += clang()
    return noisiness(wav, SR) < 0.1 and noisiness(100 * wav, SR) < 0.1


def turning_down_changes_no_ratio():
    wav = talk() + 0.02 * rng.normal(size=4 * SR)
    less = talk() + 0.002 * rng.normal(size=4 * SR)
    return (abs(background_ratio(wav, SR) - background_ratio(wav / 10, SR)) < 0.1
            and background_ratio(wav, SR) - background_ratio(less, SR) > 10)


def event_is_cut_out():
    wav = np.zeros(5 * SR)
    wav[2 * SR:3 * SR] = clang()
    return 0.2 * SR < len(event(wav)) <= 2.6 * SR and abs(event(wav)).max() > 0.5


def scene(**changes):
    cfg = load_settings()
    cfg["scene"].update(snr=[0, 0], **changes)
    pool = NoisePool({"white": coloured(20 * SR, 0, np.random.default_rng(1))})
    return cfg, pool


def target_holds_the_event():
    cfg, pool = scene()
    heard, voice, distinct, _ = scene_parts(talk(), pool, cfg, np.random.default_rng(2), clang())
    kept = make_scene(talk(), pool, cfg, np.random.default_rng(2), clang())[1]
    cfg["scene"]["keep_events"] = False
    same, dropped, _ = make_scene(talk(), pool, cfg, np.random.default_rng(2), clang())
    return (distinct.any() and np.allclose(kept, voice + distinct) and np.allclose(dropped, voice)
            and np.array_equal(same, heard))


def scores_make_sense():
    cfg, pool = scene()
    heard, voice, distinct, _ = scene_parts(talk(), pool, cfg, np.random.default_rng(2), clang())
    heard = heard[:, 0]
    untouched, perfect, no_event, silent = (score(heard, voice, distinct, out, SR) for out in (
        heard, voice + distinct, voice, np.zeros_like(voice)))
    return (abs(untouched["noise"]) < 0.5 and abs(untouched["event"]) < 1 and untouched["steady"] == 0
            and perfect["noise"] == FLOOR and abs(perfect["event"]) < 0.1 and abs(perfect["voice"]) < 0.1
            and no_event["event"] > 15 and abs(no_event["voice"]) < 1
            and silent["voice"] == FLOOR and abs(silent["snr"]) < 0.1)


if __name__ == "__main__":
    checks = (steady_noise_is_noise, clang_is_not, turning_down_changes_no_ratio, event_is_cut_out,
              target_holds_the_event, scores_make_sense)
    results = {check.__name__: bool(check()) for check in checks}
    for name, ok in results.items():
        print(f"{'ok  ' if ok else 'FAIL'}  {name}")
    sys.exit(not all(results.values()))
