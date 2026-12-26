"""The gate that a voice closes, on made-up sounds."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "src")]
from twomic.gate import gate  # noqa: E402
from twomic.scene import NoisePool, scene_parts  # noqa: E402
from twomic.settings import load_settings  # noqa: E402

SR = 16000
t = np.arange(6 * SR) / SR
rng = np.random.default_rng(0)
voice = 0.1 * rng.standard_normal(len(t)) * ((t > 1) & (t < 3) & (abs(t - 2) > 0.1))  # with a gap of 0.2 s in it
tone = np.sin(2 * np.pi * 1000 * t)


def change(quiet, start, end, threshold=10):
    """dB between two times, for a tone at `quiet` times full scale."""
    at = slice(int(start * SR), int(end * SR))
    return 20 * np.log10((gate(voice, quiet * tone, SR, threshold)[at].std() + 1e-9) / (quiet * tone[at]).std())


def test_covered_sound_closes_and_comes_back():
    assert change(0.003, 0.2, 0.9) > -0.1
    assert change(0.003, 1.5, 1.8) < -35 and change(0.003, 1.9, 2.1) < -35, "it opened in a gap between words"
    assert change(0.003, 3.8, 5.5) > -0.1


def test_sound_as_loud_as_the_voice_stays():
    assert change(0.14, 1.2, 1.8) > -0.5


def test_strike_opens_it_and_rings_out():
    strike = 0.2 * tone * np.exp(-4 * (t - 2.3)) * (t > 2.3)  # as loud as the voice, 35 dB less a second later
    out = gate(voice, strike, SR, 8)
    down = [20 * np.log10(out[int(a * SR):int(b * SR)].std() / strike[int(a * SR):int(b * SR)].std())
            for a, b in ((2.31, 2.35), (2.35, 2.5), (2.6, 2.65), (2.65, 2.7), (2.7, 2.75))]
    assert min(down[:2]) > -1, down
    assert all(a - b < 12 for a, b in zip(down[1:], down[2:])), down  # no sudden end


def test_no_voice_changes_nothing():
    out = gate(0 * tone, 0.01 * tone, SR, 10)
    assert abs(out - 0.01 * tone)[SR // 10:-SR // 10].max() < 1e-6
    assert not gate(voice, 0 * tone, SR, 10).any()


def test_only_the_target_is_gated():
    cfg = load_settings(["scene.event_level=[-20,-20]"])
    pool, event = NoisePool({"n": rng.standard_normal(len(t))}), 0.1 * tone[:2 * SR]
    talk, got = 0.1 * rng.standard_normal(len(t)), []
    for threshold in (0, 10):
        cfg["scene"]["voice_gate"] = threshold
        got.append(scene_parts(talk, pool, cfg, np.random.default_rng(1), event))
    (heard, voice_0, kept, _), (heard_too, voice_too, gated, _) = got
    assert (heard == heard_too).all() and (voice_0 == voice_too).all()
    assert kept.std() > 0 and gated.std() < 0.1 * kept.std()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
