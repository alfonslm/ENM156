"""The compressor for the body of a distinct sound, on made-up sounds."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / "src")]
from twomic.body import bands, bring_out  # noqa: E402
from twomic.scene import NoisePool, scene_parts  # noqa: E402
from twomic.settings import load_settings  # noqa: E402

SR = 16000
t = np.arange(3 * SR) / SR
tone = np.sin(2 * np.pi * 1000 * t)
rng = np.random.default_rng(0)


def level(wav, start, end):
    return 20 * np.log10(wav[int(start * SR):int(end * SR)].std() + 1e-9)


def test_bands_add_up_and_slope_over_an_octave():
    weights = bands(np.array([20.0, 125, 700, 1000, 1414.2, 2000, 7999]))
    assert np.allclose(weights.sum(0), 1)
    assert np.allclose(weights[3, 3:6], [1, 0.5, 0], atol=1e-3)


def test_body_comes_up_and_peak_goes_down():
    wav = tone * np.where(t < 1.5, 0.2, 0.01)  # -17 and -43 dBFS
    for ratio, closer in ((2, 9), (4, 14)):
        out = bring_out(wav, SR, ratio)
        assert level(out, 0.5, 1.4) < level(wav, 0.5, 1.4) - 3
        assert level(out, 2, 2.9) > level(wav, 2, 2.9) + 4
        assert level(out, 0.5, 1.4) - level(out, 2, 2.9) < 26 - closer
    assert np.allclose(bring_out(wav, SR, 1)[SR // 10:-SR // 10], wav[SR // 10:-SR // 10], atol=1e-9)


def test_what_was_removed_stays_silent():
    faint = 1e-4 * rng.standard_normal(len(t))
    assert abs(level(bring_out(faint, SR, 4), 0.5, 2.5) - level(faint, 0.5, 2.5)) < 0.5
    hiss = np.fft.irfft(np.fft.rfft(3e-3 * rng.standard_normal(len(t))) * (np.fft.rfftfreq(len(t), 1 / SR) > 4000), len(t))
    both = bring_out(0.1 * tone + hiss, SR, 4)
    high = np.fft.irfft(np.fft.rfft(both) * (np.fft.rfftfreq(len(t), 1 / SR) > 4000), len(t))
    assert level(high, 0.5, 2.5) < level(hiss, 0.5, 2.5) + 0.5, "hiss beside a tone came up"


def test_voice_is_left_alone_in_a_scene():
    pool, talk, got = NoisePool({"n": rng.standard_normal(len(t))}), 0.1 * rng.standard_normal(len(t)), []
    for ratio in (1.0, 2.0):
        cfg = load_settings([f"scene.body_ratio={ratio}", "scene.event_level=[5,5]"])
        got.append(scene_parts(talk, pool, cfg, np.random.default_rng(1), 0.1 * tone[:SR]))
    assert (got[0][0] == got[1][0]).all() and (got[0][1] == got[1][1]).all() and got[1][2].std() < got[0][2].std()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
