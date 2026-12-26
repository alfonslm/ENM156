"""The loudness measures, on made-up sounds."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from curriculum.loudness import counted, levels, tilt  # noqa: E402

SR = 16000
t = np.arange(5 * SR) / SR


def tone(hz):
    return np.sin(2 * np.pi * hz * t)


def test_standard_tone():  # BS.1770: a full-scale sine at 997 Hz in one channel is -3.01 LUFS
    for sr in (16000, 48000):
        assert abs(levels(np.sin(2 * np.pi * 997 * np.arange(5 * sr) / sr), sr)[1] + 3.01) < 0.05


def test_rumble_counts_least_with_the_tilt():
    db, lufs, speech = (a - b for a, b in zip(levels(tone(100), SR), levels(tone(2000), SR)))
    assert abs(db) < 0.1 and -6 < lufs < -2 and speech < lufs - 12, (db, lufs, speech)
    assert abs(tilt(np.array([1000.0]))[0]) < 1e-9


def test_pauses_are_left_out_and_silence_still_scored():
    wav = tone(500) * (t < 2.5)
    parts = counted(wav, SR)
    assert 0.4 < parts.mean() < 0.65
    change = levels(wav * 1e-3, SR, parts)[1] - levels(wav, SR, parts)[1]
    assert abs(change + 60) < 0.1, change
    assert np.isfinite(levels(0 * wav, SR, parts)).all() and np.isfinite(levels(0 * wav, SR)).all()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
