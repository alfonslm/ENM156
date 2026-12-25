"""
Made-up audio for the tests, so none of them needs a dataset. Shared by
test_scripts.py (fake VoiceBank-DEMAND, VCTK and DEMAND) and test_metrics.py
(quality measures on clean and noisy clips). Not a test itself: the CI runs
tests/test_*.py only.
"""
import numpy as np


def speech(seconds: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Speech-like audio: harmonic syllables with pauses, and quiet ends, so
    make_mixtures finds where the speech starts and stops."""
    t = np.arange(int(seconds * sr)) / sr
    f0 = rng.uniform(100, 220)
    voice = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 8))
    syllables = np.clip(np.sin(2 * np.pi * rng.uniform(3, 5) * t), 0, None)
    edges = (t > 0.15) & (t < seconds - 0.15)
    wav = 0.1 * voice * syllables * edges + 1e-4 * rng.standard_normal(len(t))
    return wav.astype(np.float32)


def noise(seconds: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    return (0.03 * rng.standard_normal(int(seconds * sr))).astype(np.float32)
