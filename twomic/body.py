"""Brings out the body of a distinct sound in a target: its quieter part comes up and its loud peaks go down.

A compressor per frequency, in bands that fade into each other over a whole octave. Each band is pulled towards one level
(PIVOT, near a voice's), by the ratio. What is far below that is left alone, so what the split has removed stays silent, and
so is a band far below the loudest one at that moment: that is hiss beside a tone.
"""
import numpy as np
from scipy.signal import istft, stft

FRAME, HOP = 512, 128
PIVOT = -30.5  # dBFS in a band; a talker of scene.speech_level has about this in the loudest ones
ATTACK, RELEASE = 0.01, 0.15  # s
MOST = 10.0  # dB up at most: about what a model with mask_bound 1.5 can do
QUIET = -48.5  # dBFS in a band: nothing is turned up from 10 dB below this on
BESIDE = 20.0  # dB under the loudest band: the same
FROM, TO = 125.0, 8000.0  # Hz, middle of the first and the last band


def bands(hz):
    """(bands, frequencies): weights that add up to 1, each falling from 1 to 0 over the octave next to its middle."""
    middles = np.arange(np.log2(FROM), np.log2(TO) + 0.01)
    at = np.clip(np.log2(np.maximum(hz, 1)), middles[0], middles[-1])
    return np.cos(np.pi / 2 * np.clip(abs(at - middles[:, None]), 0, 1)) ** 2


def bring_out(wav, sr, ratio):
    """ratio: dB in for every dB out, 1 = as it was."""
    spec = stft(wav, sr, nperseg=FRAME, noverlap=FRAME - HOP)[2]
    weights = bands(np.arange(FRAME // 2 + 1) * sr / FRAME)
    power = 2 / 1.5 * weights @ abs(spec) ** 2  # both halves of the spectrum, and the Hann window counts a tone 1.5 times
    up, down = (np.exp(-HOP / sr / s) for s in (ATTACK, RELEASE))
    level, now = np.empty_like(power), np.zeros(len(power))
    for i, new in enumerate(power.T):
        keep = np.where(new > now, up, down)
        now = keep * now + (1 - keep) * new
        level[:, i] = 10 * np.log10(now + 1e-12)
    gain = np.minimum((PIVOT - level) * (1 - 1 / ratio), MOST)
    sure = np.clip((level - QUIET) / 10 + 1, 0, 1) * np.clip((level - level.max(0) + BESIDE) / 10 + 1, 0, 1)
    gain = np.where(gain > 0, gain * sure, gain)
    out = istft(spec * 10 ** (weights.T @ gain / 20), sr, nperseg=FRAME, noverlap=FRAME - HOP)[1]
    return np.pad(out, (0, len(wav)))[:len(wav)]
