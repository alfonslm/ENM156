"""Closes on the other sounds in a target while a voice is much louder: a noise gate with the voice as its side chain.

What a listener can't hear under the voice only makes the voice less clear, so a model need not keep it. The levels are
compared with the speech tilt of curriculum/loudness.py, over all frequencies at once. A sound that gets loud enough under
the voice, like a bell's strike, opens the gate at once and rings out as it closes slowly. When the voice ends the gate waits
HOLD seconds and opens gently, so it doesn't pump between words.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import istft, stft

from curriculum.loudness import tilt

FRAME, HOP = 512, 128
CLOSES, HOLD, OPENS, STRIKE = 0.4, 0.4, 0.25, 0.02  # s: to close, to wait after the voice, to open after it, to open under it
SHUT = 40.0  # dB down when closed
SILENT = 1e-3  # of the voice's loud parts: less than this is a pause


def gate(voice, other, sr, threshold):
    """`other`, turned down where the voice is over `threshold` dB louder (half way at the threshold, 3 dB to each side)."""
    v, o = (stft(wav, sr, nperseg=FRAME, noverlap=FRAME - HOP)[2] for wav in (voice, other))
    weight, rate = 10 ** (tilt(np.arange(FRAME // 2 + 1) * sr / FRAME) / 10)[:, None], sr / HOP
    v, level = ((abs(spec) ** 2 * weight).sum(0) for spec in (v, o))
    v, level = uniform_filter1d(v, round(0.03 * rate) | 1), uniform_filter1d(level, round(0.1 * rate) | 1)
    hold = round(HOLD * rate)
    talks = v > SILENT * np.percentile(v, 95)
    v = maximum_filter1d(v, hold + 1, origin=hold // 2)  # the loudest of the last HOLD seconds
    over = 10 * np.log10((v + 1e-12) / (level + 1e-12))
    wanted = -SHUT * np.clip((over - threshold + 3) / 6, 0, 1) * (v > SILENT * np.percentile(v, 95))
    down, now = np.empty(len(wanted)), wanted[0]
    for i, want in enumerate(wanted):
        opens = STRIKE if talks[i] else OPENS
        now = max(want, now - SHUT / (CLOSES * rate)) if want < now else min(want, now + SHUT / (opens * rate))
        down[i] = now
    out = istft(o * 10 ** (down / 20), sr, nperseg=FRAME, noverlap=FRAME - HOP)[1]
    return np.pad(out, (0, len(other)))[:len(other)]
