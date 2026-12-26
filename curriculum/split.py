"""
Splits a distinct sound, such as something falling, into what to keep and its
noise-like part. Kept are tones, which last in one frequency (the ring of a
kettle), and strokes, which fill all frequencies for a moment (the knock when it lands).
What is neither, sound spread over both time and frequency like a cymbal's
splash, is noise-like: harmonic/percussive/residual separation (Driedger, Müller
and Disch 2014).
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import istft, stft

FRAME, HOP = 0.032, 0.008  # s
LASTING, WIDE = 0.2, 500.0  # s and Hz a tone and a stroke are looked for over
MARGIN = 2.0  # how much more a point must look like one than like the other; higher = more counts as noise


def split(wav, sr, margin=MARGIN):
    """(kept, noise-like part), which add up to wav."""
    n, hop = round(FRAME * sr), round(HOP * sr)
    wav = np.asarray(wav, "float64")
    spec = stft(wav, sr, nperseg=n, noverlap=n - hop)[2]
    level = abs(spec)
    tone = median_filter(level, (1, round(LASTING * sr / hop) | 1), mode="nearest")
    stroke = median_filter(level, (round(WIDE * n / sr) | 1, 1), mode="nearest")
    keep = (tone > margin * stroke) | (stroke > margin * tone)
    kept = istft(spec * keep, sr, nperseg=n, noverlap=n - hop)[1]
    kept = np.pad(kept, (0, max(0, len(wav) - len(kept))))[:len(wav)]
    return kept.astype("float32"), (wav - kept).astype("float32")
