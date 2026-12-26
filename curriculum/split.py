"""
Splits a distinct sound, such as something falling, into what to keep and its
noise-like part. Kept are tones, which last in one frequency (the ring of a
kettle), and strokes, which fill all frequencies for a moment (the knock when it lands).
What is neither, sound spread over both time and frequency like a cymbal's
splash, is noise-like: harmonic/percussive/residual separation (Driedger, Müller
and Disch 2014).

Short, narrow spots of noise can pass for a tone or a stroke, and are heard as
chirps once the noise around them is gone. So a tone must last and a stroke must
be wide to count, what is kept has soft edges, and the noise-like part is turned
down by FLOOR instead of removed, which hides what is left of the chirps.
"""
import numpy as np
from scipy.ndimage import find_objects, gaussian_filter, label, median_filter
from scipy.signal import istft, stft

FRAME, HOP = 0.032, 0.008  # s
LASTING, WIDE = 0.2, 500.0  # s and Hz a tone and a stroke are looked for over
EDGE = 0.3  # s mirrored before and after the sound: a hard start or stop would look like a stroke, and be kept
MARGIN = 2.0  # how much more a point must look like one than like the other; higher = more counts as noise
SHORTEST, NARROWEST = 0.06, 600.0  # s a tone must last and Hz a stroke must fill, or it is a chirp
FLOOR = 20.0  # dB the noise-like part is turned down


def without_spots(points, high, long):
    """Only the connected groups of points at least this many frequencies high and frames long."""
    groups, _ = label(points, np.ones((3, 3)))
    out = np.zeros_like(points)
    for i, (f, t) in enumerate(find_objects(groups), 1):
        if f.stop - f.start >= high and t.stop - t.start >= long:
            out[f, t] |= groups[f, t] == i
    return out


def split(wav, sr, margin=MARGIN):
    """(kept, noise-like part), which add up to wav."""
    n, hop = round(FRAME * sr), round(HOP * sr)
    wav = np.asarray(wav, "float64")
    edge = min(round(EDGE * sr), len(wav) - 1)
    spec = stft(np.pad(wav, edge, mode="reflect"), sr, nperseg=n, noverlap=n - hop)[2]
    level = abs(spec)
    tone = median_filter(level, (1, round(LASTING * sr / hop) | 1), mode="nearest")
    stroke = median_filter(level, (round(WIDE * n / sr) | 1, 1), mode="nearest")
    keep = (without_spots(tone > margin * stroke, 1, round(SHORTEST * sr / hop))
            | without_spots(stroke > margin * tone, round(NARROWEST * n / sr), 1)).astype(float)
    keep = np.maximum(keep, gaussian_filter(keep, 1))
    floor = 10 ** (-FLOOR / 20)
    kept = istft(spec * (floor + (1 - floor) * keep), sr, nperseg=n, noverlap=n - hop)[1]
    kept = np.pad(kept, (0, n))[edge:edge + len(wav)]
    return kept.astype("float32"), (wav - kept).astype("float32")
