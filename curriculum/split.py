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
down instead of removed, which hides what is left of the chirps: by FLOOR where
there is something to keep, and down to PURE where there is only noise.

Tones that last, such as a horn's or a bell's, are cut out with a longer frame,
which leaves less of the hiss beside them.
"""
import numpy as np
from scipy.ndimage import find_objects, gaussian_filter, gaussian_filter1d, label, maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import istft, stft

VERSION = "7"  # changed with anything below, so that run.py cuts the training's distinct sounds anew
FRAME, HOP = 0.032, 0.008  # s
LASTING, WIDE = 0.2, 500.0  # s and Hz a tone and a stroke are looked for over
EDGE = 0.3  # s mirrored before and after the sound: a hard start or stop would look like a stroke, and be kept
MARGIN = 2.0  # how much more a point must look like one than like the other; higher = more counts as noise
STEADY, STANDS_OUT = 0.6, 4.0  # s a tone must hold, and how much louder than its surroundings, to be cut out narrowly
BESIDE = 0.5  # what is quieter than this times a steady tone close to it is the hiss beside it, not a tone
LOW = 300.0  # Hz: below it a tone must look twice as much like one, or the rumble of traffic comes and goes with it
SHORTEST, NARROWEST = 0.06, 600.0  # s a tone must last and Hz a stroke must fill, or it is a chirp
FLOOR, PURE = 20.0, 80.0  # dB the noise-like part is turned down, beside a sound to keep and where there is none: silence
SOMETHING = (-20.0, -10.0)  # dB of the sound around a moment that is to be kept: none below the first, enough above the second
AROUND = 0.3  # s, how far around a moment counts (standard deviation)
HOLD = 1.0  # s before and after such a moment before it gets quieter than FLOOR, so that the noise doesn't come and go
RUMBLE = 150.0  # Hz: what is below is no tone, and isn't counted as something to keep
HUM = 8.0  # dB a tone's level must vary in a recording of 1.5 s or more, or it is a hum, which is noise. A bell dies
           # away, and a horn starts and stops


def without_spots(points, high, long):
    """Only the connected groups of points at least this many frequencies high and frames long."""
    groups, _ = label(points, np.ones((3, 3)))
    out = np.zeros_like(points)
    for i, (f, t) in enumerate(find_objects(groups), 1):
        if f.stop - f.start >= high and t.stop - t.start >= long:
            out[f, t] |= groups[f, t] == i
    return out


def hums(level, frames_per_second, near=1):
    """The frequencies whose level (frequencies, frames) hardly changes from start to end, and the `near` next to them."""
    if level.shape[1] < 1.5 * frames_per_second:
        return np.zeros((len(level), 1), bool)
    smooth = uniform_filter1d(level ** 2, round(0.2 * frames_per_second), axis=1)
    low, high = np.percentile(10 * np.log10(smooth + 1e-12), (5, 95), axis=1)
    return maximum_filter1d(high - low < HUM, 2 * near + 1)[:, None]


def steady_tones(wav, sr):
    """The tones of wav that hold their frequency for long, such as a horn's, cut out narrowly.

    Four times the frame tells a tone from the noise beside it four times as finely: less hiss is kept with it, and
    weaker tones, such as the low ones of a horn in traffic, stand out."""
    n, hop = round(4 * FRAME * sr), round(2 * HOP * sr)
    edge = min(round(EDGE * sr), len(wav) - 1)
    if len(wav) < STEADY * sr:
        return np.zeros_like(wav)
    spec = stft(np.pad(wav, edge, mode="reflect"), sr, nperseg=n, noverlap=n - hop)[2]
    level = abs(spec)
    tone = median_filter(level, (1, round(STEADY * sr / hop) | 1), mode="nearest")
    broad = np.sqrt(np.maximum(uniform_filter1d(level ** 2, 5, axis=0), 0))  # a hum wanders a little, from one frequency to the next
    around = median_filter(level, (round(WIDE / 2 * n / sr) | 1, 1), mode="nearest")
    inside = np.zeros(level.shape[1], bool)
    inside[edge // hop:(edge + len(wav)) // hop + 1] = True
    heard = (np.arange(len(level)) * sr / n >= RUMBLE)[:, None]
    keep = without_spots((tone > STANDS_OUT * around) & inside & heard & ~hums(broad[:, inside], sr / hop, 4), 1,
                         round(STEADY * sr / hop)).astype(float)
    keep = np.maximum(keep, gaussian_filter(keep, 1))
    return np.pad(istft(spec * keep, sr, nperseg=n, noverlap=n - hop)[1], (0, n))[edge:edge + len(wav)]


def split(wav, sr, margin=MARGIN):
    """(kept, noise-like part), which add up to wav."""
    n, hop = round(FRAME * sr), round(HOP * sr)
    wav = np.asarray(wav, "float64")
    edge = min(round(EDGE * sr), len(wav) - 1)
    steady = steady_tones(wav, sr)
    spec, tones = (stft(np.pad(w, edge, mode="reflect"), sr, nperseg=n, noverlap=n - hop)[2] for w in (wav - steady, steady))
    level = abs(spec + tones)
    tone = median_filter(level, (1, round(LASTING * sr / hop) | 1), mode="nearest")
    stroke = median_filter(level, (round(WIDE * n / sr) | 1, 1), mode="nearest")
    inside = np.zeros(level.shape[1], bool)  # what is mirrored would make a spot at the end twice as long
    inside[edge // hop:(edge + len(wav)) // hop + 1] = True
    heard = (np.arange(len(level)) * sr / n >= RUMBLE)[:, None]
    beside = maximum_filter1d(abs(tones), round(WIDE * n / sr) | 1, axis=0)
    low = np.where(np.arange(len(level)) * sr / n < LOW, 2, 1)[:, None]
    lasting = (tone > low * margin * stroke) & (abs(spec) > BESIDE * beside) & ~hums(level[:, inside], sr / hop)
    keep = (without_spots(lasting & inside & heard, 1, round(SHORTEST * sr / hop))
            | without_spots((stroke > margin * tone) & inside, round(NARROWEST * n / sr), 1)).astype(float)
    keep = np.maximum(keep, gaussian_filter(keep, 1))
    power = abs(spec) ** 2
    whole = abs(tones) ** 2  # the steady tones are kept, so they are something as well
    near = [gaussian_filter1d(p.sum(0), AROUND * sr / hop) for p in ((power * keep ** 2 + whole) * heard, (power + whole) * heard)]
    share = 10 * np.log10((near[0] + 1e-20) / (near[1] + 1e-12))
    something = np.clip((share - SOMETHING[0]) / (SOMETHING[1] - SOMETHING[0]), 0, 1)
    held = gaussian_filter1d(maximum_filter1d(something, 2 * round(HOLD * sr / hop) + 1), AROUND * sr / hop)
    floor = 10 ** ((held * (PURE - FLOOR) - PURE) / 20)
    kept = istft(spec * (floor + (1 - floor) * keep * something) + tones * (floor + (1 - floor) * something), sr, nperseg=n, noverlap=n - hop)[1]
    kept = np.pad(kept, (0, n))[edge:edge + len(wav)]
    return kept.astype("float32"), (wav - kept).astype("float32")
