"""How loud a clip sounds, next to its plain level: for reports, not for training.

    python -m curriculum.loudness before.wav after.wav [more afters]

Prints three levels per clip, and how much each differs from the first clip:

- dB: the plain level, every frequency counts the same
- LUFS: the loudness of ITU-R BS.1770, which counts the lowest bass less and the treble slightly more
- speech: LUFS with an extra tilt by how much each frequency matters for understanding speech (the band
  importance of ANSI S3.5-1997), so that 1 to 4 kHz counts most and rumble little. This one is ours, not a standard.

LUFS leaves out quiet parts of a clip. Here the parts to count are chosen on the first clip and used for all, since an
after that is nearly silent would otherwise have no loudness at all, or be judged on its loudest moment only.
"""
import sys

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

# ANSI S3.5-1997, table 3: how much each third of an octave matters for understanding average speech
IMPORTANCE = {160: .0083, 200: .0095, 250: .0150, 315: .0289, 400: .0440, 500: .0578, 630: .0653, 800: .0711,
              1000: .0818, 1250: .0844, 1600: .0882, 2000: .0898, 2500: .0868, 3150: .0844, 4000: .0771,
              5000: .0527, 6300: .0364, 8000: .0185}
BELOW = 12  # dB per octave that the tilt falls below the lowest band, which the standard doesn't cover


def k_weighted(wav, sr):
    """The filter of BS.1770, for any sample rate."""
    k, q = np.tan(np.pi * 1681.974450955533 / sr), 0.7071752369554196
    high = 10 ** (3.999843853973347 / 20)
    band, a0 = high ** 0.4996667741545416, 1 + k / q + k * k
    wav = lfilter(np.array([high + band * k / q + k * k, 2 * (k * k - high), high - band * k / q + k * k]) / a0,
                  [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0], wav)
    k, q = np.tan(np.pi * 38.13547087602444 / sr), 0.5003270373238773
    a0 = 1 + k / q + k * k
    return lfilter([1, -2, 1], [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0], wav)


def tilt(hz):
    """dB to add at each frequency, 0 at 1 kHz."""
    bands = np.log2(list(IMPORTANCE))
    gain = 10 * np.log10(np.array(list(IMPORTANCE.values())) / IMPORTANCE[1000])
    at = np.log2(np.maximum(hz, 1))
    return np.interp(at, bands, gain) - BELOW * np.maximum(bands[0] - at, 0)


def speech_weighted(wav, sr):
    spec = np.fft.rfft(k_weighted(wav, sr))
    return np.fft.irfft(spec * 10 ** (tilt(np.fft.rfftfreq(len(wav), 1 / sr)) / 20), len(wav))


def power(wav, sr):
    """Mean square of every 0.4 s, a new one each 0.1 s."""
    size, hop = round(0.4 * sr), round(0.1 * sr)
    return np.array([np.mean(wav[i:i + size] ** 2) for i in range(0, max(len(wav) - size, 0) + 1, hop)])


def lufs(power):
    return -0.691 + 10 * np.log10(power + 1e-15)


def counted(wav, sr):
    """Which 0.4 s parts BS.1770 counts: over -70 LUFS, and at most 10 below the mean of those."""
    parts = power(k_weighted(wav, sr), sr)
    loud = lufs(parts) > -70
    return loud & (lufs(parts) > lufs(parts[loud].mean()) - 10) if loud.any() else np.ones(len(parts), bool)


def levels(wav, sr, parts=None):
    """dB, LUFS and speech-tilted loudness; parts from counted() of the clip to compare with."""
    parts = counted(wav, sr) if parts is None else parts
    return (10 * np.log10(np.mean(wav ** 2) + 1e-15),
            lufs(power(k_weighted(wav, sr), sr)[parts].mean()), lufs(power(speech_weighted(wav, sr), sr)[parts].mean()))


if __name__ == "__main__":
    clips = [sf.read(name) for name in sys.argv[1:]]
    first, sr = clips[0]
    parts = counted(first, sr)
    base = levels(first, sr, parts)
    print(f"{'':40}{'dB':>16}{'LUFS':>16}{'speech':>16}")
    for name, (wav, rate) in zip(sys.argv[1:], clips):
        assert rate == sr and len(wav) == len(first), f"{name}: another length or sample rate than the first clip"
        print(f"{name[-39:]:40}" + "".join(f"{v:8.1f} ({v - b:+5.1f})" for v, b in zip(levels(wav, sr, parts), base)))
