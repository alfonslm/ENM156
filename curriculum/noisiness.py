"""
How noise-like a recording is, 0..1: the share of its energy that a steady
background explains. Hiss, a fan or rain score near 1, because every moment
sounds like the ones around it. A falling pan, a knock or a bark stands far
above what is around it and scores near 0.

Per frequency band, the background is the median level of the second before and
after. Energy up to HEADROOM dB above it counts as background, which is what
steady noise varies by on its own; the rest is something distinct.

It measures how steady a sound is, not whether anybody wants to hear it: a
siren or a constant beep scores as noise too.

  .venv/bin/python -m curriculum.noisiness FOLDER [--json scores.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

FRAME = 0.032  # s, with half as much between frames
AROUND = 1.0  # s before and after that the background is taken from
HEADROOM = 6.0  # dB
BANDS = 16
SILENCE = 1e-10  # power (-100 dBFS) that is always background, so digital silence isn't one


def band_power(wav, sr):
    """(bands, frames): the power in bands equally wide on the mel scale."""
    n = round(FRAME * sr)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wav, (0, max(0, n - len(wav)))), n)[::n // 2]
    window = np.hanning(n)
    power = abs(np.fft.rfft(frames * window, axis=1)) ** 2 * 2 / (window.sum() ** 2)
    mel = np.log1p(np.fft.rfftfreq(n, 1 / sr) / 700)
    band = np.minimum((mel / mel[-1] * BANDS).astype(int), BANDS - 1)
    band[0] = -1  # the constant offset isn't sound
    return np.stack([power[:, band == b].sum(1) for b in range(BANDS)])


def steady_and_rest(wav, sr):
    """The energy a steady background explains, and the rest."""
    power = band_power(np.asarray(wav, "float64"), sr)
    size = 2 * round(AROUND / (FRAME / 2)) + 1
    background = median_filter(power, (1, size), mode="reflect") * 10 ** (HEADROOM / 10)
    steady = np.minimum(power, background + SILENCE).sum()
    return float(steady), float(power.sum() - steady)


def noisiness(wav, sr):
    steady, rest = steady_and_rest(wav, sr)
    return steady / (steady + rest) if steady + rest > 0 else 1.0


def background_ratio(wav, sr):
    """dB of steady background over everything that stands out of it. A denoiser lowers
    it; turning the whole sound down doesn't."""
    steady, rest = steady_and_rest(wav, sr)
    return 10 * np.log10((steady + 1e-12) / (rest + 1e-12))


def main():
    import soundfile as sf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="WAV files.")
    ap.add_argument("--json", help="Also write {file: score} here.")
    args = ap.parse_args()
    scores = {}
    for path in sorted(Path(args.folder).rglob("*.wav")):
        wav, sr = sf.read(path, dtype="float32")
        scores[path.name] = noisiness(wav if wav.ndim == 1 else wav[:, 0], sr)
    for name, score in sorted(scores.items(), key=lambda item: item[1]):
        print(f"{score:.2f}  {name}")
    if args.json:
        Path(args.json).write_text(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
