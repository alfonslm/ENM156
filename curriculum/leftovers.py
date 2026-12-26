"""
Sounds for a round on what a model leaves behind: measures, per frequency band,
how much of the training noise a model lets through, and makes more noise like
that. A new stage gets all of the last one's sounds and, as a third of its
noise, made-up ones: noise that is strongest where the most was left, with a
little chance in every band and a level that drifts, and hums (get_sounds.py).

Only training sounds are measured, never the test's, so the test stays unseen.
And only frequencies are taken from them: a recording isn't used more often
because little of it was removed, since what is left of it may be a sound to keep.

  .venv/bin/python -m curriculum.leftovers SOUNDS MODEL 5_leftovers
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from twomic.inputs import enhance
from twomic.make_scenes import endless_speech, wav_noise, wav_speech
from twomic.model import load_checkpoint
from twomic.scene import NoisePool, scene_parts
from twomic.settings import load_settings

from .get_sounds import SR, hum, link, write
from .score import FRAME, listens_at, spectrum

EDGES = [50, 100, 150, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8001]
MEASURED = 300  # recordings
SHARE = 1 / 3  # of the new stage's noise recordings are made up here
HUMS = 1 / 3  # of those are hums
SECONDS = 8


def measure(folder, model_path, count):
    """(noise before, noise left): the energy per band of EDGES where the noise is louder than the voice, at -3 dB, the
    mean over recordings that count the same."""
    cfg, device = load_settings([]), torch.device("cpu")
    model, own = load_checkpoint(model_path, cfg, device)
    model.eval()
    cfg["scene"].update(places=[list(p) for p in listens_at(own)], snr=[-3, -3], point_noises=[0, 0])
    length = round(cfg["scene"]["seconds"] * SR)
    noise = wav_noise(folder / "noise", 0, SR)[0]
    names = sorted(name for name, wav in noise.items() if len(wav) >= length)
    talk = endless_speech(wav_speech(folder / "speech", SR), length, SR, random.Random(1), cfg)
    rng, rows = np.random.default_rng(1), []
    band = np.digitize(np.arange(1, FRAME // 2 + 1) * SR / FRAME, EDGES) - 1
    for name in random.Random(0).sample(names, min(count, len(names))):
        heard, voice, _, _ = scene_parts(next(talk)[1], NoisePool({name: noise[name]}), cfg, rng)
        with torch.no_grad():
            out = enhance(model, torch.from_numpy(heard.T.astype("float32").copy()), own).numpy()
        v, n, o = (spectrum(wav) for wav in (voice, heard[:, 0] - voice, out))
        louder = abs(n) ** 2 > abs(v) ** 2
        energy = [np.bincount(band[band >= 0], (abs(x) ** 2 * louder).sum(0)[band >= 0], len(EDGES) - 1) for x in (n, o - v)]
        rows.append(np.stack(energy) / energy[0].sum())
    return np.mean(rows, 0)


def like(left, samples, rng):
    """Noise with about `left` in each band: every band up to 6 dB off, and the whole drifting by a few dB."""
    f = np.fft.rfftfreq(samples, 1 / SR)
    wide = np.diff(EDGES)
    level = 10 * np.log10(left / wide + 1e-12) + rng.uniform(-6, 6, len(left))
    middle = np.sqrt(np.multiply(EDGES[:-1], EDGES[1:]))
    curve = np.interp(np.log(np.maximum(f, 20)), np.log(middle), level) - 24 * np.maximum(0, np.log2(EDGES[0] / np.maximum(f, 20)))
    wav = np.fft.irfft(np.fft.rfft(rng.normal(size=samples)) * 10 ** (curve / 20), samples)
    t = np.arange(samples) / SR
    drift = sum(rng.uniform(0, 3) * np.sin(2 * np.pi * (rng.uniform(0.05, 1) * t + rng.random())) for _ in range(2))
    wav = wav * 10 ** (drift / 20)
    return 0.1 * wav / wav.std()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sounds", type=Path, help="get_sounds.py's folder.")
    ap.add_argument("model", help="The model.pt whose leftovers count.")
    ap.add_argument("stage", help="Folder to make in SOUNDS.")
    ap.add_argument("--like", default="4_all", help="The stage whose sounds the new one gets as well.")
    ap.add_argument("--count", type=int, default=MEASURED, help="Noise recordings to measure.")
    args = ap.parse_args()
    old, new = args.sounds / args.like, args.sounds / args.stage
    before, left = measure(old, args.model, args.count)
    print("Hz           dB removed   share of what is left")
    for low, high, b, x in zip(EDGES, EDGES[1:], before, left):
        print(f"{low:5d}-{high - (high > 8000):<5d}{10 * np.log10(b / x):9.1f}{100 * x / left.sum():15.1f} %")
    for part in old.iterdir():
        for path in part.glob("*.wav"):
            link(new / part.name, path)
    many = len(list((old / "noise").glob("*.wav")))
    extra, rng = round(many * SHARE / (1 - SHARE)), np.random.default_rng(5)
    for n in range(extra):
        wav = hum(SECONDS * SR, rng) if n < extra * HUMS else like(left, SECONDS * SR, rng)
        write(new / "noise", f"left_{n:04d}", wav)
    (new / "leftovers.json").write_text(json.dumps({"edges": EDGES, "before": before.tolist(), "left": left.tolist()}))
    print(f"{extra} made-up noises beside {many}")


if __name__ == "__main__":
    main()
