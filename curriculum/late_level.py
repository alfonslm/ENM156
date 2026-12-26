"""
How much sound the late output of a two-output model sends: its level next to
the first output's (dB, 0 = as loud), and how much louder or quieter it makes
the sum, per frequency range and kind of sound, on the test's voices.

  .venv/bin/python -m curriculum.late_level SOUNDS MODEL
"""
import random
import sys
from pathlib import Path

import numpy as np
import torch

from denoiser.features import synthesis
from twomic.inputs import add_late, features
from twomic.make_scenes import endless_speech, wav_noise, wav_speech
from twomic.model import load_checkpoint
from twomic.scene import NoisePool, scene_parts
from twomic.settings import load_settings

from .rumble import FRAME, KINDS, RANGES, db, spectrum

RANGES = {**RANGES, "all": (50, 8000)}


def main():
    sounds, path = Path(sys.argv[1]), sys.argv[2]
    cfg = load_settings(["scene.places=[0.0,0.0107]", "scene.rt60=[0,0]", "scene.snr=[-3,-3]"])
    model, own = load_checkpoint(path, cfg, torch.device("cpu"))
    model.eval()
    f = np.fft.rfftfreq(FRAME, 1 / 16000)
    print(f"{'':38s}" + "".join(f"{r:>12s}" for r in RANGES))
    for kind, (folder, names) in {**KINDS, "voice alone": ("noise_coloured", ["white"])}.items():
        if not (sounds / "test" / folder).exists():
            continue
        noise = wav_noise(sounds / "test" / folder, 0, 16000)[0]
        noises = NoisePool({k: w for k, w in noise.items() if not names or k in names})
        talk, rng = endless_speech(wav_speech(sounds / "test" / "speech", 16000), 64000, 16000, random.Random(11), cfg), np.random.default_rng(11)
        power = np.zeros((4, len(f)))  # first, late, sum, heard
        for _ in range(20):
            heard, voice, _, _ = scene_parts(next(talk)[1], noises, cfg, rng, None)
            wav = torch.from_numpy((voice if kind == "voice alone" else heard[:, 0]).astype("float32"))[None]
            with torch.no_grad():
                spec, x = features(wav, own)
                first, late = (synthesis(s, own["stft"], 64000).numpy() for s in add_late(model(x), x, spec, own))
            power += [(abs(spectrum(w)) ** 2).sum(0) for w in (first, late, first + late, wav[0].numpy())]
        at = {r: (f >= a) & (f < b) for r, (a, b) in RANGES.items()}
        for title, a, b in (("late against first", 1, 0), ("late against what is heard", 1, 3), ("sum against first alone", 2, 0)):
            print(f"{kind + ': ' + title:38s}"
                  + "".join(f"{db(power[a][i].sum(), power[b][i].sum()):12.1f}" for i in at.values()))


if __name__ == "__main__":
    main()
