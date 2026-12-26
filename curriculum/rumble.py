"""
Compares one-microphone models on low rumble: how many dB of the noise each one
removes per frequency range, on the same scenes (the talkers and noises are the test's, no
model was trained on them). Noise counts where it is louder than the voice, as in score.py,
and what is left of it includes damage to the voice there.

  .venv/bin/python -m curriculum.rumble SOUNDS OUT --model regular=a.pt --model late=b.pt

The first model is the reference: the others' differences to it come with the 95 %
range over the scenes. OUT gets every scene's scores and, per kind of noise, a scene's sound dry,
before and after each model, at the same volume. A model with a late output is
also scored with that output muted: what it adds.
"""
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
import torch

from evaluate import compute_stoi
from denoiser.features import synthesis
from twomic.inputs import add_late, enhance, features
from twomic.make_scenes import endless_speech, wav_noise, wav_speech
from twomic.model import load_checkpoint
from twomic.scene import NoisePool, scene_parts
from twomic.settings import load_settings

from .score import si_sdr

KINDS = {"rumble": ("noise_coloured", ["brown"]), "hum": ("noise_hum", None), "hum at 50 Hz": ("noise_hum50", None), "pink": ("noise_coloured", ["pink"]),
         "white": ("noise_coloured", ["white"]), "real": ("noise_all", None)}  # real noises were in neither stage
# "noise_hum50" is left out if the folder isn't there
RANGES = {"30-80": (30, 80), "50-100": (50, 100), "100-200": (100, 200), "200-600": (200, 600), "below 600": (50, 600), "above 600": (600, 8000)}
FRAME = 2048  # 7.8 Hz per bin


def spectrum(wav):
    frames = np.lib.stride_tricks.sliding_window_view(wav, FRAME)[::FRAME // 4]
    return np.fft.rfft(frames * np.hanning(FRAME), axis=1)


def muted(model, wavs, own):
    """The first output alone of a model with a late one."""
    spec, x = features(wavs, own)
    return synthesis(add_late(model(x), x, spec, own)[0], own["stft"], wavs.shape[-1])


def db(a, b):
    return float(10 * np.log10((a + 1e-12) / (b + 1e-12)))


def score(heard, voice, out, sr):
    v, n, o = (spectrum(w) for w in (voice, heard - voice, out))
    f = np.fft.rfftfreq(FRAME, 1 / sr)
    pv, pn, left = abs(v) ** 2, abs(n) ** 2, abs(o - v) ** 2
    row = {"clarity": compute_stoi(voice, out, sr, extended=True), "si_sdr": si_sdr(voice, out),
           "snr": db(voice @ voice, (out - voice) @ (out - voice))}
    for name, (low, high) in RANGES.items():
        at = (pn > pv) & (f >= low) & (f < high)
        row[name] = db(pn[at].sum(), left[at].sum()) if at.any() else np.nan
        loud = (pv > 4 * pn) & (f >= low) & (f < high)
        row[f"voice {name}"] = db(pv[loud].sum(), (abs(o) ** 2)[loud].sum()) if loud.any() else np.nan
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sounds", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", action="append", required=True, help="NAME=model.pt")
    ap.add_argument("--count", type=int, default=60, help="Scenes per kind of noise.")
    ap.add_argument("--level", type=float, default=-3)
    ap.add_argument("--echoes", action="store_true", help="Rooms with echoes, which stages 1 and 2 don't have.")
    args = ap.parse_args()
    cfg = load_settings(["scene.places=[0.0,0.0107]"] + ([] if args.echoes else ["scene.rt60=[0,0]"]))
    cfg["scene"]["snr"] = [args.level, args.level]
    sr, length = 16000, 64000
    models = {m.partition("=")[0]: load_checkpoint(m.partition("=")[2], cfg, torch.device("cpu")) for m in args.model}
    speakers = wav_speech(args.sounds / "test" / "speech", sr)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, jobs = {}, {}
    with ProcessPoolExecutor(3) as pool:
        for kind, (folder, names) in KINDS.items():
            if not (args.sounds / "test" / folder).exists():
                continue
            noise = wav_noise(args.sounds / "test" / folder, 0, sr)[0]
            noises = NoisePool({k: w for k, w in noise.items() if not names or k in names})
            talk, rng = endless_speech(speakers, length, sr, random.Random(11), cfg), np.random.default_rng(11)
            for i in range(args.count):
                heard, voice, _, _ = scene_parts(next(talk)[1], noises, cfg, rng, None)
                heard, voice = heard[:, 0].astype("float32"), voice.astype("float32")
                sounds = {"untouched": heard}
                for name, (model, own) in models.items():
                    with torch.no_grad():
                        sounds[name] = enhance(model.eval(), torch.from_numpy(heard)[None], own).numpy()
                        if own["twomic"]["late_channels"]:
                            sounds[f"{name} muted"] = muted(model, torch.from_numpy(heard)[None], own).numpy()
                for name, wav in sounds.items():
                    jobs.setdefault((kind, name), []).append(pool.submit(score, heard, voice, wav, sr))
                if i == 0:
                    gain = 0.9 / max(abs(w).max() for w in (voice, *sounds.values()))
                    for name, wav in {"dry": voice, "before": heard,
                                      **{f"after-{n}": w for n, w in sounds.items() if n in models}}.items():
                        soundfile.write(args.out / f"{kind}-{name}.wav", wav * gain, sr)
        for (kind, name), some in jobs.items():
            rows.setdefault(kind, {})[name] = [j.result() for j in some]
    (args.out / "scores.json").write_text(json.dumps(rows))
    reference = next(iter(models))
    for kind, by_model in rows.items():
        print(f"\n{kind}, {args.level:g} dB, {args.count} scenes")
        for m in by_model["untouched"][0]:
            get = {n: np.array([r[m] for r in rs], float) for n, rs in by_model.items()}
            line = f"  {m:16s}" + "".join(f"{n} {np.nanmean(v):7.3f}   " for n, v in get.items())
            for n in [n for n in get if n not in ("untouched", reference)]:
                d = get[n] - get[reference]
                d = d[np.isfinite(d)]
                if len(d) > 1:
                    line += f"| {n} {d.mean():+.3f} ±{1.96 * d.std(ddof=1) / len(d) ** 0.5:.3f}, better in {100 * (d > 0).mean():.0f} %  "
            print(line)


if __name__ == "__main__":
    main()
