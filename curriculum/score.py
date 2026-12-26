"""
Scores models on test scenes from easy to hard, each at several noise levels:

  coloured, hum, traffic, all   recorded voices no model was trained on, in
                   white, pink or brown noise, made-up hums, traffic, and all noise
  all+event        with a distinct sound a model should keep
  fresh, fresh+all made-up voices reading lorem ipsum, in newly made coloured
                   noise and in all noise
  seen             voices and noise that were trained on

A model that knows its training sounds by heart improves "seen" far more than
"fresh". The first scores are always those of the untouched sound, and what
counts is how much a model improves on them: --records writes a file per model
with the score without it, with it, and the difference. --samples writes what
some scenes sound like dry, before and after the model, as separate files. The
scenes are simulated, so the voice, the distinct sound and the noise in each
are known apart, and the output is compared with them directly:

  noise     dB the noise is turned down, where it is louder than the rest
            (what the output has too much or too little there, against the noise)
  noise_a   the same with the A curve, nearer to what is heard: rumble hardly counts
  voice     dB the voice is turned down where it stands out by 6 dB
  event     the same for the distinct sound. 0 = kept, 20 = as good as gone. Only where its loudest 0.1 s is at most
            10 dB below the voice's: nobody would miss a quieter one
  clarity   ESTOI against the dry voice (scenes without a distinct sound)
  SNR       dB of the voice, and the distinct sound, over what differs from them
  si_sdr    the same whatever the output's volume
  chirps    log ratio of the leftover noise's kurtosis to the noise's own (Uemura
            et al. 2008): how much of the leftover is short isolated tones,
            "musical noise". 0 = none, above about 0.5 clearly audible
  steady    dB less steady background against the rest (noisiness.py). The only
            one that needs no answer key, so it works on real recordings too

  .venv/bin/python -m curriculum.score data/curriculum --model a.pt --model b.pt --records records/
"""
import argparse
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile
import torch

from denoiser.config import add_config_args, get_device
from evaluate import compute_stoi
from twomic.inputs import enhance
from twomic.make_scenes import endless_speech, event_files, wav_noise, wav_speech
from twomic.model import load_checkpoint
from twomic.scene import NoisePool, scene_parts
from twomic.settings import load_settings

from .noisiness import background_ratio

SETS = {  # speech, noise, distinct sounds
    "fresh": ("test/speech_fresh", "test/noise_coloured", None),
    "fresh+all": ("test/speech_fresh", "test/noise_all", None),
    "coloured": ("test/speech", "test/noise_coloured", None),
    "hum": ("test/speech", "test/noise_hum", None),
    "traffic": ("test/speech", "test/noise_traffic", None),
    "all": ("test/speech", "test/noise_all", None),
    "all+event": ("test/speech", "test/noise_all", "test/events"),
    "seen": ("4_all/speech", "4_all/noise", None)}
# The microphones in every test scene: today's row, and the 10.7 mm triangle (front corner = the row's first). A model gets
# those it was trained with, so models with either are scored on the same scenes
PLACES = [0.0, 0.00535, 0.0107, 0.0214, [0.00927, 0.00535, 0.0], [0.00927, -0.00535, 0.0]]
LEVELS = (-3, 5, 15)
STANDS_OUT = 6.0  # dB
CLEAR = -10.0  # dB of a distinct sound against the voice, the loudest 0.1 s of both, from where on it counts
FRAME = 512
FLOOR = 40.0  # dB; more than this counts as this
SAMPLES = {("fresh", -3), ("all", -3), ("all", 5), ("all+event", 5)}  # the first scene of each
BEFORE_TOO = ("clarity", "snr", "si_sdr")  # the others already compare with the untouched sound
SHOWN = {"noise": 1, "noise_a": 1, "voice": 1, "event": 1, "clarity": 3, "snr": 1, "si_sdr": 1, "chirps": 2, "steady": 1}


def make_scenes(folder, count, cfg, seed):
    """[(set, level, microphones (samples, mics), voice, event)]. The same talkers and rooms at every level."""
    sr, length = cfg["data"]["sample_rate"], round(cfg["scene"]["seconds"] * cfg["data"]["sample_rate"])
    out = []
    for name, (speech, noise, distinct_sounds) in SETS.items():
        if not (folder / noise).exists():
            print(f"No {folder / noise}, so no {name!r} test: remake the sounds")
            continue
        speakers = wav_speech(folder / speech, sr)
        events = event_files(folder / distinct_sounds, 0, sr)[0] if distinct_sounds else []
        pool = NoisePool(wav_noise(folder / noise, 0, sr)[0])
        for level in LEVELS:
            talk, rng = endless_speech(speakers, length, sr, random.Random(seed), cfg), np.random.default_rng(seed)
            own = {**cfg, "scene": {**cfg["scene"], "snr": [level, level]}}
            for _ in range(count):
                event = events[rng.integers(len(events))][1] if events else None
                heard, voice, distinct, _ = scene_parts(next(talk)[1], pool, own, rng, event)
                out.append((name, level, heard.astype("float32"), voice.astype("float32"), distinct.astype("float32")))
    return out


def spectrum(wav):
    frames = np.lib.stride_tricks.sliding_window_view(wav, FRAME)[::FRAME // 2]
    return np.fft.rfft(frames * np.hanning(FRAME), axis=1)[:, 1:]


def a_curve(f):
    """How much the power at f Hz counts with A-weighting (IEC 61672), 1 at 1 kHz."""
    f2 = np.asarray(f, float) ** 2
    gain = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return (gain * 10 ** (2.0 / 20)) ** 2


def lowered(before, after):
    """dB, limited to FLOOR either way."""
    return float(np.clip(10 * np.log10((before + 1e-12) / (after + 1e-12)), -FLOOR, FLOOR))


def si_sdr(target, out):
    if not out.any():
        return np.nan
    same = (out @ target) / (target @ target) * target
    return float(10 * np.log10((same @ same + 1e-12) / ((out - same) @ (out - same) + 1e-12)))


def kurtosis(power):
    """Per frequency over time, the mean: 2 for the power of Gaussian noise, more with isolated peaks."""
    power = power / (power.mean(0) + 1e-20)
    return float(np.median((power ** 2).mean(0)))


def loudness(event, voice, sr):
    """dB of the event against the voice, the loudest 0.1 s of both."""
    loudest = [np.convolve(np.square(wav, dtype=float), np.ones(sr // 10), "valid").max() for wav in (event, voice)]
    return float(10 * np.log10((loudest[0] + 1e-12) / (loudest[1] + 1e-12)))


def score(heard, voice, event, out, sr):
    target = voice + event
    v, e, n, o = (spectrum(w) for w in (voice, event, heard - target, out))
    pv, pe, pn, po = (abs(x) ** 2 for x in (v, e, n, o))
    ahead = 10 ** (STANDS_OUT / 10)
    at_noise, at_voice, at_event = pn > pv + pe, pv > ahead * (pe + pn), pe > ahead * (pv + pn)
    left, heard_a = abs(o - v - e) ** 2 * at_noise, a_curve(np.arange(1, pn.shape[1] + 1) * sr / FRAME)
    row = {"noise": lowered(pn[at_noise].sum(), left.sum()),
           "noise_a": lowered((pn * at_noise * heard_a).sum(), (left * heard_a).sum()),
           "voice": lowered(pv[at_voice].sum(), po[at_voice].sum()) if at_voice.any() else np.nan,
           "snr": float(10 * np.log10((target @ target) / ((out - target) @ (out - target) + 1e-9))),
           "si_sdr": si_sdr(target, out), "event": np.nan, "clarity": np.nan}
    if event.any():
        row["event"] = lowered(pe[at_event].sum(), po[at_event].sum()) if at_event.any() and loudness(event, voice, sr) > CLEAR else np.nan
    else:
        row["clarity"] = compute_stoi(voice, out, sr, extended=True)
    level = (pv + pe).sum(1)
    pause = level < level.max() * 1e-3  # frames where only noise is heard
    heard_any = pause.sum() >= 20 and po[pause].any()
    row["chirps"] = float(np.log(kurtosis(po[pause]) / kurtosis(pn[pause]))) if heard_any else np.nan
    row["steady"] = float(np.clip(background_ratio(heard, sr) - background_ratio(out, sr), -FLOOR, FLOOR))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="get_sounds.py's folder.")
    ap.add_argument("--model", action="append", default=[], help="A model.pt or NAME=model.pt (repeatable). NAME is "
                    "otherwise its folder's.")
    ap.add_argument("--count", type=int, default=50, help="Scenes per kind of noise and level.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--records", type=Path, help="Folder for a record per model.")
    ap.add_argument("--samples", type=Path, help="Folder for sounds dry, before and after, in a folder per model.")
    ap.add_argument("--hours", type=float, nargs=2, metavar=("REAL", "COUNTED"), help="Hours of recordings the model was "
                    "trained on, for the record: all of them, and with 80 %% of those before the newest stage (run.py).")
    add_config_args(ap)
    args = ap.parse_args()
    cfg = load_settings(args.set)
    device = get_device(cfg)
    loaded = {}
    for given in args.model:
        name, _, path = given.rpartition("=")
        loaded[name or Path(path).parent.name] = (path, *load_checkpoint(path, cfg, device))
    everywhere = [position(p) for p in PLACES]
    others = {p for _, _, own in loaded.values() for p in listens_at(own)} - set(everywhere)
    everywhere += sorted(others)
    if others:
        print(f"Microphones at other places than usual, {sorted(others)}: these scenes aren't quite the usual ones")
    cfg["scene"]["places"] = [list(p) for p in everywhere]
    sr = cfg["data"]["sample_rate"]
    scenes = make_scenes(args.folder, args.count, cfg, args.seed)
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        def judge(name, outputs):
            jobs = [pool.submit(score, h[:, 0], v, e, o, sr) for (_, _, h, v, e), o in zip(scenes, outputs)]
            results[name] = [{"set": s[0], "level": s[1], **job.result()} for s, job in zip(scenes, jobs)]
            show(name, results[name], results["untouched"])

        judge("untouched", [s[2][:, 0] for s in scenes])
        for name, (path, model, own) in loaded.items():
            model.eval()
            mics = [everywhere.index(p) for p in listens_at(own)]
            with torch.no_grad():
                outputs = [enhance(model, torch.from_numpy(s[2].T[mics].copy()).to(device), own).cpu().numpy()
                           for s in scenes]
            judge(name, outputs)
            if args.records:
                write_record(args, name, path, results)
            if args.samples:
                write_samples(args.samples / name, scenes, outputs, results["untouched"], results[name], sr)


def listens_at(own):
    return [position(own["scene"]["places"][m]) for m in own["twomic"]["mics"]]


def position(place):
    """m behind, above and out from the first microphone, to the micrometre."""
    return tuple(round(float(x), 6) for x in (place if isinstance(place, (list, tuple)) else (place, 0, 0)))


def means(rows):
    """{set: {level: {score: mean}}}"""
    out = {}
    for kind in SETS:
        for level in LEVELS:
            some = [r for r in rows if r["set"] == kind and r["level"] == level]
            values = {m: [r[m] for r in some if np.isfinite(r[m])] for m in SHOWN}
            if some:
                out.setdefault(kind, {})[str(level)] = {m: round(float(np.mean(v)), 4) for m, v in values.items() if v}
    return out


def write_record(args, name, path, results):
    without, with_it = means(results["untouched"]), means(results[name])
    better = {kind: {level: {m: round(v - without[kind][level][m], 4) for m, v in scores.items() if m in without[kind][level]}
                     for level, scores in levels.items()} for kind, levels in with_it.items()}
    args.records.mkdir(parents=True, exist_ok=True)
    trained = {"training_hours": dict(zip(("real", "counted"), args.hours))} if args.hours else {}
    record = {"model": name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
              "scored": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "test": {"seed": args.seed, "scenes_per_cell": args.count, "set": args.set}, **trained,
              "goals": {"noise": "at least 20"},
              "higher is better": ["noise", "noise_a", "clarity", "snr", "si_sdr", "steady"],
              "closer to 0 is better": ["voice", "event", "chirps"],
              "without_model": without, "with_model": with_it, "improvement": better}
    (args.records / f"{name}.json").write_text(json.dumps(record, indent=1))


def write_samples(folder, scenes, outputs, before, after, sr):
    """NAME-dry.wav (what a model should give), NAME-before.wav and NAME-after.wav at the same volume, and samples.json with the scores of each."""
    folder.mkdir(parents=True, exist_ok=True)
    scores, clearest = {}, {}
    for i, (kind, level, _, voice, event) in enumerate(scenes):  # with a distinct sound, the scene where it is loudest
        if event.any() and (kind, level) in SAMPLES:
            clearest[kind, level] = max(clearest.get((kind, level), (-np.inf, i)), (loudness(event, voice, sr), i))
    for i, ((kind, level, heard, voice, event), out, b, a) in enumerate(zip(scenes, outputs, before, after)):
        name = f"{kind.replace('+', '-')}-{level}dB"
        if (kind, level) not in SAMPLES or name in scores or clearest.get((kind, level), (0, i))[1] != i:
            continue
        dry = voice + event
        gain = 0.9 / max(abs(wav).max() for wav in (dry, heard[:, 0], out))
        for when, wav in (("dry", dry), ("before", heard[:, 0]), ("after", out)):
            soundfile.write(folder / f"{name}-{when}.wav", wav * gain, sr)
        scores[name] = {when: {m: round(row[m], 4) for m in SHOWN if np.isfinite(row[m])}
                        for when, row in (("before", b), ("after", a))}
    (folder / "samples.json").write_text(json.dumps(scores, indent=1))


def show(name, rows, untouched):
    """A table. BEFORE_TOO's scores are shown before and after."""
    compared = rows is not untouched
    width = {m: 17 if compared and m in BEFORE_TOO else 9 for m in SHOWN}
    print(f"\n{name}{' (before > after)' if compared else ''}\n{'':16s}" + "".join(f"{m:>{width[m]}s}" for m in SHOWN))
    first = means(untouched)
    for kind, levels in means(rows).items():
        for level, scores in levels.items():
            cells = [f"{scores[m]:.{digits}f}" if m in scores else "" for m, digits in SHOWN.items()]
            if compared:
                cells = [f"{first[kind][level][m]:.{SHOWN[m]}f} > {c}" if c and m in BEFORE_TOO else c
                         for m, c in zip(SHOWN, cells)]
            print(f"{kind:10s}{level:>4s} dB" + "".join(f"{c:>{width[m]}s}" for m, c in zip(SHOWN, cells)), flush=True)


if __name__ == "__main__":
    main()
