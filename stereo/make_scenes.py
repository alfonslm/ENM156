"""
Writes simulated recordings of microphones at both ears (stereo/scene.py, settings in
[scene]) as parquet files like VoiceBank's: "noisy" is a WAV with the
left ear's microphones, front to rear, and then the right ear's, and "clean"
the talker at the front one of each. Speech and noise come from folders of
16 kHz WAV files (speaker = the file name up to the first "_"), or from
VoiceBank-DEMAND without --speech and --noise, as in twomic/make_scenes.py.

  .venv/bin/python -m stereo.make_scenes data/stereo train --count 4000 --speech speech/ --noise noise/
  .venv/bin/python -m stereo.make_scenes data/stereo test --count 200 --speech other_speech/ --noise other_noise/
"""
import argparse
import multiprocessing
import os
import random
from pathlib import Path

import numpy as np

from denoiser.config import add_config_args
from denoiser.make_mixtures import ParquetWriter
from twomic.make_scenes import endless_speech, voicebank, wav_noise, wav_speech
from twomic.scene import NoisePool

from .scene import make_scene
from .settings import load_settings

_shared = {}  # what every worker process keeps


def _start(noise, cfg):
    _shared.update(pool=NoisePool(noise), cfg=cfg)


def _scene(job):
    seed, n, speaker, clip = job
    # its own random numbers, so the scenes don't depend on how many processes make them
    return n, speaker, make_scene(clip, _shared["pool"], _shared["cfg"], np.random.default_rng([seed, n]))


def write(out_dir, split, count, speakers, noise, cfg, seed, workers):
    sr, length = cfg["data"]["sample_rate"], round(cfg["scene"]["seconds"] * cfg["data"]["sample_rate"])
    talk = endless_speech(speakers, length, sr, random.Random(seed), cfg)
    writer = ParquetWriter(out_dir, split, sr)
    with multiprocessing.Pool(workers, _start, (noise, cfg)) as pool:
        for n, speaker, (noisy, clean, info) in pool.imap(_scene, ((seed, n, *next(talk)) for n in range(count))):
            writer.add(f"{split}_{n:05d}", clean, noisy, speaker=speaker, **info)
            if (n + 1) % 500 == 0:
                print(f"  {split}: {n + 1} of {count} scenes", flush=True)
    writer.close()
    print(f"{split}: {count} scenes of {length / sr} s, {len(speakers)} speakers, {len(noise)} noises")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="Folder for the parquet files.")
    ap.add_argument("split", choices=("train", "test"))
    ap.add_argument("--count", type=int, required=True, help="Scenes to make.")
    ap.add_argument("--speech", help="Folder of WAV files with clean speech.")
    ap.add_argument("--noise", help="Folder of WAV files with noise.")
    ap.add_argument("--val-count", type=int, default=200, help="train: validation scenes to make as well.")
    ap.add_argument("--val-speakers", type=int, default=4, help="train: speakers kept for validation.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="Processes that make scenes.")
    add_config_args(ap)
    args = ap.parse_args(argv)
    if bool(args.speech) != bool(args.noise):
        ap.error("give both --speech and --noise, or neither for VoiceBank-DEMAND")
    cfg = load_settings(args.set)
    out_dir, sr = Path(args.out_dir), cfg["data"]["sample_rate"]
    for split in ("train", "val") if args.split == "train" else ("test",):
        if any(out_dir.glob(f"{split}-*.parquet")):
            raise SystemExit(f"{out_dir} already holds {split} files; remove them or pick another folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    share = cfg["mix"]["val_noise_share"] if args.split == "train" else 0
    if args.speech:
        speakers, (noise, val_noise) = wav_speech(args.speech, sr), wav_noise(args.noise, share, sr)
    else:
        speakers, (noise, val_noise) = voicebank(cfg, args.split, share)
    if args.split == "train":
        names = sorted(speakers)
        if not 0 < args.val_speakers < len(names):
            raise SystemExit(f"--val-speakers must leave speakers to train on; there are {len(names)}")
        kept = {s: speakers.pop(s) for s in names[-args.val_speakers:]}
        write(out_dir, "val", args.val_count, kept, val_noise, cfg, args.seed + 1, args.workers)
    write(out_dir, args.split, args.count, speakers, noise, cfg, args.seed, args.workers)


if __name__ == "__main__":
    main()
