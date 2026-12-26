"""
Writes simulated two-microphone recordings (twomic/scene.py, settings in
[scene]) as parquet files like VoiceBank's: "noisy" is a WAV with both
microphones, "clean" the talker at microphone 0. Speech and noise are normal
one-microphone recordings, from

  folders of 16 kHz WAV files (speaker = the file name up to the first "_"), or
  VoiceBank-DEMAND, without --speech and --noise: its clean speech, and what
  it added to it (noisy - clean), joined with noise of the same type

"train" also writes the validation scenes, with the last --val-speakers
speakers and a share (mix.val_noise_share) of each noise that training never
gets. "test" uses everything it is given: point it at other recordings.

  .venv/bin/python -m twomic.make_scenes data/scenes train --count 4000 --speech speech/ --noise noise/
  .venv/bin/python -m twomic.make_scenes data/scenes test --count 200 --speech other_speech/ --noise other_noise/
  .venv/bin/python -m twomic.make_scenes data/scenes train --count 4000      # from VoiceBank-DEMAND
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from denoiser.config import add_config_args, resolve_path
from denoiser.data import load_pairs, split_files
from denoiser.make_mixtures import JoinedNoise, ParquetWriter, speech_clips, split_noise_pieces

from .scene import NoisePool, make_scene
from .settings import load_settings

AT_ONCE = 40  # utterances of a speaker read at a time
JOINED = 60  # s of each of VoiceBank's noise types, joined from its short pieces


def read_wav(path, sr, channels=False):
    wav, file_sr = sf.read(path, dtype="float32")
    if file_sr != sr:
        raise SystemExit(f"{path}: {file_sr} Hz, expected {sr} Hz")
    return wav if wav.ndim == 1 or channels else wav[:, 0]


def wav_files(folder):
    files = sorted(Path(folder).rglob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files in {folder}")
    return files


def wav_speech(folder, sr):
    """speaker -> [(id, function that reads it)]"""
    speakers = defaultdict(list)
    for path in wav_files(folder):
        speakers[path.stem.split("_")[0]].append((path.stem, lambda path=path: read_wav(path, sr)))
    return speakers


def wav_noise(folder, val_share, sr):
    """(train, validation) recordings by name: the end of each one is validation only."""
    train, val = {}, {}
    for path in wav_files(folder):
        wav = read_wav(path, sr)
        cut = round(len(wav) * (1 - val_share))
        train[path.stem], val[path.stem] = wav[:cut], wav[cut:]
    return train, val


def voicebank(cfg, split, val_share):
    """The same two things from VoiceBank's own files of a split."""
    sr, mix = cfg["data"]["sample_rate"], cfg["mix"]
    log = resolve_path(mix["voicebank_logs"]) / {"train": "log_trainset_28spk.txt", "test": "log_testset.txt"}[split]
    kinds = {line.split()[0]: line.split()[1] for line in log.read_text().splitlines() if line.strip()}
    files = split_files({"data": {**cfg["data"], f"{split}_dir": ""}}, split)
    ids = [i for f in files for i in pq.read_table(f, columns=["id"]).column("id").to_pylist()]
    speakers, noise = defaultdict(list), []
    for clip, (noisy, clean) in zip(ids, load_pairs(files, len(ids), sr)):
        speakers[clip.split("_")[0]].append((clip, lambda clean=clean: clean))
        noise.append((kinds[clip], noisy - clean))
    rng = random.Random(mix["seed"])
    joined = [{kind: JoinedNoise({kind: pieces}, sr, mix["crossfade"])(JOINED * sr, rng)[0]
               for kind, pieces in part.items() if pieces} for part in split_noise_pieces(noise, val_share, mix["seed"])]
    return speakers, joined


def endless_speech(speakers, length, sr, rng, cfg):
    """(speaker, clip of `length` samples), one speaker after the other, over and over."""
    def clips(utterances):
        while True:
            some = rng.sample(utterances, min(AT_ONCE, len(utterances)))
            made = 0
            for clean, _ in speech_clips([(i, read()) for i, read in some], length, sr, rng, cfg["mix"]):
                made += 1
                yield clean
            if not made:
                raise SystemExit(f"A speaker's utterances ({some[0][0]}, ...) don't fill one scene of {length / sr} s")

    sources = {speaker: clips(speakers[speaker]) for speaker in sorted(speakers)}
    while True:
        for speaker in rng.sample(list(sources), len(sources)):
            yield speaker, next(sources[speaker])


def event_files(folder, val_share, sr):
    """(train, validation) distinct sounds: every so many files are validation only. A second channel is a
    sound's noise-like part, which a model should remove."""
    clips = [(path.stem, read_wav(path, sr, channels=True)) for path in wav_files(folder)]
    every = round(1 / val_share) if val_share else 0
    val = clips[::every] if every else []
    return [clip for i, clip in enumerate(clips) if not every or i % every], val


def write(out_dir, split, count, speakers, noise, cfg, seed, events=()):
    sr, length = cfg["data"]["sample_rate"], round(cfg["scene"]["seconds"] * cfg["data"]["sample_rate"])
    writer, pool, rng = ParquetWriter(out_dir, split, sr), NoisePool(noise), np.random.default_rng(seed)
    talk = endless_speech(speakers, length, sr, random.Random(seed), cfg)
    for n in range(count):
        speaker, clip = next(talk)
        name, event = "", None
        if events and rng.random() < cfg["scene"]["event_share"]:
            name, event = events[rng.integers(len(events))]
        noisy, clean, info = make_scene(clip, pool, cfg, rng, event)
        if events:
            info["event"] = name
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
    ap.add_argument("--events", help="Folder of WAV files with distinct sounds a model should keep (a second channel holds "
                    "their noise-like part, if any), for scene.event_share "
                    "of the scenes.")
    ap.add_argument("--val-count", type=int, default=200, help="train: validation scenes to make as well.")
    ap.add_argument("--val-speakers", type=int, default=4, help="train: speakers kept for validation.")
    ap.add_argument("--seed", type=int, default=0)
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
    events, val_events = event_files(args.events, share, sr) if args.events else ((), ())
    if args.split == "train":
        names = sorted(speakers)
        if not 0 < args.val_speakers < len(names):
            raise SystemExit(f"--val-speakers must leave speakers to train on; there are {len(names)}")
        kept = names[-args.val_speakers:]
        write(out_dir, "val", args.val_count, {s: speakers.pop(s) for s in kept}, val_noise, cfg, args.seed + 1,
              val_events)
    write(out_dir, args.split, args.count, speakers, noise, cfg, args.seed, events)


if __name__ == "__main__":
    main()
