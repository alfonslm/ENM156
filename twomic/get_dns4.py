"""
Fetches a small part of the DNS Challenge 4 sounds for twomic/make_scenes.py:
the start of some of its archives (upstream's src/denoiser/dns4.py fetches all
582 GB), brought to 16 kHz while downloading, so only the result is kept.

  .venv/bin/python -m twomic.get_dns4 data/dns4                 # at most 24 h of speech and 13 h of noise from 6 GB
  .venv/bin/python -m twomic.make_scenes data/scenes train --count 8000 --speech data/dns4/speech --noise data/dns4/noise

Speech is read English, from the archives with the best rated recordings;
files that are mostly silent or clipped are left out. Every 20th noise goes
into longer files of several noises: make_scenes keeps the end of each file
for validation, and only theirs is long enough for a scene.

DNS-4 is CC BY 4.0, and each part keeps the licence of where it came from. Its
speech and noise come from public collections that other sets use too, so a
test set of the same origin may share recordings with it.
"""
import argparse
import bz2
import os
import re
import tarfile
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import soundfile as sf

from denoiser.dns4 import SAMPLE_RATE, URL, blobs, has_sound, is_usable_speech, resample_wav

SPEECH = ["read_speech_019", "read_speech_020", "read_speech_021", "read_speech_022", "read_speech_023", "read_speech_024"]
NOISE = ["freesound_000", "freesound_001", "audioset_000", "audioset_002", "audioset_004", "audioset_006"]
READER = re.compile(r"reader_(\d+)")
SHORTEST = 5  # s; a scene is 4 s
HELD_OUT = 20  # one noise in this many is for the long files
JOINED = 8  # noises in each of those
TRIES = 3


class Start:
    """The first `size` bytes of a URL as a file to read. A connection that ends early is an error, not an end."""

    def __init__(self, url, size):
        request = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}", "x-ms-version": "2020-04-08"})
        self.answer, self.left = urllib.request.urlopen(request, timeout=60), size

    def read(self, n=-1):
        data = self.answer.read(min(n, self.left) if n >= 0 else self.left)
        if not data and n and self.left:
            raise ConnectionError(f"the connection ended {self.left} bytes early")
        self.left -= len(data)
        return data


def wavs(file):
    """(name, bytes) of the WAV files in a .tar.bz2 of which the end may be missing."""
    try:
        with tarfile.open(fileobj=bz2.BZ2File(file), mode="r|") as tar:
            for member in tar:
                if member.isfile() and member.name.lower().endswith(".wav"):
                    yield member.name, tar.extractfile(member).read()
    except (EOFError, tarfile.ReadError):
        pass  # cut off, as asked


def save(file, kind, archive, out):
    """Writes the usable recordings; how many files and hours."""
    count = seconds = 0
    for name, data in wavs(file):
        wav = resample_wav(data, SAMPLE_RATE)
        wav = wav if wav.ndim == 1 else wav[:, 0]
        if len(wav) < SHORTEST * SAMPLE_RATE or not (is_usable_speech if kind == "speech" else has_sound)(wav):
            continue
        speaker = READER.search(name)
        if kind == "speech" and not speaker:
            raise SystemExit(f"{name} doesn't name its reader, as reader_ and a number")
        start = f"{speaker[1]}_" if kind == "speech" else ""
        sf.write(out / f"{start}{archive}_{count:05d}.wav", wav, SAMPLE_RATE, subtype="PCM_16")
        count, seconds = count + 1, seconds + len(wav) / SAMPLE_RATE
    return count, seconds / 3600


def fetch(job, megabytes, out):
    kind, archive = job
    size, blob = next((size, blob) for size, blob in blobs() if f".{archive}" in blob)
    size = min(size, megabytes * 10**6)
    for tries_left in reversed(range(TRIES)):
        try:
            count, hours = save(Start(f"{URL}/{blob}", size), kind, archive, out / kind)
            break
        except OSError as e:  # the connection's errors are of this kind
            if not tries_left:
                raise
            print(f"  {archive}: {e}; again", flush=True)
            time.sleep(10)
    if not count:
        raise SystemExit(f"{archive}: nothing usable in its first {size / 1e6:.0f} MB")
    print(f"  {archive}: {size / 1e6:.0f} MB, {count} files, {hours:.1f} h", flush=True)
    return kind, hours


def join_held_out(folder):
    """Every HELD_OUTth noise moves into long files of JOINED noises."""
    held_out = sorted(folder.glob("*.wav"))[::HELD_OUT]
    for i in range(0, len(held_out), JOINED):
        some = held_out[i:i + JOINED]
        wav = np.concatenate([sf.read(path, dtype="float32")[0] for path in some])
        sf.write(folder / f"joined_{i // JOINED:03d}.wav", wav, SAMPLE_RATE, subtype="PCM_16")
        for path in some:
            path.unlink()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="Folder to make, with speech/ and noise/ in it.")
    ap.add_argument("--megabytes", type=int, default=500, help="To download of each archive, at most.")
    ap.add_argument("--speech", nargs="+", default=SPEECH, help="Archives, as named in src/denoiser/dns4_blobs.txt.")
    ap.add_argument("--noise", nargs="+", default=NOISE)
    ap.add_argument("--parallel", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    if out.exists():
        raise SystemExit(f"{out} already exists; remove it or pick another folder")
    jobs = [("speech", a) for a in args.speech] + [("noise", a) for a in args.noise]
    known = [blob for _, blob in blobs()]
    for _, archive in jobs:
        if sum(f".{archive}" in blob for blob in known) != 1:
            raise SystemExit(f"{archive} doesn't name one archive of src/denoiser/dns4_blobs.txt")
    for kind in ("speech", "noise"):
        (out / kind).mkdir(parents=True)
    hours = defaultdict(float)
    with ProcessPoolExecutor(args.parallel) as pool:
        for kind, h in pool.map(fetch, jobs, repeat(args.megabytes), repeat(out)):
            hours[kind] += h
    join_held_out(out / "noise")
    print(f"{out}: {hours['speech']:.1f} h of speech, {hours['noise']:.1f} h of noise")


if __name__ == "__main__":
    main()
