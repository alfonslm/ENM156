"""
Fetches and sorts the sounds for training from easy to hard. Each stage gets a
folder of speech and one of noise for twomic/make_scenes.py:

  1_white    made-up voices (text to speech), white noise
  2_coloured the same voices; white, pink and brown noise
  3_steady   recorded voices and as many made-up ones; the same noise and
             recordings that are mostly noise, traffic among them
  4_all      the same voices, all noise, and events: distinct sounds that are
             not noise and must stay audible. Two channels: the part to keep, and
             the noise-like part (split.py), which a model should remove
  7_hums     the same as 4_all, and more made-up hums
  test       other voices, noise and events than any stage has, and speech_fresh:
             made-up voices no stage has, reading random lorem ipsum. No model
             can know that by heart

What counts as noise is measured (noisiness.py), not taken from a label:
recordings that score up to EVENT_TO, and the kinds in KEPT, are events, and
everything that can't clearly be told apart from noise is noise, traffic included: the hearing aid's
wet/dry mixer is there to bring it back. Other people talking is noise at any score.

Sources, all from GitHub: made-up voices of Piper's LibriTTS-R model (300 of
904, CC BY 4.0) and of Kokoro (54, Apache 2.0) reading old novels, MS-SNSD (speech and noise), ESC-50 (CC BY-NC 3.0, so models trained on
stage 3 on are for non-commercial use). ESC-50's fifth part is for the test.

  .venv/bin/pip install "piper-tts>=1.9" kokoro-onnx
  .venv/bin/python -m curriculum.get_sounds data/curriculum      # needs git, 9 GB while it runs
"""
import argparse
import csv
import json
import os
import random
import shutil
import re
import subprocess
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .noisiness import noisiness
from .split import VERSION, split

SR = 16000
EVENT_TO, STEADY_FROM = 0.3, 0.9
TTS_VOICES, TTS_SENTENCES = 300, 8
KOKORO_SENTENCES = 5  # by each of its voices; it is much slower
MIXED_VOICES = 56  # made-up voices next to the 56 recorded ones from stage 2 on
VOICE = "vits-piper-en_US-libritts_r-medium"
BOOKS = ("carroll-alice", "chesterton-brown", "austen-persuasion", "bryant-stories")
FRESH_VOICES = 12
LOREM = """lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et dolore
magna aliqua enim ad minim veniam quis nostrud exercitation ullamco laboris nisi aliquip ex ea commodo consequat duis
aute irure in reprehenderit voluptate velit esse cillum eu fugiat nulla pariatur excepteur sint occaecat cupidatat non
proident sunt culpa qui officia deserunt mollit anim id est laborum""".split()
TRAFFIC = {"engine", "train", "airplane", "helicopter", "car_horn", "Traffic", "Car", "Bus", "Metro", "Station"}
PEOPLE = {"Babble", "Neighbor", "NeighborSpeaking", "AirportAnnouncement", "AirportAnnouncements"}
# No noise, however steady: what the split leaves of them is kept, unless it is less than KEPT_FROM dB of the recording
KEPT = {"crying_baby", "siren", "clock_alarm", "car_horn", "church_bells"}
KEPT_FROM = -15.0
UNCLEAR_TO = 0.8  # noise up to this score is left out of the training if its kind has events as well: a bark can't be
                  # both something to keep and something to remove
EVENT_SECONDS = 2.5
HUMS = 48  # made-up hums and buzzes
MORE_HUMS = 200  # beside them in 7_hums
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
DOWNLOADS = {
    "kokoro-v1.0.onnx": KOKORO + "kokoro-v1.0.onnx",
    "voices-v1.0.bin": KOKORO + "voices-v1.0.bin",
    f"{VOICE}.tar.bz2": f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{VOICE}.tar.bz2",
    "gutenberg.zip": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip",
    "esc50.zip": "https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master"}


def fetch(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in DOWNLOADS.items():
        done = raw / (f"{name}.unpacked" if name.endswith((".zip", ".bz2")) else name)
        if not done.exists():
            print(f"fetching {name}", flush=True)
            urlretrieve(url, raw / f"{name}.part")
            (raw / f"{name}.part").rename(raw / name)
            if done.exists():
                continue
            if name.endswith(".zip"):
                zipfile.ZipFile(raw / name).extractall(raw)
            else:
                tarfile.open(raw / name).extractall(raw, filter="data")
            (raw / name).unlink()
            done.touch()
    if not (raw / "MS-SNSD" / "noise_test").exists():
        print("fetching MS-SNSD", flush=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/microsoft/MS-SNSD", raw / "MS-SNSD"], check=True)
        subprocess.run(["git", "-C", raw / "MS-SNSD", "sparse-checkout", "set",
                        "clean_train", "clean_test", "noise_train", "noise_test"], check=True)


def read(path):
    wav, sr = sf.read(path, dtype="float32")
    wav = wav if wav.ndim == 1 else wav[:, 0]
    return wav if sr == SR else resample_poly(wav, SR, sr).astype("float32")


def write(folder, name, wav):
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / f"{name}.wav", np.clip(wav, -1, 1), SR)


def link(folder, path):
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / path.name).exists():
        (folder / path.name).symlink_to(path.resolve())


def coloured(samples, slope, rng):
    """Noise whose power falls by `slope` times 3 dB per octave above 50 Hz: 0 is white, 1 pink, 2 brown."""
    f = np.maximum(np.fft.rfftfreq(samples, 1 / SR), 50)
    wav = np.fft.irfft(np.fft.rfft(rng.normal(size=samples)) * f ** (-slope / 2), samples)
    return 0.1 * wav / wav.std()


def hum(samples, rng):
    """A steady hum or buzz as from the mains, a motor or a bad cable: a tone at 50 to 400 Hz with overtones, whose pitch
    and level drift a little."""
    pitch = rng.choice([50, 60, 100, 120]) if rng.random() < 0.5 else 50 * 8 ** rng.random()
    t = np.arange(samples) / SR
    drift = sum(rng.uniform(0, 0.002) * np.sin(2 * np.pi * (rng.uniform(0.02, 0.3) * t + rng.random())) for _ in range(3))
    phase = 2 * np.pi * np.cumsum(pitch * (1 + drift)) / SR
    dull, odd_only = rng.uniform(0.3, 2.0), rng.random() < 0.3  # from a buzz with many overtones to a soft hum
    count = int(min(40, 7500 // pitch))
    strong = rng.integers(1, min(count, 8) + 1)  # one overtone that stands out, as 199 Hz does in a washing machine
    wav = sum((k ** -dull * rng.uniform(0.3, 1) + (k == strong)) * np.sin(k * phase + 2 * np.pi * rng.random())
              for k in range(1, count + 1) if k % 2 or not odd_only or k == strong)
    wav = wav * (1 + 0.1 * np.sin(2 * np.pi * (rng.uniform(0.05, 0.5) * t + rng.random())))
    return 0.1 * wav / wav.std()


def sentences(raw):
    """Sentences of 8 to 18 words."""
    out = []
    for book in BOOKS:
        text = re.sub(r"\s+", " ", (raw / "gutenberg" / f"{book}.txt").read_text(encoding="latin-1"))
        out += [s.strip(" \"'") for s in re.split(r"(?<=[.!?])\s", text)
                if 8 <= len(s.split()) <= 18 and re.fullmatch(r"[A-Za-z ,.;:!?'\"-]+", s)]
    return out


@cache  # loading a voice model takes as long as several sentences
def piper(raw):
    import onnxruntime
    from piper_tts import PiperVoice
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1  # one process per core is faster than many threads
    voice = PiperVoice.load(raw / VOICE / "en_US-libritts_r-medium.onnx")
    voice.session = onnxruntime.InferenceSession(str(raw / VOICE / "en_US-libritts_r-medium.onnx"), options,
                                                 providers=["CPUExecutionProvider"])
    return voice


def speak(job):
    """One made-up voice's utterances. Its files sort before the recorded voices'."""
    raw, folder, voice, texts = job
    if (folder / f"a{voice:03d}_{len(texts) - 1}.wav").exists():
        return
    from piper_tts import SynthesisConfig
    model = piper(raw)
    for n, text in enumerate(texts):
        parts = [(c.audio_float_array, c.sample_rate) for c in model.synthesize(text, SynthesisConfig(speaker_id=voice))]
        write(folder, f"a{voice:03d}_{n}", resample_poly(np.concatenate([p for p, _ in parts]), SR, parts[0][1]) * 0.9)


@cache
def kokoro(raw):
    import onnxruntime
    from kokoro_onnx import Kokoro
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(raw / "kokoro-v1.0.onnx"), options, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(session, str(raw / "voices-v1.0.bin"))


def speak_kokoro(job):
    """The same with Kokoro, for one of its voices. All read English, some with an accent."""
    raw, folder, voices, texts = job
    for number, name in voices:
        for n in range(KOKORO_SENTENCES):
            if not (folder / f"b{number:03d}_{n}.wav").exists():
                wav, sr = kokoro(raw).create(texts[number * KOKORO_SENTENCES + n], voice=name, lang="en-us")
                write(folder, f"b{number:03d}_{n}", resample_poly(wav, SR, sr) * 0.9)


def event(wav, parts=None):
    """The part of a recording around its loudest moment, down to 40 dB below it, not faded. The same piece of
    `parts` (samples, n), if given."""
    n = SR // 100
    level = 10 * np.log10((wav[:len(wav) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-12)
    peak = int(level.argmax())
    loud = np.flatnonzero(level > level[peak] - 40)
    half = round(EVENT_SECONDS / 2 * SR / n)
    first = max(loud[0], peak - half // 2)
    last = min(loud[-1] + 1, first + 2 * half)
    return (wav if parts is None else parts)[first * n:last * n].copy()


def without_silence(wav):
    """A recording without the digital silence it is filled up with at its ends."""
    sound = np.flatnonzero(abs(wav) > 1e-4)
    return wav[sound[0]:sound[-1] + 1] if len(sound) else wav


def distinct(wav):
    """A distinct sound cut out of its recording: (samples, 2), what to keep and its noise-like part."""
    wav = without_silence(wav)
    return event(wav, np.stack(split(wav, SR), 1))  # split first, so that where it is cut doesn't look like a knock


def left_by_split(wav):
    """dB of a recording that split() keeps."""
    return 10 * np.log10((np.square(split(wav, SR)[0]).sum() + 1e-12) / (np.square(wav).sum() + 1e-12))


def judged(job):
    """(kind, name, is test, score, path, is an event) of a noise recording."""
    kind, name, test, path = job
    wav = read(path)
    score = noisiness(wav, SR)
    is_event = kind not in PEOPLE and (score <= EVENT_TO or (kind in KEPT and left_by_split(wav) > KEPT_FROM))
    return kind, name, test, score, path, is_event


def noise_recordings(raw):
    esc = raw / "ESC-50-master"
    for row in csv.DictReader(open(esc / "meta" / "esc50.csv")):
        yield row["category"], f"{row['category']}_{Path(row['filename']).stem}", row["fold"] == "5", esc / "audio" / row["filename"]
    for part in ("train", "test"):
        for path in sorted((raw / "MS-SNSD" / f"noise_{part}").glob("*.wav")):
            yield path.stem.split("_")[0], path.stem, part == "test", path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--raw", help="Where the downloads go; default OUT_DIR/raw.")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--fresh-seed", type=int, default=0, help="Another number: other lorem ipsum, voices and noise in "
                    "the test, after removing test/speech_fresh.")
    args = ap.parse_args()
    out = Path(args.out_dir)
    raw = Path(args.raw) if args.raw else out / "raw"
    fetch(raw)
    easy, tinted, steady, everything, test = (out / d for d in ("1_white", "2_coloured", "3_steady", "4_all", "test"))

    rng = random.Random(0)
    texts = rng.sample(sentences(raw), TTS_VOICES * TTS_SENTENCES)
    voices = rng.sample(range(904), TTS_VOICES)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(speak, [(raw, easy / "speech", v, texts[i::TTS_VOICES]) for i, v in enumerate(voices)]))
        names = list(enumerate(sorted(np.load(raw / "voices-v1.0.bin").files)))
        more = rng.sample(sentences(raw), len(names) * KOKORO_SENTENCES)
        list(pool.map(speak_kokoro, [(raw, easy / "speech", [voice], more) for voice in names]))
        fresh = random.Random(f"fresh {args.fresh_seed}")
        readers = fresh.sample(sorted(set(range(904)) - set(voices)), FRESH_VOICES)
        list(pool.map(speak, [(raw, test / "speech_fresh", v, [" ".join(fresh.choices(LOREM, k=14)).capitalize() + "."
                                                              for _ in range(TTS_SENTENCES)]) for v in readers]))
        scored = list(pool.map(judged, noise_recordings(raw), chunksize=20))
    for path in (easy / "speech").glob("*.wav"):
        link(tinted / "speech", path)
    for v in voices[:MIXED_VOICES]:
        for path in (easy / "speech").glob(f"a{v:03d}_*.wav"):
            link(steady / "speech", path)
            link(everything / "speech", path)
    for path in (raw / "MS-SNSD" / "clean_train").glob("*.wav"):
        link(steady / "speech", path)
        link(everything / "speech", path)
    for path in (raw / "MS-SNSD" / "clean_test").glob("*.wav"):
        link(test / "speech", path)

    for folder in (everything / "noise", everything / "events", test / "noise_all", test / "noise_traffic", test / "events"):
        shutil.rmtree(folder, ignore_errors=True)  # an older version may have sorted them differently
    hiss = np.random.default_rng(0)
    for slope, name in enumerate(("white", "pink", "brown")):
        for n in range(4):
            for folder in (easy, tinted, steady, everything)[slope > 0:]:
                write(folder / "noise", f"{name}_{n}", coloured(60 * SR, slope, hiss))
        write(test / "noise_coloured", name, coloured(60 * SR, slope, np.random.default_rng([1, args.fresh_seed, slope])))
    buzz = np.random.default_rng(2)
    for n in range(HUMS):
        wav = hum(60 * SR, buzz)
        for folder in (tinted, steady, everything)[n >= HUMS // 4:]:  # stage 2 has few noises, so it gets fewer
            write(folder / "noise", f"hum_{n:02d}", wav)
    for n in range(8):
        write(test / "noise_hum", f"hum_{n}", hum(60 * SR, np.random.default_rng([3, args.fresh_seed, n])))
    counts = {"noise": 0, "event": 0, "left out": 0}
    with_events = {kind for kind, _, _, _, _, is_event in scored if is_event}
    for kind, name, is_test, score, path, is_event in scored:
        if not is_event:
            if not is_test and kind in with_events and score < UNCLEAR_TO:
                counts["left out"] += 1
                continue
            counts["noise"] += 1
            wav = read(path)
            if is_test and kind in TRAFFIC:
                write(test / "noise_traffic", name, wav)
            if not is_test and score >= STEADY_FROM:
                write(steady / "noise", name, wav)
            write((test if is_test else everything) / ("noise_all" if is_test else "noise"), name, wav)
        else:
            counts["event"] += 1
            write((test if is_test else everything) / "events", name, distinct(read(path)))
    more_hums = out / "7_hums"
    shutil.rmtree(more_hums, ignore_errors=True)
    for part in ("speech", "noise", "events"):
        for path in (everything / part).glob("*.wav"):
            link(more_hums / part, path)
    buzz = np.random.default_rng(4)
    for n in range(MORE_HUMS):
        write(more_hums / "noise", f"more_hum_{n:03d}", hum(60 * SR, buzz))
    (out / "split.txt").write_text(VERSION)
    (out / "noisiness.json").write_text(json.dumps({name: round(score, 3) for _, name, _, score, _, _ in scored}, indent=1))
    print(counts)
    for folder in sorted(p for p in out.glob("*/*") if p.is_dir() and p.parent != raw):
        print(f"  {folder.relative_to(out)}: {len(list(folder.glob('*.wav')))} files")


if __name__ == "__main__":
    main()
