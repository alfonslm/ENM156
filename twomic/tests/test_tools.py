"""
Runs the whole chain on a few made-up recordings: scenes from folders of WAV
files and from VoiceBank's parquet files, training, scoring and denoising a
WAV file. No dataset is needed.

  .venv/bin/python twomic/tests/test_tools.py
"""
import contextlib
import io
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from denoiser.make_mixtures import ParquetWriter  # noqa: E402
from twomic import denoise, evaluate, get_dns4, make_scenes, words  # noqa: E402
from twomic.model import load_checkpoint, make_model  # noqa: E402
from twomic.settings import load_settings  # noqa: E402
from twomic.train import Loss, load_scenes, train, validate, with_target  # noqa: E402

SR = 16000
CPU = torch.device("cpu")


def speech(rng, seconds=1.5):
    """Something with a pitch and pauses."""
    t = np.arange(int(seconds * SR)) / SR
    pitch = rng.uniform(100, 250)
    tone = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 12))
    return (0.1 * tone * (np.sin(2 * np.pi * 3 * t) > -0.3)).astype("float32")


def quietly(f, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args)


def refused(f, *args, says=""):
    try:
        quietly(f, *args)
    except SystemExit as e:
        return says in str(e)
    return False


def rows(folder, split):
    return [r for f in sorted(folder.glob(f"{split}-*.parquet")) for r in pq.read_table(f).to_pylist()]


def wav_folders(tmp, rng):
    (tmp / "speech").mkdir()
    (tmp / "noise").mkdir()
    for speaker in ("p1", "p2", "p3", "p4"):
        for n in range(3):
            sf.write(tmp / "speech" / f"{speaker}_{n}.wav", speech(rng), SR)
    for n in range(2):
        sf.write(tmp / "noise" / f"fan_{n}.wav", 0.05 * rng.normal(size=20 * SR), SR)
    return ["--speech", str(tmp / "speech"), "--noise", str(tmp / "noise")]


def scenes_from_wavs(tmp, rng):
    args = wav_folders(tmp, rng) + ["--set", "scene.seconds=1.0"]
    out = tmp / "scenes"
    quietly(make_scenes.main, [str(out), "train", "--count", "12", "--val-count", "4", "--val-speakers", "1", *args])
    quietly(make_scenes.main, [str(out), "test", "--count", "3", *args])
    train_rows, val_rows, test_rows = (rows(out, s) for s in ("train", "val", "test"))
    noisy, sr = sf.read(io.BytesIO(train_rows[0]["noisy"]["bytes"]))
    clean, _ = sf.read(io.BytesIO(train_rows[0]["clean"]["bytes"]))
    return ((len(train_rows), len(val_rows), len(test_rows)) == (12, 4, 3) and sr == SR
            and noisy.shape == (SR, 4) and clean.shape == (SR,)
            and {r["speaker"] for r in train_rows} == {"p1", "p2", "p3"} and {r["speaker"] for r in val_rows} == {"p4"}
            and -5 <= train_rows[0]["snr"] <= 15
            # never adds to a folder that has the split already
            and refused(make_scenes.main, [str(out), "train", "--count", "1", *args], says="already"))


def scenes_from_voicebank(tmp, rng):
    """No --speech and --noise: VoiceBank's clean speech, and the noise it was mixed with."""
    folder, logs = tmp / "vb", tmp / "logs"
    folder.mkdir()
    logs.mkdir()
    for split, log in (("train", "log_trainset_28spk.txt"), ("test", "log_testset.txt")):
        writer, lines = ParquetWriter(folder, split, SR), []
        for speaker in ("p1", "p2", "p3"):
            for n in range(4):
                clean, clip = speech(rng), f"{speaker}_{n:03d}"
                writer.add(clip, clean, clean + 0.02 * rng.normal(size=len(clean)))
                lines.append(f"{clip} {'cafe' if n % 2 else 'bus'} 5")
        writer.close()
        (logs / log).write_text("\n".join(lines) + "\n")
    out = tmp / "vb_scenes"
    sets = ["--set", f"data.voicebank_dir={folder}", "--set", f"mix.voicebank_logs={logs}", "--set", "scene.seconds=1.0"]
    quietly(make_scenes.main, [str(out), "train", "--count", "5", "--val-count", "2", "--val-speakers", "1", *sets])
    quietly(make_scenes.main, [str(out), "test", "--count", "2", *sets])
    made = rows(out, "train")
    return (len(made), len(rows(out, "val")), len(rows(out, "test"))) == (5, 2, 2) and all(
        set(r["noise"].split(",")) <= {"bus", "cafe"} for r in made)


def training(tmp, rng):
    """It learns, and leaves a model that loads with its settings."""
    cfg = load_settings([f"twomic.scenes_dir={tmp / 'scenes'}", f"twomic.output_dir={tmp / 'run'}",
                         "model.output=mask", "model.hidden=[32]", "train.epochs=15", "pesq.batch_size=2",
                         "pesq.crop_seconds=0.9", "twomic.frame_scale=0.03", "train.lr=0.01", "train.warmup_steps=0", "data.device=cpu"])
    out, err = sys.stdout, sys.stderr
    try:
        quietly(train, cfg)
    finally:
        sys.stdout, sys.stderr = out, err  # train() copies them to its log
    val, criterion = with_target(load_scenes(cfg, "val", 0, only_used=True), cfg), Loss(cfg, CPU)
    model, stored = load_checkpoint(tmp / "run" / "model.pt", load_settings(), CPU)
    torch.manual_seed(0)
    before, after = (validate(m, val, criterion, CPU) for m in (make_model(cfg), model))
    return after < 0.9 * before and stored["twomic"]["mics"] == [0, 2] and "val_loss" in (tmp / "run" / "log.txt").read_text()


def scoring(tmp, rng):
    """A perfect result has no error; the trained model's error is below the noisy recording's."""
    perfect = evaluate.score(torch.from_numpy(speech(rng)), torch.from_numpy(speech(rng)), load_settings())
    clean = torch.from_numpy(speech(rng))
    same = evaluate.score(clean, clean, load_settings())
    noise = torch.randn(len(clean))
    noise *= clean.norm() / noise.norm() * 10 ** (3 / 20)  # 3 dB louder than the talker
    loud = evaluate.score(clean, clean + noise, load_settings())
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        results = evaluate.main(["--model", str(tmp / "run" / "model.pt"), "--split", "test",
                                 "--set", f"twomic.scenes_dir={tmp / 'scenes'}", "--set", "data.device=cpu"])
    (noisy, model) = results.values()
    return same["error"] == 0 < perfect["error"] and same["si_sdr"] > 60 and (
        abs(loud["snr"] + 3) < 0.01) and model["error"] < noisy["error"] and (
        {"estoi", "estoi_p", "snr_p", "pesq"} <= set(model) and "noisy" in out.getvalue())


def counting_words(tmp, rng):
    """Compared word by word; and the whole script, with a recognizer that calls out how loud it is."""
    def loudness(name, device):
        return lambda wav: "One, two three!" if abs(wav).max() > 0 else ""

    truth = words.words_of("The cat, sat on THE mat.")
    counts = words.compare(truth, words.words_of("the bat sat the mat today"))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        shares = words.main(["--model", str(tmp / "run" / "model.pt"), "--json", str(tmp / "words.json"),
                             "--set", f"twomic.scenes_dir={tmp / 'scenes'}", "--set", "data.device=cpu"], loudness)
    return (counts == {"right": 4, "wrong": 1, "invented": 1, "missing": 1}
            and words.compare([], ["a"]) == {"right": 0, "wrong": 0, "invented": 1, "missing": 0}
            and words.compare(["a", "b"], []) == {"right": 0, "wrong": 0, "invented": 0, "missing": 2}
            and [s["right"] for s in shares.values()] == [1, 1] and "9 words" in out.getvalue()
            and (tmp / "words.json").exists())


def denoising_a_file(tmp, rng):
    model = ["--model", str(tmp / "run" / "model.pt"), "--set", "data.device=cpu"]
    two = 0.05 * rng.normal(size=(48000 + 7, 2))
    sf.write(tmp / "two.wav", two, 48000)
    sf.write(tmp / "one.wav", two[:, 0], 48000)
    quietly(denoise.main, [str(tmp / "two.wav"), str(tmp / "out.wav"), *model])
    out, sr = sf.read(tmp / "out.wav")
    return (sr == SR and out.shape == (16003,) and 0 < abs(out).max()
            and refused(denoise.main, [str(tmp / "one.wav"), str(tmp / "x.wav"), *model], says="microphone"))


def dns4_part(tmp, rng):
    """The start of an archive, cut off in the middle: whole recordings come out, and make scenes."""
    folders = {}
    for kind, name in (("speech", "clean/book_1_chp_2_reader_{:05d}_0.wav"), ("noise", "noise/{}.wav")):
        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode="w:bz2") as tar:
            for n in range(60):
                sound = 0.05 * rng.normal(size=6 * SR) if kind == "noise" else speech(rng, 6) + 1e-3 * rng.normal(size=6 * SR)
                wav = io.BytesIO()
                sf.write(wav, np.repeat(sound, 3), 3 * SR, format="WAV", subtype="PCM_16")
                member = tarfile.TarInfo(name.format(n % 6))
                member.size = len(wav.getvalue())
                tar.addfile(member, io.BytesIO(wav.getvalue()))
        folders[kind] = tmp / "dns4" / kind
        folders[kind].mkdir(parents=True)
        part = packed.getvalue()[:len(packed.getvalue()) * 3 // 4]
        count, _ = get_dns4.save(io.BytesIO(part), kind, "part", folders[kind])
        if not 40 <= count <= 45:
            return False
    get_dns4.join_held_out(folders["noise"])
    quietly(make_scenes.main, [str(tmp / "dns4" / "scenes"), "train", "--count", "4", "--val-count", "2", "--val-speakers", "1",
                               "--speech", str(folders["speech"]), "--noise", str(folders["noise"]), "--set", "scene.seconds=1.5"])
    names = {path.name.split("_")[0] for path in folders["speech"].iterdir()}
    return (names == {f"{n:05d}" for n in range(6)} and len(rows(tmp / "dns4" / "scenes", "val")) == 2
            and [p.name for p in folders["noise"].glob("joined*")] == ["joined_000.wav"])


def mono_data_refused(tmp, rng):
    cfg = load_settings([f"twomic.scenes_dir={tmp / 'vb'}"])
    return refused(load_scenes, cfg, "train", 0, says="one-microphone") and refused(
        load_scenes, load_settings([f"twomic.scenes_dir={tmp / 'speech'}"]), "train", 0, says="make_scenes")


CHECKS = {  # in this order: later ones use what earlier ones made
    "scenes from WAV folders: splits, format": scenes_from_wavs,
    "scenes from VoiceBank's files": scenes_from_voicebank,
    "training learns and saves a model": training,
    "scoring": scoring,
    "counting right and wrong words": counting_words,
    "denoising a WAV file": denoising_a_file,
    "scenes from a part of DNS-4": dns4_part,
    "refused: one-microphone data, empty folder": mono_data_refused,
}


def main():
    torch.set_num_threads(1)  # the batches are tiny: more threads mostly wait for each other
    rng, failed = np.random.default_rng(0), False
    with tempfile.TemporaryDirectory() as tmp:
        for name, check in CHECKS.items():
            ok = bool(check(Path(tmp), rng))
            failed |= not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
