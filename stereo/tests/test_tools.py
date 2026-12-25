"""
Runs the whole chain on a few made-up recordings: scenes from folders of WAV
files, training, scoring and denoising a WAV file. No dataset is needed.

  .venv/bin/python stereo/tests/test_tools.py
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from stereo import denoise, evaluate, make_scenes  # noqa: E402
from stereo.model import load_checkpoint, make_model  # noqa: E402
from stereo.settings import load_settings  # noqa: E402
from stereo.train import Loss, load_scenes, train, validate, with_target  # noqa: E402
from twomic import inputs as one_ear, model as one_ear_model  # noqa: E402
from twomic.settings import load_settings as one_ear_settings  # noqa: E402

SR, CPU = 16000, torch.device("cpu")


def quietly(f, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args)


def refused(f, *args, says):
    try:
        quietly(f, *args)
    except SystemExit as e:
        return says in str(e)
    return False


def speech(rng, seconds=1.5):
    t = np.arange(int(seconds * SR)) / SR
    pitch = rng.uniform(100, 250)
    return (0.1 * sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 12))
            * (np.sin(2 * np.pi * 3 * t + rng.uniform(0, 6)) > -0.5)).astype("float32")


def scenes(tmp, rng):
    """Splits and format, and the same scenes whatever the number of processes."""
    for folder in ("speech", "noise"):
        (tmp / folder).mkdir()
    for who in ("a", "b", "c"):
        for n in range(3):
            sf.write(tmp / "speech" / f"{who}_{n}.wav", speech(rng), SR)
    for kind in ("fan", "street"):
        sf.write(tmp / "noise" / f"{kind}.wav", 0.05 * rng.normal(size=20 * SR), SR)
    what = ["--speech", str(tmp / "speech"), "--noise", str(tmp / "noise"), "--set", "scene.seconds=1.0"]
    train_set = ["train", "--count", "8", "--val-count", "3", "--val-speakers", "1", *what]
    quietly(make_scenes.main, [str(tmp / "scenes"), *train_set, "--workers", "2"])
    quietly(make_scenes.main, [str(tmp / "again"), *train_set, "--workers", "1"])
    quietly(make_scenes.main, [str(tmp / "scenes"), "test", "--count", "3", *what, "--workers", "1"])
    rows = {split: [r for f in (tmp / "scenes").glob(f"{split}-*.parquet") for r in pq.read_table(f).to_pylist()]
            for split in ("train", "val", "test")}
    again = [r for f in (tmp / "again").glob("train-*.parquet") for r in pq.read_table(f).to_pylist()]
    noisy, clean = (sf.read(io.BytesIO(rows["train"][0][k]["bytes"]))[0] for k in ("noisy", "clean"))
    return ([len(r) for r in rows.values()] == [8, 3, 3] and noisy.shape == (SR, 6) and clean.shape == (SR, 2)
            and again == rows["train"] and {r["speaker"] for r in rows["val"]} == {"c"}
            and "c" not in {r["speaker"] for r in rows["train"]})


def training(tmp, rng):
    """Both kinds learn, and leave a model that loads with its settings."""
    ok = True
    for name, connected, mics in (("both", "true", [0, 1]), ("alone", "false", [0, 1, 2])):
        cfg = load_settings([f"stereo.scenes_dir={tmp / 'scenes'}", f"stereo.output_dir={tmp / name}", "model.type=mlp",
                             f"stereo.connected={connected}", f"stereo.mics={mics}", "stft.n_fft=128", "stft.hop=64", "stft.long_factor=0",
                             "model.output=complex_mask", "model.hidden=[32]", "train.epochs=12", "pesq.batch_size=2",
                             "pesq.crop_seconds=0.9", "train.lr=0.005", "train.warmup_steps=0", "data.device=cpu"])
        out, err = sys.stdout, sys.stderr
        try:
            quietly(train, cfg)
        finally:
            sys.stdout, sys.stderr = out, err  # train() copies them to its log
        val, criterion = with_target(load_scenes(cfg, "val", 0), cfg), Loss(cfg, CPU)
        model, stored = load_checkpoint(tmp / name / "model.pt", load_settings(), CPU)
        torch.manual_seed(0)
        before, after = (validate(m, val, criterion, CPU)["loss"] for m in (make_model(cfg), model))
        ok &= after < 0.9 * before and (stored["stereo"]["connected"], stored["stereo"]["mics"]) == (connected == "true", mics)
        ok &= "val_loss" in (tmp / name / "log.txt").read_text()
    return ok


def scoring(tmp, rng):
    """No error between the ears for a perfect result; the right one if an ear is late and quieter; and the table."""
    clean = torch.from_numpy(np.stack([speech(rng)] * 2) + 0.01 * rng.normal(size=(1, 24000)).astype("float32"))
    same = evaluate.ear_errors(clean, clean, SR)
    late = torch.stack([clean[0], torch.roll(clean[1], 2) / 2])
    off = evaluate.ear_errors(clean, late, SR)
    table = io.StringIO()
    with contextlib.redirect_stdout(table):
        means = evaluate.main(["--model", str(tmp / "both" / "model.pt"), "--model", str(tmp / "alone" / "model.pt"),
                               "--json", str(tmp / "s.json"), "--set", f"stereo.scenes_dir={tmp / 'scenes'}",
                               "--set", "data.device=cpu"])
    return (same["ears_db"] < 1e-3 and same["ears_us"] < 1 and abs(off["ears_db"] - 6.02) < 0.3
            and abs(off["ears_us"] - 125) < 10 and len(means) == 3 and "ears us" in table.getvalue()
            and all(np.isfinite(v) for row in means.values() for v in row.values()))


def one_ear_models(tmp, rng):
    """A model of twomic/ hears one ear's right microphones at a time, found by their places."""
    cfg = one_ear_settings(["model.type=mlp", "model.hidden=[16]", "stft.n_fft=128", "stft.hop=64"])  # mics [0, 2]
    model = one_ear_model.make_model(cfg).eval()
    one_ear_model.save_checkpoint(model, cfg, tmp / "one_ear.pt")
    every = torch.from_numpy(0.05 * rng.normal(size=(6, 8000)).astype("float32"))
    with torch.no_grad():
        out = evaluate.runner(tmp / "one_ear.pt", load_settings(), CPU)[1](every)
        want = [one_ear.enhance(model, every[ear], cfg) for ear in ([0, 1], [3, 4])]
    return torch.allclose(out, torch.stack(want)) and refused(
        evaluate.runner, tmp / "one_ear.pt", load_settings(["scene.places=[0, 0.02]"]), CPU, says="needs microphones at")


def denoising_a_file(tmp, rng):
    model = ["--model", str(tmp / "both" / "model.pt"), "--set", "data.device=cpu"]
    four = 0.05 * rng.normal(size=(48000, 4))
    sf.write(tmp / "four.wav", four, 48000)
    sf.write(tmp / "two.wav", four[:, :2], 48000)
    quietly(denoise.main, [str(tmp / "four.wav"), str(tmp / "out.wav"), *model])
    out, sr = sf.read(tmp / "out.wav")
    return sr == SR and out.shape == (SR, 2) and abs(out).max() > 0 and refused(
        denoise.main, [str(tmp / "two.wav"), str(tmp / "x.wav"), *model], says="needs 4")


CHECKS = {  # in this order: later ones use what earlier ones made
    "scenes from WAV folders": scenes,
    "training learns and saves a model": training,
    "scoring": scoring,
    "scoring a one-ear model": one_ear_models,
    "denoising a WAV file": denoising_a_file,
}


def main():
    torch.set_num_threads(1)
    rng, failed = np.random.default_rng(0), False
    with tempfile.TemporaryDirectory() as tmp:
        for name, check in CHECKS.items():
            ok = bool(check(Path(tmp), rng))
            failed |= not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
