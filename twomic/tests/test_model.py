"""
Checks what the two-microphone model gets and gives: that microphone 0's part
of the input is exactly the project's own input, that the added phase
difference is the arrival time's, what merged bands hold, that training crops
equal whole clips, that no output depends on later sound, and that checkpoints
come back the same. Runs on random audio.

  .venv/bin/python twomic/tests/test_model.py
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from denoiser import model as mono_model, pipeline  # noqa: E402
from denoiser.data import epoch_crops  # noqa: E402
from twomic.inputs import enhance, features, n_inputs  # noqa: E402
from twomic.model import CheckpointSaver, band_matrix, load_checkpoint, make_model, save_checkpoint  # noqa: E402
from twomic.settings import load_settings  # noqa: E402
from twomic.train import crop_batch, stack_scenes  # noqa: E402

SMALL = ["stft.n_fft=128", "stft.hop=32", "stft.long_factor=10", "tcn.channels=8", "tcn.dilations=[1, 2, 4]", "model.hidden=[16]"]
CASES = [["model.type=mlp", "model.output=magnitude"], ["model.type=mlp", "model.output=mask", "stft.long_factor=0"],
         ["model.type=tcn", "model.output=mask"], ["model.type=tcn", "model.output=complex_mask", "stft.hop=64"]]
MERGED = [CASES[0] + ["twomic.bands=8", "twomic.direction_bands=4"],
          CASES[3] + ["twomic.bands=16", "twomic.direction_bands=8"],
          CASES[2] + ["twomic.bands=8", "twomic.mics=1"]]


def settings(case):
    return load_settings(SMALL + case)


def audio(n=6000, seed=0):
    return torch.randn(2, n, generator=torch.Generator().manual_seed(seed)) * 0.05


def first_microphone_is_the_projects_input():
    ok = True
    for case in CASES:
        cfg = settings(case)
        spec, x = features(audio(), cfg)
        spec0, x0 = pipeline.features(audio()[0], cfg)
        alone = features(audio()[:1], settings(case + ["twomic.mics=1"]))[1]
        ok &= (torch.equal(x[..., :x0.shape[-1]], x0) and torch.equal(spec, spec0) and torch.equal(alone, x0)
               and x.shape[-1] == n_inputs(cfg) == x0.shape[-1] + 3 * 65)
    return ok


def phase_difference_is_the_delay():
    """The second microphone hears the same sound a quarter sample later."""
    cfg, wav = settings(CASES[0]), audio(16000)[0]
    f = torch.fft.rfftfreq(16000, 1 / 16000)
    late = torch.fft.irfft(torch.fft.rfft(wav) * torch.exp(-2j * torch.pi * f * 0.25 / 16000))
    x = features(torch.stack([wav, late]), cfg)[1]
    cos, sin = x[20:-20, -130:-65], x[20:-20, -65:]
    band = 2 * torch.pi * torch.arange(65) / 128
    # where a bin is weak its phase is the leakage's: compare the middle of the frames
    return ((torch.atan2(sin, cos) + 0.25 * band)[:, 4:60].median(0).values.abs().max() < 0.02).item()


def bands_cover_every_bin_once():
    ok = True
    for n_freq, wanted in ((65, 8), (65, 32), (49, 32), (257, 32)):
        m = band_matrix(n_freq, wanted, 16000)
        widths = m.sum(0)
        ok &= (torch.equal(m.sum(1), torch.ones(n_freq)) and widths.min() >= 1 and m.shape[1] <= wanted
               and widths[0] <= widths[-1] and torch.equal(m.argmax(1), m.argmax(1).sort().values))
    return bool(ok) and band_matrix(65, 8, 16000).shape[1] == 8


def merged_bands_hold_the_power_and_the_direction():
    """What reaches the network, against the same worked out from the spectra."""
    ok, wavs = True, audio()
    for case in MERGED:
        cfg = settings(case)
        x = features(wavs, cfg)[1]
        got = make_model(cfg).merge(x)
        n_fft, stft = cfg["stft"]["n_fft"], cfg["stft"]
        first, second = (pipeline.analysis(w, n_fft, stft).T for w in wavs)
        bands = band_matrix(65, cfg["twomic"]["bands"], 16000)
        level = torch.log1p((first.abs() ** 2 @ bands).sqrt())
        parts = [x[..., :130]] if cfg["model"]["output"] == "complex_mask" else []
        parts += [level, torch.log1p((pipeline.long_mag(wavs[0], cfg) ** 2 @ bands).sqrt())]
        if cfg["twomic"]["mics"] == 2:
            cross = (second * first.conj()) @ band_matrix(65, cfg["twomic"]["direction_bands"], 16000).to(first.dtype)
            parts += [cross.real / cross.abs(), cross.imag / cross.abs()]
        want = torch.cat(parts, dim=-1)
        ok &= got.shape == want.shape and (got[20:-20] - want[20:-20]).abs().max() < 1e-3
    return bool(ok)


def crops_equal_whole_clips():
    ok = True
    scenes = [(torch.randint(-3000, 3000, (n, 2)).numpy() / 32768, torch.randint(-3000, 3000, (n,)).numpy() / 32768)
              for n in (6000, 4000, 9000)]
    scenes = [(n.astype("float32"), c.astype("float32")) for n, c in scenes]
    for case in CASES + MERGED:
        cfg = settings(case)
        model = make_model(cfg).eval()
        history = model.context - 1
        waves = stack_scenes(scenes, cfg, torch.device("cpu"))
        clips, firsts = epoch_crops(waves[0].frames, 10)
        x, y = crop_batch(waves, clips, firsts, 10, history, cfg, torch.device("cpu"))
        with torch.no_grad():
            pred = model.forward_valid(x)
            for b, (i, f) in enumerate(zip(clips.tolist(), firsts.tolist())):
                noisy, clean = (torch.from_numpy(w) for w in scenes[i])
                whole = model(features(noisy.T, cfg)[1])[f:f + 10]
                target = pipeline.target_frames(pipeline.analysis(clean, cfg["stft"]["n_fft"], cfg["stft"]), cfg)
                ok &= (pred[b] - whole).abs().max() < 1e-3 and (y[b] - target[f:f + 10]).abs().max() < 1e-4
    return bool(ok)


def later_sound_changes_nothing():
    ok = True
    for case in CASES + MERGED:
        cfg = settings(case)
        model = make_model(cfg).eval()
        a, b = audio(), audio()
        b[:, 4000:] = audio(seed=1)[:, 4000:]
        with torch.no_grad():
            out_a, out_b = enhance(model, a, cfg), enhance(model, b, cfg)
        same = 4000 - cfg["stft"]["n_fft"]  # a sample is final once its last frame, n_fft later, is in
        ok &= out_a.shape == (6000,) and torch.equal(out_a[:same], out_b[:same]) and not torch.equal(out_a, out_b)
    return ok


def checkpoints_come_back():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES + MERGED:
            cfg = settings(case + ["scene.spacing=0.02"])
            model = make_model(cfg).eval()
            save_checkpoint(model, cfg, Path(tmp) / "m.pt")
            loaded, stored = load_checkpoint(Path(tmp) / "m.pt", load_settings(), "cpu")
            with torch.no_grad():
                ok &= torch.equal(enhance(model, audio(), cfg), enhance(loaded.eval(), audio(), stored))
            ok &= stored["scene"]["spacing"] == 0.02
    return ok


def one_microphone_model_is_a_normal_model():
    """Trained with twomic.mics = 1, it runs in the project (evaluate.py, the exporter) as any other."""
    cfg = settings(CASES[2] + ["twomic.mics=1"])
    model = make_model(cfg).eval()
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        path = Path(tmp) / "m.pt"
        save_checkpoint(model, cfg, path)
        normal, stored = mono_model.load_checkpoint(path, load_settings(), "cpu")
        same = torch.equal(pipeline.enhance(normal.eval(), audio()[0], stored), enhance(model, audio()[:1], cfg))
        # and one of the project's own can be compared with
        mono_model.save_checkpoint(normal, stored, path)
        loaded, own = load_checkpoint(path, load_settings(), "cpu")
        return same and own["twomic"]["mics"] == 1 and torch.equal(
            enhance(loaded.eval(), audio(), own), enhance(model, audio()[:1], cfg))


def last_epoch_and_older_files():
    """model.pt is the last epoch's whether or not it was kept as the best, with
    the microphones in it, and files from before some settings existed load."""
    cfg = settings(CASES[3])
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for losses, kept in (((2.0, 1.0), True), ((1.0, 2.0), False)):
            saver = CheckpointSaver(2, Path(tmp), higher_is_better=False, metric="val_loss")
            for epoch, loss in enumerate(losses, 1):
                model = make_model(cfg)
                with contextlib.redirect_stdout(io.StringIO()):
                    saver.epoch_done(model, cfg, epoch, loss)
            with contextlib.redirect_stdout(io.StringIO()):
                saver.finish(model, cfg, Path(tmp) / "model.pt", 2, losses[-1])
            loaded, stored = load_checkpoint(Path(tmp) / "model.pt", load_settings(), "cpu")
            info = mono_model.checkpoint_info(Path(tmp) / "model.pt")
            ok &= (stored["twomic"]["mics"] == 2 and info == {"epoch": 2, "val_loss": losses[-1]}
                   and (Path(tmp) / "best.pt").samefile(Path(tmp) / "model.pt") == kept
                   and all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), model.state_dict().values())))
        old = torch.load(Path(tmp) / "model.pt", weights_only=True)
        del old["info"], old["config"]["data"]
        torch.save(old, Path(tmp) / "old.pt")
        loaded, _ = load_checkpoint(Path(tmp) / "old.pt", load_settings(), "cpu")
        return ok and torch.equal(enhance(loaded.eval(), audio(), cfg), enhance(model.eval(), audio(), cfg))


def refused(case, *words):
    try:
        make_model(settings(case))
    except SystemExit as e:
        return all(w in str(e) for w in words)
    return False


CHECKS = {
    "input: microphone 0's part is the project's own": first_microphone_is_the_projects_input,
    "input: phase difference is the arrival time's": phase_difference_is_the_delay,
    "bands: every bin in one, narrower at low frequencies": bands_cover_every_bin_once,
    "bands: hold the power and the direction": merged_bands_hold_the_power_and_the_direction,
    "training crops equal whole clips": crops_equal_whole_clips,
    "output doesn't depend on later sound": later_sound_changes_nothing,
    "checkpoint: same output, settings kept": checkpoints_come_back,
    "checkpoint: last epoch, best epoch, older files": last_epoch_and_older_files,
    "one-microphone model is a normal one": one_microphone_model_is_a_normal_model,
    "refused: spiking network": lambda: refused(["model.type=snn"], "snn"),
    "refused: learned filterbank": lambda: refused(["model.filterbank=x.pt", "model.output=mask"], "filterbank"),
    "refused: direction without its bands": lambda: refused(
        ["twomic.bands=8", "twomic.direction_bands=0"], "twomic.direction_bands"),
    "refused: bands without the level input": lambda: refused(
        MERGED[1] + ["model.mag_input=false"], "model.mag_input"),
    "refused: 3 microphones": lambda: refused(["twomic.mics=3"], "twomic.mics"),
}


def main():
    torch.manual_seed(0)
    results = {name: bool(check()) for name, check in CHECKS.items()}
    for name, ok in results.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
