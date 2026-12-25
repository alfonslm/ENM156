"""
Checks what the two-microphone model gets and gives: that microphone 0's part
of the input is exactly the project's own input, that the added phase
difference is the arrival time's, that training crops equal whole clips, that
no output depends on later sound, and that checkpoints come back the same.
Runs on random audio.

  .venv/bin/python twomic/tests/test_model.py
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from denoiser import model as mono_model, pipeline  # noqa: E402
from denoiser.data import epoch_crops  # noqa: E402
from twomic.inputs import enhance, features, n_inputs  # noqa: E402
from twomic.model import load_checkpoint, make_model, save_checkpoint  # noqa: E402
from twomic.settings import load_settings  # noqa: E402
from twomic.train import crop_batch, stack_scenes  # noqa: E402

SMALL = ["tcn.channels=8", "tcn.dilations=[1, 2, 4]", "model.hidden=[16]"]
CASES = [["model.type=mlp", "model.output=magnitude"], ["model.type=mlp", "model.output=mask", "stft.long_factor=0"],
         ["model.type=tcn", "model.output=mask"], ["model.type=tcn", "model.output=complex_mask", "stft.hop=64"]]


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


def crops_equal_whole_clips():
    ok = True
    scenes = [(torch.randint(-3000, 3000, (n, 2)).numpy() / 32768, torch.randint(-3000, 3000, (n,)).numpy() / 32768)
              for n in (6000, 4000, 9000)]
    scenes = [(n.astype("float32"), c.astype("float32")) for n, c in scenes]
    for case in CASES:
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
    for case in CASES:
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
        for case in CASES:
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


def refused(case, *words):
    try:
        make_model(settings(case))
    except SystemExit as e:
        return all(w in str(e) for w in words)
    return False


CHECKS = {
    "input: microphone 0's part is the project's own": first_microphone_is_the_projects_input,
    "input: phase difference is the arrival time's": phase_difference_is_the_delay,
    "training crops equal whole clips": crops_equal_whole_clips,
    "output doesn't depend on later sound": later_sound_changes_nothing,
    "checkpoint: same output, settings kept": checkpoints_come_back,
    "one-microphone model is a normal one": one_microphone_model_is_a_normal_model,
    "refused: spiking network": lambda: refused(["model.type=snn"], "snn"),
    "refused: learned filterbank": lambda: refused(["model.filterbank=x.pt", "model.output=mask"], "filterbank"),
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
