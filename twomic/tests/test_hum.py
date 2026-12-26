"""
Checks the hum filter on made-up sound: that it takes a steady hum out and
leaves noise and a moving tone alone, that no output depends on later sound,
that a long silence doesn't upset it, that every microphone gets the same
filter, and that training and use hear the same.

  .venv/bin/python twomic/tests/test_hum.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # several threads crawl on small matrices on a busy machine
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from twomic.hum import filter_scenes, one_scene, remove_hum  # noqa: E402
from twomic.inputs import enhance  # noqa: E402
from twomic.model import load_checkpoint, make_model, save_checkpoint  # noqa: E402
from twomic.settings import load_settings  # noqa: E402

SR = 16000
RNG = np.random.default_rng(0)


def hum(seconds, mics=1):
    t = np.arange(round(seconds * SR)) / SR
    return np.stack([sum(a * np.sin(2 * np.pi * f * (t - m * 2e-5) + f) for f, a in ((50, 0.02), (100, 0.04), (300, 0.02)))
                     for m in range(mics)])


def noise(seconds, level=0.01):
    return RNG.normal(size=(1, round(seconds * SR))) * level


def lowered(before, after):
    return 10 * np.log10((before ** 2).sum() / (after ** 2).sum())


def takes_a_hum_out():
    """As much from a quiet recording as from a loud one."""
    hiss, some = noise(4), []
    for gain in (0.1, 1, 3):
        left = remove_hum(gain * (hum(4) + hiss), SR) - gain * hiss
        some.append(lowered(gain * hum(4)[:, SR:], left[:, SR:]))
    return min(some) > 15 and max(some) - min(some) < 1


def leaves_the_rest():
    t = np.arange(4 * SR) / SR
    siren = 0.05 * np.sin(2 * np.pi * (400 * t + 15 * np.sin(2 * np.pi * 3 * t)))[None]
    return all(lowered(x, remove_hum(x, SR) - x) > 15 for x in (noise(4), siren + noise(4, 1e-3)))


def later_sound_changes_nothing():
    """Not a sample earlier than the change, so the filter adds no delay."""
    a = hum(2) + noise(2)
    ok = True
    for at in (20001, 24004, 28008):
        b = a.copy()
        b[:, at:] = 0.3
        ok &= bool(np.abs(remove_hum(a, SR) - remove_hum(b, SR))[:, :at].max() < 1e-7)
    return ok


def silence_does_not_upset_it():
    sound = np.concatenate([hum(3), np.zeros((1, 40 * SR)), hum(3)], axis=1)
    out = remove_hum(sound, SR)
    return np.isfinite(out).all() and abs(out).max() < 2 * abs(sound).max() and lowered(sound[:, -SR:], out[:, -SR:]) > 10


def the_same_filter_everywhere():
    """Twice the sound at another microphone gives twice the output."""
    x = hum(2) + noise(2)
    a, b = remove_hum(np.concatenate([x, 2 * x]), SR)
    return np.allclose(b, 2 * a, atol=1e-6)


def training_hears_what_use_hears():
    cfg = load_settings(["model.type=tcn", "model.output=complex_mask", "tcn.channels=8", "twomic.mics=[0, 1]",
                         "twomic.hum_filter=true"])
    wavs = (hum(1, 2) + noise(1))
    scene = ((wavs.T * 32768).round().astype("int16"), None)
    plain = {**cfg, "twomic": {**cfg["twomic"], "hum_filter": False}}
    model = make_model(cfg).eval()
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        file = Path(folder) / "hum.npy"
        filtered = [filter_scenes([scene] * 3, SR, file)[2][0] for _ in range(2)]  # made, then read
        heard = torch.from_numpy(scene[0].T / 32768).float()
        want = enhance(model, torch.from_numpy(filtered[1].T / 32768).float(), plain)
        save_checkpoint(model, cfg, Path(folder) / "m.pt")
        loaded, own = load_checkpoint(Path(folder) / "m.pt", load_settings([]), torch.device("cpu"))
        got = enhance(loaded.eval(), heard, own)
    return (own["twomic"]["hum_filter"] and (got - want).abs().max() < 1e-3 and not torch.allclose(got, enhance(model, heard, plain))
            and np.array_equal(filtered[0], filtered[1]) and np.array_equal(filtered[0], one_scene((scene[0], SR))))


CHECKS = {
    "a steady hum is taken out": takes_a_hum_out,
    "noise and a moving tone stay": leaves_the_rest,
    "output doesn't depend on later sound": later_sound_changes_nothing,
    "a long silence doesn't upset it": silence_does_not_upset_it,
    "every microphone gets the same filter": the_same_filter_everywhere,
    "training hears what use hears": training_hears_what_use_hears,
}


def main():
    results = {name: bool(check()) for name, check in CHECKS.items()}
    for name, ok in results.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
