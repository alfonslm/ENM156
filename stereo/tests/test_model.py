"""
Checks the stereo model on random audio: what the network sees, that an
unconnected ear hears nothing of the other, that no output depends on later
sound, that the target and the loss keep the differences between the ears, and that
checkpoints come back the same.

  .venv/bin/python stereo/tests/test_model.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from denoiser.features import analysis  # noqa: E402
from stereo.model import enhance, features, heard, load_checkpoint, make_model, n_inputs, save_checkpoint  # noqa: E402
from stereo.settings import load_settings  # noqa: E402
from stereo.space import space_errors  # noqa: E402
from stereo.target import processed  # noqa: E402
from stereo.train import Loss, batch_of  # noqa: E402
from twomic.inputs import features as two_mic_features  # noqa: E402
from twomic.settings import load_settings as two_mic_settings  # noqa: E402

SMALL = ["stft.n_fft=128", "stft.hop=64", "stft.long_factor=0", "tcn.channels=8", "tcn.dilations=[1, 2, 4]",
         "model.hidden=[16]", "model.output=complex_mask", "model.mask_bound=1.5"]
CASES = [[f"model.type={kind}", f"stereo.connected={joined}"] for kind in ("tcn", "mlp") for joined in ("true", "false")]
THREE = [[*case, "stereo.mics=[0, 1, 2]"] for case in CASES[:2]]
MIXED = [[*case, "stereo.mix=true"] for case in CASES] + [[*THREE[0], "stereo.mix=true"]]


def settings(case=()):
    return load_settings([*SMALL, *case])


def audio(n=6000, seed=0, channels=4):
    return torch.randn(channels, n, generator=torch.Generator().manual_seed(seed)) * 0.05


def what_the_network_sees():
    """Each ear's part is exactly what the two-microphone model sees; connected, both and their phase difference."""
    alone, both, wavs = settings(CASES[1]), settings(CASES[0]), audio()
    two = two_mic_settings([*SMALL, "twomic.mics=[0, 1]"])
    ears = [two_mic_features(wavs[at], two)[1] for at in (slice(0, 2), slice(2, 4))]
    x_alone, x_both = features(wavs, alone)[2], features(wavs, both)[2]
    n = ears[0].shape[-1]
    left, right = (analysis(wavs[m], 128, both["stft"]).T for m in (0, 2))
    turn = torch.angle(right * left.conj())
    return (torch.allclose(x_alone, torch.stack(ears)) and torch.allclose(x_both[:, :2 * n], torch.cat(ears, dim=-1))
            and torch.allclose(x_both[20:-20, 2 * n:], torch.cat([turn.cos(), turn.sin()], dim=-1)[20:-20], atol=1e-3)
            and x_alone.shape[-1] == n_inputs(alone) and x_both.shape[-1] == n_inputs(both))


def third_microphone():
    """It adds what twomic's third one does, at each ear; and the right channels are picked from a recording."""
    wavs, two = audio(channels=6), two_mic_settings([*SMALL, "twomic.mics=[0, 1, 2]"])
    ears = torch.stack([two_mic_features(wavs[at], two)[1] for at in (slice(0, 3), slice(3, 6))])
    alone, both = settings(THREE[1]), settings(THREE[0])
    picked = heard(torch.arange(6), settings(CASES[0])), heard(torch.arange(6), settings(["stereo.mics=[0, 2]"]))
    return (torch.allclose(features(wavs, alone)[2], ears) and features(wavs, both)[2].shape[-1] == n_inputs(both)
            and [p.tolist() for p in picked] == [[0, 1, 3, 4], [0, 2, 3, 5]])


def starts_by_passing_sound():
    """Before training the output is close to each ear's own front microphone, not mixed up."""
    ok = True
    for case in CASES:
        cfg = settings(case)
        model = make_model(cfg)
        with torch.no_grad():
            for name, p in model.named_parameters():  # the last layer's bias alone
                if p.shape[0] in (130, 260) and p.ndim > 1:
                    p.zero_()
            out = enhance(model, audio(), cfg)
        # the soft limit of 1.5 turns a mask of 1 into 0.87, which the compressed spectra make 0.63
        scale = (1.5 * np.tanh(1 / 1.5)) ** (1 / cfg["model"]["compress"])
        ok &= torch.allclose(out, audio()[::2] * scale, atol=2e-3)
    return bool(ok)


def mixes_the_microphones():
    """Each ear's sound is its front microphone's part plus every other microphone times its own mask."""
    ok = True
    for case in MIXED[:2]:
        cfg = settings(case)
        connected = cfg["stereo"]["connected"]
        wavs, bins = audio(), 65
        names = [[0, 1, 2, 3], [2, 3, 0, 1]] if connected else [[0, 1], [2, 3]]
        weights = [0.0, -0.5, 0.25, 0.125]  # of an ear's own front, own rear, other front and other rear
        for used in range(1, len(names[0])):
            model = make_model(cfg)
            with torch.no_grad():
                for p in model.out.parameters():
                    p.zero_()
                half = model.out.bias.shape[0] // (2 if connected else 1)
                for ear in range(2 if connected else 1):
                    model.out.bias[ear * half + used * 2 * bins:][:bins] = weights[used]
                out = enhance(model, wavs, cfg)
            limited = 4 * np.tanh(weights[used] / 4)
            want = torch.stack([wavs[mics[used]] * limited for mics in names])
            ok &= torch.allclose(out, want, atol=2e-4)
    return bool(ok)


def ears_connected_or_not():
    """Changing the right ear's sound changes the left output only if they are connected; an ear alone doesn't know its side."""
    ok = True
    for case in CASES + MIXED[:4]:
        cfg = settings(case)
        model, a = make_model(cfg).eval(), audio()
        b = torch.cat([a[:2], audio(seed=1)[2:]])
        with torch.no_grad():
            out_a, out_b = enhance(model, a, cfg), enhance(model, b, cfg)
            swapped = enhance(model, a[[2, 3, 0, 1]], cfg)
        alone = not cfg["stereo"]["connected"]
        ok &= torch.allclose(out_a[0], out_b[0], atol=1e-7) == alone
        ok &= torch.allclose(swapped, out_a.flip(0), atol=1e-6) == alone
    return ok


def later_sound_changes_nothing():
    ok = True
    for case in CASES + MIXED[:4]:
        cfg = settings(case)
        model, a, b = make_model(cfg).eval(), audio(), audio()
        b[:, 4000:] = audio(seed=1)[:, 4000:]
        with torch.no_grad():
            out_a, out_b = enhance(model, a, cfg), enhance(model, b, cfg)
        ok &= out_a.shape == (2, 6000) and torch.equal(out_a[:, :4000 - 128], out_b[:, :4000 - 128])
        ok &= not torch.equal(out_a, out_b)
    return ok


def voice(seconds=2.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 20)) * 0.05 * (
        np.sin(2 * np.pi * 2 * t) > -0.5) * np.where(np.sin(2 * np.pi * 0.5 * t) > 0, 1, 0.2)


def target_keeps_the_ears_apart():
    """The right ear 6 dB quieter stays exactly 6 dB quieter, though the voice is compressed; the level stays."""
    cfg, wav = settings(), voice()
    out = processed(np.stack([wav, wav / 2])[None], cfg)[0]
    rms = lambda x: np.sqrt((x ** 2).mean())  # noqa: E731
    loud, quiet = slice(2000, 14000), slice(18000, 30000)
    return (np.allclose(out[0], 2 * out[1], atol=1e-6) and abs(20 * np.log10(rms(out[0]) / rms(wav))) < 1.5
            and rms(out[0][loud]) / rms(out[0][quiet]) < 0.85 * rms(wav[loud]) / rms(wav[quiet]))


def space_error_is_the_difference():
    """0 when the ears keep their difference, also if both change alike; 6 dB when one is halved; 1 - cos of a turn."""
    cfg = settings()
    spec = analysis(audio(channels=2) * 20, 128, cfg["stft"])
    same = space_errors(spec * 0.5, spec)
    halved = space_errors(spec * torch.tensor([1.0, 0.5])[:, None, None], spec)
    turned = space_errors(spec * torch.polar(torch.ones(2), torch.tensor([0.0, 0.5]))[:, None, None], spec)
    return (same[0] < 0.05 and same[1] < 1e-3 and abs(halved[0] - 6.02) < 0.05 and halved[1] < 1e-3
            and abs(turned[1] - (1 - np.cos(0.5))) < 1e-3)


def loss_prefers_the_target():
    """Lowest at the target, reaches every weight, and stays finite in silence."""
    ok = True
    speech = torch.from_numpy(voice()).float()
    noisy = speech * torch.tensor([1.0, 1.0, 0.6, 0.6])[:, None] + 0.1 * audio(len(speech), 3)
    for case in CASES + MIXED[:4]:
        cfg = settings(case)
        model, criterion = make_model(cfg), Loss(cfg, "cpu")
        near, terms = criterion(model, noisy[None], enhance(model, noisy, cfg).detach()[None])
        far, _ = criterion(model, noisy[None], audio(len(speech), 4)[None, :2])
        far.backward()
        # not 0: the frames of an untrained model's output overlap, so analysing the output again gives slightly others
        ok &= near < 0.1 * far and terms["estoi"] > 0.99 and terms["ear_db"] < 0.01
        ok &= all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        model.zero_grad()
        half_silent = noisy[None].clone()
        half_silent[..., :16000] = 0
        criterion(model, half_silent, half_silent[:, ::2])[0].backward()
        ok &= all(p.grad.isfinite().all() for p in model.parameters())
    return bool(ok)


def batches_are_pieces_of_scenes():
    clock = np.arange(16000, dtype="int16")
    noisy, target = batch_of([(np.stack([clock + m for m in range(4)]), np.stack([clock, clock + 2]))] * 4, 4000, "cpu")
    return (noisy.shape == (4, 4, 4000) and torch.equal(noisy[:, ::2], target)
            and len(set(target[:, 0, 0].tolist())) > 1)


def checkpoints_come_back():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES + THREE + MIXED:
            cfg = settings([*case, "scene.places=[0, 0.01, 0.02]"])
            wavs = audio(channels=2 * len(cfg["stereo"]["mics"]))
            model = make_model(cfg).eval()
            save_checkpoint(model, cfg, Path(tmp) / "m.pt")
            loaded, stored = load_checkpoint(Path(tmp) / "m.pt", load_settings(), "cpu")
            with torch.no_grad():
                ok &= torch.equal(enhance(model, wavs, cfg), enhance(loaded.eval(), wavs, stored))
            ok &= stored["scene"]["places"] == [0, 0.01, 0.02]
    return ok


def refused(case, word):
    try:
        make_model(settings(case))
    except SystemExit as e:
        return word in str(e)
    return False


CHECKS = {
    "input: each ear as the two-microphone model's": what_the_network_sees,
    "input: a third microphone per ear": third_microphone,
    "untrained model passes each ear's own sound": starts_by_passing_sound,
    "mixing: other microphones are added": mixes_the_microphones,
    "ears hear each other only when connected": ears_connected_or_not,
    "output doesn't depend on later sound": later_sound_changes_nothing,
    "target: same gain at both ears": target_keeps_the_ears_apart,
    "loss: errors between the ears": space_error_is_the_difference,
    "loss: lowest at the target, reaches the weights": loss_prefers_the_target,
    "training batches are pieces of the scenes": batches_are_pieces_of_scenes,
    "checkpoint: same output, settings kept": checkpoints_come_back,
    "refused: spiking network": lambda: refused(["model.type=snn"], "snn"),
    "refused: front microphone left out": lambda: refused(["stereo.mics=[1, 2]"], "stereo.mics"),
    "refused: other outputs": lambda: refused(["model.output=mask"], "complex_mask"),
}


def main():
    torch.manual_seed(0)
    failed = False
    for name, check in CHECKS.items():
        ok = bool(check())
        failed |= not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
