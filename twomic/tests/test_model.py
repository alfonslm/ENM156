"""
Checks what a model with more microphones gets and gives: that microphone 0's part
of the input is exactly the project's own input, that the added phase
difference is the arrival time's, what merged bands hold, that a
training batch is made of the scenes, that no output depends on later sound, and that checkpoints
come back the same. Runs on random audio.

  .venv/bin/python twomic/tests/test_model.py
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from denoiser import model as mono_model, pipeline  # noqa: E402
from denoiser.features import synthesis  # noqa: E402
from twomic.inputs import add_late, enhance, features, frame_by_frame, late_size, mixed, n_inputs, own_frames, passes  # noqa: E402
from twomic.model import CheckpointSaver, band_matrix, load_checkpoint, make_model, save_checkpoint, with_late  # noqa: E402
from twomic.settings import load_settings  # noqa: E402
from twomic.target import band_split, processed  # noqa: E402
from twomic.train import Loss, WrongWords, batch_of, even_out, late_role, soft_snr, speech_and_pauses, swap_in_clean, with_target  # noqa: E402

SMALL = ["stft.n_fft=128", "stft.hop=32", "stft.long_factor=10", "tcn.channels=8", "tcn.dilations=[1, 2, 4]", "model.hidden=[16]"]
CASES = [["model.type=mlp", "model.output=magnitude"], ["model.type=mlp", "model.output=mask", "stft.long_factor=0"],
         ["model.type=tcn", "model.output=mask"], ["model.type=tcn", "model.output=complex_mask", "stft.hop=64"]]
MERGED = [CASES[0] + ["twomic.bands=8", "twomic.direction_bands=4"],
          CASES[3] + ["twomic.bands=16", "twomic.direction_bands=8"],
          CASES[2] + ["twomic.bands=8", "twomic.mics=[0]"], CASES[3] + ["twomic.bands=8", "twomic.mics=[0, 1, 2]"]]
LOOP = [CASES[3] + ["twomic.loop=true"], CASES[1] + ["twomic.loop=true", "twomic.mics=[0]"]]
LATE = [CASES[3] + ["stft.long_factor=0", "twomic.late_channels=12", "twomic.late_frames=1"],
        CASES[3] + ["twomic.mics=[0]", "twomic.late_channels=12", "twomic.late_frames=0"],
        CASES[3] + ["twomic.mics=[0]", "twomic.late_channels=12", "twomic.late_taps=3", "twomic.late_bins=4"]]
THREE = [CASES[0] + ["twomic.mics=[0, 1, 2]"], CASES[3] + ["twomic.mics=[0, 1, 2]"]]


def settings(case):
    return load_settings(SMALL + case)


def audio(n=6000, seed=0, mics=2):
    return torch.randn(mics, n, generator=torch.Generator().manual_seed(seed)) * 0.05


def first_microphone_is_the_projects_input():
    ok = True
    for case in CASES:
        cfg = settings(case)
        spec, x = features(audio(), cfg)
        spec0, x0 = pipeline.features(audio()[0], cfg)
        alone = features(audio()[:1], settings(case + ["twomic.mics=[0]"]))[1]
        ok &= (torch.equal(x[..., :x0.shape[-1]], x0) and torch.equal(spec, spec0) and torch.equal(alone, x0)
               and x.shape[-1] == n_inputs(cfg) == x0.shape[-1] + 3 * 65)
    for case in THREE:  # a third one is told about like the second
        cfg, wavs = settings(case), audio(mics=3)
        x = features(wavs, cfg)[1]
        two, other = (features(wavs[[0, m]], settings(case + ["twomic.mics=[0, 1]"]))[1] for m in (1, 2))
        ok &= x.shape[-1] == n_inputs(cfg) and torch.equal(x, torch.cat([two, other[..., -3 * 65:]], dim=-1))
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
    ok = True
    for case in MERGED:
        cfg = settings(case)
        wavs = audio(mics=len(cfg["twomic"]["mics"]))
        x = features(wavs, cfg)[1]
        got = make_model(cfg).merge(x)
        n_fft, stft = cfg["stft"]["n_fft"], cfg["stft"]
        first, *others = (pipeline.analysis(w, n_fft, stft).T for w in wavs)
        bands = band_matrix(65, cfg["twomic"]["bands"], 16000)
        level = torch.log1p((first.abs() ** 2 @ bands).sqrt())
        parts = [x[..., :130]] if cfg["model"]["output"] == "complex_mask" else []
        parts += [level, torch.log1p((pipeline.long_mag(wavs[0], cfg) ** 2 @ bands).sqrt())]
        for second in others:
            cross = (second * first.conj()) @ band_matrix(65, cfg["twomic"]["direction_bands"], 16000).to(first.dtype)
            parts += [cross.real / cross.abs(), cross.imag / cross.abs()]
        want = torch.cat(parts, dim=-1)
        ok &= got.shape == want.shape and (got[20:-20] - want[20:-20]).abs().max() < 1e-3
    return bool(ok)


def batches_are_pieces_of_scenes():
    """The same moment of every microphone, the clean speech and the target; and clean speech put in reaches all."""
    cfg = settings(CASES[0] + ["twomic.mics=[0, 2]"])
    clock = np.arange(16000, dtype="int16")
    scenes = with_target([(np.stack([clock, clock + 5], 1), clock)] * 4, cfg | {
        "twomic": cfg["twomic"] | {"target": "clean"}})
    noisy, clean, target = batch_of(scenes, 4000, "cpu")
    swapped = swap_in_clean(noisy, clean + 1, 1.0)
    return (noisy.shape == (4, 2, 4000) and torch.equal(noisy[:, 0], clean) and torch.equal(clean, target)
            and torch.allclose(noisy[:, 1] - noisy[:, 0], torch.tensor(5 / 32768)) and len(set(clean[:, 0].tolist())) > 1
            and torch.equal(swapped, (clean + 1)[:, None].expand(-1, 2, -1))
            and torch.equal(swap_in_clean(noisy, clean, 0.0), noisy))


def loss_prefers_the_target():
    """Every term falls when the output is the target, and reaches the weights."""
    ok = True
    speech = torch.from_numpy(voice()).float()
    noisy = torch.stack([speech, speech]) + 0.1 * audio(len(speech), 3)
    for case in (CASES[1], CASES[3], CASES[1] + ["twomic.snr_weight=1.0"], LOOP[0] + ["twomic.loop_passes=1"]):
        cfg = settings(case)
        model, criterion = make_model(cfg), Loss(cfg, "cpu")
        near, terms = criterion(model, noisy[None], enhance(model, noisy, cfg).detach()[None])
        far, _ = criterion(model, noisy[None], audio(len(speech), 4)[:1])
        far.backward()
        ok &= (near < 0.05 * far and terms["estoi"] > 0.99
               and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
    noise = speech.roll(1000) * 10 ** (-10 / 20)  # as loud as the speech, minus 10 dB
    ok &= abs(soft_snr(speech + noise, speech, 60.0) - 10) < 0.01 and abs(soft_snr(speech, speech, 30.0) - 30) < 0.01
    return bool(ok)


def speech_and_pauses_apart():
    """Loud speech, speech 20 dB quieter, silence, silence: each part scored for what it is, and trainable without ESTOI."""
    n = 512
    tone = 0.3 * torch.sin(2 * np.pi * 250 * torch.arange(n) / 16000)
    target = torch.cat([tone, 0.1 * tone, torch.zeros(2 * n)])[None]
    same_everywhere = target + 0.1 * tone.repeat(4)  # 20 dB below the loud part, as loud as the quiet one
    def scores(est, goal=60.0):
        return torch.stack(speech_and_pauses(est, target, n, 30.0, goal))
    level = 10 * np.log10((1 + 0.01) / 2)  # of the speech as a whole, against the loud part
    ok = torch.allclose(scores(same_everywhere), torch.tensor([10.0, 20 + float(level)]), atol=0.02)
    ok &= torch.allclose(scores(torch.zeros_like(target)), torch.tensor([0.0, 60.0]), atol=0.02)
    ok &= torch.allclose(scores(target, 30.0), torch.tensor([30.0, 30.0]), atol=0.02)
    cfg = settings(CASES[1] + ["twomic.clarity_weight=0", "twomic.frame_weight=0", "twomic.speech_weight=1", "twomic.pause_weight=0.25"])
    model, criterion = make_model(cfg), Loss(cfg, "cpu")
    speech = torch.from_numpy(voice()).float()
    noisy = torch.stack([speech, speech]) + 0.1 * audio(len(speech), 3)
    loss, terms = criterion(model, noisy[None], speech[None])
    loss.backward()
    want = (30 - terms["speech"] + 0.25 * (30 - terms["pause"])) / 5
    return bool(ok and torch.isclose(loss, want) and "estoi" not in terms
                and all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))


class TwoLetters(torch.nn.Module):
    """A recognizer that hears a letter per 0.1 s: 1 = low tone, 2 = high tone, 0 = quiet."""

    def forward(self, wavs):
        power = torch.fft.rfft(wavs.unfold(-1, 1600, 1600)).abs().pow(2) / 1600
        low, high = power[..., :50].sum(-1), power[..., 50:].sum(-1)
        return torch.log(torch.stack([torch.ones_like(low), low, high], -1) + 1e-6), None


def wrong_words_cost_most():
    """Right < unclear < clearly something else; and speech where there was none costs too."""
    t = torch.arange(1600) / 16000
    low, high, quiet = 0.3 * torch.sin(2 * np.pi * 200 * t), 0.3 * torch.sin(2 * np.pi * 2000 * t), torch.zeros(1600)
    said, other = (torch.cat(x)[None] for x in ((low, quiet, high, quiet), (high, quiet, low, quiet)))
    words, silence = WrongWords(TwoLetters()), torch.zeros_like(said)
    right, unclear, wrong = (words(x, said) for x in (said, 0.1 * said, other))
    output = other.clone().requires_grad_()
    words(output, said).backward()
    return (right < 0.2 and 2 * right < unclear < wrong and words(silence, silence) < 0.01 < 1 < words(said, silence)
            and output.grad.isfinite().all() and output.grad.abs().sum() > 0)


def voice(seconds=2.0, sr=16000):
    """A tone with pauses, loud and quiet in turn."""
    t = np.arange(int(seconds * sr)) / sr
    return sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 20)) * 0.05 * (
        np.sin(2 * np.pi * 2 * t) > -0.5) * np.where(np.sin(2 * np.pi * 0.5 * t) > 0, 1, 0.2)


def target_is_a_mastered_voice():
    """Bands add up; loud and quiet come closer; the top band is held back when
    it sticks out; the level stays; and gains only follow the past."""
    cfg, sr = load_settings(), 16000
    wav = voice()
    whole = np.allclose(band_split(wav[None], cfg["target"]["edges"], sr).sum(1)[0], wav, atol=1e-9)
    out = processed(wav[None], cfg)[0]
    loud, quiet = slice(2000, 14000), slice(18000, 30000)
    rms = lambda x: np.sqrt((x ** 2).mean())  # noqa: E731
    out2 = processed(wav[None], cfg | {"target": cfg["target"] | {"ratio": 4.0}})[0]
    closer = rms(out[loud]) / rms(out[quiet]) < 0.85 * rms(wav[loud]) / rms(wav[quiet]) and (
        rms(out2[loud]) / rms(out2[quiet]) < 0.8 * rms(out[loud]) / rms(out[quiet]))
    level = abs(np.log10(rms(out) / rms(wav))) < 0.15
    hiss = np.random.default_rng(0).normal(size=sr)
    f = np.fft.rfftfreq(sr, 1 / sr)
    sharp = 0.2 * np.fft.irfft(np.fft.rfft(hiss) * (f > 5000))
    with_s = np.concatenate([wav[:sr], sharp])[None]
    off = cfg | {"target": cfg["target"] | {"deess_ratio": 1.0}}
    held = [rms(processed(with_s, c)[0][sr + 2000:]) / rms(processed(with_s, c)[0][2000:sr]) for c in (cfg, off)]
    raw = cfg | {"target": cfg["target"] | {"ratio": 1.0, "deess_ratio": 1.0}}
    same = np.allclose(processed(wav[None], raw)[0], wav, atol=1e-4)
    return whole and closer and level and held[0] < 0.7 * held[1] and same


def later_sound_changes_nothing():
    ok = True
    for case in CASES + MERGED + LOOP + LATE:
        cfg = settings(case)
        model, mics = make_model(cfg).eval(), len(cfg["twomic"]["mics"])
        a, b = audio(mics=mics), audio(mics=mics)
        b[:, 4000:] = audio(seed=1, mics=mics)[:, 4000:]
        with torch.no_grad():
            out_a, out_b = enhance(model, a, cfg), enhance(model, b, cfg)
        same = 4000 - cfg["stft"]["n_fft"]  # a sample is final once its last frame, n_fft later, is in
        ok &= out_a.shape == (6000,) and torch.equal(out_a[:same], out_b[:same]) and not torch.equal(out_a, out_b)
    return ok


def the_loop_hears_its_own_last_frame():
    """Frame by frame: given back what the loop heard, a pass over the whole
    clip gives the same output; and the passes of training get there too."""
    ok = True
    for case in (LOOP[0], LOOP[1]):
        cfg = settings(case)
        model, wavs = make_model(cfg).eval(), torch.stack([audio(3000), audio(3000, seed=1)])
        with torch.no_grad():
            spec, x = features(wavs, cfg)
            pred, full = frame_by_frame(model, x, spec, cfg)
            out = own_frames(pipeline.output_spec(pred, full, spec, cfg), cfg)
            heard = full[..., x.shape[-1]:]
            settled = passes(model, x, spec, cfg, x.shape[-2])[0]
            first = passes(model, x, spec, cfg, 1)[0]
        ok &= (full.shape[-1] == n_inputs(cfg) and torch.equal(heard[..., 1:, :], out[..., :-1, :])
               and not heard[..., 0, :].any() and torch.allclose(model(full), pred, atol=1e-5)
               and torch.allclose(settled, pred, atol=1e-4) and not torch.allclose(first, pred, atol=1e-3))
    return ok


def the_late_output_plays_later():
    """With the same weights the first output is the same, and the second one is
    the same sound late_frames hops later; and what is judged is their sum."""
    played = {}
    for shift in (0, 1):
        cfg = settings(LATE[0] + [f"twomic.late_frames={shift}"])
        torch.manual_seed(1)
        model, wavs = make_model(cfg).eval(), audio()
        spec, x = features(wavs, cfg)
        with torch.no_grad():
            played[shift] = [synthesis(part, cfg["stft"], 6000) for part in add_late(model(x), x, spec, cfg)]
            total = enhance(model, wavs, cfg)
    (first, at_once), (same, late) = played[0], played[1]
    return (torch.equal(first, same) and late.abs().max() > 1e-4 and torch.allclose(late[64:], at_once[:-64], atol=1e-6)
            and torch.allclose(total, same + late, atol=1e-6))


def late_taps_continue_a_tone():
    """A fixed mix of past frames is enough to play a 50 Hz tone on time, 4 ms after it was heard."""
    cfg = settings(LATE[2] + ["twomic.late_taps=6", "stft.long_factor=0"])
    n = 8  # late_bins' real and imaginary parts
    tone = 0.1 * torch.sin(2 * np.pi * 50 * torch.arange(16000) / 16000)
    spec = pipeline.features(tone, cfg)[0]
    heard, size = torch.nn.functional.pad(spec, (1, 0))[:, :-1], late_size(cfg)
    past = torch.stack([mixed(unit.expand(spec.shape[-1], -1), heard, 0 * heard, cfg)[0].real for unit in torch.eye(size)[:size // n]], 1)
    want = torch.stack([part for z in spec[:4] for part in (z.real, z.imag)], 1)
    fit = torch.linalg.lstsq(past.double()[20:-9], want.double()[20:-9], driver="gelsd").solution
    left = want.double()[20:-9] - past.double()[20:-9] @ fit
    return left.pow(2).sum() < 1e-4 * want[20:-9].pow(2).sum()


def the_late_output_is_paid_for_low_sound():
    """Cancelling the low noise the first output leaves pays, and only the late network gets anything for it."""
    t = torch.arange(32000) / 16000
    tone = lambda hz: 0.1 * torch.sin(2 * np.pi * hz * t)[None]
    voice_, hum = tone(150), tone(50)
    good, silent, high = (late_role(x, voice_ + hum, voice_, 200.0, 16000, 30.0) for x in (-hum, 0 * hum, tone(3000)))
    grads = []
    for reward in (0, 1):
        cfg = settings(LATE[1] + [f"twomic.late_reward={reward}", "twomic.late_frames=1", "twomic.clarity_weight=0"])
        torch.manual_seed(1)
        model, wavs = make_model(cfg), audio(16000, mics=1)[None]
        Loss(cfg, "cpu")(model, wavs, wavs[:, 0] * 0.5)[0].backward()
        grads.append([net.out.weight.grad for net in (model.first, model.late)])
    return (good > silent + 15 and abs(silent - high) < 0.1 and torch.allclose(grads[0][0], grads[1][0], atol=1e-6)
            and (grads[0][1] - grads[1][1]).abs().max() > 1e-4)


def a_late_output_is_added_to_a_trained_model():
    """The sum starts out as the trained model's sound, also after evening out the past frames."""
    cfg = settings(CASES[3] + ["twomic.mics=[0]", "stft.long_factor=0"])
    one, wavs = make_model(cfg).eval(), audio(mics=1)
    cfg["twomic"].update(late_channels=12, late_frames=1, late_taps=3, late_bins=4)
    two = with_late(one, cfg).eval()
    even_out(two, [(np.round(wavs.numpy() * 32767).astype(np.int16), None, None)], cfg, "cpu")
    with torch.no_grad():
        same = torch.allclose(enhance(two, wavs, cfg), enhance(one, wavs, settings(CASES[3] + ["twomic.mics=[0]", "stft.long_factor=0"])), atol=1e-6)
    return same and not torch.equal(two.evened, torch.eye(len(two.evened)))


def checkpoints_come_back():
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES + MERGED + LOOP + LATE:
            cfg = settings(case + ["scene.places=[0, 0.01, 0.02]"])
            model = make_model(cfg).eval()
            save_checkpoint(model, cfg, Path(tmp) / "m.pt")
            loaded, stored = load_checkpoint(Path(tmp) / "m.pt", load_settings(), "cpu")
            with torch.no_grad():
                ok &= torch.equal(enhance(model, audio(mics=3), cfg), enhance(loaded.eval(), audio(mics=3), stored))
            ok &= stored["scene"]["places"] == [0, 0.01, 0.02]
    return ok


def one_microphone_model_is_a_normal_model():
    """Trained with twomic.mics = 1, it runs in the project (evaluate.py, the exporter) as any other."""
    cfg = settings(CASES[2] + ["twomic.mics=[0]"])
    model = make_model(cfg).eval()
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        path = Path(tmp) / "m.pt"
        save_checkpoint(model, cfg, path)
        normal, stored = mono_model.load_checkpoint(path, load_settings(), "cpu")
        same = torch.equal(pipeline.enhance(normal.eval(), audio()[0], stored), enhance(model, audio()[:1], cfg))
        # and one of the project's own can be compared with
        mono_model.save_checkpoint(normal, stored, path)
        loaded, own = load_checkpoint(path, load_settings(), "cpu")
        return same and own["twomic"]["mics"] == [0] and torch.equal(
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
            ok &= (stored["twomic"]["mics"] == [0, 2] and info == {"epoch": 2, "val_loss": losses[-1]}
                   and (Path(tmp) / "best.pt").samefile(Path(tmp) / "model.pt") == kept
                   and all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), model.state_dict().values())))
        old = torch.load(Path(tmp) / "model.pt", weights_only=True)
        del old["info"], old["config"]["data"], old["config"]["scene"]["places"], old["config"]["twomic"]["target"]
        old["config"]["twomic"]["mics"], old["config"]["scene"]["spacing"] = 2, 0.0107
        torch.save(old, Path(tmp) / "old.pt")
        loaded, stored = load_checkpoint(Path(tmp) / "old.pt", load_settings(), "cpu")
        return ok and stored["scene"]["places"] == [0.0, 0.0107] and stored["twomic"]["mics"] == [0, 1] and torch.equal(
            enhance(loaded.eval(), audio(), cfg), enhance(model.eval(), audio(), cfg))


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
    "training batches are pieces of the scenes": batches_are_pieces_of_scenes,
    "loss: lowest at the target, reaches the weights": loss_prefers_the_target,
    "loss: speech and pauses apart, without ESTOI": speech_and_pauses_apart,
    "loss: saying something else costs most": wrong_words_cost_most,
    "target: compressed, de-essed, same level": target_is_a_mastered_voice,
    "loop: hears its own last frame, as training's passes": the_loop_hears_its_own_last_frame,
    "output doesn't depend on later sound": later_sound_changes_nothing,
    "checkpoint: same output, settings kept": checkpoints_come_back,
    "checkpoint: last epoch, best epoch, older files": last_epoch_and_older_files,
    "one-microphone model is a normal one": one_microphone_model_is_a_normal_model,
    "refused: spiking network": lambda: refused(["model.type=snn"], "snn"),
    "refused: learned filterbank": lambda: refused(["model.filterbank=x.pt", "model.output=mask"], "filterbank"),
    "refused: direction without its bands": lambda: refused(
        ["twomic.bands=8", "twomic.direction_bands=0"], "twomic.direction_bands"),
    "refused: loop with bands": lambda: refused(["twomic.loop=true", "twomic.bands=8"], "twomic.loop"),
    "refused: bands without the level input": lambda: refused(
        MERGED[1] + ["model.mag_input=false"], "model.mag_input"),
    "a second output plays later, and the sum is judged": the_late_output_plays_later,
    "a late output of several frames can continue a tone": late_taps_continue_a_tone,
    "the late output is rewarded for low sound only": the_late_output_is_paid_for_low_sound,
    "a late output is added to a trained model": a_late_output_is_added_to_a_trained_model,
    "refused: a second output without a complex mask": lambda: refused(CASES[2] + ["twomic.late_channels=8"], "late_channels"),
    "refused: first microphone left out": lambda: refused(["twomic.mics=[1, 2]"], "twomic.mics"),
}


def main():
    torch.manual_seed(0)
    results = {name: bool(check()) for name, check in CHECKS.items()}
    for name, ok in results.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
