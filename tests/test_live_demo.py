"""
Checks live_demo.py without a sound card, on untrained models and random audio:
  - a recording through the blocks gives what denoising it as a whole gives,
    lined up with the input, for an MLP, a TCN and a spiking model
  - --input with --output writes the denoised recording at the model's sample
    rate, from a stereo file at another rate too
  - a model trained with stft.causal = false still denoises a recording, as a
    whole, and is refused live with the reason, before any sound card is opened
  - the live loop with a made-up microphone and speakers: the denoised blocks
    are what the recording gives, the unprocessed sound is delayed alike, the
    switch and the stop work
  - the checkpoint keeps the sample rate it was trained at: a model trained at
    8 kHz denoises and writes at 8 kHz; an older checkpoint without it keeps
    the configured rate
  - a missing file, and a checkpoint whose weights don't fit its settings, are
    errors that say what is wrong
  - without the sounddevice package the message says what to install
  - the timing tells a model that keeps up from one that doesn't

  .venv/bin/python tests/test_live_demo.py
"""
import builtins
import contextlib
import copy
import io
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import live_demo  # noqa: E402
from denoiser.config import load_config, merge  # noqa: E402
from denoiser.filterbank import make_filterbank, save_filterbank  # noqa: E402
from denoiser.model import load_checkpoint, make_model, save_checkpoint  # noqa: E402
from denoiser.pipeline import enhance  # noqa: E402
from denoiser.stream import StreamingDenoiser  # noqa: E402

CPU = torch.device("cpu")
SMALL = {
    "mlp": {"stft": {"n_fft": 128, "hop": 64, "long_factor": 4, "causal": True},
            "model": {"type": "mlp", "hidden": [16], "output": "complex_mask", "filterbank": ""}},
    "tcn": {"stft": {"n_fft": 128, "hop": 64, "long_factor": 0, "causal": True},
            "model": {"type": "tcn", "output": "mask", "filterbank": ""},
            "tcn": {"channels": 8, "kernel": 3, "dilations": [1, 2]}},
    "snn": {"stft": {"n_fft": 128, "hop": 64, "long_factor": 0, "causal": True},
            "model": {"type": "snn", "output": "mask", "filterbank": ""},
            "snn": {"hidden": [16], "recurrent": True}},
}
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def small_model(kind: str, causal: bool = True) -> tuple[torch.nn.Module, dict]:
    cfg = merge(copy.deepcopy(load_config()), copy.deepcopy(SMALL[kind]))
    cfg["stft"]["causal"] = causal
    torch.manual_seed(0)
    return make_model(cfg).eval(), cfg


def stopped_with(run: Callable[[], object]) -> str:
    """The message `run` stops with, "" if it doesn't stop."""
    try:
        run()
    except SystemExit as stop:
        return str(stop.code)
    return ""


def quiet(run: Callable[[], object]) -> str:
    """Runs it and returns what it printed."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        run()
    return printed.getvalue()


def check_blocks_equal_whole(wav: torch.Tensor) -> None:
    for kind in SMALL:
        model, cfg = small_model(kind)
        blocks, timing = live_demo.denoise_in_blocks(model, cfg, wav, CPU)
        with torch.no_grad():
            whole = enhance(model, wav, cfg)
        worst = (blocks - whole).abs().max().item()
        check(blocks.shape == wav.shape and worst < 1e-4,
              f"{kind}: block by block = as a whole, lined up with the input (largest difference {worst:.1e})")
    check(timing.blocks >= len(wav) // 64 and timing.total_seconds > 0, "every block is timed")


def check_recordings(tmp: Path, wav: torch.Tensor) -> None:
    model, cfg = small_model("mlp")
    save_checkpoint(model, cfg, tmp / "causal.pt")
    sf.write(str(tmp / "mono.wav"), wav.numpy(), 16000)
    printed = quiet(lambda: live_demo.main([str(tmp / "causal.pt"), "--input", str(tmp / "mono.wav"),
                                            "--output", str(tmp / "out.wav"), "--set", 'data.device="cpu"']))
    written, rate = sf.read(str(tmp / "out.wav"), dtype="float32")
    expected, _ = live_demo.denoise_in_blocks(model, cfg, live_demo.load_audio(tmp / "mono.wav", 16000), CPU)
    worst = (torch.from_numpy(written) - expected.clamp(-1, 1)).abs().max().item()
    check(rate == 16000 and len(written) == len(wav) and worst < 1e-3,
          f"--input with --output writes the denoised recording (largest difference {worst:.1e})")
    check("block by block" in printed and "% of real time" in printed,
          "it says that it ran block by block, and how the model keeps up")

    stereo = torch.stack([wav, -0.5 * wav], 1).repeat_interleave(3, 0)  # 48 kHz, two channels
    sf.write(str(tmp / "stereo48.wav"), stereo.numpy(), 48000)
    loaded = live_demo.load_audio(tmp / "stereo48.wav", 16000)
    check(loaded.dim() == 1 and abs(len(loaded) - len(wav)) <= 1,
          "a stereo recording at 48 kHz is read as mono at the model's sample rate")

    centred, centred_cfg = small_model("mlp", causal=False)
    save_checkpoint(centred, centred_cfg, tmp / "centred.pt")
    printed = quiet(lambda: live_demo.main([str(tmp / "centred.pt"), "--input", str(tmp / "mono.wav"),
                                            "--output", str(tmp / "centred.wav"), "--set", 'data.device="cpu"']))
    written, _ = sf.read(str(tmp / "centred.wav"), dtype="float32")
    with torch.no_grad():
        whole = enhance(centred, live_demo.load_audio(tmp / "mono.wav", 16000), centred_cfg)
    worst = (torch.from_numpy(written) - whole.clamp(-1, 1)).abs().max().item()
    check(worst < 1e-3 and "can't run live" in printed and "stft.causal = false" in printed,
          "a model with centred frames denoises the recording as a whole, and says why")

    fb = {"filters": 16, "kernel": 32, "stride": 16, "relu": True}
    save_filterbank(make_filterbank(fb), fb, tmp / "bank.pt")
    banked, banked_cfg = small_model("mlp")
    banked_cfg["model"].update(output="mask", filterbank=str(tmp / "bank.pt"))
    torch.manual_seed(0)
    banked = make_model(banked_cfg).eval()
    save_checkpoint(banked, banked_cfg, tmp / "banked.pt")
    printed = quiet(lambda: live_demo.main([str(tmp / "banked.pt"), "--input", str(tmp / "mono.wav"),
                                            "--output", str(tmp / "banked.wav"), "--set", 'data.device="cpu"']))
    written, _ = sf.read(str(tmp / "banked.wav"), dtype="float32")
    check(len(written) == len(wav) and "can't run live" in printed and "filterbank" in printed,
          "a model on a learned filterbank denoises the recording as a whole, and says why")

    def no_sound_card() -> None:
        raise AssertionError("the sound card was asked for")
    real_import = live_demo.import_sounddevice
    live_demo.import_sounddevice = no_sound_card
    try:
        message = stopped_with(lambda: quiet(
            lambda: live_demo.main([str(tmp / "centred.pt"), "--set", 'data.device="cpu"'])))
    finally:
        live_demo.import_sounddevice = real_import
    check("can't run live" in message and "stft.causal = false" in message and "--input" in message,
          "live, that model is refused with the reason, before the sound card is opened")

    other, other_cfg = small_model("mlp")
    other_cfg["model"]["hidden"] = [8]  # the stored settings now describe a smaller network than the weights
    save_checkpoint(other, other_cfg, tmp / "mismatch.pt")
    message = stopped_with(lambda: live_demo.main([str(tmp / "mismatch.pt"), "--set", 'data.device="cpu"']))
    check("doesn't fit this version of the code" in message,
          "a checkpoint whose weights don't fit its settings is an error that says so, not a traceback")
    check("no such checkpoint" in stopped_with(lambda: live_demo.main([str(tmp / "missing.pt")])),
          "a missing checkpoint is an error that names it")
    check("no such file" in stopped_with(lambda: quiet(
              lambda: live_demo.main([str(tmp / "causal.pt"), "--input", str(tmp / "missing.wav"),
                                      "--set", 'data.device="cpu"']))),
          "a missing recording is an error that names it")


def check_sample_rate(tmp: Path, wav: torch.Tensor) -> None:
    model, cfg = small_model("mlp")
    cfg["data"]["sample_rate"] = 8000
    save_checkpoint(model, cfg, tmp / "rate8k.pt")
    try:
        load_checkpoint(tmp / "rate8k.pt", load_config(), CPU)
        check(False, "a checkpoint trained at another sample rate than the configured one stops the load")
    except SystemExit as stop:
        check("8000 Hz" in str(stop) and "data.sample_rate=8000" in str(stop),
              "a checkpoint trained at another sample rate stops the load and says what to pass")
    _, loaded = load_checkpoint(tmp / "rate8k.pt", load_config(), CPU, adopt_rate=True)
    check(loaded["data"]["sample_rate"] == 8000, "with adopt_rate a checkpoint gives back the sample rate it was trained at")
    sf.write(str(tmp / "mono16k.wav"), wav.numpy(), 16000)
    quiet(lambda: live_demo.main([str(tmp / "rate8k.pt"), "--input", str(tmp / "mono16k.wav"),
                                  "--output", str(tmp / "out8k.wav"), "--set", 'data.device="cpu"']))
    written, rate = sf.read(str(tmp / "out8k.wav"), dtype="float32")
    check(rate == 8000 and abs(len(written) - len(wav) // 2) <= 1,
          "a model trained at 8 kHz denoises a 16 kHz recording at 8 kHz, without --set data.sample_rate")

    checkpoint = torch.load(tmp / "rate8k.pt", weights_only=True)
    del checkpoint["config"]["data"]  # saved before the sample rate was stored
    torch.save(checkpoint, tmp / "old.pt")
    _, loaded = load_checkpoint(tmp / "old.pt", load_config(), CPU)
    check(loaded["data"]["sample_rate"] == load_config()["data"]["sample_rate"],
          "an older checkpoint without it keeps the configured sample rate")


def check_live_loop(wav: torch.Tensor) -> None:
    model, cfg = small_model("snn")
    hop, delay = cfg["stft"]["hop"], cfg["stft"]["n_fft"] - cfg["stft"]["hop"]
    blocks = list(wav.split(hop))[:40]
    switch = live_demo.Switch()
    played: list[torch.Tensor] = []
    microphone = iter(blocks)

    def write(block: torch.Tensor) -> None:
        played.append(block)
        if len(played) == 20:
            switch.handle("\n")  # the listener presses Enter after 20 blocks

    with contextlib.redirect_stdout(io.StringIO()):
        timing = live_demo.run_live(StreamingDenoiser(model, cfg, CPU), lambda: next(microphone), write, switch,
                                    16000, max_blocks=len(blocks))
    heard = torch.cat(played)
    recording = torch.cat(blocks)
    expected, _ = live_demo.denoise_in_blocks(model, cfg, recording, CPU)
    worst = (heard[delay:20 * hop] - expected[:20 * hop - delay]).abs().max().item()
    check(timing is not None and timing.blocks == 40 and worst < 1e-4,
          f"live: the denoised blocks are the recording's, {delay} samples later (largest difference {worst:.1e})")
    check(torch.equal(heard[20 * hop:], recording[20 * hop - delay:40 * hop - delay]),
          "after Enter the unprocessed sound is played, delayed by as much")

    switch = live_demo.Switch()
    switch.handle("q\n")
    stopped = live_demo.run_live(StreamingDenoiser(model, cfg, CPU), lambda: blocks[0], played.append, switch, 16000)
    check(stopped is None and not switch.running, "q stops the loop")


def check_messages() -> None:
    real_import = builtins.__import__

    def without_sounddevice(name: str, *args: object, **kwargs: object) -> object:
        if name == "sounddevice":
            raise ImportError("No module named 'sounddevice'")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = without_sounddevice
    try:
        message = stopped_with(live_demo.import_sounddevice)
    finally:
        builtins.__import__ = real_import
    check("pip install sounddevice" in message and "--output" in message,
          "without sounddevice the message says what to install, and what works without it")

    fast = live_demo.Timing(block_seconds=0.008, blocks=100, total_seconds=0.2, slowest_seconds=0.004)
    late = live_demo.Timing(block_seconds=0.008, blocks=100, total_seconds=0.2, slowest_seconds=0.02)
    slow = live_demo.Timing(block_seconds=0.008, blocks=100, total_seconds=1.6, slowest_seconds=0.03)
    check(abs(fast.load - 0.25) < 1e-9 and "too slow" not in fast.describe() and "clicks" not in fast.describe(),
          "the timing of a model that keeps up: 25 % of real time, no warning")
    check("clicks" in late.describe() and "too slow" in slow.describe(),
          "it warns when single blocks are late, and when the model can't keep up at all")


def main() -> None:
    torch.manual_seed(0)
    wav = 0.1 * torch.randn(8000)  # 0.5 s
    check_blocks_equal_whole(wav)
    with tempfile.TemporaryDirectory() as tmp:
        check_recordings(Path(tmp), wav)
        check_sample_rate(Path(tmp), wav)
    check_live_loop(wav)
    check_messages()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
