"""
Checks live_demo.py without a sound card, on untrained models and random audio:
  - a recording through the blocks gives what denoising it as a whole gives,
    lined up with the input, for an MLP, a TCN and a spiking model
  - --input with --output writes the denoised recording at the model's sample
    rate, from a stereo file at another rate too
  - a model trained with stft.causal = false still denoises a recording, as a
    whole, and is refused live with the reason, before any sound card is opened
  - the live loop with a made-up microphone and speakers: the denoised blocks
    are what the recording gives, the unprocessed sound is delayed alike,
    listening off plays silence, sending goes to the second output only while
    it is on
  - the keys: what each one switches, and what it says when it can't
  - the virtual microphone with made-up PipeWire tools: the commands it runs,
    the default microphone put back, a player that has gone; making it the
    default is refused when the script would get its own sound back
  - when a PipeWire tool fails or the key and audio threads meet, nothing is
    left behind: stop() during a write, a failing pw-dump in start(), a failing
    default write, a full pipe; a failed key is shown and the others still work
  - the checkpoint keeps the sample rate it was trained at: a model trained at
    8 kHz denoises and writes at 8 kHz; an older checkpoint without it keeps
    the configured rate
  - a missing file, and a checkpoint whose weights don't fit its settings, are
    errors that say what is wrong
  - the whole live mode with a made-up sound card and keyboard: the devices that
    are opened, a key while it runs, sending to a second output, the summary
  - a sound card that can't be opened, no microphone, and WSL: the messages say
    what to do
  - without the sounddevice package the message says what to install
  - the timing tells a model that keeps up from one that doesn't

  .venv/bin/python tests/test_live_demo.py
"""
import builtins
import contextlib
import copy
import io
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import live_demo  # noqa: E402
from denoiser.config import load_config, merge  # noqa: E402
from denoiser.filterbank import make_filterbank, save_filterbank  # noqa: E402
from denoiser.model import load_checkpoint, make_model, save_checkpoint  # noqa: E402
from denoiser.pipeline import enhance  # noqa: E402
from denoiser.stream import StreamingDenoiser  # noqa: E402
from denoiser.virtual_mic import VirtualMicrophone, feedback_through  # noqa: E402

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
    blocks = list(wav.split(hop))[:60]
    recording = torch.cat(blocks)
    expected, _ = live_demo.denoise_in_blocks(model, cfg, recording, CPU)
    controls = live_demo.Controls(send=lambda on: None)
    played: list[torch.Tensor] = []
    sent: list[torch.Tensor] = []
    microphone = iter(blocks)

    def play(block: torch.Tensor) -> None:
        played.append(block)
        keys = {20: "d", 30: "m", 40: "l", 50: "m"}  # pressed after this many blocks
        if len(played) in keys:
            controls.handle(keys[len(played)])

    timing = live_demo.run_live(StreamingDenoiser(model, cfg, CPU), lambda: next(microphone), play, controls,
                                16000, sent.append, max_blocks=len(blocks), show=None)
    heard = torch.cat(played)
    worst = (heard[delay:20 * hop] - expected[:20 * hop - delay]).abs().max().item()
    check(timing is not None and timing.blocks == 60 and worst < 1e-4,
          f"live: the denoised blocks are the recording's, {delay} samples later (largest difference {worst:.1e})")
    check(torch.equal(heard[20 * hop:40 * hop], recording[20 * hop - delay:40 * hop - delay]),
          "d: the unprocessed sound is played, delayed by as much")
    check(not heard[40 * hop:].any(), "l: with listening off the speakers get silence")
    # a key pressed while block 30 is played already counts for sending that block
    check(len(sent) == 20 and torch.equal(torch.cat(sent), recording[29 * hop - delay:49 * hop - delay]),
          "m: the second output gets the sound only while sending is on, also while listening is off")

    controls = live_demo.Controls()
    controls.handle("q")
    stopped = live_demo.run_live(StreamingDenoiser(model, cfg, CPU), lambda: blocks[0], played.append, controls,
                                 16000, show=None)
    check(stopped is None and not controls.running, "q stops the loop")


def check_keys() -> None:
    calls: list[tuple[str, bool]] = []
    controls = live_demo.Controls(send=lambda on: calls.append(("send", on)),
                                  make_default=lambda on: calls.append(("default", on)))
    controls.handle("s")
    check(not controls.default and "first" in controls.message and controls.message_until > 0 and not calls,
          "s before m does nothing and says to switch the microphone on first")
    for key in "ms":
        controls.handle(key)
    check(controls.sending and controls.default and calls == [("send", True), ("default", True)],
          "m, then s: the microphone is made, then made the default")
    controls.handle("m")
    check(not controls.sending and not controls.default and calls[2:] == [("default", False), ("send", False)],
          "m again: the default is put back before the microphone is removed")

    def broken_dump(on: bool) -> str | None:
        raise json.JSONDecodeError("Expecting value", "", 0)
    crashing = live_demo.Controls(send=broken_dump)
    crashing.handle("m")
    crashing.handle("d")
    check(not crashing.sending and "JSONDecodeError" in crashing.message and not crashing.denoise,
          "an unexpected error in a switch is shown, and the keys after it still work")

    lost = [False]
    controls = live_demo.Controls(send=lambda on: None, make_default=lambda on: None, lost=lambda: lost[0])
    for key in "ms":
        controls.handle(key)
    lost[0] = True  # the player went away
    controls.notice_lost()
    check(not controls.sending and not controls.default and "[s] default off" in controls.status()
          and "stopped by itself" in controls.message,
          "when the microphone stops by itself, the status shows it off, the default too")
    controls.handle("s")
    check(not controls.default and "first" in controls.message, "then s asks for the microphone first")

    # second review #6: putting the default back fails while m turns the microphone off
    controls = live_demo.Controls(send=lambda on: None, make_default=lambda on: None if on else "pw-metadata failed")
    for key in "msm":
        controls.handle(key)
    check(not controls.sending and not controls.default and "[s] default off" in controls.status(),
          "m off with a failing restore: the status doesn't show the default on for a microphone that is off")

    # second review #8: dropped microphone input is shown with the load
    controls = live_demo.Controls()
    controls.overruns = 3
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        live_demo.show_status(controls, live_demo.Timing(0.008, 10, 0.02, 0.003))
    check("3 microphone overruns" in shown.getvalue(), "the status counts the microphone's overruns")

    # second review #1: kill and a closed terminal end the run like Ctrl-C, so the cleanup runs
    try:
        live_demo.ended_by_signal(signal.SIGTERM, None)
        ended = None
    except SystemExit as stop:
        ended = stop.code
    check(ended == 128 + signal.SIGTERM, "SIGTERM becomes SystemExit, which unwinds the run's cleanup")

    failing = live_demo.Controls(send=lambda on: "no PipeWire here")
    failing.handle("m")
    check(not failing.sending and "no PipeWire here" in failing.message, "a switch that fails stays off and says why")
    plain = live_demo.Controls()
    plain.handle("m")
    check(not plain.sending and "not available" in plain.message, "without a second output, m says it isn't available")
    plain.handle("D\n")
    check(not plain.denoise and "[d] denoise off" in plain.status() and "[l] listen ON" in plain.status()
          and "[m] mic off" in plain.status(),
          "a key works as a capital and with Enter, and the status row shows what is on, in whole words")
    check(len(plain.status()) < 80 and live_demo.fit("x" * 100, 80) == "x" * 78 + "…"
          and live_demo.fit("short", 80) == "short",
          "the status fits one row of 80 columns, and a longer line is cut to one row")


class FakeProcess:
    """A child process that records what is written to it. `room` limits how many bytes
    one write takes, as a full pipe does; `slow` makes a write take that long."""

    def __init__(self, command: list[str]) -> None:
        self.command, self.stdin, self.ended = command, self, False
        self.written = b""
        self.broken = self.closed = False
        self.room: int | None = None
        self.slow = 0.0
        self.writing = threading.Event()

    def write(self, data: bytes) -> int | None:
        self.writing.set()
        time.sleep(self.slow)
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if self.broken:
            raise BrokenPipeError
        taken = data if self.room is None else data[:self.room]
        self.written += taken
        return len(taken) if taken else None

    def close(self) -> None:
        self.closed = True

    def poll(self) -> int | None:
        return 0 if self.ended else None

    def terminate(self) -> None:
        self.ended = True

    def wait(self, timeout: float) -> int:
        return 0


def loopback_running(started: list[FakeProcess]) -> bool:
    return any(process.command[0] == "pw-loopback" and not process.ended for process in started)


def visible(dump: list[dict], started: list[FakeProcess]) -> list[dict]:
    """The graph as PipeWire shows it: our microphone's nodes only while a pw-loopback runs."""
    ours = lambda item: str(item.get("info", {}).get("props", {}).get("node.name", "")).startswith("enm156_denoised")
    return [item for item in dump if loopback_running(started) or not ours(item)]


def check_virtual_microphone() -> None:
    started: list[FakeProcess] = []
    commands: list[list[str]] = []
    def node(node_id: int, name: str, client: int, media_class: str = "Audio/Source") -> dict:
        return {"id": node_id, "type": "PipeWire:Interface:Node",
                "info": {"props": {"node.name": name, "client.id": client, "media.class": media_class}}}

    def client(client_id: int, name: str, pid: int) -> dict:
        return {"id": client_id, "type": "PipeWire:Interface:Client",
                "info": {"props": {"application.name": name, "application.process.id": pid}}}

    def link(source: int, listener: int) -> dict:
        return {"type": "PipeWire:Interface:Link", "info": {"output-node-id": source, "input-node-id": listener}}

    # this process (client 1) records from the headset (node 10); our microphone is node 20
    headset_setting = {"subject": 0, "key": "default.configured.audio.source", "type": "Spa:String:JSON",
                       "value": {"name": "my_headset"}}
    settings = {"props": {"metadata.name": "default"},
                "metadata": [headset_setting, {"subject": 0, "key": "default.audio.source",
                                               "type": "Spa:String:JSON", "value": {"name": "my_headset"}}]}
    dump = [client(1, "python", os.getpid()), client(2, "Effects", 4242),
            node(10, "my_headset", 3), node(20, "enm156_denoised", 4), node(21, "enm156_denoised_sink", 4),
            node(30, "our capture", 1, "Stream/Input/Audio"), link(10, 30), settings]

    def popen(command: list[str], **_: object) -> FakeProcess:
        started.append(FakeProcess(command))
        return started[-1]

    def run(command: list[str], **_: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(visible(dump, started)))

    mic = VirtualMicrophone(16000, run=run, popen=popen)
    mic.start()
    loopback, player = (process.command for process in started)
    check(loopback[0] == "pw-loopback" and any("media.class=Audio/Source" in part for part in loopback)
          and player[0] == "pw-cat" and "enm156_denoised_sink" in player and "16000" in player and mic.active,
          "start: pw-loopback makes the source, pw-cat plays into its sink at the model's sample rate")
    mic.write(torch.tensor([0.5, -2.0]))
    check(started[1].written == struct.pack("<2f", 0.5, -1.0), "write: 32-bit float samples, limited to +-1")

    def metadata_commands(since: int) -> list[list[str]]:
        return [command[3:] for command in commands[since:] if command[0] == "pw-metadata"]

    mic.set_default(True, settle_seconds=0)
    check(metadata_commands(0) == [["30", "target.object", "my_headset"],
                                   ["0", "default.configured.audio.source", '{"name": "enm156_denoised"}',
                                    "Spa:String:JSON"]]
          and mic.is_default,
          "set_default: our own capture is told to stay on the real microphone, then ours becomes the default "
          "(written as JSON, like pactl and wpctl do)")
    before_stop = len(commands)
    mic.stop()
    check(metadata_commands(before_stop) == [["0", "default.configured.audio.source", '{"name": "my_headset"}',
                                              "Spa:String:JSON"], ["-d", "30", "target.object"]]
          and not mic.is_default and all(process.ended for process in started) and not mic.active,
          "stop: the default from before is put back, our capture is let go, both processes are ended")
    mic.stop()
    check(len(started) == 2, "stop twice does nothing more")

    check(feedback_through(dump) is None, "no feedback while our capture hears the headset")
    check(feedback_through([*dump, link(20, 30)]) == "this script itself",
          "feedback: our capture connected to our own microphone")
    # an effects program (client 2): its filter (node 40) hears the default, our capture hears its source (node 41)
    effects = [node(40, "filter", 2, "Stream/Input/Audio"), node(41, "effects_source", 2), link(41, 30)]
    through_effects = [item for item in dump if item != link(10, 30)] + effects
    check(feedback_through([*through_effects, link(10, 40)]) is None,
          "no feedback while the effects program hears the headset")
    check(feedback_through([*through_effects, link(20, 40)]) == "Effects",
          "feedback: a program that hears our microphone and owns the source our capture hears, by its name")

    real_dump = list(dump)
    dump[:] = [*through_effects, link(20, 40)]  # as PipeWire looks once ours is the default
    mic = VirtualMicrophone(16000, run=run, popen=popen)
    mic.start()
    before = len(commands)
    try:
        mic.set_default(True, settle_seconds=0)
        refusal = ""
    except RuntimeError as error:
        refusal = str(error)
    check("Effects" in refusal and not mic.is_default
          and metadata_commands(before)[-2] == ["0", "default.configured.audio.source", '{"name": "my_headset"}',
                                                "Spa:String:JSON"],
          "set_default: with feedback it is refused, naming the program, and the default is put back")
    mic.stop()

    dump[:] = [item for item in real_dump if item is not settings]  # no default configured this time
    dump.append({"props": {"metadata.name": "default"}, "metadata": []})
    mic = VirtualMicrophone(16000, run=run, popen=popen)
    mic.start()
    mic.set_default(True, settle_seconds=0)
    mic.set_default(False)
    check(metadata_commands(0)[-1] == ["-d", "0", "default.configured.audio.source"] and mic.pinned == [],
          "with no default configured before, ours is removed instead of replaced")
    started[-1].broken = True
    mic.write(torch.zeros(4))
    check(not mic.active and mic.lost and wait_for(lambda: all(process.ended for process in started)),
          "a player that has gone stops the microphone, in the background")
    try:
        mic.set_default(True, settle_seconds=0)
        refusal = ""
    except RuntimeError as error:
        refusal = str(error)
    check("isn't on" in refusal and not mic.is_default,
          "set_default on a microphone that has stopped is an error, not a silent success")

    dump.clear()  # PipeWire never shows the nodes
    try:
        VirtualMicrophone(16000, run=run, popen=popen).start(wait_seconds=0.2)
        failed = False
    except RuntimeError:
        failed = True
    check(failed and started[-1].ended, "if the microphone never appears, start fails and cleans up")
    dump[:] = real_dump
    check_virtual_microphone_failures(dump, started, commands, popen, run)


def wait_for(condition: Callable[[], bool], seconds: float = 2.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def check_virtual_microphone_failures(dump: list[dict], started: list[FakeProcess], commands: list[list[str]],
                                      popen: Callable[..., FakeProcess], run: Callable[..., object]) -> None:
    """What happens when a PipeWire tool fails, or the two threads meet: nothing stays behind."""
    def failing(when: Callable[[list[str]], bool], error: Exception) -> Callable[..., object]:
        def run_or_fail(command: list[str], **options: object) -> object:
            if when(command):
                commands.append(command)
                raise error
            return run(command, **options)
        return run_or_fail

    def metadata_since(since: int) -> list[list[str]]:
        return [command[3:] for command in commands[since:] if command[0] == "pw-metadata"]

    # review #1: stop() on the key thread while write() is inside the pipe on the audio thread
    mic = VirtualMicrophone(16000, run=run, popen=popen)
    mic.start()
    player = started[-1]
    player.slow = 0.2
    errors: list[BaseException] = []

    def audio_thread() -> None:
        try:
            mic.write(torch.zeros(4))
        except BaseException as error:  # noqa: BLE001
            errors.append(error)
    writer = threading.Thread(target=audio_thread)
    writer.start()
    player.writing.wait(timeout=2)
    mic.stop()
    writer.join()
    check(not errors and player.closed and not mic.lost,
          "stop() while a block is being written waits for it, instead of closing the pipe under it")

    # a full pipe drops blocks instead of waiting; a sample cut in half is finished first
    mic = VirtualMicrophone(16000, run=run, popen=popen)
    mic.start()
    player = started[-1]
    player.room = 6  # one and a half samples
    mic.write(torch.tensor([0.25, 0.5, 0.75]))
    player.room = 0  # full
    mic.write(torch.tensor([0.1]))
    player.room = None
    mic.write(torch.tensor([-0.25]))
    check(player.written == struct.pack("<3f", 0.25, 0.5, -0.25) and mic.active,
          "a full pipe drops blocks without waiting, and the stream stays in whole samples")
    mic.stop()

    # second review #5: two partial writes in a row keep the stream in whole samples
    mic = VirtualMicrophone(16000, run=run, popen=popen)
    mic.start()
    player = started[-1]
    player.room = 6  # 1.5 samples: half a sample left over
    mic.write(torch.tensor([0.25, 0.5]))
    player.room = 5  # the rest of that sample (2 bytes) and 3 of the next: 1 byte still owed
    mic.write(torch.tensor([0.75, 1.0]))
    player.room = None
    mic.write(torch.tensor([-0.25]))
    check(player.written == struct.pack("<4f", 0.25, 0.5, 0.75, -0.25),
          "two partial writes in a row: the stream stays in whole samples")
    mic.stop()

    # second review #2: a second microphone doesn't latch onto the first one
    first = VirtualMicrophone(16000, run=run, popen=popen)
    first.start()
    n_started = len(started)
    second = VirtualMicrophone(16000, run=run, popen=popen)
    try:
        second.start()
        refusal = ""
    except RuntimeError as error:
        refusal = str(error)
    check("already exists" in refusal and len(started) == n_started and second.loopback is None and first.active,
          "start: next to a microphone of the same name (another run, or a leftover), it refuses and starts nothing")
    first.stop()

    # second review #1: a default still naming our microphone (left by a killed run) is removed at start
    stale = {"props": {"metadata.name": "default"},
             "metadata": [{"subject": 0, "key": "default.configured.audio.source", "type": "Spa:String:JSON",
                           "value": {"name": "enm156_denoised"}}]}
    reports: list[str] = []
    saved = list(dump)
    dump[:] = [item for item in dump if item.get("props", {}).get("metadata.name") != "default"] + [stale]
    before = len(commands)
    mic = VirtualMicrophone(16000, run=run, popen=popen, report=reports.append)
    mic.start()
    mic.set_default(True, settle_seconds=0)
    check(metadata_since(before)[0] == ["-d", "0", "default.configured.audio.source"] and reports
          and mic.previous_default is None,
          "start: a default left on our microphone is removed (and said), and isn't kept as the one to put back")
    mic.stop()
    dump[:] = saved

    # review #6: pw-dump fails while start() waits for the microphone (pw-loopback has started)
    for error in (subprocess.TimeoutExpired(["pw-dump"], 10), json.JSONDecodeError("bad", "", 0)):
        mic = VirtualMicrophone(16000, run=failing(lambda command: command[0] == "pw-dump" and loopback_running(started),
                                                   error), popen=popen)
        try:
            mic.start()
            raised = False
        except type(error):
            raised = True
        check(raised and started[-1].command[0] == "pw-loopback" and started[-1].ended and mic.loopback is None,
              f"start: a failing pw-dump ({type(error).__name__}) ends pw-loopback before the error goes on")

    # review #5: writing the default fails after the pins were written
    is_default_write = (lambda command: command[0] == "pw-metadata" and command[4:5] == ["default.configured.audio.source"]
                        and "-d" not in command)
    mic = VirtualMicrophone(16000, run=failing(is_default_write, subprocess.TimeoutExpired(["pw-metadata"], 10)),
                            popen=popen)
    mic.start()
    before = len(commands)
    try:
        mic.set_default(True, settle_seconds=0)
        raised = False
    except subprocess.TimeoutExpired:
        raised = True
    check(raised and not mic.is_default and mic.pinned == [] and metadata_since(before)[-1] == ["-d", "30", "target.object"],
          "set_default: when writing the default fails, the pins are removed again and the error goes on")
    mic.stop()

    # the feedback check fails after ours became the default: the default from before is put back
    mic = VirtualMicrophone(16000, run=run, popen=popen)
    mic.start()
    dumps = iter([json.dumps(dump), "not json"])
    mic.run = (lambda command, **options: subprocess.CompletedProcess(command, 0, stdout=next(dumps))
               if command[0] == "pw-dump" else run(command, **options))
    before = len(commands)
    try:
        mic.set_default(True, settle_seconds=0)
        raised = False
    except json.JSONDecodeError:
        raised = True
    check(raised and not mic.is_default and metadata_since(before)[-2][:3] == ["0", "default.configured.audio.source",
                                                                              '{"name": "my_headset"}'],
          "set_default: if the check for feedback fails, the default from before is put back")
    mic.stop()

    # a lost player is cleaned up in the background, but not a microphone started again meanwhile
    mic = VirtualMicrophone(16000, run=run, popen=popen)
    mic.start()
    started[-1].broken = True
    with mic._control:  # the key thread is busy: the background stop has to wait
        mic.write(torch.zeros(4))
        mic.start()
    restarted = started[-1]
    time.sleep(0.1)
    check(mic.active and not restarted.ended and started[-3].ended,
          "m again after the player went away: the old processes are ended, the new microphone stays")
    mic.stop()


class FakeError(Exception):
    pass


class FakeStream:
    """A sound card stream that hands out a ramp and keeps what is written; after
    `signal_after` blocks it lets the made-up keyboard go on."""
    opened: list["FakeStream"] = []

    def __init__(self, device: object = None, **form: object) -> None:
        if device == "broken" or device == ("broken", None):
            raise FakeError("Error querying device -1")
        self.device, self.form = device, form
        self.latency = (0.01, 0.02)
        self.written: list[np.ndarray] = []
        self.reads = 0
        self.go_on: threading.Event | None = None
        FakeStream.opened.append(self)

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def read(self, frames: int) -> tuple[np.ndarray, bool]:
        self.reads += 1
        if self.go_on is not None and self.reads % 10 == 0:
            self.go_on.set()
            time.sleep(0.02)  # time for the keyboard thread to act
        return np.full((frames, 1), 0.01 * (self.reads % 7), dtype=np.float32), False

    def write(self, frames: np.ndarray) -> None:
        self.written.append(frames.copy())


class FakeKeyboard:
    """Lines for sys.stdin, each handed out when the sound card has played some more blocks."""

    def __init__(self, lines: list[str]) -> None:
        self.lines, self.go_on = lines, threading.Event()

    def isatty(self) -> bool:
        return False

    def __iter__(self) -> Iterator[str]:
        for line in self.lines:
            self.go_on.clear()
            self.go_on.wait(timeout=10)
            yield line


def run_live_mode(lines: list[str], **options: object) -> tuple[str, list[FakeStream]]:
    """live_demo.live with the made-up sound card and keyboard: what it printed, the streams it opened."""
    model, cfg = small_model("snn")
    keyboard = FakeKeyboard(lines)
    FakeStream.opened = []

    def stream(device: object = None, **form: object) -> FakeStream:
        made = FakeStream(device, **form)
        if not isinstance(device, str) or device != "cable":
            made.go_on = keyboard.go_on
        return made

    fake = types.SimpleNamespace(Stream=stream, OutputStream=stream, PortAudioError=FakeError)
    real = (live_demo.import_sounddevice, live_demo.unavailable, sys.stdin)
    live_demo.import_sounddevice, live_demo.unavailable, sys.stdin = lambda: fake, lambda: "no PipeWire here", keyboard
    try:
        printed = quiet(lambda: live_demo.live(model, cfg, CPU, **options))
    finally:
        live_demo.import_sounddevice, live_demo.unavailable, sys.stdin = real
    return printed, FakeStream.opened


def check_live_mode() -> None:
    printed, (card,) = run_live_mode(["m\n", "d\n", "q\n"], microphone=3, speakers="headset", latency="high")
    check(card.device == (3, "headset") and card.form["samplerate"] == 16000 and card.form["blocksize"] == 64
          and card.form["latency"] == "high",
          "live opens the chosen microphone and speakers at the model's sample rate, one hop per block")
    check(len(card.written) >= 20 and all(block.shape == (64, 1) for block in card.written),
          "every block read is played, as one column of frames")
    check("mic: no PipeWire here" in printed and "--send-to" in printed,
          "m without PipeWire and without --send-to says what is missing and what to pass")
    check("Whole run:" in printed and "delay 8 ms" in printed,
          "it prints the delay at the start and the timing at the end")

    printed, (card, cable) = run_live_mode(["m\n", "q\n"], send_to="cable")
    check("latency" not in card.form and "latency" not in cable.form,
          "without --latency the sound card's buffers are left to the sound card")
    check(cable.device == "cable" and 0 < len(cable.written) < len(card.written),
          "--send-to: a second output gets the blocks from the moment m is pressed")

    message = stopped_with(lambda: run_live_mode(["q\n"], microphone="broken"))
    check("Couldn't open the microphone" in message and "--list-devices" in message,
          "a sound card that can't be opened is an error that points to --list-devices")
    real_wsl = live_demo.on_wsl
    live_demo.on_wsl = lambda: True
    try:
        message = stopped_with(lambda: run_live_mode(["q\n"], microphone="broken"))
    finally:
        live_demo.on_wsl = real_wsl
    check("libasound2-plugins" in message and ".asoundrc" in message and "--latency high" in message,
          "on WSL the error says how sound gets through to Windows")

    fake = types.SimpleNamespace(query_devices=lambda: [{"name": "speakers", "max_input_channels": 0,
                                                         "max_output_channels": 2}])
    real_import = live_demo.import_sounddevice
    live_demo.import_sounddevice = lambda: fake
    try:
        printed = quiet(live_demo.list_devices)
    finally:
        live_demo.import_sounddevice = real_import
    check("Microphones (--microphone): none" in printed and "No microphone was found" in printed
          and "0  speakers" in printed, "--list-devices says so when there is no microphone")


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
    check_keys()
    check_virtual_microphone()
    check_live_mode()
    check_messages()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
