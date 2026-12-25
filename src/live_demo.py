"""
Listen to a trained model: give it one checkpoint and it denoises the microphone
live, or a recording.

  .venv/bin/python src/live_demo.py runs/default/model.pt                    # microphone -> speakers
  .venv/bin/python src/live_demo.py runs/default/model.pt --input noisy.wav  # play noisy, then denoised
  .venv/bin/python src/live_demo.py runs/default/model.pt --input noisy.wav --output denoised.wav
  .venv/bin/python src/live_demo.py --list-devices                           # for the options below

The checkpoint holds the settings it was trained with, so nothing else has to be set.
Live, the audio goes through denoiser.stream.StreamingDenoiser in blocks of stft.hop
samples, the same way as offline, delayed by stft.n_fft samples plus the sound card's
own delay. A status line shows what is on and how the model keeps up, and these keys
work while it runs:

  d  denoising on / off (off: the unprocessed sound, delayed alike, so only the noise changes)
  l  listening on / off (the sound in your own speakers or headphones)
  m  microphone for other programs on / off: they can pick "Denoised microphone" as input
  s  make that microphone the system's default, or put the one from before back
  q  stop

The microphone for other programs is made with PipeWire, which most current Linux
desktops run. Elsewhere, install a virtual cable (BlackHole on macOS) and pass its
input as --send-to: m then switches sending to it. Windows isn't supported at the
moment, also not in WSL; a recording can still be denoised to a file there.
--microphone and --speakers pick other devices than the system's defaults.

A recording goes through the same blocks, which also measures whether the model keeps
up with real time on this machine. With --output nothing is played, so no sound card
is needed. A model that can't run live (trained with stft.causal = false, or on a
learned filterbank) still denoises a recording, as a whole.

The microphone and the speakers need the sounddevice package (see requirements.txt);
--input with --output works without it. The model runs on data.device
(--set data.device=cpu).
"""
import argparse
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import soundfile as sf
import torch
import torchaudio

from denoiser.config import UNCHECKED, add_config_args, describe_device, get_device, load_config
from denoiser.model import describe_model, load_checkpoint
from denoiser.pipeline import enhance
from denoiser.stream import StreamingDenoiser
from denoiser.virtual_mic import DESCRIPTION, VirtualMicrophone, unavailable

ReadBlock = Callable[[], torch.Tensor]  # the next stft.hop samples from the microphone
WriteBlock = Callable[[torch.Tensor], None]  # stft.hop samples to a sound card or a program
Device = int | str | None  # sounddevice's: an index, a part of the name, None = the system's default
STATUS_SECONDS = 0.5  # live: how often the status line is renewed
MESSAGE_SECONDS = 5.0  # live: how long the answer to a key takes the status line's place


def why_not_live(cfg: dict[str, Any]) -> str | None:
    """Why a model with these settings can't run block by block, or None if it can."""
    if not cfg["stft"]["causal"]:
        return "it was trained with stft.causal = false, so every frame needs audio that comes after it"
    if cfg["model"].get("filterbank"):  # not loaded here: a missing file shouldn't hide the reason
        return "it works on a learned filterbank (model.filterbank), which only runs on whole recordings"
    return None


def load_audio(path: Path, sample_rate: int) -> torch.Tensor:
    """A recording as mono float samples at `sample_rate`: channels averaged, resampled if needed."""
    audio, file_rate = sf.read(str(path), dtype="float32", always_2d=True)  # (samples, channels)
    wav = torch.from_numpy(audio).mean(1)
    if file_rate != sample_rate:
        wav = torchaudio.functional.resample(wav, file_rate, sample_rate)
    return wav


@dataclass(frozen=True, slots=True)
class Timing:
    """How long the model took for blocks of `block_seconds` of audio each."""
    block_seconds: float
    blocks: int
    total_seconds: float
    slowest_seconds: float

    @property
    def load(self) -> float:
        """Share of real time the model needs on average: above 1 it can't keep up."""
        return self.total_seconds / (self.blocks * self.block_seconds)

    def describe(self) -> str:
        mean_ms = 1000 * self.total_seconds / self.blocks
        text = (f"{1000 * self.block_seconds:.1f} ms blocks: the model takes {mean_ms:.2f} ms on average "
                f"({100 * self.load:.0f} % of real time), {1000 * self.slowest_seconds:.2f} ms at worst")
        if self.load > 1:
            text += "\n  too slow to run live on this device: the sound would break up"
        elif self.slowest_seconds > self.block_seconds:
            text += "\n  fast enough on average, but single blocks are late: expect clicks"
        return text


class BlockTimer:
    """Times the model block by block."""

    def __init__(self, block_seconds: float) -> None:
        self.block_seconds = block_seconds
        self.times: list[float] = []

    def run(self, denoiser: StreamingDenoiser, block: torch.Tensor) -> torch.Tensor:
        """The denoised block, on the CPU. The copy is timed too: on a GPU the work ends there."""
        started = time.perf_counter()
        out = denoiser.process(block).cpu()
        self.times.append(time.perf_counter() - started)
        return out

    def timing(self, last: int | None = None) -> Timing:
        """Of every block so far, or of the `last` ones."""
        times = self.times if last is None else self.times[-last:]
        return Timing(self.block_seconds, len(times), sum(times), max(times))


def for_small_blocks(device: torch.device) -> None:
    """On the CPU, settings for one tiny block at a time: two threads, since splitting each
    block over every core makes single blocks late (clicks), worst on laptops with efficiency
    cores (unless OMP_NUM_THREADS says otherwise), and denormal numbers flushed to zero, which
    a spiking model's decaying state otherwise reaches in silence, at ~2x the time per block."""
    if device.type != "cpu":
        return
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.set_flush_denormal(True)


def denoise_in_blocks(model: torch.nn.Module, cfg: dict[str, Any], wav: torch.Tensor,
                      device: torch.device) -> tuple[torch.Tensor, Timing]:
    """`wav` through StreamingDenoiser, as live, with the delay taken off again so the
    result lines up with `wav`. Also returns how long the blocks took."""
    for_small_blocks(device)
    hop, sample_rate = cfg["stft"]["hop"], cfg["data"]["sample_rate"]
    denoiser = StreamingDenoiser(model, cfg, device)
    delay = denoiser.latency - hop  # of process()'s output behind its input
    n_blocks = -(-(len(wav) + delay) // hop)  # with silence after the end, to get the last samples out
    padded = torch.cat([wav, torch.zeros(n_blocks * hop - len(wav))])
    timer = BlockTimer(hop / sample_rate)
    out = torch.cat([timer.run(denoiser, block) for block in padded.split(hop)])
    return out[delay:delay + len(wav)], timer.timing()


def denoise_recording(model: torch.nn.Module, cfg: dict[str, Any], wav: torch.Tensor,
                      device: torch.device) -> torch.Tensor:
    """The denoised recording: block by block like live if the model can, else as a whole.
    Prints which, and for blocks how the model keeps up with real time."""
    reason = why_not_live(cfg)
    if reason is None:
        denoised, timing = denoise_in_blocks(model, cfg, wav, device)
        print(f"Denoised block by block, as live. {timing.describe()}")
        return denoised
    print(f"Denoised as a whole recording: this model can't run live, {reason}.")
    with torch.no_grad():
        return enhance(model, wav[None].to(device), cfg)[0].cpu()  # a filterbank needs (batch, samples)


def on_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower()
    except OSError:
        return False


def sound_hint() -> str:
    """What usually helps when no sound device can be used, for the end of an error message."""
    if on_wsl():
        return ("This is WSL, where sound goes through WSLg's PulseAudio server and programs that use ALSA need a\n"
                "bridge to it: sudo apt install libasound2-plugins, then put these two lines in ~/.asoundrc:\n"
                "  pcm.default pulse\n  ctl.default pulse\n"
                "Windows also has to allow desktop apps to use the microphone (Settings > Privacy > Microphone).\n"
                "If the sound crackles, try --latency high.")
    return "--list-devices shows the devices there are; --microphone and --speakers choose among them."


def import_sounddevice() -> ModuleType:
    try:
        import sounddevice
    except ImportError as error:
        raise SystemExit(
            f"The microphone and the speakers need the sounddevice package ({error}).\n"
            "Install it with: .venv/bin/pip install sounddevice (on Linux also: sudo apt install libportaudio2)\n"
            "Without it, a recording can still be denoised to a file: --input noisy.wav --output denoised.wav"
        ) from error
    except Exception as error:  # noqa: BLE001  the package's own errors can't be named before it is imported:
        # OSError when the PortAudio library is missing, its PortAudioError when no sound system answers
        raise SystemExit(
            f"The sounddevice package couldn't start the sound system ({error}).\n"
            "On Linux it needs the PortAudio library (sudo apt install libportaudio2) and a running sound\n"
            "server (PipeWire or PulseAudio).\n"
            + (f"{sound_hint()}\n" if on_wsl() else "")
            + "Without sound, a recording can still be denoised to a file: --input noisy.wav --output denoised.wav"
        ) from error
    return sounddevice


class Controls:
    """What is switched on, changed by the listener's keys while the sound runs."""

    def __init__(self, send: Callable[[bool], str | None] | None = None,
                 make_default: Callable[[bool], str | None] | None = None,
                 lost: Callable[[], bool] | None = None) -> None:
        """send(on) and make_default(on) do the switching for the m and s keys; each returns
        None when it worked, else why it didn't. Left out, the key says it isn't available.
        lost() says whether sending stopped by itself (the program it went to has gone)."""
        self.denoise = True
        self.listen = True
        self.sending = False  # to the microphone for other programs
        self.default = False  # that microphone is the system's default
        self.running = True
        self.message = ""  # the answer to the last key, shown in the status line's place for a while
        self.message_until = 0.0
        self.message_is_new = False  # not shown yet: the status line is renewed at once
        self.overruns = 0  # blocks the sound card dropped because the model wasn't reading in time
        self._send, self._make_default, self._lost = send, make_default, lost

    def _switch(self, name: str, action: Callable[[bool], str | None] | None, what: str) -> None:
        wanted = not getattr(self, name)
        try:
            problem = "not available here" if action is None else action(wanted)
        except Exception as error:  # noqa: BLE001  one failed key mustn't end the key thread
            problem = f"{type(error).__name__}: {error}"
        if problem is None:
            setattr(self, name, wanted)
        else:
            self.say(f"{what}: {problem}")

    def say(self, message: str) -> None:
        self.message, self.message_until = message, time.monotonic() + MESSAGE_SECONDS
        self.message_is_new = True

    def notice_lost(self) -> None:
        """Shows sending, and the default, as off if sending stopped by itself."""
        if self.sending and self._lost is not None and self._lost():
            self.sending = self.default = False
            self.say("mic: the microphone for other programs stopped by itself; m makes it again")

    def handle(self, key: str) -> None:
        key = key.strip().lower()
        self.notice_lost()
        if key == "q":
            self.running = False
        elif key == "d":
            self.denoise = not self.denoise
        elif key == "l":
            self.listen = not self.listen
        elif key == "m":
            if self.sending and self.default:  # the default can't stay on a microphone that goes away
                self._switch("default", self._make_default, "default")
            self._switch("sending", self._send, "mic")
            if not self.sending:  # also when putting the default back failed: it isn't ours any more
                self.default = False
        elif key == "s":
            if self.sending:
                self._switch("default", self._make_default, "default")
            else:
                self.say("default: switch the microphone for other programs on first (m)")

    def status(self) -> str:
        def flag(key: str, what: str, on: bool) -> str:
            return f"[{key}] {what} {'ON' if on else 'off'}"
        return "  ".join([flag("d", "denoise", self.denoise), flag("l", "listen", self.listen),
                          flag("m", "mic", self.sending), flag("s", "default", self.default), "[q] quit"])


def read_keys(controls: Controls) -> Callable[[], None]:
    """Passes the listener's keys to `controls` from a background thread until the program
    ends: single key presses in a terminal, else lines (a key and Enter). Returns what puts
    the terminal back as it was, to call before the program ends."""
    def from_lines() -> None:
        for line in sys.stdin:
            controls.handle(line)
        controls.running = False

    def from_windows_console() -> None:
        import msvcrt
        while controls.running:
            controls.handle(msvcrt.getwch())

    def from_terminal() -> None:
        while controls.running:
            key = sys.stdin.read(1)
            if not key:  # the terminal has gone: stop, instead of reading nothing forever
                controls.running = False
            controls.handle(key)

    def nothing() -> None:
        pass

    read, restore = from_lines, nothing
    if sys.stdin.isatty() and sys.platform == "win32":
        read = from_windows_console
    elif sys.stdin.isatty():
        import termios
        import tty
        settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())  # keys arrive one by one, without Enter and without being shown
        read = from_terminal

        def restore() -> None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)

    threading.Thread(target=read, daemon=True).start()
    return restore


def fit(line: str, columns: int) -> str:
    """The line cut to what one row of the terminal holds, so that it can be renewed in place."""
    return line if len(line) < columns else line[:max(columns - 2, 0)] + "…"


def show_status(controls: Controls, timing: Timing) -> None:
    """Two rows, renewed in place in a terminal: what is switched on, and under it how the
    model keeps up or, for a few seconds, the answer to a key (why something couldn't be
    switched). Elsewhere every status is a new line, and an answer is printed once."""
    load = f"load {100 * timing.load:.0f} % of real time, slowest block {1000 * timing.slowest_seconds:.1f} ms"
    if controls.overruns:
        load += f", {controls.overruns} microphone overruns (sound lost)"
    if timing.load > 1:
        load = f"TOO SLOW: load {100 * timing.load:.0f} % of real time, the sound breaks up"
    is_new, controls.message_is_new = controls.message_is_new, False
    if not sys.stdout.isatty():
        print(f"{controls.status()} | {load}" + (f" | {controls.message}" if is_new else ""), flush=True)
        return
    second = f"! {controls.message}" if controls.message and time.monotonic() < controls.message_until else load
    columns = shutil.get_terminal_size().columns
    # write both rows, then go back up to the first, so the next renewal starts there again
    print(f"\r\x1b[K{fit(controls.status(), columns)}\n\x1b[K{fit(second, columns)}\x1b[1A\r", end="", flush=True)


def leave_status() -> None:
    """Moves below the two status rows, so what is printed next doesn't overwrite them."""
    if sys.stdout.isatty():
        print("\n", flush=True)


def run_live(denoiser: StreamingDenoiser, read_block: ReadBlock, play_block: WriteBlock, controls: Controls,
             sample_rate: int, send_block: WriteBlock | None = None, max_blocks: int | None = None,
             show: Callable[[Controls, Timing], None] | None = show_status) -> Timing | None:
    """Microphone blocks through the model until `controls` stops it (or after `max_blocks`).
    Each block goes to play_block (silence while listening is off) and, while sending is on,
    to send_block. The model runs on every block, also while denoising is off, so it has
    heard everything when it is switched on again. Returns the timing of the blocks, None
    if there were none."""
    hop = denoiser.hop
    waiting = torch.zeros(denoiser.latency - hop)  # unprocessed samples, held back as long as the model's
    silence = torch.zeros(hop)
    timer = BlockTimer(hop / sample_rate)
    status_every = max(round(STATUS_SECONDS * sample_rate / hop), 1)
    while controls.running and (max_blocks is None or len(timer.times) < max_blocks):
        block = read_block()
        denoised = timer.run(denoiser, block)
        waiting = torch.cat([waiting, block])
        unprocessed, waiting = waiting[:hop], waiting[hop:]
        out = denoised if controls.denoise else unprocessed
        play_block(out if controls.listen else silence)
        if controls.sending and send_block is not None:
            send_block(out)
        controls.notice_lost()
        if show is not None and (len(timer.times) % status_every == 0 or controls.message_is_new):
            show(controls, timer.timing(last=status_every))
    return timer.timing() if timer.times else None


def list_devices() -> None:
    sounddevice = import_sounddevice()
    devices = list(sounddevice.query_devices())
    for kind, channels in (("Microphones (--microphone)", "max_input_channels"),
                           ("Speakers and other outputs (--speakers, --send-to)", "max_output_channels")):
        found = [(index, device["name"]) for index, device in enumerate(devices) if device[channels] > 0]
        print(f"{kind}:" + ("" if found else " none"))
        for index, name in found:
            print(f"  {index:3d}  {name}")
    if all(device["max_input_channels"] == 0 for device in devices) or not devices:
        print(f"No microphone was found.\n{sound_hint()}")
    else:
        print("Pass the number, or a part of the name.")


def live(model: torch.nn.Module, cfg: dict[str, Any], device: torch.device, microphone: Device = None,
         speakers: Device = None, send_to: Device = None, latency: str | None = None) -> None:
    reason = why_not_live(cfg)
    if reason is not None:
        raise SystemExit(f"This model can't run live: {reason}.\n"
                         "It can still denoise a recording: --input noisy.wav")
    sounddevice = import_sounddevice()
    hop, sample_rate = cfg["stft"]["hop"], cfg["data"]["sample_rate"]
    denoiser = StreamingDenoiser(model, cfg, device)
    form: dict[str, Any] = {"samplerate": sample_rate, "blocksize": hop, "channels": 1, "dtype": "float32"}
    if latency is not None:  # else the sound card's own choice
        form["latency"] = latency
    try:
        stream = sounddevice.Stream(device=(microphone, speakers), **form)
        cable = sounddevice.OutputStream(device=send_to, **form) if send_to is not None else None
    except (sounddevice.PortAudioError, ValueError) as error:
        raise SystemExit(f"Couldn't open the microphone and the speakers at {sample_rate} Hz: {error}\n"
                         f"{sound_hint()}") from error

    def read_block() -> torch.Tensor:
        samples, overflowed = stream.read(hop)  # (hop, 1)
        if overflowed:  # the sound card had to drop input: the model fell behind
            controls.overruns += 1
        return torch.from_numpy(samples[:, 0].copy())

    def to_frames(block: torch.Tensor) -> Any:
        return block.clamp(-1, 1).numpy().reshape(-1, 1)

    virtual = VirtualMicrophone(sample_rate) if cable is None and unavailable() is None else None

    def send(on: bool) -> str | None:
        """The m key: sending to the cable needs nothing; the virtual microphone is made or removed."""
        if cable is not None:
            return None
        if virtual is None:
            return f"{unavailable()}; on other systems pass a virtual cable as --send-to"
        try:
            if on:
                virtual.start()
            else:
                virtual.stop()
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            return str(error)
        return None

    def make_default(on: bool) -> str | None:
        if virtual is None:
            return "only for the microphone this script makes itself; choose the cable in the system's settings"
        try:
            virtual.set_default(on)
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            return str(error)
        return None

    def send_block(block: torch.Tensor) -> None:
        if cable is not None:
            cable.write(to_frames(block))
        elif virtual is not None:
            virtual.write(block)

    controls = Controls(send, make_default, lost=(lambda: virtual.lost) if virtual is not None else None)
    if virtual is not None:
        virtual.report = controls.say  # shown in the status, not printed between its rows
    for_small_blocks(device)
    timing = None
    with contextlib.ExitStack() as stack:
        # kill (SIGTERM) and a closed terminal (SIGHUP) skip the cleanup below unless they end the
        # run like Ctrl-C does; else the microphone and the default setting would stay behind
        for number in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if number is not None:
                stack.callback(signal.signal, number, signal.signal(number, ended_by_signal))
        stack.enter_context(stream)
        if cable is not None:
            stack.enter_context(cable)
        if virtual is not None:
            stack.callback(virtual.stop)  # also puts the default microphone back
        card_ms = 1000 * sum(stream.latency)
        target = "the cable of --send-to" if cable is not None else f'"{DESCRIPTION}"'
        print(f"Live: delay {1000 * denoiser.latency / sample_rate:.0f} ms from the model's frames plus about "
              f"{card_ms:.0f} ms from the sound card. Use headphones, or the speakers feed the microphone.\n"
              f"Keys: d denoise, l listen, m microphone for other programs ({target}), s make it the default, q quit.\n"
              "Load is the share of real time the model needs.",
              flush=True)
        stack.callback(read_keys(controls))
        try:
            timing = run_live(denoiser, read_block, lambda block: stream.write(to_frames(block)), controls,
                              sample_rate, send_block)
        except KeyboardInterrupt:
            pass
        finally:
            leave_status()  # also when a signal ends the run: what follows is printed below the status
            if virtual is not None:
                virtual.report = None  # the status is gone: what stop() reports is printed
    if timing is not None:
        print(f"Whole run: {timing.describe()}")


def ended_by_signal(number: int, _frame: Any) -> None:
    raise SystemExit(128 + number)


def play(wav: torch.Tensor, sample_rate: int, what: str) -> None:
    sounddevice = import_sounddevice()
    print(f"Playing {what} ({len(wav) / sample_rate:.1f} s)...", flush=True)
    sounddevice.play(wav.clamp(-1, 1).numpy(), sample_rate, blocking=True)


def recording(model: torch.nn.Module, cfg: dict[str, Any], device: torch.device,
              source: Path, output: Path | None) -> None:
    if not source.is_file():
        raise SystemExit(f"--input: no such file {source}")
    sample_rate = cfg["data"]["sample_rate"]
    wav = load_audio(source, sample_rate)
    denoised = denoise_recording(model, cfg, wav, device)
    if output is not None:
        sf.write(str(output), denoised.clamp(-1, 1).numpy(), sample_rate)
        print(f"Wrote {output} ({len(denoised) / sample_rate:.1f} s at {sample_rate} Hz)")
        return
    play(wav, sample_rate, "the recording as it is")
    play(denoised, sample_rate, "it denoised")


def device_arg(text: str) -> int | str:
    """A device as --list-devices shows it: its number, or a part of its name."""
    return int(text) if text.isdigit() else text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, nargs="?", help="a checkpoint (model.pt, best.pt, ...)")
    ap.add_argument("--input", type=Path, help="denoise this recording instead of the microphone")
    ap.add_argument("--output", type=Path, help="with --input: write the denoised recording here instead of playing")
    ap.add_argument("--list-devices", action="store_true", help="show the sound devices and stop")
    ap.add_argument("--microphone", type=device_arg, help="live: the device to listen to (default: the system's)")
    ap.add_argument("--speakers", type=device_arg, help="live: the device to play on (default: the system's)")
    ap.add_argument("--latency", choices=("low", "high"),
                    help="live: ask the sound card for small or large buffers instead of its own choice; "
                         "high adds delay and can help when the sound crackles")
    ap.add_argument("--send-to", type=device_arg,
                    help="live: a second output that the m key switches, e.g. the input of a virtual cable")
    add_config_args(ap)
    args = ap.parse_args(argv)
    if args.list_devices:
        list_devices()
        return
    if args.model is None:
        ap.error("a checkpoint is needed")
    if args.output is not None and args.input is None:
        ap.error("--output needs --input")
    if not args.model.is_file():
        raise SystemExit(f"no such checkpoint: {args.model}")

    cfg = load_config(args.set)
    device = get_device(cfg)
    try:
        # adopt_rate: the recording or the microphone is read at the model's rate after this
        model, cfg = load_checkpoint(args.model, cfg, device, checked=UNCHECKED not in args.set, adopt_rate=True)
    except RuntimeError as error:  # load_state_dict: the weights don't fit the network its settings describe
        reason = " ".join(str(error).split())[:200]
        raise SystemExit(f"{args.model} doesn't fit this version of the code: {reason}\n"
                         "It was probably saved by an older or a different version of the network.") from error
    model.eval()
    print(f"{args.model} on {describe_device(device)}\n{describe_model(cfg)}")
    if args.input is not None:
        recording(model, cfg, device, args.input, args.output)
    else:
        live(model, cfg, device, args.microphone, args.speakers, args.send_to, args.latency)


if __name__ == "__main__":
    main()
