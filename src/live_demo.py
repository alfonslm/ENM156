"""
Listen to a trained model: give it one checkpoint and it denoises the microphone
live, or a recording.

  .venv/bin/python src/live_demo.py runs/default/model.pt                    # microphone -> speakers
  .venv/bin/python src/live_demo.py runs/default/model.pt --input noisy.wav  # play noisy, then denoised
  .venv/bin/python src/live_demo.py runs/default/model.pt --input noisy.wav --output denoised.wav

The checkpoint holds the settings it was trained with, so nothing else has to be set.
Live, the audio goes through denoiser.stream.StreamingDenoiser in blocks of stft.hop
samples, the same way as offline, delayed by stft.n_fft samples plus the sound card's
own delay. While it runs, Enter switches between the denoised and the unprocessed
sound (delayed alike, so only the noise changes), and q + Enter stops.

A recording goes through the same blocks, which also measures whether the model keeps
up with real time on this machine. With --output nothing is played, so no sound card
is needed. A model that can't run live (trained with stft.causal = false, or on a
learned filterbank) still denoises a recording, as a whole.

The microphone and the speakers need the sounddevice package (see requirements.txt);
--input with --output works without it. The model runs on data.device
(--set data.device=cpu).
"""
import argparse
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

ReadBlock = Callable[[], torch.Tensor]  # the next stft.hop samples from the microphone
WriteBlock = Callable[[torch.Tensor], None]  # stft.hop samples to the speakers
REPORT_SECONDS = 2.0  # live: how often the load line is printed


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


def denoise_in_blocks(model: torch.nn.Module, cfg: dict[str, Any], wav: torch.Tensor,
                      device: torch.device) -> tuple[torch.Tensor, Timing]:
    """`wav` through StreamingDenoiser, as live, with the delay taken off again so the
    result lines up with `wav`. Also returns how long the blocks took."""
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


def import_sounddevice() -> ModuleType:
    try:
        import sounddevice
    except (ImportError, OSError) as error:  # OSError: the package is there, the PortAudio library isn't
        raise SystemExit(
            f"The microphone and the speakers need the sounddevice package ({error}).\n"
            "Install it with: .venv/bin/pip install sounddevice (on Linux also: sudo apt install libportaudio2)\n"
            "Without it, a recording can still be denoised to a file: --input noisy.wav --output denoised.wav"
        ) from error
    return sounddevice


class Switch:
    """What the listener asked for from the keyboard: Enter switches between the denoised
    and the unprocessed sound, q + Enter (or the end of the input) stops."""

    def __init__(self) -> None:
        self.denoised = True
        self.running = True

    def handle(self, line: str) -> None:
        if line.strip().lower() == "q":
            self.running = False
        else:
            self.denoised = not self.denoised
            print("  now playing: " + ("denoised" if self.denoised else "unprocessed"), flush=True)

    def listen(self) -> None:
        """Reads the keyboard in the background until the program ends."""
        def read_lines() -> None:
            for line in sys.stdin:
                self.handle(line)
            self.running = False
        threading.Thread(target=read_lines, daemon=True).start()


def run_live(denoiser: StreamingDenoiser, read_block: ReadBlock, write_block: WriteBlock, switch: Switch,
             sample_rate: int, max_blocks: int | None = None) -> Timing | None:
    """Microphone blocks through the model to the speakers until `switch` stops it (or after
    `max_blocks`). The model runs on every block, also while the unprocessed sound is played,
    so it has heard everything when the listener switches back. Returns the timing of the
    blocks, None if there were none."""
    hop = denoiser.hop
    delay = denoiser.latency - hop
    waiting = torch.zeros(delay)  # unprocessed samples, held back as long as the model holds its own
    timer = BlockTimer(hop / sample_rate)
    report_every = max(round(REPORT_SECONDS * sample_rate / hop), 1)
    while switch.running and (max_blocks is None or len(timer.times) < max_blocks):
        block = read_block()
        denoised = timer.run(denoiser, block)
        waiting = torch.cat([waiting, block])
        unprocessed, waiting = waiting[:hop], waiting[hop:]
        write_block(denoised if switch.denoised else unprocessed)
        if len(timer.times) % report_every == 0:
            print("  " + timer.timing(last=report_every).describe(), flush=True)
    return timer.timing() if timer.times else None


def live(model: torch.nn.Module, cfg: dict[str, Any], device: torch.device) -> None:
    reason = why_not_live(cfg)
    if reason is not None:
        raise SystemExit(f"This model can't run live: {reason}.\n"
                         "It can still denoise a recording: --input noisy.wav")
    sounddevice = import_sounddevice()
    hop, sample_rate = cfg["stft"]["hop"], cfg["data"]["sample_rate"]
    denoiser = StreamingDenoiser(model, cfg, device)
    try:
        stream = sounddevice.Stream(samplerate=sample_rate, blocksize=hop, channels=1, dtype="float32")
    except sounddevice.PortAudioError as error:
        raise SystemExit(f"Couldn't open the microphone and the speakers at {sample_rate} Hz: {error}") from error

    def read_block() -> torch.Tensor:
        samples, _ = stream.read(hop)  # (hop, 1)
        return torch.from_numpy(samples[:, 0].copy())

    def write_block(block: torch.Tensor) -> None:
        stream.write(block.clamp(-1, 1).numpy().reshape(-1, 1))

    switch = Switch()
    with stream:
        card_ms = 1000 * sum(stream.latency)
        print(f"Live: delay {1000 * denoiser.latency / sample_rate:.0f} ms from the model's frames "
              f"plus about {card_ms:.0f} ms from the sound card. Use headphones, or the speakers feed the microphone.\n"
              "Enter switches between denoised and unprocessed, q + Enter stops.", flush=True)
        switch.listen()
        try:
            timing = run_live(denoiser, read_block, write_block, switch, sample_rate)
        except KeyboardInterrupt:
            timing = None
    if timing is not None:
        print(f"Whole run: {timing.describe()}")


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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="a checkpoint (model.pt, best.pt, ...)")
    ap.add_argument("--input", type=Path, help="denoise this recording instead of the microphone")
    ap.add_argument("--output", type=Path, help="with --input: write the denoised recording here instead of playing")
    add_config_args(ap)
    args = ap.parse_args(argv)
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
        live(model, cfg, device)


if __name__ == "__main__":
    main()
