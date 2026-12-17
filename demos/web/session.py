"""
One demo session per open page: microphone blocks in, everything the page plays
and draws out. Needs src/ on sys.path.

  session = Session(["a.pt", "b.pt"], 48000, noise)  # noise: anything with read(n), or None
  out = session.process(block)  # mic samples at 48 kHz, any length
  out["voice"], out["noise"], out["noisy"], out["models"], out["stats"]
  session.set_noise(other)

Each model hears the noisy sound (mic + noise, clipped to [-1, 1] as a
microphone's converter would) at its own sample rate, in blocks of its
stft.hop, through StreamingDenoiser. Every stream comes out delayed by
`session.delay` samples, so they all line up. Without noise the mic is the noisy
input, and voice, noise and the SNR are None.

out["stats"] holds plain numbers and lists, ready for JSON:
  snr     dB of voice over noise in this block, None without noise or when either is silent
  models  per model, in the order given:
    frames  frames the model ran in this block (0 while a hop is still filling)
    pj      estimated pJ of each of those frames (CostMeter.cost, with the STFT & features)
    parts   what each frame's pJ goes to, adding up to it (energy_parts)
    spikes  spikes of each layer in each of those frames, None for a non-spiking model
    spiked  the neurons of each layer that spiked in each of those frames (indices, in any of
            the frame's time steps), None for a non-spiking model and for snn.spiking = false
    load    share of real time the model needed for them (Timing.load), None without frames
"""
import copy
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from scipy.signal import firwin

from denoiser.config import load_config, merge
from denoiser.model import load_checkpoint, stored_defaults
from denoiser.snn.nets import SpikingModel
from denoiser.snn.neurons import LIF
from denoiser.snn.stats import WEIGHT_BITS, CostMeter, energy_table
from denoiser.stream import StreamingDenoiser
from live_demo import BlockTimer, for_small_blocks, why_not_live

CPU = torch.device("cpu")


class Noise(Protocol):
    def read(self, n: int) -> Any:
        """The next n noise samples at the page's sample rate, flat or as a column (n, 1):
        exactly n, or process() raises ValueError."""


class Resampler:
    """Polyphase FIR resampling block by block, with its state kept between blocks
    (the samples before the first block are silence). Output sample k stands for
    input time k / to_rate - `delay` / to_rate. `extra` adds that many steps at the
    common rate (from_rate * up) to the delay."""

    def __init__(self, from_rate: int, to_rate: int, extra: int = 0) -> None:
        g = math.gcd(from_rate, to_rate)
        self.up, self.down = to_rate // g, from_rate // g
        half = 10 * max(self.up, self.down)  # as scipy.signal.resample_poly
        taps = firwin(2 * half + 1, 1 / max(self.up, self.down), window=("kaiser", 5.0)) * self.up
        taps = np.concatenate([np.zeros(extra), taps])
        self.steps = half + extra  # delay at the common rate
        n = -(-len(taps) // self.up)  # taps per phase
        self.phases = np.pad(taps, (0, n * self.up - len(taps))).reshape(n, self.up).T  # [p, j] = taps[p + j * up]
        self.history = np.zeros(n - 1)
        self.consumed = self.produced = 0

    @property
    def delay(self) -> float:
        """In output samples."""
        return self.steps / self.down

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n = self.phases.shape[1]
        buf = np.concatenate([self.history, x])
        total = self.consumed + len(x)
        # outputs whose last input has arrived: k * down < total * up. Holding back one more would
        # leave its oldest tap pointing past the history kept for the next block
        end = (total * self.up - 1) // self.down + 1
        t = np.arange(self.produced, end) * self.down
        i = t // self.up
        idx = (i - self.consumed + n - 1)[:, None] - np.arange(n)[None, :]
        y = (self.phases[t - i * self.up] * buf[idx]).sum(1)
        self.history = buf[len(buf) - (n - 1):]
        self.consumed, self.produced = total, max(end, self.produced)
        return y


class Delay:
    """A queue that starts with `samples` zeros: what goes in comes out that much later."""

    def __init__(self, samples: int) -> None:
        self.buf = np.zeros(samples)

    def __call__(self, x: np.ndarray, n: int) -> np.ndarray:
        """Puts x in, takes the oldest n out."""
        self.buf = np.concatenate([self.buf, x])
        if len(self.buf) < n:
            raise RuntimeError("a stream fell behind the session's delay")
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def energy_parts(cost: dict[str, Any], cfg: dict[str, Any]) -> dict[str, float]:
    """A frame's CostMeter.cost() in pJ, split up for the page's chart; they add up to cost["pj"]:
      first_layer     the MACs: an SNN's first layer, fed by the input frame; all of a conventional network
      spikes          the additions in the layers fed by spikes: synops, and the bias and skip additions
                      that come with them each time step
      neuron_updates  the spiking and readout neurons' state, each time step
      stft            the STFT & features around the network
    Weights read from memory (memory_bit, 0 by default) go to the MACs and synops that read them."""
    pj = energy_table(cfg)
    per_weight = WEIGHT_BITS * pj["memory_bit"]
    synop_weights = cost["weights_read"] - cost["macs"]
    return {"first_layer": cost["macs"] * (pj["mac"] + per_weight),
            "spikes": (cost["synops"] + cost["bias_adds"]) * pj["synop"] + synop_weights * per_weight,
            "neuron_updates": cost["neuron_updates"] * pj["neuron_update"],
            "stft": cost["pipeline"]["pj"]}


class ModelStream:
    """One checkpoint, run on the page's sound at its own rate."""

    def __init__(self, path: str | Path, cfg: dict[str, Any], sample_rate: int) -> None:
        # load_checkpoint stops with SystemExit on settings SETTINGS doesn't allow, and weights that
        # don't fit the network raise RuntimeError: both become the ValueError a server can show
        try:
            checkpoint = torch.load(path, map_location=CPU, weights_only=True)
            if "config" in checkpoint:  # checked before building: a missing filterbank file shouldn't hide the reason
                stored = stored_defaults(copy.deepcopy(checkpoint["config"]))
                stored.pop("data", None)
                if reason := why_not_live(merge(copy.deepcopy(cfg), stored)):
                    raise ValueError(f"{path} can't run live: {reason}")
            self.model, self.cfg = load_checkpoint(path, cfg, CPU, adopt_rate=True)
        except (SystemExit, RuntimeError) as error:
            raise ValueError(f"{path} can't be loaded: {error}") from error
        if reason := why_not_live(self.cfg):
            raise ValueError(f"{path} can't run live: {reason}")
        self.rate = self.cfg["data"]["sample_rate"]
        self.denoiser = StreamingDenoiser(self.model, self.cfg, CPU)
        self.hop = self.denoiser.hop
        self.waiting = np.zeros(0)  # model-rate samples short of a hop
        # process()'s first output stands for the silence before the start, where the overlap-add
        # isn't complete yet and an untrained model clicks: it is played as silence
        self.unheard = self.denoiser.latency - self.hop
        self.spiking = isinstance(self.model, SpikingModel)
        self.fixed_cost = None if self.spiking else CostMeter(self.model).cost(self.cfg)
        # Which neurons of each layer spiked in this frame, recorded at each LIF layer's step()
        layers = list(getattr(self.model, "neurons", [])) if self.spiking else []
        self.fired: list[torch.Tensor | None] | None = None
        if layers and all(isinstance(layer, LIF) for layer in layers):
            self.fired = [None] * len(layers)
            for i, layer in enumerate(layers):
                layer.step = self.recording(i, layer.step)

        # Delay from page input to page output, at the common rate of both resamplers
        # (page rate * up), made a whole number of page samples by the up resampler's extra steps
        self.down = self.up = None
        model_delay = self.denoiser.latency - self.hop  # of process()'s output behind its input
        if self.rate == sample_rate:
            self.delay = model_delay
        else:
            self.down = Resampler(sample_rate, self.rate)
            common = self.down.steps + model_delay * self.down.down + Resampler(self.rate, sample_rate).steps
            extra = -common % self.down.up
            self.up = Resampler(self.rate, sample_rate, extra)
            self.delay = (common + extra) // self.down.up
        # Most page samples taken in but not yet out: a hop filling up, plus a sample at each resampler
        self.behind = math.ceil(1 + (self.hop + 1) * sample_rate / self.rate)

    def recording(self, i: int, step: Any) -> Any:
        """Layer i's step(), also adding the neurons that spiked to self.fired[i]."""
        def recorded(current: torch.Tensor, v: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            s, v = step(current, v, *args, **kwargs)
            fired = s.detach().reshape(-1) > 0
            self.fired[i] = fired if self.fired[i] is None else self.fired[i] | fired
            return s, v
        return recorded

    def __call__(self, noisy: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Page-rate noisy samples -> the denoised page-rate samples that are ready, and stats."""
        x = self.down(noisy) if self.down else noisy
        self.waiting = np.concatenate([self.waiting, x])
        frames = len(self.waiting) // self.hop
        blocks, self.waiting = self.waiting[:frames * self.hop], self.waiting[frames * self.hop:]
        timer = BlockTimer(self.hop / self.rate)
        out, pj, parts, spikes, spiked = [], [], [], [], []
        for block in np.split(blocks, frames) if frames else []:
            out.append(timer.run(self.denoiser, torch.from_numpy(block).float()).numpy().astype(np.float64))
            if self.spiking:
                meter = CostMeter(self.model)
                meter.add()
                cost = meter.cost(self.cfg)
                spikes.append(meter.spikes)
            else:
                cost = self.fixed_cost
            pj.append(cost["pj"])
            parts.append(energy_parts(cost, self.cfg))
            if self.fired is not None:
                spiked.append([[] if f is None else f.nonzero().reshape(-1).tolist() for f in self.fired])
                self.fired = [None] * len(self.fired)
        y = np.concatenate(out) if out else np.zeros(0)
        silent = min(self.unheard, len(y))
        y[:silent], self.unheard = 0, self.unheard - silent
        if self.up:
            y = self.up(y)
        stats = {"frames": frames, "pj": pj, "parts": parts, "spikes": spikes if self.spiking else None,
                 "spiked": spiked if self.fired is not None else None,
                 "load": timer.timing().load if frames else None}
        return y, stats


class Session:
    def __init__(self, models: Sequence[str | Path], sample_rate: int, noise: Noise | None) -> None:
        """models: checkpoint paths; sample_rate: the page's; noise: anything with read(n), or None.
        Raises ValueError with the reason for a checkpoint that can't be loaded or can't run live,
        or for settings (config.toml, config.local.toml) that can't be loaded."""
        # Sets PyTorch's thread count for the whole process, not just this session: fine with one
        # session per process, but in a server with several it holds for all of them. Denormals are
        # flushed only in the calling thread, so process() should run in the thread that made the session.
        for_small_blocks(CPU)
        try:
            cfg = load_config()
        except SystemExit as error:
            raise ValueError(f"the settings can't be loaded: {error}") from error
        self.sample_rate = sample_rate
        self.noise = noise
        self.models = [ModelStream(path, copy.deepcopy(cfg), sample_rate) for path in models]
        # Samples every stream comes out behind the microphone
        self.delay = max([0, *(m.delay + m.behind for m in self.models)])
        self.voice_out, self.noise_out, self.noisy_out = Delay(self.delay), Delay(self.delay), Delay(self.delay)
        self.model_out = [Delay(self.delay - m.delay) for m in self.models]

    def set_noise(self, noise: Noise | None) -> None:
        """A new mix from the next block on; the models keep running."""
        self.noise = noise

    def process(self, block: Any) -> dict[str, Any]:
        """Mic samples at sample_rate, any length -> the streams, each as long, lined up, and stats."""
        voice = np.asarray(block, dtype=np.float64).reshape(-1)
        n = len(voice)
        noise = np.zeros(n) if self.noise is None else np.asarray(self.noise.read(n), dtype=np.float64).reshape(-1)
        if len(noise) != n:
            raise ValueError(f"the noise source's read({n}) gave {len(noise)} samples, not {n}")
        noisy = np.clip(voice + noise, -1, 1)
        outs, stats = [], []
        for model, delay in zip(self.models, self.model_out):
            y, s = model(noisy)
            outs.append(delay(y, n))
            stats.append(s)
        voice, noise, noisy = self.voice_out(voice, n), self.noise_out(noise, n), self.noisy_out(noisy, n)
        snr = None
        if self.noise is not None and (v := float(voice @ voice)) > 0 and (e := float(noise @ noise)) > 0:
            snr = 10 * math.log10(v / e)
        f32 = lambda a: a.astype(np.float32)  # noqa: E731
        return {"voice": None if self.noise is None else f32(voice),
                "noise": None if self.noise is None else f32(noise),
                "noisy": f32(noisy), "models": [f32(y) for y in outs],
                "stats": {"snr": snr, "models": stats}}
