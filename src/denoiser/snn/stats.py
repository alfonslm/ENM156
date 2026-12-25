"""
What the denoiser costs to run, counted in operations per frame, and a rough
energy estimate from them. Nothing is measured: the counts come from the
settings and layer sizes and, for a spiking network, from how many spikes it
actually sent. Every model type (mlp, tcn, snn) is counted the same way.

The whole pipeline is counted, in parts that are reported separately:

  network          the model itself (macs_per_frame, or the spikes a
                   CostMeter counted)
  STFT & features  everything around the network (pipeline_ops): the STFT
                   of the input, the features the model gets, applying its
                   output to the noisy spectrum, the inverse STFT; or the
                   learned filterbank's encoder and decoder in its place
  extra terms      anything a caller passes to CostMeter.cost(terms=...)

Operation types and their energy, in pJ per operation (ENERGY_PJ; override
them in the [energy] section of config.toml):

  mac            one multiply-accumulate of the network: a weight times a
                 value, added up. A conventional layer does one per weight
                 per frame.
  synop          one synaptic operation: a spike arriving at a weight, which
                 is just added (no multiply). Only happens when a neuron spikes.
  neuron_update  one update of a spiking neuron's state in one time step
                 (its leak: a multiply, and the incoming current added).
                 Counted for every neuron of the spiking layers and of the
                 readout layer, every time step. A conventional network's
                 activations are not counted.
  bias add       a bias added on its own, at the synop energy (an addition).
                 A bias that starts a sum of MACs is free, as one more MAC
                 would be: a conventional network's biases and the first
                 spiking layer's (fed by the input frame) are not counted.
                 Layers fed by spikes have no such sum: their bias is added
                 to each neuron every time step, also when no spike arrives
                 (as on neuromorphic chips such as Loihi 2). The readout's
                 output bias is added once per frame. Batch normalisation
                 folds into the bias when deployed, so it costs nothing more.
                 Biases are not counted as memory reads.
  fft_mac        one real multiply-add of the signal processing around the
                 network: the FFTs, windows, features, applying the output.
                 Other elementary operations there (sqrt, log1p, pow, tanh,
                 a division) count as one each, which flatters them.
  memory_bit     one bit read from memory: each weight a MAC or a spike's
                 synop uses is read once, as a 32-bit float. 0 by default,
                 so memory is left out unless you set it.

The defaults are the usual estimate for 45 nm chips (Horowitz 2014, 32-bit
float: 3.7 pJ multiply + 0.9 pJ add = 4.6 pJ per multiply-add, 0.9 pJ per
add). They are a convention for comparing networks with each other, not a
measurement of any hardware.
"""
import math
from collections.abc import Callable, Mapping
from typing import Any

import torch.nn as nn

from ..pipeline import filterbank, hop, is_complex, mag_input, n_freq
from .nets import SpikingModel

ENERGY_PJ = {"mac": 4.6, "synop": 0.9, "neuron_update": 4.6, "fft_mac": 4.6, "memory_bit": 0.0}
WEIGHT_BITS = 32  # a 32-bit float weight, as the energy figures assume

Config = Mapping[str, Any]  # the merged settings, as denoiser.config reads them
# fn(model, cfg, per_frame_spikes) -> {"ops": per frame, "pj": per frame}, or None to leave it out
CostTerm = Callable[[nn.Module, Config, list[float] | None], dict[str, float] | None]


def energy_table(cfg: Config | None = None) -> dict[str, float]:
    """pJ per operation type: ENERGY_PJ, with cfg's [energy] settings in place of the
    defaults. config.py has already checked them (SETTINGS["energy"])."""
    return {**ENERGY_PJ, **(cfg.get("energy", {}) if cfg else {})}


def macs_per_frame(model: nn.Module) -> int:
    """MACs of a conventional network per frame: one per weight of its
    linear and convolution layers (normalisation and activations left out)."""
    return sum(m.weight.numel() for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv1d)))


def fan_out(model: SpikingModel) -> list[int]:
    """For each spiking layer of a LIFNet: the weights one spike arrives at."""
    targets = [*model.hidden[1:], model.n_out]
    own = model.hidden if model.recurrent is not None else [0] * len(model.hidden)
    return [t + o for t, o in zip(targets, own)]


def fft_ops(n: int) -> float:
    """Real multiply-adds of one real FFT (or inverse real FFT) of n points,
    counted as n * log2(n): a radix-2 complex FFT has (n / 2) * log2(n)
    butterflies of 4 real multiply-adds each (2 n log2 n), and a real input
    halves that (a complex FFT of n / 2 points plus a twiddle pass). The
    same formula is used when n is not a power of two (e.g. a long window of
    1280 points), where an FFT really costs somewhat more."""
    return n * math.log2(n) if n > 1 else 0.0


def pipeline_ops(cfg: Config) -> dict[str, float]:
    """Operations per frame outside the network, in fft_mac units:
    {"analysis", "features", "output", "synthesis"}. With N = stft.n_fft,
    F = N // 2 + 1 bins and a long window of L = N * stft.long_factor:

      analysis   window N + real FFT of N (fft_ops); with a long window also
                 L + real FFT of L
      features   |X| = sqrt(re^2 + im^2): 3 per bin; log1p: 1 per bin if the
                 model gets the log magnitude; complex_mask: compression,
                 |X| ** (compress - 1) times re and im, 3 per bin; long window:
                 power 2 and pooling 1 per long bin, then sqrt, scale and
                 log1p 3 per bin
      output     magnitude: expm1, gain = estimate / |X|, times re and im:
                 4 per bin; mask: the gain times re and im: 2 per bin;
                 complex_mask: the complex multiply 4, decompression 6
                 (|Y| 3, pow, times re and im) and, with mask_bound, the
                 soft limit 8 (|m| 3, tanh, divide, scale, times re and im)
      synthesis  inverse real FFT of N, window N, overlap-add N additions,
                 normalisation by the window overlap: hop multiplies

    With model.filterbank the learned filterbank replaces the STFT: its
    encoder and decoder count one multiply-add per weight per frame
    (filters * kernel each), plus relu 1, compression 2 (sign * |z| ** c)
    and the mask 1 per filter, and kernel additions of overlap-add."""
    bank = filterbank(cfg)
    if bank is not None:
        filters, kernel = bank.enc.out_channels, bank.kernel
        return {"analysis": filters * kernel + (filters if bank.relu else 0),
                "features": 2 * filters,
                "output": filters,
                "synthesis": filters * kernel + kernel}
    stft, model = cfg["stft"], cfg["model"]
    n, factor, bins = stft["n_fft"], stft["long_factor"], n_freq(cfg)
    analysis = n + fft_ops(n)
    features = 3 * bins
    if not is_complex(cfg) or mag_input(cfg):
        features += bins  # log1p
    if is_complex(cfg):
        features += 3 * bins
    if factor:
        long_n = n * factor
        analysis += long_n + fft_ops(long_n)
        features += 3 * (long_n // 2 + 1) + 3 * bins
    output = {"magnitude": 4 * bins, "mask": 2 * bins}.get(model["output"])
    if output is None:  # complex_mask
        output = (4 + 6 + (8 if model["mask_bound"] else 0)) * bins
    synthesis = fft_ops(n) + 2 * n + stft["hop"]
    return {"analysis": analysis, "features": features, "output": output, "synthesis": synthesis}


class CostMeter:
    """Adds up the spikes of every forward pass of a spiking model, so the
    cost is that of the clips it actually ran on. For other models there is
    nothing to add up: their cost per frame is fixed."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.frames: int = 0
        self.spikes: list[float] | None = None

    def add(self) -> None:
        """Call after each forward pass."""
        stats = getattr(self.model, "stats", None)
        if stats is None:
            return
        self.frames += stats["frames"]
        self.spikes = [a + b for a, b in zip(self.spikes or [0] * len(stats["spikes"]), stats["spikes"])]

    def network_ops(self) -> dict[str, Any]:
        """The network's operations per frame: {"macs", "neuron_updates",
        "synops", "bias_adds", "weights_read", "rates" (spikes per neuron per time step,
        per layer), "per_frame_spikes" (per layer; None if not spiking)}."""
        model = self.model
        if not isinstance(model, SpikingModel):
            macs = macs_per_frame(model)
            return {"macs": macs, "neuron_updates": 0, "synops": 0, "bias_adds": 0, "weights_read": macs,
                    "rates": [], "per_frame_spikes": None}
        if not self.frames:
            raise ValueError("no forward pass to count spikes from yet")
        per_frame = [s / self.frames for s in self.spikes]
        steps = model.steps_per_frame
        # analog input into the first layer (its weights that aren't pruned), once per frame
        macs = int(model.input_mask.sum())
        # every neuron's state, of the spiking layers and the readout, once per time step
        neuron_updates = steps * (sum(model.hidden) + model.n_out)
        spike_synops = sum(s * f for s, f in zip(per_frame, fan_out(model)))
        synops = spike_synops
        if model.skip:  # the current passed on to the next layer: one addition per neuron and time step
            synops += steps * sum(h for i, h in enumerate(model.hidden) if model.has_skip(i))
        # biases: the layers fed by spikes add theirs every time step, spike or not (batch norm folds
        # into it when deployed), the readout's output bias once per frame; the first layer's starts
        # its sum of MACs, which is free (as for conventional networks)
        bias_adds = model.n_out + steps * sum(h for h, layer in zip(model.hidden[1:], model.inputs[1:])
                                              if layer.bias is not None)
        return {"macs": macs, "neuron_updates": neuron_updates, "synops": synops, "bias_adds": bias_adds,
                "weights_read": macs + spike_synops,
                "rates": [s / (h * steps) for s, h in zip(per_frame, model.hidden)],
                "per_frame_spikes": per_frame}

    def cost(self, cfg: Config | None = None, terms: Mapping[str, CostTerm] | None = None) -> dict[str, Any]:
        """Per frame: the network's operations (network_ops) and
          memory_bits  bits of weights the network reads
          network_pj   the network's energy estimate
          pipeline     {"ops", "pj", "parts": pipeline_ops(cfg)}: STFT & features
          terms        {name: {"ops", "pj"}}: the extra cost terms
          pj           the total energy estimate
        cfg: the model's settings, which also give the [energy] table.
        Without them only the network is counted, at the default energies.
        terms: {name: fn} of extra cost terms (CostTerm), counted only with cfg."""
        # terms is for experimenting: try a cost term locally, from your own script, without
        # editing or pushing this file. Its own [energy] keys need --unchecked-settings. A term
        # worth keeping belongs in network_ops or pipeline_ops, with its settings in SETTINGS.
        ops = self.network_ops()
        pj = energy_table(cfg)
        bits = ops["weights_read"] * WEIGHT_BITS
        network_pj = (ops["macs"] * pj["mac"] + ops["neuron_updates"] * pj["neuron_update"]
                      + (ops["synops"] + ops["bias_adds"]) * pj["synop"] + bits * pj["memory_bit"])
        pipeline, counted = None, {}
        if cfg is not None:
            parts = pipeline_ops(cfg)
            total_ops = sum(parts.values())
            pipeline = {"ops": total_ops, "pj": total_ops * pj["fft_mac"], "parts": parts}
            for name, fn in (terms or {}).items():
                if (term := fn(self.model, cfg, ops["per_frame_spikes"])) is not None:
                    counted[name] = {"ops": term["ops"], "pj": term["pj"]}
        total = network_pj + (pipeline["pj"] if pipeline else 0) + sum(t["pj"] for t in counted.values())
        return {**ops, "memory_bits": bits, "network_pj": network_pj, "pipeline": pipeline,
                "terms": counted, "pj": total}


def frames_per_second(cfg: Config) -> float:
    """Frames the model runs per second: one per hop, which is the learned
    filterbank's stride when model.filterbank is set, else stft.hop."""
    return cfg["data"]["sample_rate"] / hop(cfg)


def describe_cost(cost: Mapping[str, Any], cfg: Config) -> str:
    """The network's line: operations and estimated power when run live."""
    fps = frames_per_second(cfg)
    text = f"{cost['macs'] * fps / 1e6:.1f} M MACs/s"
    if cost["neuron_updates"]:
        text += f" + {cost['neuron_updates'] * fps / 1e6:.2f} M neuron updates/s"
    if cost["rates"]:
        rates = ", ".join(f"{r:.3f}" for r in cost["rates"])
        text += f" + {cost['synops'] * fps / 1e6:.2f} M synops/s (spikes per neuron per step: {rates})"
    if cost["bias_adds"]:
        text += f" + {cost['bias_adds'] * fps / 1e6:.2f} M bias adds/s"
    return f"{text}; about {cost['network_pj'] * fps / 1e6:.0f} uW"


def cost_lines(cost: Mapping[str, Any], cfg: Config) -> list[tuple[str, str]]:
    """[(label, text)] of a cost: the network, the STFT & features, each
    extra term and the total, as operations and power when run live."""
    fps = frames_per_second(cfg)
    lines = [("network", describe_cost(cost, cfg))]
    if cost["pipeline"]:
        p = cost["pipeline"]
        parts = ", ".join(f"{k} {v * fps / 1e6:.2f}" for k, v in p["parts"].items())
        lines.append(("STFT & features", f"{p['ops'] * fps / 1e6:.2f} M ops/s ({parts}); "
                                         f"about {p['pj'] * fps / 1e6:.0f} uW"))
    for name, term in cost["terms"].items():
        lines.append((name, f"{term['ops'] * fps / 1e6:.2f} M ops/s; about {term['pj'] * fps / 1e6:.0f} uW"))
    lines.append(("total", f"about {cost['pj'] * fps / 1e6:.0f} uW (from operation counts at the [energy] "
                           "pJ per operation, 45 nm by default: a convention, not a measurement)"))
    return lines
