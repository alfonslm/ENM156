"""
Checks demos/web/session.py on small untrained models, without a sound card or a browser:
  - the resampler gives the same block by block as in one go, at page and model rates
    up and down, also with extra delay
  - voice, noise, noisy and both models' outputs line up with the microphone, for two
    models with a different n_fft, and each model's output is what denoising the noisy
    sound block by block gives
  - with models at 16 and 8 kHz on a 44.1 kHz page, a model that passes its input
    through comes out lined up with the noisy sound
  - the pJ per frame add up to CostMeter.cost() over the same frames, and the stats are JSON
  - each frame's energy parts add up to its pJ, for an SNN and a conventional model; with
    memory_bit set too
  - the neurons that spiked in each frame agree with its spike counts, with 1 and 2 time
    steps per frame; a conventional model has none
  - without noise there is no voice, noise or SNR; a new noise mix keeps everything lined up
  - a checkpoint that can't run live is refused with the reason; one that can't be loaded
    (a setting of the wrong type, weights that don't fit) with a ValueError, not SystemExit
  - a checkpoint saved before model.filterbank doesn't take the configured filterbank
  - a noise source that runs out is refused with both lengths; noise read as a column is flattened
  - with a loud voice and loud noise, noisy and what the model hears are clipped to [-1, 1]

  .venv/bin/python tests/test_demo_session.py
"""
import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demos" / "web"))
import live_demo  # noqa: E402
import session  # noqa: E402
from denoiser.config import load_config, merge  # noqa: E402
from denoiser.model import make_model, save_checkpoint  # noqa: E402
from denoiser.snn.stats import CostMeter  # noqa: E402
from denoiser.stream import StreamingDenoiser  # noqa: E402

CPU = torch.device("cpu")
SMALL = {
    "mlp": {"stft": {"n_fft": 128, "hop": 64, "long_factor": 4, "causal": True},
            "model": {"type": "mlp", "hidden": [16], "output": "complex_mask", "filterbank": ""}},
    "snn": {"stft": {"n_fft": 256, "hop": 128, "long_factor": 0, "causal": True},
            "model": {"type": "snn", "output": "mask", "filterbank": ""},
            "snn": {"hidden": [16], "recurrent": True}},
}
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


def small_model(kind: str, rate: int = 16000, causal: bool = True) -> tuple[torch.nn.Module, dict]:
    cfg = merge(copy.deepcopy(load_config()), copy.deepcopy(SMALL[kind]))
    cfg["stft"]["causal"] = causal
    cfg["data"]["sample_rate"] = rate
    torch.manual_seed(0)
    return make_model(cfg).eval(), cfg


def saved(tmp: Path, kind: str, rate: int = 16000, causal: bool = True) -> tuple[Path, torch.nn.Module, dict]:
    model, cfg = small_model(kind, rate, causal)
    path = tmp / f"{kind}-{rate}-{causal}.pt"
    save_checkpoint(model, cfg, path)
    return path, model, cfg


class Reader:
    """Noise from a fixed array, read(n) at a time."""

    def __init__(self, samples: np.ndarray) -> None:
        self.samples, self.at = samples, 0

    def read(self, n: int) -> np.ndarray:
        out = self.samples[self.at:self.at + n]
        self.at += n
        return out


class ColumnReader(Reader):
    """Reader, but as a mono column (n, 1), as soundfile.read(..., always_2d=True) gives."""

    def read(self, n: int) -> np.ndarray:
        return super().read(n)[:, None]


class PassThrough(StreamingDenoiser):
    """Runs the model, for its stats, but gives its input back, as late as its output would be."""

    def __init__(self, model: torch.nn.Module, cfg: dict, device: torch.device) -> None:
        super().__init__(model, cfg, device)
        self.queue = torch.zeros(self.latency - self.hop)

    def process(self, chunk: torch.Tensor) -> torch.Tensor:
        super().process(chunk)
        self.queue = torch.cat([self.queue, chunk])
        out, self.queue = self.queue[:self.hop], self.queue[self.hop:]
        return out


def run(s: session.Session, mic: np.ndarray, seed: int = 0) -> list[dict]:
    """mic through the session in blocks of random lengths."""
    rng = np.random.default_rng(seed)
    outs, at = [], 0
    while at < len(mic):
        n = int(rng.integers(1, 700))
        outs.append(s.process(mic[at:at + n]))
        at += n
    return outs


def joined(outs: list[dict], key: str, i: int | None = None) -> np.ndarray:
    return np.concatenate([o[key] if i is None else o[key][i] for o in outs])


def check_resampler() -> None:
    # several seeds: an output held back one block too long only shows with some block lengths
    for a, b, extra in [(44100, 16000, 0), (16000, 44100, 0), (44100, 8000, 0), (22050, 16000, 0),
                        (11025, 16000, 0), (16000, 44100, 100), (8000, 44100, 37)]:
        worst, same_length = 0.0, True
        for seed in range(4):
            rng = np.random.default_rng(seed)
            x = rng.standard_normal(20000)
            whole = session.Resampler(a, b, extra)(x)
            r, parts, at = session.Resampler(a, b, extra), [], 0
            while at < len(x):
                n = int(rng.integers(0, 500))
                parts.append(r(x[at:at + n]))
                at += n
            blocks = np.concatenate(parts)
            same_length &= len(blocks) == len(whole)
            if same_length:
                worst = max(worst, float(np.abs(blocks - whole).max()))
        check(same_length and worst < 1e-9,
              f"{a} -> {b} Hz (extra {extra}): block by block = in one go (largest difference {worst:.1e})")


def check_lined_up(tmp: Path) -> None:
    rng = np.random.default_rng(2)
    mic, noise = 0.3 * rng.standard_normal(16000), 0.1 * rng.standard_normal(16000)
    (a, model_a, cfg_a), (b, model_b, cfg_b) = saved(tmp, "mlp"), saved(tmp, "snn")
    s = session.Session([a, b], 16000, Reader(noise))
    outs = run(s, mic)
    d = s.delay
    voice, noise_out, noisy = joined(outs, "voice"), joined(outs, "noise"), joined(outs, "noisy")
    lag = lambda x: np.concatenate([np.zeros(d), x])[:len(mic)]  # noqa: E731
    heard = np.clip(mic + noise, -1, 1)
    check(len(voice) == len(mic) and np.allclose(voice, lag(mic), atol=1e-6)
          and np.allclose(noise_out, lag(noise), atol=1e-6) and np.allclose(noisy, lag(heard), atol=1e-6),
          f"voice, noise and noisy are the microphone and the noise, {d} samples later")
    for i, (model, cfg) in enumerate([(model_a, cfg_a), (model_b, cfg_b)]):
        expected, _ = live_demo.denoise_in_blocks(model, cfg, torch.from_numpy(heard).float(), CPU)
        got = joined(outs, "models", i)
        worst = np.abs(got - lag(expected.numpy())).max()
        check(len(got) == len(mic) and worst < 1e-4,
              f"{cfg['model']['type']} (n_fft {cfg['stft']['n_fft']}): its output lines up with the noisy sound "
              f"(largest difference {worst:.1e})")


def check_lined_up_resampled(tmp: Path) -> None:
    real = session.StreamingDenoiser
    session.StreamingDenoiser = PassThrough
    try:
        rate = 44100
        t = np.arange(2 * rate) / rate
        mic = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 2500 * t + 1)
        paths = [saved(tmp, "mlp", 16000)[0], saved(tmp, "snn", 8000)[0]]
        s = session.Session(paths, rate, None)
        outs = run(s, mic)
    finally:
        session.StreamingDenoiser = real
    noisy = joined(outs, "noisy")
    steady = slice(s.delay + rate // 10, len(mic))  # past the start, where the filters still fill up
    for i, model_rate in enumerate([16000, 8000]):
        got = joined(outs, "models", i)
        worst = np.abs(got[steady] - noisy[steady]).max()
        check(len(got) == len(mic) and worst < 5e-3,
              f"a pass-through model at {model_rate} Hz on a {rate} Hz page lines up with the noisy sound "
              f"(largest difference {worst:.1e})")
    check(all(o["voice"] is None and o["noise"] is None and o["stats"]["snr"] is None for o in outs),
          "without noise there is no voice, noise or SNR")


def check_energy(tmp: Path) -> None:
    rng = np.random.default_rng(3)
    mic = 0.3 * rng.standard_normal(8000)
    path, model, cfg = saved(tmp, "snn")
    outs = run(session.Session([path], 16000, None), mic)
    stats = [o["stats"]["models"][0] for o in outs]
    frames = sum(st["frames"] for st in stats)
    pj = sum(sum(st["pj"]) for st in stats)

    denoiser, meter = StreamingDenoiser(model, cfg, CPU), CostMeter(model)
    hop = cfg["stft"]["hop"]
    for block in torch.from_numpy(np.clip(mic, -1, 1)[:frames * hop]).float().split(hop):
        denoiser.process(block)
        meter.add()
    expected = meter.cost(cfg)["pj"] * meter.frames
    check(frames == len(mic) // hop and abs(pj - expected) < 1e-6 * expected,
          f"the pJ of {frames} frames add up to CostMeter.cost() over them ({pj:.4g} vs {expected:.4g})")
    check(all(len(st["pj"]) == len(st["spikes"]) == st["frames"] for st in stats)
          and all((st["load"] is None) == (st["frames"] == 0) for st in stats),
          "every frame has its pJ and spikes, and a block with frames its load")
    try:
        json.dumps([o["stats"] for o in outs], allow_nan=False)
        check(True, "the stats are plain JSON")
    except (TypeError, ValueError) as error:
        check(False, f"the stats are plain JSON: {error}")


def check_new_noise(tmp: Path) -> None:
    rng = np.random.default_rng(4)
    mic, noise = 0.3 * rng.standard_normal(6000), 0.1 * rng.standard_normal(6000)
    s = session.Session([saved(tmp, "mlp")[0]], 16000, None)
    before = s.process(mic[:3000])
    s.set_noise(Reader(noise))
    after = s.process(mic[3000:])
    lag = np.concatenate([np.zeros(s.delay), mic])
    voice_ok = np.allclose(after["voice"], lag[3000:6000], atol=1e-6)
    sum_ok = np.allclose(after["noisy"], np.clip(after["voice"] + after["noise"], -1, 1), atol=1e-6)
    check(before["voice"] is None and voice_ok and sum_ok and after["stats"]["snr"] is not None,
          "a new noise mix: voice still lines up, noisy is voice + noise (clipped), and there is an SNR")


def check_refused(tmp: Path) -> None:
    path = saved(tmp, "mlp", causal=False)[0]
    try:
        session.Session([path], 16000, None)
        check(False, "a checkpoint with stft.causal = false is refused")
    except ValueError as error:
        check("stft.causal = false" in str(error), f"a checkpoint that can't run live is refused: {error}")


def edited(tmp: Path, name: str, edit) -> Path:
    """A small MLP checkpoint whose stored config `edit` changed."""
    path = saved(tmp, "mlp")[0]
    checkpoint = torch.load(path, weights_only=True)
    edit(checkpoint["config"])
    out = tmp / f"{name}.pt"
    torch.save(checkpoint, out)
    return out


def check_unloadable(tmp: Path) -> None:
    for name, edit, what in [
            ("wrong-kind", lambda c: c["stft"].update(hop="64"), "a setting of the wrong type"),
            ("wrong-shape", lambda c: c["model"].update(hidden=[32]), "weights that don't fit the network")]:
        path = edited(tmp, name, edit)
        try:
            session.Session([path], 16000, None)
            check(False, f"a checkpoint with {what} is refused")
        except ValueError as error:
            check("can't be loaded" in str(error), f"a checkpoint with {what} is refused with a ValueError")
        except BaseException as error:  # noqa: BLE001 - SystemExit is what this guards against
            check(False, f"a checkpoint with {what} is refused with a ValueError, not {type(error).__name__}")


def check_old_without_filterbank(tmp: Path) -> None:
    path = edited(tmp, "no-filterbank", lambda c: c["model"].pop("filterbank"))
    configured = session.load_config
    def with_filterbank() -> dict:
        cfg = configured()
        cfg["model"]["filterbank"] = "runs/filterbank/filterbank.pt"
        return cfg
    session.load_config = with_filterbank
    try:
        s = session.Session([path], 16000, None)
        check(not s.models[0].cfg["model"]["filterbank"],
              "a checkpoint saved before model.filterbank runs without the configured filterbank")
    except ValueError as error:
        check(False, f"a checkpoint saved before model.filterbank runs live: {error}")
    finally:
        session.load_config = configured


def check_noise_runs_out(tmp: Path) -> None:
    s = session.Session([saved(tmp, "mlp")[0]], 16000, Reader(np.zeros(1000)))
    s.process(np.zeros(600))
    try:
        s.process(np.zeros(600))
        check(False, "a noise source that runs out is refused")
    except ValueError as error:
        check("400" in str(error) and "600" in str(error), f"a noise source that runs out is refused: {error}")


def check_column_noise(tmp: Path) -> None:
    rng = np.random.default_rng(5)
    mic, noise = 0.1 * rng.standard_normal(4000), 0.05 * rng.standard_normal(4000)
    s = session.Session([saved(tmp, "mlp")[0]], 16000, ColumnReader(noise))
    outs = run(s, mic)
    lag = lambda x: np.concatenate([np.zeros(s.delay), x])[:len(mic)]  # noqa: E731
    check(np.allclose(joined(outs, "noise"), lag(noise), atol=1e-6)
          and np.allclose(joined(outs, "noisy"), lag(mic + noise), atol=1e-6)
          and len(joined(outs, "models", 0)) == len(mic),
          "noise read as a mono column (n, 1) is flattened like the microphone")


def check_clipped(tmp: Path) -> None:
    t = np.arange(16000) / 16000
    mic, noise = 0.9 * np.sin(2 * np.pi * 220 * t), 0.9 * np.sin(2 * np.pi * 350 * t + 1)
    path, model, cfg = saved(tmp, "mlp")
    s = session.Session([path], 16000, Reader(noise))
    outs = run(s, mic)
    lag = lambda x: np.concatenate([np.zeros(s.delay), x])[:len(mic)]  # noqa: E731
    heard = np.clip(mic + noise, -1, 1)
    noisy = joined(outs, "noisy")
    check(np.abs(mic + noise).max() > 1.5 and np.abs(noisy).max() <= 1
          and np.allclose(noisy, lag(heard), atol=1e-6)
          and np.allclose(joined(outs, "voice"), lag(mic), atol=1e-6)
          and np.allclose(joined(outs, "noise"), lag(noise), atol=1e-6),
          "a loud voice and loud noise: noisy is clipped to [-1, 1], voice and noise aren't")
    expected, _ = live_demo.denoise_in_blocks(model, cfg, torch.from_numpy(heard).float(), CPU)
    worst = np.abs(joined(outs, "models", 0) - lag(expected.numpy())).max()
    check(worst < 1e-4, f"the model hears the clipped sound (largest difference {worst:.1e})")


def check_energy_parts(tmp: Path) -> None:
    rng = np.random.default_rng(4)
    mic = 0.3 * rng.standard_normal(4000)
    for kind in ("snn", "mlp"):
        path, _, _ = saved(tmp, kind)
        stats = [o["stats"]["models"][0] for o in run(session.Session([path], 16000, None), mic)]
        frames = [(pj, parts) for st in stats for pj, parts in zip(st["pj"], st["parts"], strict=True)]
        check(len(frames) > 0 and all(set(parts) == {"first_layer", "spikes", "neuron_updates", "stft"}
                                      and abs(sum(parts.values()) - pj) < 1e-9 * pj for pj, parts in frames),
              f"{kind}: every frame's energy parts add up to its pJ")
        last = frames[-1][1]
        if kind == "snn":
            check(all(v > 0 for v in last.values()), f"snn: every part costs something: {last}")
        else:
            check(last["first_layer"] > 0 and last["spikes"] == last["neuron_updates"] == 0 and last["stft"] > 0,
                  f"mlp: its MACs go to first_layer, and it has no spikes or neuron updates: {last}")

    model, cfg = small_model("snn")
    cfg["energy"] = {**cfg.get("energy", {}), "memory_bit": 0.5}
    denoiser, meter = StreamingDenoiser(model, cfg, CPU), CostMeter(model)
    denoiser.process(torch.zeros(cfg["stft"]["hop"]))
    meter.add()
    cost = meter.cost(cfg)
    parts = session.energy_parts(cost, cfg)
    check(abs(sum(parts.values()) - cost["pj"]) < 1e-9 * cost["pj"], "with memory_bit set, the parts still add up")


def check_spiked(tmp: Path) -> None:
    mic = 0.5 * np.random.default_rng(5).standard_normal(4000)
    for steps in (1, 2):
        cfg = merge(copy.deepcopy(load_config()), copy.deepcopy(SMALL["snn"]))
        cfg["snn"]["steps_per_frame"], cfg["data"]["sample_rate"] = steps, 16000
        torch.manual_seed(0)
        model = make_model(cfg).eval()
        with torch.no_grad():
            model.inputs[0].weight.mul_(20)  # an untrained first layer hardly spikes
        path = tmp / f"spiking-{steps}.pt"
        save_checkpoint(model, cfg, path)
        stats = [o["stats"]["models"][0] for o in run(session.Session([path], 16000, None), mic)]
        frames = [(counts, spiked) for st in stats for counts, spiked in zip(st["spikes"], st["spiked"], strict=True)]
        hidden = cfg["snn"]["hidden"]
        shaped = all(len(spiked) == len(hidden) and all(sorted(set(layer)) == layer and all(0 <= j < h for j in layer)
                                                        for layer, h in zip(spiked, hidden)) for _, spiked in frames)
        # a neuron spikes at most once per time step
        agree = all(len(layer) <= count <= steps * len(layer)
                    for counts, spiked in frames for count, layer in zip(counts, spiked))
        exact = steps > 1 or all(len(layer) == count
                                 for counts, spiked in frames for count, layer in zip(counts, spiked))
        check(len(frames) > 0 and shaped and agree and exact,
              f"{steps} step(s) per frame: each frame lists the neurons of each layer that spiked, "
              f"as many as its spike counts allow")
        check(sum(len(layer) for _, spiked in frames for layer in spiked) > 0, f"{steps} step(s): some neurons spiked")
    path, _, _ = saved(tmp, "mlp")
    stats = run(session.Session([path], 16000, None), mic[:1000])
    check(all(o["stats"]["models"][0]["spiked"] is None for o in stats), "a conventional model has no spiked")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        check_resampler()
        check_lined_up(Path(tmp))
        check_lined_up_resampled(Path(tmp))
        check_energy(Path(tmp))
        check_energy_parts(Path(tmp))
        check_spiked(Path(tmp))
        check_new_noise(Path(tmp))
        check_refused(Path(tmp))
        check_unloadable(Path(tmp))
        check_old_without_filterbank(Path(tmp))
        check_noise_runs_out(Path(tmp))
        check_column_noise(Path(tmp))
        check_clipped(Path(tmp))
    if failures:
        print(f"\n{len(failures)} failed")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
