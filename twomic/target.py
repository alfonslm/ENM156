"""
The clean speech a model is trained towards: as recorded, or made easier to
follow the way a voice is mastered, with a compressor per frequency band (the
quiet parts of speech come closer to the loud ones) and a de-esser (sharp s
sounds are turned down). Settings in [target].

The gains only follow the past, so a causal model can learn them, and the band
split shifts nothing in time.
"""
import numpy as np

from denoiser.make_mixtures import active_power

BLOCK = 16  # samples per gain value (1 ms)


def band_split(wavs, edges, sr):
    """(N, samples) -> (N, bands, samples) that add up to the input again.
    Neighbouring bands cross over within a third of an octave either way."""
    f = np.fft.rfftfreq(wavs.shape[-1], 1 / sr)
    octaves = np.log2(np.maximum(f, 1.0))
    above = [np.ones_like(f)] + [np.sin(np.pi / 2 * np.clip((octaves - np.log2(e)) * 1.5 + 0.5, 0, 1)) ** 2
                                 for e in edges] + [np.zeros_like(f)]
    weights = np.stack([low - high for low, high in zip(above, above[1:])])
    return np.fft.irfft(np.fft.rfft(wavs)[:, None] * weights, wavs.shape[-1])


def follow(power, attack, release):
    """The level of each block, (..., blocks): rises with the attack time and falls with the release time (blocks)."""
    up, down = np.exp(-1 / attack), np.exp(-1 / release)
    level, out = np.zeros(power.shape[:-1]), np.empty_like(power)
    for i in range(power.shape[-1]):
        now = power[..., i]
        keep = np.where(now > level, up, down)
        level = keep * level + (1 - keep) * now
        out[..., i] = level
    return 10 * np.log10(out + 1e-12)


def processed(wavs, cfg):
    """(N, samples) clean speech -> the same, compressed and de-essed, at the level it had."""
    t, sr = cfg["target"], cfg["data"]["sample_rate"]
    n = wavs.shape[-1]
    bands = band_split(np.pad(wavs, ((0, 0), (0, -n % BLOCK))), t["edges"], sr)
    ms = sr / 1000 / BLOCK
    power = (bands.reshape(*bands.shape[:2], -1, BLOCK) ** 2).mean(-1)
    level = follow(power, t["attack_ms"] * ms, t["release_ms"] * ms)
    over = np.maximum(0, level - np.array(t["thresholds"])[:, None])
    gain = -over * (1 - 1 / t["ratio"])
    # an s: the top band is loud next to the one below it
    sharp = np.maximum(0, level[:, -1] - level[:, -2] - t["deess_above"]) * (level[:, -1] > t["thresholds"][-1])
    gain[:, -1] -= sharp * (1 - 1 / t["deess_ratio"])
    centres = (np.arange(gain.shape[-1]) + 0.5) * BLOCK
    at = np.arange(bands.shape[-1])
    out = np.zeros_like(bands[:, 0])
    for i in range(len(wavs)):
        for band, g in zip(bands[i], gain[i]):
            out[i] += band * 10 ** (np.interp(at, centres, g) / 20)
    out = out[:, :n]
    for i, wav in enumerate(wavs):
        if wav.any():
            out[i] *= np.sqrt(active_power(wav, sr) / active_power(out[i], sr))
            out[i] *= min(1.0, 0.99 / abs(out[i]).max())
    return out.astype("float32")


def training_target(wavs, cfg):
    """What a list of clean float clips becomes for twomic.target."""
    if cfg["twomic"]["target"] == "clean":
        return wavs
    return [processed(wav[None], cfg)[0] for wav in wavs] if len({len(w) for w in wavs}) > 1 else [
        out for i in range(0, len(wavs), 64) for out in processed(np.stack(wavs[i:i + 64]), cfg)]
