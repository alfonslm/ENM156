"""
twomic/target.py's processed voice for two ears: the compressor and de-esser
listen to the mean of both ears and turn both by the same amount, so the level
difference between them, which tells where the talker is, stays as it was.
"""
import numpy as np

from denoiser.make_mixtures import active_power
from twomic.target import BLOCK, band_split, follow


def processed(wavs, cfg):
    """(N, 2, samples) clean speech at both ears -> the same, compressed and
    de-essed, at the level it had."""
    t, sr = cfg["target"], cfg["data"]["sample_rate"]
    n = wavs.shape[-1]
    padded = np.pad(wavs, ((0, 0), (0, 0), (0, -n % BLOCK)))
    bands = band_split(padded.reshape(-1, padded.shape[-1]), t["edges"], sr).reshape(len(wavs), 2, -1, padded.shape[-1])
    ms = sr / 1000 / BLOCK
    power = (bands.reshape(*bands.shape[:3], -1, BLOCK) ** 2).mean((1, -1))  # of both ears
    level = follow(power, t["attack_ms"] * ms, t["release_ms"] * ms)
    over = np.maximum(0, level - np.array(t["thresholds"])[:, None])
    gain = -over * (1 - 1 / t["ratio"])
    sharp = np.maximum(0, level[:, -1] - level[:, -2] - t["deess_above"]) * (level[:, -1] > t["thresholds"][-1])
    gain[:, -1] -= sharp * (1 - 1 / t["deess_ratio"])
    centres = (np.arange(gain.shape[-1]) + 0.5) * BLOCK
    at = np.arange(bands.shape[-1])
    out = np.zeros_like(bands[:, :, 0])
    for i in range(len(wavs)):
        for b, g in enumerate(gain[i]):
            out[i] += bands[i, :, b] * 10 ** (np.interp(at, centres, g) / 20)
    out = out[..., :n]
    for i, wav in enumerate(wavs):
        if wav.any():
            had, has = (sum(active_power(ear, sr) for ear in ears if ear.any()) for ears in (wav, out[i]))
            out[i] *= np.sqrt(had / has)
            out[i] *= min(1.0, 0.99 / abs(out[i]).max())
    return out.astype("float32")
