"""
Takes steady tones (mains hum, motors) out of a recording before the model
hears it (twomic.hum_filter). A frame of 8 ms is too short to tell a hum from
the voice next to it, but a hum can be predicted from sound that is long over,
and a voice can't: it has changed by then.

At RATE samples per second, TAPS weights predict microphone 0 from what it
heard AWAY to AWAY + TAPS samples ago, and follow the sound by recursive least
squares. Only the share of the prediction that proved right lately is
subtracted, none if it explains too little, so noise without tones and voices
stay as they are. Every microphone gets the same weights, which leaves the
arrival times between them alone.

It adds no delay: the resampling looks LATE samples ahead, and since the
prediction only needs older sound it is simply made that much earlier.
"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg.blas import dsymv, dsyr
from scipy.signal import firwin, resample_poly

VERSION = 1  # of the result; train.py keeps filtered recordings under this number
RATE = 2000  # Hz: tones up to about 900 Hz
AWAY = 200  # 100 ms
TAPS = 120  # another 60 ms
MEMORY = 0.9998  # weight of the sound a sample older: about 2.5 s count
LATE = 21  # 10.5 ms
STEP = 1e-3  # how freely the weights move at the start, and at most, against the sound's power: slowly, so that a
             # voice hardly turns them
LEVEL = np.exp(-1 / (2 * RATE))  # that power is the last 2 s'
PROOF = np.exp(-1 / (0.5 * RATE))  # the last 0.5 s decide how much is subtracted
ENOUGH = 0.1  # share of the sound a prediction must explain; all of it is used from ENOUGH + 0.1 on


def predict(low):
    """(mics, samples) at RATE -> the steady tones in it. Sample t needs only samples up to t - LATE."""
    mics, length = low.shape
    past = np.pad(low, ((0, 0), (AWAY + TAPS, 0)))[:, ::-1]  # newest first
    end = past.shape[1]
    out = np.zeros_like(low)
    weights, move = np.zeros((LATE + 1, TAPS)), np.asfortranarray(np.eye(TAPS) * 1e6)
    shares = np.zeros(LATE + 1)
    xy = yy = xx = ee = share = power = 0.0
    for t in range(length):
        start = end - (t + TAPS) - 1
        heard = past[:, start:start + TAPS]
        out[:, t] = heard @ weights[(t + 1) % (LATE + 1)]  # the weights of LATE samples ago
        x, y, ours = low[0, t], out[0, t], heard[0]
        out[:, t] *= shares[(t + 1) % (LATE + 1)]
        now = weights[t % (LATE + 1)]
        power = LEVEL * power + (1 - LEVEL) * x * x
        limit = TAPS * STEP / (power / (1 - LEVEL ** (t + 1)) + 1e-9)
        size = np.trace(move)
        move *= limit / size if size > limit else 1 / MEMORY  # at the limit there is nothing to forget for
        turned = dsymv(1.0, move, ours)
        size = MEMORY + ours @ turned
        move = dsyr(-1.0 / size, turned, a=move, overwrite_a=1)
        weights[(t + 1) % (LATE + 1)] = now + turned / size * (x - ours @ now)
        xy, yy, xx, ee = (PROOF * old + (1 - PROOF) * new for old, new in ((xy, x * y), (yy, y * y), (xx, x * x), (ee, (x - y) ** 2)))
        explained = (xx - ee) / (xx + 1e-12)
        right = min(max(xy / (yy + 1e-12), 0), 1) * min(max((explained - ENOUGH) / 0.1, 0), 1)
        share = PROOF * share + (1 - PROOF) * right
        shares[(t + 1) % (LATE + 1)] = share
    return out


def remove_hum(wavs, sr):
    """(mics, samples) -> the same without steady tones, float32."""
    if sr % RATE:
        raise SystemExit(f"twomic.hum_filter needs a data.sample_rate that is a multiple of {RATE}, got {sr}")
    times = sr // RATE
    window = firwin(2 * 10 * times + 1, 1 / times)
    low = resample_poly(np.asarray(wavs, dtype=float), 1, times, axis=1, window=window)
    hum = resample_poly(predict(low), times, 1, axis=1, window=window)[:, :wavs.shape[1]]
    return (wavs - hum).astype("float32")


def one_scene(job):
    noisy, sr = job
    return (remove_hum(noisy.T / 32768, sr).T * 32768).round().clip(-32768, 32767).astype("int16")


def filter_scenes(scenes, sr, file):
    """train.load_scenes()'s [(microphones (samples, mics), clean)] without hum in the first, about a second each.
    `file` keeps them for the next training on the same scenes."""
    shape = (len(scenes), *scenes[0][0].shape)
    if any(noisy.shape != shape[1:] for noisy, _ in scenes):
        raise SystemExit("twomic.hum_filter needs training scenes of the same length")
    if not file.exists():
        part = file.with_suffix(".part")
        kept = np.lib.format.open_memmap(part, mode="w+", dtype="int16", shape=shape)
        # One thread for each process: more only wait for each other on matrices this small, minutes for a scene on
        # a busy machine. BLAS reads the setting as it is loaded, so the processes must be new ones, not forks.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, wav in enumerate(pool.map(one_scene, ((noisy, sr) for noisy, _ in scenes), chunksize=8)):
                kept[i] = wav
                if i % 500 == 499:
                    print(f"  hum filter: {i + 1} of {len(scenes)} scenes", flush=True)
        kept.flush()
        part.rename(file)
    kept = np.load(file, mmap_mode="r")
    if kept.shape != shape:
        raise SystemExit(f"{file} is from other scenes; delete it")
    return [(noisy, clean) for noisy, (_, clean) in zip(kept, scenes)]
