"""
Checks the noise score on made-up sounds, that a scene's distinct sound ends up
in the target, and that the scores say what they should about perfect, untouched
and silent outputs. No dataset is needed.

  .venv/bin/python curriculum/tests/test_curriculum.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from curriculum.run import hours  # noqa: E402
from curriculum.get_sounds import coloured, distinct, event, hum  # noqa: E402
from curriculum.leftovers import EDGES, like  # noqa: E402
from curriculum.noisiness import background_ratio, noisiness  # noqa: E402
from curriculum.score import FLOOR, a_curve, kurtosis, score, spectrum  # noqa: E402
from curriculum.split import split  # noqa: E402
from twomic.scene import NoisePool, make_scene, scene_parts  # noqa: E402
from twomic.settings import load_settings  # noqa: E402

SR = 16000
rng = np.random.default_rng(0)


def clang(seconds=1.0):
    """Something metal hit once: tones that die out."""
    t = np.arange(round(seconds * SR)) / SR
    return sum(np.sin(2 * np.pi * f * t) * np.exp(-t * d) for f, d in ((700, 6), (1730, 8), (3110, 12))) / 3


def talk(seconds=4.0):
    """Tones that come and go like syllables, with longer pauses."""
    t = np.arange(round(seconds * SR)) / SR
    return 0.1 * sum(np.sin(2 * np.pi * f * t) for f in (200, 400, 1200, 2400)) * (np.sin(2 * np.pi * 1.5 * t) > 0.5)


def steady_noise_is_noise():
    return all(noisiness(coloured(5 * SR, slope, rng), SR) > 0.95 for slope in (0, 1, 2))


def clang_is_not():
    wav = 0.001 * rng.normal(size=5 * SR)
    wav[SR:2 * SR] += clang()
    return noisiness(wav, SR) < 0.1 and noisiness(100 * wav, SR) < 0.1


def turning_down_changes_no_ratio():
    wav = talk() + 0.02 * rng.normal(size=4 * SR)
    less = talk() + 0.002 * rng.normal(size=4 * SR)
    return (abs(background_ratio(wav, SR) - background_ratio(wav / 10, SR)) < 0.1
            and background_ratio(wav, SR) - background_ratio(less, SR) > 10)


def event_is_cut_out():
    wav = np.zeros(5 * SR)
    wav[2 * SR:3 * SR] = clang()
    return 0.2 * SR < len(event(wav)) <= 2.6 * SR and abs(event(wav)).max() > 0.5


def splash_is_split_off():
    t = np.arange(2 * SR) / SR
    knock = np.where(t < 0.0025, 3.0, 0.0)
    ring, splash = clang(2.0), 0.5 * rng.normal(size=2 * SR) * np.exp(-6 * t)
    ring, knock, splash = (np.pad(part, (SR // 4, 0)) for part in (ring, knock, splash))  # it doesn't start at once
    kept, rest = split(ring + knock + splash, SR)
    shares = np.linalg.lstsq(np.stack([ring, knock, splash], 1), kept, rcond=None)[0]
    return np.allclose(kept + rest, ring + knock + splash, atol=1e-5) and min(shares[:2]) > 0.7 and shares[2] < 0.4


def cuts_are_no_knocks():
    """Steady noise that starts and stops at once: hardly anything is kept, at its ends either. A real knock is."""
    noise = rng.normal(size=2 * SR)
    padded = np.concatenate([np.zeros(SR), noise, np.zeros(SR)])
    knock = np.concatenate([np.full(40, 20.0), np.zeros(SR)]) + 0.1 * rng.normal(size=SR + 40)
    ends = [part for kept in (split(noise, SR)[0], distinct(padded)[:, 0]) for part in (kept[:SR // 20], kept[-SR // 20:])]
    return max(part.std() for part in ends) < 0.2 and abs(split(knock, SR)[0][:40]).max() > 10


def leftovers_do_not_chirp():
    noise = rng.normal(size=4 * SR)
    before, after = (kurtosis(abs(spectrum(wav)) ** 2) for wav in (noise, split(noise, SR)[0]))
    return abs(np.log(after / before)) < 0.3 and split(noise, SR)[0].std() < 0.01 * noise.std()


def hum_is_noise():
    """A hum is taken out from under a clang, and a tone that starts and stops, like a horn, is kept."""
    for seed in range(5):
        steady = hum(3 * SR, np.random.default_rng(seed))
        if noisiness(steady, SR) < 0.9 or split(steady, SR)[0].std() > 0.03 * steady.std():
            return False
    horn = np.zeros(3 * SR)
    horn[SR:2 * SR] = np.sin(2 * np.pi * 500 * np.arange(SR) / SR)
    return split(horn, SR)[0].std() > 0.95 * horn.std()


def leftovers_are_where_they_were():
    """Noise made like leftovers in one band is mostly in that band."""
    left = np.full(len(EDGES) - 1, 1e-4)
    left[7] = 1.0  # 500 to 630 Hz
    power = abs(np.fft.rfft(like(left, 4 * SR, np.random.default_rng(0)))) ** 2
    f = np.fft.rfftfreq(4 * SR, 1 / SR)
    return power[(f > 400) & (f < 800)].sum() > 0.9 * power.sum()


def splash_is_noise_in_a_scene():
    cfg, pool = scene()
    ring, splash = clang(), 0.3 * rng.normal(size=SR)
    both = scene_parts(talk(), pool, cfg, np.random.default_rng(2), np.stack([ring, splash], 1))
    ring_only = scene_parts(talk(), pool, cfg, np.random.default_rng(2), ring)
    a, b = both[2] / abs(both[2]).max(), ring_only[2] / abs(ring_only[2]).max()
    return np.allclose(a, b) and ((both[0][:, 0] - both[1] - both[2]) ** 2).sum() > ((ring_only[0][:, 0] - ring_only[1]
                                                                                     - ring_only[2]) ** 2).sum()


def scene(**changes):
    cfg = load_settings()
    cfg["scene"].update(snr=[0, 0], **changes)
    pool = NoisePool({"white": coloured(20 * SR, 0, np.random.default_rng(1))})
    return cfg, pool


def target_holds_the_event():
    cfg, pool = scene()
    heard, voice, distinct, _ = scene_parts(talk(), pool, cfg, np.random.default_rng(2), clang())
    kept = make_scene(talk(), pool, cfg, np.random.default_rng(2), clang())[1]
    cfg["scene"]["keep_events"] = False
    same, dropped, _ = make_scene(talk(), pool, cfg, np.random.default_rng(2), clang())
    return (distinct.any() and np.allclose(kept, voice + distinct) and np.allclose(dropped, voice)
            and np.array_equal(same, heard))


def noise_alone_becomes_silence():
    cfg, pool = scene(noise_only_share=1.0)
    heard, target, _ = make_scene(talk(), pool, cfg, np.random.default_rng(2))
    return heard.any() and not target.any()


def event_alone_is_above_the_noise():
    cfg, pool = scene(noise_only_share=1.0, event_level_alone=[20, 20])
    cfg["scene"]["snr"] = [15, 15]  # so the voice that would have been there is louder than the noise
    heard, voice, distinct, _ = scene_parts(talk(), pool, cfg, np.random.default_rng(2), clang())
    loudest = (distinct[:len(distinct) // 1600 * 1600].reshape(-1, 1600) ** 2).mean(1).max()
    return not voice.any() and abs(10 * np.log10(loudest / ((heard[:, 0] - distinct) ** 2).mean()) - 20) < 1.5


def scores_make_sense():
    cfg, pool = scene()
    heard, voice, distinct, _ = scene_parts(talk(), pool, cfg, np.random.default_rng(2), clang())
    heard = heard[:, 0]
    untouched, perfect, no_event, silent = (score(heard, voice, distinct, out, SR) for out in (
        heard, voice + distinct, voice, np.zeros_like(voice)))
    curve = 10 * np.log10(a_curve([100, 1000, 4000]))  # the standard's table: -19.1, 0 and 1.0 dB
    return (np.allclose(curve, [-19.1, 0, 1.0], atol=0.1) and abs(untouched["noise_a"]) < 0.5 and perfect["noise_a"] == FLOOR
            and abs(untouched["noise"]) < 0.5 and abs(untouched["event"]) < 1 and untouched["steady"] == 0
            and perfect["noise"] == FLOOR and abs(perfect["event"]) < 0.1 and abs(perfect["voice"]) < 0.1
            and no_event["event"] > 15 and abs(no_event["voice"]) < 1
            and silent["voice"] == FLOOR and abs(silent["snr"]) < 0.1)


def earlier_hours_count_less():
    real, counted = hours([{"scenes": 900}, {"scenes": 900, "target": 2}, {"scenes": 1800, "target": 2}])  # 1, 1, 2 h
    return abs(real - 4) < 1e-9 and abs(counted - 3.25) < 1e-9


if __name__ == "__main__":
    checks = (steady_noise_is_noise, clang_is_not, turning_down_changes_no_ratio, event_is_cut_out, splash_is_split_off, cuts_are_no_knocks, leftovers_do_not_chirp, hum_is_noise, leftovers_are_where_they_were,
              splash_is_noise_in_a_scene,
              target_holds_the_event, noise_alone_becomes_silence, event_alone_is_above_the_noise, scores_make_sense, earlier_hours_count_less)
    results = {check.__name__: bool(check()) for check in checks}
    for name, ok in results.items():
        print(f"{'ok  ' if ok else 'FAIL'}  {name}")
    sys.exit(not all(results.values()))
