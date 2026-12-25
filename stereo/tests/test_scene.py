"""
Checks the simulated head and scenes against what physics says: the known
arrival times around a sphere, the shadow at the far ear, no effect at low
frequencies, all-round noise, and that a scene has the parts and the
signal-to-noise ratio it was asked for. No dataset is needed.

  .venv/bin/python stereo/tests/test_scene.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from denoiser.make_mixtures import active_power  # noqa: E402
from stereo.head import C, FAR, N, all_round, microphones, spectra  # noqa: E402
from stereo.scene import all_round_noise, background, head_and_talker, make_scene, room_response  # noqa: E402
from stereo.settings import load_settings  # noqa: E402
from twomic.scene import NoisePool, on_sphere, room_response as open_air  # noqa: E402

SR, A = 16000, 0.0875
F = np.fft.rfftfreq(N, 1 / SR)


def low_sounds_pass():
    """Far below the head's size the head isn't there: level 1 everywhere, for a source far away."""
    s = spectra(np.cos(np.deg2rad([0, 60, 120, 180])), FAR, A, SR)
    return np.allclose(abs(s[:, 0]), 1, atol=2e-3)


def arrival_times():
    """Low sounds reach a point at angle t from the source 3/2 a/c cos(t) before the
    middle of the head (Kuhn 1977: twice the 1 of open air's a/c cos(t) plus the head's half)."""
    angles = np.deg2rad([0, 45, 90, 135, 180])
    s = spectra(np.cos(angles), FAR, A, SR)
    k = 2  # 125 Hz
    late = -np.angle(s[:, k]) / (2 * np.pi * F[k])
    return np.allclose(late, -1.5 * A / C * np.cos(angles), atol=8e-6)


def high_sounds_creep_around():
    """High sounds reach the shadow side along the surface: a/c (t - 90 deg) after the middle (Woodworth)."""
    angles = np.deg2rad([0, 110, 130])
    s = spectra(np.cos(angles), FAR, A, SR)
    band = (F > 4500) & (F < 7000)
    group = -np.diff(np.unwrap(np.angle(s[:, band]), axis=1), axis=1).mean(1) / (2 * np.pi * F[1])
    want = np.array([-A / C, *(A / C * (angles[1:] - np.pi / 2))])
    return np.allclose(group, want, atol=5e-5)


def shadow():
    """High sounds from the left: twice the pressure (+6 dB) facing it, and far less at the other ear. Low ones: no shadow."""
    near, far = 20 * np.log10(abs(spectra(np.cos(np.deg2rad([0, 150])), FAR, A, SR)))
    high, low = np.argmin(abs(F - 6000)), np.argmin(abs(F - 125))
    return abs(near[high] - 6) < 0.7 and near[high] - far[high] > 12 and abs(near[low] - far[low]) < 0.5


def close_talker():
    """A source close to one side is louder there even at low frequencies, unlike one far away."""
    near, far = (20 * np.log10(abs(spectra(np.array([1.0, -1.0]), d, A, SR)[:, 1])) for d in (0.3, FAR))
    return near[0] - near[1] > 4 and abs(far[0] - far[1]) < 0.3


def small_head_is_open_air():
    """With a head of 0.1 mm the room is twomic's own, which was checked by itself."""
    room, source, centre = np.array([5.0, 4.0, 2.6]), np.array([3.4, 2.9, 1.5]), np.array([2.0, 2.0, 1.3])
    ours = room_response(room, source, centre, np.array([[1.0, 0, 0]]), 1e-4, 0.3, SR, np.random.default_rng(0))[0, :900]
    theirs = open_air(room, source, centre[None], 0.3, SR, np.random.default_rng(0))[0, :900]
    a, b = np.fft.rfft(ours), np.fft.rfft(theirs)
    band = slice(10, int(900 * 6500 / SR))
    return np.linalg.norm((a - b)[band]) < 0.03 * np.linalg.norm(b[band])


def places():
    s = load_settings()["scene"]
    m = microphones(s) * s["head_radius"]
    apart = [np.linalg.norm(m[ear + n] - m[ear]) for ear in (0, 3) for n in range(3)]
    turned, talker_ok = [], True
    for seed in range(20):
        centre, mics, talker, angle = head_and_talker(np.array([6.0, 5.0, 2.6]), s, np.random.default_rng(seed))
        turned.append(np.allclose(mics @ mics.T, microphones(s) @ microphones(s).T))
        # a talker to the left is nearer to the left ear
        towards = mics @ (talker - centre)
        talker_ok &= (towards[0] > towards[3]) == (angle > 0) and 0.5 <= np.linalg.norm(talker - centre) <= 1.5
    return np.allclose(apart, s["places"] * 2) and np.isclose(np.degrees(np.arctan2(*(m[0] + m[1])[1::-1])), s["ear_angle"]) and all(turned) and talker_ok and m[0, 1] > 0 and m[0, 0] > m[1, 0]


def around_the_head():
    """Echo tail and background noise have the levels and likeness between the microphones that theory gives."""
    mics, rng = microphones(load_settings()["scene"]), np.random.default_rng(1)
    want = all_round(mics, A, SR)[:120]
    pool = NoisePool({"hiss": rng.normal(size=60 * SR)})
    ok = True
    for make, loudness in ((lambda: all_round_noise(mics, A, 2 * SR, SR, rng), 1),
                           (lambda: background(pool, "hiss", 2 * SR, mics, A, 24, SR, rng), 24)):
        got = 0
        for _ in range(30):
            spec = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(make(), N, axis=1)[:, ::N] * np.hanning(N))
            got = got + np.einsum("itf,jtf->fij", spec, spec.conj()) / spec.shape[1] / 30
        got = got[:120] / (np.hanning(N) ** 2).sum() / loudness
        ok &= abs(got - want)[3:].mean() < 0.08 and abs(got - want)[3:].max() < 0.45
    return ok


def scene_parts():
    """Three microphones per ear; clean is the talker at the two front ones; the rest there is noise at the asked SNR."""
    cfg = load_settings(["scene.self_noise_db=-120", "scene.snr=[3, 3]", "scene.clean_share=0.0"])
    rng, t = np.random.default_rng(5), np.arange(4 * SR) / SR
    speech = np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 1.5 * t) > 0)
    pool = NoisePool({"hiss": rng.normal(size=20 * SR)})
    ok = True
    for seed in range(4):
        noisy, clean, info = make_scene(speech, pool, cfg, np.random.default_rng(seed))
        again, _, _ = make_scene(speech, pool, cfg, np.random.default_rng(seed))
        noise = noisy[:, [0, 3]] - clean
        # the right microphone's own gain error is in both parts
        gain = 10 ** (np.array(info["mic_gain_db"].split(","), float)[[0, 3]] / 20)
        voice, rest = clean / gain, noise / gain
        snr = 10 * np.log10(np.mean([active_power(v, SR) for v in voice.T]) / (rest ** 2).mean())
        ok &= (noisy.shape == (4 * SR, 6) and clean.shape == (4 * SR, 2) and np.array_equal(noisy, again)
               and abs(snr - 3) < 0.1 and info["snr"] == 3 and abs(noisy).max() <= 1)
    quiet = make_scene(speech, pool, load_settings(["scene.clean_share=1.0"]), rng)[2]
    return ok and quiet["snr"] == 60


def talker_side():
    """No echoes or noise: a talker 45 degrees left is about 0.4 ms earlier and clearly louder in the high tones at the left ear."""
    cfg = load_settings(["scene.snr=[90, 90]", "scene.self_noise_db=-120", "scene.rt60=[0, 0]", "scene.mic_gain_db=0.0",
                         "scene.mic_phase_deg=0.0", "scene.talker_height=0.0"])
    rng, found = np.random.default_rng(2), []
    for _ in range(12):
        _, clean, info = make_scene(rng.normal(size=SR), NoisePool({"n": rng.normal(size=20 * SR)}), cfg, rng)
        spec = np.fft.rfft(clean, axis=0)
        f = np.fft.rfftfreq(SR, 1 / SR)
        lag = np.fft.irfft(spec[:, 1] * spec[:, 0].conj() * (f < 1500), 16 * SR)
        shift = (np.argmax(np.roll(lag, 16 * 32)[:16 * 64]) - 16 * 32) / (16 * SR)
        high = (f > 3000) & (f < 7000)
        level = 10 * np.log10((abs(spec[high]) ** 2).sum(0))
        found.append((info["talker_angle"], shift, level[0] - level[1]))
    angle, shift, level = np.array(found).T
    turn = np.sin(np.deg2rad(angle))
    # between the sphere's 2 a/c sin(t) (high) and 3 a/c sin(t) (low), for ears a little behind the middle
    slope = (shift @ turn) / (turn @ turn) / (A / C)
    return 1.9 < slope < 3.2 and np.corrcoef(level, turn)[0, 1] > 0.95 and (level @ turn) > 0


def bad_setting():
    try:
        load_settings(["stereo.conected=true"])
    except SystemExit as e:
        return "stereo.connected" in str(e)
    return False


CHECKS = {
    "head: low sounds pass": low_sounds_pass,
    "head: arrival times of low sounds": arrival_times,
    "head: arrival times of high sounds": high_sounds_creep_around,
    "head: shadow at the far side": shadow,
    "head: a close talker is louder at the near ear": close_talker,
    "room: a tiny head changes nothing": small_head_is_open_air,
    "places of the microphones and the talker": places,
    "noise and echo tail from all sides": around_the_head,
    "scene: parts, SNR, repeatable": scene_parts,
    "scene: a talker to one side": talker_side,
    "settings: misspelt ones refused": bad_setting,
}


def main():
    failed = False
    for name, check in CHECKS.items():
        ok = bool(check())
        failed |= not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
