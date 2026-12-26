"""
Checks the simulated two-microphone scenes against what physics says: arrival
times and levels of the direct sound and an echo, how fast a room dies out,
how alike all-round noise is at two microphones, and that a scene has the
signal-to-noise ratio it was asked for. No dataset is needed.

  .venv/bin/python twomic/tests/test_scene.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / part) for part in ("", "src")]
from denoiser.make_mixtures import active_power  # noqa: E402
from twomic.scene import C, NoisePool, coherent_noise, diffuse, from_first, make_scene, on_sphere, room_response  # noqa: E402
from twomic.settings import load_settings  # noqa: E402

SR = 16000
ROOM = np.array([5.0, 4.0, 2.6])


def phase_delay(a, b, freqs, n=8192):
    """Seconds b is later than a, at each frequency."""
    f = np.fft.rfftfreq(n, 1 / SR)
    cross = np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n))
    at = [np.argmin(abs(f - x)) for x in freqs]
    return -np.angle(cross[at]) / (2 * np.pi * f[at])


def direct_sound():
    """No echoes: 10.7 mm further away is 31 us later, and level falls with distance."""
    mics = np.array([[2.0, 2.0, 1.3], [2.0 - 0.0107, 2.0, 1.3]])
    source = np.array([3.0, 2.0, 1.3])
    h = room_response(ROOM, source, mics, 0, SR, np.random.default_rng(0))
    late = phase_delay(h[0], h[1], [500, 2000, 6000])
    far = room_response(ROOM, np.array([4.0, 2.0, 1.3]), mics, 0, SR, np.random.default_rng(0))
    ratio = np.sqrt((h[0] ** 2).sum() / (far[0] ** 2).sum())
    return np.allclose(late, 0.0107 / C, atol=1e-6) and abs(ratio - 2) < 0.03


def first_echo():
    """The floor's echo arrives when the mirrored talker below it says it should."""
    mics = np.array([[2.0, 2.0, 0.4], [1.9, 2.0, 0.4]])
    source = np.array([3.0, 2.0, 0.4])
    echo = room_response(ROOM, source, mics, 0.3, SR, np.random.default_rng(0))[0]
    direct = room_response(ROOM, source, mics, 0, SR, np.random.default_rng(0))[0]
    rest = echo[:400].copy()
    rest[:len(direct[:400])] -= direct[:400]
    lag = np.argmax(abs(rest)) - np.argmax(abs(direct))
    return abs(lag - (np.hypot(1.0, 0.8) - 1.0) / C * SR) <= 1


def decay_time():
    """Energy falls by 60 dB in about the asked time (measured from -5 to -25 dB)."""
    mics = np.array([[2.0, 2.0, 1.3], [1.99, 2.0, 1.3]])
    ok = True
    for rt60 in (0.2, 0.5):
        h = room_response(ROOM, np.array([3.4, 2.9, 1.5]), mics, rt60, SR, np.random.default_rng(3))[0]
        left = 10 * np.log10(np.cumsum(h[::-1] ** 2)[::-1] / (h ** 2).sum() + 1e-12)
        measured = 3 * (np.argmax(left < -25) - np.argmax(left < -5)) / SR
        ok &= abs(measured / rt60 - 1) < 0.3
    return ok


def coherence(pairs, freqs, n=512):
    window, sxy, sxx, syy = np.hanning(n), 0, 0, 0
    for a, b in pairs:
        A, B = (np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, n)[::n // 2] * window) for x in (a, b))
        sxy, sxx, syy = sxy + (A * B.conj()).sum(0), sxx + (abs(A) ** 2).sum(0), syy + (abs(B) ** 2).sum(0)
    at = [round(x * n / SR) for x in freqs]
    return (sxy / np.sqrt(sxx * syy)).real[at]


def all_round_noise():
    """Noise from every direction: coherence sin(x)/x with x = 2 pi f d / c, the
    textbook result for a diffuse field. 5 cm, where it drops well below 1."""
    rng = np.random.default_rng(1)
    pool = NoisePool({"hiss": rng.normal(size=60 * SR)})
    pairs = [diffuse(pool, "hiss", 2 * SR, np.array([[0, 0, 0], [-0.05, 0, 0]]), 24, SR, rng) for _ in range(30)]
    freqs = np.array([500, 1500, 3000, 5000])
    return np.allclose(coherence(pairs, freqs), np.sinc(2 * freqs * 0.05 / C), atol=0.1)


def noise_direction():
    """Background noise from one direction: from in front it reaches the second
    microphone later, as the talker does, from behind it earlier."""
    axis, ok = np.array([0.6, 0.8, 0]), True
    pool = NoisePool({"hiss": np.random.default_rng(1).normal(size=20 * SR)})
    for seed in range(4):
        towards = on_sphere(1, np.random.default_rng(seed))[0]
        a, b = diffuse(pool, "hiss", 8192, np.stack([0 * axis, -0.05 * axis]), 1, SR, np.random.default_rng(seed))
        ok &= np.allclose(phase_delay(a, b, [500, 1500]), 0.05 * (towards @ axis) / C, atol=1e-6)
    return ok


def scene_parts():
    """clean is the talker at microphone 0, and the rest of microphone 0 is noise at the asked SNR."""
    cfg = load_settings(["scene.self_noise_db=-120", "scene.snr=[3, 3]"])
    rng = np.random.default_rng(5)
    t = np.arange(4 * SR) / SR
    speech = np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 1.5 * t) > 0)
    pool = NoisePool({"hiss": rng.normal(size=20 * SR)})
    noisy, clean, info = make_scene(speech, pool, cfg, np.random.default_rng(7))
    again, _, _ = make_scene(speech, pool, cfg, np.random.default_rng(7))
    noise = noisy[:, 0] - clean
    snr = 10 * np.log10(active_power(clean, SR) / (noise ** 2).mean())
    return (noisy.shape == (4 * SR, 4) and clean.shape == (4 * SR,) and np.array_equal(noisy, again)
            and abs(snr - 3) < 0.1 and abs(info["snr"] - 3) < 1e-9 and abs(noisy).max() <= 1)


def microphones_differ():
    """Without noise the second microphone is the first one, a little later,
    with its own gain: not a copy, or a model would learn to ignore it."""
    cfg = load_settings(["scene.snr=[60, 60]", "scene.self_noise_db=-120", "scene.rt60=[0, 0]",
                         "scene.talker_angle=0", "scene.mic_phase_deg=0"])
    rng = np.random.default_rng(2)
    noisy, _, info = make_scene(rng.normal(size=2 * SR), NoisePool({"n": rng.normal(size=20 * SR)}), cfg, rng)
    late = phase_delay(noisy[:, 0], noisy[:, 1], [1000, 3000], n=2 * SR)
    level = 20 * np.log10(noisy[:, 1].std() / noisy[:, 0].std())
    expected = 20 * np.log10(info["distance"] / (info["distance"] + cfg["scene"]["places"][1])) + float(info["mic_gain_db"].split(",")[0])
    return np.allclose(late, cfg["scene"]["places"][1] / C, atol=2e-6) and abs(level - expected) < 0.1


def third_microphone():
    """Further behind: a longer delay, and the tail and the background
    noise are as alike between any two microphones as their distance says."""
    cfg = load_settings(["scene.snr=[60, 60]", "scene.self_noise_db=-120", "scene.rt60=[0, 0]",
                         "scene.talker_angle=0", "scene.mic_phase_deg=0"])
    rng = np.random.default_rng(2)
    noisy, _, _ = make_scene(rng.normal(size=2 * SR), NoisePool({"n": rng.normal(size=20 * SR)}), cfg, rng)
    late = phase_delay(noisy[:, 0], noisy[:, 2], [1000, 3000], n=2 * SR)
    freqs = np.array([500, 1500, 3000, 5000])
    tail = [coherent_noise(np.outer([0, 0.05, 0.1], [0.6, 0, 0.8]), 2 * SR, SR, rng) for _ in range(30)]
    return np.allclose(late, cfg["scene"]["places"][2] / C, atol=2e-6) and all(
        np.allclose(coherence([(t[a], t[b]) for t in tail], freqs), np.sinc(2 * freqs * d / C), atol=0.1)
        for a, b, d in ((0, 1, 0.05), (1, 2, 0.05), (0, 2, 0.1)))


def not_in_a_line():
    """[behind, up, out]: a talker in front reaches only what is behind later,
    and the places keep their distances whichever way the wearer looks."""
    triangle = [[0, 0, 0], [0.01, 0.006, 0], [0.01, 0, 0.007], 0.02]
    ok = True
    for heading in (0.0, 1.0, 4.0):
        axis = np.array([np.cos(heading), np.sin(heading), 0])
        mics = from_first({"places": triangle}, axis)
        ok &= np.allclose(-mics @ axis, [0, 0.01, 0.01, 0.02]) and np.allclose(mics[:, 2], [0, 0.006, 0, 0])
        ok &= np.allclose(np.linalg.norm(mics, axis=1), [0, np.hypot(0.01, 0.006), np.hypot(0.01, 0.007), 0.02])
    for wrong in ([[0, 0, 0]], [0.01, 0.02], [0, [0.01, 0.01]], [[0, 0.01, 0], 0.02]):
        try:
            from_first({"places": wrong}, axis)
            ok = False
        except SystemExit:
            pass
    cfg = load_settings(["scene.places=[0, [0.01, 0.006, 0], 0.02]"])
    noise = np.random.default_rng(2).normal(size=9 * SR)
    noisy, _, _ = make_scene(noise[:SR], NoisePool({"n": noise}), cfg, np.random.default_rng(3))
    return ok and noisy.shape == (SR, 3)


def bad_setting():
    for item, near in (("scene.place=[0]", "scene.places"), ("twomic.mic=1", "twomic.mics"),
                       ("train.epoch=1", "train.epochs")):
        try:
            load_settings([item])
            return False
        except SystemExit as e:
            if near not in str(e):
                return False
    return load_settings(["scene.places=[0, 0.02]", "train.epochs=3"])["scene"]["places"] == [0, 0.02]


CHECKS = {
    "direct sound: delay between the microphones and level": direct_sound,
    "first echo: arrival time": first_echo,
    "echoes: decay time": decay_time,
    "all-round noise: coherence between the microphones": all_round_noise,
    "all-round noise: from in front, later at the second microphone": noise_direction,
    "scene: parts, SNR, repeatable": scene_parts,
    "scene: second microphone's delay and level": microphones_differ,
    "scene: third microphone": third_microphone,
    "scene: microphones that are not in a line": not_in_a_line,
    "settings: misspelt ones refused": bad_setting,
}


def main():
    results = {name: bool(check()) for name, check in CHECKS.items()}
    for name, ok in results.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
