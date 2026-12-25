"""
Simulated recordings of a head in a room with a few microphones at each ear: a
talker roughly in front, noise sources around the room, background noise from
every direction, and the room's echoes. The room is twomic/scene.py's; every
arriving sound, echoes included, goes around the head as stereo/head.py says.
"""
import numpy as np
from scipy.signal import fftconvolve

from denoiser.make_mixtures import active_power
from twomic.scene import EARLY, images, imperfect, on_sphere, place, reflection, rms

from .head import C, FAR, LEAD, N, all_round, microphones, responses

NOISE_AWAY = 0.5  # m a noise source is at least from the middle of the head
ALMOST_CLEAN = 60.0  # dB, the SNR of the scenes of scene.clean_share


def room_response(room, source, centre, mics, radius, rt60, sr, rng):
    """Impulse responses (len(mics), samples) from a source to microphones on a
    head in the middle of `centre`; mics: their directions from there."""
    wall = reflection(room, rt60)
    places, gains = images(room, source, wall, C * EARLY)
    away = places - centre
    distance = np.linalg.norm(away, axis=1)
    near = distance < C * EARLY
    away, distance, gains = away[near], distance[near], gains[near]
    delay = distance / C * sr
    first = np.floor(delay).astype(int)
    cosines = np.clip(away @ mics.T / distance[:, None], -1, 1)
    pulses = responses(cosines, FAR, radius, sr, (delay - first)[:, None])
    direct = np.argmin(distance)  # the only one close enough for its distance to change the head's effect
    pulses[direct] = responses(cosines[direct], distance[direct], radius, sr, delay[direct] - first[direct])
    pulses *= (gains / distance)[:, None, None]

    early = round(EARLY * sr)
    length = max(early, round(rt60 * sr)) if wall else early
    at = (first[:, None] + np.arange(N)).ravel()
    h = np.stack([np.bincount(at, pulses[:, m].ravel(), length + 2 * N) for m in range(len(mics))])
    h = h[:, LEAD:LEAD + length]
    if length > early:
        add_tail(h, mics, radius, rt60, early, sr, rng)
    return h


def add_tail(h, mics, radius, rt60, early, sr, rng):
    """Continues the responses from sample `early` on with decaying noise from all sides."""
    noise = all_round_noise(mics, radius, h.shape[1], sr, rng)
    decay = 10 ** (-3 * np.arange(h.shape[1]) / (rt60 * sr))
    join = slice(early - round(0.015 * sr), early)  # where both parts must have the same energy
    level = np.sqrt((h[:, join] ** 2).mean() / ((decay * noise)[:, join] ** 2).mean())
    h[:, early:] = (level * decay * noise)[:, early:]


def all_round_noise(mics, radius, n, sr, rng):
    """(len(mics), n) white noise that comes from every direction, as microphones on the head hear it."""
    known = all_round(mics, radius, sr)
    at = np.fft.rfftfreq(n) * N
    low = np.minimum(at.astype(int), N // 2 - 1)
    share = (at - low)[:, None, None]
    alike = known[low] * (1 - share) + known[low + 1] * share
    mix = np.linalg.cholesky(alike + 1e-9 * np.eye(len(mics)))
    own = np.fft.rfft(rng.normal(size=(len(mics), n)))
    return np.fft.irfft(np.einsum("fij,jf->if", mix, own), n)


def background(pool, name, length, mics, radius, directions, sr, rng):
    """(len(mics), length): different parts of one recording from random directions all around at once."""
    cosines = on_sphere(directions, rng) @ mics.T
    paths = np.fft.rfft(responses(cosines, FAR, radius, sr), length)
    total = np.zeros((len(mics), length // 2 + 1), complex)
    for path in paths:
        total += path * np.fft.rfft(pool.piece(name, length, rng))
    return np.fft.irfft(total, length)


def head_and_talker(room, s, rng):
    """The middle of the head, the directions of its microphones and the talker's place and angle (degrees, left is above 0)."""
    while True:
        heading = rng.uniform(0, 2 * np.pi)
        nose = np.array([np.cos(heading), np.sin(heading), 0.0])
        left = np.array([-nose[1], nose[0], 0.0])
        up = np.array([0.0, 0.0, 1.0])
        centre = place(room, 0.4, rng)
        angle = rng.uniform(-s["talker_angle"], s["talker_angle"])
        side, height = np.deg2rad(angle), np.deg2rad(rng.uniform(-s["talker_height"], s["talker_height"]))
        distance = rng.uniform(*s["talker_distance"])
        towards = np.cos(height) * (np.cos(side) * nose + np.sin(side) * left) + np.sin(height) * up
        talker = centre + distance * towards
        if np.all((talker > 0.2) & (talker < room - 0.2)):
            return centre, microphones(s) @ np.stack([nose, left, up]), talker, angle


def noise_place(room, centre, rng):
    while True:
        source = place(room, 0.3, rng)
        if np.linalg.norm(source - centre) >= NOISE_AWAY:
            return source


def played(wav, response):
    return fftconvolve(wav[None], response, axes=1)[:, :len(wav)]


def fronts(wavs):
    """The microphones whose sound is cleaned: the first of the left ear's half and of the right ear's."""
    return wavs[::len(wavs) // 2]


def ears_rms(wavs):
    return rms(fronts(wavs))


def make_scene(speech, pool, cfg, rng):
    """One scene around a mono speech clip. Returns the microphones' signals
    (samples, all of the left ear and then of the right), the clean talker with the room's echoes at the two front
    microphones (samples, 2), and what was drawn."""
    s, sr, length = cfg["scene"], cfg["data"]["sample_rate"], len(speech)
    radius = s["head_radius"]
    room = rng.uniform(s["room_min"], s["room_max"])
    rt60 = rng.uniform(*s["rt60"])
    centre, mics, talker, angle = head_and_talker(room, s, rng)
    voice = played(speech, room_response(room, talker, centre, mics, radius, rt60, sr, rng))
    power = np.mean([active_power(front, sr) for front in fronts(voice)])
    voice *= 10 ** (s["speech_level"] / 20) / np.sqrt(power)

    kind = pool.pick(length, rng)
    around = background(pool, kind, length, mics, radius, s["directions"], sr, rng)
    noise, kinds = around / ears_rms(around), [kind]
    for _ in range(rng.integers(s["point_noises"][0], s["point_noises"][1] + 1)):
        kind = pool.pick(length, rng)
        source = played(pool.piece(kind, length, rng),
                        room_response(room, noise_place(room, centre, rng), centre, mics, radius, rt60, sr, rng))
        noise += rng.uniform(0.3, 2.0) * source / ears_rms(source)
        kinds.append(kind)
    snr = rng.uniform(*s["snr"])
    if rng.uniform() < s["clean_share"]:
        snr = ALMOST_CLEAN
    noise *= 10 ** ((s["speech_level"] - snr) / 20) / ears_rms(noise)

    gains_db = [0.0]
    for m in range(1, len(voice)):  # each microphone's own error, in the clean voice too: it is what that ear records
        gains_db.append(rng.normal(0, s["mic_gain_db"]))
        phase = rng.normal(0, s["mic_phase_deg"])
        voice[m], noise[m] = (imperfect(part[m], gains_db[-1], phase) for part in (voice, noise))
    heard = voice + noise + rng.normal(0, 10 ** (s["self_noise_db"] / 20), voice.shape)
    clean = fronts(voice)
    down = min(1.0, 0.99 / max(abs(heard).max(), abs(clean).max()))
    info = {"snr": snr, "rt60": rt60, "distance": float(np.linalg.norm(talker - centre)), "talker_angle": angle,
            "noise": ",".join(kinds), "mic_gain_db": ",".join(f"{g:.3f}" for g in gains_db), "gain": down}
    return (heard * down).T, (clean * down).T, info
