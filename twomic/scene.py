"""
Simulated recordings of a few microphones close together: a talker roughly in front, noise
sources around the room, background noise from every direction, and the
room's echoes. So close, what tells directions
apart is mostly arrival times of a fraction of a sample: those are kept
exact (windowed sinc, or a phase shift).

Echoes: the first EARLY seconds by the image method (each wall is a mirror,
Allen & Berkley 1979), then a tail of decaying noise that is as alike at the
microphones as sound from every direction is.
"""
import numpy as np
from scipy.signal import fftconvolve

from denoiser.make_mixtures import active_power

from .body import bring_out
from .gate import gate

C = 343.0  # speed of sound, m/s
EARLY = 0.06  # s of echoes computed one by one
TAPS = 64  # length of the fractional-delay filter
LEAD = TAPS // 2  # samples cut from the start of every response, so a delay of 0 stays 0


# ---------------------------------------------------------------- rooms


def reflection(room, rt60):
    """Share of the pressure a wall gives back, for the asked decay time (Eyring's formula)."""
    if not rt60:
        return 0.0
    x, y, z = room
    surface = 2 * (x * y + y * z + x * z)
    return np.sqrt(np.exp(-0.161 * x * y * z / (surface * rt60)))


def images(room, source, wall, reach):
    """Positions and gains of the source and its mirror images within `reach` m of the room."""
    if not wall:
        return source[None], np.ones(1)
    axes = []
    for size, pos in zip(room, source):
        n = np.arange(-int(reach / (2 * size)) - 1, int(reach / (2 * size)) + 2)
        # an even number of reflections gives 2 n size + pos, an odd one 2 n size - pos
        axes.append((np.concatenate([2 * n * size + pos, 2 * n * size - pos]),
                     np.concatenate([abs(2 * n), abs(2 * n - 1)])))
    (px, nx), (py, ny), (pz, nz) = axes
    grid = np.stack(np.meshgrid(px, py, pz, indexing="ij"), -1).reshape(-1, 3)
    bounces = (nx[:, None, None] + ny[None, :, None] + nz[None, None, :]).reshape(-1)
    return grid, wall ** bounces


def room_response(room, source, mics, rt60, sr, rng):
    """Impulse responses (len(mics), samples) from a source to the microphones."""
    wall = reflection(room, rt60)
    places, gains = images(room, source, wall, C * EARLY)
    early = round(EARLY * sr)
    length = max(early, round(rt60 * sr)) if wall else early
    h = np.zeros((len(mics), length + 2 * TAPS))
    for row, mic in zip(h, mics):
        distance = np.linalg.norm(places - mic, axis=1)
        near = distance < C * EARLY
        delay, gain = distance[near] / C * sr, gains[near] / distance[near]
        first = np.floor(delay).astype(int) - LEAD + 1  # of the TAPS samples around the arrival
        at = first[:, None] + np.arange(TAPS)
        off = at - delay[:, None]
        pulse = np.sinc(off) * np.cos(np.pi * off / TAPS) ** 2
        np.add.at(row, at + LEAD, gain[:, None] * pulse)
    h = h[:, LEAD:LEAD + length]
    if length > early:
        add_tail(h, mics, rt60, early, sr, rng)
    return h


def add_tail(h, mics, rt60, early, sr, rng):
    """Continues the responses from sample `early` on with decaying diffuse noise."""
    noise = coherent_noise(mics, h.shape[1], sr, rng)
    decay = 10 ** (-3 * np.arange(h.shape[1]) / (rt60 * sr))
    join = slice(early - round(0.015 * sr), early)  # where both parts must have the same energy
    level = np.sqrt((h[:, join] ** 2).mean() / (decay[join] ** 2).mean())
    h[:, early:] = (level * decay * noise)[:, early:]


def coherent_noise(places, n, sr, rng):
    """(len(places), n) white noise as alike at any two of the points (m) as a
    diffuse field makes it: sinc(2 f d / c)."""
    apart = np.linalg.norm(places[:, None] - places[None], axis=-1)
    alike = np.sinc(2 * np.fft.rfftfreq(n, 1 / sr)[:, None, None] * apart / C)
    mix = np.linalg.cholesky(alike + 1e-9 * np.eye(len(places)))  # at 0 Hz all are the same
    own = np.fft.rfft(rng.normal(size=(len(places), n)))
    return np.fft.irfft(np.einsum("fij,jf->if", mix, own), n)


# ---------------------------------------------------------------- noise


class NoisePool:
    """Mono noise recordings, {name: samples}. piece() is a random part of one."""

    def __init__(self, recordings):
        self.recordings = recordings

    def pick(self, length, rng):
        long_enough = sorted(k for k, wav in self.recordings.items() if len(wav) >= length)
        if not long_enough:
            raise SystemExit(f"No noise recording is as long as a scene ({length} samples)")
        return long_enough[rng.integers(len(long_enough))]

    def piece(self, name, length, rng):
        wav = self.recordings[name]
        start = rng.integers(len(wav) - length + 1)
        return wav[start:start + length]


def on_sphere(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def diffuse(pool, name, length, mics, directions, sr, rng):
    """(len(mics), length): different parts of one recording from random
    directions all around at once, at the microphones' positions (m)."""
    omega = 2 * np.pi * np.fft.rfftfreq(length, 1 / sr)
    from_first = mics - mics[0]
    total = np.zeros((len(mics), len(omega)), complex)
    for towards in on_sphere(directions, rng):  # unit vector to where the sound comes from
        part = np.fft.rfft(pool.piece(name, length, rng))
        total += part * np.exp(1j * np.outer(from_first @ towards, omega) / C)
    return np.fft.irfft(total, length)


# ---------------------------------------------------------------- scenes


def in_front(axis, max_angle, rng):
    """A direction at most max_angle degrees from axis."""
    angle = np.deg2rad(rng.uniform(0, max_angle)) if max_angle else 0.0
    side = np.cross(axis, on_sphere(1, rng)[0])
    side /= np.linalg.norm(side)
    return np.cos(angle) * axis + np.sin(angle) * side


def place(room, margin, rng):
    return rng.uniform(margin, room - margin)


def from_first(s, axis):
    """(microphones, 3) m from microphone 0 to each, if axis is the wearer's
    straight ahead. A place is the distance behind it, or [behind, up, out]."""
    places = [[p, 0, 0] if np.isscalar(p) else p for p in s["places"]]
    if len(places) < 2 or any(len(p) != 3 for p in places) or any(places[0]):
        raise SystemExit("scene.places must start with 0, microphone 0, and hold at least two, each a distance behind "
                         f"it or [behind, up, out]; got {s['places']}")
    up = np.array([0.0, 0.0, 1.0])
    return np.array(places, float) @ np.stack([-axis, up, np.cross(axis, up)])


def talker_and_mics(room, s, rng):
    """Positions of the talker and the microphones, all inside the room."""
    while True:
        heading = rng.uniform(0, 2 * np.pi)
        axis = np.array([np.cos(heading), np.sin(heading), 0.0])
        mic = place(room, 0.4, rng)
        distance = rng.uniform(*s["talker_distance"])
        talker = mic + distance * in_front(axis, s["talker_angle"], rng)
        if np.all((talker > 0.2) & (talker < room - 0.2)):
            return talker, mic + from_first(s, axis), distance


def rms(x):
    return np.sqrt((x ** 2).mean()) + 1e-12


def played(wav, response):
    """(microphones, len(wav)): the sound arriving at each."""
    return fftconvolve(wav[None], response, axes=1)[:, :len(wav)]


def imperfect(wav, gain_db, phase_deg):
    """A microphone's level and phase error against microphone 0."""
    turn = 10 ** (gain_db / 20) * np.exp(1j * np.deg2rad(phase_deg))
    return np.fft.irfft(np.fft.rfft(wav) * turn, len(wav))


def add_event(event, level, room, mics, rt60, sr, length, rng):
    """Two (microphones, length): the part to keep of a distinct sound at a random
    place and time, and its noise-like part. The loudest 0.1 s of both together has
    the power `level` at microphone 0. event: (samples,), or (samples, 2) with the parts."""
    parts = event.reshape(len(event), -1)[:length]
    wavs, start = np.zeros((2, length)), rng.integers(max(1, length - len(parts)))
    wavs[:parts.shape[1], start:start + len(parts)] = parts.T
    response = room_response(room, place(room, 0.3, rng), mics, rt60, sr, rng)
    kept, splash = played(wavs[0], response), played(wavs[1], response)
    n = round(0.1 * sr)
    loudest = ((kept + splash)[0, :length // n * n].reshape(-1, n) ** 2).mean(1).max()
    gain = np.sqrt(level / (loudest + 1e-12))
    return kept * gain, splash * gain


def make_scene(speech, pool, cfg, rng, event=None):
    """scene_parts() for training: the microphones' signals, what a model should
    give, and what was drawn. A distinct sound (event) is part of the second,
    unless scene.keep_events is off."""
    heard, voice, distinct, info = scene_parts(speech, pool, cfg, rng, event)
    return heard, voice + distinct if cfg["scene"]["keep_events"] else voice, info


def scene_parts(speech, pool, cfg, rng, event=None):
    """One scene around a mono speech clip. Returns the microphones' signals
    (samples, microphones), the clean talker at microphone 0 with its echoes (a
    model removes noise, not the room), the part to keep of the distinct sound there, and what was drawn."""
    s, sr, length = cfg["scene"], cfg["data"]["sample_rate"], len(speech)
    room = rng.uniform(s["room_min"], s["room_max"])
    rt60 = rng.uniform(*s["rt60"])
    talker, mics, distance = talker_and_mics(room, s, rng)
    voice = played(speech, room_response(room, talker, mics, rt60, sr, rng))
    voice *= 10 ** (s["speech_level"] / 20) / np.sqrt(active_power(voice[0], sr))

    kind = pool.pick(length, rng)
    around = diffuse(pool, kind, length, mics, s["directions"], sr, rng)
    noise, kinds = around / rms(around[0]), [kind]
    for _ in range(rng.integers(s["point_noises"][0], s["point_noises"][1] + 1)):
        kind = pool.pick(length, rng)
        source = played(pool.piece(kind, length, rng), room_response(room, place(room, 0.3, rng), mics, rt60, sr, rng))
        noise += rng.uniform(0.3, 2.0) * source / rms(source[0])
        kinds.append(kind)
    snr = rng.uniform(*s["snr"])
    noise *= np.sqrt(active_power(voice[0], sr)) / rms(noise[0]) * 10 ** (-snr / 20)

    wanted, alone = voice, bool(s["noise_only_share"]) and rng.random() < s["noise_only_share"]
    if event is not None:
        louder, levels = max(active_power(voice[0], sr), (noise[0] ** 2).mean()), s["event_level"]
        if alone and s["event_level_alone"]:
            louder, levels = (noise[0] ** 2).mean(), s["event_level_alone"]
        kept, splash = add_event(event, louder * 10 ** (rng.uniform(*levels) / 10), room, mics, rt60, sr, length, rng)
        wanted, noise = voice + kept, noise + splash
    if alone:
        wanted, voice = wanted - voice, np.zeros_like(voice)
    heard, gains_db = wanted + noise, []
    for other in range(1, len(heard)):
        gains_db.append(rng.normal(0, s["mic_gain_db"]))
        heard[other] = imperfect(heard[other], gains_db[-1], rng.normal(0, s["mic_phase_deg"]))
    heard += rng.normal(0, 10 ** (s["self_noise_db"] / 20), heard.shape)
    down = min(1.0, 0.99 / abs(heard).max())  # turned down if it would clip, as make_mixtures does
    info = {"snr": snr, "rt60": rt60, "distance": distance, "noise": ",".join(kinds),
            "mic_gain_db": ",".join(f"{g:.3f}" for g in gains_db), "gain": down}
    distinct = (wanted - voice)[0]
    if event is not None and s["voice_gate"]:
        distinct = gate(voice[0], distinct, sr, s["voice_gate"])
    if event is not None and s["body_ratio"] != 1:
        distinct = bring_out(distinct, sr, s["body_ratio"])
    return (heard * down).T, voice[0] * down, distinct * down, info
