"""
Noise for the browser demo (#107): sources that the page mixes in with sliders,
all made from one seed, and the settings as a short string for the page's link.

  mix = NoiseMix.from_link("rain=40&fan=20&seed=8f3a", 48000)
  mix.read(480)  # the next 480 samples, float32
  mix.link()     # "fan=20&rain=40&seed=8f3a"

Levels: 0 is off. Otherwise a source alone has an RMS of -65 + level/2 dBFS
(dbfs()), so 2 steps are 1 dB: 60 is -35 dBFS, about 5 dB under a voice close
to a laptop microphone. Sources add up as powers. SOURCES gives each source's
range: rain and clicks stop lower, where their peaks reach about 0 dBFS. Pink,
brown and fan at 100 peak there too, and loud sources together go up to 6 dB
past it, so read() bends samples above KNEE smoothly toward 1 and never returns
more than 1. Samples up to KNEE stay as they are.

Each source has its own random stream, seeded from the seed and the source's
name, so changing one level, or adding a source later, leaves the others as
they were. A link without a seed has seed 0.

The samples are made in chunks of CHUNK samples, whatever read() asks for, so
reads of any size give the same samples. Sources with a rhythm (hum, siren, the
fan's blades) follow the sample index; clicks and raindrops fall where their
chunk's random numbers put them.

Frequencies are in Hz, so the mix sounds the same at any sample rate from 8 to
192 kHz, though the samples differ between rates. The rate comes from the page,
and setting up a source takes memory in proportion to it, so higher rates are
refused.
"""
import re
import zlib

import numpy as np
from scipy import signal

SOURCES: dict[str, tuple[int, int]] = {  # name: (lowest, highest level)
    "pink": (0, 100),    # the same power in every octave
    "brown": (0, 100),   # a deep rumble, -6 dB per octave
    "hum": (0, 100),     # 50 Hz mains and its harmonics
    "fan": (0, 100),     # low noise that pulses with the blades
    "rain": (0, 70),     # hiss and drops
    "clicks": (0, 60),   # a keyboard, about 7 keys a second
    "siren": (0, 100),   # sweeps 600-1200 Hz every 4 s
}
CHUNK = 4096
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
KNEE = 0.9


def dbfs(level: int) -> float:
    """The RMS of a source alone at this level (above 0), in dBFS."""
    return -65 + level / 2


def _limit(x: np.ndarray) -> np.ndarray:
    """x as it is up to KNEE; above that, bent smoothly toward 1, which it never passes."""
    bent = np.sign(x) * (KNEE + (1 - KNEE) * np.tanh((np.abs(x) - KNEE) / (1 - KNEE)))
    return np.where(np.abs(x) > KNEE, bent, x)


def _sos(zeros: list[float], poles: list[float], sample_rate: int) -> np.ndarray:
    """A filter with real zeros and poles at these frequencies in Hz (matched z-transform)."""
    to_z = lambda hz: [np.exp(-2 * np.pi * f / sample_rate) for f in hz]  # noqa: E731
    return signal.zpk2sos(to_z(zeros), to_z(poles), 1)


class _Filtered:
    """White noise through a filter, with an RMS of 1."""

    def __init__(self, rng: np.random.Generator, sos: np.ndarray, sample_rate: int):
        self.rng, self.sos = rng, sos
        impulse = np.zeros(sample_rate)
        impulse[0] = 1
        self.scale = 1 / np.sqrt(np.sum(signal.sosfilt(sos, impulse) ** 2))
        self.state = np.zeros((len(sos), 2))
        self.chunk(0)  # so that it starts at its full level

    def chunk(self, start: int) -> np.ndarray:
        y, self.state = signal.sosfilt(self.sos, self.rng.standard_normal(CHUNK), zi=self.state)
        return y * self.scale


class _Bursts:
    """Short bursts of noise that die away, `rate` a second at random times, with an RMS of 1."""

    def __init__(self, rng: np.random.Generator, sample_rate: int, rate: float, decay: float):
        self.rng, self.per_sample = rng, rate / sample_rate
        self.envelope = np.exp(-np.arange(int(5 * decay * sample_rate) + 1) / (decay * sample_rate))
        # Peaks are uniform in [0.5, 1], so their mean square is 7/12.
        self.scale = 1 / np.sqrt(self.per_sample * 7 / 12 * np.sum(self.envelope ** 2))
        self.tail = np.zeros(len(self.envelope))  # what the last chunk's bursts spill into this one

    def chunk(self, start: int) -> np.ndarray:
        n = len(self.envelope)
        out = np.zeros(CHUNK + n)
        out[:n] = self.tail
        for at in self.rng.integers(0, CHUNK, self.rng.poisson(self.per_sample * CHUNK)):
            out[at:at + n] += self.rng.uniform(0.5, 1) * self.rng.standard_normal(n) * self.envelope
        self.tail = out[CHUNK:]
        return out[:CHUNK] * self.scale


class _Hum:
    """50 Hz and its harmonics. A second holds whole periods, so it follows the index modulo a second."""

    HARMONICS = {50: 1.0, 100: 0.5, 150: 0.3, 200: 0.2}

    def __init__(self, rng: np.random.Generator, sample_rate: int):
        self.sample_rate = sample_rate
        self.scale = 1 / np.sqrt(sum(a * a for a in self.HARMONICS.values()) / 2)

    def chunk(self, start: int) -> np.ndarray:
        t = (start + np.arange(CHUNK)) % self.sample_rate / self.sample_rate
        return self.scale * sum(a * np.sin(2 * np.pi * f * t) for f, a in self.HARMONICS.items())


class _Siren:
    """A sine whose frequency is 900 + 300 sin(2 pi t / 4) Hz: whole periods in 4 s, so it follows the index modulo 4 s."""

    def __init__(self, rng: np.random.Generator, sample_rate: int):
        self.sample_rate = sample_rate

    def chunk(self, start: int) -> np.ndarray:
        t = (start + np.arange(CHUNK)) % (4 * self.sample_rate) / self.sample_rate
        phase = 2 * np.pi * 900 * t - 4 * 300 * np.cos(2 * np.pi * t / 4)
        return np.sqrt(2) * np.sin(phase)


class _Fan:
    """60-1000 Hz noise, its amplitude pulsing 30 % at 15 Hz with the blades."""

    def __init__(self, rng: np.random.Generator, sample_rate: int):
        self.sample_rate = sample_rate
        self.noise = _Filtered(rng, signal.butter(2, [60, 1000], "bandpass", fs=sample_rate, output="sos"),
                               sample_rate)

    def chunk(self, start: int) -> np.ndarray:
        t = (start + np.arange(CHUNK)) % self.sample_rate / self.sample_rate
        return self.noise.chunk(start) * (1 + 0.3 * np.sin(2 * np.pi * 15 * t)) / np.sqrt(1 + 0.3 ** 2 / 2)


class _Rain:
    """400-6000 Hz hiss with 70 % of the power, and 40 drops a second with the rest."""

    def __init__(self, rng: np.random.Generator, sample_rate: int):
        high = min(6000, 0.45 * sample_rate)
        self.hiss = _Filtered(rng, signal.butter(2, [400, high], "bandpass", fs=sample_rate, output="sos"),
                              sample_rate)
        self.drops = _Bursts(rng, sample_rate, rate=40, decay=0.0005)

    def chunk(self, start: int) -> np.ndarray:
        return np.sqrt(0.7) * self.hiss.chunk(start) + np.sqrt(0.3) * self.drops.chunk(start)


def _pink(rng: np.random.Generator, sample_rate: int) -> _Filtered:
    """Poles every 2 octaves from 20 Hz, each with a zero an octave above: -3 dB per octave on average."""
    poles = [f for f in 20 * 4.0 ** np.arange(10) if f < 0.45 * sample_rate]
    return _Filtered(rng, _sos([2 * f for f in poles if 2 * f < 0.45 * sample_rate], poles, sample_rate),
                     sample_rate)


_MAKERS = {
    "pink": _pink,
    "brown": lambda rng, sample_rate: _Filtered(rng, _sos([], [20], sample_rate), sample_rate),
    "hum": _Hum,
    "fan": _Fan,
    "rain": _Rain,
    "clicks": lambda rng, sample_rate: _Bursts(rng, sample_rate, rate=7, decay=0.0015),
    "siren": _Siren,
}


class NoiseMix:
    """The sources at their levels, read as one stream from the start."""

    def __init__(self, levels: dict[str, int], seed: int, sample_rate: int):
        if not isinstance(sample_rate, int) or not MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE:
            raise ValueError(f"the sample rate has to be a whole number of Hz from {MIN_SAMPLE_RATE} "
                             f"to {MAX_SAMPLE_RATE}, not {sample_rate!r}")
        for name, level in levels.items():
            if name not in SOURCES:
                raise ValueError(f"there is no noise source {name!r}; there are {', '.join(SOURCES)}")
            low, high = SOURCES[name]
            if not isinstance(level, int) or not low <= level <= high:
                raise ValueError(f"the level of {name} goes from {low} to {high}, not {level!r}")
        if not isinstance(seed, int) or not 0 <= seed < 2 ** 64:
            raise ValueError(f"the seed is a number from 0 to 2**64 - 1, not {seed!r}")
        self.levels = {name: levels.get(name, 0) for name in SOURCES}
        self.seed, self.sample_rate = seed, sample_rate
        self._sources = [
            (10 ** (dbfs(level) / 20),
             _MAKERS[name](np.random.default_rng([seed, zlib.crc32(name.encode())]), sample_rate))
            for name, level in self.levels.items() if level
        ]
        self._start = 0  # the index of the next chunk's first sample
        self._left = np.zeros(0, np.float32)  # what the last read left of its chunk

    @classmethod
    def from_link(cls, link: str, sample_rate: int) -> "NoiseMix":
        """From settings like "rain=40&fan=20&seed=8f3a": levels by name, the seed in 1-16 hex digits.

        A leading ? or # is skipped. A source left out is at 0.
        """
        levels, seed, seen = {}, 0, set()
        for part in filter(None, link.lstrip("?#").split("&")):
            key, _, value = part.partition("=")
            if key in seen:
                raise ValueError(f"{key} is set twice in the noise settings")
            seen.add(key)
            if key == "seed":
                if not re.fullmatch(r"[0-9a-fA-F]{1,16}", value):
                    raise ValueError(f"the seed is 1 to 16 hex digits, not {value!r}")
                seed = int(value, 16)
            elif re.fullmatch(r"[0-9]{1,3}", value):
                levels[key] = int(value)
            else:
                raise ValueError(f"{part!r} in the noise settings isn't name=level or seed=hex")
        return cls(levels, seed, sample_rate)

    def link(self) -> str:
        """The settings as from_link() reads them: the sources that are on, then the seed."""
        on = [f"{name}={level}" for name, level in self.levels.items() if level]
        return "&".join(on + [f"seed={self.seed:x}"])

    def read(self, n: int) -> np.ndarray:
        """The next n samples, float32, from -1 to 1."""
        pieces, have = [self._left], len(self._left)
        while have < n:
            mixed = np.zeros(CHUNK)
            for gain, source in self._sources:
                mixed += gain * source.chunk(self._start)
            self._start += CHUNK
            pieces.append(_limit(mixed).astype(np.float32))
            have += CHUNK
        joined = np.concatenate(pieces)
        self._left = joined[n:]
        return joined[:n]
