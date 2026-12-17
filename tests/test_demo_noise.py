"""
Checks demos/web/noise.py:
  - the same settings give the same samples, read in blocks of any size, at
    48, 44.1 and 8 kHz; another seed gives others
  - level 0 is silence, alone and next to other sources
  - each source keeps its samples when another source's level changes,
    wherever the mix stays under KNEE
  - a source alone at a level has the RMS that dbfs() gives
  - no sample goes past 1, with each source alone or every source at its top
  - settings that don't exist are errors that say what is allowed
  - a link gives the mix it describes, and link() gives a string that gives
    the same samples again; a link that can't be read says why

  .venv/bin/python tests/test_demo_noise.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demos" / "web"))
from noise import KNEE, SOURCES, NoiseMix, dbfs  # noqa: E402

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def in_blocks(mix: NoiseMix, sizes: list[int], total: int) -> np.ndarray:
    """total samples, read in blocks of these sizes over and over."""
    blocks, have, i = [], 0, 0
    while have < total:
        n = min(sizes[i % len(sizes)], total - have)
        blocks.append(mix.read(n))
        have, i = have + n, i + 1
    return np.concatenate(blocks)


def check_blocks(sample_rate: int) -> None:
    every = {name: high for name, (_, high) in SOURCES.items()}
    total = 3 * sample_rate
    whole = NoiseMix(every, 0x8F3A, sample_rate).read(total)
    check(whole.dtype == np.float32 and whole.shape == (total,) and np.all(np.isfinite(whole)),
          f"{sample_rate} Hz: read(n) gives n finite float32 samples")
    for sizes in ([1, 7, 480], [128], [4096], [5000, 3], [total]):
        same = np.array_equal(in_blocks(NoiseMix(every, 0x8F3A, sample_rate), sizes, total), whole)
        check(same, f"{sample_rate} Hz: blocks of {sizes} give the same samples")
    other = NoiseMix(every, 0x8F3B, sample_rate).read(total)
    check(not np.allclose(other, whole), f"{sample_rate} Hz: another seed gives other samples")
    check(len(NoiseMix(every, 1, sample_rate).read(0)) == 0, f"{sample_rate} Hz: read(0) gives nothing")


def check_levels() -> None:
    rate, total = 16000, 5 * 16000
    read = lambda levels: NoiseMix(levels, 3, rate).read(total).astype(np.float64)  # noqa: E731
    check(not read({}).any() and not read({name: 0 for name in SOURCES}).any(), "level 0 everywhere is silence")
    check(np.array_equal(read({"rain": 40, "fan": 0}), read({"rain": 40})), "a source at level 0 adds nothing")
    for name in SOURCES:
        others = {other: 30 for other in SOURCES if other != name}
        apart = read(others)
        for level in (10, SOURCES[name][1]):
            together, alone = read({**others, name: level}), read({name: level})
            unbent = (np.abs(together) < KNEE) & (np.abs(alone) < KNEE)
            check(np.allclose((together - alone)[unbent], apart[unbent], atol=1e-6),
                  f"setting {name} to {level} leaves the other sources' samples as they were")
    for name in SOURCES:
        rms = 10 * np.log10(np.mean(NoiseMix({name: 40}, 5, 16000).read(60 * 16000).astype(np.float64) ** 2))
        check(abs(rms - dbfs(40)) < 1, f"{name} at level 40 has an RMS of {rms:.1f} dBFS, {dbfs(40)} expected")


def check_peaks() -> None:
    tops = {name: high for name, (_, high) in SOURCES.items()}
    mixes = {f"{name} alone": {name: high} for name, high in tops.items()} | {"every source": tops}
    for what, levels in mixes.items():
        peak = np.abs(NoiseMix(levels, 0x8F3A, 48000).read(30 * 48000)).max()
        check(peak <= 1, f"{what} at the top level peaks at {peak:.3f}, at most 1")


def check_errors() -> None:
    def message(*args: object) -> str:
        try:
            NoiseMix(*args)
        except ValueError as e:
            return str(e)
        return ""

    check("pink" in message({"thunder": 10}, 0, 48000), "an unknown source is refused, with the ones there are")
    check("0 to 70" in message({"rain": 71}, 0, 48000), "a level above the source's range is refused, with the range")
    check("0 to 100" in message({"pink": 2.5}, 0, 48000), "a level that isn't a whole number is refused")
    check("8000" in message({}, 0, 4000), "a sample rate under 8 kHz is refused")
    check("192000" in message({}, 0, 10 ** 9), "a sample rate over 192 kHz is refused")
    check(message({"pink": 10}, 0, 192000) == "", "a sample rate of 192 kHz is allowed")
    check("seed" in message({}, -1, 48000), "a negative seed is refused")


def check_link() -> None:
    mix = NoiseMix.from_link("rain=40&fan=20&seed=8F3A", 48000)
    check(mix.levels["rain"] == 40 and mix.levels["fan"] == 20 and mix.levels["pink"] == 0 and mix.seed == 0x8F3A,
          "a link sets the levels it names and the seed, and leaves the other sources at 0")
    check(mix.link() == "fan=20&rain=40&seed=8f3a", f"link() gives the settings in SOURCES' order: {mix.link()}")
    again = NoiseMix.from_link(mix.link(), 48000)
    check(again.link() == mix.link() and np.array_equal(again.read(10000), mix.read(10000)),
          "the string link() gives makes the same samples again")
    check(NoiseMix.from_link("?seed=5&hum=10", 44100).link() == "hum=10&seed=5", "a leading ? is skipped")
    check(NoiseMix.from_link("", 44100).link() == "seed=0" and not NoiseMix.from_link("", 44100).read(100).any(),
          "an empty link is silence with seed 0")

    def message(link: str) -> str:
        try:
            NoiseMix.from_link(link, 48000)
        except ValueError as e:
            return str(e)
        return ""

    for link, says, what in [("thunder=10", "there are", "an unknown source"),
                             ("rain=95", "0 to 70", "a level out of range"),
                             ("rain=loud", "name=level", "a level that isn't a number"),
                             ("rain", "name=level", "a source without a level"),
                             ("seed=xyz", "hex", "a seed that isn't hex"),
                             ("seed=1&seed=2", "twice", "a setting given twice")]:
        check(says in message(link), f"{what} is refused and the message says why: {message(link)!r}")


def main() -> None:
    for sample_rate in (48000, 44100, 8000):
        check_blocks(sample_rate)
    check_levels()
    check_peaks()
    check_errors()
    check_link()
    print(f"\n{len(failures)} failed" if failures else "\nall passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
