"""
How a head changes the sound that reaches a microphone on it: the head is a
hard sphere, for which the exact answer is known (Duda & Martens 1998, "Range
dependence of the response of a spherical head model"). It gives the later
arrival and the shadow at the far ear, and the louder near ear of a talker
close by. There is no outer ear, hair or shoulder.
"""
from functools import lru_cache

import numpy as np
from scipy.special import spherical_jn, spherical_yn

C = 343.0  # speed of sound, m/s
N = 256  # samples of a response
LEAD = 64  # samples of it before the sound reaches the middle of the head
ORDERS = 45  # terms of the series; 8 kHz on a head needs about 25
FAR = 100.0  # m, stands for a source so far away that its distance no longer matters


@lru_cache(maxsize=8)
def _series(radius, distance, sr):
    """(ORDERS, N // 2 + 1): the weight of each Legendre polynomial of the angle, per frequency."""
    f = np.fft.rfftfreq(N, 1 / sr)
    m = np.arange(ORDERS)[:, None]
    ka = 2 * np.pi * np.maximum(f, 1.0) * radius / C  # the formula has no value at 0 Hz; 1 Hz is as good
    ratio = distance / radius
    with np.errstate(all="ignore"):
        there = spherical_jn(m, ka * ratio) - 1j * spherical_yn(m, ka * ratio)
        slope = spherical_jn(m, ka, True) - 1j * spherical_yn(m, ka, True)
        terms = -(ratio / ka) * np.exp(1j * ka * ratio) * (2 * m + 1) * there / slope
    # high orders at low frequencies overflow; there they are nothing
    terms = np.where(np.isfinite(terms), terms, 0)
    # fades out just below half the sample rate, where a delay between samples isn't defined
    return terms * np.cos(np.pi / 2 * np.clip((f / (sr / 2) - 0.94) / 0.06, 0, 1)) ** 2


def spectra(cosines, distance, radius, sr):
    """(..., N // 2 + 1): sound at points on the head against the sound that
    would be at its middle without a head. cosines: of the angle between the
    point and the source, both seen from the middle; distance: the source's, m."""
    return np.polynomial.legendre.legvander(np.asarray(cosines), ORDERS - 1) @ _series(radius, distance, sr)


def responses(cosines, distance, radius, sr, late=0.0):
    """(..., N): the same as impulse responses, that start LEAD samples early and are `late` samples later."""
    turn = np.exp(-2j * np.pi * np.arange(N // 2 + 1) / N * (LEAD + np.asarray(late)[..., None]))
    return np.fft.irfft(spectra(cosines, distance, radius, sr) * turn, N)


def microphones(scene):
    """(2 M, 3): directions of the left ear's M microphones, front to rear, and
    then the right ear's from the middle of the head, for a nose along x, left along y and up along z."""
    places = np.array(scene["places"])
    if len(places) < 2 or places[0] != 0 or (np.diff(places) <= 0).any():
        raise SystemExit(f"scene.places must start with 0 and go up, with at least two, got {scene['places']}")
    behind = 2 * np.arcsin(places / 2 / scene["head_radius"])  # angles along the head
    ear = np.deg2rad(scene["ear_angle"]) - behind[1] / 2 + behind
    angles = np.concatenate([ear, -ear])
    return np.stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))], axis=1)


@lru_cache(maxsize=4)
def _all_round(mics, radius, sr, directions=2000):
    mics = np.array(mics)
    z = 1 - (2 * np.arange(directions) + 1) / directions  # evenly spread over the sphere
    turn = np.pi * (1 + 5 ** 0.5) * np.arange(directions)
    flat = np.sqrt(1 - z ** 2)
    towards = np.stack([flat * np.cos(turn), flat * np.sin(turn), z], axis=1)
    s = spectra(towards @ mics.T, FAR, radius, sr)
    return np.einsum("dif,djf->fij", s, s.conj()) / directions


def all_round(mics, radius, sr):
    """(N // 2 + 1, M, M): cross-spectra of the microphones in sound that comes equally from every direction."""
    return _all_round(tuple(map(tuple, mics)), radius, sr)
