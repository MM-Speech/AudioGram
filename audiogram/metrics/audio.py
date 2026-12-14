"""Common signal processing operations."""

import math

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

RATE, HOP = 16000, 160
STEP = HOP / RATE


def boundaries(active):
    edges = np.diff(np.r_[False, active, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def pitch_track(wave):
    """YIN cumulative difference with silence gating, one F0/voicing value per 10 ms."""
    wave = np.asarray(wave, dtype=np.float64)
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        raise ValueError("Expected a finite mono recording")
    size, maxlag, minlag = 960, RATE // 55, RATE // 1200
    padded = np.pad(wave, (size // 2, size // 2))
    track = np.zeros(1 + (len(wave) - 1) // HOP)
    lags = np.arange(1, maxlag + 1)
    for i in range(len(track)):
        frame = padded[i * HOP : i * HOP + size]
        frame = frame - frame.mean()
        if np.sqrt(np.mean(frame * frame)) < 0.001:
            continue
        core = frame[: size - maxlag]
        corr = correlate(frame, core, mode="valid", method="fft")[1:]
        energy = np.r_[0.0, np.cumsum(frame * frame)]
        diff = np.maximum(0.0, np.dot(core, core) + energy[lags + len(core)] - energy[lags] - 2 * corr)
        cmnd = np.r_[1.0, diff * lags / np.maximum(np.cumsum(diff), 1e-15)]
        candidates = (
            np.flatnonzero(
                (cmnd[minlag:-1] < 0.15)
                & (cmnd[minlag:-1] <= cmnd[minlag - 1 : -2])
                & (cmnd[minlag:-1] <= cmnd[minlag + 1 :])
            )
            + minlag
        )
        if candidates.size:
            lag = int(candidates[0])
            a, b, c = cmnd[lag - 1 : lag + 2]
            denom = a - 2 * b + c
            adjustment = np.clip(0.5 * (a - c) / denom, -0.5, 0.5) if denom > 0 else 0.0
            track[i] = RATE / (lag + adjustment)
    return track


def envelope(wave):
    padded = np.pad(wave, (0, -len(wave) % HOP))
    rms = np.sqrt(np.mean(padded.reshape(-1, HOP).astype(float) ** 2, axis=1))
    active = np.flatnonzero(rms >= max(0.0001, rms.max() * 0.07))
    if not active.size:
        raise ValueError("No active speech")
    return rms, (active[-1] - active[0] + 1) * STEP


def read_at_rate(file, target_rate):
    data, sr = sf.read(file, dtype="float32", always_2d=True)
    from math import gcd

    factor = gcd(sr, target_rate)
    return resample_poly(data.mean(axis=1), target_rate // factor, sr // factor)


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite metric")
    return number


class ScorerUnavailable(RuntimeError):
    """A scoring dependency is missing; the archived model answer can be scored later."""
