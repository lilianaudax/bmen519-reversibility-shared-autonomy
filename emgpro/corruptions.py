"""Deliberately messy conditions, applied to raw sEMG of the TEST data only.

DB2 was recorded in one clean session, so these are simulations:
  electrode shift   - armband rotates around the forearm (channels 1-8)
  gain drift        - skin impedance / sweat changes per-electrode gain
  dropout           - one electrode loses contact for the whole session
  liftoff           - electrodes briefly lose contact (0.2-1.5 s) and recover
  powerline         - 50 Hz interference (Switzerland) + broadband noise
  motion artefacts  - low-frequency bursts from cable/socket movement
  fatigue           - progressive spectral compression + amplitude increase
For real between-day drift, test on Ninapro DB6 (5 days, 2 sessions/day).
"""
import numpy as np
from scipy.signal import butter, sosfilt

from . import config as C

RING = 8  # first 8 columns are the equally spaced electrodes


def electrode_shift(emg, fraction=1.0):
    """Rotate the ring by `fraction` of an inter-electrode spacing (45 deg = 1)."""
    out = emg.copy()
    ring = emg[:, :RING]
    k = int(np.floor(fraction))
    f = fraction - k
    a = np.roll(ring, k, axis=1)
    b = np.roll(ring, k + 1, axis=1)
    out[:, :RING] = (1 - f) * a + f * b
    return out


def gain_drift(emg, rng, low=0.6, high=1.4):
    return emg * rng.uniform(low, high, emg.shape[1])[None, :].astype(emg.dtype)


def channel_dropout(emg, rng, n=1, keep_level=0.05):
    out = emg.copy()
    sd = emg.std(0)
    for ch in rng.choice(min(RING, emg.shape[1]), n, replace=False):
        out[:, ch] = rng.normal(0, keep_level * sd[ch], len(emg))
    return out


def intermittent_dropout(emg, rng, fs=C.FS, per_min=6, dur_s=(0.2, 1.5), keep_level=0.05):
    """Electrode lift-off: a random ring electrode loses skin contact for a
    short spell (signal falls to a low noise floor), then recovers.
    per_min=6 with ~0.85 s spells -> a channel is off ~8% of the time."""
    out = emg.copy()
    sd = emg.std(0)
    n = int(len(emg) / fs / 60 * per_min)
    for _ in range(n):
        ch = int(rng.integers(0, min(RING, emg.shape[1])))
        L = int(rng.uniform(*dur_s) * fs)
        s = int(rng.integers(0, len(emg) - L))
        out[s:s + L, ch] = rng.normal(0, keep_level * sd[ch], L)
    return out


def powerline(emg, rng, fs=C.FS, snr_db=10.0, freq=50.0):
    t = np.arange(len(emg)) / fs
    sig_p = (emg ** 2).mean(0)
    noise_p = sig_p / 10 ** (snr_db / 10)
    phase = rng.uniform(0, 2 * np.pi, emg.shape[1])
    hum = np.sqrt(noise_p) * np.sqrt(2) * 0.7 * np.sin(2 * np.pi * freq * t[:, None] + phase)
    white = rng.normal(0, 1, emg.shape) * np.sqrt(noise_p * 0.3)
    return (emg + hum + white).astype(emg.dtype)


def motion_artifacts(emg, rng, fs=C.FS, per_min=6, amp=3.0, dur_s=0.3):
    out = emg.copy().astype(np.float64)
    n = int(len(emg) / fs / 60 * per_min)
    sos = butter(2, [1, 15], btype="band", fs=fs, output="sos")
    L = int(dur_s * fs)
    sd = emg.std(0)
    for s in rng.integers(0, len(emg) - L, n):
        burst = sosfilt(sos, rng.normal(0, 1, (L * 3, emg.shape[1])), axis=0)[L:2 * L]
        burst *= np.hanning(L)[:, None] / (burst.std(0) + 1e-12)
        out[s:s + L] += amp * sd * burst
    return out.astype(emg.dtype)


def fatigue(emg, fs=C.FS, freq_scale_end=0.75, gain_end=1.4, block_s=0.25):
    """Median frequency drifts down and amplitude up linearly over the recording."""
    out = np.empty_like(emg)
    B = int(block_s * fs)
    n_blocks = int(np.ceil(len(emg) / B))
    for i in range(n_blocks):
        seg = emg[i * B:(i + 1) * B].astype(np.float64)
        prog = i / max(1, n_blocks - 1)
        s = 1 - (1 - freq_scale_end) * prog
        g = 1 + (gain_end - 1) * prog
        X = np.fft.rfft(seg, axis=0)
        k = np.arange(X.shape[0])
        src = np.clip(np.round(k / s).astype(int), 0, X.shape[0] - 1)
        Y = X[src] * (k / s < X.shape[0])[:, None]
        Y *= np.sqrt(1 / s)  # keep power roughly constant before the gain
        out[i * B:(i + 1) * B] = (g * np.fft.irfft(Y, n=len(seg), axis=0)).astype(emg.dtype)
    return out


def apply(condition, emg, seed=0):
    rng = np.random.default_rng(seed)
    if condition == "clean":
        return emg
    if condition == "shift_half":
        return electrode_shift(emg, 0.5)
    if condition == "shift_one":
        return electrode_shift(emg, 1.0)
    if condition == "gain_drift":
        return gain_drift(emg, rng)
    if condition == "dropout":
        return channel_dropout(emg, rng)
    if condition == "liftoff":
        return intermittent_dropout(emg, rng)
    if condition == "noise":
        return powerline(emg, rng)
    if condition == "motion":
        return motion_artifacts(emg, rng)
    if condition == "fatigue":
        return fatigue(emg)
    if condition == "combined":
        x = electrode_shift(emg, 0.5)
        x = gain_drift(x, rng, 0.8, 1.2)
        x = fatigue(x, freq_scale_end=0.85, gain_end=1.2)
        return powerline(x, rng, snr_db=15)
    raise ValueError(condition)


CONDITIONS = ["clean", "shift_half", "shift_one", "gain_drift", "dropout", "liftoff",
              "noise", "motion", "fatigue", "combined"]
