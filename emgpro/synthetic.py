"""Synthetic stand-in for Ninapro DB2 files (same .mat layout and protocol).

Only for testing the pipeline end to end. Numbers produced on this data
say nothing about real performance.
"""
import numpy as np
from scipy.io import savemat
from scipy.signal import butter, sosfilt

from . import config as C

N_MOV = {1: 17, 2: 23, 3: 9}
MOVE_S, REST_S, N_REPS = 5.0, 3.0, 6


def _patterns(rng, n, n_ch):
    base = rng.gamma(2.0, 0.5, n_ch)
    pats = np.abs(base + rng.normal(0, 0.9, (n, n_ch)))
    return pats / pats.mean(1, keepdims=True)


def make_exercise(subject, exercise, rng, fs=C.FS, n_ch=12, local_ids=True):
    n_mov = N_MOV[exercise]
    pats = _patterns(rng, n_mov + 1, n_ch)
    open_pat = _patterns(np.random.default_rng(1000 + subject), 1, n_ch)[0]
    seg = int((MOVE_S + REST_S) * fs)
    N = int(REST_S * fs) + n_mov * N_REPS * seg
    stim = np.zeros(N, np.int16); restim = np.zeros(N, np.int16)
    rep = np.zeros(N, np.int16); rerep = np.zeros(N, np.int16)
    env = np.zeros((N, n_ch))
    t0 = int(REST_S * fs)
    ramp = int(0.4 * fs)
    for m in range(1, n_mov + 1):
        for r in range(1, N_REPS + 1):
            a, b = t0, t0 + int(MOVE_S * fs)
            stim[a:b] = m; rep[a:b] = r
            on = a + int(rng.uniform(0.1, 0.5) * fs)
            off = b - int(rng.uniform(0.0, 0.6) * fs)
            restim[on:off] = m; rerep[on:off] = r
            L = off - on
            shape = np.ones(L)
            shape[:ramp] = np.linspace(0, 1, ramp)
            shape[-ramp:] = np.linspace(1, 0, ramp)
            gid = m + (17 if exercise == 2 else 40 if exercise == 3 else 0)
            p = pats[m] * rng.uniform(0.75, 1.25) + rng.normal(0, 0.3, n_ch)
            p = np.clip(p, 0.05, None)
            e = shape[:, None] * p[None, :]
            if gid in C.CLASS_IDS and C.CLASS_KIND[C.CLASS_IDS.index(gid)] == "grasp":
                # pre-shaping (opening) then holding with lower effort
                k = int(0.6 * fs)
                mix = np.linspace(1, 0, k)[:, None]
                e[:k] = shape[:k, None] * (mix * open_pat + (1 - mix) * p)
                e[k + int(fs):] *= 0.65
            env[on:off] = e
            t0 += seg
    noise = rng.standard_normal((N, n_ch))
    sos = butter(4, [20, 450], btype="band", fs=fs, output="sos")
    carrier = sosfilt(sos, noise, axis=0)
    carrier /= carrier.std(0)
    mixing = np.eye(n_ch) * 0.8
    for i in range(8):
        mixing[i, (i + 1) % 8] = mixing[i, (i - 1) % 8] = 0.15
    emg = (carrier * (0.05 + env)) @ mixing.T * 2e-5
    if local_ids:
        out_stim, out_restim = stim, restim
    else:
        off = {1: 0, 2: 17, 3: 40}[exercise]
        out_stim = np.where(stim > 0, stim + off, 0)
        out_restim = np.where(restim > 0, restim + off, 0)
    return dict(subject=subject, exercise=exercise, emg=emg.astype(np.float32),
                stimulus=out_stim[:, None], restimulus=out_restim[:, None],
                repetition=rep[:, None], rerepetition=rerep[:, None])


def write_subject(out_dir, subject, exercises=(1, 2), seed=0):
    import os
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed + subject)
    for ex in exercises:
        d = make_exercise(subject, ex, rng)
        savemat(os.path.join(out_dir, f"S{subject}_E{ex}_A1.mat"), d,
                do_compression=True)
