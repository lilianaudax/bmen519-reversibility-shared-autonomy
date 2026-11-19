"""Time-domain sEMG features (Hudgins set + RMS), computed causally per window."""
import numpy as np

FEATURE_NAMES = ["logMAV", "logWL", "ZC", "SSC", "logRMS"]


def extract_features(emg, ends, win, chunk=2048, eps=1e-10):
    """emg: (N, ch); ends: window end indices (inclusive). Returns (n, ch*5)."""
    n_ch = emg.shape[1]
    out = np.empty((len(ends), n_ch * len(FEATURE_NAMES)), dtype=np.float32)
    offs = np.arange(-win + 1, 1)
    for s in range(0, len(ends), chunk):
        e = ends[s:s + chunk]
        w = emg[e[:, None] + offs[None, :]].astype(np.float64)  # (n, win, ch)
        w = w - w.mean(axis=1, keepdims=True)
        d = np.diff(w, axis=1)
        mav = np.abs(w).mean(1)
        wl = np.abs(d).sum(1)
        zc = (np.diff(np.signbit(w), axis=1)).sum(1) / win
        ssc = (d[:, 1:] * d[:, :-1] < 0).sum(1) / win
        rms = np.sqrt((w ** 2).mean(1))
        out[s:s + chunk] = np.concatenate(
            [np.log(mav + eps), np.log(wl + eps), zc, ssc, np.log(rms + eps)],
            axis=1)
    return out
