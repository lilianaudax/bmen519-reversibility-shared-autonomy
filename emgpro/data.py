"""Loading Ninapro DB2 .mat files, label mapping, splits and windowing."""
import glob
import os
import re
from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat

from . import config as C
from .features import extract_features


@dataclass
class Recording:
    """One exercise file of one subject (continuous, never windowed across)."""
    subject: int
    exercise: int
    emg: np.ndarray        # (N, n_channels) float32
    movement: np.ndarray   # (N,) DB2 global movement id, 0 = rest
    rep: np.ndarray        # (N,) repetition 1..6 (rest assigned, see below)

    @property
    def cls(self):
        """Map DB2 ids to class indices of the gesture set; OTHER for the rest."""
        lut = np.full(int(self.movement.max()) + 1, C.OTHER, dtype=int)
        for k, mid in enumerate(C.CLASS_IDS):
            if mid < len(lut):
                lut[mid] = k
        return lut[self.movement]


_OFFSETS = {1: 0, 2: 17, 3: 40}


def _global_ids(stim, exercise):
    """DB2 files may use exercise-local (1..23) or global (18..40) ids."""
    stim = stim.astype(int).ravel()
    off = _OFFSETS.get(exercise, 0)
    moving = stim[stim > 0]
    if off and moving.size and moving.max() <= {2: 23, 3: 9}[exercise]:
        stim = np.where(stim > 0, stim + off, 0)
    return stim


def _assign_rest_reps(movement, rep):
    """Rest samples carry repetition 0 in Ninapro. Split every rest period in
    half: the first half goes to the repetition before it, the second half to
    the repetition after it.  Rest is then split by repetition like everything
    else (no leakage), and every movement in a split starts from real rest."""
    rep = rep.astype(int).ravel().copy()
    rep[movement == 0] = 0
    n = len(rep)
    ar = np.arange(n)
    has = rep > 0
    prev_i = np.maximum.accumulate(np.where(has, ar, -1))
    next_i = np.minimum.accumulate(np.where(has, ar, n)[::-1])[::-1]
    out = rep.copy()
    rest = ~has
    p, q = prev_i[rest], next_i[rest]
    pos = ar[rest]
    prev_rep = np.where(p >= 0, rep[np.clip(p, 0, n - 1)], 0)
    next_rep = np.where(q < n, rep[np.clip(q, 0, n - 1)], 0)
    first_half = (p >= 0) & ((q >= n) | (pos - p <= q - pos))
    val = np.where(first_half, prev_rep, next_rep)
    val = np.where(val == 0, np.maximum(prev_rep, next_rep), val)
    out[rest] = np.where(val == 0, 1, val)
    return out


_NEEDED = ["emg", "subject", "exercise", "stimulus", "restimulus",
           "repetition", "rerepetition"]


def load_recording(path):
    # Real DB2 files also hold glove / accelerometer / inclinometer data
    # (~3x the size of the EMG); load only what the pipeline uses.
    m = loadmat(path, variable_names=_NEEDED)
    ex = int(np.ravel(m.get("exercise", [[0]]))[0]) or int(
        re.search(r"_E(\d)", os.path.basename(path)).group(1))
    subj = int(np.ravel(m.get("subject", [[0]]))[0]) or int(
        re.search(r"S(\d+)_", os.path.basename(path)).group(1))
    lab_key = "restimulus" if "restimulus" in m else "stimulus"
    rep_key = "rerepetition" if "rerepetition" in m else "repetition"
    # some DB2 files have label vectors one sample shorter than the EMG
    n = min(len(m["emg"]), len(m[lab_key]), len(m[rep_key]))
    movement = _global_ids(m[lab_key][:n], ex)
    rep = _assign_rest_reps(movement, m[rep_key][:n])
    emg = m["emg"][:n, C.CHANNELS].astype(np.float32)
    return Recording(subj, ex, emg, movement, rep)


_FNAME = re.compile(r"^S(\d+)_E(\d)_A1\.mat$", re.IGNORECASE)


def _index_files(data_dir):
    """{subject: {exercise: path}} for every S<n>_E<k>_A1.mat under data_dir
    (any folder layout, e.g. data_dir/DB2_s1/S1_E1_A1.mat)."""
    idx = {}
    for p in sorted(glob.glob(os.path.join(data_dir, "**", "*.mat"), recursive=True)):
        m = _FNAME.match(os.path.basename(p))
        if m:
            idx.setdefault(int(m.group(1)), {}).setdefault(int(m.group(2)), p)
    return idx


def discover_subjects(data_dir, exercises=(1, 2)):
    """Subjects that have every required exercise file; reports incomplete ones."""
    idx = _index_files(data_dir)
    ok = sorted(s for s, ex in idx.items() if set(exercises) <= set(ex))
    for s in sorted(set(idx) - set(ok)):
        missing = sorted(set(exercises) - set(idx[s]))
        print(f"  skipping subject {s}: missing exercise file(s) {missing}", flush=True)
    return ok


def find_subject_files(data_dir, subject, exercises=(1, 2)):
    files = _index_files(data_dir).get(subject, {})
    out = []
    for ex in exercises:
        if ex not in files:
            raise FileNotFoundError(f"S{subject}_E{ex}_A1.mat not under {data_dir}")
        out.append(files[ex])
    return out


@dataclass
class Windows:
    X: np.ndarray       # (n, n_features)
    y: np.ndarray       # class index (OTHER = -1)
    rep: np.ndarray
    t: np.ndarray       # window end sample (causal label = label at end)
    rec: np.ndarray     # recording index (streams never cross recordings)


def window_ends(n_samples):
    return np.arange(C.WIN, n_samples + 1, C.STEP) - 1


def make_windows(recordings, reps=None, emg_override=None, keep_other=False):
    """Window recordings and keep those whose repetition is in `reps`.

    emg_override: optional list of (corrupted) emg arrays, one per recording.
    keep_other: keep windows of movements outside the gesture set
    (needed for the pseudo-online replay, dropped for training).
    """
    parts = []
    for i, r in enumerate(recordings):
        emg = r.emg if emg_override is None else emg_override[i]
        ends = window_ends(len(emg))
        y = r.cls[ends]
        rp = r.rep[ends]
        keep = np.ones(len(ends), bool)
        if reps is not None:
            keep &= np.isin(rp, reps)
        if not keep_other:
            keep &= y != C.OTHER
        ends = ends[keep]
        X = extract_features(emg, ends, C.WIN)
        parts.append(Windows(X, y[keep], rp[keep], ends, np.full(len(ends), i)))
    cat = lambda f: np.concatenate([getattr(p, f) for p in parts])
    return Windows(cat("X"), cat("y"), cat("rep"), cat("t"), cat("rec"))
