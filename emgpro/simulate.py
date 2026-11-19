"""Offline closed-loop evaluation (no live data needed).

1. replay():   pseudo-online replay of the recorded test repetitions, in time
               order, through classifier -> calibration -> controller.
2. box_and_blocks():  simulated pick-and-place trials stitched from recorded
               test segments: rest -> grasp (hold) -> open -> rest, driving a
               virtual hand state machine.  Drops = irreversible errors.

Limitation: the user cannot see the hand and adapt, as they would in a real
closed loop, so these numbers are a proxy for, not a substitute of, a live test.
"""
import copy

import numpy as np

from . import config as C
from .decision import cost

DT = C.STEP / C.FS  # seconds per decision
GRACE_S = 0.5       # tolerance after a movement ends before counting false activations


def _chunks(t, rec):
    """Split a window stream into contiguous chunks (same recording, no gaps)."""
    brk = np.where((np.diff(t) != C.STEP) | (np.diff(rec) != 0))[0] + 1
    return np.split(np.arange(len(t)), brk)


def _runs(y):
    """(start, end_exclusive, label) runs of a label sequence."""
    brk = np.where(np.diff(y) != 0)[0] + 1
    starts = np.r_[0, brk]; ends = np.r_[brk, len(y)]
    return list(zip(starts, ends, y[starts]))


def replay(q, y, t, rec, controller):
    """Returns a dict of pseudo-online metrics."""
    ctrl = copy.deepcopy(controller)
    rest_time = other_time = 0.0
    fa_rest = fa_other = 0
    total_cost = 0.0
    seg_detect, seg_lat, seg_wrong, seg_flicker = [], [], [], []
    grasp_segs = drops = 0
    for idx in _chunks(t, rec):
        ctrl.reset(C.OPEN)
        cmds = np.empty(len(idx), int); post_before = np.empty(len(idx), int)
        post_after = np.empty(len(idx), int)
        for j, i in enumerate(idx):
            post_before[j] = ctrl.posture
            cmds[j] = ctrl.step(q[i])
            post_after[j] = ctrl.posture
            total_cost += cost(cmds[j], y[i], post_before[j])
        # an "event" = a command that actually moves something
        event = (cmds != C.REST) & ((cmds != post_before) | np.isin(cmds, C.WRIST))
        yy = y[idx]
        for s, e, lab in _runs(yy):
            if lab in (C.REST, C.OTHER) and s > 0:
                # label-boundary tolerance: ignore the first GRACE_S after a
                # movement ends (the decision lags the label by design)
                s_eval = min(e, s + int(GRACE_S / DT))
            else:
                s_eval = s
            ev_all = np.where(event[s_eval:e])[0]
            dur = (e - s_eval) * DT
            if lab == C.REST:
                rest_time += dur; fa_rest += len(ev_all); continue
            if lab == C.OTHER:
                other_time += dur; fa_other += len(ev_all); continue
            ev = np.where(event[s:e])[0]
            good = ev[cmds[s:e][ev] == lab]
            already = post_before[s] == lab and lab not in C.WRIST
            seg_detect.append(bool(len(good)) or already)
            if len(good):
                seg_lat.append((good[0] + 1) * DT * 1000)
            seg_wrong.append(int((cmds[s:e][ev] != lab).sum()))
            seg_flicker.append(max(0, len(ev) - 1))
            if lab in C.GRASPS:
                grasp_segs += 1
                held = np.where(post_after[s:e] == lab)[0]
                if len(held) and np.any(post_after[s:e][held[0]:] != lab):
                    drops += 1
    minutes = len(t) * DT / 60
    return dict(
        detect_rate=float(np.mean(seg_detect)) if seg_detect else np.nan,
        latency_ms_median=float(np.median(seg_lat)) if seg_lat else np.nan,
        wrong_events_per_movement=float(np.mean(seg_wrong)) if seg_wrong else np.nan,
        flicker_per_movement=float(np.mean(seg_flicker)) if seg_flicker else np.nan,
        false_act_per_min_rest=fa_rest / max(rest_time / 60, 1e-9),
        false_act_per_min_untrained=(fa_other / (other_time / 60)) if other_time else np.nan,
        drop_rate=drops / grasp_segs if grasp_segs else np.nan,
        cost_per_min=total_cost / minutes,
    )


# --------------------------------------------------------------------------
# Simulated Box and Blocks
# --------------------------------------------------------------------------
def _segments(y, t, rec, rep):
    """Movement segments plus the rest that precedes/follows them."""
    segs = []
    for idx in _chunks(t, rec):
        for s, e, lab in _runs(y[idx]):
            if lab in (C.REST, C.OTHER):
                continue
            pre = idx[max(0, s - int(1.0 / DT)):s]
            post = idx[e:e + int(1.0 / DT)]
            if len(pre) and np.all(y[pre] == C.REST):
                segs.append(dict(label=int(lab), rep=int(rep[idx[s]]),
                                 pre=pre, move=idx[s:e], post=post))
    return segs


def build_trials(y, t, rec, rep):
    segs = _segments(y, t, rec, rep)
    opens = [s for s in segs if s["label"] == C.OPEN]
    trials = []
    for g in [s for s in segs if s["label"] in C.GRASPS]:
        for o in opens:
            trials.append(dict(grasp=g["label"], pre=g["pre"], grip=g["move"],
                               release=o["move"], post=o["post"]))
    return trials


def run_trial(q, tr, controller):
    ctrl = copy.deepcopy(controller); ctrl.reset(C.OPEN)
    for i in tr["pre"]:
        ctrl.step(q[i])
        if ctrl.posture in C.GRASPS:
            return "premature"
    holding = None
    deadline = int(C.CTRL.grasp_deadline_s / DT)
    for j, i in enumerate(tr["grip"]):
        ctrl.step(q[i])
        if holding is None:
            if ctrl.posture in C.GRASPS and j < deadline:
                holding = ctrl.posture
        elif ctrl.posture != holding:
            return "drop"
    if holding is None:
        return "miss"
    rdead = int(C.CTRL.release_deadline_s / DT)
    for j, i in enumerate(tr["release"][:rdead]):
        ctrl.step(q[i])
        if ctrl.posture == C.OPEN:
            return "success" if holding == tr["grasp"] else "success_wrong_grip"
    return "stuck"


OUTCOMES = ["success", "success_wrong_grip", "drop", "miss", "stuck", "premature"]


def box_and_blocks(q, y, t, rec, rep, controller):
    trials = build_trials(y, t, rec, rep)
    out = [run_trial(q, tr, controller) for tr in trials]
    n = max(1, len(out))
    dur_min = sum((len(tr["pre"]) + len(tr["grip"]) + min(len(tr["release"]),
                   int(C.CTRL.release_deadline_s / DT))) * DT for tr in trials) / 60
    res = {f"bbt_{o}": out.count(o) / n for o in OUTCOMES}
    res["bbt_trials"] = len(out)
    res["bbt_transfers_per_min"] = (out.count("success") + out.count("success_wrong_grip")) / max(dur_min, 1e-9)
    return res
