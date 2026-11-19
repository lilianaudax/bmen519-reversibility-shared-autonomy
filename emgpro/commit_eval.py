"""Evaluate confirm/abandon policies on task streams stitched from test data.

Streams (all windows come from the test repetitions only):
  task trials  rest -> grasp (close, hold) -> open (release) -> rest
               closing from empty is reversible; opening/regripping while
               holding is irreversible.  During the hold an OPEN proposal is
               wrong; during the release it is right.  That is where the
               reversibility criterion matters most.
  free trials  rest -> point / wrist rotation -> rest with an empty hand
               (all proposals reversible).

Every proposal is scored against the user's intent (mode of the intent label
over the first EVAL_W windows of the proposal):
  confirm & correct   good
  confirm & wrong     error (irreversible if the action could not be undone)
  abandon & wrong     good abandonment
  abandon & correct   wrongful abandonment (lost / delayed action)
A proposal put to the user (escalate policy) is scored the same way by its
final decision, and additionally costs C.ESC.ask_cost (the interruption).
"""
import copy

import numpy as np
import pandas as pd

from . import config as C
from . import simulate as S

EVAL_W = 6          # windows (300 ms) used to define the intent of a proposal
LOW_CONF = 0.8      # a proposal is "low confidence" if its first p < LOW_CONF
EVAL_MISS_COST = 2.0  # cost of abandoning a correct action (for the eval cost)
LIFT_W = C.CTRL.lift_windows  # a grasp counts as "holding" once lifted


def build_streams(y, t, rec, rep):
    streams = []
    for tr in S.build_trials(y, t, rec, rep):
        parts = [tr["pre"], tr["grip"], tr["release"], tr["post"]]
        intents = [C.REST, tr["grasp"], C.OPEN, C.REST]
        idx = np.concatenate(parts)
        intent = np.concatenate([np.full(len(p), i) for p, i in zip(parts, intents)])
        b = np.cumsum([len(p) for p in parts])
        streams.append(dict(kind="task", idx=idx, intent=intent, bounds=b, grasp=tr["grasp"]))
    for sg in S._segments(y, t, rec, rep):
        if sg["label"] in C.WRIST or C.CLASS_KIND[sg["label"]] == "posture":
            parts = [sg["pre"], sg["move"], sg["post"]]
            intents = [C.REST, sg["label"], C.REST]
            streams.append(dict(kind="free", idx=np.concatenate(parts),
                                intent=np.concatenate([np.full(len(p), i) for p, i in zip(parts, intents)]),
                                bounds=np.cumsum([len(p) for p in parts])))
    return streams


def _trial_outcome(post, bounds, grasp):
    P, G, R = bounds[0], bounds[1], bounds[2]
    if np.any(np.isin(post[:P], C.GRASPS)):
        return "premature"
    deadline = int(C.CTRL.grasp_deadline_s / S.DT)
    held_at, holding = None, None
    run = 0
    for j in range(P, G):
        if post[j] in C.GRASPS and (holding is None or post[j] == holding):
            run = run + 1 if post[j] == holding else 1
            holding = post[j]
            if run >= LIFT_W and j - P < deadline + LIFT_W:
                held_at = j
                break
        else:
            run, holding = 0, None
    if held_at is None:
        return "miss"
    if np.any(post[held_at:G] != holding):
        return "drop"
    rdead = min(R, G + int(C.CTRL.release_deadline_s / S.DT))
    if np.any(post[G:rdead] == C.OPEN):
        return "success" if holding == grasp else "success_wrong_grip"
    return "stuck"


def run_policy(q, streams, policy, seed=0):
    events, outcomes, n_win = [], [], 0
    for k, st in enumerate(streams):
        ctrl = copy.deepcopy(policy)
        ctrl.reset(C.OPEN)
        ctrl.rng = np.random.default_rng([seed, k])  # simulated user's answers
        it = st["intent"]
        post = np.empty(len(st["idx"]), int)
        for j, i in enumerate(st["idx"]):
            ctrl.intent = int(it[j])   # only the escalate policy's simulated user reads this
            ctrl.step(q[i])
            post[j] = ctrl.posture
        n_win += len(st["idx"])
        for ev in ctrl.events:
            w = it[ev["start"]:ev["start"] + EVAL_W]
            ev["intent"] = int(np.bincount(w).argmax())
            ev["correct"] = ev["action"] == ev["intent"]
            ev["kind"] = st["kind"]
            events.append(ev)
        if st["kind"] == "task":
            outcomes.append(_trial_outcome(post, st["bounds"], st["grasp"]))
    return pd.DataFrame(events), outcomes, n_win * S.DT / 60


def _rate(num, den):
    return float(num.sum() / den.sum()) if den.sum() else np.nan


def summarize(ev, outcomes, minutes):
    if ev.empty:
        return {}
    conf, ab = ev.decision == "confirm", ev.decision == "abandon"
    cor, rev = ev.correct.astype(bool), ev.reversible.astype(bool)
    low = ev.conf0 < LOW_CONF
    out = dict(
        minutes=minutes, proposals=len(ev), low_conf_share=float(low.mean()),
        irrev_errors_per_min=float((conf & ~rev & ~cor).sum() / minutes),
        rev_errors_per_min=float((conf & rev & ~cor).sum() / minutes),
        irrev_wrong_confirmed=_rate(conf & ~rev & ~cor, ~rev & ~cor),
        rev_wrong_confirmed=_rate(conf & rev & ~cor, rev & ~cor),
        wrongful_abandon=_rate(ab & cor, cor),
        wrongful_abandon_irrev=_rate(ab & cor & ~rev, cor & ~rev),
        wrongful_abandon_rev=_rate(ab & cor & rev, cor & rev),
        low_irrev_wrong_confirmed=_rate(conf & ~rev & ~cor & low, ~rev & ~cor & low),
        low_wrongful_abandon=_rate(ab & cor & low, cor & low),
        low_rev_wrong_confirmed=_rate(conf & rev & ~cor & low, rev & ~cor & low),
        undo_per_min=float(ev.undone.sum() / minutes),
        asks_per_min=float(ev.asked.sum() / minutes),
        ask_share_irrev=_rate(ev.asked & ~rev, ~rev),
        ask_user_confirmed=_rate(ev.asked & (ev.user_confirmed == True), ev.asked),  # noqa: E712
        latency_ms=float(np.median(ev.loc[cor & (ev.applied_at > 0), "applied_at"]) * S.DT * 1000)
        if (cor & (ev.applied_at > 0)).any() else np.nan,
    )
    err_cost = np.where(rev, C.COSTS.spurious, np.where(ev.action == C.OPEN, C.COSTS.drop, C.COSTS.regrip))
    cost = ((conf & ~cor) * err_cost + (ab & cor) * EVAL_MISS_COST
            + (ev.undone & ~cor) * 0.25 * err_cost + ev.asked * C.ESC.ask_cost)
    out["eval_cost_per_min"] = float(cost.sum() / minutes)
    n = max(1, len(outcomes))
    for o in S.OUTCOMES:
        out[f"bbt_{o}"] = outcomes.count(o) / n
    return out
