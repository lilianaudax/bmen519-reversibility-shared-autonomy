"""Confirm-or-abandon decisions under low confidence, with reversibility as the
criterion, and escalation to the user when the controller should not decide.

Each time the classifier's top class is an actionable command that differs
from what the hand is already doing, the controller opens a *proposal*.  The
proposal ends in exactly one of two ways:

  CONFIRM  - the command is executed
  ABANDON  - the command is dropped (and, if it was started tentatively, undone)

and on the way it may be DELAYED (waiting for more evidence) or, in the
escalate policy, ASKED (authority handed to the user for an explicit yes/no).

Policies (same machinery, only the criterion differs):

  uniform      confirm when mean evidence >= tau, the same tau for every action
               (reversibility-blind baseline)
  reversible   confirm when mean evidence >= tau(a) = e(a) / (e(a) + lam),
               where e(a) is the cost of a wrong execution of a in the current
               state (small if reversible, large if irreversible) and lam is
               the cost of abandoning a correct action.  This is the Bayes
               decision rule: confirm iff (1-p) e(a) < p lam.
  tentative    as `reversible`, but reversible actions start immediately at
               tau(a) and are then either confirmed (mean evidence over the
               next W windows >= tent_confirm) or abandoned and undone.
               Irreversible actions are never started tentatively.
  escalate     as `tentative`, plus: an irreversible proposal that stays below
               tau(a) but persists (>= ESC.persist_windows with mean evidence
               >= ESC.min_evidence) is put to the user.  The hand holds still,
               prompts, and executes only on an explicit confirmation.  The
               resulting authority allocation:
                 reversible,   any confidence     -> device (act, undo if wrong)
                 irreversible, high confidence    -> device
                 irreversible, low, persistent    -> user (prompt + confirm)
                 irreversible, low, transient     -> abandon (likely noise)

The escalate policy needs the simulated user: before each step the evaluator
sets `ctrl.intent` (the user's true intent) and, after reset, `ctrl.rng`.
"""
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .decision import Controller

MODES = ("uniform", "reversible", "tentative", "escalate")


def reversibility(a, posture, since_change=10**9, k=C.COSTS):
    """(is_reversible, cost of executing `a` wrongly) in the current state.

    Reversibility is time dependent: a grasp that closed less than
    `lift_windows` ago has not lifted the object yet, so it can still be
    corrected cheaply.  Once holding, leaving the grasp is irreversible.
    """
    holding = posture in C.GRASPS and since_change >= C.CTRL.lift_windows
    if holding and a in C.POSTURE_CHANGING and a != posture:
        return False, (k.drop if a == C.OPEN else k.regrip)
    if holding and a in C.WRIST:
        return True, k.wrist_while_holding
    if a in C.GRASPS:
        return True, k.wrong_free   # wrong grip: correctable only until lift
    return True, k.spurious


@dataclass
class Proposal:
    action: int
    start: int
    posture: int
    reversible: bool
    err_cost: float
    conf0: float
    ev: list = field(default_factory=list)
    away: int = 0
    applied: bool = False
    applied_at: int = -1     # windows from proposal start to execution
    prev_posture: int = C.OPEN
    asked: bool = False      # put to the user (escalate policy)
    ask_left: int = 0        # windows until the user's answer arrives


class CommitController(Controller):
    def __init__(self, mode="reversible", tau=0.7, lam=2.0, W=6, t_max=20,
                 leave_k=2, tent_confirm=0.5, esc=C.ESC, name=None):
        assert mode in MODES
        self.mode, self.tau, self.lam = mode, tau, lam
        self.W, self.t_max, self.leave_k, self.tent_confirm = W, t_max, leave_k, tent_confirm
        self.esc = esc
        self.name = name or (f"uniform(tau={tau})" if mode == "uniform" else f"{mode}(lam={lam})")

    def reset(self, posture=C.OPEN):
        super().reset(posture)
        self.t = 0
        self.since = 10**9   # windows since the posture last changed
        self.pending = None
        self.motion = None   # an ongoing wrist rotation
        self.events = []
        self.no_ask_until = 0
        self.intent = None   # simulated user (escalate only), set by the evaluator
        self.rng = np.random.default_rng(0)

    # -- helpers ----------------------------------------------------------
    def threshold(self, prop):
        if self.mode == "uniform":
            return self.tau
        return prop.err_cost / (prop.err_cost + self.lam)

    def _noop(self, a):
        return a == C.REST or (a == self.posture and a not in C.WRIST)

    def _apply(self, a):
        if a in C.WRIST:
            self.motion = a
        else:
            if a != self.posture:
                self.since = 0
            self._execute(a)
        return a

    def _undo(self, pr):
        if self.posture != pr.prev_posture:
            self.since = 0
        self.posture = pr.prev_posture
        self.motion = None

    def _finish(self, decision, undone=False, user=None):
        p = self.pending
        self.events.append(dict(start=p.start, end=self.t, action=p.action,
                                posture=p.posture, reversible=p.reversible,
                                conf0=p.conf0, applied_at=p.applied_at, mean_ev=float(np.mean(p.ev[-self.W:])),
                                decision=decision, tentative=p.applied, undone=undone,
                                asked=p.asked, user_confirmed=user,
                                n_windows=len(p.ev)))
        self.pending = None

    def _should_ask(self, pr, m):
        e = self.esc
        return (self.mode == "escalate" and not pr.reversible
                and len(pr.ev) >= e.persist_windows and m >= e.min_evidence
                and self.t >= self.no_ask_until)

    def _user_answer(self, pr):
        """Simulated user: confirms (and is detected) with p_confirm if the
        prompted action is what they want now; a false confirmation is
        detected with p_false_confirm otherwise."""
        if self.intent is None:
            raise RuntimeError("escalate policy needs ctrl.intent (simulated user)")
        wants = self.intent == pr.action
        return bool(self.rng.random() < (self.esc.p_confirm if wants else self.esc.p_false_confirm))

    # -- main loop --------------------------------------------------------
    def step(self, p):
        cmd = self._step(p)
        self.since += 1
        return cmd

    def _step(self, p):
        a = int(np.argmax(p))
        cmd = C.REST
        pr = self.pending
        # waiting for the user's answer: the hand holds still, EMG decoding of
        # commands is suspended
        if pr is not None and pr.asked:
            pr.ask_left -= 1
            if pr.ask_left <= 0:
                if self._user_answer(pr):
                    pr.applied_at = len(pr.ev) + self.esc.answer_windows
                    cmd = self._apply(pr.action)
                    self._finish("confirm", user=True)
                else:
                    self.no_ask_until = self.t + self.esc.cooldown_windows
                    self._finish("abandon", user=False)
            self.t += 1
            return cmd
        if self.motion is not None:
            if a == self.motion and self.pending is None:
                self.t += 1
                return a
            self.motion = None
        if self.pending is None:
            if self._noop(a):
                self.t += 1
                return C.REST
            rev, e = reversibility(a, self.posture, self.since)
            self.pending = Proposal(a, self.t, self.posture, rev, e, float(p[a]))
        pr = self.pending
        pr.ev.append(float(p[pr.action]))
        pr.away = 0 if a == pr.action else pr.away + 1
        m = float(np.mean(pr.ev[-self.W:]))
        tau = self.threshold(pr)

        if self.mode in ("tentative", "escalate") and pr.reversible:
            if not pr.applied and m >= tau:
                pr.prev_posture = self.posture
                pr.applied = True
                pr.applied_at = len(pr.ev)
                cmd = self._apply(pr.action)
            elif pr.applied:
                cmd = pr.action if pr.action in C.WRIST and self.motion == pr.action else C.REST
            if pr.applied and len(pr.ev) >= self.W:
                if m >= self.tent_confirm:
                    self._finish("confirm")
                else:
                    self._undo(pr)
                    self._finish("abandon", undone=True)
            elif pr.away >= self.leave_k or len(pr.ev) >= self.t_max:
                if pr.applied:
                    self._undo(pr)
                self._finish("abandon", undone=pr.applied)
        else:
            if m >= tau:
                pr.applied_at = len(pr.ev)
                cmd = self._apply(pr.action)
                self._finish("confirm")
            elif self._should_ask(pr, m):
                pr.asked = True
                pr.ask_left = self.esc.answer_windows
            elif pr.away >= self.leave_k or len(pr.ev) >= self.t_max:
                self._finish("abandon")
        self.t += 1
        return cmd


def policy_grid():
    """Parameter sweeps that trace each policy's trade-off curve."""
    grid = []
    for tau in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]:
        grid.append(("uniform", CommitController("uniform", tau=tau)))
    for lam in [0.25, 0.5, 1, 2, 4, 8, 16, 32]:
        for mode in ("reversible", "tentative", "escalate"):
            grid.append((mode, CommitController(mode, lam=lam)))
    return grid
