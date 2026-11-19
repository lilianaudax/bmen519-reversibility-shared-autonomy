"""Decision layer: turns a stream of calibrated class probabilities into commands.

Command = class index; REST means "do nothing" (motors stop, posture kept).
The hand has a posture (OPEN, a grasp, POINT).  If the posture is a grasp we
assume it may be holding an object, so leaving it is the irreversible action.
"""
from collections import deque

import numpy as np

from . import config as C


def cost(a, y, posture, k=C.COSTS):
    """Cost of executing command `a` when the user intends `y` (OTHER -> REST)."""
    if y == C.OTHER:
        y = C.REST
    holding = posture in C.GRASPS
    no_change = a == C.REST or (a == posture and a not in C.WRIST)
    if no_change:
        return 0.0 if (y == C.REST or y == posture) else k.delay
    if a == y:
        return 0.0
    leaves_grasp = holding and a in C.POSTURE_CHANGING and y != C.OPEN
    if leaves_grasp:
        return k.drop if a == C.OPEN else k.regrip
    if holding and a in C.WRIST:
        return k.wrist_while_holding
    return k.spurious if y == C.REST else k.wrong_free


def cost_matrix(posture):
    """M[a, y] for the current posture."""
    K = C.N_CLASSES
    return np.array([[cost(a, y, posture) for y in range(K)] for a in range(K)])


_CM = {p: cost_matrix(p) for p in range(C.N_CLASSES)}


class Controller:
    name = "base"

    def reset(self, posture=C.OPEN):
        self.posture = posture

    def _execute(self, a):
        if a != C.REST and a in C.POSTURE_CHANGING:
            self.posture = a
        return a

    def step(self, p):
        raise NotImplementedError


class Argmax(Controller):
    name = "argmax"

    def step(self, p):
        return self._execute(int(np.argmax(p)))


class MajorityVote(Controller):
    name = "vote"

    def __init__(self, k=C.CTRL.vote_k):
        self.k = k

    def reset(self, posture=C.OPEN):
        super().reset(posture)
        self.buf = deque(maxlen=self.k)

    def step(self, p):
        self.buf.append(int(np.argmax(p)))
        return self._execute(int(np.bincount(self.buf).argmax()))


class Threshold(Controller):
    """Reject (do nothing) when max probability < tau."""
    name = "reject"

    def __init__(self, tau=C.CTRL.tau):
        self.tau = tau

    def step(self, p):
        a = int(np.argmax(p))
        return self._execute(a if p[a] >= self.tau else C.REST)


class CostAware(Controller):
    """Minimum expected cost under the posture-dependent cost matrix, with
    "do nothing" always available, and longer evidence (dwell) required for
    irreversible transitions (leaving a grasp)."""
    name = "cost_aware"

    def __init__(self, dwell_rev=C.CTRL.dwell_reversible,
                 dwell_irrev=C.CTRL.dwell_irreversible):
        self.dwell_rev, self.dwell_irrev = dwell_rev, dwell_irrev

    def reset(self, posture=C.OPEN):
        super().reset(posture)
        self.cand, self.count = C.REST, 0

    def _irreversible(self, a):
        return self.posture in C.GRASPS and a in C.POSTURE_CHANGING and a != self.posture

    def step(self, p):
        a = int(np.argmin(_CM[self.posture] @ p))
        if a == C.REST or (a == self.posture and a not in C.WRIST):
            self.cand, self.count = C.REST, 0
            return C.REST
        self.count = self.count + 1 if a == self.cand else 1
        self.cand = a
        need = self.dwell_irrev if self._irreversible(a) else self.dwell_rev
        if self.count >= need:
            return self._execute(a)
        return C.REST


def make_controllers():
    return [Argmax(), MajorityVote(), Threshold(), CostAware()]
