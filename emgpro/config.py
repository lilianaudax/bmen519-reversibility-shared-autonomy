"""Scope definition: sensors, gesture set, action types, cost matrix, splits.

Everything a reader might want to change about the *problem* lives here,
so the rest of the code stays generic.
"""
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Sensors / signal
# --------------------------------------------------------------------------
FS = 2000                      # DB2 sEMG sampling rate (Hz)
RING_CHANNELS = list(range(8))  # electrodes equally spaced around the forearm
ALL_CHANNELS = list(range(12))  # + flexor/extensor digitorum + biceps/triceps
CHANNELS = ALL_CHANNELS         # set to RING_CHANNELS for a socket-like setup

WINDOW_MS = 200                # analysis window
STEP_MS = 50                   # decision rate = 20 Hz
WIN = int(FS * WINDOW_MS / 1000)
STEP = int(FS * STEP_MS / 1000)

# --------------------------------------------------------------------------
# Gesture set (DB2 global movement IDs: E1 = 1-17, E2 = 18-40, E3 = 41-49)
#   Exercise B (E1): 5 = abduction of all fingers (open hand), 7 = index
#   pointing, 9 = wrist supination, 10 = wrist pronation (middle-finger axis)
#   Exercise C (E2): 18 = large diameter (power) grasp, 30 = tripod grasp,
#   32 = tip pinch, 34 = lateral (key) grasp
# Verified against the official Ninapro movement figure
# (ninapro.hevs.ch/figures/SData_Movements.png; Atzori et al. 2014):
#   B5 "Abduction of all fingers", B7 "Pointing index",
#   B9 "Wrist supination (axis: middle finger)",
#   B10 "Wrist pronation (axis: middle finger)",
#   C1 (=18) "Large diameter grasp", C13 (=30) "Tripod grasp",
#   C15 (=32) "Tip pinch grasp", C17 (=34) "Lateral grasp".
# Global numbering (E2 = 18-40) confirmed in the S1 data files.
# --------------------------------------------------------------------------
# kind: rest | open | grasp | posture | wrist
GESTURES = [
    # name,       DB2 id, kind
    ("REST",      0,  "rest"),
    ("OPEN",      5,  "open"),
    ("POWER",     18, "grasp"),
    ("TRIPOD",    30, "grasp"),
    ("TIP_PINCH", 32, "grasp"),
    ("LATERAL",   34, "grasp"),
    ("POINT",     7,  "posture"),
    ("SUPINATE",  9,  "wrist"),
    ("PRONATE",   10, "wrist"),
]
CLASS_NAMES = [g[0] for g in GESTURES]
CLASS_IDS = [g[1] for g in GESTURES]
CLASS_KIND = [g[2] for g in GESTURES]
N_CLASSES = len(GESTURES)
REST = 0
OPEN = CLASS_NAMES.index("OPEN")
OTHER = -1  # a DB2 movement outside the gesture set (should be ignored)

GRASPS = [i for i, k in enumerate(CLASS_KIND) if k == "grasp"]
WRIST = [i for i, k in enumerate(CLASS_KIND) if k == "wrist"]
POSTURE_CHANGING = [i for i, k in enumerate(CLASS_KIND)
                    if k in ("open", "grasp", "posture")]

# --------------------------------------------------------------------------
# Repetition-based splits (no window from one repetition in two splits)
# --------------------------------------------------------------------------
TRAIN_REPS = [1, 3, 4]
CALIB_REPS = [6]     # temperature scaling + threshold selection
TEST_REPS = [2, 5]   # the standard Ninapro test repetitions

# --------------------------------------------------------------------------
# Cost matrix (reversibility).  C(action, true_intent, current_posture)
# "action" = the command the controller executes; REST means "do nothing".
# --------------------------------------------------------------------------
@dataclass
class Costs:
    delay: float = 0.5          # per window, wanted to act but did nothing
    spurious: float = 1.0       # moved while user was resting (reversible)
    wrong_free: float = 2.0     # wrong movement, hand not holding anything
    wrist_while_holding: float = 2.0  # unexpected rotation with object
    regrip: float = 10.0        # switched grasp while holding (likely drop)
    drop: float = 20.0          # opened while holding (object dropped)


COSTS = Costs()


@dataclass
class ControllerParams:
    vote_k: int = 5             # majority-vote baseline window count
    tau: float = 0.7            # confidence-threshold baseline
    dwell_reversible: int = 2   # consecutive agreeing windows to act
    dwell_irreversible: int = 5  # ... to leave a grasp while holding
    grasp_deadline_s: float = 2.0  # sim. Box & Blocks: time to close
    release_deadline_s: float = 3.0
    lift_windows: int = 6       # a closed grasp counts as holding (lifted)
                                # after 300 ms; before that it can be corrected


CTRL = ControllerParams()


# --------------------------------------------------------------------------
# Escalation: hand authority back to the user (commit.py, mode "escalate")
# An irreversible action the controller is not sure enough about, but that the
# user keeps requesting, is not decided by the controller: the hand prompts the
# user (e.g. a vibration cue) and waits for an explicit confirmation gesture
# (e.g. a brief co-contraction).  DB2 has no confirmation gesture, so the
# user's answer is simulated from the true intent with the parameters below.
# --------------------------------------------------------------------------
@dataclass
class EscalationParams:
    persist_windows: int = 10    # request must persist 500 ms before asking
    min_evidence: float = 0.3    # ... with mean evidence >= this (not noise)
    answer_windows: int = 12     # cue + user response + detection: 600 ms
    p_confirm: float = 0.9       # P(confirmation detected | user wants it)
    p_false_confirm: float = 0.05  # P(confirmation detected | user does not)
    cooldown_windows: int = 40   # no new prompt within 2 s of an unanswered one
    ask_cost: float = 1.0        # evaluation cost of interrupting the user


ESC = EscalationParams()
