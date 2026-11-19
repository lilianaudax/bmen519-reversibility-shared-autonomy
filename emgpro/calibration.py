"""Calibration (bias-corrected temperature scaling) and selective-prediction metrics."""
import numpy as np
from scipy.optimize import minimize

EPS = 1e-12


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class BCTS:
    """Bias-corrected temperature scaling (Alexandari et al., 2020).

    p_cal = softmax(log p / T + b).  T fixes over/under-confidence; the class
    bias b also corrects the REST prior, which was changed by downsampling
    REST in training.  Fit on the calibration repetition only.
    """

    def __init__(self, l2=1e-2):
        self.l2, self.T, self.b = l2, 1.0, None

    def fit(self, probs, y):
        z = np.log(probs + EPS)
        K = z.shape[1]

        def nll(theta):
            T = np.exp(theta[0]); b = theta[1:]
            q = _softmax(z / T + b)
            return -np.log(q[np.arange(len(y)), y] + EPS).mean() + self.l2 * (b ** 2).sum()

        res = minimize(nll, np.zeros(K + 1), method="L-BFGS-B")
        self.T, self.b = float(np.exp(res.x[0])), res.x[1:]
        return self

    def transform(self, probs):
        return _softmax(np.log(probs + EPS) / self.T + self.b)


def nll(probs, y):
    return float(-np.log(probs[np.arange(len(y)), y] + EPS).mean())


def reliability(probs, y, n_bins=15):
    return reliability_cc(probs.max(1), probs.argmax(1) == y, n_bins)


def reliability_cc(conf, correct, n_bins=15):
    """Reliability bins from top-class confidence and correctness only."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    acc = np.full(n_bins, np.nan); cf = np.full(n_bins, np.nan); cnt = np.zeros(n_bins)
    for b in range(n_bins):
        m = idx == b
        cnt[b] = m.sum()
        if cnt[b]:
            acc[b], cf[b] = correct[m].mean(), conf[m].mean()
    return dict(acc=acc, conf=cf, count=cnt, edges=edges)


def ece(probs, y, n_bins=15):
    return ece_cc(probs.max(1), probs.argmax(1) == y, n_bins)


def ece_cc(conf, correct, n_bins=15):
    r = reliability_cc(conf, correct, n_bins)
    m = r["count"] > 0
    return float(np.sum(r["count"][m] / r["count"].sum() * np.abs(r["acc"][m] - r["conf"][m])))


def risk_coverage(probs, y):
    """Reject the least-confident windows first. Returns coverage, risk arrays."""
    return risk_coverage_cc(probs.max(1), probs.argmax(1) == y)


def risk_coverage_cc(conf, correct):
    err = (~np.asarray(correct, bool)).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum_err = np.cumsum(err[order])
    n = np.arange(1, len(err) + 1)
    return n / len(err), cum_err / n


def aurc(probs, y):
    cov, risk = risk_coverage(probs, y)
    return float(risk.mean())


def risk_at_coverage(probs, y, coverage=0.8):
    cov, risk = risk_coverage(probs, y)
    return float(risk[min(len(risk) - 1, int(np.ceil(coverage * len(risk))) - 1)])
