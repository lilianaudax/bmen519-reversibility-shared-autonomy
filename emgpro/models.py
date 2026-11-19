"""Baseline classifiers.  All return class probabilities over the gesture set."""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def make_model(name, seed=0, n_jobs=-1):
    if name == "lda":  # clinical standard
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                     n_jobs=n_jobs, random_state=seed)
    elif name == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3,
                            early_stopping=True, max_iter=300, random_state=seed)
    else:
        raise ValueError(name)
    return make_pipeline(StandardScaler(), clf)


def balance_rest(X, y, ratio=2.0, seed=0):
    """Downsample REST to `ratio` x the mean movement-class count."""
    rng = np.random.default_rng(seed)
    rest = np.where(y == C.REST)[0]
    move = np.where(y != C.REST)[0]
    n_keep = int(ratio * len(move) / max(1, len(np.unique(y[move]))))
    if len(rest) > n_keep:
        rest = rng.choice(rest, n_keep, replace=False)
    idx = np.sort(np.concatenate([rest, move]))
    return X[idx], y[idx]


def predict_proba_full(model, X):
    """Probabilities over all N_CLASSES even if a class was absent in training."""
    p = model.predict_proba(X)
    out = np.full((len(X), C.N_CLASSES), 1e-6)
    out[:, model.classes_] = p
    return out / out.sum(1, keepdims=True)
