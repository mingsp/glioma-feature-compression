"""Feature-importance ranking and theta-based binary partition (Section 3.2.1)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from xgboost import XGBClassifier


def importance(X, y, method, seed):
    if method == "xgb":
        n_cls = len(np.unique(y))
        m = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3,
                          importance_type="weight", tree_method="hist", n_jobs=1,
                          random_state=seed,
                          objective="binary:logistic" if n_cls == 2 else "multi:softprob")
        m.fit(X, y)
        return m.feature_importances_.astype(float)
    if method == "xgb_bag":  # bagged XGBoost: mean normalised importance over B subsampled fits
        rng = np.random.RandomState(seed)
        acc = np.zeros(X.shape[1])
        for b in range(10):
            idx = _strat_subsample(y, 0.8, rng)
            imp = importance(X[idx], y[idx], "xgb", seed + 7 * (b + 1))
            acc += imp / max(imp.sum(), 1e-12)
        return acc / 10
    if method == "rf":
        m = RandomForestClassifier(n_estimators=500, n_jobs=1, random_state=seed)
        m.fit(X, y)
        return m.feature_importances_.astype(float)
    if method == "mi":
        return mutual_info_classif(X, y, random_state=seed).astype(float)
    raise ValueError(method)


def _strat_subsample(y, frac, rng):
    idx = []
    for c in np.unique(y):
        m = np.where(y == c)[0]
        idx.append(rng.choice(m, max(1, int(round(frac * len(m)))), replace=False))
    return np.sort(np.concatenate(idx))


def partition_theta(imp, theta):
    """Smallest top-ranked set whose cumulative normalised importance reaches theta."""
    order = np.argsort(-imp, kind="stable")
    cum = np.cumsum(imp[order]) / imp.sum()
    k = int(np.argmax(cum >= theta)) + 1
    return order[:k], order[k:]


def partition_topk(imp, k):
    order = np.argsort(-imp, kind="stable")
    return order[:k], order[k:]
