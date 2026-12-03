"""Data loading and fold generation.

Tasks
-----
grading : LGG (0, n=48) vs HGG (1, n=234), 8326 radiomic/shape features (no age;
          BraTS2020 does not provide age for LGG).
hgg_n1  : HGG survival, 2 equal-count groups (age + 8326 features = 8327).
hgg_n2  : HGG survival, 4 equal-count groups.
hgg_n3  : HGG survival, 8 equal-count groups (only for Fig. 7, n = 1, 2, 3).
Survival-group cut points are recomputed on each training fold (no leakage).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TASKS = {
    "grading": dict(file="grading_lgg_hgg.csv", target="CLASS", n_groups=None, theta=0.3),
    "hgg_n1": dict(file="hgg_survival.csv", target="survival_days", n_groups=2, theta=0.4),
    "hgg_n2": dict(file="hgg_survival.csv", target="survival_days", n_groups=4, theta=0.5),
    "hgg_n3": dict(file="hgg_survival.csv", target="survival_days", n_groups=8, theta=0.5),  # Fig. 7 only
}

_cache = {}


def load(task):
    spec = TASKS[task]
    if spec["file"] not in _cache:
        _cache[spec["file"]] = pd.read_csv(DATA / spec["file"])
    df = _cache[spec["file"]]
    y_raw = df[spec["target"]].values
    X = df.drop(columns=[spec["target"]])
    return X.values.astype(float), list(X.columns), y_raw


def group_labels(surv_train, surv_other, n_groups):
    """Equal-count groups from training-fold quantiles; returns labels and cut points."""
    qs = np.quantile(surv_train, np.linspace(0, 1, n_groups + 1)[1:-1])
    lab_tr = np.searchsorted(qs, surv_train, side="right")
    lab_ot = np.searchsorted(qs, surv_other, side="right")
    return lab_tr, lab_ot, qs


def folds(task, repeat, n_splits=5):
    """Outer stratified folds. HGG tasks stratify on survival quartiles so that
    hgg_n1 and hgg_n2 share identical splits (needed for paired comparisons)."""
    X, _, y = load(task)
    if TASKS[task]["n_groups"] is None:
        strat = y
    else:
        strat = np.searchsorted(np.quantile(y, [0.25, 0.5, 0.75]), y, side="right")
    seed = 1000 + repeat
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), strat))


def fold_data(task, repeat, fold):
    """Raw (unscaled) train/test split plus classification labels."""
    X, names, y_raw = load(task)
    tr, te = folds(task, repeat)[fold]
    out = dict(names=names, tr=tr, te=te, X_tr=X[tr], X_te=X[te])
    ng = TASKS[task]["n_groups"]
    if ng is None:
        out["y_tr"], out["y_te"] = y_raw[tr].astype(int), y_raw[te].astype(int)
        out["surv_tr"] = out["surv_te"] = None
    else:
        out["y_tr"], out["y_te"], out["cuts"] = group_labels(y_raw[tr], y_raw[te], ng)
        out["surv_tr"], out["surv_te"] = y_raw[tr].astype(float), y_raw[te].astype(float)
    return out
