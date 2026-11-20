"""Effect of the Coverage objective on the constructed features.

For every outer training fold, compare the constructed features (CFS) of the full
method (results/main/<task>/ours) with those of the ablation without Coverage
(results/ablation/<task>/abl_no_coverage). Both share the same ranking, theta and
IFS, so differences come from the Coverage objective only. All statistics are
computed on the training fold, per MEFC run, and averaged over the runs of the ensemble.

  terminals_unique   distinct original (UIFS) features used by the CFS
  terminals_per_cfs  distinct terminals / number of CFS
  max_term_share     largest share of CFS containing the same terminal (occupancy)
  redund_cfs         mean |Pearson r| between CFS outputs
  redund_ifs         mean over CFS of max |r| with any IFS feature
  info_uifs_r2       information preserved about the 50 most important UIFS features:
                     mean 5-fold CV R^2 of a ridge regression predicting each of them from the CFS
  cfs_cv_acc         inner 5-fold CV accuracy (linear SVM) of the CFS alone

usage: python -m tools.coverage_analysis
output: results/tables/coverage_mechanism.csv (+ _fold_level.csv)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from deap import gp  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from src import data as D  # noqa: E402
from src.gp_core import eval_tree, make_pset  # noqa: E402
from src.pipeline import CACHE, RES  # noqa: E402

VARIANTS = {"ours": ("main", "ours"), "no_coverage": ("ablation", "abl_no_coverage")}


def fold_stats(task, r, f):
    fd = D.fold_data(task, r, f)
    sc = StandardScaler().fit(fd["X_tr"])
    X = sc.transform(fd["X_tr"])
    y = fd["y_tr"]
    names = fd["names"]
    col = {n: i for i, n in enumerate(names)}
    imp = np.load(CACHE / f"imp_{task}_r{r}_f{f}_hyb.npy")
    pset = make_pset(names)
    out = []
    for vname, (exp, meth) in VARIANTS.items():
        info = json.loads((RES / exp / task / meth / f"r{r}_f{f}.json").read_text())["info"]
        ifs = [col[n] for n in info["ifs"]]
        ifs_set = set(ifs)
        uifs_top = [j for j in np.argsort(-imp) if j not in ifs_set][:50]
        run_of = info.get("cfs_run", [0] * len(info["cfs_expr"]))
        per_run = []
        for k in sorted(set(run_of)):  # statistics per MEFC run, then averaged over runs
            exprs = [e for e, rk in zip(info["cfs_expr"], run_of) if rk == k]
            trees = [gp.PrimitiveTree.from_string(e, pset) for e in exprs]
            terms = [sorted({n.name for n in t if isinstance(n, gp.Terminal)}) for t in trees]
            used = sorted({t for ts in terms for t in ts})
            cols = {n: X[:, col[n]] for n in used}
            C = np.column_stack([eval_tree(t, cols) for t in trees])
            C = StandardScaler().fit_transform(np.clip(C, *np.percentile(C, [0.5, 99.5], axis=0)))
            R = np.abs(np.nan_to_num(np.corrcoef(C.T)))
            iu = np.triu_indices(C.shape[1], 1)
            RI = np.abs(np.nan_to_num(np.corrcoef(np.hstack([C, X[:, ifs]]).T)))[:C.shape[1], C.shape[1]:]
            cnt = pd.Series([t for ts in terms for t in ts]).value_counts()
            r2 = []
            for j in uifs_top:
                m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
                r2.append(cross_val_score(m, C, X[:, j], cv=KFold(5, shuffle=True, random_state=0), scoring="r2").mean())
            acc = cross_val_score(make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=5000)), C, y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
            per_run.append(dict(n_cfs=C.shape[1], terminals_unique=len(used),
                                terminals_per_cfs=len(used) / C.shape[1], max_term_share=cnt.max() / C.shape[1],
                                redund_cfs=float(R[iu].mean()) if len(iu[0]) else np.nan,
                                redund_ifs=float(RI.max(1).mean()) if len(ifs) else np.nan,
                                info_uifs_r2=float(np.mean(np.maximum(r2, -1))), cfs_cv_acc=float(acc)))
        avg = pd.DataFrame(per_run).mean().to_dict()
        out.append(dict(task=task, r=r, f=f, variant=vname, n_runs=len(per_run), **avg))
    return out


def main():
    keys = [(t, r, f) for t in ("grading", "hgg_n1") for r in range(5) for f in range(5)]
    rows = Parallel(int(os.environ.get("JOBS", 2)), verbose=2)(delayed(fold_stats)(*k) for k in keys)
    df = pd.DataFrame([x for rr in rows for x in rr])
    T = RES / "tables"
    df.to_csv(T / "coverage_mechanism_fold_level.csv", index=False)
    metrics = ["n_cfs", "terminals_unique", "terminals_per_cfs", "max_term_share", "redund_cfs",
               "redund_ifs", "info_uifs_r2", "cfs_cv_acc"]
    out = []
    for task, g in df.groupby("task"):
        a = g[g.variant == "ours"].set_index(["r", "f"])
        b = g[g.variant == "no_coverage"].set_index(["r", "f"])
        for m in metrics:
            d = (a[m] - b[m]).dropna()
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            out.append(dict(task=task, metric=m, with_coverage=f"{a[m].mean():.3f} ± {a[m].std():.3f}",
                            without_coverage=f"{b[m].mean():.3f} ± {b[m].std():.3f}",
                            diff=round(d.mean(), 4), wins=f"{(d > 0).sum()}/{len(d)}", p_wilcoxon=round(p, 4)))
    t = pd.DataFrame(out)
    t.to_csv(T / "coverage_mechanism.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
