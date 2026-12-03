"""Global and local sensitivity of theta.

Global: theta = 0.1, 0.3, 0.5, 0.7, 0.9 fixed in every fold (grading: results/theta, HGG: results/theta_surv,
which also stores the survival results; the classification results of the two runs are identical).
Local: theta = theta* - 0.08 ... theta* + 0.08, theta* = the value selected inside each training fold
(results/main/<task>/ours, offset 0).
Per setting: mean test accuracy (DT, SVM and their mean, %), Jaccard overlap of the IFS with the IFS at theta*,
and for the HGG tasks the two-stage SVR / XGBoost C-index and MAE (days).
Output: results/tables/theta_global.csv, theta_local.csv, theta_local_folds.csv
usage: python -m tools.theta_sensitivity
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
OFFS = ["-0.08", "-0.05", "-0.02", "0", "+0.02", "+0.05", "+0.08"]
GLOB = ["0.1", "0.3", "0.5", "0.7", "0.9"]


def load(path):
    return {(d["job"]["repeat"], d["job"]["fold"]): d for d in (json.load(open(f)) for f in glob.glob(str(path / "*.json")))}


def row_of(r, m):
    row = dict(theta=float(r["info"].get("theta", np.nan)), theta_star=float(m["info"]["theta"]))
    for c in ("DT", "SVM"):
        row[f"acc_{c}"] = 100 * r["clf"][c]["test"]["acc"]
    row["acc"] = (row["acc_DT"] + row["acc_SVM"]) / 2
    a, b = set(r["info"]["ifs"]), set(m["info"]["ifs"])
    row["jaccard_ifs"] = len(a & b) / len(a | b)
    if "surv" in r:
        for k in ("cindex", "mae"):
            row[f"svr_{k}"] = r["surv"]["twostage_pred_SVR"][k]
            row[f"xgb_{k}"] = r["surv"]["twostage_pred_XGB"][k]
    return row


AGG = dict(n=("acc", "size"), theta=("theta", "mean"), acc=("acc", "mean"), acc_DT=("acc_DT", "mean"),
           acc_SVM=("acc_SVM", "mean"), jaccard_ifs=("jaccard_ifs", "mean"))
loc, glo = [], []
for task in ("grading", "hgg_n1", "hgg_n2"):
    main = load(RES / "main" / task / "ours")
    for o in OFFS:
        runs = main if o == "0" else load(RES / "theta_local" / task / f"theta_loc{o}")
        for key, r in runs.items():
            loc.append(dict(task=task, offset=float(o), repeat=key[0], fold=key[1], **row_of(r, main[key])))
    for th in GLOB:
        runs = load(RES / ("theta" if task == "grading" else "theta_surv") / task / f"theta_{th}")
        for key, r in runs.items():
            glo.append(dict(task=task, theta_fixed=float(th), repeat=key[0], fold=key[1], **row_of(r, main[key])))


def agg(df, by):
    extra = {k: (k, "mean") for k in ("svr_cindex", "svr_mae", "xgb_cindex", "xgb_mae") if k in df}
    return df.groupby(by).agg(**AGG, **extra).reset_index()


L = pd.DataFrame(loc)
L.to_csv(RES / "tables" / "theta_local_folds.csv", index=False)
la = agg(L, ["task", "offset"])
la.to_csv(RES / "tables" / "theta_local.csv", index=False)
ga = agg(pd.DataFrame(glo), ["task", "theta_fixed"])
ga.to_csv(RES / "tables" / "theta_global.csv", index=False)
print(ga.round(3).to_string(index=False))
print(la.round(3).to_string(index=False))
