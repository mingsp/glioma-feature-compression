"""Readable summary of the compressed feature space.

Across the 25 outer training folds of results/main/<task>/ours:
  1. IFS selection frequency with full radiomic names;
  2. enrichment of CFS terminals by modality / sub-region / image type / feature class
     (share among CFS terminals divided by share in the 8326-feature pool);
  3. the most frequently re-discovered constructed features (by terminal set), with
     their readable expression and training-fold univariate AUROC / Spearman rho.

usage: python -m tools.interpretability
output: results/tables/interp_*.csv and results/interpretability.md
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from deap import gp  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import data as D  # noqa: E402
from src.gp_core import eval_tree, make_pset  # noqa: E402
from src.pipeline import RES  # noqa: E402

DICT = pd.read_csv(ROOT / "data" / "feature_dictionary.csv").set_index("code")
SHORT = {"firstorder": "FO", "glcm": "GLCM", "glrlm": "GLRLM", "glszm": "GLSZM", "gldm": "GLDM", "shape": "Shape"}


def readable(code):
    r = DICT.loc[code]
    if r.group != "radiomics":
        return r["name"]
    it = (r.image_type or "").replace("log-sigma-", "LoG").replace("-0-mm-3D", "mm").replace("wavelet-", "W-")
    parts = [r.modality.upper() if isinstance(r.modality, str) and r.modality else "", r.region, it,
             SHORT.get(r.feature_class, r.feature_class), r.feature]
    return ".".join(p for p in parts if isinstance(p, str) and p)


def expr_readable(expr):
    out = expr
    for code in sorted(set(__import__("re").findall(r"F\d+", expr)), key=lambda c: -len(c)):
        out = __import__("re").sub(rf"\b{code}\b", readable(code), out)
    return out


def analyse(task):
    pool = DICT.drop(index="F1") if task == "grading" else DICT
    pool = pool[pool.group == "radiomics"]
    ifs_c, term_c, cfs_sets, n_runs = Counter(), Counter(), Counter(), 0
    examples = {}
    for r in range(5):
        for f in range(5):
            info = json.loads((RES / "main" / task / "ours" / f"r{r}_f{f}.json").read_text())["info"]
            n_runs += 1
            ifs_c.update(info["ifs"])
            for e, ts, acc in zip(info["cfs_expr"], info["cfs_terms"], info["cfs_train_acc"]):
                term_c.update(ts)
                key = tuple(sorted(ts))
                cfs_sets[key] += 1
                if key not in examples or acc > examples[key][1]:
                    examples[key] = (e, acc, r, f)
    ifs = pd.DataFrame([dict(code=c, feature=readable(c), selected_in=n, of=n_runs) for c, n in ifs_c.most_common(15)])
    terms = pd.Series(term_c)
    enr = []
    for attr in ("modality", "region", "image_type", "feature_class"):
        base = pool[attr].value_counts(normalize=True)
        rad_terms = terms[[c for c in terms.index if c in pool.index]]
        share = pool.loc[rad_terms.index, attr].repeat(rad_terms.values).value_counts(normalize=True)
        for k in base.index:
            enr.append(dict(attribute=attr, level=k, share_in_cfs_terminals=round(share.get(k, 0), 3),
                            share_in_pool=round(base[k], 3), enrichment=round(share.get(k, 0) / base[k], 2)))
    enr = pd.DataFrame(enr)
    # representative constructed features: most re-discovered terminal sets
    fd = D.fold_data(task, 0, 0)
    pset = make_pset(fd["names"])
    ex_rows = []
    for key, n in cfs_sets.most_common(8):
        e, acc, r, f = examples[key]
        fd = D.fold_data(task, r, f)
        X = StandardScaler().fit_transform(fd["X_tr"])
        col = {nm: i for i, nm in enumerate(fd["names"])}
        t = gp.PrimitiveTree.from_string(e, pset)
        x = eval_tree(t, {nm: X[:, col[nm]] for nm in key})
        y = fd["y_tr"]
        auc = roc_auc_score(y, x) if len(np.unique(y)) == 2 else np.nan
        rho = spearmanr(x, fd["surv_tr"]).correlation if fd["surv_tr"] is not None else np.nan
        ex_rows.append(dict(found_in_runs=n, expression=expr_readable(e), n_terminals=len(key),
                            inner_cv_acc=round(acc, 3), train_auroc=round(max(auc, 1 - auc), 3) if auc == auc else "",
                            spearman_with_survival=round(rho, 3) if rho == rho else ""))
    return ifs, enr, pd.DataFrame(ex_rows)


def main():
    T = RES / "tables"
    md = ["# Interpretability summary\n"]
    for task in ("grading", "hgg_n1"):
        ifs, enr, ex = analyse(task)
        ifs.to_csv(T / f"interp_{task}_ifs_frequency.csv", index=False)
        enr.to_csv(T / f"interp_{task}_cfs_terminal_enrichment.csv", index=False)
        ex.to_csv(T / f"interp_{task}_representative_cfs.csv", index=False)
        md += [f"## {task}\n", "### IFS selection frequency (25 outer folds)\n", ifs.to_markdown(index=False), "\n",
               "### Enrichment of CFS terminals (relative to the 8,326-feature pool)\n", enr.to_markdown(index=False), "\n",
               "### Recurring constructed features\n", ex.to_markdown(index=False), "\n"]
    (RES / "interpretability.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
