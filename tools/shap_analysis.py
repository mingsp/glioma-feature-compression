"""SHAP analysis of the compressed feature space (task hgg_n1, all 25 outer folds x 5 MEFC runs).

The feature spaces are rebuilt from results/main/hgg_n1/ours (no GP re-run). For every run a linear
SVM and an XGBoost classifier are fitted on the outer training fold with the same grids, seeds and
scoring as the main experiment, and explained on the outer test fold:
  * linear SVM: exact interventional linear SHAP, phi_j = w_j (z_j - mean_train z_j);
  * XGBoost: TreeSHAP values and SHAP interaction values (xgboost pred_contribs / pred_interactions).

usage: python -m tools.shap_analysis [--jobs 8] [--rep r0_f2_run1]
output: results/shap/{shap_summary.png, shap_interaction.png, shap_numbers.md, jobs/*.pkl}
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import data as D  # noqa: E402
from src import evaluation as E  # noqa: E402
from src.pipeline import N_RUNS, RES, rebuild_ours, scoring_of, seed_of  # noqa: E402

TASK = "hgg_n1"
OUT = RES / "shap"
JD = OUT / "jobs"
DICT = pd.read_csv(ROOT / "data" / "feature_dictionary.csv").set_index("code")
CLS = {"firstorder": "FO", "glcm": "GLCM", "glrlm": "GLRLM", "glszm": "GLSZM", "gldm": "GLDM", "shape": "Shape"}


# ----------------------------------------------------------------------------
# feature names
# ----------------------------------------------------------------------------
def _abbr(feat):
    caps = re.findall(r"[A-Z0-9]", feat)
    return "".join(caps) if len(feat) > 10 and len(caps) >= 2 else feat


def short(code):
    r = DICT.loc[code]
    if r.group != "radiomics":
        return str(r["name"])

    def s(v):
        return v if isinstance(v, str) else ""
    it = s(r.image_type)
    it = "" if it == "original" else it.replace("log-sigma-", "LoG").replace("-0-mm-3D", "mm").replace("wavelet-", "W-")
    parts = [s(r.modality).upper(), s(r.region), it, CLS.get(r.feature_class, r.feature_class), _abbr(r.feature)]
    return "·".join(p for p in parts if p)


def relabel(nm):
    """Re-apply the abbreviation rule to an already shortened name."""
    if "·" not in nm:
        return nm
    parts = nm.split("·")
    return "·".join(parts[:-1] + [_abbr(parts[-1])])


def expr_short(expr):
    return re.sub(r"\bF\d+\b", lambda m: short(m.group(0)), expr)


# ----------------------------------------------------------------------------
# SHAP
# ----------------------------------------------------------------------------
def svm_shap(model, F_tr, F_te):
    sc, clf = model.named_steps["sc"], model.named_steps["clf"]
    Z_tr, Z_te = sc.transform(F_tr), sc.transform(F_te)
    return clf.coef_.ravel() * (Z_te - Z_tr.mean(0)), Z_te


def _compact_booster(bst):
    """Same trees with feature indices remapped onto the features that are split on. Unused features
    have zero SHAP and interaction values, so evaluating the remapped booster on the used columns is
    exact and much faster."""
    raw = json.loads(bytes(bst.save_raw("json")))
    trees = raw["learner"]["gradient_booster"]["model"]["trees"]
    used = sorted({i for t in trees for i, lc in zip(t["split_indices"], t["left_children"]) if lc != -1})
    m = {f: j for j, f in enumerate(used)}
    for t in trees:
        t["split_indices"] = [m.get(i, 0) if lc != -1 else 0 for i, lc in zip(t["split_indices"], t["left_children"])]
        t["tree_param"]["num_feature"] = str(max(1, len(used)))
    raw["learner"]["learner_model_param"]["num_feature"] = str(max(1, len(used)))
    b2 = xgb.Booster()
    b2.load_model(bytearray(json.dumps(raw).encode()))
    return b2, np.array(used, dtype=int)


def xgb_shap(model, F_te):
    """TreeSHAP values (all features) and mean |interaction| on the used-feature block."""
    Z = model.named_steps["sc"].transform(F_te)
    bst = model.named_steps["clf"].get_booster()
    phi = bst.predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]
    b2, used = _compact_booster(bst)
    u = len(used)
    if u == 0:
        return phi, used, np.zeros((0, 0))
    Zu = Z[:, used]
    Mu = np.zeros((u, u))
    bs = max(1, int(5e7 // ((u + 1) ** 2 * 4)))
    for i in range(0, len(Zu), bs):
        inter = b2.predict(xgb.DMatrix(Zu[i:i + bs]), pred_interactions=True)[:, :-1, :-1]
        Mu += np.abs(inter).sum(0)
    return phi, used, Mu / len(Zu)


def job(args):
    """One outer fold x one MEFC run."""
    r, f, k = args
    seed, scoring = seed_of(TASK, r, f), scoring_of(TASK)
    fd = D.fold_data(TASK, r, f)
    sc = StandardScaler().fit(fd["X_tr"])
    Xs_tr, Xs_te = sc.transform(fd["X_tr"]), sc.transform(fd["X_te"])
    info = json.loads((RES / "main" / TASK / "ours" / f"r{r}_f{f}.json").read_text())["info"]
    F_tr, F_te = rebuild_ours(TASK, r, f, fd, Xs_tr, Xs_te)[k]
    n_ifs = len(info["ifs"])
    exprs = [e for e, rk in zip(info["cfs_expr"], info["cfs_run"]) if rk == k]
    names = [short(n) for n in info["ifs"]] + [f"CF{j + 1}" for j in range(len(exprs))]
    svm = E.fit_classifier("SVM", F_tr, fd["y_tr"], seed, scoring)[0]
    xg = E.fit_classifier("XGB", F_tr, fd["y_tr"], seed, scoring)[0]
    phi_s, Z_te = svm_shap(svm, F_tr, F_te)
    phi_x, used, Mu = xgb_shap(xg, F_te)
    ma_s, ma_x = np.abs(phi_s).mean(0), np.abs(phi_x).mean(0)
    o = np.argsort(-ma_s, kind="stable")[:20]
    ox = np.argsort(-ma_x, kind="stable")[:20]
    pos = {c: j for j, c in enumerate(used)}
    H = np.zeros((len(ox), len(ox)))
    for a, fa in enumerate(ox):
        for b, fb in enumerate(ox):
            if fa in pos and fb in pos:
                H[a, b] = Mu[pos[fa], pos[fb]]
    out = dict(r=r, f=f, run=k, p=F_tr.shape[1], n_ifs=n_ifs, n_cfs=len(exprs),
               cf_expr=[expr_short(e) for e in exprs],
               bee=dict(phi=phi_s[:, o], val=Z_te[:, o], names=[names[i] for i in o]),
               heat=dict(M=H, names=[names[i] for i in ox]))
    path = JD / f"r{r}_f{f}_run{k}.pkl"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(out))
    os.replace(tmp, path)
    return out


# ----------------------------------------------------------------------------
# summary measures (within the 20 features stored per run)
# ----------------------------------------------------------------------------
def stats(runs):
    cf_top10, cf_share, age_rank, cross, age_cf = [], [], [], [], []
    for d in runs:
        b = d["bee"]
        m = np.abs(b["phi"]).mean(0)
        o = np.argsort(-m)
        names = [b["names"][i] for i in o]
        m = m[o]
        iscf = np.array([x.startswith("CF") for x in names])
        cf_top10.append(int(iscf[:10].sum()))
        cf_share.append(m[iscf].sum() / m.sum())
        age_rank.append(names.index("Age") + 1 if "Age" in names else None)
        h = d["heat"]
        M = np.abs(h["M"]).copy()
        np.fill_diagonal(M, 0)
        nm = h["names"]
        c = np.array([x.startswith("CF") for x in nm])
        tot = M[np.triu_indices(len(nm), 1)].sum()
        if tot > 0:
            cross.append(M[np.ix_(c, ~c)].sum() / tot)
            if "Age" in nm:
                a = nm.index("Age")
                age_cf.append(M[a, c].sum() / max(M[a].sum(), 1e-12))
    ar = [x for x in age_rank if x is not None]
    return dict(n=len(runs), cf_top10=np.mean(cf_top10), cf_top10_any=sum(x > 0 for x in cf_top10),
                cf_share=np.mean(cf_share), age_first=sum(x == 1 for x in ar), age_top3=sum(x <= 3 for x in ar),
                cross=np.mean(cross), age_cf=np.mean(age_cf))


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 9, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white", "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    return plt


def _swarm(x, width=0.36, nbins=45, lo=None, hi=None):
    lo = x.min() if lo is None else lo
    hi = x.max() if hi is None else hi
    off = np.zeros(len(x))
    if hi <= lo:
        return off
    b = np.clip(((x - lo) / (hi - lo) * nbins).astype(int), 0, nbins)
    for v in np.unique(b):
        idx = np.where(b == v)[0]
        n = len(idx)
        step = min(0.07, 2 * width / max(n, 1))
        off[idx] = (np.arange(n) - (n - 1) / 2) * step
    return off


def fig_shap(o, path):
    plt = _style()
    import matplotlib as mpl
    from matplotlib.ticker import MaxNLocator
    cmap = mpl.colormaps["coolwarm"]
    bee = o["bee"]
    n = len(bee["names"])
    fig = plt.figure(figsize=(6.5, 4.8))
    ax = fig.add_axes([0.37, 0.11, 0.47, 0.86])
    lo, hi = bee["phi"].min(), bee["phi"].max()
    for i in range(n):
        x, v = bee["phi"][:, i], bee["val"][:, i]
        a, b = np.percentile(v, [5, 95])
        c = np.clip((v - a) / (b - a), 0, 1) if b > a else np.full(len(v), 0.5)
        ax.scatter(x, (n - 1 - i) + _swarm(x, lo=lo, hi=hi), c=cmap(c), s=9, linewidth=0)
    ax.axvline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([relabel(x) for x in bee["names"][::-1]])
    for t, nm in zip(ax.get_yticklabels(), bee["names"][::-1]):
        if nm.startswith("CF"):
            t.set_fontweight("bold")
    ax.set_ylim(-0.6, n - 0.4)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlabel("SHAP value (linear SVM decision function)")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    cax = fig.add_axes([0.9, 0.3, 0.018, 0.4])
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0, 1)), cax=cax)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Low", "High"])
    cb.set_label("Feature value", labelpad=-8)
    cb.outline.set_visible(False)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_interaction(o, path):
    plt = _style()
    import matplotlib as mpl
    M = o["heat"]["M"].copy()
    np.fill_diagonal(M, np.nan)
    cmap = mpl.colormaps["Blues"].copy()
    cmap.set_bad("#e6e6e6")
    names = o["heat"]["names"]
    n = len(names)
    fig = plt.figure(figsize=(6.5, 4.9))
    ax = fig.add_axes([0.37, 0.09, 0.47, 0.88])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=np.nanmax(M), aspect="auto")
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{relabel(names[i])}  {i + 1}" for i in range(n)])
    for t, nm in zip(ax.get_yticklabels(), names):
        if nm.startswith("CF"):
            t.set_fontweight("bold")
    ax.set_xticks(range(n))
    ax.set_xticklabels([str(i + 1) for i in range(n)], rotation=90)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cax = fig.add_axes([0.875, 0.3, 0.018, 0.4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Mean |SHAP interaction value| (log-odds)")
    cb.outline.set_visible(False)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--rep", default="r0_f2_run1", help="run shown in the figures")
    a = ap.parse_args()
    JD.mkdir(parents=True, exist_ok=True)
    todo = [(r, f, k) for r in range(5) for f in range(5) for k in range(N_RUNS)
            if not (JD / f"r{r}_f{f}_run{k}.pkl").exists()]
    with ProcessPoolExecutor(a.jobs) as ex:
        list(ex.map(job, todo))
    runs = [pickle.loads(p.read_bytes()) for p in sorted(JD.glob("*_run*.pkl"))]
    s = stats(runs)
    o = pickle.loads((JD / f"{a.rep}.pkl").read_bytes())
    fig_shap(o, OUT / "shap_summary.png")
    fig_interaction(o, OUT / "shap_interaction.png")
    L = ["# SHAP analysis (HGG, two groups)", "",
         f"{s['n']} models (25 outer folds x {N_RUNS} MEFC runs); shares are computed within the 20 features "
         "with the largest mean |SHAP| of each model.", "",
         "| Measure | Value |", "|---|---|",
         f"| Age is the most important feature | {s['age_first']}/{s['n']} (among the top 3: {s['age_top3']}) |",
         f"| Constructed features among the ten most important | {s['cf_top10']:.1f} on average; at least one in {s['cf_top10_any']}/{s['n']} |",
         f"| Share of mean abs SHAP carried by constructed features | {s['cf_share']:.2f} |",
         f"| Share of interaction strength between IFS and CFS features | {s['cross']:.2f} |",
         f"| Share of the interactions of age that involve constructed features | {s['age_cf']:.2f} |",
         "", f"Figures: run {a.rep} ({o['n_ifs']} IFS + {o['n_cfs']} CFS features).", "",
         "Constructed features of this run:", ""]
    L += [f"- CF{i + 1}: {e}" for i, e in enumerate(o["cf_expr"])]
    (OUT / "shap_numbers.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:11]))


if __name__ == "__main__":
    main()
