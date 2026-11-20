"""Result figures computed from the fold-level results (no model is refitted).

usage: python -m tools.result_figures
output (results/figures/):
  fig_partition.png          importance-based partition in one training fold (grading, repetition 0, fold 0)
  fig_theoretical_mse.png    theoretical MSE of 2^n equal-count survival groups (perfect assignment)
  fig_ifs_composition.png    composition of the IFS over the 25 outer folds
  fig_cfs_composition.png    composition of the CFS terminals over the 25 outer folds
  fig_convergence.png        MEFC convergence (first MEFC run of every outer fold, mean over folds)
"""
import ast
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = str(ROOT)
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600})

fd = pd.read_csv(f"{EXP}/data/feature_dictionary.csv").set_index("code")
TASKS = {"grading": "LGG vs HGG", "hgg_n1": "HGG, 2 groups", "hgg_n2": "HGG, 4 groups"}
COLS = ["#2E5A87", "#E08A2E", "#4E9A62"]  # one hue per task, fixed order


def attr(code, a):
    r = fd.loc[code]
    if a == "modality":
        return r.modality.upper().replace("T1CE", "T1ce").replace("FLAIR", "FLAIR") if isinstance(r.modality, str) else "None"
    if a == "region":
        return {"NET": "NCR/NET"}.get(r.region, r.region) if isinstance(r.region, str) else "None"
    if a == "image_type":
        t = r.image_type
        if not isinstance(t, str): return "None"
        return "Original" if t == "original" else ("LoG" if t.startswith("log") else "Wavelet")
    if a == "feature_class":
        c = r.feature_class
        return {"firstorder": "First-order", "glcm": "GLCM", "glrlm": "GLRLM", "glszm": "GLSZM", "gldm": "GLDM",
                "shape": "Shape", "volumetric/positional": "Shape", "clinical": "Clinical"}[c]


ORDER = {"modality": ["T1", "T1ce", "T2", "FLAIR"], "region": ["NCR/NET", "ED", "ET"],
         "image_type": ["Original", "LoG", "Wavelet"],
         "feature_class": ["First-order", "GLCM", "GLRLM", "GLSZM", "GLDM", "Shape", "Clinical"]}
TITLE = {"modality": "MRI sequence", "region": "Tumor subregion", "image_type": "Image type",
         "feature_class": "Feature class"}


def collect(kind):
    rows = []
    for t in TASKS:
        for f in sorted(glob.glob(f"{EXP}/results/main/{t}/ours/r*_f*.json")):
            info = json.load(open(f))["info"]
            if kind == "ifs":
                codes = (lambda v: ast.literal_eval(v) if isinstance(v, str) else v)(info["ifs"])
            else:
                codes = [c for terms in (lambda v: ast.literal_eval(v) if isinstance(v, str) else v)(info["cfs_terms"]) for c in terms]
            for c in codes:
                rows.append({"task": t, **{a: attr(c, a) for a in ORDER}})
    return pd.DataFrame(rows)


def panel_fig(df, name, attrs):
    fig, axes = plt.subplots(1, len(attrs), figsize=(3.3 * len(attrs), 3.2))
    for ax, a in zip(axes, attrs):
        levels = [l for l in ORDER[a] if (df[a] == l).any()]
        w = 0.8 / len(TASKS)
        for k, (t, lab) in enumerate(TASKS.items()):
            s = df[df.task == t][a].value_counts(normalize=True).reindex(levels).fillna(0) * 100
            ax.bar([i + (k - 1) * w for i in range(len(levels))], s.values, w * 0.92, color=COLS[k], label=lab)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels, rotation=30 if len(levels) > 4 else 0, ha="right" if len(levels) > 4 else "center")
        ax.set_title(TITLE[a], fontsize=11)
        ax.set_ylabel("Share (%)")
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)


ifs = collect("ifs"); cfs = collect("cfs")
panel_fig(ifs, "fig_ifs_composition", ["modality", "region", "feature_class"])
panel_fig(cfs, "fig_cfs_composition", ["modality", "region", "image_type", "feature_class"])
# numbers quoted in the text are written next to the figures
with open(f"{OUT}/composition_numbers.txt", "w") as fh:
    for nm, df in (("IFS", ifs), ("CFS terminals", cfs)):
        for t in TASKS:
            fh.write(f"## {nm} {t} (n={len(df[df.task == t])})\n")
            for a in ORDER:
                s = (df[df.task == t][a].value_counts(normalize=True) * 100).round(1)
                fh.write(f"  {a}: {s.to_dict()}\n")

# ---------------------------------------------------------------------------------------------------
# Importance-based partition in one training fold (grading, repetition 0, fold 0), from the cached
# XGBoost importance of that fold (results/_cache/imp_grading_r0_f0_xgb.npy, written by run.py)

imp = np.load(f"{EXP}/results/_cache/imp_grading_r0_f0_xgb.npy")
theta = json.load(open(f"{EXP}/results/main/grading/ours/r0_f0.json"))["info"]["theta"]
s = np.sort(imp)[::-1] / imp.sum()
cum = np.cumsum(s)
k = int(np.argmax(cum >= theta)) + 1
m = int((s > 0).sum())
x = np.arange(1, m + 1)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.scatter(x[:k], s[:k], s=28, marker="o", color=COLS[0], label="IFS", zorder=3)
ax.scatter(x[k:m], s[k:m], s=24, marker="^", color=COLS[1], label="UIFS", zorder=3)
ax.set_xlabel("Feature rank (features with non-zero importance)")
ax.set_ylabel("Normalized importance")
ax2 = ax.twinx()
ax2.spines["right"].set_visible(True)
ax2.plot(x, cum[:m], color="#555555", lw=1.2, label="Cumulative importance V")
ax2.axhline(theta, color="#C0392B", ls="--", lw=1)
ax2.text(m * 0.98, theta + 0.02, r"$\theta$ = %.1f" % theta, color="#C0392B", ha="right", fontsize=10)
ax2.axvline(k + 0.5, color="#C0392B", ls=":", lw=1)
ax2.text(k + 1.2, 0.62, r"$T_\theta$: |IFS| = %d" % k, color="#C0392B", fontsize=10)
ax2.set_ylim(0, 1.02)
ax2.set_ylabel("Cumulative importance")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(0.97, 0.78))
fig.tight_layout()
fig.savefig(f"{OUT}/fig_partition.png"); plt.close(fig)
with open(f"{OUT}/partition_numbers.txt", "w") as fh:
    fh.write(f"theta={theta} k={k} nonzero={m} n_features={len(imp)} uifs={len(imp) - k}\n")

# Theoretical MSE of 2^n equal-count survival groups (perfect assignment, current 234 HGG cases)
surv = np.sort(pd.read_csv(f"{EXP}/data/hgg_survival.csv")["survival_days"].values.astype(float))
theo = []
for n in range(1, 5):
    g = np.array_split(surv, 2 ** n)
    theo.append(float(np.mean(np.concatenate([(a - a.mean()) ** 2 for a in g]))))
fig, ax = plt.subplots(figsize=(4.6, 3.2))
xs1 = np.arange(4)
b1 = ax.bar(xs1, theo, 0.6, color=COLS[2])
for b, v in zip(b1, theo):
    ax.text(b.get_x() + b.get_width() / 2, v + 1200, f"{v:,.0f}", ha="center", fontsize=9)
ax.set_xticks(list(xs1))
ax.set_xticklabels([f"n = {n}\n({2 ** n} groups)" for n in range(1, 5)], fontsize=9.5)
ax.set_ylabel("Theoretical MSE (days$^2$)")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_ylim(0, 72000)
ax.grid(axis="y", color="#dddddd", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_theoretical_mse.png"); plt.close(fig)
with open(f"{OUT}/theoretical_mse.txt", "w") as fh:
    fh.write(" ".join(f"n={n + 1}:{v:.1f}" for n, v in enumerate(theo)) + "\n")

# Convergence of MEFC (first of the five runs in every outer fold; mean over the 25 folds)
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
conv = {}
for ax, (t, lab) in zip(axes, TASKS.items()):
    logs = [pd.DataFrame(json.load(open(f))["info"]["gp_log"])
            for f in sorted(glob.glob(f"{EXP}/results/main/{t}/ours/r*_f*.json"))]
    L = pd.concat(logs).groupby("gen")[["acc_max", "acc_mean"]].mean() * 100
    ax.plot(L.index, L.acc_max, color=COLS[0], lw=1.4, label="Best individual")
    ax.plot(L.index, L.acc_mean, color=COLS[0], lw=1.0, ls="--", alpha=0.7, label="Population mean")
    ax.set_title(f"{lab} ({len(logs)} folds)", fontsize=10.5)
    ax.set_xlabel("Generation"); ax.set_ylabel("Inner-CV accuracy (%)")
    ax.grid(color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
    rise = L.acc_max - L.acc_max.iloc[0]
    conv[t] = dict(n=len(logs), start=L.acc_max.iloc[0], end=L.acc_max.iloc[-1],
                   g90=int(rise.index[np.argmax(rise.values >= 0.9 * rise.iloc[-1])]),
                   g50=int(rise.index[np.argmax(rise.values >= 0.5 * rise.iloc[-1])]),
                   last10=L.acc_max.iloc[-1] - L.acc_max.iloc[-11])
axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_convergence.png"); plt.close(fig)
with open(f"{OUT}/convergence_numbers.txt", "w") as fh:
    for t, v in conv.items():
        fh.write(f"{t}: " + ", ".join(f"{a}={b:.2f}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items()) + "\n")
