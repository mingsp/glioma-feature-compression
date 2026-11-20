"""Aggregate fold-level JSON results into tables/figures.

python analyze.py                # writes results/tables/*.csv and results/summary.md
python analyze.py --exp-prefix smoke_
"""
import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
CLF_KEYS = ["acc", "prec", "rec", "f1", "bacc", "mcc", "auroc", "auprc", "sens", "spec"]
NAMES = {"enet": "Elastic Net", "relieff": "ReliefF top-k", "boruta": "Boruta", "lgbm_sel": "LightGBM top-k",
         "xgb_sel": "XGBoost top-k (embedded)", "pls": "PLS (supervised DR)", "ae": "Autoencoder",
         "mtgpsa": "MTGP-SA (Chen 2025)", "lgbm_direct": "LightGBM (all features)", 
         "ours": "Ours (IFS+CFS)", "abl_single_rank": "Single XGBoost ranking (no bagging, no ReliefF)",
         "abl_no_hyb": "w/o hybrid ranking (bagged XGBoost only)", "abl_single_run": "w/o ensemble (single MEFC run)",
         
         
         "pca": "PCA", "rfecv": "RFECV", "lasso": "LASSO", "mi": "MI top-k",
         "mgmc": "MGMC", "bfcga": "BFC-GA", "2sgpw": "2SGP-W", "xgb_direct": "XGBoost (all features)",
         "ifs_only": "IFS only", "cfs_only": "CFS only", "abl_no_coverage": "w/o Coverage",
         "abl_no_cdriven": "w/o C-Driven mutation", "abl_fixed_prob": "Fixed CXPB/MUTPB",
         "abl_no_partition": "w/o partition (MEFC on all)", "abl_std_gp": "Partition + standard GP",
         "rank_rf": "RF importance", "rank_mi": "Mutual information"}


def load(exp):
    rows = []
    for f in sorted((RES / exp).glob("*/*/r*_f*.json")):
        rows.append(json.loads(f.read_text()))
    return rows


def ci95(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(0)
    b = rng.choice(v, (5000, len(v))).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def fmt(v, pct=True):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)])
    if len(v) == 0:
        return "-"
    s = 100 if pct else 1
    return f"{v.mean() * s:.2f} ± {v.std(ddof=1) * s:.2f}" if len(v) > 1 else f"{v.mean() * s:.2f}"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def nb_test(d, test_train_ratio=0.25):
    """Corrected resampled t-test for repeated k-fold CV (Nadeau & Bengio 2003;
    Bouckaert & Frank 2004). d = paired per-fold differences (r x k values).
    Returns mean, corrected 95% CI, p-value, d_z (mean / sd of differences)."""
    d = np.asarray(d, float)
    n = len(d)
    m, v = d.mean(), d.var(ddof=1)
    if n < 2 or v == 0:
        return m, (m, m), 1.0, 0.0
    se = np.sqrt((1 / n + test_train_ratio) * v)
    t = m / se
    p = 2 * sst.t.sf(abs(t), n - 1)
    q = sst.t.ppf(0.975, n - 1)
    return m, (m - q * se, m + q * se), p, m / np.sqrt(v)


def flatten(rows):
    """One record per (task, method, classifier, repeat, fold)."""
    recs = []
    for r in rows:
        j = r["job"]
        base = dict(task=j["task"], method=j["method"], repeat=j["repeat"], fold=j["fold"],
                    wall=r.get("wall_time"), rss=r.get("peak_rss_mb"))
        info = r.get("info", {})
        nf = info.get("n_features", info.get("n_ifs", 0) + info.get("n_cfs", 0))
        blocks = []
        if "clf" in r:
            blocks += [(j["method"], c, v) for c, v in r["clf"].items()]
        if "XGB" in r:
            blocks += [(j["method"], "XGB", r["XGB"])]
        for nm, d in r.get("subsets", {}).items():
            blocks += [(f"{nm}_only", c, v) for c, v in d.items()]
        sub_nf = {"ifs_only": info.get("n_ifs", nf), "cfs_only": info.get("n_cfs", nf)}  # subset size, not IFS+CFS
        for m, c, v in blocks:
            rec = dict(base, method=m, clf=c, n_feat=sub_nf.get(m, nf))
            rec.update({f"te_{k}": v["test"].get(k, np.nan) for k in CLF_KEYS})
            rec.update({f"tr_{k}": v["train"].get(k, np.nan) for k in CLF_KEYS})
            rec["cm"] = v["test"]["cm"]
            recs.append(rec)
    return pd.DataFrame(recs)


def table_clf(df, ref="ours", metric_test="te_acc"):
    out = []
    for (task, clf), g in df.groupby(["task", "clf"]):
        refv = g[g.method == ref].set_index(["repeat", "fold"])[metric_test]
        ps, idx = [], []
        for m, gm in g.groupby("method"):
            row = dict(task=task, clf=clf, method=NAMES.get(m, m), key=m, n=len(gm),
                       n_feat=f"{gm.n_feat.mean():.1f}")
            for k in CLF_KEYS:
                row[k] = fmt(gm[f"te_{k}"])
            row["train_acc"] = fmt(gm["tr_acc"])
            lo, hi = ci95(gm[metric_test])
            row["ci95_" + metric_test[3:]] = f"[{lo * 100:.2f}, {hi * 100:.2f}]"
            if m != ref and len(refv):
                v = gm.set_index(["repeat", "fold"])[metric_test]
                common = refv.index.intersection(v.index)
                d = v[common] - refv[common]  # method minus ours
                try:
                    pw = wilcoxon(refv[common], v[common], zero_method="zsplit").pvalue if (d != 0).any() else 1.0
                except ValueError:
                    pw = np.nan
                mu, (lo, hi), p, dz = nb_test(d.values)
                row["delta_vs_ours"] = f"{mu * 100:+.2f}"
                row["delta_ci95_corrected"] = f"[{lo * 100:+.2f}, {hi * 100:+.2f}]"
                row["effect_dz"] = round(dz, 2)
                row["p_corrected_t"] = p
                row["p_wilcoxon_uncorrected"] = pw
                ps.append(p)
                idx.append(len(out))
            out.append(row)
        if ps:
            adj = holm(np.nan_to_num(ps, nan=1.0))
            for i, a in zip(idx, adj):
                out[i]["p_holm"] = a
    t = pd.DataFrame(out)
    for c in ("p_corrected_t", "p_wilcoxon_uncorrected", "p_holm"):
        if c in t:
            t[c] = t[c].map(lambda x: "" if pd.isna(x) else (f"{x:.4f}" if x >= 1e-4 else "<1e-4"))
    return t


def table_surv(rows):
    recs = []
    for r in rows:
        if "surv" not in r:
            continue
        j = r["job"]
        for k, v in r["surv"].items():
            if isinstance(v, dict):
                recs.append(dict(task=j["task"], method=j["method"], model=k, repeat=j["repeat"],
                                 fold=j["fold"], **{m: v.get(m, np.nan) for m in ("cindex", "mse", "rmse", "mae")}))
    df = pd.DataFrame(recs)
    if df.empty:
        return df, df
    out = []
    for (task, m, model), g in df.groupby(["task", "method", "model"]):
        out.append(dict(task=task, method=NAMES.get(m, m), model=model, n=len(g),
                        cindex=fmt(g.cindex, False).replace(" ± ", " ± ") if g.cindex.notna().any() else "-",
                        cindex_mean=g.cindex.mean(),
                        mse=f"{g.mse.mean():.0f}" if g.mse.notna().any() else "-",
                        rmse=fmt(g.rmse, False) if g.rmse.notna().any() else "-",
                        mae=fmt(g.mae, False) if g.mae.notna().any() else "-"))
    return pd.DataFrame(out), df


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def stability(rows, methods=("ours",)):
    out, freq_rows = [], []
    by = defaultdict(list)
    for r in rows:
        if r["job"]["method"] in methods and "info" in r:
            by[(r["job"]["task"], r["job"]["method"])].append(r["info"])
    for (task, meth), infos in sorted(by.items()):
        ifs = [i["ifs"] for i in infos]
        terms = [sorted({t for ts in i["cfs_terms"] for t in ts}) for i in infos]
        jI = [jaccard(a, b) for a, b in itertools.combinations(ifs, 2)]
        jT = [jaccard(a, b) for a, b in itertools.combinations(terms, 2)]
        out.append(dict(task=task, method=NAMES.get(meth, meth), runs=len(infos), ifs_size=f"{np.mean([len(x) for x in ifs]):.1f}",
                        ifs_jaccard=f"{np.mean(jI):.3f} ± {np.std(jI):.3f}",
                        cfs_terminal_jaccard=f"{np.mean(jT):.3f} ± {np.std(jT):.3f}",
                        cfs_size=f"{np.mean([i['n_cfs'] for i in infos]):.1f}"))
        c = Counter(f for x in ifs for f in x)
        for f, n in c.most_common(30) if meth == "ours" else []:
            freq_rows.append(dict(task=task, feature=f, selected_in=n, of=len(infos), rate=n / len(infos)))
    return pd.DataFrame(out), pd.DataFrame(freq_rows)


def cost(rows):
    out = []
    by = defaultdict(list)
    for r in rows:
        by[(r["job"]["task"], r["job"]["method"])].append(r)
    for (task, m), rs in sorted(by.items()):
        info = [r.get("info", {}) for r in rs]
        out.append(dict(task=task, method=NAMES.get(m, m), runs=len(rs),
                        wall_s=f"{np.mean([r['wall_time'] for r in rs]):.1f} ± {np.std([r['wall_time'] for r in rs]):.1f}",
                        gp_s=f"{np.mean([i['gp_runtime'] for i in info if 'gp_runtime' in i]):.1f}" if any('gp_runtime' in i for i in info) else "-",
                        nfe=f"{np.mean([i['nfe'] for i in info if i.get('nfe')]):.0f}" if any(i.get('nfe') for i in info) else "-",
                        peak_rss_mb=f"{np.max([r['peak_rss_mb'] for r in rs]):.0f}"))
    return pd.DataFrame(out)


def convergence(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = defaultdict(list)
    for r in rows:
        if r["job"]["method"] == "ours" and "info" in r:
            by[r["job"]["task"]].append(pd.DataFrame(r["info"]["gp_log"]))
    if not by:
        return
    fig, axes = plt.subplots(1, len(by), figsize=(4.2 * len(by), 3.2), squeeze=False)
    for ax, (task, logs) in zip(axes[0], sorted(by.items())):
        L = pd.concat(logs).groupby("gen").mean()
        ax.plot(L.index, L.acc_max * 100, label="best Accuracy")
        ax.plot(L.index, L.acc_mean * 100, label="mean Accuracy")
        ax2 = ax.twinx()
        ax2.plot(L.index, L.cov_mean, color="gray", ls="--", label="mean Coverage")
        ax.set_title(task, fontname="Times New Roman")
        ax.set_xlabel("Generation", fontname="Times New Roman")
        ax.set_ylabel("Inner-CV accuracy (%)", fontname="Times New Roman")
        ax2.set_ylabel("Coverage", fontname="Times New Roman")
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def friedman_ranking(tc, metric="acc"):
    """Average rank of the reduction methods over the 12 settings (3 tasks x 4 classifiers), Friedman test
    and Holm-corrected comparison of every method against ours (two-sided z test on the rank difference)."""
    d = tc[~tc.key.isin(["xgb_direct", "lgbm_direct"])].copy()
    d["v"] = d[metric].map(lambda x: float(str(x).split(" ± ")[0]))
    R = pd.concat([(-g.set_index("key").v).rank(method="average") for _, g in d.groupby(["task", "clf"])], axis=1)
    k, n = R.shape
    avg = R.mean(axis=1)
    chi = sst.friedmanchisquare(*[R.loc[i].values for i in R.index])
    se = np.sqrt(k * (k + 1) / (6 * n))
    z = (avg.drop("ours") - avg["ours"]) / se
    p = pd.Series(2 * (1 - sst.norm.cdf(np.abs(z))), index=z.index)
    holm_p = pd.Series(holm(p.values), index=p.index)
    out = pd.DataFrame(dict(method=[NAMES.get(i, i) for i in avg.index], key=avg.index, avg_rank=avg.round(2).values))
    out["p_holm"] = out.key.map(holm_p).map(lambda v: float(f"{v:.3g}"))
    return out.sort_values("avg_rank"), chi


def _calibration(s_rows, csv_path, png_path):
    """Pooled 1-year calibration: predicted S(365) vs observed proportion alive, by predicted decile."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = []
    for r in s_rows:
        for k, v in r["surv_ext"].items():
            if isinstance(v, dict) and "pred_s365" in v:
                sp, mdl = k.split("_", 1)
                for p_, o_ in zip(v["pred_s365"], v["obs_alive365"]):
                    recs.append(dict(task=r["job"]["task"], space=sp, model=mdl, repeat=r["job"]["repeat"], pred=p_, obs=o_))
    df = pd.DataFrame(recs)
    if df.empty:
        return
    out = []
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for (task, sp, mdl), g in df[df.repeat == 0].groupby(["task", "space", "model"]):
        g = g.assign(bin=pd.qcut(g.pred.rank(method="first"), 5, labels=False))
        cal = g.groupby("bin").agg(pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size"))
        citl = g.obs.mean() - g.pred.mean()
        ici = float(np.mean(np.abs(cal.pred - cal.obs)))
        out.append(dict(task=task, features=sp, model=mdl, calibration_in_the_large=round(citl, 3),
                        mean_abs_calibration_error=round(ici, 3), n=len(g)))
        if task == "hgg_n1" and mdl == "cox":
            ax.plot(cal.pred, cal.obs, marker="o", label=f"{sp} · Cox")
    ax.plot([0, 1], [0, 1], ls="--", color="gray")
    ax.set_xlabel("Predicted 1-year survival", fontname="Times New Roman")
    ax.set_ylabel("Observed 1-year survival", fontname="Times New Roman")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300)
    pd.DataFrame(out).to_csv(csv_path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-prefix", default="")
    a = ap.parse_args()
    P = a.exp_prefix
    T = RES / f"{P}tables"
    T.mkdir(parents=True, exist_ok=True)
    md = ["# Results summary\n"]
    main_rows = load(f"{P}main")
    if main_rows:
        df = flatten(main_rows)
        df.to_csv(T / "main_fold_level.csv", index=False)
        tc = table_clf(df[df.method.isin(["ours", "pca", "rfecv", "lasso", "mi", "mgmc", "bfcga", "2sgpw", "xgb_direct",
                                          "enet", "relieff", "boruta", "lgbm_sel", "xgb_sel", "pls", "ae", "mtgpsa",
                                          "lgbm_direct"])])
        tc.to_csv(T / "main_classification.csv", index=False)
        for mt in ("acc", "auroc"):
            fr, chi = friedman_ranking(tc, mt)
            fr.to_csv(T / f"ranking_friedman_{mt}.csv", index=False)
            md += [f"## Average rank over 12 settings ({mt}; Friedman chi2 = {chi.statistic:.1f}, p = {chi.pvalue:.1e})\n",
                   fr.to_markdown(index=False), "\n"]
        md += ["## Classification (outer test folds)\n", tc.to_markdown(index=False), "\n"]
        ts, sdf = table_surv(main_rows)
        if not ts.empty:
            ts.to_csv(T / "survival_regression.csv", index=False)
            sdf.to_csv(T / "survival_fold_level.csv", index=False)
            md += ["## Survival-time prediction\n", ts.to_markdown(index=False), "\n"]
        st, fq = stability(main_rows + load(f"{P}ablation"), ("ours", "abl_no_hyb", "abl_single_rank"))
        st.to_csv(T / "stability.csv", index=False)
        fq.to_csv(T / "ifs_frequency.csv", index=False)
        md += ["## Stability of the selected features\n", st.to_markdown(index=False), "\n"]
        cs = cost(main_rows)
        cs.to_csv(T / "cost.csv", index=False)
        md += ["## Computational cost\n", cs.to_markdown(index=False), "\n"]
        convergence(main_rows, T / "convergence.png")
    abl_rows = load(f"{P}ablation")
    if abl_rows or main_rows:
        rows = abl_rows + [r for r in main_rows if r["job"]["method"] in ("ours", "xgb_direct")
                           and r["job"]["task"] in ("grading", "hgg_n1")]
        if abl_rows:
            df = flatten(rows)
            ta = table_clf(df)
            ta.to_csv(T / "ablation.csv", index=False)
            md += ["## Ablation\n", ta.to_markdown(index=False), "\n"]
            ca = cost(abl_rows)
            ca.to_csv(T / "ablation_cost.csv", index=False)
            md += ["### Ablation: computational cost\n", ca.to_markdown(index=False), "\n"]
    th_rows = load(f"{P}theta")
    if th_rows:
        df = flatten(th_rows)
        df = df[~df.method.str.endswith("_only")]
        g = df.groupby(["task", "method", "clf"]).agg(acc=("te_acc", "mean"), acc_sd=("te_acc", "std"),
                                                      bacc=("te_bacc", "mean"), n_feat=("n_feat", "mean"),
                                                      wall=("wall", "mean")).reset_index()
        n_ifs = defaultdict(list)
        for r in th_rows:
            n_ifs[(r["job"]["task"], r["job"]["method"])].append(r["info"]["n_ifs"])
        g["n_ifs"] = [np.mean(n_ifs[(t, m)]) for t, m in zip(g.task, g.method)]
        g.to_csv(T / "theta.csv", index=False)
        md += ["## Sensitivity to theta\n", g.round(4).to_markdown(index=False), "\n"]
    rk_rows = load(f"{P}ranking")
    if rk_rows:
        rows = rk_rows + [r for r in main_rows if r["job"]["method"] == "ours"
                          and r["job"]["task"] in ("grading", "hgg_n1")] \
            + [r for r in abl_rows if r["job"]["method"] == "abl_single_rank"]
        df = flatten(rows)
        df = df[~df.method.str.endswith("_only")]
        tr = table_clf(df)
        tr.to_csv(T / "ranking.csv", index=False)
        md += ["## Alternative ranking methods\n", tr.to_markdown(index=False), "\n"]
        ov = []
        by = defaultdict(dict)
        for r in rows:
            by[(r["job"]["task"], r["job"]["repeat"], r["job"]["fold"])][r["job"]["method"]] = set(r["info"]["ifs"])
        for (task, rep, fold), d in by.items():
            if "ours" in d:
                for m in ("abl_single_rank", "rank_rf", "rank_mi"):
                    if m in d:
                        ov.append(dict(task=task, method=m, jaccard_vs_ours=jaccard(d["ours"], d[m])))
        if ov:
            o = pd.DataFrame(ov).groupby(["task", "method"]).jaccard_vs_ours.agg(["mean", "std"]).reset_index()
            o.to_csv(T / "ifs_overlap.csv", index=False)
            md += ["### IFS overlap with the proposed method (Jaccard)\n", o.round(3).to_markdown(index=False), "\n"]
    # ---------------- other hyper-parameters
    h_rows = load(f"{P}hparam")
    if h_rows:
        rows = h_rows + [r for r in main_rows if r["job"]["method"] == "ours" and r["job"]["task"] in ("grading", "hgg_n1")]
        df = flatten(rows)
        df = df[~df.method.str.endswith("_only")]
        th = table_clf(df)
        th.to_csv(T / "hparam.csv", index=False)
        md += ["## Sensitivity to the population factor, generations and maximum tree height\n",
               th[["task", "clf", "key", "n_feat", "acc", "delta_vs_ours", "delta_ci95_corrected", "p_holm"]].to_markdown(index=False), "\n"]
    # ---------------- robustness: GP seed and input perturbation (repeat 0)
    r_rows = load(f"{P}robust")
    if r_rows:
        base = [r for r in main_rows if r["job"]["method"] == "ours" and r["job"]["repeat"] == 0]
        recs = []
        for r in r_rows + base:
            j = r["job"]
            kind = "seed" if "seed" in j["method"] else ("noise" if "noise" in j["method"] else "base")
            for c in ("SVM", "RF"):
                recs.append(dict(task=j["task"], fold=j["fold"], method=j["method"], kind=kind, clf=c,
                                 acc=r["clf"][c]["test"]["acc"], ifs=frozenset(r["info"]["ifs"]),
                                 terms=frozenset(t for ts in r["info"]["cfs_terms"] for t in ts),
                                 theta=r["info"]["theta"]))
        rd = pd.DataFrame(recs)
        out = []
        for (task, kind, c), g in rd[rd.kind != "base"].groupby(["task", "kind", "clf"]):
            b = rd[(rd.task == task) & (rd.kind == "base") & (rd.clf == c)].set_index("fold")
            within = g.groupby("fold").acc.std().mean()
            between = b.acc.std()
            jI = [jaccard(x, b.loc[f_, "ifs"]) for f_, x in zip(g.fold, g.ifs)]
            jT = [jaccard(x, b.loc[f_, "terms"]) for f_, x in zip(g.fold, g.terms)]
            dacc = [a - b.loc[f_, "acc"] for f_, a in zip(g.fold, g.acc)]
            out.append(dict(task=task, perturbation=kind, clf=c, runs=len(g),
                            sd_acc_within_fold=round(within * 100, 2), sd_acc_across_folds=round(between * 100, 2),
                            mean_abs_change_acc=round(np.mean(np.abs(dacc)) * 100, 2),
                            ifs_jaccard_vs_base=round(np.mean(jI), 3), cfs_terminal_jaccard_vs_base=round(np.mean(jT), 3),
                            theta_changed=f"{(g.theta.values != b.loc[g.fold, 'theta'].values).mean():.2f}"))
        tr_ = pd.DataFrame(out)
        tr_.to_csv(T / "robustness.csv", index=False)
        md += ["## Robustness: GP seed and Gaussian input noise (0.1 SD), repetition 0\n",
               tr_.to_markdown(index=False), "\n"]
    # ---------------- survival models and metrics
    s_rows = load(f"{P}survival")
    if s_rows:
        recs = []
        for r in s_rows:
            j = r["job"]
            for k, v in r["surv_ext"].items():
                if isinstance(v, dict) and "cindex" in v:
                    sp, mdl = k.split("_", 1)
                    recs.append(dict(task=j["task"], space=sp, model=mdl, repeat=j["repeat"], fold=j["fold"],
                                     cindex=v["cindex"], uno=v["uno"], td_auc=v.get("td_auc_mean", np.nan),
                                     ibs=v.get("ibs", np.nan), brier365=v.get("brier365", np.nan),
                                     n_feat=r["surv_ext"]["n_features"][sp]))
        sd = pd.DataFrame(recs)
        sd.to_csv(T / "survival_models_fold_level.csv", index=False)
        ref = sd[(sd.space == "full200") & (sd.model == "cox")].set_index(["repeat", "fold"]).cindex
        out = []
        for (task, sp, mdl), g in sd.groupby(["task", "space", "model"]):
            lo, hi = ci95(g.cindex)
            row = dict(task=task, features=sp, model=mdl, n_feat=round(g.n_feat.mean(), 1),
                       cindex=fmt(g.cindex, False), cindex_ci95=f"[{lo:.3f}, {hi:.3f}]",
                       td_auc=fmt(g.td_auc, False), ibs=fmt(g.ibs, False), brier_1y=fmt(g.brier365, False))
            if not (sp == "full200" and mdl == "cox"):
                v = g.set_index(["repeat", "fold"]).cindex
                cm = ref.index.intersection(v.index)
                mu, (a_, b_), pv, dz = nb_test((v[cm] - ref[cm]).values)
                row.update(delta_c_vs_coxlasso=round(mu, 3), delta_ci95=f"[{a_:+.3f}, {b_:+.3f}]", p_corrected_t=round(pv, 4))
            out.append(row)
        ts_ = pd.DataFrame(out)
        ts_.to_csv(T / "survival_models.csv", index=False)
        md += ["## Survival models (C-index, Uno C, td-AUC, IBS, 1-year Brier)\n", ts_.to_markdown(index=False), "\n"]
        _calibration(s_rows, T / "calibration_1y.csv", T / "calibration_1y.png")
    (RES / f"{P}summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
