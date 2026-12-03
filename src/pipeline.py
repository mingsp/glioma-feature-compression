"""One outer fold of one method = one job. Everything learned from data
(scaling, ranking, partition, GP construction, model tuning, survival-group
cut points) is fitted on the outer training fold only."""
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFECV, mutual_info_classif
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from . import data as D
from . import evaluation as E
from . import ranking as R
from .gp_core import MEFC, StandardGP, AccEvaluator, terminals_of

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CACHE = RES / "_cache"

TASK_ID = {"grading": 1, "hgg_n1": 2, "hgg_n2": 3, "hgg_n3": 4}
CACHE_TAG = ""  # set per job when the training data are perturbed (robustness runs)
N_RUNS = 5  # MEFC is run with 5 GP seeds and the downstream models are soft-voted


def seed_of(task, repeat, fold):
    return 10000 * (repeat + 1) + 100 * fold + TASK_ID[task]


def scoring_of(task):
    return "balanced_accuracy" if task == "grading" else "accuracy"


def pop_size_of(n_ifs, seed, mu=1.2):
    g = np.random.RandomState(seed).uniform(-0.05, 0.05)
    return int(np.clip(round(n_ifs * (mu + g)), 20, 150))


def get_importance(task, repeat, fold, method, Xs, y, seed):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"imp_{task}_r{repeat}_f{fold}_{method}{CACHE_TAG}.npy"
    if f.exists():
        return np.load(f)
    if method == "relieff":
        imp = relieff_scores(Xs, y)
    elif method == "hyb":  # mean-rank fusion of bagged XGBoost and ReliefF (proposed method)
        xb = get_importance(task, repeat, fold, "xgb_bag", Xs, y, seed)
        rl = get_importance(task, repeat, fold, "relieff", Xs, y, seed)
        rx = np.argsort(np.argsort(-xb, kind="stable"), kind="stable")
        rr = np.argsort(np.argsort(-rl, kind="stable"), kind="stable")
        score = -(rx + rr) / 2.0
        score = score - score.min() + 1e-6
        imp = score / score.sum()
    else:
        imp = R.importance(Xs, y, method, seed)
    tmp = f.with_suffix(f".{os.getpid()}.npy")
    np.save(tmp, imp)
    os.replace(tmp, f)
    return imp


def expr_str(ind):
    return str(ind)


# ----------------------------------------------------------------------------
# feature-space builders: return F_tr, F_te, info
# ----------------------------------------------------------------------------
def build_ours(fd, Xs_tr, Xs_te, task, repeat, fold, seed, theta="inner1se", ranking="hyb",
               partition=True, gp="mefc", gp_cfg=None, match_k_from="xgb",
               pop_mu=1.2, gp_seed_offset=0):
    """One MEFC run. Default setting: theta chosen inside the training fold
    (inner 5-fold CV, 1-SE rule, grid 0.1-0.5); |IFS| = theta cut on XGBoost importance;
    IFS members = top-|IFS| features by the hybrid ranking (mean rank of bagged XGBoost
    importance and ReliefF). Passing a number as theta fixes it (sensitivity analysis).
    The proposed method calls this N_RUNS times with different GP seeds (build_ours_ens)."""
    names = np.array(fd["names"])
    imp = get_importance(task, repeat, fold, ranking, Xs_tr, fd["y_tr"], seed)
    theta_scores = None
    if theta in ("inner", "inner1se"):
        theta, theta_scores = select_theta(task, repeat, fold, Xs_tr, fd["y_tr"], seed,
                                           rule="1se" if theta == "inner1se" else "best")
    theta = D.TASKS[task]["theta"] if theta is None else theta
    if match_k_from is not None and match_k_from != ranking:  # |IFS| fixed by the XGBoost theta cut
        imp_x = get_importance(task, repeat, fold, match_k_from, Xs_tr, fd["y_tr"], seed)
        k = len(R.partition_theta(imp_x, theta)[0])
        ifs, uifs = R.partition_topk(imp, k)
    else:
        ifs, uifs = R.partition_theta(imp, theta)
    gseed = seed + 7919 * gp_seed_offset  # GP-only seed (robustness to random initialisation)
    pop = pop_size_of(len(ifs), gseed, mu=pop_mu)
    if not partition:
        term_idx, ifs_used = np.arange(Xs_tr.shape[1]), np.array([], dtype=int)
    else:
        term_idx, ifs_used = uifs, ifs
    tnames = list(names[term_idx])
    cfg = dict(gp_cfg or {})
    if gp == "mefc":
        eng = MEFC(Xs_tr[:, term_idx], fd["y_tr"], tnames, pop, gseed, **cfg)
    else:
        eng = StandardGP(Xs_tr[:, term_idx], fd["y_tr"], tnames, pop, gseed, fitness_kind="acc", **cfg)
    eng.run()
    C_tr = eng.transform(Xs_tr[:, term_idx], tnames)
    C_te = eng.transform(Xs_te[:, term_idx], tnames)
    keep = _dedupe(C_tr)
    C_tr, C_te = C_tr[:, keep], C_te[:, keep]
    inds = [eng.population[i] for i in keep]
    info = dict(n_ifs=int(len(ifs_used)), n_cfs=int(C_tr.shape[1]), pop_size=pop, theta=theta,
                ranking=ranking, ifs=list(names[ifs_used]), n_uifs=int(len(uifs)),
                cfs_expr=[expr_str(i) for i in inds],
                cfs_terms=[terminals_of(i) for i in inds],
                cfs_train_acc=[float(i.acc) for i in inds],
                gp_runtime=eng.runtime, nfe=eng.nfe, gp_log=eng.log, theta_scores=theta_scores)
    I_tr, I_te = Xs_tr[:, ifs_used], Xs_te[:, ifs_used]
    F_tr, F_te = np.hstack([I_tr, C_tr]), np.hstack([I_te, C_te])
    return (F_tr, F_te, info, dict(ifs=(I_tr, I_te), cfs=(C_tr, C_te)))


THETA_GRID = (0.1, 0.2, 0.3, 0.4, 0.5)


def build_ours_ens(fd, Xs_tr, Xs_te, task, repeat, fold, seed, n_runs=None, gp_seed_offset=0, **opts):
    """Proposed method: N_RUNS MEFC runs that share theta, ranking and IFS and differ only
    in the GP seed. Returns the per-run feature spaces and one merged info dict.
    gp_seed_offset s (robustness runs) uses GP seeds s*n_runs .. s*n_runs+n_runs-1."""
    n_runs = N_RUNS if n_runs is None else int(n_runs)
    runs = [build_ours(fd, Xs_tr, Xs_te, task, repeat, fold, seed,
                       gp_seed_offset=gp_seed_offset * n_runs + k, **opts) for k in range(n_runs)]
    i0 = runs[0][2]
    info = {k: i0[k] for k in ("n_ifs", "theta", "ranking", "ifs", "n_uifs", "theta_scores", "gp_log")
            if k in i0}
    info.update(n_runs=n_runs, n_cfs=float(np.mean([r[2]["n_cfs"] for r in runs])),
                pop_size=[r[2]["pop_size"] for r in runs],
                gp_runtime=float(sum(r[2]["gp_runtime"] for r in runs)),
                nfe=int(sum(r[2]["nfe"] for r in runs)),
                cfs_expr=[e for r in runs for e in r[2]["cfs_expr"]],
                cfs_terms=[t for r in runs for t in r[2]["cfs_terms"]],
                cfs_train_acc=[a for r in runs for a in r[2]["cfs_train_acc"]],
                cfs_run=[k for k, r in enumerate(runs) for _ in r[2]["cfs_expr"]])
    return runs, info


def select_theta(task, repeat, fold, Xs_tr, y, seed, grid=THETA_GRID, rule="best"):
    """Nested choice of theta: on each inner fold, rank with XGBoost fitted on the
    inner-train part, take the theta cut, score a logistic regression on the IFS
    on the inner-validation part. Ties go to the smaller theta."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    metric = balanced_accuracy_score if scoring_of(task) == "balanced_accuracy" else accuracy_score
    scores = {t: [] for t in grid}
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs_tr, y)):
        f = CACHE / f"impinner_{task}_r{repeat}_f{fold}_k{k}{CACHE_TAG}.npy"
        if f.exists():
            imp = np.load(f)
        else:
            imp = R.importance(Xs_tr[tr], y[tr], "xgb", seed + k)
            tmp = f.with_suffix(f".{os.getpid()}.npy")
            np.save(tmp, imp)
            os.replace(tmp, f)
        for t in grid:
            idx = R.partition_theta(imp, t)[0]
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
            m.fit(Xs_tr[tr][:, idx], y[tr])
            scores[t].append(metric(y[va], m.predict(Xs_tr[va][:, idx])))
    mean = {t: float(np.mean(v)) for t, v in scores.items()}
    best = max(grid, key=lambda t: (round(mean[t], 6), -t))
    if rule == "1se":  # smallest theta within one standard error of the best
        se = float(np.std(scores[best], ddof=1) / np.sqrt(len(scores[best])))
        best = min(t for t in grid if mean[t] >= mean[best] - se)
    return best, mean


def _dedupe(C, tol=1e-9):
    keep, seen = [], []
    for j in range(C.shape[1]):
        c = C[:, j]
        if c.std() < tol:
            continue
        z = (c - c.mean()) / c.std()
        if any(abs(np.dot(z, s)) / len(z) > 1 - 1e-9 for s in seen):
            continue
        seen.append(z)
        keep.append(j)
    return keep


def relieff_scores(X, y, n_neighbors=10):
    """ReliefF (Kononenko 1994) on standardised features, Manhattan distance."""
    X = np.asarray(X, float)
    n, p = X.shape
    span = X.max(0) - X.min(0)
    span[span == 0] = 1.0
    D = _manhattan(X)
    np.fill_diagonal(D, np.inf)
    classes, counts = np.unique(y, return_counts=True)
    prior = dict(zip(classes, counts / n))
    w = np.zeros(p)
    for i in range(n):
        for c in classes:
            idx = np.where(y == c)[0]
            idx = idx[idx != i]
            nn = idx[np.argsort(D[i, idx])[:n_neighbors]]
            diff = (np.abs(X[nn] - X[i]) / span).mean(0)
            if c == y[i]:
                w -= diff
            else:
                w += prior[c] / (1 - prior[y[i]]) * diff
    return w / n


def _manhattan(X):
    n = len(X)
    D = np.zeros((n, n))
    for i in range(n):
        D[i] = np.abs(X - X[i]).sum(1)
    return D


def rank_features(method, X, y, seed):
    if method == "relieff":
        return np.argsort(-relieff_scores(X, y))
    if method == "xgb_sel":
        return np.argsort(-R.importance(X, y, "xgb", seed), kind="stable")
    if method == "lgbm_sel":
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                           importance_type="gain", n_jobs=1, random_state=seed, verbose=-1).fit(X, y)
        return np.argsort(-m.feature_importances_, kind="stable")
    if method == "mi":
        return np.argsort(-mutual_info_classif(X, y, random_state=seed))
    raise ValueError(method)


def pls_transform(X_tr, y, X_te, k):
    from sklearn.cross_decomposition import PLSRegression
    Y = np.eye(len(np.unique(y)))[np.searchsorted(np.unique(y), y)]
    k = int(min(k, X_tr.shape[0] - 1))
    m = PLSRegression(n_components=k, scale=False).fit(X_tr, Y)
    return m.transform(X_tr), m.transform(X_te)


def ae_transform(X_tr, X_te, k, seed):
    """Undercomplete autoencoder (8326-128-k-128-8326, tanh), bottleneck codes as features."""
    from sklearn.neural_network import MLPRegressor
    m = MLPRegressor(hidden_layer_sizes=(128, k, 128), activation="tanh", alpha=1e-3,
                     learning_rate_init=1e-3, max_iter=300, early_stopping=True,
                     validation_fraction=0.15, random_state=seed).fit(X_tr, X_tr)

    def code(X):
        h = np.tanh(X @ m.coefs_[0] + m.intercepts_[0])
        return np.tanh(h @ m.coefs_[1] + m.intercepts_[1])
    return code(X_tr), code(X_te)


def k_target(task, repeat, fold, Xs_tr, y_tr, seed):
    """Dimension used for PCA / MI / GP baselines: same |IFS| + |pop| as ours."""
    theta, _ = select_theta(task, repeat, fold, Xs_tr, y_tr, seed, rule="1se")
    imp = get_importance(task, repeat, fold, "xgb", Xs_tr, y_tr, seed)
    ifs, _ = R.partition_theta(imp, theta)
    return len(ifs) + pop_size_of(len(ifs), seed)


def build_baseline(method, fd, Xs_tr, Xs_te, task, repeat, fold, seed):
    y = fd["y_tr"]
    k = k_target(task, repeat, fold, Xs_tr, y, seed)
    t0 = time.time()
    info = dict(k_target=k)
    if method == "pca":
        p = PCA(n_components=min(k, len(y) - 1), random_state=seed).fit(Xs_tr)
        F_tr, F_te = p.transform(Xs_tr), p.transform(Xs_te)
    elif method == "rfecv":
        sel = RFECV(LinearSVC(C=0.1, max_iter=5000, random_state=seed), step=0.05,
                    min_features_to_select=5,
                    cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="accuracy",
                    n_jobs=1).fit(Xs_tr, y)
        idx = np.where(sel.support_)[0]
        F_tr, F_te = Xs_tr[:, idx], Xs_te[:, idx]
        info["selected"] = [fd["names"][i] for i in idx]
    elif method == "lasso":
        lr = LogisticRegressionCV(Cs=10, penalty="l1", solver="liblinear", max_iter=2000,
                                  cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                                  random_state=seed, n_jobs=1).fit(Xs_tr, y)
        w = np.abs(lr.coef_).sum(0)
        idx = np.where(w > 0)[0]
        if len(idx) < 2:
            idx = np.argsort(-w)[:max(2, len(idx))]
        F_tr, F_te = Xs_tr[:, idx], Xs_te[:, idx]
        info["selected"] = [fd["names"][i] for i in idx]
    elif method == "mi":
        mi = mutual_info_classif(Xs_tr, y, random_state=seed)
        idx = np.argsort(-mi)[:k]
        F_tr, F_te = Xs_tr[:, idx], Xs_te[:, idx]
        info["selected"] = [fd["names"][i] for i in idx]
    elif method == "enet":
        lr = LogisticRegressionCV(Cs=10, penalty="elasticnet", solver="saga", l1_ratios=[0.5],
                                  max_iter=3000, cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                                  random_state=seed, n_jobs=1).fit(Xs_tr, y)
        w = np.abs(lr.coef_).sum(0)
        idx = np.where(w > 0)[0]
        if len(idx) < 2:
            idx = np.argsort(-w)[:2]
        F_tr, F_te = Xs_tr[:, idx], Xs_te[:, idx]
        info["selected"] = [fd["names"][i] for i in idx]
    elif method in ("relieff", "lgbm_sel", "xgb_sel"):
        idx = rank_features(method, Xs_tr, y, seed)[:k]
        F_tr, F_te = Xs_tr[:, idx], Xs_te[:, idx]
        info["selected"] = [fd["names"][i] for i in idx]
    elif method == "boruta":
        from boruta import BorutaPy
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_jobs=1, max_depth=5, class_weight="balanced", random_state=seed)
        b = BorutaPy(rf, n_estimators="auto", max_iter=50, random_state=seed, verbose=0).fit(Xs_tr, y)
        idx = np.where(b.support_)[0]
        if len(idx) < 2:
            idx = np.argsort(b.ranking_)[:max(2, int(b.support_weak_.sum()))]
        F_tr, F_te = Xs_tr[:, idx], Xs_te[:, idx]
        info["selected"] = [fd["names"][i] for i in idx]
    elif method == "pls":
        F_tr, F_te = pls_transform(Xs_tr, y, Xs_te, k)
    elif method == "ae":
        F_tr, F_te = ae_transform(Xs_tr, Xs_te, k, seed)
    elif method == "mtgpsa":  # Chen et al. 2025 (KBS 319:113643), FSSAGP re-implemented from the full text
        from .fssagp import FSSAGP
        names = list(fd["names"])
        eng = FSSAGP(Xs_tr, y, names, seed=seed).run()
        F_tr, F_te = eng.transform(Xs_tr, names), eng.transform(Xs_te, names)
        kk = _dedupe(F_tr)
        F_tr, F_te = F_tr[:, kk], F_te[:, kk]
        info.update(nfe=eng.nfe, gp_log=eng.log, n_su=int(len(eng.idx_su)), n_cc=int(len(eng.idx_cc)),
                    n_tree=eng.n_tree, fs_time=eng.fs_time, gp_runtime=eng.runtime,
                    cfs_expr=[str(eng.best[i]) for i in kk])
    elif method == "m6gp":  # Batista et al., M6GP, IEEE CEC 2024; authors' package m6gp 1.1.0
        import pandas as pd
        from m6gp import M6GP
        cols = [f"x{j}" for j in range(Xs_tr.shape[1])]
        Dtr, Dte = pd.DataFrame(Xs_tr, columns=cols), pd.DataFrame(Xs_te, columns=cols)
        mdl = M6GP(population_size=200, max_generation=50, random_state=seed, verbose=False, threads=1)
        tg = time.time()
        mdl.fit(Dtr, pd.Series(y))
        best = mdl.getBestIndividual()
        F_tr = np.nan_to_num(best.convert(Dtr).to_numpy(dtype=float))
        F_te = np.nan_to_num(best.convert(Dte).to_numpy(dtype=float))
        kk = _dedupe(F_tr)
        if len(kk):
            F_tr, F_te = F_tr[:, kk], F_te[:, kk]
        info.update(gp_runtime=time.time() - tg, n_dims=int(best.getNumberOfDimensions()),
                    cfs_expr=[str(d) for d in best.dimensions][:50])
    elif method in ("mgmc", "bfcga", "2sgpw"):
        names = np.array(fd["names"])
        if method == "mgmc":
            tidx, kind = np.arange(Xs_tr.shape[1]), "mgmc"
        elif method == "bfcga":
            mi = mutual_info_classif(Xs_tr, y, random_state=seed)
            tidx, kind = np.argsort(-mi)[:300], "bfcga"
        else:
            ev = AccEvaluator(y, seed)
            acc = np.array([ev(Xs_tr[:, j]) for j in range(Xs_tr.shape[1])])
            tidx, kind = np.argsort(-acc)[:300], "acc"
        eng = StandardGP(Xs_tr[:, tidx], y, list(names[tidx]), k, seed, fitness_kind=kind)
        eng.run()
        F_tr = eng.transform(Xs_tr[:, tidx], list(names[tidx]))
        F_te = eng.transform(Xs_te[:, tidx], list(names[tidx]))
        keep = _dedupe(F_tr)
        F_tr, F_te = F_tr[:, keep], F_te[:, keep]
        info.update(nfe=eng.nfe, gp_log=eng.log, cfs_expr=[str(eng.population[i]) for i in keep])
    else:
        raise ValueError(method)
    info["reduce_runtime"] = time.time() - t0
    info["n_features"] = int(F_tr.shape[1])
    return F_tr, F_te, info


# ----------------------------------------------------------------------------
# survival regression on a compressed feature space (HGG tasks)
# ----------------------------------------------------------------------------
def cox_head(F_tr, F_te, s_tr, s_te, strat, seed):
    """Elastic-net Cox on a compressed feature space (alpha by inner 5-fold C-index)."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    sc = StandardScaler().fit(F_tr)

    def z(F):
        return np.clip(sc.transform(F), -5, 5)
    best, bc = 0.5, -1
    for a in [0.5, 0.2, 0.1, 0.05, 0.02]:
        cs = []
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(F_tr, strat):
            try:
                m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[a], max_iter=100000).fit(
                    z(F_tr[tr]), Surv.from_arrays(np.ones(len(tr), bool), s_tr[tr]))
                cs.append(E.reg_metrics(s_tr[va], -m.predict(z(F_tr[va])))["cindex"])
            except ArithmeticError:
                cs.append(0.0)
        if np.mean(cs) > bc:
            best, bc = a, np.mean(cs)
    m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[best], max_iter=100000).fit(
        z(F_tr), Surv.from_arrays(np.ones(len(s_tr), bool), s_tr))
    return -m.predict(z(F_te)), best


def rebuild_ours(task, repeat, fold, fd, Xs_tr, Xs_te):
    """Rebuild a fold's IFS + CFS from results/main/<task>/ours (no GP re-run); returns one
    (train, test) feature space per MEFC run."""
    from deap import gp as _gp
    from .gp_core import make_pset, eval_tree
    info = json.loads((RES / "main" / task / "ours" / f"r{repeat}_f{fold}.json").read_text())["info"]
    names = fd["names"]
    col = {n: i for i, n in enumerate(names)}
    ifs = [col[n] for n in info["ifs"]]
    pset = make_pset(names)
    run_of = info.get("cfs_run", [0] * len(info["cfs_expr"]))
    spaces = []
    for k in sorted(set(run_of)):
        trees = [_gp.PrimitiveTree.from_string(e, pset) for e, rk in zip(info["cfs_expr"], run_of) if rk == k]
        used = sorted({n.name for t in trees for n in t if isinstance(n, _gp.Terminal)})

        def cfs(X, trees=trees, used=used):
            cols = {n: X[:, col[n]] for n in used}
            return np.column_stack([eval_tree(t, cols) for t in trees])
        spaces.append((np.hstack([Xs_tr[:, ifs], cfs(Xs_tr)]), np.hstack([Xs_te[:, ifs], cfs(Xs_te)])))
    return spaces


def survival_extended(task, repeat, fold, fd, Xs_tr, Xs_te, seed):
    """Survival models on our compressed features and on the full feature set
    (Spearman top-200 pre-filter inside the training fold). All deaths are observed
    (no censoring), so Harrell's C equals the censoring-aware C; Uno's C, time-dependent
    AUC, integrated Brier score and 1-year calibration are added."""
    from scipy.stats import spearmanr
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw,
                                cumulative_dynamic_auc, integrated_brier_score, brier_score)
    from sksurv.svm import FastSurvivalSVM
    from sksurv.util import Surv
    s_tr, s_te = fd["surv_tr"], fd["surv_te"]
    yt = Surv.from_arrays(np.ones(len(s_tr), bool), s_tr)
    ye = Surv.from_arrays(np.ones(len(s_te), bool), s_te)
    # IPCW reference for Uno's C / td-AUC / Brier. Nothing is censored, so the censoring
    # survival G(t) is 1 everywhere and the weights do not depend on which deaths are used;
    # pooling train and test times only keeps sksurv from refusing test times beyond the
    # longest training time (happens when the longest survivor is in the test fold).
    yref = Surv.from_arrays(np.ones(len(s_tr) + len(s_te), bool), np.concatenate([s_tr, s_te]))
    strat = fd["y_tr"]
    t_auc = np.quantile(s_tr, [0.25, 0.5, 0.75])
    t_auc = t_auc[(t_auc > s_te.min()) & (t_auc < s_te.max())]
    lo, hi = np.quantile(s_te, [0.1, 0.9])
    grid = np.linspace(max(lo, s_tr.min() + 1), min(hi, s_tr.max() - 1), 30)
    spaces = {}  # name -> list of (train, test) spaces; "ours" has one space per MEFC run
    if task == "hgg_n1" or task == "hgg_n2":
        spaces["ours"] = []
        for A, B in rebuild_ours(task, repeat, fold, fd, Xs_tr, Xs_te):
            sc = StandardScaler().fit(A)
            spaces["ours"].append((np.clip(sc.transform(A), -5, 5), np.clip(sc.transform(B), -5, 5)))
    if task == "hgg_n1":
        rho = np.abs(np.nan_to_num(spearmanr(Xs_tr, s_tr).correlation[-1, :-1]))
        idx = np.argsort(-rho)[:200]
        spaces["full200"] = [(Xs_tr[:, idx], Xs_te[:, idx])]
    cv = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(s_tr, strat))

    def inner_c(make, F):
        cs = []
        for tr, va in cv:
            try:
                m = make().fit(F[tr], Surv.from_arrays(np.ones(len(tr), bool), s_tr[tr]))
                cs.append(concordance_index_censored(np.ones(len(va), bool), s_tr[va], m.predict(F[va]))[0])
            except (ArithmeticError, ValueError):
                cs.append(0.0)
        return float(np.mean(cs))

    def make_models(sp, F):
        l1 = 1.0 if sp == "full200" else 0.5
        a_best = max([0.5, 0.2, 0.1, 0.05, 0.02], key=lambda a: inner_c(
            lambda: CoxnetSurvivalAnalysis(l1_ratio=l1, alphas=[a], max_iter=100000), F))
        a_svm = max([0.01, 0.1, 1.0], key=lambda a: inner_c(
            lambda: FastSurvivalSVM(alpha=a, rank_ratio=1.0, max_iter=200, random_state=seed), F))
        return {"cox": CoxnetSurvivalAnalysis(l1_ratio=l1, alphas=[a_best], max_iter=100000,
                                              fit_baseline_model=True),
                "rsf": RandomSurvivalForest(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                                            n_jobs=1, random_state=seed),
                "gbsa": GradientBoostingSurvivalAnalysis(n_estimators=200, learning_rate=0.05, max_depth=2,
                                                         subsample=0.8, random_state=seed),
                "ssvm": FastSurvivalSVM(alpha=a_svm, rank_ratio=1.0, max_iter=200, random_state=seed)}

    out = {}
    for sp, sp_list in spaces.items():
        preds = {}  # model name -> list of (risk, S on grid or None, s365 or None)
        for F, G in sp_list:
            for nm, m in make_models(sp, F).items():
                try:
                    m.fit(F, yt)
                except (ArithmeticError, ValueError):
                    continue
                S = s365 = None
                if hasattr(m, "predict_survival_function") and nm != "ssvm":
                    fns = m.predict_survival_function(G)
                    S = np.vstack([fn(grid) for fn in fns])
                    if s_tr.min() < 365 < s_tr.max():
                        s365 = np.array([fn(365.0) for fn in fns])
                preds.setdefault(nm, []).append((m.predict(G), S, s365))
        for nm, lst in preds.items():
            risk = np.mean([x[0] for x in lst], axis=0)
            r = dict(cindex=float(concordance_index_censored(np.ones(len(s_te), bool), s_te, risk)[0]),
                     uno=float(concordance_index_ipcw(yref, ye, risk, tau=s_tr.max() - 1)[0]),
                     n_models=len(lst))
            if len(t_auc):
                auc, mean_auc = cumulative_dynamic_auc(yref, ye, risk, t_auc)
                r["td_auc"] = [float(x) for x in auc]
                r["td_auc_times"] = [float(x) for x in t_auc]
                r["td_auc_mean"] = float(mean_auc)
            if lst[0][1] is not None:
                S = np.mean([x[1] for x in lst], axis=0)
                r["ibs"] = float(integrated_brier_score(yref, ye, S, grid))
                if lst[0][2] is not None:
                    s365 = np.mean([x[2] for x in lst], axis=0)
                    r["brier365"] = float(brier_score(yref, ye, s365.reshape(-1, 1), [365.0])[1][0])
                    r["pred_s365"] = s365.tolist()
                    r["obs_alive365"] = (s_te > 365).astype(int).tolist()
            out[f"{sp}_{nm}"] = r
        for nm in ("cox", "rsf", "gbsa", "ssvm"):
            if nm not in preds:
                out[f"{sp}_{nm}"] = dict(error="fit failed in every run")
    out["n_features"] = {sp: float(np.mean([F.shape[1] for F, _ in lst])) for sp, lst in spaces.items()}
    return out


def survival_block(spaces, fd, seed, g_pred, P=None):
    """Two-stage / direct survival heads. spaces = [(F_tr, F_te), ...] (one per MEFC run for
    the final method, a single space for baselines); every regressor is fitted per space and
    its predictions are averaged. g_pred = predicted survival groups of the test cases,
    P = group probabilities (soft routing), both from the (ensemble) classifier."""
    s_tr, s_te = fd["surv_tr"], fd["surv_te"]
    g_tr, g_te = fd["y_tr"], fd["y_te"]
    g_pred = np.asarray(g_pred)
    groups = np.unique(g_tr)
    out = {}
    means = {g: s_tr[g_tr == g].mean() for g in groups}
    out["class_only"] = E.reg_metrics(s_te, [means[g] for g in g_pred])
    for rname in ("SVR", "XGB"):
        direct, routed = [], {"pred": [], "oracle": []}
        for F_tr, F_te in spaces:
            direct.append(E.make_regressor(rname, seed, len(s_tr)).fit(F_tr, s_tr).predict(F_te))
            regs = {g: E.make_regressor(rname, seed, int((g_tr == g).sum())).fit(F_tr[g_tr == g], s_tr[g_tr == g])
                    for g in groups}
            for route, gs in (("pred", g_pred), ("oracle", g_te)):
                routed[route].append(np.array([regs[g].predict(F_te[i:i + 1])[0] for i, g in enumerate(gs)]))
        out[f"direct_{rname}"] = E.reg_metrics(s_te, np.mean(direct, axis=0))
        for route in ("pred", "oracle"):
            p = np.mean(routed[route], axis=0)
            out[f"twostage_{route}_{rname}"] = E.reg_metrics(s_te, p)
            out[f"twostage_{route}_{rname}"]["pred"] = p.tolist()
    # soft routing: expected survival under the classifier's group probabilities
    if P is not None and np.ndim(P) == 2:
        Rs = []
        for F_tr, F_te in spaces:
            regs = {g: E.make_regressor("SVR", seed, int((g_tr == g).sum())).fit(F_tr[g_tr == g], s_tr[g_tr == g])
                    for g in groups}
            Rs.append(np.column_stack([regs[g].predict(F_te) for g in groups]))
        R_ = np.mean(Rs, axis=0)
        out["twostage_soft_SVR"] = E.reg_metrics(s_te, (P * R_).sum(1))
        out["class_mean_soft"] = E.reg_metrics(s_te, P @ np.array([means[g] for g in groups]))
    risks, alphas = [], []
    for F_tr, F_te in spaces:
        r, a = cox_head(F_tr, F_te, s_tr, s_te, g_tr, seed)
        risks.append(r)
        alphas.append(a)
    out["cox_enet"] = E.reg_metrics(s_te, np.mean(risks, axis=0))
    out["cox_enet"]["alpha"] = alphas[0] if len(alphas) == 1 else alphas
    out["y_true"] = s_te.tolist()
    out["group_pred"] = g_pred.tolist()
    out["group_true"] = g_te.tolist()
    return out


def survival_baselines(fd, Xs_tr, Xs_te, seed):
    """Cox-LASSO, RSF and direct XGBoost regression (all deaths observed)."""
    from scipy.stats import spearmanr
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    s_tr, s_te = fd["surv_tr"], fd["surv_te"]
    rho = np.abs(np.nan_to_num(spearmanr(Xs_tr, s_tr).correlation[-1, :-1]))
    idx = np.argsort(-rho)[:200]
    yt = Surv.from_arrays(np.ones(len(s_tr), bool), s_tr)
    out = {}
    best, best_c = None, -1
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    strat = fd["y_tr"]
    for a in [0.5, 0.2, 0.1, 0.05, 0.02]:
        cs = []
        for tr, va in cv.split(Xs_tr, strat):
            yy = Surv.from_arrays(np.ones(len(tr), bool), s_tr[tr])
            m = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[a], max_iter=100000).fit(
                Xs_tr[tr][:, idx], yy)
            cs.append(E.reg_metrics(s_tr[va], -m.predict(Xs_tr[va][:, idx]))["cindex"])
        if np.mean(cs) > best_c:
            best, best_c = a, np.mean(cs)
    cox = CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[best], max_iter=100000).fit(Xs_tr[:, idx], yt)
    out["cox_lasso"] = E.reg_metrics(s_te, -cox.predict(Xs_te[:, idx]))
    out["cox_lasso"]["alpha"] = best
    rsf = RandomSurvivalForest(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                               n_jobs=1, random_state=seed).fit(Xs_tr[:, idx], yt)
    # expected-time proxy: higher risk -> shorter survival
    out["rsf"] = dict(cindex=E.reg_metrics(s_te, -rsf.predict(Xs_te[:, idx]))["cindex"])
    reg = E.make_regressor("XGB", seed, len(s_tr)).fit(Xs_tr, s_tr)
    out["xgb_reg_all"] = E.reg_metrics(s_te, reg.predict(Xs_te))
    return out


# ----------------------------------------------------------------------------
# job runner
# ----------------------------------------------------------------------------
def run_job(job):
    exp, task, method, repeat, fold = job["exp"], job["task"], job["method"], job["repeat"], job["fold"]
    out_file = RES / exp / task / method / f"r{repeat}_f{fold}.json"
    if out_file.exists():
        return str(out_file), "skip"
    t0 = time.time()
    seed = seed_of(task, repeat, fold)
    fd = D.fold_data(task, repeat, fold)
    sc = StandardScaler().fit(fd["X_tr"])
    Xs_tr, Xs_te = sc.transform(fd["X_tr"]), sc.transform(fd["X_te"])
    opts0 = dict(job.get("opts", {}))
    if "perturb" in opts0:  # robustness: Gaussian noise (sd in z-units) on training data only
        global CACHE_TAG
        pid, sd = opts0["perturb"]
        CACHE_TAG = f"_pz{pid}"
        Xs_tr = Xs_tr + np.random.RandomState(seed + 104729 * pid).normal(0, sd, Xs_tr.shape)
    scoring = scoring_of(task)
    res = dict(job=job, seed=seed, n_train=len(fd["tr"]), n_test=len(fd["te"]),
               test_index=fd["te"].tolist())
    if fd.get("cuts") is not None:
        res["group_cuts"] = [float(c) for c in fd["cuts"]]
    opts = dict(job.get("opts", {}))
    opts.pop("perturb", None)
    if method == "xgb_direct":
        m = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, n_jobs=1,
                          random_state=seed).fit(Xs_tr, fd["y_tr"])
        n_cls = len(np.unique(np.concatenate([fd["y_tr"], fd["y_te"]])))
        p = m.predict(Xs_te)
        res["XGB"] = dict(test=E.clf_metrics(fd["y_te"], p, m.predict_proba(Xs_te), n_cls),
                          train=E.clf_metrics(fd["y_tr"], m.predict(Xs_tr), m.predict_proba(Xs_tr), n_cls),
                          pred=p.tolist())
        res["info"] = dict(n_features=Xs_tr.shape[1])
    elif method == "lgbm_direct":
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                           colsample_bytree=0.3, n_jobs=1, random_state=seed, verbose=-1).fit(Xs_tr, fd["y_tr"])
        n_cls = len(np.unique(np.concatenate([fd["y_tr"], fd["y_te"]])))
        p = m.predict(Xs_te)
        res["XGB"] = dict(test=E.clf_metrics(fd["y_te"], p, m.predict_proba(Xs_te), n_cls),
                          train=E.clf_metrics(fd["y_tr"], m.predict(Xs_tr), m.predict_proba(Xs_tr), n_cls),
                          pred=p.tolist())
        res["info"] = dict(n_features=Xs_tr.shape[1], model="LightGBM")
    elif method == "surv_ext":
        res["surv_ext"] = survival_extended(task, repeat, fold, fd, Xs_tr, Xs_te, seed)
    elif method == "surv_baselines":
        res["surv"] = survival_baselines(fd, Xs_tr, Xs_te, seed)
    elif method.startswith("ours") or method.startswith("abl_") or method.startswith("theta_") \
            or method.startswith("rank_") or method.startswith("hp_") or method.startswith("rob_"):
        runs, info = build_ours_ens(fd, Xs_tr, Xs_te, task, repeat, fold, seed, **opts)
        res["info"] = info
        spaces = [(r[0], r[1]) for r in runs]
        res["clf"], models = E.evaluate_ensemble(spaces, fd["y_tr"], fd["y_te"], seed, scoring)
        res["info"]["n_features"] = float(np.mean([sp[0].shape[1] for sp in spaces]))
        if job.get("subsets"):
            res["subsets"] = {}
            a, b = runs[0][3]["ifs"]  # identical in every run
            if a.shape[1] > 0:
                res["subsets"]["ifs"], _ = E.evaluate_features(a, fd["y_tr"], b, fd["y_te"], seed, scoring)
            cfs = [r[3]["cfs"] for r in runs if r[3]["cfs"][0].shape[1] > 0]
            if cfs:
                res["subsets"]["cfs"], _ = E.evaluate_ensemble(cfs, fd["y_tr"], fd["y_te"], seed, scoring)
        if job.get("survival") and fd["surv_tr"] is not None:
            res["surv"] = survival_block(spaces, fd, seed, models["SVM"]["pred_te"], models["RF"]["scores_te"])
    else:
        F_tr, F_te, info = build_baseline(method, fd, Xs_tr, Xs_te, task, repeat, fold, seed)
        res["info"] = info
        res["clf"], models = E.evaluate_features(F_tr, fd["y_tr"], F_te, fd["y_te"], seed, scoring)
        if job.get("survival") and fd["surv_tr"] is not None:
            res["surv"] = survival_block([(F_tr, F_te)], fd, seed, models["SVM"].predict(F_te),
                                         E.scores_of(models["RF"], F_te))
    res["wall_time"] = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["peak_rss_mb"] = rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res, default=_js))
    os.replace(tmp, out_file)
    return str(out_file), "done"


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
