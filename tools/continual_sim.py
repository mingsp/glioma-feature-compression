"""Continual-optimisation simulation (constructed features keep evolving
when new training cases arrive, while the downstream model structure is kept).

For each outer fold (HGG, two survival groups) the training cases arrive
in three time slices (T1 = 60 %, T2 = 80 %, T3 = 100 % of the outer training fold,
nested and stratified). The outer test fold is fixed and never used for fitting.

T1: XGBoost importance + theta = 0.4 partition on the T1 cases, one MEFC run
    (65 generations), downstream linear SVM on IFS + CFS.
T2, T3: the IFS and the survival-group cut points are kept; MEFC continues from the
    previous final population on the enlarged data (warm start, 30 generations).
    Each constructed-feature slot keeps its lineage id, so the slot at T2/T3 is a
    descendant of the same tree at T1.

Reported per time slice (outer test fold):
  static        T1 features and T1 model, unchanged
  frozen_model  T1 model unchanged, constructed features replaced by their updated trees
  refit_old     T1 feature formulas, model refitted on the enlarged data
  refit_new     updated feature formulas, model of the same structure refitted
plus the expression, size and height of every slot.

python tools/continual_sim.py --repeats 5 --jobs 4
"""
import argparse
import json
import os
import random
import sys
import time
from itertools import count
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from deap import tools  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src import data as D  # noqa: E402
from src import evaluation as E  # noqa: E402
from src import ranking as R  # noqa: E402
from src.gp_core import MEFC, eval_tree, terminals_of  # noqa: E402
from src.pipeline import pop_size_of, seed_of, _dedupe, RES  # noqa: E402

TASK = "hgg_n1"
THETA = 0.4
SLICES = (0.6, 0.8, 1.0)
WARM_GEN = 30
_lid = count()


class ContinualMEFC(MEFC):
    """MEFC that can start from a given population and keeps a lineage id per tree."""

    def run(self, init_pop=None, ngen=None):
        random.seed(self.seed)
        np.random.seed(self.seed % (2 ** 32))
        t0 = time.time()
        tb = self.tb
        if init_pop is None:
            pop = tb.population(self.pop_size)
            for ind in pop:
                ind.lid = next(_lid)
        else:
            pop = [tb.clone(i) for i in init_pop]
        parent_terms = set()
        self.evaluate(pop, parent_terms)
        parent_terms = {t for ind in pop for t in terminals_of(ind)}
        self._record(0, pop, np.nan, np.nan)
        for gen in range(1, (ngen or self.cfg["ngen"]) + 1):
            elite = [tb.clone(e) for e in sorted(pop, key=lambda d: d.acc, reverse=True)[:1]]
            off, cxm, mum = self.vary(pop)
            off = elite + off
            self.evaluate(off, parent_terms)
            sel = tools.selNSGA2(off, self.pop_size - 1)
            best = max(off, key=lambda d: d.acc)
            pop = [tb.clone(best)] + [tb.clone(s) for s in sel]
            for a, b in zip(pop, [best] + sel):
                a.acc, a.cov, a.red = b.acc, b.cov, b.red
            parent_terms = {t for ind in pop for t in terminals_of(ind)}
            self._record(gen, pop, cxm, mum)
        self.runtime = time.time() - t0
        self.population = pop
        return pop


def nested_slices(y, fracs, seed):
    """Nested, class-stratified subsets of range(len(y))."""
    rng = np.random.RandomState(seed)
    order = {c: rng.permutation(np.where(y == c)[0]) for c in np.unique(y)}
    out = []
    for f in fracs:
        idx = np.concatenate([o[:int(round(f * len(o)))] for o in order.values()])
        out.append(np.sort(idx))
    return out


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def cf_matrix(trees, X, names):
    cols = {f: X[:, i] for i, f in enumerate(names)}
    return np.column_stack([eval_tree(t, cols) for t in trees])


def acc_of(model, F, y):
    return float((model.predict(F) == y).mean())


def run_fold(fold, out_dir, rep=0):
    out = out_dir / f"r{rep}_f{fold}.json"
    if out.exists():
        return
    seed = seed_of(TASK, rep, fold)
    fd = D.fold_data(TASK, rep, fold)
    names = np.array(fd["names"])
    surv_tr, surv_te = fd["surv_tr"], fd["surv_te"]
    # T1 defines the cut points, the scaling, the ranking and the partition (kept afterwards)
    sl = nested_slices(fd["y_tr"], SLICES, seed)
    t1 = sl[0]
    _, y_te, cuts = D.group_labels(surv_tr[t1], surv_te, 2)
    y_tr_all = np.searchsorted(cuts, surv_tr, side="right")
    sc = StandardScaler().fit(fd["X_tr"][t1])
    Xs_tr, Xs_te = sc.transform(fd["X_tr"]), sc.transform(fd["X_te"])
    imp = R.importance(Xs_tr[t1], y_tr_all[t1], "xgb", seed)
    ifs, uifs = R.partition_theta(imp, THETA)
    tnames = list(names[uifs])
    pop_size = pop_size_of(len(ifs), seed)
    res = dict(task=TASK, repeat=rep, fold=fold, seed=seed, theta=THETA, n_ifs=int(len(ifs)), pop_size=pop_size,
               slices=[int(len(s)) for s in sl], n_test=int(len(y_te)), cuts=[float(c) for c in cuts],
               ifs=list(names[ifs]), times=[])
    prev_pop, slots, model1, trees1 = None, None, None, None
    for k, idx in enumerate(sl):
        Xu, y = Xs_tr[idx][:, uifs], y_tr_all[idx]
        eng = ContinualMEFC(Xu, y, tnames, pop_size, seed + 31 * k)
        pop = eng.run(init_pop=prev_pop, ngen=None if k == 0 else WARM_GEN)
        if k == 0:  # slots = distinct constructed features of the T1 population
            C = eng.transform(Xu, tnames)
            keep = _dedupe(C)
            trees = [pop[i] for i in keep]
            slots = [t.lid for t in trees]
        else:  # successor of each slot: best descendant of the same lineage, else most similar tree
            trees = []
            for lid, old in zip(slots, prev_trees):
                same = [t for t in pop if getattr(t, "lid", None) == lid]
                if same:
                    trees.append(max(same, key=lambda d: d.acc))
                else:
                    trees.append(max(pop, key=lambda d: (jaccard(terminals_of(d), terminals_of(old)), d.acc)))
        I_idx, I_te = Xs_tr[idx][:, ifs], Xs_te[:, ifs]
        C_idx = cf_matrix(trees, Xs_tr[idx][:, uifs], tnames)
        C_te = cf_matrix(trees, Xs_te[:, uifs], tnames)
        F_idx, F_te = np.hstack([I_idx, C_idx]), np.hstack([I_te, C_te])
        model_new, params = E.fit_classifier("SVM", F_idx, y, seed, "accuracy")
        rec = dict(t=f"T{k + 1}", n_train=int(len(idx)), generations=len(eng.log) - 1,
                   refit_new=acc_of(model_new, F_te, y_te), svm_params=params,
                   slots=[dict(lid=int(l), expr=str(t), size=len(t), height=int(t.height),
                               terms=terminals_of(t), inner_acc=float(t.acc),
                               lineage=bool(getattr(t, "lid", None) == l))
                          for l, t in zip(slots, trees)],
                   gp_log=eng.log)
        if k == 0:
            model1, trees1 = model_new, trees
            rec.update(static=rec["refit_new"], frozen_model=rec["refit_new"], refit_old=rec["refit_new"])
        else:
            C1_te = cf_matrix(trees1, Xs_te[:, uifs], tnames)
            C1_idx = cf_matrix(trees1, Xs_tr[idx][:, uifs], tnames)
            rec["static"] = acc_of(model1, np.hstack([I_te, C1_te]), y_te)
            rec["frozen_model"] = acc_of(model1, F_te, y_te)
            m_old, _ = E.fit_classifier("SVM", np.hstack([I_idx, C1_idx]), y, seed, "accuracy")
            rec["refit_old"] = acc_of(m_old, np.hstack([I_te, C1_te]), y_te)
        res["times"].append(rec)
        prev_pop, prev_trees = pop, trees
        print(f"r{rep} fold {fold} {rec['t']} n={len(idx)} static={rec['static']:.3f} "
              f"frozen={rec['frozen_model']:.3f} refit_old={rec['refit_old']:.3f} "
              f"refit_new={rec['refit_new']:.3f}", flush=True)
    out.write_text(json.dumps(res, default=str))


def _job(args):
    rep, f = args
    run_fold(f, RES / "continual" / TASK, rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    (RES / "continual" / TASK).mkdir(parents=True, exist_ok=True)
    jobs = [(r, f) for r in range(a.repeats) for f in a.folds]
    if a.jobs == 1:
        for j in jobs:
            _job(j)
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(_job, jobs))


if __name__ == "__main__":
    main()
