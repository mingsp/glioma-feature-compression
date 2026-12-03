"""Genetic-programming feature construction engine.

Implements MEFC (multi-objective evolutionary feature construction) as in the
original code base (code/utils/survivals.py + code/evalGP_fgp.py), plus the
switches needed for the ablation study and three re-implemented GP baselines
(MGMC, BFC-GA, 2SGP-W). Every tree encodes one constructed feature.

All fitness computations use the *training fold only*.
"""
import operator
import random
import time
from functools import partial

import numpy as np
from deap import base, creator, gp, tools
from scipy import stats as sstats
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

# ----------------------------------------------------------------------------
# primitive set: {+, -, x, max, min}; no division
# ----------------------------------------------------------------------------
_PRIMS = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "max": np.maximum,
    "min": np.minimum,
}

if not hasattr(creator, "FitMO"):
    creator.create("FitMO", base.Fitness, weights=(1.0, 1.0))
if not hasattr(creator, "FitSO"):
    creator.create("FitSO", base.Fitness, weights=(1.0,))
if not hasattr(creator, "TreeMO"):
    creator.create("TreeMO", gp.PrimitiveTree, fitness=creator.FitMO)
if not hasattr(creator, "TreeSO"):
    creator.create("TreeSO", gp.PrimitiveTree, fitness=creator.FitSO)


def make_pset(feature_names):
    pset = gp.PrimitiveSet("MAIN", 0)
    for name in _PRIMS:
        pset.addPrimitive(_dummy, 2, name=name)
    for f in feature_names:
        pset.addTerminal(f, name=f)
    return pset


def _dummy(a, b):  # placeholder, evaluation is done by eval_tree
    return a


def eval_tree(tree, cols):
    """Evaluate a tree on a dict {feature_name: 1-D array}."""
    stack = []
    for node in reversed(tree):
        if isinstance(node, gp.Terminal):
            stack.append(cols[node.name])
        else:
            a = stack.pop()
            b = stack.pop()
            stack.append(_PRIMS[node.name](a, b))
    out = stack[0]
    out = np.nan_to_num(np.asarray(out, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def terminals_of(tree):
    return sorted({n.name for n in tree if isinstance(n, gp.Terminal)})


# ----------------------------------------------------------------------------
# fitness helpers
# ----------------------------------------------------------------------------
class AccEvaluator:
    """Inner 5-fold CV accuracy of a linear SVM on one constructed feature."""

    def __init__(self, y, seed, n_splits=5, C=6.205635091921582, balanced=False):
        self.y = np.asarray(y)
        self.balanced = balanced  # class-weighted SVM + balanced accuracy (imbalanced tasks)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        self.folds = list(skf.split(np.zeros(len(y)), y))
        self.C = C

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        sd = x.std()
        if not np.isfinite(sd) or sd < 1e-12:
            return 0.0
        x = ((x - x.mean()) / sd).reshape(-1, 1)
        accs = []
        for tr, te in self.folds:
            clf = LinearSVC(loss="hinge", C=self.C, max_iter=2000,
                            class_weight="balanced" if self.balanced else None)
            clf.fit(x[tr], self.y[tr])
            p = clf.predict(x[te])
            if self.balanced:
                accs.append(np.mean([np.mean(p[self.y[te] == c] == c) for c in np.unique(self.y[te])]))
            else:
                accs.append(np.mean(p == self.y[te]))
        return float(np.mean(accs))


def redundancy(term_names, X_cols, n):
    """Average |Pearson r| over terminal pairs, counting only p<0.05 (Eq. 11-12)."""
    if len(term_names) < 2:
        return 0.1
    M = np.vstack([X_cols[t] for t in term_names])
    with np.errstate(all="ignore"):
        R = np.corrcoef(M)
    R = np.nan_to_num(R)
    iu = np.triu_indices(len(term_names), 1)
    r = np.abs(R[iu])
    r = np.clip(r, 0, 0.999999)
    t = r * np.sqrt((n - 2) / (1 - r ** 2))
    p = 2 * sstats.t.sf(t, n - 2)
    r[p >= 0.05] = 0.0
    return float(r.mean())


# ----------------------------------------------------------------------------
# MEFC
# ----------------------------------------------------------------------------
DEFAULT_MEFC = dict(
    ngen=65,
    init_min_depth=2,
    init_max_depth=6,
    max_height=8,
    cxpb=0.15,          # alpha
    mutpb=0.84,         # beta - alpha (alpha + mutpb = 0.99 ~ beta)
    corr_range=(0.15, 0.20),
    use_coverage=True,
    balanced_fitness=False,
    use_cdriven=True,
    adaptive=True,
)


class MEFC:
    def __init__(self, X_train, y_train, feature_names, pop_size, seed, **cfg):
        self.cfg = dict(DEFAULT_MEFC)
        self.cfg.update(cfg)
        self.seed = seed
        self.rng = random.Random(seed)
        self.y = np.asarray(y_train)
        self.n = len(self.y)
        self.names = list(feature_names)
        self.cols = {f: X_train[:, i] for i, f in enumerate(self.names)}
        self.pop_size = int(pop_size)
        self.pset = make_pset(self.names)
        self.acc_eval = AccEvaluator(self.y, seed, balanced=self.cfg["balanced_fitness"])
        self.cache = {}
        self.nfe = 0
        self.log = []
        tb = base.Toolbox()
        tb.register("expr", gp.genHalfAndHalf, pset=self.pset,
                    min_=self.cfg["init_min_depth"], max_=self.cfg["init_max_depth"])
        tb.register("individual", tools.initIterate, creator.TreeMO, tb.expr)
        tb.register("population", tools.initRepeat, list, tb.individual)
        tb.register("mate", gp.cxOnePointLeafBiased, termpb=0.1)
        tb.register("expr_mut", gp.genFull, min_=0, max_=2)
        tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=self.pset)
        tb.register("mutInsert", gp.mutInsert, pset=self.pset)
        tb.register("mutShrink", gp.mutShrink)
        lim = gp.staticLimit(key=operator.attrgetter("height"), max_value=self.cfg["max_height"])
        for op in ("mate", "mutate", "mutInsert", "mutShrink"):
            tb.decorate(op, lim)
        self.tb = tb

    # -- evaluation ---------------------------------------------------------
    def _raw(self, ind):
        key = str(ind)
        if key not in self.cache:
            x = eval_tree(ind, self.cols)
            terms = terminals_of(ind)
            acc = self.acc_eval(x)
            red = redundancy(terms, self.cols, self.n)
            self.cache[key] = (acc, red, terms)
            self.nfe += 1
        return self.cache[key]

    def evaluate(self, pop, parent_terms):
        """Assign (Accuracy, Coverage) to every individual (Eq. 2-5)."""
        info = [self._raw(ind) for ind in pop]
        freq = {}
        for _, _, terms in info:
            for t in terms:
                freq[t] = freq.get(t, 0) + 1
        P = len(pop)
        for ind, (acc, red, terms) in zip(pop, info):
            used = sum(1 for t in terms if t in parent_terms)
            recurrence = 1 - used / len(terms)
            occupancy = 1 - max(freq[t] for t in terms) / P
            cov = recurrence * occupancy
            ind.acc, ind.cov, ind.red = acc, cov, red
            ind.fitness.values = (acc, cov if self.cfg["use_coverage"] else 0.0)

    # -- variation (Fig. 5) --------------------------------------------------
    def _cdriven(self, ind):
        tb = self.tb
        out = [tb.clone(ind)]
        ins = tb.mutInsert(tb.clone(ind))[0]
        out.append(ins)
        out.append(tb.mutShrink(tb.clone(ins))[0])
        out.append(tb.mutShrink(tb.clone(ind))[0])
        return out

    def vary(self, pop):
        tb, cfg, rng = self.tb, self.cfg, self.rng
        lo, hi = cfg["corr_range"]
        reds = np.array([ind.red for ind in pop], dtype=float)
        if cfg["adaptive"]:
            corr = reds / max(reds.max(), 1e-12)
            if corr.max() - corr.min() > 1e-12:
                corr = lo + (hi - lo) * (corr - corr.min()) / (corr.max() - corr.min())
            else:
                corr = np.full(len(pop), (lo + hi) / 2)
        else:
            corr = np.full(len(pop), (lo + hi) / 2)
        off = [tb.clone(ind) for ind in pop]
        out, cx_l, mut_l = [], [], []
        i = 0
        while i < len(off):
            cx = cfg["cxpb"] / (cfg["cxpb"] + cfg["mutpb"] + corr[i])
            md = cx + corr[i]
            cx_l.append(cx)
            mut_l.append(md)
            r = rng.random()
            if r < cx and i + 1 < len(off):
                a, b = tb.clone(off[i]), tb.clone(off[i + 1])
                if a == b:
                    out.extend(tb.mutate(a))
                    out.extend(tb.mutate(b))
                else:
                    out.extend(tb.mate(a, b))
                i += 2
                continue
            if r < md:
                if cfg["use_cdriven"]:
                    out.extend(self._cdriven(off[i]))
                else:
                    out.extend(tb.mutate(tb.clone(off[i])))
            else:
                out.extend(tb.mutate(tb.clone(off[i])))
            i += 1
        for ind in out:
            del ind.fitness.values
        return out, float(np.mean(cx_l)), float(np.mean(mut_l))

    # -- main loop (Algorithm 1) --------------------------------------------
    def run(self):
        random.seed(self.seed)
        np.random.seed(self.seed % (2 ** 32))
        t0 = time.time()
        tb = self.tb
        pop = tb.population(self.pop_size)
        parent_terms = set()
        self.evaluate(pop, parent_terms)
        parent_terms = {t for ind in pop for t in terminals_of(ind)}
        self._record(0, pop, np.nan, np.nan)
        for gen in range(1, self.cfg["ngen"] + 1):
            elite = tools.selBest(pop, 1, fit_attr="fitness")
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

    def _record(self, gen, pop, cxm, mum):
        accs = [d.acc for d in pop]
        covs = [d.cov for d in pop]
        self.log.append(dict(gen=gen, acc_max=float(np.max(accs)), acc_mean=float(np.mean(accs)),
                             cov_mean=float(np.mean(covs)), red_mean=float(np.mean([d.red for d in pop])),
                             size_mean=float(np.mean([len(d) for d in pop])), cxpb=cxm, mutpb=mum,
                             nfe=self.nfe))

    def transform(self, X, names=None):
        names = names or self.names
        idx = {f: i for i, f in enumerate(names)}
        cols = {f: X[:, idx[f]] for f in self.names if f in idx}
        return np.column_stack([eval_tree(ind, cols) for ind in self.population])


# ----------------------------------------------------------------------------
# GP baselines (single-objective, standard GP operators)
# ----------------------------------------------------------------------------
class StandardGP(MEFC):
    """Single-objective GP constructor used for MGMC / BFC-GA / 2SGP-W and the
    'partition + standard GP' ablation. fitness_kind in {acc, mgmc, bfcga}."""

    def __init__(self, X_train, y_train, feature_names, pop_size, seed,
                 fitness_kind="acc", ngen=65, cxpb=0.8, mutpb=0.19, tournsize=7, **cfg):
        super().__init__(X_train, y_train, feature_names, pop_size, seed, ngen=ngen, **cfg)
        self.kind = fitness_kind
        self.cxpb_s, self.mutpb_s, self.tournsize = cxpb, mutpb, tournsize
        if fitness_kind == "mgmc":
            _, cnt = np.unique(self.y, return_counts=True)
            p = cnt / cnt.sum()
            self.hy = float(-(p * np.log(p)).sum())

    def _score(self, ind):
        key = str(ind)
        if key not in self.cache:
            x = eval_tree(ind, self.cols)
            acc = self.acc_eval(x)
            if self.kind == "mgmc":
                mi = mutual_info_classif(x.reshape(-1, 1), self.y, random_state=0)[0]
                s = 0.8 * acc + 0.2 * min(mi / self.hy, 1.0)
            elif self.kind == "bfcga":
                s = acc - 0.002 * len(ind)
            else:
                s = acc
            self.cache[key] = (s, acc)
            self.nfe += 1
        return self.cache[key]

    def evaluate(self, pop, parent_terms=None):
        for ind in pop:
            s, acc = self._score(ind)
            ind.acc, ind.cov, ind.red = acc, 0.0, 0.0
            ind.fitness.values = (s, 0.0)

    def run(self):
        random.seed(self.seed)
        np.random.seed(self.seed % (2 ** 32))
        t0 = time.time()
        tb = self.tb
        pop = tb.population(self.pop_size)
        self.evaluate(pop)
        self._record(0, pop, self.cxpb_s, self.mutpb_s)
        for gen in range(1, self.cfg["ngen"] + 1):
            elite = tb.clone(max(pop, key=lambda d: d.fitness.values[0]))
            sel = tools.selTournament(pop, len(pop) - 1, tournsize=self.tournsize,
                                      fit_attr="fitness")
            off = [tb.clone(s) for s in sel]
            for i in range(1, len(off), 2):
                if self.rng.random() < self.cxpb_s:
                    off[i - 1], off[i] = tb.mate(off[i - 1], off[i])
            for i in range(len(off)):
                if self.rng.random() < self.mutpb_s:
                    off[i], = tb.mutate(off[i])
            pop = [elite] + off
            self.evaluate(pop)
            self._record(gen, pop, self.cxpb_s, self.mutpb_s)
        self.runtime = time.time() - t0
        self.population = pop
        return pop
