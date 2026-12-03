"""MTGP-SA baseline (FSSAGP): multi-tree GP feature construction with a subtree archive.

Re-implemented from the full text of Chen K, Dao M, Bi Y, et al., "A new multi-tree Genetic Programming approach
to feature construction in high-dimensional classification", Knowledge-Based Systems 319 (2025) 113643:

- Search-space reduction (Sec. 3.2, Alg. 1): FCBF run twice, once with symmetric uncertainty (SU) and once with
  the absolute correlation coefficient (CC); each keeps the top 50% by relevance to the label and removes
  redundant features (redundancy to an earlier kept feature >= its relevance). Two terminal sets.
- Hybrid multi-tree individuals (Sec. 3.1, Eq. 11): n_tree = n_class * r (r = 2); half of the trees use the SU
  terminal set and half the CC terminal set. Each tree is one constructed feature.
- Fitness (Sec. 3.4, Eqs. 4-9): 0.8 * AvgIG + 0.2 * Distance, AvgIG = (sum IG(f_i) + max IG) / (m + 1),
  Distance = 1 / (1 + exp(-5 (Db - Dw))) with the Czekanowski distance on min-max scaled features.
- Subtree archive (Sec. 3.3, Alg. 2): subtrees scored by |CC| with the label; the top alpha % form the archive
  (smallest subtree kept among equal scores); the new operator (probability beta) replaces the crossover /
  mutation point by an archived subtree; both tree groups are modified at the same time; the archive is updated
  with the subtrees of the modified offspring every generation.
- Parameters (Table 2): {+, -, x, max, if}, max depth 8, population 200, 50 generations, crossover 0.8,
  mutation 0.2, elitism 1, tournament 7, r = 2, alpha = 10 (%), beta = 0.5, gamma = 0.8.

All computations use the training fold only.
"""
import random
import time

import numpy as np
from deap import gp

_P2 = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "max": np.maximum}


def _d2(a, b):
    return a


def _d3(a, b, c):
    return a


def make_pset(names):
    ps = gp.PrimitiveSet("MAIN", 0)
    for n in _P2:
        ps.addPrimitive(_d2, 2, name=n)
    ps.addPrimitive(_d3, 3, name="if3")  # if a > 0 then b else c
    for f in names:
        ps.addTerminal(f, name=f)
    return ps


def eval_tree(tree, cols):
    stack = []
    for node in reversed(tree):
        if isinstance(node, gp.Terminal):
            stack.append(cols[node.name])
        else:
            args = [stack.pop() for _ in range(node.arity)]
            stack.append(np.where(args[0] > 0, args[1], args[2]) if node.name == "if3" else _P2[node.name](*args))
    return np.nan_to_num(np.asarray(stack[0], dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------ information measures
def _codes(X, bins=10):
    """Equal-frequency discretisation of every column (for SU and IG)."""
    X = np.atleast_2d(X.T).T if X.ndim == 1 else X
    out = np.zeros(X.shape, dtype=np.int64)
    for j in range(X.shape[1]):
        q = np.unique(np.quantile(X[:, j], np.linspace(0, 1, bins + 1)[1:-1]))
        out[:, j] = np.searchsorted(q, X[:, j], side="right")
    return out


def _entropy_cols(C, k):
    """Entropy of every column of an integer code matrix with values < k."""
    n, m = C.shape
    cnt = np.zeros((m, k))
    np.add.at(cnt, (np.repeat(np.arange(m), n), C.T.ravel()), 1)
    p = cnt / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)


def _su_with(c0, C, H0, Hs, k):
    """SU between one coded vector c0 and every column of C."""
    J = c0[:, None] * k + C
    Hj = _entropy_cols(J, k * k)
    I = H0 + Hs - Hj
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(H0 + Hs > 0, 2 * I / (H0 + Hs), 0.0)


def fcbf(X, y, crit, keep_frac=0.5, bins=10):
    """FCBF as in Alg. 1 of Chen et al. 2025, with SU or |CC| as the correlation measure."""
    y = np.asarray(y)
    if crit == "su":
        C = _codes(X, bins)
        k = max(bins, int(y.max()) + 1)
        Hs = _entropy_cols(C, k)
        cy = y.astype(np.int64)
        Hy = _entropy_cols(cy[:, None], k)[0]
        rel = _su_with(cy, C, Hy, Hs, k)
    else:
        Xc = (X - X.mean(0)) / (X.std(0) + 1e-12)
        yc = (y - y.mean()) / (y.std() + 1e-12)
        rel = np.abs(Xc.T @ yc) / len(y)
    order = np.argsort(-rel)[: max(1, int(len(rel) * keep_frac))]
    alive = list(order)
    i = 0
    while i < len(alive):
        p = alive[i]
        rest = np.array(alive[i + 1:], dtype=int)
        if len(rest):
            if crit == "su":
                red = _su_with(C[:, p], C[:, rest], Hs[p], Hs[rest], k)
            else:
                red = np.abs(Xc[:, rest].T @ Xc[:, p]) / len(y)
            drop = set(rest[red >= rel[rest]].tolist())
            alive = alive[: i + 1] + [q for q in alive[i + 1:] if q not in drop]
        i += 1
    return np.array(alive, dtype=int)


class FSSAGP:
    def __init__(self, X_train, y_train, names, seed, r=2, pop_size=200, ngen=50, cxpb=0.8, mutpb=0.2,
                 tournsize=7, max_depth=8, alpha=0.10, beta=0.5, gamma=0.8, bins=10):
        self.y = np.asarray(y_train).astype(int)
        self.X, self.names = X_train, list(names)
        self.seed, self.rng = seed, random.Random(seed)
        self.pop_size, self.ngen, self.cxpb, self.mutpb = pop_size, ngen, cxpb, mutpb
        self.tournsize, self.max_depth, self.alpha, self.beta, self.gamma, self.bins = \
            tournsize, max_depth, alpha, beta, gamma, bins
        self.n_class = len(np.unique(self.y))
        self.n_tree = self.n_class * r
        self.half = self.n_tree // 2
        t0 = time.time()
        self.idx_su = fcbf(X_train, self.y, "su", bins=bins)
        self.idx_cc = fcbf(X_train, self.y, "cc", bins=bins)
        self.fs_time = time.time() - t0
        self.cols = {self.names[j]: X_train[:, j] for j in set(self.idx_su) | set(self.idx_cc)}
        self.psets = [make_pset([self.names[j] for j in self.idx_su]), make_pset([self.names[j] for j in self.idx_cc])]
        self.group = [0] * self.half + [1] * (self.n_tree - self.half)
        self.Hy = self._H(self.y)
        self.cache, self.nfe, self.log = {}, 0, []
        self.archive = [[], []]  # per terminal set: list of (score, size, tree)
        self.archive_cap = None
        self._scache = {}
        yc = self.y - self.y.mean()
        self._yc, self._ynorm = yc, np.sqrt((yc ** 2).sum()) + 1e-12

    # ------------------------------------------------------------------ fitness
    @staticmethod
    def _H(v):
        _, c = np.unique(v, return_counts=True)
        p = c / c.sum()
        return float(-(p * np.log2(p)).sum())

    def _ig(self, f):
        q = np.unique(np.quantile(f, np.linspace(0, 1, self.bins + 1)[1:-1]))
        b = np.searchsorted(q, f, side="right")
        h = 0.0
        for v in np.unique(b):
            m = b == v
            h += m.mean() * self._H(self.y[m])
        return self.Hy - h

    def _distance(self, F):
        lo, hi = F.min(0), F.max(0)
        V = (F - lo) / np.where(hi > lo, hi - lo, 1.0)
        num = 2 * np.minimum(V[:, None, :], V[None, :, :]).sum(-1)
        den = (V[:, None, :] + V[None, :, :]).sum(-1)
        D = 1 - np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)
        same = self.y[:, None] == self.y[None, :]
        np.fill_diagonal(same, False)
        diff = self.y[:, None] != self.y[None, :]
        Db = np.where(diff, D, np.inf).min(1).mean()
        Dw = np.where(same, D, -np.inf).max(1)
        Dw = Dw[np.isfinite(Dw)].mean()
        return 1.0 / (1.0 + np.exp(-5 * (Db - Dw)))

    def features(self, ind, cols=None):
        cols = self.cols if cols is None else cols
        return np.column_stack([eval_tree(t, cols) for t in ind])

    def fitness(self, ind):
        key = "|".join(str(t) for t in ind)
        if key not in self.cache:
            F = self.features(ind)
            ig = [self._ig(F[:, j]) for j in range(F.shape[1])]
            avg_ig = (sum(ig) + max(ig)) / (len(ig) + 1)
            self.cache[key] = self.gamma * avg_ig + (1 - self.gamma) * self._distance(F)
            self.nfe += 1
        return self.cache[key]

    # ------------------------------------------------------------------ archive
    def _score(self, tree):
        k = str(tree)
        if k in self._scache:
            return self._scache[k]
        v = eval_tree(tree, self.cols)
        vc = v - v.mean()
        n = np.sqrt((vc ** 2).sum())
        self._scache[k] = float(abs(vc @ self._yc) / (n * self._ynorm)) if n > 0 else 0.0
        return self._scache[k]

    def _subtrees(self, ind):
        for ti, t in enumerate(ind):
            for node in range(len(t)):
                if t[node].arity > 0:  # subtrees start at an internal node
                    yield self.group[ti], gp.PrimitiveTree(t[t.searchSubtree(node)])

    def _update_archive(self, inds):
        for g in (0, 1):
            seen = {str(s[2]) for s in self.archive[g]}
            cand = list(self.archive[g])
            for gg, sub in (x for ind in inds for x in self._subtrees(ind)):
                if gg == g and str(sub) not in seen:
                    seen.add(str(sub))
                    cand.append((self._score(sub), len(sub), sub))
            cand.sort(key=lambda s: (-round(s[0], 12), s[1]))
            pruned, last = [], None
            for s in cand:  # among equal scores keep the smallest subtree
                sc = round(s[0], 12)
                if sc != last:
                    pruned.append(s)
                    last = sc
            if self.archive_cap is None:
                self.archive_cap = [None, None]
            if self.archive_cap[g] is None:  # alpha % of the subtrees of the initial population
                self.archive_cap[g] = max(1, int(round(self.alpha * len(cand))))
            self.archive[g] = pruned[: self.archive_cap[g]]

    # ------------------------------------------------------------------ operators
    def _ok(self, t):
        return t.height <= self.max_depth

    def _replace_point(self, t, g, sub):
        t = gp.PrimitiveTree(t)
        node = self.rng.randrange(len(t))
        t[t.searchSubtree(node)] = list(sub)
        return t

    def _pick(self):
        return self.rng.randrange(self.half), self.half + self.rng.randrange(self.n_tree - self.half)

    def _std_cx(self, a, b):
        for i in self._pick():
            c1, c2 = gp.cxOnePoint(gp.PrimitiveTree(a[i]), gp.PrimitiveTree(b[i]))
            if self._ok(c1):
                a[i] = c1
            if self._ok(c2):
                b[i] = c2

    def _std_mut(self, a):
        for i in self._pick():
            g = self.group[i]
            t = self._replace_point(a[i], g, gp.genFull(self.psets[g], min_=0, max_=2))
            if self._ok(t):
                a[i] = t

    def _new_op(self, *inds):
        for a in inds:
            for i in self._pick():
                g = self.group[i]
                if not self.archive[g]:
                    continue
                t = self._replace_point(a[i], g, self.rng.choice(self.archive[g])[2])
                if self._ok(t):
                    a[i] = t

    def _tour(self, pop):
        return max(self.rng.sample(pop, self.tournsize), key=self.fitness)

    # ------------------------------------------------------------------ run
    def run(self):
        random.seed(self.seed)
        pop = []
        for _ in range(self.pop_size):
            ind = []
            for i in range(self.n_tree):
                g = self.group[i]
                ind.append(gp.PrimitiveTree(gp.genHalfAndHalf(self.psets[g], min_=2, max_=6)))
            pop.append(ind)
        self._update_archive(pop)
        t0 = time.time()
        for gen in range(self.ngen + 1):
            fits = [self.fitness(ind) for ind in pop]
            best = pop[int(np.argmax(fits))]
            self.log.append(dict(gen=gen, fit_max=float(max(fits)), fit_mean=float(np.mean(fits)), nfe=self.nfe))
            if gen == self.ngen:
                break
            off = [[gp.PrimitiveTree(t) for t in best]]  # elitism 1
            modified = []
            while len(off) < self.pop_size:
                if self.rng.random() < self.cxpb:
                    a = [gp.PrimitiveTree(t) for t in self._tour(pop)]
                    b = [gp.PrimitiveTree(t) for t in self._tour(pop)]
                    if self.rng.random() < self.beta:
                        self._new_op(a, b)
                    else:
                        self._std_cx(a, b)
                    off += [a, b]
                    modified += [a, b]
                else:
                    a = [gp.PrimitiveTree(t) for t in self._tour(pop)]
                    if self.rng.random() < self.beta:
                        self._new_op(a)
                    else:
                        self._std_mut(a)
                    off.append(a)
                    modified.append(a)
            pop = off[: self.pop_size]
            self._update_archive(modified)
        self.best = max(pop, key=self.fitness)
        self.runtime = time.time() - t0
        return self

    def transform(self, X, names):
        cols = {n: X[:, j] for j, n in enumerate(names) if n in self.cols}
        return self.features(self.best, cols)
