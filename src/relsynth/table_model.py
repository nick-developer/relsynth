# SPDX-License-Identifier: Apache-2.0
"""Attribute model of one table: the engine's encoding of its modelled columns
(codecs, joined dependent categoricals, features for segment discovery) and the
generator plug-in that fits and samples them (relsynth.generators; the default
is the Bayesian Gaussian copula of generators/copula.py)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln, ndtr, ndtri

from .marginals import MODELLED, Codec


def modelled_columns(tspec, exclude=()):
    return [c for c, cs in tspec["columns"].items()
            if cs["type"] in MODELLED and c not in exclude]


class JointCodec:
    """Strongly dependent low-cardinality categoricals modelled as one
    categorical over their observed combinations (a Dirichlet-categorical joint,
    as in a Bayesian network clique), so that their joint law is kept exactly
    instead of through a latent order.  Combinations never observed have no
    level, so they are structural zeros of the joint."""

    def __init__(self, parts, xs):
        self.parts = tuple(parts)
        self.name = "|".join(c.name for c in self.parts)
        self.ctype, self.kind, self.is_int = "categorical", "discrete", False
        self.min = self.max = None
        combo = pd.Series(list(zip(*xs)))
        self.levels = list(combo.value_counts().index)

    def encode_parts(self, xs):
        idx = {v: i for i, v in enumerate(self.levels)}
        return np.array([idx.get(t, -1) for t in zip(*xs)], dtype=np.int64)

    def decode_parts(self, arr, rng=None):
        arr = np.asarray(arr)
        k = len(self.parts)
        lv = self.levels + [(-1,) * k]
        out = []
        for q, cd in enumerate(self.parts):
            codes = np.array([lv[i][q] if i >= 0 else -1 for i in arr], dtype=np.int64)
            out.append(cd.decode(codes, rng).to_numpy())
        return out


SAME = "__SAME__"


def _same_mask(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Rows whose two values are set and equal."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    return (a.notna() & b.notna() & (a.astype(object) == b.astype(object))).to_numpy()


def _same_value_pairs(df: pd.DataFrame, cols, min_share: float, kmin: int) -> dict:
    """Pairs of categoricals over one set of codes that mostly hold the same value
    in a row (first and last care unit, billing and shipping country, previous and
    current status): {b: a}, b to be modelled through the pair.  A Gaussian copula
    keeps their dependence only through a latent order of the levels, so neighbouring
    levels swap and the equal share falls far below the source's (an ICU's first and
    last unit agree in 92% of the source stays, 40-49% of the synthetic ones); the
    joint categorical of the dependent-categorical join is refused for such pairs once
    the two columns have more than about eight levels each.  A pair is kept when at
    least min_share of the rows (0 turns this off) and at least kmin rows hold equal
    values, and the equal share is at least twice the chance share sum_v p_a(v) p_b(v)
    of independent columns; b is the later column, each column is in one pair at most."""
    if not min_share or min_share <= 0 or len(cols) < 2 or not len(df):
        return {}
    n = len(df)
    vc = {c: df[c].value_counts() / n for c in cols}
    cand = []
    for i, a in enumerate(cols):
        pa = vc[a]
        for b in cols[i + 1:]:
            pb = vc[b]
            common = pa.index.intersection(pb.index)
            # the marker must not be a value of b; equal shares above min_share need the
            # common codes to hold at least that share in both columns
            if len(common) < 2 or SAME in pb.index or min(pa[common].sum(), pb[common].sum()) < min_share:
                continue
            eq = _same_mask(df[a], df[b])
            share, chance = eq.mean(), float((pa[common] * pb[common]).sum())
            if share >= min_share and eq.sum() >= kmin and share >= 2 * chance:
                cand.append((-share, i, a, b))
    pairs, used = {}, set()
    for _s, _i, a, b in sorted(cand):
        if a not in used and b not in used:
            pairs[b] = a
            used |= {a, b}
    return pairs


def _same_encode(a: pd.Series, b: pd.Series) -> pd.Series:
    """b with the rows that hold a's value marked SAME (the copula then models the
    share of equal rows with the other columns, and b's own value where they differ)."""
    out = b.reset_index(drop=True).astype(object).copy()
    out[_same_mask(a, b)] = SAME
    out.index = b.index
    return out


def same_pool(b: pd.Series, kmin: int) -> list:
    """b's source values held by at least kmin rows, with their shares: the fallback of
    same_decode when a batch has no row of its own value to draw from."""
    vc = b.dropna().value_counts()
    vc = vc[vc.to_numpy() >= max(int(kmin), 1)]
    return [vc.index.tolist(), (vc.to_numpy() / vc.sum()).tolist()] if len(vc) else [[], []]


def same_decode(cols: dict, same_as: dict, rng=None, marker=SAME, pool=None) -> None:
    """Decoded columns: rows of b drawn as the marker take a's value (in place).  The
    marker stands only for rows where a is set, so where a was drawn null b takes a
    value drawn from b's own rows instead (never a null the source does not have); a
    batch with none of them draws from b's fitted values (same_pool)."""
    for b, a in (same_as or {}).items():
        if b in cols and a in cols:
            v = np.asarray(cols[b], dtype=object).copy()
            av = np.asarray(cols[a], dtype=object)
            m = np.array([isinstance(x, str) and x == marker for x in v], dtype=bool)
            anull = pd.isna(pd.Series(av)).to_numpy()
            v[m & ~anull] = av[m & ~anull]
            lost = np.flatnonzero(m & anull)
            if len(lost):
                own = v[~m & ~pd.isna(pd.Series(v)).to_numpy()]
                rng = rng or np.random.default_rng(0)
                lv, pr = (pool or {}).get(b) or ([], [])
                if len(own):
                    v[lost] = own[rng.integers(0, len(own), len(lost))]
                elif len(lv):
                    v[lost] = np.asarray(lv, dtype=object)[rng.choice(len(lv), size=len(lost), p=np.asarray(pr, float))]
                else:
                    v[lost] = None
            cols[b] = v


def _latent_draw(lo, hi, rng):
    """Z ~ N(0, 1) truncated to (lo, hi]: inverse cdf of a uniform on (Phi(lo), Phi(hi)]."""
    a, b = ndtr(lo), ndtr(hi)
    u = a + (b - a) * rng.random(len(a))
    return ndtri(np.clip(u, 1e-12, 1 - 1e-12))


def _dm_logmarginal(counts, alpha=1.0):
    """Dirichlet(alpha)-multinomial log marginal of a sequence with these level counts."""
    counts = np.asarray(counts, float)
    L = len(counts)
    return float(gammaln(L * alpha) - gammaln(counts.sum() + L * alpha)
                 + (gammaln(counts + alpha) - gammaln(alpha)).sum())


def fd_log_bf(a, b, eps=1e-3):
    """log Bayes factor for "a determines b" (functional dependency, up to rare
    exceptions of probability eps) against "b independent of a".  Codes are ints
    with -1 = null, a level of its own.  Under both models b's values follow a
    Dirichlet(1)-categorical; under the dependency only the first row of each
    level of a draws from it, and every later row repeats that value w.p. 1-eps.
    Each repeated agreement therefore earns about -log p(b) nats, so a near-unique
    a (no repeats) never qualifies, however sparse the table."""
    a = np.asarray(a)
    b = np.asarray(b)
    if not len(a):
        return 0.0
    _, bi = np.unique(b, return_inverse=True)
    L = int(bi.max()) + 1
    if L < 2:
        return 0.0
    m0 = _dm_logmarginal(np.bincount(bi, minlength=L))
    order = np.lexsort((np.arange(len(a)), a))
    a_s, b_s = a[order], bi[order]
    first = np.r_[True, a_s[1:] != a_s[:-1]]
    m1 = _dm_logmarginal(np.bincount(b_s[first], minlength=L))
    head = np.maximum.accumulate(np.where(first, np.arange(len(a_s)), 0))
    agree = b_s[~first] == b_s[head[~first]]
    m1 += agree.sum() * np.log1p(-eps) + (~agree).sum() * (np.log(eps) - np.log(L - 1))
    return m1 - m0


def _cramers_v(x, y):
    ct = pd.crosstab(x, y).to_numpy().astype(float)
    if min(ct.shape) < 2:
        return 0.0
    n = ct.sum()
    e = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / n
    chi2 = ((ct - e) ** 2 / np.maximum(e, 1e-12)).sum()
    return float(np.sqrt(chi2 / n / (min(ct.shape) - 1)))


class TableModel:
    def __init__(self, tname, tspec, df: pd.DataFrame, cfg, exclude=(), aux=None, rule_groups=()):
        """aux: optional list of (name, column spec, series) of parent attributes
        joined onto each row.  They enter the copula, and at synthesis the row's
        own columns are drawn conditionally on its synthetic parent's values.
        rule_groups: sets of the table's own columns that check rules constrain
        together (_join_rule_linked)."""
        self.tname = tname
        self.role = tspec.get("role")
        self.cfg = cfg
        self.cols = modelled_columns(tspec, exclude)
        mcfg = cfg["marginals"]
        kmin = cfg.get("privacy", {}).get("suppress_small_counts", 5)
        self.same_as = _same_value_pairs(df, [c for c in self.cols if tspec["columns"][c]["type"] == "categorical"],
                                         float(mcfg.get("same_value_pairs", 0.0) or 0.0), kmin)
        self.same_pool = {}
        if self.same_as:
            df = df.copy()
            for b, a in self.same_as.items():
                self.same_pool[b] = same_pool(df[b], kmin)
                df[b] = _same_encode(df[a], df[b])
        self.codecs = [Codec(c, tspec["columns"][c], df[c], max_levels=mcfg["max_levels"], tail_min=kmin,
                             discrete_int_max=int(mcfg.get("discrete_int_max", 30)))
                       for c in self.cols]
        self.X = [cd.encode(df[cd.name]) for cd in self.codecs]
        self.n_rows = len(df)               # also when no column is modelled (keys and identifiers only)
        self.fd_groups: list = []
        self.aux = []
        for name, cs, ser in (aux or []):
            # numbers stay continuous: the codec is built on the values joined onto the
            # rows, which can be few (a fact over 20 stores) although the parent column
            # has many; a discrete codec would encode every other synthetic parent value
            # as null and condition the row on the wrong end of the scale
            cd = Codec(name, cs, ser, max_levels=mcfg["max_levels"], discrete_int_max=0)
            self.codecs.append(cd)
            self.X.append(cd.encode(ser.reset_index(drop=True)))
            self.cols.append(name)
            self.aux.append(name)
        self.out_cols = [c for c in self.cols if c not in self.aux]
        self.rule_groups: list = []
        self._join_rule_linked(rule_groups, int(mcfg.get("joint_max_levels", 64)), kmin)
        self._join_functional_dependencies(cfg["marginals"].get("fd_bf", 100.0))
        self._join_dependent_categoricals(cfg["marginals"].get("joint_max_levels", 64),
                                          cfg["marginals"].get("joint_min_cramers_v", 0.3))
        self._order_nominal_levels()
        self.generator: Any = None   # set by the engine (relsynth.generators); copula if left unset
        self.compute: Any = None

    def _join_rule_linked(self, groups, max_levels, kmin):
        """Categoricals that check rules constrain together (a transaction's type,
        operation and symbol) are joined into one categorical over their observed
        combinations, so that rows drawn from the model already lie in the rules'
        support and their joint law is the source's; drawn through the copula one
        by one, most draws break the rules and rejecting them shifts each column's
        shares.  A group is joined when it has at most max_levels combinations and
        every combination is held by at least kmin rows (the small-count
        threshold), so the joint discloses no combination rarer than a level of a
        single column may be; otherwise it is left to the other joins."""
        cand = {cd.name: i for i, cd in enumerate(self.codecs)
                if cd.kind == "discrete" and cd.ctype in ("categorical", "boolean") and cd.name not in self.aux
                and not isinstance(cd, JointCodec)}
        merged: list[set] = []
        for g in groups:
            g = {c for c in g if c in cand}
            if len(g) < 2:
                continue
            for m in [m for m in merged if m & g]:
                merged.remove(m)
                g |= m
            merged.append(g)
        drop = []
        for g in merged:
            m = sorted(cand[c] for c in g)
            combos = pd.Series(list(zip(*[self.X[i].tolist() for i in m]))).value_counts()
            if len(combos) > max_levels or (self.n_rows and combos.min() < kmin):
                continue
            jc = JointCodec([self.codecs[i] for i in m], [self.X[i] for i in m])
            self.X[m[0]] = jc.encode_parts([self.X[i] for i in m])
            self.codecs[m[0]], self.cols[m[0]] = jc, jc.name
            self.rule_groups.append([c.name for c in jc.parts])
            drop += m[1:]
        for j in sorted(drop, reverse=True):
            del self.codecs[j], self.X[j], self.cols[j]

    def _join_functional_dependencies(self, bf):
        """Categoricals linked by functional dependencies (city -> state -> country,
        product -> category) are joined into one categorical over their observed
        combinations.  A dependency a -> b is accepted on a decisive Bayes factor
        (fd_log_bf); a group is joined only if it has no more combinations than its
        finest member has levels (plus the exceptions), so the joint discloses
        nothing beyond that column and keeps the dependency exactly."""
        cand = [i for i, cd in enumerate(self.codecs)
                if cd.kind == "discrete" and cd.ctype in ("categorical", "boolean") and cd.name not in self.aux
                and not isinstance(cd, JointCodec) and "__OTHER__" not in cd.levels]
        if len(cand) < 2:
            return
        n = self.n_rows
        lbf = np.log(bf)
        parent = {i: i for i in cand}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        # the test is run on a fixed subsample of large tables (the evidence only grows with n)
        fd_rows = int(self.cfg["marginals"].get("fd_sample_rows", 50000))
        sub = np.random.default_rng(0).permutation(n)[:fd_rows] if n > fd_rows else slice(None)
        for i in cand:
            for j in cand:
                if i != j and find(i) != find(j) and fd_log_bf(self.X[i][sub], self.X[j][sub]) > lbf:
                    parent[find(j)] = find(i)
        comps = {}
        for i in cand:
            comps.setdefault(find(i), []).append(i)
        joins = []
        for members in comps.values():
            if len(members) < 2:
                continue
            combos = len(set(zip(*[self.X[i].tolist() for i in members])))
            finest = max(len(np.unique(self.X[i])) for i in members)
            if combos <= finest + int(np.ceil(1e-3 * n)):
                joins.append(sorted(members))
        if not joins:
            return
        self.fd_groups = [[self.codecs[i].name for i in m] for m in joins]
        drop = []
        for m in joins:
            jc = JointCodec([self.codecs[i] for i in m], [self.X[i] for i in m])
            i0 = m[0]
            self.X[i0] = jc.encode_parts([self.X[i] for i in m])
            self.codecs[i0], self.cols[i0] = jc, jc.name
            drop += m[1:]
        for j in sorted(drop, reverse=True):
            del self.codecs[j], self.X[j], self.cols[j]

    def _join_dependent_categoricals(self, max_levels, min_v):
        cand = [i for i, cd in enumerate(self.codecs)
                if cd.kind == "discrete" and cd.ctype in ("categorical", "boolean") and cd.name not in self.aux
                and not isinstance(cd, JointCodec) and len(cd.levels) + 1 <= max_levels]
        pairs = []
        for ii, i in enumerate(cand):
            for j in cand[ii + 1:]:
                if (len(self.codecs[i].levels) + 1) * (len(self.codecs[j].levels) + 1) > max_levels:
                    continue
                v = _cramers_v(self.X[i], self.X[j])
                if v >= min_v:
                    pairs.append((v, i, j))
        used, joins = set(), []
        for _v, i, j in sorted(pairs, reverse=True):
            if i in used or j in used:
                continue
            used |= {i, j}
            joins.append((i, j))
        for i, j in joins:
            jc = JointCodec([self.codecs[i], self.codecs[j]], [self.X[i], self.X[j]])
            self.codecs[i], self.X[i], self.cols[i] = jc, jc.encode_parts([self.X[i], self.X[j]]), jc.name
        for j in sorted([j for _, j in joins], reverse=True):
            del self.codecs[j], self.X[j], self.cols[j]

    # Gaussian copulas need an order on nominal levels. We order each nominal
    # column's levels by the mean first-principal-component score of the other
    # columns within that level, so that the latent order tracks the dominant
    # dependence direction (binary columns need no ordering).
    def _order_nominal_levels(self):
        if len(self.cols) < 2:
            return
        S = np.column_stack([self._quick_scores(i) for i in range(len(self.cols))])
        for i, cd in enumerate(self.codecs):
            if cd.ctype != "categorical" or len(cd.levels) <= 2:
                continue
            # order by the mean of the most strongly associated other column
            # (largest correlation ratio), so that dependence stays monotone
            x = self.X[i]
            V = len(cd.levels)
            # rows of each level, in row order, by one stable sort (the same values in
            # the same order as v[x == l], so the means are bit-identical)
            order = np.argsort(x, kind="stable")
            start = np.searchsorted(x[order], np.arange(V), side="left")
            nl = np.bincount(x[x >= 0], minlength=V)[:V]
            best, means = -1.0, None
            for j in range(S.shape[1]):
                if j == i:
                    continue
                v = S[:, j]
                vs = v[order]
                mj = np.array([vs[start[l]:start[l] + nl[l]].mean() if nl[l] else 0.0 for l in range(V)])
                tot = v.var() * len(v)
                eta = (nl * (mj - v.mean()) ** 2).sum() / tot if tot > 0 else 0.0
                if eta > best:
                    best, means = eta, mj
            if means is None:
                continue
            perm = np.argsort(means)
            inv = np.empty_like(perm)
            inv[perm] = np.arange(len(perm))
            cd.levels = [cd.levels[j] for j in perm]
            self.X[i] = np.where(x >= 0, inv[np.maximum(x, 0)], -1)

    def _quick_scores(self, i):
        x = self.X[i]
        if self.codecs[i].kind == "discrete":
            v = x.astype(float)
            v[x < 0] = -1
        else:
            v = np.where(np.isnan(x), np.nanmin(x) - 1 if np.isfinite(np.nanmin(x)) else 0, x) \
                if np.isnan(x).any() else x
        r = pd.Series(v).rank(method="average").to_numpy()
        return ndtri(r / (len(r) + 1))

    # fitted parameters of the copula generator that 1.0 code read from the table model
    # (the science checks, the exported model); read through to the generator
    _GENERATOR_ATTRS = frozenset({"copulas", "pooled", "group_m", "global_m", "coarse_m", "group_n", "independent"})

    def __getattr__(self, name):
        gen = self.__dict__.get("generator")
        if name in TableModel._GENERATOR_ATTRS and gen is not None and hasattr(gen, name):
            return getattr(gen, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    # ---- the attribute generator (relsynth.generators): the encoding above is the
    # engine's; fitting and sampling the attribute values is the generator's
    @property
    def fitted(self):
        return self.generator is not None and self.generator.fitted

    def fit(self, groups=None, parent=None, rng=None, per_group_copula=True, family=None, order=None):
        """groups: int label per row (None = one group). parent: dict group -> coarser
        group label, used as the back-off of small groups.  family, order: the anchor row
        and order key of every row (contract 1.1), handed only to a generator that
        declares ``family`` conditioning."""
        from .generators.contract import FitContext
        rng = rng or np.random.default_rng()
        if self.generator is None:
            from .generators.registry import default_registry
            self.generator = default_registry().create("copula")
        ctx = FitContext(groups=None if groups is None else np.asarray(groups), parent=parent or {},
                         per_group=per_group_copula, rng=rng, config=self.cfg,
                         options=self.generator.options, compute=self.compute, table=self.tname)
        if self.uses_family and family is not None:
            ctx.family = np.asarray(family, np.int64)
            ctx.order = None if order is None else np.asarray(order, float)
        self.generator.fit(self, ctx)
        self.generator.fitted = True
        return self

    @property
    def uses_family(self) -> bool:
        """The generator models the rows of a family jointly (contract 1.1)."""
        gen = self.generator
        return gen is not None and "family" in getattr(gen.capabilities, "conditioning", ())

    def redraw(self, rng, mode="draw"):
        """Parameters of one synthetic dataset: one posterior draw of the
        generator's parameters (posterior means in mean mode) and the weights of
        pooled tail levels."""
        if not self.fitted:
            return self
        self.generator.posterior_draw(rng, mode)
        for cd in self.codecs:
            for part in getattr(cd, "parts", [cd]):
                if hasattr(part, "redraw_tail"):
                    part.redraw_tail(rng, mode)
        return self

    def copula_info(self):
        return self.generator.uncertainty() if self.fitted else {}

    def fitted_groups(self):
        return self.generator.fitted_groups()

    def sample(self, groups, rng, given: pd.DataFrame | None = None, family=None, order=None,
               siblings: pd.DataFrame | None = None, position=None) -> pd.DataFrame:
        from .generators.contract import Conditioning
        groups = np.asarray(groups)
        if given is not None and "parent" not in self.generator.capabilities.conditioning:
            given = None
        cond = Conditioning(groups, given)
        if self.uses_family and family is not None:
            cond.family = np.asarray(family, np.int64)
            cond.order = None if order is None else np.asarray(order, float)
            cond.siblings = siblings
            cond.position = None if position is None else np.asarray(position, np.int64)
        df = self.generator.sample(len(groups), cond, rng)
        if list(df.columns) != self.out_cols or (self.out_cols and len(df) != len(groups)):
            from .generators.contract import GeneratorError
            raise GeneratorError(f"{self.tname}: generator {self.generator.name} returned columns "
                                 f"{list(df.columns)} x {len(df)} rows, expected {self.out_cols} x {len(groups)}")
        return df

    def decode(self, out, rng) -> pd.DataFrame:
        """Encoded values (rows x cols, aux columns ignored) -> the table's own
        columns, decoded by their codecs (a joint codec gives each part)."""
        cols = {}
        for j, cd in enumerate(self.codecs):
            if cd.name in self.aux:
                continue
            v = out[:, j]
            if cd.kind == "discrete":
                v = v.astype(np.int64)
            if isinstance(cd, JointCodec):
                for part, vals in zip(cd.parts, cd.decode_parts(v, rng)):
                    cols[part.name] = vals
            else:
                cols[cd.name] = cd.decode(v, rng).to_numpy()
        same_decode(cols, self.same_as, rng, pool=getattr(self, "same_pool", None))
        return pd.DataFrame({c: cols[c] for c in self.out_cols})

    def features(self):
        """Per-row features for segment discovery: numeric normal scores and
        categorical codes."""
        num, cat, ncat = [], [], []
        for cd, x in zip(self.codecs, self.X):
            if cd.kind == "continuous":
                v = x.copy()
                ok = ~np.isnan(v)
                r = pd.Series(v[ok]).rank(method="average").to_numpy()
                s = np.zeros(len(v))
                s[ok] = ndtri(r / (ok.sum() + 1))
                num.append(s)
                if (~ok).any():
                    cat.append((~ok).astype(np.int64))
                    ncat.append(2)
            else:
                V = len(cd.levels)
                if V > 30:
                    continue
                cat.append(np.where(x < 0, V, x))
                ncat.append(V + 1)
        Xn = np.column_stack(num) if num else np.zeros((self.n_rows, 0))
        Xc = np.column_stack(cat) if cat else np.zeros((Xn.shape[0], 0), dtype=np.int64)
        return Xn, Xc, ncat
