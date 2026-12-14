# SPDX-License-Identifier: Apache-2.0
"""Fit a whole-database model from a spec + tables and synthesise a new
database with the same structure (layer 1 algorithm 5, top-down synthesis).

v0.3 adds, on top of the v0.2 model:
  * strata: latent segments nested in the rows of small copied parents
  * structural zeros/ones in every rate, presence and categorical parameter
  * occupancy (grain) models for facts with unique or near-unique pairs
  * virtual dimensions: a categorical column in a fact's unique key
  * nested facts: a fact referencing another fact through a composite key
  * uniqueness of foreign-key tuples and key rules on entities (exact
    conditioning by Metropolis-Hastings on the constrained product measure)
  * lookup columns, cross-table aggregate rules, a safe rule language
  * DP count model for under-dispersed single-dimension facts
  * marginal back-off to the more informative dimension for small fact blocks
"""
from __future__ import annotations

import math
import logging
import time
import traceback

import numpy as np
import pandas as pd
from scipy.special import betaln, gammaln, ndtri

from .counts import choose_count_model, nb_size_pooled
from .data import coerce
from .expr import check_mask, derive_values, names_in, split_assignment
from .generators.contract import GeneratorError
from .pii import PiiGenerator
from .prepare import (_index, _keystr, _tuple_frame, compute_aggregate, lookup_column, lookup_deps, make_resolver,
                      prepare_source)
from .scenarios import active as scenario_active
from .scoped import describe, is_scoped, relabel_any, rule_ok, scope_columns, scope_mask
from .relational import (STRUCT_KAPPA, Entity, OccRel, PairRel, RelationalModel, SingleRel, TreeRel,
                         dispersion_alpha, gumbel_argmax, multiplicity_marginal, poisson_dup_test,
                         sparse_dirichlet_draw, tree_depth)
from .posterior import MeanRNG
from .spec import SpecError, null_path_link, resolve_path, simple_fks, table_edges, topo_order
from .settings import table_config
from .table_model import TableModel
from . import binary as _binary
from . import textgen as _textgen
from .text import TextModel
from .transform import Plan, offset_keys

_NULL_KEY = "\x00null"                    # group key of null values where nulls form a group

BUCKET_FREQ = {"day": "D", "week": "W", "month": "MS", "quarter": "QS", "year": "YS"}
VDIM = "__vdim__"
# hidden per-row draws (stated distributions, soft-rule choices, group-effect
# priorities) are kept in these columns while a table is built, so that rules are
# checked on the very draws that are kept and recomputing a frame reuses them;
# HIDDEN_SET marks the rows whose draws are made (False/missing: draw afresh)
HIDDEN_SET = "__hidden_set__"
HIDDEN_PREFIXES = ("__dist_", "__soft_z_", "__soft_d_", "__ge_r_")


def _fresh_rows(df, hc):
    """Rows whose hidden draw in column hc is still to be made: all rows when hc is
    absent; otherwise the rows whose HIDDEN_SET mask is False or missing (none
    when the frame has no mask: its draws are all made)."""
    if hc not in df.columns:
        return np.ones(len(df), bool)
    if HIDDEN_SET not in df.columns:
        return np.zeros(len(df), bool)
    return ~df[HIDDEN_SET].fillna(False).to_numpy(dtype=bool)


def _natural_sort(keys):
    """Key labels in their natural order: labels made of a common text prefix and a
    number ("O9" < "O10") by the number, anything else as np.sort does."""
    keys = np.asarray(keys)
    if keys.dtype == object and len(keys) and all(isinstance(k, str) for k in keys):
        parts = pd.Series(keys).str.extract(r"^(.*?)(\d+)$")
        if parts[1].notna().all():
            order = np.lexsort((keys, parts[1].astype(np.int64).to_numpy(), parts[0].to_numpy(dtype=object)))
            return keys[order]
    return np.sort(keys)


def _remap(m, col):
    """Values of col through the mapping m (unmapped values and nulls, pd.NA
    included, kept as they are)."""
    return pd.array([x if pd.isna(x) else m.get(x, x) for x in col.tolist()], dtype=object)


def _hidden_cols(df):
    return [c for c in df.columns if c == HIDDEN_SET or c.startswith(HIDDEN_PREFIXES)]


def _mark_fresh(df, idx):
    """Rows idx are redrawn: their hidden draws are made again on the next recompute."""
    if HIDDEN_SET in df.columns and len(idx):
        hs = df[HIDDEN_SET].fillna(False).to_numpy(dtype=bool, copy=True)
        hs[idx] = False
        df[HIDDEN_SET] = hs


def _scores(x):
    """Rank-based normal scores of a numeric vector (nan -> 0)."""
    ok = ~np.isnan(x)
    out = np.zeros(len(x))
    if ok.sum():
        r = pd.Series(x[ok]).rank(method="average").to_numpy()
        out[ok] = ndtri(r / (ok.sum() + 1))
    return out


def _is_null(v):
    """True for None, pd.NA, pd.NaT and float NaN."""
    return v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and math.isnan(v))


def _has_null(k):
    """A key with a null part never collides (SQL unique semantics); NaN and pd.NA
    are nulls as None is."""
    return any(_is_null(v) for v in k) if isinstance(k, tuple) else _is_null(k)


def _bias_corrected_mi(x, y):
    """Mutual information (nats) between two label vectors minus its
    Miller-Madow small-sample bias (R-1)(C-1)/(2n)."""
    n = len(x)
    if n == 0:
        return 0.0
    ct = pd.crosstab(pd.Series(x), pd.Series(y)).to_numpy().astype(float)
    p = ct / n
    pr, pc = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / (pr @ pc)[nz])).sum()
    return float(mi - (ct.shape[0] - 1) * (ct.shape[1] - 1) / (2 * n))


def _surrogate_label(t, c):
    """Readable stem for generated labels: the column name, or the table name for
    generic columns (Artist.Name -> "Artist", Customer.Company -> "Company")."""
    import re as _re
    base = _re.sub(r"^(dim|fact|fct|tbl|ref|lkp)_", "", t, flags=_re.I)
    return base if _re.fullmatch(r"(?i)(name|title|label|description|desc|text)", c) else c


def _dp_floor(dp, mandatory):
    """DP count state whose base measure keeps mandatory participation: with every
    parent observed with a child (Prop. on mandatory participation) the base is
    1 + Poisson(lambda - 1), so new atoms are never 0 (one Contoso order had no lines)."""
    if dp is None or not mandatory:
        return dp
    return {**dp, "min": 1}


def _start_counts(f, M, R, rng):
    """Start of the pairwise Gibbs chain of _conditional_counts: M i.i.d. draws
    from f (unnormalised on 0..len(f)-1), brought to the total R by redrawing one
    member at a time from f restricted to the values between its count and the
    total (no overshoot).  From the balanced start (every count R/M) a large count
    needs many pairwise moves, so within the chain's sweeps a segment's rare large
    counts (a customer with 27 orders) were in practice never drawn; this start
    begins near the conditional law (Prop. 1782)."""
    p = f / f.sum()
    N = rng.choice(len(f), size=M, p=p).astype(np.int64)
    diff = int(R - N.sum())
    cdf = np.cumsum(p)
    steps = 0
    while diff != 0 and steps < 20 * M:
        steps += 1
        j = int(rng.integers(M))
        c = int(N[j])
        lo, hi = (c + 1, c + diff) if diff > 0 else (c + diff, c - 1)
        lo, hi = max(lo, 0), min(hi, len(f) - 1)
        if lo > hi:
            continue
        mass = cdf[hi] - (cdf[lo - 1] if lo > 0 else 0.0)
        if mass <= 0:
            continue
        u = (cdf[lo - 1] if lo > 0 else 0.0) + rng.random() * mass
        v = int(min(max(np.searchsorted(cdf, u, side="right"), lo), hi))
        diff -= v - c
        N[j] = v
    if diff > 0:                        # unreachable under f: spread the rest evenly
        N += diff // M
        N[rng.choice(M, size=diff % M, replace=False)] += 1
    while diff < 0:                     # take one from each positive count in turn
        pos = np.flatnonzero(N > 0)
        take = rng.permutation(pos)[:-diff]
        N[take] -= 1
        diff += len(take)
    assert N.sum() == R, "start counts must hit the total"
    return N


def _balance_totals(seg_of, zc, seg_p, M, dp, need, rng, sweeps=4):
    """Parent segments of a count-model link's rows, given the parents' count law.

    Rows draw their parent segment from phi, so the total of segment t is a
    multinomial count whose variance is about its mean, while under the count law
    the total of M_t parents is a sum of M_t draws from F_t, with variance M_t
    var(F_t).  Counts drawn given a total far from M_t E(F_t) are tilted (more
    ones and more large counts for an under-dispersed F), and the tilt adds up
    over segments: AdventureWorks customers spread over 627 small segments got
    24.9% instead of 29.5% with two orders.  This Metropolis-Hastings kernel has
    target prod_i phi[z_i, t_i] * prod_t N(R_t; M_t mu_t, M_t s_t^2), with mu_t
    and s_t^2 the mean and variance of segment t's DP predictive (the observed
    counts; means rescaled so that they add up to the rows), using independence
    proposals from each row's phi (which cancels in the ratio); moves that leave
    a segment under its mandatory total are rejected (Prop. 1783).  One proposal
    per row and sweep; rows are visited in random order."""
    Kp = len(M)
    M = np.asarray(M, float)
    rows = np.flatnonzero(seg_of >= 0)
    if Kp < 2 or len(rows) < 2:
        return seg_of
    seen = [np.asarray(c, float) for c in dp["counts"] if len(c)]
    if not seen:
        return seg_of
    pooled = np.concatenate(seen)
    # a segment without observed counts (new members only) takes the pooled law of
    # all observed parents, as the DP predictive's base measure would, instead of
    # a target total of 0 that would empty it
    mu = np.full(Kp, float(np.mean(pooled)))
    var = np.full(Kp, max(float(np.var(pooled)), 1e-3) if len(pooled) > 1 else 1.0)
    for t in range(Kp):
        obs = dp["counts"][t] if t < len(dp["counts"]) else np.zeros(0)
        if len(obs) > 1:
            mu[t], var[t] = float(np.mean(obs)), max(float(np.var(obs)), 1e-3)
        elif len(obs):
            mu[t], var[t] = float(obs[0]), 1.0
    tot = float((M * mu).sum())
    if tot <= 0:
        return seg_of
    mu = mu * len(rows) / tot
    m_t, v_t = M * mu, np.maximum(M * var, 0.25)
    R = np.bincount(seg_of[rows], minlength=Kp).astype(float)
    need = np.asarray(need, float) if need is not None else np.zeros(Kp)
    # independence proposals from each row's phi, drawn in one batch per sweep
    seg_of = seg_of.copy()
    for _ in range(int(sweeps)):
        order = rng.permutation(rows)
        prop = np.empty(len(order), np.int64)
        zo = zc[order]
        for k in np.unique(zo):
            ii = np.flatnonzero(zo == k)
            prop[ii] = rng.choice(Kp, size=len(ii), p=seg_p[k])
        u = np.log(rng.random(len(order)))
        cur = seg_of[order]
        for j in range(len(order)):
            s_, t_ = cur[j], prop[j]
            if s_ == t_ or R[s_] - 1 < need[s_] or M[t_] == 0:
                continue
            # log N(R_t + 1) - log N(R_t) + log N(R_s - 1) - log N(R_s)
            d = (-(R[t_] + 1 - m_t[t_]) ** 2 + (R[t_] - m_t[t_]) ** 2) / (2 * v_t[t_]) \
                + (-(R[s_] - 1 - m_t[s_]) ** 2 + (R[s_] - m_t[s_]) ** 2) / (2 * v_t[s_])
            if u[j] < d:
                R[s_] -= 1
                R[t_] += 1
                seg_of[order[j]] = t_
    return seg_of


def _cover_segments(seg_of, zc, need, phi, rng):
    """Moves rows between parent segments until segment t holds at least need[t]
    rows (seg_of = -1: a null link, never moved).  Each deficit is filled from the
    segments with a surplus, a row moving from s to t with probability
    proportional to phi[z, t] / phi[z, s] (the rows most likely under t), so the
    number of moved rows is the total deficit and nothing changes when every
    segment is covered."""
    Kp = len(need)
    cnt = np.bincount(seg_of[seg_of >= 0], minlength=Kp)
    for t in np.flatnonzero(cnt < need):
        while cnt[t] < need[t]:
            src = np.flatnonzero((seg_of >= 0) & (seg_of != t) & (cnt[np.maximum(seg_of, 0)] > need[np.maximum(seg_of, 0)]))
            if not len(src):
                return seg_of
            k = int(min(need[t] - cnt[t], len(src)))
            s_ = seg_of[src]
            lw = np.log(np.maximum(phi[zc[src], t], 1e-300)) - np.log(np.maximum(phi[zc[src], s_], 1e-300))
            pick = src[np.argsort(-(lw + rng.gumbel(size=len(src))), kind="stable")]
            moved = 0
            for i in pick:              # a source segment never drops below its own need
                if moved == k:
                    break
                s0 = seg_of[i]
                if cnt[s0] > need[s0]:
                    seg_of[i] = t
                    cnt[s0] -= 1
                    cnt[t] += 1
                    moved += 1
            if not moved:
                return seg_of
    return seg_of


def _pooled_beta(Z, N, cmax=1e4):
    """Common Beta(c m, c (1 - m)) prior of K exchangeable shares with Z_k events
    in N_k trials: m = (sum Z + 1/2) / (sum N + 1) (Jeffreys on the pooled share)
    and c = m (1 - m) / tau^2 - 1, tau^2 the between-share variance beyond the
    binomial noise (Kleinman 1973), in [1, cmax]; tau^2 <= 0 gives cmax."""
    Z, N = np.asarray(Z, float), np.asarray(N, float)
    m = (Z.sum() + 0.5) / (N.sum() + 1.0)
    ok = N > 0
    if ok.sum() >= 2:
        r = Z[ok] / N[ok]
        w = N[ok] / N[ok].sum()
        tau2 = float((w * (r - m) ** 2).sum() - (w * m * (1 - m) / N[ok]).sum())
    else:
        tau2 = 0.0
    c = cmax if tau2 <= 0 else float(np.clip(m * (1 - m) / tau2 - 1, 1.0, cmax))
    return c * m, c * (1 - m)


def _mandatory(counts, z, K, min_expected=3.0):
    """Every parent row has at least one child (every album has a track) although
    the fitted Poisson rates would leave about sum_i exp(-mean of i's segment)
    parents empty: when that expectation is >= min_expected (observing no empty
    parent then has probability <= e^-3, about 5%), participation is mandatory."""
    counts = np.asarray(counts, float)
    if not len(counts) or counts.min() < 1:
        return False
    mean = np.bincount(z, weights=counts, minlength=K) / np.maximum(np.bincount(z, minlength=K), 1)
    return bool(np.exp(-mean[z]).sum() >= min_expected)


def _pg_logbf(y, codes):
    """log Bayes factor of a Poisson-gamma count model with one rate per level of
    `codes` against one pooled rate; Gamma(1/2, (1/2)/mean) prior on each rate."""
    y = np.asarray(y, float)
    m = max(y.mean(), 1e-9)
    a, b = 0.5, 0.5 / m

    def lm(yy):
        return a * np.log(b) - gammaln(a) + gammaln(a + yy.sum()) - (a + yy.sum()) * np.log(b + len(yy))
    return float(sum(lm(y[codes == k]) for k in np.unique(codes)) - lm(y))


def _cumulative_parts(df, rule, resolve=None):
    from .profiling import canon
    by = rule["by"] if isinstance(rule["by"], list) else [rule["by"]]
    step = pd.to_numeric(pd.Series(derive_values(df, f"_s_ = {rule['step']}", resolve)[1]),
                         errors="coerce").fillna(0.0).to_numpy(dtype=float)
    key = pd.MultiIndex.from_frame(df[by].astype(object).where(df[by].notna(), None).astype(str)).codes \
        if len(by) > 1 else [pd.factorize(df[by[0]].astype(str))[0]]
    key = np.ravel_multi_index(key, [max(int(k.max()) + 1, 1) for k in key]) if len(key) > 1 else np.asarray(key[0])
    o = pd.to_numeric(pd.Series(canon(df[rule["order"]])), errors="coerce").fillna(np.inf).to_numpy(dtype=float)
    ordr = np.lexsort((o, key))
    k = key[ordr]
    first = np.r_[True, k[1:] != k[:-1]]
    return step, ordr, k, first


def _set_rows(df, c, idx, values, dt) -> bool:
    """df[c] with the rows at positions idx replaced by values, as the whole column read as objects, the
    values written in and the column cast back to dt would be (the cast works value by value, so only the
    new values are cast).  False, leaving df as it was, when the cast or the write fails: the caller then
    takes the object path."""
    try:
        part = pd.Series(values.to_numpy(dtype=object)).astype(dt)
        arr = df[c].array.copy()
        arr[idx] = part.array
    except (TypeError, ValueError):
        return False
    df[c] = pd.Series(arr, index=df.index)
    return True


def cumulative_openings(df, rule, resolve=None):
    """Opening balance of every group: y on its first row minus that row's step."""
    if not len(df):
        return np.array([])
    step, ordr, k, first = _cumulative_parts(df, rule, resolve)
    y = pd.to_numeric(df[rule["column"]], errors="coerce").to_numpy(dtype=float)
    return (y[ordr] - step[ordr])[first]


def cumulative_values(df, rule, resolve=None):
    """y_t = y_{t-1} + step_t within each group (ordered by rule['order']): a running
    balance.  The first row starts from the rule's opening balance when it has one
    (fitted when every group of the source opens at the same value, e.g. 0), else
    from y as generated on that row."""
    if rule.get("opening") is not None:
        step, ordr, k, first = _cumulative_parts(df, rule, resolve)
        c = np.where(first, float(rule["opening"]) + step[ordr], step[ordr])
        run = pd.Series(c).groupby(k).cumsum().to_numpy()
        res = np.empty(len(df))
        res[ordr] = run
        return res
    from .profiling import canon
    by = rule["by"] if isinstance(rule["by"], list) else [rule["by"]]
    step = pd.to_numeric(pd.Series(derive_values(df, f"_s_ = {rule['step']}", resolve)[1]),
                         errors="coerce").fillna(0.0).to_numpy(dtype=float)
    key = pd.MultiIndex.from_frame(df[by].astype(object).where(df[by].notna(), None).astype(str)).codes \
        if len(by) > 1 else [pd.factorize(df[by[0]].astype(str))[0]]
    key = np.ravel_multi_index(key, [max(int(k.max()) + 1, 1) for k in key]) if len(key) > 1 else np.asarray(key[0])
    o = pd.to_numeric(pd.Series(canon(df[rule["order"]])), errors="coerce").fillna(np.inf).to_numpy(dtype=float)
    ordr = np.lexsort((o, key))
    y = pd.to_numeric(df[rule["column"]], errors="coerce").to_numpy(dtype=float)
    k = key[ordr]
    first = np.r_[True, k[1:] != k[:-1]]
    c = np.where(first, np.nan_to_num(y[ordr]), step[ordr])
    run = pd.Series(c).groupby(k).cumsum().to_numpy()
    res = np.empty(len(df))
    res[ordr] = run
    return res


def _subtracted_column(step, df):
    """The column a step takes away (b in 'a - b', a in '0 - a'), when it is a plain column."""
    import re as _re
    m = _re.search(r"-\s*([A-Za-z_]\w*)\s*$", str(step))
    return m.group(1) if m and m.group(1) in df.columns else None


def cumulative_apply(df, rule, resolve=None):
    """Running balance of a cumulative rule written into df.  With a floor (a stock
    that never goes below 0 in the source), a row whose step would take the balance
    under the floor has its outflow (the subtracted column) reduced to what is
    available: withdrawals are capped by the balance, as the source's process does.
    Without a floor the balance is the plain running sum."""
    if not len(df):
        return df
    fl = rule.get("floor")
    out_c = _subtracted_column(rule["step"], df) if fl is not None else None
    if out_c is None:
        df[rule["column"]] = cumulative_values(df, rule, resolve)
        return df
    step, ordr, k, first = _cumulative_parts(df, rule, resolve)
    y0 = pd.to_numeric(df[rule["column"]], errors="coerce").to_numpy(dtype=float)
    outv = pd.to_numeric(df[out_c], errors="coerce").to_numpy(dtype=float).copy()
    st, fs = step[ordr], first
    opening = rule.get("opening")
    bal = np.empty(len(ordr))
    cut = np.zeros(len(ordr))
    b = 0.0
    for i in range(len(ordr)):
        if fs[i]:
            b = float(opening) if opening is not None else float(np.nan_to_num(y0[ordr[i]]) - st[i])
        nb = b + st[i]
        if nb < fl:
            cut[i] = min(fl - nb, np.nan_to_num(outv[ordr[i]]))
            nb += cut[i]
        bal[i] = nb
        b = nb
    res = np.empty(len(df))
    res[ordr] = bal
    outv[ordr] = outv[ordr] - cut
    df[rule["column"]] = res
    if cut.any():
        try:
            df[out_c] = pd.Series(outv, index=df.index).astype(df[out_c].dtype)
        except (TypeError, ValueError):
            df[out_c] = outv
    return df


def _lookup_order(lk):
    """Lookups ordered so that one whose path starts at another lookup column
    (a computed key) comes after it."""
    out, left = {}, dict(lk)
    while left:
        ready = [c for c, p in left.items() if not (lookup_deps(p) & set(left))]
        if not ready:
            ready = list(left)
        for c in ready:
            out[c] = left.pop(c)
    return out


_log = logging.getLogger("relsynth")


AFFINITY_PASSES = 8          # passes of link-affinity moves under a unique key (_apply_affinity)


def _ukey(values):
    """A unique key's value as a hashable tuple of spellings; None when a part is null (NULLs are
    distinct under a unique key)."""
    out = []
    for v in values:
        if v is None or (isinstance(v, (float, np.floating)) and math.isnan(v)) or v is pd.NA or v is pd.NaT \
                or (isinstance(v, (np.datetime64, np.timedelta64)) and np.isnat(v)):
            return None
        out.append(str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v))
    return tuple(out)


def _dm_split_gain(L, P, W=None) -> float:
    """log marginal likelihood of the partner rows P under one symmetric
    Dirichlet-multinomial per level L (concentration 1 / number of partners) minus
    that of one pooled Dirichlet-multinomial; W are row weights (counts).  Only
    the non-empty (level, partner) cells enter: an empty cell adds
    gammaln(alpha) - gammaln(alpha) = 0, so the sum over the cells that occur
    equals the sum over every level and partner, in O(rows) rather than
    O(levels x rows)."""
    nP = int(P.max()) + 1
    a = 1.0 / nP
    w = np.ones(len(P)) if W is None else np.asarray(W, dtype=float)

    def cells(key):
        u, inv = np.unique(key, return_inverse=True)
        return np.bincount(inv, weights=w, minlength=len(u))

    lev = np.unique(L, return_inverse=True)[1]
    c_kp = cells(lev.astype(np.int64) * nP + P)              # counts per occurring (level, partner)
    n_k = np.bincount(lev, weights=w)                        # rows per level
    c_p = np.bincount(P, weights=w, minlength=nP)            # pooled counts per partner
    g = gammaln(a)
    split = (len(n_k) * gammaln(nP * a) - gammaln(n_k + nP * a).sum()
             + (gammaln(c_kp + a) - g).sum())
    pooled = gammaln(nP * a) - gammaln(c_p.sum() + nP * a) + (gammaln(c_p + a) - g).sum()
    return float(split - pooled)


def say(msg):
    """Progress of long fits and samples, one INFO record per stage on the
    'relsynth' logger (the CLI shows them on stderr; RELSYNTH_QUIET=1 or
    --log-level warning hides them)."""
    _log.info(msg)



def _cind_name(c: str) -> str:
    """Readable name of an inclusion level column: a parent's parent column
    (``key\x1ftable\x1fcolumn``) reads key.column."""
    if "\x1f" in c:
        gk, _, gc = c.split("\x1f")
        return f"{gk}.{gc}"
    return c


def _log_dm(n, a):
    """log Dirichlet-multinomial marginal likelihood of counts n under Dirichlet(a)
    (the multinomial coefficient left out: it cancels in a Bayes factor)."""
    n, a = np.asarray(n, float), np.asarray(a, float)
    return float(gammaln(a.sum()) - gammaln(a.sum() + n.sum()) + (gammaln(a + n) - gammaln(a)).sum())


def _log_bf_joint(cnt, dims):
    """log Bayes factor of a saturated joint table against independent margins
    (Gunel and Dickey 1974): cell counts cnt (raveled over dims) under a symmetric
    Dirichlet joint with total concentration c = sum_j d_j, against the product of
    the margins under the joint prior's margins, Dirichlet(c / d_j) per level, so
    both models have the same prior mean.  With c = L (one per cell) the margin
    priors are concentrated near uniform when the table is sparse (L >> n), and
    skewed independent margins then read as dependence (three Zipf links of 13
    levels, 400 rows: log BF +91); with c = sum_j d_j such tables score below 0 at
    every size tried while strong dependence (half the rows copying one link) stays
    decisive."""
    dims = tuple(int(d) for d in dims)
    L = int(np.prod(dims))
    c = float(sum(dims))
    t = np.asarray(cnt, float).reshape(dims)
    lbf = _log_dm(t.ravel(), np.full(L, c / L))
    for j, d in enumerate(dims):
        m = t.sum(axis=tuple(i for i in range(len(dims)) if i != j))
        lbf -= _log_dm(m, np.full(d, c / d))
    return lbf


def _setting(obj, group, key, default):
    """A setting of the synthesis block (relsynth.settings), default when absent.
    A function, not a method: the science checks call engine methods on bare
    objects (Synthesizer.__new__, SimpleNamespace) that have no cfg."""
    return ((getattr(obj, "cfg", None) or {}).get(group) or {}).get(key, default)

class Synthesizer:
    def __init__(self, spec):
        from .spec import validate
        self.user_spec = spec
        from .timeseries.hooks import split_series
        spec, self.series_spec = split_series(spec)          # regular series: outside the relational model
        self.plan = Plan(spec)
        self.spec = self.plan.spec
        # scenarios were validated on the user's spec; they may name series tables and
        # tables the plan rewrites (order headers), which the internal model does not hold
        errs = [e for e in validate(self.spec, keys=False) if not e.startswith("synthesis.scenario")]
        if errs:
            raise SpecError("internal model (order headers / offset keys) is invalid:\n  - " + "\n  - ".join(errs))
        self.cfg = self.spec["synthesis"]
        self.rng = np.random.default_rng(self.cfg["seed"])          # fitting stream
        self._post_fns = []          # parameter blocks drawn again for every dataset
        self._runs = 0
        self._fit_state = None       # carried relation variables at the end of the fit (see redraw)
        self.log = {"warnings": [], "errors": [], "timings": {}, "source": {}, "decisions": {}}


    # ================================================================== fit
    def fit(self, tables: dict[str, pd.DataFrame], stats=None):
        """Fit the model.  `stats` (pushdown) maps fact tables given as uniform
        samples to their exact statistics (relsynth.pushdown.stats.TableStats):
        the relational model reads those facts only through the statistics.
        Independent jobs run on up to synthesis.workers processes (relsynth.parallel)."""
        from .parallel import using
        with using(self.workers() if self.keyed_streams() else 1):
            return self._fit(tables, stats)

    def _fit(self, tables: dict[str, pd.DataFrame], stats=None):
        t0 = time.time()
        self.__dict__.pop("_nc_guards", None)     # near-copy guards are built from this fit's rows
        self._fit_state = None                    # recorded again at the first draw after this fit
        spec, cfg, rng = self.spec, self.cfg, self.rng
        T = spec["tables"]
        self.fstats = {t: s for t, s in (stats or {}).items() if t in T and T[t]["role"] == "fact"}
        n_src = sum(self.fstats[t].n_rows if t in self.fstats else len(d) for t, d in tables.items())
        say(f"fit: preparing {len(tables)} tables ({n_src:,} rows"
            + (f"; {len(self.fstats)} fact table(s) from statistics and samples)" if self.fstats else ")"))
        series_src = {t: tables[t] for t in self.series_spec if t in tables}
        tables = {t: d for t, d in tables.items() if t not in self.series_spec}
        tables = self.plan.to_internal({t: df.copy() for t, df in tables.items()},
                                       headers=self._pushed_headers(tables), sampled=set(self.fstats))
        for f, hl in self.plan.log.items():
            h = self.plan.headers[f]
            viol = "an unknown number of" if hl["header_violations"] is None else hl["header_violations"]
            self.log["decisions"].setdefault(f, {})["header"] = (
                f"{hl['header_rows']} {h['key']} values generated as header rows ({h['table']}); "
                f"{viol} cells differ from their header in the source")
        for k, v in self.plan.notes.items():
            self.log["decisions"].setdefault(k.split(".")[0], {})[k.split(".", 1)[1]] = v
        tables, prep = prepare_source(spec, tables, partial=set(self.fstats))
        self.log["source_computed"] = prep
        self._warn_null_paths(spec, tables)
        self._tables_for_fit = tables
        self.src_rows = {t: (self.fstats[t].n_rows if t in self.fstats else len(df)) for t, df in tables.items()}
        if self.fstats:
            self.log["pushdown"] = {t: {"rows": st.n_rows, "sample_rows": len(tables[t])} for t, st in self.fstats.items()}
        rels = spec["relationships"]
        self.pi_s = cfg["structure"]["structural_prior"]
        self.entities = [t for t in T if T[t]["role"] == "entity"]
        self.facts = [t for t in T if T[t]["role"] == "fact"]
        self.fk = {t: simple_fks(spec, t) for t in T}
        self.nest = {t: next((r for r in rels if r["child"] == t and r.get("composite")), None) for t in T}
        self.lookups = {t: _lookup_order({c: cs["lookup"] for c, cs in T[t]["columns"].items()
                                          if cs["type"] == "lookup"}) for t in T}
        self.derived_keys = {t: [r for r in rels if r["child"] == t and r.get("kind") == "derived"] for t in T}
        self.derived = {t: [split_assignment(r["expr"])[0] for r in spec["rules"]
                            if r["table"] == t and r["type"] == "derive"] for t in T}
        self.aggregated = {t: [r["column"] for r in spec["rules"] if r["table"] == t and r["type"] == "aggregate"]
                           for t in T}
        self.order = topo_order(self.entities, [(r["child"], r["parent"]) for r in rels
                                                if r["kind"] == "many_to_one" and r["child"] in self.entities
                                                and not r.get("composite")])
        self.all_order = topo_order(list(T), table_edges(spec))
        self.fact_order = [t for t in self.all_order if t in self.facts]
        self.copied = {e for e in self.entities if T[e].get("mode") == "copy"}
        self.grain = self._grain_layout(tables)
        # ---- keys
        self.key_index = {}
        for e in self.entities:
            pk = T[e]["primary_key"]
            keys = tables[e][pk]
            dup = int(keys.duplicated().sum())
            if dup:
                self.log["warnings"].append(f"{e}: {dup} duplicate primary keys (later rows ignored as parents)")
            self.key_index[e] = pd.Index(keys.drop_duplicates())
            self.log["source"].setdefault(e, {})["rows"] = len(keys)
        # ---- fact layout (anchor, partner, virtual dimension, nesting)
        self.fact_info, self.fact_key_cols = {}, {}
        self.fact_key_index: dict = {}
        for f in self.fact_order:
            self.fact_info[f] = self._fact_layout(f, tables)
        for c in self.facts:
            nr = self.nest[c]
            if nr is not None and nr["parent"] not in self.fact_key_index:
                p = nr["parent"]
                keys = _tuple_frame(self._path_values(p, tables[p], nr["parent_key"], tables))
                ix = _index(keys)
                if ix.has_duplicates:
                    self.log["warnings"].append(f"{p}: key {nr['parent_key']} is not unique in the source")
                self.fact_key_index[p] = ix
                self.fact_key_cols[p] = nr["parent_key"]
        self.attr_strata = self._attribute_strata(tables)
        # after the attribute strata: a code list that stratifies the entity keeps the link model
        self.code_links = self._code_link_layout(tables)
        self.copied_per_row = self._copied_layout(tables)
        # stored precision of aggregate columns (a sum of prices is stored to the cent)
        self.agg_decimals = {}
        for r in spec["rules"]:
            if r["type"] == "aggregate" and r["column"] in tables[r["table"]]:
                v = pd.to_numeric(tables[r["table"]][r["column"]], errors="coerce").dropna().to_numpy()[:5000]
                if len(v):
                    self.agg_decimals[(r["table"], r["column"])] = next(
                        (d for d in range(7) if np.allclose(v, np.round(v, d), atol=1e-9, rtol=0)), None)
        self.derive_decimals = {}
        for r in spec["rules"]:
            if r["type"] == "derive":
                lhs = split_assignment(r["expr"])[0]
                if lhs in tables[r["table"]] and T[r["table"]]["columns"].get(lhs, {}).get("type") == "float":
                    v = pd.to_numeric(tables[r["table"]][lhs], errors="coerce").dropna().to_numpy()[:20000]
                    if len(v):
                        self.derive_decimals[(r["table"], lhs)] = next(
                            (d for d in range(7) if np.allclose(v, np.round(v, d), atol=1e-9, rtol=0)), None)
        self.balance_auto = {}     # (table, column) -> source share of negative rows (rules.balance_floor: auto)
        # opening balance of running balances: when every group of the source opens
        # at one value (stock starts at 0), the synthetic groups open there too
        for r in spec["rules"]:
            if r["type"] == "cumulative" and r.get("opening") is None and r["column"] in tables[r["table"]]:
                try:
                    op = cumulative_openings(self._opening_rows(r, tables), r)
                except (SpecError, KeyError, ValueError, TypeError):
                    continue
                op = op[np.isfinite(op)]
                if len(op) >= 2:
                    vals, cnt = np.unique(np.round(op, 9), return_counts=True)
                    if cnt.max() >= 0.999 * len(op):
                        r["opening"] = float(vals[cnt.argmax()])
                # a balance that is never negative in the source (a stock) keeps a floor of 0
                ny, ymin = self._balance_range(r, tables)
                if r.get("floor") is None and ny >= 30 and ymin is not None and \
                        _subtracted_column(r["step"], tables[r["table"]]) is not None:
                    if ymin >= 0:
                        r["floor"] = 0.0
                    elif _setting(self, "rules", "balance_floor", "auto") == "auto":
                        # a balance with an outflow that is negative on some source rows:
                        # whether it is a stock (floor 0) is decided when sampling, by which
                        # choice reproduces the source's share of negative rows better
                        # (Prop. 1787); the share is from the rows read (the sample under
                        # pushdown)
                        yv = pd.to_numeric(tables[r["table"]][r["column"]], errors="coerce").dropna()
                        if len(yv):
                            self.balance_auto[(r["table"], r["column"])] = float((yv < 0).mean())
        # ---- attribute models (unfitted; give features for segmentation)
        say("fit: encoding columns")
        self.match_flags = self._match_flag_layout(tables)
        self.tm = {}
        for t in T:
            excl = self._excluded(t)
            aux = self._aux_columns(t, tables) if T[t]["role"] == "fact" else None
            # own columns a check rule constrains together (paths through keys excluded)
            rules_t = [r for r in self.spec.get("rules", []) if r.get("table") == t and r.get("type") == "check"]
            groups = [{c for c in names_in(r["expr"]) if "." not in c} for r in rules_t]
            src, tspec = tables[t], T[t]
            if self.code_links.get(t):
                # a link to a code list is a categorical attribute of the row (_code_link_layout); its
                # values are the code rows' keys, as text so that 1 and 1.0 are one level
                tspec = {**tspec, "columns": {**tspec["columns"],
                                              **{c: {**tspec["columns"][c], "type": "categorical"}
                                                 for c in self.code_links[t]}}}
                src = src.assign(**{c: _keystr(src[c]) for c in self.code_links[t]})
            if self.match_flags.get(t):
                src, tspec, groups = self._with_match_flags(t, tables, rules_t, groups)
            self.tm[t] = TableModel(t, tspec, src, table_config(cfg, t), exclude=excl, aux=aux,
                                    rule_groups=groups)
            if self.tm[t].rule_groups:
                self.log["decisions"].setdefault(t, {})["rule-linked joints"] = self.tm[t].rule_groups
            self._attach_generator(t)
        # ---- latent entity objects (strata = rows of small copied parents)
        E = {}
        sc = cfg["segments"]
        self.strata_info = {}
        for e in self.entities:
            n = len(tables[e])
            cap = sc["tables"].get(e, sc["default_cap"])
            Xn, Xc, ncat = self.tm[e].features()
            if e in self.copied and e in self.copied_per_row:
                # small reference table copied as-is: every row is its own fixed
                # segment, so links to it are modelled per row (exact structure)
                E[e] = Entity(e, n, n, Xn, Xc, ncat)
                E[e].fixed = True
                E[e].z = np.arange(n)
                E[e].copied = True
                continue
            if e in self.copied:
                # larger copied table (calendar, product list, geography): its rows keep
                # their identity but are clustered into latent segments like any entity,
                # and each row's share of its segment's links is its own observed degree
                # (degree-corrected block model, Karrer & Newman 2011).  One segment per
                # row would make every block array dense in the table's size.
                cap = max(1, min(cap, n // max(sc["min_rows_per_segment"], 1)))
                E[e] = Entity(e, n, cap, Xn, Xc, ncat)
                E[e].copied = True
                continue
            st = self._strata(e, tables)
            if st is not None:
                codes, labels, by, attr = st
                ns = np.bincount(codes, minlength=len(labels))
                caps = np.maximum(1, np.minimum(cap, ns // max(sc["min_rows_per_segment"], 1)))
                E[e] = Entity(e, n, None, Xn, Xc, ncat, strata=codes, caps=caps)
                self.strata_info[e] = {"by": by, "labels": labels, "caps": caps.tolist()}
                if attr is not None:
                    self.strata_info[e]["attr"] = attr
            else:
                cap = max(1, min(cap, n // max(sc["min_rows_per_segment"], 1)))
                E[e] = Entity(e, n, cap, Xn, Xc, ncat)
        self._copy_rows = {e: tables[e].copy() for e in self.copied}
        self.E = E
        # virtual dimensions are fixed entities whose rows are the levels
        for f, info in self.fact_info.items():
            if info.get("vdim"):
                lv = info["vdim_levels"]
                ve = Entity(f"{VDIM}{f}", len(lv), len(lv), np.zeros((len(lv), 0)),
                            np.zeros((len(lv), 0), np.int64), [])
                ve.fixed = True
                ve.z = np.arange(len(lv))
                E[ve.name] = ve
        R = []
        self.edge_info = {}
        for r in rels:
            c, p = r["child"], r["parent"]
            if r.get("composite"):
                continue
            if c in self.entities and r["kind"] == "many_to_one":
                pidx = self._lookup(p, tables[c][r["child_key"]])
                ok = pidx >= 0
                nulls = int(tables[c][r["child_key"]].isna().sum())
                own = self._null_path_rows(c, r["child_key"], tables[c])
                if own is not None:
                    # a lookup key drawn on the rows whose path key is null (on_null_path: link,
                    # Prop. 1900): its link law is learned from those rows only
                    nulls = int((own & tables[c][r["child_key"]].isna().to_numpy()).sum())
                    ok = ok & own
                orphans = int((~ok).sum()) - nulls if own is None else int((own & ~ok).sum()) - nulls
                if orphans:
                    self.log["warnings"].append(f"{r['name']}: {orphans} orphan foreign keys treated as null")
                rel = PairRel(r["name"], "edge", E[c], E[p], np.flatnonzero(ok), pidx[ok], np.ones(ok.sum()))
                rel.null_mask = ~ok if own is None else own & ~ok
                rel.set_scope(own)
                rel.child_only = c in self.grain and r["child_key"] in self.grain[c]["cols"]
                R.append(rel)
                self.edge_info[r["name"]] = {"rel": rel, "spec": r, "orphans": orphans, "nulls": nulls}
            elif r["kind"] == "self_reference":
                pidx = self._lookup(p, tables[c][r["child_key"]])
                rel = TreeRel(r["name"], E[c], pidx.copy())
                R.append(rel)
                self.edge_info[r["name"]] = {"rel": rel, "spec": r}
        for e, g in self.grain.items():
            ia = self._lookup(g["anchor"]["parent"], tables[e][g["anchor"]["child_key"]])
            ib = self._lookup(g["partner"]["parent"], tables[e][g["partner"]["child_key"]])
            ok = (ia >= 0) & (ib >= 0)
            pairs = pd.Series(1, index=pd.MultiIndex.from_arrays([ia[ok], ib[ok]])).groupby(level=[0, 1]).size()
            rel = OccRel(f"{e}.grain", E[g["anchor"]["parent"]], E[g["partner"]["parent"]],
                         pairs.index.get_level_values(0).to_numpy(), pairs.index.get_level_values(1).to_numpy(),
                         pairs.to_numpy(), table=e, mult_by="none")
            g["rel"] = rel
            R.append(rel)
            self.log["decisions"][e] = {"model": "grain (occupancy of its unique key)",
                                        "unique_key": g["cols"], "anchor": g["anchor"]["parent"],
                                        "partner": g["partner"]["parent"]}
        for f in self.fact_order:
            R += self._fact_relations(f, tables[f])
        t1 = time.time()
        say(f"fit: latent segments ({len(E)} entities, {len(R)} relations, "
            f"{cfg['gibbs']['iterations'] + cfg['gibbs']['final_iterations']} Gibbs sweeps)")
        rm = RelationalModel(E, R, cfg, rng)
        self._tie_headers(rm, tables)
        self.rm = rm.fit()
        self.log["timings"]["gibbs_s"] = round(time.time() - t1, 2)
        # ---- per-segment attribute models
        t2 = time.time()
        keyed = self.keyed_streams()
        for e in self.entities:
            if e not in self.copied:
                say(f"fit: attributes of {e} ({len(tables[e]):,} rows, {len(self.tm[e].cols)} modelled columns)")
                # keyed streams: each table's attribute fit draws from its own stream (its segments' copulas
                # run in parallel inside it); sequential: the fitting stream, as 2.3
                self.tm[e].fit(groups=E[e].z, rng=self.job_stream("attributes", e) if keyed else rng,
                               per_group_copula=True)
        self._post_edges()
        self.fact_entity: dict = {}
        for f in self.fact_order:
            say(f"fit: fact {f} ({len(tables[f]):,} rows)")
            self._post_fact(f, tables[f])
        say("fit: text and identifiers")
        self._fit_text_pii(tables)
        self._fit_constraints(tables)
        self._fit_inclusion(tables)
        self._fit_soft(tables)
        self._fit_group_effects(tables)
        self._fit_affinity(tables)
        self._fit_participation(tables)
        self._fit_scd(tables)
        if any(T_.get("sequence") for T_ in self.spec["tables"].values()):
            from .timeseries.hooks import fit_sequences
            fit_sequences(self, tables)
        if self.series_spec:
            from .timeseries.hooks import fit_series
            fit_series(self, series_src)
        self.dist_src = {(t, c): tables[t][c].dropna().to_numpy(dtype=object)
                         for t, T_ in self.spec["tables"].items() for c, cs in T_["columns"].items()
                         if (cs.get("distribution") or {}).get("kind") == "empirical" and t in tables
                         and c in tables[t].columns}
        if cfg.get("scenarios"):
            # the model log lists every scenario and intervention; their effects go to each sample log
            self.log["scenarios"] = {n: {"description": b.get("description"),
                                         "interventions": [dict(iv) for iv in b.get("interventions", [])]}
                                     for n, b in cfg["scenarios"].items()}
        self.log["timings"]["attributes_s"] = round(time.time() - t2, 2)
        self.log["timings"]["fit_total_s"] = round(time.time() - t0, 2)
        say(f"fit: done in {time.time() - t0:.0f} s")
        return self

    def _attach_generator(self, t):
        """The generator plug-in of table t's attribute columns (relsynth.generators):
        the spec's choice, checked against the table, with its compute plan."""
        from .compute import resolve
        from .generators.registry import check, default_registry, table_choice
        ch = table_choice(self.spec, t)
        entry = default_registry().entry(ch["name"], ch["version"])
        tm = self.tm[t]
        errs, warns = check(entry.cls, self.spec, t, aux=bool(tm.aux), pushed=t in self.fstats,
                            ir_version=str(self.spec.get("_ir_version", "1.0")))
        if errs:
            raise GeneratorError("; ".join(errs))
        self.log["warnings"] += warns
        tm.compute = resolve(self.cfg.get("compute"), entry.cls.capabilities.gpu, who=f"{t}: generator {ch['name']}",
                             base_dir=self.spec.get("_base_dir"))
        self.log["warnings"] += tm.compute.notes
        tm.generator = entry.cls(ch["options"])
        if ch["name"] != "copula" or ch["version"] or ch["options"]:
            self.log["decisions"].setdefault("generators", {})[t] = {
                "generator": ch["name"], "version": entry.cls.version, "options": ch["options"],
                "package": entry.dist, "package_version": entry.dist_version, "device": tm.compute.device}

    def _opening_rows(self, r, tables):
        """The rows a running balance's openings are read from: every row, or for a
        pushed-down fact the first row of each group (in the rule's order) computed
        in the database."""
        t = r["table"]
        if t not in self.fstats:
            return tables[t]
        by = r["by"] if isinstance(r["by"], list) else [r["by"]]
        U = self.user_spec["tables"][t]["columns"]
        used = {r["column"], r["order"], *by} | {n.split(".")[0] for n in names_in(r["step"])}
        cols = [c for c in tables[t].columns if c in used and c in U and U[c]["type"] != "lookup"]
        H, _ = self.fstats[t].first_rows(by, cols, order=[r["order"]], differences=False)
        return coerce(H, {"columns": {c: U[c] for c in H.columns}}, table=t)

    def _cumulative(self, t, df, r, out):
        """A cumulative rule written into df.  With rules.balance_floor auto and a
        source balance that is negative on a share p of its rows, the floor 0 is
        applied when the plain running sum of the synthetic steps is negative on a
        share q > 2 p, i.e. exactly when the floor (share 0) is closer to p than the
        plain sum is: the choice that matches the source's share of negative rows
        best (Prop. 1787).  Deterministic given the drawn steps: no random number.
        The choice is made on the first frame of the table (the first partition) and
        reused for the rest of the run."""
        p = getattr(self, "balance_auto", {}).get((t, r["column"]))
        res = self._resolver(t, df, out)
        if p is None or r.get("floor") is not None:
            return cumulative_apply(df, r, res)
        log = getattr(self, "sample_log", None)
        made = (log or {}).get("balance_floor", {}).get(f"{t}.{r['column']}") if isinstance(log, dict) else None
        if made is not None:
            # decided once per table and run: later partitions and the re-application
            # after aggregates use the same choice, so a balance is never part floored
            use = bool(made["floor"])
        else:
            q = float((cumulative_values(df, r, res) < 0).mean())
            use = q > 2.0 * p
            if isinstance(log, dict):
                log.setdefault("balance_floor", {})[f"{t}.{r['column']}"] = {
                    "source_negative_share": round(p, 6), "plain_negative_share": round(q, 6), "floor": bool(use)}
        return cumulative_apply(df, {**r, "floor": 0.0} if use else r, res)

    def _balance_range(self, r, tables):
        """(non-null rows, smallest value) of a running balance column over every row."""
        t, c = r["table"], r["column"]
        if t in self.fstats:
            st = self.fstats[t]
            lo, _ = st.minmax(c)
            return st.notnull(c), (float(lo) if lo is not None else None)
        yv = pd.to_numeric(tables[t][c], errors="coerce").dropna()
        return len(yv), (float(yv.min()) if len(yv) else None)

    def _pushed_headers(self, tables):
        """Header rows of pushed-down facts with an order header, from all rows
        (the sample would miss whole orders): {fact: (header frame, violations)}."""
        out = {}
        U = self.user_spec["tables"]
        for f, h in self.plan.headers.items():
            if f not in self.fstats:
                continue
            st = self.fstats[f]
            have = set(tables[f].columns)
            cols = [c for c in h["columns"] if c in have and U[f]["columns"][c]["type"] != "lookup"]
            H, diff = st.first_rows(h["key"], cols)
            tsp = {"columns": {c: U[f]["columns"][c] for c in [h["key"]] + cols}}
            out[f] = (coerce(H, tsp, table=f), diff)
        return out

    def _tie_headers(self, rm, tables):
        """Order headers split off a fact (transform.Plan) take the segment of the
        parent the fact was anchored on (its customer): the header carries no
        information of its own about who buys what, and with ~2 lines per order the
        sampler cannot learn the customer -> order -> product path back on its own
        (the header segments collapse and product choice stops depending on the
        customer).  Tying restores the dependence the unsplit fact had."""
        if self.cfg["segments"].get("tie_headers", True) is False:
            return
        for _f, h in self.plan.headers.items():
            H, p = h["table"], h["scale_from"]
            if p is None or H not in rm.E or p not in rm.E:
                continue
            c, par = rm.E[H], rm.E[p]
            if par.fixed or getattr(par, "copied", False) or par.strata is not None or par.tree is not None \
                    or c.strata is not None or H in self.grain:
                continue
            r = next((x for x in self.fk[H] if x["parent"] == p), None)
            info = self.edge_info.get(r["name"]) if r else None
            if info is None or info["orphans"] or info["nulls"]:
                continue
            idx = self._lookup(p, tables[H][r["child_key"]])
            rm.tie(c, par, idx, info["rel"])
            info["tied"] = True
            self.log["decisions"].setdefault(H, {})["segments"] = f"tied to {p} (each order takes its {p} row's segment)"

    def _bb(self, key, n, rng):
        """Bayesian-bootstrap weights over n observed counts, fixed for the dataset."""
        rc = getattr(self, "run_cache", None)
        return rc.bb(key, n, rng) if rc is not None else rng.dirichlet(np.ones(n))

    def _register(self, fn, now=True):
        """A parameter block drawn at fit (now) and again for every dataset."""
        if now:
            fn(self.rng)
        self._post_fns.append(fn)

    def redraw(self, mode="draw", rng=None, index=None):
        """One posterior draw (posterior means in mean mode) of every parameter
        given the fitted partitions: segment weights, link and block rates,
        occupancy and activity probabilities, marginals, copula matrices, time
        profiles, extra-dimension laws, refined segment weights and rake targets.
        A dataset sampled after it is a draw from the posterior predictive
        distribution (Rubin 1993); the per-call draws of the samplers (count-law
        and tail weights) are fixed for the run as well (see posterior.py).
        index numbers the dataset (see _restore_fit_state); None is dataset 0."""
        from .posterior import param_rng
        base = self.rng if rng is None else rng
        prng = param_rng(base, mode)
        keep, keep_rm = self.rng, self.rm.rng
        self.rng = self.rm.rng = prng
        try:
            self._restore_fit_state(0 if mode == "mean" or index is None else int(index))
            self.rm.draw_params(pi_s=self.pi_s)
            self._post_edges()
            for f in self.fact_order:
                rel = self.fact_info[f].get("rel")
                if rel is not None and rel not in self.rm.R:
                    rel.struct_kappa = self.cfg["structure"].get("structural_pooling", 3.0)
                    rel.draw_params(prng, self.pi_s)
                if rel is not None and self.fact_info[f].get("occ_min_one"):
                    self._truncate_occ(rel)
            for fn in self._post_fns:
                fn(prng)
            for _t, tm in self.tm.items():
                if tm.fitted:
                    tm.redraw(base, mode)
            for _t, rk in getattr(self, "rake", {}).items():
                cnt = rk["counts"]
                w = (cnt + 0.5) / (cnt + 0.5).sum() if mode == "mean" else base.dirichlet(cnt.to_numpy() + 0.5)
                rk["dist"] = pd.Series(w, index=cnt.index)
        finally:
            self.rng, self.rm.rng = keep, keep_rm
        return self

    STATE_CHECKPOINT = 32        # carried-chain states kept every this many datasets (_restore_fit_state)

    def _carrying_relations(self):
        """The relations redraw draws (those of the relational model, then each
        fact's own relation) whose draw_params reads variables left by its
        previous call (relational.PairRel.CARRIED), in redraw's order."""
        out = [r for r in self.rm.R if getattr(r, "CARRIED", ())]
        for f in self.fact_order:
            r = self.fact_info[f].get("rel")
            if r is not None and r not in self.rm.R and getattr(r, "CARRIED", ()) and r not in out:
                out.append(r)
        return out

    def _restore_fit_state(self, index=0):
        """Set the carried variables to their state for dataset `index`.

        Some draw_params are one Gibbs scan: block means given the measure
        variances s2, then s2 given the means; occupancy rates given the
        augmented activity of anchors without pairs, then the activity again.
        Left alone, each dataset's draw would start where the previous one
        stopped, so dataset i would depend on which datasets were drawn before
        it in the process.  Freezing the state at the end of the fit instead
        would leave out the posterior uncertainty of s2 and of the augmented
        activity: every dataset would condition on the same values.

        So the carried variables follow their own Markov chain, started at the
        end of the fit (state 0, recorded at the first call, before any dataset
        is drawn) and advanced one scan at a time with a stream of its own
        (posterior.state_stream), and dataset i starts from state i.  Dataset i
        is then a function of the fit and its index only (whatever was drawn
        before it in the process); dataset 0 is unchanged; and the states are
        draws from the same chain the datasets formed when drawn in order in a
        fresh process, so the spread between datasets keeps that uncertainty.
        Every STATE_CHECKPOINT-th state is kept with the stream's position, so
        state i costs at most STATE_CHECKPOINT scans once its checkpoint exists."""
        from .posterior import state_stream
        from .relational import carried_state, restore_carried_state
        fs = getattr(self, "_fit_state", None)        # None also for a model saved before this attribute
        if fs is None:
            rels = self._carrying_relations()
            pc = self.cfg.get("posterior", {})
            rng = state_stream(self.cfg["seed"], pc.get("sample_seed"))
            fs = self._fit_state = {"rels": rels, "states": {0: ([carried_state(r) for r in rels],
                                                                 rng.bit_generator.state)}}
        rels, states = fs["rels"], fs["states"]
        j = max(k for k in states if k <= index)      # nearest kept state at or before `index`
        cur, bg = states[j]
        if j < index:
            rng = state_stream(0, None)
            rng.bit_generator.state = bg              # the chain's stream where state j left it
            kappa = self.cfg.get("structure", {}).get("structural_pooling", STRUCT_KAPPA)
            for k in range(j + 1, index + 1):         # advance the chain one scan per state
                for r, st in zip(rels, cur):
                    restore_carried_state(r, st)
                    r.struct_kappa = kappa            # as redraw sets it
                    r.draw_params(rng, self.pi_s)
                cur = [carried_state(r) for r in rels]
                if k % self.STATE_CHECKPOINT == 0 or k == index:
                    states[k] = (cur, rng.bit_generator.state)
            # keep state 0, every STATE_CHECKPOINT-th state and the latest one: memory stays
            # bounded by the largest index drawn / STATE_CHECKPOINT, and a nearby index is cheap
            for k in [k for k in states if k and k % self.STATE_CHECKPOINT and k != index]:
                del states[k]
        for r, st in zip(rels, cur):
            restore_carried_state(r, st)

    # ------------------------------------------------------------------ layout
    def _code_link_keys(self, e, df, out, rels=None):
        """The code-link columns of entity e (_code_link_layout), modelled as text levels, as the keys of the
        code rows they name (the parent's own key values and type); a level with no code row is null. Keys
        already in the parent's type map to themselves, so the step can be repeated after redraws."""
        cl = self.code_links.get(e, ())
        for r in rels if rels is not None else [r for r in self.fk[e] if r["child_key"] in cl]:
            c = r["child_key"]
            if c not in df.columns:
                continue
            pk_ = out[r["parent"]][self.spec["tables"][r["parent"]]["primary_key"]]
            back = dict(zip(_keystr(pk_), pk_.to_numpy(dtype=object)))
            v = _keystr(df[c]).to_numpy(dtype=object)
            df[c] = pd.array([back.get(x) if x is not None else None for x in v], dtype=object)
        return df

    def _code_link_layout(self, tables):
        """Links of an entity to a small copied code list (a product's subcategory, a track's genre, an
        employee's department) drawn with the entity's own attributes (structure.code_links:
        attributes): the key is a categorical column of the entity's attribute model, so within a
        segment it keeps its dependence on the other columns (a tyre's subcategory and its cost).
        Drawn as a link (segments), the key is chosen from the segment's share of each code row,
        independently of the row's attributes: a segment that mixes codes mixes their attributes too
        (AdventureWorks bikes with the cost of gloves). The code rows are copied, so their keys are
        values every dataset holds; the segment's law of the key is the link's own (phi), now with the
        attributes' dependence. A link fixed by strata, anchored, part of a composite or self link, the
        entity's primary key, or to a parent with more than structure.code_links_max_levels rows keeps
        the link model."""
        out = {}
        if _setting(self, "structure", "code_links", "segments") != "attributes":
            return out
        maxlev = int(_setting(self, "structure", "code_links_max_levels", 64))
        T = self.spec["tables"]
        for e in self.entities:
            if e in self.copied or e in self.grain or T[e].get("virtual_dimension_of"):
                continue
            keys = set()
            for r in self.fk[e]:
                p, ck = r["parent"], r["child_key"]
                if p == e or p not in self.copied or r.get("composite") or r.get("anchor") or r.get("virtual") \
                        or ck == T[e].get("primary_key") \
                        or T[p].get("virtual_dimension_of") or ck not in tables[e].columns \
                        or not (2 < len(tables[p]) <= maxlev):
                    continue
                if pd.Series(tables[e][ck]).nunique(dropna=True) < 2:
                    continue
                if self._stratifies(e, ck, len(tables[p])):
                    continue        # its rows are the entity's strata (_strata): fixed by them
                keys.add(ck)
            if keys:
                out[e] = keys
                self.log["decisions"].setdefault(e, {})["code links as attributes"] = sorted(keys)
        return out

    def _stratifies(self, e, ck, levels):
        """Whether the link ck of entity e to a copied parent of `levels` rows is one of its strata
        (_strata): set by segments.stratify, or a small code list (stratify_max_levels) of an entity
        without attribute strata. A larger list that _strata keeps on evidence is decided later; it is
        then both a stratum and an attribute, and the stratum's key wins."""
        sc = self.cfg["segments"]
        mode = sc.get("stratify", "auto")
        if mode in ("none", False, None) or e in getattr(self, "attr_strata", {}):
            return False
        if isinstance(mode, dict):
            return ck in (mode.get(e) or ())
        return levels <= sc.get("stratify_max_levels", 20)

    def _fixed_links(self, t):
        """Links the link samplers do not move: those fixed by strata and links to code lists drawn
        with the row's attributes (_code_link_layout)."""
        return set(getattr(self, "strata_info", {}).get(t, {}).get("by", [])) \
            | set(getattr(self, "code_links", {}).get(t, set()))

    def _excluded(self, t):
        T = self.spec["tables"][t]
        ex = {T.get("primary_key")} | {r["child_key"] for r in self.fk[t]} | set(self.derived[t]) \
            | set(self.aggregated[t]) | set(self.lookups[t])
        nr = self.nest.get(t)
        if nr:
            ex |= {c for c in nr["child_key"] if "." not in c}
        ex |= {c for c, cs in T["columns"].items()
               if cs["type"] in ("id", "text", "pii", "constant", "lookup", "binary", "sequence")}
        if t in getattr(self, "attr_strata", {}):
            ex.add(self.attr_strata[t])
        ex -= getattr(self, "code_links", {}).get(t, set())     # links to code lists: modelled attributes
        if T["role"] == "fact":
            if T["fact"].get("time_column"):
                ex.add(T["fact"]["time_column"])
            info = getattr(self, "fact_info", {}).get(t, {})
            if info.get("vdim"):
                ex.add(info["vdim"])
        return ex

    def _grain_layout(self, tables):
        """Entities whose declared unique key is a pair of foreign keys (bridge,
        snapshot or report tables: one row per entity x period, customer x
        account, ...).  Their rows are a subset of the product of the two parents,
        so they are generated by an occupancy model of that product (each pair
        present at most once), not by choosing parents independently per row."""
        out = {}
        if self.cfg["uniqueness"].get("grain", "auto") in ("none", False, None):
            return out
        T = self.spec["tables"]
        for e in self.entities:
            if e in self.copied:
                continue
            fks = {r["child_key"]: r for r in self.fk[e]}
            for u in T[e].get("unique", []):
                if len(u) != 2 or not all(c in fks for c in u):
                    continue
                rs = [fks[c] for c in u]
                if any(T[r["parent"]]["role"] != "entity" or r["parent"] == e for r in rs):
                    continue
                if any(tables[e][r["child_key"]].isna().any() for r in rs):
                    continue                     # optional links: keep the per-row model
                # anchor: the parent that is synthesised (activity is modelled on it)
                rs.sort(key=lambda r: (r["parent"] in self.copied, u.index(r["child_key"])))
                out[e] = {"cols": list(u), "anchor": rs[0], "partner": rs[1]}
                break
        return out

    def _copied_layout(self, tables):
        """Copied tables whose rows are kept as one segment each (exact row-level
        structure: which partner rows each code meets).  The block arrays of the
        model are dense in the number of segments: a fact with anchor, partner and
        extra dimension costs K_a K_p (1 + sum K_x) cells, a link from an entity
        with n rows costs n K_parent per Gibbs sweep.  Starting from one segment
        per copied row, the copied table whose clustering saves most is clustered
        (rows keep their identity and their own share of links, see _weights)
        until the total is within synthesis.segments.copied_budget_cells."""
        sc = self.cfg["segments"]
        budget = float(sc.get("copied_budget_cells", 2e7))
        minr = max(sc["min_rows_per_segment"], 1)
        n = {e: len(tables[e]) for e in self.entities}
        cap = {e: max(1, min(sc["tables"].get(e, sc["default_cap"]), n[e] // minr)) for e in self.entities}
        per_row = {e for e in self.copied if not isinstance(sc.get("copied_rows"), dict)
                   or sc["copied_rows"].get(e, True)}
        forced = {e for e, v in (sc.get("copied_rows") or {}).items() if v is True} if isinstance(
            sc.get("copied_rows"), dict) else set()

        def k(e, pr):
            if e.startswith(VDIM):
                return len(self.fact_info[e[len(VDIM):]].get("vdim_levels", [1]))
            if e in self.fact_info:          # a parent fact (nested): about one segment per block
                fi = self.fact_info[e]
                ds = [r["parent"] for r in fi["fks"][:2] if not r.get("virtual")]
                return int(np.prod([k(d, pr) for d in ds])) if ds else 1
            return n[e] if e in pr else cap[e]

        def cost(pr):
            tot = 0.0
            for _f, fi in self.fact_info.items():
                dims = ([fi["anchor"]] if fi["nested"] else []) + \
                       [r["parent"] if not r.get("virtual") else r["parent"] for r in fi["fks"]]
                ks = [k(d, pr) for d in dims]
                if len(ks) >= 2:
                    tot += ks[0] * ks[1] * (1 + sum(ks[2:]))
                elif ks:
                    tot += ks[0]
            for r in self.spec["relationships"]:
                if r["kind"] == "many_to_one" and not r.get("composite") and r["child"] in n and r["parent"] in n:
                    tot += n[r["child"]] * k(r["parent"], pr)
            return tot
        # statistical side: one segment per copied row gives every row its own rate
        # against every segment of the other side (a saturated block model).  With a
        # few links per row those rates are not estimable, and each extra segment of
        # the other side then pays an Occam penalty over all copied rows (a calendar
        # of 730 days makes splitting products cost about 730 rates each), so the
        # other side collapses.  Rows are kept as segments only when every relation
        # carries at least min_rows_per_segment links per row; otherwise the table
        # is clustered and each row keeps its own share of links (degree correction).
        for e in sorted(per_row - forced):
            for r in self.spec["relationships"]:
                if r["parent"] != e or r.get("kind") != "many_to_one" or r.get("composite") \
                        or r["child"] not in tables or r["child"] == e:
                    continue
                links = self._notnull(r["child"], r["child_key"], tables)
                if links < minr * max(n[e], 1):
                    per_row.discard(e)
                    self.log["decisions"].setdefault(e, {})["copied rows"] = (
                        f"clustered into latent segments: {r['name']} has {links / max(n[e], 1):.1f} links per row "
                        f"(< {minr}), too few to give each row its own rates; each row keeps its own share of links")
                    break
        cur = cost(per_row)
        start = cur
        while cur > budget and per_row - forced:
            gains = {e: cur - cost(per_row - {e}) for e in per_row - forced}
            e = max(gains, key=gains.get)
            if gains[e] <= 0:
                break
            per_row.discard(e)
            cur -= gains[e]
            self.log["decisions"].setdefault(e, {})["copied rows"] = (
                f"clustered into latent segments (model size {start:.3g} cells with one segment per copied row, "
                f"budget {budget:.3g}); each row keeps its own share of links")
        return per_row

    def _attribute_strata(self, tables):
        """Entities too small for two latent segments (fewer than 2 x
        min_rows_per_segment rows) cannot learn which of their rows receive
        children (e.g. only sales agents have customers).  For such an entity, an
        own categorical column whose levels explain the children per row is used
        as observed strata: segments are its levels and the column is set from the
        segment.  The column is chosen by the Bayes factor of a Poisson-gamma count
        model per level against one pooled model, minus log(#candidates) for the
        choice, and must be decisive (> log 100)."""
        sc = self.cfg["segments"]
        mode = sc.get("attribute_strata", "auto")
        T = self.spec["tables"]
        out = {}
        if mode in ("none", False, None):
            return out
        minr = max(sc["min_rows_per_segment"], 1)
        for e in self.entities:
            df = tables[e]
            n = len(df)
            if e in self.copied or e in self.grain or n < 4:
                continue
            want = mode.get(e) if isinstance(mode, dict) else None
            if isinstance(mode, dict) and not want:
                continue
            fkc = {r["child_key"] for r in self.fk[e]}
            cand = [c for c, cs in T[e]["columns"].items()
                    if cs["type"] in ("categorical", "boolean") and c not in fkc and c != T[e].get("primary_key")
                    and 2 <= df[c].nunique(dropna=False) <= min(sc.get("stratify_max_levels", 20), n - 1)]
            if n // minr >= 2 and not want:
                # an entity large enough for latent segments is stratified only by a
                # column with a structural zero for its children (only sales staff have
                # quotas): segments mixing eligible and excluded rows would move the
                # child count between datasets; the strata keep them apart (a
                # cannot-link constrained mixture, Shental et al. 2003)
                cand = [c for c in cand if self._inclusion_level(e, c, tables)]
            if want:
                cand = [c for c in cand if c == want]
            Y = self._child_counts(e, tables)
            if not cand or not Y:
                continue
            best, bc = -np.inf, None
            for c in cand:
                codes = pd.factorize(df[c].astype(object), use_na_sentinel=False)[0]
                lbf = sum(max(0.0, _pg_logbf(y, codes)) for y in Y) - np.log(len(cand) * len(Y))
                if lbf > best:
                    best, bc = lbf, c
            if bc is not None and (want or best > np.log(100)):
                out[e] = bc
                self.log["decisions"].setdefault(e, {})["attribute_strata"] = {"column": bc, "log_bf": round(float(best), 2)}
        return out

    def _inclusion_level(self, e, c, tables, minexp=None):
        """A level of column c of entity e that a child relation never references
        although about D n_l / n references would be expected (at least
        structure.inclusion_min_expected), as in _fit_inclusion."""
        if minexp is None:
            minexp = float(self.cfg["structure"].get("inclusion_min_expected", 10.0))
        T = self.spec["tables"]
        df = tables[e]
        lev = _keystr(df[c]).fillna("\x00null").to_numpy(dtype=object)
        keys = _keystr(df[T[e]["primary_key"]])
        n = len(df)
        for r in self.spec["relationships"]:
            if r["parent"] != e or r["kind"] != "many_to_one" or r.get("composite") or r["child"] == e:
                continue
            ref = set(_keystr(self._ref_values(r["child"], r["child_key"], tables)).dropna())
            isref = keys.isin(ref).to_numpy()
            D = int(isref.sum())
            if D == 0 or D == n:
                continue
            for l_ in pd.unique(lev):
                at = lev == l_
                if at.sum() < n and not isref[at].any() and D * at.sum() / n >= minexp:
                    return True
        return False

    def _child_counts(self, e, tables):
        """Children per row of entity e, one array per relation that points to it."""
        T = self.spec["tables"]
        df = tables[e]
        rowpos = self.key_index[e].get_indexer(df[T[e]["primary_key"]])
        Y = []
        for r in self.spec["relationships"]:
            if r["parent"] != e or r["kind"] != "many_to_one" or r.get("composite"):
                continue
            y = self._key_counts(r["child"], r["child_key"], e, tables)
            Y.append(np.where(rowpos >= 0, y[np.maximum(rowpos, 0)], 0.0))
        return Y

    def _partner_evidence(self, e, tables, codes):
        """log Bayes factor that the levels `codes` of e's rows explain WHICH
        partners they meet in pair facts (tracks of a genre sit in that genre's
        playlists): a symmetric Dirichlet-multinomial over partner rows per level
        against one pooled Dirichlet-multinomial."""
        T = self.spec["tables"]
        rowpos = self.key_index[e].get_indexer(tables[e][T[e]["primary_key"]])
        lev = np.full(len(self.key_index[e]), -1)
        lev[rowpos[rowpos >= 0]] = codes[rowpos >= 0]
        tot = 0.0
        for f in self.facts:
            fks = self.fk[f]
            mine = [r for r in fks if r["parent"] == e]
            if not mine or len(fks) < 2:
                continue
            df = tables[f]
            pos = self.key_index[e].get_indexer(df[mine[0]["child_key"]]) if f not in self.fstats else None
            for r in fks:
                if r is mine[0] or r["parent"] == e:
                    continue
                if f in self.fstats:
                    # rows per (key into e, partner key): exact statistics
                    ca, cb = mine[0]["child_key"], r["child_key"]
                    gc = self.fstats[f].group_counts([ca, cb])
                    pos = self._stat_index(f, ca, e, gc[ca])
                    q = pd.factorize(_keystr(self._canon_vals(f, cb, gc[cb])), use_na_sentinel=True)[0]
                    wt = gc["n"].to_numpy(dtype=float)
                else:
                    q = pd.factorize(_keystr(df[r["child_key"]]), use_na_sentinel=True)[0]
                    wt = None
                ok = (pos >= 0) & (q >= 0)
                if not ok.any():
                    continue
                L, P = lev[pos[ok]], q[ok]
                W = None if wt is None else wt[ok]
                # a relation the levels do not explain contributes nothing (its rates
                # may be equal across strata), not negative evidence
                tot += max(0.0, _dm_split_gain(L, P, W))
        return tot

    def _strata(self, e, tables):
        """Observed strata of entity e: the rows of its small copied parents, or
        the levels of an own column for tiny entities (_attribute_strata)."""
        sc = self.cfg["segments"]
        if e in self.attr_strata:
            col = self.attr_strata[e]
            codes, labels = pd.factorize(tables[e][col].astype(object), use_na_sentinel=False)
            return codes.astype(np.int64), [(l,) for l in labels], [], col
        mode = sc.get("stratify", "auto")
        if mode in ("none", False, None):
            return None
        rels = [r for r in self.fk[e] if r["parent"] in self.copied]
        # implied dimensions (codes of the entity's own columns) are dropped before real
        # parents when the strata must shrink: their anchor keeps them modelled attributes,
        # while a real parent's link has no other carrier (AdventureWorks customers kept
        # education x occupation and lost their geography); alone (product subcategories)
        # they stratify like any small copied parent
        implied = {r["child_key"] for r in rels if self.spec["tables"][r["parent"]].get("virtual_dimension_of")}
        if isinstance(mode, dict):
            want = mode.get(e)
            if not want:
                return None
            rels = [r for r in rels if r["child_key"] in want]
        else:
            # small code lists always; larger ones when their levels explain how many
            # children the entity's rows have (decisive Bayes factor, as for
            # attribute strata), e.g. tracks of a genre appear in that genre's playlists
            Y = None
            keep = []
            for r in rels:
                if len(tables[r["parent"]]) <= sc.get("stratify_max_levels", 20):
                    keep.append(r)
                    continue
                if Y is None:
                    Y = self._child_counts(e, tables)
                codes = pd.factorize(_keystr(tables[e][r["child_key"]]), use_na_sentinel=False)[0]
                lbf = sum(max(0.0, _pg_logbf(y, codes)) for y in Y) + self._partner_evidence(e, tables, codes) \
                    - np.log(max(len(Y) + len(self.facts), 1))
                if lbf > np.log(100):
                    keep.append(r)
                    self.log["decisions"].setdefault(e, {})[f"stratify {r['child_key']}"] = {"log_bf": round(float(lbf), 1)}
            rels = keep
        if not rels:
            return None
        n = len(tables[e])
        minr = max(sc["min_rows_per_segment"], 1)
        # drop stratifiers (largest first) until every stratum can hold a segment and
        # a Gibbs sweep stays within budget: each row is scored against every segment,
        # so a sweep costs rows x segments (555 geography strata of 105,000 customers
        # would make 1,757 segments and 1.8e8 cells per sweep)
        cap = sc["tables"].get(e, sc["default_cap"])
        max_cells = float(sc.get("stratify_max_cells", 5e7))
        rels = sorted(rels, key=lambda r: (r["child_key"] in implied, len(tables[r["parent"]])))
        while rels:
            key = _tuple_frame([_keystr(tables[e][r["child_key"]]) for r in rels])
            codes, labels = pd.factorize(pd.Series(key), use_na_sentinel=False)
            K = int(np.maximum(1, np.minimum(cap, np.bincount(codes) // minr)).sum())
            if len(labels) <= max(1, n // minr) and n * K <= max_cells:
                return codes.astype(np.int64), list(labels), [r["child_key"] for r in rels], None
            if n * K > max_cells:
                self.log["decisions"].setdefault(e, {})[f"stratify {rels[-1]['child_key']}"] = (
                    f"not stratified: {len(labels)} strata would need {K} segments, {n * K:.2g} cells per sweep "
                    f"(budget segments.stratify_max_cells = {max_cells:.2g})")
            rels = rels[:-1]
        return None

    def _fact_layout(self, f, tables):
        T = self.spec["tables"][f]
        df = tables[f]
        fk = self.fk[f]
        nest = self.nest[f]
        info = {"nested": nest is not None, "nest": nest, "vdim": None}
        if nest is not None:
            parent = nest["parent"]
            others = list(fk)
            partner = T["fact"].get("partner")
            if partner:
                others.sort(key=lambda r: r["parent"] != partner)
            info.update({"anchor": parent, "fks": others})
            return info
        anchor = T["fact"].get("anchor") or fk[0]["parent"]
        ak, pk_ = T["fact"].get("anchor_key"), T["fact"].get("partner_key")
        # a role named by its key column (anchor: ShipDateKey) wins over the table name
        fk_sorted = sorted(fk, key=lambda r: (r["parent"] != anchor, ak is not None and r["child_key"] != ak,
                                              fk.index(r)))
        if T["fact"].get("partner"):
            fk_sorted = [fk_sorted[0]] + sorted(fk_sorted[1:], key=lambda r: (
                r["parent"] != T["fact"]["partner"], pk_ is not None and r["child_key"] != pk_))
        info.update({"anchor": fk_sorted[0]["parent"], "fks": fk_sorted})
        # virtual dimension: a categorical column that completes the anchor key to a unique key
        if len(fk_sorted) == 1 or not T["fact"].get("partner"):
            akey = fk_sorted[0]["child_key"]
            fkcols = {r["child_key"] for r in fk_sorted}
            for u in T.get("unique", []):
                rest = [c for c in u if c != akey]
                if akey in u and len(rest) == 1 and rest[0] not in fkcols and \
                        T["columns"][rest[0]]["type"] in ("categorical", "integer", "boolean"):
                    lv = pd.Series(df[rest[0]]).dropna().unique().tolist() if f not in self.fstats else \
                        sorted(self._canon_vals(f, rest[0], self.fstats[f].distinct(rest[0])).dropna().unique().tolist(),
                               key=lambda x: (str(type(x)), x))
                    if 1 < len(lv) <= 1000:
                        info["vdim"] = rest[0]
                        info["vdim_levels"] = lv
                        info["fks"] = fk_sorted[:1] + [{"child_key": rest[0], "parent": f"{VDIM}{f}",
                                                         "virtual": True, "name": f"{f}.{rest[0]}"}] + fk_sorted[1:]
                        break
        return info

    def _aux_columns(self, f, tables):
        """Continuous attributes of the fact's parents (at most 2 per parent),
        joined onto every fact row: fact.condition_on_parents (default true)."""
        T = self.spec["tables"]
        opt = T[f]["fact"].get("condition_on_parents", True)
        if opt is False:
            return []
        out = []
        self.aux_map = getattr(self, "aux_map", {})
        self.aux_map[f] = []
        for r in self.fk[f]:
            p = r["parent"]
            pk = T[p]["primary_key"]
            excl = self._excluded(p)
            cands = [c for c, cs in T[p]["columns"].items()
                     if cs["type"] in ("float", "integer", "date", "datetime") and c not in excl]
            if isinstance(opt, list):
                cands = [c for c in cands if f"{p}.{c}" in opt]
            else:
                cands = [c for c in cands if tables[p][c].nunique() > 30][:2]
            par = tables[p].drop_duplicates(pk).set_index(pk)
            for c in cands:
                name = f"__aux__{r['child_key']}.{c}"
                ser = par[c].reindex(tables[f][r["child_key"]].to_numpy())
                out.append((name, T[p]["columns"][c], ser))
                self.aux_map[f].append((name, r["child_key"], p, c))
        return out

    def _within_links(self, t, df, out):
        """Links that must point at a parent row belonging to the row's own key (`within`:
        a lab result's admission is one of its patient's admissions, Prop. 1901).  A row whose
        drawn parent belongs to another key gets a parent among those of its own key, chosen in
        proportion to 1 + the matching rows already pointing at each (weights fixed for the
        step), or null when its key has none.  Rows that match, and null links, are kept, so
        the step is idempotent and draws nothing when every row matches."""
        for r in self.spec["relationships"]:
            w = r.get("within")
            if r.get("child") != t or not w or r.get("composite"):
                continue
            (own, pcol), = w.items()
            a, p = r["child_key"], r["parent"]
            par = out.get(p)
            if par is None or a not in df.columns or own not in df.columns or pcol not in par.columns or not len(df):
                continue
            pk = self.spec["tables"][p]["primary_key"]
            pkeys = _keystr(par[pk]).to_numpy(dtype=object)
            powner = _keystr(par[pcol]).to_numpy(dtype=object)
            owner_of = dict(zip(pkeys, powner))
            cur = _keystr(df[a]).to_numpy(dtype=object)
            mine = _keystr(df[own]).to_numpy(dtype=object)
            set_ = pd.notna(df[a]).to_numpy(dtype=bool)
            bad = np.flatnonzero(set_ & np.array([owner_of.get(k) != m for k, m in zip(cur, mine)], dtype=bool))
            if not len(bad):
                continue
            # the parent rows of each key, and how many rows already point at each
            by_owner: dict = {}
            for j, o in enumerate(powner):
                if o is not None:
                    by_owner.setdefault(o, []).append(j)
            good = np.ones(len(df), dtype=bool)
            good[bad] = False
            deg = pd.Series(cur[good & set_]).value_counts()
            praw = par[pk].to_numpy(dtype=object)
            newv = df[a].to_numpy(dtype=object).copy()
            rng = self.rng
            # the moved rows grouped by their own key in one pass (owners in order of first
            # appearance, rows in order within each), so the draws do not depend on the grouping
            codes, owners = pd.factorize(pd.Series(mine[bad], dtype=object), use_na_sentinel=False)
            order = np.argsort(codes, kind="stable")
            bounds = np.flatnonzero(np.diff(codes[order])) + 1
            for grp in np.split(order, bounds) if len(order) else []:
                o = owners[codes[grp[0]]]
                o = None if pd.isna(o) else o
                rows = bad[grp]
                cand = by_owner.get(o) if o is not None else None
                if not cand:
                    newv[rows] = None
                    continue
                cand = np.asarray(cand)
                wts = 1.0 + deg.reindex(pkeys[cand]).fillna(0).to_numpy(dtype=float)
                newv[rows] = praw[cand[rng.choice(len(cand), size=len(rows), p=wts / wts.sum())]]
            col = pd.Series(newv, index=df.index)
            # keep the column's type whether or not a row moved (None -> NaN in a number key)
            df[a] = pd.to_numeric(col) if pd.api.types.is_numeric_dtype(df[a]) else col
            log = getattr(self, "sample_log", None)
            if log is not None:
                log.setdefault("within_redrawn", {})
                log["within_redrawn"][r["name"]] = log["within_redrawn"].get(r["name"], 0) + int(len(bad))
        return df

    def _warn_null_paths(self, spec, tables):
        """A lookup key that is also a link and holds keys in the source on rows whose path key
        is null (a medication with no admission but a patient): without on_null_path: link the
        synthetic rows get no key there, so the run says how many rows that is."""
        for t, ts in spec["tables"].items():
            df = tables.get(t)
            if df is None or not len(df):
                continue
            for c, cs in ts["columns"].items():
                if cs.get("type") != "lookup" or not isinstance(cs.get("lookup"), str) or \
                        cs.get("on_null_path") == "link" or c not in df.columns:
                    continue
                head = cs["lookup"].split(".")[0]
                if head not in df.columns or not any(r.get("child") == t and r.get("child_key") == c
                                                     for r in spec.get("relationships", [])):
                    continue
                n = int((pd.isna(df[head]) & pd.notna(df[c])).sum())
                if n:
                    self.log["warnings"].append(
                        f"{t}.{c}: {n} source rows hold a key where {head} is null; the synthetic rows get none "
                        f"there. Set on_null_path: link on {t}.{c} to draw it as a link on those rows")

    def _null_path_rows(self, t, c, df):
        """Rows of df whose lookup key t.c is drawn as its own link because the key its
        path starts from is null (on_null_path: link); None for any other column."""
        if null_path_link(self.spec, t, c) is None:
            return None
        head = str(self.spec["tables"][t]["columns"][c]["lookup"]).split(".")[0]
        if head not in df.columns:
            return None
        return pd.isna(df[head]).to_numpy(dtype=bool)

    def _lookup(self, parent, values):
        idx = self.key_index[parent].get_indexer(pd.Series(values).to_numpy())
        return np.asarray(idx, dtype=np.int64)

    # ------------------------------------------------------------------ pushdown
    # Facts given as (uniform sample, exact statistics): every quantity of the
    # relational model is read from the statistics, the row-level models from the
    # sample (relsynth.pushdown; docs/theory.md, Propositions P1-P4).
    def _canon_vals(self, t, col, values):
        """Values of t.col returned by a statistic, in the representation of the
        loaded frames (coerced to the column's declared type)."""
        user = self.user_spec["tables"].get(t, {}).get("columns", {})
        cs = user.get(col) if user.get(col, {}).get("type") not in (None, "lookup") else None
        cs = cs or self.spec["tables"][t]["columns"].get(col, {"type": "id"})
        df = coerce(pd.DataFrame({col: pd.Series(values, dtype=object).reset_index(drop=True)}), {"columns": {col: cs}})
        return df[col]

    def _stat_index(self, f, col, parent, values):
        """Row index in `parent` of each value of f.col returned by a statistic (-1:
        null or not a parent row)."""
        v = self._canon_vals(f, col, values)
        out = np.full(len(v), -1, dtype=np.int64)
        ok = v.notna().to_numpy()
        if ok.any():
            out[ok] = self.key_index[parent].get_indexer(v[ok].to_numpy())
        return out

    def _notnull(self, t, col, tables):
        """Rows of t with col set (every row, also for a pushed-down fact)."""
        if t in getattr(self, "fstats", {}):
            return int(self.fstats[t].notnull(col))
        return int(tables[t][col].notna().sum())

    def _ref_values(self, t, col, tables):
        """The values of t.col over every row (distinct values for a pushed-down fact)."""
        if t in getattr(self, "fstats", {}):
            return self._canon_vals(t, col, self.fstats[t].distinct(col))
        return tables[t][col]

    def _key_counts(self, t, col, parent, tables):
        """Rows of t per row of parent's key index, by t.col."""
        n = len(self.key_index[parent])
        if t in getattr(self, "fstats", {}):
            gc = self.fstats[t].counts(col)
            pos = self._stat_index(t, col, parent, gc[col])
            ok = pos >= 0
            return np.bincount(pos[ok], weights=gc["n"].to_numpy(dtype=float)[ok], minlength=n)
        pos = self.key_index[parent].get_indexer(tables[t][col].dropna())
        return np.bincount(pos[pos >= 0], minlength=n).astype(float)

    def _require(self, f, r):
        """Row filter of a statistic: f's key r points at a row of the internal
        parent (stored parents by a semi-join, minus the unknown members the model
        drops; implied dimensions by their key list)."""
        from .pushdown.stats import Require
        p = r["parent"]
        vals = self.key_index[p].to_numpy() if p in self.key_index else None
        user = self.user_spec["tables"]
        if p in user and user[p].get("primary_key") == self.spec["tables"][p].get("primary_key"):
            pk = self.spec["tables"][p]["primary_key"]
            unk = getattr(self.plan, "unknown_rows", {}).get(p)
            excl = [] if unk is None or pk not in unk else unk[pk].dropna().tolist()
            return Require(values=vals, table=p, column=pk, exclude=excl)
        return Require(values=vals)

    def _fk_stat_index(self, f, r, vals):
        """_dim_index of key values returned by a statistic of fact f."""
        if r.get("virtual"):
            lv = {v: i for i, v in enumerate(self.fact_info[f]["vdim_levels"])}
            return np.array([lv.get(v, -1) for v in self._canon_vals(f, r["child_key"], vals).tolist()],
                            dtype=np.int64)
        return self._stat_index(f, r["child_key"], r["parent"], vals)

    def _measures(self, f):
        """The (up to three) continuous columns whose normal scores segment discovery uses.
        Only source columns: a pushed-down fact's GROUP BY statistics run in the database,
        which holds no hidden column of the internal model (a date offset's gap, a ratio's
        factor, a stated distribution's draw)."""
        from .transform import HIDDEN_PREFIXES as PLAN_HIDDEN
        tm = self.tm[f]
        hidden = PLAN_HIDDEN + HIDDEN_PREFIXES
        return [cd.name for cd in tm.codecs if cd.kind == "continuous" and cd.name not in tm.aux
                and not cd.name.startswith(hidden)][:3]

    def _nested_groups(self, f):
        """GROUP BY statistics of a pushed-down nested fact over its composite key and
        dimension keys: (groups, parent-fact row of each group, dimension row index
        of each group per key in fact_info['fks'])."""
        info = self.fact_info[f]
        if "_ngroups" in info:
            return info["_ngroups"]
        nest, fks = info["nest"], info["fks"]
        tables = self._tables_for_fit
        plain = [c for c in nest["child_key"] if "." not in c]
        cols = list(dict.fromkeys(plain + [r["child_key"] for r in fks]))
        gc = self.fstats[f].group_counts(cols, self._measures(f))
        gk = pd.DataFrame({c: self._canon_vals(f, c, gc[c]) for c in cols})
        keys = _tuple_frame(self._path_values(f, gk, nest["child_key"], tables))
        pidx = np.asarray(self.fact_key_index[nest["parent"]].get_indexer(keys), dtype=np.int64)
        dims = [self._fk_stat_index(f, r, gc[r["child_key"]]) for r in fks]
        info["_ngroups"] = (gc, pidx, dims)
        return info["_ngroups"]

    def _nested_relations_pushed(self, f, df):
        """_fact_relations of a pushed-down nested fact: the projection onto the grand
        anchor, from the composite-key statistics."""
        info = self.fact_info[f]
        tables = self._tables_for_fit
        fks = info["fks"]
        gc, pidx, dims = self._nested_groups(f)
        up = self._grand_anchor_rows(info["anchor"], tables)
        g = np.where(pidx >= 0, up[np.maximum(pidx, 0)], -1)
        ga = self._grand_anchor(f)
        info["grand_anchor"] = ga
        idx = [g] + dims
        e_list = [self.E[ga]] + [self._dim_entity(f, r) for r in fks]
        sidx = [self._grand_anchor_rows(f, tables)] + [self._dim_index(f, r, df) for r in fks]
        info["ok"] = np.all(np.stack(sidx[:2]) >= 0, axis=0)
        ok = np.all(np.stack(idx[:2]) >= 0, axis=0)
        n = gc["n"].to_numpy(dtype=np.int64)
        dropped = int(n[~ok].sum())
        if dropped:
            self.log["warnings"].append(f"{f}: {dropped} rows with null/orphan dimension keys left out of the model")
        info.update({"dropped": dropped, "pushed": True})
        meas = self._measures(f)
        e1 = e_list[0]
        u, w = idx[0][ok], n[ok]
        Sc = np.column_stack([gc[f"s{j}"].to_numpy(dtype=float)[ok] for j in range(len(meas))]) if meas \
            else np.zeros((len(u), 0))
        Qc = np.column_stack([gc[f"q{j}"].to_numpy(dtype=float)[ok] for j in range(len(meas))]) if meas \
            else np.zeros((len(u), 0))
        if len(e_list) == 1:
            N = np.bincount(u, weights=w, minlength=e1.n).round().astype(np.int64)
            S = np.stack([np.bincount(u, weights=Sc[:, j], minlength=e1.n) for j in range(Sc.shape[1])], 1) \
                if Sc.shape[1] else np.zeros((e1.n, 0))
            Q2 = np.stack([np.bincount(u, weights=Qc[:, j], minlength=e1.n) for j in range(Qc.shape[1])], 1) \
                if Qc.shape[1] else np.zeros((e1.n, 0))
            rel = SingleRel(f, e1, N, S, Q2, table=f)
            info["rel"] = rel
            info["model"] = "single"
            return [rel]
        e2 = e_list[1]
        v = idx[1][ok]
        uk, inv = np.unique(u * e2.n + v, return_inverse=True)
        cnt = np.bincount(inv, weights=w).round().astype(np.int64)
        S = np.stack([np.bincount(inv, weights=Sc[:, j]) for j in range(Sc.shape[1])], 1) if Sc.shape[1] else None
        Q2 = np.stack([np.bincount(inv, weights=Qc[:, j]) for j in range(Qc.shape[1])], 1) if Qc.shape[1] else None
        model, mult = self._pair_model(f, info, uk // e2.n, uk % e2.n, cnt, e1.n, e2.n)
        if model == "occupancy":
            bp = self.cfg["structure"]["beta_prior"]
            rel = OccRel(f, e1, e2, uk // e2.n, uk % e2.n, cnt, S, Q2, table=f,
                         mult_by="block" if mult == "auto" else mult, a=bp, b=bp)
        else:
            rel = PairRel(f, "fact", e1, e2, uk // e2.n, uk % e2.n, cnt, S, Q2, table=f)
        info.update({"rel": rel, "model": model, "mult_setting": mult})
        rels = [rel]
        info["extra"] = []
        for j in range(2, len(e_list)):
            ex = e_list[j]
            r = fks[j - 1]
            x = idx[j][ok]
            m = x >= 0
            uk2, inv2 = np.unique(u[m] * ex.n + x[m], return_inverse=True)
            cnt2 = np.bincount(inv2, weights=w[m]).round().astype(np.int64)
            rx = PairRel(f"{f}.{r['child_key']}", "extra", e1, ex, uk2 // ex.n, uk2 % ex.n, cnt2, table=f)
            rx.row_idx = sidx[j][info["ok"]]
            rx.fan_exact = np.bincount(x[m], weights=w[m], minlength=ex.n)
            info["extra"].append(rx)
            rels.append(rx)
        return rels

    def _fact_relations_pushed(self, f, df):
        """_fact_relations of a pushed-down fact: the relations from GROUP BY
        statistics over every row; `ok` and the row indexes of the sample for the
        row-level models."""
        info = self.fact_info[f]
        if info["nested"]:
            return self._nested_relations_pushed(f, df)
        st = self.fstats[f]
        fks = info["fks"]
        e_list = [self._dim_entity(f, r) for r in fks]
        sidx = [self._dim_index(f, r, df) for r in fks]
        info["ok"] = np.all(np.stack(sidx[:2]) >= 0, axis=0)
        meas = self._measures(f)

        def index(r, vals):
            return self._fk_stat_index(f, r, vals)
        keys = [r["child_key"] for r in fks[:2]]
        gc = st.group_counts(keys, meas)
        idx = [index(r, gc[r["child_key"]]) for r in fks[:2]]
        ok = np.all(np.stack(idx) >= 0, axis=0)
        n = gc["n"].to_numpy(dtype=np.int64)
        # rows without a partner: NULL partner key with a valid anchor, over every row
        # (the statistics) for the counts, and on the sample for the row-level models
        nul = self._null_partner_mask(f, info, df, sidx[0], require_rows=False) if len(fks) > 1 else None
        nulg = None if nul is None else (idx[0] >= 0) & gc[keys[1]].isna().to_numpy()
        dropped = int(n[~ok].sum()) - (0 if nulg is None else int(n[nulg].sum()))
        if dropped:
            self.log["warnings"].append(f"{f}: {dropped} rows with null/orphan dimension keys left out of the model")
        info.update({"dropped": dropped, "pushed": True})
        e1 = e_list[0]
        u, w = idx[0][ok], n[ok]
        Sc = np.column_stack([gc[f"s{j}"].to_numpy(dtype=float)[ok] for j in range(len(meas))]) if meas \
            else np.zeros((len(u), 0))
        Qc = np.column_stack([gc[f"q{j}"].to_numpy(dtype=float)[ok] for j in range(len(meas))]) if meas \
            else np.zeros((len(u), 0))
        if len(e_list) == 1:
            N = np.bincount(u, weights=w, minlength=e1.n).round().astype(np.int64)
            S = np.stack([np.bincount(u, weights=Sc[:, j], minlength=e1.n) for j in range(Sc.shape[1])], 1) \
                if Sc.shape[1] else np.zeros((e1.n, 0))
            Q2 = np.stack([np.bincount(u, weights=Qc[:, j], minlength=e1.n) for j in range(Qc.shape[1])], 1) \
                if Qc.shape[1] else np.zeros((e1.n, 0))
            rel = SingleRel(f, e1, N, S, Q2, table=f)
            info["rel"] = rel
            info["model"] = "single"
            return [rel]
        e2 = e_list[1]
        v = idx[1][ok]
        key = u * e2.n + v
        uk, inv = np.unique(key, return_inverse=True)
        cnt = np.bincount(inv, weights=w).round().astype(np.int64)
        S = np.stack([np.bincount(inv, weights=Sc[:, j]) for j in range(Sc.shape[1])], 1) if Sc.shape[1] else None
        Q2 = np.stack([np.bincount(inv, weights=Qc[:, j]) for j in range(Qc.shape[1])], 1) if Qc.shape[1] else None
        model, mult = self._pair_model(f, info, uk // e2.n, uk % e2.n, cnt, e1.n, e2.n)
        if model == "occupancy":
            bp = self.cfg["structure"]["beta_prior"]
            rel = OccRel(f, e1, e2, uk // e2.n, uk % e2.n, cnt, S, Q2, table=f,
                         mult_by="block" if mult == "auto" else mult, a=bp, b=bp)
        else:
            rel = PairRel(f, "fact", e1, e2, uk // e2.n, uk % e2.n, cnt, S, Q2, table=f)
        info.update({"rel": rel, "model": model, "mult_setting": mult})
        rels = [rel]
        if nul is not None and nulg is not None and nulg.any():
            if nul.any():
                N0 = np.bincount(idx[0][nulg], weights=n[nulg], minlength=e1.n).round().astype(np.int64)
                self._null_partner(f, info, e1, N0, nul)
            else:
                # their attributes would have no rows to be fitted on: left out, as in 2.2
                info["dropped"] += int(n[nulg].sum())       # reported by model_summary()
                self.log["warnings"].append(
                    f"{f}: {int(n[nulg].sum())} rows with a NULL {keys[1]} left out of the model: the sample "
                    f"holds none of them (raise synthesis.pushdown.sample_rows to model them)")
        info["extra"] = []
        # extra dimensions: rows with a valid anchor and partner (as in memory), the
        # partner checked in the store by a semi-join on its parent
        need = {} if fks[1].get("virtual") else {fks[1]["child_key"]: self._require(f, fks[1])}
        for j in range(2, len(e_list)):
            ex = e_list[j]
            r = fks[j]
            gx = st.group_counts([fks[0]["child_key"], r["child_key"]], require=need)
            a = index(fks[0], gx[fks[0]["child_key"]])
            x = index(r, gx[r["child_key"]])
            wx = gx["n"].to_numpy(dtype=float)
            okx = (a >= 0) & (x >= 0)
            kk = a[okx] * ex.n + x[okx]
            uk2, inv2 = np.unique(kk, return_inverse=True)
            cnt2 = np.bincount(inv2, weights=wx[okx]).round().astype(np.int64)
            rx = PairRel(f"{f}.{r['child_key']}", "extra", e1, ex, uk2 // ex.n, uk2 % ex.n, cnt2, table=f)
            rx.row_idx = sidx[j][info["ok"]]
            rx.fan_exact = np.bincount(x[okx], weights=wx[okx], minlength=ex.n)
            info["extra"].append(rx)
            rels.append(rx)
        return rels

    def _anchor_index(self, f, df, tables):
        """Row index of every fact row's anchor (entity row, or parent-fact row when nested)."""
        info = self.fact_info[f]
        if not info["nested"]:
            return self._lookup(info["anchor"], df[info["fks"][0]["child_key"]])
        nest = info["nest"]
        keys = _tuple_frame(self._path_values(f, df, nest["child_key"], tables))
        return np.asarray(self.fact_key_index[nest["parent"]].get_indexer(keys), dtype=np.int64)

    def _nest_groups(self, f, anchor_df, partner_df):
        """Eligibility codes of a nested fact's generation relation.  A component of
        the composite key that is a column of the partner ('CellKey.TemplateCode')
        must equal the parent row's key column: pairs with different values are
        structural zeros.  Returns (codes of anchor rows, codes of partner rows), or
        None when no component is a partner column."""
        info = self.fact_info[f]
        nest = info["nest"]
        if not info["fks"]:
            return None
        pfk = info["fks"][0]["child_key"]
        pairs = [(ck.split(".", 1)[1], pk) for ck, pk in zip(nest["child_key"], nest["parent_key"])
                 if ck.count(".") == 1 and ck.split(".", 1)[0] == pfk]
        if not pairs or any(c not in partner_df.columns or pk not in anchor_df.columns for c, pk in pairs):
            return None
        a = _tuple_frame([_keystr(anchor_df[pk]) for c, pk in pairs])
        b = _tuple_frame([_keystr(partner_df[c]) for c, pk in pairs])
        codes, _ = pd.factorize(pd.concat([pd.Series(a), pd.Series(b)], ignore_index=True), use_na_sentinel=False)
        return codes[:len(a)].astype(np.int64), codes[len(a):].astype(np.int64)

    def _path_values(self, t, df, cols, tables):
        """Columns or dotted lookup paths of table t, evaluated on df (source tables)."""
        out = []
        for c in cols:
            if "." not in c:
                out.append(_keystr(df[c]))
                continue
            hops, (pt, pc) = resolve_path(self.spec, t, c)
            cur = df[hops[0]["child_key"]]
            for i, h in enumerate(hops):
                par = tables[h["parent"]]
                pk = self.spec["tables"][h["parent"]]["primary_key"]
                ix = pd.Index(_keystr(par[pk])).get_indexer(_keystr(cur))
                nxt = hops[i + 1]["child_key"] if i + 1 < len(hops) else pc
                vals = par[nxt].to_numpy(dtype=object)
                cur = pd.Series([vals[j] if j >= 0 else None for j in ix])
            out.append(_keystr(cur))
        return out

    def _fact_relations(self, f, df):
        """Relations of fact f that take part in segment discovery (Gibbs)."""
        if f in self.fstats:
            return self._fact_relations_pushed(f, df)
        info = self.fact_info[f]
        tables = self._tables_for_fit
        if info["nested"]:
            # segment discovery uses the projection onto the grand anchor entity;
            # generation later uses the nested relation (see _post_fact)
            g = self._grand_anchor_rows(f, tables)
            ga = self._grand_anchor(f)
            idx = [g] + [self._dim_index(f, r, df) for r in info["fks"]]
            e_list = [self.E[ga]] + [self._dim_entity(f, r) for r in info["fks"]]
            info["grand_anchor"] = ga
        else:
            idx = [self._dim_index(f, r, df) for r in info["fks"]]
            e_list = [self._dim_entity(f, r) for r in info["fks"]]
        # the anchor and the partner define a row; further dimension keys may be
        # null (a null is a level of their distribution, see _extra_dist), and so may
        # the partner key (rows without a partner, see _null_partner)
        ok = np.all(np.stack(idx[:2]) >= 0, axis=0)
        nul = self._null_partner_mask(f, info, df, idx[0]) if not info["nested"] and len(idx) > 1 else None
        dropped = int((~ok).sum()) - (0 if nul is None else int(nul.sum()))
        if dropped:
            self.log["warnings"].append(f"{f}: {dropped} rows with null/orphan dimension keys left out of the model")
        tm = self.tm[f]
        meas = [i for i, cd in enumerate(tm.codecs) if cd.kind == "continuous" and cd.name not in tm.aux][:3]
        scores = np.column_stack([_scores(tm.X[i]) for i in meas]) if meas else np.zeros((len(df), 0))
        scores = scores[ok]
        info.update({"ok": ok, "dropped": dropped})
        e1 = e_list[0]
        u = idx[0][ok]
        if len(e_list) == 1:
            N = np.bincount(u, minlength=e1.n)
            S = np.stack([np.bincount(u, weights=scores[:, j], minlength=e1.n) for j in range(scores.shape[1])], 1) \
                if scores.shape[1] else np.zeros((e1.n, 0))
            Q2 = np.stack([np.bincount(u, weights=scores[:, j] ** 2, minlength=e1.n) for j in range(scores.shape[1])], 1) \
                if scores.shape[1] else np.zeros((e1.n, 0))
            rel = SingleRel(f, e1, N, S, Q2, table=f)
            info["rel"] = rel
            info["model"] = "single"
            return [rel]
        e2 = e_list[1]
        v = idx[1][ok]
        key = u * e2.n + v
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        S = np.stack([np.bincount(inv, weights=scores[:, j]) for j in range(scores.shape[1])], 1) \
            if scores.shape[1] else None
        Q2 = np.stack([np.bincount(inv, weights=scores[:, j] ** 2) for j in range(scores.shape[1])], 1) \
            if scores.shape[1] else None
        model, mult = self._pair_model(f, info, uk // e2.n, uk % e2.n, cnt, e1.n, e2.n)
        if model == "occupancy":
            bp = self.cfg["structure"]["beta_prior"]
            rel = OccRel(f, e1, e2, uk // e2.n, uk % e2.n, cnt, S, Q2, table=f,
                         mult_by="block" if mult == "auto" else mult, a=bp, b=bp)
        else:
            rel = PairRel(f, "fact", e1, e2, uk // e2.n, uk % e2.n, cnt, S, Q2, table=f)
        info.update({"rel": rel, "model": model, "mult_setting": mult})
        rels = [rel]
        if nul is not None:
            self._null_partner(f, info, e1, np.bincount(idx[0][nul], minlength=e1.n), nul)
        info["extra"] = []
        for j in range(2, len(e_list)):
            ex = e_list[j]
            r = (info["fks"])[j - 1] if info["nested"] else info["fks"][j]
            x = idx[j][ok]
            kk = u[x >= 0] * ex.n + x[x >= 0]
            uk2, cnt2 = np.unique(kk, return_counts=True)
            rx = PairRel(f"{f}.{r['child_key']}", "extra", e1, ex, uk2 // ex.n, uk2 % ex.n, cnt2, table=f)
            rx.row_idx = x
            info["extra"].append(rx)
            rels.append(rx)
        return rels

    def _null_partner_mask(self, f, info, df, aidx, require_rows=True):
        """Rows of fact f (in df) with a valid anchor and a NULL partner key, when
        facts.null_partner is not "drop" and such rows exist; else None.  A NULL partner
        (an optional second link: a header row of a header-and-detail table, a sale
        without a promotion) is a value of the row, not a broken link, so these rows are
        modelled (_null_partner) rather than left out.  Orphan keys (set, but with no
        parent row) are still left out.  Not for a virtual partner, a fact that is the
        parent of a nested fact (its rows must be entity rows of a pair block), or
        facts without a partner."""
        info.pop("null2", None)
        if _setting(self, "facts", "null_partner", "auto") == "drop":
            return None
        fks = info["fks"]
        if len(fks) < 2 or fks[1].get("virtual") or info.get("vdim") or f in self.fact_key_index:
            return None
        c = fks[1]["child_key"]
        if c not in df.columns:
            return None
        m = (np.asarray(aidx) >= 0) & df[c].isna().to_numpy()
        return m if m.any() or not require_rows else None

    def _null_partner(self, f, info, e1, N0, rows):
        """The rows of fact f without a partner: their number per anchor row is a
        relation of its own (relational.SingleRel, N0_u rows with a NULL partner per
        anchor row u, Poisson with a gamma-posterior rate per anchor segment), fitted
        given the segments that the rows with a partner give (it does not take part in
        segment discovery: on MIMIC-IV, one header row per anchor added no information
        and coarsened the anchor segments, so the rows with a partner lost fidelity).
        Their attributes get groups of their own per anchor segment (_post_fact).
        This is a null level of the partner given the anchor segment (Prop. 1843)."""
        rel0 = SingleRel(f"{f}.{info['fks'][1]['child_key']}=NULL", e1, np.asarray(N0, dtype=np.int64),
                         np.zeros((e1.n, 0)), np.zeros((e1.n, 0)), table=f)
        info["null2"] = {"rel": rel0, "rows": np.asarray(rows, bool), "n": int(np.asarray(N0).sum())}
        self.log["decisions"].setdefault(f, {})["null_partner"] = (
            f"{info['null2']['n']} rows with a NULL {info['fks'][1]['child_key']} modelled as rows without a "
            f"{info['fks'][1]['parent']} row (a null level given the {info['anchor']} segment)")
        return rel0

    NULL_GROUP = 3 * 10**6          # attribute groups of rows without a partner: NULL_GROUP + anchor segment
    NULL_POOL = 4 * 10**6           # ... and their pooled (coarse) group

    def _post_null_partner(self, f, info, df, a_idx, groups, parent):
        """Fit-time parts of the rows without a partner (_null_partner): their count
        law per anchor row (the count models of a single-dimension fact), attribute
        groups per anchor segment pooled toward all such rows, and the law of each
        extra dimension's segment given the anchor segment.  groups and parent (the
        attribute groups and their coarse groups) are updated in place."""
        nz = info["null2"]
        rel0, e1 = nz["rel"], info["rel"].e1
        self._register(lambda rng, r=rel0: r.draw_params(rng))     # one draw now and one per dataset
        cp1 = e1.fixed or getattr(e1, "copied", False)
        mand = _mandatory(rel0.N, e1.z, e1.K)
        nz["count_dp"] = None if cp1 else _dp_floor(
            self._count_model(f, rel0.N.astype(np.int64), e1, key="null_partner_count_model"), mand)
        nz["min_one"] = not nz["count_dp"] and not cp1 and mand
        rows = nz["rows"]
        z0 = e1.z[a_idx[rows]]
        cnt = np.bincount(z0, minlength=e1.K)
        small = cnt[z0] < self.cfg["facts"]["min_group_rows"]
        groups[rows] = np.where(small, self.NULL_POOL, self.NULL_GROUP + z0)
        for k in np.unique(z0):
            parent[int(self.NULL_GROUP + k)] = self.NULL_POOL
        parent[self.NULL_POOL] = -1
        # where an anchor segment had no such rows: the pooled group when it has rows of its
        # own, else the largest segment's group (a generator falls back to the table's
        # marginals for a group it has not fitted, which mixes in the rows with a partner)
        nz["fallback"] = self.NULL_POOL if small.any() else int(self.NULL_GROUP + np.argmax(cnt))
        nz["extra_p"] = []
        for r, rx in zip(info["fks"][2:], info["extra"]):
            ex = rx.e2
            xi = self._dim_index(f, r, df)[rows]
            sx = np.where(xi >= 0, ex.z[np.maximum(xi, 0)], ex.K)
            d = self._extra_dist(z0, np.zeros(len(z0), np.int64), sx, e1.K, 1, ex)
            self._register(lambda rng, d=d: d.update(d["redraw"](rng)), now=False)
            nz["extra_p"].append(d)
        # unique keys over the partner key: SQL leaves a key with a NULL part unchecked
        # (NULLs distinct), some databases (SQL Server) count NULLs as equal.  The source
        # decides: a key whose rows without a partner repeat in the source (two header rows
        # of one anchor) is not checked on rows with a NULL part (_key_dup_mask); otherwise
        # NULLs stay equal, which satisfies both conventions
        T, c = self.spec["tables"][f], info["fks"][1]["child_key"]
        nz["nulls_distinct"] = set()
        for cols in [u for u in T.get("unique", [])] + [p["columns"] for p in T.get("partial_unique", [])]:
            if c in cols and all(x in df.columns for x in cols) and df.loc[rows, cols].duplicated().any():
                nz["nulls_distinct"].add(tuple(cols))

    def _null_partner_rows(self, f, info, z1, elig):
        """Rows without a partner per anchor row at sampling, from the count law fitted
        by _post_null_partner (as the rows of a single-dimension fact).  The anchor's
        degree weights (frailty, scenario tempering) are fitted on the rows with a
        partner and are not applied here; anchors excluded by an inclusion rule get
        none (their segment's zero mass is not moved to the others, as _anchor_thin
        does for single-dimension facts)."""
        nz = info["null2"]
        lam = nz["rel"].lam
        if nz["count_dp"]:
            n0 = self._dp_counts(nz["count_dp"], z1, lam)
        elif nz["min_one"]:
            n0 = 1 + self.rng.poisson(np.maximum(lam[z1] - 1, 0))
        else:
            n0 = self.rng.poisson(lam[z1])
        n0 = np.asarray(n0, dtype=np.int64)
        if elig is not None:
            n0[~elig] = 0
        return n0

    def _dim_entity(self, f, r):
        return self.E[r["parent"]]

    def _dim_index(self, f, r, df):
        if r.get("virtual"):
            lv = self.fact_info[f]["vdim_levels"]
            m = {v: i for i, v in enumerate(lv)}
            return np.array([m.get(v, -1) for v in df[r["child_key"]].to_numpy(dtype=object)], dtype=np.int64)
        return self._lookup(r["parent"], df[r["child_key"]])

    def _grand_anchor(self, f):
        info = self.fact_info[f]
        return self._grand_anchor(info["anchor"]) if info["nested"] else info["anchor"]

    def _grand_anchor_rows(self, f, tables):
        """Row index (in the grand-anchor entity) of every row of fact f."""
        info = self.fact_info[f]
        df = tables[f]
        if not info["nested"]:
            return self._lookup(info["anchor"], df[info["fks"][0]["child_key"]])
        pidx = self._anchor_index(f, df, tables)
        up = self._grand_anchor_rows(info["anchor"], tables)
        return np.where(pidx >= 0, up[np.maximum(pidx, 0)], -1)

    def _pair_model(self, f, info, u, v, c, n1, n2):
        """Poisson block model or occupancy (grain) model for a pair fact."""
        T = self.spec["tables"][f]
        setting = T["fact"].get("pairs", self.cfg["facts"]["pairs"])
        mult = T["fact"].get("multiplicity", self.cfg["facts"]["multiplicity"])
        keycols = set()
        if info["nested"]:
            keycols |= set(info["nest"]["child_key"])
            keycols |= {r["child_key"] for r in info["fks"][:1]}
        else:
            keycols |= {r["child_key"] for r in info["fks"][:2]}
        declared = any(set(uq) <= keycols for uq in T.get("unique", []))
        obs, exp_, z = poisson_dup_test(u, v, c, n1, n2, self.rng)
        dec = {"repeated_pairs_observed": obs, "repeated_pairs_expected_poisson": round(exp_, 1),
               "z": round(z, 2), "grain_declared": declared}
        if setting == "poisson":
            model = "poisson"
        elif setting == "occupancy" or declared or info.get("vdim") or info["nested"]:
            model = "occupancy"
        else:
            model = "occupancy" if (z < _setting(self, "facts", "occupancy_z", -4.0)
                                    and exp_ >= _setting(self, "facts", "occupancy_min_expected", 10.0)) else "poisson"
        if declared or (c.max(initial=1) <= 1 and mult == "auto" and model == "occupancy"):
            mult = "none"
        dec["model"], dec["multiplicity"] = model, mult
        # merged: the plan's notes on the fact (header rows, orphan rows) were logged before
        self.log["decisions"][f] = {**self.log["decisions"].get(f, {}), **dec}
        return model, mult

    # ------------------------------------------------------------------ post-fit
    def _frailty_on(self, mode, D):
        thr = self.cfg["facts"]["frailty_threshold"]
        return mode is True or mode == "on" or (mode == "auto" and np.nanmax(D) > thr)

    def _post_edges(self):
        rng = self.rng
        for name, info in self.edge_info.items():
            rel = info["rel"]
            if rel.kind == "tree":
                e = rel.e1
                info["psi"] = np.exp(rel.psi)
                info["lam"] = rel.lam
                info["pi_root"] = rel.pi_root
                info["roots"] = int((rel.par < 0).sum())
                info["max_depth"] = int(rel.depth.max()) if len(rel.depth) else 0
                info["lam_d"], info["psi_d"] = self._tree_levels(rel, info["psi"], rel.lam, info["max_depth"])
                alpha, D = dispersion_alpha(rel.nchild, e.z, e.K, rel.lam, self.cfg["facts"]["frailty_threshold"],
                                            min_rows=_setting(self, "facts", "frailty_min_rows", 30))
                info["frailty"] = alpha if self._frailty_on(self.cfg["trees"]["frailty"], D) else np.full(e.K, np.inf)
                info["dispersion"] = D
                continue
            c, p = rel.e1, rel.e2
            phi = rel.eta * p.counts()[None, :]
            tot = phi.sum(1, keepdims=True)
            info["phi"] = np.where(tot > 0, phi / np.where(tot > 0, tot, 1), 1.0 / phi.shape[1])
            nm = rel.null_mask
            scope = getattr(rel, "scope", None)
            # a link drawn only where a lookup path is null: its null share among those rows
            nk = c.counts() if scope is None else np.bincount(c.z[scope], minlength=c.K)
            nullk = np.bincount(c.z[nm], minlength=c.K)
            share0 = (nm.mean() if scope is None else nm[scope].mean()) if nm.any() else 0
            info["p_null"] = rng.beta(nullk + 0.5 * share0 + 1e-3,
                                      nk - nullk + 1) if nm.any() else np.zeros(c.K)
            fan = np.bincount(rel.v, minlength=p.n).astype(float)
            alpha, D = dispersion_alpha(fan, p.z, p.K, None, self.cfg["facts"]["frailty_threshold"],
                                        min_rows=_setting(self, "facts", "frailty_min_rows", 30))
            info["parent_frailty"] = alpha if self._frailty_on(self.cfg["facts"]["frailty"], D) else np.full(p.K, np.inf)
            info["dispersion"] = D
            info["fixed_parent"] = bool(p.fixed or getattr(p, "copied", False))
            info["obs"] = fan
            info["count_dp"] = _dp_floor(self._edge_count_model(name, fan, p, info["spec"]["child"]),
                                         not info["fixed_parent"] and _mandatory(fan, p.z, p.K))
            info["min_one"] = not info["count_dp"] and not info["fixed_parent"] and _mandatory(fan, p.z, p.K)
            if info["min_one"]:
                self.log["decisions"].setdefault(info["spec"]["child"], {})[name + " participation"] = \
                    "mandatory: every parent row has at least one child"
            if info["count_dp"]:
                info["parent_frailty"] = np.full(p.K, np.inf)
                self.log["decisions"].setdefault(info["spec"]["child"], {})[name] = \
                    "children per parent: DP counts given the total"

    def _post_fact(self, f, df):
        info, rng, cfg = self.fact_info[f], self.rng, self.cfg
        T = self.spec["tables"][f]
        mode = cfg["facts"]["frailty"]
        thr = cfg["facts"]["frailty_threshold"]
        tm = self.tm[f]
        tables = self._tables_for_fit
        bp = cfg["structure"]["beta_prior"]
        if info["nested"]:
            # generation relation: parent-fact rows (fixed segments) x partner
            pe = self.fact_entity[info["anchor"]]
            aidx = self._anchor_index(f, df, tables)
            sdims = [self._dim_index(f, r, df) for r in info["fks"]]
            info["ok"] = (aidx >= 0) & ((sdims[0] >= 0) if sdims else True)
            pushed = f in self.fstats
            if pushed:
                # pairs over every row from the composite-key statistics; the rows
                # of the sample feed the row-level models
                gc, gidx, dims = self._nested_groups(f)
                gw = gc["n"].to_numpy(dtype=float)
            else:
                gidx, dims, gw = aidx, sdims, np.ones(len(aidx))
            okg = (gidx >= 0) & ((dims[0] >= 0) if dims else True)
            u, w = gidx[okg], gw[okg]
            if dims:
                e2 = self._dim_entity(f, info["fks"][0])
                v = dims[0][okg]
                key = u * e2.n + v
                uk, inv = np.unique(key, return_inverse=True)
                cnt = np.bincount(inv, weights=w).round().astype(np.int64)
                elig = self._nest_groups(f, tables[info["anchor"]], tables[info["fks"][0]["parent"]])
                pe = self._refine_nested_parent(info["anchor"], f, pe, e2, uk // e2.n, uk % e2.n, cnt, bp, elig)
                rel = OccRel(f, pe, e2, uk // e2.n, uk % e2.n, cnt, table=f, mult_by="block", a=bp, b=bp)
                if elig is not None:
                    rel.set_eligibility(*elig)
                    info["eligibility"] = True
                rel.prior_mean = getattr(pe, "prior_mean", None)
                info["rel"] = rel
                info["model"] = "occupancy"
                info["mult_setting"] = info.get("mult_setting", T["fact"].get("multiplicity", cfg["facts"]["multiplicity"]))
                if cnt.max(initial=1) <= 1 and info["mult_setting"] == "auto":
                    info["mult_setting"] = "none"
                info["extra"] = []
                for j, r in enumerate(info["fks"][1:], start=1):
                    ex = self._dim_entity(f, r)
                    x = dims[j][okg]
                    m = x >= 0
                    uk2, inv2 = np.unique(u[m] * ex.n + x[m], return_inverse=True)
                    cnt2 = np.bincount(inv2, weights=w[m]).round().astype(np.int64)
                    rx = PairRel(f"{f}.{r['child_key']}", "extra", pe, ex, uk2 // ex.n, uk2 % ex.n, cnt2, table=f)
                    rx.row_idx = sdims[j][info["ok"]]
                    if pushed:
                        rx.fan_exact = np.bincount(x[m], weights=w[m], minlength=ex.n)
                    info["extra"].append(rx)
            else:
                N = np.bincount(u, weights=w, minlength=pe.n).round().astype(np.int64)
                rel = SingleRel(f, pe, N, np.zeros((pe.n, 0)), np.zeros((pe.n, 0)), table=f)
                rel.draw_params(rng)
                info["rel"] = rel
                info["model"] = "single"
        ok = info["ok"]
        rel = info["rel"]
        e1 = rel.e1
        a_idx = self._anchor_index(f, df, tables)
        z1 = e1.z[a_idx[ok]]
        parent = None
        if rel.kind == "single":
            alpha, D = dispersion_alpha(rel.N, e1.z, e1.K, rel.lam, thr, min_rows=_setting(self, "facts", "frailty_min_rows", 30))
            info["frailty1"] = alpha if self._frailty_on(mode, D) else np.full(e1.K, np.inf)
            info["dispersion1"] = D
            info["obs1"] = rel.N
            cp1 = e1.fixed or getattr(e1, "copied", False)
            info["count_dp"] = None if cp1 else _dp_floor(self._count_model(f, rel.N, e1), _mandatory(rel.N, e1.z, e1.K))
            info["min_one"] = not info["count_dp"] and not cp1 and _mandatory(rel.N, e1.z, e1.K)
            groups = np.full(len(df), -1)
            groups[ok] = z1
            blk_rows = z1
        else:
            e2 = rel.e2
            d2 = self._dim_index(f, info["fks"][0 if info["nested"] else 1], df)
            z2 = e2.z[d2[ok]]
            tot1 = np.bincount(rel.u, weights=rel.c, minlength=e1.n)
            tot2 = np.bincount(rel.v, weights=rel.c, minlength=e2.n)
            info["obs1"], info["obs2"] = tot1, tot2
            a1, D1 = dispersion_alpha(tot1, e1.z, e1.K, None, thr, min_rows=_setting(self, "facts", "frailty_min_rows", 30))
            a2, D2 = dispersion_alpha(tot2, e2.z, e2.K, None, thr, min_rows=_setting(self, "facts", "frailty_min_rows", 30))
            info["dispersion1"], info["dispersion2"] = D1, D2
            if rel.kind == "occ":
                self._finalise_occ(f, rel, info)
                info["frailty1"] = np.full(e1.K, np.inf)
                info["frailty2"] = np.full(e2.K, np.inf)
                # mandatory participation: every source anchor row has rows (an order
                # header always has lines), while the occupancy model would leave
                # about sum_i P(no pair | z_i) of them empty
                if len(tot1) and (tot1 > 0).all():
                    lq = np.log1p(-np.clip(rel.p, 0, 1 - 1e-12)) @ e2.counts().astype(float)
                    exp_empty = float(np.exp(lq)[e1.z].sum())
                    info["occ_min_one"] = exp_empty >= 3
                    if info["occ_min_one"]:
                        cs = self._truncate_occ(rel)
                        self.log["decisions"].setdefault(f, {})["participation"] = (
                            f"mandatory: every {e1.name} row has rows (the model alone would leave "
                            f"{exp_empty:.0f} empty); pairs are drawn conditioned on at least one, with "
                            f"rates rescaled for the truncation (factor {cs.min():.3f}-{cs.max():.3f})")
            else:
                info["frailty1"] = a1 if self._frailty_on(mode, D1) else np.full(e1.K, np.inf)
                info["frailty2"] = a2 if self._frailty_on(mode, D2) else np.full(e2.K, np.inf)
                cp1 = e1.fixed or getattr(e1, "copied", False)
                info["count_dp"] = None if cp1 else _dp_floor(self._count_model(f, tot1.astype(np.int64), e1),
                                                              _mandatory(tot1, e1.z, e1.K))
                info["min_one"] = not info["count_dp"] and not cp1 and _mandatory(tot1, e1.z, e1.K)
                if info["count_dp"] or info["min_one"]:
                    info["frailty1"] = np.full(e1.K, np.inf)
            self._fit_link_degree(f, info, rel)
            groups = np.full(len(df), -1)
            blk = z1 * e2.K + z2
            blk_rows = blk
            # blocks with few rows share the marginals of the more informative dimension
            fb = self._fallback_dim(f, z1, z2, ok)
            info["fallback"] = fb
            bc = np.bincount(blk, minlength=e1.K * e2.K)
            small = bc[blk] < cfg["facts"]["min_group_rows"]
            OFF1, OFF2 = 10**6, 2 * 10**6
            coarse = (OFF1 + z1) if fb == "anchor" else (OFF2 + z2)
            groups[ok] = np.where(small, coarse, blk)
            parent = {g: (g // e2.K + OFF1 if fb == "anchor" else g % e2.K + OFF2) if g < OFF1 else -1
                      for g in np.unique(groups[ok])}
            info["coarse_of_block"] = (OFF1, OFF2, e2.K)
            # extra dimensions: segment distribution per block, backed off to the
            # more informative block dimension, with structural zeros
            info["extra_p"] = []
            for rx in info["extra"]:
                ex = rx.e2
                xi = rx.row_idx
                s = np.where(xi >= 0, ex.z[np.maximum(xi, 0)], ex.K)       # null key -> level K
                d = self._extra_dist(z1, z2, s, e1.K, e2.K, ex)
                self._register(lambda rng, d=d: d.update(d["redraw"](rng)), now=False)
                fan = rx.fan_exact if getattr(rx, "fan_exact", None) is not None else \
                    np.bincount(xi[xi >= 0], minlength=ex.n).astype(float)
                ax, Dx = dispersion_alpha(fan, ex.z, ex.K, None, thr, min_rows=_setting(self, "facts", "frailty_min_rows", 30))
                d["frailty"] = ax if self._frailty_on(mode, Dx) else np.full(ex.K, np.inf)
                d["obs"] = fan
                info["extra_p"].append(d)
            self._fit_joint_extras(f, info, z1, z2, e1.K, e2.K)
            if info.get("null2"):
                self._post_null_partner(f, info, df, a_idx, groups, parent)
        if parent is None:
            parent = {}
        sub = groups.copy()
        keep = ok | info["null2"]["rows"] if info.get("null2") else ok
        sub[~keep] = -1
        fam = order = None
        if tm.uses_family:
            # contract 1.1: the anchor row of every fitted row, ordered by the time column
            fam = np.where(keep, a_idx, -1).astype(np.int64)
            tcol = T["fact"].get("time_column")
            if tcol:
                order = _order_key(df[tcol])
        tm.fit(groups=sub, parent=parent, rng=rng, per_group_copula=False, family=fam, order=order)
        info["fitted_groups"] = tm.fitted_groups()
        # this fact is a parent of a nested fact: its rows become a fixed entity
        if f in self.fact_key_index:
            self._make_fact_entity(f, df, blk_rows, ok)
        # ---- temporal model
        tc = T["fact"].get("time_column")
        if tc:
            b = T["fact"].get("time_bucket", "month")
            t = pd.to_datetime(df[tc], errors="coerce")
            per = t.dt.to_period({"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}[b])
            lo, hi = per.min(), per.max()
            buckets = pd.period_range(lo, hi, freq=lo.freq)
            # bucket number = ordinal difference (ordinals count periods of this freq)
            bidx = np.where(per.notna().to_numpy(), per.array.asi8 - lo.ordinal, -1).astype(np.int64)
            Bn = len(buckets)
            K = e1.K
            cnt = np.zeros((K, Bn))
            okt = (ok | info["null2"]["rows"] if info.get("null2") else ok) & (bidx >= 0)
            np.add.at(cnt, (e1.z[a_idx[okt]], bidx[okt]), 1)
            glob = cnt.sum(0) / max(cnt.sum(), 1)
            nnull = int(t.isna().sum())
            info["time"] = {"col": tc, "buckets": buckets, "is_dt": T["columns"][tc]["type"] == "datetime",
                            "tmin": t.min(), "tmax": t.max()}

            n_time = len(t)

            def draw_time(rng, ti=info["time"], cnt=cnt, glob=glob, nnull=nnull, n=n_time):
                # theta_k ~ Dirichlet(n_k + 2 * global profile); null rate ~ Beta(1 + nulls, 1 + rest)
                ti["P"] = np.stack([rng.dirichlet(c + glob * 2 + 1e-6) for c in cnt])
                ti["null_rate"] = float(rng.beta(1 + nnull, 1 + n - nnull)) if nnull else 0.0
            self._register(draw_time)

    @staticmethod
    def _truncate_occ(rel):
        """Zero-truncated rates for mandatory participation.  Drawing the pairs of
        an anchor row conditioned on at least one raises its mean from mu to
        mu / (1 - P0), so rates fitted without the truncation over-generate.  Per
        anchor segment k the free rates p[k, l] (0 < p < 1) are scaled by c_k so
        that the truncated mean equals the observed pairs per anchor row:
        sum_rows E[N | N >= 1] = sum_rows n_i, with E[N | N >= 1] = E[N] / P(N >= 1)
        exact for the Poisson-binomial count of a row (method of moments; the
        maximum likelihood estimate in the Poisson limit).  The truncated mean
        increases in c, so the root is found by bisection.  With eligibility
        groups each (segment, group) cell uses its own partner counts."""
        e1, e2 = rel.e1, rel.e2
        n_obs = np.bincount(rel.u, minlength=e1.n).astype(float)
        g1 = getattr(rel, "g1", None)
        if g1 is not None and len(g1) == e1.n:
            G = rel.G
            m2g = np.bincount(e2.z * G + rel.g2, minlength=e2.K * G).reshape(e2.K, G).astype(float)
        else:
            G, g1 = 1, np.zeros(e1.n, np.int64)
            m2g = e2.counts().astype(float).reshape(e2.K, 1)
        cs = np.ones(e1.K)
        for k in range(e1.K):
            rows = e1.z == k
            if not rows.any():
                continue
            w = np.bincount(g1[rows], minlength=G).astype(float)
            target = n_obs[rows].sum()
            p = np.clip(rel.p[k].astype(float), 0, 1)
            free = (p > 0) & (p < 1)
            if not free.any():
                continue

            def tmean(c):
                q = np.where(free, np.minimum(p * c, 1 - 1e-12), p)
                mu = q @ m2g
                lp0 = np.log1p(-np.minimum(q, 1 - 1e-12)) @ m2g
                return float((w * mu / np.maximum(-np.expm1(lp0), 1e-300)).sum())

            lo, hi = 1e-6, (1 - 1e-9) / p[free].max()
            if tmean(hi) <= target:
                c = hi
            elif tmean(lo) >= target:
                c = lo
            else:
                for _ in range(80):
                    mid = np.sqrt(lo * hi)
                    lo, hi = (mid, hi) if tmean(mid) < target else (lo, mid)
                c = np.sqrt(lo * hi)
            rel.p[k] = np.where(free, np.minimum(p * c, 1 - 1e-9), rel.p[k])
            cs[k] = c
        return cs

    def _finalise_occ(self, f, rel, info):
        """Choose the multiplicity grouping by collapsed marginal likelihood and
        draw the generation parameters under the structural priors."""
        e1, e2 = rel.e1, rel.e2
        setting = info.get("mult_setting", "auto")
        E, T_, A, n1, m2, X = rel.stats(e1.z, e2.z, e1.K, e2.K)
        if setting == "none" or X.sum() == 0:
            choice = "none"
        elif setting in ("partner", "anchor", "block"):
            choice = setting
        else:
            sc = {by: multiplicity_marginal(E, X, by, rel.am, rel.bm, self.pi_s) for by in ("partner", "anchor", "block")}
            choice = max(sc, key=sc.get)
            info["multiplicity_scores"] = {k: round(v, 1) for k, v in sc.items()}
        rel.mult_by = choice
        rel.draw_params(self.rng, self.pi_s)
        info["multiplicity"] = choice
        self.log["decisions"].setdefault(f, {})["multiplicity_chosen"] = choice

    def _fallback_dim(self, f, z1, z2, ok):
        """Dimension whose segments explain more of the fact's attributes
        (bias-corrected mutual information, summed over modelled columns)."""
        setting = self.spec["tables"][f]["fact"].get("group_fallback", self.cfg["facts"]["group_fallback"])
        if setting in ("anchor", "partner"):
            return setting
        tm = self.tm[f]
        s1 = s2 = 0.0
        for cd, x in zip(tm.codecs, tm.X):
            if cd.name in tm.aux:
                continue
            xv = x[ok]
            if cd.kind == "continuous":
                r = pd.Series(xv).rank(pct=True).to_numpy()
                lab = np.where(np.isnan(xv), -1, np.minimum((np.nan_to_num(r) * 10).astype(int), 9))
            else:
                lab = xv
            s1 += _bias_corrected_mi(lab, z1)
            s2 += _bias_corrected_mi(lab, z2)
        return "partner" if s2 > s1 else "anchor"

    def _joint_extra_groups(self, f, info):
        """Extra dimension keys of fact f that point at the same parent table (a
        role-playing dimension: payment and receiving currency, origin and
        destination airport, ship-from and ship-to warehouse).  Keys set by an offset
        from another key (ship date = order date + gap) and virtual dimensions are
        left out.  Returns lists of indexes into info["extra"], two or more each."""
        T = self.spec["tables"][f]
        mode = (T.get("fact") or {}).get("joint_links", _setting(self, "facts", "joint_links", "auto"))
        if mode == "off" or len(info.get("extra") or []) < 2:
            return []
        dimcols = info["fks"] if info["nested"] else info["fks"][1:]
        offset = {r["child_key"] for r in self._offset_rels(f)}
        by_parent: dict = {}
        for xj, r in enumerate(dimcols[1:1 + len(info["extra"])]):
            if r.get("virtual") or r["child_key"] in offset:
                continue
            by_parent.setdefault(r["parent"], []).append(xj)
        return [g for g in by_parent.values() if len(g) >= 2]

    def _fit_joint_extras(self, f, info, z1, z2, K1, K2):
        """Role-playing extra keys drawn jointly (Prop. 1870).  Drawn one by one given
        the block, two keys to the same parent are independent given the block, so a
        fact whose two currencies agree on 98.6 % of its rows gets them agreeing on
        sum_c p_c^2 of its rows (29 % for 15 currencies).  Each group of such keys
        (_joint_extra_groups) gets one law over the joint level (s_1, ..., s_m) of
        their segments (rows, for small copied parents with a segment per row) given
        the block, P(s | block), with the sparse-Dirichlet back-off of _extra_dist.
        Privacy: a combination held by fewer than privacy.suppress_small_counts
        source rows is not a level of the joint law; its rows form one "other"
        level at which each link is drawn from its own law given the block,
        reweighted to that link's margin over the "other" rows, so a combination is
        never reproduced from its own count, as a rare level of a single column is
        not (the floor of the rule-linked joints), and each link keeps its margin.
        The joint law is used only when the joint table beats independence by
        facts.joint_links_bf (Bayes factor of a Dirichlet-multinomial
        joint against the product of Dirichlet-multinomial margins; Good 1976, Gunel
        and Dickey 1974) and has at most facts.joint_links_max_levels levels;
        otherwise the keys stay independent given the block, as before."""
        info["extra_joint"] = []
        groups = self._joint_extra_groups(f, info)
        if not groups:
            return
        dec = self.log["decisions"].setdefault(f, {})
        kmin = int((self.cfg.get("privacy") or {}).get("suppress_small_counts", 5))
        max_lv = int(_setting(self, "facts", "joint_links_max_levels", 4096))
        lbf_min = math.log(max(float(_setting(self, "facts", "joint_links_bf", 100.0)), 1.0))
        dimcols = info["fks"] if info["nested"] else info["fks"][1:]
        for g in groups:
            names = [dimcols[1 + xj]["child_key"] for xj in g]
            label = " + ".join(names)
            labs, dims = [], []
            for xj in g:
                ex, xi = info["extra"][xj].e2, info["extra"][xj].row_idx
                sx = np.where(xi >= 0, ex.z[np.maximum(xi, 0)], ex.K)
                labs.append(sx)
                dims.append(ex.K + 1 if (sx == ex.K).any() else ex.K)
            L = int(np.prod(dims, dtype=float)) if np.prod(dims, dtype=float) <= max_lv else None
            if L is None:
                dec[f"joint links {label}"] = (f"independent given the block: {' x '.join(map(str, dims))} joint "
                                               f"levels > facts.joint_links_max_levels {max_lv}")
                continue
            # the joint law is dense in blocks x levels: kept within the budget of the block arrays
            budget = float(self.cfg["segments"].get("copied_budget_cells", 2e7))
            if float(K1) * K2 * (L + 1) > budget:
                dec[f"joint links {label}"] = (f"independent given the block: {K1 * K2} blocks x {L + 1} joint levels "
                                               f"> synthesis.segments.copied_budget_cells {budget:.3g}")
                continue
            s = np.ravel_multi_index(tuple(labs), tuple(dims))
            cnt = np.bincount(s, minlength=L)
            keep = cnt[s] >= kmin
            floored = int((cnt > 0).sum() - (cnt >= kmin).sum())
            # the evidence for dependence is read on every row; the floor only decides which
            # combinations the joint law may reproduce
            lbf = _log_bf_joint(cnt, dims)
            if not keep.any() or lbf < lbf_min:
                dec[f"joint links {label}"] = (f"independent given the block: log Bayes factor of the joint "
                                               f"table {lbf:.1f} < {lbf_min:.1f}")
                continue
            # rows of floored combinations form one more level, "other": a row drawn at it takes each
            # link from its own law given the block, as before, so the margins keep their mass and a
            # rare combination appears only as often as independent links give it
            lab = np.where(keep, s, L)
            d = self._level_dist(z1, z2, lab, K1, K2, L + 1)
            # each link's law at "other" is its law given the block reweighted to the margin of the
            # floored rows (smoothed towards its overall margin with one pseudo-row per level), so a
            # link's margin over all rows stays its source margin
            ratio = []
            for j, sx in enumerate(labs):
                c_all = np.bincount(sx, minlength=dims[j]).astype(float)
                c_oth = np.bincount(sx[~keep], minlength=dims[j]).astype(float)
                p_all = c_all / max(c_all.sum(), 1.0)
                q = (c_oth + dims[j] * p_all) / max(c_oth.sum() + dims[j], 1.0)
                ratio.append(np.where(p_all > 0, q / np.maximum(p_all, 1e-300), 1.0))
            # floored combinations are no levels of the joint law: their coordinates are masked
            # in every draw (the prior keeps a pseudo-count on them)
            d.update({"members": list(g), "dims": list(dims), "other": L, "other_ratio": ratio,
                      "kept": (cnt >= kmin).astype(float)})
            self._register(lambda rng, d=d: d.update(d["redraw"](rng)), now=False)
            info["extra_joint"].append(d)
            dec[f"joint links {label}"] = (
                f"drawn jointly over {int((cnt >= kmin).sum())} observed combinations (log Bayes factor {lbf:.0f}); "
                f"{floored} combinations held by fewer than {kmin} rows ({int((~keep).sum())} rows) drawn as "
                "independent links")

    def _extra_dist(self, z1, z2, s, K1, K2, ex):
        """P(extra-dimension segment | block): sparse Dirichlet with a back-off
        prior towards P(segment | the more informative block dimension).  Level
        ex.K stands for a null key (only present when the source has nulls)."""
        Kx = ex.K + 1 if (s == ex.K).any() else ex.K
        return {**self._level_dist(z1, z2, s, K1, K2, Kx), "null": Kx > ex.K}

    def _level_dist(self, z1, z2, s, K1, K2, Kx):
        """_extra_dist over any labels s in 0..Kx-1 (a segment of one dimension, or
        the joint level of several, _fit_joint_extras)."""
        pi_s, rng = self.pi_s, self.rng
        glob = np.bincount(s, minlength=Kx).astype(float)
        glob = glob / max(glob.sum(), 1)
        mi1, mi2 = _bias_corrected_mi(s, z1), _bias_corrected_mi(s, z2)
        by2 = mi2 > mi1
        coarse_lab, Kc = (z2, K2) if by2 else (z1, K1)
        Cc = np.zeros((Kc, Kx))
        np.add.at(Cc, (coarse_lab, s), 1)
        cnt = np.zeros((K1 * K2, Kx))
        np.add.at(cnt, (z1 * K2 + z2, s), 1)

        def draw(rng):
            Pc = np.stack([sparse_dirichlet_draw(c, glob + 1e-9, pi_s, rng) if c.sum() else glob for c in Cc])
            P = np.zeros_like(cnt)
            for b_ in range(K1 * K2):
                base = Pc[b_ % K2] if by2 else Pc[b_ // K2]
                P[b_] = sparse_dirichlet_draw(cnt[b_], base + 1e-9, pi_s, rng) if cnt[b_].sum() else base
            return {"P": P}
        return {**draw(rng), "backoff": "partner" if by2 else "anchor", "redraw": draw}

    def _count_model(self, f, counts, e, setting=None, key="count_model"):
        """Rows per anchor row: DP posterior of each segment's count distribution
        when it beats Poisson and NB by a decisive Bayes factor (counts.py)."""
        if setting is None:
            setting = self.spec["tables"][f].get("fact", {}).get("count_model", self.cfg["facts"]["count_model"])
        groups = [np.asarray(counts)[e.z == k] for k in range(e.K)]
        dp, det = choose_count_model(groups, setting, a=1.0, bf=self.cfg["facts"].get("count_model_bf", 100.0))
        if det:
            self.log["decisions"].setdefault(f, {})[key + "_evidence"] = det
        if dp:
            self.log["decisions"].setdefault(f, {})[key] = "dp"
        return dp

    def _fit_link_degree(self, f, info, rel):
        """Degree law of each key of a pair (link) fact, e.g. bonds per atom as the
        second atom or actors per movie.  The block model fixes how many rows join
        anchor segment k to partner segment l; within a segment it spreads them
        uniformly (occupancy) or by gamma frailties (Poisson pairs), so a key whose
        rows have near-constant degrees (every atom in about one bond) or heavy-tailed
        ones (actors per movie) is misfitted.  Each side's degrees, grouped by its
        segments, are scored as in counts.py:
          * the DP count law when it beats Poisson and NB by the count-model Bayes
            factor (at sampling time: DP posterior predictive given the total);
          * otherwise NB when it beats Poisson and the side has no frailty of its own
            (occupancy facts, or frailty off): one size r pooled over the segments,
            and i.i.d. NB(r) degrees given their total are Dirichlet-multinomial(r);
          * otherwise the segment law (Poisson degrees are what the block model gives).
        Under auto a side whose links are concentrated on fewer effective rows than
        facts.link_degree_min_rows keeps the segment law (see below).
        The rows are then matched to the block's links uniformly (_link_degrees).
        Sides that already have a degree law (DP counts per anchor), copied or fixed
        rows (their own observed shares), virtual dimensions and eligibility groups
        keep the segment law."""
        T = self.spec["tables"][f]
        setting = T["fact"].get("link_degree", self.cfg["facts"].get("link_degree", "auto"))
        info["link_degree"] = {}
        if setting == "segment" or rel.kind not in ("fact", "occ") or info.get("eligibility") or info.get("vdim"):
            return
        e1, e2 = rel.e1, rel.e2
        occ = rel.kind == "occ"
        sides = []
        if not (info.get("count_dp") or info.get("min_one")):
            obs1 = np.bincount(rel.u, minlength=e1.n) if occ else info["obs1"]
            sides.append(("anchor", e1, obs1, info["fks"][0]["child_key"], info.get("frailty1")))
        r2 = info["fks"][0 if info["nested"] else 1]
        obs2 = np.bincount(rel.v, minlength=e2.n) if occ else info["obs2"]
        sides.append(("partner", e2, obs2, r2["child_key"], info.get("frailty2")))
        dec = self.log["decisions"].setdefault(f, {})
        for side, e, obs, key, frail in sides:
            if getattr(e, "fixed", False) or getattr(e, "copied", False) or not len(obs):
                continue
            obs = np.asarray(obs).round().astype(np.int64)
            if len(obs) >= 2 and obs.min() >= 1 and obs.min() == obs.max():
                # every source row has the same number of links (4 suppliers per part, 80 parts
                # per supplier): a fixed degree, structural at any size, so it is kept exactly
                # rather than drawn from a law fitted to it (_fixed_degree_pairs)
                info["link_degree"][side] = {"law": "fixed", "c": int(obs[0])}
                dec[f"{key} degree_model"] = f"fixed ({int(obs[0])})"
                continue
            groups = [obs[e.z == k] for k in range(e.K)]
            # links concentrated on a few rows of a segment (a handful of products
            # carry most sales): which synthetic rows get them is random under any
            # exchangeable law, so attributes joined through the key would follow a
            # few rows.  Kish's effective number of rows of each segment's links,
            # averaged with the links as weights, must reach link_degree_min_rows.
            L = np.array([t.sum() for t in groups], float)
            ess = np.array([t.sum() ** 2 / max(float((t.astype(float) ** 2).sum()), 1.0) for t in groups])
            ess_w = float((L * ess).sum() / max(L.sum(), 1.0))
            dec[f"{key} degree_effective_rows"] = round(ess_w, 1)
            if setting == "auto" and ess_w < self.cfg["facts"].get("link_degree_min_rows", 50.0):
                continue
            dp, det = choose_count_model(groups, "dp" if setting == "dp" else "auto", a=1.0,
                                         bf=self.cfg["facts"].get("count_model_bf", 100.0))
            if det:
                dec[f"{key} degree_model_evidence"] = det
            if dp:
                info["link_degree"][side] = {"law": "dp", **dp}
                dec[f"{key} degree_model"] = "dp"
                continue
            no_frailty = occ or frail is None or not np.isfinite(frail).any()
            r = nb_size_pooled(groups) if det.get("parametric") == "nb" and no_frailty else np.inf
            if np.isfinite(r):
                info["link_degree"][side] = {"law": "nb", "r": r,
                                             "min": [bool(len(t) and t.min() >= 1) for t in groups]}
                dec[f"{key} degree_model"] = f"nb (size {r:.3g})"
        info["no_loops"] = e1 is e2 and not bool(np.any(rel.u == rel.v))

    def _link_degrees(self, f, info, rel, z1, z2, u, v, blk, elig1=None, elig2=None, unique=False, skip=None):
        """Rows of a pair fact with the DP degree law on its keys (_fit_link_degree).
        The block of every row is kept, so the block totals N_kl and with them the
        scale rule and the attribute groups are those of the block model.  Per side
        and segment k, the R_k rows whose block involves k get degrees d ~ F_k^R_k:
        i.i.d. from the DP posterior predictive F_k of the segment's source degrees,
        conditioned on summing to R_k (pairwise Gibbs, _conditional_counts), over
        the segment's eligible rows.  The R_k stubs (row i repeated d_i times) are
        dealt to the R_k rows in a uniformly random order, which splits each row's
        degree over the blocks by the multivariate hypergeometric law and, with the
        other side dealt independently, matches the stubs of a block uniformly (the
        block configuration model).  Repeated pairs (occupancy facts, whose pairs are
        unique) and self-links (a link table to one parent whose source has none) are
        then removed by swapping partners within the block, which keeps both degree
        sequences and the blocks (_repair_pairs).  skip = (anchor segments, partner
        segments) whose rows keep their draw (segments touching complete blocks)."""
        ld = info.get("link_degree")
        if not ld or not len(u):
            return u, v, blk
        K2 = rel.e2.K
        rng = self.rng
        if skip is None and any(d["law"] == "fixed" and not (s == "anchor" and elig1 is not None)
                                for s, d in ld.items()):
            u, v, blk = self._fixed_degree_pairs(f, ld, rel, z1, z2, u, v, blk, elig1, elig2)
        sides = (("anchor", z1, u, blk // K2, elig1), ("partner", z2, v, blk % K2, elig2))
        out = {}
        for si, ((side, z, idx, seg, mask), (_, other_z, _, other_seg, _)) in enumerate(zip(sides, sides[::-1])):
            dp = ld.get(side)
            out[side] = idx
            if dp is None or dp["law"] == "fixed" or (side == "anchor" and mask is not None):
                continue
            new = idx.copy()
            order = np.argsort(seg, kind="stable")
            ks, starts = np.unique(seg[order], return_index=True)
            members = z if mask is None else np.where(mask, z, -1)
            for k, E in zip(ks.tolist(), np.split(order, starts[1:])):
                if skip is not None and k in skip[si]:
                    continue
                M = np.flatnonzero(members == k)
                if not len(M):
                    continue
                R = len(E)
                if dp["law"] == "nb":
                    # i.i.d. NB(r) given the total: Dirichlet-multinomial(R; r, ..., r);
                    # shifted by one when every source row has a link
                    mn = 1 if k < len(dp["min"]) and dp["min"][k] and R >= len(M) else 0
                    w = rng.gamma(dp["r"], size=len(M))
                    d = mn + rng.multinomial(R - mn * len(M), w / w.sum())
                else:
                    obs = dp["counts"][k] if k < len(dp["counts"]) else np.zeros(0, np.int64)
                    mn = 1 if len(obs) and obs.min() >= 1 and R >= len(M) else 0
                    d = self._conditional_counts(R, len(M), obs, dp["a"], mn=mn, key=("link_degree", f, side, int(k)))
                if unique:
                    d = self._cap_degrees(d, len(np.flatnonzero(np.isin(other_z, np.unique(other_seg[E])))))
                new[E] = np.repeat(M, d)[rng.permutation(R)]
            out[side] = new
        u, v = out["anchor"], out["partner"]
        if unique or info.get("no_loops"):
            pz = z2 if elig2 is None else np.where(elig2, z2, -1)
            u, v, blk, moved, dropped = self._repair_pairs(u, v, blk, len(z2), K2, unique, info.get("no_loops", False),
                                                           tries=int(_setting(self, "repair", "pair_tries", 200)),
                                                           partners=lambda b: np.flatnonzero(pz == b % K2))
            if moved or dropped:
                self.sample_log.setdefault("link_degree_repair", {})[f] = {"moved": moved, "dropped": dropped}
        return u, v, blk

    def _fixed_degree_pairs(self, f, ld, rel, z1, z2, u, v, blk, elig1=None, elig2=None):
        """Rows of a pair fact whose source gives every row of a side the same number of links
        (_fit_link_degree: law fixed, degree c).  The block model draws the rows of each block
        independently, so the totals R_k of an anchor segment are not c times its rows and no
        degree law can make every degree c.  Here each fixed side's degrees are c (a side with
        a law of its own keeps the draw's degrees for now and gets them redrawn by _link_degrees);
        when both sides are fixed and c1 n1 differs from c2 n2 (a scale that does not divide), the
        partner degrees take the difference one link at a time on uniformly chosen rows.  The
        block totals are then the draw's totals fitted by iterative proportional fitting to the
        segment totals the degrees give (only blocks the draw or the model allows), rounded to
        integers that keep both margins, and each segment's stubs (row i repeated d_i times) are
        dealt to its blocks in a uniformly random order, as in _link_degrees: the configuration
        model within the blocks, with the degree sequences exact."""
        rng = self.rng
        K1, K2 = rel.e1.K, rel.e2.K
        n1, n2 = len(z1), len(z2)
        m1 = np.asarray(z1, np.int64) if elig1 is None else np.where(elig1, z1, -1)
        m2 = np.asarray(z2, np.int64) if elig2 is None else np.where(elig2, z2, -1)
        fa = ld.get("anchor", {}).get("law") == "fixed" and elig1 is None
        fp = ld.get("partner", {}).get("law") == "fixed"
        d1 = np.where(m1 >= 0, ld["anchor"]["c"], 0) if fa else np.bincount(u, minlength=n1)
        d2 = np.where(m2 >= 0, ld["partner"]["c"], 0) if fp else np.bincount(v, minlength=n2)
        d1, d2 = d1.astype(np.int64), d2.astype(np.int64)
        if not d1.sum() or not d2.sum():
            return u, v, blk
        # the totals must agree: the side that is not fixed (or the partner) takes the difference
        if fa:
            d2 = self._match_total(d2, int(d1.sum()), m2 >= 0)
        else:
            d1 = self._match_total(d1, int(d2.sum()), m1 >= 0)
        if d1.sum() != d2.sum():
            return u, v, blk
        R = np.bincount(m1[m1 >= 0], weights=d1[m1 >= 0], minlength=K1)
        C = np.bincount(m2[m2 >= 0], weights=d2[m2 >= 0], minlength=K2)
        drawn = np.bincount(blk, minlength=K1 * K2)[:K1 * K2].reshape(K1, K2).astype(float)
        model = getattr(rel, "p", None)
        model = getattr(rel, "eta", None) if model is None else model
        allowed = drawn > 0
        if model is not None and np.shape(model) == (K1, K2):
            allowed |= np.asarray(model) > 0
        for k in np.flatnonzero((R > 0) & ~allowed.any(1)):
            allowed[k] = C > 0
        for l in np.flatnonzero((C > 0) & ~allowed.any(0)):
            allowed[:, l] = R > 0
        X = np.where(allowed, drawn + 1e-3, 0.0)
        for _ in range(500):
            X *= np.divide(R, X.sum(1), out=np.zeros(K1), where=X.sum(1) > 0)[:, None]
            X *= np.divide(C, X.sum(0), out=np.zeros(K2), where=X.sum(0) > 0)[None, :]
            if np.abs(X.sum(1) - R).max(initial=0) < 1e-6:
                break
        N = _round_margins(X, R.astype(np.int64), C.astype(np.int64))
        if (N < 0).any() or (N[~allowed] > 0).any() or not np.array_equal(N.sum(1), R.astype(np.int64)) \
                or not np.array_equal(N.sum(0), C.astype(np.int64)):
            # no integer table with both margins on the allowed blocks: the draw stays (logged)
            self.sample_log.setdefault("fixed_degree", {})[f] = "margins not reachable: degrees as drawn"
            return u, v, blk
        us, vs, bl = [], [], []
        a_chunks = {}
        for k in range(K1):
            rows = np.flatnonzero(m1 == k)
            s = rng.permutation(np.repeat(rows, d1[rows]))
            a_chunks[k] = np.split(s, np.cumsum(N[k])[:-1])
        for l in range(K2):
            rows = np.flatnonzero(m2 == l)
            s = rng.permutation(np.repeat(rows, d2[rows]))
            for k, part in enumerate(np.split(s, np.cumsum(N[:, l])[:-1])):
                if len(part):
                    us.append(a_chunks[k][l])
                    vs.append(part)
                    bl.append(np.full(len(part), k * K2 + l, np.int64))
        if not us:
            return u, v, blk
        self.sample_log.setdefault("fixed_degree", {})[f] = {
            s: ld[s]["c"] for s in ("anchor", "partner") if (fa if s == "anchor" else fp)}
        return np.concatenate(us), np.concatenate(vs), np.concatenate(bl)

    def _match_total(self, d, total, ok):
        """Degrees d brought to the given total one link at a time: links added to, or taken
        from, uniformly chosen eligible rows (taken only from rows that keep at least one)."""
        d = d.copy()
        diff = total - int(d.sum())
        rows = np.flatnonzero(ok)
        while diff and len(rows):
            pool = rows if diff > 0 else rows[d[rows] > 1]
            if not len(pool):
                break
            pick = self.rng.choice(pool, size=min(abs(diff), len(pool)), replace=False)
            d[pick] += 1 if diff > 0 else -1
            diff = total - int(d.sum())
        return d

    def _cap_degrees(self, d, cap):
        """Degrees of unique pairs cannot exceed the partner rows a row can reach:
        the excess over cap is moved to the rows below it, one link at a time with
        probability proportional to their degree plus one (the total is kept)."""
        d = d.copy()
        if cap <= 0 or d.max(initial=0) <= cap or d.sum() > cap * len(d):
            return d
        rng = self.rng
        excess = int(np.maximum(d - cap, 0).sum())
        d = np.minimum(d, cap)
        while excess:
            room = cap - d
            w = (d + 1.0) * (room > 0)
            add = np.minimum(rng.multinomial(excess, w / w.sum()), room)
            d += add
            excess -= int(add.sum())
        return d

    def _repair_pairs(self, u, v, blk, n2, K2, unique, no_loops, tries=200, partners=None):
        """Remove repeated pairs (unique) and self-links (no_loops) by degree-
        preserving swaps.  A bad row i = (a, b) and a good row j = (a', b') become
        (a, b') and (a', b); with j in the same partner segment the partners are
        exchanged, with j in the same anchor segment the anchors are, so each row
        keeps a block that matches its two segments and every degree and block
        total stays as drawn (rows of i's own block qualify both ways).  A swap is
        taken only when both new pairs are new and not self-links, so each accepted
        swap removes one bad row and adds none.  A row that finds no swap in `tries`
        attempts takes a uniformly chosen row of its block's partner segment
        (partners(b); default: the partners in the block) that it does not link to
        yet, which keeps the row and its block but moves one partner link; rows with
        no free partner at all are dropped.  Returns the rows and the numbers of
        moved and dropped rows."""
        rng = self.rng
        u, v, blk = u.copy(), v.copy(), blk.copy()
        key = u.astype(np.int64) * n2 + v
        first = ~pd.Series(key).duplicated().to_numpy()
        bad = np.zeros(len(u), bool)
        if unique:
            bad |= ~first
        if no_loops:
            bad |= u == v
        moved = dropped = 0
        if not bad.any():
            return u, v, blk, moved, dropped

        def pools(lab):
            o = np.argsort(lab, kind="stable")
            ks, st, ct = np.unique(lab[o], return_index=True, return_counts=True)
            return o, st, ct, {k: i for i, k in enumerate(ks.tolist())}
        by_partner, by_anchor = pools(blk % K2), pools(blk // K2)
        present = set(key[first].tolist()) if unique else set()
        ok_row = ~bad
        stuck = []
        for i in rng.permutation(np.flatnonzero(bad)).tolist():
            cands = []
            for o, st, ct, pos in (by_partner, by_anchor):
                p = pos[int(blk[i] % K2 if o is by_partner[0] else blk[i] // K2)]
                cands.append(o[st[p] + rng.integers(ct[p], size=tries // 2)])
            swap_u = np.repeat([False, True], [len(cands[0]), len(cands[1])])
            mix = rng.permutation(len(swap_u))
            done = False
            for j, su in zip(np.concatenate(cands)[mix].tolist(), swap_u[mix].tolist()):
                if not ok_row[j] or j == i:
                    continue
                ui, vi, uj, vj = int(u[i]), int(v[i]), int(u[j]), int(v[j])
                a, b = ui * n2 + vj, uj * n2 + vi
                if no_loops and (ui == vj or uj == vi):
                    continue
                if unique and (a == b or a in present or b in present):
                    continue
                if unique:
                    present.discard(uj * n2 + vj)
                    if first[i]:                       # a self-link that owned its pair
                        present.discard(ui * n2 + vi)
                    present.add(a)
                    present.add(b)
                if su:
                    u[i], u[j] = uj, ui
                else:
                    v[i], v[j] = vj, vi
                ok_row[i] = True
                done = True
                break
            if not done:
                stuck.append(i)
        if stuck:
            members = {}
            drop = np.zeros(len(u), bool)
            for i in stuck:
                bb = int(blk[i])
                if bb not in members:
                    if partners is not None:
                        members[bb] = partners(bb)
                    else:
                        members[bb] = np.unique(v[blk == bb])
                ui = int(u[i])
                cand = members[bb]
                free = next((int(x) for x in cand[rng.permutation(len(cand))].tolist()
                             if not (no_loops and x == ui) and not (unique and ui * n2 + int(x) in present)), None)
                if free is None:
                    drop[i] = True
                    dropped += 1
                    continue
                if unique and first[i]:
                    present.discard(ui * n2 + int(v[i]))
                v[i] = free
                present.add(ui * n2 + free)
                moved += 1
            if drop.any():
                u, v, blk = u[~drop], v[~drop], blk[~drop]
        return u, v, blk, moved, dropped

    def _refine_nested_parent(self, p, f, pe, e2, u, v, cnt, bp, elig=None):
        """Latent segments for the rows of a parent fact, nested in its blocks and
        learned from the child fact's presence pattern (e.g. complete and partial
        filings of the same template).  Second stage of the fit: the parent
        partition is held fixed and the refinement uses the same Gibbs sampler,
        collapsed merge and structural priors, with the blocks as strata."""
        sc = self.cfg["segments"]
        cap = sc["tables"].get(p, sc["default_cap"])
        # each parent row carries one Bernoulli observation per partner row, far more
        # information than an attribute row: segments may be small, and the collapsed
        # merge (exact Bayes factors) decides how many survive
        ns = np.bincount(pe.z, minlength=pe.K)
        caps = np.maximum(1, np.minimum(cap, ns // 2))
        if caps.max() <= 1 or not len(u):
            pe.refined = None
            return pe
        ent = Entity(p, pe.n, None, np.zeros((pe.n, 0)), np.zeros((pe.n, 0), np.int64), [],
                     strata=pe.z, caps=caps)
        grp0 = np.asarray(pe.seg_group)
        rel = OccRel(f, ent, e2, u, v, cnt, table=f, mult_by="block", a=bp, b=bp)
        # hierarchical prior: sub-segment rates are centred on their block's rate
        has = np.bincount(u, minlength=pe.n) > 0
        Eb = np.zeros((pe.K, e2.K))
        np.add.at(Eb, (pe.z[u], e2.z[v]), 1.0)
        if elig is not None:
            rel.set_eligibility(*elig)
            N1g, N2g = rel.elig_counts(pe.z, e2.z, pe.K, e2.K, act=has)
            Tb = N1g @ N2g.T
        else:
            Tb = np.outer(np.bincount(pe.z[has], minlength=pe.K), e2.counts())
        rel.prior_mean = np.clip(np.where(Tb > 0, Eb / np.maximum(Tb, 1), 0.0), 0, 1)
        n_before = len(e2.rels)
        sub_cfg = {**self.cfg, "gibbs": {**self.cfg["gibbs"], "merge": False}}
        RelationalModel({p: ent, e2.name: e2}, [rel], sub_cfg, self.rng).fit()
        del e2.rels[n_before:]
        nmerge = self._merge_within_strata(ent, rel)
        ent.fixed = True
        ent.seg_group = grp0[ent.seg_stratum]
        ent.prior_mean = rel.prior_mean
        # within-block proportions of the refined segments (Dirichlet posterior draw)
        cnts = np.bincount(ent.z, minlength=ent.K).astype(float)
        ent.refined = {"block_of_seg": ent.seg_stratum.copy()}
        self._register(lambda rng, ref=ent.refined, c=cnts: ref.__setitem__("w", rng.dirichlet(c + 0.5)))
        self.log["decisions"].setdefault(f, {})["parent_segments"] = {
            "blocks": int(pe.K), "segments": int(ent.K), "merges": nmerge}
        self.fact_entity[p] = ent
        return ent

    @staticmethod
    def _merge_within_strata(ent, rel):
        """Greedy merge of segments inside each stratum on the collapsed marginal of
        the occupancy relation.  With the block grouping of multiplicities the
        marginal is a sum of per-segment terms, so the gain of merging a and b is
        s(a+b) - s(a) - s(b) and strata can be treated one at a time."""
        a_, b_ = rel.a, rel.b
        E, T, A, n1, m2, X = rel.stats(ent.z, rel.e2.z, ent.K, rel.e2.K)
        am, bm = rel.am, rel.bm
        PA, PB = rel.beta_ab()
        PA, PB = np.broadcast_to(PA, E.shape), np.broadcast_to(PB, E.shape)
        seg_ab = {k: (PA[k], PB[k]) for k in range(ent.K)}   # same prior for segments of a stratum

        def seg_score(E_, A_, n_, X_, ab):
            pa, pb = ab
            if np.ndim(A_):                              # per-group active rows (eligibility)
                T_ = A_ @ m2
                A_ = A_.sum()
            else:
                T_ = A_ * m2
            s_ = gammaln(max(n_, 1)) + betaln(a_ + A_, b_ + n_ - A_) - betaln(a_, b_)
            ok = T_ > 0
            s_ += (betaln(pa[ok] + E_[ok], pb[ok] + T_[ok] - E_[ok]) - betaln(pa[ok], pb[ok])).sum()
            g = E_ > 0
            s_ += (am * np.log(bm) - gammaln(am) + gammaln(am + X_[g]) - (am + X_[g]) * np.log(bm + E_[g])).sum()
            return s_
        if rel.g1 is not None:
            # eligible pairs at risk of a segment: its active rows per group x partners per group
            N1g, N2g = rel.elig_counts(ent.z, rel.e2.z, ent.K, rel.e2.K)
            m2 = N2g.T                                   # G x K2; A_ below is a G-vector
            A = N1g
        segs = {k: [E[k].copy(), A[k], n1[k], X[k].copy()] for k in range(ent.K)}
        score = {k: seg_score(*segs[k], seg_ab[k]) for k in segs}
        label = np.arange(ent.K)
        merges = 0
        for st in np.unique(ent.seg_stratum):
            live = [k for k in range(ent.K) if ent.seg_stratum[k] == st]
            while len(live) > 1:
                best, arg = 0.0, None
                for i, a in enumerate(live):
                    for b in live[i + 1:]:
                        m = [segs[a][0] + segs[b][0], segs[a][1] + segs[b][1], segs[a][2] + segs[b][2],
                             segs[a][3] + segs[b][3]]
                        d = seg_score(*m, seg_ab[a]) - score[a] - score[b]
                        if d > best:
                            best, arg = d, (a, b, m)
                if arg is None:
                    break
                a, b, m = arg
                segs[a], score[a] = m, seg_score(*m, seg_ab[a])
                label[label == b] = a
                live.remove(b)
                merges += 1
        keep = np.unique(label)
        remap = -np.ones(ent.K, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        ent.z = remap[label[ent.z]]
        ent.seg_stratum = ent.seg_stratum[keep]
        ent.K = len(keep)
        return merges

    def _make_fact_entity(self, f, df, blk_rows, ok):
        """Rows of fact f become a fixed entity (segments = their blocks) so that a
        nested fact can use them as its anchor."""
        lab = np.full(len(df), -1)
        lab[ok] = blk_rows
        u, z = np.unique(np.where(lab >= 0, lab, lab.max(initial=0) + 1), return_inverse=True)
        n = len(df)
        pe = Entity(f, n, len(u), np.zeros((n, 0)), np.zeros((n, 0), np.int64), [])
        pe.fixed = True
        pe.z = z.astype(np.int64)
        pe.K = len(u)
        pe.seg_stratum = np.zeros(pe.K, dtype=np.int64)
        # group of a block = the stratum group of its anchor segment (unmatched rows: own group)
        rel = self.fact_info[f].get("rel")
        if rel is not None and hasattr(rel, "e1"):
            K2 = rel.e2.K
            ag = np.asarray(rel.e1.seg_group)
            pe.seg_group = np.array([int(ag[b // K2]) if b // K2 < len(ag) and b >= 0 else -1 for b in u])
        self.fact_entity[f] = pe
        self.fact_block_map = getattr(self, "fact_block_map", {})
        self.fact_block_map[f] = {int(b): i for i, b in enumerate(u)}

    # ------------------------------------------------------------------ constraints
    def _fit_constraints(self, tables):
        """Unique keys and key rules that sampling must satisfy."""
        spec = self.spec
        T = spec["tables"]
        self.cons = {}
        self.rake = {}
        self.late = {t: set(self.aggregated[t]) for t in T}
        for _ in range(len(spec["rules"]) + 1):
            for r in spec["rules"]:
                if r["type"] == "derive":
                    lhs, rhs = split_assignment(r["expr"])
                    if names_in(rhs) & self.late[r["table"]]:
                        self.late[r["table"]].add(lhs)
        for t in T:
            fkcols = {r["child_key"] for r in self.fk[t]}
            # keys over links, and keys over links and modelled attributes (an account
            # number unique per customer): the attributes are drawn before the links,
            # so moving the links conditions on both (keys of attributes only: _finish)
            attrs = set(self.tm[t].out_cols) if t in getattr(self, "tm", {}) else set()
            # a column that stratifies the entity's rows (_attribute_strata: a disposition's type) is set
            # with the row's stratum, before its links, like a modelled attribute
            if getattr(self, "attr_strata", {}).get(t):
                attrs.add(self.attr_strata[t])
            ukeys = [u for u in T[t].get("unique", []) if set(u) & fkcols and set(u) <= fkcols | attrs]
            for u in T[t].get("unique", []):
                if set(u) & fkcols and not set(u) <= fkcols | attrs:
                    self.log["warnings"].append(
                        f"{t}: unique key {list(u)} is not enforced: {sorted(set(u) - fkcols - attrs)} "
                        "is set after the links (a derived, aggregated or generated column)")
            # links fixed by stratification are not moved by the link sampler: a rule that
            # reads only those links and the row's attributes is a rule on the attributes
            fixed = self._fixed_links(t) if T[t]["role"] == "entity" else set()
            krules, arules, scoped_r = [], [], []
            for r in spec["rules"]:
                if r["table"] != t or r["type"] != "check":
                    continue
                if is_scoped(r):
                    # a rule on the first or last row of each group needs the table's final rows
                    # in order: enforced with the late rules, after every table is drawn (Prop. 1911)
                    scoped_r.append(r)
                    continue
                used = names_in(r["expr"])
                if r.get("anchor_link") and T[t]["role"] == "entity":
                    continue                 # satisfied by construction (_choose_anchored), reported below
                links = {u.split(".")[0] for u in used if "." in u} | {u for u in used if u in fkcols}
                (krules if links and not links <= fixed else arules).append(r)
            # rules that read an aggregate (directly or through a derived column) can only be
            # evaluated once the child tables exist; they are applied/reported after the aggregates;
            # the same for a parent's aggregated column read through a link (loan reads
            # account_id.date when account.date = min(date) of the transactions): the
            # aggregates are computed after every table is drawn
            def is_late(r, t=t):
                for u in names_in(r["expr"]):
                    if u in self.late[t]:
                        return True
                    if "." in u:
                        try:
                            _, (pt, pc) = resolve_path(spec, t, u)
                        except (KeyError, ValueError, SpecError):
                            continue
                        if pc in self.late.get(pt, ()):
                            return True
                return False
            late = [r for r in krules + arules if is_late(r)] + scoped_r
            # scoped rules that read no aggregate: enforced even under rules.late: report, which
            # keeps only the aggregate rules report-only
            scoped_plain = [r for r in scoped_r if not is_late(r)]
            krules = [r for r in krules if not is_late(r)]
            arules = [r for r in arules if not is_late(r)]
            self.cons[t] = {"unique": ukeys, "key_rules": krules, "attr_rules": arules, "late_rules": late,
                            "scoped_plain": scoped_plain,
                            "anchor_rules": [r for r in spec["rules"] if r["table"] == t and r.get("anchor_link")
                                             and T[t]["role"] == "entity"]}
            if krules and T[t]["role"] == "entity" and t not in self.copied:
                self._fit_rake(t, krules, tables, max_levels=int(_setting(self, "rules", "rake_max_levels", 50)),
                               max_cells=int(_setting(self, "rules", "rake_max_cells", 2000)))
            for u in T[t].get("unique", []):
                if all(c in tables[t].columns for c in u):
                    d = int(tables[t].duplicated(u).sum())
                    if d:
                        self.log["warnings"].append(f"{t}: the source has {d} duplicate rows on unique key {u}")

    def _fit_rake(self, t, krules, tables, max_levels=50, max_cells=2000):
        """Source distribution of the cells used to calibrate key rules: the joint
        of the categorical columns (at most 50 levels each) that the rules read
        through the links being moved."""
        if not hasattr(self, "rake"):
            self.rake = {}
        df = tables[t]
        res = make_resolver(self.spec, t, df, tables)
        paths, parts = [], []
        for r in krules:
            for p in sorted(names_in(r["expr"])):
                if "." not in p or p in paths:
                    continue
                try:
                    v = pd.Series(np.asarray(res(p), dtype=object))
                except (KeyError, SpecError):
                    continue
                from .profiling import is_dateish
                if v.nunique() > max_levels or v.nunique() < 2 or is_dateish(v):
                    continue
                paths.append(p)
                parts.append(_keystr(v))
        if not paths:
            return
        cells = pd.Series(_tuple_frame(parts))
        counts = cells.value_counts().astype(float)
        if len(counts) > max_cells:
            return
        # the target cell shares: Dirichlet(counts + 1/2) posterior over the observed
        # cells, drawn for each dataset (its mean at fit)
        self.rake[t] = {"paths": paths, "counts": counts, "dist": (counts + 0.5) / (counts + 0.5).sum()}

    def _fit_text_pii(self, tables):
        self.text, self.pii = {}, {}
        tcfg = self.cfg["text"]
        for t, ts in self.spec["tables"].items():
            for c, cs in ts["columns"].items():
                if cs["type"] == "text" and _textgen.is_extended(cs.get("text") or {}):
                    o = cs.get("text") or {}
                    seg = None if _textgen.condition_cols(o) else self._row_segments(t, tables[t])
                    self.text[(t, c)] = _textgen.TextColumn(t, c, o, tcfg).fit(tables[t], seg)
                    self.log["decisions"].setdefault(t, {})[f"{c} text"] = self.text[(t, c)].info
                elif cs["type"] == "text":
                    o = cs.get("text") or {}
                    cond = o.get("condition_on")
                    classes = tables[t][cond].astype(str).tolist() if cond else self._row_segments(t, tables[t])
                    self.text[(t, c)] = TextModel(order=o.get("order", tcfg["order"]),
                                                  min_token_rows=o.get("min_token_rows", tcfg["min_token_rows"]),
                                                  max_copy_ngram=o.get("max_copy_ngram", tcfg["max_copy_ngram"]),
                                                  beta=tcfg["backoff_strength"], max_retries=tcfg["max_retries"],
                                                  whole=bool(o.get("whole_values", False))
                                                  ).fit(tables[t][c].tolist(), classes)
                    self.text[(t, c)].label = _surrogate_label(t, c)
                    if self.text[(t, c)].surrogate:
                        self.log["decisions"].setdefault(t, {})[f"{c} text"] = (
                            f"surrogate labels: only {self.text[(t, c)].word_coverage:.0%} of rows keep a word "
                            "seen in at least min_token_rows rows")
                elif cs["type"] == "pii":
                    self.pii[(t, c)] = PiiGenerator(cs["pii"], tables[t][c].tolist(), label=_surrogate_label(t, c))
                elif cs["type"] == "constant":
                    # one value, held by a share q of the rows (the rest are empty): the
                    # synthetic rows hold it with probability q.  A value held by fewer than
                    # privacy.suppress_small_counts rows is one record's own value (a date a
                    # single post was made community-owned): it is never written out
                    v = tables[t][c].dropna()
                    k = int((self.cfg.get("privacy") or {}).get("suppress_small_counts", 5))
                    # nullable: false (a document value whose presence a tag decides): every row
                    q = len(v) / max(len(tables[t]), 1) if cs.get("nullable", True) else 1.0
                    if 0 < len(v) < k:
                        self.log["decisions"].setdefault(t, {})[f"{c} constant"] = (
                            f"held by {len(v)} rows (< suppress_small_counts {k}): left empty")
                        v = v.iloc[:0]
                    self.pii[(t, c)] = ("const", v.iloc[0] if len(v) else None, q)
                elif cs["type"] == "binary":
                    bo = _binary.column_options(cs, self.cfg)
                    if bo["generator"] != "none" and c in tables[t].columns:
                        k = int((self.cfg.get("privacy") or {}).get("suppress_small_counts", 5))
                        bcol = _binary.BinaryColumn(bo["generator"], bo["mime"], k).fit(tables[t][c])
                        self.pii[(t, c)] = bcol
                        self.log["decisions"].setdefault(t, {})[f"{c} binary"] = bcol.info
                        # null share and cell shares: drawn once per dataset (every partition
                        # uses them), from a stream keyed by the parameter stream's state, so
                        # the other parameter blocks draw as without the column
                        self._register(lambda r, col=bcol, t=t, c=c: col.draw_params(
                            _binary.stream(r, t, c + "\x1fparams"), isinstance(r, MeanRNG)))
                elif cs["type"] == "id" and c != ts.get("primary_key") and c in tables[t].columns:
                    # natural keys and codes ('0101001', 'BK-M68B-38'): new values of the
                    # source's shapes, unique; integers without leading zeros stay 1..n
                    v = tables[t][c].dropna().astype(str)
                    if len(v) and (pd.to_numeric(v, errors="coerce").isna().any() or v.str.match(r"^[+-]?0\d").any()):
                        self.pii[(t, c)] = PiiGenerator({"generator": "pattern"}, v.tolist(), label=_surrogate_label(t, c))

    def _row_segments(self, t, df):
        if t in self.E:
            return [str(x) for x in self.E[t].z]
        info = self.fact_info.get(t)
        if info:
            idx = self._anchor_index(t, df, self._tables_for_fit)
            z = self.fact_entity[info["anchor"]].z if info["nested"] else self.E[info["anchor"]].z
            return [str(z[i]) if i >= 0 else "na" for i in idx]
        return ["0"] * len(df)

    # ================================================================== sample
    def workers(self) -> int:
        """The worker processes of this model's fit and sample (synthesis.workers; relsynth.parallel)."""
        from .parallel import resolve_workers
        return resolve_workers(self.cfg.get("workers", "auto"))

    def keyed_streams(self) -> bool:
        """synthesis.streams is keyed: independent jobs draw from their own streams (and may run in parallel)."""
        return self.cfg.get("streams", "keyed") == "keyed"

    def job_stream(self, *labels) -> np.random.Generator:
        """The random stream of one independent job of the fit, keyed by (seed, 'fit', labels)
        (relsynth.runtime.streams; Prop. 950): the same whichever process runs it and in whatever order."""
        from .runtime.streams import stream
        return stream(int(self.cfg["seed"]), "fit", *labels)

    def _runtime_executor(self, rt: dict) -> dict:
        """The executor section of synthesis.runtime with auto resolved: the partitions in this process with one
        worker or without fork (Windows, macOS: a spawned worker would have to pickle the fitted model, which
        holds local functions), in a pool of forked processes with more; runtime.workers defaults to
        synthesis.workers."""
        from .parallel import _IN_WORKER, _fork_available
        ex = dict(rt)
        workers = int(rt["workers"]) if rt.get("workers") is not None else self.workers()
        if _IN_WORKER:
            # already one of a pool's processes (a shadow fit of a privacy assessment): a daemonic process
            # cannot start a pool of its own, and the partitions give the same rows in this process
            workers = 1
            if ex.get("executor", "auto") == "process":
                ex["executor"] = "local"
        if ex.get("executor", "auto") == "auto":
            ex["executor"] = "process" if workers > 1 and _fork_available() else "local"
        if ex["executor"] == "process":
            ex["workers"] = workers
        return ex

    def sample(self, scale=None, index=None, scenario=None):
        """One synthetic dataset: every parameter drawn once from its posterior
        (or set to its posterior mean) from the dataset's parameter stream, then
        the rows from its data stream.  index numbers the datasets (0, 1, ...);
        without it each call gives the next dataset.  relsynth.runtime runs the
        same steps with the facts split into partitions (sample_partitioned).
        scenario: the name of a scenario of synthesis.scenarios to apply
        (relsynth.scenarios; default synthesis.scenario), or False for none (the
        baseline, also when the spec names a scenario)."""
        if scenario is not None:
            keep = self.cfg.get("scenario")
            self.cfg["scenario"] = None if scenario is False else scenario
            try:
                return self.sample(scale, index)
            finally:
                self.cfg["scenario"] = keep
        rt = self.cfg.get("runtime") or {}
        if rt.get("executor", "auto") != "none":
            from .runtime import sample_partitioned
            return sample_partitioned(self, scale, index, executor=self._runtime_executor(rt),
                                      partition_rows=rt.get("partition_rows") or 1_000_000)[0]
        ctx = self._sample_entities(scale, index)
        out, zs, keys, sc = ctx["out"], ctx["zs"], ctx["keys"], ctx["scale"]
        fact_rows = {}
        for f in self.fact_order:
            say(f"sample: fact {f}")
            out[f], fact_rows[f] = self._sample_fact(f, zs, keys, sc, out, fact_rows)
            out[f] = self._apply_affinity(f, out[f], out)
            out[f] = self._apply_bridge(f, self._finish(f, out[f], None, out))
            if getattr(self, "_scen", None) is not None:
                # marginal maps after the rule redraws of _finish (a partitioned run maps
                # the joined table at the same point, so ranks are the whole table's)
                out[f] = self._scen.map_columns(f, out[f], self, out)
                self._scen.note_fact_rows(f, len(out[f]))
            out[f] = self._apply_fact_sequence(f, out, ctx["index"])
            say(f"sample: fact {f}: {len(out[f]):,} rows")
        return self._sample_end(ctx)

    def _apply_fact_sequence(self, f, out, index):
        """Event times of a sequence fact (tables.<f>.sequence) redrawn over the
        whole table: the sequence model orders each entity's events, so it runs
        after the partitions of a partitioned run are joined."""
        if f not in getattr(self, "seq", {}):
            return out[f]
        from .timeseries.hooks import apply_sequence
        return apply_sequence(self, f, out[f], out, index)

    def _sample_entities(self, scale=None, index=None):
        """The first part of sample(): parameter draw, entities (finished), and the
        state the facts are drawn from ({out, zs, keys, scale, t0, index})."""
        from .posterior import run_streams, RunCache
        t0 = time.time()
        cfg = self.cfg
        pc = cfg.get("posterior", {})
        mode = pc.get("mode", "draw")
        index = self._runs if index is None else index
        self._runs = index + 1
        prng, drng = run_streams(cfg["seed"], pc.get("sample_seed"), index)
        self._stream_base = (int(cfg["seed"] if pc.get("sample_seed") is None else pc["sample_seed"]), int(index))
        self.redraw(mode, prng, index)
        self.rng = rng = drng
        self.run_cache = RunCache(mode)
        self._mode = mode
        self.posterior_log = {"mode": mode, "dataset": index}
        T = self.spec["tables"]
        sc = cfg["scale"] if scale is None else scale
        self._scen = None
        act = scenario_active(cfg)
        if act is not None:
            from .scenarios import Scenario
            self._scen = Scenario(self, *act)
        sc = self._scen.apply_scale(sc, self.plan) if self._scen is not None else self.plan.scale(sc)
        scen = self._scen
        out, zs, keys = {}, {}, {}
        out.update(self.plan.ref_frames)        # reference tables read by keyed lookups
        weights_cache = {}
        self._wcache, self._zs = weights_cache, zs        # for redrawing anchored links in _finish
        self._keys = keys
        self.sample_log = {"rule_violations": {}, "text_rejections": {}, "rows_removed_by_rules": {},
                           "uniqueness": {}, "warnings": []}       # warnings of this dataset only
        self._edge_masks = {}
        self._late_groups = {}            # facts' generator groups for late-rule redraws (this dataset only)
        say("sample: entities")
        for e in self.order:
            ent = self.E[e]
            tree = next((i for i in self.edge_info.values() if i["rel"].kind == "tree" and i["rel"].e1 is ent), None)
            s = sc["tables"].get(e, sc["default"])
            if e in self.copied:
                df = self._copy_rows[e].reset_index(drop=True)
                keys[e] = df[T[e]["primary_key"]].to_numpy()
                zs[e] = ent.z.copy()
                out[e] = df
                continue
            df = None
            if scen is not None and scen.has_tilt(e):
                # a scenario tilts the law of this table's rows (relsynth.scenarios)
                z, df = scen.entity_rows(self, e, int(round(s * ent.n)), rng)
                par = None
            elif tree is not None:
                z, par = self._grow_tree(tree, s)
                # posterior predictive depth profiles for the evaluation, on their own
                # stream: the dataset's rows do not depend on whether it is computed
                ppc, data_rng = [], self.rng
                base = cfg["seed"] if pc.get("sample_seed") is None else pc["sample_seed"]
                self.rng = np.random.default_rng(np.random.SeedSequence([int(base), 7919, int(index), 104729]))
                try:
                    for _ in range(int(_setting(self, "repair", "tree_redraws", 40))):
                        _, p2 = self._grow_tree(tree, s)
                        ppc.append(np.bincount(tree_depth(p2.copy())).tolist())
                finally:
                    self.rng = data_rng
                self.sample_log.setdefault("tree_ppc", {})[tree["spec"]["name"]] = ppc
            elif e in self.grain:
                z, gk = self._sample_grain(e, zs, keys, out)
                par = None
            elif e in self.attr_strata and ent.n // max(self.cfg["segments"]["min_rows_per_segment"], 1) < 2:
                # a tiny entity: its segments' sizes as observed (scaled)
                z = np.repeat(np.arange(ent.K), np.round(s * np.bincount(ent.z, minlength=ent.K)).astype(np.int64))
                z = rng.permutation(z)
                par = None
            else:
                n = int(round(s * ent.n))
                z = allocate(ent.pi / ent.pi.sum(), n, rng)
                par = None
            if df is None:
                df = self.tm[e].sample(z, rng)
            df = self._guard_near_copies(e, df, z, rng)      # must stay before keys and _computed
            pk = T[e]["primary_key"]
            keys[e] = self._make_keys(e, len(z))
            ko = T[e].get("key_order")
            if ko is not None and ko in df.columns and len(z):
                # keys numbered in the order of a column (order numbers follow the order
                # dates): the k-th smallest value gets the k-th key; ties in row order
                from .expr import _days, to_array
                v = to_array(df[ko])
                v = _days(v) if v.dtype == object else v
                rank = np.argsort(np.argsort(np.where(np.isnan(v), np.inf, v), kind="stable"), kind="stable")
                keys[e] = keys[e][rank]
            df.insert(0, pk, keys[e])
            if par is not None:
                tr = tree["spec"]
                df[tr["child_key"]] = pd.array([keys[e][q] if q >= 0 else None for q in par], dtype=object)
            fixed_fk = self._stratum_keys(e, z, out)
            if e in self.attr_strata:
                df[self.attr_strata[e]] = fixed_fk.pop(self.attr_strata[e])
            if e in self.grain:
                fixed_fk.update(gk)
            for r in self.fk[e]:
                if r["child_key"] in self.code_links.get(e, ()) and r["child_key"] not in fixed_fk:
                    # a link to a code list drawn with the row's attributes: its text value is a code row's key.
                    # Its excluded parent levels still hold for participation repair
                    self._edge_masks[r["name"]] = self._inclusion_mask(e, r, len(zs[r["parent"]]), out)
                    df = self._code_link_keys(e, df, out, (r,))
                    continue
                if r["child_key"] in fixed_fk:
                    df[r["child_key"]] = fixed_fk[r["child_key"]]
                    if r.get("anchor") and r["anchor"] in df.columns:
                        # an anchored link fixed by stratification: the segments nest in
                        # the dimension rows, so the anchor is the stratum's own value
                        df[r["anchor"]] = self._anchor_from_key(r, df, out)
                    continue
                info = self.edge_info[r["name"]]
                if r.get("anchor") and r["anchor"] in df.columns:
                    df[r["child_key"]] = self._choose_anchored(info, z, zs[r["parent"]], keys[r["parent"]],
                                                               weights_cache, r, df[r["anchor"]], out[r["parent"]])
                    continue
                mask = self._inclusion_mask(e, r, len(zs[r["parent"]]), out)
                self._edge_masks[r["name"]] = mask
                df[r["child_key"]] = self._choose_parents(info, z, zs[r["parent"]], keys[r["parent"]],
                                                          weights_cache, r["name"], mask=mask)
            zs[e] = z
            self._ixcache = {}          # parents' key indexes, fixed while e's links are moved
            try:
                out[e] = self._constrain_entity(e, df, z, zs, keys, out, weights_cache)
                out[e] = self._apply_affinity(e, out[e], out)
                out[e] = self._apply_participation(e, out[e], out, zs)
            finally:
                self._ixcache = None
            # lookups and derived columns now, so that the rules of later entities can
            # read them through their links (a customer's country from its geography)
            out[e] = self._computed(e, out[e], out, strict=False)
        # finish parents before children: lookups and rules read finished parents, and
        # facts are drawn against finished entities (their rules see every column)
        for t in self.all_order:
            if t in self.E:
                out[t] = self._finish(t, out[t], zs.get(t), out)
                if t in getattr(self, "scd", {}):
                    # columns computed from the version dates (a status, a current flag)
                    out[t] = self._computed(t, self._apply_scd(t, out[t], zs.get(t), out), out)
                if scen is not None:
                    # marginal maps of the finished rows: after the rule redraws and the
                    # SCD recomputation, so no redrawn value escapes the map; derives
                    # follow, violations counted
                    out[t] = scen.map_columns(t, out[t], self, out)
                if self.code_links.get(t):
                    # rule redraws and scenario maps draw a code link as the text level it was modelled
                    # as: back to the code row's key, so the column keeps the parent key's type
                    out[t] = self._code_link_keys(t, out[t], out)
                if t in getattr(self, "seq", {}):
                    from .timeseries.hooks import apply_sequence
                    out[t] = apply_sequence(self, t, out[t], out, index)
                self._renumber_by_order(t, out, keys)
        return {"out": out, "zs": zs, "keys": keys, "scale": sc, "t0": t0, "index": index,
                "prng": prng, "mode": mode}

    # per-dataset state the last sample() keeps on the model: its internal tables (as large as the
    # dataset), the entities' segments and keys, the facts' conditioning values and late-rule groups,
    # the link weight cache and edge masks.  extend (relsynth.timeseries.incremental) reuses the first
    # three when present and samples the dataset again when not; nothing else reads them after sample().
    _SAMPLE_STATE = ("internal_out", "_zs", "_keys", "_given", "_late_groups", "_wcache", "_edge_masks")

    def release_sample_state(self) -> None:
        """Drop what the last sample() kept on the model (_SAMPLE_STATE), so a caller that has
        taken the dataset does not hold a second copy of it (relsynth run casts and writes the
        tables after sampling; the model's references would keep every replaced column alive)."""
        for name in self._SAMPLE_STATE:
            self.__dict__.pop(name, None)

    def _sample_end(self, ctx):
        """The last part of sample(): hidden columns dropped, aggregates, the
        external form of the tables."""
        self.__dict__.pop("_parent_cols", None)
        out, t0 = ctx["out"], ctx["t0"]
        if getattr(self, "_scen", None) is not None:
            self._scen.map_derived(out, self)
        for t in out:
            if t in self.spec["tables"] and _hidden_cols(out[t]):
                out[t] = out[t].drop(columns=_hidden_cols(out[t]))
        say("sample: aggregates")
        self._aggregates(out)
        self._enforce_late(out, ctx)
        if getattr(self, "_scen", None) is not None:
            self.sample_log["scenario"] = self._scen.log()
        self.sample_log["seconds"] = round(time.time() - t0, 2)
        say(f"sample: done in {time.time() - t0:.0f} s")
        self.internal_out = out
        ext = self.plan.to_external(out, self.rng, getattr(self, "_mode", "draw"))
        if self.series_spec:
            from .timeseries.hooks import sample_series
            ext = sample_series(self, ext, ctx["prng"], ctx["index"], ctx["mode"])
        return ext

    def _near_copy_guard(self, e):
        """The near-copy guard of entity e (relsynth.nearcopy), built on first use
        from the fitted source rows; None when the guard does not apply: off, a
        table the evaluation's distance check does not cover (fewer than 50 rows,
        fewer than 3 distance columns, privacy: false), or more than
        privacy.near_copy_max_rows rows."""
        cache = self.__dict__.setdefault("_nc_guards", {})
        if e in cache:
            return cache[e]
        pcfg = self.cfg.get("privacy") or {}
        T = self.spec["tables"]
        real = getattr(self, "_tables_for_fit", {}).get(e)
        g = None
        if pcfg.get("near_copy", "off") != "off" and real is not None and T[e].get("privacy", True) \
                and 50 <= len(real) <= int(pcfg.get("near_copy_max_rows", 20_000)):
            from .nearcopy import NearCopyGuard, guard_columns
            keycols = {(r["child"], c) for r in self.spec["relationships"]
                       for c in (r["child_key"] if r.get("composite") else [r["child_key"]])}
            out_cols = set(self.tm[e].out_cols)
            cols = [c for c in guard_columns(T[e], real, keycols, e) if c in out_cols]
            if len(cols) >= 3:
                g = NearCopyGuard(real, T[e], cols, rho=float(pcfg.get("near_copy_ratio", 1.0)))
        cache[e] = g
        return g

    def _guard_near_copies(self, e, df, z, rng):
        """Redraw, from their own segments, the rows that are near copies of a real
        row (Prop. 1722); rows still near copies after privacy.near_copy_rounds
        rounds are kept and counted in the sample log.  No random number is drawn
        when no row is a near copy, so such tables are unchanged."""
        g = self._near_copy_guard(e)
        if g is None or not len(df):
            return df
        bad = np.flatnonzero(g.near_copies(df))
        first = len(bad)
        rounds = int((self.cfg.get("privacy") or {}).get("near_copy_rounds", 20))
        r = 0
        while len(bad) and r < rounds:
            new = self.tm[e].sample(np.asarray(z)[bad], rng)
            new.index = df.index[bad]
            # column by column, keeping each column's dtype; the guard runs on the
            # attribute frame, before keys, links and computed (hidden) columns exist
            for c in new.columns:
                col = df[c].to_numpy(dtype=object, copy=True)
                col[bad] = new[c].to_numpy(dtype=object)
                try:
                    df[c] = pd.Series(col, index=df.index).astype(df[c].dtype)
                except (TypeError, ValueError):
                    df[c] = col
            still = g.near_copies(df.iloc[bad])
            bad = bad[still]
            r += 1
        if first:
            self.sample_log.setdefault("near_copies", {})[e] = {
                "rows": int(len(df)), "near_copies": first, "redrawn": first - int(len(bad)),
                "kept": int(len(bad)), "rounds": r, "ratio": g.rho}
        return df

    def _stratum_keys(self, e, z, out):
        """Strata are rows of small copied parents and segments are nested in them,
        so a row's stratum columns are determined by its segment (exact by
        construction, no leakage through the smoothed link probabilities)."""
        info = self.strata_info.get(e)
        if not info or not len(z):
            return {}
        ent = self.E[e]
        st = ent.seg_stratum[z]
        res = {}
        if info.get("attr"):
            res[info["attr"]] = np.array([l[0] for l in info["labels"]], dtype=object)[st]
        for pos, col in enumerate(info["by"]):
            r = next(r for r in self.fk[e] if r["child_key"] == col)
            pkeys = out[r["parent"]][self.spec["tables"][r["parent"]]["primary_key"]]
            back = dict(zip(_keystr(pkeys), pkeys.to_numpy(dtype=object)))
            lab = [(l if len(info["by"]) > 1 else (l,))[pos] for l in info["labels"]]
            vals = np.array([back.get(v) for v in lab], dtype=object)
            res[col] = vals[st]
        return res

    def _sample_grain(self, e, zs, keys, out):
        """Rows of a grain entity: occupied pairs of its two key parents from the
        occupancy model, then each row's segment from its conditional given the
        parents' segments, p(z | k, l) ∝ pi_z phi_A[z, k] phi_B[z, l] (Bayes' rule
        under the fitted link model), restricted to segments of the row's stratum."""
        g = self.grain[e]
        rel, ent, rng = g["rel"], self.E[e], self.rng
        ra, rb = g["anchor"], g["partner"]
        za, zb = zs[ra["parent"]], zs[rb["parent"]]
        u, v, _ = self._sample_occ(rel, za, zb)
        logw = np.log(np.maximum(ent.pi, 1e-300))[None, :] \
            + np.log(np.maximum(self.edge_info[ra["name"]]["phi"][:, za[u]].T, 1e-300)) \
            + np.log(np.maximum(self.edge_info[rb["name"]]["phi"][:, zb[v]].T, 1e-300))
        info = self.strata_info.get(e)
        if info:
            row_key = {ra["child_key"]: _keystr(keys[ra["parent"]][u]).to_numpy(dtype=object),
                       rb["child_key"]: _keystr(keys[rb["parent"]][v]).to_numpy(dtype=object)}
            by = info["by"]
            labs = [l if len(by) > 1 else (l,) for l in info["labels"]]
            ok = np.ones((len(u), ent.K), bool)
            for pos, col in enumerate(by):
                if col not in row_key:
                    continue
                seg_val = np.array([labs[s_][pos] for s_ in ent.seg_stratum], dtype=object)
                ok &= row_key[col][:, None] == seg_val[None, :]
            logw = np.where(ok, logw, -np.inf)
            dead = ~ok.any(1)
            if dead.any():          # pair of parents never seen in any stratum: no segment can host it
                keep = ~dead
                u, v, logw = u[keep], v[keep], logw[keep]
                self.sample_log["warnings"].append(f"{e}: {int(dead.sum())} sampled key pairs fall outside every "
                                            "observed stratum and were dropped")
        z = np.argmax(logw + rng.gumbel(size=logw.shape), axis=1) if len(u) else np.zeros(0, np.int64)
        gk = {ra["child_key"]: keys[ra["parent"]][u].astype(object),
              rb["child_key"]: keys[rb["parent"]][v].astype(object)}
        return z, gk

    def _renumber_by_order(self, t, out, keys):
        """Keys in the order of a column (Prop. keyorder) once the rows are final:
        attribute redraws in _finish can move the column after the keys were
        numbered.  The new numbering is a permutation of the same labels, applied to
        the table, its keys array and every link already pointing at it."""
        T = self.spec["tables"][t]
        ko = T.get("key_order")
        df = out[t]
        if ko is None or ko not in df.columns or not len(df) or t in self.copied:
            return
        from .expr import _days, to_array
        v = to_array(df[ko])
        v = _days(v) if v.dtype == object else v
        pk = T["primary_key"]
        cur = keys[t]
        srt = _natural_sort(cur)
        rank = np.argsort(np.argsort(np.where(np.isnan(v), np.inf, v), kind="stable"), kind="stable")
        new = srt[rank]
        if np.array_equal(new, cur):
            return
        m = dict(zip(cur.tolist(), new.tolist()))
        keys[t] = new
        df[pk] = new
        from .spec import path_fks
        for c in out:
            for r in path_fks(self.spec, c):
                if r["parent"] == t and r["child_key"] in out[c].columns:
                    col = out[c][r["child_key"]]
                    out[c][r["child_key"]] = _remap(m, col)
        for i in (self.edge_info or {}).values():
            if i["rel"].kind == "tree" and i["rel"].e1 is self.E.get(t):
                ck = i["spec"]["child_key"]
                if ck in df.columns:
                    df[ck] = _remap(m, df[ck])
        self.sample_log.setdefault("key_order_renumbered", {})[t] = int((new != cur).sum())

    def _make_keys(self, t, n):
        """n new primary-key labels of entity t: 1..n, or prefix + zero-padded number for
        string keys.  Labels the table reserves for its unknown members (copied back after
        sampling, Transform.unknown_external) are skipped, so a generated key never repeats
        a reserved one (Prop. 1910)."""
        # getattr: the science checks call this on bare objects without a plan
        unk = (getattr(getattr(self, "plan", None), "unknown_rows", None) or {}).get(t)
        pk = self.spec["tables"][t].get("primary_key")
        # the unknown rows hold the user's columns: the reserved labels apply when the internal key is the
        # user's key (as in _require); a transformed key is renumbered and mapped back elsewhere
        upk = ((getattr(self, "user_spec", None) or {}).get("tables", {}).get(t) or {}).get("primary_key", pk)
        reserved = set() if unk is None or pk != upk or pk not in unk else set(_keystr(unk[pk]).dropna().tolist())
        m = n + len(reserved)
        src = self.key_index.get(t)
        if src is not None and len(src) and isinstance(src[0], str):
            s0 = str(src[0])
            pre = s0.rstrip("0123456789")
            width = len(s0) - len(pre)
            cand = np.array([f"{pre}{i:0{max(width, 1)}d}" for i in range(1, m + 1)], dtype=object)
        else:
            cand = np.arange(1, m + 1)
        if not reserved:
            return cand
        free = ~_keystr(pd.Series(cand)).isin(reserved).to_numpy()
        return cand[free][:n]

    def _weights(self, alpha_k, z, cache, key, ent=None, obs=None):
        """Degree correction for the rows of a segment, rescaled to sum to the
        segment size: it spreads links unevenly across members without changing the
        segment's expected total (keeps the scale rule exact).  New rows get Gamma
        frailties.  Rows of a copied table are the source rows themselves, so their
        weights are a posterior draw of their own share of the segment's links,
        Dirichlet(observed links + 1/m_k) over the m_k rows of segment k (the degree
        parameters of a degree-corrected block model)."""
        if key is not None and key in cache:
            return cache[key]
        if ent is not None and getattr(ent, "copied", False) and obs is not None and len(obs) == len(z):
            obs = np.asarray(obs, float)
            K = len(alpha_k)
            m = np.bincount(z, minlength=K).astype(float)
            # prior concentration a_k of the row rates in segment k (Gamma(a_k) rates,
            # i.e. Dirichlet(a_k) shares), by the method of moments on the observed
            # counts: var = mean + mean^2 / a.  A posterior draw Gamma(obs + a_k)
            # averaged over data from the model is the prior again, so synthetic
            # counts per row keep the source's dispersion: rows that are alike
            # (orders per day) get near-equal shares instead of their noisy counts,
            # rows that differ (stock only on weekly dates) keep their own.
            mu = np.bincount(z, weights=obs, minlength=K) / np.maximum(m, 1)
            ex2 = np.bincount(z, weights=obs * obs, minlength=K) / np.maximum(m, 1)
            var = (ex2 - mu ** 2) * m / np.maximum(m - 1, 1)
            a = np.where((var > mu * (1 + 1e-9)) & (mu > 0), mu ** 2 / np.maximum(var - mu, 1e-12), 1e6)
            a = np.maximum(a, 1.0 / np.maximum(m, 1.0))
            # posterior mean mode: the Gamma's mean obs + a_k (no draw from the data stream)
            w = obs + a[z] if getattr(self, "_mode", "draw") == "mean" else self.rng.gamma(obs + a[z])
            tot = np.bincount(z, weights=w, minlength=len(alpha_k))
            w = w * (m[z] / np.maximum(tot[z], 1e-300))
            if key is not None:
                cache[key] = w
            return w
        a = alpha_k[z]
        w = np.where(np.isfinite(a), self.rng.gamma(np.where(np.isfinite(a), a, 1.0), 1 / np.where(np.isfinite(a), a, 1.0)), 1.0)
        tot = np.bincount(z, weights=w, minlength=len(alpha_k))
        cnt = np.bincount(z, minlength=len(alpha_k))
        w = w * (cnt[z] / np.maximum(tot[z], 1e-12))
        if key is not None:
            cache[key] = w
        return w

    def _edge_count_model(self, name, fan, p, child):
        """Children per parent row (e.g. every customer has 7 invoices): DP counts
        when they beat Poisson and NB by a decisive Bayes factor; the children of
        each parent segment are then spread by the DP posterior predictive of that
        segment's counts, conditioned on the segment's total."""
        if p.fixed or getattr(p, "copied", False) or not len(fan):
            return None
        return self._count_model(child, fan.astype(np.int64), p, setting=self.cfg["facts"]["count_model"],
                                 key=f"{name} count_model")

    def _conditional_counts(self, R, M, obs, a, sweeps=None, mn=0, key=None, base=None):
        """M counts, i.i.d. from the DP posterior predictive F (Bayesian-bootstrap
        weights on the observed counts plus mass a on Poisson(mean)), conditioned on
        summing to R.  Pairwise Gibbs: a pair's sum is kept and its split is redrawn
        from f(x) f(s - x), which leaves the conditional law invariant; the chain
        starts from the balanced allocation.

        base: counts the members already hold (rows accepted in an earlier round of
        a rejection loop).  The R new rows N are then drawn from the law of the
        totals, prod_j f(base_j + N_j) given sum N = R, so a member's final count
        follows F instead of the sum of two independent draws (Prop. 1782); the
        split of a pair is redrawn from f(b_i + x) f(b_j + s - x)."""
        rng = self.rng
        if sweeps is None:
            sweeps = int(_setting(self, "facts", "dp_count_sweeps", 30))
        if M == 0:
            return np.zeros(0, np.int64)
        n = len(obs)
        lam = obs.mean() if n else R / M
        b = np.zeros(M, np.int64) if base is None else np.asarray(base, np.int64)
        cmax = int(max(R + b.max(initial=0), obs.max(initial=0))) + 1
        x = np.arange(cmax + 1)
        # base measure mn + Poisson(lam - mn) (mn = 1 under mandatory participation)
        lb = max(lam - mn, 1e-12)
        xm = np.maximum(x - mn, 0)
        f = np.where(x >= mn, (a / (n + a)) * np.exp(xm * np.log(lb) - lb - gammaln(xm + 1)), 0.0)
        if n:
            w = self._bb(key if key is not None else ("counts", id(obs)), n, rng)
            np.add.at(f, np.minimum(obs, cmax), (n / (n + a)) * w)
        lf = np.log(np.maximum(f, 1e-300))
        if base is None and M >= 2 and _setting(self, "facts", "dp_count_start", "draw") == "draw":
            N = _start_counts(f, M, R, rng)
        else:
            N = np.full(M, R // M, dtype=np.int64)
            N[rng.permutation(M)[: R - N.sum()]] += 1
        if M < 2:
            return N
        for _ in range(sweeps):
            perm = rng.permutation(M)
            i, j = perm[0:M - 1:2], perm[1:M:2]
            ssum = N[i] + N[j]
            xs = np.arange(ssum.max() + 1)
            L = lf[np.minimum(xs[None, :], cmax)] + lf[np.minimum(np.maximum(ssum[:, None] - xs[None, :], 0), cmax)]
            L = np.where(xs[None, :] <= ssum[:, None], L, -np.inf)
            if base is not None:
                L = (lf[np.minimum(b[i][:, None] + xs[None, :], cmax)]
                     + lf[np.minimum(b[j][:, None] + np.maximum(ssum[:, None] - xs[None, :], 0), cmax)])
                L = np.where(xs[None, :] <= ssum[:, None], L, -np.inf)
            pick = gumbel_argmax(L, rng)
            N[i], N[j] = pick, ssum - pick
        return N

    @staticmethod
    def _member_law(info, w):
        """Within-segment law of a link's parent: by the degree weights w, or uniform
        when the link has a count model (exchangeable counts per member)."""
        return np.ones(len(w)) if info.get("count_dp") else w

    def _assign(self, info, t, rr, mm, wl, pkeys, res, deg=None, obs=None, cell=None):
        """Rows rr linked to members mm of parent segment t: counts from the link's
        count model given their total (the source's dispersion), else i.i.d. by wl.
        deg: rows each parent already holds (by parent position), so the counts are
        drawn as the rest of their totals (_conditional_counts base)."""
        rng = self.rng
        dp = info.get("count_dp")
        if dp and (len(rr) > 1 or (deg is not None and len(rr))):
            key = ("dp", id(dp), int(t))
            if obs is None:
                obs = dp["counts"][t] if t < len(dp["counts"]) else np.zeros(0, np.int64)
            else:
                key = ("dp", id(dp), int(t), "cell", cell)
            cnt = self._conditional_counts(len(rr), len(mm), obs, dp["a"], mn=dp.get("min", 0),
                                           key=key, base=None if deg is None else deg[mm])
            res[rng.permutation(rr)] = pkeys[np.repeat(mm, cnt)]
        else:
            ww = wl[mm] / wl[mm].sum()
            res[rr] = pkeys[mm[rng.choice(len(mm), size=len(rr), p=ww)]]

    def _cell_sampler(self, e, df, z, zs, keys, out, cache, movable, paths):
        """Exact draws of an entity's links under rules, calibrated (Proposition
        rake).  Without unique keys the rows are independent given their segments,
        so the target factorises over rows:
            pi_i(L) ∝ Q_i(L) 1[valid] w(c(L)) prod_j u_j(t_j(L)),
        with c the row's cell (categorical columns the rules read through the
        links) and t_j the segment of link j's parent.  A cell is drawn with
        probability ∝ w(c) prod_j sum_t phi_j[z_i, t] u_j(t) W_j(t, c_j) (W: the
        share of segment t's parents with the cell's value), then for each link a
        parent segment ∝ phi_j[z_i, t] u_j(t) W_j(t, c_j) and a parent among those
        with the value (by the link's count model or degree weights).  The row is
        kept if every rule holds, otherwise redrawn: the kept rows have law exactly
        pi_i.  Cell coordinates must be columns of a direct parent of a movable link
        or values the row already has (a link fixed by stratification, a column of
        the row); returns None otherwise (the Metropolis-Hastings kernel is used).
        draw(rows, cells, w, u) -> (links, cell index, parent segments)."""
        fkmap = {r["child_key"]: r for r in movable}
        by_link, fixed = {}, []
        res0 = self._resolver(e, df, out)
        for i, p in enumerate(paths):
            parts = p.split(".")
            if len(parts) == 2 and parts[0] in fkmap:
                by_link.setdefault(parts[0], []).append((i, parts[1]))
                continue
            if parts[0] in fkmap:
                return None                      # a path through a movable link, two hops away
            try:
                v = res0(p) if "." in p else df[p]
            except (KeyError, SpecError):
                return None
            fixed.append((i, np.asarray(_keystr(pd.Series(np.asarray(v, dtype=object))), dtype=object)))
        sep = "\x1f"

        def J(parts):                            # one string per coordinate tuple (None = null)
            return sep.join("\x00" if x is None else str(x) for x in parts)
        links = []
        for ck, r in fkmap.items():
            info = self.edge_info[r["name"]]
            phi = info["phi"]
            zp = zs[r["parent"]]
            Kp = phi.shape[1]
            w = self._member_law(info, self._weights(info["parent_frailty"], zp, cache, ("edge", r["name"]),
                                                     ent=info["rel"].e2, obs=info.get("obs")))
            if not (w > 0).any():
                w = np.ones(len(zp))
            m = np.bincount(zp, weights=w, minlength=Kp)
            m = np.where(m > 0, m, 1.0)
            par = out[r["parent"]]
            cols = [c for _, c in by_link.get(ck, [])]
            if any(c not in par.columns for c in cols):
                return None
            if cols:
                pv = pd.Series(J(x) for x in zip(*[_keystr(par[c]) for c in cols])).to_numpy(dtype=object)
            else:
                pv = np.full(len(zp), "", dtype=object)          # no coordinate: one level
            levels = pd.unique(pv)
            lix = {v: k for k, v in enumerate(levels)}
            code = np.array([lix[v] for v in pv], dtype=np.int64)
            Wv = np.zeros((Kp, len(levels)))
            np.add.at(Wv, (zp, code), w)
            Wv /= m[:, None]
            lix[J([None] * len(cols)) if cols else "\x00null"] = len(levels)       # a null link
            links.append({"r": r, "info": info, "zp": zp, "w": w, "Kp": Kp, "keys": keys[r["parent"]],
                          "cell_obs": self._cell_count_law(info, r, cols, lix, J) if cols else {},
                          "coords": [i for i, _ in by_link.get(ck, [])], "lix": lix, "Wv": Wv,
                          "members": {(t, v): np.flatnonzero((zp == t) & (code == v))
                                      for t, v in zip(*np.nonzero(Wv > 0))}})
        rng = self.rng

        def coord(L, c):
            if not L["coords"]:
                return 0
            tup = c if isinstance(c, tuple) else (c,)
            return L["lix"].get(J(tup[i] for i in L["coords"]), -1)

        for L in links:
            # the link's overall mixture over parent segments: the fallback for rows whose
            # own segment gives every valid state zero weight
            phi = L["info"]["phi"]
            L["phi_mix"] = (np.bincount(z, minlength=phi.shape[0]).astype(float) @ phi) / max(len(z), 1)

        def draw(rows, cells, wcell, useg, mix=False, deg=None):
            zc = np.zeros(len(rows), int) if mix else z[rows]
            Kc = 1 if mix else (int(zc.max()) + 1 if len(zc) else 0)
            R = np.tile(np.array([wcell.get(c, 1.0) for c in cells], float), (Kc, 1))
            for L in links:
                pn = L["info"]["p_null"][:Kc] if not mix else np.array([float(L["info"]["p_null"][z].mean())])
                u = useg.get(L["r"]["name"], np.ones(L["Kp"]))
                ph = L["phi_mix"][None, :] if mix else L["info"]["phi"][:Kc]
                M = (1 - pn)[:, None] * (ph @ (u[:, None] * L["Wv"]))
                M = np.concatenate([M, pn[:, None]], axis=1)
                cc = np.array([coord(L, c) for c in cells])
                R *= np.where(cc[None, :] >= 0, M[:, np.maximum(cc, 0)], 0.0)
            pick = np.full(len(rows), -1)
            if fixed:
                # coordinates the row already has: only the cells that agree with them
                fv = [J(x) for x in zip(*[f[rows] for _, f in fixed])]
                cfv = np.array([J((c if isinstance(c, tuple) else (c,))[i] for i, _ in fixed) for c in cells],
                               dtype=object)
                groups = pd.Series(np.arange(len(rows))).groupby([zc, fv]).indices.items()
            else:
                groups = ((k, np.flatnonzero(zc == k)) for k in np.unique(zc))
            for key, ii in groups:
                k = key[0] if isinstance(key, tuple) else key
                pk = R[k] * (cfv == key[1]) if fixed else R[k]
                if pk.sum() > 0:
                    pick[ii] = rng.choice(len(cells), size=len(ii), p=pk / pk.sum())
            prop, segs = {}, {}
            for L in links:
                r, info = L["r"], L["info"]
                u = useg.get(r["name"], np.ones(L["Kp"]))
                res = np.full(len(rows), None, dtype=object)
                if len(cells) == 1 or not L["coords"]:
                    cv = np.where(pick >= 0, coord(L, cells[0]) if len(cells) == 1 or not L["coords"] else -1, -1)
                    if not L["coords"]:
                        # one level, but a null link when the link's model draws one
                        pnr = info["p_null"][z[rows]]
                        cv = np.where(rng.random(len(rows)) < pnr, L["Wv"].shape[1], 0)
                        cv[pick < 0] = -1
                else:
                    cv = np.full(len(rows), -1)
                    for ci in np.unique(pick[pick >= 0]):
                        cv[pick == ci] = coord(L, cells[ci])
                tt = np.full(len(rows), -1)
                for v in np.unique(cv[cv >= 0]):
                    if v == L["Wv"].shape[1]:
                        continue                                      # a null link
                    for k in np.unique(zc[cv == v]):
                        rr = np.flatnonzero((cv == v) & (zc == k))
                        pt = (L["phi_mix"] if mix else info["phi"][k]) * u * L["Wv"][:, v]
                        if pt.sum() > 0:
                            tt[rr] = rng.choice(L["Kp"], size=len(rr), p=pt / pt.sum())
                ok_t = np.flatnonzero(tt >= 0)
                for (t, v), rr in pd.Series(np.arange(len(ok_t))).groupby([tt[ok_t], cv[ok_t]]).indices.items():
                    self._assign(info, t, ok_t[rr], L["members"][(t, v)], L["w"], L["keys"], res,
                                 deg=None if deg is None else deg.get(r["name"]),
                                 obs=L["cell_obs"].get((int(t), int(v))), cell=int(v))
                prop[r["child_key"]] = res
                segs[r["name"]] = tt
            return prop, pick, segs
        draw.links = links
        return draw

    def _cell_count_law(self, info, r, cols, lix, J):
        """The observed counts of a count-model link within each cell of its parent
        segments: {(segment, level of cols): counts of the real parent rows of that
        segment with that level}, for cells of at least facts.frailty_min_rows rows.
        The cell sampler draws a cell's rows given their total from the cell's own
        count law: the segment's law conditioned on a total far from its mean (a
        country whose customers order less) tilts it and adds zeros (Prop. 1782)."""
        dp, fan = info.get("count_dp"), info.get("obs")
        real = (getattr(self, "_tables_for_fit", None) or {}).get(r["parent"])
        ent = info["rel"].e2 if "rel" in info else None
        if not dp or fan is None or real is None or ent is None or any(c not in real.columns for c in cols) \
                or len(real) != len(fan) or len(ent.z) != len(fan):
            return {}
        code = np.array([lix.get(J(x), -1) for x in zip(*[_keystr(real[c]) for c in cols])])
        zr = np.asarray(ent.z)
        mn = int(_setting(self, "facts", "frailty_min_rows", 30))
        out = {}
        for (t, v), ii in pd.Series(np.arange(len(fan))).groupby([zr, code]).indices.items():
            if v >= 0 and len(ii) >= mn:
                out[(int(t), int(v))] = np.asarray(fan, dtype=np.int64)[ii]
        return out

    def _anchor_from_key(self, r, df, out):
        """The anchor column read from the dimension row each link points to."""
        par = out[r["parent"]]
        pk = self.spec["tables"][r["parent"]]["primary_key"]
        pos = _keystr(par[pk])
        mp = dict(zip(pos, par[r["anchor"]].to_numpy(dtype=object)))
        cur = df[r["anchor"]].to_numpy(dtype=object)
        new = np.array([mp.get(k, c) for k, c in zip(_keystr(df[r["child_key"]]), cur)], dtype=object)
        return new

    def _choose_anchored(self, info, zc, zp, pkeys, cache, r, avals, parent):
        """Link of an anchored dimension (the geography code of a customer whose
        country is modelled), drawn exactly from the link model restricted to the
        dimension rows with the row's anchor value:
            P(p | row) ∝ phi[z, t(p)] * w(p) / m_t(p) * 1[parent anchor = row anchor],
        sampled as a segment t ∝ phi[z, t] * W_t(a) (the valid share of segment t)
        and then a valid member of t ∝ w.  When the row's segment gives no valid
        row any weight, the segment is drawn from the link's overall mixture (the
        source law of the code within the anchor value); the count is logged."""
        rng = self.rng
        phi = info["phi"]
        Kp = phi.shape[1]
        w = self._member_law(info, self._weights(info["parent_frailty"], zp, cache, ("edge", r["name"]),
                                                 ent=info["rel"].e2, obs=info.get("obs")))
        if not (w > 0).any():
            w = np.ones(len(zp))
        m = np.bincount(zp, weights=w, minlength=Kp)
        m = np.where(m > 0, m, 1.0)
        # a null anchor is a value of its own: dimension rows without a state (cities of
        # countries that have none) are drawn for rows whose modelled state is null
        pa = _keystr(parent[r["anchor"]]).fillna(_NULL_KEY)
        ra = _keystr(pd.Series(np.asarray(avals, dtype=object))).fillna(_NULL_KEY)
        res = np.full(len(zc), None, dtype=object)
        isnull = rng.random(len(zc)) < info["p_null"][zc]
        mix = np.bincount(zc, minlength=phi.shape[0]).astype(float) @ phi
        fallback = unmatched = 0
        pa_idx = pd.Series(np.arange(len(pa))).groupby(pa).indices
        for a, rows in pd.Series(np.arange(len(zc))).groupby(ra).indices.items():
            rows = rows[~isnull[rows]]
            valid = pa_idx.get(a)
            if valid is None or not len(rows):
                unmatched += 0 if valid is not None else len(rows)
                continue
            wl = w if w[valid].sum() > 0 else np.ones(len(zp))
            wv = np.bincount(zp[valid], weights=wl[valid], minlength=Kp) / m
            members = [valid[zp[valid] == t] for t in range(Kp)]
            tt = np.full(len(rows), -1)
            for k in np.unique(zc[rows]):
                ii = np.flatnonzero(zc[rows] == k)
                pk = phi[k] * wv
                if pk.sum() <= 0:
                    pk = mix * wv
                    fallback += len(ii)
                if pk.sum() <= 0:
                    pk = (wv > 0).astype(float)
                tt[ii] = rng.choice(Kp, size=len(ii), p=pk / pk.sum())
            for t in np.unique(tt):
                self._assign(info, t, rows[tt == t], members[t], wl, pkeys, res)
        self.sample_log.setdefault("anchored_links", {})[r["name"]] = {"fallback_rows": int(fallback),
                                                                       "rows_without_valid_parent": int(unmatched)}
        return res

    def _choose_parents(self, info, zc, zp, pkeys, cache, name, mask=None):
        rng = self.rng
        phi = info["phi"]
        Kp = phi.shape[1]
        w = self._weights(info["parent_frailty"], zp, cache, ("edge", name), ent=info["rel"].e2, obs=info.get("obs"))
        if getattr(self, "_scen", None) is not None and not cache.get(("tempered", name)):
            # a scenario's degree tempering, once: weights written back to the cache
            # below are already tempered (later proposals reuse them)
            w = self._scen.temper(info["spec"]["child"], info["spec"]["child_key"], w, zp, Kp)
        if mask is None:
            mask = getattr(self, "_edge_masks", {}).get(name)
            mask = mask if mask is not None and len(mask) == len(zp) else None
        if mask is not None and not mask.all():
            w = self._renormalise(w * mask, zp, Kp)
            cache[("edge", name)] = w
            if getattr(self, "_scen", None) is not None:
                cache[("tempered", name)] = True
        members = [np.flatnonzero(zp == t) for t in range(Kp)]
        if mask is not None and not mask.all():
            members = [m[w[m] > 0] for m in members]
        avail = np.array([len(m) > 0 for m in members])
        res = np.empty(len(zc), dtype=object)
        if not avail.any():
            # no parent row to point at (a parent scaled to no rows): the links are null
            if len(zc):
                self.sample_log["warnings"].append(f"{name}: the parent has no rows; {len(zc)} links left null")
            return res
        isnull = rng.random(len(zc)) < info["p_null"][zc]
        dp = info.get("count_dp")
        # mandatory participation: every parent row needs mn children, so parent
        # segment t needs need_t = mn * M_t rows
        mn = int(dp.get("min", 0)) if dp else (1 if info.get("min_one") else 0)
        need = mn * np.array([len(m) for m in members])
        seg_p = {}
        for k in np.unique(zc):
            pk = phi[k] * avail
            if pk.sum() == 0:
                pk = avail.astype(float)
            seg_p[k] = pk / pk.sum()

        def draw_segments():
            so = np.full(len(zc), -1)
            for k in seg_p:
                rows = np.flatnonzero((zc == k) & ~isnull)
                so[rows] = rng.choice(Kp, size=len(rows), p=seg_p[k])
            return so
        seg_of = draw_segments()
        if mn and need.sum() <= int((~isnull).sum()):
            # the rows' segments conditioned on covering every parent: rejection
            # (exact: a draw is kept only when N_t >= need_t for all t), then, if the
            # constraint is still unmet, the fewest moves that meet it
            for _ in range(self.cfg["rules"].get("max_rejection_rounds", 25)):
                if (np.bincount(seg_of[seg_of >= 0], minlength=Kp) >= need).all():
                    break
                seg_of = draw_segments()
            seg_of = _cover_segments(seg_of, zc, need, phi, rng)
        if dp and _setting(self, "facts", "segment_totals", "auto") == "auto":
            seg_of = _balance_totals(seg_of, zc, seg_p, [len(m) for m in members], dp, need, rng,
                                     sweeps=int(_setting(self, "facts", "segment_total_sweeps", 4)))
        for t in np.unique(seg_of[seg_of >= 0]):
            rr = np.flatnonzero(seg_of == t)
            m = members[t]
            if dp and len(rr) == 1:
                # one row: the counts are exchangeable, so its parent is uniform over the members
                res[rr] = pkeys[m[rng.integers(len(m))]]
            elif dp:
                obs = dp["counts"][t] if t < len(dp["counts"]) else np.zeros(0, np.int64)
                cnt = self._conditional_counts(len(rr), len(m), obs, dp["a"], mn=dp.get("min", 0),
                                               key=("dp", id(dp), int(t)))
                res[rng.permutation(rr)] = pkeys[np.repeat(m, cnt)]
            elif info.get("min_one"):
                # one child for every parent first (as many as the rows allow), the
                # rest by the usual weights: the shifted count model N = 1 + M
                rr = rng.permutation(rr)
                k1 = min(len(rr), len(m))
                first = rng.permutation(m)[:k1]
                res[rr[:k1]] = pkeys[first]
                if len(rr) > k1:
                    ww = w[m] / w[m].sum()
                    res[rr[k1:]] = pkeys[m[rng.choice(len(m), size=len(rr) - k1, p=ww)]]
            else:
                ww = w[m] / w[m].sum()
                res[rr] = pkeys[m[rng.choice(len(m), size=len(rr), p=ww)]]
        res[isnull] = None
        return res

    # ---- uniqueness and key rules on entities: exact conditioning by MH
    def _constrain_entity(self, e, df, z, zs, keys, out, cache):
        """Condition the foreign keys of entity e on its unique keys and key rules.
        Given segments, the rows' FK draws are independent (product measure Q);
        the target is Q restricted to valid assignments.  An independence proposal
        from each row's own factor Q_i, accepted iff the new state is valid, is a
        Metropolis-Hastings kernel for that target (the acceptance ratio is 1 on
        valid states).  The repair phase reaches a valid state; each later sweep
        leaves the conditional law invariant.  Proposals move one link at a time
        and then all links together (a cycle of MH kernels with the same target).

        Calibration (raking): conditioning Q on rules over two links (the store's
        country is the customer's) shifts the links' margins when Q does not
        already respect the rule.  The target is tilted to Q * w(c) restricted to
        valid states, where c is the row's cell of the categorical columns the
        rules read through the links (customer country x store country), and w is
        updated by iterative proportional fitting, w <- w * P_source(c) / P_syn(c),
        so the synthetic cells match the source's: the I-projection of the
        restricted law onto that margin (Csiszar 1975).  Moves are accepted with
        probability min(1, w(new) / w(old)) on valid states."""
        cons = self.cons.get(e, {})
        ukeys, krules = cons.get("unique", []), cons.get("key_rules", [])
        orels = self._offset_rels(e)
        if (not ukeys and not krules and not orels) or not len(df):
            return df
        t0 = time.time()
        strat = self._fixed_links(e)
        need = {c for u in ukeys for c in u} | {r["offset_from"] for r in orels}
        for r in krules:
            for p in names_in(r["expr"]):
                if "." in p:
                    need.add(p.split(".")[0])
                elif p in {x["child_key"] for x in self.fk[e]}:
                    need.add(p)
        strat |= set(self.grain.get(e, {}).get("cols", []))       # fixed by construction
        strat |= {r["child_key"] for r in self.fk[e] if r.get("anchor")}   # drawn valid (_choose_anchored)
        movable = [r for r in self.fk[e] if r["child_key"] in need and r["child_key"] not in strat]
        if not movable:
            return df
        rng = self.rng
        sweeps = self.cfg["uniqueness"]["mh_sweeps"]
        for r in movable:
            df[r["child_key"]] = df[r["child_key"]].astype(object)
        blocks = [[r] for r in movable] + ([movable] if len(movable) > 1 else [])
        rake = self.rake.get(e) if krules else None
        rake_paths = rake["paths"] if rake else None

        def propose(rows, block):
            return {r["child_key"]: self._choose_parents(self.edge_info[r["name"]], z[rows], zs[r["parent"]],
                                                         keys[r["parent"]], cache, r["name"]) for r in block}

        def rule_ok(sub):
            res = self._offset_valid(e, sub, out) if orels else np.ones(len(sub), bool)
            if krules:
                sub = self._computed(e, sub.copy(), out, strict=False)
            for r in krules:
                res &= check_mask(sub, r["expr"], self._resolver(e, sub, out))
            return res, sub

        def cells_of(sub):
            res_ = self._resolver(e, sub, out)
            parts = [_keystr(pd.Series(np.asarray(res_(p) if "." in p else sub[p], dtype=object)))
                     for p in rake["paths"]]
            return _tuple_frame(parts)

        # the unique-key columns as object arrays (row access without pandas
        # indexing), kept equal to df: try_move writes accepted moves to both
        ucols = sorted({c for u in ukeys for c in u})
        karr = {c: df[c].to_numpy(dtype=object, copy=True) for c in ucols}

        def key_of(i, u):
            return tuple(karr[c][i] for c in u) if len(u) > 1 else karr[u[0]][i]

        valid, sub0 = rule_ok(df)
        cell = cells_of(sub0) if rake else None
        w = {}
        used = [dict() for _ in ukeys]
        # mandatory participation (every parent row has mn children, drawn so by
        # _choose_parents) is one more constraint of the target: a move is valid
        # only when it leaves its old parent with mn children or more
        mand = {}
        for r in movable:
            dp = self.edge_info[r["name"]].get("count_dp")
            mn = int(dp.get("min", 0)) if dp else (1 if self.edge_info[r["name"]].get("min_one") else 0)
            if mn:
                vals = df[r["child_key"]].to_numpy(dtype=object)
                deg = {}
                for v in vals:
                    if not _is_null(v):
                        deg[v] = deg.get(v, 0) + 1
                mand[r["child_key"]] = (mn, deg, vals.copy())
        for i in range(len(df)):
            if not valid[i]:
                continue
            ks = [key_of(i, u) for u in ukeys]
            if any(not _has_null(k) and k in used[ui] for ui, k in enumerate(ks)):
                valid[i] = False
                continue
            for ui, k in enumerate(ks):
                if not _has_null(k):
                    used[ui][k] = i

        def try_move(rows, prop, tilt):
            sub = df.iloc[rows].copy()
            for c, v in prop.items():
                sub[c] = v
            okr, subc = rule_ok(sub)
            cnew = cells_of(subc) if rake else None
            if tilt and w:
                ratio = np.array([w.get(a, 1.0) / w.get(b, 1.0) for a, b in zip(cnew, cell[rows])])
                okr = okr & (rng.random(len(rows)) < ratio)
            if not ukeys and not mand:
                # no unique keys or counts to keep track of: accept all valid moves at once
                acc = np.flatnonzero(okr)
                if len(acc):
                    ri = np.asarray(rows)[acc]
                    for c in prop:
                        col = df[c].to_numpy(dtype=object).copy()
                        col[ri] = sub[c].to_numpy(dtype=object)[acc]
                        df[c] = col
                    valid[ri] = True
                    if rake:
                        cell[ri] = cnew[acc]
                return
            sv = {c: sub[c].to_numpy(dtype=object) for c in set(ucols) | set(prop)}
            acc = []
            for j, i in enumerate(rows):
                if not okr[j]:
                    continue
                newk = [tuple(sv[c][j] for c in u) if len(u) > 1 else sv[u[0]][j] for u in ukeys]
                if any(not _has_null(nk) and used[ui].get(nk, i) != i for ui, nk in enumerate(newk)):
                    continue
                if any(c in mand and not _is_null(mand[c][2][i]) and mand[c][2][i] != sv[c][j]
                       and mand[c][1][mand[c][2][i]] <= mand[c][0] for c in prop):
                    continue
                for c in prop:
                    if c in mand and mand[c][2][i] != sv[c][j]:
                        mn_, deg_, cur_ = mand[c]
                        if not _is_null(cur_[i]):
                            deg_[cur_[i]] -= 1
                        if not _is_null(sv[c][j]):
                            deg_[sv[c][j]] = deg_.get(sv[c][j], 0) + 1
                        cur_[i] = sv[c][j]
                for ui, u in enumerate(ukeys):
                    oldk = key_of(i, u)
                    if used[ui].get(oldk) == i:
                        del used[ui][oldk]
                    if not _has_null(newk[ui]):
                        used[ui][newk[ui]] = i
                for c in ucols:
                    karr[c][i] = sv[c][j]
                acc.append(j)
                valid[i] = True
                if rake:
                    cell[i] = cnew[j]
            if acc:
                acc = np.asarray(acc)
                ri = np.asarray(rows)[acc]
                for c in prop:
                    col = df[c].to_numpy(dtype=object, copy=True)
                    col[ri] = sv[c][acc]
                    try:
                        df[c] = pd.Series(col, index=df.index).astype(df[c].dtype)
                    except (TypeError, ValueError):
                        df[c] = col

        exact = self._cell_sampler(e, df, z, zs, keys, out, cache, movable, rake["paths"] if rake else []) \
            if krules and not ukeys else None
        if exact is not None:
            # exact draws (rows are independent without unique keys), calibrated by
            # iterative proportional fitting of the cell weights w to the source's
            # cells.  The parent-segment weights u_j stay 1: calibrating them to the
            # link model's own segment margins as well (a second set of margins)
            # oscillated on Contoso, where the rules make those margins unattainable
            # together with the cells; their distance is logged instead
            src = rake["dist"] if rake else pd.Series([1.0], index=["*"])
            cells = list(src.index)
            wc, useg = {}, {}
            cell = np.array([None] * len(df), dtype=object)
            segarr = {L["r"]["name"]: np.full(len(df), -1) for L in exact.links}
            tgt = {}
            for L in exact.links:
                pn = L["info"]["p_null"][z]
                tg = ((1 - pn)[:, None] * L["info"]["phi"][z]).sum(axis=0)
                tgt[L["r"]["name"]] = tg / max(tg.sum(), 1e-300)

            mixed = [0]
            # links with a count model: rows redrawn after a rejection join the counts
            # their parents already hold from accepted rows (Prop. 1782)
            dplinks = [L for L in exact.links if L["info"].get("count_dp")]
            pix = {L["r"]["name"]: pd.Index(L["keys"]) for L in dplinks}

            def held(pending):
                if not dplinks or len(pending) == len(df):
                    return None
                keep = np.ones(len(df), bool)
                keep[pending] = False
                out_ = {}
                for L in dplinks:
                    pos = pix[L["r"]["name"]].get_indexer(df[L["r"]["child_key"]].to_numpy(dtype=object)[keep])
                    out_[L["r"]["name"]] = np.bincount(pos[pos >= 0], minlength=len(L["keys"]))
                return out_

            def draw_all():
                pending = np.arange(len(df))
                mixed[0] = 0
                for it in range(int(_setting(self, "repair", "constraint_rounds", 200))):
                    if not len(pending):
                        break
                    if it == 100:
                        mixed[0] += len(pending)
                    prop, pick, segs = exact(pending, cells, wc, useg, mix=it >= 100, deg=held(pending))
                    sub = df.iloc[pending].copy()
                    for c, v in prop.items():
                        sub[c] = v
                    okr, _ = rule_ok(sub)
                    okr &= pick >= 0
                    acc = np.flatnonzero(okr)
                    ri = pending[acc]
                    for c in prop:
                        col = df[c].to_numpy(dtype=object).copy()
                        col[ri] = sub[c].to_numpy(dtype=object)[acc]
                        df[c] = col
                    for nm, tt in segs.items():
                        segarr[nm][ri] = tt[acc]
                    valid[ri] = True
                    cell[ri] = np.array([cells[k] for k in pick[acc]] + [None], dtype=object)[:-1]
                    pending = pending[~okr]
                return len(pending)

            def seg_tvd():
                out_ = {}
                for nm, tg in tgt.items():
                    sa = segarr[nm][valid & (segarr[nm] >= 0)]
                    sh = np.bincount(sa, minlength=len(tg)) / max(len(sa), 1)
                    out_[nm] = (sh, round(float(0.5 * np.abs(sh - tg).sum()), 4))
                return out_
            tries_left = draw_all()
            seg0 = {nm: v[1] for nm, v in seg_tvd().items()}
            for _ in range(int(self.cfg["uniqueness"].get("rake_rounds", 3)) + 2):
                ok = valid & np.array([c is not None for c in cell])
                syn = pd.Series(cell[ok]).value_counts(normalize=True) if ok.any() else pd.Series(dtype=float)
                eps = 0.5 / max(ok.sum(), 1)
                for c_ in cells:
                    wc[c_] = float(np.clip(wc.get(c_, 1.0) * (src[c_] + eps) / (syn.get(c_, 0.0) + eps), 1e-4, 1e4))
                tries_left = draw_all()
            sweeps = 0
            rake = None                       # calibrated already; the MH sweeps are not needed
            syn = pd.Series(cell[valid & np.array([c is not None for c in cell])]).value_counts(normalize=True)
            ix = syn.index.union(src.index)
            exact_log = {"method": "exact draws per row", "paths": rake_paths or [], "cells": len(src),
                         "rows_redrawn_by_mh": int(tries_left),
                         "rows_from_the_links_overall_mixture": int(mixed[0]),
                         "tvd_after": round(float(0.5 * (syn.reindex(ix, fill_value=0)
                                                          - src.reindex(ix, fill_value=0)).abs().sum()), 4),
                         "parent_segments_tvd_before": seg0,
                         "parent_segments_tvd_after": {nm: v[1] for nm, v in seg_tvd().items()}}
        else:
            exact_log = None

        rounds = 0
        while (~valid).any() and rounds < int(_setting(self, "repair", "constraint_rounds", 200)):
            rows = rng.permutation(np.flatnonzero(~valid))
            try_move(rows, propose(rows, blocks[rounds % len(blocks)]), False)
            rounds += 1
        # rows the link model's proposals could not place (its segment draws can keep
        # pointing at parent segments whose keys are all taken, as when nearly every
        # parent row needs exactly one child): the repair reaches a valid state with
        # parents drawn uniformly over the allowed parent rows.  It runs only for rows
        # that would otherwise break a declared unique key or key rule, so it changes
        # no output that already satisfied them; the later sweeps then mix as before.
        # A link that is part of a unique key (one owner per account, one line number
        # per order) is drawn only among the parents whose key is still free for the
        # row (_free_parents, Prop. 1880): uniform draws over all parents almost never
        # hit the few free ones when nearly every parent already holds the key.
        fallback = free_placed = 0
        if (~valid).any():
            before = int((~valid).sum())
            empty = 0  # consecutive blocks without any allowed parent
            for it in range(int(_setting(self, "repair", "constraint_rounds", 200))):
                if not (~valid).any():
                    break
                rows = rng.permutation(np.flatnonzero(~valid))
                blk = blocks[it % len(blocks)]
                if len(blk) == 1 and any(blk[0]["child_key"] in u for u in ukeys) \
                        and _setting(self, "uniqueness", "free_parent_repair", "auto") == "auto":
                    r = blk[0]
                    sel, vals = self._free_parents(r, rows, z, zs, keys, cache, ukeys, used, karr, rng)
                    n0 = int((~valid).sum())
                    if len(sel):
                        try_move(sel, {r["child_key"]: vals}, False)
                    if int((~valid).sum()) < n0:
                        empty = 0
                        free_placed += n0 - int((~valid).sum())
                        continue
                    # nothing placed on a free parent (no free parent left, or the moves break a key
                    # rule): this round falls back to the uniform proposal below
                prop = {}
                for r in blk:
                    pk_ = np.asarray(keys[r["parent"]], dtype=object)
                    mask = getattr(self, "_edge_masks", {}).get(r["name"])
                    allowed = np.flatnonzero(np.asarray(mask) > 0) if mask is not None and len(mask) == len(pk_) \
                        else np.arange(len(pk_))
                    if not len(allowed):
                        continue
                    prop[r["child_key"]] = pk_[allowed[rng.integers(len(allowed), size=len(rows))]]
                if not prop:
                    # skip a block with no allowed parent; stop once no block has one
                    empty += 1
                    if empty >= len(blocks):
                        break
                    continue
                empty = 0
                try_move(rows, prop, False)
            fallback = before - int((~valid).sum())

        # rows no parent move can place because the unique key also holds the table's stratum
        # column (a disposition's type in [account, type]): the strata were drawn with one more
        # owner than there are accounts.  Such a row takes another level of the column (Prop. 1918)
        relabelled = 0
        scol = getattr(self, "attr_strata", {}).get(e)
        if (~valid).any() and scol and scol in ucols \
                and _setting(self, "uniqueness", "stratum_relabel", "on") == "on":
            relabelled = self._relabel_unique(e, df, out, scol, ukeys, used, karr, valid, rule_ok)
            if rake and relabelled:
                cell = cells_of(rule_ok(df)[1])

        def sweep(n):
            for _ in range(n):
                for b in blocks:
                    rows = rng.permutation(np.flatnonzero(valid))
                    if len(rows):
                        try_move(rows, propose(rows, b), True)
        sweep(sweeps)
        rlog = None
        if rake:
            src = rake["dist"]
            for _it in range(int(self.cfg["uniqueness"].get("rake_rounds", 3))):
                ok = valid
                syn = pd.Series(cell[ok]).value_counts(normalize=True) if ok.any() else pd.Series(dtype=float)
                eps = 0.5 / max(ok.sum(), 1)
                for c_ in set(src.index) | set(syn.index):
                    ratio = (src.get(c_, 0.0) + eps) / (syn.get(c_, 0.0) + eps)
                    w[c_] = float(np.clip(w.get(c_, 1.0) * ratio, 1e-3, 1e3))
                sweep(max(1, sweeps // 2))
            syn = pd.Series(cell[valid]).value_counts(normalize=True)
            ix = syn.index.union(src.index)
            rlog = {"paths": rake["paths"], "cells": len(src),
                    "tvd_after": round(float(0.5 * (syn.reindex(ix, fill_value=0)
                                                    - src.reindex(ix, fill_value=0)).abs().sum()), 4)}
        left = int((~valid).sum())
        self.sample_log["uniqueness"][e] = {"repair_rounds": rounds, "unresolved_rows": left, "sweeps": sweeps,
                                            "seconds": round(time.time() - t0, 1)}
        if fallback - free_placed:
            self.sample_log["uniqueness"][e]["rows_placed_uniformly"] = fallback - free_placed
        if free_placed:
            self.sample_log["uniqueness"][e]["rows_placed_on_free_keys"] = free_placed
        if relabelled:
            self.sample_log["uniqueness"][e]["stratum_relabelled"] = relabelled
        if exact_log:
            rlog = exact_log
        if rlog:
            self.sample_log["uniqueness"][e]["calibration"] = rlog
        if left:
            self.sample_log["warnings"].append(f"{e}: {left} rows could not satisfy its unique keys / key rules "
                                               "(not enough parent combinations at this scale)")
        return df

    def _free_parents(self, r, rows, z, zs, keys, cache, ukeys, used, karr, rng):
        """Parents for link r of the given rows such that every unique key holding r
        stays unique (Prop. 1880).  The rows are grouped by the other columns of
        those keys (the row's disposition type for a key [account, type]); within a
        group a parent is free when no other row holds the key with it.  Each group
        draws distinct free parents without replacement, with the link model's
        probability of a parent for the row's segment, phi[z_row, z_parent] w_p / m,
        (Gumbel top-k: successive sampling proportional to the weights, Vieira 2014;
        rows left over once the weighted free parents are taken go uniformly to the
        free parents the model gives no weight).  This
        is the link model conditioned on the key, restricted to the free parents, so
        a group of m rows with at least m free parents is placed exactly in one draw.
        Rows of a group with no free parent are left out (returned rows only)."""
        fk = r["child_key"]
        p = r["parent"]
        info = self.edge_info[r["name"]]
        pk_ = np.asarray(keys[p], dtype=object)
        mask = getattr(self, "_edge_masks", {}).get(r["name"])
        allowed = np.flatnonzero(np.asarray(mask) > 0) if mask is not None and len(mask) == len(pk_) \
            else np.arange(len(pk_))
        if not len(allowed) or not len(rows):
            return np.zeros(0, np.int64), np.zeros(0, dtype=object)
        zp = np.asarray(zs[p])
        if len(zp) == len(pk_):
            w = cache.get(("edge", r["name"]))
            w = np.ones(len(pk_)) if w is None or len(w) != len(pk_) else np.asarray(w, float)
            m = np.bincount(zp, minlength=info["phi"].shape[1]).astype(float)
            base = w / np.maximum(m[zp], 1.0)
        else:
            zp, base = None, np.ones(len(pk_))
        uk = [(ui, u, u.index(fk)) for ui, u in enumerate(ukeys) if fk in u]

        def rest(i):
            # the row's values of the other columns of each key holding the link
            return tuple(tuple(karr[c][i] for c in u if c != fk) for _, u, _ in uk)
        groups = {}
        for i in rows:
            groups.setdefault(rest(i), []).append(i)
        # parents held per value of the key's other columns, read once from the held keys
        held_by = []
        for ui, u, pos in uk:
            hb = {}
            for k in used[ui]:
                if len(u) == 1:
                    hb.setdefault((), []).append(k)
                else:
                    hb.setdefault(k[:pos] + k[pos + 1:], []).append(k[pos])
            held_by.append(hb)
        sel, vals = [], []
        pidx = pd.Index(pk_[allowed])
        for g, gi in groups.items():
            free = np.ones(len(allowed), bool)
            for q, other in enumerate(g):
                if _has_null(tuple(other)):
                    continue      # a key with a null part never collides: it restricts nothing
                held = held_by[q].get(tuple(other))
                if held:
                    free &= ~pidx.isin(held)
            gi = np.asarray(gi)
            gi = gi[rng.permutation(len(gi))]
            zr = np.asarray(z)[gi]
            for k in np.unique(zr):
                cand = allowed[free]
                if not len(cand):
                    break
                ri = gi[zr == k]
                wk = base[cand] * (info["phi"][k][zp[cand]] if zp is not None else 1.0)
                pos_ = np.flatnonzero(wk > 0)
                take = min(len(ri), len(pos_))
                top = np.zeros(0, np.int64)
                if take:
                    g_ = np.log(wk[pos_]) + rng.gumbel(size=len(pos_))
                    top = pos_[np.argpartition(-g_, take - 1)[:take]] if take < len(pos_) else pos_
                if take < len(ri):
                    # free parents the model gives no weight: the rest of the rows uniformly among them
                    zero = np.flatnonzero(wk <= 0)
                    extra = zero[rng.permutation(len(zero))[:len(ri) - take]]
                    top = np.r_[top, extra]
                top = top[rng.permutation(len(top))]
                sel.extend(ri[:len(top)].tolist())
                vals.extend(pk_[cand[top]].tolist())
                chosen = np.zeros(len(allowed), bool)
                chosen[np.searchsorted(allowed, cand[top])] = True
                free &= ~chosen
        return np.asarray(sel, dtype=np.int64), np.asarray(vals + [None], dtype=object)[:-1]

    def _resolver(self, t, df, out):
        """Values of 'fk.col' paths for the rows of df (table t) from the generated tables."""
        return make_resolver(self.spec, t, df, out, getattr(self, "_ixcache", None))

    def _grow_tree(self, info, s):
        """A forest with the source's level structure at scale s: round(s * n_kd)
        nodes of segment k at depth d (the sufficient statistic of a multi-type
        Galton-Watson process typed by segment and level), each node of depth d
        attached to a parent of depth d-1.  Given these counts the branching
        process allocates children to parents exactly as a multinomial with
        weights w_i lam_{k,d-1} psi_{k,d-1}(k') (independent Poisson counts
        conditioned on their totals; w_i the node's frailty).  The size, the depth
        profile and the composition then match the source, which an unconditioned
        branching process does not do: one draw near the root adds or removes a
        whole branch (a department under one manager), and a segment mixing
        managers and staff grows chains far deeper than the source."""
        rng, rel = self.rng, info["rel"]
        ent = rel.e1
        K, D = ent.K, info["max_depth"]
        lam_d, psi_d, alpha = info["lam_d"], info["psi_d"], info["frailty"]
        maxd = self.cfg["trees"]["max_depth"]
        cnt = np.zeros((D + 1, K))
        np.add.at(cnt, (rel.depth, ent.z), 1.0)
        target = np.round(s * cnt).astype(np.int64)
        if target[0].sum() == 0:
            target[0, int(np.argmax(cnt[0]))] = 1
        z = np.repeat(np.arange(K), target[0])
        par = np.full(len(z), -1, dtype=np.int64)
        prev = np.arange(len(z))
        for d in range(1, D + 1):
            if not len(prev) or not target[d].sum() or (maxd != "auto" and d > int(maxd)):
                break                   # a user's max_depth truncates the hierarchy
            zp = z[prev]
            w = np.ones(len(prev))
            fin = np.isfinite(alpha[zp])
            if fin.any():
                w[fin] = rng.gamma(alpha[zp[fin]], 1 / alpha[zp[fin]])
            base = w * lam_d[zp, d - 1]
            new_z, new_p = [], []
            for k2 in np.flatnonzero(target[d]):
                pr = base * psi_d[zp, d - 1, k2]
                if not pr.sum() > 0:
                    pr = base if base.sum() > 0 else np.ones(len(prev))
                new_p.append(prev[rng.choice(len(prev), size=target[d, k2], p=pr / pr.sum())])
                new_z.append(np.full(target[d, k2], k2))
            nz, npar = np.concatenate(new_z), np.concatenate(new_p)
            start = len(z)
            z, par = np.concatenate([z, nz]), np.concatenate([par, npar])
            prev = np.arange(start, len(z))
        return z.astype(np.int64), par

    def _tree_levels(self, rel, psi, lam, D, c=1.0):
        """Branching by (segment, depth): a multi-type Galton-Watson process whose
        type is the node's segment and its level.  Hierarchies are level-structured
        (an organisation chart: executives, managers, staff), and a segment that
        mixes levels would otherwise give leaves children and grow chains far deeper
        than the source.  The rate of segment k at depth d has the prior
        Gamma(c lam_k, c) centred on the segment's rate (c pseudo-nodes) and the
        children of the source nodes at that level as data; child segments likewise
        Dirichlet(c psi_k + counts).  No node is generated below the deepest source
        level (outside the source's support).  The forest is generated conditioned
        on the level x segment counts (_grow_tree); these rates are the weights of
        the parent of each node."""
        rng, e = self.rng, rel.e1
        K, dep, z = e.K, rel.depth, e.z
        nd = np.zeros((K, D + 1))
        Nd = np.zeros((K, D + 1))
        np.add.at(nd, (z, dep), 1.0)
        np.add.at(Nd, (z, dep), rel.nchild)
        nonroot = rel.par >= 0
        pa = rel.par[nonroot]
        B = np.zeros((K, D + 1, K))
        np.add.at(B, (z[pa], dep[pa], z[nonroot]), 1.0)
        lam_d = rng.gamma(c * lam[:, None] + Nd, 1.0 / (c + nd))
        base = psi / psi.sum(1, keepdims=True)
        psi_d = np.stack([[rng.dirichlet(c * base[k] + B[k, d] + 1e-9) for d in range(D + 1)] for k in range(K)])
        return lam_d, psi_d / psi_d.sum(2, keepdims=True)

    def _grow_tree_once(self, info, s):
        rng = self.rng
        maxd = self.cfg["trees"]["max_depth"]
        if maxd == "auto":
            # the deepest source level: a deeper node is outside the source's support,
            # and with the size conditioned (_grow_tree) a truncated branch makes
            # the tree wider, not smaller.  A segment that mixes managers and staff
            # would otherwise grow chains of 'managers' far below the source.
            maxd = int(info["max_depth"])
        psi, lam, alpha = info["psi"], info["lam"], info["frailty"]
        lam_d, psi_d = info.get("lam_d"), info.get("psi_d")
        K = len(lam)
        nroot = max(1, int(round(s * info["roots"])))
        z = list(rng.choice(K, size=nroot, p=info["pi_root"]))
        par = [-1] * nroot
        frontier = list(range(nroot))
        depth = 0
        while frontier and depth < maxd:
            nxt = []
            for u in frontier:
                k = z[u]
                w = rng.gamma(alpha[k], 1 / alpha[k]) if np.isfinite(alpha[k]) else 1.0
                if lam_d is not None:
                    if depth >= lam_d.shape[1] - 1:
                        continue                  # deepest source level: no children
                    lk, pk = lam_d[k, depth], psi_d[k, depth]
                else:
                    lk, pk = lam[k], psi[k]
                nc = rng.poisson(lk * w)
                if nc:
                    cz = rng.choice(K, size=nc, p=pk / pk.sum())
                    for c in cz:
                        z.append(int(c))
                        par.append(u)
                        nxt.append(len(z) - 1)
            frontier = nxt
            depth += 1
        return np.array(z, dtype=np.int64), np.array(par)

    # ---- facts
    def _anchor_state(self, f, zs, keys, fact_rows):
        """Segments and output key columns of the anchor rows of fact f."""
        info = self.fact_info[f]
        if not info["nested"]:
            a = info["anchor"]
            return zs[a], {info["fks"][0]["child_key"]: keys[a]}
        st = fact_rows[info["anchor"]]
        nest = info["nest"]
        cols = {ck: st["keycols"][pk] for ck, pk in zip(nest["child_key"], nest["parent_key"]) if "." not in ck}
        return st["z"], cols

    def _dim_state(self, f, r, zs, keys):
        if r.get("virtual"):
            lv = self.fact_info[f]["vdim_levels"]
            return np.arange(len(lv)), np.array(lv, dtype=object)
        return zs[r["parent"]], keys[r["parent"]]

    def _sample_fact(self, f, zs, keys, sc, ents, fact_rows):
        st = self._fact_state(f, zs, keys, ents, fact_rows)
        return self._fact_block(f, st, ents, fact_rows)

    def _fact_state(self, f, zs, keys, ents, fact_rows, extras=False):
        """What fact f's rows are drawn from: anchor rows (segments, key columns,
        degree weights, eligibility) and partner rows.  extras=True also draws the
        weights of the extra dimensions here (the partitioned runtime: one draw per
        dimension row for the whole dataset); otherwise _fact_block draws them after
        the pairs, as 1.0 did."""
        info = self.fact_info[f]
        rel = info["rel"]
        z1, acols = self._anchor_state(f, zs, keys, fact_rows)
        w1 = self._weights(info["frailty1"], z1, {}, None, ent=rel.e1, obs=info.get("obs1"))
        scen = getattr(self, "_scen", None)
        if scen is not None and not info["nested"]:
            w1 = scen.temper(f, info["fks"][0]["child_key"], w1, z1, rel.e1.K)
            if rel.kind != "single" and (info.get("link_degree") or {}).get("anchor"):
                scen.note_degree_law(f, info["fks"][0]["child_key"])
        # conditional inclusion on the anchor (quotas only for sales staff): rows at an
        # excluded level take no part; the others take the segment's zero mass away
        elig = None
        if not info["nested"]:
            m1 = self._inclusion_mask(f, info["fks"][0], len(z1), ents)
            if m1.min() < 1:
                elig = m1 > 0
                w1 = self._renormalise(w1 * m1, z1, rel.e1.K)
        st = {"z1": z1, "acols": acols, "w1": w1, "extras": [], "elig": elig}
        if rel.kind != "single":
            dimcols = info["fks"] if info["nested"] else info["fks"][1:]
            r2 = dimcols[0]
            z2, k2 = self._dim_state(f, r2, zs, keys)
            w2 = self._weights(info["frailty2"], z2, {}, None, ent=rel.e2, obs=info.get("obs2"))
            if scen is not None:
                w2 = scen.temper(f, r2["child_key"], w2, z2, rel.e2.K)
                if (info.get("link_degree") or {}).get("partner"):
                    scen.note_degree_law(f, r2["child_key"])
            m2 = self._inclusion_mask(f, r2, len(z2), ents)
            w2 = self._renormalise(w2 * m2, z2, rel.e2.K)
            st.update({"z2": z2, "k2": k2, "r2": r2, "w2": w2, "m2": m2})
            if extras:
                st["extras"] = self._fact_extras(f, zs, keys, ents)
                st["extras_drawn"] = True
        return st

    def _fact_extras(self, f, zs, keys, ents):
        """Extra dimension keys of a pair fact: per dimension, the rows of each
        segment with their degree weights."""
        info = self.fact_info[f]
        dimcols = info["fks"] if info["nested"] else info["fks"][1:]
        out = []
        for xj, (r, xp) in enumerate(zip(dimcols[1:], info.get("extra_p", []))):
            zx, kx = self._dim_state(f, r, zs, keys)
            Kx = xp["P"].shape[1]
            wx = self._weights(xp["frailty"], zx, {}, None, ent=info["extra"][xj].e2, obs=xp.get("obs"))
            if getattr(self, "_scen", None) is not None:
                wx = self._scen.temper(f, r["child_key"], wx, zx, Kx)
            wx = wx * self._inclusion_mask(f, r, len(zx), ents)
            memx = [np.flatnonzero(zx == s_) for s_ in range(Kx)]
            availx = np.array([len(m) > 0 and wx[m].sum() > 0 for m in memx], dtype=float)
            if xp.get("null"):
                availx[-1] = 1.0                                     # the null level
            out.append((r, xp, kx, wx, memx, availx))
        return out

    @staticmethod
    def _restrict_state(st, rows):
        """The state of fact rows anchored on anchor rows `rows` only (a partition)."""
        st = dict(st)
        st["z1"] = np.asarray(st["z1"])[rows]
        st["w1"] = np.asarray(st["w1"])[rows]
        st["acols"] = {c: np.asarray(v)[rows] for c, v in st["acols"].items()}
        if st.get("elig") is not None:
            st["elig"] = np.asarray(st["elig"])[rows]
        return st

    def _fact_block(self, f, st, ents, fact_rows):
        """The rows of fact f drawn from state st (all anchor rows, or a partition
        of them): rows per anchor or pairs, attributes, rule redraws, unique keys.
        Returns (rows, the state of nested facts anchored on these rows)."""
        u, v, blk = self._fact_structure(f, st, ents, fact_rows)
        return self._fact_attributes(f, st, u, v, blk, ents, fact_rows)

    def _scenario_structure(self, f, st, ents, fact_rows, u, v, blk):
        """A scenario that raises a fact's rate superposes K independent draws of
        its structure; _fact_attributes thins their rows (Prop. 1827).  With a
        multiplicity law the rows of every copy are kept (multiplicities add); an
        occupancy fact without one has unique pairs, and a raised rate is refused."""
        scen = getattr(self, "_scen", None)
        if scen is None or not scen.has_fact(f):
            return u, v, blk
        K, _c = scen.fact_copies(f)
        if K <= 1:
            return u, v, blk
        parts = [(u, v, blk)] + [self._fact_structure_once(f, st, ents, fact_rows) for _ in range(K - 1)]
        u = np.concatenate([np.asarray(p[0], np.int64) for p in parts])
        blk = np.concatenate([np.asarray(p[2], np.int64) for p in parts])
        v = None if parts[0][1] is None else np.concatenate([np.asarray(p[1], np.int64) for p in parts])
        rel = self.fact_info[f]["rel"]
        if v is not None and rel.kind == "occ" and getattr(rel, "mult_by", "none") == "none":
            # unique pairs (no multiplicity law): each pair is present or not, so copies
            # cannot be superposed (merging them changes the presence law, also outside
            # a window); the scenario is refused rather than applied with a bias
            raise SpecError(f"scenario: {f} has unique pairs (an occupancy fact without a multiplicity law), so "
                            "its rate cannot be raised by superposition; use a factor <= 1, or change its "
                            "anchors (scale or shares) instead")
        return u, v, blk

    def _fact_structure(self, f, st, ents, fact_rows):
        """Which anchor (u) and partner (v) rows the fact's rows join, with their
        blocks (_fact_structure_once), with a scenario's superposed draws."""
        u, v, blk = self._fact_structure_once(f, st, ents, fact_rows)
        if getattr(self, "_scen", None) is None:
            return u, v, blk
        return self._scenario_structure(f, st, ents, fact_rows, u, v, blk)

    def _fact_structure_once(self, f, st, ents, fact_rows):
        """Which anchor (u) and partner (v) rows the fact's rows join, with their
        blocks: rows per anchor, Poisson pairs (with degree laws) or occupancy."""
        info = self.fact_info[f]
        rel = info["rel"]
        z1, w1, elig = st["z1"], st["w1"], st["elig"]
        if rel.kind == "single":
            if info.get("count_dp"):
                if elig is None:
                    n_rows = self._dp_counts(info["count_dp"], z1, rel.lam)
                else:
                    law, p0 = self._dp_law(info["count_dp"], rel.lam, rel.e1.K)
                    n_rows = self._anchor_thin(f, law(z1), z1, elig, rel.e1.K, lambda rows: law(z1[rows]), p0)
            else:
                n_rows = 1 + self.rng.poisson(np.maximum(rel.lam[z1] - 1, 0) * w1) if info.get("min_one") else \
                    self.rng.poisson(rel.lam[z1] * w1)
            u = np.repeat(np.arange(len(z1)), n_rows)
            v, blk = None, z1[u]
        else:
            z2, r2, w2, m2 = st["z2"], st["r2"], st["w2"], st["m2"]
            if rel.kind == "occ":
                g = None
                if info.get("eligibility"):
                    k2 = st["k2"]
                    pdf = ents[r2["parent"]]
                    ppk = self.spec["tables"][r2["parent"]]["primary_key"]
                    pos = pd.Index(_keystr(pdf[ppk]).to_numpy(dtype=object)).get_indexer(
                        _keystr(pd.Series(np.asarray(k2, dtype=object))).to_numpy(dtype=object))
                    g = self._nest_groups(f, pd.DataFrame(fact_rows[info["anchor"]]["keycols"]),
                                          pdf.iloc[np.maximum(pos, 0)].reset_index(drop=True))
                el2 = (m2 > 0) if m2.min() < 1 else None
                u, v, blk = self._sample_occ(
                    rel, z1, z2, g, min_one=info.get("occ_min_one", False), elig=elig, f=f, elig2=el2,
                    rewire=lambda u_, v_, b_, sk: self._link_degrees(f, info, rel, z1, z2, u_, v_, b_, elig, el2,
                                                                     unique=True, skip=sk))
            else:
                u, v, blk = self._sample_poisson_pairs(rel, z1, z2, info, w1, w2, elig=elig, f=f)
                u, v, blk = self._link_degrees(f, info, rel, z1, z2, u, v, blk, elig,
                                               (m2 > 0) if m2.min() < 1 else None)
            if not st.get("extras_drawn"):
                st["extras"] = self._fact_extras(f, self._zs, self._keys, ents)
            if info.get("null2"):
                # rows without a partner (v = -1), in blocks NB + anchor segment after the pair blocks
                n0 = self._null_partner_rows(f, info, z1, elig)
                u0 = np.repeat(np.arange(len(z1)), n0)
                nb = rel.e1.K * rel.e2.K
                u = np.concatenate([np.asarray(u, np.int64), u0])
                v = np.concatenate([np.asarray(v, np.int64), np.full(len(u0), -1, np.int64)])
                blk = np.concatenate([np.asarray(blk, np.int64), nb + np.asarray(z1, np.int64)[u0]])
        return u, v, blk

    def _fact_attributes(self, f, st, u, v, blk, ents, fact_rows):
        """The fact's rows for a given structure (u, v, blk): extra keys,
        attributes, time, rule redraws, nested-key consistency, unique keys."""
        info = self.fact_info[f]
        df = self._fact_rows(f, st, u, v, blk, ents)
        scen = getattr(self, "_scen", None)
        df = self._refill(f, st, df, ents)
        if scen is not None and scen.has_fact(f):
            # thinned after the rule redraws, so a redrawn date cannot escape the window tilt;
            # mandatory participation (every anchor has a row) is kept
            df = scen.thin_fact(f, df, self.rng, min_one=bool(info.get("min_one") or info.get("occ_min_one")))
            self._sequences(f, df)                  # line numbers stay 1..n after thinning
        if info["nested"]:
            df = self._nested_consistency(f, df, ents, fact_rows)
        df = self._fact_unique(f, df, ents)
        self._given = getattr(self, "_given", {})
        self._given[f] = self._given_frame(f, df, ents)
        return df, self._fact_entity_state(f, df, ents)

    def _anchor_thin(self, f, n, z, elig, K, law, p0):
        """Rows per anchor under a conditional inclusion rule on the anchor.  In the
        source the excluded rows of segment k (share e_k) all have no rows, so the
        eligible rows follow the segment's count law with that zero mass removed:
        q(0) = (P0_k - e_k) / (1 - e_k), q(c) = P(c) / (1 - e_k) for c > 0.  Rejection:
        an eligible row drawn with 0 rows keeps it with probability r_k = 1 - e_k/P0_k,
        else is redrawn from the law.  Segment totals are kept in expectation; when
        e_k > P0_k (more excluded rows than zeros) r_k = 0 and the shortfall is logged."""
        n = np.asarray(n).copy()
        n[~elig] = 0
        m = np.bincount(z, minlength=K).astype(float)
        E = np.bincount(z, weights=elig.astype(float), minlength=K)
        e = 1 - E / np.maximum(m, 1)
        p0 = np.asarray(p0, float)
        r = np.clip(1 - e / np.maximum(p0, 1e-300), 0, 1)
        rows = np.flatnonzero(elig & (n == 0))
        rounds = 0
        while len(rows) and rounds < int(_setting(self, "repair", "thin_rounds", 200)):
            rej = rows[self.rng.random(len(rows)) >= r[z[rows]]]
            if not len(rej):
                break
            n[rej] = law(rej)
            rows = rej[n[rej] == 0]
            rounds += 1
        self.sample_log.setdefault("anchor_inclusion", {})[f] = {
            "excluded_rows": int((~elig).sum()), "rounds": rounds,
            "segments_short": int(((e > p0 + 1e-12) & (m > 0)).sum())}
        return n

    def _dp_law(self, dp, lam, K):
        """The DP count law of _dp_counts with its Bayesian-bootstrap weights drawn
        once, as (draw(z), P0): rows are i.i.d. given the weights, so a redraw follows
        the same law as the first draw and P0 is its exact probability of no rows."""
        rng = self.rng
        W = {}
        p0 = np.ones(K)
        for k in range(K):
            obs = dp["counts"][k] if k < len(dp["counts"]) else np.zeros(0, np.int64)
            n, a = len(obs), dp["a"]
            w = self._bb(("dp", id(dp), int(k)), n, rng) if n else None
            W[k] = (obs, w, n / (n + a) if n else 0.0)
            mn = dp.get("min", 0)
            base = (0.0 if mn else float(np.exp(-lam[k]))) if k < len(lam) else float(not mn)
            p0[k] = W[k][2] * (float(w[obs == 0].sum()) if n else 0.0) + (1 - W[k][2]) * base

        def draw(z):
            out = np.zeros(len(z), dtype=np.int64)
            for k in np.unique(z):
                idx = np.flatnonzero(z == k)
                obs, w, s = W[k]
                from_obs = rng.random(len(idx)) < s
                if w is not None:
                    out[idx[from_obs]] = obs[rng.choice(len(obs), size=from_obs.sum(), p=w)]
                mn = dp.get("min", 0)
                out[idx[~from_obs]] = mn + rng.poisson(max(lam[k] - mn, 0.0), size=(~from_obs).sum())
            return out
        return draw, p0

    @staticmethod
    def _renormalise(w, z, K):
        """Rescale row weights to sum to the segment size again (after masking)."""
        tot = np.bincount(z, weights=w, minlength=K)
        cnt = np.bincount(z, minlength=K)
        return np.where(tot[z] > 0, w * cnt[z] / np.maximum(tot[z], 1e-300), 0.0)

    def _given_frame(self, f, df, ents):
        """Parent attributes joined onto the rows (fact.condition_on_parents)."""
        amap = getattr(self, "aux_map", {}).get(f)
        if not amap or not len(df):
            return None
        given = pd.DataFrame({name: self._parent_column(p, c, ents[p]).reindex(df[fk].to_numpy()).to_numpy()
                              for name, fk, p, c in amap if fk in df})
        return given if given.shape[1] == len(amap) else None

    def _parent_column(self, p, c, frame):
        """frame[c] indexed by p's primary key, built once per entity frame (the
        partitioned runtime looks it up once per partition)."""
        cache = self.__dict__.setdefault("_parent_cols", {})
        hit = cache.get((p, c))
        if hit is None or hit[0] is not frame:
            hit = (frame, frame.set_index(self.spec["tables"][p]["primary_key"])[c])
            cache[(p, c)] = hit
        return hit[1]

    def _family_redraw(self, t, df, anchors, idx, tm, groups=None):
        """Contract 1.1 redraw of rows idx of a family generator's table: their anchor rows and order
        keys, and the kept rows of the same families (attribute columns plus __family__, __order__ and
        their table positions __pos__), so the generator draws the redrawn rows given their kept siblings."""
        tcol = (self.spec["tables"][t].get("fact") or {}).get("time_column")
        timed = bool(tcol) and tcol in df
        anchors = np.asarray(anchors, np.int64)
        fam_r = anchors[idx]
        ord_r = _order_key(df[tcol].iloc[idx]) if timed else None
        keep = np.isin(anchors, fam_r) & (anchors >= 0)
        keep[idx] = False
        cols = [c for c in tm.out_cols if c in df]
        sib = df.iloc[np.flatnonzero(keep)][cols].reset_index(drop=True)
        sib["__family__"] = anchors[keep]
        sib["__order__"] = _order_key(df[tcol].iloc[np.flatnonzero(keep)]) if timed else np.nan
        sib["__pos__"] = np.flatnonzero(keep)
        if groups is not None:
            sib["__group__"] = np.asarray(groups)[keep]
        return fam_r, ord_r, sib

    def _fact_rows(self, f, st, u, v, blk, ents, siblings=None, position=None):
        """Rows of fact f for anchor rows u (and partner rows v, blocks blk): extra
        dimension keys given the block, attributes given the group, the time column
        and the sequence numbers.  Rows are independent given (u, v, blk)."""
        rng = self.rng
        info = self.fact_info[f]
        z1 = st["z1"]
        cols = {}
        if v is None:
            groups = blk
        else:
            v = np.asarray(v, np.int64)
            k2 = np.asarray(st["k2"], dtype=object)
            cols[st["r2"]["child_key"]] = np.where(v >= 0, k2[np.maximum(v, 0)] if len(k2) else None, None) \
                if len(v) else np.array([], dtype=object)
            fitted = info["fitted_groups"]
            OFF1, OFF2, K2 = info["coarse_of_block"]
            coarse = (OFF1 + blk // K2) if info.get("fallback", "anchor") == "anchor" else (OFF2 + blk % K2)
            groups = np.where(np.isin(blk, list(fitted)), blk, coarse)
            nz = info.get("null2")
            st_nb = None
            if nz:
                # rows without a partner: their own group per anchor segment, else the pooled one
                st_nb = info["rel"].e1.K * K2
                isn = blk >= st_nb
                g0 = self.NULL_GROUP + (blk - st_nb)
                groups = np.where(isn, np.where(np.isin(g0, list(fitted)), g0, nz["fallback"]), groups)
            joint = info.get("extra_joint") or []
            in_joint = {xj for d in joint for xj in d["members"]}
            for xj, (r, xp, kx, wx, memx, availx) in enumerate(st["extras"]):
                if xj in in_joint:
                    continue
                Kx = len(memx)
                res = np.empty(len(u), dtype=object)
                for b in np.unique(blk):
                    rows = np.flatnonzero(blk == b)
                    kb = Kx
                    if st_nb is not None and b >= st_nb:
                        # the law given no partner has its own null level (index ex.K) even
                        # when the rows with a partner never leave this key NULL
                        P0 = np.asarray(nz["extra_p"][xj]["P"][b - st_nb], dtype=float)
                        kb = len(P0)
                        exk = Kx - int(bool(xp.get("null")))
                        av0 = np.r_[np.asarray(availx, float)[:exk], np.ones(max(kb - exk, 0))][:kb]
                        p = P0 * av0
                        p = p / p.sum() if p.sum() > 0 else av0 / av0.sum()
                    else:
                        p = xp["P"][b] * availx
                        p = p / p.sum() if p.sum() > 0 else availx / availx.sum()
                    seg = rng.choice(kb, size=len(rows), p=p)
                    self._rows_of_segments(rng, rows, seg, memx, wx, kx, res)
                cols[r["child_key"]] = res
            for d in joint:
                cols.update(self._joint_extra_rows(f, st, d, blk, st_nb, nz))
        for c, vals in st["acols"].items():
            cols[c] = np.asarray(vals, dtype=object)[u] if len(u) else np.array([], dtype=object)
        given = self._given_frame(f, pd.DataFrame(cols), ents) if len(groups) else None
        fam_gen = self.tm[f].uses_family
        # a family generator (contract 1.1) orders a family's rows by their dates, so the dates are
        # drawn first (their law does not depend on the attributes); other generators keep the
        # original stream order, so their output is unchanged
        ts = self._fact_times(info, z1, u, rng) if fam_gen and "time" in info else None
        df = self.tm[f].sample(groups, rng, given, family=u if fam_gen else None,
                               order=None if ts is None else _order_key(pd.Series(ts)),
                               siblings=siblings if fam_gen else None,
                               position=position if fam_gen else None) if len(groups) else \
            pd.DataFrame(columns=self.tm[f].out_cols)
        for c, vals in cols.items():
            df[c] = vals
        if v is not None and getattr(self, "match_flags", {}).get(f) and len(df):
            df, blk = self._match_links(f, st, df, ents, blk, st_nb, nz)
        if "time" in info:
            df[info["time"]["col"]] = ts if ts is not None else self._fact_times(info, z1, u, rng)
        df["__group__"] = groups
        df["__seg__"] = z1[u] if len(u) else np.zeros(0, np.int64)
        df["__anchor_row__"] = u
        df["__blk__"] = blk
        self._sequences(f, df)
        return df

    @staticmethod
    def _rows_of_segments(rng, rows, seg, memx, wx, kx, res):
        """res[rows]: a row of each drawn segment by its degree weight (None for the
        null level or a segment without synthetic rows)."""
        for s_ in np.unique(seg):
            rr = rows[seg == s_]
            m = memx[s_] if s_ < len(memx) else np.zeros(0, np.int64)
            if len(m) == 0 or wx[m].sum() <= 0:              # null key
                res[rr] = None
                continue
            res[rr] = np.asarray(kx, dtype=object)[m[rng.choice(len(m), size=len(rr), p=wx[m] / wx[m].sum())]]

    def _joint_extra_rows(self, f, st, d, blk, st_nb, nz):
        """Keys of a group of role-playing extra links (_fit_joint_extras): the joint
        level of their segments from P(level | block), restricted to levels whose
        every part has synthetic rows, then a row of each part's segment by its
        weight.  Rows without a partner draw each key from its own law given no
        partner (_post_null_partner), as before."""
        rng = self.rng
        mem = d["members"]
        dims = tuple(d["dims"])
        ext = [st["extras"][xj] for xj in mem]
        res = [np.empty(len(blk), dtype=object) for _ in mem]
        avail = np.ones(1)
        for e_ in ext:
            avail = np.multiply.outer(avail, np.asarray(e_[5], float)).ravel()
        avail = avail * np.asarray(d.get("kept", np.ones(len(avail))), float)[:len(avail)]
        L = len(avail)
        for b in np.unique(blk):
            rows = np.flatnonzero(blk == b)
            if st_nb is not None and b >= st_nb:
                for j, xj in enumerate(mem):
                    r, xp, kx, wx, memx, availx = ext[j]
                    P0 = np.asarray(nz["extra_p"][xj]["P"][b - st_nb], dtype=float)
                    kb = len(P0)
                    exk = len(memx) - int(bool(xp.get("null")))
                    av0 = np.r_[np.asarray(availx, float)[:exk], np.ones(max(kb - exk, 0))][:kb]
                    p = P0 * av0
                    p = p / p.sum() if p.sum() > 0 else av0 / av0.sum()
                    self._rows_of_segments(rng, rows, rng.choice(kb, size=len(rows), p=p), memx, wx, kx, res[j])
                continue
            av = np.r_[avail, 1.0]                                  # the "other" level
            p = np.asarray(d["P"][b], float) * av
            p = p / p.sum() if p.sum() > 0 else av / av.sum()
            lev = rng.choice(L + 1, size=len(rows), p=p)
            oth = lev == L
            segs = np.unravel_index(np.where(oth, 0, lev), dims)
            for j in range(len(mem)):
                r, xp, kx, wx, memx, availx = ext[j]
                seg = np.asarray(segs[j]).copy()
                if oth.any():
                    # independent links at the "other" level, each from its own law given the block
                    pj = np.asarray(xp["P"][b], float) * availx
                    ratios = d.get("other_ratio")
                    rj = np.asarray(ratios[j], float) if ratios else np.ones(len(pj))
                    pj = pj * np.r_[rj, np.ones(max(len(pj) - len(rj), 0))][:len(pj)]
                    pj = pj / pj.sum() if pj.sum() > 0 else availx / availx.sum()
                    seg[oth] = rng.choice(len(pj), size=int(oth.sum()), p=pj)
                self._rows_of_segments(rng, rows, seg, memx, wx, kx, res[j])
        return {ext[j][0]["child_key"]: res[j] for j in range(len(mem))}

    @staticmethod
    def _fact_times(info, z1, u, rng):
        """The time column of fact rows with anchor rows u: a bucket from the anchor segment's
        profile, a uniform instant inside it, clipped to the observed range, nulls at their rate."""
        ti = info["time"]
        P = ti["P"]
        zrow = z1[u]
        b = _choice_rows(rng, P, zrow)
        starts = ti["buckets"].start_time.to_numpy()
        ends = ti["buckets"].end_time.to_numpy()
        span = (ends[b] - starts[b]).astype("timedelta64[s]").astype(np.int64)
        off = (rng.random(len(b)) * span).astype(np.int64)
        ts = starts[b] + off.astype("timedelta64[s]")
        ts = pd.Series(ts)
        if not ti["is_dt"]:
            ts = ts.dt.normalize()
        ts = ts.clip(ti["tmin"], ti["tmax"])
        ts[rng.random(len(ts)) < ti["null_rate"]] = pd.NaT
        return ts.to_numpy()

    def _sequences(self, t, df):
        """Sequence columns (line numbers): start..start+n-1 within their key (start 1
        unless declared), in row order."""
        for c, cs in self.spec["tables"][t]["columns"].items():
            if cs["type"] == "sequence" and cs.get("within") in df.columns:
                key = _keystr(df[cs["within"]]).fillna("\x00null").to_numpy(dtype=object)
                df[c] = pd.Series(key).groupby(key, sort=False).cumcount().to_numpy() + int(cs.get("start", 1))
        return df

    def _partner_given_anchor(self, rel, st, u):
        """Partner row of each row of anchor rows u under the Poisson block model:
        segment l with probability proportional to eta*_kl W2_l, then a row of l by
        its weight.  This is the law of one row given its anchor row (the Poisson
        process split by anchor), so redrawing a rejected row from it is exact."""
        rng = self.rng
        e2 = rel.e2
        z1, z2, w2 = st["z1"], st["z2"], st["w2"]
        m_real = e2.counts()
        m_syn = np.bincount(z2, minlength=e2.K).astype(float)
        mem2 = [np.flatnonzero(z2 == l) for l in range(e2.K)]
        W2 = np.array([w2[m].sum() for m in mem2])
        ok2 = (W2 > 0) & (m_real > 0)
        rate = rel.eta * np.where(ok2, m_real / np.maximum(m_syn, 1), 0.0)[None, :] * W2[None, :]
        v = np.zeros(len(u), dtype=np.int64)
        blk = np.zeros(len(u), dtype=np.int64)
        for k in np.unique(z1[u]):
            rows = np.flatnonzero(z1[u] == k)
            pk = rate[k]
            if pk.sum() <= 0:
                pk = ok2.astype(float)
            ls = rng.choice(e2.K, size=len(rows), p=pk / pk.sum())
            for l in np.unique(ls):
                rr = rows[ls == l]
                pv = w2[mem2[l]] / W2[l]
                v[rr] = mem2[l][rng.choice(len(pv), size=len(rr), p=pv)]
                blk[rr] = k * e2.K + l
        return v, blk

    def _offset_rels(self, t):
        return [r for r in self.spec["relationships"] if r["child"] == t and r.get("offset_column")]

    def _offset_valid(self, t, df, ents):
        """Rows whose offset keys land on a row of the parent (ship date = order date +
        gap must be a day of the calendar).  A draw that falls outside the parent is
        invalid like a broken rule, and is redrawn rather than left empty."""
        ok = np.ones(len(df), bool)
        for r in self._offset_rels(t):
            if r["offset_from"] not in df.columns or r["offset_column"] not in df.columns:
                continue
            par = ents[r["parent"]]
            pk = self.spec["tables"][r["parent"]]["primary_key"]
            k = offset_keys(df[r["offset_from"]], df[r["offset_column"]], par[pk], par[r["order_by"]], r["unit"])
            given = df[r["offset_from"]].notna().to_numpy() & \
                pd.to_numeric(df[r["offset_column"]], errors="coerce").notna().to_numpy()
            ok &= ~(given & pd.isna(pd.Series(k, dtype=object)).to_numpy())
        return ok

    def _row_validity(self, f, df, ents):
        """Rows that satisfy the fact's check rules and unique keys (the first row
        of a key is kept, later duplicates are invalid), evaluated with keys,
        lookups and derived columns computed.  None when nothing is declared."""
        T = self.spec["tables"][f]
        cons = self.cons.get(f, {})
        rules = cons.get("attr_rules", []) + cons.get("key_rules", [])
        keys = [(u, None) for u in T.get("unique", [])] + [(p["columns"], p["where"]) for p in T.get("partial_unique", [])]
        if (not rules and not keys and not self._offset_rels(f)) or not len(df):
            return None
        w = self._computed(f, df.copy(), ents)
        # the hidden draws the rules are checked on are the ones the rows keep
        for c in _hidden_cols(w):
            df[c] = w[c].to_numpy()
        res = self._resolver(f, w, ents)
        ok = self._offset_valid(f, df, ents)
        for r in rules:
            ok &= check_mask(w, r["expr"], res)
        for cols, where in keys:
            if not all(c in w.columns for c in cols):
                continue
            m = ok.copy() if where is None else ok & check_mask(w, where, res) & ~check_mask(w, f"not ({where})", res)
            m &= self._key_checked(f, w, cols)
            sub = w.loc[m, cols].astype(object)
            sub = sub.where(sub.notna(), None)
            dup = sub.duplicated(keep="first").to_numpy()
            ok[np.flatnonzero(m)[dup]] = False
        return ok

    def _key_checked(self, f, df, cols):
        """Rows of fact f on which the unique key cols is checked: all rows, except rows
        with a NULL part when the source's rows without a partner repeat that key
        (_post_null_partner: the source treats NULLs as distinct)."""
        nz = (getattr(self, "fact_info", {}).get(f) or {}).get("null2")
        if not nz or tuple(cols) not in nz.get("nulls_distinct", ()):
            return np.ones(len(df), bool)
        return df[list(cols)].notna().all(axis=1).to_numpy()

    def _refill(self, f, st, df, ents):
        """Exact conditioning on the fact's rules without losing rows.  Given its
        anchor row, a row is drawn independently from Q(row | anchor) (Poisson
        block model: partner, extras, attributes; occupancy: extras and attributes
        given the present pair; single: attributes).  The target is Q restricted to
        valid rows with the count of rows per anchor kept, i.e. each row from
        Q(row | anchor, valid): rejection sampling per row.  Rows still invalid
        after synthesis.rules.max_rejection_rounds are reported (and removed later
        for key rules)."""
        ok = self._row_validity(f, df, ents)
        if ok is None or ok.all():
            return df
        rel = self.fact_info[f]["rel"]
        rounds, first_bad = 0, int((~ok).sum())
        maxr = self.cfg["rules"]["max_rejection_rounds"]
        u_all = df["__anchor_row__"].to_numpy()
        while not ok.all() and rounds < maxr:
            idx = np.flatnonzero(~ok)
            u = u_all[idx]
            if rel.kind == "single":
                v, blk = None, st["z1"][u]
            elif rel.kind == "occ":
                v = self._index_of(df, st, idx)
                blk = df["__blk__"].to_numpy()[idx]
            else:
                v, blk = self._partner_given_anchor(rel, st, u)
                nz = self.fact_info[f].get("null2")
                if nz:
                    # a row without a partner is redrawn as one (its count per anchor is kept)
                    b0 = df["__blk__"].to_numpy()[idx]
                    isn = b0 >= rel.e1.K * rel.e2.K
                    v = np.where(isn, -1, np.asarray(v, np.int64))
                    blk = np.where(isn, b0, np.asarray(blk, np.int64))
            sib = None
            if self.tm[f].uses_family:
                sib = self._family_redraw(f, df, u_all, idx, self.tm[f],
                                          df["__group__"].to_numpy() if "__group__" in df else None)[2]
            new = self._fact_rows(f, st, u, v, blk, ents, siblings=sib, position=idx)
            new.index = df.index[idx]
            _mark_fresh(df, idx)
            for c in new.columns:
                if c not in df.columns:
                    df[c] = None
                dt = df[c].dtype
                if not pd.api.types.is_object_dtype(dt) and _set_rows(df, c, idx, new[c], dt):
                    continue
                col = df[c].to_numpy(dtype=object, copy=True)
                col[idx] = new[c].to_numpy(dtype=object)
                try:
                    df[c] = pd.Series(col, index=df.index).astype(dt)
                except (TypeError, ValueError):
                    df[c] = col
            ok = self._row_validity(f, df, ents)
            rounds += 1
        filled = 0
        if not ok.all() and _setting(self, "rules", "donor_fill", "off") == "on":
            df, ok, filled = self._donor_fill(f, df, ents, ok)
        self._sequences(f, df)
        for c in ("__group__", "__seg__", "__anchor_row__", "__blk__"):
            df[c] = pd.to_numeric(df[c]).astype(np.int64)
        rec = {"invalid_first_draw": first_bad, "rounds": rounds, "still_invalid": int((~ok).sum())}
        if filled:
            rec["donor_filled"] = filled
        self.sample_log.setdefault("redrawn_rows", {})[f] = rec
        return df

    def _donor_fill(self, f, df, ents, ok, tries=16):
        """Rows of fact f still invalid after the rejection rounds take the attributes of a
        valid row of the same latent segment (rules.donor_fill, Prop. 1916).  Rejection draws
        each row from Q(x | z, valid); the valid rows of segment z are draws from that law
        given their own anchors, so a donor whose attributes keep this row's rules and unique
        keys is a draw from the pool of accepted draws, restricted to what is valid for this
        row's links and keys.  Up to `tries` donors are tried per row; rows that none fits
        stay invalid and are handled as before; the first half of the tries draw donors from the
        row's segment, the second half from every valid row (a parent whose window is short, such
        as an early death, may leave no fitting donor in its segment).  Only modelled attributes are copied (keys,
        links and anchors are the row's own) and the row's hidden draws are made again."""
        cols = [c for c in self.tm[f].out_cols if c in df.columns]
        if not cols or "__seg__" not in df.columns:
            return df, ok, 0
        rng = self._side_rng(1916, f)
        seg = pd.to_numeric(df["__seg__"]).to_numpy()

        def revert(bad, now, old, hid):
            # a fill that goes back leaves no trace: its attributes, its hidden draws (stated
            # distributions, soft-rule choices) and their made/fresh flags as before the round
            back = bad[~now]
            for c in cols:
                col = df[c].to_numpy(dtype=object, copy=True)
                col[back] = old[c][~now]
                try:
                    df[c] = pd.Series(col, index=df.index).astype(df[c].dtype)
                except (TypeError, ValueError):
                    df[c] = col
            for c in _hidden_cols(df):
                if c in hid:
                    col = df[c].to_numpy(dtype=object, copy=True)
                    col[back] = hid[c][~now]
                    try:
                        df[c] = pd.Series(col, index=df.index).astype(df[c].dtype)
                    except (TypeError, ValueError):
                        df[c] = col
                elif c != HIDDEN_SET:
                    _mark_fresh(df, back)

        pos = {c: df.columns.get_loc(c) for c in cols}
        filled = 0
        for k_try in range(tries):
            bad = np.flatnonzero(~ok)
            if not len(bad):
                break
            good = np.flatnonzero(ok)
            if not len(good):
                break
            # a donor per invalid row: a valid row of its segment, else any valid row
            by_seg = pd.Series(good).groupby(seg[good]).apply(lambda s: s.to_numpy())
            donors = np.empty(len(bad), np.int64)
            for j, i in enumerate(bad):
                pool = by_seg.get(seg[i], good) if k_try < tries // 2 else good
                donors[j] = pool[int(rng.integers(len(pool)))]
            old = {c: df.iloc[bad, pos[c]].to_numpy(dtype=object, copy=True) for c in cols}
            hid = {c: df[c].to_numpy(dtype=object)[bad].copy() for c in _hidden_cols(df)}
            for c in cols:
                col = df[c].to_numpy(dtype=object, copy=True)
                col[bad] = col[donors]
                try:
                    df[c] = pd.Series(col, index=df.index).astype(df[c].dtype)
                except (TypeError, ValueError):
                    df[c] = col
            _mark_fresh(df, bad)
            ok2 = self._row_validity(f, df, ents)
            now = ok2[bad].copy()
            lost = ok & ~ok2
            if lost.any():
                # a fill took a unique key a valid row held (the first row of a key is the valid
                # one, so the earlier filled row passes and the holder fails): those fills go back
                now &= ~self._key_hits(f, df, lost)[bad]
            revert(bad, now, old, hid)
            ok3 = self._row_validity(f, df, ents)
            if (ok & ~ok3).any():
                # a loss left that the key comparison did not explain: the round's fills go back
                now[:] = False
                revert(bad, now, old, hid)
                ok3 = self._row_validity(f, df, ents)
            filled += int(now.sum())
            ok = ok3
        return df, ok, filled

    def _entity_donor_fill(self, t, df, out, seg, tm, bad_of, tries=16, near_copy=None, fixed=(), screen=None,
                           screen_max=1024, screen_rows=256):
        """Rows of entity t still breaking a rule after the rejection rounds and the categorical
        repair take the modelled attributes of a valid row (rules.donor_fill; Prop. 1919, the
        entity form of Prop. 1916).  Rejection draws each row from Q(x | z, rules); the valid rows
        of segment z are accepted draws from that law given their own links, so a donor whose
        attributes keep this row's rules (its links' dates, such as an order inside a short ICU
        stay) and the table's unique keys is a draw from the pool of accepted draws.  The first
        half of the tries draw donors from the row's segment, the second half from every valid
        row.  Columns in `fixed` (the anchors of anchored links) keep the row's own values, so its
        links stay valid as checked.  Derived columns (dates offset from a link's date) are
        recomputed from the row's own links.  Every trial is rebuilt from the table as it was
        before the round, with the fills still kept, so a refused fill leaves no trace on other
        rows (group effects): a fill that breaks a row that was valid goes back (the fills sharing
        a unique key value with the broken rows, or every fill of the round when none does), and
        the kept fills are checked again after every change.  `near_copy` (rows -> mask; the
        near-copy guard) keeps near copies of source records out of the donors and out of the
        filled rows.  When `screen` (rows -> mask of rows breaking the rules) is given, the rows the
        random tries leave (at most `screen_rows` of them) are given one more round with screened
        donors: each such row is tried, as a copy of itself, with the attributes of valid rows in
        random order (up to half of `screen_max` from its segment, the rest from the others), and
        takes the first that keeps its rules.  That is a uniform draw from the valid rows that fit
        it, the law the random tries reach as their number grows, so a row whose window only few
        donors fit (an order in the shortest ICU stay) is no longer left breaking its rule; the
        round is then checked on the whole table like the others.  The copies are recomputed on a
        stream of their own, so the data stream is as without the screen; the caller passes a
        screen only when the rules read no group-level column (group effects, running balances,
        aggregates, stated distributions), whose value a copy of one row cannot show.
        Returns the table, the number of rows filled and their positions."""
        cols = [c for c in tm.out_cols if c in df.columns and c not in set(fixed)]
        if not cols:
            return df, 0, np.zeros(0, np.int64)
        rng = self._side_rng(1919, t)
        seg = np.asarray(seg)
        filled_rows = []

        def put(frame, rows, vals):
            for c in cols:
                col = frame[c].to_numpy(dtype=object, copy=True)
                col[rows] = vals[c]
                try:
                    frame[c] = pd.Series(col, index=frame.index).astype(frame[c].dtype)
                except (TypeError, ValueError):
                    frame[c] = col

        def broken(frame, rows):
            """Rows breaking a rule or a key, and filled rows that are near copies."""
            b = bad_of(frame)
            if near_copy is not None and len(rows):
                b[rows] |= np.asarray(near_copy(frame.iloc[rows]), bool)
            return b

        def fill_round(df, bad, rows, donors):
            """One round: the rows take their donors' attributes; the fills that break a row go back."""
            vals = {c: df[c].to_numpy(dtype=object)[donors] for c in cols}
            snap = df

            def trial(mask):
                """The table before the round with the fills of `mask` applied and recomputed."""
                fr = snap.copy()
                put(fr, rows[mask], {c: v[mask] for c, v in vals.items()})
                _mark_fresh(fr, rows[mask])
                return self._computed(t, fr, out)
            keep = np.ones(len(rows), bool)
            cur = trial(keep)
            for _ in range(4):
                after = broken(cur, rows[keep])
                drop = keep & after[rows]
                new_break = after & ~bad
                if new_break.any():
                    # a fill broke a row that was valid: the fills sharing a unique key with it go
                    # back, or every fill of the round when none does (a group effect, a balance)
                    hits = self._key_hits(t, cur, new_break)[rows] & keep
                    drop |= hits if hits.any() else keep
                if not drop.any():
                    break
                keep &= ~drop
                if not keep.any():
                    break
                cur = trial(keep)
            else:
                keep[:] = False
            return (cur if keep.any() else df), rows[keep]

        def candidates():
            bad = bad_of(df)
            rows = np.flatnonzero(bad)
            good = np.flatnonzero(~bad)
            if near_copy is not None and len(good) and len(rows):
                good = good[~np.asarray(near_copy(df.iloc[good]), bool)]
            return bad, rows, good
        same_len = len(seg) == len(df)
        for k_try in range(tries):
            bad, rows, good = candidates()
            if not len(rows) or not len(good):
                break
            by_seg = pd.Series(good).groupby(seg[good]).apply(lambda x: x.to_numpy()) if same_len else {}
            donors = np.empty(len(rows), np.int64)
            for j, i in enumerate(rows):
                pool = by_seg.get(seg[i], good) if (k_try < tries // 2 and same_len) else good
                donors[j] = pool[int(rng.integers(len(pool)))]
            df, kept = fill_round(df, bad, rows, donors)
            filled_rows.append(kept)
        if screen is not None:
            bad, rows, good = candidates()
            rows = rows[:screen_rows]
            if len(rows) and len(good):
                found = np.full(len(rows), -1, np.int64)
                shuffled = rng.permutation(good)
                half = screen_max // 2
                keep_rng, keep_rm = self.rng, self.rm.rng
                self.rng = self.rm.rng = self._side_rng(1919, f"{t}/screen")
                try:
                    for j, i in enumerate(rows):
                        if same_len:
                            # up to half the budget from the row's segment, as in the random tries,
                            # the rest from the other segments
                            mine = shuffled[seg[shuffled] == seg[i]][:half]
                            other = shuffled[seg[shuffled] != seg[i]][:screen_max - len(mine)]
                            order = np.concatenate([mine, other])
                        else:
                            order = shuffled[:screen_max]
                        trial_rows = df.iloc[np.repeat(i, len(order))].reset_index(drop=True)
                        put(trial_rows, np.arange(len(order)),
                            {c: df[c].to_numpy(dtype=object)[order] for c in cols})
                        _mark_fresh(trial_rows, np.arange(len(order)))
                        fits = np.flatnonzero(~np.asarray(screen(self._computed(t, trial_rows, out)), bool))
                        if len(fits):
                            found[j] = order[fits[0]]
                finally:
                    self.rng, self.rm.rng = keep_rng, keep_rm
                if (found >= 0).any():
                    df, kept = fill_round(df, bad, rows[found >= 0], found[found >= 0])
                    filled_rows.append(kept)
                    self.sample_log.setdefault("donor_fill_screened", {})[t] = int(len(kept))
        done = np.concatenate(filled_rows) if filled_rows else np.zeros(0, np.int64)
        return df, int(len(done)), done

    def _group_level_columns(self, t):
        """Columns of table t whose value depends on other rows than its own: group effects, running
        balances, aggregates over children, stated distributions and sequences, and every derive
        rule reading one of them (a copy of one row cannot show their value in the table)."""
        T = self.spec["tables"][t]
        ctx = {g["column"] for g in T.get("group_effects") or [] if g.get("column")}
        ctx |= {c for c, cs in (T.get("columns") or {}).items()
                if isinstance(cs, dict) and (cs.get("distribution") or cs.get("type") == "sequence")}
        rules_t = [r for r in self.spec["rules"] if r["table"] == t]
        ctx |= {r["column"] for r in rules_t if r["type"] in ("cumulative", "aggregate") and r.get("column")}
        derives = [split_assignment(r["expr"]) for r in rules_t if r["type"] == "derive"]
        grew = True
        while grew:
            grew = False
            for lhs, rhs in derives:
                lhs = lhs.strip()
                if lhs not in ctx and names_in(rhs) & ctx:
                    ctx.add(lhs)
                    grew = True
        return ctx

    def _key_hits(self, f, df, rows):
        """Rows of fact f that share a declared unique key value with one of `rows` (a mask)."""
        T = self.spec["tables"][f]
        hit = np.zeros(len(df), bool)
        for cols in list(T.get("unique", [])) + [p["columns"] for p in T.get("partial_unique", [])]:
            if not all(c in df.columns for c in cols):
                continue
            kt = pd.Series(_tuple_frame([_keystr(df[c]) for c in cols]))
            hit |= kt.isin(set(kt[rows].dropna())).to_numpy() & kt.notna().to_numpy()
        return hit

    def _index_of(self, df, st, idx):
        """Partner row index of rows idx (occupancy facts keep their pair)."""
        k2 = pd.Index(_keystr(pd.Series(np.asarray(st["k2"], dtype=object))).to_numpy(dtype=object))
        return np.asarray(k2.get_indexer(_keystr(df[st["r2"]["child_key"]].iloc[idx]).to_numpy(dtype=object)), np.int64)

    def _fact_unique(self, f, df, ents):
        """Declared unique keys of a fact (full or filtered with 'where').  For a key
        made of the generating pair, the occupancy model draws M_ij = 1 + Poisson
        independently per present pair, so keeping one row of a pair is exactly
        conditioning on M_ij = 1 for the pairs the key covers.  For any other key the
        duplicates are dropped as a repair and counted."""
        T = self.spec["tables"][f]
        keys = [(u, None) for u in T.get("unique", [])] + [(p["columns"], p["where"]) for p in T.get("partial_unique", [])]
        if not keys or not len(df):
            return df
        drop = np.zeros(len(df), bool)
        for cols, where in keys:
            if not all(c in df.columns for c in cols):
                continue
            m = np.ones(len(df), bool) if where is None else \
                (check_mask(df, where, self._resolver(f, df, ents)) &
                 ~check_mask(df, f"not ({where})", self._resolver(f, df, ents)))
            m &= self._key_checked(f, df, cols)
            sub = df.loc[m & ~drop, cols].astype(object).where(df.loc[m & ~drop, cols].notna(), None)
            dup = sub.duplicated(keep="first")
            drop[np.flatnonzero(m & ~drop)[dup.to_numpy()]] = True
        if drop.any():
            self.sample_log["rows_removed_by_rules"][f"{f} (unique keys)"] = int(drop.sum())
            df = df[~drop].reset_index(drop=True)
        return df

    def _nested_consistency(self, f, df, ents, fact_rows):
        """Composite-key components that are lookups through another dimension
        (e.g. the cell's template) must agree with the parent row.  Pairs are
        independent given the parameters, so dropping the disagreeing ones is
        exact conditioning on the key constraint."""
        nest = self.fact_info[f]["nest"]
        st = fact_rows[nest["parent"]]
        keep = np.ones(len(df), bool)
        u = df["__anchor_row__"].to_numpy()
        for ck, pk in zip(nest["child_key"], nest["parent_key"]):
            if "." not in ck:
                continue
            vals = _keystr(pd.Series(self._resolver(f, df, ents)(ck).to_numpy(dtype=object))).to_numpy(dtype=object)
            want = _keystr(pd.Series(np.asarray(st["keycols"][pk], dtype=object)[u])).to_numpy(dtype=object)
            keep &= vals == want
        self.sample_log["rows_removed_by_rules"][f"{f}: composite key consistency"] = int((~keep).sum())
        return df[keep].reset_index(drop=True)

    def _fact_entity_state(self, f, df, ents):
        """If f is the parent of a nested fact, the segment and key columns of its rows."""
        if f not in self.fact_entity:
            return None
        bm = self.fact_block_map[f]
        z = np.array([bm.get(int(b), 0) for b in df["__blk__"].to_numpy()], dtype=np.int64)
        ref = getattr(self.fact_entity[f], "refined", None)
        if ref is not None and len(z):
            # refined segment of each new parent row, drawn within its block
            bos, w = ref["block_of_seg"], ref["w"]
            zr = np.zeros(len(z), dtype=np.int64)
            for b in np.unique(z):
                segs = np.flatnonzero(bos == b)
                rows = np.flatnonzero(z == b)
                if not len(segs):
                    continue
                pw = w[segs] / w[segs].sum()
                zr[rows] = segs[self.rng.choice(len(segs), size=len(rows), p=pw)]
            z = zr
        res = self._resolver(f, df, ents)
        keycols = {c: (res(c).to_numpy(dtype=object) if "." in c else df[c].to_numpy(dtype=object))
                   for c in self.fact_key_cols[f]}
        return {"z": z, "keycols": keycols}

    def _sample_poisson_pairs(self, rel, z1, z2, info, w1, w2, elig=None, f=None):
        rng = self.rng
        e1, e2 = rel.e1, rel.e2
        m_real = e2.counts()
        m_syn = np.bincount(z2, minlength=e2.K).astype(float)
        mem1 = [np.flatnonzero(z1 == k) for k in range(e1.K)]
        mem2 = [np.flatnonzero(z2 == l) for l in range(e2.K)]
        us, vs, bl = [], [], []
        if info.get("count_dp") or info.get("min_one"):
            # rows per anchor from the DP posterior (or 1 + Poisson when every anchor
            # has rows), then each row's partner segment
            # with probability proportional to its Poisson rate eta*_kl W2_l (given
            # the total, independent Poisson counts split multinomially)
            W2 = np.array([w2[m].sum() for m in mem2])
            ok2 = (W2 > 0) & (m_real > 0)
            rate = rel.eta * np.where(ok2, m_real / np.maximum(m_syn, 1), 0.0)[None, :] * W2[None, :]
            lam1 = (rel.eta * m_real[None, :]).sum(1)
            if elig is not None and info.get("count_dp"):
                law, p0 = self._dp_law(info["count_dp"], lam1, e1.K)
                n_u = self._anchor_thin(f, law(z1), z1, elig, e1.K, lambda rows: law(z1[rows]), p0)
            else:
                n_u = self._dp_counts(info["count_dp"], z1, lam1) if info.get("count_dp") else \
                    1 + rng.poisson(np.maximum(lam1[z1] - 1, 0))
            u = np.repeat(np.arange(len(z1)), n_u)
            v = np.zeros(len(u), dtype=np.int64)
            blk = np.zeros(len(u), dtype=np.int64)
            for k in np.unique(z1[u]):
                rows = np.flatnonzero(z1[u] == k)
                pk = rate[k]
                if pk.sum() <= 0:
                    pk = ok2.astype(float)
                ls = rng.choice(e2.K, size=len(rows), p=pk / pk.sum())
                for l in np.unique(ls):
                    rr = rows[ls == l]
                    pv = w2[mem2[l]] / W2[l]
                    v[rr] = mem2[l][rng.choice(len(pv), size=len(rr), p=pv)]
                    blk[rr] = k * e2.K + l
            perm = rng.permutation(len(u))
            return u[perm], v[perm], blk[perm]
        for k in range(e1.K):
            if not len(mem1[k]):
                continue
            W1 = w1[mem1[k]].sum()
            for l in range(e2.K):
                if not len(mem2[l]) or m_real[l] == 0:
                    continue
                eta_star = rel.eta[k, l] * m_real[l] / m_syn[l]      # scale rule, anchor = e1
                W2 = w2[mem2[l]].sum()
                N = rng.poisson(eta_star * W1 * W2)
                if not N:
                    continue
                pu = w1[mem1[k]] / W1
                pv = w2[mem2[l]] / w2[mem2[l]].sum()
                us.append(mem1[k][rng.choice(len(pu), size=N, p=pu)])
                vs.append(mem2[l][rng.choice(len(pv), size=N, p=pv)])
                bl.append(np.full(N, k * e2.K + l))
        u = np.concatenate(us) if us else np.zeros(0, dtype=np.int64)
        v = np.concatenate(vs) if vs else np.zeros(0, dtype=np.int64)
        blk = np.concatenate(bl) if bl else np.zeros(0, dtype=np.int64)
        perm = rng.permutation(len(u))
        return u[perm], v[perm], blk[perm]

    def _sample_occ(self, rel, z1, z2, groups=None, min_one=False, elig=None, f=None, elig2=None, rewire=None):
        """Draw the occupancy model: active anchors, present pairs, multiplicities.
        Structural blocks (p in {0, 1}) are kept as they are; other blocks follow
        the scale rule p* = min(1, p m_l / m*_l), so rows per anchor are preserved
        when the partner is resized.  With eligibility groups (g1, g2) only pairs
        of the same group are drawn (structural zeros, see OccRel).  With min_one
        (mandatory participation) the pairs of an active anchor are drawn
        conditioned on at least one being present: anchors left empty are redrawn
        (rejection); those still empty after 20 rounds are drawn by the exact
        sequential method (first_present).  Both are exact for the zero-truncated law.
        With a conditional inclusion rule on the partner (elig2) the excluded partner
        rows of block l had no pairs in the source, so the E_l eligible rows take the
        block's pairs: p* = min(1, p m_l / E*_l) on eligible rows only (Prop. anchorincl,
        partner side; the scale rule with E*_l in place of m*_l)."""
        rng = self.rng
        e1, e2 = rel.e1, rel.e2
        m_real = e2.counts()
        mem1 = [np.flatnonzero(z1 == k) for k in range(e1.K)]
        mem2 = [np.flatnonzero(z2 == l) for l in range(e2.K)]
        if elig2 is not None:
            mem2 = [J[elig2[J]] for J in mem2]
            self.sample_log.setdefault("partner_inclusion", {})[f] = {"excluded_rows": int((~elig2).sum())}
        m_syn = np.array([len(J) for J in mem2], dtype=float)
        ra = getattr(rel, "row_active", None)
        # rows of a copied anchor take part exactly when they did in the source
        if ra is not None and len(ra) == len(z1):
            active = ra.copy()
        elif elig is not None:
            # a conditional inclusion rule on the anchor: excluded rows are inactive and
            # the eligible rows of segment k active with pi_k m_k / E_k (the zero-mass
            # removal of _anchor_thin for a Bernoulli law), capped at 1
            m = np.bincount(z1, minlength=e1.K).astype(float)
            E = np.bincount(z1, weights=elig.astype(float), minlength=e1.K)
            pe = np.minimum(1.0, rel.pi * m / np.maximum(E, 1e-300))
            active = elig & (rng.random(len(z1)) < pe[z1])
            self.sample_log.setdefault("anchor_inclusion", {})[f] = {
                "excluded_rows": int((~elig).sum()),
                "segments_short": int(((rel.pi * m > E + 1e-9) & (m > 0)).sum())}
        else:
            active = rng.random(len(z1)) < rel.pi[z1]
        if min_one and not (ra is not None and len(ra) == len(z1)):
            # mandatory participation: every source anchor row has rows, so every (eligible) anchor
            # row is active.  The activity share pi drawn from its Beta posterior is below 1 even when
            # all n source rows are active (mean (a + n) / (a + b + n)), which left about one row per
            # segment without rows: an order header without lines.  The draw above still runs, so
            # the random stream is the same as before for every other row.
            active = elig.copy() if elig is not None else np.ones(len(z1), bool)
        us, vs, bl = [], [], []

        def split(idx, g):
            if groups is None:
                return {None: idx}
            gi = groups[g][idx]
            o = np.argsort(gi, kind="stable")
            val, start = np.unique(gi[o], return_index=True)
            return dict(zip(val.tolist(), np.split(idx[o], start[1:])))
        parts2 = [split(J, 1) for J in mem2]

        def draw(sel):
            for k in range(e1.K):
                A = mem1[k][sel[mem1[k]]]
                if not len(A):
                    continue
                parts1 = split(A, 0)
                for l in range(e2.K):
                    p = rel.p[k, l]
                    if not len(mem2[l]) or p <= 0 or m_real[l] == 0:
                        continue
                    if p < 1:
                        p = min(1.0, p * m_real[l] / m_syn[l])
                    for g, Ag in parts1.items():
                        J = parts2[l].get(g)
                        if J is None or not len(J):
                            continue
                        if p >= 1:
                            ii, jj = np.repeat(Ag, len(J)), np.tile(J, len(Ag))
                        else:
                            ii, jj = _bernoulli_grid(Ag, J, p, rng)
                        if not len(ii):
                            continue
                        us.append(ii)
                        vs.append(jj)
                        bl.append(np.full(len(ii), k * e2.K + l))
        def first_present(rows):
            """Exact draw of an anchor's pairs given at least one, for anchors that
            rejection left empty (rates near zero).  Blocks are taken in a fixed
            order: the first non-empty block l* has probability
            (1 - P0_l*) prod_{l < l*} P0_l / (1 - P0); its count is binomial
            truncated at zero, later blocks are unconditioned binomials, and the
            partners are chosen uniformly within each block."""
            from scipy.stats import binom
            g1 = groups[0] if groups is not None else None
            for i in rows:
                k = z1[i]
                blocks = []
                for l in range(e2.K):
                    p = rel.p[k, l]
                    if not len(mem2[l]) or p <= 0 or m_real[l] == 0:
                        continue
                    if p < 1:
                        p = min(1.0, p * m_real[l] / m_syn[l])
                    J = parts2[l].get(g1[i] if g1 is not None else None)
                    if J is None or not len(J):
                        continue
                    blocks.append((l, J, p))
                if not blocks:
                    continue
                lp0 = np.array([len(J) * np.log1p(-min(p, 1 - 1e-15)) if p < 1 else -np.inf for _, J, p in blocks])
                w = -np.expm1(lp0) * np.exp(np.concatenate([[0.0], np.cumsum(lp0)[:-1]]))
                first = rng.choice(len(blocks), p=w / w.sum())
                for b, (l, J, p) in enumerate(blocks):
                    if b < first:
                        continue
                    m = len(J)
                    if b == first and p < 1:
                        pm = binom.pmf(np.arange(1, m + 1), m, p)
                        x = 1 + rng.choice(m, p=pm / pm.sum())
                    else:
                        x = m if p >= 1 else rng.binomial(m, p)
                    if x:
                        jj = rng.choice(J, size=x, replace=False)
                        us.append(np.full(x, i))
                        vs.append(jj)
                        bl.append(np.full(x, k * e2.K + l))

        draw(active)
        if min_one:
            n_occ = int(_setting(self, "repair", "occupancy_rounds", 20))
            for r in range(n_occ + 1):
                has = np.zeros(len(z1), bool)
                for ii in us:
                    has[ii] = True
                need = active & ~has
                if not need.any():
                    break
                if r < n_occ:
                    draw(need)
                else:
                    first_present(np.flatnonzero(need))
            has = np.zeros(len(z1), bool)
            for ii in us:
                has[ii] = True
            left = int((active & ~has).sum())
            if left:
                # anchors whose segment has no partner block to draw from (every rate 0, or no eligible
                # partner row): reported, never hidden
                self.sample_log.setdefault("participation_unmet", {})[f] = left
        u = np.concatenate(us) if us else np.zeros(0, dtype=np.int64)
        v = np.concatenate(vs) if vs else np.zeros(0, dtype=np.int64)
        blk = np.concatenate(bl) if bl else np.zeros(0, dtype=np.int64)
        if rewire is not None and len(u):
            # pairs of complete blocks (p = 1, e.g. every product on every date) are
            # structural: they and the segments they touch keep the occupancy draw
            free = rel.p.reshape(-1)[blk] < 1
            if free.all():
                u, v, blk = rewire(u, v, blk, None)
            elif free.any():
                skip = (set((blk[~free] // e2.K).tolist()), set((blk[~free] % e2.K).tolist()))
                uf, vf, bf = rewire(u[free], v[free], blk[free], skip)
                u, v, blk = np.concatenate([u[~free], uf]), np.concatenate([v[~free], vf]), \
                    np.concatenate([blk[~free], bf])
        mb = rel.mult_by
        if mb != "none" and len(u):
            if mb == "partner":
                mu = rel.mu[blk % e2.K]
            elif mb == "anchor":
                mu = rel.mu[blk // e2.K]
            else:
                mu = rel.mu.reshape(-1)[blk]
            rep = 1 + rng.poisson(mu)
            u, v, blk = np.repeat(u, rep), np.repeat(v, rep), np.repeat(blk, rep)
        perm = rng.permutation(len(u))
        return u[perm], v[perm], blk[perm]

    def _dp_counts(self, dp, z, lam):
        """Rows per anchor from the DP posterior predictive of each segment's count
        distribution: with probability n/(n+a) a Bayesian-bootstrap draw from the
        observed counts, otherwise a draw from the Poisson base measure."""
        rng = self.rng
        out = np.zeros(len(z), dtype=np.int64)
        for k in np.unique(z):
            idx = np.flatnonzero(z == k)
            obs = dp["counts"][k] if k < len(dp["counts"]) else np.zeros(0, np.int64)
            n, a = len(obs), dp["a"]
            from_obs = rng.random(len(idx)) < n / (n + a) if n else np.zeros(len(idx), bool)
            if n:
                w = self._bb(("dp", id(dp), int(k)), n, rng)
                out[idx[from_obs]] = obs[rng.choice(n, size=from_obs.sum(), p=w)]
            mn = dp.get("min", 0)
            out[idx[~from_obs]] = mn + rng.poisson(max(lam[k] - mn, 0.0), size=(~from_obs).sum())
        return out

    # ---- finishing: lookups, rules, text, pii
    def _finish(self, t, df, z, out):
        rng = self.rng
        T = self.spec["tables"][t]
        n = len(df)
        groups = df.pop("__group__").to_numpy() if "__group__" in df else (z if z is not None else np.zeros(n, int))
        seg = df.pop("__seg__").to_numpy() if "__seg__" in df else (z if z is not None else np.zeros(n, int))
        anchors = df.pop("__anchor_row__").to_numpy() if "__anchor_row__" in df else None
        if "__blk__" in df:
            df.pop("__blk__")
        if t in self.copied:
            self.sample_log["rule_violations"][t] = {}
            return df[[c for c in T["columns"]]]
        cons = self.cons.get(t, {})
        tm = self.tm[t]
        df = self._computed(t, df, out)
        viol = {}
        arules = cons.get("attr_rules", [])
        # unique keys of an entity made only of modelled attribute columns (a product
        # code with its version date): later duplicates are redrawn from their own
        # conditional like rule violations (keys over links are handled in
        # _constrain_entity, keys of facts in _refill)
        akeys = [u for u in T.get("unique", []) if T["role"] != "fact" and u and all(c in tm.out_cols for c in u)]
        # keys over links and attributes (kept by the link moves): attribute redraws keep them too
        akeys += [u for u in cons.get("unique", []) if T["role"] != "fact" and not set(u) <= {r["child_key"] for r in self.fk[t]}]
        # an entity's rows whose attributes are redrawn must keep the link rules that read
        # those attributes (the customer active on the order date): rejection on all of them
        # columns a redraw changes: the modelled attributes and the derived columns computed from them
        # (a date offset from another: storetime = starttime + offset), so a link rule that reads a
        # derived date is enforced like one that reads the attribute (Prop. 1917)
        dep = set(tm.out_cols)
        derives = [split_assignment(r_["expr"]) for r_ in self.spec["rules"] if r_["table"] == t and r_["type"] == "derive"]
        grew = True
        while grew:
            grew = False
            for lhs_, rhs_ in derives:
                lhs_ = lhs_.strip()
                if lhs_ not in dep and names_in(rhs_) & dep:
                    dep.add(lhs_)
                    grew = True
        # 2.3: link rules naming a modelled column, checked when rows are redrawn for attribute rules
        # or keys.  on (default): a link rule reading a derived column starts the redraw too, and every
        # link rule reading a column the redraw changes (modelled or derived) is then checked
        krs = cons.get("key_rules", []) if T["role"] != "fact" else []
        reads = dep if _setting(self, "rules", "derived_link_rules", "on") == "on" else set(tm.out_cols)
        start = arules or akeys or any(names_in(r_["expr"]) & (reads - set(tm.out_cols)) for r_ in krs)
        xrules = [r_ for r_ in krs if names_in(r_["expr"]) & reads] if start else []

        # near-copy guard (G3): rows whose attributes are redrawn here must not become
        # near copies, so the guard joins the rejection for those rows only
        ncg = self._near_copy_guard(t) if T["role"] != "fact" else None
        redrawn = np.zeros(len(df), bool)
        # the near-copy budget (privacy.near_copy_rounds), and at most half the rule
        # rounds, so the rounds after it enforce the rules and keys alone
        nc_rounds = min(int((self.cfg.get("privacy") or {}).get("near_copy_rounds", 20)),
                        int(self.cfg["rules"]["max_rejection_rounds"]) // 2)
        rounds = 0
        nc_active = set()                # rule rounds in which the near-copy rejection ran
        fb_vals = {}                     # whole rows, hidden draws included (restored as they were)
        has_fb = np.zeros(len(df), bool)
        nc_base = df[ncg.cols].astype(object).where(df[ncg.cols].notna(), None) if ncg is not None else None

        def touched(frame):
            # rows redrawn here, and rows whose guard columns changed through them
            # (a group effect recomputed by _computed)
            if nc_base is None:
                return redrawn
            cur = frame[ncg.cols].astype(object).where(frame[ncg.cols].notna(), None)
            return redrawn | (cur.to_numpy() != nc_base.to_numpy()).any(axis=1)

        def attr_bad(frame, nc=True):
            ok = np.ones(len(frame), bool)
            res_ = self._resolver(t, frame, out)
            for r_ in arules + xrules:
                ok &= check_mask(frame, r_["expr"], res_)
            for u in akeys:
                sub = frame[u].astype(object)
                sub = sub.where(sub.notna(), None)
                ok &= ~(sub.duplicated(keep="first").to_numpy() & sub.notna().all(axis=1).to_numpy())
            if nc and ncg is not None and redrawn.any() and rounds < nc_rounds:
                nc_active.add(rounds)
                ri = np.flatnonzero(touched(frame))
                ok[ri] &= ~ncg.near_copies(frame.iloc[ri])
            return ~ok
        if arules or akeys or xrules:
            # rejection on the attributes jointly for all attribute rules (each redraw
            # is from the row's own conditional, so the accepted law is Q(x | rules))
            bad = attr_bad(df)
            rounds = 0
            while bad.any() and rounds < self.cfg["rules"]["max_rejection_rounds"] and tm.out_cols:
                idx = np.flatnonzero(bad)
                if ncg is not None:
                    # rows redrawn only for being near copies keep their rule- and
                    # key-valid values as a fallback (restored below if the budget ends
                    # on a redraw that breaks a rule)
                    ok_rule = idx[~attr_bad(df, nc=False)[idx]]
                    for c in df.columns:
                        if c not in fb_vals:
                            fb_vals[c] = np.empty(len(df), dtype=object)
                        fb_vals[c][ok_rule] = df[c].astype(object).to_numpy()[ok_rule]
                    has_fb[ok_rule] = True
                redrawn[idx] = True
                gv = getattr(self, "_given", {}).get(t)
                fam_r = ord_r = sib = None
                if tm.uses_family and anchors is not None:
                    # contract 1.1: redrawn rows keep their family and are drawn given its kept rows
                    fam_r, ord_r, sib = self._family_redraw(t, df, anchors, idx, tm, groups)
                new = tm.sample(groups[idx], rng, gv.iloc[idx] if gv is not None else None, family=fam_r,
                                order=ord_r, siblings=sib, position=idx if sib is not None else None)
                for c in tm.out_cols:
                    col = df[c].astype(object).to_numpy(copy=True)
                    col[idx] = new[c].to_numpy(dtype=object)
                    try:
                        df[c] = pd.Series(col, index=df.index).astype(df[c].dtype)
                    except (TypeError, ValueError):
                        df[c] = col
                if self.code_links.get(t):
                    # a redrawn code link is a text level: back to the code row's key before rules and
                    # unique checks compare it with the kept rows' keys
                    df = self._code_link_keys(t, df, out)
                _mark_fresh(df, idx)
                df = self._computed(t, df, out)
                bad = attr_bad(df)
                rounds += 1
            if bad.any() and tm.out_cols:
                # the rows the rejection rounds left breaking a rule: a categorical level that
                # makes them valid (Prop. 1890; synthesis.rules.categorical_repair)
                n_bad = int(bad.sum())
                before = attr_bad(df, nc=False)
                df, rep, old_vals = self._categorical_repair(t, df, out, arules + xrules, seg, tm, akeys, ncg)
                if len(rep):
                    # the whole table recomputed (soft rules, group effects); a repaired row that
                    # then breaks a rule or a unique key gets its earlier values back, and if a
                    # row valid before the repair breaks one through a group effect of the
                    # repaired rows, every repair is undone (the table is left as rejection left it)
                    df = self._computed(t, df, out)
                    after = attr_bad(df, nc=False)
                    peers = after & ~before
                    peers[rep] = False
                    back = rep if peers.any() else rep[after[rep]]
                    if len(back):
                        df = self._computed(t, self._undo_repair(df, back, old_vals), out)
                    kept = np.setdiff1d(rep, back)
                    redrawn[kept] = True            # their anchored links follow below
                    self.sample_log.setdefault("categorical_repair", {})[t] = {
                        "rows": n_bad, "repaired": int(len(kept)), "share": round(len(kept) / max(len(df), 1), 6)}
            if (bad.any() and tm.out_cols and self.spec["tables"][t].get("role") != "fact"
                    and _setting(self, "rules", "donor_fill", "off") == "on"):
                # entity rows still breaking a rule: the attributes of a valid row of their segment
                # (rules.donor_fill, Prop. 1919; the entity form of Prop. 1916; facts have their own
                # donor fill, which also checks their unique keys).  The anchors of anchored links
                # keep the row's values, so its links (and the rules read through them) stay as checked
                bad = attr_bad(df, nc=False)
                if bad.any():
                    def rule_bad(frame):
                        # the rules alone (no keys): a donor screened on copies of one row
                        ok_ = np.ones(len(frame), bool)
                        res_ = self._resolver(t, frame, out)
                        for r_ in arules + xrules:
                            ok_ &= check_mask(frame, r_["expr"], res_)
                        return ~ok_
                    ctx = self._group_level_columns(t)
                    screenable = not any(names_in(r_["expr"]) & ctx for r_ in arules + xrules)
                    df, filled, _ = self._entity_donor_fill(
                        t, df, out, seg, tm, lambda fr: attr_bad(fr, nc=False),
                        near_copy=None if ncg is None else ncg.near_copies,
                        fixed=[r["anchor"] for r in self.fk[t] if r.get("anchor")],
                        screen=rule_bad if screenable else None)
                    if filled:
                        self.sample_log.setdefault("donor_fill", {})[t] = filled
            if ncg is not None and has_fb.any():
                back = np.flatnonzero(attr_bad(df, nc=False) & has_fb)
                if len(back):
                    # the whole stashed row, with its hidden draws and their flag, so the
                    # recompute reproduces the rule-valid values instead of drawing again
                    for c in fb_vals:
                        if c not in df.columns:
                            continue
                        col = df[c].astype(object).to_numpy(copy=True)
                        col[back] = fb_vals[c][back]
                        try:
                            df[c] = pd.Series(col, index=df.index).astype(df[c].dtype)
                        except (TypeError, ValueError):
                            df[c] = col
                    df = self._computed(t, df, out)
                    log_r = self.sample_log.setdefault("near_copies", {}).setdefault(t, {
                        "rows": int(len(df)), "near_copies": 0, "redrawn": 0, "kept": 0, "rounds": 0,
                        "ratio": ncg.rho})
                    log_r["restored_after_rules"] = int(len(back))
                    # rechecked after the recompute (rules and keys): expected 0
                    log_r["restored_still_bad"] = int(attr_bad(df, nc=False)[back].sum())
            anch = [r for r in self.fk[t] if r.get("anchor") and r["anchor"] in df.columns]
            if redrawn.any() and anch and z is not None:
                # rows whose attributes were redrawn: their anchored links (the area of
                # the new country) are drawn again from the new anchor values
                idx = np.flatnonzero(redrawn)
                strat_by = set(self.strata_info.get(t, {}).get("by", []))
                for r in anch:
                    p_ = r["parent"]
                    if r["child_key"] in strat_by:
                        df[r["anchor"]] = self._anchor_from_key(r, df, out)
                        continue
                    col = df[r["child_key"]].astype(object).to_numpy(copy=True)
                    col[idx] = self._choose_anchored(self.edge_info[r["name"]], np.asarray(z)[idx], self._zs[p_],
                                                     out[p_][self.spec["tables"][p_]["primary_key"]].to_numpy(),
                                                     self._wcache, r, df[r["anchor"]].to_numpy(dtype=object)[idx],
                                                     out[p_])
                    df[r["child_key"]] = col
                df = self._computed(t, df, out)
            res_ = self._resolver(t, df, out)
            for r in arules:
                viol[r["expr"]] = int((~check_mask(df, r["expr"], res_)).sum())
        if ncg is not None:
            # the log describes the rows emitted: near copies among the final attributes,
            # after rule redraws and group effects (computed columns)
            kept_final = int(ncg.near_copies(df).sum())
            log_all = self.sample_log.setdefault("near_copies", {})
            if t in log_all or kept_final or redrawn.any():
                log_nc = log_all.setdefault(t, {
                    "rows": int(len(df)), "near_copies": 0, "redrawn": 0, "kept": 0, "rounds": 0, "ratio": ncg.rho})
                if redrawn.any():
                    log_nc["redrawn_by_rules"] = int(redrawn.sum())
                    log_nc["changed_by_rules"] = int(touched(df).sum())
                    log_nc["near_copy_rule_rounds"] = len(nc_active)
                log_nc["kept"] = kept_final
            elif not log_all:
                self.sample_log.pop("near_copies")
        if T["role"] == "fact" and cons.get("key_rules") and t not in self.fact_entity:
            # rows still invalid after the per-row redraws of _refill: removed and reported
            keep = np.ones(len(df), bool)
            for r in cons["key_rules"]:
                keep &= check_mask(df, r["expr"], self._resolver(t, df, out))
            if (~keep).any():
                self.sample_log["rows_removed_by_rules"][t] = int((~keep).sum())
                df = df[keep].reset_index(drop=True)
                seg = seg[keep]
                groups = np.asarray(groups)[keep]
                gv_ = getattr(self, "_given", {}).get(t)
                if gv_ is not None and len(gv_) == len(keep):
                    self._given[t] = gv_.iloc[np.flatnonzero(keep)].reset_index(drop=True)
                n = len(df)
                self._sequences(t, df)
        if cons.get("late_rules") and T["role"] == "fact":
            # the rows' generator groups, for the redraws of late rules after the aggregates
            self.__dict__.setdefault("_late_groups", {})[t] = np.asarray(groups)
        for r in cons.get("key_rules", []) + cons.get("anchor_rules", []):
            viol[r["expr"]] = int((~check_mask(df, r["expr"], self._resolver(t, df, out))).sum())
        self.sample_log["rule_violations"][t] = viol
        for c, cs in T["columns"].items():
            if c in df.columns:
                continue
            if cs["type"] == "id" and (t, c) in self.pii:
                df[c] = _unique_codes(self.pii[(t, c)], n, rng, rounds=int(_setting(self, "repair", "unique_code_rounds", 50)))
            elif cs["type"] == "id":
                df[c] = np.arange(1, n + 1)
            elif cs["type"] == "text" and isinstance(self.text[(t, c)], _textgen.TextColumn):
                tcol = self.text[(t, c)]
                df[c] = tcol.generate(df, None if tcol.cols else seg, rng)
                self.sample_log["text_rejections"][f"{t}.{c}"] = tcol.last_rejected
            elif cs["type"] == "text":
                tmod = self.text[(t, c)]
                o = cs.get("text") or {}
                classes = df[o["condition_on"]].astype(str).tolist() if o.get("condition_on") else [str(s) for s in seg]
                df[c] = tmod.generate(classes, rng)
                self.sample_log["text_rejections"][f"{t}.{c}"] = tmod.last_rejected
            elif cs["type"] == "pii":
                df[c] = self.pii[(t, c)].generate(n, rng)
            elif cs["type"] == "constant":
                val, q = self.pii[(t, c)][1], (self.pii[(t, c)] + (1.0,))[2]
                if val is None or q >= 1.0:
                    df[c] = val
                else:
                    # own stream (as binary columns): the data stream draws as before
                    held = _binary.stream(rng, t, c + "\x1fconstant").random(n) < q
                    df[c] = pd.Series(np.where(held, val, None), index=df.index, dtype=object)
            elif cs["type"] == "binary" and isinstance(self.pii.get((t, c)), _binary.BinaryColumn):
                # own stream: the data stream (and so every other column) draws as without it
                df[c] = self.pii[(t, c)].generate(n, _binary.stream(rng, t, c), getattr(self, "_mode", "draw"))
            elif cs["type"] == "binary":
                df[c] = None          # synthesis.binary.generator: none (2.1)
            else:
                df[c] = None          # filled by an aggregate rule
        # hidden draws stay with the frame until sample() ends (an SCD recompute reuses them)
        return df[[c for c in T["columns"]] + _hidden_cols(df)]

    def _fit_soft(self, tables):
        """Soft rules y = f(x) that hold on most rows: a Bayesian mixture

            z ~ Bernoulli(lambda),  lambda ~ Beta(1 + holds, 1 + violations),
            y = f(x) if z = 1;  otherwise f(x) + d with d from a Dirichlet(counts + 1/2)
            posterior over the observed offsets (violation: offset), or the modelled
            value (violation: model).

        lambda and the offset weights are drawn once per dataset."""
        self.soft = {}
        for _i, r in enumerate(self.spec["rules"]):
            if r["type"] != "soft" or r["table"] not in tables:
                continue
            t = r["table"]
            df = tables[t]
            lhs, _ = split_assignment(r["expr"])
            ctype = self.spec["tables"][t]["columns"].get(lhs, {}).get("type")
            try:
                _, fx = derive_values(df, r["expr"], self._resolver(t, df, tables), ctype)
            except (KeyError, SpecError):
                continue
            y = pd.to_numeric(df[lhs], errors="coerce").to_numpy(dtype=float) if ctype in ("integer", "float") else None
            if y is not None:
                fx = pd.to_numeric(pd.Series(np.asarray(fx, dtype=object)), errors="coerce").to_numpy(dtype=float)
                ok = ~np.isnan(y) & ~np.isnan(fx)
                hold = ok & (np.abs(y - fx) <= (r.get("tolerance") or 1e-9))
                off = (y - fx)[ok & ~hold]
            else:
                ok = df[lhs].notna().to_numpy()
                hold = ok & (df[lhs].astype(str).to_numpy() == pd.Series(fx).astype(str).to_numpy())
                off = np.zeros(0)
            h, v = int(hold.sum()), int((ok & ~hold).sum())
            vals, cnt = np.unique(off, return_counts=True) if len(off) else (np.zeros(0), np.zeros(0))
            viol = r.get("violation", "offset")
            if viol == "offset" and (y is None or len(vals) == 0 or len(vals) > 50):
                viol = "model"          # free text or diffuse offsets: the modelled value
            st = {"lhs": lhs, "ctype": ctype, "holds": h, "violations": v, "violation": viol,
                  "offsets": vals, "counts": cnt.astype(float), "rule": r}
            if h + v == 0:          # column not in the source: the declared share, fixed
                st["holds"], st["violations"] = float(r["holds"]) * 1e6, (1 - float(r["holds"])) * 1e6

            def draw(rng, st=st):
                st["lam"] = float(rng.beta(1 + st["holds"], 1 + st["violations"]))
                st["w"] = rng.dirichlet(st["counts"] + 0.5) if len(st["counts"]) else None
            self._register(draw)
            self.soft.setdefault(t, []).append(st)
            self.log["decisions"].setdefault(t, {})[f"soft rule {r['expr']}"] = (
                f"holds on {h} of {h + v} source rows; violations: {viol}"
                + (f" ({len(vals)} offsets)" if viol == "offset" else ""))

    def _apply_soft(self, t, df, out):
        """Soft rules of t on a finished frame.  Each row's indicator z (and offset)
        is drawn once and kept in a hidden column, so recomputing after attribute
        redraws re-applies the same choice."""
        rng = self.rng
        for st in getattr(self, "soft", {}).get(t, []):
            lhs = st["lhs"]
            try:
                _, fx = derive_values(df, st["rule"]["expr"], self._resolver(t, df, out), st["ctype"])
            except KeyError:
                continue
            zc, dc = f"__soft_z_{lhs}", f"__soft_d_{lhs}"
            rows = _fresh_rows(df, zc)
            if rows.any():
                n = int(rows.sum())
                zv = df[zc].to_numpy(dtype=bool, copy=True) if zc in df.columns else np.zeros(len(df), bool)
                zv[rows] = rng.random(n) < st["lam"]
                df[zc] = zv
                if st["violation"] == "offset" and st["w"] is not None:
                    dv = df[dc].to_numpy(copy=True) if dc in df.columns else \
                        np.zeros(len(df), dtype=np.asarray(st["offsets"]).dtype)
                    dv[rows] = st["offsets"][rng.choice(len(st["offsets"]), size=n, p=st["w"])]
                    df[dc] = dv
            z = df[zc].to_numpy(dtype=bool)
            fx = np.asarray(fx, dtype=object)
            new = df[lhs].to_numpy(dtype=object, copy=True)
            if st["ctype"] in ("integer", "float"):
                fxn = pd.to_numeric(pd.Series(fx), errors="coerce").to_numpy(dtype=float)
                new[z] = fxn[z]
                if dc in df.columns:
                    nz = ~z & ~np.isnan(fxn)
                    new[nz] = fxn[nz] + df[dc].to_numpy(dtype=float)[nz]
                vals = pd.to_numeric(pd.Series(new), errors="coerce")
                df[lhs] = vals.round().astype("Int64") if st["ctype"] == "integer" else vals
            else:
                new[z] = fx[z]
                df[lhs] = new
        return df

    def _after_map(self, t, df, cols, out):
        """After a scenario's marginal map of cols of table t: the derive and
        cumulative rules that read them are computed again (in rule order, so chains
        follow), and the rows
        breaking a check rule that reads them are counted.  Returns (df, recomputed
        columns, rule violations)."""
        changed, redone, bad = set(cols), [], 0
        for r in self.spec["rules"]:
            if r["table"] != t:
                continue
            if r["type"] == "cumulative":
                # a running balance whose step reads a mapped column follows it
                if r["column"] in cols or r["column"] not in df.columns or \
                        not ({n.split(".")[0] for n in names_in(str(r.get("step", "")))} & changed):
                    continue
                df = self._cumulative(t, df, r, out)    # keeps the run's floor choice
                changed.add(r["column"])
                redone.append(r["column"])
                continue
            if r["type"] != "derive":
                continue
            lhs, rhs = split_assignment(r["expr"])
            if lhs in cols or lhs in self.late.get(t, ()) or \
                    not ({n.split(".")[0] for n in names_in(rhs)} & changed):
                continue
            df = self._apply_derive(t, df, r, out)
            changed.add(lhs)
            redone.append(lhs)
        res = self._resolver(t, df, out)
        for r in self.spec["rules"]:
            if r["table"] == t and r["type"] == "check" and {n.split(".")[0] for n in names_in(r["expr"])} & changed:
                bad += int((~rule_ok(df, r, res, self.spec["tables"][t].get("primary_key"))).sum())
        return df, redone, bad

    def _categorical_repair(self, t, df, out, rules, seg, tm, akeys=(), ncg=None):
        """Rows still breaking a check rule after synthesis.rules.max_rejection_rounds (Prop. 1890).

        Rejection draws each row from Q(row | rules) but stops after a fixed number of rounds, so a
        row whose conditional gives the valid region a small mass can end the budget invalid: a
        status or flag set by a threshold on a date or amount (a return flag once the receipt date
        passes a cut-off, a status from an age) that the model reaches only through its segments.
        For such a row, a categorical column the broken rule reads and the table's model draws is
        given, among the levels the table's valid rows hold, one that makes every attribute rule
        hold. The level is drawn with the frequencies it has among the valid rows of the row's own
        segment (all valid rows when the segment has none of the allowed levels): Q(level | segment,
        valid) with the other columns held, a Gibbs step on that column for the few rows the
        rejection could not place.  Columns in a unique key (of an entity or a fact) or the anchor of
        a link, with more than rules.rake_max_levels levels, or whose change makes the row a near
        copy are not used.  Returns the frame, the positions of the changed rows and their earlier
        values of the changed columns (the caller recomputes the table and puts back a row that
        then breaks a rule or key)."""
        none = (df, np.zeros(0, np.int64), {})
        mode = self.cfg["rules"].get("categorical_repair", "on")
        if not rules or ({True: "on", False: "off"}.get(mode, mode) if isinstance(mode, bool) else str(mode)) != "on":
            return none
        T = self.spec["tables"][t]
        C = T["columns"]
        # columns of any unique key (entity keys over attributes, and a fact's own unique and
        # partial unique keys, which _refill enforces before this step) and link anchors stay
        blocked = {c for u in akeys for c in u} | {r["anchor"] for r in self.fk[t] if r.get("anchor")}
        blocked |= {c for u in T.get("unique", []) or [] for c in u}
        blocked |= {c for p_ in T.get("partial_unique", []) or [] for c in p_.get("columns", [])}
        derives = [r for r in self.spec["rules"] if r["table"] == t and r["type"] == "derive"
                   and split_assignment(r["expr"])[0] not in self.late[t]]
        computed = [c for c in self.lookups[t] if c in df.columns] + \
            [split_assignment(r["expr"])[0] for r in derives if split_assignment(r["expr"])[0] in df.columns]

        def failing(frame):
            res_ = self._resolver(t, frame, out)
            ok = np.ones(len(frame), bool)
            for r_ in rules:
                ok &= check_mask(frame, r_["expr"], res_)
            return ~ok

        def recompute(sub):
            # the values computed from the row (lookups, derived columns), as the late redraw does
            rs = self._resolver(t, sub, out)
            for c in self.lookups[t]:
                sub[c] = lookup_column(self.spec, t, c, sub, out, rs)
            for r_ in derives:
                sub = self._apply_derive(t, sub, r_, out)
            return sub

        bad = failing(df)
        if not bad.any():
            return none
        maxl = int(self.cfg["rules"].get("rake_max_levels", 50))
        used = set().union(*(names_in(r_["expr"]) for r_ in rules))
        cand = [c for c in tm.out_cols if c in used and c not in blocked and c in df.columns
                and (C.get(c) or {}).get("type") in ("categorical", "boolean")]
        seg = np.asarray(seg)
        rng = self.rng
        changed, old = [], {}
        for c in cand:
            idx = np.flatnonzero(bad)
            if not len(idx):
                break
            good = ~bad
            vals = df[c].to_numpy(dtype=object)
            levels = pd.unique(pd.Series(vals[good]).dropna())
            if not len(levels) or len(levels) > maxl:
                continue
            valid = np.zeros((len(idx), len(levels)), bool)
            subs = []
            for j, lv in enumerate(levels):
                sub = df.iloc[idx].copy()
                col_ = pd.Series([lv] * len(idx), index=sub.index, dtype=object)
                try:
                    sub[c] = col_.astype(df[c].dtype)
                except (TypeError, ValueError):
                    sub[c] = col_
                sub = recompute(sub)
                ok = ~failing(sub)
                if ncg is not None and ok.any():
                    ok[ok] &= ~ncg.near_copies(sub.iloc[np.flatnonzero(ok)])
                valid[:, j] = ok
                subs.append(sub)
            rows = np.flatnonzero(valid.any(1))
            if not len(rows):
                continue
            # weights: each level's count among the valid rows of the row's segment, else of all valid rows
            code = pd.Index(levels).get_indexer(pd.Series(vals[good], dtype=object))
            sg = seg[good]
            keep = code >= 0
            marg = np.bincount(code[keep], minlength=len(levels)).astype(float)
            need = seg[idx[rows]]
            m = keep & np.isin(sg, need)
            counts = {}
            if m.any():
                tab = pd.Series(1, index=pd.MultiIndex.from_arrays([sg[m], code[m]])).groupby(level=[0, 1]).sum()
                for (g, k), n_ in tab.items():
                    counts.setdefault(g, np.zeros(len(levels)))[k] = n_
            W = np.stack([counts.get(g, np.zeros(len(levels))) for g in need]) * valid[rows]
            empty = W.sum(1) <= 0
            W[empty] = marg * valid[rows][empty]
            empty = W.sum(1) <= 0
            W[empty] = valid[rows][empty]
            cum = np.cumsum(W / W.sum(1, keepdims=True), axis=1)
            pick = np.minimum((cum < rng.random(len(rows))[:, None]).sum(1), len(levels) - 1)
            pos = idx[rows]
            for col in [c] + computed:
                if col not in old:
                    old[col] = {}
                for p_ in pos:
                    old[col].setdefault(int(p_), df[col].iat[p_])
            for j in np.unique(pick):
                at = rows[pick == j]
                src = subs[j]
                for col in [c] + computed:
                    jc = df.columns.get_loc(col)
                    for r_, v in zip(idx[at], src[col].to_numpy(dtype=object)[at]):
                        df.iat[int(r_), jc] = v
            changed.append(pos)
            bad[pos] = False
        if not changed:
            return none
        return df, np.unique(np.concatenate(changed)), old

    def _undo_repair(self, df, back, old):
        """Rows back get the values they had before _categorical_repair."""
        for col, vals in old.items():
            jc = df.columns.get_loc(col)
            for p_ in back:
                if int(p_) in vals:
                    df.iat[int(p_), jc] = vals[int(p_)]
        return df

    def _apply_derive(self, t, df, rule, out):
        lhs, _ = split_assignment(rule["expr"])
        ctype = self.spec["tables"][t]["columns"].get(lhs, {}).get("type")
        lhs, vals = derive_values(df, rule["expr"], self._resolver(t, df, out), ctype)
        d = getattr(self, "derive_decimals", {}).get((t, lhs))
        if d is not None and ctype == "float":
            # stored to the source's precision (money to 4 decimals): the value the
            # database would hold, within the rule's tolerance of the exact product
            vals = np.round(pd.to_numeric(pd.Series(np.asarray(vals, dtype=object)), errors="coerce")
                            .to_numpy(dtype=float), d)
        df[lhs] = vals
        return df

    def _computed(self, t, df, out, strict=True):
        """Keys derived from other keys (offsets), lookups and derive rules, in that
        order: each reads only columns computed before it.  strict=False (an entity
        right after its links are drawn) skips what reads columns generated later."""
        def offsets(header):
            for r in self.derived_keys.get(t, []):
                if r.get("offset_column") and bool(r.get("via_header")) == header and \
                        r["offset_from"] in df.columns and r["offset_column"] in df.columns:
                    par = out[r["parent"]]
                    pk = self.spec["tables"][r["parent"]]["primary_key"]
                    df[r["child_key"]] = offset_keys(df[r["offset_from"]], df[r["offset_column"]], par[pk],
                                                     par[r["order_by"]], r["unit"])

        def lookups(cols):
            res = self._resolver(t, df, out)
            for c in cols:
                try:
                    df[c] = lookup_column(self.spec, t, c, df, out, res)
                except KeyError:
                    if strict:
                        raise

        df = self._within_links(t, df, out)
        # keys offset from a header key read their base after the header lookups; a lookup
        # through such a key (the ship date's year) is read once the key is set
        late = {r["child_key"] for r in self.derived_keys.get(t, []) if r.get("via_header")}
        through_late = [c for c, p in self.lookups[t].items() if isinstance(p, str) and p.split(".")[0] in late]
        offsets(False)
        lookups([c for c in self.lookups[t] if c not in through_late])
        if late:
            offsets(True)
            lookups(through_late)
        if strict:
            df = self._apply_distributions(t, df)
            df, _ = self._apply_group_effects(t, df, out)
        for r in self.spec["rules"]:
            if r["table"] == t and r["type"] == "derive" and split_assignment(r["expr"])[0] not in self.late[t]:
                try:
                    df = self._apply_derive(t, df, r, out)
                except KeyError:
                    if strict:
                        raise
        for r in self.spec["rules"]:
            if r["table"] == t and r["type"] == "cumulative" and len(df):
                df = self._cumulative(t, df, r, out)
        if strict:
            df = self._apply_soft(t, df, out)
            df = self._after_soft(t, df, out)
            df[HIDDEN_SET] = True               # every row's stated draws are now made
        return df

    def _after_soft(self, t, df, out):
        """Lookups, exact derives and running balances (cumulative rules) of t that read a soft rule's
        column, directly or through it as a key, recomputed after the soft rules, in rule order.
        Class: a rule that holds on most rows (Bitcoin payments in Bitcoin, a standard discount)
        feeding an exact one (an amount converted at the payment currency's rate, a net price, a
        running balance of net prices): soft rules are applied last, so the exact rule had read the
        value before the soft rule changed it, and the two disagreed on the rows the soft rule
        changed."""
        soft = {st["lhs"] for st in getattr(self, "soft", {}).get(t, [])}
        stale = set(soft)
        if not stale or not len(df):
            return df

        def reads(names):
            return any(n in stale or n.split(".")[0] in stale for n in names)

        cols = [c for c, path in self.lookups[t].items() if isinstance(path, str) and path.split(".")[0] in stale]
        if cols:
            res = self._resolver(t, df, out)
            for c in cols:
                df[c] = lookup_column(self.spec, t, c, df, out, res)
            stale |= set(cols)
        for r in self.spec["rules"]:
            if r["table"] != t:
                continue
            if r["type"] == "cumulative":
                # a running balance whose step, groups or order read a changed column follows it
                by = r["by"] if isinstance(r["by"], list) else [r["by"]]
                if r["column"] in df.columns and r["column"] not in soft and \
                        reads(list(names_in(str(r.get("step", "")))) + by + [r["order"]]):
                    df = self._cumulative(t, df, r, out)    # keeps the run's floor choice
                    stale.add(r["column"])
                continue
            if r["type"] != "derive":
                continue
            lhs = split_assignment(r["expr"])[0]
            if lhs in self.late[t] or lhs in soft:
                continue
            if reads(names_in(split_assignment(r["expr"])[1])):
                df = self._apply_derive(t, df, r, out)
                stale.add(lhs)
        return df

    def _fit_group_effects(self, tables):
        """Share of source groups (of 2 or more rows) on which each declared group
        effect holds, logged as a decision (g3-type measure, Parciak et al. 2024)."""
        for t, T in self.spec["tables"].items():
            for g in T.get("group_effects") or []:
                df = tables.get(t)
                if df is None or g["column"] not in df.columns:
                    continue
                try:
                    res = self._resolver(t, df, tables)
                    keys = [res(b) if "." in b else df[b] for b in g["by"]]
                except KeyError:
                    continue
                kf = pd.DataFrame({i: _keystr(pd.Series(np.asarray(k, dtype=object))) for i, k in enumerate(keys)})
                kf["v"] = _keystr(df[g["column"]]).to_numpy()
                gr = kf.groupby([c for c in kf.columns if c != "v"], dropna=True)["v"]
                size, nun = gr.size(), gr.nunique(dropna=False)
                multi = size >= 2
                share = float((nun[multi] == 1).mean()) if multi.any() else float("nan")
                self.log["decisions"].setdefault(t, {})[f"group effect {g['column']} by {', '.join(g['by'])}"] = (
                    f"one value per group on {share:.1%} of {int(multi.sum())} source groups with 2+ rows; "
                    "one value drawn per group")
                if share < _setting(self, "detection", "group_effect_share", 0.95):
                    self.log["warnings"].append(f"{t}: group effect on {g['column']} holds on only {share:.1%} of source groups; "
                         "the synthetic data will make it hold on all groups")

    MATCH_PREFIX = "__match_"
    MATCH_REDRAWS = 20             # joint redraws of role-playing links per row before a direct move

    def _match_flag_layout(self, tables):
        """Link-affinity matches modelled per row (Prop. 1871): for each declared
        `link_affinity` match of a fact whose moved link is its partner or an extra
        link, the indicator "this row's two paths match" is computed on the source
        rows and enters the fact's attribute model as a hidden binary column
        (__match_<i>), so it is drawn jointly with the other attributes (a
        reinvestment always matches, a card payment rarely does); the link is then
        chosen to agree with it (_match_links).  Matches with a fixed share, under a
        unique key over the moved link, on the anchor link or in nested facts, and
        every match under structure.link_affinity: share, keep the share model of
        _apply_affinity."""
        out: dict = {}
        self.affinity_model_why = {}
        default = _setting(self, "structure", "link_affinity", "rows")
        for t, T in self.spec["tables"].items():
            info = getattr(self, "fact_info", {}).get(t)
            las = T.get("link_affinity") or []
            if not las or T.get("role") != "fact" or not info or info.get("nested") or len(info["fks"]) < 2:
                continue
            keys = {r["child_key"]: j for j, r in enumerate(info["fks"])}
            for i, la in enumerate(las):
                a, b = la["match"]
                fk = b.split(".")[0]
                mode = la.get("model", default)
                why = None
                if mode != "rows" or la.get("share") is not None:
                    why = "share model (a fixed share or link_affinity model: share)"
                elif keys.get(fk, 0) == 0:
                    why = "share model: the moved link is the anchor"
                elif any(fk in u for u in T.get("unique", [])):
                    why = "share model: a unique key covers the moved link"
                elif keys.get(fk) == 1 and (T.get("fact") or {}).get("pairs", self.cfg["facts"]["pairs"]) == "occupancy":
                    # a declared occupancy fact is known now; one the data selects is handled at fit
                    why = "share model: the moved link is the partner of an occupancy fact"
                a0 = a
                if why is None and "." not in a:
                    # the match is resolved while the row is drawn, before lookups, derives and the
                    # time column exist: a lookup is read through its path, a column drawn later
                    # keeps the share model (applied once every column exists)
                    lk = self.lookups.get(t, {}).get(a)
                    if isinstance(lk, str) and "." in lk and T["columns"].get(a, {}).get("map"):
                        why = "share model: the first path is a mapped lookup (compared after its map is applied)"
                    elif isinstance(lk, str) and "." in lk:
                        a = lk
                    elif a not in keys and (a not in T["columns"] or a in self._excluded(t)):
                        why = "share model: the first path is a column drawn after the links"
                if why:
                    if mode == "rows" and la.get("share") is None:
                        self.affinity_model_why[(t, a0, b)] = why     # logged with the share model's fit
                    continue
                df = tables.get(t)
                try:
                    res = self._resolver(t, df, tables)
                    av = _keystr(pd.Series(np.asarray(res(a) if "." in a else df[a], dtype=object)))
                    bv = _keystr(pd.Series(np.asarray(res(b), dtype=object)))
                except (KeyError, SpecError):
                    continue
                flag = ((av.to_numpy(dtype=object) == bv.to_numpy(dtype=object)) & av.notna().to_numpy())
                j = keys[fk]
                out.setdefault(t, []).append({
                    "name": f"{self.MATCH_PREFIX}{i}", "a": a, "a0": a0, "b": b, "fk": fk, "col": b.split(".", 1)[1],
                    "slot": j, "parent": info["fks"][j]["parent"], "src": flag, "share": float(flag.mean()) if len(flag) else 0.0,
                    "heads": {self._path_head(t, a), fk}})
        return out

    def _path_head(self, t, path):
        """The link a path or column of table t reads through: its first part, or
        the link of a lookup column (from_bank: from_account_key.bank_id)."""
        head = str(path).split(".")[0]
        cs = self.spec["tables"][t]["columns"].get(head) or {}
        if cs.get("type") == "lookup" and cs.get("lookup"):
            return str(cs["lookup"]).split(".")[0]
        return head

    def _with_match_flags(self, t, tables, rules_t, groups):
        """The source rows, column specs and rule groups of table t with its hidden
        match columns: each joins the rule-linked joint of every check rule that reads
        both of its links, so the rule's categoricals and the match are drawn
        together over their observed combinations (a reinvestment with no match is
        never drawn)."""
        src = tables[t].copy()
        tspec = {**self.spec["tables"][t], "columns": dict(self.spec["tables"][t]["columns"])}
        groups = [set(g) for g in groups]
        for m in self.match_flags[t]:
            src[m["name"]] = np.where(m["src"], "1", "0")
            tspec["columns"][m["name"]] = {"type": "categorical"}
            for g, r in zip(groups, rules_t):
                if m["heads"] <= {self._path_head(t, c) for c in names_in(r["expr"])}:
                    g.add(m["name"])
        return src, tspec, groups

    def _match_values(self, t, df, ents, m):
        res = self._resolver(t, df, ents)
        a = m["a"]
        av = _keystr(pd.Series(np.asarray(res(a) if "." in a else df[a], dtype=object))).to_numpy(dtype=object)
        bv = _keystr(pd.Series(np.asarray(res(m["b"]), dtype=object))).to_numpy(dtype=object)
        return av, bv

    def _match_links(self, f, st, df, ents, blk, st_nb, nz):
        """Moves the matched links of fact rows to agree with their drawn match
        columns (_match_flag_layout), entry by entry in the declared order:
          * a row whose match column says yes and whose paths differ gets a parent
            with its value of the first path; a row that says no and matches by
            chance gets a parent without it;
          * a link of a group of role-playing links (_fit_joint_extras) is first
            redrawn with its group from the joint law, up to MATCH_REDRAWS times,
            which samples the joint law given the match exactly; rows still not
            agreeing are moved as above;
          * a parent is chosen by its degree weight among the eligible rows;
          * a move that would break an earlier entry's agreement is not made.
        Rows without a partner keep none.  A moved partner moves the row's block to
        the new partner's segment, so later redraws of the row read its own block.
        Returns the rows and their blocks."""
        rng = self.rng
        info = self.fact_info[f]
        done = []
        k_part = st["r2"]["child_key"]
        part0 = df[k_part].to_numpy(dtype=object).copy()
        for m in self.match_flags[f]:
            if m["name"] not in df.columns:
                continue
            want = df[m["name"]].astype(str).to_numpy() == "1"
            av, bv = self._match_values(f, df, ents, m)
            same = np.array([x is not None and x == y for x, y in zip(av, bv)], dtype=bool)
            live = df[m["fk"]].notna().to_numpy() | (m["slot"] != 1)
            bad = np.flatnonzero((want != same) & live)
            if not len(bad):
                done.append(m)
                continue
            if m["slot"] == 1:
                kx, wx = np.asarray(st["k2"], dtype=object), np.asarray(st["w2"], float)
                group = None
            else:
                xj = m["slot"] - 2
                ext = st["extras"][xj]
                kx, wx = np.asarray(ext[2], dtype=object), np.asarray(ext[3], float)
                group = next((d for d in (info.get("extra_joint") or []) if xj in d["members"]), None)
            if group is not None and len(bad):
                exact = self._joint_rows_given_match(f, st, group, m, np.asarray(blk)[bad], want[bad], ents)
                if exact is not None:
                    sub = df.iloc[bad].copy()
                    for c, vals in exact.items():
                        sub[c] = vals
                    ok = self._keeps_done(f, df, sub, ents, done, bad)
                    for c, vals in exact.items():
                        ok &= pd.notna(pd.Series(vals, dtype=object)).to_numpy() | df[c].iloc[bad].isna().to_numpy()
                    for c, vals in exact.items():
                        col = df[c].to_numpy(dtype=object).copy()
                        col[bad[ok]] = np.asarray(vals, dtype=object)[ok]
                        df[c] = col
                    ok2 = self._match_agrees(f, df.iloc[bad], ents, m, want[bad])
                    bad = bad[~ok2]
            if group is not None and len(bad):
                for _ in range(self.MATCH_REDRAWS):
                    if not len(bad):
                        break
                    new = self._joint_extra_rows(f, st, group, np.asarray(blk)[bad], st_nb, nz)
                    sub = df.iloc[bad].copy()
                    for c, vals in new.items():
                        sub[c] = vals
                    ok = self._match_agrees(f, sub, ents, m, want[bad]) & self._keeps_done(f, df, sub, ents, done, bad)
                    acc = bad[ok]
                    for c, vals in new.items():
                        col = df[c].to_numpy(dtype=object).copy()
                        col[acc] = np.asarray(vals, dtype=object)[ok]
                        df[c] = col
                    bad = bad[~ok]
            if len(bad):
                df = self._move_matched(f, df, ents, m, bad, want, av, kx, wx, done, rng)
            done.append(m)
            if m["slot"] == 1:
                blk = self._blocks_of_moved(info, st, df, blk, k_part, part0, st_nb)
        return df, np.asarray(blk, np.int64)

    def _blocks_of_moved(self, info, st, df, blk, k_part, part0, st_nb):
        """Blocks of rows whose partner moved: the anchor segment with the new
        partner's segment (rows without a partner keep theirs)."""
        blk = np.asarray(blk, np.int64).copy()
        moved = np.flatnonzero(df[k_part].to_numpy(dtype=object) != part0)
        if len(moved):
            K2 = info["coarse_of_block"][2]
            v = self._index_of(df, st, moved)
            z2 = np.asarray(st["z2"], np.int64)
            ok = (v >= 0) & (blk[moved] < (st_nb if st_nb is not None else np.iinfo(np.int64).max))
            mv = moved[ok]
            blk[mv] = (blk[mv] // K2) * K2 + z2[v[ok]]
        return blk

    def _joint_rows_given_match(self, f, st, d, m, blk, want, ents):
        """Keys of a group of role-playing links given whether the match m holds,
        when both of m's paths read through links of the group (payment and receiving
        currency): the exact conditional of the joint law.  With w the degree weights
        and v(i) the matched value of parent row i, a joint level (s_1, s_2) matches
        with probability pm = sum_{i in s_1, j in s_2} w_i w_j [v_a(i) = v_b(j)] /
        (W_1 W_2); the level is drawn from P(level | block) pm (or 1 - pm), the first
        row by its weight, the second among its segment's rows that match (or do
        not).  None when the paths are not both in the group."""
        info = self.fact_info[f]
        mem = d["members"]
        dimcols = info["fks"][1:]
        keys = [dimcols[1 + xj]["child_key"] for xj in mem]
        ha, hb = self._path_head(f, m["a"]), m["fk"]
        if ha not in keys or hb not in keys or ha == hb or len(mem) != 2:
            return None
        ia, ib = keys.index(ha), keys.index(hb)
        P = ents[m["parent"]]
        pk = self.spec["tables"][m["parent"]]["primary_key"]
        col_a = m["a"].split(".", 1)[1] if "." in m["a"] else pk
        if col_a not in P.columns or m["col"] not in P.columns:
            return None
        ext = [st["extras"][xj] for xj in mem]
        kx = np.asarray(ext[0][2], dtype=object)
        idx = _keystr(pd.Series(kx)).to_numpy(dtype=object)
        pkey = _keystr(P[pk]).to_numpy(dtype=object)
        pos = pd.Series(np.arange(len(P)), index=pkey)
        pos = pos[~pos.index.duplicated()].reindex(idx).to_numpy()
        if np.isnan(pos.astype(float)).any():
            return None
        pos = pos.astype(np.int64)
        va = _keystr(P[col_a]).to_numpy(dtype=object)[pos]
        vb = _keystr(P[m["col"]]).to_numpy(dtype=object)[pos]
        codes, uniq = pd.factorize(pd.Series(np.r_[va, vb], dtype=object), use_na_sentinel=True)
        ca, cb = codes[:len(va)], codes[len(va):]
        V = max(len(uniq), 1)
        dims = tuple(d["dims"])

        def mass(e_, c_):
            memx, wx = e_[4], np.where(np.isfinite(e_[3]) & (e_[3] > 0), e_[3], 0.0)
            A = np.zeros((len(memx), V))
            for s_, mm in enumerate(memx):
                ok_ = c_[mm] >= 0
                np.add.at(A[s_], c_[mm][ok_], wx[mm][ok_])
            W = np.array([wx[mm].sum() for mm in memx])
            return A, W, wx
        A, WA, wa = mass(ext[ia], ca)
        B, WB, wb = mass(ext[ib], cb)
        pm2 = (A @ B.T) / np.maximum(np.outer(WA, WB), 1e-300)          # (segments of a) x (segments of b)
        pad_a, pad_b = dims[ia] - pm2.shape[0], dims[ib] - pm2.shape[1]
        pm2 = np.pad(pm2, ((0, max(pad_a, 0)), (0, max(pad_b, 0))))       # null levels never match
        pm = pm2 if ia == 0 else pm2.T
        pm = np.clip(pm.ravel(), 0.0, 1.0)
        avail = np.ones(1)
        for e_ in ext:
            avail = np.multiply.outer(avail, np.asarray(e_[5], float)).ravel()
        avail = avail * np.asarray(d.get("kept", np.ones(len(avail))), float)[:len(avail)]
        rng = self.rng
        arow = pd.Series(np.arange(len(kx)), index=idx)
        arow = arow[~arow.index.duplicated()]
        res = [np.empty(len(blk), dtype=object) for _ in mem]
        for b in np.unique(blk):
            for wv in (True, False):
                rows = np.flatnonzero((blk == b) & (want == wv))
                if not len(rows):
                    continue
                if b >= len(d["P"]):
                    continue        # rows without a partner: left to the redraws (no result here)
                p = np.asarray(d["P"][b], float)[:len(avail)] * avail * (pm if wv else 1.0 - pm)
                if p.sum() <= 0:
                    p = avail * (pm if wv else 1.0 - pm)
                if p.sum() <= 0:
                    for j in range(len(mem)):
                        res[j][rows] = None
                    continue
                segs = np.unravel_index(rng.choice(len(p), size=len(rows), p=p / p.sum()), dims)
                # the first row by its weight times the weight of the second segment's rows it
                # matches (or does not), so the pair has the joint law given the match
                ra = np.empty(len(rows), dtype=object)
                sa_, sb_ = np.asarray(segs[ia]), np.asarray(segs[ib])
                for (sg_a, sg_b), ii in pd.DataFrame({"a": sa_, "b": sb_}).groupby(["a", "b"]).indices.items():
                    mm = ext[ia][4][sg_a] if sg_a < len(ext[ia][4]) else np.zeros(0, np.int64)
                    if not len(mm):
                        ra[ii] = None                                   # null first key
                        continue
                    if sg_b < B.shape[0]:
                        cm = np.where(ca[mm] >= 0, B[sg_b, np.maximum(ca[mm], 0)], 0.0)
                        comp = cm if wv else WB[sg_b] - cm
                    else:
                        comp = np.zeros(len(mm)) if wv else np.ones(len(mm))   # null second key never matches
                    ww = wa[mm] * np.maximum(comp, 0.0)
                    if ww.sum() <= 0:
                        ra[ii] = None
                        continue
                    ra[ii] = kx[mm[rng.choice(len(mm), size=len(ii), p=ww / ww.sum())]]
                res[ia][rows] = ra
                # the second link among its segment's rows that match the first (or do not)
                ia_ = arow.reindex(_keystr(pd.Series(ra)).to_numpy(dtype=object)).fillna(-1).astype(np.int64).to_numpy()
                vrow = np.where(ia_ >= 0, ca[np.maximum(ia_, 0)], -1)     # no first row: no value to match
                sb = np.asarray(segs[ib])
                for (sg, vv), ii in pd.DataFrame({"s": sb, "v": vrow}).groupby(["s", "v"]).indices.items():
                    mm = ext[ib][4][sg] if sg < len(ext[ib][4]) else np.zeros(0, np.int64)
                    hit = (cb[mm] == vv) & (vv >= 0)
                    mm = mm[hit] if wv else mm[~hit]
                    ww = wb[mm]
                    if not len(mm) or ww.sum() <= 0:
                        res[ib][rows[ii]] = None
                        continue
                    res[ib][rows[ii]] = kx[mm[rng.choice(len(mm), size=len(ii), p=ww / ww.sum())]]
        return {keys[j]: res[j] for j in range(len(mem))}

    def _match_agrees(self, f, sub, ents, m, want):
        av, bv = self._match_values(f, sub, ents, m)
        same = np.array([x is not None and x == y for x, y in zip(av, bv)], dtype=bool)
        return same == np.asarray(want, bool)

    def _keeps_done(self, f, df, sub, ents, done, rows):
        """Rows (positions rows of df, new values in sub) on which a move keeps what
        held before it: every earlier match entry that agreed still agrees, and every
        key or attribute rule of the row that held still holds (as the share model
        checks its moves), so a move never makes a valid row invalid.  A rule that
        reads a column not drawn yet (the time column) is checked later, by the
        validity redraws."""
        ok = np.ones(len(rows), bool)
        old = df.iloc[rows]
        for m in done:
            w = old[m["name"]].astype(str).to_numpy() == "1"
            ok &= ~self._match_agrees(f, old, ents, m, w) | self._match_agrees(f, sub, ents, m, w)
        cons = self.cons.get(f, {})
        krules = cons.get("key_rules", []) + cons.get("attr_rules", [])
        if krules and len(rows):
            w_old = self._computed(f, old.copy(), ents, strict=False)
            w_new = self._computed(f, sub.copy(), ents, strict=False)
            r_old, r_new = self._resolver(f, w_old, ents), self._resolver(f, w_new, ents)
            for kr in krules:
                try:
                    ok &= ~check_mask(w_old, kr["expr"], r_old) | check_mask(w_new, kr["expr"], r_new)
                except (KeyError, SpecError, ValueError):
                    continue
        return ok

    def _move_matched(self, f, df, ents, m, bad, want, av, kx, wx, done, rng):
        """Direct moves of _match_links: each row of bad to a parent row with (want)
        or without (not want) its value of the first path, by degree weight."""
        P = ents[m["parent"]]
        pk = self.spec["tables"][m["parent"]]["primary_key"]
        if m["col"] not in P.columns or not len(kx):
            return df
        val_of = pd.Series(P[m["col"]].to_numpy(dtype=object), index=_keystr(P[pk]).to_numpy(dtype=object))
        val_of = val_of[~val_of.index.duplicated()]
        pv = _keystr(pd.Series(val_of.reindex(_keystr(pd.Series(kx)).to_numpy(dtype=object)).to_numpy(dtype=object)))
        pv = pv.to_numpy(dtype=object)
        w = np.where(np.isfinite(wx) & (wx > 0), wx, 0.0)
        byval = pd.Series(np.arange(len(kx))).groupby(pv).indices
        col = df[m["fk"]].to_numpy(dtype=object).copy()
        tot = w.sum()
        bad = np.asarray(bad, np.int64)
        avb = np.asarray(av, dtype=object)
        wantb = np.asarray(want, bool)
        left = bad
        # each pass draws a candidate parent per row still to move and keeps the moves that keep the
        # row's earlier agreements and rules (_keeps_done); the others are tried again with new draws
        for _ in range(self.MATCH_REDRAWS):
            if not len(left):
                break
            q = np.full(len(left), -1, np.int64)
            yes = np.flatnonzero(wantb[left])
            # rows that should match: a parent with the row's value, by weight (one draw per value)
            if len(yes):
                for a, ii in pd.Series(np.arange(len(yes))).groupby(pd.Series(avb[left[yes]], dtype=object),
                                                                    dropna=True).indices.items():
                    cand = byval.get(a)
                    if cand is None or not len(cand) or w[cand].sum() <= 0:
                        continue
                    q[yes[ii]] = cand[rng.choice(len(cand), size=len(ii), p=w[cand] / w[cand].sum())]
            # rows that should not match: a parent by weight without the row's value
            no = np.flatnonzero(~wantb[left])
            if len(no) and tot > 0:
                qn = rng.choice(len(w), size=len(no), p=w / tot)
                hit = np.array([pv[q_] == a for q_, a in zip(qn, avb[left[no]])], dtype=bool)
                q[no[~hit]] = qn[~hit]
            tried = np.flatnonzero(q >= 0)
            if not len(tried):
                continue            # every draw missed (a parent with the row's value): draw again
            rows = left[tried]
            sub = df.iloc[rows].copy()
            sub[m["fk"]] = kx[q[tried]]
            # the move must make this entry agree on the moved row (both paths may read the link)
            ok = self._keeps_done(f, df, sub, ents, done, rows) & self._match_agrees(f, sub, ents, m, wantb[rows])
            col[rows[ok]] = kx[q[tried]][ok]
            df[m["fk"]] = col.copy()
            keep = np.ones(len(left), bool)
            keep[tried[ok]] = False
            left = left[keep]
        return df

    def _fit_affinity(self, tables):
        """Link affinity (`link_affinity`): two links of a row point more often than
        their link models imply at parents that share a value (the customer's and the
        store's geography area).  Model: a mixture of the link model Q and Q
        restricted to the matching parents (a diagonal-inflated, quasi-independence
        table; Goodman 1968),
            P(b | row) = (1 - rho) Q(b | row) + rho Q(b | row, value(b) = value(a)),
        calibrated so that the share of matching rows equals s, with
        s ~ Beta(1 + h, 1 + n - h) (h of the n source rows match), drawn per dataset."""
        self.affinity = {}
        for t, T in self.spec["tables"].items():
            for la in T.get("link_affinity") or []:
                a, b = la["match"]
                st = {"a": a, "b": b, "fk": b.split(".")[0], "col": b.split(".", 1)[1]}
                flags = getattr(self, "match_flags", {}).get(t, [])
                mf = next((m for m in flags if m.get("a0", m["a"]) == a and m["b"] == b), None)
                why = None
                if mf is not None:
                    # known only now: an occupancy fact keeps each (anchor, partner) pair, which a moved
                    # partner would break; a unique key enforced over the moved link needs the held-key
                    # check of the share model
                    rel = (getattr(self, "fact_info", {}).get(t) or {}).get("rel")
                    if mf["slot"] == 1 and getattr(rel, "kind", None) == "occ":
                        why = "share model: the moved link is the partner of an occupancy fact"
                    elif any(mf["fk"] in u for u in self.cons.get(t, {}).get("unique", [])):
                        why = "share model: a unique key covers the moved link"
                    if why:
                        flags.remove(mf)
                        self.log["decisions"].setdefault(t, {})[f"link affinity {a} = {b} model"] = why
                        mf = None
                if mf is None and (t, a, b) in getattr(self, "affinity_model_why", {}):
                    self.log["decisions"].setdefault(t, {})[f"link affinity {a} = {b} model"] = \
                        self.affinity_model_why[(t, a, b)]
                if mf is not None:
                    # drawn per row with the attributes (_match_links): no share to reach afterwards
                    st["rows"] = True
                    self.affinity.setdefault(t, []).append(st)
                    self.log["decisions"].setdefault(t, {})[f"link affinity {a} = {b}"] = (
                        f"matching on {mf['share']:.2%} of source rows; whether a row matches is a hidden attribute "
                        f"drawn with the row's other attributes, and {st['fk']} is chosen to agree with it")
                    continue
                if la.get("share") is not None:
                    st["h"], st["n"] = float(la["share"]) * 1e6, 1e6
                else:
                    df = tables.get(t)
                    try:
                        res = self._resolver(t, df, tables)
                        av, bv = _keystr(res(a) if "." in a else df[a]), _keystr(res(b))
                    except (KeyError, SpecError):
                        continue
                    st["h"], st["n"] = float(((av == bv) & av.notna()).sum()), float(len(df))

                def draw(rng, st=st):
                    st["s"] = float(rng.beta(1 + st["h"], 1 + st["n"] - st["h"]))
                self._register(draw)
                self.affinity.setdefault(t, []).append(st)
                self.log["decisions"].setdefault(t, {})[f"link affinity {a} = {b}"] = (
                    f"matching on {st['h'] / max(st['n'], 1):.2%} of source rows; {st['fk']} moved to a matching "
                    "parent on the extra share")

    def _apply_affinity(self, t, df, out):
        """Moves link fk of the rows needed to reach the drawn matching share s: rows
        not matching, in random order, each to a parent with the row's value of path
        a, chosen with probability proportional to the parent's degree in this table
        plus 1/2 (the link's popularity) and kept only when every key rule of the row
        still holds."""
        for st in getattr(self, "affinity", {}).get(t, []):
            r = next((x for x in self.fk[t] if x["child_key"] == st["fk"]), None)
            if r is None or not len(df) or st.get("rows"):
                continue
            # unique keys over the moved link (one owner per account): a move is kept only when the
            # row's new key is not already held, so the moves keep every key unique
            ukeys = [u for u in self.cons.get(t, {}).get("unique", []) if st["fk"] in u]
            if any(c not in df for u in ukeys for c in u):
                continue    # a key column not drawn yet: a move could not be checked, so none is made
            P = out[r["parent"]]
            pk = self.spec["tables"][r["parent"]]["primary_key"]
            if st["col"] not in P.columns:
                continue
            res = self._resolver(t, df, out)
            try:
                av = _keystr(pd.Series(np.asarray(res(st["a"]) if "." in st["a"] else df[st["a"]], dtype=object)))
                bv = _keystr(pd.Series(np.asarray(res(st["b"]), dtype=object)))
            except KeyError:
                continue
            av, bv = av.to_numpy(dtype=object), bv.to_numpy(dtype=object)
            same = np.array([x is not None and x == y for x, y in zip(av, bv)])
            need = int(round(st["s"] * len(df))) - int(same.sum())
            if need <= 0:
                continue
            pkeys = P[pk].to_numpy(dtype=object)
            deg = pd.Series(_keystr(df[st["fk"]]).to_numpy(dtype=object)).value_counts()
            pw = pd.Series(_keystr(P[pk]).to_numpy(dtype=object)).map(deg).fillna(0).to_numpy(dtype=float) + 0.5
            byval = pd.Series(np.arange(len(P))).groupby(_keystr(P[st["col"]]).to_numpy(dtype=object)).indices
            keep_null = np.ones(len(df), bool)
            nz = (getattr(self, "fact_info", {}).get(t) or {}).get("null2")
            if nz and st["fk"] == self.fact_info[t]["fks"][1]["child_key"]:
                keep_null = df[st["fk"]].notna().to_numpy()    # a row without a partner keeps none
            eligible = np.array([x is not None and x in byval for x in av]) & keep_null
            cand = np.flatnonzero(~same & eligible)
            cand = cand[self.rng.permutation(len(cand))]
            # every row rule is re-checked: a moved link can also break a rule that the
            # sampler treats as an attribute rule (a link fixed by stratification)
            krules = self.cons.get(t, {}).get("key_rules", []) + self.cons.get(t, {}).get("attr_rules", [])
            moved = 0
            col = df[st["fk"]].to_numpy(dtype=object).copy()
            # a family generator's redraws read the anchor row of each row: keep it on the moved link
            fi = getattr(self, "fact_info", {}).get(t) or {}
            track = "__anchor_row__" in df and not fi.get("nested") and fi.get("fks") \
                and st["fk"] == fi["fks"][0]["child_key"] and r["parent"] == fi.get("anchor")
            arow = df["__anchor_row__"].to_numpy().copy() if track else None
            # held[q]: row holding each value of unique key q; same: the rows already matching
            held = []
            for u in ukeys:
                parts = [col if c == st["fk"] else df[c].to_numpy(dtype=object) for c in u]
                held.append((u, parts, {k: i for i, k in enumerate(map(_ukey, zip(*parts))) if k is not None}))
            swapped = 0

            def key_of(q, rr, link, held=held, fk=st["fk"]):
                """Value of unique key q on row rr with the moved link set to link."""
                u, parts, _ = held[q]
                return _ukey(tuple(link if c == fk else parts[p_][rr] for p_, c in enumerate(u)))
            # under a unique key most targets are taken: the rows still not matching are tried again,
            # with new targets, while a pass moves any (one pass otherwise, as each row is tried once)
            for pass_ in range(AFFINITY_PASSES if held else 1):
                if pass_:
                    cand = np.flatnonzero(~same & eligible)
                    cand = cand[self.rng.permutation(len(cand))]
                before = moved
                start = 0
                while moved < need and start < len(cand):
                    # consecutive, non-overlapping windows: each candidate row is tried once
                    rows = cand[start:start + 2 * (need - moved)]
                    start += len(rows)
                    newk = np.empty(len(rows), dtype=object)
                    newp = np.empty(len(rows), dtype=np.int64)
                    for v, ii in pd.Series(np.arange(len(rows))).groupby(av[rows]).indices.items():
                        m = byval[v]
                        newp[ii] = m[self.rng.choice(len(m), size=len(ii), p=pw[m] / pw[m].sum())]
                        newk[ii] = pkeys[newp[ii]]
                    sub = df.iloc[rows].copy()
                    sub[st["fk"]] = newk
                    ok = np.ones(len(rows), bool)
                    if krules:
                        sub = self._computed(t, sub, out, strict=False)
                        rs = self._resolver(t, sub, out)
                        for kr in krules:
                            ok &= check_mask(sub, kr["expr"], rs)
                    acc = np.flatnonzero(ok)
                    if held:
                        keep = []
                        for i in acc:
                            if len(keep) + swapped >= need - moved:
                                break
                            row = rows[i]
                            new_keys = [key_of(q, row, newk[i]) for q in range(len(held))]
                            owners = {held[q][2].get(k) for q, k in enumerate(new_keys) if k is not None} - {None, row}
                            if not owners:
                                for q, k in enumerate(new_keys):
                                    held[q][2].pop(key_of(q, row, col[row]), None)
                                    if k is not None:
                                        held[q][2][k] = row
                                col[row] = newk[i]       # parts of the moved link read col
                                same[row] = True
                                keep.append(i)
                                continue
                            # the new key is held by one other row j that does not match: exchange the two
                            # rows' links (the set of keys is unchanged, so every key stays unique); row i
                            # then matches and j's match is not lost
                            j = owners.pop() if len(owners) == 1 else None
                            if j is None or same[j] or krules:
                                continue
                            old_i, old_j = col[row], col[j]
                            ki_old = [key_of(q, row, old_i) for q in range(len(held))]
                            kj_old = [key_of(q, j, old_j) for q in range(len(held))]
                            kj_new = [key_of(q, j, old_i) for q in range(len(held))]
                            if any(k is not None and held[q][2].get(k) not in (None, row, j) for q, k in enumerate(kj_new)):
                                continue
                            for q in range(len(held)):
                                for k in (ki_old[q], kj_old[q]):
                                    held[q][2].pop(k, None)
                                if new_keys[q] is not None:
                                    held[q][2][new_keys[q]] = row
                                if kj_new[q] is not None:
                                    held[q][2][kj_new[q]] = j
                            col[row], col[j] = old_j, old_i
                            same[row] = True
                            if track:
                                arow[row], arow[j] = arow[j], arow[row]
                            swapped += 1
                        acc = np.asarray(keep, dtype=np.int64)
                    acc = acc[:need - moved]
                    col[rows[acc]] = newk[acc]
                    if track:
                        arow[rows[acc]] = newp[acc]
                    moved += len(acc) + swapped
                    swapped = 0
                if moved >= need or moved == before:
                    break
            df[st["fk"]] = col
            if track:
                df["__anchor_row__"] = arow
            self.sample_log.setdefault("affinity_moves", {})[f"{t}.{st['fk']}"] = moved
        return df

    def _fit_participation(self, tables):
        """Participation of parents in an entity's link (customers with an order): a
        hurdle (Mullahy 1986).  The share of parent rows of segment t with no child,
        s0_t ~ Beta(c m + Z_t, c (1 - m) + N_t - Z_t) (Z_t of the N_t source parents
        have none), is drawn per dataset.  The segments share the prior Beta(c m,
        c (1 - m)) (exchangeable segments, BDA3 ch. 5): m = (sum Z + 1/2) / (sum N + 1)
        and c by the Beta-binomial moment estimator (as eb_beta_rows), so that a
        small segment of a link where no source parent is empty is not given a
        share 1 / (N_t + 2) of empty parents (a flat Beta(1, 1) per segment did:
        about 3% of AdventureWorks customers without a sale).  The link model (segment rates times gamma frailties)
        implies its own zero share (1 + lam/alpha)^-alpha, which the moment estimate of
        alpha can miss; when the drawn links leave more parents empty than the drawn
        share, children are moved to empty parents (_apply_participation)."""
        self.particip = {}
        cfg = self.cfg["structure"].get("participation", "auto")
        if cfg in (False, "none"):
            return
        for e in self.entities:
            if e in self.copied or e not in tables:
                continue
            for r in self.fk[e]:
                p = r["parent"]
                if p == e or p not in self.E or r.get("virtual") or r["child_key"] not in tables[e].columns:
                    continue
                if self.spec["tables"][p].get("virtual_dimension_of"):
                    continue        # a code implied inside the table: drawn with its anchor, columns read from it
                if r["child_key"] in set(getattr(self, "strata_info", {}).get(e, {}).get("by", [])):
                    continue        # a link fixed by stratification is not moved
                # a link drawn as an attribute (structure.code_links) keeps the source's empty share of
                # code rows too: the attribute law gives a rare code (one employee per sales territory)
                # no row in many draws, so the few rows needed move to the empty code rows here
                idx = self._lookup(p, tables[e][r["child_key"]])
                deg = np.bincount(idx[idx >= 0], minlength=self.E[p].n)
                z = np.asarray(self.E[p].z)
                K = int(z.max()) + 1 if len(z) else 0
                N = np.bincount(z, minlength=K).astype(float)
                Z = np.bincount(z, weights=(deg == 0).astype(float), minlength=K)
                pa, pb = _pooled_beta(Z, N)
                st = {"Z": Z, "N": N, "a": pa, "b": pb, "s0": (Z + pa) / (N + pa + pb)}

                def draw(rng, st=st):
                    st["s0"] = rng.beta(st["a"] + st["Z"], st["b"] + st["N"] - st["Z"])
                self._register(draw)
                self.particip[(e, r["name"])] = st

    def _apply_participation(self, e, df, out, zs):
        """Children moved from parents with 2+ children, of the same segment first
        (chosen with probability proportional to degree - 1), to empty eligible parents of segments with more
        empty parents than round(s0_t N'_t), each move kept only when the row's key
        rules still hold."""
        for r in self.fk[e]:
            st = getattr(self, "particip", {}).get((e, r["name"]))
            p = r["parent"]
            if st is None or not len(df) or p not in out or p not in zs:
                continue
            # a link inside a unique key (one disposition per account and type): a row moved to a
            # parent with no child cannot repeat a key that holds the link, so empty parents are
            # still filled; the moves onto parents that already have children are not made (Prop. 1914)
            in_unique = any(r["child_key"] in u for u in self.cons.get(e, {}).get("unique", []))
            if in_unique and not _setting(self, "structure", "participation_unique", True):
                continue
            pk = self.spec["tables"][p]["primary_key"]
            zp = np.asarray(zs[p])
            P = out[p]
            if len(zp) != len(P):
                continue
            pkeys = _keystr(P[pk]).to_numpy(dtype=object)
            pos = pd.Index(pkeys).get_indexer(_keystr(df[r["child_key"]]).to_numpy(dtype=object))
            deg = np.bincount(pos[pos >= 0], minlength=len(P))
            mask = self._edge_masks.get(r["name"]) if hasattr(self, "_edge_masks") else None
            elig = np.ones(len(P), bool) if mask is None or len(mask) != len(P) else np.asarray(mask) > 0
            K = len(st["s0"])
            krules = self.cons.get(e, {}).get("key_rules", []) + self.cons.get(e, {}).get("attr_rules", [])
            col = df[r["child_key"]].to_numpy(dtype=object).copy()
            rawkeys = P[pk].to_numpy(dtype=object)
            moved = 0
            # mandatory participation (_choose_parents covers every parent row): no
            # parent is to be empty, so moves only fill empty parents, never make one
            dp = self.edge_info.get(r["name"], {}).get("count_dp")
            mand = bool(dp.get("min", 0)) if dp else bool(self.edge_info.get(r["name"], {}).get("min_one"))
            for k in range(min(K, int(zp.max()) + 1 if len(zp) else 0)):
                seg = np.flatnonzero(zp == k)
                target = 0 if mand else int(round(float(st["s0"][k]) * len(seg)))
                empty = seg[(deg[seg] == 0) & elig[seg]]
                excess = int((deg[seg] == 0).sum()) - target
                if excess < 0 and in_unique:
                    continue
                if excess < 0:
                    # too few empty parents: the children of parents with one child move
                    # to parents of the segment that have children (probability by degree)
                    ones = seg[deg[seg] == 1]
                    ones = ones[self.rng.permutation(len(ones))][:-excess]
                    rows = np.flatnonzero(np.isin(pos, ones))
                    dest = seg[(deg[seg] >= 1) & ~np.isin(seg, ones)]
                    if not len(rows) or not len(dest):
                        continue
                    newp = dest[self.rng.choice(len(dest), size=len(rows), p=deg[dest] / deg[dest].sum())]
                    sub = df.iloc[rows].copy()
                    sub[r["child_key"]] = rawkeys[newp]
                    ok = np.ones(len(rows), bool)
                    if krules:
                        sub = self._computed(e, sub, out, strict=False)
                        rs = self._resolver(e, sub, out)
                        for kr in krules:
                            ok &= check_mask(sub, kr["expr"], rs)
                    for j in np.flatnonzero(ok):
                        deg[pos[rows[j]]] -= 1
                        deg[newp[j]] += 1
                        pos[rows[j]] = newp[j]
                        col[rows[j]] = rawkeys[newp[j]]
                    moved += int(ok.sum())
                    continue
                if excess == 0 or not len(empty):
                    continue
                empty = empty[self.rng.permutation(len(empty))][:excess]
                for rnd in range(int(_setting(self, "repair", "participation_rounds", 4))):
                    if not len(empty):
                        break
                    # donors from the same segment first: a child's other columns were
                    # drawn given its parent's segment (what a customer of that segment
                    # buys); other segments only for what the segment cannot supply
                    pp = np.maximum(pos, 0)
                    donors = np.flatnonzero((pos >= 0) & (deg[pp] >= 2) & (zp[pp] == k))
                    if rnd >= 2 or not len(donors):
                        donors = np.flatnonzero((pos >= 0) & (deg[pp] >= 2))
                    if not len(donors):
                        break
                    w = deg[pos[donors]] - 1.0
                    take = donors[self.rng.choice(len(donors), size=min(len(empty), len(donors)), replace=False,
                                                  p=w / w.sum())]
                    sub = df.iloc[take].copy()
                    sub[r["child_key"]] = rawkeys[empty[:len(take)]]
                    ok = np.ones(len(take), bool)
                    if krules:
                        sub = self._computed(e, sub, out, strict=False)
                        rs = self._resolver(e, sub, out)
                        for kr in krules:
                            ok &= check_mask(sub, kr["expr"], rs)
                    # one child per empty parent; a donor may have dropped to 1 meanwhile
                    acc = []
                    for j in np.flatnonzero(ok):
                        if deg[pos[take[j]]] >= 2:
                            acc.append(j)
                            deg[pos[take[j]]] -= 1
                            deg[empty[j]] += 1
                            pos[take[j]] = empty[j]
                            col[take[j]] = rawkeys[empty[j]]
                    moved += len(acc)
                    filled = empty[np.asarray(acc, dtype=int)] if len(acc) else empty[:0]
                    empty = np.setdiff1d(empty, filled)          # those not reached stay in the queue
                    empty = empty[self.rng.permutation(len(empty))]
            df[r["child_key"]] = col
            if moved:
                self.sample_log.setdefault("participation_moves", {})[f"{e}.{r['child_key']}"] = moved
        return df

    def _fit_scd(self, tables):
        """Type 2 slowly changing dimensions (`scd`): rows are versions of a natural
        key, valid from valid_from to valid_to, the latest one current.  Fitted:
          * versions per natural key: Dirichlet(counts + 1/2) over 1..M;
          * the share of keys whose latest version is current (valid_to null):
            Beta(1 + current, 1 + closed);
          * the gap valid_to(v) - valid_from(v + 1) in days: Dirichlet(counts + 1/2)
            over the observed gaps (0 or -1 day in a clean history);
          * stable columns: equal across the versions of a key on at least 99 % of
            keys with 2+ versions (repeated from the key's first version);
          * the current flag: a column with one value on current rows and another
            on the rest.
        All weights are drawn once per dataset."""
        self.scd = {}
        T = self.spec["tables"]
        for t, Tt in T.items():
            sc = Tt.get("scd")
            if not sc or t not in tables or t in self.copied:
                continue
            df = tables[t]
            nk, vf, vt = sc["natural_key"], sc["valid_from"], sc.get("valid_to")
            if nk not in df.columns or vf not in df.columns:
                continue
            key = _keystr(df[nk])
            start = pd.to_datetime(df[vf], errors="coerce", format="mixed")
            end = pd.to_datetime(df[vt], errors="coerce", format="mixed") if vt in df.columns else None
            ok = key.notna().to_numpy()
            sizes = key[ok].value_counts()
            M = int(min(sizes.max(), _setting(self, "detection", "scd_max_versions", 50)))
            vcount = np.bincount(np.minimum(sizes.to_numpy(), M), minlength=M + 1)[1:].astype(float)
            fr = pd.DataFrame({"k": key, "s": start, "e": end if end is not None else pd.NaT}).loc[ok]
            fr = fr.sort_values(["k", "s"])
            last = ~fr.duplicated("k", keep="last")
            cur_h = float(fr["e"][last].isna().sum()) if end is not None else float(last.sum())
            cur_n = float(last.sum())
            nxt = fr.groupby("k")["s"].shift(-1)
            gap = ((fr["e"] - nxt).dt.days).dropna()
            gv, gc = (np.unique(gap.to_numpy(), return_counts=True) if len(gap) else (np.zeros(0), np.zeros(0)))
            if len(gv) > 50:
                keep = np.argsort(gc)[-50:]
                gv, gc = gv[keep], gc[keep]
            # lengths of closed latest versions (days), for a latest version drawn closed
            span = (fr["e"] - fr["s"])[last].dropna()
            dur = span.dt.days.to_numpy(dtype=float)
            # share of closed latest versions that end after they start (on the spans, so a
            # positive span under one day counts): a source whose intervals are not well formed
            # (end dates loaded before the start, placeholder ends) keeps its own lengths, signs
            # included, instead of having them forced positive
            wf = float((span > pd.Timedelta(0)).mean()) if len(span) else 1.0
            dur = np.quantile(dur, np.linspace(0, 1, 51)) if len(dur) > 51 else dur
            # days from one version's start to the next one's (a version's length): a start
            # drawn on or before the previous version's start moves this far past it
            step = (nxt - fr["s"]).dt.days.dropna().to_numpy(dtype=float)
            step = step[step > 0]
            step = np.quantile(step, np.linspace(0, 1, 51)) if len(step) > 51 else step
            # start dates of later versions (51 quantiles, days since the epoch): a moved start
            # lands on the first of them past the previous version, so release-style starts
            # (a few shared dates) stay on the source's dates
            later = fr["s"][fr.duplicated("k", keep="first") & fr["s"].notna()]
            ls = later.to_numpy(dtype="datetime64[ns]").astype("datetime64[D]").astype(np.int64)
            ls = np.unique(np.round(np.quantile(ls, np.linspace(0, 1, 51))).astype(np.int64)) if len(ls) else ls
            multi = sizes[sizes >= 2].index
            skip = {Tt.get("primary_key"), nk, vf, vt} | {r["child_key"] for r in self.fk[t]} | set(self.lookups[t]) \
                | set(self.derived[t])
            cur = sc.get("current")
            stable = sc.get("stable")
            if stable in (None, "auto"):
                stable = []
                inm = key.isin(set(multi)).to_numpy()
                for c, cs in Tt["columns"].items():
                    if c in skip or c not in df.columns or cs["type"] in ("id", "text", "binary") or not inm.any():
                        continue
                    nun = pd.Series(_keystr(df[c]).fillna("\x00").to_numpy()[inm]).groupby(key.to_numpy()[inm]).nunique()
                    if float((nun == 1).mean()) >= _setting(self, "detection", "scd_stable_share", 0.99):
                        stable.append(c)
            if cur is None and end is not None:
                isnull = end.isna().to_numpy()
                for c, cs in Tt["columns"].items():
                    if c in skip or c not in df.columns or cs["type"] in ("id", "text", "binary"):
                        continue
                    v = _keystr(df[c])
                    a, b = v[isnull].fillna("\x00null"), v[~isnull].fillna("\x00null")
                    if len(a) and len(b) and a.nunique() == 1 and b.nunique() == 1 and a.iloc[0] != b.iloc[0]:
                        raw = df[c]
                        cur = {"column": c, "value": raw[isnull].iloc[0],
                               "other": None if b.iloc[0] == "\x00null" else raw[~isnull].iloc[0]}
                        break
            st = {"nk": nk, "vf": vf, "vt": vt if vt in df.columns else None, "vcount": vcount,
                  "cur_h": cur_h, "cur_n": cur_n, "gaps": gv, "gcount": gc.astype(float), "stable": stable,
                  "current": cur, "dur": dur, "step": step, "starts": ls,
                  "wellformed": wf >= _setting(self, "detection", "scd_wellformed_share", 0.99)}

            def draw(rng, st=st):
                st["vw"] = rng.dirichlet(st["vcount"] + 0.5)
                st["pcur"] = float(rng.beta(1 + st["cur_h"], 1 + st["cur_n"] - st["cur_h"]))
                st["gw"] = rng.dirichlet(st["gcount"] + 0.5) if len(st["gcount"]) else None
            self._register(draw)
            self.scd[t] = st
            self.log["decisions"].setdefault(t, {})["scd type 2"] = (
                f"{int(sizes.size)} natural keys, {len(df)} versions (up to {M} per key); stable columns: "
                f"{', '.join(stable) or 'none'}; current flag: {cur['column'] if cur else 'none'}")

    def _apply_scd(self, t, df, seg, out=None):
        """Groups the synthetic rows into natural keys: group sizes from the drawn
        version law; rows of one segment grouped together (similar versions).  A
        row whose modelled valid_to is null (an open version, drawn by the row model
        with its segment, so the facts that point at it keep their link) becomes the
        latest version of its key: open rows are spread one per key where possible,
        and within a key the drawn start dates are given in order to the closed rows
        first and the open row last.  The key's code and its stable columns come
        from its first row; valid_to of each earlier version = next valid_from + a
        drawn gap.  Without a valid_to column the latest version is current with
        the drawn share."""
        st = getattr(self, "scd", {}).get(t)
        n = len(df)
        if st is None or not n:
            return df
        rng = self.rng
        M = len(st["vw"])
        segv = np.asarray(seg) if seg is not None and len(seg) == n else np.zeros(n, int)
        nk, vf, vt = st["nk"], st["vf"], st["vt"]
        # keys never span two strata (a column that stratifies the segments, such as a
        # sales-person flag, stays constant per key); inside a stratum, rows of one
        # segment are grouped together (similar versions)
        sc_ = getattr(self, "attr_strata", {}).get(t)
        blk = (pd.factorize(_keystr(df[sc_]).fillna("\x00"))[0] if sc_ in df.columns else np.zeros(n, int))
        perm = np.lexsort((rng.random(n), segv, blk))
        _, seg_n = np.unique(blk[perm], return_counts=True)
        parts = []
        for m in seg_n:
            draws = rng.choice(M, size=int(m), p=st["vw"]) + 1      # at most m keys are needed
            cum = np.cumsum(draws)
            G = int(np.searchsorted(cum, m)) + 1
            sz = draws[:G].copy()
            sz[-1] -= int(cum[G - 1]) - int(m)
            parts.append(sz[sz > 0])
        sizes = np.concatenate(parts) if parts else np.zeros(0, int)
        gid = np.empty(n, dtype=np.int64)
        gid[perm] = np.repeat(np.arange(len(sizes)), sizes)
        mo = pd.isna(df[vt]).to_numpy() if vt is not None else np.zeros(n, bool)
        if mo.any():
            # spread open rows one per key: an extra open row swaps places with a
            # closed row of a key that has none (same segment first)
            nopen = np.bincount(gid, weights=mo.astype(float), minlength=len(sizes)).astype(int)
            seen = np.zeros(len(sizes), bool)
            extra = []
            for i in rng.permutation(np.flatnonzero(mo)):
                if seen[gid[i]]:
                    extra.append(i)
                seen[gid[i]] = True
            free = np.flatnonzero(~mo & (nopen[gid] == 0))
            free = free[rng.permutation(len(free))]
            by_seg = pd.Series(free).groupby(segv[free]).apply(list).to_dict() if len(free) else {}
            pool = pd.Series(free).groupby(blk[free]).apply(list).to_dict() if len(free) else {}
            used = set()
            for i in extra:
                cand = by_seg.get(segv[i], [])
                j = None
                while cand:
                    c = cand.pop()
                    if c not in used and nopen[gid[c]] == 0:
                        j = c
                        break
                while j is None and pool.get(blk[i]):
                    c = pool[blk[i]].pop()
                    if c not in used and nopen[gid[c]] == 0:
                        j = c
                if j is None:
                    continue        # swaps stay inside a stratum
                used.add(j)
                gi, gj = gid[i], gid[j]
                gid[i], gid[j] = gj, gi
                nopen[gi] -= 1
                nopen[gj] += 1
        first = np.full(len(sizes), -1, dtype=np.int64)
        o1 = np.lexsort((mo, gid))
        first[gid[o1][::-1]] = o1[::-1]
        df[nk] = df[nk].to_numpy(dtype=object)[first[gid]]
        for c in st["stable"] + [h for h in _hidden_cols(df) if h.startswith("__dist_") and h[7:] in st["stable"]]:
            if c in df.columns:
                vals = df[c].to_numpy(dtype=object)[first[gid]]
                try:
                    df[c] = pd.Series(vals, index=df.index).astype(df[c].dtype)
                except (TypeError, ValueError):
                    df[c] = vals
        as_str = df[vf].dtype == object
        s_ = pd.to_datetime(df[vf], errors="coerce", format="mixed")
        s64 = s_.to_numpy(dtype="datetime64[ns]")
        # rows: closed versions by start, the open one last; start dates: sorted within the key
        order = np.lexsort((s64.astype(np.int64), mo, gid))
        sv = s64[np.lexsort((s64.astype(np.int64), gid))]
        g_o = gid[order]
        # strictly increasing within a key, versions no shorter than the source's shortest: a
        # start closer to the previous one than that (two rows drew the same or nearby dates)
        # moves to the first later-version start of the source (quantiles) past that point, or,
        # past the last of them, by a version length drawn from the source's
        stp = st.get("step")
        has = stp is not None and len(stp) > 0
        steps = (np.round(stp[rng.integers(0, len(stp), size=n)]).astype(np.int64) if has
                 else np.ones(n, dtype=np.int64))
        steps = np.maximum(steps, 1)
        shortest = np.timedelta64(max(int(np.floor(stp.min())), 1) if has else 1, "D")
        ls = st.get("starts")
        ls = ls if ls is not None and len(ls) else None
        for i in range(1, n):
            if g_o[i] == g_o[i - 1] and not np.isnat(sv[i]) and not np.isnat(sv[i - 1]) \
                    and sv[i] < sv[i - 1] + shortest:
                target = (sv[i - 1] + shortest).astype("datetime64[D]").astype(np.int64)
                j = np.searchsorted(ls, target) if ls is not None else 0
                if ls is not None and j < len(ls):
                    sv[i] = np.datetime64(int(ls[j]), "D").astype("datetime64[ns]")
                else:
                    sv[i] = sv[i - 1] + np.timedelta64(int(steps[i]), "D")
        if ls is not None:
            # a key with later versions that ran past the source's last later-version start takes
            # the last of those starts for its later versions (in order) when there are enough and
            # they follow its first start; the first version's start (when the entity appeared) is
            # kept unless it leaves no room for them, and a key with one version is never moved
            top = np.datetime64(int(ls[-1]), "D").astype("datetime64[ns]")
            bounds = np.flatnonzero(np.r_[True, g_o[1:] != g_o[:-1], True])
            for a, b in zip(bounds[:-1], bounds[1:]):
                v = b - a
                if v < 2 or v - 1 > len(ls) or np.isnat(sv[a:b]).any() or sv[b - 1] <= top:
                    continue
                later = np.array([np.datetime64(int(x), "D") for x in ls[-(v - 1):]], dtype="datetime64[ns]")
                if later[0] >= sv[a] + shortest:
                    sv[a + 1:b] = later
                elif v <= len(ls):
                    # the first start leaves no room for the later versions before the last
                    # later-version start: the whole key takes the last v of those starts
                    sv[a:b] = np.array([np.datetime64(int(x), "D") for x in ls[-v:]], dtype="datetime64[ns]")
        newstart = np.empty(n, dtype="datetime64[ns]")
        newstart[order] = sv
        is_last = np.r_[g_o[1:] != g_o[:-1], True]
        nxt = np.r_[sv[1:], np.datetime64("NaT")]
        cur_rows = np.zeros(n, bool)
        if vt is not None:
            e_ = pd.to_datetime(df[vt], errors="coerce", format="mixed").to_numpy(dtype="datetime64[ns]")[order]
            gap = np.zeros(n) if st["gw"] is None else st["gaps"][rng.choice(len(st["gaps"]), size=n, p=st["gw"])]
            # a latest version drawn closed but ending on or before its (possibly moved) start
            # takes a closed length from the source instead: a closed latest version's length,
            # else (no closed latest version in the source) a version length
            lens = st["dur"] if len(st["dur"]) else (st["step"] if has else np.ones(1))
            dd = lens[rng.integers(0, len(lens), size=n)]
            if st.get("wellformed", True):
                dd = np.maximum(dd, 1)
                fix = (e_ <= sv) if not len(st["dur"]) else (np.isnat(e_) | (e_ <= sv))
            else:
                # the source's closed latest versions often end on or before their start
                # (detection.scd_wellformed_share): the drawn end is kept, and a missing one
                # takes a source length with its sign
                fix = np.isnat(e_)
            e_ = np.where(fix, sv + (dd * 86400e9).astype("timedelta64[ns]"), e_)
            ev = np.where(is_last, e_, nxt + (gap * 86400e9).astype("timedelta64[ns]"))
            # the open version is the row the model drew open (one per key after the spread)
            current = is_last & (mo[order] if mo.any() else (rng.random(n) < st["pcur"]))
            ev = np.where(current, np.datetime64("NaT"), ev)
            newend = np.empty(n, dtype="datetime64[ns]")
            newend[order] = ev
            cur_rows[order] = current
            fmt = (lambda a: pd.Series(pd.DatetimeIndex(a).strftime("%Y-%m-%d"), dtype=object).where(~np.isnat(a), None)
                   .to_numpy()) if as_str else (lambda a: a)
            df[vt] = fmt(newend)
        else:
            cur_rows[order] = is_last
        df[vf] = (pd.Series(pd.DatetimeIndex(newstart).strftime("%Y-%m-%d"), dtype=object).where(~np.isnat(newstart), None)
                  .to_numpy() if as_str else newstart)
        cur = st["current"]
        if cur and cur["column"] in df.columns:
            df[cur["column"]] = np.where(cur_rows, cur["value"], cur["other"])
        # a version date stored as an offset from another column (start = hire date +
        # gap): the hidden offset is set so that recomputing gives the new date
        from .expr import _days
        from .transform import _day_target, offset_days
        for o in self.plan.col_offsets:
            if o["table"] != t or o["column"] not in (vf, vt) or o["unit"] != "day":
                continue
            paths = [o["base"]] + ([o["fallback"]] if o.get("fallback") else [])
            if any("." in p for p in paths) and out is None:
                continue
            if any("." not in p and p not in df.columns for p in paths):
                continue

            def read(p, df=df, out=out):
                # a base through foreign keys (start = the employer's founding date + gap):
                # read from the parent rows, as the derive pass will
                return self._resolver(t, df, out)(p) if "." in p else df[p]
            tgt = _days(df[o["column"]].to_numpy(dtype=object))
            # a date target is taken at its calendar day, as in the fit (Prop. 2000)
            off = (np.floor(tgt) if _day_target(o) else tgt) - offset_days(o, read)
            df[o["offset"]] = pd.array(np.where(np.isnan(off), np.nan, np.round(off)), dtype="Float64") \
                .astype("Int64") if o["type"] == "integer" else off
        return df

    def _apply_distributions(self, t, df):
        """Columns whose law the user states (`distribution` on a column) are drawn
        from it, independently of the other columns, once per row (kept in a hidden
        column so that redraws of other columns do not change them):
          fixed {value}; categorical {probabilities: {level: p}}; uniform {min, max};
          normal {mean, sd, min?, max?}; lognormal {mean, sd} (of the log);
          poisson {mean}; date_range {start, end}; sequence {start, step};
          empirical (the source values, resampled with Bayesian-bootstrap weights:
          the column keeps its marginal but loses its dependence on the others).
        A null share `nulls` (0 by default) applies to every kind."""
        T = self.spec["tables"][t]
        for c, cs in T["columns"].items():
            d = cs.get("distribution")
            if not d or not len(df) or c not in df.columns and cs["type"] in ("lookup",):
                continue
            hc = f"__dist_{c}"
            rows = _fresh_rows(df, hc)
            if not rows.any():
                df[c] = df[hc].to_numpy(dtype=object) if df[hc].dtype == object else df[hc].to_numpy()
                continue
            n = int(rows.sum())
            rng = self.rng
            k = d["kind"]
            if k == "fixed":
                v = np.full(n, d["value"], dtype=object)
            elif k == "categorical":
                lv = list(d["probabilities"])
                p = np.array([float(d["probabilities"][x]) for x in lv])
                v = np.array(lv, dtype=object)[rng.choice(len(lv), size=n, p=p / p.sum())]
            elif k == "uniform":
                v = rng.uniform(float(d["min"]), float(d["max"]), n)
            elif k == "normal":
                v = rng.normal(float(d["mean"]), float(d["sd"]), n)
            elif k == "lognormal":
                v = np.exp(rng.normal(float(d["mean"]), float(d["sd"]), n))
            elif k == "poisson":
                v = rng.poisson(float(d["mean"]), n).astype(float)
            elif k == "date_range":
                a, b = pd.Timestamp(d["start"]), pd.Timestamp(d["end"])
                v = (a + pd.to_timedelta(rng.integers(0, (b - a).days + 1, n), "D")).strftime("%Y-%m-%d").to_numpy(
                    dtype=object)
            elif k == "sequence":
                v = float(d.get("start", 1)) + float(d.get("step", 1)) * np.flatnonzero(rows)
            elif k == "empirical":
                src = self.dist_src.get((t, c), np.zeros(0, dtype=object))
                v = src[rng.choice(len(src), size=n, p=self._bb(("dist", t, c), len(src), rng))] if len(src) \
                    else np.full(n, None, dtype=object)
            else:
                continue
            if k in ("uniform", "normal", "lognormal", "poisson", "sequence"):
                v = np.clip(v, float(d.get("min", -np.inf)), float(d.get("max", np.inf)))
                if cs["type"] == "integer":
                    v = np.round(v)
                elif d.get("decimals") is not None:
                    v = np.round(v, int(d["decimals"]))
            if d.get("nulls"):
                v = np.asarray(v, dtype=object)
                v[rng.random(n) < float(d["nulls"])] = None
            if rows.all():
                df[hc] = v
            else:
                # only rows drawn afresh (new or redrawn rows) get new values; a drawn
                # null is a value too and is kept
                col = df[hc].to_numpy(dtype=object, copy=True)
                col[rows] = np.asarray(v, dtype=object)
                df[hc] = col if np.asarray(v).dtype == object else pd.to_numeric(pd.Series(col), errors="coerce").to_numpy()
            df[c] = df[hc].to_numpy(dtype=object) if df[hc].dtype == object else df[hc].to_numpy()
        return df

    def _apply_bridge(self, t, df):
        """Bridge weights (`bridge: {group, weight}`): the weights of a group (the
        accounts of one customer, the diagnoses of one stay) sum to `total` (1 by
        default), as allocation factors must.  The modelled weights are kept up to
        a common factor: w_i <- total * w_i / sum of the group's w (a Dirichlet
        draw when the weights are Gamma draws), rounded to the source precision
        with the rounding remainder put on the group's largest weight."""
        br = self.spec["tables"][t].get("bridge")
        if not br or not len(df) or br.get("weight") not in df.columns or br.get("group") not in df.columns:
            return df
        total = float(br.get("total", 1.0))
        w = pd.to_numeric(df[br["weight"]], errors="coerce").to_numpy(dtype=float)
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        g = pd.factorize(_keystr(df[br["group"]]), use_na_sentinel=False)[0]
        tot = np.bincount(g, weights=w)
        cnt = np.bincount(g)
        w = np.where(tot[g] > 0, w / np.maximum(tot[g], 1e-300), 1.0 / cnt[g]) * total
        d = br.get("decimals")
        if d is not None:
            w = np.round(w, int(d))
            rem = total - np.bincount(g, weights=w)
            big = pd.Series(w).groupby(g).idxmax().to_numpy()
            w[big] = np.round(w[big] + rem, int(d))
        df[br["weight"]] = w
        return df

    def _apply_group_effects(self, t, df, out):
        """Group effects (`group_effects`): a value shared by all rows of a group
        (one price factor per category and day).  Model: u_g drawn once per group
        and given to its rows, a shared random effect (Hu, Reiter & Wang 2018).
        u_g is drawn from the row model's predictive law at a representative row
        of the group: the row with the smallest of a uniform priority drawn once per
        row and kept in a hidden column, so recomputing after redraws keeps the same
        representative.  Rows with a null group key keep their own value."""
        ges = self.spec["tables"][t].get("group_effects") or []
        if not ges or not len(df):
            return df, False
        res = self._resolver(t, df, out)
        changed = False
        for g in ges:
            c = g["column"]
            if c not in df.columns:
                continue
            try:
                keys = [res(b) if "." in b else df[b] for b in g["by"]]
            except KeyError:
                continue
            pc = f"__ge_r_{c}"
            if pc not in df.columns:
                df[pc] = self.rng.random(len(df))
            else:
                rows = _fresh_rows(df, pc)
                if rows.any():
                    pv = df[pc].to_numpy(dtype=float, copy=True)
                    pv[rows] = self.rng.random(int(rows.sum()))
                    df[pc] = pv
            kf = pd.DataFrame({i: _keystr(pd.Series(np.asarray(k, dtype=object))) for i, k in enumerate(keys)})
            code = kf.groupby(list(kf.columns), dropna=True, sort=False).ngroup().to_numpy()
            idx = np.flatnonzero(code >= 0)
            if not len(idx):
                continue
            rep = pd.Series(df[pc].to_numpy()[idx], index=idx).groupby(code[idx]).idxmin()
            vals = df[c].to_numpy(dtype=object)
            new = vals.copy()
            new[idx] = vals[rep.loc[code[idx]].to_numpy()]
            if not changed:
                same = pd.Series(new).astype(str).to_numpy() == pd.Series(vals).astype(str).to_numpy()
                changed = not bool(same.all())
            try:
                df[c] = pd.Series(new, index=df.index).astype(df[c].dtype)
            except (TypeError, ValueError):
                df[c] = new
        return df, changed

    def _fit_inclusion(self, tables):
        """Conditional inclusion dependencies (Bravo, Fan & Ma 2007): a link that
        never points at parent rows with a given level of a parent column (a null
        cost, a component that is never sold) although, if the referenced rows were
        a random subset, about D n_l / n of them would have that level (D distinct
        referenced rows, n_l of the n parent rows at the level).  With at least 10
        expected and none observed (probability about e^-10 under random
        selection) the level is excluded when the link chooses parent rows."""
        T = self.spec["tables"]
        self.cind = {}
        minexp = float(self.cfg["structure"].get("inclusion_min_expected", 10.0))
        if self.cfg["structure"].get("conditional_inclusion", "auto") in (False, "none"):
            return
        for t in T:
            fks = self.fk[t]
            for r in fks:
                p = r["parent"]
                if p == t or T[p]["role"] != "entity" or r["child_key"] not in tables[t]:
                    continue
                pk = T[p]["primary_key"]
                par = tables[p].drop_duplicates(pk)
                n = len(par)
                ref = set(_keystr(self._ref_values(t, r["child_key"], tables)).dropna())
                isref = _keystr(par[pk]).isin(ref).to_numpy()
                D = int(isref.sum())
                if n < 20 or D == 0 or D == n:
                    continue
                excl = []
                # strata columns are generated (exactly per stratum), so they can carry a rule
                # the parent's own foreign keys with few levels too (G4): products of a
                # subcategory that is never sold online are links two hops away whose
                # pairs (sale, subcategory) the source never has
                # a key value names the same row in the synthetic data only when the
                # referenced table keeps its source rows (mode copy); synthesized tables get
                # fresh keys, so their key values carry no level
                fk_levels = _setting(self, "structure", "inclusion_fk_levels", True)
                kept = getattr(self, "copied", set())
                pfks = {x["child_key"] for x in self.fk[p] if x["parent"] in kept} if fk_levels else set()
                skip = self._excluded(p) - set(self.lookups[p]) - set(self.derived[p]) \
                    - {getattr(self, "attr_strata", {}).get(p)} - pfks
                cand = [(c, cs, par[c]) for c, cs in T[p]["columns"].items()
                        if not (c in skip or c not in par or cs["type"] in ("text", "pii", "binary", "constant")
                                or (cs["type"] == "id" and c not in pfks))]
                # one hop further (product -> subcategory -> category): a category that is
                # never sold spreads over many small subcategories, none of which alone
                # carries the evidence
                for x in self.fk[p] if fk_levels else ():
                    g, gk = x["parent"], x["child_key"]
                    if g == p or g not in tables or gk not in par or T[g]["role"] != "entity":
                        continue
                    gt = tables[g].drop_duplicates(T[g]["primary_key"])
                    gmap = gt.set_index(_keystr(gt[T[g]["primary_key"]]))
                    for gc, gcs in T[g]["columns"].items():
                        if gc not in gt or gc == T[g]["primary_key"] or gcs["type"] not in ("categorical", "boolean", "id"):
                            continue
                        if gcs["type"] == "id" and gc not in {y["child_key"] for y in self.fk[g]
                                                              if y["parent"] in kept}:
                            continue
                        mapped = gmap[gc].reindex(_keystr(par[gk]).to_numpy())
                        cand.append((f"{gk}\x1f{g}\x1f{gc}", {"type": "categorical"},
                                     pd.Series(mapped.to_numpy(), index=par.index)))
                # every level of every candidate is one test of "never referenced
                # although D n_l / n references are expected"; under proportional
                # references P(0 | level) ~ exp(-D n_l / n), so with L tests the
                # family-wise error stays at exp(-minexp) when each needs
                # minexp + log L expected references (Bonferroni; Prop. 1786)
                maxlev = int(_setting(self, "structure", "inclusion_max_levels", 50))
                levs = []
                for c, cs, col in cand:
                    if (cs["type"] in ("categorical", "boolean") or c in pfks) and col.nunique() <= maxlev:
                        lev = _keystr(col).fillna("\x00null").to_numpy(dtype=object)
                    else:
                        lev = np.where(col.isna().to_numpy(), "\x00null", "value").astype(object)
                    levs.append((c, lev, pd.unique(lev)))
                need_e = minexp
                if _setting(self, "structure", "inclusion_multiplicity", "bonferroni") == "bonferroni":
                    need_e += float(np.log(max(sum(len(u) for _, _, u in levs), 1)))
                for c, lev, uniq in levs:
                    for l_ in uniq:
                        at = lev == l_
                        nl = int(at.sum())
                        if nl == n or isref[at].any():
                            continue
                        if D * nl / n >= need_e:
                            excl.append((c, None if l_ == "\x00null" else l_, l_ == "value"))
                if excl:
                    self.cind[(t, r["child_key"])] = excl
                    self.log["decisions"].setdefault(t, {})[f"{r['name']} inclusion"] = (
                        "never references parent rows with " + "; ".join(
                            f"{_cind_name(c)} {'null' if v is None else ('set' if isval else '= ' + str(v))}"
                            for c, v, isval in excl))

    def _inclusion_mask(self, t, r, n, out):
        """1 for parent rows the link can point at, 0 for excluded levels."""
        rules = getattr(self, "cind", {}).get((t, r.get("child_key")))
        mask = np.ones(n)
        if not rules or r.get("virtual") or r["parent"] not in out:
            return mask
        par = out[r["parent"]]
        if len(par) != n:
            return mask
        for c, v, isval in rules:
            if "\x1f" in c:            # a level of the parent's parent (product -> subcategory -> category)
                gk, g, gc = c.split("\x1f")
                if gk not in par or g not in out or gc not in out[g]:
                    continue
                gt = out[g].drop_duplicates(self.spec["tables"][g]["primary_key"])
                gmap = gt.set_index(_keystr(gt[self.spec["tables"][g]["primary_key"]]))[gc]
                col = pd.Series(gmap.reindex(_keystr(par[gk]).to_numpy()).to_numpy(), index=par.index)
            elif c not in par:
                continue
            else:
                col = par[c]
            if v is None:
                mask[col.isna().to_numpy()] = 0
            elif isval:
                mask[col.notna().to_numpy()] = 0
            else:
                mask[(_keystr(col) == v).to_numpy()] = 0
        if mask.sum() == 0:
            return np.ones(n)
        return mask

    def _aggregates(self, out):
        """Cross-table aggregate rules: a parent column computed from its children
        (count, sum, ...), bottom-up; then lookups and derive rules of every
        synthesised table are re-applied in dependency order, so that columns
        defined from an aggregate (directly or through a lookup) stay exact."""
        rules = [r for r in self.spec["rules"] if r["type"] == "aggregate"]
        if not rules:
            return
        T = self.spec["tables"]
        for t in reversed(self.all_order):
            mine = [r for r in rules if r["table"] == t]
            for r in mine:
                val = compute_aggregate(self.spec, r, out)
                d = self.agg_decimals.get((t, r["column"]))
                if d is not None and T[t]["columns"][r["column"]]["type"] == "float":
                    val = np.round(pd.to_numeric(pd.Series(np.asarray(val)), errors="coerce").to_numpy(dtype=float), d)
                out[t][r["column"]] = val
            if mine and t not in self.copied:
                # columns derived from these aggregates (gross = 2 * total) are needed
                # now by the aggregates of the tables above (spend = sum of gross);
                # the top-down pass below recomputes them with the final lookups
                for r in [r for r in self.spec["rules"] if r["table"] == t and r["type"] == "derive"]:
                    out[t] = self._apply_derive(t, out[t], r, out)
        for t in self.all_order:
            if t in self.copied:
                continue
            df = out[t]
            for c in self.lookups[t]:
                # plain paths and keyed lookups (a dict) alike, as in _computed
                df[c] = lookup_column(self.spec, t, c, df, out, self._resolver(t, df, out))
            for r in [r for r in self.spec["rules"] if r["table"] == t and r["type"] == "derive"]:
                df = self._apply_derive(t, df, r, out)
            for r in [r for r in self.spec["rules"] if r["table"] == t and r["type"] == "cumulative"]:
                if len(df):
                    df = self._cumulative(t, df, r, out)
            viol = self.sample_log["rule_violations"].setdefault(t, {})
            for r in [r for r in self.spec["rules"] if r["table"] == t and r["type"] == "check"]:
                viol[r["expr"]] = int((~rule_ok(df, r, self._resolver(t, df, out), T[t].get("primary_key"))).sum())
            out[t] = df[[c for c in T[t]["columns"]]]

    def _side_rng(self, tag, name):
        """A stream of its own for a repair that runs only when declared (tag: the proposition
        number), keyed by seed, dataset index and table: drawing from it leaves the data stream,
        and so every other table, as without the repair."""
        import zlib
        sb = getattr(self, "_stream_base", None)
        base, index = sb if isinstance(sb, tuple) else (int((getattr(self, "cfg", None) or {}).get("seed") or 0), 0)
        return np.random.default_rng(np.random.SeedSequence([base, int(tag), index, zlib.crc32(str(name).encode())]))

    def _relabel_strata(self, t, df, late, out):
        """scope: any rules over the table's stratum column (_attribute_strata: a disposition's
        type), which the late redraw cannot change because the column is set with the row's
        segment.  In each group with no satisfying row, one row that no child row references
        gets a level drawn from the satisfying rows' levels (Prop. 1915), kept only when every
        other check rule of the table that held on the row still holds and unique keys over the
        column stay unique.  Returns the table and the rows relabelled."""
        col = getattr(self, "attr_strata", {}).get(t)
        rules = [r for r in late if r.get("scope") == "any" and col and set(names_in(r["expr"])) == {col}]
        if not rules or _setting(self, "rules", "scope_any_relabel", "on") != "on":
            return df, 0
        T = self.spec["tables"]
        pk = T[t].get("primary_key")
        locked = self._child_locked(t, df, out)
        checks = [r for r in self.spec["rules"] if r["table"] == t and r["type"] == "check"]
        ukeys = [list(u) for u in T[t].get("unique", []) if col in u]

        def gkey(d, r):
            by = r["by"] if isinstance(r["by"], list) else [r["by"]]
            return _tuple_frame([_keystr(d[c]) for c in by])

        total = 0
        rng = self._side_rng(1915, t)
        for r in rules:
            # every other check rule (the other scope: any rules on the column included) that holds
            # on the table as it is now: a relabel may not break it, on the row or, for a rule on
            # one row of a group, in any group the row leaves or joins (the row in scope may move)
            others = [q for q in checks if q is not r]
            base = df
            before = [rule_ok(base, q, self._resolver(t, base, out), pk) for q in others]
            bkeys = {i: gkey(base, q) for i, q in enumerate(others) if is_scoped(q)}

            def accept(d, rows, others=others, before=before, bkeys=bkeys, base=base):
                ok = np.ones(len(rows), bool)
                res = self._resolver(t, d, out)
                for i, q in enumerate(others):
                    broke = before[i] & ~rule_ok(d, q, res, pk)
                    if not broke.any():
                        continue
                    if i not in bkeys:
                        ok &= ~broke[rows]
                        continue
                    nk = gkey(d, q)
                    bad = set(bkeys[i][broke].tolist()) | set(nk[broke].tolist())
                    ok &= np.array([a not in bad and b not in bad
                                    for a, b in zip(bkeys[i][rows], nk[rows])], dtype=bool)
                for u in ukeys:
                    ok &= ~(d.duplicated(subset=u, keep=False) & d[u].notna().all(axis=1)).to_numpy()[rows]
                return ok

            df, n_, left = relabel_any(df, r, col, rng, pk, self._resolver(t, df, out), locked, accept)
            total += n_
            if left:
                self.sample_log["warnings"].append(f"{t}: {left} groups still break the rule {describe(r)!r}: "
                                            "no free row took a satisfying level")
        # a group no accepted draw could satisfy is reported for every rule it still breaks
        res = self._resolver(t, df, out)
        for r in rules:
            left = int((~rule_ok(df, r, res, pk)).sum())
            if left:
                self.sample_log.setdefault("late_rules", {}).setdefault(t, {}).setdefault(
                    "relabel_left", {})[describe(r)] = left
        return df, total

    def _child_locked(self, t, df, out):
        """Rows of t that a child row already drawn references: a relabel keeps their level,
        since a child's rules and counts read it (every row when a parent key is composite)."""
        from .prepare import _keystr
        locked = np.zeros(len(df), bool)
        for r in self.spec["relationships"]:
            if r["parent"] != t or r["child"] not in out:
                continue
            if isinstance(r["child_key"], list) or isinstance(r["parent_key"], list) \
                    or r["parent_key"] not in df.columns:
                locked[:] = True
                break
            ks = set(_keystr(out[r["child"]][r["child_key"]]).dropna())
            locked |= _keystr(df[r["parent_key"]]).isin(ks).to_numpy()
        return locked

    def _relabel_unique(self, e, df, out, scol, ukeys, used, karr, valid, key_ok, tries=20):
        """Rows the unique-key repair of _constrain_entity left invalid where a unique key holds
        the table's stratum column (Prop. 1918).  The strata are drawn per row, so their counts
        can exceed what the key allows (one owner more than there are accounts): no parent move
        then places the row.  Such a row takes a level of the column drawn from the table's own
        level frequencies (without replacement, at most ``tries`` levels), kept only when every
        unique key of the row is then free, its key rules hold, and every check rule of the table
        that held on any row still holds.  Rows referenced by children already drawn keep their
        level.  Changes df, karr, used and valid in place; returns the rows relabelled."""
        pk = self.spec["tables"][e].get("primary_key")
        vc = df[scol].dropna().value_counts()
        if len(vc) < 2:
            return 0
        levels = vc.index.to_numpy(dtype=object)
        p = vc.to_numpy(dtype=float) / vc.sum()
        checks = [r for r in self.spec["rules"] if r["table"] == e and r["type"] == "check"]
        # the checks are judged on the columns drawn so far: a check that reads a column computed
        # later (a derive, a lookup) cannot be judged here, so the rows are left to the unresolved-row
        # path of _finish, as without the repair
        need = {n for r in checks for n in names_in(r["expr"]) if "." not in n}
        need |= {c for r in checks if is_scoped(r) for c in scope_columns(r)}
        if need - set(df.columns):
            return 0
        try:
            before = [rule_ok(df, r, self._resolver(e, df, out), pk) for r in checks]
        except (KeyError, ValueError):
            return 0
        locked = self._child_locked(e, df, out)
        rng = self._side_rng(1918, e)
        j = df.columns.get_loc(scol)
        # a rule on some or one row of a group reads the group's rows (the group the row leaves and,
        # when the column is one of the group's columns, the group it joins); any other rule the row alone
        ks = {c: _keystr(df[c]).to_numpy(dtype=object, copy=True) for c in df.columns}
        byk = {k: (r["by"] if isinstance(r["by"], list) else [r["by"]]) for k, r in enumerate(checks) if is_scoped(r)}

        def members(k, i, lv):
            old = np.ones(len(df), bool)
            for c in byk[k]:
                old &= ks[c] == ks[c][i]
            if scol not in byk[k]:
                return np.flatnonzero(old)
            lk = _keystr(pd.Series([lv], dtype=object)).iat[0]
            new = ks[scol] == lk
            for c in byk[k]:
                if c != scol:
                    new &= ks[c] == ks[c][i]
            return np.flatnonzero(old | new)

        def holds(i, lv):
            for k, (b, r) in enumerate(zip(before, checks)):
                rows = members(k, i, lv) if k in byk else np.array([i])
                sub = df.iloc[rows].copy()
                sub[scol] = sub[scol].astype(object)
                sub.iloc[int(np.flatnonzero(rows == i)[0]), j] = lv
                if not (~b[rows] | rule_ok(sub, r, self._resolver(e, sub, out), pk)).all():
                    return False
            return True

        def keys_of(i):
            return [tuple(karr[c][i] for c in u) if len(u) > 1 else karr[u[0]][i] for u in ukeys]

        done = 0
        for i in rng.permutation(np.flatnonzero(~valid & ~locked)):
            old = karr[scol][i]
            order = levels[rng.choice(len(levels), size=min(tries, len(levels)), replace=False, p=p)]
            for lv in order:
                if lv == old:
                    continue
                karr[scol][i] = lv
                nk = keys_of(i)
                if any(not _has_null(k) and used[ui].get(k, i) != i for ui, k in enumerate(nk)):
                    continue
                one = df.iloc[[i]].copy()
                one[scol] = one[scol].astype(object)
                one.iloc[0, j] = lv
                if not bool(key_ok(one)[0][0]) or not holds(i, lv):
                    continue
                df.iat[i, j] = lv
                ks[scol][i] = _keystr(pd.Series([lv], dtype=object)).iat[0]
                for ui, k in enumerate(nk):
                    if not _has_null(k):
                        used[ui][k] = i
                valid[i] = True
                done += 1
                break
            if not valid[i]:
                karr[scol][i] = old
        if done:
            self.sample_log["warnings"].append(
                f"{e}: {done} rows took another {scol} level so that its unique keys hold "
                "(the drawn strata held more rows of a level than the key allows)")
        return done

    def _late_blocker(self, t, df, out):
        """Why the rows of t cannot be redrawn after the aggregates (None when they
        can): the redraw replaces the row's modelled attributes, so it is made only
        where nothing computed earlier from those attributes would go stale."""
        T = self.spec["tables"]
        tm = self.tm.get(t)
        if tm is None or not tm.fitted or not tm.out_cols:
            return "no modelled attributes to redraw"
        cols = {c for c in tm.out_cols if c in df.columns}
        if not cols:
            return "no modelled attributes to redraw"
        if getattr(self, "_scen", None) is not None:
            return "a scenario maps the finished rows"
        if t in getattr(self, "scd", {}) or t in getattr(self, "seq", {}):
            return "version dates or event sequences are computed from the attributes"
        if tm.uses_family:
            return "the generator draws rows given their family"
        if any(r["type"] == "cumulative" and r["table"] == t for r in self.spec["rules"]):
            return "a cumulative rule reads the table's rows in order"
        if any(r.get("anchor") in cols for r in self.fk[t]):
            return "an anchored link is drawn from the attributes"
        if T[t].get("bridge") and T[t]["bridge"].get("weight") in cols:
            return "bridge weights are normalised per group"
        for c, cs in T[t]["columns"].items():
            if cs["type"] != "text":
                continue
            tc = getattr(self, "text", {}).get((t, c))
            if (set(_textgen.condition_cols(cs.get("text") or {})) | set(getattr(tc, "cols", None) or ())) & cols:
                return f"text column {c} is generated given the attributes"
        for r in self.spec["relationships"]:
            if r["parent"] != t or r["child"] == t:
                continue
            if r.get("anchor") in cols:
                return f"links of {r['child']} were drawn from these attributes"
            ck = r["child_key"]
            # inclusion masks are fitted on single-column links only; a composite key has none
            excl = () if isinstance(ck, (list, tuple)) else (getattr(self, "cind", {}) or {}).get((r["child"], ck), ())
            for c, _, _ in excl:
                if c in cols:
                    return f"links of {r['child']} exclude parent rows by {t}.{c}"
        for (t2, _ck), excl in (getattr(self, "cind", {}) or {}).items():
            for c, _, _ in excl:
                parts = str(c).split("\x1f")
                if len(parts) == 3 and parts[1] == t and parts[2] in cols:
                    return f"links of {t2} exclude parent rows by {t}.{parts[2]}"
        if self.derived_keys.get(t) or any(cs.get("offset_from") or cs.get("ratio_of") for cs in T[t]["columns"].values()):
            return "offset or ratio columns are computed from the drawn values"
        for f, amap in (getattr(self, "aux_map", {}) or {}).items():
            if any(p == t and c in cols for _, _, p, c in amap):
                return f"the rows of {f} were drawn given these attributes"
        for t2, ts in T.items():
            if t2 == t:
                continue
            for c2, cs in ts["columns"].items():
                for key in ("offset_from", "ratio_of"):
                    path = cs.get(key)
                    if isinstance(path, str) and "." in path:
                        try:
                            _, (pt, pc) = resolve_path(self.spec, t2, path)
                        except (KeyError, ValueError, SpecError):
                            continue
                        if pt == t and pc in cols:
                            return f"{t2}.{c2} is computed from {t}.{pc}"
        if T[t]["role"] == "fact":
            g = getattr(self, "_late_groups", {}).get(t)
            if g is None or len(g) != len(df):
                return "the rows' generator groups are not known"
            gv = getattr(self, "_given", {}).get(t)
            if gv is not None and len(gv) != len(df):
                return "the rows' conditioning values are not known"
        for g in T[t].get("group_effects") or []:
            if g.get("column") in cols:
                return f"group effect {g['column']} is shared by the rows of a group"
        # columns of other tables computed from t's attributes (lookups, and derives over
        # them) are refreshed by the aggregates pass: a rule reading one could break
        dep = {}
        for t2 in T:
            if t2 == t:
                continue
            for c2, path in (self.lookups.get(t2) or {}).items():
                if not (isinstance(path, str) and "." in path):
                    continue
                try:
                    _, (pt, pc) = resolve_path(self.spec, t2, path)
                except (KeyError, ValueError, SpecError):
                    continue
                if pt == t and pc in cols:
                    dep.setdefault(t2, set()).add(c2)
        for t2, dc in dep.items():
            for r in self.spec["rules"]:
                if r["table"] == t2 and r["type"] == "derive":
                    lhs, _ = split_assignment(r["expr"])
                    if set(names_in(r["expr"])) & dc:
                        dc.add(lhs)
            for r in self.spec["rules"]:
                if r["table"] == t2 and r["type"] == "check" and set(names_in(r["expr"])) & dc:
                    return f"a rule of {t2} reads a column looked up from {t}"
        for r in self.spec["rules"]:
            if r["type"] != "check" or r["table"] == t:
                continue
            for u in names_in(r["expr"]):
                if "." not in u:
                    continue
                try:
                    _, (pt, pc) = resolve_path(self.spec, r["table"], u)
                except (KeyError, ValueError, SpecError):
                    continue
                if pt == t and pc in cols:
                    return f"a rule of {r['table']} reads {t}.{pc}"
        return None

    def _enforce_late(self, out, ctx):
        """Late rules enforced (Prop. 1881).  A check rule that reads an aggregate
        column, on its own table or through a link (a card issued on or after its
        account's opening date, when that date is the first transaction's), can
        only be evaluated once every table is drawn and the aggregates computed.
        Rows that break one are redrawn here from their own conditional, as the
        rule redraws of _finish do: the row's modelled attributes from the
        generator given the row's segment (and conditioning values), accepted only
        when every late rule of the row holds, every other rule of the row that held
        still holds, unique keys over attributes stay unique, and the row is not a
        near copy (privacy.near_copy, as in _finish).  Rejection sampling from
        Q(x | z) restricted to the valid set is an exact draw from Q(x | z, rules)
        (the accepted law of _finish).  Rows not accepted within
        synthesis.rules.max_rejection_rounds keep their values and are reported.
        A redraw changes a table that an aggregate reads, so the aggregates (and the
        lookups and derives above them) are recomputed and the pass repeated, at
        most three times.  synthesis.rules.late: report keeps the 2.x behaviour."""
        enforce = _setting(self, "rules", "late", "enforce") == "enforce"
        # rules.late: report leaves the rules that read aggregates as they are drawn; a first/last/any
        # row rule that reads no aggregate is still enforced
        lates = {t: (c.get("late_rules") if enforce else c.get("scoped_plain")) or []
                 for t, c in self.cons.items()}
        T = self.spec["tables"]
        todo = [t for t in self.all_order if lates.get(t) and t in out
                and t not in self.copied and t in T]
        if not todo:
            return
        rng = self.rng
        maxr = int(self.cfg["rules"]["max_rejection_rounds"])
        log = self.sample_log.setdefault("late_rules", {})
        for _pass in range(3):
            changed = False
            for t in todo:
                df = out[t]
                if not len(df):
                    continue
                late = lates[t]
                res = self._resolver(t, df, out)
                pk = T[t].get("primary_key")
                bad = np.zeros(len(df), bool)
                for r in late:
                    bad |= ~rule_ok(df, r, res, pk)
                if not bad.any():
                    continue
                rec = log.setdefault(t, {"violating": int(bad.sum()), "redrawn": 0, "rounds": 0})
                df, nrel = self._relabel_strata(t, df, late, out)
                if nrel:
                    out[t] = df
                    changed = True
                    rec["relabelled"] = rec.get("relabelled", 0) + nrel
                    res = self._resolver(t, df, out)
                    bad = np.zeros(len(df), bool)
                    for r in late:
                        bad |= ~rule_ok(df, r, res, pk)
                    if not bad.any():
                        continue
                why = self._late_blocker(t, df, out)
                if why is not None:
                    rec["not_enforced"] = why
                    continue
                tm = self.tm[t]
                # columns with a stated distribution keep their draw (drawn apart from the others)
                cols = [c for c in tm.out_cols if c in df.columns
                        and not (T[t]["columns"].get(c) or {}).get("distribution")]
                # every column the redraw can change: attribute columns, lookups and derives
                changes = set(cols) | set(self.lookups[t]) | {
                    split_assignment(r["expr"])[0] for r in self.spec["rules"]
                    if r["table"] == t and r["type"] == "derive"}
                if not any(set(names_in(r["expr"])) & changes for r in late):
                    # the late rules read only columns drawn before the attributes (dates of
                    # a fact's time column, links): a redraw cannot change their outcome
                    rec["not_enforced"] = "the late rules read no column the redraw changes"
                    continue
                # the primary key moves only when the table's keys are renumbered by key_order after the redraw
                pk_moves = {pk} if T[t].get("key_order") else set()
                scols = {c for r in late if is_scoped(r) for c in scope_columns(r)}
                # a first/last-row rule picks its rows by group and order: a modelled group or order
                # column keeps its value in the redraw (the rest of the row is redrawn), so the rows
                # the rule speaks of stay the same
                held_cols = sorted(scols & set(cols))
                moved = sorted(scols & (changes | pk_moves) - set(held_cols))
                if moved:
                    # a group or order column computed from the redrawn columns (a lookup, a derive)
                    # or a key renumbered after the redraw would change which rows the rule speaks of
                    rec["not_enforced"] = f"the redraw changes {', '.join(moved)}, which a first/last-row rule orders by"
                    continue
                cols = [c for c in cols if c not in held_cols]
                # the rows each scoped rule speaks of (fixed: the redraw keeps groups and order)
                in_scope = {i: scope_mask(df, r, pk, res) for i, r in enumerate(late) if is_scoped(r)}
                # rows in a scope that break their scoped rule: the only rows the donor rounds redraw
                scoped_bad = np.zeros(len(df), bool)
                for i, m_ in in_scope.items():
                    scoped_bad |= m_ & ~check_mask(df, late[i]["expr"], res)
                others = [r for r in self.spec["rules"] if r["table"] == t and r["type"] == "check"
                          and r not in late]
                held = {i: check_mask(df, r["expr"], res) for i, r in enumerate(others)}
                # every unique key the redraw can change (mixed keys of a link and an attribute
                # included; the link itself is kept)
                # filtered keys (partial_unique) too: a row holds its key only where the filter holds,
                # judged on the values it keeps or the values proposed for it
                akeys = [(u, w) for u, w in [(u, None) for u in T[t].get("unique", [])]
                         + [(p_["columns"], p_["where"]) for p_ in T[t].get("partial_unique", []) or []]
                         if u and (set(u) | (names_in(w) if w else set())) & changes
                         and all(c in df.columns for c in u)]

                def kmember(frame, w, res_):
                    if w is None:
                        return np.ones(len(frame), bool)
                    return check_mask(frame, w, res_) & ~check_mask(frame, f"not ({w})", res_)

                def kvals(frame, u, m):
                    vals = list(map(_ukey, frame[u].astype(object).itertuples(index=False, name=None)))
                    return [k if m[j] else None for j, k in enumerate(vals)]
                groups = np.asarray(ctx["zs"][t]) if T[t]["role"] != "fact" else self._late_groups[t]
                gv = getattr(self, "_given", {}).get(t) if T[t]["role"] == "fact" else None
                ncg = self._near_copy_guard(t) if T[t]["role"] != "fact" else None
                nc_rounds = min(int((self.cfg.get("privacy") or {}).get("near_copy_rounds", 20)), maxr // 2)
                rounds, fixed = 0, 0
                # rows of a first/last-row rule left after the budget: a further budget drawn from the
                # groups of the rows in that scope that hold every late rule (Prop. 1911): the row's own
                # segment may give the required value next to no mass (a segment of withdrawals for an
                # account's opening deposit)
                extra = maxr if in_scope else 0
                while bad.any() and rounds < maxr + extra:
                    idx = np.flatnonzero(bad) if rounds < maxr else np.flatnonzero(bad & scoped_bad)
                    if not len(idx):
                        break
                    if rounds < maxr:
                        g_idx, gv_idx = groups[idx], (gv.iloc[idx] if gv is not None else None)
                    else:
                        donors = np.zeros(len(df), bool)
                        for m_ in in_scope.values():
                            donors |= m_
                        donors &= ~bad
                        donors = np.flatnonzero(donors)
                        if not len(donors):
                            break
                        pick = donors[rng.integers(0, len(donors), size=len(idx))]
                        g_idx, gv_idx = groups[pick], (gv.iloc[pick] if gv is not None else None)
                        rec["donor_rounds"] = rec.get("donor_rounds", 0) + 1
                    new = tm.sample(g_idx, rng, gv_idx)
                    sub = df.iloc[idx].copy()
                    for c in cols:
                        try:
                            sub[c] = pd.Series(new[c].to_numpy(dtype=object), index=sub.index).astype(df[c].dtype)
                        except (TypeError, ValueError):
                            sub[c] = new[c].to_numpy(dtype=object)
                    if self.code_links.get(t):
                        # redrawn code-link levels back to the code rows' keys, as in the first draw
                        sub = self._code_link_keys(t, sub, out)
                    rs = self._resolver(t, sub, out)
                    for c in self.lookups[t]:
                        sub[c] = lookup_column(self.spec, t, c, sub, out, rs)
                    for r in [r for r in self.spec["rules"] if r["table"] == t and r["type"] == "derive"]:
                        sub = self._apply_derive(t, sub, r, out)
                    rs = self._resolver(t, sub, out)
                    ok = np.ones(len(idx), bool)
                    for i, r in enumerate(late):
                        ok &= check_mask(sub, r["expr"], rs) | (~in_scope[i][idx] if i in in_scope else False)
                    for i, r in enumerate(others):
                        ok &= check_mask(sub, r["expr"], rs) | ~held[i][idx]
                    if ncg is not None and rounds < nc_rounds and ok.any():
                        # before the key fixed point: a row rejected here keeps its old key
                        ok[ok] &= ~ncg.near_copies(sub.iloc[np.flatnonzero(ok)])
                    if akeys:
                        # a rejected row keeps its old key, so the accepted rows must avoid it too;
                        # rejecting a row can expose its old key, hence the fixed point
                        rest = np.ones(len(df), bool)
                        rest[idx] = False
                        inn = [kmember(df, w, res) for _, w in akeys]
                        outside = [set(k for k in kvals(df.loc[rest], u, inn[q][rest]) if k is not None)
                                   for q, (u, _) in enumerate(akeys)]
                        oldk = [kvals(df.iloc[idx], u, inn[q][idx]) for q, (u, _) in enumerate(akeys)]
                        newk = [kvals(sub, u, kmember(sub, w, rs)) for u, w in akeys]
                        while True:
                            before_ok = ok.copy()
                            for q in range(len(akeys)):
                                taken = outside[q] | {k for j, k in enumerate(oldk[q]) if not ok[j] and k is not None}
                                seen = set()
                                for j, k in enumerate(newk[q]):
                                    if not ok[j] or k is None:
                                        continue
                                    if k in taken or k in seen:
                                        ok[j] = False
                                    else:
                                        seen.add(k)
                            if (ok == before_ok).all():
                                break
                    acc = idx[ok]
                    if len(acc):
                        for c in sub.columns:
                            col = df[c].to_numpy(dtype=object, copy=True)
                            col[acc] = sub[c].to_numpy(dtype=object)[ok]
                            try:
                                df[c] = pd.Series(col, index=df.index).astype(df[c].dtype)
                            except (TypeError, ValueError):
                                df[c] = col
                        bad[acc] = False
                        fixed += len(acc)
                    rounds += 1
                out[t] = df
                rec["redrawn"] += fixed
                rec["rounds"] += rounds
                rec["still_violating"] = int(bad.sum())
                if fixed:
                    changed = True
                    self._renumber_by_order(t, out, ctx["keys"])
            if not changed:
                break
            # the redrawn rows feed aggregates, lookups and derives of other tables: recomputed,
            # with the violations of every rule counted again on the final rows
            self._aggregates(out)
        for t, rec in log.items():
            # on the final rows (the last recompute can move an aggregate a late rule reads)
            df = out[t]
            res = self._resolver(t, df, out)
            bad = np.zeros(len(df), bool)
            for r in lates[t]:
                bad |= ~rule_ok(df, r, res, T[t].get("primary_key"))
            rec["still_violating"] = int(bad.sum())

    # ================================================================== report
    def model_summary(self):
        h = self.rm.history
        out = {"segments": {"caps": h["caps"], "occupied_before_merge": h["occupied_before_merge"],
                            "final": h["segments_final"], "merges": {k: len(v) for k, v in h.get("merges", {}).items()},
                            "strata": {e: {"by": v["by"] or [v.get("attr")], "count": len(v["labels"])}
                                       for e, v in self.strata_info.items()}},
               "gibbs_loglik_trace": h["loglik_trace"],
               "copied_tables": sorted(getattr(self, "copied", [])),
               "copulas": {t: self.tm[t].copula_info() for t in self.tm
                           if self.tm[t].cols and t not in getattr(self, "copied", set())},
               "dependency_groups": {t: self.tm[t].fd_groups for t in self.tm
                                     if self.tm[t].fd_groups and t not in getattr(self, "copied", set())},
               "independent_columns": {t: list(getattr(self.tm[t].generator, "independent", []))
                                       for t in self.tm if getattr(self.tm[t].generator, "independent", None)},
               "relations": {}, "warnings": self.log["warnings"], "timings": self.log["timings"],
               "decisions": self.log["decisions"]}
        for name, info in self.edge_info.items():
            rel = info["rel"]
            d = {"kind": rel.kind, "dispersion_index": [float(x) for x in info.get("dispersion", [])]}
            if rel.kind == "tree":
                M = info["psi"] * info["lam"][:, None]
                d["mean_matrix_spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(M))))
                d["frailty_on"] = bool(np.isfinite(info["frailty"]).any())
            else:
                d["frailty_on"] = bool(np.isfinite(info["parent_frailty"]).any())
                d["orphans"], d["nulls"] = info["orphans"], info["nulls"]
                d["parent_copied"] = bool(info.get("fixed_parent"))
                d["count_model"] = "dp" if info.get("count_dp") else ("1+poisson" if info.get("min_one") else "poisson")
            out["relations"][name] = d
        for f, info in self.fact_info.items():
            rel = info["rel"]
            d = {"kind": rel.kind, "model": info.get("model"), "dropped_rows": info["dropped"],
                 "anchor": info["anchor"], "nested": info["nested"],
                 "virtual_dimension": info.get("vdim"),
                 "multiplicity": info.get("multiplicity"),
                 "group_fallback": info.get("fallback"),
                 "dispersion_index_anchor": [float(x) for x in info.get("dispersion1", [])],
                 "dispersion_index_partner": [float(x) for x in info.get("dispersion2", [])],
                 "frailty_on": bool(np.isfinite(info["frailty1"]).any()),
                 "count_model": "dp" if info.get("count_dp") else ("1+poisson" if info.get("min_one") else "poisson"),
                 "time_buckets": len(info["time"]["buckets"]) if "time" in info else 0}
            if rel.kind == "occ":
                d["structural_blocks"] = {"p=0": int((rel.p == 0).sum()), "p=1": int((rel.p == 1).sum()),
                                          "other": int(((rel.p > 0) & (rel.p < 1)).sum())}
                d["inactive_anchor_segments"] = int((rel.pi == 0).sum())
            out["relations"][f] = d
        gens = {t: tm.generator.summary() | {"uncertainty": tm.copula_info()} for t, tm in self.tm.items()
                if tm.fitted and tm.generator.name != "copula"}
        if gens:
            out["generators"] = gens
        return out


def _order_key(values) -> np.ndarray:
    """Order key of a time column (contract 1.1 family order): seconds since the epoch, NaN for nulls."""
    t = pd.to_datetime(pd.Series(values).reset_index(drop=True), errors="coerce", utc=True).dt.tz_localize(None)
    out = np.full(len(t), np.nan)
    ok = t.notna().to_numpy()
    out[ok] = t[ok].astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
    return out


def _choice_rows(rng, P, k):
    """np.array([rng.choice(P.shape[1], p=P[k_i] / P[k_i].sum()) for k_i in k]) without the loop:
    Generator.choice(n, p=p) draws one uniform u and returns searchsorted(cdf, u,
    'right') with cdf = p.cumsum() / p.cumsum()[-1], and random(len(k)) gives the
    same uniforms as len(k) single calls, so the result and the random stream are
    identical."""
    k = np.asarray(k, dtype=np.int64)
    if not len(k):
        return np.zeros(0, dtype=np.int64)
    u = rng.random(len(k))
    out = np.empty(len(k), dtype=np.int64)
    for j in np.unique(k):
        cdf = (P[j] / P[j].sum()).cumsum()
        cdf /= cdf[-1]
        rows = np.flatnonzero(k == j)
        out[rows] = cdf.searchsorted(u[rows], side="right")
    return out


def _unique_codes(gen, n, rng, rounds=50):
    """n distinct values from a format-preserving generator: duplicates (and nulls,
    a key has none) are redrawn; when the formats cannot hold n distinct values a
    running number is appended to the rest."""
    gen.null_rate = 0.0
    out = pd.Series(gen.generate(n, rng), dtype=object)
    for _ in range(rounds):
        dup = out.duplicated(keep="first").to_numpy()
        if not dup.any():
            return out.to_numpy(dtype=object)
        out[dup] = gen.generate(int(dup.sum()), rng)
    dup = out.duplicated(keep="first").to_numpy()
    out[dup] = [f"{v}-{i}" for i, v in enumerate(out[dup])]
    return out.to_numpy(dtype=object)


def _round_margins(X, R, C):
    """An integer matrix with row sums R and column sums C (sum R = sum C) near the real
    matrix X that has those margins, zero wherever X is: each row rounded by largest
    remainders, then single units moved within rows from a column over its total to one
    under it, only onto cells X allows (_margin_path)."""
    N = np.floor(X).astype(np.int64)
    frac = X - N
    for k in range(len(R)):
        r = int(R[k] - N[k].sum())
        if r > 0:
            # largest remainders, among the cells X allows (all when none); a shortfall larger
            # than the row (X off its margins) is spread evenly first
            cells = np.flatnonzero(X[k] > 0)
            cells = cells if len(cells) else np.arange(N.shape[1])
            N[k, cells] += r // len(cells)
            N[k, cells[np.argsort(-frac[k, cells], kind="stable")[: r % len(cells)]]] += 1
            r = 0
        while r < 0:
            # a row whose floors exceed its total (X off its margins): units off the cells
            # with the smallest remainders, never below zero
            ks = np.flatnonzero(N[k] > 0)
            if not len(ks):
                break
            take = ks[np.argsort(frac[k, ks], kind="stable")[: -r]]
            N[k, take] -= 1
            r += len(take)
    allowed = X > 0
    # each column over its total gives units to one under it along an augmenting path: row k moves
    # a unit from column a, where it has one, to column b, which X allows in that row. Rows keep
    # their sums, every unit stays on a cell X allows, and a path is found whenever one exists
    for _ in range(int(np.abs(N.sum(0) - C).sum()) + 1):
        e = N.sum(0) - C
        over = np.flatnonzero(e > 0)
        if not len(over) or not (e < 0).any():
            break
        path = _margin_path(N, allowed, X, over, e < 0)
        if path is None:
            break           # no move keeps the support: the caller checks the margins
        for k, a, b in path:
            N[k, a] -= 1
            N[k, b] += 1
    return N


def _margin_path(N, allowed, X, over, under):
    """Breadth-first search from the columns in `over` to a column marked in `under`: each step
    (k, a, b) moves one unit of row k from column a (N[k, a] > 0) to column b (allowed[k, b]).
    Among a column's rows the one furthest below X on the target cell is preferred. None when no
    column under its total can be reached."""
    K2 = N.shape[1]
    prev = {int(a): None for a in over}
    queue = [int(a) for a in over]
    while queue:
        nxt = []
        for a in queue:
            ks = np.flatnonzero(N[:, a] > 0)
            if not len(ks):
                continue
            for b in range(K2):
                if b in prev:
                    continue
                kb = ks[allowed[ks, b]]
                if not len(kb):
                    continue
                k = int(kb[np.argmax(X[kb, b] - N[kb, b])])
                prev[b] = (k, a)
                if under[b]:
                    path, c = [], b
                    while prev[c] is not None:
                        k_, a_ = prev[c]
                        path.append((k_, a_, c))
                        c = a_
                    return path[::-1]
                nxt.append(b)
        queue = nxt
    return None

def _bernoulli_grid(A, J, p, rng):
    """All (i, j) in A x J with independent Bernoulli(p) inclusion; geometric
    skipping for large grids (cost proportional to the number of successes)."""
    N = len(A) * len(J)
    if N == 0 or p <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    if N <= 2_000_000:
        hit = np.flatnonzero(rng.random(N) < p)
    else:
        exp_n = int(N * p + 10 * np.sqrt(N * p) + 10)
        pos = np.cumsum(rng.geometric(p, size=exp_n)) - 1
        while pos[-1] < N:
            pos = np.concatenate([pos, pos[-1] + np.cumsum(rng.geometric(p, size=exp_n))])
        hit = pos[pos < N]
    return A[hit // len(J)], J[hit % len(J)]


def allocate(p, n, rng):
    """Segment labels with counts n*p rounded by largest remainder (less noise
    than multinomial draws for small tables), in random order."""
    raw = p * n
    cnt = np.floor(raw).astype(int)
    rem = n - cnt.sum()
    if rem > 0:
        cnt[np.argsort(-(raw - cnt) + 1e-9 * rng.random(len(p)))[:rem]] += 1
    return rng.permutation(np.repeat(np.arange(len(p)), cnt))


def _eval_check(df, expr):
    """Backward-compatible helper: True where a single-table rule holds."""
    try:
        return check_mask(df, expr)
    except Exception:
        traceback.print_exc()
        return np.ones(len(df), dtype=bool)
