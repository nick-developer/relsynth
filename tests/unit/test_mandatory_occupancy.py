# SPDX-License-Identifier: Apache-2.0
"""Mandatory participation in the occupancy model (header/line facts: every order header has
lines, every claim has claim lines): every anchor row is active.  The activity share pi is a
Beta posterior draw, below 1 even when every source anchor row was active, and the engine used to
leave about one anchor row per segment without rows (AdventureWorks seed 3 on 2.4.0-dev: one
internet order header, hence one customer, without lines)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from relsynth.engine import Synthesizer
from relsynth.replica import sample_occupancy


def _rel(K1=3, K2=2, n2=40):
    e1 = SimpleNamespace(K=K1)
    e2 = SimpleNamespace(K=K2, counts=lambda: np.full(K2, n2 // K2))
    p = np.full((K1, K2), 0.02)
    return SimpleNamespace(e1=e1, e2=e2, p=p, pi=np.full(K1, 0.6), mult_by="none", row_active=None)


def _syn(seed):
    s = Synthesizer.__new__(Synthesizer)
    s.rng = np.random.default_rng(seed)
    s.sample_log = {}
    s.cfg = {}
    return s


def test_every_anchor_has_rows_under_mandatory_participation():
    rel = _rel()
    z1 = np.repeat(np.arange(3), 200)
    z2 = np.repeat(np.arange(2), 20)
    for seed in range(5):
        s = _syn(seed)
        u, _v, _b = s._sample_occ(rel, z1, z2, min_one=True, f="lines")
        assert np.bincount(u, minlength=len(z1)).min() >= 1
        assert "participation_unmet" not in s.sample_log
        # without it, inactive anchors (1 - pi = 0.4) and active ones without a pair (0.6 x 0.98^40) stay empty
        u0, _v0, _b0 = _syn(seed)._sample_occ(rel, z1, z2, min_one=False, f="lines")
        assert 0.6 < (np.bincount(u0, minlength=len(z1)) == 0).mean() < 0.75


def test_mandatory_participation_keeps_an_anchor_inclusion_rule():
    rel = _rel()
    z1 = np.repeat(np.arange(3), 50)
    z2 = np.repeat(np.arange(2), 20)
    elig = np.arange(150) % 3 != 0
    s = _syn(1)
    u, _v, _b = s._sample_occ(rel, z1, z2, min_one=True, elig=elig, f="lines")
    n = np.bincount(u, minlength=150)
    assert (n[elig] >= 1).all() and (n[~elig] == 0).all()


def test_unreachable_anchors_are_reported():
    rel = _rel()
    rel.p[2] = 0.0                                   # segment 2 has no partner block to draw from
    z1 = np.repeat(np.arange(3), 10)
    s = _syn(2)
    s._sample_occ(rel, z1, np.repeat(np.arange(2), 20), min_one=True, f="lines")
    assert s.sample_log["participation_unmet"] == {"lines": 10}


def test_the_exported_replica_keeps_mandatory_participation():
    rel = _rel()
    z1 = np.repeat(np.arange(3), 200)
    z2 = np.repeat(np.arange(2), 20)
    th = {"pi": rel.pi.tolist(), "p": rel.p.tolist()}
    fk = {"occ_min_one": True, "row_active": None, "mult_by": "none"}
    u, _v, _b = sample_occupancy(fk, th, z1, z2, np.full(2, 20.0), np.random.default_rng(3))
    assert np.bincount(u, minlength=len(z1)).min() >= 1
