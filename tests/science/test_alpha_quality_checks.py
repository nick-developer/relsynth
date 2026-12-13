# SPDX-License-Identifier: Apache-2.0
"""Checks C1910-C1913 and C1915-C1918: generated keys skip reserved labels, first- and last-row rules, declared
copies out of the disclosure checks, run copies counted in the generator's token space
stratum relabelling for rules on some row, donor fill of fact rows, link rules on derived dates and stratum
relabelling for unique-key leftovers (docs/proofs/sec_v79_alphaquality.tex, Props. 1910-1918),
tested on the shipped code over several seeds.

    pytest -m science tests/science/test_alpha_quality_checks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.science]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unit.test_reserved_unknown_keys import _db as _forum, _spec as _forum_spec  # noqa: E402
from unit.test_derived_link_rules import RULE as WARD_RULE, _rate as _ward_rate, _spec as _ward_spec, _ward  # noqa: E402
from unit.test_donor_fill import _check as _clinic_check, _clinic, _spec as _clinic_spec  # noqa: E402
from unit.test_entity_donor_fill import _db as _visits, _late as _visit_late, _spec as _visit_spec  # noqa: E402
from unit.test_unique_strata_relabel import bank as _bank2, spec as _bank2_spec  # noqa: E402
from unit.test_strata_relabel import HEAD, _spec as _town_spec, _town  # noqa: E402
from unit.test_scoped_rules import RULE, _bank, _first_share, _spec as _bank_spec  # noqa: E402

import relsynth as rs  # noqa: E402
from relsynth.evaluate import evaluate, text_metrics  # noqa: E402
from relsynth.scoped import rule_ok, scope_mask  # noqa: E402
from relsynth.spec import load_spec  # noqa: E402
from relsynth.text import TextModel  # noqa: E402


def test_c1910_generated_keys_unique_and_reserved_members_copied_once(tmp_path):
    db = _forum(tmp_path, reserved=(-1, 3, 7))
    for seed in range(1, 6):
        out = rs.run(_forum_spec(db, reserved=(-1, 3, 7)), write=False, privacy=False, seed=seed,
                     privacy_check=False).data
        keys = pd.to_numeric(out["users"]["uid"])
        # (a) unique, each reserved member exactly once, every other key generated
        assert keys.is_unique
        assert all((keys == k).sum() == 1 for k in (-1, 3, 7))
        gen = sorted(k for k in keys if k not in (-1, 3, 7))
        assert gen == [k for k in range(1, len(gen) + 3) if k not in (3, 7)][: len(gen)]
    # (b) only -1 reserved: the labels are 1..n as before
    (tmp_path / "b").mkdir()
    db1 = _forum(tmp_path / "b", reserved=(-1,))
    out = rs.run(_forum_spec(db1, reserved=(-1,)), write=False, privacy=False, seed=1, privacy_check=False).data
    keys = sorted(pd.to_numeric(out["users"]["uid"]).tolist())
    assert keys == [-1] + list(range(1, len(keys)))


def test_c1911_first_and_last_row_rules_hold_and_leave_other_rows(tmp_path):
    db = _bank(tmp_path, n_acc=120)
    for seed in range(1, 4):
        for scope in ("first", "last"):
            rule = {**RULE, "scope": scope}
            spec = _bank_spec(db)
            spec["rules"] = [rule]
            free = _bank_spec(db, scoped=False)
            res = rs.run(spec, write=False, privacy=False, seed=seed, privacy_check=False).data["trans"]
            ref = rs.run(free, write=False, privacy=False, seed=seed, privacy_check=False).data["trans"]
            # (a, b) the rule holds on every group's scoped row
            assert rule_ok(res, rule, pk="tid").all()
            # (c) groups, order and keys are those of the unscoped draw, so the scope is the same rows
            for c in ("tid", "acc", "day"):
                assert (res[c].astype(str).to_numpy() == ref[c].astype(str).to_numpy()).all()
            scope_rows = scope_mask(ref, rule, pk="tid")
            assert (scope_mask(res, rule, pk="tid") == scope_rows).all()
            # rows outside the scope keep the unscoped draw
            same = (res[["op", "amount"]].astype(str).to_numpy() == ref[["op", "amount"]].astype(str).to_numpy()).all(1)
            assert same[~scope_rows].all()
            if scope == "first":
                assert _first_share(res) == 1.0


def test_c1912_unknown_members_and_copy_tables_left_out_of_disclosure_checks(tmp_path):
    db = _forum(tmp_path, reserved=(-1, 7))
    spec = _forum_spec(db, reserved=(-1, 7))
    spec["tables"]["users"]["columns"]["bio"] = {"type": "text"}
    import sqlite3
    with sqlite3.connect(db) as con:
        u = pd.read_sql("select * from users", con)
        rng = np.random.default_rng(0)
        words = ["coffee", "tea", "beans", "roast", "developer", "student", "barista", "home"]
        u["bio"] = [" ".join(rng.choice(words, 8)) for _ in range(len(u))]
        # the reserved system account holds a one-off text that only it has
        u.loc[u["uid"] == -1, "bio"] = "I am the community bot that owns wiki posts and cleans up orphaned questions"
        u.to_sql("users", con, index=False, if_exists="replace")
    for seed in (1, 2, 3):
        res = rs.run(spec, write=False, privacy=False, seed=seed, privacy_check=False)
        real = {t: pd.read_sql(f"select * from {t}", sqlite3.connect(db)) for t in ("users", "posts")}
        rep = evaluate(load_spec(spec), real, res.data)
        # the copied row (exactly the source's) is out of the text checks: no exact copy, no rare run
        assert rep["tables"]["users"]["unknown_members_excluded_from_privacy"] == 2
        t = rep["text"]["users.bio"]
        assert t["rare_exact_copies"] == 0 and t["rare_ngram_copies"] == 0
    # without the declaration the same copied row counts as a copy: the exclusion is what changed
    t2 = text_metrics(real["users"], res.data["users"], "bio", None)
    assert t2["rare_exact_copies"] >= 1


def _emails(n=400, seed=0):
    rng = np.random.default_rng(seed)
    words = ["I", "like", "coffee", "and", "tea", "write", "code", "in", "python", "at", "home", "work"]
    tld = ["org", "net", "io", "de", "com"]
    return [" ".join(rng.choice(words, int(rng.integers(5, 12)))) + f" mail me: p{i}@x.{tld[i % 5]}</li></ul>"
            for i in range(n)]


def test_c1913_guarded_text_has_no_run_copies_and_verbatim_copies_still_count():
    texts = _emails()
    real = pd.DataFrame({"t": texts})
    for seed in range(1, 6):
        m = TextModel().fit(texts)
        syn = pd.DataFrame({"t": m.generate([None] * len(texts), np.random.default_rng(seed))})
        r = text_metrics(real, syn, "t", None, k=3, L=8)
        # (a, b) filled placeholders map back: the guarded model shows no rare run copy, no leak
        assert r["rare_ngram_copies"] == 0 and r["rare_token_leaks"] == 0
    # (c) a verbatim copy of a source row is still counted (rare run and rare tokens: its address)
    syn = pd.DataFrame({"t": [texts[3]]})
    r = text_metrics(real, syn, "t", None, k=3, L=8)
    assert r["rare_ngram_copies"] == 1 and r["rare_exact_copies"] == 1 and r["rare_token_leaks"] == 1


def test_c1915_relabel_closes_groups_and_touches_only_childless_stratum_rows(tmp_path):
    db = _town(tmp_path, n_hh=250, seed=3)
    for seed in (1, 2, 3):
        m = rs.fit(_town_spec(db), seed=seed)
        out = m.sample().to_dict()
        base = rs.fit(_town_spec(db, rule=False), seed=seed).sample().to_dict()
        p, b = out["person"], base["person"]
        # (a) every household has a head
        assert not (~rule_ok(p, HEAD, pk="pid")).any()
        # (c) only the role of the relabelled rows differs; every other table and column is identical
        diff = (p["role"] != b["role"]).to_numpy()
        assert diff.sum() == m.synthesizer.sample_log["late_rules"]["person"]["relabelled"] > 0
        assert p.drop(columns="role").equals(b.drop(columns="role"))
        assert out["vehicle"].equals(base["vehicle"]) and out["household"].equals(base["household"])
        # (b) no relabelled person has a vehicle; at most one relabel per household
        assert not p.loc[diff, "pid"].isin(out["vehicle"]["pid"]).any()
        assert p.loc[diff, "hh"].is_unique


def test_c1916_donor_fill_keeps_rows_valid_and_leaves_valid_rows_alone(tmp_path):
    db = _clinic(tmp_path, n=300, seed=5)
    for seed in (1, 2, 3):
        off = rs.fit(_clinic_spec(db, "off", rounds=1), seed=seed).sample().to_dict()
        m = rs.fit(_clinic_spec(db, "on", rounds=1), seed=seed)
        on = m.sample().to_dict()
        rec = m.synthesizer.sample_log["redrawn_rows"]["allergy"]
        # (a) every kept row is valid; (b) the parents are the same draws
        a, viol = _clinic_check(on)
        assert viol == 0 and not a.duplicated(["pid", "sub"]).any()
        assert on["patient"].equals(off["patient"])
        assert rec["still_invalid"] + rec.get("donor_filled", 0) > 0
        # (b) counts per anchor: every row of the off run is in the on run with the same key and attributes
        cols = ["pid", "start", "sub", "cat"]
        kept = off["allergy"][cols].merge(on["allergy"][cols], how="left", indicator=True)
        assert (kept["_merge"] == "both").all()


def test_c1917_link_rules_on_derived_dates_hold_and_leave_links_alone(tmp_path):
    db = _ward(tmp_path, n=200, seed=4)
    for seed in (1, 2, 3):
        m = rs.fit(_ward_spec(db), seed=seed)
        on = m.sample().to_dict()
        off = rs.fit(_ward_spec(db, "off"), seed=seed).sample().to_dict()
        left = m.synthesizer.sample_log["rule_violations"]["orders"][WARD_RULE]
        # (a) only reported leftovers break the rule; (d) off keeps the 2.3 breaks
        assert _ward_rate(db, on) == pytest.approx(left / len(on["orders"])) and left <= 0.005 * len(on["orders"])
        assert _ward_rate(db, off, "off") > 0.02
        # (b) links, keys and parents are the same draws
        assert on["stay"].equals(off["stay"])
        assert on["orders"][["oid", "stay"]].equals(off["orders"][["oid", "stay"]])


def test_c1918_unique_role_keys_hold_and_strata_follow_the_accounts(tmp_path):
    db = tmp_path / "bank2.db"
    _bank2(db)
    fired = 0
    for seed in (1, 2, 3, 5):
        m = rs.fit(_bank2_spec(db), seed=seed)
        on = m.sample().to_dict()
        off = rs.fit(_bank2_spec(db, "off"), seed=seed).sample().to_dict()
        d, d0 = on["disp"], off["disp"]
        rel = m.synthesizer.sample_log["uniqueness"]["disp"].get("stratum_relabelled", 0)
        dup0 = int(d0.duplicated(["account_id", "type"]).sum())
        fired += rel
        # (a) no duplicate is left and every relabel removed one; (d) off keeps the 2.3 duplicates
        assert not d.duplicated(["account_id", "type"]).any() and rel == dup0
        # (b) the earlier table and the roles of the rows not relabelled are as with off
        assert on["account"].equals(off["account"])
        assert int((d["type"] != d0["type"]).sum()) == rel
        assert not (~rule_ok(d, {"table": "disp", "type": "check", "expr": "notnull(type) and type == 'OWNER'",
                                 "scope": "any", "by": "account_id"}, pk="disp_id")).any()
    assert fired > 0


def test_c1919_entity_donor_fill_places_rows_inside_their_window(tmp_path):
    db = tmp_path / "vo.db"
    _visits(db)
    filled = 0
    for seed in (1, 2, 3):
        off = rs.fit(_visit_spec(db, "off"), seed=seed).sample().to_dict()
        m = rs.fit(_visit_spec(db, "on"), seed=seed)
        on = m.sample().to_dict()
        filled += m.synthesizer.sample_log.get("donor_fill", {}).get("orders", 0)
        # (a) no row is left after the end of its visit; (b) the visits, rows and links are the same draws
        assert _visit_late(on) == 0
        assert on["visits"].equals(off["visits"])
        assert on["orders"][["o_id", "o_visit"]].equals(off["orders"][["o_id", "o_visit"]])
        # (b) only rows that broke the rule changed
        late0 = pd.to_datetime(off["orders"]["o_time"]) >= pd.to_datetime(
            off["orders"]["o_visit"].map(off["visits"].set_index("v_id")["v_end"]))
        changed = (on["orders"]["o_cat"].astype(str) != off["orders"]["o_cat"].astype(str)) | \
            (on["orders"]["o_time"].astype(str) != off["orders"]["o_time"].astype(str))
        assert not (changed & ~late0).any()
    assert filled > 0
