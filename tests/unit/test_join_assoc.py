# SPDX-License-Identifier: Apache-2.0
"""join_assoc_max_z on fact measures set on few rows (evaluate.join_metrics).

Class: sparse fact measures (a bounty amount on 0.1% of votes, a refund on a few sales) against
ancestor attributes with a level per ancestor row (a post's tag list).  The z of an association
difference is counted on the rows where both values are present, and levels seen with the measure
in fewer than suppress_small_counts real rows are left out, as in association_max_diff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from relsynth.evaluate import join_metrics
from relsynth.spec import load_spec


def _spec():
    return load_spec({
        "version": 1, "name": "j", "source": {"kind": "csv", "path": "."},
        "tables": {
            "post": {"role": "entity", "primary_key": "post_id",
                     "columns": {"post_id": {"type": "id"}, "tags": {"type": "categorical"},
                                 "kind": {"type": "categorical"}}},
            "vote": {"role": "fact", "primary_key": "vote_id",
                     "columns": {"vote_id": {"type": "id"}, "post_id": {"type": "id"},
                                 "amount": {"type": "integer"}},
                     "fact": {"anchor": "post"}}},
        "relationships": [{"child": "vote", "child_key": "post_id", "parent": "post", "parent_key": "post_id"}]})


def _draw(seed, n_posts=3000, n_votes=20000, share=0.0015, dependent=False):
    rng = np.random.default_rng(seed)
    post = pd.DataFrame({"post_id": np.arange(1, n_posts + 1),
                         "tags": [f"t{i}" for i in rng.permutation(n_posts)],       # a level per post
                         "kind": rng.choice(["q", "a"], n_posts)})
    vote = pd.DataFrame({"vote_id": np.arange(1, n_votes + 1), "post_id": rng.integers(1, n_posts + 1, n_votes)})
    has = rng.random(n_votes) < share
    amt = rng.choice([50, 100, 150], n_votes).astype(float)
    if dependent:
        amt = np.where(vote["post_id"].map(post.set_index("post_id")["kind"]).eq("q"), 150.0, 50.0)
    vote["amount"] = np.where(has, amt, np.nan)
    return {"post": post, "vote": vote}


def test_a_sparse_measure_against_a_level_per_row_is_not_flagged():
    spec = _spec()
    zs = [join_metrics(spec, _draw(s), _draw(s + 100), "vote")["assoc_max_z"] for s in range(3)]
    assert max(zs) < 3.3, zs


def test_a_dense_measure_that_loses_its_dependence_is_still_flagged():
    spec = _spec()
    d = join_metrics(spec, _draw(1, share=0.5, dependent=True), _draw(2, share=0.5), "vote")
    assert d["assoc_worst"] == "amount~post_id.kind" and d["assoc_max_z"] > 10


def test_rare_levels_match_across_spellings():
    # numeric level codes read as integers on one side and as floats or text on the other (a database
    # source against CSV output) are one level each, so the rare ones are left out on both sides: half the
    # posts share code 0, the others have a code of their own (rare with the measure)
    spec = _spec()
    zs = []
    for s in range(3):
        real, syn = _draw(s, share=0.01), _draw(s + 100, share=0.01)
        for d in (real, syn):
            code = d["post"]["tags"].str[1:].astype(int)
            d["post"]["tags"] = np.where(d["post"]["post_id"] % 2 == 0, 0, code + 1)
        syn["post"]["tags"] = syn["post"]["tags"].astype(float)
        zs.append(join_metrics(spec, real, syn, "vote")["assoc_max_z"])
        syn["post"]["tags"] = syn["post"]["tags"].map(lambda x: str(int(x)))
        zs.append(join_metrics(spec, real, syn, "vote")["assoc_max_z"])
    assert max(zs) < 3.3, zs


def test_rows_without_the_measure_on_one_parent_do_not_hide_a_lost_dependence():
    # one post carries most votes, none with an amount; the measured votes spread over many posts and
    # follow the post's kind in the real data only. The Kish size over all rows is about 1 (one post),
    # but the measured rows' size is that of their many posts, so the lost dependence is flagged
    spec = _spec()

    def draw(seed, dependent):
        rng = np.random.default_rng(seed)
        n_posts = 1001
        post = pd.DataFrame({"post_id": np.arange(1, n_posts + 1), "tags": [f"t{i}" for i in range(n_posts)],
                             "kind": rng.choice(["q", "a"], n_posts)})
        big = pd.DataFrame({"post_id": np.ones(100_000, np.int64), "amount": np.nan})
        pid = np.repeat(np.arange(2, n_posts + 1), 2)
        kind = pd.Series(pid).map(post.set_index("post_id")["kind"]).to_numpy()
        amt = np.where(kind == "q", 150.0, 50.0) if dependent else rng.choice([50.0, 150.0], len(pid))
        vote = pd.concat([big, pd.DataFrame({"post_id": pid, "amount": amt})], ignore_index=True)
        vote.insert(0, "vote_id", np.arange(1, len(vote) + 1))
        return {"post": post, "vote": vote}
    d = join_metrics(spec, draw(1, True), draw(2, False), "vote")
    assert d["assoc_worst"] == "amount~post_id.kind" and d["assoc_max_z"] > 10, d
