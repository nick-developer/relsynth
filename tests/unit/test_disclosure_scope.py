# SPDX-License-Identifier: Apache-2.0
"""Disclosure checks judge generated content only (Props. 1912, 1913): rows the spec copies on
purpose (unknown members, copy tables) are left out, and runs of tokens are compared in the
text generator's token space, where a filled placeholder is not source content."""
import numpy as np
import pandas as pd

from relsynth.evaluate import _without_unknown, text_metrics


def test_unknown_members_left_out_of_both_sides():
    real = pd.DataFrame({"id": [-1, 1, 2, 3], "x": [0, 1, 2, 3]})
    syn = pd.DataFrame({"id": [-1, 10, 11], "x": [0, 5, 6]})
    r, s, n = _without_unknown(real, syn, {"primary_key": "id", "unknown_members": [-1]})
    assert n == 1
    assert r["id"].tolist() == [1, 2, 3] and s["id"].tolist() == [10, 11]
    # string keys of the same label match, and a table without unknown members is untouched
    r2, s2, n2 = _without_unknown(real.astype({"id": str}), syn, {"primary_key": "id", "unknown_members": ["-1"]})
    assert n2 == 1 and len(r2) == 3
    r3, s3, n3 = _without_unknown(real, syn, {"primary_key": "id"})
    assert n3 == 0 and r3 is real and s3 is syn


def _corpus(n=60, seed=0):
    rng = np.random.default_rng(seed)
    words = ["coffee", "beans", "roast", "grind", "brew", "espresso", "milk", "cup"]
    tld = ["org", "net", "io", "de"]
    return [" ".join(rng.choice(words, 6)) + f" contact me at person{i}@mail.{tld[i % 4]}</li></ul>"
            for i in range(n)]


def test_filled_placeholder_is_not_a_copied_run():
    real = pd.DataFrame({"t": _corpus()})
    # the generator writes e-mails as user<n>@example.com: in raw tokens the tail
    # ". com < / li > < / ul" of that fill matches the one source row whose own e-mail
    # ends in .com, a rare run of 8 tokens that the synthetic row never copied
    real.loc[0, "t"] = "unique start rare words zz@mail.com</li></ul>"
    syn = pd.DataFrame({"t": ["espresso cup brew user123@example.com</li></ul>"] * 5})
    m = text_metrics(real, syn, "t", None, k=3, L=8)
    assert m["rare_ngram_copies"] == 0


def test_rare_source_run_still_flagged():
    real = pd.DataFrame({"t": _corpus()})
    real.loc[0, "t"] = "my grandmother roasted coffee beans in her garden shed every sunday"
    syn = pd.DataFrame({"t": ["my grandmother roasted coffee beans in her garden shed"]})
    m = text_metrics(real, syn, "t", None, k=3, L=8)
    assert m["rare_ngram_copies"] == 1


def test_copy_table_text_not_judged():
    from relsynth.evaluate import evaluate
    from relsynth.spec import load_spec
    df = pd.DataFrame({"id": [1, 2, 3], "name": ["Alpha nation", "Beta nation", "Gamma nation"]})
    spec = load_spec({"tables": {"n": {"primary_key": "id", "mode": "copy",
                                       "columns": {"id": {"type": "integer"}, "name": {"type": "text"}}}},
                      "relationships": []})
    rep = evaluate(spec, {"n": df}, {"n": df.copy()}, privacy=True)
    assert "n.name" not in rep["text"]
