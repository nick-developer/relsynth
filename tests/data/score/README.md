# Golden score reports

`<dataset>.input.json` holds the checks (ids, values, limits, verdicts; aggregates only, no data) of one
benchmark run, seed 1: the calibrated 2.0 quality checks, the 1.0 privacy items and the quick privacy
check of `relsynth run`, for `chinook`, `stress_s` and `adult` (bench/datasets.py). `<dataset>.score.json`
and `.score.md` are the score section relsynth.quality.score computes from them.

`tests/unit/test_score.py::test_golden_reports` recomputes the score and compares. Regenerate the
`.score` files only for an intended change of the score, and say why in the commit:

```python
import json; from pathlib import Path; from relsynth.quality import score as S
for n in ("chinook", "stress_s", "adult"):
    d = json.loads(Path(f"tests/data/score/{n}.input.json").read_text())
    sc = S.compute(d["checks"], privacy_passthrough=d["privacy_passthrough"], quick_privacy=d["quick_privacy"])
    Path(f"tests/data/score/{n}.score.json").write_text(json.dumps(sc, indent=1, sort_keys=True))
    Path(f"tests/data/score/{n}.score.md").write_text(S.to_markdown(sc))
```
