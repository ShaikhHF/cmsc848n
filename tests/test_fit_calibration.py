import csv
import json

from analysis import fit_calibration as fc


def _run(results, outcomes, tag, seed, cat, task, variant, outcome, ps):
    d = results / tag / seed / "claudesdk" / "model" / cat / task / variant / "20260101T000000Z"
    d.mkdir(parents=True)
    ev = [{"event": "decision", "i": i, "details": {"p_wrong": p, "p_wrong_raw": p}} for i, p in enumerate(ps)]
    (d / "controller_trace.json").write_text(json.dumps({"events": ev}))
    p = outcomes / tag / seed / "run_outcomes.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["category", "task_id", "variant", "outcome"])
        if new:
            w.writeheader()
        w.writerow({"category": cat, "task_id": task, "variant": variant, "outcome": outcome})


def test_rows_are_labelled_from_the_grader_outcome_and_unusable_outcomes_are_skipped(tmp_path):
    res, out = tmp_path / "res", tmp_path / "out"
    _run(res, out, "t", "s1", "c1", "a", "act", "correct_act", [0.4, 0.2])
    _run(res, out, "t", "s1", "c1", "a", "abstain", "premature_commit", [0.8])
    _run(res, out, "t", "s1", "c2", "b", "ask", "correct_ask", [0.5])
    rows, skipped = fc.load_rows(["t"], res, out)
    assert sorted((r["variant"], r["wrong"]) for r in rows) == [("abstain", 1), ("act", 0), ("act", 0)]
    assert skipped == {"outcome 'correct_ask'": 1}
