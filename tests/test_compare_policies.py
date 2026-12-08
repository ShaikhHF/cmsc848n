import csv

from analysis import compare_policies as cp


def _write(root, tag, rows):
    p = root / tag / "s1"
    p.mkdir(parents=True)
    with open(p / "run_outcomes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["category", "task_id", "side", "variant", "outcome", "n_questions", "n_inspects"])
        w.writeheader()
        w.writerows(rows)


def _row(cat, task, variant, outcome, q=0, reads=0):
    return {"category": cat, "task_id": task, "side": "act" if variant in ("act", "inspect") else "abstain", "variant": variant,
            "outcome": outcome, "n_questions": q, "n_inspects": reads}


def test_summary_counts_and_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "OUT_ROOT", tmp_path)
    _write(tmp_path, "t", [_row("c", "a", "act", "correct_act", q=1), _row("c", "a", "abstain", "premature_commit"),
                           _row("c", "b", "inspect", "unnecessary_abstain"), _row("c", "b", "ask", "correct_ask")])
    rows = cp.load(["t"])
    s = cp.summarize(rows, boot=50)
    assert s["completion"] == 0.5 and s["premature"] == 1 and s["unnecessary_abstain"] == 1
    assert s["unnecessary_questions"] == 1 and s["questions"] == 1
    assert s["cost"] == (1.0 + 10.0 + 3.0 + 0.0) / 4  # one question, one mistake, one unnecessary abstain
    ab = cp.summarize(cp.always_abstain_rows(rows), boot=50)
    assert ab["premature"] == 0 and ab["completion"] == 0.0 and ab["unnecessary_abstain"] == 2
