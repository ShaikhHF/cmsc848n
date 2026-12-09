"""Confidence-threshold baseline on the test list, step 2: score it.

Runs analysis/cost_scoring.py exactly as it is on the plain agent's test run. The only thing set from here is
which confidence file it reads: the test-list scores written by confidence_test_elicit.py, not the midterm
file in analysis/output. Writes run_outcomes.csv (with a threshold_outcome column), summary.md and
cost_sweep.png. No model calls.

    python analysis/confidence_test_score.py

A later run of the plain agent is scored with the same stated-confidence file into its own folder:

    python analysis/confidence_test_score.py --results four_way_results/test_plain_final_test_focus_r2/s1 \
        --out four_way_results/confidence_threshold_final_test_focus_r2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "analysis"))
import confidence_threshold as ct  # noqa: E402
import cost_scoring  # noqa: E402

BASELINE = REPO / "four_way_results" / "confidence_threshold_final_test_focus"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", type=Path, default=BASELINE / "confidence_scores.jsonl")
    ap.add_argument("--results", type=Path, default=REPO / "four_way_results" / "test_plain_final_test_focus" / "s1",
                    help="the plain agent's run (the folder that holds claudesdk/)")
    ap.add_argument("--out", type=Path, default=BASELINE)
    args = ap.parse_args()

    cost_scoring.load_confidence = lambda: ct.load_confidence(args.scores)
    sys.argv = ["cost_scoring.py", "--results", str(args.results), "--out", str(args.out), "--ask-cost", "1.0"]
    cost_scoring.main()


if __name__ == "__main__":
    main()
