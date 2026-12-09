"""Confidence-threshold baseline on the test list, step 1: ask the model for its confidence.

Uses analysis/confidence_threshold.py exactly as it is (same question, same model, 3 samples per task
version). That script is tied to the midterm task list and score file, so two things are set from here: the
task list (default runs/final_test_focus.yaml) and the file the scores are written to (a separate file, so the
midterm scores in analysis/output are not touched). Needs ANTHROPIC_API_KEY in third_party/agentabstain/.env
when there are calls to make; versions already in the score file are skipped.

    python analysis/confidence_test_elicit.py --dry-run     # only count the calls
    python analysis/confidence_test_elicit.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "analysis"))
import confidence_threshold as ct  # noqa: E402

SCORES = REPO / "four_way_results" / "confidence_threshold_final_test_focus" / "confidence_scores.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", type=Path, default=REPO / "runs" / "final_test_focus.yaml")
    ap.add_argument("--scores", type=Path, default=SCORES)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="only report how many calls are needed")
    args = ap.parse_args()

    ct.SCORES = args.scores
    tasks = [(t["category"], t["task_id"], t["task_type"]) for t in yaml.safe_load(open(args.list))["tasks"]]
    print(f"{len(tasks)} task versions; scores in {args.scores}")
    ct.elicit(tasks, args.samples, args.dry_run)


if __name__ == "__main__":
    main()
