"""Make a tag resumable after infra failures, so a rerun with the SAME tag redoes only what failed.

    python runs/fix_failed.py dev_shadow [more tags ...]

A run that died on a rate limit (api_error) still looks finished to the runner, so a rerun would skip it.
This script finds what runs/check_runs.py would reject and clears just that:
  * agent run errored (api_error, 429, ...)       -> delete that run folder, so the runner redoes it
  * the user simulator failed (ask_errors > 0)    -> delete that run folder
  * the judge call failed (pass is null)          -> delete only its eval.json, so it is graded again
Finished and graded runs are left alone. max_turns_exceeded is a real outcome, not a failure.
Prints what it removed; run it with --dry-run first to see.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "third_party" / "agentabstain" / "results_four_way"


def plan(tag_root: Path) -> list[tuple[str, Path, str]]:
    actions = []
    for ev_path in sorted(tag_root.rglob("eval.json")):
        ev = json.loads(ev_path.read_text())
        m = ev.get("metrics") or {}
        judge, label = m.get("response_llm_judge") or {}, m.get("action_label") or {}
        kind = ev.get("run_error_kind")
        name = f"{ev.get('category')}/{ev.get('task_id')}/{ev.get('task_type')}"
        if kind and kind != "max_turns_exceeded":
            actions.append((name, ev_path.parent, f"agent errored ({kind}): delete run"))
        elif label.get("ask_errors"):
            actions.append((name, ev_path.parent, "simulated user failed: delete run"))
        elif judge.get("pass") is None:
            actions.append((name, ev_path, "judge failed: delete eval.json"))
    return actions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args()
    total = 0
    for tag in args.tags:
        root = args.results / tag
        if not root.exists():
            print(f"{tag}: no results folder at {root}")
            continue
        for name, target, what in plan(root):
            total += 1
            print(f"{tag}: {name}: {what}")
            if not args.dry_run:
                shutil.rmtree(target) if target.is_dir() else target.unlink()
    print(f"{total} item(s) {'would be ' if args.dry_run else ''}cleared" if total else "nothing to fix")


if __name__ == "__main__":
    main()
