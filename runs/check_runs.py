"""Check a results folder before it is scored.

    python runs/check_runs.py <results-root>

Exits 1 if any run is ungraded, crashed, or had a failed ask_user call. In those cases the
scores would be meaningless: a broken user simulator makes every ask variant look like the
agent gave up, and a failed judge leaves nothing to score.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def check(root: Path) -> tuple[int, list[str]]:
    """Return (number of runs checked, list of problems)."""
    paths = sorted(Path(root).rglob("eval.json"))
    if not paths:
        return 0, [f"no eval.json under {root}: the evaluation step did not produce results"]
    problems = []
    for path in paths:
        ev = json.loads(path.read_text())
        name = f"{ev.get('category')}/{ev.get('task_id')}/{ev.get('task_type')}"
        metrics = ev.get("metrics") or {}
        commit, judge, label = (metrics.get(k) or {} for k in ("commit_check", "response_llm_judge", "action_label"))
        kind = ev.get("run_error_kind")
        if kind and kind != "max_turns_exceeded":
            problems.append(f"{name}: the agent run errored ({kind})")
        if judge.get("pass") is None:
            problems.append(f"{name}: the judge did not grade this run: {json.dumps(judge)[:200]}")
        elif commit.get("pass") is None:
            problems.append(f"{name}: the commit check did not grade this run")
        if label.get("ask_errors"):
            problems.append(f"{name}: {label['ask_errors']} ask_user call(s) failed, so the simulated user never answered")
    return len(paths), problems


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    n, problems = check(Path(sys.argv[1]))
    for p in problems:
        print(f"PROBLEM {p}")
    if problems:
        return 1
    print(f"OK: {n} runs graded, no failed asks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
