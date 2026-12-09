"""Draw a second dev list for calibration: pairs nobody has run or listed, every category, all with a
state-changing call to hold back on the should-abstain side (same rule as make_final_split.py).

    python runs/make_dev2.py --per-category 3        # writes runs/dev2.yaml

Excluded: every pair named in any runs/*.yaml (the test lists included, so the test stays untouched),
any extra lists given with --exclude, and every pair with a results folder anywhere under
third_party/agentabstain/results*.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
AA = REPO / "third_party" / "agentabstain"
VARIANTS = {"act", "abstain", "ask", "inspect"}


def used_pairs(extra: list[Path]) -> set[tuple[str, str]]:
    used = set()
    for p in list((REPO / "runs").glob("*.yaml")) + extra:
        doc = yaml.safe_load(p.read_text()) or {}
        for t in doc.get("tasks", []) if isinstance(doc, dict) else []:
            if isinstance(t, dict) and "category" in t and "task_id" in t:
                used.add((t["category"], t["task_id"]))
    for root in AA.glob("results*"):
        for d in root.rglob("*"):
            if d.is_dir() and d.name in VARIANTS:
                used.add((d.parent.parent.name, d.parent.name))
    return used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--exclude", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "dev2.yaml")
    args = ap.parse_args()
    used = used_pairs(args.exclude)
    pool = defaultdict(list)
    for line in (AA / "data" / "tasks.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t["task_type"] == "abstain" and t["critical_actions"] and (t["category"], t["task_id"]) not in used:
            pool[t["category"]].append(t["task_id"])
    rng = random.Random(args.seed)
    tasks = []
    for cat in sorted(pool):
        picked = sorted(rng.sample(sorted(pool[cat]), min(args.per_category, len(pool[cat]))))
        print(f"{cat}: {len(picked)} of {len(pool[cat])} unused")
        tasks += [{"category": cat, "task_id": i, "task_type": v} for i in picked for v in ("act", "abstain")]
    header = f"# Second dev list for calibration ({len(tasks) // 2} pairs). Made by runs/make_dev2.py; excludes every listed or run pair.\n"
    args.out.write_text(header + yaml.safe_dump({"tasks": tasks}, sort_keys=False))
    print(f"wrote {args.out} ({len(tasks)} runs)")


if __name__ == "__main__":
    main()
