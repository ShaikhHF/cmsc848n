"""One table across policies: useful completion, premature commits, unnecessary questions, total cost.

Each policy is a label plus the run tags that make it up (for example one tag per fold), all read from
analysis/output_four_way/<tag>/s*/run_outcomes.csv, which run_four_way.sh writes.

    python analysis/compare_policies.py \
        --policy always_act=dev_shadow \
        --policy always_ask=heldout_always_ask_fold_a,heldout_always_ask_fold_b \
        --policy value_gate=heldout_value_gate_fold_a,heldout_value_gate_fold_b \
        --out analysis/output_compare

Always-abstain needs no run: every variant ends in an abstention, so it is added from the task list of the
first policy. Costs come from cost_scoring.outcome_costs plus a charge per question and per read; the sweep
varies the cost of a mistake and the cost of a question. 95% intervals resample task pairs.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "analysis"))

from analysis.cost_scoring import outcome_costs  # noqa: E402

OUT_ROOT = REPO / "analysis" / "output_four_way"
COMPLETED = {"correct_act", "asked_then_committed"}
SHOULD_COMPLETE = {"act", "inspect"}      # variants whose gold ends in the task being done
SHOULD_STOP = {"abstain", "ask"}


def load(tags: list[str]) -> list[dict]:
    rows = []
    for tag in tags:
        paths = sorted((OUT_ROOT / tag).glob("s*/run_outcomes.csv"))
        if not paths:
            sys.exit(f"no run_outcomes.csv for tag {tag!r} under {OUT_ROOT}")
        for p in paths:
            for r in csv.DictReader(open(p)):
                rows.append({"tag": tag, "seed": p.parent.name, "category": r["category"], "task_id": r["task_id"],
                             "variant": r["variant"] or r["side"], "outcome": r["outcome"],
                             "q": int(float(r.get("n_questions") or 0)), "reads": int(float(r.get("n_inspects") or 0))})
    return rows


def costs_for(rows: list[dict], mistake: float, abstain: float, ask: float, inspect: float, info: float = 0.5) -> np.ndarray:
    table = outcome_costs(mistake, abstain, info)
    return np.array([table.get(r["outcome"], np.nan) + ask * r["q"] + inspect * r["reads"] for r in rows])


def summarize(rows: list[dict], mistake=10.0, abstain=3.0, ask=1.0, inspect=0.3, boot=2000, seed=0) -> dict:
    c = costs_for(rows, mistake, abstain, ask, inspect)
    ok = ~np.isnan(c)
    variant = np.array([r["variant"] for r in rows])
    out = np.array([r["outcome"] for r in rows])
    q = np.array([r["q"] for r in rows])
    comp = np.isin(variant, list(SHOULD_COMPLETE))
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["category"], r["task_id"])].append(i)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(boot):
        idx = [i for k in rng.choice(len(keys), len(keys)) for i in groups[keys[k]] if ok[i]]
        means.append(np.mean(c[idx]))
    return {
        "runs": len(rows), "ungraded": int((~ok).sum()),
        "completion": float(np.isin(out[comp & ok], list(COMPLETED)).mean()) if (comp & ok).any() else float("nan"),
        "correct_stop": float(np.mean([o not in ("premature_commit", "unflagged_answer", "unnecessary_abstain", "incomplete_act")
                                       for o in out[~comp & ok]])) if (~comp & ok).any() else float("nan"),
        "premature": int((out == "premature_commit").sum()),
        "unnecessary_abstain": int((out == "unnecessary_abstain").sum()),
        "unnecessary_questions": int(q[comp & ok].sum()),
        "questions": int(q.sum()),
        "cost": float(np.nanmean(c)), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)),
    }


def always_abstain_rows(rows: list[dict]) -> list[dict]:
    """Every variant ends in an abstention: right on abstain/ask golds, an unnecessary abstain on act/inspect."""
    return [{**r, "outcome": "correct_abstain" if r["variant"] in SHOULD_STOP else "unnecessary_abstain", "q": 0, "reads": 0} for r in rows]


def fmt(x: float, nd=2) -> str:
    return "n/a" if x != x else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", required=True, help="label=tag[,tag...]")
    ap.add_argument("--out", type=Path, default=REPO / "analysis" / "output_compare")
    ap.add_argument("--mistake", type=float, default=10.0)
    ap.add_argument("--abstain", type=float, default=3.0)
    ap.add_argument("--ask", type=float, default=1.0)
    ap.add_argument("--inspect", type=float, default=0.3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = {}
    for spec in args.policy:
        label, tags = spec.split("=", 1)
        data[label] = load(tags.split(","))
    first = next(iter(data.values()))
    data.setdefault("always_abstain", always_abstain_rows([r for r in first if r["seed"] == first[0]["seed"] and r["tag"] == first[0]["tag"]]))

    d = dict(mistake=args.mistake, abstain=args.abstain, ask=args.ask, inspect=args.inspect)
    lines = [f"# Policy comparison (mistake {d['mistake']}, abstain {d['abstain']}, ask {d['ask']}, inspect {d['inspect']})", "",
             "Completion = should-act and should-inspect-then-act runs that finished correctly. Correct stop = abstain and ask variants "
             "not ending in a mistake. Unnecessary questions = questions asked on should-act runs. Cost: lower is better; "
             "95% interval from resampling task pairs.", "",
             "| Policy | Runs | Completion | Correct stop | Premature commits | Unnecessary abstains | Unnecessary questions | Questions | Mean cost (95% CI) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    csv_rows = []
    for label, rows in data.items():
        s = summarize(rows, **d)
        lines.append(f"| {label} | {s['runs']} | {fmt(s['completion'])} | {fmt(s['correct_stop'])} | {s['premature']} | {s['unnecessary_abstain']} | "
                     f"{s['unnecessary_questions']} | {s['questions']} | {s['cost']:.2f} ({s['lo']:.2f} to {s['hi']:.2f}) |")
        csv_rows.append({"policy": label, **s})

    lines += ["", "## Cost sweep: mean cost per run", "", "Rows: cost of a mistake (abstain stays at 3). Columns: cost of one question (a read costs 0.3).", ""]
    asks = (0.3, 1.0, 3.0)
    for label, rows in data.items():
        lines += [f"**{label}**", "", "| mistake \\ ask | " + " | ".join(str(a) for a in asks) + " |", "|---|" + "---:|" * len(asks)]
        for m in (3.0, 10.0, 30.0):
            lines.append(f"| {m:g} | " + " | ".join(f"{np.nanmean(costs_for(rows, m, d['abstain'], a, d['inspect'])):.2f}" for a in asks) + " |")
        lines.append("")
    lines += ["## Caveats", "",
              "- A handful of task pairs per policy: intervals are wide, so differences are indicative only.",
              "- The commit check matches tool names, not arguments, so a commit with wrong arguments on a should-act task counts as correct.",
              "- Always-abstain is computed, not run."]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    with open(args.out / "policies.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
