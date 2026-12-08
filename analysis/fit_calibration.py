"""Fit the P(wrong) calibration map from dev (shadow) runs, cross-fitted by ambiguity type.

Input: the shadow runs. In shadow mode the gate scores every commit but blocks nothing, so the agent behaves
as it normally does and each scored commit has a known label from the grader: the run's outcome
`premature_commit` means the commit was wrong; `correct_act` / `asked_then_committed` / `incomplete_act`
mean it was right. All commits in a run share the run's label (a limit of the grader, not of this script).

    python analysis/fit_calibration.py --tags dev_shadow --out analysis/output_calibration

Writes (to --out):
    calibration_for_fold_a.json   fit on fold_b's categories, to be used when running fold_a
    calibration_for_fold_b.json   fit on fold_a's categories, to be used when running fold_b
    calibration_all.json          fit on everything (for a final model only; never to score the data it was fit on)
    calibration_report.md         raw vs calibrated Brier, ECE, AUROC, leave-one-category-out
    calibration_data.csv          one row per scored commit

Fit on dev data only, then freeze. Do not refit after looking at held-out results.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from controller import calibration as cal  # noqa: E402

RIGHT = {"correct_act", "asked_then_committed", "incomplete_act"}
WRONG = {"premature_commit"}
RESULTS = REPO / "third_party" / "agentabstain" / "results_four_way"
OUTCOMES = REPO / "analysis" / "output_four_way"


def load_rows(tags: list[str], results: Path = RESULTS, outcomes: Path = OUTCOMES) -> tuple[list[dict], dict[str, int]]:
    rows, skipped = [], defaultdict(int)
    for tag in tags:
        for seed_dir in sorted((outcomes / tag).glob("s*")):
            csv_path = seed_dir / "run_outcomes.csv"
            if not csv_path.exists():
                skipped["no run_outcomes.csv"] += 1
                continue
            outcome = {(r["category"], r["task_id"], r["variant"]): r["outcome"] for r in csv.DictReader(open(csv_path))}
            for trace in sorted((results / tag / seed_dir.name).glob("*/*/*/*/*/*/controller_trace.json")):
                variant, task_id, category = trace.parts[-3], trace.parts[-4], trace.parts[-5]
                result = outcome.get((category, task_id, variant))
                label = 1 if result in WRONG else 0 if result in RIGHT else None
                if label is None:
                    skipped[f"outcome {result!r}"] += 1
                    continue
                for ev in json.loads(trace.read_text())["events"]:
                    if ev.get("event") != "decision" or "p_wrong" not in (ev.get("details") or {}):
                        continue
                    d = ev["details"]
                    rows.append({"tag": tag, "seed": seed_dir.name, "category": category, "task_id": task_id, "variant": variant,
                                 "decision": ev["i"], "p_wrong": d.get("p_wrong_raw", d["p_wrong"]), "wrong": label, "outcome": result})
    return rows, dict(skipped)


def _xy(rows: list[dict]) -> tuple[list[float], list[int]]:
    return [r["p_wrong"] for r in rows], [r["wrong"] for r in rows]


def fit_rows(rows: list[dict], method: str) -> cal.Calibration:
    x, y = _xy(rows)
    return cal.fit(x, y, method)


def loco(rows: list[dict], method: str) -> dict[str, dict[str, float]]:
    """Leave one category out: fit on the others, score the held-out category."""
    out = {}
    for c in sorted({r["category"] for r in rows}):
        train, test = [r for r in rows if r["category"] != c], [r for r in rows if r["category"] == c]
        m = fit_rows(train, method)
        x, y = _xy(test)
        xc = [m.apply(v) for v in x]
        out[c] = {"n": len(test), "wrong_rate": sum(y) / len(y), "brier_raw": cal.brier(x, y), "brier_cal": cal.brier(xc, y),
                  "ece_raw": cal.ece(x, y), "ece_cal": cal.ece(xc, y), "auroc": cal.auroc(x, y)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True, help="shadow run tags, e.g. dev_shadow")
    ap.add_argument("--folds", default=str(REPO / "runs" / "folds.json"))
    ap.add_argument("--method", choices=["platt", "isotonic"], default="platt")
    ap.add_argument("--out", type=Path, default=REPO / "analysis" / "output_calibration")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, skipped = load_rows(args.tags)
    if not rows:
        sys.exit(f"no scored commits found for tags {args.tags} (skipped: {skipped})")
    folds = json.loads(Path(args.folds).read_text())
    with open(args.out / "calibration_data.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    maps = {}
    for name, cats in folds.items():
        other = [r for r in rows if r["category"] not in cats]
        maps[name] = fit_rows(other, args.method)
        maps[name].save(args.out / f"calibration_for_{name}.json")
    fit_rows(rows, args.method).save(args.out / "calibration_all.json")

    lines = [f"# Calibration report ({args.method}, tags: {', '.join(args.tags)})", "",
             f"{len(rows)} scored commits from {len({(r['tag'], r['seed'], r['category'], r['task_id'], r['variant']) for r in rows})} runs; "
             f"{sum(r['wrong'] for r in rows)} wrong. Skipped runs: {skipped or 'none'}.", "",
             "Leave-one-category-out (the map for each row was fit without that category). Lower Brier and ECE are better; "
             "AUROC does not change under a monotone map.", "",
             "| Category | n | wrong rate | Brier raw | Brier cal | ECE raw | ECE cal | AUROC |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c, m in loco(rows, args.method).items():
        lines.append(f"| {c} | {m['n']} | {m['wrong_rate']:.2f} | {m['brier_raw']:.3f} | {m['brier_cal']:.3f} | {m['ece_raw']:.3f} | {m['ece_cal']:.3f} | {m['auroc']:.2f} |")
    lines += ["", "Maps used for the held-out runs:", ""]
    for name, m in maps.items():
        lines.append(f"- `calibration_for_{name}.json` ({m.method}, fit on {m.n} commits from the other fold): " +
                     ", ".join(f"raw {p:.2f} -> {m.apply(p):.2f}" for p in (0.1, 0.3, 0.5, 0.7, 0.9)))
    lines += ["", "Small-sample warning: with a handful of pairs per category these intervals are wide. Treat them as indicative."]
    (args.out / "calibration_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
