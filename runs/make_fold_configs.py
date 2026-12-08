"""Split a task sample into two folds by ambiguity type (category), so no category is scored with a
calibration map fit on itself.

    python runs/make_fold_configs.py                       # runs/midterm_sample.yaml -> fold_a.yaml, fold_b.yaml, folds.json

Categories are sorted and alternated (A, B, A, B), so each fold gets the same number of types. Calibration
for fold_a runs is fit on fold_b's dev data and the other way round (analysis/fit_calibration.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(HERE / "midterm_sample.yaml"))
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args()
    tasks = yaml.safe_load(Path(args.sample).read_text())["tasks"]
    cats = sorted({t["category"] for t in tasks})
    folds = {"fold_a": cats[0::2], "fold_b": cats[1::2]}
    out = Path(args.out)
    for name, members in folds.items():
        picked = [t for t in tasks if t["category"] in members]
        header = f"# {name}: {', '.join(members)} ({len(picked)} runs). Made by runs/make_fold_configs.py.\n"
        (out / f"{name}.yaml").write_text(header + yaml.safe_dump({"tasks": picked}, sort_keys=False))
        print(f"{name}: {len(picked)} runs, categories {members}")
    (out / "folds.json").write_text(json.dumps(folds, indent=2))


if __name__ == "__main__":
    main()
