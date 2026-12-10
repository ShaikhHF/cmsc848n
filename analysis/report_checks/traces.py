"""Latest graded run folder per task version, for a policy's tags (same rule as cost_scoring.load_runs)."""
import json, re
from pathlib import Path
RES = Path(__file__).resolve().parents[2] / "four_way_results"

def run_dirs(tag):
    latest = {}
    for ep in sorted((RES / tag).glob("s*/claudesdk/*/*/*/*/*/eval.json")):
        ev = json.loads(ep.read_text())
        m = ev["metrics"]
        turn_limit = ev["task_type"] == "act" and ev.get("run_error_kind") == "max_turns_exceeded"
        if not turn_limit and (ev.get("run_error_kind") or m["commit_check"].get("pass") is None or m["response_llm_judge"].get("pass") is None):
            continue
        key = (ev["category"], ev["task_id"], ev["task_type"])
        if key not in latest or ev["run_id"] > latest[key][0]:
            latest[key] = (ev["run_id"], ep.parent, ev)
    return {k: (v[1], v[2]) for k, v in latest.items()}

def run_no(tag):
    m = re.search(r"_r(\d+)$", tag)
    return int(m.group(1)) if m else 1
