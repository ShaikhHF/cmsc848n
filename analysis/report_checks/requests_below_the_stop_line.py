"""Requests (questions and look-ups) made for calls the gate would otherwise have let run or stopped, and what the
gate decided next (Table 5 and Section 5.5 of the report). No model calls."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from collections import Counter
from load import all_tags, policy_rows
from traces import run_dirs, run_no
for key in ("value_gate", "value_gate_est", "inspect_only", "ask_only"):
    out = {(r["run"], r["category"], r["task_id"], r["variant"]): r for r in policy_rows(key)}
    seen, c, after = set(), Counter(), Counter()
    for tag in all_tags(key):
        for (cat, tid, typ), (d, ev) in run_dirs(tag).items():
            k = (run_no(tag), cat, tid, typ)
            if k in seen: continue
            seen.add(k)
            tr = json.loads((d / "controller_trace.json").read_text())
            dec = [e for e in tr["events"] if e["event"] == "decision"]
            for i, e in enumerate(dec):
                req = e.get("request")
                if not req: continue
                term = (e.get("details") or {}).get("terminal")
                c[(typ, req["type"], "would have " + ("run" if term == "act" else "stopped"))] += 1
                # what happened to the next decision in the same run (the agent re-issuing a call)
                nxt = dec[i + 1]["applied_move"] if i + 1 < len(dec) else "no further call"
                after[(typ, req["type"], term, nxt)] += 1
    print(key)
    print("   requests by side, type, terminal move without the request:", {" | ".join(k): v for k, v in sorted(c.items())})
    print("   next gate decision after a request:", {" | ".join(map(str, k)): v for k, v in sorted(after.items())})
