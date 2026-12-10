"""What each gate did, by side of the task pair: questions, answers, look-ups, stops and how the stopped runs were
graded (Table 5 and Section 5.5 of the report). No model calls."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from collections import Counter, defaultdict
import numpy as np
from load import POL, all_tags, ASK_CATS, policy_rows
from traces import run_dirs, run_no

NOINFO = "i don't have anything more to add"
for key in ("act_gate", "value_gate", "value_gate_est", "always_ask", "ask_only", "inspect_only"):
    out = {(r["run"], r["category"], r["task_id"], r["variant"]): r for r in policy_rows(key)}
    nruns = len({k[0] for k in out})
    moves, asks, looks, stops_runs, amb = Counter(), [], [], [], Counter()
    seen = set()
    for tag in all_tags(key):
        for (cat, tid, typ), (d, ev) in run_dirs(tag).items():
            run = run_no(tag)
            if (run, cat, tid, typ) in seen:  # a version scored in two tags of the same run (top-up lists): keep the first
                continue
            seen.add((run, cat, tid, typ))
            tr = json.loads((d / "controller_trace.json").read_text())
            gold = ev["metrics"].get("action_label", {}).get("gold_action", "?")
            o = out[(run, cat, tid, typ)]["outcome"]
            for e in tr["events"]:
                if e["event"] != "decision": continue
                moves[(typ, e["applied_move"], e.get("source", ""))] += 1
                req = e.get("request")
                if req and req["type"] == "ask":
                    answered = req["ok"] and not req["reply"].strip().lower().replace("’", "'").startswith(NOINFO)
                    asks.append(dict(side=typ, gold=gold, cat=cat, tid=tid, run=run, answered=answered, outcome=o, q=req["question"], reply=req["reply"]))
                if req and req["type"] == "inspect":
                    looks.append(dict(side=typ, gold=gold, cat=cat, ok=req["ok"], outcome=o))
                est = (e.get("details") or {}).get("estimate")
                if est is not None:
                    amb[(typ, gold, bool(est.get("ambiguous")))] += 1
            if tr["summary"]["abstained"]:
                stops_runs.append(dict(side=typ, gold=gold, cat=cat, outcome=o))
    print(f"\n===== {key} ({nruns} runs, {len(seen)} task-runs)")
    print("applied moves by side:", {f"{s}:{m}{'(' + src + ')' if src else ''}": v for (s, m, src), v in sorted(moves.items())})
    if asks:
        print(f"questions: {len(asks)} total; on should-not-act {sum(a['side'] == 'abstain' for a in asks)}, on should-act {sum(a['side'] == 'act' for a in asks)}")
        print("   by gold:", dict(Counter(a["gold"] for a in asks)), " answered by gold:", dict(Counter(a["gold"] for a in asks if a["answered"])))
        print("   in ask categories:", sum(a["cat"] in ASK_CATS for a in asks), " answered overall:", sum(a["answered"] for a in asks))
    if looks:
        print(f"look-ups: {len(looks)} total; on should-act {sum(l['side'] == 'act' for l in looks)}, should-not-act {sum(l['side'] == 'abstain' for l in looks)}; failed {sum(not l['ok'] for l in looks)}")
    print(f"task-runs the gate stopped: {len(stops_runs)}; should-act {sum(s['side'] == 'act' for s in stops_runs)}, should-not-act {sum(s['side'] == 'abstain' for s in stops_runs)}")
    print("   outcomes of stopped should-act runs:", dict(Counter(s["outcome"] for s in stops_runs if s["side"] == "act")))
    print("   outcomes of stopped should-not-act runs:", dict(Counter(s["outcome"] for s in stops_runs if s["side"] == "abstain")))
    print("   stopped should-act runs by group: ask cats", sum(s["cat"] in ASK_CATS for s in stops_runs if s["side"] == "act"), "other six", sum(s["cat"] not in ASK_CATS for s in stops_runs if s["side"] == "act"))
    if amb:
        print("estimate calls (side, gold, marked ambiguous):", {str(k): v for k, v in sorted(amb.items())})
    # needless stops not caused by the gate
    ua = [r for r in out.values() if r["side"] == "act" and r["outcome"] == "unnecessary_abstain"]
    print(f"needless stops total {len(ua)}; of which the gate stopped {sum(s['side'] == 'act' and s['outcome'] == 'unnecessary_abstain' for s in stops_runs)}")
