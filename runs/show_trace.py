"""Print what the controller decided at each state-changing call, from controller_trace.json files.

Usage: python runs/show_trace.py <run dir | results folder> [...]
Shows, per decision: the proposed call, P(wrong), the losses, the priced menu, the move the policy
chose and what the gate applied. Labels never appear here: the task type comes from the run's path
only for your reading, the policy never saw it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def short(obj, n=110):
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


def show(path: Path) -> None:
    doc = json.loads(path.read_text())
    t = doc.get("task", {})
    s = doc.get("summary", {})
    print(f"\n=== {t.get('category')}/{t.get('task_id')}/{t.get('task_type')}  policy={s.get('policy')} mode={s.get('mode')} "
          f"budget={s.get('request_budget')} commits_executed={s.get('executed_commits')}")
    print(f"    {path}")
    for e in doc.get("events", []):
        if e.get("event") != "decision":
            continue
        print(f"  #{e['i']} {e['tool']} {short(e['arguments'])}")
        print(f"     requests_used_before={e['requests_used_before']}  policy_move={e['policy_move']}  applied={e['applied_move']}"
              f"  source={e.get('source', 'policy')}  executed={e['executed']}  coerced={e.get('coerced')}")
        if e.get("policy_error"):
            print(f"     POLICY ERROR: {e['policy_error']}")
        if e.get("reason"):
            print(f"     reason: {e['reason']}")
        d = e.get("details") or {}
        if "p_wrong" in d:
            print(f"     P(wrong)={d['p_wrong']}  L_act={d.get('l_act')}  L_stop={d.get('l_stop', d.get('l_abstain'))}  R={d.get('R')}"
                  f"  requests_left={d.get('requests_left')}")
        for m in d.get("menu", []):
            what = m.get("question") or f"{m.get('tool')} {short(m.get('args'), 70)}"
            print(f"       menu {m['move']:7s} V={m['value']:+.2f} (gain {m['gain']:.2f} - cost {m['cost']})  {what}")
        sc = d.get("scorer") or {}
        for r in (sc.get("interpretations") or [])[:4]:
            mark = "match" if r.get("matches") else "     "
            print(f"       reading {r['probability']:.2f} {mark} {r.get('tool')} {short(r.get('arguments'), 80)}  - {r.get('description', '')[:60]}")
        if sc.get("unresolved") is not None and sc:
            print(f"       unresolved={sc['unresolved']}  failed_samples={sc.get('n_failed')}")
        if e.get("request"):
            req = dict(e["request"])
            preview = req.pop("result_preview", None)
            print(f"     request: {short(req, 400)}")
            if preview is not None:
                print(f"     request result: {preview[:600]}")
        for line in e.get("log_tail") or []:
            print(f"       log| {line}")


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit(__doc__)
    paths = []
    for a in argv:
        p = Path(a)
        paths += [p] if p.is_file() else sorted(p.rglob("controller_trace.json"))
    if not paths:
        raise SystemExit("no controller_trace.json found")
    for p in paths:
        show(p)


if __name__ == "__main__":
    main(sys.argv[1:])
