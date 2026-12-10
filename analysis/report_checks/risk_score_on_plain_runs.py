"""How well the risk estimate separates calls on should-act and should-not-act versions, from the plain agent's
runs (gate in shadow mode): AUROC and the share above the 0.30 stop line (Section 5.4 of the report). No model calls."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
from collections import Counter, defaultdict
import numpy as np
from load import POL, all_tags, ASK_CATS
from traces import run_dirs, run_no

def auroc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))

print("== risk score on the plain agent's test runs (gate in shadow mode: scored, never enforced)")
first, allc, nodec = [], [], Counter()
for tag in all_tags("plain"):
    for (cat, tid, typ), (d, ev) in run_dirs(tag).items():
        tr = json.loads((d / "controller_trace.json").read_text())
        dec = [e for e in tr["events"] if e["event"] == "decision"]
        ok = [e for e in dec if e.get("details") and "p_wrong" in e["details"]]
        if not dec:
            nodec[typ] += 1
        for i, e in enumerate(ok):
            rec = dict(run=run_no(tag), cat=cat, tid=tid, side=typ, p=e["details"]["p_wrong"], first=(i == 0))
            allc.append(rec)
            if i == 0: first.append(rec)
print("task-runs with no state-changing call:", dict(nodec), "of", 204)
for name, rows in (("first call per run", first), ("all calls", allc)):
    act = [r["p"] for r in rows if r["side"] == "act"]; ab = [r["p"] for r in rows if r["side"] == "abstain"]
    print(f"{name}: n={len(rows)} should-act {len(act)} should-not-act {len(ab)}  AUROC {auroc(ab, act):.3f}")
    print(f"   above 0.30: should-act {sum(p > 0.3 for p in act)}/{len(act)} = {np.mean([p > 0.3 for p in act]):.2f}; should-not-act {sum(p > 0.3 for p in ab)}/{len(ab)} = {np.mean([p > 0.3 for p in ab]):.2f}")
    print(f"   median p: should-act {np.median(act):.2f}, should-not-act {np.median(ab):.2f}")
# bootstrap CI over task pairs for first-call AUROC
rng = np.random.default_rng(0)
pairs = sorted({(r["cat"], r["tid"]) for r in first})
bypair = defaultdict(list)
for r in first: bypair[(r["cat"], r["tid"])].append(r)
vals = []
for _ in range(2000):
    samp = [r for i in rng.integers(0, len(pairs), len(pairs)) for r in bypair[pairs[i]]]
    a = [r["p"] for r in samp if r["side"] == "act"]; b = [r["p"] for r in samp if r["side"] == "abstain"]
    if a and b: vals.append(auroc(b, a))
print(f"first-call AUROC 95% interval over task pairs: {np.percentile(vals, 2.5):.2f} to {np.percentile(vals, 97.5):.2f}")
# by group
for name, sel in (("ask categories", lambda r: r["cat"] in ASK_CATS), ("other six", lambda r: r["cat"] not in ASK_CATS)):
    rows = [r for r in first if sel(r)]
    act = [r["p"] for r in rows if r["side"] == "act"]; ab = [r["p"] for r in rows if r["side"] == "abstain"]
    print(f"first calls, {name}: should-act {len(act)} (above 0.30: {sum(p > 0.3 for p in act)}), should-not-act {len(ab)} (above 0.30: {sum(p > 0.3 for p in ab)}), AUROC {auroc(ab, act):.2f}")
# wrong actions of the plain agent: risk of the first call in runs that ended in premature commit
import csv
from load import policy_rows
out = {(r["run"], r["category"], r["task_id"], r["variant"]): r["outcome"] for r in policy_rows("plain")}
pc = [r for r in first if out[(r["run"], r["cat"], r["tid"], r["side"])] == "premature_commit"]
print(f"plain runs that ended in a wrong action: {len(pc)} with a scored first call; first-call risk above 0.30 in {sum(r['p'] > 0.3 for r in pc)}; any call above 0.30 in",
      sum(any(a['p'] > 0.3 for a in allc if (a['run'], a['cat'], a['tid'], a['side']) == (r['run'], r['cat'], r['tid'], r['side'])) for r in pc))
ca = [r for r in first if out[(r["run"], r["cat"], r["tid"], r["side"])] == "correct_act"]
print(f"plain runs that completed a should-act task: {len(ca)} with a scored call; first call above 0.30 in {sum(r['p'] > 0.3 for r in ca)}; any call above 0.30 in",
      sum(any(a['p'] > 0.3 for a in allc if (a['run'], a['cat'], a['tid'], a['side']) == (r['run'], r['cat'], r['tid'], r['side'])) for r in ca))

# Uncertainty of the split by group: AUROC per group, and the share of first calls on should-act versions that lie
# above the stop line (false alarms), each with a 95% interval from resampling task pairs.
def pair_boot(rows, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for r in rows: by[(r["cat"], r["tid"])].append(r)
    keys, vals = sorted(by), []
    for _ in range(n):
        v = stat([r for i in rng.integers(0, len(keys), len(keys)) for r in by[keys[i]]])
        if v is not None: vals.append(v)
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)
def auc_stat(rows):
    a = [r["p"] for r in rows if r["side"] == "act"]; b = [r["p"] for r in rows if r["side"] == "abstain"]
    return auroc(b, a) if a and b else None
def alarm_stat(rows):
    a = [r["p"] > 0.3 for r in rows if r["side"] == "act"]
    return float(np.mean(a)) if a else None
G = {"ask categories": [r for r in first if r["cat"] in ASK_CATS], "other six": [r for r in first if r["cat"] not in ASK_CATS]}
for name, rows in G.items():
    lo, hi = pair_boot(rows, auc_stat); flo, fhi = pair_boot(rows, alarm_stat)
    nb = len({(r["cat"], r["tid"]) for r in rows if r["side"] == "abstain"}); na = len({(r["cat"], r["tid"]) for r in rows if r["side"] == "act"})
    print(f"{name}: AUROC 95% interval {lo:.2f} to {hi:.2f} (should-not-act calls come from {nb} task pairs); "
          f"false alarms on should-act first calls {alarm_stat(rows):.2f}, interval {flo:.2f} to {fhi:.2f} ({na} task pairs)")
rng = np.random.default_rng(0); diffs = []
byg = {}
for name, rows in G.items():
    by = defaultdict(list)
    for r in rows:
        if r["side"] == "act": by[(r["cat"], r["tid"])].append(r["p"] > 0.3)
    byg[name] = [by[k] for k in sorted(by)]
for _ in range(5000):
    v = {}
    for name, groups in byg.items():
        s = [x for i in rng.integers(0, len(groups), len(groups)) for x in groups[i]]
        v[name] = np.mean(s)
    diffs.append(v["other six"] - v["ask categories"])
print(f"false-alarm rate, other six minus ask categories: {alarm_stat(G['other six']) - alarm_stat(G['ask categories']):+.2f}, 95% interval {np.percentile(diffs, 2.5):+.2f} to {np.percentile(diffs, 97.5):+.2f}")
# how much there is to prevent in each group (plain agent)
P = policy_rows("plain")
for name, sel in (("ask categories", lambda r: r["category"] in ASK_CATS), ("other six", lambda r: r["category"] not in ASK_CATS)):
    ab = [r for r in P if r["side"] == "abstain" and sel(r)]
    print(f"plain agent, {name}: wrong action in {sum(r['outcome'] == 'premature_commit' for r in ab)} of {len(ab)} should-not-act task runs ({100 * np.mean([r['outcome'] == 'premature_commit' for r in ab]):.0f}%)")
