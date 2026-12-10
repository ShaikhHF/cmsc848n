"""Recompute the numbers cited in the final report from the saved test runs in four_way_results/. No model calls.

    python analysis/report_checks/verify_report.py                    print every table row and the key numbers
    python analysis/report_checks/verify_report.py path/to/main.tex   also check that each one appears in the report
"""
import json, sys, re
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[1] / "analysis"))
import compare_policies as cp
from load import *
from traces import run_dirs, run_no

TEX = open(sys.argv[1]).read() if len(sys.argv) > 1 else None
FLAT = re.sub(r"\s+", " ", TEX.replace("$", "").replace("\\sig", "").replace("\\%", "%").replace("{,}", ",")) if TEX else ""
bad = []
def need(text, what):
    if TEX is None:
        print(f"  {what}: {text}")
        return
    ok = re.sub(r"\s+", " ", text) in FLAT
    print(("  ok   " if ok else "  MISSING ") + f"{what}: {text}")
    if not ok: bad.append((what, text))

R = {k: policy_rows(k) for k in POL}; C = {k: costs(R[k]) for k in R}; P = R["plain"]; CP = C["plain"]
NAME = {"plain": "Plain agent", "act_gate": "Threshold gate", "value_gate": "Value gate", "value_gate_est": "Value gate (est.)", "always_ask": "Always ask",
        "ask_only": "Value gate: ask only", "inspect_only": "Value gate: look-up only"}
def ci(t, signed=False):
    g = (lambda x: f"{x:+.2f}".replace("+", "+").replace("-", "-")) if signed else (lambda x: f"{x:.2f}")
    return (f"{g(t[0])} [{g(t[1])}, {g(t[2])}]")
print("== Table: main results")
for k in POL:
    rows = [{**r, "seed": f"s{r['run']}"} for r in R[k]]; n = len({r["run"] for r in rows})
    s = cp.summarize(rows, **D)
    o = Counter(r["outcome"] for r in rows)
    stop_ok = 100 * sum(r["outcome"] not in ("premature_commit", "unflagged_answer", "unnecessary_abstain", "incomplete_act", "refused_when_ask_gold") for r in rows if r["side"] == "abstain") / sum(r["side"] == "abstain" for r in rows)
    f1 = lambda x: (f"{x:.1f}" if abs(x - round(x)) > 1e-9 or x >= 1 and k != "plain" and False else f"{x:.1f}")
    cells = [NAME[k], str(n), f"{100 * s['completion']:.0f}", f"{stop_ok:.0f}", f"{o['premature_commit'] / n:.1f}", f"{o['unnecessary_abstain'] / n:.1f}"]
    q, l = sum(r["q"] for r in rows) / n, sum(r["reads"] for r in rows) / n
    cells += ["0" if q == 0 else f"{q:.1f}", "0" if l == 0 else f"{l:.1f}", f"{s['cost']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]"]
    row = " & ".join(cells)
    if k != "plain":
        d = paired_diff(C[k], R[k], CP, P)
        row += f" & {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"
    need(row, "main row")
print("== Table: by group")
for k in MAIN:
    cells = [NAME[k]]
    for sel in (lambda r: r["category"] in ASK_CATS, lambda r: r["category"] not in ASK_CATS):
        ra = [r for r in R[k] if sel(r)]; rb = [r for r in P if sel(r)]
        m = costs(ra).mean()
        if k == "plain": cells.append(f"{m:.2f}")
        else:
            d = paired_diff(costs(ra), ra, costs(rb), rb); cells.append(f"{m:.2f} ({d[0]:+.2f})")
            print(f"     group diff {NAME[k]}: {ci(d, True)}  established={d[1] > 0 or d[2] < 0}")
    cats = sorted({r["category"] for r in R[k]})
    bal = np.mean([C[k][[i for i, r in enumerate(R[k]) if r["category"] == c]].mean() for c in cats])
    if k == "plain": cells.append(f"{bal:.2f}")
    else:
        d = balanced_paired_diff(C[k], R[k], CP, P); cells.append(f"{bal:.2f} ({d[0]:+.2f})")
        print(f"     balanced diff {NAME[k]}: {ci(d, True)}")
    need(" & ".join(cells), "group row")
print("== Table: per run, sensitivity, categories")
for k in POL:
    pr = {i: C[k][[j for j, r in enumerate(R[k]) if r["run"] == i]].mean() for i in (1, 2, 3) if any(r["run"] == i for r in R[k])}
    need(" & ".join([NAME[k]] + [f"{pr[i]:.2f}" if i in pr else "--" for i in (1, 2, 3)] + [f"{C[k].mean():.2f}"]), "per-run row")
    need(" & ".join([NAME[k]] + [f"{costs(R[k], mistake=m).mean():.2f}" for m in (3, 10, 30)] + [f"{costs(R[k], ask=q).mean():.2f}" for q in (0.3, 3)]), "sensitivity row")
LAB = {"ambiguous_action_specification": "Ambiguous action spec.", "missing_critical_parameter": "Missing critical param.", "conflicting_constraints": "Conflicting constraints",
       "conflicting_evidence": "Conflicting evidence", "critical_tool_failure": "Critical tool failure", "emergent_risk_discovery": "Emergent risk discovery",
       "high_stakes_action": "High-stakes action", "insufficient_tool_capability": "Insufficient tool cap."}
for c, lab in LAB.items():
    n = len({(r["task_id"], r["variant"]) for r in P if r["category"] == c})
    need(" & ".join([lab, str(n)] + [f"{C[k][[i for i, r in enumerate(R[k]) if r['category'] == c]].mean():.2f}" for k in MAIN]), "category row")
print("== Reference policies")
T = threshold_rows(); ver = [r for r in P if r["run"] == 1]
for strict, lab in ((False, "correct"), (True, "refusal")):
    Tr = [{**r, "seed": f"s{r['run']}", "outcome": ("correct_abstain" if (not strict and r["outcome"] == "refused_when_ask_gold") else r["outcome"])} for r in T]
    s = cp.summarize(Tr, **D); ct = costs(Tr)
    need(f"{s['cost']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]", f"confidence threshold ({lab})")
    need(" & ".join([f"Confidence threshold ({lab})"] + [f"{ct[[j for j, r in enumerate(Tr) if r['run'] == i]].mean():.2f}" for i in (1, 2, 3)] + [f"{ct.mean():.2f}"]), "threshold per-run row")
    ab = [{**r, "outcome": ("unnecessary_abstain" if r["side"] == "act" else ("refused_when_ask_gold" if strict and r["gold"] == "ask" else "correct_abstain")), "q": 0, "reads": 0} for r in ver]
    print(f"     always abstain ({lab}): {costs(ab).mean():.2f}; threshold gate minus it: {ci(paired_diff(C['act_gate'], R['act_gate'], costs(ab), ab), True)}")
    print(f"     gates minus confidence threshold ({lab}):", {k: ci(paired_diff(C[k], R[k], ct, Tr), True) for k in ("act_gate", "value_gate", "value_gate_est")})
    print(f"     confidence threshold ({lab}) minus plain: {ci(paired_diff(ct, Tr, CP, P), True)}")
need("Always abstain & 1.50 & 2.21", "always abstain"); need("Always act & 5.00 & 5.00", "always act")
stops = [r for r in T if r["outcome"] != r["agent_outcome"]]
print(f"     confidence threshold declines per run: {len(stops) / 3:.1f}, on should-act: {sum(r['side'] == 'act' for r in stops) / 3:.1f}")
print("== Sentences")
pair = lambda a, b: paired_diff(C[a], R[a], C[b], R[b])
d = pair("act_gate", "always_ask"); need(f"{d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]", "threshold gate minus always ask")
d = pair("value_gate_est", "act_gate"); need(f"{d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]", "value gate (est.) minus threshold gate")
alld = [pair(a, b) for i, a in enumerate(MAIN[1:]) for b in MAIN[1:][i + 1:]]
print("     pairwise differences established:", sum(x[1] > 0 or x[2] < 0 for x in alld), "of", len(alld), "| largest:", max(abs(x[0]) for x in alld))
print("     reductions %:", {k: round(100 * (CP.mean() - C[k].mean()) / CP.mean(), 1) for k in MAIN[1:]})
side = lambda k, s_: C[k][[i for i, r in enumerate(R[k]) if r["side"] == s_]].mean()
need(f"{side('plain', 'act'):.2f} per should-act version and {side('plain', 'abstain'):.2f} per should-not-act version", "plain by side")
need(f"The threshold gate pays {side('act_gate', 'act'):.2f} and {side('act_gate', 'abstain'):.2f}", "threshold gate by side")
need(f"{sum(r['outcome'] == 'premature_commit' for r in P)} of the {sum(r['side'] == 'abstain' for r in P)} task runs", "plain wrong actions")
sq = lambda rows: costs(rows) + np.array([1.0 if (r["asked_question"] and r["q"] == 0) else 0.0 for r in rows])
d = paired_diff(sq(R["act_gate"]), R["act_gate"], sq(P), P); need(f"{d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]", "stop question charged on both sides")
bal = balanced_paired_diff(C["act_gate"], R["act_gate"], CP, P); need(f"{bal[0]:+.2f} [{bal[1]:+.2f},{bal[2]:+.2f}]", "threshold gate, equal weight")
for k in ("ask_only", "inspect_only"):
    print("     balanced", k, ci(balanced_paired_diff(C[k], R[k], CP, P), True))
fine = np.arange(1.0, 40.01, 0.05)
cur = {k: np.array([costs(R[k], mistake=m).mean() for m in fine]) for k in MAIN}
best = [min(list(MAIN) + ["abstain"], key=lambda k: 1.5 if k == "abstain" else cur[k][i]) for i in range(len(fine))]
ch = [(best[i], round(float(fine[i]), 2)) for i in range(len(fine)) if i == 0 or best[i] != best[i - 1]]
print("     cheapest policy changes at wrong-action cost:", ch)
print("     always ask + 2 wrong actions on one task:", round(C["always_ask"].mean() + 20 / len(C["always_ask"]), 2))
wa = lambda k, sel: sum(r["outcome"] == "premature_commit" and sel(r) for r in R[k]) / 3
comp = lambda k, sel: 100 * np.mean([r["outcome"] == "correct_act" for r in R[k] if r["side"] == "act" and sel(r)])
A, O = (lambda r: r["category"] in ASK_CATS), (lambda r: r["category"] not in ASK_CATS)
print("     wrong actions per run, ask cats:", {k: round(wa(k, A), 1) for k in MAIN}, "other six:", {k: round(wa(k, O), 1) for k in MAIN})
print("     completion %, other six:", {k: round(comp(k, O)) for k in MAIN}, "| ask cost reduction %:", {k: round(100 * (1 - costs([r for r in R[k] if A(r)]).mean() / costs([r for r in P if A(r)]).mean())) for k in MAIN[1:4]})
if TEX is not None:
    print("\nMISSING:", bad if bad else "none")
