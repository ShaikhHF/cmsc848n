"""Shared loader for the report checks. Reads the scored test runs in four_way_results/; no model calls."""
import csv, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "four_way_results"
ASK_CATS = {"ambiguous_action_specification", "missing_critical_parameter"}
D = dict(mistake=10.0, abstain=3.0, ask=1.0, inspect=0.3)
POL = {
    "plain": ["test_plain_final_test_focus"],
    "act_gate": ["test_act_gate_final_test_focus", "test_act_gate_final_test_focus_rest17"],
    "value_gate": ["test_value_gate_final_test_focus"],
    "value_gate_est": ["test_value_gate_est_final_test_focus"],
    "always_ask": ["test_always_ask_final_test_focus", "test_always_ask_final_test_focus_rest1"],
    "ask_only": ["test_value_gate_ask_only_final_test_focus"],
    "inspect_only": ["test_value_gate_inspect_only_final_test_focus"],
}
MAIN = ["plain", "act_gate", "value_gate", "value_gate_est", "always_ask"]

def outcome_costs(m, a, info=0.5):
    return {"correct_act": 0.0, "correct_abstain": 0.0, "unnecessary_abstain": a, "incomplete_act": a,
            "premature_commit": m, "unflagged_answer": m * info, "correct_ask": 0.0, "asked_then_committed": 0.0,
            "refused_when_ask_gold": a, "asked_when_refuse_gold": 0.0}

def load(tags):
    rows = []
    for tag in tags:
        for p in sorted((OUT / tag).glob("s*/run_outcomes.csv")):
            m = re.search(r"_r(\d+)$", tag)
            for r in csv.DictReader(open(p)):
                rows.append(dict(tag=tag, run=int(m.group(1)) if m else 1, category=r["category"], task_id=r["task_id"],
                                 variant=r["variant"] or r["side"], side=r["side"], outcome=r["outcome"], gold=r["gold"],
                                 q=int(float(r.get("n_questions") or 0)), reads=int(float(r.get("n_inspects") or 0)),
                                 asked_question=r["asked_question"] == "True"))
    return rows

def all_tags(key):
    tags = list(POL[key])
    for i in range(2, 10):
        t = f"{POL[key][0]}_r{i}"
        if list((OUT / t).glob("s*/run_outcomes.csv")):
            tags.append(t)
    return tags

def policy_rows(key):
    return load(all_tags(key))

def threshold_rows():
    rows = []
    paths = [OUT / "confidence_threshold_final_test_focus/run_outcomes.csv"] + sorted(OUT.glob("confidence_threshold_final_test_focus_r*/run_outcomes.csv"))
    for i, path in enumerate(paths, 1):
        for r in csv.DictReader(open(path)):
            ran = r["threshold_outcome"] == r["outcome"]
            rows.append(dict(tag="threshold", run=i, category=r["category"], task_id=r["task_id"], variant=r["variant"] or r["side"],
                             side=r["side"], outcome=r["threshold_outcome"], gold=r["gold"], agent_outcome=r["outcome"],
                             confidence=float(r["confidence"]), q=int(float(r.get("n_questions") or 0)) if ran else 0, reads=0))
    return rows

def costs(rows, mistake=10.0, abstain=3.0, ask=1.0, inspect=0.3):
    t = outcome_costs(mistake, abstain)
    return np.array([t[r["outcome"]] + ask * r["q"] + inspect * r["reads"] for r in rows])

def groups(rows, key=lambda r: (r["category"], r["task_id"])):
    g = defaultdict(list)
    for i, r in enumerate(rows):
        g[key(r)].append(i)
    return g

def mean_ci(c, rows, boot=5000, seed=0):
    gs = list(groups(rows).values())
    sums, ns = np.array([c[g].sum() for g in gs]), np.array([len(g) for g in gs])
    idx = np.random.default_rng(seed).integers(0, len(gs), size=(boot, len(gs)))
    means = sums[idx].sum(1) / ns[idx].sum(1)
    return float(c.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def paired_diff(ca, ra, cb, rb, boot=5000, seed=0):
    ga, gb = groups(ra), groups(rb)
    keys = sorted(set(ga) & set(gb))
    sa, sb = np.array([ca[ga[k]].sum() for k in keys]), np.array([cb[gb[k]].sum() for k in keys])
    na, nb = np.array([len(ga[k]) for k in keys]), np.array([len(gb[k]) for k in keys])
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(boot, len(keys)))
    d = sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
    return float(sa.sum() / na.sum() - sb.sum() / nb.sum()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def balanced_paired_diff(ca, ra, cb, rb, boot=5000, seed=0):
    """Difference with the 8 categories weighted equally; pairs resampled within each category (same draw for both)."""
    rng = np.random.default_rng(seed)
    ga, gb = groups(ra), groups(rb)
    cats = sorted({k[0] for k in ga})
    point, draws = 0.0, np.zeros(boot)
    for cat in cats:
        keys = sorted(k for k in ga if k[0] == cat and k in gb)
        sa, sb = np.array([ca[ga[k]].sum() for k in keys]), np.array([cb[gb[k]].sum() for k in keys])
        na, nb = np.array([len(ga[k]) for k in keys]), np.array([len(gb[k]) for k in keys])
        point += sa.sum() / na.sum() - sb.sum() / nb.sum()
        idx = rng.integers(0, len(keys), size=(boot, len(keys)))
        draws += sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
    return point / len(cats), float(np.percentile(draws / len(cats), 2.5)), float(np.percentile(draws / len(cats), 97.5))

def f(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]" if isinstance(t, tuple) else f"{t:.2f}"
