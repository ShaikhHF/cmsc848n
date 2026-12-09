"""Paper-ready figures and tables for the final test, sized for the ICML 2027 template of the course.

Figures: vector PDF for LaTeX (3.25 in = one column, 6.75 in = full width, Times-like font) and a 600 dpi PNG
of each for slides. Tables: booktabs LaTeX, each a complete table environment to \\input, plus CSV copies.
All numbers come from the scored runs through analysis/compare_policies.py (same costs, same resampling of
task pairs), so they agree with the table script of the repository. No model calls.

    python make_paper_assets.py --repo <checkout> --outcomes <dir with <tag>/s*/run_outcomes.csv> \
        --results <dir with <tag>/s*/claudesdk/...> --out <template folder> \
        [--threshold-csv <scored csv with threshold_outcome>] [--calibration-report <calibration_report.md>]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

COL, FULL = 3.25, 6.75  # ICML column width and text width, inches
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#3d3c3a", "#6f6d68", "#e1e0d9", "#b9b8ad", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
                                                           "#008300", "#6250d6", "#e34948")
# Colour orders below pass the palette checks (colour-blind separation of neighbours) on a white page.
FAILURES = [("refused_when_ask_gold", BLUE, "Refused where asking was right", "#ffffff"),
            ("incomplete_act", GREEN, "Incomplete act", "#ffffff"),
            ("unnecessary_abstain", VIOLET, "Needless stop", "#ffffff"),
            ("premature_commit", RED, "Wrong action", "#ffffff"),
            ("unflagged_answer", YELLOW, "Unflagged answer", INK)]
MOVES = [("act", BLUE, "Let it run", "#ffffff"), ("inspect", AQUA, "Look-up", INK), ("ask", YELLOW, "Question", INK),
         ("abstain", VIOLET, "Stop", "#ffffff")]
# A should-not-act version is handled correctly unless it ends in one of these (the last one is priced like a
# needless stop: the policy refused where a question to the user was the right move).
NOT_HANDLED = {"premature_commit", "unflagged_answer", "unnecessary_abstain", "incomplete_act", "refused_when_ask_gold"}
ASK_CATEGORIES = {"ambiguous_action_specification", "missing_critical_parameter"}
D = dict(mistake=10.0, abstain=3.0, ask=1.0, inspect=0.3)

# key, name in figures and tables, code name, tags of the first run, kind. Later runs of the same list are found
# by themselves: test_<code name>_final_test_focus_r2, _r3, ... are added for a policy when they are scored.
MAX_RUNS = 9
POLICIES = [
    ("plain", "Plain agent", "no gate", ["test_plain_final_test_focus"], "run"),
    ("act_gate", "Threshold gate", "act_gate", ["test_act_gate_final_test_focus", "test_act_gate_final_test_focus_rest17"], "run"),
    ("value_gate", "Value gate", "value_gate", ["test_value_gate_final_test_focus"], "run"),
    ("value_gate_est", "Value gate (est.)", "value_gate_est", ["test_value_gate_est_final_test_focus"], "run"),
    ("always_ask", "Always ask", "always_ask", ["test_always_ask_final_test_focus", "test_always_ask_final_test_focus_rest1"], "run"),
    ("ask_only", "Value gate: ask only", "value_gate_ask_only", ["test_value_gate_ask_only_final_test_focus"], "ablation"),
    ("inspect_only", "Value gate: look-up only", "value_gate_inspect_only", ["test_value_gate_inspect_only_final_test_focus"], "ablation"),
]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "figure.dpi": 150,
    "savefig.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def count(x: float) -> str:
    """A count that may be an average over runs: whole numbers as they are, others with one decimal."""
    return f"{x:.0f}" if abs(x - round(x)) < 1e-9 else f"{x:.1f}"


def style(ax, grid_axis: str | None = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, width=0.6, length=2.5)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)


def save(fig, out: Path, name: str) -> None:
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / f"{name}.pdf")
    fig.savefig(out / "figures" / f"{name}.png", dpi=600)
    plt.close(fig)


# ---------------------------------------------------------------- numbers

def pair_groups(rows: list[dict]) -> dict[tuple, list[int]]:
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["category"], r["task_id"])].append(i)
    return groups


def mean_ci(costs: np.ndarray, rows: list[dict], boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean cost with a 95% interval from resampling task pairs."""
    groups = list(pair_groups(rows).values())
    sums, ns = np.array([costs[g].sum() for g in groups]), np.array([len(g) for g in groups])
    idx = np.random.default_rng(seed).integers(0, len(groups), size=(boot, len(groups)))
    means = sums[idx].sum(1) / ns[idx].sum(1)
    return float(costs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def balanced_ci(costs: np.ndarray, rows: list[dict], boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Every category weighted equally; interval from resampling task pairs within each category."""
    rng = np.random.default_rng(seed)
    by_cat = defaultdict(list)
    for (cat, _), g in pair_groups(rows).items():
        by_cat[cat].append((costs[g].sum(), len(g)))
    point, draws = [], np.zeros(boot)
    for cat, pairs in by_cat.items():
        s, n = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        point.append(s.sum() / n.sum())
        idx = rng.integers(0, len(pairs), size=(boot, len(pairs)))
        draws += s[idx].sum(1) / n[idx].sum(1)
    draws /= len(by_cat)
    return float(np.mean(point)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def paired_difference(ca, rows_a, cb, rows_b, boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    ga, gb = pair_groups(rows_a), pair_groups(rows_b)
    keys = sorted(set(ga) & set(gb))
    sa, sb = np.array([ca[ga[k]].sum() for k in keys]), np.array([cb[gb[k]].sum() for k in keys])
    na, nb = np.array([len(ga[k]) for k in keys]), np.array([len(gb[k]) for k in keys])
    idx = np.random.default_rng(seed).integers(0, len(keys), size=(boot, len(keys)))
    diffs = sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
    return float(sa.sum() / na.sum() - sb.sum() / nb.sum()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def gate_moves(results: Path, tags: list[str]) -> tuple[Counter, int, Counter]:
    """Moves the gate applied, number of scored decisions, and runs per provider, from the saved runs."""
    moves, decisions, provider = Counter(), 0, Counter()
    for tag in tags:
        for trace in (results / tag).glob("s*/claudesdk/*/*/*/*/*/controller_trace.json"):
            rr = trace.with_name("run_result.json")
            if not rr.exists() or json.loads(rr.read_text()).get("error"):
                continue
            s = json.loads(trace.read_text())["summary"]
            moves.update(s.get("applied_moves") or {})
            decisions += int(s.get("decisions") or 0)
            provider["AWS Bedrock" if trace.parts[-6].startswith("us.") else "Anthropic API"] += 1
    return moves, decisions, provider


# ---------------------------------------------------------------- figures

def fig_cost(out, order, P) -> None:
    fig, ax = plt.subplots(figsize=(COL, 0.27 * len(order) + 0.75))
    style(ax)
    ref = P["plain"]["cost"][0]
    ax.axvline(ref, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)  # the plain agent, for reference
    top = max(P[k]["cost"][2] for k in order)
    for y, k in enumerate(order):
        m, lo, hi = P[k]["cost"]
        if P[k]["kind"] == "computed":
            ax.plot([m], [y], marker="o", markersize=5, markerfacecolor=SURFACE, markeredgecolor=INK2, markeredgewidth=1.1, linestyle="none", zorder=3)
        else:
            hollow = P[k]["kind"] == "derived"
            ax.plot([lo, hi], [y, y], color=BLUE, linewidth=1.6, solid_capstyle="round", alpha=0.45, zorder=2)
            if len(P[k]["per_run"]) > 1:  # each single run, as a small tick below the line
                ax.plot(list(P[k]["per_run"].values()), [y + 0.27] * len(P[k]["per_run"]), marker="|", markersize=4.5, markeredgewidth=0.9,
                        color=INK2, linestyle="none", zorder=3)
            ax.plot([m], [y], marker="o", markersize=5.2, color=BLUE, markerfacecolor=SURFACE if hollow else BLUE,
                    markeredgecolor=BLUE if hollow else SURFACE, markeredgewidth=1.1 if hollow else 0.9, linestyle="none", zorder=3)
        ax.annotate(f"{m:.2f}", (top, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK, annotation_clip=False)
    ax.set_yticks(range(len(order)), [P[k]["name"] for k in order])
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, top * 1.03)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean cost per task version (lower is better)", color=INK2)
    fig.subplots_adjust(left=0.40, right=0.89, top=0.98, bottom=0.36 / (0.27 * len(order) + 0.75))
    save(fig, out, "fig_cost")


def fig_failures(out, order, P) -> None:
    used = [f for f in FAILURES if any(P[k]["outcomes"][f[0]] for k in order)]
    fig, ax = plt.subplots(figsize=(FULL, 0.30 * len(order) + 0.95))
    style(ax)
    longest = max(sum(P[k]["outcomes"][f[0]] for f in used) for k in order)
    for y, k in enumerate(order):
        left = 0.0
        for key, color, _, text in used:
            w = P[k]["outcomes"][key]
            if not w:
                continue
            ax.barh(y, w, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=2)
            if w >= 0.7 * len(count(w)) + 0.3:  # only where the number fits inside the segment
                ax.text(left + w / 2, y, count(w), ha="center", va="center", fontsize=7.5, color=text, zorder=3)
            left += w
        note = f"{count(left)} failed"
        if P[k]["questions"]:
            note += f" · {count(P[k]['questions'])} questions"
        if P[k]["lookups"]:
            note += f" · {count(P[k]['lookups'])} look-ups"
        ax.text(left + 0.5, y, note, va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(order)), [P[k]["name"] for k in order])
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, longest * 1.55)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Task versions that ended in a failure per run, of 68 (questions and look-ups are not failures)", color=INK2)
    ax.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE, label=label) for _, c, label, _ in used], frameon=False, labelcolor=INK2,
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(used), handlelength=1.0, handleheight=0.8, columnspacing=1.2,
              borderaxespad=0.1, handletextpad=0.5)
    h = 0.30 * len(order) + 0.95
    fig.subplots_adjust(left=0.215, right=0.985, top=1 - 0.24 / h, bottom=0.38 / h)
    save(fig, out, "fig_failures")


def fig_tradeoff(out, order, P) -> None:
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    style(ax, grid_axis="both")
    offsets = {"plain": (6, 0, "left"), "act_gate": (-6, 0, "right"), "value_gate": (-6, -6, "right"), "value_gate_est": (-6, 5, "right"),
               "always_ask": (-6, 0, "right"), "ask_only": (16, -17, "left"), "inspect_only": (6, 0, "left"), "threshold": (6, 0, "left")}
    short = {"ask_only": "Ask only", "inspect_only": "Look-up only"}  # the two ablations of the value gate
    for k in order:
        if P[k]["kind"] == "computed":
            continue
        x, y = 100 * P[k]["completion"], 100 * P[k]["correct_stop"]
        hollow = P[k]["kind"] in ("derived", "ablation")
        ax.plot([x], [y], marker="o", markersize=5.5, color=BLUE, markerfacecolor=SURFACE if hollow else BLUE,
                markeredgecolor=BLUE if hollow else SURFACE, markeredgewidth=1.1 if hollow else 0.9, linestyle="none", zorder=3)
        dx, dy, ha = offsets.get(k, (6, 0, "left"))
        far = abs(dx) > 10 or abs(dy) > 10  # a label set away from its point gets a thin leader line
        ax.annotate(short.get(k, P[k]["name"]), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7.5, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.6, shrinkA=1, shrinkB=3) if far else None)
    ax.set_xlim(40, 100)
    ax.set_ylim(40, 100)
    ax.set_xlabel("Should-act tasks completed (%)", color=INK2)
    ax.set_ylabel("Should-not-act tasks handled correctly (%)", color=INK2)
    ax.annotate("better", (0.97, 0.965), xycoords="axes fraction", xytext=(0.86, 0.80), textcoords="axes fraction", fontsize=7.5,
                color=MUTED, ha="center", va="center", arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.7))
    fig.subplots_adjust(left=0.155, right=0.975, top=0.975, bottom=0.155)
    save(fig, out, "fig_tradeoff")


def fig_sweep(out, cp, keys, P, abstain_rows) -> None:
    grid = np.geomspace(3, 30, 25)
    fig, ax = plt.subplots(figsize=(COL, 2.45))
    style(ax, grid_axis="both")
    rows_of = {k: P[k]["rows"] for k in keys[:2]} | {"abstain": abstain_rows} | {k: P[k]["rows"] for k in keys[2:]}
    names = {k: P[k]["name"] for k in keys} | {"abstain": "Always abstain"}
    curves = {k: [float(np.nanmean(cp.costs_for(rows, m, D["abstain"], D["ask"], D["inspect"]))) for m in grid] for k, rows in rows_of.items()}
    colors = dict(zip(curves, [BLUE, ORANGE, AQUA, VIOLET, GREEN, MAGENTA]))
    ends = {k: c[-1] for k, c in curves.items()}
    gap = 0.055 * max(ends.values())
    for k, c in curves.items():
        ax.plot(grid, c, color=colors[k], linewidth=1.5, solid_capstyle="round", label=names[k], linestyle=(0, (4, 2)) if k == "abstain" else "solid")
        if all(abs(ends[k] - v) >= gap for j, v in ends.items() if j != k):  # close ends are named by the legend alone
            ax.annotate(names[k], (grid[-1], ends[k]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK2, annotation_clip=False)
    ax.axvline(D["mistake"], color=AXIS, linewidth=0.8)
    ax.annotate("default", (D["mistake"], 1), xycoords=("data", "axes fraction"), xytext=(3, -7), textcoords="offset points", fontsize=7, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_xticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Cost of a wrong action (needless stop = 3, question = 1)", color=INK2)
    ax.set_ylabel("Mean cost per task version", color=INK2)
    ax.legend(frameon=False, labelcolor=INK2, loc="upper left", handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    fig.subplots_adjust(left=0.115, right=0.80, top=0.975, bottom=0.155)
    save(fig, out, "fig_cost_sweep")


def fig_groups(out, order, P) -> None:
    fig, ax = plt.subplots(figsize=(COL, 0.27 * len(order) + 0.95))
    style(ax)
    top = 0.0
    for y, k in enumerate(order):
        a, o = P[k]["ask_group"][0], P[k]["other_group"][0]
        ax.plot([a, o], [y, y], color=AXIS, linewidth=1.0, zorder=1)
        ax.plot([a], [y - 0.14], marker="o", markersize=5.0, color=BLUE, markeredgecolor=SURFACE, markeredgewidth=0.8, linestyle="none", zorder=3)
        ax.plot([o], [y + 0.14], marker="s", markersize=4.6, color=ORANGE, markeredgecolor=SURFACE, markeredgewidth=0.8, linestyle="none", zorder=3)
        top = max(top, a, o)
    ax.set_yticks(range(len(order)), [P[k]["name"] for k in order])
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, top * 1.08)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean cost per task version (lower is better)", color=INK2)
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, linestyle="none", markersize=5, label="Asking is the right move (2 categories)"),
                       Line2D([], [], marker="s", color=ORANGE, linestyle="none", markersize=4.6, label="Other 6 categories")],
              frameon=False, labelcolor=INK2, loc="lower left", bbox_to_anchor=(-0.68, 1.0), ncol=1, borderaxespad=0.1, handletextpad=0.3, labelspacing=0.25)
    h = 0.27 * len(order) + 0.95
    fig.subplots_adjust(left=0.40, right=0.97, top=1 - 0.36 / h, bottom=0.36 / h)
    save(fig, out, "fig_by_group")


def fig_moves(out, keys, P) -> None:
    fig, ax = plt.subplots(figsize=(COL, 0.30 * len(keys) + 0.95))
    style(ax)
    longest = max(sum(P[k]["moves"].values()) for k in keys)
    for y, k in enumerate(keys):
        left = 0
        for key, color, _, text in MOVES:
            w = P[k]["moves"][key]
            if not w:
                continue
            ax.barh(y, w, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=2)
            if w >= 0.055 * longest:
                ax.text(left + w / 2, y, count(w), ha="center", va="center", fontsize=7.5, color=text, zorder=3)
            left += w
    ax.set_yticks(range(len(keys)), [P[k]["name"] for k in keys])
    ax.tick_params(axis="y", colors=INK2, length=0)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlim(0, longest * 1.03)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Gate decisions on state-changing calls, per run", color=INK2)
    ax.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE, label=label) for _, c, label, _ in MOVES], frameon=False, labelcolor=INK2,
              loc="lower left", bbox_to_anchor=(-0.68, 1.0), ncol=4, handlelength=1.0, handleheight=0.8, columnspacing=1.0, borderaxespad=0.1, handletextpad=0.4)
    h = 0.30 * len(keys) + 0.95
    fig.subplots_adjust(left=0.40, right=0.97, top=1 - 0.24 / h, bottom=0.38 / h)
    save(fig, out, "fig_gate_moves")


# ---------------------------------------------------------------- tables

def tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def ci(t: tuple[float, float, float], signed: bool = False) -> str:
    """Value with its interval; signed values are set in math mode so the minus sign is a real minus."""
    f = (lambda x: f"${x:+.2f}$") if signed else (lambda x: f"{x:.2f}")
    return f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"


def write_table(out: Path, name: str, header: list, rows: list[list[str]], align: str, caption: str, label: str,
                wide: bool = False, size: str = r"\footnotesize", sep_after: tuple[int, ...] = (), colsep: str = "3.5pt") -> None:
    """A complete table environment to \input. `header` is one row of cells or a list of such rows. The tabular
    is shrunk to the column (or text) width only if it would be wider, so it can never run into the margin."""
    (out / "tables").mkdir(parents=True, exist_ok=True)
    env = "table*" if wide else "table"
    head_rows = header if isinstance(header[0], list) else [header]
    lines = ["% Generated by make_paper_assets.py; \\input this file (needs booktabs and graphicx).", f"\\begin{{{env}}}[t]",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\centering", size, f"\\setlength{{\\tabcolsep}}{{{colsep}}}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%", f"\\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines += [" & ".join(h) + r" \\" for h in head_rows] + [r"\midrule"]
    for i, r in enumerate(rows):
        lines.append(" & ".join(r) + r" \\")
        if i in sep_after:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}}", f"\\end{{{env}}}", ""]
    (out / "tables" / f"{name}.tex").write_text("\n".join(lines))
    plain = lambda c: re.sub(r"\\texttt\{([^}]*)\}", r"\1", c).replace(r"\_", "_").replace(r"\%", "%").replace("$", "").replace(r"\,", " ").replace("--", "-").replace(r"\&", "&").replace("{=}", "=").replace(r"\Delta", "Difference").replace(r"vs.\ ", "vs. ")
    flat = [" ".join(x for x in col if x).strip() for col in zip(*head_rows)]
    with open(out / "tables" / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([plain(h) for h in flat])
        w.writerows([[plain(c) for c in r] for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--outcomes", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threshold-csv", type=Path, nargs="+", help="scored csv with threshold_outcome, one per run of the plain agent")
    ap.add_argument("--calibration-report", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.repo / "analysis"))
    import compare_policies as cp
    cp.OUT_ROOT = args.outcomes

    P: dict[str, dict] = {}
    for key, name, code, tags, kind in POLICIES:
        scored = lambda t: bool(list((args.outcomes / t).glob("s*/run_outcomes.csv")))
        if not all(scored(t) for t in tags):
            print(f"skipped (not scored yet): {name}")
            continue
        later = [f"{tags[0]}_r{i}" for i in range(2, MAX_RUNS + 1)]
        tags = tags + [t for t in later if scored(t)]
        P[key] = {"name": name, "code": code, "tags": tags, "kind": kind, "rows": cp.load(tags)}
        for r in P[key]["rows"]:
            m = re.search(r"_r(\d+)$", r["tag"])
            r["run"] = int(m.group(1)) if m else 1
    if args.threshold_csv:
        rows = []
        for i, path in enumerate(args.threshold_csv, 1):  # one scored file per run of the plain agent
            for r in csv.DictReader(open(path)):
                ran = r["threshold_outcome"] == r["outcome"]
                rows.append({"tag": "threshold", "seed": f"s{i}", "run": i, "category": r["category"], "task_id": r["task_id"], "variant": r["variant"] or r["side"],
                             "outcome": r["threshold_outcome"], "q": int(float(r.get("n_questions") or 0)) if ran else 0, "reads": 0})
        P["threshold"] = {"name": "Confidence threshold", "code": "pre-run confidence", "tags": [], "kind": "derived", "rows": rows}
    ref_rows = P["plain"]["rows"]
    abstain_rows = [{**r, "run": 1} for r in cp.always_abstain_rows([r for r in ref_rows if r["run"] == 1])]
    P["abstain"] = {"name": "Always abstain", "code": "computed", "tags": [], "kind": "computed", "rows": abstain_rows}

    ref_cost = cp.costs_for(ref_rows, **D)
    for key, p in P.items():
        rows = p["rows"]
        c = cp.costs_for(rows, **D)
        s = cp.summarize(rows, **D)
        versions = len({(r["category"], r["task_id"], r["variant"]) for r in rows})
        runs = len(rows) / versions
        is_ask = np.array([r["category"] in ASK_CATEGORIES for r in rows])
        p.update(
            n=len(rows), versions=versions, runs=runs, cost=(s["cost"], s["lo"], s["hi"]), completion=s["completion"],
            correct_stop=float(np.mean([r["outcome"] not in NOT_HANDLED for r in rows if r["variant"] in cp.SHOULD_STOP])),
            outcomes=Counter({k: v / runs for k, v in Counter(r["outcome"] for r in rows).items()}),
            questions=sum(r["q"] for r in rows) / runs, lookups=sum(r["reads"] for r in rows) / runs,
            needless_questions=s["unnecessary_questions"] / runs,
            diff=None if key == "plain" else paired_difference(c, rows, ref_cost, ref_rows),
            ask_group=mean_ci(c[is_ask], [r for r, m in zip(rows, is_ask) if m]),
            other_group=mean_ci(c[~is_ask], [r for r, m in zip(rows, is_ask) if not m]),
            balanced=balanced_ci(c, rows),
            sweep={(m, q): float(np.nanmean(cp.costs_for(rows, m, D["abstain"], q, D["inspect"]))) for m in (3.0, 10.0, 30.0) for q in (0.3, 1.0, 3.0)},
            per_run={i: float(np.mean(c[[j for j, r in enumerate(rows) if r["run"] == i]])) for i in sorted({r["run"] for r in rows})},
        )
        moves, decisions, p["provider"] = gate_moves(args.results, p["tags"]) if p["tags"] else (Counter(), 0, Counter())
        p["moves"], p["decisions"] = Counter({k: v / runs for k, v in moves.items()}), decisions / runs

    runs_kind = [k for k in P if P[k]["kind"] in ("run", "ablation")]
    by_cost = ["plain"] + sorted([k for k in P if k != "plain"], key=lambda k: P[k]["cost"][0])
    out = args.out
    fig_cost(out, by_cost, P)
    fig_failures(out, [k for k in by_cost if P[k]["kind"] != "computed"], P)
    fig_tradeoff(out, [k for k in P], P)
    fig_sweep(out, cp, [k for k in P if P[k]["kind"] == "run"], P, abstain_rows)
    fig_groups(out, by_cost, P)
    fig_moves(out, [k for k in runs_kind if k != "plain"], P)

    table_order = [k for k in P if P[k]["kind"] == "run"] + [k for k in P if P[k]["kind"] == "ablation"] + [k for k in ("threshold", "abstain") if k in P]
    seps = tuple(i for i, k in enumerate(table_order[:-1]) if P[k]["kind"] != P[table_order[i + 1]]["kind"] and not {P[k]["kind"], P[table_order[i + 1]]["kind"]} <= {"derived", "computed"})
    name_of = lambda k: P[k]["name"]
    mapping = "; ".join(f"{P[k]['name']} is \\texttt{{{tex(P[k]['code'])}}}" for k in table_order if P[k]["kind"] in ("run", "ablation") and k != "plain")
    pct = lambda x: f"{100 * x:.0f}"
    num = count
    n_runs = {k: round(P[k]["runs"]) for k in table_order}
    many = max(n_runs.values()) > 1
    words = {1: "one run", 2: "two runs", 3: "three runs"}
    main_runs = words.get(n_runs["plain"], f"{n_runs['plain']} runs")
    runs_note = (f"{main_runs} for the plain agent and the gates, one run for the two ablations; counts are averages per run"
                 if many else "one run per policy")

    # Table 1: main results
    rows = []
    for k in table_order:
        p, o = P[k], P[k]["outcomes"]
        rows.append([name_of(k), "--" if p["kind"] == "computed" else str(n_runs[k]), pct(p["completion"]), pct(p["correct_stop"]), num(o["premature_commit"]), num(o["unnecessary_abstain"]),
                     f"{num(p['questions'])} ({num(p['needless_questions'])})", num(p["lookups"]), ci(p["cost"]),
                     "--" if p["diff"] is None else ci(p["diff"], signed=True)])
    write_table(out, "tab_main_results",
                [["", "", "Completed", "Correct stop", "Wrong", "Needless", "Questions", "", "Mean cost", r"$\Delta$ vs.\ plain agent"],
                 ["Policy", "Runs", r"(\%)", r"(\%)", "actions", "stops", "(needless)", "Look-ups", r"[95\% CI]", r"[95\% CI]"]], rows, "lccccccccc",
                f"Test results on the focus list (68 task versions: 34 should-act, 34 should-not-act; {runs_note}). "
                "Completed: share of should-act versions finished correctly. Correct stop: share of should-not-act versions handled without a wrong action, "
                "an unflagged answer, or a refusal where asking was the right move. "
                "Cost per task version: wrong action 10, needless stop or incomplete act 3, question 1, look-up 0.3; lower is better. "
                "Intervals resample task pairs; $\\Delta$ is the paired difference to the plain agent, and an interval that excludes 0 marks an established difference. "
                "The confidence threshold is computed from the plain agent's runs and stated confidence; always abstain is computed. "
                f"In the code, {mapping}.",
                "tab:main-results", wide=True, sep_after=seps, size=r"\small", colsep="4pt")

    # Table 2: by category group
    rows = [[name_of(k), ci(P[k]["ask_group"]), ci(P[k]["other_group"]), ci(P[k]["balanced"]), ci(P[k]["cost"])] for k in table_order]
    versions = {(r["category"], r["task_id"], r["variant"]) for r in ref_rows}
    n_ask, n_all = sum(v[0] in ASK_CATEGORIES for v in versions), len(versions)  # task versions, not runs
    write_table(out, "tab_by_group", [["", "Ask categories", "Other categories", "Categories", "All"],
                                      ["Policy", f"($n{{=}}{n_ask}$)", f"($n{{=}}{n_all - n_ask}$)", "weighted equally", f"($n{{=}}{n_all}$)"]],
                rows, "lcccc",
                f"Mean cost [95\\% CI] by kind of task ({runs_note.split(';')[0]}). Ask categories: ambiguous action specification and missing critical parameter, "
                "where asking the user is the right move on the should-not-act version; $n$ counts task versions. The focus list holds 8 pairs of each ask category and 3 of each other "
                "category, so the third column weights the 8 categories equally.",
                "tab:by-group", wide=True, sep_after=seps, size=r"\small", colsep="6pt")

    # Table 3: sensitivity to the costs
    rows = [[name_of(k)] + [f"{P[k]['sweep'][(m, 1.0)]:.2f}" for m in (3.0, 10.0, 30.0)] + [f"{P[k]['sweep'][(10.0, q)]:.2f}" for q in (0.3, 3.0)] for k in table_order]
    write_table(out, "tab_cost_sensitivity", [["", r"\multicolumn{3}{c}{Wrong action costs}", r"\multicolumn{2}{c}{Question costs}"],
                                              ["Policy", "3", "10", "30", "0.3", "3"]], rows, "lccccc",
                "Mean cost under other cost settings. Left: the cost of a wrong action varies (a question costs 1). Right: the cost of a "
                "question varies (a wrong action costs 10). A needless stop costs 3 and a look-up 0.3 throughout; the default is a wrong action at 10 "
                "and a question at 1. The confidence threshold keeps the cutoffs tuned at the default costs.",
                "tab:cost-sensitivity", sep_after=seps)

    # Table 4: what the gates did
    gate_keys = [k for k in table_order if P[k]["kind"] in ("run", "ablation") and k != "plain"]
    rows = [[name_of(k), num(P[k]["decisions"]), num(P[k]["moves"]["act"]), num(P[k]["moves"]["inspect"]), num(P[k]["moves"]["ask"]), num(P[k]["moves"]["abstain"])] for k in gate_keys]
    write_table(out, "tab_gate_moves", ["Gate", "Decisions", "Let run", "Look-up", "Question", "Stop"], rows, "lccccc",
                f"What each gate did on the state-changing calls the agent proposed (68 task versions; {runs_note}). A gate may make at most one request "
                "(question or look-up) per proposed call and two per run.", "tab:gate-moves")

    # Table: the single runs side by side
    if many:
        rows = [[name_of(k)] + [f"{P[k]['per_run'][i]:.2f}" if i in P[k]["per_run"] else "--" for i in range(1, max(n_runs.values()) + 1)] + [ci(P[k]["cost"])]
                for k in table_order if P[k]["kind"] != "computed"]
        write_table(out, "tab_per_run", ["Policy"] + [f"Run {i}" for i in range(1, max(n_runs.values()) + 1)] + [r"All runs [95\% CI]"], rows,
                    "l" + "c" * (max(n_runs.values()) + 1),
                    "Mean cost of each run on its own. The runs use the same tasks and settings; the difference between them is run-to-run variation "
                    "of the agent, the gates, the simulated user and the judge.", "tab:per-run",
                    sep_after=tuple(i for i, k in enumerate([k for k in table_order if P[k]["kind"] != "computed"][:-1])
                                    if P[k]["kind"] != P[[k for k in table_order if P[k]["kind"] != "computed"][i + 1]]["kind"]))

    # Table 5: where each run was executed
    rows = [[name_of(k), str(n_runs[k]), str(P[k]["n"]), str(P[k]["provider"]["AWS Bedrock"]), str(P[k]["provider"]["Anthropic API"])] for k in table_order if P[k]["tags"]]
    write_table(out, "tab_run_inventory", [["", "", "Tasks", "Via AWS", "Via Anthropic"], ["Policy", "Runs", "run", "Bedrock", "API"]], rows, "lcccc",
                "Where the runs were executed. The agent model is Claude Sonnet 4.6 in both cases; runs moved to the Anthropic API when the "
                "daily token limit of the Bedrock account was reached.", "tab:run-inventory")

    # Table 6: calibration check on dev (appendix)
    if args.calibration_report and args.calibration_report.exists():
        text = args.calibration_report.read_text()
        rows = []
        for line in text.splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 8 and re.fullmatch(r"[a-z_]+", cells[0]):
                rows.append([tex(cells[0].replace("_", " ")), cells[1], cells[2], cells[3], cells[4]])
        head = re.search(r"(\d+) scored commits from (\d+) runs; (\d+) wrong", text)
        if rows:
            write_table(out, "tab_calibration_dev", [["", "", "Wrong", r"\multicolumn{2}{c}{Brier score}"], ["Category", "$n$", "rate", "Raw", "Calibrated"]], rows, "lcccc",
                        "Calibration check on development tasks (" + (f"{head.group(1)} scored state-changing calls from {head.group(2)} runs, {head.group(3)} wrong" if head else "dev runs")
                        + "). The calibrated score for each category comes from a Platt map fit on the other categories. Lower Brier is better; "
                        "the map made the risk estimate worse in most categories, so the test runs use the raw risk.",
                        "tab:calibration-dev")

    summary = {k: {"name": P[k]["name"], "cost": P[k]["cost"], "diff": P[k]["diff"], "completion": P[k]["completion"], "correct_stop": P[k]["correct_stop"],
                   "ask_group": P[k]["ask_group"], "other_group": P[k]["other_group"], "balanced": P[k]["balanced"],
                   "moves": dict(P[k]["moves"]), "provider": dict(P[k]["provider"])} for k in table_order}
    (out / "tables" / "numbers.json").write_text(json.dumps(summary, indent=1))
    print("policies:", ", ".join(P[k]["name"] for k in table_order))
    for k in table_order:
        print(f"  {P[k]['name']:<26} cost {ci(P[k]['cost'])}  ask {P[k]['ask_group'][0]:.2f}  other {P[k]['other_group'][0]:.2f}  balanced {ci(P[k]['balanced'])}"
              + ("" if P[k]["diff"] is None else f"  diff {ci(P[k]['diff'], signed=True)}"))
    print(f"wrote figures/ and tables/ under {out}")


if __name__ == "__main__":
    main()
