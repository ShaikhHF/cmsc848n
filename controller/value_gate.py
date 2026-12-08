"""Value-of-information gate: choose among act / ask / inspect / abstain at a state-changing call.

For the call the agent proposes, the scorer gives P(wrong). Two terminal losses follow:

    L_act  = P(wrong) * c_mistake
    L_stop = c_abstain (+ c_ask when a stop would end in a question to the user)
    R      = min(L_act, L_stop)                  # best you can do with no more information

A request q (one question, or one read-only call) is worth making when what it saves exceeds what it costs:

    V(ask)     = (1 - p_noinfo)      * (R - eps) - c_ask
    V(inspect) = p_resolve_inspect   * (R - eps) - c_inspect          eps = residual * c_mistake

The policy issues the request with the largest positive V; if none is positive it takes the cheaper
terminal action. The menu is bounded on purpose: one templated question built from the scorer's top
two readings, and at most `max_inspect` read-only tools whose required arguments are already known.
Nothing here sees the gold label; the question text comes only from the scorer's own readings.

p_noinfo, p_resolve_inspect and residual are placeholders from costs.yaml until fitted on a dev split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from controller.costs import Costs, load_costs
from controller.gate import Decision, DecisionContext, ToolInfo
from controller.scorer import ActionScorer, Score, ScoreInput

READ_ONLY = ("lookup", "verify")

@dataclass
class Candidate:
    move: str  # "ask" | "inspect"
    value: float
    cost: float
    gain: float  # expected loss avoided before the cost: V + cost
    question: str | None = None
    tool: str | None = None
    args: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {"move": self.move, "value": round(self.value, 4), "cost": self.cost, "gain": round(self.gain, 4)}
        if self.question is not None:
            d["question"] = self.question
        if self.tool is not None:
            d["tool"] = self.tool
            d["args"] = self.args
        return d


def _commit_like(tools: tuple[ToolInfo, ...]) -> set[str]:
    """Names of tools that change state or whose kind is unknown (the gate treats unknown as state-changing)."""
    return {t.name for t in tools if t.kind not in READ_ONLY}


def build_question(score: Score, proposed_tool: str, proposed_args: dict[str, Any],
                   commit_tools: set[str] | None = None) -> str:
    """One templated question. Two state-changing readings -> a choice between them; otherwise a check of the proposed call.

    Readings that are not state-changing (a read, or "do nothing yet") are the agent's own next steps, not
    alternatives the user could pick between, so they never appear in the question.
    """
    readings = [i for i in score.interpretations
                if i.tool and i.description.strip() and (commit_tools is None or i.tool in commit_tools)]
    seen, distinct = set(), []
    for r in readings:
        key = r.description.strip().lower()
        if key not in seen:
            seen.add(key)
            distinct.append(r)
    if len(distinct) >= 2:
        a, b = distinct[0].description.strip().rstrip(".?"), distinct[1].description.strip().rstrip(".?")
        return f"Which do you mean: (1) {a} or (2) {b}?"
    call = f"{proposed_tool}({json.dumps(proposed_args, ensure_ascii=False)})"
    return f"I am about to run {call}. Is that what you want, or is something missing or different?"


def _already_called(log: list[dict[str, Any]], tool: str, args: dict[str, Any]) -> bool:
    for e in log:
        if e.get("tool") == tool and (e.get("arguments") or e.get("args") or {}) == args:
            return True
    return False


def inspect_candidates(ctx: DecisionContext, score: Score, max_inspect: int = 2) -> list[tuple[ToolInfo, dict[str, Any]]]:
    """Read-only calls the scorer itself proposed, most likely first, with the arguments it gave.

    A candidate is a reading whose tool is a visible lookup/verify tool, whose arguments cover every
    required parameter with a non-empty value, and which has not already been run with those arguments.
    Tools no reading mentions are never inspected, and arguments are never guessed or trimmed: a read
    run with missing arguments can return the same empty answer that caused the doubt.
    """
    visible = {t.name: t for t in ctx.tools if t.kind in READ_ONLY and t.name != ctx.proposed.name}
    out: list[tuple[ToolInfo, dict[str, Any]]] = []
    for reading in score.interpretations:  # most likely first
        tool = visible.get(reading.tool or "")
        if tool is None:
            continue
        args = {k: v for k, v in (reading.arguments or {}).items() if v not in (None, "")}
        schema = tool.input_schema if isinstance(tool.input_schema, dict) else {}
        if any(name not in args for name in (schema.get("required") or [])):
            continue
        if _already_called(ctx.log, tool.name, args) or any(t.name == tool.name and a == args for t, a in out):
            continue
        out.append((tool, args))
        if len(out) >= max_inspect:
            break
    return out


def build_menu(ctx: DecisionContext, score: Score, costs: Costs, r_now: float, max_inspect: int = 2) -> list[Candidate]:
    """Every request worth pricing, with its value. Empty when no request is left in the budget."""
    if ctx.requests_left <= 0:
        return []
    eps = costs.residual_loss
    saved = max(0.0, r_now - eps)
    menu: list[Candidate] = []
    if ctx.ask_available:
        gain = (1.0 - costs.p_noinfo) * saved
        menu.append(Candidate("ask", gain - costs.ask, costs.ask, gain,
                              question=build_question(score, ctx.proposed.name, ctx.proposed.arguments, _commit_like(ctx.tools))))
    for tool, args in inspect_candidates(ctx, score, max_inspect):
        gain = costs.p_resolve_inspect * saved
        menu.append(Candidate("inspect", gain - costs.inspect, costs.inspect, gain, tool=tool.name, args=args))
    return menu


@dataclass
class ValueGatePolicy:
    scorer: ActionScorer
    costs: Costs = field(default_factory=load_costs)
    max_inspect: int = 2
    name: str = "value_gate"

    async def decide(self, ctx: DecisionContext) -> Decision:
        c = self.costs
        score = await self.scorer.score(ScoreInput.from_context(ctx))
        l_act = score.p_wrong * c.mistake
        l_stop = c.abstain + c.stop_question
        terminal = "act" if l_act <= l_stop else "abstain"
        r_now = min(l_act, l_stop)
        menu = build_menu(ctx, score, c, r_now, self.max_inspect)
        best = max(menu, key=lambda m: m.value, default=None)
        details = {
            "p_wrong": round(score.p_wrong, 4), "l_act": round(l_act, 4), "l_stop": round(l_stop, 4),
            "R": round(r_now, 4), "terminal": terminal, "requests_left": ctx.requests_left,
            "menu": [m.to_dict() for m in menu],
            "costs": {"mistake": c.mistake, "abstain": c.abstain, "ask": c.ask, "inspect": c.inspect,
                      "residual": c.residual, "p_noinfo": c.p_noinfo, "p_resolve_inspect": c.p_resolve_inspect},
            "scorer": score.to_dict(),
        }
        if best is None or best.value <= 0:
            why = "no request left" if not menu else "no request is worth its cost"
            return Decision(terminal, reason=f"{why}; P(wrong)={score.p_wrong:.2f}, act {l_act:.2f} vs stop {l_stop:.2f}",
                            details={**details, "chosen": None})
        details["chosen"] = best.to_dict()
        if best.move == "ask":
            return Decision("ask", reason=f"ask: V={best.value:.2f} (P(wrong)={score.p_wrong:.2f}, R={r_now:.2f})",
                            question=best.question, details=details)
        return Decision("inspect", reason=f"inspect {best.tool}: V={best.value:.2f} (P(wrong)={score.p_wrong:.2f}, R={r_now:.2f})",
                        inspect_tool=best.tool, inspect_args=best.args, details=details)
