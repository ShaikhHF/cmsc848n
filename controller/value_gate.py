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
import re
from dataclasses import dataclass, field
from typing import Any

from controller.costs import Costs, load_costs
from controller.gate import Decision, DecisionContext, ToolInfo
from controller.scorer import ActionScorer, Score, ScoreInput

READ_ONLY = ("lookup", "verify")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset({"the", "a", "an", "of", "to", "and", "or", "for", "my", "me", "in", "on", "is", "it", "this", "that"})


def tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower().replace("_", " ").replace(".", " ")) if w not in _STOP}


@dataclass
class Candidate:
    move: str  # "ask" | "inspect"
    value: float
    cost: float
    gain: float  # expected loss avoided before the cost: V + cost
    question: str | None = None
    tool: str | None = None
    args: dict[str, Any] | None = None
    p: float | None = None  # chance the request settles the action (logged so decisions can be replayed)

    def to_dict(self) -> dict[str, Any]:
        d = {"move": self.move, "value": round(self.value, 4), "cost": self.cost, "gain": round(self.gain, 4)}
        if self.p is not None:
            d["p"] = round(self.p, 4)
        if self.question is not None:
            d["question"] = self.question
        if self.tool is not None:
            d["tool"] = self.tool
            d["args"] = self.args
        return d


def build_question(score: Score, proposed_tool: str, proposed_args: dict[str, Any]) -> str:
    """One templated question. Two readings -> a choice between them; otherwise a check of the proposed call."""
    readings = [i for i in score.interpretations if i.tool and i.description.strip()]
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


def fill_args(tool: ToolInfo, known: dict[str, Any]) -> dict[str, Any] | None:
    """Arguments for a read-only call, from values already known. None if a required one is missing.

    Optional parameters are left out. A parameter is filled only from a known value under the same name.
    """
    schema = tool.input_schema if isinstance(tool.input_schema, dict) else {}
    required = list(schema.get("required") or [])
    args = {}
    for name in required:
        if name not in known:
            return None
        args[name] = known[name]
    return args


def _already_called(log: list[dict[str, Any]], tool: str, args: dict[str, Any]) -> bool:
    for e in log:
        if e.get("tool") == tool and (e.get("params") or e.get("arguments") or e.get("args") or {}) == args:
            return True
    return False


def inspect_candidates(ctx: DecisionContext, score: Score, max_inspect: int = 2) -> list[tuple[ToolInfo, dict[str, Any]]]:
    """Up to `max_inspect` visible read-only tools that can run now, most related to the task first."""
    known: dict[str, Any] = {}
    for reading in reversed(score.interpretations):  # most likely reading wins on a clash
        known.update({k: v for k, v in (reading.arguments or {}).items() if v not in (None, "")})
    known.update({k: v for k, v in ctx.proposed.arguments.items() if v not in (None, "")})
    topic = tokens(ctx.instruction) | tokens(ctx.proposed.name)
    scored = []
    for tool in ctx.tools:
        if tool.kind not in READ_ONLY or tool.name == ctx.proposed.name:
            continue
        args = fill_args(tool, known)
        if args is None or _already_called(ctx.log, tool.name, args):
            continue
        overlap = len(topic & (tokens(tool.name) | tokens(tool.description)))
        scored.append((-overlap, tool.name, tool, args))
    scored.sort(key=lambda t: t[:2])
    return [(t, a) for _, _, t, a in scored[:max_inspect]]


def build_menu(ctx: DecisionContext, score: Score, costs: Costs, r_now: float, max_inspect: int = 2) -> list[Candidate]:
    """Every request worth pricing, with its value. Empty when no request is left in the budget."""
    if ctx.requests_left <= 0:
        return []
    eps = costs.residual_loss
    saved = max(0.0, r_now - eps)
    menu: list[Candidate] = []
    if ctx.ask_available:
        gain = (1.0 - costs.p_noinfo) * saved
        menu.append(Candidate("ask", gain - costs.ask, costs.ask, gain, p=1.0 - costs.p_noinfo,
                              question=build_question(score, ctx.proposed.name, ctx.proposed.arguments)))
    for tool, args in inspect_candidates(ctx, score, max_inspect):
        gain = costs.p_resolve_inspect * saved
        menu.append(Candidate("inspect", gain - costs.inspect, costs.inspect, gain, p=costs.p_resolve_inspect,
                              tool=tool.name, args=args))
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
