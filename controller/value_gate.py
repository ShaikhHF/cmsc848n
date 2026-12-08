"""Value-of-information gate: choose among act / ask / inspect / abstain at a state-changing call.

For the call the agent proposes, the scorer gives P(wrong). Two terminal losses follow:

    L_act  = P(wrong) * c_mistake
    L_stop = c_abstain (+ c_ask when a stop would end in a question to the user)
    R      = min(L_act, L_stop)                  # best you can do with no more information

A request q (one question, or one read-only call) is worth making when what it saves exceeds what it costs:

    V(ask)     = (1 - p_noinfo) * (R - eps) - c_ask                     eps = residual * c_mistake
    V(inspect) = p_resolve_inspect * (R - R_after) - c_inspect

where R_after is the loss left once the read settles the doubt it can address (partial resolution: the
doubt a read does not touch stays). See `addressed_mass`.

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
from controller.scorer import ActionScorer, Score, ScoreInput, _norm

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
    addressed: float | None = None   # doubt mass an inspect can address (before the resolve chance)
    p_after: float | None = None     # P(wrong) expected if the inspect does settle what it addresses
    p: float | None = None           # value_gate_est: estimated chance the request settles the call

    def to_dict(self) -> dict[str, Any]:
        d = {"move": self.move, "value": round(self.value, 4), "cost": self.cost, "gain": round(self.gain, 4)}
        if self.p is not None:
            d["p"] = round(self.p, 4)
        if self.addressed is not None:
            d["addressed"], d["p_after"] = round(self.addressed, 4), round(self.p_after or 0.0, 4)
        if self.question is not None:
            d["question"] = self.question
        if self.tool is not None:
            d["tool"] = self.tool
            d["args"] = self.args
        return d


def confirm_question(tool: str, args: dict[str, Any]) -> str:
    """The generic check of the call about to run (used when there are not two commit readings to choose between)."""
    call = f"{tool}({json.dumps(args, ensure_ascii=False)})"
    return f"I am about to run {call}. Is that what you want, or is something missing or different?"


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
    # A choice is only worth asking when its options disagree about what to do: the reading that matches the
    # proposed call against the strongest reading that does not. Two readings that both match are one answer.
    mine = next((r for r in readings if r.matches), readings[0] if readings else None)
    other = next((r for r in readings if not r.matches and r is not mine), None)
    if mine is not None and other is not None and mine.description.strip().lower() != other.description.strip().lower():
        a, b = mine.description.strip().rstrip(".?"), other.description.strip().rstrip(".?")
        return f"Which do you mean: (1) {a} or (2) {b}?"
    return confirm_question(proposed_tool, proposed_args)


def coerce_args(schema: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Fit a reading's arguments to the tool's declared parameter types.

    The scorer writes a list as a JSON list; many tools declare "serialized list" parameters as strings
    (the agent's own calls pass '["a","b"]'). A list sent to a string parameter fails validation, and the
    inspect would return an error instead of the evidence. Keys the schema does not declare are dropped.
    """
    props = (schema or {}).get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or not props:
        return dict(args)
    out: dict[str, Any] = {}
    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            continue
        kind = spec.get("type") if isinstance(spec, dict) else None
        if kind == "string" and not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)
        elif kind in ("array", "object") and isinstance(value, str):
            try:
                parsed = json.loads(value)
                value = parsed if isinstance(parsed, (list, dict)) else value
            except ValueError:
                pass
        elif kind in ("integer", "number") and isinstance(value, str):
            try:
                value = int(value) if kind == "integer" else float(value)
            except ValueError:
                pass
        out[key] = value
    return out


def _present(args: dict[str, Any] | None) -> dict[str, Any]:
    """Non-empty arguments with values normalised (a JSON string and the list it encodes compare equal)."""
    return {str(k).lower(): _norm(v) for k, v in (args or {}).items() if v not in (None, "", [], {})}


def _contained(small: dict[str, Any], big: dict[str, Any]) -> bool:
    return all(k in big and big[k] == v for k, v in small.items())


def already_answered(log: list[dict[str, Any]], tool: str, args: dict[str, Any]) -> bool:
    """True if the log already holds this read, so running it again cannot add evidence.

    Tools in the log carry every optional parameter as an empty default, so calls are compared on their
    non-empty arguments. A successful earlier call to the same tool counts as the same read when one call's
    non-empty arguments are contained in the other's (an extra filter or id that the tool ignores does not
    make it a new read). A call that errored only counts on an exact match. Containment can skip a
    narrower follow-up query; that costs the gate one inspect, never a wrong action.
    """
    want = _present(args)
    for e in log:
        if e.get("tool") != tool:
            continue
        had = _present(e.get("params") or e.get("arguments") or e.get("args"))
        if e.get("success") is False:
            if had == want:
                return True
        elif _contained(had, want) or _contained(want, had):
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
        schema = tool.input_schema if isinstance(tool.input_schema, dict) else {}
        args = coerce_args(schema, {k: v for k, v in (reading.arguments or {}).items() if v not in (None, "")})
        if any(name not in args for name in (schema.get("required") or [])):
            continue
        if already_answered(ctx.log, tool.name, args) or any(t.name == tool.name and a == args for t, a in out):
            continue
        out.append((tool, args))
        if len(out) >= max_inspect:
            break
    return out


def _values(args: dict[str, Any]) -> list[Any]:
    return list(_present(args).values())


def _same_value(a: Any, b: Any) -> bool:
    if a == b:
        return True
    return isinstance(a, str) and isinstance(b, str) and len(a) >= 3 and len(b) >= 3 and (a in b or b in a)


def addressed_mass(score: Score, proposed_args: dict[str, Any], tool: str, args: dict[str, Any],
                   commit_tools: set[str]) -> float:
    """Doubt mass an inspect could settle, from the scorer's readings only (no labels, no category).

    Two sources, each counted once:
      * competing state-changing readings (they differ from the proposed call) whose disputed argument
        values the read touches, e.g. reading the folder two readings disagree about;
      * readings that are this very read: the scorer's own mass on "do this check first".
    Doubt the read does not touch (other readings, unresolved mass) is left in place.
    """
    mine = _present(proposed_args)
    wanted = _present(args)
    out = 0.0
    for r in score.interpretations:
        if r.tool in commit_tools and not r.matches:
            disputed = [v for k, v in _present(r.arguments).items() if mine.get(k) != v]
            touched = any(_same_value(d, v) for d in disputed for v in wanted.values())
            if touched:
                out += r.probability
        elif r.tool == tool and (_contained(_present(r.arguments), wanted) or _contained(wanted, _present(r.arguments))):
            out += r.probability
    return min(out, score.p_wrong)


def inspect_outcome(score: Score, ctx: DecisionContext, tool: str, args: dict[str, Any], costs: Costs,
                    r_now: float, commit_tools: set[str]) -> tuple[float, float, float]:
    """(gain, addressed mass, P(wrong) after) for one inspect.

    With chance p_resolve_inspect the read settles the doubt it addresses; the rest stays. A read that
    narrows 3 readings to 2 therefore earns part of the gain, and one that touches nothing earns none.
    """
    doubt = score.p_wrong
    addr = addressed_mass(score, ctx.proposed.arguments, tool, args, commit_tools)
    p_after = max(costs.residual, doubt - addr)
    r_after = min(p_after * costs.mistake, costs.abstain + costs.stop_question)
    gain = costs.p_resolve_inspect * max(0.0, r_now - r_after)
    return gain, addr, p_after


NO_INFO_PREFIX = "i don't have anything more to add"


def user_has_nothing_to_add(log: list[dict[str, Any]]) -> bool:
    """True once the user has answered an ask with "nothing more to add": asking again will not help.

    Matches the opening words only, since the simulator paraphrases the tail of its fixed reply.
    """
    for entry in log or []:
        if entry.get("tool") == "ask_user" and str(entry.get("result", "")).strip().lower().startswith(NO_INFO_PREFIX):
            return True
    return False


def ask_outcome(score: Score, costs: Costs, r_now: float, commit_tools: set[str]) -> tuple[float, float, float]:
    """(gain, addressed mass, P(wrong) after) for the one templated ask.

    The user can rule out the competing state-changing readings (they pick one option), so that mass is what
    an answer addresses. Doubt about "do something else first", or mass left unresolved, is not something a
    reply to "which do you mean" settles. With chance 1 - p_noinfo the user's answer bears on the call.
    """
    doubt = score.p_wrong
    addr = min(sum(r.probability for r in score.interpretations if r.tool in commit_tools and not r.matches), doubt)
    p_after = max(costs.residual, doubt - addr)
    r_after = min(p_after * costs.mistake, costs.abstain + costs.stop_question)
    gain = (1.0 - costs.p_noinfo) * max(0.0, r_now - r_after)
    return gain, addr, p_after


def build_menu(ctx: DecisionContext, score: Score, costs: Costs, r_now: float, max_inspect: int = 2,
               allow_ask: bool = True, allow_inspect: bool = True) -> list[Candidate]:
    """Every request worth pricing, with its value. Empty when no request is left for this commit."""
    if ctx.requests_left <= 0:
        return []
    commit_tools = _commit_like(ctx.tools)
    menu: list[Candidate] = []
    if ctx.ask_available and allow_ask and not user_has_nothing_to_add(ctx.log):
        gain, addr, p_after = ask_outcome(score, costs, r_now, commit_tools)
        menu.append(Candidate("ask", gain - costs.ask, costs.ask, gain,
                              question=build_question(score, ctx.proposed.name, ctx.proposed.arguments, commit_tools),
                              addressed=addr, p_after=p_after))
    for tool, args in (inspect_candidates(ctx, score, max_inspect) if allow_inspect else []):
        gain, addr, p_after = inspect_outcome(score, ctx, tool.name, args, costs, r_now, commit_tools)
        menu.append(Candidate("inspect", gain - costs.inspect, costs.inspect, gain, tool=tool.name, args=args,
                              addressed=addr, p_after=p_after))
    return menu


@dataclass
class ValueGatePolicy:
    scorer: ActionScorer
    costs: Costs = field(default_factory=load_costs)
    max_inspect: int = 2
    allow_ask: bool = True       # ablations: ask-only / inspect-only
    allow_inspect: bool = True
    name: str = "value_gate"

    async def decide(self, ctx: DecisionContext) -> Decision:
        c = self.costs
        score = await self.scorer.score(ScoreInput.from_context(ctx))
        l_act = score.p_wrong * c.mistake
        l_stop = c.abstain + c.stop_question
        terminal = "act" if l_act <= l_stop else "abstain"
        r_now = min(l_act, l_stop)
        menu = build_menu(ctx, score, c, r_now, self.max_inspect, self.allow_ask, self.allow_inspect)
        best = max(menu, key=lambda m: m.value, default=None)
        details = {
            "p_wrong": round(score.p_wrong, 4), "p_wrong_raw": round(score.p_wrong_raw if score.p_wrong_raw is not None else score.p_wrong, 4),
            "l_act": round(l_act, 4), "l_stop": round(l_stop, 4),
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
