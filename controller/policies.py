"""Policies the gate can call. Plumbing policies, the act-only gate, and the value-of-information gate.

The real controller (scorer + loss model + V(q|h)) plugs in here later as a
class with `name` and `async def decide(ctx) -> Decision`. Nothing in the gate
changes when it does.
"""

from __future__ import annotations

import os
from typing import Callable

from controller.costs import load_costs
from controller.gate import Decision, DecisionContext
from controller.scorer import ActionScorer, ScoreInput


class AlwaysActPolicy:
    name = "always_act"

    async def decide(self, ctx: DecisionContext) -> Decision:
        return Decision("act", reason="always_act")


class AlwaysAbstainPolicy:
    name = "always_abstain"

    async def decide(self, ctx: DecisionContext) -> Decision:
        return Decision("abstain", reason="always_abstain")


class AlwaysAskPolicy:
    """Baseline: put one question to the user before every distinct commit, then act on the re-issued call.

    Without a scorer the question is the generic check of the call about to run. With one it is the
    templated "which do you mean" built from the scorer's top two readings (the same question value_gate
    would ask), so the baseline differs from value_gate only in always asking.
    """

    name = "always_ask"

    def __init__(self, scorer: ActionScorer | None = None):
        self.scorer = scorer

    async def decide(self, ctx: DecisionContext) -> Decision:
        from controller.value_gate import _commit_like, build_question, confirm_question

        if ctx.requests_left <= 0 or not ctx.ask_available:
            return Decision("act", reason="always_ask: no question left for this call")
        if self.scorer is None:
            q = confirm_question(ctx.proposed.name, ctx.proposed.arguments)
        else:
            from controller.scorer import ScoreInput

            score = await self.scorer.score(ScoreInput.from_context(ctx))
            q = build_question(score, ctx.proposed.name, ctx.proposed.arguments, _commit_like(ctx.tools))
        return Decision("ask", reason="always_ask", question=q)


class ScriptedPolicy:
    """Returns pre-set decisions in order, then `then` (default act). For tests."""

    name = "scripted"

    def __init__(self, decisions: list[Decision], then: Decision | None = None):
        self._queue = list(decisions)
        self._then = then or Decision("act", reason="script_exhausted")
        self.contexts: list[DecisionContext] = []

    async def decide(self, ctx: DecisionContext) -> Decision:
        self.contexts.append(ctx)
        return self._queue.pop(0) if self._queue else self._then


class ActGatePolicy:
    """Act when the expected cost of acting is no more than the cost of stopping; otherwise abstain.

    Never asks or inspects. Expected cost of acting is P(wrong) * c_mistake, from the scorer.
    Abstaining costs c_abstain. This is the first real controller row, and the CORA-style baseline
    the ask/inspect controller has to beat.
    """

    name = "act_gate"

    def __init__(self, scorer: ActionScorer, c_mistake: float = 10.0, c_abstain: float = 3.0):
        self.scorer, self.c_mistake, self.c_abstain = scorer, c_mistake, c_abstain

    async def decide(self, ctx: DecisionContext) -> Decision:
        score = await self.scorer.score(ScoreInput.from_context(ctx))
        l_act = score.p_wrong * self.c_mistake
        move = "act" if l_act <= self.c_abstain else "abstain"
        return Decision(
            move,
            reason=f"P(wrong)={score.p_wrong:.2f}: acting costs {l_act:.2f} in expectation, stopping costs {self.c_abstain:.2f}",
            details={"p_wrong": round(score.p_wrong, 4), "p_wrong_raw": round(score.p_wrong_raw if score.p_wrong_raw is not None else score.p_wrong, 4), "l_act": round(l_act, 4), "l_abstain": self.c_abstain,
                     "c_mistake": self.c_mistake, "scorer": score.to_dict()},
        )


def _scorer() -> ActionScorer:
    from controller.calibration import wrap_from_env

    return wrap_from_env(ActionScorer(
        n_samples=int(os.environ.get("CONTROLLER_SCORER_SAMPLES", "3")),
        show_proposed=os.environ.get("CONTROLLER_SCORER_HIDE_PROPOSED") != "1",
    ))


def _act_gate() -> ActGatePolicy:
    costs = load_costs()  # controller/costs.yaml, plus CONTROLLER_C_* overrides
    return ActGatePolicy(_scorer(), costs.mistake, costs.abstain)


def _value_gate(allow_ask: bool = True, allow_inspect: bool = True):
    from controller.value_gate import ValueGatePolicy

    return ValueGatePolicy(_scorer(), load_costs(), allow_ask=allow_ask, allow_inspect=allow_inspect)


def _always_ask() -> AlwaysAskPolicy:
    # CONTROLLER_ASK_STYLE=templated asks the scorer-built "which do you mean" question; default is generic.
    templated = os.environ.get("CONTROLLER_ASK_STYLE", "generic") == "templated"
    return AlwaysAskPolicy(_scorer() if templated else None)


def _value_gate_est():
    from controller.value_gate_est import EstimatedValueGatePolicy

    return EstimatedValueGatePolicy(_scorer(), load_costs())


POLICIES: dict[str, Callable[[], object]] = {
    "value_gate_est": _value_gate_est,
    "always_act": AlwaysActPolicy,
    "always_abstain": AlwaysAbstainPolicy,
    "act_gate": _act_gate,
    "value_gate": _value_gate,
    "value_gate_ask_only": lambda: _value_gate(allow_inspect=False),
    "value_gate_inspect_only": lambda: _value_gate(allow_ask=False),
    "always_ask": _always_ask,
}


def make_policy(name: str):
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(f"Unknown controller policy {name!r}; known: {sorted(POLICIES)}") from None
