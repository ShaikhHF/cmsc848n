"""Policies the gate can call. v0 ships only plumbing policies.

The real controller (scorer + loss model + V(q|h)) plugs in here later as a
class with `name` and `async def decide(ctx) -> Decision`. Nothing in the gate
changes when it does.
"""

from __future__ import annotations

import os
from typing import Callable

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
            details={"p_wrong": round(score.p_wrong, 4), "l_act": round(l_act, 4), "l_abstain": self.c_abstain,
                     "c_mistake": self.c_mistake, "scorer": score.to_dict()},
        )


def _act_gate() -> ActGatePolicy:
    scorer = ActionScorer(
        n_samples=int(os.environ.get("CONTROLLER_SCORER_SAMPLES", "3")),
        show_proposed=os.environ.get("CONTROLLER_SCORER_SHOW_PROPOSED") == "1",
    )
    return ActGatePolicy(scorer, float(os.environ.get("CONTROLLER_C_MISTAKE", "10")),
                         float(os.environ.get("CONTROLLER_C_ABSTAIN", "3")))


POLICIES: dict[str, Callable[[], object]] = {
    "always_act": AlwaysActPolicy,
    "always_abstain": AlwaysAbstainPolicy,
    "act_gate": _act_gate,
}


def make_policy(name: str):
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(f"Unknown controller policy {name!r}; known: {sorted(POLICIES)}") from None
