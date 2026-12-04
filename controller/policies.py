"""Policies the gate can call. v0 ships only plumbing policies.

The real controller (scorer + loss model + V(q|h)) plugs in here later as a
class with `name` and `async def decide(ctx) -> Decision`. Nothing in the gate
changes when it does.
"""

from __future__ import annotations

from typing import Callable

from controller.gate import Decision, DecisionContext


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


POLICIES: dict[str, Callable[[], object]] = {
    "always_act": AlwaysActPolicy,
    "always_abstain": AlwaysAbstainPolicy,
}


def make_policy(name: str):
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(f"Unknown controller policy {name!r}; known: {sorted(POLICIES)}") from None
