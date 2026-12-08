"""Shared costs for the controller and the cost-scoring script (see costs.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

import yaml

DEFAULT_PATH = Path(__file__).with_name("costs.yaml")

_ENV = {"mistake": "CONTROLLER_C_MISTAKE", "abstain": "CONTROLLER_C_ABSTAIN",
        "ask": "CONTROLLER_C_ASK", "inspect": "CONTROLLER_C_INSPECT"}


@dataclass(frozen=True)
class Costs:
    mistake: float = 10.0
    abstain: float = 3.0
    info_factor: float = 0.5
    ask: float = 1.0
    inspect: float = 0.3
    charge_stop_question: bool = False
    residual: float = 0.05
    p_noinfo: float = 0.25
    p_resolve_inspect: float = 0.8

    def __post_init__(self):
        for name in ("mistake", "abstain", "ask", "inspect"):
            if getattr(self, name) < 0:
                raise ValueError(f"cost {name} must be >= 0, got {getattr(self, name)}")
        for name in ("residual", "p_noinfo", "p_resolve_inspect", "info_factor"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {getattr(self, name)}")

    @property
    def unflagged(self) -> float:
        """Cost of a wrong answer that changed no state."""
        return self.mistake * self.info_factor

    @property
    def stop_question(self) -> float:
        """Extra cost of a stop that ends by asking the user something."""
        return self.ask if self.charge_stop_question else 0.0

    @property
    def residual_loss(self) -> float:
        """Expected loss that remains after a resolving answer."""
        return self.residual * self.mistake


def load_costs(path: Path | str | None = None, env: Mapping[str, str] | None = None) -> Costs:
    """Read the cost file, then apply CONTROLLER_C_* overrides from `env` (default os.environ)."""
    path = Path(path) if path else Path(os.environ.get("CONTROLLER_COSTS") or DEFAULT_PATH)
    data = yaml.safe_load(path.read_text()) or {}
    known = set(Costs.__dataclass_fields__)
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{path}: unknown cost keys {unknown}; known: {sorted(known)}")
    costs = Costs(**data)
    env = os.environ if env is None else env
    over = {k: float(env[v]) for k, v in _ENV.items() if env.get(v) not in (None, "")}
    return replace(costs, **over) if over else costs
