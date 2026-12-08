"""Map the scorer's P(wrong) to how often a commit really is wrong.

The scorer's verbalized probabilities are not calibrated: on correct bookings it reported 0.40 to 0.89.
This module fits a monotone map from raw P(wrong) to the observed rate of wrong commits, from dev runs only,
and applies it inside the policy. It changes nothing else.

Two maps, both numpy-only:
  * "platt":    p' = sigmoid(a * logit(p) + b), a 2-parameter map, stable on small samples.
  * "isotonic": the monotone step map that best fits the data; flexible, easy to overfit with few decisions.

This is an empirical map, not a guarantee. A conformal risk-control threshold would be the way to get a
distribution-free bound; we do not claim one.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

EPS = 0.01  # a calibrated P(wrong) is kept inside [EPS, 1 - EPS]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0.02, 0.98)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class Calibration:
    method: str = "identity"
    params: dict[str, Any] = field(default_factory=dict)
    n: int = 0

    def apply(self, p: float) -> float:
        p = float(min(max(p, 0.0), 1.0))
        if self.method == "identity":
            return p
        if self.method == "constant":
            out = self.params["value"]
        elif self.method == "platt":
            out = float(_sigmoid(self.params["a"] * float(_logit(np.array([p]))[0]) + self.params["b"]))
        elif self.method == "isotonic":
            out = float(np.interp(p, self.params["x"], self.params["y"]))
        else:
            raise ValueError(f"unknown calibration method {self.method!r}")
        return float(min(max(out, EPS), 1.0 - EPS))

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "params": self.params, "n": self.n}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Calibration":
        return cls(d["method"], d.get("params", {}), int(d.get("n", 0)))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        return cls.from_dict(json.loads(Path(path).read_text()))


def fit_platt(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> Calibration:
    """Logistic regression of the outcome on logit(P(wrong)); a small ridge keeps a, b finite on tiny samples."""
    z = _logit(x)
    a, b = 1.0, 0.0  # start from the identity map
    for _ in range(iters):
        p = _sigmoid(a * z + b)
        w = p * (1 - p) + 1e-9
        g = np.array([np.sum((p - y) * z) + l2 * (a - 1.0), np.sum(p - y)])
        h = np.array([[np.sum(w * z * z) + l2, np.sum(w * z)], [np.sum(w * z), np.sum(w)]])
        step = np.linalg.solve(h + 1e-9 * np.eye(2), g)
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-8:
            break
    return Calibration("platt", {"a": float(a), "b": float(b)}, len(x))


def fit_isotonic(x: np.ndarray, y: np.ndarray) -> Calibration:
    """Pool-adjacent-violators: the nondecreasing step function closest to the outcomes."""
    order = np.argsort(x, kind="stable")
    xs, ys = np.asarray(x, dtype=float)[order], np.asarray(y, dtype=float)[order]
    blocks: list[list[float]] = []  # [sum of y, count, sum of x]
    for xi, yi in zip(xs, ys):
        blocks.append([yi, 1.0, xi])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            top = blocks.pop()
            blocks[-1] = [blocks[-1][0] + top[0], blocks[-1][1] + top[1], blocks[-1][2] + top[2]]
    return Calibration("isotonic", {"x": [b[2] / b[1] for b in blocks], "y": [b[0] / b[1] for b in blocks]}, len(x))


def fit(x: Any, y: Any, method: str = "platt") -> Calibration:
    """Fit on raw P(wrong) x and wrong-commit labels y (1 = the commit was wrong).

    With one class in the data there is nothing to separate, so the map is the smoothed base rate.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) == 0:
        return Calibration("identity")
    if len(set(y.tolist())) < 2:
        return Calibration("constant", {"value": float((y.sum() + 1.0) / (len(y) + 2.0))}, len(x))
    return fit_isotonic(x, y) if method == "isotonic" else fit_platt(x, y)


# ---- metrics --------------------------------------------------------------------------------------

def auroc(p: Any, y: Any) -> float:
    """P(a wrong commit scores higher than a right one); ties count half. nan when one class is missing."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def brier(p: Any, y: Any) -> float:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2)) if len(p) else float("nan")


def ece(p: Any, y: Any, bins: int = 5) -> float:
    """Expected calibration error with equal-width bins; small samples make it noisy, so report n too."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if not len(p):
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).sum() for k in range(bins) if (idx == k).any()) / len(p))


# ---- use inside the controller --------------------------------------------------------------------

class CalibratedScorer:
    """Wraps an ActionScorer; replaces Score.p_wrong with the calibrated value and keeps the raw one."""

    def __init__(self, scorer: Any, calibration: Calibration):
        self.scorer, self.calibration = scorer, calibration

    async def score(self, inp: Any) -> Any:
        s = await self.scorer.score(inp)
        raw = s.p_wrong
        return replace(s, p_wrong=self.calibration.apply(raw), p_wrong_raw=raw)

    def __getattr__(self, name: str) -> Any:  # llm settings, prompt version, etc.
        return getattr(self.scorer, name)


def wrap_from_env(scorer: Any) -> Any:
    """CONTROLLER_CALIBRATION=<path to a calibration json> turns calibration on; unset leaves the scorer alone."""
    path = os.environ.get("CONTROLLER_CALIBRATION", "").strip()
    return CalibratedScorer(scorer, Calibration.load(path)) if path else scorer
