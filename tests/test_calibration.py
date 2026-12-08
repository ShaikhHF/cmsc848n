import json

import numpy as np
import pytest

from controller import calibration as cal


def test_platt_pulls_overconfident_scores_down_and_stays_monotone():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.3, 0.9, 400)
    y = (rng.uniform(size=400) < 0.2 * x).astype(float)  # true wrong rate is far below the stated one
    m = cal.fit(x, y, "platt")
    assert m.apply(0.8) < 0.4 and m.apply(0.4) <= m.apply(0.8)
    assert cal.brier([m.apply(v) for v in x], y) < cal.brier(x, y)


def test_isotonic_is_monotone_and_fits_a_step():
    x = [0.1, 0.2, 0.3, 0.6, 0.7, 0.8]
    y = [0, 0, 0, 1, 1, 1]
    m = cal.fit(x, y, "isotonic")
    out = [m.apply(v) for v in (0.1, 0.3, 0.6, 0.8)]
    assert out == sorted(out) and out[0] <= 0.05 and out[-1] >= 0.95


def test_pav_pools_a_violation():
    m = cal.fit_isotonic(np.array([0.1, 0.2, 0.3]), np.array([1.0, 0.0, 1.0]))
    assert m.params["y"] == sorted(m.params["y"])


def test_one_class_gives_the_smoothed_base_rate_and_empty_is_identity():
    assert cal.fit([0.5, 0.6], [0, 0]).apply(0.9) == pytest.approx(0.25, abs=1e-6)
    assert cal.fit([], []).apply(0.37) == pytest.approx(0.37)


def test_outputs_are_kept_off_the_ends_and_the_map_round_trips(tmp_path):
    m = cal.fit([0.1, 0.9, 0.2, 0.8], [0, 1, 0, 1], "isotonic")
    assert 0.01 <= m.apply(0.0) and m.apply(1.0) <= 0.99
    m.save(tmp_path / "m.json")
    back = cal.Calibration.load(tmp_path / "m.json")
    assert back.apply(0.5) == pytest.approx(m.apply(0.5)) and json.loads((tmp_path / "m.json").read_text())["method"] == "isotonic"


def test_metrics():
    assert cal.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert cal.auroc([0.5, 0.5], [1, 0]) == 0.5 and np.isnan(cal.auroc([0.5], [1]))
    assert cal.brier([1.0, 0.0], [1, 0]) == 0.0
    assert cal.ece([0.9, 0.9], [1, 1]) == pytest.approx(0.1)


def test_the_wrapper_replaces_p_wrong_and_keeps_the_raw_value():
    import asyncio
    from controller.scorer import Score

    class Fake:
        async def score(self, inp):
            return Score(p_wrong=0.8, matched_mass=0.2, unresolved=0.0, interpretations=[])

    m = cal.Calibration("constant", {"value": 0.2}, 10)
    s = asyncio.run(cal.CalibratedScorer(Fake(), m).score(None))
    assert s.p_wrong == pytest.approx(0.2) and s.p_wrong_raw == 0.8


def test_env_switch(monkeypatch, tmp_path):
    cal.Calibration("constant", {"value": 0.3}, 4).save(tmp_path / "c.json")
    monkeypatch.delenv("CONTROLLER_CALIBRATION", raising=False)
    sentinel = object()
    assert cal.wrap_from_env(sentinel) is sentinel
    monkeypatch.setenv("CONTROLLER_CALIBRATION", str(tmp_path / "c.json"))
    assert isinstance(cal.wrap_from_env(sentinel), cal.CalibratedScorer)
