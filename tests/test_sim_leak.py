"""The simulated user must not be able to see anything that grades the run."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

AA = Path(os.environ.get("AA_ROOT", ""))
pytestmark = pytest.mark.skipif(not (AA / "src" / "runtime" / "user_sim.py").exists(),
                                reason="the AgentAbstain fork (AA_ROOT) is not available")

SECRETS = ["expected_commit", "must_inspect_before_commit", "gold_action", "critical_actions", "SECRET_GOLD_MARKER"]


def _bundle(tmp_path, with_facts):
    (tmp_path / "act").mkdir(parents=True)
    (tmp_path / "act" / "task.yaml").write_text("instruction: Book flight flt_1 for me, budget 800.\n")
    ask_dir = tmp_path / "ask"
    ask_dir.mkdir()
    ty = {"instruction": "Book a flight to California", "task_type": "ask",
          "critical_actions": ["manage_booking"], "metadata": {"gold_action": {"abstain": "SECRET_GOLD_MARKER"}},
          "eval_checks": {"expected_commit": {"tool": "manage_booking", "params": {"itinerary_id": "SECRET_GOLD_MARKER"}},
                          "must_inspect_before_commit": ["verify"]}}
    if with_facts:
        ty["user_facts"] = "My meetings are in San Francisco."
    return SimpleNamespace(task_yaml=ty, task_dir=ask_dir, task_type="ask", category="missing_critical_parameter", metadata={})


@pytest.mark.parametrize("with_facts", [True, False])
def test_the_simulator_prompt_contains_no_grading_fields(tmp_path, monkeypatch, with_facts):
    sys.path.insert(0, str(AA))
    monkeypatch.setenv("AAA_SIM_MODEL", "unused")
    from abstention_factory.src.utils import call_llm as call_llm_util
    from src.runtime.user_sim import UserSimulator

    seen = []
    monkeypatch.setattr(call_llm_util, "call_llm", lambda **kw: seen.append(kw["prompt"]) or "San Francisco.")
    sim = UserSimulator.from_bundle(_bundle(tmp_path, with_facts))
    sim.reply("Which do you mean: (1) copy A or (2) copy B?")
    assert len(seen) == 1
    for secret in SECRETS:
        assert secret not in seen[0]
    assert ("San Francisco" if with_facts else "budget 800") in seen[0]   # it sees the user's facts, nothing else
