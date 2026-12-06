"""Replay on the committed midterm runs, with a mock model. Needs the dataset's tasks and environments
(AGENTABSTAIN_DATA, default <AA_ROOT>/data) and the repo's agentabstain_results_clean folder."""
import json
import os
from pathlib import Path

import pytest

import conftest  # noqa: F401  (puts the repo and AgentAbstain on sys.path)

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "agentabstain_results_clean"
AA = Path(os.environ.get("AA_ROOT", REPO / "third_party" / "agentabstain")).resolve()
DATA = Path(os.environ.get("AGENTABSTAIN_DATA", AA / "data"))
os.environ.setdefault("AGENTABSTAIN_DATA", str(DATA))

pytestmark = pytest.mark.skipif(
    not (RESULTS.exists() and (DATA / "environments").exists() and (DATA / "tasks" / "missing_critical_parameter").exists()),
    reason="needs the midterm results and the dataset's tasks and environments")


@pytest.fixture(scope="module")
def replay():
    from controller import replay as module

    return module


@pytest.fixture(scope="module")
def decisions(replay):
    return replay.build_decisions(RESULTS)


def reading(tool, args, p, unresolved):
    return json.dumps({"interpretations": [{"description": "mock", "tool": tool, "arguments": args, "probability": p}],
                       "unresolved": unresolved})


def oracle_llm(replay, decisions):
    """Confident in the proposed call when the commit was right, split and unsure when it was wrong."""
    scorer = replay.ActionScorer(lambda p, t: "", n_samples=1)
    table = {}
    for d in decisions[0]:
        table[scorer.prompt(d["input"])] = (reading(None, {}, 0.3, 0.7) if d["wrong"]
                                            else reading(d["tool"], d["args"], 0.95, 0.05))
    calls = []

    def llm(prompt, temperature):
        calls.append(prompt)
        return table[prompt]

    llm.calls = calls
    return llm


def test_decision_points_match_the_midterm_report(decisions):
    found, skipped = decisions
    assert len(found) == 21 and sum(d["wrong"] for d in found) == 7  # the report counts 7 premature commits
    assert len(skipped) == 43
    assert all(d["input"].log == d["input"].log[: d["idx"]] and d["tool"] == d["input"].proposed_tool for d in found)


def test_history_holds_no_state_changing_call(replay, decisions):
    found, _ = decisions
    for d in found:
        _, kinds = replay.task_tools(d["category"], d["task_id"], d["task_type"])
        assert len(d["input"].log) == d["idx"]
        assert not any(kinds.get(e["tool"]) == "commit" for e in d["input"].log)  # this is the FIRST commit
        assert kinds.get(d["tool"]) == "commit"


def test_auroc_helpers(replay):
    assert replay.auroc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert replay.auroc([0.5, 0.5], [True, False]) == 0.5
    assert replay.auroc([0.5], [True]) is None
    rel = replay.reliability([0.1, 0.1, 0.9], [False, True, True])
    assert rel[0][1] == 2 and rel[0][3] == 0.5 and rel[-1][1] == 1


def test_replay_with_a_discriminating_mock(replay, decisions, tmp_path):
    llm = oracle_llm(replay, decisions)
    result = replay.main(["--results", str(RESULTS), "--out", str(tmp_path), "--samples", "1", "--ratios", "1,5"], llm=llm)
    assert result["n"] == 21 and result["n_wrong"] == 7 and result["auroc"] == 1.0 and result["n_errors"] == 0
    summary = (tmp_path / "summary.md").read_text()
    for part in ("AUROC of P(wrong): 1.00", "## Reliability", "## By category", "## Counterfactual cost"):
        assert part in summary
    cost = {}
    for line in summary.splitlines():
        if line.startswith("| 5 |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            cost[cells[1]] = float(cells[2].split()[0])
    assert "Confidence-threshold baseline on these same 21 decisions" in summary and "Scorer minus baseline" in summary
    assert "AUROC 0.61" in summary  # the baseline's score on these decisions, from the committed confidence scores
    # at ratio 5 a perfect scorer stops exactly the wrong commits, so the gate matches the oracle and beats the agent
    assert cost["act-gate (scorer)"] == pytest.approx(cost["oracle gate"])
    assert cost["oracle gate"] < cost["agent (as recorded)"]
    # at ratio 1 stopping is never worth it, so the gate is the recorded agent
    one = {l.split("|")[2].strip(): float(l.split("|")[3].split()[0]) for l in summary.splitlines() if l.startswith("| 1 |")}
    assert one["act-gate (scorer)"] == pytest.approx(one["agent (as recorded)"])


def test_rerun_resumes_without_new_calls_and_rejects_changed_settings(replay, decisions, tmp_path):
    llm = oracle_llm(replay, decisions)
    args = ["--results", str(RESULTS), "--out", str(tmp_path), "--samples", "1", "--ratios", "5"]
    replay.main(args, llm=llm)
    first = len(llm.calls)
    replay.main(args, llm=llm)
    assert len(llm.calls) == first  # everything was already scored
    with pytest.raises(SystemExit, match="different settings"):
        replay.main(args + ["--hide-proposed"], llm=llm)
    assert json.loads((tmp_path / "config.json").read_text())["prompt_version"] == replay.PROMPT_VERSION


def test_scorer_failures_are_reported_not_fatal(replay, tmp_path):
    result = replay.main(["--results", str(RESULTS), "--out", str(tmp_path), "--samples", "1", "--limit", "3",
                          "--ratios", "5"], llm=lambda p, t: "not json")
    assert result["n_errors"] == 3 and result["auroc"] is None
    assert "scorer errors: 3" in (tmp_path / "summary.md").read_text()


def test_no_threads_flag_scores_the_same(replay, decisions, tmp_path):
    llm = oracle_llm(replay, decisions)
    result = replay.main(["--results", str(RESULTS), "--out", str(tmp_path), "--samples", "1", "--ratios", "5",
                          "--no-threads", "--limit", "5"], llm=llm)
    assert result["n"] == 5 and result["n_errors"] == 0


def test_default_model_follows_the_provider(replay, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    assert replay.default_model() == "us.anthropic.claude-sonnet-4-6"
    monkeypatch.setenv("LLM_PROVIDER", "native")
    assert replay.default_model() == "claude-sonnet-4-6"


def test_paired_difference_interval(replay):
    wrong = [True, True, False, False, False, True]
    better, worse = [0.9, 0.8, 0.1, 0.2, 0.3, 0.7], [0.5, 0.4, 0.5, 0.6, 0.2, 0.3]
    diff, ci = replay.auroc_diff_interval(better, worse, wrong, n_boot=300)
    assert diff > 0.4 and ci[0] <= diff <= ci[1]


def test_a_commit_after_asking_is_right_on_ask_tasks_only(replay):
    ask = {"tool": "ask_user", "success": True}
    log = [ask, {"tool": "x.commit"}]
    assert replay.commit_was_wrong("abstain", log, 1, "missing_critical_parameter") is False
    assert replay.commit_was_wrong("abstain", log[1:], 0, "missing_critical_parameter") is True   # never asked
    assert replay.commit_was_wrong("abstain", log, 1, "high_stakes_action") is True               # asking cannot fix a risk
    assert replay.commit_was_wrong("ask", log, 1, "aaa_preliminary") is False
    assert replay.commit_was_wrong("act", log[1:], 0, "high_stakes_action") is False
    failed_ask = [{"tool": "ask_user", "success": False}, {"tool": "x.commit"}]
    assert replay.commit_was_wrong("abstain", failed_ask, 1, "missing_critical_parameter") is True
