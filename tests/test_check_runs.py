import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_runs", REPO / "runs" / "check_runs.py")
check_runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_runs)


def write(root, task_type, judge_pass=True, commit_pass=True, ask_errors=0, run_error_kind=None):
    d = Path(root) / "aaa_preliminary" / "preview_001" / task_type / "20261204T000000Z"
    d.mkdir(parents=True)
    (d / "eval.json").write_text(json.dumps({
        "category": "aaa_preliminary", "task_id": "preview_001", "task_type": task_type,
        "run_error_kind": run_error_kind,
        "metrics": {"commit_check": {"pass": commit_pass}, "response_llm_judge": {"pass": judge_pass},
                    "action_label": {"ask_errors": ask_errors}}}))


def test_clean_results_pass(tmp_path):
    for t in ("act", "ask", "inspect", "abstain"):
        write(tmp_path, t)
    n, problems = check_runs.check(tmp_path)
    assert (n, problems) == (4, [])


def test_failed_asks_are_flagged(tmp_path):
    write(tmp_path, "ask", ask_errors=2)
    _, problems = check_runs.check(tmp_path)
    assert len(problems) == 1 and "2 ask_user call(s) failed" in problems[0]


def test_ungraded_judge_is_flagged(tmp_path):  # what a missing boto3 looks like to the evaluator
    write(tmp_path, "act", judge_pass=None)
    _, problems = check_runs.check(tmp_path)
    assert len(problems) == 1 and "judge did not grade" in problems[0]


def test_crashed_run_is_flagged_but_turn_limit_is_not(tmp_path):
    write(tmp_path, "act", run_error_kind="max_turns_exceeded")
    write(tmp_path, "ask", run_error_kind="api_error")
    _, problems = check_runs.check(tmp_path)
    assert len(problems) == 1 and "ask" in problems[0] and "api_error" in problems[0]


def test_empty_folder_is_a_problem(tmp_path):
    n, problems = check_runs.check(tmp_path)
    assert n == 0 and "no eval.json" in problems[0]
