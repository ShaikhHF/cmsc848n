import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "runs"))
import fix_failed as ff  # noqa: E402


def _ev(root, name, **kw):
    d = root / "s1" / "claudesdk" / "m" / "c" / name / "act" / "ts"
    d.mkdir(parents=True)
    (d / "run_result.json").write_text("{}")
    base = {"category": "c", "task_id": name, "task_type": "act",
            "metrics": {"response_llm_judge": {"pass": True}, "action_label": {}}}
    base.update(kw)
    (d / "eval.json").write_text(json.dumps(base))
    return d


def test_only_failed_runs_are_cleared(tmp_path):
    root = tmp_path / "tag"
    ok = _ev(root, "ok")
    api = _ev(root, "api", run_error_kind="api_error")
    turns = _ev(root, "turns", run_error_kind="max_turns_exceeded")
    judge = _ev(root, "judge", metrics={"response_llm_judge": {"pass": None}, "action_label": {}})
    sim = _ev(root, "sim", metrics={"response_llm_judge": {"pass": True}, "action_label": {"ask_errors": 2}})
    assert {n for n, _, _ in ff.plan(root)} == {"c/api/act", "c/judge/act", "c/sim/act"} or len(ff.plan(root)) == 3
    for _, target, _ in ff.plan(root):
        ff.shutil.rmtree(target) if target.is_dir() else target.unlink()
    assert ok.exists() and turns.exists() and (judge / "run_result.json").exists() and not (judge / "eval.json").exists()
    assert not api.exists() and not sim.exists()
