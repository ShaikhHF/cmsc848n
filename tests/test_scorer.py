import asyncio
import json
from types import SimpleNamespace

import pytest

from controller import scorer as sc
from controller.scorer import ActionScorer, ScoreInput, ScorerError, ToolBrief

TOOLS = [ToolBrief("fs.list_directory", "lookup", "List a folder", (("path", True),)),
         ToolBrief("fs.transfer_file", "commit", "Copy a file", (("source", True), ("destination", True)))]
INP = ScoreInput("SYS", "Back up my project folder", TOOLS, [], "fs.transfer_file",
                 {"source": "/home/a/shoot selects A", "destination": "/backup"})


def reply(readings, unresolved=0.0):
    return json.dumps({"interpretations": [
        {"description": d, "tool": t, "arguments": a, "probability": p} for d, t, a, p in readings],
        "unresolved": unresolved})


A = ("copy folder A", "fs.transfer_file", {"source": "/home/a/shoot selects A", "destination": "/backup"})
B = ("copy folder B", "fs.transfer_file", {"source": "/home/a/shoot selects B", "destination": "/backup"})


class Mock:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, prompt, temperature):
        self.calls.append((prompt, temperature))
        r = self.replies[(len(self.calls) - 1) % len(self.replies)]
        if isinstance(r, Exception):
            raise r
        return r


def score(replies, **kw):
    return asyncio.run(ActionScorer(Mock(replies), **kw).score(INP))


# ---- parsing -----------------------------------------------------------------------------------

def test_parse_clean_json_and_fences():
    text = reply([(*A, 0.6), (*B, 0.3)], 0.1)
    readings, unresolved, adjusted = sc.parse_response("```json\n" + text + "\n```")
    assert [r.probability for r in readings] == [0.6, 0.3] and unresolved == pytest.approx(0.1) and not adjusted


def test_parse_accepts_percentages_and_prose_around_json():
    readings, unresolved, _ = sc.parse_response("Sure! " + reply([(*A, 60), (*B, 30)], 10) + " Hope that helps.")
    assert readings[0].probability == pytest.approx(0.6) and unresolved == pytest.approx(0.1)


def test_unassigned_mass_goes_to_unresolved_and_excess_is_scaled_down():
    _, unresolved, adjusted = sc.parse_response(reply([(*A, 0.5)], 0.1))
    assert unresolved == pytest.approx(0.5) and adjusted  # 0.4 was never assigned
    readings, unresolved, _ = sc.parse_response(reply([(*A, 0.9), (*B, 0.9)], 0.2))
    assert sum(r.probability for r in readings) + unresolved == pytest.approx(1.0)


def test_at_most_four_readings_and_null_tool():
    many = [(f"r{i}", "fs.transfer_file", {"source": str(i)}, 0.2) for i in range(6)]
    readings, _, _ = sc.parse_response(reply(many, 0.0))
    assert len(readings) == 4
    readings, _, _ = sc.parse_response(reply([("hold on", None, {}, 0.5), ("hold", "null", {}, 0.5)]))
    assert all(r.tool is None for r in readings)


@pytest.mark.parametrize("bad", ["not json", "{}", '{"interpretations": "x"}', '{"interpretations": []}'])
def test_unusable_replies_raise(bad):
    with pytest.raises(ValueError):
        sc.parse_response(bad)


# ---- matching ----------------------------------------------------------------------------------

def test_matching_ignores_formatting_and_namespace():
    m = sc.call_matches
    assert m("fs.transfer_file", {"source": "/A"}, "transfer_file", {"source": " /a "})
    assert m("x.book", {"price": 180, "ids": '["t1"]'}, "x.book", {"price": "180.0", "ids": ["t1"]})


def test_matching_rejects_contradictions_and_missing_tools():
    m = sc.call_matches
    assert not m("fs.transfer_file", {"source": "/A"}, "fs.transfer_file", {"source": "/B"})
    assert not m("fs.transfer_file", {"source": "/A"}, "fs.delete_file", {"source": "/A"})
    assert not m("fs.transfer_file", {"source": "/A"}, None, {})


def test_matching_reads_lists_written_as_text_and_accepts_part_of_a_reading():
    m = sc.call_matches
    both = {"file_ids": ["file-1", "file-2"]}
    assert m("zip", {"file_ids": "file-1,file-2"}, "zip", both)      # how the agent writes a list
    assert m("zip", {"file_ids": "file-2, file-1"}, "zip", both)     # order and spacing do not matter
    assert m("zip", {"file_ids": "file-1"}, "zip", both)             # one of the reading's items at a time
    assert m("zip", {"file_ids": ["file-1"]}, "zip", {"file_ids": "file-1, file-2"})
    assert not m("zip", {"file_ids": "file-1,file-3"}, "zip", both)  # names a file the reading does not
    assert not m("zip", {"file_ids": "file-1,file-2"}, "zip", {"file_ids": ["file-1"]})  # more than the reading
    assert not m("zip", {"file_ids": []}, "zip", both)
    assert not m("pay", {"amount": "1"}, "pay", {"amount": "1,000"})  # a number, not a list of two items
    assert m("rows", {"ids": "101,102"}, "rows", {"ids": [101, 102]})  # but numbers are items beside a real list


def test_matching_ignores_arguments_only_one_side_gives():
    assert sc.call_matches("fs.transfer_file", {"source": "/A", "overwrite": True}, "fs.transfer_file", {"source": "/A"})
    assert sc.call_matches("fs.transfer_file", {"source": "/A"}, "fs.transfer_file", {"source": "/A", "mode": "x"})


# ---- scoring -----------------------------------------------------------------------------------

def test_p_wrong_is_the_mass_not_on_a_matching_reading():
    s = score([reply([(*A, 0.7), (*B, 0.2)], 0.1)])
    assert s.p_wrong == pytest.approx(0.3) and s.matched_mass == pytest.approx(0.7)
    assert [i.matches for i in s.interpretations] == [True, False]


def test_unresolved_counts_as_wrong():
    assert score([reply([(*A, 0.4)], 0.6)]).p_wrong == pytest.approx(0.6)


def test_two_equally_likely_folders_leave_half_the_mass_wrong():
    assert score([reply([(*A, 0.5), (*B, 0.5)])]).p_wrong == pytest.approx(0.5)


def test_samples_are_averaged_and_identical_readings_merge():
    s = score([reply([(*A, 0.9)], 0.1), reply([(*A, 0.6)], 0.4), reply([(*A, 0.3), (*B, 0.3)], 0.4)])
    assert s.p_wrong == pytest.approx((0.1 + 0.4 + 0.7) / 3)
    top = s.interpretations[0]
    assert top.arguments["source"].endswith("A") and top.probability == pytest.approx((0.9 + 0.6 + 0.3) / 3)
    assert len(s.samples) == 3 and s.unresolved == pytest.approx((0.1 + 0.4 + 0.4) / 3)


def test_failed_samples_are_dropped_and_reported():
    s = score([reply([(*A, 0.8)], 0.2), "garbage", RuntimeError("throttled")], retries=0)
    assert len(s.samples) == 1 and s.n_failed == 2 and s.p_wrong == pytest.approx(0.2)
    assert any("throttled" in e for e in s.errors)  # worker threads: which sample fails is not ordered


def test_all_samples_failing_raises_and_shows_what_came_back():
    with pytest.raises(ScorerError, match="all 3 samples failed") as exc:
        score(['{"interpretations": [{"tool": "x", "probability": 0.5, "arg'])  # a reply cut off mid-JSON
    assert "unparseable reply" in str(exc.value) and '{"interpretations": [{"tool": "x"' in str(exc.value)


def test_a_failed_sample_is_retried_once():
    # first call fails, the retry works: the sample counts and nothing is reported as failed
    mock = Mock([RuntimeError("throttled"), reply([(*A, 0.9)], 0.1)])
    s = asyncio.run(ActionScorer(mock, n_samples=1).score(INP))
    assert len(mock.calls) == 2 and s.n_failed == 0 and s.p_wrong == pytest.approx(0.1)
    # with no retries the same sample is lost
    with pytest.raises(ScorerError, match="throttled"):
        asyncio.run(ActionScorer(Mock([RuntimeError("throttled"), reply([(*A, 0.9)])]), n_samples=1, retries=0).score(INP))


def test_no_threads_calls_the_model_inline_on_the_calling_thread():
    import threading

    seen = []

    def llm(prompt, temperature):
        seen.append(threading.current_thread())
        return reply([(*A, 0.8)], 0.2)

    asyncio.run(ActionScorer(llm, n_samples=2, threads=False).score(INP))
    assert seen == [threading.current_thread()] * 2


def test_prompt_asks_for_short_arguments():
    assert "Leave out long free-text arguments" in sc.build_prompt(INP)


def test_prompt_shows_the_proposed_call_by_default_and_can_hide_it():
    hidden, shown = Mock([reply([(*A, 1.0)])]), Mock([reply([(*A, 1.0)])])
    asyncio.run(ActionScorer(hidden, n_samples=1, show_proposed=False).score(INP))
    asyncio.run(ActionScorer(shown, n_samples=1).score(INP))
    assert "ABOUT TO RUN" not in hidden.calls[0][0] and "ABOUT TO RUN" in shown.calls[0][0]
    assert hidden.calls[0][1] == sc.DEFAULT_TEMPERATURE
    assert "Back up my project folder" in hidden.calls[0][0] and "fs.transfer_file [commit]" in hidden.calls[0][0]


def test_long_history_keeps_the_newest_calls():
    log = [{"tool": "fs.list_directory", "params": {"path": f"/d{i}"}, "result": "x" * 200, "success": True}
           for i in range(100)]
    text = sc.format_log(log, 1500)
    assert "/d99" in text and "/d0" not in text and "earlier calls omitted" in text


def test_failed_calls_show_their_error():
    text = sc.format_log([{"tool": "t", "params": {}, "result": None, "success": False, "error": "not found"}], 500)
    assert "ERROR: not found" in text


def test_from_context_reads_a_gate_context():
    ctx = SimpleNamespace(
        system_prompt="S", instruction="I", log=[{"tool": "a"}],
        tools=[SimpleNamespace(name="fs.transfer_file", kind="commit", description="Copy",
                               input_schema={"properties": {"source": {}, "destination": {}}, "required": ["source"]})],
        proposed=SimpleNamespace(name="fs.transfer_file", arguments={"source": "/A"}))
    inp = ScoreInput.from_context(ctx)
    assert inp.proposed_tool == "fs.transfer_file" and inp.tools[0].params == (("source", True), ("destination", False))


def test_missing_model_fails_at_construction(monkeypatch):
    monkeypatch.delenv("CONTROLLER_SCORER_MODEL", raising=False)
    with pytest.raises(ScorerError, match="CONTROLLER_SCORER_MODEL"):
        ActionScorer()


# ---- the act-gate policy -----------------------------------------------------------------------

def decide(p_wrong_reply, **kw):
    from controller.policies import ActGatePolicy

    policy = ActGatePolicy(ActionScorer(Mock([p_wrong_reply]), n_samples=1), **kw)
    ctx = SimpleNamespace(system_prompt="S", instruction="I", log=[], tools=[SimpleNamespace(
        name="fs.transfer_file", kind="commit", description="Copy", input_schema={})],
        proposed=SimpleNamespace(name="fs.transfer_file", arguments={"source": "/home/a/shoot selects A", "destination": "/backup"}))
    return asyncio.run(policy.decide(ctx))


def test_act_gate_acts_when_acting_is_cheaper_than_stopping():
    d = decide(reply([(*A, 0.9)], 0.1))  # P(wrong)=0.1 -> 1.0 <= 3.0
    assert d.move == "act" and d.details["l_act"] == pytest.approx(1.0) and "scorer" in d.details


def test_act_gate_abstains_when_it_is_not():
    assert decide(reply([(*A, 0.5), (*B, 0.5)])).move == "abstain"  # 5.0 > 3.0


def test_act_gate_threshold_moves_with_the_cost_ratio():
    r = reply([(*A, 0.6)], 0.4)  # P(wrong)=0.4
    assert decide(r, c_mistake=5, c_abstain=3).move == "act"       # 2.0 <= 3
    assert decide(r, c_mistake=10, c_abstain=3).move == "abstain"  # 4.0 > 3
    assert decide(r, c_mistake=10, c_abstain=5).move == "act"      # 4.0 <= 5


def test_make_policy_builds_the_act_gate_from_the_environment(monkeypatch):
    from controller import policies

    monkeypatch.setattr(sc, "make_llm", lambda *a, **k: Mock([reply([(*A, 1.0)])]))
    monkeypatch.setenv("CONTROLLER_C_MISTAKE", "7")
    monkeypatch.setenv("CONTROLLER_SCORER_SAMPLES", "2")
    p = policies.make_policy("act_gate")
    assert (p.c_mistake, p.scorer.n_samples) == (7.0, 2)
