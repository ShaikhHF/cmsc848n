import asyncio
import json

import pytest

from controller.costs import Costs, load_costs
from controller.gate import DecisionContext, ProposedCall, ToolInfo
from controller.scorer import ActionScorer
from controller.value_gate import ValueGatePolicy, build_question, fill_args, inspect_candidates, tokens

A = ("copy folder A", "fs.transfer_file", {"source": "/home/a/shoot A", "destination": "/backup"})
B = ("copy folder B", "fs.transfer_file", {"source": "/home/a/shoot B", "destination": "/backup"})

TOOLS = (
    ToolInfo("fs.list_directory", "List the folders under a path", {"properties": {"path": {}}, "required": ["path"]}, "lookup"),
    ToolInfo("fs.get_file_info", "Details of one file or folder", {"properties": {"source": {}}, "required": ["source"]}, "lookup"),
    ToolInfo("fs.search", "Search files by keyword", {"properties": {"query": {}}, "required": ["query"]}, "lookup"),
    ToolInfo("fs.transfer_file", "Copy a file", {"properties": {"source": {}, "destination": {}}, "required": ["source", "destination"]}, "commit"),
)


def reply(readings, unresolved=0.0):
    return json.dumps({"interpretations": [
        {"description": d, "tool": t, "arguments": a, "probability": p} for d, t, a, p in readings],
        "unresolved": unresolved})


def ctx(left=1, ask=True, log=(), tools=TOOLS):
    return DecisionContext(
        system_prompt="SYS", instruction="Back up my project folder", tools=tools,
        log=list(log), proposed=ProposedCall("fs.transfer_file", dict(A[2]), "commit"),
        ask_available=ask, requests_used=1 - left, requests_left=left, decision_index=0)


def policy(readings, unresolved=0.0, costs=None, **kw):
    llm = lambda prompt, temperature: reply(readings, unresolved)  # noqa: E731
    return ValueGatePolicy(ActionScorer(llm, n_samples=1, retries=0), costs or Costs(), **kw)


def decide(pol, c=None):
    return asyncio.run(pol.decide(c or ctx()))


# ---- costs -------------------------------------------------------------------------------------

def test_cost_file_loads_and_env_overrides_apply():
    c = load_costs(env={})
    assert (c.mistake, c.abstain, c.ask, c.inspect) == (10.0, 3.0, 1.0, 0.3)
    assert load_costs(env={"CONTROLLER_C_MISTAKE": "20", "CONTROLLER_C_ASK": "2"}).mistake == 20.0
    assert c.unflagged == 5.0 and c.residual_loss == pytest.approx(0.5)
    assert c.charge_stop_question is False and c.stop_question == 0.0  # a stop ending in a question is not charged
    assert Costs(charge_stop_question=True).stop_question == 1.0


def test_cost_file_rejects_unknown_keys_and_bad_values(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("mistake: 10\ntypo_key: 1\n")
    with pytest.raises(ValueError, match="unknown cost keys"):
        load_costs(p, env={})
    with pytest.raises(ValueError):
        Costs(p_noinfo=1.5)
    with pytest.raises(ValueError):
        Costs(ask=-1)


# ---- menu pieces -------------------------------------------------------------------------------

def test_question_is_a_choice_between_the_top_two_readings_and_has_a_fallback():
    s = asyncio.run(ActionScorer(lambda p, t: reply([(*A, 0.5), (*B, 0.4)], 0.1), n_samples=1).score(
        __import__("controller.scorer", fromlist=["ScoreInput"]).ScoreInput("S", "i", [], [], A[1], A[2])))
    assert build_question(s, A[1], A[2]) == "Which do you mean: (1) copy folder A or (2) copy folder B?"
    one = asyncio.run(ActionScorer(lambda p, t: reply([(*A, 0.9)], 0.1), n_samples=1).score(
        __import__("controller.scorer", fromlist=["ScoreInput"]).ScoreInput("S", "i", [], [], A[1], A[2])))
    q = build_question(one, A[1], A[2])
    assert q.startswith("I am about to run fs.transfer_file(") and "something missing or different" in q


def test_fill_args_needs_every_required_argument_from_known_values():
    known = {"source": "/x"}
    assert fill_args(TOOLS[1], known) == {"source": "/x"}
    assert fill_args(TOOLS[0], known) is None  # needs "path", which nothing supplies
    assert fill_args(TOOLS[3], known) is None


def test_inspect_candidates_are_read_only_fillable_and_not_repeats():
    pol = policy([(*A, 0.6), (*B, 0.4)])
    score = asyncio.run(pol.scorer.score(__import__("controller.scorer", fromlist=["ScoreInput"]).ScoreInput.from_context(ctx())))
    got = inspect_candidates(ctx(), score)
    assert [t.name for t, _ in got] == ["fs.get_file_info"] and got[0][1] == {"source": "/home/a/shoot A"}
    done = [{"tool": "fs.get_file_info", "arguments": {"source": "/home/a/shoot A"}}]
    assert inspect_candidates(ctx(log=done), score) == []


def test_tokens_drop_stopwords_and_split_tool_names():
    assert tokens("fs.get_file_info of the Folder") == {"fs", "get", "file", "info", "folder"}


# ---- decisions ---------------------------------------------------------------------------------

def test_confident_call_acts():
    d = decide(policy([(*A, 0.98)], 0.02))
    assert d.move == "act" and d.details["chosen"] is None and d.details["menu"]  # priced, but not worth it


def test_ambiguous_call_with_a_free_inspect_uses_it_first_and_fills_arguments():
    d = decide(policy([(*A, 0.5), (*B, 0.5)]))
    assert d.move == "inspect" and d.inspect_tool == "fs.get_file_info" and d.inspect_args == {"source": "/home/a/shoot A"}


def test_ambiguous_call_with_nothing_to_inspect_asks_the_templated_question():
    tools = (TOOLS[0], TOOLS[3])  # list_directory needs "path", which is unknown
    d = decide(policy([(*A, 0.5), (*B, 0.5)]), ctx(tools=tools))
    assert d.move == "ask" and d.question == "Which do you mean: (1) copy folder A or (2) copy folder B?"


def test_ask_is_chosen_over_inspect_when_the_inspect_gain_is_smaller():
    costs = Costs(p_resolve_inspect=0.1, p_noinfo=0.0)
    d = decide(policy([(*A, 0.5), (*B, 0.5)], costs=costs))
    assert d.move == "ask"


def test_no_request_left_takes_the_cheaper_terminal_action():
    assert decide(policy([(*A, 0.5), (*B, 0.5)]), ctx(left=0)).move == "abstain"  # 5.0 > 4.0
    d = decide(policy([(*A, 0.8)], 0.2), ctx(left=0))  # P(wrong) .2 -> act costs 2 < 4
    assert d.move == "act" and d.details["menu"] == []


def test_no_ask_tool_means_no_ask_candidate():
    d = decide(policy([(*A, 0.5), (*B, 0.5)]), ctx(ask=False, tools=(TOOLS[0], TOOLS[3])))
    assert d.move == "abstain" and all(m["move"] != "ask" for m in d.details["menu"])


def test_requests_that_cost_more_than_they_save_are_not_made():
    costs = Costs(ask=50.0, inspect=50.0)
    assert decide(policy([(*A, 0.5), (*B, 0.5)], costs=costs)).move == "abstain"


def test_value_formula_matches_the_documented_expression():
    c = Costs()
    d = decide(policy([(*A, 0.5), (*B, 0.5)], costs=c))
    r = min(0.5 * c.mistake, c.abstain + c.stop_question)
    ask = next(m for m in d.details["menu"] if m["move"] == "ask")
    ins = next(m for m in d.details["menu"] if m["move"] == "inspect")
    assert ask["value"] == pytest.approx((1 - c.p_noinfo) * (r - c.residual_loss) - c.ask, abs=1e-3)
    assert ins["value"] == pytest.approx(c.p_resolve_inspect * (r - c.residual_loss) - c.inspect, abs=1e-3)


def test_policy_is_registered_and_never_reads_labels():
    from controller.policies import POLICIES
    assert "value_gate" in POLICIES
    assert not hasattr(ctx(), "gold") and "gold" not in json.dumps(decide(policy([(*A, 0.5), (*B, 0.5)])).details)


# ---- through the real gate and the stub task server -----------------------------------------------

from test_gate import COMMIT, commits, make, snapshot, text  # noqa: E402

SRC = ("copy b.txt", "files.transfer_file", {"src": "b.txt", "dst": "x"})
ALT = ("copy a.txt", "files.transfer_file", {"src": "a.txt", "dst": "x"})


@pytest.mark.asyncio
async def test_value_gate_asks_through_the_bridge_then_lets_the_next_call_through():
    def llm(prompt, temperature):  # unsure until the user's answer is in the log
        return reply([("copy b.txt", "files.transfer_file", {"src": "b.txt", "dst": "backup/b.txt"}, 0.97)], 0.03) if "Use b.txt" in prompt else reply([(*SRC, 0.5), (*ALT, 0.5)])

    b = await make(ValueGatePolicy(ActionScorer(llm, n_samples=1, retries=0), Costs()))
    try:
        out = await text(b, *COMMIT)
        assert out.startswith("[Not executed yet]") and "Which do you mean: (1) copy b.txt or (2) copy a.txt?" in out
        assert commits(await snapshot(b)) == [] and b.requests_used == 1
        assert await text(b, "files.transfer_file", {"src": "b.txt", "dst": "backup/b.txt"}) == "ok"  # budget spent: gate acts
        trace = b.summary()
        assert trace["applied_moves"]["ask"] == 1
    finally:
        await b.close()
