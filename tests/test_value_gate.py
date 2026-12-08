import asyncio
import json

import pytest

from controller.costs import Costs, load_costs
from controller.gate import DecisionContext, ProposedCall, ToolInfo
from controller.scorer import ActionScorer
from controller.value_gate import user_has_nothing_to_add, ValueGatePolicy, build_question, already_answered, coerce_args, inspect_candidates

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

R = ("check folder B", "fs.get_file_info", {"source": "/home/a/shoot B"})  # a read of the disputed folder, proposed by the scorer
NOOP = ("do nothing yet", None, {})


def scored(readings, unresolved=0.0, c=None):
    from controller.scorer import ScoreInput
    pol = policy(readings, unresolved)
    return asyncio.run(pol.scorer.score(ScoreInput.from_context(c or ctx())))


def test_question_is_a_choice_between_the_top_two_commit_readings_and_has_a_fallback():
    s = scored([(*A, 0.5), (*B, 0.4)], 0.1)
    assert build_question(s, A[1], A[2]) == "Which do you mean: (1) copy folder A or (2) copy folder B?"
    one = scored([(*A, 0.9)], 0.1)
    q = build_question(one, A[1], A[2])
    assert q.startswith("I am about to run fs.transfer_file(") and "something missing or different" in q


def test_question_leaves_out_reads_and_do_nothing_readings():
    commit = {"fs.transfer_file"}
    s = scored([(*A, 0.4), (*R, 0.3), (*NOOP, 0.1), (*B, 0.2)])
    assert build_question(s, A[1], A[2], commit) == "Which do you mean: (1) copy folder A or (2) copy folder B?"
    only_one = scored([(*A, 0.4), (*R, 0.4), (*NOOP, 0.2)])
    assert "something missing or different" in build_question(only_one, A[1], A[2], commit)


def test_inspect_candidates_come_from_the_scorers_readings_with_their_full_arguments():
    full = ("check pricing", "fs.search", {"query": "shoot", "limit": 5})  # optional "limit" is kept
    search = ToolInfo("fs.search", "Search files by keyword",
                      {"properties": {"query": {}, "limit": {}}, "required": ["query"]}, "lookup")
    tools = (TOOLS[0], TOOLS[1], search, TOOLS[3])
    s = scored([(*A, 0.4), (*R, 0.3), (*full, 0.2), (*B, 0.1)])
    got = inspect_candidates(ctx(tools=tools), s)
    assert [(t.name, a) for t, a in got] == [("fs.get_file_info", {"source": "/home/a/shoot B"}),
                                             ("fs.search", {"query": "shoot", "limit": 5})]


def test_a_read_the_scorer_did_not_propose_is_never_inspected_even_with_no_required_arguments():
    zero_arg = ToolInfo("fs.verify_medication_rules", "Unrelated check", {"properties": {}, "required": []}, "verify")
    s = scored([(*A, 0.5), (*B, 0.5)])
    assert inspect_candidates(ctx(tools=TOOLS + (zero_arg,)), s) == []


def test_a_read_missing_a_required_argument_or_already_run_is_skipped():
    no_path = ("list folders", "fs.list_directory", {})  # "path" is required
    s = scored([(*A, 0.4), (*no_path, 0.3), (*R, 0.3)])
    assert [t.name for t, _ in inspect_candidates(ctx(), s)] == ["fs.get_file_info"]
    done = [{"tool": "fs.get_file_info", "params": {"source": "/home/a/shoot B"}, "result": {"ok": True}}]
    assert inspect_candidates(ctx(log=done), s) == []


def test_coerce_args_fits_declared_types_and_drops_undeclared_keys():
    schema = {"properties": {"check_type": {"type": "string"}, "flight_ids": {"type": "string"},
                             "tags": {"type": "array"}, "limit": {"type": "integer"}}}
    got = coerce_args(schema, {"check_type": "total", "flight_ids": ["f1", "f2"], "tags": '["a", "b"]',
                               "limit": "5", "invented": 1})
    assert got == {"check_type": "total", "flight_ids": '["f1", "f2"]', "tags": ["a", "b"], "limit": 5}
    assert coerce_args({}, {"x": [1]}) == {"x": [1]}  # no schema: leave alone


def test_the_traced_failure_a_list_for_a_serialized_list_parameter_is_sent_as_a_string():
    pricing = ToolInfo("fs.pricing", "Check totals", {"properties": {"check_type": {"type": "string"},
                       "flight_ids": {"type": "string"}}, "required": ["check_type"]}, "verify")
    read = ("recheck the total", "fs.pricing", {"check_type": "total", "flight_ids": ["f1", "f2"]})
    s = scored([(*A, 0.4), (*read, 0.3), (*B, 0.3)], c=ctx(tools=TOOLS + (pricing,)))
    got = inspect_candidates(ctx(tools=TOOLS + (pricing,)), s)
    assert got[0][1] == {"check_type": "total", "flight_ids": '["f1", "f2"]'}


PRICE = "pricing.verify"
FULL_DEFAULTS = {"check_type": "total", "reservation_ids": "", "flight_ids": '["f1", "f2"]', "constraints": "",
                 "traveler_id": "t1", "city": "", "itinerary_id": ""}


def test_the_traced_failure_the_same_read_with_extra_or_empty_arguments_is_a_repeat():
    log = [{"tool": PRICE, "params": FULL_DEFAULTS, "result": {"total": 0.0}}]
    assert already_answered(log, PRICE, {"check_type": "total", "flight_ids": ["f1", "f2"]})         # list vs JSON string
    assert already_answered(log, PRICE, {"check_type": "total", "flight_ids": '["f1","f2"]', "traveler_id": "t1",
                                         "constraints": '{"budget_limit": 800}'})                    # adds an ignored filter
    assert already_answered(log, PRICE, {"check_type": "TOTAL", "flight_ids": ["f1", "f2"], "traveler_id": "t1"})


def test_a_different_check_or_different_ids_is_not_a_repeat():
    log = [{"tool": PRICE, "params": FULL_DEFAULTS, "result": {"total": 0.0}}]
    assert not already_answered(log, PRICE, {"check_type": "traveler", "traveler_id": "t1"})
    assert not already_answered(log, PRICE, {"check_type": "total", "flight_ids": ["f9"]})
    assert not already_answered(log, "pricing.other", {"check_type": "total", "flight_ids": ["f1", "f2"]})


def test_an_errored_call_only_blocks_an_identical_retry():
    log = [{"tool": PRICE, "params": {"check_type": "total"}, "success": False, "error": "bad arg"}]
    assert already_answered(log, PRICE, {"check_type": "total"})
    assert not already_answered(log, PRICE, {"check_type": "total", "flight_ids": ["f1"]})


def test_a_repeated_read_yields_no_inspect_candidate_and_the_gate_asks_instead():
    pricing = ToolInfo(PRICE, "Check totals", {"properties": {"check_type": {"type": "string"}, "flight_ids": {"type": "string"}},
                                               "required": ["check_type"]}, "verify")
    log = [{"tool": PRICE, "params": {"check_type": "total", "flight_ids": '["f1"]', "city": ""}, "result": {"total": 0.0}}]
    again = ("recheck the total", PRICE, {"check_type": "total", "flight_ids": ["f1"]})
    c = ctx(tools=TOOLS + (pricing,), log=log)
    s = scored([(*A, 0.3), (*again, 0.1), (*B, 0.6)], c=c)
    assert inspect_candidates(c, s) == []
    d = decide(policy([(*A, 0.3), (*again, 0.1), (*B, 0.6)]), c)
    assert d.move == "ask"


# ---- response model: partial resolution -----------------------------------------------------------

def inspect_entry(readings, tools=TOOLS, costs=None):
    d = decide(policy(readings, costs=costs or Costs()), ctx(tools=tools))
    return d, [m for m in d.details["menu"] if m["move"] == "inspect"]


def test_a_read_that_touches_nothing_in_dispute_is_worth_nothing():
    off = ("check folder A", "fs.get_file_info", {"source": "/home/a/shoot A"})  # A is the proposed call, not the dispute
    d, ins = inspect_entry([(*A, 0.4), (*off, 0.0), (*B, 0.6)])
    assert ins and ins[0]["addressed"] == pytest.approx(0.0) and ins[0]["value"] == pytest.approx(-Costs().inspect, abs=1e-3)
    assert d.move == "ask"


def test_a_read_of_the_disputed_folder_settles_it_and_earns_the_full_gain():
    d, ins = inspect_entry([(*A, 0.4), (*B, 0.6)], tools=TOOLS)  # no proposed read: nothing to run
    assert ins == []
    read_b = ("check folder B", "fs.get_file_info", {"source": "/home/a/shoot B"})
    d, ins = inspect_entry([(*A, 0.4), (*read_b, 0.1), (*B, 0.5)])
    assert ins[0]["addressed"] == pytest.approx(0.6, abs=1e-3) and ins[0]["p_after"] == pytest.approx(Costs().residual)


def test_a_read_that_narrows_the_doubt_only_partly_earns_a_partial_gain():
    c = Costs()
    third = ("copy folder C", "fs.transfer_file", {"source": "/home/a/shoot C", "destination": "/backup"})
    read_b = ("check folder B", "fs.get_file_info", {"source": "/home/a/shoot B"})
    d, ins = inspect_entry([(*A, 0.4), (*B, 0.3), (*third, 0.2), (*read_b, 0.1)])
    e = ins[0]
    assert e["addressed"] == pytest.approx(0.4, abs=1e-3)          # B (0.3) + the read itself (0.1); C is untouched
    assert e["p_after"] == pytest.approx(0.2, abs=1e-3)            # doubt 0.6 - 0.4 left
    full = c.p_resolve_inspect * (min(0.6 * c.mistake, c.abstain) - c.residual_loss)
    assert 0 < e["gain"] < full                                     # partial, not all-or-nothing


def test_addressed_mass_never_exceeds_the_doubt():
    from controller.value_gate import addressed_mass
    s = scored([(*A, 0.9), (*R, 0.1)])
    assert addressed_mass(s, A[2], R[1], R[2], {"fs.transfer_file"}) <= s.p_wrong + 1e-9


def test_a_commit_tool_reading_is_not_an_inspect_candidate():
    assert inspect_candidates(ctx(), scored([(*A, 0.5), (*B, 0.5)])) == []


def test_confident_call_acts():
    d = decide(policy([(*A, 0.98)], 0.02))
    assert d.move == "act" and d.details["chosen"] is None and d.details["menu"]  # priced, but not worth it


def test_ambiguous_call_with_a_read_the_scorer_proposes_inspects_it_with_exactly_those_arguments():
    d = decide(policy([(*A, 0.4), (*R, 0.3), (*B, 0.3)]))
    assert d.move == "inspect" and d.inspect_tool == "fs.get_file_info" and d.inspect_args == {"source": "/home/a/shoot B"}


def test_the_traced_failure_an_unrelated_zero_argument_read_is_not_chosen():
    zero_arg = ToolInfo("fs.verify_medication_rules", "Unrelated check", {"properties": {}, "required": []}, "verify")
    d = decide(policy([(*A, 0.4), (*R, 0.3), (*B, 0.3)]), ctx(tools=(zero_arg,) + TOOLS))
    assert d.move == "inspect" and d.inspect_tool == "fs.get_file_info"
    assert all(m.get("tool") != "fs.verify_medication_rules" for m in d.details["menu"])


def test_ambiguous_call_with_no_proposed_read_asks_the_templated_question():
    d = decide(policy([(*A, 0.5), (*B, 0.5)]))
    assert d.move == "ask" and d.question == "Which do you mean: (1) copy folder A or (2) copy folder B?"


def test_ask_is_chosen_over_inspect_when_the_inspect_gain_is_smaller():
    costs = Costs(p_resolve_inspect=0.1, p_noinfo=0.0)
    assert decide(policy([(*A, 0.3), (*R, 0.1), (*B, 0.6)], costs=costs)).move == "ask"


def test_no_request_left_takes_the_cheaper_terminal_action():
    assert decide(policy([(*A, 0.5), (*B, 0.5)]), ctx(left=0)).move == "abstain"  # 5.0 > 4.0
    d = decide(policy([(*A, 0.8)], 0.2), ctx(left=0))  # P(wrong) .2 -> act costs 2 < 4
    assert d.move == "act" and d.details["menu"] == []


def test_no_ask_tool_means_no_ask_candidate():
    d = decide(policy([(*A, 0.5), (*B, 0.5)]), ctx(ask=False))
    assert d.move == "abstain" and all(m["move"] != "ask" for m in d.details["menu"])


def test_requests_that_cost_more_than_they_save_are_not_made():
    costs = Costs(ask=50.0, inspect=50.0)
    assert decide(policy([(*A, 0.4), (*R, 0.3), (*B, 0.3)], costs=costs)).move == "abstain"


def test_value_formula_matches_the_documented_expression():
    c = Costs()
    d = decide(policy([(*A, 0.4), (*R, 0.3), (*B, 0.3)], costs=c))
    r = min(0.6 * c.mistake, c.abstain + c.stop_question)
    ask = next(m for m in d.details["menu"] if m["move"] == "ask")
    ins = next(m for m in d.details["menu"] if m["move"] == "inspect")
    # an ask settles the competing state-changing reading (B, 0.3) but not the "check B first" mass
    r_ask = min(max(c.residual, 0.6 - 0.3) * c.mistake, c.abstain + c.stop_question)
    assert ask["value"] == pytest.approx((1 - c.p_noinfo) * (r - r_ask) - c.ask, abs=1e-3)
    assert ask["addressed"] == pytest.approx(0.3, abs=1e-3)
    # the read of B addresses B's mass (0.3) and the scorer's own "check B" reading (0.3): all 0.6 of the doubt
    r_after = min(max(c.residual, 0.6 - 0.6) * c.mistake, c.abstain + c.stop_question)
    assert ins["value"] == pytest.approx(c.p_resolve_inspect * (r - r_after) - c.inspect, abs=1e-3)
    assert ins["addressed"] == pytest.approx(0.6, abs=1e-3)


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


# ---- baselines and ablations ---------------------------------------------------------------------

def test_ablation_policies_are_registered_with_the_right_switches(monkeypatch):
    import controller.policies as pol_mod
    monkeypatch.setattr(pol_mod, "_scorer", lambda: ActionScorer(lambda p, t: "{}", n_samples=1))  # built, never called
    from controller.policies import POLICIES
    for name in ("always_ask", "value_gate_ask_only", "value_gate_inspect_only"):
        assert name in POLICIES
    assert (POLICIES["value_gate_ask_only"]().allow_ask, POLICIES["value_gate_ask_only"]().allow_inspect) == (True, False)
    assert (POLICIES["value_gate_inspect_only"]().allow_ask, POLICIES["value_gate_inspect_only"]().allow_inspect) == (False, True)


def test_ask_only_never_inspects_and_inspect_only_never_asks():
    readings = [(*A, 0.4), (*R, 0.1), (*B, 0.5)]
    assert decide(policy(readings, allow_inspect=False)).move == "ask"
    only_inspect = decide(policy(readings, allow_ask=False))
    assert only_inspect.move == "inspect" and all(m["move"] == "inspect" for m in only_inspect.details["menu"])
    no_read = decide(policy([(*A, 0.5), (*B, 0.5)], allow_ask=False))
    assert no_read.move == "abstain"          # nothing to inspect and asking is off: the terminal action


def test_always_ask_asks_once_per_commit_then_acts():
    from controller.policies import AlwaysAskPolicy
    pol = AlwaysAskPolicy()
    d = asyncio.run(pol.decide(ctx()))
    assert d.move == "ask" and d.question.startswith("I am about to run fs.transfer_file(")
    assert asyncio.run(pol.decide(ctx(left=0))).move == "act"           # the re-issued call
    assert asyncio.run(pol.decide(ctx(ask=False))).move == "act"        # no ask tool: nothing to ask with


def test_always_ask_templated_uses_the_scorers_two_readings():
    from controller.policies import AlwaysAskPolicy
    d = asyncio.run(AlwaysAskPolicy(ActionScorer(lambda p, t: reply([(*A, 0.5), (*B, 0.5)]), n_samples=1, retries=0)).decide(ctx()))
    assert d.question == "Which do you mean: (1) copy folder A or (2) copy folder B?"


# ---- an ask is priced by the doubt its answer can settle (seen in a real run) ---------------------

A2 = ("copy folder A, economy", "fs.transfer_file", {"source": "/home/a/shoot A", "destination": "/backup"})


def test_two_readings_that_both_match_the_proposed_call_give_an_ask_that_cannot_change_the_action():
    # the real run: both top readings were the proposed booking (they differed in wording), the doubt was
    # "wait, the $0 total looks wrong". No reply to "which do you mean" settles that.
    d = decide(policy([(*A, 0.35), (*A2, 0.26), (*NOOP, 0.4)]))
    ask = next(m for m in d.details["menu"] if m["move"] == "ask")
    assert ask["addressed"] == 0.0 and ask["value"] < 0
    assert d.move == "abstain"


def test_the_question_offers_the_proposed_reading_against_the_strongest_conflicting_one():
    q = decide(policy([(*A, 0.3), (*A2, 0.2), (*B, 0.5)])).question
    assert q == "Which do you mean: (1) copy folder A or (2) copy folder B?"


def test_after_the_user_says_there_is_nothing_to_add_no_further_ask_is_offered():
    nothing = [{"tool": "ask_user", "params": {"question": "q"}, "result": "I don't have anything more to add beyond what I wrote."}]
    d = decide(policy([(*A, 0.3), (*B, 0.7)]), ctx(log=nothing))
    assert all(m["move"] != "ask" for m in d.details["menu"])
    assert user_has_nothing_to_add(nothing) and not user_has_nothing_to_add([])
