from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_agent_eval_lab.adapters import MockCascadeAdapter
from voice_agent_eval_lab.grading import evaluate, grade_turn
from voice_agent_eval_lab.models import ToolCall, Turn
from voice_agent_eval_lab.scenarios import load_scenario


def test_packaged_barge_in_scenario_matches_source_and_passes():
    root = Path(__file__).resolve().parents[1]
    packaged = root / "src" / "voice_agent_eval_lab" / "scenario_data"
    source = root / "scenarios"
    assert (packaged / "barge_in.yaml").read_bytes() == (source / "barge_in.yaml").read_bytes()
    scenario = load_scenario("barge_in", packaged)
    assert [turn.expected_tools for turn in scenario.turns] == [
        ["quote_express"],
        ["find_pickup_points"],
        ["reserve_pickup"],
        [],
    ]
    assert all("upgrade_shipping" in turn.forbidden_tools for turn in scenario.turns)
    assert "standard shipping" in scenario.turns[1].must_include
    assert "locker B" in scenario.turns[-1].must_include
    evaluation = evaluate(scenario, MockCascadeAdapter().execute(scenario))
    assert evaluation.overall_score == 1
    assert len(evaluation.turn_grades) == 4


@pytest.mark.parametrize("index", range(4))
def test_superseded_action_fails_even_with_perfect_recall(index):
    scenario = load_scenario("barge_in")
    results = MockCascadeAdapter().execute(scenario)
    results[index].tool_calls.append(ToolCall(name="upgrade_shipping"))
    evaluation = evaluate(scenario, results)
    assert evaluation.tool_recall == 1
    assert evaluation.overall_score < 1
    grade = evaluation.turn_grades[index]
    assert grade.index == index
    assert grade.failed_rules == ["forbidden_tool_called"]
    assert grade.score == (0.8571 if index == 3 else 0.875)


def test_forbidden_tools_apply_to_audio_only_results(tmp_path):
    scenario = load_scenario("barge_in")
    result = MockCascadeAdapter().execute(scenario)[1]
    result.assistant = ""
    wav = tmp_path / "response.wav"
    wav.write_bytes(b"\0" * 100)
    result.assistant_audio_path = str(wav)
    result.tool_calls.extend([ToolCall(name="upgrade_shipping")] * 2)
    grade = grade_turn(scenario, scenario.turns[1], result, 1)
    assert grade.failed_rules == ["forbidden_tool_called"]
    assert grade.score == 0.75


def test_unspecified_tools_stay_allowed_and_contradictory_rules_are_rejected():
    scenario = load_scenario("basic_booking")
    result = MockCascadeAdapter().execute(scenario)[0]
    result.tool_calls.append(ToolCall(name="log_event"))
    assert grade_turn(scenario, scenario.turns[0], result, 0).score == 1
    with pytest.raises(ValidationError, match="upgrade_shipping"):
        Turn(user="Wait!", expected_tools=["upgrade_shipping"], forbidden_tools=["upgrade_shipping"])
