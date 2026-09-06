import json
from pathlib import Path

import pytest

from voice_agent_eval_lab.scenarios import list_scenarios, load_scenario
from voice_agent_eval_lab.runner import (
    compare_evaluation,
    run_evaluation,
    write_compare_reports,
    write_reports,
)


def test_builtin_scenarios_are_packaged():
    packaged = Path(__file__).parents[1] / "src" / "voice_agent_eval_lab" / "scenario_data"
    assert list_scenarios(packaged) == [
        "arjun_cancel",
        "basic_booking",
        "priya_reschedule",
    ]


def test_run_and_reports(tmp_path):
    report = run_evaluation("basic_booking", "realtime")
    json_path, md_path = write_reports(report, tmp_path)
    assert json.loads(json_path.read_text())["scenario_id"] == "basic_booking"
    assert "Tool recall" in md_path.read_text()
    assert report.evaluation.details["average_latency_ms"] == 310


def test_run_with_audio_writes_one_wav_pair_per_turn(tmp_path):
    audio_root = tmp_path / "audio"
    report = run_evaluation("priya_reschedule", "cascade", audio_root=audio_root)
    assert report.audio_dir is not None
    for turn in report.turns:
        assert turn.user_audio_path is not None
        assert turn.assistant_audio_path is not None
        assert Path(turn.user_audio_path).is_file()
        assert Path(turn.assistant_audio_path).is_file()


def test_compare_runs_every_adapter(tmp_path):
    report = compare_evaluation("basic_booking", ["cascade", "realtime"])
    assert [run.adapter for run in report.runs] == ["cascade", "realtime"]
    json_path, md_path = write_compare_reports(report, tmp_path)
    assert "cascade" in md_path.read_text()
    assert "realtime" in md_path.read_text()
    assert json.loads(json_path.read_text())["scenario_id"] == "basic_booking"


def test_compare_with_degraded_adapter_makes_failure_visible():
    report = compare_evaluation("arjun_cancel", ["cascade", "degraded"])
    scores = {run.adapter: run.evaluation.overall_score for run in report.runs}
    assert scores["cascade"] == 1.0
    assert scores["degraded"] < 0.60


def test_run_evaluation_s2s_mode_writes_audio_and_grades_from_it(tmp_path):
    report = run_evaluation(
        "basic_booking", "mock-s2s", audio_root=tmp_path / "audio", audio_mode="s2s"
    )
    assert report.audio_dir is not None
    for turn in report.turns:
        assert Path(turn.user_audio_path).is_file()
        assert Path(turn.assistant_audio_path).is_file()
        assert turn.time_to_first_audio_byte_ms is not None
    assert report.evaluation.overall_score == 1.0


def test_run_evaluation_s2s_mode_requires_s2s_capable_adapter(tmp_path):
    with pytest.raises(ValueError, match="does not support --audio-mode s2s"):
        run_evaluation("basic_booking", "cascade", audio_root=tmp_path / "audio", audio_mode="s2s")


def test_run_evaluation_s2s_mode_requires_audio_root():
    with pytest.raises(ValueError, match="requires audio synthesis"):
        run_evaluation("basic_booking", "mock-s2s", audio_mode="s2s")


def test_run_evaluation_rejects_unknown_audio_mode(tmp_path):
    with pytest.raises(ValueError, match="Unknown audio_mode"):
        run_evaluation("basic_booking", "cascade", audio_root=tmp_path / "audio", audio_mode="bogus")

def test_list_scenarios_includes_yaml_and_yml(tmp_path):
    """list_scenarios() should discover both .yaml and .yml files."""
    (tmp_path / "alpha.yaml").write_text("id: alpha\nturns: []")
    (tmp_path / "beta.yml").write_text("id: beta\nturns: []")
    assert list_scenarios(tmp_path) == ["alpha", "beta"]


def test_load_scenario_raises_ambiguity_when_both_exist_and_yaml_preferred(tmp_path):
    """load_scenario() should raise ValueError when .yaml and .yml both exist."""
    (tmp_path / "both.yaml").write_text("id: yaml_ver\nturns: []\ntitle: yaml")
    (tmp_path / "both.yml").write_text("id: yml_ver\nturns: []\ntitle: yml")
    with pytest.raises(ValueError, match="Ambiguous"):
        load_scenario("both", tmp_path)


def test_load_scenario_loads_yml_when_no_yaml(tmp_path):
    """load_scenario() should load the .yml file when no .yaml variant exists."""
    (tmp_path / "only_yml.yml").write_text("id: yml_only\nturns: []\ntitle: yml only")
    scenario = load_scenario("only_yml", tmp_path)
    assert scenario.id == "yml_only"


def test_load_scenario_raises_ambiguity_when_both_exist(tmp_path):
    """load_scenario() should raise ValueError when .yaml and .yml both exist."""
    (tmp_path / "ambiguous.yaml").write_text("id: yaml_ver\nturns: []\ntitle: Amb")
    (tmp_path / "ambiguous.yml").write_text("id: yml_ver\nturns: []\ntitle: Amb")
    with pytest.raises(ValueError, match="Ambiguous"):
        load_scenario("ambiguous", tmp_path)


def test_list_scenarios_raises_ambiguity_when_stems_match(tmp_path):
    """list_scenarios() should raise ValueError when .yaml and .yml share the same stem."""
    (tmp_path / "dup2.yaml").write_text("id: dup2_yaml\nturns: []\ntitle: dup2")
    (tmp_path / "dup2.yml").write_text("id: dup2_yml\nturns: []\ntitle: dup2")
    with pytest.raises(ValueError, match="Duplicate scenario stem"):
        list_scenarios(tmp_path)

