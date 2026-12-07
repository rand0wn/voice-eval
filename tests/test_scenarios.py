import pytest

from voice_agent_eval_lab.scenarios import list_scenarios, load_scenario, scenario_files

SCENARIO = """\
id: {id}
title: Example
turns:
  - user: Please help me
"""


def test_list_and_load_support_yaml_and_yml_deterministically(tmp_path):
    (tmp_path / "zeta.yaml").write_text(SCENARIO.format(id="zeta"), encoding="utf-8")
    (tmp_path / "alpha.yml").write_text(SCENARIO.format(id="alpha"), encoding="utf-8")
    (tmp_path / "beta.yml").write_text(SCENARIO.format(id="beta"), encoding="utf-8")

    assert [path.name for path in scenario_files(tmp_path)] == [
        "alpha.yml",
        "beta.yml",
        "zeta.yaml",
    ]
    assert list_scenarios(tmp_path) == ["alpha", "beta", "zeta"]
    assert load_scenario("alpha", tmp_path).id == "alpha"
    assert load_scenario("alpha.yml", tmp_path).id == "alpha"
    assert load_scenario("zeta", tmp_path).id == "zeta"


def test_ambiguous_yaml_and_yml_raise_clear_error(tmp_path):
    (tmp_path / "dup.yaml").write_text(SCENARIO.format(id="dup_yaml"), encoding="utf-8")
    (tmp_path / "dup.yml").write_text(SCENARIO.format(id="dup_yml"), encoding="utf-8")

    with pytest.raises(ValueError, match="Ambiguous scenario 'dup'"):
        load_scenario("dup", tmp_path)

    with pytest.raises(ValueError, match="Ambiguous scenario 'dup'"):
        list_scenarios(tmp_path)

    with pytest.raises(ValueError, match="Ambiguous scenario 'dup'"):
        scenario_files(tmp_path)


def test_load_missing_scenario_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="Scenario not found: missing"):
        load_scenario("missing", tmp_path)
