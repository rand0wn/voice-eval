import json
import sys

import pytest

from voice_agent_eval_lab.cli import main
from voice_agent_eval_lab.runner import run_evaluation, run_suite


def compare(monkeypatch, tmp_path, before, after, *flags, code=0):
    files = [tmp_path / name for name in ("old.json", "new.json")]
    for path, data in zip(files, (before, after)):
        path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["voice-eval", "diff", *map(str, files), "--output", str(tmp_path), *flags]
    )
    if code:
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == code
    else:
        main()
    if code == 2 and not (tmp_path / "diff.json").exists():
        return
    return json.loads((tmp_path / "diff.json").read_text(encoding="utf-8"))


def test_diff_run_limits_are_inclusive(monkeypatch, tmp_path):
    old = run_evaluation("basic_booking", "cascade").model_dump(mode="json")
    old["evaluation"]["overall_score"] = 0.8
    new = run_evaluation("basic_booking", "cascade").model_dump(mode="json")
    new["evaluation"]["overall_score"] = 0.7
    new["evaluation"]["tool_recall"] -= 0.1
    new["evaluation"]["details"]["p95_ms"] += 50
    result = compare(
        monkeypatch,
        tmp_path,
        old,
        new,
        "--max-score-drop",
        "0.1",
        "--max-tool-recall-drop",
        "0.1",
        "--max-p95-increase-ms",
        "50",
    )
    assert result["matched"][0]["overall_score"]["delta"] == -0.1
    assert result["matched"][0]["failures"] == []


@pytest.mark.parametrize(
    "flag, metric",
    [
        ("--max-score-drop", "overall_score"),
        ("--max-tool-recall-drop", "tool_recall"),
        ("--max-p95-increase-ms", "p95_ms"),
    ],
)
def test_diff_gate_writes_both_reports(monkeypatch, tmp_path, flag, metric):
    old = run_suite("cascade").model_dump(mode="json")
    new = run_suite("cascade").model_dump(mode="json")
    new["runs"].reverse()
    run = new["runs"][0]
    if metric == "p95_ms":
        run["evaluation"]["details"][metric] += 1
    else:
        run["evaluation"][metric] -= 0.1
    result = compare(monkeypatch, tmp_path, old, new, flag, "0", code=1)
    failed = [row for row in result["matched"] if row["failures"]]
    assert len(failed) == 1
    assert failed[0]["scenario_id"] == run["scenario_id"]
    assert failed[0]["failures"] == [metric]
    md = (tmp_path / "diff.md").read_text(encoding="utf-8")
    assert metric in md and run["scenario_id"] in md
    assert "assistant" not in json.dumps(result)


def test_diff_coverage_is_separate(monkeypatch, tmp_path):
    old = run_suite("cascade").model_dump(mode="json")
    new = run_suite("cascade").model_dump(mode="json")
    new["runs"][0]["scenario_id"] = "new|one"
    result = compare(monkeypatch, tmp_path, old, new, "--max-score-drop", "0")
    assert result["added"] == [{"scenario_id": "new|one", "adapter": "cascade"}]
    assert result["missing"][0]["scenario_id"] == old["runs"][0]["scenario_id"]
    assert len(result["matched"]) == len(old["runs"]) - 1
    assert "new\\|one" in (tmp_path / "diff.md").read_text(encoding="utf-8")


def test_adapter_change_cannot_silently_pass(monkeypatch, tmp_path):
    old, new = [
        run_evaluation("basic_booking", a).model_dump(mode="json") for a in ("cascade", "degraded")
    ]
    result = compare(monkeypatch, tmp_path, old, new, code=2)
    assert not result["matched"]
    assert result["added"][0]["adapter"] == "degraded"
    assert result["missing"][0]["adapter"] == "cascade"


@pytest.mark.parametrize(
    "problem",
    [
        "schema",
        "nested_version",
        "count",
        "duplicate",
        "adapter",
        "nan",
        "missing",
        "string",
        "negative",
        "compare",
        "shape",
        "bool",
    ],
)
def test_diff_rejects_incompatible_inputs(monkeypatch, tmp_path, problem):
    old = run_suite("cascade").model_dump(mode="json")
    new = run_suite("cascade").model_dump(mode="json")
    run = new["runs"][0]
    evaluation = run["evaluation"]
    if problem == "schema":
        new["schema_version"] = 2
    elif problem == "nested_version":
        run["schema_version"] = "future"
    elif problem == "count":
        new["scenario_count"] += 1
    elif problem == "duplicate":
        new["runs"][1] = run
    elif problem == "adapter":
        run["adapter"] = "different"
    elif problem == "nan":
        evaluation["tool_recall"] = float("nan")
    elif problem == "missing":
        del evaluation["details"]["p95_ms"]
    elif problem == "string":
        evaluation["details"]["p95_ms"] = "25"
    elif problem == "negative":
        evaluation["details"]["p95_ms"] = -1
    elif problem == "compare":
        new = {"runs": new["runs"], "scenario_id": "test", "id": "x"}
    elif problem == "shape":
        new = run
    else:
        evaluation["overall_score"] = True
    compare(monkeypatch, tmp_path, old, new, code=2)


def test_diff_accepts_versioned_improvements(monkeypatch, tmp_path):
    old = run_evaluation("basic_booking", "cascade").model_dump(mode="json")
    new = run_evaluation("basic_booking", "cascade").model_dump(mode="json")
    old["evaluation"]["details"]["p95_ms"] += 50
    new["schema_version"] = 1
    result = compare(monkeypatch, tmp_path, old, new, "--max-p95-increase-ms", "0")
    assert result["matched"][0]["p95_ms"]["delta"] == -50


def test_diff_does_not_overwrite_input(monkeypatch, tmp_path):
    path = tmp_path / "diff.json"
    data = run_evaluation("basic_booking", "cascade").model_dump_json()
    path.write_text(data, encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["voice-eval", "diff", str(path), str(path), "--output", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert path.read_text(encoding="utf-8") == data


def test_diff_does_not_expose_invalid_report_contents(monkeypatch, tmp_path, capsys):
    old = run_evaluation("basic_booking", "cascade").model_dump(mode="json")
    invalid = {**old, "turns": ["example private transcript"]}
    compare(monkeypatch, tmp_path, old, invalid, code=2)
    output = capsys.readouterr()
    assert "Invalid run or suite report" in output.err
    assert "example private transcript" not in output.out + output.err
    assert not (tmp_path / "diff.json").exists()
    assert not (tmp_path / "diff.md").exists()


@pytest.mark.parametrize(
    ("flag", "limit"),
    [
        ("--max-score-drop", "-1"),
        ("--max-tool-recall-drop", "1.1"),
        ("--max-p95-increase-ms", "nan"),
    ],
)
def test_invalid_diff_limit_writes_no_report(monkeypatch, tmp_path, flag, limit):
    old = run_evaluation("basic_booking", "cascade").model_dump(mode="json")
    compare(monkeypatch, tmp_path, old, old, flag, limit, code=2)
    assert not (tmp_path / "diff.json").exists()
    assert not (tmp_path / "diff.md").exists()


def test_unconfigured_drop_is_reported_without_failing(monkeypatch, tmp_path):
    old = run_evaluation("basic_booking", "cascade").model_dump(mode="json")
    new = run_evaluation("basic_booking", "cascade").model_dump(mode="json")
    new["evaluation"]["overall_score"] = 0
    result = compare(monkeypatch, tmp_path, old, new, "--max-tool-recall-drop", "0")
    row = result["matched"][0]
    assert row["overall_score"]["delta"] < 0
    assert row["failures"] == []
