"""Compare saved evaluation reports without replaying conversations."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from html import escape
from pathlib import Path

from pydantic import ValidationError

from .models import RunReport, SuiteReport


def _version_one(value: dict) -> bool:
    # The original CLI reports have no version field.
    version = value.get("schema_version", 1)
    return type(version) is int and version == 1


def _read(path: Path) -> tuple[str, dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not _version_one(data):
            raise ValueError("Unsupported report schema")
        if "runs" in data:
            if "scenario_id" in data:
                raise ValueError("Use a run or suite, not an adapter comparison")
            suite = SuiteReport.model_validate(data, strict=True)
            runs = suite.runs
            if (
                not runs
                or suite.scenario_count != len(runs)
                or any(run.adapter != suite.adapter for run in runs)
            ):
                raise ValueError("Inconsistent suite count or adapter")
            if not all(_version_one(item) for item in data["runs"]):
                raise ValueError("Unsupported nested run schema")
            kind = "suite"
        else:
            runs = [RunReport.model_validate(data, strict=True)]
            kind = "run"
    except (json.JSONDecodeError, ValidationError, UnicodeError) as exc:
        # A validation error may contain part of a private conversation.
        raise ValueError(f"Invalid run or suite report: {path}") from exc

    metrics = {}
    for run in runs:
        key = (run.scenario_id, run.adapter)
        if not all(part.strip() for part in key) or key in metrics:
            raise ValueError(f"Empty or duplicate scenario/adapter key in {path}")
        score = run.evaluation.overall_score
        recall = run.evaluation.tool_recall
        latency = run.evaluation.details.get("p95_ms")
        if not (0 <= score <= 1 and 0 <= recall <= 1):
            raise ValueError(f"Expected score and tool recall in [0, 1] in {path}")
        if type(latency) not in (int, float) or not 0 <= latency <= sys.float_info.max:
            raise ValueError(f"Missing or invalid p95_ms in {path}")
        metrics[key] = {"overall_score": score, "tool_recall": recall, "p95_ms": latency}
    return kind, metrics


def _identity(key: tuple[str, str]) -> dict:
    return {"scenario_id": key[0], "adapter": key[1]}


def diff_reports(baseline: Path, current: Path, limits: dict[str, float | None]) -> dict:
    kind, before = _read(baseline)
    current_kind, after = _read(current)
    if kind != current_kind:
        raise ValueError("Compare two runs or two suites")
    matched = []
    for key in sorted(before.keys() & after.keys()):
        row = _identity(key)
        failures = []
        for metric, old in before[key].items():
            new = after[key][metric]
            # Compare decimal report values so an exact threshold is inclusive.
            delta = Decimal(str(new)) - Decimal(str(old))
            row[metric] = {"baseline": old, "current": new, "delta": float(delta)}
            regression = delta if metric == "p95_ms" else -delta
            limit = limits.get(metric)
            if limit is not None and regression > Decimal(str(limit)):
                failures.append(metric)
        matched.append({**row, "failures": failures})
    return {
        "schema_version": 1,
        "kind": kind,
        "limits": limits,
        "matched": matched,
        "missing": [_identity(k) for k in sorted(before.keys() - after.keys())],
        "added": [_identity(k) for k in sorted(after.keys() - before.keys())],
    }


def _cell(text: str) -> str:
    return escape(" ".join(text.splitlines())).replace("|", "\\|")


def diff_markdown(report: dict) -> str:
    lines = [
        "# Baseline comparison",
        "",
        "Changes are current minus baseline. P95 is in milliseconds.",
        "",
        "| Scenario | Adapter | Metric | Baseline | Current | Change | Gate |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for row in report["matched"]:
        for name, limit in report["limits"].items():
            values = row[name]
            gate = (
                "—"
                if limit is None
                else f"{'FAIL' if name in row['failures'] else 'pass'} ({limit:g})"
            )
            lines.append(
                f"| {_cell(row['scenario_id'])} | {_cell(row['adapter'])} | {name} "
                f"| {values['baseline']:g} | {values['current']:g} | {values['delta']:+g} | {gate} |"
            )
    if not report["matched"]:
        lines += ["", "**No matching scenarios and adapters.**"]
    for group in ("missing", "added"):
        lines += ["", f"## {group.title()} ({len(report[group])})"]
        for item in report[group]:
            lines.append(f"- {_cell(item['scenario_id'])} ({_cell(item['adapter'])})")
    return "\n".join(lines) + "\n"
