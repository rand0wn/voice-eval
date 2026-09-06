from __future__ import annotations

import os
from pathlib import Path

import yaml

from .models import Scenario


def default_scenario_dir() -> Path:
    """Resolve the scenario directory.

    Honors `VOICE_EVAL_SCENARIO_DIR` first. Falls back to the repository
    scenario directory for editable installs, then to scenarios bundled
    inside the installed package. The final current-working-directory
    fallback remains useful for ad-hoc source deployments.
    """
    env_dir = os.getenv("VOICE_EVAL_SCENARIO_DIR")
    if env_dir:
        return Path(env_dir)

    repo_relative = Path(__file__).resolve().parents[2] / "scenarios"
    if repo_relative.is_dir():
        return repo_relative

    packaged = Path(__file__).resolve().parent / "scenario_data"
    if packaged.is_dir():
        return packaged

    return Path.cwd() / "scenarios"


def _resolve_scenario_path(name: str, directory: Path) -> Path:
    """Resolve a scenario name to its file path, checking both .yaml and .yml.

    Raises FileNotFoundError if the scenario does not exist.
    Raises ValueError if both .yaml and .yml variants exist (ambiguity).
    """
    yaml_path = directory / f"{name}.yaml"
    yml_path = directory / f"{name}.yml"
    if yaml_path.is_file() and yml_path.is_file():
        raise ValueError(
            f"Ambiguous scenario name {name!r}: both {yaml_path.name} and {yml_path.name} "
            "exist. Remove one to resolve."
        )
    if yaml_path.is_file():
        return yaml_path
    if yml_path.is_file():
        return yml_path
    raise FileNotFoundError(f"Scenario not found: {name}")


def load_scenario(name: str, directory: Path | None = None) -> Scenario:
    directory = directory or default_scenario_dir()
    path = _resolve_scenario_path(name, directory)
    return Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def list_scenarios(directory: Path | None = None) -> list[str]:
    directory = directory or default_scenario_dir()
    # Collect all .yaml and .yml stems, flagging duplicates
    seen: dict[str, list[Path]] = {}
    for ext in ("*.yaml", "*.yml"):
        for path in directory.glob(ext):
            stem = path.stem
            seen.setdefault(stem, []).append(path)

    # Build the sorted list, raising on duplicates
    result: list[str] = []
    for stem in sorted(seen):
        paths = seen[stem]
        if len(paths) > 1:
            names = ", ".join(p.name for p in paths)
            raise ValueError(
                f"Duplicate scenario stem {stem!r}: found {names}. "
                "Remove one to resolve."
            )
        result.append(stem)
    return result
