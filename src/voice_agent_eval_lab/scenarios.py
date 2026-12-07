from __future__ import annotations

import os
from pathlib import Path

import yaml

from .models import Scenario


SCENARIO_EXTENSIONS = (".yaml", ".yml")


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


def scenario_files(directory: Path | None = None) -> list[Path]:
    """Return all ``.yaml``/``.yml`` scenario files in deterministic filename order."""
    directory = directory or default_scenario_dir()
    if not directory.is_dir():
        return []

    by_stem: dict[str, list[Path]] = {}
    for ext in SCENARIO_EXTENSIONS:
        for path in directory.glob(f"*{ext}"):
            if path.is_file():
                by_stem.setdefault(path.stem, []).append(path)

    for stem, paths in sorted(by_stem.items()):
        if len(paths) > 1:
            names = ", ".join(p.name for p in sorted(paths, key=lambda p: p.name))
            raise ValueError(f"Ambiguous scenario '{stem}': multiple files found ({names})")

    return sorted((paths[0] for paths in by_stem.values()), key=lambda path: path.name)


def resolve_scenario_path(name: str, directory: Path | None = None) -> Path:
    """Resolve a scenario name (or explicit ``.yaml``/``.yml`` filename) to its file."""
    directory = directory or default_scenario_dir()
    matches = [
        path
        for ext in SCENARIO_EXTENSIONS
        if (path := directory / f"{name}{ext}").is_file()
    ]
    if len(matches) > 1:
        names = ", ".join(path.name for path in matches)
        raise ValueError(f"Ambiguous scenario '{name}': multiple files found ({names})")
    if matches:
        return matches[0]
    if Path(name).suffix in SCENARIO_EXTENSIONS:
        explicit = directory / name
        if explicit.is_file():
            return explicit
    raise FileNotFoundError(f"Scenario not found: {name}")


def load_scenario_file(path: Path) -> Scenario:
    """Parse and validate a scenario YAML file."""
    return Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_scenario(name: str, directory: Path | None = None) -> Scenario:
    return load_scenario_file(resolve_scenario_path(name, directory))


def list_scenarios(directory: Path | None = None) -> list[str]:
    return sorted(path.stem for path in scenario_files(directory))
