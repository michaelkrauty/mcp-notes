from __future__ import annotations

import tomllib
from pathlib import Path

import mcp_notes

ROOT = Path(__file__).resolve().parents[1]


def test_vector_core_dependency_is_pinned() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject["project"]["dependencies"]

    vector_specs = [dep for dep in dependencies if dep.startswith("vector-core @ git+")]

    assert vector_specs == [
        "vector-core @ git+https://github.com/michaelkrauty/vector-core.git@v3.0.0"
    ]

    uv_sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    assert uv_sources.get("vector-core", {}).get("tag") == "v3.0.0"


def test_readme_install_example_uses_current_vector_core_pin() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "vector-core.git@v3.0.0" in readme
    assert "mcp-notes.git@v1.0.0" not in readme


def test_latest_release_matches_the_project_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    releases = changelog.replace("## [Unreleased]", "", 1)
    assert releases.partition("## [")[2].startswith(f"{mcp_notes.__version__}] - ")


def test_runtime_version_matches_project_metadata() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert mcp_notes.__version__ == pyproject["project"]["version"]
