"""Verification tests for Phase 15 packaging, Makefile, Docker, and CI configs."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_packaging_files_exist_and_dockerignore_excludes_raw_data() -> None:
    """Dockerfile, .dockerignore, and Makefile exist with safe exclusions."""
    dockerfile = ROOT / "Dockerfile"
    dockerignore = ROOT / ".dockerignore"
    makefile = ROOT / "Makefile"

    assert dockerfile.is_file()
    assert dockerignore.is_file()
    assert makefile.is_file()

    docker_text = dockerfile.read_text(encoding="utf-8")
    assert "python:3.11-slim" in docker_text
    assert "USER appuser" in docker_text
    assert "HEALTHCHECK" in docker_text

    ignore_lines = {line.strip() for line in dockerignore.read_text(encoding="utf-8").splitlines()}
    assert "data/raw/" in ignore_lines
    assert "venv/" in ignore_lines

    make_text = makefile.read_text(encoding="utf-8")
    for target in ("lint:", "test:", "cov:", "app:", "retrain:", "docker-build:"):
        assert target in make_text


def test_github_actions_ci_workflow_is_valid_yaml() -> None:
    """CI workflow YAML parses cleanly and runs both ruff and pytest."""
    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()

    data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert data["name"] == "AgroVision CI"
    steps = data["jobs"]["lint-and-test"]["steps"]
    commands = "\n".join(str(s.get("run", "")) for s in steps)
    assert "ruff check" in commands
    assert "pytest" in commands
