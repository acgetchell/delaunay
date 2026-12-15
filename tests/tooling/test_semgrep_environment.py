"""Published shared scanner selection preserves the consumer's fixture gates."""

import json
import os
import sys
import sysconfig
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
from research_repo_tools import semgrep_tool
from research_repo_tools.process import run_command

ROOT = Path(__file__).resolve().parents[2]


def test_scanner_verification_uses_standard_environment() -> None:
    """The shared verifier must select the scanner from the locked environment."""
    previous_version, previous_path = version("semgrep"), os.environ.get("PATH")
    assert sys.version_info[:2] == (3, 15)
    scanner = semgrep_tool.verify(ROOT)
    expected = Path(sysconfig.get_path("scripts")) / ("semgrep.exe" if os.name == "nt" else "semgrep")
    assert scanner.path.samefile(expected)
    assert scanner.version == previous_version == version("semgrep")
    assert os.environ.get("PATH") == previous_path


def test_semgrep_policy_uses_shared_constraints_and_keeps_the_reviewed_trigger_exception() -> None:
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(manifest["tool"]["uv"]["override-dependencies"]) == set(semgrep_tool.constraints())
    selected = manifest["tool"]["research-repo-tools"]["semgrep"]["shared-rules"]
    assert set(selected) == {
        "rrt.github-actions.checkout-persist-credentials-false",
        "rrt.github-actions.github-script-no-expression-interpolation",
        "rrt.github-actions.uv-sync-locked-in-workflows",
    }


@pytest.mark.parametrize(
    ("source", "diagnostic"),
    [("print('blocked')", ""), ("print('allowed')", "expected finding not reported"), ("print('blocked')\nprint('blocked')", "unexpected finding")],
)
def test_real_fixture_checker_keeps_positive_negative_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, diagnostic: str) -> None:
    """Actual native scans accept a match and reject missing or extra findings."""
    configuration = tmp_path / "scanner.toml"
    configuration.write_text(
        '[semgrep]\nconfig = "rules.yaml"\nfixtures = "fixture.py"\nnamespace = "delaunay."\ncwd = "."\n',
        encoding="utf-8",
    )
    (tmp_path / "rules.yaml").write_text(
        json.dumps(
            {"rules": [{"id": "delaunay.fixture", "languages": ["python"], "message": "fixture violation", "severity": "ERROR", "pattern": "print('blocked')"}]}
        ),
        encoding="utf-8",
    )
    (tmp_path / "fixture.py").write_text(f"# ruleid: delaunay.fixture\n{source}\n# ok: delaunay.fixture\nprint('allowed')\n", encoding="utf-8")
    # A broken ambient scanner must not be selected by either native launcher.
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    for name in ("semgrep", "pysemgrep"):
        binary = ambient / name
        binary.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8", newline="\n")
        binary.chmod(0o755)
        if os.name == "nt":
            (ambient / f"{name}.cmd").write_text("@echo off\nexit /b 97\n", encoding="utf-8")
    monkeypatch.setenv("PATH", os.pathsep.join([str(ambient), os.environ["PATH"]]))
    previous_path = os.environ["PATH"]
    # Exercise the real consumer entry point: uv activates the locked scripts
    # directory before Semgrep's launcher resolves its pysemgrep helper.
    result = run_command(
        "uv",
        [
            "run",
            "--locked",
            "--no-sync",
            "--group",
            "dev",
            "research-repo-tools",
            "--config",
            str(configuration),
            "--root",
            str(tmp_path),
            "semgrep",
            "check-fixtures",
        ],
        cwd=ROOT,
        env=dict(os.environ),
        timeout=120,
        check=False,
    )
    assert result.returncode == (1 if diagnostic else 0), result.stderr
    errors = result.stderr
    if diagnostic:
        assert "delaunay.fixture" in errors
        assert diagnostic in errors
    else:
        assert not errors
    assert os.environ["PATH"] == previous_path
