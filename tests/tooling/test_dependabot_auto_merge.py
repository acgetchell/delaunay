"""Check the consumer boundary of the shared Dependabot approval workflow."""

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from research_repo_tools.process import run_command as run_safe_command

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/dependabot-auto-merge.yml"
CONFIG = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
JOB = CONFIG["jobs"]["approve-and-enable-auto-merge"]
POLICY = json.loads(JOB["with"]["policy"])


def test_approval_runs_from_trusted_base_without_consumer_code() -> None:
    """Privileged automation can only call the reviewed shared workflow."""
    assert set(CONFIG["on"]) == {"pull_request_target"}
    event = CONFIG["on"]["pull_request_target"]
    assert event["branches"] == ["main"]
    assert set(event["types"]) == {"opened", "reopened", "ready_for_review", "synchronize"}
    assert CONFIG["permissions"] == {}
    assert set(CONFIG["jobs"]) == {"approve-and-enable-auto-merge"}
    assert set(JOB) == {"permissions", "uses", "with"}
    assert JOB["permissions"] == {"contents": "write", "pull-requests": "write"}
    reference, revision = JOB["uses"].rsplit("@", 1)
    assert reference == "acgetchell/research-repo-tools/.github/workflows/dependabot-approve.yml"
    assert re.fullmatch(r"[0-9a-f]{40}", revision)
    assert set(JOB["with"]) == {"repository", "policy"}
    assert JOB["with"]["repository"] == "acgetchell/delaunay"


def test_dependency_policy_covers_declared_ecosystems_and_resolution_roots() -> None:
    """Dependency approval includes the isolated checkpoint Cargo root."""
    dependabot = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    ecosystems = {update["package-ecosystem"].replace("-", "_") for update in dependabot["updates"]}
    assert set(POLICY) == ecosystems
    assert set(POLICY["cargo"]["files"]) == {
        "Cargo.toml",
        "Cargo.lock",
        "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml",
        "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.lock",
    }
    assert set(POLICY["uv"]["files"]) == {"pyproject.toml", "uv.lock"}


def test_actions_policy_covers_consumer_workflows_and_composite_actions() -> None:
    """Ordinary dependencies are automatic; publishing changes require human review."""
    paths = {
        path.relative_to(ROOT).as_posix()
        for directory in (ROOT / ".github/workflows", ROOT / ".github/actions")
        for path in directory.rglob("*")
        if path.suffix in {".yml", ".yaml"} and (directory.name == "workflows" or path.stem == "action")
    }
    manual_review = {".github/workflows/publish-crates.yml", ".github/workflows/prepare-release.yml"}
    assert manual_review <= paths
    assert set(POLICY["github_actions"]["files"]) == paths - manual_review
    for ecosystem in POLICY.values():
        files = ecosystem["files"]
        assert len(files) == len(set(files))
        assert all((ROOT / path).is_file() for path in files)


def test_reviewed_trigger_exception_is_narrow_in_uploaded_sarif(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SARIF omits the reviewed caller and still flags the same trigger elsewhere."""
    directory = tmp_path / ".github/workflows"
    directory.mkdir(parents=True)
    reviewed = directory / WORKFLOW.name
    unreviewed = directory / "unreviewed.yml"
    for path in (reviewed, unreviewed):
        path.write_text(WORKFLOW.read_text(encoding="utf-8"), encoding="utf-8")
    rejected = [unreviewed]
    for name, trigger in {
        "scalar": "on: pull_request_target",
        "flow": "on: [push, 'pull_request_target']",
        "block": "on:\n  - push\n  - pull_request_target",
        "mapping": "'on': { 'pull_request_target': {branches: [main]} }",
    }.items():
        path = directory / f"{name}.yml"
        path.write_text(trigger + "\njobs: {}\n", encoding="utf-8")
        rejected.append(path)
    allowed = directory / "allowed.yml"
    allowed.write_text("on: [push, pull_request]\nenv:\n  EXAMPLE: pull_request_target\n", encoding="utf-8")
    monkeypatch.setenv("SEMGREP_SETTINGS_FILE", str(tmp_path / "semgrep-settings.yml"))
    result = run_safe_command(
        "semgrep",
        [
            "scan",
            "--config",
            str(ROOT / "semgrep.yaml"),
            "--sarif",
            "--no-rewrite-rule-ids",
            "--error",
            "--metrics=off",
            "--disable-version-check",
            "--no-git-ignore",
            str(reviewed),
            str(allowed),
            *map(str, rejected),
        ],
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    findings = [finding for run in json.loads(result.stdout)["runs"] for finding in run["results"]]
    assert all(finding["ruleId"] == "delaunay.github-actions.no-pull-request-target" for finding in findings)
    uris = [finding["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for finding in findings]
    assert sorted(Path(uri).name for uri in uris) == sorted(path.name for path in rejected)
    assert {(tmp_path / uri).resolve() for uri in uris} == {path.resolve() for path in rejected}
