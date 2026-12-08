"""Exercise the actual tag-planning shell against the installed release CLI."""

import json
import os
import shlex
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from research_repo_tools.process import run_command

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/prepare-release.yml"
REPOSITORY = "acgetchell/delaunay"
TAG = "v0.8.4"
SHA = "a" * 40
PLANNER = "Assert source and verify original signed evidence"


@pytest.mark.parametrize(("tag", "status"), [(TAG, 0), ("v10.20.0", 0), ("v0.08.4", 1), ("v0.8.4-rc.1", 1), ("v0.8.4+build", 1)])
def test_tag_guard_runs_before_runtime_setup(tmp_path: Path, tag: str, status: int) -> None:
    step = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["verify"]["steps"][0]
    assert step["name"] == "Check the stable release tag"
    result = run_command("bash", ["-euc", step["run"]], cwd=tmp_path, env=os.environ | {"GITHUB_REF_NAME": tag}, check=False)
    assert result.returncode == status, result.stderr


@pytest.mark.parametrize("source", ["main", "moved-tag", "outside-main"])
def test_original_source_shell_checks_tag_before_planning(tmp_path: Path, source: str) -> None:
    """Use the real workflow shell and installed planner, with synthetic Git and provider observations."""
    checkout, runner = tmp_path / "tag source café", tmp_path / "runner temp café"
    (checkout / "tooling").mkdir(parents=True)
    runner.mkdir()
    for name in ("Cargo.toml", "pyproject.toml", ".python-version", "tooling/release-evidence.toml"):
        shutil.copyfile(ROOT / name, checkout / name)
    policy = checkout / "tooling/release-evidence.toml"
    output = runner / "github-output"
    output.touch()
    fake_provider = runner / "provider.py"
    fake_provider.write_text(
        """
import sys
from research_repo_tools import draft_workflow, release_interfaces
from research_repo_tools.cli import main

# Only provider/source observations are synthetic. The installed CLI still
# resolves paths, loads the real consumer policy, and freezes the handoff.
release_interfaces._checkout = lambda *args, **kwargs: None
draft_workflow.check_release_source = lambda *args, **kwargs: None
draft_workflow.notes = lambda *args: ("Original notes café\u005cn", None, None)
draft_workflow.verify_release_evidence = lambda *args, **kwargs: b'{"original": "native selection"}'
sys.exit(main(sys.argv[1:]))
""",
        encoding="utf-8",
    )
    verify = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["verify"]["steps"]
    script = next(step["run"] for step in verify if step.get("name") == PLANNER)
    interpreter = '"$RUNNER_TEMP/test-runtime/bin/python"'
    assert script.count(interpreter) == 2
    script = script.replace(interpreter, "runtime")
    bootstrap = f"""runtime() {{
    [[ "$1 $2 $3 $4" == '-I -B -m research_repo_tools' ]] || return 91
    shift 4
    if [[ "$4 $5" == 'evidence wait' ]]; then return 0; fi
    {shlex.quote(Path(sys.executable).as_posix())} -I {shlex.quote(fake_provider.as_posix())} "$@"
}}
git() {{
    case "$*" in
        "--no-pager rev-parse $GITHUB_REF^{{commit}}") printf '%s\\n' "$TAG_COMMIT" ;;
        "--no-pager rev-parse $GITHUB_SHA^{{commit}}") printf '%s\\n' "$GITHUB_SHA" ;;
        "--no-pager merge-base --is-ancestor $GITHUB_SHA origin/main"|"--no-pager merge-base --is-ancestor $TAG_COMMIT origin/main")
            [[ "$SOURCE" != outside-main ]] ;;
        *) return 92 ;;
    esac
}}
gh() {{
    [[ "$*" == "api repos/$GITHUB_REPOSITORY --jq .default_branch" ]] || return 96
    printf 'main\\n'
}}
cargo() {{ exit 93; }}
just() {{ exit 94; }}
uv() {{ exit 95; }}
"""
    environment = os.environ | {
        "SOURCE": source,
        "TAG_COMMIT": "b" * 40 if source == "moved-tag" else SHA,
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": f"refs/tags/{TAG}",
        "GITHUB_SHA": SHA,
        "RELEASE_TAG": TAG,
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_WORKSPACE": checkout.as_posix(),
        "RUNNER_TEMP": runner.as_posix(),
        "GITHUB_OUTPUT": output.as_posix(),
    }
    result = run_command("bash", ["-euc", bootstrap + script], cwd=checkout, env=environment, check=False)
    handoff = runner / "handoff/handoff.json"
    if source != "main":
        assert result.returncode == 1, result.stderr
        if source == "moved-tag":
            assert "The fetched tag differs from the original push commit" in result.stderr
        assert not handoff.exists()
        assert output.read_bytes() == b""
    else:
        assert result.returncode == 0, result.stderr
        data = json.loads(handoff.read_bytes())
        assert data["source"] == {"ref": f"refs/tags/{TAG}", "commit": SHA}
        assert data["evidence_policy"].encode() == policy.read_bytes()
        assert data["selection"] == {"original": "native selection"}
        assert data["notes"] == "Original notes café\n"
        assert output.read_text(encoding="utf-8") == f"commit={SHA}\n"


def test_draft_job_retains_receipt_and_full_recovery_state() -> None:
    """The shared writer has isolated draft authority and retains the original state."""
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    assert workflow[True] == {"push": {"tags": ["v*"]}}
    assert workflow["concurrency"]["cancel-in-progress"] is False
    job = workflow["jobs"]["prepare"]
    assert job["needs"] == "verify"
    assert job["permissions"] == {"contents": "write", "actions": "read", "checks": "read"}
    assert job["env"]["HANDOFF_ATTEMPT"] == "${{ needs.verify.outputs.attempt }}"
    assert job["env"]["RUNTIME_DIGEST"] == "${{ needs.verify.outputs.runtime-policy }}"
    assert "environment" not in job
    assert not any(step.get("uses", "").startswith("actions/checkout@") for step in job["steps"])
    receipt, state = job["steps"][-2:]
    assert receipt["if"] == state["if"] == "always()"
    assert "draft-state/draft-receipt.json" in receipt["with"]["path"]
    assert "draft-state/target.json" in receipt["with"]["path"]
    assert state["with"]["path"].endswith("/draft-state/*")
