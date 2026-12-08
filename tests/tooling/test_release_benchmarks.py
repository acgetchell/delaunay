"""Check the Delaunay benchmark attachment workflow against the RRT staged-transfer contract."""

import hashlib
import json
import tomllib
from pathlib import Path

import pytest
import yaml
from research_repo_tools.cli import main
from research_repo_tools.release_assets import ReleaseTarget, serialize_release_target

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/release-benchmarks.yml"
TAG = "v0.8.5"
REPOSITORY = "acgetchell/delaunay"


def test_staged_attachment_uses_only_the_original_dispatch_and_verified_runtime() -> None:
    policy = tomllib.loads((ROOT / "tooling/release-workflow.toml").read_text(encoding="utf-8"))
    assert policy["benchmark-workflow"] == WORKFLOW.name
    assert policy["benchmark-asset"] == "delaunay-v{version}-criterion-baseline.tar.gz"
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    jobs = workflow["jobs"]
    assert set(jobs) == {"runtime", "fetch", "verify", "confirm-draft"}
    assert set(workflow[True]["workflow_dispatch"]["inputs"]) == {"tag", "digest", "transfer"}
    assert workflow["concurrency"]["cancel-in-progress"] is False
    runtime = jobs["runtime"]
    for rule in ("github.actor == 'acgetchell'", "github.triggering_actor == 'acgetchell'", "github.run_attempt == '1'"):
        assert rule in runtime["if"]
    assert runtime["steps"][1]["with"]["name"] == "benchmark-dispatch-${{ github.run_id }}-${{ github.run_attempt }}"
    fetch = jobs["fetch"]
    assert fetch["needs"] == "runtime"
    assert fetch["permissions"] == {"contents": "write", "actions": "read"}
    assert not any(step.get("uses", "").startswith("actions/checkout@") for step in fetch["steps"])
    assert f"release workflow receive-benchmark --repository '{REPOSITORY}'" in fetch["steps"][-2]["run"]
    verify = jobs["verify"]
    assert set(verify["needs"]) == {"fetch", "runtime"}
    assert verify["permissions"] == {"contents": "read", "checks": "read", "actions": "read"}
    for job in (fetch, verify):
        assert job["env"]["HANDOFF_ATTEMPT"] == "${{ needs.runtime.outputs.attempt }}"
        assert job["env"]["HANDOFF_ID"] == "${{ needs.runtime.outputs.runtime-id }}"
        assert job["env"]["RUNTIME_DIGEST"] == "${{ needs.runtime.outputs.runtime-policy }}"
    validation = next(step for step in verify["steps"] if step.get("name") == "Require this retrieval attempt")
    assert validation["env"]["HANDOFF_ATTEMPT"] == "${{ needs.fetch.outputs.attempt }}"
    assert validation["env"]["HANDOFF_DIGEST"] == "${{ needs.fetch.outputs.artifact-digest }}"
    assert validation["env"]["HANDOFF_ID"] == "${{ needs.fetch.outputs.artifact-id }}"
    assert "release workflow check-benchmark" in verify["steps"][-1]["run"]
    confirm = jobs[policy["benchmark-job"]]
    assert confirm["needs"] == ["runtime", "verify"]
    assert confirm["permissions"] == fetch["permissions"]
    assert confirm["env"] == fetch["env"]
    assert confirm["steps"] == fetch["steps"][:-1]
    assert confirm["steps"][-1]["name"] == policy["benchmark-step"]
    assert verify["steps"][1:5] == fetch["steps"][:4]
    assert confirm["steps"][-1]["timeout-minutes"] > 4 * 3 * 10
    for job in (fetch, confirm):
        assert sum(step["timeout-minutes"] for step in job["steps"]) < job["timeout-minutes"]
    assert "cargo bench" not in WORKFLOW.read_text(encoding="utf-8")


@pytest.mark.parametrize("drift", ["attempt", "tag", "ref", "commit", "digest"])
def test_installed_benchmark_receiver_rejects_changed_dispatch_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], drift: str
) -> None:
    commit = "a" * 40
    target = ReleaseTarget(REPOSITORY, TAG, 42, commit, TAG)
    transfer = json.dumps({"target": json.loads(serialize_release_target(target))})
    digest = hashlib.sha256(transfer.encode()).hexdigest()
    event = tmp_path / "event.json"
    inputs = {"tag": "v9.9.9" if drift == "tag" else TAG, "transfer": transfer, "digest": "b" * 64 if drift == "digest" else digest}
    event.write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
    for key, value in {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_RUN_ATTEMPT": "2" if drift == "attempt" else "1",
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_REF": "refs/heads/main" if drift == "ref" else f"refs/tags/{TAG}",
        "GITHUB_SHA": commit if drift != "commit" else "c" * 40,
        "GITHUB_EVENT_PATH": str(event),
    }.items():
        monkeypatch.setenv(key, value)
    output = tmp_path / "incoming"
    status = main(["--root", str(ROOT), "release", "workflow", "receive-benchmark", "--repository", REPOSITORY, "--directory", str(output)])
    assert status == 1
    expected = {
        "attempt": "expected the original benchmark dispatch attempt",
        "tag": "benchmark dispatch differs from the approved repository, tag or commit",
        "ref": "benchmark dispatch differs from the approved repository, tag or commit",
        "commit": "benchmark dispatch differs from the approved repository, tag or commit",
        "digest": "staged batch differs from the trusted transfer",
    }
    assert expected[drift] in capsys.readouterr().err
    assert not output.exists()
