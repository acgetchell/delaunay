"""Check the Delaunay benchmark attachment workflow against the RRT staged-transfer contract."""

import hashlib
import json
import shlex
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml
from research_repo_tools import release_assets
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
    assert list(jobs) == ["runtime", "fetch", "verify", "confirm-draft"]
    assert {"benchmark-job", "benchmark-step"}.isdisjoint(policy)
    assert set(workflow[True]["workflow_dispatch"]["inputs"]) == {"tag", "digest", "transfer"}
    assert workflow["concurrency"]["cancel-in-progress"] is False
    runtime = jobs["runtime"]
    assert runtime["if"] == "github.repository == 'acgetchell/delaunay' && github.actor == 'acgetchell' && github.triggering_actor == 'acgetchell'"
    assert runtime["steps"][1]["name"] == "Retain original benchmark dispatch inputs"
    assert runtime["steps"][1]["with"]["name"] == "benchmark-dispatch-${{ github.run_id }}-${{ github.run_attempt }}"
    fetch = jobs["fetch"]
    assert fetch["needs"] == "runtime"
    assert fetch["permissions"] == {"contents": "write", "actions": "read"}
    assert not any(step.get("uses", "").startswith("actions/checkout@") for step in fetch["steps"])
    retrieve, retry_fetch, upload = fetch["steps"][-3:]
    assert retrieve["name"] == "Retrieve exact independently selected draft assets"
    assert f"release workflow receive-benchmark --repository '{REPOSITORY}'" in retrieve["run"]
    assert retrieve["timeout-minutes"] > 4 * 3 * 10
    assert upload["name"] == "Upload inert candidate input"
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
    assert verify["steps"][-1]["name"] == "Verify original acquisition and full frozen acceptance"
    assert "release workflow check-benchmark" in verify["steps"][-1]["run"]
    confirm = jobs["confirm-draft"]
    assert confirm["needs"] == ["runtime", "verify"]
    assert confirm["permissions"] == fetch["permissions"]
    assert confirm["env"] == fetch["env"]
    assert verify["steps"][1:5] == fetch["steps"][:-3] == confirm["steps"][:-2]
    inventory, retry_confirm = confirm["steps"][-2:]
    assert inventory["name"] == "Confirm live draft inventory"
    assert inventory["timeout-minutes"] > 3 * 3 * 10
    for read, marker in ((retrieve, retry_fetch), (inventory, retry_confirm)):
        assert read["working-directory"] == "${{ runner.temp }}"
        assert read["env"] == {"GH_TOKEN": "${{ github.token }}"}
        assert marker["name"] == "Confirm exhausted GitHub read retries"
        step = read["id"]
        assert marker["if"] == f"failure() && steps.{step}.outcome == 'failure' && steps.{step}.outputs.transient_read == 'true'"
    for job in (fetch, confirm):
        assert sum(step["timeout-minutes"] for step in job["steps"]) < job["timeout-minutes"]
    assert "cargo bench" not in WORKFLOW.read_text(encoding="utf-8")


@pytest.mark.parametrize("case", ["unchanged", "replaced", "exhausted"])
def test_confirm_draft_checks_live_asset_ids_and_marks_only_exhausted_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """Execute the workflow's installed verifier with metadata-only GitHub responses."""
    target = ReleaseTarget(REPOSITORY, TAG, 42, "a" * 40, TAG)
    name = f"delaunay-{TAG}-criterion-baseline.tar.gz"
    digest = "b" * 64
    original = {"size": 100, "sha256": digest}
    transfer = json.dumps(
        {
            "schema": "research-repo-tools/release-asset-batch/v1",
            "state": "complete",
            "target": json.loads(serialize_release_target(target)),
            "inputs": {name: original},
            "assets": {name: {**original, "id": 17}},
            "dependencies_sha256": "c" * 64,
        }
    )
    event = tmp_path / "event.json"
    output = tmp_path / "outputs"
    output.touch()
    inputs = {"tag": TAG, "transfer": transfer, "digest": hashlib.sha256(transfer.encode()).hexdigest()}
    event.write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
    for key, value in {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_REF": f"refs/tags/{TAG}",
        "GITHUB_SHA": target.commit,
        "GITHUB_EVENT_PATH": str(event),
        "GITHUB_OUTPUT": str(output),
    }.items():
        monkeypatch.setenv(key, value)

    endpoint = f"repos/{REPOSITORY}/releases/42"
    release = {"id": 42, "url": f"https://api.github.com/{endpoint}", "tag_name": TAG, "name": TAG, "draft": True, "immutable": False, "prerelease": False}
    asset = {"name": name, "id": 18 if case == "replaced" else 17, "size": 100, "digest": f"sha256:{digest}", "state": "uploaded"}
    responses = {
        ("api", endpoint): {**release, "assets": []},
        ("api", "--paginate", "--slurp", f"{endpoint}/assets?per_page=100"): [[asset]],
        ("api", f"repos/{REPOSITORY}/git/ref/tags/{TAG}"): {"ref": f"refs/tags/{TAG}", "object": {"type": "commit", "sha": target.commit}},
    }
    calls = []

    def github(executable: str, args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert executable == "gh"
        response = responses[tuple(args)]
        calls.append(args)
        if case == "exhausted":
            raise subprocess.TimeoutExpired(args, 600)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(response).encode(), stderr=b"")

    monkeypatch.setattr(release_assets, "run_command_bytes", github)
    step = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["confirm-draft"]["steps"][-2]
    command = shlex.split(step["run"])
    assert command[:4] == ["python", "-I", "-m", "research_repo_tools"]
    assert command[4:] == ["release", "workflow", "confirm-benchmark", "--repository", REPOSITORY]
    status = main(["--root", str(tmp_path), *command[4:]])
    assert status == int(case != "unchanged")
    assert output.read_bytes() == (b"transient_read=true\n" if case == "exhausted" else b"")
    if case == "exhausted":
        assert calls == [["api", endpoint]] * 3
    else:
        assert list(map(tuple, calls)) == list(responses)
        if case == "replaced":
            assert "release assets differ from the reviewed inventory" in capsys.readouterr().err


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
    monkeypatch.delenv("GITHUB_WORKFLOW_REF", raising=False)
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
