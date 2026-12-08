"""Check original Delaunay archive indexes and recover benchmark dispatch through RRT."""

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml
from research_repo_tools import registry_dispatch
from research_repo_tools.config import load
from research_repo_tools.process import run_command
from research_repo_tools.release_assets import GitHubRelease, ReleaseTarget, serialize_release_target

import benchmark_history

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40
TAG = "v0.8.5"


def invalid_index_payload(record: dict[str, Any], failure: str) -> str:
    assets = record["assets"]
    if failure == "missing":
        del assets["archive"]
    elif failure == "extra":
        record["unexpected"] = True
    elif failure == "path":
        assets["archive"]["name"] = "../archive"
    elif failure == "bool-id":
        assets["policy"]["id"] = True
    elif failure == "digest":
        record["acquisition"] = "short"
    elif failure == "alias":
        assets["archive"] = assets["policy"].copy()
    elif failure == "attached":
        assets["attached"]["sha256"] = "e" * 64
    elif failure == "nonfinite":
        record["target"]["release_id"] = float("inf")
    payload = json.dumps(record)
    if failure == "duplicate":
        payload = payload.replace('"schema": 1', '"schema": 1, "schema": 1')
    return payload


@pytest.mark.parametrize("failure", ["duplicate", "missing", "extra", "path", "bool-id", "digest", "alias", "attached", "archive-digest", "nonfinite"])
def test_invalid_published_index(failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = ReleaseTarget(benchmark_history.REPOSITORY, TAG, 42, SHA, TAG)
    archive = f"delaunay-{TAG}-criterion-baseline.tar.gz"
    assets: dict[str, Any] = {
        role: {"name": role, "id": index, "sha256": "d" * 64} for index, role in enumerate(("policy", "publication", "acceptance", "archive", "attached"), 1)
    }
    assets["attached"]["name"] = archive
    if failure == "archive-digest":
        assets["attached"]["sha256"] = "e" * 64
    record: dict[str, Any] = {
        "schema": 1,
        "target": json.loads(serialize_release_target(target)),
        "acquisition": "b" * 64,
        "publication": "d" * 64,
        "assets": assets,
    }
    index_name = f"delaunay-{TAG}-candidate.json"
    release = GitHubRelease(
        target.repository,
        TAG,
        42,
        draft=False,
        immutable=True,
        prerelease=False,
        assets=(*((a["name"], a["id"], 100, a["sha256"]) for a in assets.values()), (index_name, 6, 100, None)),
        title=TAG,
    )
    payload = invalid_index_payload(record, failure)
    diagnostics = {
        "duplicate": "duplicate JSON key",
        "missing": "all five asset roles",
        "extra": "invalid published candidate index schema",
        "path": "safe asset names",
        "bool-id": "asset identity",
        "digest": "full SHA-256",
        "alias": "asset identity",
        "attached": "asset identity",
        "archive-digest": "published archive or publication receipt differs from its original digest",
        "nonfinite": "nonfinite JSON number",
    }

    def download(_root: Path, _repo: str, _tag: str, name: str, destination: Path) -> None:
        assert name == index_name
        destination.write_bytes(payload.encode())

    monkeypatch.setattr(benchmark_history, "download_release_asset", download)
    monkeypatch.setattr(benchmark_history, "lookup_release", lambda *_args: release)
    with pytest.raises(ValueError, match=diagnostics[failure]):
        benchmark_history.read_published_archive(tmp_path, TAG, SHA, tmp_path / archive, tmp_path)


@pytest.fixture
def benchmark_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Serve the original hosted input artifact through RRT's GitHub boundary."""
    receipt = tmp_path / "benchmark-dispatch.json"
    repository = {"id": 17, "full_name": benchmark_history.REPOSITORY}
    run = {
        "id": 31,
        "run_attempt": 1,
        "workflow_id": 7,
        "event": "workflow_dispatch",
        "head_sha": SHA,
        "head_branch": TAG,
        "path": ".github/workflows/release-benchmarks.yml",
        "repository": repository,
        "head_repository": repository,
    }
    artifact = {
        "id": 53,
        "name": "benchmark-dispatch-31-1",
        "expired": False,
        "size_in_bytes": 500,
        "digest": "sha256:" + "b" * 64,
        "workflow_run": {"id": 31, "head_sha": SHA, "head_branch": TAG, "repository_id": 17, "head_repository_id": 17},
    }
    responses = {
        "actions/runs/31": run,
        "actions/runs/31/artifacts?per_page=100&page=1": {"artifacts": [artifact]},
        f"actions/workflows/release-benchmarks.yml/runs?event=workflow_dispatch&branch={TAG}&head_sha={SHA}&per_page=100&page=1": {"workflow_runs": [run]},
    }
    monkeypatch.setattr(registry_dispatch, "api", lambda endpoint, **_kwargs: responses[endpoint])

    def download(_repo: str, selected: dict[str, Any], output: Path, members: tuple[str, ...], **_kwargs: object) -> None:
        assert selected["id"] == 53
        assert members == (receipt.name,)
        output.mkdir()
        (output / receipt.name).write_bytes(receipt.read_bytes())

    monkeypatch.setattr(registry_dispatch, "download_artifact", download)
    return receipt


def test_recover_original_benchmark_run_without_redispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, benchmark_receipt: Path) -> None:
    """Recover the original POST using the hosted receipt and the installed dispatcher."""
    target = ReleaseTarget(benchmark_history.REPOSITORY, TAG, 42, SHA, TAG)
    settings = load(root=ROOT)
    config = tomllib.loads((ROOT / "tooling/release-workflow.toml").read_text(encoding="utf-8"))
    state = tmp_path / "reviewed state"
    state.mkdir()
    payload = b'{"schema":1,"state":"complete"}\n'
    (state / "transfer.json").write_bytes(payload)
    event = tmp_path / "event.json"
    requests: list[bytes] = []

    def lost_response(_exe: str, arguments: list[str], *, input: bytes, cwd: Path) -> None:  # noqa: A002
        assert cwd == ROOT
        assert f"repos/{target.repository}/actions/workflows/release-benchmarks.yml/dispatches" in arguments
        requests.append(input)
        event.write_bytes(input)
        message = "response lost"
        raise OSError(message)

    monkeypatch.setattr(registry_dispatch, "run_command_bytes", lost_response)
    with pytest.raises(ValueError, match="outcome is uncertain"):
        registry_dispatch.benchmarks(settings, target, state, config)
    with pytest.raises(ValueError, match="recover-run"):
        registry_dispatch.benchmarks(settings, target, state, config)
    assert json.loads(event.read_bytes())["inputs"] == {"tag": TAG, "transfer": payload.decode(), "digest": hashlib.sha256(payload).hexdigest()}

    workflow = yaml.safe_load((ROOT / ".github/workflows/release-benchmarks.yml").read_bytes())
    step = next(step for step in workflow["jobs"]["runtime"]["steps"] if step.get("name") == "Record original benchmark dispatch inputs")
    environment = os.environ | {
        "RUNNER_TEMP": tmp_path.as_posix(),
        "GITHUB_EVENT_PATH": event.as_posix(),
        "GITHUB_RUN_ID": "31",
        "GITHUB_RUN_ATTEMPT": "1",
        "RELEASE_TAG": TAG,
        "GITHUB_REF": f"refs/tags/{TAG}",
    }
    assert run_command("bash", ["-euc", step["run"]], cwd=tmp_path, env=environment | {"GITHUB_REF": "refs/heads/main"}, check=False).returncode != 0
    run_command("bash", ["-euc", step["run"]], cwd=tmp_path, env=environment)
    assert json.loads(benchmark_receipt.read_bytes())["run"] == "31"
    registry_dispatch.benchmarks(settings, target, state, config, recover_run=31)
    registry_dispatch.benchmarks(settings, target, state, config)
    assert json.loads((state / "benchmark-dispatch.run.json").read_bytes()) == {"run": 31, "request_sha256": hashlib.sha256(requests[0]).hexdigest()}
    assert len(requests) == 1
