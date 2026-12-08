"""Verify the signed Cargo evidence selected by Delaunay's native release policy."""

import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tomllib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml
from research_repo_tools import cargo_handoff, dependency_provenance, release_evidence, release_validation
from research_repo_tools.cli import main
from research_repo_tools.process import run_command
from research_repo_tools.release_interfaces import load_evidence_policy

ROOT = Path(__file__).resolve().parents[2]
POLICY = load_evidence_policy(ROOT / "tooling/release-evidence.toml")
COMMIT = "a" * 40
REPOSITORY = "acgetchell/delaunay"
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
NAME = f"delaunay-{VERSION}.crate"
TOOLS = {"cargo": "cargo 1.99.1", "rustc": "rustc 1.99.1\nhost: x86_64-unknown-linux-gnu"}


def crate_bytes(*, dirty: bool = False, commit: str = COMMIT, version: str = VERSION, source: bytes = b"// byte fixture: \xff\r\n") -> bytes:
    """Build independent Cargo source/version metadata and a binary source member."""
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        records = {
            ".cargo_vcs_info.json": json.dumps({"git": {"sha1": commit, "dirty": dirty}, "path_in_vcs": ""}).encode(),
            "Cargo.toml": f'[package]\nname = "delaunay"\nversion = "{version}"\n'.encode(),
            "src/lib.rs": source,
        }
        for name, content in records.items():
            entry = tarfile.TarInfo(f"delaunay-{version}/{name}")
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))
    return output.getvalue()


@dataclass
class CargoFixture:
    root: Path
    run: dict[str, Any]
    jobs: list[dict[str, Any]]
    artifact: dict[str, Any]
    archive: bytes
    manifest: dict[str, Any] = field(default_factory=dict)
    missing_artifact: bool = False
    damaged_zip: bool = False
    certificate: dict[str, str] = field(
        default_factory=lambda: {"runInvocationURI": "https://github.com/acgetchell/delaunay/actions/runs/123/attempts/1", "buildTrigger": "push"}
    )

    def payload(self) -> bytes:
        """Keep transport identity independent of the clock."""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(zipfile.ZipInfo(NAME), self.archive)
            archive.writestr(zipfile.ZipInfo("validation.json"), json.dumps(self.manifest))
            archive.writestr(zipfile.ZipInfo("validation.sigstore.json"), b"fixture signature")
        return buffer.getvalue()

    def read(self, endpoint: str, **_kwargs: object) -> dict[str, Any]:
        """Model provider observations, leaving all trust decisions installed."""
        if endpoint == "actions/workflows/ci.yml":
            return {"id": 7, "path": ".github/workflows/ci.yml", "name": "CI", "state": "active"}
        if endpoint == "actions/runs/123":
            return self.run
        if endpoint.startswith("actions/workflows/7/runs?"):
            return {"workflow_runs": [self.run]}
        if "/jobs?" in endpoint:
            return {"jobs": self.jobs}
        if "/artifacts?" in endpoint or endpoint == "actions/artifacts/456":
            payload = self.payload()
            self.artifact.update(digest=f"sha256:{hashlib.sha256(payload).hexdigest()}", size_in_bytes=len(payload))
            return self.artifact if endpoint == "actions/artifacts/456" else {"artifacts": [] if self.missing_artifact else [self.artifact]}
        msg = f"unexpected provider endpoint: {endpoint}"
        raise ValueError(msg)

    def evidence(self, *, expected: bytes | None = None) -> bytes:
        """Run the actual installed pre-tag verifier against the consumer policy."""
        return release_evidence.verify_release_evidence(POLICY, VERSION, COMMIT, self.read, expected=expected)


@pytest.fixture
def cargo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CargoFixture:
    """Use the shipped consumer policy and real shared manifest/ZIP verification."""
    (tmp_path / "tooling").mkdir()
    (tmp_path / "tooling/release-evidence.toml").write_bytes((ROOT / "tooling/release-evidence.toml").read_bytes())
    (tmp_path / "Cargo.toml").write_text(f'[package]\nname = "delaunay"\nversion = "{VERSION}"\n', encoding="utf-8")
    repository = {"id": 99, "full_name": REPOSITORY}
    assert POLICY.signing_job is not None
    run = {
        "id": 123,
        "run_attempt": 1,
        "head_sha": COMMIT,
        "head_branch": "main",
        "repository": repository,
        "head_repository": repository.copy(),
        "workflow_id": 7,
        "name": "CI",
        "path": ".github/workflows/ci.yml",
        "event": "push",
        "pull_requests": [],
        "status": "completed",
        "conclusion": "success",
    }
    jobs = [
        {
            "id": identifier,
            "name": name,
            "run_id": 123,
            "run_attempt": 1,
            "head_sha": COMMIT,
            "head_branch": "main",
            "status": "completed",
            "conclusion": "success",
            "labels": list(dict(POLICY.validation.runner_labels).get(name, ())),
            "steps": [{"name": step, "status": "completed", "conclusion": "success"} for step in steps],
        }
        for identifier, (name, steps) in enumerate((*POLICY.validation.required_steps, POLICY.signing_job), 1)
    ]
    artifact = {
        "id": 456,
        "name": f"{POLICY.artifact_prefix}-123-1",
        "expired": False,
        "workflow_run": {"id": 123, "head_sha": COMMIT, "head_branch": "main", "repository_id": 99, "head_repository_id": 99},
    }
    fixture = CargoFixture(tmp_path, run, jobs, artifact, crate_bytes())
    archive = tmp_path / NAME
    archive.write_bytes(fixture.archive)
    fixture.manifest = json.loads(release_evidence.create_evidence_manifest(POLICY, VERSION, COMMIT, 123, 1, fixture.read, archive=archive, tools=TOOLS))

    def download(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        assert args == ["gh", "api", f"repos/{REPOSITORY}/actions/artifacts/456/zip"]
        kwargs["stdout"].write(b"corrupt ZIP" if fixture.damaged_zip else fixture.payload())
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(release_validation.subprocess, "run", download)

    def attestation(*arguments: str) -> str:
        assert arguments[:2] == ("attestation", "verify")
        assert arguments[arguments.index("--signer-workflow") + 1] == "acgetchell/delaunay/.github/workflows/ci.yml"
        assert arguments[arguments.index("--signer-digest") + 1] == COMMIT
        assert arguments[arguments.index("--source-digest") + 1] == COMMIT
        assert arguments[arguments.index("--source-ref") + 1] == "refs/heads/main"
        assert "--deny-self-hosted-runners" in arguments
        assert Path(arguments[arguments.index("--bundle") + 1]).read_bytes() == b"fixture signature"
        return json.dumps([{"verificationResult": {"signature": {"certificate": fixture.certificate}}}])

    monkeypatch.setattr(release_validation, "gh", attestation)
    return fixture


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("runInvocationURI", "https://github.com/acgetchell/delaunay/actions/runs/123/attempts/2"),
        ("runInvocationURI", "https://github.com/other/repo/actions/runs/123/attempts/1"),
        ("buildTrigger", "pull_request"),
    ],
)
def test_signature_requires_original_main_attempt(cargo: CargoFixture, field: str, value: str) -> None:
    """A cryptographically verified certificate must still name the original producer."""
    cargo.certificate[field] = value
    with pytest.raises(ValueError, match="attestation certificate run, attempt or expected event differs"):
        cargo.evidence()


@pytest.mark.parametrize("field", ["event", "head_sha", "head_branch", "workflow_id", "path", "name", "repository", "head_repository", "conclusion"])
def test_untrusted_main_never_repackages(cargo: CargoFixture, field: str) -> None:
    cargo.run[field] = {"full_name": "other/repo", "id": 8} if "repository" in field else "wrong"
    diagnostic = "retained evidence differs" if field == "name" else r"repository|identity|main-push|successful|positive|workflow"
    with pytest.raises(ValueError, match=diagnostic):
        cargo.evidence()


@pytest.mark.parametrize("job_index", range(len(POLICY.validation.required_steps)))
@pytest.mark.parametrize("failure", ["missing", "failure", "cancelled", "skipped", "partial-rerun", "skipped-step", "wrong-platform"])
def test_all_declared_jobs_are_required(cargo: CargoFixture, job_index: int, failure: str) -> None:
    job = cargo.jobs[job_index]
    if failure == "missing":
        cargo.jobs.remove(job)
    elif failure in {"failure", "cancelled", "skipped"}:
        job["conclusion"] = failure
    elif failure == "partial-rerun":
        job["run_attempt"] = 2
    elif failure == "wrong-platform":
        job["labels"] = ["unrelated"]
    else:
        job["steps"][0]["conclusion"] = "skipped"
    diagnostic = re.escape(f"{job['name']}: expected completed/success") if failure in {"failure", "cancelled", "skipped"} else r"attempt|succeed|step|platform"
    with pytest.raises(ValueError, match=diagnostic):
        cargo.evidence()


@pytest.mark.parametrize("failure", ["missing", "expired", "wrong-run", "wrong-commit", "wrong-repository", "damaged-zip"])
def test_bad_artifacts_block_reproduction(cargo: CargoFixture, failure: str) -> None:
    if failure == "missing":
        cargo.missing_artifact = True
    elif failure == "expired":
        cargo.artifact["expired"] = True
    elif failure == "damaged-zip":
        cargo.damaged_zip = True
    else:
        field_name = {"wrong-run": "id", "wrong-commit": "head_sha", "wrong-repository": "repository_id"}[failure]
        cargo.artifact["workflow_run"][field_name] = "wrong"
    with pytest.raises(ValueError, match=r"artifact|ZIP"):
        cargo.evidence()


@pytest.mark.parametrize("failure", ["none", "package", "commit", "frozen-selection", "tools"])
def test_exact_approved_package_and_toolchain_must_match(cargo: CargoFixture, failure: str) -> None:
    selection = cargo.evidence()
    archive = cargo.root / NAME
    if failure == "package":
        archive.write_bytes(crate_bytes(source=b"// different source\n"))
    elif failure == "commit":
        archive.write_bytes(crate_bytes(commit="b" * 40))
    if failure == "frozen-selection":
        selection = selection.replace(b'"run_attempt": 1', b'"run_attempt": 2')
    tools = TOOLS | {"cargo": "wrong Cargo"} if failure == "tools" else TOOLS
    if failure == "none":
        assert (
            release_evidence.verify_release_evidence(
                POLICY, VERSION, COMMIT, cargo.read, expected=selection, reproduced_archive=archive, reproduced_tools=tools
            )
            == selection
        )
    else:
        diagnostic = "Cargo reproduction bytes or tools differ" if failure in {"package", "tools"} else r"attempt|identity|archive source|differ"
        with pytest.raises(ValueError, match=diagnostic):
            release_evidence.verify_release_evidence(
                POLICY, VERSION, COMMIT, cargo.read, expected=selection, reproduced_archive=archive, reproduced_tools=tools
            )


@pytest.mark.parametrize("event", ["push", "pull_request"])
def test_installed_producer_emits_only_the_trusted_main_archive(cargo: CargoFixture, monkeypatch: pytest.MonkeyPatch, event: str) -> None:
    """Exercise the installed producer with this checkout's manifest, native policy and package identity."""
    monkeypatch.setattr(cargo_handoff, "check_development_dependency", lambda *_: None)
    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", lambda *_, **_kwargs: ())
    monkeypatch.setattr(cargo_handoff, "_checkout", lambda *_, **_kwargs: None)
    monkeypatch.setattr(cargo_handoff, "api", cargo.read)
    monkeypatch.setattr(cargo_handoff, "_tools", lambda _: TOOLS)
    for key, value in {
        "GITHUB_EVENT_NAME": event,
        "GITHUB_REPOSITORY": REPOSITORY,
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_WORKFLOW_REF": f"{REPOSITORY}/.github/workflows/ci.yml@refs/heads/main",
        "GITHUB_SHA": COMMIT,
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
    }.items():
        monkeypatch.setenv(key, value)
    package = cargo.root / "validated"
    package.mkdir()
    (package / NAME).write_bytes(cargo.archive)
    handoff, outputs = cargo.root / "handoff", cargo.root / "outputs"
    outputs.touch()
    status = main(["--root", str(ROOT), "release", "cargo-handoff", "--directory", str(package), "--output", str(handoff), "--github-output", str(outputs)])
    assert status == 0
    if event == "push":
        assert set(outputs.read_text(encoding="utf-8").splitlines()) == {"eligible=true", f"package={NAME}"}
        assert (handoff / NAME).read_bytes() == cargo.archive
        assert json.loads((handoff / "validation.json").read_bytes()) == cargo.manifest
    else:
        assert outputs.read_text(encoding="utf-8").strip() == "eligible=false"
        assert not handoff.exists()


@pytest.mark.parametrize(
    "drift", ["none", "missing", "earlier-attempt", "duplicate", "different-run", "skipped-step", "duplicate-step", "wrong-runner", "self-hosted"]
)
def test_signer_requires_each_native_job_in_the_same_attempt(tmp_path: Path, drift: str) -> None:
    """Execute the pre-sign step against paginated job records for the real policy."""
    steps = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_bytes())["jobs"]["release-evidence"]["steps"]
    gate = next(i for i, step in enumerate(steps) if step.get("name") == "Require successful native jobs from this attempt")
    assert gate < next(i for i, step in enumerate(steps) if step.get("id") == "sign")
    required_steps = dict(POLICY.validation.required_steps)
    runner_labels = dict(POLICY.validation.runner_labels)
    manifest = {"policy": {"required_steps": required_steps, "runner_labels": runner_labels}}
    (tmp_path / "validation.json").write_text(json.dumps(manifest), encoding="utf-8")
    success = {"run_id": 123, "run_attempt": 2, "head_sha": COMMIT, "status": "completed", "conclusion": "success"}
    affected = "native-rust-tests (windows-latest)"
    jobs: list[dict[str, Any]] = [
        success
        | {
            "id": index,
            "name": name,
            "labels": list(runner_labels[name]),
            "steps": [{"name": step, "status": "completed", "conclusion": "success"} for step in steps],
        }
        for index, (name, steps) in enumerate(required_steps.items(), 1)
    ]
    record = next(job for job in jobs if job["name"] == affected)
    jobs.append(success | {"id": 557, "name": "build (windows-latest)", "labels": ["ubuntu-latest"], "steps": []})
    if drift == "missing":
        jobs.remove(record)
    elif drift == "earlier-attempt":
        record["run_attempt"] = 1
    elif drift == "different-run":
        record["run_id"] = 122
    elif drift == "duplicate":
        jobs.append(record | {"id": 556})
    elif drift == "skipped-step":
        record["steps"][-1]["conclusion"] = "skipped"
    elif drift == "duplicate-step":
        record["steps"].append(record["steps"][-1].copy())
    elif drift == "wrong-runner":
        record["labels"] = ["ubuntu-latest"]
    elif drift == "self-hosted":
        record["labels"].append("self-hosted")
    pages = "\n".join(json.dumps({"jobs": page}) for page in (jobs[:2], jobs[2:]))
    (tmp_path / "pages.json").write_text(pages, encoding="utf-8")
    provider = """gh() {
        [[ "$*" == "api --paginate repos/$GITHUB_REPOSITORY/actions/runs/123/attempts/2/jobs?per_page=100" ]] || return 93
        cat pages.json
    }
"""
    env = os.environ | {"GITHUB_REPOSITORY": REPOSITORY, "GITHUB_SHA": COMMIT, "GITHUB_RUN_ID": "123", "HANDOFF_ATTEMPT": "2"}
    result = run_command("bash", ["-euc", provider + steps[gate]["run"]], cwd=tmp_path, env=env, check=False)
    if drift == "none":
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert f"Missing successful jobs in this attempt: {affected}" in result.stderr


def test_workflow_policy_covers_portable_native_and_package_gates() -> None:
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_bytes())
    assert ci["jobs"]["build"]["needs"] == ["portable", "prepare", "native"]
    platforms = {"ubuntu-latest", "macos-latest", "windows-latest"}
    stages = {"python-docs", "rust-builds", "rust-integrations", "rust-tests"}
    expected = (
        {"portable", "release-package"} | {f"prepare ({host})" for host in platforms} | {f"native-{stage} ({host})" for host in platforms for stage in stages}
    )
    assert {name for name, _ in POLICY.validation.required_steps} == expected
    runner_labels = dict(POLICY.validation.runner_labels)
    for name, required_steps in POLICY.validation.required_steps:
        identifier = "native" if name.startswith("native-") else "prepare" if name.startswith("prepare (") else name
        job = ci["jobs"][identifier]
        assert set(required_steps) <= {step.get("name") for step in job["steps"]}
        if identifier in {"native", "prepare"}:
            host = name.rsplit("(", 1)[1].removesuffix(")")
            assert runner_labels[name] == (host,)
            assert job["runs-on"] == "${{ matrix.os }}"
            assert host in job["strategy"]["matrix"]["os"]
            if identifier == "native":
                assert set(required_steps) == {"Set up shared tooling", "Verify native Rust host", "Run native validation"}
                assert name.removeprefix("native-").split(" ", 1)[0] in job["strategy"]["matrix"]["stage"]
        else:
            assert runner_labels[name] == (job["runs-on"],)
    package = ci["jobs"]["release-package"]
    assert package["permissions"] == {"contents": "read", "actions": "read"}
    retain = next(step for step in package["steps"] if "release cargo-handoff" in step.get("run", ""))
    assert retain["env"]["GH_TOKEN"] == "${{ github.token }}"  # noqa: S105 - Actions expression, never a credential.
    upload = next(step for step in package["steps"] if step.get("id") == "upload")
    assert upload["if"] == "steps.producer.outputs.eligible == 'true'"
    assert upload["with"]["name"] == "cargo-producer-${{ github.run_id }}-${{ github.run_attempt }}"
    assert upload["with"]["retention-days"] == 30
    assert POLICY.signing_job is not None
    signer_name, required_signer_steps = POLICY.signing_job
    signer = ci["jobs"][signer_name]
    assert {"build", "release-package"} <= set(signer["needs"])
    assert set(required_signer_steps) <= {step.get("name") for step in signer["steps"]}
    assert signer["permissions"] == {"contents": "read", "actions": "read", "id-token": "write", "attestations": "write"}
    assert not any(step.get("uses", "").startswith(("actions/checkout@", "$/")) for step in signer["steps"])
    assert signer["steps"][-1]["with"]["name"] == POLICY.artifact_prefix + "-${{ github.run_id }}-${{ github.run_attempt }}"


@pytest.mark.parametrize("limit", ["MAX_CRATE_BYTES", "MAX_CRATE_MEMBERS", "MAX_METADATA_BYTES"])
def test_installed_archive_bounds_preserve_consumer_contract(cargo: CargoFixture, monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    monkeypatch.setattr(release_evidence, limit, 1)
    with pytest.raises(ValueError, match=r"bound|inventory"):
        cargo.evidence()


def test_crate_member_metadata_bound(cargo: CargoFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(release_evidence, "MAX_METADATA_BYTES", 1)
    with pytest.raises(ValueError, match="Cargo archive metadata exceeds the release bound"):
        release_evidence.verify_cargo_archive(cargo.root / NAME, POLICY.package, VERSION, COMMIT, path_in_vcs=POLICY.path_in_vcs)
