"""Exercise the consumer's release integration without credentials or uploads."""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from research_repo_tools import changelog, config, dependency_provenance, release_assets, release_publishing
from research_repo_tools.cli import main
from research_repo_tools.process import run_command
from research_repo_tools.registry import AbsentVersion, PublishedCrate, RegistryVersion

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/publish-crates.yml"
POLICY = config.load(root=ROOT)
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
TAG = f"v{VERSION}"
SHA = "a" * 40
CHECKS = ("portable", "build (ubuntu-latest)", "build (macos-latest)", "build (windows-latest)", "Clippy SARIF Analysis", "Repository Rule SARIF Analysis")


def _checkout_git(executable: str | Path, args: list[str], *, cwd: Path, timeout: int, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
    """Supply clean read-only Git observations to the installed checkout verifier."""
    options = ("--no-pager", "--no-optional-locks", "--no-replace-objects", "-c", "core.fsmonitor=false", "-c", "diff.autoRefreshIndex=false")
    assert cwd.samefile(ROOT)
    assert timeout == 30
    assert Path(executable).is_absolute()
    assert tuple(args[: len(options)]) == options
    responses = {
        ("rev-parse", "HEAD"): f"{SHA}\n".encode("ascii"),
        ("ls-files", "-v", "-z"): b"H Cargo.toml\0",
        ("submodule", "foreach", "--quiet", "--recursive", shlex.join((Path(executable).as_posix(), *options, "ls-files", "-v", "-z"))): b"",
        ("status", "--porcelain", "-z", "--untracked-files=all", "--ignore-submodules=none"): b"",
    }
    return subprocess.CompletedProcess(args, 0, stdout=responses[tuple(args[len(options) :])], stderr=b"")


@pytest.mark.parametrize(
    ("recipe", "args", "option"),
    [
        ("release-assets", ["preflight", "--help"], "--commit COMMIT"),
        ("release-recover-event", [TAG, "--help"], "--target-dir"),
        ("release-registry", [TAG, "--help"], "--expect"),
        ("tag", ["--help"], "--force"),
    ],
)
def test_release_controller_excludes_checkout_and_relative_tools(
    tmp_path: Path, native_console_scripts: Callable[[Path, str, dict[str, str]], Path], recipe: str, args: list[str], option: str
) -> None:
    """Check the isolated bootstrap flags and the external paths used for pin selection and release execution."""
    checkout = tmp_path / "checkout café"
    (checkout / "tests").mkdir(parents=True)
    shutil.copytree(ROOT / "just", checkout / "just")
    for name in ("justfile", ".python-version"):
        shutil.copyfile(ROOT / name, checkout / name)
    pin = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["required-version"]
    (checkout / "pyproject.toml").write_text(
        f'[project]\nname = "release-fixture"\nversion = "{VERSION}"\nrequires-python = ">=3.15"\n[tool.uv]\nrequired-version = "{pin}"\n',
        encoding="utf-8",
    )
    outside = native_console_scripts(
        tmp_path / "trusted tools café",
        """import json, os, subprocess, sys
from pathlib import Path

def uv_main() -> int:
    args = sys.argv[1:]
    with Path(os.environ["PROBES"]).open("a", encoding="utf-8") as log:
        print(json.dumps({"args": args, "path": os.get_exec_path()}), file=log)
    if args == ["--version"]:
        print("uv " + os.environ["UV_TEST_PIN"])
        return 0
    if args[0] == "run":
        return subprocess.run([os.environ["TEST_INTERPRETER"], *args[args.index("python") + 1:]]).returncode
    raise AssertionError(args)

def git_main() -> None:
    print("a" * 40)

def gh_main() -> None:
    raise AssertionError("unexpected GitHub access")
""",
        {"git": "git_main", "uv": "uv_main", "gh": "gh_main"},
    )
    probe = tmp_path / "probes.jsonl"
    search_path = os.pathsep.join((str(checkout / ".venv" / "bin"), str(checkout / "tests" / ".." / "bin"), ".", "", str(outside), os.environ["PATH"]))
    env = os.environ | {"PATH": search_path, "PROBES": str(probe), "UV_TEST_PIN": pin.removeprefix("=="), "TEST_INTERPRETER": sys.executable}
    result = run_command("just", [recipe, *args], cwd=checkout, env=env, check=False)
    assert result.returncode == 0, result.stderr
    assert option in result.stdout
    observations = [json.loads(line) for line in probe.read_text(encoding="utf-8").splitlines()]
    # Just starts the caller's uv before the release script can sanitize PATH.
    # That launch uses an isolated interpreter without project or user configuration.
    bootstrap = next(record["args"] for record in observations if record["args"][:2] == ["run", "--no-config"])
    assert bootstrap[:8] == ["run", "--no-config", "--no-project", "--isolated", "--python", ">=3.11,<4", "python", "-I"]
    # Both the exact-pin check and the installed release runtime probe uv.
    assert sum(record["args"] == ["--version"] for record in observations) >= 2
    for record in observations:
        if record["args"] == ["--version"] or record["args"][:3] == ["run", "--locked", "--active"]:
            paths = [Path(entry) for entry in record["path"]]
            assert outside.resolve() in paths
            assert all(path.is_absolute() and not path.resolve().is_relative_to(checkout.resolve()) for path in paths)


def test_policy_binds_native_checks_assets_and_declared_dates() -> None:
    """Consumer policy retains native science gates and deliberate release dates."""
    assert POLICY.publishing is not None
    assert (POLICY.publishing.registry, POLICY.publishing.package, POLICY.publishing.repository) == ("crates-io", "delaunay", "acgetchell/delaunay")
    assert tuple((check.name, check.app_id) for check in POLICY.publishing.required_checks) == tuple((name, 15368) for name in CHECKS)
    assert POLICY.publishing.required_assets == ("delaunay-v{version}-criterion-baseline.tar.gz",)
    assert POLICY.release.date_policy == "declared"


@pytest.fixture
def release_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Supply read-only provider evidence to the installed shared CLI."""
    event = {
        "action": "published",
        "repository": {"full_name": "acgetchell/delaunay"},
        "release": {"id": 42, "tag_name": TAG, "draft": False, "prerelease": False},
    }
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps(event), encoding="utf-8")
    for key, value in {
        "GITHUB_EVENT_NAME": "release",
        "GITHUB_REPOSITORY": "acgetchell/delaunay",
        "GITHUB_SHA": SHA,
        "GITHUB_REF": f"refs/tags/{TAG}",
        "GITHUB_EVENT_PATH": str(event_file),
    }.items():
        monkeypatch.setenv(key, value)

    def git(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        assert args in (["--no-pager", "rev-parse", "HEAD"], ["--no-pager", "status", "--porcelain", "--untracked-files=all"])
        return subprocess.CompletedProcess(args, 0, stdout=SHA if "rev-parse" in args else "", stderr="")

    checks = [
        {"id": index, "name": name, "head_sha": SHA, "app": {"id": 15368}, "status": "completed", "conclusion": "success"}
        for index, name in enumerate(CHECKS, 1)
    ]
    responses: dict[str, object] = {
        "": {"full_name": "acgetchell/delaunay", "default_branch": "main"},
        "branches/main": {"name": "main", "protected": True},
        f"compare/{SHA}...main": {"status": "identical"},
        f"commits/{SHA}/check-runs?filter=latest&per_page=100": [{"total_count": len(checks), "check_runs": checks}],
    }
    monkeypatch.setattr(release_publishing, "run_git_command", git)
    monkeypatch.setattr(release_assets, "run_command_bytes", _checkout_git)
    monkeypatch.setattr(release_publishing, "_api", lambda _root, _repo, endpoint, **_kwargs: responses[endpoint])
    monkeypatch.setattr(release_publishing, "_remote_commit", lambda *_args: SHA)
    release = release_publishing.GitHubRelease(
        repository="acgetchell/delaunay",
        tag=TAG,
        identifier=42,
        draft=False,
        immutable=True,
        prerelease=False,
        title=TAG,
        body=changelog.notes(POLICY, TAG)[0],
        assets=((f"delaunay-{TAG}-criterion-baseline.tar.gz", 7, 100, "digest"),),
        asset_states=((7, "uploaded"),),
    )
    monkeypatch.setattr(release_publishing, "lookup_release", lambda *_args: release)

    def published(root: Path, *, packages: tuple[str, ...] | None = None) -> tuple[dependency_provenance.DependencyIdentity, ...]:
        assert root == ROOT
        assert packages == ("research-repo-tools",)
        return (dependency_provenance.DependencyIdentity("research-repo-tools", "0.3.7", "https://pypi.org/simple"),)

    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", published)
    return {"event": event, "path": event_file, "checks": checks, "release": release}


def test_installed_gate_accepts_consumer_metadata_and_native_results(release_event: dict[str, Any]) -> None:
    """The pinned shared contract accepts this repository's real metadata."""
    assert main(["--root", str(ROOT), "release", "gate", TAG]) == 0


@pytest.mark.parametrize("name", CHECKS)
@pytest.mark.parametrize("state", ["missing", "failure", "pending"])
def test_each_native_gate_is_required(release_event: dict[str, Any], name: str, state: str) -> None:
    """Every consumer-selected native check must succeed on the release commit."""
    check = next(item for item in release_event["checks"] if item["name"] == name)
    if state == "missing":
        check["name"] = "unrelated check"
    else:
        check.update(status="in_progress" if state == "pending" else "completed", conclusion=None if state == "pending" else "failure")
    assert main(["--root", str(ROOT), "release", "gate", TAG]) == 1


@pytest.mark.parametrize("mismatch", ["repository", "commit", "version", "event", "draft", "prerelease", "asset"])
def test_wrong_release_identity_or_missing_asset_blocks_gate(release_event: dict[str, Any], monkeypatch: pytest.MonkeyPatch, mismatch: str) -> None:
    """Provider mismatches cannot become a release approval."""
    tag = TAG
    if mismatch == "repository":
        monkeypatch.setenv("GITHUB_REPOSITORY", "other/repository")
    elif mismatch == "commit":
        monkeypatch.setattr(release_publishing, "_remote_commit", lambda *_args: "b" * 40)
    elif mismatch == "version":
        tag = "v99.0.0"
    elif mismatch == "event":
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    elif mismatch == "asset":
        monkeypatch.setattr(
            release_publishing,
            "lookup_release",
            lambda *_args: replace(release_event["release"], assets=(), asset_states=()),
        )
    else:
        release_event["event"]["release"][mismatch] = True
        release_event["path"].write_text(json.dumps(release_event["event"]), encoding="utf-8")
    assert main(["--root", str(ROOT), "release", "gate", tag]) == 1


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ({"immutable": False}, "published release must be immutable"),
        ({"immutable": None}, "GitHub release lifecycle fields differ or are malformed"),
        ({"title": "replacement title"}, "release title differs from the declared tag title"),
        ({"body": "replacement notes"}, "release body differs from generated changelog notes"),
    ],
)
def test_installed_gate_rejects_changed_publication_metadata(
    release_event: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, str | bool | None],
    diagnostic: str,
) -> None:
    """The shared gate checks title, notes, and immutable state."""
    lookup = release_publishing.lookup_release
    monkeypatch.setattr(release_publishing, "lookup_release", lambda *args: replace(lookup(*args), **change))
    assert main(["--root", str(ROOT), "release", "gate", TAG]) == 1
    assert diagnostic in capsys.readouterr().err


def test_registry_dispatch_limits_credentials_and_reproduces_the_reviewed_archive() -> None:
    """Both sides of the environment approval must check the same reviewed dispatch."""
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    assert set(workflow[True]["workflow_dispatch"]["inputs"]) == {"tag", "transfer", "proof"}
    verify, publish = (workflow["jobs"][key] for key in ("verify", "publish"))
    for guard in ("github.ref == format('refs/tags/{0}', inputs.tag)", "github.actor == 'acgetchell'", "github.triggering_actor == 'acgetchell'"):
        assert guard in verify["if"]
    assert set(verify["permissions"].values()) == {"read"}
    assert publish["needs"] == "verify"
    assert publish["environment"] == "crates-io"
    assert {key for key, value in publish["permissions"].items() if value == "write"} == {"id-token"}
    for job in (verify, publish):
        assert job["runs-on"] == "ubuntu-24.04"
        checkout = next(step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
        assert checkout["with"]["ref"] == "${{ github.sha }}"
        assert checkout["with"]["persist-credentials"] is False
    before = [step.get("run", "") for step in verify["steps"]]
    after = [step.get("run", "") for step in publish["steps"]]
    gate = 'release workflow check-dispatch --target-dir "$RUNNER_TEMP/candidate"'
    assert next(i for i, line in enumerate(before) if "cargo publish --dry-run --locked" in line) < next(i for i, line in enumerate(before) if gate in line)
    package = next(i for i, line in enumerate(after) if "cargo package --no-verify --locked" in line)
    authorize = next(i for i, step in enumerate(publish["steps"]) if step.get("id") == "auth")
    upload = next(i for i, line in enumerate(after) if "cargo publish --locked --no-verify --registry crates-io" in line)
    assert package < next(i for i, line in enumerate(after) if gate in line) < authorize < upload < len(after) - 1
    assert [i for i, step in enumerate(publish["steps"]) if "CARGO_REGISTRY_TOKEN" in step.get("env", {})] == [upload]
    assert publish["steps"][upload]["env"] == {"CARGO_REGISTRY_TOKEN": "${{ steps.auth.outputs.token }}"}
    assert publish["steps"][-1]["if"] == "${{ !cancelled() && steps.auth.outcome == 'success' }}"


def test_dispatch_records_the_original_inputs_for_registry_recovery(tmp_path: Path) -> None:
    """Recovery can distinguish the original reviewed upload from a different dispatch."""
    steps = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["verify"]["steps"]
    event = tmp_path / "event.json"
    inputs = {"tag": TAG, "proof": '{"release":42}', "transfer": '{"asset":"reviewed"}'}
    event.write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
    env = os.environ | {"GITHUB_EVENT_PATH": event.as_posix(), "RUNNER_TEMP": tmp_path.as_posix(), "GITHUB_RUN_ID": "1234", "GITHUB_RUN_ATTEMPT": "1"}
    run_command("bash", ["-euc", steps[0]["run"]], cwd=tmp_path, env=env)
    assert json.loads((tmp_path / "registry-dispatch.json").read_bytes()) == {"run": "1234", "attempt": "1", "inputs": inputs}
    retained = steps[1]["with"]
    assert retained["name"] == "registry-dispatch-${{ github.run_id }}-${{ github.run_attempt }}"
    assert retained["path"] == "${{ runner.temp }}/registry-dispatch.json"
    assert retained["if-no-files-found"] == "error"


def test_upload_requires_a_receipt_from_the_published_github_event() -> None:
    """The independent read-only workflow retains the release event's exact receipt."""
    workflow = yaml.safe_load((WORKFLOW.parent / "verify-release.yml").read_bytes())
    assert workflow[True] == {"release": {"types": ["published"]}}
    job = workflow["jobs"]["published-release"]
    assert set(job["permissions"].values()) == {"read"}
    assert "github.repository == 'acgetchell/delaunay'" in job["if"]
    assert "!github.event.release.draft" in job["if"]
    assert "!github.event.release.prerelease" in job["if"]
    verify, upload, retry, retain = job["steps"][-4:]
    assert verify["name"] == "Verify published release"
    assert 'release workflow event-receipt --output "$RUNNER_TEMP/published-release.json"' in verify["run"]
    assert upload["with"]["name"] == "published-release-${{ github.run_id }}-${{ github.run_attempt }}"
    assert upload["with"]["path"] == "${{ runner.temp }}/published-release.json"
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["overwrite"] is False
    assert retry["uses"] == upload["uses"]
    assert retry["with"] == upload["with"]
    assert retry["if"] == "steps.upload.outcome == 'failure'"
    assert upload["continue-on-error"] is retry["continue-on-error"] is True
    assert retain["name"] == "Retain published release receipt"
    assert upload["id"] == "upload"
    assert retry["id"] == "retry"
    assert retain["env"]["UPLOAD"] == "${{ steps.upload.outcome }}"
    assert retain["env"]["RETRY"] == "${{ steps.retry.outcome }}"


@pytest.mark.parametrize("case", ["uploaded", "retried", "lost-response", "different-receipt", "absent"])
def test_original_event_receipt_retention(tmp_path: Path, case: str, native_console_scripts: Callable[[Path, str, dict[str, str]], Path]) -> None:
    """Only a successful upload or identical bytes from the original run count as retained."""
    workflow = yaml.safe_load((WORKFLOW.parent / "verify-release.yml").read_bytes())
    step = workflow["jobs"]["published-release"]["steps"][-1]
    directory = tmp_path / "runner temporary files"
    directory.mkdir()
    original = directory / "published-release.json"
    original.write_bytes(b'{"release_id":42,"attempt":"1"}\n')
    retained = directory / "retained-receipt"
    request = ["run", "download", "123", "--repo", "acgetchell/delaunay", "--name", "published-release-123-1", "--dir", retained.as_posix()]
    scripts = native_console_scripts(
        tmp_path / "tools",
        """import json, os, sys
from pathlib import Path

def download() -> int:
    args = sys.argv[1:]
    Path("request.json").write_text(json.dumps(args), encoding="utf-8")
    if args != json.loads(os.environ["EXPECTED_REQUEST"]):
        return 92
    if os.environ["CASE"] == "absent":
        return 93
    destination = Path(args[-1])
    destination.mkdir()
    original = Path(os.environ["RUNNER_TEMP"]) / "published-release.json"
    (destination / original.name).write_bytes(original.read_bytes() if os.environ["CASE"] == "lost-response" else b"other")
    return 0
""",
        {"gh": "download"},
    )
    env = os.environ | {
        "PATH": f"{scripts}{os.pathsep}{os.environ['PATH']}",
        "EXPECTED_REQUEST": json.dumps(request),
        "CASE": case,
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_REPOSITORY": "acgetchell/delaunay",
        "RUNNER_TEMP": directory.as_posix(),
        "UPLOAD": "success" if case == "uploaded" else "failure",
        "RETRY": {"uploaded": "skipped", "retried": "success"}.get(case, "failure"),
    }
    result = run_command("bash", ["-euc", step["run"]], cwd=tmp_path, env=env, check=False, timeout=30)
    assert result.returncode == {"different-receipt": 1, "absent": 93}.get(case, 0), result.stderr
    log = tmp_path / "request.json"
    if case in {"uploaded", "retried"}:
        assert not log.exists()
    else:
        assert json.loads(log.read_text(encoding="utf-8")) == request
    if case in {"lost-response", "different-receipt"}:
        assert (retained / original.name).read_bytes() == (original.read_bytes() if case == "lost-response" else b"other")
    else:
        assert not retained.exists()


@pytest.mark.parametrize("failure", ["none", "incomplete crate", "wrong checksum", "unpublished"])
def test_registry_verification_binds_checksum_to_uploaded_crate(
    release_event: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: str
) -> None:
    """Run the installed command from the final workflow step against the observed registry and archive."""
    script = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["publish"]["steps"][-1]["run"]
    result = run_command(
        "bash", ["-euc", "function research-repo-tools { printf '%s\\n' \"$@\"; }\n" + script], cwd=tmp_path, env=os.environ | {"RELEASE_TAG": TAG}
    )
    observed = release_publishing.lookup_release(ROOT, "acgetchell/delaunay", TAG)
    release = replace(
        observed,
        assets=(*observed.assets, (f"delaunay-{VERSION}.crate", 8, 99, "c" * 64)),
        asset_states=(*observed.asset_states, (8, "new" if failure == "incomplete crate" else "uploaded")),
    )
    monkeypatch.setattr(release_publishing, "lookup_release", lambda *_: release)

    def registry(name: str, package: str, version: str, *, attempts: int, interval: int) -> RegistryVersion:
        assert (name, package, version, attempts, interval) == ("crates-io", "delaunay", VERSION, 7, 10)
        status = AbsentVersion("crates-io") if failure == "unpublished" else PublishedCrate(("d" if failure == "wrong checksum" else "c") * 64)
        return RegistryVersion(package=package, version=version, status=status)

    monkeypatch.setattr(release_publishing, "wait_for_version", registry)
    status = main(["--root", str(ROOT), *result.stdout.splitlines()])
    diagnostic = capsys.readouterr().err
    if failure == "none":
        assert status == 0, diagnostic
    else:
        assert status == 1
        expected = {"incomplete crate": "with a SHA-256", "wrong checksum": "from the retained .crate", "unpublished": "not yet visible"}
        assert expected[failure] in diagnostic


def test_account_payloads_match_workflow_identity_and_require_tag_review() -> None:
    """Settings payloads must authorize only the pinned action and reviewed tags."""
    settings = ROOT / ".github/settings"
    environment = json.loads((settings / "crates-io-environment.json").read_bytes())
    assert environment["reviewers"] == [{"type": "User", "id": 434849}]
    assert environment["can_admins_bypass"] is False
    assert environment["deployment_branch_policy"] == {"protected_branches": False, "custom_branch_policies": True}
    assert json.loads((settings / "crates-io-tags.json").read_bytes()) == {"name": "v*", "type": "tag"}
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    auth = next(step["uses"] for step in workflow["jobs"]["publish"]["steps"] if step.get("id") == "auth")
    allowed = json.loads((settings / "actions-selected.json").read_bytes())
    assert [pattern for pattern in allowed["patterns_allowed"] if pattern.startswith("rust-lang/crates-io-auth-action@")] == [auth]
    assert allowed["verified_allowed"] is False
    updates = tomllib.loads((ROOT / ".github/action-updates.toml").read_text(encoding="utf-8"))["actions"]
    assert "rust-lang/crates-io-auth-action" not in updates
    assert "acgetchell/research-repo-tools/.github/workflows/dependabot-approve.yml" not in updates
    auto_merge = (ROOT / ".github/workflows/dependabot-auto-merge.yml").read_text(encoding="utf-8")
    assert '".github/workflows/publish-crates.yml"' not in auto_merge
