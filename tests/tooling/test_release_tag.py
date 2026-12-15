"""Exercise Delaunay's release recipes in a disposable Git repository."""

import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml
from research_repo_tools.process import run_command

if TYPE_CHECKING:
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[2]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
TAG = f"v{VERSION}"


def test_release_tag_prepares_the_draft_without_a_duplicate_dependency_audit() -> None:
    """Branch filters stay intact while only the release workflow selects tags."""
    workflows = ROOT / ".github/workflows"
    triggers = yaml.safe_load((workflows / "audit.yml").read_bytes())[True]
    assert triggers["push"]["branches"] == ["**"]
    assert "tags" not in triggers["push"]
    assert triggers["push"]["paths"] == triggers["pull_request"]["paths"]
    assert {"**/Cargo.toml", "**/Cargo.lock", "pyproject.toml", "uv.lock"} <= set(triggers["push"]["paths"])
    assert triggers["schedule"]
    assert "workflow_dispatch" in triggers
    prepare = yaml.safe_load((workflows / "prepare-release.yml").read_bytes())
    assert prepare[True]["push"] == {"tags": ["v*"]}
    commands = "\n".join(step.get("run", "") for step in prepare["jobs"]["verify"]["steps"])
    assert "release dependency-builds" in commands
    assert "release cargo-fetch" in commands
    assert commands.index("release cargo-fetch") < commands.index("release runtime record") < commands.index("release evidence wait")


# Launch the installed CLI with offline providers in the isolated child. The
# checkout, version checks, selection replay, annotation and tag are real.
_LAUNCHER = """
import os, subprocess, sys
from pathlib import Path

def uv_main() -> int:
    args = sys.argv[1:]
    if args == ["--version"]:
        print("uv " + os.environ["TEST_UV_VERSION"])
        return 0
    assert args[0] == "run"
    if "python" in args:
        command = args[args.index("python") + 1:]
        if "--active" in args:
            assert command[:2] == ["-I", "-c"]
            command[2] = Path(os.environ["PROVIDER"]).read_text(encoding="utf-8") + command[2]
    else:
        assert args[-3:] == ["research-repo-tools", "release", "cargo-fetch"]
        command = ["-I", "-c", Path(os.environ["PROVIDER"]).read_text(encoding="utf-8") +
                   "from research_repo_tools.cli import entrypoint; sys.exit(entrypoint())", *args[-2:]]
    return subprocess.run([os.environ["TEST_INTERPRETER"], *command]).returncode

def gh_main() -> None:
    raise AssertionError("Unexpected remote operation")
"""

_PROVIDER = """
import hashlib, os, sys
from pathlib import Path
from research_repo_tools import dependency_provenance, release_evidence, release_workflow, toolchain
from research_repo_tools.evidence import deterministic_json

owner = Path(os.environ["RRT_RELEASE_ACQUISITION"])
cache = owner / "cargo-home"

def fetch(runtime: toolchain.Runtime, args: list[str]) -> int:
    assert args[:4] == ["cargo", "fetch", "--locked", "--manifest-path"]
    home = runtime._managed_environment()[0]["CARGO_HOME"]
    assert home != os.environ["SHELL_CACHE"]
    cache.write_text(home, encoding="utf-8")
    with (owner / "manifests").open("a", encoding="utf-8") as stream:
        print(Path(args[4]).relative_to(Path.cwd()).as_posix(), file=stream)
    return 0

def dependencies(*args: object, **kwargs: object) -> None:
    assert os.environ["CARGO_HOME"] == cache.read_text(encoding="utf-8")

def signed(policy: object, version: str, commit: str, api: object, *, expected: bytes | None,
           backup: release_evidence.ArtifactBackup, **kwargs: object) -> bytes:
    payload = b"original signed crate"
    archive = backup.directory / "456.zip"
    if backup.replay:
        assert archive.read_bytes() == payload
    else:
        archive.write_bytes(payload)
    selection = deterministic_json({
        "policy": {"guarantee": "cargo-archive", "repository": "acgetchell/delaunay", "event": "push",
                   "ref": "refs/heads/main", "signing_job": "release-evidence"},
        "package": {"name": "delaunay", "version": version},
        "run": {"id": 123, "run_attempt": 1, "head_sha": commit, "path": ".github/workflows/ci.yml"},
        "artifact": {"id": 456, "digest": "sha256:" + hashlib.sha256(payload).hexdigest()},
    })
    if backup.replay:
        assert expected == selection
    return selection

def candidate(settings: object, *args: str) -> None:
    assert args[:2] == ("evidence", "candidate")
    def value(option: str) -> str:
        return args[args.index(option) + 1]
    assert Path(value("--payload")) == owner / "run.json"
    content = deterministic_json({"commit": value("--commit"), "acquisition": value("--acquisition-sha256")})
    if "--acceptance" in args:
        assert Path(value("--acceptance")).read_bytes() == content
    Path(value("--output")).write_bytes(content)

toolchain.run_command = fetch
dependency_provenance.check_release_dependencies = dependencies
release_evidence.verify_release_evidence = signed
release_workflow._run = candidate
"""


@pytest.mark.parametrize("named", [False, True], ids=["default", "named-recovery"])
def test_tag_replays_the_same_acceptance_and_managed_cache(
    tmp_path: Path, native_console_scripts: Callable[[Path, str, dict[str, str]], Path], *, named: bool
) -> None:
    """A prerequisite failure must leave the tag absent and the original handoff reusable."""
    checkout = tmp_path / "release café"
    checkout.mkdir()
    shutil.copytree(ROOT / "just", checkout / "just")
    for name in (
        "justfile",
        ".python-version",
        "rust-toolchain.toml",
        "Cargo.toml",
        "Cargo.lock",
        "pyproject.toml",
        "uv.lock",
        "CITATION.cff",
        "CHANGELOG.md",
        "README.md",
        "REFERENCES.md",
        "tooling/release-workflow.toml",
        "tooling/release-evidence.toml",
        "dependency-sources.toml",
        "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml",
        "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.lock",
    ):
        (checkout / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, checkout / name)
    provider = tmp_path / "provider.py"
    provider.write_text(_PROVIDER, encoding="utf-8")
    tools = native_console_scripts(tmp_path / "external tools", _LAUNCHER, {"uv": "uv_main", "gh": "gh_main"})
    owner = tmp_path / "original acquisition"
    owner.mkdir()
    for name in ("acquisition", "publication"):
        (owner / f"{name}.sha256").write_text("a" * 64, encoding="utf-8")
    pin = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["required-version"]
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(("GIT_", "GH_", "GITHUB_"))}
    env.update(
        TEST_UV_VERSION=pin.removeprefix("=="),
        TEST_INTERPRETER=sys.executable,
        PROVIDER=str(provider),
        PATH=str(tools) + os.pathsep + env["PATH"],
        RRT_RELEASE_ACQUISITION=str(owner),
        CARGO_HOME=str(tmp_path / "empty"),
        SHELL_CACHE=str(tmp_path / "empty"),
    )

    def git(*args: str) -> str:
        return run_command("git", ["--no-pager", *args], cwd=checkout, env=env).stdout.strip()

    def recipe(*args: str, success: bool = True) -> str:
        result = run_command("just", args, env=env, cwd=checkout, check=False)
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        return result.stdout + result.stderr

    git("init", "-b", "main")
    for key, value in (
        ("user.name", "Fixture"),
        ("user.email", "fixture@example.invalid"),
        ("tag.gpgSign", "false"),
        ("commit.gpgSign", "false"),
        ("core.hooksPath", str(tmp_path / "no-hooks")),
    ):
        git("config", "--local", key, value)
    git("add", ".")
    git("commit", "-m", "Reviewed release")
    commit = git("rev-parse", "HEAD")
    recipe("release-fetch-dependencies")
    assert (owner / "manifests").read_text(encoding="utf-8").splitlines() == ["Cargo.toml", "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml"]
    assert "missing accepted pre-tag evidence" in recipe("tag", TAG, success=False)
    assert not git("tag", "--list")
    recipe("release-evidence")
    state = tmp_path / "release-handoffs/acgetchell/delaunay" / TAG / commit
    acceptance = state / "acceptance.json"
    original = acceptance.read_bytes()
    assert commit in recipe("release-status")
    recipe("tag", "v0.0.0", success=False)
    recipe("tag", TAG, "--commit", "f" * 40, success=False)
    rejected = recipe("tag", TAG, "--acceptance", str(state / "evidence/acceptance.json"), success=False)
    assert "Restore the reviewed candidate acceptance at" in rejected
    assert not git("tag", "--list")
    options = ["--acceptance", str(acceptance), "--commit", commit] if named else []
    output = recipe("tag", TAG, *options)
    assert f"Verified annotated tag {TAG} at {commit}" in output
    assert git("cat-file", "-t", f"refs/tags/{TAG}") == "tag"
    assert git("rev-parse", f"refs/tags/{TAG}^{{commit}}") == commit
    annotation = git("for-each-ref", "--format=%(contents)", f"refs/tags/{TAG}")
    assert annotation
    # Git stores LF in the tag. The CLI can print the same text with CRLF.
    assert annotation.replace("\r\n", "\n") in output.replace("\r\n", "\n")
    assert "missing draft/target.json" in recipe("release-publish", TAG, success=False)
    assert acceptance.read_bytes() == (state / "revalidated.json").read_bytes() == original
