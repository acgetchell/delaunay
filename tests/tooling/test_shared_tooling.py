"""Consumer integration checks for the pinned public maintenance CLI and recipes."""

import json
import os
import re
import shlex
import shutil
import sys
import tomllib
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml
from research_repo_tools import config, semgrep
from research_repo_tools.cli import main
from research_repo_tools.dependency_policy import load_policy
from research_repo_tools.just_inspect import dry_run
from research_repo_tools.process import run_command as run_safe_command
from research_repo_tools.toolchain_config import shared_rust_channel

import notebook_validation_rendering as validation_rendering

if TYPE_CHECKING:
    import subprocess

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
UPDATE_PREFIX = ["run", "--locked", "--only-group", "tooling", "--inexact", "research-repo-tools"]
FIXTURE_MANIFEST = "tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml"


def write_stub(directory: Path, name: str, source: str) -> None:
    """Make a portable executable backed by this test environment's interpreter."""
    program = directory / f"{name}_stub.py"
    program.write_text(source, encoding="utf-8")
    executable = directory / name
    content = f'#!/bin/sh\nexec {shlex.quote(Path(sys.executable).as_posix())} {shlex.quote(program.as_posix())} "$@"\n'
    executable.write_text(content, encoding="utf-8", newline="\n")
    executable.chmod(0o755)
    if os.name == "nt":
        (directory / f"{name}.cmd").write_text(f'@echo off\n"{sys.executable}" "{program}" %*\n', encoding="utf-8")


def test_published_pin_configuration_and_inventory() -> None:
    groups = MANIFEST["dependency-groups"]
    policy = tomllib.loads((ROOT / "dependency-sources.toml").read_bytes().decode())
    supplier = policy["sources"]["tooling"]["version"]
    assert groups["tooling"] == [f"research-repo-tools[python-tools]=={supplier}"]
    assert {"include-group": "tooling"} in groups["dev"]
    assert version("research-repo-tools") == supplier
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    package = next(item for item in lock["package"] if item["name"] == "research-repo-tools")
    assert package["version"] == supplier
    assert package["source"] == {"registry": "https://pypi.org/simple"}
    toolchain = MANIFEST["tool"]["research-repo-tools"]["toolchain"]
    assert toolchain["inherit-rust"] is True
    assert toolchain["inherit-rust-msrv"] is True
    channel = shared_rust_channel()
    assert tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]["channel"] == channel
    for manifest in ("Cargo.toml", FIXTURE_MANIFEST):
        assert tomllib.loads((ROOT / manifest).read_text(encoding="utf-8"))["package"]["rust-version"] == channel
    assert tomllib.loads((ROOT / "clippy.toml").read_text(encoding="utf-8"))["msrv"] == channel
    reusable = (ROOT / ".github/workflows/dependabot-auto-merge.yml").read_text(encoding="utf-8")
    assert re.search(r"dependabot-approve\.yml@[0-9a-f]{40} # v" + re.escape(supplier) + r"$", reusable, re.MULTILINE)
    assert MANIFEST["tool"]["uv"]["required-version"].startswith("==")
    tools = MANIFEST["tool"]["research-repo-tools"]["toolchain"]["cargo"]
    assert all(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", pin) for pin in tools.values())
    assert {"cargo-edit", "cargo-audit", "cargo-nextest", "samply", "clippy-sarif", "sarif-fmt"} <= tools.keys()
    assert {"tectonic", "tex-fmt"}.isdisjoint(tools)
    assert "papers" not in groups
    assert "pypdf" not in {package["name"] for package in lock["package"]}
    assert "just" not in tools
    assert "cargo-update" not in tools


@pytest.mark.parametrize(
    ("workflow", "job"),
    [
        ("ci", "release-package"),
        ("prepare-release", "verify"),
        ("publish-crates", "verify"),
        ("release-benchmarks", "runtime"),
        ("verify-release", "published-release"),
    ],
)
def test_release_jobs_install_the_locked_tooling_group(workflow: str, job: str) -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows" / f"{workflow}.yml").read_bytes())["jobs"]
    commands = [line for step in jobs[job]["steps"] for line in step.get("run", "").splitlines()]
    assert "uv sync --locked --managed-python --only-group tooling" in commands


@pytest.fixture
def recording_recipes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Execute the merged Justfile with local recording processes only."""
    (tmp_path / "justfile").write_bytes((ROOT / "justfile").read_bytes())
    shutil.copytree(ROOT / "just", tmp_path / "just")
    for name in ("pyproject.toml", "uv.lock", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".python-version"):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    fixture = tmp_path / FIXTURE_MANIFEST
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes((ROOT / FIXTURE_MANIFEST).read_bytes())
    fixture.with_name("Cargo.lock").write_bytes((ROOT / FIXTURE_MANIFEST).with_name("Cargo.lock").read_bytes())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_stub(
        bin_dir,
        "uv",
        "import json, os, sys\nfrom pathlib import Path\n"
        "log = Path('calls.jsonl')\n"
        "with log.open('a', encoding='utf-8') as stream: stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "sys.exit(23 if len(log.read_text(encoding='utf-8').splitlines()) == int(os.environ.get('FAIL_STEP', '0')) else 0)\n",
    )
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("FAIL_STEP", raising=False)
    return tmp_path


def invoke_recipe(root: Path, recipe: str, *args: str) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    """Run real Just composition and return the recorded public CLI boundaries."""
    result = run_safe_command("just", ["--justfile", str(root / "justfile"), recipe, *args], cwd=root, check=False)
    log = root / "calls.jsonl"
    calls: list[list[str]] = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return result, calls


def test_release_run_uses_external_uv_before_bootstrap(recording_recipes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the recording uv first on PATH and require the installed uv to run both stages."""
    monkeypatch.setenv("UV_OFFLINE", "1")
    result, calls = invoke_recipe(recording_recipes, "release-run", "--exec-uv", "", "--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[:2] == ["uv", MANIFEST["tool"]["uv"]["required-version"].removeprefix("==")]
    assert calls == []


@pytest.mark.parametrize("failure", [0, 1, 2])
def test_packaged_rustdoc_selects_features_and_propagates_failure(recording_recipes: Path, monkeypatch: pytest.MonkeyPatch, failure: int) -> None:
    monkeypatch.setenv("FAIL_STEP", str(failure))
    result, calls = invoke_recipe(recording_recipes, "doc-package-check")
    managed = ["run", "--locked", "--no-sync", "--group", "dev", "research-repo-tools", "toolchain", "run", "--"]
    default = [*managed, "research-repo-tools", "validation", "cargo-docs", "delaunay"]
    assert calls == [default, [*default, "--all-features"]][: failure or None]
    assert result.returncode == (23 if failure else 0), result.stderr


@pytest.mark.parametrize("directory", ["", "package evidence café"])
def test_release_package_uses_managed_cargo_and_preserves_the_requested_directory(recording_recipes: Path, directory: str) -> None:
    result, calls = invoke_recipe(recording_recipes, "release-package", *([directory] if directory else []))
    assert result.returncode == 0, result.stderr
    command = ["run", "--locked", "--no-sync", "research-repo-tools", "toolchain", "run", "--tool", "cargo", "--"]
    expected = [*command, "research-repo-tools", "validation", "cargo-package", "--package", "delaunay"]
    assert calls == [[*expected, "--output", directory] if directory else expected]


def test_release_preparation_fetches_the_declared_cargo_graphs(recording_recipes: Path) -> None:
    policy = load_policy(ROOT)
    assert policy is not None
    fixture = next(project for project in policy.projects if project.directory == Path(FIXTURE_MANIFEST).parent.as_posix())
    assert fixture.cargo_owner is not None
    assert fixture.cargo_owner.directory == "."

    result, calls = invoke_recipe(recording_recipes, "release-dependency-builds")
    assert result.returncode == 0, result.stderr
    selected = ["run", "--locked", "--no-sync", "research-repo-tools", "toolchain", "run", "--tool", "cargo", "--"]
    assert calls == [
        ["sync", "--locked", "--group", "dev"],
        ["run", "--locked", "--no-sync", "research-repo-tools", "release", "cargo-fetch"],
        [*selected, "research-repo-tools", "release", "dependency-builds"],
    ]
    assert "research-repo-tools release cargo-fetch" in dry_run(ROOT, "release-fetch-dependencies").stderr


def test_interrupted_release_reuses_the_checkpoint_and_report_inputs(recording_recipes: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only resume may restart the acquisition. Capture and promotion reuse its outputs."""
    managed = ["run", "--locked", "--no-sync", "--group", "dev", "research-repo-tools", "toolchain", "run", "--"]
    performance = [*managed, "research-repo-tools", "performance"]
    config_args = ["tooling/performance-release.toml", "--release-intent"]
    acquire = [*performance, "release", *config_args, "--checkpoint", "target/bench-reports/release-checkpoint", "--progress-cadence", "300"]
    probe = ["run", "--locked", "--no-sync", "--no-python-downloads", "research-repo-tools", "--version"]
    monkeypatch.setenv("FAIL_STEP", "2")
    interrupted, calls = invoke_recipe(recording_recipes, "performance-release")
    assert interrupted.returncode == 23
    assert calls == [probe, acquire]
    monkeypatch.delenv("FAIL_STEP")
    for recipe in ("performance-resume", "performance-capture", "performance-promote"):
        result, calls = invoke_recipe(recording_recipes, recipe)
        assert result.returncode == 0, result.stderr
    assert [call for call in calls if call != probe] == [
        acquire,
        [*acquire, "--resume"],
        [*performance, "capture", *config_args],
        [
            *performance,
            "promote",
            "tooling/performance-report.toml",
            "--payload",
            "target/bench-reports/performance.run.json",
            "--manifest",
            "target/bench-reports/performance.evidence.json",
        ],
    ]


def test_figure_check_requires_new_renders(recording_recipes: Path) -> None:
    """A successful notebook command can skip its render cell."""
    root = recording_recipes
    for directory in (root / "docs/assets/validation", root / "target/notebooks/01_validation/validation_figures"):
        directory.mkdir(parents=True)
        for name in validation_rendering.EXPECTED_VALIDATION_FIGURE_NAMES:
            (directory / name).write_bytes(validation_rendering.PNG_SIGNATURE + name.encode())
    write_stub(
        root / "bin",
        "uv",
        "import sys\n"
        f"sys.path.insert(0, {str(Path(validation_rendering.__file__).parent)!r})\n"
        "import notebook_validation_rendering as rendering\n"
        "if 'notebook_validation_rendering' in sys.argv:\n"
        "    sys.exit(rendering.main(sys.argv[sys.argv.index('notebook_validation_rendering') + 1:]))\n",
    )
    result, _ = invoke_recipe(root, "validation-doc-figures-check")
    assert result.returncode == 1
    assert "unable to compare validation figures" in result.stderr


@pytest.mark.parametrize("stale", [False, True])
def test_figure_check_ignores_ambient_publish_destination(recording_recipes: Path, monkeypatch: pytest.MonkeyPatch, *, stale: bool) -> None:
    """The real check recipe never publishes, even when its parent enables refreshes."""
    root = recording_recipes
    tracked = root / "docs/assets/validation"
    tracked.mkdir(parents=True)
    expected = {name: validation_rendering.PNG_SIGNATURE + name.encode() for name in validation_rendering.EXPECTED_VALIDATION_FIGURE_NAMES}
    for name, content in expected.items():
        (tracked / name).write_bytes(content)
    monkeypatch.setenv("DELAUNAY_VALIDATION_DOC_FIGURE_DIR", "docs/assets/validation")
    write_stub(
        root / "bin",
        "uv",
        "import os, shutil, sys\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(Path(validation_rendering.__file__).parent)!r})\n"
        "import notebook_validation_rendering as rendering\n"
        "if 'execute' in sys.argv:\n"
        "    generated = Path('target/notebooks/01_validation/validation_figures')\n"
        "    generated.mkdir(parents=True)\n"
        "    for name in rendering.EXPECTED_VALIDATION_FIGURE_NAMES:\n"
        "        shutil.copyfile(Path('docs/assets/validation') / name, generated / name)\n"
        f"    if {stale!r}:\n"
        "        (generated / rendering.EXPECTED_VALIDATION_FIGURE_NAMES[0]).write_bytes(rendering.PNG_SIGNATURE + b'new figure')\n"
        "    destination = os.environ.get('DELAUNAY_VALIDATION_DOC_FIGURE_DIR')\n"
        "    Path('publish-switch.txt').write_text(destination or '', encoding='utf-8')\n"
        "    if destination:\n"
        "        rendering.publish_validation_figure_set(generated, Path(destination))\n"
        "elif 'notebook_validation_rendering' in sys.argv:\n"
        "    sys.exit(rendering.main(sys.argv[sys.argv.index('notebook_validation_rendering') + 1:]))\n",
    )

    result, _ = invoke_recipe(root, "validation-doc-figures-check")

    assert {path.name: path.read_bytes() for path in tracked.iterdir()} == expected
    assert (root / "publish-switch.txt").read_text(encoding="utf-8") == ""
    assert result.returncode == int(stale), result.stderr
    assert ("tracked validation figures are stale" in result.stderr) == stale


def update_commands(recipe: str) -> list[list[str]]:
    """Describe the consumer's update contract, including its isolated Cargo root."""
    tools = [
        ["run", "--no-config", "--no-sync", "--no-python-downloads", "research-repo-tools", "deps", "update-uv"],
        [*UPDATE_PREFIX, "toolchain", "upgrade"],
    ]
    cargo = [
        [*UPDATE_PREFIX, "toolchain", "run", "--", "cargo", *args]
        for args in (
            ["upgrade", "--incompatible", "allow"],
            ["upgrade", "--manifest-path", FIXTURE_MANIFEST, "--incompatible", "allow"],
            ["update"],
            ["update", "--manifest-path", FIXTURE_MANIFEST],
        )
    ]
    python = [
        [
            "run",
            "--isolated",
            "--locked",
            "--only-group",
            "tooling",
            "research-repo-tools",
            "deps",
            "update-python",
            "--all-projects",
            "--adopt-supplier",
            "tooling",
        ]
    ]
    audit = [
        ["run", "--locked", "--group", "dev", "research-repo-tools", "security", "osv", "uv.lock", "Cargo.lock", FIXTURE_MANIFEST.replace(".toml", ".lock")]
    ]
    return {
        "update": tools + cargo + python + audit,
        "update-tools": tools,
        "update-cargo-tools": tools[1:2],
        "update-dependencies": cargo + python + audit,
        "update-cargo-dependencies": cargo,
        "update-python-dependencies": python,
    }[recipe]


@pytest.mark.parametrize(
    "recipe",
    ["update", "update-tools", "update-cargo-tools", "update-dependencies", "update-cargo-dependencies", "update-python-dependencies"],
)
def test_update_composition_and_boundaries(recording_recipes: Path, recipe: str) -> None:
    files = [recording_recipes / name for name in ("pyproject.toml", "uv.lock", "Cargo.toml", "Cargo.lock", FIXTURE_MANIFEST)]
    before = {path: path.read_bytes() for path in files}
    result, calls = invoke_recipe(recording_recipes, recipe)
    assert result.returncode == 0, result.stderr
    assert calls == update_commands(recipe)
    assert {path: path.read_bytes() for path in files} == before


@pytest.mark.parametrize("step", range(1, 9))
def test_update_failure_stops_later_steps(recording_recipes: Path, monkeypatch: pytest.MonkeyPatch, step: int) -> None:
    monkeypatch.setenv("FAIL_STEP", str(step))
    result, calls = invoke_recipe(recording_recipes, "update")
    assert result.returncode == 23, result.stderr
    assert calls == update_commands("update")[:step]


@pytest.mark.parametrize(
    ("recipe", "arguments", "command"),
    [
        ("review", [], ["review", "branch", "--base=origin/main"]),
        ("review", ["topic/$(touch SHOULD_NOT_EXIST);literal"], ["review", "branch", "--base=topic/$(touch SHOULD_NOT_EXIST);literal"]),
        ("review-uncommitted", [], ["review", "uncommitted"]),
        (
            "changelog-release",
            ["v0.9.0", "2026-10-04"],
            [
                "toolchain",
                "run",
                "--",
                "research-repo-tools",
                "changelog",
                "generate",
                "--tag",
                "v0.9.0",
                "--date",
                "2026-10-04",
            ],
        ),
        ("release-notes", ["v0.7.5"], ["changelog", "notes", "v0.7.5"]),
    ],
)
def test_public_recipe_arguments(recording_recipes: Path, recipe: str, arguments: list[str], command: list[str]) -> None:
    result, calls = invoke_recipe(recording_recipes, recipe, *arguments)
    assert result.returncode == 0, result.stderr
    synchronization = ["--no-sync"] if command[0] == "toolchain" else []
    assert calls == [["run", "--locked", *synchronization, "--group", "dev", "research-repo-tools", *command]]
    assert not (recording_recipes / "SHOULD_NOT_EXIST").exists()


@pytest.mark.parametrize(("scope", "base"), [("branch", "origin/main"), ("branch", "topic/local"), ("uncommitted", None)])
@pytest.mark.parametrize("status", [0, 23])
def test_installed_review_discovers_consumer_instructions_and_propagates_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str, base: str | None, status: int
) -> None:
    """Exercise the installed shared implementation without GitHub or CodeRabbit."""
    git_log = tmp_path / "git.jsonl"
    monkeypatch.setenv("GIT_LOG", str(git_log))
    write_stub(
        tmp_path,
        "git",
        "import json, os, sys\nfrom pathlib import Path\n"
        "with Path(os.environ['GIT_LOG']).open('a') as stream: stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if 'ls-remote' in sys.argv:\n"
        "    print('a' * 40 + '\\trefs/heads/main')\n"
        "elif '--show-toplevel' in sys.argv:\n"
        "    sys.stdout.buffer.write(os.fsencode(os.getcwd()) + b'\\n')\n"
        "elif '--verify' in sys.argv or 'merge-base' in sys.argv:\n"
        "    print('a' * 40)\n",
    )
    log = tmp_path / "review.json"
    monkeypatch.setenv("REVIEW_LOG", str(log))
    write_stub(
        tmp_path,
        "coderabbit",
        "import json, os, sys\nfrom pathlib import Path\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('0.7.7')\n"
        "    sys.exit(0)\n"
        "Path(os.environ['REVIEW_LOG']).write_text(json.dumps(sys.argv[1:]))\n"
        f"if {status} == 0:\n"
        "    print(json.dumps({'type': 'complete', 'status': 'review_completed', 'findings': 0, 'reviewedFiles': ['AGENTS.md']}))\n"
        f"sys.exit({status})\n",
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    options = ["--base", base] if base is not None else []
    assert main(["--root", str(ROOT), "review", scope, *options]) == status
    arguments = json.loads(log.read_text(encoding="utf-8"))
    assert arguments[:3] == ["review", "--agent", "--include-untracked"]
    assert arguments[-3:] == ["--config", str(ROOT / "AGENTS.md"), str(ROOT / ".coderabbit.yml")]
    if base is not None:
        assert f"--base={base}" in arguments
    git_calls = [json.loads(line) for line in git_log.read_text(encoding="utf-8").splitlines()] if git_log.exists() else []
    assert any("ls-remote" in call for call in git_calls) == (base == "origin/main")
    assert any("ls-files" in call and "--stage" in call for call in git_calls)
    assert any("merge-base" in call for call in git_calls) == (scope == "branch")
    assert ("--uncommitted" in arguments) == (scope == "uncommitted")


def test_real_release_configuration_is_valid() -> None:
    assert main(["--root", str(ROOT), "release", "check"]) == 0


def test_branch_review_of_verified_payload_keeps_its_report_in_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the public recipe on a disposable review tree and model only the provider."""
    # Git selectors inherited from hooks can redirect even init, add and
    # restore outside this fixture. The nested recipe inherits this isolation.
    for name in tuple(os.environ):
        if name.upper().startswith("GIT_"):
            monkeypatch.delenv(name)
    checkout, binaries = tmp_path / "review", tmp_path / "tools"
    checkout.mkdir()
    binaries.mkdir()
    for name in ("justfile", "pyproject.toml", "AGENTS.md", ".coderabbit.yml"):
        shutil.copyfile(ROOT / name, checkout / name)
    shutil.copytree(ROOT / "just", checkout / "just")

    def git(*args: str) -> str:
        return run_safe_command(
            "git", ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgSign=false", *args], cwd=checkout
        ).stdout.strip()

    git("init", "-b", "review-base")
    hooks = tmp_path / "empty-hooks"
    hooks.mkdir()
    git("config", "--local", "core.hooksPath", str(hooks))
    git("add", ".")
    git("commit", "-m", "Review base")
    base = git("rev-parse", "HEAD")
    archived = Path("docs/performance-runs/runs/4045fd56b9eeb632ab730c4e1700eed87c897425fc4c5579c204a97c2ea0024d")
    raw, report = (archived / "run.json").as_posix(), (archived / "report.md").as_posix()
    assert (ROOT / raw).stat().st_size > 5_000_000
    (checkout / archived).mkdir(parents=True)
    for name in (raw, report):
        shutil.copyfile(ROOT / name, checkout / name)
    git("add", raw, report)
    prepared_tree = git("write-tree")
    git("--literal-pathspecs", "restore", "--source=HEAD", "--staged", "--worktree", "--", raw)
    git("diff", "--cached", "--quiet", prepared_tree, "--", ".", f":(top,exclude,literal){raw}")
    assert git("diff", "--cached", "--name-only", base) == report
    write_stub(
        binaries,
        "uv",
        "import subprocess, sys\nassert sys.argv[1:6] == ['run', '--locked', '--group', 'dev', 'research-repo-tools']\n"
        "raise SystemExit(subprocess.run([sys.executable, '-I', '-m', 'research_repo_tools', *sys.argv[6:]], check=False).returncode)\n",
    )
    write_stub(
        binaries,
        "coderabbit",
        "import json, os, sys\n"
        "if sys.argv[1:] == ['--version']:\n    print('0.7.7')\n    sys.exit(0)\n"
        "assert '--base=review-base' in sys.argv\n"
        f"report = {report!r}\n"
        "result = {'type': 'complete', 'status': 'review_completed', 'findings': 0, 'reviewedFiles': [report]}\n"
        "if os.environ.get('SKIP_REPORT') == '1':\n"
        "    result.update(reviewedFiles=[], unreviewedFiles=[{'path': report, 'reason': 'diff_too_large'}])\n"
        "print(json.dumps(result))\n",
    )
    monkeypatch.setenv("PATH", str(binaries) + os.pathsep + os.environ["PATH"])
    for skipped in (False, True):
        monkeypatch.setenv("SKIP_REPORT", "1" if skipped else "0")
        result, _ = invoke_recipe(checkout, "review", "review-base")
        assert (result.returncode != 0) == skipped, result.stderr
        if skipped:
            assert report in result.stderr + result.stdout
            assert "skipped 1 file" in result.stderr + result.stdout


def test_release_cache_guard_includes_every_publication_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match the same setup step in release workflows and allow it in ordinary CI."""
    directory = tmp_path / ".github/workflows"
    directory.mkdir(parents=True)
    releases = {"release-benchmarks.yml", "prepare-release.yml", "verify-release.yml", "publish-crates.yml"}
    step = "      - uses: astral-sh/setup-uv@v10\n"
    for name in releases | {"ci.yml"}:
        (directory / name).write_text(
            f"jobs:\n  build:\n    steps:\n{step}        with:\n          enable-cache: false\n{step}",
            encoding="utf-8",
        )
    monkeypatch.setenv("SEMGREP_SETTINGS_FILE", str(tmp_path / "semgrep-settings.yml"))
    result = run_safe_command(
        "semgrep",
        ["scan", "--config", str(ROOT / "semgrep.yaml"), "--json", "--metrics=off", "--disable-version-check", "--no-git-ignore", "."],
        cwd=tmp_path,
    )
    scan = json.loads(result.stdout)
    assert {Path(path).name for path in scan["paths"]["scanned"]} >= releases | {"ci.yml"}
    findings = scan["results"]
    guarded = [(Path(item["path"]).name, item["start"]["line"]) for item in findings if item["check_id"].endswith("release-setup-uv-cache-disabled")]
    assert sorted(guarded) == sorted((name, 7) for name in releases)


def test_active_document_rules_exclude_migrated_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same stale prose blocks active docs and remains valid in release history."""
    active = tmp_path / "docs/history_probe.md"
    archived = tmp_path / "docs/archives/changelog/0.7.md"
    archived.parent.mkdir(parents=True)
    content = (
        "# Historical notes\n\n`Point<f64, 3>` was the old API.\n\n"
        "The old example called `build().unwrap()`.\n\n"
        "This release introduced a 4-level validation hierarchy.\n\n"
        "Validate compact 3D toroidal quotients.\n"
    )
    for path in (active, archived):
        path.write_text(content, encoding="utf-8")
    monkeypatch.setenv("SEMGREP_SETTINGS_FILE", str(tmp_path / "semgrep-settings.yml"))
    result = run_safe_command(
        "semgrep",
        [
            "scan",
            "--config",
            str(ROOT / "semgrep.yaml"),
            "--json",
            "--error",
            "--metrics=off",
            "--disable-version-check",
            "--no-git-ignore",
            str(active),
            str(archived),
        ],
        cwd=tmp_path,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    findings = json.loads(result.stdout)["results"]
    assert len(findings) == 4
    assert {Path(finding["path"]).resolve() for finding in findings} == {active.resolve()}


POLICY_FIXTURES = (
    "src/triangulation/numeric_conversions.rs",
    "src/core/tds/hash_collections.rs",
    "src/core/tds/snapshot.rs",
    ".github/workflows/action_policy.yml",
    ".github/actions/policy/action.yml",
)


@pytest.fixture(scope="module")
def production_findings(tmp_path_factory: pytest.TempPathFactory) -> tuple[tuple[Path, str], ...]:
    """Run one native scan while retaining an independent result for every file."""
    tmp_path = tmp_path_factory.mktemp("production-policy")
    targets = [tmp_path / path for path in POLICY_FIXTURES]
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "tests/semgrep" / target.relative_to(tmp_path), target)
    rules = semgrep.configured_rules(config.load(root=ROOT))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"rules": list(rules.values())}), encoding="utf-8")
    result = run_safe_command(
        "semgrep",
        [
            "scan",
            "--config",
            str(policy),
            "--json",
            "--error",
            "--metrics=off",
            "--disable-version-check",
            "--no-git-ignore",
            "--no-rewrite-rule-ids",
            *map(str, targets),
        ],
        cwd=tmp_path,
        env=os.environ | {"SEMGREP_SETTINGS_FILE": str(tmp_path / "semgrep-settings.yml")},
        check=False,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert not report["errors"]
    matches: list[tuple[Path, str]] = []
    for row in report["results"]:
        path, rule = row["path"], row["check_id"]
        assert isinstance(path, str)
        assert isinstance(rule, str)
        matches.append(((tmp_path / path).resolve().relative_to(tmp_path.resolve()), rule))
    findings = tuple(matches)
    assert {path for path, _ in findings} == set(map(Path, POLICY_FIXTURES))
    return findings


@pytest.mark.parametrize("source_path", POLICY_FIXTURES)
def test_policy_rules_cover_production_paths(production_findings: tuple[tuple[Path, str], ...], source_path: str) -> None:
    """Check the exact rule multiset for this path against the annotated oracle."""
    source = (ROOT / "tests/semgrep" / source_path).read_text(encoding="utf-8")
    expected = Counter(re.findall(r"(?:#|//) ruleid: ([\w.-]+)", source))
    assert expected
    assert Counter(rule for path, rule in production_findings if path == Path(source_path)) == expected


def test_archive_notes_are_available_from_installed_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--root", str(ROOT), "changelog", "notes", "v0.7.5"]) == 0
    assert "0.7.5" in capsys.readouterr().out


def test_installed_review_rejects_stale_default_before_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The actual consumer fails closed before its review stub can run."""
    write_stub(tmp_path, "git", "import sys\nprint('a' * 40 if 'ls-remote' not in sys.argv else 'b' * 40 + '\\trefs/heads/main')\n")
    marker = tmp_path / "started"
    monkeypatch.setenv("REVIEW_MARKER", str(marker))
    write_stub(
        tmp_path,
        "coderabbit",
        "import os, sys\nfrom pathlib import Path\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('0.7.7')\n"
        "    sys.exit(0)\n"
        "Path(os.environ['REVIEW_MARKER']).touch()\n",
    )
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    assert main(["--root", str(ROOT), "review", "branch"]) == 1
    assert "git fetch origin" in capsys.readouterr().err
    assert not marker.exists()


def test_installed_prospective_changelog_preserves_date_and_rust_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preview and publication preserve declared dates and literal Rust generics."""
    manifest = (ROOT / "pyproject.toml").read_text(encoding="utf-8").replace('formatter = "docs/templates/changelog_format.toml"\n', "")
    (tmp_path / "pyproject.toml").write_text(manifest, encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## [0.8.2] - 2026-09-15\n\n- Previous release.\n", encoding="utf-8")
    generated = (
        "# Changelog\n\n## [0.9.0] - 1999-01-01\n\n### Changed\n\n"
        "- Preserve `Tds<f64, (), (), 3>`.\n\n```rust\nlet x: Vec<Option<f64>> = Vec::new();\n```\n\n"
        "## [0.8.2] - 1999-01-01\n\n- Previous release.\n"
    )
    write_stub(tmp_path, "git-cliff", f"print({generated!r})\n")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    original = (tmp_path / "CHANGELOG.md").read_bytes()
    arguments = ["--root", str(tmp_path), "changelog", "generate", "--tag", "v0.9.0", "--date", "2026-10-04"]
    assert main([*arguments, "--dry-run"]) == 0
    preview = capsys.readouterr().out
    assert (tmp_path / "CHANGELOG.md").read_bytes() == original
    assert not (tmp_path / "docs").exists()
    assert "## [0.9.0] - 2026-10-04" in preview
    assert "`Tds<f64, (), (), 3>`" in preview
    assert "let x: Vec<Option<f64>> = Vec::new();" in preview
    assert main(arguments) == 0
    assert (tmp_path / "CHANGELOG.md").read_text(encoding="utf-8") == preview
    assert "## [0.8.2] - 2026-09-15" in (tmp_path / "docs/archives/changelog/0.8.md").read_text(encoding="utf-8")
