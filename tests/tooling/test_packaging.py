"""Tests for the installed Python utility package definition."""

import ast
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from typing import Any


def _add_local_import(
    imported: set[str],
    qualified_name: str,
    local_modules: set[str],
    package_name: str,
) -> None:
    """Add the top-level local module named by *qualified_name*."""
    candidate = qualified_name.removeprefix(f"{package_name}.").split(".", 1)[0]
    if candidate in local_modules:
        imported.add(candidate)


def _local_imports(source: Path, local_modules: set[str]) -> set[str]:
    """Return repository-local modules imported by *source*."""
    imported: set[str] = set()
    package_name = source.parent.name
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    for node in ast.walk(tree):
        module: str | None = None
        if isinstance(node, ast.ImportFrom):
            module = node.module
            if module == package_name:
                for alias in node.names:
                    _add_local_import(imported, alias.name, local_modules, package_name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                _add_local_import(imported, alias.name, local_modules, package_name)
        if module is not None:
            _add_local_import(imported, module, local_modules, package_name)
    return imported


def _build_support_wheel(repository: Path, tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Build a source distribution, then its wheel outside the copied source tree."""
    configuration = tomllib.loads((repository / "pyproject.toml").read_text(encoding="utf-8"))
    source = tmp_path / "source"
    module_path = Path(configuration["tool"]["setuptools"]["package-dir"][""])
    modules = source / module_path
    modules.mkdir(parents=True)
    for filename in ("LICENSE", "pyproject.toml", "uv.lock"):
        shutil.copy2(repository / filename, source / filename)
    shutil.copy2(repository / configuration["project"]["readme"], source / configuration["project"]["readme"])
    for module in configuration["tool"]["setuptools"]["py-modules"]:
        shutil.copy2(repository / module_path / f"{module}.py", modules / f"{module}.py")
    for resources in configuration["tool"]["setuptools"].get("data-files", {}).values():
        for resource in resources:
            destination = source / resource
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repository / resource, destination)

    uv = shutil.which("uv")
    assert uv is not None
    wheel_output = tmp_path / "dist"
    subprocess.run(  # noqa: S603 - executable is resolved; arguments are repository constants.
        [uv, "build", "--sdist", "--out-dir", str(wheel_output)],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    sources = list(wheel_output.glob("*.tar.gz"))
    assert len(sources) == 1
    subprocess.run(  # noqa: S603 - executable is resolved and input is the test-built source distribution.
        [uv, "build", "--wheel", str(sources[0]), "--out-dir", str(wheel_output)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    wheels = list(wheel_output.glob("*.whl"))
    assert len(wheels) == 1
    return wheels[0], configuration


def _venv_executable(venv: Path, name: str) -> Path:
    """Return a virtual-environment executable path on the current platform."""
    executable_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    suffix = ".exe" if os.name == "nt" else ""
    return executable_dir / f"{name}{suffix}"


def _assert_installed_modules_and_commands(
    consumer: Path,
    configuration: dict[str, Any],
    environment: dict[str, str],
) -> None:
    """Resolve modules and console commands only from the disposable installation."""
    venv = consumer / ".venv"
    import_check = subprocess.run(  # noqa: S603 - isolated interpreter imports the declared wheel modules.
        [
            str(_venv_executable(venv, "python")),
            "-I",
            "-c",
            (
                "import importlib, pathlib, sys; "
                "root = pathlib.Path(sys.prefix).resolve(); "
                "import tomllib; "
                "declarations = root / 'share/delaunay/tooling'; "
                "assert {path.name for path in declarations.glob('*.toml')} == {"
                "'measurement-release-signal.toml', 'measurement-topology.toml', "
                "'performance-publication.toml', 'performance-release.toml', 'performance-report.toml'}; "
                "measurement = tomllib.loads((declarations / 'measurement-release-signal.toml').read_text()); "
                "assert measurement['schema'] == 6 and measurement['suites'][0]['measurement']['harness-mode'] == 'common'; "
                "publication = tomllib.loads((declarations / 'performance-publication.toml').read_text()); "
                "assert 'formatter' not in publication; "
                "assert all(pathlib.Path(importlib.import_module(name).__file__).resolve().is_relative_to(root) for name in sys.argv[1:])"
            ),
            *configuration["tool"]["setuptools"]["py-modules"],
        ],
        cwd=consumer,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert import_check.returncode == 0, import_check.stdout + import_check.stderr
    for command in configuration["project"]["scripts"]:
        help_result = subprocess.run(  # noqa: S603 - command is a declared entry point in the isolated wheel installation.
            [str(_venv_executable(venv, command)), "--help"],
            cwd=consumer,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert help_result.returncode == 0, help_result.stdout + help_result.stderr
        assert "usage:" in help_result.stdout.lower()


def test_local_imports_follows_package_level_imports(tmp_path: Path) -> None:
    """Package-level from-imports contribute their imported local modules."""
    package = tmp_path / "scripts"
    package.mkdir()
    source = package / "entry_point.py"
    source.write_text("from scripts import archive_changelog, external_module\n", encoding="utf-8")

    assert _local_imports(source, {"archive_changelog"}) == {"archive_changelog"}


def test_console_entry_point_import_closure_is_packaged() -> None:
    """Every local module reachable from a console entry point ships in the wheel."""
    repository = Path(__file__).parents[2]
    configuration = tomllib.loads((repository / "pyproject.toml").read_text(encoding="utf-8"))
    scripts_dir = repository / configuration["tool"]["setuptools"]["package-dir"][""]
    packaged_modules = set(configuration["tool"]["setuptools"]["py-modules"])
    entry_modules = {target.partition(":")[0] for target in configuration["project"]["scripts"].values()}
    local_modules = {path.stem for path in scripts_dir.glob("*.py")}

    pending = list(entry_modules)
    reachable: set[str] = set()
    while pending:
        module = pending.pop()
        if module in reachable:
            continue
        reachable.add(module)
        pending.extend(_local_imports(scripts_dir / f"{module}.py", local_modules) - reachable)

    assert reachable <= packaged_modules


@pytest.fixture(scope="module")
def support_wheel(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Build once, keeping each installation and consumer environment independent."""
    return _build_support_wheel(Path(__file__).parents[2], tmp_path_factory.mktemp("support-wheel"))


def test_support_package_uses_its_own_readme(support_wheel: tuple[Path, dict[str, Any]]) -> None:
    """Built Python metadata describes the support tools, not the Rust crate."""
    wheel_path, configuration = support_wheel

    assert configuration["project"]["readme"] == "tooling/python/README.md"
    with zipfile.ZipFile(wheel_path) as wheel:
        metadata_paths = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
        assert len(metadata_paths) == 1
        metadata = wheel.read(metadata_paths[0]).decode("utf-8").replace("\r\n", "\n")

    _headers, separator, description = metadata.partition("\n\n")
    assert separator
    assert description.startswith("# Python tooling\n")


def test_installed_package_without_extras_supports_imports_and_commands(tmp_path: Path, support_wheel: tuple[Path, dict[str, Any]]) -> None:
    """The sdist-built wheel works with only its declared base dependencies."""
    wheel_path, configuration = support_wheel
    assert "benchmark_history" in configuration["tool"]["setuptools"]["py-modules"]
    uv = shutil.which("uv")
    assert uv is not None
    consumer = tmp_path / "minimal-consumer"
    consumer.mkdir()
    venv = consumer / ".venv"
    subprocess.run(  # noqa: S603 - resolved executable creates a disposable environment with no inherited packages.
        [uv, "venv", "--python", sys.executable, str(venv)],
        cwd=consumer,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    subprocess.run(  # noqa: S603 - resolved executable installs only the test-built wheel and its base requirements.
        [uv, "pip", "install", "--python", str(_venv_executable(venv, "python")), str(wheel_path)],
        cwd=consumer,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    _assert_installed_modules_and_commands(consumer, configuration, environment)


def test_installed_notebook_extra_supports_default_lint_and_execute_modes(tmp_path: Path, support_wheel: tuple[Path, dict[str, Any]]) -> None:
    """The built wheel's notebook extra installs every advertised command mode."""
    repository = Path(__file__).parents[2]
    wheel_path, configuration = support_wheel
    assert set(configuration["project"]["optional-dependencies"]["notebooks"]) == {
        "research-repo-tools[notebooks,python-tools]==0.3.7",
    }
    with zipfile.ZipFile(wheel_path) as wheel:
        metadata_path = next(name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
        metadata = wheel.read(metadata_path).decode("utf-8").replace("\r\n", "\n")
    assert "Provides-Extra: notebooks\n" in metadata
    for requirement in configuration["project"]["optional-dependencies"]["notebooks"]:
        assert f'Requires-Dist: {requirement}; extra == "notebooks"\n' in metadata

    uv = shutil.which("uv")
    assert uv is not None
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    (consumer / ".python-version").write_bytes((repository / ".python-version").read_bytes())
    (consumer / "pyproject.toml").write_text(
        '[project]\nname = "wheel-consumer"\nversion = "0.0.0"\nrequires-python = ">=3.15"\n'
        f"dependencies = [{json.dumps(f'delaunay-scripts[notebooks] @ {wheel_path.as_uri()}')}]\n"
        "[dependency-groups]\nnotebooks = []\n"
        '[tool.research-repo-tools.notebooks]\ngroup = "notebooks"\n'
        f"[tool.uv]\nrequired-version = {json.dumps(configuration['tool']['uv']['required-version'])}\n",
        encoding="utf-8",
    )
    venv = consumer / ".venv"
    environment = os.environ.copy()
    environment["UV_PROJECT_ENVIRONMENT"] = str(venv)
    environment.pop("VIRTUAL_ENV", None)
    environment.pop("PYTHONPATH", None)
    subprocess.run(  # noqa: S603 - resolved executable installs a test-built wheel in a disposable project.
        [uv, "sync", "--python", sys.executable],
        env=environment,
        cwd=consumer,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    notebook = consumer / "notebooks" / "smoke.ipynb"
    notebook.parent.mkdir()
    notebook.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "id": "installed-smoke",
                        "metadata": {},
                        "outputs": [],
                        "source": "value: int = 1\nprint(value)",
                    },
                ],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "nbformat": 4,
                "nbformat_minor": 5,
            },
        ),
        encoding="utf-8",
    )
    shared_cli = _venv_executable(venv, "research-repo-tools")
    environment["PATH"] = f"{shared_cli.parent}{os.pathsep}{environment.get('PATH', '')}"

    _assert_installed_modules_and_commands(consumer, configuration, environment)

    lint = subprocess.run(  # noqa: S603 - executable and inputs come from the isolated test installation.
        [str(shared_cli), "--root", str(consumer), "notebooks", "lint", str(notebook)],
        cwd=consumer,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    execute = subprocess.run(  # noqa: S603 - executable and inputs come from the isolated test installation.
        [str(shared_cli), "--root", str(consumer), "notebooks", "execute", str(notebook), "--timeout", "30"],
        cwd=consumer,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert lint.returncode == 0, lint.stderr
    # The inherited Ruff pin reports its provisional Python 3.15 support.
    ruff_notice = (
        f"INFO {notebook}: ruff check: warning: Support for Python 3.15 is under development and may be unstable. Enable `preview` to remove this warning.\n"
    )
    assert lint.stderr in ("", ruff_notice), lint.stderr
    assert "OK linted" in lint.stdout
    assert execute.returncode == 0, execute.stderr
    assert "Traceback" not in execute.stderr
    assert "OK executed" in execute.stdout
    report = json.loads((consumer / "target/notebooks/notebooks/smoke.report.json").read_bytes())
    assert report["status"] == "passed"
    assert (consumer / "target/notebooks/notebooks/smoke.ipynb").is_file()
    assert json.loads(notebook.read_bytes())["cells"][0]["outputs"] == []
