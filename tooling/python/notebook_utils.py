"""Typed boundary helpers shared by the repository's tutorial notebooks."""

import json
import math
import os
import shutil
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from research_repo_tools.files import replace_many

if TYPE_CHECKING:
    from collections.abc import Callable


def read_notebook_json(path: Path) -> object:
    """Reject ambiguous fields at every depth without imposing release-bundle size limits."""

    def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field {key!r} in {path}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise ValueError(f"JSON artifact contains non-finite value {value}")

    with path.open(encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=unique_fields, parse_constant=reject_constant)


def finite_number(value: object, context: str) -> float:
    """Convert a JSON number and retain the field path on overflow."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{context} must be a finite JSON number, got {value!r}")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{context} exceeds the finite float range") from error
    if not math.isfinite(number):
        raise ValueError(f"{context} must be finite, got {number!r}")
    return number


def find_repo_root(start: Path) -> Path:
    """Return the nearest parent containing the repository marker files."""
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "pyproject.toml").is_file():
            return candidate
    msg = "run this notebook from inside the delaunay repository"
    raise RuntimeError(msg)


def positive_int_env(name: str, default: int) -> int:
    """Parse a positive integer environment override."""
    raw_value = os.environ.get(name)
    try:
        value = default if raw_value is None else int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer, got {raw_value!r}") from error
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def bounded_int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    """Parse an integer environment override inside an inclusive range."""
    raw_value = os.environ.get(name)
    if raw_value is None:
        value = default
    else:
        try:
            value = int(raw_value)
        except ValueError as error:
            raise ValueError(f"{name} must be an integer, got {raw_value!r}") from error
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}], got {value}")
    return value


def uint64_env(name: str, default: int) -> int:
    """Parse an unsigned 64-bit integer environment override."""
    return bounded_int_env(name, default, minimum=0, maximum=2**64 - 1)


def nonnegative_float_env(name: str, default: float) -> float:
    """Parse a finite non-negative floating-point environment override."""
    raw_value = os.environ.get(name)
    try:
        value = default if raw_value is None else float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a finite non-negative float, got {raw_value!r}") from error
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}")
    return value


def unit_interval_float_env(name: str, default: float) -> float:
    """Parse a finite float in the inclusive range [0, 1], including the default."""
    raw_value = os.environ.get(name)
    try:
        value = default if raw_value is None else float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a finite float in [0, 1], got {raw_value!r}") from error
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value}")
    return value


def string_choice_env(name: str, default: str, choices: set[str]) -> str:
    """Parse a lower-case environment choice from a finite set."""
    value = os.environ.get(name, default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}, got {value!r}")
    return value


def bool_env(name: str, *, default: bool) -> bool:
    """Parse an explicit boolean environment override."""
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    value = raw_value.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {raw_value!r}")


def _tracked_figure_target_from_env[MissingTrackedTarget](
    name: str,
    root: Path,
    expected_relative: Path,
    absent: MissingTrackedTarget,
) -> Path | MissingTrackedTarget:
    """Validate an optional exact repo-relative tracked-figure target."""
    configured = os.environ.get(name)
    if configured is None:
        return absent
    if not configured.strip():
        raise ValueError(f"{name} must not be empty")
    path = Path(configured)
    expected = root.resolve() / expected_relative
    if path != expected_relative or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be the repo-relative path {expected_relative.as_posix()!r}")
    target = root.resolve()
    for component in expected_relative.parts:
        target /= component
        if target.is_symlink() or target.is_junction():
            raise ValueError(f"{name} must not traverse a symlink or junction: {target}")
    return expected


def publish_hero_png(path: Path, render: Callable[[BytesIO], None]) -> None:
    """Finish rendering in memory before replacing the last successful hero."""
    with BytesIO() as buffer:
        render(buffer)
        payload = buffer.getvalue()
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        msg = "spherical hero renderer did not produce a PNG"
        raise ValueError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_many({path: payload})


def tracked_figure_path_from_env(name: str, root: Path, default: Path, expected_relative: Path) -> Path:
    """Return scratch output unless the exact tracked repository path is enabled."""
    return _tracked_figure_target_from_env(name, root, expected_relative, default)


def tracked_figure_dir_from_env(name: str, root: Path, expected_relative: Path) -> Path | None:
    """Return an exact tracked figure directory only when explicitly enabled."""
    return _tracked_figure_target_from_env(name, root, expected_relative, None)


def delaunay_command_prefix(root: Path, *, require_built_binary: bool = False) -> list[str]:
    """Return the configured, built, or Cargo-backed local CLI prefix."""
    configured = os.environ.get("DELAUNAY_BINARY")
    if configured is not None:
        if not configured.strip():
            message = "DELAUNAY_BINARY must not be empty"
            raise ValueError(message)
        binary = Path(configured).expanduser()
        binary = binary if binary.is_absolute() else root / binary
        if not binary.is_file():
            raise FileNotFoundError(f"DELAUNAY_BINARY does not point to a file: {binary}")
        return [str(binary)]

    binary_name = "delaunay.exe" if os.name == "nt" else "delaunay"
    local_binary = root / "target" / "perf" / binary_name
    if local_binary.is_file():
        return [str(local_binary)]
    if require_built_binary:
        raise FileNotFoundError(f"build the notebook CLI first: {local_binary}")

    cargo = shutil.which("cargo")
    if cargo is None:
        message = "cargo executable was not found on PATH; set DELAUNAY_BINARY to a built binary"
        raise RuntimeError(message)
    return [cargo, "run", "--locked", "--profile", "perf", "--features", "cli", "--bin", "delaunay", "--"]
