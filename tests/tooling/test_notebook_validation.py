"""Regression tests for validation-notebook artifact parsing."""

import json
from typing import TYPE_CHECKING, Any

import pytest

from notebook_validation import load_validation_demo

if TYPE_CHECKING:
    from pathlib import Path


def test_rejects_duplicate_status_before_validation(tmp_path: Path) -> None:
    path = tmp_path / "demo.json"
    path.write_text('{"cases":[{"status":"passed","status":"failed_as_expected"}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON field 'status'"):
        load_validation_demo(path)


def validation_case(level: int) -> dict[str, Any]:
    """Return one minimal valid case for parser tests."""
    return {
        "level": level,
        "layer": f"Level {level}",
        "title": f"case {level}",
        "status": "passed" if level == 0 else "failed_as_expected",
        "public_check": "validate",
        "public_reference": "docs/construction_and_validation.md",
        "input_summary": "fixture",
        "explanation": "fixture",
        "diagnostic": "fixture",
        "visual": {
            "points": [
                {"label": "a", "coordinates": [0.0, 0.0]},
                {"label": "b", "coordinates": [1.0, 0.0]},
                {"label": "c", "coordinates": [0.0, 1.0]},
            ],
            "simplices": [[0, 1, 2]],
            "highlighted_simplices": [0],
            "highlighted_edges": [[0, 1]],
            "invalid_points": [],
            "isolated_points": [],
            "duplicate_simplices": [],
            "circumcircle": None,
        },
    }


def write_artifact(path: Path) -> None:
    """Write a complete validation-demo transport fixture."""
    artifact = {
        "schema": "delaunay.validation_demo",
        "schema_version": 1,
        "dimension": 2,
        "valid_baseline": validation_case(0),
        "cases": [validation_case(level) for level in range(1, 6)],
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")


@pytest.mark.parametrize("baseline", [True, False])
def test_swapped_case_outcomes_are_rejected(tmp_path: Path, *, baseline: bool) -> None:
    path = tmp_path / "validation.json"
    write_artifact(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    if baseline:
        artifact["valid_baseline"]["status"] = "failed_as_expected"
    else:
        artifact["cases"][0]["status"] = "passed"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(ValueError, match="status must be"):
        load_validation_demo(path)


def test_load_validation_demo_returns_proof_bearing_records(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    write_artifact(path)

    baseline, cases = load_validation_demo(path)

    assert baseline.level == 0
    assert baseline.visual.simplices == ((0, 1, 2),)
    assert [case.level for case in cases] == [1, 2, 3, 4, 5]


def test_load_validation_demo_rejects_out_of_range_visual_index(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    write_artifact(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["cases"][0]["visual"]["simplices"] = [[0, 1, 99]]
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(IndexError, match="outside"):
        load_validation_demo(path)


def test_load_validation_demo_reports_duplicate_simplex_index_context(tmp_path: Path) -> None:
    path = tmp_path / "validation.json"
    write_artifact(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["cases"][0]["visual"]["duplicate_simplices"] = [[0, 1, 99]]
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(IndexError, match=r"cases\[0\]\.visual\.duplicate_simplices\[0\]\[2\]"):
        load_validation_demo(path)


@pytest.mark.parametrize("schema_version", [True, 1.0, "1"])
def test_load_validation_demo_rejects_non_integer_schema_version(tmp_path: Path, schema_version: object) -> None:
    """Schema versions must use exact JSON integer tokens."""
    path = tmp_path / "validation.json"
    write_artifact(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["schema_version"] = schema_version
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(TypeError, match="schema_version must be an integer"):
        load_validation_demo(path)
