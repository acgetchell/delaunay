"""Regression tests for validation-notebook witness checks and artifact rendering."""

import json
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import notebook_validation_rendering as rendering_module
from notebook_validation import CircumcircleWitness, ValidationCase, ValidationPoint, ValidationVisual
from notebook_validation_rendering import (
    EXPECTED_VALIDATION_FIGURE_NAMES,
    PNG_SIGNATURE,
    main,
    publish_validation_figure_set,
    render_validation_figure_set,
    save_figure_png,
    validate_case_visual_invariants,
    validate_validation_figure_set,
    validation_figure_set_mismatches,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(("triangle", "reason"), [((0, 0, 2), "distinct noncollinear"), ((0, 1, 2), "not strictly inside")])
def test_small_plot_residual_is_not_an_incircle_proof(triangle: tuple[int, ...], reason: str) -> None:
    case = visual_case(
        5,
        ((1.0, 0.0), (1.0 + 2**-40, 2**-20), (1.0 + 2**-40, -(2**-20)), (0.0, 0.0)),
        (triangle,),
        highlighted_simplices=frozenset({0}),
        invalid_points=frozenset({3}),
        circumcircle=CircumcircleWitness(center=(0.0, 0.0), radius=1.0),
    )
    with pytest.raises(ValueError, match=reason):
        validate_case_visual_invariants(case, 4)


def test_nearly_collinear_triangle_requires_its_own_circumcircle() -> None:
    epsilon = 2.0**-40
    case = visual_case(
        5,
        ((1.0, 0.0), (1.0 - epsilon, 2.0**-20), (1.0 - epsilon, -(2.0**-20)), (0.5, 0.0)),
        ((0, 1, 2), (2, 1, 3)),
        highlighted_simplices=frozenset({0}),
        invalid_points=frozenset({3}),
        circumcircle=CircumcircleWitness(center=(0.0, 0.0), radius=1.0),
    )
    with pytest.raises(ValueError, match="circumcenter"):
        validate_case_visual_invariants(case, 4)
    correct = CircumcircleWitness(center=((1 - epsilon) / 2, 0.0), radius=(1 + epsilon) / 2)
    validate_case_visual_invariants(replace(case, visual=replace(case.visual, circumcircle=correct)), 4)


def visual_case(  # noqa: PLR0913 - compact builder for varied witness fixtures
    level: int,
    points: tuple[tuple[float, float], ...],
    simplices: tuple[tuple[int, ...], ...],
    *,
    highlighted_simplices: frozenset[int] = frozenset(),
    invalid_points: frozenset[int] = frozenset(),
    isolated_points: frozenset[int] = frozenset(),
    duplicate_simplices: tuple[tuple[int, ...], ...] = (),
    circumcircle: CircumcircleWitness | None = None,
) -> ValidationCase:
    """Build one parsed validation case for independent witness tests."""
    visual = ValidationVisual(
        points=tuple(ValidationPoint(label=f"p{index}", coordinates=point) for index, point in enumerate(points)),
        simplices=simplices,
        highlighted_simplices=highlighted_simplices,
        highlighted_edges=(),
        invalid_points=invalid_points,
        isolated_points=isolated_points,
        duplicate_simplices=duplicate_simplices,
        circumcircle=circumcircle,
    )
    return ValidationCase(
        level=level,
        layer=f"Level {level}",
        title=f"case {level}",
        status="invalid",
        public_check="validate",
        public_reference="docs/construction_and_validation.md",
        input_summary="fixture",
        explanation="fixture",
        diagnostic="fixture",
        visual=visual,
    )


def valid_validation_cases() -> tuple[ValidationCase, ...]:
    """Return independently valid witness fixtures for all five levels."""
    return (
        visual_case(1, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), ((0, 1, 2),), invalid_points=frozenset({0})),
        visual_case(
            2,
            ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
            ((0, 1, 2), (2, 1, 0)),
            duplicate_simplices=((0, 1, 2),),
        ),
        visual_case(
            3,
            ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (2.0, 2.0)),
            ((0, 1, 2),),
            isolated_points=frozenset({3}),
        ),
        visual_case(
            4,
            ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)),
            ((0, 1, 2),),
            highlighted_simplices=frozenset({0}),
        ),
        visual_case(
            5,
            ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, 0.0)),
            ((0, 1, 2),),
            highlighted_simplices=frozenset({0}),
            invalid_points=frozenset({3}),
            circumcircle=CircumcircleWitness(center=(0.0, 0.0), radius=1.0),
        ),
    )


@pytest.mark.parametrize("case", valid_validation_cases())
def test_visual_witnesses_cover_all_validation_levels(case: ValidationCase) -> None:
    validate_case_visual_invariants(case, case.level - 1)


@pytest.mark.parametrize("triangle", [(0, 0, 2), (0, 1, 2)])
def test_level_four_requires_distinct_vertices(triangle: tuple[int, ...]) -> None:
    case = visual_case(4, ((0.0, 0.0), (0.0, 0.0), (1.0, 1.0)), (triangle,), highlighted_simplices=frozenset({0}))
    with pytest.raises(ValueError, match="three distinct vertices"):
        validate_case_visual_invariants(case, 3)


@pytest.mark.parametrize("radius", [1e-6, 1e6, 2.0**-40, 2.0**-600, 2.0**600])
def test_level_five_preserves_scaled_circumcircle_witness(radius: float, monkeypatch: pytest.MonkeyPatch) -> None:
    case = visual_case(
        5,
        ((radius, 0.0), (0.0, radius), (-radius, 0.0), (0.0, 0.0)),
        ((0, 1, 2),),
        highlighted_simplices=frozenset({0}),
        invalid_points=frozenset({3}),
        circumcircle=CircumcircleWitness(center=(0.0, 0.0), radius=radius),
    )
    validate_case_visual_invariants(case, 4)
    left, right, _, _ = rendering_module.axes_limits([(radius, 0.0)], ((0.0, 0.0), radius))
    assert 0.7 < 2 * radius / (right - left) < 0.8
    labeled, circle = rendering_module._display_chart(case.visual)
    assert circle is not None
    center, displayed_radius = circle
    assert displayed_radius > 0.0
    for _, point in labeled[:3]:
        assert math.dist(point, center) == pytest.approx(displayed_radius)
    assert labeled[3][1] == center

    backend, axis = MagicMock(), MagicMock()
    monkeypatch.setattr(rendering_module, "_plotting_backend", lambda: backend)
    rendering_module.draw_visual(axis, case, show_point_labels=True)
    left, right = axis.set_xlim.call_args.args
    bottom, top = axis.set_ylim.call_args.args
    for (label, point), call in zip(labeled, axis.text.call_args_list, strict=True):
        x, y, text = call.args
        assert text == label
        assert left < x < right
        assert bottom < y < top
        assert 0.005 < math.dist((x, y), point) / (right - left) < 0.05


@pytest.mark.parametrize(
    "points",
    [
        ((1e308, 0.0), (1e308, 1e-20), (1e308, 2e-20)),
        ((-1e308, 0.0), (0.0, 0.0), (1e308, 0.0)),
        ((0.0, 1.0), (1e-300, 1.0), (2e-300, 1.0)),
    ],
)
def test_display_chart_preserves_distinct_collinear_points(points: tuple[tuple[float, float], ...]) -> None:
    case = visual_case(4, points, ((0, 1, 2),), highlighted_simplices=frozenset({0}))
    validate_case_visual_invariants(case, 3)
    labeled, circle = rendering_module._display_chart(case.visual)
    displayed = [point for _, point in labeled]
    first, middle, last = displayed
    assert len(set(displayed)) == 3
    assert math.dist(first, middle) == pytest.approx(math.dist(middle, last))
    left, right, bottom, top = rendering_module.axes_limits(displayed, circle)
    assert all(map(math.isfinite, (left, right, bottom, top)))
    assert all(left < x < right and bottom < y < top for x, y in displayed)
    assert 0.7 < math.dist(first, last) / (right - left) < 0.8


@pytest.mark.parametrize("scale", [2.0**30, 2.0**-600])
@pytest.mark.parametrize("context", [False, True])
def test_chart_preserves_exact_oblique_collinearity(scale: float, *, context: bool) -> None:
    points = ((0.0, 0.0), (scale, 3 * scale), (3 * scale, 9 * scale))
    if context:
        points = ((0.0, scale * 2.0**-51), *points)
    triangle = (1, 2, 3) if context else (0, 1, 2)
    case = visual_case(4, points, (triangle,), highlighted_simplices=frozenset({0}))
    validate_case_visual_invariants(case, 3)
    labeled, _ = rendering_module._display_chart(case.visual)
    assert len({point for _, point in labeled}) == len(points)
    (ax, ay), (bx, by), (cx, cy) = [tuple(map(Fraction, labeled[i][1])) for i in triangle]
    assert bx != ax
    assert (cx - ax, cy - ay) == (3 * (bx - ax), 3 * (by - ay))
    assert by - ay == 3 * (bx - ax)


def test_chart_rejects_underflow_that_bends_a_degenerate_witness(monkeypatch: pytest.MonkeyPatch) -> None:
    points = ((0.0, 0.0), (1.0, 2.0**-1000), (2.0**600, 2.0**-400))
    case = visual_case(4, points, ((0, 1, 2),), highlighted_simplices=frozenset({0}))
    validate_case_visual_invariants(case, 3)
    backend, axis = MagicMock(), MagicMock()
    monkeypatch.setattr(rendering_module, "_plotting_backend", lambda: backend)
    with pytest.raises(ValueError, match=r"display chart.*collinearity"):
        rendering_module.draw_visual(axis, case)
    backend.polygon.assert_not_called()
    assert not axis.mock_calls


def test_limits_of_large_translated_witness_remain_finite() -> None:
    bounds = rendering_module.axes_limits([(1e308, 1e308), (1.02e308, 1.02e308)], None)
    assert all(map(math.isfinite, bounds))
    left, right, bottom, top = bounds
    assert left < 1e308
    assert right > 1.02e308
    assert bottom < 1e308
    assert top > 1.02e308


def test_distant_context_cannot_hide_the_level_five_witness(monkeypatch: pytest.MonkeyPatch) -> None:
    radius = 2.0**-600
    case = visual_case(
        5,
        ((radius, 0.0), (0.0, 2.0**600), (0.0, radius), (-radius, 0.0), (0.0, -radius / 2)),
        ((2, 0, 1), (0, 2, 3), (0, 3, 4), (3, 2, 1)),
        highlighted_simplices=frozenset({1}),
        invalid_points=frozenset({4}),
        circumcircle=CircumcircleWitness(center=(0.0, 0.0), radius=radius),
    )
    case = replace(case, visual=replace(case.visual, highlighted_edges=((0, 3),)))
    validate_case_visual_invariants(case, 4)
    backend, axis = MagicMock(), MagicMock()
    monkeypatch.setattr(rendering_module, "_plotting_backend", lambda: backend)
    rendering_module.draw_visual(axis, case, show_point_labels=True)
    assert backend.circle.call_args.args[:2] == ((0.0, 0.0), 1.0)
    triangles = [call.args[0] for call in backend.polygon.call_args_list]
    assert triangles == [[(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)], [(1.0, 0.0), (-1.0, 0.0), (0.0, -0.5)]]
    assert axis.plot.call_args.args == ([1.0, -1.0], [0.0, 0.0])
    assert [call.args[2] for call in axis.text.call_args_list] == ["p0", "p2", "p3", "p4"]
    assert axis.scatter.call_args.kwargs["marker"] == "x"
    assert "detail" in axis.set_title.call_args.args[0].lower()
    assert len(case.visual.points) == 5


def test_display_chart_rejects_a_collapsed_neighbor_even_with_distinct_points(monkeypatch: pytest.MonkeyPatch) -> None:
    radius = 2.0**600
    case = visual_case(
        5,
        ((radius, 0.0), (0.0, radius), (-radius, 0.0), (0.0, -(2.0**-600))),
        ((0, 1, 2), (0, 2, 3)),
        highlighted_simplices=frozenset({0}),
        invalid_points=frozenset({3}),
        circumcircle=CircumcircleWitness(center=(0.0, 0.0), radius=radius),
    )
    case = replace(case, visual=replace(case.visual, highlighted_edges=((0, 2),)))
    validate_case_visual_invariants(case, 4)
    backend, axis = MagicMock(), MagicMock()
    monkeypatch.setattr(rendering_module, "_plotting_backend", lambda: backend)
    with pytest.raises(ValueError, match=r"shared diagonal.*display chart"):
        rendering_module.draw_visual(axis, case)
    backend.polygon.assert_not_called()
    assert not axis.mock_calls


@pytest.mark.parametrize("with_neighbor", [False, True])
def test_display_chart_cannot_reverse_the_incircle_result(*, with_neighbor: bool) -> None:
    radius = 2.0**30
    offset = 9.0 * 2.0**-27
    # The three vertices define a circle spanning [-2 * radius, offset] on
    # the x-axis. Rounding their normalized x-coordinates shrinks this span.
    case = visual_case(
        5,
        ((0.0, 12.0), (0.0, -12.0), (offset, 0.0), (-1.5 * radius, 0.0)),
        ((0, 1, 2), (0, 1, 3)) if with_neighbor else ((0, 1, 2),),
        highlighted_simplices=frozenset({0}),
        invalid_points=frozenset({3}),
        circumcircle=CircumcircleWitness(center=(-radius, 0.0), radius=radius),
    )
    if with_neighbor:
        case = replace(case, visual=replace(case.visual, highlighted_edges=((0, 1),)))
    validate_case_visual_invariants(case, 4)
    with pytest.raises(ValueError, match=r"display chart.*not strictly inside the circumcircle"):
        rendering_module._display_chart(case.visual)


def test_level_five_highlight_requires_the_shared_diagonal() -> None:
    case = visual_case(
        5,
        ((0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (1.0, 2.0)),
        ((0, 1, 2), (0, 2, 3)),
        highlighted_simplices=frozenset({0}),
        invalid_points=frozenset({3}),
        circumcircle=CircumcircleWitness(center=(2.0, 1.0), radius=5.0**0.5),
    )
    validate_case_visual_invariants(replace(case, visual=replace(case.visual, highlighted_edges=((0, 2),))), 4)
    # Both alternative points are strictly inside the circumcircle, but the
    # second triangle overlaps the first or collapses onto the shared edge.
    for point in ((3.0, 1.0), (2.0, 1.0)):
        points = (*case.visual.points[:3], replace(case.visual.points[3], coordinates=point))
        invalid = replace(case.visual, points=points, highlighted_edges=((0, 2),))
        with pytest.raises(ValueError, match="shared diagonal"):
            validate_case_visual_invariants(replace(case, visual=invalid), 4)
    for edge in ((1, 3), (0, 0), (0, 1)):
        with pytest.raises(ValueError, match="shared diagonal"):
            validate_case_visual_invariants(replace(case, visual=replace(case.visual, highlighted_edges=(edge,))), 4)


@pytest.mark.parametrize("scale", [2.0**-30, 2.0**-600])
def test_degeneracy_witness_rejects_small_noncollinear_points(scale: float) -> None:
    """Positive represented determinants remain nonzero below area and underflow thresholds."""
    case = visual_case(4, ((0.0, 0.0), (scale, 0.0), (0.0, scale)), ((0, 1, 2),), highlighted_simplices=frozenset({0}))

    with pytest.raises(ValueError, match="vertices are not exactly collinear"):
        validate_case_visual_invariants(case, 3)


@pytest.mark.parametrize("scale", [1.0, 2.0**-30, 2.0**-600, 2.0**600])
def test_degeneracy_witness_accepts_exactly_collinear_transformed_points(scale: float) -> None:
    """Binary scaling and translation preserve a represented collinearity witness."""
    case = visual_case(
        4,
        ((scale, -scale), (2.0 * scale, scale), (3.0 * scale, 3.0 * scale)),
        ((0, 1, 2),),
        highlighted_simplices=frozenset({0}),
    )

    validate_case_visual_invariants(case, 3)


@pytest.mark.parametrize("coordinate", [float("inf"), float("-inf"), float("nan")])
def test_degeneracy_witness_rejects_nonfinite_coordinates(coordinate: float) -> None:
    """The exact oracle must retain finite-coordinate admission."""
    case = visual_case(4, ((0.0, 0.0), (1.0, 1.0), (coordinate, 2.0)), ((0, 1, 2),), highlighted_simplices=frozenset({0}))

    with pytest.raises(ValueError, match="coordinates must be finite"):
        validate_case_visual_invariants(case, 3)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (
            visual_case(1, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), ((0, 1, 2),)),
            "must mark the invalid point",
        ),
        (
            visual_case(
                2,
                ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                ((0, 1, 2),),
                duplicate_simplices=((0, 1, 2),),
            ),
            "does not duplicate an emitted simplex",
        ),
        (
            visual_case(3, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), ((0, 1, 2),)),
            r"cases\[2\] Level 3 must include an isolated point witness",
        ),
        (
            visual_case(
                3,
                ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                ((0, 1, 2),),
                isolated_points=frozenset({0}),
            ),
            "contains used point index",
        ),
        (
            visual_case(
                3,
                ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (2.0, 2.0), (3.0, 3.0)),
                ((0, 1, 2),),
                isolated_points=frozenset({3}),
            ),
            r"isolated points \[3\] do not match unused points \[3, 4\]",
        ),
        (
            visual_case(
                4,
                ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                ((0, 1, 2),),
                highlighted_simplices=frozenset({0}),
            ),
            "vertices are not exactly collinear",
        ),
        (
            # These non-collinear points produce inf - inf in the area calculation.
            visual_case(
                4,
                ((0.0, 0.0), (1e200, 1e200), (1e200, 2e200)),
                ((0, 1, 2),),
                highlighted_simplices=frozenset({0}),
            ),
            r"cases\[3\]\.visual\.simplices\[0\] vertices are not exactly collinear",
        ),
        (
            # This right triangle's area overflows to infinity.
            visual_case(
                4,
                ((0.0, 0.0), (1e200, 0.0), (0.0, 1e200)),
                ((0, 1, 2),),
                highlighted_simplices=frozenset({0}),
            ),
            r"cases\[3\]\.visual\.simplices\[0\] vertices are not exactly collinear",
        ),
        (
            visual_case(
                5,
                ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -2.0)),
                ((0, 1, 2),),
                highlighted_simplices=frozenset({0}),
                invalid_points=frozenset({3}),
                circumcircle=CircumcircleWitness(center=(0.0, 0.0), radius=1.0),
            ),
            "is not strictly inside the circumcircle",
        ),
    ],
)
def test_visual_witnesses_reject_false_evidence(case: ValidationCase, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_case_visual_invariants(case, case.level - 1)


@pytest.mark.parametrize(
    "case",
    [
        visual_case(
            4,
            ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)),
            ((0, 1, 2),),
            highlighted_simplices=frozenset({1}),
        ),
        visual_case(
            5,
            ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, 0.0)),
            ((0, 1, 2),),
            highlighted_simplices=frozenset({1}),
            invalid_points=frozenset({3}),
            circumcircle=CircumcircleWitness(center=(0.0, 0.0), radius=1.0),
        ),
    ],
)
def test_visual_witnesses_reject_out_of_range_highlighted_simplex(case: ValidationCase) -> None:
    with pytest.raises(IndexError, match=r"cases\[7\]\.visual\.simplices index 1 is outside 0\.\.0"):
        validate_case_visual_invariants(case, 7)


class FakeFigure:
    """Minimal figure seam for deterministic output-path tests."""

    def __init__(self) -> None:
        """Create an empty list of observed output paths."""
        self.saved_paths: list[Path] = []

    @staticmethod
    def get_facecolor() -> str:
        return "white"

    def savefig(self, path: Path, **_kwargs: Any) -> None:
        self.saved_paths.append(path)
        path.write_bytes(PNG_SIGNATURE + b"figure")


def test_save_figure_png_writes_only_requested_scratch_path(tmp_path: Path) -> None:
    figure = FakeFigure()
    scratch = tmp_path / "scratch" / "validation.png"

    save_figure_png(figure, scratch)

    assert figure.saved_paths == [scratch]
    assert scratch.read_bytes().startswith(PNG_SIGNATURE)
    assert set(tmp_path.rglob("validation.png")) == {scratch}


def write_validation_figure_set(directory: Path, marker: bytes, *, obsolete: bool = False) -> None:
    """Write one exact synthetic PNG set with optional obsolete owned output."""
    directory.mkdir(parents=True)
    for name in EXPECTED_VALIDATION_FIGURE_NAMES:
        (directory / name).write_bytes(PNG_SIGNATURE + marker + name.encode())
    if obsolete:
        (directory / "validation_model_failures.png").write_bytes(PNG_SIGNATURE + b"obsolete")


def directory_snapshot(directory: Path) -> dict[str, bytes]:
    """Return exact file bytes for publication rollback assertions."""
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def install_fake_validation_renderers(monkeypatch: pytest.MonkeyPatch, *, fail_level: int | None = None) -> None:
    """Install deterministic PNG serializers with one optional injected failure."""

    def render_hierarchy(path: Path) -> None:
        path.write_bytes(PNG_SIGNATURE + b"hierarchy")

    def render_case(case: ValidationCase, path: Path) -> None:
        if case.level == fail_level:
            raise OSError(f"injected serialization failure at Level {case.level}")
        path.write_bytes(PNG_SIGNATURE + f"level-{case.level}".encode())

    monkeypatch.setattr(rendering_module, "render_validation_hierarchy_figure", render_hierarchy)
    monkeypatch.setattr(rendering_module, "render_validation_case_figure", render_case)


def test_validation_figure_set_rejects_missing_or_non_png_output(tmp_path: Path) -> None:
    """Publication requires every canonical name and a real PNG signature."""
    staged = tmp_path / "staged"
    write_validation_figure_set(staged, b"new")
    (staged / EXPECTED_VALIDATION_FIGURE_NAMES[-1]).unlink()

    with pytest.raises(ValueError, match="missing="):
        validate_validation_figure_set(staged)

    (staged / EXPECTED_VALIDATION_FIGURE_NAMES[-1]).write_bytes(b"not-png")
    with pytest.raises(ValueError, match="is not a PNG"):
        validate_validation_figure_set(staged)


def test_validation_figure_set_mismatches_names_only_stale_canonical_files(tmp_path: Path) -> None:
    """The currentness check reports exact canonical names without mutating either set."""
    generated = tmp_path / "generated"
    tracked = tmp_path / "tracked"
    write_validation_figure_set(generated, b"current")
    write_validation_figure_set(tracked, b"current")
    stale_name = EXPECTED_VALIDATION_FIGURE_NAMES[2]
    (tracked / stale_name).write_bytes(PNG_SIGNATURE + b"stale")

    assert validation_figure_set_mismatches(generated, tracked) == (stale_name,)
    assert (tracked / stale_name).read_bytes() == PNG_SIGNATURE + b"stale"


def test_validation_figure_currentness_cli_fails_closed_with_refresh_guidance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A stale tracked set fails with the named refresh command."""
    generated = tmp_path / "generated"
    tracked = tmp_path / "tracked"
    write_validation_figure_set(generated, b"current")
    write_validation_figure_set(tracked, b"stale")

    assert main([str(generated), str(tracked)]) == 1
    captured = capsys.readouterr()
    assert "tracked validation figures are stale" in captured.err
    assert "just validation-doc-figures" in captured.err


def test_validation_figure_currentness_cli_accepts_matching_sets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A matching complete set succeeds without diagnostics on stderr."""
    generated = tmp_path / "generated"
    tracked = tmp_path / "tracked"
    write_validation_figure_set(generated, b"current")
    write_validation_figure_set(tracked, b"current")

    assert main([str(generated), str(tracked)]) == 0
    captured = capsys.readouterr()
    assert "match the canonical generated set" in captured.out
    assert captured.err == ""


def test_figure_lifetime_covers_all_drawing_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = MagicMock()
    monkeypatch.setattr(rendering_module, "_plotting_backend", lambda: backend)
    cases = valid_validation_cases()
    target = tmp_path / "figure.png"
    with pytest.raises(ValueError, match="Levels 1-5"):
        rendering_module.render_validation_case_figure(replace(cases[0], level=0), target)
    with pytest.raises(ValueError, match="Levels 1-4"):
        rendering_module.render_validation_layer_map(cases[-1], target)
    backend.pyplot.subplots.assert_not_called()
    figure, axis = MagicMock(), MagicMock()
    backend.pyplot.subplots.return_value = (figure, axis)
    axis.set_axis_off.side_effect = RuntimeError("drawing failure")
    with pytest.raises(RuntimeError, match="drawing failure"):
        rendering_module.render_validation_hierarchy_figure(target)
    backend.pyplot.close.assert_called_once_with(figure)
    backend.pyplot.close.reset_mock()
    axes = MagicMock()
    axes.flat = [axis]
    backend.pyplot.subplots.return_value = (figure, axes)
    axis.set_facecolor.side_effect = RuntimeError("layer drawing failure")
    with pytest.raises(RuntimeError, match="layer drawing failure"):
        rendering_module.render_validation_case_figure(cases[0], target)
    backend.pyplot.close.assert_called_once_with(figure)
    assert not target.exists()
    backend.pyplot.close.reset_mock()
    backend.pyplot.subplots.return_value = (figure, axis)
    monkeypatch.setattr(rendering_module, "draw_visual", MagicMock(side_effect=RuntimeError("drawing failure")))
    with pytest.raises(RuntimeError, match="drawing failure"):
        rendering_module.render_validation_case_figure(cases[-1], target)
    backend.pyplot.close.assert_called_once_with(figure)


def test_render_serialization_failure_preserves_previous_complete_sets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A staged render failure cannot change scratch or tracked publications."""
    scratch = tmp_path / "scratch"
    tracked = tmp_path / "tracked"
    write_validation_figure_set(scratch, b"old-scratch", obsolete=True)
    write_validation_figure_set(tracked, b"old-tracked", obsolete=True)
    scratch_before = directory_snapshot(scratch)
    tracked_before = directory_snapshot(tracked)
    install_fake_validation_renderers(monkeypatch, fail_level=3)

    with pytest.raises(OSError, match="serialization failure"):
        render_validation_figure_set(valid_validation_cases(), scratch, tracked_directory=tracked)

    assert directory_snapshot(scratch) == scratch_before
    assert directory_snapshot(tracked) == tracked_before


def test_successful_publication_replaces_complete_set_and_removes_obsolete_names(tmp_path: Path) -> None:
    """Obsolete owned names disappear only after the complete candidate swaps in."""
    staged = tmp_path / "staged"
    destination = tmp_path / "published"
    write_validation_figure_set(staged, b"new")
    write_validation_figure_set(destination, b"old", obsolete=True)

    published = publish_validation_figure_set(staged, destination)

    assert published == tuple(destination / name for name in EXPECTED_VALIDATION_FIGURE_NAMES)
    assert set(directory_snapshot(destination)) == set(EXPECTED_VALIDATION_FIGURE_NAMES)
    assert all(path.read_bytes().startswith(PNG_SIGNATURE + b"new") for path in published)


def test_render_validation_figure_set_publishes_exact_scratch_and_tracked_sets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The high-level workflow renders once and publishes two complete sets."""
    scratch = tmp_path / "scratch"
    tracked = tmp_path / "tracked"
    install_fake_validation_renderers(monkeypatch)

    rendered = render_validation_figure_set(valid_validation_cases(), scratch, tracked_directory=tracked)

    assert rendered == tuple(scratch / name for name in EXPECTED_VALIDATION_FIGURE_NAMES)
    validate_validation_figure_set(scratch)
    validate_validation_figure_set(tracked)
    for directory in (scratch, tracked):
        for level, name in enumerate(EXPECTED_VALIDATION_FIGURE_NAMES):
            assert (directory / name).read_bytes() == PNG_SIGNATURE + (f"level-{level}".encode() if level else b"hierarchy")


def test_render_rejects_missing_case_alias_ancestors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_validation_renderers(monkeypatch)
    for scratch, tracked in (("Figures", "figures/nested"), ("Figures/nested", "figures")):
        with pytest.raises(ValueError, match="disjoint"):
            render_validation_figure_set(valid_validation_cases(), tmp_path / scratch, tracked_directory=tmp_path / tracked)
        assert not list(tmp_path.iterdir())


def test_render_rejects_overlapping_directories_before_writing(tmp_path: Path) -> None:
    parent = tmp_path / "published"
    child = parent / "nested"
    write_validation_figure_set(parent, b"previous")
    before = directory_snapshot(parent)
    for scratch, tracked in ((child, parent), (parent, child), (parent, parent)):
        with pytest.raises(ValueError, match="disjoint"):
            render_validation_figure_set(valid_validation_cases(), scratch, tracked_directory=tracked)
        assert directory_snapshot(parent) == before


def test_validation_notebook_keeps_render_cell_as_orchestration() -> None:
    notebook = json.loads((REPO_ROOT / "notebooks" / "01_validation.ipynb").read_text(encoding="utf-8"))
    render_cell = next(cell for cell in notebook["cells"] if cell.get("id") == "render-validation-figures")
    source = "".join(render_cell["source"])

    assert len(source.splitlines()) <= 30
    assert "render_validation_figure_set" in source
    assert "tracked_directory=DOC_FIGURE_DIR" in source
    assert "render_validation_case_figure" not in source
    assert "def " not in source
