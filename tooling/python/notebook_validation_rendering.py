"""Render and independently validate validation-demo notebook figures."""

import argparse
import math
import shutil
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from research_repo_tools.files import publish_directory

if TYPE_CHECKING:
    from collections.abc import Sequence

    from notebook_validation import CircumcircleWitness, Point2, ValidationCase, ValidationVisual

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
VALIDATION_FIGURE_SLUGS = {
    1: "element_validity",
    2: "combinatorial_consistency",
    3: "intrinsic_pl_topology",
    4: "valid_realization",
    5: "geometric_predicates",
}
VALIDATION_HIERARCHY_FIGURE_NAME = "validation_hierarchy.png"
EXPECTED_VALIDATION_FIGURE_NAMES = (
    VALIDATION_HIERARCHY_FIGURE_NAME,
    *(f"validation_level_{level}_{slug}.png" for level, slug in VALIDATION_FIGURE_SLUGS.items()),
)


@dataclass(frozen=True, slots=True)
class _PlottingBackend:
    """Lazily imported Matplotlib objects for notebook-only rendering."""

    pyplot: Any
    circle: Any
    polygon: Any
    rectangle: Any


@cache
def _plotting_backend() -> _PlottingBackend:
    """Import Matplotlib only when a caller renders a figure."""
    from matplotlib import pyplot as plt  # noqa: PLC0415 - optional notebook dependency
    from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: PLC0415 - optional notebook dependency

    return _PlottingBackend(pyplot=plt, circle=Circle, polygon=Polygon, rectangle=Rectangle)


def save_figure_png(
    figure: Any,
    png_path: Path,
    *,
    dpi: int = 180,
) -> None:
    """Serialize one notebook figure to a scratch PNG path."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(png_path, dpi=dpi, facecolor=figure.get_facecolor())


def validation_level_figure_name(case: ValidationCase) -> str:
    """Return the canonical PNG name for one validation level."""
    try:
        slug = VALIDATION_FIGURE_SLUGS[case.level]
    except KeyError as error:
        raise ValueError(f"unsupported validation level for documentation figure: {case.level}") from error
    return f"validation_level_{case.level}_{slug}.png"


def validate_validation_figure_set(directory: Path) -> tuple[Path, ...]:
    """Validate an exact, complete six-PNG validation figure directory."""
    if directory.is_symlink() or directory.is_junction():
        raise ValueError(f"validation figure directory must not be linked: {directory}")
    expected_names = set(EXPECTED_VALIDATION_FIGURE_NAMES)
    actual_names = {path.name for path in directory.iterdir()}
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        unexpected = sorted(actual_names - expected_names)
        raise ValueError(f"validation figure set is incomplete: missing={missing}, unexpected={unexpected}")
    for name in EXPECTED_VALIDATION_FIGURE_NAMES:
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"validation figure is not a regular file: {path}")
        with path.open("rb") as file:
            signature = file.read(len(PNG_SIGNATURE))
        if signature != PNG_SIGNATURE:
            raise ValueError(f"validation figure is not a PNG file: {path}")
    return tuple(directory / name for name in EXPECTED_VALIDATION_FIGURE_NAMES)


def validation_figure_set_mismatches(generated_directory: Path, tracked_directory: Path) -> tuple[str, ...]:
    """Return canonical figure names whose generated and tracked bytes differ."""
    generated_paths = validate_validation_figure_set(generated_directory)
    tracked_paths = validate_validation_figure_set(tracked_directory)
    return tuple(generated.name for generated, tracked in zip(generated_paths, tracked_paths, strict=True) if generated.read_bytes() != tracked.read_bytes())


def main(argv: Sequence[str] | None = None) -> int:
    """Check that a generated validation figure set matches tracked artifacts."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("generated_directory", type=Path)
    parser.add_argument("tracked_directory", type=Path)
    args = parser.parse_args(argv)

    try:
        mismatches = validation_figure_set_mismatches(args.generated_directory, args.tracked_directory)
    except (OSError, ValueError) as error:
        print(f"ERROR: unable to compare validation figures: {error}", file=sys.stderr)
        return 1
    if mismatches:
        print(f"ERROR: tracked validation figures are stale: {', '.join(mismatches)}", file=sys.stderr)
        print("Run 'just validation-doc-figures' and commit the regenerated PNG files.", file=sys.stderr)
        return 1
    print("OK tracked validation figures match the canonical generated set")
    return 0


def publish_validation_figure_set(staged_directory: Path, destination: Path) -> tuple[Path, ...]:
    """Transactionally replace a complete validation figure directory."""
    staged_paths = validate_validation_figure_set(staged_directory)
    with publish_directory(destination) as candidate:
        for source in staged_paths:
            shutil.copyfile(source, candidate / source.name)
        validate_validation_figure_set(candidate)
    return tuple(destination / name for name in EXPECTED_VALIDATION_FIGURE_NAMES)


def visual_points(visual: ValidationVisual) -> list[tuple[str, Point2]]:
    """Return labeled 2D points from parsed visual metadata."""
    return [(point.label, point.coordinates) for point in visual.points]


def visual_simplices(visual: ValidationVisual) -> list[tuple[int, ...]]:
    """Return parsed 2D visual simplices as a mutable drawing sequence."""
    return list(visual.simplices)


def visual_circle(visual: ValidationVisual) -> tuple[Point2, float] | None:
    """Return the parsed circumcircle witness in Matplotlib-friendly form."""
    if visual.circumcircle is None:
        return None
    return (visual.circumcircle.center, visual.circumcircle.radius)


def point_by_index(points: list[Point2], index: int, context: str) -> Point2:
    """Return a point by visual index with contextual bounds checking."""
    if index < 0 or index >= len(points):
        raise IndexError(f"{context} index {index} is outside 0..{len(points) - 1}")
    return points[index]


def simplex_by_index(simplices: list[tuple[int, ...]], index: int, context: str) -> tuple[int, ...]:
    """Return a simplex by visual index with contextual bounds checking."""
    if index < 0 or index >= len(simplices):
        raise IndexError(f"{context} index {index} is outside 0..{len(simplices) - 1}")
    return simplices[index]


def simplex_points(points: list[Point2], simplex: tuple[int, ...], context: str) -> list[Point2]:
    """Return the three points for a 2D simplex visual."""
    if len(simplex) != 3:
        raise ValueError(f"{context} must contain exactly three point indices")
    return [point_by_index(points, point_index, f"{context}[{offset}]") for offset, point_index in enumerate(simplex)]


VISUAL_CIRCLE_TOLERANCE = 1.0e-9


@dataclass(frozen=True, slots=True)
class VisualWitness:
    """Parsed visual metadata used for independent case invariant checks."""

    circumcircle: CircumcircleWitness | None
    points: list[Point2]
    simplices: list[tuple[int, ...]]
    highlighted_simplices: frozenset[int]
    invalid_points: frozenset[int]
    isolated_points: frozenset[int]
    duplicate_simplices: list[tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class ValidationHierarchyLayer:
    """One row in the validation hierarchy overview diagram."""

    level: int
    name: str
    proof_owner: str
    scope: tuple[str, ...]
    questions: tuple[str, ...]
    color: str


def canonical_simplex(simplex: tuple[int, ...]) -> tuple[int, ...]:
    """Return the orientation-independent simplex vertex set."""
    return tuple(sorted(simplex))


def simplex_multiplicities(simplices: list[tuple[int, ...]]) -> dict[tuple[int, ...], int]:
    """Count simplices by their abstract vertex set."""
    counts: dict[tuple[int, ...], int] = {}
    for simplex in simplices:
        key = canonical_simplex(simplex)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _signed_double_area(points: list[Point2], simplex: tuple[int, ...], context: str) -> Fraction:
    """Compute twice the oriented area over the finite represented coordinates."""
    vertices = simplex_points(points, simplex, context)
    if not all(math.isfinite(coordinate) for point in vertices for coordinate in point):
        raise ValueError(f"{context} coordinates must be finite")
    a, b, c = [(Fraction(x), Fraction(y)) for x, y in vertices]
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def triangle_is_collinear(points: list[Point2], simplex: tuple[int, ...], context: str) -> bool:
    """Prove collinearity exactly over the finite represented coordinates."""
    return _signed_double_area(points, simplex, context) == 0


def point_distance(left: Point2, right: Point2) -> float:
    """Return Euclidean distance between two rendered points."""
    return math.hypot(left[0] - right[0], left[1] - right[1])


def circle_tolerance(radius: float) -> float:
    """Return the scale-aware tolerance for rendered circumcircle witnesses."""
    return VISUAL_CIRCLE_TOLERANCE * radius


def validate_duplicate_simplex_witness(case_index: int, level: int, witness: VisualWitness) -> None:
    """Verify that duplicate-simplex visual witnesses are real duplicates."""
    if level == 2 and not witness.duplicate_simplices:
        raise ValueError(f"cases[{case_index}] Level 2 must include a duplicate simplex witness")
    counts = simplex_multiplicities(witness.simplices)
    for duplicate_index, duplicate in enumerate(witness.duplicate_simplices):
        multiplicity = counts.get(canonical_simplex(duplicate), 0)
        if multiplicity < 2:
            raise ValueError(f"cases[{case_index}].visual.duplicate_simplices[{duplicate_index}] does not duplicate an emitted simplex")


def validate_isolated_point_witness(case_index: int, level: int, witness: VisualWitness) -> None:
    """Require Level 3 isolated points and verify they are unused by every simplex."""
    if level == 3 and not witness.isolated_points:
        raise ValueError(f"cases[{case_index}] Level 3 must include an isolated point witness")
    used_points = {point_index for simplex in witness.simplices for point_index in simplex}
    for point_index in sorted(witness.isolated_points):
        if point_index in used_points:
            raise ValueError(f"cases[{case_index}].visual.isolated_points contains used point index {point_index}")
    if level == 3:
        unused_points = set(range(len(witness.points))) - used_points
        if witness.isolated_points != unused_points:
            message = f"cases[{case_index}] Level 3 isolated points {sorted(witness.isolated_points)} do not match unused points {sorted(unused_points)}"
            raise ValueError(message)


def validate_degenerate_simplex_witness(case_index: int, level: int, witness: VisualWitness) -> None:
    """Verify that Level 4 highlighted simplices are geometrically degenerate."""
    if level != 4:
        return
    if not witness.highlighted_simplices:
        raise ValueError(f"cases[{case_index}] Level 4 must highlight a degenerate simplex")
    for simplex_index in sorted(witness.highlighted_simplices):
        simplices_context = f"cases[{case_index}].visual.simplices"
        simplex = simplex_by_index(witness.simplices, simplex_index, simplices_context)
        context = f"{simplices_context}[{simplex_index}]"
        if len(set(simplex)) != 3 or len(set(simplex_points(witness.points, simplex, context))) != 3:
            raise ValueError(f"{context} requires three distinct vertices")
        if not triangle_is_collinear(witness.points, simplex, context):
            raise ValueError(f"{context} vertices are not exactly collinear")


def _inside_triangle_circle(vertices: list[Point2], point: Point2) -> bool:
    """Use the oriented incircle determinant over the exact represented floats."""
    px, py = map(Fraction, point)
    (ax, ay), (bx, by), (cx, cy) = [(Fraction(x) - px, Fraction(y) - py) for x, y in vertices]
    orientation = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    determinant = (ax * ax + ay * ay) * (bx * cy - by * cx) + (bx * bx + by * by) * (cx * ay - cy * ax) + (cx * cx + cy * cy) * (ax * by - ay * bx)
    return orientation * determinant > 0


def _check_circumcenter(vertices: list[Point2], center: Point2, radius: float, context: str) -> None:
    """Solve the two perpendicular bisectors exactly for a noncollinear triangle."""
    (ax, ay), (bx, by), (cx, cy) = [(Fraction(x), Fraction(y)) for x, y in vertices]
    ux, uy, vx, vy = bx - ax, by - ay, cx - ax, cy - ay
    denominator = 2 * (ux * vy - uy * vx)
    u2, v2 = ux * ux + uy * uy, vx * vx + vy * vy
    dx = (u2 * vy - v2 * uy) / denominator
    dy = (v2 * ux - u2 * vx) / denominator
    # Radial residuals alone can be tiny for many circles through a short arc.
    r = Fraction(radius)
    tolerance = Fraction(VISUAL_CIRCLE_TOLERANCE) * r
    if (ax + dx - Fraction(center[0])) ** 2 + (ay + dy - Fraction(center[1])) ** 2 > tolerance**2:
        raise ValueError(f"{context} circumcenter disagrees with the plotted center")
    if not (r - tolerance) ** 2 <= dx * dx + dy * dy <= (r + tolerance) ** 2:
        raise ValueError(f"{context} circumradius disagrees with the plotted radius")


def _validate_circle_geometry(source: str, witness: VisualWitness, center: Point2, radius: float) -> None:
    """Check the plotted circle and independently certify every strict violation."""
    tolerance = circle_tolerance(radius)
    for simplex_index in sorted(witness.highlighted_simplices):
        simplices_context = f"{source}.visual.simplices"
        simplex = simplex_by_index(witness.simplices, simplex_index, simplices_context)
        context = f"{simplices_context}[{simplex_index}]"
        if len(set(simplex)) != 3 or triangle_is_collinear(witness.points, simplex, context):
            raise ValueError(f"{context} requires three distinct noncollinear vertices")
        for vertex_index in simplex:
            vertex = point_by_index(witness.points, vertex_index, context)
            residual = abs(point_distance(vertex, center) - radius)
            if residual > tolerance:
                raise ValueError(f"{source} simplex vertex {vertex_index} has circumcircle residual {residual}, tolerance {tolerance}")
        vertices = list(simplex_points(witness.points, simplex, context))
        for index in sorted(witness.invalid_points):
            point = point_by_index(witness.points, index, f"{source}.visual.invalid_points")
            if not _inside_triangle_circle(vertices, point):
                raise ValueError(f"{source} invalid point {index} is not strictly inside the circumcircle of {context}")
        _check_circumcenter(vertices, center, radius, context)
    for point_index in sorted(witness.invalid_points):
        point = point_by_index(witness.points, point_index, f"{source}.visual.invalid_points")
        distance = point_distance(point, center)
        if distance >= radius - tolerance:
            message = f"{source} invalid point {point_index} is not strictly inside the circumcircle: distance {distance}, radius {radius}"
            raise ValueError(message)


def validate_circumcircle_witness(case_index: int, level: int, witness: VisualWitness) -> None:
    """Verify that Level 5 circumcircle metadata witnesses a Delaunay violation."""
    if level != 5:
        return
    circle = witness.circumcircle
    if circle is None:
        raise ValueError(f"cases[{case_index}] Level 5 must include a circumcircle witness")
    if not witness.highlighted_simplices:
        raise ValueError(f"cases[{case_index}] Level 5 must highlight a circumcircle-defining simplex")
    if not witness.invalid_points:
        raise ValueError(f"cases[{case_index}] Level 5 must mark an interior invalid point")
    _validate_circle_geometry(f"cases[{case_index}]", witness, circle.center, circle.radius)


def _is_shared_diagonal(witness: VisualWitness, left: int, right: int, context: str) -> bool:
    """Require opposite sides of the same edge, independent of triangle winding."""
    if left == right:
        return False
    edge = {left, right}
    sides: dict[int, Fraction] = {}
    for index, triangle in enumerate(witness.simplices):
        if len(triangle) == 3 and edge < set(triangle):
            (opposite,) = set(triangle) - edge
            sides[index] = _signed_double_area(witness.points, (left, right, opposite), context)
    if len(sides) != 2:
        return False
    first, second = sides
    if sides[first] * sides[second] >= 0:
        return False
    return any(
        i in witness.highlighted_simplices and not witness.invalid_points.isdisjoint(set(witness.simplices[j]) - edge)
        for i, j in ((first, second), (second, first))
    )


def _visual_witness(visual: ValidationVisual, points: list[Point2]) -> VisualWitness:
    """Pair the visual's incidence data with coordinates in the chart being checked."""
    return VisualWitness(
        circumcircle=visual.circumcircle,
        points=points,
        simplices=visual_simplices(visual),
        highlighted_simplices=visual.highlighted_simplices,
        invalid_points=visual.invalid_points,
        isolated_points=visual.isolated_points,
        duplicate_simplices=list(visual.duplicate_simplices),
    )


def validate_case_visual_invariants(case: ValidationCase, case_index: int) -> None:
    """Verify that rendered visual metadata independently witnesses the claimed failure."""
    level = case.level
    visual = case.visual
    witness = _visual_witness(visual, [point.coordinates for point in visual.points])
    if level == 1 and not witness.invalid_points:
        raise ValueError(f"cases[{case_index}] Level 1 must mark the invalid point")
    validate_duplicate_simplex_witness(case_index, level, witness)
    validate_isolated_point_witness(case_index, level, witness)
    validate_degenerate_simplex_witness(case_index, level, witness)
    validate_circumcircle_witness(case_index, level, witness)
    if level == 5:
        for left, right in visual.highlighted_edges:
            if not _is_shared_diagonal(witness, left, right, f"cases[{case_index}].visual.highlighted_edges"):
                raise ValueError(f"cases[{case_index}] Level 5 highlighted edge must be the shared diagonal")


def axes_limits(points: list[Point2], circle: tuple[Point2, float] | None) -> tuple[float, float, float, float]:
    """Return padded axis limits that include points and optional circle."""
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    if circle is not None:
        center, radius = circle
        xs.extend([center[0] - radius, center[0] + radius])
        ys.extend([center[1] - radius, center[1] + radius])
    min_x = min(xs) if xs else -1.0
    max_x = max(xs) if xs else 1.0
    min_y = min(ys) if ys else -1.0
    max_y = max(ys) if ys else 1.0
    span = max(max_x - min_x, max_y - min_y) or 1.0
    padding = 0.18 * span
    center_x = min_x / 2.0 + max_x / 2.0
    center_y = min_y / 2.0 + max_y / 2.0
    half_span = span / 2.0 + padding
    bounds = (center_x - half_span, center_x + half_span, center_y - half_span, center_y + half_span)
    if not all(map(math.isfinite, bounds)):
        msg = "plot bounds exceed the finite coordinate range"
        raise ValueError(msg)
    return bounds


def _circle_detail(visual: ValidationVisual) -> ValidationVisual:
    """Keep the Level 5 witness legible when distant context would hide it."""
    circle = visual.circumcircle
    if circle is None:
        return visual
    # Beyond 32 radii even a full-size panel leaves little room for the circle.
    # Restrict only the display copy. Keep original labels and all witness indices.
    cx, cy = map(Fraction, circle.center)
    limit = 32 * Fraction(circle.radius)
    kept = [i for i, (_, (x, y)) in enumerate(visual_points(visual)) if max(abs(Fraction(x) - cx), abs(Fraction(y) - cy)) <= limit]
    if len(kept) == len(visual.points):
        return visual
    remap = {old: new for new, old in enumerate(kept)}
    cells = [index for index, cell in enumerate(visual.simplices) if all(vertex in remap for vertex in cell)]
    missing_edge = any(v not in remap for edge in visual.highlighted_edges for v in edge)
    if missing_edge or not visual.highlighted_simplices.issubset(cells) or not visual.invalid_points.issubset(remap):
        msg = "the highlighted witness exceeds the circumcircle detail view"
        raise ValueError(msg)
    return replace(
        visual,
        points=tuple(visual.points[index] for index in kept),
        simplices=tuple(tuple(remap[v] for v in visual.simplices[index]) for index in cells),
        highlighted_simplices=frozenset(new for new, old in enumerate(cells) if old in visual.highlighted_simplices),
        highlighted_edges=tuple((remap[a], remap[b]) for a, b in visual.highlighted_edges),
        invalid_points=frozenset(remap[v] for v in visual.invalid_points),
        isolated_points=frozenset(remap[v] for v in visual.isolated_points if v in remap),
        duplicate_simplices=tuple(tuple(remap[v] for v in cell) for cell in visual.duplicate_simplices if all(v in remap for v in cell)),
    )


def _check_chart_orientation(visual: ValidationVisual, points: list[Point2]) -> None:
    """Check exact orientation, including zero, after conversion to plotting coordinates."""
    original = [point.coordinates for point in visual.points]
    for index, simplex in enumerate(visual.simplices):
        context = f"display chart simplex {index}"
        before = _signed_double_area(original, simplex, context)
        after = _signed_double_area(points, simplex, context)
        if (before > 0) != (after > 0) or (before < 0) != (after < 0):
            raise ValueError(f"{context} cannot preserve orientation and collinearity")


def _display_chart(visual: ValidationVisual) -> tuple[list[tuple[str, Point2]], tuple[Point2, float] | None]:
    """Keep the witness and any circle in one chart at a scale suitable for plotting."""
    labeled_points = visual_points(visual)
    circle = visual_circle(visual)
    if not labeled_points:
        return labeled_points, circle
    # Translate before scaling. Exact differences handle both opposite finite
    # extremes and tiny displacements perpendicular to a large common offset.
    (cx, cy), radius = circle if circle is not None else (labeled_points[0][1], 0.0)
    origin_x, origin_y = Fraction(cx), Fraction(cy)
    coordinates = [(label, Fraction(x), Fraction(y)) for label, (x, y) in labeled_points]
    extent = max(max(abs(x - origin_x), abs(y - origin_y)) for _, x, y in coordinates)
    scale = max(Fraction(radius), extent) or Fraction(1)
    # Preserve the original chart at ordinary plotting scales.
    if 1e-8 <= scale <= 1e8 and max(abs(cx), abs(cy)) <= 1e8 * scale and (circle is None or 1e-8 <= radius <= 1e8):
        return labeled_points, circle
    if circle is None:
        # Preserve the binary significands of oblique lines. Only translate an
        # axis when its common offset puts all coordinates within a factor of
        # two of the anchor, so the differences are exactly representable.
        origin_x = origin_x if abs(origin_x) > 2 * scale else Fraction(0)
        origin_y = origin_y if abs(origin_y) > 2 * scale else Fraction(0)
        scale = Fraction(2) ** (scale.numerator.bit_length() - scale.denominator.bit_length())
    labeled_points = [(label, (float((x - origin_x) / scale), float((y - origin_y) / scale))) for label, x, y in coordinates]
    points = [point for _, point in labeled_points]
    if len(set(points)) != len({point.coordinates for point in visual.points}):
        msg = "distinct witness points cannot be represented in a single display chart"
        raise ValueError(msg)
    if circle is not None:
        circle = ((0.0, 0.0), float(Fraction(radius) / scale))
        # Rounding can reverse the incircle sign or flatten a neighboring
        # triangle even when all the displayed vertices remain distinct.
        witness = _visual_witness(visual, points)
        _validate_circle_geometry("display chart", witness, *circle)
        for left, right in visual.highlighted_edges:
            if not _is_shared_diagonal(witness, left, right, "display chart"):
                msg = "the shared diagonal cannot be represented in a single display chart"
                raise ValueError(msg)
    _check_chart_orientation(visual, points)
    return labeled_points, circle


def draw_visual(ax: Any, case: ValidationCase, *, show_point_labels: bool = False) -> None:
    """Draw one validation case from generated visual metadata."""
    visual = _circle_detail(case.visual) if case.level == 5 else case.visual
    labeled_points, circle = _display_chart(visual)
    if visual is not case.visual:
        ax.set_title("Circumcircle detail (distant context omitted)")
    points = [point for _, point in labeled_points]
    simplices = visual_simplices(visual)
    highlighted_simplices = visual.highlighted_simplices
    highlighted_edges = visual.highlighted_edges
    invalid_points = visual.invalid_points
    isolated_points = visual.isolated_points
    duplicate_simplices = list(visual.duplicate_simplices)

    palette = ["#7dd3fc", "#fca5a5", "#86efac", "#fde68a", "#c4b5fd"]
    for simplex_index, simplex in enumerate(simplices):
        polygon_points = simplex_points(points, simplex, f"visual.simplices[{simplex_index}]")
        facecolor = "#fb7185" if simplex_index in highlighted_simplices else palette[simplex_index % len(palette)]
        edgecolor = "#be123c" if simplex_index in highlighted_simplices else "#334155"
        polygon = _plotting_backend().polygon(
            polygon_points,
            closed=True,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.6,
            alpha=0.34 if simplex_index in highlighted_simplices else 0.24,
        )
        ax.add_patch(polygon)

    for duplicate_index, duplicate in enumerate(duplicate_simplices):
        duplicate_points = simplex_points(points, duplicate, f"visual.duplicate_simplices[{duplicate_index}]")
        polygon = _plotting_backend().polygon(
            duplicate_points,
            closed=True,
            facecolor="none",
            edgecolor="#7f1d1d",
            linewidth=2.0,
            hatch="///",
            alpha=0.8,
        )
        ax.add_patch(polygon)
    for edge_index, (left, right) in enumerate(highlighted_edges):
        left_point = point_by_index(points, left, f"visual.highlighted_edges[{edge_index}][0]")
        right_point = point_by_index(points, right, f"visual.highlighted_edges[{edge_index}][1]")
        ax.plot([left_point[0], right_point[0]], [left_point[1], right_point[1]], color="#111827", linewidth=2.4)

    if circle is not None:
        center, radius = circle
        ax.add_patch(_plotting_backend().circle(center, radius, fill=False, linestyle="--", linewidth=1.6, edgecolor="#f97316", alpha=0.9))
        ax.scatter([center[0]], [center[1]], s=18, color="#f97316", zorder=5)

    limits = axes_limits(points, circle)
    label_offset = 0.015 * (limits[1] - limits[0])
    for index, (label, point) in enumerate(labeled_points):
        marker = "x" if index in invalid_points else "o"
        color = "#dc2626" if index in invalid_points else "#0f172a"
        size = 58 if index in invalid_points else 42
        ax.scatter([point[0]], [point[1]], marker=marker, s=size, color=color, zorder=6)
        if index in isolated_points:
            ax.scatter([point[0]], [point[1]], marker="o", s=180, facecolor="none", edgecolor="#dc2626", linewidth=1.8, zorder=5)
        if show_point_labels:
            ax.text(point[0] + label_offset, point[1] + label_offset, label, fontsize=9, weight="bold", color=color)

    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("#f8fafc")


VALIDATION_HIERARCHY_LAYERS = (
    ValidationHierarchyLayer(
        level=1,
        name="Element Validity",
        proof_owner="Tds",
        scope=("Local elements: Vertex / Simplex",),
        questions=(
            "Are vertex coordinates finite and valid?",
            "Are element UUIDs non-nil version 4?",
            "Are the D+1 lifted (key, offset) identities distinct?",
            "Do different vertex keys have distinct stored coordinates?",
            "Are local neighbor slots shaped and assigned?",
        ),
        color="#dbeafe",
    ),
    ValidationHierarchyLayer(
        level=2,
        name="Combinatorial Consistency",
        proof_owner="Tds",
        scope=("Triangulation Data Structure",),
        questions=(
            "Are UUID-key maps unique and bidirectional?",
            "Does every vertex, simplex, and neighbor reference resolve in the TDS?",
            "Are incident-simplex hints internally consistent?",
            "Are vertex-to-simplex incidence indexes exact?",
            "Are duplicate simplices absent?",
            "Are facets shared by at most two simplices?",
            "Do neighbor links and coherent combinatorial orientation agree?",
        ),
        color="#e0f2fe",
    ),
    ValidationHierarchyLayer(
        level=3,
        name="Intrinsic PL Topology",
        proof_owner="Triangulation",
        scope=("Pseudomanifold / PL-Manifold",),
        questions=(
            "Is the simplex neighbor graph connected?",
            "Is every vertex incident to a simplex?",
            "Do facet degrees satisfy the topology guarantee?",
            "Is the true boundary closed?",
            "Do fast ridge-link checks pass when required?",
            "Do complete vertex-link checks pass when required?",
            "Does Euler characteristic match the declared topology?",
            "Is the intrinsic PL manifold orientable?",
        ),
        color="#dcfce7",
    ),
    ValidationHierarchyLayer(
        level=4,
        name="Valid Realization",
        proof_owner="Triangulation",
        scope=("Euclidean / toroidal / spherical realization",),
        questions=(
            "Are affine-chart maximal simplices positively oriented?",
            "Are realized simplices nondegenerate?",
            "Do simplices intersect only along shared faces?",
            "Do toroidal lifts fit valid periodic charts?",
            "Do spherical simplex hyperplanes avoid the center?",
            "Does the active realization model support the check?",
        ),
        color="#fef3c7",
    ),
    ValidationHierarchyLayer(
        level=5,
        name="Geometric Predicate Satisfaction",
        proof_owner="DelaunayTriangulation",
        scope=("Delaunay optimality",),
        questions=(
            "Do selected geometric predicates accept every cell?",
            "For Euclidean owners: local certificate or exact fallback?",
            "Do Euclidean/toroidal empty-circumsphere checks pass?",
            "Do spherical empty-cap / ambient hull-facet checks pass?",
            "Is Delaunay optimality certified for the active model?",
        ),
        color="#fee2e2",
    ),
)


def render_validation_hierarchy_figure(output_path: Path) -> None:
    """Render the five-level validation hierarchy overview PNG."""
    plotting = _plotting_backend()
    figure, axis = plotting.pyplot.subplots(figsize=(13.2, 8.8), facecolor="white", layout="constrained")
    try:
        axis.set_axis_off()
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)

        box_width = 0.86
        box_left = 0.07
        box_top = 0.86
        box_bottom = 0.055
        box_gap = 0.018
        box_inner_gap = 0.042
        level_font_size = 11.8
        name_font_size = 12.8
        scope_font_size = 9.1
        question_font_size = 8.7
        scope_gap = 0.031
        scope_step = 0.024
        question_step_cap = 0.024
        layer_weights = [len(layer.questions) + 2.0 for layer in VALIDATION_HIERARCHY_LAYERS]
        usable_height = box_top - box_bottom - box_gap * (len(VALIDATION_HIERARCHY_LAYERS) - 1)
        box_heights = [usable_height * weight / sum(layer_weights) for weight in layer_weights]

        current_top = box_top
        for index, (layer, box_height) in enumerate(zip(VALIDATION_HIERARCHY_LAYERS, box_heights, strict=True)):
            scope_lines = (f"Owner: {layer.proof_owner}", *layer.scope)
            y = current_top - box_height
            row_center = y + box_height / 2.0
            rectangle = plotting.rectangle(
                (box_left, y),
                box_width,
                box_height,
                facecolor=layer.color,
                edgecolor="#334155",
                linewidth=1.2,
            )
            axis.add_patch(rectangle)
            scope_group_height = scope_gap + scope_step * max(len(scope_lines) - 1, 0)
            label_y = row_center + scope_group_height / 2.0
            axis.text(box_left + 0.035, label_y, f"Level {layer.level}", fontsize=level_font_size, weight="bold", color="#0f172a", wrap=False)
            axis.text(box_left + 0.18, label_y, layer.name, fontsize=name_font_size, weight="bold", color="#0f172a", wrap=False)
            for scope_index, scope in enumerate(scope_lines):
                axis.text(
                    box_left + 0.18,
                    label_y - scope_gap - scope_step * scope_index,
                    scope,
                    fontsize=scope_font_size,
                    color="#64748b",
                    wrap=False,
                )
            question_step = min(question_step_cap, (box_height - box_inner_gap) / max(len(layer.questions) - 1, 1))
            question_top = row_center + question_step * (len(layer.questions) - 1) / 2.0
            for question_index, question in enumerate(layer.questions):
                axis.text(
                    box_left + 0.48,
                    question_top - question_step * question_index,
                    f"- {question}",
                    fontsize=question_font_size,
                    color="#475569",
                    wrap=False,
                )
            if index < len(VALIDATION_HIERARCHY_LAYERS) - 1:
                arrow_x = box_left + box_width / 2.0
                axis.annotate(
                    "",
                    xy=(arrow_x, y - box_gap * 0.86),
                    xytext=(arrow_x, y - box_gap * 0.14),
                    arrowprops={"arrowstyle": "->", "linewidth": 1.1, "color": "#64748b"},
                )
            current_top = y - box_gap

        axis.text(0.07, 0.965, "delaunay validation architecture", fontsize=16.5, weight="bold", color="#0f172a", wrap=False)
        axis.text(
            0.07,
            0.928,
            "Tds owns Levels 1-2; Triangulation adds Levels 3-4; DelaunayTriangulation adds Level 5.",
            fontsize=11.5,
            color="#475569",
            wrap=False,
        )
        save_figure_png(figure, output_path, dpi=180)
        plotting.pyplot.show()
    finally:
        plotting.pyplot.close(figure)


def wrapped_question(question: str, width: int = 38) -> str:
    """Wrap one validation-family question without adding a text dependency."""
    words = question.split()
    lines: list[str] = []
    line: list[str] = []
    for word in words:
        candidate = " ".join((*line, word))
        if line and len(candidate) > width:
            lines.append(" ".join(line))
            line = [word]
        else:
            line.append(word)
    if line:
        lines.append(" ".join(line))
    return "\n".join(lines)


def glyph_nodes(axis: Any, points: tuple[Point2, ...], *, highlight: tuple[int, ...] = ()) -> None:
    """Draw shared graph nodes with optional invalid-node rings."""
    axis.scatter([point[0] for point in points], [point[1] for point in points], s=28, color="#0f172a", zorder=5)
    for index in highlight:
        point = points[index]
        axis.scatter([point[0]], [point[1]], s=95, facecolor="none", edgecolor="#dc2626", linewidth=1.7, zorder=6)


def glyph_triangle(axis: Any, points: tuple[Point2, Point2, Point2], *, color: str = "#64748b", alpha: float = 0.12) -> None:
    """Draw one filled triangular simplex glyph."""
    axis.add_patch(_plotting_backend().polygon(points, closed=True, facecolor=color, edgecolor=color, linewidth=1.5, alpha=alpha))
    glyph_nodes(axis, points)


def glyph_cross(axis: Any, point: Point2) -> None:
    """Mark one failed relation without relying on a text glyph."""
    radius = 0.045
    axis.plot([point[0] - radius, point[0] + radius], [point[1] - radius, point[1] + radius], color="#dc2626", linewidth=2.0)
    axis.plot([point[0] - radius, point[0] + radius], [point[1] + radius, point[1] - radius], color="#dc2626", linewidth=2.0)


def draw_level_1_glyph(axis: Any, family_index: int) -> None:
    """Draw distinct local element-validity failure witnesses."""
    if family_index == 0:
        axis.scatter([0.50], [0.50], s=38, color="#0f172a")
        axis.text(0.50, 0.28, "coords = [NaN, 0]", ha="center", fontsize=8.5, color="#991b1b")
        glyph_cross(axis, (0.50, 0.50))
    elif family_index == 1:
        axis.add_patch(_plotting_backend().rectangle((0.18, 0.34), 0.64, 0.34, facecolor="white", edgecolor="#64748b", linewidth=1.4))
        axis.text(0.28, 0.55, "UUID", fontsize=9, weight="bold", color="#475569")
        axis.text(0.58, 0.55, "nil", fontsize=10, weight="bold", color="#991b1b")
        glyph_cross(axis, (0.73, 0.55))
    elif family_index == 2:
        points = ((0.22, 0.28), (0.78, 0.28), (0.50, 0.72))
        glyph_triangle(axis, points)
        for label, point in zip(("A", "A", "B"), points, strict=True):
            axis.text(point[0], point[1] + 0.09, label, ha="center", fontsize=9, weight="bold")
        glyph_nodes(axis, points, highlight=(0, 1))
    elif family_index == 3:
        axis.text(0.20, 0.66, "key A", fontsize=8.5, ha="center")
        axis.text(0.20, 0.34, "key B", fontsize=8.5, ha="center")
        axis.annotate("", xy=(0.72, 0.50), xytext=(0.32, 0.66), arrowprops={"arrowstyle": "->", "color": "#64748b"})
        axis.annotate("", xy=(0.72, 0.50), xytext=(0.32, 0.34), arrowprops={"arrowstyle": "->", "color": "#64748b"})
        axis.scatter([0.72], [0.50], s=38, color="#0f172a")
        glyph_cross(axis, (0.72, 0.50))
    else:
        points = ((0.20, 0.26), (0.80, 0.26), (0.50, 0.74))
        glyph_triangle(axis, points)
        for midpoint in ((0.50, 0.26), (0.35, 0.50)):
            axis.add_patch(_plotting_backend().rectangle((midpoint[0] - 0.035, midpoint[1] - 0.035), 0.07, 0.07, facecolor="#86efac", edgecolor="#166534"))
        missing = (0.65, 0.50)
        axis.add_patch(
            _plotting_backend().rectangle((missing[0] - 0.035, missing[1] - 0.035), 0.07, 0.07, facecolor="white", edgecolor="#dc2626", linestyle="--")
        )


def draw_level_2_glyph(axis: Any, family_index: int) -> None:
    """Draw distinct combinatorial-consistency failure witnesses."""
    if family_index == 0:
        axis.text(0.22, 0.52, "UUID", fontsize=9, ha="center")
        axis.text(0.78, 0.52, "key", fontsize=9, ha="center")
        axis.annotate("", xy=(0.68, 0.58), xytext=(0.32, 0.58), arrowprops={"arrowstyle": "->", "color": "#64748b"})
        axis.annotate("", xy=(0.32, 0.42), xytext=(0.68, 0.42), arrowprops={"arrowstyle": "->", "color": "#dc2626", "linestyle": "--"})
        glyph_cross(axis, (0.50, 0.42))
    elif family_index == 1:
        axis.text(0.22, 0.52, "simplex", fontsize=8.5, ha="center")
        axis.annotate("", xy=(0.72, 0.52), xytext=(0.34, 0.52), arrowprops={"arrowstyle": "->", "color": "#64748b"})
        axis.add_patch(_plotting_backend().circle((0.76, 0.52), 0.08, fill=False, edgecolor="#dc2626", linestyle="--"))
        axis.text(0.76, 0.34, "missing ref", fontsize=8, ha="center", color="#991b1b")
    elif family_index == 2:
        points = ((0.14, 0.24), (0.52, 0.24), (0.33, 0.62))
        glyph_triangle(axis, points)
        vertex = (0.80, 0.66)
        axis.scatter([vertex[0]], [vertex[1]], s=32, color="#0f172a")
        axis.annotate("hint", xy=(0.33, 0.45), xytext=vertex, fontsize=8, color="#dc2626", arrowprops={"arrowstyle": "->", "color": "#dc2626"})
        glyph_cross(axis, (0.57, 0.55))
    elif family_index == 3:
        vertex = (0.18, 0.50)
        simplices = ((0.60, 0.68), (0.60, 0.32))
        axis.scatter([vertex[0]], [vertex[1]], s=32, color="#0f172a")
        for simplex in simplices:
            axis.plot([vertex[0], simplex[0]], [vertex[1], simplex[1]], color="#64748b", linewidth=1.3)
            axis.scatter([simplex[0]], [simplex[1]], marker="s", s=38, color="#0f172a")
        axis.text(0.78, 0.50, "index: [top]", fontsize=8, ha="center")
        glyph_cross(axis, simplices[1])
    elif family_index == 4:
        points = ((0.22, 0.28), (0.78, 0.28), (0.50, 0.72))
        glyph_triangle(axis, points, color="#7dd3fc", alpha=0.28)
        shifted = tuple((x + 0.035, y + 0.025) for x, y in points)
        axis.add_patch(_plotting_backend().polygon(shifted, closed=True, facecolor="#fca5a5", edgecolor="#991b1b", linewidth=1.5, alpha=0.30))
        axis.text(0.46, 0.48, "s1", fontsize=8, weight="bold")
        axis.text(0.56, 0.43, "s2", fontsize=8, weight="bold", color="#991b1b")
    elif family_index == 5:
        shared = ((0.42, 0.30), (0.42, 0.70))
        for apex in ((0.12, 0.50), (0.72, 0.78), (0.78, 0.22)):
            glyph_triangle(axis, (shared[0], shared[1], apex), color="#fca5a5", alpha=0.20)
        axis.plot([0.42, 0.42], [0.30, 0.70], color="#dc2626", linewidth=3.0)
        axis.text(0.53, 0.50, "degree 3", fontsize=8.5, color="#991b1b")
    else:
        left = ((0.12, 0.28), (0.50, 0.28), (0.31, 0.66))
        right = ((0.50, 0.28), (0.88, 0.28), (0.69, 0.66))
        glyph_triangle(axis, left, alpha=0.16)
        glyph_triangle(axis, right, alpha=0.16)
        axis.annotate("", xy=(0.58, 0.50), xytext=(0.42, 0.50), arrowprops={"arrowstyle": "->", "color": "#dc2626", "linewidth": 1.7})
        glyph_cross(axis, (0.50, 0.50))


def draw_euler_characteristic_glyph(axis: Any) -> None:
    """Draw a planar simplicial complex whose Euler characteristic is not two."""
    left = ((0.14, 0.39), (0.42, 0.39), (0.42, 0.73))
    right = ((0.42, 0.73), (0.70, 0.73), (0.86, 0.41))
    glyph_triangle(axis, left, color="#7dd3fc", alpha=0.24)
    glyph_triangle(axis, right, color="#86efac", alpha=0.24)
    axis.text(0.50, 0.275, "V - E + F = 1 ≠ 2", fontsize=9, weight="bold", ha="center", color="#991b1b")


def draw_mobius_glyph(axis: Any) -> None:
    """Draw a projected Möbius strip witnessing intrinsic non-orientability."""
    samples = 24
    centerline: list[Point2] = []
    upper: list[Point2] = []
    lower: list[Point2] = []
    for sample in range(samples + 1):
        angle = 2.0 * math.pi * sample / samples
        projected_edges: list[Point2] = []
        for offset in (-0.28, 0.28):
            radius = 1.0 + offset * math.cos(angle / 2.0)
            x = radius * math.cos(angle)
            y = 0.58 * radius * math.sin(angle) + 0.34 * offset * math.sin(angle / 2.0)
            projected_edges.append((0.50 + 0.29 * x, 0.51 + 0.29 * y))
        lower.append(projected_edges[0])
        upper.append(projected_edges[1])
        centerline.append(((projected_edges[0][0] + projected_edges[1][0]) / 2.0, (projected_edges[0][1] + projected_edges[1][1]) / 2.0))
    for sample in range(samples):
        face = (lower[sample], lower[sample + 1], upper[sample + 1], upper[sample])
        shade = "#7dd3fc" if sample < samples // 2 else "#c4b5fd"
        axis.add_patch(_plotting_backend().polygon(face, closed=True, facecolor=shade, edgecolor="#64748b", linewidth=0.45, alpha=0.52))
    axis.plot([point[0] for point in centerline], [point[1] for point in centerline], color="#334155", linewidth=1.0, linestyle="--")
    top = centerline[6]
    bottom = centerline[18]
    axis.annotate("", xy=(top[0], top[1] + 0.13), xytext=top, arrowprops={"arrowstyle": "->", "color": "#dc2626", "linewidth": 1.8})
    axis.annotate("", xy=(bottom[0], bottom[1] - 0.06), xytext=bottom, arrowprops={"arrowstyle": "->", "color": "#dc2626", "linewidth": 1.8})
    axis.text(0.50, 0.195, "transported normal returns reversed", fontsize=8.2, ha="center", color="#991b1b")


def draw_level_3_glyph(axis: Any, family_index: int) -> None:  # noqa: C901
    """Draw distinct intrinsic-topology failure witnesses."""
    if family_index == 0:
        for center in ((0.25, 0.50), (0.75, 0.50)):
            nodes = ((center[0] - 0.10, 0.40), (center[0], 0.64), (center[0] + 0.10, 0.40))
            glyph_triangle(axis, nodes, alpha=0.14)
        glyph_cross(axis, (0.50, 0.50))
    elif family_index == 1:
        points = ((0.14, 0.28), (0.56, 0.28), (0.35, 0.66))
        glyph_triangle(axis, points, alpha=0.16)
        isolated = (0.82, 0.52)
        axis.scatter([isolated[0]], [isolated[1]], s=32, color="#0f172a")
        axis.add_patch(_plotting_backend().circle(isolated, 0.10, fill=False, edgecolor="#dc2626", linestyle="--", linewidth=1.7))
        axis.text(0.80, 0.26, "no incident\nD-simplices", fontsize=8, ha="center", color="#991b1b")
    elif family_index == 2:
        axis.add_patch(_plotting_backend().circle((0.50, 0.50), 0.28, fill=False, edgecolor="#64748b", linewidth=1.6))
        axis.plot([0.33, 0.67], [0.72, 0.72], color="#dc2626", linewidth=3.0)
        axis.text(0.50, 0.32, "closed model", fontsize=8, ha="center")
        axis.text(0.50, 0.82, "degree 1", fontsize=8, ha="center", color="#991b1b")
    elif family_index == 3:
        points = ((0.18, 0.32), (0.38, 0.68), (0.60, 0.32), (0.82, 0.60))
        axis.plot([point[0] for point in points], [point[1] for point in points], color="#64748b", linewidth=2.0)
        glyph_nodes(axis, points, highlight=(0, 3))
        axis.text(0.50, 0.18, "open boundary chain", fontsize=8.5, ha="center", color="#991b1b")
    elif family_index == 4:
        center = (0.50, 0.50)
        ring = ((0.50, 0.78), (0.76, 0.56), (0.65, 0.24), (0.35, 0.24), (0.24, 0.56))
        for point in ring:
            axis.plot([center[0], point[0]], [center[1], point[1]], color="#cbd5e1", linewidth=1.0)
        axis.plot([point[0] for point in ring[:-1]], [point[1] for point in ring[:-1]], color="#64748b", linewidth=1.7)
        glyph_nodes(axis, ring)
        glyph_cross(axis, (0.37, 0.67))
    elif family_index == 5:
        center = (0.50, 0.50)
        left = ((0.16, 0.38), (0.28, 0.70), (0.40, 0.38))
        right = ((0.60, 0.62), (0.72, 0.30), (0.84, 0.62))
        for component in (left, right):
            axis.plot([point[0] for point in (*component, component[0])], [point[1] for point in (*component, component[0])], color="#64748b", linewidth=1.5)
        axis.scatter([center[0]], [center[1]], s=36, color="#dc2626")
        axis.text(0.50, 0.82, "disconnected link", fontsize=8.5, ha="center", color="#991b1b")
    elif family_index == 6:
        draw_euler_characteristic_glyph(axis)
    else:
        draw_mobius_glyph(axis)


def draw_level_4_glyph(axis: Any, family_index: int) -> None:
    """Draw distinct realization-validity failure witnesses."""
    if family_index == 0:
        points = ((0.22, 0.28), (0.78, 0.28), (0.50, 0.72))
        glyph_triangle(axis, points, color="#fde68a", alpha=0.30)
        axis.annotate("", xy=(0.35, 0.31), xytext=(0.62, 0.31), arrowprops={"arrowstyle": "->", "color": "#dc2626", "connectionstyle": "arc3,rad=-0.35"})
    elif family_index == 1:
        points = ((0.18, 0.50), (0.50, 0.50), (0.82, 0.50))
        axis.plot([0.18, 0.82], [0.50, 0.50], color="#dc2626", linewidth=2.5)
        glyph_nodes(axis, points)
        axis.text(0.50, 0.28, "zero area", fontsize=8.5, ha="center", color="#991b1b")
    elif family_index == 2:
        vertices = ((0.20, 0.72), (0.80, 0.72), (0.20, 0.22), (0.80, 0.22))
        lower_simplex = (vertices[0], vertices[2], vertices[3])
        upper_simplex = (vertices[0], vertices[1], vertices[2])
        glyph_triangle(axis, lower_simplex, color="#38bdf8", alpha=0.34)
        glyph_triangle(axis, upper_simplex, color="#fb7185", alpha=0.34)
        glyph_nodes(axis, vertices)
        axis.scatter([0.46], [0.50], marker="x", s=80, color="#dc2626", linewidth=2.2, zorder=6)
        axis.text(0.50, 0.86, "overlapping interiors", fontsize=8.5, ha="center", color="#991b1b")
    elif family_index == 3:
        axis.add_patch(_plotting_backend().rectangle((0.18, 0.22), 0.64, 0.56, facecolor="none", edgecolor="#64748b", linewidth=1.5))
        axis.scatter([0.24, 0.76], [0.42, 0.58], s=30, color="#0f172a")
        axis.annotate("", xy=(0.86, 0.58), xytext=(0.76, 0.58), arrowprops={"arrowstyle": "->", "color": "#dc2626"})
        axis.scatter([0.14], [0.58], s=55, facecolor="none", edgecolor="#dc2626", linestyle="--")
        axis.text(0.50, 0.84, "lift mismatch", fontsize=8.5, ha="center", color="#991b1b")
    elif family_index == 4:
        axis.add_patch(_plotting_backend().circle((0.50, 0.50), 0.30, fill=False, edgecolor="#64748b", linewidth=1.5))
        axis.plot([0.20, 0.80], [0.50, 0.50], color="#dc2626", linewidth=2.0)
        glyph_nodes(axis, ((0.20, 0.50), (0.80, 0.50)))
        axis.scatter([0.50], [0.50], s=30, color="#0f172a")
        axis.text(0.50, 0.39, "center", fontsize=8, ha="center")
        axis.text(0.50, 0.84, "hyperplane through center", fontsize=8, ha="center", color="#991b1b")
    else:
        axis.add_patch(_plotting_backend().rectangle((0.18, 0.36), 0.64, 0.30, facecolor="white", edgecolor="#64748b", linewidth=1.4))
        axis.text(0.36, 0.52, "model", fontsize=9, weight="bold", ha="center")
        axis.text(0.66, 0.52, "unsupported", fontsize=8.5, ha="center", color="#991b1b")
        glyph_cross(axis, (0.78, 0.52))


def draw_validation_family_glyph(axis: Any, level: int, family_index: int) -> None:
    """Dispatch to a distinct witness for every Level 1-4 validation family."""
    if level == 1:
        draw_level_1_glyph(axis, family_index)
    elif level == 2:
        draw_level_2_glyph(axis, family_index)
    elif level == 3:
        draw_level_3_glyph(axis, family_index)
    elif level == 4:
        draw_level_4_glyph(axis, family_index)
    else:
        raise ValueError(f"layer maps support Levels 1-4, got {level}")
    axis.text(0.12, 0.86, f"L{level}.{family_index + 1}", fontsize=8.5, weight="bold", color="#475569")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_axis_off()


def render_validation_layer_map(
    case: ValidationCase,
    output_path: Path,
) -> None:
    """Render every implemented validation family owned by one layer."""
    if not 1 <= case.level <= 4:
        raise ValueError(f"layer maps require Levels 1-4, got {case.level}")
    layer = VALIDATION_HIERARCHY_LAYERS[case.level - 1]
    columns = 3
    rows = math.ceil(len(layer.questions) / columns)
    plotting = _plotting_backend()
    figure, axes = plotting.pyplot.subplots(rows, columns, figsize=(10.8, 2.8 * rows), facecolor="white", layout="constrained")
    try:
        flat_axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
        for family_index, (axis, question) in enumerate(zip(flat_axes, layer.questions, strict=False)):
            axis.set_facecolor(layer.color)
            draw_validation_family_glyph(axis, layer.level, family_index)
            axis.text(0.50, 0.06, wrapped_question(question), fontsize=9.2, color="#0f172a", ha="center", va="bottom")
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#cbd5e1")
                spine.set_linewidth(1.0)
        for axis in flat_axes[len(layer.questions) :]:
            axis.set_visible(False)
        figure.suptitle(
            f"Level {layer.level} — {layer.name}\nOwner: {layer.proof_owner}",
            fontsize=16,
            weight="bold",
            color="#0f172a",
        )
        save_figure_png(figure, output_path, dpi=220)
        plotting.pyplot.show()
    finally:
        plotting.pyplot.close(figure)


def render_validation_case_figure(
    case: ValidationCase,
    output_path: Path,
) -> None:
    """Render a complete layer map, retaining the focused Level 5 witness."""
    if not 1 <= case.level <= 5:
        raise ValueError(f"case figures require Levels 1-5, got {case.level}")
    if case.level < 5:
        render_validation_layer_map(case, output_path)
        return
    layer = VALIDATION_HIERARCHY_LAYERS[4]
    plotting = _plotting_backend()
    figure, axis = plotting.pyplot.subplots(figsize=(4.8, 4.7), facecolor="white", layout="constrained")
    try:
        draw_visual(axis, case, show_point_labels=False)
        figure.suptitle(
            f"Level {layer.level} — {layer.name}\nOwner: {layer.proof_owner}",
            fontsize=12.5,
            weight="bold",
            color="#0f172a",
        )
        figure.supxlabel(
            wrapped_question(layer.questions[2]),
            fontsize=11.0,
            color="#0f172a",
        )
        save_figure_png(figure, output_path, dpi=240)
        plotting.pyplot.show()
    finally:
        plotting.pyplot.close(figure)


def _portable_destination(path: Path) -> Path:
    """Include absent path components when checking for case and Unicode aliases."""
    return Path(unicodedata.normalize("NFC", str(path.resolve())).casefold())


def render_validation_figure_set(
    cases: tuple[ValidationCase, ...],
    scratch_directory: Path,
    *,
    tracked_directory: Path | None = None,
) -> tuple[Path, ...]:
    """Validate the complete set, then atomically replace each destination independently."""
    levels = tuple(case.level for case in cases)
    if levels != tuple(VALIDATION_FIGURE_SLUGS):
        raise ValueError(f"validation cases must contain ordered Levels 1-5, got {levels}")
    for case_index, case in enumerate(cases):
        validate_case_visual_invariants(case, case_index)

    if tracked_directory is not None:
        scratch = _portable_destination(scratch_directory)
        tracked = _portable_destination(tracked_directory)
        if scratch.is_relative_to(tracked) or tracked.is_relative_to(scratch):
            msg = "validation figure destinations must be disjoint"
            raise ValueError(msg)
    scratch_directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".validation-render-", dir=scratch_directory.parent) as temporary_name:
        staged_directory = Path(temporary_name)
        render_validation_hierarchy_figure(staged_directory / VALIDATION_HIERARCHY_FIGURE_NAME)
        for case in cases:
            render_validation_case_figure(case, staged_directory / validation_level_figure_name(case))
        validate_validation_figure_set(staged_directory)
        scratch_paths = publish_validation_figure_set(staged_directory, scratch_directory)
        if tracked_directory is not None:
            publish_validation_figure_set(staged_directory, tracked_directory)
    return scratch_paths


if __name__ == "__main__":
    raise SystemExit(main())
