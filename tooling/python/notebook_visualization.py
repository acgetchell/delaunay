"""Validated 3D visualization records shared by repository notebooks."""

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Never, cast

from notebook_utils import finite_number, read_notebook_json

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

type JsonObject = dict[str, Any]
type Point3 = tuple[float, float, float]
type Triangle = tuple[int, int, int]
type SimplexVertices = tuple[str, str, str, str]
type NeighborSlots = tuple[str | None, str | None, str | None, str | None]
type Edge = tuple[str, str]
type Face = tuple[str, str, str]
type AxisLimits = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
type HullFacet = tuple[Point3, Point3, Point3]
type Polygon3 = tuple[Point3, ...]
type Segment3 = tuple[Point3, Point3]


@dataclass(frozen=True, slots=True)
class Visualization3D:
    """A validated 3D simplicial-complex visualization artifact."""

    metadata: Mapping[str, Any]
    coordinates: Mapping[str, Point3]
    simplices: Mapping[str, SimplexVertices]
    neighbors: Mapping[str, NeighborSlots]
    edges: Sequence[Edge]
    boundary_faces: Sequence[Face]
    axis_limits: AxisLimits

    def __post_init__(self) -> None:
        """Copy and freeze parsed geometry so aliases cannot invalidate it."""
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))
        for name in ("coordinates", "simplices", "neighbors"):
            object.__setattr__(self, name, MappingProxyType({key: tuple(value) for key, value in getattr(self, name).items()}))
        object.__setattr__(self, "edges", tuple(tuple(edge) for edge in self.edges))
        object.__setattr__(self, "boundary_faces", tuple(tuple(face) for face in self.boundary_faces))


def _freeze_metadata(value: Any) -> Any:
    """Remove mutable aliases from nested JSON metadata."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_metadata(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze_metadata(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class SphericalHero:
    """A validated spherical triangulation artifact for the README hero."""

    vertices: tuple[Point3, ...]
    simplices: tuple[Triangle, ...]


@dataclass(frozen=True, slots=True)
class ReadmeFigureConfig:
    """Validated rendering limits for the quickstart README preview."""

    internal_face_limit: int
    edge_limit: int
    point_limit: int
    axis_scale: float
    transparent: bool

    def __post_init__(self) -> None:
        """Reject invalid limits at the reusable rendering boundary."""
        for name, value in (
            ("internal_face_limit", self.internal_face_limit),
            ("edge_limit", self.edge_limit),
            ("point_limit", self.point_limit),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if isinstance(self.axis_scale, bool) or not isinstance(self.axis_scale, int | float):
            raise TypeError(f"axis_scale must be a finite positive number, got {self.axis_scale!r}")
        if not math.isfinite(self.axis_scale) or self.axis_scale <= 0.0:
            raise ValueError(f"axis_scale must be finite and positive, got {self.axis_scale!r}")
        if type(self.transparent) is not bool:
            raise TypeError(f"transparent must be a boolean, got {self.transparent!r}")


@dataclass(frozen=True, slots=True)
class ReadmeFigureSelection:
    """Deterministically selected geometry for the quickstart README preview."""

    hull_polygons: tuple[HullFacet, ...]
    hull_vertices: tuple[Point3, ...]
    boundary_polygons: tuple[Polygon3, ...]
    cutaway_polygons: tuple[Polygon3, ...]
    cutaway_edges: tuple[Segment3, ...]
    points: tuple[Point3, ...]
    axis_limits: AxisLimits
    total_internal_faces: int
    total_edges: int


@dataclass(frozen=True, slots=True)
class ReadmeFigureResult:
    """Output path and complete geometry counts from one README render."""

    output_path: Path
    hull_facets: int
    boundary_triangles: int
    internal_faces_drawn: int
    total_internal_faces: int
    cutaway_edges_drawn: int
    total_edges: int
    points_drawn: int


@dataclass(frozen=True, slots=True)
class _ReadmePlottingBackend:
    """Lazily imported Matplotlib objects used only by README rendering."""

    pyplot: Any
    line_collection_3d: Any
    polygon_collection_3d: Any


@cache
def _readme_plotting_backend() -> _ReadmePlottingBackend:
    """Import Matplotlib only when a caller renders the README preview."""
    from matplotlib import pyplot as plt  # noqa: PLC0415 - optional notebook dependency
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: PLC0415 - optional notebook dependency

    return _ReadmePlottingBackend(
        pyplot=plt,
        line_collection_3d=Line3DCollection,
        polygon_collection_3d=Poly3DCollection,
    )


def _fail_type(message: str) -> Never:
    raise TypeError(message)


def load_json_object(path: Path) -> JsonObject:
    """Load one strict top-level JSON object."""
    value = read_notebook_json(path)
    if not isinstance(value, dict):
        _fail_type(f"expected top-level JSON object in {path}")
    return cast("JsonObject", value)


def finite_coordinate(value: object, context: str) -> float:
    """Parse one finite coordinate from a Rust JSON export."""
    return finite_number(value, context)


def exact_integer(value: object, context: str) -> int:
    """Parse one exact JSON integer, excluding booleans and floats."""
    if type(value) is not int:
        raise TypeError(f"{context} must be an integer, got {value!r}")
    return value


def point3(value: object) -> Point3:
    """Parse one finite 3D coordinate array."""
    if not isinstance(value, list) or len(value) != 3:
        raise TypeError(f"expected 3D point coordinates, got {value!r}")
    return (
        finite_coordinate(value[0], "point.x"),
        finite_coordinate(value[1], "point.y"),
        finite_coordinate(value[2], "point.z"),
    )


def _metadata(data: JsonObject) -> JsonObject:
    """Return the original metadata for a nonperiodic 3D v1 or v2 complex."""
    metadata = data.get("metadata")
    if not isinstance(metadata, dict):
        _fail_type("visualization field 'metadata' must be an object")
    if metadata.get("schema") != "delaunay.simplicial_complex":
        raise ValueError(f"unsupported visualization schema: {metadata.get('schema')!r}")
    schema_version = exact_integer(metadata.get("schema_version"), "visualization schema_version")
    if schema_version not in {1, 2}:
        raise ValueError(f"unsupported visualization schema_version: {schema_version!r}")
    topology = metadata.get("topology_kind", "Euclidean")
    if not isinstance(topology, str):
        _fail_type("visualization topology_kind must be a string")
    if topology not in {"Euclidean", "Spherical", "Hyperbolic", "Toroidal"}:
        raise ValueError(f"unsupported visualization topology_kind: {topology!r}")
    if topology == "Toroidal" or data.get("periodic") is not None:
        msg = "periodic visualization requires lifted simplex charts; this 3D plotter supports only nonperiodic coordinates"
        raise ValueError(msg)
    dimension = exact_integer(metadata.get("dimension"), "visualization dimension")
    if dimension != 3:
        raise ValueError(f"unsupported visualization dimension: {dimension!r}")
    return cast("JsonObject", metadata)


def _spherical_vertices(data: JsonObject, expected_vertex_count: int) -> tuple[Point3, ...]:
    """Require the advertised vertex count and finite unit vectors within the plotting tolerance."""
    raw_vertices = data.get("vertices")
    if not isinstance(raw_vertices, list):
        _fail_type("spherical hero field 'vertices' must be a list")
    if len(raw_vertices) != expected_vertex_count:
        raise ValueError(f"expected {expected_vertex_count} spherical hero vertices, got {len(raw_vertices)}")
    vertices: list[Point3] = []
    for vertex_index, raw_vertex in enumerate(raw_vertices):
        if not isinstance(raw_vertex, list) or len(raw_vertex) != 3:
            _fail_type(f"spherical hero vertices[{vertex_index}] must contain exactly three coordinates")
        point = (
            finite_coordinate(raw_vertex[0], f"vertices[{vertex_index}][0]"),
            finite_coordinate(raw_vertex[1], f"vertices[{vertex_index}][1]"),
            finite_coordinate(raw_vertex[2], f"vertices[{vertex_index}][2]"),
        )
        # Bound the terms before summing squares, allowing the full tolerance.
        tolerance = 1.0e-12
        if max(map(abs, point)) > 1.0 + tolerance or not math.isclose(
            math.fsum(coordinate * coordinate for coordinate in point), 1.0, rel_tol=0.0, abs_tol=tolerance
        ):
            raise ValueError(f"spherical hero vertices[{vertex_index}] must lie on the unit sphere")
        vertices.append(point)
    if len(set(vertices)) != len(vertices):
        msg = "spherical hero vertices must have distinct coordinates"
        raise ValueError(msg)
    return tuple(vertices)


def _connected(graph: Mapping[int, set[int]]) -> bool:
    """Visit the vertices of a nonempty undirected graph from one component."""
    if not graph:
        return False
    pending = [next(iter(graph))]
    visited: set[int] = set()
    while pending:
        vertex = pending.pop()
        if vertex not in visited:
            visited.add(vertex)
            pending.extend(graph[vertex] - visited)
    return len(visited) == len(graph)


def _validate_closed_triangle_incidence(simplices: Sequence[Triangle], vertex_count: int) -> None:
    """Certify a connected closed surface with a single cycle at each vertex."""
    edges = Counter(frozenset(edge) for simplex in simplices for edge in combinations(simplex, 2))
    for edge, count in edges.items():
        if count != 2:
            raise ValueError(f"spherical hero edge {sorted(edge)} must belong to exactly two triangles, got {count}")

    # Edge degree two makes each link 2-regular. Disjoint cycles would
    # identify several surface neighborhoods at the same vertex.
    links: list[dict[int, set[int]]] = [{} for _ in range(vertex_count)]
    for a, b, c in simplices:
        for vertex, left, right in ((a, b, c), (b, c, a), (c, a, b)):
            links[vertex].setdefault(left, set()).add(right)
            links[vertex].setdefault(right, set()).add(left)
    for vertex, link in enumerate(links):
        if not _connected(link):
            raise ValueError(f"spherical hero vertex {vertex} must have one connected link")
    if not _connected({vertex: set(link) for vertex, link in enumerate(links)}):
        msg = "spherical hero surface must be connected"
        raise ValueError(msg)


def _spherical_simplices(data: JsonObject, vertex_count: int) -> tuple[Triangle, ...]:
    """Check distinct in-range triangles, sphere face count, and closed edge incidence."""
    raw_simplices = data.get("simplices")
    if not isinstance(raw_simplices, list):
        _fail_type("spherical hero field 'simplices' must be a list")
    expected_simplex_count = 2 * vertex_count - 4
    if len(raw_simplices) != expected_simplex_count:
        raise ValueError(f"expected {expected_simplex_count} closed-sphere triangles, got {len(raw_simplices)}")
    simplices: list[Triangle] = []
    seen: set[frozenset[int]] = set()
    for simplex_index, raw_simplex in enumerate(raw_simplices):
        if not isinstance(raw_simplex, list) or len(raw_simplex) != 3:
            _fail_type(f"spherical hero simplices[{simplex_index}] must contain exactly three vertex indices")
        simplex = (
            exact_integer(raw_simplex[0], f"simplices[{simplex_index}][0]"),
            exact_integer(raw_simplex[1], f"simplices[{simplex_index}][1]"),
            exact_integer(raw_simplex[2], f"simplices[{simplex_index}][2]"),
        )
        for offset, vertex_index in enumerate(simplex):
            if vertex_index < 0 or vertex_index >= vertex_count:
                raise IndexError(
                    f"simplices[{simplex_index}][{offset}] index {vertex_index} is outside 0..{vertex_count - 1}",
                )
        key = frozenset(simplex)
        if len(key) != 3:
            raise ValueError(f"spherical hero simplices[{simplex_index}] must contain three distinct vertex indices")
        if key in seen:
            raise ValueError(f"spherical hero simplices[{simplex_index}] is a duplicate triangle {sorted(key)}")
        seen.add(key)
        simplices.append(simplex)
    _validate_closed_triangle_incidence(simplices, vertex_count)
    return tuple(simplices)


def load_spherical_hero(path: Path, *, expected_vertex_count: int) -> SphericalHero:
    """Parse and validate one ``delaunay.spherical_hero`` artifact."""
    if type(expected_vertex_count) is not int or expected_vertex_count < 4:
        raise ValueError(f"expected_vertex_count must be an integer at least 4, got {expected_vertex_count!r}")
    data = load_json_object(path)
    if data.get("schema") != "delaunay.spherical_hero":
        raise ValueError(f"unsupported spherical hero schema: {data.get('schema')!r}")
    schema_version = exact_integer(data.get("schema_version"), "spherical hero schema_version")
    if schema_version != 1:
        raise ValueError(f"unsupported spherical hero schema_version: {schema_version!r}")
    intrinsic_dimension = exact_integer(data.get("intrinsic_dimension"), "spherical hero intrinsic_dimension")
    if intrinsic_dimension != 2:
        raise ValueError(f"unsupported spherical hero intrinsic_dimension: {intrinsic_dimension!r}")
    ambient_dimension = exact_integer(data.get("ambient_dimension"), "spherical hero ambient_dimension")
    if ambient_dimension != 3:
        raise ValueError(f"unsupported spherical hero ambient_dimension: {ambient_dimension!r}")
    vertices = _spherical_vertices(data, expected_vertex_count)
    simplices = _spherical_simplices(data, len(vertices))
    return SphericalHero(vertices=vertices, simplices=simplices)


def _vertex_coordinates(data: JsonObject) -> dict[str, Point3]:
    """Index finite three-dimensional coordinates by unique exported vertex ID."""
    records = data.get("vertices")
    if not isinstance(records, list):
        _fail_type("visualization field 'vertices' must be a list")
    coordinates: dict[str, Point3] = {}
    for record in records:
        if not isinstance(record, dict):
            _fail_type("vertex record must be a JSON object")
        vertex_id = record.get("id")
        if not isinstance(vertex_id, str):
            _fail_type("vertex record is missing string field 'id'")
        if vertex_id in coordinates:
            raise ValueError(f"duplicate vertex ID: {vertex_id}")
        coordinates[vertex_id] = point3(record.get("coordinates"))
    return coordinates


def _simplex_vertex_map(data: JsonObject) -> dict[str, SimplexVertices]:
    """Preserve local tetrahedron slot order when indexing the exported connectivity."""
    records = data.get("simplices")
    if not isinstance(records, list):
        _fail_type("visualization field 'simplices' must be a list")
    simplices: dict[str, SimplexVertices] = {}
    seen: set[frozenset[str]] = set()
    for record in records:
        if not isinstance(record, dict):
            _fail_type("simplex record must be a JSON object")
        simplex_id = record.get("id")
        vertex_ids = record.get("vertex_ids")
        if not isinstance(simplex_id, str):
            _fail_type("simplex record is missing string field 'id'")
        if not isinstance(vertex_ids, list) or len(vertex_ids) != 4 or not all(isinstance(item, str) for item in vertex_ids):
            _fail_type("3D simplex records must contain four string vertex IDs")
        if simplex_id in simplices:
            raise ValueError(f"duplicate simplex ID: {simplex_id}")
        typed_ids = cast("list[str]", vertex_ids)
        key = frozenset(typed_ids)
        if len(key) != 4:
            raise ValueError(f"simplex {simplex_id!r} must contain four distinct vertex IDs")
        if key in seen:
            raise ValueError(f"simplex {simplex_id!r} repeats tetrahedron {sorted(key)}")
        seen.add(key)
        simplices[simplex_id] = (typed_ids[0], typed_ids[1], typed_ids[2], typed_ids[3])
    return simplices


def _simplex_neighbor_map(data: JsonObject, simplices: dict[str, SimplexVertices]) -> dict[str, NeighborSlots]:
    """Index each adjacency by its opposite vertex slot, retaining boundary entries."""
    records = data.get("adjacency")
    if not isinstance(records, list):
        _fail_type("visualization field 'adjacency' must be a list")
    slots: dict[str, list[str | None]] = {simplex_id: [None, None, None, None] for simplex_id in simplices}
    seen: set[tuple[str, int]] = set()
    for record in records:
        if not isinstance(record, dict):
            _fail_type("adjacency record must be a JSON object")
        simplex_id = record.get("simplex_id")
        facet_index = record.get("facet_index")
        neighbor_id = record.get("neighbor_simplex_id")
        if not isinstance(simplex_id, str) or simplex_id not in slots:
            raise KeyError(f"adjacency references unknown simplex ID: {simplex_id!r}")
        if isinstance(facet_index, bool) or not isinstance(facet_index, int) or not 0 <= facet_index < 4:
            raise ValueError(f"invalid 3D facet index: {facet_index!r}")
        if neighbor_id is not None and not isinstance(neighbor_id, str):
            _fail_type("neighbor simplex ID must be a string or null")
        key = (simplex_id, facet_index)
        if key in seen:
            raise ValueError(f"duplicate adjacency record: {key}")
        seen.add(key)
        slots[simplex_id][facet_index] = neighbor_id
    expected = len(simplices) * 4
    if len(seen) != expected:
        raise ValueError(f"expected {expected} adjacency records, got {len(seen)}")
    return {simplex_id: (values[0], values[1], values[2], values[3]) for simplex_id, values in slots.items()}


def _facet_vertices(vertices: SimplexVertices, opposite_index: int) -> Face:
    """Return the order-independent vertex identity of a slot's face."""
    return cast("Face", tuple(sorted(vertex for index, vertex in enumerate(vertices) if index != opposite_index)))


def _validate_adjacency_facets(simplices: dict[str, SimplexVertices], neighbors: dict[str, NeighborSlots]) -> None:
    """Require slots to agree with actual face incidence and reciprocal adjacency."""
    facets: dict[Face, list[tuple[str, int]]] = {}
    for simplex_id, slots in neighbors.items():
        for facet_index, neighbor_id in enumerate(slots):
            face = _facet_vertices(simplices[simplex_id], facet_index)
            facets.setdefault(face, []).append((simplex_id, facet_index))
            if neighbor_id is None:
                continue
            if neighbor_id == simplex_id:
                raise ValueError(f"adjacency for simplex {simplex_id!r} facet {facet_index} references itself, but self-referential adjacency is invalid")
            missing_facet_vertex = next((vertex for vertex in face if vertex not in simplices[neighbor_id]), None)
            if missing_facet_vertex is not None:
                raise ValueError(
                    f"adjacency for simplex {simplex_id!r} facet {facet_index} references neighbor {neighbor_id!r}, "
                    f"but source facet vertex {missing_facet_vertex!r} is absent from the neighbor"
                )

    for face, occurrences in facets.items():
        if len(occurrences) > 2:
            raise ValueError(f"facet {face} belongs to {len(occurrences)} tetrahedra, expected at most two")
        if len(occurrences) == 2:
            (left, left_slot), (right, right_slot) = occurrences
            if neighbors[left][left_slot] != right or neighbors[right][right_slot] != left:
                raise ValueError(f"shared facet {face} requires distinct reciprocal adjacency between {left!r} and {right!r}")


def _validate_references(coordinates: dict[str, Point3], simplices: dict[str, SimplexVertices], neighbors: dict[str, NeighborSlots]) -> None:
    """Resolve vertex IDs first, then neighbor IDs, then verify reciprocal adjacency across the same facets."""
    missing_vertices = sorted({vertex_id for vertex_ids in simplices.values() for vertex_id in vertex_ids if vertex_id not in coordinates})
    if missing_vertices:
        raise KeyError(f"simplices reference {len(missing_vertices)} unknown vertex ID(s), first: {missing_vertices[:5]}")
    unknown_neighbors = sorted(
        {neighbor_id for values in neighbors.values() for neighbor_id in values if neighbor_id is not None and neighbor_id not in simplices}
    )
    if unknown_neighbors:
        raise KeyError(f"adjacency references {len(unknown_neighbors)} unknown simplex ID(s), first: {unknown_neighbors[:5]}")
    _validate_adjacency_facets(simplices, neighbors)


def unique_edges(simplices: Mapping[str, SimplexVertices]) -> list[Edge]:
    """Derive sorted unique graph edges from tetrahedral simplex records."""
    edges: set[Edge] = set()
    for vertex_ids in simplices.values():
        for left, right in combinations(vertex_ids, 2):
            edges.add(cast("Edge", tuple(sorted((left, right)))))
    return sorted(edges)


def faces_by_boundary_state(simplices: Mapping[str, SimplexVertices], neighbors: Mapping[str, NeighborSlots], *, boundary: bool) -> list[Face]:
    """Derive unique triangular faces selected by neighbor presence."""
    faces: set[Face] = set()
    for simplex_id, vertex_ids in simplices.items():
        slots = neighbors.get(simplex_id)
        if slots is None:
            raise KeyError(f"missing neighbor slots for simplex {simplex_id!r}")
        for opposite_index, neighbor_id in enumerate(slots):
            if (neighbor_id is None) != boundary:
                continue
            faces.add(_facet_vertices(vertex_ids, opposite_index))
    return sorted(faces)


def _checked_display_limits(lower: float, upper: float, context: str) -> tuple[float, float]:
    """Reject bounds that cannot support finite display normalization."""
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper and math.isfinite(upper - lower)):
        raise ValueError(f"{context} must be finite and increasing with a finite span, got ({lower!r}, {upper!r})")
    return (lower, upper)


def coordinate_axis_limits(points: list[Point3]) -> AxisLimits:
    """Return equal-scale 3D plot limits, rejecting unrepresentable bounds."""
    if not points:
        message = "cannot compute display limits for an empty point cloud"
        raise ValueError(message)
    minima = [min(point[axis] for point in points) for axis in range(3)]
    maxima = [max(point[axis] for point in points) for axis in range(3)]
    spans = [maximum - minimum for minimum, maximum in zip(minima, maxima, strict=True)]
    for axis, minimum, maximum, span in zip("xyz", minima, maxima, spans, strict=True):
        if not math.isfinite(span):
            raise ValueError(f"coordinate span for axis {axis} must be finite, got {span!r} from ({minimum!r}, {maximum!r})")
    half_span = max(max(spans) * 1.18, 0.5)
    if not math.isfinite(half_span):
        raise ValueError(f"padded display half-span must be finite, got {half_span!r} from coordinate span {max(spans)!r}")
    limits = []
    for axis, minimum, span in zip("xyz", minima, spans, strict=True):
        # The checked span avoids overflowing the sum of same-sign endpoints.
        center = minimum + span / 2.0
        limits.append(_checked_display_limits(center - half_span, center + half_span, f"derived display limits for axis {axis}"))
    return (limits[0], limits[1], limits[2])


def scaled_axis_limits(limits: AxisLimits, scale: float) -> AxisLimits:
    """Scale limits around their centers, rejecting unrepresentable bounds."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"axis limit scale must be finite and positive, got {scale}")
    expanded = []
    for axis, (lower, upper) in zip("xyz", limits, strict=True):
        lower, upper = _checked_display_limits(lower, upper, f"input display limits for axis {axis}")
        half_span = (upper - lower) / 2.0
        center = lower + half_span
        scaled_half_span = half_span * scale
        expanded.append(_checked_display_limits(center - scaled_half_span, center + scaled_half_span, f"scaled display limits for axis {axis}"))
    return (expanded[0], expanded[1], expanded[2])


def normalized_point(point: Point3, limits: AxisLimits) -> Point3:
    """Map one point into display-normalized coordinates."""
    values = [0.5 if upper == lower else (coordinate - lower) / (upper - lower) for coordinate, (lower, upper) in zip(point, limits, strict=True)]
    return (values[0], values[1], values[2])


def face_centroid(face: Face, point_map: Mapping[str, Point3]) -> Point3:
    """Return the centroid of one triangular face."""
    return polygon_centroid((point_map[face[0]], point_map[face[1]], point_map[face[2]]))


def polygon_centroid(points: HullFacet) -> Point3:
    """Return the centroid of one triangular polygon."""
    return _point_mean(points)


def _point_mean(points: Sequence[Point3]) -> Point3:
    """Average nonempty finite points without overflowing intermediate sums."""
    coordinates = []
    for axis in range(3):
        try:
            coordinate = math.fsum(point[axis] for point in points) / len(points)
        except OverflowError:
            # A finite mean can have an unrepresentable partial sum.
            coordinate = float(sum(Fraction(point[axis]) for point in points) / len(points))
        coordinates.append(coordinate)
    return (coordinates[0], coordinates[1], coordinates[2])


def evenly_spaced[T](ordered: list[T], limit: int) -> list[T]:
    """Cap a sorted sample while retaining both extremes when possible."""
    if limit < 1:
        msg = "display limit must be positive"
        raise ValueError(msg)
    if len(ordered) <= limit:
        return ordered.copy()
    if limit == 1:
        return [ordered[len(ordered) // 2]]
    return [ordered[i * (len(ordered) - 1) // (limit - 1)] for i in range(limit)]


def _check_counts(metadata: Mapping[str, Any], visualization: Visualization3D, *, required: bool) -> None:
    """Match declared counts to the parsed mesh, allowing minimal legacy metadata."""
    for field, count in (("vertex_count", len(visualization.coordinates)), ("simplex_count", len(visualization.simplices))):
        if (required or field in metadata) and exact_integer(metadata.get(field), field) != count:
            raise ValueError(f"{field} must equal {count}")


def convex_hull_facets(data: JsonObject, visualization: Visualization3D) -> list[HullFacet]:
    """Require a v1 hull of the same 3D mesh, independent of export IDs and winding."""
    if data.get("schema") != "delaunay.convex_hull" or exact_integer(data.get("schema_version"), "hull schema_version") != 1:
        msg = "unsupported convex hull schema"
        raise ValueError(msg)
    if exact_integer(data.get("dimension"), "hull dimension") != 3:
        msg = "expected a 3D convex hull"
        raise ValueError(msg)
    _check_counts(data, visualization, required=True)
    records = data.get("facets")
    if not isinstance(records, list):
        _fail_type("convex hull export field 'facets' must be a list")
    if not records or exact_integer(data.get("facet_count"), "facet_count") != len(records):
        msg = "facet_count must match a nonempty facet list"
        raise ValueError(msg)
    facets: list[HullFacet] = []
    for record in records:
        if not isinstance(record, dict):
            _fail_type("convex hull facet record must be a JSON object")
        coordinates = record.get("coordinates")
        if not isinstance(coordinates, list) or len(coordinates) != 3:
            _fail_type("3D convex hull facets must contain three coordinate arrays")
        points = tuple(point3(value) for value in coordinates)
        facets.append((points[0], points[1], points[2]))
    boundary = Counter(tuple(sorted(visualization.coordinates[key] for key in face)) for face in visualization.boundary_faces)
    if Counter(tuple(sorted(facet)) for facet in facets) != boundary:
        msg = "convex hull facets do not match the triangulation boundary"
        raise ValueError(msg)
    return facets


def display_priority(point: Point3, limits: AxisLimits) -> tuple[float, float, float, float, float]:
    """Return a deterministic pseudo-random display priority from coordinates."""
    unit_point = normalized_point(point, limits)
    mixed = (unit_point[0] * 13.0 + unit_point[1] * 17.0 + unit_point[2] * 19.0) % 1.0
    centered_distance = math.fsum((coordinate - 0.5) ** 2 for coordinate in unit_point)
    return (abs(mixed - 0.5), centered_distance, unit_point[0], unit_point[1], unit_point[2])


def _edge_midpoint(edge: Edge, point_map: Mapping[str, Point3]) -> Point3:
    return _point_mean((point_map[edge[0]], point_map[edge[1]]))


def in_readme_cutaway(point: Point3, limits: AxisLimits) -> bool:
    """Return whether a point belongs to the documented README cutaway volume."""
    unit_point = normalized_point(point, limits)
    return 0.28 <= unit_point[0] <= 0.70 and 0.14 <= unit_point[1] <= 0.90 and 0.10 <= unit_point[2] <= 0.94


def select_readme_figure_geometry(
    visualization: Visualization3D,
    hull_facets: list[HullFacet],
    config: ReadmeFigureConfig,
) -> ReadmeFigureSelection:
    """Select deterministic cutaway geometry from validated CLI artifacts."""
    coordinates = visualization.coordinates
    limits = visualization.axis_limits
    ordered_hull = tuple(sorted(hull_facets, key=polygon_centroid))
    hull_vertices = tuple(sorted({point for polygon in ordered_hull for point in polygon}, key=lambda point: display_priority(point, limits)))
    boundary_polygons = tuple(tuple(coordinates[vertex_id] for vertex_id in face) for face in visualization.boundary_faces)

    internal_faces = faces_by_boundary_state(visualization.simplices, visualization.neighbors, boundary=False)
    cutaway_faces = [face for face in internal_faces if in_readme_cutaway(face_centroid(face, coordinates), limits)]
    cutaway_faces.sort(key=lambda face: display_priority(face_centroid(face, coordinates), limits))
    cutaway_polygons = tuple(tuple(coordinates[vertex_id] for vertex_id in face) for face in cutaway_faces[: config.internal_face_limit])

    cutaway_edges = [edge for edge in visualization.edges if in_readme_cutaway(_edge_midpoint(edge, coordinates), limits)]
    cutaway_edges.sort(key=lambda edge: display_priority(_edge_midpoint(edge, coordinates), limits))
    edge_segments = tuple((coordinates[left], coordinates[right]) for left, right in cutaway_edges[: config.edge_limit])
    points = tuple(sorted(coordinates.values(), key=lambda point: display_priority(point, limits))[: config.point_limit])
    return ReadmeFigureSelection(
        hull_polygons=ordered_hull,
        hull_vertices=hull_vertices,
        boundary_polygons=boundary_polygons,
        cutaway_polygons=cutaway_polygons,
        cutaway_edges=edge_segments,
        points=points,
        axis_limits=scaled_axis_limits(limits, config.axis_scale),
        total_internal_faces=len(internal_faces),
        total_edges=len(visualization.edges),
    )


def _palette_colors(pyplot: Any, count: int, *, stride: int, offset: int) -> list[tuple[float, ...]]:
    """Return a deterministic bright Matplotlib color cycle."""
    samples: list[tuple[float, ...]] = []
    for name, sample_count in (("tab20", 20), ("Set3", 12), ("Paired", 12)):
        colormap = pyplot.get_cmap(name)
        samples.extend(cast("tuple[float, ...]", colormap(index)) for index in range(sample_count))
    return [samples[(index * stride + offset) % len(samples)] for index in range(count)]


def _apply_axis_limits(axis: Any, limits: AxisLimits) -> None:
    """Apply equal-scale 3D limits to one Matplotlib axis."""
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])
    axis.set_zlim(*limits[2])
    axis.set_box_aspect((1.0, 1.0, 1.0))


def render_readme_figure(
    visualization: Visualization3D,
    hull_facets: list[HullFacet],
    output_path: Path,
    config: ReadmeFigureConfig,
) -> ReadmeFigureResult:
    """Render the deterministic quickstart cutaway and convex-hull preview."""
    selection = select_readme_figure_geometry(visualization, hull_facets, config)
    plotting = _readme_plotting_backend()
    background = "none" if config.transparent else "black"
    figure = plotting.pyplot.figure(figsize=(12.0, 6.0), facecolor=background)
    try:
        axes = [
            figure.add_subplot(1, 2, 1, projection="3d"),
            figure.add_subplot(1, 2, 2, projection="3d"),
        ]
        figure.subplots_adjust(left=0.055, right=0.945, bottom=0.11, top=0.89, wspace=0.08)
        triangulation_axis, hull_axis = axes

        for axis in axes:
            axis.set_facecolor(background)
            axis.set_axis_off()
            _apply_axis_limits(axis, selection.axis_limits)
            axis.set_proj_type("ortho")
            axis.view_init(elev=20.0, azim=37.0)

        hull_axis.add_collection3d(
            plotting.polygon_collection_3d(
                selection.hull_polygons,
                facecolors=_palette_colors(plotting.pyplot, len(selection.hull_polygons), stride=5, offset=1),
                edgecolors="#050505",
                linewidths=0.36,
                alpha=0.9,
                zsort="average",
            )
        )
        hull_axis.scatter(
            [point[0] for point in selection.hull_vertices],
            [point[1] for point in selection.hull_vertices],
            [point[2] for point in selection.hull_vertices],
            s=6.0,
            color="#ef4444",
            alpha=0.96,
            depthshade=False,
        )
        if selection.boundary_polygons:
            triangulation_axis.add_collection3d(
                plotting.polygon_collection_3d(
                    selection.boundary_polygons,
                    facecolors="#14b8a6",
                    edgecolors="#22d3ee",
                    linewidths=0.14,
                    alpha=0.045,
                    zsort="average",
                )
            )
        if selection.cutaway_polygons:
            triangulation_axis.add_collection3d(
                plotting.polygon_collection_3d(
                    selection.cutaway_polygons,
                    facecolors=_palette_colors(plotting.pyplot, len(selection.cutaway_polygons), stride=7, offset=3),
                    edgecolors="#060606",
                    linewidths=0.10,
                    alpha=0.18,
                    zsort="average",
                )
            )
        triangulation_axis.add_collection3d(
            plotting.line_collection_3d(
                selection.cutaway_edges,
                colors="#60a5fa",
                linewidths=0.20,
                alpha=0.21,
            )
        )
        triangulation_axis.scatter(
            [point[0] for point in selection.points],
            [point[1] for point in selection.points],
            [point[2] for point in selection.points],
            s=1.8,
            color="#f43f5e",
            alpha=0.32,
            depthshade=False,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=200, facecolor=figure.get_facecolor(), transparent=config.transparent)
        plotting.pyplot.show()
    finally:
        plotting.pyplot.close(figure)
    return ReadmeFigureResult(
        output_path=output_path,
        hull_facets=len(selection.hull_polygons),
        boundary_triangles=len(selection.boundary_polygons),
        internal_faces_drawn=len(selection.cutaway_polygons),
        total_internal_faces=selection.total_internal_faces,
        cutaway_edges_drawn=len(selection.cutaway_edges),
        total_edges=selection.total_edges,
        points_drawn=len(selection.points),
    )


def load_visualization_3d(path: Path) -> Visualization3D:
    """Parse a nonperiodic v1/v2 3D simplicial-complex visualization artifact."""
    data = load_json_object(path)
    metadata = _metadata(data)
    coordinates = _vertex_coordinates(data)
    simplices = _simplex_vertex_map(data)
    neighbors = _simplex_neighbor_map(data, simplices)
    _validate_references(coordinates, simplices, neighbors)
    visualization = Visualization3D(
        metadata=metadata,
        coordinates=coordinates,
        simplices=simplices,
        neighbors=neighbors,
        edges=unique_edges(simplices),
        boundary_faces=faces_by_boundary_state(simplices, neighbors, boundary=True),
        axis_limits=coordinate_axis_limits(list(coordinates.values())),
    )
    _check_counts(metadata, visualization, required=False)
    return visualization
