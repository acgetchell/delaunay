# Numerical Robustness Guide

Delaunay triangulation can be sensitive to floating-point roundoff when point
sets are near-degenerate (nearly coplanar/cospherical), contain extreme
coordinate magnitudes, or contain duplicates/near-duplicates.

This document summarizes the robustness tools available in this crate and how
to apply them. It intentionally complements
[`limitations.md`](limitations.md): that page describes the operational scope
and tested scale envelope, while this guide explains the numerical mechanisms
and input hygiene choices behind those limits.

For a runnable companion, see
[`examples/numerical_robustness.rs`](../examples/numerical_robustness.rs):

```bash
cargo run --release --example numerical_robustness
```

## Coordinate input model

The currently supported caller-visible coordinate scalar is `f64`. This is a
deliberate correctness boundary: the crate's linear algebra backend and
geometric predicates are designed around f64 fast filters with exact-arithmetic
fallbacks, while topology and manifold validation stay combinatorial where
possible.

Exact arithmetic is already part of the predicate pipeline, but exact
coordinates are not currently a public input type. If exact-coordinate input is
supported in the future, it should be introduced as an explicit documented
coordinate model/API rather than as arbitrary scalar genericity.

## Robustness toolbox

### Exact predicates (v0.7.1+)

Orientation and insphere predicates use staged evaluation:

1. **Certified fast filters** — orientation calls `la_stack::Matrix::det_sign_exact()`
   once. It filters homogeneous matrices up to order five internally.
   Relative in-sphere construction uses `la_stack::Interval` to enclose coordinate
   differences and squared norms before rounding can lose information, then
   `IntervalMatrix::det_sign()` for matrices of size at most 7 (D ≤ 6).
   Only a strictly positive or negative interval sign completes that fast path;
   zero, inconclusive bounds, and range failures continue to exact arithmetic.
2. **Exact sign** — ordinary finite matrices use
   `la_stack::Matrix::det_sign_exact`. Relative in-sphere construction instead
   converts the original binary64 coordinates to `la-stack`'s re-exported
   `BigRational` before subtracting or squaring, then passes that exact derived
   matrix to `la_stack::RationalMatrix::det_sign`. This distinction matters:
   sending already-rounded `f64` differences or squared norms to an exact
   determinant would only compute the exact sign of the wrong matrix.
3. **Exact ties and kernel policy** — `simplex_orientation` reports
   `DEGENERATE` for zero orientation. For a nondegenerate simplex, an exactly cospherical query
   gives `BOUNDARY` before symbolic tie-breaking.

A zero-orientation simplex has no unique circumsphere. For a nonvertex query, `insphere` and
`insphere_lifted` return a typed `DegenerateSimplex` error, which `FastKernel` propagates.
Only `insphere` short-circuits a vertex query to `BOUNDARY` before the orientation check.
`robust_insphere` conservatively reports `BOUNDARY` on zero orientation and has the
unsupported-dimension distance fallback described below. `AdaptiveKernel` breaks ties
with deterministic Simulation of Simplicity (SoS) in dimensions 1 through 6.
Invalid inputs and failed computations retain their typed errors.

The fast-filter analysis follows Shewchuk [1]. For orientation, la-stack
uses direct integer expansion through matrix order four and Bareiss
elimination [6] for larger orders. Symbolic tie-breaking follows Edelsbrunner
and Mücke [7]. The numbered entries are maintained in
[`REFERENCES.md`](../REFERENCES.md#inline-citation-keys).

**Dimension limits:** the stack-allocated matrix dispatch supports up to 7×7 matrices
(`MAX_STACK_MATRIX_DIM = 7`). This means:

- Orientation f64 filter: D ≤ 4 (the augmented matrix has size D+1 ≤ 5)
- Relative in-sphere interval filter: D ≤ 6 (matrix size D+1 ≤ 7)
- Exact orientation: D ≤ 6 (matrix is (D+1)×(D+1))
- Public exact-insphere / `ExactPredicates` support: D ≤ 6 (the relative lifted
  matrix is `(D+1)×(D+1)`)

For D ≥ 7, `robust_insphere` falls back to a distance-based classification and
preserves unresolved `BOUNDARY` results. Complete symbolic expansion shares the
D ≤ 6 exact support boundary. Treat D ≥ 7 triangulation as experimental;
explicit repair APIs are not available through the `ExactPredicates` gate there.
If the distance fallback fails, `CoordinateConversionError::InsphereFallbackFailed`
retains the exact-predicate dispatch failure in `exact_error` and exposes the
concrete `CircumcenterError` as its primary `source`.

### Robust predicates (`geometry::robust_predicates`)

Use `simplex_orientation` from `geometry::predicates` and `robust_insphere`
from `geometry::robust_predicates` to preserve exact degeneracy signals.
Both are available from `delaunay::prelude::geometry`. `robust_insphere` uses
a geometric fallback outside the supported exact insphere range. Symbolic
tie-breaking belongs to the `AdaptiveKernel` policy layered over exact predicates.

For D ≤ 6, `robust_insphere_checked` compares a successful `robust_insphere`
result with `insphere_distance`. Only opposite `INSIDE` and `OUTSIDE` results
produce `CoordinateConversionError::InsphereInconsistency`, which includes
both classifications and the input coordinates. If either result is
`BOUNDARY` or the distance calculation fails, the robust result stands.
For D > 6, the robust predicate already uses the distance method, so the
checked function skips the comparison.

If you already have a determinant classification for the same simplex and
query, call `verify_insphere_consistency(&simplex, &query, classification)`
to compare it with the distance method without repeating the determinant.
`ConsistencyResult::has_contradiction()` is true only for `Inconsistent`.
`Consistent` includes a completed comparison involving a boundary, while
`Unverifiable` means the distance calculation failed. Callers that need exact
agreement must compare the two successful classifications directly.

Most users won't call these functions directly; instead, select a kernel.

### Kernel selection (`geometry::kernel`)

Kernels control which predicate implementations are used by the triangulation algorithms:

- `AdaptiveKernel<T>` **(default)**: provably correct predicates with zero configuration
  in the supported exact dimensions. Uses filtered-exact arithmetic
  for orientation and insphere, and adds Simulation of Simplicity (`SoS`) so
  degenerate ties are broken deterministically. Orientation and insphere queries
  return ±1 rather than 0 for finite ordered inputs, including repeated
  coordinate values. Best choice for Delaunay triangulation. Implements
  `ExactPredicates` through D ≤ 6.
- `RobustKernel<T>`: exact-arithmetic predicates that preserve explicit
  `BOUNDARY`/`DEGENERATE` signals and offer a higher-dimensional distance fallback.
  Prefer this when your application needs to detect cospherical/coplanar/collinear
  configurations directly (SoS would mask these). Implements `ExactPredicates`
  through D ≤ 6.
- `FastKernel<T>`: lean filtered-exact predicates that preserve explicit
  `BOUNDARY`/`DEGENERATE` signals and require exact insphere support. Implements
  `ExactPredicates` through D ≤ 6.

### `ExactPredicates` marker trait (v0.7.3+)

The `ExactPredicates` marker trait identifies kernels whose `orientation` and
`in_sphere` predicates return the mathematically correct sign in the supported
dimension, including near-degenerate configurations. `AdaptiveKernel`,
`RobustKernel`, and `FastKernel` implement this trait through D ≤ 6.

The public `DelaunayRefinementBuilder` flip-repair workflow and point-driven
Delaunay builders require `K: ExactPredicates`. This is enforced at compile
time, preventing kernels without the supported exact-predicate contract from
entering construction or flip repair. Incremental insertion through the builder
retains that bound while it crosses the Levels 1–5 publication boundary.
Insertion into an already published owner can use its stored `Kernel`; exact
flip repair remains a separate, explicitly bounded operation.

Dimension-bound exactness is intentional: orientation and relative-coordinate
insphere have exact determinant support through D ≤ 6, which is also the
current `ExactPredicates` boundary.

`DelaunayTriangulationBuilder::new(&vertices).build()` and
`DelaunayIncrementalBuilder::new()` use `AdaptiveKernel`. To opt into a
different kernel for incremental construction, use
`DelaunayIncrementalBuilder::with_kernel(...)`.

```rust
use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
use delaunay::prelude::geometry::RobustKernel;

fn main() -> DelaunayResult<()> {
    let kernel = RobustKernel::<f64>::new();
    let vertices = [
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];

    let dt = DelaunayTriangulationBuilder::new(&vertices).build_with_kernel(&kernel)?;
    assert!(dt.is_valid_delaunay().is_ok());
    Ok(())
}
```

### Identity-based SoS perturbation via canonical vertex ordering

The `SoS` (Simulation of Simplicity) implementation assigns a distinct symbolic
coordinate perturbation ordered by slice position and coordinate index, then
computes the complete sparse determinant polynomial exactly. The first point in
the array gets the lowest-order perturbation terms. If different call sites present the
same vertex set in different orders, SoS tie-breaking can produce inconsistent
signs for the same geometric query — leading to flip cycles, invalid conflict
regions, or non-deterministic triangulations.

To eliminate this, **all kernel call sites canonically sort simplex vertices by
`VertexKey` identity** (`vk.data().as_ffi()`) before passing them to orientation
or insphere predicates. For a fixed simplex/query partition, this makes the
perturbation priority depend on stable keys rather than simplex storage order.
Reciprocal queries also need a consistent choice of query vertex; sorting the
simplex alone does not fix the perturbation when a different vertex becomes the
separate test point.

**Convention for contributors:**

- **Insphere calls:** sort all D+1 simplex vertices by `VertexKey` before calling
  `kernel.in_sphere()`. The test point is separate and not sorted.
- **Reciprocal flip queries:** evaluate one partition: k=2 uses the larger-key
  opposite vertex as the test point, and k=3 uses the largest-key triangle
  vertex. Do not combine separately perturbed reciprocal queries with an OR.
- **Orientation for facet comparison:** sort the D facet vertices by `VertexKey`;
  the extra vertex (opposite or query) is always appended last.
- **Orientation for degeneracy check:** sort all D+1 vertices by `VertexKey`.

Helper functions in `src/core/util/canonical_points.rs` implement these patterns:

- `sorted_simplex_points(tds, simplex)` — collects simplex vertices in canonical order
- `sorted_facet_points_with_extra(tds, facet_keys, extra)` — collects facet
  vertices in canonical order, then appends `extra` at position D

Both return typed `Result` values: `InvalidArity` identifies an unexpected vertex
count, and `MissingVertex` identifies a key that cannot be resolved in the TDS.

For a cospherical flip circuit whose D+1-vertex subsets are affinely independent,
these query choices keep the lowest-key vertex first in both directions. If its
first coordinate is `x` and the sphere center's first coordinate is `c`, the
leading lifted-height change is `2*(x-c)*epsilon + epsilon^2`. The relevant
cofactor is nonzero by affine independence. Even when the linear term vanishes,
the quadratic term precedes the next coordinate's perturbation, `epsilon^3`.
Thus the same vertex determines the tie in both directions. This argument is
specific to nondegenerate flip circuits; it does not replace feasibility checks
or establish arbitrary reciprocal-query equivalence for degenerate simplices.

When adding new kernel call sites, **always** use canonical ordering. Failure to
do so will re-introduce order-dependent SoS behavior.

### Transactional insertion, retries, and skips

Incremental insertion is transactional: if an insertion attempt fails, the triangulation is
rolled back to the pre-insertion state.

Retryable insertion failures use a deterministic signed displacement. The local scale is the
nearest representable vertex distance in the hint simplex when available, otherwise
the nearest representable distance across all vertices. The grid hint and the
local scale use `la-stack`'s scaled vector norm so a distance can remain usable
even when its square overflows or underflows. With no usable candidates the
retry scale defaults to 1.0. The scale has a floor of `1e-15`.

Each retry multiplies the base magnitude by ten. For zero-based axis `i`, multiply the
magnitude by `i + 1` and apply the deterministic sign. The default base magnitudes are

- attempt 1: `1e-7 × local_scale`
- attempt 2: `1e-6 × local_scale`
- attempt 3: `1e-5 × local_scale`

If all retries are exhausted, strict insertion APIs return an
`InsertionError` and the triangulation is unchanged. The explicitly named
best-effort API reports the same event as `InsertionOutcome::Skipped { .. }`
with telemetry.

**Note:** With the default `AdaptiveKernel`, SoS resolves most orientation degeneracies
symbolically, so perturbation retries are rarely needed. The primary remaining retryable
cases involve cavity/topology failures rather than predicate degeneracies.

The [insertion statistics example](USING_TRIANGULATIONS.md#builder-api-insertion-statistics)
shows how to check `stats.used_perturbation()` and inspect the cause of a skipped insertion.

### Flip-based repair and Delaunay verification (v0.7.3+)

`DelaunayTriangulation` runs flip-based repair passes to restore the local Delaunay property
after insertion. The primary pass uses the caller's kernel, matching the insertion path. If
that pass is non-convergent or fails its postcondition, insertion replays repair with
`RobustKernel` before returning an error. Each pass therefore uses one consistent predicate
policy; the robust replay is an explicit fallback attempt rather than an in-place predicate
override.

Since v0.7.3, the exact flip-repair boundary requires `K: ExactPredicates` at
compile time. `AdaptiveKernel`, `RobustKernel`, and `FastKernel` satisfy that
contract through D ≤ 6, so public conversion is available for each policy in
those dimensions.

To convert a Levels 1–4 triangulation explicitly, use the consuming workflow:

- `DelaunayRefinementBuilder::new(tri).repair_by_flips().build()`
- enable bounded rebuild recovery with
  `.repair_by_flips().fallback_rebuild(true).build()`

After construction or conversion, verify the Delaunay property via
`dt.is_valid_delaunay()`. Complete Euclidean point-set triangulations use a
fast local certificate when possible and otherwise fall back to the exact
global empty-circumsphere check.

For full-stack diagnostics (Levels 1-5), use `dt.validate()` or `dt.validation_report()`;
see `docs/construction_and_validation.md`.

### Exact circumcenter computation (v0.7.3+)

Circumcenter computation keeps ordinary well-conditioned systems on the
allocation-free `f64` LU path. For squared edge lengths `b` measured from the
first point, the pivot threshold is the larger of the absolute LU tolerance
and `sqrt(sqrt(f64::EPSILON) * max(b))`. For a right triangle with base
2²⁸ and height 5, adding 25 to the squared base rounds the increment to 32.
The height survives as a pivot, yet solving those rounded equations would
place the center 3.2 units above the base instead of 2.5. The threshold
guards against losing roughly half the significant bits of a squared height.
It guides fallback selection without certifying an error bound.

Several individually acceptable pivots can still hide affine dependence
after rounded subtraction. Let `M = sqrt(max(b))`. In dimensions 4 through 8
we also require the absolute LU determinant to exceed
`sqrt(f64::EPSILON) × M^D`. A smaller product or an overflow triggers an
exact solve. Above dimension eight we always use the exact solve.

The rank bound uses partial pivoting and fused updates in la-stack 0.6.1.
Write ε for binary64 machine epsilon. The absolute pivot floor of 10⁻¹²
keeps underflow errors smaller than εM for an accepted system. Multipliers
have magnitude at most one. Each update can at most double the largest
entry before rounding, so at step k (starting at zero) entries are bounded
by `2^(k+1) M`, allowing a factor of two for accumulated roundoff.
Each fused update or rounded multiplier times its pivot contributes at
most `2^(k+3) εM` to the residual in that entry. Summing these errors and
the initial edge subtraction bounds each entry of the difference between
the exact permuted edges and the reconstructed LU product by `2^(D+3) εM`.

Both matrices have row lengths below `2M`. Replace one row at a time and
apply Hadamard's inequality to each determinant difference. If the original
edges were singular, the absolute determinant of the product would be at most
`D × sqrt(D) × 2^(2D+2) × ε × M^D`. Through dimension three this is below
the product implied by the per-pivot threshold `2^-13 M`. Through dimension
eight it is below one tenth of the additional determinant threshold, leaving
room for rounding the pivot product and scale. This checks rank only.

When either rank check is inconclusive or substitution overflows, the cold path
converts the original point coordinates to `la-stack`'s re-exported
`BigRational`, forms every difference and squared-norm term rationally, and uses
`RationalMatrix::solve` with a `RationalVector` right-hand side. Only the final
center, including its exact translation back to the original frame, is rounded
to finite `f64` through `ExactF64Conversion::to_rounded_f64`. Unrepresentable
coordinates preserve the backend's typed error and failing component index.
Forming the system first in `f64` and passing it to an exact solver is
insufficient because cancellation may already have erased the affine offset the
solver is meant to recover.

For a subnormal circumradius, rounding each component of the exact offset
can erase the entire displacement. For example, in a right triangle whose
legs both have the least positive binary64 length `t`, both coordinates of
the center round from `t/2` to zero. The radius `t/√2` rounds to `t`.
The exact solve retains the squared length for this rounding decision.

See [upstream integration](dev/upstream_integration.md#numerical-operations)
for the division of work between geometric construction and exact arithmetic.

### Area and volume near the limits of binary64

Planar triangles and triangular facets in 3D use one or three projected
determinants, respectively. If their norm loses range or falls within the
collinearity tolerance, Delaunay rebuilds the edges from the original
coordinates with rational arithmetic. It compares the squared magnitude with
the squared tolerance before rounding the projected areas. For a subnormal
area with several nonzero projections, it compares the exact squared area
to the squared midpoint between adjacent binary64 values and rounds ties
to even. This preserves a small tilt that changes the last bit of the area.

For a positive subnormal volume or a computed inradius at or below the
smallest normal value, `inradius` rebuilds the edge matrix with exact
coordinates. This covers both loss of volume precision and a rounded
perimeter that moves the radius across a rounding midpoint.

Let `Aᵢ` be the measure of facet `i` and `hᵢ` the corresponding height.
Since `Aᵢ hᵢ = D V`, the inradius satisfies `1/r = Σ 1/hᵢ`. The barycentric
coordinate for vertex `i` changes from zero on that facet to one at the
vertex, so its gradient has length `1/hᵢ`. Rational solves give the exact
squared lengths. Integer square roots bound each length from below and above.
Refining these bounds until both reciprocal sums round to the same binary64
value avoids rounding the facets first. A radius that rounds to zero still
produces a typed error.

For full-dimensional 4D simplices, the Gram volume formula of
[Minemyer [10]](../REFERENCES.md#volume-computation-and-gram-matrix-methods)
gives `sqrt(det(G)) / 24`. The Gram determinant equals the square of
the homogeneous determinant. If that square overflows, rounds to zero or
becomes subnormal, Delaunay uses the absolute value of the 5×5 determinant
divided by 24. Reordering vertices preserves this unsigned volume.
The LDLT rank test still runs first. The fallback cannot bypass rejected
pivots or recover a Gram entry that overflowed during construction.

The same range problem affects full simplices above 4D and facets of
intrinsic dimension three or higher. Once LDLT accepts the pivots, a zero,
subnormal or overflowing product triggers an exact determinant of the
**rounded Gram matrix**. For intrinsic dimension `n`, the fallback divides
by `(n!)²` before rounding the square root to binary64. This preserves
representable measures even when their squares fall outside binary64 range.
The original edge differences and Gram entries still need to fit, and their
rounding can affect the numerical rank.

### Nearest visible hull facet

`ConvexHull::find_nearest_visible_facet` orders visible facets by Euclidean
distance to their centroids. A rounded centroid can reverse the ordering
when the coordinates have a large common offset. Each stored mean is rounded
once, so its two adjacent binary64 values enclose the exact coordinate.
Distances to the nearest and farthest points of that box bound the true
distance. The query rounds each subtraction and fused multiply-add outward.

Disjoint bounds settle the comparison. When they overlap or the squares
overflow, the query compares `‖Σᵢ (q − vᵢ)‖²` exactly from the query `q`
and original facet vertices `vᵢ`. The common denominator `D²` cancels.
An exact tie keeps the first visible facet. An unrepresentable displacement
or length still returns a distance error.

### Spherical arc lengths

An angle can round to zero while its arc length remains representable.
For example, a transverse offset of `2^-600` on a sphere of radius `2^600`
subtends about `2^-1200` radians. Projection preserves the offset by applying
the radius before the unit coordinate loses precision. For angles below
the smallest normal binary64 value and radii above one, the metric computes
the length from the scaled exterior product. The relative difference
between the angle and its sine is smaller than the square of the angle.
The result remains a floating-point approximation.

### Certified simplex-intersection separation

Standalone simplex-intersection queries support geometric dimensions through
D = 8. Their linear programs (LPs) use exact rational systems of order
up to `D + 2`, reaching order 10. Built-in exact predicates and SoS remain limited
to D ≤ 6. Provisional LP basis selection may use rounded floating-point
values. Certification always solves the original rational system. Exact
arithmetic stays in temporary geometric or LP state. Triangulations and
public certificates store no exact arithmetic state.

After the basis passes the pivot threshold, `Matrix::solve_direct` rounds each
component of a provisional pivot direction once for orders through five.
Larger bases use `Matrix::solve`. Both operate on the stored binary64 equations.
Shared-face separator refinement divides each ray by the two factors from
`norm_factors` separately. A finite nonzero ray can have a well-defined unit
direction even when its length exceeds the binary64 range.

Level 4 shared-vertex separation uses
`la_stack::Vector::dot_with_errbound` on the original coordinates. It reuses
the shared vertex's certified projection and outward interval thresholds to
prove that each non-shared projection clears the unit dual margin. No coordinate
difference is rounded before certification. Equality, an overlapping bound,
an unavailable certificate, or a range error continues to exact certification.

## Duplicate vertex handling

Duplicate or near-duplicate vertices are a common source of geometric
degeneracy: exact duplicates produce zero-volume simplices in the unperturbed
geometry. SoS can assign distinct symbolic perturbations to different vertex
identities even when their coordinates repeat, but that does not make
coincident vertices a valid realization. The crate rejects them before they can
undermine Pachner moves or Delaunay repair.

### Layer 1: Hilbert-sort preprocessing dedup (batch construction)

When vertices are inserted via batch construction
(`DelaunayTriangulationBuilder::new(&vertices).build()`,
`DelaunayTriangulationBuilder::new(&vertices).build_with_kernel(&kernel)`,
etc.) using the default
`InsertionOrderStrategy::Hilbert`, the
Hilbert ordering pass quantizes each coordinate to a fixed-width integer grid before
computing the space-filling curve index. After sorting, vertices that map to the same
quantized grid cell are adjacent. When `DedupPolicy` is enabled, a linear sweep
removes these duplicates; `DedupPolicy::Off` preserves them for insertion checks.

Moon et al. [8] provide the locality background, while the crate's index
calculation follows Skilling [9]; both entries are maintained in
[`REFERENCES.md`](../REFERENCES.md#inline-citation-keys).

The quantization resolution is `min(128/D, 31)` bits per coordinate, giving:

- 2D: 31 bits/coord → ~10⁻⁹ relative resolution
- 3D: 31 bits/coord → ~10⁻⁹ relative resolution
- 4D: 31 bits/coord → ~10⁻⁹ relative resolution
- 5D: 25 bits/coord → ~10⁻⁸ relative resolution

This layer is enabled only when Hilbert ordering is active and `DedupPolicy` is
`Exact` or an epsilon policy. Sorting takes O(n log n) time; the subsequent
deduplication sweep takes O(n) time and allocates an output vector while reusing
the quantized coordinates. Distinct coordinates in the same quantized grid cell
can be removed, so this step also coalesces near-duplicates at that resolution.

See `order_vertices_hilbert` (called from `order_vertices_by_strategy`) in
[`src/delaunay/construction.rs`](../src/delaunay/construction.rs).

### Layer 2: Per-insertion duplicate coordinate check

Every call to `insert_transactional` checks the incoming vertex against existing
vertices before attempting insertion. A local lookup requires a hash grid whose
cell size covers the tolerance and whose neighboring cells cover all candidates
even after rounding. If either check fails or the index is unavailable, insertion
scans every existing vertex.

On a torus, the Euclidean grid can miss a neighbor across a seam. Insertion
scans all sites and compares the exact squared minimum-image distance with
the squared tolerance. Translating a site by whole periods therefore cannot
turn a duplicate into a new vertex.
An admitted site keeps its UUID and payload. Insertion stores its equivalent
point in the fundamental domain when possible. If adding a period to a
negative remainder would round away information, it keeps the exact signed
remainder instead.

Insertion rejects distances at or below the tolerance. Epsilon preprocessing
uses the strict comparison `distance < epsilon`. For `f64`, the relative factor
for insertion is `1e-10`.
The actual tolerance is estimated from a nearby simplex span or local feature
scale, with a small ULP-scaled floor for translated coordinate systems.
For the resulting binary64 tolerance, Euclidean comparisons are exact on
stored coordinates. A strict gap on one axis proves separation. Otherwise
outward-rounded intervals bound the differences and their squared sum.
Overlapping bounds or overflow trigger an exact rational comparison from the
original coordinates, including when a rounded subtraction would produce a tie.

If a duplicate is detected, strict APIs return
`InsertionError::DuplicateCoordinates` and the triangulation is unchanged.
`insert_best_effort_with_statistics()` instead returns
`InsertionOutcome::Skipped { error: DuplicateCoordinates { .. } }` with skip
telemetry.

This layer catches duplicates that survive Hilbert dedup (e.g. when using
`InsertionOrderStrategy::Input`) and also protects single-vertex `insert_vertex()` calls.

See `duplicate_coordinates_error` in
[`src/triangulation/insertion.rs`](../src/triangulation/insertion.rs).

### Layer 3: Simplex-level coordinate uniqueness validation

As a post-hoc safety net, cumulative `Tds::validate()` (Levels 1–2) includes a Level 1
`SimplexCoordinateUniqueness` check. Distinct canonical vertex keys in one
simplex must have distinct stored coordinates. The check uses
`coords_equal_exact` with `OrderedFloat` (NaN-aware, +0.0 == -0.0).
The insertion check also detects near duplicates using a distance tolerance.

In a periodic quotient, a simplex can contain several images of one
canonical vertex. Those slots share stored coordinates. Each pair of
vertex key and lattice offset must be unique.

If violated, the error is
`TdsError::DuplicateCoordinatesInSimplex { simplex_id, vertex_keys,
vertex_uuids, coordinates }`, carrying the offending identities and coordinates.

See `validate_simplex_coordinate_uniqueness` in
[`src/core/tds/validation.rs`](../src/core/tds/validation.rs).

### User-facing dedup utilities

Import preprocessing helpers from `delaunay::prelude::construction`.

- `dedup_vertices_exact(&[Vertex])` — removes exact coordinate duplicates (O(n²))
- `dedup_vertices_epsilon(&[Vertex], tolerance)` reuses a `DedupTolerance` from
  construction. It discards a vertex only if its distance to a retained vertex
  is strictly below the threshold (O(n²)). Zero keeps even exact duplicates.
- `try_dedup_vertices_epsilon(&[Vertex], epsilon)` validates a raw threshold
  before the same scan and rejects negative, NaN, or infinite values.
- `filter_vertices_excluding(&[Vertex], &[Vertex])` — excludes vertices matching
  reference coordinates (e.g. an initial simplex)

These are useful when you need fine-grained control over deduplication before
construction, or when using a non-Hilbert insertion order.

### Choosing a `DedupPolicy`

`DedupPolicy` controls preprocessing, while per-insertion duplicate checks
(Layer 2) remain active under every policy. With Hilbert ordering, enabling a
policy also enables quantized deduplication (Layer 1).

- `DedupPolicy::Off` *(default)*: skip preprocessing deduplication, including
  Hilbert grid-cell removal, and rely on per-insertion checks (Layer 2).
- `DedupPolicy::Exact`: remove exact coordinate duplicates before ordering.
  With Hilbert ordering, the subsequent grid-cell sweep can also remove
  distinct coordinates at the quantization resolution.
- `DedupPolicy::try_epsilon(value)`: apply epsilon deduplication with the parsed
  tolerance before ordering, then apply grid-cell deduplication when using Hilbert.

Use `Off` when preprocessing should preserve the input vertices. Enable a policy
when duplicate-heavy input warrants preprocessing; choose a non-Hilbert order
if only the selected exact or epsilon equivalence should apply before insertion.

## Practical recommendations

- Start with the default `AdaptiveKernel` (`DelaunayTriangulationBuilder::new(&vertices).build()` /
  `DelaunayIncrementalBuilder::new()`).
  This handles near-degenerate configurations correctly out of the box.
- If you need explicit `BOUNDARY`/`DEGENERATE` signals (e.g. to detect and handle cospherical
  configurations yourself), switch to `RobustKernel`.
- Use finite, reasonably scaled coordinates. Extreme magnitudes and tiny local
  feature sizes are supported better than before, but they still increase exact
  arithmetic and duplicate-detection costs.
- Use `FastKernel` for explicit degeneracy signals within the exact range.
- For unpublished batch construction, `ConstructionOptions::with_batch_repair_policy(...)`
  can schedule `DelaunayRepairPolicy::EveryN` with a nonzero insertion interval
  instead of the default `EveryInsertion` policy. Final repair and Level 5
  certification remain mandatory before publishing the owner. Direct insertion
  into a published owner preserves its validity: required repair must succeed,
  or Level 5 must pass without it, otherwise the insertion rolls back.
  Validation cadence is a separate, non-mutating policy; it does not permit
  temporarily invalid published owners.
  The consuming `DelaunayRefinementBuilder` flip-repair workflow
  is available through D ≤ 6 because `FastKernel` carries the
  dimension-bounded exact predicate proof.
- If you see retryable insertion errors, frequent perturbation retries, or skipped vertices,
  preprocess your input (dedup / rescale if appropriate).
- Treat `InsertionOutcome::Skipped { .. }` from the best-effort API as an expected outcome on
  pathological data; decide at the application level whether to drop the skipped point,
  perturb or rescale your point set, or re-run with a different kernel.

## Current limitations

- **Orientation performance in D = 5–6:** the direct determinant fast filter
  used by `simplex_orientation` is available through D = 4. Dimensions 5–6
  always use exact Bareiss arithmetic. The relative in-sphere determinant has
  an interval filter through D = 6, although its orientation sub-predicate
  still follows the orientation limits.
- **D ≥ 7 exact repair:** the public exact-insphere / `ExactPredicates` repair
  contract stops at D ≤ 6.
  See [`limitations.md`](limitations.md) for the current dimension envelope.
- **Non-finite input:** coordinate construction rejects non-finite values with
  typed errors. An unavailable floating-point certificate requests exact
  fallback; it does not by itself imply `BOUNDARY` or `DEGENERATE`.

Historical investigation notes live in `docs/archive/`.
