# Coherent Orientation Technical Specification

This document describes the current coherent-orientation machinery in the
`delaunay` crate. It is an implementation-focused companion to
[`invariants.md`](invariants.md), which gives the broader mathematical rationale
for the library's topological and geometric invariants.

- `invariants.md` explains the whole invariant model: simplicial complexes,
  PL-manifold checks, Delaunay validation, and convergence rationale.
- `orientation_spec.md` documents one invariant in detail: how simplex orderings,
  facet parity, and geometric signs are maintained in the implementation.

## Orientation Invariants

The crate maintains three related but distinct orientation properties.

### Intrinsic PL Orientability

Level 3 intrinsic orientability asks whether shared-facet parity
constraints admit any coherent assignment, independently of the orderings
currently stored in the TDS. For pure 2D and 3D complexes,
`Triangulation::orientation_witness()` returns an opaque, source-bound
`OrientationWitness` when such an assignment exists and reports
`TriangulationValidationError::NonOrientable` for a parity obstruction.
PL-manifold Level 3 validation includes this check in those dimensions.
Periodic quotient facets contribute the same parity constraints after lifted
`(vertex, offset)` identities are normalized by a common translation.

### Coherent Combinatorial Orientation

At the TDS layer, neighboring simplices must induce compatible orientations on their
shared facet. This is a structural invariant over stored vertex orderings and
neighbor slots; it does not require coordinate predicates.

Implementation entry points:

- [`Tds::is_coherently_oriented`](../src/core/tds/validation.rs) returns `true` when all
  ordinary and periodic adjacent simplex pairs satisfy the facet-parity convention.
- `Tds::validate_coherent_orientation()` is called by `Tds::is_valid()` and by
  `Tds::validation_report()` as `TdsInvariantKind::CoherentOrientation`.
- `TdsError::OrientationViolation` reports the first incoherent adjacent pair,
  including both facet orderings and the observed/expected permutation parity.
- `Tds::normalize_coherent_orientation()` computes a BFS flip assignment over
  each connected component and swaps vertex slots `0 <-> 1` for simplices that must
  flip.

Periodic image-point triangulations compare lifted facet identities after
subtracting a deterministic common offset. This makes parity independent of
lattice representative. A self-neighbor must resolve to one distinct matching
local facet occurrence with a reciprocal identification. A missing or ambiguous
mirror occurrence, or a contradictory quotient constraint, fails explicitly;
the source facet cannot serve as its own implicit mirror.

### Positive Geometric Simplex Orientation

At the `Triangulation` layer, stored simplices are promoted toward the positive
geometric orientation convention using exact orientation predicates. This is a
coordinate-dependent invariant.

Implementation entry points:

- `Triangulation::is_valid_realization()` certifies positive orientation and
  nondegeneracy as Level 4 affine-chart realization invariants.
- `Triangulation::validate_local_realization_orientation()` applies the same
  sign and degeneracy checks to an insertion or repair scope.
- `Triangulation::validate_geometric_simplex_orientation()` evaluates each simplex
  in its active chart and rejects negative signs as
  `TriangulationRealizationValidationError::NegativeSimplexOrientation`.
- `Triangulation::normalize_and_promote_orientation()` first runs
  coherent-orientation normalization, then canonicalizes the global sign, then
  performs a bounded per-simplex promotion fallback for near-degenerate edge cases.
- `Triangulation::canonicalize_local_positive_orientation()` is used on
  newly inserted simplices so incremental insertion does not leave negative simplices in
  the mutation frontier.
- `Triangulation::validate_geometric_nondegeneracy()` is stricter: it rejects
  zero-determinant simplices. Explicit user-provided simplex construction calls this
  after structural/topological validation.

`validate_geometric_simplex_orientation()` rejects negative signs, but it does not
treat an exact zero determinant as a sign mismatch. That distinction matters:
construction and explicit-builder paths reject truly degenerate initial or
user-provided simplices, while some repair paths can encounter near-degenerate
intermediate simplices where coherent combinatorial orientation remains the primary
safety property.

## Mathematical Background

A `D`-simplex with vertices `v_0, v_1, ..., v_D` has an orientation determined
by the sign of the homogeneous determinant:

```text
| x_0,0  x_0,1  ...  x_0,D-1  1 |
| x_1,0  x_1,1  ...  x_1,D-1  1 |
|  ...    ...   ...    ...     1 |
| x_D,0  x_D,1  ...  x_D,D-1  1 |
```

- Positive orientation: determinant > 0.
- Negative orientation: determinant < 0.
- Degenerate orientation: determinant = 0.

Swapping any two vertices flips the orientation sign. Even permutations preserve
the sign; odd permutations reverse it.

For ordinary coordinates, canonicalization and validation use
[`simplex_orientation`](../src/geometry/predicates.rs).
Periodic image-point charts use the exact sum of each canonical coordinate
and its integer offset times the period. Rounding that sum before testing
orientation can turn a nonzero determinant into zero after a common shift.
Level 4 can use the ordinary predicate when every lifted coordinate is exact.
`AdaptiveKernel::orientation()` applies Simulation of Simplicity
([Edelsbrunner and Mücke, [7]](../REFERENCES.md#inline-citation-keys)) and may
return a deterministic ±1 for degenerate finite inputs. Simplex orientation
maintenance needs the true geometric sign, including `DEGENERATE`, so it uses
the geometric predicates directly and bypasses SoS.

Dimension notes:

- The f64 fast filter is available through D ≤ 4 (matrix size D+1 ≤ 5).
- Exact orientation determinants are available through D ≤ 6 because the
  orientation matrix is `(D + 1) × (D + 1)` and the stack-matrix limit is 7×7.
- The routine triangulation envelope remains 2D through 5D; see
  [`limitations.md`](limitations.md) for scale and predicate limits.

## Facet-Parity Convention

For adjacent simplices, the shared facet is represented by the vertex ordering
obtained from each simplex after omitting the opposite vertex slot.

Each omitted vertex contributes a sign to the induced boundary orientation.
The facet orders must differ by an odd permutation when the two omitted slots
have the same parity and by an even permutation otherwise.

```rust
let expected_odd_permutation = |facet_idx: usize, mirror_idx: usize| {
    facet_idx % 2 == mirror_idx % 2
};
assert!(expected_odd_permutation(0, 2));
assert!(!expected_odd_permutation(1, 2));
```

`Tds::facet_permutation_parity()` computes:

- `observed_odd_permutation`: whether the permutation from the first simplex's
  facet ordering to the neighbor simplex's facet ordering is odd.
- `expected_odd_permutation`: the parity required by the facet-index convention.
- `currently_coherent`: whether the observed and expected parities match.

For ordinary Euclidean simplices, facet identities are just `VertexKey`s in
simplex-local order. For periodic simplices, the helper can build lifted identities
`(VertexKey, offset)`, normalize offsets by a deterministic anchor, and compare
them when a periodic-aware caller needs lifted facet identity.

## Implementation Map

### TDS Layer

`src/core/tds/validation.rs` owns the combinatorial invariant:

- `TdsError::OrientationViolation`
- `TdsInvariantKind::CoherentOrientation`
- `Tds::is_coherently_oriented()`
- `Tds::normalize_coherent_orientation()`
- `Tds::validate_coherent_orientation_for_simplices(simplices)`
- `Tds::facet_permutation_parity(...)`
- `permutation_odd(...)` in `src/core/util/permutation.rs`

`Tds::normalize_coherent_orientation()` walks each connected component of the
simplex-neighbor graph. It assigns a boolean "flip this simplex" state by propagating
facet-parity constraints. If it finds contradictory constraints, it returns
`TdsError::ContradictoryOrientationConstraints` with both simplex UUIDs;
otherwise it swaps vertex slots `0` and
`1` in every simplex assigned `true`.

`Tds::is_valid()` includes coherent orientation as a Level 2 Combinatorial Consistency check
after simplex vertex keys, duplicate simplices, facet sharing, and neighbor consistency
have been validated. The validation report records it as
`TdsInvariantKind::CoherentOrientation`.

### Triangulation Layer

`src/triangulation/` owns geometric sign handling:

- Initial simplex construction calls `simplex_orientation`, rejects
  `DEGENERATE`, and swaps two vertex keys when the sign is negative.
- Incremental cavity filling inserts new simplices, then calls
  `canonicalize_local_positive_orientation(&new_simplices)`.
- Local insertion validation calls both
  `tds.validate_coherent_orientation_for_simplices(simplices)` and
  `validate_local_realization_orientation(simplices)`.
- Whole-triangulation topology validation runs `validate_topology_core()`;
  geometric sign belongs to Level 4 realization validation.
- Explicit combinatorial construction normalizes orientation, validates TDS
  structure, validates topology, and then calls
  `validate_geometric_nondegeneracy()` before enforcing the Delaunay property.

The geometric orientation path is exact-sign based and kernel-independent. It
does not use `Kernel::orientation()` because that method may apply SoS depending
on the selected kernel.

### Flip Operations

`src/core/algorithms/flips/engine.rs` owns flip orchestration and orientation
policy definitions, while `src/core/algorithms/flips/orientation.rs` provides
the orientation helpers used during bistellar flips:

- `apply_bistellar_flip_with_k_raw()` runs additional coherent-orientation guards
  before and after the trial mutation in debug builds. Failures return typed
  `CoherentOrientationViolation` context/mutation errors.
- Candidate replacements use the same chart and exact orientation sign as
  stored simplices. Periodic replacements retain their canonical coordinates
  and aligned offsets through both preflight and repair checks.
- `Orientation::DEGENERATE` becomes `FlipError::DegenerateSimplex`.
- `Orientation::NEGATIVE` swaps two vertex slots before insertion.
- `orient_replacement_simplices()` chooses replacement-simplex parity from the oriented
  cavity boundary and internal replacement-simplex adjacencies.
- `ReplacementOrientationPolicy::RequirePositive` validates positive geometric
  orientation for Delaunay-repair replacement simplices.
- The flip commits only after full-TDS or local-cavity validation succeeds.

Kernels supply the Delaunay violation predicates that drive repair.
Replacement orientation is independent of the selected kernel.

### Builder Paths

`src/delaunay/builder.rs` normalizes explicit and periodic construction:

- `try_from_vertices_and_simplices(...)` validates user-provided simplex specs
  before storage, assembles the TDS, calls `normalize_and_promote_orientation()`,
  validates TDS structure/topology, rejects geometrically degenerate simplices,
  and then enforces the Delaunay property.
- `.try_toroidal([..])` builds an image-point triangulation and then runs
  orientation normalization, lifted geometric orientation validation, final
  Levels 1-3 topology validation, Level 4 realization validation in periodic
  covering-space charts, and final Level 5 Delaunay-predicate validation before returning
  the quotient triangulation.

## Degenerate Simplices

Degeneracy handling depends on context:

- Initial simplex construction rejects `Orientation::DEGENERATE`.
- Explicit user-provided simplices are rejected by
  `validate_geometric_nondegeneracy()`.
- Flip replacement simplices are rejected as `FlipError::DegenerateSimplex`.
- `validate_geometric_simplex_orientation()` does not reject zero determinants by
  itself; it only rejects negative signs. This allows topology diagnostics and
  repair paths to distinguish "wrong sign" from "geometrically collapsed."
- `is_valid_realization()` rejects both negative and zero determinants through
  distinct typed Level 4 errors.

When adding a new construction or mutation path, decide explicitly whether a
zero determinant should be rejected immediately, allowed temporarily for repair,
or surfaced through a typed validation error.

## Testing

Focused orientation coverage lives in:

- [`tests/proptest_orientation.rs`](../tests/proptest_orientation.rs): property
  tests for construction coherence, serialized tamper detection, and incremental
  insertion coherence.
- [`tests/triangulation_builder.rs`](../tests/triangulation_builder.rs):
  explicit construction normalizes incoherent user simplex orderings.
- [`tests/regressions.rs`](../tests/regressions.rs): regression coverage for the
  4D bulk-repair orientation cleanup that previously left negative simplices.
- Unit tests inside `src/core/tds/validation.rs` and the focused modules under
  `src/core/algorithms/flips/`: parity helpers, coherent-orientation
  validation, normalization behavior, and flip replacement orientation.

## Performance Notes

Orientation maintenance is deliberately scoped:

- Full coherent-orientation validation is O(simplices × D³): each simplex has O(D)
  facets, each facet parity check uses O(D²) inversion counting.
- Local mutation paths validate only the simplices touched by insertion or repair
  when they can do so safely.
- Geometric sign checks use exact predicates and can be much more expensive than
  raw f64 orientation on near-degenerate inputs, especially for D ≥ 5 where the
  f64 fast filter is unavailable.
- Debug assertions around flips compile out in release builds, but the actual
  replacement-simplex orientation checks are part of correctness and remain active.

Do not add full-TDS orientation validation inside hot loops unless the caller is
explicitly requesting validation or diagnostic output.

## Contributor Checklist

When adding or changing a path that creates, removes, rewires, or reorders simplices:

- Preserve simplex-local vertex/neighbor/periodic-offset slot alignment when
  swapping vertex slots.
- Use the exact periodic image predicate for lifted charts and
  `simplex_orientation` for ordinary coordinates when checking geometric
  simplex sign or degeneracy.
- Normalize coherent orientation after assembling simplices whose relative parity is
  not already fixed by construction.
- Validate the local mutation frontier with
  `validate_coherent_orientation_for_simplices` and geometric orientation checks
  when the path can avoid a full-TDS scan.
- Use typed errors: `TdsError::OrientationViolation` for combinatorial
  incoherence, `TriangulationRealizationValidationError::NegativeSimplexOrientation` for negative geometric
  simplices, `FlipError::NegativeOrientation` for inverted flip replacements,
  and `FlipError::DegenerateSimplex` for degenerate flip replacements.
- Add tests that tamper with simplex orderings or exercise the new mutation path in
  at least the dimensions affected by the change.

## References

- CGAL Triangulation documentation:
  <https://doc.cgal.org/latest/Triangulation/index.html>
- Orientation predicates: [`src/geometry/predicates.rs`](../src/geometry/predicates.rs)
  and [`src/geometry/robust_predicates.rs`](../src/geometry/robust_predicates.rs)
- TDS orientation implementation: [`src/core/tds/validation.rs`](../src/core/tds/validation.rs)
- Geometric orientation promotion: [`src/triangulation/orientation.rs`](../src/triangulation/orientation.rs)
- Flip replacement orientation: [`src/core/algorithms/flips/orientation.rs`](../src/core/algorithms/flips/orientation.rs)
- Permutation parity: <https://en.wikipedia.org/wiki/Parity_of_a_permutation>
