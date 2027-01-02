# Focused Prelude Reference

Use the narrowest prelude that matches the workflow. This keeps examples,
benchmarks, doctests, and integration tests clear about which part of the API
they exercise.

| Task | Import |
|---|---|
| Unified Pachner move workflow / local topology edits | `use delaunay::prelude::pachner::*` |
| Collection aliases and small buffers | `use delaunay::prelude::collections::*` |
| Deduplicate vertices or construct Euclidean, toroidal, or spherical Delaunay triangulations | `use delaunay::prelude::construction::*` |
| Decode, migrate, inspect, and verify versioned Delaunay checkpoints | `use delaunay::prelude::checkpoint::*` |
| Build, validate, query, or repair generic triangulations | `use delaunay::prelude::triangulation::*` |
| Construction telemetry, duplicate detection, trace sampling and allocation measurement (`count-allocations`) | `use delaunay::prelude::diagnostics::*` |
| Export stable simplicial-complex primitives | `use delaunay::prelude::export::*` |
| Validation policies, errors, reports, PL-manifold link errors, and Level 5 diagnostics | `use delaunay::prelude::validation::*` |
| Raw-TDS PL-manifold repair and restoration context | `use delaunay::prelude::repair::{repair_pl_manifold_tds, GlobalTopology, PlManifoldRepairConfig}` |
| Delaunay repair diagnostics and policies, including `DelaunayRepairPolicy` | `use delaunay::prelude::repair::*` |
| Delaunay refinement workflow | `use delaunay::prelude::delaunayize::*` |
| Hilbert ordering and quantization utilities | `use delaunay::prelude::ordering::*` |
| Incremental insertion diagnostics and result types | `use delaunay::prelude::insertion::*` |
| Post-construction vertex deletion errors and keys | `use delaunay::prelude::deletion::*` |
| Topological operation outcomes, repair decisions, and telemetry | `use delaunay::prelude::operations::*` |
| Work with payload traits or construct, stage, inspect, or validate low-level TDS values | `use delaunay::prelude::tds::*` |
| Points, periodic domains, simplex realizations, coordinate ranges, kernels, predicates, and geometric measures | `use delaunay::prelude::geometry::*` |
| Random points or triangulations for examples, tests, and benchmarks | `use delaunay::prelude::generators::*` |
| Read-only traversal, adjacency, ridge views, simplex barycenters, convex hulls, and comparison helpers | `use delaunay::prelude::query::*` |
| Point location and conflict-region algorithms | `use delaunay::prelude::algorithms::*` |
| Topological space helpers, topology traits, spherical point/metric backends, and lifted toroidal IDs | `use delaunay::prelude::topology::spaces::*` |
| Construct, edit, or inspect intrinsic triangle gluings with parallel edges | `use delaunay::prelude::topology::triangle_gluing::*` |
| Low-level topology validation, Euler characteristic helpers, manifold validators, and ridge queries | `use delaunay::prelude::topology::validation::*` |

The triangulation, Delaunayize, and validation preludes re-export
`RefinementError` and their stage-specific aliases. A failed consuming proof
promotion therefore remains recoverable without importing an unrelated
construction prelude.

Construction and generic triangulation errors share
`PeriodicQuotientFacetKeyDerivationFailure`. The payload is available from
`delaunay::construction`, the crate root, and both focused preludes so callers
can match periodic facet-key failures without importing implementation modules.

The TDS prelude exposes `TdsInvariantKind`, `TdsInvariantViolation`, and
`TdsValidationReport` for Levels 1–2. Structural report and diagnostic forwarding
methods on higher owners use these same local types. Import the whole-stack
`InvariantError`, `InvariantKind`, `InvariantViolation`, and
`TriangulationValidationReport` from the validation prelude; they are not TDS
exports. Higher-layer reports preserve local typed sources when composing them.

The Delaunayize prelude explicitly lists its builder, outcome, and error types.
It does not export the hidden `StrictDelaunayRefinement` and
`FlipRepairDelaunayRefinement` state markers. Prefer inferred builder states;
specialized annotations can name the markers through `delaunay::delaunayize`.

The query and generic triangulation preludes share `ConflictRegion`,
`ConflictSimplexView`, and `CavityBoundary`. These views retain the source
owner's borrow while exposing conflict simplices and parsed cavity facets.
Import `ConflictError` and point-location results from
`delaunay::prelude::algorithms` when composing that workflow.

The operations prelude intentionally overlaps the insertion prelude for
insertion result types. Use `insertion` for the complete insertion error/result
workflow and `operations` for cross-operation classification, repair decisions,
and suspicion telemetry.

The diagnostics prelude pairs `DuplicateDetectionCollector` with the
`DuplicateDetectionMetrics` snapshot returned by `snapshot()`. Both are
available with default features. Enable `diagnostics` for
`debug_print_first_delaunay_violation` and `count-allocations` for
`measure_with_result`.

The ordering prelude includes `CoordinateRange` and `CoordinateRangeError` so a
caller can parse bounds once and use the Hilbert `*_in_range` functions with
one import. These are the same types used by geometry and point generation.

Use `prelude::geometry` for `Kernel`, its `PeriodicTiePolicy`, and standalone
predicates such as `insphere`, `insphere_lifted` and `insphere_distance`.
Use `prelude::query` for traversal, hulls and comparisons of triangulations.
The [migration guide](../MIGRATING.md) lists the v0.8.6 import changes.

The topology-space prelude imports the space types directly. Import the
`euclidean`, `spherical` and `toroidal` modules from `delaunay::topology::spaces`
for qualified calls. The topology-validation prelude exposes the Euler
functions and the `euler` module for qualified calls. Import the low-level
`validation` module from `delaunay::topology::characteristics` to keep its name
distinct from the whole-stack `delaunay::prelude::validation` workflow.

The geometry and topology-space preludes intentionally share `ToroidalDomain`
and `ToroidalDomainError`. Both expose the canonical types from
`delaunay::geometry::periodic`, also available through `delaunay::geometry`.
One parsed domain can therefore serve simplex translation, periodic-span checks,
and `GlobalTopology::Toroidal` metadata without conversion or revalidation.

General vector norms use a direct `la-stack` dependency and `la_stack::Vector`.
The former `hypot` and `squared_norm` utility/prelude exports have been removed.
The geometry prelude retains `LaError` so callers can inspect backend causes
returned by Delaunay APIs; it does not export the internal vector alias.
The former `determinant` helper is also removed: call `Matrix::det()` for an
estimate, or `Matrix::det_sign_exact()` for an exact sign. The estimate preserves
numerical singularity errors instead of treating them as proof of a zero determinant.

## Policy

- Focused preludes should remain small, orthogonal, and purpose-specific.
- Import `jaccard_index`, `jaccard_distance`, `format_jaccard_report` and
  `JaccardComputationError` from `delaunay::prelude::query`. See the
  [v0.8.6 migration guide](../MIGRATING.md#jaccard-comparisons) for earlier `tds` imports.
- Do not use one focused prelude as a compatibility bucket for adjacent
  workflows.
- If a focused prelude becomes too broad or ambiguous, fix the taxonomy rather
  than preserving accidental breadth.
- The root `delaunay::prelude::*` remains available for quick experiments and
  exploratory tests.
- Repository examples and benchmarks should prefer focused preludes when one
  communicates the workflow clearly. Public Rustdoc code fences must use
  focused preludes rather than the root kitchen-sink import; the static test in
  `tests/tooling/test_rustdoc_imports.py` enforces that boundary while leaving
  explanatory prose free to mention `delaunay::prelude::*`.
- Raw bistellar flip primitives remain available through `delaunay::flips` for
  expert/debug workflows, but they are intentionally not part of a prelude.
- User-facing local move workflows should import
  `delaunay::prelude::pachner::*`.
