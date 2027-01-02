# Diagnostics

Use typed errors and validation reports for failures, telemetry and counters
for measurements, and filtered traces to inspect individual operations.

## Diagnostic Surfaces

The crate exposes two kinds of diagnostics.

Always available:

- `validate()` and `validation_report()` for cumulative Levels 1-5 validation.
- `delaunay::prelude::validation::delaunay_violation_report`,
  `DelaunayViolationReport`, and `DelaunayViolationDetail` for Level 5 scans.
- Typed construction, insertion, validation, topology, and repair errors.
- Repair diagnostics attached to non-convergence and repair-neighbor failures.
- Batch results in `delaunay::prelude::construction::ConstructionStatistics`
  and telemetry in `delaunay::prelude::diagnostics::ConstructionTelemetry`.

Feature-gated with `diagnostics`:

- `debug_print_first_delaunay_violation`.
- `ConflictRegion::number_of_missed_simplices`.
- Extra test/debug tracing in selected integration tests and debug harnesses.

The `diagnostics` feature does not change triangulation construction,
validation, repair, or query semantics. It only compiles in additional
inspection tools.

Examples that derive `thiserror::Error` assume the example crate includes
`thiserror`; run `cargo add thiserror` alongside `delaunay` when copying those
snippets into an application.

## Commands

Use the repository recipe for the standard diagnostics harness:

```bash
just test-diagnostics
```

Run the diagnostics example:

```bash
cargo run --release --features diagnostics --example diagnostics
```

Run a diagnostics-enabled test directly:

```bash
cargo test --test circumsphere_debug_tools --features diagnostics -- --nocapture
```

In downstream application code:

```toml
[dependencies]
delaunay = { version = "0.8.5", features = ["diagnostics"] }
```

## Validation Reports

For most validation work, start with the always-available APIs:

```rust
use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    assert!(dt.validate().is_ok());
    let report = dt.validation_report();
    assert!(report.is_ok());
    Ok(())
}
```

Use `validate()` to stop at the first failure. Use `validation_report()` to
collect multiple failures in one pass. For example, if UUID-to-key mappings
are inconsistent, `dt.validation_report()` returns the Level 1–2 diagnostics
collected so far and skips Levels 3–5. Revalidate after each repair to
uncover any remaining violations.

Layer-local diagnostics follow a standard naming pattern:

- `is_valid()` for unambiguous element/TDS owners, and `is_valid_*` for
  higher-level owners with multiple validation layers.
- `*_diagnostic`: first actionable repair/retry diagnostic for that layer.
- `*_report` collects diagnostics for that layer until a failure blocks further checks.

Orientation failures retain their owning layer. Level 2 stored-ordering
incoherence is reported as `TdsError::OrientationViolation`; Level 3 intrinsic
orientability is queried with `Triangulation::orientation_witness()` and reports
`TriangulationValidationError::NonOrientable` for a contradictory 2D/3D parity
system. Level 4 positive geometric orientation remains part of the realization
diagnostic/report surface below.

For Level 4 realization failures specifically, use
`dt.as_triangulation().realization_diagnostic()` for the first repair-oriented
failure and `dt.as_triangulation().realization_report()` for all checkable
realization failures. These report invalid simplices or simplex pairs with
simplex keys, simplex UUIDs, offending vertex keys, and offending vertex UUIDs.
That key-oriented payload is the intended starting point for explicit rollback,
vertex deletion, or future repair workflows; the report itself is pure and does
not mutate the triangulation.

## Construction Telemetry

Construction statistics expose aggregate insertion and repair behavior for batch
construction workflows. Telemetry is intentionally coarse enough to be useful in
release-mode characterization without turning every insertion into a trace.

Useful fields include:

- skipped duplicate and degeneracy counts
- representative skipped-vertex samples
- insertion, locate, conflict-region, and cavity counters
- local repair timings and slow repair samples
- final topology and Delaunay validation timings

For large-scale reproducible diagnostics, prefer the documented debug recipes in
[`benches/README.md`](../benches/README.md) and
[`docs/dev/debug_env_vars.md`](dev/debug_env_vars.md).

## Delaunay Violation Reports

Use `delaunay_violation_report` when you want key-based data about Level 5
empty-circumsphere violations:

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, vertex,
};

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    let report = dt.delaunay_violation_report(None)?;
    assert!(report.is_valid());
    Ok(())
}
```

Reports store `SimplexKey` and `VertexKey` values rather than copying every
coordinate. This keeps diagnostics compact and lets callers recover coordinates,
UUIDs, or attached data from the original triangulation through key-based
queries such as `dt.simplex(key)`, `dt.vertex(key)`, and
`dt.simplex_vertices(key)`.

Useful fields:

- `number_of_vertices`, `number_of_simplices`: size of the inspected TDS.
- `checked_simplices`: number of requested simplices considered by the scan.
- `violating_simplices`: all simplices that violate the Delaunay property.
- `violation_details`: per-violation repair seeds with the simplex vertices,
  neighbor slots, and one offending external vertex when identified.
- `first_violation()`: borrowed view of the first `violation_details` entry,
  avoiding a duplicate stored detail that could drift from the aggregate report.

## Tracing Output

With the `diagnostics` feature enabled, call
`dt.debug_print_first_delaunay_violation(None)` on the triangulation in the
[violation report example](#delaunay-violation-reports) to trace the first failure.

Select `delaunay::validation::violation` at DEBUG for counts, the first
violating simplex and witness keys, and neighbor slots. TRACE adds coordinates
for that simplex and its witness. Clean reports emit no geometry. Use the
structured report above to inspect additional violations.

## Conflict Region Cross-Checks

The public conflict region already contains the conflicts found by a full
scan. With `diagnostics`, `ConflictRegion::number_of_missed_simplices`
repeats the neighbor traversal from the stored start simplex and counts
stored conflicts it fails to reach. For example, a disconnected conflict
can contribute one to this count while still appearing in the region.
The method returns `Result<usize, ConflictError>` so a failed lookup or
predicate propagates to the caller.

Enable `delaunay::verify::conflict` at TRACE to see counts and the first
16 missed keys from this explicit query. Each sample reports whether a
neighbor was in the traversal. Changing the filter during insertion leaves
the traversal and predicate calls unchanged.

## Tracing and Metrics

Your application chooses the subscriber. For a repair investigation,
start with `delaunay::repair::summary` at DEBUG. Add
`delaunay::repair::facets` at TRACE to see vertex coordinates on
unresolved facets. For example, a harness using `EnvFilter` can read
`RUST_LOG=warn,delaunay::repair::summary=debug,delaunay::repair::facets=trace`.

Use `delaunay::diagnostics::TraceOptions::scope` for sampling and
`delaunay::diagnostics::DuplicateDetectionCollector::scope` for duplicate
checks. A collector works independently of logging. See the
[target and sampling reference](dev/debug_env_vars.md) for defaults,
thread ownership and examples.

## Property-Test Failures

[Reproduce the failing property](../tests/README.md#running-and-reproducing-properties)
with its seed and minimized input. Inspect the typed error or validation report
first. Enable the `diagnostics` feature or the tracing targets above if you need
more detail about the failing operation.
