# Tracing and Diagnostic Controls

The library emits structured `tracing` events. Applications, tests and benchmarks
install their own subscribers. A subscriber can use `RUST_LOG`, or the caller
can choose targets directly as in [Flip Repair](#flip-repair). For example,
`RUST_LOG=warn,delaunay::repair::summary=debug` keeps ordinary warnings and
adds one summary per repair attempt in a harness that reads `RUST_LOG`.

Use a scoped subscriber to isolate a synchronous call, or filter by operation
span when sharing a subscriber. A target alone selects every matching call.
DEBUG reports decisions, error categories and object keys. TRACE may include
coordinates and nested errors. Choose a suitable destination before enabling it.
The typed error retains its witness even with tracing disabled.

This crate uses structured `tracing` events. Subscriber checks for timed phases
and multi-event snapshots cannot detect a downstream `log`-only consumer.
If an application enables the optional `tracing` to `log` fallback, installing
even a temporary subscriber can disable that fallback process-wide. Run such
probes in a separate process.

Unit, integration and property tests use
[`test_tracing`](../../src/tests/tracing_support.rs). Keep its guard
alive for the operation. Dropping it restores the caller's subscriber,
including on unwind. Worker threads need their own scope.

Tracing does not change algorithm selection or error propagation. For a
separate point-location walk, call `locate_with_stats` without a hint. To
compare local and global neighbor repair in a regression, invoke each helper
on a separate copy of the fixture. See the
[Rust guidelines](rust/reference.md#logging-and-diagnostics).

## Contents

- [Construction & Insertion](#construction--insertion)
- [Point Location](#point-location)
- [Conflict Region](#conflict-region)
- [Cavity & Hull](#cavity--hull)
- [Orientation](#orientation)
- [Neighbor Wiring](#neighbor-wiring)
- [Flip Repair](#flip-repair)
- [Predicates & Validation](#predicates--validation)
- [Point Generation](#point-generation)
- [Sampling and Metrics](#sampling-and-metrics)
- [Large-Scale Debug Test Harness](#large-scale-debug-test-harness)
- [Proptest Configuration](#proptest-configuration)
- [Benchmarks](#benchmarks)

## Construction & Insertion

| Target | Level | Evidence |
|---|---|---|
| `delaunay::construction` | DEBUG | Seeded completion repair and final topology validation timings |
| `delaunay::dedup` | DEBUG | Strict distance threshold decisions |
| `delaunay::insertion` | DEBUG / TRACE | Retry decisions in debug builds. TRACE adds insertion spans, index, UUID, coordinates, timing and outcome. |
| `delaunay::bulk_progress` | DEBUG | Periodic progress after the initial simplex and a final sample |
| `delaunay::bulk_retry` | DEBUG / TRACE | DEBUG reports seeds, outcomes and failure categories. TRACE adds errors that may contain coordinates. |
| `delaunay::retryable_skip` | DEBUG | Retryable conflict skips with attempt and rollback counts |

## Point Location

The `delaunay::locate` target at TRACE reports the mode, hint and query
point for each walk. Debug builds add walk length and fallback details
for the walk insertion already performed.

## Conflict Region

Debug builds expose `delaunay::conflict` at TRACE for the DFS frontier and
per-simplex classifications. Use `delaunay::progress::conflict` at DEBUG for
periodic counts and elapsed time. With the `diagnostics` feature, explicitly
call `ConflictRegion::number_of_missed_simplices` to compare the traversal
with the full query. The `delaunay::verify::conflict` target at TRACE records
the comparison. Enabling it during insertion performs no additional scan.

## Cavity & Hull

- `delaunay::cavity_reduction` at TRACE follows a failed extraction through
  subsequent reduction attempts. `delaunay::ridge_fan_dump` at TRACE shows the
  ridge, participating boundary facets and extra simplices. Both work in release.
  Reduction events include at most 12 conflict keys and report the omitted count.
- In debug builds, `delaunay::cavity` at TRACE details extraction, filling and
  wiring. `delaunay::hull` at DEBUG summarizes visibility. TRACE adds query
  coordinates, facet orientations and exterior insertion details.

## Orientation

In debug builds, `delaunay::orientation` at TRACE reports the swap and
degeneracy counts observed during canonicalization and samples the first
three negative orientations. No predicates are replayed.

## Neighbor Wiring

In debug builds, use `delaunay::neighbors` at DEBUG for seed counts and the
number of distinct live simplices before local repair. TRACE reports reciprocal pointers
and `delaunay::ridge_link` at TRACE for witnesses from ridge-link validation.
Request validation explicitly when an additional audit is needed.

## Flip Repair

The `delaunay::repair::facets` target at `DEBUG` reports skipped flips, degeneracy and unresolved k=2 facets.
At `TRACE` it also records the vertex keys and coordinates of both faces for
each unresolved k=2 facet. The returned error always identifies the facet.

An application using `tracing-subscriber` can select these events directly.
Use `tracing::Level::TRACE` in the filter when you need coordinates.

```rust
use tracing_subscriber::{filter::Targets, prelude::*};

let filter = Targets::new().with_target("delaunay::repair::facets", tracing::Level::DEBUG);
let subscriber = tracing_subscriber::registry()
    .with(filter)
    .with(tracing_subscriber::fmt::layer());
let _guard = tracing::subscriber::set_default(subscriber);
// Run the repair on this thread while the guard is alive.
```

| Target | Level | Evidence |
|---|---|---|
| `delaunay::repair::batch` | DEBUG / TRACE | Cadenced repair seeds, flips, queues and elapsed time. TRACE includes failure details. |
| `delaunay::repair::manifold` | DEBUG / TRACE | Incident simplex and neighbor rebuild failures during error recovery |
| `delaunay::repair::summary` | DEBUG | Per-attempt statistics and skip samples |
| `delaunay::repair` | TRACE | Queue seeding, flips, cycles and verification. Seed lists and missing keys each show up to eight entries with omitted counts. |
| `delaunay::repair::predicates` | TRACE | Violating or ambiguous k=2 classifications |
| `delaunay::repair::ridge` | TRACE | Bounded k=3 ridge snapshots |
| `delaunay::repair::postcondition` | TRACE | First unresolved facet per attempt, including predecessor context |

Prefix filters on `delaunay::repair` can also enable its subtargets.
Choose a narrower filter to control output on long runs.

## Predicates & Validation

Call `delaunay::geometry::robust_predicates::robust_insphere_checked` to
compare a query with the distance method through D = 6. A direct contradiction
returns a typed error with coordinates. Boundary or unavailable distance
results leave the robust result intact. Higher dimensions already use the
distance fallback. Ordinary predicates and validation scans run independently.

In debug builds, `delaunay::predicates` warns on a direct contradiction,
`delaunay::validation` reports validation triggers and
`delaunay::validation::scan` reports the scope of a Euclidean scan.

With `diagnostics`, `debug_print_first_delaunay_violation` counts the
requested scan and retains details for only its first violation. It uses
`delaunay::validation::violation`. DEBUG reports counts, keys and neighbor
slots. TRACE adds the first violating simplex's coordinates and its witness.
For a periodic simplex, inspect the base points, offsets and periods together.
The offending point is the exact image used by the empty-sphere check.
Duplicate insertion errors retain coordinates even when DEBUG logs only the reason.

In debug builds, `delaunay::circumsphere` at DEBUG reports LU fallback.
TRACE adds call details. `delaunay::measures` at TRACE reports measure calls.

## Point Generation

In debug and release builds, `delaunay::generation` at DEBUG emits one
`Poisson sampling shortfall` event when the attempt budget runs out and
the sampler returns a partial sample. It reports `dimension`, `requested_points`,
`accepted_points`, `rejected_candidates` and `attempts`. The event omits the seed
and coordinates. Callers that need a fixed sample size should check the length
of the returned vector.

In debug builds, `delaunay::generation` at DEBUG reports random builder
settings and retries. TRACE adds point and triangulation generator calls.

## Sampling and Metrics

Use `delaunay::diagnostics::TraceOptions` to bound a synchronous investigation.
The subscriber still selects which events to emit.

```rust
use delaunay::diagnostics::{DuplicateDetectionCollector, TraceOptions};
use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};

fn main() -> DelaunayResult<()> {
    let sites = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    let mut options = TraceOptions::default();
    options.bulk_progress_every = 100;
    options.ridge_min_multiplicity = 3;
    let collector = DuplicateDetectionCollector::default();
    let mesh = options.scope(|| {
        collector.scope(|| DelaunayTriangulationBuilder::new(&sites).build())
    })?;
    let counts = collector.snapshot();
    println!("{counts:?}");
    assert_eq!(mesh.number_of_vertices(), sites.len());
    Ok(())
}
```

- `ConstructionTelemetry::has_data()` detects any populated measurement,
  including a partial snapshot. Insertion wall time counts timed calls that
  return an error. A failed call adds no inserted or skipped vertex.
- Progress intervals default to 1,000 bulk vertices and 5,000 visited
  simplices. Set an interval to zero to disable its progress events.
- Each repair attempt permits 64 ridge snapshots by default across queue
  processing and postcondition verification. A positive minimum multiplicity
  excludes adjacency-only reports and smaller fans. When the minimum exceeds
  four, a diagnostic walk can visit more simplices than the capped repair walk
  to check the threshold. The repair decision and its reported count stay unchanged.
- Ridge snapshots and fan dumps sample at most 16 entries per incident list.
  Counts and truncation fields distinguish a sample from the complete fan.
- Each scope admits one failed cavity reduction chain and one ridge fan dump
  by default. Set `cavity_reduction_limit` and `ridge_fan_limit` to adjust
  those budgets. Unscoped TRACE can report every chain and fan.
- Nested scopes restore the previous settings and remaining budgets on return
  or unwind. Scopes apply to synchronous work on the current thread. Install
  a scope in each worker. A scope that returns a future ends before that
  future is polled. Scope the synchronous work inside the task.
  Clones of the same collector share counters that saturate at `u64::MAX`.
  Use a new collector to start from zero.
  `Triangulation::duplicate_detection_metrics()` returns `None` outside a
  collector scope. Metrics work without a subscriber.

## Large-Scale Debug Test Harness

These variables configure `tests/large_scale_debug.rs` in debug and release
builds. Seeds are decimal by default. A `0x` or `0X` prefix must be followed
by one or more hexadecimal digits. For example, `0x1` is valid and `0x+1` is invalid.
Flags marked **boolean** accept `1`, `true`, `yes`, or `on` to enable them and
`0`, `false`, `no`, or `off` to disable them. These words are case-insensitive.
An unset or empty flag is disabled. The harness trims surrounding whitespace
and rejects malformed numbers and unrecognized flags with the variable name.
It reads only the radius or half-width for the selected distribution.
Both debug modes require `TopologyGuarantee::PLManifold`.

| Variable | Activation | Description |
|---|---|---|
| `DELAUNAY_LARGE_DEBUG_N` | **value** | Number of vertices (global default, raised to at least `D + 1`) |
| `DELAUNAY_LARGE_DEBUG_N_{D}D` | **value** | Per-dimension vertex count override (e.g. `_N_3D=35`) |
| `DELAUNAY_LARGE_DEBUG_SEED` | **value** | Master RNG seed |
| `DELAUNAY_LARGE_DEBUG_CASE_SEED` | **value** | Per-case RNG seed (global default) |
| `DELAUNAY_LARGE_DEBUG_CASE_SEED_{D}D` | **value** | Per-dimension case seed override |
| `DELAUNAY_LARGE_DEBUG_DISTRIBUTION` | **value** | `ball` or `box` |
| `DELAUNAY_LARGE_DEBUG_BALL_RADIUS` | **value** | Radius for ball distribution |
| `DELAUNAY_LARGE_DEBUG_BOX_HALF_WIDTH` | **value** | Half-width for box distribution |
| `DELAUNAY_LARGE_DEBUG_CONSTRUCTION_MODE` | **value** | `new` (batch) or `incremental` |
| `DELAUNAY_LARGE_DEBUG_INITIAL_SIMPLEX` | **value** | Batch initial simplex strategy: `max-volume` (default), `balanced`, or `first` |
| `DELAUNAY_LARGE_DEBUG_DEBUG_MODE` | **value** | Validation cadence. `cadenced` (default) uses `OnSuspicion`. `always` or `strict` uses `Always`. |
| `DELAUNAY_LARGE_DEBUG_SHUFFLE_SEED` | **value** | Shuffle insertion order in incremental mode only |
| `DELAUNAY_LARGE_DEBUG_PROGRESS_EVERY` | **value** | Progress interval for either mode (default 1000, zero disables) |
| `DELAUNAY_LARGE_DEBUG_VALIDATE_EVERY` | **value** | Validation interval |
| `DELAUNAY_LARGE_DEBUG_VALIDATION` | **value** | Scope: `full` (Levels 1-5), `realization` (Level 4), or `construction` (Levels 1-3 + 5) |
| `DELAUNAY_LARGE_DEBUG_REPAIR_EVERY` | **value** | Batch/incremental repair interval (default: 1) |
| `DELAUNAY_LARGE_DEBUG_REPAIR_MAX_FLIPS` | **value** | Flip budget override |
| `DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS` | **value** | Timeout, plus up to 100 ms waiting for diagnostics (0 = no cap) |
| `DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT` | **value** | Allowed skips, 0–100% inclusive (default 0%). Positive budgets are for diagnostics only. |
| `DELAUNAY_LARGE_DEBUG_ALLOW_SKIPS` | **boolean** | Allow any number of vertex insertion skips |
| `DELAUNAY_LARGE_DEBUG_SKIP_FINAL_REPAIR` | **boolean** | Skip final global repair pass |
| `DELAUNAY_LARGE_DEBUG_FALLBACK_REBUILD` | **boolean** | Allow final conversion to rebuild after bounded flip repair fails (disabled by default) |

The harness selects `warn,delaunay::bulk_progress=debug` by default. Set
`RUST_LOG` to override the filter. Each run has fresh trace budgets.

On return or panic, the runtime-cap guard reports elapsed time and joins its
watchdog. Only completion before the deadline cancels the timeout, even if the
watchdog starts late. A separate reporter gets a 100 ms grace period to write
and flush the final diagnostic. The watchdog then aborts without joining that
reporter, even if stderr or logging is blocked. The final message may therefore
be missing or incomplete; a reporting failure must not suppress the abort.

## Proptest Configuration

Use `RUST_LOG=delaunay::proptest::rejects=debug` for acceptance and rejection
counts. Failures include the counts even with logging disabled. The coverage
workflow selects `delaunay::proptest::coverage` at INFO for higher-dimensional
duplicate-cloud timings.

| Variable | Activation | Description |
|---|---|---|
| `DELAUNAY_ALLOW_SLOW_COSPHERICAL_FILTER` | presence | Allow slow cospherical point filtering |
| `DELAUNAY_EMPTY_CIRCUMSPHERE_MAX_VERTICES_{D}D` | **value** | Cap 4D or 5D vertices in empty-circumsphere properties |

Set `PROPTEST_CASES` to a positive `u32` or leave it unset for the suite default.
The vertex cap must be at least 6 in 4D or 7 in 5D. Both suites clamp larger
caps to 12. An invalid override fails the test and names the setting.

## Benchmarks

### CI Performance Suite

Run seed discovery and metric export explicitly. Both commands accept a
construction ID substring. Seed discovery also accepts a positive search
limit per case after the filter (default 2000). An unmatched filter fails.
Ordinary Criterion runs and `--test` always use the committed inputs.
Preflight checks the `--test` output for every case found by `--list`.
The measurement controller requests metrics in a separate process after sampling.

```bash
cargo bench --profile perf --bench ci_performance_suite -- --discover-seeds tds_new_3d 2000
cargo bench --profile perf --bench ci_performance_suite -- --export-metrics tds_new
```

### Profiling Suite

For Criterion runs with `bench-logging`, enable `delaunay::bench::seed`
at DEBUG for the base seed or `delaunay::bench::memory` at DEBUG for the
memory preflight. Use `delaunay::bench::allocation` at INFO for reservation
comparisons. The harness restores the caller's subscriber before measurement. The
[`--count-calls` workflow](../../benches/README.md#call-frequencies) bypasses
Criterion logging. Its CSV `seed` column gives the derived case seed.

These variables configure the focused diagnostic targets through
`benches/common/profiling_fixtures.rs`. See the [profiling parity inventory](../../benches/README.md#profiling-suite).
Omit a setting to use its default. Each fixture checks the settings it uses
before measurement, including when logging is disabled. Seeds and mode flags
use the [same formats as the debug harness](#large-scale-debug-test-harness).

| Variable | Activation | Description |
|---|---|---|
| `DELAUNAY_BENCH_SEED` | **value** (decimal or hexadecimal integer) | Base seed for random fixture generation (default 42) |
| `DELAUNAY_BENCH_RETRY_ATTEMPTS` | **value** (unsigned integer) | Shuffled attempts for shared construction fixtures (default 6, zero selects 1) |
| `PROFILING_DEV_MODE` | **boolean** | Reduce auxiliary diagnostic inputs |
| `BENCH_LARGE_SCALE` | **boolean** | Expand the 4D scaling grid |
| `BENCH_SAMPLE_SIZE` | **value** (unsigned integer) | Default Criterion sample count, raised to at least 10 |
| `BENCH_WARMUP_SECS` | **value** (positive integer) | Warm-up time in seconds |
| `BENCH_MEASUREMENT_TIME` | **value** (unsigned integer) | Measurement time in seconds, raised to at least 1 |
| `BENCH_PERCENTILE` | **value** (unsigned integer) | Allocation summary percentile, clamped to 1–100 |

Some groups always use **10 samples**, even with a larger `BENCH_SAMPLE_SIZE`.

- RSS measurements use 10 at every size.
- Construction and traversal use 10 in 5D and in 4D with at least 5,000 points.
- Validation scaling uses 10 in 5D and for any case with at least 5,000 points.

`DELAUNAY_BENCH_RETRY_ATTEMPTS` applies to construction, traversal, validation
scaling, memory measurements and `hull_snapshot`. Adversarial validation
components allow up to eight shuffled retries. Ordinary validation components,
circumsphere queries and the `algorithmic_bottlenecks` hull group use the
builder's default retry policy.

### Pachner Stress Diagnostics and Benchmarks

`benches/pachner_stress.rs` now benchmarks stable 4D move fixtures and
forward/inverse round trips. Use `just bench-pachner-stress*` for Criterion
timing, or run `pachner-stress` / `just pachner-stress*` for
direct 3D/4D diagnostic workloads with explicit command-line arguments.

| Variable | Activation | Description |
|---|---|---|
| `MOVES_PER_SAMPLE` | **value** (positive integer) | `[release]` Number of independent fixture clones per Pachner stress Criterion sample |
