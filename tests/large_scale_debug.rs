//! Large-scale triangulation debug harness.
//!
//! This module is intended as a **manual debugging tool** for issues that only show up
//! at large vertex counts (slow cases, rare geometric degeneracies, topology/Delaunay
//! validation failures, etc.).
//!
//! The `debug_large_scale_*` harness tests use `#[cfg(feature = "slow-tests")]`
//! because their documented scales exceed the default-suite budget. Run them
//! through `just test-slow`.
//!
//! ## Usage
//!
//! Run one dimension with full output:
//! ```bash
//! cargo test --release --features slow-tests --test large_scale_debug debug_large_scale_2d -- --nocapture
//! ```
//!
//! The slow-tests and `just debug-large-scale-{2,3,4,5}d` helpers all accept
//! the same `[n] [repair_every]` shape. The slow-test defaults are:
//!
//! - 2D: 40,000 vertices
//! - 3D: 7,500 vertices
//! - 4D: 100 vertices
//! - 5D: 50 vertices
//!
//! The `just` diagnostic helpers use independently calibrated defaults and a
//! longer manual runtime budget. Pass `n` explicitly when a run must match a
//! documented scale. Broader high-dimensional Level 4 and Level 5 validation
//! work remains tracked by #482 and #483 for v0.8.1.
//!
//! Each should insert all vertices with zero skips, run final repair, and pass
//! `validation_report` for Levels 1–5. Use local harness output for exact
//! timing.
//!
//! Override defaults via environment variables:
//! ```bash
//! # Base RNG seed (decimal or 0x-hex)
//! DELAUNAY_LARGE_DEBUG_SEED=0xDEADBEEF \
//! # Optional explicit case seed (overrides derived seed_for_case)
//! DELAUNAY_LARGE_DEBUG_CASE_SEED=0x12345678 \
//! # Per-dimension case seed override; {D} is 2, 3, 4, or 5 and overrides the generic case seed
//! DELAUNAY_LARGE_DEBUG_CASE_SEED_3D=0x12345678 \
//! # Override point count for the selected test
//! DELAUNAY_LARGE_DEBUG_N=10000 \
//! # Per-dimension point-count override; e.g. _3D overrides DELAUNAY_LARGE_DEBUG_N for 3D
//! DELAUNAY_LARGE_DEBUG_N_3D=7500 \
//! # Point distribution: "ball" (default) or "box"
//! DELAUNAY_LARGE_DEBUG_DISTRIBUTION=ball \
//! # Ball radius (default: 100) [used when distribution=ball]
//! DELAUNAY_LARGE_DEBUG_BALL_RADIUS=100 \
//! # Box half-width (default: 100) [used when distribution=box]
//! DELAUNAY_LARGE_DEBUG_BOX_HALF_WIDTH=100 \
//! # Construction mode:
//! # - "new" (default): build via DelaunayTriangulation::builder(...).build() which applies Hilbert ordering
//! # - "incremental": manual insert loop (debug/profiling)
//! DELAUNAY_LARGE_DEBUG_CONSTRUCTION_MODE=new \
//! # Initial simplex strategy for batch construction: "max-volume" (default), "balanced", or "first"
//! DELAUNAY_LARGE_DEBUG_INITIAL_SIMPLEX=max-volume \
//! # Debug mode:
//! # - "cadenced" (default): PLManifold with suspicion-triggered global audits
//! # - "always": PL-manifold validation with a full global audit after every insertion
//! DELAUNAY_LARGE_DEBUG_DEBUG_MODE=cadenced \
//! # Deterministically shuffle insertion order (incremental mode only)
//! DELAUNAY_LARGE_DEBUG_SHUFFLE_SEED=123 \
//! # Sample progress every N insertions in either construction mode
//! DELAUNAY_LARGE_DEBUG_PROGRESS_EVERY=1000 \
//! # (Optional) validate topology every N insertions once simplices exist (incremental mode only; can be expensive)
//! DELAUNAY_LARGE_DEBUG_VALIDATE_EVERY=2000 \
//! # Maximum skipped-vertex percentage before the run fails (default: 0.0)
//! DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT=5.0 \
//! # Final validation scope: "full" (default), "realization" (Level 4 only), or "construction"
//! DELAUNAY_LARGE_DEBUG_VALIDATION=realization \
//! # Allow any number of skipped vertices (bypasses DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT)
//! DELAUNAY_LARGE_DEBUG_ALLOW_SKIPS=1 \
//! # Skip the final flip-based repair pass (faster, but may leave Delaunay violations)
//! DELAUNAY_LARGE_DEBUG_SKIP_FINAL_REPAIR=1 \
//! # Allow final conversion to rebuild after bounded flip repair fails (disabled by default)
//! DELAUNAY_LARGE_DEBUG_FALLBACK_REBUILD=1 \
//! # Batch-construction repair cadence (0 disables; default: 1).
//! # Published incremental Delaunay insertion always preserves Level 5.
//! DELAUNAY_LARGE_DEBUG_REPAIR_EVERY=1 \
//! # Optional: trace cadenced local-repair seed counts, flips, queues, and elapsed time
//! RUST_LOG=warn,delaunay::repair::batch=debug,delaunay::bulk_progress=debug \
//! # Wall-clock cap before abort, plus up to 100 ms for diagnostics (0 = no cap; default: 600)
//! DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS=600 \
//! # For a reduction chain and ridge fan dump, use this filter instead
//! # RUST_LOG=delaunay::cavity_reduction=trace,delaunay::ridge_fan_dump=trace
//! cargo test --release --features slow-tests --test large_scale_debug debug_large_scale_4d -- --nocapture
//! ```

#![forbid(unsafe_code)]

use delaunay::prelude::construction::{DelaunayRepairPolicy, InitialSimplexStrategy};
use delaunay::prelude::geometry::safe_usize_to_scalar;
#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
use delaunay::prelude::insertion::InsertionResult;
use delaunay::prelude::tds::{EntityKind, FacetError, TdsError, TdsErrorKind, UuidMappingError};
use delaunay::prelude::validation::{InvariantKind, ValidationPolicy};
#[cfg(feature = "slow-tests")]
use delaunay::{
    diagnostics::TraceOptions,
    prelude::{
        construction::{
            ConstructionOptions, ConstructionStatistics, DelaunayIncrementalBuilder,
            DelaunayIncrementalBuilderError, DelaunayTriangulation, DelaunayTriangulationBuilder,
            DelaunayTriangulationConstructionErrorWithStatistics, TopologyGuarantee, Vertex,
        },
        delaunayize::DelaunayRefinementBuilder,
        diagnostics::ConstructionTelemetry,
        generators::{
            generate_random_points_in_ball_seeded, generate_random_points_in_range_seeded,
        },
        geometry::{CoordinateRange, ExactPredicates, RobustKernel},
        insertion::{InsertionOutcome, InsertionStatistics},
        repair::DelaunayCheckPolicy,
        validation::{
            DelaunayTriangulationValidationError, TriangulationValidationReport, ValidationCadence,
        },
    },
    vertex,
};

use la_stack::{BigInt, BigRational, ExactF64Conversion};
#[cfg(feature = "slow-tests")]
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
#[cfg(feature = "slow-tests")]
use tracing::subscriber::with_default;
#[cfg(feature = "slow-tests")]
use tracing_subscriber::{EnvFilter, fmt as tracing_fmt};
use uuid::Uuid;

use std::io::Write;
use std::num::NonZeroUsize;
use std::str::FromStr;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
#[cfg(feature = "slow-tests")]
use std::{assert_matches, collections::HashSet};
use std::{env, fmt, io, panic, process, thread};

#[path = "../benches/common/workload_settings.rs"]
mod workload_settings;
use workload_settings::{parse_flag, parse_seed};

const TIMEOUT_REPORT_GRACE: Duration = Duration::from_millis(100);

/// Writes and flushes the diagnostic on the best-effort reporting thread.
fn write_timeout_abort_message<W: Write>(mut writer: W, max_secs: u64) -> io::Result<()> {
    writeln!(
        writer,
        "=== TIMEOUT: wall time exceeded {max_secs} seconds — aborting ==="
    )?;
    writer.flush()
}

/// Owns watchdog cancellation and completion, including during test unwinding.
///
/// Only completion before the deadline cancels the watchdog. An expired cap
/// still runs its callback if the worker first gets scheduled during drop.
#[derive(Debug)]
#[must_use = "dropping the guard ends the timed interval and joins the watchdog"]
struct RuntimeCap {
    started: Instant,
    finished: SyncSender<Duration>,
    worker: Option<JoinHandle<()>>,
}

impl RuntimeCap {
    /// Compare the owner's completion time even when the worker wakes up late.
    fn expired(wait: Duration, timeout: Duration, finished: &Receiver<Duration>) -> bool {
        match finished.recv_timeout(wait) {
            Ok(elapsed) => elapsed >= timeout,
            Err(RecvTimeoutError::Timeout) => true,
            Err(RecvTimeoutError::Disconnected) => false,
        }
    }

    /// Start the clock before spawning so scheduling delay counts toward the cap.
    fn spawn(timeout: Duration, on_timeout: impl FnOnce() + Send + 'static) -> Self {
        let started = Instant::now();
        let (finished, receiver) = mpsc::sync_channel(1);
        let worker = thread::spawn(move || {
            let wait = timeout.saturating_sub(started.elapsed());
            if Self::expired(wait, timeout, &receiver) {
                on_timeout();
            }
        });
        Self {
            started,
            finished,
            worker: Some(worker),
        }
    }
}

impl Drop for RuntimeCap {
    fn drop(&mut self) {
        // One owner sends exactly once into a single slot before joining. A
        // closed receiver means the watchdog already finished or panicked.
        let _ = self.finished.send(self.started.elapsed());
        if let Some(worker) = self.worker.take()
            && let Err(payload) = worker.join()
            && !thread::panicking()
        {
            // Preserve an existing test panic instead of double-panicking in Drop.
            // Otherwise a watchdog panic must fail the owning test, not disappear.
            panic::resume_unwind(payload);
        }
    }
}

/// Runs reporting on a separate thread, waiting only for the given grace period.
///
/// The returned reporter may still be running. The hard-abort path must drop
/// its handle rather than join it: output, panic hooks, or thread-local cleanup
/// can block. Tests retain the handle to release and join their fake reporters.
fn report_with_grace_period(
    grace: Duration,
    report: impl FnOnce() + Send + 'static,
) -> io::Result<JoinHandle<()>> {
    let started = Instant::now();
    let (completed, completion) = mpsc::sync_channel(1);
    let reporter = thread::Builder::new()
        .name("delaunay-timeout-report".to_string())
        .spawn(move || {
            report();
            // A late reporter must not block waiting for an abandoned receiver.
            let _ = completed.send(());
        })?;

    // Count spawn/scheduling delay against the grace period. A reporter panic
    // disconnects the channel; blocked output or a blocked panic hook times out.
    let _ = completion.recv_timeout(grace.saturating_sub(started.elapsed()));
    Ok(reporter)
}

/// Installs a per-test wall-clock cap whose guard cancels and joins on drop.
///
/// An expired cap allows at most 100 ms of waiting for diagnostic output before
/// aborting. A blocked reporter is deliberately detached until process exit.
#[cfg(feature = "slow-tests")]
fn install_runtime_cap(max_secs: u64) -> RuntimeCap {
    RuntimeCap::spawn(Duration::from_secs(max_secs), move || {
        // Neither a spawn failure nor blocked logging may suppress the abort.
        // Do not join the reporter or log errors from this watchdog thread.
        drop(report_with_grace_period(TIMEOUT_REPORT_GRACE, move || {
            if let Err(err) = write_timeout_abort_message(io::stderr().lock(), max_secs) {
                tracing::warn!(?err, "failed to flush timeout message before abort");
            }
        }));
        process::abort();
    })
}

#[cfg(feature = "slow-tests")]
#[derive(Debug, Clone)]
struct SkipSample<const D: usize> {
    index: usize,
    uuid: Uuid,
    coords: Option<[f64; D]>,
    attempts: usize,
    error: String,
}

#[derive(Debug, Clone)]
#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
struct SlowInsertionSample {
    index: usize,
    uuid: Uuid,
    attempts: usize,
    result: InsertionResult,
    elapsed_nanos: u64,
    simplices_after: usize,
    locate_calls: usize,
    locate_walk_steps_total: usize,
    conflict_region_calls: usize,
    conflict_region_simplices_total: usize,
    cavity_insertion_calls: usize,
    global_conflict_scans: usize,
    hull_extension_calls: usize,
    topology_validation_calls: usize,
}

#[cfg(feature = "slow-tests")]
#[derive(Debug, Default, Clone)]
struct InsertionSummary<const D: usize> {
    inserted: usize,
    skipped_duplicate: usize,
    skipped_degeneracy: usize,

    total_attempts: usize,
    max_attempts: usize,
    attempts_histogram: Vec<usize>,

    used_perturbation: usize,

    simplices_removed_total: usize,
    simplices_removed_max: usize,

    telemetry: ConstructionTelemetry,

    #[cfg(feature = "diagnostics")]
    slow_insertions: Vec<SlowInsertionSample>,
    skip_samples: Vec<SkipSample<D>>,
}

#[cfg(feature = "slow-tests")]
impl<const D: usize> InsertionSummary<D> {
    fn record(&mut self, stats: InsertionStatistics) {
        self.total_attempts = self.total_attempts.saturating_add(stats.attempts);
        self.max_attempts = self.max_attempts.max(stats.attempts);

        if self.attempts_histogram.len() <= stats.attempts {
            self.attempts_histogram.resize(stats.attempts + 1, 0);
        }
        self.attempts_histogram[stats.attempts] =
            self.attempts_histogram[stats.attempts].saturating_add(1);

        if stats.used_perturbation() {
            self.used_perturbation = self.used_perturbation.saturating_add(1);
        }

        self.simplices_removed_total = self
            .simplices_removed_total
            .saturating_add(stats.simplices_removed_during_repair);
        self.simplices_removed_max = self
            .simplices_removed_max
            .max(stats.simplices_removed_during_repair);
    }

    fn record_inserted(&mut self, stats: InsertionStatistics) {
        self.inserted = self.inserted.saturating_add(1);
        self.record(stats);
    }

    fn record_skipped(&mut self, sample: SkipSample<D>, stats: InsertionStatistics) {
        if stats.skipped_duplicate() {
            self.skipped_duplicate = self.skipped_duplicate.saturating_add(1);
        } else {
            self.skipped_degeneracy = self.skipped_degeneracy.saturating_add(1);
        }

        // Keep the first few skip samples so we have concrete reproduction anchors.
        if self.skip_samples.len() < 8 {
            self.skip_samples.push(sample);
        }

        self.record(stats);
    }

    const fn total_skipped(&self) -> usize {
        self.skipped_duplicate + self.skipped_degeneracy
    }
}

#[cfg(feature = "slow-tests")]
impl<const D: usize> From<ConstructionStatistics> for InsertionSummary<D> {
    fn from(stats: ConstructionStatistics) -> Self {
        #[cfg(feature = "diagnostics")]
        let slow_insertions = stats
            .slow_insertions
            .into_iter()
            .map(|sample| SlowInsertionSample {
                index: sample.index,
                uuid: sample.uuid,
                attempts: sample.attempts,
                result: sample.result,
                elapsed_nanos: sample.elapsed_nanos,
                simplices_after: sample.simplices_after,
                locate_calls: sample.locate_calls,
                locate_walk_steps_total: sample.locate_walk_steps_total,
                conflict_region_calls: sample.conflict_region_calls,
                conflict_region_simplices_total: sample.conflict_region_simplices_total,
                cavity_insertion_calls: sample.cavity_insertion_calls,
                global_conflict_scans: sample.global_conflict_scans,
                hull_extension_calls: sample.hull_extension_calls,
                topology_validation_calls: sample.topology_validation_calls,
            })
            .collect();
        let skip_samples: Vec<SkipSample<D>> = stats
            .skip_samples
            .into_iter()
            .map(|s| {
                let coords = s.coords.as_slice().try_into().map_or_else(
                    |_| {
                        tracing::warn!(
                            index = s.index,
                            uuid = %s.uuid,
                            coords_len = s.coords.len(),
                            expected_dim = D,
                            "preserving skip sample without coordinates due to coordinate dimension mismatch"
                        );
                        None
                    },
                    Some,
                );
                SkipSample {
                    index: s.index,
                    uuid: s.uuid,
                    coords,
                    attempts: s.attempts,
                    error: s.error.to_string(),
                }
            })
            .collect();

        Self {
            inserted: stats.inserted,
            skipped_duplicate: stats.skipped_duplicate,
            skipped_degeneracy: stats.skipped_degeneracy,
            total_attempts: stats.total_attempts,
            max_attempts: stats.max_attempts,
            attempts_histogram: stats.attempts_histogram,
            used_perturbation: stats.used_perturbation,
            simplices_removed_total: stats.simplices_removed_total,
            simplices_removed_max: stats.simplices_removed_max,
            telemetry: stats.telemetry,
            #[cfg(feature = "diagnostics")]
            slow_insertions,
            skip_samples,
        }
    }
}

fn setting(name: &str) -> Option<String> {
    match env::var(name) {
        Ok(raw) => Some(raw),
        Err(env::VarError::NotPresent) => None,
        Err(error) => panic!("invalid {name}: {error}"),
    }
}

fn parse_setting<T, E: fmt::Display>(
    name: &str,
    parse: impl FnOnce(&str) -> Result<T, E>,
) -> Option<T> {
    let raw = setting(name)?;
    Some(parse(raw.trim()).unwrap_or_else(|error| panic!("invalid {name}={raw:?}: {error}")))
}

fn env_number<T: FromStr>(name: &str) -> Option<T>
where
    T::Err: fmt::Display,
{
    parse_setting(name, str::parse)
}

fn env_seed(name: &str) -> Option<u64> {
    parse_setting(name, parse_seed)
}

fn env_flag(name: &str) -> bool {
    parse_setting(name, parse_flag).unwrap_or(false)
}

/// The harness owns filtering and gives each run fresh diagnostic budgets.
#[cfg(feature = "slow-tests")]
fn trace_case<R>(operation: impl FnOnce(usize) -> R) -> R {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("warn,delaunay::bulk_progress=debug"));
    let subscriber = tracing_fmt()
        .with_env_filter(filter)
        .with_test_writer()
        .finish();
    let mut options = TraceOptions::default();
    options.bulk_progress_every =
        env_number::<usize>("DELAUNAY_LARGE_DEBUG_PROGRESS_EVERY").unwrap_or(1000);
    with_default(subscriber, || {
        options.scope(|| operation(options.bulk_progress_every))
    })
}

#[cfg(feature = "slow-tests")]
#[derive(Debug, Clone, Copy)]
enum PointDistribution {
    Ball { radius: f64 },
    Box { range: CoordinateRange<f64> },
}

#[cfg(feature = "slow-tests")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConstructionMode {
    /// Build via `DelaunayTriangulation::builder(...).build()` (batch construction + Hilbert ordering).
    New,
    /// Insert vertices one by one (manual incremental construction).
    Incremental,
}

#[cfg(feature = "slow-tests")]
impl ConstructionMode {
    const fn name(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Incremental => "incremental",
        }
    }
}

fn initial_simplex_strategy_name(strategy: InitialSimplexStrategy) -> &'static str {
    match strategy {
        InitialSimplexStrategy::First => "first",
        InitialSimplexStrategy::Balanced => "balanced",
        InitialSimplexStrategy::MaxVolume => "max-volume",
        _ => {
            tracing::debug!(?strategy, "unknown initial simplex strategy");
            "unknown"
        }
    }
}

fn initial_simplex_strategy_from_name(raw: &str) -> Option<InitialSimplexStrategy> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Some(InitialSimplexStrategy::MaxVolume);
    }

    if raw.eq_ignore_ascii_case("first") {
        return Some(InitialSimplexStrategy::First);
    }

    if raw.eq_ignore_ascii_case("balanced") {
        return Some(InitialSimplexStrategy::Balanced);
    }

    if raw.eq_ignore_ascii_case("max-volume")
        || raw.eq_ignore_ascii_case("max_volume")
        || raw.eq_ignore_ascii_case("maxvolume")
    {
        return Some(InitialSimplexStrategy::MaxVolume);
    }

    None
}

#[cfg(feature = "slow-tests")]
fn initial_simplex_strategy_from_env() -> InitialSimplexStrategy {
    let Some(raw) = setting("DELAUNAY_LARGE_DEBUG_INITIAL_SIMPLEX") else {
        return InitialSimplexStrategy::MaxVolume;
    };

    initial_simplex_strategy_from_name(&raw).unwrap_or_else(|| {
        panic!(
            "invalid DELAUNAY_LARGE_DEBUG_INITIAL_SIMPLEX={raw:?} (expected 'max-volume', 'balanced', or 'first')"
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DebugMode {
    /// Faster default: repair/check in cadence, with suspicion-driven automatic validation.
    Cadenced,
    /// Maximal diagnostics: per-insertion full global validation.
    Always,
}

#[cfg(feature = "slow-tests")]
impl DebugMode {
    const fn name(self) -> &'static str {
        match self {
            Self::Cadenced => "cadenced",
            Self::Always => "always",
        }
    }
}

/// Selects the validation cadence that matches the requested debug intensity.
const fn validation_policy_for_debug_mode(debug_mode: DebugMode) -> ValidationPolicy {
    match debug_mode {
        DebugMode::Cadenced => ValidationPolicy::OnSuspicion,
        DebugMode::Always => ValidationPolicy::Always,
    }
}

/// Converts the repair cadence knob into the policy shared by batch and incremental modes.
const fn repair_policy_from_repair_every(repair_every: usize) -> DelaunayRepairPolicy {
    match NonZeroUsize::new(repair_every) {
        None => DelaunayRepairPolicy::Never,
        Some(n) if n.get() == 1 => DelaunayRepairPolicy::EveryInsertion,
        Some(n) => DelaunayRepairPolicy::EveryN(n),
    }
}

#[cfg(feature = "slow-tests")]
impl PointDistribution {
    const fn name(self) -> &'static str {
        match self {
            Self::Ball { .. } => "ball",
            Self::Box { .. } => "box",
        }
    }
}

/// An unlimited diagnostic run has no active percentage limit.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SkipBudget {
    Unlimited,
    AtMost(f64),
}

impl SkipBudget {
    fn from_env() -> Self {
        let allow_skips = env_flag("DELAUNAY_LARGE_DEBUG_ALLOW_SKIPS");
        let limit = env_number::<f64>("DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT").unwrap_or(0.0);
        Self::try_new(allow_skips, limit).unwrap_or_else(|reason| {
            panic!("invalid DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT={limit:?}: {reason}")
        })
    }

    fn try_new(allow_skips: bool, limit: f64) -> Result<Self, &'static str> {
        if !(0.0..=100.0).contains(&limit) {
            return Err("expected a percentage from 0 to 100");
        }
        Ok(if allow_skips {
            Self::Unlimited
        } else {
            Self::AtMost(limit)
        })
    }

    fn exceeded_limit(self, percentage: f64) -> Option<f64> {
        match self {
            Self::Unlimited => None,
            Self::AtMost(limit) => (percentage > limit).then_some(limit),
        }
    }
}

/// Computes the skipped-vertex percentage for budget checks and reporting.
fn skip_percentage(skipped: usize, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }

    // Round once at the same precision as the configured limit. Rounding
    // the fraction first can put 7 of 100 just above an inclusive 7% limit.
    BigRational::new(BigInt::from(skipped) * 100_u8, total.into())
        .to_rounded_f64()
        .expect("a percentage of usize counts with a nonzero total fits in f64")
}

/// Report throughput only when both the count and elapsed time are usable.
fn format_progress_rate(points: usize, elapsed: Duration) -> String {
    if elapsed.is_zero() {
        return "rate unavailable (zero elapsed time)".to_owned();
    }
    match safe_usize_to_scalar(points) {
        Ok(count) => format!("{:.1} pts/s", count / elapsed.as_secs_f64()),
        Err(error) => format!("rate unavailable ({error})"),
    }
}

#[cfg(feature = "slow-tests")]
fn point_distribution_from_env() -> PointDistribution {
    let value = setting("DELAUNAY_LARGE_DEBUG_DISTRIBUTION").unwrap_or_default();
    let raw = value.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("ball") {
        let radius = env_number::<f64>("DELAUNAY_LARGE_DEBUG_BALL_RADIUS").unwrap_or(100.0);
        assert!(
            radius.is_finite() && radius > 0.0,
            "invalid DELAUNAY_LARGE_DEBUG_BALL_RADIUS={radius:?} (expected finite positive radius)"
        );
        return PointDistribution::Ball { radius };
    }
    if raw.eq_ignore_ascii_case("box") {
        let width = env_number::<f64>("DELAUNAY_LARGE_DEBUG_BOX_HALF_WIDTH").unwrap_or(100.0);
        let range = CoordinateRange::try_new(-width, width).unwrap_or_else(|error| {
            panic!("invalid DELAUNAY_LARGE_DEBUG_BOX_HALF_WIDTH={width:?}: {error}")
        });
        return PointDistribution::Box { range };
    }
    panic!("invalid DELAUNAY_LARGE_DEBUG_DISTRIBUTION={raw:?} (expected 'ball' or 'box')");
}

#[cfg(feature = "slow-tests")]
fn construction_mode_from_env() -> ConstructionMode {
    let Some(raw) = setting("DELAUNAY_LARGE_DEBUG_CONSTRUCTION_MODE") else {
        return ConstructionMode::New;
    };

    let raw = raw.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("new") {
        return ConstructionMode::New;
    }

    if raw.eq_ignore_ascii_case("incremental") {
        return ConstructionMode::Incremental;
    }

    panic!(
        "invalid DELAUNAY_LARGE_DEBUG_CONSTRUCTION_MODE={raw:?} (expected 'new' or 'incremental')"
    );
}

#[cfg(feature = "slow-tests")]
fn debug_mode_from_env() -> DebugMode {
    let Some(raw) = setting("DELAUNAY_LARGE_DEBUG_DEBUG_MODE") else {
        return DebugMode::Cadenced;
    };

    let raw = raw.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("cadenced") {
        return DebugMode::Cadenced;
    }

    if raw.eq_ignore_ascii_case("always") || raw.eq_ignore_ascii_case("strict") {
        return DebugMode::Always;
    }

    panic!("invalid DELAUNAY_LARGE_DEBUG_DEBUG_MODE={raw:?} (expected 'cadenced' or 'always')");
}

#[cfg(feature = "slow-tests")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidationScope {
    /// Cumulative Levels 1–5, including the Level 4 realization overlap scan.
    Full,
    /// Level 4 realization validation only, for isolated overlap-scan acceptance timings.
    Realization,
    /// Construction correctness only: Levels 1–3 (structure + topology) plus
    /// Level 5 (Delaunay property), skipping the expensive Level 4 realization
    /// overlap scan. Used by the `perf-large-scale-smoke` wall-clock guard.
    Construction,
}

#[cfg(feature = "slow-tests")]
impl ValidationScope {
    const fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Realization => "realization",
            Self::Construction => "construction",
        }
    }
}

#[cfg(feature = "slow-tests")]
fn validation_scope_from_env() -> ValidationScope {
    let Some(raw) = setting("DELAUNAY_LARGE_DEBUG_VALIDATION") else {
        return ValidationScope::Full;
    };

    let raw = raw.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("full") {
        return ValidationScope::Full;
    }

    if raw.eq_ignore_ascii_case("realization") {
        return ValidationScope::Realization;
    }

    if raw.eq_ignore_ascii_case("construction") {
        return ValidationScope::Construction;
    }

    panic!(
        "invalid DELAUNAY_LARGE_DEBUG_VALIDATION={raw:?} \
         (expected 'full', 'realization', or 'construction')"
    );
}

#[cfg(feature = "slow-tests")]
fn seed_for_case<const D: usize>(base_seed: u64, n_points: usize) -> u64 {
    const SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;
    base_seed
        .wrapping_add((n_points as u64).wrapping_mul(SEED_SALT))
        .wrapping_add((D as u64).wrapping_mul(SEED_SALT.rotate_left(17)))
}
/// Classifies debug harness outcomes into distinct categories for structured reporting.
///
/// The harness still prints full diagnostic output during the run; this enum captures
/// the final outcome so callers can emit a single summary line and fail tests explicitly.
#[cfg(feature = "slow-tests")]
#[derive(Debug, Clone)]
enum DebugOutcome {
    Success,
    ConstructionFailure {
        error: String,
    },
    SkippedVertices {
        skipped: usize,
        total: usize,
        skip_pct: f64,
        max_skip_pct: f64,
    },
    RepairNonConvergence {
        error: String,
    },
    ValidationFailure {
        kind: InvariantKind,
        details: String,
    },
}

#[cfg(feature = "slow-tests")]
impl fmt::Display for DebugOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Success => write!(f, "Success"),
            Self::ConstructionFailure { error } => {
                write!(f, "ConstructionFailure | {error}")
            }
            Self::SkippedVertices {
                skipped,
                total,
                skip_pct,
                max_skip_pct,
            } => {
                write!(
                    f,
                    "SkippedVertices | {skipped}/{total} skipped ({skip_pct:.2}%, max {max_skip_pct:.2}%)"
                )
            }
            Self::RepairNonConvergence { error } => {
                write!(f, "RepairNonConvergence | {error}")
            }
            Self::ValidationFailure { kind, details } => {
                write!(f, "ValidationFailure({kind:?}) | {details}")
            }
        }
    }
}

#[cfg(feature = "slow-tests")]
fn print_abort_summary<const D: usize>(
    outcome: &DebugOutcome,
    seed: u64,
    n_points: usize,
    phase: &str,
) {
    println!();
    println!("OUTCOME: {outcome}");
    println!("Phase:   {phase}");
    println!();
    println!("Replay command:");
    println!(
        "  DELAUNAY_LARGE_DEBUG_N_{D}D={n_points} DELAUNAY_LARGE_DEBUG_CASE_SEED_{D}D=0x{seed:X} DELAUNAY_LARGE_DEBUG_ALLOW_SKIPS=1 cargo test --release --features slow-tests --test large_scale_debug debug_large_scale_{D}d -- --nocapture"
    );
}

#[cfg(feature = "slow-tests")]
fn classify_validation_report(report: &TriangulationValidationReport) -> DebugOutcome {
    let first = report.violations.first();
    let (kind, details) = first.map_or_else(
        || {
            (
                InvariantKind::Topology,
                "no violations captured".to_string(),
            )
        },
        |violation| (violation.kind, format!("{}", violation.error)),
    );
    DebugOutcome::ValidationFailure { kind, details }
}

#[test]
fn final_validation_preserves_the_violated_tds_invariant() {
    for (error, expected) in [
        (
            TdsError::from(FacetError::InvalidFacetMultiplicity {
                facet_key: 42,
                found: 3,
            }),
            InvariantKind::FacetSharing,
        ),
        (
            TdsError::MappingInconsistency {
                source: UuidMappingError::CountMismatch {
                    entity: EntityKind::Simplex,
                    expected: 2,
                    actual: 1,
                },
            },
            InvariantKind::SimplexMappings,
        ),
        (
            TdsError::MappingInconsistency {
                source: UuidMappingError::CountMismatch {
                    entity: EntityKind::Vertex,
                    expected: 2,
                    actual: 1,
                },
            },
            InvariantKind::VertexMappings,
        ),
        (
            TdsError::VertexIncidenceCountMismatch {
                actual: 2,
                expected: 3,
            },
            InvariantKind::VertexToSimplicesIndex,
        ),
        (
            TdsError::ContradictoryOrientationConstraints {
                simplex1_uuid: Uuid::from_u128(1),
                simplex2_uuid: Uuid::from_u128(2),
            },
            InvariantKind::CoherentOrientation,
        ),
    ] {
        assert_eq!(tds_invariant_kind(&error), expected, "{error:?}");
    }
}

fn tds_invariant_kind(error: &TdsError) -> InvariantKind {
    if let TdsError::FacetError {
        source:
            FacetError::InvalidFacetMultiplicity { .. }
            | FacetError::DuplicateFacetIncidentHandle { .. },
    } = error
    {
        return InvariantKind::FacetSharing;
    }
    if let TdsError::MappingInconsistency { source } = error {
        return match source.entity() {
            EntityKind::Vertex => InvariantKind::VertexMappings,
            EntityKind::Simplex => InvariantKind::SimplexMappings,
        };
    }
    match TdsErrorKind::from(error) {
        TdsErrorKind::InvalidVertex | TdsErrorKind::RemovedVertexStillPresent => {
            InvariantKind::VertexValidity
        }
        TdsErrorKind::InvalidSimplex
        | TdsErrorKind::FailedToCreateSimplex
        | TdsErrorKind::DimensionMismatch
        | TdsErrorKind::IncompleteConstruction => InvariantKind::SimplexValidity,
        TdsErrorKind::InvalidNeighbors
        | TdsErrorKind::NotNeighbors
        | TdsErrorKind::IndexOutOfBounds
        | TdsErrorKind::InconsistentDataStructure
        | TdsErrorKind::FacetError => InvariantKind::NeighborConsistency,
        TdsErrorKind::OrientationViolation
        | TdsErrorKind::MissingOrientationAssignment
        | TdsErrorKind::ContradictoryOrientationConstraints => InvariantKind::CoherentOrientation,
        TdsErrorKind::DisconnectedReplacement => InvariantKind::Connectedness,
        TdsErrorKind::DuplicateSimplices => InvariantKind::DuplicateSimplices,
        TdsErrorKind::FacetSharingViolation | TdsErrorKind::PeriodicFacetKey => {
            InvariantKind::FacetSharing
        }
        TdsErrorKind::VertexKeyRetrievalFailed | TdsErrorKind::VertexNotFound => {
            InvariantKind::SimplexVertexKeys
        }
        TdsErrorKind::SimplexNotFound | TdsErrorKind::IncidentSimplexMismatch => {
            InvariantKind::VertexIncidence
        }
        TdsErrorKind::InvalidIncidenceIndex
        | TdsErrorKind::RemovedSimplexStillIncident
        | TdsErrorKind::VertexIncidenceCountMismatch
        | TdsErrorKind::VertexIncidenceMismatch => InvariantKind::VertexToSimplicesIndex,
        TdsErrorKind::Geometric => InvariantKind::Realization,
        TdsErrorKind::DuplicateCoordinatesInSimplex => InvariantKind::SimplexCoordinateUniqueness,
        _ => InvariantKind::Topology,
    }
}

#[cfg(feature = "slow-tests")]
fn final_validation_kind(error: &DelaunayIncrementalBuilderError) -> Option<InvariantKind> {
    let DelaunayIncrementalBuilderError::FinalValidation { source } = error else {
        return None;
    };
    Some(match source {
        DelaunayTriangulationValidationError::Tds { source } => tds_invariant_kind(source),
        DelaunayTriangulationValidationError::Realization { .. } => InvariantKind::Realization,
        DelaunayTriangulationValidationError::VerificationFailed { .. }
        | DelaunayTriangulationValidationError::RepairOperationFailed { .. } => {
            InvariantKind::DelaunayProperty
        }
        _ => InvariantKind::Topology,
    })
}

#[cfg(feature = "slow-tests")]
fn print_validation_report(report: &TriangulationValidationReport) {
    println!(
        "Validation report: {} violation(s)",
        report.violations.len()
    );
    for (idx, violation) in report.violations.iter().enumerate() {
        println!("  {}. {:?}: {}", idx + 1, violation.kind, violation.error);
    }
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn usize_to_u128(value: usize) -> u128 {
    u128::try_from(value).expect("usize should always fit in u128")
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn format_ratio_2(numerator: usize, denominator: usize) -> String {
    format_ratio_2_u128(usize_to_u128(numerator), usize_to_u128(denominator))
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn format_ratio_2_u128(numerator: u128, denominator: u128) -> String {
    if denominator == 0 {
        return "0.00".to_string();
    }

    let scaled = numerator.saturating_mul(100) / denominator;
    format!("{}.{:02}", scaled / 100, scaled % 100)
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn format_nanos_as_ms(nanos: u64) -> String {
    let micros = u128::from(nanos) / 1_000;
    format!("{}.{:03}", micros / 1_000, micros % 1_000)
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn format_avg_nanos_as_ms(total_nanos: u64, count: usize) -> String {
    if count == 0 {
        return "0.000".to_string();
    }

    let count = u64::try_from(count).expect("sample count should fit in u64 for debug reporting");
    format_nanos_as_ms(total_nanos / count)
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn print_timing_summary(label: &str, calls: usize, total_nanos: u64, max_nanos: u64) {
    if calls == 0 {
        return;
    }

    println!(
        "    {label}: calls={calls} total_ms={} avg_ms={} max_ms={}",
        format_nanos_as_ms(total_nanos),
        format_avg_nanos_as_ms(total_nanos, calls),
        format_nanos_as_ms(max_nanos)
    );
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn print_repair_seed_accumulation_telemetry(telemetry: &ConstructionTelemetry) {
    if telemetry.repair_seed_accumulation_calls == 0 {
        return;
    }

    println!(
        "    repair_seed_accumulation: calls={} simplices_added_total={} avg_simplices_added={} max_simplices_added={} total_ms={} avg_ms={} max_ms={}",
        telemetry.repair_seed_accumulation_calls,
        telemetry.repair_seed_simplices_added_total,
        format_ratio_2(
            telemetry.repair_seed_simplices_added_total,
            telemetry.repair_seed_accumulation_calls,
        ),
        telemetry.repair_seed_simplices_added_max,
        format_nanos_as_ms(telemetry.repair_seed_accumulation_nanos),
        format_avg_nanos_as_ms(
            telemetry.repair_seed_accumulation_nanos,
            telemetry.repair_seed_accumulation_calls,
        ),
        format_nanos_as_ms(telemetry.repair_seed_accumulation_nanos_max)
    );
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn print_local_repair_frontier_telemetry(telemetry: &ConstructionTelemetry) {
    if telemetry.local_repair_calls == 0 {
        return;
    }

    println!(
        "    local_repair_frontiers: seed_simplices_total={} avg_seed_simplices={} max_seed_simplices={} cadence_triggers={} backlog_triggers={}",
        telemetry.local_repair_seed_simplices_total,
        format_ratio_2(
            telemetry.local_repair_seed_simplices_total,
            telemetry.local_repair_calls,
        ),
        telemetry.local_repair_seed_simplices_max,
        telemetry.local_repair_cadence_triggers,
        telemetry.local_repair_backlog_triggers
    );
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn print_local_repair_work_telemetry(telemetry: &ConstructionTelemetry) {
    if telemetry.local_repair_calls == 0 {
        return;
    }

    println!(
        "    local_repair_work: checked_total={} avg_checked={} flips_total={} avg_flips={} max_flips={} max_queue={} no_flip_calls={}",
        telemetry.local_repair_items_checked_total,
        format_ratio_2(
            telemetry.local_repair_items_checked_total,
            telemetry.local_repair_calls,
        ),
        telemetry.local_repair_flips_total,
        format_ratio_2(
            telemetry.local_repair_flips_total,
            telemetry.local_repair_calls
        ),
        telemetry.local_repair_flips_max,
        telemetry.local_repair_queue_len_max,
        telemetry.local_repair_no_flip_calls
    );
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn print_local_repair_slow_samples(telemetry: &ConstructionTelemetry) {
    if telemetry.local_repair_slow_samples.is_empty() {
        return;
    }

    println!(
        "    local_repair_slow_samples (top {}):",
        telemetry.local_repair_slow_samples.len()
    );
    for sample in &telemetry.local_repair_slow_samples {
        println!(
            "      idx={} trigger={:?} seed_simplices={} elapsed_ms={} checked={} flips={} max_queue={} facet_ms={} ridge_ms={} postcondition_ms={}",
            sample.index,
            sample.trigger,
            sample.seed_simplices,
            format_nanos_as_ms(sample.elapsed_nanos),
            sample.items_checked,
            sample.flips_performed,
            sample.max_queue_len,
            format_nanos_as_ms(sample.facet_nanos),
            format_nanos_as_ms(sample.ridge_nanos),
            format_nanos_as_ms(sample.postcondition_nanos)
        );
    }
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn print_local_repair_phase_telemetry(telemetry: &ConstructionTelemetry) {
    let phase_total = telemetry
        .local_repair_snapshot_nanos
        .saturating_add(telemetry.local_repair_attempt_nanos)
        .saturating_add(telemetry.local_repair_postcondition_nanos)
        .saturating_add(telemetry.local_repair_restore_nanos);
    if phase_total == 0 {
        return;
    }

    print_timing_summary(
        "local_repair_snapshot",
        telemetry.local_repair_calls,
        telemetry.local_repair_snapshot_nanos,
        telemetry.local_repair_snapshot_nanos_max,
    );
    print_timing_summary(
        "local_repair_attempts",
        telemetry.local_repair_calls,
        telemetry.local_repair_attempt_nanos,
        telemetry.local_repair_attempt_nanos_max,
    );
    print_timing_summary(
        "local_repair_attempt_seed",
        telemetry.local_repair_calls,
        telemetry.local_repair_attempt_seed_nanos,
        telemetry.local_repair_attempt_seed_nanos_max,
    );
    print_timing_summary(
        "local_repair_attempt_facets",
        telemetry.local_repair_calls,
        telemetry.local_repair_attempt_facet_nanos,
        telemetry.local_repair_attempt_facet_nanos_max,
    );
    print_timing_summary(
        "local_repair_attempt_ridges",
        telemetry.local_repair_calls,
        telemetry.local_repair_attempt_ridge_nanos,
        telemetry.local_repair_attempt_ridge_nanos_max,
    );
    print_timing_summary(
        "local_repair_attempt_edges",
        telemetry.local_repair_calls,
        telemetry.local_repair_attempt_edge_nanos,
        telemetry.local_repair_attempt_edge_nanos_max,
    );
    print_timing_summary(
        "local_repair_attempt_triangles",
        telemetry.local_repair_calls,
        telemetry.local_repair_attempt_triangle_nanos,
        telemetry.local_repair_attempt_triangle_nanos_max,
    );
    print_timing_summary(
        "local_repair_postconditions",
        telemetry.local_repair_calls,
        telemetry.local_repair_postcondition_nanos,
        telemetry.local_repair_postcondition_nanos_max,
    );
    print_timing_summary(
        "local_repair_restores",
        telemetry.local_repair_calls,
        telemetry.local_repair_restore_nanos,
        telemetry.local_repair_restore_nanos_max,
    );
}

#[cfg(all(feature = "slow-tests", feature = "diagnostics"))]
fn print_construction_phase_telemetry(telemetry: &ConstructionTelemetry) {
    let outer_total_nanos = telemetry
        .construction_preprocessing_nanos
        .saturating_add(telemetry.construction_insert_loop_nanos)
        .saturating_add(telemetry.construction_finalize_nanos)
        .saturating_add(telemetry.construction_final_delaunay_validation_nanos);
    if outer_total_nanos == 0 {
        return;
    }

    println!(
        "    construction_phases: preprocessing_ms={} insert_loop_ms={} finalize_ms={} final_delaunay_validation_ms={} outer_total_ms={}",
        format_nanos_as_ms(telemetry.construction_preprocessing_nanos),
        format_nanos_as_ms(telemetry.construction_insert_loop_nanos),
        format_nanos_as_ms(telemetry.construction_finalize_nanos),
        format_nanos_as_ms(telemetry.construction_final_delaunay_validation_nanos),
        format_nanos_as_ms(outer_total_nanos)
    );

    let finalize_breakdown_nanos = telemetry
        .construction_completion_repair_nanos
        .saturating_add(telemetry.construction_orientation_nanos)
        .saturating_add(telemetry.construction_topology_validation_nanos);
    if finalize_breakdown_nanos == 0 {
        return;
    }

    println!(
        "    finalize_breakdown: completion_repair_ms={} orientation_ms={} topology_validation_ms={}",
        format_nanos_as_ms(telemetry.construction_completion_repair_nanos),
        format_nanos_as_ms(telemetry.construction_orientation_nanos),
        format_nanos_as_ms(telemetry.construction_topology_validation_nanos)
    );
}

#[cfg(feature = "slow-tests")]
fn print_construction_telemetry(telemetry: &ConstructionTelemetry) {
    #[cfg(not(feature = "diagnostics"))]
    let _ = telemetry.has_data();

    #[cfg(feature = "diagnostics")]
    if telemetry.has_data() {
        println!();
        println!("  insertion telemetry:");
        print_construction_phase_telemetry(telemetry);
        print_timing_summary(
            "insertion_wall",
            telemetry.insertion_wall_time_calls,
            telemetry.insertion_wall_time_nanos,
            telemetry.insertion_wall_time_nanos_max,
        );
        println!(
            "    locate: calls={} walk_steps_total={} avg_walk={} max_walk={} hint_uses={} scan_fallbacks={}",
            telemetry.locate_calls,
            telemetry.locate_walk_steps_total,
            format_ratio_2(telemetry.locate_walk_steps_total, telemetry.locate_calls),
            telemetry.locate_walk_steps_max,
            telemetry.locate_hint_uses,
            telemetry.locate_scan_fallbacks
        );
        println!(
            "    locate_results: inside={} outside={} boundary={}",
            telemetry.located_inside, telemetry.located_outside, telemetry.located_on_boundary
        );

        if telemetry.conflict_region_calls > 0 {
            println!(
                "    conflict_regions: calls={} simplices_total={} avg_simplices={} max_simplices={} total_ms={} avg_ms={} max_ms={}",
                telemetry.conflict_region_calls,
                telemetry.conflict_region_simplices_total,
                format_ratio_2(
                    telemetry.conflict_region_simplices_total,
                    telemetry.conflict_region_calls,
                ),
                telemetry.conflict_region_simplices_max,
                format_nanos_as_ms(telemetry.conflict_region_nanos),
                format_avg_nanos_as_ms(
                    telemetry.conflict_region_nanos,
                    telemetry.conflict_region_calls,
                ),
                format_nanos_as_ms(telemetry.conflict_region_nanos_max)
            );
        }

        print_timing_summary(
            "cavity_insertions",
            telemetry.cavity_insertion_calls,
            telemetry.cavity_insertion_nanos,
            telemetry.cavity_insertion_nanos_max,
        );
        print_timing_summary(
            "hull_extensions",
            telemetry.hull_extension_calls,
            telemetry.hull_extension_nanos,
            telemetry.hull_extension_nanos_max,
        );
        print_timing_summary(
            "topology_validations",
            telemetry.topology_validation_calls,
            telemetry.topology_validation_nanos,
            telemetry.topology_validation_nanos_max,
        );
        print_timing_summary(
            "local_repairs",
            telemetry.local_repair_calls,
            telemetry.local_repair_nanos,
            telemetry.local_repair_nanos_max,
        );
        print_local_repair_phase_telemetry(telemetry);
        print_local_repair_frontier_telemetry(telemetry);
        print_local_repair_work_telemetry(telemetry);
        print_local_repair_slow_samples(telemetry);
        print_repair_seed_accumulation_telemetry(telemetry);

        if telemetry.global_conflict_scans > 0 {
            let scans = u64::try_from(telemetry.global_conflict_scans)
                .expect("scan count should fit in u64 for debug reporting");
            println!(
                "    global_conflict_scans: scans={} simplices_scanned_total={} avg_simplices_scanned={} simplices_found_total={} avg_simplices_found={} max_simplices_found={} total_ms={} avg_ms={}",
                telemetry.global_conflict_scans,
                telemetry.global_conflict_simplices_scanned,
                format_ratio_2(
                    telemetry.global_conflict_simplices_scanned,
                    telemetry.global_conflict_scans,
                ),
                telemetry.global_conflict_simplices_found_total,
                format_ratio_2(
                    telemetry.global_conflict_simplices_found_total,
                    telemetry.global_conflict_scans,
                ),
                telemetry.global_conflict_simplices_found_max,
                format_nanos_as_ms(telemetry.global_conflict_scan_nanos),
                format_nanos_as_ms(telemetry.global_conflict_scan_nanos / scans)
            );
        }
    }
}

#[cfg(feature = "slow-tests")]
fn print_insertion_summary<const D: usize>(
    summary: &InsertionSummary<D>,
    elapsed: Duration,
    include_batch_diagnostics: bool,
) {
    println!("Insertion summary:");
    println!("  inserted:          {}", summary.inserted);
    println!("  skipped_duplicate: {}", summary.skipped_duplicate);
    println!("  skipped_degeneracy:{}", summary.skipped_degeneracy);
    println!("  total_skipped:     {}", summary.total_skipped());
    println!();

    println!("  total_attempts:    {}", summary.total_attempts);
    println!("  max_attempts:      {}", summary.max_attempts);
    println!("  used_perturbation: {}", summary.used_perturbation);
    println!(
        "  simplices_removed_during_repair: total={}, max={} (insertion safety-net / repair bookkeeping)",
        summary.simplices_removed_total, summary.simplices_removed_max
    );

    if !summary.attempts_histogram.is_empty() {
        println!("  attempts_histogram (attempts -> count):");
        for (attempts, count) in summary.attempts_histogram.iter().enumerate().skip(1) {
            if *count > 0 {
                println!("    {attempts} -> {count}");
            }
        }
    }

    if include_batch_diagnostics {
        print_construction_telemetry(&summary.telemetry);
    }

    #[cfg(feature = "diagnostics")]
    if include_batch_diagnostics && !summary.slow_insertions.is_empty() {
        println!();
        println!(
            "  slow_insertions (top {} by transactional insertion wall time):",
            summary.slow_insertions.len()
        );
        for s in &summary.slow_insertions {
            println!(
                "    idx={} uuid={} attempts={} result={:?} elapsed_ms={} simplices_after={} locate_calls={} walk_steps={} conflict_calls={} conflict_simplices={} cavity_calls={} global_scans={} hull_calls={} validation_calls={}",
                s.index,
                s.uuid,
                s.attempts,
                s.result,
                format_nanos_as_ms(s.elapsed_nanos),
                s.simplices_after,
                s.locate_calls,
                s.locate_walk_steps_total,
                s.conflict_region_calls,
                s.conflict_region_simplices_total,
                s.cavity_insertion_calls,
                s.global_conflict_scans,
                s.hull_extension_calls,
                s.topology_validation_calls
            );
        }
    }

    if !summary.skip_samples.is_empty() {
        println!();
        println!("  skip_samples (first {}):", summary.skip_samples.len());
        for s in &summary.skip_samples {
            let coords = s.coords.as_ref().map_or_else(
                || "<unavailable>".to_string(),
                |coords| format!("{coords:?}"),
            );
            println!(
                "    idx={} uuid={} attempts={} coords={} error={}",
                s.index, s.uuid, s.attempts, coords, s.error
            );
        }
    }

    println!();
    println!("Insertion wall time: {elapsed:?}");
}

#[cfg(feature = "slow-tests")]
#[expect(
    clippy::too_many_lines,
    reason = "Intentional debug harness; kept as a single flow for manual inspection"
)]
fn debug_large_case<const D: usize>(
    dimension_name: &str,
    default_n_points: usize,
    progress_every: usize,
) -> DebugOutcome
where
    RobustKernel<f64>: ExactPredicates<D>,
{
    // Install a hard wall-clock cap so the harness doesn't hang indefinitely.
    // Override with DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS (0 = no cap).
    let max_runtime_secs =
        env_number::<u64>("DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS").unwrap_or(600);
    // Drop reports completion and joins the watchdog even on unwind.
    let _watchdog = (max_runtime_secs > 0).then(|| install_runtime_cap(max_runtime_secs));

    let base_seed = env_seed("DELAUNAY_LARGE_DEBUG_SEED").unwrap_or(42);

    let n_points = env_number::<usize>(&format!("DELAUNAY_LARGE_DEBUG_N_{D}D"))
        .or_else(|| env_number::<usize>("DELAUNAY_LARGE_DEBUG_N"))
        .unwrap_or(default_n_points)
        .max(D + 1);

    let seed = env_seed(&format!("DELAUNAY_LARGE_DEBUG_CASE_SEED_{D}D"))
        .or_else(|| env_seed("DELAUNAY_LARGE_DEBUG_CASE_SEED"))
        .unwrap_or_else(|| seed_for_case::<D>(base_seed, n_points));
    let distribution = point_distribution_from_env();

    let mode = construction_mode_from_env();
    let initial_simplex_strategy = initial_simplex_strategy_from_env();
    let debug_mode = debug_mode_from_env();
    let topology_guarantee = TopologyGuarantee::PLManifold;
    let validation_policy = validation_policy_for_debug_mode(debug_mode);

    let shuffle_seed = env_seed("DELAUNAY_LARGE_DEBUG_SHUFFLE_SEED");
    let skip_budget = SkipBudget::from_env();
    let skip_final_repair = env_flag("DELAUNAY_LARGE_DEBUG_SKIP_FINAL_REPAIR");
    let fallback_rebuild = env_flag("DELAUNAY_LARGE_DEBUG_FALLBACK_REBUILD");

    // Delaunay repair scheduling
    // - 0 disables incremental repair
    // - 1 runs repair after every insertion
    // - N>1 runs repair after every N successful insertions
    let repair_every = env_number::<usize>("DELAUNAY_LARGE_DEBUG_REPAIR_EVERY").unwrap_or(1);
    let repair_policy = repair_policy_from_repair_every(repair_every);
    let repair_max_flips = env_number::<usize>("DELAUNAY_LARGE_DEBUG_REPAIR_MAX_FLIPS");
    let validate_every = env_number::<usize>("DELAUNAY_LARGE_DEBUG_VALIDATE_EVERY").or_else(|| {
        if matches!(debug_mode, DebugMode::Cadenced) {
            (repair_every != 0).then_some(repair_every)
        } else {
            None
        }
    });
    let validation_cadence = ValidationCadence::from_optional_every(validate_every);
    let validation_scope = validation_scope_from_env();

    println!("=============================================");
    println!("Large-scale triangulation debug: {dimension_name}");
    println!("=============================================");
    println!("Config:");
    println!("  D:             {D}");
    println!("  n_points:      {n_points}");
    println!("  base_seed:     0x{base_seed:X} ({base_seed})");
    println!("  case_seed:     0x{seed:X} ({seed})");
    println!(
        "  distribution: {distribution}",
        distribution = distribution.name()
    );
    match distribution {
        PointDistribution::Ball { radius } => println!("  ball_radius:  {radius}"),
        PointDistribution::Box { range } => println!("  box_half_width:{}", range.max()),
    }
    println!("  construction_mode: {}", mode.name());
    println!(
        "  initial_simplex: {}",
        initial_simplex_strategy_name(initial_simplex_strategy)
    );
    println!("  debug_mode:    {}", debug_mode.name());
    println!("  topology_guarantee: {topology_guarantee:?}");
    println!("  shuffle_seed:  {shuffle_seed:?}");
    match mode {
        ConstructionMode::New => {
            let bulk_progress = (progress_every > 0)
                .then_some(progress_every)
                .map_or_else(|| "disabled".to_owned(), |every| every.to_string());
            println!("  bulk_progress_every:{bulk_progress}");
            println!("  bulk_progress_scope: remaining vertices after initial simplex");
        }
        ConstructionMode::Incremental => println!("  progress_every:{progress_every}"),
    }
    println!("  validation_cadence: {validation_cadence:?}");
    println!("  validation_scope: {}", validation_scope.name());
    println!(
        "  allow_skips:   {}",
        matches!(skip_budget, SkipBudget::Unlimited)
    );
    if let SkipBudget::AtMost(limit) = skip_budget {
        println!("  max_skip_pct:  {limit}");
    }
    println!("  skip_final_repair: {skip_final_repair}");
    println!("  repair_every:  {repair_every}");
    println!("  repair_policy: {repair_policy:?}");
    println!("  repair_max_flips: {repair_max_flips:?}");
    if max_runtime_secs > 0 {
        println!("  max_runtime_secs: {max_runtime_secs}");
    }
    println!();

    println!("Generating points...");
    let t_gen = Instant::now();
    let points = match distribution {
        PointDistribution::Ball {
            radius: ball_radius,
        } => generate_random_points_in_ball_seeded::<D>(n_points, ball_radius, seed)
            .unwrap_or_else(|e| {
                panic!("failed to generate deterministic ball points (radius={ball_radius}): {e}")
            }),
        PointDistribution::Box { range } => {
            let box_half_width = range.max();
            generate_random_points_in_range_seeded::<D>(n_points, range, seed).unwrap_or_else(|e| {
                panic!(
                    "failed to generate deterministic box points (half_width={box_half_width}): {e}"
                )
            })
        }
    };
    println!("Generated {} points in {:?}", points.len(), t_gen.elapsed());

    println!("Building vertices...");
    let t_vertices = Instant::now();
    let mut vertices: Vec<Vertex<(), D>> = points
        .into_iter()
        .map(|p| vertex!(p.into()).unwrap())
        .collect();
    println!(
        "Built {} vertices in {:?}",
        vertices.len(),
        t_vertices.elapsed()
    );

    let t_insert = Instant::now();

    let mut dt: DelaunayTriangulation<_, (), (), D> = match mode {
        ConstructionMode::New => {
            // `DelaunayTriangulation::builder(...).build()` applies Hilbert ordering during batch construction.
            // Use the statistics-returning variant so we can report aggregate insertion telemetry.
            let kernel = RobustKernel::<f64>::new();
            println!("Starting batch construction (new)...");
            let t_batch = Instant::now();
            let options = ConstructionOptions::default()
                .with_initial_simplex_strategy(initial_simplex_strategy)
                .with_batch_repair_policy(repair_policy);
            match DelaunayTriangulationBuilder::new(&vertices)
                .topology_guarantee(topology_guarantee)
                .construction_options(options)
                .validation_policy(validation_policy)
                .build_with_kernel_and_statistics(&kernel)
            {
                Ok((dt, stats)) => {
                    let summary: InsertionSummary<D> = stats.into();
                    print_insertion_summary(&summary, t_insert.elapsed(), true);
                    println!("Batch construction completed in {:?}", t_batch.elapsed());
                    dt
                }
                Err(e) => {
                    let DelaunayTriangulationConstructionErrorWithStatistics {
                        error,
                        statistics,
                        ..
                    } = e;
                    let summary: InsertionSummary<D> = statistics.into();
                    print_insertion_summary(&summary, t_insert.elapsed(), true);
                    println!("Batch construction failed after {:?}", t_batch.elapsed());
                    println!("construction failed: {error}");
                    let outcome = DebugOutcome::ConstructionFailure {
                        error: format!("{error}"),
                    };
                    print_abort_summary::<D>(&outcome, seed, n_points, "batch construction");
                    return outcome;
                }
            }
        }
        ConstructionMode::Incremental => {
            if let Some(shuffle_seed) = shuffle_seed {
                let mut rng = StdRng::seed_from_u64(shuffle_seed);
                vertices.shuffle(&mut rng);
                println!("Shuffled insertion order with seed {shuffle_seed}");
            }

            let mut dt: DelaunayIncrementalBuilder<_, (), (), D> =
                DelaunayIncrementalBuilder::with_kernel_and_topology_guarantee(
                    RobustKernel::<f64>::new(),
                    topology_guarantee,
                );

            // Published incremental Delaunay insertion keeps the
            // invariant-preserving EveryInsertion repair cadence. The
            // configurable cadence above applies only to unpublished batch
            // construction candidates.
            dt.set_delaunay_check_policy(DelaunayCheckPolicy::EndOnly);

            // Debug-mode-dependent topology validation strategy:
            // - cadenced: suspicion-driven automatic checks + periodic explicit checks
            // - always: per-insertion full global checks
            dt.try_set_validation_policy(validation_policy)
                .unwrap_or_else(|error| panic!("invalid validation configuration: {error}"));

            println!("Policies:");
            println!("  topology_guarantee:   {:?}", dt.topology_guarantee());
            println!("  validation_policy:    {:?}", dt.validation_policy());
            println!("  delaunay_repair_policy:EveryInsertion (fixed public invariant)");
            println!("  delaunay_check_policy: {:?}", dt.delaunay_check_policy());
            println!();

            let mut summary: InsertionSummary<D> = InsertionSummary::default();
            let mut had_simplices = false;
            let mut t_last_progress = Instant::now();

            for (idx, vertex) in vertices.iter().copied().enumerate() {
                let coords = *vertex.point().coords();
                let uuid = vertex.uuid();

                let inserted_this_loop = match dt.insert_best_effort_with_statistics(vertex) {
                    Ok((InsertionOutcome::Inserted { .. }, stats)) => {
                        summary.record_inserted(stats);
                        true
                    }
                    Ok((InsertionOutcome::Skipped { error }, stats)) => {
                        let sample = SkipSample {
                            index: idx,
                            uuid,
                            coords: Some(coords),
                            attempts: stats.attempts,
                            error: error.to_string(),
                        };
                        summary.record_skipped(sample, stats);
                        false
                    }
                    Err(err) => {
                        println!(
                            "Non-retryable insertion error at idx={idx} uuid={uuid} coords={coords:?}"
                        );
                        println!("  error: {err}");

                        println!(
                            "draft retained {} vertices after rollback",
                            dt.number_of_vertices()
                        );
                        let outcome = DebugOutcome::ConstructionFailure {
                            error: format!("{err}"),
                        };
                        print_abort_summary::<D>(&outcome, seed, n_points, "incremental insertion");
                        return outcome;
                    }
                };

                if !had_simplices && dt.number_of_simplices() > 0 {
                    had_simplices = true;
                    println!("Initial simplex created at insertion {}", idx + 1);
                }

                if inserted_this_loop
                    && had_simplices
                    && validation_cadence.should_validate(summary.inserted)
                {
                    if let Err(error) = dt.validate_structure() {
                        println!("Structure validation failed at idx={idx}: {error}");
                        let outcome = DebugOutcome::ValidationFailure {
                            kind: tds_invariant_kind(&error),
                            details: error.to_string(),
                        };
                        print_abort_summary::<D>(&outcome, seed, n_points, "periodic validation");
                        return outcome;
                    }
                    if let Some(Err(report)) = dt.owner_topology_report() {
                        println!("Topology validation failed at idx={idx}");
                        print_validation_report(&report);
                        let outcome = classify_validation_report(&report);
                        print_abort_summary::<D>(&outcome, seed, n_points, "periodic validation");
                        return outcome;
                    }
                }

                if progress_every > 0 && (idx + 1) % progress_every == 0 {
                    let rate = format_progress_rate(progress_every, t_last_progress.elapsed());
                    println!(
                        "progress: {}/{} inserted={} skipped={} simplices={} elapsed={:?} ({} last {})",
                        idx + 1,
                        n_points,
                        summary.inserted,
                        summary.total_skipped(),
                        dt.number_of_simplices(),
                        t_insert.elapsed(),
                        rate,
                        progress_every,
                    );
                    t_last_progress = Instant::now();
                }
            }

            print_insertion_summary(&summary, t_insert.elapsed(), false);

            match dt.finish() {
                Ok(dt) => dt,
                Err(error) => {
                    let outcome = final_validation_kind(error.reason()).map_or_else(
                        || DebugOutcome::ConstructionFailure {
                            error: format!("draft publication failed: {error}"),
                        },
                        |kind| DebugOutcome::ValidationFailure {
                            kind,
                            details: error.to_string(),
                        },
                    );
                    print_abort_summary::<D>(
                        &outcome,
                        seed,
                        n_points,
                        "incremental draft publication",
                    );
                    return outcome;
                }
            }
        }
    };

    // Infer skipped count from the resulting triangulation size.
    let skipped_total = n_points
        .checked_sub(dt.number_of_vertices())
        .expect("the triangulation cannot contain more vertices than requested");

    println!(
        "Triangulation size: vertices={} (skipped={skipped_total}) simplices={} dim={}",
        dt.number_of_vertices(),
        dt.number_of_simplices(),
        dt.dim()
    );

    let skipped_pct = skip_percentage(skipped_total, n_points);
    if let Some(max_skip_pct) = skip_budget.exceeded_limit(skipped_pct) {
        let outcome = DebugOutcome::SkippedVertices {
            skipped: skipped_total,
            total: n_points,
            skip_pct: skipped_pct,
            max_skip_pct,
        };
        print_abort_summary::<D>(&outcome, seed, n_points, "skip check");
        return outcome;
    }

    if !skip_final_repair && dt.number_of_simplices() > 0 {
        println!();
        println!("Running final Triangulation -> DelaunayTriangulation conversion...");
        let t_repair = Instant::now();
        let repair = DelaunayRefinementBuilder::new(dt.into_triangulation())
            .repair_by_flips()
            .fallback_rebuild(fallback_rebuild);
        let repair = match repair_max_flips {
            Some(max_flips) => repair.max_flips(max_flips),
            None => repair,
        };
        match repair.build() {
            Ok(converted) => {
                let outcome = converted.outcome;
                println!(
                    "conversion: checked={} flips={} max_queue={} used_fallback_rebuild={}",
                    outcome.delaunay_repair.facets_checked,
                    outcome.delaunay_repair.flips_performed,
                    outcome.delaunay_repair.max_queue_len,
                    outcome.used_fallback_rebuild
                );
                dt = converted.triangulation;
            }
            Err(e) => {
                println!("conversion failed: {e}");
                let outcome = DebugOutcome::RepairNonConvergence {
                    error: e.to_string(),
                };
                print_abort_summary::<D>(&outcome, seed, n_points, "final conversion");
                return outcome;
            }
        }
        println!("repair wall time: {:?}", t_repair.elapsed());
    }

    println!();
    match validation_scope {
        ValidationScope::Full => {
            println!("Running validation_report (Levels 1–5)...");
            let t_validate = Instant::now();
            let validation_result = dt.validation_report();
            println!("validation_report wall time: {:?}", t_validate.elapsed());
            if let Err(report) = validation_result {
                print_validation_report(&report);
                let outcome = classify_validation_report(&report);
                print_abort_summary::<D>(&outcome, seed, n_points, "final validation");
                return outcome;
            }
        }
        ValidationScope::Realization => {
            println!("Running is_valid_realization (Level 4 only)...");
            let t_validate = Instant::now();
            let validation_result = dt.as_triangulation().is_valid_realization();
            println!("is_valid_realization wall time: {:?}", t_validate.elapsed());
            if let Err(error) = validation_result {
                println!("Realization (Level 4) validation failed: {error}");
                let outcome = DebugOutcome::ValidationFailure {
                    kind: InvariantKind::Realization,
                    details: format!("{error}"),
                };
                print_abort_summary::<D>(&outcome, seed, n_points, "final validation");
                return outcome;
            }
        }
        ValidationScope::Construction => {
            // Levels 1–3 (structure + topology) plus the fast O(simplices)
            // flip-based Level 5 Delaunay check. This skips the expensive Level 4
            // realization overlap scan and the full report's all-violations Delaunay
            // scan, keeping the wall-clock guard focused on construction
            // correctness. Level 4 retains bounded full-scope regression
            // coverage under `just test-slow`; broader Level 5 performance work
            // remains in #483 for v0.8.1.
            println!("Running validation (Levels 1–3 + fast Level 5; realization skipped)...");
            let t_validate = Instant::now();
            let topology_result = dt.as_triangulation().validation_report();
            let delaunay_result = if topology_result.is_ok() {
                dt.is_valid_delaunay()
            } else {
                Ok(())
            };
            println!("validation wall time: {:?}", t_validate.elapsed());
            if let Err(report) = topology_result {
                print_validation_report(&report);
                let outcome = classify_validation_report(&report);
                print_abort_summary::<D>(&outcome, seed, n_points, "final validation");
                return outcome;
            }
            if let Err(error) = delaunay_result {
                println!("Delaunay property (Level 5) validation failed: {error}");
                let outcome = DebugOutcome::ValidationFailure {
                    kind: InvariantKind::DelaunayProperty,
                    details: format!("{error}"),
                };
                print_abort_summary::<D>(&outcome, seed, n_points, "final validation");
                return outcome;
            }
        }
    }
    println!("validation_report: OK");

    println!();
    println!("Total wall time: {:?}", t_gen.elapsed());
    DebugOutcome::Success
}

#[derive(Clone, Copy)]
enum FailingWriterMode {
    Write,
    Flush,
}

struct FailingWriter {
    mode: FailingWriterMode,
    kind: io::ErrorKind,
}

impl Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if matches!(self.mode, FailingWriterMode::Write) {
            return Err(io::Error::new(self.kind, "synthetic write failure"));
        }

        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if matches!(self.mode, FailingWriterMode::Flush) {
            return Err(io::Error::new(self.kind, "synthetic flush failure"));
        }

        Ok(())
    }
}

#[test]
fn runtime_cap_cancellation_joins_worker() {
    let (sender, receiver) = mpsc::sync_channel(1);
    let cap = RuntimeCap::spawn(Duration::from_secs(3600), move || {
        sender
            .send(())
            .expect("timeout observer should remain alive");
    });

    drop(cap);

    // Disconnection proves the worker has dropped its callback before we return.
    assert_eq!(receiver.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}

#[test]
fn runtime_cap_unwinding_cancels_and_joins_worker() {
    let (sender, receiver) = mpsc::sync_channel(1);
    let result = panic::catch_unwind(move || {
        let _cap = RuntimeCap::spawn(Duration::from_secs(3600), move || {
            sender
                .send(())
                .expect("timeout observer should remain alive");
        });
        panic!("owning test failed");
    });

    let payload = result.expect_err("the owning test panic must be preserved");
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"owning test failed"));
    assert_eq!(receiver.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}

#[test]
fn runtime_cap_delayed_worker_honors_the_owners_completion_time() {
    let timeout = Duration::from_nanos(2);
    for (elapsed, expired) in [
        (Duration::from_nanos(1), false),
        (timeout, true),
        (Duration::from_nanos(3), true),
    ] {
        let (finished, receiver) = mpsc::sync_channel(1);
        finished.send(elapsed).unwrap();
        assert_eq!(
            RuntimeCap::expired(Duration::ZERO, timeout, &receiver),
            expired
        );
    }
}

#[test]
fn runtime_cap_drop_cannot_cancel_an_expired_deadline() {
    let (sender, receiver) = mpsc::sync_channel(1);
    let cap = RuntimeCap::spawn(Duration::ZERO, move || {
        sender
            .send(())
            .expect("timeout observer should remain alive");
    });

    // The deadline has already passed, even if the worker has yet to run.
    // Drop must join the callback without waiting for it to signal first.
    drop(cap);
    assert_eq!(receiver.try_recv(), Ok(()));
    assert_eq!(receiver.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}

#[test]
fn runtime_cap_timeout_completes_before_drop_returns() {
    let (sender, receiver) = mpsc::sync_channel(1);
    let cap = RuntimeCap::spawn(Duration::ZERO, move || {
        sender
            .send(())
            .expect("timeout observer should remain alive");
    });

    // Coordinate with the selected timeout rather than racing cancellation.
    receiver
        .recv_timeout(Duration::from_secs(60))
        .expect("expired cap should invoke the timeout callback");
    drop(cap);
    assert_eq!(receiver.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}

#[test]
fn runtime_cap_worker_panic_reaches_owner() {
    let (sender, receiver) = mpsc::sync_channel(1);
    let cap = RuntimeCap::spawn(Duration::ZERO, move || {
        sender
            .send(())
            .expect("timeout observer should remain alive");
        panic!("watchdog failed");
    });

    receiver
        .recv_timeout(Duration::from_secs(60))
        .expect("expired cap should invoke the timeout callback");
    let result = panic::catch_unwind(panic::AssertUnwindSafe(|| drop(cap)));
    let payload = result.expect_err("watchdog panic must fail the owning test");
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"watchdog failed"));
}

#[test]
fn runtime_cap_preserves_owner_panic_when_worker_also_panics() {
    let result = panic::catch_unwind(|| {
        let _cap = RuntimeCap::spawn(Duration::ZERO, || panic!("watchdog failed"));
        panic!("owning test failed");
    });
    let payload = result.expect_err("the owning test panic must survive the join");
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"owning test failed"));
}

#[test]
fn timeout_reporter_completes_diagnostic_before_returning() {
    let (output, observed) = mpsc::sync_channel(1);
    let reporter = report_with_grace_period(Duration::from_secs(60), move || {
        let mut message = Vec::new();
        write_timeout_abort_message(&mut message, 17).expect("diagnostic should be writable");
        output.send(message).expect("observer should remain alive");
    })
    .expect("reporter should spawn");

    // Observe completion before joining; joining must not hide a missing wait.
    let message = observed.try_recv();
    reporter.join().expect("reporter should complete normally");
    assert_eq!(
        message.expect("diagnostic should complete within the grace period"),
        "=== TIMEOUT: wall time exceeded 17 seconds — aborting ===\n".as_bytes()
    );
}

#[test]
fn timeout_reporter_does_not_wait_for_blocked_output() {
    for grace in [Duration::ZERO, TIMEOUT_REPORT_GRACE] {
        let (release, blocked) = mpsc::sync_channel::<()>(0);
        let (started, startup) = mpsc::sync_channel(1);
        let (finished, completion) = mpsc::sync_channel(1);

        let (startup_result, completion_result, reporter) = thread::scope(|scope| {
            let controller = scope.spawn(move || {
                let reporter = report_with_grace_period(grace, move || {
                    started
                        .send(())
                        .expect("startup observer should remain alive");
                    // Simulate blocked output without holding actual process I/O locks.
                    let _ = blocked.recv();
                });
                finished
                    .send(())
                    .expect("completion observer should remain alive");
                reporter
            });

            let startup_result = startup.recv_timeout(Duration::from_secs(60));
            let completion_result = completion.recv_timeout(Duration::from_secs(60));
            // Always unblock before any assertion or join, including on failure.
            drop(release);
            let reporter = controller
                .join()
                .expect("controller should complete normally");
            (startup_result, completion_result, reporter)
        });

        reporter
            .expect("reporter should spawn")
            .join()
            .expect("released reporter should complete normally");
        assert_eq!(startup_result, Ok(()));
        assert_eq!(completion_result, Ok(()));
    }
}

#[test]
fn timeout_reporter_panic_does_not_escape_to_watchdog() {
    let reporter = report_with_grace_period(TIMEOUT_REPORT_GRACE, || {
        panic!("reporter failed");
    })
    .expect("reporter should spawn despite its callback panic");

    let payload = reporter
        .join()
        .expect_err("reporter panic must remain observable");
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"reporter failed"));
}

#[test]
fn test_write_timeout_abort_message_flushes_message() {
    let mut output = Vec::new();

    write_timeout_abort_message(&mut output, 17).expect("timeout diagnostic write should succeed");

    let message = String::from_utf8(output).expect("timeout diagnostic should be UTF-8");
    assert_eq!(
        message,
        "=== TIMEOUT: wall time exceeded 17 seconds — aborting ===\n"
    );
}

#[test]
fn test_write_timeout_abort_message_propagates_error() {
    // The reporter can observe write or flush failures during the grace period.
    let cases = [
        (FailingWriterMode::Write, io::ErrorKind::BrokenPipe),
        (FailingWriterMode::Flush, io::ErrorKind::WriteZero),
    ];

    for (mode, kind) in cases {
        let err = write_timeout_abort_message(FailingWriter { mode, kind }, 17)
            .expect_err("timeout diagnostic should propagate writer failures");
        assert_eq!(err.kind(), kind);
    }
}

#[test]
fn test_validation_policy_for_debug_mode_is_independent_of_topology() {
    assert_eq!(
        validation_policy_for_debug_mode(DebugMode::Cadenced),
        ValidationPolicy::OnSuspicion
    );
    assert_eq!(
        validation_policy_for_debug_mode(DebugMode::Always),
        ValidationPolicy::Always
    );
}

#[test]
fn test_initial_simplex_strategy_from_name_maps_supported_values() {
    assert_eq!(
        initial_simplex_strategy_from_name(""),
        Some(InitialSimplexStrategy::MaxVolume)
    );
    assert_eq!(
        initial_simplex_strategy_from_name("first"),
        Some(InitialSimplexStrategy::First)
    );
    assert_eq!(
        initial_simplex_strategy_from_name("BALANCED"),
        Some(InitialSimplexStrategy::Balanced)
    );
    assert_eq!(
        initial_simplex_strategy_from_name("max-volume"),
        Some(InitialSimplexStrategy::MaxVolume)
    );
    assert_eq!(
        initial_simplex_strategy_from_name("MAX_VOLUME"),
        Some(InitialSimplexStrategy::MaxVolume)
    );
    assert_eq!(initial_simplex_strategy_from_name("unknown"), None);
    assert_eq!(
        initial_simplex_strategy_name(InitialSimplexStrategy::Balanced),
        "balanced"
    );
    assert_eq!(
        initial_simplex_strategy_name(InitialSimplexStrategy::MaxVolume),
        "max-volume"
    );
}

#[test]
fn workload_settings_preserve_explicit_values() {
    assert_eq!(parse_flag("sometimes"), Err(workload_settings::InvalidFlag));
    for word in ["1", " TRUE ", "Yes", "on"] {
        assert_eq!(parse_flag(word), Ok(true));
    }
    for word in ["", "  ", "0", "FALSE", "no", "Off"] {
        assert_eq!(parse_flag(word), Ok(false));
    }
    for seed in ["18446744073709551615", " 0Xffffffffffffffff "] {
        assert_eq!(parse_seed(seed), Ok(u64::MAX));
    }
    assert_eq!(parse_seed("0"), Ok(0));
}

#[test]
fn malformed_debug_settings_cannot_change_the_requested_run() {
    const CHILD: &str = "DELAUNAY_TEST_DEBUG_CONFIG_CHILD";
    if let Some(key) = env::var_os(CHILD) {
        let key = key.to_str().unwrap();
        match key {
            "DELAUNAY_LARGE_DEBUG_SEED" => {
                let _ = env_seed(key);
            }
            "DELAUNAY_LARGE_DEBUG_ALLOW_SKIPS" => {
                let _ = env_flag(key);
            }
            "DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT" => {
                let _ = SkipBudget::from_env();
            }
            _ => {
                let _ = env_number::<usize>(key);
            }
        }
        return;
    }
    for (key, value) in [
        ("DELAUNAY_LARGE_DEBUG_SEED", "0xZZ"),
        ("DELAUNAY_LARGE_DEBUG_SEED", "0x+1"),
        ("DELAUNAY_LARGE_DEBUG_SEED", "0X+1"),
        ("DELAUNAY_LARGE_DEBUG_N", "other=12"),
        ("DELAUNAY_LARGE_DEBUG_REPAIR_EVERY", "-1"),
        // The transposed letters are intentional in this regression input.
        ("DELAUNAY_LARGE_DEBUG_ALLOW_SKIPS", concat!("fl", "ase")),
        ("DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT", ""),
        ("DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT", "NaN"),
        ("DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT", "100.1"),
    ] {
        let output = process::Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "malformed_debug_settings_cannot_change_the_requested_run",
                "--nocapture",
            ])
            .env(CHILD, key)
            .env("DELAUNAY_LARGE_DEBUG_ALLOW_SKIPS", "false")
            .env(key, value)
            .output()
            .unwrap();
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{key}={value}");
        assert!(diagnostic.contains(key), "{diagnostic}");
    }
}

#[test]
fn skip_budget_includes_the_exact_percentage_limit() {
    let budget = SkipBudget::try_new(false, 7.0).unwrap();
    assert!(budget.exceeded_limit(skip_percentage(6, 100)).is_none());
    assert!(budget.exceeded_limit(skip_percentage(7, 100)).is_none());
    assert!(budget.exceeded_limit(skip_percentage(8, 100)).is_some());

    let tighter = SkipBudget::try_new(false, 7.0_f64.next_down()).unwrap();
    assert!(tighter.exceeded_limit(skip_percentage(7, 100)).is_some());
    let fractional = SkipBudget::try_new(false, 0.7).unwrap();
    assert!(
        fractional
            .exceeded_limit(skip_percentage(7, 1000))
            .is_none()
    );
}

#[test]
fn acceptance_requires_all_vertices_unless_overridden() {
    let strict = SkipBudget::try_new(false, 0.0).unwrap();
    assert_eq!(strict.exceeded_limit(skip_percentage(0, 100)), None);
    assert_eq!(strict.exceeded_limit(skip_percentage(1, 100)), Some(0.0));
    let diagnostic = SkipBudget::try_new(false, 1.0).unwrap();
    assert_eq!(diagnostic.exceeded_limit(skip_percentage(1, 100)), None);
    assert_eq!(
        diagnostic.exceeded_limit(skip_percentage(2, 100)),
        Some(1.0)
    );
    let unlimited = SkipBudget::try_new(true, 0.0).unwrap();
    assert_eq!(unlimited.exceeded_limit(skip_percentage(1, 100)), None);
    assert_eq!(
        SkipBudget::try_new(false, 100.0),
        Ok(SkipBudget::AtMost(100.0))
    );
    for limit in [-0.1, 100.1, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(
            SkipBudget::try_new(false, limit),
            Err("expected a percentage from 0 to 100")
        );
    }
}

#[test]
fn progress_rate_reports_only_measurable_throughput() {
    assert_eq!(format_progress_rate(3, Duration::from_secs(2)), "1.5 pts/s");
    assert_eq!(
        format_progress_rate(3, Duration::ZERO),
        "rate unavailable (zero elapsed time)"
    );
    if let Ok(inexact) = usize::try_from((1_u64 << 53) + 1) {
        let rate = format_progress_rate(inexact, Duration::from_secs(1));
        assert!(rate.starts_with("rate unavailable"), "{rate}");
    }
}

#[test]
fn test_skip_percentage_reports_ratio() {
    assert!((skip_percentage(0, 100) - 0.0).abs() < f64::EPSILON);
    assert!((skip_percentage(0, 0) - 0.0).abs() < f64::EPSILON);
    assert!((skip_percentage(4, 400) - 1.0).abs() < f64::EPSILON);
    assert!((skip_percentage(12, 100) - 12.0).abs() < f64::EPSILON);
}

#[test]
fn test_repair_policy_from_repair_every_maps_cadence() {
    assert_eq!(
        repair_policy_from_repair_every(0),
        DelaunayRepairPolicy::Never
    );
    assert_eq!(
        repair_policy_from_repair_every(1),
        DelaunayRepairPolicy::EveryInsertion
    );
    assert_eq!(
        repair_policy_from_repair_every(2),
        DelaunayRepairPolicy::EveryN(NonZeroUsize::new(2).unwrap())
    );
    assert_eq!(
        repair_policy_from_repair_every(4),
        DelaunayRepairPolicy::EveryN(NonZeroUsize::new(4).unwrap())
    );
}

/// Regression test for issue #228: 3D 1000-point flip-repair non-convergence.
///
/// Before the fix, `AdaptiveKernel`'s exact+SoS predicates were overridden by
/// `use_robust_on_ambiguous` in the flip repair code, causing tolerance-based
/// predicates to return wrong signs for near-degenerate cases and triggering
/// flip cycles.
///
/// This test uses the exact seed that reproduced the original failure:
/// `seed_for_case::<3>(42, 1000)` with ball distribution (radius=100).
///
/// Uses `PLManifold` topology for full PL-manifold validation including
/// geometric simplex orientation (#258 fixed the negative-orientation gap that
/// previously required the `Pseudomanifold` workaround).
///
/// Gated behind `slow-tests` because 1000-point 3D construction belongs to
/// the explicit slow-test bucket. Run with:
/// ```bash
/// cargo test --release --test large_scale_debug --features slow-tests regression_issue_228_3d_1000_flip_repair_convergence -- --nocapture
/// ```
#[cfg(feature = "slow-tests")]
#[test]
fn regression_issue_228_3d_1000_flip_repair_convergence() {
    let seed = seed_for_case::<3>(42, 1000);
    let points = generate_random_points_in_ball_seeded::<3>(1000, 100.0, seed)
        .expect("point generation should succeed");
    let vertices: Vec<Vertex<(), 3>> = points
        .into_iter()
        .map(|p| vertex!(p.into()).unwrap())
        .collect();

    // Use the default kernel (AdaptiveKernel — exact+SoS predicates) to match the
    // actual regression scenario.  PLManifold enables full orientation validation
    // now that #258 is fixed.
    let dt: DelaunayTriangulation<_, (), (), 3> = DelaunayTriangulation::builder(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .build()
        .expect("construction must not fail (#228 regression)");

    // A valid submesh could omit precisely the sites that trigger the flip cycle.
    assert_eq!(dt.number_of_vertices(), vertices.len(), "seed=0x{seed:X}");
    assert_eq!(
        dt.vertices().map(|(_, v)| v.uuid()).collect::<HashSet<_>>(),
        vertices.iter().map(Vertex::uuid).collect::<HashSet<_>>(),
        "the full #228 input must survive, seed=0x{seed:X}"
    );
    dt.as_triangulation()
        .validate()
        .unwrap_or_else(|error| panic!("#228 topology failed at seed {seed:X}: {error:?}"));
    dt.as_triangulation()
        .validate_realization()
        .unwrap_or_else(|error| {
            panic!("#228 Level 4 realization failed at seed {seed:X}: {error:?}")
        });
    dt.verify_via_flip_predicates().unwrap_or_else(|error| {
        panic!("#228 flip verification failed at seed {seed:X}: {error:?}")
    });
}

/// Regression test for issue #230: 4D 100-point orientation failure path.
///
/// This locks in the 4D seed used by the debug harness:
/// `seed_for_case::<4>(42, 100)` with ball distribution (radius=100).
///
/// Current expected behavior:
/// - Batch construction succeeds
/// - Some vertices may be skipped due to degeneracy handling/retries
/// - Stored sites and skip diagnostics account for the full input
/// - The published triangulation passes cumulative validation through Level 5
///
/// Gated behind `slow-tests` because 4D construction can take more than the
/// default-suite budget.
#[cfg(feature = "slow-tests")]
#[test]
fn regression_issue_230_4d_100_orientation() {
    let seed = seed_for_case::<4>(42, 100);
    let points = generate_random_points_in_ball_seeded::<4>(100, 100.0, seed)
        .expect("point generation should succeed");
    let vertices: Vec<Vertex<(), 4>> = points
        .into_iter()
        .map(|p| vertex!(p.into()).unwrap())
        .collect();

    let kernel = RobustKernel::<f64>::new();
    let (dt, stats) = DelaunayTriangulationBuilder::new(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .construction_options(ConstructionOptions::default())
        .validation_policy(ValidationPolicy::Always)
        .build_with_kernel_and_statistics(&kernel)
        .expect("construction must not fail (#230 regression)");

    println!(
        "regression_issue_230: inserted={} skipped={} (duplicate={} degeneracy={}) seed=0x{seed:X}",
        stats.inserted,
        stats.total_skipped(),
        stats.skipped_duplicate,
        stats.skipped_degeneracy
    );

    // Degeneracy skips are allowed here. A lost site or an unrelated
    // replacement cannot be explained by a valid topology alone.
    let requested = vertices.iter().map(Vertex::uuid).collect::<HashSet<_>>();
    let retained = dt.vertices().map(|(_, v)| v.uuid()).collect::<HashSet<_>>();
    assert_eq!(requested.len(), 100, "seed=0x{seed:X}");
    assert_eq!(retained.len(), dt.number_of_vertices(), "seed=0x{seed:X}");
    assert!(retained.is_subset(&requested), "seed=0x{seed:X}");
    assert_eq!(stats.inserted, retained.len(), "seed=0x{seed:X}");
    let missing = requested
        .difference(&retained)
        .copied()
        .collect::<HashSet<_>>();
    assert_eq!(stats.skipped_duplicate, 0, "seed=0x{seed:X}");
    assert_eq!(stats.skipped_degeneracy, missing.len(), "seed=0x{seed:X}");
    let mut sampled = HashSet::new();
    for sample in &stats.skip_samples {
        assert!(
            missing.contains(&sample.uuid),
            "seed=0x{seed:X}, {sample:?}"
        );
        assert!(
            sampled.insert(sample.uuid),
            "duplicate sample at seed {seed:X}"
        );
    }
    assert_eq!(sampled.len(), missing.len().min(8), "seed=0x{seed:X}");
    dt.validate()
        .unwrap_or_else(|error| panic!("#230 Levels 1-5 failed at seed {seed:X}: {error:?}"));
}

macro_rules! gen_debug_large_scale_tests {
    ($($name:ident: $dim:literal, $label:literal, $count:literal;)*) => {
        $(
            #[test]
            #[cfg(feature = "slow-tests")]
            fn $name() {
                let outcome = trace_case(|interval| debug_large_case::<$dim>($label, $count, interval));
                assert_matches!(outcome, DebugOutcome::Success, "{outcome}");
            }
        )*
    };
}

gen_debug_large_scale_tests! {
    debug_large_scale_2d: 2, "2D", 40_000;
    debug_large_scale_3d: 3, "3D", 7_500;
    // Keep the high-dimensional full-report cases bounded until the Level 4
    // and Level 5 performance/equivalence work in #482/#483 lands in v0.8.1.
    debug_large_scale_4d: 4, "4D", 100;
    debug_large_scale_5d: 5, "5D", 50;
}
