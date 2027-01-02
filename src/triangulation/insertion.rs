//! Incremental insertion for generic triangulations.
//!
//! This module owns transactional vertex insertion, duplicate-coordinate
//! detection, perturbation retry, conflict-region shaping, cavity insertion,
//! and insertion telemetry for [`Triangulation`].

#![forbid(unsafe_code)]

use crate::core::algorithms::insertion::{
    CavityFillingError, CavityRepairStage, HullExtensionReason, InitialSimplexConstructionError,
    InsertionError, extend_hull, exterior_cavity_boundary, external_facets_for_boundary,
    fill_cavity_replacing_simplices, find_exterior_conflict_region, insertion_error_kind,
    split_2d_boundary_edge_in_simplex_if_needed, wire_cavity_neighbors,
};
use crate::core::algorithms::locate::{
    ConflictError, LocateError, LocateFallbackReason, LocateResult, LocateStats,
    extract_cavity_boundary, find_conflict_region, locate_by_scan, locate_with_trace,
};
use crate::core::collections::spatial_hash_grid::HashGridIndex;
use crate::core::collections::{
    CLEANUP_OPERATION_BUFFER_SIZE, CavityBoundaryBuffer, SimplexKeyBuffer, SmallBuffer,
};
use crate::core::facet::FacetHandle;
use crate::core::operations::{
    InsertionOutcome, InsertionResult, InsertionStatistics, InsertionTelemetry,
    InsertionTelemetryMode, SuspicionFlags, duration_nanos_saturating,
};
use crate::core::simplex::Simplex;
use crate::core::tds::{ReplacementOperation, SimplexKey, TdsError, VertexKey};
use crate::core::util::{DedupTolerance, coords_within_epsilon_inclusive};
use crate::core::vertex::Vertex;
use crate::diagnostics::{RIDGE_SAMPLE_LIMIT, TraceOptions, deferred_display};
use crate::geometry::kernel::Kernel;
use crate::geometry::matrix::LaVector;
use crate::geometry::point::Point;
use crate::geometry::traits::coordinate::{CoordinateValues, DEFAULT_TOLERANCE_F64};
use crate::topology::traits::topological_space::GlobalTopology;
use crate::triangulation::Triangulation;
use crate::triangulation::construction::build_initial_simplex;
use crate::triangulation::locality::{
    append_live_unique_simplex_seeds, collect_local_exterior_conflict_seed_simplices,
    replace_simplices_and_record_removed, retain_simplices_and_record_removed,
};
use crate::triangulation::realization::TriangulationRealizationValidationError;
use crate::triangulation::repair::IncidentRepairVertexBuffer;
use crate::triangulation::rollback::{
    TriangulationRollbackTransaction, TriangulationRollbackWindow,
};
use crate::triangulation::validation::TopologyConstructionProvenance;
use crate::validation_report::InvariantError;

use tracing::Level;
use uuid::Uuid;

use core::{
    array::from_fn,
    fmt::{self, Display, NumBuffer},
    mem::DropGuard,
};
use std::iter::once;
use std::{
    borrow::Cow,
    cell::RefCell,
    sync::{Arc, Mutex, MutexGuard},
};

/// Maximum number of repair iterations for fixing non-manifold topology after insertion.
///
/// This limit prevents infinite loops in the rare case where repair cannot make progress.
/// In practice, most insertions require 0-2 iterations to restore manifold topology.
const MAX_REPAIR_ITERATIONS: usize = 10;

/// Default number of perturbation retries for transactional insertion.
///
/// Each retry uses a progressively larger perturbation magnitude (×10 per attempt),
/// so 3 retries span 4 orders of magnitude (e.g. `1e-8` → `1e-5` × `local_scale` for f64).
const DEFAULT_PERTURBATION_RETRIES: usize = 3;

/// Headroom used when rebuilding the duplicate-coordinate grid for a larger tolerance.
const DUPLICATE_INDEX_REBUILD_GROWTH_FACTOR: f64 = 2.0;

/// Derive the duplicate threshold from a candidate and the geometry that gives
/// its local coordinate scale meaning.
pub(crate) fn duplicate_coordinate_tolerance_from_references<'a, const D: usize>(
    coords: &[f64; D],
    references: impl IntoIterator<Item = &'a [f64; D]>,
) -> DedupTolerance {
    let mut axis_min = *coords;
    let mut axis_max = *coords;
    let mut magnitude_scale = coords
        .iter()
        .fold(0.0_f64, |scale, coordinate| scale.max(coordinate.abs()));
    let mut saw_reference = false;

    for reference in references {
        saw_reference = true;
        for i in 0..D {
            let coordinate = reference[i];
            axis_min[i] = axis_min[i].min(coordinate);
            axis_max[i] = axis_max[i].max(coordinate);
            magnitude_scale = magnitude_scale.max(coordinate.abs());
        }
    }

    let feature_scale = if saw_reference {
        let span = from_fn(|axis| axis_max[axis] - axis_min[axis]);
        let Ok(length) = LaVector::<D>::try_new(span).and_then(|span| span.norm()) else {
            // Preserve the conservative default when the span itself cannot
            // be represented, without discarding a finite span whose square overflows.
            return DedupTolerance::DEFAULT_RELATIVE;
        };
        length
    } else {
        1.0
    };

    scale_aware_duplicate_coordinate_tolerance(feature_scale, magnitude_scale)
}

/// An unrepresentable distance between finite points exceeds every finite
/// candidate. It cannot supply a usable location hint or local length scale.
fn vertex_distance<U, const D: usize>(vertex: &Vertex<U, D>, coords: &[f64; D]) -> Option<f64> {
    let point = vertex.point().coords();
    LaVector::<D>::try_new(from_fn(|i| point[i] - coords[i]))
        .and_then(|edge| edge.norm())
        .ok()
}

/// Combine relative geometry scale with an ULP floor for translated inputs.
fn scale_aware_duplicate_coordinate_tolerance(
    feature_scale: f64,
    magnitude_scale: f64,
) -> DedupTolerance {
    let relative_tolerance = DedupTolerance::DEFAULT_RELATIVE.get() * feature_scale;
    let ulp_tolerance = f64::EPSILON * 16.0 * magnitude_scale;
    let tolerance = relative_tolerance.max(ulp_tolerance);
    // Underflow to zero preserves exact coincidences. Unrepresentable
    // scales use the same conservative default as an overflowing span.
    DedupTolerance::try_new(tolerance).unwrap_or(DedupTolerance::DEFAULT_RELATIVE)
}

fn retryable_skip_trace_enabled() -> bool {
    tracing::event_enabled!(
        target: "delaunay::retryable_skip", Level::DEBUG,
        message, bulk_index, uuid, attempt, max_attempts, used_perturbation,
        rolled_back, will_retry, simplices_before_attempt, vertices_before_attempt,
        simplices_after_rollback, vertices_after_rollback, conflict, error,
    )
}

/// Extracts a compact one-line summary for retryable conflict-region failures.
///
/// These summaries are designed for the large-scale debug harness logs, where we want
/// enough structure to correlate repeated ridge-fan failures without dumping the entire
/// conflict region.
fn retryable_conflict_trace_detail(error: &InsertionError) -> Option<impl Display> {
    let InsertionError::ConflictRegion { source } = error else {
        return None;
    };
    if !source.is_boundary_degeneracy() {
        return None;
    }
    Some(deferred_display(move || match source {
        ConflictError::OpenBoundary {
            facet_count,
            ridge_vertex_count,
            ..
        } => {
            format!(
                "kind=open_boundary facet_count={facet_count} ridge_vertex_count={ridge_vertex_count}"
            )
        }
        _ => format!("kind={}", cavity_conflict_error_summary(source)),
    }))
}

/// Classify cavity failures for tracing without formatting the full conflict.
#[cfg(debug_assertions)]
const fn conflict_category(error: &ConflictError) -> &'static str {
    match error {
        ConflictError::UnsupportedTopology { .. } => "UnsupportedTopology",
        ConflictError::NonManifoldFacet { .. } => "NonManifoldFacet",
        ConflictError::RidgeFan { .. } => "RidgeFan",
        ConflictError::DisconnectedBoundary { .. } => "DisconnectedBoundary",
        ConflictError::OpenBoundary { .. } => "OpenBoundary",
        ConflictError::InvalidStartSimplex { .. } => "InvalidStartSimplex",
        ConflictError::InvalidBoundaryFacet { .. } => "InvalidBoundaryFacet",
        ConflictError::PredicateError { .. } => "PredicateError",
        ConflictError::ConflictSimplexNotFound { .. } => "ConflictSimplexNotFound",
        ConflictError::FacetIndexOutOfBounds { .. } => "FacetIndexOutOfBounds",
        ConflictError::CanonicalFacetCacheEntryMissing { .. } => "CanonicalFacetCacheEntryMissing",
        ConflictError::InvalidSimplexArity { .. } => "InvalidSimplexArity",
        ConflictError::MissingSimplexVertex { .. } => "MissingSimplexVertex",
        ConflictError::InternalInconsistency { .. } => "InternalInconsistency",
    }
}

/// Formats a compact summary for cavity-boundary extraction failures.
fn cavity_conflict_error_summary(error: &ConflictError) -> String {
    match error {
        ConflictError::UnsupportedTopology { topology } => {
            format!("unsupported_topology {topology:?}")
        }
        ConflictError::NonManifoldFacet {
            facet_hash,
            simplex_count,
        } => format!("non_manifold_facet facet_hash={facet_hash:#x} simplex_count={simplex_count}"),
        ConflictError::RidgeFan {
            facet_count,
            ridge_vertex_count,
            extra_simplices,
        } => format!(
            "ridge_fan facet_count={facet_count} ridge_vertex_count={ridge_vertex_count} \
             extra_simplices={}",
            extra_simplices.len()
        ),
        ConflictError::DisconnectedBoundary {
            visited,
            total,
            disconnected_simplices,
        } => format!(
            "disconnected_boundary visited={visited} total={total} disconnected_simplices={}",
            disconnected_simplices.len()
        ),
        ConflictError::OpenBoundary {
            facet_count,
            ridge_vertex_count,
            open_simplex,
        } => format!(
            "open_boundary facet_count={facet_count} ridge_vertex_count={ridge_vertex_count} \
             open_simplex={open_simplex:?}"
        ),
        ConflictError::InvalidStartSimplex { simplex_key } => {
            format!("invalid_start_simplex simplex_key={simplex_key:?}")
        }
        ConflictError::InvalidBoundaryFacet { source } => {
            format!("invalid_boundary_facet source={source}")
        }
        ConflictError::PredicateError { source } => {
            format!("predicate_error source={source}")
        }
        ConflictError::ConflictSimplexNotFound { simplex_key } => {
            format!("conflict_simplex_not_found simplex_key={simplex_key:?}")
        }
        ConflictError::FacetIndexOutOfBounds {
            simplex_key,
            facet_index,
            exclusive_upper_bound,
        } => {
            format!(
                "facet_index_out_of_bounds simplex_key={simplex_key:?} facet_index={facet_index} \
                 exclusive_upper_bound={exclusive_upper_bound}"
            )
        }
        ConflictError::CanonicalFacetCacheEntryMissing {
            simplex_key,
            facet_index,
            facet_hash,
        } => {
            format!(
                "canonical_facet_cache_entry_missing simplex_key={simplex_key:?} \
                 facet_index={facet_index} facet_hash={facet_hash:#x}"
            )
        }
        ConflictError::InvalidSimplexArity {
            simplex_key,
            expected,
            found,
        } => {
            format!(
                "invalid_simplex_arity simplex_key={simplex_key:?} expected={expected} \
                 found={found}"
            )
        }
        ConflictError::MissingSimplexVertex {
            simplex_key,
            vertex_key,
        } => {
            format!("missing_simplex_vertex simplex_key={simplex_key:?} vertex_key={vertex_key:?}")
        }
        ConflictError::InternalInconsistency { site } => {
            format!("internal_inconsistency site={site}")
        }
    }
}

/// Bound diagnostic frontier lists independently of the repair frontier.
fn frontier_preview(field: &str, keys: &[SimplexKey]) -> String {
    let preview = &keys[..keys.len().min(RIDGE_SAMPLE_LIMIT)];
    let omitted = keys.len() - preview.len();
    format!("{field}={preview:?} omitted={omitted}")
}

/// Trace the entire reduction chain once its first failure claims a sample.
fn log_cavity_reduction_event<F>(
    enabled: bool,
    iteration: usize,
    conflict_simplices: &SimplexKeyBuffer,
    event: F,
) where
    F: FnOnce() -> String,
{
    if !enabled {
        return;
    }

    let conflict_preview = &conflict_simplices[..conflict_simplices.len().min(12)];
    let event = deferred_display(event);
    tracing::trace!(
        target: "delaunay::cavity_reduction",
        iteration,
        conflict_simplices = conflict_simplices.len(),
        %event,
        ?conflict_preview,
        conflict_omitted = conflict_simplices.len() - conflict_preview.len(),
        "cavity-reduction event"
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Diagnostic helper keeps retryable skip instrumentation centralized"
)]
/// Emits a single structured line for a retryable conflict-region skip after rollback.
///
/// Logging after rollback lets the trace report both the state we tried to modify and
/// the restored simplex/vertex counts that future attempts will see.
fn log_retryable_conflict_skip(
    bulk_index: Option<usize>,
    uuid: Uuid,
    attempt: usize,
    max_attempts: usize,
    used_perturbation: bool,
    will_retry: bool,
    simplices_before_attempt: usize,
    vertices_before_attempt: usize,
    simplices_after_rollback: usize,
    vertices_after_rollback: usize,
    detail: &impl Display,
    error: &InsertionError,
) {
    let mut bulk_index_buffer = NumBuffer::new();
    let bulk_index_display =
        bulk_index.map_or("n/a", |index| index.format_into(&mut bulk_index_buffer));
    tracing::debug!(
        target: "delaunay::retryable_skip",
        bulk_index = %bulk_index_display,
        uuid = %uuid,
        attempt,
        max_attempts,
        used_perturbation,
        rolled_back = true,
        will_retry,
        simplices_before_attempt,
        vertices_before_attempt,
        simplices_after_rollback,
        vertices_after_rollback,
        conflict = %detail,
        error = ?insertion_error_kind(error),
        "retryable conflict-region skip after rollback"
    );
}

/// Keep the typed coordinate witness available without exposing it at DEBUG.
fn trace_duplicate_skip(error: &InsertionError) {
    tracing::debug!(target: "delaunay::insertion", reason = "duplicate coordinates", "skipped insertion");
    if let InsertionError::DuplicateCoordinates { coordinates } = error {
        tracing::trace!(target: "delaunay::insertion", ?coordinates, "duplicate vertex");
    }
}

/// Telemetry counters for duplicate-coordinate detection.
#[must_use]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DuplicateDetectionMetrics {
    /// Total number of duplicate-coordinate checks executed.
    pub total_checks: u64,
    /// Number of checks that successfully used the hash grid.
    pub grid_used: u64,
    /// Number of checks that fell back to a non-grid scan.
    pub grid_fallbacks: u64,
    /// Total candidate vertices inspected during grid-based checks.
    pub grid_candidates: u64,
}

/// A shareable collector for duplicate detection during synchronous operations.
///
/// Clones share one coherent set of counters. Install a scope on each worker
/// that should contribute to the same snapshot. Counts accumulate across
/// scopes and saturate at [`u64::MAX`]. Start a new collector to reset them.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::diagnostics::{DuplicateDetectionCollector, DuplicateDetectionMetrics};
/// use delaunay::prelude::triangulation::{FastKernel, Triangulation};
///
/// let collector = DuplicateDetectionCollector::default();
/// collector.scope(|| {
///     let current: Option<DuplicateDetectionMetrics> =
///         Triangulation::<FastKernel<f64>, (), (), 2>::duplicate_detection_metrics();
///     assert_eq!(current, Some(collector.snapshot()));
/// });
/// assert_eq!(collector.snapshot().total_checks, 0);
/// ```
#[derive(Clone, Default)]
pub struct DuplicateDetectionCollector {
    metrics: Arc<Mutex<DuplicateDetectionMetrics>>,
}

impl fmt::Debug for DuplicateDetectionCollector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // A formatter can query this collector again from its writer.
        let metrics = self.snapshot();
        f.debug_struct("DuplicateDetectionCollector")
            .field("metrics", &metrics)
            .finish()
    }
}

thread_local! {
    static ACTIVE_COLLECTOR: RefCell<Option<DuplicateDetectionCollector>> = const { RefCell::new(None) };
}

impl DuplicateDetectionCollector {
    /// Collects checks on this thread until the closure returns or unwinds.
    /// Nested scopes temporarily replace their parent collector.
    /// During thread shutdown, if the collector slot has already been destroyed,
    /// the operation still runs with collection disabled.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::diagnostics::DuplicateDetectionCollector;
    /// use delaunay::prelude::triangulation::{FastKernel, Triangulation};
    ///
    /// let collector = DuplicateDetectionCollector::default();
    /// let active = collector.scope(Triangulation::<FastKernel<f64>, (), (), 2>::duplicate_detection_metrics);
    /// assert_eq!(active, Some(collector.snapshot()));
    /// ```
    pub fn scope<R>(&self, operation: impl FnOnce() -> R) -> R {
        let _restore = ACTIVE_COLLECTOR
            .try_with(|slot| {
                DropGuard::new(slot.replace(Some(self.clone())), |previous| {
                    ACTIVE_COLLECTOR.set(previous);
                })
            })
            .ok();
        operation()
    }

    /// Keep every read and update on the same poison-recovery path.
    fn lock(&self) -> MutexGuard<'_, DuplicateDetectionMetrics> {
        match self.metrics.lock() {
            Ok(metrics) => metrics,
            // No user code runs while this lock is held, but retain the last
            // coherent counter state if an internal panic ever poisons it.
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Publish the four counters together so concurrent snapshots stay coherent.
    fn record(&self, used_grid: bool, candidate_count: usize, fell_back: bool) {
        let mut metrics = self.lock();
        let mut next = *metrics;
        next.total_checks = next.total_checks.saturating_add(1);
        if used_grid {
            next.grid_used = next.grid_used.saturating_add(1);
            next.grid_candidates = next.grid_candidates.saturating_add(candidate_count as u64);
        }
        if fell_back {
            next.grid_fallbacks = next.grid_fallbacks.saturating_add(1);
        }
        *metrics = next;
    }

    /// Copies all four counters under the same lock.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::diagnostics::DuplicateDetectionCollector;
    ///
    /// let collector = DuplicateDetectionCollector::default();
    /// let worker = collector.clone();
    /// assert_eq!(worker.snapshot(), collector.snapshot());
    /// assert_eq!(collector.snapshot().total_checks, 0);
    /// ```
    pub fn snapshot(&self) -> DuplicateDetectionMetrics {
        *self.lock()
    }
}

pub(crate) fn record_duplicate_detection_metrics(
    used_grid: bool,
    candidate_count: usize,
    fell_back: bool,
) {
    // A caller's thread-local destructor can outlive our optional collector.
    let _ = ACTIVE_COLLECTOR.try_with(|slot| {
        if let Some(collector) = slot.borrow().as_ref() {
            collector.record(used_grid, candidate_count, fell_back);
        }
    });
}

struct TryInsertImplOk {
    /// Inserted vertex key plus an optional locate hint for the caller.
    inserted: (VertexKey, Option<SimplexKey>),
    /// Number of simplices removed during local non-manifold repair.
    simplices_removed: usize,
    /// Suspicion flags observed during the insertion attempt.
    suspicion: SuspicionFlags,
    /// Simplices touched by insertion that should seed follow-up local repair.
    ///
    /// This includes live simplices created by the insertion plus simplices that were shrunk
    /// out of the final conflict region so higher layers can revisit nearby
    /// Delaunay violations without rediscovering the inserted vertex star globally.
    repair_seed_simplices: SimplexKeyBuffer,
    /// Live simplices whose realized geometry was newly created by this insertion.
    realization_validation_simplices: SimplexKeyBuffer,
    /// Whether the insertion path can leave local Delaunay work for the caller.
    ///
    /// Clean interior Bowyer-Watson insertions preserve the Delaunay property.
    /// Exterior hull extensions and suspicious fallback/repair paths still need
    /// a local flip-repair pass.
    delaunay_repair_required: bool,
}

/// Local state checked after wiring a cavity or extending the hull.
struct InsertionFrontier {
    hint: Option<SimplexKey>,
    simplices_removed: usize,
    oriented: SimplexKeyBuffer,
}

/// Result of filling one insertion cavity, including the follow-up Delaunay
/// repair requirements that depend on how the cavity was shaped.
struct CavityInsertionOutcome {
    /// Locate hint for the next insertion.
    hint: Option<SimplexKey>,
    /// Number of simplices removed during local non-manifold repair.
    simplices_removed: usize,
    /// Simplices touched by insertion that should seed follow-up local repair.
    repair_seed_simplices: SimplexKeyBuffer,
    /// Live simplices whose realized geometry was newly created by this cavity fill.
    realization_validation_simplices: SimplexKeyBuffer,
    /// Whether this cavity path can leave Delaunay work for the caller.
    delaunay_repair_required: bool,
}

enum InsertionSite<'a> {
    Interior {
        start_simplex: SimplexKey,
        conflict_simplices: Cow<'a, SimplexKeyBuffer>,
    },
    Exterior {
        conflict_simplices: Option<Cow<'a, SimplexKeyBuffer>>,
        repair_seed_simplices: SimplexKeyBuffer,
    },
}

/// Internal insertion result that preserves the user-facing outcome plus
/// hidden repair seeding used by batch/debug construction paths.
pub(crate) struct DetailedInsertionResult {
    /// Public insertion outcome returned to higher layers.
    pub outcome: InsertionOutcome,
    /// Public statistics collected while attempting the insertion.
    pub stats: InsertionStatistics,
    /// Internal path telemetry collected while attempting the insertion.
    pub telemetry: InsertionTelemetry,
    /// Local simplices that should seed the caller's Delaunay repair set.
    pub repair_seed_simplices: SimplexKeyBuffer,
    /// Whether callers should run Delaunay repair over `repair_seed_simplices`.
    pub delaunay_repair_required: bool,
}

/// Input and derived geometry reused by every perturbation attempt inside one
/// rollback window.
pub(crate) struct PreparedInsertion<U, const D: usize> {
    stats: InsertionStatistics,
    telemetry: InsertionTelemetry,
    original_coords: [f64; D],
    current_vertex: Vertex<U, D>,
    hint: Option<SimplexKey>,
    local_scale: f64,
    duplicate_tolerance: DedupTolerance,
}

impl<U, const D: usize> PreparedInsertion<U, D> {
    /// Hand the admitted site to a geometry-specific insertion path.
    pub(crate) fn into_vertex(self) -> Vertex<U, D> {
        self.current_vertex
    }
}

// =============================================================================
// Geometric Operations (Requires Extra Numeric Conversion Bounds)
// =============================================================================

impl<K, U, V, const D: usize> Triangulation<K, U, V, D>
where
    K: Kernel<D, Scalar = f64>,
{
    /// Runs Level 4 insertion without assuming a Delaunay conflict cavity.
    ///
    /// An empty explicit conflict set selects the containing simplex's stellar
    /// subdivision for interior points, or hull extension for exterior points.
    /// The caller must select Euclidean geometry before entering this path.
    pub(crate) fn insert_vertex_preserving_realization(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<VertexKey, InsertionError> {
        if D > 0 && self.tds.number_of_simplices() == 0 {
            return Err(InsertionError::PublishedOwnerBootstrapRequiresBuilder { dimension: D });
        }
        let mut prepared = self.prepare_insertion(vertex, None, None);
        if let Some(DetailedInsertionResult {
            outcome: InsertionOutcome::Skipped { error },
            ..
        }) = self.duplicate_skip(&mut prepared, None)
        {
            return Err(error);
        }

        let mut transaction = TriangulationRollbackTransaction::begin(self);
        let conflict = SimplexKeyBuffer::new();
        let result = Self::insert_prepared_in_rollback_window(
            &mut transaction,
            prepared,
            Some(&conflict),
            0,
            0,
            None,
            None,
            InsertionTelemetryMode::CountsOnly,
            false,
            true,
        )?;
        let vertex_key = match result.outcome {
            InsertionOutcome::Inserted { vertex_key, .. } => vertex_key,
            InsertionOutcome::Skipped { error } => return Err(error),
        };
        // The generic adapter accepts non-Delaunay input and does not rely on
        // Level 5 cavity arguments or a caller's optional validation cadence.
        transaction
            .triangulation_mut()
            .validate_realization()
            .map_err(|source| InsertionError::RealizationValidationFailed { source })?;
        transaction.commit();
        Ok(vertex_key)
    }
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D> {
    /// Returns a snapshot of the innermost [`DuplicateDetectionCollector::scope`]
    /// active on this thread, or `None` outside a scope.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::triangulation::{FastKernel, Triangulation};
    /// assert!(Triangulation::<FastKernel<f64>, (), (), 3>::duplicate_detection_metrics().is_none());
    /// ```
    #[must_use]
    pub fn duplicate_detection_metrics() -> Option<DuplicateDetectionMetrics> {
        ACTIVE_COLLECTOR
            .try_with(|slot| {
                slot.borrow()
                    .as_ref()
                    .map(DuplicateDetectionCollector::snapshot)
            })
            .unwrap_or_default()
    }
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D>
where
    K: Kernel<D, Scalar = f64>,
{
    /// Runs detailed insertion with a scaffolding-specific degeneracy policy.
    ///
    /// Periodic image construction may retry a zero-volume realization while
    /// ordinary Euclidean callers retain the stricter public retry contract.
    #[expect(
        clippy::too_many_arguments,
        reason = "Internal scaffolding insertion extends the detailed retry context"
    )]
    pub(crate) fn insert_detailed_with_retry_policy(
        &mut self,
        vertex: Vertex<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        hint: Option<SimplexKey>,
        perturbation_seed: u64,
        index: Option<&mut HashGridIndex<D>>,
        bulk_index: Option<usize>,
        telemetry_mode: InsertionTelemetryMode,
        retry_degenerate_realization: bool,
    ) -> Result<DetailedInsertionResult, InsertionError> {
        self.insert_transactional_detailed(
            vertex,
            conflict_simplices,
            hint,
            DEFAULT_PERTURBATION_RETRIES,
            perturbation_seed,
            index,
            bulk_index,
            telemetry_mode,
            retry_degenerate_realization,
        )
    }

    /// Runs detailed insertion inside a caller-owned rollback window.
    ///
    /// Higher proof owners use this entry point to keep insertion, perturbation
    /// retries, repair, and postcondition checks inside one owner-level snapshot.
    pub(crate) fn insert_prepared_detailed_in_rollback_window<W>(
        transaction: &mut W,
        prepared: PreparedInsertion<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        perturbation_seed: u64,
        index: Option<&mut HashGridIndex<D>>,
        bulk_index: Option<usize>,
    ) -> Result<DetailedInsertionResult, InsertionError>
    where
        W: TriangulationRollbackWindow<K, U, V, D>,
    {
        Self::insert_prepared_in_rollback_window(
            transaction,
            prepared,
            conflict_simplices,
            DEFAULT_PERTURBATION_RETRIES,
            perturbation_seed,
            index,
            bulk_index,
            InsertionTelemetryMode::CountsOnly,
            false,
            true,
        )
    }

    /// Transactional insertion with automatic rollback and perturbation retry,
    /// plus the local-repair seeds discovered while shaping the cavity.
    #[expect(
        clippy::too_many_arguments,
        reason = "Transactional insertion needs the bulk-index diagnostic context for #204 tracing"
    )]
    fn insert_transactional_detailed(
        &mut self,
        vertex: Vertex<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        hint: Option<SimplexKey>,
        max_perturbation_attempts: usize,
        perturbation_seed: u64,
        index: Option<&mut HashGridIndex<D>>,
        bulk_index: Option<usize>,
        telemetry_mode: InsertionTelemetryMode,
        retry_degenerate_realization: bool,
    ) -> Result<DetailedInsertionResult, InsertionError> {
        let mut prepared = self.prepare_insertion(vertex, hint, index.as_deref());

        // Rejecting an unchanged duplicate does not need a rollback journal.
        if let Some(skipped) = self.duplicate_skip(&mut prepared, index.as_deref()) {
            return Ok(skipped);
        }

        let mut transaction = TriangulationRollbackTransaction::begin(self);
        let result = Self::insert_prepared_in_rollback_window(
            &mut transaction,
            prepared,
            conflict_simplices,
            max_perturbation_attempts,
            perturbation_seed,
            index,
            bulk_index,
            telemetry_mode,
            retry_degenerate_realization,
            true,
        )?;
        transaction.commit();
        Ok(result)
    }

    /// Derives retry geometry once before a rollback window starts so duplicate
    /// rejection remains snapshot-free for ordinary triangulation callers.
    pub(crate) fn prepare_insertion(
        &self,
        vertex: Vertex<U, D>,
        hint: Option<SimplexKey>,
        index: Option<&HashGridIndex<D>>,
    ) -> PreparedInsertion<U, D> {
        let original_coords = *vertex.point().coords();
        // Grid candidates guide location only. Both tolerances come from the geometry.
        // A distant representative must not inflate the ULP floor. The
        // actual distance test below uses the unrounded original coordinates.
        let scale_coords = match self.global_topology() {
            GlobalTopology::Toroidal { domain, .. } => {
                *domain.insertion_representative(vertex.point()).coords()
            }
            _ => original_coords,
        };
        let (local_scale, duplicate_tolerance) = self.insertion_scales(&scale_coords, hint);
        let hint =
            hint.or_else(|| self.select_locate_hint_from_hash_grid(&original_coords, index?));

        let stats = InsertionStatistics {
            attempts: 1,
            ..InsertionStatistics::default()
        };
        PreparedInsertion {
            stats,
            telemetry: InsertionTelemetry::default(),
            original_coords,
            current_vertex: vertex,
            hint,
            local_scale,
            duplicate_tolerance,
        }
    }

    /// Converts a duplicate-coordinate observation into the standard unchanged
    /// insertion result without opening or mutating a rollback window.
    pub(crate) fn duplicate_skip(
        &self,
        prepared: &mut PreparedInsertion<U, D>,
        index: Option<&HashGridIndex<D>>,
    ) -> Option<DetailedInsertionResult> {
        let error = self.duplicate_coordinates_error(
            prepared.current_vertex.point(),
            prepared.duplicate_tolerance,
            index,
        )?;
        prepared.stats.result = InsertionResult::SkippedDuplicate;
        trace_duplicate_skip(&error);
        Some(DetailedInsertionResult {
            outcome: InsertionOutcome::Skipped { error },
            stats: prepared.stats,
            telemetry: prepared.telemetry,
            repair_seed_simplices: SimplexKeyBuffer::new(),
            delaunay_repair_required: false,
        })
    }

    /// Executes every perturbation attempt against one rollback journal.
    ///
    /// Failed attempts restore the TDS in place before retrying. Every skipped
    /// or error return also leaves the window restored, while success leaves the
    /// inserted state ready for the caller-selected owner to commit.
    #[expect(
        clippy::too_many_lines,
        reason = "The attempt loop keeps rollback, retry classification, and telemetry together"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "The attempt engine carries the existing retry, index, and diagnostic policy"
    )]
    fn insert_prepared_in_rollback_window<W>(
        transaction: &mut W,
        mut prepared: PreparedInsertion<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        max_perturbation_attempts: usize,
        perturbation_seed: u64,
        mut index: Option<&mut HashGridIndex<D>>,
        bulk_index: Option<usize>,
        telemetry_mode: InsertionTelemetryMode,
        retry_degenerate_realization: bool,
        initial_duplicate_checked: bool,
    ) -> Result<DetailedInsertionResult, InsertionError>
    where
        W: TriangulationRollbackWindow<K, U, V, D>,
    {
        // Only grow the cache once the initial duplicate check has passed.
        transaction
            .triangulation_mut()
            .ensure_duplicate_index_cell_size(index.as_deref_mut(), prepared.duplicate_tolerance);

        // Base perturbation epsilon: ≈ √machine_epsilon for f64.
        let epsilon_value: f64 = 1e-8;

        for attempt in 0..=max_perturbation_attempts {
            prepared.stats.attempts = attempt + 1;

            // Attempt 0 uses the caller's coordinates verbatim; later attempts apply a
            // deterministic signed perturbation so the same seed reproduces the same path.
            if attempt > 0 {
                let mut perturbed_coords = prepared.original_coords;
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_possible_wrap,
                    reason = "attempt is at most DEFAULT_PERTURBATION_RETRIES (3), fits in i32"
                )]
                let scale_factor = 10.0_f64.powi(attempt as i32);
                let perturbation_scale = epsilon_value * scale_factor * prepared.local_scale;
                for (idx, coord) in perturbed_coords.iter_mut().enumerate() {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "D is a const-generic triangulation dimension and practical dimensions are tiny"
                    )]
                    let coord_scale = (idx + 1) as f64;
                    let signed_perturbation = if perturbation_seed == 0 {
                        if (attempt + idx) % 2 == 0 {
                            perturbation_scale
                        } else {
                            -perturbation_scale
                        }
                    } else {
                        let mix = perturbation_seed
                            ^ ((attempt as u64) << 32)
                            ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        if mix & 1 == 0 {
                            perturbation_scale
                        } else {
                            -perturbation_scale
                        }
                    };
                    *coord = signed_perturbation.mul_add(coord_scale, *coord);
                }

                let perturbed_point = Point::try_new(perturbed_coords)
                    .map_err(|source| InsertionError::PerturbedCoordinateInvalid { source })?;
                prepared.current_vertex = prepared.current_vertex.into_detached_at(perturbed_point);
            }

            if (!initial_duplicate_checked || attempt > 0)
                && let Some(skipped) = transaction
                    .triangulation_mut()
                    .duplicate_skip(&mut prepared, index.as_deref())
            {
                return Ok(skipped);
            }

            let (simplices_before_attempt, vertices_before_attempt) = {
                let triangulation = transaction.triangulation_mut();
                (
                    triangulation.tds.number_of_simplices(),
                    triangulation.tds.number_of_vertices(),
                )
            };

            let result = Self::try_insert_with_topology_safety_net(
                transaction,
                &prepared.current_vertex,
                conflict_simplices,
                prepared.hint,
                attempt,
                &mut prepared.telemetry,
                telemetry_mode,
            );

            match result {
                Ok(TryInsertImplOk {
                    inserted,
                    simplices_removed,
                    repair_seed_simplices,
                    delaunay_repair_required,
                    ..
                }) => {
                    let (vertex_key, hint) = inserted;
                    // Failed attempts roll back geometry only. Move the payload once,
                    // while the new vertex is still in the rollback window.
                    if let Some(data) = prepared.current_vertex.data {
                        transaction
                            .triangulation_mut()
                            .tds
                            .set_vertex_data(vertex_key, Some(data))
                            .map_err(|source| InsertionError::TopologyValidation {
                                source: source.into_inner(),
                            })?;
                    }
                    prepared.stats.simplices_removed_during_repair = simplices_removed;
                    prepared.stats.result = InsertionResult::Inserted;
                    #[cfg(debug_assertions)]
                    if attempt > 0 {
                        tracing::debug!(target: "delaunay::insertion", attempt, "perturbation resolved geometric degeneracy");
                    }

                    // Only the successful attempt updates the duplicate index. A
                    // higher-level owner invalidates that index if a later post-step rolls back.
                    if let Some(index) = index.as_deref_mut()
                        && let Some(coords) = transaction
                            .triangulation_mut()
                            .tds
                            .vertex(vertex_key)
                            .map(|vertex| *vertex.point().coords())
                    {
                        index.insert_vertex(vertex_key, &coords);
                    }

                    return Ok(DetailedInsertionResult {
                        outcome: InsertionOutcome::Inserted { vertex_key, hint },
                        stats: prepared.stats,
                        telemetry: prepared.telemetry,
                        repair_seed_simplices,
                        delaunay_repair_required,
                    });
                }
                Err(error) => {
                    transaction.restore_rollback_tds();

                    if matches!(error, InsertionError::DuplicateCoordinates { .. }) {
                        prepared.stats.result = InsertionResult::SkippedDuplicate;
                        trace_duplicate_skip(&error);
                        return Ok(DetailedInsertionResult {
                            outcome: InsertionOutcome::Skipped { error },
                            stats: prepared.stats,
                            telemetry: prepared.telemetry,
                            repair_seed_simplices: SimplexKeyBuffer::new(),
                            delaunay_repair_required: false,
                        });
                    }

                    let is_retryable = error.is_retryable()
                        || (retry_degenerate_realization
                            && matches!(
                                error,
                                InsertionError::RealizationValidationFailed {
                                    source:
                                        TriangulationRealizationValidationError::DegenerateSimplex { .. },
                                }
                            ));

                    if !is_retryable {
                        return Err(error);
                    }
                    let will_retry = attempt < max_perturbation_attempts;
                    if retryable_skip_trace_enabled()
                        && let Some(detail) = retryable_conflict_trace_detail(&error)
                    {
                        let (simplices_after_rollback, vertices_after_rollback) = {
                            let triangulation = transaction.triangulation_mut();
                            (
                                triangulation.tds.number_of_simplices(),
                                triangulation.tds.number_of_vertices(),
                            )
                        };
                        log_retryable_conflict_skip(
                            bulk_index,
                            prepared.current_vertex.uuid(),
                            attempt + 1,
                            max_perturbation_attempts + 1,
                            attempt > 0,
                            will_retry,
                            simplices_before_attempt,
                            vertices_before_attempt,
                            simplices_after_rollback,
                            vertices_after_rollback,
                            &detail,
                            &error,
                        );
                    }

                    #[cfg(debug_assertions)]
                    {
                        tracing::debug!(target: "delaunay::insertion",
                            uuid = %prepared.current_vertex.uuid(),
                            attempt = attempt + 1,
                            max_attempts = max_perturbation_attempts + 1,
                            will_retry,
                            error = ?insertion_error_kind(&error),
                            "insertion attempt rolled back"
                        );
                        tracing::trace!(target: "delaunay::insertion",
                            uuid = %prepared.current_vertex.uuid(), attempt = attempt + 1, %error,
                            "insertion attempt failure detail"
                        );
                    }
                    if !will_retry {
                        prepared.stats.result = InsertionResult::SkippedDegeneracy;
                        return Ok(DetailedInsertionResult {
                            outcome: InsertionOutcome::Skipped { error },
                            stats: prepared.stats,
                            telemetry: prepared.telemetry,
                            repair_seed_simplices: SimplexKeyBuffer::new(),
                            delaunay_repair_required: false,
                        });
                    }
                }
            }
        }

        Err(InsertionError::TopologyValidation {
            source: TdsError::InconsistentDataStructure {
                message: "insertion retry loop exhausted without producing an outcome".to_string(),
            },
        })
    }

    fn select_locate_hint_from_hash_grid(
        &self,
        coords: &[f64; D],
        index: &HashGridIndex<D>,
    ) -> Option<SimplexKey> {
        let mut best: Option<(f64, SimplexKey)> = None;

        index.for_each_candidate_vertex_key(coords, |vkey| {
            let Some(vertex) = self.tds.vertex(vkey) else {
                return true;
            };

            let Some(simplex_key) = vertex.incident_simplex() else {
                return true;
            };

            if !self.tds.contains_simplex(simplex_key) {
                return true;
            }

            if let Some(distance) = vertex_distance(vertex, coords)
                && best.is_none_or(|(best_dist, _)| distance < best_dist)
            {
                best = Some((distance, simplex_key));
            }

            true
        });

        best.map(|(_, simplex_key)| simplex_key)
    }

    /// Share the raw nearest distance between perturbation and duplicate
    /// detection. Only perturbation applies the absolute distance floor.
    fn insertion_scales(
        &self,
        coords: &[f64; D],
        hint: Option<SimplexKey>,
    ) -> (f64, DedupTolerance) {
        let nearest = self.nearest_vertex_distance(coords, hint);
        let local = nearest.unwrap_or(1.0).max(DEFAULT_TOLERANCE_F64);
        (local, self.duplicate_tolerance(coords, hint, nearest))
    }

    /// Use the local simplex span when a valid hint exists.
    fn duplicate_tolerance(
        &self,
        coords: &[f64; D],
        hint: Option<SimplexKey>,
        nearest: Option<f64>,
    ) -> DedupTolerance {
        if let Some(simplex_key) = hint
            && let Some(simplex) = self.tds.simplex(simplex_key)
        {
            return duplicate_coordinate_tolerance_from_references(
                coords,
                simplex.vertices().iter().filter_map(|&vertex_key| {
                    self.tds
                        .vertex(vertex_key)
                        .map(|vertex| vertex.point().coords())
                }),
            );
        }

        let Some(feature_scale) = nearest else {
            return DedupTolerance::DEFAULT_RELATIVE;
        };
        let magnitude_scale = coords.iter().fold(feature_scale, |scale, coordinate| {
            scale.max(coordinate.abs())
        });
        scale_aware_duplicate_coordinate_tolerance(feature_scale, magnitude_scale)
    }

    /// Rebuilds the duplicate index when a scale-aware tolerance grows beyond
    /// the current grid cell size, preserving complete candidate coverage.
    fn ensure_duplicate_index_cell_size(
        &self,
        index: Option<&mut HashGridIndex<D>>,
        tolerance: DedupTolerance,
    ) {
        let Some(index) = index else {
            return;
        };
        let tolerance = tolerance.get();
        if !HashGridIndex::<D>::supports_dimension() || index.cell_size() >= tolerance {
            return;
        }

        let rebuild_cell_size =
            Self::duplicate_index_rebuild_cell_size(index.cell_size(), tolerance);
        let Ok(mut rebuilt) = HashGridIndex::try_new(rebuild_cell_size) else {
            return;
        };
        for (vkey, vertex) in self.tds.vertices() {
            rebuilt.insert_vertex(vkey, vertex.point().coords());
        }
        *index = rebuilt;
    }

    /// Returns a rebuild cell size that preserves duplicate-candidate coverage
    /// while amortizing small tolerance increases.
    fn duplicate_index_rebuild_cell_size(current_cell_size: f64, tolerance: f64) -> f64 {
        let grown = current_cell_size * DUPLICATE_INDEX_REBUILD_GROWTH_FACTOR;
        if grown.is_finite() && grown > tolerance {
            grown
        } else {
            tolerance
        }
    }

    /// Check for near-duplicate coordinates using the hash grid when available, with a
    /// linear-scan fallback (O(n·D) per insertion) if the index is unavailable/unusable.
    fn duplicate_coordinates_error(
        &self,
        point: &Point<D>,
        tolerance: DedupTolerance,
        index: Option<&HashGridIndex<D>>,
    ) -> Option<InsertionError> {
        let coords = point.coords();
        let mut duplicate_found = false;
        let make_duplicate_error = || {
            let coordinates = CoordinateValues::from_numeric_slice(coords);
            InsertionError::DuplicateCoordinates { coordinates }
        };

        // A Euclidean grid cannot establish absence across a periodic seam.
        if let GlobalTopology::Toroidal { domain, .. } = self.global_topology() {
            record_duplicate_detection_metrics(false, 0, true);
            return self
                .tds
                .vertices()
                .any(|(_, vertex)| domain.within_distance(point, vertex.point(), tolerance))
                .then(make_duplicate_error);
        }

        if let Some(index) = index
            && index.covers_distance(coords, tolerance)
        {
            let mut candidate_count = 0usize;
            let used_index = index.for_each_candidate_vertex_key(coords, |vkey| {
                candidate_count = candidate_count.saturating_add(1);
                let Some(vertex) = self.tds.vertex(vkey) else {
                    return true;
                };

                let vcoords = vertex.point().coords();
                if coords_within_epsilon_inclusive(vcoords, coords, tolerance) {
                    duplicate_found = true;
                    return false;
                }

                true
            });
            record_duplicate_detection_metrics(used_index, candidate_count, !used_index);

            if duplicate_found {
                return Some(make_duplicate_error());
            }

            if used_index {
                return None;
            }
        } else {
            record_duplicate_detection_metrics(false, 0, true);
        }

        for (_, existing_vertex) in self.tds.vertices() {
            let existing_coords = existing_vertex.point().coords();
            if coords_within_epsilon_inclusive(coords, existing_coords, tolerance) {
                duplicate_found = true;
                break;
            }
        }

        if duplicate_found {
            Some(make_duplicate_error())
        } else {
            None
        }
    }

    /// Duplicate tests need the actual local scale, including subnormal distances.
    fn nearest_vertex_distance(&self, coords: &[f64; D], hint: Option<SimplexKey>) -> Option<f64> {
        if self.tds.number_of_vertices() == 0 {
            return Some(1.0);
        }
        if let Some(simplex) = hint.and_then(|key| self.tds.simplex(key))
            && let Some(nearest) = simplex
                .vertices()
                .iter()
                .filter_map(|&key| self.tds.vertex(key))
                .filter_map(|vertex| vertex_distance(vertex, coords))
                .reduce(f64::min)
        {
            return Some(nearest);
        }
        self.tds
            .vertices()
            .filter_map(|(_, vertex)| vertex_distance(vertex, coords))
            .reduce(f64::min)
    }

    /// Attempt an insertion, and if Level 3 validation fails, roll back and try a
    /// conservative star-split fallback of the containing simplex.
    fn try_insert_with_topology_safety_net<W>(
        transaction: &mut W,
        vertex: &Vertex<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        hint: Option<SimplexKey>,
        attempt: usize,
        telemetry: &mut InsertionTelemetry,
        telemetry_mode: InsertionTelemetryMode,
    ) -> Result<TryInsertImplOk, InsertionError>
    where
        W: TriangulationRollbackWindow<K, U, V, D>,
    {
        let mut insert_ok = transaction.triangulation_mut().try_insert_impl(
            vertex,
            conflict_simplices,
            hint,
            telemetry,
            telemetry_mode,
        )?;

        if attempt > 0 {
            insert_ok.suspicion.perturbation_used = true;
        }
        if insert_ok.suspicion.is_suspicious() {
            insert_ok.delaunay_repair_required = true;
        }

        // Skip Level 3 validation during bootstrap (vertices but no simplices yet).
        if transaction.triangulation_mut().tds.number_of_simplices() == 0 {
            return Ok(insert_ok);
        }

        let validation_result = transaction
            .triangulation_mut()
            .validate_after_insertion_with_telemetry(
                insert_ok.suspicion,
                &insert_ok.realization_validation_simplices,
                telemetry,
                telemetry_mode,
            );
        if let Err(validation_err) = validation_result {
            // Roll back to snapshot and attempt a star-split fallback for interior points.
            transaction.restore_rollback_tds();
            return transaction
                .triangulation_mut()
                .try_star_split_fallback_after_topology_failure(
                    vertex,
                    hint,
                    attempt,
                    validation_err,
                    telemetry,
                    telemetry_mode,
                );
        }

        Ok(insert_ok)
    }

    /// Realization checks only surviving replacements, in their original order.
    /// The repair frontier may also include pre-existing neighbors.
    fn live_replacements(&self, mut replacements: SimplexKeyBuffer) -> SimplexKeyBuffer {
        replacements.retain(|key| self.tds.contains_simplex(*key));
        replacements
    }

    /// Splits an exact 2D boundary edge from the located simplex before `SoS` turns it interior.
    ///
    /// This preserves the public construction contract for exact layered 2D
    /// inputs: a vertex whose physical coordinates lie on a hull edge should be
    /// inserted as a boundary split, even when symbolic perturbation gives point
    /// location an interior tie-break result. The returned insertion outcome
    /// seeds the usual local validation and repair bookkeeping.
    fn try_split_2d_boundary_edge_in_located_simplex(
        &mut self,
        v_key: VertexKey,
        point: &Point<D>,
        start_simplex: SimplexKey,
        telemetry: &mut InsertionTelemetry,
        telemetry_mode: InsertionTelemetryMode,
    ) -> Result<Option<TryInsertImplOk>, InsertionError> {
        if D != 2 {
            return Ok(None);
        }

        let split_started = telemetry_mode.start_timer();
        let split_result =
            split_2d_boundary_edge_in_simplex_if_needed(&mut self.tds, v_key, point, start_simplex);

        let new_simplices = match split_result {
            Ok(Some(new_simplices)) => {
                Self::record_hull_extension_telemetry(
                    telemetry,
                    split_started.map(|started| duration_nanos_saturating(started.elapsed())),
                );
                new_simplices
            }
            Ok(None) => return Ok(None),
            Err(err) => {
                Self::record_hull_extension_telemetry(
                    telemetry,
                    split_started.map(|started| duration_nanos_saturating(started.elapsed())),
                );
                return Err(err);
            }
        };

        self.canonicalize_local_positive_orientation(&new_simplices)?;

        let mut incident_repair_vertices = IncidentRepairVertexBuffer::new();
        Self::push_incident_repair_vertex(&mut incident_repair_vertices, v_key);
        self.extend_incident_repair_vertices(&new_simplices, &mut incident_repair_vertices);

        let mut repair_seed_simplices = SimplexKeyBuffer::new();
        append_live_unique_simplex_seeds(&self.tds, &new_simplices, &mut repair_seed_simplices);
        self.validate_local_orientation_for_simplices(&repair_seed_simplices)?;

        let hint = new_simplices.iter().copied().find(|&simplex_key| {
            self.tds
                .simplex(simplex_key)
                .is_some_and(|simplex| simplex.contains_vertex(v_key))
        });
        if let Some(incident_simplex) = hint {
            self.tds
                .set_incident_simplex_hint(v_key, incident_simplex)
                .map_err(|source| InsertionError::TopologyValidation { source })?;
        }

        self.repair_stale_incident_simplices(&incident_repair_vertices)?;
        self.validate_connectedness(&new_simplices, ReplacementOperation::Insertion)?;

        Ok(Some(TryInsertImplOk {
            inserted: (v_key, hint),
            simplices_removed: 0,
            suspicion: SuspicionFlags::default(),
            repair_seed_simplices,
            realization_validation_simplices: self.live_replacements(new_simplices),
            delaunay_repair_required: true,
        }))
    }

    /// After a Level 3 topology validation failure, try to recover by performing a star-split
    /// of the containing simplex (if the point can be re-located inside a simplex).
    ///
    /// Notes:
    /// - This fallback is only applicable when the point re-locates to [`LocateResult::InsideSimplex`].
    /// - We re-run Level 3 validation after the fallback to avoid "recovering" into an invalid state.
    fn try_star_split_fallback_after_topology_failure(
        &mut self,
        vertex: &Vertex<U, D>,
        hint: Option<SimplexKey>,
        attempt: usize,
        validation_err: InvariantError,
        telemetry: &mut InsertionTelemetry,
        telemetry_mode: InsertionTelemetryMode,
    ) -> Result<TryInsertImplOk, InsertionError> {
        let point = *vertex.point();
        let location = match locate_with_trace(&self.tds, &self.kernel, &point, hint) {
            Ok(trace) => {
                Self::record_locate_telemetry(telemetry, trace.result, &trace.stats);
                Ok(trace.result)
            }
            Err(error) => Err(error),
        };

        let Ok(LocateResult::InsideSimplex(start_simplex)) = location else {
            return Err(Self::invariant_error_to_insertion_error(validation_err));
        };

        let mut star_conflict = SimplexKeyBuffer::new();
        star_conflict.push(start_simplex);

        match self.try_insert_impl(
            vertex,
            Some(&star_conflict),
            Some(start_simplex),
            telemetry,
            telemetry_mode,
        ) {
            Ok(mut fallback_ok) => {
                fallback_ok.suspicion.fallback_star_split = true;
                if attempt > 0 {
                    fallback_ok.suspicion.perturbation_used = true;
                }
                fallback_ok.delaunay_repair_required = true;

                let validation_result = self.validate_after_insertion_with_telemetry(
                    fallback_ok.suspicion,
                    &fallback_ok.realization_validation_simplices,
                    telemetry,
                    telemetry_mode,
                );
                if let Err(fallback_validation_err) = validation_result {
                    return Err(Self::invariant_error_to_insertion_error(
                        fallback_validation_err,
                    ));
                }

                #[cfg(debug_assertions)]
                tracing::debug!(target: "delaunay::cavity", ?start_simplex, "star split fallback succeeded");

                Ok(fallback_ok)
            }
            Err(fallback_err) => Err(fallback_err),
        }
    }

    /// Ensure an interior insertion never proceeds with an empty conflict region.
    ///
    /// An empty conflict region would produce an empty cavity boundary, create no new simplices, and
    /// leave the inserted vertex isolated (not incident to any simplex), which breaks Level 3 topology
    /// validation via Euler characteristic.
    fn ensure_non_empty_conflict_simplices(
        conflict_simplices: Cow<'_, SimplexKeyBuffer>,
        fallback_simplex: SimplexKey,
    ) -> Cow<'_, SimplexKeyBuffer> {
        if !conflict_simplices.is_empty() {
            return conflict_simplices;
        }

        if let Cow::Owned(mut owned) = conflict_simplices {
            owned.push(fallback_simplex);
            Cow::Owned(owned)
        } else {
            let mut owned = SimplexKeyBuffer::new();
            owned.push(fallback_simplex);
            Cow::Owned(owned)
        }
    }

    /// Build the boundary facets for a "star-split" of the containing simplex.
    fn star_split_boundary_facets(start_simplex: SimplexKey) -> CavityBoundaryBuffer {
        (0..=D)
            .map(|i| {
                FacetHandle::from_validated(
                    start_simplex,
                    u8::try_from(i).expect("facet index must fit in u8"),
                )
            })
            .collect()
    }

    /// Reshape a conflict region until it yields a valid cavity boundary.
    ///
    /// Iteratively resolves cavity-boundary errors rather than immediately
    /// falling back to a star-split. Star-splits create non-Delaunay
    /// configurations that global flip repair must fix; in high dimensions this
    /// is extremely slow. The reduction rules are:
    ///
    /// - `RidgeFan`: shrink by removing extra fan simplices.
    /// - `DisconnectedBoundary`: expand through non-conflict neighbors, or
    ///   shrink if expansion cannot make progress.
    /// - `OpenBoundary`: shrink by removing the simplex with the dangling facet.
    #[expect(
        clippy::too_many_lines,
        reason = "Keep the cavity-reduction state machine together so reshape rules share one iteration budget"
    )]
    fn reduce_conflict_region_to_cavity_boundary(
        &self,
        conflict_simplices: &mut SimplexKeyBuffer,
        repair_seed_simplices: &mut SimplexKeyBuffer,
        delaunay_repair_required: &mut bool,
    ) -> Result<CavityBoundaryBuffer, ConflictError> {
        const MAX_CAVITY_ITERATIONS: usize = 32;

        let mut extraction_result = extract_cavity_boundary(&self.tds, conflict_simplices);

        // In D >= 4, connected manifold boundary incidence does not prove
        // that an arbitrary reshaped cavity is a PL ball. The exact Delaunay
        // conflict region and a one-simplex stellar split carry construction
        // proofs; the heuristic expand/shrink rules below do not.
        if D >= 4
            && self.topology_construction_provenance != TopologyConstructionProvenance::Unproven
            && extraction_result.is_err()
        {
            return extraction_result;
        }
        let mut iterations: usize = 0;
        let mut trace_cavity_reduction = false;
        let mut saw_ridge_fan_shrink = false;

        match &extraction_result {
            Ok(boundary) => {
                log_cavity_reduction_event(
                    trace_cavity_reduction,
                    iterations,
                    conflict_simplices,
                    || format!("initial_ok boundary_facets={}", boundary.len()),
                );
            }
            Err(err) => {
                trace_cavity_reduction = tracing::event_enabled!(
                    target: "delaunay::cavity_reduction", Level::TRACE,
                    message, iteration, conflict_simplices, event, conflict_preview, conflict_omitted,
                ) && TraceOptions::claim_cavity_reduction();
                log_cavity_reduction_event(
                    trace_cavity_reduction,
                    iterations,
                    conflict_simplices,
                    || format!("initial_err {}", cavity_conflict_error_summary(err)),
                );
            }
        }

        loop {
            if iterations >= MAX_CAVITY_ITERATIONS {
                log_cavity_reduction_event(
                    trace_cavity_reduction,
                    iterations,
                    conflict_simplices,
                    || "budget_exhausted".to_string(),
                );
                break;
            }
            iterations += 1;

            match &extraction_result {
                Err(ConflictError::RidgeFan {
                    extra_simplices, ..
                }) if !extra_simplices.is_empty() && conflict_simplices.len() > D + 1 => {
                    #[cfg(debug_assertions)]
                    tracing::debug!(target: "delaunay::cavity", remove_count = extra_simplices.len(),
                        conflict_simplices_before = conflict_simplices.len(),
                        dimension = D, "cavity reduction (RidgeFan shrink)");
                    log_cavity_reduction_event(
                        trace_cavity_reduction,
                        iterations,
                        conflict_simplices,
                        || frontier_preview("ridge_fan_shrink remove_simplices", extra_simplices),
                    );
                    saw_ridge_fan_shrink = true;
                    *delaunay_repair_required = true;
                    retain_simplices_and_record_removed(
                        conflict_simplices,
                        repair_seed_simplices,
                        |simplex_key| !extra_simplices.contains(&simplex_key),
                    );
                }
                Err(ConflictError::DisconnectedBoundary {
                    disconnected_simplices,
                    ..
                }) if !disconnected_simplices.is_empty() => {
                    let mut simplices_to_add = SimplexKeyBuffer::new();
                    if !saw_ridge_fan_shrink {
                        for &dc in disconnected_simplices {
                            if let Some(simplex) = self.tds.simplex(dc)
                                && let Some(neighbors) = simplex.neighbor_keys()
                            {
                                for neighbor_opt in neighbors {
                                    if let Some(nk) = neighbor_opt
                                        && !conflict_simplices.contains(&nk)
                                        && !simplices_to_add.contains(&nk)
                                    {
                                        simplices_to_add.push(nk);
                                    }
                                }
                            }
                        }
                    }

                    if !simplices_to_add.is_empty() {
                        *delaunay_repair_required = true;
                        #[cfg(debug_assertions)]
                        tracing::debug!(target: "delaunay::cavity", add_count = simplices_to_add.len(),
                            conflict_simplices_before = conflict_simplices.len(),
                            dimension = D, "cavity expansion (DisconnectedBoundary hole-fill)");
                        log_cavity_reduction_event(
                            trace_cavity_reduction,
                            iterations,
                            conflict_simplices,
                            || {
                                frontier_preview(
                                    "disconnected_boundary_expand add_simplices",
                                    &simplices_to_add,
                                )
                            },
                        );
                        conflict_simplices.extend(simplices_to_add);
                    } else if conflict_simplices.len() > D + 1 {
                        *delaunay_repair_required = true;
                        #[cfg(debug_assertions)]
                        tracing::debug!(target: "delaunay::cavity", remove_count = disconnected_simplices.len(),
                            conflict_simplices_before = conflict_simplices.len(),
                            dimension = D, "cavity reduction (DisconnectedBoundary shrink fallback)");
                        log_cavity_reduction_event(
                            trace_cavity_reduction,
                            iterations,
                            conflict_simplices,
                            || {
                                frontier_preview(
                                    "disconnected_boundary_shrink remove_simplices",
                                    disconnected_simplices,
                                )
                            },
                        );
                        retain_simplices_and_record_removed(
                            conflict_simplices,
                            repair_seed_simplices,
                            |simplex_key| !disconnected_simplices.contains(&simplex_key),
                        );
                    } else {
                        log_cavity_reduction_event(
                            trace_cavity_reduction,
                            iterations,
                            conflict_simplices,
                            || "disconnected_boundary_no_progress".to_string(),
                        );
                        break;
                    }
                }
                Err(ConflictError::OpenBoundary { open_simplex, .. })
                    if conflict_simplices.len() > D + 1 =>
                {
                    *delaunay_repair_required = true;
                    #[cfg(debug_assertions)]
                    tracing::debug!(target: "delaunay::cavity", ?open_simplex,
                        conflict_simplices_before = conflict_simplices.len(),
                        dimension = D, "cavity reduction (OpenBoundary shrink)");
                    log_cavity_reduction_event(
                        trace_cavity_reduction,
                        iterations,
                        conflict_simplices,
                        || format!("open_boundary_shrink open_simplex={open_simplex:?}"),
                    );
                    let open = *open_simplex;
                    retain_simplices_and_record_removed(
                        conflict_simplices,
                        repair_seed_simplices,
                        |simplex_key| simplex_key != open,
                    );
                }
                _ => {
                    log_cavity_reduction_event(
                        trace_cavity_reduction,
                        iterations,
                        conflict_simplices,
                        || "no_reduction_rule_matched".to_string(),
                    );
                    break;
                }
            }

            extraction_result = extract_cavity_boundary(&self.tds, conflict_simplices);
            match &extraction_result {
                Ok(boundary) => {
                    log_cavity_reduction_event(
                        trace_cavity_reduction,
                        iterations,
                        conflict_simplices,
                        || format!("reextract_ok boundary_facets={}", boundary.len()),
                    );
                }
                Err(err) => {
                    log_cavity_reduction_event(
                        trace_cavity_reduction,
                        iterations,
                        conflict_simplices,
                        || format!("reextract_err {}", cavity_conflict_error_summary(err)),
                    );
                }
            }
        }

        extraction_result
    }

    /// Repair excess facet incidences before checking orientation and connectivity.
    /// The removal budget is shared across all iterations for this insertion.
    fn repair_insertion_facets(
        &mut self,
        stage: CavityRepairStage,
        new_simplices: &SimplexKeyBuffer,
        incident_vertices: &mut IncidentRepairVertexBuffer,
        suspicion: &mut SuspicionFlags,
    ) -> Result<(usize, SimplexKeyBuffer), InsertionError> {
        let mut total_removed = 0;
        let mut frontier = SimplexKeyBuffer::new();
        let mut sharing_valid = true;
        for iteration in 1..=MAX_REPAIR_ITERATIONS {
            let Some(issues) = self.detect_local_facet_issues(new_simplices)? else {
                break;
            };
            // Removing arbitrary cells can restore facet degree without proving PL links.
            self.invalidate_link_construction_provenance();
            suspicion.repair_loop_entered = true;
            #[cfg(debug_assertions)]
            match stage {
                CavityRepairStage::PrimaryInsertion => tracing::debug!(target: "delaunay::cavity",
                    iteration, over_shared_facets = issues.len(), "removing simplices during cavity repair"),
                CavityRepairStage::FanTriangulation => tracing::debug!(target: "delaunay::hull",
                    iteration, over_shared_facets = issues.len(), "removing simplices during hull repair"),
            }

            let remaining = new_simplices.len().saturating_sub(total_removed);
            let repair = self.repair_local_facet_issues_with_frontier(&issues, remaining)?;
            for &key in &repair.affected_vertices {
                Self::push_incident_repair_vertex(incident_vertices, key);
            }
            if repair.removed_count == 0 {
                #[cfg(debug_assertions)]
                match stage {
                    CavityRepairStage::PrimaryInsertion => tracing::warn!(
                        target: "delaunay::cavity", iteration, "repair made no progress"),
                    CavityRepairStage::FanTriangulation => tracing::warn!(
                        target: "delaunay::hull", iteration, "repair made no progress"),
                }
                return Err(CavityFillingError::FacetRepairStalled {
                    stage,
                    iteration,
                    remaining_facets: issues.len(),
                }
                .into());
            }

            total_removed += repair.removed_count;
            frontier.extend(repair.frontier_simplices);
            suspicion.simplices_removed = true;
            sharing_valid = self.tds.validate_facet_sharing().is_ok();
            if sharing_valid {
                break;
            }
        }

        #[cfg(debug_assertions)]
        if stage == CavityRepairStage::PrimaryInsertion {
            tracing::debug!(target: "delaunay::cavity", total_removed, "cavity repair loop finished");
        }
        if !sharing_valid {
            return Err(CavityFillingError::InvalidFacetSharingAfterRepair { stage }.into());
        }
        Ok((total_removed, frontier))
    }

    /// Finish a cavity or hull replacement. Callers add their own repair seeds
    /// before or after this frontier to preserve the original traversal order.
    fn finish_insertion_frontier(
        &mut self,
        stage: CavityRepairStage,
        vertex: VertexKey,
        new_simplices: &SimplexKeyBuffer,
        incident_vertices: &mut IncidentRepairVertexBuffer,
        suspicion: &mut SuspicionFlags,
    ) -> Result<InsertionFrontier, InsertionError> {
        let (simplices_removed, frontier) =
            self.repair_insertion_facets(stage, new_simplices, incident_vertices, suspicion)?;
        // Local wiring is already complete unless repair removed a simplex.
        if simplices_removed > 0 {
            let repaired = self.repair_neighbors_after_removal(new_simplices, &frontier)?;
            suspicion.neighbor_pointers_rebuilt = repaired > 0;
        }
        self.extend_incident_repair_vertices(&frontier, incident_vertices);

        let mut oriented = SimplexKeyBuffer::new();
        append_live_unique_simplex_seeds(&self.tds, new_simplices, &mut oriented);
        append_live_unique_simplex_seeds(&self.tds, &frontier, &mut oriented);
        self.validate_local_orientation_for_simplices(&oriented)?;

        let hint = new_simplices.iter().copied().find(|&key| {
            self.tds
                .simplex(key)
                .is_some_and(|simplex| simplex.contains_vertex(vertex))
        });
        if let Some(incident) = hint {
            self.tds
                .set_incident_simplex_hint(vertex, incident)
                .map_err(|source| InsertionError::TopologyValidation { source })?;
        }
        self.repair_stale_incident_simplices(incident_vertices)?;
        self.validate_connectedness(new_simplices, ReplacementOperation::Insertion)?;
        Ok(InsertionFrontier {
            hint,
            simplices_removed,
            oriented,
        })
    }

    /// Perform cavity insertion given an explicit conflict region.
    #[expect(
        clippy::too_many_lines,
        reason = "Keep cavity insertion and repair logic together for clarity"
    )]
    fn insert_with_conflict_region(
        &mut self,
        v_key: VertexKey,
        point: &Point<D>,
        mut conflict_simplices: SimplexKeyBuffer,
        fallback_simplex: Option<SimplexKey>,
        suspicion: &mut SuspicionFlags,
    ) -> Result<CavityInsertionOutcome, InsertionError> {
        #[cfg(not(debug_assertions))]
        let _ = point;

        if conflict_simplices.is_empty() {
            let Some(start_simplex) = fallback_simplex else {
                return Err(CavityFillingError::EmptyConflictRegion {
                    fallback_simplex: None,
                }
                .into());
            };
            suspicion.empty_conflict_region = true;
            suspicion.fallback_star_split = true;
            conflict_simplices.push(start_simplex);
            // The fallback star-split is topologically safe but not a full
            // Bowyer-Watson conflict-region replacement, so local Delaunay
            // repair must revisit it.
        }

        // Preserve every simplex that participates in cavity shaping and is later
        // removed from the final cavity so callers can seed local Delaunay
        // repair from the surviving fringe.
        let mut repair_seed_simplices = SimplexKeyBuffer::new();
        let mut delaunay_repair_required = suspicion.fallback_star_split;

        let boundary_result = if fallback_simplex.is_none() {
            // Exterior cavities include visible infinite cells. Their finite
            // subset need not have a closed boundary, and shrinking that subset
            // can discard real Delaunay conflicts that degenerate flips cannot fix.
            Ok(exterior_cavity_boundary(
                &self.tds,
                point,
                &conflict_simplices,
            )?)
        } else {
            self.reduce_conflict_region_to_cavity_boundary(
                &mut conflict_simplices,
                &mut repair_seed_simplices,
                &mut delaunay_repair_required,
            )
        };
        let mut boundary_facets = match boundary_result {
            Ok(boundary) => boundary,
            Err(err) => {
                // For D=3 and D>=4: do NOT fall back to star-split once cavity reduction
                // is exhausted. Star-splits create heavily non-Delaunay configurations
                // whose isolated violations may not be connected to the star-split star
                // through any violation chain. Return a retryable error instead so
                // insert_transactional can retry with a perturbed vertex and, after all
                // retries, skip the vertex.
                //
                // For D=2: star-split is used as a last resort. The 2D flip repair
                // guarantees convergence from star-split configurations and the extra
                // simplices are quickly handled by the k=2 repair loop.
                #[cfg(debug_assertions)]
                tracing::trace!(target: "delaunay::cavity", dimension = D, error = %err, "cavity boundary failure detail");
                let should_fallback = D < 3 && err.is_boundary_degeneracy();

                if should_fallback {
                    let Some(start_simplex) = fallback_simplex else {
                        return Err(err.into());
                    };

                    suspicion.fallback_star_split = true;
                    delaunay_repair_required = true;

                    #[cfg(debug_assertions)]
                    tracing::warn!(
                        target: "delaunay::cavity", reason = conflict_category(&err), ?start_simplex,
                        "falling back to star split after conflict region degeneracy"
                    );

                    let mut replacement = SimplexKeyBuffer::new();
                    replacement.push(start_simplex);
                    replace_simplices_and_record_removed(
                        &mut conflict_simplices,
                        &mut repair_seed_simplices,
                        replacement,
                    );

                    Self::star_split_boundary_facets(start_simplex)
                } else {
                    #[cfg(debug_assertions)]
                    tracing::debug!(
                        target: "delaunay::cavity", dimension = D, reason = conflict_category(&err),
                        "cavity boundary could not be resolved"
                    );
                    return Err(err.into());
                }
            }
        };

        // Fallback: never allow an insertion to create a dangling vertex.
        if boundary_facets.is_empty() {
            let Some(start_simplex) = fallback_simplex else {
                return Err(CavityFillingError::EmptyBoundary {
                    fallback_simplex: None,
                }
                .into());
            };

            suspicion.empty_conflict_region = true;
            suspicion.fallback_star_split = true;
            delaunay_repair_required = true;

            #[cfg(debug_assertions)]
            tracing::warn!(target: "delaunay::cavity", ?start_simplex, "splitting containing simplex after empty cavity boundary");

            let mut replacement = SimplexKeyBuffer::new();
            replacement.push(start_simplex);
            replace_simplices_and_record_removed(
                &mut conflict_simplices,
                &mut repair_seed_simplices,
                replacement,
            );
            boundary_facets = Self::star_split_boundary_facets(start_simplex);
        }

        // Fill cavity BEFORE removing old simplices.
        let new_simplices =
            fill_cavity_replacing_simplices(&mut self.tds, v_key, &boundary_facets)?;
        self.canonicalize_local_positive_orientation(&new_simplices)?;

        // Wire neighbors (while both old and new simplices exist)
        let mut external_facets =
            external_facets_for_boundary(&self.tds, &conflict_simplices, &boundary_facets)?;
        // An exterior cone can also attach to a visible hull facet whose owner
        // survives outside the finite conflict set and its immediate neighbors.
        for &facet in &boundary_facets {
            if !conflict_simplices.contains(&facet.simplex_key())
                && !external_facets.contains(&facet)
            {
                external_facets.push(facet);
            }
        }
        wire_cavity_neighbors(
            &mut self.tds,
            &new_simplices,
            external_facets.iter().copied(),
            Some(&conflict_simplices),
        )?;

        // Drop any repair-seed entries that were removed earlier but later got
        // reintroduced into the final conflict region. Those keys will be
        // deleted by `remove_simplices_by_keys` below, so they cannot seed repair.
        repair_seed_simplices.retain(|ck| !conflict_simplices.contains(ck));
        let mut seen_repair_seed_simplices = SimplexKeyBuffer::new();
        repair_seed_simplices.retain(|ck| {
            if seen_repair_seed_simplices.contains(ck) {
                false
            } else {
                seen_repair_seed_simplices.push(*ck);
                true
            }
        });

        let mut incident_repair_vertices = IncidentRepairVertexBuffer::new();
        Self::push_incident_repair_vertex(&mut incident_repair_vertices, v_key);
        self.extend_incident_repair_vertices(&conflict_simplices, &mut incident_repair_vertices);
        self.extend_incident_repair_vertices(&new_simplices, &mut incident_repair_vertices);

        // Remove conflict simplices (now that new simplices are wired up)
        let _removed_count = self
            .tds
            .remove_simplices_by_keys(&conflict_simplices)
            .map_err(|e| InsertionError::TopologyValidation {
                source: e.into_inner(),
            })?;

        let InsertionFrontier {
            hint,
            simplices_removed: total_removed,
            oriented: orientation_simplices,
        } = self.finish_insertion_frontier(
            CavityRepairStage::PrimaryInsertion,
            v_key,
            &new_simplices,
            &mut incident_repair_vertices,
            suspicion,
        )?;

        // Hint repair preserves simplex membership. Keep any earlier cavity
        // reduction seeds first, followed by the validated orientation frontier.
        if repair_seed_simplices.is_empty() {
            repair_seed_simplices = orientation_simplices;
        } else {
            append_live_unique_simplex_seeds(
                &self.tds,
                &orientation_simplices,
                &mut repair_seed_simplices,
            );
        }

        Ok(CavityInsertionOutcome {
            hint,
            simplices_removed: total_removed,
            repair_seed_simplices,
            realization_validation_simplices: self.live_replacements(new_simplices),
            delaunay_repair_required: delaunay_repair_required || suspicion.is_suspicious(),
        })
    }

    /// Records one point-location result into insertion telemetry.
    #[inline]
    fn record_locate_telemetry(
        telemetry: &mut InsertionTelemetry,
        location: LocateResult,
        stats: &LocateStats,
    ) {
        telemetry.locate_calls = telemetry.locate_calls.saturating_add(1);
        telemetry.locate_walk_steps_total = telemetry
            .locate_walk_steps_total
            .saturating_add(stats.walk_steps);
        telemetry.locate_walk_steps_max = telemetry.locate_walk_steps_max.max(stats.walk_steps);

        if stats.used_hint {
            telemetry.locate_hint_uses = telemetry.locate_hint_uses.saturating_add(1);
        }

        if stats.fell_back_to_scan() {
            telemetry.locate_scan_fallbacks = telemetry.locate_scan_fallbacks.saturating_add(1);
        }

        match location {
            LocateResult::InsideSimplex(_) => {
                telemetry.located_inside = telemetry.located_inside.saturating_add(1);
            }
            LocateResult::Outside => {
                telemetry.located_outside = telemetry.located_outside.saturating_add(1);
            }
            LocateResult::OnFacet(_, _) | LocateResult::OnEdge(_) | LocateResult::OnVertex(_) => {
                telemetry.located_on_boundary = telemetry.located_on_boundary.saturating_add(1);
            }
        }
    }

    /// Records conflict-region size counters without touching timing fields.
    #[inline]
    fn record_conflict_region_telemetry(telemetry: &mut InsertionTelemetry, simplices: usize) {
        telemetry.conflict_region_calls = telemetry.conflict_region_calls.saturating_add(1);
        telemetry.conflict_region_simplices_total = telemetry
            .conflict_region_simplices_total
            .saturating_add(simplices);
        telemetry.conflict_region_simplices_max =
            telemetry.conflict_region_simplices_max.max(simplices);
    }

    /// Records measured conflict-region time when timing telemetry is enabled.
    #[inline]
    fn record_conflict_region_timing(telemetry: &mut InsertionTelemetry, elapsed_nanos: u64) {
        telemetry.conflict_region_nanos = telemetry
            .conflict_region_nanos
            .saturating_add(elapsed_nanos);
        telemetry.conflict_region_nanos_max =
            telemetry.conflict_region_nanos_max.max(elapsed_nanos);
    }

    /// Records one cavity insertion attempt and its optional elapsed time.
    #[inline]
    fn record_cavity_insertion_telemetry(
        telemetry: &mut InsertionTelemetry,
        elapsed_nanos: Option<u64>,
    ) {
        telemetry.cavity_insertion_calls = telemetry.cavity_insertion_calls.saturating_add(1);
        if let Some(elapsed_nanos) = elapsed_nanos {
            telemetry.cavity_insertion_nanos = telemetry
                .cavity_insertion_nanos
                .saturating_add(elapsed_nanos);
            telemetry.cavity_insertion_nanos_max =
                telemetry.cavity_insertion_nanos_max.max(elapsed_nanos);
        }
    }

    /// Records one hull-extension attempt and its optional elapsed time.
    #[inline]
    fn record_hull_extension_telemetry(
        telemetry: &mut InsertionTelemetry,
        elapsed_nanos: Option<u64>,
    ) {
        telemetry.hull_extension_calls = telemetry.hull_extension_calls.saturating_add(1);
        if let Some(elapsed_nanos) = elapsed_nanos {
            telemetry.hull_extension_nanos =
                telemetry.hull_extension_nanos.saturating_add(elapsed_nanos);
            telemetry.hull_extension_nanos_max =
                telemetry.hull_extension_nanos_max.max(elapsed_nanos);
        }
    }

    /// Collects local exterior repair seeds when the terminal simplex is reliable.
    ///
    /// A boundary-triggered scan preserves the crossed boundary simplex. A cycle
    /// or exhausted walk budget does not establish a local exterior seed.
    fn collect_exterior_repair_seed_simplices(
        &self,
        point: &Point<D>,
        terminal_simplex: SimplexKey,
        locate_stats: &LocateStats,
        telemetry_mode: InsertionTelemetryMode,
        telemetry: &mut InsertionTelemetry,
    ) -> Result<SimplexKeyBuffer, ConflictError> {
        if locate_stats
            .fallback
            .is_some_and(|fallback| fallback.reason != LocateFallbackReason::BoundaryReached)
            || !self.tds.contains_simplex(terminal_simplex)
        {
            return Ok(SimplexKeyBuffer::new());
        }

        let conflict_started = telemetry_mode.start_timer();
        let local_seed_simplices = collect_local_exterior_conflict_seed_simplices(
            &self.tds,
            &self.kernel,
            point,
            terminal_simplex,
        )?;
        Self::record_conflict_region_telemetry(
            telemetry,
            local_seed_simplices.conflict_simplices_found,
        );
        if let Some(conflict_started) = conflict_started {
            Self::record_conflict_region_timing(
                telemetry,
                duration_nanos_saturating(conflict_started.elapsed()),
            );
        }
        Ok(local_seed_simplices.seed_simplices)
    }

    /// Internal implementation of insert without retry logic.
    /// Returns the result and the number of simplices removed during repair.
    ///
    /// Note: `conflict_simplices` parameter is optional. If `None`, it will be computed automatically
    /// for interior points using `locate()` + `find_conflict_region()`.
    #[expect(
        clippy::too_many_lines,
        reason = "Complex insertion logic; splitting further would harm readability"
    )]
    fn try_insert_impl(
        &mut self,
        vertex: &Vertex<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        hint: Option<SimplexKey>,
        telemetry: &mut InsertionTelemetry,
        telemetry_mode: InsertionTelemetryMode,
    ) -> Result<TryInsertImplOk, InsertionError> {
        let mut suspicion = SuspicionFlags::default();

        // Capture geometry before insertion for the later locate/cavity paths.
        let inserted_uuid = vertex.uuid();
        let point = *vertex.point();

        vertex
            .is_valid()
            .map_err(|source| InsertionError::TopologyValidation {
                source: TdsError::InvalidVertex {
                    vertex_id: inserted_uuid,
                    source,
                },
            })?;

        self.recognize_single_simplex_ball();

        // Retries and the star-split fallback share the prepared payload.
        let candidate = vertex.detached_with_data(None);
        let v_key = self
            .tds
            .insert_vertex_with_mapping(candidate)
            .map_err(InsertionError::from)?;

        // 2. Check if we need to bootstrap the initial simplex
        let num_vertices = self.tds.number_of_vertices();

        if num_vertices < D + 1 {
            // Bootstrap phase: just accumulate vertices, no simplices yet
            return Ok(TryInsertImplOk {
                inserted: (v_key, None),
                simplices_removed: 0,
                suspicion,
                repair_seed_simplices: SimplexKeyBuffer::new(),
                realization_validation_simplices: SimplexKeyBuffer::new(),
                delaunay_repair_required: false,
            });
        } else if num_vertices == D + 1 {
            // The orientation template only needs coordinates and UUIDs.
            let all_vertices: Vec<_> = self
                .tds
                .vertices()
                .map(|(_, v)| v.detached_with_data(None))
                .collect();
            let new_tds = build_initial_simplex::<(), (), D>(&all_vertices).map_err(|source| {
                CavityFillingError::InitialSimplexConstruction {
                    reason: source.into(),
                }
            })?;

            // Transfer the validated orientation order to the existing owner.
            // Keeping canonical storage in place preserves every previously
            // returned vertex key and lets the touched-record transaction undo
            // only this simplex plus its incident hints.
            let (_, template_simplex) = new_tds.simplices().next().ok_or_else(|| {
                CavityFillingError::InitialSimplexConstruction {
                    reason: InitialSimplexConstructionError::InternalInconsistency {
                        message: "validated bootstrap TDS contained no simplex".to_string(),
                    },
                }
            })?;
            let mut oriented_keys = SmallBuffer::new();
            for &template_key in template_simplex.vertices() {
                let template_vertex = new_tds.vertex(template_key).ok_or_else(|| {
                    CavityFillingError::InitialSimplexConstruction {
                        reason: InitialSimplexConstructionError::InternalInconsistency {
                            message: format!(
                                "validated bootstrap simplex referenced missing vertex {template_key:?}"
                            ),
                        },
                    }
                })?;
                let current_key = self.vertex_key_from_uuid(&template_vertex.uuid()).ok_or(
                    CavityFillingError::RebuiltVertexMissing {
                        uuid: template_vertex.uuid(),
                    },
                )?;
                oriented_keys.push(current_key);
            }
            let simplex = Simplex::try_new(oriented_keys).map_err(CavityFillingError::from)?;
            let first_simplex = self
                .tds
                .insert_simplex_with_prechecked_topology(simplex)
                .map_err(InsertionError::from)?;
            self.tds
                .assign_neighbors()
                .map_err(|source| InsertionError::TopologyValidation { source })?;
            let bootstrap_vertices: SmallBuffer<VertexKey, CLEANUP_OPERATION_BUFFER_SIZE> = self
                .tds
                .simplex(first_simplex)
                .ok_or(CavityFillingError::MissingBoundarySimplex {
                    simplex_key: first_simplex,
                })?
                .vertices()
                .iter()
                .copied()
                .collect();
            for vertex_key in bootstrap_vertices {
                self.tds
                    .set_incident_simplex_hint(vertex_key, first_simplex)
                    .map_err(|source| InsertionError::TopologyValidation { source })?;
            }
            self.topology_construction_provenance =
                TopologyConstructionProvenance::EuclideanDelaunayInsertion;

            // Return first simplex key for hint caching
            let realization_validation_simplices = once(first_simplex).collect();
            return Ok(TryInsertImplOk {
                inserted: (v_key, Some(first_simplex)),
                simplices_removed: 0,
                suspicion,
                repair_seed_simplices: SimplexKeyBuffer::new(),
                realization_validation_simplices,
                delaunay_repair_required: false,
            });
        }

        // 3. Locate containing simplex (for vertex D+2 and beyond).
        //
        // `locate()` delegates to `locate_with_stats()`, so collecting the stats here keeps
        // the same point-location algorithm while making release-mode batch diagnostics useful.
        let locate_trace = locate_with_trace(&self.tds, &self.kernel, &point, hint)?;
        let location = locate_trace.result;
        let locate_stats = locate_trace.stats;
        Self::record_locate_telemetry(telemetry, location, &locate_stats);

        #[cfg(debug_assertions)]
        tracing::trace!(target: "delaunay::locate",
            point = ?point,
            location = ?location,
            start_simplex = ?locate_stats.start_simplex,
            used_hint = locate_stats.used_hint,
            walk_steps = locate_stats.walk_steps,
            fallback = ?locate_stats.fallback,
            "try_insert_impl: locate stats"
        );

        let local_boundary_split_simplex = match location {
            LocateResult::InsideSimplex(start_simplex)
            | LocateResult::OnFacet(start_simplex, _)
            | LocateResult::OnEdge(start_simplex) => Some(start_simplex),
            LocateResult::Outside | LocateResult::OnVertex(_) => None,
        };
        if let Some(start_simplex) = local_boundary_split_simplex
            && let Some(outcome) = self.try_split_2d_boundary_edge_in_located_simplex(
                v_key,
                &point,
                start_simplex,
                telemetry,
                telemetry_mode,
            )?
        {
            return Ok(outcome);
        }

        // 4. Determine the supported insertion site and any conflict simplices it needs.
        let insertion_site = match (location, conflict_simplices) {
            (LocateResult::InsideSimplex(start_simplex), None) => {
                // Interior point: compute conflict region automatically.
                //
                // A circumsphere's closed ball is convex and contains every simplex vertex,
                // hence its convex hull. Every strict interior point of a nondegenerate
                // simplex is strictly inside that sphere, including for obtuse simplices.
                // An empty conflict set here therefore indicates an inconsistent or
                // unsupported classification; this fallback is defensive recovery.
                //
                // An empty conflict region would produce an empty cavity boundary, create no new
                // simplices, and leave the inserted vertex isolated (not incident to any simplex), which
                // breaks Level 3 topology validation via Euler characteristic.
                //
                // Fallback: treat the containing simplex as the conflict region, effectively performing
                // a star-split of that simplex to keep the simplicial complex connected.
                let conflict_started = telemetry_mode.start_timer();
                let computed =
                    find_conflict_region(&self.tds, &self.kernel, &point, start_simplex)?;
                Self::record_conflict_region_telemetry(telemetry, computed.len());
                if let Some(conflict_started) = conflict_started {
                    Self::record_conflict_region_timing(
                        telemetry,
                        duration_nanos_saturating(conflict_started.elapsed()),
                    );
                }

                if computed.is_empty() {
                    suspicion.empty_conflict_region = true;
                    suspicion.fallback_star_split = true;
                }
                InsertionSite::Interior {
                    start_simplex,
                    conflict_simplices: Self::ensure_non_empty_conflict_simplices(
                        Cow::Owned(computed),
                        start_simplex,
                    ),
                }
            }
            (LocateResult::InsideSimplex(start_simplex), Some(simplices)) => {
                // If the caller provided an empty conflict region (can happen if the Delaunay layer
                // computes conflicts using a strict in-sphere test), we must still replace at least
                // one simplex; otherwise we'd create no cavity, no new simplices, and leave a dangling
                // vertex (χ increases by 1, typically showing up as χ=2 for Ball(3)).
                if simplices.is_empty() {
                    suspicion.empty_conflict_region = true;
                    suspicion.fallback_star_split = true;
                }
                InsertionSite::Interior {
                    start_simplex,
                    conflict_simplices: Self::ensure_non_empty_conflict_simplices(
                        Cow::Borrowed(simplices),
                        start_simplex,
                    ),
                }
            }
            (LocateResult::Outside, None) => {
                // Automatic Euclidean insertion starts from Delaunay geometry.
                // Replace the complete exterior conflict cavity directly: hull
                // extension alone can leave violations behind nonflippable flat
                // circuits. Generic Levels 1–4 editing supplies an explicit empty
                // conflict set and retains its ordinary hull-extension contract.
                if self.global_topology.is_euclidean() {
                    let conflict_started = telemetry_mode.start_timer();
                    let computed = find_exterior_conflict_region(&self.tds, &point)?;
                    Self::record_conflict_region_telemetry(telemetry, computed.len());
                    if let Some(started) = conflict_started {
                        Self::record_conflict_region_timing(
                            telemetry,
                            duration_nanos_saturating(started.elapsed()),
                        );
                    }
                    if computed.is_empty() {
                        InsertionSite::Exterior {
                            conflict_simplices: None,
                            repair_seed_simplices: SimplexKeyBuffer::new(),
                        }
                    } else {
                        InsertionSite::Exterior {
                            repair_seed_simplices: SimplexKeyBuffer::new(),
                            conflict_simplices: Some(Cow::Owned(computed)),
                        }
                    }
                } else {
                    let repair_seed_simplices = self.collect_exterior_repair_seed_simplices(
                        &point,
                        locate_trace.terminal_simplex,
                        &locate_stats,
                        telemetry_mode,
                        telemetry,
                    )?;
                    InsertionSite::Exterior {
                        conflict_simplices: None,
                        repair_seed_simplices,
                    }
                }
            }
            (LocateResult::Outside, Some(simplices)) => {
                if simplices.is_empty() {
                    #[cfg(debug_assertions)]
                    tracing::trace!(target: "delaunay::hull",
                        "Outside insertion: caller provided empty conflict region; will use hull extension"
                    );
                    let repair_seed_simplices = self.collect_exterior_repair_seed_simplices(
                        &point,
                        locate_trace.terminal_simplex,
                        &locate_stats,
                        telemetry_mode,
                        telemetry,
                    )?;
                    InsertionSite::Exterior {
                        conflict_simplices: None,
                        repair_seed_simplices,
                    }
                } else {
                    #[cfg(debug_assertions)]
                    tracing::trace!(target: "delaunay::hull",
                        conflict_simplices = simplices.len(),
                        "Outside insertion: using caller-provided conflict region"
                    );
                    InsertionSite::Exterior {
                        conflict_simplices: Some(Cow::Borrowed(simplices)),
                        repair_seed_simplices: simplices.iter().copied().collect(),
                    }
                }
            }
            (location, _) => {
                // Degenerate locations (OnFacet, OnEdge, OnVertex)
                return Err(CavityFillingError::UnsupportedDegenerateLocation { location }.into());
            }
        };

        // 5. Handle different insertion sites.
        match insertion_site {
            InsertionSite::Interior {
                start_simplex,
                conflict_simplices,
            } => {
                let conflict_simplices = conflict_simplices.into_owned();
                let cavity_started = telemetry_mode.start_timer();
                let insertion_result = self.insert_with_conflict_region(
                    v_key,
                    &point,
                    conflict_simplices,
                    Some(start_simplex),
                    &mut suspicion,
                );
                Self::record_cavity_insertion_telemetry(
                    telemetry,
                    cavity_started.map(|started| duration_nanos_saturating(started.elapsed())),
                );
                let outcome = insertion_result?;
                Ok(TryInsertImplOk {
                    inserted: (v_key, outcome.hint),
                    simplices_removed: outcome.simplices_removed,
                    suspicion,
                    repair_seed_simplices: outcome.repair_seed_simplices,
                    realization_validation_simplices: outcome.realization_validation_simplices,
                    delaunay_repair_required: outcome.delaunay_repair_required,
                })
            }
            InsertionSite::Exterior {
                conflict_simplices,
                repair_seed_simplices: exterior_repair_seed_simplices,
            } => {
                if let Some(conflict_simplices) = conflict_simplices {
                    let conflict_simplices = conflict_simplices.into_owned();
                    #[cfg(debug_assertions)]
                    let conflict_len = conflict_simplices.len();
                    #[cfg(debug_assertions)]
                    tracing::debug!(target: "delaunay::hull", conflict_simplices = conflict_len, "attempting outside cavity insertion");
                    let cavity_started = telemetry_mode.start_timer();
                    let result = self.insert_with_conflict_region(
                        v_key,
                        &point,
                        conflict_simplices,
                        None,
                        &mut suspicion,
                    );
                    Self::record_cavity_insertion_telemetry(
                        telemetry,
                        cavity_started.map(|started| duration_nanos_saturating(started.elapsed())),
                    );
                    match result {
                        Ok(outcome) => {
                            return Ok(TryInsertImplOk {
                                inserted: (v_key, outcome.hint),
                                simplices_removed: outcome.simplices_removed,
                                suspicion,
                                repair_seed_simplices: outcome.repair_seed_simplices,
                                realization_validation_simplices: outcome
                                    .realization_validation_simplices,
                                delaunay_repair_required: true,
                            });
                        }
                        Err(err) => {
                            // For exterior points, a "global" conflict region can intersect the hull,
                            // producing an open/disconnected cavity boundary. In these cases we fall back
                            // to hull extension instead of surfacing an insertion error.
                            //
                            // IMPORTANT: Only ConflictError variants are safe to fall back from here.
                            // These originate from `extract_cavity_boundary` which runs BEFORE any TDS
                            // mutation.  Errors like `IsolatedVertex` originate from AFTER the cavity
                            // has been filled, neighbors wired, and conflict simplices removed — the TDS
                            // is already heavily mutated and hull extension on that state is unsound.
                            let should_fallback = matches!(
                                &err,
                                InsertionError::ConflictRegion { source }
                                    if source.is_boundary_degeneracy()
                            );

                            if should_fallback {
                                #[cfg(debug_assertions)]
                                tracing::warn!(
                                    target: "delaunay::hull", error = ?insertion_error_kind(&err), conflict_simplices = conflict_len,
                                    "falling back to hull extension after conflict boundary degeneracy"
                                );
                                #[cfg(debug_assertions)]
                                tracing::trace!(target: "delaunay::hull",
                                    error = %err,
                                    "Outside insertion: cavity insertion failed; using hull extension"
                                );
                            } else {
                                #[cfg(debug_assertions)]
                                {
                                    tracing::warn!(target: "delaunay::hull", error = ?insertion_error_kind(&err), conflict_simplices = conflict_len, "outside cavity insertion failed");
                                    tracing::trace!(target: "delaunay::hull", error = %err, "outside cavity failure detail");
                                }
                                return Err(err);
                            }
                        }
                    }
                }
                // Exterior vertex: extend convex hull
                #[cfg(debug_assertions)]
                tracing::trace!(target: "delaunay::hull",
                    point = ?point,
                    "Outside insertion: proceeding to hull extension"
                );
                let hull_started = telemetry_mode.start_timer();
                let hull_result = extend_hull(&mut self.tds, v_key, &point);
                Self::record_hull_extension_telemetry(
                    telemetry,
                    hull_started.map(|started| duration_nanos_saturating(started.elapsed())),
                );
                let new_simplices = match hull_result {
                    Ok(simplices) => simplices,
                    Err(err) => {
                        let retry_inside = matches!(
                            &err,
                            InsertionError::HullExtension {
                                reason: HullExtensionReason::NoVisibleFacets
                            }
                        );
                        if retry_inside {
                            let fallback_location =
                                locate_by_scan(&self.tds, &self.kernel, &point)?;
                            // This retry starts as a scan, so account for the fallback
                            // explicitly and let the common recorder handle the outcome.
                            telemetry.locate_scan_fallbacks =
                                telemetry.locate_scan_fallbacks.saturating_add(1);
                            let scan_start_simplex = self
                                .tds
                                .simplex_keys()
                                .next()
                                .ok_or(LocateError::EmptyTriangulation)?;
                            let scan_stats = LocateStats {
                                start_simplex: scan_start_simplex,
                                used_hint: false,
                                walk_steps: 0,
                                fallback: None,
                            };
                            Self::record_locate_telemetry(
                                telemetry,
                                fallback_location,
                                &scan_stats,
                            );
                            if let LocateResult::InsideSimplex(start_simplex) = fallback_location {
                                #[cfg(debug_assertions)]
                                tracing::trace!(target: "delaunay::hull",
                                    point = ?point,
                                    start_simplex = ?start_simplex,
                                    "Outside insertion: no visible facets; retrying as interior with star-split"
                                );
                                suspicion.fallback_star_split = true;
                                let mut star_conflict = SimplexKeyBuffer::new();
                                star_conflict.push(start_simplex);
                                let cavity_started = telemetry_mode.start_timer();
                                let insertion_result = self.insert_with_conflict_region(
                                    v_key,
                                    &point,
                                    star_conflict,
                                    Some(start_simplex),
                                    &mut suspicion,
                                );
                                Self::record_cavity_insertion_telemetry(
                                    telemetry,
                                    cavity_started.map(|started| {
                                        duration_nanos_saturating(started.elapsed())
                                    }),
                                );
                                let outcome = insertion_result?;
                                return Ok(TryInsertImplOk {
                                    inserted: (v_key, outcome.hint),
                                    simplices_removed: outcome.simplices_removed,
                                    suspicion,
                                    repair_seed_simplices: outcome.repair_seed_simplices,
                                    realization_validation_simplices: outcome
                                        .realization_validation_simplices,
                                    delaunay_repair_required: true,
                                });
                            }
                        }
                        #[cfg(debug_assertions)]
                        tracing::trace!(target: "delaunay::hull",
                            point = ?point,
                            error = %err,
                            "Outside insertion: hull extension failed"
                        );
                        return Err(err);
                    }
                };
                self.canonicalize_local_positive_orientation(&new_simplices)?;
                let mut incident_repair_vertices = IncidentRepairVertexBuffer::new();
                Self::push_incident_repair_vertex(&mut incident_repair_vertices, v_key);
                self.extend_incident_repair_vertices(&new_simplices, &mut incident_repair_vertices);
                #[cfg(debug_assertions)]
                tracing::trace!(target: "delaunay::hull",
                    new_simplices = new_simplices.len(),
                    "Outside insertion: hull extension succeeded"
                );

                #[cfg(debug_assertions)]
                if tracing::event_enabled!(
                    target: "delaunay::neighbors", Level::TRACE,
                    message, new_simplices, total_slots, neighbor_none, neighbor_missing,
                    neighbor_mutual, neighbor_non_mutual,
                ) {
                    let mut total_slots = 0usize;
                    let mut neighbor_none = 0usize;
                    let mut neighbor_missing = 0usize;
                    let mut neighbor_mutual = 0usize;
                    let mut neighbor_non_mutual = 0usize;

                    for &simplex_key in &new_simplices {
                        let Some(simplex) = self.tds.simplex(simplex_key) else {
                            continue;
                        };
                        let Some(neighbors) = simplex.neighbor_keys() else {
                            continue;
                        };
                        for neighbor_opt in neighbors {
                            total_slots = total_slots.saturating_add(1);
                            match neighbor_opt {
                                None => {
                                    neighbor_none = neighbor_none.saturating_add(1);
                                }
                                Some(neighbor_key) => {
                                    if !self.tds.contains_simplex(neighbor_key) {
                                        neighbor_missing = neighbor_missing.saturating_add(1);
                                    } else if self
                                        .tds
                                        .simplex(neighbor_key)
                                        .and_then(Simplex::neighbors)
                                        .is_some_and(|mut ns| {
                                            ns.any(|neighbor| neighbor == Some(simplex_key))
                                        })
                                    {
                                        neighbor_mutual = neighbor_mutual.saturating_add(1);
                                    } else {
                                        neighbor_non_mutual = neighbor_non_mutual.saturating_add(1);
                                    }
                                }
                            }
                        }
                    }

                    tracing::trace!(target: "delaunay::neighbors",
                        new_simplices = new_simplices.len(),
                        total_slots,
                        neighbor_none,
                        neighbor_missing,
                        neighbor_mutual,
                        neighbor_non_mutual,
                        "Outside insertion: hull extension neighbor-pointer summary"
                    );
                }

                let InsertionFrontier {
                    hint,
                    simplices_removed: total_removed,
                    oriented: orientation_simplices,
                } = self.finish_insertion_frontier(
                    CavityRepairStage::FanTriangulation,
                    v_key,
                    &new_simplices,
                    &mut incident_repair_vertices,
                    &mut suspicion,
                )?;

                // Exterior seeds follow the validated local frontier in repair order.
                let mut repair_seed_simplices = orientation_simplices;
                append_live_unique_simplex_seeds(
                    &self.tds,
                    &exterior_repair_seed_simplices,
                    &mut repair_seed_simplices,
                );
                Ok(TryInsertImplOk {
                    inserted: (v_key, hint),
                    simplices_removed: total_removed,
                    suspicion,
                    repair_seed_simplices,
                    realization_validation_simplices: self.live_replacements(new_simplices),
                    delaunay_repair_required: true,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::test_support::standard_simplex_vertices;
    #[cfg(feature = "count-allocations")]
    use crate::core::util::measure_with_result;
    use crate::tests::{capture_trace, with_retired_switch};
    use crate::{
        core::algorithms::locate::InternalInconsistencySite,
        core::facet::FacetError,
        delaunay_model::DelaunayTriangulation,
        geometry::{
            kernel::{AdaptiveKernel, FastKernel},
            traits::coordinate::{
                CoordinateConversionError, CoordinateConversionValue, F64_MANTISSA_DIGITS,
            },
        },
        vertex,
    };

    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use slotmap::KeyData;
    use tracing::subscriber::with_default;
    use tracing_subscriber::registry;

    use std::panic::catch_unwind;
    use std::{assert_matches, sync::mpsc, thread};

    #[test]
    fn test_cavity_reduction_trace_bounds_frontier_without_changing_it() {
        let keys: Vec<_> = (1..=20)
            .map(|n| SimplexKey::from(KeyData::from_ffi(n)))
            .collect();
        for label in ["add_simplices", "remove_simplices"] {
            assert_eq!(
                frontier_preview(label, &keys),
                format!("{label}={:?} omitted=4", &keys[..16])
            );
        }
    }

    /// Four collinear stored points cannot span a 4-simplex with one new point.
    /// Perturbing only the candidate raises the affine rank to at most two, so
    /// retry exhaustion is required independently of the insertion algorithm.
    fn assert_rank_deficient_bootstrap_exhausts_retries(perturbation_seed: u64) {
        let mut tri: Triangulation<AdaptiveKernel<f64>, (), (), 4> =
            Triangulation::new_empty(AdaptiveKernel::new());
        for coordinate in [0.0, 1.0, 2.0, 3.0] {
            insert_with_statistics(
                &mut tri,
                vertex!([coordinate, 0.0, 0.0, 0.0]).unwrap(),
                None,
                None,
            )
            .unwrap();
        }
        tri.tds.validate().unwrap();
        let before = serde_json::to_value(&tri.tds).unwrap();
        let keys_before = tri.tds.vertex_keys().collect::<Vec<_>>();
        let generation_before = tri.tds.generation();
        let owner_before = tri.tds.topology_owner_id();
        let provenance_before = tri.topology_construction_provenance;
        let (outcome, stats) = insert_transactional(
            &mut tri,
            vertex!([4.0, 0.0, 0.0, 0.0]).unwrap(),
            None,
            None,
            DEFAULT_PERTURBATION_RETRIES,
            perturbation_seed,
            None,
            None,
        )
        .unwrap();

        assert_matches!(outcome, InsertionOutcome::Skipped { error } if error.is_retryable());
        assert_eq!(stats.attempts, DEFAULT_PERTURBATION_RETRIES + 1);
        assert_eq!(stats.result, InsertionResult::SkippedDegeneracy);
        assert!(stats.used_perturbation());
        assert_eq!(serde_json::to_value(&tri.tds).unwrap(), before);
        assert_eq!(tri.tds.vertex_keys().collect::<Vec<_>>(), keys_before);
        assert_eq!(tri.tds.generation(), generation_before);
        assert_eq!(tri.tds.topology_owner_id(), owner_before);
        assert_eq!(tri.topology_construction_provenance, provenance_before);
        tri.tds.validate().unwrap();
    }

    fn insert<K, U, V, const D: usize>(
        tri: &mut Triangulation<K, U, V, D>,
        vertex: Vertex<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        hint: Option<SimplexKey>,
    ) -> Result<(VertexKey, Option<SimplexKey>), InsertionError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        let (outcome, _stats) = insert_transactional(
            tri,
            vertex,
            conflict_simplices,
            hint,
            DEFAULT_PERTURBATION_RETRIES,
            0,
            None,
            None,
        )?;
        match outcome {
            InsertionOutcome::Inserted { vertex_key, hint } => Ok((vertex_key, hint)),
            InsertionOutcome::Skipped { error } => Err(error),
        }
    }

    fn insert_with_statistics<K, U, V, const D: usize>(
        tri: &mut Triangulation<K, U, V, D>,
        vertex: Vertex<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        hint: Option<SimplexKey>,
    ) -> Result<(InsertionOutcome, InsertionStatistics), InsertionError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        insert_transactional(
            tri,
            vertex,
            conflict_simplices,
            hint,
            DEFAULT_PERTURBATION_RETRIES,
            0,
            None,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Test helper mirrors the detailed transactional insertion signature"
    )]
    fn insert_transactional<K, U, V, const D: usize>(
        tri: &mut Triangulation<K, U, V, D>,
        vertex: Vertex<U, D>,
        conflict_simplices: Option<&SimplexKeyBuffer>,
        hint: Option<SimplexKey>,
        max_perturbation_attempts: usize,
        perturbation_seed: u64,
        index: Option<&mut HashGridIndex<D>>,
        bulk_index: Option<usize>,
    ) -> Result<(InsertionOutcome, InsertionStatistics), InsertionError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        let detail = tri.insert_transactional_detailed(
            vertex,
            conflict_simplices,
            hint,
            max_perturbation_attempts,
            perturbation_seed,
            index,
            bulk_index,
            InsertionTelemetryMode::CountsOnly,
            false,
        )?;
        Ok((detail.outcome, detail.stats))
    }

    #[test]
    fn test_retryable_conflict_trace_detail_formats_retryable_variants() {
        let extra_simplex = SimplexKey::from(KeyData::from_ffi(10));
        let disconnected_simplex = SimplexKey::from(KeyData::from_ffi(11));
        let open_simplex = SimplexKey::from(KeyData::from_ffi(12));

        let non_manifold = InsertionError::ConflictRegion {
            source: ConflictError::NonManifoldFacet {
                facet_hash: 0xABCD,
                simplex_count: 3,
            },
        };
        assert_eq!(
            retryable_conflict_trace_detail(&non_manifold)
                .map(|value| value.to_string())
                .as_deref(),
            Some("kind=non_manifold_facet facet_hash=0xabcd simplex_count=3")
        );

        let ridge_fan = InsertionError::ConflictRegion {
            source: ConflictError::RidgeFan {
                facet_count: 4,
                ridge_vertex_count: 2,
                extra_simplices: vec![extra_simplex],
            },
        };
        assert_eq!(
            retryable_conflict_trace_detail(&ridge_fan)
                .map(|value| value.to_string())
                .as_deref(),
            Some("kind=ridge_fan facet_count=4 ridge_vertex_count=2 extra_simplices=1")
        );

        let disconnected = InsertionError::ConflictRegion {
            source: ConflictError::DisconnectedBoundary {
                visited: 2,
                total: 5,
                disconnected_simplices: vec![disconnected_simplex],
            },
        };
        assert_eq!(
            retryable_conflict_trace_detail(&disconnected)
                .map(|value| value.to_string())
                .as_deref(),
            Some("kind=disconnected_boundary visited=2 total=5 disconnected_simplices=1")
        );

        let open = InsertionError::ConflictRegion {
            source: ConflictError::OpenBoundary {
                facet_count: 1,
                ridge_vertex_count: 2,
                open_simplex,
            },
        };
        assert_eq!(
            retryable_conflict_trace_detail(&open)
                .map(|value| value.to_string())
                .as_deref(),
            Some("kind=open_boundary facet_count=1 ridge_vertex_count=2")
        );

        let not_retryable = InsertionError::CavityFilling {
            reason: CavityFillingError::EmptyFanTriangulation,
        };
        assert!(retryable_conflict_trace_detail(&not_retryable).is_none());
    }

    #[test]
    fn test_cavity_conflict_error_summary_formats_all_variants() {
        let simplex_key = SimplexKey::from(KeyData::from_ffi(21));

        let cases = vec![
            (
                ConflictError::NonManifoldFacet {
                    facet_hash: 0xCAFE,
                    simplex_count: 4,
                },
                "non_manifold_facet facet_hash=0xcafe simplex_count=4".to_string(),
            ),
            (
                ConflictError::RidgeFan {
                    facet_count: 5,
                    ridge_vertex_count: 3,
                    extra_simplices: vec![simplex_key],
                },
                "ridge_fan facet_count=5 ridge_vertex_count=3 extra_simplices=1".to_string(),
            ),
            (
                ConflictError::DisconnectedBoundary {
                    visited: 1,
                    total: 3,
                    disconnected_simplices: vec![simplex_key],
                },
                "disconnected_boundary visited=1 total=3 disconnected_simplices=1".to_string(),
            ),
            (
                ConflictError::OpenBoundary {
                    facet_count: 1,
                    ridge_vertex_count: 2,
                    open_simplex: simplex_key,
                },
                format!(
                    "open_boundary facet_count=1 ridge_vertex_count=2 open_simplex={simplex_key:?}"
                ),
            ),
            (
                ConflictError::InvalidStartSimplex { simplex_key },
                format!("invalid_start_simplex simplex_key={simplex_key:?}"),
            ),
            (
                ConflictError::ConflictSimplexNotFound { simplex_key },
                format!("conflict_simplex_not_found simplex_key={simplex_key:?}"),
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(cavity_conflict_error_summary(&error), expected);
        }

        let predicate = ConflictError::PredicateError {
            source: CoordinateConversionError::ConversionFailed {
                coordinate_index: 2,
                coordinate_value: CoordinateConversionValue::from_f64(f64::NAN),
                from_type: "f64",
                to_type: "f64",
            },
        };
        assert!(
            cavity_conflict_error_summary(&predicate)
                .starts_with("predicate_error source=Failed to convert coordinate")
        );

        let internal = ConflictError::InternalInconsistency {
            site: InternalInconsistencySite::RidgeInfoMissingSecondFacet {
                first_facet: 4,
                boundary_facets_len: 6,
                ridge_vertex_count: 2,
            },
        };
        assert!(cavity_conflict_error_summary(&internal).contains("internal_inconsistency site="));
    }

    #[test]
    fn test_log_cavity_reduction_event_only_evaluates_when_enabled() {
        let mut conflict_simplices = SimplexKeyBuffer::new();
        conflict_simplices.push(SimplexKey::from(KeyData::from_ffi(41)));

        let mut called = false;
        log_cavity_reduction_event(false, 0, &conflict_simplices, || {
            called = true;
            "should not run".to_string()
        });
        assert!(!called);

        with_default(registry(), || {
            log_cavity_reduction_event(true, 1, &conflict_simplices, || {
                called = true;
                "unformatted".to_string()
            });
        });
        assert!(!called);
        conflict_simplices.resize(19, conflict_simplices[0]);
        let ((), log) = capture_trace("delaunay::cavity_reduction", Level::TRACE, || {
            log_cavity_reduction_event(true, 1, &conflict_simplices, || {
                called = true;
                "ran".to_string()
            });
        });
        assert!(called);
        assert!(
            log.contains("event=ran") && log.contains("conflict_omitted=7"),
            "{log}"
        );
        assert_eq!(conflict_simplices.len(), 19);
    }

    /// A formatting callback may reenter the collector without deadlocking.
    #[test]
    fn duplicate_detection_debug_releases_lock_before_calling_writer() {
        struct InspectWriter<'a>(&'a DuplicateDetectionCollector);

        impl fmt::Write for InspectWriter<'_> {
            fn write_str(&mut self, _: &str) -> fmt::Result {
                // A writer can query the collector. Probe without blocking so a
                // regression fails here instead of deadlocking the test process.
                assert!(
                    self.0.metrics.try_lock().is_ok(),
                    "writer called under lock"
                );
                Ok(())
            }
        }

        let collector = DuplicateDetectionCollector::default();
        fmt::write(
            &mut InspectWriter(&collector),
            format_args!("{collector:?}"),
        )
        .unwrap();
    }

    /// A poisoned lock must not erase the last shared metrics snapshot.
    #[test]
    fn duplicate_detection_recovers_the_last_shared_snapshot_after_worker_panic() {
        let collector = DuplicateDetectionCollector::default();
        let worker = collector.clone();
        let before = DuplicateDetectionMetrics {
            total_checks: u64::MAX,
            grid_used: u64::MAX - 1,
            grid_fallbacks: 1,
            grid_candidates: u64::MAX - 1,
        };
        *collector.lock() = before;
        let failure = thread::spawn(move || {
            let _guard = worker.lock();
            panic!("worker stopped between updates");
        })
        .join();

        assert!(failure.is_err());
        assert!(collector.metrics.is_poisoned());
        assert_eq!(collector.snapshot(), before);
        collector.scope(|| record_duplicate_detection_metrics(true, 3, false));
        assert_eq!(
            collector.snapshot(),
            DuplicateDetectionMetrics {
                grid_used: u64::MAX,
                grid_candidates: u64::MAX,
                ..before
            }
        );
    }

    #[test]
    fn test_duplicate_detection_metrics_recording() {
        type Tri = Triangulation<FastKernel<f64>, (), (), 2>;
        let collector = DuplicateDetectionCollector::default();
        assert_eq!(Tri::duplicate_detection_metrics(), None);
        collector.scope(|| {
            record_duplicate_detection_metrics(true, 3, false);
            let nested = DuplicateDetectionCollector::default();
            assert!(
                catch_unwind(|| nested.scope(|| {
                    record_duplicate_detection_metrics(false, 0, true);
                    panic!("exercise restoration");
                }))
                .is_err()
            );
            assert_eq!(nested.snapshot().total_checks, 1);
            assert_eq!(
                Tri::duplicate_detection_metrics(),
                Some(collector.snapshot())
            );
            record_duplicate_detection_metrics(false, 0, true);
            thread::spawn(|| assert_eq!(Tri::duplicate_detection_metrics(), None))
                .join()
                .unwrap();
        });
        assert_eq!(Tri::duplicate_detection_metrics(), None);
        assert_eq!(
            collector.snapshot(),
            DuplicateDetectionMetrics {
                total_checks: 2,
                grid_used: 1,
                grid_fallbacks: 1,
                grid_candidates: 3,
            }
        );
    }

    fn wait_for_checkpoints(receivers: Vec<mpsc::Receiver<()>>) -> Result<(), mpsc::RecvError> {
        for receiver in receivers {
            receiver.recv()?;
        }
        Ok(())
    }

    #[test]
    fn metrics_checkpoint_disconnect_releases_waiters() {
        let (exit, missing) = mpsc::channel();
        let (checkpoint, paused) = mpsc::channel();
        let (release, ready) = mpsc::channel::<()>();
        thread::scope(|scope| {
            scope.spawn(move || drop(exit));
            scope.spawn(move || {
                checkpoint.send(()).unwrap();
                assert!(ready.recv().is_err());
            });
            assert!(wait_for_checkpoints(vec![paused, missing]).is_err());
            drop(release);
        });
    }

    #[test]
    fn duplicate_detection_metrics_state_is_coherent_under_concurrent_updates() {
        const WORKER_COUNT: usize = 4;
        const RECORDS_PER_WORKER: usize = 200;

        let state = DuplicateDetectionCollector::default();

        thread::scope(|scope| {
            // Dropping the senders on partial startup also releases every waiter.
            let mut starts = Vec::new();
            let mut checkpoints = Vec::new();
            for worker_id in 0..WORKER_COUNT {
                // Each sender has exactly one owner. An early exit disconnects
                // that worker's receiver even while others wait for release.
                let (checkpoint, paused) = mpsc::channel();
                checkpoints.push(paused);
                let state = &state;
                let (start, ready) = mpsc::channel();
                starts.push(start);
                scope.spawn(move || {
                    state.scope(|| {
                        if ready.recv().is_err() {
                            return;
                        }
                        for record_id in 0..RECORDS_PER_WORKER {
                            if record_id == RECORDS_PER_WORKER / 2
                                && (checkpoint.send(()).is_err() || ready.recv().is_err())
                            {
                                return;
                            }
                            let used_grid = (worker_id + record_id) % 2 == 0;
                            record_duplicate_detection_metrics(
                                used_grid,
                                if used_grid { 3 } else { 0 },
                                !used_grid,
                            );
                            thread::yield_now();
                        }
                    });
                });
            }

            // Release every ready worker together, then sample while updates run.
            for start in &starts {
                start.send(()).unwrap();
            }
            wait_for_checkpoints(checkpoints).unwrap();
            let midway = state.snapshot();
            assert_eq!(midway.total_checks, 400);
            assert_eq!(midway.grid_used, 200);
            assert_eq!(midway.grid_fallbacks, 200);
            assert_eq!(midway.grid_candidates, 600);
            for start in starts {
                start.send(()).unwrap();
            }
            for _ in 0..WORKER_COUNT * RECORDS_PER_WORKER {
                let snapshot = state.snapshot();
                assert_eq!(
                    snapshot.total_checks,
                    snapshot.grid_used + snapshot.grid_fallbacks
                );
                assert_eq!(
                    snapshot.grid_candidates,
                    snapshot.grid_used.saturating_mul(3)
                );
                thread::yield_now();
            }
        });

        let snapshot = state.snapshot();
        let expected_total = u64::try_from(WORKER_COUNT * RECORDS_PER_WORKER)
            .expect("small test workload fits in u64");
        assert_eq!(snapshot.total_checks, expected_total);
        assert_eq!(snapshot.grid_used, expected_total / 2);
        assert_eq!(snapshot.grid_fallbacks, expected_total / 2);
        assert_eq!(
            snapshot.total_checks,
            snapshot.grid_used + snapshot.grid_fallbacks
        );
        assert_eq!(
            snapshot.grid_candidates,
            snapshot.grid_used.saturating_mul(3)
        );
    }

    fn unit_simplex_vertices<const D: usize>() -> Vec<Vertex<(), D>> {
        let mut vertices = Vec::with_capacity(D + 1);
        vertices.push(vertex!([0.0_f64; D]).unwrap());
        for axis in 0..D {
            let mut coords = [0.0_f64; D];
            coords[axis] = 1.0;
            vertices.push(vertex!(coords).unwrap());
        }
        vertices
    }

    /// Build a simplex whose feature length is controlled by one shared axis scale.
    fn axis_scaled_simplex_vertices<const D: usize>(scale: f64) -> Vec<Vertex<(), D>> {
        let mut vertices = Vec::with_capacity(D + 1);
        vertices.push(vertex!([0.0_f64; D]).unwrap());
        for axis in 0..D {
            let mut coords = [0.0_f64; D];
            coords[axis] = scale;
            vertices.push(vertex!(coords).unwrap());
        }
        vertices
    }

    /// Build coordinates with only the first component set for tolerance-scale tests.
    fn coords_with_first<const D: usize>(first: f64) -> [f64; D] {
        let mut coords = [0.0_f64; D];
        coords[0] = first;
        coords
    }

    /// Compares the indexed result with the full metric scan across rounded cell boundaries.
    fn duplicate_index_matches_scan_at_rounded_boundaries<const D: usize>() {
        for tolerance in [1.0e-200_f64, 1.0e-10, 0.125, 1.0e200] {
            for axis in 0..D {
                for sign in [-1.0, 1.0] {
                    let mut existing = [0.25 * tolerance; D];
                    existing[axis] = sign * tolerance;
                    let mut tri: Triangulation<FastKernel<f64>, (), (), D> =
                        Triangulation::new_empty(FastKernel::new());
                    let key = tri
                        .tds
                        .insert_vertex_with_mapping(vertex!(existing).unwrap())
                        .unwrap();
                    let threshold = DedupTolerance::try_new(tolerance).unwrap();
                    for cell_size in [tolerance, 2.0 * tolerance] {
                        let mut index = HashGridIndex::try_new(cell_size).unwrap();
                        index.insert_vertex(key, &existing);
                        for offset in [
                            -f64::from_bits(1),
                            0.0,
                            tolerance.next_down(),
                            tolerance,
                            tolerance.next_up(),
                            (2.0 * tolerance).next_down(),
                            2.0 * tolerance,
                            (2.0 * tolerance).next_up(),
                            3.0 * tolerance,
                        ] {
                            let mut query = existing;
                            query[axis] = sign * offset;
                            let query = Point::try_new(query).unwrap();
                            let scanned = tri.duplicate_coordinates_error(&query, threshold, None);
                            let indexed =
                                tri.duplicate_coordinates_error(&query, threshold, Some(&index));
                            assert_eq!(
                                indexed, scanned,
                                "D={D}, axis={axis}, tolerance={tolerance}, cell={cell_size}, query={query:?}"
                            );
                        }
                    }
                }
            }
        }

        // The stored gap is exactly tolerance + 2^-1074. Its rounded
        // subtraction equals the threshold, and the cells are two apart.
        let tolerance = 1.0e-10;
        let existing = coords_with_first::<D>(tolerance);
        let query = coords_with_first::<D>(-f64::from_bits(1));
        let mut tri: Triangulation<FastKernel<f64>, (), (), D> =
            Triangulation::new_empty(FastKernel::new());
        let key = tri
            .tds
            .insert_vertex_with_mapping(vertex!(existing).unwrap())
            .unwrap();
        let mut index = HashGridIndex::try_new(tolerance).unwrap();
        index.insert_vertex(key, &existing);
        let threshold = DedupTolerance::try_new(tolerance).unwrap();
        assert!(!index.covers_distance(&query, threshold));
        for grid in [None, Some(&index)] {
            assert_matches!(
                tri.duplicate_coordinates_error(&Point::try_new(query).unwrap(), threshold, grid),
                None
            );
            // A true tie must still be rejected, with or without the grid.
            assert_matches!(
                tri.duplicate_coordinates_error(&Point::default(), threshold, grid),
                Some(InsertionError::DuplicateCoordinates { .. })
            );
        }
        assert!(index.covers_distance(&[0.25 * tolerance; D], threshold));
    }

    #[test]
    fn test_select_locate_hint_from_hash_grid_returns_incident_simplex() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let tri = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        let simplex_key = tri.tds.simplex_keys().next().unwrap();

        let mut index: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();
        for (vkey, vertex) in tri.tds.vertices() {
            index.insert_vertex(vkey, vertex.point().coords());
        }

        let hint = tri.select_locate_hint_from_hash_grid(&[0.05, 0.05], &index);
        assert_eq!(hint, Some(simplex_key));
    }

    #[test]
    fn test_select_locate_hint_from_hash_grid_skips_missing_simplex() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());
        let vkey = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        {
            let vertex = tri.tds.vertex_mut_for_test(vkey).unwrap();
            vertex.set_incident_simplex(Some(SimplexKey::default()));
        }

        let mut index: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();
        index.insert_vertex(vkey, &[0.0, 0.0]);

        let hint = tri.select_locate_hint_from_hash_grid(&[0.0, 0.0], &index);
        assert!(hint.is_none());
    }

    #[test]
    fn test_duplicate_coordinates_error_uses_hash_grid_index() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());
        let vkey = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();

        let mut index: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();
        index.insert_vertex(vkey, &[0.0, 0.0]);

        let tol = DedupTolerance::try_new(1e-10).unwrap();
        let err = tri.duplicate_coordinates_error(&Point::default(), tol, Some(&index));
        assert_matches!(err, Some(InsertionError::DuplicateCoordinates { .. }));
    }

    #[test]
    fn test_duplicate_coordinates_error_falls_back_when_index_unusable() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());
        let _ = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();

        let mut index: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();
        index.remove_vertex(&VertexKey::default(), &[f64::NAN, 0.0]);
        let tol = DedupTolerance::try_new(1e-10).unwrap();
        let err = tri.duplicate_coordinates_error(&Point::default(), tol, Some(&index));
        assert_matches!(err, Some(InsertionError::DuplicateCoordinates { .. }));
    }

    /// Distinguishes an overflowing square from an unrepresentable span or length.
    fn duplicate_coordinate_tolerance_handles_extreme_spans<const D: usize>() {
        let origin = [0.0; D];
        let mut reference = [0.0; D];
        reference[0] = 3.0e200;
        reference[1] = 4.0e200;
        let tolerance = duplicate_coordinate_tolerance_from_references(&origin, [&reference]);
        assert_relative_eq!(tolerance.get(), 5.0e190, max_relative = 1.0e-14);

        let negative = coords_with_first::<D>(-f64::MAX);
        let positive = coords_with_first::<D>(f64::MAX);
        let subtraction_overflow =
            duplicate_coordinate_tolerance_from_references(&negative, [&positive]);
        assert_eq!(subtraction_overflow, DedupTolerance::DEFAULT_RELATIVE);

        let length_overflow =
            duplicate_coordinate_tolerance_from_references(&origin, [&[f64::MAX; D]]);
        assert_eq!(length_overflow, DedupTolerance::DEFAULT_RELATIVE);

        // Without a hint the nearest-neighbor distance can itself overflow,
        // even though both the stored vertex and query are finite.
        let mut tri: Triangulation<FastKernel<f64>, (), (), D> =
            Triangulation::new_empty(FastKernel::new());
        tri.tds
            .insert_vertex_with_mapping(vertex!(negative).unwrap())
            .unwrap();
        let tolerance = tri.insertion_scales(&positive, None).1;
        assert_eq!(tolerance, DedupTolerance::DEFAULT_RELATIVE);

        // A distance outside the finite range cannot displace the finite
        // 3-4-5 edge. Its squared length alone would overflow.
        let overflowing = [f64::MAX; D];
        tri.tds
            .insert_vertex_with_mapping(vertex!(overflowing).unwrap())
            .unwrap();
        tri.tds
            .insert_vertex_with_mapping(vertex!(reference).unwrap())
            .unwrap();
        assert_relative_eq!(
            tri.nearest_vertex_distance(&origin, None).unwrap(),
            5.0e200,
            max_relative = 1.0e-14
        );
        let tiny = f64::from_bits(1);
        tri.tds
            .insert_vertex_with_mapping(vertex!(coords_with_first::<D>(tiny)).unwrap())
            .unwrap();
        assert_eq!(
            tri.nearest_vertex_distance(&origin, None)
                .unwrap()
                .to_bits(),
            tiny.to_bits()
        );
    }

    fn duplicate_coordinate_tolerance_scales_down_for_small_features<const D: usize>() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), D> =
            Triangulation::new_empty(FastKernel::new());
        let _ = tri
            .tds
            .insert_vertex_with_mapping(vertex!(coords_with_first::<D>(1.0e-6)).unwrap())
            .unwrap();

        let candidate = coords_with_first::<D>(1.0e-6 + 1.0e-11);
        let tolerance = tri.insertion_scales(&candidate, None).1;

        assert!(
            tolerance.get() < 1.0e-10,
            "small-scale inputs should not inherit a fixed scalar-unit tolerance"
        );
        assert!(
            tri.duplicate_coordinates_error(&Point::try_new(candidate).unwrap(), tolerance, None)
                .is_none(),
            "distinct small-scale vertices should not be skipped as duplicates"
        );
    }

    fn duplicate_coordinate_tolerance_uses_hint_simplex_span<const D: usize>() {
        let vertices = unit_simplex_vertices::<D>();
        let tds = build_initial_simplex::<(), (), D>(&vertices).unwrap();
        let tri = Triangulation::<FastKernel<f64>, (), (), D>::new_with_tds(FastKernel::new(), tds);
        let hint = tri.tds.simplex_keys().next();
        let candidate = coords_with_first::<D>(5.0e-11);
        let tolerance = tri.insertion_scales(&candidate, hint).1;

        assert!(
            tolerance.get() > 1.0e-10,
            "unit-scale hint simplices should preserve near-duplicate filtering"
        );
        assert_matches!(
            tri.duplicate_coordinates_error(&Point::try_new(candidate).unwrap(), tolerance, None),
            Some(InsertionError::DuplicateCoordinates { .. })
        );
    }

    fn duplicate_index_rebuilds_when_tolerance_exceeds_cell_size<const D: usize>() {
        let vertices = axis_scaled_simplex_vertices::<D>(1.0e6);
        let tds = build_initial_simplex::<(), (), D>(&vertices).unwrap();
        let tri = Triangulation::<FastKernel<f64>, (), (), D>::new_with_tds(FastKernel::new(), tds);
        let hint = tri.tds.simplex_keys().next();
        let candidate = [1.0_f64; D];
        let tolerance = tri.insertion_scales(&candidate, hint).1;
        let mut index: HashGridIndex<D> = HashGridIndex::try_new(1.0e-10).unwrap();
        for (vkey, vertex) in tri.tds.vertices() {
            index.insert_vertex(vkey, vertex.point().coords());
        }

        tri.ensure_duplicate_index_cell_size(Some(&mut index), tolerance);

        assert!(
            index.cell_size() >= tolerance.get(),
            "rebuilt duplicate index must cover the requested tolerance"
        );
        assert!(
            index.for_each_candidate_vertex_key(&candidate, |_| false),
            "rebuilt duplicate index should remain queryable"
        );
    }

    fn duplicate_index_rebuild_adds_headroom_for_small_growth<const D: usize>() {
        let tri: Triangulation<FastKernel<f64>, (), (), D> =
            Triangulation::new_empty(FastKernel::new());
        let mut index: HashGridIndex<D> = HashGridIndex::try_new(1.0).unwrap();

        tri.ensure_duplicate_index_cell_size(
            Some(&mut index),
            DedupTolerance::try_new(1.1).unwrap(),
        );
        assert_abs_diff_eq!(index.cell_size(), 2.0, epsilon = f64::EPSILON);

        tri.ensure_duplicate_index_cell_size(
            Some(&mut index),
            DedupTolerance::try_new(1.5).unwrap(),
        );
        assert_abs_diff_eq!(index.cell_size(), 2.0, epsilon = f64::EPSILON);

        tri.ensure_duplicate_index_cell_size(
            Some(&mut index),
            DedupTolerance::try_new(5.0).unwrap(),
        );
        assert_abs_diff_eq!(index.cell_size(), 5.0, epsilon = f64::EPSILON);
    }

    #[test]
    fn test_duplicate_coordinates_error_handles_extreme_finite_coordinates() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());
        let _ = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();

        let point = Point::try_new([1.0e308, 1.0e308]).unwrap();
        assert_matches!(
            tri.duplicate_coordinates_error(
                &point,
                DedupTolerance::try_new(1.5e308).unwrap(),
                None
            ),
            Some(InsertionError::DuplicateCoordinates { .. })
        );
        assert!(
            tri.duplicate_coordinates_error(
                &point,
                DedupTolerance::try_new(1.3e308).unwrap(),
                None
            )
            .is_none()
        );

        let boundary = Point::try_new([1.5e308, 0.0]).unwrap();
        assert_matches!(
            tri.duplicate_coordinates_error(
                &boundary,
                DedupTolerance::try_new(1.5e308).unwrap(),
                None
            ),
            Some(InsertionError::DuplicateCoordinates { .. })
        );
    }

    macro_rules! test_duplicate_tolerance_dimensions {
        ($($dim:expr),+ $(,)?) => {
            pastey::paste! {
                $(
                    #[test]
                    fn [<test_duplicate_coordinate_tolerance_handles_extreme_spans_ $dim d>]() {
                        duplicate_coordinate_tolerance_handles_extreme_spans::<$dim>();
                    }

                    #[test]
                    fn [<test_duplicate_coordinate_tolerance_scales_down_for_small_features_ $dim d>]() {
                        duplicate_coordinate_tolerance_scales_down_for_small_features::<$dim>();
                    }

                    #[test]
                    fn [<test_duplicate_coordinate_tolerance_uses_hint_simplex_span_ $dim d>]() {
                        duplicate_coordinate_tolerance_uses_hint_simplex_span::<$dim>();
                    }

                    #[test]
                    fn [<test_duplicate_index_rebuilds_when_tolerance_exceeds_cell_size_ $dim d>]() {
                        duplicate_index_rebuilds_when_tolerance_exceeds_cell_size::<$dim>();
                    }

                    #[test]
                    fn [<test_duplicate_index_rebuild_adds_headroom_for_small_growth_ $dim d>]() {
                        duplicate_index_rebuild_adds_headroom_for_small_growth::<$dim>();
                    }

                    #[test]
                    fn [<test_duplicate_index_matches_scan_at_rounded_boundaries_ $dim d>]() {
                        duplicate_index_matches_scan_at_rounded_boundaries::<$dim>();
                    }
                )+
            }
        };
    }

    test_duplicate_tolerance_dimensions!(2, 3, 4, 5);

    #[test]
    fn test_estimate_local_perturbation_scale_uses_hint_simplex_vertices() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let tri = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        let simplex_key = tri.tds.simplex_keys().next().unwrap();

        let scale = tri.insertion_scales(&[0.1, 0.0], Some(simplex_key)).0;
        assert!((scale - 0.1).abs() < 1e-12);
    }

    #[test]
    fn test_estimate_local_perturbation_scale_clamps_to_min_scale() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());
        let _ = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();

        let scale = tri.insertion_scales(&[0.0, 0.0], None).0;
        let min_scale = DEFAULT_TOLERANCE_F64;
        assert_abs_diff_eq!(scale, min_scale, epsilon = f64::EPSILON);
    }

    #[test]
    fn test_insert_duplicate_coordinates_skips_with_statistics_and_errors_without() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        // First insertion succeeds.
        insert(&mut tri, vertex!([0.0, 0.0, 0.0]).unwrap(), None, None)
            .expect("first insertion should succeed");
        assert_eq!(tri.number_of_vertices(), 1);

        // Second insertion at same coordinates: insert() returns Err; the internal
        // statistics helper reports Skipped so telemetry can classify the no-op.
        let err = insert(&mut tri, vertex!([0.0, 0.0, 0.0]).unwrap(), None, None).unwrap_err();
        assert_matches!(err, InsertionError::DuplicateCoordinates { .. });

        let (outcome, stats) =
            insert_with_statistics(&mut tri, vertex!([0.0, 0.0, 0.0]).unwrap(), None, None)
                .unwrap();
        assert!(stats.skipped());
        assert_matches!(outcome, InsertionOutcome::Skipped { .. });

        // No new vertex should have been inserted.
        assert_eq!(tri.number_of_vertices(), 1);
    }

    #[test]
    fn test_insert_duplicate_uuid_is_non_retryable_and_rolls_back() {
        // Insert a then attempt to insert another vertex with the same UUID.
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        insert(&mut tri, vertex!([0.0, 0.0, 0.0]).unwrap(), None, None)
            .expect("first insertion should succeed");
        assert_eq!(tri.number_of_vertices(), 1);

        let existing_uuid = tri.tds.vertices().next().unwrap().1.uuid();
        let dup = Vertex::try_new_with_uuid(
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            existing_uuid,
            None,
        )
        .unwrap();

        let err = insert(&mut tri, dup, None, None).unwrap_err();
        assert!(
            !err.is_retryable(),
            "Duplicate UUID should be non-retryable"
        );

        // Ensure rollback: vertex count unchanged.
        assert_eq!(tri.number_of_vertices(), 1);
    }

    // =============================================================================
    // Triangulation insert_with_statistics tests (internal API)
    // =============================================================================

    #[test]
    fn triangulation_insert_with_statistics_basic_2d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        // Insert first vertex
        let (outcome, stats) =
            insert_with_statistics(&mut tri, vertex!([0.0, 0.0]).unwrap(), None, None)
                .expect("insertion should succeed");

        assert_matches!(outcome, InsertionOutcome::Inserted { hint: None, .. });
        assert_eq!(stats.attempts, 1);
        assert!(!stats.used_perturbation());
        assert!(!stats.skipped());
        assert!(stats.success());
        assert_eq!(tri.number_of_vertices(), 1);
    }

    #[test]
    fn triangulation_insert_with_statistics_bootstrap_3d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        // Insert D+1 vertices to create initial simplex
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
        ];

        for (i, v) in vertices.into_iter().enumerate() {
            let (outcome, stats) = insert_with_statistics(&mut tri, v, None, None).unwrap();

            assert_matches!(outcome, InsertionOutcome::Inserted { .. });
            assert_eq!(stats.attempts, 1);

            if i < 3 {
                // Bootstrap phase - no hint yet
                assert_matches!(outcome, InsertionOutcome::Inserted { hint: None, .. });
            } else {
                // After D+1 vertices, hint should be available
                assert_matches!(outcome, InsertionOutcome::Inserted { hint: Some(_), .. });
            }
        }

        assert_eq!(tri.number_of_vertices(), 4);
        assert_eq!(tri.number_of_simplices(), 1);
    }

    /// Repair must visit both replacements in the order produced by a boundary split.
    #[test]
    fn boundary_split_repair_seeds_follow_replacement_order_2d() {
        let vertices = standard_simplex_vertices::<2>();
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let mut tri = Triangulation::new_with_tds(FastKernel::new(), tds);
        let original = tri.tds.simplex_keys().next().unwrap();
        let midpoint = vertex![0.5, 0.0].unwrap();
        let key = tri.tds.insert_vertex_with_mapping(midpoint).unwrap();

        let split = tri
            .try_split_2d_boundary_edge_in_located_simplex(
                key,
                midpoint.point(),
                original,
                &mut InsertionTelemetry::default(),
                InsertionTelemetryMode::CountsOnly,
            )
            .unwrap()
            .expect("the midpoint splits the original boundary edge");

        let replacements = split.realization_validation_simplices;
        assert_eq!(replacements.len(), 2);
        assert_ne!(replacements[0], replacements[1]);
        assert!(!tri.tds.contains_simplex(original));
        assert_eq!(split.inserted, (key, Some(replacements[0])));
        assert_eq!(split.repair_seed_simplices, replacements);
        tri.validate_realization().unwrap();
    }

    /// A surviving neighbor seeds repair but needs no new realization check.
    #[test]
    fn hull_realization_excludes_the_surviving_repair_neighbor_3d() {
        let tds = build_initial_simplex::<(), (), 3>(&standard_simplex_vertices::<3>()).unwrap();
        let mut tri = Triangulation::new_with_tds(FastKernel::new(), tds);
        let terminal = tri.tds.simplex_keys().next().unwrap();
        let hull = tri
            .try_insert_impl(
                &vertex![2.0, 2.0, 2.0].unwrap(),
                Some(&SimplexKeyBuffer::new()),
                Some(terminal),
                &mut InsertionTelemetry::default(),
                InsertionTelemetryMode::CountsOnly,
            )
            .unwrap();
        let new = hull.inserted.1.unwrap();
        assert_ne!(new, terminal);
        assert!(tri.tds.contains_simplex(terminal));
        assert_eq!(hull.realization_validation_simplices.as_slice(), &[new]);
        assert_eq!(hull.repair_seed_simplices.as_slice(), &[new, terminal]);
        tri.validate_realization().unwrap();
    }

    /// Filtering retired keys must preserve the buffer and repeated live entries.
    #[test]
    fn live_replacements_reuse_storage_and_preserve_multiplicity_2d() {
        let tds = build_initial_simplex::<(), (), 2>(&standard_simplex_vertices::<2>()).unwrap();
        let mut tri = Triangulation::new_with_tds(FastKernel::new(), tds);
        let removed = tri.tds.simplex_keys().next().unwrap();
        let cavity = tri
            .try_insert_impl(
                &vertex![0.25, 0.25].unwrap(),
                None,
                Some(removed),
                &mut InsertionTelemetry::default(),
                InsertionTelemetryMode::CountsOnly,
            )
            .unwrap();
        assert!(!tri.tds.contains_simplex(removed));
        let replacements = cavity.realization_validation_simplices;
        assert_eq!(cavity.repair_seed_simplices, replacements);
        let [a, b, c] = replacements[..] else {
            panic!("splitting a triangle must produce three replacements");
        };

        // Interleave a stale key with repeated survivors beyond the inline capacity.
        let repeats = CLEANUP_OPERATION_BUFFER_SIZE / 3 + 1;
        let mut keys = SimplexKeyBuffer::new();
        for _ in 0..repeats {
            keys.extend([c, removed, a, b]);
        }
        let storage = keys.as_ptr();
        #[cfg(feature = "count-allocations")]
        let (live, allocations) = measure_with_result(|| tri.live_replacements(keys));
        #[cfg(feature = "count-allocations")]
        assert_eq!(allocations.count_total, 0);
        #[cfg(not(feature = "count-allocations"))]
        let live = tri.live_replacements(keys);
        assert_eq!(live.as_ptr(), storage);
        assert_eq!(live.as_slice(), [c, a, b].repeat(repeats));
    }

    #[test]
    fn triangulation_exterior_insert_3d_uses_local_conflict_without_global_scan() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        for coords in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            insert_with_statistics(&mut tri, vertex!(coords).unwrap(), None, None).unwrap();
        }

        let hint = tri.simplices().next().map(|(simplex_key, _)| simplex_key);
        let detail = tri
            .insert_detailed_with_retry_policy(
                vertex!([2.0, 2.0, 2.0]).unwrap(),
                None,
                hint,
                0,
                None,
                None,
                InsertionTelemetryMode::CountsOnly,
                false,
            )
            .unwrap();

        assert_matches!(detail.outcome, InsertionOutcome::Inserted { .. });
        assert_eq!(detail.telemetry.global_conflict_scans, 0);
        assert_eq!(detail.telemetry.global_conflict_simplices_scanned, 0);
        assert_eq!(detail.telemetry.global_conflict_simplices_found_total, 0);
        assert_eq!(detail.telemetry.global_conflict_scan_nanos, 0);
        assert_eq!(detail.telemetry.locate_scan_fallbacks, 1);
        assert_eq!(detail.telemetry.located_outside, 1);
        assert_eq!(detail.telemetry.conflict_region_calls, 1);
        assert_eq!(detail.telemetry.conflict_region_simplices_total, 0);
        assert_eq!(detail.telemetry.cavity_insertion_calls, 0);
        assert_eq!(detail.telemetry.hull_extension_calls, 1);
        assert!(
            !detail.repair_seed_simplices.is_empty(),
            "hull extension should return local repair seeds"
        );
        let facet_to_simplices = tri.tds.build_facet_to_simplices_map().unwrap();
        assert!(
            facet_to_simplices
                .values()
                .all(|incident_simplices| incident_simplices.len() <= 2),
            "hull extension should leave every facet with at most two incident simplices"
        );
        assert!(tri.is_valid_topology().is_ok());
    }

    #[test]
    fn triangulation_exterior_insert_with_empty_conflicts_uses_local_repair_seeds() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        for coords in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            insert_with_statistics(&mut tri, vertex!(coords).unwrap(), None, None).unwrap();
        }

        let hint = tri.simplices().next().map(|(simplex_key, _)| simplex_key);
        let empty_conflicts = SimplexKeyBuffer::new();
        let detail = tri
            .insert_detailed_with_retry_policy(
                vertex!([2.0, 2.0, 2.0]).unwrap(),
                Some(&empty_conflicts),
                hint,
                0,
                None,
                None,
                InsertionTelemetryMode::CountsOnly,
                false,
            )
            .unwrap();

        assert_eq!(detail.telemetry.global_conflict_scans, 0);
        assert_eq!(detail.telemetry.locate_scan_fallbacks, 1);
        assert_eq!(detail.telemetry.located_outside, 1);
        assert_eq!(detail.telemetry.conflict_region_calls, 1);
        assert_eq!(detail.telemetry.conflict_region_simplices_total, 0);
        assert_eq!(detail.telemetry.cavity_insertion_calls, 0);
        assert_eq!(detail.telemetry.hull_extension_calls, 1);
        let InsertionOutcome::Inserted {
            hint: Some(new), ..
        } = detail.outcome
        else {
            panic!("the new hull simplex must supply the insertion hint");
        };
        let terminal = hint.unwrap();
        assert_ne!(new, terminal);
        assert_eq!(detail.repair_seed_simplices.as_slice(), &[new, terminal]);
        let facet_to_simplices = tri.tds.build_facet_to_simplices_map().unwrap();
        assert!(
            facet_to_simplices
                .values()
                .all(|incident_simplices| incident_simplices.len() <= 2),
            "hull extension should leave every facet with at most two incident simplices"
        );
        assert!(tri.is_valid_topology().is_ok());
    }

    #[test]
    fn triangulation_caller_conflicts_do_not_force_delaunay_repair() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        let start_simplex = tri
            .simplices()
            .next()
            .map(|(simplex_key, _)| simplex_key)
            .unwrap();
        let mut conflict_simplices = SimplexKeyBuffer::new();
        conflict_simplices.push(start_simplex);
        let detail = tri
            .insert_detailed_with_retry_policy(
                vertex!([0.25, 0.25]).unwrap(),
                Some(&conflict_simplices),
                Some(start_simplex),
                0,
                None,
                None,
                InsertionTelemetryMode::CountsOnly,
                false,
            )
            .unwrap();

        assert_matches!(detail.outcome, InsertionOutcome::Inserted { .. });
        assert!(
            !detail.delaunay_repair_required,
            "caller-provided conflict simplices should preserve the cavity insertion repair flag"
        );
        assert!(tri.is_valid_topology().is_ok());
    }

    #[test]
    fn triangulation_insert_with_statistics_hint_usage_4d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 4> =
            Triangulation::new_empty(FastKernel::new());

        // Build initial simplex
        for i in 0..5 {
            let mut coords = [0.0; 4];
            if i > 0 {
                coords[i - 1] = 1.0;
            }
            insert_with_statistics(&mut tri, vertex!(coords).unwrap(), None, None).unwrap();
        }

        // Insert with explicit hint
        let hint_simplex = tri.simplices().next().map(|(key, _)| key);
        let (outcome, stats) = insert_with_statistics(
            &mut tri,
            vertex!([0.2, 0.2, 0.2, 0.2]).unwrap(),
            None,
            hint_simplex,
        )
        .unwrap();

        assert_matches!(outcome, InsertionOutcome::Inserted { hint: Some(_), .. });
        assert_eq!(stats.attempts, 1);
        assert!(stats.success());
    }

    #[test]
    fn triangulation_insert_with_statistics_duplicate_coordinates_3d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        // Insert first vertex
        insert_with_statistics(&mut tri, vertex!([1.0, 2.0, 3.0]).unwrap(), None, None).unwrap();

        // Try duplicate - should be skipped
        let result =
            insert_with_statistics(&mut tri, vertex!([1.0, 2.0, 3.0]).unwrap(), None, None);

        assert_matches!(
            result,
            Ok((
                InsertionOutcome::Skipped {
                    error: InsertionError::DuplicateCoordinates { .. }
                },
                _
            ))
        );
    }

    #[test]
    fn diagnostic_switch_does_not_repeat_location() {
        with_retired_switch("DELAUNAY_DEBUG_VALIDATE_LOCATE", || {
            let insert_interior = || {
                let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
                    Triangulation::new_empty(FastKernel::new());
                for coords in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]] {
                    insert_with_statistics(&mut tri, vertex!(coords).unwrap(), None, None).unwrap();
                }
                let (outcome, _) =
                    insert_with_statistics(&mut tri, vertex![0.2, 0.3].unwrap(), None, None)
                        .unwrap();
                assert_matches!(outcome, InsertionOutcome::Inserted { .. });
                tri.validate().unwrap();
                (tri.number_of_vertices(), tri.number_of_simplices())
            };
            let expected = insert_interior();
            let (observed, trace) =
                capture_trace("delaunay::locate", Level::TRACE, insert_interior);
            assert_eq!(observed, expected);
            assert_eq!(
                trace.matches("point-location walk started").count(),
                1,
                "{trace}"
            );
            assert!(trace.contains("mode=Insertion"), "{trace}");
        });
    }

    #[test]
    fn triangulation_insert_with_statistics_multiple_insertions_2d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        let points = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.5, 1.0]).unwrap(),
            vertex!([0.3, 0.3]).unwrap(),
            vertex!([0.7, 0.3]).unwrap(),
        ];

        let mut all_succeeded = true;
        let mut max_attempts = 0;

        for point in points {
            match insert_with_statistics(&mut tri, point, None, None) {
                Ok((InsertionOutcome::Inserted { .. }, stats)) => {
                    max_attempts = max_attempts.max(stats.attempts);
                    assert!(stats.success());
                }
                Ok((InsertionOutcome::Skipped { .. }, _)) | Err(_) => {
                    all_succeeded = false;
                }
            }
        }

        assert!(all_succeeded, "all insertions should succeed");
        assert!(max_attempts >= 1);
        assert_eq!(tri.number_of_vertices(), 5);
    }

    #[test]
    fn triangulation_insert_with_statistics_outcome_types() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        // Test Inserted variant
        let (outcome, _) =
            insert_with_statistics(&mut tri, vertex!([0.0, 0.0]).unwrap(), None, None).unwrap();

        match outcome {
            InsertionOutcome::Inserted { vertex_key, hint } => {
                // Verify we can access the fields
                assert!(tri.vertices().any(|(k, _)| k == vertex_key));
                assert_eq!(hint, None); // No hint during bootstrap
            }
            InsertionOutcome::Skipped { .. } => panic!("expected Inserted, got Skipped"),
        }
    }

    #[test]
    fn triangulation_insert_with_statistics_sequential_5d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 5> =
            Triangulation::new_empty(FastKernel::new());

        // Insert 6 vertices to form initial simplex
        for i in 0..6 {
            let mut coords = [0.0; 5];
            if i > 0 {
                coords[i - 1] = 1.0;
            }

            let (outcome, stats) =
                insert_with_statistics(&mut tri, vertex!(coords).unwrap(), None, None).unwrap();

            assert_matches!(outcome, InsertionOutcome::Inserted { .. });
            assert_eq!(stats.attempts, 1);
            assert!(stats.success());
        }

        assert_eq!(tri.number_of_vertices(), 6);
        assert_eq!(tri.number_of_simplices(), 1);
    }

    #[test]
    fn statistics_simplices_removed_during_repair() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        // Build simplex
        insert_with_statistics(&mut tri, vertex!([0.0, 0.0]).unwrap(), None, None).unwrap();
        insert_with_statistics(&mut tri, vertex!([1.0, 0.0]).unwrap(), None, None).unwrap();
        insert_with_statistics(&mut tri, vertex!([0.5, 1.0]).unwrap(), None, None).unwrap();

        let simplices_before = tri.number_of_simplices();

        // Insert interior point - might trigger repair
        let (_outcome, stats) =
            insert_with_statistics(&mut tri, vertex!([0.5, 0.3]).unwrap(), None, None).unwrap();

        let simplices_after = tri.number_of_simplices();

        // Basic sanity: repair can't remove more simplices than existed before insertion.
        assert!(
            stats.simplices_removed_during_repair <= simplices_before,
            "simplices_removed_during_repair ({}) should not exceed simplex count before insertion ({}); simplices after insertion: {}",
            stats.simplices_removed_during_repair,
            simplices_before,
            simplices_after
        );
    }

    // =============================================================================
    // insert_with_conflict_region: cavity reduction loop branch coverage
    //
    // These tests exercise `insert_with_conflict_region` directly via a synthetic
    // TDS rather than through the public API.  The goal is to cover the loop arms
    // (RidgeFan SHRINK, DisconnectedBoundary EXPAND / SHRINK-fallback / else-break,
    // and the post-loop error paths) that are not reachable through normal Delaunay
    // insertions.
    // =============================================================================

    /// `DisconnectedBoundary` where disconnected simplices have no non-conflict neighbours:
    /// `else { break; }` fires, then the D<3 star-split fallback is taken.
    ///
    /// Covers: `DisconnectedBoundary` `else { break; }` (line 3492), `should_fallback=true`
    /// path (lines 3530-3555), and `suspicion.fallback_star_split` being set.
    #[test]
    fn test_cavity_reduction_disconnected_no_neighbors_sets_star_split_2d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        // Two triangles that share no vertices (→ DisconnectedBoundary on extraction).
        let v0 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let v1 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([1.0, 0.0]).unwrap())
            .unwrap();
        let v2 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.5, 1.0]).unwrap())
            .unwrap();
        let v3 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([5.0, 0.0]).unwrap())
            .unwrap();
        let v4 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([6.0, 0.0]).unwrap())
            .unwrap();
        let v5 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([5.5, 1.0]).unwrap())
            .unwrap();

        let simplex_a = tri
            .tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2], None).unwrap(),
            )
            .unwrap();
        let simplex_b = tri
            .tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v3, v4, v5], None).unwrap(),
            )
            .unwrap();

        // Neither simplex has any neighbour pointers, so `simplices_to_add` will be empty on
        // the first iteration and the `else { break; }` arm fires immediately.
        let new_v = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.5, 0.3]).unwrap())
            .unwrap();
        let point = Point::try_new([0.5_f64, 0.3_f64]).expect("finite point coordinates");

        let mut conflict_simplices = SimplexKeyBuffer::new();
        conflict_simplices.push(simplex_a);
        conflict_simplices.push(simplex_b);

        let mut suspicion = SuspicionFlags::default();
        let result = tri.insert_with_conflict_region(
            new_v,
            &point,
            conflict_simplices,
            Some(simplex_a),
            &mut suspicion,
        );

        // Splitting A cannot attach its three replacement triangles to B.
        assert_matches!(
            result.err(),
            Some(InsertionError::TopologyValidation {
                source: TdsError::DisconnectedReplacement {
                    visited: 3,
                    surviving: 3,
                    total: 4,
                    ..
                }
            })
        );
        assert!(tri.tds.contains_simplex(simplex_b));
        // `else { break; }` → Err(DisconnectedBoundary) → should_fallback=true (D<3)
        // → star-split fallback sets suspicion.fallback_star_split.
        assert!(
            suspicion.fallback_star_split,
            "DisconnectedBoundary with no non-conflict neighbours should trigger star-split (D=2)"
        );
    }

    /// Three tetrahedra sharing one face fail before filling a cavity.
    /// Exterior insertion indexes hull facets, while an interior hint takes
    /// the finite conflict path. Neither may fall back to a star split.
    #[test]
    fn test_cavity_reduction_nonmanifold_3d_returns_error_without_star_split() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        let v0 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0, 0.0]).unwrap())
            .unwrap();
        let v1 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([1.0, 0.0, 0.0]).unwrap())
            .unwrap();
        let v2 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 1.0, 0.0]).unwrap())
            .unwrap();
        // Three distinct fourth vertices that all pair with the {v0,v1,v2} face.
        let v3 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0, 1.0]).unwrap())
            .unwrap();
        let v4 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0, -1.0]).unwrap())
            .unwrap();
        let v5 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0, 2.0]).unwrap())
            .unwrap();

        let simplex1 = tri
            .tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v3], None).unwrap(),
            )
            .unwrap();
        let simplex2 = tri
            .tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v4], None).unwrap(),
            )
            .unwrap();
        let simplex3 = tri
            .tds
            .insert_simplex_bypassing_topology_checks_for_test(
                Simplex::try_new_with_data(vec![v0, v1, v2, v5], None).unwrap(),
            )
            .unwrap();

        let new_v = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.1, 0.1, 0.1]).unwrap())
            .unwrap();
        let point = Point::try_new([0.1_f64, 0.1_f64, 0.1_f64]).expect("finite point coordinates");

        let mut conflict_simplices = SimplexKeyBuffer::new();
        conflict_simplices.push(simplex1);
        conflict_simplices.push(simplex2);
        conflict_simplices.push(simplex3);

        let generation = tri.tds.generation();
        let mut suspicion = SuspicionFlags::default();
        let exterior = tri.insert_with_conflict_region(
            new_v,
            &point,
            conflict_simplices.clone(),
            None,
            &mut suspicion,
        );
        assert_matches!(
            exterior.err(),
            Some(InsertionError::HullExtension {
                reason: HullExtensionReason::Tds {
                    source: TdsError::FacetError {
                        source: FacetError::InvalidFacetMultiplicity { found: 3, .. },
                    }
                },
            })
        );
        assert!(!suspicion.fallback_star_split);
        assert_eq!(tri.tds.generation(), generation);

        let interior = tri.insert_with_conflict_region(
            new_v,
            &point,
            conflict_simplices,
            Some(simplex1),
            &mut suspicion,
        );
        assert_matches!(
            interior.err(),
            Some(InsertionError::ConflictRegion {
                source: ConflictError::NonManifoldFacet {
                    simplex_count: 3,
                    ..
                }
            })
        );
        assert_eq!(tri.tds.generation(), generation);
        assert_eq!(tri.tds.number_of_simplices(), 3);
        for key in [simplex1, simplex2, simplex3] {
            assert!(tri.tds.contains_simplex(key));
        }
        assert!(
            !suspicion.fallback_star_split,
            "D=3 should NOT enter star-split fallback"
        );
    }

    /// Four 2D triangles all sharing a common vertex but with no shared edges produce a
    /// `RidgeFan` error (`facet_count >= 3` for the shared vertex).  Because
    /// `conflict_simplices.len() = 4 > D+1 = 3`, the SHRINK branch fires on the first
    /// iteration, removing the extra fan simplices from the conflict region.
    ///
    /// The reduced boundary must agree with the retained triangles.
    #[test]
    fn test_cavity_reduction_ridge_fan_shrink_fires_for_4_conflict_simplices_2d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        // `center` appears in 8 boundary edges (2 per simplex × 4 simplices) → RidgeFan.
        let center = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let [va, vb, vc, vd, ve, vf, vg, vh] = [
            [-1.0, 2.0],
            [1.0, 2.0],
            [-3.0, -2.0],
            [-2.0, -3.0],
            [3.0, -2.0],
            [2.0, -3.0],
            [-4.0, 1.0],
            [-4.0, -1.0],
        ]
        .map(|coords| {
            tri.tds
                .insert_vertex_with_mapping(vertex!(coords).unwrap())
                .unwrap()
        });

        let [simplex1, simplex2, simplex3, simplex4] = [[va, vb], [vc, vd], [ve, vf], [vg, vh]]
            .map(|[a, b]| {
                tri.tds
                    .insert_simplex_with_mapping(
                        Simplex::try_new_with_data(vec![center, a, b], None).unwrap(),
                    )
                    .unwrap()
            });

        let new_v = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.3, 1.0]).unwrap())
            .unwrap();
        let point = Point::try_new([0.3_f64, 1.0_f64]).expect("finite point coordinates");

        let mut conflict_simplices = SimplexKeyBuffer::new();
        conflict_simplices.push(simplex1);
        conflict_simplices.push(simplex2);
        conflict_simplices.push(simplex3);
        conflict_simplices.push(simplex4);

        let mut reduced_conflict_simplices = conflict_simplices.clone();
        let mut repair_seed_simplices = SimplexKeyBuffer::new();
        let mut delaunay_repair_required = false;
        let boundary = tri.reduce_conflict_region_to_cavity_boundary(
            &mut reduced_conflict_simplices,
            &mut repair_seed_simplices,
            &mut delaunay_repair_required,
        );
        // Each triangle contributes two edges at the center. Depending on
        // facet iteration order, the first two edges may belong to different
        // triangles. At most one triangle can survive removal of all extras.
        let boundary = boundary.unwrap();
        assert!(reduced_conflict_simplices.len() <= 1);
        assert_eq!(boundary.len(), 3 * reduced_conflict_simplices.len());
        assert_eq!(
            repair_seed_simplices.len() + reduced_conflict_simplices.len(),
            4
        );
        for key in &conflict_simplices {
            assert_ne!(
                reduced_conflict_simplices.contains(key),
                repair_seed_simplices.contains(key)
            );
        }
        assert!(delaunay_repair_required);

        let mut suspicion = SuspicionFlags::default();
        let result = tri.insert_with_conflict_region(
            new_v,
            &point,
            conflict_simplices,
            Some(simplex1),
            &mut suspicion,
        );
        // Only simplex1 contains the inserted point. Splitting it leaves
        // the other three components detached. Splitting any other triangle
        // creates incoherently oriented neighbors along an edge through new_v.
        if reduced_conflict_simplices
            .first()
            .copied()
            .unwrap_or(simplex1)
            == simplex1
        {
            assert_matches!(
                result.err(),
                Some(InsertionError::TopologyValidation {
                    source: TdsError::DisconnectedReplacement {
                        visited: 3,
                        surviving: 3,
                        total: 6,
                        ..
                    }
                })
            );
        } else {
            assert_matches!(result.err(), Some(InsertionError::TopologyValidation {
                source: TdsError::OrientationViolation {
                    facet_vertices, observed_odd_permutation, expected_odd_permutation, ..
                }
            }) if facet_vertices.contains(&new_v) && observed_odd_permutation != expected_odd_permutation);
        }
    }

    /// A disconnected component first expands across its sole neighbor,
    /// then shrinks when no further expansion is possible.
    #[test]
    fn test_cavity_reduction_disconnected_expand_then_shrink_2d() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        // Group A: simplex_a = {v0,v1,v2} shares edge {v0,v1} with simplex_c = {v0,v1,v6}.
        let v0 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let v1 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([1.0, 0.0]).unwrap())
            .unwrap();
        let v2 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.5, 1.0]).unwrap())
            .unwrap();
        let v6 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.5, -1.0]).unwrap())
            .unwrap();
        // Group B: simplex_b = {v3,v4,v5} shares edge {v3,v4} with simplex_d = {v3,v4,v7}.
        let v3 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([5.0, 0.0]).unwrap())
            .unwrap();
        let v4 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([6.0, 0.0]).unwrap())
            .unwrap();
        let v5 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([5.5, 1.0]).unwrap())
            .unwrap();
        let v7 = tri
            .tds
            .insert_vertex_with_mapping(vertex!([5.5, -1.0]).unwrap())
            .unwrap();

        let simplex_a = tri
            .tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2], None).unwrap(),
            )
            .unwrap();
        // Include simplex_c with simplex_a in the initial component.
        let simplex_c = tri
            .tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v1, v0, v6], None).unwrap(),
            )
            .unwrap();
        let simplex_b = tri
            .tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v3, v4, v5], None).unwrap(),
            )
            .unwrap();
        // simplex_d is a non-conflict neighbour of simplex_b.
        let simplex_d = tri
            .tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v4, v3, v7], None).unwrap(),
            )
            .unwrap();

        tri.tds.assign_neighbors().unwrap();
        tri.tds.assign_incident_simplices().unwrap();
        // Include the entire first component so adding D reaches four cells.
        // With only A and B, the second component exhausts its neighbors at
        // three cells and cannot enter the > D+1 shrink branch.
        let mut region = SimplexKeyBuffer::from([simplex_a, simplex_c, simplex_b].as_slice());
        let mut seeds = SimplexKeyBuffer::new();
        let mut repair = false;
        let boundary = tri
            .reduce_conflict_region_to_cavity_boundary(&mut region, &mut seeds, &mut repair)
            .unwrap();
        assert!(repair);
        assert_eq!(region.as_slice(), &[simplex_a, simplex_c]);
        assert_eq!(boundary.len(), 4);
        assert_eq!(seeds.len(), 2);
        assert!(seeds.contains(&simplex_b) && seeds.contains(&simplex_d));
        let new_v = tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.5, 0.3]).unwrap())
            .unwrap();
        let point = Point::try_new([0.5, 0.3]).unwrap();
        let mut suspicion = SuspicionFlags::default();
        // The two groups are intentionally disconnected. The replacement
        // certificate must reject the four-cell fan detached from group B.
        assert!(matches!(
            tri.insert_with_conflict_region(new_v, &point, region, Some(simplex_a), &mut suspicion),
            Err(InsertionError::TopologyValidation {
                source: TdsError::DisconnectedReplacement {
                    visited: 4,
                    surviving: 4,
                    total: 6,
                    ..
                }
            })
        ));
        assert!(!suspicion.fallback_star_split);
        assert!(tri.tds.contains_simplex(simplex_b) && tri.tds.contains_simplex(simplex_d));
    }

    #[test]
    fn test_ensure_non_empty_conflict_simplices_passthrough_when_nonempty() {
        let mut buf = SimplexKeyBuffer::new();
        buf.push(SimplexKey::from(KeyData::from_ffi(1)));

        let owned = Cow::Owned(buf);
        let fallback = SimplexKey::from(KeyData::from_ffi(999));
        let result =
            Triangulation::<FastKernel<f64>, (), (), 2>::ensure_non_empty_conflict_simplices(
                owned, fallback,
            );
        assert_eq!(result.len(), 1);
    }

    #[test]
    fn test_ensure_non_empty_conflict_simplices_uses_fallback_when_empty() {
        let buf = SimplexKeyBuffer::new();
        let fallback = SimplexKey::from(KeyData::from_ffi(42));
        let result =
            Triangulation::<FastKernel<f64>, (), (), 2>::ensure_non_empty_conflict_simplices(
                Cow::Owned(buf),
                fallback,
            );
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], fallback);
    }

    #[test]
    fn test_star_split_boundary_facets_produces_d_plus_1_facets() {
        let ck = SimplexKey::from(KeyData::from_ffi(7));
        let facets = Triangulation::<FastKernel<f64>, (), (), 3>::star_split_boundary_facets(ck);
        assert_eq!(facets.len(), 4); // D+1 = 4 for 3D
        for (i, fh) in facets.iter().enumerate() {
            assert_eq!(fh.simplex_key(), ck);
            assert_eq!(<usize as From<u8>>::from(fh.facet_index()), i);
        }
    }

    // =========================================================================
    // INSERTION PIPELINE: BOOTSTRAP, INITIAL SIMPLEX, BEYOND-SIMPLEX
    // =========================================================================

    /// Macro: dimension-parametric insertion pipeline tests.
    macro_rules! test_insert_pipeline {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_insert_bootstrap_phase_ $dim d>]() {
                    let mut tri: Triangulation<FastKernel<f64>, (), (), $dim> =
                        Triangulation::new_empty(FastKernel::new());

                    // Insert fewer than D+1 vertices: should remain in bootstrap (no simplices).
                    let verts = standard_simplex_vertices::<$dim>();
                    for v in &verts[..$dim] {
                        let (vk, hint) = insert(&mut tri, *v, None, None).unwrap();
                        assert!(hint.is_none(), "{}D: no hint during bootstrap", $dim);
                        assert!(tri.tds.vertex(vk).is_some());
                    }
                    assert_eq!(tri.number_of_vertices(), $dim);
                    assert_eq!(tri.number_of_simplices(), 0, "{}D: no simplices during bootstrap", $dim);
                }

                #[test]
                fn [<test_insert_initial_simplex_via_insert_ $dim d>]() {
                    let mut tri: Triangulation<FastKernel<f64>, (), (), $dim> =
                        Triangulation::new_empty(FastKernel::new());

                    let verts = standard_simplex_vertices::<$dim>();
                    for v in &verts {
                        insert(&mut tri, *v, None, None).unwrap();
                    }
                    assert_eq!(tri.number_of_vertices(), $dim + 1);
                    assert_eq!(tri.number_of_simplices(), 1, "{}D: exactly 1 simplex after D+1 vertices", $dim);

                    // The simplex must have D+1 vertices.
                    let (_, simplex) = tri.simplices().next().unwrap();
                    assert_eq!(simplex.number_of_vertices(), $dim + 1);
                }

                #[test]
                fn [<test_insert_beyond_initial_simplex_ $dim d>]() {
                    let mut tri: Triangulation<FastKernel<f64>, (), (), $dim> =
                        Triangulation::new_empty(FastKernel::new());

                    // Build initial simplex.
                    let verts = standard_simplex_vertices::<$dim>();
                    for v in &verts {
                        insert(&mut tri, *v, None, None).unwrap();
                    }
                    assert_eq!(tri.number_of_simplices(), 1);

                    // Insert an interior point.
                    let mut interior = [0.0; $dim];
                    for c in interior.iter_mut() {
                        *c = 1.0 / (f64::from($dim + 1_i32) * 2.0);
                    }
                    let interior_vertex = vertex!(interior).unwrap();
                    let (_, hint) = insert(&mut tri, interior_vertex, None, None).unwrap();

                    assert!(hint.is_some(), "{}D: hint returned after D+2 insertion", $dim);
                    assert!(tri.number_of_simplices() > 1, "{}D: simplex count increased", $dim);
                    assert!(
                        tri.is_valid_topology().is_ok(),
                        "{}D: topology valid after insertion",
                        $dim
                    );
                }
            }
        };
    }

    test_insert_pipeline!(2);
    test_insert_pipeline!(3);
    test_insert_pipeline!(4);

    // =========================================================================
    // INSERT_WITH_STATISTICS: STATISTICS TRACKING
    // =========================================================================

    #[test]
    fn test_insert_with_statistics_tracks_simplices_removed() {
        // Build a 2D triangulation with several points, verify stats fields.
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        let points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.25, 0.25]];
        for coords in &points {
            let (outcome, stats) =
                insert_with_statistics(&mut tri, vertex!(*coords).unwrap(), None, None).unwrap();
            assert!(stats.success());
            assert_matches!(outcome, InsertionOutcome::Inserted { .. });
            assert_eq!(stats.attempts, 1);
        }
        assert_eq!(tri.number_of_vertices(), 4);
        assert!(tri.number_of_simplices() >= 2);
    }

    // =========================================================================
    // DUPLICATE COORDINATES ERROR: LINEAR FALLBACK (NO INDEX)
    // =========================================================================

    #[test]
    fn test_duplicate_coordinates_error_linear_scan_no_index() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());
        let _ = tri
            .tds
            .insert_vertex_with_mapping(vertex!([3.0, 4.0]).unwrap())
            .unwrap();

        let tol = DedupTolerance::try_new(1e-10).unwrap();
        // No index provided: should fall back to linear scan.
        let err = tri.duplicate_coordinates_error(&Point::try_new([3.0, 4.0]).unwrap(), tol, None);
        assert_matches!(err, Some(InsertionError::DuplicateCoordinates { .. }));

        // Non-duplicate should return None.
        let no_err =
            tri.duplicate_coordinates_error(&Point::try_new([99.0, 99.0]).unwrap(), tol, None);
        assert!(no_err.is_none());
    }

    // =========================================================================
    // ESTIMATE LOCAL PERTURBATION SCALE: NO VERTICES
    // =========================================================================

    #[test]
    fn test_estimate_local_perturbation_scale_no_vertices() {
        let tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());
        let scale = tri.insertion_scales(&[1.0, 2.0, 3.0], None).0;
        // With no vertices, scale should be 1.0 (the default).
        assert_abs_diff_eq!(scale, 1.0, epsilon = 1e-12);
    }

    // =========================================================================
    // PROGRESSIVE PERTURBATION: SCALE INVARIANCE
    // =========================================================================

    /// Construct the same 3D geometry at three different uniform scales and verify
    /// that the same number of vertices are successfully inserted at each scale.
    /// This validates that perturbation is proportional to local feature size.
    #[test]
    fn test_perturbation_scale_invariance_3d() {
        const EXPECTED_VERTEX_COUNT: usize = 8;
        const EXPECTED_SIMPLEX_COUNT: usize = 10;

        fn build_at_scale(scale: f64) -> (usize, usize) {
            let base_coords: [[f64; 3]; 8] = [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.07],
                [1.0, 0.11, 1.0],
                [0.13, 1.0, 1.0],
                [0.47, 0.53, 0.61],
            ];
            let vertices: Vec<Vertex<(), 3>> = base_coords
                .iter()
                .map(|c| vertex!([c[0] * scale, c[1] * scale, c[2] * scale]).unwrap())
                .collect();
            let dt: DelaunayTriangulation<_, (), (), 3> =
                DelaunayTriangulation::builder(&vertices).build().unwrap();
            (dt.number_of_vertices(), dt.number_of_simplices())
        }

        let (v1, c1) = build_at_scale(1.0);
        let (v2, c2) = build_at_scale(1e6);
        let (v3, c3) = build_at_scale(1e-6);

        // Absolute expectations: catch regressions that affect all scales equally.
        assert_eq!(
            v1, EXPECTED_VERTEX_COUNT,
            "Vertex count regression at unit scale (build_at_scale(1.0))"
        );
        assert_eq!(
            c1, EXPECTED_SIMPLEX_COUNT,
            "Simplex count regression at unit scale (build_at_scale(1.0))"
        );

        // Cross-scale equality: perturbation is proportional to local feature size.
        assert_eq!(
            v1, v2,
            "Vertex count should be scale-invariant (×1 vs ×1e6)"
        );
        assert_eq!(
            v1, v3,
            "Vertex count should be scale-invariant (×1 vs ×1e-6)"
        );
        assert_eq!(
            c1, c2,
            "Simplex count should be scale-invariant (×1 vs ×1e6)"
        );
        assert_eq!(
            c1, c3,
            "Simplex count should be scale-invariant (×1 vs ×1e-6)"
        );
    }

    /// Verify the mantissa-based epsilon selection and exercise the perturbation retry path
    /// with a near-degenerate simplex.
    #[test]
    fn test_perturbation_epsilon_selection_and_retry() {
        // Assert the supported scalar's mantissa-digits branch.
        assert_eq!(
            F64_MANTISSA_DIGITS, 53,
            "f64 should take the 1e-8 epsilon path"
        );

        // Build a 2D triangulation, then insert a point exactly on an existing edge.
        // This near-degenerate configuration exercises the full insert_transactional path
        // including epsilon_value computation.
        let initial_f64: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0_f64, 0.0]).unwrap(),
            vertex!([1.0_f64, 0.0]).unwrap(),
            vertex!([0.0_f64, 1.0]).unwrap(),
        ];
        let tds_f64 = build_initial_simplex::<(), (), 2>(&initial_f64).unwrap();
        let mut tri_f64 = Triangulation::<AdaptiveKernel<f64>, (), (), 2>::new_with_tds(
            AdaptiveKernel::<f64>::new(),
            tds_f64,
        );

        let (outcome_f64, stats_f64) =
            insert_with_statistics(&mut tri_f64, vertex!([0.5_f64, 0.0]).unwrap(), None, None)
                .unwrap();
        assert!(
            stats_f64.attempts >= 1,
            "f64 insertion must execute at least 1 attempt"
        );
        if let InsertionOutcome::Inserted { .. } = outcome_f64 {
            assert_eq!(tri_f64.tds.number_of_vertices(), 4);
        }
    }

    /// Verify the `DEFAULT_PERTURBATION_RETRIES` constant value.
    #[test]
    fn test_default_perturbation_retries_constant() {
        assert_eq!(
            DEFAULT_PERTURBATION_RETRIES, 3,
            "Default perturbation retries should be 3 (4 total attempts)"
        );
    }

    // =========================================================================
    // PROGRESSIVE PERTURBATION: RETRY PATH COVERAGE
    // =========================================================================

    #[expect(
        clippy::too_many_lines,
        reason = "Literal 4D repro point set keeps retry-path coverage deterministic"
    )]
    fn perturbation_retry_repro_points_4d() -> [Point<4>; 20] {
        // Fixed insertion sequence captured from the former randomized sweep
        // (seed 4, index 19). It once exhausted retries because hull extension
        // left finite Delaunay conflicts for an incomplete flip-repair path.
        // Preserve it as exact successful geometry after exterior cavity repair.
        [
            Point::try_new([
                0.660_063_804_566_304_3,
                3.139_352_812_821_116,
                1.460_437_437_858_557_2,
                1.683_976_950_416_514_7,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                2.451_966_162_957_145,
                9.547_229_335_697_903,
                3.306_128_696_560_687_5,
                -3.722_166_730_957_705_6,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -2.344_360_378_074_79,
                -2.755_831_029_562_339,
                -1.275_699_073_649_171_6,
                7.667_812_493_160_508,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -8.633_692_230_033_44,
                1.995_093_685_275_964_6,
                7.993_316_108_703_105,
                -3.310_780_098_197_376_7,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                9.710_410_828_147_591,
                -9.675_293_457_452_888,
                -7.169_080_272_753_141,
                5.405_946_111_675_925_5,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                2.266_246_031_487_613,
                2.481_673_939_102_995,
                3.039_413_140_674_462,
                4.441_464_307_622_285,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                2.565_731_492_709_954,
                8.916_218_617_699_3,
                -3.878_340_784_199_263_4,
                -9.518_720_806_139_726,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -2.067_801_258_479_087_2,
                -5.739_002_626_992_522,
                7.554_154_642_458_165,
                -2.983_334_995_469_171_2,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                7.592_645_474_686_005,
                -3.326_646_745_715_216,
                -3.259_537_116_123_248,
                -4.935_000_398_073_641,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -5.931_807_896_262_18,
                8.897_268_005_841_394,
                0.324_049_126_782_281_15,
                -8.328_532_028_712_647,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -8.182_644_118_410_867,
                5.373_925_359_941_506,
                -9.015_837_749_827_128,
                -1.703_973_344_007_208,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                1.455_467_619_488_706_2,
                9.869_985_381_801_74,
                8.605_618_759_378_327,
                -1.050_236_122_559_873_3,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -5.687_160_826_499_058,
                6.504_655_423_433_022,
                8.941_590_411_569_816,
                9.543_547_641_077_382,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                8.975_549_245_653_312,
                -8.089_655_037_805_944,
                9.936_284_142_216_682,
                -7.816_992_427_475_977,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                5.825_845_324_524_742,
                -7.639_141_597_632_388,
                1.549_524_653_880_336_4,
                4.563_088_344_949_309,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                7.387_141_055_690_918,
                6.194_972_387_680_284,
                -5.764_015_058_796_046,
                9.298_338_336_238_999,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -1.597_916_740_077_209_9,
                -4.938_008_036_006_716,
                7.414_979_546_687_874,
                -7.718_146_418_588_452,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -2.414_045_007_912_424_3,
                8.888_648_260_600_007,
                -5.859_329_894_512_815,
                3.268_096_825_406_147,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                -8.294_250_893_230_837,
                3.083_275_278_154_95,
                8.020_989_920_767_69,
                8.155_291_219_012_977,
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                6.718_748_825_685_814_6,
                -4.640_634_945_941_695,
                2.283_644_483_657_752_7,
                0.837_537_687_473_188_8,
            ])
            .expect("finite point coordinates"),
        ]
    }

    #[test]
    fn test_former_perturbation_retry_sequence_succeeds_exactly_4d() {
        let mut tri: Triangulation<AdaptiveKernel<f64>, (), (), 4> =
            Triangulation::new_empty(AdaptiveKernel::new());
        for (index, point) in perturbation_retry_repro_points_4d().into_iter().enumerate() {
            let v = Vertex::from_validated_point(point, None);
            let (outcome, stats) = insert_with_statistics(&mut tri, v, None, None).unwrap();
            let InsertionOutcome::Inserted { vertex_key, .. } = outcome else {
                panic!("supported 4D vertex {index} must insert: {outcome:?}");
            };
            assert_eq!(stats.attempts, 1);
            assert!(!stats.used_perturbation());
            assert_eq!(
                tri.vertex(vertex_key)
                    .unwrap()
                    .point()
                    .coords()
                    .map(f64::to_bits),
                point.coords().map(f64::to_bits)
            );
            assert_eq!(tri.number_of_vertices(), index + 1);
            if index >= 4 {
                tri.validate_realization().unwrap();
                assert!(tri.delaunay_violation_report(None).unwrap().is_valid());
            }
        }
    }

    /// Exercise the unseeded retry branch with provably rank-deficient input.
    #[test]
    fn test_perturbation_retry_exhaustion_4d() {
        assert_rank_deficient_bootstrap_exhausts_retries(0);
    }

    /// Exercise seeded perturbation and rollback on the same impossible input.
    #[test]
    fn test_perturbation_retry_seeded_branch_4d() {
        assert_rank_deficient_bootstrap_exhausts_retries(0xDEAD_BEEF);
    }
}
