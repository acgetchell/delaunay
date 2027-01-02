//! Construction and performance diagnostics for triangulation workflows.
//!
//! # Examples
//!
//! ```rust
//! use delaunay::prelude::diagnostics::ConstructionTelemetry;
//!
//! let telemetry = ConstructionTelemetry::default();
//! assert!(!telemetry.has_data());
//! ```

#![forbid(unsafe_code)]

use crate::core::algorithms::flips::LocalRepairPhaseTiming;
use crate::core::operations::InsertionTelemetry;
use core::cmp::Reverse;
use core::mem::DropGuard;

#[cfg(feature = "count-allocations")]
#[cfg_attr(docsrs, doc(cfg(feature = "count-allocations")))]
pub use crate::core::util::measure_with_result;
pub use crate::triangulation::insertion::{DuplicateDetectionCollector, DuplicateDetectionMetrics};
use std::cell::{Cell, LazyCell};
use std::fmt::{self, Debug};

/// A cached callsite may evaluate fields on an unobserved thread. Only a
/// formatter needs the value, and several layers can format the same event.
pub(crate) fn deferred_debug<T: Debug>(collect: impl FnOnce() -> T) -> impl Debug {
    let value = LazyCell::new(collect);
    fmt::from_fn(move |formatter| Debug::fmt(&*value, formatter))
}

/// Memoize formatted text only if a subscriber requests the field.
pub(crate) fn deferred_display<T: fmt::Display>(collect: impl FnOnce() -> T) -> impl fmt::Display {
    let value = LazyCell::new(collect);
    fmt::from_fn(move |formatter| fmt::Display::fmt(&*value, formatter))
}

/// Sampling and snapshot limits for the current thread's tracing subscriber.
///
/// A zero interval or limit suppresses the corresponding output. Targets and
/// levels are selected by the subscriber. These settings never select an
/// algorithm, change validation, or cause diagnostic errors to propagate.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::diagnostics::TraceOptions;
///
/// let mut options = TraceOptions::default();
/// options.bulk_progress_every = 100;
/// options.ridge_min_multiplicity = 3;
/// options.scope(|| {
///     // Construct or repair a triangulation here.
/// });
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct TraceOptions {
    /// Post-bootstrap vertices between progress events, including a final sample.
    pub bulk_progress_every: usize,
    /// Visited simplices between conflict-search progress events in debug builds.
    pub conflict_progress_every: usize,
    /// Maximum number of ridge snapshots per repair attempt.
    pub ridge_limit: usize,
    /// Suppress smaller multiplicities and, when positive, adjacency-only snapshots.
    pub ridge_min_multiplicity: usize,
    /// Maximum failed cavity reduction chains to trace within this scope.
    pub cavity_reduction_limit: usize,
    /// Maximum ridge fan dumps within this scope.
    pub ridge_fan_limit: usize,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self {
            bulk_progress_every: 1000,
            conflict_progress_every: 5000,
            ridge_limit: 64,
            ridge_min_multiplicity: 0,
            cavity_reduction_limit: 1,
            ridge_fan_limit: 1,
        }
    }
}

thread_local! {
    // Only active scopes consume one-shot budgets. Independent subscribers
    // outside a scope never inherit suppression from a previous operation.
    static TRACE_OPTIONS: Cell<Option<TraceOptions>> = const { Cell::new(None) };
}

/// Limit each variable-length list separately from the number of events.
pub(crate) const RIDGE_SAMPLE_LIMIT: usize = 16;

impl TraceOptions {
    /// Runs synchronous work with fresh sampling budgets on this thread.
    ///
    /// The previous settings and remaining budgets resume on return or unwind.
    /// Spawned threads need their own scope. Outside a scope, progress and ridge
    /// snapshots use default settings and TRACE reports every failure chain and fan.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::diagnostics::TraceOptions;
    /// use delaunay::prelude::construction::vertex;
    ///
    /// let mut options = TraceOptions::default();
    /// options.bulk_progress_every = 50;
    /// let result = options.scope(|| vertex![0.1, 0.2]);
    /// assert!(result.is_ok());
    /// ```
    pub fn scope<R>(&self, operation: impl FnOnce() -> R) -> R {
        let _restore = DropGuard::new(TRACE_OPTIONS.replace(Some(*self)), |previous| {
            TRACE_OPTIONS.set(previous);
        });
        operation()
    }

    pub(crate) fn current() -> Self {
        TRACE_OPTIONS.get().unwrap_or_default()
    }

    fn claim(budget: impl FnOnce(&mut Self) -> &mut usize) -> bool {
        let Some(mut options) = TRACE_OPTIONS.get() else {
            return true;
        };
        let remaining = budget(&mut options);
        if *remaining == 0 {
            return false;
        }
        *remaining -= 1;
        TRACE_OPTIONS.set(Some(options));
        true
    }

    pub(crate) fn claim_cavity_reduction() -> bool {
        Self::claim(|options| &mut options.cavity_reduction_limit)
    }

    pub(crate) fn claim_ridge_fan() -> bool {
        Self::claim(|options| &mut options.ridge_fan_limit)
    }
}

const LOCAL_REPAIR_SAMPLE_LIMIT: usize = 8;

/// Reason a batch local repair pass was scheduled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchLocalRepairTrigger {
    /// The configured repair cadence fired.
    Cadence,
    /// The pending repair seed frontier exceeded the backlog threshold.
    SeedBacklog,
}

/// One slow batch-local repair sample retained for performance diagnostics.
///
/// Samples are kept in descending wall-clock order and capped so construction
/// telemetry stays bounded even in large debug runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LocalRepairSample {
    /// Vertex insertion index at which the repair ran.
    pub index: usize,
    /// Reason this repair pass was scheduled.
    pub trigger: BatchLocalRepairTrigger,
    /// Number of pending seed simplices repaired by this pass.
    pub seed_simplices: usize,
    /// Wall-clock nanoseconds spent in this local repair call.
    pub elapsed_nanos: u64,
    /// Number of queued repair items checked by this pass.
    pub items_checked: usize,
    /// Number of flips performed by this pass.
    pub flips_performed: usize,
    /// Maximum aggregate queue length reached by this pass.
    pub max_queue_len: usize,
    /// Wall-clock nanoseconds spent processing k=2 facet queue items.
    pub facet_nanos: u64,
    /// Wall-clock nanoseconds spent processing k=3 ridge queue items.
    pub ridge_nanos: u64,
    /// Wall-clock nanoseconds spent checking the local postcondition.
    pub postcondition_nanos: u64,
}

/// Aggregate release-visible telemetry collected during batch construction.
///
/// These counters summarize batch construction at a coarse level so large-scale
/// debug runs can separate construction phases, per-insertion primitive costs,
/// batch-local repair work, and global exterior conflict scans without enabling
/// per-insertion tracing.
#[derive(Debug, Default, Clone)]
#[non_exhaustive]
pub struct ConstructionTelemetry {
    /// Number of timed transactional insertion calls, including failed calls.
    pub insertion_wall_time_calls: usize,
    /// Wall-clock nanoseconds spent in transactional insertion calls.
    pub insertion_wall_time_nanos: u64,
    /// Maximum wall-clock nanoseconds spent in one transactional insertion call.
    pub insertion_wall_time_nanos_max: u64,

    /// Wall-clock nanoseconds spent in the public construction entry point.
    pub construction_total_nanos: u64,
    /// Wall-clock nanoseconds spent preprocessing vertices before topology construction.
    pub construction_preprocessing_nanos: u64,
    /// Wall-clock nanoseconds spent in the bulk insertion loop, including batch local repair.
    pub construction_insert_loop_nanos: u64,
    /// Wall-clock nanoseconds spent finalizing bulk construction after the insertion loop.
    pub construction_finalize_nanos: u64,
    /// Wall-clock nanoseconds spent in the seeded completion repair during finalization.
    pub construction_completion_repair_nanos: u64,
    /// Wall-clock nanoseconds spent canonicalizing orientation during finalization.
    pub construction_orientation_nanos: u64,
    /// Wall-clock nanoseconds spent in final topology validation during finalization.
    pub construction_topology_validation_nanos: u64,
    /// Wall-clock nanoseconds spent in the final global Delaunay validation pass.
    pub construction_final_delaunay_validation_nanos: u64,

    /// Number of point-location calls performed during construction.
    pub locate_calls: usize,
    /// Total facet-walk steps across all point-location calls.
    pub locate_walk_steps_total: usize,
    /// Maximum facet-walk steps taken by a single point-location call.
    pub locate_walk_steps_max: usize,
    /// Number of point-location calls that used a caller-provided hint.
    pub locate_hint_uses: usize,
    /// Number of point-location calls that fell back to a brute-force scan.
    pub locate_scan_fallbacks: usize,
    /// Number of point-location calls that ended inside a simplex.
    pub located_inside: usize,
    /// Number of point-location calls that ended outside the convex hull.
    pub located_outside: usize,
    /// Number of point-location calls that ended on a lower-dimensional feature.
    pub located_on_boundary: usize,

    /// Number of local conflict-region computations observed during construction.
    pub conflict_region_calls: usize,
    /// Total number of simplices in local conflict regions.
    pub conflict_region_simplices_total: usize,
    /// Maximum number of simplices in a single local conflict region.
    pub conflict_region_simplices_max: usize,
    /// Wall-clock nanoseconds spent computing local conflict regions.
    pub conflict_region_nanos: u64,
    /// Maximum wall-clock nanoseconds spent computing one local conflict region.
    pub conflict_region_nanos_max: u64,

    /// Number of cavity insertion attempts observed during construction.
    pub cavity_insertion_calls: usize,
    /// Wall-clock nanoseconds spent filling cavities and wiring neighbors.
    pub cavity_insertion_nanos: u64,
    /// Maximum wall-clock nanoseconds spent in one cavity insertion attempt.
    pub cavity_insertion_nanos_max: u64,

    /// Number of hull extension attempts observed during construction.
    pub hull_extension_calls: usize,
    /// Wall-clock nanoseconds spent extending the convex hull.
    pub hull_extension_nanos: u64,
    /// Maximum wall-clock nanoseconds spent in one hull extension attempt.
    pub hull_extension_nanos_max: u64,

    /// Number of post-insertion topology validations observed during construction.
    pub topology_validation_calls: usize,
    /// Wall-clock nanoseconds spent in post-insertion topology validation.
    pub topology_validation_nanos: u64,
    /// Maximum wall-clock nanoseconds spent in one post-insertion validation.
    pub topology_validation_nanos_max: u64,

    /// Number of batch local Delaunay repair calls during construction.
    pub local_repair_calls: usize,
    /// Wall-clock nanoseconds spent in batch local Delaunay repair.
    pub local_repair_nanos: u64,
    /// Maximum wall-clock nanoseconds spent in one batch local repair call.
    pub local_repair_nanos_max: u64,
    /// Wall-clock nanoseconds spent opening local-repair rollback journals.
    pub local_repair_snapshot_nanos: u64,
    /// Maximum wall-clock nanoseconds spent opening one local-repair rollback journal.
    pub local_repair_snapshot_nanos_max: u64,
    /// Wall-clock nanoseconds spent applying local-repair flip attempts.
    pub local_repair_attempt_nanos: u64,
    /// Maximum wall-clock nanoseconds spent applying flip attempts in one local repair.
    pub local_repair_attempt_nanos_max: u64,
    /// Wall-clock nanoseconds spent seeding local-repair attempt queues.
    pub local_repair_attempt_seed_nanos: u64,
    /// Maximum wall-clock nanoseconds spent seeding local-repair queues in one repair.
    pub local_repair_attempt_seed_nanos_max: u64,
    /// Wall-clock nanoseconds spent processing k=2 facet queue items.
    pub local_repair_attempt_facet_nanos: u64,
    /// Maximum wall-clock nanoseconds spent processing k=2 facets in one repair.
    pub local_repair_attempt_facet_nanos_max: u64,
    /// Wall-clock nanoseconds spent processing k=3 ridge queue items.
    pub local_repair_attempt_ridge_nanos: u64,
    /// Maximum wall-clock nanoseconds spent processing k=3 ridges in one repair.
    pub local_repair_attempt_ridge_nanos_max: u64,
    /// Wall-clock nanoseconds spent processing inverse k=2 edge queue items.
    pub local_repair_attempt_edge_nanos: u64,
    /// Maximum wall-clock nanoseconds spent processing inverse k=2 edges in one repair.
    pub local_repair_attempt_edge_nanos_max: u64,
    /// Wall-clock nanoseconds spent processing inverse k=3 triangle queue items.
    pub local_repair_attempt_triangle_nanos: u64,
    /// Maximum wall-clock nanoseconds spent processing inverse k=3 triangles in one repair.
    pub local_repair_attempt_triangle_nanos_max: u64,
    /// Wall-clock nanoseconds spent checking local-repair postconditions.
    pub local_repair_postcondition_nanos: u64,
    /// Maximum wall-clock nanoseconds spent checking postconditions in one local repair.
    pub local_repair_postcondition_nanos_max: u64,
    /// Wall-clock nanoseconds spent restoring local-repair rollback journals.
    pub local_repair_restore_nanos: u64,
    /// Maximum wall-clock nanoseconds spent restoring one local-repair rollback journal.
    pub local_repair_restore_nanos_max: u64,
    /// Total pending seed simplices repaired by batch local repair calls.
    pub local_repair_seed_simplices_total: usize,
    /// Maximum pending seed-simplex frontier repaired by one batch local repair call.
    pub local_repair_seed_simplices_max: usize,
    /// Number of batch local repair calls fired by the configured cadence.
    pub local_repair_cadence_triggers: usize,
    /// Number of batch local repair calls fired by the seed-backlog threshold.
    pub local_repair_backlog_triggers: usize,
    /// Total queued repair items checked by successful batch local repair calls.
    pub local_repair_items_checked_total: usize,
    /// Total flips performed by successful batch local repair calls.
    pub local_repair_flips_total: usize,
    /// Maximum flips performed by one successful batch local repair call.
    pub local_repair_flips_max: usize,
    /// Maximum queue length reported by one successful batch local repair call.
    pub local_repair_queue_len_max: usize,
    /// Number of successful batch local repair calls that performed no flips.
    pub local_repair_no_flip_calls: usize,
    /// Slowest successful batch-local repair samples, sorted by descending wall time.
    pub local_repair_slow_samples: Vec<LocalRepairSample>,

    /// Number of bulk local-repair seed accumulation calls.
    pub repair_seed_accumulation_calls: usize,
    /// Wall-clock nanoseconds spent accumulating bulk local-repair seeds.
    pub repair_seed_accumulation_nanos: u64,
    /// Maximum wall-clock nanoseconds spent in one bulk seed accumulation call.
    pub repair_seed_accumulation_nanos_max: u64,
    /// Total live seed simplices added to pending bulk local-repair frontiers.
    pub repair_seed_simplices_added_total: usize,
    /// Maximum live seed simplices added by one bulk seed accumulation call.
    pub repair_seed_simplices_added_max: usize,

    /// Number of global exterior-point conflict scans.
    pub global_conflict_scans: usize,
    /// Total simplices scanned by global exterior-point conflict scans.
    pub global_conflict_simplices_scanned: usize,
    /// Total simplices found by global exterior-point conflict scans.
    pub global_conflict_simplices_found_total: usize,
    /// Maximum simplices found by a single global exterior-point conflict scan.
    pub global_conflict_simplices_found_max: usize,
    /// Wall-clock nanoseconds spent in global exterior-point conflict scans.
    pub global_conflict_scan_nanos: u64,
}

impl ConstructionTelemetry {
    /// Returns true when any construction telemetry was recorded.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::diagnostics::ConstructionTelemetry;
    ///
    /// let mut telemetry = ConstructionTelemetry::default();
    /// assert!(!telemetry.has_data());
    ///
    /// telemetry.construction_insert_loop_nanos = 1;
    /// assert!(telemetry.has_data());
    /// ```
    #[must_use]
    pub const fn has_data(&self) -> bool {
        // Public snapshots may carry a single measurement without its call count.
        self.insertion_wall_time_calls > 0
            || self.insertion_wall_time_nanos > 0
            || self.insertion_wall_time_nanos_max > 0
            || self.construction_total_nanos > 0
            || self.construction_preprocessing_nanos > 0
            || self.construction_insert_loop_nanos > 0
            || self.construction_finalize_nanos > 0
            || self.construction_completion_repair_nanos > 0
            || self.construction_orientation_nanos > 0
            || self.construction_topology_validation_nanos > 0
            || self.construction_final_delaunay_validation_nanos > 0
            || self.locate_calls > 0
            || self.locate_walk_steps_total > 0
            || self.locate_walk_steps_max > 0
            || self.locate_hint_uses > 0
            || self.locate_scan_fallbacks > 0
            || self.located_inside > 0
            || self.located_outside > 0
            || self.located_on_boundary > 0
            || self.conflict_region_calls > 0
            || self.conflict_region_simplices_total > 0
            || self.conflict_region_simplices_max > 0
            || self.conflict_region_nanos > 0
            || self.conflict_region_nanos_max > 0
            || self.cavity_insertion_calls > 0
            || self.cavity_insertion_nanos > 0
            || self.cavity_insertion_nanos_max > 0
            || self.hull_extension_calls > 0
            || self.hull_extension_nanos > 0
            || self.hull_extension_nanos_max > 0
            || self.topology_validation_calls > 0
            || self.topology_validation_nanos > 0
            || self.topology_validation_nanos_max > 0
            || self.local_repair_calls > 0
            || self.local_repair_nanos > 0
            || self.local_repair_nanos_max > 0
            || self.local_repair_snapshot_nanos > 0
            || self.local_repair_snapshot_nanos_max > 0
            || self.local_repair_attempt_nanos > 0
            || self.local_repair_attempt_nanos_max > 0
            || self.local_repair_attempt_seed_nanos > 0
            || self.local_repair_attempt_seed_nanos_max > 0
            || self.local_repair_attempt_facet_nanos > 0
            || self.local_repair_attempt_facet_nanos_max > 0
            || self.local_repair_attempt_ridge_nanos > 0
            || self.local_repair_attempt_ridge_nanos_max > 0
            || self.local_repair_attempt_edge_nanos > 0
            || self.local_repair_attempt_edge_nanos_max > 0
            || self.local_repair_attempt_triangle_nanos > 0
            || self.local_repair_attempt_triangle_nanos_max > 0
            || self.local_repair_postcondition_nanos > 0
            || self.local_repair_postcondition_nanos_max > 0
            || self.local_repair_restore_nanos > 0
            || self.local_repair_restore_nanos_max > 0
            || self.local_repair_seed_simplices_total > 0
            || self.local_repair_seed_simplices_max > 0
            || self.local_repair_cadence_triggers > 0
            || self.local_repair_backlog_triggers > 0
            || self.local_repair_items_checked_total > 0
            || self.local_repair_flips_total > 0
            || self.local_repair_flips_max > 0
            || self.local_repair_queue_len_max > 0
            || self.local_repair_no_flip_calls > 0
            || !self.local_repair_slow_samples.is_empty()
            || self.repair_seed_accumulation_calls > 0
            || self.repair_seed_accumulation_nanos > 0
            || self.repair_seed_accumulation_nanos_max > 0
            || self.repair_seed_simplices_added_total > 0
            || self.repair_seed_simplices_added_max > 0
            || self.global_conflict_scans > 0
            || self.global_conflict_simplices_scanned > 0
            || self.global_conflict_simplices_found_total > 0
            || self.global_conflict_simplices_found_max > 0
            || self.global_conflict_scan_nanos > 0
    }

    /// Records the wall-clock duration of one transactional insertion call.
    pub(crate) fn record_insertion_timing(&mut self, elapsed_nanos: u64) {
        self.insertion_wall_time_calls = self.insertion_wall_time_calls.saturating_add(1);
        self.insertion_wall_time_nanos =
            self.insertion_wall_time_nanos.saturating_add(elapsed_nanos);
        self.insertion_wall_time_nanos_max = self.insertion_wall_time_nanos_max.max(elapsed_nanos);
    }

    /// Records the wall-clock duration of the public construction entry point.
    pub(crate) const fn record_total_timing(&mut self, elapsed_nanos: u64) {
        self.construction_total_nanos = self.construction_total_nanos.saturating_add(elapsed_nanos);
    }

    /// Records the wall-clock duration of construction preprocessing.
    pub(crate) const fn record_preprocessing_timing(&mut self, elapsed_nanos: u64) {
        self.construction_preprocessing_nanos = self
            .construction_preprocessing_nanos
            .saturating_add(elapsed_nanos);
    }

    /// Records the wall-clock duration of the bulk insertion loop.
    pub(crate) const fn record_insert_loop_timing(&mut self, elapsed_nanos: u64) {
        self.construction_insert_loop_nanos = self
            .construction_insert_loop_nanos
            .saturating_add(elapsed_nanos);
    }

    /// Records the wall-clock duration of bulk-construction finalization.
    pub(crate) const fn record_finalize_timing(&mut self, elapsed_nanos: u64) {
        self.construction_finalize_nanos = self
            .construction_finalize_nanos
            .saturating_add(elapsed_nanos);
    }

    /// Records the wall-clock duration of seeded completion repair.
    pub(crate) const fn record_completion_repair_timing(&mut self, elapsed_nanos: u64) {
        self.construction_completion_repair_nanos = self
            .construction_completion_repair_nanos
            .saturating_add(elapsed_nanos);
    }

    /// Records the wall-clock duration of orientation canonicalization.
    pub(crate) const fn record_orientation_timing(&mut self, elapsed_nanos: u64) {
        self.construction_orientation_nanos = self
            .construction_orientation_nanos
            .saturating_add(elapsed_nanos);
    }

    /// Records the wall-clock duration of final topology validation.
    pub(crate) const fn record_topology_validation_timing(&mut self, elapsed_nanos: u64) {
        self.construction_topology_validation_nanos = self
            .construction_topology_validation_nanos
            .saturating_add(elapsed_nanos);
    }

    /// Records the wall-clock duration of final global Delaunay validation.
    pub(crate) const fn record_final_delaunay_validation_timing(&mut self, elapsed_nanos: u64) {
        self.construction_final_delaunay_validation_nanos = self
            .construction_final_delaunay_validation_nanos
            .saturating_add(elapsed_nanos);
    }

    /// Records the wall-clock duration of one batch local repair call.
    pub(crate) fn record_local_repair_timing(&mut self, elapsed_nanos: u64) {
        self.local_repair_calls = self.local_repair_calls.saturating_add(1);
        self.local_repair_nanos = self.local_repair_nanos.saturating_add(elapsed_nanos);
        self.local_repair_nanos_max = self.local_repair_nanos_max.max(elapsed_nanos);
    }

    /// Records phase timing for one batch local repair call.
    pub(crate) fn record_local_repair_phase_timing(&mut self, timing: &LocalRepairPhaseTiming) {
        self.local_repair_snapshot_nanos = self
            .local_repair_snapshot_nanos
            .saturating_add(timing.snapshot_nanos);
        self.local_repair_snapshot_nanos_max = self
            .local_repair_snapshot_nanos_max
            .max(timing.snapshot_nanos);
        self.local_repair_attempt_nanos = self
            .local_repair_attempt_nanos
            .saturating_add(timing.attempt_nanos);
        self.local_repair_attempt_nanos_max = self
            .local_repair_attempt_nanos_max
            .max(timing.attempt_nanos);
        self.local_repair_attempt_seed_nanos = self
            .local_repair_attempt_seed_nanos
            .saturating_add(timing.attempt_seed_nanos);
        self.local_repair_attempt_seed_nanos_max = self
            .local_repair_attempt_seed_nanos_max
            .max(timing.attempt_seed_nanos);
        self.local_repair_attempt_facet_nanos = self
            .local_repair_attempt_facet_nanos
            .saturating_add(timing.attempt_facet_nanos);
        self.local_repair_attempt_facet_nanos_max = self
            .local_repair_attempt_facet_nanos_max
            .max(timing.attempt_facet_nanos);
        self.local_repair_attempt_ridge_nanos = self
            .local_repair_attempt_ridge_nanos
            .saturating_add(timing.attempt_ridge_nanos);
        self.local_repair_attempt_ridge_nanos_max = self
            .local_repair_attempt_ridge_nanos_max
            .max(timing.attempt_ridge_nanos);
        self.local_repair_attempt_edge_nanos = self
            .local_repair_attempt_edge_nanos
            .saturating_add(timing.attempt_edge_nanos);
        self.local_repair_attempt_edge_nanos_max = self
            .local_repair_attempt_edge_nanos_max
            .max(timing.attempt_edge_nanos);
        self.local_repair_attempt_triangle_nanos = self
            .local_repair_attempt_triangle_nanos
            .saturating_add(timing.attempt_triangle_nanos);
        self.local_repair_attempt_triangle_nanos_max = self
            .local_repair_attempt_triangle_nanos_max
            .max(timing.attempt_triangle_nanos);
        self.local_repair_postcondition_nanos = self
            .local_repair_postcondition_nanos
            .saturating_add(timing.postcondition_nanos);
        self.local_repair_postcondition_nanos_max = self
            .local_repair_postcondition_nanos_max
            .max(timing.postcondition_nanos);
        self.local_repair_restore_nanos = self
            .local_repair_restore_nanos
            .saturating_add(timing.restore_nanos);
        self.local_repair_restore_nanos_max = self
            .local_repair_restore_nanos_max
            .max(timing.restore_nanos);
    }

    /// Records the repaired local frontier size and why the repair fired.
    pub(crate) fn record_local_repair_frontier(
        &mut self,
        seed_simplices: usize,
        trigger: BatchLocalRepairTrigger,
    ) {
        self.local_repair_seed_simplices_total = self
            .local_repair_seed_simplices_total
            .saturating_add(seed_simplices);
        self.local_repair_seed_simplices_max =
            self.local_repair_seed_simplices_max.max(seed_simplices);
        match trigger {
            BatchLocalRepairTrigger::Cadence => {
                self.local_repair_cadence_triggers =
                    self.local_repair_cadence_triggers.saturating_add(1);
            }
            BatchLocalRepairTrigger::SeedBacklog => {
                self.local_repair_backlog_triggers =
                    self.local_repair_backlog_triggers.saturating_add(1);
            }
        }
    }

    /// Records aggregate work reported by one successful local repair pass.
    pub(crate) fn record_local_repair_work(
        &mut self,
        items_checked: usize,
        flips_performed: usize,
        max_queue_len: usize,
    ) {
        self.local_repair_items_checked_total = self
            .local_repair_items_checked_total
            .saturating_add(items_checked);
        self.local_repair_flips_total = self
            .local_repair_flips_total
            .saturating_add(flips_performed);
        self.local_repair_flips_max = self.local_repair_flips_max.max(flips_performed);
        self.local_repair_queue_len_max = self.local_repair_queue_len_max.max(max_queue_len);
        if flips_performed == 0 {
            self.local_repair_no_flip_calls = self.local_repair_no_flip_calls.saturating_add(1);
        }
    }

    /// Retains one slow local-repair sample if it belongs in the bounded top list.
    pub(crate) fn record_local_repair_sample(&mut self, sample: LocalRepairSample) {
        if self.local_repair_slow_samples.len() < LOCAL_REPAIR_SAMPLE_LIMIT {
            self.local_repair_slow_samples.push(sample);
        } else if let Some((slowest_kept_idx, _)) = self
            .local_repair_slow_samples
            .iter()
            .enumerate()
            .min_by_key(|(_idx, kept)| kept.elapsed_nanos)
            && sample.elapsed_nanos > self.local_repair_slow_samples[slowest_kept_idx].elapsed_nanos
        {
            self.local_repair_slow_samples[slowest_kept_idx] = sample;
        }
        self.local_repair_slow_samples
            .sort_unstable_by_key(|sample| Reverse(sample.elapsed_nanos));
    }

    /// Records one bulk local-repair seed accumulation step.
    pub(crate) fn record_repair_seed_accumulation(
        &mut self,
        elapsed_nanos: u64,
        simplices_added: usize,
    ) {
        self.repair_seed_accumulation_calls = self.repair_seed_accumulation_calls.saturating_add(1);
        self.repair_seed_accumulation_nanos = self
            .repair_seed_accumulation_nanos
            .saturating_add(elapsed_nanos);
        self.repair_seed_accumulation_nanos_max =
            self.repair_seed_accumulation_nanos_max.max(elapsed_nanos);
        self.repair_seed_simplices_added_total = self
            .repair_seed_simplices_added_total
            .saturating_add(simplices_added);
        self.repair_seed_simplices_added_max =
            self.repair_seed_simplices_added_max.max(simplices_added);
    }

    /// Adds one insertion's telemetry into this construction summary.
    pub(crate) fn record_insertion(&mut self, telemetry: &InsertionTelemetry) {
        self.locate_calls = self.locate_calls.saturating_add(telemetry.locate_calls);
        self.locate_walk_steps_total = self
            .locate_walk_steps_total
            .saturating_add(telemetry.locate_walk_steps_total);
        self.locate_walk_steps_max = self
            .locate_walk_steps_max
            .max(telemetry.locate_walk_steps_max);
        self.locate_hint_uses = self
            .locate_hint_uses
            .saturating_add(telemetry.locate_hint_uses);
        self.locate_scan_fallbacks = self
            .locate_scan_fallbacks
            .saturating_add(telemetry.locate_scan_fallbacks);
        self.located_inside = self.located_inside.saturating_add(telemetry.located_inside);
        self.located_outside = self
            .located_outside
            .saturating_add(telemetry.located_outside);
        self.located_on_boundary = self
            .located_on_boundary
            .saturating_add(telemetry.located_on_boundary);

        self.conflict_region_calls = self
            .conflict_region_calls
            .saturating_add(telemetry.conflict_region_calls);
        self.conflict_region_simplices_total = self
            .conflict_region_simplices_total
            .saturating_add(telemetry.conflict_region_simplices_total);
        self.conflict_region_simplices_max = self
            .conflict_region_simplices_max
            .max(telemetry.conflict_region_simplices_max);
        self.conflict_region_nanos = self
            .conflict_region_nanos
            .saturating_add(telemetry.conflict_region_nanos);
        self.conflict_region_nanos_max = self
            .conflict_region_nanos_max
            .max(telemetry.conflict_region_nanos_max);

        self.cavity_insertion_calls = self
            .cavity_insertion_calls
            .saturating_add(telemetry.cavity_insertion_calls);
        self.cavity_insertion_nanos = self
            .cavity_insertion_nanos
            .saturating_add(telemetry.cavity_insertion_nanos);
        self.cavity_insertion_nanos_max = self
            .cavity_insertion_nanos_max
            .max(telemetry.cavity_insertion_nanos_max);

        self.hull_extension_calls = self
            .hull_extension_calls
            .saturating_add(telemetry.hull_extension_calls);
        self.hull_extension_nanos = self
            .hull_extension_nanos
            .saturating_add(telemetry.hull_extension_nanos);
        self.hull_extension_nanos_max = self
            .hull_extension_nanos_max
            .max(telemetry.hull_extension_nanos_max);

        self.topology_validation_calls = self
            .topology_validation_calls
            .saturating_add(telemetry.topology_validation_calls);
        self.topology_validation_nanos = self
            .topology_validation_nanos
            .saturating_add(telemetry.topology_validation_nanos);
        self.topology_validation_nanos_max = self
            .topology_validation_nanos_max
            .max(telemetry.topology_validation_nanos_max);

        self.global_conflict_scans = self
            .global_conflict_scans
            .saturating_add(telemetry.global_conflict_scans);
        self.global_conflict_simplices_scanned = self
            .global_conflict_simplices_scanned
            .saturating_add(telemetry.global_conflict_simplices_scanned);
        self.global_conflict_simplices_found_total = self
            .global_conflict_simplices_found_total
            .saturating_add(telemetry.global_conflict_simplices_found_total);
        self.global_conflict_simplices_found_max = self
            .global_conflict_simplices_found_max
            .max(telemetry.global_conflict_simplices_found_max);
        self.global_conflict_scan_nanos = self
            .global_conflict_scan_nanos
            .saturating_add(telemetry.global_conflict_scan_nanos);
    }

    /// Merges another construction telemetry summary into this one.
    pub(crate) fn merge_from(&mut self, other: &Self) {
        self.insertion_wall_time_nanos = self
            .insertion_wall_time_nanos
            .saturating_add(other.insertion_wall_time_nanos);
        self.insertion_wall_time_calls = self
            .insertion_wall_time_calls
            .saturating_add(other.insertion_wall_time_calls);
        self.insertion_wall_time_nanos_max = self
            .insertion_wall_time_nanos_max
            .max(other.insertion_wall_time_nanos_max);

        self.merge_phase_timings_from(other);

        self.locate_calls = self.locate_calls.saturating_add(other.locate_calls);
        self.locate_walk_steps_total = self
            .locate_walk_steps_total
            .saturating_add(other.locate_walk_steps_total);
        self.locate_walk_steps_max = self.locate_walk_steps_max.max(other.locate_walk_steps_max);
        self.locate_hint_uses = self.locate_hint_uses.saturating_add(other.locate_hint_uses);
        self.locate_scan_fallbacks = self
            .locate_scan_fallbacks
            .saturating_add(other.locate_scan_fallbacks);
        self.located_inside = self.located_inside.saturating_add(other.located_inside);
        self.located_outside = self.located_outside.saturating_add(other.located_outside);
        self.located_on_boundary = self
            .located_on_boundary
            .saturating_add(other.located_on_boundary);

        self.conflict_region_calls = self
            .conflict_region_calls
            .saturating_add(other.conflict_region_calls);
        self.conflict_region_simplices_total = self
            .conflict_region_simplices_total
            .saturating_add(other.conflict_region_simplices_total);
        self.conflict_region_simplices_max = self
            .conflict_region_simplices_max
            .max(other.conflict_region_simplices_max);
        self.conflict_region_nanos = self
            .conflict_region_nanos
            .saturating_add(other.conflict_region_nanos);
        self.conflict_region_nanos_max = self
            .conflict_region_nanos_max
            .max(other.conflict_region_nanos_max);

        self.cavity_insertion_calls = self
            .cavity_insertion_calls
            .saturating_add(other.cavity_insertion_calls);
        self.cavity_insertion_nanos = self
            .cavity_insertion_nanos
            .saturating_add(other.cavity_insertion_nanos);
        self.cavity_insertion_nanos_max = self
            .cavity_insertion_nanos_max
            .max(other.cavity_insertion_nanos_max);

        self.hull_extension_calls = self
            .hull_extension_calls
            .saturating_add(other.hull_extension_calls);
        self.hull_extension_nanos = self
            .hull_extension_nanos
            .saturating_add(other.hull_extension_nanos);
        self.hull_extension_nanos_max = self
            .hull_extension_nanos_max
            .max(other.hull_extension_nanos_max);

        self.topology_validation_calls = self
            .topology_validation_calls
            .saturating_add(other.topology_validation_calls);
        self.topology_validation_nanos = self
            .topology_validation_nanos
            .saturating_add(other.topology_validation_nanos);
        self.topology_validation_nanos_max = self
            .topology_validation_nanos_max
            .max(other.topology_validation_nanos_max);

        self.merge_local_repair_from(other);

        self.merge_repair_seed_accumulation_from(other);

        self.global_conflict_scans = self
            .global_conflict_scans
            .saturating_add(other.global_conflict_scans);
        self.global_conflict_simplices_scanned = self
            .global_conflict_simplices_scanned
            .saturating_add(other.global_conflict_simplices_scanned);
        self.global_conflict_simplices_found_total = self
            .global_conflict_simplices_found_total
            .saturating_add(other.global_conflict_simplices_found_total);
        self.global_conflict_simplices_found_max = self
            .global_conflict_simplices_found_max
            .max(other.global_conflict_simplices_found_max);
        self.global_conflict_scan_nanos = self
            .global_conflict_scan_nanos
            .saturating_add(other.global_conflict_scan_nanos);
    }

    /// Keeps construction-phase merge accounting isolated so aggregate merges stay readable.
    const fn merge_phase_timings_from(&mut self, other: &Self) {
        self.construction_total_nanos = self
            .construction_total_nanos
            .saturating_add(other.construction_total_nanos);
        self.construction_preprocessing_nanos = self
            .construction_preprocessing_nanos
            .saturating_add(other.construction_preprocessing_nanos);
        self.construction_insert_loop_nanos = self
            .construction_insert_loop_nanos
            .saturating_add(other.construction_insert_loop_nanos);
        self.construction_finalize_nanos = self
            .construction_finalize_nanos
            .saturating_add(other.construction_finalize_nanos);
        self.construction_completion_repair_nanos = self
            .construction_completion_repair_nanos
            .saturating_add(other.construction_completion_repair_nanos);
        self.construction_orientation_nanos = self
            .construction_orientation_nanos
            .saturating_add(other.construction_orientation_nanos);
        self.construction_topology_validation_nanos = self
            .construction_topology_validation_nanos
            .saturating_add(other.construction_topology_validation_nanos);
        self.construction_final_delaunay_validation_nanos = self
            .construction_final_delaunay_validation_nanos
            .saturating_add(other.construction_final_delaunay_validation_nanos);
    }

    /// Keeps local-repair merge accounting isolated so the aggregate merge stays readable.
    fn merge_local_repair_from(&mut self, other: &Self) {
        self.local_repair_calls = self
            .local_repair_calls
            .saturating_add(other.local_repair_calls);
        self.local_repair_nanos = self
            .local_repair_nanos
            .saturating_add(other.local_repair_nanos);
        self.local_repair_nanos_max = self
            .local_repair_nanos_max
            .max(other.local_repair_nanos_max);
        self.local_repair_snapshot_nanos = self
            .local_repair_snapshot_nanos
            .saturating_add(other.local_repair_snapshot_nanos);
        self.local_repair_snapshot_nanos_max = self
            .local_repair_snapshot_nanos_max
            .max(other.local_repair_snapshot_nanos_max);
        self.local_repair_attempt_nanos = self
            .local_repair_attempt_nanos
            .saturating_add(other.local_repair_attempt_nanos);
        self.local_repair_attempt_nanos_max = self
            .local_repair_attempt_nanos_max
            .max(other.local_repair_attempt_nanos_max);
        self.local_repair_attempt_seed_nanos = self
            .local_repair_attempt_seed_nanos
            .saturating_add(other.local_repair_attempt_seed_nanos);
        self.local_repair_attempt_seed_nanos_max = self
            .local_repair_attempt_seed_nanos_max
            .max(other.local_repair_attempt_seed_nanos_max);
        self.local_repair_attempt_facet_nanos = self
            .local_repair_attempt_facet_nanos
            .saturating_add(other.local_repair_attempt_facet_nanos);
        self.local_repair_attempt_facet_nanos_max = self
            .local_repair_attempt_facet_nanos_max
            .max(other.local_repair_attempt_facet_nanos_max);
        self.local_repair_attempt_ridge_nanos = self
            .local_repair_attempt_ridge_nanos
            .saturating_add(other.local_repair_attempt_ridge_nanos);
        self.local_repair_attempt_ridge_nanos_max = self
            .local_repair_attempt_ridge_nanos_max
            .max(other.local_repair_attempt_ridge_nanos_max);
        self.local_repair_attempt_edge_nanos = self
            .local_repair_attempt_edge_nanos
            .saturating_add(other.local_repair_attempt_edge_nanos);
        self.local_repair_attempt_edge_nanos_max = self
            .local_repair_attempt_edge_nanos_max
            .max(other.local_repair_attempt_edge_nanos_max);
        self.local_repair_attempt_triangle_nanos = self
            .local_repair_attempt_triangle_nanos
            .saturating_add(other.local_repair_attempt_triangle_nanos);
        self.local_repair_attempt_triangle_nanos_max = self
            .local_repair_attempt_triangle_nanos_max
            .max(other.local_repair_attempt_triangle_nanos_max);
        self.local_repair_postcondition_nanos = self
            .local_repair_postcondition_nanos
            .saturating_add(other.local_repair_postcondition_nanos);
        self.local_repair_postcondition_nanos_max = self
            .local_repair_postcondition_nanos_max
            .max(other.local_repair_postcondition_nanos_max);
        self.local_repair_restore_nanos = self
            .local_repair_restore_nanos
            .saturating_add(other.local_repair_restore_nanos);
        self.local_repair_restore_nanos_max = self
            .local_repair_restore_nanos_max
            .max(other.local_repair_restore_nanos_max);
        self.local_repair_seed_simplices_total = self
            .local_repair_seed_simplices_total
            .saturating_add(other.local_repair_seed_simplices_total);
        self.local_repair_seed_simplices_max = self
            .local_repair_seed_simplices_max
            .max(other.local_repair_seed_simplices_max);
        self.local_repair_cadence_triggers = self
            .local_repair_cadence_triggers
            .saturating_add(other.local_repair_cadence_triggers);
        self.local_repair_backlog_triggers = self
            .local_repair_backlog_triggers
            .saturating_add(other.local_repair_backlog_triggers);
        self.local_repair_items_checked_total = self
            .local_repair_items_checked_total
            .saturating_add(other.local_repair_items_checked_total);
        self.local_repair_flips_total = self
            .local_repair_flips_total
            .saturating_add(other.local_repair_flips_total);
        self.local_repair_flips_max = self
            .local_repair_flips_max
            .max(other.local_repair_flips_max);
        self.local_repair_queue_len_max = self
            .local_repair_queue_len_max
            .max(other.local_repair_queue_len_max);
        self.local_repair_no_flip_calls = self
            .local_repair_no_flip_calls
            .saturating_add(other.local_repair_no_flip_calls);
        for sample in &other.local_repair_slow_samples {
            self.record_local_repair_sample(*sample);
        }
    }

    /// Keeps seed-accumulation merge accounting isolated from the aggregate merge body.
    fn merge_repair_seed_accumulation_from(&mut self, other: &Self) {
        self.repair_seed_accumulation_calls = self
            .repair_seed_accumulation_calls
            .saturating_add(other.repair_seed_accumulation_calls);
        self.repair_seed_accumulation_nanos = self
            .repair_seed_accumulation_nanos
            .saturating_add(other.repair_seed_accumulation_nanos);
        self.repair_seed_accumulation_nanos_max = self
            .repair_seed_accumulation_nanos_max
            .max(other.repair_seed_accumulation_nanos_max);
        self.repair_seed_simplices_added_total = self
            .repair_seed_simplices_added_total
            .saturating_add(other.repair_seed_simplices_added_total);
        self.repair_seed_simplices_added_max = self
            .repair_seed_simplices_added_max
            .max(other.repair_seed_simplices_added_max);
    }
}

// Count actual work in the owning unit test's thread, with no production
// storage or dispatch. Keep the observations separate from caller telemetry.
#[cfg(test)]
#[macro_use]
mod test_support {
    macro_rules! count_diagnostic_work {
        ($counter:ident) => {
            tests::$counter.update(|n| n + 1)
        };
    }
}

#[cfg(not(test))]
macro_rules! count_diagnostic_work {
    ($counter:ident) => {};
}

pub(crate) use count_diagnostic_work;

#[cfg(test)]
mod tests {
    use super::*;
    use std::{panic::catch_unwind, thread::spawn};

    #[test]
    fn telemetry_detects_partial_snapshots() {
        for telemetry in [
            ConstructionTelemetry {
                global_conflict_scan_nanos: 1,
                ..Default::default()
            },
            ConstructionTelemetry {
                locate_walk_steps_max: 2,
                ..Default::default()
            },
            ConstructionTelemetry {
                local_repair_backlog_triggers: 1,
                ..Default::default()
            },
        ] {
            assert!(telemetry.has_data(), "{telemetry:?}");
            let mut merged = ConstructionTelemetry::default();
            merged.merge_from(&telemetry);
            assert!(merged.has_data());
        }
    }

    #[test]
    fn trace_budgets_are_independent_and_restore_after_unwind() {
        let outer = TraceOptions {
            ridge_limit: 2,
            ..TraceOptions::default()
        };
        outer.scope(|| {
            assert!(TraceOptions::claim_ridge_fan());
            assert!(!TraceOptions::claim_ridge_fan());
            assert!(
                catch_unwind(|| TraceOptions::default().scope(|| {
                    assert!(TraceOptions::claim_ridge_fan());
                    panic!("exercise restoration");
                }))
                .is_err()
            );
            assert_eq!(TraceOptions::current().ridge_limit, 2);
            assert!(!TraceOptions::claim_ridge_fan());
            assert!(TraceOptions::claim_cavity_reduction());
            assert!(!TraceOptions::claim_cavity_reduction());
            spawn(|| assert_eq!(TraceOptions::current(), TraceOptions::default()))
                .join()
                .unwrap();
        });
        assert_eq!(TraceOptions::current(), TraceOptions::default());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "single-field telemetry regression covers every aggregate counter"
    )]
    fn test_construction_telemetry_records_all_counters() {
        let mut summary = ConstructionTelemetry::default();
        let telemetry = InsertionTelemetry {
            locate_calls: 2,
            locate_walk_steps_total: 9,
            locate_walk_steps_max: 7,
            locate_hint_uses: 1,
            locate_scan_fallbacks: 1,
            located_inside: 1,
            located_outside: 1,
            conflict_region_calls: 1,
            conflict_region_simplices_total: 4,
            conflict_region_simplices_max: 4,
            conflict_region_nanos: 125_000,
            conflict_region_nanos_max: 125_000,
            cavity_insertion_calls: 1,
            cavity_insertion_nanos: 375_000,
            cavity_insertion_nanos_max: 375_000,
            hull_extension_calls: 1,
            hull_extension_nanos: 500_000,
            hull_extension_nanos_max: 500_000,
            topology_validation_calls: 1,
            topology_validation_nanos: 625_000,
            topology_validation_nanos_max: 625_000,
            global_conflict_scans: 1,
            global_conflict_simplices_scanned: 12,
            global_conflict_simplices_found_total: 3,
            global_conflict_simplices_found_max: 3,
            global_conflict_scan_nanos: 250_000,
            ..InsertionTelemetry::default()
        };

        summary.record_insertion(&telemetry);
        summary.record_insertion_timing(1_000_000);
        summary.record_local_repair_timing(2_000_000);
        summary.record_local_repair_phase_timing(&LocalRepairPhaseTiming {
            snapshot_nanos: 100_000,
            attempt_nanos: 1_250_000,
            attempt_seed_nanos: 10_000,
            attempt_facet_nanos: 750_000,
            attempt_ridge_nanos: 450_000,
            attempt_edge_nanos: 25_000,
            attempt_triangle_nanos: 15_000,
            postcondition_nanos: 500_000,
            restore_nanos: 25_000,
        });
        summary.record_local_repair_frontier(11, BatchLocalRepairTrigger::SeedBacklog);
        summary.record_local_repair_work(123, 5, 17);
        summary.record_local_repair_sample(LocalRepairSample {
            index: 42,
            trigger: BatchLocalRepairTrigger::SeedBacklog,
            seed_simplices: 11,
            elapsed_nanos: 2_000_000,
            items_checked: 123,
            flips_performed: 5,
            max_queue_len: 17,
            facet_nanos: 750_000,
            ridge_nanos: 450_000,
            postcondition_nanos: 500_000,
        });
        summary.record_repair_seed_accumulation(500_000, 7);
        summary.record_total_timing(5_000);
        summary.record_preprocessing_timing(10_000);
        summary.record_insert_loop_timing(20_000);
        summary.record_finalize_timing(30_000);
        summary.record_completion_repair_timing(40_000);
        summary.record_orientation_timing(50_000);
        summary.record_topology_validation_timing(60_000);
        summary.record_final_delaunay_validation_timing(70_000);

        assert!(summary.has_data());
        assert_eq!(summary.insertion_wall_time_calls, 1);
        assert_eq!(summary.insertion_wall_time_nanos, 1_000_000);
        assert_eq!(summary.insertion_wall_time_nanos_max, 1_000_000);
        assert_eq!(summary.construction_total_nanos, 5_000);
        assert_eq!(summary.construction_preprocessing_nanos, 10_000);
        assert_eq!(summary.construction_insert_loop_nanos, 20_000);
        assert_eq!(summary.construction_finalize_nanos, 30_000);
        assert_eq!(summary.construction_completion_repair_nanos, 40_000);
        assert_eq!(summary.construction_orientation_nanos, 50_000);
        assert_eq!(summary.construction_topology_validation_nanos, 60_000);
        assert_eq!(summary.construction_final_delaunay_validation_nanos, 70_000);
        assert_eq!(summary.locate_calls, 2);
        assert_eq!(summary.locate_walk_steps_total, 9);
        assert_eq!(summary.locate_walk_steps_max, 7);
        assert_eq!(summary.locate_hint_uses, 1);
        assert_eq!(summary.locate_scan_fallbacks, 1);
        assert_eq!(summary.located_inside, 1);
        assert_eq!(summary.located_outside, 1);
        assert_eq!(summary.conflict_region_calls, 1);
        assert_eq!(summary.conflict_region_simplices_total, 4);
        assert_eq!(summary.conflict_region_nanos, 125_000);
        assert_eq!(summary.conflict_region_nanos_max, 125_000);
        assert_eq!(summary.cavity_insertion_calls, 1);
        assert_eq!(summary.cavity_insertion_nanos, 375_000);
        assert_eq!(summary.hull_extension_calls, 1);
        assert_eq!(summary.hull_extension_nanos, 500_000);
        assert_eq!(summary.topology_validation_calls, 1);
        assert_eq!(summary.topology_validation_nanos, 625_000);
        assert_eq!(summary.local_repair_calls, 1);
        assert_eq!(summary.local_repair_nanos, 2_000_000);
        assert_eq!(summary.local_repair_snapshot_nanos, 100_000);
        assert_eq!(summary.local_repair_snapshot_nanos_max, 100_000);
        assert_eq!(summary.local_repair_attempt_nanos, 1_250_000);
        assert_eq!(summary.local_repair_attempt_nanos_max, 1_250_000);
        assert_eq!(summary.local_repair_attempt_seed_nanos, 10_000);
        assert_eq!(summary.local_repair_attempt_seed_nanos_max, 10_000);
        assert_eq!(summary.local_repair_attempt_facet_nanos, 750_000);
        assert_eq!(summary.local_repair_attempt_facet_nanos_max, 750_000);
        assert_eq!(summary.local_repair_attempt_ridge_nanos, 450_000);
        assert_eq!(summary.local_repair_attempt_ridge_nanos_max, 450_000);
        assert_eq!(summary.local_repair_attempt_edge_nanos, 25_000);
        assert_eq!(summary.local_repair_attempt_edge_nanos_max, 25_000);
        assert_eq!(summary.local_repair_attempt_triangle_nanos, 15_000);
        assert_eq!(summary.local_repair_attempt_triangle_nanos_max, 15_000);
        assert_eq!(summary.local_repair_postcondition_nanos, 500_000);
        assert_eq!(summary.local_repair_postcondition_nanos_max, 500_000);
        assert_eq!(summary.local_repair_restore_nanos, 25_000);
        assert_eq!(summary.local_repair_restore_nanos_max, 25_000);
        assert_eq!(summary.local_repair_seed_simplices_total, 11);
        assert_eq!(summary.local_repair_seed_simplices_max, 11);
        assert_eq!(summary.local_repair_cadence_triggers, 0);
        assert_eq!(summary.local_repair_backlog_triggers, 1);
        assert_eq!(summary.local_repair_items_checked_total, 123);
        assert_eq!(summary.local_repair_flips_total, 5);
        assert_eq!(summary.local_repair_flips_max, 5);
        assert_eq!(summary.local_repair_queue_len_max, 17);
        assert_eq!(summary.local_repair_no_flip_calls, 0);
        assert_eq!(
            summary.local_repair_slow_samples,
            vec![LocalRepairSample {
                index: 42,
                trigger: BatchLocalRepairTrigger::SeedBacklog,
                seed_simplices: 11,
                elapsed_nanos: 2_000_000,
                items_checked: 123,
                flips_performed: 5,
                max_queue_len: 17,
                facet_nanos: 750_000,
                ridge_nanos: 450_000,
                postcondition_nanos: 500_000,
            }]
        );
        assert_eq!(summary.repair_seed_accumulation_calls, 1);
        assert_eq!(summary.repair_seed_accumulation_nanos, 500_000);
        assert_eq!(summary.repair_seed_simplices_added_total, 7);
        assert_eq!(summary.repair_seed_simplices_added_max, 7);
        assert_eq!(summary.global_conflict_scans, 1);
        assert_eq!(summary.global_conflict_simplices_scanned, 12);
        assert_eq!(summary.global_conflict_simplices_found_total, 3);
        assert_eq!(summary.global_conflict_scan_nanos, 250_000);
    }

    #[test]
    fn test_construction_telemetry_merge_preserves_local_repair_frontiers() {
        let mut left = ConstructionTelemetry::default();
        left.record_local_repair_timing(10);
        left.record_local_repair_phase_timing(&LocalRepairPhaseTiming {
            snapshot_nanos: 1,
            attempt_nanos: 2,
            attempt_seed_nanos: 3,
            attempt_facet_nanos: 4,
            attempt_ridge_nanos: 5,
            attempt_edge_nanos: 6,
            attempt_triangle_nanos: 7,
            postcondition_nanos: 3,
            restore_nanos: 4,
        });
        left.record_local_repair_frontier(5, BatchLocalRepairTrigger::Cadence);
        left.record_local_repair_work(10, 0, 5);
        left.record_local_repair_sample(LocalRepairSample {
            index: 1,
            trigger: BatchLocalRepairTrigger::Cadence,
            seed_simplices: 5,
            elapsed_nanos: 10,
            items_checked: 10,
            flips_performed: 0,
            max_queue_len: 5,
            facet_nanos: 4,
            ridge_nanos: 5,
            postcondition_nanos: 3,
        });
        left.record_insert_loop_timing(100);
        left.record_final_delaunay_validation_timing(200);

        let mut right = ConstructionTelemetry::default();
        right.record_local_repair_timing(30);
        right.record_local_repair_phase_timing(&LocalRepairPhaseTiming {
            snapshot_nanos: 10,
            attempt_nanos: 20,
            attempt_seed_nanos: 30,
            attempt_facet_nanos: 40,
            attempt_ridge_nanos: 50,
            attempt_edge_nanos: 60,
            attempt_triangle_nanos: 70,
            postcondition_nanos: 30,
            restore_nanos: 40,
        });
        right.record_local_repair_frontier(11, BatchLocalRepairTrigger::SeedBacklog);
        right.record_local_repair_work(30, 4, 12);
        right.record_local_repair_sample(LocalRepairSample {
            index: 3,
            trigger: BatchLocalRepairTrigger::SeedBacklog,
            seed_simplices: 11,
            elapsed_nanos: 30,
            items_checked: 30,
            flips_performed: 4,
            max_queue_len: 12,
            facet_nanos: 40,
            ridge_nanos: 50,
            postcondition_nanos: 30,
        });
        right.record_total_timing(200);
        right.record_insert_loop_timing(300);
        right.record_final_delaunay_validation_timing(400);

        left.merge_from(&right);

        assert!(left.has_data());
        assert_eq!(left.construction_total_nanos, 200);
        assert_eq!(left.construction_insert_loop_nanos, 400);
        assert_eq!(left.construction_final_delaunay_validation_nanos, 600);
        assert_eq!(left.local_repair_calls, 2);
        assert_eq!(left.local_repair_nanos, 40);
        assert_eq!(left.local_repair_nanos_max, 30);
        assert_eq!(left.local_repair_snapshot_nanos, 11);
        assert_eq!(left.local_repair_snapshot_nanos_max, 10);
        assert_eq!(left.local_repair_attempt_nanos, 22);
        assert_eq!(left.local_repair_attempt_nanos_max, 20);
        assert_eq!(left.local_repair_attempt_seed_nanos, 33);
        assert_eq!(left.local_repair_attempt_seed_nanos_max, 30);
        assert_eq!(left.local_repair_attempt_facet_nanos, 44);
        assert_eq!(left.local_repair_attempt_facet_nanos_max, 40);
        assert_eq!(left.local_repair_attempt_ridge_nanos, 55);
        assert_eq!(left.local_repair_attempt_ridge_nanos_max, 50);
        assert_eq!(left.local_repair_attempt_edge_nanos, 66);
        assert_eq!(left.local_repair_attempt_edge_nanos_max, 60);
        assert_eq!(left.local_repair_attempt_triangle_nanos, 77);
        assert_eq!(left.local_repair_attempt_triangle_nanos_max, 70);
        assert_eq!(left.local_repair_postcondition_nanos, 33);
        assert_eq!(left.local_repair_postcondition_nanos_max, 30);
        assert_eq!(left.local_repair_restore_nanos, 44);
        assert_eq!(left.local_repair_restore_nanos_max, 40);
        assert_eq!(left.local_repair_seed_simplices_total, 16);
        assert_eq!(left.local_repair_seed_simplices_max, 11);
        assert_eq!(left.local_repair_cadence_triggers, 1);
        assert_eq!(left.local_repair_backlog_triggers, 1);
        assert_eq!(left.local_repair_items_checked_total, 40);
        assert_eq!(left.local_repair_flips_total, 4);
        assert_eq!(left.local_repair_flips_max, 4);
        assert_eq!(left.local_repair_queue_len_max, 12);
        assert_eq!(left.local_repair_no_flip_calls, 1);
        assert_eq!(left.local_repair_slow_samples.len(), 2);
        assert_eq!(left.local_repair_slow_samples[0].elapsed_nanos, 30);
        assert_eq!(left.local_repair_slow_samples[1].elapsed_nanos, 10);
    }
}
