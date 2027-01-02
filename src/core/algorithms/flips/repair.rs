//! Queued flip-based Delaunay verification, repair, and diagnostics.
//!
//! Incremental topological flipping for regular triangulations provides the
//! mathematical basis for this repair strategy \[4]. The implementation adds
//! explicit PL-manifold preconditions, finite work budgets, rollback, and final
//! certification; the theorem does not turn every arbitrary higher-dimensional
//! local flip schedule into an unconditional convergence guarantee. See
//! `REFERENCES.md` for the numbered bibliography.

#![forbid(unsafe_code)]

use super::repair_queue::{RepairProgress, log_facet_skip};
use super::{
    AllFacetsIter, BistellarFlipKind, DelaunayRepairError, DelaunayRepairPostconditionFailure,
    DelaunayRepairVerificationContext, Duration, EdgeKey, FacetHandle, FastHashMap, FastHashSet,
    FlipContext, FlipDirection, FlipError, FlipSignature, GlobalTopology,
    GlobalTopologyModelAdapter, Instant, Kernel, LastAppliedFlip, MAX_REPEAT_SIGNATURE,
    RepairAttemptConfig, RepairDiagnostics, RepairQueueOrder, RepairQueues, RidgeHandle,
    RobustKernel, SimplexKey, SimplexKeyBuffer, Tds, TdsRollbackTransaction, TdsRollbackWindow,
    TopologicalOperation, TopologyGuarantee, TriangleHandle, VecDeque, VertexKey,
    apply_delaunay_flip_k2, build_k2_flip_context, build_k2_flip_context_from_edge,
    build_k3_flip_context, debug_postcondition_facet_context, debug_ridge_context,
    default_max_flips, delaunay_violation_k2_for_facet, delaunay_violation_k3_for_ridge,
    emit_repair_debug_summary, enqueue_facet, enqueue_simplex_facets, flip_signature,
    flip_would_create_degenerate_simplex, is_delaunay_violation_k2, is_delaunay_violation_k3,
    k2_flip_would_create_degenerate_simplex, non_convergent_error, pop_queue,
    preparation::build_k3_flip_context_from_triangle_key, removed_simplex_frame,
    repair_flip_is_unavailable, ridge_vertices_from_simplex, run_next_edge_repair_step,
    run_next_facet_repair_step, run_next_ridge_repair_step, run_next_triangle_repair_step,
    seed_repair_queues, validate_delaunay_flip_dynamic,
};

#[cfg(feature = "count-calls")]
use crate::call_counts::Operation;
use crate::core::operations::duration_nanos_saturating;
use crate::core::util::facet_keys::simplex_face_key;
use crate::diagnostics::{count_diagnostic_work, deferred_debug};

/// Run a single flip-repair attempt using k=2 (and k=3 in 3D+).
pub(super) fn attempt_k2_k3_repair<K, U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    global_topology: GlobalTopology<D>,
    config: &RepairAttemptConfig,
) -> Result<RepairAttemptOutcome, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    attempt_k2_k3_repair_timed(tds, kernel, seed_simplices, global_topology, config, None)
}

/// Run a single flip-repair attempt while reporting queue-family timings.
pub(super) fn attempt_k2_k3_repair_timed<K, U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    global_topology: GlobalTopology<D>,
    config: &RepairAttemptConfig,
    mut timing: Option<&mut LocalRepairPhaseTiming>,
) -> Result<RepairAttemptOutcome, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    if D < 2 {
        return Err(FlipError::UnsupportedDimension { dimension: D }.into());
    }
    let topology_model = global_topology.model();
    if D == 2 {
        return attempt_k2_repair(tds, kernel, seed_simplices, &topology_model, config, timing);
    }

    let max_flips = config
        .max_flips_override
        .unwrap_or_else(|| default_max_flips::<D>(tds.number_of_simplices()));

    let mut progress = RepairProgress::default();
    let mut queues = RepairQueues::default();
    let seed_timer = PhaseTimer::start(
        timing.as_deref_mut(),
        LocalRepairPhaseTiming::record_attempt_seed,
    );
    let used_full_reseed =
        seed_repair_queues(tds, seed_simplices, &mut queues, &mut progress.stats)?;
    drop(seed_timer);
    let mut prefer_secondary = false;

    macro_rules! timed_step {
        ($recorder:ident, $step:ident) => {{
            let _timer =
                PhaseTimer::start(timing.as_deref_mut(), LocalRepairPhaseTiming::$recorder);
            $step(
                tds,
                kernel,
                &topology_model,
                &mut queues,
                &mut progress,
                max_flips,
                config,
            )?
        }};
    }
    macro_rules! try_secondary {
        () => {
            timed_step!(record_attempt_ridge, run_next_ridge_repair_step)
                || timed_step!(record_attempt_edge, run_next_edge_repair_step)
                || timed_step!(record_attempt_triangle, run_next_triangle_repair_step)
        };
    }

    while queues.has_work() {
        if prefer_secondary && try_secondary!() {
            prefer_secondary = false;
            continue;
        }
        if timed_step!(record_attempt_facet, run_next_facet_repair_step) {
            prefer_secondary = true;
            continue;
        }
        if try_secondary!() {
            prefer_secondary = false;
        }
    }
    Ok(complete_attempt(
        progress.stats,
        &progress.diagnostics,
        config,
        max_flips,
        progress.last_applied_flip,
        progress.touched_simplices,
        used_full_reseed,
    ))
}

/// Both repair schedules publish the same per-attempt diagnostics.
fn complete_attempt(
    stats: DelaunayRepairStats,
    diagnostics: &RepairDiagnostics,
    config: &RepairAttemptConfig,
    max_flips: usize,
    last_applied_flip: Option<LastAppliedFlip>,
    touched_simplices: SimplexKeyBuffer,
    used_full_reseed: bool,
) -> RepairAttemptOutcome {
    #[cfg(feature = "count-calls")]
    Operation::RepairTrace.record(None);
    tracing::trace!(
        target: "delaunay::repair",
        attempt = config.attempt,
        checked = stats.facets_checked,
        flips = stats.flips_performed,
        max_queue = stats.max_queue_len,
        ambiguous = diagnostics.ambiguous_predicates,
        predicate_failures = diagnostics.predicate_failures,
        cycles = diagnostics.cycle_detections,
        "repair attempt finished"
    );
    emit_repair_debug_summary("attempt_done", &stats, diagnostics, config, max_flips);
    RepairAttemptOutcome {
        postcondition_required: repair_postcondition_required(&stats, diagnostics),
        ridge_debug_emitted: diagnostics.ridge_debug_emitted,
        stats,
        last_applied_flip,
        touched_simplices,
        used_full_reseed,
    }
}

/// Detect repeated flip signatures and abort on cycles.
#[derive(Debug, Clone, Copy)]
pub(super) struct FlipCycleContext<'a> {
    signature: FlipSignature,
    kind: BistellarFlipKind,
    direction: FlipDirection,
    removed_face_vertices: &'a [VertexKey],
    inserted_face_vertices: &'a [VertexKey],
}

impl<'a> FlipCycleContext<'a> {
    /// Bundles the flip data needed for diagnostics without cloning vertex
    /// buffers on every repair step.
    pub(super) fn from_validated_flip(
        kind: BistellarFlipKind,
        direction: FlipDirection,
        removed_face_vertices: &'a [VertexKey],
        inserted_face_vertices: &'a [VertexKey],
    ) -> Self {
        Self {
            signature: flip_signature(
                kind,
                direction,
                removed_face_vertices,
                inserted_face_vertices,
            ),
            kind,
            direction,
            removed_face_vertices,
            inserted_face_vertices,
        }
    }
}

/// Check cycles and the flip budget before mutation. Record the returned
/// signature only after the move succeeds.
pub(super) fn check_flip_cycle<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    context: FlipCycleContext<'_>,
    diagnostics: &mut RepairDiagnostics,
    stats: &DelaunayRepairStats,
    max_flips: usize,
    config: &RepairAttemptConfig,
) -> Result<FlipSignature, DelaunayRepairError> {
    let repeats = diagnostics
        .flip_signature_counts
        .get(&context.signature)
        .copied()
        .unwrap_or(0);
    if repeats >= MAX_REPEAT_SIGNATURE {
        #[cfg(feature = "count-calls")]
        Operation::RepairTrace.record(None);
        // Each validated face is bounded by the flip's dimension.
        let coordinates = |keys: &[VertexKey]| {
            count_diagnostic_work!(CYCLE_COLLECTIONS);
            keys.iter()
                .map(|&key| (key, tds.vertex(key).map(|vertex| *vertex.point())))
                .collect::<Vec<_>>()
        };
        tracing::trace!(
            target: "delaunay::repair",
            signature = %context.signature,
            repeats,
            flips = stats.flips_performed,
            max_flips,
            attempt = config.attempt,
            order = ?config.queue_order,
            k = context.kind.k(),
            direction = ?context.direction,
            removed_face = ?deferred_debug(|| coordinates(context.removed_face_vertices)),
            inserted_face = ?deferred_debug(|| coordinates(context.inserted_face_vertices)),
            "cycle abort"
        );
        diagnostics.record_cycle_abort(context.signature);
        return Err(non_convergent_error(max_flips, stats, diagnostics, config));
    }
    if stats.flips_performed >= max_flips {
        return Err(non_convergent_error(max_flips, stats, diagnostics, config));
    }
    Ok(context.signature)
}

/// Resolve a possibly stale facet handle by matching its stable facet key.
///
/// Slot swaps can invalidate the original facet index while preserving the facet
/// vertex set (and therefore its hash key). This helper checks the original
/// index first, then scans the owning simplex to recover the correct index for `key`.
pub(super) fn resolve_facet_handle_for_key<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    handle: FacetHandle,
    key: u64,
) -> Option<FacetHandle> {
    let simplex_key = handle.simplex_key();
    let simplex = tds.simplex(simplex_key)?;

    let facet_index = usize::from(handle.facet_index());
    if facet_index < simplex.number_of_vertices()
        && tds
            .facet_key_for_simplex_facet(simplex_key, facet_index)
            .ok()
            == Some(key)
    {
        return Some(handle);
    }

    for candidate_idx in 0..simplex.number_of_vertices() {
        if tds
            .facet_key_for_simplex_facet(simplex_key, candidate_idx)
            .ok()
            == Some(key)
        {
            let facet_index = u8::try_from(candidate_idx).ok()?;
            return Some(FacetHandle::from_validated(simplex_key, facet_index));
        }
    }

    None
}

/// Resolve a possibly stale ridge handle by matching its stable ridge key.
///
/// Slot swaps can invalidate the original omit-index pair while preserving the
/// ridge vertex set (and therefore its hash key). This helper checks the original
/// pair first, then scans the owning simplex for the pair matching `key`.
pub(super) fn resolve_ridge_handle_for_key<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    handle: RidgeHandle,
    key: u64,
) -> Option<RidgeHandle> {
    if D < 3 {
        return None;
    }

    let simplex_key = handle.simplex_key();
    let simplex = tds.simplex(simplex_key)?;
    let vertex_count = simplex.number_of_vertices();

    let omit_a = usize::from(handle.omit_a());
    let omit_b = usize::from(handle.omit_b());
    if omit_a < vertex_count && omit_b < vertex_count && omit_a != omit_b {
        let ridge_vertices = ridge_vertices_from_simplex(simplex, omit_a, omit_b);
        if ridge_vertices.len() == D - 1
            && simplex_face_key(
                simplex,
                (0..vertex_count).filter(|&i| i != omit_a && i != omit_b),
            ) == key
        {
            return Some(handle);
        }
    }

    for i in 0..vertex_count {
        for j in (i + 1)..vertex_count {
            let ridge_vertices = ridge_vertices_from_simplex(simplex, i, j);
            if ridge_vertices.len() != D - 1 {
                continue;
            }
            if simplex_face_key(
                simplex,
                (0..vertex_count).filter(|&slot| slot != i && slot != j),
            ) == key
            {
                let omit_a = u8::try_from(i).ok()?;
                let omit_b = u8::try_from(j).ok()?;
                return Some(RidgeHandle::from_validated(simplex_key, omit_a, omit_b));
            }
        }
    }

    None
}
/// Statistics for flip-based Delaunay repair.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::repair::DelaunayRepairStats;
///
/// let stats = DelaunayRepairStats::default();
/// assert_eq!(stats.flips_performed, 0);
/// ```
#[derive(Debug, Clone, Default)]
pub struct DelaunayRepairStats {
    /// Number of queued items checked (facets, ridges, edges, triangles).
    pub facets_checked: usize,
    /// Number of flips performed.
    pub flips_performed: usize,
    /// Maximum queue length observed.
    pub max_queue_len: usize,
}

/// Wall-clock phase timing for one batch-local repair pass.
#[expect(
    clippy::struct_field_names,
    reason = "phase timing telemetry keeps units explicit on every exported field"
)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LocalRepairPhaseTiming {
    /// Nanoseconds spent opening the touched-record rollback journal.
    pub(crate) snapshot_nanos: u64,
    /// Nanoseconds spent applying flip-repair attempts.
    pub(crate) attempt_nanos: u64,
    /// Nanoseconds spent seeding repair attempt queues.
    pub(crate) attempt_seed_nanos: u64,
    /// Nanoseconds spent processing k=2 facet queue items.
    pub(crate) attempt_facet_nanos: u64,
    /// Nanoseconds spent processing k=3 ridge queue items.
    pub(crate) attempt_ridge_nanos: u64,
    /// Nanoseconds spent processing inverse k=2 edge queue items.
    pub(crate) attempt_edge_nanos: u64,
    /// Nanoseconds spent processing inverse k=3 triangle queue items.
    pub(crate) attempt_triangle_nanos: u64,
    /// Nanoseconds spent replaying postcondition predicates.
    pub(crate) postcondition_nanos: u64,
    /// Nanoseconds spent restoring the TDS from its touched-record journal.
    pub(crate) restore_nanos: u64,
}

impl LocalRepairPhaseTiming {
    /// Adds rollback-journal setup time so it stays separate from repair work.
    fn record_snapshot(&mut self, elapsed: Duration) {
        self.snapshot_nanos = self
            .snapshot_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }

    /// Adds total flip-attempt time across queue seeding and queue processing.
    fn record_attempt(&mut self, elapsed: Duration) {
        self.attempt_nanos = self
            .attempt_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }

    /// Adds time spent building the queue for one repair attempt.
    fn record_attempt_seed(&mut self, elapsed: Duration) {
        self.attempt_seed_nanos = self
            .attempt_seed_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }

    /// Adds time spent processing k=2 facet queue items.
    fn record_attempt_facet(&mut self, elapsed: Duration) {
        self.attempt_facet_nanos = self
            .attempt_facet_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }

    /// Adds time spent processing k=3 ridge queue items.
    fn record_attempt_ridge(&mut self, elapsed: Duration) {
        self.attempt_ridge_nanos = self
            .attempt_ridge_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }

    /// Adds time spent processing inverse k=2 edge queue items.
    fn record_attempt_edge(&mut self, elapsed: Duration) {
        self.attempt_edge_nanos = self
            .attempt_edge_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }

    /// Adds time spent processing inverse k=3 triangle queue items.
    fn record_attempt_triangle(&mut self, elapsed: Duration) {
        self.attempt_triangle_nanos = self
            .attempt_triangle_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }

    /// Adds time spent replaying local Delaunay postconditions after repair attempts.
    fn record_postcondition(&mut self, elapsed: Duration) {
        self.postcondition_nanos = self
            .postcondition_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }

    /// Adds time spent restoring the saved TDS after a failed repair attempt.
    fn record_restore(&mut self, elapsed: Duration) {
        self.restore_nanos = self
            .restore_nanos
            .saturating_add(duration_nanos_saturating(elapsed));
    }
}

/// Time only requested phases, including steps that return early.
struct PhaseTimer<'a> {
    timing: &'a mut LocalRepairPhaseTiming,
    record: fn(&mut LocalRepairPhaseTiming, Duration),
    started: Instant,
}

impl<'a> PhaseTimer<'a> {
    /// Branch before touching the clock, including inside the queue loops.
    fn start(
        timing: Option<&'a mut LocalRepairPhaseTiming>,
        record: fn(&mut LocalRepairPhaseTiming, Duration),
    ) -> Option<Self> {
        let timing = timing?;
        count_diagnostic_work!(PHASE_STARTS);
        Some(Self {
            timing,
            record,
            started: Instant::now(),
        })
    }
}

impl Drop for PhaseTimer<'_> {
    fn drop(&mut self) {
        (self.record)(self.timing, self.started.elapsed());
    }
}

/// Crate-private repair result with the validation frontier for callers that
/// need post-repair topology checks without scanning the whole TDS.
#[derive(Debug, Clone)]
pub(crate) struct DelaunayRepairRun {
    /// Public aggregate repair statistics.
    pub stats: DelaunayRepairStats,
    /// Simplices to validate after the final repair attempt.
    ///
    /// This records the simplices created by successful flips, regardless of
    /// whether the repair queues were seeded locally or from the full TDS.  The
    /// queue frontier controls Delaunay postcondition replay; ridge-link
    /// topology validation only needs the simplices whose incidence changed.
    pub touched_simplices: SimplexKeyBuffer,
    /// Whether the final attempt used full-TDS queue seeding.
    pub used_full_reseed: bool,
}

/// Carries both aggregate attempt stats and the final flip context so
/// postcondition diagnostics can relate the first unresolved local violation to
/// the last repair move that modified the TDS.
#[derive(Debug)]
pub(crate) struct RepairAttemptOutcome {
    pub(super) postcondition_required: bool,
    ridge_debug_emitted: usize,
    pub(super) stats: DelaunayRepairStats,
    pub(super) last_applied_flip: Option<LastAppliedFlip>,
    pub(super) touched_simplices: SimplexKeyBuffer,
    pub(super) used_full_reseed: bool,
}

/// Verification gets fresh algorithm state but shares the attempt's snapshot budget.
fn postcondition_diagnostics(attempt: Option<&RepairAttemptOutcome>) -> RepairDiagnostics {
    RepairDiagnostics {
        ridge_debug_emitted: attempt.map_or(0, |attempt| attempt.ridge_debug_emitted),
        ..RepairDiagnostics::default()
    }
}

/// Determines whether repair changed or observed enough local state to require postcondition replay.
pub(super) const fn repair_postcondition_required(
    stats: &DelaunayRepairStats,
    diagnostics: &RepairDiagnostics,
) -> bool {
    stats.flips_performed > 0 || diagnostics.saw_applicable_repair_site
}

/// Adds newly-created simplices to the repair mutation frontier without duplicates.
pub(super) fn record_touched_simplices(
    touched_simplices: &mut SimplexKeyBuffer,
    touched_simplex_set: &mut FastHashSet<SimplexKey>,
    new_simplices: &[SimplexKey],
) {
    for &simplex_key in new_simplices {
        if touched_simplex_set.insert(simplex_key) {
            touched_simplices.push(simplex_key);
        }
    }
}

/// Builds the local postcondition frontier from the caller's seed simplices plus
/// simplices created by successful flips.
pub(super) fn local_postcondition_frontier(
    seed_simplices: &[SimplexKey],
    touched_simplices: &[SimplexKey],
) -> SimplexKeyBuffer {
    let mut frontier = SimplexKeyBuffer::new();
    let mut seen = FastHashSet::<SimplexKey>::default();
    for &simplex_key in seed_simplices.iter().chain(touched_simplices) {
        if seen.insert(simplex_key) {
            frontier.push(simplex_key);
        }
    }
    frontier
}

/// Converts an attempt outcome into the crate-private repair run result.
pub(super) fn repair_run_from_attempt(outcome: RepairAttemptOutcome) -> DelaunayRepairRun {
    let RepairAttemptOutcome {
        stats,
        touched_simplices,
        used_full_reseed,
        ..
    } = outcome;

    DelaunayRepairRun {
        stats,
        touched_simplices,
        used_full_reseed,
    }
}
/// Repair Delaunay violations using a k=2 flip queue.
///
/// # Errors
///
/// Returns a [`DelaunayRepairError`] if the repair fails to converge or an underlying
/// flip operation encounters an unrecoverable error.
#[expect(
    clippy::too_many_lines,
    reason = "Repair loop contains inline tracing and queue handling for diagnostics"
)]
pub(super) fn attempt_k2_repair<K, U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    topology_model: &GlobalTopologyModelAdapter<D>,
    config: &RepairAttemptConfig,
    mut timing: Option<&mut LocalRepairPhaseTiming>,
) -> Result<RepairAttemptOutcome, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    if D < 2 {
        return Err(FlipError::UnsupportedDimension { dimension: D }.into());
    }

    let max_flips = config
        .max_flips_override
        .unwrap_or_else(|| default_max_flips::<D>(tds.number_of_simplices()));

    let mut stats = DelaunayRepairStats::default();
    let mut diagnostics = RepairDiagnostics::default();
    let mut queue: VecDeque<(FacetHandle, u64)> = VecDeque::new();
    let mut queued: FastHashSet<u64> = FastHashSet::default();
    let mut facet_handles: FastHashMap<u64, FacetHandle> = FastHashMap::default();
    let mut last_applied_flip: Option<LastAppliedFlip> = None;
    let mut touched_simplices = SimplexKeyBuffer::new();
    let mut touched_simplex_set = FastHashSet::<SimplexKey>::default();
    let seed_timer = PhaseTimer::start(
        timing.as_deref_mut(),
        LocalRepairPhaseTiming::record_attempt_seed,
    );
    let used_full_reseed = seed_simplices.is_none();
    if let Some(seeds) = seed_simplices {
        for &simplex_key in seeds {
            enqueue_simplex_facets(
                tds,
                simplex_key,
                &mut queue,
                &mut queued,
                &mut facet_handles,
                &mut stats,
            )?;
        }
    } else {
        for facet in AllFacetsIter::try_new(tds)? {
            let facet = facet?;
            let handle = FacetHandle::from_validated(facet.simplex_key(), facet.facet_index());
            enqueue_facet(
                tds,
                handle,
                &mut queue,
                &mut queued,
                &mut facet_handles,
                &mut stats,
            );
        }
    }
    drop(seed_timer);
    #[cfg(feature = "count-calls")]
    Operation::RepairTrace.record(None);
    tracing::trace!(
        target: "delaunay::repair",
        attempt = config.attempt,
        order = ?config.queue_order,
        simplices = tds.number_of_simplices(),
        max_flips,
        seeds = seed_simplices.map_or(0, <[SimplexKey]>::len),
        facet = queue.len(),
        "seeded repair queues"
    );

    while let Some((facet, key)) = pop_queue(&mut queue, config.queue_order) {
        let _timer = PhaseTimer::start(
            timing.as_deref_mut(),
            LocalRepairPhaseTiming::record_attempt_facet,
        );
        queued.remove(&key);
        let facet = facet_handles.remove(&key).unwrap_or(facet);
        let Some(facet) = resolve_facet_handle_for_key(tds, facet, key) else {
            continue;
        };
        stats.facets_checked += 1;

        let context = match build_k2_flip_context(tds, facet) {
            Ok(ctx) => ctx,
            Err(
                FlipError::BoundaryFacet { .. }
                | FlipError::MissingSimplex { .. }
                | FlipError::MissingNeighbor { .. }
                | FlipError::InvalidFacetAdjacency { .. }
                | FlipError::InvalidFacetIndex { .. },
            ) => {
                continue;
            }
            Err(e) => return Err(e.into()),
        };

        let violates = match is_delaunay_violation_k2(
            tds,
            kernel,
            topology_model,
            &context,
            config,
            &mut diagnostics,
        ) {
            Ok(violates) => violates,
            Err(FlipError::PredicateFailure { .. }) => {
                continue;
            }
            Err(e) => return Err(e.into()),
        };

        if !violates {
            continue;
        }
        diagnostics.record_applicable_repair_site();

        let kind = BistellarFlipKind::from_validated(2, D);
        let signature = check_flip_cycle(
            tds,
            FlipCycleContext::from_validated_flip(
                kind,
                context.direction,
                &context.removed_face_vertices,
                &context.inserted_face_vertices,
            ),
            &mut diagnostics,
            &stats,
            max_flips,
            config,
        )?;

        let applied = match apply_delaunay_flip_k2(topology_model, tds, &context) {
            Ok(applied) => applied,
            Err(err) if repair_flip_is_unavailable(&err) => {
                log_facet_skip(facet, &context, &err);
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        stats.flips_performed += 1;
        diagnostics.record_flip_signature(signature);
        last_applied_flip = Some(LastAppliedFlip::from_applied_flip(&applied));
        let info = applied.info;
        record_touched_simplices(
            &mut touched_simplices,
            &mut touched_simplex_set,
            &info.new_simplices,
        );

        for &simplex_key in &info.new_simplices {
            enqueue_simplex_facets(
                tds,
                simplex_key,
                &mut queue,
                &mut queued,
                &mut facet_handles,
                &mut stats,
            )?;
        }
    }
    Ok(complete_attempt(
        stats,
        &diagnostics,
        config,
        max_flips,
        last_applied_flip,
        touched_simplices,
        used_full_reseed,
    ))
}

/// Repair Delaunay violations using k=2 queues, k=3 queues in 3D,
/// and inverse edge/triangle queues in higher dimensions.
///
/// # Errors
///
/// Returns a [`DelaunayRepairError`] if the repair fails to converge or an underlying
/// flip operation encounters an unrecoverable error.
pub(crate) fn repair_delaunay_with_flips_k2_k3<K, U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    topology: TopologyGuarantee,
    global_topology: GlobalTopology<D>,
    max_flips_override: Option<usize>,
) -> Result<DelaunayRepairStats, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    run_k2_k3_repair(
        tds,
        kernel,
        seed_simplices,
        topology,
        global_topology,
        max_flips_override,
    )
    .map(|run| run.stats)
}

pub(super) fn run_full_reseed_retry<K, U, V, W, const D: usize>(
    transaction: &mut W,
    kernel: &K,
    global_topology: GlobalTopology<D>,
    config: &RepairAttemptConfig,
) -> Result<DelaunayRepairRun, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
    W: TdsRollbackWindow<U, V, D>,
{
    transaction.restore_rollback_tds();
    let retry_seed_simplices = None;
    let topology_model = global_topology.model();
    let attempt_result = if D == 2 {
        attempt_k2_repair(
            transaction.rollback_tds_mut(),
            kernel,
            retry_seed_simplices,
            &topology_model,
            config,
            None,
        )
    } else {
        attempt_k2_k3_repair(
            transaction.rollback_tds_mut(),
            kernel,
            retry_seed_simplices,
            global_topology,
            config,
        )
    };

    let outcome = attempt_result?;
    verify_repair_postcondition_with_topology(
        transaction.rollback_tds_mut(),
        kernel,
        retry_seed_simplices,
        global_topology,
        PostconditionMode::Strict,
        Some(&outcome),
        ConnectivityPostcondition::Check,
    )?;
    Ok(repair_run_from_attempt(outcome))
}

/// Repair Delaunay violations and return the final validation frontier.
///
/// # Errors
///
/// Returns a [`DelaunayRepairError`] if the repair fails to converge or an underlying
/// flip operation encounters an unrecoverable error.
pub(crate) fn run_k2_k3_repair<K, U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    topology: TopologyGuarantee,
    global_topology: GlobalTopology<D>,
    max_flips_override: Option<usize>,
) -> Result<DelaunayRepairRun, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    let mut transaction = TdsRollbackTransaction::begin(tds);
    match run_k2_k3_repair_in_transaction(
        &mut transaction,
        kernel,
        seed_simplices,
        topology,
        global_topology,
        max_flips_override,
    ) {
        Ok(run) => {
            transaction.commit();
            Ok(run)
        }
        Err(error) => {
            transaction.rollback();
            Err(error)
        }
    }
}

/// Runs Delaunay repair inside a rollback window owned by the caller.
///
/// This lets a higher proof transition retain the same snapshot through
/// orientation normalization and final Level 5 certification. The caller must
/// commit on complete success or roll back before publishing any failure.
pub(crate) fn run_k2_k3_repair_in_transaction<K, U, V, W, const D: usize>(
    transaction: &mut W,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    topology: TopologyGuarantee,
    global_topology: GlobalTopology<D>,
    max_flips_override: Option<usize>,
) -> Result<DelaunayRepairRun, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
    W: TdsRollbackWindow<U, V, D>,
{
    if D < 2 {
        return Err(FlipError::UnsupportedDimension { dimension: D }.into());
    }

    let operation = TopologicalOperation::FacetFlip;
    if !operation.is_admissible_under(topology) {
        return Err(DelaunayRepairError::InvalidTopology {
            required: operation.required_topology(),
            found: topology,
            message: "flip-based Delaunay repair requires admissible topology",
        });
    }

    // Two-attempt strategy: FIFO then LIFO queue ordering.
    // Predicate correctness depends on the caller supplying a kernel with
    // exact predicates (e.g. `AdaptiveKernel` or `RobustKernel`);
    // the retry exists only to escape queue-order-dependent flip cycles.
    let attempt1 = RepairAttemptConfig {
        attempt: 1,
        queue_order: RepairQueueOrder::Fifo,
        max_flips_override,
    };

    let topology_model = global_topology.model();

    let attempt1_result = if D == 2 {
        attempt_k2_repair(
            transaction.rollback_tds_mut(),
            kernel,
            seed_simplices,
            &topology_model,
            &attempt1,
            None,
        )
    } else {
        attempt_k2_k3_repair(
            transaction.rollback_tds_mut(),
            kernel,
            seed_simplices,
            global_topology,
            &attempt1,
        )
    };

    complete_first_repair_attempt(
        transaction,
        kernel,
        seed_simplices,
        global_topology,
        max_flips_override,
        attempt1_result,
    )
}

/// Verifies the first attempt or restores the rollback window for a LIFO retry.
///
/// The caller has already checked dimension and topology admissibility. Both
/// attempts share the original rollback window and the same flip budget.
pub(crate) fn complete_first_repair_attempt<K, U, V, W, const D: usize>(
    transaction: &mut W,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    global_topology: GlobalTopology<D>,
    max_flips_override: Option<usize>,
    first_attempt: Result<RepairAttemptOutcome, DelaunayRepairError>,
) -> Result<DelaunayRepairRun, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
    W: TdsRollbackWindow<U, V, D>,
{
    match first_attempt {
        Ok(outcome) => {
            if verify_repair_postcondition_with_topology(
                transaction.rollback_tds_mut(),
                kernel,
                seed_simplices,
                global_topology,
                PostconditionMode::Strict,
                Some(&outcome),
                ConnectivityPostcondition::Check,
            )
            .is_ok()
            {
                let run = repair_run_from_attempt(outcome);
                return Ok(run);
            }
            #[cfg(feature = "count-calls")]
            Operation::RepairTrace.record(None);
            tracing::trace!(
                target: "delaunay::repair",
                "attempt 1 postcondition failed; retrying with LIFO + full reseed"
            );
        }
        Err(DelaunayRepairError::NonConvergent { .. }) => {
            #[cfg(feature = "count-calls")]
            Operation::RepairTrace.record(None);
            tracing::trace!(
                target: "delaunay::repair",
                "attempt 1 non-convergent; retrying with LIFO + full reseed"
            );
        }
        Err(err) => {
            return Err(err);
        }
    }

    // Retry with LIFO + full reseed.
    let attempt2 = RepairAttemptConfig {
        attempt: 2,
        queue_order: RepairQueueOrder::Lifo,
        max_flips_override,
    };
    run_full_reseed_retry(transaction, kernel, global_topology, &attempt2)
}

/// Run a seeded, bounded Delaunay repair capped to a specific set of simplices.
///
/// Unlike [`repair_delaunay_with_flips_k2_k3`], this function normally reseeds from the
/// provided `seed_simplices` rather than `None` / all simplices. This keeps the queue size
/// bounded to `O(seed_simplices × queues_per_simplex)` regardless of the total triangulation size,
/// which is critical for D≥4 where a full-triangulation seed would generate O(simplices×30)
/// items (prohibitively expensive with robust predicates). An explicit empty seed slice
/// is a bounded no-op seed set; callers that want a whole-TDS repair pass `None`.
///
/// Two attempts are made with alternating queue orders (FIFO → LIFO) to escape
/// flip cycles — the same strategy as [`repair_delaunay_with_flips_k2_k3`], but without the
/// `None`-reseed fallback. A touched-record TDS journal is opened so that a failed
/// attempt does not leave the triangulation partially modified.
///
/// It is designed for per-insertion bulk construction and for the final bounded pass in
/// `finalize_bulk_construction`.  On non-convergence after both attempts the caller
/// should soft-fail and record the seed simplices for a subsequent repair pass, or let
/// `build_with_shuffled_retries` try a different vertex ordering.
///
/// `max_flips` is the per-attempt flip budget; use a seed-proportional value, e.g.
/// `(seed_simplices.len() * (D + 1) * 8).max(64)` for D ≥ 4.
///
/// # Errors
///
/// Returns [`DelaunayRepairError::NonConvergent`] if both attempts fail to converge.
/// Other errors (topology violations, predicate failures) are forwarded as-is.
pub(crate) fn repair_delaunay_local_single_pass<K, U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    kernel: &K,
    seed_simplices: &[SimplexKey],
    max_flips: usize,
) -> Result<DelaunayRepairStats, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    repair_delaunay_local_single_pass_timed(tds, kernel, seed_simplices, max_flips, None)
}

/// Run a seeded, bounded repair pass while reporting phase timing to the caller.
pub(crate) fn repair_delaunay_local_single_pass_timed<K, U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    kernel: &K,
    seed_simplices: &[SimplexKey],
    max_flips: usize,
    mut timing: Option<&mut LocalRepairPhaseTiming>,
) -> Result<DelaunayRepairStats, DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    if let Some(timing) = timing.as_deref_mut() {
        *timing = LocalRepairPhaseTiming::default();
    }
    // Changing queue order can break flip cycles. Predicate correctness still
    // depends on the caller supplying an exact-predicate kernel. Both attempts
    // start at the same journal boundary.
    let mut config = RepairAttemptConfig {
        attempt: 1,
        queue_order: RepairQueueOrder::Fifo,
        max_flips_override: Some(max_flips),
    };
    let mut transaction = {
        let _timer = PhaseTimer::start(
            timing.as_deref_mut(),
            LocalRepairPhaseTiming::record_snapshot,
        );
        TdsRollbackTransaction::begin(tds)
    };

    let result = loop {
        let attempt = {
            let mut timer = PhaseTimer::start(
                timing.as_deref_mut(),
                LocalRepairPhaseTiming::record_attempt,
            );
            attempt_k2_k3_repair_timed(
                transaction.tds_mut(),
                kernel,
                Some(seed_simplices),
                GlobalTopology::DEFAULT,
                &config,
                timer.as_mut().map(|t| &mut *t.timing),
            )
        };
        let (failure, reason) = match attempt {
            Ok(outcome) => {
                // In D >= 4 bulk repair is a bounded stabilizer. Replaying the
                // queues here costs quadratic work before strict final validation.
                if !outcome.postcondition_required || D >= 4 {
                    break Ok(outcome.stats);
                }
                let frontier =
                    local_postcondition_frontier(seed_simplices, &outcome.touched_simplices);
                let check = {
                    let _timer = PhaseTimer::start(
                        timing.as_deref_mut(),
                        LocalRepairPhaseTiming::record_postcondition,
                    );
                    verify_local_repair_postcondition(
                        transaction.tds_mut(),
                        kernel,
                        &frontier,
                        Some(&outcome),
                    )
                };
                match check {
                    Ok(()) => break Ok(outcome.stats),
                    Err(error) => (error, "local attempt 1 postcondition failed; retrying LIFO"),
                }
            }
            Err(error @ DelaunayRepairError::NonConvergent { .. }) => {
                (error, "local attempt 1 non-convergent; retrying LIFO")
            }
            Err(error) => break Err(error),
        };
        if config.queue_order == RepairQueueOrder::Lifo {
            break Err(failure);
        }
        #[cfg(feature = "count-calls")]
        Operation::RepairTrace.record(None);
        tracing::trace!(target: "delaunay::repair", "{reason}");
        {
            let _timer = PhaseTimer::start(
                timing.as_deref_mut(),
                LocalRepairPhaseTiming::record_restore,
            );
            transaction.restore();
        }
        config = RepairAttemptConfig {
            attempt: 2,
            queue_order: RepairQueueOrder::Lifo,
            ..config
        };
    };

    // A soft failure must never expose a partially repaired owner.
    if result.is_ok() {
        transaction.commit();
    } else {
        let _timer = PhaseTimer::start(timing, LocalRepairPhaseTiming::record_restore);
        transaction.rollback();
    }
    result
}

/// Crate-internal TDS verifier for the local Delaunay flip normal form.
///
/// Public Delaunay owners expose this as
/// [`DelaunayTriangulation::verify_via_flip_predicates`](crate::DelaunayTriangulation::verify_via_flip_predicates).
/// The caller must hold a Levels 3–4 [`Triangulation`](crate::Triangulation)
/// proof for `tds`, `kernel`, and `global_topology`; the explicit
/// `assuming_connected` name keeps that precondition visible while allowing
/// this TDS-level helper to remain independent of the stronger owner.
///
/// # Errors
///
/// Returns [`DelaunayRepairError::PostconditionFailed`] if any repair-driving
/// flip remains applicable, or [`DelaunayRepairError::VerificationFailed`] if
/// verification cannot evaluate the local predicates. For degenerate Euclidean
/// point sets, failure of this stronger normal-form check does not by itself
/// disprove the empty-circumsphere property.
pub(crate) fn verify_connected_tds_with_flips<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    global_topology: GlobalTopology<D>,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    // The caller's `Triangulation` already proves connectivity as part of Levels 1–4.
    // Promotion to `DelaunayTriangulation` therefore replays only the local
    // Level 5 predicates instead of treating the proof-bearing owner as raw
    // TDS input and paying for a redundant whole-complex traversal.
    verify_repair_postcondition_with_topology(
        tds,
        kernel,
        None,
        global_topology,
        PostconditionMode::Strict,
        None,
        ConnectivityPostcondition::Defer,
    )
}

/// Verifies a complete Euclidean point-set triangulation with robust local predicates.
///
/// This is the certificate predicate used by the structured Level 5 report.
/// It deliberately ignores the owner's generic kernel because the report's
/// fallback oracle is defined by the unperturbed robust empty-sphere predicate.
/// Callers must separately prove that the complex triangulates the complete
/// Euclidean point set; local predicates are not a global certificate for
/// arbitrary explicit or constrained connectivity.
///
/// # Errors
///
/// Returns any [`DelaunayRepairError`] surfaced by the topology-aware local
/// verifier, including predicate, connectivity, and postcondition failures.
pub(crate) fn verify_euclidean_tds_with_robust_flips<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
) -> Result<(), DelaunayRepairError> {
    verify_delaunay_with_topology(tds, &RobustKernel::new(), GlobalTopology::Euclidean)
}

/// Verify the local Delaunay flip normal form under a global topology model.
///
/// For periodic topologies this evaluates predicates in lifted coordinates using the
/// per-simplex periodic vertex offsets stored on quotient simplices.
pub(super) fn verify_delaunay_with_topology<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    global_topology: GlobalTopology<D>,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    verify_repair_postcondition_with_topology(
        tds,
        kernel,
        None,
        global_topology,
        PostconditionMode::Strict,
        None,
        ConnectivityPostcondition::Check,
    )
}

/// Replays local repair postconditions without forcing the full connectivity check.
pub(super) fn verify_local_repair_postcondition<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    seed_simplices: &[SimplexKey],
    attempt: Option<&RepairAttemptOutcome>,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    verify_repair_postcondition_with_topology(
        tds,
        kernel,
        Some(seed_simplices),
        GlobalTopology::DEFAULT,
        PostconditionMode::Repair,
        attempt,
        ConnectivityPostcondition::Defer,
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PostconditionMode {
    Repair,
    Strict,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ConnectivityPostcondition {
    Check,
    Defer,
}

/// Builds a verification failure that preserves the structured flip error.
pub(super) fn verification_failed(
    context: DelaunayRepairVerificationContext,
    source: FlipError,
) -> DelaunayRepairError {
    DelaunayRepairError::VerificationFailed {
        context,
        source: Box::new(source),
    }
}

/// Adapts the public topology enum into the model used for lifted predicate
/// evaluation.
pub(super) fn verify_repair_postcondition_with_topology<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    global_topology: GlobalTopology<D>,
    mode: PostconditionMode,
    attempt: Option<&RepairAttemptOutcome>,
    connectivity: ConnectivityPostcondition,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    let topology_model = global_topology.model();
    verify_repair_postcondition_locally(
        tds,
        kernel,
        seed_simplices,
        &topology_model,
        mode,
        attempt,
        connectivity,
    )
}

/// Replays the repair queues without mutating the TDS so postconditions cover
/// the same local predicates that drive repair.
pub(super) fn verify_repair_postcondition_locally<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    seed_simplices: Option<&[SimplexKey]>,
    topology_model: &GlobalTopologyModelAdapter<D>,
    mode: PostconditionMode,
    attempt: Option<&RepairAttemptOutcome>,
    connectivity: ConnectivityPostcondition,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    let config = RepairAttemptConfig {
        attempt: 0,
        queue_order: RepairQueueOrder::Fifo,
        max_flips_override: None,
    };

    let mut stats = DelaunayRepairStats::default();
    let last_applied_flip = attempt.and_then(|attempt| attempt.last_applied_flip.as_ref());
    let mut diagnostics = postcondition_diagnostics(attempt);
    let mut queues = RepairQueues::default();
    let _ = seed_repair_queues(tds, seed_simplices, &mut queues, &mut stats)?;
    #[cfg(feature = "count-calls")]
    Operation::RepairTrace.record(None);
    tracing::trace!(
        target: "delaunay::repair",
        attempt = config.attempt,
        order = ?config.queue_order,
        simplices = tds.number_of_simplices(),
        seeds = seed_simplices.map_or(0, <[SimplexKey]>::len),
        facet = queues.facet_queue.len(),
        ridge = queues.ridge_queue.len(),
        edge = queues.edge_queue.len(),
        tri = queues.triangle_queue.len(),
        "seeded repair queues"
    );

    verify_postcondition_k2_facets(
        tds,
        kernel,
        topology_model,
        &mut queues.facet_queue,
        &config,
        &mut diagnostics,
        mode,
        last_applied_flip,
    )?;
    verify_postcondition_k3_ridges(
        tds,
        kernel,
        topology_model,
        &mut queues.ridge_queue,
        &config,
        &mut diagnostics,
        mode,
        last_applied_flip,
    )?;
    verify_postcondition_inverse_k2_edges(
        tds,
        kernel,
        topology_model,
        &mut queues.edge_queue,
        &config,
        &mut diagnostics,
        mode,
    )?;
    verify_postcondition_inverse_k3_triangles(
        tds,
        kernel,
        topology_model,
        &mut queues.triangle_queue,
        &config,
        &mut diagnostics,
        mode,
    )?;

    // After all flip predicates pass, full repair checks that the repair did not
    // disconnect the neighbor graph. Batch-local construction repair defers this
    // whole-TDS check to the construction finalization topology validation; doing
    // it after every small local repair dominates large 3D runs without adding a
    // stronger boundary guarantee than final validation already enforces.
    if connectivity == ConnectivityPostcondition::Check && !tds.is_connected() {
        return Err(DelaunayRepairError::PostconditionFailed {
            reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected {
                simplex_count: tds.number_of_simplices(),
            }),
        });
    }

    Ok(())
}

/// Centralizes Strict/Repair handling so inconclusive predicates fail validation
/// while remaining skippable during best-effort repair passes.
pub(super) fn resolve_postcondition_predicate_failure(
    mode: PostconditionMode,
    context: DelaunayRepairVerificationContext,
    error: &FlipError,
) -> Result<(), DelaunayRepairError> {
    match mode {
        PostconditionMode::Repair => Ok(()),
        PostconditionMode::Strict => Err(verification_failed(context, error.clone())),
    }
}

/// Replays a nonflippable circuit without symbolic perturbation in the same chart.
/// An inconclusive exact replay cannot certify the current geometry.
fn geometric_k2_postcondition_violation<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology_model: &GlobalTopologyModelAdapter<D>,
    context: &FlipContext<D, 2>,
    config: &RepairAttemptConfig,
    diagnostics: &mut RepairDiagnostics,
) -> Result<bool, DelaunayRepairError> {
    is_delaunay_violation_k2(
        tds,
        &RobustKernel::new(),
        topology_model,
        context,
        config,
        diagnostics,
    )
    .map_err(|source| {
        verification_failed(
            DelaunayRepairVerificationContext::LocalK2PostconditionVerification,
            source,
        )
    })
}

/// Rechecks queued facets after repair so unresolved k=2 violations surface as
/// postcondition failures instead of latent invalid triangulations.
#[expect(
    clippy::too_many_arguments,
    reason = "Postcondition replay threads topology, diagnostics, and predecessor context explicitly"
)]
pub(super) fn verify_postcondition_k2_facets<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    topology_model: &GlobalTopologyModelAdapter<D>,
    queue: &mut VecDeque<(FacetHandle, u64)>,
    config: &RepairAttemptConfig,
    diagnostics: &mut RepairDiagnostics,
    mode: PostconditionMode,
    last_applied_flip: Option<&LastAppliedFlip>,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    while let Some((facet, _key)) = pop_queue(queue, config.queue_order) {
        let context = match build_k2_flip_context(tds, facet) {
            Ok(ctx) => ctx,
            Err(
                FlipError::BoundaryFacet { .. }
                | FlipError::MissingSimplex { .. }
                | FlipError::MissingNeighbor { .. }
                | FlipError::InvalidFacetAdjacency { .. }
                | FlipError::InvalidFacetIndex { .. },
            ) => {
                continue;
            }
            Err(e) => return Err(e.into()),
        };

        match is_delaunay_violation_k2(tds, kernel, topology_model, &context, config, diagnostics) {
            Ok(true) => {
                let flip_degenerate =
                    match k2_flip_would_create_degenerate_simplex(topology_model, tds, &context) {
                        Ok(degenerate) => degenerate,
                        Err(error @ FlipError::PredicateFailure { .. }) => {
                            resolve_postcondition_predicate_failure(
                                mode,
                                DelaunayRepairVerificationContext::LocalK2DegeneracyVerification,
                                &error,
                            )?;
                            continue;
                        }
                        Err(e) => {
                            return Err(verification_failed(
                                DelaunayRepairVerificationContext::LocalK2DegeneracyVerification,
                                e,
                            ));
                        }
                    };

                // A forbidden replacement does not certify the current geometry.
                // Only a perturbation-only violation may be ignored: replay the
                // same circuit and chart without SoS before accepting this facet.
                if flip_degenerate
                    && !geometric_k2_postcondition_violation(
                        tds,
                        topology_model,
                        &context,
                        config,
                        diagnostics,
                    )?
                {
                    #[cfg(feature = "count-calls")]
                    Operation::RepairTrace.record(None);
                    tracing::trace!(
                        target: "delaunay::repair",
                        ?facet,
                        "postcondition k=2 perturbation-only violation has a degenerate replacement"
                    );
                    continue;
                }
                debug_postcondition_facet_context(
                    tds,
                    facet,
                    &context,
                    diagnostics,
                    last_applied_flip,
                );
                return Err(DelaunayRepairError::PostconditionFailed {
                    reason: Box::new(DelaunayRepairPostconditionFailure::LocalK2Violation {
                        facet,
                    }),
                });
            }
            Ok(false) => {
                // No violation detected.
            }
            Err(error @ FlipError::PredicateFailure { .. }) => {
                resolve_postcondition_predicate_failure(
                    mode,
                    DelaunayRepairVerificationContext::LocalK2PostconditionVerification,
                    &error,
                )?;
            }
            Err(e) => {
                return Err(verification_failed(
                    DelaunayRepairVerificationContext::LocalK2PostconditionVerification,
                    e,
                ));
            }
        }
    }

    Ok(())
}

/// Rechecks queued ridges after repair so higher-dimensional k=3 violations get
/// the same explicit postcondition treatment as facets.
#[expect(
    clippy::too_many_arguments,
    reason = "Postcondition replay threads topology, diagnostics, and predecessor context explicitly (matches k=2 signature)"
)]
pub(super) fn verify_postcondition_k3_ridges<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    topology_model: &GlobalTopologyModelAdapter<D>,
    queue: &mut VecDeque<(RidgeHandle, u64)>,
    config: &RepairAttemptConfig,
    diagnostics: &mut RepairDiagnostics,
    mode: PostconditionMode,
    last_applied_flip: Option<&LastAppliedFlip>,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    while let Some((ridge, _key)) = pop_queue(queue, config.queue_order) {
        let context = match build_k3_flip_context(tds, ridge) {
            Ok(ctx) => ctx,
            Err(
                FlipError::InvalidRidgeIndex { .. }
                | FlipError::InvalidRidgeAdjacency { .. }
                | FlipError::InvalidRidgeMultiplicity { .. }
                | FlipError::MissingSimplex { .. },
            ) => {
                continue;
            }
            Err(e) => return Err(e.into()),
        };

        match is_delaunay_violation_k3(tds, kernel, topology_model, &context, config, diagnostics) {
            Ok(true) => {
                let flip_degenerate = match flip_would_create_degenerate_simplex(
                    topology_model,
                    tds,
                    &context.removed_simplices,
                    &context.removed_face_vertices,
                    &context.inserted_face_vertices,
                ) {
                    Ok(degenerate) => degenerate,
                    Err(error @ FlipError::PredicateFailure { .. }) => {
                        resolve_postcondition_predicate_failure(
                            mode,
                            DelaunayRepairVerificationContext::LocalK3DegeneracyVerification,
                            &error,
                        )?;
                        continue;
                    }
                    Err(e) => {
                        return Err(verification_failed(
                            DelaunayRepairVerificationContext::LocalK3DegeneracyVerification,
                            e,
                        ));
                    }
                };

                if flip_degenerate {
                    #[cfg(feature = "count-calls")]
                    Operation::RepairTrace.record(None);
                    tracing::trace!(
                        target: "delaunay::repair",
                        ?ridge,
                        "postcondition k=3 violation unresolved due to degenerate flip"
                    );
                    continue;
                }
                #[cfg(feature = "count-calls")]
                Operation::RepairTrace.record(None);
                tracing::trace!(
                    target: "delaunay::repair",
                    ?ridge,
                    "postcondition k=3 violation remains"
                );
                debug_ridge_context(
                    tds,
                    ridge,
                    Some(context.removed_simplices.len()),
                    diagnostics,
                    last_applied_flip,
                );
                return Err(DelaunayRepairError::PostconditionFailed {
                    reason: Box::new(DelaunayRepairPostconditionFailure::LocalK3Violation {
                        ridge,
                    }),
                });
            }
            Ok(false) => {
                // No violation detected.
            }
            Err(error @ FlipError::PredicateFailure { .. }) => {
                resolve_postcondition_predicate_failure(
                    mode,
                    DelaunayRepairVerificationContext::LocalK3PostconditionVerification,
                    &error,
                )?;
            }
            Err(e) => {
                return Err(verification_failed(
                    DelaunayRepairVerificationContext::LocalK3PostconditionVerification,
                    e,
                ));
            }
        }
    }

    Ok(())
}

/// Exercises inverse k=2 predicates after repair because an apparently valid
/// facet pass can still leave an edge-collapse move applicable.
pub(super) fn verify_postcondition_inverse_k2_edges<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    topology_model: &GlobalTopologyModelAdapter<D>,
    queue: &mut VecDeque<(EdgeKey<D>, u64)>,
    config: &RepairAttemptConfig,
    diagnostics: &mut RepairDiagnostics,
    mode: PostconditionMode,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    while let Some((edge, _key)) = pop_queue(queue, config.queue_order) {
        let context = match build_k2_flip_context_from_edge(tds, edge) {
            Ok(ctx) => ctx,
            Err(
                FlipError::InvalidEdgeMultiplicity { .. }
                | FlipError::InvalidEdgeAdjacency { .. }
                | FlipError::MissingSimplex { .. }
                | FlipError::MissingVertex { .. },
            ) => {
                continue;
            }
            Err(e) => return Err(e.into()),
        };

        if context.removed_face_vertices.len() != 2 {
            continue;
        }
        let opposite_a = context.removed_face_vertices[0];
        let opposite_b = context.removed_face_vertices[1];
        let frame_simplex = removed_simplex_frame(&context.removed_simplices)?;

        let violates = match delaunay_violation_k2_for_facet(
            tds,
            kernel,
            topology_model,
            &context.inserted_face_vertices,
            opposite_a,
            opposite_b,
            &context.removed_simplices,
            Some(frame_simplex),
            config,
            diagnostics,
        ) {
            Ok(violates) => violates,
            Err(error @ FlipError::PredicateFailure { .. }) => {
                resolve_postcondition_predicate_failure(
                    mode,
                    DelaunayRepairVerificationContext::LocalInverseK2PostconditionVerification,
                    &error,
                )?;
                continue;
            }
            Err(e) => {
                return Err(verification_failed(
                    DelaunayRepairVerificationContext::LocalInverseK2PostconditionVerification,
                    e,
                ));
            }
        };

        if violates {
            continue;
        }

        let inverse_kind = BistellarFlipKind::from_validated(2, D).inverse();
        match validate_delaunay_flip_dynamic(topology_model, tds, inverse_kind.k(), &context) {
            Ok(()) => {
                #[cfg(feature = "count-calls")]
                Operation::RepairTrace.record(None);
                tracing::trace!(
                    target: "delaunay::repair",
                    ?edge,
                    "postcondition inverse k=2 flip still applicable"
                );
                return Err(DelaunayRepairError::PostconditionFailed {
                    reason: Box::new(
                        DelaunayRepairPostconditionFailure::LocalInverseK2Violation {
                            edge: edge.lifted_endpoints(),
                        },
                    ),
                });
            }
            Err(error) if repair_flip_is_unavailable(&error) => {
                #[cfg(feature = "count-calls")]
                Operation::RepairTrace.record(None);
                tracing::trace!(
                    target: "delaunay::repair",
                    ?edge,
                    reason = %error,
                    "postcondition inverse k=2 predicate preferred an unavailable flip"
                );
            }
            Err(error @ FlipError::PredicateFailure { .. }) => {
                resolve_postcondition_predicate_failure(
                    mode,
                    DelaunayRepairVerificationContext::LocalInverseK2PostconditionVerification,
                    &error,
                )?;
            }
            Err(error) => {
                return Err(verification_failed(
                    DelaunayRepairVerificationContext::LocalInverseK2PostconditionVerification,
                    error,
                ));
            }
        }
    }

    Ok(())
}

/// Exercises inverse k=3 predicates after repair so triangle-collapse moves do
/// not hide behind forward-only verification.
pub(super) fn verify_postcondition_inverse_k3_triangles<K, U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    kernel: &K,
    topology_model: &GlobalTopologyModelAdapter<D>,
    queue: &mut VecDeque<(TriangleHandle, u64)>,
    config: &RepairAttemptConfig,
    diagnostics: &mut RepairDiagnostics,
    mode: PostconditionMode,
) -> Result<(), DelaunayRepairError>
where
    K: Kernel<D, Scalar = f64>,
{
    while let Some((triangle, key)) = pop_queue(queue, config.queue_order) {
        let context = match build_k3_flip_context_from_triangle_key(tds, triangle, Some(key)) {
            Ok(ctx) => ctx,
            Err(
                FlipError::InvalidTriangleMultiplicity { .. }
                | FlipError::InvalidTriangleAdjacency { .. }
                | FlipError::MissingSimplex { .. }
                | FlipError::MissingVertex { .. },
            ) => {
                continue;
            }
            Err(e) => return Err(e.into()),
        };

        let frame_simplex = removed_simplex_frame(&context.removed_simplices)?;
        let violates = match delaunay_violation_k3_for_ridge(
            tds,
            kernel,
            topology_model,
            &context.inserted_face_vertices,
            &context.removed_face_vertices,
            &context.removed_simplices,
            Some(frame_simplex),
            config,
            diagnostics,
        ) {
            Ok(violates) => violates,
            Err(error @ FlipError::PredicateFailure { .. }) => {
                resolve_postcondition_predicate_failure(
                    mode,
                    DelaunayRepairVerificationContext::LocalInverseK3PostconditionVerification,
                    &error,
                )?;
                continue;
            }
            Err(e) => {
                return Err(verification_failed(
                    DelaunayRepairVerificationContext::LocalInverseK3PostconditionVerification,
                    e,
                ));
            }
        };

        if violates {
            continue;
        }

        let inverse_kind = BistellarFlipKind::from_validated(3, D).inverse();
        match validate_delaunay_flip_dynamic(topology_model, tds, inverse_kind.k(), &context) {
            Ok(()) => {
                #[cfg(feature = "count-calls")]
                Operation::RepairTrace.record(None);
                tracing::trace!(
                    target: "delaunay::repair",
                    ?triangle,
                    "postcondition inverse k=3 flip still applicable"
                );
                return Err(DelaunayRepairError::PostconditionFailed {
                    reason: Box::new(
                        DelaunayRepairPostconditionFailure::LocalInverseK3Violation { triangle },
                    ),
                });
            }
            Err(error) if repair_flip_is_unavailable(&error) => {
                #[cfg(feature = "count-calls")]
                Operation::RepairTrace.record(None);
                tracing::trace!(
                    target: "delaunay::repair",
                    ?triangle,
                    reason = %error,
                    "postcondition inverse k=3 predicate preferred an unavailable flip"
                );
            }
            Err(error @ FlipError::PredicateFailure { .. }) => {
                resolve_postcondition_predicate_failure(
                    mode,
                    DelaunayRepairVerificationContext::LocalInverseK3PostconditionVerification,
                    &error,
                )?;
            }
            Err(error) => {
                return Err(verification_failed(
                    DelaunayRepairVerificationContext::LocalInverseK3PostconditionVerification,
                    error,
                ));
            }
        }
    }

    Ok(())
}

// =============================================================================
// Internal helpers
// =============================================================================
pub(super) const AMBIGUOUS_SAMPLE_LIMIT: usize = 16;
pub(super) const CYCLE_SAMPLE_LIMIT: usize = 16;
pub(super) const FLIP_SIGNATURE_WINDOW: usize = 4096;

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    use crate::core::algorithms::insertion::test_support::repair_neighbor_pointers;
    use crate::core::tds::TdsBuilder;
    use crate::core::test_support::snapshot_topology;
    use crate::diagnostics::TraceOptions;
    use crate::geometry::kernel::{AdaptiveKernel, FastKernel};
    use crate::geometry::point::Point;
    use crate::geometry::traits::coordinate::CoordinateConversionError;
    use crate::tests::{capture_filtered_trace, capture_trace, test_tracing};
    use crate::vertex;

    use slotmap::KeyData;
    use tracing::Level;
    use tracing::subscriber::{NoSubscriber, with_default};
    use tracing_subscriber::filter::LevelFilter;
    use tracing_subscriber::registry;

    use std::cell::Cell;
    use std::iter::once;
    use std::{assert_matches, thread};

    thread_local! {
        pub(super) static CYCLE_COLLECTIONS: Cell<usize> = const { Cell::new(0) };
        pub(super) static PHASE_STARTS: Cell<usize> = const { Cell::new(0) };
    }

    /// Verifies a deliberately raw TDS fixture through local Delaunay predicates.
    fn verify_tds_via_flip_predicates<K, U, V, const D: usize>(
        tds: &Tds<U, V, D>,
        kernel: &K,
    ) -> Result<(), DelaunayRepairError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        verify_delaunay_with_topology(tds, kernel, GlobalTopology::DEFAULT)
    }

    /// Builds the two-triangle disk used by queue-frontier tests directly at
    /// the Levels 1–2 boundary those tests exercise.
    fn two_triangle_tds() -> Tds<(), (), 2> {
        let vertices = [
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([1.0, 0.2]).unwrap(),
        ];
        let simplices = [vec![0, 1, 3], vec![0, 3, 2]];
        TdsBuilder::new(&vertices, &simplices).build().unwrap()
    }

    fn synthetic_simplex_key(index: u64) -> SimplexKey {
        SimplexKey::from(KeyData::from_ffi(index))
    }

    /// Keep face collection lazy when a cycle aborts without formatting the diagnostic.
    #[test]
    fn cycle_abort_collects_faces_only_for_formatters() {
        let tds = two_triangle_tds();
        let keys: Vec<_> = tds.vertex_keys().collect();
        let removed = [keys[0], keys[3]];
        let inserted = [keys[1], keys[2]];
        let context = FlipCycleContext::from_validated_flip(
            BistellarFlipKind::from_validated(2, 2),
            FlipDirection::Forward,
            &removed,
            &inserted,
        );
        let check = || {
            let mut diagnostics = RepairDiagnostics::default();
            diagnostics
                .flip_signature_counts
                .insert(context.signature, MAX_REPEAT_SIGNATURE);
            let before = CYCLE_COLLECTIONS.get();
            let error = check_flip_cycle(
                &tds,
                context,
                &mut diagnostics,
                &DelaunayRepairStats::default(),
                1000,
                &RepairAttemptConfig {
                    attempt: 1,
                    queue_order: RepairQueueOrder::Fifo,
                    max_flips_override: None,
                },
            )
            .unwrap_err();
            assert_matches!(error, DelaunayRepairError::NonConvergent { .. });
            assert_eq!(diagnostics.cycle_detections, 1);
            (error, CYCLE_COLLECTIONS.get() - before)
        };
        let (expected, collected) = with_default(NoSubscriber::default(), check);
        assert_eq!(collected, 0);
        let (error, collected) = with_default(registry(), check);
        assert_eq!(error, expected);
        assert_eq!(collected, 0);
        for level in [Level::DEBUG, Level::TRACE] {
            let ((error, collected), log) = capture_trace("delaunay::repair", level, check);
            assert_eq!(error, expected);
            assert_eq!(collected, if level == Level::TRACE { 2 } else { 0 });
            assert_eq!(log.contains("removed_face"), level == Level::TRACE);
        }

        // Keep both dispatchers alive while the other thread aborts the same move.
        let ((error, collected), log) = capture_trace("delaunay::repair", Level::TRACE, || {
            thread::scope(|scope| {
                let off = scope.spawn(|| {
                    let ((error, collected), log) = capture_filtered_trace(LevelFilter::OFF, check);
                    assert_eq!(log, "");
                    assert_eq!(error, expected);
                    assert_eq!(collected, 0);
                });
                let result = check();
                off.join().unwrap();
                result
            })
        });
        assert_eq!(error, expected);
        assert_eq!(collected, 2);
        assert_eq!(log.matches("cycle abort").count(), 1);
        assert_eq!(check().1, 0);
    }

    /// Limiting stale seed output must leave the repair queues and counters unchanged.
    #[test]
    fn stale_seed_tracing_limits_output_without_changing_the_reseed() {
        let tds = two_triangle_tds();
        let stale = [synthetic_simplex_key(999); 17];
        let seed = || {
            let mut queues = RepairQueues::default();
            let mut stats = DelaunayRepairStats::default();
            assert!(seed_repair_queues(&tds, Some(&stale), &mut queues, &mut stats).unwrap());
            assert!(!queues.facet_queue.is_empty());
            (queues.facet_queue, stats.max_queue_len)
        };
        let (baseline, quiet) = capture_trace("delaunay::repair", Level::DEBUG, seed);
        let (observed, trace) = capture_trace("delaunay::repair", Level::TRACE, seed);
        assert_eq!(quiet, "");
        assert_eq!(observed, baseline);
        assert_eq!(trace.matches("missing seed").count(), 8, "{trace}");
        assert!(trace.contains("missing_omitted=9"), "{trace}");
        assert!(trace.contains("sample_omitted=9"), "{trace}");
    }

    /// Models a deterministic positive perturbation of an exact cospherical tie.
    #[derive(Clone)]
    struct InsideBoundaryKernel;

    impl Kernel<3> for InsideBoundaryKernel {
        type Scalar = f64;

        fn orientation(&self, points: &[Point<3>]) -> Result<i32, CoordinateConversionError> {
            RobustKernel::new().orientation(points)
        }

        fn in_sphere(
            &self,
            simplex_points: &[Point<3>],
            test_point: &Point<3>,
        ) -> Result<i32, CoordinateConversionError> {
            RobustKernel::new()
                .in_sphere(simplex_points, test_point)
                .map(|classification| {
                    if classification == 0 {
                        1
                    } else {
                        classification
                    }
                })
        }
    }

    /// ABCD and ABCE fill a convex pyramid; ABDE is always coplanar.
    fn nonflippable_pyramid_tds(apex_y: f64) -> Tds<(), (), 3> {
        let vertices = [
            vertex!([-1.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, apex_y, 0.0]).unwrap(),
        ];
        TdsBuilder::new(&vertices, &[vec![0, 1, 2, 3], vec![0, 2, 1, 4]])
            .build()
            .unwrap()
    }

    fn verify_pyramid_k2_postcondition<K: Kernel<3, Scalar = f64>>(
        tds: &Tds<(), (), 3>,
        kernel: &K,
        mode: PostconditionMode,
    ) -> Result<(), DelaunayRepairError> {
        let (simplex_key, simplex) = tds.simplices().next().unwrap();
        let facet_index = simplex
            .neighbors()
            .unwrap()
            .position(|neighbor| neighbor.is_some())
            .unwrap();
        let facet =
            FacetHandle::try_new(tds, simplex_key, u8::try_from(facet_index).unwrap()).unwrap();
        let context = build_k2_flip_context(tds, facet).unwrap();
        assert!(
            k2_flip_would_create_degenerate_simplex(
                &GlobalTopology::Euclidean.model(),
                tds,
                &context
            )
            .unwrap()
        );
        let mut queue = VecDeque::from([(facet, 0)]);
        verify_postcondition_k2_facets(
            tds,
            kernel,
            &GlobalTopology::Euclidean.model(),
            &mut queue,
            &RepairAttemptConfig {
                attempt: 0,
                queue_order: RepairQueueOrder::Fifo,
                max_flips_override: None,
            },
            &mut RepairDiagnostics::default(),
            mode,
            None,
        )
    }

    #[test]
    fn inconclusive_replacement_predicates_cannot_certify_a_repair() {
        let failure = FlipError::from(FlipPredicateError::coordinate_conversion(
            FlipPredicateOperation::DegenerateSimplexPrecheck,
            CoordinateConversionError::UnsupportedMatrixDimension {
                requested: 7,
                max: 6,
            },
        ));
        for context in [
            DelaunayRepairVerificationContext::LocalK2DegeneracyVerification,
            DelaunayRepairVerificationContext::LocalK3DegeneracyVerification,
        ] {
            resolve_postcondition_predicate_failure(PostconditionMode::Repair, context, &failure)
                .unwrap();
            assert_matches!(
                resolve_postcondition_predicate_failure(PostconditionMode::Strict, context, &failure),
                Err(DelaunayRepairError::VerificationFailed { context: phase, source })
                    if phase == context && *source == failure
            );
        }
    }

    #[test]
    fn facet_tracing_preserves_the_error_and_limits_coordinates_to_trace() {
        let tds = nonflippable_pyramid_tds(-0.5);
        let verify = || {
            verify_pyramid_k2_postcondition(&tds, &RobustKernel::new(), PostconditionMode::Strict)
                .unwrap_err()
        };
        let original = verify();
        for level in [Level::DEBUG, Level::TRACE] {
            let (error, output) = capture_trace("delaunay::repair::facets", level, verify);
            assert_eq!(error, original);
            assert!(!error.to_string().contains("-0.5"));
            assert!(output.contains("facet="), "{output}");
            assert!(output.contains("k=2"), "{output}");
            assert_eq!(output.contains("-0.5"), level == Level::TRACE, "{output}");
        }
    }

    #[test]
    fn nonflippable_positive_insphere_fails_strict_and_repair_postconditions() {
        // ABCD has center (0,0,0), radius 1; E has squared radius 1/4.
        // The unavailable 2->3 move cannot excuse this strict geometric violation.
        let tds = nonflippable_pyramid_tds(-0.5);
        for mode in [PostconditionMode::Strict, PostconditionMode::Repair] {
            for result in [
                verify_pyramid_k2_postcondition(&tds, &RobustKernel::new(), mode),
                verify_pyramid_k2_postcondition(&tds, &AdaptiveKernel::new(), mode),
            ] {
                assert_matches!(
                    result,
                    Err(DelaunayRepairError::PostconditionFailed { reason })
                        if matches!(reason.as_ref(), DelaunayRepairPostconditionFailure::LocalK2Violation { .. })
                );
            }
        }
    }

    #[test]
    fn nonflippable_cospherical_perturbation_remains_acceptable() {
        // All five vertices lie on the unit sphere. The controlled positive
        // tie exercises the same branch as a SoS choice without depending on
        // which direction the symbolic ordering chooses for this circuit.
        let tds = nonflippable_pyramid_tds(-1.0);
        let points = [
            Point::try_from([-1.0, 0.0, 0.0]).unwrap(),
            Point::try_from([1.0, 0.0, 0.0]).unwrap(),
            Point::try_from([0.0, 0.0, 1.0]).unwrap(),
            Point::try_from([0.0, 1.0, 0.0]).unwrap(),
        ];
        let query = Point::try_from([0.0, -1.0, 0.0]).unwrap();
        assert_eq!(RobustKernel::new().in_sphere(&points, &query).unwrap(), 0);
        assert_eq!(InsideBoundaryKernel.in_sphere(&points, &query).unwrap(), 1);
        for mode in [PostconditionMode::Strict, PostconditionMode::Repair] {
            verify_pyramid_k2_postcondition(&tds, &InsideBoundaryKernel, mode).unwrap();
        }
    }

    #[test]
    fn test_local_postcondition_frontier_deduplicates_seed_and_touched_simplices() {
        let seed_a = synthetic_simplex_key(1);
        let seed_b = synthetic_simplex_key(2);
        let touched_a = synthetic_simplex_key(3);
        let frontier = local_postcondition_frontier(
            &[seed_a, seed_b, seed_a],
            &[seed_b, touched_a, touched_a],
        );

        assert_eq!(frontier.len(), 3);
        assert_eq!(frontier[0], seed_a);
        assert_eq!(frontier[1], seed_b);
        assert_eq!(frontier[2], touched_a);
    }

    #[test]
    fn test_repair_postcondition_required_tracks_mutation_or_applicable_site() {
        let mut stats = DelaunayRepairStats::default();
        let mut diagnostics = RepairDiagnostics::default();

        assert!(!repair_postcondition_required(&stats, &diagnostics));

        diagnostics.record_applicable_repair_site();
        assert!(repair_postcondition_required(&stats, &diagnostics));

        diagnostics = RepairDiagnostics::default();
        stats.flips_performed = 1;
        assert!(repair_postcondition_required(&stats, &diagnostics));
    }

    /// The ABC circle has center (1/2, 1/2) and squared radius 1/2.
    /// Of the original four candidates only (0.2, 0.9) lies inside.
    fn diagonal_fixture(point: [f64; 2]) -> (Tds<(), (), 2>, [VertexKey; 2]) {
        let mut tds = Tds::empty();
        let [start, end, first, second] =
            [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], point].map(|coords| {
                tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                    .unwrap()
            });
        for opposite in [first, second] {
            let simplex = Simplex::try_new_with_data(vec![start, end, opposite], None).unwrap();
            tds.insert_simplex_with_mapping(simplex).unwrap();
        }
        repair_neighbor_pointers(&mut tds).unwrap();
        (tds, [first, second])
    }

    /// Require the local k=2 violation the flip should fix so unrelated failures cannot pass.
    fn assert_local_violation(result: Result<(), DelaunayRepairError>) {
        assert_matches!(result, Err(DelaunayRepairError::PostconditionFailed { reason })
            if matches!(*reason, DelaunayRepairPostconditionFailure::LocalK2Violation { .. }));
    }

    #[test]
    fn test_repair_delaunay_flips_non_delaunay_edge_2d() {
        let _tracing = test_tracing("warn");
        let kernel = AdaptiveKernel::<f64>::new();
        let (mut tds, new_diagonal) = diagonal_fixture([0.2, 0.9]);
        assert_local_violation(verify_tds_via_flip_predicates(&tds, &kernel));

        let stats = repair_delaunay_with_flips_k2_k3(
            &mut tds,
            &kernel,
            None,
            TopologyGuarantee::PLManifold,
            GlobalTopology::DEFAULT,
            None,
        )
        .unwrap();

        assert_eq!(stats.flips_performed, 1);
        assert_eq!(tds.number_of_simplices(), 2);
        for (_, triangle) in tds.simplices() {
            assert!(new_diagonal.iter().all(|v| triangle.vertices().contains(v)));
        }
        verify_tds_via_flip_predicates(&tds, &kernel).unwrap();
        tds.is_valid().unwrap();
    }

    /// Verifies that `max_flips_override: Some(0)` causes immediate `NonConvergent` when
    /// there is at least one Delaunay violation requiring a flip.
    #[test]
    fn test_repair_max_flips_override_caps_repair() {
        let _tracing = test_tracing("warn");
        let kernel = AdaptiveKernel::<f64>::new();
        let (mut tds, _) = diagonal_fixture([0.2, 0.9]);
        assert_local_violation(verify_tds_via_flip_predicates(&tds, &kernel));
        let before = snapshot_topology(&tds);

        // With max_flips=0 the repair must fail immediately with zero flips performed
        // and leave the TDS unchanged.
        let result = repair_delaunay_with_flips_k2_k3(
            &mut tds,
            &kernel,
            None,
            TopologyGuarantee::PLManifold,
            GlobalTopology::DEFAULT,
            Some(0),
        );
        match result {
            Err(DelaunayRepairError::NonConvergent { diagnostics, .. }) => {
                assert_eq!(
                    diagnostics.flips_performed, 0,
                    "max_flips_override=Some(0) should prevent any flips, got: {}",
                    diagnostics.flips_performed
                );
            }
            other => panic!("expected NonConvergent, got: {other:?}"),
        }
        assert_eq!(
            snapshot_topology(&tds),
            before,
            "TDS must remain unchanged when max_flips=0 prevents all flips"
        );
    }

    /// 3D variant of the `max_flips` cap test.
    ///
    /// Exercises `run_next_facet_repair_step` and `run_next_ridge_repair_step` (only
    /// reached for D≥3) to verify the pre-flip budget guard works in the
    /// multi-queue repair loop.
    #[test]
    #[expect(
        clippy::many_single_char_names,
        reason = "vertex names a-e mirror standard simplex labelling in geometry tests"
    )]
    fn test_repair_max_flips_override_caps_repair_3d() {
        let _tracing = test_tracing("warn");
        let kernel = AdaptiveKernel::<f64>::new();

        let mut tds: Tds<(), (), 3> = Tds::empty();
        let a = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0, 0.0]).unwrap())
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(vertex!([1.0, 0.0, 0.0]).unwrap())
            .unwrap();
        let c = tds
            .insert_vertex_with_mapping(vertex!([0.0, 1.0, 0.0]).unwrap())
            .unwrap();
        let d = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0, 1.0]).unwrap())
            .unwrap();
        let e = tds
            .insert_vertex_with_mapping(vertex!([0.3, 0.3, 0.3]).unwrap())
            .unwrap();

        let _c1 = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![a, b, c, d], None).unwrap(),
            )
            .unwrap();
        let _c2 = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![a, b, c, e], None).unwrap(),
            )
            .unwrap();

        repair_neighbor_pointers(&mut tds).unwrap();

        // The fixture must be non-Delaunay for this test to be meaningful.
        assert_local_violation(verify_tds_via_flip_predicates(&tds, &kernel));

        let before = snapshot_topology(&tds);
        let seeds: Vec<_> = tds.simplex_keys().collect();
        let starts = PHASE_STARTS.get();
        let untimed = repair_delaunay_local_single_pass(&mut tds, &kernel, &seeds, 0);
        assert_matches!(untimed, Err(DelaunayRepairError::NonConvergent { .. }));
        assert_eq!(PHASE_STARTS.get(), starts);
        assert_eq!(snapshot_topology(&tds), before);
        let mut timing = LocalRepairPhaseTiming::default();
        let timed = repair_delaunay_local_single_pass_timed(
            &mut tds,
            &kernel,
            &seeds,
            0,
            Some(&mut timing),
        );
        assert_eq!(untimed.unwrap_err(), timed.unwrap_err());
        assert!(PHASE_STARTS.get() > starts);
        assert_eq!(snapshot_topology(&tds), before);
        let result = repair_delaunay_with_flips_k2_k3(
            &mut tds,
            &kernel,
            None,
            TopologyGuarantee::PLManifold,
            GlobalTopology::DEFAULT,
            Some(0),
        );
        match result {
            Err(DelaunayRepairError::NonConvergent { diagnostics, .. }) => {
                assert_eq!(diagnostics.flips_performed, 0);
            }
            other => panic!("expected NonConvergent for 3D, got: {other:?}"),
        }
        assert_eq!(
            snapshot_topology(&tds),
            before,
            "3D TDS must remain unchanged when max_flips=0 prevents all flips"
        );
    }

    #[test]
    fn test_verify_tds_via_flip_predicates_reports_non_delaunay_2d() {
        let _tracing = test_tracing("warn");
        let kernel = FastKernel::<f64>::new();
        for point in [[0.0, 1.2], [0.1, 1.1], [-0.1, 1.3]] {
            let (tds, _) = diagonal_fixture(point);
            verify_tds_via_flip_predicates(&tds, &kernel).unwrap();
        }
        let (tds, _) = diagonal_fixture([0.2, 0.9]);
        assert_local_violation(verify_tds_via_flip_predicates(&tds, &kernel));
    }

    #[test]
    fn test_repair_delaunay_with_flips_rejects_unsupported_dimension_1d() {
        let _tracing = test_tracing("warn");
        let mut tds: Tds<(), (), 1> = Tds::empty();
        let kernel = AdaptiveKernel::<f64>::new();

        let result = repair_delaunay_with_flips_k2_k3(
            &mut tds,
            &kernel,
            None,
            TopologyGuarantee::PLManifold,
            GlobalTopology::DEFAULT,
            None,
        );

        assert_matches!(
            result,
            Err(DelaunayRepairError::Flip { source })
                if matches!(
                    source.as_ref(),
                    FlipError::UnsupportedDimension { dimension: 1 }
                )
        );
    }

    #[test]
    fn ridge_trace_budget_survives_postcondition_verification() {
        // The long apex edge in this bipyramid needs a 3-to-2 flip.
        let vertices = [
            vertex![0.0, 0.0, 0.0].unwrap(),
            vertex![1.0, 0.0, 0.0].unwrap(),
            vertex![0.0, 1.0, 0.0].unwrap(),
            vertex![0.25, 0.25, 1.0].unwrap(),
            vertex![0.25, 0.25, -1.0].unwrap(),
        ];
        let tds: Tds<(), (), 3> = TdsBuilder::new(
            &vertices,
            &[vec![0, 1, 3, 4], vec![1, 2, 3, 4], vec![2, 0, 3, 4]],
        )
        .build()
        .unwrap();
        let seeds: Vec<_> = tds.simplex_keys().collect();
        for (minimum, already_spent) in [0, 3, 4]
            .into_iter()
            .flat_map(|min| [(min, false), (min, true)])
        {
            let options = TraceOptions {
                ridge_limit: 1,
                ridge_min_multiplicity: minimum,
                ..Default::default()
            };
            let (error, output) = capture_trace("delaunay::repair::ridge", Level::TRACE, || {
                options.scope(|| {
                    let mut queue_diagnostics = RepairDiagnostics::default();
                    if already_spent && minimum > 3 {
                        // Model a previous larger eligible fan. This fixture's
                        // three-cell star must not claim a sample at four.
                        queue_diagnostics.ridge_debug_emitted = 1;
                    } else if already_spent {
                        debug_ridge_context(
                            &tds,
                            RidgeHandle::from_validated(seeds[0], 0, 1),
                            Some(3),
                            &mut queue_diagnostics,
                            None,
                        );
                    }
                    let outcome = RepairAttemptOutcome {
                        postcondition_required: true,
                        stats: DelaunayRepairStats::default(),
                        ridge_debug_emitted: queue_diagnostics.ridge_debug_emitted,
                        last_applied_flip: None,
                        touched_simplices: SimplexKeyBuffer::new(),
                        used_full_reseed: false,
                    };
                    // The full verifier visits k=2 first and detects this same
                    // violation there. Exercise the k=3 phase directly.
                    let mut queues = RepairQueues::default();
                    seed_repair_queues(
                        &tds,
                        Some(&seeds),
                        &mut queues,
                        &mut DelaunayRepairStats::default(),
                    )
                    .unwrap();
                    let config = RepairAttemptConfig {
                        attempt: 1,
                        queue_order: RepairQueueOrder::Fifo,
                        max_flips_override: None,
                    };
                    verify_postcondition_k3_ridges(
                        &tds,
                        &AdaptiveKernel::new(),
                        &GlobalTopology::DEFAULT.model(),
                        &mut queues.ridge_queue,
                        &config,
                        &mut postcondition_diagnostics(Some(&outcome)),
                        PostconditionMode::Repair,
                        None,
                    )
                    .unwrap_err()
                })
            });
            assert_matches!(error, DelaunayRepairError::PostconditionFailed { reason }
                if matches!(*reason, DelaunayRepairPostconditionFailure::LocalK3Violation { .. }));
            let eligible = minimum <= 3;
            assert_eq!(
                output.matches("global_count=").count(),
                usize::from(eligible),
                "minimum={minimum}, spent={already_spent}: {output}"
            );
            assert_eq!(
                output.contains("limit reached"),
                eligible && already_spent,
                "{output}"
            );
        }
    }

    #[test]
    fn timing_is_opt_in_for_successful_local_repair() {
        let mut untimed = two_triangle_tds();
        let mut timed = untimed.clone();
        let kernel = AdaptiveKernel::new();
        let seeds: Vec<_> = untimed.simplex_keys().collect();
        let before = PHASE_STARTS.get();
        let first = repair_delaunay_local_single_pass(&mut untimed, &kernel, &seeds, 16).unwrap();
        assert_eq!(before, PHASE_STARTS.get());
        let mut timing = LocalRepairPhaseTiming::default();
        let second = repair_delaunay_local_single_pass_timed(
            &mut timed,
            &kernel,
            &seeds,
            16,
            Some(&mut timing),
        )
        .unwrap();
        assert!(PHASE_STARTS.get() - before >= 3 + first.facets_checked);
        assert_eq!(first.facets_checked, second.facets_checked);
        assert_eq!(first.flips_performed, second.flips_performed);
        assert_eq!(snapshot_topology(&untimed), snapshot_topology(&timed));
        untimed.validate().unwrap();
        timed.validate().unwrap();
    }

    #[test]
    fn test_repair_run_full_reseed_preserves_mutation_frontier() {
        let _tracing = test_tracing("warn");
        let tds = two_triangle_tds();
        let local_simplex = tds.simplex_keys().next().unwrap();
        let outcome = RepairAttemptOutcome {
            ridge_debug_emitted: 0,
            postcondition_required: false,
            stats: DelaunayRepairStats::default(),
            last_applied_flip: None,
            touched_simplices: once(local_simplex).collect(),
            used_full_reseed: true,
        };

        let run = repair_run_from_attempt(outcome);

        assert!(run.used_full_reseed);
        assert!(
            tds.simplex_keys().count() > 1,
            "fixture should distinguish local and full frontiers"
        );
        assert_eq!(run.touched_simplices.len(), 1);
        assert_eq!(run.touched_simplices[0], local_simplex);
    }

    #[test]
    fn test_repair_k2_empty_seed_does_not_full_reseed() {
        let _tracing = test_tracing("warn");
        let mut tds = two_triangle_tds();
        let before = snapshot_topology(&tds);
        let kernel = AdaptiveKernel::<f64>::new();
        let config = RepairAttemptConfig {
            attempt: 1,
            queue_order: RepairQueueOrder::Fifo,
            max_flips_override: None,
        };
        let empty_seeds: &[SimplexKey] = &[];

        let topology_model = GlobalTopology::DEFAULT.model();
        let outcome = attempt_k2_repair(
            &mut tds,
            &kernel,
            Some(empty_seeds),
            &topology_model,
            &config,
            None,
        )
        .unwrap();

        assert!(!outcome.used_full_reseed);
        assert_eq!(outcome.stats.facets_checked, 0);
        assert!(outcome.touched_simplices.is_empty());
        assert_eq!(snapshot_topology(&tds), before);
    }

    #[test]
    fn test_repair_queue_k2_local_seed() {
        let _tracing = test_tracing("warn");
        let mut tds = two_triangle_tds();
        let kernel = AdaptiveKernel::<f64>::new();

        let seed_simplex = tds.simplex_keys().next().unwrap();
        let stats = repair_delaunay_with_flips_k2_k3(
            &mut tds,
            &kernel,
            Some(&[seed_simplex]),
            TopologyGuarantee::PLManifold,
            GlobalTopology::DEFAULT,
            None,
        )
        .unwrap();
        assert!(stats.facets_checked > 0);
        assert!(tds.is_valid().is_ok());
    }
}
