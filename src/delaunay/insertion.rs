//! Incremental insertion operations for Delaunay triangulations.
//!
//! This module owns post-construction vertex insertion, insertion-cache
//! maintenance, and policy-controlled local Delaunay repair after insertion.
//!
//! The insertion workflow follows the Bowyer-Watson cavity model \[2]\[3]:
//! point location and cavity identification depend on exact orientation and
//! in-sphere predicates \[1], then the TDS fills the cavity and locally rewires
//! neighbors. Flip-based repair uses regular-triangulation flip theory \[4].
//! Robust fallback rebuilds and fan retriangulation are bounded recovery paths:
//! they still validate with exact predicates where they identify cavities or
//! test in-sphere/Delaunay violations, but their local repair ordering is
//! heuristic and must be followed by topology and Delaunay validation \[5].
//! See `REFERENCES.md` for the numbered bibliography.

#![forbid(unsafe_code)]

use crate::core::algorithms::flips::{
    DelaunayRepairError, DelaunayRepairRun, repair_delaunay_with_flips_k2_k3_run,
};
use crate::core::algorithms::insertion::{
    DelaunayRepairFailureContext, InsertionError, InsertionTopologyValidationContext,
};
use crate::core::collections::spatial_hash_grid::HashGridIndex;
use crate::core::collections::{FastHashSet, SimplexKeyBuffer};
use crate::core::operations::{InsertionOutcome, InsertionStatistics};
use crate::core::tds::{SimplexKey, VertexKey};
use crate::core::traits::data_type::DataType;
use crate::core::vertex::Vertex;
use crate::delaunay_model::DelaunayTriangulation;
use crate::delaunay_rollback::{DelaunayRollbackTransaction, DelaunaySpatialIndexRollback};
use crate::geometry::kernel::Kernel;
use crate::topology::manifold::ManifoldError;
use crate::triangulation::{
    Triangulation,
    insertion::{DetailedInsertionResult, PreparedInsertion},
    validation::{TopologyGuarantee, TriangulationValidationError},
};
use std::env;

fn ridge_link_repair_validation_error(err: ManifoldError) -> InsertionError {
    match TriangulationValidationError::try_from(err) {
        Ok(source) => InsertionError::TopologyValidationFailed {
            context: InsertionTopologyValidationContext::DelaunayRepair,
            source,
        },
        Err(source) => InsertionError::TopologyValidation { source },
    }
}

// =============================================================================
// MUTATION (Requires Numeric Scalar Bounds)
// =============================================================================
//
// Incremental insertion and post-insertion repair/check helpers.
// These require an f64-backed kernel for spatial-index construction,
// Triangulation-layer insertion, and Delaunay repair predicates.

impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D>
where
    K: Kernel<D, Scalar = f64>,
    U: DataType,
    V: DataType,
{
    /// Rejects a transition from the valid empty owner into unpublished bootstrap state.
    const fn ensure_insertion_preserves_owner(&self) -> Result<(), InsertionError> {
        if D > 0 && self.tri.tds.number_of_simplices() == 0 {
            return Err(InsertionError::PublishedOwnerBootstrapRequiresBuilder { dimension: D });
        }
        Ok(())
    }

    /// Lazily seeds the spatial index from existing vertices so incremental
    /// insertion can start from deserialized or manually constructed TDS state.
    fn ensure_spatial_index_seeded(&mut self) -> Result<(), InsertionError> {
        if self.spatial_index.is_some() {
            return Ok(());
        }

        let duplicate_tolerance = 1e-10_f64;
        let mut index = HashGridIndex::try_new(duplicate_tolerance)?;

        for (vkey, vertex) in self.tri.tds.vertices() {
            index.insert_vertex(vkey, vertex.point().coords());
        }

        self.spatial_index = Some(index);
        Ok(())
    }

    /// Runs a Delaunay insertion operation with the rollback policy used by
    /// post-insertion repair/check failures.
    fn with_post_insertion_rollback<T>(
        &mut self,
        operation: impl FnOnce(
            &mut DelaunayRollbackTransaction<'_, K, U, V, D>,
        ) -> Result<T, InsertionError>,
    ) -> Result<T, InsertionError> {
        let mut transaction =
            DelaunayRollbackTransaction::begin(self, DelaunaySpatialIndexRollback::Invalidate);
        match operation(&mut transaction) {
            Ok(value) => {
                transaction.commit();
                Ok(value)
            }
            Err(error) => {
                transaction.rollback();
                Err(error)
            }
        }
    }

    /// Prepares derived geometry and rejects unchanged duplicates before any
    /// owner-level rollback journal is opened.
    fn prepare_insertion(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> (PreparedInsertion<U, D>, Option<DetailedInsertionResult>) {
        let hint = self.insertion_state.last_inserted_simplex;
        let prepared = self
            .tri
            .prepare_insertion(vertex, hint, self.spatial_index.as_mut());
        let mut prepared = prepared;
        let skipped = self
            .tri
            .duplicate_skip(&mut prepared, self.spatial_index.as_ref());
        (prepared, skipped)
    }

    /// Runs a prepared Levels 3–4 insertion against the Delaunay owner's
    /// existing rollback journal while keeping its detached spatial index
    /// synchronized.
    fn insert_prepared_in_rollback_window(
        transaction: &mut DelaunayRollbackTransaction<'_, K, U, V, D>,
        prepared: PreparedInsertion<U, D>,
    ) -> Result<DetailedInsertionResult, InsertionError> {
        let mut spatial_index = {
            let delaunay = transaction.delaunay_mut();
            delaunay.spatial_index.take()
        };

        let result = Triangulation::<K, U, V, D>::insert_prepared_detailed_in_rollback_window(
            transaction,
            prepared,
            None,
            0,
            spatial_index.as_mut(),
            None,
        );
        transaction.delaunay_mut().spatial_index = spatial_index;
        result
    }

    /// Inserts a vertex into an already full-dimensional Delaunay triangulation.
    ///
    /// An insertion retry may perturb the coordinates while preserving the
    /// vertex UUID and payload. Check the stored point if exact input coordinates
    /// are required.
    ///
    /// Use [`DelaunayIncrementalBuilder`](crate::incremental_builder::DelaunayIncrementalBuilder)
    /// to incrementally construct a triangulation from empty. A published owner
    /// may be the valid empty complex, but it never exposes a partial bootstrap
    /// containing vertices without a maximal simplex.
    ///
    /// If post-insertion Delaunay repair or validation fails, the failed insertion is rolled
    /// back before this method returns the error.
    ///
    /// # Algorithm
    /// 1. Reject duplicate coordinates or identity.
    /// 2. Locate the containing simplex or visible hull facets.
    /// 3. Find the conflict region whose circumspheres contain the point.
    /// 4. Extract the cavity boundary and create replacement simplices.
    /// 5. Wire neighbors and remove superseded simplices.
    /// 6. Repair or validate the Delaunay postcondition and commit; otherwise roll back.
    ///
    /// # Errors
    /// Returns error if:
    /// - Insertion is attempted on a published empty owner rather than through an incremental builder
    /// - Duplicate UUID detected
    /// - The point has an unsupported degenerate location. Exact points on a 2D
    ///   boundary edge are supported through a checked edge split; other
    ///   edge/facet locations can return `UnsupportedDegenerateLocation`.
    /// - Spatial index construction fails while seeding duplicate-detection and locate hints
    /// - Conflict region computation fails
    /// - Cavity boundary extraction fails
    /// - Cavity filling or neighbor wiring fails
    ///
    /// Note: Points outside the convex hull are handled automatically via hull extension.
    ///
    /// # Examples
    ///
    /// Incremental construction from empty uses the incremental builder API:
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayIncrementalBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// // Start with empty triangulation
    /// let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
    ///     DelaunayIncrementalBuilder::new();
    /// assert_eq!(dt.number_of_vertices(), 0);
    /// assert_eq!(dt.number_of_simplices(), 0);
    ///
    /// // Insert vertices one by one - bootstrap phase (no simplices yet)
    /// dt.insert_vertex(vertex![0.0, 0.0, 0.0]?)?;
    /// dt.insert_vertex(vertex![1.0, 0.0, 0.0]?)?;
    /// dt.insert_vertex(vertex![0.0, 1.0, 0.0]?)?;
    /// assert_eq!(dt.number_of_vertices(), 3);
    /// assert_eq!(dt.number_of_simplices(), 0); // Still no simplices
    ///
    /// // 4th vertex triggers initial simplex creation
    /// dt.insert_vertex(vertex![0.0, 0.0, 1.0]?)?;
    /// assert_eq!(dt.number_of_vertices(), 4);
    /// assert_eq!(dt.number_of_simplices(), 1); // First simplex created!
    ///
    /// // Further insertions use cavity-based algorithm
    /// dt.insert_vertex(vertex![0.2, 0.2, 0.2]?)?;
    /// assert_eq!(dt.number_of_vertices(), 5);
    /// assert!(dt.number_of_simplices() > 1);
    /// let dt = dt.finish().map_err(delaunay::RefinementError::into_reason)?;
    /// assert!(dt.validate().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Using batch construction (traditional approach):
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// // Create initial triangulation with 5 vertices (4-simplex)
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.number_of_vertices(), 5);
    ///
    /// // Insert additional interior vertex
    /// dt.insert_vertex(vertex![0.2, 0.2, 0.2, 0.2]?)?;
    /// assert_eq!(dt.number_of_vertices(), 6);
    /// assert!(dt.number_of_simplices() > 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert_vertex(&mut self, vertex: Vertex<U, D>) -> Result<VertexKey, InsertionError> {
        self.ensure_insertion_preserves_owner()?;
        self.ensure_spatial_index_seeded()?;
        let (prepared, skipped) = self.prepare_insertion(vertex);
        if let Some(DetailedInsertionResult {
            outcome: InsertionOutcome::Skipped { error },
            ..
        }) = skipped
        {
            return Err(error);
        }

        // Fully delegate to Triangulation layer
        // Triangulation handles:
        // - Manifold maintenance (conflict simplices, cavity, repairs)
        // - Bootstrap and initial simplex
        // - Location and conflict region computation
        //
        // DelaunayTriangulation adds:
        // - Kernel (provides in-sphere predicate for Delaunay property)
        // - Hint caching for performance
        // - Post-insertion Delaunay repair and/or validation
        //
        // Transactional guard: post-steps (flip repair and/or global Delaunay checks) can fail.
        // If they do, rollback to leave the triangulation unchanged.
        self.with_post_insertion_rollback(|transaction| {
            let insert_detail = Self::insert_prepared_in_rollback_window(transaction, prepared)?;
            let repair_seed_simplices = insert_detail.repair_seed_simplices;
            let delaunay_repair_required = insert_detail.delaunay_repair_required;

            match insert_detail.outcome {
                InsertionOutcome::Inserted {
                    vertex_key: v_key,
                    hint,
                } => {
                    let delaunay = transaction.delaunay_mut();
                    delaunay.insertion_state.last_inserted_simplex = hint;
                    delaunay.insertion_state.delaunay_repair_insertion_count = delaunay
                        .insertion_state
                        .delaunay_repair_insertion_count
                        .saturating_add(1);
                    if delaunay_repair_required {
                        delaunay.maybe_repair_after_insertion(
                            v_key,
                            hint,
                            &repair_seed_simplices,
                        )?;
                    }
                    delaunay.maybe_check_after_insertion()?;
                    Ok(v_key)
                }
                InsertionOutcome::Skipped { error } => Err(error),
            }
        })
    }

    /// Insert a vertex and return the insertion outcome plus statistics.
    ///
    /// This is a convenience wrapper around the triangulation-layer insertion-with-statistics
    /// implementation that also updates the internal `insertion_state.last_inserted_simplex` hint cache.
    /// Unlike [`insert_best_effort_with_statistics`](Self::insert_best_effort_with_statistics),
    /// skipped insertions are reported as [`InsertionError`] values so callers using `?`
    /// cannot accidentally ignore a duplicate or retry-exhausted degeneracy.
    /// If post-insertion Delaunay repair or validation fails, the failed insertion is rolled
    /// back before this method returns the error.
    ///
    /// # Errors
    ///
    /// Returns [`InsertionError`] for structural failures, duplicate coordinates,
    /// retryable geometric degeneracies that exhaust all attempts, and spatial
    /// index construction failures while seeding duplicate-detection and locate hints.
    /// A published empty owner also rejects insertion because bootstrap state
    /// belongs to [`DelaunayIncrementalBuilder`](crate::incremental_builder::DelaunayIncrementalBuilder).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder,
    /// };
    /// use delaunay::prelude::insertion::{InsertionError, InsertionOutcome};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     delaunay::vertex![0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let vertex = delaunay::vertex![0.25, 0.25]?;
    /// let (outcome, stats) = dt.insert_with_statistics(vertex)?;
    ///
    /// assert!(stats.success());
    /// std::assert_matches!(outcome, InsertionOutcome::Inserted { .. });
    ///
    /// let duplicate_vertex = delaunay::vertex![0.25, 0.25]?;
    /// let duplicate = dt.insert_with_statistics(duplicate_vertex);
    /// std::assert_matches!(
    ///     duplicate,
    ///     Err(InsertionError::DuplicateCoordinates { .. })
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert_with_statistics(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<(InsertionOutcome, InsertionStatistics), InsertionError> {
        match self.insert_best_effort_with_statistics(vertex)? {
            (outcome @ InsertionOutcome::Inserted { .. }, stats) => Ok((outcome, stats)),
            (InsertionOutcome::Skipped { error }, _stats) => Err(error),
        }
    }

    /// Insert a vertex and return telemetry even when the vertex is skipped.
    ///
    /// This best-effort API is intended for diagnostics, bulk-style ingestion,
    /// and workloads that deliberately continue after duplicate coordinates or
    /// retry-exhausted geometric degeneracies. A skipped insertion returns
    /// `Ok((InsertionOutcome::Skipped { .. }, stats))`; the triangulation is
    /// left unchanged for that vertex. If post-insertion Delaunay repair or
    /// validation fails, the failed insertion is rolled back before this method
    /// returns the error.
    ///
    /// # Errors
    ///
    /// Returns [`InsertionError`] for non-skip structural failures that cannot
    /// be represented as an [`InsertionOutcome::Skipped`] value, including
    /// spatial index construction failures while seeding duplicate-detection
    /// and locate hints. A published empty owner also rejects insertion because
    /// bootstrap state belongs to
    /// [`DelaunayIncrementalBuilder`](crate::incremental_builder::DelaunayIncrementalBuilder).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    /// use delaunay::prelude::insertion::InsertionOutcome;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     delaunay::vertex![0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let (outcome, stats) = dt
    ///     .insert_best_effort_with_statistics(delaunay::vertex![0.25, 0.25]?)?;
    ///
    /// assert!(stats.success());
    /// std::assert_matches!(outcome, InsertionOutcome::Inserted { .. });
    ///
    /// let vertices_before_duplicate = dt.number_of_vertices();
    /// let (duplicate_outcome, duplicate_stats) = dt
    ///     .insert_best_effort_with_statistics(delaunay::vertex![0.25, 0.25]?)?;
    ///
    /// std::assert_matches!(duplicate_outcome, InsertionOutcome::Skipped { .. });
    /// assert!(duplicate_stats.skipped_duplicate());
    /// assert_eq!(dt.number_of_vertices(), vertices_before_duplicate);
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert_best_effort_with_statistics(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<(InsertionOutcome, InsertionStatistics), InsertionError> {
        self.ensure_insertion_preserves_owner()?;
        self.ensure_spatial_index_seeded()?;
        let (prepared, skipped) = self.prepare_insertion(vertex);
        if let Some(skipped) = skipped {
            return Ok((skipped.outcome, skipped.stats));
        }

        // Transactional guard: post-steps (flip repair and/or global Delaunay checks) can fail.
        // If they do, rollback to leave the triangulation unchanged.
        self.with_post_insertion_rollback(|transaction| {
            let insert_detail = Self::insert_prepared_in_rollback_window(transaction, prepared)?;
            let stats = insert_detail.stats;
            let repair_seed_simplices = insert_detail.repair_seed_simplices;
            let delaunay_repair_required = insert_detail.delaunay_repair_required;

            let outcome = match insert_detail.outcome {
                InsertionOutcome::Inserted { vertex_key, hint } => {
                    let delaunay = transaction.delaunay_mut();
                    delaunay.insertion_state.last_inserted_simplex = hint;
                    delaunay.insertion_state.delaunay_repair_insertion_count = delaunay
                        .insertion_state
                        .delaunay_repair_insertion_count
                        .saturating_add(1);
                    if delaunay_repair_required {
                        delaunay.maybe_repair_after_insertion(
                            vertex_key,
                            hint,
                            &repair_seed_simplices,
                        )?;
                    }
                    delaunay.maybe_check_after_insertion()?;
                    InsertionOutcome::Inserted {
                        vertex_key,
                        hint: delaunay.insertion_state.last_inserted_simplex,
                    }
                }
                other @ InsertionOutcome::Skipped { .. } => other,
            };

            Ok((outcome, stats))
        })
    }

    /// Keeps the default insertion path on the same repair helper as capped
    /// debug and heuristic paths.
    fn maybe_repair_after_insertion(
        &mut self,
        vertex_key: VertexKey,
        hint: Option<SimplexKey>,
        extra_seed_simplices: &[SimplexKey],
    ) -> Result<(), InsertionError> {
        self.maybe_repair_after_insertion_capped(vertex_key, hint, extra_seed_simplices, None)
    }

    /// Like [`maybe_repair_after_insertion`](Self::maybe_repair_after_insertion) but
    /// forwards an optional per-attempt flip cap to the underlying repair functions.
    ///
    /// `extra_seed_simplices` widens the local repair frontier beyond the inserted vertex
    /// star. This is used when cavity reduction shrinks simplices out of the conflict
    /// region: those simplices stay in the triangulation and may still need a local
    /// Delaunay revisit even though they are no longer adjacent to the new vertex.
    pub(crate) fn maybe_repair_after_insertion_capped(
        &mut self,
        vertex_key: VertexKey,
        hint: Option<SimplexKey>,
        extra_seed_simplices: &[SimplexKey],
        max_flips: Option<usize>,
    ) -> Result<(), InsertionError> {
        let topology = self.tri.topology_guarantee();
        let insertion_count = self.insertion_state.delaunay_repair_insertion_count;
        if self.tri.tds.number_of_simplices() == 0 {
            return Ok(());
        }
        if !self.should_run_delaunay_repair_for(topology, insertion_count) {
            return self
                .is_valid_delaunay()
                .map_err(|source| InsertionError::DelaunayValidationFailed { source });
        }

        // Prefer the merged local frontier when we have one; otherwise fall back to the
        // validated locate hint so repair can still start from the inserted star.
        let seed_simplices =
            self.collect_local_repair_seed_simplices(vertex_key, extra_seed_simplices);
        let hint_seed = hint.and_then(|ck| {
            if !self.tri.tds.contains_simplex(ck) {
                if env::var_os("DELAUNAY_REPAIR_TRACE").is_some() {
                    tracing::debug!(
                        "[repair] insertion seed hint missing (simplex={ck:?}={vertex_key:?})"
                    );
                }
                return None;
            }

            let contains_vertex = self
                .tri
                .tds
                .simplex(ck)
                .is_some_and(|simplex| simplex.contains_vertex(vertex_key));
            if !contains_vertex && env::var_os("DELAUNAY_REPAIR_TRACE").is_some() {
                tracing::debug!(
                    "[repair] insertion seed hint does not contain vertex (simplex={ck:?}={vertex_key:?})"
                );
            }

            contains_vertex.then_some(ck)
        });

        let seed_ref = if seed_simplices.is_empty() {
            hint_seed.as_ref().map(std::slice::from_ref)
        } else {
            Some(seed_simplices.as_slice())
        };

        // This repair-local transaction is a deliberate savepoint distinct from
        // the outer Delaunay transaction. The outer snapshot is pre-insertion;
        // FIFO/LIFO repair retries must restore this post-insertion state.
        let repair_result = {
            self.invalidate_locate_hint_cache();
            let global_topology = self.tri.global_topology();
            let (tds, kernel) = (&mut self.tri.tds, &self.tri.kernel);
            repair_delaunay_with_flips_k2_k3_run(
                tds,
                kernel,
                seed_ref,
                topology,
                global_topology,
                max_flips,
            )
        };

        self.finish_primary_insertion_repair(repair_result, seed_ref, topology, max_flips)
    }

    fn finish_primary_insertion_repair(
        &mut self,
        repair_result: Result<DelaunayRepairRun, DelaunayRepairError>,
        seed_simplices: Option<&[SimplexKey]>,
        topology: TopologyGuarantee,
        max_flips: Option<usize>,
    ) -> Result<(), InsertionError> {
        match repair_result {
            Ok(run) => {
                self.validate_ridge_links_after_repair(topology, &run)?;
            }
            Err(
                e @ (DelaunayRepairError::NonConvergent { .. }
                | DelaunayRepairError::PostconditionFailed { .. }
                | DelaunayRepairError::VerificationFailed { .. }),
            ) => {
                // Robust fallback: retry with `RobustKernel` which guarantees exact
                // predicate evaluation without promising convergence of flips.
                //
                // If the robust pass also fails, return an error so the
                // insertion transaction can roll back. Batch workflows that
                // start from a Levels 1–4 value can opt into rebuild fallback
                // through the consuming `delaunayize` conversion.
                let robust_run = self
                    .repair_delaunay_with_flips_robust_run(seed_simplices, max_flips)
                    .map_err(|robust_err| InsertionError::DelaunayRepairFailed {
                        source: Box::new(robust_err),
                        context: DelaunayRepairFailureContext::LocalRepairRobustFallback {
                            initial: Box::new(e),
                        },
                    })?;
                self.validate_ridge_links_after_repair(topology, &robust_run)?;
            }
            Err(e) => {
                return Err(InsertionError::DelaunayRepairFailed {
                    source: Box::new(e),
                    context: DelaunayRepairFailureContext::LocalRepairNonRecoverable,
                });
            }
        }

        // Flip-based repair mutates simplex orderings; restore canonical positive geometric
        // orientation before exposing the updated triangulation state.
        self.tri.normalize_and_promote_positive_orientation()?;
        self.tri
            .validate_geometric_simplex_orientation()
            .map_err(|source| InsertionError::OrientationValidationFailed { source })?;
        Ok(())
    }

    /// Validates PL ridge links after a repair pass that actually performed flips.
    ///
    /// Ridge-link topology only changes where flips created replacement simplices,
    /// so validation follows that mutation frontier even if the repair queues
    /// were seeded from the full triangulation.  If a repair reports flips
    /// without a mutation frontier, fall back to a full simplex list defensively.
    fn validate_ridge_links_after_repair(
        &self,
        topology: TopologyGuarantee,
        run: &DelaunayRepairRun,
    ) -> Result<(), InsertionError> {
        if !topology.requires_ridge_links() || run.stats.flips_performed == 0 {
            return Ok(());
        }

        if !run.touched_simplices.is_empty() {
            if run.used_full_reseed && env::var_os("DELAUNAY_REPAIR_TRACE").is_some() {
                tracing::debug!(
                    "[repair] validating ridge links on {} flip-created simplices after full reseed",
                    run.touched_simplices.len()
                );
            }
            return self
                .validate_ridge_links_for_simplices(run.touched_simplices.iter().copied())
                .map_err(ridge_link_repair_validation_error);
        }

        self.validate_ridge_links_for_simplices(self.simplices().map(|(key, _)| key))
            .map_err(ridge_link_repair_validation_error)
    }

    /// Merge the inserted vertex star with any simplices that cavity reduction touched and
    /// left in place. Stale simplices are ignored so callers can pass raw cavity-trace sets.
    fn collect_local_repair_seed_simplices(
        &self,
        vertex_key: VertexKey,
        extra_seed_simplices: &[SimplexKey],
    ) -> SimplexKeyBuffer {
        let mut seen: FastHashSet<SimplexKey> = FastHashSet::default();
        let mut seed_simplices = SimplexKeyBuffer::new();

        // Keep the inserted vertex star first because it is the hottest local region and
        // the best chance of fixing ordinary post-insertion violations cheaply.
        for simplex_key in self.tri.adjacent_simplices(vertex_key) {
            if seen.insert(simplex_key) {
                seed_simplices.push(simplex_key);
            }
        }

        // Then widen the frontier with simplices touched by cavity shaping that survived in
        // the triangulation; deduping here lets callers pass raw trace buffers safely.
        for &simplex_key in extra_seed_simplices {
            if self.tri.tds.contains_simplex(simplex_key) && seen.insert(simplex_key) {
                seed_simplices.push(simplex_key);
            }
        }

        seed_simplices
    }

    /// A local cavity only certifies complete Euclidean point sets. Explicit
    /// connectivity can have distant conflicts across a nonconvex boundary.
    pub(crate) fn maybe_check_after_insertion(&self) -> Result<(), InsertionError> {
        if self.tri.tds.number_of_simplices() == 0 {
            return Ok(());
        }

        let policy = self.insertion_state.delaunay_check_policy;
        let insertion_count = self.insertion_state.delaunay_repair_insertion_count;
        let needs_global_certificate = self.global_topology().is_euclidean()
            && !self.euclidean_report_domain.supports_local_certificate();
        if !needs_global_certificate && !policy.should_check(insertion_count) {
            return Ok(());
        }

        self.is_valid_delaunay()
            .map_err(|e| InsertionError::DelaunayValidationFailed { source: e })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::algorithms::flips::{
        DelaunayRepairDiagnostics, DelaunayRepairStats, RepairQueueOrder,
    };
    use crate::core::simplex::Simplex;
    use crate::core::tds::{Tds, TdsError};
    use crate::delaunay_test_support::init_tracing;
    use crate::draft::DelaunayTriangulationDraft;
    use crate::flips::BistellarFlips;
    use crate::geometry::kernel::{AdaptiveKernel, ExactPredicates, RobustKernel};
    use crate::geometry::point::Point;
    use crate::geometry::traits::coordinate::CoordinateConversionError;
    use crate::incremental_builder::DelaunayIncrementalBuilder;
    use crate::prelude::construction::DelaunayTriangulationBuilder;
    use crate::repair::{DelaunayCheckPolicy, DelaunayRepairPolicy};
    use crate::topology::traits::topological_space::GlobalTopology;
    use crate::vertex;
    use slotmap::KeyData;
    use std::assert_matches;
    use std::iter::once;
    use std::sync::Arc;

    fn explicit_disk(
        coords: &[[f64; 2]],
        simplices: &[Vec<usize>],
    ) -> DelaunayTriangulation<RobustKernel<f64>, (), (), 2> {
        let vertices: Vec<Vertex<(), 2>> = coords
            .iter()
            .map(|&coords| vertex!(coords).unwrap())
            .collect();
        DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, simplices)
            .unwrap()
            .topology_guarantee(TopologyGuarantee::PLManifold)
            .build_with_kernel(&RobustKernel::new())
            .unwrap()
    }

    #[test]
    fn insertion_on_nonconvex_disk_rejects_disconnected_conflict_atomically() {
        // The first and last triangles conflict. Their only shared vertex is
        // the origin, so the connected cavity cannot cover both.
        let mut dt = explicit_disk(
            &[
                [0., 0.],
                [1., 0.],
                [1., 0.25],
                [0., 1.],
                [-1., 0.],
                [0., -1.],
            ],
            &[vec![0, 2, 3], vec![0, 3, 4], vec![0, 4, 5], vec![0, 5, 1]],
        );
        dt.validate().unwrap();
        let before = dt.tri.tds.generation();
        let keys: Vec<_> = dt.simplices().map(|(key, _)| key).collect();
        for stats in [false, true] {
            let point = vertex![0.25, 0.125].unwrap();
            let result = if stats {
                dt.insert_with_statistics(point).map(|_| ())
            } else {
                dt.insert_vertex(point).map(|_| ())
            };
            assert_matches!(result, Err(InsertionError::DelaunayValidationFailed { .. }));
            assert_eq!(dt.tri.tds.generation(), before);
            assert_eq!(dt.number_of_vertices(), 6);
            assert!(keys.iter().copied().eq(dt.simplices().map(|(key, _)| key)));
            dt.validate().unwrap();
        }
    }

    #[test]
    fn insertion_after_duplicate_has_the_same_admission() {
        for skipped in [false, true] {
            let mut dt = explicit_disk(&[[0., 0.], [10., 0.], [0., 10.]], &[vec![0, 1, 2]]);
            if skipped {
                let (outcome, _) = dt
                    .insert_best_effort_with_statistics(vertex![0., 0.].unwrap())
                    .unwrap();
                assert_matches!(
                    outcome,
                    InsertionOutcome::Skipped {
                        error: InsertionError::DuplicateCoordinates { .. }
                    }
                );
            }
            dt.insert_vertex(vertex![5e-10, 5e-10].unwrap()).unwrap();
            dt.validate().unwrap();
        }
    }

    #[test]
    fn insertion_boundary_split_returns_only_live_hints() {
        let mut dt = explicit_disk(
            &[[-1., 0.], [1., 0.], [0., 0.5], [-1., 0.25], [1., 0.25]],
            &[vec![0, 1, 2], vec![0, 2, 3], vec![1, 4, 2]],
        );
        let (outcome, _) = dt.insert_with_statistics(vertex![0., 0.].unwrap()).unwrap();
        let InsertionOutcome::Inserted { vertex_key, hint } = outcome else {
            panic!("boundary midpoint should be inserted");
        };
        dt.validate().unwrap();
        if let Some(key) = hint {
            assert!(dt.tri.tds.simplex(key).unwrap().contains_vertex(vertex_key));
        }
    }

    #[derive(Clone)]
    struct FailingMidpointKernel;

    impl Kernel<2> for FailingMidpointKernel {
        type Scalar = f64;

        fn orientation(&self, points: &[Point<2>]) -> Result<i32, CoordinateConversionError> {
            AdaptiveKernel::new().orientation(points)
        }

        fn in_sphere(
            &self,
            points: &[Point<2>],
            query: &Point<2>,
        ) -> Result<i32, CoordinateConversionError> {
            if points
                .iter()
                .chain(once(query))
                .any(|p| p.coords().iter().all(|&x| x == 0.0))
            {
                return Err(CoordinateConversionError::UnsupportedMatrixDimension {
                    requested: 3,
                    max: 2,
                });
            }
            AdaptiveKernel::new().in_sphere(points, query)
        }
    }

    impl ExactPredicates<2> for FailingMidpointKernel {}

    #[test]
    fn insertion_boundary_split_recovers_inconclusive_predicates() {
        let vertices = [
            vertex![-1., 0.].unwrap(),
            vertex![1., 0.].unwrap(),
            vertex![0., 0.5].unwrap(),
            vertex![-1., 0.25].unwrap(),
            vertex![1., 0.25].unwrap(),
        ];
        let mut dt = DelaunayTriangulationBuilder::try_from_vertices_and_simplices(
            &vertices,
            &[vec![0, 1, 2], vec![0, 2, 3], vec![1, 4, 2]],
        )
        .unwrap()
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .build_with_kernel(&FailingMidpointKernel)
        .unwrap();
        dt.insert_vertex(vertex![0., 0.].unwrap()).unwrap();
        dt.validate().unwrap();
    }

    #[must_use]
    fn synthetic_nonconvergent_error() -> DelaunayRepairError {
        DelaunayRepairError::NonConvergent {
            max_flips: 0,
            diagnostics: Box::new(DelaunayRepairDiagnostics {
                facets_checked: 0,
                flips_performed: 0,
                max_queue_len: 0,
                ambiguous_predicates: 0,
                ambiguous_predicate_samples: Vec::new(),
                predicate_failures: 0,
                cycle_detections: 0,
                cycle_signature_samples: Vec::new(),
                attempt: 0,
                queue_order: RepairQueueOrder::Fifo,
            }),
        }
    }

    #[test]
    fn test_ridge_link_repair_validation_error_routes_tds_errors_to_tds_layer() {
        let tds_err = TdsError::InconsistentDataStructure {
            message: "unit test".to_string(),
        };

        match ridge_link_repair_validation_error(ManifoldError::Tds {
            source: tds_err.clone(),
        }) {
            InsertionError::TopologyValidation { source } => assert_eq!(source, tds_err),
            other => panic!("expected TopologyValidation, got {other:?}"),
        }
    }

    #[test]
    fn test_ridge_link_repair_validation_error_routes_manifold_errors_to_triangulation_layer() {
        let ridge_key = 0x1234_u64;
        let error = ridge_link_repair_validation_error(ManifoldError::BoundaryRidgeMultiplicity {
            ridge_key,
            boundary_facet_count: 3,
        });

        match error {
            InsertionError::TopologyValidationFailed { context, source } => {
                assert_eq!(context, InsertionTopologyValidationContext::DelaunayRepair);
                assert_matches!(
                    source,
                    TriangulationValidationError::BoundaryRidgeMultiplicity {
                        ridge_key: observed_ridge_key,
                        boundary_facet_count: 3
                    } if observed_ridge_key == ridge_key
                );
            }
            other => panic!("expected TopologyValidationFailed, got {other:?}"),
        }
    }

    #[test]
    fn test_insert_single_interior_point_2d() {
        init_tracing();
        let vertices = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];

        let mut dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        assert_eq!(dt.number_of_vertices(), 3);
        assert_eq!(dt.number_of_simplices(), 1);

        let v_key = dt.insert_vertex(vertex![0.3, 0.3].unwrap()).unwrap();

        // Verify insertion succeeded
        assert_eq!(dt.number_of_vertices(), 4);
        assert_eq!(dt.number_of_simplices(), 3);

        // Verify the returned key can access the vertex
        assert!(dt.tri.tds.vertex(v_key).is_some());
    }

    #[test]
    fn test_insert_multiple_sequential_points_2d() {
        init_tracing();
        let vertices = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];

        let mut dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Insert 3 interior points sequentially
        dt.insert_vertex(vertex![0.3, 0.3].unwrap()).unwrap();
        assert_eq!(dt.number_of_vertices(), 4);

        dt.insert_vertex(vertex![0.5, 0.2].unwrap()).unwrap();
        assert_eq!(dt.number_of_vertices(), 5);

        dt.insert_vertex(vertex![0.2, 0.5].unwrap()).unwrap();
        assert_eq!(dt.number_of_vertices(), 6);

        // All vertices should be present
        assert!(dt.number_of_simplices() > 1);
    }

    #[test]
    fn test_insert_multiple_sequential_points_3d() {
        init_tracing();
        let vertices = vec![
            vertex![0.0, 0.0, 0.0].unwrap(),
            vertex![1.0, 0.0, 0.0].unwrap(),
            vertex![0.0, 1.0, 0.0].unwrap(),
            vertex![0.0, 0.0, 1.0].unwrap(),
        ];

        let mut dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Insert 3 interior points sequentially (well inside the tetrahedron)
        dt.insert_vertex(vertex![0.1, 0.1, 0.1].unwrap()).unwrap();
        assert_eq!(dt.number_of_vertices(), 5);

        dt.insert_vertex(vertex![0.15, 0.15, 0.1].unwrap()).unwrap();
        assert_eq!(dt.number_of_vertices(), 6);

        dt.insert_vertex(vertex![0.1, 0.15, 0.15].unwrap()).unwrap();
        assert_eq!(dt.number_of_vertices(), 7);

        assert!(dt.number_of_simplices() > 1);
    }

    #[test]
    fn test_insert_updates_last_inserted_simplex() {
        init_tracing();
        let vertices = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];

        let mut dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        dt.insertion_state.delaunay_repair_policy = DelaunayRepairPolicy::Never;

        // Initially no last_inserted_simplex
        assert!(dt.insertion_state.last_inserted_simplex.is_none());

        // After insertion, should have a cached simplex
        dt.insert_vertex(vertex![0.3, 0.3].unwrap()).unwrap();
        assert!(dt.insertion_state.last_inserted_simplex.is_some());
    }

    #[test]
    fn verified_empty_owner_rejects_bootstrap_without_mutation() {
        let mut dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayIncrementalBuilder::new().finish().unwrap();
        let owner_before = dt.tri.tds.topology_owner_id();
        let generation_before = dt.tri.tds.generation();
        let insertion_count_before = dt.insertion_state.delaunay_repair_insertion_count;

        let error = dt.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap_err();
        assert_eq!(
            error,
            InsertionError::PublishedOwnerBootstrapRequiresBuilder { dimension: 2 }
        );
        assert!(!error.is_retryable());

        let best_effort_error = dt
            .insert_best_effort_with_statistics(vertex![1.0, 0.0].unwrap())
            .unwrap_err();
        assert_eq!(
            best_effort_error,
            InsertionError::PublishedOwnerBootstrapRequiresBuilder { dimension: 2 }
        );

        assert_eq!(dt.tri.tds.topology_owner_id(), owner_before);
        assert_eq!(dt.tri.tds.generation(), generation_before);
        assert_eq!(
            dt.insertion_state.delaunay_repair_insertion_count,
            insertion_count_before
        );
        assert_eq!(dt.number_of_vertices(), 0);
        assert_eq!(dt.number_of_simplices(), 0);
        assert!(dt.validate().is_ok());
    }

    /// When primary repair returns `NonConvergent`, the result handler should
    /// run the robust fallback without invalidating the spatial index.
    #[test]
    fn test_primary_insertion_repair_result_uses_robust_fallback() {
        init_tracing();
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];
        let mut dt: DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        let inserted_key = dt.insert_vertex(vertex![0.5, 0.5].unwrap()).unwrap();
        let topology = dt.topology_guarantee();
        dt.finish_primary_insertion_repair(
            Err(synthetic_nonconvergent_error()),
            None,
            topology,
            None,
        )
        .expect("robust fallback should recover from primary non-convergence");
        let spatial_index = dt
            .spatial_index
            .as_ref()
            .expect("topology-only repair should preserve the duplicate-detection index");
        let mut found_inserted_key = false;
        assert!(
            spatial_index.for_each_candidate_vertex_key(&[0.5, 0.5], |candidate| {
                found_inserted_key |= candidate == inserted_key;
                true
            })
        );
        assert!(found_inserted_key);
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn pseudomanifold_inadmissible_repair_rejects_and_rolls_back_level5_violation() {
        init_tracing();
        let vertices = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![4.0, 0.0].unwrap(),
            vertex![4.0, 2.0].unwrap(),
            vertex![1.0, 2.0].unwrap(),
        ];
        let mut dt: DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        dt.insertion_state.delaunay_repair_policy = DelaunayRepairPolicy::EveryInsertion;

        dt.validate().expect("fixture must satisfy Levels 1-5");
        let topology_before = serde_json::to_value(&dt.tri.tds).unwrap();
        let identity_before = Arc::clone(dt.tri.tds.identity());
        let generation_before = dt.tri.tds.generation();
        let vertex_keys_before: Vec<_> = dt
            .vertices()
            .map(|(key, vertex)| (key, vertex.incident_simplex()))
            .collect();
        let simplex_keys_before: Vec<_> = dt.simplices().map(|(key, _)| key).collect();
        let configuration_before = (
            dt.tri.topology_guarantee,
            dt.tri.global_topology,
            dt.tri.validation_policy,
        );
        let provenance_before = dt.tri.topology_construction_provenance;
        let report_domain_before = dt.euclidean_report_domain;
        let insertion_state_before = dt.insertion_state;

        let facet = dt
            .tri
            .facets()
            .map(|facet| facet.expect("quadrilateral fixture facets should be valid"))
            .find(|facet| {
                facet
                    .simplex()
                    .neighbor_key(usize::from(facet.facet_index()))
                    .flatten()
                    .is_some()
            })
            .expect("quadrilateral fixture should have an interior facet")
            .handle();
        let vertex_key = dt.vertices().next().unwrap().0;

        let result = dt.with_post_insertion_rollback(|transaction| {
            let delaunay = transaction.delaunay_mut();
            delaunay
                .tri
                .flip_k2(facet)
                .expect("opposite quadrilateral diagonal should be realizable");
            delaunay
                .try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
                .unwrap();
            assert!(
                !delaunay
                    .tri
                    .delaunay_violation_report(None)
                    .expect("Level 5 witness scan should succeed")
                    .is_valid()
            );
            delaunay.maybe_repair_after_insertion_capped(vertex_key, None, &[], None)
        });

        assert_matches!(result, Err(InsertionError::DelaunayValidationFailed { .. }));
        assert_eq!(
            (
                dt.tri.topology_guarantee,
                dt.tri.global_topology,
                dt.tri.validation_policy
            ),
            configuration_before
        );
        assert_eq!(serde_json::to_value(&dt.tri.tds).unwrap(), topology_before);
        assert!(Arc::ptr_eq(dt.tri.tds.identity(), &identity_before));
        assert_eq!(dt.tri.tds.generation(), generation_before);
        assert_eq!(
            dt.vertices()
                .map(|(key, vertex)| (key, vertex.incident_simplex()))
                .collect::<Vec<_>>(),
            vertex_keys_before
        );
        let simplex_keys_after: Vec<_> = dt.simplices().map(|(key, _)| key).collect();
        assert_eq!(simplex_keys_after, simplex_keys_before);
        assert_eq!(dt.tri.topology_construction_provenance, provenance_before);
        assert_eq!(dt.euclidean_report_domain, report_domain_before);
        assert_eq!(
            (
                dt.insertion_state.last_inserted_simplex,
                dt.insertion_state.delaunay_repair_policy,
                dt.insertion_state.delaunay_check_policy,
                dt.insertion_state.delaunay_repair_insertion_count,
                dt.insertion_state.use_global_repair_fallback,
            ),
            (
                insertion_state_before.last_inserted_simplex,
                insertion_state_before.delaunay_repair_policy,
                insertion_state_before.delaunay_check_policy,
                insertion_state_before.delaunay_repair_insertion_count,
                insertion_state_before.use_global_repair_fallback,
            )
        );
        assert!(dt.spatial_index.is_none());
        dt.validate()
            .expect("restored owner must satisfy Levels 1-5");
    }

    #[test]
    fn post_insertion_rollback_error_restores_state_and_invalidates_spatial_index() {
        init_tracing();
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];
        let mut dt: DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let vertex_count_before = dt.number_of_vertices();
        let simplex_count_before = dt.number_of_simplices();
        let hint_before = dt.simplices().next().map(|(key, _)| key);
        dt.insertion_state.last_inserted_simplex = hint_before;

        let mut spatial_index = HashGridIndex::<2>::try_new(1.0).unwrap();
        for (vertex_key, vertex) in dt.vertices() {
            spatial_index.insert_vertex(vertex_key, vertex.point().coords());
        }
        dt.spatial_index = Some(spatial_index);
        let transient_vertex = vertex![0.25, 0.25].unwrap();
        let transient_uuid = transient_vertex.uuid();
        let result: Result<(), InsertionError> = dt.with_post_insertion_rollback(|transaction| {
            let delaunay = transaction.delaunay_mut();
            delaunay
                .tri
                .tds
                .insert_vertex_with_mapping(transient_vertex)
                .unwrap();
            delaunay.insertion_state.last_inserted_simplex = None;
            delaunay.spatial_index = Some(HashGridIndex::<2>::try_new(1.0).unwrap());
            Err(InsertionError::MaxSimplicesRemovedExceeded {
                max_simplices_removed: 0,
                attempted: 1,
            })
        });

        assert_matches!(
            result,
            Err(InsertionError::MaxSimplicesRemovedExceeded {
                max_simplices_removed: 0,
                attempted: 1,
            })
        );
        assert_eq!(dt.number_of_vertices(), vertex_count_before);
        assert_eq!(dt.number_of_simplices(), simplex_count_before);
        assert_eq!(dt.insertion_state.last_inserted_simplex, hint_before);
        assert!(
            dt.spatial_index.is_none(),
            "post-insertion rollback should invalidate the spatial index"
        );
        assert!(!dt.vertices().any(|(_, v)| v.uuid() == transient_uuid));
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn end_only_pyramid_insertion_succeeds_and_is_globally_valid() {
        let vertices = [
            vertex!([-1.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
        ];
        let mut dt: DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        dt.set_delaunay_check_policy(DelaunayCheckPolicy::EndOnly);
        dt.insertion_state.delaunay_repair_policy = DelaunayRepairPolicy::EveryInsertion;
        dt.validate().unwrap();
        let inserted = vertex!([0.0, -0.5, 0.0]).unwrap();
        let inserted_uuid = inserted.uuid();

        let key = dt
            .insert_vertex(inserted)
            .expect("the valid pyramid insertion must succeed");
        assert_eq!(dt.number_of_vertices(), 5);
        assert_eq!(dt.vertex(key).unwrap().uuid(), inserted_uuid);
        // Query the Triangulation layer to force the global all-vertices scan,
        // independently of the Delaunay owner's optimized local certificate.
        assert!(dt.tri.delaunay_violation_report(None).unwrap().is_valid());
        dt.validate().unwrap();
    }

    fn wedge_two_s2_complexes_share_vertex_tds() -> (Tds<(), (), 2>, SimplexKey, SimplexKey) {
        // Two closed S^2 complexes (boundaries of tetrahedra) sharing one vertex are
        // pseudomanifold but not PL-manifold: the shared vertex has a disconnected link.
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let v0 = tds
            .insert_vertex_with_mapping(vertex![0.0, 0.0].unwrap())
            .unwrap();
        let v1 = tds
            .insert_vertex_with_mapping(vertex![1.0, 0.0].unwrap())
            .unwrap();
        let v2 = tds
            .insert_vertex_with_mapping(vertex![0.0, 1.0].unwrap())
            .unwrap();
        let v3 = tds
            .insert_vertex_with_mapping(vertex![1.0, 1.0].unwrap())
            .unwrap();

        let incident = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v3], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v2, v3], None).unwrap(),
            )
            .unwrap();
        let nonincident = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v1, v2, v3], None).unwrap(),
            )
            .unwrap();

        let v4 = tds
            .insert_vertex_with_mapping(vertex![10.0, 10.0].unwrap())
            .unwrap();
        let v5 = tds
            .insert_vertex_with_mapping(vertex![11.0, 10.0].unwrap())
            .unwrap();
        let v6 = tds
            .insert_vertex_with_mapping(vertex![10.0, 11.0].unwrap())
            .unwrap();

        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v4, v5], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v4, v6], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v5, v6], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v4, v5, v6], None).unwrap(),
            )
            .unwrap();

        (tds, incident, nonincident)
    }

    #[test]
    fn test_collect_local_repair_seed_simplices_merges_adjacent_extra_and_ignores_stale() {
        let vertices = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
            vertex![1.0, 1.0].unwrap(),
            vertex![0.5, 0.5].unwrap(),
        ];
        let dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let all_simplices: Vec<SimplexKey> =
            dt.simplices().map(|(simplex_key, _)| simplex_key).collect();

        let (vertex_key, adjacent, extra_simplex) = dt
            .vertices()
            .find_map(|(vertex_key, _)| {
                let adjacent: Vec<SimplexKey> = dt.tri.adjacent_simplices(vertex_key).collect();
                all_simplices
                    .iter()
                    .copied()
                    .find(|simplex_key| !adjacent.contains(simplex_key))
                    .map(|extra_simplex| (vertex_key, adjacent, extra_simplex))
            })
            .expect("fixture should contain a simplex outside at least one vertex star");

        let stale_simplex = SimplexKey::from(KeyData::from_ffi(999_999));
        let seeds = dt.collect_local_repair_seed_simplices(
            vertex_key,
            &[adjacent[0], extra_simplex, extra_simplex, stale_simplex],
        );

        assert_eq!(seeds.len(), adjacent.len() + 1);
        assert_eq!(&seeds[..adjacent.len()], adjacent.as_slice());
        assert_eq!(seeds[adjacent.len()], extra_simplex);
        assert!(!seeds.contains(&stale_simplex));
    }

    #[test]
    fn test_validate_ridge_links_after_full_reseed_repair_uses_mutation_frontier() {
        init_tracing();
        let (tds, incident_to_invalid_ridge, nonincident) =
            wedge_two_s2_complexes_share_vertex_tds();
        let dt = DelaunayTriangulationDraft::assemble_unchecked_for_test(
            tds,
            AdaptiveKernel::new(),
            TopologyGuarantee::PLManifold,
            GlobalTopology::DEFAULT,
        )
        .into_unproven_delaunay_for_test();
        let stats = DelaunayRepairStats {
            flips_performed: 1,
            ..DelaunayRepairStats::default()
        };

        let local_run = DelaunayRepairRun {
            stats: stats.clone(),
            touched_simplices: once(nonincident).collect(),
            used_full_reseed: true,
        };
        assert!(
            dt.validate_ridge_links_after_repair(TopologyGuarantee::PLManifold, &local_run)
                .is_ok()
        );

        let invalid_scope_run = DelaunayRepairRun {
            stats,
            touched_simplices: once(incident_to_invalid_ridge).collect(),
            used_full_reseed: true,
        };
        assert!(
            dt.validate_ridge_links_after_repair(
                TopologyGuarantee::PLManifold,
                &invalid_scope_run,
            )
            .is_err()
        );
    }
}
