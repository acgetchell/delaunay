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

use crate::core::algorithms::flips::{DelaunayRepairError, DelaunayRepairRun, run_k2_k3_repair};
use crate::core::algorithms::insertion::{
    DelaunayRepairFailureContext, InsertionError, InsertionTopologyValidationContext,
};
use crate::core::collections::spatial_hash_grid::HashGridIndex;
use crate::core::collections::{FastHashSet, SimplexKeyBuffer};
use crate::core::operations::{
    InsertedVertex, InsertionOutcome, InsertionResult, InsertionStatistics, InsertionTelemetry,
};
use crate::core::tds::{SimplexKey, VertexKey};
use crate::core::vertex::Vertex;
use crate::delaunay_model::DelaunayTriangulation;
use crate::delaunay_rollback::{DelaunayRollbackTransaction, DelaunaySpatialIndexRollback};
use crate::geometry::kernel::Kernel;
use crate::topology::manifold::ManifoldError;
use crate::topology::traits::global_topology_model::GlobalTopologyModel;
use crate::triangulation::{
    Triangulation,
    insertion::{DetailedInsertionResult, PreparedInsertion},
    validation::{TopologyGuarantee, TriangulationValidationError},
};

use std::slice::from_ref;

#[path = "periodic_insertion.rs"]
mod periodic;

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
    fn seeded_spatial_index(&self) -> Result<HashGridIndex<D>, InsertionError> {
        let duplicate_tolerance = 1e-10_f64;
        let mut index = HashGridIndex::try_new(duplicate_tolerance)?;

        for (vkey, vertex) in self.tri.tds.vertices() {
            index.insert_vertex(vkey, vertex.point().coords());
        }

        Ok(index)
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

    /// Resolve image conflicts in the cover before mutating simplex storage.
    fn insert_periodic_site(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<DetailedInsertionResult, InsertionError> {
        let model = self.global_topology().model();
        let domain = model
            .periodic_domain()
            .expect("periodic insertion requires a torus");
        let representative = domain.insertion_representative(vertex.point());
        let vertex = vertex.into_detached_at(representative);
        let tds = &mut self.tri.tds;
        let vertex_key = tds.insert_vertex_with_mapping(vertex)?;
        let (removed, replacements) = periodic::insertion_cavity(tds, &model, vertex_key)?;
        tds.remove_simplices_by_keys(&removed)
            .map_err(|e| InsertionError::TopologyValidation {
                source: e.into_inner(),
            })?;
        let mut hint = None;
        for cell in replacements {
            hint = Some(tds.insert_simplex_with_mapping(cell)?);
        }
        tds.assign_neighbors()
            .map_err(|source| InsertionError::TopologyValidation { source })?;
        tds.assign_incident_simplices()
            .map_err(|e| InsertionError::TopologyValidation {
                source: e.into_inner(),
            })?;
        if let Some(index) = &mut self.spatial_index {
            index.insert_vertex(vertex_key, representative.coords());
        }
        Ok(DetailedInsertionResult {
            outcome: InsertionOutcome::Inserted { vertex_key, hint },
            stats: InsertionStatistics {
                attempts: 1,
                result: InsertionResult::Inserted,
                ..Default::default()
            },
            telemetry: InsertionTelemetry::default(),
            repair_seed_simplices: SimplexKeyBuffer::new(),
            delaunay_repair_required: false,
        })
    }

    /// Runs a prepared Levels 3–4 insertion against the Delaunay owner's
    /// existing rollback journal while keeping its detached spatial index
    /// synchronized.
    fn insert_prepared_in_rollback_window(
        transaction: &mut DelaunayRollbackTransaction<'_, K, U, V, D>,
        prepared: PreparedInsertion<U, D>,
    ) -> Result<DetailedInsertionResult, InsertionError> {
        if transaction.delaunay_mut().global_topology().is_toroidal() {
            return transaction
                .delaunay_mut()
                .insert_periodic_site(prepared.into_vertex());
        }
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
    /// On a torus the stored point is a lattice-equivalent representative in
    /// the fundamental domain when exactly representable. The cavity is built
    /// in the cover before identifying translated simplices in the quotient.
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
    /// use delaunay::prelude::validation::RefinementError;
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
    /// let dt = dt.finish().map_err(RefinementError::into_reason)?;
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
        self.insert_with_statistics(vertex)
            .map(|(inserted, _)| inserted.vertex_key)
    }

    /// Insert a vertex and return its key, hint and statistics.
    ///
    /// A successful retry can perturb the requested coordinates. Check
    /// [`InsertionStatistics::used_perturbation`] and read the stored point
    /// from the returned vertex key before using it in geometric calculations.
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
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::insertion::InsertionError;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let vertex = vertex![0.25, 0.25]?;
    /// let (outcome, stats) = dt.insert_with_statistics(vertex)?;
    ///
    /// assert!(stats.success());
    /// let Some(stored) = dt.vertex(outcome.vertex_key) else {
    ///     panic!("missing inserted vertex");
    /// };
    /// if !stats.used_perturbation() {
    ///     assert_eq!(stored.point(), vertex.point());
    /// }
    ///
    /// let duplicate_vertex = vertex![0.25, 0.25]?;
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
    ) -> Result<(InsertedVertex, InsertionStatistics), InsertionError> {
        match self.insert_best_effort_with_statistics(vertex)? {
            (InsertionOutcome::Inserted { vertex_key, hint }, stats) => {
                Ok((InsertedVertex { vertex_key, hint }, stats))
            }
            (InsertionOutcome::Skipped { error }, _stats) => Err(error),
        }
    }

    /// Insert a vertex and return telemetry even when the vertex is skipped.
    ///
    /// A successful retry can change the stored coordinates. Inspect
    /// [`InsertionStatistics::used_perturbation`] and use the point retrieved
    /// from the inserted vertex key for subsequent geometric calculations.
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
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::insertion::InsertionOutcome;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let (outcome, stats) = dt
    ///     .insert_best_effort_with_statistics(vertex![0.25, 0.25]?)?;
    ///
    /// assert!(stats.success());
    /// let InsertionOutcome::Inserted { vertex_key, .. } = outcome else {
    ///     panic!("expected insertion");
    /// };
    /// let Some(stored) = dt.vertex(vertex_key) else {
    ///     panic!("missing inserted vertex");
    /// };
    /// if !stats.used_perturbation() {
    ///     assert_eq!(stored.point().coords(), &[0.25, 0.25]);
    /// }
    ///
    /// let vertices_before_duplicate = dt.number_of_vertices();
    /// let (duplicate_outcome, duplicate_stats) = dt
    ///     .insert_best_effort_with_statistics(vertex![0.25, 0.25]?)?;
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
        // A cold index can guide location without becoming observable on a skip.
        let seed = self
            .spatial_index
            .is_none()
            .then(|| self.seeded_spatial_index())
            .transpose()?;
        let index = self.spatial_index.as_ref().or(seed.as_ref());
        let hint = self.insertion_state.last_inserted_simplex;
        let mut prepared = self.tri.prepare_insertion(vertex, hint, index);
        if let Some(skipped) = self.tri.duplicate_skip(&mut prepared, index) {
            return Ok((skipped.outcome, skipped.stats));
        }

        self.with_post_insertion_rollback(|transaction| {
            if let Some(index) = seed {
                transaction.delaunay_mut().spatial_index = Some(index);
            }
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
                tracing::trace!(target: "delaunay::repair", simplex = ?ck, ?vertex_key, "insertion seed hint missing");
                return None;
            }

            let contains_vertex = self
                .tri
                .tds
                .simplex(ck)
                .is_some_and(|simplex| simplex.contains_vertex(vertex_key));
            if !contains_vertex {
                tracing::trace!(target: "delaunay::repair", simplex = ?ck, ?vertex_key, "insertion seed hint does not contain vertex");
            }

            contains_vertex.then_some(ck)
        });

        let seed_ref = if seed_simplices.is_empty() {
            hint_seed.as_ref().map(from_ref)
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
            run_k2_k3_repair(tds, kernel, seed_ref, topology, global_topology, max_flips)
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
        self.tri.normalize_and_promote_orientation()?;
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
            if run.used_full_reseed {
                tracing::trace!(target: "delaunay::repair",
                    simplices = run.touched_simplices.len(),
                    "validating ridge links on flip-created simplices after full reseed"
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

        // A quotient cavity can meet a different image of itself. Certify
        // every layer before the owner rollback window commits, even at EndOnly.
        if self.global_topology().is_toroidal() {
            return self
                .validate()
                .map_err(|source| InsertionError::DelaunayValidationFailed { source });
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
    use crate::core::algorithms::flips::DelaunayRepairStats;
    use crate::core::simplex::Simplex;
    use crate::core::tds::{Tds, TdsError};
    use crate::core::test_support::build_wedge_two_s2_complexes_share_vertex_tds;
    use crate::draft::DelaunayTriangulationDraft;
    use crate::flips::BistellarFlips;
    use crate::geometry::kernel::{AdaptiveKernel, ExactPredicates, RobustKernel};
    use crate::geometry::point::Point;
    use crate::geometry::traits::coordinate::CoordinateConversionError;
    use crate::incremental_builder::DelaunayIncrementalBuilder;
    use crate::prelude::construction::DelaunayTriangulationBuilder;
    use crate::repair::{DelaunayCheckPolicy, DelaunayRepairPolicy};
    use crate::tests::repair_fixtures::synthetic_nonconvergent_error;
    use crate::tests::test_tracing;
    use crate::topology::traits::{GlobalTopology, ToroidalConstructionMode};
    use crate::vertex;
    use slotmap::KeyData;
    use std::array::from_fn;
    use std::assert_matches;
    use std::iter::once;
    use std::sync::Arc;

    // Four columns with a six-step gap at the top of the final column. Merge
    // adjacent columns by the height of each edge midpoint. In a vertical
    // strip this picks the closest opposite vertex to each circumcenter.
    fn seam_quotient() -> DelaunayTriangulation<RobustKernel<f64>, (), (), 2> {
        let mut tds = Tds::empty();
        let columns: [Vec<_>; 4] = from_fn(|x| {
            (0..if x == 3 { 11 } else { 16 })
                .map(|y| {
                    let coords = [
                        f64::from(u32::try_from(x).unwrap()) / 4.0,
                        f64::from(y) / 16.0,
                    ];
                    tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                        .unwrap()
                })
                .collect()
        });
        let mut hint = None;
        for x in 0..4 {
            let mut a = 0;
            let mut b = 0;
            while a < 16 || b < 16 {
                let next = |i, j| if i == 3 && j == 10 { 16 } else { j + 1 };
                let left = (x, a);
                let right = (x + 1, b);
                let c = next(x, a);
                let d = next(x + 1, b);
                let advance_left = b == 16 || (a < 16 && a + c < b + d);
                let third = if advance_left {
                    a = c;
                    (x, a)
                } else {
                    b = d;
                    (x + 1, b)
                };
                let slots = [left, right, third];
                let vertices = slots.map(|(i, j)| columns[i % 4][j % 16]);
                let offsets = slots.map(|(i, j)| [i8::from(i == 4), i8::from(j == 16)]);
                let cell = Simplex::try_new_periodic(vertices, offsets).unwrap();
                let key = tds.insert_simplex_with_mapping(cell).unwrap();
                if left == (1, 13) && right == (2, 13) {
                    hint = Some(key);
                }
            }
        }
        tds.assign_neighbors().unwrap();
        tds.assign_incident_simplices().unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let mut dt = DelaunayTriangulation::try_restore_from_tds_with_topology_context(
            tds,
            RobustKernel::new(),
            TopologyGuarantee::PLManifold,
            topology,
        )
        .unwrap();
        dt.insertion_state.last_inserted_simplex = Some(hint.unwrap());
        dt.insertion_state.delaunay_check_policy = DelaunayCheckPolicy::EndOnly;
        assert_eq!(dt.number_of_vertices(), 59);
        dt.validate().unwrap();
        dt
    }

    #[test]
    fn periodic_insertion_handles_overlapping_images_of_one_cavity() {
        // Each cell in the first band has radius² = 65/64. Several images
        // of the new site are inside the same circle on this narrow torus.
        let mut tds = Tds::<(), (), 2>::empty();
        let sites: [[_; 4]; 4] = from_fn(|i| {
            from_fn(|j| {
                let x = f64::from(u32::try_from(i).unwrap()) / 4.0;
                let y = f64::from(u32::try_from(j).unwrap()) * 2.0;
                tds.insert_vertex_with_mapping(vertex![x, y].unwrap())
                    .unwrap()
            })
        });
        for i in 0..4 {
            for j in 0..4 {
                let a = (i, j);
                let b = (i + 1, j);
                let c = (i + 1, j + 1);
                let d = (i, j + 1);
                for corners in [[a, b, c], [a, c, d]] {
                    let keys = corners.map(|(x, y)| sites[x % 4][y % 4]);
                    let offsets = corners.map(|(x, y)| [i8::from(x == 4), i8::from(y == 4)]);
                    tds.insert_simplex_with_mapping(
                        Simplex::try_new_periodic(keys, offsets).unwrap(),
                    )
                    .unwrap();
                }
            }
        }
        tds.assign_neighbors().unwrap();
        tds.assign_incident_simplices().unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0, 8.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let mut dt = DelaunayTriangulation::try_restore_from_tds_with_topology_context(
            tds,
            RobustKernel::new(),
            TopologyGuarantee::PLManifold,
            topology,
        )
        .unwrap();
        dt.validate().unwrap();
        let old: Vec<_> = dt
            .vertices()
            .map(|(key, v)| (key, v.uuid(), *v.point()))
            .collect();
        let q = vertex![3.0 / 16.0, 1.0].unwrap();
        let inserted = dt.insert_vertex(q).unwrap();
        assert_eq!(dt.number_of_vertices(), 17);
        assert_eq!(dt.number_of_simplices(), 34);
        assert_eq!(dt.vertex(inserted).unwrap().point(), q.point());
        assert_eq!(dt.vertex(inserted).unwrap().uuid(), q.uuid());
        for (key, uuid, point) in old {
            let v = dt.vertex(key).unwrap();
            assert_eq!((v.uuid(), *v.point()), (uuid, point));
        }
        // The new Voronoi cell meets its horizontal translate.
        assert!(
            dt.simplices().any(|(_, cell)| {
                cell.vertices().iter().filter(|&&v| v == inserted).count() == 2
            })
        );
        dt.validate().unwrap();
    }

    #[test]
    fn periodic_insertion_bisects_cubic_lattice_on_t3() {
        // Each ordered pair of distinct axes fixes the third axis, giving
        // the six Freudenthal–Kuhn tetrahedra (REFERENCES.md [11, 12]).
        // All eight corners are lifts of one site. Order the lifted slots
        // for positive homogeneous sign.
        let mut tds = Tds::<(), (), 3>::empty();
        let origin = tds
            .insert_vertex_with_mapping(vertex!([0.0; 3]).unwrap())
            .unwrap();
        for a in 0..3 {
            for step in [1, 2] {
                let b = (a + step) % 3;
                let mut offsets = [[0; 3], [0; 3], [0; 3], [1; 3]];
                offsets[1][a] = 1;
                offsets[2][a] = 1;
                offsets[2][b] = 1;
                if step == 1 {
                    offsets.swap(1, 2);
                }
                tds.insert_simplex_with_mapping(
                    Simplex::try_new_periodic([origin; 4], offsets).unwrap(),
                )
                .unwrap();
            }
        }
        tds.assign_neighbors().unwrap();
        tds.assign_incident_simplices().unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0; 3], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let mut dt = DelaunayTriangulation::try_restore_from_tds_with_topology_context(
            tds,
            RobustKernel::new(),
            TopologyGuarantee::PLManifold,
            topology,
        )
        .unwrap();
        dt.validate().unwrap();
        let body = dt.insert_vertex(vertex!([0.5; 3]).unwrap()).unwrap();
        // Every body-centered cubic Delaunay tetrahedron contains one
        // nearest-neighbor edge from each of the two cubic sublattices.
        assert_eq!(dt.number_of_simplices(), 12);
        for (_, cell) in dt.simplices() {
            for key in [origin, body] {
                assert_eq!(cell.vertices().iter().filter(|&&v| v == key).count(), 2);
            }
        }
        dt.validate().unwrap();
    }

    #[test]
    fn periodic_insertion_recognizes_translated_duplicates_before_mutation() {
        let mut dt = seam_quotient();
        let before = serde_json::to_value(&dt.tri.tds).unwrap();
        let generation = dt.tri.tds.generation();
        let hint = dt.insertion_state.last_inserted_simplex;
        let count = dt.insertion_state.delaunay_repair_insertion_count;
        for coords in [
            [1.0, 0.0],
            [-2.0, 3.0],
            [1.25, -0.5],
            [1.0 - f64::EPSILON, 0.0],
        ] {
            let q = vertex!(coords).unwrap();
            assert_matches!(
                dt.insert_vertex(q),
                Err(InsertionError::DuplicateCoordinates { .. })
            );
            assert_matches!(
                dt.insert_with_statistics(q),
                Err(InsertionError::DuplicateCoordinates { .. })
            );
            let (outcome, stats) = dt.insert_best_effort_with_statistics(q).unwrap();
            assert_matches!(
                outcome,
                InsertionOutcome::Skipped {
                    error: InsertionError::DuplicateCoordinates { .. }
                }
            );
            assert_matches!(stats.result, InsertionResult::SkippedDuplicate);
            assert_eq!(serde_json::to_value(&dt.tri.tds).unwrap(), before);
            assert_eq!(dt.tri.tds.generation(), generation);
            assert_eq!(dt.insertion_state.last_inserted_simplex, hint);
            assert_eq!(dt.insertion_state.delaunay_repair_insertion_count, count);
        }
        dt.validate().unwrap();
    }

    #[test]
    fn periodic_insertion_preserves_the_site_across_large_lattice_translations() {
        let mut dt = seam_quotient();
        // No common chart shift can encode a 130-period relative facet
        // offset. As in the builder, store the equivalent canonical point.
        let q = vertex![130.0 + 255.0 / 512.0, 27.0 / 32.0].unwrap();
        let key = dt.insert_vertex(q).unwrap();
        let stored = dt.vertex(key).unwrap();
        assert_eq!(stored.uuid(), q.uuid());
        assert_eq!(
            stored.point(),
            &Point::try_new([255.0 / 512.0, 27.0 / 32.0]).unwrap()
        );
        assert_eq!(dt.number_of_vertices(), 60);
        dt.validate().unwrap();
    }

    #[test]
    fn periodic_insertion_includes_strict_conflict_across_seam() {
        // In units of 1/512 the neighbor's lifted circle has center (344,432)
        // and radius² 8000. The query is strictly inside (distance² 7921).
        // Dropping the y offset reverses the sign (628849 > 627520).
        let original = seam_quotient();
        for api in 0..3 {
            let mut dt = original.clone();
            let q = vertex![255.0 / 512.0, 27.0 / 32.0].unwrap();
            let key = match api {
                0 => dt.insert_vertex(q).unwrap(),
                1 => dt.insert_with_statistics(q).unwrap().0.vertex_key,
                _ => {
                    let (outcome, stats) = dt.insert_best_effort_with_statistics(q).unwrap();
                    assert!(stats.success());
                    let InsertionOutcome::Inserted { vertex_key, .. } = outcome else {
                        panic!("the new site must be inserted");
                    };
                    vertex_key
                }
            };
            assert_eq!(dt.number_of_vertices(), 60);
            assert_eq!(dt.vertex(key).unwrap().point(), q.point());
            assert_eq!(dt.vertex(key).unwrap().uuid(), q.uuid());
            dt.validate().unwrap();
        }
    }

    #[test]
    fn periodic_insertion_rolls_back_on_late_certificate_failure() {
        let mut dt = seam_quotient();
        dt.spatial_index = Some(dt.seeded_spatial_index().unwrap());
        let before = serde_json::to_value(&dt.tri.tds).unwrap();
        let generation = dt.tri.tds.generation();
        let owner = dt.tri.tds.topology_owner_id();
        let hint = dt.insertion_state.last_inserted_simplex;
        let count = dt.insertion_state.delaunay_repair_insertion_count;
        let keys: Vec<_> = dt.tri.tds.simplex_keys().collect();
        let q = vertex![255.0 / 512.0, 27.0 / 32.0].unwrap();
        let result = dt.with_post_insertion_rollback(|transaction| {
            let trial = transaction.delaunay_mut();
            trial.insert_periodic_site(q)?;
            trial.insertion_state.last_inserted_simplex = None;
            trial.insertion_state.delaunay_repair_insertion_count += 1;
            // Leave a second vertex isolated after cavity closure. Only the
            // cumulative certificate can reject the incomplete candidate.
            trial
                .tri
                .tds
                .insert_vertex_with_mapping(vertex![0.1, 0.3].unwrap())?;
            trial.maybe_check_after_insertion()
        });
        assert_matches!(result, Err(InsertionError::DelaunayValidationFailed { .. }));
        assert_eq!(serde_json::to_value(&dt.tri.tds).unwrap(), before);
        assert_eq!(dt.tri.tds.topology_owner_id(), owner);
        assert_eq!(dt.tri.tds.generation(), generation);
        assert_eq!(keys, dt.tri.tds.simplex_keys().collect::<Vec<_>>());
        assert_eq!(dt.insertion_state.last_inserted_simplex, hint);
        assert_eq!(dt.insertion_state.delaunay_repair_insertion_count, count);
        assert!(dt.spatial_index.is_none());
        dt.validate().unwrap();
        dt.insert_vertex(q).unwrap();
        dt.validate().unwrap();
    }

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
    fn owned_query_results_allow_payload_mutation_during_iteration() {
        let mut dt = explicit_disk(&[[0., 0.], [1., 0.], [0., 1.]], &[vec![0, 1, 2]]);
        let mut facets = 0;
        for edge in dt.edges() {
            for incident in dt.incident_edges(edge.v0()) {
                for _ in dt.try_incident_facets_to_edge_2d(incident).unwrap() {
                    dt.set_vertex_data(incident.v1(), Some(())).unwrap();
                    facets += 1;
                }
            }
        }
        assert_eq!(facets, 6);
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
    fn duplicate_rejection_preserves_the_original_spatial_index() {
        let mut dt = explicit_disk(&[[0., 0.], [10., 0.], [0., 10.]], &[vec![0, 1, 2]]);
        dt.validate().unwrap();
        let generation = dt.topology_generation();
        let owner = dt.tri.tds.topology_owner_id();
        let before = serde_json::to_value(&dt.tri.tds).unwrap();
        let hint = dt.simplices().next().map(|(key, _)| key);
        dt.insertion_state.last_inserted_simplex = hint;
        let count = dt.insertion_state.delaunay_repair_insertion_count;
        for width in [None, Some(1.0e-12)] {
            dt.spatial_index = width.map(|width| {
                let mut grid = HashGridIndex::try_new(width).unwrap();
                for (key, vertex) in dt.vertices() {
                    grid.insert_vertex(key, vertex.point().coords());
                }
                grid
            });
            for strict in [true, false] {
                let site = vertex![0., 0.].unwrap();
                if strict {
                    assert_matches!(
                        dt.insert_vertex(site),
                        Err(InsertionError::DuplicateCoordinates { .. })
                    );
                } else {
                    let (outcome, stats) = dt.insert_best_effort_with_statistics(site).unwrap();
                    assert_matches!(
                        outcome,
                        InsertionOutcome::Skipped {
                            error: InsertionError::DuplicateCoordinates { .. }
                        }
                    );
                    assert!(stats.skipped_duplicate());
                }
                assert_eq!(dt.tri.tds.topology_owner_id(), owner);
                assert_eq!(dt.topology_generation(), generation);
                assert_eq!(dt.insertion_state.last_inserted_simplex, hint);
                assert_eq!(dt.insertion_state.delaunay_repair_insertion_count, count);
                assert_eq!(serde_json::to_value(&dt.tri.tds).unwrap(), before);
                assert_eq!(
                    dt.spatial_index.as_ref().map(HashGridIndex::cell_size),
                    width
                );
                if let Some(grid) = &dt.spatial_index {
                    for (key, vertex) in dt.vertices() {
                        let mut hits = Vec::new();
                        assert!(grid.for_each_candidate_vertex_key(
                            vertex.point().coords(),
                            |found| {
                                hits.push(found);
                                true
                            }
                        ));
                        assert_eq!(hits, [key]);
                    }
                }
                dt.validate().unwrap();
            }
        }
        dt.insert_vertex(vertex![1., 1.].unwrap()).unwrap();
        dt.validate().unwrap();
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
        let InsertedVertex { vertex_key, hint } = outcome;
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
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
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
            Err(synthetic_nonconvergent_error(0, 0)),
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
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
        let (tds, _, incident_to_invalid_ridge, nonincident) =
            build_wedge_two_s2_complexes_share_vertex_tds();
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
