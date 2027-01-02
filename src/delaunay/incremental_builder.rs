//! Incremental Delaunay construction from an empty bootstrap workspace.
//!
//! Use [`DelaunayIncrementalBuilder`] when vertices arrive one at a time before
//! a full-dimensional simplex exists. The builder keeps partial connectivity
//! unpublished, crosses validation Levels 1–5 when the first maximal simplex
//! is formed, and uses transactional owner insertion thereafter. Calling
//! [`DelaunayIncrementalBuilder::finish`] on an empty builder publishes the
//! valid empty complex; finishing a nonempty partial bootstrap returns
//! [`DelaunayIncrementalBuilderError::IncompleteBootstrap`] together with the
//! unchanged builder in a [`RefinementError`], ready for more input and a retry.
//!
//! For batch point-set construction, use
//! [`DelaunayTriangulationBuilder`](crate::DelaunayTriangulationBuilder).
//! Once an owner already contains a maximal simplex, insert through
//! [`DelaunayTriangulation::insert_vertex`] instead.

#![forbid(unsafe_code)]

use crate::core::algorithms::insertion::{
    CavityFillingError, InitialSimplexConstructionError, InsertionError,
};
use crate::core::collections::{
    SimplexVertexKeyBuffer, SmallBuffer,
    spatial_hash_grid::{GridCellSize, HashGridIndex},
};
use crate::core::operations::{
    DelaunayInsertionState, InsertedVertex, InsertionOutcome, InsertionResult, InsertionStatistics,
};
use crate::core::tds::{
    TdsDraft, TdsDraftError, TdsDraftInsertionError, TdsError, TdsRollbackSavepoint, VertexKey,
};
use crate::core::util::coords_within_epsilon_inclusive;
use crate::core::vertex::Vertex;
use crate::delaunay_model::{DelaunayTriangulation, EuclideanDelaunayReportDomain};
use crate::draft::DelaunayTriangulationDraft;
use crate::geometry::kernel::{AdaptiveKernel, ExactPredicates};
use crate::geometry::matrix::{
    BigRational, DeterminantSign, LaError, RationalMatrix, RationalVector,
};
use crate::geometry::traits::coordinate::CoordinateValues;
use crate::refinement::RefinementError;
use crate::repair::DelaunayCheckPolicy;
use crate::topology::traits::{GlobalTopology, TopologyKind};
use crate::triangulation::builder::TriangulationBuilderError;
use crate::triangulation::draft::TriangulationDraft;
use crate::triangulation::insertion::duplicate_coordinate_tolerance_from_references;
use crate::triangulation::validation::{
    TopologyConstructionProvenance, TopologyGuarantee, ValidationConfigurationError,
    ValidationPolicy,
};
use crate::validation::DelaunayTriangulationValidationError;
use crate::validation_report::TriangulationValidationReport;

use thiserror::Error;

use std::iter::once;
use std::mem::{self, DropGuard};

/// Typed failures while operating or finishing an incremental Delaunay builder.
///
/// Each variant identifies the proof or mutation stage that rejected the
/// operation, so callers can distinguish an insertion failure from publication
/// through Levels 1–2, Levels 3–4, or Level 5.
///
/// # Examples
///
/// A nonempty bootstrap that does not yet span a maximal simplex cannot be
/// published:
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError, DelaunayResult, vertex,
/// };
///
/// # fn main() -> DelaunayResult<()> {
/// let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
///     DelaunayIncrementalBuilder::new();
/// builder.insert_vertex(vertex![0.0, 0.0]?)?;
///
/// std::assert_matches!(
///     builder.finish(),
///     Err(failure) if matches!(failure.reason(),
///         DelaunayIncrementalBuilderError::IncompleteBootstrap {
///             dimension: 2,
///             vertex_count: 1,
///         })
/// );
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum DelaunayIncrementalBuilderError {
    /// Incremental insertion rejected the requested vertex.
    #[error("incremental builder insertion failed: {source}")]
    Insertion {
        /// Typed insertion failure.
        #[source]
        source: Box<InsertionError>,
    },
    /// Explicit bootstrap connectivity could not be staged.
    #[error("Delaunay bootstrap assembly failed: {source}")]
    BootstrapAssembly {
        /// Typed TDS draft insertion failure.
        #[source]
        source: TdsDraftInsertionError,
    },
    /// The bootstrap TDS could not establish Levels 1–2.
    #[error("Delaunay bootstrap TDS publication failed: {source}")]
    TdsPublication {
        /// Typed Levels 1–2 publication failure.
        #[source]
        source: TdsDraftError,
    },
    /// The unpublished lower-layer workspace could not establish Levels 3–4.
    #[error("triangulation draft publication failed: {source}")]
    TriangulationPublication {
        /// Typed Levels 3–4 publication failure.
        #[source]
        source: TriangulationBuilderError,
    },
    /// The Levels 1–4 draft could not establish Level 5.
    #[error("Delaunay incremental certification failed: {source}")]
    DelaunayCertification {
        /// Typed Level 5 certification failure.
        #[source]
        source: DelaunayTriangulationValidationError,
    },
    /// The verified builder state failed its cumulative final audit.
    #[error("Delaunay incremental final validation failed: {source}")]
    FinalValidation {
        /// Typed cumulative Levels 1–5 validation failure.
        #[source]
        source: DelaunayTriangulationValidationError,
    },
    /// A nonempty bootstrap does not yet span a full-dimensional simplex.
    #[error(
        "cannot finish a {dimension}D Delaunay incremental builder with {vertex_count} bootstrap vertices and no maximal simplex"
    )]
    IncompleteBootstrap {
        /// Requested triangulation dimension.
        dimension: usize,
        /// Number of vertices accumulated before publication was attempted.
        vertex_count: usize,
    },
}

impl From<InsertionError> for DelaunayIncrementalBuilderError {
    fn from(source: InsertionError) -> Self {
        Self::Insertion {
            source: Box::new(source),
        }
    }
}

/// Unpublished bootstrap state before the first full-dimensional simplex exists.
#[derive(Clone, Debug)]
struct DelaunayBootstrapWorkspace<K, U, V, const D: usize> {
    tds: TdsDraft<U, V, D>,
    vertex_keys: SimplexVertexKeyBuffer,
    kernel: K,
    topology_guarantee: TopologyGuarantee,
    global_topology: GlobalTopology<D>,
    validation_policy: ValidationPolicy,
    insertion_state: DelaunayInsertionState,
    spatial_index: Option<HashGridIndex<D>>,
    euclidean_report_domain: EuclideanDelaunayReportDomain,
}

impl<K, U, V, const D: usize> DelaunayBootstrapWorkspace<K, U, V, D> {
    /// Creates empty unpublished lower-layer state with Delaunay-owned caches.
    fn with_topology_context(
        kernel: K,
        topology_guarantee: TopologyGuarantee,
        global_topology: GlobalTopology<D>,
    ) -> Self {
        Self {
            tds: TdsDraft::new(),
            vertex_keys: SimplexVertexKeyBuffer::new(),
            kernel,
            topology_guarantee,
            global_topology,
            validation_policy: topology_guarantee.default_validation_policy(),
            insertion_state: DelaunayInsertionState::new(),
            spatial_index: Some(HashGridIndex::from_cell_size(
                GridCellSize::DEFAULT_DUPLICATE,
            )),
            euclidean_report_domain: if global_topology.is_euclidean() {
                EuclideanDelaunayReportDomain::CompletePointSet
            } else {
                EuclideanDelaunayReportDomain::Unproven
            },
        }
    }
    /// Returns a scale-aware duplicate-coordinate failure for bootstrap input.
    fn duplicate_coordinates_error(&self, coords: &[f64; D]) -> Option<InsertionError> {
        let tolerance = duplicate_coordinate_tolerance_from_references(
            coords,
            self.tds
                .vertices()
                .map(|(_, vertex)| vertex.point().coords()),
        );
        self.tds
            .vertices()
            .any(|(_, existing)| {
                coords_within_epsilon_inclusive(coords, existing.point().coords(), tolerance)
            })
            .then(|| InsertionError::DuplicateCoordinates {
                coordinates: CoordinateValues::from_numeric_slice(coords),
            })
    }

    /// A prefix is affinely independent iff its edge Gram determinant is
    /// positive. Convert before subtracting so even a subnormal height survives.
    /// Identity padding leaves the determinant unchanged at every prefix size.
    fn independent_prefix(&self) -> Result<bool, LaError> {
        let mut points = self.tds.vertices().map(|(_, vertex)| {
            vertex.point().coords().map(|value| {
                BigRational::from_float(value).expect("validated Point coordinates are finite")
            })
        });
        let Some(origin) = points.next() else {
            return Ok(true);
        };
        let edges = points
            .map(|point| RationalVector::<D>::try_from_fn(|i| &point[i] - &origin[i]))
            .collect::<Result<SmallBuffer<_, D>, _>>()?;
        let gram = RationalMatrix::<D>::try_from_fn(|i, j| match (edges.get(i), edges.get(j)) {
            (Some(left), Some(right)) => left.dot(right),
            _ if i == j => BigRational::ONE,
            _ => BigRational::ZERO,
        })?;
        Ok(gram.det_sign() == DeterminantSign::Positive)
    }

    /// Only proven dependence permits a degeneracy retry.
    fn check_prefix(&self) -> Result<(), InsertionError> {
        let reason = match self.independent_prefix() {
            Ok(true) => return Ok(()),
            Ok(false) => InitialSimplexConstructionError::GeometricDegeneracy {
                message: format!(
                    "affinely dependent bootstrap prefix of {} vertices in {D}D",
                    self.tds.number_of_vertices()
                ),
            },
            Err(source) => InitialSimplexConstructionError::OrientationPredicate {
                source: source.into(),
            },
        };
        Err(InsertionError::CavityFilling {
            reason: CavityFillingError::InitialSimplexConstruction { reason },
        })
    }

    /// Stages a coordinate-distinct bootstrap vertex under the caller's savepoint.
    fn insert_distinct_vertex(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<InsertedVertex, DelaunayIncrementalBuilderError> {
        let coords = *vertex.point().coords();

        // Stage the vertex under the caller's savepoint so duplicate UUIDs
        // retain their structural error even for a dependent prefix.
        let vertex_key = self
            .tds
            .insert_vertex(vertex)
            .map_err(InsertionError::from)?;

        // A distinct pair is independent. The final vertex goes through the
        // normal full-dimensional predicate and publication checks.
        if (2..D).contains(&self.vertex_keys.len()) {
            self.check_prefix()?;
        }

        let hint = if self.vertex_keys.len() == D {
            Some(
                self.tds
                    .insert_simplex(self.vertex_keys.iter().copied().chain(once(vertex_key)))
                    .map_err(
                        |source| DelaunayIncrementalBuilderError::BootstrapAssembly { source },
                    )?,
            )
        } else {
            None
        };

        // Publish auxiliary state only after every fallible TDS mutation has
        // succeeded. The caller-owned TDS savepoint handles a rejected first
        // simplex without requiring a workspace clone.
        self.vertex_keys.push(vertex_key);
        if let Some(index) = self.spatial_index.as_mut() {
            index.insert_vertex(vertex_key, &coords);
        }

        Ok(InsertedVertex { vertex_key, hint })
    }
}

impl<K, U, V, const D: usize> DelaunayBootstrapWorkspace<K, U, V, D>
where
    K: ExactPredicates<D>,
{
    /// Publishes the empty workspace, retaining it unchanged if any proof boundary fails.
    fn try_into_owner(
        mut self,
    ) -> Result<
        DelaunayTriangulation<K, U, V, D>,
        RefinementError<Self, DelaunayIncrementalBuilderError>,
    > {
        let savepoint = self.tds.begin_rollback_savepoint();
        let tds = match mem::take(&mut self.tds).finish_recoverable() {
            Ok(tds) => tds,
            Err(failure) => {
                let (mut tds, source) = failure.into_parts();
                tds.rollback_savepoint(savepoint);
                self.tds = tds;
                return Err(RefinementError::new(
                    self,
                    DelaunayIncrementalBuilderError::TdsPublication { source },
                ));
            }
        };
        let triangulation = match TriangulationDraft::with_topology_context(
            tds,
            self.kernel.clone(),
            self.topology_guarantee,
            self.global_topology,
        )
        .construction_provenance(TopologyConstructionProvenance::EuclideanDelaunayInsertion)
        .validation_policy(self.validation_policy)
        .finish_strict()
        {
            Ok(triangulation) => triangulation,
            Err(failure) => {
                let (mut tds, source) = failure.into_parts();
                tds.rollback_savepoint(savepoint);
                self.tds = TdsDraft::from_unpublished_storage(tds);
                return Err(RefinementError::new(
                    self,
                    DelaunayIncrementalBuilderError::TriangulationPublication { source },
                ));
            }
        };
        match DelaunayTriangulationDraft::from_parts(
            triangulation,
            self.insertion_state,
            self.spatial_index.clone(),
            self.euclidean_report_domain,
        )
        .try_into_delaunay()
        {
            Ok(mut triangulation) => {
                triangulation.commit_tds_savepoint(savepoint);
                Ok(triangulation)
            }
            Err(failure) => {
                let (triangulation, source) = failure.into_parts();
                let mut tds = triangulation.into_tds();
                tds.rollback_savepoint(savepoint);
                self.tds = TdsDraft::from_unpublished_storage(tds);
                Err(RefinementError::new(
                    self,
                    DelaunayIncrementalBuilderError::DelaunayCertification { source },
                ))
            }
        }
    }

    /// Publishes the first simplex while carrying its TDS journal through every proof layer.
    fn try_into_owner_after_insertion(
        &mut self,
        publication_kernel: K,
        savepoint: TdsRollbackSavepoint,
        inserted_vertex_key: VertexKey,
        spatial_index_before: Option<HashGridIndex<D>>,
        insertion_state_before: DelaunayInsertionState,
    ) -> Result<DelaunayTriangulation<K, U, V, D>, DelaunayIncrementalBuilderError> {
        let tds_draft = mem::take(&mut self.tds);
        let tds = match tds_draft.finish_recoverable() {
            Ok(tds) => tds,
            Err(failure) => {
                let (tds_draft, source) = failure.into_parts();
                self.rollback_publication(
                    tds_draft,
                    savepoint,
                    inserted_vertex_key,
                    spatial_index_before,
                    insertion_state_before,
                );
                return Err(DelaunayIncrementalBuilderError::TdsPublication { source });
            }
        };

        let triangulation = match TriangulationDraft::with_topology_context(
            tds,
            publication_kernel,
            self.topology_guarantee,
            self.global_topology,
        )
        .construction_provenance(TopologyConstructionProvenance::EuclideanDelaunayInsertion)
        .validation_policy(self.validation_policy)
        .finish_canonicalizing_in_transaction()
        {
            Ok(triangulation) => triangulation,
            Err(failure) => {
                // The kernel may unwind on drop. Restore the full workspace first.
                let ((tds, _kernel), source) = failure.into_parts();
                self.rollback_publication(
                    TdsDraft::from_unpublished_storage(tds),
                    savepoint,
                    inserted_vertex_key,
                    spatial_index_before,
                    insertion_state_before,
                );
                return Err(DelaunayIncrementalBuilderError::TriangulationPublication { source });
            }
        };

        let candidate = DelaunayTriangulationDraft::from_parts(
            triangulation,
            self.insertion_state,
            self.spatial_index.clone(),
            self.euclidean_report_domain,
        );
        match candidate.try_into_delaunay() {
            Ok(mut triangulation) => {
                triangulation.commit_tds_savepoint(savepoint);
                Ok(triangulation)
            }
            Err(failure) => {
                let (triangulation, source) = failure.into_parts();
                // Keep the rejected owner's kernel alive across rollback.
                self.rollback_publication(
                    TdsDraft::from_unpublished_storage(triangulation.tds),
                    savepoint,
                    inserted_vertex_key,
                    spatial_index_before,
                    insertion_state_before,
                );
                Err(DelaunayIncrementalBuilderError::DelaunayCertification { source })
            }
        }
    }

    /// Reattach the draft and restore auxiliary state before journal cleanup
    /// can run the rejected vertex's destructor. The journal restores the TDS
    /// in place before releasing any payloads.
    fn rollback_publication(
        &mut self,
        draft: TdsDraft<U, V, D>,
        savepoint: TdsRollbackSavepoint,
        inserted_vertex_key: VertexKey,
        spatial_index_before: Option<HashGridIndex<D>>,
        insertion_state_before: DelaunayInsertionState,
    ) {
        assert_eq!(
            self.vertex_keys.pop(),
            Some(inserted_vertex_key),
            "bootstrap publication must roll back its most recent vertex"
        );
        self.spatial_index = spatial_index_before;
        self.insertion_state = insertion_state_before;
        self.tds = draft;
        self.tds.rollback_savepoint(savepoint);
    }
}

/// Internal builder state split between incomplete bootstrap and a Levels 1–5 owner.
#[derive(Clone, Debug)]
enum DelaunayIncrementalBuilderState<K, U, V, const D: usize> {
    Bootstrap(DelaunayBootstrapWorkspace<K, U, V, D>),
    Owner(DelaunayTriangulation<K, U, V, D>),
}

/// Public stateful workflow for incremental [`DelaunayTriangulation`] construction.
///
/// Insertion takes ownership of the vertex and its payload. Neither vertex
/// nor simplex data needs to implement `Copy` or `Clone`.
///
/// The builder owns bootstrap vertices before they span a full-dimensional
/// simplex. The insertion that first creates one failure-atomically establishes
/// Levels 3–5 and changes the private state to an owner; a
/// failed transition restores the exact pre-insertion bootstrap. Later
/// insertions use that owner's transactional mutation path.
/// [`finish`](Self::finish) is the only operation that returns the Levels 1–5
/// owner to the caller, after a cumulative final audit. On failure, its
/// [`RefinementError`] retains the unchanged builder for inspection or retry.
///
/// # Lifecycle
///
/// - An empty builder can be finished as the valid empty complex.
/// - A nonempty builder remains unpublished until its vertices span a maximal
///   simplex.
/// - The first maximal simplex crosses Levels 1–5 failure-atomically.
/// - Later insertions use the transactional mutation path of the private
///   proof-bearing owner.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayIncrementalBuilder, DelaunayResult, vertex,
/// };
/// use delaunay::prelude::validation::RefinementError;
///
/// # fn main() -> DelaunayResult<()> {
/// let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
///     DelaunayIncrementalBuilder::new();
/// for vertex in [
///     vertex![0.0, 0.0]?,
///     vertex![1.0, 0.0]?,
///     vertex![0.0, 1.0]?,
/// ] {
///     builder.insert_vertex(vertex)?;
/// }
///
/// let triangulation = builder.finish().map_err(RefinementError::into_reason)?;
/// assert_eq!(triangulation.number_of_vertices(), 3);
/// triangulation.validate()?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
#[must_use = "call finish to publish the accumulated triangulation"]
pub struct DelaunayIncrementalBuilder<K, U, V, const D: usize> {
    state: DelaunayIncrementalBuilderState<K, U, V, D>,
}

impl<const D: usize> DelaunayIncrementalBuilder<AdaptiveKernel<f64>, (), (), D>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    /// Starts an empty incremental builder using the default adaptive kernel and topology.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::DelaunayIncrementalBuilder;
    ///
    /// let builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// assert_eq!(builder.number_of_vertices(), 0);
    /// assert_eq!(builder.number_of_simplices(), 0);
    /// ```
    pub fn new() -> Self {
        Self::with_kernel(AdaptiveKernel::new())
    }

    /// Starts an empty incremental builder with an explicit topology guarantee.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayIncrementalBuilder, TopologyGuarantee};
    ///
    /// let builder = DelaunayIncrementalBuilder::<_, (), (), 2>::with_topology_guarantee(
    ///     TopologyGuarantee::Pseudomanifold,
    /// );
    /// assert_eq!(builder.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
    /// ```
    pub fn with_topology_guarantee(topology_guarantee: TopologyGuarantee) -> Self {
        Self::with_kernel_and_topology_guarantee(AdaptiveKernel::new(), topology_guarantee)
    }
}

impl<const D: usize> Default for DelaunayIncrementalBuilder<AdaptiveKernel<f64>, (), (), D>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, U, V, const D: usize> DelaunayIncrementalBuilder<K, U, V, D>
where
    K: ExactPredicates<D>,
{
    /// Starts an empty incremental builder with a caller-selected kernel.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::RobustKernel;
    /// use delaunay::prelude::construction::DelaunayIncrementalBuilder;
    ///
    /// let builder = DelaunayIncrementalBuilder::<_, u32, (), 3>::with_kernel(RobustKernel::new());
    /// assert_eq!(builder.number_of_vertices(), 0);
    /// ```
    pub fn with_kernel(kernel: K) -> Self {
        Self::with_kernel_and_topology_context(
            kernel,
            TopologyGuarantee::DEFAULT,
            GlobalTopology::DEFAULT,
        )
    }

    /// Starts an empty incremental builder with a kernel and topology guarantee.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::RobustKernel;
    /// use delaunay::prelude::construction::{DelaunayIncrementalBuilder, TopologyGuarantee};
    ///
    /// let builder = DelaunayIncrementalBuilder::<_, (), (), 3>::with_kernel_and_topology_guarantee(
    ///     RobustKernel::new(), TopologyGuarantee::PLManifold,
    /// );
    /// assert_eq!(builder.topology_guarantee(), TopologyGuarantee::PLManifold);
    /// ```
    pub fn with_kernel_and_topology_guarantee(
        kernel: K,
        topology_guarantee: TopologyGuarantee,
    ) -> Self {
        Self::with_kernel_and_topology_context(kernel, topology_guarantee, GlobalTopology::DEFAULT)
    }

    /// Starts an empty incremental builder with complete topology context.
    pub(crate) fn with_kernel_and_topology_context(
        kernel: K,
        topology_guarantee: TopologyGuarantee,
        global_topology: GlobalTopology<D>,
    ) -> Self {
        Self {
            state: DelaunayIncrementalBuilderState::Bootstrap(
                DelaunayBootstrapWorkspace::with_topology_context(
                    kernel,
                    topology_guarantee,
                    global_topology,
                ),
            ),
        }
    }
}

impl<K, U, V, const D: usize> DelaunayIncrementalBuilder<K, U, V, D> {
    /// Returns the number of vertices currently accumulated by the builder.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayIncrementalBuilder, vertex};
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// builder.insert_vertex(vertex![0.0, 1.0]?)?;
    /// assert_eq!(builder.number_of_vertices(), 1);
    /// assert_eq!(builder.number_of_simplices(), 0);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn number_of_vertices(&self) -> usize {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.tds.number_of_vertices(),
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.number_of_vertices()
            }
        }
    }

    /// Returns the number of maximal simplices currently accumulated by the builder.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayIncrementalBuilder, vertex};
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// for v in [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?] {
    ///     builder.insert_vertex(v)?;
    /// }
    /// assert_eq!(builder.number_of_simplices(), 1);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn number_of_simplices(&self) -> usize {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.tds.number_of_simplices(),
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.number_of_simplices()
            }
        }
    }

    /// Returns the current dimension, starting at `-1` for an empty builder.
    ///
    /// Each additional bootstrap vertex raises the dimension by one until `D` is reached.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::DelaunayIncrementalBuilder;
    ///
    /// let builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// assert_eq!(builder.dim(), -1);
    /// ```
    #[must_use]
    pub fn dim(&self) -> i32 {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.tds.dim(),
            DelaunayIncrementalBuilderState::Owner(triangulation) => triangulation.dim(),
        }
    }

    /// Returns the topology guarantee selected for eventual publication.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayIncrementalBuilder, TopologyGuarantee};
    ///
    /// let builder = DelaunayIncrementalBuilder::<_, (), (), 2>::with_topology_guarantee(
    ///     TopologyGuarantee::Pseudomanifold,
    /// );
    /// assert_eq!(builder.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
    /// ```
    #[must_use]
    pub const fn topology_guarantee(&self) -> TopologyGuarantee {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.topology_guarantee,
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.topology_guarantee()
            }
        }
    }

    /// Returns the global topology selected for eventual publication.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayIncrementalBuilder, GlobalTopology};
    ///
    /// let builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// assert_eq!(builder.global_topology(), GlobalTopology::Euclidean);
    /// ```
    #[must_use]
    pub const fn global_topology(&self) -> GlobalTopology<D> {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.global_topology,
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.global_topology()
            }
        }
    }

    /// Returns the high-level topology kind selected for the builder.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayIncrementalBuilder, TopologyKind};
    ///
    /// let builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// assert_eq!(builder.topology_kind(), TopologyKind::Euclidean);
    /// ```
    #[must_use]
    pub const fn topology_kind(&self) -> TopologyKind {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.global_topology.kind(),
            DelaunayIncrementalBuilderState::Owner(triangulation) => triangulation.topology_kind(),
        }
    }

    /// Returns the insertion-time validation policy selected for the builder.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::DelaunayIncrementalBuilder;
    /// use delaunay::prelude::validation::ValidationPolicy;
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// assert!(builder.try_set_validation_policy(ValidationPolicy::Always).is_ok());
    /// assert_eq!(builder.validation_policy(), ValidationPolicy::Always);
    /// ```
    #[must_use]
    pub const fn validation_policy(&self) -> ValidationPolicy {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.validation_policy,
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.validation_policy()
            }
        }
    }

    /// Changes the builder's insertion-time validation policy when compatible.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationConfigurationError`] when the policy cannot support
    /// the selected topology guarantee.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::DelaunayIncrementalBuilder;
    /// use delaunay::prelude::validation::ValidationPolicy;
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// let original = builder.validation_policy();
    /// assert!(builder.try_set_validation_policy(ValidationPolicy::Never).is_err());
    /// assert_eq!(builder.validation_policy(), original);
    /// ```
    pub fn try_set_validation_policy(
        &mut self,
        policy: ValidationPolicy,
    ) -> Result<(), ValidationConfigurationError> {
        match &mut self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => {
                if state.topology_guarantee.is_compatible_with_policy(policy) {
                    state.validation_policy = policy;
                    Ok(())
                } else {
                    Err(
                        ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
                            topology_guarantee: state.topology_guarantee,
                            validation_policy: policy,
                        },
                    )
                }
            }
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.try_set_validation_policy(policy)
            }
        }
    }

    /// Returns the Level 5 checking cadence used by the builder.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::DelaunayIncrementalBuilder;
    /// use delaunay::prelude::repair::DelaunayCheckPolicy;
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// builder.set_delaunay_check_policy(DelaunayCheckPolicy::EveryN(std::num::NonZeroUsize::MIN));
    /// assert!(builder.delaunay_check_policy().should_check(1));
    /// ```
    #[must_use]
    pub const fn delaunay_check_policy(&self) -> DelaunayCheckPolicy {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => {
                state.insertion_state.delaunay_check_policy
            }
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.delaunay_check_policy()
            }
        }
    }

    /// Sets the Level 5 checking cadence used by the builder.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::DelaunayIncrementalBuilder;
    /// use delaunay::prelude::repair::DelaunayCheckPolicy;
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// builder.set_delaunay_check_policy(DelaunayCheckPolicy::EndOnly);
    /// assert!(!builder.delaunay_check_policy().should_check(1));
    /// ```
    pub const fn set_delaunay_check_policy(&mut self, policy: DelaunayCheckPolicy) {
        match &mut self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => {
                state.insertion_state.delaunay_check_policy = policy;
            }
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.set_delaunay_check_policy(policy);
            }
        }
    }

    /// Returns whether the builder's currently assembled simplices are coherently oriented.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayIncrementalBuilder, vertex};
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// for v in [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?] {
    ///     builder.insert_vertex(v)?;
    /// }
    /// assert!(builder.is_coherently_oriented());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn is_coherently_oriented(&self) -> bool {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.tds.is_coherently_oriented(),
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.is_coherently_oriented()
            }
        }
    }

    /// Validates the currently assembled Levels 1–2 state without publishing it.
    ///
    /// # Errors
    ///
    /// Returns the first structural error in the builder state. A successful result does
    /// not imply that enough vertices exist to publish a full-dimensional owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayIncrementalBuilder, vertex};
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// builder.insert_vertex(vertex![0.0, 1.0]?)?;
    /// builder.validate_structure()?;
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn validate_structure(&self) -> Result<(), TdsError> {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.tds.validate_structure(),
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                triangulation.validate_structure()
            }
        }
    }

    /// Returns the cumulative Levels 1–3 report for the published owner state.
    ///
    /// Before the first maximal simplex is published, the builder contains only
    /// a bootstrap workspace and therefore has no owner-level topology to audit.
    /// Call [`validate_structure`](Self::validate_structure) independently when
    /// checking that partial state.
    ///
    /// # Errors
    ///
    /// Returns `Some(Err(report))` when cumulative Levels 1–3 validation finds
    /// one or more violations in the published owner. Bootstrap state returns
    /// `None`, and a valid published owner returns `Some(Ok(()))`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError, vertex,
    /// };
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// #     #[error(transparent)]
    /// #     Incremental(#[from] DelaunayIncrementalBuilderError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// assert!(builder.owner_topology_report().is_none());
    ///
    /// for vertex in [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ] {
    ///     let _ = builder.insert_vertex(vertex)?;
    /// }
    /// std::assert_matches!(builder.owner_topology_report(), Some(Ok(())));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn owner_topology_report(&self) -> Option<Result<(), TriangulationValidationReport>> {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(_) => None,
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                Some(triangulation.as_triangulation().validation_report())
            }
        }
    }

    /// Returns a staged vertex by key without exposing the unpublished owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayIncrementalBuilder, vertex};
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// let key = builder.insert_vertex(vertex![0.0, 1.0]?)?;
    /// assert_eq!(builder.vertex(key).map(|v| *v.point().coords()), Some([0.0, 1.0]));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn vertex(&self, key: VertexKey) -> Option<&Vertex<U, D>> {
        match &self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state.tds.vertex(key),
            DelaunayIncrementalBuilderState::Owner(triangulation) => triangulation.vertex(key),
        }
    }
}

impl<K, U, V, const D: usize> DelaunayIncrementalBuilder<K, U, V, D>
where
    K: ExactPredicates<D>,
{
    /// Incrementally inserts a vertex through the builder.
    ///
    /// After bootstrap, a successful perturbation retry can change the stored
    /// point while preserving its UUID and payload. For exact fidelity compare
    /// the coordinates returned by [`Self::vertex`] at the inserted key with
    /// the original coordinates. Statistics report retries via
    /// [`InsertionStatistics::used_perturbation`].
    ///
    /// # Errors
    ///
    /// Returns:
    ///
    /// - [`Insertion`](DelaunayIncrementalBuilderError::Insertion) when the
    ///   vertex is rejected, including a retryable skip that this strict
    ///   terminal promotes to an error;
    /// - [`BootstrapAssembly`](DelaunayIncrementalBuilderError::BootstrapAssembly)
    ///   when the first maximal simplex cannot be staged;
    /// - [`TdsPublication`](DelaunayIncrementalBuilderError::TdsPublication),
    ///   [`TriangulationPublication`](DelaunayIncrementalBuilderError::TriangulationPublication),
    ///   or [`DelaunayCertification`](DelaunayIncrementalBuilderError::DelaunayCertification)
    ///   when that first simplex cannot cross its Levels 1–5 publication
    ///   boundaries.
    ///
    /// The builder rejects an affinely dependent prefix before committing it.
    /// Publication failures restore the pre-insertion bootstrap, leaving the
    /// builder reusable.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayIncrementalBuilder, vertex};
    ///
    /// let mut builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// let key = builder.insert_vertex(vertex![0.0, 1.0]?)?;
    /// assert!(builder.vertex(key).is_some());
    /// assert_eq!(builder.dim(), 0);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn insert_vertex(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<VertexKey, DelaunayIncrementalBuilderError> {
        match self.insert_best_effort_with_statistics(vertex)? {
            (InsertionOutcome::Inserted { vertex_key, .. }, _) => Ok(vertex_key),
            (InsertionOutcome::Skipped { error }, _) => Err(error.into()),
        }
    }

    /// Inserts a vertex and returns its key, hint and statistics.
    ///
    /// After bootstrap, a successful perturbation retry can change the stored
    /// point while preserving its UUID and payload. For exact fidelity compare
    /// the coordinates returned by [`Self::vertex`] at the inserted key with
    /// the original coordinates. Statistics report retries via
    /// [`InsertionStatistics::used_perturbation`].
    ///
    /// # Errors
    ///
    /// Returns:
    ///
    /// - [`Insertion`](DelaunayIncrementalBuilderError::Insertion) when the
    ///   vertex is rejected, including a retryable skip that this strict
    ///   terminal promotes to an error;
    /// - [`BootstrapAssembly`](DelaunayIncrementalBuilderError::BootstrapAssembly)
    ///   when the first maximal simplex cannot be staged;
    /// - [`TdsPublication`](DelaunayIncrementalBuilderError::TdsPublication),
    ///   [`TriangulationPublication`](DelaunayIncrementalBuilderError::TriangulationPublication),
    ///   or [`DelaunayCertification`](DelaunayIncrementalBuilderError::DelaunayCertification)
    ///   when the first maximal simplex cannot be published through Levels
    ///   1–5.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError, vertex,
    /// };
    /// use delaunay::prelude::insertion::InsertionError;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
    ///     DelaunayIncrementalBuilder::new();
    ///
    /// let vertex = vertex![0.0, 0.0, 0.0]?;
    /// let (outcome, stats) = dt.insert_with_statistics(vertex)?;
    ///
    /// assert!(stats.success());
    /// assert_eq!(dt.vertex(outcome.vertex_key).map(|v| v.point()), Some(vertex.point()));
    ///
    /// let duplicate_vertex = vertex![0.0, 0.0, 0.0]?;
    /// let duplicate = dt.insert_with_statistics(duplicate_vertex);
    /// std::assert_matches!(
    ///     duplicate,
    ///     Err(DelaunayIncrementalBuilderError::Insertion { source })
    ///         if matches!(source.as_ref(), InsertionError::DuplicateCoordinates { .. })
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert_with_statistics(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<(InsertedVertex, InsertionStatistics), DelaunayIncrementalBuilderError> {
        match self.insert_best_effort_with_statistics(vertex)? {
            (InsertionOutcome::Inserted { vertex_key, hint }, statistics) => {
                Ok((InsertedVertex { vertex_key, hint }, statistics))
            }
            (InsertionOutcome::Skipped { error }, _) => Err(error.into()),
        }
    }

    /// Inserts a vertex and reports skipped inputs in the returned outcome.
    ///
    /// After bootstrap, a successful perturbation retry can change the stored
    /// point while preserving its UUID and payload. For exact fidelity compare
    /// the coordinates returned by [`Self::vertex`] at the inserted key with
    /// the original coordinates. Statistics report retries via
    /// [`InsertionStatistics::used_perturbation`].
    ///
    /// A duplicate coordinate with a fresh UUID returns `Ok` with
    /// [`InsertionOutcome::Skipped`] and [`InsertionStatistics::skipped_duplicate`]
    /// set, even though the duplicate is non-retryable. Retryable failures,
    /// including a dependent bootstrap prefix, also return a skip.
    /// Use [`Self::insert_with_statistics`] to
    /// treat either kind of skip as an error.
    ///
    /// # Errors
    ///
    /// - [`Insertion`](DelaunayIncrementalBuilderError::Insertion) for a
    ///   non-retryable insertion failure other than duplicate coordinates,
    /// - [`BootstrapAssembly`](DelaunayIncrementalBuilderError::BootstrapAssembly)
    ///   when the first maximal simplex cannot be staged;
    /// - [`TdsPublication`](DelaunayIncrementalBuilderError::TdsPublication),
    ///   [`TriangulationPublication`](DelaunayIncrementalBuilderError::TriangulationPublication),
    ///   or [`DelaunayCertification`](DelaunayIncrementalBuilderError::DelaunayCertification)
    ///   when the first maximal simplex cannot be published through Levels
    ///   1–5.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayIncrementalBuilder, vertex};
    /// use delaunay::prelude::insertion::InsertionOutcome;
    /// use std::assert_matches;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
    ///     DelaunayIncrementalBuilder::new();
    ///
    /// let (outcome, stats) = dt
    ///     .insert_best_effort_with_statistics(vertex![0.0, 0.0, 0.0]?)?;
    ///
    /// assert!(stats.success());
    /// assert_matches!(outcome, InsertionOutcome::Inserted { .. });
    ///
    /// let vertices_before_duplicate = dt.number_of_vertices();
    /// let (duplicate_outcome, duplicate_stats) = dt
    ///     .insert_best_effort_with_statistics(vertex![0.0, 0.0, 0.0]?)?;
    ///
    /// assert_matches!(duplicate_outcome, InsertionOutcome::Skipped { .. });
    /// assert!(duplicate_stats.skipped_duplicate());
    /// assert_eq!(dt.number_of_vertices(), vertices_before_duplicate);
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert_best_effort_with_statistics(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<(InsertionOutcome, InsertionStatistics), DelaunayIncrementalBuilderError> {
        let state = match &mut self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => state,
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                return triangulation
                    .insert_best_effort_with_statistics(vertex)
                    .map_err(Into::into);
            }
        };
        let statistics = |result| InsertionStatistics {
            attempts: 1,
            simplices_removed_during_repair: 0,
            result,
        };
        if let Some(error) = state.duplicate_coordinates_error(vertex.point().coords()) {
            return Ok((
                InsertionOutcome::Skipped { error },
                statistics(InsertionResult::SkippedDuplicate),
            ));
        }

        // Kernel::clone is caller code and may unwind. Prepare it before opening
        // the journal. Only first publication can fail after updating the grid,
        // so only that attempt needs its complete backup, including usability.
        let publication = (state.vertex_keys.len() == D).then(|| {
            (
                state.kernel.clone(),
                state.spatial_index.clone(),
                state.insertion_state,
            )
        });
        let savepoint = state.tds.begin_rollback_savepoint();
        // UUID rejection can drop the incoming payload before insert returns.
        // Guard the savepoint until the vertex has been staged successfully.
        let mut staging = DropGuard::new((state, savepoint), |(state, savepoint)| {
            state.tds.rollback_savepoint(savepoint);
        });
        let InsertedVertex { vertex_key, hint } = match staging.0.insert_distinct_vertex(vertex) {
            Ok(inserted) => inserted,
            Err(error) => {
                return match error {
                    DelaunayIncrementalBuilderError::Insertion { source }
                        if source.is_retryable() =>
                    {
                        Ok((
                            InsertionOutcome::Skipped { error: *source },
                            statistics(InsertionResult::SkippedDegeneracy),
                        ))
                    }
                    other => Err(other),
                };
            }
        };

        let (state, savepoint) = DropGuard::dismiss(staging);
        state.insertion_state.last_inserted_simplex = hint;
        state.insertion_state.delaunay_repair_insertion_count = state
            .insertion_state
            .delaunay_repair_insertion_count
            .saturating_add(1);
        if let Some((kernel, spatial_index_before, insertion_state_before)) = publication {
            let owner = state.try_into_owner_after_insertion(
                kernel,
                savepoint,
                vertex_key,
                spatial_index_before,
                insertion_state_before,
            )?;
            self.state = DelaunayIncrementalBuilderState::Owner(owner);
        } else {
            state.tds.commit_savepoint(savepoint);
        }

        Ok((
            InsertionOutcome::Inserted { vertex_key, hint },
            statistics(InsertionResult::Inserted),
        ))
    }
}

impl<K, U, V, const D: usize> DelaunayIncrementalBuilder<K, U, V, D>
where
    K: ExactPredicates<D>,
{
    /// Consumes the builder and returns its owner only after Levels 1–5 validation.
    ///
    /// # Errors
    ///
    /// Every failure returns the unchanged builder and its typed reason in a
    /// [`RefinementError`]. Use [`RefinementError::into_owner`] to recover the
    /// builder and resume insertion, or [`RefinementError::into_parts`] to keep
    /// both the builder and diagnostic. Callers that deliberately discard the
    /// builder can propagate only the reason with
    /// `.map_err(RefinementError::into_reason)`.
    ///
    /// Returns
    /// [`IncompleteBootstrap`](DelaunayIncrementalBuilderError::IncompleteBootstrap)
    /// when the builder contains between one and `D` vertices and therefore no
    /// maximal simplex. An empty builder is complete and publishes the valid
    /// empty complex.
    ///
    /// Empty-bootstrap publication can also return
    /// [`TdsPublication`](DelaunayIncrementalBuilderError::TdsPublication),
    /// [`TriangulationPublication`](DelaunayIncrementalBuilderError::TriangulationPublication),
    /// or [`DelaunayCertification`](DelaunayIncrementalBuilderError::DelaunayCertification)
    /// if the corresponding proof boundary rejects the empty complex. A
    /// builder that already owns a triangulation returns
    /// [`FinalValidation`](DelaunayIncrementalBuilderError::FinalValidation)
    /// if its cumulative Levels 1–5 audit fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError};
    ///
    /// # fn main() -> Result<(), DelaunayIncrementalBuilderError> {
    /// let builder = DelaunayIncrementalBuilder::<_, (), (), 2>::new();
    /// let owner = builder.finish().map_err(|failure| failure.into_reason())?;
    /// assert_eq!(owner.number_of_vertices(), 0);
    /// assert!(owner.validate().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn finish(
        self,
    ) -> Result<
        DelaunayTriangulation<K, U, V, D>,
        RefinementError<Self, DelaunayIncrementalBuilderError>,
    > {
        match self.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => {
                let vertex_count = state.tds.number_of_vertices();
                if vertex_count != 0 {
                    return Err(RefinementError::new(
                        Self {
                            state: DelaunayIncrementalBuilderState::Bootstrap(state),
                        },
                        DelaunayIncrementalBuilderError::IncompleteBootstrap {
                            dimension: D,
                            vertex_count,
                        },
                    ));
                }
                state.try_into_owner().map_err(|failure| {
                    let (state, reason) = failure.into_parts();
                    RefinementError::new(
                        Self {
                            state: DelaunayIncrementalBuilderState::Bootstrap(state),
                        },
                        reason,
                    )
                })
            }
            DelaunayIncrementalBuilderState::Owner(triangulation) => {
                if let Err(source) = triangulation.validate() {
                    return Err(RefinementError::new(
                        Self {
                            state: DelaunayIncrementalBuilderState::Owner(triangulation),
                        },
                        DelaunayIncrementalBuilderError::FinalValidation { source },
                    ));
                }
                Ok(triangulation)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::simplex::SimplexValidationError;
    use crate::geometry::kernel::{Kernel, RobustKernel};
    use crate::geometry::point::Point;
    use crate::geometry::traits::coordinate::CoordinateConversionError;
    use crate::vertex;

    use std::assert_matches;
    use std::fmt::Debug;
    use std::{
        cell::Cell,
        num::NonZeroUsize,
        panic::{AssertUnwindSafe, catch_unwind},
        rc::Rc,
    };

    #[derive(Debug, Default)]
    struct PanicControl {
        clones: Cell<usize>,
        panic_at_clone: Cell<usize>,
        panic_at_predicate: Cell<bool>,
        panic_on_drop: Cell<bool>,
    }

    #[derive(Debug)]
    struct UnwindingKernel(Rc<PanicControl>);

    impl Clone for UnwindingKernel {
        fn clone(&self) -> Self {
            let count = self.0.clones.get() + 1;
            self.0.clones.set(count);
            assert_ne!(
                count,
                self.0.panic_at_clone.get(),
                "injected kernel clone panic"
            );
            Self(Rc::clone(&self.0))
        }
    }

    impl Drop for UnwindingKernel {
        fn drop(&mut self) {
            assert!(
                !self.0.panic_on_drop.replace(false),
                "injected kernel drop panic"
            );
        }
    }

    impl Kernel<2> for UnwindingKernel {
        type Scalar = f64;

        fn orientation(&self, points: &[Point<2>]) -> Result<i32, CoordinateConversionError> {
            assert!(!self.0.panic_at_predicate.get(), "injected predicate panic");
            AdaptiveKernel::new().orientation(points)
        }

        fn in_sphere(
            &self,
            points: &[Point<2>],
            query: &Point<2>,
        ) -> Result<i32, CoordinateConversionError> {
            assert!(!self.0.panic_at_predicate.get(), "injected predicate panic");
            AdaptiveKernel::new().in_sphere(points, query)
        }
    }

    impl ExactPredicates<2> for UnwindingKernel {}

    fn assert_bootstrap_unwind_atomicity(panic_at_clone: usize, panic_at_predicate: bool) {
        let control = Rc::new(PanicControl::default());
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::with_kernel(UnwindingKernel(Rc::clone(&control)));
        let vertices = [
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];
        builder.insert_vertex(vertices[0]).unwrap();
        builder.insert_vertex(vertices[1]).unwrap();
        let DelaunayIncrementalBuilderState::Bootstrap(before) = &builder.state else {
            panic!("partial bootstrap")
        };
        let storage_before = format!("{:?}", before.tds);
        let owner_before = before.tds.topology_owner_id();
        let generation_before = before.tds.topology_generation();
        let keys_before = before.vertex_keys.clone();
        let insertion_before = format!("{:?}", before.insertion_state);
        let grid_before = before.spatial_index.as_ref().unwrap().debug_snapshot();
        let metadata_before = (
            before.topology_guarantee,
            before.global_topology,
            before.validation_policy,
            before.euclidean_report_domain,
        );
        control.clones.set(0);
        control.panic_at_clone.set(panic_at_clone);
        control.panic_at_predicate.set(panic_at_predicate);

        let result = catch_unwind(AssertUnwindSafe(|| builder.insert_vertex(vertices[2])));
        assert!(result.is_err(), "the selected callback must unwind");
        let DelaunayIncrementalBuilderState::Bootstrap(restored) = &builder.state else {
            panic!("unwind must retain bootstrap")
        };
        assert_eq!(restored.tds.topology_owner_id(), owner_before);
        assert_eq!(restored.tds.topology_generation(), generation_before);
        assert_eq!(format!("{:?}", restored.tds), storage_before);
        assert_eq!(restored.vertex_keys, keys_before);
        assert_eq!(format!("{:?}", restored.insertion_state), insertion_before);
        assert_eq!(
            restored.spatial_index.as_ref().unwrap().debug_snapshot(),
            grid_before
        );
        assert_eq!(
            (
                restored.topology_guarantee,
                restored.global_topology,
                restored.validation_policy,
                restored.euclidean_report_domain
            ),
            metadata_before
        );

        control.panic_at_clone.set(0);
        control.panic_at_predicate.set(false);
        builder.insert_vertex(vertices[2]).unwrap();
        let owner = builder.finish().unwrap();
        owner.validate().unwrap();
        assert_eq!(owner.tri.tds.topology_owner_id(), owner_before);
        for (key, vertex) in keys_before.iter().zip(&vertices) {
            assert_eq!(owner.tri.tds.vertex(*key).unwrap().uuid(), vertex.uuid());
        }
        assert!(
            owner
                .tri
                .tds
                .vertex_key_from_uuid(&vertices[2].uuid())
                .is_some()
        );
    }

    #[test]
    fn bootstrap_first_kernel_clone_unwind_restores_original_storage() {
        assert_bootstrap_unwind_atomicity(1, false);
    }

    #[test]
    fn bootstrap_publication_avoids_redundant_clone_and_kernel_predicates() {
        let control = Rc::new(PanicControl::default());
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::with_kernel(UnwindingKernel(Rc::clone(&control)));
        let first = vertex![0.0, 0.0].unwrap();
        builder.insert_vertex(first).unwrap();
        builder.insert_vertex(vertex![1.0, 0.0].unwrap()).unwrap();
        // At the publication boundary, duplicate coordinates take precedence
        // over the repeated UUID and must not prepare a publication kernel.
        let (outcome, stats) = builder.insert_best_effort_with_statistics(first).unwrap();
        assert_matches!(
            outcome,
            InsertionOutcome::Skipped {
                error: InsertionError::DuplicateCoordinates { .. }
            }
        );
        assert_eq!(stats.result, InsertionResult::SkippedDuplicate);
        assert_eq!(stats.attempts, 1);
        assert_eq!(control.clones.get(), 0);
        control.panic_at_clone.set(2);
        control.panic_at_predicate.set(true);
        // Both previously suspected post-mutation callbacks are armed. The
        // original input must now publish without either callback being needed.
        builder.insert_vertex(vertex![0.0, 1.0].unwrap()).unwrap();
        control.panic_at_clone.set(0);
        control.panic_at_predicate.set(false);
        builder.finish().unwrap().validate().unwrap();
    }

    macro_rules! test_incremental_builder {
        ($dim:expr, [$($simplex_coords:expr),+ $(,)?], $interior_point:expr) => {
            pastey::paste! {
                #[test]
                fn [<incremental_builder_bootstraps_and_continues_in_ $dim d>]() {
                    let mut builder: DelaunayIncrementalBuilder<_, (), (), $dim> =
                        DelaunayIncrementalBuilder::new();
                    let initial_vertices = vec![$(vertex!($simplex_coords).unwrap()),+];
                    assert_eq!(initial_vertices.len(), $dim + 1);

                    for (index, vertex) in initial_vertices.iter().take($dim).enumerate() {
                        builder.insert_vertex(*vertex).unwrap();
                        assert_eq!(builder.number_of_vertices(), index + 1);
                        assert_eq!(builder.number_of_simplices(), 0);
                        assert!(matches!(
                            builder.state,
                            DelaunayIncrementalBuilderState::Bootstrap(_)
                        ));
                    }

                    builder.insert_vertex(*initial_vertices.last().unwrap()).unwrap();
                    assert_eq!(builder.number_of_vertices(), $dim + 1);
                    assert_eq!(builder.number_of_simplices(), 1);
                    assert!(matches!(
                        builder.state,
                        DelaunayIncrementalBuilderState::Owner(_)
                    ));

                    builder.insert_vertex(vertex!($interior_point).unwrap()).unwrap();
                    let triangulation = builder.finish().unwrap();
                    assert_eq!(triangulation.number_of_vertices(), $dim + 2);
                    assert!(triangulation.number_of_simplices() > 1);
                    assert!(triangulation.validate().is_ok());
                }
            }
        };
    }

    test_incremental_builder!(2, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [0.2, 0.2]);

    test_incremental_builder!(
        3,
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ],
        [0.2, 0.2, 0.2]
    );

    test_incremental_builder!(
        4,
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ],
        [0.1, 0.1, 0.1, 0.1]
    );

    test_incremental_builder!(
        5,
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0]
        ],
        [0.1, 0.1, 0.1, 0.1, 0.1]
    );

    #[test]
    fn builder_bootstraps_with_custom_kernel() {
        let mut builder: DelaunayIncrementalBuilder<RobustKernel<f64>, (), (), 3> =
            DelaunayIncrementalBuilder::with_kernel(RobustKernel::new());

        builder
            .insert_vertex(vertex![0.0, 0.0, 0.0].unwrap())
            .unwrap();
        builder
            .insert_vertex(vertex![1.0, 0.0, 0.0].unwrap())
            .unwrap();
        builder
            .insert_vertex(vertex![0.0, 1.0, 0.0].unwrap())
            .unwrap();
        assert_eq!(builder.number_of_simplices(), 0);

        builder
            .insert_vertex(vertex![0.0, 0.0, 1.0].unwrap())
            .unwrap();
        let triangulation = builder.finish().unwrap();
        assert_eq!(triangulation.number_of_simplices(), 1);
        assert!(triangulation.validate().is_ok());
    }

    #[test]
    fn first_publication_preserves_all_bootstrap_vertex_keys() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::new();
        let keys = [
            builder.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap(),
            builder.insert_vertex(vertex![1.0, 0.0].unwrap()).unwrap(),
            builder.insert_vertex(vertex![0.0, 1.0].unwrap()).unwrap(),
        ];

        assert!(matches!(
            builder.state,
            DelaunayIncrementalBuilderState::Owner(_)
        ));
        assert!(keys.into_iter().all(|key| builder.vertex(key).is_some()));
    }

    #[test]
    fn empty_builder_publishes_as_the_verified_empty_delaunay_triangulation() {
        let builder: DelaunayIncrementalBuilder<_, (), (), 2> = DelaunayIncrementalBuilder::new();

        let triangulation = builder.finish().unwrap();
        assert_eq!(triangulation.number_of_vertices(), 0);
        assert!(triangulation.validate().is_ok());
    }

    #[test]
    fn bootstrap_configuration_and_structure_are_observable_before_publication() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::default();

        assert_eq!(builder.number_of_vertices(), 0);
        assert_eq!(builder.number_of_simplices(), 0);
        assert_eq!(builder.dim(), -1);
        assert_eq!(builder.topology_guarantee(), TopologyGuarantee::PLManifold);
        assert_eq!(builder.global_topology(), GlobalTopology::Euclidean);
        assert_eq!(builder.topology_kind(), TopologyKind::Euclidean);
        assert_eq!(builder.validation_policy(), ValidationPolicy::ExplicitOnly);
        assert_eq!(
            builder.delaunay_check_policy(),
            DelaunayCheckPolicy::EndOnly
        );
        assert!(builder.is_coherently_oriented());
        assert!(builder.validate_structure().is_ok());

        builder
            .try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();
        let every_two = NonZeroUsize::new(2).unwrap();
        builder.set_delaunay_check_policy(DelaunayCheckPolicy::EveryN(every_two));
        assert_eq!(builder.validation_policy(), ValidationPolicy::Always);
        assert_eq!(
            builder.delaunay_check_policy(),
            DelaunayCheckPolicy::EveryN(every_two)
        );

        let vertex_key = builder.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        assert!(builder.vertex(vertex_key).is_some());
        assert_eq!(builder.number_of_vertices(), 1);
    }

    #[test]
    fn bootstrap_rejects_an_incompatible_validation_policy_without_mutation() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);
        let policy_before = builder.validation_policy();

        let error = builder
            .try_set_validation_policy(ValidationPolicy::Never)
            .unwrap_err();

        assert_eq!(
            error,
            ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
                topology_guarantee: TopologyGuarantee::PLManifold,
                validation_policy: ValidationPolicy::Never,
            }
        );
        assert_eq!(builder.validation_policy(), policy_before);
    }

    #[test]
    fn bootstrap_rejects_dependent_prefix_and_remains_completable() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 3> =
            DelaunayIncrementalBuilder::new();
        let origin = builder
            .insert_vertex(vertex![0.0, 0.0, 0.0].unwrap())
            .unwrap();
        let unit = builder
            .insert_vertex(vertex![1.0, 0.0, 0.0].unwrap())
            .unwrap();
        let error = builder
            .insert_vertex(vertex![2.0, 0.0, 0.0].unwrap())
            .unwrap_err();
        assert!(
            matches!(error, DelaunayIncrementalBuilderError::Insertion { source }
            if matches!(*source, InsertionError::CavityFilling {
                reason: CavityFillingError::InitialSimplexConstruction {
                    reason: InitialSimplexConstructionError::GeometricDegeneracy { .. }
                }
            }))
        );
        let repeated = Vertex::try_new_with_uuid(
            Point::try_new([2.0, 0.0, 0.0]).unwrap(),
            builder.vertex(unit).unwrap().uuid(),
            None,
        )
        .unwrap();
        assert_matches!(builder.insert_best_effort_with_statistics(repeated),
            Err(DelaunayIncrementalBuilderError::Insertion { source })
            if matches!(*source, InsertionError::DuplicateUuid { .. }));
        let (outcome, stats) = builder
            .insert_best_effort_with_statistics(vertex![2.0, 0.0, 0.0].unwrap())
            .unwrap();
        assert_matches!(outcome, InsertionOutcome::Skipped { error } if error.is_retryable());
        assert_eq!(stats.result, InsertionResult::SkippedDegeneracy);
        let mut recovered = builder.finish().unwrap_err().into_owner();
        assert_eq!(recovered.number_of_vertices(), 2);
        recovered
            .insert_vertex(vertex![0.0, 1.0, 0.0].unwrap())
            .unwrap();
        recovered
            .insert_vertex(vertex![0.0, 0.0, 1.0].unwrap())
            .unwrap();
        let tri = recovered.finish().unwrap();
        assert_eq!(tri.vertex(origin).unwrap().point().coords(), &[0.0; 3]);
        assert_eq!(tri.vertex(unit).unwrap().point().coords(), &[1.0, 0.0, 0.0]);
        tri.validate().unwrap();
    }

    #[test]
    fn bootstrap_accepts_independent_prefix_when_squared_height_underflows() {
        // The Gram determinant for (1,0,0) and (2,h,0) is h². Even the
        // smallest positive binary64 height gives a strictly positive result.
        let h = f64::from_bits(1);
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 3> =
            DelaunayIncrementalBuilder::new();
        builder
            .insert_vertex(vertex![0.0, 0.0, 0.0].unwrap())
            .unwrap();
        builder
            .insert_vertex(vertex![1.0, 0.0, 0.0].unwrap())
            .unwrap();
        let key = builder
            .insert_vertex(vertex![2.0, h, 0.0].unwrap())
            .unwrap();
        assert_eq!(builder.number_of_vertices(), 3);
        assert_eq!(
            builder.vertex(key).unwrap().point().coords()[1].to_bits(),
            1
        );
    }

    #[test]
    fn subnormal_bootstrap_separation_is_distinct_but_coincidence_is_not() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::new();
        let x = f64::from_bits(1 << 24);
        builder.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        let key = builder.insert_vertex(vertex![x, 0.0].unwrap()).unwrap();
        assert_eq!(
            builder.vertex(key).unwrap().point().coords()[0].to_bits(),
            x.to_bits()
        );
        let err = builder.insert_vertex(vertex![x, 0.0].unwrap()).unwrap_err();
        assert!(
            matches!(err, DelaunayIncrementalBuilderError::Insertion { source }
            if matches!(*source, InsertionError::DuplicateCoordinates { .. }))
        );
        let (outcome, stats) = builder
            .insert_best_effort_with_statistics(vertex![x, 0.0].unwrap())
            .unwrap();
        assert!(matches!(
            outcome,
            InsertionOutcome::Skipped {
                error: InsertionError::DuplicateCoordinates { .. }
            }
        ));
        assert_eq!(stats.result, InsertionResult::SkippedDuplicate);
        assert_eq!(builder.number_of_vertices(), 2);
    }

    #[test]
    fn bootstrap_duplicate_check_handles_an_overflowing_squared_tolerance() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::new();
        builder
            .insert_vertex(vertex![1.0e308, -1.0e308].unwrap())
            .unwrap();

        // Cover an exact duplicate and a finite displacement whose square
        // overflows; both must satisfy the same scale-aware tolerance.
        for coordinate in [1.0e308, 1.0e308 + 1.0e293] {
            let (outcome, statistics) = builder
                .insert_best_effort_with_statistics(vertex![coordinate, -1.0e308].unwrap())
                .unwrap();

            assert!(matches!(
                outcome,
                InsertionOutcome::Skipped {
                    error: InsertionError::DuplicateCoordinates { .. }
                }
            ));
            assert_eq!(statistics.result, InsertionResult::SkippedDuplicate);
            assert_eq!(builder.number_of_vertices(), 1);
            assert_eq!(builder.number_of_simplices(), 0);
        }
    }

    #[test]
    fn verified_builder_forwards_configuration_and_survives_a_skipped_insertion() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::new();
        let first_key = builder.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        builder.insert_vertex(vertex![1.0, 0.0].unwrap()).unwrap();
        builder.insert_vertex(vertex![0.0, 1.0].unwrap()).unwrap();
        assert!(matches!(
            builder.state,
            DelaunayIncrementalBuilderState::Owner(_)
        ));

        builder
            .try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();
        let every_two = NonZeroUsize::new(2).unwrap();
        builder.set_delaunay_check_policy(DelaunayCheckPolicy::EveryN(every_two));

        assert_eq!(builder.number_of_vertices(), 3);
        assert_eq!(builder.number_of_simplices(), 1);
        assert_eq!(builder.dim(), 2);
        assert_eq!(builder.topology_guarantee(), TopologyGuarantee::PLManifold);
        assert_eq!(builder.global_topology(), GlobalTopology::Euclidean);
        assert_eq!(builder.topology_kind(), TopologyKind::Euclidean);
        assert_eq!(builder.validation_policy(), ValidationPolicy::Always);
        assert_eq!(
            builder.delaunay_check_policy(),
            DelaunayCheckPolicy::EveryN(every_two)
        );
        assert!(builder.vertex(first_key).is_some());
        assert!(builder.is_coherently_oriented());
        assert!(builder.validate_structure().is_ok());

        let error = builder
            .insert_vertex(vertex![0.0, 0.0].unwrap())
            .unwrap_err();
        assert!(matches!(
            error,
            DelaunayIncrementalBuilderError::Insertion { source }
                if matches!(source.as_ref(), InsertionError::DuplicateCoordinates { .. })
        ));
        assert_eq!(builder.number_of_vertices(), 3);
        assert!(builder.vertex(first_key).is_some());

        let triangulation = builder.finish().unwrap();
        assert_eq!(triangulation.validation_policy(), ValidationPolicy::Always);
        assert_eq!(
            triangulation.delaunay_check_policy(),
            DelaunayCheckPolicy::EveryN(every_two)
        );
        assert!(triangulation.validate().is_ok());
    }

    #[test]
    fn partial_bootstrap_rejection_preserves_workspace_identity() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::new();
        builder.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        let DelaunayIncrementalBuilderState::Bootstrap(state) = &builder.state else {
            panic!("one vertex cannot publish a 2D owner");
        };
        let identity = state.tds.topology_owner_id();
        let generation = state.tds.topology_generation();

        let failure = builder.finish().unwrap_err();
        assert_eq!(
            failure.reason(),
            &DelaunayIncrementalBuilderError::IncompleteBootstrap {
                dimension: 2,
                vertex_count: 1,
            }
        );
        let DelaunayIncrementalBuilderState::Bootstrap(state) = &failure.owner().state else {
            panic!("rejected finish must retain the bootstrap workspace");
        };
        assert_eq!(state.tds.topology_owner_id(), identity);
        assert_eq!(state.tds.topology_generation(), generation);
    }

    #[test]
    fn empty_finish_failure_restores_workspace_for_retry() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::new();
        let DelaunayIncrementalBuilderState::Bootstrap(state) = &mut builder.state else {
            panic!("empty builder must retain a bootstrap workspace");
        };
        // Force a later proof boundary to fail after TDS publication.
        state.validation_policy = ValidationPolicy::Never;
        let identity = state.tds.topology_owner_id();
        let generation = state.tds.topology_generation();
        let failure = builder.finish().unwrap_err();
        assert!(matches!(
            failure.reason(),
            DelaunayIncrementalBuilderError::TriangulationPublication {
                source: TriangulationBuilderError::ValidationConfiguration { .. }
            }
        ));
        let mut recovered = failure.into_owner();
        let DelaunayIncrementalBuilderState::Bootstrap(state) = &recovered.state else {
            panic!("empty publication failure must restore bootstrap state");
        };
        assert_eq!(state.tds.topology_owner_id(), identity);
        assert_eq!(state.tds.topology_generation(), generation);
        assert_eq!(state.tds.number_of_vertices(), 0);
        assert_eq!(state.tds.number_of_simplices(), 0);
        assert_eq!(state.validation_policy, ValidationPolicy::Never);
        recovered
            .try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();
        let finished = recovered.finish().unwrap();
        finished.validate().unwrap();
        assert_eq!(
            finished.into_triangulation().into_tds().topology_owner_id(),
            identity
        );
    }

    #[test]
    fn final_validation_failure_retains_the_original_owner() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::new();
        for vertex in [vertex![0.0, 0.0], vertex![1.0, 0.0], vertex![0.0, 1.0]] {
            builder.insert_vertex(vertex.unwrap()).unwrap();
        }
        let DelaunayIncrementalBuilderState::Owner(owner) = &mut builder.state else {
            panic!("three noncollinear vertices must publish the internal owner");
        };
        // Inject a higher-layer violation using a checked Levels 1–2 mutation.
        let keys: Vec<_> = owner.tri.tds.simplex_keys().collect();
        owner.tri.tds.remove_simplices_by_keys(&keys).unwrap();
        let expected = serde_json::to_value(&owner.tri.tds).unwrap();
        let identity = owner.tri.tds.topology_owner_id();
        let generation = owner.tri.tds.generation();

        let failure = builder.finish().unwrap_err();
        assert!(matches!(
            failure.reason(),
            DelaunayIncrementalBuilderError::FinalValidation { .. }
        ));
        let DelaunayIncrementalBuilderState::Owner(owner) = &failure.owner().state else {
            panic!("failed final audit must retain the existing owner state");
        };
        assert_eq!(owner.tri.tds.topology_owner_id(), identity);
        assert_eq!(owner.tri.tds.generation(), generation);
        assert_eq!(serde_json::to_value(&owner.tri.tds).unwrap(), expected);
    }

    #[test]
    fn failed_first_publication_restores_the_exact_bootstrap_owner() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::with_kernel_and_topology_context(
                AdaptiveKernel::new(),
                TopologyGuarantee::PLManifold,
                GlobalTopology::Euclidean,
            );
        let first_key = builder.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        let second_key = builder.insert_vertex(vertex![1.0, 0.0].unwrap()).unwrap();

        let DelaunayIncrementalBuilderState::Bootstrap(state) = &mut builder.state else {
            panic!("two 2D vertices cannot publish");
        };
        state.validation_policy = ValidationPolicy::Never;

        let (owner_before, generation_before, insertion_count_before) = match &builder.state {
            DelaunayIncrementalBuilderState::Bootstrap(state) => (
                state.tds.topology_owner_id(),
                state.tds.topology_generation(),
                state.insertion_state.delaunay_repair_insertion_count,
            ),
            DelaunayIncrementalBuilderState::Owner(_) => {
                panic!("two 2D vertices cannot publish")
            }
        };

        let failure = builder
            .insert_vertex(vertex![0.0, 1.0].unwrap())
            .unwrap_err();
        assert!(
            matches!(
                &failure,
                DelaunayIncrementalBuilderError::TriangulationPublication { .. }
            ),
            "unexpected publication failure: {failure:?}"
        );

        let DelaunayIncrementalBuilderState::Bootstrap(state) = &builder.state else {
            panic!("failed publication must restore bootstrap state");
        };
        assert_eq!(state.tds.topology_owner_id(), owner_before);
        assert_eq!(state.tds.topology_generation(), generation_before);
        assert_eq!(
            state.insertion_state.delaunay_repair_insertion_count,
            insertion_count_before
        );
        assert_eq!(state.tds.number_of_vertices(), 2);
        assert_eq!(state.tds.number_of_simplices(), 0);
        assert!(state.tds.vertex(first_key).is_some());
        assert!(state.tds.vertex(second_key).is_some());

        let retry = builder
            .insert_vertex(vertex![0.0, 1.0].unwrap())
            .unwrap_err();
        assert!(
            matches!(
                &retry,
                DelaunayIncrementalBuilderError::TriangulationPublication { .. }
            ),
            "unexpected retry failure: {retry:?}"
        );
    }

    #[test]
    fn failed_bootstrap_assembly_restores_the_exact_preinsertion_workspace() {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), 2> =
            DelaunayIncrementalBuilder::new();
        let first_key = builder.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        let second_key = builder.insert_vertex(vertex![1.0, 0.0].unwrap()).unwrap();

        let DelaunayIncrementalBuilderState::Bootstrap(state) = &mut builder.state else {
            panic!("two 2D vertices cannot publish");
        };
        state.vertex_keys[1] = first_key;
        let owner_before = state.tds.topology_owner_id();
        let generation_before = state.tds.topology_generation();
        let vertex_keys_before = state.vertex_keys.clone();

        let failure = builder
            .insert_vertex(vertex![0.0, 1.0].unwrap())
            .unwrap_err();
        assert!(matches!(
            failure,
            DelaunayIncrementalBuilderError::BootstrapAssembly {
                source: TdsDraftInsertionError::SimplexCreation {
                    source: SimplexValidationError::DuplicateVertices,
                },
            }
        ));

        let DelaunayIncrementalBuilderState::Bootstrap(state) = &builder.state else {
            panic!("failed assembly must restore bootstrap state");
        };
        assert_eq!(state.tds.topology_owner_id(), owner_before);
        assert_eq!(state.tds.topology_generation(), generation_before);
        assert_eq!(state.vertex_keys, vertex_keys_before);
        assert_eq!(state.tds.number_of_vertices(), 2);
        assert_eq!(state.tds.number_of_simplices(), 0);
        assert!(state.tds.vertex(first_key).is_some());
        assert!(state.tds.vertex(second_key).is_some());
    }

    #[test]
    fn failed_publication_restores_spatial_index_before_valid_retry() {
        assert_failed_publication_restores_workspace(
            DelaunayIncrementalBuilder::new(),
            |builder| {
                assert!(
                    builder
                        .insert_vertex(vertex![1.0e10, 0.0].unwrap())
                        .is_err()
                );
            },
        );
    }

    #[test]
    fn rejected_kernel_drop_unwinds_after_restoring_bootstrap() {
        let control = Rc::new(PanicControl::default());
        let builder = DelaunayIncrementalBuilder::with_kernel(UnwindingKernel(Rc::clone(&control)));
        assert_failed_publication_restores_workspace(builder, |builder| {
            control.panic_on_drop.set(true);
            let result = catch_unwind(AssertUnwindSafe(|| {
                builder.insert_vertex(vertex![1.0e10, 0.0].unwrap())
            }));
            let payload = result.expect_err("the rejected kernel must be dropped");
            assert_eq!(
                payload.downcast_ref::<&str>(),
                Some(&"injected kernel drop panic")
            );
        });
    }

    #[derive(Debug, Default)]
    struct BootstrapPayload {
        panic_on_drop: bool,
    }

    impl Drop for BootstrapPayload {
        fn drop(&mut self) {
            assert!(!self.panic_on_drop, "injected vertex payload drop panic");
        }
    }

    fn reject_with_panicking_payload(duplicate_uuid: bool) {
        assert_failed_publication_restores_workspace(
            DelaunayIncrementalBuilder::with_kernel(AdaptiveKernel::new()),
            |builder| {
                let mut vertex =
                    vertex![1.0e10, 0.0; data = BootstrapPayload { panic_on_drop: true }].unwrap();
                if duplicate_uuid {
                    let DelaunayIncrementalBuilderState::Bootstrap(state) = &builder.state else {
                        panic!("expected bootstrap");
                    };
                    let uuid = state.tds.vertex(state.vertex_keys[0]).unwrap().uuid();
                    vertex = Vertex::try_new_with_uuid(*vertex.point(), uuid, vertex.data.take())
                        .unwrap();
                }
                let result = catch_unwind(AssertUnwindSafe(|| builder.insert_vertex(vertex)));
                let payload = result.expect_err("the rejected payload must be dropped");
                assert_eq!(
                    payload.downcast_ref::<&str>(),
                    Some(&"injected vertex payload drop panic")
                );
            },
        );
    }

    #[test]
    fn rejected_payload_drop_restores_first_publication() {
        reject_with_panicking_payload(false);
    }

    #[test]
    fn rejected_payload_drop_closes_duplicate_uuid_savepoint() {
        reject_with_panicking_payload(true);
    }

    fn assert_failed_publication_restores_workspace<
        K: ExactPredicates<2> + Debug,
        U: Debug + Default,
    >(
        mut builder: DelaunayIncrementalBuilder<K, U, (), 2>,
        reject: impl FnOnce(&mut DelaunayIncrementalBuilder<K, U, (), 2>),
    ) {
        let first = vertex![0.0, 0.0; data = U::default()].unwrap();
        let second = vertex![1.0, 0.0; data = U::default()].unwrap();
        let uuids = [first.uuid(), second.uuid()];
        builder.insert_vertex(first).unwrap();
        builder.insert_vertex(second).unwrap();
        let DelaunayIncrementalBuilderState::Bootstrap(before) = &builder.state else {
            panic!("two 2D vertices cannot publish");
        };
        let owner_before = before.tds.topology_owner_id();
        let generation_before = before.tds.topology_generation();
        let keys_before = before.vertex_keys.clone();
        let insertion_before = format!("{:?}", before.insertion_state);
        let grid_before = before.spatial_index.as_ref().unwrap().debug_snapshot();
        assert!(before.spatial_index.as_ref().unwrap().is_usable());

        // The collinear point disables grid keying unless its UUID is rejected first.
        reject(&mut builder);
        let DelaunayIncrementalBuilderState::Bootstrap(restored) = &builder.state else {
            panic!("failed publication must restore bootstrap state");
        };
        assert_eq!(restored.tds.topology_owner_id(), owner_before);
        assert_eq!(restored.tds.topology_generation(), generation_before);
        assert_eq!(restored.vertex_keys, keys_before);
        assert_eq!(format!("{:?}", restored.insertion_state), insertion_before);
        assert_eq!(
            restored.spatial_index.as_ref().unwrap().debug_snapshot(),
            grid_before
        );
        assert_eq!(restored.tds.number_of_vertices(), 2);
        assert_eq!(restored.tds.number_of_simplices(), 0);
        assert!(!restored.tds.has_active_savepoint());
        restored.tds.validate_structure().unwrap();
        assert_eq!(keys_before.len(), uuids.len());
        for (&key, uuid) in keys_before.iter().zip(uuids) {
            let vertex = restored.tds.vertex(key).unwrap();
            assert_eq!(vertex.uuid(), uuid);
            assert!(vertex.data().is_some());
        }

        let retry = vertex![0.0, 1.0; data = U::default()].unwrap();
        let retry_key = builder.insert_vertex(retry).unwrap();
        let owner = builder.finish().unwrap();
        assert!(owner.vertex(retry_key).unwrap().data().is_some());
        assert!(owner.spatial_index.as_ref().unwrap().is_usable());
        assert!(owner.validate().is_ok());
    }
}
