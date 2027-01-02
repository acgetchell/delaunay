//! Generic validation orchestration for [`Triangulation`].
//!
//! This module owns the generic validation vocabulary and the cumulative
//! triangulation-level validation pipeline:
//!
//! - **Level 1** element validity remains implemented next to the element types:
//!   [`Vertex::is_valid`](crate::prelude::Vertex::is_valid) /
//!   [`Vertex::vertex_report`](crate::prelude::Vertex::vertex_report) and
//!   [`Simplex::is_valid`](crate::prelude::tds::Simplex::is_valid) /
//!   [`Simplex::simplex_report`](crate::prelude::tds::Simplex::simplex_report).
//! - **Level 2** Combinatorial Consistency remains implemented by
//!   [`Tds`].
//! - **Level 3** Intrinsic PL Topology validation is orchestrated here for
//!   [`Triangulation`].
//! - **Level 4** Valid Realization validation is implemented by
//!   [`Triangulation::validate_realization`](crate::Triangulation::validate_realization).
//!
//! Implemented Level 5 Geometric Predicate validation for Delaunay lives in
//! [`crate::validation`]. Keeping the module boundary at the generic
//! triangulation layer avoids one file per validation level while still making
//! the layering explicit.
//!
//! # Validation Hierarchy
//!
//! The library provides **five levels** of validation, each building on the previous:
//!
//! ## Level 1: Element Validity
//!
//! - **Methods**:
//!   [`Simplex::is_valid()`](crate::prelude::tds::Simplex::is_valid),
//!   [`Simplex::simplex_report()`](crate::prelude::tds::Simplex::simplex_report),
//!   [`Vertex::is_valid()`](crate::prelude::Vertex::is_valid),
//!   [`Vertex::vertex_report()`](crate::prelude::Vertex::vertex_report)
//! - **Checks**: Basic data integrity (coordinate validity, UUID presence, proper initialization)
//! - **Cost**: O(1) per element
//!
//! ## Level 2: Combinatorial Consistency
//!
//! - **Method**: [`Tds::is_valid()`](crate::prelude::tds::Tds::is_valid)
//! - **Checks**:
//!   - UUID ↔ Key mapping consistency
//!   - Distinct simplex vertex sets modulo common periodic translation
//!   - Facet sharing invariant (≤2 simplices per facet)
//!   - Neighbor consistency (mutual relationships)
//!   - Stored simplex orderings induce opposite orientations on ordinary shared facets
//! - **Cost**: O(N×D²) where N = simplices, D = dimension
//!
//! Use [`Tds::validate()`](crate::prelude::tds::Tds::validate) for cumulative
//! Levels 1–2 (Element Validity + Combinatorial Consistency) validation.
//!
//! ## Level 3: Intrinsic PL Topology
//!
//! - **Method**: [`Triangulation::is_valid_topology()`](crate::prelude::triangulation::Triangulation::is_valid_topology)
//! - **Checks**:
//!   - **Codimension-1 incidence**: each facet is one-sided or two-sided
//!   - **Topology-aware boundary manifoldness**: true boundary facets are closed ("no boundary of boundary")
//!   - Connectedness (single connected component in the simplex neighbor graph)
//!   - No isolated vertices (every vertex must be incident to at least one simplex)
//!   - Intrinsic orientability for 2D/3D PL-manifold guarantees
//!   - Euler characteristic (χ = V - E + F - C matches expected topology)
//! - **Cost**: O(N×D²) dominated by simplex counting
//!
//! Use [`Triangulation::validate()`](crate::prelude::triangulation::Triangulation::validate)
//! for cumulative Levels 1–3.
//!
//! ## Level 4: Valid Realization
//!
//! - **Method**: [`Triangulation::validate_realization`](crate::prelude::triangulation::Triangulation::validate_realization)
//! - **Checks**: Nondegenerate maximal simplices and no intersections outside shared faces
//! - **Cost**: O(N²) worst case, dominated by pairwise simplex-intersection checks
//!
//! Use [`Triangulation::validate_realization`](crate::prelude::triangulation::Triangulation::validate_realization)
//! for cumulative Levels 1–4.
//!
//! ## Level 5: Geometric Predicates
//!
//! - **Method**: [`DelaunayTriangulation::is_valid_delaunay()`](crate::DelaunayTriangulation::is_valid_delaunay)
//! - **Checks**: implemented Delaunay predicates, including the empty circumsphere property
//! - **Cost**: O(N×V) where N = simplices, V = vertices
//!
//! Use [`DelaunayTriangulation::validate()`](crate::DelaunayTriangulation::validate)
//! for cumulative Levels 1–5.
//!
//! ## Topology guarantees
//!
//! [`TopologyGuarantee`] selects
//! which **manifoldness** invariants are checked by Level 3 Intrinsic PL Topology validation.
//! Whether those checks run automatically after insertion is controlled by
//! [`ValidationPolicy`].
//!
//! Level 3 validation always checks:
//! - Codimension-1 facet degree (pseudomanifold condition: one-sided or two-sided incidence)
//! - Topology-aware boundary manifoldness (closed true boundary: "no boundary of boundary")
//! - Connectedness (single connected component in the simplex neighbor graph)
//! - No isolated vertices (every vertex must be incident to at least one simplex)
//! - Euler characteristic
//!
//! With
//! [`TopologyGuarantee::PLManifold`],
//! Level 3 validation additionally checks the canonical **vertex-link** PL-manifoldness condition via
//! [`crate::topology::manifold::validate_vertex_links`].
//!
//! For **D=3**, the vertex-link validator additionally enforces that each link
//! has the Euler characteristic / boundary component counts of a sphere/ball (S²/B²).
//! For **D≥4**, local incidence checks are only necessary conditions. Publication
//! therefore also requires crate-held evidence from an exact, link-preserving
//! construction workflow; explicit or deserialized connectivity without that
//! provenance is rejected rather than treated as a PL-manifold proof.

#![forbid(unsafe_code)]

use crate::core::algorithms::insertion::{InsertionError, InsertionTopologyValidationContext};
use crate::core::collections::{
    FacetToSimplicesMap, FastHashMap, FastHashSet, SimplexKeyBuffer, SimplexKeySet,
    VertexKeyBuffer, fast_hash_set_with_capacity,
};
use crate::core::facet_incidence::ensure_facet_index_owner;
use crate::core::operations::{
    InsertionTelemetry, InsertionTelemetryMode, SuspicionFlags, duration_nanos_saturating,
};
use crate::core::tds::{
    ReplacementConnectivity, ReplacementOperation, SimplexKey, Tds, TdsError, TdsInvariantKind,
    TdsInvariantViolation, TdsValidationReport, TopologyOwnerId, VertexKey,
};
use crate::topology::characteristics::euler::{
    FVector, TopologyClassification, count_boundary_simplices, count_simplices,
};
use crate::topology::characteristics::validation::{
    EulerClassificationEvidence, TopologyCheckResult, validate_euler_from_facets_with_evidence,
    validate_triangulation_euler_with_evidence,
};
use crate::topology::manifold::{
    HighDimensionalLinkEvidence, ManifoldError, RidgeStarError, ValidatedFacetDegreeMap,
    validate_closed_boundary_from_facets, validate_local_pseudomanifold,
    validate_ridge_links as validate_ridge_links_in_tds,
    validate_ridge_links_for_simplices as validate_ridge_links_for_simplices_in_tds,
    validate_vertex_links_with_evidence,
};
use crate::topology::traits::topological_space::{GlobalTopology, TopologyError, TopologyKind};
use crate::triangulation::Triangulation;
use crate::validation_report::{
    InvariantError, InvariantKind, InvariantViolation, TriangulationValidationReport,
};

use thiserror::Error;
use uuid::Uuid;

/// Errors that can occur during Level 3 Intrinsic PL Topology validation.
///
/// This type represents **only** Level 3 Intrinsic PL Topology errors. It does not contain
/// TDS-level (Levels 1–2) errors. Cumulative validators that can return errors
/// from any level use [`InvariantError`] instead.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::validation::*;
/// use delaunay::prelude::construction::*;
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Source(#[from] DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let vertices = vec![
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
/// ];
/// let dt: DelaunayTriangulation<_, (), (), 3> =
///     DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// let result: Result<(), InvariantError> = dt.as_triangulation().validate();
/// assert!(result.is_ok());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum TriangulationValidationError {
    /// A facet belongs to an unexpected number of simplices for a manifold-with-boundary.
    #[error(
        "Non-manifold facet: facet {facet_key:016x} belongs to {simplex_count} simplices (expected 1 or 2)"
    )]
    ManifoldFacetMultiplicity {
        /// The facet key with invalid multiplicity.
        facet_key: u64,
        /// The number of incident simplices observed.
        simplex_count: usize,
    },

    /// Boundary is not a closed (D-1)-manifold:
    /// wrong number of boundary facets.
    ///
    /// This detects "boundary of boundary" issues (codimension-2 manifoldness of the boundary).
    #[error(
        "Boundary is not closed: boundary ridge {ridge_key:016x} is incident to {boundary_facet_count} boundary facets (expected 2)"
    )]
    BoundaryRidgeMultiplicity {
        /// Canonical key for the (D-2)-simplex (ridge) on the boundary.
        ridge_key: u64,
        /// Number of incident boundary facets observed.
        boundary_facet_count: usize,
    },

    /// A closed global topology contains a raw open one-sided facet.
    #[error(
        "Closed {topology:?} topology contains open boundary facet {facet_key:016x} at simplex {simplex_uuid}[{facet_index}]"
    )]
    BoundaryFacetInClosedTopology {
        /// Declared global topology kind.
        topology: TopologyKind,
        /// Canonical facet key with open one-sided incidence.
        facet_key: u64,
        /// Simplex containing the open facet.
        simplex_key: SimplexKey,
        /// UUID of the simplex containing the open facet.
        simplex_uuid: Uuid,
        /// Facet index in the simplex.
        facet_index: usize,
    },

    /// A non-periodic topology contains a periodic self-identification facet.
    #[error(
        "{topology:?} topology contains periodic self-identified facet {facet_key:016x} at simplex {simplex_uuid}[{facet_index}]"
    )]
    PeriodicIdentificationInNonPeriodicTopology {
        /// Declared global topology kind.
        topology: TopologyKind,
        /// Canonical facet key with periodic self-identification.
        facet_key: u64,
        /// Simplex containing the periodic self-identification.
        simplex_key: SimplexKey,
        /// UUID of the simplex containing the periodic self-identification.
        simplex_uuid: Uuid,
        /// Facet index in the simplex.
        facet_index: usize,
    },

    /// An occupied ridge has inconsistent lifted images or link endpoints.
    #[error("Invalid ridge star: {source}")]
    InvalidRidgeStar {
        /// Structured star construction failure.
        #[source]
        source: RidgeStarError,
    },

    /// A live ridge candidate did not occur in any D-simplex.
    #[error("Ridge candidate {ridge_vertices:?} is not present in the triangulation")]
    RidgeNotFound {
        /// Canonical quotient-space ridge vertices with no incident D-simplex.
        ridge_vertices: VertexKeyBuffer,
    },

    /// A ridge's link graph is not a 1-manifold (path or cycle).
    ///
    /// This is required for PL-manifold validation.
    #[error(
        "Ridge link is not a 1-manifold: ridge {ridge_key:016x} has link graph with {link_vertex_count} vertices, {link_edge_count} edges, max degree {max_degree}, degree-1 vertices {degree_one_vertices}, connected={connected} (expected connected cycle or path)"
    )]
    RidgeLinkNotManifold {
        /// Canonical key for the (D-2)-simplex (ridge).
        ridge_key: u64,
        /// Number of vertices in the ridge's link graph.
        link_vertex_count: usize,
        /// Number of edges in the ridge's link graph.
        link_edge_count: usize,
        /// Maximum vertex degree observed in the link graph.
        max_degree: usize,
        /// Number of vertices of degree 1 observed in the link graph.
        degree_one_vertices: usize,
        /// Whether the link graph is connected.
        connected: bool,
    },

    /// A vertex link is not a (D-1)-manifold (sphere/ball) as required for PL-manifoldness.
    #[error(
        "Vertex link is not a PL (D-1)-manifold: vertex {vertex_key:?} has link with {link_vertex_count} vertices, {link_simplex_count} simplices, boundary_facets={boundary_facet_count}, max_degree={max_degree}, connected={connected}, interior_vertex={interior_vertex}"
    )]
    VertexLinkNotManifold {
        /// The vertex whose link failed validation.
        vertex_key: VertexKey,
        /// Number of vertices in the link (0-simplices of the link).
        link_vertex_count: usize,
        /// Number of (D-1)-simplices (simplices) in the link.
        link_simplex_count: usize,
        /// Number of boundary facets in the link (facets of degree 1).
        boundary_facet_count: usize,
        /// Maximum degree in the link 1-skeleton.
        max_degree: usize,
        /// Whether the link 1-skeleton is connected.
        connected: bool,
        /// Whether the vertex was classified as an interior vertex of the original complex.
        interior_vertex: bool,
    },

    /// A high-dimensional link lacks construction evidence proving its PL type.
    #[error(
        "cannot certify the {dimension}-dimensional vertex link at {vertex_key:?} without link-preserving construction provenance"
    )]
    HighDimensionalVertexLinkUnproven {
        /// Vertex whose link could not be certified.
        vertex_key: VertexKey,
        /// Dimension of the link.
        dimension: usize,
    },

    /// The intrinsic simplex-orientation constraints contain a parity obstruction.
    #[error(
        "Intrinsic complex is non-orientable: the shared facet between simplices {simplex1_uuid}[{simplex1_facet_index}] ({simplex1_key:?}) and {simplex2_uuid}[{simplex2_facet_index}] ({simplex2_key:?}) closes with contradictory orientation parity"
    )]
    NonOrientable {
        /// First simplex on the contradictory adjacency.
        simplex1_key: SimplexKey,
        /// Stable identifier of the first simplex.
        simplex1_uuid: Uuid,
        /// Local shared-facet index in the first simplex.
        simplex1_facet_index: usize,
        /// Second simplex on the contradictory adjacency.
        simplex2_key: SimplexKey,
        /// Stable identifier of the second simplex.
        simplex2_uuid: Uuid,
        /// Local shared-facet index in the second simplex.
        simplex2_facet_index: usize,
    },

    /// The exact Euler characteristic cannot be represented by `isize`.
    #[error("Euler characteristic {value} is outside the supported isize range")]
    EulerCharacteristicOutOfRange {
        /// Exact alternating sum of the face counts.
        ///
        /// Boxed to keep enclosing construction and validation errors compact.
        value: Box<i128>,
    },

    /// Euler characteristic does not match the expected value for the classified topology.
    #[error(
        "Euler characteristic mismatch: computed χ={computed}, expected χ={expected} for {classification:?}"
    )]
    EulerCharacteristicMismatch {
        /// Computed Euler characteristic.
        computed: isize,
        /// Expected Euler characteristic for the classification.
        expected: isize,
        /// The topology classification used to determine expectation.
        classification: TopologyClassification,
    },

    /// Positive-orientation promotion did not converge within its bounded pass budget.
    ///
    /// This is reported at the triangulation layer because the TDS may still be
    /// structurally coherent while failing the geometric simplex-orientation
    /// invariant expected by triangulation validation.
    #[error(
        "Positive-orientation promotion did not converge: {residual_count} residual negative-orientation simplices, sampled keys {sampled:?}"
    )]
    OrientationPromotionNonConvergence {
        /// Number of simplices still evaluated as negative after promotion.
        residual_count: usize,
        /// Sample of residual simplex keys for diagnostics.
        sampled: Vec<SimplexKey>,
    },

    /// Vertex is not incident to any simplex.
    ///
    /// An isolated vertex violates manifold invariants at the Level 3 Intrinsic PL Topology layer
    /// and may indicate a failed insertion or an insertion that was partially rolled back.
    #[error(
        "Isolated vertex: vertex {vertex_uuid} (key {vertex_key:?}) is not incident to any simplex"
    )]
    IsolatedVertex {
        /// Key of the isolated vertex.
        vertex_key: VertexKey,
        /// UUID of the isolated vertex.
        vertex_uuid: Uuid,
    },

    /// The simplex neighbor graph is not a single connected component.
    ///
    /// A valid triangulation-with-boundary must be connected; multiple disconnected
    /// components indicate a structural problem (e.g. simplices that share only a vertex
    /// or edge but no facet, so no neighbor pointers link them).
    #[error(
        "Disconnected triangulation: simplex neighbor graph is not a single connected component ({simplex_count} simplices total)"
    )]
    Disconnected {
        /// Total number of simplices in the triangulation.
        simplex_count: usize,
    },
}

/// A source-bound coherent intrinsic orientation of a pure simplicial complex.
///
/// Each entry records whether the corresponding simplex ordering must be
/// reversed to obtain one coherent orientation. The representation is opaque
/// and keeps its source triangulation immutably borrowed, so simplex keys cannot
/// be interpreted after that topology is mutated or dropped.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
/// };
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = [
///     vertex![0.0, 0.0]?,
///     vertex![1.0, 0.0]?,
///     vertex![0.0, 1.0]?,
/// ];
/// let triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let witness = triangulation.as_triangulation().orientation_witness()?;
///
/// assert_eq!(witness.len(), 1);
/// assert!(!witness.is_empty());
/// for (simplex_key, reversed) in witness.iter() {
///     assert_eq!(witness.is_reversed(simplex_key), Some(reversed));
/// }
/// # Ok(())
/// # }
/// ```
///
/// The witness prevents an exclusive borrow of its source while it remains in use:
///
/// ```compile_fail
/// use delaunay::prelude::construction::{
///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
/// };
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = [
///     vertex![0.0, 0.0]?,
///     vertex![1.0, 0.0]?,
///     vertex![0.0, 1.0]?,
/// ];
/// let mut triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let witness = triangulation.as_triangulation().orientation_witness()?;
/// let _exclusive = &mut triangulation;
/// assert!(!witness.is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrientationWitness<'tri> {
    assignments: FastHashMap<SimplexKey, bool>,
    _source_identity: &'tri Uuid,
}

impl OrientationWitness<'_> {
    /// Returns the number of oriented maximal simplices in the witness.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let witness = tri.orientation_witness()?;
    /// assert_eq!(witness.len(), tri.number_of_simplices());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.assignments.len()
    }

    /// Returns whether the witness contains no maximal simplices.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let witness = tri.orientation_witness()?;
    /// assert!(!witness.is_empty());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.assignments.is_empty()
    }

    /// Returns whether `simplex_key` must be reversed relative to its stored ordering.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let witness = tri.orientation_witness()?;
    /// for (key, _) in tri.simplices() {
    ///     assert!(witness.is_reversed(key).is_some());
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn is_reversed(&self, simplex_key: SimplexKey) -> Option<bool> {
        self.assignments.get(&simplex_key).copied()
    }

    /// Iterates over simplex keys and their required reversal states.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let witness = tri.orientation_witness()?;
    /// for (key, reversed) in witness.iter() {
    ///     assert_eq!(witness.is_reversed(key), Some(reversed));
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (SimplexKey, bool)> + '_ {
        self.assignments
            .iter()
            .map(|(&simplex_key, &reversed)| (simplex_key, reversed))
    }
}

impl TryFrom<ManifoldError> for TriangulationValidationError {
    type Error = TdsError;

    fn try_from(err: ManifoldError) -> Result<Self, Self::Error> {
        match err {
            ManifoldError::Tds { source } => Err(source),
            ManifoldError::ManifoldFacetMultiplicity {
                facet_key,
                simplex_count,
            } => Ok(Self::ManifoldFacetMultiplicity {
                facet_key,
                simplex_count,
            }),
            ManifoldError::BoundaryRidgeMultiplicity {
                ridge_key,
                boundary_facet_count,
            } => Ok(Self::BoundaryRidgeMultiplicity {
                ridge_key,
                boundary_facet_count,
            }),
            ManifoldError::BoundaryFacetInClosedTopology {
                topology,
                facet_key,
                simplex_key,
                simplex_uuid,
                facet_index,
            } => Ok(Self::BoundaryFacetInClosedTopology {
                topology,
                facet_key,
                simplex_key,
                simplex_uuid,
                facet_index,
            }),
            ManifoldError::PeriodicIdentificationInNonPeriodicTopology {
                topology,
                facet_key,
                simplex_key,
                simplex_uuid,
                facet_index,
            } => Ok(Self::PeriodicIdentificationInNonPeriodicTopology {
                topology,
                facet_key,
                simplex_key,
                simplex_uuid,
                facet_index,
            }),
            ManifoldError::InvalidRidgeStar { source } => Ok(Self::InvalidRidgeStar { source }),
            ManifoldError::RidgeNotFound { ridge_vertices } => {
                Ok(Self::RidgeNotFound { ridge_vertices })
            }
            ManifoldError::RidgeLinkNotManifold {
                ridge_key,
                link_vertex_count,
                link_edge_count,
                max_degree,
                degree_one_vertices,
                connected,
            } => Ok(Self::RidgeLinkNotManifold {
                ridge_key,
                link_vertex_count,
                link_edge_count,
                max_degree,
                degree_one_vertices,
                connected,
            }),
            ManifoldError::VertexLinkNotManifold {
                vertex_key,
                link_vertex_count,
                link_simplex_count,
                boundary_facet_count,
                max_degree,
                connected,
                interior_vertex,
            } => Ok(Self::VertexLinkNotManifold {
                vertex_key,
                link_vertex_count,
                link_simplex_count,
                boundary_facet_count,
                max_degree,
                connected,
                interior_vertex,
            }),
            ManifoldError::HighDimensionalVertexLinkUnproven {
                vertex_key,
                dimension,
            } => Ok(Self::HighDimensionalVertexLinkUnproven {
                vertex_key,
                dimension,
            }),
        }
    }
}

impl From<ManifoldError> for InvariantError {
    fn from(err: ManifoldError) -> Self {
        match TriangulationValidationError::try_from(err) {
            Ok(source) => Self::Triangulation { source },
            Err(source) => Self::Tds { source },
        }
    }
}

/// Discriminant for compact Level 3 topology-validation summaries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TriangulationValidationErrorKind {
    /// A facet had invalid manifold multiplicity.
    ManifoldFacetMultiplicity,
    /// A boundary ridge had invalid boundary-facet multiplicity.
    BoundaryRidgeMultiplicity,
    /// A closed topology contained an open boundary facet.
    BoundaryFacetInClosedTopology,
    /// A non-periodic topology contained periodic self-identification metadata.
    PeriodicIdentificationInNonPeriodicTopology,
    /// A requested ridge candidate was not present in any simplex.
    RidgeNotFound,
    /// A lifted ridge star or its link was structurally inconsistent.
    InvalidRidgeStar,
    /// A ridge link failed PL-manifold validation.
    RidgeLinkNotManifold,
    /// A vertex link failed PL-manifold validation.
    VertexLinkNotManifold,
    /// A high-dimensional link lacked construction evidence for its PL type.
    HighDimensionalVertexLinkUnproven,
    /// The intrinsic simplex-orientation constraints are contradictory.
    NonOrientable,
    /// Euler characteristic could not be represented by `isize`.
    EulerCharacteristicOutOfRange,
    /// Euler characteristic did not match the expected classification.
    EulerCharacteristicMismatch,
    /// A vertex was not incident to any simplex.
    IsolatedVertex,
    /// The simplex-neighbor graph was disconnected.
    Disconnected,
    /// Positive-orientation promotion did not converge.
    OrientationPromotionNonConvergence,
}

impl From<&TriangulationValidationError> for TriangulationValidationErrorKind {
    fn from(source: &TriangulationValidationError) -> Self {
        match source {
            TriangulationValidationError::ManifoldFacetMultiplicity { .. } => {
                Self::ManifoldFacetMultiplicity
            }
            TriangulationValidationError::BoundaryRidgeMultiplicity { .. } => {
                Self::BoundaryRidgeMultiplicity
            }
            TriangulationValidationError::BoundaryFacetInClosedTopology { .. } => {
                Self::BoundaryFacetInClosedTopology
            }
            TriangulationValidationError::PeriodicIdentificationInNonPeriodicTopology {
                ..
            } => Self::PeriodicIdentificationInNonPeriodicTopology,
            TriangulationValidationError::InvalidRidgeStar { .. } => Self::InvalidRidgeStar,
            TriangulationValidationError::RidgeNotFound { .. } => Self::RidgeNotFound,
            TriangulationValidationError::RidgeLinkNotManifold { .. } => Self::RidgeLinkNotManifold,
            TriangulationValidationError::VertexLinkNotManifold { .. } => {
                Self::VertexLinkNotManifold
            }
            TriangulationValidationError::HighDimensionalVertexLinkUnproven { .. } => {
                Self::HighDimensionalVertexLinkUnproven
            }
            TriangulationValidationError::NonOrientable { .. } => Self::NonOrientable,
            TriangulationValidationError::EulerCharacteristicOutOfRange { .. } => {
                Self::EulerCharacteristicOutOfRange
            }
            TriangulationValidationError::EulerCharacteristicMismatch { .. } => {
                Self::EulerCharacteristicMismatch
            }
            TriangulationValidationError::IsolatedVertex { .. } => Self::IsolatedVertex,
            TriangulationValidationError::Disconnected { .. } => Self::Disconnected,
            TriangulationValidationError::OrientationPromotionNonConvergence { .. } => {
                Self::OrientationPromotionNonConvergence
            }
        }
    }
}

/// Preserves validation-layer error provenance from topology helper failures.
///
/// [`Triangulation::validate`] exposes Level 1-2 failures as [`InvariantError::Tds`]
/// and Level 3 failures as [`InvariantError::Triangulation`]. Euler helpers
/// return [`TopologyError`], so this adapter maps support-data failures back to
/// TDS errors and semantic boundary failures back through [`ManifoldError`].
/// Unrepresentable Euler values remain typed Level 3 failures.
pub(crate) fn invariant_error_from_topology_error(err: TopologyError) -> InvariantError {
    match err {
        TopologyError::EulerCharacteristicOutOfRange { value } => InvariantError::Triangulation {
            source: TriangulationValidationError::EulerCharacteristicOutOfRange { value },
        },
        TopologyError::FacetMapBuild { source }
        | TopologyError::BoundaryFacetEnumeration { source }
        | TopologyError::BoundaryFacetCount { source } => InvariantError::Tds { source },
        TopologyError::BoundaryFacetSimplexAccess { source } => InvariantError::Tds {
            source: source.into(),
        },
        TopologyError::BoundaryClassification { source } => InvariantError::from(*source),
    }
}

/// Policy controlling when the triangulation runs global validation passes.
///
/// Validation can be expensive (O(N×D²) or worse), so this allows callers to trade
/// performance for stricter correctness checks during incremental operations.
///
/// **Note**: [`TopologyGuarantee::PLManifold`] is incompatible with [`ValidationPolicy::Never`].
/// Construction certifies the full PL-manifold proof before publishing the value. Use
/// [`ValidationPolicy::ExplicitOnly`] when callers own later global audit checkpoints,
/// [`ValidationPolicy::OnSuspicion`] for suspicion-triggered validation, or
/// [`ValidationPolicy::Always`] for maximum diagnostic coverage during incremental operations.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::operations::SuspicionFlags;
/// use delaunay::prelude::ValidationPolicy;
///
/// let policy = ValidationPolicy::OnSuspicion;
/// let suspicion = SuspicionFlags { perturbation_used: true, ..SuspicionFlags::default() };
/// assert!(policy.should_validate(suspicion));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidationPolicy {
    /// Never run full global validation automatically.
    ///
    /// This is only compatible with [`TopologyGuarantee::Pseudomanifold`]. Use
    /// [`ValidationPolicy::ExplicitOnly`] when a stronger topology guarantee is active and
    /// full validation checkpoints are owned by the caller.
    Never,

    /// Do not run policy-triggered global Levels 1–4 validation during insertion.
    ///
    /// Mandatory local topology checks required by the active [`TopologyGuarantee`] still run
    /// during insertion, but suspicion-triggered global Levels 1–4 validation is disabled.
    ExplicitOnly,

    /// Validate only if the operation is suspicious (e.g. degeneracy).
    OnSuspicion,

    /// Always validate after insertion.
    Always,

    /// Debug builds: always validate; release builds: [`ValidationPolicy::OnSuspicion`].
    DebugOnly,
}

impl ValidationPolicy {
    /// Returns `true` if a global validation pass should be run given the observed
    /// [`crate::prelude::operations::SuspicionFlags`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::operations::SuspicionFlags;
    /// use delaunay::prelude::validation::ValidationPolicy;
    ///
    /// let flags = SuspicionFlags { fallback_star_split: true, ..Default::default() };
    /// assert!(flags.is_suspicious());
    /// assert!(ValidationPolicy::OnSuspicion.should_validate(flags));
    /// assert!(!ValidationPolicy::ExplicitOnly.should_validate(flags));
    /// ```
    #[inline]
    #[must_use]
    pub const fn should_validate(&self, suspicion: SuspicionFlags) -> bool {
        match self {
            Self::Never | Self::ExplicitOnly => false,
            Self::Always => true,
            Self::OnSuspicion => suspicion.is_suspicious(),
            Self::DebugOnly => cfg!(debug_assertions) || suspicion.is_suspicious(),
        }
    }
}

impl Default for ValidationPolicy {
    #[inline]
    fn default() -> Self {
        Self::OnSuspicion
    }
}

/// Selects which topological invariants are checked by Level 3 validation.
///
/// This enum specifies *what is checked* about the underlying simplicial complex when
/// Level 3 validation runs. Whether a full global audit runs automatically after
/// a mutation is controlled independently by [`ValidationPolicy`].
///
/// - [`TopologyGuarantee::Pseudomanifold`] requires a connected simplex neighbor graph,
///   no isolated vertices, one or two incidences per facet, and a closed boundary.
///   This is sufficient for many geometric algorithms but does not guarantee local Euclidean structure.
///
/// - [`TopologyGuarantee::PLManifold`] adds the ridge- and vertex-link conditions
///   required to certify PL-manifoldness. Mutation paths enforce scoped
///   postconditions on every commit; [`ValidationPolicy::Always`] additionally
///   requests a full global audit after every mutation.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::{construction::*, validation::*};
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Source(#[from] DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// #     #[error(transparent)]
/// #     Validation(#[from] ValidationConfigurationError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let vertices = vec![
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
/// ];
/// let mut dt: DelaunayTriangulation<_, (), (), 3> =
///     DelaunayTriangulationBuilder::new(&vertices).build()?;
/// assert_eq!(dt.topology_guarantee(), TopologyGuarantee::PLManifold);
///
/// // Optional: relax topology checks for speed (weaker guarantees).
/// dt.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)?;
/// assert!(!dt.topology_guarantee().requires_vertex_links());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyGuarantee {
    /// Validate pseudomanifold invariants including
    /// - connectivity of the simplex neighbor graph
    /// - absence of isolated vertices
    /// - facet degree (1 or 2 incident simplices per facet)
    /// - closed boundary ("no boundary of boundary")
    Pseudomanifold,

    /// Validate PL-manifold invariants.
    ///
    /// This includes all `Pseudomanifold` checks plus ridge- and vertex-link
    /// validation. Mutation-time audit frequency is selected separately through
    /// [`ValidationPolicy`].
    PLManifold,
}

/// Crate-internal provenance for topology facts that cannot be recovered from
/// local incidence or Euler characteristic alone.
///
/// The variants are intentionally not public builder options: callers may
/// provide connectivity, but only construction workflows owned by the crate
/// can attest that every mutation preserved PL sphere/ball links.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum TopologyConstructionProvenance {
    #[default]
    Unproven,
    /// Started from a simplex and evolved through checked stellar subdivisions
    /// or Euclidean Delaunay cavity replacements preserving PL vertex links.
    EuclideanDelaunayInsertion,
    /// Formed by the checked periodic image-point quotient workflow.
    PeriodicImageQuotient,
}

impl TopologyConstructionProvenance {
    const fn link_evidence(self) -> HighDimensionalLinkEvidence {
        match self {
            Self::Unproven => HighDimensionalLinkEvidence::Unproven,
            Self::EuclideanDelaunayInsertion | Self::PeriodicImageQuotient => {
                HighDimensionalLinkEvidence::PreservedByConstruction
            }
        }
    }

    const fn euler_evidence<const D: usize>(
        self,
        topology: GlobalTopology<D>,
    ) -> EulerClassificationEvidence {
        match (self, topology.kind()) {
            (Self::EuclideanDelaunayInsertion, TopologyKind::Euclidean) => {
                EulerClassificationEvidence::EuclideanBall
            }
            (Self::PeriodicImageQuotient, TopologyKind::Toroidal) => {
                EulerClassificationEvidence::PeriodicToroid
            }
            _ => EulerClassificationEvidence::Unproven,
        }
    }
}

/// Owner-bound Level-3 evidence retained across an unchanged publication path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TopologyCertificationEvidence {
    owner: TopologyOwnerId,
    generation: u64,
    result: TopologyCheckResult,
}

impl TopologyCertificationEvidence {
    /// Captures one successful Level-3 result for the exact TDS owner state.
    fn new<U, V, const D: usize>(tds: &Tds<U, V, D>, result: TopologyCheckResult) -> Self {
        Self {
            owner: tds.topology_owner_id(),
            generation: tds.generation(),
            result,
        }
    }

    /// Returns the f-vector only while this evidence still matches the owner.
    ///
    /// The result borrows both the evidence and the checked TDS, preventing
    /// mutation of that owner while the retained metrics remain observable.
    pub(crate) fn simplex_counts<'owner, U, V, const D: usize>(
        &'owner self,
        tds: &'owner Tds<U, V, D>,
    ) -> Option<&'owner FVector> {
        (self.owner == tds.topology_owner_id() && self.generation == tds.generation())
            .then_some(&self.result.counts)
    }

    /// Returns the Euler characteristic only while this evidence matches the owner.
    pub(crate) fn euler_characteristic<U, V, const D: usize>(
        &self,
        tds: &Tds<U, V, D>,
    ) -> Option<isize> {
        self.simplex_counts(tds).map(|_| self.result.chi)
    }
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D> {
    /// Recognize the PL ball before a checked subdivision changes its simplex
    /// count. Call inside the rollback transaction so failed moves lose no proof.
    pub(crate) fn recognize_single_simplex_ball(&mut self) {
        if D >= 4
            && self.global_topology.is_euclidean()
            && self.tds.number_of_simplices() == 1
            && self.topology_construction_provenance == TopologyConstructionProvenance::Unproven
        {
            self.topology_construction_provenance =
                TopologyConstructionProvenance::EuclideanDelaunayInsertion;
        }
    }

    /// Drops construction evidence before a high-dimensional mutation whose
    /// local postconditions do not prove that every vertex link remains a PL
    /// sphere or ball.
    ///
    /// A surrounding rollback transaction restores the evidence on failure.
    /// Pseudomanifold workflows may commit the mutation without this stronger
    /// proof, but a `PLManifold` validation cannot publish it.
    pub(crate) const fn invalidate_link_construction_provenance(&mut self) {
        if D >= 4 {
            self.topology_construction_provenance = TopologyConstructionProvenance::Unproven;
        }
    }

    /// Returns whether a mutation lost evidence required by the selected
    /// high-dimensional publication contract.
    const fn requires_link_recertification(&self) -> bool {
        D >= 4
            && self.topology_guarantee.requires_vertex_links()
            && matches!(
                self.topology_construction_provenance,
                TopologyConstructionProvenance::Unproven
            )
    }
}

impl Default for TopologyGuarantee {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TopologyGuarantee {
    /// The default topology guarantee used when constructing triangulations.
    ///
    /// This is a `const` alternative to `<Self as Default>::default()` for `const fn` constructors.
    pub const DEFAULT: Self = Self::PLManifold;

    /// Returns `true` if this guarantee includes the PL-manifold vertex-link condition.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::TopologyGuarantee;
    ///
    /// assert!(TopologyGuarantee::PLManifold.requires_vertex_links());
    /// assert!(!TopologyGuarantee::Pseudomanifold.requires_vertex_links());
    /// ```
    #[inline]
    #[must_use]
    pub const fn requires_vertex_links(self) -> bool {
        matches!(self, Self::PLManifold)
    }

    /// Returns `true` if this topology guarantee requires ridge-link validation.
    ///
    /// Ridge-link validation is a fast, necessary PL-manifold check. Mutation
    /// paths use it as a changed-scope fail-fast guard, and comprehensive Level
    /// 3 validation runs it before the stronger vertex-link check. Passing this
    /// check alone does not certify a PL-manifold.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::TopologyGuarantee;
    ///
    /// assert!(TopologyGuarantee::PLManifold.requires_ridge_links());
    /// assert!(!TopologyGuarantee::Pseudomanifold.requires_ridge_links());
    /// ```
    #[inline]
    #[must_use]
    pub const fn requires_ridge_links(self) -> bool {
        matches!(self, Self::PLManifold)
    }

    /// Returns the [`ValidationPolicy`] that should be used by default for this guarantee.
    ///
    /// [`PLManifold`](Self::PLManifold) uses
    /// [`ExplicitOnly`](ValidationPolicy::ExplicitOnly) because mandatory scoped
    /// mutation postconditions preserve the proof while callers own full global
    /// audit checkpoints. [`Pseudomanifold`](Self::Pseudomanifold) uses
    /// [`OnSuspicion`](ValidationPolicy::OnSuspicion).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{TopologyGuarantee, ValidationPolicy};
    ///
    /// assert_eq!(
    ///     TopologyGuarantee::PLManifold.default_validation_policy(),
    ///     ValidationPolicy::ExplicitOnly,
    /// );
    /// ```
    #[inline]
    #[must_use]
    pub const fn default_validation_policy(self) -> ValidationPolicy {
        match self {
            Self::PLManifold => ValidationPolicy::ExplicitOnly,
            Self::Pseudomanifold => ValidationPolicy::OnSuspicion,
        }
    }

    /// Returns `true` if this guarantee is compatible with the given validation policy.
    ///
    /// `PLManifold` requires at least end-of-construction validation, so it's incompatible
    /// with `ValidationPolicy::Never`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::validation::{TopologyGuarantee, ValidationPolicy};
    ///
    /// let guarantee = TopologyGuarantee::PLManifold;
    /// assert!(guarantee.is_compatible_with_policy(ValidationPolicy::ExplicitOnly));
    /// assert!(!guarantee.is_compatible_with_policy(ValidationPolicy::Never));
    /// ```
    #[inline]
    #[must_use]
    pub const fn is_compatible_with_policy(self, policy: ValidationPolicy) -> bool {
        match self {
            Self::Pseudomanifold => true,
            Self::PLManifold => !matches!(policy, ValidationPolicy::Never),
        }
    }
}

/// Errors returned when validation scheduling and topology guarantees are incoherent.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::FastKernel;
/// use delaunay::prelude::{
///     TopologyGuarantee, ValidationConfigurationError, ValidationPolicy,
/// };
/// use delaunay::prelude::triangulation::{
///     TriangulationBuildFailure, TriangulationBuilder,
/// };
/// use delaunay::prelude::tds::Tds;
///
/// # fn main() -> Result<(), TriangulationBuildFailure<(), (), 2>> {
/// let mut tri = TriangulationBuilder::new(Tds::<(), (), 2>::empty(), FastKernel::new())
///     .build()?;
///
/// std::assert_matches!(
///     tri.try_set_validation_policy(ValidationPolicy::Never),
///     Err(ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
///         topology_guarantee: TopologyGuarantee::PLManifold,
///         validation_policy: ValidationPolicy::Never,
///     })
/// );
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum ValidationConfigurationError {
    /// The requested validation policy cannot support the requested topology guarantee.
    #[error(
        "validation policy {validation_policy:?} is incompatible with topology guarantee {topology_guarantee:?}"
    )]
    IncompatibleTopologyAndValidationPolicy {
        /// Topology guarantee that would be active.
        topology_guarantee: TopologyGuarantee,
        /// Validation policy that would be active.
        validation_policy: ValidationPolicy,
    },

    /// A stronger topology guarantee could not be proven for the current triangulation.
    #[error("cannot promote topology guarantee to {requested:?}: {source}")]
    TopologyGuaranteeValidation {
        /// Stronger topology guarantee requested by the caller.
        requested: TopologyGuarantee,
        /// Typed Level 3 validation failure under the requested guarantee.
        #[source]
        source: Box<InvariantError>,
    },
}

/// Verifies that a topology guarantee and validation policy can coexist.
const fn validate_configuration(
    topology_guarantee: TopologyGuarantee,
    validation_policy: ValidationPolicy,
) -> Result<(), ValidationConfigurationError> {
    if topology_guarantee.is_compatible_with_policy(validation_policy) {
        Ok(())
    } else {
        Err(
            ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
                topology_guarantee,
                validation_policy,
            },
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InsertionValidationWork {
    FullValidation,
    MandatoryMutationPostconditions,
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D> {
    /// Fast-fail Level 2 Combinatorial Consistency validation.
    ///
    /// This checks the triangulation data structure's key mappings, incidence
    /// bookkeeping, duplicate-simplex invariant, facet sharing, neighbor
    /// consistency, and coherent orientation without exposing the underlying
    /// storage owner.
    ///
    /// Use [`Triangulation::validate_structure`](Self::validate_structure) for
    /// cumulative Levels 1-2 Element Validity plus Combinatorial Consistency validation, or
    /// [`Triangulation::validate`](Self::validate) for cumulative Levels 1-3.
    ///
    /// # Errors
    ///
    /// Returns the first [`TdsError`] encountered by the combinatorial validator.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// tri.is_valid_structure()?;
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn is_valid_structure(&self) -> Result<(), TdsError> {
        self.tds.is_valid()
    }

    /// Cumulative Levels 1-2 validation for Element Validity and Combinatorial Consistency.
    ///
    /// This validates all stored vertices and simplices first, then runs
    /// [`Triangulation::is_valid_structure`](Self::is_valid_structure).
    ///
    /// # Errors
    ///
    /// Returns the first [`TdsError`] encountered by element or combinatorial
    /// validation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// tri.validate_structure()?;
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn validate_structure(&self) -> Result<(), TdsError> {
        self.tds.validate()
    }

    /// Returns the first actionable Level 2 Combinatorial Consistency diagnostic, if any.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// assert!(tri.structure_diagnostic().is_none());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn structure_diagnostic(&self) -> Option<TdsInvariantViolation> {
        self.tds.structure_diagnostic()
    }

    /// Runs Level 2 structure checks and returns all checkable failures.
    ///
    /// This is the aggregate-report counterpart to
    /// [`Triangulation::is_valid_structure`](Self::is_valid_structure).
    ///
    /// # Errors
    ///
    /// Returns a [`TdsValidationReport`] containing all invariant
    /// violations if any structural validation step fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// assert!(tri.structure_report().is_ok());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn structure_report(&self) -> Result<(), TdsValidationReport> {
        self.tds.structure_report()
    }

    /// Counts simplices by dimension for this triangulation.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if the facet-incidence map required for
    /// intermediate-dimensional counts cannot be built.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let counts = tri.simplex_counts();
    /// assert!(counts.is_ok_and(|f| f.by_dim == [3, 3, 1]));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn simplex_counts(&self) -> Result<FVector, TopologyError> {
        count_simplices(&self.tds)
    }

    /// Counts simplices on the topology-approved boundary only.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if boundary facets cannot be classified or
    /// enumerated for this triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let boundary = tri.boundary_simplex_counts();
    /// assert!(boundary.is_ok_and(|f| f.count(1) == 3 && f.count(2) == 0));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn boundary_simplex_counts(&self) -> Result<FVector, TopologyError> {
        count_boundary_simplices(&self.tds, self.global_topology)
    }

    /// Classifies this triangulation for Euler-characteristic checks.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if facet incidence cannot be classified for
    /// the provided global topology.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::topology::validation::TopologyClassification;
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let class = tri.topology_classification_for(tri.global_topology());
    /// std::assert_matches!(class, Ok(TopologyClassification::SingleSimplex(2)));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn topology_classification_for(
        &self,
        global_topology: GlobalTopology<D>,
    ) -> Result<TopologyClassification, TopologyError> {
        Ok(self
            .euler_check_for_topology(global_topology)?
            .classification)
    }

    /// Validates this triangulation's Euler characteristic against its topology metadata.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if simplex counts or boundary classification
    /// cannot be computed.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// assert!(tri.euler_check().is_ok_and(|check| check.is_valid()));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn euler_check(&self) -> Result<TopologyCheckResult, TopologyError> {
        self.euler_check_for_topology(self.global_topology)
    }

    /// Validates this triangulation's Euler characteristic against explicit topology metadata.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if simplex counts or boundary classification
    /// cannot be computed.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayError, DelaunayTriangulationBuilder, GlobalTopology, vertex,
    /// };
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let check = tri.euler_check_for_topology(GlobalTopology::Euclidean);
    /// assert!(check.is_ok_and(|result| result.is_valid()));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn euler_check_for_topology(
        &self,
        global_topology: GlobalTopology<D>,
    ) -> Result<TopologyCheckResult, TopologyError> {
        let provenance = if global_topology == self.global_topology {
            self.topology_construction_provenance
        } else {
            TopologyConstructionProvenance::Unproven
        };
        validate_triangulation_euler_with_evidence(
            &self.tds,
            global_topology,
            provenance.euler_evidence(global_topology),
        )
    }

    /// Validates all ridge links for the Level 3 PL-manifold codimension-2 condition.
    ///
    /// Ridge-link validation checks that every `(D-2)`-simplex has a 1-dimensional
    /// link that is a connected path for boundary ridges or a connected cycle for
    /// interior ridges. It is cheaper and more local than vertex-link validation
    /// and catches many branching or wedge singularities, but in dimensions
    /// `D >= 3` it is not by itself a complete PL-manifold certificate.
    ///
    /// This explicit check runs regardless of [`TopologyGuarantee`]. Use
    /// [`Triangulation::validate_vertex_links`](Self::validate_vertex_links) for
    /// the canonical vertex-link PL-manifold certification, or
    /// [`Triangulation::is_valid_topology`](Self::is_valid_topology) for the
    /// configured full Level 3 Intrinsic PL Topology policy.
    ///
    /// # Errors
    ///
    /// Returns [`ManifoldError::Tds`] if the triangulation storage is
    /// structurally inconsistent while resolving ridge stars. Returns
    /// [`ManifoldError::RidgeLinkNotManifold`] when a ridge link is not a
    /// connected path or cycle.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayTriangulation, DelaunayTriangulationBuilder,
    ///     DelaunayTriangulationConstructionError, vertex,
    /// };
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    /// use delaunay::prelude::validation::ManifoldError;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Manifold(#[from] ManifoldError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// dt.as_triangulation().validate_ridge_links()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_ridge_links(&self) -> Result<(), ManifoldError> {
        validate_ridge_links_in_tds(&self.tds)
    }

    /// Validates ridge links incident to a selected set of simplices.
    ///
    /// This is the localized form of
    /// [`Triangulation::validate_ridge_links`](Self::validate_ridge_links). It
    /// checks only ridges touching the supplied simplex keys, which is useful
    /// after local insertion or flip work when a caller wants targeted Level 3
    /// diagnostics without rebuilding the global ridge-star map.
    ///
    /// Missing simplex keys are ignored by the underlying local ridge-star
    /// builder because they may have been removed by a preceding topology edit.
    ///
    /// # Errors
    ///
    /// Returns [`ManifoldError::Tds`] if the triangulation storage is
    /// structurally inconsistent while resolving ridge stars. Returns
    /// [`ManifoldError::RidgeLinkNotManifold`] when a checked ridge link is not
    /// a connected path or cycle.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayTriangulation, DelaunayTriangulationBuilder,
    ///     DelaunayTriangulationConstructionError, vertex,
    /// };
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    /// use delaunay::prelude::validation::ManifoldError;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Manifold(#[from] ManifoldError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let touched = dt.simplices().map(|(key, _)| key);
    ///
    /// dt.as_triangulation().validate_ridge_links_for_simplices(touched)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_ridge_links_for_simplices(
        &self,
        simplices: impl IntoIterator<Item = SimplexKey>,
    ) -> Result<(), ManifoldError> {
        validate_ridge_links_for_simplices_in_tds(&self.tds, simplices)
    }

    /// Validates all vertex links for the canonical Level 3 PL-manifold condition.
    ///
    /// A pure `D`-dimensional simplicial complex is a PL-manifold with boundary
    /// only when every vertex link is a `(D-1)`-sphere for interior vertices or
    /// a `(D-1)`-ball for boundary vertices. This check is the public,
    /// owner-level entry point for that scientific validity criterion.
    ///
    /// This explicit check runs regardless of [`TopologyGuarantee`]. It uses the
    /// triangulation's [`GlobalTopology`] metadata to distinguish true boundary
    /// facets from periodic identifications.
    ///
    /// # Errors
    ///
    /// Returns [`ManifoldError::Tds`] if facet incidence cannot be built from
    /// the current storage. Returns [`ManifoldError::VertexLinkNotManifold`]
    /// when a vertex link fails the expected sphere/ball manifold condition.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayTriangulation, DelaunayTriangulationBuilder,
    ///     DelaunayTriangulationConstructionError, vertex,
    /// };
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    /// use delaunay::prelude::validation::ManifoldError;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Manifold(#[from] ManifoldError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// dt.as_triangulation().validate_vertex_links()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_vertex_links(&self) -> Result<(), ManifoldError> {
        let facet_to_simplices = self.tds.build_facet_to_simplices_map()?;
        let validated =
            ValidatedFacetDegreeMap::try_from_facet_map(&self.tds, &facet_to_simplices)?;
        validate_vertex_links_with_evidence(
            validated,
            self.global_topology,
            self.topology_construction_provenance.link_evidence(),
        )
    }

    /// Returns the topology guarantee used for Level 3 Intrinsic PL Topology validation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayError, DelaunayTriangulationBuilder, TopologyGuarantee, vertex,
    /// };
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// assert_eq!(tri.topology_guarantee(), TopologyGuarantee::PLManifold);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[inline]
    #[must_use]
    pub const fn topology_guarantee(&self) -> TopologyGuarantee {
        self.topology_guarantee
    }

    /// Returns the runtime global topology metadata associated with this triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayError, DelaunayTriangulationBuilder, GlobalTopology, vertex,
    /// };
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// assert_eq!(tri.global_topology(), GlobalTopology::Euclidean);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[inline]
    #[must_use]
    pub const fn global_topology(&self) -> GlobalTopology<D> {
        self.global_topology
    }

    /// Returns the high-level topology kind (`Euclidean`, `Toroidal`, etc.).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayError, DelaunayTriangulationBuilder, TopologyKind, vertex,
    /// };
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// assert_eq!(tri.topology_kind(), TopologyKind::Euclidean);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[inline]
    #[must_use]
    pub const fn topology_kind(&self) -> TopologyKind {
        self.global_topology.kind()
    }

    /// Sets runtime global topology metadata after validating it against current topology.
    ///
    /// The update is atomic: if the current triangulation does not satisfy the
    /// requested global topology through Level 4, the previous metadata is
    /// restored before the error is returned.
    ///
    /// # Errors
    ///
    /// Returns [`InvariantError::Tds`] if lower-level structure is invalid while
    /// checking Intrinsic PL Topology, [`InvariantError::Triangulation`] when
    /// Level 3 violates the requested metadata, or [`InvariantError::Realization`]
    /// when Level 4 cannot certify the requested realization model. The previous
    /// topology metadata is restored before the error is returned.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::triangulation::{
    ///     TriangulationBuildFailure, TriangulationBuilder,
    /// };
    /// use delaunay::prelude::geometry::FastKernel;
    /// use delaunay::prelude::validation::InvariantError;
    /// use delaunay::prelude::tds::Tds;
    /// use delaunay::prelude::topology::spaces::GlobalTopology;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Build(#[from] TriangulationBuildFailure<(), (), 2>),
    /// #     #[error(transparent)]
    /// #     Invariant(#[from] InvariantError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let mut tri = TriangulationBuilder::new(Tds::<(), (), 2>::empty(), FastKernel::new())
    ///     .build()?;
    ///
    /// tri.try_set_global_topology(GlobalTopology::Euclidean)?;
    /// assert_eq!(tri.global_topology(), GlobalTopology::Euclidean);
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_set_global_topology(
        &mut self,
        global_topology: GlobalTopology<D>,
    ) -> Result<(), InvariantError> {
        let previous = self.global_topology;
        if previous == global_topology {
            return Ok(());
        }

        self.global_topology = global_topology;
        let validation = self
            .validate_topology_core()
            .and_then(|()| self.is_valid_realization().map_err(InvariantError::from));
        if let Err(err) = validation {
            self.global_topology = previous;
            return Err(err);
        }
        Ok(())
    }

    /// Shared Level-3 topology validation sequence.
    ///
    /// Checks connectedness, manifold facet degree, closed boundary, ridge/vertex
    /// links (when required by the topology guarantee), isolated vertices, and
    /// Euler characteristic.
    fn validate_topology_core(&self) -> Result<(), InvariantError> {
        self.certify_topology().map(|_| ())
    }

    /// Runs Level 3 once and binds its topology metrics to this TDS generation.
    pub(super) fn certify_topology(&self) -> Result<TopologyCertificationEvidence, InvariantError> {
        // 1. Connectedness
        //
        // Checked first because it is cheaper than building the facet-to-simplices map
        // (which requires O(N·D) hash-map insertions plus allocations) and avoids
        // all subsequent work when the triangulation is disconnected.
        self.validate_global_connectedness()?;

        let result = self.check_topology_after_connectivity()?;
        Ok(TopologyCertificationEvidence::new(&self.tds, result))
    }

    /// Build one complete facet map for boundary, link and Euler checks.
    /// The aggregate report runs this even when connectedness fails.
    fn check_topology_after_connectivity(&self) -> Result<TopologyCheckResult, InvariantError> {
        let facets = self.tds.build_facet_to_simplices_map()?;
        self.certify_topology_from_facets(ValidatedFacetDegreeMap::try_from_facet_map(
            &self.tds, &facets,
        )?)
    }

    fn certify_topology_from_facets(
        &self,
        facet_to_simplices: ValidatedFacetDegreeMap<'_, U, V, D>,
    ) -> Result<TopologyCheckResult, InvariantError> {
        ensure_facet_index_owner(&self.tds, facet_to_simplices.tds())?;

        // 2b. Boundary manifoldness in codimension 2: the boundary must be "closed"
        // (i.e., its ridges must have degree 2 within boundary facets).
        validate_closed_boundary_from_facets(facet_to_simplices, self.global_topology)?;

        // 2c. Vertex incidence: reject isolated vertices before link checks so
        // callers receive the direct storage diagnostic rather than a derived
        // empty-link failure.
        self.validate_no_isolated_vertices()?;

        // 2d. Fail fast on the cheaper necessary ridge-link condition before
        // constructing and certifying complete vertex links. Ridge links alone
        // never establish the PL-manifold proof.
        if self.topology_guarantee.requires_ridge_links() {
            validate_ridge_links_in_tds(&self.tds)?;
        }
        // 2e. A full Level-3 PL-manifold audit always includes vertex links.
        // ValidationPolicy controls when this global audit runs; it does not
        // weaken the mathematical guarantee being certified.
        if self.topology_guarantee.requires_vertex_links() {
            validate_vertex_links_with_evidence(
                facet_to_simplices,
                self.global_topology,
                self.topology_construction_provenance.link_evidence(),
            )?;
        }

        // 2f. Intrinsic orientability is independent of whether the orderings
        // currently stored in the TDS happen to be coherent. PL-manifold
        // guarantees certify this additional property in supported dimensions.
        if matches!(D, 2 | 3) && self.topology_guarantee.requires_vertex_links() {
            self.orientation_witness()?;
        }

        // 3. Euler characteristic using the topology module
        let topology_result = validate_euler_from_facets_with_evidence(
            facet_to_simplices,
            self.global_topology,
            self.topology_construction_provenance
                .euler_evidence(self.global_topology),
        )
        .map_err(invariant_error_from_topology_error)?;

        if let Some(exp) = topology_result.expected
            && topology_result.chi != exp
        {
            return Err(TriangulationValidationError::EulerCharacteristicMismatch {
                computed: topology_result.chi,
                expected: exp,
                classification: topology_result.classification,
            }
            .into());
        }

        Ok(topology_result)
    }

    /// Computes a coherent intrinsic orientation witness for a pure 2D or 3D complex.
    ///
    /// The result is independent of the currently selected orientation of each
    /// stored simplex: locally reversing any subset merely changes the returned
    /// reversal assignments. Ordinary shared facets contribute parity
    /// constraints. Periodic quotient facets use translation-normalized lifted
    /// vertex identities, including explicit self-identification constraints.
    ///
    /// # Errors
    ///
    /// Returns [`TriangulationValidationError::NonOrientable`] when the dual-graph
    /// parity constraints are contradictory. Structural lookup or adjacency
    /// failures retain their Level 2 [`TdsError`] provenance through
    /// [`InvariantError::Tds`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let witness = tri.orientation_witness()?;
    /// assert_eq!(witness.len(), tri.number_of_simplices());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn orientation_witness(&self) -> Result<OrientationWitness<'_>, InvariantError> {
        let assignments = self.tds.orientation_assignments(
            "intrinsic orientability",
            |_| "neighbor during intrinsic orientability traversal".to_string(),
            |first, second| {
                InvariantError::from(TriangulationValidationError::NonOrientable {
                    simplex1_key: first.simplex_key,
                    simplex1_uuid: first.simplex_uuid,
                    simplex1_facet_index: first.facet_index,
                    simplex2_key: second.simplex_key,
                    simplex2_uuid: second.simplex_uuid,
                    simplex2_facet_index: second.facet_index,
                })
            },
        )?;

        Ok(OrientationWitness {
            assignments,
            _source_identity: self.tds.identity().as_ref(),
        })
    }

    /// Validates that the triangulation's simplex neighbor graph is a single connected component.
    ///
    /// Delegates to [`Tds::is_connected`](crate::prelude::tds::Tds::is_connected), an O(N·D) BFS
    /// over neighbor pointers.
    pub(crate) fn validate_global_connectedness(&self) -> Result<(), TriangulationValidationError> {
        if !self.tds.is_connected() {
            return Err(TriangulationValidationError::Disconnected {
                simplex_count: self.tds.number_of_simplices(),
            });
        }
        Ok(())
    }

    /// Validates that every vertex is incident to at least one simplex.
    ///
    /// Isolated vertices are allowed at the TDS combinatorial layer, but they violate the
    /// manifold invariants checked at the Level 3 Intrinsic PL Topology layer.
    pub(crate) fn validate_no_isolated_vertices(&self) -> Result<(), TriangulationValidationError> {
        if self.tds.number_of_vertices() == 0 {
            return Ok(());
        }

        let mut vertices_in_simplices: FastHashSet<VertexKey> =
            fast_hash_set_with_capacity(self.tds.number_of_vertices());

        for (_simplex_key, simplex) in self.tds.simplices() {
            for &vk in simplex.vertices() {
                vertices_in_simplices.insert(vk);
            }
        }

        for (vk, vertex) in self.tds.vertices() {
            if !vertices_in_simplices.contains(&vk) {
                return Err(TriangulationValidationError::IsolatedVertex {
                    vertex_key: vk,
                    vertex_uuid: vertex.uuid(),
                });
            }
        }

        Ok(())
    }

    /// Returns the insertion-time global topology validation policy used by the triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::ValidationPolicy;
    /// use delaunay::prelude::triangulation::{
    ///     TriangulationBuildFailure, TriangulationBuilder,
    /// };
    /// use delaunay::prelude::geometry::FastKernel;
    /// use delaunay::prelude::tds::Tds;
    ///
    /// # fn main() -> Result<(), TriangulationBuildFailure<(), (), 2>> {
    /// let tri = TriangulationBuilder::new(Tds::<(), (), 2>::empty(), FastKernel::new())
    ///     .build()?;
    ///
    /// assert_eq!(tri.validation_policy(), ValidationPolicy::ExplicitOnly);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn validation_policy(&self) -> ValidationPolicy {
        self.validation_policy
    }

    /// Tries to set the insertion-time global topology validation policy used by the triangulation.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy`] when the
    /// requested policy cannot support the current topology guarantee. For example,
    /// [`ValidationPolicy::Never`] is rejected when the triangulation has
    /// [`TopologyGuarantee::PLManifold`]; use [`ValidationPolicy::ExplicitOnly`] for
    /// caller-owned full validation checkpoints with stronger topology guarantees.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::ValidationPolicy;
    /// use delaunay::prelude::triangulation::{
    ///     TriangulationBuildFailure, TriangulationBuilder,
    /// };
    /// use delaunay::prelude::geometry::FastKernel;
    /// use delaunay::prelude::tds::Tds;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Build(#[from] TriangulationBuildFailure<(), (), 2>),
    /// #     #[error(transparent)]
    /// #     Validation(#[from] delaunay::prelude::ValidationConfigurationError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let mut tri = TriangulationBuilder::new(Tds::<(), (), 2>::empty(), FastKernel::new())
    ///     .build()?;
    ///
    /// tri.try_set_validation_policy(ValidationPolicy::Always)?;
    /// assert_eq!(tri.validation_policy(), ValidationPolicy::Always);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn try_set_validation_policy(
        &mut self,
        policy: ValidationPolicy,
    ) -> Result<(), ValidationConfigurationError> {
        validate_configuration(self.topology_guarantee, policy)?;
        self.validation_policy = policy;
        Ok(())
    }

    /// Tries to set the topology guarantee used for Level 3 Intrinsic PL Topology validation.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy`] when the
    /// requested guarantee cannot be represented with the current validation policy. Strengthening
    /// the guarantee can also return [`ValidationConfigurationError::TopologyGuaranteeValidation`]
    /// when the stored domain value does not satisfy the requested Level 3 invariants.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::TopologyGuarantee;
    /// use delaunay::prelude::triangulation::{
    ///     TriangulationBuildFailure, TriangulationBuilder,
    /// };
    /// use delaunay::prelude::geometry::FastKernel;
    /// use delaunay::prelude::tds::Tds;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Build(#[from] TriangulationBuildFailure<(), (), 2>),
    /// #     #[error(transparent)]
    /// #     Validation(#[from] delaunay::prelude::ValidationConfigurationError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let mut tri = TriangulationBuilder::new(Tds::<(), (), 2>::empty(), FastKernel::new())
    ///     .build()?;
    /// tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)?;
    /// assert_eq!(tri.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn try_set_topology_guarantee(
        &mut self,
        guarantee: TopologyGuarantee,
    ) -> Result<(), ValidationConfigurationError> {
        validate_configuration(guarantee, self.validation_policy)?;
        let previous = self.topology_guarantee;
        if previous == guarantee {
            return Ok(());
        }

        self.topology_guarantee = guarantee;
        if matches!(guarantee, TopologyGuarantee::PLManifold)
            && let Err(source) = self.is_valid_topology()
        {
            self.topology_guarantee = previous;
            return Err(ValidationConfigurationError::TopologyGuaranteeValidation {
                requested: guarantee,
                source: Box::new(source),
            });
        }
        // Cached Pachner feasibility also depends on the topology guarantee.
        self.tds.bump_generation();
        Ok(())
    }
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D> {
    /// Traverses the simplex neighbor graph for validation without assuming global connectivity.
    ///
    /// If `allowed` is `Some`, traversal is restricted to that set. Neighbors
    /// outside the allowed set are reported through `on_external_neighbor` so
    /// localized validation can still prove the new component attaches to the
    /// existing triangulation.
    #[must_use]
    fn traverse_simplex_neighbor_graph<F>(
        &self,
        start: SimplexKey,
        reserve: usize,
        allowed: Option<&SimplexKeySet>,
        mut on_external_neighbor: F,
    ) -> SimplexKeySet
    where
        F: FnMut(SimplexKey, SimplexKey),
    {
        let mut visited: SimplexKeySet = SimplexKeySet::default();
        visited.reserve(reserve);

        let mut stack: SimplexKeyBuffer = SimplexKeyBuffer::new();
        stack.push(start);

        while let Some(ck) = stack.pop() {
            if !visited.insert(ck) {
                continue;
            }

            let Some(simplex) = self.tds.simplex(ck) else {
                continue;
            };

            let Some(neighbors) = simplex.neighbor_keys() else {
                continue;
            };

            for n_opt in neighbors {
                let Some(nk) = n_opt else {
                    continue;
                };

                if !self.tds.contains_simplex(nk) {
                    continue;
                }

                if allowed.is_some_and(|allowed| !allowed.contains(&nk)) {
                    on_external_neighbor(ck, nk);
                    continue;
                }

                if !visited.contains(&nk) {
                    stack.push(nk);
                }
            }
        }

        visited
    }

    /// Validates topological invariants of the triangulation (Level 3).
    ///
    /// This checks the triangulation/topology layer **only**:
    /// - Codimension-1 pseudomanifold condition: each facet is one-sided or two-sided.
    /// - Topology-aware boundary manifoldness: true boundary facets must be closed ("no boundary of boundary").
    /// - Ridge-link validation (when `topology_guarantee.requires_ridge_links()`)
    /// - Vertex-link validation for [`TopologyGuarantee::PLManifold`]
    /// - Connectedness (single component in the simplex neighbor graph)
    /// - No isolated vertices (every vertex must be incident to at least one simplex)
    /// - Euler characteristic
    ///
    /// It intentionally does **not** validate lower layers (vertices/simplices or TDS structure).
    /// For cumulative validation, use [`Triangulation::validate`](Self::validate).
    ///
    /// # Errors
    ///
    /// Returns an [`InvariantError`] if:
    /// - The manifold-with-boundary facet property is violated.
    /// - The triangulation is disconnected (multiple simplex components).
    /// - An isolated vertex is detected (no incident simplex).
    /// - Euler characteristic validation fails.
    /// - The topology module reports an error (treated as inconsistent data structure).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayTriangulation, DelaunayTriangulationBuilder,
    ///     DelaunayTriangulationConstructionError, vertex,
    /// };
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    /// use delaunay::prelude::validation::ManifoldError;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Source(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices_4d = [
    ///     vertex![0.0, 0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 0.0, 1.0]?,
    /// ];
    /// let dt: DelaunayTriangulation<_, (), (), 4> =
    ///     DelaunayTriangulationBuilder::new(&vertices_4d).build()?;
    ///
    /// // Level 3: Intrinsic PL Topology (manifold-with-boundary + Euler characteristic)
    /// assert!(dt.as_triangulation().is_valid_topology().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn is_valid_topology(&self) -> Result<(), InvariantError> {
        self.validate_topology_core()
    }

    /// Returns the first actionable Level 3 Intrinsic PL Topology diagnostic, if any.
    ///
    /// This is the repair/retry-oriented counterpart to
    /// [`is_valid_topology`](Self::is_valid_topology). It preserves the
    /// [`InvariantKind`] grouping used by aggregate reports while returning at
    /// most one local failure.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// assert!(dt.as_triangulation().topology_diagnostic().is_none());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn topology_diagnostic(&self) -> Option<InvariantViolation> {
        self.topology_report()
            .err()
            .and_then(|report| report.violations.into_iter().next())
    }

    /// Generate a Level 3 Intrinsic PL Topology report.
    ///
    /// This report checks topology-layer invariants only. It assumes the TDS
    /// structure is already valid. Use [`validation_report`](Self::validation_report)
    /// for cumulative Levels 1-3 diagnostics, and
    /// [`realization_report`](Self::realization_report) for Level 4 realized-geometry
    /// diagnostics.
    ///
    /// # Errors
    ///
    /// Returns `Err(TriangulationValidationReport)` when one or more checkable
    /// topology-layer invariants fail.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// assert!(dt.as_triangulation().topology_report().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn topology_report(&self) -> Result<(), TriangulationValidationReport> {
        let mut violations = Vec::new();

        if let Err(source) = self.validate_global_connectedness() {
            violations.push(InvariantViolation {
                kind: InvariantKind::Connectedness,
                error: InvariantError::Triangulation { source },
            });
        }

        if let Err(error) = self.check_topology_after_connectivity() {
            violations.push(InvariantViolation {
                kind: InvariantKind::Topology,
                error,
            });
        }

        if violations.is_empty() {
            Ok(())
        } else {
            Err(TriangulationValidationReport { violations })
        }
    }

    /// Performs cumulative validation for Levels 1–3.
    ///
    /// This validates:
    /// - **Level 1–2** via [`Tds::validate`](crate::prelude::tds::Tds::validate)
    /// - **Level 3** via [`Triangulation::is_valid_topology`](Self::is_valid_topology)
    ///
    /// # Errors
    ///
    /// Returns an [`InvariantError`] if:
    /// - Any vertex/simplex is invalid (Level 1).
    /// - Level 2 Combinatorial Consistency fails.
    /// - Level 3 Intrinsic PL Topology validation fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, validation::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Source(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices_4d = [
    ///     vertex![0.0, 0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 0.0, 1.0]?,
    /// ];
    /// let dt: DelaunayTriangulation<_, (), (), 4> =
    ///     DelaunayTriangulationBuilder::new(&vertices_4d).build()?;
    ///
    /// // Levels 1–3: Element Validity + Combinatorial Consistency + Intrinsic PL Topology
    /// assert!(dt.as_triangulation().validate().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate(&self) -> Result<(), InvariantError> {
        self.tds.validate()?;
        self.validate_topology_core()
    }

    /// Collect diagnostics across Levels 1–3 for debugging and repair.
    ///
    /// If UUID-to-key mappings are inconsistent, the report retains the
    /// diagnostics collected at Levels 1–2 and skips Level 3.
    /// Otherwise, it combines those diagnostics with
    /// [`topology_report`](Self::topology_report), which can report a
    /// connectedness failure and at most one other topology failure.
    /// Revalidate after each repair to uncover any remaining violations.
    ///
    /// # Errors
    ///
    /// Returns `Err(TriangulationValidationReport)` with the violations detected
    /// before any early exit.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// assert!(dt.as_triangulation().validation_report().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn validation_report(&self) -> Result<(), TriangulationValidationReport> {
        let mut violations: Vec<InvariantViolation> = Vec::new();

        // Levels 1-2: reuse the TDS cumulative report.
        match self.tds.validation_report() {
            Ok(()) => {}
            Err(report) => {
                if report.violations.iter().any(|v| {
                    matches!(
                        v.kind,
                        TdsInvariantKind::VertexMappings | TdsInvariantKind::SimplexMappings
                    )
                }) {
                    return Err(report.into());
                }
                violations.extend(report.violations.into_iter().map(InvariantViolation::from));
            }
        }

        // Level 3: Intrinsic PL Topology.
        if let Err(report) = self.topology_report() {
            violations.extend(report.violations);
        }

        if violations.is_empty() {
            Ok(())
        } else {
            Err(TriangulationValidationReport { violations })
        }
    }

    /// Convert an [`InvariantError`] into the appropriate [`InsertionError`] variant.
    ///
    /// - `InvariantError::Tds { source }` → `InsertionError::TopologyValidation { source }`
    /// - `InvariantError::Triangulation { source }` → `InsertionError::TopologyValidationFailed { source }`
    /// - `InvariantError::Realization { source }` → `InsertionError::RealizationValidationFailed { source }`
    /// - `InvariantError::Delaunay { source }` → `InsertionError::DelaunayValidationFailed { source }`
    pub(crate) fn invariant_error_to_insertion_error(err: InvariantError) -> InsertionError {
        match err {
            InvariantError::Tds { source: tds_err } => {
                InsertionError::TopologyValidation { source: tds_err }
            }
            InvariantError::Triangulation { source: tri_err } => {
                InsertionError::TopologyValidationFailed {
                    context: InsertionTopologyValidationContext::InvariantConversion,
                    source: tri_err,
                }
            }
            InvariantError::Realization {
                source: realization_err,
            } => InsertionError::RealizationValidationFailed {
                source: realization_err,
            },
            InvariantError::Delaunay { source: dt_err } => {
                InsertionError::DelaunayValidationFailed { source: dt_err }
            }
        }
    }

    /// Runs mandatory mutation postconditions over the complete triangulation.
    ///
    /// This is the fallback when a mutation cannot report its changed simplex
    /// scope. It validates pseudomanifold boundary conditions, the necessary
    /// ridge-link condition for PL manifolds, and simplex orientation. It does
    /// not replace comprehensive Level 3 vertex-link certification.
    pub(crate) fn validate_mandatory_mutation_postconditions(&self) -> Result<(), InvariantError> {
        if self.tds.number_of_simplices() == 0 {
            return Ok(());
        }

        // Scoped incidence cannot replace a lost D >= 4 PL-link proof. This
        // deliberately routes only proof-losing cold paths through the full
        // Level 3 boundary; ordinary proof-preserving mutations stay local.
        if self.requires_link_recertification() {
            self.is_valid_topology()?;
        }

        let simplex_keys: SimplexKeyBuffer = self.tds.simplex_keys().collect();
        self.tds
            .validate_coherent_orientation_for_simplices(&simplex_keys)?;

        let facet_to_simplices: FacetToSimplicesMap = self.tds.build_facet_to_simplices_map()?;
        let facet_to_simplices =
            ValidatedFacetDegreeMap::try_from_facet_map(&self.tds, &facet_to_simplices)?;
        validate_closed_boundary_from_facets(facet_to_simplices, self.global_topology)?;

        if self.topology_guarantee.requires_ridge_links() {
            validate_ridge_links_in_tds(&self.tds)?;
        }

        // Keep geometric orientation non-negotiable during incremental insertion,
        // even when global validation is throttled. Run this after topology
        // checks so topology diagnostics still surface first.
        self.validate_local_realization_orientation(&simplex_keys)
            .map_err(|source| InvariantError::Realization { source })?;

        Ok(())
    }

    /// Runs the localized connectedness guard after insertion.
    ///
    /// This checks that surviving new simplices form one component and, when
    /// older simplices exist, that the new component attaches back to them via
    /// mutual neighbor pointers.
    pub(crate) fn validate_connectedness(
        &self,
        new_simplices: &SimplexKeyBuffer,
        operation: ReplacementOperation,
    ) -> Result<(), InsertionError> {
        let total_simplices = self.tds.number_of_simplices();
        if total_simplices == 0 {
            return Ok(());
        }

        let mut new_set: SimplexKeySet = SimplexKeySet::default();
        new_set.reserve(new_simplices.len());
        for &ck in new_simplices {
            if self.tds.contains_simplex(ck) {
                new_set.insert(ck);
            }
        }

        let expected_new_simplices = new_set.len();
        let disconnected = |reason, visited| InsertionError::TopologyValidation {
            source: TdsError::DisconnectedReplacement {
                operation,
                reason,
                visited,
                surviving: expected_new_simplices,
                total: total_simplices,
            },
        };
        let Some(&start) = new_set.iter().next() else {
            return Err(disconnected(ReplacementConnectivity::Empty, 0));
        };

        let mut touches_existing_simplices = false;

        let visited = self.traverse_simplex_neighbor_graph(
            start,
            expected_new_simplices,
            Some(&new_set),
            |ck, nk| {
                if touches_existing_simplices {
                    return;
                }

                // For connectivity between new simplices and existing simplices, require *mutual* adjacency.
                // This avoids treating one-way neighbor pointers as “connected”.
                if let Some(neighbor_simplex) = self.tds.simplex(nk)
                    && neighbor_simplex
                        .neighbor_keys()
                        .is_some_and(|mut neighbor_keys| {
                            neighbor_keys.any(|neighbor| neighbor == Some(ck))
                        })
                {
                    touches_existing_simplices = true;
                }
            },
        );

        if visited.len() != expected_new_simplices {
            return Err(disconnected(ReplacementConnectivity::Split, visited.len()));
        }

        if total_simplices > expected_new_simplices && !touches_existing_simplices {
            return Err(disconnected(
                ReplacementConnectivity::Detached,
                visited.len(),
            ));
        }

        Ok(())
    }

    /// Runs mandatory postconditions over the simplices touched by a mutation.
    ///
    /// Soundness boundary: the scoped path checks coherent orientation, local
    /// pseudomanifold facet incidence, ridge links, and geometric simplex
    /// orientation. Those local checks preserve the affected mutation scope
    /// when the pre-mutation value already carries the requested proof.
    /// Ridge links are a necessary fail-fast guard, not complete PL-manifold
    /// certification. An empty scope explicitly falls back to
    /// [`validate_mandatory_mutation_postconditions`](Self::validate_mandatory_mutation_postconditions).
    /// See [Scoped Local Validation and Flips \[4\]](https://github.com/acgetchell/delaunay/blob/main/REFERENCES.md#scoped-local-validation-and-flips)
    /// for the local-vs-global validation tradeoff.
    pub(crate) fn validate_local_mutation_postconditions(
        &self,
        simplices: &[SimplexKey],
    ) -> Result<(), InvariantError> {
        if self.tds.number_of_simplices() == 0 {
            return Ok(());
        }

        if self.requires_link_recertification() {
            self.is_valid_topology()?;
        }

        if simplices.is_empty() {
            return self.validate_mandatory_mutation_postconditions();
        }

        self.tds
            .validate_coherent_orientation_for_simplices(simplices)?;
        validate_local_pseudomanifold(&self.tds, self.global_topology, simplices)?;

        if self.topology_guarantee.requires_ridge_links() {
            validate_ridge_links_for_simplices_in_tds(&self.tds, simplices.iter().copied())?;
        }

        self.validate_local_realization_orientation(simplices)
            .map_err(|source| InvariantError::Realization { source })?;

        Ok(())
    }

    const fn validation_after_insertion_work(
        &self,
        suspicion: SuspicionFlags,
    ) -> Option<InsertionValidationWork> {
        if self.tds.number_of_simplices() == 0 {
            return None;
        }

        let should_validate = self.validation_policy.should_validate(suspicion);
        if should_validate {
            Some(InsertionValidationWork::FullValidation)
        } else {
            Some(InsertionValidationWork::MandatoryMutationPostconditions)
        }
    }

    pub(crate) fn validate_after_insertion_with_scope(
        &self,
        suspicion: SuspicionFlags,
        local_simplices: Option<&[SimplexKey]>,
    ) -> Result<(), InvariantError> {
        let Some(work) = self.validation_after_insertion_work(suspicion) else {
            return Ok(());
        };

        log_validation_trigger_if_enabled(self.validation_policy, suspicion);
        match work {
            InsertionValidationWork::FullValidation => {
                self.validate()?;
                self.is_valid_realization()
                    .map_err(|source| InvariantError::Realization { source })
            }
            InsertionValidationWork::MandatoryMutationPostconditions => local_simplices
                .map_or_else(
                    || self.validate_mandatory_mutation_postconditions(),
                    |simplices| self.validate_local_mutation_postconditions(simplices),
                ),
        }
    }

    /// Runs post-insertion validation and records count/timing telemetry for the selected work.
    pub(crate) fn validate_after_insertion_with_telemetry(
        &self,
        suspicion: SuspicionFlags,
        local_simplices: &[SimplexKey],
        telemetry: &mut InsertionTelemetry,
        telemetry_mode: InsertionTelemetryMode,
    ) -> Result<(), InvariantError> {
        let validation_work = self.validation_after_insertion_work(suspicion);
        let validation_started = validation_work.and_then(|_| telemetry_mode.start_timer());
        let validation_result =
            self.validate_after_insertion_with_scope(suspicion, Some(local_simplices));

        if validation_work.is_some() {
            record_topology_validation_telemetry(
                telemetry,
                validation_started.map(|started| duration_nanos_saturating(started.elapsed())),
            );
        }

        validation_result
    }
}

/// Logs when Level 3 validation is triggered (debug builds only).
#[inline]
fn log_validation_trigger_if_enabled(policy: ValidationPolicy, suspicion: SuspicionFlags) {
    #[cfg(debug_assertions)]
    if policy.should_validate(suspicion) && suspicion.is_suspicious() {
        tracing::debug!(target: "delaunay::validation", ?suspicion, "validation triggered");
    }

    // Keep the parameters "used" in release builds where the debug-only logging
    // is compiled out, so `cargo clippy -D warnings` stays clean across profiles.
    #[cfg(not(debug_assertions))]
    {
        let _ = policy;
        let _ = suspicion;
    }
}

/// Records one topology-validation pass and its optional elapsed time.
#[inline]
fn record_topology_validation_telemetry(
    telemetry: &mut InsertionTelemetry,
    elapsed_nanos: Option<u64>,
) {
    telemetry.topology_validation_calls = telemetry.topology_validation_calls.saturating_add(1);
    if let Some(elapsed_nanos) = elapsed_nanos {
        telemetry.topology_validation_nanos = telemetry
            .topology_validation_nanos
            .saturating_add(elapsed_nanos);
        telemetry.topology_validation_nanos_max =
            telemetry.topology_validation_nanos_max.max(elapsed_nanos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::algorithms::flips::{DelaunayRepairError, DelaunayRepairPostconditionFailure};
    use crate::core::algorithms::insertion::test_support::repair_neighbor_pointers;
    use crate::core::collections::{NeighborBuffer, SimplexVertexKeyBuffer};
    use crate::core::facet::FacetError;
    use crate::core::operations::InsertionOutcome;
    use crate::core::simplex::Simplex;
    use crate::core::tds::NeighborValidationError;
    use crate::core::test_support::build_wedge_two_s2_complexes_share_vertex_tds;
    use crate::core::vertex::Vertex;
    use crate::delaunay_model::DelaunayTriangulation;
    use crate::geometry::coordinate_range::CoordinateRange;
    use crate::geometry::kernel::FastKernel;
    use crate::geometry::point::Point;
    use crate::geometry::util::generate_random_points_in_range_seeded;
    use crate::incremental_builder::DelaunayIncrementalBuilder;
    use crate::repair::DelaunayRepairPolicy;
    use crate::topology::traits::topological_space::ToroidalConstructionMode;
    use crate::triangulation::construction::build_initial_simplex;
    use crate::triangulation::realization::TriangulationRealizationValidationError;
    use crate::validation::{DelaunayTriangulationValidationError, DelaunayVerificationError};
    use crate::vertex;

    use slotmap::KeyData;

    use std::{assert_matches, iter};

    fn synthetic_delaunay_verification_error(
        message: &str,
    ) -> DelaunayTriangulationValidationError {
        let _ = message;
        DelaunayTriangulationValidationError::VerificationFailed {
            source: DelaunayVerificationError::from(DelaunayRepairError::PostconditionFailed {
                reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected {
                    simplex_count: 1,
                }),
            })
            .into(),
        }
    }

    const fn synthetic_realization_error() -> TriangulationRealizationValidationError {
        TriangulationRealizationValidationError::UnsupportedTopology {
            topology: TopologyKind::Spherical,
            dimension: 3,
        }
    }

    fn test_vertex<const D: usize>(coords: [f64; D]) -> Vertex<(), D> {
        vertex!(coords).unwrap()
    }

    /// Builds a periodic 2×2×2 grid on the unit `T^3`.
    ///
    /// Each cube uses the Freudenthal–Kuhn triangulation (REFERENCES.md [11, 12]),
    /// with one tetrahedron for each of the six permutations of the axes.
    ///
    /// This fixture bypasses periodic quotient selection so validation coverage
    /// remains independent of the 3D construction-scaling work tracked in #416.
    fn build_periodic_three_torus_tds() -> Tds<(), (), 3> {
        const SIDE: usize = 2;
        const AXIS_PERMUTATIONS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];

        let mut tds = Tds::empty();
        let mut vertex_keys = Vec::with_capacity(SIDE.pow(3));
        for z in 0..SIDE {
            for y in 0..SIDE {
                for x in 0..SIDE {
                    vertex_keys.push(
                        tds.insert_vertex_with_mapping(test_vertex([
                            f64::from(u8::try_from(x).unwrap()) / 2.0,
                            f64::from(u8::try_from(y).unwrap()) / 2.0,
                            f64::from(u8::try_from(z).unwrap()) / 2.0,
                        ]))
                        .unwrap(),
                    );
                }
            }
        }

        let vertex_key = |coords: [usize; 3]| {
            let [x, y, z] = coords.map(|coordinate| coordinate % SIDE);
            vertex_keys[x + SIDE * (y + SIDE * z)]
        };

        for z in 0..SIDE {
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let origin = [x, y, z];
                    for permutation in AXIS_PERMUTATIONS {
                        let mut lifted = origin;
                        let mut simplex_vertices = vec![vertex_key(lifted)];
                        let mut offsets = vec![[0_i8; 3]];
                        for axis in permutation {
                            lifted[axis] += 1;
                            simplex_vertices.push(vertex_key(lifted));
                            offsets.push(
                                lifted.map(|coordinate| i8::try_from(coordinate / SIDE).unwrap()),
                            );
                        }

                        let mut simplex =
                            Simplex::try_new_with_data(simplex_vertices, None).unwrap();
                        simplex.set_periodic_vertex_offsets(offsets).unwrap();
                        tds.insert_simplex_with_mapping(simplex).unwrap();
                    }
                }
            }
        }

        tds.assign_neighbors().unwrap();
        tds.assign_incident_simplices().unwrap();
        tds.normalize_coherent_orientation().unwrap();
        tds
    }

    fn insert_test_vertex_with_coords<const D: usize>(
        tds: &mut Tds<(), (), D>,
        entries: &[(usize, f64)],
    ) -> VertexKey {
        let mut coords = [0.0_f64; D];
        for &(axis, value) in entries {
            coords[axis] = value;
        }
        tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap()
    }

    fn build_invalid_vertex_link_tds<const D: usize>() -> (Tds<(), (), D>, VertexKey) {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let shared = insert_test_vertex_with_coords(&mut tds, &[]);

        if D == 2 {
            let first_a = insert_test_vertex_with_coords(&mut tds, &[(0, 1.0)]);
            let first_b = insert_test_vertex_with_coords(&mut tds, &[(1, 1.0)]);
            let first_c = insert_test_vertex_with_coords(&mut tds, &[(0, -1.0)]);
            let second_a = insert_test_vertex_with_coords(&mut tds, &[(0, 10.0)]);
            let second_b = insert_test_vertex_with_coords(&mut tds, &[(0, 11.0), (1, 1.0)]);
            let second_c = insert_test_vertex_with_coords(&mut tds, &[(0, 9.0), (1, 1.0)]);

            for simplex_vertices in [
                vec![shared, first_a, first_b],
                vec![shared, first_b, first_c],
                vec![shared, first_c, first_a],
                vec![shared, second_a, second_b],
                vec![shared, second_b, second_c],
                vec![shared, second_c, second_a],
            ] {
                let _ = tds
                    .insert_simplex_with_mapping(
                        Simplex::try_new_with_data(simplex_vertices, None).unwrap(),
                    )
                    .unwrap();
            }

            tds.assign_incident_simplices().unwrap();
            return (tds, shared);
        }

        let mut first_simplex_vertices = vec![shared];
        for axis in 0..D {
            let mut coords = [0.0_f64; D];
            coords[axis] = 1.0;
            first_simplex_vertices
                .push(tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap());
        }

        let mut second_simplex_vertices = vec![shared];
        for axis in 0..D {
            let mut coords = [0.0_f64; D];
            coords[0] = 10.0;
            coords[axis] += 1.0;
            second_simplex_vertices
                .push(tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap());
        }

        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(first_simplex_vertices, None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(second_simplex_vertices, None).unwrap(),
            )
            .unwrap();

        tds.assign_incident_simplices().unwrap();

        (tds, shared)
    }

    fn build_disconnected_two_triangles_tds_2d() -> Tds<(), (), 2> {
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let a0 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        let a1 = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0]))
            .unwrap();
        let a2 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0]))
            .unwrap();

        let b0 = tds
            .insert_vertex_with_mapping(test_vertex([10.0, 0.0]))
            .unwrap();
        let b1 = tds
            .insert_vertex_with_mapping(test_vertex([11.0, 0.0]))
            .unwrap();
        let b2 = tds
            .insert_vertex_with_mapping(test_vertex([10.0, 1.0]))
            .unwrap();

        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![a0, a1, a2], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![b0, b1, b2], None).unwrap(),
            )
            .unwrap();

        tds
    }

    fn build_mobius_strip_tds_2d() -> Tds<(), (), 2> {
        let mut tds = Tds::empty();
        let mut vertices = Vec::with_capacity(6);
        for coords in [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
        ] {
            vertices.push(tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap());
        }

        for [a, b, c] in [
            [0, 2, 1],
            [2, 3, 1],
            [2, 4, 3],
            [4, 5, 3],
            [4, 1, 5],
            [1, 0, 5],
        ] {
            tds.insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![vertices[a], vertices[b], vertices[c]], None)
                    .unwrap(),
            )
            .unwrap();
        }
        tds.assign_neighbors().unwrap();
        tds
    }

    fn build_two_triangle_disk_tds_2d() -> Tds<(), (), 2> {
        let mut tds = Tds::empty();
        let mut vertices = Vec::with_capacity(4);
        for coords in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
            vertices.push(tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap());
        }
        for indices in [[0, 1, 2], [1, 3, 2]] {
            tds.insert_simplex_with_mapping(
                Simplex::try_new_with_data(indices.map(|index| vertices[index]).as_slice(), None)
                    .unwrap(),
            )
            .unwrap();
        }
        tds.assign_neighbors().unwrap();
        tds
    }

    fn build_coned_mobius_strip_tds_3d() -> Tds<(), (), 3> {
        let mut tds = Tds::empty();
        let mut vertices = Vec::with_capacity(6);
        for coords in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ] {
            vertices.push(tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap());
        }
        let apex = tds
            .insert_vertex_with_mapping(test_vertex([0.5, 0.5, 1.0]))
            .unwrap();

        for [a, b, c] in [
            [0, 2, 1],
            [2, 3, 1],
            [2, 4, 3],
            [4, 5, 3],
            [4, 1, 5],
            [1, 0, 5],
        ] {
            tds.insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![vertices[a], vertices[b], vertices[c], apex], None)
                    .unwrap(),
            )
            .unwrap();
        }
        tds.assign_neighbors().unwrap();
        tds
    }

    fn build_two_tetrahedra_ball_tds_3d() -> Tds<(), (), 3> {
        let mut tds = Tds::empty();
        let mut vertices = Vec::with_capacity(5);
        for coords in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            vertices.push(tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap());
        }
        for indices in [[0, 1, 2, 3], [0, 2, 1, 4]] {
            tds.insert_simplex_with_mapping(
                Simplex::try_new_with_data(indices.map(|index| vertices[index]).as_slice(), None)
                    .unwrap(),
            )
            .unwrap();
        }
        tds.assign_neighbors().unwrap();
        tds
    }

    fn build_three_triangles_sharing_edge_tds_2d() -> Tds<(), (), 2> {
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let v0 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        let v1 = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0]))
            .unwrap();
        let v2 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0]))
            .unwrap();
        let v3 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, -1.0]))
            .unwrap();
        let v4 = tds
            .insert_vertex_with_mapping(test_vertex([2.0, 0.0]))
            .unwrap();

        let _ = tds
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
            .insert_simplex_bypassing_topology_checks_for_test(
                Simplex::try_new_with_data(vec![v0, v1, v4], None).unwrap(),
            )
            .unwrap();

        tds
    }

    fn build_topologically_valid_self_overlapping_tds_2d() -> (Tds<(), (), 2>, SimplexKeyBuffer) {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let mut vertices = Vec::new();
        for coords in [
            [1.850_341_970_997_476_4, 3.808_736_162_215_642_4],
            [-1.705_108_018_057_679, 3.541_228_835_829_82],
            [-1.151_312_061_387_885_3, 0.227_299_663_756_810_77],
            [0.478_746_443_632_698_25, 2.055_189_799_064_582],
            [-1.383_321_070_900_029, -1.797_028_018_114_396_3],
            [3.030_089_610_961_752_6, 2.181_406_554_808_236_6],
        ] {
            vertices.push(tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap());
        }

        let mut simplex_keys = SimplexKeyBuffer::new();
        for simplex_vertices in [
            [vertices[0], vertices[2], vertices[3]],
            [vertices[5], vertices[3], vertices[2]],
            [vertices[4], vertices[3], vertices[1]],
            [vertices[3], vertices[4], vertices[0]],
            [vertices[3], vertices[5], vertices[1]],
        ] {
            let simplex_vertices: SimplexVertexKeyBuffer = simplex_vertices.into_iter().collect();
            simplex_keys.push(
                tds.insert_simplex_with_mapping(
                    Simplex::try_new_with_data(simplex_vertices, None).unwrap(),
                )
                .unwrap(),
            );
        }

        tds.force_construction_complete_for_test();
        tds.assign_neighbors().unwrap();
        tds.assign_incident_simplices().unwrap();

        (tds, simplex_keys)
    }

    fn unit_simplex_vertices<const D: usize>() -> Vec<Vertex<(), D>> {
        let mut vertices = Vec::with_capacity(D + 1);
        vertices.push(test_vertex([0.0_f64; D]));
        for axis in 0..D {
            let mut coords = [0.0_f64; D];
            coords[axis] = 1.0;
            vertices.push(test_vertex(coords));
        }
        vertices
    }

    fn unit_simplex_interior_vertex<const D: usize>() -> Vertex<(), D> {
        test_vertex([0.125_f64; D])
    }

    fn build_single_tet() -> (
        Triangulation<FastKernel<f64>, (), (), 3>,
        [VertexKey; 4],
        SimplexKey,
    ) {
        let mut tds: Tds<(), (), 3> = Tds::empty();
        let v0 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 0.0]))
            .unwrap();
        let v1 = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0, 0.0]))
            .unwrap();
        let v2 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0, 0.0]))
            .unwrap();
        let v3 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 1.0]))
            .unwrap();
        let ck = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v3], None).unwrap(),
            )
            .unwrap();
        for vk in [v0, v1, v2, v3] {
            tds.vertex_mut_for_test(vk)
                .unwrap()
                .set_incident_simplex(Some(ck));
        }

        (
            Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds),
            [v0, v1, v2, v3],
            ck,
        )
    }

    fn build_degenerate_tet() -> (Triangulation<FastKernel<f64>, (), (), 3>, SimplexKey) {
        let mut tds: Tds<(), (), 3> = Tds::empty();
        let v0 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 0.0]))
            .unwrap();
        let v1 = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0, 0.0]))
            .unwrap();
        let v2 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0, 0.0]))
            .unwrap();
        let v3 = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 1.0, 0.0]))
            .unwrap();
        let ck = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v3], None).unwrap(),
            )
            .unwrap();
        for vk in [v0, v1, v2, v3] {
            tds.vertex_mut_for_test(vk)
                .unwrap()
                .set_incident_simplex(Some(ck));
        }

        (
            Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds),
            ck,
        )
    }

    #[test]
    fn triangulation_validation_error_try_from_manifold_error_preserves_detail() {
        let tds_err = TdsError::InconsistentDataStructure {
            message: "unit test".to_string(),
        };

        assert_eq!(
            TriangulationValidationError::try_from(ManifoldError::Tds {
                source: tds_err.clone()
            }),
            Err(tds_err.clone())
        );
        assert_eq!(
            InvariantError::from(ManifoldError::Tds {
                source: tds_err.clone()
            }),
            InvariantError::Tds { source: tds_err }
        );

        assert_matches!(
            TriangulationValidationError::try_from(ManifoldError::ManifoldFacetMultiplicity {
                facet_key: 123,
                simplex_count: 3
            })
            .unwrap(),
            TriangulationValidationError::ManifoldFacetMultiplicity {
                facet_key: 123,
                simplex_count: 3
            }
        );

        assert_matches!(
            TriangulationValidationError::try_from(ManifoldError::BoundaryRidgeMultiplicity {
                ridge_key: 0x00ab_cdef,
                boundary_facet_count: 4
            })
            .unwrap(),
            TriangulationValidationError::BoundaryRidgeMultiplicity {
                ridge_key: 0x00ab_cdef,
                boundary_facet_count: 4
            }
        );

        let ridge_vertex = VertexKey::from(KeyData::from_ffi(7));
        assert_matches!(
            TriangulationValidationError::try_from(ManifoldError::RidgeNotFound {
                ridge_vertices: iter::once(ridge_vertex).collect()
            })
            .unwrap(),
            TriangulationValidationError::RidgeNotFound { ridge_vertices }
                if ridge_vertices.as_slice() == [ridge_vertex]
        );

        assert_matches!(
            TriangulationValidationError::try_from(ManifoldError::RidgeLinkNotManifold {
                ridge_key: 0x00ab_cdef,
                link_vertex_count: 7,
                link_edge_count: 8,
                max_degree: 3,
                degree_one_vertices: 2,
                connected: false
            })
            .unwrap(),
            TriangulationValidationError::RidgeLinkNotManifold {
                ridge_key: 0x00ab_cdef,
                link_vertex_count: 7,
                link_edge_count: 8,
                max_degree: 3,
                degree_one_vertices: 2,
                connected: false
            }
        );

        assert_matches!(
            TriangulationValidationError::try_from(ManifoldError::VertexLinkNotManifold {
                vertex_key: VertexKey::from(KeyData::from_ffi(1)),
                link_vertex_count: 3,
                link_simplex_count: 4,
                boundary_facet_count: 1,
                max_degree: 2,
                connected: false,
                interior_vertex: true,
            })
            .unwrap(),
            TriangulationValidationError::VertexLinkNotManifold {
                link_vertex_count: 3,
                link_simplex_count: 4,
                boundary_facet_count: 1,
                max_degree: 2,
                connected: false,
                interior_vertex: true,
                ..
            }
        );
    }

    #[test]
    fn triangulation_validation_error_preserves_boundary_classification_detail() {
        let closed_topology_simplex_key = SimplexKey::from(KeyData::from_ffi(11));
        let closed_topology_simplex_uuid = Uuid::from_u128(0x1111);
        assert_matches!(
            TriangulationValidationError::try_from(
                ManifoldError::BoundaryFacetInClosedTopology {
                    topology: TopologyKind::Spherical,
                    facet_key: 0xfeed_face,
                    simplex_key: closed_topology_simplex_key,
                    simplex_uuid: closed_topology_simplex_uuid,
                    facet_index: 2
                }
            )
            .unwrap(),
            TriangulationValidationError::BoundaryFacetInClosedTopology {
                topology: TopologyKind::Spherical,
                facet_key: 0xfeed_face,
                simplex_key,
                simplex_uuid,
                facet_index: 2
            } if simplex_key == closed_topology_simplex_key
                && simplex_uuid == closed_topology_simplex_uuid
        );

        let non_periodic_simplex_key = SimplexKey::from(KeyData::from_ffi(12));
        let non_periodic_simplex_uuid = Uuid::from_u128(0x2222);
        assert_matches!(
            TriangulationValidationError::try_from(
                ManifoldError::PeriodicIdentificationInNonPeriodicTopology {
                    topology: TopologyKind::Euclidean,
                    facet_key: 0xdeca_fbad,
                    simplex_key: non_periodic_simplex_key,
                    simplex_uuid: non_periodic_simplex_uuid,
                    facet_index: 1
                }
            )
            .unwrap(),
            TriangulationValidationError::PeriodicIdentificationInNonPeriodicTopology {
                topology: TopologyKind::Euclidean,
                facet_key: 0xdeca_fbad,
                simplex_key,
                simplex_uuid,
                facet_index: 1
            } if simplex_key == non_periodic_simplex_key
                && simplex_uuid == non_periodic_simplex_uuid
        );
    }

    #[test]
    fn topology_error_adapter_preserves_validation_layering() {
        let value = isize::MAX as i128 + 1;
        assert_eq!(
            invariant_error_from_topology_error(TopologyError::EulerCharacteristicOutOfRange {
                value: Box::new(value),
            }),
            InvariantError::Triangulation {
                source: TriangulationValidationError::EulerCharacteristicOutOfRange {
                    value: Box::new(value),
                },
            }
        );

        let facet_map_err = TdsError::InconsistentDataStructure {
            message: "facet map".to_string(),
        };
        assert_eq!(
            invariant_error_from_topology_error(TopologyError::FacetMapBuild {
                source: facet_map_err.clone()
            }),
            InvariantError::Tds {
                source: facet_map_err
            }
        );

        let boundary_enumeration_err = TdsError::InconsistentDataStructure {
            message: "boundary enumeration".to_string(),
        };
        assert_eq!(
            invariant_error_from_topology_error(TopologyError::BoundaryFacetEnumeration {
                source: boundary_enumeration_err.clone()
            }),
            InvariantError::Tds {
                source: boundary_enumeration_err
            }
        );

        let boundary_count_err = TdsError::InconsistentDataStructure {
            message: "boundary count".to_string(),
        };
        assert_eq!(
            invariant_error_from_topology_error(TopologyError::BoundaryFacetCount {
                source: boundary_count_err.clone()
            }),
            InvariantError::Tds {
                source: boundary_count_err
            }
        );

        assert_eq!(
            invariant_error_from_topology_error(TopologyError::BoundaryFacetSimplexAccess {
                source: FacetError::SimplexNotFoundInTriangulation
            }),
            InvariantError::Tds {
                source: TdsError::FacetError {
                    source: FacetError::SimplexNotFoundInTriangulation
                }
            }
        );

        let simplex_key = SimplexKey::from(KeyData::from_ffi(13));
        let simplex_uuid = Uuid::from_u128(0x3333);
        assert_matches!(
            invariant_error_from_topology_error(TopologyError::BoundaryClassification {
                source: Box::new(ManifoldError::BoundaryFacetInClosedTopology {
                    topology: TopologyKind::Toroidal,
                    facet_key: 0x1234_5678,
                    simplex_key,
                    simplex_uuid,
                    facet_index: 3
                })
            }),
            InvariantError::Triangulation { source:
                TriangulationValidationError::BoundaryFacetInClosedTopology {
                    topology: TopologyKind::Toroidal,
                    facet_key: 0x1234_5678,
                    simplex_key: observed_simplex_key,
                    simplex_uuid: observed_simplex_uuid,
                    facet_index: 3
                }
             } if observed_simplex_key == simplex_key && observed_simplex_uuid == simplex_uuid
        );
    }

    #[test]
    fn try_global_topology_setter_rejects_closed_metadata_for_euclidean_boundary() {
        let vertices: Vec<Vertex<(), 2>> = vec![
            test_vertex([0.0, 0.0]),
            test_vertex([1.0, 0.0]),
            test_vertex([0.0, 1.0]),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        let err = tri
            .try_set_global_topology(GlobalTopology::Spherical)
            .unwrap_err();

        assert_matches!(
            err,
            InvariantError::Triangulation {
                source: TriangulationValidationError::BoundaryFacetInClosedTopology {
                    topology: TopologyKind::Spherical,
                    ..
                }
            }
        );
        assert_eq!(tri.global_topology(), GlobalTopology::Euclidean);
        assert!(tri.is_valid_topology().is_ok());
    }

    #[test]
    fn validation_policy_should_validate_matrix() {
        let clean = SuspicionFlags::default();
        let suspicious = SuspicionFlags {
            perturbation_used: true,
            ..SuspicionFlags::default()
        };

        assert!(!ValidationPolicy::Never.should_validate(clean));
        assert!(!ValidationPolicy::Never.should_validate(suspicious));
        assert!(!ValidationPolicy::ExplicitOnly.should_validate(clean));
        assert!(!ValidationPolicy::ExplicitOnly.should_validate(suspicious));
        assert!(ValidationPolicy::Always.should_validate(clean));
        assert!(ValidationPolicy::Always.should_validate(suspicious));
        assert!(!ValidationPolicy::OnSuspicion.should_validate(clean));
        assert!(ValidationPolicy::OnSuspicion.should_validate(suspicious));
        assert!(ValidationPolicy::DebugOnly.should_validate(suspicious));
        assert_eq!(
            ValidationPolicy::DebugOnly.should_validate(clean),
            cfg!(debug_assertions)
        );
    }

    #[test]
    fn topology_guarantee_helper_matrix_and_policy_compatibility() {
        assert_eq!(TopologyGuarantee::default(), TopologyGuarantee::DEFAULT);
        assert_eq!(TopologyGuarantee::DEFAULT, TopologyGuarantee::PLManifold);
        assert!(!TopologyGuarantee::Pseudomanifold.requires_vertex_links());
        assert!(TopologyGuarantee::PLManifold.requires_vertex_links());
        assert!(!TopologyGuarantee::Pseudomanifold.requires_ridge_links());
        assert!(TopologyGuarantee::PLManifold.requires_ridge_links());
        assert_eq!(
            TopologyGuarantee::PLManifold.default_validation_policy(),
            ValidationPolicy::ExplicitOnly
        );
        assert_eq!(
            TopologyGuarantee::Pseudomanifold.default_validation_policy(),
            ValidationPolicy::OnSuspicion
        );

        let tri = Triangulation::<FastKernel<f64>, (), (), 2>::new_empty(FastKernel::new());
        assert_eq!(
            tri.validation_policy(),
            TopologyGuarantee::DEFAULT.default_validation_policy()
        );

        for policy in [
            ValidationPolicy::Never,
            ValidationPolicy::ExplicitOnly,
            ValidationPolicy::OnSuspicion,
            ValidationPolicy::Always,
            ValidationPolicy::DebugOnly,
        ] {
            assert!(TopologyGuarantee::Pseudomanifold.is_compatible_with_policy(policy));
        }

        assert!(!TopologyGuarantee::PLManifold.is_compatible_with_policy(ValidationPolicy::Never));
        assert!(
            TopologyGuarantee::PLManifold.is_compatible_with_policy(ValidationPolicy::ExplicitOnly)
        );
        assert!(
            TopologyGuarantee::PLManifold.is_compatible_with_policy(ValidationPolicy::OnSuspicion)
        );
        assert!(TopologyGuarantee::PLManifold.is_compatible_with_policy(ValidationPolicy::Always));
    }

    macro_rules! test_validation_configuration_paths {
        ($($dim:expr),+ $(,)?) => {
            pastey::paste! {
                $(
                    #[test]
                    fn [<validation_accessors_and_mutators_round_trip_ $dim d>]() {
                        let mut tri: Triangulation<FastKernel<f64>, (), (), $dim> =
                            Triangulation::new_empty(FastKernel::new());
                        assert_eq!(tri.topology_guarantee(), TopologyGuarantee::PLManifold);
                        assert_eq!(tri.validation_policy(), ValidationPolicy::ExplicitOnly);

                        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
                            .unwrap();
                        tri.try_set_validation_policy(ValidationPolicy::Always)
                            .unwrap();

                        assert_eq!(tri.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
                        assert_eq!(tri.validation_policy(), ValidationPolicy::Always);
                    }

                    #[test]
                    fn [<explicit_only_policy_supports_manual_pl_manifold_validation_ $dim d>]() {
                        let mut tri: Triangulation<FastKernel<f64>, (), (), $dim> =
                            Triangulation::new_empty(FastKernel::new());

                        assert_eq!(tri.topology_guarantee(), TopologyGuarantee::PLManifold);
                        assert_eq!(tri.validation_policy(), ValidationPolicy::ExplicitOnly);

                        tri.try_set_validation_policy(ValidationPolicy::ExplicitOnly)
                            .unwrap();
                        assert_eq!(tri.validation_policy(), ValidationPolicy::ExplicitOnly);
                    }

                    #[test]
                    fn [<incompatible_policy_rejected_even_when_vertex_link_validation_succeeds_ $dim d>]() {
                        let mut tri: Triangulation<FastKernel<f64>, (), (), $dim> =
                            Triangulation::new_empty(FastKernel::new());

                        assert_eq!(tri.topology_guarantee(), TopologyGuarantee::PLManifold);
                        assert!(tri.validate_vertex_links().is_ok());

                        assert_eq!(
                            tri.try_set_validation_policy(ValidationPolicy::Never),
                            Err(
                                ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
                                    topology_guarantee: TopologyGuarantee::PLManifold,
                                    validation_policy: ValidationPolicy::Never,
                                }
                            )
                        );
                        assert_eq!(tri.validation_policy(), ValidationPolicy::ExplicitOnly);

                    }

                    #[test]
                    fn [<incompatible_guarantee_rejected_even_when_vertex_link_validation_succeeds_ $dim d>]() {
                        let mut tri: Triangulation<FastKernel<f64>, (), (), $dim> =
                            Triangulation::new_empty(FastKernel::new());

                        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
                            .unwrap();
                        tri.try_set_validation_policy(ValidationPolicy::Never)
                            .unwrap();
                        assert_eq!(tri.validation_policy(), ValidationPolicy::Never);
                        assert_eq!(tri.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
                        assert!(tri.validate_vertex_links().is_ok());

                        assert_eq!(
                            tri.try_set_topology_guarantee(TopologyGuarantee::PLManifold),
                            Err(
                                ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
                                    topology_guarantee: TopologyGuarantee::PLManifold,
                                    validation_policy: ValidationPolicy::Never,
                                }
                            )
                        );
                        assert_eq!(tri.topology_guarantee(), TopologyGuarantee::Pseudomanifold);

                    }

                    #[test]
                    fn [<explicit_vertex_link_validation_accepts_simplex_pseudomanifold_ $dim d>]() {
                        let vertices = unit_simplex_vertices::<$dim>();
                        let tds =
                            crate::triangulation::construction::build_initial_simplex::<(), (), $dim>(&vertices)
                                .unwrap();
                        let mut tri =
                            Triangulation::<FastKernel<f64>, (), (), $dim>::new_with_tds(FastKernel::new(), tds);

                        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
                            .unwrap();
                        assert!(tri.validate_vertex_links().is_ok());
                    }

                    #[test]
                    fn [<explicit_vertex_link_validation_reports_invalid_link_ $dim d>]() {
                        let (tds, expected_vertex_key) = build_invalid_vertex_link_tds::<$dim>();

                        let tri =
                            Triangulation::<FastKernel<f64>, (), (), $dim>::new_with_tds(FastKernel::new(), tds);
                        match tri.validate_vertex_links() {
                            Err(ManifoldError::VertexLinkNotManifold { vertex_key, .. }) => {
                                assert_eq!(vertex_key, expected_vertex_key);
                            }
                            other => panic!("Expected VertexLinkNotManifold, got {other:?}"),
                        }
                    }

                    #[test]
                    fn [<incompatible_policy_rejected_when_vertex_link_validation_fails_ $dim d>]() {
                        let (tds, _) = build_invalid_vertex_link_tds::<$dim>();
                        let mut tri =
                            Triangulation::<FastKernel<f64>, (), (), $dim>::new_with_tds(FastKernel::new(), tds);

                        assert_matches!(
                            tri.validate_vertex_links(),
                            Err(ManifoldError::VertexLinkNotManifold { .. })
                        );
                        assert_eq!(tri.validation_policy(), ValidationPolicy::ExplicitOnly);
                        assert_eq!(
                            tri.try_set_validation_policy(ValidationPolicy::Never),
                            Err(
                                ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
                                    topology_guarantee: TopologyGuarantee::PLManifold,
                                    validation_policy: ValidationPolicy::Never,
                                }
                            )
                        );
                    }

                    #[test]
                    fn [<incompatible_guarantee_rejected_when_pl_certification_fails_ $dim d>]() {
                        let (tds, _) = build_invalid_vertex_link_tds::<$dim>();
                        let mut tri =
                            Triangulation::<FastKernel<f64>, (), (), $dim>::new_with_tds(FastKernel::new(), tds);

                        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
                            .unwrap();
                        tri.try_set_validation_policy(ValidationPolicy::ExplicitOnly)
                            .unwrap();
                        assert_eq!(tri.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
                        assert_eq!(tri.validation_policy(), ValidationPolicy::ExplicitOnly);
                        assert_matches!(
                            tri.try_set_topology_guarantee(TopologyGuarantee::PLManifold),
                            Err(ValidationConfigurationError::TopologyGuaranteeValidation {
                                requested: TopologyGuarantee::PLManifold,
                                ..
                            })
                        );
                    }
                )+
            }
        };
    }

    test_validation_configuration_paths!(2, 3, 4, 5);

    #[test]
    fn validate_after_insertion_skips_when_no_simplices() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 2> =
            Triangulation::new_empty(FastKernel::new());

        tri.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();
        let _ = tri
            .tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        assert_eq!(tri.number_of_simplices(), 0);

        tri.validate_after_insertion_with_scope(SuspicionFlags::default(), None)
            .unwrap();
    }

    #[test]
    fn validate_after_insertion_calls_is_valid_when_policy_triggers() {
        let tds = build_disconnected_two_triangles_tds_2d();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        tri.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();

        match tri.validate_after_insertion_with_scope(SuspicionFlags::default(), None) {
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::Disconnected { .. },
            }) => {}
            other => panic!("Expected Disconnected error, got {other:?}"),
        }
    }

    #[test]
    fn validate_after_insertion_full_validation_includes_tds_layer() {
        let (mut tri, [v0, _, _, _], _) = build_single_tet();
        let uuid = tri.tds.vertex(v0).unwrap().uuid();
        tri.tds.remove_vertex_uuid_mapping_for_test(&uuid);
        tri.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();

        match tri.validate_after_insertion_with_scope(SuspicionFlags::default(), None) {
            Err(InvariantError::Tds {
                source: TdsError::MappingInconsistency { .. },
            }) => {}
            other => panic!(
                "Expected InvariantError::Tds with MappingInconsistency source, got {other:?}"
            ),
        }
    }

    #[test]
    fn validation_after_insertion_work_matches_policy_and_mandatory_postconditions() {
        let tds = build_disconnected_two_triangles_tds_2d();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        tri.try_set_validation_policy(ValidationPolicy::OnSuspicion)
            .unwrap();
        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();
        assert_eq!(
            tri.validation_after_insertion_work(SuspicionFlags::default()),
            Some(InsertionValidationWork::MandatoryMutationPostconditions)
        );

        tri.topology_guarantee = TopologyGuarantee::PLManifold;
        assert_eq!(
            tri.validation_after_insertion_work(SuspicionFlags::default()),
            Some(InsertionValidationWork::MandatoryMutationPostconditions)
        );

        tri.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();
        assert_eq!(
            tri.validation_after_insertion_work(SuspicionFlags::default()),
            Some(InsertionValidationWork::FullValidation)
        );
    }

    #[test]
    fn scoped_postconditions_reject_lost_high_dimensional_link_provenance() {
        let vertices = [
            test_vertex([0.0, 0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 0.0, 1.0]),
            test_vertex([0.1, 0.1, 0.1, 0.1]),
        ];
        let mut tri = DelaunayTriangulation::builder(&vertices)
            .build()
            .unwrap()
            .into_triangulation();
        assert!(tri.number_of_simplices() > 1);
        let scope: SimplexKeyBuffer = tri.tds.simplex_keys().collect();

        tri.invalidate_link_construction_provenance();

        assert_matches!(
            tri.validate_local_mutation_postconditions(&scope),
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::HighDimensionalVertexLinkUnproven { .. }
            })
        );
    }

    #[test]
    fn invariant_error_to_insertion_error_maps_all_arms() {
        let inv = InvariantError::Tds {
            source: TdsError::InconsistentDataStructure {
                message: "test".to_string(),
            },
        };
        let ins =
            Triangulation::<FastKernel<f64>, (), (), 3>::invariant_error_to_insertion_error(inv);
        assert_matches!(ins, InsertionError::TopologyValidation { source: _ });

        let inv = InvariantError::Triangulation {
            source: TriangulationValidationError::IsolatedVertex {
                vertex_key: VertexKey::from(KeyData::from_ffi(1)),
                vertex_uuid: Uuid::nil(),
            },
        };
        let ins =
            Triangulation::<FastKernel<f64>, (), (), 3>::invariant_error_to_insertion_error(inv);
        assert_matches!(ins, InsertionError::TopologyValidationFailed { .. });

        let inv = InvariantError::Realization {
            source: synthetic_realization_error(),
        };
        let ins =
            Triangulation::<FastKernel<f64>, (), (), 3>::invariant_error_to_insertion_error(inv);
        assert_matches!(ins, InsertionError::RealizationValidationFailed { .. });

        let inv = InvariantError::Delaunay {
            source: synthetic_delaunay_verification_error("test"),
        };
        let ins =
            Triangulation::<FastKernel<f64>, (), (), 3>::invariant_error_to_insertion_error(inv);
        assert_matches!(ins, InsertionError::DelaunayValidationFailed { .. });
    }

    #[test]
    fn from_manifold_error_routes_tds_and_topology_layers() {
        let tds_err = TdsError::InconsistentDataStructure {
            message: "underlying TDS issue".to_string(),
        };
        let manifold_err = ManifoldError::Tds {
            source: tds_err.clone(),
        };
        assert_eq!(
            InvariantError::from(manifold_err),
            InvariantError::Tds { source: tds_err }
        );

        let err = ManifoldError::ManifoldFacetMultiplicity {
            facet_key: 999,
            simplex_count: 5,
        };
        let inv = InvariantError::from(err);
        assert_matches!(
            inv,
            InvariantError::Triangulation {
                source: TriangulationValidationError::ManifoldFacetMultiplicity {
                    facet_key: 999,
                    simplex_count: 5
                }
            }
        );

        let ridge_vertex = VertexKey::from(KeyData::from_ffi(42));
        let inv = InvariantError::from(ManifoldError::RidgeNotFound {
            ridge_vertices: iter::once(ridge_vertex).collect(),
        });
        assert_matches!(
            inv,
            InvariantError::Triangulation { source: TriangulationValidationError::RidgeNotFound {
                ridge_vertices
            } } if ridge_vertices.as_slice() == [ridge_vertex]
        );
    }

    #[test]
    fn isolated_vertex_error_display_is_informative() {
        let err = TriangulationValidationError::IsolatedVertex {
            vertex_key: VertexKey::from(KeyData::from_ffi(42)),
            vertex_uuid: Uuid::nil(),
        };
        let msg = err.to_string();
        assert!(msg.contains("Isolated vertex"));
        assert!(msg.contains("not incident to any simplex"));
    }

    #[test]
    fn is_valid_returns_triangulation_error_for_isolated_vertex() {
        let (mut tri, _, _) = build_single_tet();
        let iso = tri
            .tds
            .insert_vertex_with_mapping(test_vertex([0.5, 0.5, 0.5]))
            .unwrap();

        match tri.is_valid_topology() {
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::IsolatedVertex { vertex_key, .. },
            }) => assert_eq!(vertex_key, iso),
            other => {
                panic!(
                    "Expected InvariantError::Triangulation with IsolatedVertex source, got {other:?}"
                )
            }
        }
    }

    #[test]
    fn is_valid_returns_triangulation_error_for_disconnected() {
        let tds = build_disconnected_two_triangles_tds_2d();
        let tri = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        match tri.is_valid_topology() {
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::Disconnected { simplex_count },
            }) => assert_eq!(simplex_count, 2),
            other => {
                panic!(
                    "Expected InvariantError::Triangulation with Disconnected source, got {other:?}"
                )
            }
        }
    }

    #[test]
    fn validate_returns_invariant_error_from_tds_layer() {
        let (mut tri, [v0, _, _, _], _) = build_single_tet();
        let uuid = tri.tds.vertex(v0).unwrap().uuid();
        tri.tds.remove_vertex_uuid_mapping_for_test(&uuid);

        match tri.validate() {
            Err(InvariantError::Tds {
                source: TdsError::MappingInconsistency { .. },
            }) => {}
            other => panic!(
                "Expected InvariantError::Tds with MappingInconsistency source, got {other:?}"
            ),
        }
    }

    #[test]
    fn validate_returns_invariant_error_from_topology_layer() {
        let (mut tri, _, _) = build_single_tet();
        let _ = tri
            .tds
            .insert_vertex_with_mapping(test_vertex([0.5, 0.5, 0.5]))
            .unwrap();

        match tri.validate() {
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::IsolatedVertex { .. },
            }) => {}
            other => {
                panic!(
                    "Expected InvariantError::Triangulation with IsolatedVertex source, got {other:?}"
                )
            }
        }
    }

    #[test]
    fn validation_report_ok_for_valid_triangulation() {
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
            test_vertex([0.5, 0.5, 0.5]),
        ];
        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        assert!(dt.as_triangulation().validation_report().is_ok());
    }

    #[test]
    fn validation_report_reports_isolated_vertex_topology_violation() {
        let (mut tri, _, _) = build_single_tet();
        let _ = tri
            .tds
            .insert_vertex_with_mapping(test_vertex([0.5, 0.5, 0.5]))
            .unwrap();

        let report = tri.validation_report().unwrap_err();
        assert!(!report.is_empty());
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.kind == InvariantKind::Topology),
            "Expected Topology violation in report"
        );
    }

    #[test]
    fn validate_global_connectedness_ok_for_connected() {
        let (tri, _, _) = build_single_tet();
        assert!(tri.validate_global_connectedness().is_ok());
    }

    #[test]
    fn validate_no_isolated_vertices_ok_when_no_vertices() {
        let tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());
        assert!(tri.validate_no_isolated_vertices().is_ok());
    }

    macro_rules! test_is_valid_topology {
        ($dim:expr, [$($simplex_coords:expr),+ $(,)?]) => {
            pastey::paste! {
                #[test]
                fn [<is_valid_topology_ $dim d>]() {
                    let vertices: Vec<Vertex<(), $dim>> = vec![
                        $(test_vertex($simplex_coords)),+
                    ];

                    let expected_vertices = vertices.len();
                    assert_eq!(expected_vertices, $dim + 1);

                    let dt = DelaunayTriangulation::builder(&vertices).build()
                        .expect("simplex construction should succeed");
                    let tri = dt.as_triangulation();

                    assert!(tri.is_valid_topology().is_ok());
                    assert_eq!(tri.number_of_vertices(), expected_vertices);
                    assert_eq!(tri.number_of_simplices(), 1);
                }
            }
        };
    }

    test_is_valid_topology!(2, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    test_is_valid_topology!(
        3,
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ]
    );
    test_is_valid_topology!(
        4,
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ]
    );
    test_is_valid_topology!(
        5,
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0]
        ]
    );

    /// A cloned owner can have matching keys but cannot supply facet evidence for this owner.
    #[test]
    fn topology_certification_rejects_foreign_facets() {
        let tri = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(
            FastKernel::new(),
            build_two_triangle_disk_tds_2d(),
        );
        let other = tri.tds.clone();
        let facets = other.build_facet_to_simplices_map().unwrap();
        let proof = ValidatedFacetDegreeMap::try_from_facet_map(&other, &facets).unwrap();

        assert_matches!(
            tri.certify_topology_from_facets(proof),
            Err(InvariantError::Tds {
                source: TdsError::FacetError {
                    source: FacetError::FacetIndexOwnerMismatch
                },
            })
        );
    }

    #[test]
    fn is_valid_topology_empty() {
        let tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        assert!(tri.is_valid_topology().is_ok());
        assert!(tri.orientation_witness().unwrap().is_empty());
    }

    #[test]
    fn orientation_witness_distinguishes_local_ordering_from_intrinsic_orientability_2d() {
        let non_orientable = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(
            FastKernel::new(),
            build_mobius_strip_tds_2d(),
        );
        assert_matches!(
            non_orientable.orientation_witness(),
            Err(InvariantError::Triangulation { source:
                TriangulationValidationError::NonOrientable {
                    simplex1_key,
                    simplex1_uuid,
                    simplex1_facet_index,
                    simplex2_key,
                    simplex2_uuid,
                    simplex2_facet_index,
                }
             }) if non_orientable.tds.simplex(simplex1_key).map(Simplex::uuid)
                == Some(simplex1_uuid)
                && non_orientable.tds.simplex(simplex2_key).map(Simplex::uuid)
                    == Some(simplex2_uuid)
                && simplex1_facet_index <= 2
                && simplex2_facet_index <= 2
        );
        let non_orientable = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(
            FastKernel::new(),
            build_mobius_strip_tds_2d(),
        );
        assert_matches!(
            non_orientable.is_valid_topology(),
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::NonOrientable { .. }
            })
        );

        // A local reversal violates Level 2 while the intrinsic witness remains available.
        let mut tds = build_two_triangle_disk_tds_2d();
        tds.normalize_coherent_orientation().unwrap();
        let key = tds.simplices().next().unwrap().0;
        tds.simplex_mut(key).unwrap().swap_vertex_slots(0, 1);
        assert!(tds.is_valid().is_err());

        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        let witness = tri.orientation_witness().unwrap();
        assert_eq!(witness.len(), tri.tds.number_of_simplices());
        assert!(witness.iter().any(|(_, reversed)| reversed));
        let (witness_key, reversed) = witness.iter().next().unwrap();
        assert_eq!(witness.is_reversed(witness_key), Some(reversed));
        assert_eq!(
            witness.is_reversed(SimplexKey::from(KeyData::from_ffi(u64::MAX))),
            None
        );

        // Restore the local reversal, then reverse every simplex. Both global
        // orientation choices satisfy the same Level 2 coherence contract.
        tri.tds.simplex_mut(key).unwrap().swap_vertex_slots(0, 1);
        let keys: Vec<_> = tri.tds.simplices().map(|(key, _)| key).collect();
        for key in keys {
            tri.tds.simplex_mut(key).unwrap().swap_vertex_slots(0, 1);
        }
        assert!(tri.tds.is_valid().is_ok());
        assert!(tri.orientation_witness().is_ok());
    }

    #[test]
    fn orientation_witness_detects_three_dimensional_parity_obstruction() {
        let orientable = Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(
            FastKernel::new(),
            build_two_tetrahedra_ball_tds_3d(),
        );
        let witness = orientable.orientation_witness().unwrap();
        assert_eq!(witness.len(), 2);

        let tri = Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(
            FastKernel::new(),
            build_coned_mobius_strip_tds_3d(),
        );

        assert_matches!(
            tri.orientation_witness(),
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::NonOrientable { .. }
            })
        );
    }

    #[test]
    fn periodic_orientation_witness_covers_two_and_three_dimensions() {
        let mut orientable_2d = build_two_triangle_disk_tds_2d();
        let keys: Vec<_> = orientable_2d.simplices().map(|(key, _)| key).collect();
        for key in keys {
            orientable_2d
                .simplex_mut(key)
                .unwrap()
                .set_periodic_vertex_offsets(vec![[0, 0]; 3])
                .unwrap();
        }
        let tri_2d = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(
            FastKernel::new(),
            orientable_2d,
        );
        assert!(tri_2d.orientation_witness().is_ok());

        let mut non_orientable_3d = build_coned_mobius_strip_tds_3d();
        let keys: Vec<_> = non_orientable_3d.simplices().map(|(key, _)| key).collect();
        for key in keys {
            non_orientable_3d
                .simplex_mut(key)
                .unwrap()
                .set_periodic_vertex_offsets(vec![[0, 0, 0]; 4])
                .unwrap();
        }
        let tri_3d = Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(
            FastKernel::new(),
            non_orientable_3d,
        );
        assert_matches!(
            tri_3d.orientation_witness(),
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::NonOrientable { .. }
            })
        );
    }

    #[test]
    fn periodic_three_torus_passes_validation_levels_one_through_four() {
        let tds = build_periodic_three_torus_tds();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds);
        // This test-only fixture is not proof-bearing until orientation is
        // normalized, so install its topology context before crossing Level 4.
        tri.global_topology =
            GlobalTopology::try_toroidal([1.0; 3], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        tri.normalize_and_promote_orientation().unwrap();

        assert!(tri.validate().is_ok(), "Levels 1-3 should pass");
        assert!(
            tri.validate_realization().is_ok(),
            "cumulative Levels 1-4 should pass"
        );
    }

    #[test]
    fn is_valid_pl_manifold_mode_rejects_wedge_at_vertex_in_2d() {
        let (mut tds, v0, ..) = build_wedge_two_s2_complexes_share_vertex_tds();
        repair_neighbor_pointers(&mut tds).unwrap();

        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();

        assert_matches!(
            tri.is_valid_topology(),
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::Disconnected { .. }
            })
        );

        tri.topology_guarantee = TopologyGuarantee::PLManifold;

        match tri.is_valid_topology() {
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::VertexLinkNotManifold { vertex_key, .. },
            }) => assert_eq!(vertex_key, v0),
            Err(InvariantError::Triangulation {
                source:
                    TriangulationValidationError::RidgeLinkNotManifold { .. }
                    | TriangulationValidationError::Disconnected { .. },
            }) => {}
            other => panic!(
                "Expected RidgeLinkNotManifold, VertexLinkNotManifold, or Disconnected, got {other:?}"
            ),
        }
    }

    #[test]
    fn is_valid_pl_manifold_mode_rejects_cone_on_t2_in_3d_even_when_connected() {
        const N: usize = 3;
        const M: usize = 3;

        let mut tds: Tds<(), (), 3> = Tds::empty();
        let mut v: [[VertexKey; M]; N] = [[VertexKey::from(KeyData::from_ffi(0)); M]; N];
        for (i, row) in v.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let i_f = f64::from(u32::try_from(i).unwrap());
                let j_f = f64::from(u32::try_from(j).unwrap());
                *slot = tds
                    .insert_vertex_with_mapping(test_vertex([i_f, j_f, 0.0]))
                    .unwrap();
            }
        }

        let apex = tds
            .insert_vertex_with_mapping(test_vertex([0.5, 0.5, 1.0]))
            .unwrap();

        for i in 0..N {
            for j in 0..M {
                let i1 = (i + 1) % N;
                let j1 = (j + 1) % M;
                let v00 = v[i][j];
                let v10 = v[i1][j];
                let v01 = v[i][j1];
                let v11 = v[i1][j1];

                for tri in [[v00, v10, v01], [v10, v11, v01]] {
                    let _ = tds
                        .insert_simplex_with_mapping(
                            Simplex::try_new_with_data(vec![tri[0], tri[1], tri[2], apex], None)
                                .unwrap(),
                        )
                        .unwrap();
                }
            }
        }

        repair_neighbor_pointers(&mut tds).unwrap();

        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds);
        tri.validate_global_connectedness().unwrap();
        let facet_to_simplices = tri.tds.build_facet_to_simplices_map().unwrap();
        let facet_to_simplices =
            ValidatedFacetDegreeMap::try_from_facet_map(&tri.tds, &facet_to_simplices).unwrap();
        validate_closed_boundary_from_facets(facet_to_simplices, GlobalTopology::Euclidean)
            .unwrap();

        tri.topology_guarantee = TopologyGuarantee::PLManifold;

        match tri.is_valid_topology() {
            Err(InvariantError::Triangulation {
                source:
                    TriangulationValidationError::VertexLinkNotManifold {
                        vertex_key,
                        connected,
                        interior_vertex,
                        ..
                    },
            }) => {
                assert_eq!(vertex_key, apex);
                assert!(connected);
                assert!(interior_vertex);
            }
            other => panic!("Expected VertexLinkNotManifold for cone apex, got {other:?}"),
        }
    }

    #[test]
    fn is_valid_disconnected_detected_before_non_manifold_boundary_ridge() {
        let mut tds: Tds<(), (), 3> = Tds::empty();

        let shared_edge_v0 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 0.0]))
            .unwrap();
        let shared_edge_v1 = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0, 0.0]))
            .unwrap();
        let tet1_v2 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0, 0.0]))
            .unwrap();
        let tet1_v3 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 1.0]))
            .unwrap();
        let tet2_v2 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, -1.0, 0.0]))
            .unwrap();
        let tet2_v3 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, -1.0]))
            .unwrap();

        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(
                    vec![shared_edge_v0, shared_edge_v1, tet1_v2, tet1_v3],
                    None,
                )
                .unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(
                    vec![shared_edge_v0, shared_edge_v1, tet2_v2, tet2_v3],
                    None,
                )
                .unwrap(),
            )
            .unwrap();

        let tri = Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds);

        match tri.is_valid_topology() {
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::Disconnected { simplex_count },
            }) => assert_eq!(simplex_count, 2),
            other => panic!("Expected Disconnected, got {other:?}"),
        }
    }

    #[test]
    fn validate_includes_tds_validation() {
        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let dt = DelaunayTriangulation::builder(&vertices).build().unwrap();
        let tri = dt.as_triangulation();

        assert!(tri.tds.validate().is_ok());
        assert!(tri.validate().is_ok());
    }

    #[test]
    fn is_valid_rejects_bootstrap_phase_with_isolated_vertex() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());
        let vertex = test_vertex([0.0, 0.0, 0.0]);
        let expected_uuid = vertex.uuid();
        let expected_vk = tri.tds.insert_vertex_with_mapping(vertex).unwrap();

        match tri.is_valid_topology() {
            Err(InvariantError::Triangulation {
                source:
                    TriangulationValidationError::IsolatedVertex {
                        vertex_key,
                        vertex_uuid,
                    },
            }) => {
                assert_eq!(vertex_key, expected_vk);
                assert_eq!(vertex_uuid, expected_uuid);
            }
            other => panic!("Expected IsolatedVertex error, got {other:?}"),
        }
    }

    #[test]
    fn is_valid_rejects_isolated_vertex_even_when_simplices_exist() {
        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];

        let tds = build_initial_simplex::<(), (), 3>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds);
        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();

        let _isolated_vk = tri
            .tds
            .insert_vertex_with_mapping(test_vertex([10.0, 10.0, 10.0]))
            .unwrap();

        assert_matches!(
            tri.is_valid_topology(),
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::IsolatedVertex { .. }
            })
        );
    }

    #[test]
    fn is_valid_rejects_disconnected_even_when_euler_matches() {
        let mut tds: Tds<(), (), 1> = Tds::empty();

        let v0 = tds.insert_vertex_with_mapping(test_vertex([0.0])).unwrap();
        let v1 = tds.insert_vertex_with_mapping(test_vertex([1.0])).unwrap();
        let v2 = tds.insert_vertex_with_mapping(test_vertex([2.0])).unwrap();
        let e0 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![v0, v1], None).unwrap())
            .unwrap();
        let e1 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![v1, v2], None).unwrap())
            .unwrap();

        let v3 = tds.insert_vertex_with_mapping(test_vertex([10.0])).unwrap();
        let v4 = tds.insert_vertex_with_mapping(test_vertex([11.0])).unwrap();
        let v5 = tds.insert_vertex_with_mapping(test_vertex([12.0])).unwrap();
        let c0 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![v3, v4], None).unwrap())
            .unwrap();
        let c1 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![v4, v5], None).unwrap())
            .unwrap();
        let c2 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![v5, v3], None).unwrap())
            .unwrap();

        for (simplex_key, neighbor_keys) in [
            (e0, [Some(e1), None]),
            (e1, [None, Some(e0)]),
            (c0, [Some(c1), Some(c2)]),
            (c1, [Some(c2), Some(c0)]),
            (c2, [Some(c0), Some(c1)]),
        ] {
            let simplex = tds.simplex_mut(simplex_key).unwrap();
            let mut neighbors = NeighborBuffer::<Option<SimplexKey>>::new();
            neighbors.extend(neighbor_keys);
            simplex.set_neighbors_from_keys(neighbors).unwrap();
        }

        tds.assign_incident_simplices().unwrap();

        let tri = Triangulation::<FastKernel<f64>, (), (), 1>::new_with_tds(FastKernel::new(), tds);
        let facet_to_simplices = tri.tds.build_facet_to_simplices_map().unwrap();
        let facet_to_simplices =
            ValidatedFacetDegreeMap::try_from_facet_map(&tri.tds, &facet_to_simplices).unwrap();

        let topology = validate_euler_from_facets_with_evidence(
            facet_to_simplices,
            GlobalTopology::Euclidean,
            EulerClassificationEvidence::Unproven,
        )
        .unwrap();
        assert_eq!(topology.classification, TopologyClassification::Unknown);
        assert_eq!(topology.expected, None);
        assert_eq!(topology.chi, 1);

        match tri.is_valid_topology() {
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::Disconnected { simplex_count },
            }) => assert_eq!(simplex_count, 5),
            other => panic!("Expected Disconnected, got {other:?}"),
        }
    }

    #[test]
    fn tds_is_valid_rejects_boundary_facet_has_neighbor() {
        let vertices_simplex_1 = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];

        let mut tds = build_initial_simplex::<(), (), 3>(&vertices_simplex_1).unwrap();
        let first_simplex_key = tds.simplex_keys().next().unwrap();

        let v4 = tds
            .insert_vertex_with_mapping(test_vertex([10.0, 0.0, 0.0]))
            .unwrap();
        let v5 = tds
            .insert_vertex_with_mapping(test_vertex([11.0, 0.0, 0.0]))
            .unwrap();
        let v6 = tds
            .insert_vertex_with_mapping(test_vertex([10.0, 1.0, 0.0]))
            .unwrap();
        let v7 = tds
            .insert_vertex_with_mapping(test_vertex([10.0, 0.0, 1.0]))
            .unwrap();

        let second_simplex_key = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v4, v5, v6, v7], None).unwrap(),
            )
            .unwrap();

        let first_simplex = tds.simplex_mut(first_simplex_key).unwrap();
        let mut neighbors = NeighborBuffer::<Option<SimplexKey>>::new();
        neighbors.resize(4, None);
        neighbors[0] = Some(second_simplex_key);
        first_simplex.set_neighbors_from_keys(neighbors).unwrap();

        match tds.is_valid() {
            Err(TdsError::InvalidNeighbors {
                reason: NeighborValidationError::BoundaryFacetHasNeighbor { neighbor_key, .. },
            }) => assert_eq!(neighbor_key, second_simplex_key),
            other => panic!("Expected InvalidNeighbors, got {other:?}"),
        }
    }

    #[test]
    fn tds_is_valid_rejects_interior_facet_neighbor_mismatch() {
        let mut tds: Tds<(), (), 3> = Tds::empty();

        let v0 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 0.0]))
            .unwrap();
        let v1 = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0, 0.0]))
            .unwrap();
        let v2 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0, 0.0]))
            .unwrap();
        let v3 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 1.0]))
            .unwrap();
        let v4 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 2.0]))
            .unwrap();

        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v3], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v4], None).unwrap(),
            )
            .unwrap();

        assert_matches!(
            tds.is_valid(),
            Err(TdsError::InvalidNeighbors {
                reason: NeighborValidationError::InteriorFacetNeighborMismatch { .. },
            })
        );
    }

    #[test]
    fn is_valid_non_manifold_facet_multiplicity() {
        let mut tds: Tds<(), (), 3> = Tds::empty();

        let v0 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 0.0]))
            .unwrap();
        let v1 = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0, 0.0]))
            .unwrap();
        let v2 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0, 0.0]))
            .unwrap();
        let v3 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 1.0]))
            .unwrap();
        let v4 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 2.0]))
            .unwrap();
        let v5 = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0, 3.0]))
            .unwrap();

        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v3], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v4], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_bypassing_topology_checks_for_test(
                Simplex::try_new_with_data(vec![v0, v1, v2, v5], None).unwrap(),
            )
            .unwrap();

        let tri = Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds);

        match tri.is_valid_topology() {
            Err(InvariantError::Triangulation {
                source: TriangulationValidationError::Disconnected { .. },
            }) => {}
            Err(InvariantError::Triangulation {
                source:
                    TriangulationValidationError::ManifoldFacetMultiplicity { simplex_count, .. },
            }) => assert_eq!(simplex_count, 3),
            other => panic!("Expected Disconnected or ManifoldFacetMultiplicity, got {other:?}"),
        }
    }

    #[test]
    fn validation_report_returns_mapping_failures_only() {
        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let tds = build_initial_simplex::<(), (), 3>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds);

        let uuid = tri.tds.vertices().next().unwrap().1.uuid();
        tri.tds.remove_vertex_uuid_mapping_for_test(&uuid);

        let report = tri.validation_report().unwrap_err();
        assert!(!report.violations.is_empty());
        assert!(report.violations.iter().all(|v| {
            matches!(
                v.kind,
                InvariantKind::VertexMappings | InvariantKind::SimplexMappings
            )
        }));
    }

    #[test]
    fn validation_report_includes_vertex_and_simplex_validity() {
        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let tds = build_initial_simplex::<(), (), 3>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 3>::new_with_tds(FastKernel::new(), tds);

        let invalid_vertex: Vertex<(), 3> = Vertex::with_nil_uuid_for_test(
            Point::try_new([0.25, 0.25, 0.25]).expect("finite point coordinates"),
        );
        let _ = tri.tds.insert_vertex_with_mapping(invalid_vertex).unwrap();

        let simplex_key = tri.tds.simplex_keys().next().unwrap();
        let simplex = tri.tds.simplex_mut(simplex_key).unwrap();
        simplex.ensure_neighbors_buffer_mut().truncate(3);

        let report = tri.validation_report().unwrap_err();
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.kind == InvariantKind::VertexValidity)
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.kind == InvariantKind::SimplexValidity)
        );
    }

    #[test]
    fn validate_after_insertion_required_checks_do_not_run_global_connectedness() {
        let tds = build_disconnected_two_triangles_tds_2d();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        tri.try_set_validation_policy(ValidationPolicy::OnSuspicion)
            .unwrap();
        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();

        assert!(tri.is_valid_topology().is_err());
        tri.validate_after_insertion_with_scope(SuspicionFlags::default(), None)
            .unwrap();
    }

    #[test]
    fn validate_after_insertion_does_not_skip_pseudomanifold_checks() {
        let tds = build_three_triangles_sharing_edge_tds_2d();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        tri.try_set_validation_policy(ValidationPolicy::OnSuspicion)
            .unwrap();
        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();

        match tri.validate_after_insertion_with_scope(SuspicionFlags::default(), None) {
            Err(InvariantError::Triangulation {
                source:
                    TriangulationValidationError::ManifoldFacetMultiplicity { simplex_count, .. },
            }) => assert_eq!(simplex_count, 3),
            other => panic!("Expected ManifoldFacetMultiplicity, got {other:?}"),
        }
    }

    #[test]
    fn scoped_validation_catches_touched_over_shared_facet() {
        let tds = build_three_triangles_sharing_edge_tds_2d();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        let scope: SimplexKeyBuffer = tri.tds.simplex_keys().take(1).collect();

        tri.try_set_validation_policy(ValidationPolicy::OnSuspicion)
            .unwrap();

        match tri.validate_after_insertion_with_scope(SuspicionFlags::default(), Some(&scope)) {
            Err(InvariantError::Triangulation {
                source:
                    TriangulationValidationError::ManifoldFacetMultiplicity { simplex_count, .. },
            }) => assert_eq!(simplex_count, 3),
            other => panic!("Expected ManifoldFacetMultiplicity, got {other:?}"),
        }
    }

    macro_rules! test_always_policy_runs_global_vertex_link_validation {
        ($($dim:expr),+ $(,)?) => {
            pastey::paste! {
                $(
                    #[test]
                    fn [<always_policy_runs_global_vertex_link_validation_ $dim d>]() {
                        let (tds, expected_vertex_key) = build_invalid_vertex_link_tds::<$dim>();
                        let mut tri =
                            Triangulation::<FastKernel<f64>, (), (), $dim>::new_with_tds(FastKernel::new(), tds);
                        let scope: SimplexKeyBuffer = tri.tds.simplex_keys().take(1).collect();
                        assert!(!scope.is_empty());

                        tri.validation_policy = ValidationPolicy::Always;
                        tri.topology_guarantee = TopologyGuarantee::PLManifold;

                        tri.validate_after_insertion_with_scope(
                            SuspicionFlags::default(),
                            Some(&scope),
                        )
                        .expect_err("Always must run a full audit beyond the local scope");

                        match tri.validate_vertex_links() {
                            Err(ManifoldError::VertexLinkNotManifold { vertex_key, .. }) => {
                                assert_eq!(vertex_key, expected_vertex_key);
                            }
                            other => panic!("Expected focused VertexLinkNotManifold, got {other:?}"),
                        }
                    }
                )+
            }
        };
    }

    test_always_policy_runs_global_vertex_link_validation!(2, 3, 4, 5);

    macro_rules! test_insertion_scoped_validation_preserves_full_validity {
        ($($dim:expr),+ $(,)?) => {
            pastey::paste! {
                $(
                    #[test]
                    fn [<insertion_scoped_validation_preserves_full_validity_ $dim d>]() {
                        let vertices = unit_simplex_vertices::<$dim>();
                        let tds =
                            crate::triangulation::construction::build_initial_simplex::<(), (), $dim>(&vertices)
                                .unwrap();
                        let mut tri =
                            Triangulation::<FastKernel<f64>, (), (), $dim>::new_with_tds(FastKernel::new(), tds);

                        tri.try_set_validation_policy(ValidationPolicy::OnSuspicion)
                            .unwrap();

                        let detail = tri
                            .insert_detailed_with_retry_policy(
                                unit_simplex_interior_vertex::<$dim>(),
                                None,
                                None,
                                0,
                                None,
                                None,
                                InsertionTelemetryMode::CountsOnly,
                                false,
                            )
                            .unwrap();

                        assert!(!detail.repair_seed_simplices.is_empty());
                        tri.validate_after_insertion_with_scope(
                            SuspicionFlags::default(),
                            Some(&detail.repair_seed_simplices),
                        )
                        .unwrap();
                        tri.is_valid_topology().unwrap();
                    }
                )+
            }
        };
    }

    test_insertion_scoped_validation_preserves_full_validity!(2, 3, 4, 5);

    #[test]
    fn validation_report_collects_multiple_violations() {
        let (mut tri, _, ck) = build_single_tet();

        let _ = tri
            .tds
            .insert_vertex_with_mapping(test_vertex([5.0, 5.0, 5.0]))
            .unwrap();

        let simplex = tri.tds.simplex_mut(ck).unwrap();
        simplex.ensure_neighbors_buffer_mut().truncate(2);

        let report = tri.validation_report().unwrap_err();
        assert!(
            report.violations.len() >= 2,
            "Expected at least 2 violations, got {}",
            report.violations.len()
        );
    }

    #[test]
    fn validate_connectedness_rejects_empty_new_simplices() {
        let (tri, _, _) = build_single_tet();

        let empty: SimplexKeyBuffer = SimplexKeyBuffer::new();
        let err = tri
            .validate_connectedness(&empty, ReplacementOperation::Insertion)
            .unwrap_err();
        assert_matches!(
            err,
            InsertionError::TopologyValidation {
                source: TdsError::DisconnectedReplacement {
                    operation: ReplacementOperation::Insertion,
                    reason: ReplacementConnectivity::Empty,
                    visited: 0,
                    surviving: 0,
                    total: 1
                }
            }
        );
    }

    #[test]
    fn validate_connectedness_distinguishes_split_and_detached_removal() {
        let tri = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(
            FastKernel::new(),
            build_disconnected_two_triangles_tds_2d(),
        );
        let mut keys: SimplexKeyBuffer = tri.tds.simplices().map(|(key, _)| key).collect();
        for expected in [
            ReplacementConnectivity::Split,
            ReplacementConnectivity::Detached,
        ] {
            let error = tri
                .validate_connectedness(&keys, ReplacementOperation::Removal)
                .unwrap_err();
            assert_matches!(error,InsertionError::TopologyValidation{source:TdsError::DisconnectedReplacement{reason,operation:ReplacementOperation::Removal,visited:1,surviving,total:2}} if reason==expected && surviving==keys.len());
            keys.pop();
        }
    }

    #[test]
    fn validate_connectedness_passes_for_valid_new_simplices() {
        let (tri, _, ck) = build_single_tet();

        let mut new_simplices = SimplexKeyBuffer::new();
        new_simplices.push(ck);
        assert!(
            tri.validate_connectedness(&new_simplices, ReplacementOperation::Insertion)
                .is_ok()
        );
    }

    #[test]
    fn validate_after_insertion_ok_for_valid_simplex() {
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let tri = dt.as_triangulation();
        let suspicion = SuspicionFlags {
            repair_loop_entered: true,
            ..Default::default()
        };

        assert!(
            tri.validate_after_insertion_with_scope(suspicion, None)
                .is_ok()
        );
    }

    #[test]
    fn validate_after_insertion_rejects_local_degenerate_simplex_realization() {
        let (tri, ck) = build_degenerate_tet();
        let mut scope = SimplexKeyBuffer::new();
        scope.push(ck);

        let err = tri
            .validate_after_insertion_with_scope(SuspicionFlags::default(), Some(&scope))
            .unwrap_err();

        assert_matches!(
            err,
            InvariantError::Realization { source:
                TriangulationRealizationValidationError::DegenerateSimplex {
                    simplex_key,
                    dimension: 3,
                    ..
                }
             } if simplex_key == ck
        );
    }

    #[test]
    fn validate_after_insertion_full_validation_rejects_local_degenerate_simplex_realization() {
        let (mut tri, ck) = build_degenerate_tet();
        tri.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();
        let mut scope = SimplexKeyBuffer::new();
        scope.push(ck);

        let err = tri
            .validate_after_insertion_with_scope(SuspicionFlags::default(), Some(&scope))
            .unwrap_err();

        assert_matches!(
            err,
            InvariantError::Realization { source:
                TriangulationRealizationValidationError::DegenerateSimplex {
                    simplex_key,
                    dimension: 3,
                    ..
                }
             } if simplex_key == ck
        );
    }

    #[test]
    fn validate_after_insertion_full_validation_rejects_global_realization_intersection() {
        let (tds, scope) = build_topologically_valid_self_overlapping_tds_2d();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        tri.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();

        tri.is_valid_topology()
            .expect("fixture should isolate a Level 4 realization failure");

        let err = tri
            .validate_after_insertion_with_scope(SuspicionFlags::default(), Some(&scope[..1]))
            .unwrap_err();

        assert_matches!(
            err,
            InvariantError::Realization {
                source:
                    TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace { .. }
            }
        );
    }

    #[test]
    fn validate_after_insertion_full_validation_checks_empty_local_realization_scope() {
        let (tds, _) = build_topologically_valid_self_overlapping_tds_2d();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        tri.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();

        tri.is_valid_topology()
            .expect("fixture should isolate a Level 4 realization failure");
        let expected_realization_error = tri
            .is_valid_realization()
            .expect_err("fixture should fail whole-triangulation Level 4 validation");

        let empty_scope = SimplexKeyBuffer::new();
        let err = tri
            .validate_after_insertion_with_scope(SuspicionFlags::default(), Some(&empty_scope))
            .unwrap_err();

        assert_eq!(
            err,
            InvariantError::Realization {
                source: expected_realization_error
            }
        );
    }

    #[test]
    fn validate_after_insertion_full_validation_checks_large_raw_realization_scope() {
        let (tds, scope) = build_topologically_valid_self_overlapping_tds_2d();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        tri.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();

        tri.is_valid_topology()
            .expect("fixture should isolate a Level 4 realization failure");

        let mut large_scope = SimplexKeyBuffer::new();
        for _ in 0..9 {
            large_scope.push(scope[0]);
        }

        let err = tri
            .validate_after_insertion_with_scope(SuspicionFlags::default(), Some(&large_scope))
            .unwrap_err();

        assert_matches!(
            err,
            InvariantError::Realization {
                source:
                    TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace { .. }
            }
        );
    }

    #[test]
    fn explicit_vertex_link_validation_accepts_empty_pseudomanifold() {
        let mut tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());
        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();

        assert!(tri.validate_vertex_links().is_ok());
    }

    #[test]
    fn explicit_vertex_link_validation_accepts_empty_pl_manifold() {
        let tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        assert!(tri.validate_vertex_links().is_ok());
    }

    #[test]
    fn pl_manifold_insertion_without_repair_preserves_delaunay_owner_or_rolls_back() {
        let bounds = CoordinateRange::try_new(-100.0_f64, 100.0).unwrap();
        let points = generate_random_points_in_range_seeded::<3>(25, bounds, 123)
            .expect("validated range should generate finite points");
        let mut points = points.into_iter();

        let mut builder: DelaunayIncrementalBuilder<_, (), (), 3> =
            DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);
        builder
            .try_set_validation_policy(ValidationPolicy::ExplicitOnly)
            .unwrap();
        for point in points.by_ref().take(4) {
            builder
                .insert_vertex(Vertex::from_validated_point(point, None))
                .expect("the initial maximal simplex should publish");
        }

        let mut dt = builder.finish().expect("the bootstrap should be complete");
        dt.insertion_state.delaunay_repair_policy = DelaunayRepairPolicy::Never;

        for (i, point) in points.enumerate() {
            let vertex = Vertex::from_validated_point(point, None);
            let vertex_count_before = dt.number_of_vertices();
            let simplex_count_before = dt.number_of_simplices();
            let result = dt.insert_best_effort_with_statistics(vertex);
            let (outcome, stats) = match result {
                Ok(result) => result,
                Err(InsertionError::DelaunayValidationFailed { .. }) => {
                    assert_eq!(dt.number_of_vertices(), vertex_count_before);
                    assert_eq!(dt.number_of_simplices(), simplex_count_before);
                    dt.is_valid_delaunay()
                        .expect("rejected insertion must restore the Level 5 owner");
                    continue;
                }
                Err(error) => panic!("Non-retryable insertion error at i={i}: {error:?}"),
            };

            if dt.number_of_simplices() > 0
                && let Err(err) = dt.as_triangulation().validate_realization()
            {
                panic!(
                    "Realization invalid after insertion i={i} (outcome={outcome:?}, attempts={}, used_perturbation={}): {err}",
                    stats.attempts,
                    stats.used_perturbation()
                );
            }
            dt.is_valid_delaunay()
                .unwrap_or_else(|err| panic!("Level 5 invalid after insertion i={i}: {err}"));
        }
    }

    #[test]
    fn required_topology_validation_records_telemetry() {
        let vertices = vec![
            test_vertex([0.0, 0.0]),
            test_vertex([1.0, 0.0]),
            test_vertex([0.0, 1.0]),
        ];

        for guarantee in [
            TopologyGuarantee::Pseudomanifold,
            TopologyGuarantee::PLManifold,
        ] {
            let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
            let mut tri =
                Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
            tri.try_set_validation_policy(ValidationPolicy::OnSuspicion)
                .unwrap();
            tri.try_set_topology_guarantee(guarantee).unwrap();

            let hint = tri.simplices().next().map(|(simplex_key, _)| simplex_key);
            let detail = tri
                .insert_detailed_with_retry_policy(
                    test_vertex([0.25, 0.25]),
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
            assert!(
                detail.telemetry.topology_validation_calls > 0,
                "{guarantee:?} insertion should record required topology validation"
            );
            assert_eq!(
                detail.telemetry.topology_validation_nanos, 0,
                "default detailed insertion should not start validation timers"
            );
        }
    }
}

#[cfg(test)]
mod summary_tests {
    use super::*;
    use slotmap::KeyData;
    use std::iter;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive mapping keeps each validation error adjacent to its expected stable kind"
    )]
    fn triangulation_validation_error_kind_from_error_preserves_all_variants() {
        let vertex_key = VertexKey::from(KeyData::from_ffi(3));
        let cases = [
            (
                TriangulationValidationError::ManifoldFacetMultiplicity {
                    facet_key: 0xabc,
                    simplex_count: 3,
                },
                TriangulationValidationErrorKind::ManifoldFacetMultiplicity,
            ),
            (
                TriangulationValidationError::BoundaryRidgeMultiplicity {
                    ridge_key: 0xdef,
                    boundary_facet_count: 3,
                },
                TriangulationValidationErrorKind::BoundaryRidgeMultiplicity,
            ),
            (
                TriangulationValidationError::BoundaryFacetInClosedTopology {
                    topology: TopologyKind::Spherical,
                    facet_key: 0x111,
                    simplex_key: SimplexKey::from(KeyData::from_ffi(5)),
                    simplex_uuid: Uuid::new_v4(),
                    facet_index: 1,
                },
                TriangulationValidationErrorKind::BoundaryFacetInClosedTopology,
            ),
            (
                TriangulationValidationError::PeriodicIdentificationInNonPeriodicTopology {
                    topology: TopologyKind::Euclidean,
                    facet_key: 0x222,
                    simplex_key: SimplexKey::from(KeyData::from_ffi(6)),
                    simplex_uuid: Uuid::new_v4(),
                    facet_index: 2,
                },
                TriangulationValidationErrorKind::PeriodicIdentificationInNonPeriodicTopology,
            ),
            (
                TriangulationValidationError::RidgeNotFound {
                    ridge_vertices: iter::once(vertex_key).collect(),
                },
                TriangulationValidationErrorKind::RidgeNotFound,
            ),
            (
                TriangulationValidationError::RidgeLinkNotManifold {
                    ridge_key: 0x123,
                    link_vertex_count: 4,
                    link_edge_count: 2,
                    max_degree: 3,
                    degree_one_vertices: 1,
                    connected: false,
                },
                TriangulationValidationErrorKind::RidgeLinkNotManifold,
            ),
            (
                TriangulationValidationError::VertexLinkNotManifold {
                    vertex_key,
                    link_vertex_count: 4,
                    link_simplex_count: 2,
                    boundary_facet_count: 1,
                    max_degree: 3,
                    connected: false,
                    interior_vertex: true,
                },
                TriangulationValidationErrorKind::VertexLinkNotManifold,
            ),
            (
                TriangulationValidationError::HighDimensionalVertexLinkUnproven {
                    vertex_key,
                    dimension: 3,
                },
                TriangulationValidationErrorKind::HighDimensionalVertexLinkUnproven,
            ),
            (
                TriangulationValidationError::EulerCharacteristicMismatch {
                    computed: 0,
                    expected: 1,
                    classification: TopologyClassification::Ball(3),
                },
                TriangulationValidationErrorKind::EulerCharacteristicMismatch,
            ),
            (
                TriangulationValidationError::EulerCharacteristicOutOfRange {
                    value: Box::new(isize::MAX as i128 + 1),
                },
                TriangulationValidationErrorKind::EulerCharacteristicOutOfRange,
            ),
            (
                TriangulationValidationError::IsolatedVertex {
                    vertex_key,
                    vertex_uuid: Uuid::new_v4(),
                },
                TriangulationValidationErrorKind::IsolatedVertex,
            ),
            (
                TriangulationValidationError::Disconnected { simplex_count: 2 },
                TriangulationValidationErrorKind::Disconnected,
            ),
            (
                TriangulationValidationError::OrientationPromotionNonConvergence {
                    residual_count: 1,
                    sampled: vec![SimplexKey::from(KeyData::from_ffi(4))],
                },
                TriangulationValidationErrorKind::OrientationPromotionNonConvergence,
            ),
        ];

        for (source, expected) in cases {
            assert_eq!(TriangulationValidationErrorKind::from(&source), expected);
        }
    }

    #[test]
    fn triangulation_validation_error_kind_preserves_non_orientable() {
        let source = TriangulationValidationError::NonOrientable {
            simplex1_key: SimplexKey::from(KeyData::from_ffi(7)),
            simplex1_uuid: Uuid::from_u128(7),
            simplex1_facet_index: 1,
            simplex2_key: SimplexKey::from(KeyData::from_ffi(8)),
            simplex2_uuid: Uuid::from_u128(8),
            simplex2_facet_index: 2,
        };

        assert_eq!(
            TriangulationValidationErrorKind::from(&source),
            TriangulationValidationErrorKind::NonOrientable
        );
    }
}
