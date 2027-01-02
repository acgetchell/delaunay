//! Shared low-level primitives and failure types for vertex insertion.
//!
//! This module provides the cavity topology operations used by
//! `triangulation::insertion`, plus the typed failures shared by construction,
//! insertion, repair, and validation. It does not own the public incremental
//! construction workflow; that belongs to `delaunay::incremental_builder`.
//!
//! Cavity-based insertion follows CGAL's approach:
//! 1. Locate the simplex containing the new point (facet walking)
//! 2. Find conflict region (DFS with in_sphere tests)
//! 3. Extract cavity boundary facets
//! 4. Remove conflict simplices
//! 5. Fill cavity (create new simplices connecting boundary to new vertex)
//! 6. Wire neighbors locally (no global assign_neighbors call)
//!
//! ## Hull Extension and Visibility
//!
//! When inserting a vertex outside the current convex hull, the algorithm finds
//! *visible* boundary facets using orientation tests:
//! - A facet is visible exactly when the new point and the opposite vertex
//!   have opposite, nonzero, unperturbed orientation signs. This includes
//!   exterior points arbitrarily close to the supporting hyperplane.
//! - Symbolic tie-breaking cannot establish physical volume. A zero sign for
//!   either point excludes the facet from coning.
//! - In 2D, an exactly collinear point on a boundary edge splits the edge.
//!   A point beyond an endpoint can see other edges.

#![forbid(unsafe_code)]

use crate::core::algorithms::flips::DelaunayRepairError;
use crate::core::algorithms::locate::{
    ConflictError, LocateError, LocateResult, extract_cavity_boundary, find_conflict_region,
};
use crate::core::collections::spatial_hash_grid::HashGridIndexError;
use crate::core::collections::{
    CavityBoundaryBuffer, FastHashMap, FastHashSet, FastHasher, MAX_PRACTICAL_DIMENSION_SIZE,
    SimplexKeyBuffer, SmallBuffer, VertexKeyBuffer,
};
use crate::core::facet::{FacetError, FacetHandle};
use crate::core::simplex::{Simplex, SimplexValidationError};
use crate::core::tds::{
    EntityKind, GeometricError, NeighborValidationError, PeriodicQuotientFacetKeyDerivationFailure,
    ReplacementConnectivity, ReplacementOperation, SimplexKey, Tds, TdsConstructionError, TdsError,
    TdsErrorKind, UuidMappingError, VertexIncidenceIndexError, VertexKey,
};
use crate::core::util::facet_keys::simplex_face_key;
use crate::core::vertex::VertexValidationError;
#[cfg(debug_assertions)]
use crate::diagnostics::{RIDGE_SAMPLE_LIMIT, deferred_debug};
use crate::geometry::kernel::RobustKernel;
use crate::geometry::point::Point;
use crate::geometry::predicates::{Orientation, simplex_orientation};
use crate::geometry::quality::QualityError;
use crate::geometry::traits::coordinate::{
    CoordinateConversionError, CoordinateConversionValue, CoordinateValidationError,
    CoordinateValues, InvalidCoordinateValue,
};
use crate::triangulation::construction::{
    FinalTopologyValidationContext, TriangulationConstructionError,
};
use crate::triangulation::realization::TriangulationRealizationValidationError;
use crate::triangulation::validation::{
    TriangulationValidationError, TriangulationValidationErrorKind,
};
use crate::validation::{DelaunayTriangulationValidationError, DelaunayValidationErrorKind};
use crate::validation_report::InvariantError;

#[cfg(debug_assertions)]
use tracing::Level;
use uuid::Uuid;

use std::fmt;
use std::hash::{Hash, Hasher};
use std::iter::repeat_n;

/// Reason for hull extension failure.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::insertion::HullExtensionReason;
///
/// let reason = HullExtensionReason::NoVisibleFacets;
/// std::assert_matches!(reason, HullExtensionReason::NoVisibleFacets);
/// ```
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum HullExtensionReason {
    /// No visible boundary facets (coplanar with hull surface).
    #[error(
        "No visible boundary facets found for exterior vertex (may be coplanar with hull surface)"
    )]
    NoVisibleFacets,
    /// Boundary-edge split matched the wrong number of facets.
    #[error("2D boundary edge split expected {expected} facets, got {actual}")]
    BoundaryEdgeSplitFacetCount {
        /// Expected split-facet count.
        expected: usize,
        /// Actual split-facet count.
        actual: usize,
    },
    /// Boundary-edge split matched more than one candidate facet.
    #[error("2D boundary edge split matched multiple facets: first={first:?}, second={second:?}")]
    MultipleBoundaryEdgeSplitFacets {
        /// First matching boundary facet.
        first: FacetHandle,
        /// Second matching boundary facet.
        second: FacetHandle,
    },
    /// Visible facets form a disconnected or non-manifold patch.
    #[error(
        "visible patch is disconnected or non-manifold: boundary_ridges={boundary_ridges}, ridge_fans={ridge_fans}, components={components}, boundary_components={boundary_components}, boundary_subface_nonmanifold={boundary_subface_nonmanifold}"
    )]
    DisconnectedVisiblePatch {
        /// Count of boundary ridges in the visible patch.
        boundary_ridges: usize,
        /// Count of ridges shared by more than two visible facets.
        ridge_fans: usize,
        /// Connected components in the visible-facet graph.
        components: usize,
        /// Connected components in the boundary-subface graph.
        boundary_components: usize,
        /// Count of boundary subfaces with non-manifold incidence.
        boundary_subface_nonmanifold: usize,
    },
    /// Geometric predicate (orientation / in-sphere) failed.
    ///
    /// Preserves the structured [`CoordinateConversionError`] from the kernel or
    /// robust-predicate evaluation rather than collapsing it into a string.
    #[error("Geometric predicate failed: {source}")]
    PredicateFailed {
        /// Typed coordinate-conversion source error.
        #[source]
        source: CoordinateConversionError,
    },
    /// Lower-layer TDS error encountered during hull extension.
    ///
    /// Preserves the structured [`TdsError`] (e.g. from boundary-facet retrieval)
    /// rather than collapsing it into a string.
    #[error("TDS error: {source}")]
    Tds {
        /// Typed TDS source error.
        #[source]
        source: TdsError,
    },
}

impl HullExtensionReason {
    /// Perturbation can resolve a geometric obstruction to extending the hull.
    const fn is_retryable(&self) -> bool {
        match self {
            Self::NoVisibleFacets
            | Self::BoundaryEdgeSplitFacetCount { .. }
            | Self::MultipleBoundaryEdgeSplitFacets { .. }
            | Self::DisconnectedVisiblePatch { .. } => true,
            Self::PredicateFailed { .. } | Self::Tds { .. } => false,
        }
    }
}

/// Fixed context for a Level 3 topology validation failure during insertion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InsertionTopologyValidationContext {
    /// Conversion from a generic invariant error back into an insertion error.
    InvariantConversion,
    /// Validation after a point insertion.
    PostInsertion,
    /// Validation while repairing local topology.
    LocalRepair,
    /// Validation of a structural topology repair path.
    StructuralRepair,
    /// Validation while repairing stale incident-simplex pointers.
    StaleIncidentSimplexRepair,
    /// Positive-orientation promotion failed its bounded convergence check.
    PositiveOrientationPromotion,
    /// Ridge-link validation after Delaunay repair.
    DelaunayRepair,
}

impl fmt::Display for InsertionTopologyValidationContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvariantConversion => f.write_str("topology validation failed"),
            Self::PostInsertion => f.write_str("post-insertion topology validation failed"),
            Self::LocalRepair => f.write_str("local topology validation failed"),
            Self::StructuralRepair => f.write_str("structural topology validation failed"),
            Self::StaleIncidentSimplexRepair => {
                f.write_str("truly isolated vertex detected during stale incident-simplex repair")
            }
            Self::PositiveOrientationPromotion => {
                f.write_str("positive-orientation promotion failed to converge")
            }
            Self::DelaunayRepair => f.write_str("topology invalid after Delaunay repair"),
        }
    }
}

/// Typed [`TdsError`] diagnostic used inside insertion-stage errors.
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum TdsValidationFailure {
    /// The flip trial retained a simplex marked for removal.
    #[error("Flip trial still contains removed simplex {simplex_key:?}")]
    RemovedSimplexStillPresent {
        /// Key that should have been removed.
        simplex_key: SimplexKey,
    },
    /// A local flip trial encounters a repeated canonical vertex key.
    #[error("Flip trial simplex {simplex_key:?} repeats vertex {vertex_key:?}")]
    RepeatedSimplexVertex {
        /// Affected simplex.
        simplex_key: SimplexKey,
        /// Repeated vertex.
        vertex_key: VertexKey,
    },
    /// A lifted facet identity cannot fit the periodic signature encoding.
    #[error("periodic facet key failed for simplex {simplex_uuid}, facet {facet_index}: {source}")]
    PeriodicFacetKey {
        /// Stable identity of the source simplex.
        simplex_uuid: Uuid,
        /// Facet slot on that simplex.
        facet_index: usize,
        /// Structured derivation failure.
        #[source]
        source: PeriodicQuotientFacetKeyDerivationFailure,
    },
    /// The triangulation contains an invalid vertex.
    #[error("invalid vertex {vertex_id}: {source}")]
    InvalidVertex {
        /// UUID of the invalid vertex.
        vertex_id: Uuid,
        /// Underlying vertex validation error.
        #[source]
        source: VertexValidationError,
    },

    /// The triangulation contains an invalid simplex.
    #[error("invalid simplex {simplex_id}: {source}")]
    InvalidSimplex {
        /// UUID of the invalid simplex.
        simplex_id: Uuid,
        /// Underlying simplex validation error.
        #[source]
        source: SimplexValidationError,
    },

    /// Neighbor relationships are invalid.
    #[error("invalid neighbor relationships: {reason}")]
    InvalidNeighbors {
        /// Neighbor validation failure detail.
        #[source]
        reason: NeighborValidationError,
    },

    /// Coherent orientation was violated between adjacent simplices.
    #[error(
        "orientation invariant violated between simplices {simplex1_uuid} and {simplex2_uuid} \
         (facet indices {simplex1_facet_index}/{simplex2_facet_index}, vertex orderings \
         {facet_vertex_orderings:?}, observed odd permutation \
         {observed_odd_permutation}, expected {expected_odd_permutation})"
    )]
    OrientationViolation {
        /// Key of the first simplex.
        simplex1_key: SimplexKey,
        /// UUID of the first simplex.
        simplex1_uuid: Uuid,
        /// Key of the second simplex.
        simplex2_key: SimplexKey,
        /// UUID of the second simplex.
        simplex2_uuid: Uuid,
        /// Facet index in the first simplex.
        simplex1_facet_index: usize,
        /// Facet index in the second simplex.
        simplex2_facet_index: usize,
        /// Vertex-key orderings for the first and second facets, respectively.
        ///
        /// Boxed together to keep nested insertion/construction errors compact.
        facet_vertex_orderings: Box<[Vec<VertexKey>; 2]>,
        /// Observed permutation parity.
        observed_odd_permutation: bool,
        /// Expected permutation parity.
        expected_odd_permutation: bool,
    },

    /// Duplicate simplices were detected.
    #[error("duplicate simplices detected: {message}")]
    DuplicateSimplices {
        /// UUID pairs ordered as existing simplex, then duplicate or rejected candidate.
        simplex_pairs: Vec<[Uuid; 2]>,
        /// Supplemental diagnostic detail, not a machine-readable contract.
        message: String,
    },

    /// Explicit input contained duplicate maximal simplices.
    #[error(
        "duplicate explicit simplices at input indices {existing_simplex_index} and {duplicate_simplex_index} with input vertex indices {vertex_indices:?}"
    )]
    #[non_exhaustive]
    DuplicateExplicitSimplices {
        /// Index of the first simplex specification with this canonical vertex set.
        existing_simplex_index: usize,
        /// Index of the duplicate simplex specification.
        duplicate_simplex_index: usize,
        /// Canonical sorted input vertex-index identity shared by both simplex specifications.
        vertex_indices: Vec<usize>,
    },

    /// A simplex insertion or validation pass found a facet incident to too many simplices.
    ///
    /// During insertion preflight, the `candidate_*` fields identify the simplex that
    /// would exceed the PL-manifold facet multiplicity. During post-hoc
    /// validation, they identify one offending incident simplex from the over-shared
    /// facet.
    #[error(
        "facet {facet_key} exceeds incident-simplex limit: observed {attempted_incident_count} incident simplices, max {max_incident_count}; candidate/offending simplex {candidate_simplex_uuid} facet {candidate_facet_index}; other incident simplices {existing_incident_count}"
    )]
    FacetSharingViolation {
        /// Canonical key of the over-shared facet.
        facet_key: u64,
        /// Number of other/pre-existing simplices already incident to the facet.
        existing_incident_count: usize,
        /// Number of incident simplices observed, or that would exist after candidate insertion.
        attempted_incident_count: usize,
        /// Maximum allowed number of incident simplices for a PL-manifold facet.
        max_incident_count: usize,
        /// UUID of the candidate or offending simplex.
        candidate_simplex_uuid: Uuid,
        /// Facet index on the candidate or offending simplex.
        candidate_facet_index: usize,
    },

    /// Explicit input contained a facet incident to too many maximal simplices.
    #[error(
        "explicit facet {facet_key} with input vertex indices {facet_vertex_indices:?} exceeds incident-simplex limit: input simplex {candidate_simplex_index} would make {attempted_incident_count} incident simplices, max {max_incident_count}; candidate facet {candidate_facet_index}; existing incident simplices {existing_incident_count}"
    )]
    #[non_exhaustive]
    ExplicitFacetSharingViolation {
        /// Canonical key of the over-shared facet.
        facet_key: u64,
        /// Canonical sorted input vertex indices defining the over-shared facet.
        facet_vertex_indices: Vec<usize>,
        /// Number of pre-existing explicit simplices already incident to the facet.
        existing_incident_count: usize,
        /// Number of incident simplices that would exist after the candidate input simplex.
        attempted_incident_count: usize,
        /// Maximum allowed number of incident simplices for a PL-manifold facet.
        max_incident_count: usize,
        /// Input index of the simplex that would exceed facet multiplicity.
        candidate_simplex_index: usize,
        /// Facet index on the candidate input simplex.
        candidate_facet_index: usize,
    },

    /// Simplex creation failed inside TDS validation.
    #[error("failed to create simplex: {message}")]
    FailedToCreateSimplex {
        /// Simplex creation failure detail.
        message: String,
    },

    /// Simplices were not neighbors as expected.
    #[error("simplices {simplex1} and {simplex2} are not neighbors")]
    NotNeighbors {
        /// First simplex UUID.
        simplex1: Uuid,
        /// Second simplex UUID.
        simplex2: Uuid,
    },

    /// Entity mapping became inconsistent.
    #[error("UUID mapping inconsistency: {source}")]
    MappingInconsistency {
        /// Index count or UUID lookup that disagrees with storage.
        #[source]
        source: UuidMappingError,
    },

    /// Vertex-key retrieval failed for a simplex.
    #[error("failed to retrieve vertex keys for simplex {simplex_id}: {message}")]
    VertexKeyRetrievalFailed {
        /// Simplex UUID.
        simplex_id: Uuid,
        /// Retrieval failure detail.
        message: String,
    },

    /// A simplex key was missing from storage.
    #[error("simplex key {simplex_key:?} not found: {context}")]
    SimplexNotFound {
        /// Missing simplex key.
        simplex_key: SimplexKey,
        /// Lookup context.
        context: String,
    },

    /// A referenced vertex was missing from a particular simplex.
    #[error("vertex {vertex_key:?} missing from simplex {simplex_key:?} during {context}")]
    MissingSimplexVertex {
        /// Missing vertex.
        vertex_key: VertexKey,
        /// Referencing simplex.
        simplex_key: SimplexKey,
        /// Operation requiring the vertex.
        context: &'static str,
    },

    /// A vertex key was missing from storage.
    #[error("vertex key {vertex_key:?} not found: {context}")]
    VertexNotFound {
        /// Missing vertex key.
        vertex_key: VertexKey,
        /// Lookup context.
        context: String,
    },

    /// A dimensional invariant was violated.
    #[error("dimension mismatch: expected {expected}, got {actual}: {context}")]
    DimensionMismatch {
        /// Expected count.
        expected: usize,
        /// Observed count.
        actual: usize,
        /// Validation context.
        context: String,
    },

    /// Construction completion was requested before a full-dimensional simplex existed.
    #[error(
        "cannot complete {dimension}D TDS construction with {vertex_count} vertices and {simplex_count} simplices"
    )]
    IncompleteConstruction {
        /// Compile-time ambient dimension of the TDS.
        dimension: usize,
        /// Number of vertices currently stored.
        vertex_count: usize,
        /// Number of maximal simplices currently stored.
        simplex_count: usize,
    },

    /// An index exceeded the valid range.
    #[error("index out of bounds: index {index}, bound {bound}: {context}")]
    IndexOutOfBounds {
        /// Invalid index.
        index: usize,
        /// Exclusive upper bound.
        bound: usize,
        /// Access context.
        context: String,
    },

    /// The maintained vertex-to-simplices index is inconsistent.
    #[error("Invalid vertex-to-simplices index: {source}")]
    InvalidIncidenceIndex {
        /// The exact index invariant and affected keys or counts.
        #[source]
        source: VertexIncidenceIndexError,
    },
    /// A vertex points to an existing simplex that omits it.
    #[error(
        "Vertex {vertex_key:?} points to incident simplex {simplex_key:?}, which does not contain that vertex"
    )]
    IncidentSimplexMismatch {
        /// Vertex holding the invalid hint.
        vertex_key: VertexKey,
        /// Stored incident simplex.
        simplex_key: SimplexKey,
    },
    /// Vertex removal finished with the removed vertex still in storage.
    #[error("Removed vertex {vertex_key:?} still exists after vertex-removal finalization")]
    RemovedVertexStillPresent {
        /// Vertex that should have been removed.
        vertex_key: VertexKey,
    },
    /// A simplex visited during orientation propagation lacks a flip assignment.
    #[error("Missing orientation assignment for simplex {simplex_key:?}")]
    MissingOrientationAssignment {
        /// Simplex reached without an assignment.
        simplex_key: SimplexKey,
    },
    /// Canonical vertex incidence still references a simplex removed by a mutation.
    #[error(
        "vertex-to-simplices index still lists removed simplex {simplex_key:?} for vertex {vertex_key:?}"
    )]
    RemovedSimplexStillIncident {
        /// Vertex whose canonical incidence retained the removed simplex.
        vertex_key: VertexKey,
        /// Removed simplex still present in the vertex incidence set.
        simplex_key: SimplexKey,
    },

    /// Canonical vertex incidence disagrees with simplex vertex membership.
    #[error(
        "vertex-to-simplices index lists simplex {simplex_key:?} for vertex {vertex_key:?}, but the simplex does not contain the vertex"
    )]
    VertexIncidenceMismatch {
        /// Vertex listed in the canonical incidence relation.
        vertex_key: VertexKey,
        /// Simplex listed for the vertex but missing that vertex in storage.
        simplex_key: SimplexKey,
    },

    /// Canonical vertex incidence has an unexpected number of entries.
    #[error("vertex-to-simplices index has {actual} simplex incidences, expected {expected}")]
    VertexIncidenceCountMismatch {
        /// Observed incidence count.
        actual: usize,
        /// Count implied by simplex vertex membership.
        expected: usize,
    },

    /// Coherent-orientation constraints contradict one another.
    #[error(
        "contradictory orientation constraints between simplices {simplex1_uuid} and {simplex2_uuid}"
    )]
    ContradictoryOrientationConstraints {
        /// UUID of the first simplex in the contradictory constraint.
        simplex1_uuid: Uuid,
        /// UUID of the second simplex in the contradictory constraint.
        simplex2_uuid: Uuid,
    },

    /// The edited simplex patch did not reconnect.
    #[error(
        "{operation:?} replacement is disconnected ({reason:?}), visited {visited} of {surviving} surviving simplices, {total} total"
    )]
    DisconnectedReplacement {
        /// Operation that generated this patch.
        operation: ReplacementOperation,
        /// Failed connectivity condition.
        reason: ReplacementConnectivity,
        /// Number reached from one surviving simplex.
        visited: usize,
        /// Number of live replacement simplices.
        surviving: usize,
        /// Total live simplex count.
        total: usize,
    },

    /// Internal TDS consistency failed.
    #[error("internal data structure inconsistency: {message}")]
    InconsistentDataStructure {
        /// Inconsistency detail.
        message: String,
    },

    /// Geometric orientation or predicate validation failed.
    #[error("geometric validation failed: {source}")]
    Geometric {
        /// Underlying geometric validation error.
        #[source]
        source: GeometricError,
    },

    /// Facet validation failed.
    #[error("facet validation failed: {source}")]
    Facet {
        /// Structured facet failure.
        #[source]
        source: FacetError,
    },

    /// A simplex contains duplicate coordinates.
    #[error(
        "duplicate coordinates in simplex {simplex_id}: vertices {vertex_uuids:?} (keys {vertex_keys:?}) have identical coordinates {coordinates}"
    )]
    DuplicateCoordinatesInSimplex {
        /// UUID of the simplex containing duplicates.
        simplex_id: Uuid,
        /// Keys of the two distinct vertices with identical coordinates.
        vertex_keys: [VertexKey; 2],
        /// UUIDs corresponding to the two vertex keys, in the same order.
        vertex_uuids: [Uuid; 2],
        /// Shared coordinate tuple, preserved without display-string parsing.
        coordinates: CoordinateValues,
    },
}

impl From<TdsError> for TdsValidationFailure {
    #[expect(
        clippy::too_many_lines,
        reason = "structured error mapping is intentionally exhaustive; simplex naming pushes it slightly over the lint limit"
    )]
    fn from(source: TdsError) -> Self {
        match source {
            TdsError::PeriodicFacetKey {
                simplex_uuid,
                facet_index,
                source,
            } => Self::PeriodicFacetKey {
                simplex_uuid,
                facet_index,
                source,
            },
            TdsError::InvalidVertex { vertex_id, source } => {
                Self::InvalidVertex { vertex_id, source }
            }
            TdsError::InvalidSimplex { simplex_id, source } => {
                Self::InvalidSimplex { simplex_id, source }
            }
            TdsError::InvalidNeighbors { reason } => Self::InvalidNeighbors { reason },
            TdsError::OrientationViolation {
                simplex1_key,
                simplex1_uuid,
                simplex2_key,
                simplex2_uuid,
                simplex1_facet_index,
                simplex2_facet_index,
                facet_vertices,
                simplex2_facet_vertices,
                observed_odd_permutation,
                expected_odd_permutation,
            } => Self::OrientationViolation {
                simplex1_key,
                simplex1_uuid,
                simplex2_key,
                simplex2_uuid,
                simplex1_facet_index,
                simplex2_facet_index,
                facet_vertex_orderings: Box::new([facet_vertices, simplex2_facet_vertices]),
                observed_odd_permutation,
                expected_odd_permutation,
            },
            TdsError::DuplicateSimplices {
                simplex_pairs,
                message,
            } => Self::DuplicateSimplices {
                simplex_pairs,
                message,
            },
            TdsError::DuplicateExplicitSimplices {
                existing_simplex_index,
                duplicate_simplex_index,
                vertex_indices,
            } => Self::DuplicateExplicitSimplices {
                existing_simplex_index,
                duplicate_simplex_index,
                vertex_indices,
            },
            TdsError::FacetSharingViolation {
                facet_key,
                existing_incident_count,
                attempted_incident_count,
                max_incident_count,
                candidate_simplex_uuid,
                candidate_facet_index,
            } => Self::FacetSharingViolation {
                facet_key,
                existing_incident_count,
                attempted_incident_count,
                max_incident_count,
                candidate_simplex_uuid,
                candidate_facet_index,
            },
            TdsError::ExplicitFacetSharingViolation {
                facet_key,
                facet_vertex_indices,
                existing_incident_count,
                attempted_incident_count,
                max_incident_count,
                candidate_simplex_index,
                candidate_facet_index,
            } => Self::ExplicitFacetSharingViolation {
                facet_key,
                facet_vertex_indices,
                existing_incident_count,
                attempted_incident_count,
                max_incident_count,
                candidate_simplex_index,
                candidate_facet_index,
            },
            TdsError::FailedToCreateSimplex { message } => Self::FailedToCreateSimplex { message },
            TdsError::NotNeighbors { simplex1, simplex2 } => {
                Self::NotNeighbors { simplex1, simplex2 }
            }
            TdsError::MappingInconsistency { source } => Self::MappingInconsistency { source },
            TdsError::VertexKeyRetrievalFailed {
                simplex_id,
                message,
            } => Self::VertexKeyRetrievalFailed {
                simplex_id,
                message,
            },
            TdsError::SimplexNotFound {
                simplex_key,
                context,
            } => Self::SimplexNotFound {
                simplex_key,
                context,
            },
            TdsError::MissingSimplexVertex {
                vertex_key,
                simplex_key,
                context,
            } => Self::MissingSimplexVertex {
                vertex_key,
                simplex_key,
                context,
            },
            TdsError::VertexNotFound {
                vertex_key,
                context,
            } => Self::VertexNotFound {
                vertex_key,
                context,
            },
            TdsError::DimensionMismatch {
                expected,
                actual,
                context,
            } => Self::DimensionMismatch {
                expected,
                actual,
                context,
            },
            TdsError::IncompleteConstruction {
                dimension,
                vertex_count,
                simplex_count,
            } => Self::IncompleteConstruction {
                dimension,
                vertex_count,
                simplex_count,
            },
            TdsError::IndexOutOfBounds {
                index,
                bound,
                context,
            } => Self::IndexOutOfBounds {
                index,
                bound,
                context,
            },
            TdsError::InvalidIncidenceIndex { source } => Self::InvalidIncidenceIndex { source },
            TdsError::IncidentSimplexMismatch {
                vertex_key,
                simplex_key,
            } => Self::IncidentSimplexMismatch {
                vertex_key,
                simplex_key,
            },
            TdsError::RemovedVertexStillPresent { vertex_key } => {
                Self::RemovedVertexStillPresent { vertex_key }
            }
            TdsError::MissingOrientationAssignment { simplex_key } => {
                Self::MissingOrientationAssignment { simplex_key }
            }
            TdsError::RemovedSimplexStillIncident {
                vertex_key,
                simplex_key,
            } => Self::RemovedSimplexStillIncident {
                vertex_key,
                simplex_key,
            },
            TdsError::VertexIncidenceMismatch {
                vertex_key,
                simplex_key,
            } => Self::VertexIncidenceMismatch {
                vertex_key,
                simplex_key,
            },
            TdsError::VertexIncidenceCountMismatch { actual, expected } => {
                Self::VertexIncidenceCountMismatch { actual, expected }
            }
            TdsError::ContradictoryOrientationConstraints {
                simplex1_uuid,
                simplex2_uuid,
            } => Self::ContradictoryOrientationConstraints {
                simplex1_uuid,
                simplex2_uuid,
            },
            TdsError::DisconnectedReplacement {
                operation,
                reason,
                visited,
                surviving,
                total,
            } => Self::DisconnectedReplacement {
                operation,
                reason,
                visited,
                surviving,
                total,
            },
            TdsError::InconsistentDataStructure { message } => {
                Self::InconsistentDataStructure { message }
            }
            TdsError::Geometric { source } => Self::Geometric { source },
            TdsError::FacetError { source } => Self::Facet { source },
            TdsError::DuplicateCoordinatesInSimplex {
                simplex_id,
                vertex_keys,
                vertex_uuids,
                coordinates,
            } => Self::DuplicateCoordinatesInSimplex {
                simplex_id,
                vertex_keys,
                vertex_uuids,
                coordinates,
            },
        }
    }
}

/// Compact, typed summary of a [`TdsConstructionError`].
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum TdsConstructionFailure {
    /// TDS validation failed during construction.
    #[error("TDS validation failed during construction: {reason}")]
    Validation {
        /// Structured validation failure.
        #[source]
        reason: TdsValidationFailure,
    },

    /// A duplicate UUID was inserted.
    #[error("duplicate UUID during construction: {entity:?} {uuid}")]
    DuplicateUuid {
        /// Entity kind.
        entity: EntityKind,
        /// Duplicated UUID.
        uuid: Uuid,
    },
}

impl From<TdsConstructionError> for TdsConstructionFailure {
    fn from(source: TdsConstructionError) -> Self {
        match source {
            TdsConstructionError::ValidationError { source } => Self::Validation {
                reason: source.into(),
            },
            TdsConstructionError::DuplicateUuid { entity, uuid } => {
                Self::DuplicateUuid { entity, uuid }
            }
        }
    }
}

/// Typed insertion-stage failure that should not occur while bootstrapping an initial simplex.
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum InitialSimplexUnexpectedInsertionStage {
    /// Cavity filling escaped initial-simplex construction.
    #[error("cavity filling failed during insertion: {source}")]
    CavityFilling {
        /// Underlying cavity filling error.
        #[source]
        source: Box<CavityFillingError>,
    },

    /// Neighbor wiring escaped initial-simplex construction.
    #[error("neighbor wiring failed during insertion: {source}")]
    NeighborWiring {
        /// Underlying neighbor-wiring error.
        #[source]
        source: NeighborWiringError,
    },

    /// Perturbation retry escaped initial-simplex construction.
    #[error("perturbation retry produced invalid coordinates during insertion: {source}")]
    PerturbedCoordinateInvalid {
        /// Underlying coordinate validation failure.
        #[source]
        source: CoordinateValidationError,
    },

    /// Orientation canonicalization escaped initial-simplex construction.
    #[error("orientation canonicalization failed after construction: {source}")]
    OrientationCanonicalization {
        /// Typed insertion-layer source that failed during orientation canonicalization.
        #[source]
        source: Box<InsertionError>,
    },

    /// Conflict-region extraction escaped initial-simplex construction.
    #[error("conflict region failed during insertion: {source}")]
    ConflictRegion {
        /// Underlying conflict-region error.
        #[source]
        source: ConflictError,
    },

    /// Point location escaped initial-simplex construction.
    #[error("point location failed during insertion: {source}")]
    Location {
        /// Underlying point-location error.
        #[source]
        source: LocateError,
    },

    /// Insertion detected non-manifold topology before incremental insertion began.
    #[error("facet {facet_hash:#x} shared by {simplex_count} simplices during initial simplex")]
    NonManifoldTopology {
        /// Hash of the over-shared facet.
        facet_hash: u64,
        /// Number of incident simplices sharing the facet.
        simplex_count: usize,
    },

    /// Hull extension escaped initial-simplex construction.
    #[error("hull extension failed during insertion: {reason}")]
    HullExtension {
        /// Structured hull-extension failure reason.
        #[source]
        reason: HullExtensionReason,
    },

    /// Realization validation escaped initial-simplex construction.
    #[error("realization validation failed during insertion: {source}")]
    RealizationValidation {
        /// Underlying realization validation error.
        #[source]
        source: TriangulationRealizationValidationError,
    },

    /// Topology validation escaped initial-simplex construction.
    #[error("{context}: {source}")]
    TopologyValidation {
        /// Validation phase that failed.
        context: InsertionTopologyValidationContext,
        /// Underlying topology validation error.
        #[source]
        source: Box<TriangulationValidationError>,
    },

    /// Final topology validation escaped initial-simplex construction.
    #[error("{context}: {source}")]
    FinalTopologyValidation {
        /// Finalization phase that failed.
        context: FinalTopologyValidationContext,
        /// Underlying final topology validation error.
        #[source]
        source: Box<InvariantError>,
    },

    /// Spatial index construction escaped initial-simplex construction.
    #[error("spatial index construction failed during insertion: {reason}")]
    SpatialIndexConstruction {
        /// Structured spatial-index construction failure.
        #[source]
        reason: SpatialIndexConstructionFailure,
    },
}

/// Structured reason why initial-simplex construction failed during insertion.
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum InitialSimplexConstructionError {
    /// TDS validation failed while assembling the bootstrap simplex.
    #[error("TDS validation failed while building initial simplex: {source}")]
    TdsValidation {
        /// Underlying TDS validation error.
        #[source]
        source: TdsValidationFailure,
    },

    /// The bootstrap simplex attempted to insert a duplicate UUID.
    #[error("duplicate UUID while building initial simplex: {entity:?} {uuid}")]
    DuplicateUuid {
        /// Duplicated entity kind.
        entity: EntityKind,
        /// Duplicated UUID.
        uuid: Uuid,
    },

    /// Bootstrap simplex creation failed validation.
    #[error("failed to create bootstrap simplex: {source}")]
    FailedToCreateSimplex {
        /// Underlying simplex validation error.
        #[source]
        source: SimplexValidationError,
    },

    /// Bootstrap orientation canonicalization lacked enough stored vertex keys.
    #[error(
        "cannot canonicalize orientation for {dimension}D bootstrap simplex with {vertex_key_count} vertex key(s); at least {minimum_vertex_key_count} are required"
    )]
    OrientationBookkeeping {
        /// Dimension of the bootstrap simplex.
        dimension: usize,
        /// Number of stored bootstrap vertex keys.
        vertex_key_count: usize,
        /// Minimum number of keys needed to swap an orientation pair.
        minimum_vertex_key_count: usize,
    },

    /// Not enough vertices were available for the bootstrap simplex.
    #[error("insufficient vertices for {dimension}D initial simplex: {source}")]
    InsufficientVertices {
        /// Attempted dimension.
        dimension: usize,
        /// Underlying simplex validation error.
        #[source]
        source: SimplexValidationError,
    },

    /// Too many vertices were supplied for one bootstrap simplex.
    #[error(
        "excess vertices for {dimension}D initial simplex: got {actual}, expected exactly {expected}"
    )]
    ExcessVertices {
        /// Attempted dimension.
        dimension: usize,
        /// Required initial-simplex vertex count.
        expected: usize,
        /// Supplied initial-simplex vertex count.
        actual: usize,
    },

    /// The exact bootstrap orientation predicate failed.
    #[error("initial-simplex orientation predicate failed: {source}")]
    OrientationPredicate {
        /// Typed predicate-boundary conversion failure.
        #[source]
        source: CoordinateConversionError,
    },

    /// Geometric degeneracy prevented bootstrap construction.
    #[error("geometric degeneracy while building initial simplex: {message}")]
    GeometricDegeneracy {
        /// Degeneracy detail.
        message: String,
    },

    /// Internal construction invariant failed.
    #[error("internal inconsistency while building initial simplex: {message}")]
    InternalInconsistency {
        /// Internal inconsistency detail.
        message: String,
    },

    /// Duplicate coordinates were detected in the bootstrap simplex.
    #[error("duplicate coordinates while building initial simplex: {coordinates}")]
    DuplicateCoordinates {
        /// Duplicate coordinate tuple stored as typed coordinate payloads.
        coordinates: CoordinateValues,
    },

    /// Local repair would remove more simplices than the active budget allowed.
    #[error(
        "local repair removal budget exceeded while building initial simplex: attempted {attempted}, max {max_simplices_removed}"
    )]
    LocalRepairBudgetExceeded {
        /// Maximum number of simplices this repair stage was allowed to remove.
        max_simplices_removed: usize,
        /// Number of simplices the repair stage attempted to remove.
        attempted: usize,
    },

    /// Periodic quotient construction is not release-validated for this dimension.
    #[error(
        "periodic image-point construction is release-validated only up to {max_validated_dimension}D; {dimension}D scalable quotient construction is tracked by issue #{tracking_issue}"
    )]
    UnsupportedPeriodicDimension {
        /// Requested triangulation dimension.
        dimension: usize,
        /// Highest dimension with release-validated periodic quotient construction.
        max_validated_dimension: usize,
        /// Tracking issue for extending periodic quotient support.
        tracking_issue: u32,
    },

    /// A periodic-quotient-only construction error escaped initial-simplex construction.
    #[error(
        "unexpected periodic quotient construction error while building initial simplex: {source}"
    )]
    UnexpectedPeriodicQuotient {
        /// Structured periodic quotient construction failure.
        #[source]
        source: Box<TriangulationConstructionError>,
    },

    /// A periodic-image-only construction error escaped initial-simplex construction.
    #[error(
        "unexpected periodic image construction error while building initial simplex: {source}"
    )]
    UnexpectedPeriodicImage {
        /// Structured periodic image construction failure.
        #[source]
        source: Box<TriangulationConstructionError>,
    },

    /// An insertion-stage-only construction error escaped initial-simplex construction.
    #[error(
        "unexpected insertion-stage construction error while building initial simplex: {reason}"
    )]
    UnexpectedInsertionStage {
        /// Structured insertion-stage failure that escaped bootstrap construction.
        #[source]
        reason: Box<InitialSimplexUnexpectedInsertionStage>,
    },
}

impl From<TdsConstructionError> for InitialSimplexConstructionError {
    fn from(source: TdsConstructionError) -> Self {
        match source {
            TdsConstructionError::ValidationError { source } => Self::TdsValidation {
                source: source.into(),
            },
            TdsConstructionError::DuplicateUuid { entity, uuid } => {
                Self::DuplicateUuid { entity, uuid }
            }
        }
    }
}

impl From<TriangulationConstructionError> for InitialSimplexConstructionError {
    #[expect(
        clippy::too_many_lines,
        reason = "Conversion must exhaustively preserve typed construction error variants"
    )]
    fn from(source: TriangulationConstructionError) -> Self {
        match source {
            TriangulationConstructionError::Tds { source } => source.into(),
            TriangulationConstructionError::FailedToCreateSimplex { source } => {
                Self::FailedToCreateSimplex { source }
            }
            TriangulationConstructionError::InitialSimplexOrientationBookkeeping {
                dimension,
                vertex_key_count,
                minimum_vertex_key_count,
            } => Self::OrientationBookkeeping {
                dimension,
                vertex_key_count,
                minimum_vertex_key_count,
            },
            TriangulationConstructionError::InsertionCavityFilling { source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(InitialSimplexUnexpectedInsertionStage::CavityFilling {
                        source: Box::new(source),
                    }),
                }
            }
            TriangulationConstructionError::InsertionNeighborWiring { source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(InitialSimplexUnexpectedInsertionStage::NeighborWiring {
                        source,
                    }),
                }
            }
            TriangulationConstructionError::InsertionPerturbedCoordinateInvalid { source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(
                        InitialSimplexUnexpectedInsertionStage::PerturbedCoordinateInvalid {
                            source,
                        },
                    ),
                }
            }
            TriangulationConstructionError::InsertionRealizationValidation { source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(
                        InitialSimplexUnexpectedInsertionStage::RealizationValidation { source },
                    ),
                }
            }
            TriangulationConstructionError::OrientationCanonicalizationGeometric { source }
            | TriangulationConstructionError::OrientationCanonicalizationInternal { source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(
                        InitialSimplexUnexpectedInsertionStage::OrientationCanonicalization {
                            source,
                        },
                    ),
                }
            }
            TriangulationConstructionError::InsufficientVertices { dimension, source } => {
                Self::InsufficientVertices { dimension, source }
            }
            TriangulationConstructionError::ExcessVertices {
                dimension,
                expected,
                actual,
            } => Self::ExcessVertices {
                dimension,
                expected,
                actual,
            },
            TriangulationConstructionError::InitialSimplexOrientationPredicate { source } => {
                Self::OrientationPredicate { source }
            }
            TriangulationConstructionError::GeometricDegeneracy { message } => {
                Self::GeometricDegeneracy { message }
            }
            TriangulationConstructionError::UnsupportedPeriodicDimension {
                dimension,
                max_validated_dimension,
                tracking_issue,
            } => Self::UnsupportedPeriodicDimension {
                dimension,
                max_validated_dimension,
                tracking_issue,
            },
            TriangulationConstructionError::PeriodicImageUnsupportedTopology { .. }
            | TriangulationConstructionError::PeriodicImageMissingDomain { .. }
            | TriangulationConstructionError::PeriodicImageInsufficientVertices { .. }
            | TriangulationConstructionError::PeriodicImageCoordinateValidation { .. }
            | TriangulationConstructionError::PeriodicImageMissingCanonicalVertices { .. }
            | TriangulationConstructionError::PeriodicImageOrientationCanonicalization { .. }
            | TriangulationConstructionError::PeriodicImageGeometricOrientationValidation {
                ..
            } => Self::UnexpectedPeriodicImage {
                source: Box::new(source),
            },
            TriangulationConstructionError::PeriodicQuotientSimplexCreation { .. }
            | TriangulationConstructionError::PeriodicQuotientFacetKeyDerivation { .. }
            | TriangulationConstructionError::PeriodicQuotientEmptyReconstruction
            | TriangulationConstructionError::PeriodicQuotientNoCandidates { .. }
            | TriangulationConstructionError::PeriodicQuotientSelectionEmpty { .. }
            | TriangulationConstructionError::PeriodicQuotientSelectionBoundaryFacets { .. }
            | TriangulationConstructionError::PeriodicQuotientSelectionEulerCharacteristic {
                ..
            }
            | TriangulationConstructionError::PeriodicQuotientSelectionIncompleteCoverage {
                ..
            }
            | TriangulationConstructionError::PeriodicQuotientOverloadedFacets { .. }
            | TriangulationConstructionError::PeriodicQuotientFacetMultiplicity { .. }
            | TriangulationConstructionError::PeriodicQuotientUnmatchedNeighbors { .. }
            | TriangulationConstructionError::PeriodicQuotientMissingNeighborVector { .. } => {
                Self::UnexpectedPeriodicQuotient {
                    source: Box::new(source),
                }
            }
            TriangulationConstructionError::InternalInconsistency { message } => {
                Self::InternalInconsistency { message }
            }
            TriangulationConstructionError::DuplicateCoordinates { coordinates } => {
                Self::DuplicateCoordinates { coordinates }
            }
            TriangulationConstructionError::SpatialIndexConstruction { reason } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(
                        InitialSimplexUnexpectedInsertionStage::SpatialIndexConstruction { reason },
                    ),
                }
            }
            TriangulationConstructionError::InsertionConflictRegion { source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(InitialSimplexUnexpectedInsertionStage::ConflictRegion {
                        source,
                    }),
                }
            }
            TriangulationConstructionError::InsertionLocation { source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(InitialSimplexUnexpectedInsertionStage::Location { source }),
                }
            }
            TriangulationConstructionError::InsertionNonManifoldTopology {
                facet_hash,
                simplex_count,
            } => Self::UnexpectedInsertionStage {
                reason: Box::new(
                    InitialSimplexUnexpectedInsertionStage::NonManifoldTopology {
                        facet_hash,
                        simplex_count,
                    },
                ),
            },
            TriangulationConstructionError::InsertionHullExtension { reason } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(InitialSimplexUnexpectedInsertionStage::HullExtension {
                        reason,
                    }),
                }
            }
            TriangulationConstructionError::InsertionTopologyValidation { context, source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(InitialSimplexUnexpectedInsertionStage::TopologyValidation {
                        context,
                        source: Box::new(source),
                    }),
                }
            }
            TriangulationConstructionError::LocalRepairBudgetExceeded {
                max_simplices_removed,
                attempted,
            } => Self::LocalRepairBudgetExceeded {
                max_simplices_removed,
                attempted,
            },
            TriangulationConstructionError::FinalTopologyValidation { context, source } => {
                Self::UnexpectedInsertionStage {
                    reason: Box::new(
                        InitialSimplexUnexpectedInsertionStage::FinalTopologyValidation {
                            context,
                            source,
                        },
                    ),
                }
            }
        }
    }
}

/// Flip-repair failure category used by compact error summaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DelaunayRepairErrorKind {
    /// Repair exhausted its flip budget.
    NonConvergent,
    /// Repair completed but left a Delaunay violation.
    PostconditionFailed,
    /// Repair verification failed.
    VerificationFailed,
    /// Orientation canonicalization failed after repair.
    OrientationCanonicalizationFailed,
    /// Repair was not admissible under the topology guarantee.
    InvalidTopology,
    /// Heuristic topology rebuild failed during advanced repair.
    HeuristicRebuildFailed,
    /// A lower-level flip operation failed.
    Flip,
}

impl From<&DelaunayRepairError> for DelaunayRepairErrorKind {
    fn from(source: &DelaunayRepairError) -> Self {
        match source {
            DelaunayRepairError::NonConvergent { .. } => Self::NonConvergent,
            DelaunayRepairError::PostconditionFailed { .. } => Self::PostconditionFailed,
            DelaunayRepairError::VerificationFailed { .. } => Self::VerificationFailed,
            DelaunayRepairError::OrientationCanonicalizationFailed { .. } => {
                Self::OrientationCanonicalizationFailed
            }
            DelaunayRepairError::InvalidTopology { .. } => Self::InvalidTopology,
            DelaunayRepairError::HeuristicRebuildFailed { .. } => Self::HeuristicRebuildFailed,
            DelaunayRepairError::Flip { .. } => Self::Flip,
        }
    }
}

pub(crate) const fn insertion_error_kind(source: &InsertionError) -> InsertionErrorKind {
    match source {
        InsertionError::PublishedOwnerBootstrapRequiresBuilder { .. } => {
            InsertionErrorKind::PublishedOwnerBootstrapRequiresBuilder
        }
        InsertionError::ConflictRegion { source: _ } => InsertionErrorKind::ConflictRegion,
        InsertionError::Location { source: _ } => InsertionErrorKind::Location,
        InsertionError::CavityFilling { .. } => InsertionErrorKind::CavityFilling,
        InsertionError::NeighborWiring { .. } => InsertionErrorKind::NeighborWiring,
        InsertionError::NonManifoldTopology { .. } => InsertionErrorKind::NonManifoldTopology,
        InsertionError::HullExtension { .. } => InsertionErrorKind::HullExtension,
        InsertionError::DelaunayValidationFailed { .. } => {
            InsertionErrorKind::DelaunayValidationFailed
        }
        InsertionError::RealizationValidationFailed { .. } => {
            InsertionErrorKind::RealizationValidationFailed
        }
        InsertionError::OrientationValidationFailed { .. } => {
            InsertionErrorKind::OrientationValidationFailed
        }
        InsertionError::DelaunayRepairFailed { .. } => InsertionErrorKind::DelaunayRepairFailed,
        InsertionError::DuplicateCoordinates { .. } => InsertionErrorKind::DuplicateCoordinates,
        InsertionError::DuplicateUuid { .. } => InsertionErrorKind::DuplicateUuid,
        InsertionError::TopologyValidation { source: _ } => InsertionErrorKind::TopologyValidation,
        InsertionError::TopologyValidationFailed { .. } => {
            InsertionErrorKind::TopologyValidationFailed
        }
        InsertionError::MaxSimplicesRemovedExceeded { .. } => {
            InsertionErrorKind::MaxSimplicesRemovedExceeded
        }
        InsertionError::SpatialIndexConstruction { .. } => {
            InsertionErrorKind::SpatialIndexConstruction
        }
        InsertionError::PerturbedCoordinateInvalid { .. } => {
            InsertionErrorKind::PerturbedCoordinateInvalid
        }
    }
}

/// Insertion failure category used by typed diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InsertionErrorKind {
    /// Bootstrap insertion was attempted through an already published owner.
    PublishedOwnerBootstrapRequiresBuilder,
    /// Conflict-region search failed.
    ConflictRegion,
    /// Point location failed.
    Location,
    /// Cavity filling failed.
    CavityFilling,
    /// Neighbor wiring failed.
    NeighborWiring,
    /// Non-manifold topology was detected.
    NonManifoldTopology,
    /// Hull extension failed.
    HullExtension,
    /// Delaunay validation failed after insertion.
    DelaunayValidationFailed,
    /// Realized-geometry validation failed after insertion.
    RealizationValidationFailed,
    /// Local geometric orientation evaluation or validation failed.
    OrientationValidationFailed,
    /// Flip-based Delaunay repair failed.
    DelaunayRepairFailed,
    /// Duplicate coordinates were supplied.
    DuplicateCoordinates,
    /// Duplicate UUID was supplied.
    DuplicateUuid,
    /// TDS topology validation failed.
    TopologyValidation,
    /// Triangulation-layer topology validation failed.
    TopologyValidationFailed,
    /// Local repair would exceed its simplex-removal budget.
    MaxSimplicesRemovedExceeded,
    /// Spatial index construction failed.
    SpatialIndexConstruction,
    /// A perturbation retry produced invalid coordinates.
    PerturbedCoordinateInvalid,
}

/// Nested discriminant for insertion errors that wrap another validation layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InsertionErrorSourceKind {
    /// TDS-layer topology validation failed.
    Tds(TdsErrorKind),
    /// Triangulation-layer topology validation failed.
    Triangulation(TriangulationValidationErrorKind),
    /// Level 4 realization validation failed.
    Realization,
    /// Level 5 Delaunay validation failed.
    Delaunay(DelaunayValidationErrorKind),
    /// Flip repair failed.
    DelaunayRepair(DelaunayRepairErrorKind),
}

/// Insertion-stage context for flip-based Delaunay repair failures.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum DelaunayRepairFailureContext {
    /// Local repair failed and the robust-kernel fallback also failed.
    LocalRepairRobustFallback {
        /// Original local repair failure that triggered the robust fallback.
        initial: Box<DelaunayRepairError>,
    },
    /// Local repair failed with a non-recoverable repair error.
    LocalRepairNonRecoverable,
    /// Repair failed while canonicalizing orientation after insertion.
    OrientationCanonicalization,
    /// General local repair path.
    LocalRepair,
    /// Post-insertion repair path.
    PostInsertionRepair,
}

impl fmt::Display for DelaunayRepairFailureContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LocalRepairRobustFallback { initial } => {
                f.write_str("local repair failed (")?;
                initial.fmt(f)?;
                f.write_str("); robust fallback also failed")
            }
            Self::LocalRepairNonRecoverable => f.write_str("local repair failed (non-recoverable)"),
            Self::OrientationCanonicalization => f.write_str("orientation canonicalization"),
            Self::LocalRepair => f.write_str("local repair"),
            Self::PostInsertionRepair => f.write_str("post-insertion repair"),
        }
    }
}

/// Structured reason why neighbor repair failed after cavity repair.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::tds::SimplexKey;
/// use delaunay::prelude::insertion::{
///     NeighborRebuildError, NeighborWiringError,
/// };
/// use slotmap::KeyData;
///
/// let simplex_key = SimplexKey::from(KeyData::from_ffi(11));
/// let err = NeighborRebuildError::Wiring {
///     reason: NeighborWiringError::MissingSimplex { simplex_key },
/// };
/// std::assert_matches!(err, NeighborRebuildError::Wiring { .. });
/// ```
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum NeighborRebuildError {
    /// Neighbor wiring failed while repairing neighbor pointers.
    #[error("neighbor wiring failed while repairing neighbors: {reason}")]
    Wiring {
        /// Structured wiring failure.
        #[source]
        reason: NeighborWiringError,
    },

    /// The repaired facet incidence is non-manifold.
    #[error(
        "non-manifold topology while repairing neighbors: facet {facet_hash:#x} shared by {simplex_count} simplices"
    )]
    NonManifoldTopology {
        /// Hash of the over-shared facet.
        facet_hash: u64,
        /// Number of incident simplices.
        simplex_count: usize,
    },

    /// TDS validation failed while repairing neighbor pointers.
    #[error("TDS validation failed while repairing neighbors: {reason}")]
    TopologyValidation {
        /// Underlying TDS validation error.
        #[source]
        reason: TdsValidationFailure,
    },

    /// Another insertion error escaped the neighbor repair helper.
    #[error("unexpected neighbor repair error: {source}")]
    Unexpected {
        /// Insertion-layer error that did not map to a neighbor repair category.
        #[source]
        source: Box<InsertionError>,
    },
}

/// Structured reason why cavity filling failed.
///
/// The high-level [`InsertionError::CavityFilling`] bucket identifies the
/// insertion stage; this type carries the recoverable, pattern-matchable reason
/// within that stage.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::tds::SimplexKey;
/// use delaunay::prelude::insertion::CavityFillingError;
/// use slotmap::KeyData;
///
/// let simplex_key = SimplexKey::from(KeyData::from_ffi(7));
/// let err = CavityFillingError::InvalidFacetIndex {
///     simplex_key,
///     facet_index: 4,
///     vertex_count: 3,
/// };
/// std::assert_matches!(err, CavityFillingError::InvalidFacetIndex { .. });
/// ```
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum CavityFillingError {
    /// A boundary facet references a simplex that is no longer present.
    #[error("boundary facet simplex {simplex_key:?} not found")]
    MissingBoundarySimplex {
        /// Missing boundary simplex key.
        simplex_key: SimplexKey,
    },

    /// The vertex being inserted is not present in the TDS.
    #[error("inserted vertex {vertex_key:?} not found in TDS")]
    MissingInsertedVertex {
        /// Missing inserted vertex key.
        vertex_key: VertexKey,
    },

    /// A boundary simplex has the wrong number of vertices for the dimension.
    #[error("boundary simplex {simplex_key:?} has {actual} vertices, expected {expected}")]
    WrongSimplexArity {
        /// Simplex with the wrong arity.
        simplex_key: SimplexKey,
        /// Observed vertex count.
        actual: usize,
        /// Expected vertex count.
        expected: usize,
    },

    /// A facet index is outside the referenced simplex's vertex range.
    #[error(
        "facet index {facet_index} out of range for boundary simplex {simplex_key:?} with {vertex_count} vertices"
    )]
    InvalidFacetIndex {
        /// Simplex referenced by the facet handle.
        simplex_key: SimplexKey,
        /// Invalid facet index.
        facet_index: usize,
        /// Number of vertices in the referenced simplex.
        vertex_count: usize,
    },

    /// Creating a replacement simplex failed validation.
    #[error("failed to create replacement simplex: {source}")]
    SimplexCreation {
        /// Underlying simplex validation error.
        #[from]
        source: SimplexValidationError,
    },

    /// Inserting a replacement simplex into the TDS failed.
    #[error("failed to insert replacement simplex: {reason}")]
    SimplexInsertion {
        /// Underlying TDS construction error.
        #[source]
        reason: TdsConstructionFailure,
    },

    /// Initial simplex bootstrap failed.
    #[error("failed to build initial simplex: {reason}")]
    InitialSimplexConstruction {
        /// Underlying triangulation construction error.
        #[source]
        reason: InitialSimplexConstructionError,
    },

    /// A rebuilt TDS did not preserve the just-inserted vertex UUID.
    #[error("inserted vertex with UUID {uuid} not found in rebuilt TDS")]
    RebuiltVertexMissing {
        /// UUID that should have been present after rebuilding.
        uuid: Uuid,
    },

    /// The conflict region was empty and no fallback simplex was available.
    #[error(
        "empty conflict region for exterior insertion (fallback simplex: {fallback_simplex:?})"
    )]
    EmptyConflictRegion {
        /// Optional fallback simplex that was available to split.
        fallback_simplex: Option<SimplexKey>,
    },

    /// The extracted cavity boundary was empty and no fallback simplex was available.
    #[error(
        "empty cavity boundary for exterior insertion (fallback simplex: {fallback_simplex:?})"
    )]
    EmptyBoundary {
        /// Optional fallback simplex that was available to split.
        fallback_simplex: Option<SimplexKey>,
    },

    /// Repair could not remove a simplex despite remaining over-shared facets.
    #[error(
        "facet repair stalled during {stage} at iteration {iteration}: no simplex removed with {remaining_facets} over-shared facets"
    )]
    FacetRepairStalled {
        /// Cavity that triggered repair.
        stage: CavityRepairStage,
        /// One-based repair iteration.
        iteration: usize,
        /// Number of over-shared facets still requiring repair.
        remaining_facets: usize,
    },

    /// Facet sharing remained invalid after local insertion repair.
    #[error("facet sharing invalid after insertion repairs during {stage}")]
    InvalidFacetSharingAfterRepair {
        /// Repair stage that observed invalid facet sharing.
        stage: CavityRepairStage,
    },

    /// Cavity filling did not create exactly one replacement simplex per boundary facet.
    #[error(
        "created {new_simplex_count} replacement simplices for {boundary_facet_count} boundary facets"
    )]
    BoundarySimplexCountMismatch {
        /// Number of boundary facets being filled.
        boundary_facet_count: usize,
        /// Number of replacement simplices created.
        new_simplex_count: usize,
    },

    /// Repairing neighbor pointers after cavity repair failed.
    #[error("failed to repair neighbors after insertion repairs: {reason}")]
    NeighborRebuild {
        /// Underlying insertion-layer error from the neighbor rebuild.
        #[source]
        reason: NeighborRebuildError,
    },

    /// Bootstrap perturbation scale could not be represented in the scalar type.
    #[error("failed to convert perturbation scale {value} into scalar type")]
    PerturbationScaleConversion {
        /// Requested perturbation scale stored as a typed coordinate-conversion payload.
        value: CoordinateConversionValue,
    },

    /// The locate result lies on a lower-dimensional feature that insertion does not support yet.
    #[error("unsupported degenerate insertion location: {location:?}")]
    UnsupportedDegenerateLocation {
        /// Degenerate location returned by point location.
        location: LocateResult,
    },

    /// Recentring a periodic cavity would exceed the stored chart range.
    #[error("periodic cavity offset out of range in simplex {simplex_key:?} on axis {axis}")]
    PeriodicOffsetOutOfRange {
        /// Cell whose chart could not be translated.
        simplex_key: SimplexKey,
        /// Coordinate requiring an unrepresentable lattice translation.
        axis: usize,
    },

    /// Fan filling produced no replacement simplices.
    #[error("fan triangulation produced no simplices")]
    EmptyFanTriangulation,

    /// Geometric quality evaluation failed while selecting a local facet repair.
    #[error("local facet repair quality evaluation failed for simplex {simplex_key:?}: {source}")]
    LocalFacetQualityEvaluation {
        /// Simplex whose repair quality could not be computed.
        simplex_key: SimplexKey,
        /// Typed geometric quality failure.
        #[source]
        source: QualityError,
    },

    /// Local facet repair produced a non-finite simplex quality score.
    #[error(
        "local facet repair quality for simplex {simplex_uuid} ({simplex_key:?}) is non-finite: {quality}"
    )]
    LocalFacetNonFiniteQuality {
        /// Simplex whose quality score was non-finite.
        simplex_key: SimplexKey,
        /// Stable identity of the simplex.
        simplex_uuid: Uuid,
        /// Non-finite quality value represented as a typed diagnostic payload.
        quality: CoordinateConversionValue,
    },
}

/// Stage where cavity repair detected invalid facet sharing.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::insertion::CavityRepairStage;
///
/// assert_eq!(
///     CavityRepairStage::PrimaryInsertion.to_string(),
///     "primary insertion"
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CavityRepairStage {
    /// Primary cavity insertion path.
    PrimaryInsertion,
    /// Fan triangulation fallback path.
    FanTriangulation,
}

impl fmt::Display for CavityRepairStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PrimaryInsertion => f.write_str("primary insertion"),
            Self::FanTriangulation => f.write_str("fan triangulation"),
        }
    }
}

/// Structured reason why neighbor wiring failed.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::tds::SimplexKey;
/// use delaunay::prelude::insertion::NeighborWiringError;
/// use slotmap::KeyData;
///
/// let simplex_key = SimplexKey::from(KeyData::from_ffi(11));
/// let err = NeighborWiringError::MissingSimplex { simplex_key };
/// std::assert_matches!(err, NeighborWiringError::MissingSimplex { .. });
/// ```
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum NeighborWiringError {
    /// A simplex required for neighbor wiring was not found.
    #[error("simplex {simplex_key:?} not found during neighbor wiring")]
    MissingSimplex {
        /// Missing simplex key.
        simplex_key: SimplexKey,
    },

    /// A facet index is outside the referenced simplex's vertex range.
    #[error(
        "facet index {facet_index} out of range for simplex {simplex_key:?} with {vertex_count} vertices"
    )]
    InvalidFacetIndex {
        /// Referenced simplex.
        simplex_key: SimplexKey,
        /// Invalid facet index.
        facet_index: usize,
        /// Number of vertices in the referenced simplex.
        vertex_count: usize,
    },

    /// A facet index cannot fit in the compact facet-index storage type.
    #[error("facet index {facet_index} exceeds compact facet-index maximum {max}")]
    FacetIndexOverflow {
        /// Facet index that overflowed.
        facet_index: usize,
        /// Maximum storable facet index.
        max: u8,
    },

    /// A simplex has the wrong number of vertices for the triangulation dimension.
    #[error(
        "simplex {simplex_key:?} has {found} vertices; expected {expected} for neighbor wiring"
    )]
    WrongSimplexArity {
        /// Simplex with mismatched arity.
        simplex_key: SimplexKey,
        /// Expected number of vertices.
        expected: usize,
        /// Observed number of vertices.
        found: usize,
    },

    /// An external facet did not match any new-simplex boundary facet.
    #[error(
        "external facet {facet_index} on simplex {simplex_key:?} with hash {facet_hash:#x} did not match any new-simplex facet"
    )]
    ExternalFacetNotFound {
        /// External simplex being glued.
        simplex_key: SimplexKey,
        /// Facet index on the external simplex.
        facet_index: u8,
        /// Hash of the external facet vertex set.
        facet_hash: u64,
    },

    /// An external facet matched a facet already shared by multiple new simplices.
    #[error(
        "external facet {facet_index} on simplex {simplex_key:?} with hash {facet_hash:#x} matched {existing_incidents} new-simplex incidents"
    )]
    ExternalFacetAlreadyShared {
        /// External simplex being glued.
        simplex_key: SimplexKey,
        /// Facet index on the external simplex.
        facet_index: u8,
        /// Hash of the external facet vertex set.
        facet_hash: u64,
        /// Number of existing new-simplex incidents for the facet.
        existing_incidents: usize,
    },

    /// A simplex points to itself as a neighbor.
    #[error("simplex {simplex_key:?} has a self-neighbor pointer")]
    SelfNeighbor {
        /// Simplex containing the self-neighbor pointer.
        simplex_key: SimplexKey,
    },

    /// A neighbor pointer references a missing simplex.
    #[error("simplex {simplex_key:?} has neighbor pointer to missing simplex {neighbor_key:?}")]
    MissingNeighborTarget {
        /// Simplex containing the stale neighbor pointer.
        simplex_key: SimplexKey,
        /// Missing neighbor key.
        neighbor_key: SimplexKey,
    },

    /// A neighbor pointer does not point back through the matching mirror facet.
    #[error(
        "simplex {simplex_key:?} facet {facet_index} points to {neighbor_key:?}, \
         but the mirror facet {mirror_facet_index:?} points back to {neighbor_back:?}"
    )]
    AsymmetricNeighbor {
        /// Simplex containing the neighbor pointer.
        simplex_key: SimplexKey,
        /// Facet index in `simplex_key`.
        facet_index: usize,
        /// Neighbor referenced by `simplex_key`.
        neighbor_key: SimplexKey,
        /// Matching facet index in `neighbor_key`, if one could be found.
        mirror_facet_index: Option<usize>,
        /// Neighbor's pointer back through the mirror facet.
        neighbor_back: Option<SimplexKey>,
    },

    /// Neighbor traversal discovered more simplices than the TDS contains.
    #[error("neighbor walk visited {visited} unique simplices but triangulation contains {total}")]
    NeighborWalkExceededSimplexCount {
        /// Number of unique simplices visited.
        visited: usize,
        /// Number of simplices in the TDS.
        total: usize,
    },
}

fn ensure_neighbor_wiring_simplex_arity<const D: usize>(
    simplex_key: SimplexKey,
    vertex_count: usize,
) -> Result<(), NeighborWiringError> {
    if vertex_count == D + 1 {
        return Ok(());
    }

    Err(NeighborWiringError::WrongSimplexArity {
        simplex_key,
        expected: D + 1,
        found: vertex_count,
    })
}

/// Typed reason a spatial insertion index could not be constructed.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{
///     CoordinateConversionValue, FiniteCoordinateValue, InvalidCoordinateValue,
/// };
/// use delaunay::prelude::insertion::SpatialIndexConstructionFailure;
/// use std::assert_matches;
///
/// let non_finite = SpatialIndexConstructionFailure::NonFiniteCellSize {
///     value: InvalidCoordinateValue::Nan,
/// };
/// assert_matches!(
///     non_finite,
///     SpatialIndexConstructionFailure::NonFiniteCellSize { .. }
/// );
///
/// let finite = FiniteCoordinateValue::try_new(0.0)?;
/// let non_positive = SpatialIndexConstructionFailure::NonPositiveCellSize {
///     value: CoordinateConversionValue::Scalar(finite),
/// };
/// assert_matches!(
///     non_positive,
///     SpatialIndexConstructionFailure::NonPositiveCellSize { .. }
/// );
/// # Ok::<(), InvalidCoordinateValue>(())
/// ```
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum SpatialIndexConstructionFailure {
    /// Hash-grid cell size was non-finite.
    #[error("hash-grid cell size is non-finite: {value}")]
    NonFiniteCellSize {
        /// Non-finite cell-size category.
        value: InvalidCoordinateValue,
    },

    /// Hash-grid cell size was finite but non-positive.
    #[error("hash-grid cell size must be positive, got {value}")]
    NonPositiveCellSize {
        /// Rejected cell-size value.
        value: CoordinateConversionValue,
    },
}

impl From<HashGridIndexError> for SpatialIndexConstructionFailure {
    fn from(source: HashGridIndexError) -> Self {
        match source {
            HashGridIndexError::NonFiniteCellSize { value } => Self::NonFiniteCellSize { value },
            HashGridIndexError::NonPositiveCellSize { value } => Self::NonPositiveCellSize {
                value: CoordinateConversionValue::from_f64(value),
            },
        }
    }
}

/// Error during incremental insertion.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::insertion::InsertionError;
///
/// use delaunay::prelude::geometry::CoordinateValues;
///
/// let err = InsertionError::DuplicateCoordinates {
///     coordinates: CoordinateValues::from([0.0, 0.0, 0.0]),
/// };
/// std::assert_matches!(err, InsertionError::DuplicateCoordinates { .. });
/// ```
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum InsertionError {
    /// Insertion would turn a published empty owner into an incomplete bootstrap.
    ///
    /// Published invariant-bearing owners may be empty or full-dimensional, but
    /// they never expose the intermediate state containing vertices without a
    /// maximal simplex. Incremental construction from empty belongs to the
    /// corresponding incremental builder API.
    #[error(
        "cannot bootstrap a published {dimension}D triangulation; use its incremental builder API"
    )]
    PublishedOwnerBootstrapRequiresBuilder {
        /// Requested triangulation dimension.
        dimension: usize,
    },

    /// Conflict region finding failed
    #[error("Conflict region error: {source}")]
    ConflictRegion {
        /// Typed conflict-region source error.
        #[from]
        source: ConflictError,
    },

    /// Point location failed
    #[error("Location error: {source}")]
    Location {
        /// Typed point-location source error.
        #[from]
        source: LocateError,
    },

    /// Cavity filling failed.
    #[error("Cavity filling failed: {reason}")]
    CavityFilling {
        /// Structured reason for the cavity-filling failure.
        #[source]
        reason: CavityFillingError,
    },

    /// Neighbor wiring failed.
    #[error("Neighbor wiring failed: {reason}")]
    NeighborWiring {
        /// Structured reason for the neighbor-wiring failure.
        #[source]
        reason: NeighborWiringError,
    },

    /// Non-manifold topology detected during neighbor wiring.
    ///
    /// This occurs when a facet is shared by more than 2 simplices, violating
    /// the manifold property. This is typically caused by geometric degeneracy
    /// and can often be resolved via coordinate perturbation.
    #[error(
        "Non-manifold topology: facet {facet_hash:#x} shared by {simplex_count} simplices (expected ≤2)"
    )]
    NonManifoldTopology {
        /// Hash of the facet vertices
        facet_hash: u64,
        /// Number of simplices sharing this facet
        simplex_count: usize,
    },

    /// Hull extension failed (finding visible boundary facets).
    #[error("Hull extension failed: {reason}")]
    HullExtension {
        /// Structured reason for failure.
        #[source]
        reason: HullExtensionReason,
    },

    /// Global Delaunay validation failed after insertion.
    ///
    /// This indicates the triangulation is structurally valid but violates the
    /// empty-circumsphere property (Level 5).
    #[error("Delaunay validation failed: {source}")]
    DelaunayValidationFailed {
        /// The structured Level 5 validation error.
        #[source]
        source: DelaunayTriangulationValidationError,
    },

    /// Global realization validation failed after insertion.
    ///
    /// This indicates the triangulation is structurally and topologically valid
    /// but violates the realized-geometry invariant (Level 4).
    #[error("Realization validation failed: {source}")]
    RealizationValidationFailed {
        /// The structured Level 4 validation error.
        #[source]
        source: TriangulationRealizationValidationError,
    },

    /// Local orientation evaluation, canonicalization, or validation failed.
    ///
    /// Negative or degenerate simplices may permit a perturbation retry. Predicate
    /// capability limits, coordinate range failures, and lifting errors do not.
    #[error("Orientation validation failed: {source}")]
    OrientationValidationFailed {
        /// Typed triangulation-owned orientation failure and simplex context.
        #[source]
        source: TriangulationRealizationValidationError,
    },

    /// Flip-based Delaunay repair failed.
    ///
    /// This variant is used when a Delaunay repair pass (local or fallback)
    /// cannot converge or otherwise fails. It preserves the structured
    /// [`DelaunayRepairError`]
    /// rather than collapsing it into a string.
    #[error("Delaunay repair failed ({context}): {source}")]
    DelaunayRepairFailed {
        /// The underlying repair error.
        #[source]
        source: Box<DelaunayRepairError>,
        /// Operational context describing the repair path that failed.
        context: DelaunayRepairFailureContext,
    },

    /// Attempted to insert a vertex with coordinates that already exist.
    #[error(
        "Duplicate coordinates: vertex with coordinates {coordinates} already exists in the triangulation"
    )]
    DuplicateCoordinates {
        /// Duplicate coordinate tuple stored as typed coordinate payloads.
        coordinates: CoordinateValues,
    },

    /// Attempted to insert an entity with a UUID that already exists.
    #[error("Duplicate UUID: {entity:?} with UUID {uuid} already exists")]
    DuplicateUuid {
        /// The type of entity.
        entity: EntityKind,
        /// The UUID that was duplicated.
        uuid: Uuid,
    },

    /// Topology validation or repair failed.
    #[error("Topology validation error: {source}")]
    TopologyValidation {
        /// Typed TDS validation source error.
        #[from]
        source: TdsError,
    },

    /// Level 3 topology validation failed (Triangulation layer).
    ///
    /// This preserves the structured [`TriangulationValidationError`] without wrapping it into a
    /// [`TdsError`],
    /// avoiding lower-layer (`Tds`) errors depending on higher-layer (`Triangulation`) errors.
    #[error("{context}: {source}")]
    TopologyValidationFailed {
        /// High-level context for when the topology validation failed.
        context: InsertionTopologyValidationContext,

        /// The underlying Level 3 validation error.
        #[source]
        source: TriangulationValidationError,
    },

    /// Local facet repair would remove more simplices than the caller allowed.
    ///
    /// The internal repair checks this budget before committing a topology edit.
    #[error(
        "Local facet repair removal budget exceeded: would remove {attempted} simplices, maximum is {max_simplices_removed}"
    )]
    MaxSimplicesRemovedExceeded {
        /// Maximum simplices the caller allowed this repair to remove.
        max_simplices_removed: usize,
        /// Number of simplices selected for removal.
        attempted: usize,
    },

    /// Spatial index construction failed before insertion.
    #[error("Spatial index construction failed: {reason}")]
    SpatialIndexConstruction {
        /// Structured spatial-index construction failure.
        #[source]
        reason: SpatialIndexConstructionFailure,
    },

    /// A perturbation retry produced non-finite coordinates.
    #[error("Perturbation retry produced invalid coordinates: {source}")]
    PerturbedCoordinateInvalid {
        /// Structured coordinate validation failure for the perturbed point.
        #[source]
        source: CoordinateValidationError,
    },
}

impl From<HashGridIndexError> for InsertionError {
    fn from(source: HashGridIndexError) -> Self {
        Self::SpatialIndexConstruction {
            reason: source.into(),
        }
    }
}

impl From<CavityFillingError> for InsertionError {
    fn from(reason: CavityFillingError) -> Self {
        Self::CavityFilling { reason }
    }
}

impl From<TdsConstructionError> for CavityFillingError {
    fn from(source: TdsConstructionError) -> Self {
        Self::SimplexInsertion {
            reason: source.into(),
        }
    }
}

impl From<TdsConstructionError> for InsertionError {
    fn from(source: TdsConstructionError) -> Self {
        match source {
            TdsConstructionError::ValidationError { source } => Self::TopologyValidation { source },
            TdsConstructionError::DuplicateUuid { entity, uuid } => {
                Self::DuplicateUuid { entity, uuid }
            }
        }
    }
}

impl From<NeighborWiringError> for InsertionError {
    fn from(reason: NeighborWiringError) -> Self {
        Self::NeighborWiring { reason }
    }
}

impl From<InsertionError> for NeighborRebuildError {
    fn from(source: InsertionError) -> Self {
        match source {
            InsertionError::NeighborWiring { reason } => Self::Wiring { reason },
            InsertionError::NonManifoldTopology {
                facet_hash,
                simplex_count,
            } => Self::NonManifoldTopology {
                facet_hash,
                simplex_count,
            },
            InsertionError::TopologyValidation { source } => Self::TopologyValidation {
                reason: source.into(),
            },
            other => Self::Unexpected {
                source: Box::new(other),
            },
        }
    }
}

impl InsertionError {
    /// Returns true if this error is retryable via coordinate perturbation.
    ///
    /// Retryable errors are geometric degeneracies that may be resolved by
    /// slightly perturbing the vertex coordinates:
    /// - Non-manifold topology (facets shared by >2 simplices, ridge fans)
    /// - Topology validation failures during repair
    /// - Conflict-region boundary degeneracies (disconnected/open boundaries)
    ///
    /// Non-retryable errors are structural failures that won't be fixed by perturbation:
    /// - Duplicate UUIDs
    /// - Duplicate coordinates
    /// - Generic construction or wiring failures
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::insertion::{HullExtensionReason, InsertionError};
    /// use delaunay::prelude::geometry::CoordinateValues;
    ///
    /// let retryable = InsertionError::NonManifoldTopology {
    ///     facet_hash: 1,
    ///     simplex_count: 3,
    /// };
    /// assert!(retryable.is_retryable());
    ///
    /// let not_retryable = InsertionError::DuplicateCoordinates {
    ///     coordinates: CoordinateValues::from([0.0, 0.0, 0.0]),
    /// };
    /// assert!(!not_retryable.is_retryable());
    ///
    /// let hull = InsertionError::HullExtension {
    ///     reason: HullExtensionReason::NoVisibleFacets,
    /// };
    /// assert!(hull.is_retryable());
    /// ```
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        match self {
            // Non-manifold topology detected during wiring is retryable (geometry degeneracy).
            Self::NonManifoldTopology { .. } => true,
            // Level 3 topology validation: retryability depends on the inner error.
            // Geometry-related topology violations (manifold facet multiplicity, link
            // conditions) may be resolved by perturbation; structural invariant failures
            // (Euler mismatch, inconsistent data structure) cannot.
            Self::TopologyValidationFailed { source, .. } => {
                Self::is_level3_error_retryable(source)
            }
            // TDS-level topology errors: perturbation-retryable sub-variants are
            // geometric, orientation, or facet-multiplicity degeneracies.
            // Structural errors (missing simplices, broken invariants) won't be fixed by perturbation.
            Self::TopologyValidation { source } => Self::is_tds_error_retryable(source),
            Self::OrientationValidationFailed { source } => matches!(
                source,
                TriangulationRealizationValidationError::NegativeSimplexOrientation { .. }
                    | TriangulationRealizationValidationError::DegenerateSimplex { .. }
            ),
            Self::ConflictRegion { source } => source.is_boundary_degeneracy(),
            Self::HullExtension { reason } => reason.is_retryable(),
            Self::CavityFilling { reason } => Self::is_cavity_filling_error_retryable(reason),
            // Neighbor wiring errors are structural failures (missing simplices, index
            // overflow, etc.). Non-manifold topology detection uses the dedicated
            // `NonManifoldTopology` variant.
            Self::NeighborWiring { .. }
            | Self::PublishedOwnerBootstrapRequiresBuilder { .. }
            | Self::Location { .. }
            | Self::RealizationValidationFailed { .. }
            | Self::DelaunayValidationFailed { .. }
            | Self::DelaunayRepairFailed { .. }
            | Self::DuplicateCoordinates { .. }
            | Self::DuplicateUuid { .. }
            | Self::MaxSimplicesRemovedExceeded { .. }
            | Self::SpatialIndexConstruction { .. }
            | Self::PerturbedCoordinateInvalid { .. } => false,
        }
    }

    /// Check whether a TDS-level validation error is perturbation-retryable.
    ///
    /// Geometric predicate failures, coherent-orientation violations, and
    /// facet-sharing violations can all be caused by near-degenerate cavity
    /// boundaries that may change after coordinate perturbation. All other
    /// [`TdsError`] variants represent structural bugs that perturbation cannot fix.
    const fn is_tds_error_retryable(tds_err: &TdsError) -> bool {
        matches!(
            tds_err,
            TdsError::Geometric { source: _ }
                | TdsError::OrientationViolation { .. }
                | TdsError::FacetSharingViolation { .. }
        )
    }

    /// Check whether a compact TDS validation summary is perturbation-retryable.
    const fn is_tds_validation_failure_retryable(err: &TdsValidationFailure) -> bool {
        matches!(
            err,
            TdsValidationFailure::Geometric { .. }
                | TdsValidationFailure::OrientationViolation { .. }
                | TdsValidationFailure::FacetSharingViolation { .. }
        )
    }

    /// Check whether a cavity-filling failure is safe to retry after rollback.
    fn is_cavity_filling_error_retryable(err: &CavityFillingError) -> bool {
        match err {
            CavityFillingError::InvalidFacetSharingAfterRepair { .. } => true,
            CavityFillingError::SimplexInsertion { reason } => match reason {
                TdsConstructionFailure::Validation { reason } => {
                    Self::is_tds_validation_failure_retryable(reason)
                }
                TdsConstructionFailure::DuplicateUuid { .. } => false,
            },
            CavityFillingError::InitialSimplexConstruction { reason } => match reason {
                InitialSimplexConstructionError::TdsValidation { source } => {
                    Self::is_tds_validation_failure_retryable(source)
                }
                InitialSimplexConstructionError::GeometricDegeneracy { .. } => true,
                InitialSimplexConstructionError::DuplicateUuid { .. }
                | InitialSimplexConstructionError::FailedToCreateSimplex { .. }
                | InitialSimplexConstructionError::OrientationBookkeeping { .. }
                | InitialSimplexConstructionError::InsufficientVertices { .. }
                | InitialSimplexConstructionError::ExcessVertices { .. }
                | InitialSimplexConstructionError::OrientationPredicate { .. }
                | InitialSimplexConstructionError::InternalInconsistency { .. }
                | InitialSimplexConstructionError::DuplicateCoordinates { .. }
                | InitialSimplexConstructionError::LocalRepairBudgetExceeded { .. }
                | InitialSimplexConstructionError::UnsupportedPeriodicDimension { .. }
                | InitialSimplexConstructionError::UnexpectedPeriodicImage { .. }
                | InitialSimplexConstructionError::UnexpectedPeriodicQuotient { .. } => false,
                InitialSimplexConstructionError::UnexpectedInsertionStage { reason } => {
                    Self::can_retry_initial_simplex_stage(reason)
                }
            },
            CavityFillingError::NeighborRebuild { reason } => match reason {
                NeighborRebuildError::NonManifoldTopology { .. } => true,
                NeighborRebuildError::TopologyValidation { reason } => {
                    Self::is_tds_validation_failure_retryable(reason)
                }
                NeighborRebuildError::Unexpected { source } => source.is_retryable(),
                NeighborRebuildError::Wiring { .. } => false,
            },
            CavityFillingError::MissingBoundarySimplex { .. }
            | CavityFillingError::FacetRepairStalled { .. }
            | CavityFillingError::MissingInsertedVertex { .. }
            | CavityFillingError::WrongSimplexArity { .. }
            | CavityFillingError::InvalidFacetIndex { .. }
            | CavityFillingError::SimplexCreation { .. }
            | CavityFillingError::RebuiltVertexMissing { .. }
            | CavityFillingError::EmptyConflictRegion { .. }
            | CavityFillingError::EmptyBoundary { .. }
            | CavityFillingError::BoundarySimplexCountMismatch { .. }
            | CavityFillingError::PerturbationScaleConversion { .. }
            | CavityFillingError::UnsupportedDegenerateLocation { .. }
            | CavityFillingError::PeriodicOffsetOutOfRange { .. }
            | CavityFillingError::EmptyFanTriangulation
            | CavityFillingError::LocalFacetQualityEvaluation { .. }
            | CavityFillingError::LocalFacetNonFiniteQuality { .. } => false,
        }
    }

    /// Check whether an insertion-stage error that escaped bootstrap construction is retryable.
    fn can_retry_initial_simplex_stage(err: &InitialSimplexUnexpectedInsertionStage) -> bool {
        match err {
            InitialSimplexUnexpectedInsertionStage::CavityFilling { source } => {
                Self::is_cavity_filling_error_retryable(source)
            }
            InitialSimplexUnexpectedInsertionStage::ConflictRegion { source } => {
                source.is_boundary_degeneracy()
            }
            InitialSimplexUnexpectedInsertionStage::NonManifoldTopology { .. } => true,
            InitialSimplexUnexpectedInsertionStage::HullExtension { reason } => {
                reason.is_retryable()
            }
            InitialSimplexUnexpectedInsertionStage::TopologyValidation { source, .. } => {
                Self::is_level3_error_retryable(source)
            }
            InitialSimplexUnexpectedInsertionStage::FinalTopologyValidation { source, .. } => {
                Self::is_invariant_error_retryable(source.as_ref())
            }
            InitialSimplexUnexpectedInsertionStage::NeighborWiring { .. }
            | InitialSimplexUnexpectedInsertionStage::PerturbedCoordinateInvalid { .. }
            | InitialSimplexUnexpectedInsertionStage::OrientationCanonicalization { .. }
            | InitialSimplexUnexpectedInsertionStage::Location { .. }
            | InitialSimplexUnexpectedInsertionStage::RealizationValidation { .. }
            | InitialSimplexUnexpectedInsertionStage::SpatialIndexConstruction { .. } => false,
        }
    }

    /// Check whether a final validation error is perturbation-retryable.
    fn is_invariant_error_retryable(err: &InvariantError) -> bool {
        match err {
            InvariantError::Tds { source } => matches!(
                TdsErrorKind::from(source),
                TdsErrorKind::Geometric
                    | TdsErrorKind::OrientationViolation
                    | TdsErrorKind::FacetSharingViolation
            ),
            InvariantError::Triangulation { source } => matches!(
                TriangulationValidationErrorKind::from(source),
                TriangulationValidationErrorKind::ManifoldFacetMultiplicity
                    | TriangulationValidationErrorKind::BoundaryRidgeMultiplicity
                    | TriangulationValidationErrorKind::RidgeLinkNotManifold
                    | TriangulationValidationErrorKind::VertexLinkNotManifold
                    | TriangulationValidationErrorKind::OrientationPromotionNonConvergence
                    | TriangulationValidationErrorKind::IsolatedVertex
            ),
            InvariantError::Realization { source: _ } | InvariantError::Delaunay { source: _ } => {
                false
            }
        }
    }

    /// Check whether a Level 3 (Triangulation) validation error is geometry-related (retryable).
    const fn is_level3_error_retryable(err: &TriangulationValidationError) -> bool {
        match err {
            // Geometry-related topology violations: a near-degenerate insertion can create
            // non-manifold facets, broken links, or boundary violations that perturbation
            // may resolve.
            //
            // `IsolatedVertex` is retryable because a geometrically-sensitive conflict
            // region can leave a pre-existing vertex with no incident simplices; perturbing
            // coordinates changes the conflict region and can avoid stranding the vertex.
            TriangulationValidationError::ManifoldFacetMultiplicity { .. }
            | TriangulationValidationError::BoundaryRidgeMultiplicity { .. }
            | TriangulationValidationError::RidgeLinkNotManifold { .. }
            | TriangulationValidationError::VertexLinkNotManifold { .. }
            | TriangulationValidationError::OrientationPromotionNonConvergence { .. }
            | TriangulationValidationError::IsolatedVertex { .. } => true,
            // Structural invariant violations are not expected to be corrected by a
            // coordinate perturbation retry.
            TriangulationValidationError::BoundaryFacetInClosedTopology { .. }
            | TriangulationValidationError::PeriodicIdentificationInNonPeriodicTopology {
                ..
            }
            | TriangulationValidationError::RidgeNotFound { .. }
            | TriangulationValidationError::InvalidRidgeStar { .. }
            | TriangulationValidationError::HighDimensionalVertexLinkUnproven { .. }
            | TriangulationValidationError::NonOrientable { .. }
            | TriangulationValidationError::EulerCharacteristicMismatch { .. }
            | TriangulationValidationError::EulerCharacteristicOutOfRange { .. }
            | TriangulationValidationError::Disconnected { .. } => false,
        }
    }
}

/// Fills a caller-validated replacement cavity with prechecked topology insertion.
///
/// Each boundary facet becomes the base of a new (D+1)-simplex with the new vertex as apex.
///
/// # Arguments
/// - `tds` - Mutable triangulation data structure
/// - `new_vertex_key` - Key of the newly inserted vertex
/// - `boundary_facets` - Facets forming the cavity boundary
///
/// # Returns
/// Buffer of newly created simplex keys
///
/// # Errors
///
/// Returns [`InsertionError`] if the cavity cannot be expanded into valid new
/// simplices. Recoverable causes include:
/// - `new_vertex_key` does not identify a vertex in `tds`.
/// - A boundary [`FacetHandle`] references a missing simplex or an invalid facet
///   index.
/// - A boundary simplex has the wrong vertex count for dimension `D`.
/// - Boundary facets imply duplicate or non-manifold replacement simplices.
/// - Geometric orientation checks fail while canonicalizing the new simplices.
/// - Simplex insertion into the underlying [`Tds`] fails.
///
/// # Partial Mutation on Error
///
/// **IMPORTANT**: If this function returns an error, the TDS may be left in a
/// partially updated state with some new simplices already inserted. This function
/// does NOT rollback simplices created before the error occurred.
///
/// This behavior is intentional for performance reasons (avoiding double validation)
/// and is safe because:
/// - This function is only called during vertex insertion operations
/// - If insertion fails, the entire triangulation is typically discarded
/// - Callers should not attempt to use or recover a triangulation after
///   receiving an error from this function
///
/// If you need transactional semantics (all-or-nothing insertion), you must
/// implement rollback logic at a higher level by cloning the TDS before calling
/// this function.
///
/// **Note (Debug Builds)**: In debug builds, this function checks for duplicate
/// boundary facets and logs warnings if found. Duplicate facets will create
/// overlapping simplices, which will be detected and repaired by subsequent topology
/// validation passes through the owner-bound local-facet repair workflow.
pub(crate) fn fill_cavity_replacing_simplices<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    new_vertex_key: VertexKey,
    boundary_facets: &[FacetHandle],
) -> Result<SimplexKeyBuffer, InsertionError> {
    fill_cavity_impl(tds, new_vertex_key, boundary_facets)
}

/// Fills a caller-validated cavity without per-simplex global insertion scans.
fn fill_cavity_with_prechecked_topology<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    new_vertex_key: VertexKey,
    boundary_facets: &[FacetHandle],
) -> Result<SimplexKeyBuffer, InsertionError> {
    fill_cavity_impl(tds, new_vertex_key, boundary_facets)
}

#[cfg(debug_assertions)]
struct CavityTrace {
    duplicate_facets: bool,
    ridge_counts: bool,
    ridge_vertices: bool,
}

#[cfg(debug_assertions)]
impl CavityTrace {
    fn current() -> Self {
        let duplicate_facets = diagnostic_events_enabled!(
            "delaunay::cavity",
            Level::TRACE,
            [boundary_facets],
            [duplicate_facets],
            [facet_hash, instances, handles],
        );
        let ridge_vertices = tracing::event_enabled!(
            target: "delaunay::cavity", Level::TRACE,
            message, ridge_hash, ridge_count, ridge_vertices,
        );
        let ridge_counts = ridge_vertices
            || tracing::event_enabled!(
                target: "delaunay::cavity", Level::TRACE,
                message, boundary_facets, ridge_boundary, ridge_internal, ridge_over_shared,
            );
        Self {
            duplicate_facets,
            ridge_counts,
            ridge_vertices,
        }
    }
}

/// Shared cavity-fill implementation for caller-validated replacement insertions.
#[expect(
    clippy::too_many_lines,
    reason = "Cavity filling includes detailed debug instrumentation and error handling"
)]
fn fill_cavity_impl<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    new_vertex_key: VertexKey,
    boundary_facets: &[FacetHandle],
) -> Result<SimplexKeyBuffer, InsertionError> {
    if !tds.contains_vertex_key(new_vertex_key) {
        return Err(CavityFillingError::MissingInsertedVertex {
            vertex_key: new_vertex_key,
        }
        .into());
    }

    #[cfg(debug_assertions)]
    let trace = CavityTrace::current();
    #[cfg(debug_assertions)]
    if trace.duplicate_facets {
        // Check for duplicate boundary facets
        let mut seen_facets: FastHashMap<u64, (usize, Vec<FacetHandle>)> = FastHashMap::default();
        let mut duplicate_count = 0_usize;
        for facet_handle in boundary_facets {
            if let Some(boundary_simplex) = tds.simplex(facet_handle.simplex_key()) {
                let facet_idx = usize::from(facet_handle.facet_index());
                let mut facet_vkeys = SmallBuffer::<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>::new();
                for (i, &vertex_key) in boundary_simplex.vertices().iter().enumerate() {
                    if i != facet_idx {
                        facet_vkeys.push(vertex_key);
                    }
                }
                facet_vkeys.sort_unstable();
                let facet_hash = facet_hash_from_sorted_vertices(&facet_vkeys);
                let (count, sample) = seen_facets.entry(facet_hash).or_default();
                *count += 1;
                duplicate_count += usize::from(*count == 2);
                if sample.len() < RIDGE_SAMPLE_LIMIT {
                    sample.push(*facet_handle);
                }
            }
        }
        if duplicate_count == 0 {
            tracing::trace!(target: "delaunay::cavity",
                boundary_facets = boundary_facets.len(),
                "fill_cavity: no duplicate boundary facet hashes"
            );
        } else {
            tracing::trace!(target: "delaunay::cavity",
                duplicate_facets = duplicate_count,
                "fill_cavity: duplicate boundary facets will create overlapping simplices"
            );
            for (hash, (instances, handles)) in seen_facets
                .iter()
                .filter(|(_, (count, _))| *count > 1)
                .take(RIDGE_SAMPLE_LIMIT)
            {
                tracing::trace!(target: "delaunay::cavity",
                    facet_hash = *hash,
                    instances = *instances,
                    handles = ?handles,
                    "fill_cavity: duplicate boundary facet"
                );
            }
        }
    }

    #[cfg(debug_assertions)]
    if trace.ridge_counts {
        let mut ridge_counts: FastHashMap<u64, usize> = FastHashMap::default();
        let mut ridge_vertices_map: FastHashMap<u64, VertexKeyBuffer> = FastHashMap::default();

        for facet_handle in boundary_facets {
            let Some(boundary_simplex) = tds.simplex(facet_handle.simplex_key()) else {
                continue;
            };
            let facet_idx = usize::from(facet_handle.facet_index());
            let mut facet_vkeys = SmallBuffer::<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>::new();
            for (i, &vertex_key) in boundary_simplex.vertices().iter().enumerate() {
                if i != facet_idx {
                    facet_vkeys.push(vertex_key);
                }
            }

            if facet_vkeys.len() < 2 {
                continue;
            }

            for omit in 0..facet_vkeys.len() {
                let mut ridge_vertices =
                    SmallBuffer::<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>::new();
                for (j, &vkey) in facet_vkeys.iter().enumerate() {
                    if j != omit {
                        ridge_vertices.push(vkey);
                    }
                }
                ridge_vertices.sort_unstable();
                let ridge_hash = facet_hash_from_sorted_vertices(&ridge_vertices);
                *ridge_counts.entry(ridge_hash).or_insert(0) += 1;
                if trace.ridge_vertices {
                    ridge_vertices_map
                        .entry(ridge_hash)
                        .or_insert_with(|| ridge_vertices.iter().copied().collect());
                }
            }
        }

        let mut ridge_boundary = 0usize;
        let mut ridge_internal = 0usize;
        let mut ridge_over_shared = 0usize;
        for count in ridge_counts.values() {
            match *count {
                1 => ridge_boundary += 1,
                2 => ridge_internal += 1,
                _ => ridge_over_shared += 1,
            }
        }

        tracing::trace!(target: "delaunay::cavity",
            boundary_facets = boundary_facets.len(),
            ridge_boundary,
            ridge_internal,
            ridge_over_shared,
            "fill_cavity: boundary ridge incidence summary"
        );

        if trace.ridge_vertices && ridge_over_shared > 0 {
            let mut logged = 0usize;
            for (&ridge_hash, &count) in &ridge_counts {
                if count <= 2 {
                    continue;
                }
                if logged >= 10 {
                    break;
                }
                tracing::trace!(target: "delaunay::cavity",
                    ridge_hash,
                    ridge_count = count,
                    ridge_vertices = ?ridge_vertices_map.get(&ridge_hash),
                    "fill_cavity: ridge shared by >2 boundary facets"
                );
                logged += 1;
            }
        }
    }

    let mut new_simplices = SimplexKeyBuffer::new();

    for facet_handle in boundary_facets {
        let boundary_simplex = tds.simplex(facet_handle.simplex_key()).ok_or_else(|| {
            #[cfg(debug_assertions)]
            tracing::trace!(target: "delaunay::cavity",
                simplex_key = ?facet_handle.simplex_key(),
                "fill_cavity: missing boundary simplex"
            );
            CavityFillingError::MissingBoundarySimplex {
                simplex_key: facet_handle.simplex_key(),
            }
        })?;

        // Validate boundary simplex has correct dimensionality (D+1 vertices)
        if boundary_simplex.number_of_vertices() != D + 1 {
            return Err(CavityFillingError::WrongSimplexArity {
                simplex_key: facet_handle.simplex_key(),
                actual: boundary_simplex.number_of_vertices(),
                expected: D + 1,
            }
            .into());
        }

        let facet_idx = usize::from(facet_handle.facet_index());
        if facet_idx >= boundary_simplex.number_of_vertices() {
            return Err(CavityFillingError::InvalidFacetIndex {
                simplex_key: facet_handle.simplex_key(),
                facet_index: facet_idx,
                vertex_count: boundary_simplex.number_of_vertices(),
            }
            .into());
        }
        let mut new_simplex_vertices =
            SmallBuffer::<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>::new();

        // Get vertices of the facet (all except the opposite vertex)
        for (i, &vertex_key) in boundary_simplex.vertices().iter().enumerate() {
            if i != facet_idx {
                new_simplex_vertices.push(vertex_key);
            }
        }

        // Add the new vertex as the apex
        new_simplex_vertices.push(new_vertex_key);

        // The facet order copied above matches the boundary-simplex facet order.
        // For coherent orientation across that shared facet, odd permutation is required
        // exactly when (facet_idx + apex_idx) is even (apex_idx = D).
        let expected_odd_permutation = (facet_idx + D).is_multiple_of(2);
        if expected_odd_permutation && D >= 2 {
            new_simplex_vertices.swap(0, 1);
        }

        // Create and insert the new simplex
        let new_simplex =
            Simplex::try_new(new_simplex_vertices).map_err(CavityFillingError::from)?;
        let simplex_key = tds
            .insert_simplex_with_prechecked_topology(new_simplex)
            .map_err(CavityFillingError::from)?;

        // Preserve the actual wiring decision without replaying an orientation predicate.
        #[cfg(debug_assertions)]
        tracing::trace!(target: "delaunay::cavity",
            ?simplex_key,
            vertex_keys = ?tds.simplex(simplex_key).map(Simplex::vertices),
            swapped = expected_odd_permutation && D >= 2,
            source_boundary_simplex = ?facet_handle.simplex_key(),
            source_facet_index = facet_idx,
            "fill_cavity: created simplex provenance"
        );

        new_simplices.push(simplex_key);
    }

    if boundary_facets.len() != new_simplices.len() {
        return Err(CavityFillingError::BoundarySimplexCountMismatch {
            boundary_facet_count: boundary_facets.len(),
            new_simplex_count: new_simplices.len(),
        }
        .into());
    }

    Ok(new_simplices)
}

#[cfg(debug_assertions)]
fn trace_cavity_neighbor_symmetry<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    new_simplices: &[SimplexKey],
) {
    if diagnostic_events_enabled!(
        "delaunay::neighbors",
        Level::TRACE,
        [simplex, facet_idx, neighbor],
        [simplex, facet_idx, neighbor, mirror_idx, neighbor_back],
        [mismatches],
    ) {
        let mut mismatches = 0usize;
        for &simplex_key in new_simplices {
            let Some(simplex) = tds.simplex(simplex_key) else {
                continue;
            };
            let Some(neighbors) = simplex.neighbor_keys() else {
                continue;
            };
            for (facet_idx, neighbor_opt) in neighbors.enumerate() {
                let Some(neighbor_key) = neighbor_opt else {
                    continue;
                };
                let Some(neighbor_simplex) = tds.simplex(neighbor_key) else {
                    continue;
                };
                let Ok(mirror_idx) = Tds::<U, V, D>::orientation_mirror_facet_index(
                    simplex,
                    facet_idx,
                    neighbor_simplex,
                    "cavity neighbor trace",
                ) else {
                    mismatches += 1;
                    tracing::trace!(target: "delaunay::neighbors",
                        simplex = ?simplex_key,
                        facet_idx,
                        neighbor = ?neighbor_key,
                        "wire_cavity_neighbors: missing mirror facet index"
                    );
                    continue;
                };
                let neighbor_back = neighbor_simplex.neighbor_key(mirror_idx).flatten();
                if neighbor_back != Some(simplex_key) {
                    mismatches += 1;
                    tracing::trace!(target: "delaunay::neighbors",
                        simplex = ?simplex_key,
                        facet_idx,
                        neighbor = ?neighbor_key,
                        mirror_idx,
                        neighbor_back = ?neighbor_back,
                        "wire_cavity_neighbors: asymmetric neighbor pointer"
                    );
                }
            }
        }

        tracing::trace!(target: "delaunay::neighbors",
            mismatches,
            "wire_cavity_neighbors: neighbor symmetry check complete"
        );
    }
}

/// Wire neighbor relationships for newly created cavity simplices.
///
/// This function wires:
/// - **Internal facets** between newly created simplices (new↔new)
/// - **Boundary facets** between a new simplex and an existing simplex, using caller-supplied
///   external facet handles (new↔existing)
///
/// The design goal is to keep wiring **local**: callers provide the small set of
/// existing facets that bound the cavity/horizon, avoiding an O(#simplices) global scan.
///
/// The algorithm:
/// 1. Index all facets of `new_simplices` by a canonical facet hash (sorted vertex keys)
/// 2. For each `external_facet`, add it to the facet hash entry *only* if the entry
///    currently has exactly 1 incident simplex (i.e., a new-simplex boundary facet)
/// 3. Wire mutual neighbor relationships for facet-hash entries with exactly 2 incidents
///
/// # Arguments
/// - `tds` - Mutable triangulation data structure
/// - `new_simplices` - Keys of newly created simplices
/// - `external_facets` - Facets on existing simplices that should be glued to the new simplices
/// - `conflict_simplices` - Optional set of simplices being removed (for debug classification only)
///
/// # Returns
/// Ok(()) if wiring succeeds
///
/// # Errors
/// Returns error if neighbor wiring fails or simplices cannot be found.
///
#[expect(
    clippy::too_many_lines,
    reason = "Neighbor wiring keeps cohesive logic and debug accounting together"
)]
pub(crate) fn wire_cavity_neighbors<U, V, const D: usize, I>(
    tds: &mut Tds<U, V, D>,
    new_simplices: &SimplexKeyBuffer,
    external_facets: I,
    conflict_simplices: Option<&SimplexKeyBuffer>,
) -> Result<(), InsertionError>
where
    I: IntoIterator<Item = FacetHandle>,
{
    type FacetIncidents = SmallBuffer<(SimplexKey, u8), 2>;
    type FacetMap = FastHashMap<u64, FacetIncidents>;
    let mut facet_map: FacetMap = FastHashMap::default();

    // `conflict_simplices` is used only for debug instrumentation, but CI also compiles in
    // release mode with `-D warnings`.
    #[cfg(not(debug_assertions))]
    let _conflict_simplices = conflict_simplices;

    // Index all facets of new simplices.
    for &simplex_key in new_simplices {
        let simplex = tds
            .simplex(simplex_key)
            .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;
        let vertex_count = simplex.number_of_vertices();
        ensure_neighbor_wiring_simplex_arity::<D>(simplex_key, vertex_count)?;

        for facet_idx in 0..vertex_count {
            let facet_key = facet_hash_for_simplex(simplex, facet_idx);

            let facet_idx_u8 =
                u8::try_from(facet_idx).map_err(|_| NeighborWiringError::FacetIndexOverflow {
                    facet_index: facet_idx,
                    max: u8::MAX,
                })?;

            facet_map
                .entry(facet_key)
                .or_default()
                .push((simplex_key, facet_idx_u8));
        }
    }

    // Index caller-supplied external facets (existing simplices) that should glue to
    // new-simplex boundary facets.
    for external in external_facets {
        let simplex_key = external.simplex_key();
        let facet_idx = usize::from(external.facet_index());

        let simplex = tds
            .simplex(simplex_key)
            .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;

        if facet_idx >= simplex.number_of_vertices() {
            return Err(NeighborWiringError::InvalidFacetIndex {
                simplex_key,
                facet_index: facet_idx,
                vertex_count: simplex.number_of_vertices(),
            }
            .into());
        }

        let facet_key = facet_hash_for_simplex(simplex, facet_idx);

        let Some(incidents) = facet_map.get_mut(&facet_key) else {
            return Err(NeighborWiringError::ExternalFacetNotFound {
                simplex_key,
                facet_index: external.facet_index(),
                facet_hash: facet_key,
            }
            .into());
        };

        // Only glue to boundary facets (len == 1). If len >= 2, the facet is already
        // shared by multiple new simplices (internal). Adding an external simplex would create
        // a non-manifold facet shared by 3+ simplices.
        if incidents.len() == 1 {
            incidents.push((simplex_key, external.facet_index()));
        } else {
            return Err(NeighborWiringError::ExternalFacetAlreadyShared {
                simplex_key,
                facet_index: external.facet_index(),
                facet_hash: facet_key,
                existing_incidents: incidents.len(),
            }
            .into());
        }
    }

    // Wire all matching facets (both internal and external).
    // Two simplices share a facet if they have the same facet key.
    for (facet_key, simplices) in &facet_map {
        if simplices.len() == 2 {
            let (c1, idx1) = simplices[0];
            let (c2, idx2) = simplices[1];

            set_neighbor(tds, c1, idx1, Some(c2))?;
            set_neighbor(tds, c2, idx2, Some(c1))?;
        } else if simplices.len() > 2 {
            #[cfg(debug_assertions)]
            {
                let sample = &simplices[..simplices.len().min(RIDGE_SAMPLE_LIMIT)];
                let simplex_types = || {
                    sample
                        .iter()
                        .map(|(ck, _)| {
                            if new_simplices.contains(ck) {
                                format!("NEW:{ck:?}")
                            } else if conflict_simplices.is_some_and(|keys| keys.contains(ck)) {
                                format!("CONFLICT:{ck:?}")
                            } else {
                                format!("EXISTING:{ck:?}")
                            }
                        })
                        .collect::<Vec<_>>()
                };
                tracing::warn!(target: "delaunay::cavity", facet_hash = *facet_key,
                    simplex_count = simplices.len(),
                    "wire_cavity_neighbors: non-manifold facet shared by >2 simplices");
                tracing::trace!(target: "delaunay::cavity",
                    facet_hash = *facet_key,
                    simplex_count = simplices.len(),
                    simplices = ?sample,
                    simplex_types = ?deferred_debug(simplex_types),
                    omitted = simplices.len() - sample.len(),
                    "wire_cavity_neighbors: facet shared by >2 simplices in map"
                );
            }
            return Err(InsertionError::NonManifoldTopology {
                facet_hash: *facet_key,
                simplex_count: simplices.len(),
            });
        }
        // simplices.len() == 1 means it's a boundary facet (no neighbor)
    }

    #[cfg(debug_assertions)]
    if tracing::event_enabled!(
        target: "delaunay::cavity", Level::TRACE,
        message, new_simplices, conflict_simplices, internal_facets, boundary_facets, over_shared_facets,
    ) {
        let mut boundary_facets = 0usize;
        let mut internal_facets = 0usize;
        let mut over_shared_facets = 0usize;
        for simplices in facet_map.values() {
            match simplices.len() {
                1 => boundary_facets += 1,
                2 => internal_facets += 1,
                _ => over_shared_facets += 1,
            }
        }
        tracing::trace!(target: "delaunay::cavity",
            new_simplices = new_simplices.len(),
            conflict_simplices = conflict_simplices.map_or(0, SimplexKeyBuffer::len),
            internal_facets,
            boundary_facets,
            over_shared_facets,
            "wire_cavity_neighbors: facet summary"
        );
    }

    #[cfg(debug_assertions)]
    trace_cavity_neighbor_symmetry(tds, new_simplices);

    #[cfg(debug_assertions)]
    let trace_anomalies = tracing::event_enabled!(
        target: "delaunay::ridge_link", Level::TRACE,
        message, neighbor_conflict, neighbor_missing, anomaly_samples,
    );
    #[cfg(debug_assertions)]
    if trace_anomalies
        || tracing::event_enabled!(
            target: "delaunay::ridge_link", Level::TRACE,
            message, new_simplices, total_slots, neighbor_new, neighbor_existing,
            neighbor_conflict, neighbor_missing, neighbor_none,
        )
    {
        let conflict_set: FastHashSet<SimplexKey> =
            conflict_simplices.map_or_default(|simplices| simplices.iter().copied().collect());
        let new_simplices_set: FastHashSet<SimplexKey> = new_simplices.iter().copied().collect();
        let mut total_slots = 0usize;
        let mut neighbor_new = 0usize;
        let mut neighbor_existing = 0usize;
        let mut neighbor_conflict = 0usize;
        let mut neighbor_missing = 0usize;
        let mut neighbor_none = 0usize;
        let mut anomaly_samples: Vec<(SimplexKey, usize, Option<SimplexKey>, String)> = Vec::new();

        for &simplex_key in new_simplices {
            let Some(simplex) = tds.simplex(simplex_key) else {
                continue;
            };

            let vertex_count = simplex.number_of_vertices();
            total_slots = total_slots.saturating_add(vertex_count);

            let Some(neighbors) = simplex.neighbor_keys() else {
                neighbor_none = neighbor_none.saturating_add(vertex_count);
                continue;
            };

            for (facet_idx, neighbor_opt) in neighbors.enumerate() {
                match neighbor_opt {
                    None => {
                        neighbor_none = neighbor_none.saturating_add(1);
                    }
                    Some(neighbor_key) => {
                        if new_simplices_set.contains(&neighbor_key) {
                            neighbor_new = neighbor_new.saturating_add(1);
                        } else if conflict_set.contains(&neighbor_key) {
                            neighbor_conflict = neighbor_conflict.saturating_add(1);
                            if trace_anomalies && anomaly_samples.len() < 10 {
                                anomaly_samples.push((
                                    simplex_key,
                                    facet_idx,
                                    Some(neighbor_key),
                                    "CONFLICT".to_string(),
                                ));
                            }
                        } else if tds.contains_simplex(neighbor_key) {
                            neighbor_existing = neighbor_existing.saturating_add(1);
                        } else {
                            neighbor_missing = neighbor_missing.saturating_add(1);
                            if trace_anomalies && anomaly_samples.len() < 10 {
                                anomaly_samples.push((
                                    simplex_key,
                                    facet_idx,
                                    Some(neighbor_key),
                                    "MISSING".to_string(),
                                ));
                            }
                        }
                    }
                }
            }
        }

        tracing::trace!(target: "delaunay::ridge_link",
            new_simplices = new_simplices.len(),
            total_slots,
            neighbor_new,
            neighbor_existing,
            neighbor_conflict,
            neighbor_missing,
            neighbor_none,
            "wire_cavity_neighbors: new-simplex neighbor classification summary"
        );

        if neighbor_conflict > 0 || neighbor_missing > 0 {
            tracing::trace!(target: "delaunay::ridge_link",
                neighbor_conflict,
                neighbor_missing,
                anomaly_samples = ?anomaly_samples,
                "wire_cavity_neighbors: unexpected neighbor classifications for new simplices"
            );
        }
    }

    Ok(())
}

/// Collect facets on existing (non-internal) simplices that share a facet with the internal boundary.
///
/// Given:
/// - `internal_simplices`: a set of simplices that will be removed/replaced
/// - `boundary_facets`: facet handles on *internal* simplices that lie on the boundary of that set
///
/// This returns facet handles on *external* simplices (neighbors of `internal_simplices`) whose facet
/// vertex sets match one of the boundary facets.
///
/// This is used to wire new simplices to the pre-existing triangulation without performing a global
/// scan over all simplices.
pub(crate) fn external_facets_for_boundary<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    internal_simplices: &SimplexKeyBuffer,
    boundary_facets: &[FacetHandle],
) -> Result<SmallBuffer<FacetHandle, 64>, InsertionError> {
    if internal_simplices.is_empty() || boundary_facets.is_empty() {
        return Ok(SmallBuffer::new());
    }

    let internal_set: FastHashSet<SimplexKey> = internal_simplices.iter().copied().collect();

    // Hashes of boundary facets on internal simplices.
    let mut boundary_hashes: FastHashSet<u64> = FastHashSet::default();
    for &facet in boundary_facets {
        let simplex_key = facet.simplex_key();
        let facet_idx = usize::from(facet.facet_index());

        let simplex = tds
            .simplex(simplex_key)
            .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;

        if facet_idx >= simplex.number_of_vertices() {
            return Err(NeighborWiringError::InvalidFacetIndex {
                simplex_key,
                facet_index: facet_idx,
                vertex_count: simplex.number_of_vertices(),
            }
            .into());
        }

        boundary_hashes.insert(facet_hash_for_simplex(simplex, facet_idx));
    }

    // Candidate external simplices are those reachable via neighbor pointers from the internal set.
    let mut candidate_simplices: FastHashSet<SimplexKey> = FastHashSet::default();
    for &simplex_key in internal_simplices {
        let simplex = tds
            .simplex(simplex_key)
            .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;
        let Some(neighbors) = simplex.neighbor_keys() else {
            continue;
        };

        for neighbor_opt in neighbors {
            let Some(neighbor_key) = neighbor_opt else {
                continue;
            };
            if !internal_set.contains(&neighbor_key) {
                candidate_simplices.insert(neighbor_key);
            }
        }
    }

    let mut external_facets: SmallBuffer<FacetHandle, 64> = SmallBuffer::new();

    for &simplex_key in &candidate_simplices {
        let simplex = tds
            .simplex(simplex_key)
            .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;

        for facet_idx in 0..simplex.number_of_vertices() {
            let facet_hash = facet_hash_for_simplex(simplex, facet_idx);

            if !boundary_hashes.contains(&facet_hash) {
                continue;
            }

            let facet_idx_u8 =
                u8::try_from(facet_idx).map_err(|_| NeighborWiringError::FacetIndexOverflow {
                    facet_index: facet_idx,
                    max: u8::MAX,
                })?;
            external_facets.push(FacetHandle::from_validated(simplex_key, facet_idx_u8));
        }
    }

    Ok(external_facets)
}

/// Helper: Set a single neighbor relationship
fn set_neighbor<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    simplex_key: SimplexKey,
    facet_idx: u8,
    neighbor: Option<SimplexKey>,
) -> Result<(), InsertionError> {
    let simplex = tds
        .simplex(simplex_key)
        .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;
    let facet_idx = usize::from(facet_idx);
    if facet_idx >= simplex.number_of_vertices() {
        return Err(NeighborWiringError::InvalidFacetIndex {
            simplex_key,
            facet_index: facet_idx,
            vertex_count: simplex.number_of_vertices(),
        }
        .into());
    }

    tds.stage_neighbor_slot_for_topology_candidate(simplex_key, facet_idx, neighbor)
        .map_err(TdsError::from)?;
    Ok(())
}

/// Hash a facet from sorted vertex keys.
///
/// Uses [`FastHasher`] for deterministic hashing consistent with other
/// internal collections ([`FastHashMap`], [`FastHashSet`]).
fn facet_hash_from_sorted_vertices(sorted_vkeys: &[VertexKey]) -> u64 {
    let mut hasher = FastHasher::default();
    for &vkey in sorted_vkeys {
        vkey.hash(&mut hasher);
    }
    hasher.finish()
}

/// Compute a canonical hash for one simplex facet so local repair can match
/// newly exposed facets without scanning the full triangulation.
fn facet_hash_for_simplex<V, const D: usize>(simplex: &Simplex<V, D>, facet_idx: usize) -> u64 {
    if let Some(offsets) = simplex.periodic_vertex_offsets() {
        // Uniform translations and omitted offsets both use the ordinary
        // zero-frame hash. Only relative shifts distinguish parallel facets.
        let mut face = offsets.iter().enumerate().filter(|(i, _)| *i != facet_idx);
        if let Some((_, anchor)) = face.next()
            && face.any(|(_, offset)| offset != anchor)
        {
            return simplex_face_key(
                simplex,
                (0..simplex.number_of_vertices()).filter(|&i| i != facet_idx),
            );
        }
    }
    let mut facet_vkeys = SmallBuffer::<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>::new();
    for (i, &vkey) in simplex.vertices().iter().enumerate() {
        if i != facet_idx {
            facet_vkeys.push(vkey);
        }
    }
    facet_vkeys.sort_unstable();
    facet_hash_from_sorted_vertices(&facet_vkeys)
}

/// Return whether `neighbor_key` is the simplex incident across `simplex`'s `facet_idx`.
fn neighbor_slot_points_across_facet<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex: &Simplex<V, D>,
    facet_idx: usize,
    neighbor_key: SimplexKey,
) -> bool {
    tds.simplex(neighbor_key).is_some_and(|neighbor_simplex| {
        if simplex.periodic_vertex_offsets().is_some()
            || neighbor_simplex.periodic_vertex_offsets().is_some()
        {
            return Tds::<U, V, D>::orientation_mirror_facet_index(
                simplex,
                facet_idx,
                neighbor_simplex,
                "local neighbor repair",
            )
            .is_ok();
        }
        simplex
            .mirror_facet_index(facet_idx, neighbor_simplex)
            .is_some()
    })
}

/// Repair neighbor pointers for a locally affected simplex set.
///
/// This is the cold-path counterpart to a full neighbor rebuild. It avoids a
/// triangulation-wide facet scan after a small repair removes simplices by:
/// - seeding the affected set from `seeds` and `optional_external_simplices`,
/// - adding one-hop neighbors reachable through current pointers,
/// - building facet incidence only for that affected set, and
/// - filling only empty, dangling, or facet-incompatible neighbor slots that can be matched locally.
///
/// Existing valid neighbor pointers are preserved, including pointers into simplices outside
/// the affected set.
///
/// This helper is intentionally scoped: it only considers `seeds`,
/// `optional_external_simplices`, and one-hop neighbors reachable from those simplices.
/// Damage outside that local region is ignored. Run validation after local
/// repair when the affected region is not known precisely.
///
/// # Arguments
///
/// - `tds` - triangulation data structure whose neighbor slots may be repaired.
/// - `seeds` - simplices that mark the local region touched by cavity repair.
/// - `optional_external_simplices` - outside simplices that share facets with the repaired region.
///
/// # Returns
///
/// `Ok(n)` where `n` is the number of neighbor-pointer slots whose values changed.
///
/// # Errors
///
/// Returns [`InsertionError::NeighborWiring`] if an affected simplex is malformed, a facet index
/// cannot fit in `u8`, or local validation finds a dangling or asymmetric neighbor
/// pointer. Returns [`InsertionError::NonManifoldTopology`] if local facet incidence has more
/// than two incident simplices for one facet.
///
#[expect(
    clippy::too_many_lines,
    reason = "Local neighbor repair keeps affected-set construction, facet indexing, and slot application together"
)]
pub(crate) fn repair_neighbor_pointers_local<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    seeds: &[SimplexKey],
    optional_external_simplices: Option<&[SimplexKey]>,
) -> Result<usize, InsertionError> {
    type FacetIncidents = SmallBuffer<(SimplexKey, u8), 2>;

    let mut affected_simplices: FastHashSet<SimplexKey> = FastHashSet::default();
    for &simplex_key in seeds {
        if tds.contains_simplex(simplex_key) {
            affected_simplices.insert(simplex_key);
        }
    }
    if let Some(external_simplices) = optional_external_simplices {
        for &simplex_key in external_simplices {
            if tds.contains_simplex(simplex_key) {
                affected_simplices.insert(simplex_key);
            }
        }
    }

    #[cfg(debug_assertions)]
    tracing::debug!(
        target: "delaunay::neighbors",
        simplices = tds.number_of_simplices(),
        seeds = seeds.len(),
        frontier = optional_external_simplices.map_or(0, <[SimplexKey]>::len),
        distinct_live_seeds = affected_simplices.len(),
        "local neighbor-pointer repair"
    );
    if affected_simplices.is_empty() {
        return Ok(0);
    }

    // Expand once through existing pointers.  This keeps the repair local while
    // including the surviving simplices whose facets may now match a repaired seed.
    let seed_snapshot: SimplexKeyBuffer = affected_simplices.iter().copied().collect();
    for simplex_key in seed_snapshot {
        let Some(simplex) = tds.simplex(simplex_key) else {
            continue;
        };
        let Some(neighbors) = simplex.neighbor_keys() else {
            continue;
        };
        for neighbor_key in neighbors.flatten() {
            if tds.contains_simplex(neighbor_key) {
                affected_simplices.insert(neighbor_key);
            }
        }
    }

    let mut facet_map: FastHashMap<u64, FacetIncidents> = FastHashMap::default();

    for &simplex_key in &affected_simplices {
        let simplex = tds
            .simplex(simplex_key)
            .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;

        let vertex_count = simplex.number_of_vertices();
        ensure_neighbor_wiring_simplex_arity::<D>(simplex_key, vertex_count)?;

        for facet_idx in 0..vertex_count {
            let facet_hash = facet_hash_for_simplex(simplex, facet_idx);
            let facet_idx_u8 =
                u8::try_from(facet_idx).map_err(|_| NeighborWiringError::FacetIndexOverflow {
                    facet_index: facet_idx,
                    max: u8::MAX,
                })?;

            let entry = facet_map.entry(facet_hash).or_default();
            entry.push((simplex_key, facet_idx_u8));

            if entry.len() > 2 {
                return Err(InsertionError::NonManifoldTopology {
                    facet_hash,
                    simplex_count: entry.len(),
                });
            }
        }
    }

    let mut total_neighbor_slots_fixed = 0usize;

    for &simplex_key in &affected_simplices {
        let (vertex_count, old_neighbors, replacement_by_facet, current_usable_by_facet) = {
            let simplex = tds
                .simplex(simplex_key)
                .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;
            let vertex_count = simplex.number_of_vertices();
            let old_neighbors: SmallBuffer<Option<SimplexKey>, MAX_PRACTICAL_DIMENSION_SIZE> =
                simplex.neighbor_keys().map_or_else(
                    || repeat_n(None, vertex_count).collect(),
                    |neighbors| {
                        let mut old_neighbors = SmallBuffer::new();
                        old_neighbors.extend(neighbors);
                        old_neighbors.resize(vertex_count, None);
                        old_neighbors
                    },
                );

            let mut replacement_by_facet =
                SmallBuffer::<Option<SimplexKey>, MAX_PRACTICAL_DIMENSION_SIZE>::new();
            replacement_by_facet.resize(vertex_count, None);

            let mut current_usable_by_facet =
                SmallBuffer::<bool, MAX_PRACTICAL_DIMENSION_SIZE>::new();
            current_usable_by_facet.resize(vertex_count, false);

            for facet_idx in 0..vertex_count {
                let current_neighbor = old_neighbors.get(facet_idx).copied().flatten();
                let current_usable = current_neighbor.is_some_and(|neighbor_key| {
                    neighbor_slot_points_across_facet(tds, simplex, facet_idx, neighbor_key)
                });
                current_usable_by_facet[facet_idx] = current_usable;
                if current_usable {
                    continue;
                }

                let facet_hash = facet_hash_for_simplex(simplex, facet_idx);
                let Some(incidents) = facet_map.get(&facet_hash) else {
                    continue;
                };
                let [(c1, _), (c2, _)] = incidents.as_slice() else {
                    continue;
                };

                replacement_by_facet[facet_idx] = if *c1 == simplex_key {
                    Some(*c2)
                } else if *c2 == simplex_key {
                    Some(*c1)
                } else {
                    None
                };
            }

            (
                vertex_count,
                old_neighbors,
                replacement_by_facet,
                current_usable_by_facet,
            )
        };

        let mut rebuilt_neighbors = old_neighbors;
        let mut changed = false;
        for facet_idx in 0..vertex_count {
            let current_neighbor = rebuilt_neighbors.get(facet_idx).copied().flatten();
            if current_usable_by_facet[facet_idx] {
                continue;
            }

            let replacement = replacement_by_facet[facet_idx];
            if current_neighbor != replacement {
                rebuilt_neighbors[facet_idx] = replacement;
                total_neighbor_slots_fixed = total_neighbor_slots_fixed.saturating_add(1);
                changed = true;
            }
        }

        if !changed {
            continue;
        }

        tds.repair_neighbors_from_incidence(simplex_key, &rebuilt_neighbors)
            .map_err(TdsError::from)?;
    }

    // Check exactly the repaired neighborhood in every profile. A walk from
    // these seeds can reach unrelated components of the repair frontier.
    validate_neighbor_symmetry_for_simplices(tds, &affected_simplices)?;

    Ok(total_neighbor_slots_fixed)
}

/// Check mirror-facet symmetry for neighbor slots touched by local repair.
fn validate_neighbor_symmetry_for_simplices<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    affected_simplices: &FastHashSet<SimplexKey>,
) -> Result<(), InsertionError> {
    for &simplex_key in affected_simplices {
        let simplex = tds
            .simplex(simplex_key)
            .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;
        let Some(neighbors) = simplex.neighbor_keys() else {
            continue;
        };

        for (facet_idx, neighbor_opt) in neighbors.enumerate() {
            let Some(neighbor_key) = neighbor_opt else {
                continue;
            };

            if neighbor_key == simplex_key
                && !Tds::<U, V, D>::allows_periodic_self_neighbor(simplex)
            {
                return Err(NeighborWiringError::SelfNeighbor { simplex_key }.into());
            }

            let Some(neighbor_simplex) = tds.simplex(neighbor_key) else {
                return Err(NeighborWiringError::MissingNeighborTarget {
                    simplex_key,
                    neighbor_key,
                }
                .into());
            };

            let mirror_facet_index = if simplex.periodic_vertex_offsets().is_some()
                || neighbor_simplex.periodic_vertex_offsets().is_some()
            {
                Some(Tds::<U, V, D>::orientation_mirror_facet_index(
                    simplex,
                    facet_idx,
                    neighbor_simplex,
                    "local neighbor symmetry",
                )?)
            } else {
                simplex.mirror_facet_index(facet_idx, neighbor_simplex)
            };
            let neighbor_back = mirror_facet_index
                .and_then(|mirror_idx| neighbor_simplex.neighbor_key(mirror_idx).flatten());

            if neighbor_back != Some(simplex_key) {
                return Err(NeighborWiringError::AsymmetricNeighbor {
                    simplex_key,
                    facet_index: facet_idx,
                    neighbor_key,
                    mirror_facet_index,
                    neighbor_back,
                }
                .into());
            }
        }
    }

    Ok(())
}

/// Finds every finite component of an exterior Delaunay conflict cavity.
///
/// The infinite cells visible from the query join the finite conflict components.
/// Seeding each visible hull facet therefore finds components that a single finite
/// simplex walk can miss. Closed, unperturbed circumspheres keep exact coplanar
/// interfaces on both sides of the cavity instead of splitting them through `SoS`.
/// The caller must supply a Euclidean Delaunay triangulation of its convex hull.
pub(crate) fn find_exterior_conflict_region<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    point: &Point<D>,
) -> Result<SimplexKeyBuffer, InsertionError> {
    let kernel = RobustKernel::<f64>::new();
    let visible_facets = find_visible_boundary_facets(tds, point)?;
    let mut conflicts = SimplexKeyBuffer::new();
    let mut conflict_membership = FastHashSet::default();
    let mut seeds = FastHashSet::default();
    for facet in visible_facets {
        let seed = facet.simplex_key();
        if conflict_membership.contains(&seed) || !seeds.insert(seed) {
            continue;
        }
        for simplex_key in find_conflict_region(tds, &kernel, point, seed)? {
            if conflict_membership.insert(simplex_key) {
                conflicts.push(simplex_key);
            }
        }
    }
    Ok(conflicts)
}

/// Builds the nondegenerate cone surface of a complete exterior conflict cavity.
///
/// Finite conflict components need not form a closed ball before adding the
/// visible infinite cells. Preserve their full membership: cone their interfaces
/// with surviving cells and their nonvisible hull faces, and add the visible hull
/// faces of surviving cells. A coplanar conflict-owned hull face is replaced by
/// the new hull triangulation, not by a zero-volume cone. Internal interfaces are
/// never dropped; the ordinary orientation check rejects an invalid flat one.
pub(crate) fn exterior_cavity_boundary<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    point: &Point<D>,
    conflict_simplices: &SimplexKeyBuffer,
) -> Result<CavityBoundaryBuffer, InsertionError> {
    let conflict_set: FastHashSet<_> = conflict_simplices.iter().copied().collect();
    let mut boundary = CavityBoundaryBuffer::new();
    for &simplex_key in conflict_simplices {
        let simplex = tds
            .simplex(simplex_key)
            .ok_or(CavityFillingError::MissingBoundarySimplex { simplex_key })?;
        if simplex.number_of_vertices() != D + 1 {
            return Err(CavityFillingError::WrongSimplexArity {
                simplex_key,
                actual: simplex.number_of_vertices(),
                expected: D + 1,
            }
            .into());
        }
        let points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> = simplex
            .vertices()
            .iter()
            .map(|&vertex_key| {
                tds.vertex(vertex_key)
                    .map(|vertex| *vertex.point())
                    .ok_or_else(|| {
                        missing_boundary_vertex(vertex_key, simplex_key, "exterior cavity")
                    })
            })
            .collect::<Result<_, _>>()?;
        let original_orientation = hull_orientation(&points)?;
        for facet_index in 0..=D {
            let neighbor = simplex.neighbor_key(facet_index).flatten();
            if neighbor.is_some_and(|key| conflict_set.contains(&key)) {
                continue;
            }
            if neighbor.is_none() {
                let mut cone_points = points.clone();
                cone_points[facet_index] = *point;
                let cone_orientation = hull_orientation(&cone_points)?;
                if cone_orientation == Orientation::DEGENERATE
                    || cone_orientation != original_orientation
                {
                    continue;
                }
            }
            let facet_index =
                u8::try_from(facet_index).map_err(|_| NeighborWiringError::FacetIndexOverflow {
                    facet_index,
                    max: u8::MAX,
                })?;
            boundary.push(FacetHandle::from_validated(simplex_key, facet_index));
        }
    }
    boundary.extend(
        find_visible_boundary_facets(tds, point)?
            .into_iter()
            .filter(|facet| !conflict_set.contains(&facet.simplex_key())),
    );
    Ok(boundary)
}

/// Extend the convex hull by connecting an exterior vertex to visible boundary facets.
///
/// This function is used when a vertex is outside the current convex hull.
/// It finds all visible boundary facets and creates new simplices connecting them to the new vertex.
///
/// # Arguments
/// - `tds` - Mutable triangulation data structure
/// - `new_vertex_key` - Key of the newly inserted vertex
/// - `point` - Coordinates of the new vertex
///
/// # Returns
/// Buffer of newly created simplex keys
///
/// # Errors
/// Returns error if:
/// - Finding visible facets fails
/// - Cavity filling or neighbor wiring fails
///
pub(crate) fn extend_hull<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    new_vertex_key: VertexKey,
    point: &Point<D>,
) -> Result<SimplexKeyBuffer, InsertionError> {
    if let Some(new_simplices) = split_2d_boundary_edge_if_needed(tds, new_vertex_key, point)? {
        return Ok(new_simplices);
    }

    // Find visible boundary facets
    let visible_facets = match find_visible_boundary_facets(tds, point) {
        Ok(facets) => facets,
        Err(err) => {
            #[cfg(debug_assertions)]
            {
                tracing::debug!(target: "delaunay::hull", ?new_vertex_key, error = ?insertion_error_kind(&err), "hull visibility computation failed");
                tracing::trace!(target: "delaunay::hull", ?new_vertex_key, error = %err, "hull visibility failure detail");
            }
            return Err(err);
        }
    };

    #[cfg(debug_assertions)]
    tracing::trace!(target: "delaunay::hull", ?point, "hull visibility query");

    if visible_facets.is_empty() {
        return Err(InsertionError::HullExtension {
            reason: HullExtensionReason::NoVisibleFacets,
        });
    }

    // Visible hull facets are boundary facets. The new apex cannot already
    // appear in existing simplices, and internal facets are checked when wiring
    // the new simplices below, so avoid a global insertion scan per hull facet.
    let new_simplices = fill_cavity_with_prechecked_topology(tds, new_vertex_key, &visible_facets)?;

    // Wire neighbors using comprehensive facet matching
    // For hull extension, no conflict simplices (nothing is removed)
    wire_cavity_neighbors(tds, &new_simplices, visible_facets.iter().copied(), None)?;

    Ok(new_simplices)
}

/// Split a 2D boundary edge when `point` lies exactly on it.
///
/// This handles the degenerate boundary insertion that geometric point-location
/// may classify as either outside or inside depending on symbolic perturbation.
pub(crate) fn split_2d_boundary_edge_if_needed<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    new_vertex_key: VertexKey,
    point: &Point<D>,
) -> Result<Option<SimplexKeyBuffer>, InsertionError> {
    let Some(edge_facet) = find_boundary_edge_split_facet(tds, point)? else {
        return Ok(None);
    };

    split_2d_boundary_edge_at_facet(tds, new_vertex_key, point, edge_facet).map(Some)
}

/// Split a 2D boundary edge of `start_simplex` when `point` lies exactly on it.
///
/// The localized variant avoids walking every hull edge after point-location
/// has already identified a simplex adjacent to the degenerate point.
pub(crate) fn split_2d_boundary_edge_in_simplex_if_needed<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    new_vertex_key: VertexKey,
    point: &Point<D>,
    start_simplex: SimplexKey,
) -> Result<Option<SimplexKeyBuffer>, InsertionError> {
    let Some(edge_facet) = find_boundary_edge_split_facet_in_simplex(tds, point, start_simplex)?
    else {
        return Ok(None);
    };

    split_2d_boundary_edge_at_facet(tds, new_vertex_key, point, edge_facet).map(Some)
}

/// Replaces one 2D boundary triangle with two triangles that include the new vertex.
///
/// This is the mutation behind exact layered-boundary support: the inserted
/// point is already present in the TDS, and this helper preserves its original
/// coordinates while splitting the containing boundary facet instead of asking
/// hull extension or Delaunay repair to infer a perturbation-based outcome.
fn split_2d_boundary_edge_at_facet<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    new_vertex_key: VertexKey,
    point: &Point<D>,
    edge_facet: FacetHandle,
) -> Result<SimplexKeyBuffer, InsertionError> {
    #[cfg(not(debug_assertions))]
    let _ = point;

    #[cfg(debug_assertions)]
    {
        tracing::trace!(target: "delaunay::hull", ?point, "boundary split query");
        tracing::debug!(target: "delaunay::hull",
            simplex_key = ?edge_facet.simplex_key(),
            facet_index = usize::from(edge_facet.facet_index()),
            "2D boundary-edge split"
        );
    }

    let mut conflict_simplices = SimplexKeyBuffer::new();
    conflict_simplices.push(edge_facet.simplex_key());

    let mut boundary_facets = extract_cavity_boundary(tds, &conflict_simplices)
        .map_err(|source| InsertionError::ConflictRegion { source })?;
    boundary_facets.retain(|facet| {
        facet.simplex_key() != edge_facet.simplex_key()
            || facet.facet_index() != edge_facet.facet_index()
    });

    validate_boundary_edge_split_facet_count(boundary_facets.len())?;

    let external_facets = external_facets_for_boundary(tds, &conflict_simplices, &boundary_facets)?;

    let new_simplices = fill_cavity_replacing_simplices(tds, new_vertex_key, &boundary_facets)?;
    wire_cavity_neighbors(
        tds,
        &new_simplices,
        external_facets.iter().copied(),
        Some(&conflict_simplices),
    )?;
    tds.remove_simplices_by_keys(&conflict_simplices)
        .map_err(|e| InsertionError::TopologyValidation {
            source: e.into_inner(),
        })?;

    Ok(new_simplices)
}

fn hull_extension_tds_error(source: impl Into<TdsError>) -> InsertionError {
    InsertionError::HullExtension {
        reason: HullExtensionReason::Tds {
            source: source.into(),
        },
    }
}

fn boundary_facet_iteration_error(source: FacetError) -> InsertionError {
    hull_extension_tds_error(source)
}

fn missing_boundary_simplex(simplex_key: SimplexKey, context: &'static str) -> InsertionError {
    hull_extension_tds_error(TdsError::SimplexNotFound {
        simplex_key,
        context: context.to_string(),
    })
}

fn missing_boundary_vertex(
    vertex_key: VertexKey,
    simplex_key: SimplexKey,
    context: &'static str,
) -> InsertionError {
    hull_extension_tds_error(TdsError::MissingSimplexVertex {
        vertex_key,
        simplex_key,
        context,
    })
}

fn invalid_boundary_facet_index(facet_index: usize, facet_count: usize) -> InsertionError {
    let source = u8::try_from(facet_index).map_or_else(
        |_| FacetError::InvalidFacetIndexOverflow {
            original_index: facet_index,
            facet_count,
        },
        |index| FacetError::InvalidFacetIndex { index, facet_count },
    );
    hull_extension_tds_error(source)
}

/// Preserves the public hull-extension error contract for 2D boundary-edge splits.
///
/// A valid split replaces one boundary edge with exactly two facets. Reporting
/// count mismatches through a typed [`HullExtensionReason`] lets callers decide
/// retry behavior without parsing diagnostic text.
const fn validate_boundary_edge_split_facet_count(
    facet_count: usize,
) -> Result<(), InsertionError> {
    if facet_count == 2 {
        return Ok(());
    }

    Err(InsertionError::HullExtension {
        reason: HullExtensionReason::BoundaryEdgeSplitFacetCount {
            expected: 2,
            actual: facet_count,
        },
    })
}

/// Converts visible-patch topology summary counts into a typed hull-extension failure.
const fn visible_patch_failure_reason(
    boundary_ridges: usize,
    ridge_fans: usize,
    components: usize,
    boundary_components: usize,
    boundary_subface_nonmanifold: usize,
    dimension: usize,
) -> Option<HullExtensionReason> {
    if ridge_fans > 0
        || components > 1
        || boundary_ridges == 0
        || (dimension >= 3 && boundary_components > 1)
        || (dimension >= 3 && boundary_subface_nonmanifold > 0)
    {
        Some(HullExtensionReason::DisconnectedVisiblePatch {
            boundary_ridges,
            ridge_fans,
            components,
            boundary_components,
            boundary_subface_nonmanifold,
        })
    } else {
        None
    }
}

/// Searches all 2D hull edges for the unique boundary facet containing `point`.
///
/// The full scan is used from hull extension when point location has classified
/// the point outside the current triangulation. Returning a typed multiple-match
/// error protects callers from silently accepting ambiguous boundary geometry.
fn find_boundary_edge_split_facet<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    point: &Point<D>,
) -> Result<Option<FacetHandle>, InsertionError> {
    if D != 2 {
        return Ok(None);
    }

    let mut match_facet: Option<FacetHandle> = None;

    let boundary_facets = tds
        .one_sided_facets()
        .map_err(|e| InsertionError::HullExtension {
            reason: HullExtensionReason::Tds { source: e },
        })?;

    for facet_view in boundary_facets {
        let facet_view = facet_view.map_err(boundary_facet_iteration_error)?;
        let simplex_key = facet_view.simplex_key();
        let facet_index = facet_view.facet_index();

        if boundary_edge_split_facet_matches(tds, point, simplex_key, facet_index)? {
            let current_facet = FacetHandle::from_validated(simplex_key, facet_index);
            record_boundary_edge_split_match(&mut match_facet, current_facet)?;
        }
    }

    Ok(match_facet)
}

/// Searches boundary facets of a located simplex for an exact 2D edge split.
///
/// This localized path handles points that symbolic perturbation can classify as
/// inside or on a facet even though their physical coordinates lie exactly on a
/// hull edge. It preserves the public contract that distinct boundary vertices
/// are kept without applying coordinate jitter.
fn find_boundary_edge_split_facet_in_simplex<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    point: &Point<D>,
    start_simplex: SimplexKey,
) -> Result<Option<FacetHandle>, InsertionError> {
    if D != 2 {
        return Ok(None);
    }

    let simplex = tds
        .simplex(start_simplex)
        .ok_or_else(|| missing_boundary_simplex(start_simplex, "2D local boundary edge split"))?;
    let facet_count = simplex.number_of_vertices();

    let mut match_facet: Option<FacetHandle> = None;

    for facet_idx in 0..facet_count {
        if !matches!(simplex.neighbor_key(facet_idx), Some(None)) {
            continue;
        }
        let facet_index = u8::try_from(facet_idx)
            .map_err(|_| invalid_boundary_facet_index(facet_idx, facet_count))?;
        if boundary_edge_split_facet_matches(tds, point, start_simplex, facet_index)? {
            let current_facet = FacetHandle::from_validated(start_simplex, facet_index);
            record_boundary_edge_split_match(&mut match_facet, current_facet)?;
        }
    }

    Ok(match_facet)
}

const fn record_boundary_edge_split_match(
    match_facet: &mut Option<FacetHandle>,
    current_facet: FacetHandle,
) -> Result<(), InsertionError> {
    if let Some(first) = *match_facet {
        return Err(InsertionError::HullExtension {
            reason: HullExtensionReason::MultipleBoundaryEdgeSplitFacets {
                first,
                second: current_facet,
            },
        });
    }

    *match_facet = Some(current_facet);
    Ok(())
}

/// Tests whether a boundary facet should be split by `point`.
///
/// Check segment bounds before exact collinearity. A degenerate source
/// triangle cannot support a boundary split.
fn boundary_edge_split_facet_matches<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    point: &Point<D>,
    simplex_key: SimplexKey,
    facet_index: u8,
) -> Result<bool, InsertionError> {
    let simplex = tds.simplex(simplex_key).ok_or_else(|| {
        missing_boundary_simplex(simplex_key, "2D boundary edge split facet lookup")
    })?;

    let mut edge_points = SmallBuffer::<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE>::new();
    let mut opposite_point: Option<Point<D>> = None;

    for (i, &vkey) in simplex.vertices().iter().enumerate() {
        let vertex = tds.vertex(vkey).ok_or_else(|| {
            missing_boundary_vertex(vkey, simplex_key, "2D boundary edge split facet")
        })?;
        if i == usize::from(facet_index) {
            opposite_point = Some(*vertex.point());
        } else {
            edge_points.push(*vertex.point());
        }
    }

    let [start, end] = edge_points.as_slice() else {
        return Ok(false);
    };

    let opposite_point = opposite_point.ok_or_else(|| {
        invalid_boundary_facet_index(usize::from(facet_index), simplex.vertices().len())
    })?;

    if !within_segment_bounds(start, end, point)
        || hull_orientation(&[*start, *end, opposite_point])? == Orientation::DEGENERATE
    {
        return Ok(false);
    }

    Ok(hull_orientation(&[*start, *end, *point])? == Orientation::DEGENERATE)
}

/// Distinguishes points on a line segment from collinear points beyond an endpoint.
fn within_segment_bounds<const D: usize>(
    start: &Point<D>,
    end: &Point<D>,
    point: &Point<D>,
) -> bool {
    (0..D).all(|axis| {
        let a = start.coords()[axis];
        let b = end.coords()[axis];
        (a.min(b)..=a.max(b)).contains(&point.coords()[axis])
    })
}

/// Hull extension needs the physical sign, including exact zero, even when
/// point location used a kernel with symbolic tie-breaking.
fn hull_orientation<const D: usize>(points: &[Point<D>]) -> Result<Orientation, InsertionError> {
    simplex_orientation(points).map_err(|source| InsertionError::HullExtension {
        reason: HullExtensionReason::PredicateFailed { source },
    })
}

/// Finds the connected patch of facets that support nonzero-volume cones.
/// Opposite exact signs establish visibility at any separation. An apex on
/// the supporting plane cannot form a cone, even beyond the facet itself.
#[expect(
    clippy::too_many_lines,
    reason = "Visibility checks and diagnostic summaries are kept in a single routine"
)]
fn find_visible_boundary_facets<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    point: &Point<D>,
) -> Result<Vec<FacetHandle>, InsertionError> {
    let mut visible_facets = Vec::new();

    #[cfg(debug_assertions)]
    let log_empty = tracing::event_enabled!(
            target: "delaunay::hull", Level::DEBUG,
        message, boundary_facets, visible_facets, orientation_opposite_positive,
        orientation_opposite_negative, orientation_opposite_zero,
        orientation_point_positive, orientation_point_negative,
        orientation_point_zero, degenerate_facets,
    );
    #[cfg(debug_assertions)]
    let log_invalid = tracing::event_enabled!(
            target: "delaunay::hull", Level::DEBUG,
        message, visible_facets, visible_facets_sample, ridge_boundary,
        ridge_internal, ridge_over_shared, components, component_sizes,
        boundary_components, boundary_component_sizes, boundary_subface_nonmanifold,
        boundary_degree_min, boundary_degree_max, boundary_degree_zero,
        boundary_degree_one, boundary_degree_two, boundary_degree_over,
        orientation_opposite_zero, orientation_point_zero, degenerate_facets,
        subface_samples,
    );
    #[cfg(debug_assertions)]
    let trace_patch = tracing::event_enabled!(
            target: "delaunay::hull", Level::TRACE,
        message, visible_facets, ridge_boundary, ridge_internal, ridge_over_shared,
        components, component_sizes, boundary_components, boundary_component_sizes,
        boundary_subface_nonmanifold, boundary_degree_min, boundary_degree_max,
        boundary_degree_zero, boundary_degree_one, boundary_degree_two,
        boundary_degree_over, orientation_opposite_zero, orientation_point_zero,
    );
    #[cfg(debug_assertions)]
    let trace_summary = tracing::event_enabled!(
            target: "delaunay::hull", Level::TRACE,
        message, boundary_facets, visible_facets, orientation_opposite_positive,
        orientation_opposite_negative, orientation_opposite_zero,
        orientation_point_positive, orientation_point_negative,
        orientation_point_zero, mixed_orientation,
    );
    #[cfg(debug_assertions)]
    let collect_patch_stats = log_invalid || trace_patch;
    #[cfg(debug_assertions)]
    let log_summary = tracing::event_enabled!(
        target: "delaunay::hull", Level::DEBUG,
        message, visible_facets, total_boundary,
    );
    #[cfg(debug_assertions)]
    let track_orientations = log_empty || collect_patch_stats || trace_summary;
    #[cfg(debug_assertions)]
    let mut boundary_facets_count = 0usize;
    #[cfg(debug_assertions)]
    let mut orientation_opposite_positive = 0usize;
    #[cfg(debug_assertions)]
    let mut orientation_opposite_negative = 0usize;
    #[cfg(debug_assertions)]
    let mut orientation_opposite_zero = 0usize;
    #[cfg(debug_assertions)]
    let mut orientation_point_positive = 0usize;
    #[cfg(debug_assertions)]
    let mut orientation_point_negative = 0usize;
    #[cfg(debug_assertions)]
    let mut orientation_point_zero = 0usize;
    #[cfg(debug_assertions)]
    let mut degenerate_facets: Vec<FacetHandle> = Vec::new();

    // Get all boundary facets
    let boundary_facets = tds
        .one_sided_facets()
        .map_err(|e| InsertionError::HullExtension {
            reason: HullExtensionReason::Tds { source: e },
        })?;

    // Test each boundary facet for visibility
    for facet_view in boundary_facets {
        let facet_view = facet_view.map_err(boundary_facet_iteration_error)?;
        #[cfg(debug_assertions)]
        if track_orientations || log_summary {
            boundary_facets_count += 1;
        }
        // Use the same ordering for both signs. Permuting the facet vertices
        // changes both by the same parity, so no canonical key sort is needed.
        let mut points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> = facet_view
            .vertices()
            .map(|vertex| *vertex.point())
            .collect();
        points.push(*facet_view.opposite_vertex().point());
        let inside_side = hull_orientation(&points)?;
        points[D] = *point;
        let query_side = hull_orientation(&points)?;
        let is_visible = inside_side.is_opposite(query_side);

        #[cfg(debug_assertions)]
        if D == 2 && query_side == Orientation::DEGENERATE {
            tracing::trace!(target: "delaunay::hull",
                simplex_key = ?facet_view.simplex_key(),
                facet_index = facet_view.facet_index(),
                point = ?point,
                edge_start = ?points[0].coords(),
                edge_end = ?points[1].coords(),
                on_segment = within_segment_bounds(&points[0], &points[1], point),
                "find_visible_boundary_facets: query point coplanar with boundary edge"
            );
        }
        #[cfg(debug_assertions)]
        if track_orientations {
            match inside_side {
                Orientation::POSITIVE => orientation_opposite_positive += 1,
                Orientation::NEGATIVE => orientation_opposite_negative += 1,
                Orientation::DEGENERATE => orientation_opposite_zero += 1,
            }
            match query_side {
                Orientation::POSITIVE => orientation_point_positive += 1,
                Orientation::NEGATIVE => orientation_point_negative += 1,
                Orientation::DEGENERATE => orientation_point_zero += 1,
            }
            if (log_empty || log_invalid)
                && inside_side == Orientation::DEGENERATE
                && degenerate_facets.len() < 10
            {
                degenerate_facets.push(facet_view.handle());
            }
        }
        #[cfg(debug_assertions)]
        tracing::trace!(target: "delaunay::hull",
            simplex_key = ?facet_view.simplex_key(),
            facet_index = facet_view.facet_index(),
            orientation_with_opposite = ?inside_side,
            orientation_with_point = ?query_side,
            is_visible,
            "find_visible_boundary_facets: facet orientation"
        );

        if is_visible {
            visible_facets.push(facet_view.handle());
        }
    }

    #[cfg(debug_assertions)]
    if log_summary {
        tracing::debug!(target: "delaunay::hull",
            visible_facets = visible_facets.len(),
            total_boundary = boundary_facets_count,
            "extend_hull: visibility summary"
        );
    }
    #[cfg(debug_assertions)]
    if visible_facets.is_empty() {
        tracing::trace!(target: "delaunay::hull", ?point, "no visible facets for query");
    }
    #[cfg(debug_assertions)]
    if log_empty && visible_facets.is_empty() {
        tracing::debug!(target: "delaunay::hull",

            boundary_facets = boundary_facets_count,
            visible_facets = visible_facets.len(),
            orientation_opposite_positive,
            orientation_opposite_negative,
            orientation_opposite_zero,
            orientation_point_positive,
            orientation_point_negative,
            orientation_point_zero,
            degenerate_facets = ?degenerate_facets,
            "find_visible_boundary_facets: no visible facets"
        );
    }

    if D >= 2 && !visible_facets.is_empty() {
        let mut ridge_to_facets: FastHashMap<u64, Vec<usize>> = FastHashMap::default();
        let mut ridge_counts: FastHashMap<u64, usize> = FastHashMap::default();
        let mut ridge_vertices_map: FastHashMap<u64, VertexKeyBuffer> = FastHashMap::default();

        for (facet_idx, facet_handle) in visible_facets.iter().enumerate() {
            let Some(simplex) = tds.simplex(facet_handle.simplex_key()) else {
                #[cfg(debug_assertions)]
                tracing::warn!(target: "delaunay::hull", simplex_key = ?facet_handle.simplex_key(),
                    "find_visible_boundary_facets: missing simplex while summarizing ridges");
                continue;
            };
            let facet_index = usize::from(facet_handle.facet_index());
            let mut facet_vertices = SmallBuffer::<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>::new();
            for (i, &vkey) in simplex.vertices().iter().enumerate() {
                if i != facet_index {
                    facet_vertices.push(vkey);
                }
            }

            if facet_vertices.len() < 2 {
                continue;
            }

            for omit in 0..facet_vertices.len() {
                let mut ridge_vertices =
                    SmallBuffer::<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>::new();
                for (j, &vkey) in facet_vertices.iter().enumerate() {
                    if j != omit {
                        ridge_vertices.push(vkey);
                    }
                }
                ridge_vertices.sort_unstable();
                let ridge_hash = facet_hash_from_sorted_vertices(&ridge_vertices);
                ridge_to_facets
                    .entry(ridge_hash)
                    .or_default()
                    .push(facet_idx);
                *ridge_counts.entry(ridge_hash).or_insert(0) += 1;
                ridge_vertices_map
                    .entry(ridge_hash)
                    .or_insert_with(|| ridge_vertices.clone());
            }
        }

        let mut boundary_ridges = 0usize;
        #[cfg(debug_assertions)]
        let mut internal_ridges = 0usize;
        let mut over_shared_ridges = 0usize;
        for count in ridge_counts.values() {
            match *count {
                1 => boundary_ridges += 1,
                2 =>
                {
                    #[cfg(debug_assertions)]
                    if collect_patch_stats {
                        internal_ridges += 1;
                    }
                }
                _ => over_shared_ridges += 1,
            }
        }

        let mut boundary_components = 0usize;
        let mut boundary_subface_nonmanifold = 0usize;
        #[cfg(debug_assertions)]
        let mut boundary_component_sizes: Vec<usize> = Vec::new();
        #[cfg(debug_assertions)]
        let mut boundary_degree_min: Option<usize> = None;
        #[cfg(debug_assertions)]
        let mut boundary_degree_max: Option<usize> = None;
        #[cfg(debug_assertions)]
        let mut boundary_degree_zero = 0usize;
        #[cfg(debug_assertions)]
        let mut boundary_degree_one = 0usize;
        #[cfg(debug_assertions)]
        let mut boundary_degree_two = 0usize;
        #[cfg(debug_assertions)]
        let mut boundary_degree_over = 0usize;
        #[cfg(debug_assertions)]
        let mut subface_samples: Vec<(u64, usize, Option<VertexKeyBuffer>)> = Vec::new();
        if D >= 3 && boundary_ridges > 0 {
            let mut boundary_ridge_keys: Vec<u64> = Vec::with_capacity(boundary_ridges);
            for (ridge_hash, count) in &ridge_counts {
                if *count == 1 {
                    boundary_ridge_keys.push(*ridge_hash);
                }
            }

            let mut face_to_ridges: FastHashMap<u64, Vec<usize>> = FastHashMap::default();
            #[cfg(debug_assertions)]
            let mut subface_vertices_map: FastHashMap<u64, VertexKeyBuffer> =
                FastHashMap::default();
            let mut subface_vertices: VertexKeyBuffer = VertexKeyBuffer::new();

            for (idx, ridge_hash) in boundary_ridge_keys.iter().enumerate() {
                let Some(ridge_vertices) = ridge_vertices_map.get(ridge_hash) else {
                    continue;
                };
                if ridge_vertices.len() < 2 {
                    continue;
                }
                for omit in 0..ridge_vertices.len() {
                    subface_vertices.clear();
                    for (j, &vk) in ridge_vertices.iter().enumerate() {
                        if j != omit {
                            subface_vertices.push(vk);
                        }
                    }
                    subface_vertices.sort_unstable();
                    let subface_hash = facet_hash_from_sorted_vertices(&subface_vertices);
                    face_to_ridges.entry(subface_hash).or_default().push(idx);
                    #[cfg(debug_assertions)]
                    if log_invalid {
                        subface_vertices_map
                            .entry(subface_hash)
                            .or_insert_with(|| subface_vertices.iter().copied().collect());
                    }
                }
            }

            let mut ridge_adjacency: Vec<Vec<usize>> = vec![Vec::new(); boundary_ridge_keys.len()];
            for (subface_hash, ridges) in &face_to_ridges {
                if ridges.len() != 2 {
                    boundary_subface_nonmanifold += 1;
                    #[cfg(debug_assertions)]
                    if log_invalid && subface_samples.len() < 10 {
                        subface_samples.push((
                            *subface_hash,
                            ridges.len(),
                            subface_vertices_map.get(subface_hash).cloned(),
                        ));
                    }
                }
                #[cfg(not(debug_assertions))]
                let _subface_hash = subface_hash;
                if ridges.len() < 2 {
                    continue;
                }
                for i in 0..ridges.len() {
                    for j in (i + 1)..ridges.len() {
                        let a = ridges[i];
                        let b = ridges[j];
                        ridge_adjacency[a].push(b);
                        ridge_adjacency[b].push(a);
                    }
                }
            }

            #[cfg(debug_assertions)]
            if collect_patch_stats {
                for adj in &ridge_adjacency {
                    let degree = adj.len();
                    match degree {
                        0 => boundary_degree_zero += 1,
                        1 => boundary_degree_one += 1,
                        2 => boundary_degree_two += 1,
                        _ => boundary_degree_over += 1,
                    }
                    boundary_degree_min =
                        Some(boundary_degree_min.map_or(degree, |min| min.min(degree)));
                    boundary_degree_max =
                        Some(boundary_degree_max.map_or(degree, |max| max.max(degree)));
                }
            }

            let mut visited = vec![false; boundary_ridge_keys.len()];
            for start in 0..boundary_ridge_keys.len() {
                if visited[start] {
                    continue;
                }
                boundary_components += 1;
                let mut stack = vec![start];
                visited[start] = true;
                #[cfg(debug_assertions)]
                let mut component_size = 0usize;
                while let Some(r) = stack.pop() {
                    #[cfg(debug_assertions)]
                    if collect_patch_stats {
                        component_size += 1;
                    }
                    for &n in &ridge_adjacency[r] {
                        if !visited[n] {
                            visited[n] = true;
                            stack.push(n);
                        }
                    }
                }
                #[cfg(debug_assertions)]
                if collect_patch_stats && boundary_component_sizes.len() < RIDGE_SAMPLE_LIMIT {
                    boundary_component_sizes.push(component_size);
                }
            }
        }

        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); visible_facets.len()];
        for facets in ridge_to_facets.values() {
            if facets.len() < 2 {
                continue;
            }
            for i in 0..facets.len() {
                for j in (i + 1)..facets.len() {
                    let a = facets[i];
                    let b = facets[j];
                    adjacency[a].push(b);
                    adjacency[b].push(a);
                }
            }
        }

        let mut visited = vec![false; visible_facets.len()];
        let mut components = 0usize;
        #[cfg(debug_assertions)]
        let mut component_sizes: Vec<usize> = Vec::new();
        for start in 0..visible_facets.len() {
            if visited[start] {
                continue;
            }
            components += 1;
            let mut stack = vec![start];
            visited[start] = true;
            #[cfg(debug_assertions)]
            let mut component_size = 0usize;
            while let Some(f) = stack.pop() {
                #[cfg(debug_assertions)]
                if collect_patch_stats {
                    component_size += 1;
                }
                for &n in &adjacency[f] {
                    if !visited[n] {
                        visited[n] = true;
                        stack.push(n);
                    }
                }
            }
            #[cfg(debug_assertions)]
            if collect_patch_stats && component_sizes.len() < RIDGE_SAMPLE_LIMIT {
                component_sizes.push(component_size);
            }
        }

        if let Some(reason) = visible_patch_failure_reason(
            boundary_ridges,
            over_shared_ridges,
            components,
            boundary_components,
            boundary_subface_nonmanifold,
            D,
        ) {
            #[cfg(debug_assertions)]
            tracing::trace!(target: "delaunay::hull", ?point, "invalid visible patch for query");
            #[cfg(debug_assertions)]
            if log_invalid {
                let visible_sample = &visible_facets[..visible_facets.len().min(10)];
                tracing::debug!(target: "delaunay::hull",

                    visible_facets = visible_facets.len(),
                    visible_facets_sample = ?visible_sample,
                    ridge_boundary = boundary_ridges,
                    ridge_internal = internal_ridges,
                    ridge_over_shared = over_shared_ridges,
                    components,
                    component_sizes = ?component_sizes,
                    boundary_components,
                    boundary_component_sizes = ?boundary_component_sizes,
                    boundary_subface_nonmanifold,
                    boundary_degree_min,
                    boundary_degree_max,
                    boundary_degree_zero,
                    boundary_degree_one,
                    boundary_degree_two,
                    boundary_degree_over,
                    orientation_opposite_zero,
                    orientation_point_zero,
                    degenerate_facets = ?degenerate_facets,
                    subface_samples = ?subface_samples,
                    "find_visible_boundary_facets: invalid patch"
                );
            }
            return Err(InsertionError::HullExtension { reason });
        }

        #[cfg(debug_assertions)]
        if trace_patch {
            tracing::trace!(target: "delaunay::hull",
                visible_facets = visible_facets.len(),
                ridge_boundary = boundary_ridges,
                ridge_internal = internal_ridges,
                ridge_over_shared = over_shared_ridges,
                components,
                component_sizes = ?component_sizes,
                boundary_components,
                boundary_component_sizes = ?boundary_component_sizes,
                boundary_subface_nonmanifold,
                boundary_degree_min,
                boundary_degree_max,
                boundary_degree_zero,
                boundary_degree_one,
                boundary_degree_two,
                boundary_degree_over,
                orientation_opposite_zero,
                orientation_point_zero,
                "find_visible_boundary_facets: ridge connectivity summary"
            );
        }
    }

    #[cfg(debug_assertions)]
    if trace_summary {
        let mixed_orientation =
            orientation_opposite_positive > 0 && orientation_opposite_negative > 0;
        tracing::trace!(target: "delaunay::hull",
            boundary_facets = boundary_facets_count,
            visible_facets = visible_facets.len(),
            orientation_opposite_positive,
            orientation_opposite_negative,
            orientation_opposite_zero,
            orientation_point_positive,
            orientation_point_negative,
            orientation_point_zero,
            mixed_orientation,
            "find_visible_boundary_facets: boundary facet orientation consistency"
        );
    }

    Ok(visible_facets)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// Repair neighbor pointers using a global facet-incidence rebuild.
    ///
    /// This performs a **global** reconstruction of the simplex-neighbor graph:
    /// - Build a facet → incident-simplices map from vertex keys (purely combinatorial)
    /// - Wire mutual neighbors for facets shared by exactly 2 simplices
    /// - Clear all other neighbor slots (boundary facets)
    ///
    /// Unlike the original "scan for missing neighbors" approach, this avoids an
    /// O(n²) facet-matching loop and runs in O(n·D) time.
    ///
    /// # Returns
    /// `Ok(n)` where `n` is the number of neighbor-pointer slots whose values changed.
    ///
    /// # Errors
    /// Returns [`InsertionError::NonManifoldTopology`] if any facet is shared by more than
    /// 2 simplices, since neighbor pointers are not well-defined in that case.
    pub(crate) fn repair_neighbor_pointers<U, V, const D: usize>(
        tds: &mut Tds<U, V, D>,
    ) -> Result<usize, InsertionError> {
        type FacetIncidents = SmallBuffer<(SimplexKey, u8), 2>;

        let simplex_keys: SimplexKeyBuffer = tds.simplices().map(|(key, _)| key).collect();

        #[cfg(debug_assertions)]
        tracing::trace!(target: "delaunay::neighbors", simplices = simplex_keys.len(),
            "repair_neighbor_pointers: rebuilding neighbor pointers");

        if simplex_keys.is_empty() {
            return Ok(0);
        }

        // facet_hash -> [(simplex_key, facet_index_opposite_to_facet)]
        let mut facet_map: FastHashMap<u64, FacetIncidents> = FastHashMap::default();

        // simplex_key -> neighbor buffer (len = #vertices in the simplex)
        let mut neighbors_by_simplex: FastHashMap<
            SimplexKey,
            SmallBuffer<Option<SimplexKey>, MAX_PRACTICAL_DIMENSION_SIZE>,
        > = FastHashMap::default();

        for &simplex_key in &simplex_keys {
            let simplex = tds
                .simplex(simplex_key)
                .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;

            let vertex_count = simplex.number_of_vertices();
            ensure_neighbor_wiring_simplex_arity::<D>(simplex_key, vertex_count)?;

            let mut neighbors = SmallBuffer::with_capacity(vertex_count);
            neighbors.resize(vertex_count, None);
            neighbors_by_simplex.insert(simplex_key, neighbors);

            for facet_idx in 0..vertex_count {
                let facet_hash = facet_hash_for_simplex(simplex, facet_idx);

                let facet_idx_u8 = u8::try_from(facet_idx).map_err(|_| {
                    NeighborWiringError::FacetIndexOverflow {
                        facet_index: facet_idx,
                        max: u8::MAX,
                    }
                })?;

                let entry = facet_map.entry(facet_hash).or_default();
                entry.push((simplex_key, facet_idx_u8));

                if entry.len() > 2 {
                    return Err(InsertionError::NonManifoldTopology {
                        facet_hash,
                        simplex_count: entry.len(),
                    });
                }
            }
        }

        // Wire mutual neighbors for facets shared by exactly 2 simplices.
        for (facet_hash, incidents) in facet_map {
            match incidents.as_slice() {
                [(c1, i1), (c2, i2)] => {
                    {
                        let n1 = neighbors_by_simplex
                            .get_mut(c1)
                            .ok_or(NeighborWiringError::MissingSimplex { simplex_key: *c1 })?;
                        n1[usize::from(*i1)] = Some(*c2);
                    }
                    {
                        let n2 = neighbors_by_simplex
                            .get_mut(c2)
                            .ok_or(NeighborWiringError::MissingSimplex { simplex_key: *c2 })?;
                        n2[usize::from(*i2)] = Some(*c1);
                    }
                }
                [_] | [] => {
                    // Boundary facet => leave as None.
                }
                many => {
                    return Err(InsertionError::NonManifoldTopology {
                        facet_hash,
                        simplex_count: many.len(),
                    });
                }
            }
        }

        // Apply rebuilt neighbors and count changed slots.
        let mut total_neighbor_slots_fixed: usize = 0;
        for (simplex_key, rebuilt) in neighbors_by_simplex {
            let simplex = tds
                .simplex(simplex_key)
                .ok_or(NeighborWiringError::MissingSimplex { simplex_key })?;
            let changed = rebuilt
                .iter()
                .enumerate()
                .filter(|&(slot, &neighbor)| simplex.neighbor_key(slot).flatten() != neighbor)
                .count();
            total_neighbor_slots_fixed = total_neighbor_slots_fixed.saturating_add(changed);

            tds.repair_neighbors_from_incidence(simplex_key, &rebuilt)
                .map_err(TdsError::from)?;
        }

        #[cfg(debug_assertions)]
        tracing::trace!(target: "delaunay::neighbors", neighbor_pointers_updated = total_neighbor_slots_fixed,
            "repair_neighbor_pointers: neighbor rebuild complete");
        // Ensure rebuilt topology is also coherently oriented (used by fixtures/tests that
        // construct simplices manually and rely on this utility to produce a fully valid TDS).
        tds.normalize_coherent_orientation()?;

        // Validate no cycles were introduced (debug mode only)
        #[cfg(debug_assertions)]
        validate_no_neighbor_cycles(tds)?;

        Ok(total_neighbor_slots_fixed)
    }

    /// Debug-only sanity check for neighbor pointers.
    ///
    /// This does **not** attempt to prove the neighbor graph is acyclic (triangulations
    /// naturally contain cycles). Instead, it ensures that walking neighbor pointers from a
    /// few sample simplices:
    /// - terminates (by visiting each discovered simplex at most once), and
    /// - does not encounter pointers to missing simplex keys.
    ///
    /// **Performance**: O(n·D) in the worst case for each sampled start simplex.
    ///
    /// # Errors
    /// Returns `NeighborWiring` if a neighbor pointer references a missing simplex key.
    #[cfg(debug_assertions)]
    fn validate_no_neighbor_cycles<U, V, const D: usize>(
        tds: &Tds<U, V, D>,
    ) -> Result<(), InsertionError> {
        validate_neighbor_walks(tds, tds.simplex_keys())?;
        tracing::trace!(target: "delaunay::neighbors", "validate_no_neighbor_cycles: neighbor walk terminated");
        Ok(())
    }

    /// Sample starts in caller order and keep one visited set per walk.
    #[cfg(debug_assertions)]
    fn validate_neighbor_walks<U, V, const D: usize>(
        tds: &Tds<U, V, D>,
        starts: impl Iterator<Item = SimplexKey>,
    ) -> Result<(), InsertionError> {
        let max_simplices = tds.number_of_simplices();
        for start_simplex in starts.take(10) {
            let mut visited: FastHashSet<SimplexKey> = FastHashSet::default();
            let mut to_visit = vec![start_simplex];
            visited.insert(start_simplex);

            while let Some(current) = to_visit.pop() {
                let simplex = tds
                    .simplex(current)
                    .ok_or(NeighborWiringError::MissingSimplex {
                        simplex_key: current,
                    })?;

                let Some(neighbors) = simplex.neighbor_keys() else {
                    continue;
                };

                for neighbor_opt in neighbors {
                    let Some(neighbor_key) = neighbor_opt else {
                        continue;
                    };

                    if neighbor_key == current
                        && !Tds::<U, V, D>::allows_periodic_self_neighbor(simplex)
                    {
                        return Err(NeighborWiringError::SelfNeighbor {
                            simplex_key: current,
                        }
                        .into());
                    }

                    if !tds.contains_simplex(neighbor_key) {
                        return Err(NeighborWiringError::MissingNeighborTarget {
                            simplex_key: current,
                            neighbor_key,
                        }
                        .into());
                    }

                    if visited.insert(neighbor_key) {
                        to_visit.push(neighbor_key);
                        if visited.len() > max_simplices {
                            return Err(NeighborWiringError::NeighborWalkExceededSimplexCount {
                                visited: visited.len(),
                                total: max_simplices,
                            }
                            .into());
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::repair_neighbor_pointers;
    use super::*;
    use crate::tests::repair_fixtures::sample_repair_diagnostics;

    #[cfg(feature = "count-calls")]
    use crate::call_counts::{self, Dimension, Operation};
    use crate::core::algorithms::flips::{
        DelaunayRepairHeuristicRebuildFailure, DelaunayRepairOrientationCanonicalizationFailure,
        DelaunayRepairPostconditionFailure, DelaunayRepairVerificationContext, FlipError,
    };
    use crate::core::algorithms::locate::InternalInconsistencySite;
    use crate::core::test_support::{
        single_simplex_tds, tds_from_specs, tds_with_square_vertices, tds_with_triangle_vertices,
        triangle_tds,
    };
    use crate::core::vertex::Vertex;
    #[cfg(debug_assertions)]
    use crate::tests::capture_filtered_trace;
    #[cfg(any(debug_assertions, feature = "count-calls"))]
    use crate::tests::capture_trace;
    use crate::topology::characteristics::euler::TopologyClassification;
    use crate::topology::traits::topological_space::TopologyKind;
    use crate::triangulation::validation::TopologyGuarantee;
    use crate::vertex;

    use slotmap::KeyData;
    #[cfg(all(not(debug_assertions), feature = "count-calls"))]
    use tracing::Level;
    #[cfg(all(debug_assertions, feature = "count-allocations"))]
    use tracing::subscriber::with_default;
    #[cfg(debug_assertions)]
    use tracing_subscriber::filter::filter_fn;
    #[cfg(all(debug_assertions, feature = "count-allocations"))]
    use tracing_subscriber::prelude::*;
    #[cfg(all(debug_assertions, feature = "count-allocations"))]
    use tracing_subscriber::registry;

    use std::assert_matches;
    use std::error::Error as StdError;
    use std::iter::once;

    fn subdivided_simplex_tds<const D: usize>(vertices: &[Vertex<(), D>]) -> Tds<(), (), D> {
        assert_eq!(vertices.len(), D + 2);
        let interior = D + 1;
        let simplices = (0..=D)
            .map(|omitted| {
                (0..=D)
                    .filter(|&index| index != omitted)
                    .chain(once(interior))
                    .collect()
            })
            .collect::<Vec<Vec<usize>>>();
        tds_from_specs(vertices, &simplices)
    }

    /// Return one mutual neighbor pair from a test TDS.
    fn first_neighbor_pair<U, V, const D: usize>(
        tds: &Tds<U, V, D>,
    ) -> Option<(SimplexKey, u8, SimplexKey, u8)> {
        for (simplex_key, simplex) in tds.simplices() {
            let Some(neighbors) = simplex.neighbor_keys() else {
                continue;
            };
            for (facet_idx, neighbor_opt) in neighbors.enumerate() {
                let Some(neighbor_key) = neighbor_opt else {
                    continue;
                };
                let Some(neighbor_simplex) = tds.simplex(neighbor_key) else {
                    continue;
                };
                let mirror_idx = simplex.mirror_facet_index(facet_idx, neighbor_simplex)?;
                let facet_idx = u8::try_from(facet_idx).ok()?;
                let mirror_idx = u8::try_from(mirror_idx).ok()?;
                return Some((simplex_key, facet_idx, neighbor_key, mirror_idx));
            }
        }
        None
    }

    /// Overwrites one neighbor slot so repair tests can construct invalid input.
    fn overwrite_neighbor_slot_for_test<U, V, const D: usize>(
        tds: &mut Tds<U, V, D>,
        simplex_key: SimplexKey,
        facet_idx: u8,
        neighbor: Option<SimplexKey>,
    ) {
        let simplex = tds
            .simplex_mut(simplex_key)
            .expect("test fixture simplex should exist");
        let mut neighbors: SmallBuffer<Option<SimplexKey>, MAX_PRACTICAL_DIMENSION_SIZE> = simplex
            .neighbor_keys()
            .map_or_else(SmallBuffer::new, Iterator::collect);
        neighbors.resize(D + 1, None);
        neighbors[usize::from(facet_idx)] = neighbor;
        simplex
            .set_neighbors_from_keys(neighbors)
            .expect("test fixture neighbor buffer should match simplex arity");
        tds.mark_topology_modified_for_test();
    }

    fn assert_exterior_cavity_excludes_flat_hull_cones<const D: usize>() {
        let mut vertices = vec![vertex!([0.0; D]).unwrap()];
        for axis in 0..D {
            let mut coordinates = [0.0; D];
            coordinates[axis] = 1.0;
            vertices.push(vertex!(coordinates).unwrap());
        }
        let tds = tds_from_specs(&vertices, &[(0..=D).collect()]);
        let mut coordinates = [0.0; D];
        coordinates[0] = 0.75;
        coordinates[1] = 0.75;
        let point = Point::try_new(coordinates).unwrap();

        // The unit simplex has sphere equation sum(x_i^2) = sum(x_i).
        // The query's exact power deficit is 3/8, so its sole simplex conflicts.
        // The facet opposite 0 is visible; those opposite e3,...,eD are
        // coplanar. Only the facets opposite e1 and e2 support physical cones.
        let conflicts = find_exterior_conflict_region(&tds, &point).unwrap();
        assert_eq!(conflicts.len(), 1);
        let boundary = exterior_cavity_boundary(&tds, &point, &conflicts).unwrap();
        assert_eq!(boundary.len(), 2);
        let mut omitted = boundary
            .iter()
            .map(|facet| {
                let simplex = tds.simplex(facet.simplex_key()).unwrap();
                let opposite = simplex.vertices()[usize::from(facet.facet_index())];
                tds.vertex(opposite).unwrap().uuid()
            })
            .collect::<Vec<_>>();
        omitted.sort_unstable();
        let mut expected = vec![vertices[1].uuid(), vertices[2].uuid()];
        expected.sort_unstable();
        assert_eq!(omitted, expected);
    }

    macro_rules! exterior_cavity_coplanar_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<exterior_cavity_excludes_flat_hull_cones_ $dim d>]() {
                    assert_exterior_cavity_excludes_flat_hull_cones::<$dim>();
                }
            }
        };
    }

    exterior_cavity_coplanar_tests!(2);
    exterior_cavity_coplanar_tests!(3);
    exterior_cavity_coplanar_tests!(4);
    exterior_cavity_coplanar_tests!(5);

    #[test]
    fn exterior_cavity_excludes_coplanar_surviving_hull_face_3d() {
        let vertices = [
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0, 0.0]).unwrap(),
            vertex!([2.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 2.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
        ];
        let tds = tds_from_specs(&vertices, &[vec![0, 1, 2, 4], vec![0, 2, 3, 4]]);
        let point = Point::try_new([1.0, -0.5, 0.0]).unwrap();
        // Exact centers are (1,1/2,1/2) and (3/4,1,1/2), with query power
        // deficits 1/4 and -3/4. Only ABCE conflicts; ACDE must survive.
        let conflicts = find_exterior_conflict_region(&tds, &point).unwrap();
        assert_eq!(conflicts.len(), 1);
        let boundary = exterior_cavity_boundary(&tds, &point, &conflicts).unwrap();
        assert_eq!(boundary.len(), 2);
        for facet in boundary {
            // The surviving ACD hull face is coplanar with the query and must
            // not produce a cone. Both physical cones come from ABCE's faces.
            assert_eq!(facet.simplex_key(), conflicts[0]);
            let simplex = tds.simplex(facet.simplex_key()).unwrap();
            let opposite = simplex.vertices()[usize::from(facet.facet_index())];
            let uuid = tds.vertex(opposite).unwrap().uuid();
            assert!(uuid == vertices[0].uuid() || uuid == vertices[1].uuid());
        }
    }

    #[test]
    fn test_topology_validation_context_display() {
        let cases = [
            (
                InsertionTopologyValidationContext::InvariantConversion,
                "topology validation failed",
            ),
            (
                InsertionTopologyValidationContext::PostInsertion,
                "post-insertion topology validation failed",
            ),
            (
                InsertionTopologyValidationContext::LocalRepair,
                "local topology validation failed",
            ),
            (
                InsertionTopologyValidationContext::StructuralRepair,
                "structural topology validation failed",
            ),
            (
                InsertionTopologyValidationContext::StaleIncidentSimplexRepair,
                "truly isolated vertex detected during stale incident-simplex repair",
            ),
            (
                InsertionTopologyValidationContext::PositiveOrientationPromotion,
                "positive-orientation promotion failed to converge",
            ),
            (
                InsertionTopologyValidationContext::DelaunayRepair,
                "topology invalid after Delaunay repair",
            ),
        ];

        for (context, expected) in cases {
            assert_eq!(context.to_string(), expected);
        }
    }

    #[test]
    fn test_hull_extension_reason_exposes_typed_sources() {
        let predicate_source = CoordinateConversionError::InvalidSimplexPointCount {
            actual: 2,
            expected: 3,
            dimension: 2,
        };
        let predicate_reason = HullExtensionReason::PredicateFailed {
            source: predicate_source.clone(),
        };
        let predicate_error = StdError::source(&predicate_reason)
            .and_then(|source| source.downcast_ref::<CoordinateConversionError>());
        assert_eq!(predicate_error, Some(&predicate_source));

        let tds_source = TdsError::InconsistentDataStructure {
            message: "missing boundary facet".to_string(),
        };
        let tds_reason = HullExtensionReason::Tds {
            source: tds_source.clone(),
        };
        let tds_error =
            StdError::source(&tds_reason).and_then(|source| source.downcast_ref::<TdsError>());
        assert_eq!(tds_error, Some(&tds_source));

        let insertion_error = InsertionError::HullExtension {
            reason: tds_reason.clone(),
        };
        assert_eq!(
            insertion_error_kind(&insertion_error),
            InsertionErrorKind::HullExtension
        );
        let insertion_source = StdError::source(&insertion_error)
            .and_then(|source| source.downcast_ref::<HullExtensionReason>());
        assert_matches!(
            insertion_source,
            Some(HullExtensionReason::Tds { source: _ })
        );

        // Bootstrap can retry a geometric obstruction, but perturbing the
        // point cannot fix a predicate failure or a broken TDS.
        for (reason, retryable) in [
            (HullExtensionReason::NoVisibleFacets, true),
            (tds_reason, false),
            (predicate_reason, false),
        ] {
            let stage = InitialSimplexUnexpectedInsertionStage::HullExtension { reason };
            assert_eq!(
                InsertionError::can_retry_initial_simplex_stage(&stage),
                retryable
            );
        }
    }

    /// Macro to generate cavity replacement filling tests for different dimensions.
    macro_rules! test_fill_cavity_replacing_simplices {
        ($dim:literal, $initial_vertices:expr, $new_vertex:expr, $expected_facets:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_fill_cavity_replacing_simplices_ $dim d>]() {
                    // Create initial simplex
                    let vertices = $initial_vertices;
                    let mut dt = single_simplex_tds(&vertices);
                    let tds = &mut dt;

                    // Insert new vertex
                    let new_vertex = $new_vertex;
                    let new_vkey = tds.insert_vertex_with_mapping(new_vertex).unwrap();

                    // Find the single simplex and create boundary facets (one per face)
                    let simplex_key = tds.simplex_keys().next().unwrap();
                    let boundary_facets: Vec<FacetHandle> = (0..=$dim)
                        .map(|i| FacetHandle::from_validated(simplex_key, i))
                        .collect();

                    // Verify expected number of facets
                    assert_eq!(boundary_facets.len(), $expected_facets);

                    // Fill the replacement cavity.
                    let new_simplices =
                        fill_cavity_replacing_simplices(tds, new_vkey, &boundary_facets).unwrap();

                    // Should create one simplex per boundary facet
                    assert_eq!(new_simplices.len(), $expected_facets);

                    // Wire neighbors (glue new simplices to the original simplex's facets)
                    wire_cavity_neighbors(
                        tds,
                        &new_simplices,
                        boundary_facets.iter().copied(),
                        None,
                    )
                    .unwrap();

                    // Validate neighbor consistency
                    assert!(
                        tds.is_valid().is_ok(),
                        "TDS should be valid after cavity filling and neighbor wiring: {:?}",
                        tds.is_valid().err()
                    );

                    // Verify all new simplices have correct vertex count
                    for &simplex_key in &new_simplices {
                        let simplex = tds.simplex(simplex_key).unwrap();
                        assert_eq!(
                            simplex.number_of_vertices(),
                            $dim + 1,
                            "New simplex should have D+1 vertices"
                        );
                    }
                }
            }
        };
    }

    // Generate tests for dimensions 2-5
    test_fill_cavity_replacing_simplices!(
        2,
        vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ],
        vertex!([0.5, 0.5]).unwrap(),
        3 // D+1 facets for a 2-simplex
    );

    test_fill_cavity_replacing_simplices!(
        3,
        vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
        ],
        vertex!([0.25, 0.25, 0.25]).unwrap(),
        4 // D+1 facets for a 3-simplex
    );

    test_fill_cavity_replacing_simplices!(
        4,
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
        ],
        vertex!([0.2, 0.2, 0.2, 0.2]).unwrap(),
        5 // D+1 facets for a 4-simplex
    );

    test_fill_cavity_replacing_simplices!(
        5,
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
        ],
        vertex!([0.15, 0.15, 0.15, 0.15, 0.15]).unwrap(),
        6 // D+1 facets for a 5-simplex
    );

    #[cfg(feature = "count-calls")]
    #[test]
    fn cavity_trace_preserves_predicate_counts_and_facet_provenance() {
        let mut original = single_simplex_tds(&[
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ]);
        let apex = original
            .insert_vertex_with_mapping(vertex!([0.25, 0.25]).unwrap())
            .unwrap();
        let key = original.simplex_keys().next().unwrap();
        let facets = [0, 1, 2].map(|index| FacetHandle::from_validated(key, index));
        let fill = |level| {
            let mut tds = original.clone();
            call_counts::reset();
            let (created, output) = capture_trace("delaunay::cavity", level, || {
                fill_cavity_replacing_simplices(&mut tds, apex, &facets).unwrap()
            });
            let calls = call_counts::take().get(Operation::Orientation, Dimension::Exact(2));
            let vertices = created
                .iter()
                .map(|&simplex| tds.simplex(simplex).unwrap().vertices().to_vec())
                .collect::<Vec<_>>();
            (calls, vertices, output)
        };
        let (expected, baseline, _) = fill(Level::INFO);
        assert_eq!(baseline.len(), 3);
        let (actual, traced, output) = fill(Level::TRACE);
        assert_eq!(traced, baseline);
        assert_eq!(actual, expected);
        if cfg!(debug_assertions) {
            assert_eq!(output.matches("created simplex provenance").count(), 3);
            assert!(output.contains("source_boundary_simplex="), "{output}");
            assert!(output.contains("source_facet_index=2"), "{output}");
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    fn periodic_neighbor_trace_recognizes_reciprocal_lifted_facets() {
        let mut tds = Tds::<(), (), 2>::empty();
        let [a, b, c] = [[0., 0.], [0., 0.5], [0.5, 0.]].map(|coords| {
            tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                .unwrap()
        });
        let left = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_periodic(vec![a, b, c], vec![[0; 2]; 3]).unwrap(),
            )
            .unwrap();
        let right = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_periodic(vec![a, a, b], vec![[0; 2], [1, 0], [0; 2]]).unwrap(),
            )
            .unwrap();
        set_neighbor(&mut tds, left, 2, Some(right)).unwrap();
        set_neighbor(&mut tds, right, 1, Some(left)).unwrap();

        let trace = |tds: &Tds<(), (), 2>| {
            capture_trace("delaunay::neighbors", Level::TRACE, || {
                trace_cavity_neighbor_symmetry(tds, &[left, right]);
            })
            .1
        };
        let symmetric = trace(&tds);
        assert!(symmetric.contains("mismatches=0"), "{symmetric}");
        set_neighbor(&mut tds, right, 1, None).unwrap();
        let asymmetric = trace(&tds);
        assert!(asymmetric.contains("mismatches=1"), "{asymmetric}");
        assert!(
            asymmetric.contains("asymmetric neighbor pointer"),
            "{asymmetric}"
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    fn cavity_trace_bounds_duplicate_handles_but_reports_all_instances() {
        let mut tds = single_simplex_tds(&[
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ]);
        let apex = tds
            .insert_vertex_with_mapping(vertex![0.25, 0.25].unwrap())
            .unwrap();
        let face = FacetHandle::from_validated(tds.simplex_keys().next().unwrap(), 0);
        let handles = filter_fn(|meta| {
            meta.target() == "delaunay::cavity" && meta.fields().field("handles").is_some()
        });
        let (_, trace) = capture_filtered_trace(handles, || {
            fill_cavity_replacing_simplices(&mut tds, apex, &[face; 20])
        });
        assert!(trace.contains("instances=20"), "{trace}");
        assert_eq!(trace.matches(&format!("{face:?}")).count(), 16);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn cavity_field_filters_select_only_the_requested_scans() {
        for (field, expected) in [
            ("duplicate_facets", (true, false, false)),
            ("ridge_internal", (false, true, false)),
            ("ridge_vertices", (false, true, true)),
            ("simplex_key", (false, false, false)),
        ] {
            let filter = filter_fn(move |meta| {
                meta.target() == "delaunay::cavity" && meta.fields().field(field).is_some()
            });
            let (trace, _) = capture_filtered_trace(filter, CavityTrace::current);
            assert_eq!(
                (
                    trace.duplicate_facets,
                    trace.ridge_counts,
                    trace.ridge_vertices
                ),
                expected,
                "{field}"
            );
        }
    }

    // Error case tests

    #[test]
    fn test_fill_cavity_replacing_simplices_with_invalid_vertex_key() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        let invalid_vkey = VertexKey::from(KeyData::from_ffi(u64::MAX));
        let simplex_key = tds.simplex_keys().next().unwrap();
        let boundary_facets: Vec<FacetHandle> = (0..=2)
            .map(|i| FacetHandle::from_validated(simplex_key, i))
            .collect();

        let result = fill_cavity_replacing_simplices(tds, invalid_vkey, &boundary_facets);
        assert_matches!(
            result,
            Err(InsertionError::CavityFilling {
                reason: CavityFillingError::MissingInsertedVertex { .. },
            }),
            "Expected CavityFilling error, got: {result:?}"
        );
    }

    #[test]
    fn test_fill_cavity_replacing_simplices_with_invalid_facet_simplex() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        let new_vkey = tds
            .insert_vertex_with_mapping(vertex!([0.5, 0.5]).unwrap())
            .unwrap();
        let invalid_simplex_key = SimplexKey::from(KeyData::from_ffi(u64::MAX));
        let invalid_boundary_facets: Vec<FacetHandle> = (0..=2)
            .map(|i| FacetHandle::from_validated(invalid_simplex_key, i))
            .collect();

        let result = fill_cavity_replacing_simplices(tds, new_vkey, &invalid_boundary_facets);
        assert!(result.is_err());
        assert_matches!(
            result,
            Err(InsertionError::CavityFilling {
                reason: CavityFillingError::MissingBoundarySimplex { .. },
            })
        );
    }

    #[test]
    fn test_fill_cavity_replacing_simplices_with_invalid_facet_index() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        let new_vkey = tds
            .insert_vertex_with_mapping(vertex!([0.5, 0.5]).unwrap())
            .unwrap();
        let simplex_key = tds.simplex_keys().next().unwrap();
        let original_simplex_count = tds.number_of_simplices();
        let invalid_boundary_facets = vec![FacetHandle::from_validated(simplex_key, 3)];

        let result = fill_cavity_replacing_simplices(tds, new_vkey, &invalid_boundary_facets);

        assert_matches!(
            result,
            Err(InsertionError::CavityFilling {
                reason: CavityFillingError::InvalidFacetIndex { .. },
            })
        );
        assert_eq!(
            tds.number_of_simplices(),
            original_simplex_count,
            "invalid facet index must fail before inserting replacement simplices"
        );
    }

    #[test]
    fn test_wire_cavity_neighbors_with_invalid_simplices() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        let mut invalid_simplices = SimplexKeyBuffer::new();
        invalid_simplices.push(SimplexKey::from(KeyData::from_ffi(u64::MAX)));
        invalid_simplices.push(SimplexKey::from(KeyData::from_ffi(u64::MAX - 1)));

        let result = wire_cavity_neighbors(tds, &invalid_simplices, [], None);
        assert!(result.is_err());
        assert_matches!(
            result,
            Err(InsertionError::NeighborWiring {
                reason: NeighborWiringError::MissingSimplex { .. },
            })
        );
    }

    #[test]
    fn test_wire_cavity_neighbors_errors_on_unmatched_external_facet() {
        let (mut tds, [v0, v1, v2]) = tds_with_triangle_vertices();
        let v3 = tds
            .insert_vertex_with_mapping(vertex!([2.0, 2.0]).unwrap())
            .unwrap();
        let v4 = tds
            .insert_vertex_with_mapping(vertex!([3.0, 2.0]).unwrap())
            .unwrap();
        let v5 = tds
            .insert_vertex_with_mapping(vertex!([2.0, 3.0]).unwrap())
            .unwrap();

        let new_simplex = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2], None).unwrap(),
            )
            .unwrap();
        let external_simplex = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v3, v4, v5], None).unwrap(),
            )
            .unwrap();

        let mut new_simplices = SimplexKeyBuffer::new();
        new_simplices.push(new_simplex);

        let err = wire_cavity_neighbors(
            &mut tds,
            &new_simplices,
            [FacetHandle::from_validated(external_simplex, 0)],
            None,
        )
        .unwrap_err();

        assert_matches!(
            err,
            InsertionError::NeighborWiring {
                reason: NeighborWiringError::ExternalFacetNotFound {
                    simplex_key,
                    facet_index: 0,
                    ..
                },
            } if simplex_key == external_simplex
        );
    }

    #[test]
    fn test_wire_cavity_neighbors_errors_on_already_shared_external_facet() {
        let (mut tds, [v0, v1, v2]) = tds_with_triangle_vertices();
        let v3 = tds
            .insert_vertex_with_mapping(vertex!([0.0, -1.0]).unwrap())
            .unwrap();
        let v4 = tds
            .insert_vertex_with_mapping(vertex!([2.0, 0.0]).unwrap())
            .unwrap();

        let new_simplex_a = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2], None).unwrap(),
            )
            .unwrap();
        let new_simplex_b = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v1, v0, v3], None).unwrap(),
            )
            .unwrap();
        let external_simplex = tds
            .insert_simplex_bypassing_topology_checks_for_test(
                Simplex::try_new_with_data(vec![v0, v1, v4], None).unwrap(),
            )
            .unwrap();

        let mut new_simplices = SimplexKeyBuffer::new();
        new_simplices.push(new_simplex_a);
        new_simplices.push(new_simplex_b);

        let err = wire_cavity_neighbors(
            &mut tds,
            &new_simplices,
            [FacetHandle::from_validated(external_simplex, 2)],
            None,
        )
        .unwrap_err();

        assert_matches!(
            err,
            InsertionError::NeighborWiring {
                reason: NeighborWiringError::ExternalFacetAlreadyShared {
                    simplex_key,
                    facet_index: 2,
                    existing_incidents: 2,
                    ..
                },
            } if simplex_key == external_simplex
        );
    }

    #[test]
    fn test_external_facets_for_boundary_errors_on_missing_internal_simplex() {
        let tds: Tds<(), (), 2> = Tds::empty();
        let missing_simplex = SimplexKey::from(KeyData::from_ffi(u64::MAX));
        let mut internal_simplices = SimplexKeyBuffer::new();
        internal_simplices.push(missing_simplex);
        let boundary_facets = [FacetHandle::from_validated(missing_simplex, 0)];

        let err =
            external_facets_for_boundary(&tds, &internal_simplices, &boundary_facets).unwrap_err();

        assert_matches!(
            err,
            InsertionError::NeighborWiring {
                reason: NeighborWiringError::MissingSimplex { simplex_key },
            } if simplex_key == missing_simplex
        );
    }

    #[test]
    fn test_external_facets_for_boundary_errors_on_missing_neighbor_simplex() {
        let (mut tds, _, simplex_key) = triangle_tds();
        let missing_neighbor = SimplexKey::from(KeyData::from_ffi(u64::MAX - 1));
        tds.simplex_mut(simplex_key)
            .unwrap()
            .set_neighbors_from_keys(vec![Some(missing_neighbor), None, None])
            .unwrap();

        let mut internal_simplices = SimplexKeyBuffer::new();
        internal_simplices.push(simplex_key);
        let boundary_facets = [FacetHandle::from_validated(simplex_key, 0)];

        let err =
            external_facets_for_boundary(&tds, &internal_simplices, &boundary_facets).unwrap_err();

        assert_matches!(
            err,
            InsertionError::NeighborWiring {
                reason: NeighborWiringError::MissingSimplex { simplex_key },
            } if simplex_key == missing_neighbor
        );
    }

    #[test]
    fn test_external_facets_for_boundary_finds_shared_edge_only() {
        // Two triangles share one edge; only that edge should be returned as an external facet.
        let (mut tds, [v0, v1, v2, v3]) = tds_with_square_vertices();

        let c1 = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2], None).unwrap(),
            )
            .unwrap();
        let c2 = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v1, v0, v3], None).unwrap(),
            )
            .unwrap();

        repair_neighbor_pointers(&mut tds).unwrap();

        let mut internal_simplices = SimplexKeyBuffer::new();
        internal_simplices.push(c1);

        // Internal set has a single simplex, so all its facets are boundary facets.
        let boundary_facets: Vec<FacetHandle> = (0..=2)
            .map(|i| FacetHandle::from_validated(c1, i))
            .collect();

        let external_facets =
            external_facets_for_boundary(&tds, &internal_simplices, &boundary_facets).unwrap();
        assert_eq!(external_facets.len(), 1);

        let external = external_facets[0];
        assert_eq!(external.simplex_key(), c2);

        let simplex = tds.simplex(external.simplex_key()).unwrap();
        let facet_idx = usize::from(external.facet_index());

        let mut edge: SmallBuffer<VertexKey, 2> = SmallBuffer::new();
        for (i, &vkey) in simplex.vertices().iter().enumerate() {
            if i != facet_idx {
                edge.push(vkey);
            }
        }
        assert_eq!(edge.len(), 2);
        assert!(edge.contains(&v0));
        assert!(edge.contains(&v1));
    }

    #[test]
    fn test_fill_cavity_replacing_simplices_with_empty_boundary_facets() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        let new_vkey = tds
            .insert_vertex_with_mapping(vertex!([0.5, 0.5]).unwrap())
            .unwrap();
        let empty_facets: Vec<FacetHandle> = vec![];
        let result = fill_cavity_replacing_simplices(tds, new_vkey, &empty_facets);

        assert!(result.is_ok());
        assert_eq!(result.unwrap().len(), 0);
    }

    #[test]
    fn test_fill_cavity_replacing_simplices_errors_on_boundary_simplex_wrong_vertex_count() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        // Insert a new vertex (apex)
        let new_vkey = tds
            .insert_vertex_with_mapping(vertex!([0.5, 0.5]).unwrap())
            .unwrap();

        // Corrupt the single boundary simplex by adding one extra vertex key.
        let simplex_key = tds.simplex_keys().next().unwrap();
        let extra_vkey = tds.simplex(simplex_key).unwrap().vertices()[0];
        tds.simplex_mut(simplex_key)
            .unwrap()
            .push_vertex_key(extra_vkey);

        let boundary_facets = vec![FacetHandle::from_validated(simplex_key, 0)];
        let err = fill_cavity_replacing_simplices(tds, new_vkey, &boundary_facets).unwrap_err();

        assert_matches!(
            err,
            InsertionError::CavityFilling {
                reason: CavityFillingError::WrongSimplexArity { .. },
            }
        );
    }

    #[test]
    fn test_wire_cavity_neighbors_reports_non_manifold_topology() {
        // Three triangles sharing the same edge (v_a,v_b) is non-manifold in 2D.
        let (mut tds, [v_a, v_b, v_c]) = tds_with_triangle_vertices();
        let v_d = tds
            .insert_vertex_with_mapping(vertex!([0.0, -1.0]).unwrap())
            .unwrap();
        let v_e = tds
            .insert_vertex_with_mapping(vertex!([1.0, 1.0]).unwrap())
            .unwrap();

        let c1 = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_a, v_b, v_c], None).unwrap(),
            )
            .unwrap();
        let c2 = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_a, v_b, v_d], None).unwrap(),
            )
            .unwrap();
        let c3 = tds
            .insert_simplex_bypassing_topology_checks_for_test(
                Simplex::try_new_with_data(vec![v_a, v_b, v_e], None).unwrap(),
            )
            .unwrap();

        let mut new_simplices = SimplexKeyBuffer::new();
        new_simplices.push(c1);
        new_simplices.push(c2);
        new_simplices.push(c3);

        let err = wire_cavity_neighbors(&mut tds, &new_simplices, [], None).unwrap_err();
        assert_matches!(
            err,
            InsertionError::NonManifoldTopology {
                simplex_count: 3,
                ..
            }
        );
    }

    #[test]
    fn test_wire_cavity_neighbors_errors_on_wrong_simplex_arity() {
        // Force a 2D simplex away from triangle arity so wiring reports the invariant directly.
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        let simplex_key = tds.simplex_keys().next().unwrap();
        let vkey0 = tds.simplex(simplex_key).unwrap().vertices()[0];

        {
            let simplex = tds.simplex_mut(simplex_key).unwrap();
            simplex.push_vertex_key(vkey0);
        }

        let mut new_simplices = SimplexKeyBuffer::new();
        new_simplices.push(simplex_key);

        let err = wire_cavity_neighbors(tds, &new_simplices, [], None).unwrap_err();
        assert_matches!(
            err,
            InsertionError::NeighborWiring {
                reason: NeighborWiringError::WrongSimplexArity {
                    simplex_key: key,
                    expected: 3,
                    found: 4,
                },
            } if key == simplex_key
        );
    }

    #[test]
    fn test_neighbor_wiring_error_facet_index_overflow_variant_remains_distinct() {
        let err = NeighborWiringError::FacetIndexOverflow {
            facet_index: usize::from(u8::MAX) + 1,
            max: u8::MAX,
        };

        assert_matches!(
            err,
            NeighborWiringError::FacetIndexOverflow {
                facet_index,
                max: u8::MAX,
            } if facet_index == usize::from(u8::MAX) + 1
        );
    }

    #[test]
    fn test_neighbor_wiring_error_wrong_simplex_arity_reports_expected_and_found() {
        let simplex_key = SimplexKey::from(KeyData::from_ffi(42));
        let err = NeighborWiringError::WrongSimplexArity {
            simplex_key,
            expected: 3,
            found: 2,
        };

        assert_matches!(
            &err,
            NeighborWiringError::WrongSimplexArity {
                simplex_key: key,
                expected: 3,
                found: 2,
            } if *key == simplex_key
        );
        assert!(err.to_string().contains("expected 3"));
        assert!(err.to_string().contains("has 2 vertices"));
    }

    #[test]
    fn test_neighbor_rebuild_error_unexpected_preserves_typed_source() {
        let source = InsertionError::DuplicateCoordinates {
            coordinates: CoordinateValues::from([0.0, 0.0]),
        };

        let err = NeighborRebuildError::from(source.clone());

        match err {
            NeighborRebuildError::Unexpected { source: observed } => {
                assert_eq!(observed.as_ref(), &source);
            }
            other => panic!("expected unexpected neighbor repair error, got {other:?}"),
        }
    }

    #[test]
    fn spatial_index_construction_error_preserves_typed_reason() {
        let err = InsertionError::from(HashGridIndexError::NonPositiveCellSize { value: 0.0 });

        assert_matches!(
            &err,
            InsertionError::SpatialIndexConstruction {
                reason: SpatialIndexConstructionFailure::NonPositiveCellSize {
                    value: CoordinateConversionValue::Scalar(value),
                },
            } if value.get() == 0.0
        );

        assert!(!err.is_retryable());
    }

    #[test]
    fn perturbed_coordinate_error_is_not_retryable() {
        let source = CoordinateValidationError::InvalidCoordinate {
            coordinate_index: 0,
            coordinate_value: InvalidCoordinateValue::Nan,
            dimension: 2,
        };
        let err = InsertionError::PerturbedCoordinateInvalid { source };

        assert!(!err.is_retryable());
    }

    #[test]
    fn initial_simplex_unexpected_stage_preserves_retryability() {
        let reason = CavityFillingError::InitialSimplexConstruction {
            reason: InitialSimplexConstructionError::UnexpectedInsertionStage {
                reason: Box::new(InitialSimplexUnexpectedInsertionStage::ConflictRegion {
                    source: ConflictError::NonManifoldFacet {
                        facet_hash: 0xabc,
                        simplex_count: 3,
                    },
                }),
            },
        };
        assert!(InsertionError::CavityFilling { reason }.is_retryable());

        let reason = CavityFillingError::InitialSimplexConstruction {
            reason: InitialSimplexConstructionError::UnexpectedInsertionStage {
                reason: Box::new(InitialSimplexUnexpectedInsertionStage::Location {
                    source: LocateError::InvalidSimplex {
                        simplex_key: SimplexKey::from(KeyData::from_ffi(7)),
                    },
                }),
            },
        };
        assert!(!InsertionError::CavityFilling { reason }.is_retryable());
    }

    #[test]
    fn test_delaunay_repair_error_kind_covers_all_variants() {
        let cases = [
            (
                DelaunayRepairError::NonConvergent {
                    max_flips: 42,
                    diagnostics: Box::new(sample_repair_diagnostics()),
                },
                DelaunayRepairErrorKind::NonConvergent,
            ),
            (
                DelaunayRepairError::PostconditionFailed {
                    reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected {
                        simplex_count: 1,
                    }),
                },
                DelaunayRepairErrorKind::PostconditionFailed,
            ),
            (
                DelaunayRepairError::VerificationFailed {
                    context: DelaunayRepairVerificationContext::StrictValidation,
                    source: Box::new(FlipError::DegenerateSimplex),
                },
                DelaunayRepairErrorKind::VerificationFailed,
            ),
            (
                DelaunayRepairError::OrientationCanonicalizationFailed {
                    reason: Box::new(
                        DelaunayRepairOrientationCanonicalizationFailure::AfterFlipRepair {
                            source: Box::new(InsertionError::DuplicateCoordinates {
                                coordinates: CoordinateValues::from([0.0, 0.0]),
                            }),
                        },
                    ),
                },
                DelaunayRepairErrorKind::OrientationCanonicalizationFailed,
            ),
            (
                DelaunayRepairError::InvalidTopology {
                    required: TopologyGuarantee::PLManifold,
                    found: TopologyGuarantee::Pseudomanifold,
                    message: "repair requires PL topology",
                },
                DelaunayRepairErrorKind::InvalidTopology,
            ),
            (
                DelaunayRepairError::HeuristicRebuildFailed {
                    reason: Box::new(
                        DelaunayRepairHeuristicRebuildFailure::RecursionDepthExceeded {
                            max_depth: 1,
                        },
                    ),
                },
                DelaunayRepairErrorKind::HeuristicRebuildFailed,
            ),
            (
                DelaunayRepairError::from(FlipError::DegenerateSimplex),
                DelaunayRepairErrorKind::Flip,
            ),
        ];

        for (source, expected_kind) in cases {
            assert_eq!(DelaunayRepairErrorKind::from(&source), expected_kind);
        }
    }

    /// Preserve the typed incidence failure so callers can diagnose the broken index.
    #[test]
    fn incidence_index_failure_survives_validation_conversion() {
        let cause = VertexIncidenceIndexError::VertexCountMismatch {
            expected: 3,
            actual: 2,
        };
        let error = TdsError::InvalidIncidenceIndex {
            source: cause.clone(),
        };
        assert_eq!(
            TdsErrorKind::from(&error),
            TdsErrorKind::InvalidIncidenceIndex
        );
        let failure = TdsValidationFailure::from(error);
        assert_eq!(
            StdError::source(&failure)
                .and_then(|source| source.downcast_ref::<VertexIncidenceIndexError>()),
            Some(&cause),
        );
    }

    /// Keep the failed repair stage visible and prevent a retry after repair stalls.
    #[test]
    fn stalled_facet_repair_retains_stage_and_is_not_retryable() {
        for stage in [
            CavityRepairStage::PrimaryInsertion,
            CavityRepairStage::FanTriangulation,
        ] {
            let cause = CavityFillingError::FacetRepairStalled {
                stage,
                iteration: 2,
                remaining_facets: 3,
            };
            let error = InsertionError::from(cause.clone());
            assert!(!error.is_retryable());
            assert_eq!(
                insertion_error_kind(&error),
                InsertionErrorKind::CavityFilling
            );
            assert_eq!(error, InsertionError::CavityFilling { reason: cause });
        }
    }

    #[test]
    fn test_repair_budget_error_is_not_retryable() {
        let source = InsertionError::MaxSimplicesRemovedExceeded {
            max_simplices_removed: 2,
            attempted: 3,
        };

        assert!(!source.is_retryable());
    }

    #[test]
    fn test_insertion_retryability_covers_tds_source_kinds() {
        let geometric = InsertionError::TopologyValidation {
            source: TdsError::Geometric {
                source: GeometricError::DegenerateOrientation {
                    message: "det=0".to_string(),
                },
            },
        };
        let structural = InsertionError::TopologyValidation {
            source: TdsError::InconsistentDataStructure {
                message: "dangling neighbor".to_string(),
            },
        };

        assert!(geometric.is_retryable());
        assert!(!structural.is_retryable());
    }

    #[test]
    fn test_tds_validation_failure_preserves_explicit_input_context() {
        let duplicate = TdsValidationFailure::from(TdsError::DuplicateExplicitSimplices {
            existing_simplex_index: 0,
            duplicate_simplex_index: 2,
            vertex_indices: vec![0, 1, 2],
        });
        assert_matches!(
            duplicate,
            TdsValidationFailure::DuplicateExplicitSimplices {
                existing_simplex_index: 0,
                duplicate_simplex_index: 2,
                vertex_indices,
            } if vertex_indices == [0, 1, 2]
        );

        let overshared_facet =
            TdsValidationFailure::from(TdsError::ExplicitFacetSharingViolation {
                facet_key: 42,
                facet_vertex_indices: vec![0, 1],
                existing_incident_count: 2,
                attempted_incident_count: 3,
                max_incident_count: 2,
                candidate_simplex_index: 4,
                candidate_facet_index: 2,
            });
        assert_matches!(
            overshared_facet,
            TdsValidationFailure::ExplicitFacetSharingViolation {
                facet_key: 42,
                facet_vertex_indices,
                existing_incident_count: 2,
                attempted_incident_count: 3,
                max_incident_count: 2,
                candidate_simplex_index: 4,
                candidate_facet_index: 2,
            } if facet_vertex_indices == [0, 1]
        );
    }

    #[test]
    fn tds_validation_failure_preserves_orientation_orderings() {
        let simplex1_key = SimplexKey::from(KeyData::from_ffi(1));
        let simplex2_key = SimplexKey::from(KeyData::from_ffi(2));
        let simplex1_uuid = Uuid::from_u128(1);
        let simplex2_uuid = Uuid::from_u128(2);
        let first = VertexKey::from(KeyData::from_ffi(3));
        let second = VertexKey::from(KeyData::from_ffi(4));
        let source = TdsError::OrientationViolation {
            simplex1_key,
            simplex1_uuid,
            simplex2_key,
            simplex2_uuid,
            simplex1_facet_index: 0,
            simplex2_facet_index: 1,
            facet_vertices: vec![first, second],
            simplex2_facet_vertices: vec![second, first],
            observed_odd_permutation: true,
            expected_odd_permutation: false,
        };
        assert_eq!(
            TdsValidationFailure::from(source),
            TdsValidationFailure::OrientationViolation {
                simplex1_key,
                simplex1_uuid,
                simplex2_key,
                simplex2_uuid,
                simplex1_facet_index: 0,
                simplex2_facet_index: 1,
                facet_vertex_orderings: Box::new([vec![first, second], vec![second, first]]),
                observed_odd_permutation: true,
                expected_odd_permutation: false,
            }
        );
    }

    #[test]
    fn structural_diagnostics_retain_typed_context_and_are_not_retryable() {
        let sources = [
            TdsError::VertexIncidenceCountMismatch {
                actual: 2,
                expected: 3,
            },
            TdsError::ContradictoryOrientationConstraints {
                simplex1_uuid: Uuid::from_u128(1),
                simplex2_uuid: Uuid::from_u128(2),
            },
        ];
        assert_eq!(
            TdsErrorKind::from(&sources[0]),
            TdsErrorKind::VertexIncidenceCountMismatch
        );
        assert_eq!(
            TdsErrorKind::from(&sources[1]),
            TdsErrorKind::ContradictoryOrientationConstraints
        );
        let [incidence, orientation] = sources.map(TdsValidationFailure::from);
        assert_matches!(
            incidence,
            TdsValidationFailure::VertexIncidenceCountMismatch {
                actual: 2,
                expected: 3
            }
        );
        assert_matches!(
            orientation,
            TdsValidationFailure::ContradictoryOrientationConstraints { simplex1_uuid, simplex2_uuid }
                if simplex1_uuid.as_u128() == 1 && simplex2_uuid.as_u128() == 2
        );
        assert!(!InsertionError::is_tds_validation_failure_retryable(
            &incidence
        ));
        assert!(!InsertionError::is_tds_validation_failure_retryable(
            &orientation
        ));
    }

    #[test]
    fn tds_validation_failure_preserves_duplicate_evidence() {
        let simplex_id = Uuid::from_u128(1);
        let duplicate_id = Uuid::from_u128(2);
        let duplicate = TdsValidationFailure::from(TdsError::DuplicateSimplices {
            simplex_pairs: vec![[simplex_id, duplicate_id]],
            message: "periodic identity collision".to_string(),
        });
        assert_matches!(
            duplicate,
            TdsValidationFailure::DuplicateSimplices { simplex_pairs, .. }
                if simplex_pairs == [[simplex_id, duplicate_id]]
        );

        let vertex_keys = [1, 2].map(|key| VertexKey::from(KeyData::from_ffi(key)));
        let vertex_uuids = [3, 4].map(Uuid::from_u128);
        let coordinates = CoordinateValues::from([0.0, 1.0]);
        let source = TdsError::DuplicateCoordinatesInSimplex {
            simplex_id,
            vertex_keys,
            vertex_uuids,
            coordinates: coordinates.clone(),
        };
        assert_eq!(
            TdsValidationFailure::from(source),
            TdsValidationFailure::DuplicateCoordinatesInSimplex {
                simplex_id,
                vertex_keys,
                vertex_uuids,
                coordinates,
            }
        );
    }

    #[test]
    fn test_robust_fallback_context_preserves_initial_repair_source() {
        let initial = DelaunayRepairError::PostconditionFailed {
            reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected { simplex_count: 1 }),
        };
        let context = DelaunayRepairFailureContext::LocalRepairRobustFallback {
            initial: Box::new(initial),
        };

        let msg = context.to_string();
        assert!(msg.contains("local repair failed"));
        assert!(msg.contains("disconnected the triangulation"));
        assert!(msg.contains("robust fallback also failed"));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Covers retryability for each structured cavity-filling payload"
    )]
    fn test_cavity_filling_retryability_inspects_construction_payloads() {
        let geometry_failure = TdsValidationFailure::Geometric {
            source: GeometricError::DegenerateOrientation {
                message: "near-degenerate".to_string(),
            },
        };
        let structural_failure = TdsValidationFailure::InconsistentDataStructure {
            message: "dangling link".to_string(),
        };
        let facet_failure = TdsValidationFailure::FacetSharingViolation {
            facet_key: 0x1234,
            existing_incident_count: 2,
            attempted_incident_count: 3,
            max_incident_count: 2,
            candidate_simplex_uuid: Uuid::nil(),
            candidate_facet_index: 1,
        };
        let facet_message = facet_failure.to_string();
        assert!(facet_message.contains("exceeds incident-simplex limit"));
        assert!(!facet_message.contains("after inserting candidate simplex"));

        assert!(
            InsertionError::CavityFilling {
                reason: CavityFillingError::SimplexInsertion {
                    reason: TdsConstructionFailure::Validation {
                        reason: geometry_failure.clone(),
                    },
                },
            }
            .is_retryable()
        );
        assert!(
            InsertionError::CavityFilling {
                reason: CavityFillingError::SimplexInsertion {
                    reason: TdsConstructionFailure::Validation {
                        reason: facet_failure,
                    },
                },
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::CavityFilling {
                reason: CavityFillingError::SimplexInsertion {
                    reason: TdsConstructionFailure::Validation {
                        reason: structural_failure,
                    },
                },
            }
            .is_retryable()
        );
        assert!(
            InsertionError::CavityFilling {
                reason: CavityFillingError::InitialSimplexConstruction {
                    reason: InitialSimplexConstructionError::TdsValidation {
                        source: geometry_failure,
                    },
                },
            }
            .is_retryable()
        );
        assert!(
            InsertionError::CavityFilling {
                reason: CavityFillingError::InitialSimplexConstruction {
                    reason: InitialSimplexConstructionError::GeometricDegeneracy {
                        message: "coplanar bootstrap".to_string(),
                    },
                },
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::CavityFilling {
                reason: CavityFillingError::InitialSimplexConstruction {
                    reason: InitialSimplexConstructionError::LocalRepairBudgetExceeded {
                        max_simplices_removed: 2,
                        attempted: 3,
                    },
                },
            }
            .is_retryable()
        );
        assert!(
            InsertionError::CavityFilling {
                reason: CavityFillingError::NeighborRebuild {
                    reason: NeighborRebuildError::from(InsertionError::TopologyValidationFailed {
                        context: InsertionTopologyValidationContext::LocalRepair,
                        source: TriangulationValidationError::ManifoldFacetMultiplicity {
                            facet_key: 0x1234,
                            simplex_count: 3,
                        },
                    }),
                },
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::CavityFilling {
                reason: CavityFillingError::NeighborRebuild {
                    reason: NeighborRebuildError::from(InsertionError::TopologyValidationFailed {
                        context: InsertionTopologyValidationContext::StructuralRepair,
                        source: TriangulationValidationError::Disconnected { simplex_count: 2 },
                    }),
                },
            }
            .is_retryable()
        );
    }

    #[test]
    fn test_initial_simplex_construction_error_preserves_repair_budget() {
        let source = TriangulationConstructionError::LocalRepairBudgetExceeded {
            max_simplices_removed: 2,
            attempted: 3,
        };

        let converted = InitialSimplexConstructionError::from(source);

        assert_eq!(
            converted,
            InitialSimplexConstructionError::LocalRepairBudgetExceeded {
                max_simplices_removed: 2,
                attempted: 3,
            }
        );
    }

    #[test]
    fn test_initial_simplex_construction_error_preserves_simplex_and_bookkeeping_failures() {
        let simplex_source = SimplexValidationError::VertexCountMismatch {
            actual: 2,
            expected: 3,
            dimension: 2,
        };
        assert_eq!(
            InitialSimplexConstructionError::from(
                TriangulationConstructionError::FailedToCreateSimplex {
                    source: simplex_source.clone(),
                }
            ),
            InitialSimplexConstructionError::FailedToCreateSimplex {
                source: simplex_source,
            }
        );

        assert_eq!(
            InitialSimplexConstructionError::from(
                TriangulationConstructionError::InitialSimplexOrientationBookkeeping {
                    dimension: 0,
                    vertex_key_count: 1,
                    minimum_vertex_key_count: 2,
                }
            ),
            InitialSimplexConstructionError::OrientationBookkeeping {
                dimension: 0,
                vertex_key_count: 1,
                minimum_vertex_key_count: 2,
            }
        );
    }

    #[test]
    fn test_initial_simplex_construction_error_preserves_unsupported_periodic_dimension() {
        let source = TriangulationConstructionError::UnsupportedPeriodicDimension {
            dimension: 4,
            max_validated_dimension: 3,
            tracking_issue: 416,
        };

        let converted = InitialSimplexConstructionError::from(source);

        assert_eq!(
            converted,
            InitialSimplexConstructionError::UnsupportedPeriodicDimension {
                dimension: 4,
                max_validated_dimension: 3,
                tracking_issue: 416,
            }
        );
    }

    #[test]
    fn test_initial_simplex_construction_error_buckets_periodic_image_sources() {
        let source = TriangulationConstructionError::PeriodicImageUnsupportedTopology {
            topology: TopologyKind::Euclidean,
        };

        let converted = InitialSimplexConstructionError::from(source);

        assert_matches!(
            converted,
            InitialSimplexConstructionError::UnexpectedPeriodicImage { source }
                if matches!(
                    source.as_ref(),
                    TriangulationConstructionError::PeriodicImageUnsupportedTopology {
                        topology: TopologyKind::Euclidean,
                    }
                )
        );
    }

    #[test]
    fn test_initial_simplex_construction_error_buckets_periodic_quotient_sources() {
        let simplex_key = SimplexKey::from(KeyData::from_ffi(11));
        let source =
            TriangulationConstructionError::PeriodicQuotientMissingNeighborVector { simplex_key };

        let converted = InitialSimplexConstructionError::from(source);

        assert_matches!(
            converted,
            InitialSimplexConstructionError::UnexpectedPeriodicQuotient { source }
                if matches!(
                    source.as_ref(),
                    TriangulationConstructionError::PeriodicQuotientMissingNeighborVector {
                        simplex_key: preserved_key,
                    } if *preserved_key == simplex_key
                )
        );
    }

    // InsertionError::is_retryable() tests

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Exhaustive coverage of all InsertionError retryability classifications"
    )]
    fn test_insertion_error_retryable() {
        // Retryable errors
        assert!(
            InsertionError::NonManifoldTopology {
                facet_hash: 0x12345,
                simplex_count: 3
            }
            .is_retryable()
        );
        // InconsistentDataStructure is now non-retryable (structural bug, not geometry).
        assert!(
            !InsertionError::TopologyValidation {
                source: TdsError::InconsistentDataStructure {
                    message: "test".to_string()
                }
            }
            .is_retryable()
        );
        // Geometry-related variants are still retryable.
        assert!(
            InsertionError::TopologyValidation {
                source: TdsError::Geometric {
                    source: GeometricError::DegenerateOrientation {
                        message: "test".to_string()
                    }
                }
            }
            .is_retryable()
        );
        assert!(
            InsertionError::TopologyValidation {
                source: TdsError::Geometric {
                    source: GeometricError::NegativeOrientation {
                        message: "test".to_string()
                    }
                }
            }
            .is_retryable()
        );
        assert!(
            InsertionError::TopologyValidation {
                source: TdsError::OrientationViolation {
                    simplex1_key: SimplexKey::from(KeyData::from_ffi(1)),
                    simplex1_uuid: Uuid::nil(),
                    simplex2_key: SimplexKey::from(KeyData::from_ffi(2)),
                    simplex2_uuid: Uuid::nil(),
                    simplex1_facet_index: 0,
                    simplex2_facet_index: 1,
                    facet_vertices: vec![],
                    simplex2_facet_vertices: vec![],
                    observed_odd_permutation: true,
                    expected_odd_permutation: false,
                }
            }
            .is_retryable()
        );
        assert!(
            InsertionError::TopologyValidation {
                source: TdsError::FacetSharingViolation {
                    facet_key: 0x1234,
                    existing_incident_count: 2,
                    attempted_incident_count: 3,
                    max_incident_count: 2,
                    candidate_simplex_uuid: Uuid::nil(),
                    candidate_facet_index: 1,
                }
            }
            .is_retryable()
        );
        // IsolatedVertex is retryable: during insertion, a geometrically-sensitive
        // conflict region can leave a pre-existing vertex with no incident simplices;
        // perturbing coordinates changes the conflict region.
        assert!(
            InsertionError::TopologyValidationFailed {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: TriangulationValidationError::IsolatedVertex {
                    vertex_key: VertexKey::from(KeyData::from_ffi(1)),
                    vertex_uuid: Uuid::nil(),
                },
            }
            .is_retryable()
        );

        // TopologyValidationFailed wrapping a structural error is non-retryable.
        assert!(
            !InsertionError::TopologyValidationFailed {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: TriangulationValidationError::EulerCharacteristicMismatch {
                    computed: 3,
                    expected: 2,
                    classification: TopologyClassification::Ball(3),
                },
            }
            .is_retryable()
        );

        // TopologyValidationFailed wrapping a geometry-related error is retryable.
        let geometry_l3 = TriangulationValidationError::ManifoldFacetMultiplicity {
            facet_key: 0x12345,
            simplex_count: 3,
        };
        assert!(
            InsertionError::TopologyValidationFailed {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: geometry_l3,
            }
            .is_retryable()
        );

        // TopologyValidationFailed wrapping BoundaryRidgeMultiplicity is retryable.
        assert!(
            InsertionError::TopologyValidationFailed {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: TriangulationValidationError::BoundaryRidgeMultiplicity {
                    ridge_key: 0xab,
                    boundary_facet_count: 3,
                },
            }
            .is_retryable()
        );
        // TopologyValidationFailed wrapping RidgeLinkNotManifold is retryable.
        assert!(
            InsertionError::TopologyValidationFailed {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: TriangulationValidationError::RidgeLinkNotManifold {
                    ridge_key: 0xcd,
                    link_vertex_count: 4,
                    link_edge_count: 5,
                    max_degree: 3,
                    degree_one_vertices: 1,
                    connected: false,
                },
            }
            .is_retryable()
        );
        // TopologyValidationFailed wrapping VertexLinkNotManifold is retryable.
        assert!(
            InsertionError::TopologyValidationFailed {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: TriangulationValidationError::VertexLinkNotManifold {
                    vertex_key: VertexKey::from(KeyData::from_ffi(1)),
                    link_vertex_count: 3,
                    link_simplex_count: 4,
                    boundary_facet_count: 1,
                    max_degree: 2,
                    connected: false,
                    interior_vertex: true,
                },
            }
            .is_retryable()
        );
        // TopologyValidationFailed wrapping EulerCharacteristicMismatch is NOT retryable
        // (wildcard fallback).
        assert!(
            !InsertionError::TopologyValidationFailed {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: TriangulationValidationError::EulerCharacteristicMismatch {
                    computed: 3,
                    expected: 2,
                    classification: TopologyClassification::Ball(3),
                },
            }
            .is_retryable()
        );

        // NeighborWiring is unconditionally non-retryable.
        assert!(
            !InsertionError::NeighborWiring {
                reason: NeighborWiringError::MissingSimplex {
                    simplex_key: SimplexKey::from(KeyData::from_ffi(u64::MAX)),
                }
            }
            .is_retryable()
        );

        // Conflict-region errors
        assert!(
            InsertionError::ConflictRegion {
                source: ConflictError::NonManifoldFacet {
                    facet_hash: 0x12345_u64,
                    simplex_count: 3,
                }
            }
            .is_retryable()
        );
        assert!(
            InsertionError::ConflictRegion {
                source: ConflictError::RidgeFan {
                    facet_count: 3,
                    ridge_vertex_count: 2,
                    extra_simplices: vec![],
                }
            }
            .is_retryable()
        );
        // extra_simplices contents do not affect retryability — a non-empty vec is also retryable.
        assert!(
            InsertionError::ConflictRegion {
                source: ConflictError::RidgeFan {
                    facet_count: 3,
                    ridge_vertex_count: 2,
                    extra_simplices: vec![SimplexKey::from(KeyData::from_ffi(1))],
                }
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::ConflictRegion {
                source: ConflictError::InvalidStartSimplex {
                    simplex_key: SimplexKey::from(KeyData::from_ffi(u64::MAX)),
                }
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::ConflictRegion {
                source: ConflictError::PredicateError {
                    source: CoordinateConversionError::ConversionFailed {
                        coordinate_index: 0,
                        coordinate_value: CoordinateConversionValue::Other("test".to_string()),
                        from_type: "f64",
                        to_type: "f64",
                    },
                }
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::ConflictRegion {
                source: ConflictError::ConflictSimplexNotFound {
                    simplex_key: SimplexKey::from(KeyData::from_ffi(1)),
                }
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::ConflictRegion {
                source: ConflictError::InvalidSimplexArity {
                    simplex_key: SimplexKey::from(KeyData::from_ffi(1)),
                    expected: 3,
                    found: 2,
                }
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::ConflictRegion {
                source: ConflictError::MissingSimplexVertex {
                    simplex_key: SimplexKey::from(KeyData::from_ffi(1)),
                    vertex_key: VertexKey::from(KeyData::from_ffi(999)),
                }
            }
            .is_retryable()
        );
        // InternalInconsistency is not retryable regardless of the typed site:
        // perturbation cannot fix logic errors.
        assert!(
            !InsertionError::ConflictRegion {
                source: ConflictError::InternalInconsistency {
                    site: InternalInconsistencySite::RidgeFanExtraFacetOutOfBounds {
                        index: 7,
                        boundary_facets_len: 5,
                        extra_facets_len: 3,
                    },
                }
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::ConflictRegion {
                source: ConflictError::InternalInconsistency {
                    site: InternalInconsistencySite::OpenBoundaryMissingFirstFacet {
                        first_facet: 4,
                        boundary_facets_len: 2,
                        facet_count: 1,
                        ridge_vertex_count: 2,
                    },
                }
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::ConflictRegion {
                source: ConflictError::InternalInconsistency {
                    site: InternalInconsistencySite::RidgeInfoMissingSecondFacet {
                        first_facet: 0,
                        boundary_facets_len: 2,
                        ridge_vertex_count: 2,
                    },
                }
            }
            .is_retryable()
        );
        assert!(
            InsertionError::ConflictRegion {
                source: ConflictError::DisconnectedBoundary {
                    visited: 1,
                    total: 3,
                    disconnected_simplices: vec![],
                }
            }
            .is_retryable()
        );
        assert!(
            InsertionError::ConflictRegion {
                source: ConflictError::OpenBoundary {
                    facet_count: 1,
                    ridge_vertex_count: 2,
                    open_simplex: SimplexKey::from(KeyData::from_ffi(1)),
                }
            }
            .is_retryable()
        );

        // Non-retryable errors
        assert!(
            !InsertionError::DuplicateUuid {
                entity: EntityKind::Vertex,
                uuid: Uuid::new_v4(),
            }
            .is_retryable()
        );

        assert!(
            !InsertionError::DuplicateCoordinates {
                coordinates: CoordinateValues::from([0.0, 0.0, 0.0])
            }
            .is_retryable()
        );

        assert!(
            !InsertionError::CavityFilling {
                reason: CavityFillingError::EmptyFanTriangulation,
            }
            .is_retryable()
        );
        assert!(
            !InsertionError::CavityFilling {
                reason: CavityFillingError::BoundarySimplexCountMismatch {
                    boundary_facet_count: 3,
                    new_simplex_count: 2,
                },
            }
            .is_retryable()
        );
        assert!(
            InsertionError::CavityFilling {
                reason: CavityFillingError::InvalidFacetSharingAfterRepair {
                    stage: CavityRepairStage::PrimaryInsertion,
                },
            }
            .is_retryable()
        );
        assert!(
            InsertionError::CavityFilling {
                reason: CavityFillingError::NeighborRebuild {
                    reason: NeighborRebuildError::NonManifoldTopology {
                        facet_hash: 0x123,
                        simplex_count: 3,
                    },
                },
            }
            .is_retryable()
        );

        assert!(
            InsertionError::HullExtension {
                reason: HullExtensionReason::NoVisibleFacets
            }
            .is_retryable()
        );

        assert!(
            InsertionError::HullExtension {
                reason: HullExtensionReason::DisconnectedVisiblePatch {
                    boundary_ridges: 1,
                    ridge_fans: 0,
                    components: 2,
                    boundary_components: 2,
                    boundary_subface_nonmanifold: 0,
                }
            }
            .is_retryable()
        );

        assert!(
            !InsertionError::HullExtension {
                reason: HullExtensionReason::PredicateFailed {
                    source: CoordinateConversionError::ConversionFailed {
                        coordinate_index: 0,
                        coordinate_value: CoordinateConversionValue::Other("test".to_string()),
                        from_type: "f64",
                        to_type: "f64",
                    }
                }
            }
            .is_retryable()
        );

        assert!(
            !InsertionError::HullExtension {
                reason: HullExtensionReason::Tds {
                    source: TdsError::InconsistentDataStructure {
                        message: "test".to_string(),
                    }
                }
            }
            .is_retryable()
        );
    }

    #[test]
    fn hull_extension_error_helpers_preserve_typed_sources() {
        let simplex_key = SimplexKey::from(KeyData::from_ffi(1));
        let vertex_key = VertexKey::from(KeyData::from_ffi(2));

        assert_matches!(
            missing_boundary_simplex(simplex_key, "facet lookup"),
            InsertionError::HullExtension {
                reason: HullExtensionReason::Tds { source: TdsError::SimplexNotFound {
                    simplex_key: found_simplex_key,
                    context,
                } },
            } if found_simplex_key == simplex_key && context == "facet lookup"
        );

        assert_matches!(
            missing_boundary_vertex(vertex_key, simplex_key, "visible boundary facet"),
            InsertionError::HullExtension {
                reason: HullExtensionReason::Tds { source: TdsError::MissingSimplexVertex {
                    vertex_key: found_vertex_key,
                    simplex_key: found_simplex_key,
                    context: "visible boundary facet",
                } },
            } if found_vertex_key == vertex_key && found_simplex_key == simplex_key
        );

        assert_matches!(
            invalid_boundary_facet_index(3, 2),
            InsertionError::HullExtension {
                reason: HullExtensionReason::Tds {
                    source: TdsError::FacetError {
                        source: FacetError::InvalidFacetIndex {
                            index: 3,
                            facet_count: 2,
                        }
                    }
                },
            }
        );

        assert_matches!(
            boundary_facet_iteration_error(FacetError::InsideVertexNotFound),
            InsertionError::HullExtension {
                reason: HullExtensionReason::Tds {
                    source: TdsError::FacetError {
                        source: FacetError::InsideVertexNotFound
                    }
                },
            }
        );
    }

    #[test]
    fn boundary_facet_index_overflow_preserves_original_index() {
        assert_matches!(
            invalid_boundary_facet_index(256, 300),
            InsertionError::HullExtension {
                reason: HullExtensionReason::Tds {
                    source: TdsError::FacetError {
                        source: FacetError::InvalidFacetIndexOverflow {
                            original_index: 256,
                            facet_count: 300,
                        }
                    }
                },
            }
        );
    }

    // repair_neighbor_pointers tests

    /// Macro to generate `repair_neighbor_pointers` tests for different dimensions
    macro_rules! test_repair_neighbors {
        ($dim:literal, $initial_vertices:expr) => {
            pastey::paste! {
                #[test]
                fn [<test_repair_neighbor_pointers_ $dim d>]() {
                    let vertices = $initial_vertices;
                    let mut dt = subdivided_simplex_tds(&vertices);
                    let tds = &mut dt;

                    // Verify all neighbor pointers are initially valid
                    for (_, simplex) in tds.simplices() {
                        if let Some(neighbors) = simplex.neighbors() {
                            for neighbor_opt in neighbors {
                                if let Some(neighbor_key) = neighbor_opt {
                                    assert!(tds.contains_simplex(neighbor_key), "Neighbor should exist");
                                }
                            }
                        }
                    }

                    // Repair should succeed (no-op since pointers are valid)
                    let fixed = repair_neighbor_pointers(tds).unwrap();
                    assert_eq!(fixed, 0);

                    // Verify all pointers still valid after repair
                    for (_, simplex) in tds.simplices() {
                        if let Some(neighbors) = simplex.neighbors() {
                            for neighbor_opt in neighbors {
                                if let Some(neighbor_key) = neighbor_opt {
                                    assert!(tds.contains_simplex(neighbor_key), "Neighbor should still exist after repair");
                                }
                            }
                        }
                    }
                }
            }
        };
    }

    test_repair_neighbors!(
        2,
        vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([0.5, 0.5]).unwrap(),
        ]
    );

    test_repair_neighbors!(
        3,
        vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.25, 0.25, 0.25]).unwrap(),
        ]
    );

    test_repair_neighbors!(
        4,
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.2, 0.2, 0.2, 0.2]).unwrap(),
        ]
    );

    test_repair_neighbors!(
        5,
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.15, 0.15, 0.15, 0.15, 0.15]).unwrap(),
        ]
    );

    #[test]
    fn test_repair_neighbor_pointers_reconstructs_missing_neighbors() {
        // Create a simple 2D triangulation with two triangles.
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([1.0, 1.1]).unwrap(), // break cocircular symmetry
        ];
        let mut dt = subdivided_simplex_tds(&vertices);
        let tds = &mut dt;

        // Remove all neighbor pointers.
        tds.clear_all_neighbors();
        assert!(tds.simplices().all(|(_, c)| c.neighbors().is_none()));

        // Repair should rebuild internal adjacencies.
        let fixed = repair_neighbor_pointers(tds).unwrap();
        assert!(
            fixed > 0,
            "Expected at least one neighbor pointer to be repaired"
        );

        let any_internal_neighbor = tds.simplices().any(|(_, c)| {
            c.neighbors()
                .is_some_and(|mut n| n.any(|neighbor| neighbor.is_some()))
        });
        assert!(
            any_internal_neighbor,
            "Expected at least one internal neighbor after repair"
        );

        assert!(tds.is_valid().is_ok());
    }

    macro_rules! test_repair_neighbor_pointers_local_dimensions {
        (
            $dim:literal,
            $initial_vertices:expr,
            $shared_facet_vertices:expr,
            $opposite_vertices:expr
        ) => {
            pastey::paste! {
                #[test]
                fn [<test_repair_neighbor_pointers_local_reconstructs_missing_slot_ $dim d>]() {
                    let vertices = $initial_vertices;
                    let mut dt = subdivided_simplex_tds(&vertices);
                    let tds = &mut dt;
                    let (simplex_key, facet_idx, neighbor_key, _) =
                        first_neighbor_pair(tds).expect("test triangulation should have adjacent simplices");

                    overwrite_neighbor_slot_for_test(tds, simplex_key, facet_idx, None);
                    let repaired = repair_neighbor_pointers_local(tds, &[simplex_key], Some(&[neighbor_key]))
                        .expect("local repair should reconstruct the missing slot");

                    assert_eq!(repaired, 1);
                    let simplex = tds.simplex(simplex_key).unwrap();
                    assert_eq!(
                        simplex.neighbor_key(usize::from(facet_idx)).flatten(),
                        Some(neighbor_key)
                    );
                    assert!(tds.is_valid().is_ok());
                }

                #[test]
                fn [<test_repair_neighbor_pointers_local_reports_non_manifold_incidence_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let shared_vertices = $shared_facet_vertices;
                    let opposite_vertices = $opposite_vertices;

                    let mut shared_keys = Vec::new();
                    for vertex in shared_vertices {
                        shared_keys.push(tds.insert_vertex_with_mapping(vertex).unwrap());
                    }

                    let mut simplex_keys = Vec::new();
                    for (idx, vertex) in opposite_vertices.into_iter().enumerate() {
                        let opposite_key = tds.insert_vertex_with_mapping(vertex).unwrap();
                        let mut vertices = shared_keys.clone();
                        vertices.push(opposite_key);
                        let simplex = Simplex::try_new_with_data(vertices, None).unwrap();
                        let simplex_key = if idx < 2 {
                            tds.insert_simplex_with_mapping(simplex)
                        } else {
                            tds.insert_simplex_bypassing_topology_checks_for_test(simplex)
                        }
                        .unwrap();
                        simplex_keys.push(simplex_key);
                    }

                    let err = repair_neighbor_pointers_local(&mut tds, &simplex_keys, None).unwrap_err();

                    assert_matches!(
                        err,
                        InsertionError::NonManifoldTopology { simplex_count: 3, .. }
                    );
                }
            }
        };
    }

    test_repair_neighbor_pointers_local_dimensions!(
        2,
        vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([1.0, 1.1]).unwrap(),
        ],
        vec![vertex!([0.0, 0.0]).unwrap(), vertex!([1.0, 0.0]).unwrap()],
        vec![
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([0.0, -1.0]).unwrap(),
            vertex!([2.0, 0.0]).unwrap(),
        ]
    );

    test_repair_neighbor_pointers_local_dimensions!(
        3,
        vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.25, 0.25, 0.25]).unwrap(),
        ],
        vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
        ],
        vec![
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.0, 0.0, -1.0]).unwrap(),
            vertex!([1.0, 1.0, 1.0]).unwrap(),
        ]
    );

    test_repair_neighbor_pointers_local_dimensions!(
        4,
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.2, 0.2, 0.2, 0.2]).unwrap(),
        ],
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
        ],
        vec![
            vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, -1.0]).unwrap(),
            vertex!([1.0, 1.0, 1.0, 1.0]).unwrap(),
        ]
    );

    test_repair_neighbor_pointers_local_dimensions!(
        5,
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.15, 0.15, 0.15, 0.15, 0.15]).unwrap(),
        ],
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0, 0.0]).unwrap(),
        ],
        vec![
            vertex!([0.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 0.0, -1.0]).unwrap(),
            vertex!([1.0, 1.0, 1.0, 1.0, 1.0]).unwrap(),
        ]
    );

    #[test]
    fn test_repair_neighbor_pointers_local_replaces_stale_neighbor_slot() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([1.0, 1.1]).unwrap(),
        ];
        let mut dt = subdivided_simplex_tds(&vertices);
        let tds = &mut dt;
        let (simplex_key, facet_idx, neighbor_key, _) =
            first_neighbor_pair(tds).expect("test triangulation should have adjacent simplices");
        let stale_neighbor = SimplexKey::from(KeyData::from_ffi(u64::MAX - 7));
        assert!(!tds.contains_simplex(stale_neighbor));

        overwrite_neighbor_slot_for_test(tds, simplex_key, facet_idx, Some(stale_neighbor));
        let repaired = repair_neighbor_pointers_local(tds, &[simplex_key], Some(&[neighbor_key]))
            .expect("local repair should replace a stale neighbor slot");

        assert_eq!(repaired, 1);
        let simplex = tds.simplex(simplex_key).unwrap();
        assert_eq!(
            simplex.neighbor_key(usize::from(facet_idx)).flatten(),
            Some(neighbor_key)
        );
        assert!(tds.is_valid().is_ok());
    }

    #[test]
    fn test_repair_neighbor_pointers_local_replaces_wrong_live_neighbor_slot() {
        let (mut tds, [v_a, v_b, v_c]) = tds_with_triangle_vertices();
        let v_d = tds
            .insert_vertex_with_mapping(vertex!([0.0, -1.0]).unwrap())
            .unwrap();
        let v_e = tds
            .insert_vertex_with_mapping(vertex!([2.0, 0.0]).unwrap())
            .unwrap();
        let v_f = tds
            .insert_vertex_with_mapping(vertex!([2.0, 1.0]).unwrap())
            .unwrap();

        let c1 = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_a, v_b, v_c], None).unwrap(),
            )
            .unwrap();
        let c2 = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_a, v_b, v_d], None).unwrap(),
            )
            .unwrap();
        let wrong_live_neighbor = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_a, v_e, v_f], None).unwrap(),
            )
            .unwrap();

        let shared_facet_idx = 2usize;
        let shared_facet_idx_u8 = u8::try_from(shared_facet_idx).unwrap();
        assert!(
            tds.simplex(c1)
                .unwrap()
                .mirror_facet_index(shared_facet_idx, tds.simplex(wrong_live_neighbor).unwrap())
                .is_none()
        );

        overwrite_neighbor_slot_for_test(
            &mut tds,
            c1,
            shared_facet_idx_u8,
            Some(wrong_live_neighbor),
        );
        overwrite_neighbor_slot_for_test(&mut tds, c2, shared_facet_idx_u8, Some(c1));

        let repaired = repair_neighbor_pointers_local(&mut tds, &[c1], Some(&[c2]))
            .expect("local repair should replace a live neighbor across the wrong facet");

        assert_eq!(repaired, 1);
        let simplex = tds.simplex(c1).unwrap();
        assert_eq!(simplex.neighbor_key(shared_facet_idx).flatten(), Some(c2));
    }

    #[test]
    fn test_repair_neighbor_pointers_local_does_not_scan_unseeded_simplices() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([1.0, 1.1]).unwrap(),
            vertex!([0.5, 0.35]).unwrap(),
        ];
        let mut dt = tds_from_specs(
            &vertices,
            &[vec![0, 1, 4], vec![1, 3, 4], vec![3, 2, 4], vec![2, 0, 4]],
        );
        let tds = &mut dt;
        let (simplex_key, facet_idx, _neighbor_key, _) =
            first_neighbor_pair(tds).expect("test triangulation should have adjacent simplices");

        overwrite_neighbor_slot_for_test(tds, simplex_key, facet_idx, None);
        let repaired = repair_neighbor_pointers_local(tds, &[], None)
            .expect("local repair should ignore unseeded damage");

        assert_eq!(repaired, 0);
        let simplex = tds.simplex(simplex_key).unwrap();
        assert_eq!(simplex.neighbor_key(usize::from(facet_idx)).flatten(), None);

        // The global repair still sees the missing slot, proving the local path was scoped.
        assert!(repair_neighbor_pointers(tds).unwrap() > 0);
        assert!(tds.is_valid().is_ok());
    }

    #[cfg(debug_assertions)]
    #[test]
    fn hull_patch_trace_separates_orientation_from_connectivity() {
        let vertices = [
            vertex![0.0, 0.0, 0.0].unwrap(),
            vertex![1.0, 0.0, 0.0].unwrap(),
            vertex![0.0, 1.0, 0.0].unwrap(),
            vertex![0.0, 0.0, 1.0].unwrap(),
        ];
        let tds = single_simplex_tds(&vertices);
        let point = Point::try_new([0.0, 0.0, -1.0]).unwrap();
        let visible = || find_visible_boundary_facets(&tds, &point).unwrap();
        let filter = |field: &'static str| {
            filter_fn(move |meta| {
                meta.target() == "delaunay::hull"
                    && *meta.level() == Level::TRACE
                    && meta.fields().field(field).is_some()
            })
        };
        let (baseline, silent) = capture_trace("delaunay::hull", Level::INFO, visible);
        assert_eq!(baseline.len(), 1);
        assert_eq!(silent, "");

        let summary_only = filter_fn(|meta| {
            meta.target() == "delaunay::hull" && meta.fields().field("total_boundary").is_some()
        });
        let (counted, counts) = capture_filtered_trace(summary_only, visible);
        assert_eq!(counted, baseline);
        assert!(counts.contains("total_boundary=4"), "{counts}");
        assert!(counts.contains("visible_facets=1"), "{counts}");

        let (oriented, summary) = capture_filtered_trace(filter("mixed_orientation"), visible);
        assert_eq!(oriented, baseline);
        assert!(summary.contains("mixed_orientation="), "{summary}");
        assert!(!summary.contains("component_sizes="), "{summary}");

        let (connected, patch) = capture_filtered_trace(filter("boundary_degree_two"), visible);
        assert_eq!(connected, baseline);
        assert!(patch.contains("component_sizes=[1]"), "{patch}");
        assert!(patch.contains("boundary_component_sizes=[3]"), "{patch}");
        assert!(patch.contains("boundary_degree_two=3"), "{patch}");
        assert!(!patch.contains("mixed_orientation="), "{patch}");

        #[cfg(feature = "count-allocations")]
        {
            // A registry without an output layer excludes formatting costs.
            let allocations = |field| {
                let subscriber = registry().with(filter(field));
                with_default(subscriber, || {
                    assert_eq!(visible(), baseline);
                    allocation_counter::measure(|| assert_eq!(visible(), baseline)).count_total
                })
            };
            let orientation = allocations("mixed_orientation");
            let connectivity = allocations("boundary_degree_two");
            assert!(
                orientation < connectivity,
                "{orientation} vs {connectivity}"
            );
        }
    }

    fn assert_hull_visibility_excludes_coplanar_facets<const D: usize>() {
        let mut vertices = vec![vertex!([0.0; D]).unwrap()];
        for axis in 0..D {
            let mut coords = [0.0; D];
            coords[axis] = 1.0;
            vertices.push(vertex!(coords).unwrap());
        }
        let tds = single_simplex_tds(&vertices);
        let mut exterior = [0.0; D];
        exterior[D - 1] = -1.0;
        let point = Point::try_new(exterior).unwrap();

        let visible = find_visible_boundary_facets(&tds, &point).unwrap();
        // Only the facet in x[D-1] = 0 faces the exterior point. The other
        // coordinate-plane facets cannot support full-dimensional cones.
        assert_eq!(visible.len(), 1);
        let facet = visible[0];
        let simplex = tds.simplex(facet.simplex_key()).unwrap();
        let opposite = simplex.vertices()[usize::from(facet.facet_index())];
        assert_eq!(tds.vertex(opposite).unwrap().uuid(), vertices[D].uuid());
    }

    macro_rules! hull_visibility_coplanar_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<hull_visibility_excludes_coplanar_facets_ $dim d>]() {
                    assert_hull_visibility_excludes_coplanar_facets::<$dim>();
                }
            }
        };
    }

    hull_visibility_coplanar_tests!(2);
    hull_visibility_coplanar_tests!(3);
    hull_visibility_coplanar_tests!(4);
    hull_visibility_coplanar_tests!(5);
    hull_visibility_coplanar_tests!(6);

    #[test]
    fn hull_visibility_excludes_degenerate_source_simplex() {
        // A TDS alone does not certify a nonzero area for the source triangle.
        let tds = single_simplex_tds(&[
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![2.0, 0.0].unwrap(),
        ]);
        let query = Point::try_new([0.5, 1.0]).unwrap();
        let visible = find_visible_boundary_facets(&tds, &query).unwrap();
        assert_eq!(visible.as_slice(), []);
    }

    #[test]
    fn test_extend_hull_adds_simplices_for_exterior_vertex() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        let p = Point::try_new([2.0, 2.0]).expect("finite point coordinates");
        let new_vkey = tds
            .insert_vertex_with_mapping(vertex!([2.0, 2.0]).unwrap())
            .unwrap();

        let new_simplices = extend_hull(tds, new_vkey, &p).unwrap();
        assert!(!new_simplices.is_empty());
        assert!(tds.is_valid().is_ok());
    }

    #[test]
    fn test_extend_hull_errors_when_no_visible_facets() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = single_simplex_tds(&vertices);
        let tds = &mut dt;

        let p = Point::try_new([0.25, 0.25]).expect("finite point coordinates"); // inside
        let new_vkey = tds
            .insert_vertex_with_mapping(vertex!([0.25, 0.25]).unwrap())
            .unwrap();

        let err = extend_hull(tds, new_vkey, &p).unwrap_err();
        assert_matches!(
            err,
            InsertionError::HullExtension {
                reason: HullExtensionReason::NoVisibleFacets
            }
        );
    }

    #[test]
    fn test_boundary_edge_split_invalid_boundary_count_is_retryable_typed_reason() {
        let err = validate_boundary_edge_split_facet_count(1).unwrap_err();

        assert!(err.is_retryable());
        assert_matches!(
            err,
            InsertionError::HullExtension {
                reason: HullExtensionReason::BoundaryEdgeSplitFacetCount {
                    expected: 2,
                    actual: 1,
                },
            }
        );
    }

    #[test]
    fn test_visible_patch_failure_reason_preserves_typed_counts() {
        assert_eq!(
            visible_patch_failure_reason(0, 2, 3, 4, 5, 3),
            Some(HullExtensionReason::DisconnectedVisiblePatch {
                boundary_ridges: 0,
                ridge_fans: 2,
                components: 3,
                boundary_components: 4,
                boundary_subface_nonmanifold: 5,
            })
        );
    }

    #[test]
    fn test_visible_patch_failure_reason_respects_dimension_specific_boundary_checks() {
        assert_eq!(visible_patch_failure_reason(1, 0, 1, 2, 3, 2), None);

        assert_matches!(
            visible_patch_failure_reason(1, 0, 1, 2, 0, 3),
            Some(HullExtensionReason::DisconnectedVisiblePatch {
                boundary_ridges: 1,
                ridge_fans: 0,
                components: 1,
                boundary_components: 2,
                boundary_subface_nonmanifold: 0,
            })
        );
    }

    #[test]
    fn test_find_boundary_edge_split_facet_on_segment_2d() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let dt = single_simplex_tds(&vertices);
        let point = Point::try_new([0.5, 0.0]).expect("finite point coordinates"); // on boundary edge

        let facet = find_boundary_edge_split_facet(&dt, &point).unwrap();
        assert!(facet.is_some());
    }

    #[test]
    fn test_find_boundary_edge_split_facet_hull_vertex_is_retryable_typed_reason() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let dt = single_simplex_tds(&vertices);
        let point = Point::try_new([0.0, 0.0]).expect("finite point coordinates");

        let err = find_boundary_edge_split_facet(&dt, &point).unwrap_err();

        assert!(err.is_retryable());
        assert_matches!(
            err,
            InsertionError::HullExtension {
                reason: HullExtensionReason::MultipleBoundaryEdgeSplitFacets {
                    first,
                    second,
                },
            } if first != second
        );
    }

    #[test]
    fn test_find_boundary_edge_split_facet_off_segment_returns_none_2d() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let dt = single_simplex_tds(&vertices);
        let point = Point::try_new([2.0, 0.0]).expect("finite point coordinates"); // collinear with an edge line, outside segment

        let facet = find_boundary_edge_split_facet(&dt, &point).unwrap();
        assert!(facet.is_none());
    }

    #[test]
    fn test_find_boundary_edge_split_facet_next_after_endpoint_returns_none_2d() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let dt = single_simplex_tds(&vertices);
        let point = Point::try_new([f64::from_bits(1.0_f64.to_bits() + 1), 0.0])
            .expect("finite point coordinates");

        let facet = find_boundary_edge_split_facet(&dt, &point).unwrap();
        assert!(facet.is_none());
    }

    #[test]
    fn test_find_visible_boundary_facets_inside_returns_empty_2d() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let dt = single_simplex_tds(&vertices);
        let point = Point::try_new([0.2, 0.2]).expect("finite point coordinates"); // inside simplex

        let visible = find_visible_boundary_facets(&dt, &point).unwrap();
        assert_eq!(visible.as_slice(), []);
    }

    #[test]
    fn test_find_visible_boundary_facets_outside_returns_non_empty_2d() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let dt = single_simplex_tds(&vertices);
        let point = Point::try_new([3.0, 3.0]).expect("finite point coordinates"); // clearly outside

        let visible = find_visible_boundary_facets(&dt, &point).unwrap();
        assert_ne!(visible.as_slice(), []);
        assert!(visible.len() <= 3);
    }

    #[test]
    fn test_set_neighbor_errors_on_missing_simplex() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let missing = SimplexKey::from(KeyData::from_ffi(u64::MAX));

        let err = set_neighbor(&mut tds, missing, 0, None).unwrap_err();
        assert_matches!(
            err,
            InsertionError::NeighborWiring {
                reason: NeighborWiringError::MissingSimplex { .. },
            }
        );
    }

    #[test]
    fn test_set_neighbor_errors_on_invalid_facet_index() {
        let (mut tds, _, simplex_key) = triangle_tds();

        let err = set_neighbor(&mut tds, simplex_key, 3, None).unwrap_err();
        assert_matches!(
            err,
            InsertionError::NeighborWiring {
                reason: NeighborWiringError::InvalidFacetIndex {
                    facet_index: 3,
                    vertex_count: 3,
                    ..
                },
            }
        );
    }

    #[test]
    fn test_external_facets_for_boundary_empty_inputs_returns_empty() {
        let tds: Tds<(), (), 2> = Tds::empty();
        let internal_simplices = SimplexKeyBuffer::new();
        let boundary_facets: Vec<FacetHandle> = Vec::new();

        let external =
            external_facets_for_boundary(&tds, &internal_simplices, &boundary_facets).unwrap();
        assert!(external.is_empty());
    }

    #[test]
    fn test_repair_neighbor_pointers_empty_tds_returns_zero() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let fixed = repair_neighbor_pointers(&mut tds).unwrap();
        assert_eq!(fixed, 0);
    }
}
