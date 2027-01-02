//! Realized-geometry validation for generic triangulations.
//!
//! This module owns Level 4 validation for generic [`Triangulation`]:
//! after the TDS and topology layers have certified a valid oriented simplicial
//! complex, the realization layer verifies that maximal simplices are nondegenerate
//! and intersect only in their shared faces in the topology's active coordinate chart.

#![forbid(unsafe_code)]

use crate::core::collections::{
    FastHashSet, MAX_PRACTICAL_DIMENSION_SIZE, SimplexVertexKeyBuffer, SimplexVertexUuidBuffer,
    SmallBuffer,
};
use crate::core::simplex::Simplex;
use crate::core::tds::{SimplexKey, Tds, TdsError, TriangulationConstructionState, VertexKey};
use crate::geometry::periodic::ToroidalDomain;
use crate::geometry::point::Point;
use crate::geometry::predicates::{
    Orientation, exact_lift_orientation, exact_periodic_image, simplex_orientation,
};
use crate::geometry::realization::{
    LabeledSimplexRealization, LabeledSimplexRealizationError, SimplexIntersectionFailure,
    axis_aligned_bounding_boxes_overlap, coordinate_range_for_axis, periodic_simplex_span,
    validate_lifted_intersection, validate_simplex_intersection,
};
use crate::geometry::traits::coordinate::{CoordinateConversionError, CoordinateValidationError};
use crate::topology::traits::global_topology_model::{
    GlobalTopologyModel, GlobalTopologyModelError,
};
use crate::topology::traits::topological_space::TopologyKind;
use crate::triangulation::Triangulation;
use crate::triangulation::validation::{
    TopologyCertificationEvidence, TriangulationValidationError,
};
use crate::validation_report::{InvariantError, InvariantKind};

use la_stack::BigRational;
use num_traits::ToPrimitive;
use thiserror::Error;
use uuid::Uuid;

use core::ops::ControlFlow;
use std::array::from_fn;
use std::{fmt, ptr};

/// Key- and UUID-based snapshot of one realized simplex.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TriangulationRealizationSimplexDetail {
    /// Simplex key at validation time.
    pub key: SimplexKey,
    /// Simplex UUID at validation time.
    pub uuid: Uuid,
    /// Vertex keys stored by the simplex at validation time.
    pub vertices: SimplexVertexKeyBuffer,
    /// Vertex UUIDs stored by the simplex at validation time.
    pub vertex_uuids: SimplexVertexUuidBuffer,
}

/// Key- and UUID-based snapshot of one realized simplex pair.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TriangulationRealizationSimplexPairDetail {
    /// First simplex in the pair.
    pub first_simplex: TriangulationRealizationSimplexDetail,
    /// Second simplex in the pair.
    pub second_simplex: TriangulationRealizationSimplexDetail,
}

/// Detailed witness for an illegal realized-simplex intersection.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TriangulationRealizationIntersectionDetail {
    /// First simplex in the violating pair.
    pub first_simplex: TriangulationRealizationSimplexDetail,
    /// Second simplex in the violating pair.
    pub second_simplex: TriangulationRealizationSimplexDetail,
    /// Vertices shared by both simplices.
    pub shared_vertices: SimplexVertexKeyBuffer,
    /// UUIDs of vertices shared by both simplices.
    pub shared_vertex_uuids: SimplexVertexUuidBuffer,
    /// First-simplex vertices with positive barycentric weight at the witness.
    pub first_only_witness_vertices: SimplexVertexKeyBuffer,
    /// UUIDs of first-simplex vertices with positive barycentric weight at the witness.
    pub first_only_witness_vertex_uuids: SimplexVertexUuidBuffer,
    /// Second-simplex vertices with positive barycentric weight at the witness.
    pub second_only_witness_vertices: SimplexVertexKeyBuffer,
    /// UUIDs of second-simplex vertices with positive barycentric weight at the witness.
    pub second_only_witness_vertex_uuids: SimplexVertexUuidBuffer,
}

/// Preserves the typed lower-layer source when a Level 3 promotion check fails.
///
/// `Triangulation` promotion trusts the consumed [`Tds`] to carry its Levels
/// 1–2 proof, but topology algorithms can still surface a structural error if
/// an internal mutation violated that proof. Keeping the mapping centralized
/// makes both promotion and cumulative audit paths report that bug without
/// stringifying it.
fn realization_error_from_invariant(
    error: InvariantError,
) -> TriangulationRealizationValidationError {
    match error {
        InvariantError::Tds { source } => source.into(),
        InvariantError::Triangulation { source } => source.into(),
        InvariantError::Realization { source } => source,
        source @ InvariantError::Delaunay { source: _ } => {
            TriangulationRealizationValidationError::UnexpectedValidationLayer {
                kind: InvariantKind::DelaunayProperty,
                source: Box::new(source),
            }
        }
    }
}

/// Crate-internal result of the shared Levels 3-4 publication proof.
///
/// Strict and canonicalizing `TriangulationBuilder` publication intentionally
/// share this diagnostic boundary so their proof criteria cannot drift.
pub(super) enum TriangulationCertificationError {
    /// Raw storage has not crossed the Levels 1-2 construction boundary.
    IncompleteConstruction {
        /// Number of vertices recorded by the incomplete construction state.
        vertex_count: usize,
    },
    /// The requested Level 3 topology guarantee does not hold.
    Topology {
        /// Typed cumulative invariant failure.
        source: InvariantError,
    },
    /// The Level 4 coordinate realization does not hold.
    Realization {
        /// Typed realization failure.
        source: TriangulationRealizationValidationError,
    },
}

/// Orientation operation that encountered unsupported periodic metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum OrientationStage {
    /// Geometric orientation validation.
    Validation,
    /// Local geometric orientation validation.
    LocalValidation,
    /// Positive-orientation promotion.
    Promotion,
    /// Positive-orientation convergence check.
    Convergence,
    /// Component orientation-sign canonicalization.
    ComponentCanonicalization,
    /// Residual negative-orientation sampling.
    ResidualSampling,
    /// Insertion orientation canonicalization.
    Insertion,
    /// Geometric nondegeneracy check.
    Nondegeneracy,
}

impl fmt::Display for OrientationStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Validation => "geometric orientation validation",
            Self::LocalValidation => "local geometric orientation validation",
            Self::Promotion => "positive-orientation promotion",
            Self::Convergence => "positive-orientation convergence check",
            Self::ComponentCanonicalization => "component orientation-sign canonicalization",
            Self::ResidualSampling => "residual negative-orientation sampling",
            Self::Insertion => "insertion orientation canonicalization",
            Self::Nondegeneracy => "geometric nondegeneracy check",
        })
    }
}

/// Errors returned by realized-geometry validation (Level 4).
///
/// This error type is independent of the Delaunay empty-circumsphere predicate:
/// it certifies that the generic triangulation has a valid realization
/// in the topology's supported coordinate chart before any Delaunay-specific
/// predicate is evaluated.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum TriangulationRealizationValidationError {
    /// Raw storage is still in a partial construction state.
    #[error(
        "cannot restore a Levels 1-4 triangulation from an incomplete TDS containing {vertex_count} vertices"
    )]
    IncompleteConstruction {
        /// Number of vertices recorded by the incomplete construction state.
        vertex_count: usize,
    },

    /// Lower-layer element or TDS structural validation failed (Levels 1-2).
    #[error("{source}")]
    Tds {
        /// Boxed TDS source error.
        #[source]
        source: Box<TdsError>,
    },

    /// Lower-layer topology validation failed (Level 3).
    #[error("{source}")]
    Triangulation {
        /// Boxed topology-validation source error.
        #[source]
        source: Box<TriangulationValidationError>,
    },

    /// The active topology cannot lift this simplex's periodic offsets.
    #[error(
        "Simplex {simplex_uuid} (key {simplex_key:?}) has {offset_count} periodic offsets during {stage}, but {topology:?} topology does not support periodic orientation offsets (allows boundary: {allows_boundary})"
    )]
    UnsupportedPeriodicOffsets {
        /// Affected simplex.
        simplex_key: SimplexKey,
        /// Persistent simplex identity.
        simplex_uuid: Uuid,
        /// Number of stored offsets.
        offset_count: usize,
        /// Configured topology.
        topology: TopologyKind,
        /// Boundary policy of the active topology model.
        allows_boundary: bool,
        /// Operation requiring the lifted coordinates.
        stage: OrientationStage,
    },
    /// An exact vertex image is absent from a realized simplex.
    #[error(
        "Realized simplex {simplex_uuid} (key {simplex_key:?}) has no image of vertex {vertex_key:?} at offset {offset:?} during facet-side validation"
    )]
    MissingVertexImage {
        /// Simplex being queried.
        simplex_key: SimplexKey,
        /// Persistent simplex identity.
        simplex_uuid: Uuid,
        /// Canonical vertex of the requested image.
        vertex_key: VertexKey,
        /// Required lattice translation, in coordinate order.
        offset: Vec<i64>,
    },
    /// Realized-overlap validation is not yet defined for this topology model.
    #[error(
        "realization validation is unsupported for {topology:?} topology in dimension {dimension}"
    )]
    UnsupportedTopology {
        /// Topology kind configured on the triangulation.
        topology: TopologyKind,
        /// Const-generic coordinate dimension.
        dimension: usize,
    },

    /// Topology-specific coordinate lifting failed while preparing a realized simplex.
    #[error(
        "topology-specific lifting failed for simplex {simplex_uuid} (key {simplex_key:?}), vertex {vertex_key:?}: {source}"
    )]
    TopologyLifting {
        /// Simplex whose coordinates were being lifted.
        simplex_key: SimplexKey,
        /// UUID of the simplex whose coordinates were being lifted.
        simplex_uuid: Uuid,
        /// Vertex whose point triggered the lifting failure.
        vertex_key: VertexKey,
        /// UUID of the vertex whose point triggered the lifting failure.
        vertex_uuid: Uuid,
        /// Underlying topology model failure.
        #[source]
        source: GlobalTopologyModelError,
    },

    /// A simplex realization reused a vertex label.
    #[error(
        "simplex {simplex_uuid} (key {simplex_key:?}) has duplicate realization label {vertex_key:?} ({vertex_uuid}) at indices {first_index} and {duplicate_index}"
    )]
    DuplicateSimplexRealizationLabel {
        /// Key of the simplex with duplicate labels.
        simplex_key: SimplexKey,
        /// UUID of the simplex with duplicate labels.
        simplex_uuid: Uuid,
        /// Vertex-level diagnostic details for the malformed simplex.
        detail: Box<TriangulationRealizationSimplexDetail>,
        /// Duplicated vertex key.
        vertex_key: VertexKey,
        /// UUID of the duplicated vertex.
        vertex_uuid: Uuid,
        /// First realization slot containing the label.
        first_index: usize,
        /// Later realization slot containing the same label.
        duplicate_index: usize,
    },

    /// A simplex has exactly zero orientation and therefore zero D-volume.
    #[error("simplex {simplex_uuid} (key {simplex_key:?}) is degenerate in dimension {dimension}")]
    DegenerateSimplex {
        /// Key of the degenerate simplex.
        simplex_key: SimplexKey,
        /// UUID of the degenerate simplex.
        simplex_uuid: Uuid,
        /// Vertex-level diagnostic details for the degenerate simplex.
        detail: Box<TriangulationRealizationSimplexDetail>,
        /// Const-generic coordinate dimension.
        dimension: usize,
    },

    /// A simplex has negative orientation instead of the canonical positive sign.
    #[error(
        "simplex {simplex_uuid} (key {simplex_key:?}) has negative orientation in dimension {dimension}"
    )]
    NegativeSimplexOrientation {
        /// Key of the negatively oriented simplex.
        simplex_key: SimplexKey,
        /// UUID of the negatively oriented simplex.
        simplex_uuid: Uuid,
        /// Vertex-level diagnostic details for the negatively oriented simplex.
        detail: Box<TriangulationRealizationSimplexDetail>,
        /// Const-generic coordinate dimension.
        dimension: usize,
    },

    /// Coordinate validation failed while preparing an exact predicate input.
    #[error(
        "coordinate validation failed for simplex {simplex_uuid} (key {simplex_key:?}), vertex {vertex_key:?}: {source}"
    )]
    CoordinateValidation {
        /// Simplex whose coordinates were being validated.
        simplex_key: SimplexKey,
        /// UUID of the simplex whose coordinates were being validated.
        simplex_uuid: Uuid,
        /// Vertex whose point triggered the validation failure.
        vertex_key: VertexKey,
        /// UUID of the vertex whose point triggered the validation failure.
        vertex_uuid: Uuid,
        /// Underlying coordinate validation failure.
        #[source]
        source: CoordinateValidationError,
    },

    /// The exact orientation predicate failed for a simplex.
    #[error(
        "orientation predicate failed for simplex {simplex_uuid} (key {simplex_key:?}): {source}"
    )]
    PredicateFailed {
        /// Simplex whose orientation predicate failed.
        simplex_key: SimplexKey,
        /// UUID of the simplex whose orientation predicate failed.
        simplex_uuid: Uuid,
        /// Vertex-level diagnostic details for the simplex.
        detail: Box<TriangulationRealizationSimplexDetail>,
        /// Underlying coordinate conversion failure from the predicate boundary.
        #[source]
        source: CoordinateConversionError,
    },

    /// Exact intersection certification is unavailable in this coordinate dimension.
    #[error(
        "exact simplex-intersection validation does not support dimension {dimension} (maximum {max})"
    )]
    UnsupportedIntersectionDimension {
        /// Requested coordinate dimension.
        dimension: usize,
        /// Largest dimension supported by exact intersection certification.
        max: usize,
    },

    /// The exact intersection backend could not complete certification.
    #[error("exact intersection solver failed: {source}")]
    IntersectionSolverFailed {
        /// Original backend diagnostic, retained without stringification.
        #[source]
        source: CoordinateConversionError,
    },

    /// The intersection fallback exhausted its candidate-system budget.
    #[error("intersection active-set budget of {limit} candidates exhausted")]
    IntersectionBudgetExceeded {
        /// Maximum number of candidate systems permitted.
        limit: usize,
    },

    /// Exact rational barycentric construction found a singular simplex basis.
    #[error(
        "simplex {simplex_uuid} (key {simplex_key:?}) has a singular barycentric basis in dimension {dimension}"
    )]
    SingularBarycentricBasis {
        /// Simplex whose basis was singular.
        simplex_key: SimplexKey,
        /// UUID of the simplex whose basis was singular.
        simplex_uuid: Uuid,
        /// Vertex-level diagnostic details for the singular simplex.
        detail: Box<TriangulationRealizationSimplexDetail>,
        /// Const-generic coordinate dimension.
        dimension: usize,
    },

    /// Two maximal simplices intersect beyond the face spanned by their shared vertices.
    #[error(
        "simplices {first_simplex_uuid} (key {first_simplex_key:?}) and {second_simplex_uuid} (key {second_simplex_key:?}) intersect outside their shared face"
    )]
    SimplexIntersectionOutsideSharedFace {
        /// Key of the first offending simplex.
        first_simplex_key: SimplexKey,
        /// UUID of the first offending simplex.
        first_simplex_uuid: Uuid,
        /// Key of the second offending simplex.
        second_simplex_key: SimplexKey,
        /// UUID of the second offending simplex.
        second_simplex_uuid: Uuid,
        /// Vertex-level diagnostic details for the illegal intersection.
        detail: Box<TriangulationRealizationIntersectionDetail>,
    },

    /// A lifted simplex exceeds a period or spans it without a declared
    /// identification between two images of the same vertex.
    #[error(
        "simplex {simplex_uuid} (key {simplex_key:?}) spans {span} along periodic axis {axis}, but the period is {period}"
    )]
    PeriodicSimplexSpansDomain {
        /// Key of the offending simplex.
        simplex_key: SimplexKey,
        /// UUID of the offending simplex.
        simplex_uuid: Uuid,
        /// Vertex-level diagnostic details for the offending simplex.
        detail: Box<TriangulationRealizationSimplexDetail>,
        /// Periodic axis whose lifted span is too wide.
        axis: usize,
        /// Lifted coordinate span along `axis`.
        span: f64,
        /// Fundamental-domain period along `axis`.
        period: f64,
    },

    /// Periodic translate enumeration would require shifts outside the supported range.
    #[error(
        "periodic translate range for simplices {first_simplex_uuid} (key {first_simplex_key:?}) and {second_simplex_uuid} (key {second_simplex_key:?}) on axis {axis} exceeds i32 shift bounds: lower {lower_bound}, upper {upper_bound}"
    )]
    PeriodicTranslateRangeOverflow {
        /// Key of the first simplex in the pair.
        first_simplex_key: SimplexKey,
        /// UUID of the first simplex in the pair.
        first_simplex_uuid: Uuid,
        /// Key of the second simplex in the pair.
        second_simplex_key: SimplexKey,
        /// UUID of the second simplex in the pair.
        second_simplex_uuid: Uuid,
        /// Vertex-level diagnostic details for the pair.
        detail: Box<TriangulationRealizationSimplexPairDetail>,
        /// Periodic axis whose shift range overflowed.
        axis: usize,
        /// Lower floating-point shift bound before integer conversion.
        lower_bound: f64,
        /// Upper floating-point shift bound before integer conversion.
        upper_bound: f64,
    },

    /// A higher validation layer unexpectedly surfaced while running Level 4 validation.
    #[error("unexpected {kind:?} validation error while validating Level 4 realization: {source}")]
    UnexpectedValidationLayer {
        /// Validation layer that leaked into the realization boundary.
        kind: InvariantKind,
        /// Original typed validation error.
        #[source]
        source: Box<InvariantError>,
    },
}

impl From<TdsError> for TriangulationRealizationValidationError {
    fn from(source: TdsError) -> Self {
        Self::Tds {
            source: Box::new(source),
        }
    }
}

impl From<TriangulationValidationError> for TriangulationRealizationValidationError {
    fn from(source: TriangulationValidationError) -> Self {
        Self::Triangulation {
            source: Box::new(source),
        }
    }
}

/// Discriminant for compact Level 4 realized-geometry validation summaries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TriangulationRealizationValidationErrorKind {
    /// Raw storage was not marked as completely constructed.
    IncompleteConstruction,
    /// Lower-layer TDS validation failed.
    Tds,
    /// Lower-layer topology validation failed.
    Triangulation,
    /// The active topology cannot lift this simplex's periodic offsets.
    UnsupportedPeriodicOffsets,
    /// An exact vertex image is absent from a realized simplex.
    MissingVertexImage,
    /// The topology is not currently supported by realization validation.
    UnsupportedTopology,
    /// Topology-specific coordinate lifting failed.
    TopologyLifting,
    /// A simplex realization reused a vertex label.
    DuplicateSimplexRealizationLabel,
    /// A simplex has zero D-volume.
    DegenerateSimplex,
    /// A simplex has negative orientation instead of the canonical positive sign.
    NegativeSimplexOrientation,
    /// Coordinate validation failed at the predicate boundary.
    CoordinateValidation,
    /// The robust orientation predicate failed.
    PredicateFailed,
    /// The coordinate dimension exceeds exact intersection support.
    UnsupportedIntersectionDimension,
    /// Exact intersection solving failed without a geometric classification.
    IntersectionSolverFailed,
    /// Exact intersection enumeration did not finish within its work limit.
    IntersectionBudgetExceeded,
    /// Exact barycentric coordinates could not be computed.
    SingularBarycentricBasis,
    /// Two simplices overlap outside their shared face.
    SimplexIntersectionOutsideSharedFace,
    /// A periodic simplex spans at least one full domain period.
    PeriodicSimplexSpansDomain,
    /// Periodic translate enumeration exceeded supported shift bounds.
    PeriodicTranslateRangeOverflow,
    /// A higher validation layer unexpectedly surfaced during realization validation.
    UnexpectedValidationLayer,
}

impl From<&TriangulationRealizationValidationError>
    for TriangulationRealizationValidationErrorKind
{
    fn from(source: &TriangulationRealizationValidationError) -> Self {
        match source {
            TriangulationRealizationValidationError::IncompleteConstruction { .. } => {
                Self::IncompleteConstruction
            }
            TriangulationRealizationValidationError::Tds { source: _ } => Self::Tds,
            TriangulationRealizationValidationError::Triangulation { source: _ } => {
                Self::Triangulation
            }
            TriangulationRealizationValidationError::MissingVertexImage { .. } => {
                Self::MissingVertexImage
            }
            TriangulationRealizationValidationError::UnsupportedPeriodicOffsets { .. } => {
                Self::UnsupportedPeriodicOffsets
            }
            TriangulationRealizationValidationError::UnsupportedTopology { .. } => {
                Self::UnsupportedTopology
            }
            TriangulationRealizationValidationError::TopologyLifting { .. } => {
                Self::TopologyLifting
            }
            TriangulationRealizationValidationError::DuplicateSimplexRealizationLabel {
                ..
            } => Self::DuplicateSimplexRealizationLabel,
            TriangulationRealizationValidationError::DegenerateSimplex { .. } => {
                Self::DegenerateSimplex
            }
            TriangulationRealizationValidationError::NegativeSimplexOrientation { .. } => {
                Self::NegativeSimplexOrientation
            }
            TriangulationRealizationValidationError::CoordinateValidation { .. } => {
                Self::CoordinateValidation
            }
            TriangulationRealizationValidationError::PredicateFailed { .. } => {
                Self::PredicateFailed
            }
            TriangulationRealizationValidationError::UnsupportedIntersectionDimension {
                ..
            } => Self::UnsupportedIntersectionDimension,
            TriangulationRealizationValidationError::IntersectionSolverFailed { .. } => {
                Self::IntersectionSolverFailed
            }
            TriangulationRealizationValidationError::IntersectionBudgetExceeded { .. } => {
                Self::IntersectionBudgetExceeded
            }
            TriangulationRealizationValidationError::SingularBarycentricBasis { .. } => {
                Self::SingularBarycentricBasis
            }
            TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace {
                ..
            } => Self::SimplexIntersectionOutsideSharedFace,
            TriangulationRealizationValidationError::PeriodicSimplexSpansDomain { .. } => {
                Self::PeriodicSimplexSpansDomain
            }
            TriangulationRealizationValidationError::PeriodicTranslateRangeOverflow { .. } => {
                Self::PeriodicTranslateRangeOverflow
            }
            TriangulationRealizationValidationError::UnexpectedValidationLayer { .. } => {
                Self::UnexpectedValidationLayer
            }
        }
    }
}

/// Structured Level 4 realization validation report.
///
/// This report is the diagnostic counterpart to
/// [`Triangulation::is_valid_realization`]. The fast-fail method returns the
/// first invalid realization condition, while this report records every
/// simplex-level failure and every pairwise overlap failure that can be checked
/// after invalid simplices are excluded from pairwise intersection work.
#[derive(Clone, Debug, PartialEq)]
#[must_use]
pub struct TriangulationRealizationValidationReport {
    /// Number of vertices in the triangulation when the report was generated.
    pub number_of_vertices: usize,
    /// Number of simplices in the triangulation when the report was generated.
    pub number_of_simplices: usize,
    /// Number of simplex realizations prepared for Level 4 validation.
    pub checked_simplices: usize,
    /// Number of candidate simplex pairs examined by the overlap broad phase.
    ///
    /// For Euclidean charts this counts pairs whose bounding boxes overlap
    /// after the sweep-and-prune broad phase; for periodic charts it counts all
    /// non-degenerate pairs (exhaustive enumeration).
    pub checked_simplex_pairs: usize,
    /// Ordered list of Level 4 realization violations.
    pub violations: Vec<TriangulationRealizationValidationError>,
}

impl TriangulationRealizationValidationReport {
    /// Returns `true` when no Level 4 realization violations were found.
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
    /// std::assert_matches!(
    ///     dt.as_triangulation().realization_report(),
    ///     Ok(report) if report.is_valid()
    /// );
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.violations.is_empty()
    }
}

#[derive(Debug)]
struct RealizedSimplex<const D: usize> {
    key: SimplexKey,
    uuid: Uuid,
    vertex_keys: SimplexVertexKeyBuffer,
    vertex_uuids: SimplexVertexUuidBuffer,
    /// Unlifted coordinates are retained only for periodic comparisons. Never
    /// translate an already rounded lift: equal (key, offset) identities must
    /// receive equal predicate coordinates regardless of the path to the chart.
    canonical_coordinates: Option<SmallBuffer<[f64; D], MAX_PRACTICAL_DIMENSION_SIZE>>,
    realization: LabeledSimplexRealization<RealizedVertexIdentity<D>, D>,
}

/// Identifies one canonical vertex in a specific periodic covering-space image.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RealizedVertexIdentity<const D: usize> {
    key: VertexKey,
    offset: [i64; D],
}

impl<const D: usize> RealizedVertexIdentity<D> {
    /// Moves an identity with its simplex so translated copies do not retain stale shared labels.
    fn translated(self, shift: &[i32; D]) -> Self {
        Self {
            key: self.key,
            offset: from_fn(|axis| self.offset[axis] + i64::from(shift[axis])),
        }
    }
}

type PeriodicShiftRangeBuffer = SmallBuffer<(i32, i32), MAX_PRACTICAL_DIMENSION_SIZE>;

impl<const D: usize> RealizedSimplex<D> {
    /// Builds the lifted, labeled realization for one TDS simplex while preserving
    /// simplex and vertex identities for later diagnostics.
    fn try_from_simplex<U, V>(
        tds: &Tds<U, V, D>,
        topology_model: &impl GlobalTopologyModel<D>,
        simplex_key: SimplexKey,
        simplex: &Simplex<V, D>,
    ) -> Result<Self, TriangulationRealizationValidationError> {
        let mut vertices = SimplexVertexKeyBuffer::with_capacity(simplex.number_of_vertices());
        let mut vertex_uuids = SimplexVertexUuidBuffer::with_capacity(simplex.number_of_vertices());
        let mut coords = SmallBuffer::<[f64; D], MAX_PRACTICAL_DIMENSION_SIZE>::with_capacity(
            simplex.number_of_vertices(),
        );
        let mut canonical_coordinates = topology_model.periodic_domain().map(|_| {
            SmallBuffer::<[f64; D], MAX_PRACTICAL_DIMENSION_SIZE>::with_capacity(
                simplex.number_of_vertices(),
            )
        });

        let periodic_offsets = simplex.periodic_vertex_offsets();
        if let Some(offsets) = periodic_offsets
            && offsets.len() != simplex.number_of_vertices()
        {
            return Err(TdsError::DimensionMismatch {
                expected: simplex.number_of_vertices(),
                actual: offsets.len(),
                context: format!(
                    "simplex {:?} (key {simplex_key:?}) periodic offset count vs vertex count during realization validation",
                    simplex.uuid(),
                ),
            }
            .into());
        }

        for (vertex_index, &vertex_key) in simplex.vertices().iter().enumerate() {
            let vertex = tds
                .vertex(vertex_key)
                .ok_or_else(|| TdsError::VertexNotFound {
                    vertex_key,
                    context: format!(
                        "realization validation for simplex {:?} (key {simplex_key:?})",
                        simplex.uuid()
                    ),
                })?;
            vertices.push(vertex_key);
            vertex_uuids.push(vertex.uuid());
            if let Some(canonical) = &mut canonical_coordinates {
                canonical.push(*vertex.point().coords());
            }
            let periodic_offset = periodic_offsets.map(|offsets| offsets[vertex_index]);
            let lifted_coords = topology_model
                .lift_for_orientation(*vertex.point().coords(), periodic_offset)
                .map_err(
                    |source| TriangulationRealizationValidationError::TopologyLifting {
                        simplex_key,
                        simplex_uuid: simplex.uuid(),
                        vertex_key,
                        vertex_uuid: vertex.uuid(),
                        source,
                    },
                )?;
            coords.push(lifted_coords);
        }

        // Identity offsets must describe the coordinates the active model lifted.
        // Explicit torus metadata deliberately ignores stored image offsets.
        let identity_offsets =
            periodic_offsets.filter(|_| topology_model.supports_periodic_orientation_offsets());
        let identities = vertices.iter().enumerate().map(|(vertex_index, &key)| {
            let offset = identity_offsets.map_or([0_i64; D], |offsets| {
                from_fn(|axis| i64::from(offsets[vertex_index][axis]))
            });
            RealizedVertexIdentity { key, offset }
        });
        let realization = LabeledSimplexRealization::try_new(identities, coords.iter().copied())
            .map_err(|source| {
                map_simplex_label_error::<D>(
                    source,
                    simplex_key,
                    simplex.uuid(),
                    &vertices,
                    &vertex_uuids,
                    LabelFrame::Original,
                )
            })?;

        Ok(Self {
            key: simplex_key,
            uuid: simplex.uuid(),
            vertex_keys: vertices,
            vertex_uuids,
            canonical_coordinates,
            realization,
        })
    }

    /// Compose integer image shifts before rounding. A single FMA is monotone
    /// (sufficient for box rejection), but does not preserve determinant signs.
    fn exact_lift(&self, domain: &ToroidalDomain<D>) -> Vec<[BigRational; D]> {
        let canonical = self
            .canonical_coordinates
            .as_deref()
            .unwrap_or_else(|| self.realization.coordinates());
        canonical
            .iter()
            .zip(self.realization.labels())
            .map(|(point, label)| exact_periodic_image(point, domain.periods(), label.offset))
            .collect()
    }

    /// Use ordinary point predicates only when every stored image is exact.
    /// The integer times period product is a multiple of the least subnormal,
    /// so its FMA residual cannot underflow to a false zero. `FastTwoSum` then
    /// checks the addition with the larger magnitude first.
    fn needs_exact_lift(&self, domain: &ToroidalDomain<D>) -> bool {
        let Some(canonical) = self.canonical_coordinates.as_deref() else {
            return false;
        };
        canonical
            .iter()
            .zip(self.realization.labels())
            .any(|(point, label)| {
                (0..D).any(|axis| {
                    let shift = label.offset[axis];
                    if shift == 0 {
                        return false;
                    }
                    let n = shift.to_f64().expect("i8 offset plus i32 translation");
                    let period = domain.periods()[axis];
                    let product = n * period;
                    if !product.is_finite() || n.mul_add(period, -product) != 0.0 {
                        return true;
                    }
                    let x = point[axis];
                    let sum = product + x;
                    if product.abs() >= x.abs() {
                        (sum - product) - x != 0.0
                    } else {
                        (sum - x) - product != 0.0
                    }
                })
            })
    }

    /// Rehydrates one realized vertex coordinate as a validated point for exact predicates.
    fn point_at(
        &self,
        vertex_index: usize,
    ) -> Result<Point<D>, TriangulationRealizationValidationError> {
        self.realization.point_at(vertex_index).ok_or_else(|| {
            TdsError::DimensionMismatch {
                expected: self.realization.labels().len(),
                actual: vertex_index.saturating_add(1),
                context: format!(
                    "realized simplex {:?} (key {:?}) point index during Level 4 validation",
                    self.uuid, self.key,
                ),
            }
            .into()
        })
    }

    /// Finds a lifted vertex identity and validates its point coordinates.
    ///
    /// The full-facet shortcut uses lifted identities rather than coordinate
    /// indices so periodic translations cannot collapse distinct vertex images.
    fn point_for_identity(
        &self,
        identity: RealizedVertexIdentity<D>,
    ) -> Result<Point<D>, TriangulationRealizationValidationError> {
        let vertex_index = self
            .realization
            .labels()
            .iter()
            .position(|candidate| *candidate == identity)
            .ok_or_else(
                || TriangulationRealizationValidationError::MissingVertexImage {
                    simplex_key: self.key,
                    simplex_uuid: self.uuid,
                    vertex_key: identity.key,
                    offset: identity.offset.to_vec(),
                },
            )?;
        self.point_at(vertex_index)
    }

    /// Maps witness vertex keys back to UUIDs from this simplex snapshot.
    fn vertex_uuids_for_keys(&self, vertex_keys: &[VertexKey]) -> SimplexVertexUuidBuffer {
        let mut uuids = SimplexVertexUuidBuffer::with_capacity(vertex_keys.len());
        uuids.extend(vertex_keys.iter().filter_map(|vertex_key| {
            self.vertex_keys
                .iter()
                .zip(&self.vertex_uuids)
                .find_map(|(candidate, &uuid)| (candidate == vertex_key).then_some(uuid))
        }));
        uuids
    }

    /// Builds the public simplex detail payload reused by Level 4 error variants.
    fn detail(&self) -> TriangulationRealizationSimplexDetail {
        TriangulationRealizationSimplexDetail {
            key: self.key,
            uuid: self.uuid,
            vertices: self.vertex_keys.clone(),
            vertex_uuids: self.vertex_uuids.clone(),
        }
    }
}

/// Identifies the coordinate frame in a failed realization diagnostic.
#[derive(Clone, Copy)]
enum LabelFrame {
    Original,
    Translated,
}

/// Converts labeled simplex construction failures into Level 4 diagnostics
/// that preserve the owning simplex and vertex identities callers need for
/// repair planning.
fn map_simplex_label_error<const D: usize>(
    source: LabeledSimplexRealizationError,
    simplex_key: SimplexKey,
    simplex_uuid: Uuid,
    vertex_keys: &SimplexVertexKeyBuffer,
    vertex_uuids: &SimplexVertexUuidBuffer,
    frame: LabelFrame,
) -> TriangulationRealizationValidationError {
    let qualifier = match frame {
        LabelFrame::Original => "",
        LabelFrame::Translated => "translated ",
    };
    let (expected, actual) = match source {
        LabeledSimplexRealizationError::LabelCoordinateLengthMismatch {
            label_count,
            coordinate_count,
        } => (label_count, coordinate_count),
        LabeledSimplexRealizationError::InvalidArity { expected, actual } => (expected, actual),
        LabeledSimplexRealizationError::DuplicateLabel {
            first_index,
            duplicate_index,
        } => {
            return duplicate_label_error(
                simplex_key,
                simplex_uuid,
                vertex_keys,
                vertex_uuids,
                first_index,
                duplicate_index,
                qualifier,
            );
        }
        LabeledSimplexRealizationError::NonFiniteCoordinate {
            vertex_index,
            coordinate_index,
            coordinate_value,
        } => {
            let Some(&vertex_key) = vertex_keys.get(vertex_index) else {
                return TdsError::DimensionMismatch {
                    expected: vertex_keys.len(),
                    actual: vertex_index.saturating_add(1),
                    context: format!(
                        "simplex {simplex_uuid:?} (key {simplex_key:?}) finite-coordinate {qualifier}diagnostic vertex index during realization validation"
                    ),
                }
                .into();
            };
            let Some(&vertex_uuid) = vertex_uuids.get(vertex_index) else {
                return TdsError::DimensionMismatch {
                    expected: vertex_uuids.len(),
                    actual: vertex_index.saturating_add(1),
                    context: format!(
                        "simplex {simplex_uuid:?} (key {simplex_key:?}) finite-coordinate {qualifier}diagnostic vertex UUID index during realization validation"
                    ),
                }
                .into();
            };
            return TriangulationRealizationValidationError::CoordinateValidation {
                simplex_key,
                simplex_uuid,
                vertex_key,
                vertex_uuid,
                source: CoordinateValidationError::InvalidCoordinate {
                    coordinate_index,
                    coordinate_value,
                    dimension: D,
                },
            };
        }
    };

    TdsError::DimensionMismatch {
        expected,
        actual,
        context: format!(
            "simplex {simplex_uuid:?} (key {simplex_key:?}) arity during {qualifier}realization validation"
        ),
    }
    .into()
}

/// Preserves duplicate realization labels as structured Level 4 diagnostics.
fn duplicate_label_error(
    simplex_key: SimplexKey,
    simplex_uuid: Uuid,
    vertex_keys: &SimplexVertexKeyBuffer,
    vertex_uuids: &SimplexVertexUuidBuffer,
    first_index: usize,
    duplicate_index: usize,
    qualifier: &'static str,
) -> TriangulationRealizationValidationError {
    let Some(&vertex_key) = vertex_keys.get(first_index) else {
        return TdsError::DimensionMismatch {
            expected: vertex_keys.len(),
            actual: first_index.saturating_add(1),
            context: format!("duplicate {qualifier}realization label during realization validation for simplex {simplex_uuid} (key {simplex_key:?})"),
        }
        .into();
    };
    let Some(&vertex_uuid) = vertex_uuids.get(first_index) else {
        return TdsError::DimensionMismatch {
            expected: vertex_uuids.len(),
            actual: first_index.saturating_add(1),
            context: format!(
                "duplicate {qualifier}realization label during realization validation vertex UUID for simplex {simplex_uuid} (key {simplex_key:?})"
            ),
        }
        .into();
    };

    TriangulationRealizationValidationError::DuplicateSimplexRealizationLabel {
        simplex_key,
        simplex_uuid,
        detail: Box::new(TriangulationRealizationSimplexDetail {
            key: simplex_key,
            uuid: simplex_uuid,
            vertices: vertex_keys.clone(),
            vertex_uuids: vertex_uuids.clone(),
        }),
        vertex_key,
        vertex_uuid,
        first_index,
        duplicate_index,
    }
}

/// Converts translated realized-simplex construction failures into the same
/// key- and UUID-rich public diagnostics as the primary realization path.
fn map_translated_label_error<const D: usize>(
    source: LabeledSimplexRealizationError,
    simplex: &RealizedSimplex<D>,
) -> TriangulationRealizationValidationError {
    map_simplex_label_error::<D>(
        source,
        simplex.key,
        simplex.uuid,
        &simplex.vertex_keys,
        &simplex.vertex_uuids,
        LabelFrame::Translated,
    )
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D> {
    /// Promotes proof-bearing TDS storage with explicit topology context.
    ///
    /// This is the checked refinement boundary from a Levels 1–2 [`Tds`] into
    /// the Levels 1–4 [`Triangulation`] domain. The consumed TDS already proves
    /// element validity and combinatorial consistency. This constructor installs
    /// the topology context, proves Level 3 intrinsic topology, and then proves
    /// Level 4 realized geometry without repeating the TDS checks. The Level 5
    /// Delaunay property is deliberately outside this constructor's contract.
    ///
    /// Runs the single shared Levels 3-4 publication proof.
    ///
    /// The method is deliberately non-mutating. Callers that canonicalize a
    /// candidate first must own rollback around that preprocessing and invoke
    /// this same proof before committing it.
    pub(super) fn certify_levels_three_four(
        &self,
    ) -> Result<TopologyCertificationEvidence, TriangulationCertificationError> {
        if let TriangulationConstructionState::Incomplete(vertex_count) =
            self.tds.construction_state()
        {
            return Err(TriangulationCertificationError::IncompleteConstruction {
                vertex_count: *vertex_count,
            });
        }

        let topology_evidence = self
            .certify_topology()
            .map_err(|source| TriangulationCertificationError::Topology { source })?;
        self.is_valid_realization()
            .map_err(|source| TriangulationCertificationError::Realization { source })?;
        Ok(topology_evidence)
    }

    /// Validates realized geometry only (Level 4).
    ///
    /// This method assumes lower layers have already passed validation. Use
    /// [`validate_realization`](Self::validate_realization) for cumulative Levels
    /// 1-4 validation.
    ///
    /// Euclidean topology is validated in its ordinary affine chart. Toroidal
    /// topology is validated in the stored periodic covering-space charts and
    /// across periodic translates. Spherical and hyperbolic topology currently
    /// return [`TriangulationRealizationValidationError::UnsupportedTopology`]
    /// until their model-specific realization validators are added.
    ///
    /// # Errors
    ///
    /// Returns [`TriangulationRealizationValidationError`] if the topology model is
    /// unsupported, a simplex is negatively oriented or geometrically degenerate,
    /// a periodic simplex is not contained in a single covering chart, or two
    /// maximal simplices intersect outside their shared face.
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
    /// assert!(dt.as_triangulation().is_valid_realization().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn is_valid_realization(&self) -> Result<(), TriangulationRealizationValidationError> {
        if let Some(first_violation) = self.realization_diagnostic()? {
            return Err(first_violation);
        }
        Ok(())
    }

    /// Returns the first actionable Level 4 realization diagnostic, if any.
    ///
    /// This is the repair/retry-oriented counterpart to
    /// [`is_valid_realization`](Self::is_valid_realization). It returns at most one
    /// Level 4 violation with simplex keys, simplex UUIDs, and offending vertex
    /// keys/UUIDs where applicable.
    ///
    /// # Errors
    ///
    /// Returns [`TriangulationRealizationValidationError`] when simplex realization
    /// preparation cannot continue because lower-layer TDS data are missing or
    /// malformed.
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
    /// std::assert_matches!(dt.as_triangulation().realization_diagnostic(), Ok(None));
    /// # Ok(())
    /// # }
    /// ```
    pub fn realization_diagnostic(
        &self,
    ) -> Result<
        Option<TriangulationRealizationValidationError>,
        TriangulationRealizationValidationError,
    > {
        self.first_realization_violation()
    }

    /// Builds a Level 4 realization report with key- and UUID-based violation details.
    ///
    /// This method checks realized geometry only. It does not run lower-layer
    /// TDS/topology validation and does not evaluate the Level 5 Delaunay
    /// property. Use [`validate_realization`](Self::validate_realization) for
    /// cumulative Levels 1-4 validation when pass/fail behavior is enough.
    ///
    /// # Errors
    ///
    /// Returns [`TriangulationRealizationValidationError`] when simplex realization
    /// preparation cannot continue because lower-layer TDS data are missing or
    /// malformed. Ordinary Level 4 violations are returned inside the report.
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
    /// std::assert_matches!(
    ///     dt.as_triangulation().realization_report(),
    ///     Ok(report) if report.is_valid()
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn realization_report(
        &self,
    ) -> Result<TriangulationRealizationValidationReport, TriangulationRealizationValidationError>
    {
        let topology_model = self.global_topology.model();
        let mut report = TriangulationRealizationValidationReport {
            number_of_vertices: self.tds.number_of_vertices(),
            number_of_simplices: self.tds.number_of_simplices(),
            checked_simplices: 0,
            checked_simplex_pairs: 0,
            violations: Vec::new(),
        };

        if !topology_model.supports_affine_chart_realization_validation() {
            report.violations.push(
                TriangulationRealizationValidationError::UnsupportedTopology {
                    topology: self.global_topology.kind(),
                    dimension: D,
                },
            );
            return Ok(report);
        }

        let simplices = self.collect_realized_simplices()?;
        report.checked_simplices = simplices.len();
        let periodic_domain = topology_model.periodic_domain();
        let mut invalid_simplex_keys = FastHashSet::default();

        for simplex in &simplices {
            if let Err(error) = validate_simplex_orientation(simplex, periodic_domain.as_ref()) {
                invalid_simplex_keys.insert(simplex.key);
                report.violations.push(error);
            }
            if let Some(domain) = periodic_domain
                && let Err(error) = validate_periodic_simplex_chart(simplex, &domain)
            {
                invalid_simplex_keys.insert(simplex.key);
                report.violations.push(error);
            }
        }

        let (checked_simplex_pairs, _) = for_each_candidate_simplex_pair::<D, ()>(
            &simplices,
            &invalid_simplex_keys,
            periodic_domain,
            |first, second| {
                if let Err(error) =
                    validate_topology_aware_simplex_pair(first, second, periodic_domain)
                {
                    report.violations.push(error);
                }
                ControlFlow::Continue(())
            },
        );
        report.checked_simplex_pairs = checked_simplex_pairs;

        Ok(report)
    }

    /// Performs cumulative validation for Levels 1-4.
    ///
    /// This validates:
    /// - **Levels 1-3** via [`Triangulation::validate`](Self::validate)
    /// - **Level 4** via [`Triangulation::is_valid_realization`](Self::is_valid_realization)
    ///
    /// # Errors
    ///
    /// Returns [`TriangulationRealizationValidationError`] if lower-layer
    /// validation fails, the topology cannot currently be realized-validated,
    /// or realized geometry is invalid.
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
    /// assert!(dt.as_triangulation().validate_realization().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_realization(&self) -> Result<(), TriangulationRealizationValidationError> {
        self.validate().map_err(realization_error_from_invariant)?;
        self.is_valid_realization()
    }

    /// Validates the Level 4 orientation invariant for a local simplex set.
    ///
    /// This intentionally does not perform pairwise overlap checks; insertion
    /// uses it as a cheap mutation-time guard so negative- or zero-orientation
    /// simplices fail inside the existing rollback transaction. Full realization
    /// validation remains the responsibility of
    /// [`is_valid_realization`](Self::is_valid_realization).
    pub(crate) fn validate_local_realization_orientation(
        &self,
        simplices: &[SimplexKey],
    ) -> Result<(), TriangulationRealizationValidationError> {
        let topology_model = self.global_topology.model();
        if !topology_model.supports_affine_chart_realization_validation() {
            return Ok(());
        }

        let periodic_domain = topology_model.periodic_domain();
        for &simplex_key in simplices {
            let simplex =
                self.tds
                    .simplex(simplex_key)
                    .ok_or_else(|| TdsError::SimplexNotFound {
                        simplex_key,
                        context: "local realization orientation validation".to_string(),
                    })?;
            let realized = RealizedSimplex::try_from_simplex(
                &self.tds,
                &topology_model,
                simplex_key,
                simplex,
            )?;
            validate_simplex_orientation(&realized, periodic_domain.as_ref())?;
            if let Some(domain) = periodic_domain {
                validate_periodic_simplex_chart(&realized, &domain)?;
            }
        }

        Ok(())
    }

    /// Validates the Level 4 realization invariant for a changed simplex scope.
    ///
    /// Insertion and repair already assume the pre-existing triangulation was
    /// realization-valid before the local mutation. Under that precondition, only
    /// the changed simplices can introduce a new simplex-orientation or
    /// pairwise-intersection violation, so this checks each scoped simplex
    /// against every candidate it can intersect instead of rescanning all old
    /// simplex pairs.
    pub(crate) fn validate_realization_for_simplices(
        &self,
        local_simplices: &[SimplexKey],
    ) -> Result<(), TriangulationRealizationValidationError> {
        if local_simplices.is_empty() {
            return Ok(());
        }

        let topology_model = self.global_topology.model();
        if !topology_model.supports_affine_chart_realization_validation() {
            return Err(
                TriangulationRealizationValidationError::UnsupportedTopology {
                    topology: self.global_topology.kind(),
                    dimension: D,
                },
            );
        }

        let mut local_simplex_keys = FastHashSet::default();
        local_simplex_keys.reserve(local_simplices.len());
        for &simplex_key in local_simplices {
            if !self.tds.contains_simplex(simplex_key) {
                return Err(TdsError::SimplexNotFound {
                    simplex_key,
                    context: "scoped realization validation".to_string(),
                }
                .into());
            }
            local_simplex_keys.insert(simplex_key);
        }

        let simplices = self.collect_realized_simplices()?;
        let periodic_domain = topology_model.periodic_domain();

        for simplex in &simplices {
            if !local_simplex_keys.contains(&simplex.key) {
                continue;
            }
            validate_simplex_orientation(simplex, periodic_domain.as_ref())?;
            if let Some(domain) = periodic_domain {
                validate_periodic_simplex_chart(simplex, &domain)?;
            }
        }

        let empty_skip = FastHashSet::default();
        let (_, violation) =
            for_each_scoped_candidate_simplex_pair::<D, TriangulationRealizationValidationError>(
                &simplices,
                &empty_skip,
                &local_simplex_keys,
                periodic_domain,
                |first, second| match validate_topology_aware_simplex_pair(
                    first,
                    second,
                    periodic_domain,
                ) {
                    Ok(()) => ControlFlow::Continue(()),
                    Err(error) => ControlFlow::Break(error),
                },
            );

        if let Some(error) = violation {
            return Err(error);
        }

        Ok(())
    }

    /// Collects all simplex realizations after applying the topology model's active chart.
    fn collect_realized_simplices(
        &self,
    ) -> Result<Vec<RealizedSimplex<D>>, TriangulationRealizationValidationError> {
        let topology_model = self.global_topology.model();
        self.tds
            .simplices()
            .map(|(simplex_key, simplex)| {
                RealizedSimplex::try_from_simplex(&self.tds, &topology_model, simplex_key, simplex)
            })
            .collect()
    }

    fn first_realization_violation(
        &self,
    ) -> Result<
        Option<TriangulationRealizationValidationError>,
        TriangulationRealizationValidationError,
    > {
        let topology_model = self.global_topology.model();
        if !topology_model.supports_affine_chart_realization_validation() {
            return Ok(Some(
                TriangulationRealizationValidationError::UnsupportedTopology {
                    topology: self.global_topology.kind(),
                    dimension: D,
                },
            ));
        }

        let periodic_domain = topology_model.periodic_domain();
        let mut simplices = Vec::with_capacity(self.tds.number_of_simplices());
        for (simplex_key, simplex) in self.tds.simplices() {
            let realized = RealizedSimplex::try_from_simplex(
                &self.tds,
                &topology_model,
                simplex_key,
                simplex,
            )?;
            if let Err(error) = validate_simplex_orientation(&realized, periodic_domain.as_ref()) {
                return Ok(Some(error));
            }
            if let Some(domain) = periodic_domain
                && let Err(error) = validate_periodic_simplex_chart(&realized, &domain)
            {
                return Ok(Some(error));
            }
            simplices.push(realized);
        }

        let empty_skip: FastHashSet<SimplexKey> = FastHashSet::default();
        let (_, violation) =
            for_each_candidate_simplex_pair::<D, TriangulationRealizationValidationError>(
                &simplices,
                &empty_skip,
                periodic_domain,
                |first, second| match validate_topology_aware_simplex_pair(
                    first,
                    second,
                    periodic_domain,
                ) {
                    Ok(()) => ControlFlow::Continue(()),
                    Err(error) => ControlFlow::Break(error),
                },
            );

        Ok(violation)
    }
}

/// Dispatches pairwise overlap validation through Euclidean or periodic chart logic.
fn validate_topology_aware_simplex_pair<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
    periodic_domain: Option<ToroidalDomain<D>>,
) -> Result<(), TriangulationRealizationValidationError> {
    let Some(domain) = periodic_domain else {
        if bounding_boxes_overlap(first, second) {
            if try_validate_full_facet_pair(first, second)? {
                return Ok(());
            }
            validate_simplex_pair_intersection(first, second, None)?;
        }
        return Ok(());
    };

    let shift_ranges = periodic_shift_ranges(first, second, &domain)?;
    let mut shift = [0_i32; D];
    validate_periodic_translates(first, second, &domain, &shift_ranges, 0, &mut shift)
}

/// Uses an exact side-of-facet test for adjacent simplices sharing a full facet.
///
/// When two nondegenerate D-simplices share D vertices, their intersection is
/// exactly the shared facet iff the two opposite vertices lie on opposite sides
/// of the shared facet. This avoids the more expensive barycentric intersection
/// solver for the common adjacent-pair case while preserving the same Level 4
/// error shape for invalid same-side realizations.
fn try_validate_full_facet_pair<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
) -> Result<bool, TriangulationRealizationValidationError> {
    let mut shared = SmallBuffer::<RealizedVertexIdentity<D>, MAX_PRACTICAL_DIMENSION_SIZE>::new();
    let mut first_only =
        SmallBuffer::<RealizedVertexIdentity<D>, MAX_PRACTICAL_DIMENSION_SIZE>::new();
    let mut second_only =
        SmallBuffer::<RealizedVertexIdentity<D>, MAX_PRACTICAL_DIMENSION_SIZE>::new();

    for &identity in first.realization.labels() {
        if second.realization.labels().contains(&identity) {
            shared.push(identity);
        } else {
            first_only.push(identity);
        }
    }
    for &identity in second.realization.labels() {
        if !first.realization.labels().contains(&identity) {
            second_only.push(identity);
        }
    }

    if shared.len() != D || first_only.len() != 1 || second_only.len() != 1 {
        return Ok(false);
    }

    let first_orientation = orientation_against_shared_facet(first, &shared, first_only[0])?;
    let second_orientation = orientation_against_shared_facet(second, &shared, second_only[0])?;
    match (first_orientation, second_orientation) {
        (Orientation::POSITIVE, Orientation::NEGATIVE)
        | (Orientation::NEGATIVE, Orientation::POSITIVE) => Ok(true),
        (
            Orientation::POSITIVE | Orientation::NEGATIVE,
            Orientation::POSITIVE | Orientation::NEGATIVE,
        ) => Err(shared_facet_same_side_intersection(
            first,
            second,
            realized_vertex_keys(&shared),
            realized_vertex_keys(&first_only),
            realized_vertex_keys(&second_only),
        )),
        (Orientation::DEGENERATE, _) => {
            Err(TriangulationRealizationValidationError::DegenerateSimplex {
                simplex_key: first.key,
                simplex_uuid: first.uuid,
                detail: Box::new(first.detail()),
                dimension: D,
            })
        }
        (_, Orientation::DEGENERATE) => {
            Err(TriangulationRealizationValidationError::DegenerateSimplex {
                simplex_key: second.key,
                simplex_uuid: second.uuid,
                detail: Box::new(second.detail()),
                dimension: D,
            })
        }
    }
}

/// Computes which side of a shared facet the opposite vertex occupies.
///
/// The point order is the shared facet vertices followed by one opposite
/// vertex, so the sign can be compared between adjacent simplices without
/// constructing a barycentric intersection system.
fn orientation_against_shared_facet<const D: usize>(
    simplex: &RealizedSimplex<D>,
    shared: &[RealizedVertexIdentity<D>],
    opposite: RealizedVertexIdentity<D>,
) -> Result<Orientation, TriangulationRealizationValidationError> {
    let mut points = SmallBuffer::<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE>::with_capacity(D + 1);
    for &identity in shared {
        points.push(simplex.point_for_identity(identity)?);
    }
    points.push(simplex.point_for_identity(opposite)?);

    simplex_orientation(&points).map_err(|source| {
        TriangulationRealizationValidationError::PredicateFailed {
            simplex_key: simplex.key,
            simplex_uuid: simplex.uuid,
            detail: Box::new(simplex.detail()),
            source,
        }
    })
}

/// Builds the standard Level 4 overlap diagnostic for a failed facet-side test.
///
/// Keeping the same [`TriangulationRealizationValidationError`] variant as the
/// barycentric path lets repair/report callers consume one error contract
/// regardless of which validator found the illegal intersection.
fn shared_facet_same_side_intersection<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
    shared_vertices: SimplexVertexKeyBuffer,
    first_only_witness_vertices: SimplexVertexKeyBuffer,
    second_only_witness_vertices: SimplexVertexKeyBuffer,
) -> TriangulationRealizationValidationError {
    let shared_vertex_uuids = first.vertex_uuids_for_keys(&shared_vertices);
    let first_only_witness_vertex_uuids = first.vertex_uuids_for_keys(&first_only_witness_vertices);
    let second_only_witness_vertex_uuids =
        second.vertex_uuids_for_keys(&second_only_witness_vertices);

    TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace {
        first_simplex_key: first.key,
        first_simplex_uuid: first.uuid,
        second_simplex_key: second.key,
        second_simplex_uuid: second.uuid,
        detail: Box::new(TriangulationRealizationIntersectionDetail {
            first_simplex: first.detail(),
            second_simplex: second.detail(),
            shared_vertices,
            shared_vertex_uuids,
            first_only_witness_vertices,
            first_only_witness_vertex_uuids,
            second_only_witness_vertices,
            second_only_witness_vertex_uuids,
        }),
    }
}

/// Recursively checks every periodic translate that can overlap two simplex boxes.
fn validate_periodic_translates<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
    domain: &ToroidalDomain<D>,
    shift_ranges: &[(i32, i32)],
    axis: usize,
    shift: &mut [i32; D],
) -> Result<(), TriangulationRealizationValidationError> {
    if axis == D {
        if ptr::eq(first, second) && *shift == [0; D] {
            return Ok(());
        }
        let translated = match translated_simplex(second, domain, shift) {
            Ok(translated) => translated,
            Err(TriangulationRealizationValidationError::CoordinateValidation { .. }) => {
                // Both stored charts are valid. A search translation can
                // exceed binary64 even when its shared face is finite.
                return validate_exact_translate(first, second, domain, shift);
            }
            Err(error) => return Err(error),
        };
        if bounding_boxes_overlap(first, &translated) {
            let lifted = first.needs_exact_lift(domain) || translated.needs_exact_lift(domain);
            if !lifted && try_validate_full_facet_pair(first, &translated)? {
                return Ok(());
            }
            validate_simplex_pair_intersection(first, &translated, lifted.then_some(domain))?;
        }
        return Ok(());
    }

    let (start, end) = shift_ranges[axis];
    for value in start..=end {
        shift[axis] = value;
        validate_periodic_translates(first, second, domain, shift_ranges, axis + 1, shift)?;
    }
    Ok(())
}

/// Keep labels in the original finite chart. The exact solver uses the
/// rational lifts below for all geometry, including the translated basis.
fn validate_exact_translate<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
    domain: &ToroidalDomain<D>,
    shift: &[i32; D],
) -> Result<(), TriangulationRealizationValidationError> {
    let canonical = second
        .canonical_coordinates
        .as_deref()
        .unwrap_or_else(|| second.realization.coordinates());
    let labels = second
        .realization
        .labels()
        .iter()
        .map(|label| label.translated(shift));
    let chart = LabeledSimplexRealization::try_new(labels, canonical.iter().copied())
        .map_err(|source| map_translated_label_error(source, second))?;
    let points: Vec<_> = canonical
        .iter()
        .zip(chart.labels())
        .map(|(point, label)| exact_periodic_image(point, domain.periods(), label.offset))
        .collect();
    let result = validate_lifted_intersection(
        &first.realization,
        &chart,
        &first.exact_lift(domain),
        &points,
    );
    intersection_validation_result(first, second, result)
}

/// Computes the finite integer shift range needed to test possible periodic overlaps.
fn periodic_shift_ranges<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
    domain: &ToroidalDomain<D>,
) -> Result<PeriodicShiftRangeBuffer, TriangulationRealizationValidationError> {
    (0..D)
        .map(|axis| {
            let (first_min, first_max) = coordinate_range_for_axis(&first.realization, axis)
                .expect("axis generated from 0..D must be valid");
            let (second_min, second_max) = coordinate_range_for_axis(&second.realization, axis)
                .expect("axis generated from 0..D must be valid");
            let period = domain.periods()[axis];
            let lower_bound = ((first_min - second_max) / period).floor();
            let upper_bound = ((first_max - second_min) / period).ceil();
            let Some(start) = lower_bound.to_i32() else {
                return Err(periodic_translate_range_overflow(
                    first,
                    second,
                    axis,
                    lower_bound,
                    upper_bound,
                ));
            };
            let Some(end) = upper_bound.to_i32() else {
                return Err(periodic_translate_range_overflow(
                    first,
                    second,
                    axis,
                    lower_bound,
                    upper_bound,
                ));
            };
            Ok((start, end))
        })
        .collect()
}

/// Builds the shared diagnostic for periodic shift bounds that cannot fit in `i32`.
fn periodic_translate_range_overflow<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
    axis: usize,
    lower_bound: f64,
    upper_bound: f64,
) -> TriangulationRealizationValidationError {
    TriangulationRealizationValidationError::PeriodicTranslateRangeOverflow {
        first_simplex_key: first.key,
        first_simplex_uuid: first.uuid,
        second_simplex_key: second.key,
        second_simplex_uuid: second.uuid,
        detail: Box::new(TriangulationRealizationSimplexPairDetail {
            first_simplex: first.detail(),
            second_simplex: second.detail(),
        }),
        axis,
        lower_bound,
        upper_bound,
    }
}

/// Translates identities first, then realizes each image once from its canonical
/// coordinate. The stored i8 lift and enumerated i32 translation sum exactly in
/// i64 (and f64); no rounded lifted coordinate is used as a new origin.
fn translated_simplex<const D: usize>(
    simplex: &RealizedSimplex<D>,
    domain: &ToroidalDomain<D>,
    shift: &[i32; D],
) -> Result<RealizedSimplex<D>, TriangulationRealizationValidationError> {
    let canonical = simplex
        .canonical_coordinates
        .as_deref()
        .unwrap_or_else(|| simplex.realization.coordinates());
    let labels: SmallBuffer<_, MAX_PRACTICAL_DIMENSION_SIZE> = simplex
        .realization
        .labels()
        .iter()
        .map(|identity| identity.translated(shift))
        .collect();
    let coordinates = canonical.iter().zip(&labels).map(|(coordinate, identity)| {
        from_fn(|axis| {
            // Production translates only stored i8 offsets by one i32 shift,
            // so this integer is far below f64's exact-integer limit, 2^53.
            let offset = identity.offset[axis]
                .to_f64()
                .expect("bounded periodic image offset must convert exactly to f64");
            offset.mul_add(domain.periods()[axis], coordinate[axis])
        })
    });
    let realization = LabeledSimplexRealization::try_new(labels.iter().copied(), coordinates)
        .map_err(|source| map_translated_label_error(source, simplex))?;
    Ok(RealizedSimplex {
        key: simplex.key,
        uuid: simplex.uuid,
        vertex_keys: simplex.vertex_keys.clone(),
        vertex_uuids: simplex.vertex_uuids.clone(),
        canonical_coordinates: Some(canonical.iter().copied().collect()),
        realization,
    })
}

/// A full-period edge between images of a single vertex is legitimate in
/// a quotient. Check all touching self-translates for unintended intersections
/// in that case, using the same lifted identities as for distinct simplices.
fn validate_periodic_simplex_chart<const D: usize>(
    simplex: &RealizedSimplex<D>,
    domain: &ToroidalDomain<D>,
) -> Result<(), TriangulationRealizationValidationError> {
    let labels = simplex.realization.labels();
    let mut self_shifts = [(0, 0); D];
    let repeated = labels
        .iter()
        .enumerate()
        .any(|(i, a)| labels[..i].iter().any(|b| a.key == b.key));
    let violation = if repeated || simplex.needs_exact_lift(domain) {
        let points = simplex.exact_lift(domain);
        domain
            .periods()
            .iter()
            .enumerate()
            .find_map(|(axis, &period)| {
                let values = points.iter().map(|p| &p[axis]);
                let min = values.clone().min()?;
                let max = values.max()?;
                let span = max - min;
                let limit = BigRational::from_float(period).expect("finite period");
                if span == limit
                    && labels.iter().enumerate().any(|(i, a)| {
                        labels[..i]
                            .iter()
                            .any(|b| a.key == b.key && a.offset[axis] != b.offset[axis])
                    })
                {
                    self_shifts[axis] = (-1, 1);
                    return None;
                }
                (span >= limit).then(|| {
                    (
                        axis,
                        span.to_f64().expect("nonnegative rational span"),
                        period,
                    )
                })
            })
    } else {
        periodic_simplex_span(&simplex.realization, domain)
            .map(|span| (span.axis(), span.span(), span.period()))
    };
    if let Some((axis, span, period)) = violation {
        return Err(
            TriangulationRealizationValidationError::PeriodicSimplexSpansDomain {
                simplex_key: simplex.key,
                simplex_uuid: simplex.uuid,
                detail: Box::new(simplex.detail()),
                axis,
                span,
                period,
            },
        );
    }
    if repeated {
        validate_periodic_translates(simplex, simplex, domain, &self_shifts, 0, &mut [0; D])?;
    }
    Ok(())
}

/// Use the same source coordinates when a mutation chooses its orientation
/// as when Level 4 later certifies the published simplex.
pub(super) fn periodic_orientation<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    model: &impl GlobalTopologyModel<D>,
    domain: &ToroidalDomain<D>,
    key: SimplexKey,
    simplex: &Simplex<V, D>,
) -> Result<Orientation, TriangulationRealizationValidationError> {
    let realized = RealizedSimplex::try_from_simplex(tds, model, key, simplex)?;
    exact_lift_orientation(&realized.exact_lift(domain)).map_err(|source| {
        TriangulationRealizationValidationError::PredicateFailed {
            simplex_key: key,
            simplex_uuid: simplex.uuid(),
            detail: Box::new(realized.detail()),
            source,
        }
    })
}

/// Rejects non-positive simplex orientation before pairwise overlap validation runs.
fn validate_simplex_orientation<const D: usize>(
    simplex: &RealizedSimplex<D>,
    domain: Option<&ToroidalDomain<D>>,
) -> Result<(), TriangulationRealizationValidationError> {
    let orientation = if let Some(domain) = domain.filter(|domain| simplex.needs_exact_lift(domain))
    {
        exact_lift_orientation(&simplex.exact_lift(domain))
    } else {
        let points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> =
            (0..simplex.realization.labels().len())
                .map(|index| simplex.point_at(index))
                .collect::<Result<_, _>>()?;
        simplex_orientation(&points)
    };
    match orientation {
        Ok(Orientation::POSITIVE) => Ok(()),
        Ok(Orientation::NEGATIVE) => Err(
            TriangulationRealizationValidationError::NegativeSimplexOrientation {
                simplex_key: simplex.key,
                simplex_uuid: simplex.uuid,
                detail: Box::new(simplex.detail()),
                dimension: D,
            },
        ),
        Ok(Orientation::DEGENERATE) => {
            Err(TriangulationRealizationValidationError::DegenerateSimplex {
                simplex_key: simplex.key,
                simplex_uuid: simplex.uuid,
                detail: Box::new(simplex.detail()),
                dimension: D,
            })
        }
        Err(source) => Err(TriangulationRealizationValidationError::PredicateFailed {
            simplex_key: simplex.key,
            simplex_uuid: simplex.uuid,
            detail: Box::new(simplex.detail()),
            source,
        }),
    }
}

/// Applies the cheap bounding-box prefilter before exact intersection work.
fn bounding_boxes_overlap<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
) -> bool {
    axis_aligned_bounding_boxes_overlap(&first.realization, &second.realization)
}

/// Converts pure simplex-intersection failures into triangulation-level diagnostics.
fn validate_simplex_pair_intersection<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
    domain: Option<&ToroidalDomain<D>>,
) -> Result<(), TriangulationRealizationValidationError> {
    let result = domain.map_or_else(
        || validate_simplex_intersection(&first.realization, &second.realization),
        |domain| {
            validate_lifted_intersection(
                &first.realization,
                &second.realization,
                &first.exact_lift(domain),
                &second.exact_lift(domain),
            )
        },
    );
    intersection_validation_result(first, second, result)
}

fn intersection_validation_result<const D: usize>(
    first: &RealizedSimplex<D>,
    second: &RealizedSimplex<D>,
    result: Result<(), SimplexIntersectionFailure<RealizedVertexIdentity<D>>>,
) -> Result<(), TriangulationRealizationValidationError> {
    match result {
        Ok(()) => Ok(()),
        Err(SimplexIntersectionFailure::InvalidLabels { operand, source }) => Err(
            map_translated_label_error(source, if operand == 0 { first } else { second }),
        ),
        Err(SimplexIntersectionFailure::UnsupportedDimension { dimension, max }) => Err(
            TriangulationRealizationValidationError::UnsupportedIntersectionDimension {
                dimension,
                max,
            },
        ),
        Err(SimplexIntersectionFailure::SingularBarycentricBasis) => Err(
            TriangulationRealizationValidationError::SingularBarycentricBasis {
                simplex_key: first.key,
                simplex_uuid: first.uuid,
                detail: Box::new(first.detail()),
                dimension: D,
            },
        ),
        Err(SimplexIntersectionFailure::SolverFailed { source }) => {
            Err(TriangulationRealizationValidationError::IntersectionSolverFailed { source })
        }
        Err(SimplexIntersectionFailure::ActiveSetBudgetExceeded { limit }) => {
            Err(TriangulationRealizationValidationError::IntersectionBudgetExceeded { limit })
        }
        Err(SimplexIntersectionFailure::IntersectionOutsideSharedFace { witness, .. }) => {
            let shared_vertices = realized_vertex_keys(&witness.shared);
            let first_only_witness_vertices = realized_vertex_keys(&witness.first_only_witness);
            let second_only_witness_vertices = realized_vertex_keys(&witness.second_only_witness);
            let shared_vertex_uuids = first.vertex_uuids_for_keys(&shared_vertices);
            let first_only_witness_vertex_uuids =
                first.vertex_uuids_for_keys(&first_only_witness_vertices);
            let second_only_witness_vertex_uuids =
                second.vertex_uuids_for_keys(&second_only_witness_vertices);
            Err(
                TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace {
                    first_simplex_key: first.key,
                    first_simplex_uuid: first.uuid,
                    second_simplex_key: second.key,
                    second_simplex_uuid: second.uuid,
                    detail: Box::new(TriangulationRealizationIntersectionDetail {
                        first_simplex: first.detail(),
                        second_simplex: second.detail(),
                        shared_vertices,
                        shared_vertex_uuids,
                        first_only_witness_vertices,
                        first_only_witness_vertex_uuids,
                        second_only_witness_vertices,
                        second_only_witness_vertex_uuids,
                    }),
                },
            )
        }
    }
}

/// Projects lifted identities back to canonical keys for public diagnostics.
fn realized_vertex_keys<const D: usize>(
    identities: &[RealizedVertexIdentity<D>],
) -> SimplexVertexKeyBuffer {
    identities.iter().map(|identity| identity.key).collect()
}

/// Axis-aligned bounding box for one realized simplex, tagged with its index
/// in the validated simplex list.
#[derive(Clone, Copy, Debug)]
struct SimplexBoundingBox<const D: usize> {
    /// Index of the owning simplex in the realized-simplex slice.
    simplex_index: usize,
    /// Per-axis lower bounds of the simplex vertices.
    min: [f64; D],
    /// Per-axis upper bounds of the simplex vertices.
    max: [f64; D],
}

impl<const D: usize> SimplexBoundingBox<D> {
    /// Computes the bounding box of a realized simplex from its lifted coordinates.
    fn from_realized(simplex_index: usize, simplex: &RealizedSimplex<D>) -> Self {
        let mut min = [f64::INFINITY; D];
        let mut max = [f64::NEG_INFINITY; D];
        for coords in simplex.realization.coordinates() {
            for (axis, &value) in coords.iter().enumerate() {
                min[axis] = min[axis].min(value);
                max[axis] = max[axis].max(value);
            }
        }
        Self {
            simplex_index,
            min,
            max,
        }
    }

    /// Returns whether two boxes overlap on every axis.
    ///
    /// Two axis-aligned boxes intersect if and only if their projections
    /// overlap on every coordinate axis (the separating-axis test for AABBs;
    /// see Ericson, *Real-Time Collision Detection*, ch. 4-5).
    fn overlaps(&self, other: &Self) -> bool {
        (0..D).all(|axis| self.max[axis] >= other.min[axis] && other.max[axis] >= self.min[axis])
    }
}

/// Returns the axis with the largest global coordinate extent across all boxes.
///
/// Sweeping along the widest axis keeps the active set small, which is what
/// makes sweep-and-prune near-linear in practice.
fn widest_extent_axis<const D: usize>(boxes: &[SimplexBoundingBox<D>]) -> usize {
    let mut global_min = [f64::INFINITY; D];
    let mut global_max = [f64::NEG_INFINITY; D];
    for bounding_box in boxes {
        for (axis, (&min, &max)) in bounding_box.min.iter().zip(&bounding_box.max).enumerate() {
            global_min[axis] = global_min[axis].min(min);
            global_max[axis] = global_max[axis].max(max);
        }
    }
    (0..D)
        .map(|axis| (axis, global_max[axis] - global_min[axis]))
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map_or(0, |(axis, _)| axis)
}

/// Visits candidate overlapping simplex pairs for Level 4 realization validation.
///
/// The all-pairs intersection test is `O(S^2)` in the number of simplices,
/// which dominates validation on large triangulations. For the Euclidean
/// affine chart this routine uses a **sweep-and-prune** broad phase over
/// axis-aligned bounding boxes (AABBs) to enumerate only pairs whose boxes
/// overlap, then hands each candidate to `on_pair` for the exact intersection
/// test. Returning [`ControlFlow::Break`] stops early (used by fast-fail
/// validation); the returned tuple reports the number of candidate pairs
/// examined and the break payload, if any.
///
/// # Soundness ("provably misses nothing")
///
/// Two AABBs intersect if and only if their projections overlap on every
/// coordinate axis (the separating-axis test for boxes). Sweep-and-prune sorts
/// boxes by their lower endpoint on one axis and, when processing a box `b`,
/// retires only active boxes whose upper endpoint precedes `b`'s lower endpoint
/// on that axis. Every still-active box therefore overlaps `b` on the sweep
/// axis, so the examined pairs are a superset of all pairs that overlap on
/// *every* axis. No intersecting simplex pair can be skipped, so replacing the
/// quadratic scan with this broad phase preserves Level 4 correctness while
/// only pruning pairs that provably cannot intersect.
///
/// Periodic (toroidal) charts are excluded: a simplex near one boundary can
/// overlap another near the opposite boundary through a wrap-around translate
/// whose lifted-chart AABB is far away, so a lifted-coordinate sweep is not
/// sound. Those charts (and the degenerate `D == 0` chart, which has no sweep
/// axis) retain exhaustive pairwise enumeration until a periodic-aware broad
/// phase is added.
///
/// # Complexity
///
/// Euclidean: about `O(S log S)` for triangulations with bounded local overlap
/// (sorting dominates); worst case `O(S^2)` when many boxes overlap on the
/// sweep axis. Periodic: `O(S^2)`.
///
/// # References
///
/// - Cohen, Lin, Manocha, and Ponamgi, "I-COLLIDE" (1995): sweep-and-prune.
/// - Baraff, "Dynamic Simulation of Non-Penetrating Rigid Bodies" (1992):
///   coordinate sort-and-sweep.
/// - Ericson, *Real-Time Collision Detection* (2005), ch. 7 (sweep-and-prune)
///   and ch. 4-5 (AABB separating-axis test).
///
/// See `REFERENCES.md`, "Realized-Simplex Overlap Detection (Level 4 Validation)".
fn for_each_candidate_simplex_pair<const D: usize, B>(
    simplices: &[RealizedSimplex<D>],
    skip: &FastHashSet<SimplexKey>,
    periodic_domain: Option<ToroidalDomain<D>>,
    on_pair: impl FnMut(&RealizedSimplex<D>, &RealizedSimplex<D>) -> ControlFlow<B>,
) -> (usize, Option<B>) {
    // Lifted-chart AABBs cannot express wrap-around overlaps, and a degenerate
    // 0-dimensional chart has no sweep axis, so both fall back to exhaustive
    // pairwise enumeration.
    if periodic_domain.is_some() || D == 0 {
        return exhaustive_candidate_simplex_pairs(simplices, skip, on_pair);
    }
    sweep_and_prune_candidate_simplex_pairs(simplices, skip, None, on_pair)
}

/// Visits candidate pairs where at least one simplex belongs to a changed scope.
fn for_each_scoped_candidate_simplex_pair<const D: usize, B>(
    simplices: &[RealizedSimplex<D>],
    skip: &FastHashSet<SimplexKey>,
    scope: &FastHashSet<SimplexKey>,
    periodic_domain: Option<ToroidalDomain<D>>,
    on_pair: impl FnMut(&RealizedSimplex<D>, &RealizedSimplex<D>) -> ControlFlow<B>,
) -> (usize, Option<B>) {
    if scope.is_empty() {
        return for_each_candidate_simplex_pair(simplices, skip, periodic_domain, on_pair);
    }
    if periodic_domain.is_some() || D == 0 {
        return scoped_exhaustive_candidate_simplex_pairs(simplices, skip, scope, on_pair);
    }
    sweep_and_prune_candidate_simplex_pairs(simplices, skip, Some(scope), on_pair)
}

/// Exhaustive `O(S^2)` pairwise enumeration over non-skipped simplices.
fn exhaustive_candidate_simplex_pairs<const D: usize, B>(
    simplices: &[RealizedSimplex<D>],
    skip: &FastHashSet<SimplexKey>,
    mut on_pair: impl FnMut(&RealizedSimplex<D>, &RealizedSimplex<D>) -> ControlFlow<B>,
) -> (usize, Option<B>) {
    let mut examined = 0_usize;
    for (first_index, first_simplex) in simplices.iter().enumerate() {
        if skip.contains(&first_simplex.key) {
            continue;
        }

        for second_simplex in &simplices[first_index + 1..] {
            if skip.contains(&second_simplex.key) {
                continue;
            }

            examined += 1;
            if let ControlFlow::Break(value) = on_pair(first_simplex, second_simplex) {
                return (examined, Some(value));
            }
        }
    }
    (examined, None)
}

/// Exhaustive scoped pair enumeration for periodic charts.
///
/// The periodic path cannot use lifted-coordinate sweep-and-prune, but a local
/// mutation only needs changed-vs-all pairs. This keeps automatic insertion
/// validation proportional to the changed scope instead of all old pairs.
fn scoped_exhaustive_candidate_simplex_pairs<const D: usize, B>(
    simplices: &[RealizedSimplex<D>],
    skip: &FastHashSet<SimplexKey>,
    scope: &FastHashSet<SimplexKey>,
    mut on_pair: impl FnMut(&RealizedSimplex<D>, &RealizedSimplex<D>) -> ControlFlow<B>,
) -> (usize, Option<B>) {
    let mut examined = 0_usize;
    for (local_index, local_simplex) in simplices.iter().enumerate() {
        if !scope.contains(&local_simplex.key) || skip.contains(&local_simplex.key) {
            continue;
        }

        for (other_index, other_simplex) in simplices.iter().enumerate() {
            if other_index == local_index || skip.contains(&other_simplex.key) {
                continue;
            }
            if scope.contains(&other_simplex.key) && other_index < local_index {
                continue;
            }

            examined += 1;
            let first_index = local_index.min(other_index);
            let second_index = local_index.max(other_index);
            if let ControlFlow::Break(value) =
                on_pair(&simplices[first_index], &simplices[second_index])
            {
                return (examined, Some(value));
            }
        }
    }
    (examined, None)
}

/// Sweep-and-prune broad phase over Euclidean simplex bounding boxes.
///
/// See [`for_each_candidate_simplex_pair`] for the completeness argument and
/// references.
fn sweep_and_prune_candidate_simplex_pairs<const D: usize, B>(
    simplices: &[RealizedSimplex<D>],
    skip: &FastHashSet<SimplexKey>,
    scope: Option<&FastHashSet<SimplexKey>>,
    mut on_pair: impl FnMut(&RealizedSimplex<D>, &RealizedSimplex<D>) -> ControlFlow<B>,
) -> (usize, Option<B>) {
    let mut boxes: Vec<SimplexBoundingBox<D>> = simplices
        .iter()
        .enumerate()
        .filter(|(_, simplex)| !skip.contains(&simplex.key))
        .map(|(index, simplex)| SimplexBoundingBox::from_realized(index, simplex))
        .collect();
    if boxes.len() < 2 {
        return (0, None);
    }

    let sweep_axis = widest_extent_axis(&boxes);
    boxes.sort_unstable_by(|left, right| left.min[sweep_axis].total_cmp(&right.min[sweep_axis]));

    let mut active: Vec<usize> = Vec::new();
    let mut local_active: Vec<usize> = Vec::new();
    let mut examined = 0_usize;
    for current in 0..boxes.len() {
        let current_min = boxes[current].min[sweep_axis];
        // Only scoped boxes need to inspect the entire active set. Retire
        // expired boxes lazily from whichever list this step consults.
        let local =
            scope.is_none_or(|keys| keys.contains(&simplices[boxes[current].simplex_index].key));
        let candidates = if local {
            &mut active
        } else {
            &mut local_active
        };
        candidates.retain(|&candidate| boxes[candidate].max[sweep_axis] >= current_min);
        for &candidate in candidates.iter() {
            if !boxes[candidate].overlaps(&boxes[current]) {
                continue;
            }
            examined += 1;
            let first_index = boxes[candidate]
                .simplex_index
                .min(boxes[current].simplex_index);
            let second_index = boxes[candidate]
                .simplex_index
                .max(boxes[current].simplex_index);
            if let ControlFlow::Break(value) =
                on_pair(&simplices[first_index], &simplices[second_index])
            {
                return (examined, Some(value));
            }
        }
        active.push(current);
        if local && scope.is_some() {
            local_active.push(current);
        }
    }
    (examined, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::builder::DelaunayTriangulationBuilder;
    use crate::core::vertex::Vertex;
    use crate::delaunay_property_validation::DelaunayValidationError;
    use crate::geometry::kernel::FastKernel;
    use crate::geometry::traits::coordinate::InvalidCoordinateValue;
    use crate::topology::traits::topological_space::{GlobalTopology, ToroidalConstructionMode};
    use crate::validation::{DelaunayTriangulationValidationError, DelaunayVerificationError};
    use crate::vertex;

    use approx::assert_abs_diff_eq;
    use la_stack::{FromPrimitive, Signed};
    use slotmap::KeyData;

    use std::assert_matches;
    use std::error::Error as StdError;
    use std::iter::once;

    fn test_vertex<const D: usize>(coords: [f64; D]) -> Vertex<(), D> {
        vertex!(coords).unwrap()
    }

    /// Preserves the five binary64 inputs of the issue's independent separator.
    fn seed_3291_coordinates() -> [[f64; 2]; 5] {
        [
            [3.005_476_804_546_397_3, 1.970_856_741_541_091_8],
            [1.002_255_155_241_919_7, 0.012_991_573_136_809_986],
            [3.024_162_370_210_636, 0.017_907_303_726_276_47],
            [2.983_569_587_895_092_7, 1.025_632_022_322_623_8],
            [2.013_208_763_062_795_7, 2.984_199_438_683_351_2],
        ]
    }

    /// Computes the planar separator independently of the production predicates/LP.
    fn rational_planar_determinant(
        p: &[BigRational; 2],
        q: &[BigRational; 2],
        x: &[BigRational; 2],
    ) -> BigRational {
        (&q[0] - &p[0]) * (&x[1] - &p[1]) - (&q[1] - &p[1]) * (&x[0] - &p[0])
    }

    /// Exercises stored lifts, composed translations, and inverse paths without
    /// replacing the small seam coordinate by an exactly representable fixture.
    fn assert_periodic_identity_paths<const D: usize>() {
        let mut coordinates = vec![[0.017_907_303_726_276_47; D]; D + 1];
        for axis in 0..D {
            coordinates[axis + 1][axis] = 0.25;
        }
        let (tds, keys) =
            tds_from_vertices_and_simplices_with_keys(&coordinates, &[(0..=D).collect()]);
        let domain = ToroidalDomain::try_new([3.0; D]).unwrap();
        let topology =
            GlobalTopology::try_toroidal([3.0; D], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        for lift in [-128_i8, -1, 0, 1, 127] {
            let mut lifted_tds = tds.clone();
            lifted_tds
                .simplex_mut(keys[0])
                .unwrap()
                .set_periodic_vertex_offsets(vec![[lift; D]; D + 1])
                .unwrap();
            let tri = tri_from_tds_with_topology(lifted_tds, topology);
            let original = tri.collect_realized_simplices().unwrap().pop().unwrap();
            let canonical = translated_simplex(&original, &domain, &[-i32::from(lift); D]).unwrap();
            assert_eq!(
                canonical
                    .realization
                    .coordinates()
                    .iter()
                    .map(|p| p.map(f64::to_bits))
                    .collect::<Vec<_>>(),
                coordinates
                    .iter()
                    .map(|p| p.map(f64::to_bits))
                    .collect::<Vec<_>>(),
                "inverse chart shift must recover the canonical bits",
            );
            for shift in [i32::MIN, -2, 0, 2, i32::MAX] {
                let direct = translated_simplex(&original, &domain, &[shift; D]).unwrap();
                // Splitting off one stored lift follows a distinct rounding path
                // in the old implementation, but has exactly the same identity.
                let via_canonical =
                    translated_simplex(&canonical, &domain, &[i32::from(lift); D]).unwrap();
                let composed = translated_simplex(&via_canonical, &domain, &[shift; D]).unwrap();
                assert_eq!(direct.realization.labels(), composed.realization.labels());
                assert_eq!(
                    direct
                        .realization
                        .coordinates()
                        .iter()
                        .map(|p| p.map(f64::to_bits))
                        .collect::<Vec<_>>(),
                    composed
                        .realization
                        .coordinates()
                        .iter()
                        .map(|p| p.map(f64::to_bits))
                        .collect::<Vec<_>>(),
                );
            }
        }
    }

    fn assert_explicit_torus_ignores_image_offsets<const D: usize>() {
        let mut coordinates = vec![[0.125; D]; D + 1];
        for axis in 0..D {
            coordinates[axis + 1][axis] = 0.5;
        }
        let (mut tds, keys) =
            tds_from_vertices_and_simplices_with_keys(&coordinates, &[(0..=D).collect()]);
        tds.simplex_mut(keys[0])
            .unwrap()
            .set_periodic_vertex_offsets(vec![[1; D]; D + 1])
            .unwrap();
        let topology =
            GlobalTopology::try_toroidal([3.0; D], ToroidalConstructionMode::Explicit).unwrap();
        let tri = tri_from_tds_with_topology(tds, topology);
        let original = tri.collect_realized_simplices().unwrap().pop().unwrap();
        assert_eq!(original.realization.coordinates(), coordinates.as_slice());
        let domain = ToroidalDomain::try_new([3.0; D]).unwrap();
        let translated = translated_simplex(&original, &domain, &[0; D]).unwrap();
        assert_eq!(translated.realization.coordinates(), coordinates.as_slice());
        assert!(
            translated
                .realization
                .labels()
                .iter()
                .all(|identity| identity.offset == [0; D])
        );
    }

    #[test]
    fn certification_rejects_incomplete_construction_before_topology_checks() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        tds.insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        tds.force_construction_incomplete_for_test(1);
        let triangulation = tri_from_tds(tds);

        let Err(TriangulationCertificationError::IncompleteConstruction { vertex_count }) =
            triangulation.certify_levels_three_four()
        else {
            panic!("incomplete storage should fail before topology checks");
        };
        assert_eq!(vertex_count, 1);
    }

    fn tds_from_vertices_and_simplices<const D: usize>(
        coords: &[[f64; D]],
        simplices: &[Vec<usize>],
    ) -> Tds<(), (), D> {
        tds_from_vertices_and_simplices_with_keys(coords, simplices).0
    }

    fn tds_from_vertices_and_simplices_with_keys<const D: usize>(
        coords: &[[f64; D]],
        simplices: &[Vec<usize>],
    ) -> (Tds<(), (), D>, Vec<SimplexKey>) {
        let mut tds = Tds::empty();
        let vertex_keys: Vec<_> = coords
            .iter()
            .map(|coords| {
                tds.insert_vertex_with_mapping(test_vertex(*coords))
                    .unwrap()
            })
            .collect();

        let mut simplex_keys = Vec::with_capacity(simplices.len());
        for simplex_vertices in simplices {
            let vertices: Vec<_> = simplex_vertices
                .iter()
                .map(|&index| vertex_keys[index])
                .collect();
            let simplex_key = tds
                .insert_simplex_with_mapping(Simplex::try_new_with_data(vertices, None).unwrap())
                .unwrap();
            simplex_keys.push(simplex_key);
        }

        tds.force_construction_complete_for_test();
        tds.assign_neighbors().unwrap();
        tds.assign_incident_simplices().unwrap();
        (tds, simplex_keys)
    }

    fn tri_from_tds<const D: usize>(
        tds: Tds<(), (), D>,
    ) -> Triangulation<FastKernel<f64>, (), (), D> {
        Triangulation::new_with_tds(FastKernel::new(), tds)
    }

    fn tri_from_tds_with_topology<const D: usize>(
        tds: Tds<(), (), D>,
        global_topology: GlobalTopology<D>,
    ) -> Triangulation<FastKernel<f64>, (), (), D> {
        let mut tri = tri_from_tds(tds);
        tri.global_topology = global_topology;
        tri
    }

    fn realization_detail() -> TriangulationRealizationSimplexDetail {
        TriangulationRealizationSimplexDetail {
            key: SimplexKey::default(),
            uuid: Uuid::nil(),
            vertices: SimplexVertexKeyBuffer::new(),
            vertex_uuids: SimplexVertexUuidBuffer::new(),
        }
    }

    fn realization_pair_detail() -> TriangulationRealizationSimplexPairDetail {
        TriangulationRealizationSimplexPairDetail {
            first_simplex: realization_detail(),
            second_simplex: realization_detail(),
        }
    }

    fn realization_intersection_detail() -> TriangulationRealizationIntersectionDetail {
        TriangulationRealizationIntersectionDetail {
            first_simplex: realization_detail(),
            second_simplex: realization_detail(),
            shared_vertices: SimplexVertexKeyBuffer::new(),
            shared_vertex_uuids: SimplexVertexUuidBuffer::new(),
            first_only_witness_vertices: SimplexVertexKeyBuffer::new(),
            first_only_witness_vertex_uuids: SimplexVertexUuidBuffer::new(),
            second_only_witness_vertices: SimplexVertexKeyBuffer::new(),
            second_only_witness_vertex_uuids: SimplexVertexUuidBuffer::new(),
        }
    }

    fn assert_realization_error_kind(
        source: &TriangulationRealizationValidationError,
        expected: TriangulationRealizationValidationErrorKind,
    ) {
        assert_eq!(
            TriangulationRealizationValidationErrorKind::from(source),
            expected
        );
    }

    fn assert_single_simplex_realizes<const D: usize>() {
        let mut coords = Vec::with_capacity(D + 1);
        coords.push([0.0; D]);
        for axis in 0..D {
            let mut point = [0.0; D];
            point[axis] = 1.0;
            coords.push(point);
        }
        let simplex = (0..=D).collect();
        let mut tri = tri_from_tds(tds_from_vertices_and_simplices(&coords, &[simplex]));
        tri.normalize_and_promote_orientation()
            .expect("fixture orientation should canonicalize");
        assert!(tri.is_valid_realization().is_ok());
    }

    #[test]
    fn is_valid_realization_accepts_single_simplex_dimensions_two_through_five() {
        assert_single_simplex_realizes::<2>();
        assert_single_simplex_realizes::<3>();
        assert_single_simplex_realizes::<4>();
        assert_single_simplex_realizes::<5>();
    }

    #[test]
    fn unsupported_intersection_dimension_remains_typed_through_validation_layers() {
        let mut coords = vec![[0.0; 9]];
        for axis in 0..9 {
            let mut point = [0.0; 9];
            point[axis] = 1.0;
            coords.push(point);
        }
        // Test the private geometry adapter directly: a 9D simplex exceeds
        // the TDS owner's supported arity. Distinct labels with identical
        // geometry intersect in their complete interiors.
        let realized = [1_u64, 11].map(|first_key| {
            let vertex_keys: SimplexVertexKeyBuffer = (first_key..first_key + 10)
                .map(|index| VertexKey::from(KeyData::from_ffi(index)))
                .collect();
            let vertex_uuids = (first_key..first_key + 10)
                .map(|index| Uuid::from_u128(u128::from(index)))
                .collect();
            let labels = vertex_keys.iter().map(|&key| RealizedVertexIdentity {
                key,
                offset: [0_i64; 9],
            });
            let realization =
                LabeledSimplexRealization::try_new(labels, coords.iter().copied()).unwrap();
            RealizedSimplex {
                key: SimplexKey::from(KeyData::from_ffi(first_key)),
                uuid: Uuid::from_u128(u128::from(first_key)),
                vertex_keys,
                vertex_uuids,
                canonical_coordinates: None,
                realization,
            }
        });
        let error =
            validate_simplex_pair_intersection(&realized[0], &realized[1], None).unwrap_err();
        assert_matches!(
            error,
            TriangulationRealizationValidationError::UnsupportedIntersectionDimension {
                dimension: 9,
                max: 8,
            }
        );
        assert_realization_error_kind(
            &error,
            TriangulationRealizationValidationErrorKind::UnsupportedIntersectionDimension,
        );
        assert_eq!(
            realization_error_from_invariant(InvariantError::Realization {
                source: error.clone(),
            }),
            error
        );
        assert_matches!(
            DelaunayTriangulationValidationError::from(error),
            DelaunayTriangulationValidationError::Realization { source }
                if matches!(
                    source.as_ref(),
                    TriangulationRealizationValidationError::UnsupportedIntersectionDimension {
                        dimension: 9,
                        max: 8,
                    }
                )
        );
    }

    #[test]
    fn validate_realization_accepts_builder_constructed_triangulation() {
        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
            test_vertex([0.25, 0.25, 0.25]),
        ];
        let dt = DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .unwrap();

        assert!(dt.as_triangulation().validate_realization().is_ok());
    }

    #[test]
    fn is_valid_realization_accepts_two_tetrahedra_sharing_a_facet() {
        let coords = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let tds = tds_from_vertices_and_simplices(&coords, &[vec![0, 1, 2, 3], vec![0, 2, 1, 4]]);
        let mut tri = tri_from_tds(tds);
        tri.normalize_and_promote_orientation()
            .expect("fixture orientation should canonicalize");

        assert!(tri.is_valid_realization().is_ok());
    }

    #[test]
    fn full_facet_shortcut_rejects_same_side_overlap() {
        let coords = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.25, 0.25, 0.5],
        ];
        let tds = tds_from_vertices_and_simplices(&coords, &[vec![0, 1, 2, 3], vec![0, 2, 1, 4]]);
        let tri = tri_from_tds(tds);
        let simplices = tri
            .collect_realized_simplices()
            .expect("fixture simplices should realize");
        let err = validate_topology_aware_simplex_pair(&simplices[0], &simplices[1], None)
            .expect_err("same-side simplices must overlap outside their shared facet");

        assert_matches!(
            err,
            TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace {
                detail,
                ..
            } if detail.shared_vertices.len() == 3
                && detail.shared_vertex_uuids.len() == 3
                && detail.first_only_witness_vertices.len() == 1
                && detail.first_only_witness_vertex_uuids.len() == 1
                && detail.second_only_witness_vertices.len() == 1
                && detail.second_only_witness_vertex_uuids.len() == 1
        );
    }

    #[test]
    fn validate_realization_rejects_degenerate_simplex() {
        let coords = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]];
        let tds = tds_from_vertices_and_simplices(&coords, &[vec![0, 1, 2]]);
        let tri = tri_from_tds(tds);

        let diagnostic = tri
            .realization_diagnostic()
            .unwrap()
            .expect("degenerate simplex should produce a diagnostic");
        let report_first = tri
            .realization_report()
            .unwrap()
            .violations
            .into_iter()
            .next()
            .expect("degenerate simplex should be the first report violation");
        assert_eq!(diagnostic, report_first);

        let err = tri.is_valid_realization().unwrap_err();
        assert_eq!(err, diagnostic);
        assert_matches!(
            err,
            TriangulationRealizationValidationError::DegenerateSimplex { dimension: 2, .. }
        );
    }

    #[test]
    fn negative_orientation_is_level_four_not_level_three() {
        let coords = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let tds = tds_from_vertices_and_simplices(&coords, &[vec![0, 2, 1]]);
        let tri = tri_from_tds(tds);

        tri.is_valid_topology()
            .expect("intrinsic topology must not depend on coordinate orientation");
        let error = tri
            .validate_realization()
            .expect_err("negative coordinate orientation must fail Level 4");

        assert_matches!(
            error,
            TriangulationRealizationValidationError::NegativeSimplexOrientation {
                dimension: 2,
                ..
            }
        );
    }

    #[test]
    fn is_valid_realization_preserves_duplicate_label_detail() {
        let coords = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let (mut tds, simplex_keys) =
            tds_from_vertices_and_simplices_with_keys(&coords, &[vec![0, 1, 2]]);
        let simplex_key = simplex_keys[0];
        let (duplicate_key, middle_key, duplicate_uuid) = {
            let simplex = tds
                .simplex(simplex_key)
                .expect("fixture simplex should exist");
            let duplicate_key = simplex.vertices()[0];
            let middle_key = simplex.vertices()[1];
            let duplicate_uuid = tds
                .vertex(duplicate_key)
                .expect("duplicate fixture vertex should exist")
                .uuid();
            (duplicate_key, middle_key, duplicate_uuid)
        };
        {
            let simplex = tds
                .simplex_mut(simplex_key)
                .expect("fixture simplex should be mutable");
            simplex.clear_vertex_keys();
            simplex.push_vertex_key(duplicate_key);
            simplex.push_vertex_key(middle_key);
            simplex.push_vertex_key(duplicate_key);
        }
        let tri = tri_from_tds(tds);

        let err = tri.is_valid_realization().unwrap_err();

        assert_matches!(
            err,
            TriangulationRealizationValidationError::DuplicateSimplexRealizationLabel {
                simplex_key: observed_simplex_key,
                vertex_key,
                vertex_uuid,
                first_index: 0,
                duplicate_index: 2,
                detail,
                ..
            } if observed_simplex_key == simplex_key
                && vertex_key == duplicate_key
                && vertex_uuid == duplicate_uuid
                && detail.vertices.len() == 3
                && detail.vertex_uuids.len() == 3
        );
    }

    #[test]
    fn realization_report_includes_degenerate_simplex_vertices() {
        let coords = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]];
        let tds = tds_from_vertices_and_simplices(&coords, &[vec![0, 1, 2]]);
        let tri = tri_from_tds(tds);

        let report = tri
            .realization_report()
            .expect("realization report should be generated");
        assert!(!report.is_valid());
        assert_eq!(report.checked_simplices, 1);
        assert_matches!(
            &report.violations[..],
            [TriangulationRealizationValidationError::DegenerateSimplex {
                detail,
                dimension: 2,
                ..
            }] if detail.vertices.len() == 3 && detail.vertex_uuids.len() == 3
        );
    }

    #[test]
    fn is_valid_realization_rejects_nonadjacent_edge_crossing() {
        let coords = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [1.0, -1.0]];
        let tds = tds_from_vertices_and_simplices(
            &coords,
            &[vec![0, 1, 2], vec![2, 1, 3], vec![3, 2, 4]],
        );
        let tri = tri_from_tds(tds);

        let err = tri.is_valid_realization().unwrap_err();
        assert_matches!(
            err,
            TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace { .. }
        );
    }

    #[test]
    fn scoped_sweep_matches_exhaustive_pairs_including_boundary_contacts() {
        let coords = [[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0.5, 0.5]];
        let cells = [vec![0, 1, 4], vec![1, 2, 4], vec![2, 3, 4], vec![3, 0, 4]];
        let tri = tri_from_tds(tds_from_vertices_and_simplices(&coords, &cells));
        let cells = tri.collect_realized_simplices().unwrap();
        for mask in 1..16 {
            let scope = cells
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, cell)| cell.key)
                .collect();
            for skip in [FastHashSet::default(), once(cells[0].key).collect()] {
                let mut expected = FastHashSet::default();
                scoped_exhaustive_candidate_simplex_pairs(&cells, &skip, &scope, |a, b| {
                    expected.insert((a.key, b.key));
                    ControlFlow::<()>::Continue(())
                });
                let mut actual = FastHashSet::default();
                let (examined, _) =
                    for_each_scoped_candidate_simplex_pair(&cells, &skip, &scope, None, |a, b| {
                        assert!(actual.insert((a.key, b.key)));
                        ControlFlow::<()>::Continue(())
                    });
                assert_eq!(actual, expected);
                assert_eq!(examined, expected.len());
            }
        }
    }

    #[test]
    fn is_valid_realization_sweep_and_prune_detects_interposed_overlap() {
        // Regression guard for the sweep-and-prune broad phase: triangles A and
        // B genuinely overlap (no shared vertices), but triangle C sits between
        // them in the sweep-axis ordering while overlapping neither. A naive
        // "compare only neighbors in sorted order" prune would drop the A/B
        // pair; sweep-and-prune keeps A active across C and still reports the
        // overlap, so the broad phase must not introduce a false negative.
        let coords = [
            [0.0, 0.0],  // 0  A
            [10.0, 0.0], // 1  A
            [0.0, 2.0],  // 2  A
            [3.0, -1.0], // 3  C (x between A and B, disjoint in y)
            [4.0, -1.0], // 4  C
            [3.5, -0.5], // 5  C
            [4.5, -1.0], // 6  B (overlaps A)
            [5.5, -1.0], // 7  B
            [4.5, 2.0],  // 8  B
        ];
        let tds = tds_from_vertices_and_simplices(
            &coords,
            &[vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]],
        );
        let tri = tri_from_tds(tds);

        let err = tri.is_valid_realization().unwrap_err();
        assert_matches!(
            err,
            TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace { .. }
        );
    }

    #[test]
    fn realization_report_includes_intersection_witness_vertices() {
        let coords = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [1.0, -1.0]];
        let tds = tds_from_vertices_and_simplices(
            &coords,
            &[vec![0, 1, 2], vec![2, 1, 3], vec![3, 2, 4]],
        );
        let tri = tri_from_tds(tds);

        let report = tri
            .realization_report()
            .expect("realization report should be generated");
        let intersection =
            report
                .violations
                .iter()
                .find(|violation| {
                    matches!(
                    violation,
                    TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace {
                        ..
                    }
                )
                })
                .expect("report should include an illegal simplex intersection");

        assert_matches!(
            intersection,
            TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace {
                detail,
                ..
            } if detail.first_simplex.vertices.len() == 3
                && detail.first_simplex.vertex_uuids.len() == 3
                && detail.second_simplex.vertices.len() == 3
                && detail.second_simplex.vertex_uuids.len() == 3
                && !detail.first_only_witness_vertices.is_empty()
                && detail.first_only_witness_vertices.len()
                    == detail.first_only_witness_vertex_uuids.len()
                && !detail.second_only_witness_vertices.is_empty()
                && detail.second_only_witness_vertices.len()
                    == detail.second_only_witness_vertex_uuids.len()
        );
    }

    #[test]
    fn is_valid_realization_accepts_lifted_toroidal_simplex_chart() {
        let coords = [[0.9, 0.1], [0.1, 0.1], [0.9, 0.3]];
        let (mut tds, simplex_keys) =
            tds_from_vertices_and_simplices_with_keys(&coords, &[vec![0, 1, 2]]);
        tds.simplex_mut(simplex_keys[0])
            .unwrap()
            .set_periodic_vertex_offsets(vec![[0, 0], [1, 0], [0, 0]])
            .unwrap();
        let tri = tri_from_tds_with_topology(
            tds,
            GlobalTopology::try_toroidal([1.0, 1.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap(),
        );

        assert!(tri.is_valid_realization().is_ok());
    }

    #[test]
    fn translated_simplex_updates_lifted_vertex_identities() {
        let coords = [[0.9, 0.1], [0.1, 0.1], [0.9, 0.3]];
        let (mut tds, simplex_keys) =
            tds_from_vertices_and_simplices_with_keys(&coords, &[vec![0, 1, 2]]);
        tds.simplex_mut(simplex_keys[0])
            .unwrap()
            .set_periodic_vertex_offsets(vec![[0, 0], [1, 0], [0, 0]])
            .unwrap();
        let tri = tri_from_tds_with_topology(
            tds,
            GlobalTopology::try_toroidal([1.0, 1.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap(),
        );
        let realized = tri
            .collect_realized_simplices()
            .expect("periodic simplex should realize")
            .pop()
            .expect("fixture should contain one simplex");
        let shift = [-1_i32, 2_i32];
        let translated = translated_simplex(&realized, &ToroidalDomain::unit(), &shift)
            .expect("finite periodic translation should succeed");

        for (before, after) in realized
            .realization
            .labels()
            .iter()
            .zip(translated.realization.labels())
        {
            assert_eq!(before.key, after.key);
            assert_eq!(
                after.offset,
                from_fn(|axis| before.offset[axis] + i64::from(shift[axis])),
            );
        }
    }

    #[test]
    fn seed_3291_scoped_and_global_realization_accept_original_final_state() {
        let tds: Tds<u32, i32, 2> = ciborium::from_reader(
            include_bytes!("../../tests/fixtures/periodic_seed_3291/after_final_move.cbor")
                .as_slice(),
        )
        .unwrap();
        let mut tri = Triangulation::new_with_tds(FastKernel::<f64>::new(), tds);
        for coordinates in seed_3291_coordinates() {
            assert!(tri.vertices().any(|(_, vertex)| {
                vertex.point().coords().map(f64::to_bits) == coordinates.map(f64::to_bits)
            }));
        }
        tri.global_topology =
            GlobalTopology::try_toroidal([4.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        for (key, _) in tri.simplices() {
            tri.validate_realization_for_simplices(&[key])
                .expect("every local scope must accept the valid original contact");
        }
        tri.is_valid_realization().unwrap();
        assert!(tri.realization_report().unwrap().is_valid());
    }

    #[test]
    fn seed_3291_exact_separator_proves_contact_and_rounding_sliver() {
        let coordinates = seed_3291_coordinates();
        let offsets = [[-1, -1], [0, 0], [-1, 0], [-1, 0], [-1, -1]];
        let exact: Vec<[BigRational; 2]> = coordinates
            .iter()
            .zip(offsets)
            .map(|(point, offset)| {
                from_fn(|axis| {
                    BigRational::from_f64(point[axis]).unwrap()
                        + BigRational::from_integer((offset[axis] * [4, 3][axis]).into())
                })
            })
            .collect();
        let [point_a, point_b, point_c, point_d, point_e] = exact.as_slice() else {
            panic!("five witness vertices")
        };
        assert!(rational_planar_determinant(point_c, point_a, point_b).is_positive());
        assert_eq!(
            rational_planar_determinant(point_c, point_a, point_c),
            BigRational::from_integer(0.into())
        );
        assert!(rational_planar_determinant(point_c, point_a, point_d).is_negative());
        assert!(rational_planar_determinant(point_c, point_a, point_e).is_negative());
        let shared_y = coordinates[2][1];
        let rounded_y = (shared_y + 3.0) - 3.0;
        assert_eq!(
            BigRational::from_f64(rounded_y - shared_y).unwrap(),
            BigRational::new((-1).into(), (1_u64 << 52).into())
        );
        let inconsistent_c = [
            point_c[0].clone(),
            BigRational::from_f64(rounded_y).unwrap(),
        ];
        assert!(rational_planar_determinant(point_c, point_a, &inconsistent_c).is_positive());
    }

    #[test]
    fn seed_3291_pair_orders_and_chart_paths_accept_contact_reject_overlap() {
        let topology =
            GlobalTopology::try_toroidal([4.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        for overlap in [false, true] {
            let mut coordinates = seed_3291_coordinates();
            if overlap {
                coordinates[4] = [0.0, 0.0];
            }
            for chart in [-2_i8, -1, 0, 1, 2] {
                let (mut tds, keys) = tds_from_vertices_and_simplices_with_keys(
                    &coordinates,
                    &[vec![0, 1, 2], vec![2, 3, 4]],
                );
                tds.simplex_mut(keys[0])
                    .unwrap()
                    .set_periodic_vertex_offsets(vec![[-1, -1], [0, 0], [-1, 0]])
                    .unwrap();
                let mut second_offsets =
                    vec![[0, 1], [0, 1], if overlap { [1, 1] } else { [0, 0] }];
                for offset in &mut second_offsets {
                    for value in offset {
                        *value += chart;
                    }
                }
                tds.simplex_mut(keys[1])
                    .unwrap()
                    .set_periodic_vertex_offsets(second_offsets)
                    .unwrap();
                let tri = tri_from_tds_with_topology(tds, topology);
                let pair = tri.collect_realized_simplices().unwrap();
                for (first, second) in [(&pair[0], &pair[1]), (&pair[1], &pair[0])] {
                    let result = validate_topology_aware_simplex_pair(
                        first,
                        second,
                        topology.model().periodic_domain(),
                    );
                    if overlap {
                        assert_matches!(result, Err(TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace { .. }));
                    } else {
                        result.expect(
                            "the original contact must be independent of chart and pair order",
                        );
                    }
                }
            }
        }
    }

    fn assert_periodic_shift_range_limits<const D: usize>() {
        // Quarter-unit simplices leave a margin inside a unit-period chart.
        let mut base_coords = vec![[0.0; D]; D + 1];
        for axis in 0..D {
            base_coords[axis + 1][axis] = 0.25;
        }
        let axis = D - 1;
        // These exact integer bounds straddle each end of the i32 range.
        let cases = [
            (2_147_483_647.0, Ok((i32::MIN, -2_147_483_646))),
            (2_147_483_648.0, Err((-2_147_483_649.0, -2_147_483_647.0))),
            (-2_147_483_646.0, Ok((2_147_483_645, i32::MAX))),
            (-2_147_483_647.0, Err((2_147_483_646.0, 2_147_483_648.0))),
        ];
        for (displacement, expected) in cases {
            let mut coords = base_coords.clone();
            coords.extend(base_coords.iter().map(|point| {
                let mut translated = *point;
                translated[axis] += displacement;
                translated
            }));
            let (tds, keys) = tds_from_vertices_and_simplices_with_keys(
                &coords,
                &[(0..=D).collect(), (D + 1..2 * (D + 1)).collect()],
            );
            let tri = tri_from_tds(tds);
            let realized = tri.collect_realized_simplices().unwrap();
            let first = realized
                .iter()
                .find(|simplex| simplex.key == keys[0])
                .unwrap();
            let second = realized
                .iter()
                .find(|simplex| simplex.key == keys[1])
                .unwrap();
            let result = periodic_shift_ranges(first, second, &ToroidalDomain::unit());

            match expected {
                Ok(bounds) => {
                    let ranges = result.expect("representable shift bounds must be accepted");
                    assert_eq!(ranges.len(), D);
                    assert_eq!(ranges[axis], bounds);
                    assert!(ranges[..axis].iter().all(|range| *range == (-1, 1)));
                }
                Err((expected_lower, expected_upper)) => {
                    let error = result.expect_err("out-of-range shifts must not truncate or clamp");
                    let TriangulationRealizationValidationError::PeriodicTranslateRangeOverflow {
                        first_simplex_key,
                        first_simplex_uuid,
                        second_simplex_key,
                        second_simplex_uuid,
                        detail,
                        axis: reported_axis,
                        lower_bound,
                        upper_bound,
                    } = error
                    else {
                        panic!("expected periodic range overflow, got {error:?}");
                    };
                    assert_eq!(reported_axis, axis);
                    assert_abs_diff_eq!(lower_bound, expected_lower, epsilon = 0.0);
                    assert_abs_diff_eq!(upper_bound, expected_upper, epsilon = 0.0);
                    assert_eq!(
                        (first_simplex_key, first_simplex_uuid),
                        (first.key, first.uuid)
                    );
                    assert_eq!(
                        (second_simplex_key, second_simplex_uuid),
                        (second.key, second.uuid)
                    );
                    assert_eq!(detail.first_simplex, first.detail());
                    assert_eq!(detail.second_simplex, second.detail());
                }
            }
        }
    }

    fn assert_translation_overflow_preserves_vertex_diagnostic<const D: usize>() {
        let axis = D - 1;
        for (extreme, step, expected_value) in [
            (f64::MAX, 1, InvalidCoordinateValue::PositiveInfinity),
            (-f64::MAX, -1, InvalidCoordinateValue::NegativeInfinity),
        ] {
            let mut coords = vec![[0.0; D]; D + 1];
            for coordinate_axis in 0..D {
                coords[coordinate_axis + 1][coordinate_axis] = 0.25;
            }
            coords[D][axis] = extreme;
            let tri = tri_from_tds(tds_from_vertices_and_simplices(
                &coords,
                &[(0..=D).collect()],
            ));
            let realized = tri.collect_realized_simplices().unwrap().pop().unwrap();
            let mut periods = [1.0; D];
            periods[axis] = f64::MAX;
            let domain = ToroidalDomain::try_new(periods).unwrap();
            let mut shift = [0; D];
            shift[axis] = step;

            // Earlier vertices translate to finite +/-MAX. Only the last vertex overflows.
            let error = translated_simplex(&realized, &domain, &shift)
                .expect_err("an unrepresentable translated coordinate must be rejected");
            let TriangulationRealizationValidationError::CoordinateValidation {
                simplex_key,
                simplex_uuid,
                vertex_key,
                vertex_uuid,
                source,
            } = error
            else {
                panic!("expected coordinate validation failure, got {error:?}");
            };
            assert_eq!((simplex_key, simplex_uuid), (realized.key, realized.uuid));
            assert_eq!(vertex_key, realized.vertex_keys[D]);
            assert_eq!(vertex_uuid, realized.vertex_uuids[D]);
            assert_eq!(
                source,
                CoordinateValidationError::InvalidCoordinate {
                    coordinate_index: axis,
                    coordinate_value: expected_value,
                    dimension: D,
                }
            );

            let retry = translated_simplex(&realized, &domain, &[0; D]).unwrap();
            assert_eq!(retry.realization.coordinates(), coords.as_slice());
            assert_eq!(retry.realization.labels(), realized.realization.labels());
        }
    }

    macro_rules! periodic_numeric_boundary_tests {
        ($($dim:literal),+ $(,)?) => {
            pastey::paste! {
                $(
                    #[test]
                    fn [<periodic_identity_paths_ $dim d>]() {
                        assert_periodic_identity_paths::<$dim>();
                    }

                    #[test]
                    fn [<explicit_torus_ignores_image_offsets_ $dim d>]() {
                        assert_explicit_torus_ignores_image_offsets::<$dim>();
                    }

                    #[test]
                    fn [<periodic_shift_ranges_enforce_i32_limits_ $dim d>]() {
                        assert_periodic_shift_range_limits::<$dim>();
                    }

                    #[test]
                    fn [<translation_overflow_preserves_vertex_diagnostic_ $dim d>]() {
                        assert_translation_overflow_preserves_vertex_diagnostic::<$dim>();
                    }
                )+
            }
        };
    }

    periodic_numeric_boundary_tests!(2, 3, 4, 5);

    #[test]
    fn point_for_identity_reports_missing_lifted_offset() {
        let coords = [[0.9, 0.1], [0.1, 0.1], [0.9, 0.3]];
        let (mut tds, simplex_keys) =
            tds_from_vertices_and_simplices_with_keys(&coords, &[vec![0, 1, 2]]);
        tds.simplex_mut(simplex_keys[0])
            .unwrap()
            .set_periodic_vertex_offsets(vec![[0, 0], [1, 0], [0, 0]])
            .unwrap();
        let tri = tri_from_tds_with_topology(
            tds,
            GlobalTopology::try_toroidal([1.0, 1.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap(),
        );
        let realized = tri
            .collect_realized_simplices()
            .expect("periodic simplex should realize")
            .pop()
            .expect("fixture should contain one simplex");
        let missing_identity = realized.realization.labels()[0].translated(&[2, -3]);

        assert_eq!(
            realized.point_for_identity(missing_identity).unwrap_err(),
            TriangulationRealizationValidationError::MissingVertexImage {
                simplex_key: realized.key,
                simplex_uuid: realized.uuid,
                vertex_key: missing_identity.key,
                offset: missing_identity.offset.to_vec(),
            }
        );
    }

    #[test]
    fn lower_layer_realization_errors_preserve_typed_sources() {
        let expected_tds_source = TdsError::InconsistentDataStructure {
            message: "invalid TDS".to_string(),
        };
        let tds_error = TriangulationRealizationValidationError::Tds {
            source: Box::new(expected_tds_source.clone()),
        };
        let tds_source =
            StdError::source(&tds_error).expect("TDS realization error should preserve its source");
        assert_eq!(
            tds_source.downcast_ref::<Box<TdsError>>().map(Box::as_ref),
            Some(&expected_tds_source),
        );

        let expected_triangulation_source =
            TriangulationValidationError::Disconnected { simplex_count: 2 };
        let triangulation_error = TriangulationRealizationValidationError::Triangulation {
            source: Box::new(expected_triangulation_source.clone()),
        };
        let triangulation_source = StdError::source(&triangulation_error)
            .expect("triangulation realization error should preserve its source");
        assert_eq!(
            triangulation_source
                .downcast_ref::<Box<TriangulationValidationError>>()
                .map(Box::as_ref),
            Some(&expected_triangulation_source),
        );
    }

    #[test]
    fn is_valid_realization_rejects_unsupported_spherical_topology() {
        let coords = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let tds = tds_from_vertices_and_simplices(&coords, &[vec![0, 1, 2]]);
        let tri = tri_from_tds_with_topology(tds, GlobalTopology::Spherical);

        let err = tri.is_valid_realization().unwrap_err();
        assert_matches!(
            err,
            TriangulationRealizationValidationError::UnsupportedTopology {
                topology: TopologyKind::Spherical,
                dimension: 2,
            }
        );
    }

    #[test]
    fn certified_geometry_t2_common_image_shift_preserves_orientation() {
        // The determinant of [0, 4, 1] is y/2 - x/4. The two choices
        // give opposite signs of magnitude 2^-53, even in image 32.
        let y = 0.125 + 2.0_f64.powi(-52);
        for shift in [0, 32] {
            for (x, inverted) in [(0.25, false), (0.25 + 2.0_f64.powi(-50), true)] {
                let (mut tds, _) =
                    Tds::periodic_grid_t2_with_displacement_for_test(Some((1, [x, y])));
                let keys: Vec<_> = tds.simplex_keys().collect();
                for key in keys {
                    let simplex = tds.simplex_mut(key).unwrap();
                    for offset in simplex.periodic_vertex_offsets.as_mut().unwrap() {
                        offset[0] += shift;
                    }
                }
                let topology = GlobalTopology::try_toroidal(
                    [1.0; 2],
                    ToroidalConstructionMode::PeriodicImagePoint,
                )
                .unwrap();
                let tri = tri_from_tds_with_topology(tds, topology);
                tri.is_valid_topology()
                    .expect("unchanged grid connectivity");
                let result = tri.validate_realization();
                let orientation = tri.validate_geometric_simplex_orientation();
                if inverted {
                    assert_matches!(
                        orientation,
                        Err(
                            TriangulationRealizationValidationError::NegativeSimplexOrientation { .. }
                        )
                    );
                    assert_matches!(
                        result,
                        Err(
                            TriangulationRealizationValidationError::NegativeSimplexOrientation {
                                dimension: 2,
                                ..
                            }
                        ),
                        "image {shift}"
                    );
                } else {
                    orientation.expect("mutation and validation must agree");
                    result.expect("positive grid must remain valid in every image");
                }
            }
        }
    }

    #[test]
    fn full_period_edge_accepts_exact_self_translates() {
        let topology = GlobalTopology::try_toroidal(
            [f64::MAX, 1.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        )
        .unwrap();
        let mut tds = Tds::<(), (), 2>::empty();
        let a = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.5]))
            .unwrap();
        tds.insert_simplex_with_mapping(
            Simplex::try_new_periodic([a, a, b], [[0, 0], [1, 0], [0, 0]]).unwrap(),
        )
        .unwrap();
        // The neighboring charts touch only at a. The far endpoint of
        // the positive translate lies at 2 * MAX, outside binary64.
        let tri = tri_from_tds_with_topology(tds, topology);
        tri.is_valid_realization().unwrap();
    }

    #[test]
    fn periodic_identifications_must_match_every_touching_translate() {
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let mut tds = Tds::<(), (), 2>::empty();
        let a = tds
            .insert_vertex_with_mapping(vertex![0.0, 0.0].unwrap())
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(vertex![1.0, 0.0].unwrap())
            .unwrap();
        // The diagonal identifies two images of a, but a horizontal
        // translate also brings a into contact with a distinct label b.
        let key = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_periodic([a, b, a], [[0, 0], [0, 0], [1, 1]]).unwrap(),
            )
            .unwrap();
        let tri = tri_from_tds_with_topology(tds.clone(), topology);
        assert_matches!(
            tri.is_valid_realization(),
            Err(TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace {
                first_simplex_key, second_simplex_key, ..
            }) if first_simplex_key == key && second_simplex_key == key
        );
        tds.simplex_mut(key)
            .unwrap()
            .set_periodic_vertex_offsets(vec![[0, 0], [0, 0], [1, 2]])
            .unwrap();
        let tri = tri_from_tds_with_topology(tds, topology);
        assert_matches!(
            tri.is_valid_realization(),
            Err(
                TriangulationRealizationValidationError::PeriodicSimplexSpansDomain { axis: 1, .. }
            )
        );
    }

    #[test]
    fn is_valid_realization_rejects_periodic_simplex_spanning_domain() {
        let coords = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.25]];
        let tds = tds_from_vertices_and_simplices(&coords, &[vec![0, 1, 2]]);
        let tri = tri_from_tds_with_topology(
            tds,
            GlobalTopology::try_toroidal([1.0, 1.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap(),
        );

        let err = tri.is_valid_realization().unwrap_err();
        let (span, period) = match err {
            TriangulationRealizationValidationError::PeriodicSimplexSpansDomain {
                axis: 0,
                span,
                period,
                ..
            } => (span, period),
            other => panic!("expected periodic simplex span violation, got {other:?}"),
        };
        assert_abs_diff_eq!(span, 1.0, epsilon = f64::EPSILON);
        assert_abs_diff_eq!(period, 1.0, epsilon = f64::EPSILON);
    }

    #[test]
    fn realization_report_skips_pairs_with_invalid_periodic_charts() {
        // The second simplex lies inside the first. The first spans a whole
        // period, so its chart violation must preclude pairwise diagnostics.
        let coords = [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.25],
            [0.125, 0.0625],
            [0.25, 0.0625],
            [0.125, 0.1875],
        ];
        let (tds, keys) =
            tds_from_vertices_and_simplices_with_keys(&coords, &[vec![0, 1, 2], vec![3, 4, 5]]);
        let tri = tri_from_tds_with_topology(
            tds,
            GlobalTopology::try_toroidal([1.0, 1.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap(),
        );

        let report = tri.realization_report().unwrap();
        assert_eq!(report.checked_simplices, 2);
        assert_eq!(report.checked_simplex_pairs, 0);
        assert_eq!(report.violations.len(), 1);
        let TriangulationRealizationValidationError::PeriodicSimplexSpansDomain {
            simplex_key,
            detail,
            axis,
            span,
            period,
            ..
        } = &report.violations[0]
        else {
            panic!(
                "expected periodic chart violation, got {:?}",
                report.violations
            );
        };
        assert_eq!(*simplex_key, keys[0]);
        assert_eq!(detail.key, keys[0]);
        assert_eq!(*axis, 0);
        assert_abs_diff_eq!(*span, 1.0, epsilon = f64::EPSILON);
        assert_abs_diff_eq!(*period, 1.0, epsilon = f64::EPSILON);
    }

    #[test]
    fn is_valid_realization_rejects_periodic_translate_overlap() {
        let coords = [
            [0.0, 0.0],
            [0.2, 0.0],
            [0.0, 0.8],
            [0.95, 0.1],
            [0.15, 0.1],
            [0.95, 0.3],
        ];
        let (mut tds, simplex_keys) =
            tds_from_vertices_and_simplices_with_keys(&coords, &[vec![0, 1, 2], vec![3, 4, 5]]);
        tds.simplex_mut(simplex_keys[1])
            .unwrap()
            .set_periodic_vertex_offsets(vec![[0, 0], [1, 0], [0, 0]])
            .unwrap();
        let tri = tri_from_tds_with_topology(
            tds,
            GlobalTopology::try_toroidal([1.0, 1.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap(),
        );

        let err = tri.is_valid_realization().unwrap_err();
        assert_matches!(
            err,
            TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace { .. }
        );
    }

    #[test]
    fn realization_error_kind_covers_wrapped_and_topology_variants() {
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::IntersectionSolverFailed {
                source: CoordinateConversionError::UnsupportedMatrixDimension {
                    requested: 11,
                    max: 10,
                },
            },
            TriangulationRealizationValidationErrorKind::IntersectionSolverFailed,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::IntersectionBudgetExceeded { limit: 50_000 },
            TriangulationRealizationValidationErrorKind::IntersectionBudgetExceeded,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::Tds {
                source: Box::new(TdsError::InconsistentDataStructure {
                    message: "synthetic TDS failure".to_string(),
                }),
            },
            TriangulationRealizationValidationErrorKind::Tds,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::Triangulation {
                source: Box::new(TriangulationValidationError::Disconnected { simplex_count: 2 }),
            },
            TriangulationRealizationValidationErrorKind::Triangulation,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::UnsupportedTopology {
                topology: TopologyKind::Spherical,
                dimension: 2,
            },
            TriangulationRealizationValidationErrorKind::UnsupportedTopology,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::TopologyLifting {
                simplex_key: SimplexKey::default(),
                simplex_uuid: Uuid::nil(),
                vertex_key: VertexKey::default(),
                vertex_uuid: Uuid::nil(),
                source: GlobalTopologyModelError::NonFiniteCoordinate {
                    axis: 0,
                    value: f64::NAN,
                },
            },
            TriangulationRealizationValidationErrorKind::TopologyLifting,
        );
    }

    #[test]
    fn realization_error_kind_covers_simplex_geometry_variants() {
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::DuplicateSimplexRealizationLabel {
                simplex_key: SimplexKey::default(),
                simplex_uuid: Uuid::nil(),
                detail: Box::new(realization_detail()),
                vertex_key: VertexKey::default(),
                vertex_uuid: Uuid::nil(),
                first_index: 0,
                duplicate_index: 2,
            },
            TriangulationRealizationValidationErrorKind::DuplicateSimplexRealizationLabel,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::DegenerateSimplex {
                simplex_key: SimplexKey::default(),
                simplex_uuid: Uuid::nil(),
                detail: Box::new(realization_detail()),
                dimension: 2,
            },
            TriangulationRealizationValidationErrorKind::DegenerateSimplex,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::NegativeSimplexOrientation {
                simplex_key: SimplexKey::default(),
                simplex_uuid: Uuid::nil(),
                detail: Box::new(realization_detail()),
                dimension: 2,
            },
            TriangulationRealizationValidationErrorKind::NegativeSimplexOrientation,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::CoordinateValidation {
                simplex_key: SimplexKey::default(),
                simplex_uuid: Uuid::nil(),
                vertex_key: VertexKey::default(),
                vertex_uuid: Uuid::nil(),
                source: CoordinateValidationError::InvalidCoordinate {
                    coordinate_index: 0,
                    coordinate_value: InvalidCoordinateValue::Nan,
                    dimension: 2,
                },
            },
            TriangulationRealizationValidationErrorKind::CoordinateValidation,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::PredicateFailed {
                simplex_key: SimplexKey::default(),
                simplex_uuid: Uuid::nil(),
                detail: Box::new(realization_detail()),
                source: CoordinateConversionError::NonFiniteValue {
                    coordinate_index: 0,
                    coordinate_value: InvalidCoordinateValue::Nan,
                },
            },
            TriangulationRealizationValidationErrorKind::PredicateFailed,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::SingularBarycentricBasis {
                simplex_key: SimplexKey::default(),
                simplex_uuid: Uuid::nil(),
                detail: Box::new(realization_detail()),
                dimension: 2,
            },
            TriangulationRealizationValidationErrorKind::SingularBarycentricBasis,
        );
    }

    #[test]
    fn realization_error_kind_covers_intersection_periodic_and_layer_variants() {
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::SimplexIntersectionOutsideSharedFace {
                first_simplex_key: SimplexKey::default(),
                first_simplex_uuid: Uuid::nil(),
                second_simplex_key: SimplexKey::default(),
                second_simplex_uuid: Uuid::nil(),
                detail: Box::new(realization_intersection_detail()),
            },
            TriangulationRealizationValidationErrorKind::SimplexIntersectionOutsideSharedFace,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::PeriodicSimplexSpansDomain {
                simplex_key: SimplexKey::default(),
                simplex_uuid: Uuid::nil(),
                detail: Box::new(realization_detail()),
                axis: 0,
                span: 1.0,
                period: 1.0,
            },
            TriangulationRealizationValidationErrorKind::PeriodicSimplexSpansDomain,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::PeriodicTranslateRangeOverflow {
                first_simplex_key: SimplexKey::default(),
                first_simplex_uuid: Uuid::nil(),
                second_simplex_key: SimplexKey::default(),
                second_simplex_uuid: Uuid::nil(),
                detail: Box::new(realization_pair_detail()),
                axis: 0,
                lower_bound: f64::from(i32::MIN) - 1.0,
                upper_bound: 0.0,
            },
            TriangulationRealizationValidationErrorKind::PeriodicTranslateRangeOverflow,
        );
        assert_realization_error_kind(
            &TriangulationRealizationValidationError::UnexpectedValidationLayer {
                kind: InvariantKind::DelaunayProperty,
                source: Box::new(InvariantError::Delaunay {
                    source: DelaunayTriangulationValidationError::VerificationFailed {
                        source: Box::new(DelaunayVerificationError::from(
                            DelaunayValidationError::TriangulationState {
                                source: TdsError::InconsistentDataStructure {
                                    message: "synthetic higher-layer failure".to_string(),
                                },
                            },
                        )),
                    },
                }),
            },
            TriangulationRealizationValidationErrorKind::UnexpectedValidationLayer,
        );
    }
}
