//! Batch construction options, errors, statistics, and policy helpers.
//!
//! This module contains the configuration surface used by
//! [`DelaunayTriangulationBuilder`]
//! and its batch-construction terminals.
//! Use it when you need deterministic insertion ordering, duplicate handling,
//! initial-simplex selection, retry behavior, or construction telemetry without
//! importing flip editing or validation-only APIs.
//!
//! Most examples should import these items through
//! [`crate::prelude::construction`], which
//! bundles the builder, construction options, construction errors, and
//! [`crate::prelude::Vertex`].
//!
//! # Examples
//!
//! ```rust
//! use delaunay::prelude::construction::{
//!     ConstructionOptions, DelaunayResult, DelaunayTriangulationBuilder,
//!     InitialSimplexStrategy, InsertionOrderStrategy,
//! };
//!
//! # fn main() -> DelaunayResult<()> {
//! let vertices = vec![
//!     delaunay::vertex![0.0, 0.0]?,
//!     delaunay::vertex![1.0, 0.0]?,
//!     delaunay::vertex![0.0, 1.0]?,
//! ];
//!
//! let options = ConstructionOptions::default()
//!     .with_insertion_order(InsertionOrderStrategy::Input)
//!     .with_initial_simplex_strategy(InitialSimplexStrategy::First);
//!
//! let dt = DelaunayTriangulationBuilder::new(&vertices)
//!     .construction_options(options)
//!     .build()?;
//!
//! assert_eq!(dt.number_of_vertices(), 3);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

use core::{array::from_fn, cmp::Ordering, fmt};
use std::{
    env,
    hash::{Hash, Hasher},
    num::NonZeroUsize,
    time::{Duration, Instant},
};

use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use thiserror::Error;
use uuid::Uuid;

use crate::builder::{DelaunayTriangulationBuilder, ExplicitConstructionError};
use crate::core::adjacency::TopologyIndexBuildError;
use crate::core::algorithms::flips::{
    DelaunayRepairError, DelaunayRepairStats, FlipError, LocalRepairPhaseTiming,
    repair_delaunay_local_single_pass, repair_delaunay_local_single_pass_timed,
    repair_delaunay_with_flips_k2_k3,
};
use crate::core::algorithms::insertion::{
    CavityFillingError, DelaunayRepairFailureContext, HullExtensionReason, InsertionError,
    InsertionTopologyValidationContext, NeighborWiringError, SpatialIndexConstructionFailure,
    TdsConstructionFailure,
};
use crate::core::algorithms::locate::{ConflictError, LocateError};
use crate::core::collections::spatial_hash_grid::HashGridIndex;
use crate::core::collections::{
    FastHashSet, FastHasher, MAX_PRACTICAL_DIMENSION_SIZE, SecureHashSet, SimplexKeyBuffer,
    SmallBuffer,
};
use crate::core::edge::EdgeKeyError;
use crate::core::facet::FacetError;
use crate::core::operations::{
    DelaunayInsertionState, InsertionOutcome, InsertionResult, InsertionStatistics,
    InsertionTelemetryMode, RepairDecision, TopologicalOperation,
};
use crate::core::simplex::SimplexValidationError;
use crate::core::tds::{SimplexKey, Tds, TdsConstructionError, TdsError, TdsMutationError};
use crate::core::traits::data_type::DataType;
use crate::core::util::{
    DeduplicationError, HilbertBitDepth, coords_equal_exact, coords_within_epsilon,
    hilbert_quantize_batch_in_range, stable_hash_u64_slice,
};
use crate::core::vertex::Vertex;
use crate::delaunay_model::{DelaunayTriangulation, EuclideanDelaunayReportDomain};
use crate::delaunay_property_validation::DelaunayValidationError;
use crate::deletion::DeleteVertexError;
use crate::diagnostics::{BatchLocalRepairTrigger, ConstructionTelemetry, LocalRepairSample};
use crate::draft::DelaunayTriangulationDraft;
use crate::geometry::coordinate_range::CoordinateRange;
use crate::geometry::kernel::{AdaptiveKernel, ExactPredicates};
use crate::geometry::matrix::LaVector;
use crate::geometry::point::Point;
use crate::geometry::traits::coordinate::{
    CoordinateConversionError, CoordinateValidationError, CoordinateValues,
};
use crate::geometry::util::{
    RandomPointGenerationError, RandomTriangulationBuilderError, safe_usize_to_scalar,
    simplex_volume,
};
use crate::incremental_builder::DelaunayIncrementalBuilderError;
use crate::io::visualization::{VisualizationDataValidationError, VisualizationExportError};
use crate::query::{QueryError, SimplexBarycenterError, SimplexDataFillError};
use crate::refinement::RefinementError;
use crate::repair::DelaunayRepairPolicy;
use crate::topology::manifold::ManifoldError;
use crate::topology::traits::{
    GlobalTopologyModelError, TopologyKind, ToroidalConstructionMode, ToroidalDomainError,
};
use crate::triangulation::Triangulation;
use crate::triangulation::builder::{TriangulationBuilder, TriangulationBuilderError};
pub use crate::triangulation::construction::PeriodicQuotientFacetKeyDerivationFailure;
use crate::triangulation::construction::{
    FinalDelaunayValidationContext, FinalTopologyValidationContext, TriangulationConstructionError,
};
use crate::triangulation::insertion::record_duplicate_detection_metrics;
use crate::triangulation::locality::{
    accumulate_live_simplex_seeds, clear_simplex_seed_set, retain_live_simplex_seeds,
};
use crate::triangulation::realization::TriangulationRealizationValidationError;
use crate::triangulation::validation::{
    TopologyConstructionProvenance, TopologyGuarantee, TriangulationValidationError,
    ValidationConfigurationError, ValidationPolicy,
};
use crate::validation::{
    DelaunayLevelFiveCertificate, DelaunayTriangulationValidationError, DelaunayVerificationError,
    certify_level_five_for_refinement,
};
use crate::validation_report::InvariantError;

/// Number of deterministic shuffled reconstruction attempts used by the
/// default construction retry policy.
const DELAUNAY_SHUFFLE_ATTEMPTS: usize = 6;

const DELAUNAY_SHUFFLE_SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

fn batch_repair_trace_enabled() -> bool {
    env::var_os("DELAUNAY_BATCH_REPAIR_TRACE").is_some()
}

/// Common errors for user-facing Delaunay triangulation workflows.
///
/// This convenience error covers the fallible path most examples use:
/// converting caller coordinates into vertices, constructing a
/// [`DelaunayTriangulation`], computing simplex barycenters for local editing,
/// editing it through the Delaunay insertion/deletion API or explicit
/// flip/Pachner APIs, updating auxiliary vertex/simplex data through checked
/// keys, running owner-bound query views, point-location and conflict-region
/// queries, topology-index and edge-key views, Level 3 PL-manifold checks,
/// cumulative invariant-validation roll-ups, validating its Delaunay
/// invariants, exporting mesh data, and validating the export schema. More
/// specialized workflows such as convex hull extraction, repair, and
/// delaunayize continue to expose their narrower error types directly.
/// Each variant keeps the concrete typed source error behind a box so the
/// umbrella result stays small without erasing matchable failure details.
///
/// # Examples
///
/// Use [`DelaunayResult`] for examples, binaries, and quick workflows whose
/// fallible operations stay inside coordinate conversion, Delaunay or generic
/// triangulation construction, random-triangulation builder setup, checked
/// auxiliary-data mutation, owner-bound query views, point-location and
/// conflict-region queries, topology-index and edge-key views, low-level
/// TDS/facet/simplex helpers, simplex barycenter queries, post-construction
/// simplex-data filling, insertion/deletion, explicit flip editing, Level 3
/// PL-manifold checks, cumulative invariant-validation roll-ups, validation,
/// mesh export, and export-schema validation:
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
/// };
///
/// fn main() -> DelaunayResult<()> {
///     let vertices = vec![
///         vertex![0.0, 0.0]?,
///         vertex![1.0, 0.0]?,
///         vertex![0.0, 1.0]?,
///     ];
///
///     let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///     dt.insert_vertex(vertex![0.25, 0.25]?)?;
///     dt.validate()?;
///
///     Ok(())
/// }
/// ```
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum DelaunayError {
    /// Delaunay triangulation construction failed.
    #[error("{source}")]
    Construction {
        /// Underlying construction failure.
        #[source]
        source: Box<DelaunayTriangulationConstructionError>,
    },

    /// Generic triangulation construction failed.
    #[error("{source}")]
    TriangulationConstruction {
        /// Underlying generic triangulation construction failure.
        #[source]
        source: Box<TriangulationConstructionError>,
    },

    /// Coordinate conversion or validation failed before construction.
    #[error("{source}")]
    CoordinateConversion {
        /// Underlying coordinate conversion failure.
        #[source]
        source: Box<CoordinateConversionError>,
    },

    /// Incremental Delaunay insertion failed.
    #[error("{source}")]
    Insertion {
        /// Underlying insertion failure.
        #[source]
        source: Box<InsertionError>,
    },

    /// Incremental Delaunay construction failed.
    #[error("{source}")]
    IncrementalConstruction {
        /// Underlying incremental builder mutation or publication failure.
        #[source]
        source: Box<DelaunayIncrementalBuilderError>,
    },

    /// Delaunay vertex deletion failed.
    #[error("{source}")]
    DeleteVertex {
        /// Underlying vertex-deletion failure.
        #[source]
        source: Box<DeleteVertexError>,
    },

    /// Explicit bistellar flip or Pachner move dispatch failed.
    #[error("{source}")]
    Flip {
        /// Underlying flip failure.
        #[source]
        source: Box<FlipError>,
    },

    /// User-data mutation through a checked TDS key failed.
    #[error("{source}")]
    TdsMutation {
        /// Underlying TDS mutation failure.
        #[source]
        source: Box<TdsMutationError>,
    },

    /// TDS construction failed.
    #[error("{source}")]
    TdsConstruction {
        /// Underlying TDS construction failure.
        #[source]
        source: Box<TdsConstructionError>,
    },

    /// TDS validation or lookup failed.
    #[error("{source}")]
    Tds {
        /// Underlying TDS failure.
        #[source]
        source: Box<TdsError>,
    },

    /// Facet query or view construction failed.
    #[error("{source}")]
    Facet {
        /// Underlying facet failure.
        #[source]
        source: Box<FacetError>,
    },

    /// Simplex validation failed.
    #[error("{source}")]
    SimplexValidation {
        /// Underlying simplex validation failure.
        #[source]
        source: Box<SimplexValidationError>,
    },

    /// Read-only triangulation query failed.
    #[error("{source}")]
    Query {
        /// Underlying query failure.
        #[source]
        source: Box<QueryError>,
    },

    /// Point-location query failed.
    #[error("{source}")]
    Locate {
        /// Underlying point-location failure.
        #[source]
        source: Box<LocateError>,
    },

    /// Conflict-region query failed.
    #[error("{source}")]
    Conflict {
        /// Underlying conflict-region failure.
        #[source]
        source: Box<ConflictError>,
    },

    /// Topology index or borrowed topology view construction failed.
    #[error("{source}")]
    TopologyIndex {
        /// Underlying topology-index construction failure.
        #[source]
        source: Box<TopologyIndexBuildError>,
    },

    /// Edge-key parsing or edge-view construction failed.
    #[error("{source}")]
    EdgeKey {
        /// Underlying edge-key failure.
        #[source]
        source: Box<EdgeKeyError>,
    },

    /// PL-manifold topology validation failed.
    #[error("{source}")]
    Manifold {
        /// Underlying PL-manifold validation failure.
        #[source]
        source: Box<ManifoldError>,
    },

    /// Cumulative invariant validation failed.
    #[error("{source}")]
    Invariant {
        /// Underlying invariant roll-up failure.
        #[source]
        source: Box<InvariantError>,
    },

    /// Post-construction simplex payload filling failed.
    #[error("{source}")]
    SimplexDataFill {
        /// Underlying simplex-data fill failure.
        #[source]
        source: Box<SimplexDataFillError>,
    },

    /// Simplex barycenter computation failed.
    #[error("{source}")]
    SimplexBarycenter {
        /// Underlying simplex barycenter failure.
        #[source]
        source: Box<SimplexBarycenterError>,
    },

    /// Validation policy configuration failed.
    #[error("{source}")]
    ValidationConfiguration {
        /// Underlying validation configuration failure.
        #[source]
        source: Box<ValidationConfigurationError>,
    },

    /// Delaunay triangulation validation failed.
    #[error("{source}")]
    Validation {
        /// Underlying validation failure.
        #[source]
        source: Box<DelaunayTriangulationValidationError>,
    },

    /// Local Delaunay-property validation failed.
    #[error("{source}")]
    DelaunayPropertyValidation {
        /// Underlying local Delaunay-property validation failure.
        #[source]
        source: Box<DelaunayValidationError>,
    },

    /// Visualization or mesh export failed.
    #[error("{source}")]
    VisualizationExport {
        /// Underlying visualization export failure.
        #[source]
        source: Box<VisualizationExportError>,
    },

    /// Visualization or mesh export schema validation failed.
    #[error("{source}")]
    VisualizationDataValidation {
        /// Underlying visualization data validation failure.
        #[source]
        source: Box<VisualizationDataValidationError>,
    },

    /// Toroidal-domain setup failed.
    #[error("{source}")]
    ToroidalDomain {
        /// Underlying toroidal-domain validation failure.
        #[source]
        source: Box<ToroidalDomainError>,
    },
}

impl From<DelaunayTriangulationConstructionError> for DelaunayError {
    fn from(source: DelaunayTriangulationConstructionError) -> Self {
        Self::Construction {
            source: Box::new(source),
        }
    }
}

impl From<TriangulationConstructionError> for DelaunayError {
    fn from(source: TriangulationConstructionError) -> Self {
        Self::TriangulationConstruction {
            source: Box::new(source),
        }
    }
}

impl From<RandomTriangulationBuilderError> for DelaunayError {
    fn from(source: RandomTriangulationBuilderError) -> Self {
        DelaunayTriangulationConstructionError::from(source).into()
    }
}

impl From<CoordinateConversionError> for DelaunayError {
    fn from(source: CoordinateConversionError) -> Self {
        Self::CoordinateConversion {
            source: Box::new(source),
        }
    }
}

impl From<InsertionError> for DelaunayError {
    fn from(source: InsertionError) -> Self {
        Self::Insertion {
            source: Box::new(source),
        }
    }
}

impl From<DelaunayIncrementalBuilderError> for DelaunayError {
    fn from(source: DelaunayIncrementalBuilderError) -> Self {
        Self::IncrementalConstruction {
            source: Box::new(source),
        }
    }
}

impl From<DeleteVertexError> for DelaunayError {
    fn from(source: DeleteVertexError) -> Self {
        Self::DeleteVertex {
            source: Box::new(source),
        }
    }
}

impl From<FlipError> for DelaunayError {
    fn from(source: FlipError) -> Self {
        Self::Flip {
            source: Box::new(source),
        }
    }
}

impl From<TdsMutationError> for DelaunayError {
    fn from(source: TdsMutationError) -> Self {
        Self::TdsMutation {
            source: Box::new(source),
        }
    }
}

impl From<TdsConstructionError> for DelaunayError {
    fn from(source: TdsConstructionError) -> Self {
        Self::TdsConstruction {
            source: Box::new(source),
        }
    }
}

impl From<TdsError> for DelaunayError {
    fn from(source: TdsError) -> Self {
        Self::Tds {
            source: Box::new(source),
        }
    }
}

impl From<FacetError> for DelaunayError {
    fn from(source: FacetError) -> Self {
        Self::Facet {
            source: Box::new(source),
        }
    }
}

impl From<SimplexValidationError> for DelaunayError {
    fn from(source: SimplexValidationError) -> Self {
        Self::SimplexValidation {
            source: Box::new(source),
        }
    }
}

impl From<QueryError> for DelaunayError {
    fn from(source: QueryError) -> Self {
        Self::Query {
            source: Box::new(source),
        }
    }
}

impl From<LocateError> for DelaunayError {
    fn from(source: LocateError) -> Self {
        Self::Locate {
            source: Box::new(source),
        }
    }
}

impl From<ConflictError> for DelaunayError {
    fn from(source: ConflictError) -> Self {
        Self::Conflict {
            source: Box::new(source),
        }
    }
}

impl From<TopologyIndexBuildError> for DelaunayError {
    fn from(source: TopologyIndexBuildError) -> Self {
        Self::TopologyIndex {
            source: Box::new(source),
        }
    }
}

impl From<EdgeKeyError> for DelaunayError {
    fn from(source: EdgeKeyError) -> Self {
        Self::EdgeKey {
            source: Box::new(source),
        }
    }
}

impl From<ManifoldError> for DelaunayError {
    fn from(source: ManifoldError) -> Self {
        Self::Manifold {
            source: Box::new(source),
        }
    }
}

impl From<InvariantError> for DelaunayError {
    fn from(source: InvariantError) -> Self {
        Self::Invariant {
            source: Box::new(source),
        }
    }
}

impl From<SimplexDataFillError> for DelaunayError {
    fn from(source: SimplexDataFillError) -> Self {
        Self::SimplexDataFill {
            source: Box::new(source),
        }
    }
}

impl From<SimplexBarycenterError> for DelaunayError {
    fn from(source: SimplexBarycenterError) -> Self {
        Self::SimplexBarycenter {
            source: Box::new(source),
        }
    }
}

impl From<ValidationConfigurationError> for DelaunayError {
    fn from(source: ValidationConfigurationError) -> Self {
        Self::ValidationConfiguration {
            source: Box::new(source),
        }
    }
}

impl From<DelaunayTriangulationValidationError> for DelaunayError {
    fn from(source: DelaunayTriangulationValidationError) -> Self {
        Self::Validation {
            source: Box::new(source),
        }
    }
}

impl From<DelaunayValidationError> for DelaunayError {
    fn from(source: DelaunayValidationError) -> Self {
        Self::DelaunayPropertyValidation {
            source: Box::new(source),
        }
    }
}

impl From<VisualizationExportError> for DelaunayError {
    fn from(source: VisualizationExportError) -> Self {
        Self::VisualizationExport {
            source: Box::new(source),
        }
    }
}

impl From<VisualizationDataValidationError> for DelaunayError {
    fn from(source: VisualizationDataValidationError) -> Self {
        Self::VisualizationDataValidation {
            source: Box::new(source),
        }
    }
}

impl From<ToroidalDomainError> for DelaunayError {
    fn from(source: ToroidalDomainError) -> Self {
        Self::ToroidalDomain {
            source: Box::new(source),
        }
    }
}

/// Result alias for common user-facing Delaunay triangulation workflows.
///
/// This is equivalent to `Result<T, DelaunayError>` with [`DelaunayError`] as
/// the error type, and is intended for caller-facing examples and applications
/// that use standard construction, generic triangulation construction,
/// random-triangulation builder setup, checked auxiliary-data mutation,
/// owner-bound query views, point-location and conflict-region queries,
/// topology-index and edge-key views, low-level TDS/facet/simplex helpers,
/// simplex barycenter queries, post-construction simplex-data filling,
/// insertion/deletion, explicit flip editing, Level 3 PL-manifold checks,
/// cumulative invariant-validation roll-ups, validation, mesh export, and
/// export-schema validation APIs.
pub type DelaunayResult<T> = Result<T, DelaunayError>;

/// Errors that can occur during Delaunay triangulation construction.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum DelaunayTriangulationConstructionError {
    /// A Delaunay-returning terminal was configured to skip Level 5 proof.
    #[error(
        "Delaunay construction cannot disable final Level 5 certification; use build_triangulation instead"
    )]
    Level5CertificationDisabled,

    /// The requested topology guarantee and validation cadence are incompatible.
    #[error(transparent)]
    ValidationConfiguration {
        /// Typed validation-policy configuration failure.
        #[from]
        source: ValidationConfigurationError,
    },

    /// Lower-layer construction failure summarized for Delaunay construction.
    #[error(transparent)]
    Triangulation {
        /// Typed lower-layer construction failure.
        source: DelaunayConstructionFailure,
    },

    /// Input validation error from explicit combinatorial construction.
    #[error(transparent)]
    ExplicitConstruction {
        /// Typed explicit-construction source error.
        #[from]
        source: ExplicitConstructionError,
    },
}

impl From<TriangulationConstructionError> for DelaunayTriangulationConstructionError {
    fn from(source: TriangulationConstructionError) -> Self {
        Self::Triangulation {
            source: source.into(),
        }
    }
}

/// Construction phase that invoked flip-based Delaunay repair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DelaunayConstructionRepairPhase {
    /// Local repair during the bulk insertion loop.
    BatchLocal {
        /// Zero-based input index whose insertion triggered the repair.
        index: usize,
    },
    /// Seeded or fallback repair during construction finalization.
    Completion,
}

impl fmt::Display for DelaunayConstructionRepairPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BatchLocal { index } => write!(f, "batch local repair at input index {index}"),
            Self::Completion => f.write_str("completion repair"),
        }
    }
}

/// Last retryable failure observed before shuffled construction exhausted attempts.
///
/// This is the typed source for
/// [`DelaunayConstructionFailure::ShuffledRetryExhausted`]. It preserves whether
/// the final retry failed while constructing topology or while validating the
/// Delaunay property of a constructed batch workspace.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayConstructionFailure, DelaunayConstructionRetryFailure,
///     DelaunayTriangulationConstructionError,
/// };
///
/// let source = DelaunayConstructionRetryFailure::Construction {
///     source: Box::new(DelaunayTriangulationConstructionError::Triangulation {
///         source: DelaunayConstructionFailure::GeometricDegeneracy {
///             message: String::from("collinear input"),
///         },
///     }),
/// };
///
/// std::assert_matches!(
///     source,
///     DelaunayConstructionRetryFailure::Construction { .. }
/// );
/// ```
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum DelaunayConstructionRetryFailure {
    /// A retryable construction error occurred.
    #[error("construction failed: {source}")]
    Construction {
        /// Last retryable construction error.
        #[source]
        source: Box<DelaunayTriangulationConstructionError>,
    },

    /// Construction produced a triangulation that failed Level 5 certification.
    #[error("Delaunay property violated after construction: {source}")]
    DelaunayValidation {
        /// Final Level 5 certification failure.
        #[source]
        source: Box<DelaunayTriangulationValidationError>,
    },
}

/// Pattern-matchable summary of a lower-layer construction failure.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum DelaunayConstructionFailure {
    /// The dimension's required simplex arity cannot be represented by `usize`.
    #[error("dimension {dimension} requires an unrepresentable simplex point count")]
    UnrepresentableDimension {
        /// Spatial dimension whose minimum point count overflows.
        dimension: usize,
    },

    /// Lower-layer TDS construction failed.
    #[error("TDS construction failed: {reason}")]
    Tds {
        /// Structured TDS construction failure.
        #[source]
        reason: TdsConstructionFailure,
    },

    /// Failed to create the initial simplex during construction.
    #[error("failed to create initial simplex during construction: {source}")]
    FailedToCreateSimplex {
        /// Underlying simplex validation error.
        #[source]
        source: SimplexValidationError,
    },

    /// Initial-simplex orientation canonicalization lacked enough stored vertex keys.
    #[error(
        "cannot canonicalize orientation for {dimension}D initial simplex with {vertex_key_count} vertex key(s); at least {minimum_vertex_key_count} are required"
    )]
    InitialSimplexOrientationBookkeeping {
        /// Dimension of the initial simplex.
        dimension: usize,
        /// Number of stored initial-simplex vertex keys.
        vertex_key_count: usize,
        /// Minimum number of keys needed to swap an orientation pair.
        minimum_vertex_key_count: usize,
    },

    /// Failed to create a simplex while reconstructing a periodic quotient.
    #[error("failed to create periodic quotient simplex during construction: {source}")]
    PeriodicQuotientSimplexCreation {
        /// Underlying simplex validation error.
        #[source]
        source: SimplexValidationError,
    },

    /// Periodic quotient facet-key derivation failed.
    #[error("periodic quotient facet-key derivation failed for facet {facet_index}: {reason}")]
    PeriodicQuotientFacetKeyDerivation {
        /// Requested facet index.
        facet_index: usize,
        /// Structured derivation failure.
        #[source]
        reason: PeriodicQuotientFacetKeyDerivationFailure,
    },

    /// Cavity filling failed during insertion.
    #[error("cavity filling failed during insertion: {source}")]
    InsertionCavityFilling {
        /// Structured cavity-filling failure.
        #[source]
        source: CavityFillingError,
    },

    /// Neighbor wiring failed during insertion.
    #[error("neighbor wiring failed during insertion: {source}")]
    InsertionNeighborWiring {
        /// Structured neighbor-wiring failure.
        #[source]
        source: NeighborWiringError,
    },

    /// Flip-based Delaunay repair failed during insertion.
    #[error("Delaunay repair failed during insertion ({context}): {source}")]
    InsertionDelaunayRepair {
        /// Operational context describing the repair path that failed.
        context: DelaunayRepairFailureContext,
        /// Underlying typed repair failure.
        #[source]
        source: Box<DelaunayRepairError>,
    },

    /// Perturbation retry generated coordinates that violate point invariants.
    #[error("perturbation retry produced invalid coordinates during insertion: {source}")]
    InsertionPerturbedCoordinateInvalid {
        /// Underlying coordinate validation failure.
        #[source]
        source: CoordinateValidationError,
    },

    /// Post-construction orientation canonicalization failed due to input geometry.
    #[error("geometric orientation canonicalization failed after construction: {source}")]
    OrientationCanonicalizationGeometric {
        /// Typed insertion-layer source that failed during orientation canonicalization.
        #[source]
        source: Box<InsertionError>,
    },

    /// Post-construction orientation canonicalization failed due to an internal invariant.
    #[error("internal orientation canonicalization failed after construction: {source}")]
    OrientationCanonicalizationInternal {
        /// Typed insertion-layer source that failed during orientation canonicalization.
        #[source]
        source: Box<InsertionError>,
    },

    /// Insufficient vertices were provided.
    #[error("insufficient vertices for {dimension}D triangulation: {source}")]
    InsufficientVertices {
        /// Attempted dimension.
        dimension: usize,
        /// Underlying simplex validation error.
        #[source]
        source: SimplexValidationError,
    },

    /// Too many vertices were supplied for one initial D-simplex.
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

    /// The exact initial-simplex orientation predicate failed.
    #[error("initial-simplex orientation predicate failed: {source}")]
    InitialSimplexOrientationPredicate {
        /// Typed predicate-boundary conversion failure.
        #[source]
        source: CoordinateConversionError,
    },

    /// Random point generation failed before construction could begin.
    #[error("random point generation failed: {source}")]
    RandomPointGeneration {
        /// Structured random point generation failure.
        #[source]
        source: RandomPointGenerationError,
    },

    /// Geometric degeneracy prevented construction.
    #[error("geometric degeneracy encountered during construction: {message}")]
    GeometricDegeneracy {
        /// Degeneracy detail.
        message: String,
    },

    /// Topology model configuration was invalid before construction.
    #[error("topology model configuration failed during construction: {source}")]
    TopologyModelConfiguration {
        /// Underlying topology model configuration error.
        #[source]
        source: GlobalTopologyModelError,
    },

    /// Euclidean construction was combined with non-Euclidean topology metadata.
    #[error(
        "Euclidean construction produces a triangulation with boundary; requested {topology:?} topology metadata is unsupported"
    )]
    EuclideanUnsupportedGlobalTopology {
        /// Requested topology kind that would misclassify Euclidean boundary facets.
        topology: TopologyKind,
    },

    /// Periodic image-point construction was combined with conflicting explicit topology metadata.
    #[error(
        "periodic image-point construction derives {expected_mode:?} toroidal topology with domain {expected_periods:?}; requested {requested_topology:?} metadata conflicts (mode={requested_mode:?}, domain={requested_periods:?})"
    )]
    PeriodicImageConflictingGlobalTopology {
        /// Explicit topology kind requested through the builder metadata setter.
        requested_topology: TopologyKind,
        /// Explicit toroidal construction mode, when the requested metadata was toroidal.
        requested_mode: Option<ToroidalConstructionMode>,
        /// Explicit toroidal periods, when the requested metadata was toroidal.
        requested_periods: Option<Vec<f64>>,
        /// Periodic image-point mode required by this construction path.
        expected_mode: ToroidalConstructionMode,
        /// Periodic image-point periods derived from the construction path.
        expected_periods: Vec<f64>,
    },

    /// A topology model failed while canonicalizing an input vertex.
    #[error("failed to canonicalize vertex {vertex_index} during construction: {source}")]
    VertexCanonicalization {
        /// Zero-based input vertex index.
        vertex_index: usize,
        /// Underlying topology model error.
        #[source]
        source: GlobalTopologyModelError,
    },

    /// A canonicalized coordinate tuple failed point validation.
    #[error("canonicalized vertex {vertex_index} failed point validation: {source}")]
    CanonicalizedPointValidation {
        /// Zero-based input vertex index.
        vertex_index: usize,
        /// Underlying coordinate validation error.
        #[source]
        source: CoordinateValidationError,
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

    /// Periodic image-point construction was requested for an unsupported topology.
    #[error(
        "periodic image-point construction requires periodic facet signatures, but {topology:?} topology does not support them"
    )]
    PeriodicImageUnsupportedTopology {
        /// Topology kind that does not support periodic facet signatures.
        topology: TopologyKind,
    },

    /// Periodic image-point construction could not obtain a periodic domain.
    #[error(
        "periodic image-point construction requires a periodic domain, but {topology:?} topology does not expose one"
    )]
    PeriodicImageMissingDomain {
        /// Topology kind that did not expose a periodic domain.
        topology: TopologyKind,
    },

    /// Periodic image-point construction received too few canonical vertices.
    #[error(
        "periodic {dimension}D triangulation requires at least {minimum_vertex_count} points, got {actual_vertex_count}"
    )]
    PeriodicImageInsufficientVertices {
        /// Requested periodic dimension.
        dimension: usize,
        /// Minimum canonical vertex count required by the construction.
        minimum_vertex_count: usize,
        /// Actual canonical vertex count provided by the caller.
        actual_vertex_count: usize,
    },

    /// Periodic image generation produced coordinates that violate point invariants.
    #[error(
        "periodic image coordinates for canonical vertex {canonical_vertex_index} image {image_index} violated point invariants: {source}"
    )]
    PeriodicImageCoordinateValidation {
        /// Zero-based canonical vertex index.
        canonical_vertex_index: usize,
        /// Zero-based periodic image index.
        image_index: usize,
        /// Underlying coordinate validation failure.
        #[source]
        source: CoordinateValidationError,
    },

    /// Periodic image construction lost at least one canonical vertex in the expanded DT.
    #[error(
        "periodic expanded DT is missing at least one canonical vertex out of {canonical_vertex_count}"
    )]
    PeriodicImageMissingCanonicalVertices {
        /// Number of canonical vertices that should be present in the expanded DT.
        canonical_vertex_count: usize,
    },

    /// Periodic image construction failed while canonicalizing simplex orientation.
    #[error("periodic image construction failed to canonicalize orientation after build: {source}")]
    PeriodicImageOrientationCanonicalization {
        /// Underlying insertion/orientation failure.
        #[source]
        source: Box<InsertionError>,
    },

    /// Periodic image construction failed geometric simplex-orientation validation.
    #[error(
        "periodic image construction failed geometric orientation validation after build: {source}"
    )]
    PeriodicImageGeometricOrientationValidation {
        /// Underlying triangulation-owned orientation validation failure.
        #[source]
        source: Box<TriangulationRealizationValidationError>,
    },

    /// Periodic quotient reconstruction produced no representative simplices.
    #[error("periodic quotient reconstruction produced no surviving representative simplices")]
    PeriodicQuotientEmptyReconstruction,

    /// Periodic quotient candidate extraction found no usable image simplices.
    #[error(
        "periodic quotient candidate extraction found no usable image simplices among {full_simplex_count} full-image simplices for {canonical_vertex_count} canonical vertices"
    )]
    PeriodicQuotientNoCandidates {
        /// Number of simplices in the full image triangulation.
        full_simplex_count: usize,
        /// Number of canonical vertices that needed quotient coverage.
        canonical_vertex_count: usize,
    },

    /// Periodic quotient selection failed to select any candidate simplex.
    #[error(
        "periodic quotient selection chose no candidate simplices from {candidate_count} candidates after {search_attempts} attempts"
    )]
    PeriodicQuotientSelectionEmpty {
        /// Number of candidate quotient simplices.
        candidate_count: usize,
        /// Number of deterministic search attempts.
        search_attempts: usize,
    },

    /// Periodic quotient selection left boundary facets in a `T^2` quotient.
    #[error(
        "periodic quotient selection left {boundary_facet_count} boundary facets after {search_attempts} attempts"
    )]
    PeriodicQuotientSelectionBoundaryFacets {
        /// Number of unmatched boundary facets.
        boundary_facet_count: usize,
        /// Number of deterministic search attempts.
        search_attempts: usize,
        /// Number of vertices in the full image triangulation.
        full_vertex_count: usize,
        /// Number of simplices in the full image triangulation.
        full_simplex_count: usize,
        /// Number of canonical vertices that needed quotient coverage.
        canonical_vertex_count: usize,
        /// Number of candidate quotient simplices.
        candidate_count: usize,
        /// Number of candidate simplices selected by the best attempt.
        selected_simplex_count: usize,
    },

    /// Periodic quotient selection did not reach χ = 0 on `T^2`.
    #[error(
        "periodic quotient selection could not reach χ = 0 on T^2; best |χ|={best_abs_chi} after {search_attempts} attempts"
    )]
    PeriodicQuotientSelectionEulerCharacteristic {
        /// Best absolute Euler-characteristic residual observed.
        best_abs_chi: i64,
        /// Number of deterministic search attempts.
        search_attempts: usize,
    },

    /// Periodic quotient selection did not cover every canonical vertex.
    #[error(
        "periodic quotient selection covered only {covered_vertex_count} of {canonical_vertex_count} canonical vertices in {dimension}D"
    )]
    PeriodicQuotientSelectionIncompleteCoverage {
        /// Requested quotient dimension.
        dimension: usize,
        /// Number of canonical vertices covered by selected simplices.
        covered_vertex_count: usize,
        /// Number of canonical vertices that needed quotient coverage.
        canonical_vertex_count: usize,
    },

    /// Periodic quotient reconstruction over-shared one or more facets.
    #[error(
        "periodic quotient reconstruction over-shared {overloaded_facet_count} facets across {selected_simplex_count} selected simplices"
    )]
    PeriodicQuotientOverloadedFacets {
        /// Number of periodic facet signatures with multiplicity greater than two.
        overloaded_facet_count: usize,
        /// Number of selected representative quotient simplices.
        selected_simplex_count: usize,
    },

    /// Periodic quotient reconstruction found an invalid facet multiplicity.
    #[error(
        "periodic quotient facet signature has {occurrence_count} occurrences, expected 1 or 2"
    )]
    PeriodicQuotientFacetMultiplicity {
        /// Number of simplices/facets sharing the periodic facet signature.
        occurrence_count: usize,
    },

    /// Periodic quotient reconstruction left neighbor slots unmatched.
    #[error(
        "periodic quotient reconstruction left {unmatched_neighbor_slots} unmatched neighbor slots"
    )]
    PeriodicQuotientUnmatchedNeighbors {
        /// Number of neighbor slots that were not paired by symbolic facet signatures.
        unmatched_neighbor_slots: usize,
    },

    /// Periodic quotient reconstruction lost a temporary neighbor-update buffer.
    #[error("missing neighbor vector for periodic quotient simplex {simplex_key:?}")]
    PeriodicQuotientMissingNeighborVector {
        /// Quotient simplex whose neighbor vector was missing.
        simplex_key: SimplexKey,
    },

    /// Internal construction invariant failed.
    #[error("internal inconsistency during construction: {message}")]
    InternalInconsistency {
        /// Inconsistency detail.
        message: String,
    },

    /// Flip-based Delaunay repair failed during construction.
    #[error("Delaunay repair failed during {phase}: {source}")]
    DelaunayRepair {
        /// Construction phase that invoked repair.
        phase: DelaunayConstructionRepairPhase,
        /// Underlying typed repair failure.
        #[source]
        source: Box<DelaunayRepairError>,
    },

    /// Construction exhausted the initial attempt and all configured shuffled retries.
    #[error(
        "Delaunay construction failed after {attempt_count} construction attempts, including the initial input order: {source}"
    )]
    ShuffledRetryExhausted {
        /// Number of attempts, including the initial unshuffled attempt.
        attempt_count: usize,
        /// Last retryable failure observed.
        #[source]
        source: Box<DelaunayConstructionRetryFailure>,
    },

    /// Duplicate coordinates were detected.
    #[error("duplicate coordinates detected: {coordinates}")]
    DuplicateCoordinates {
        /// Duplicate coordinate tuple stored as typed coordinate payloads.
        coordinates: CoordinateValues,
    },

    /// Spatial index construction failed during construction.
    #[error("spatial index construction failed during construction: {reason}")]
    SpatialIndexConstruction {
        /// Structured spatial-index construction failure.
        #[source]
        reason: SpatialIndexConstructionFailure,
    },

    /// Conflict-region extraction failed during insertion.
    #[error("conflict region failed during insertion: {source}")]
    InsertionConflictRegion {
        /// Structured conflict-region failure.
        #[source]
        source: ConflictError,
    },

    /// Point location failed during insertion.
    #[error("point location failed during insertion: {source}")]
    InsertionLocation {
        /// Underlying point-location error.
        #[source]
        source: LocateError,
    },

    /// Incremental insertion detected non-manifold topology.
    #[error(
        "non-manifold topology during insertion: facet {facet_hash:#x} shared by {simplex_count} simplices"
    )]
    InsertionNonManifoldTopology {
        /// Hash of the over-shared facet.
        facet_hash: u64,
        /// Number of simplices sharing the facet.
        simplex_count: usize,
    },

    /// Hull extension failed during insertion.
    #[error("hull extension failed during insertion: {reason}")]
    InsertionHullExtension {
        /// Structured hull-extension failure reason.
        #[source]
        reason: HullExtensionReason,
    },

    /// Level 5 Delaunay validation failed during insertion.
    #[error("Delaunay validation failed during insertion: {source}")]
    InsertionDelaunayValidation {
        /// Underlying Delaunay validation error.
        #[source]
        source: DelaunayTriangulationValidationError,
    },

    /// Level 4 realization validation failed during insertion.
    #[error("realization validation failed during insertion: {source}")]
    InsertionRealizationValidation {
        /// Underlying realization validation error.
        #[source]
        source: TriangulationRealizationValidationError,
    },

    /// Final Levels 1–4 validation failed before publishing a generic triangulation.
    #[error("final realization validation failed during triangulation construction: {source}")]
    FinalRealizationValidation {
        /// Underlying cumulative realization validation error.
        #[source]
        source: TriangulationRealizationValidationError,
    },

    /// Level 3 topology validation failed during insertion.
    #[error("topology validation failed during insertion: {context}: {source}")]
    InsertionTopologyValidation {
        /// High-level insertion context.
        context: InsertionTopologyValidationContext,
        /// Underlying topology validation error.
        #[source]
        source: TriangulationValidationError,
    },

    /// Local facet repair would remove more simplices than the active budget allowed.
    #[error(
        "local facet repair removal budget exceeded during construction: attempted {attempted}, max {max_simplices_removed}"
    )]
    LocalRepairBudgetExceeded {
        /// Maximum simplices the repair budget allowed for removal.
        max_simplices_removed: usize,
        /// Number of simplices selected for removal.
        attempted: usize,
    },

    /// Final topology validation failed after construction.
    #[error("final topology validation failed after construction: {context}: {source}")]
    FinalTopologyValidation {
        /// Finalization phase that produced the validation failure.
        context: FinalTopologyValidationContext,
        /// Underlying validation error.
        #[source]
        source: Box<InvariantError>,
    },

    /// Final Delaunay-property validation failed after construction.
    #[error("final Delaunay validation failed after construction: {context}: {source}")]
    FinalDelaunayValidation {
        /// Finalization phase that produced the validation failure.
        context: FinalDelaunayValidationContext,
        /// Underlying Delaunay validation error.
        #[source]
        source: DelaunayTriangulationValidationError,
    },
}

impl From<TriangulationConstructionError> for DelaunayConstructionFailure {
    #[expect(
        clippy::too_many_lines,
        reason = "public construction failure mirror must exhaustively preserve typed variants"
    )]
    fn from(source: TriangulationConstructionError) -> Self {
        match source {
            TriangulationConstructionError::Tds { source } => Self::Tds {
                reason: source.into(),
            },
            TriangulationConstructionError::FailedToCreateSimplex { source } => {
                Self::FailedToCreateSimplex { source }
            }
            TriangulationConstructionError::InitialSimplexOrientationBookkeeping {
                dimension,
                vertex_key_count,
                minimum_vertex_key_count,
            } => Self::InitialSimplexOrientationBookkeeping {
                dimension,
                vertex_key_count,
                minimum_vertex_key_count,
            },
            TriangulationConstructionError::PeriodicQuotientSimplexCreation { source } => {
                Self::PeriodicQuotientSimplexCreation { source }
            }
            TriangulationConstructionError::PeriodicQuotientFacetKeyDerivation {
                facet_index,
                reason,
            } => Self::PeriodicQuotientFacetKeyDerivation {
                facet_index,
                reason,
            },
            TriangulationConstructionError::InsertionCavityFilling { source } => {
                Self::InsertionCavityFilling { source }
            }
            TriangulationConstructionError::InsertionNeighborWiring { source } => {
                Self::InsertionNeighborWiring { source }
            }
            TriangulationConstructionError::InsertionDelaunayRepair { context, source } => {
                Self::InsertionDelaunayRepair { context, source }
            }
            TriangulationConstructionError::InsertionPerturbedCoordinateInvalid { source } => {
                Self::InsertionPerturbedCoordinateInvalid { source }
            }
            TriangulationConstructionError::OrientationCanonicalizationGeometric { source } => {
                Self::OrientationCanonicalizationGeometric { source }
            }
            TriangulationConstructionError::OrientationCanonicalizationInternal { source } => {
                Self::OrientationCanonicalizationInternal { source }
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
                Self::InitialSimplexOrientationPredicate { source }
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
            TriangulationConstructionError::PeriodicImageUnsupportedTopology { topology } => {
                Self::PeriodicImageUnsupportedTopology { topology }
            }
            TriangulationConstructionError::PeriodicImageMissingDomain { topology } => {
                Self::PeriodicImageMissingDomain { topology }
            }
            TriangulationConstructionError::PeriodicImageInsufficientVertices {
                dimension,
                minimum_vertex_count,
                actual_vertex_count,
            } => Self::PeriodicImageInsufficientVertices {
                dimension,
                minimum_vertex_count,
                actual_vertex_count,
            },
            TriangulationConstructionError::PeriodicImageCoordinateValidation {
                canonical_vertex_index,
                image_index,
                source,
            } => Self::PeriodicImageCoordinateValidation {
                canonical_vertex_index,
                image_index,
                source,
            },
            TriangulationConstructionError::PeriodicImageMissingCanonicalVertices {
                canonical_vertex_count,
            } => Self::PeriodicImageMissingCanonicalVertices {
                canonical_vertex_count,
            },
            TriangulationConstructionError::PeriodicImageOrientationCanonicalization { source } => {
                Self::PeriodicImageOrientationCanonicalization { source }
            }
            TriangulationConstructionError::PeriodicImageGeometricOrientationValidation {
                source,
            } => Self::PeriodicImageGeometricOrientationValidation { source },
            TriangulationConstructionError::PeriodicQuotientEmptyReconstruction => {
                Self::PeriodicQuotientEmptyReconstruction
            }
            TriangulationConstructionError::PeriodicQuotientNoCandidates {
                full_simplex_count,
                canonical_vertex_count,
            } => Self::PeriodicQuotientNoCandidates {
                full_simplex_count,
                canonical_vertex_count,
            },
            TriangulationConstructionError::PeriodicQuotientSelectionEmpty {
                candidate_count,
                search_attempts,
            } => Self::PeriodicQuotientSelectionEmpty {
                candidate_count,
                search_attempts,
            },
            TriangulationConstructionError::PeriodicQuotientSelectionBoundaryFacets {
                boundary_facet_count,
                search_attempts,
                full_vertex_count,
                full_simplex_count,
                canonical_vertex_count,
                candidate_count,
                selected_simplex_count,
            } => Self::PeriodicQuotientSelectionBoundaryFacets {
                boundary_facet_count,
                search_attempts,
                full_vertex_count,
                full_simplex_count,
                canonical_vertex_count,
                candidate_count,
                selected_simplex_count,
            },
            TriangulationConstructionError::PeriodicQuotientSelectionEulerCharacteristic {
                best_abs_chi,
                search_attempts,
            } => Self::PeriodicQuotientSelectionEulerCharacteristic {
                best_abs_chi,
                search_attempts,
            },
            TriangulationConstructionError::PeriodicQuotientSelectionIncompleteCoverage {
                dimension,
                covered_vertex_count,
                canonical_vertex_count,
            } => Self::PeriodicQuotientSelectionIncompleteCoverage {
                dimension,
                covered_vertex_count,
                canonical_vertex_count,
            },
            TriangulationConstructionError::PeriodicQuotientOverloadedFacets {
                overloaded_facet_count,
                selected_simplex_count,
            } => Self::PeriodicQuotientOverloadedFacets {
                overloaded_facet_count,
                selected_simplex_count,
            },
            TriangulationConstructionError::PeriodicQuotientFacetMultiplicity {
                occurrence_count,
            } => Self::PeriodicQuotientFacetMultiplicity { occurrence_count },
            TriangulationConstructionError::PeriodicQuotientUnmatchedNeighbors {
                unmatched_neighbor_slots,
            } => Self::PeriodicQuotientUnmatchedNeighbors {
                unmatched_neighbor_slots,
            },
            TriangulationConstructionError::PeriodicQuotientMissingNeighborVector {
                simplex_key,
            } => Self::PeriodicQuotientMissingNeighborVector { simplex_key },
            TriangulationConstructionError::InternalInconsistency { message } => {
                Self::InternalInconsistency { message }
            }
            TriangulationConstructionError::DuplicateCoordinates { coordinates } => {
                Self::DuplicateCoordinates { coordinates }
            }
            TriangulationConstructionError::SpatialIndexConstruction { reason } => {
                Self::SpatialIndexConstruction { reason }
            }
            TriangulationConstructionError::InsertionConflictRegion { source } => {
                Self::InsertionConflictRegion { source }
            }
            TriangulationConstructionError::InsertionLocation { source } => {
                Self::InsertionLocation { source }
            }
            TriangulationConstructionError::InsertionNonManifoldTopology {
                facet_hash,
                simplex_count,
            } => Self::InsertionNonManifoldTopology {
                facet_hash,
                simplex_count,
            },
            TriangulationConstructionError::InsertionHullExtension { reason } => {
                Self::InsertionHullExtension { reason }
            }
            TriangulationConstructionError::InsertionDelaunayValidation { source } => {
                Self::InsertionDelaunayValidation { source }
            }
            TriangulationConstructionError::InsertionRealizationValidation { source } => {
                Self::InsertionRealizationValidation { source }
            }
            TriangulationConstructionError::InsertionTopologyValidation { context, source } => {
                Self::InsertionTopologyValidation { context, source }
            }
            TriangulationConstructionError::LocalRepairBudgetExceeded {
                max_simplices_removed,
                attempted,
            } => Self::LocalRepairBudgetExceeded {
                max_simplices_removed,
                attempted,
            },
            TriangulationConstructionError::FinalTopologyValidation { context, source } => {
                Self::FinalTopologyValidation { context, source }
            }
            TriangulationConstructionError::FinalDelaunayValidation { context, source } => {
                Self::FinalDelaunayValidation { context, source }
            }
        }
    }
}

/// Returns true when a repair error represents input geometry or predicate
/// instability that shuffled construction may be able to resolve.
fn is_geometric_repair_error(repair_err: &DelaunayRepairError) -> bool {
    match repair_err {
        DelaunayRepairError::NonConvergent { .. }
        | DelaunayRepairError::PostconditionFailed { .. } => true,
        DelaunayRepairError::VerificationFailed { source, .. } => {
            is_geometric_flip_error(source.as_ref())
        }
        DelaunayRepairError::Flip { source } => is_geometric_flip_error(source.as_ref()),
        DelaunayRepairError::OrientationCanonicalizationFailed { .. }
        | DelaunayRepairError::InvalidTopology { .. }
        | DelaunayRepairError::HeuristicRebuildFailed { .. } => false,
    }
}

/// Returns true when a repair error is deterministic structural failure.
fn is_non_retryable_repair_error(repair_err: &DelaunayRepairError) -> bool {
    !is_geometric_repair_error(repair_err)
}

/// Returns true when a Level 5 certification failure cannot be changed by
/// retrying construction with a different insertion order.
fn is_non_retryable_delaunay_certification_error(
    error: &DelaunayTriangulationValidationError,
) -> bool {
    match error {
        DelaunayTriangulationValidationError::Tds { .. }
        | DelaunayTriangulationValidationError::Triangulation { .. }
        | DelaunayTriangulationValidationError::Realization { .. } => true,
        DelaunayTriangulationValidationError::VerificationFailed { source } => {
            match source.as_ref() {
                DelaunayVerificationError::FlipPredicates { source } => {
                    is_non_retryable_repair_error(source)
                }
                DelaunayVerificationError::EmptyCircumsphere { source } => matches!(
                    source.as_ref(),
                    DelaunayValidationError::TriangulationState { .. }
                        | DelaunayValidationError::InvalidSimplex { .. }
                ),
            }
        }
        DelaunayTriangulationValidationError::RepairOperationFailed { source, .. } => {
            is_non_retryable_repair_error(source)
        }
    }
}

/// Returns true for flip errors caused by geometric predicates or degenerate
/// replacement simplices rather than deterministic topology/simplex-key failures.
fn is_geometric_flip_error(error: &FlipError) -> bool {
    match error {
        FlipError::PredicateFailure { .. }
        | FlipError::DegenerateSimplex
        | FlipError::K1InsertionOutsideSimplex { .. }
        | FlipError::NegativeOrientation { .. }
        | FlipError::RealizationValidation { .. } => true,
        FlipError::SimplexCreation { source } => matches!(
            source.as_ref(),
            SimplexValidationError::DegenerateSimplex
                | SimplexValidationError::CoordinateConversion { .. }
        ),
        FlipError::WrongTopologyOwner { .. }
        | FlipError::StaleTopologyProposal { .. }
        | FlipError::StaleTopologyContext
        | FlipError::UnsupportedDimension { .. }
        | FlipError::FlipTopologyNotAdmissible { .. }
        | FlipError::BoundaryFacet { .. }
        | FlipError::MissingSimplex { .. }
        | FlipError::DanglingVertexIncidence { .. }
        | FlipError::MissingVertex { .. }
        | FlipError::MissingNeighbor { .. }
        | FlipError::DanglingRidgeNeighbor { .. }
        | FlipError::InvalidFacetAdjacency { .. }
        | FlipError::InvalidFacetIndex { .. }
        | FlipError::InvalidRidgeIndex { .. }
        | FlipError::InvalidRidgeAdjacency { .. }
        | FlipError::InvalidRidgeMultiplicity { .. }
        | FlipError::InvalidEdgeMultiplicity { .. }
        | FlipError::InvalidTriangleMultiplicity { .. }
        | FlipError::InvalidEdgeAdjacency { .. }
        | FlipError::InvalidTriangleAdjacency { .. }
        | FlipError::InvalidVertexMultiplicity { .. }
        | FlipError::InvalidVertexAdjacency { .. }
        | FlipError::InvalidFlipContext { .. }
        | FlipError::DuplicateSimplex
        | FlipError::NonManifoldFacet
        | FlipError::InsertedSimplexAlreadyExists { .. }
        | FlipError::FacetIteration { .. }
        | FlipError::PostconditionRepair { .. }
        | FlipError::NeighborWiring { .. }
        | FlipError::TdsMutation { .. } => false,
        FlipError::InvariantValidation { source } => {
            matches!(source.as_ref(), InvariantError::Realization { .. })
        }
    }
}

/// Strategy used to order input vertices before batch construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum InsertionOrderStrategy {
    /// Preserve the caller-provided input order.
    Input,
    /// Sort vertices by Hilbert curve with deterministic tie-breaking.
    #[default]
    Hilbert,
}

/// Non-negative finite Euclidean tolerance for epsilon deduplication.
///
/// This is the proof-carrying value stored by [`DedupPolicy::Epsilon`].
/// Construct it with [`Self::try_new`] at raw numeric boundaries; after
/// construction, [`Self::get`] is infallible.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{DedupPolicy, DedupTolerance};
///
/// # fn main() -> Result<(), delaunay::prelude::construction::DeduplicationError> {
/// let tolerance = DedupTolerance::try_new(1.0e-9)?;
/// let policy = DedupPolicy::epsilon(tolerance);
///
/// assert_eq!(tolerance.get(), 1.0e-9);
/// std::assert_matches!(policy, DedupPolicy::Epsilon { .. });
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[must_use]
pub struct DedupTolerance(f64);

impl DedupTolerance {
    /// Parses a raw `f64` into a non-negative finite deduplication tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`DeduplicationError::NonFiniteEpsilon`] for NaN or infinite
    /// values, and [`DeduplicationError::NegativeEpsilon`] for negative values.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DeduplicationError, DedupTolerance};
    ///
    /// std::assert_matches!(
    ///     DedupTolerance::try_new(-1.0),
    ///     Err(DeduplicationError::NegativeEpsilon)
    /// );
    /// ```
    pub fn try_new(tolerance: f64) -> Result<Self, DeduplicationError> {
        if !tolerance.is_finite() {
            return Err(DeduplicationError::NonFiniteEpsilon);
        }

        if tolerance < 0.0 {
            return Err(DeduplicationError::NegativeEpsilon);
        }

        Ok(Self(if tolerance == 0.0 { 0.0 } else { tolerance }))
    }

    /// Returns the validated non-negative finite tolerance.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::DedupTolerance;
    ///
    /// # fn main() -> Result<(), delaunay::prelude::construction::DeduplicationError> {
    /// let tolerance = DedupTolerance::try_new(0.25)?;
    /// assert_eq!(tolerance.get(), 0.25);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for DedupTolerance {
    type Error = DeduplicationError;

    fn try_from(tolerance: f64) -> Result<Self, Self::Error> {
        Self::try_new(tolerance)
    }
}

/// Policy controlling optional preprocessing to remove duplicate vertices.
///
/// With Hilbert ordering, `Exact` and `Epsilon` also coalesce points that share
/// a quantized Hilbert grid cell. Distinct coordinates can therefore be skipped
/// even when they are farther apart than the epsilon tolerance. Choose a
/// non-Hilbert insertion order to avoid that additional coalescing. `Off`
/// disables this grid-cell removal, while per-insertion duplicate checks remain.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum DedupPolicy {
    /// Do not apply explicit preprocessing dedup.
    ///
    /// Batch construction still keeps its per-insertion duplicate defenses;
    /// exact duplicates can still be skipped and reported
    /// through [`ConstructionStatistics`].
    #[default]
    Off,
    /// Remove exact coordinate duplicates before construction.
    Exact,
    /// Remove near-duplicates within the given Euclidean tolerance.
    Epsilon {
        /// Non-negative Euclidean tolerance.
        tolerance: DedupTolerance,
    },
}

impl DedupPolicy {
    /// Parses a raw `f64` tolerance into an epsilon deduplication policy.
    ///
    /// # Errors
    ///
    /// Returns [`DeduplicationError`] when `tolerance` is negative, NaN, or
    /// infinite.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DedupPolicy, DeduplicationError};
    ///
    /// # fn main() -> Result<(), DeduplicationError> {
    /// let policy = DedupPolicy::try_epsilon(1.0e-8)?;
    /// std::assert_matches!(policy, DedupPolicy::Epsilon { .. });
    ///
    /// assert_eq!(
    ///     DedupPolicy::try_epsilon(f64::NAN),
    ///     Err(DeduplicationError::NonFiniteEpsilon)
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_epsilon(tolerance: f64) -> Result<Self, DeduplicationError> {
        Ok(Self::Epsilon {
            tolerance: DedupTolerance::try_new(tolerance)?,
        })
    }

    /// Builds an epsilon deduplication policy from an already-validated tolerance.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DedupPolicy, DedupTolerance};
    ///
    /// # fn main() -> Result<(), delaunay::prelude::construction::DeduplicationError> {
    /// let tolerance = DedupTolerance::try_new(0.0)?;
    /// let policy = DedupPolicy::epsilon(tolerance);
    ///
    /// std::assert_matches!(policy, DedupPolicy::Epsilon { tolerance: t } if t.get() == 0.0);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn epsilon(tolerance: DedupTolerance) -> Self {
        Self::Epsilon { tolerance }
    }
}

/// Strategy controlling how the initial D+1 simplex vertices are selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum InitialSimplexStrategy {
    /// Use the first D+1 vertices after preprocessing.
    First,
    /// Choose a better-conditioned simplex using a deterministic farthest-point heuristic.
    Balanced,
    /// Choose the largest-volume simplex from a bounded real-vertex candidate pool.
    #[default]
    MaxVolume,
}

/// Policy controlling deterministic retries with alternative insertion orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RetryPolicy {
    /// Do not attempt shuffled reconstruction retries.
    Disabled,
    /// Retry construction with deterministic shuffles.
    Shuffled {
        /// Number of shuffled reconstruction attempts.
        attempts: NonZeroUsize,
        /// Optional base seed.
        base_seed: Option<u64>,
    },
    /// Retry with deterministic shuffles only in debug/test builds.
    DebugOnlyShuffled {
        /// Number of shuffled reconstruction attempts.
        attempts: NonZeroUsize,
        /// Optional base seed.
        base_seed: Option<u64>,
    },
}

impl RetryPolicy {
    /// Resolve the build-mode gate identically for both construction terminals.
    const fn shuffle_parameters(self) -> Option<(NonZeroUsize, Option<u64>)> {
        match self {
            Self::Disabled => None,
            Self::DebugOnlyShuffled { .. } if !cfg!(any(test, debug_assertions)) => None,
            Self::Shuffled {
                attempts,
                base_seed,
            }
            | Self::DebugOnlyShuffled {
                attempts,
                base_seed,
            } => Some((attempts, base_seed)),
        }
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self::Shuffled {
            attempts: NonZeroUsize::new(DELAUNAY_SHUFFLE_ATTEMPTS)
                .expect("DELAUNAY_SHUFFLE_ATTEMPTS must be non-zero"),
            base_seed: None,
        }
    }
}

/// Default local-repair cadence for batch construction.
const fn default_batch_repair_policy() -> DelaunayRepairPolicy {
    DelaunayRepairPolicy::EveryInsertion
}

/// Final Level 5 policy for batch construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FinalDelaunayEnforcement {
    /// Run strict Delaunay repair/validation with the configured batch policy.
    Strict {
        /// Automatic local Delaunay repair cadence used during batch construction.
        batch_repair_policy: DelaunayRepairPolicy,
        /// Whether final bulk repair can fall back to a global repair pass.
        use_global_repair_fallback: bool,
    },
    /// Return after Levels 1-4 validation without attempting Level 5 repair.
    Disabled,
}

impl FinalDelaunayEnforcement {
    const fn strict_default() -> Self {
        Self::Strict {
            batch_repair_policy: default_batch_repair_policy(),
            use_global_repair_fallback: true,
        }
    }

    const fn enforces_final_delaunay(self) -> bool {
        matches!(self, Self::Strict { .. })
    }

    const fn batch_repair_policy(self) -> DelaunayRepairPolicy {
        match self {
            Self::Strict {
                batch_repair_policy,
                ..
            } => batch_repair_policy,
            Self::Disabled => DelaunayRepairPolicy::Never,
        }
    }

    const fn use_global_repair_fallback(self) -> bool {
        match self {
            Self::Strict {
                use_global_repair_fallback,
                ..
            } => use_global_repair_fallback,
            Self::Disabled => false,
        }
    }

    const fn with_batch_repair_policy(self, batch_repair_policy: DelaunayRepairPolicy) -> Self {
        match self {
            Self::Strict {
                use_global_repair_fallback,
                ..
            } => Self::Strict {
                batch_repair_policy,
                use_global_repair_fallback,
            },
            Self::Disabled => Self::Disabled,
        }
    }
}

/// Internal insertion behavior used while assembling construction scaffolding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct InsertionConstructionPolicy {
    validation_policy: Option<ValidationPolicy>,
    retry_degenerate_realization: bool,
}

/// Options controlling batch construction behavior.
///
/// Defaults prioritize strict [`DelaunayTriangulation`] construction: insertion
/// includes local repair and the completed triangulation must pass final Level 5
/// Delaunay validation. `build_triangulation*` terminals automatically remove
/// Level 5 enforcement and return after proving Levels 1–4. Delaunay-returning
/// terminals reject explicitly disabled Level 5 certification.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ConstructionOptions {
    pub(crate) insertion_order: InsertionOrderStrategy,
    pub(crate) dedup_policy: DedupPolicy,
    pub(crate) initial_simplex: InitialSimplexStrategy,
    pub(crate) retry_policy: RetryPolicy,
    pub(crate) final_delaunay: FinalDelaunayEnforcement,
    pub(crate) insertion_policy: InsertionConstructionPolicy,
}

impl Default for ConstructionOptions {
    fn default() -> Self {
        Self {
            insertion_order: InsertionOrderStrategy::default(),
            dedup_policy: DedupPolicy::default(),
            initial_simplex: InitialSimplexStrategy::default(),
            retry_policy: RetryPolicy::default(),
            final_delaunay: FinalDelaunayEnforcement::strict_default(),
            insertion_policy: InsertionConstructionPolicy::default(),
        }
    }
}

impl ConstructionOptions {
    /// Returns the input ordering strategy used for batch construction.
    #[must_use]
    pub const fn insertion_order(&self) -> InsertionOrderStrategy {
        self.insertion_order
    }

    /// Returns the deduplication policy applied before batch construction.
    #[must_use]
    pub const fn dedup_policy(&self) -> DedupPolicy {
        self.dedup_policy
    }

    /// Returns the strategy used to select the initial simplex.
    #[must_use]
    pub const fn initial_simplex_strategy(&self) -> InitialSimplexStrategy {
        self.initial_simplex
    }

    /// Returns the retry policy used during batch construction.
    #[must_use]
    pub const fn retry_policy(&self) -> RetryPolicy {
        self.retry_policy
    }

    /// Returns the effective automatic local Delaunay repair policy used during batch construction.
    ///
    /// When final Level 5 Delaunay enforcement is disabled, construction does not
    /// run automatic Delaunay repair and this returns [`DelaunayRepairPolicy::Never`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{ConstructionOptions, DelaunayRepairPolicy};
    ///
    /// let options = ConstructionOptions::default().without_final_delaunay_enforcement();
    ///
    /// assert_eq!(options.batch_repair_policy(), DelaunayRepairPolicy::Never);
    /// ```
    #[must_use]
    pub const fn batch_repair_policy(&self) -> DelaunayRepairPolicy {
        self.final_delaunay.batch_repair_policy()
    }

    /// Returns whether construction enforces final Level 5 Delaunay validity.
    ///
    /// When this is `true`, Delaunay-returning constructors repair and validate
    /// the strict Delaunay property before returning. When this is `false`,
    /// `build_triangulation*` terminals may return after Levels 1–4 validation
    /// so callers can preserve exact degenerate connectivity and handle Level 5
    /// policy externally. Delaunay-returning terminals reject this setting.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::ConstructionOptions;
    ///
    /// assert!(ConstructionOptions::default().enforces_final_delaunay());
    /// assert!(
    ///     !ConstructionOptions::default()
    ///         .without_final_delaunay_enforcement()
    ///         .enforces_final_delaunay()
    /// );
    /// ```
    #[must_use]
    pub const fn enforces_final_delaunay(&self) -> bool {
        self.final_delaunay.enforces_final_delaunay()
    }

    /// Sets the input ordering strategy used for batch construction.
    #[must_use]
    pub const fn with_insertion_order(mut self, insertion_order: InsertionOrderStrategy) -> Self {
        self.insertion_order = insertion_order;
        self
    }

    /// Sets the deduplication policy applied before batch construction.
    #[must_use]
    pub const fn with_dedup_policy(mut self, dedup_policy: DedupPolicy) -> Self {
        self.dedup_policy = dedup_policy;
        self
    }

    /// Sets the initial simplex selection strategy.
    #[must_use]
    pub const fn with_initial_simplex_strategy(
        mut self,
        initial_simplex: InitialSimplexStrategy,
    ) -> Self {
        self.initial_simplex = initial_simplex;
        self
    }

    /// Sets the retry policy used during batch construction.
    #[must_use]
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Sets the automatic local Delaunay repair policy used during batch construction.
    ///
    /// This setting is effective only while
    /// [`enforces_final_delaunay`](Self::enforces_final_delaunay) is `true`.
    /// Non-enforcing construction always reports and uses
    /// [`DelaunayRepairPolicy::Never`], so this setter is a no-op after
    /// [`without_final_delaunay_enforcement`](Self::without_final_delaunay_enforcement).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{ConstructionOptions, DelaunayRepairPolicy};
    /// use std::num::NonZeroUsize;
    ///
    /// let every = NonZeroUsize::MIN;
    /// let options = ConstructionOptions::default()
    ///     .with_batch_repair_policy(DelaunayRepairPolicy::EveryN(every));
    ///
    /// assert_eq!(options.batch_repair_policy(), DelaunayRepairPolicy::EveryN(every));
    ///
    /// let non_enforcing = options.without_final_delaunay_enforcement();
    /// assert_eq!(non_enforcing.batch_repair_policy(), DelaunayRepairPolicy::Never);
    /// ```
    #[must_use]
    pub const fn with_batch_repair_policy(
        mut self,
        batch_repair_policy: DelaunayRepairPolicy,
    ) -> Self {
        self.final_delaunay = self
            .final_delaunay
            .with_batch_repair_policy(batch_repair_policy);
        self
    }

    /// Disables final Level 5 Delaunay enforcement during batch construction.
    ///
    /// Delaunay-returning builder terminals repair and validate the strict
    /// Delaunay property before returning. Exact degenerate inputs can have multiple valid
    /// triangulations under symbolic perturbation, and flip-based strict repair
    /// may cycle among equivalent choices. Use this mode to obtain a valid
    /// Levels 1–4 triangulation and check or repair Level 5 separately.
    /// Insertion retries can still perturb coordinates.
    /// `build_triangulation*` terminals apply this normalization automatically;
    /// a Delaunay-returning terminal given this option returns
    /// [`DelaunayTriangulationConstructionError::Level5CertificationDisabled`].
    ///
    /// This also disables automatic batch Delaunay repair by setting
    /// [`batch_repair_policy`](Self::batch_repair_policy) to
    /// [`DelaunayRepairPolicy::Never`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{ConstructionOptions, DelaunayRepairPolicy};
    ///
    /// let options = ConstructionOptions::default().without_final_delaunay_enforcement();
    ///
    /// assert!(!options.enforces_final_delaunay());
    /// assert_eq!(options.batch_repair_policy(), DelaunayRepairPolicy::Never);
    /// ```
    #[must_use]
    pub const fn without_final_delaunay_enforcement(mut self) -> Self {
        self.final_delaunay = FinalDelaunayEnforcement::Disabled;
        self
    }

    /// Restores strict Level 5 enforcement for internal proof-producing scaffolds.
    #[must_use]
    pub(crate) const fn with_final_delaunay_enforcement(mut self) -> Self {
        if !self.final_delaunay.enforces_final_delaunay() {
            self.final_delaunay = FinalDelaunayEnforcement::strict_default();
        }
        self
    }

    /// Overrides policy-triggered validation during the insertion phase only.
    ///
    /// Final construction validation still runs after the original topology-
    /// derived policy is restored. This is reserved for internal scaffolding
    /// builds whose output is independently validated before it is exposed.
    #[must_use]
    pub(crate) const fn with_insertion_validation_policy(
        mut self,
        insertion_validation_policy: ValidationPolicy,
    ) -> Self {
        self.insertion_policy.validation_policy = Some(insertion_validation_policy);
        self
    }

    /// Allows retrying zero-volume insertion attempts for internal scaffolding.
    #[must_use]
    pub(crate) const fn with_degenerate_realization_retries(mut self) -> Self {
        self.insertion_policy.retry_degenerate_realization = true;
        self
    }
}

/// Aggregate statistics collected during batch construction.
///
/// Counters accumulate insertion outcomes across construction orders, including
/// abandoned attempts. Duplicates removed during preprocessing never reach
/// insertion. Compare vertex IDs to determine which inputs the final owner retains.
#[derive(Debug, Default, Clone)]
#[non_exhaustive]
pub struct ConstructionStatistics {
    /// Number of vertices successfully inserted.
    pub inserted: usize,
    /// Number of vertices skipped due to duplicate coordinates.
    pub skipped_duplicate: usize,
    /// Number of vertices skipped due to geometric degeneracy.
    pub skipped_degeneracy: usize,
    /// Total number of insertion attempts across all vertices.
    pub total_attempts: usize,
    /// Maximum attempts for any single vertex.
    pub max_attempts: usize,
    /// Outcomes by attempt count. Index 256 includes all counts of 256 or more.
    pub attempts_histogram: Vec<usize>,
    /// Number of vertices that required perturbation.
    pub used_perturbation: usize,
    /// Total number of simplices removed during insertion repair bookkeeping.
    pub simplices_removed_total: usize,
    /// Maximum number of simplices removed during repair for one insertion.
    pub simplices_removed_max: usize,
    /// Aggregate batch-construction telemetry.
    pub telemetry: ConstructionTelemetry,
    /// Slowest transactional insertions observed during batch construction.
    pub slow_insertions: Vec<ConstructionSlowInsertionSample>,
    /// Representative skipped vertices recorded during batch construction.
    pub skip_samples: Vec<ConstructionSkipSample>,
}

/// A single skipped-vertex sample captured during batch construction.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ConstructionSkipSample {
    /// Index in the construction insertion order.
    pub index: usize,
    /// UUID of the skipped vertex.
    pub uuid: Uuid,
    /// Coordinates converted to `f64` for logging/debugging.
    pub coords: Vec<f64>,
    /// Whether [`coords`](Self::coords) contains converted coordinates.
    pub coords_available: bool,
    /// Number of insertion attempts for this vertex.
    pub attempts: usize,
    /// Typed insertion failure that caused this vertex to be skipped.
    ///
    /// Callers can pattern-match this value for diagnostics or recovery; format
    /// it with [`ToString::to_string`] only when preparing human-readable output.
    pub error: InsertionError,
}

/// A slow transactional insertion sample captured during batch construction.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ConstructionSlowInsertionSample {
    /// Index in the construction insertion order.
    pub index: usize,
    /// UUID of the inserted or skipped vertex.
    pub uuid: Uuid,
    /// Number of insertion attempts for this vertex.
    pub attempts: usize,
    /// Final insertion result for this vertex.
    pub result: InsertionResult,
    /// Wall-clock nanoseconds spent in insertion.
    pub elapsed_nanos: u64,
    /// Simplex count immediately after the insertion attempt.
    pub simplices_after: usize,
    /// Point-location calls performed by this insertion.
    pub locate_calls: usize,
    /// Facet-walk steps performed by this insertion.
    pub locate_walk_steps_total: usize,
    /// Conflict-region calls performed by this insertion.
    pub conflict_region_calls: usize,
    /// Conflict-region simplices observed by this insertion.
    pub conflict_region_simplices_total: usize,
    /// Cavity insertion calls performed by this insertion.
    pub cavity_insertion_calls: usize,
    /// Global exterior conflict scans performed by this insertion.
    pub global_conflict_scans: usize,
    /// Hull extension calls performed by this insertion.
    pub hull_extension_calls: usize,
    /// Post-insertion topology validations performed by this insertion.
    pub topology_validation_calls: usize,
}

/// Construction error that also carries aggregate statistics collected up to failure.
#[derive(Debug, Clone, Error)]
#[error("{error}")]
#[non_exhaustive]
#[must_use]
pub struct DelaunayTriangulationConstructionErrorWithStatistics {
    /// Underlying construction error.
    #[source]
    pub error: DelaunayTriangulationConstructionError,
    /// Aggregate construction statistics collected before the error.
    pub statistics: ConstructionStatistics,
}

impl ConstructionStatistics {
    /// Aggregates attempt counters shared by inserted, skipped, and duplicate outcomes.
    #[inline]
    fn record_common(&mut self, stats: &InsertionStatistics) {
        self.total_attempts = self.total_attempts.saturating_add(stats.attempts);
        self.max_attempts = self.max_attempts.max(stats.attempts);

        // External callers can report arbitrary counts. Bound the dense
        // histogram while preserving the maximum and saturating total above.
        let bucket = stats.attempts.min(256);
        if self.attempts_histogram.len() <= bucket {
            self.attempts_histogram.resize(bucket + 1, 0);
        }
        self.attempts_histogram[bucket] = self.attempts_histogram[bucket].saturating_add(1);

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

    const MAX_SKIP_SAMPLES: usize = 8;
    const MAX_SLOW_INSERTION_SAMPLES: usize = 8;

    /// Record a single insertion attempt.
    pub fn record_insertion(&mut self, stats: &InsertionStatistics) {
        if stats.skipped_duplicate() {
            self.skipped_duplicate = self.skipped_duplicate.saturating_add(1);
        } else if stats.skipped() {
            self.skipped_degeneracy = self.skipped_degeneracy.saturating_add(1);
        } else {
            self.inserted = self.inserted.saturating_add(1);
        }

        self.record_common(stats);
    }

    /// Record a representative skipped-vertex sample for debugging.
    pub fn record_skip_sample(&mut self, sample: ConstructionSkipSample) {
        if self.skip_samples.len() < Self::MAX_SKIP_SAMPLES {
            self.skip_samples.push(sample);
        }
    }

    /// Record a slow insertion sample, preserving the top samples by elapsed time.
    pub fn record_slow_insertion_sample(&mut self, sample: ConstructionSlowInsertionSample) {
        let insert_at = self
            .slow_insertions
            .iter()
            .position(|existing| sample.elapsed_nanos > existing.elapsed_nanos)
            .unwrap_or(self.slow_insertions.len());
        if insert_at >= Self::MAX_SLOW_INSERTION_SAMPLES {
            return;
        }

        self.slow_insertions.insert(insert_at, sample);
        self.slow_insertions
            .truncate(Self::MAX_SLOW_INSERTION_SAMPLES);
    }

    /// Merges attempt-level statistics from another construction pass.
    pub(crate) fn merge_from(&mut self, other: &Self) {
        self.inserted = self.inserted.saturating_add(other.inserted);
        self.skipped_duplicate = self
            .skipped_duplicate
            .saturating_add(other.skipped_duplicate);
        self.skipped_degeneracy = self
            .skipped_degeneracy
            .saturating_add(other.skipped_degeneracy);
        self.total_attempts = self.total_attempts.saturating_add(other.total_attempts);
        self.max_attempts = self.max_attempts.max(other.max_attempts);

        if self.attempts_histogram.len() < other.attempts_histogram.len() {
            self.attempts_histogram
                .resize(other.attempts_histogram.len(), 0);
        }
        for (idx, count) in other.attempts_histogram.iter().enumerate() {
            self.attempts_histogram[idx] = self.attempts_histogram[idx].saturating_add(*count);
        }

        self.used_perturbation = self
            .used_perturbation
            .saturating_add(other.used_perturbation);
        self.simplices_removed_total = self
            .simplices_removed_total
            .saturating_add(other.simplices_removed_total);
        self.simplices_removed_max = self.simplices_removed_max.max(other.simplices_removed_max);
        self.telemetry.merge_from(&other.telemetry);

        for sample in &other.skip_samples {
            if self.skip_samples.len() >= Self::MAX_SKIP_SAMPLES {
                break;
            }
            self.skip_samples.push(sample.clone());
        }

        for sample in &other.slow_insertions {
            self.record_slow_insertion_sample(sample.clone());
        }
    }

    /// Saturating total of recorded skip outcomes across all insertion orders.
    #[must_use]
    pub const fn total_skipped(&self) -> usize {
        self.skipped_duplicate
            .saturating_add(self.skipped_degeneracy)
    }
}

// Per-insertion local-repair flip-budget tunables.
//
// Budget formula: `seed_simplices.len() * (D + 1) * FACTOR` with a minimum of
// `FLOOR`. Two regimes so that D>=4's higher queue demand does not force a
// global budget increase.
//
// The D>=4 constants are sized from the measured `max_queue` distribution on the
// 500-point 4D seeded repro (seed `0xD225B8A07E274AE6`, ball radius 100)
// captured in `docs/archive/issue_204_investigation.md`:
//
//   max_queue samples  min=91 p50=207 p90=281 p95=312 p99=409 max=416
//
// `FACTOR = 12` with `FLOOR = 96` yields a typical 300-flip budget (5-simplex seed
// set), covering p50-p90 and brushing p95. The p95-p99 tail is deferred to the
// final completion repair rather than paid for during every cadenced repair.
const LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_GE_4: usize = 12;
const LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_GE_4: usize = 96;
const LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_LT_4: usize = 4;
const LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_LT_4: usize = 16;
const LOCAL_REPAIR_SEED_BACKLOG_FACTOR_D_GE_4: usize = 24;
const LOCAL_REPAIR_SEED_BACKLOG_FACTOR_D_LT_4: usize = 16;

/// Local Delaunay repair flip budget for mutation-scoped seed frontiers.
///
/// Computes `seeds * (D + 1) * FACTOR` with a minimum of `FLOOR`, using the
/// dimension-aware constants above. Insertion and deletion use this budget to
/// keep local post-mutation flip repair bounded while preserving typed
/// non-convergence errors.
pub(crate) const fn local_repair_flip_budget<const D: usize>(seed_simplices_len: usize) -> usize {
    let (factor, floor) = if D >= 4 {
        (
            LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_GE_4,
            LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_GE_4,
        )
    } else {
        (
            LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_LT_4,
            LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_LT_4,
        )
    };
    let raw = seed_simplices_len
        .saturating_mul(D + 1)
        .saturating_mul(factor);
    if raw > floor { raw } else { floor }
}

/// Pending local repair frontier size that triggers an early batch repair.
///
/// The threshold keeps sparse repair cadences from letting a large seed
/// frontier accumulate. 3D uses a lower threshold because the 3000-point sweep
/// in #341 showed that repair cost rises sharply once the pending frontier
/// grows beyond the small-batch regime.
const fn local_repair_seed_backlog_threshold<const D: usize>() -> usize {
    let factor = if D >= 4 {
        LOCAL_REPAIR_SEED_BACKLOG_FACTOR_D_GE_4
    } else {
        LOCAL_REPAIR_SEED_BACKLOG_FACTOR_D_LT_4
    };
    (D + 1).saturating_mul(factor)
}

/// Decides whether batch construction should run local Delaunay repair now.
pub(crate) fn batch_local_repair_trigger<const D: usize>(
    policy: DelaunayRepairPolicy,
    insertion_count: usize,
    topology: TopologyGuarantee,
    pending_seed_simplices_len: usize,
) -> Option<BatchLocalRepairTrigger> {
    if policy == DelaunayRepairPolicy::Never
        || pending_seed_simplices_len == 0
        || !TopologicalOperation::FacetFlip.is_admissible_under(topology)
    {
        return None;
    }

    if matches!(
        policy.decide(insertion_count, topology, TopologicalOperation::FacetFlip,),
        RepairDecision::Proceed
    ) {
        return Some(BatchLocalRepairTrigger::Cadence);
    }

    (pending_seed_simplices_len >= local_repair_seed_backlog_threshold::<D>())
        .then_some(BatchLocalRepairTrigger::SeedBacklog)
}

// =============================================================================
// BATCH CONSTRUCTION ORDERING HELPERS (INTERNAL)
// =============================================================================

type VertexBuffer<U, const D: usize> = Vec<Vertex<U, D>>;

/// Preprocessed vertex ordering state used by batch construction to preserve
/// deterministic insertion order, retry fallback order, and deduplication-grid
/// reuse across public construction entry points.
pub(crate) struct PreprocessVertices<U, const D: usize> {
    primary: Option<VertexBuffer<U, D>>,
    fallbacks: [Option<VertexBuffer<U, D>>; 2],
    grid_cell_size: Option<f64>,
}

impl<U, const D: usize> fmt::Debug for PreprocessVertices<U, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreprocessVertices")
            .field("primary_len", &self.primary.as_ref().map(Vec::len))
            .field(
                "fallback_lens",
                &self
                    .fallbacks
                    .each_ref()
                    .map(|order| order.as_ref().map(Vec::len)),
            )
            .field("has_grid_cell_size", &self.grid_cell_size.is_some())
            .finish()
    }
}

impl<U, const D: usize> PreprocessVertices<U, D> {
    /// Borrows the preprocessed vertex order when one exists, avoiding a clone
    /// for policies that leave the input unchanged.
    pub(crate) fn primary_slice<'a>(&'a self, input: &'a [Vertex<U, D>]) -> &'a [Vertex<U, D>] {
        self.primary.as_deref().unwrap_or(input)
    }

    /// Borrows each retained fallback in construction retry order.
    fn fallback_slices(&self) -> impl Iterator<Item = &[Vertex<U, D>]> {
        self.fallbacks.iter().filter_map(Option::as_deref)
    }

    /// Reorder only after a recoverable failure. Preserve terminal causes.
    fn try_build<T, E>(
        &self,
        input: &[Vertex<U, D>],
        terminal: impl Fn(&E) -> bool,
        mut build: impl FnMut(&[Vertex<U, D>]) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut result = build(self.primary_slice(input));
        for fallback in self.fallback_slices() {
            let Err(error) = &result else { break };
            if terminal(error) {
                break;
            }
            result = build(fallback);
        }
        result
    }

    /// Preserves statistics from every attempted order, including failed attempts.
    #[expect(
        clippy::result_large_err,
        reason = "Construction failures intentionally retain aggregate statistics by value"
    )]
    fn try_build_with_statistics<T>(
        &self,
        input: &[Vertex<U, D>],
        terminal: impl Fn(&DelaunayTriangulationConstructionError) -> bool,
        mut build: impl FnMut(
            &[Vertex<U, D>],
        ) -> Result<
            (T, ConstructionStatistics),
            DelaunayTriangulationConstructionErrorWithStatistics,
        >,
    ) -> Result<(T, ConstructionStatistics), DelaunayTriangulationConstructionErrorWithStatistics>
    {
        let mut aggregate = ConstructionStatistics::default();
        let result = self.try_build(input, terminal, |order| match build(order) {
            Ok((value, statistics)) => {
                aggregate.merge_from(&statistics);
                Ok(value)
            }
            Err(error) => {
                aggregate.merge_from(&error.statistics);
                Err(error.error)
            }
        });
        match result {
            Ok(value) => Ok((value, aggregate)),
            Err(error) => Err(DelaunayTriangulationConstructionErrorWithStatistics {
                error,
                statistics: aggregate,
            }),
        }
    }

    /// Carries the dedup grid size forward so incremental insertion can reuse a
    /// compatible spatial index.
    pub(crate) const fn grid_cell_size(&self) -> Option<f64> {
        self.grid_cell_size
    }
}

pub(crate) type PreprocessVerticesResult<U, const D: usize> =
    Result<PreprocessVertices<U, D>, DelaunayTriangulationConstructionError>;

/// Hashes coordinates as a deterministic tiebreaker for partial vertex ordering.
fn vertex_coordinate_hash<U, const D: usize>(vertex: &Vertex<U, D>) -> u64 {
    let mut hasher = FastHasher::default();
    vertex.hash(&mut hasher);
    hasher.finish()
}

fn compare_vertices_by_coordinates<U, const D: usize>(
    left: &Vertex<U, D>,
    right: &Vertex<U, D>,
) -> Ordering {
    for (left_coord, right_coord) in left.point().coords().iter().zip(right.point().coords()) {
        let ordering = left_coord.total_cmp(right_coord);
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    Ordering::Equal
}

/// Produces a stable construction order when Hilbert ordering is unavailable or
/// unsuitable.
fn order_vertices_lexicographic<U, const D: usize>(
    vertices: Vec<Vertex<U, D>>,
) -> Vec<Vertex<U, D>> {
    let mut keyed: Vec<(Vertex<U, D>, u64, usize)> = vertices
        .into_iter()
        .enumerate()
        .map(|(input_index, vertex)| {
            let hash = vertex_coordinate_hash(&vertex);
            (vertex, hash, input_index)
        })
        .collect();

    keyed.sort_by(|(a, a_hash, a_idx), (b, b_hash, b_idx)| {
        compare_vertices_by_coordinates(a, b)
            .then_with(|| a_hash.cmp(b_hash))
            .then_with(|| a_idx.cmp(b_idx))
    });

    keyed.into_iter().map(|(v, _, _)| v).collect()
}

/// Centralizes insertion-order dispatch so preprocessing applies dedup and
/// ordering in a consistent sequence.
fn order_vertices_by_strategy<U, const D: usize>(
    vertices: Vec<Vertex<U, D>>,
    insertion_order: InsertionOrderStrategy,
    dedup_quantized: bool,
) -> Vec<Vertex<U, D>> {
    match insertion_order {
        InsertionOrderStrategy::Input => vertices,
        InsertionOrderStrategy::Hilbert => order_vertices_hilbert(vertices, dedup_quantized),
    }
}

/// Provides a scalar-aware tolerance for dedup paths that need a nonzero grid
/// size even under exact duplicate policy.
pub(crate) const fn default_duplicate_tolerance() -> f64 {
    1e-10_f64
}

/// Shared numeric parameters derived from a deduplication policy.
///
/// Keeping the hash-grid cell size and epsilon tolerance together prevents the
/// preprocessing path from drifting on the observable zero-epsilon contract:
/// [`DedupPolicy::Epsilon`] with zero tolerance still uses a positive grid size
/// internally while comparing vertices with exactly zero epsilon.
struct DedupGridParameters {
    /// Positive cell size used to construct the spatial hash grid.
    grid_cell_size: f64,
    /// Epsilon passed to the epsilon-deduplication comparison.
    epsilon: f64,
}

/// Derives hash-grid sizing and epsilon deduplication tolerance together.
///
/// Exact and disabled deduplication do not use epsilon comparison, but they
/// still receive the default positive tolerance so their hash-grid setup stays
/// parse-don't-validate-safe.
fn dedup_grid_parameters(dedup_policy: DedupPolicy, default_tolerance: f64) -> DedupGridParameters {
    match dedup_policy {
        DedupPolicy::Epsilon { tolerance } => {
            let epsilon = tolerance.get();
            DedupGridParameters {
                grid_cell_size: if epsilon > 0.0 {
                    epsilon
                } else {
                    default_tolerance
                },
                epsilon,
            }
        }
        DedupPolicy::Exact | DedupPolicy::Off => DedupGridParameters {
            grid_cell_size: default_tolerance,
            epsilon: default_tolerance,
        },
    }
}

/// Builds a hash-grid index after construction has validated its tolerance.
///
/// This preserves the parse-don't-validate boundary between public
/// construction inputs and the internal duplicate index: a failure here means
/// an upstream construction invariant was broken after validation, so it is
/// surfaced as a typed spatial-index construction failure.
fn hash_grid_from_validated_cell_size<const D: usize, I>(
    cell_size: f64,
) -> Result<HashGridIndex<D, I>, DelaunayTriangulationConstructionError> {
    HashGridIndex::try_new(cell_size).map_err(|error| {
        DelaunayTriangulationConstructionError::from(
            TriangulationConstructionError::SpatialIndexConstruction {
                reason: error.into(),
            },
        )
    })
}

/// Verifies the hash grid can represent every input coordinate before choosing
/// the O(n) duplicate path.
fn hash_grid_usable_for_vertices<U, const D: usize>(
    grid: &HashGridIndex<D, usize>,
    vertices: &[Vertex<U, D>],
) -> bool {
    if !grid.is_usable() {
        return false;
    }
    vertices
        .iter()
        .all(|v| grid.can_key_coords(v.point().coords()))
}

/// Retain the first instance in input order even when the grid cannot key an outlier.
fn dedup_vertices_exact_hash_grid<U, const D: usize>(
    vertices: Vec<Vertex<U, D>>,
    grid: &mut HashGridIndex<D, usize>,
) -> Vec<Vertex<U, D>> {
    if !hash_grid_usable_for_vertices(grid, &vertices) {
        let mut seen = SecureHashSet::default();
        return vertices
            .into_iter()
            .filter(|vertex| {
                record_duplicate_detection_metrics(false, 0, true);
                seen.insert(*vertex.point())
            })
            .collect();
    }
    grid.clear();
    let mut unique: Vec<Vertex<U, D>> = Vec::with_capacity(vertices.len());

    for v in vertices {
        let coords = *v.point().coords();
        let mut duplicate = false;
        let mut candidate_count = 0usize;
        let used_index = grid.for_each_candidate_vertex_key(&coords, |idx| {
            candidate_count = candidate_count.saturating_add(1);
            let existing_coords = unique[idx].point().coords();
            if coords_equal_exact(&coords, existing_coords) {
                duplicate = true;
                return false;
            }
            true
        });

        record_duplicate_detection_metrics(used_index, candidate_count, !used_index);

        if !duplicate {
            let idx = unique.len();
            unique.push(v);
            grid.insert_vertex(idx, &coords);
        }
    }

    unique
}

/// Provides the correctness fallback for epsilon dedup when bucket or grid
/// assumptions fail.
fn dedup_vertices_epsilon_n2<U, const D: usize>(
    vertices: Vec<Vertex<U, D>>,
    epsilon: f64,
) -> Vec<Vertex<U, D>> {
    let mut unique: Vec<Vertex<U, D>> = Vec::with_capacity(vertices.len());
    for v in vertices {
        let mut duplicate = false;
        for u in &unique {
            if coords_within_epsilon(v.point().coords(), u.point().coords(), epsilon) {
                duplicate = true;
                break;
            }
        }
        record_duplicate_detection_metrics(false, 0, true);
        if !duplicate {
            unique.push(v);
        }
    }
    unique
}

/// Prefers the reusable hash grid for epsilon dedup when its coordinate model is
/// valid for every input vertex.
fn dedup_vertices_epsilon_hash_grid<U, const D: usize>(
    vertices: Vec<Vertex<U, D>>,
    epsilon: f64,
    grid: &mut HashGridIndex<D, usize>,
) -> Vec<Vertex<U, D>> {
    if !hash_grid_usable_for_vertices(grid, &vertices) {
        return dedup_vertices_epsilon_n2(vertices, epsilon);
    }
    grid.clear();
    let mut unique: Vec<Vertex<U, D>> = Vec::with_capacity(vertices.len());

    for v in vertices {
        let coords = *v.point().coords();
        let mut duplicate = false;
        let mut candidate_count = 0usize;
        let used_index = grid.for_each_candidate_vertex_key(&coords, |idx| {
            candidate_count = candidate_count.saturating_add(1);
            let existing_coords = unique[idx].point().coords();
            if coords_within_epsilon(&coords, existing_coords, epsilon) {
                duplicate = true;
                return false;
            }
            true
        });

        record_duplicate_detection_metrics(used_index, candidate_count, !used_index);

        if !duplicate {
            let idx = unique.len();
            unique.push(v);
            grid.insert_vertex(idx, &coords);
        }
    }

    unique
}

/// Converts candidate simplex vertices to f64 coordinates for deterministic
/// preprocessing heuristics without hiding non-finite inputs.
fn vertices_coords_f64<U, const D: usize>(vertices: &[Vertex<U, D>]) -> Option<Vec<[f64; D]>> {
    let mut coords_f64: Vec<[f64; D]> = Vec::with_capacity(vertices.len());
    for v in vertices {
        let coords = *v.point().coords();
        if coords.iter().any(|coord| !coord.is_finite()) {
            return None;
        }
        coords_f64.push(coords);
    }
    Some(coords_f64)
}

/// Computes squared Euclidean distance for initial-simplex selection
/// heuristics that only rank representable scores. An unrepresentable score
/// excludes this pair from the heuristic; construction still certifies the
/// selected simplex or follows its ordinary fallback policy.
fn squared_distance<const D: usize>(a: &[f64; D], b: &[f64; D]) -> Option<f64> {
    LaVector::<D>::try_new(from_fn(|axis| a[axis] - b[axis]))
        .and_then(|difference| difference.norm_squared())
        .ok()
}

/// Appends an index once so candidate pools remain small and deterministic.
fn push_unique_index(indices: &mut Vec<usize>, idx: usize) {
    if !indices.contains(&idx) {
        indices.push(idx);
    }
}

/// Orders finite farthest-point candidates deterministically without hiding
/// unordered comparisons behind a catch-all branch.
fn farthest_candidate_replaces_best<const D: usize>(
    coords_f64: &[[f64; D]],
    candidate_idx: usize,
    best_idx: usize,
    candidate_distance: f64,
    best_distance: f64,
) -> bool {
    match candidate_distance.partial_cmp(&best_distance) {
        Some(Ordering::Greater) => true,
        Some(Ordering::Equal) => {
            coords_f64[candidate_idx].partial_cmp(&coords_f64[best_idx]) == Some(Ordering::Less)
        }
        Some(Ordering::Less) | None => false,
    }
}

/// Computes the bounded candidate-pool size for max-volume simplex search.
const INITIAL_SIMPLEX_MAX_VOLUME_CANDIDATE_CAP: usize = 18;

const fn initial_simplex_candidate_cap<const D: usize>(point_count: usize) -> usize {
    let minimum = D.saturating_add(1);
    let bounded_cap = if INITIAL_SIMPLEX_MAX_VOLUME_CANDIDATE_CAP > minimum {
        INITIAL_SIMPLEX_MAX_VOLUME_CANDIDATE_CAP
    } else {
        minimum
    };
    let requested = D.saturating_add(1).saturating_mul(2).saturating_add(4);
    let target = if requested < bounded_cap {
        requested
    } else {
        bounded_cap
    };
    if point_count < target {
        point_count
    } else {
        target
    }
}

/// Finds the deterministic lexicographic anchor for a candidate pool.
fn lexicographic_min_index<const D: usize>(coords_f64: &[[f64; D]]) -> Option<usize> {
    if coords_f64.is_empty() {
        return None;
    }
    let mut lexicographic_min = 0usize;
    for idx in 1..coords_f64.len() {
        if coords_f64[idx].partial_cmp(&coords_f64[lexicographic_min]) == Some(Ordering::Less) {
            lexicographic_min = idx;
        }
    }
    Some(lexicographic_min)
}

/// Adds per-axis coordinate extrema to the candidate pool.
fn append_axis_extrema<const D: usize>(coords_f64: &[[f64; D]], candidates: &mut Vec<usize>) {
    for axis in 0..D {
        let mut min_idx = 0usize;
        let mut max_idx = 0usize;
        for idx in 1..coords_f64.len() {
            let coord = coords_f64[idx][axis];
            let min_coord = coords_f64[min_idx][axis];
            let max_coord = coords_f64[max_idx][axis];

            match coord.partial_cmp(&min_coord) {
                Some(Ordering::Less) => min_idx = idx,
                Some(Ordering::Equal)
                    if coords_f64[idx].partial_cmp(&coords_f64[min_idx])
                        == Some(Ordering::Less) =>
                {
                    min_idx = idx;
                }
                Some(Ordering::Equal | Ordering::Greater) | None => {}
            }
            match coord.partial_cmp(&max_coord) {
                Some(Ordering::Greater) => max_idx = idx,
                Some(Ordering::Equal)
                    if coords_f64[idx].partial_cmp(&coords_f64[max_idx])
                        == Some(Ordering::Less) =>
                {
                    max_idx = idx;
                }
                Some(Ordering::Less | Ordering::Equal) | None => {}
            }
        }
        push_unique_index(candidates, min_idx);
        push_unique_index(candidates, max_idx);
    }
}

/// Extends the candidate pool with farthest-point samples until it reaches the
/// configured cap or exhausts usable points.
fn extend_candidate_pool_by_farthest_points<const D: usize>(
    coords_f64: &[[f64; D]],
    candidates: &mut Vec<usize>,
    candidate_cap: usize,
) {
    let mut selected_mask = vec![false; coords_f64.len()];
    for &idx in candidates.iter() {
        selected_mask[idx] = true;
    }

    let mut min_dist_sq = vec![f64::INFINITY; coords_f64.len()];
    for idx in 0..coords_f64.len() {
        if selected_mask[idx] {
            min_dist_sq[idx] = 0.0;
            continue;
        }
        for &candidate_idx in candidates.iter() {
            let Some(dist) = squared_distance(&coords_f64[idx], &coords_f64[candidate_idx]) else {
                continue;
            };
            if dist < min_dist_sq[idx] {
                min_dist_sq[idx] = dist;
            }
        }
    }

    while candidates.len() < candidate_cap {
        let mut best_idx: Option<usize> = None;
        let mut best_dist = -1.0_f64;

        for idx in 0..coords_f64.len() {
            if selected_mask[idx] {
                continue;
            }
            let dist = min_dist_sq[idx];
            if !dist.is_finite() {
                continue;
            }
            let replace = best_idx.is_none_or(|best_idx_val| {
                farthest_candidate_replaces_best(coords_f64, idx, best_idx_val, dist, best_dist)
            });
            if replace {
                best_idx = Some(idx);
                best_dist = dist;
            }
        }

        let Some(best_idx) = best_idx else {
            break;
        };
        push_unique_index(candidates, best_idx);
        selected_mask[best_idx] = true;

        for idx in 0..coords_f64.len() {
            if selected_mask[idx] {
                continue;
            }
            let Some(dist) = squared_distance(&coords_f64[idx], &coords_f64[best_idx]) else {
                continue;
            };
            if dist < min_dist_sq[idx] {
                min_dist_sq[idx] = dist;
            }
        }
    }
}

/// Chooses a bounded pool of real extreme vertices for max-volume simplex
/// search.
fn initial_simplex_candidate_pool_indices<const D: usize>(coords_f64: &[[f64; D]]) -> Vec<usize> {
    let candidate_cap = initial_simplex_candidate_cap::<D>(coords_f64.len());
    if candidate_cap == 0 {
        return Vec::new();
    }

    let mut candidates = Vec::with_capacity(candidate_cap);
    if let Some(lexicographic_min) = lexicographic_min_index(coords_f64) {
        push_unique_index(&mut candidates, lexicographic_min);
    }
    append_axis_extrema(coords_f64, &mut candidates);
    extend_candidate_pool_by_farthest_points(coords_f64, &mut candidates, candidate_cap);

    candidates
}

/// Chooses a well-spread initial simplex to reduce early degeneracy in
/// incremental construction.
fn select_balanced_simplex_indices<U, const D: usize>(
    vertices: &[Vertex<U, D>],
) -> Option<Vec<usize>> {
    if vertices.len() < D + 1 {
        return None;
    }

    let coords_f64 = vertices_coords_f64(vertices)?;

    let mut seed_idx = 0usize;
    for i in 1..coords_f64.len() {
        if coords_f64[i].partial_cmp(&coords_f64[seed_idx]) == Some(Ordering::Less) {
            seed_idx = i;
        }
    }

    let mut selected = Vec::with_capacity(D + 1);
    let mut selected_mask = vec![false; coords_f64.len()];
    selected.push(seed_idx);
    selected_mask[seed_idx] = true;

    let mut min_dist_sq = vec![f64::INFINITY; coords_f64.len()];
    for i in 0..coords_f64.len() {
        if let Some(distance) = squared_distance(&coords_f64[i], &coords_f64[seed_idx]) {
            min_dist_sq[i] = distance;
        }
    }
    min_dist_sq[seed_idx] = 0.0;

    while selected.len() < D + 1 {
        let mut best_idx: Option<usize> = None;
        let mut best_dist = -1.0_f64;

        for i in 0..coords_f64.len() {
            if selected_mask[i] {
                continue;
            }
            let dist = min_dist_sq[i];
            if !dist.is_finite() {
                continue;
            }
            let replace = best_idx.is_none_or(|best_idx_val| {
                farthest_candidate_replaces_best(&coords_f64, i, best_idx_val, dist, best_dist)
            });
            if replace {
                best_idx = Some(i);
                best_dist = dist;
            }
        }

        let Some(best_idx) = best_idx else {
            break;
        };
        selected.push(best_idx);
        selected_mask[best_idx] = true;

        for i in 0..coords_f64.len() {
            if selected_mask[i] {
                continue;
            }
            let Some(dist_sq) = squared_distance(&coords_f64[i], &coords_f64[best_idx]) else {
                continue;
            };
            if dist_sq < min_dist_sq[i] {
                min_dist_sq[i] = dist_sq;
            }
        }
    }

    if selected.len() == D + 1 {
        Some(selected)
    } else {
        None
    }
}

/// Advances a lexicographic combination in place so max-volume search can
/// enumerate bounded candidate pools without recursion.
fn advance_combination(indices: &mut [usize], upper: usize) -> bool {
    let len = indices.len();
    if len > upper {
        return false;
    }
    for pos in (0..len).rev() {
        if indices[pos] < pos + upper - len {
            indices[pos] += 1;
            for next in pos + 1..len {
                indices[next] = indices[next - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// Scores a candidate simplex by f64 volume and rejects degenerate choices.
fn simplex_volume_for_indices<const D: usize>(
    coords_f64: &[[f64; D]],
    simplex_indices: &[usize],
) -> Option<f64> {
    if simplex_indices.len() != D + 1 {
        return None;
    }

    let mut points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> =
        SmallBuffer::with_capacity(simplex_indices.len());
    for &idx in simplex_indices {
        points.push(Point::try_new(coords_f64[idx]).ok()?);
    }
    simplex_volume(&points)
        .ok()
        .filter(|volume| volume.is_finite() && *volume > 0.0)
}

/// Chooses the largest-volume nondegenerate real simplex from a bounded
/// extreme-vertex candidate pool.
fn select_max_volume_simplex_indices<U, const D: usize>(
    vertices: &[Vertex<U, D>],
) -> Option<Vec<usize>> {
    if vertices.len() < D + 1 {
        return None;
    }

    let coords_f64 = vertices_coords_f64(vertices)?;
    let candidates = initial_simplex_candidate_pool_indices(&coords_f64);
    if candidates.len() < D + 1 {
        return None;
    }

    let simplex_len = D + 1;
    let mut combination: Vec<usize> = (0..simplex_len).collect();
    let mut best_volume = 0.0_f64;
    let mut best_indices: Option<Vec<usize>> = None;

    loop {
        let simplex_indices: SmallBuffer<usize, MAX_PRACTICAL_DIMENSION_SIZE> = combination
            .iter()
            .map(|&candidate_idx| candidates[candidate_idx])
            .collect();
        if let Some(volume) = simplex_volume_for_indices(&coords_f64, &simplex_indices)
            && volume > best_volume
        {
            best_volume = volume;
            best_indices = Some(simplex_indices.iter().copied().collect());
        }

        if !advance_combination(&mut combination, candidates.len()) {
            break;
        }
    }

    best_indices
}

/// Places the selected simplex first while preserving every remaining input
/// vertex exactly once.
fn reorder_vertices_for_simplex<U, const D: usize>(
    vertices: &[Vertex<U, D>],
    simplex_indices: &[usize],
) -> Option<Vec<Vertex<U, D>>>
where
    U: Copy,
{
    if simplex_indices.len() != D + 1 {
        return None;
    }

    let mut seen = vec![false; vertices.len()];
    let mut reordered = Vec::with_capacity(vertices.len());

    for &idx in simplex_indices {
        if idx >= vertices.len() || seen[idx] {
            return None;
        }
        seen[idx] = true;
        reordered.push(vertices[idx]);
    }

    for (idx, vertex) in vertices.iter().enumerate() {
        if !seen[idx] {
            reordered.push(*vertex);
        }
    }

    Some(reordered)
}

/// Computes the largest per-axis Hilbert precision that still fits in the
/// u128-backed index.
fn hilbert_bits_per_coord<const D: usize>() -> Option<HilbertBitDepth> {
    if D == 0 {
        return None;
    }

    let Ok(d_u32) = u32::try_from(D) else {
        return None;
    };

    // Hilbert indexing encodes D coordinates with `bits` bits each into a `u128`.
    // Use as many bits as possible (up to the `hilbert` module's `bits <= 31` bound).
    let bits_per_coord = (128_u32 / d_u32).min(31);
    HilbertBitDepth::try_new(bits_per_coord).ok()
}

/// Converts vertex coordinates for diagnostics without synthesizing sentinel values.
///
/// Returns `None` if any coordinate cannot be represented as `f64`, allowing
/// callers to omit diagnostic coordinates instead of hiding conversion failure
/// behind `NaN` or infinity.
pub(crate) fn vertex_coords_f64<U, const D: usize>(vertex: &Vertex<U, D>) -> Option<Vec<f64>> {
    vertex
        .point()
        .coords()
        .iter()
        .map(|coord| coord.is_finite().then_some(*coord))
        .collect()
}

/// Sort key for Hilbert ordering: `(Hilbert index, quantized coords, input index)`.
type HilbertSortKey<U, const D: usize> = (u128, [u32; D], Vertex<U, D>, usize);

/// Orders vertices along a Hilbert curve to improve insertion locality while
/// retaining deterministic lexicographic fallbacks.
fn order_vertices_hilbert<U, const D: usize>(
    vertices: Vec<Vertex<U, D>>,
    dedup_quantized: bool,
) -> Vec<Vertex<U, D>> {
    if vertices.is_empty() || D == 0 {
        return vertices;
    }

    let Some(bits_per_coord) = hilbert_bits_per_coord::<D>() else {
        return order_vertices_lexicographic(vertices);
    };

    // Compute global bounds in f64 for normalization. If any coordinate is non-finite,
    // fall back to lexicographic ordering (Hilbert normalization assumes finite values).
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;

    for v in &vertices {
        for &coord in v.point().coords() {
            let c = coord;
            if !c.is_finite() {
                return order_vertices_lexicographic(vertices);
            }
            min = min.min(c);
            max = max.max(c);
        }
    }

    if min.total_cmp(&max).is_eq() {
        return if dedup_quantized {
            // A zero-width Hilbert domain has only one distinct point.
            vertices.into_iter().take(1).collect()
        } else {
            order_vertices_lexicographic(vertices)
        };
    }

    let Ok(bounds) = CoordinateRange::try_new(min, max) else {
        return order_vertices_lexicographic(vertices);
    };

    // Quantize all coordinates and compute Hilbert indices in one
    // proof-carrying pass. `hilbert_quantize_batch_in_range` validates the
    // index width and quantization scale once, clamps every coordinate into
    // the bit-depth grid, and returns a batch whose indices are infallible, so
    // no per-coordinate range rescan is repeated here.
    let Ok(batch) = hilbert_quantize_batch_in_range(&vertices, bounds, bits_per_coord, |vertex| {
        *vertex.point().coords()
    }) else {
        // On quantization error, fall back to true lexicographic ordering.
        return order_vertices_lexicographic(vertices);
    };

    let (indices, quantized) = batch.into_indices_and_coordinates();
    if vertices.len() != quantized.len() || vertices.len() != indices.len() {
        return order_vertices_lexicographic(vertices);
    }

    // Pair indices with vertices, quantized coords, and input indices.
    let mut keyed: Vec<HilbertSortKey<U, D>> = vertices
        .into_iter()
        .zip(quantized)
        .zip(indices)
        .enumerate()
        .map(|(input_index, ((vertex, q), idx))| (idx, q, vertex, input_index))
        .collect();

    keyed.sort_by(
        |(a_idx, a_q, a_vertex, a_in), (b_idx, b_q, b_vertex, b_in)| {
            a_idx
                .cmp(b_idx)
                .then_with(|| a_q.cmp(b_q))
                .then_with(|| compare_vertices_by_coordinates(a_vertex, b_vertex))
                .then_with(|| a_in.cmp(b_in))
        },
    );

    if dedup_quantized {
        // Deduplicate at quantization resolution in a single linear sweep.
        // Because vertices sharing the same quantized cell are now adjacent
        // after sorting, we can eliminate duplicates without re-quantizing.
        let input_len = keyed.len();
        let mut prev_q: Option<[u32; D]> = None;
        let mut deduped = Vec::with_capacity(input_len);

        for (_, q, vertex, _) in keyed {
            if prev_q == Some(q) {
                continue;
            }
            prev_q = Some(q);
            deduped.push(vertex);
        }

        let removed = input_len - deduped.len();
        if removed > 0 {
            tracing::debug!(
                "Hilbert-sort dedup removed {removed} vertices (quantized at {bits_per_coord} bits/coord)"
            );
        }

        deduped
    } else {
        keyed.into_iter().map(|(_, _, v, _)| v).collect()
    }
}

// Most common case: f64 with AdaptiveKernel, no vertex or simplex data.
impl<const D: usize> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D> {
    /// Creates a fluent builder for default `f64` Delaunay triangulations.
    ///
    /// For vertex data or custom kernels, construct
    /// [`DelaunayTriangulationBuilder::new`] directly.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![delaunay::vertex![0.0, 0.0]?, delaunay::vertex![1.0, 0.0]?, delaunay::vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.number_of_vertices(), 3);
    /// # Ok(())
    /// # }
    /// ```
    pub fn builder(vertices: &[Vertex<(), D>]) -> DelaunayTriangulationBuilder<'_, (), D> {
        DelaunayTriangulationBuilder::new(vertices)
    }
}

// =============================================================================
// CONSTRUCTION (Requires f64 Coordinate Storage)
// =============================================================================
//
// Batch builder backends, incremental insertion, preprocessing, Hilbert ordering,
// spatial hashing, and deduplication operate on f64-backed vertices.

/// Unpublished workspace for batch construction before Level 5 certification.
///
/// The workspace owns a Levels 1–4 [`Triangulation`] plus construction-only
/// caches and repair scheduling state. Keeping these fields outside
/// [`DelaunayTriangulation`] prevents deferred Delaunay repair from placing a
/// merely realized value inside the Levels 1–5 public owner.
#[derive(Clone, Debug)]
struct DelaunayBatchWorkspace<K, U, V, const D: usize> {
    tri: Triangulation<K, U, V, D>,
    insertion_state: DelaunayInsertionState,
    spatial_index: Option<HashGridIndex<D>>,
    euclidean_report_domain: EuclideanDelaunayReportDomain,
    delaunay_certificate: Option<DelaunayLevelFiveCertificate<D>>,
}

impl<K, U, V, const D: usize> DelaunayBatchWorkspace<K, U, V, D>
where
    K: ExactPredicates<D>,
    U: DataType,
    V: DataType,
{
    /// Starts batch work from the validated initial simplex.
    fn try_from_initial_simplex(
        tds: Tds<U, V, D>,
        kernel: K,
        topology_guarantee: TopologyGuarantee,
    ) -> Result<Self, DelaunayTriangulationConstructionError> {
        // `build_initial_simplex` publishes a Levels 1–2 TDS. The generic
        // builder owns the Levels 3–4 promotion; later insertions remain
        // private transactional mutations on that proof-bearing owner.
        let tri = TriangulationBuilder::new(tds, kernel)
            .topology_guarantee(topology_guarantee)
            .construction_provenance(TopologyConstructionProvenance::EuclideanDelaunayInsertion)
            .build()
            .map_err(|failure| Self::map_triangulation_builder_error(failure.into_reason()))?;

        Ok(Self {
            tri,
            insertion_state: DelaunayInsertionState::new(),
            spatial_index: None,
            euclidean_report_domain: EuclideanDelaunayReportDomain::CompletePointSet,
            delaunay_certificate: None,
        })
    }

    /// Proves Level 5 for retry selection and retains publication-compatible evidence.
    fn certify_for_publication(&mut self) -> Result<(), DelaunayTriangulationValidationError> {
        self.delaunay_certificate = Some(certify_level_five_for_refinement(&self.tri)?);
        Ok(())
    }

    /// Returns whether publication still needs to perform Level 5 certification.
    fn requires_delaunay_certification(&self) -> bool {
        self.delaunay_certificate
            .as_ref()
            .is_none_or(|certificate| !certificate.applies_to(&self.tri))
    }

    /// Consumes a fully checked construction workspace into the Level 5 owner.
    fn try_into_delaunay(
        self,
    ) -> Result<DelaunayTriangulation<K, U, V, D>, DelaunayTriangulationValidationError> {
        let Self {
            tri,
            insertion_state,
            spatial_index,
            euclidean_report_domain,
            delaunay_certificate,
        } = self;
        let draft = DelaunayTriangulationDraft::from_parts(
            tri,
            insertion_state,
            spatial_index,
            euclidean_report_domain,
        );
        draft
            .try_into_delaunay_with_certificate(delaunay_certificate.as_ref())
            .map_err(RefinementError::into_reason)
    }

    /// Consumes the workspace into its proof-bearing Levels 1–4 owner.
    fn into_triangulation(self) -> Triangulation<K, U, V, D> {
        self.tri
    }

    /// Translates the generic builder's proof-layer failure into the established
    /// batch-construction error taxonomy without flattening typed sources.
    fn map_triangulation_builder_error(
        source: TriangulationBuilderError,
    ) -> DelaunayTriangulationConstructionError {
        match source {
            TriangulationBuilderError::ValidationConfiguration { source } => source.into(),
            TriangulationBuilderError::OrientationNormalization { source } => {
                DelaunayTriangulationConstructionError::from(
                    DelaunayTriangulation::<K, U, V, D>::map_orientation_canonicalization_error(
                        *source,
                    ),
                )
            }
            TriangulationBuilderError::StructuralValidation { source } => {
                TriangulationConstructionError::FinalTopologyValidation {
                    context: FinalTopologyValidationContext::ConstructionFinalize,
                    source: Box::new(InvariantError::Tds { source: *source }),
                }
                .into()
            }
            TriangulationBuilderError::TopologyValidation { source } => {
                TriangulationConstructionError::FinalTopologyValidation {
                    context: FinalTopologyValidationContext::ConstructionFinalize,
                    source,
                }
                .into()
            }
            TriangulationBuilderError::GeometricNondegeneracy { source }
            | TriangulationBuilderError::RealizationValidation { source } => {
                DelaunayTriangulationConstructionError::Triangulation {
                    source: DelaunayConstructionFailure::FinalRealizationValidation {
                        source: *source,
                    },
                }
            }
        }
    }

    /// Clears the construction-only point-location hint after topology repair.
    const fn invalidate_locate_hint_cache(&mut self) {
        self.insertion_state.last_inserted_simplex = None;
    }
}

/// Test-only constructors for verified empty Delaunay owner fixtures.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::geometry::kernel::Kernel;
    use crate::incremental_builder::DelaunayIncrementalBuilder;
    use crate::topology::traits::GlobalTopology;

    impl<const D: usize> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        /// Creates empty default-kernel storage for bootstrap tests.
        #[must_use]
        pub(crate) fn empty() -> Self {
            Self::with_empty_kernel(AdaptiveKernel::<f64>::new())
        }
    }

    impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D>
    where
        K: ExactPredicates<D>,
        U: DataType,
        V: DataType,
    {
        /// Creates a verified empty owner with a caller-selected kernel.
        #[must_use]
        pub(crate) fn with_empty_kernel(kernel: K) -> Self {
            DelaunayIncrementalBuilder::with_kernel_and_topology_context(
                kernel,
                TopologyGuarantee::DEFAULT,
                GlobalTopology::DEFAULT,
            )
            .finish()
            .map_err(RefinementError::into_reason)
            .expect("the empty Delaunay complex is valid")
        }

        /// Creates a verified empty owner with a kernel and topology guarantee.
        #[must_use]
        pub(crate) fn with_empty_kernel_and_topology_guarantee(
            kernel: K,
            topology_guarantee: TopologyGuarantee,
        ) -> Self {
            DelaunayIncrementalBuilder::with_kernel_and_topology_context(
                kernel,
                topology_guarantee,
                GlobalTopology::DEFAULT,
            )
            .finish()
            .map_err(RefinementError::into_reason)
            .expect("the empty Delaunay complex is valid")
        }
    }

    impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D>
    where
        K: Kernel<D, Scalar = f64>,
    {
        /// Forges unverified empty storage for deliberately malformed test fixtures.
        ///
        /// Normal empty fixtures must use [`DelaunayIncrementalBuilder`] and publish
        /// the valid empty complex. This escape hatch exists only for tests that
        /// intentionally assemble invalid or lower-layer state.
        pub(crate) fn new_unverified_for_test_with_kernel_and_topology_context(
            kernel: K,
            topology_guarantee: TopologyGuarantee,
            global_topology: GlobalTopology<D>,
        ) -> Self {
            let duplicate_tolerance = default_duplicate_tolerance();

            Self {
                tri: Triangulation {
                    kernel,
                    tds: Tds::empty(),
                    global_topology,
                    validation_policy: topology_guarantee.default_validation_policy(),
                    topology_guarantee,
                    topology_construction_provenance: TopologyConstructionProvenance::Unproven,
                },
                insertion_state: DelaunayInsertionState::new(),
                spatial_index: HashGridIndex::try_new(duplicate_tolerance).ok(),
                euclidean_report_domain: if global_topology.is_euclidean() {
                    EuclideanDelaunayReportDomain::CompletePointSet
                } else {
                    EuclideanDelaunayReportDomain::Unproven
                },
            }
        }
    }
}

impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D>
where
    K: ExactPredicates<D>,
    U: DataType,
    V: DataType,
{
    /// Retries batch construction with deterministic shuffles so retryable
    /// degeneracies can be escaped reproducibly.
    #[expect(
        clippy::too_many_lines,
        reason = "construction retry flow keeps seed selection, validation, and diagnostics together"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "retry construction keeps its existing policy inputs explicit across attempts"
    )]
    fn build_with_shuffled_retries(
        kernel: &K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        attempts: NonZeroUsize,
        base_seed: Option<u64>,
        grid_cell_size: Option<f64>,
        final_delaunay: FinalDelaunayEnforcement,
        insertion_policy: InsertionConstructionPolicy,
    ) -> Result<DelaunayBatchWorkspace<K, U, V, D>, DelaunayTriangulationConstructionError> {
        let base_seed = base_seed.unwrap_or_else(|| Self::construction_shuffle_seed(vertices));
        let enforce_final_delaunay = final_delaunay.enforces_final_delaunay();

        #[cfg(debug_assertions)]
        let log_shuffle = env::var_os("DELAUNAY_DEBUG_SHUFFLE").is_some();

        #[cfg(debug_assertions)]
        if log_shuffle {
            tracing::debug!(
                base_seed,
                attempts = attempts.get(),
                vertex_count = vertices.len(),
                "build_with_shuffled_retries: starting"
            );
        }

        // Attempt 0: original order, no extra perturbation salt.
        log_construction_retry_result(0, None, 0_u64, "started", None, None);
        let mut last_failure = match Self::build_with_kernel_inner_seeded(
            <K as Clone>::clone(kernel),
            vertices,
            topology_guarantee,
            0_u64,
            grid_cell_size,
            final_delaunay,
            insertion_policy,
        ) {
            Ok(mut workspace) => {
                if !enforce_final_delaunay {
                    log_construction_retry_result(0, None, 0_u64, "succeeded", None, None);
                    return Ok(workspace);
                }
                match workspace.certify_for_publication() {
                    Ok(()) => {
                        log_construction_retry_result(0, None, 0_u64, "succeeded", None, None);
                        return Ok(workspace);
                    }
                    Err(source) if is_non_retryable_delaunay_certification_error(&source) => {
                        let err = Self::map_final_delaunay_validation_error(source);
                        let err_string = err.to_string();
                        log_construction_retry_result(
                            0,
                            None,
                            0_u64,
                            "failed",
                            Some(&err_string),
                            None,
                        );
                        return Err(err);
                    }
                    Err(source) => DelaunayConstructionRetryFailure::DelaunayValidation {
                        source: Box::new(source),
                    },
                }
            }
            Err(err) => {
                let err_string = err.to_string();
                if Self::is_non_retryable_construction_error(&err) {
                    log_construction_retry_result(
                        0,
                        None,
                        0_u64,
                        "failed",
                        Some(&err_string),
                        None,
                    );
                    return Err(err);
                }
                DelaunayConstructionRetryFailure::Construction {
                    source: Box::new(err),
                }
            }
        };
        let mut last_error = last_failure.to_string();

        #[cfg(debug_assertions)]
        if log_shuffle {
            tracing::debug!(
                attempt = 0,
                perturbation_seed = 0_u64,
                last_error = %last_error,
                "build_with_shuffled_retries: initial attempt failed: {last_error}"
            );
        }
        log_construction_retry_result(0, None, 0_u64, "failed", Some(&last_error), None);

        // Shuffled retries (total iterations: attempts shuffled).
        for attempt in 1..=attempts.get() {
            let mut shuffled = vertices.to_vec();

            let mut attempt_seed =
                base_seed.wrapping_add((attempt as u64).wrapping_mul(DELAUNAY_SHUFFLE_SEED_SALT));
            if attempt_seed == 0 {
                attempt_seed = 1;
            }

            Self::shuffle_vertices(&mut shuffled, attempt_seed);

            // Vary the deterministic perturbation pattern across retry attempts.
            let perturbation_seed = attempt_seed ^ 0xD1B5_4A32_D192_ED03;

            #[cfg(debug_assertions)]
            if log_shuffle {
                tracing::debug!(
                    attempt,
                    attempt_seed,
                    perturbation_seed,
                    "build_with_shuffled_retries: shuffled attempt starting"
                );
            }
            log_construction_retry_start(attempt, attempt_seed, perturbation_seed);

            match Self::build_with_kernel_inner_seeded(
                <K as Clone>::clone(kernel),
                &shuffled,
                topology_guarantee,
                perturbation_seed,
                grid_cell_size,
                final_delaunay,
                insertion_policy,
            ) {
                Ok(mut workspace) => {
                    if !enforce_final_delaunay {
                        log_construction_retry_result(
                            attempt,
                            Some(attempt_seed),
                            perturbation_seed,
                            "succeeded",
                            None,
                            None,
                        );
                        return Ok(workspace);
                    }
                    match workspace.certify_for_publication() {
                        Ok(()) => {
                            log_construction_retry_result(
                                attempt,
                                Some(attempt_seed),
                                perturbation_seed,
                                "succeeded",
                                None,
                                None,
                            );
                            return Ok(workspace);
                        }
                        Err(source) => {
                            if is_non_retryable_delaunay_certification_error(&source) {
                                let err = Self::map_final_delaunay_validation_error(source);
                                let err_string = err.to_string();
                                log_construction_retry_result(
                                    attempt,
                                    Some(attempt_seed),
                                    perturbation_seed,
                                    "failed",
                                    Some(&err_string),
                                    None,
                                );
                                return Err(err);
                            }
                            last_failure = DelaunayConstructionRetryFailure::DelaunayValidation {
                                source: Box::new(source),
                            };
                            last_error = last_failure.to_string();
                        }
                    }
                }
                Err(err) => {
                    let err_string = err.to_string();
                    if Self::is_non_retryable_construction_error(&err) {
                        log_construction_retry_result(
                            attempt,
                            Some(attempt_seed),
                            perturbation_seed,
                            "failed",
                            Some(&err_string),
                            None,
                        );
                        return Err(err);
                    }
                    last_failure = DelaunayConstructionRetryFailure::Construction {
                        source: Box::new(err),
                    };
                    last_error = last_failure.to_string();
                }
            }

            #[cfg(debug_assertions)]
            if log_shuffle {
                tracing::debug!(
                    attempt,
                    attempt_seed,
                    perturbation_seed,
                    last_error = %last_error,
                    "build_with_shuffled_retries: attempt failed: {last_error}"
                );
            }
            log_construction_retry_result(
                attempt,
                Some(attempt_seed),
                perturbation_seed,
                "failed",
                Some(&last_error),
                None,
            );
        }

        // Treat persistent construction failures or Delaunay violations as hard construction
        // errors so callers can deterministically reject.
        Err(DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::ShuffledRetryExhausted {
                attempt_count: attempts.get().saturating_add(1),
                source: Box::new(last_failure),
            },
        })
    }

    /// Mirrors shuffled retry construction while preserving per-attempt
    /// statistics for callers that need skip and retry diagnostics.
    #[expect(
        clippy::too_many_lines,
        reason = "statistics variant mirrors construction retry flow for comparable diagnostics"
    )]
    #[expect(
        clippy::result_large_err,
        reason = "Internal helper propagates public by-value construction-statistics error type"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "statistics retries mirror the explicit policy inputs of ordinary retries"
    )]
    fn build_shuffled_with_statistics(
        kernel: &K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        attempts: NonZeroUsize,
        base_seed: Option<u64>,
        grid_cell_size: Option<f64>,
        final_delaunay: FinalDelaunayEnforcement,
        insertion_policy: InsertionConstructionPolicy,
    ) -> Result<
        (DelaunayBatchWorkspace<K, U, V, D>, ConstructionStatistics),
        DelaunayTriangulationConstructionErrorWithStatistics,
    > {
        let base_seed = base_seed.unwrap_or_else(|| Self::construction_shuffle_seed(vertices));
        let enforce_final_delaunay = final_delaunay.enforces_final_delaunay();

        #[cfg(debug_assertions)]
        let log_shuffle = env::var_os("DELAUNAY_DEBUG_SHUFFLE").is_some();

        #[cfg(debug_assertions)]
        if log_shuffle {
            tracing::debug!(
                base_seed,
                attempts = attempts.get(),
                vertex_count = vertices.len(),
                "build_shuffled_with_statistics: starting"
            );
        }

        let mut last_stats: Option<ConstructionStatistics> = None;
        let mut aggregate_stats = ConstructionStatistics::default();

        // Attempt 0: original order, no extra perturbation salt.
        log_construction_retry_result(0, None, 0_u64, "started", None, None);
        let mut last_failure = match Self::build_seeded_with_statistics(
            <K as Clone>::clone(kernel),
            vertices,
            topology_guarantee,
            0_u64,
            grid_cell_size,
            final_delaunay,
            insertion_policy,
        ) {
            Ok((mut workspace, mut stats)) => {
                if !enforce_final_delaunay {
                    aggregate_stats.merge_from(&stats);
                    log_construction_retry_result(0, None, 0_u64, "succeeded", None, Some(&stats));
                    return Ok((workspace, aggregate_stats));
                }
                let delaunay_started = Instant::now();
                let delaunay_result = workspace.certify_for_publication();
                stats
                    .telemetry
                    .record_construction_final_delaunay_validation_timing(
                        duration_nanos_saturating(delaunay_started.elapsed()),
                    );
                match delaunay_result {
                    Ok(()) => {
                        aggregate_stats.merge_from(&stats);
                        log_construction_retry_result(
                            0,
                            None,
                            0_u64,
                            "succeeded",
                            None,
                            Some(&stats),
                        );
                        return Ok((workspace, aggregate_stats));
                    }
                    Err(err) => {
                        aggregate_stats.merge_from(&stats);
                        last_stats.replace(stats);
                        if is_non_retryable_delaunay_certification_error(&err) {
                            let error = Self::map_final_delaunay_validation_error(err);
                            let last_error = error.to_string();
                            log_construction_retry_result(
                                0,
                                None,
                                0_u64,
                                "failed",
                                Some(&last_error),
                                last_stats.as_ref(),
                            );
                            return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                                error,
                                statistics: aggregate_stats,
                            });
                        }
                        DelaunayConstructionRetryFailure::DelaunayValidation {
                            source: Box::new(err),
                        }
                    }
                }
            }
            Err(err) => {
                let DelaunayTriangulationConstructionErrorWithStatistics { error, statistics } =
                    err;
                aggregate_stats.merge_from(&statistics);
                if Self::is_non_retryable_construction_error(&error) {
                    let last_error = error.to_string();
                    log_construction_retry_result(
                        0,
                        None,
                        0_u64,
                        "failed",
                        Some(&last_error),
                        Some(&statistics),
                    );
                    return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                        error,
                        statistics: aggregate_stats,
                    });
                }
                last_stats.replace(statistics);
                DelaunayConstructionRetryFailure::Construction {
                    source: Box::new(error),
                }
            }
        };
        let mut last_error = last_failure.to_string();

        #[cfg(debug_assertions)]
        if log_shuffle {
            tracing::debug!(
                attempt = 0,
                perturbation_seed = 0_u64,
                last_error = %last_error,
                "build_shuffled_with_statistics: initial attempt failed: {last_error}"
            );
        }
        log_construction_retry_result(
            0,
            None,
            0_u64,
            "failed",
            Some(&last_error),
            last_stats.as_ref(),
        );

        // Shuffled retries (total iterations: attempts shuffled).
        for attempt in 1..=attempts.get() {
            let mut shuffled = vertices.to_vec();

            let mut attempt_seed =
                base_seed.wrapping_add((attempt as u64).wrapping_mul(DELAUNAY_SHUFFLE_SEED_SALT));
            if attempt_seed == 0 {
                attempt_seed = 1;
            }

            Self::shuffle_vertices(&mut shuffled, attempt_seed);

            // Vary the deterministic perturbation pattern across retry attempts.
            let perturbation_seed = attempt_seed ^ 0xD1B5_4A32_D192_ED03;

            #[cfg(debug_assertions)]
            if log_shuffle {
                tracing::debug!(
                    attempt,
                    attempt_seed,
                    perturbation_seed,
                    "build_shuffled_with_statistics: shuffled attempt starting"
                );
            }
            log_construction_retry_start(attempt, attempt_seed, perturbation_seed);

            match Self::build_seeded_with_statistics(
                <K as Clone>::clone(kernel),
                &shuffled,
                topology_guarantee,
                perturbation_seed,
                grid_cell_size,
                final_delaunay,
                insertion_policy,
            ) {
                Ok((mut workspace, mut stats)) => {
                    if !enforce_final_delaunay {
                        aggregate_stats.merge_from(&stats);
                        log_construction_retry_result(
                            attempt,
                            Some(attempt_seed),
                            perturbation_seed,
                            "succeeded",
                            None,
                            Some(&stats),
                        );
                        return Ok((workspace, aggregate_stats));
                    }
                    let delaunay_started = Instant::now();
                    let delaunay_result = workspace.certify_for_publication();
                    stats
                        .telemetry
                        .record_construction_final_delaunay_validation_timing(
                            duration_nanos_saturating(delaunay_started.elapsed()),
                        );
                    match delaunay_result {
                        Ok(()) => {
                            aggregate_stats.merge_from(&stats);
                            log_construction_retry_result(
                                attempt,
                                Some(attempt_seed),
                                perturbation_seed,
                                "succeeded",
                                None,
                                Some(&stats),
                            );
                            return Ok((workspace, aggregate_stats));
                        }
                        Err(err) => {
                            aggregate_stats.merge_from(&stats);
                            last_stats.replace(stats);
                            if is_non_retryable_delaunay_certification_error(&err) {
                                let error = Self::map_final_delaunay_validation_error(err);
                                let last_error = error.to_string();
                                log_construction_retry_result(
                                    attempt,
                                    Some(attempt_seed),
                                    perturbation_seed,
                                    "failed",
                                    Some(&last_error),
                                    last_stats.as_ref(),
                                );
                                return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                                    error,
                                    statistics: aggregate_stats,
                                });
                            }
                            last_failure = DelaunayConstructionRetryFailure::DelaunayValidation {
                                source: Box::new(err),
                            };
                            last_error = last_failure.to_string();
                        }
                    }
                }
                Err(err) => {
                    let DelaunayTriangulationConstructionErrorWithStatistics { error, statistics } =
                        err;
                    aggregate_stats.merge_from(&statistics);
                    if Self::is_non_retryable_construction_error(&error) {
                        let last_error = error.to_string();
                        log_construction_retry_result(
                            attempt,
                            Some(attempt_seed),
                            perturbation_seed,
                            "failed",
                            Some(&last_error),
                            Some(&statistics),
                        );
                        return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                            error,
                            statistics: aggregate_stats,
                        });
                    }
                    last_stats.replace(statistics);
                    last_failure = DelaunayConstructionRetryFailure::Construction {
                        source: Box::new(error),
                    };
                    last_error = last_failure.to_string();
                }
            }

            #[cfg(debug_assertions)]
            if log_shuffle {
                tracing::debug!(
                    attempt,
                    attempt_seed,
                    perturbation_seed,
                    last_error = %last_error,
                    "build_shuffled_with_statistics: attempt failed: {last_error}"
                );
            }
            log_construction_retry_result(
                attempt,
                Some(attempt_seed),
                perturbation_seed,
                "failed",
                Some(&last_error),
                last_stats.as_ref(),
            );
        }

        // Treat persistent construction failures or Delaunay violations as hard construction
        // errors so callers can deterministically reject.
        Err(DelaunayTriangulationConstructionErrorWithStatistics {
            error: DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::ShuffledRetryExhausted {
                    attempt_count: attempts.get().saturating_add(1),
                    source: Box::new(last_failure),
                },
            },
            statistics: aggregate_stats,
        })
    }

    /// Runs batch construction without statistics while preserving the same
    /// final validation path as the statistics variant.
    fn build_with_kernel_inner(
        kernel: K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        grid_cell_size: Option<f64>,
        final_delaunay: FinalDelaunayEnforcement,
        insertion_policy: InsertionConstructionPolicy,
    ) -> Result<DelaunayBatchWorkspace<K, U, V, D>, DelaunayTriangulationConstructionError> {
        Self::build_with_kernel_inner_seeded(
            kernel,
            vertices,
            topology_guarantee,
            0,
            grid_cell_size,
            final_delaunay,
            insertion_policy,
        )
    }

    /// Runs batch construction with aggregate statistics without changing the
    /// construction algorithm itself.
    #[expect(
        clippy::result_large_err,
        reason = "Internal helper propagates public by-value construction-statistics error type"
    )]
    fn build_batch_with_statistics(
        kernel: K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        grid_cell_size: Option<f64>,
        final_delaunay: FinalDelaunayEnforcement,
        insertion_policy: InsertionConstructionPolicy,
    ) -> Result<
        (DelaunayBatchWorkspace<K, U, V, D>, ConstructionStatistics),
        DelaunayTriangulationConstructionErrorWithStatistics,
    > {
        Self::build_seeded_with_statistics(
            kernel,
            vertices,
            topology_guarantee,
            0,
            grid_cell_size,
            final_delaunay,
            insertion_policy,
        )
    }

    /// Implements the seeded batch-construction core so retry and statistics
    /// entry points share perturbation behavior.
    #[expect(
        clippy::result_large_err,
        reason = "Internal helper propagates public by-value construction-statistics error type"
    )]
    fn build_seeded_with_statistics(
        kernel: K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        perturbation_seed: u64,
        grid_cell_size: Option<f64>,
        final_delaunay: FinalDelaunayEnforcement,
        insertion_policy: InsertionConstructionPolicy,
    ) -> Result<
        (DelaunayBatchWorkspace<K, U, V, D>, ConstructionStatistics),
        DelaunayTriangulationConstructionErrorWithStatistics,
    > {
        let batch_repair_policy = final_delaunay.batch_repair_policy();
        let use_global_repair_fallback = final_delaunay.use_global_repair_fallback();

        if vertices.len() < D + 1 {
            return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                error: TriangulationConstructionError::InsufficientVertices {
                    dimension: D,
                    source: SimplexValidationError::VertexCountMismatch {
                        actual: vertices.len(),
                        expected: D + 1,
                        dimension: D,
                    },
                }
                .into(),
                statistics: ConstructionStatistics::default(),
            });
        }

        // Build initial simplex directly (no Bowyer-Watson)
        let initial_vertices = &vertices[..=D];
        let tds = Triangulation::<K, U, V, D>::build_initial_simplex(initial_vertices).map_err(
            |error| DelaunayTriangulationConstructionErrorWithStatistics {
                error: error.into(),
                statistics: ConstructionStatistics::default(),
            },
        )?;

        let mut dt =
            DelaunayBatchWorkspace::try_from_initial_simplex(tds, kernel, topology_guarantee)
                .map_err(
                    |error| DelaunayTriangulationConstructionErrorWithStatistics {
                        error,
                        statistics: ConstructionStatistics::default(),
                    },
                )?;

        // During batch construction, use suspicion-driven validation instead of
        // per-insertion validation.  Running a full O(simplices) topology check after
        // every insertion is prohibitively expensive at scale (O(n²) total).  The
        // OnSuspicion policy only validates when the insertion logic itself flags a
        // potential issue (e.g. after rollback/retry).  A comprehensive post-
        // construction validation in finalize_bulk_construction catches any issues
        // that slip through.
        //
        // A caller-selected policy is honored during construction. Otherwise,
        // PL-manifold construction uses suspicion-triggered global audits while
        // mandatory scoped postconditions run for every insertion.
        let original_validation_policy = dt.tri.validation_policy;
        dt.tri.validation_policy = insertion_policy.validation_policy.unwrap_or_else(|| {
            if dt.tri.topology_guarantee.requires_ridge_links() {
                ValidationPolicy::OnSuspicion
            } else {
                ValidationPolicy::DebugOnly
            }
        });

        // Disable maybe_repair_after_insertion during bulk construction: its full pipeline
        // (multi-pass repair + topology validation + heuristic rebuild) is too expensive
        // per insertion.  Instead, insert_remaining_vertices_seeded accumulates the local
        // frontier touched by successful insertions and calls repair_delaunay_local_single_pass
        // at the requested cadence (no topology check, no heuristic rebuild, soft-fail on
        // non-convergence for D≥4).  Soft-failed repair frontiers are retained for the final
        // seeded repair in finalize_bulk_construction.
        let original_repair_policy = dt.insertion_state.delaunay_repair_policy;
        dt.insertion_state.delaunay_repair_policy = DelaunayRepairPolicy::Never;
        dt.insertion_state.use_global_repair_fallback = use_global_repair_fallback;

        let mut stats = ConstructionStatistics::default();
        let simplex_stats = InsertionStatistics {
            attempts: 1,
            ..InsertionStatistics::default()
        };
        for _ in 0..=D {
            stats.record_insertion(&simplex_stats);
        }

        let mut soft_fail_seeds = SimplexKeyBuffer::new();
        let mut pending_repair_seeds = SimplexKeyBuffer::new();
        let insert_loop_started = Instant::now();
        let insert_result = dt.insert_remaining_vertices_seeded(
            vertices,
            perturbation_seed,
            grid_cell_size,
            batch_repair_policy,
            insertion_policy.retry_degenerate_realization,
            Some(&mut stats),
            &mut pending_repair_seeds,
            &mut soft_fail_seeds,
        );
        stats
            .telemetry
            .record_construction_insert_loop_timing(duration_nanos_saturating(
                insert_loop_started.elapsed(),
            ));
        if let Err(error) = insert_result {
            return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                error,
                statistics: stats,
            });
        }

        let finalize_started = Instant::now();
        let finalize_result = dt.finalize_bulk_construction(
            original_validation_policy,
            original_repair_policy,
            final_delaunay,
            &pending_repair_seeds,
            &soft_fail_seeds,
            Some(&mut stats.telemetry),
        );
        stats
            .telemetry
            .record_construction_finalize_timing(duration_nanos_saturating(
                finalize_started.elapsed(),
            ));
        if let Err(error) = finalize_result {
            return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                error,
                statistics: stats,
            });
        }

        Ok((dt, stats))
    }

    /// Implements the non-statistics seeded construction core for callers that
    /// only need the triangulation.
    fn build_with_kernel_inner_seeded(
        kernel: K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        perturbation_seed: u64,
        grid_cell_size: Option<f64>,
        final_delaunay: FinalDelaunayEnforcement,
        insertion_policy: InsertionConstructionPolicy,
    ) -> Result<DelaunayBatchWorkspace<K, U, V, D>, DelaunayTriangulationConstructionError> {
        let batch_repair_policy = final_delaunay.batch_repair_policy();
        let use_global_repair_fallback = final_delaunay.use_global_repair_fallback();

        if vertices.len() < D + 1 {
            return Err(TriangulationConstructionError::InsufficientVertices {
                dimension: D,
                source: SimplexValidationError::VertexCountMismatch {
                    actual: vertices.len(),
                    expected: D + 1,
                    dimension: D,
                },
            }
            .into());
        }

        // Build initial simplex directly (no Bowyer-Watson)
        let initial_vertices = &vertices[..=D];
        let tds = Triangulation::<K, U, V, D>::build_initial_simplex(initial_vertices)?;

        let mut dt =
            DelaunayBatchWorkspace::try_from_initial_simplex(tds, kernel, topology_guarantee)?;

        // During batch construction, use suspicion-driven validation instead of
        // per-insertion validation (see _with_construction_statistics variant for
        // rationale: O(n²) avoidance + post-construction validation fallback).
        //
        // A caller-selected policy is honored during construction. Otherwise,
        // PL-manifold construction uses suspicion-triggered global audits while
        // mandatory scoped postconditions run for every insertion.
        let original_validation_policy = dt.tri.validation_policy;
        dt.tri.validation_policy = insertion_policy.validation_policy.unwrap_or_else(|| {
            if dt.tri.topology_guarantee.requires_ridge_links() {
                ValidationPolicy::OnSuspicion
            } else {
                ValidationPolicy::DebugOnly
            }
        });

        // See the _with_construction_statistics variant for the repair policy rationale.
        let original_repair_policy = dt.insertion_state.delaunay_repair_policy;
        dt.insertion_state.delaunay_repair_policy = DelaunayRepairPolicy::Never;
        dt.insertion_state.use_global_repair_fallback = use_global_repair_fallback;
        let mut soft_fail_seeds = SimplexKeyBuffer::new();
        let mut pending_repair_seeds = SimplexKeyBuffer::new();
        dt.insert_remaining_vertices_seeded(
            vertices,
            perturbation_seed,
            grid_cell_size,
            batch_repair_policy,
            insertion_policy.retry_degenerate_realization,
            None,
            &mut pending_repair_seeds,
            &mut soft_fail_seeds,
        )?;
        dt.finalize_bulk_construction(
            original_validation_policy,
            original_repair_policy,
            final_delaunay,
            &pending_repair_seeds,
            &soft_fail_seeds,
            None,
        )?;

        Ok(dt)
    }
}

impl<K, U, V, const D: usize> DelaunayBatchWorkspace<K, U, V, D>
where
    K: ExactPredicates<D>,
    U: DataType,
    V: DataType,
{
    /// Delegates the shared retry classification without duplicating policy.
    const fn can_soft_fail(error: &DelaunayRepairError) -> bool {
        DelaunayTriangulation::<K, U, V, D>::can_soft_fail(error)
    }

    /// Preserves the established typed mapping for a hard local-repair failure.
    fn map_hard_repair_error(
        insertion_index: usize,
        error: DelaunayRepairError,
    ) -> DelaunayTriangulationConstructionError {
        DelaunayTriangulation::<K, U, V, D>::map_hard_repair_error(insertion_index, error)
    }

    /// Preserves the established typed mapping for final repair failures.
    fn map_completion_repair_error(
        error: DelaunayRepairError,
    ) -> DelaunayTriangulationConstructionError {
        DelaunayTriangulation::<K, U, V, D>::map_completion_repair_error(error)
    }

    /// Preserves the established typed mapping for orientation repair failures.
    fn map_orientation_canonicalization_error(
        error: InsertionError,
    ) -> TriangulationConstructionError {
        DelaunayTriangulation::<K, U, V, D>::map_orientation_canonicalization_error(error)
    }

    /// Preserves the established typed mapping for insertion failures.
    fn map_insertion_error(error: InsertionError) -> TriangulationConstructionError {
        DelaunayTriangulation::<K, U, V, D>::map_insertion_error(error)
    }

    /// Records successful local-repair telemetry in one place so the repair loop
    /// stays focused on control flow.
    fn record_successful_local_repair_telemetry(
        telemetry: &mut ConstructionTelemetry,
        index: usize,
        trigger: BatchLocalRepairTrigger,
        seed_simplices_len: usize,
        repair_elapsed: Duration,
        phase_timing: &LocalRepairPhaseTiming,
        stats: &DelaunayRepairStats,
    ) {
        telemetry.record_local_repair_work(
            stats.facets_checked,
            stats.flips_performed,
            stats.max_queue_len,
        );
        telemetry.record_local_repair_sample(LocalRepairSample {
            index,
            trigger,
            seed_simplices: seed_simplices_len,
            elapsed_nanos: duration_nanos_saturating(repair_elapsed),
            items_checked: stats.facets_checked,
            flips_performed: stats.flips_performed,
            max_queue_len: stats.max_queue_len,
            facet_nanos: phase_timing.attempt_facet_nanos,
            ridge_nanos: phase_timing.attempt_ridge_nanos,
            postcondition_nanos: phase_timing.postcondition_nanos,
        });
    }

    /// Records timing and frontier telemetry for one local-repair attempt.
    fn record_local_repair_attempt_telemetry(
        telemetry: &mut ConstructionTelemetry,
        repair_elapsed: Duration,
        phase_timing: &LocalRepairPhaseTiming,
        seed_simplices_len: usize,
        trigger: BatchLocalRepairTrigger,
    ) {
        telemetry.record_local_repair_timing(duration_nanos_saturating(repair_elapsed));
        telemetry.record_local_repair_phase_timing(phase_timing);
        telemetry.record_local_repair_frontier(seed_simplices_len, trigger);
    }

    /// Repairs the currently accumulated batch-local seed frontier.
    fn repair_pending_local_seed_simplices(
        &mut self,
        index: usize,
        trigger: BatchLocalRepairTrigger,
        pending_seed_simplices: &mut SimplexKeyBuffer,
        pending_seen: &mut FastHashSet<SimplexKey>,
        soft_fail_seeds: &mut SimplexKeyBuffer,
        mut construction_telemetry: Option<&mut ConstructionTelemetry>,
    ) -> Result<(), DelaunayTriangulationConstructionError> {
        retain_live_simplex_seeds(&self.tri.tds, pending_seed_simplices, pending_seen);
        if pending_seed_simplices.is_empty() {
            return Ok(());
        }

        let seed_simplices_len = pending_seed_simplices.len();
        let max_flips = local_repair_flip_budget::<D>(seed_simplices_len);
        let trace_repair = batch_repair_trace_enabled();
        let mut phase_timing = LocalRepairPhaseTiming::default();
        if trace_repair {
            tracing::debug!(
                idx = index,
                seed_simplices = seed_simplices_len,
                max_flips,
                trigger = ?trigger,
                "bulk batch repair: starting local repair"
            );
        }
        let collect_telemetry = construction_telemetry.is_some();
        let repair_started = (collect_telemetry || trace_repair).then(Instant::now);

        let repair_result = {
            self.invalidate_locate_hint_cache();
            let (tds, kernel) = (&mut self.tri.tds, &self.tri.kernel);
            let timing = if collect_telemetry {
                Some(&mut phase_timing)
            } else {
                None
            };
            repair_delaunay_local_single_pass_timed(
                tds,
                kernel,
                pending_seed_simplices,
                max_flips,
                timing,
            )
        };
        let repair_elapsed = repair_started.map(|started| started.elapsed());
        if let Some(telemetry) = construction_telemetry.as_mut() {
            Self::record_local_repair_attempt_telemetry(
                telemetry,
                repair_elapsed.unwrap_or_default(),
                &phase_timing,
                seed_simplices_len,
                trigger,
            );
        }

        match repair_result {
            Ok(stats) => {
                if let Some(telemetry) = construction_telemetry.as_mut() {
                    Self::record_successful_local_repair_telemetry(
                        telemetry,
                        index,
                        trigger,
                        seed_simplices_len,
                        repair_elapsed.unwrap_or_default(),
                        &phase_timing,
                        &stats,
                    );
                }
                if trace_repair {
                    tracing::debug!(
                        idx = index,
                        seed_simplices = seed_simplices_len,
                        flips = stats.flips_performed,
                        checked = stats.facets_checked,
                        max_queue = stats.max_queue_len,
                        elapsed = ?repair_elapsed.unwrap_or_default(),
                        "bulk batch repair: local repair succeeded"
                    );
                }
                clear_simplex_seed_set(pending_seed_simplices, pending_seen);
            }
            Err(repair_err) => {
                if trace_repair {
                    tracing::debug!(
                        idx = index,
                        seed_simplices = seed_simplices_len,
                        error = %repair_err,
                        elapsed = ?repair_elapsed.unwrap_or_default(),
                        "bulk batch repair: local repair failed"
                    );
                }
                if !Self::can_soft_fail(&repair_err) {
                    return Err(Self::map_hard_repair_error(index, repair_err));
                }
                tracing::debug!(
                    idx = index,
                    error = %repair_err,
                    seed_simplices = seed_simplices_len,
                    "bulk batch repair: local repair soft-failed; deferring seeds to final repair"
                );
                soft_fail_seeds.extend(pending_seed_simplices.iter().copied());
                clear_simplex_seed_set(pending_seed_simplices, pending_seen);
            }
        }
        Ok(())
    }

    /// Inserts the non-simplex vertices under a fixed perturbation seed so bulk
    /// construction retries are reproducible.
    #[expect(
        clippy::too_many_lines,
        reason = "seeded insertion loop keeps cache repair and retry diagnostics in one flow"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "seeded insertion loop needs batch repair and construction-statistics state"
    )]
    fn insert_remaining_vertices_seeded(
        &mut self,
        vertices: &[Vertex<U, D>],
        perturbation_seed: u64,
        grid_cell_size: Option<f64>,
        batch_repair_policy: DelaunayRepairPolicy,
        retry_degenerate_realization: bool,
        construction_stats: Option<&mut ConstructionStatistics>,
        pending_repair_seeds: &mut SimplexKeyBuffer,
        soft_fail_seeds: &mut SimplexKeyBuffer,
    ) -> Result<(), DelaunayTriangulationConstructionError> {
        let mut grid_index: Option<HashGridIndex<D>> = match grid_cell_size {
            Some(cell_size) => Some(hash_grid_from_validated_cell_size(cell_size)?),
            None => None,
        };
        if let Some(grid) = grid_index.as_mut()
            && !grid.is_usable()
        {
            grid_index = None;
        }

        // Seed the local index from the initial simplex.
        if let Some(grid_index) = grid_index.as_mut() {
            for (vkey, vertex) in self.tri.tds.vertices() {
                grid_index.insert_vertex(vkey, vertex.point().coords());
            }
        }

        let trace_insertion = env::var_os("DELAUNAY_INSERT_TRACE").is_some();
        let mut batch_progress = bulk_progress_every_from_env().map(|progress_every| {
            let initial_simplex_vertices = vertices.len().min(D + 1);
            let started = Instant::now();
            BatchProgressState {
                // The initial simplex is already present when this loop starts, so progress
                // and throughput only count the remaining bulk vertices — the counters live
                // in a "bulk-only" frame, 0…(input_len - (D+1)).
                input_vertices: vertices.len(),
                initial_simplex_vertices,
                bulk_vertices: vertices.len().saturating_sub(initial_simplex_vertices),
                progress_every,
                started,
                last_progress: started,
                last_processed: 0,
            }
        });
        // Bulk-only counters: `inserted_vertices` and `skipped_vertices` track work done
        // inside this loop and sum to `offset + 1` after each iteration, so the logged
        // progress line reads `processed=N/total inserted=I skipped=S` coherently.
        let mut inserted_vertices = 0usize;
        let mut skipped_vertices = 0usize;
        let mut pending_repair_seen: FastHashSet<SimplexKey> =
            pending_repair_seeds.iter().copied().collect();

        match construction_stats {
            None => {
                // Insert remaining vertices incrementally.
                // Retryable geometric degeneracies are retried with perturbation and ultimately skipped
                // (transactional rollback) to keep the triangulation manifold. Duplicate/near-duplicate
                // coordinates are skipped immediately.
                for (offset, vertex) in vertices.iter().skip(D + 1).enumerate() {
                    let index = (D + 1).saturating_add(offset);
                    let uuid = vertex.uuid();
                    let coords = trace_insertion.then(|| vertex_coords_f64(vertex)).flatten();

                    if trace_insertion && let Some(coords) = coords.as_ref() {
                        tracing::debug!(index, %uuid, coords = ?coords, "[bulk] start");
                    }

                    let started = trace_insertion.then(Instant::now);
                    let mut insert = || {
                        // Pass the batch index through to transactional insertion so the
                        // lower-layer retryable-skip trace can point back to this exact
                        // bulk-construction position.
                        self.tri.insert_detailed_with_retry_policy(
                            *vertex,
                            None,
                            self.insertion_state.last_inserted_simplex,
                            perturbation_seed,
                            grid_index.as_mut(),
                            Some(index),
                            InsertionTelemetryMode::CountsOnly,
                            retry_degenerate_realization,
                        )
                    };
                    let insert_result = if trace_insertion {
                        let span = tracing::warn_span!(
                            "bulk_insert",
                            index,
                            uuid = %uuid,
                            coords = ?coords
                        );
                        span.in_scope(insert)
                    } else {
                        insert()
                    };
                    let elapsed = started.map(|started| started.elapsed());
                    let insert_result = insert_result.map(|detail| {
                        let repair_seed_simplices = detail.repair_seed_simplices;
                        (
                            detail.outcome,
                            detail.stats,
                            repair_seed_simplices,
                            detail.delaunay_repair_required,
                        )
                    });
                    match insert_result {
                        Ok((
                            InsertionOutcome::Inserted {
                                vertex_key: _,
                                hint,
                            },
                            _stats,
                            repair_seed_simplices,
                            delaunay_repair_required,
                        )) => {
                            inserted_vertices = inserted_vertices.saturating_add(1);
                            if trace_insertion && let Some(elapsed) = elapsed {
                                tracing::debug!(index, %uuid, elapsed = ?elapsed, "[bulk] inserted");
                            }
                            // Cache hint for faster subsequent insertions.
                            self.insertion_state.last_inserted_simplex = hint;
                            self.insertion_state.delaunay_repair_insertion_count = self
                                .insertion_state
                                .delaunay_repair_insertion_count
                                .saturating_add(1);
                            // Batch local Delaunay repair: accumulate the local frontier
                            // touched by each successful insertion, then repair the whole
                            // frontier when the policy fires or the frontier grows too large.
                            // This keeps EveryN semantics local to the recent insertion window
                            // rather than repairing only the final insertion in the batch.
                            let topology = self.tri.topology_guarantee();
                            if delaunay_repair_required
                                && batch_repair_policy != DelaunayRepairPolicy::Never
                                && TopologicalOperation::FacetFlip.is_admissible_under(topology)
                                && self.tri.tds.number_of_simplices() > 0
                            {
                                accumulate_live_simplex_seeds(
                                    &self.tri.tds,
                                    &repair_seed_simplices,
                                    pending_repair_seeds,
                                    &mut pending_repair_seen,
                                );
                                if let Some(trigger) = batch_local_repair_trigger::<D>(
                                    batch_repair_policy,
                                    inserted_vertices,
                                    topology,
                                    pending_repair_seeds.len(),
                                ) {
                                    self.repair_pending_local_seed_simplices(
                                        index,
                                        trigger,
                                        pending_repair_seeds,
                                        &mut pending_repair_seen,
                                        soft_fail_seeds,
                                        None,
                                    )?;
                                }
                            }
                            log_bulk_progress_if_due(
                                BatchProgressSample {
                                    bulk_processed: offset + 1,
                                    bulk_inserted: inserted_vertices,
                                    bulk_skipped: skipped_vertices,
                                    simplex_count: self.tri.tds.number_of_simplices(),
                                    perturbation_seed,
                                },
                                &mut batch_progress,
                            );
                        }
                        Ok((
                            InsertionOutcome::Skipped { error },
                            stats,
                            _repair_seed_simplices,
                            _delaunay_repair_required,
                        )) => {
                            skipped_vertices = skipped_vertices.saturating_add(1);
                            if trace_insertion && let Some(elapsed) = elapsed {
                                tracing::debug!(
                                    index,
                                    %uuid,
                                    attempts = stats.attempts,
                                    elapsed = ?elapsed,
                                    error = %error,
                                    "[bulk] skipped"
                                );
                            }
                            // Keep going: this vertex was intentionally skipped (e.g. duplicate/near-duplicate
                            // coordinates, or an unsalvageable geometric degeneracy after retries).
                            #[cfg(debug_assertions)]
                            tracing::debug!(
                                attempts = stats.attempts,
                                error = %error,
                                "SKIPPED: vertex insertion during construction"
                            );
                            #[cfg(not(debug_assertions))]
                            {
                                let _ = (error, stats);
                            }
                            log_bulk_progress_if_due(
                                BatchProgressSample {
                                    bulk_processed: offset + 1,
                                    bulk_inserted: inserted_vertices,
                                    bulk_skipped: skipped_vertices,
                                    simplex_count: self.tri.tds.number_of_simplices(),
                                    perturbation_seed,
                                },
                                &mut batch_progress,
                            );
                        }
                        Err(e) => {
                            if trace_insertion && let Some(elapsed) = elapsed {
                                tracing::debug!(
                                    index,
                                    %uuid,
                                    elapsed = ?elapsed,
                                    error = %e,
                                    "[bulk] failed"
                                );
                            }
                            // Non-retryable failure: abort construction with a structured error.
                            return Err(Self::map_insertion_error(e).into());
                        }
                    }
                }
            }
            Some(construction_stats) => {
                // Same as above, but record insertion statistics and capture representative skip
                // samples for debugging.
                for (offset, vertex) in vertices.iter().skip(D + 1).enumerate() {
                    let index = (D + 1).saturating_add(offset);
                    let uuid = vertex.uuid();
                    let coords = trace_insertion.then(|| vertex_coords_f64(vertex)).flatten();

                    if trace_insertion && let Some(coords) = coords.as_ref() {
                        tracing::debug!(index, %uuid, coords = ?coords, "[bulk] start");
                    }

                    let started = Instant::now();
                    let mut insert = || {
                        // Keep the stats and non-stats branches aligned so bulk-index-based
                        // tracing behaves the same regardless of whether the caller records
                        // construction statistics.
                        self.tri.insert_detailed_with_retry_policy(
                            *vertex,
                            None,
                            self.insertion_state.last_inserted_simplex,
                            perturbation_seed,
                            grid_index.as_mut(),
                            Some(index),
                            InsertionTelemetryMode::CountsAndTimings,
                            retry_degenerate_realization,
                        )
                    };
                    let insert_result = if trace_insertion {
                        let span = tracing::warn_span!(
                            "bulk_insert",
                            index,
                            uuid = %uuid,
                            coords = ?coords
                        );
                        span.in_scope(insert)
                    } else {
                        insert()
                    };
                    let elapsed = started.elapsed();
                    let elapsed_nanos = duration_nanos_saturating(elapsed);
                    let insert_result = insert_result.map(|detail| {
                        let repair_seed_simplices = detail.repair_seed_simplices;
                        (
                            detail.outcome,
                            detail.stats,
                            repair_seed_simplices,
                            detail.delaunay_repair_required,
                            detail.telemetry,
                        )
                    });
                    match insert_result {
                        Ok((
                            InsertionOutcome::Inserted {
                                vertex_key: _,
                                hint,
                            },
                            stats,
                            repair_seed_simplices,
                            delaunay_repair_required,
                            telemetry,
                        )) => {
                            inserted_vertices = inserted_vertices.saturating_add(1);
                            if trace_insertion {
                                tracing::debug!(
                                    index,
                                    %uuid,
                                    attempts = stats.attempts,
                                    elapsed = ?elapsed,
                                    "[bulk] inserted"
                                );
                            }
                            construction_stats.record_insertion(&stats);
                            construction_stats.telemetry.record_insertion(&telemetry);
                            construction_stats
                                .telemetry
                                .record_insertion_timing(elapsed_nanos);
                            construction_stats.record_slow_insertion_sample(
                                ConstructionSlowInsertionSample {
                                    index,
                                    uuid,
                                    attempts: stats.attempts,
                                    result: stats.result,
                                    elapsed_nanos,
                                    simplices_after: self.tri.tds.number_of_simplices(),
                                    locate_calls: telemetry.locate_calls,
                                    locate_walk_steps_total: telemetry.locate_walk_steps_total,
                                    conflict_region_calls: telemetry.conflict_region_calls,
                                    conflict_region_simplices_total: telemetry
                                        .conflict_region_simplices_total,
                                    cavity_insertion_calls: telemetry.cavity_insertion_calls,
                                    global_conflict_scans: telemetry.global_conflict_scans,
                                    hull_extension_calls: telemetry.hull_extension_calls,
                                    topology_validation_calls: telemetry.topology_validation_calls,
                                },
                            );

                            // Cache hint for faster subsequent insertions.
                            self.insertion_state.last_inserted_simplex = hint;
                            self.insertion_state.delaunay_repair_insertion_count = self
                                .insertion_state
                                .delaunay_repair_insertion_count
                                .saturating_add(1);
                            // Batch local repair: see the non-stats branch
                            // comment for full details.
                            let topology = self.tri.topology_guarantee();
                            if delaunay_repair_required
                                && batch_repair_policy != DelaunayRepairPolicy::Never
                                && TopologicalOperation::FacetFlip.is_admissible_under(topology)
                                && self.tri.tds.number_of_simplices() > 0
                            {
                                let seed_started = Instant::now();
                                let seed_simplices_added = accumulate_live_simplex_seeds(
                                    &self.tri.tds,
                                    &repair_seed_simplices,
                                    pending_repair_seeds,
                                    &mut pending_repair_seen,
                                );
                                construction_stats
                                    .telemetry
                                    .record_repair_seed_accumulation(
                                        duration_nanos_saturating(seed_started.elapsed()),
                                        seed_simplices_added,
                                    );
                                if let Some(trigger) = batch_local_repair_trigger::<D>(
                                    batch_repair_policy,
                                    inserted_vertices,
                                    topology,
                                    pending_repair_seeds.len(),
                                ) {
                                    self.repair_pending_local_seed_simplices(
                                        index,
                                        trigger,
                                        pending_repair_seeds,
                                        &mut pending_repair_seen,
                                        soft_fail_seeds,
                                        Some(&mut construction_stats.telemetry),
                                    )?;
                                }
                            }
                            log_bulk_progress_if_due(
                                BatchProgressSample {
                                    bulk_processed: offset + 1,
                                    bulk_inserted: inserted_vertices,
                                    bulk_skipped: skipped_vertices,
                                    simplex_count: self.tri.tds.number_of_simplices(),
                                    perturbation_seed,
                                },
                                &mut batch_progress,
                            );
                        }
                        Ok((
                            InsertionOutcome::Skipped { error },
                            stats,
                            _repair_seed_simplices,
                            _delaunay_repair_required,
                            telemetry,
                        )) => {
                            skipped_vertices = skipped_vertices.saturating_add(1);
                            if trace_insertion {
                                tracing::debug!(
                                    index,
                                    %uuid,
                                    attempts = stats.attempts,
                                    elapsed = ?elapsed,
                                    error = %error,
                                    "[bulk] skipped"
                                );
                            }
                            construction_stats.record_insertion(&stats);
                            construction_stats.telemetry.record_insertion(&telemetry);
                            construction_stats
                                .telemetry
                                .record_insertion_timing(elapsed_nanos);
                            construction_stats.record_slow_insertion_sample(
                                ConstructionSlowInsertionSample {
                                    index,
                                    uuid,
                                    attempts: stats.attempts,
                                    result: stats.result,
                                    elapsed_nanos,
                                    simplices_after: self.tri.tds.number_of_simplices(),
                                    locate_calls: telemetry.locate_calls,
                                    locate_walk_steps_total: telemetry.locate_walk_steps_total,
                                    conflict_region_calls: telemetry.conflict_region_calls,
                                    conflict_region_simplices_total: telemetry
                                        .conflict_region_simplices_total,
                                    cavity_insertion_calls: telemetry.cavity_insertion_calls,
                                    global_conflict_scans: telemetry.global_conflict_scans,
                                    hull_extension_calls: telemetry.hull_extension_calls,
                                    topology_validation_calls: telemetry.topology_validation_calls,
                                },
                            );

                            // Keep the first few skip samples so we have concrete reproduction anchors.
                            let (coords, coords_available) = vertex_coords_f64(vertex)
                                .map_or_else(|| (Vec::new(), false), |coords| (coords, true));
                            construction_stats.record_skip_sample(ConstructionSkipSample {
                                index,
                                uuid: vertex.uuid(),
                                coords,
                                coords_available,
                                attempts: stats.attempts,
                                error: error.clone(),
                            });

                            // Keep going: this vertex was intentionally skipped (e.g. duplicate/near-duplicate
                            // coordinates, or an unsalvageable geometric degeneracy after retries).
                            #[cfg(debug_assertions)]
                            tracing::debug!(
                                attempts = stats.attempts,
                                error = %error,
                                "SKIPPED: vertex insertion during construction"
                            );
                            #[cfg(not(debug_assertions))]
                            {
                                let _ = (error, stats);
                            }
                            log_bulk_progress_if_due(
                                BatchProgressSample {
                                    bulk_processed: offset + 1,
                                    bulk_inserted: inserted_vertices,
                                    bulk_skipped: skipped_vertices,
                                    simplex_count: self.tri.tds.number_of_simplices(),
                                    perturbation_seed,
                                },
                                &mut batch_progress,
                            );
                        }
                        Err(e) => {
                            if trace_insertion {
                                tracing::debug!(
                                    index,
                                    %uuid,
                                    elapsed = ?elapsed,
                                    error = %e,
                                    "[bulk] failed"
                                );
                            }
                            // Non-retryable failure: abort construction with a structured error.
                            return Err(Self::map_insertion_error(e).into());
                        }
                    }
                }
            }
        }

        // Keep the populated index for subsequent incremental insertions.
        self.spatial_index = grid_index;

        Ok(())
    }

    /// Restores runtime policies and performs the final repair/orientation
    /// checks that were deferred during batch insertion.
    ///
    /// Batch construction temporarily disables per-insertion repair and may
    /// override the global-repair fallback while it accumulates local repair
    /// seeds. Finalization restores both caller-visible insertion policies so
    /// options such as [`ConstructionOptions::without_final_delaunay_enforcement`]
    /// and the crate-internal global-fallback toggle do not leak into later
    /// incremental edits on the returned triangulation.
    pub(crate) fn finalize_bulk_construction(
        &mut self,
        original_validation_policy: ValidationPolicy,
        original_repair_policy: DelaunayRepairPolicy,
        final_delaunay: FinalDelaunayEnforcement,
        pending_repair_seeds: &[SimplexKey],
        soft_fail_seeds: &[SimplexKey],
        mut construction_telemetry: Option<&mut ConstructionTelemetry>,
    ) -> Result<(), DelaunayTriangulationConstructionError> {
        let run_final_repair = final_delaunay.enforces_final_delaunay();
        let batch_repair_policy = final_delaunay.batch_repair_policy();
        let restored_use_global_repair_fallback = final_delaunay.use_global_repair_fallback();

        // Restore policies after batch construction.
        self.tri.validation_policy = original_validation_policy;
        self.insertion_state.delaunay_repair_policy = original_repair_policy;
        self.insertion_state.use_global_repair_fallback = restored_use_global_repair_fallback;

        let has_simplices = self.tri.tds.number_of_simplices() > 0;
        let mut completion_seed_simplices = SimplexKeyBuffer::new();
        let mut completion_seen = FastHashSet::default();
        for &simplex_key in pending_repair_seeds.iter().chain(soft_fail_seeds.iter()) {
            if self.tri.tds.contains_simplex(simplex_key) && completion_seen.insert(simplex_key) {
                completion_seed_simplices.push(simplex_key);
            }
        }
        if run_final_repair
            && has_simplices
            && batch_repair_policy != DelaunayRepairPolicy::Never
            && !completion_seed_simplices.is_empty()
        {
            let repair_started = Instant::now();
            let repair_result = self.run_seeded_completion_repair(&completion_seed_simplices);
            if let Some(telemetry) = construction_telemetry.as_mut() {
                telemetry.record_construction_completion_repair_timing(duration_nanos_saturating(
                    repair_started.elapsed(),
                ));
            }
            repair_result?;
        }

        // Flip-based repair calls normalize_coherent_orientation() which makes all simplices
        // combinatorially coherent but can leave the global sign negative.  Re-canonicalize
        // geometric orientation to positive before validation (#258).
        let orientation_started = Instant::now();
        let orientation_result = self
            .tri
            .normalize_and_promote_positive_orientation()
            .map_err(Self::map_orientation_canonicalization_error);
        if let Some(telemetry) = construction_telemetry.as_mut() {
            telemetry.record_construction_orientation_timing(duration_nanos_saturating(
                orientation_started.elapsed(),
            ));
        }
        orientation_result?;

        tracing::debug!("post-construction: starting topology validation (finalize)");
        let validation_started = Instant::now();
        let validation_result = self.tri.validate();
        let validation_elapsed = validation_started.elapsed();
        if let Some(telemetry) = construction_telemetry.as_mut() {
            telemetry.record_construction_topology_validation_timing(duration_nanos_saturating(
                validation_elapsed,
            ));
        }
        tracing::debug!(
            elapsed = ?validation_elapsed,
            success = validation_result.is_ok(),
            "post-construction: topology validation (finalize) completed"
        );
        if let Err(err) = validation_result {
            return Err(TriangulationConstructionError::FinalTopologyValidation {
                context: FinalTopologyValidationContext::ConstructionFinalize,
                source: Box::new(err),
            }
            .into());
        }
        Ok(())
    }

    fn run_seeded_completion_repair(
        &mut self,
        completion_seed_simplices: &[SimplexKey],
    ) -> Result<(), DelaunayTriangulationConstructionError> {
        let seed_count = completion_seed_simplices.len();
        let max_flips = local_repair_flip_budget::<D>(seed_count);
        tracing::debug!(
            seed_count,
            max_flips,
            "post-construction: starting seeded completion Delaunay repair"
        );
        let repair_started = Instant::now();
        let repair_result = {
            self.invalidate_locate_hint_cache();
            let (tds, kernel) = (&mut self.tri.tds, &self.tri.kernel);
            repair_delaunay_local_single_pass(tds, kernel, completion_seed_simplices, max_flips)
        };
        let repair_outcome = match repair_result {
            Ok(_) => Ok(()),
            Err(error) => self.try_final_global_repair_after_seeded_failure(&error),
        };
        tracing::debug!(
            elapsed = ?repair_started.elapsed(),
            success = repair_outcome.is_ok(),
            "post-construction: seeded completion Delaunay repair finished"
        );
        repair_outcome
    }

    fn try_final_global_repair_after_seeded_failure(
        &mut self,
        seeded_error: &DelaunayRepairError,
    ) -> Result<(), DelaunayTriangulationConstructionError> {
        if !self.insertion_state.use_global_repair_fallback || !Self::can_soft_fail(seeded_error) {
            return Err(Self::map_completion_repair_error(seeded_error.clone()));
        }

        tracing::debug!(
            error = %seeded_error,
            "post-construction: seeded completion repair soft-failed; trying final global repair"
        );
        self.invalidate_locate_hint_cache();
        let topology = self.tri.topology_guarantee();
        let global_topology = self.tri.global_topology();
        let global_result = {
            let (tds, kernel) = (&mut self.tri.tds, &self.tri.kernel);
            repair_delaunay_with_flips_k2_k3(tds, kernel, None, topology, global_topology, None)
        };
        match global_result {
            Ok(_) => Ok(()),
            Err(global_error) => Err(Self::map_completion_repair_error(global_error)),
        }
    }
}

impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D>
where
    K: ExactPredicates<D>,
    U: DataType,
    V: DataType,
{
    /// Shared backend for the public fluent builder terminals.
    ///
    /// Keeping this crate-private preserves one public batch-construction path
    /// while letting the builder delegate to the established preprocessing,
    /// retry, repair, fallback, and final-validation machinery.
    pub(crate) fn build_with_kernel_options(
        kernel: &K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        options: ConstructionOptions,
    ) -> Result<Self, DelaunayTriangulationConstructionError> {
        if !options.enforces_final_delaunay() {
            return Err(DelaunayTriangulationConstructionError::Level5CertificationDisabled);
        }
        Self::build_workspace_with_kernel_options(kernel, vertices, topology_guarantee, options)?
            .try_into_delaunay()
            .map_err(
                |source| DelaunayTriangulationConstructionError::Triangulation {
                    source: DelaunayConstructionFailure::FinalDelaunayValidation {
                        context: FinalDelaunayValidationContext::ConstructionFinalize,
                        source,
                    },
                },
            )
    }

    /// Shared batch backend for a Levels 1–4 builder terminal.
    pub(crate) fn build_triangulation_with_kernel_options(
        kernel: &K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        options: ConstructionOptions,
    ) -> Result<Triangulation<K, U, V, D>, DelaunayTriangulationConstructionError> {
        let workspace = Self::build_workspace_with_kernel_options(
            kernel,
            vertices,
            topology_guarantee,
            options,
        )?;
        Ok(workspace.into_triangulation())
    }

    /// Builds an unpublished batch workspace for a proof-producing terminal.
    fn build_workspace_with_kernel_options(
        kernel: &K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        options: ConstructionOptions,
    ) -> Result<DelaunayBatchWorkspace<K, U, V, D>, DelaunayTriangulationConstructionError> {
        let ConstructionOptions {
            insertion_order,
            dedup_policy,
            initial_simplex,
            retry_policy,
            final_delaunay,
            insertion_policy,
        } = options;

        let validation_policy = insertion_policy
            .validation_policy
            .unwrap_or_else(|| topology_guarantee.default_validation_policy());

        let preprocessed = Self::preprocess_vertices_for_construction(
            vertices,
            dedup_policy,
            insertion_order,
            initial_simplex,
        )?;
        let grid_cell_size = preprocessed.grid_cell_size();
        let build_with_vertices = |vertices: &[Vertex<U, D>]| {
            if let Some((attempts, base_seed)) = retry_policy.shuffle_parameters()
                && Self::should_retry_construction(vertices)
            {
                return Self::build_with_shuffled_retries(
                    kernel,
                    vertices,
                    topology_guarantee,
                    attempts,
                    base_seed,
                    grid_cell_size,
                    final_delaunay,
                    insertion_policy,
                );
            }

            Self::build_with_kernel_inner(
                <K as Clone>::clone(kernel),
                vertices,
                topology_guarantee,
                grid_cell_size,
                final_delaunay,
                insertion_policy,
            )
        };

        let mut result = preprocessed.try_build(
            vertices,
            Self::is_non_retryable_construction_error,
            build_with_vertices,
        );

        if let Ok(workspace) = &mut result {
            workspace.tri.validation_policy = validation_policy;
        }
        result
    }

    /// Statistics-returning backend for the public fluent builder terminals.
    ///
    /// This mirrors [`Self::build_with_kernel_options`] but preserves partial
    /// construction telemetry for builder callers that choose a statistics
    /// terminal.
    #[expect(
        clippy::result_large_err,
        reason = "Builder statistics terminal intentionally returns by-value construction statistics"
    )]
    pub(crate) fn build_with_kernel_options_and_statistics(
        kernel: &K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        options: ConstructionOptions,
    ) -> Result<(Self, ConstructionStatistics), DelaunayTriangulationConstructionErrorWithStatistics>
    {
        if !options.enforces_final_delaunay() {
            return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                error: DelaunayTriangulationConstructionError::Level5CertificationDisabled,
                statistics: ConstructionStatistics::default(),
            });
        }
        let (workspace, mut statistics) = Self::build_workspace_with_kernel_options_and_statistics(
            kernel,
            vertices,
            topology_guarantee,
            options,
        )?;
        let certification_started = workspace
            .requires_delaunay_certification()
            .then(Instant::now);
        let result = workspace.try_into_delaunay();
        if let Some(certification_started) = certification_started {
            statistics
                .telemetry
                .record_construction_final_delaunay_validation_timing(duration_nanos_saturating(
                    certification_started.elapsed(),
                ));
        }
        match result {
            Ok(delaunay) => Ok((delaunay, statistics)),
            Err(source) => Err(DelaunayTriangulationConstructionErrorWithStatistics {
                error: DelaunayTriangulationConstructionError::Triangulation {
                    source: DelaunayConstructionFailure::FinalDelaunayValidation {
                        context: FinalDelaunayValidationContext::ConstructionFinalize,
                        source,
                    },
                },
                statistics,
            }),
        }
    }

    /// Statistics-returning backend for a Levels 1–4 builder terminal.
    #[expect(
        clippy::result_large_err,
        reason = "Builder statistics terminal intentionally returns by-value construction statistics"
    )]
    pub(crate) fn build_triangulation_with_kernel_options_and_statistics(
        kernel: &K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        options: ConstructionOptions,
    ) -> Result<
        (Triangulation<K, U, V, D>, ConstructionStatistics),
        DelaunayTriangulationConstructionErrorWithStatistics,
    > {
        let (workspace, statistics) = Self::build_workspace_with_kernel_options_and_statistics(
            kernel,
            vertices,
            topology_guarantee,
            options,
        )?;
        Ok((workspace.into_triangulation(), statistics))
    }

    /// Builds an unpublished statistics-bearing workspace for a proof-producing terminal.
    #[expect(
        clippy::result_large_err,
        reason = "Builder statistics terminal intentionally returns by-value construction statistics"
    )]
    fn build_workspace_with_kernel_options_and_statistics(
        kernel: &K,
        vertices: &[Vertex<U, D>],
        topology_guarantee: TopologyGuarantee,
        options: ConstructionOptions,
    ) -> Result<
        (DelaunayBatchWorkspace<K, U, V, D>, ConstructionStatistics),
        DelaunayTriangulationConstructionErrorWithStatistics,
    > {
        let ConstructionOptions {
            insertion_order,
            dedup_policy,
            initial_simplex,
            retry_policy,
            final_delaunay,
            insertion_policy,
        } = options;

        let validation_policy = insertion_policy
            .validation_policy
            .unwrap_or_else(|| topology_guarantee.default_validation_policy());

        let preprocessing_started = Instant::now();
        let preprocessed = match Self::preprocess_vertices_for_construction(
            vertices,
            dedup_policy,
            insertion_order,
            initial_simplex,
        ) {
            Ok(preprocessed) => preprocessed,
            Err(error) => {
                let mut statistics = ConstructionStatistics::default();
                statistics
                    .telemetry
                    .record_construction_preprocessing_timing(duration_nanos_saturating(
                        preprocessing_started.elapsed(),
                    ));
                return Err(DelaunayTriangulationConstructionErrorWithStatistics {
                    error,
                    statistics,
                });
            }
        };
        let preprocessing_nanos = duration_nanos_saturating(preprocessing_started.elapsed());
        let grid_cell_size = preprocessed.grid_cell_size();
        let build_with_vertices = |vertices: &[Vertex<U, D>]| {
            if let Some((attempts, base_seed)) = retry_policy.shuffle_parameters()
                && Self::should_retry_construction(vertices)
            {
                return Self::build_shuffled_with_statistics(
                    kernel,
                    vertices,
                    topology_guarantee,
                    attempts,
                    base_seed,
                    grid_cell_size,
                    final_delaunay,
                    insertion_policy,
                );
            }

            Self::build_batch_with_statistics(
                <K as Clone>::clone(kernel),
                vertices,
                topology_guarantee,
                grid_cell_size,
                final_delaunay,
                insertion_policy,
            )
        };

        match preprocessed.try_build_with_statistics(
            vertices,
            Self::is_non_retryable_construction_error,
            build_with_vertices,
        ) {
            Ok((mut dt, mut stats)) => {
                dt.tri.validation_policy = validation_policy;
                stats
                    .telemetry
                    .record_construction_preprocessing_timing(preprocessing_nanos);
                Ok((dt, stats))
            }
            Err(mut error) => {
                error
                    .statistics
                    .telemetry
                    .record_construction_preprocessing_timing(preprocessing_nanos);
                Err(error)
            }
        }
    }

    /// Applies deduplication, insertion ordering, and initial-simplex selection
    /// before any topology is created.
    pub(crate) fn preprocess_vertices_for_construction(
        vertices: &[Vertex<U, D>],
        dedup_policy: DedupPolicy,
        insertion_order: InsertionOrderStrategy,
        initial_simplex: InitialSimplexStrategy,
    ) -> PreprocessVerticesResult<U, D> {
        let default_tolerance = default_duplicate_tolerance();
        let dedup_parameters = dedup_grid_parameters(dedup_policy, default_tolerance);
        let mut grid =
            hash_grid_from_validated_cell_size::<D, usize>(dedup_parameters.grid_cell_size)?;

        // Deduplicate first to reduce work for ordering strategies.
        let mut owned_vertices: Option<Vec<Vertex<U, D>>> = match dedup_policy {
            DedupPolicy::Off => None,
            DedupPolicy::Exact => {
                Some(dedup_vertices_exact_hash_grid(vertices.to_vec(), &mut grid))
            }
            DedupPolicy::Epsilon { .. } => Some(dedup_vertices_epsilon_hash_grid(
                vertices.to_vec(),
                dedup_parameters.epsilon,
                &mut grid,
            )),
        };

        owned_vertices = match insertion_order {
            InsertionOrderStrategy::Input => owned_vertices,
            _ => Some(order_vertices_by_strategy(
                owned_vertices.unwrap_or_else(|| vertices.to_vec()),
                insertion_order,
                dedup_policy != DedupPolicy::Off,
            )),
        };

        let (primary, fallbacks) = match initial_simplex {
            InitialSimplexStrategy::First => (owned_vertices, [None, None]),
            InitialSimplexStrategy::Balanced => {
                let base = owned_vertices.unwrap_or_else(|| vertices.to_vec());
                if let Some(indices) = select_balanced_simplex_indices(&base) {
                    if let Some(reordered) = reorder_vertices_for_simplex(&base, &indices) {
                        (Some(reordered), [Some(base), None])
                    } else {
                        (Some(base), [None, None])
                    }
                } else {
                    (Some(base), [None, None])
                }
            }
            InitialSimplexStrategy::MaxVolume => {
                let base = owned_vertices.unwrap_or_else(|| vertices.to_vec());
                if let Some(indices) = select_max_volume_simplex_indices(&base) {
                    if let Some(reordered) = reorder_vertices_for_simplex(&base, &indices) {
                        // A spatially sorted prefix can be coplanar even when
                        // the full input spans D dimensions. Try a different
                        // spread-out seed before falling back to that prefix.
                        let balanced = select_balanced_simplex_indices(&base)
                            .and_then(|indices| reorder_vertices_for_simplex(&base, &indices));
                        (Some(reordered), [balanced, Some(base)])
                    } else {
                        (Some(base), [None, None])
                    }
                } else {
                    (Some(base), [None, None])
                }
            }
        };

        let final_slice = primary.as_deref().unwrap_or(vertices);
        let grid_cell_size = if hash_grid_usable_for_vertices(&grid, final_slice) {
            Some(grid.cell_size())
        } else {
            None
        };

        Ok(PreprocessVertices {
            primary,
            fallbacks,
            grid_cell_size,
        })
    }

    /// Returns whether a construction error should stop shuffled retries.
    ///
    /// Deterministic structural failures, including orientation canonicalization
    /// internals and insertion neighbor wiring, are not made safer by retrying a
    /// different vertex order. Classifying them here preserves their typed source
    /// error instead of masking the failure behind retry exhaustion.
    pub(crate) fn is_non_retryable_construction_error(
        err: &DelaunayTriangulationConstructionError,
    ) -> bool {
        // Exhausting shuffles for one prefix does not exhaust the retained
        // construction orders. Only the underlying failure can rule them out.
        if let DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::ShuffledRetryExhausted { source, .. },
        } = err
        {
            return match source.as_ref() {
                DelaunayConstructionRetryFailure::Construction { source } => {
                    Self::is_non_retryable_construction_error(source)
                }
                DelaunayConstructionRetryFailure::DelaunayValidation { source } => {
                    is_non_retryable_delaunay_certification_error(source)
                }
            };
        }
        matches!(
            err,
            DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::Tds {
                    reason: TdsConstructionFailure::DuplicateUuid { .. }
                        | TdsConstructionFailure::Validation { .. },
                } | DelaunayConstructionFailure::InternalInconsistency { .. }
                    | DelaunayConstructionFailure::OrientationCanonicalizationInternal { .. }
                    | DelaunayConstructionFailure::InsertionNeighborWiring { .. }
                    | DelaunayConstructionFailure::UnsupportedPeriodicDimension { .. }
                    | DelaunayConstructionFailure::EuclideanUnsupportedGlobalTopology { .. }
                    | DelaunayConstructionFailure::PeriodicImageConflictingGlobalTopology { .. }
                    | DelaunayConstructionFailure::SpatialIndexConstruction { .. }
                    | DelaunayConstructionFailure::InsertionRealizationValidation { .. }
                    | DelaunayConstructionFailure::InsertionTopologyValidation { .. }
                    | DelaunayConstructionFailure::LocalRepairBudgetExceeded { .. }
                    | DelaunayConstructionFailure::FinalTopologyValidation { .. }
                    | DelaunayConstructionFailure::FinalDelaunayValidation { .. },
            }
        ) || matches!(
            err,
            DelaunayTriangulationConstructionError::Triangulation { source:
                DelaunayConstructionFailure::DelaunayRepair { source, .. }
                    | DelaunayConstructionFailure::InsertionDelaunayRepair { source, .. },
             } if is_non_retryable_repair_error(source.as_ref())
        )
    }

    /// Identifies D≥4 local-repair failures that can safely try escalation and
    /// then enter the bounded soft-fail path.
    pub(crate) const fn can_soft_fail(repair_err: &DelaunayRepairError) -> bool {
        matches!(
            repair_err,
            DelaunayRepairError::NonConvergent { .. }
                | DelaunayRepairError::PostconditionFailed { .. }
        )
    }

    /// Converts non-soft-fail local-repair errors into construction failures so
    /// the bulk loop does not canonicalize or keep mutating after unexpected
    /// topology/flip failures.
    pub(crate) fn map_hard_repair_error(
        index: usize,
        repair_err: DelaunayRepairError,
    ) -> DelaunayTriangulationConstructionError {
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::DelaunayRepair {
                phase: DelaunayConstructionRepairPhase::BatchLocal { index },
                source: Box::new(repair_err),
            },
        }
    }

    pub(crate) fn map_completion_repair_error(
        repair_error: DelaunayRepairError,
    ) -> DelaunayTriangulationConstructionError {
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::DelaunayRepair {
                phase: DelaunayConstructionRepairPhase::Completion,
                source: Box::new(repair_error),
            },
        }
    }

    pub(crate) const fn map_final_delaunay_validation_error(
        validation_error: DelaunayTriangulationValidationError,
    ) -> DelaunayTriangulationConstructionError {
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::FinalDelaunayValidation {
                context: FinalDelaunayValidationContext::ConstructionFinalize,
                source: validation_error,
            },
        }
    }

    /// Map an [`InsertionError`] from post-construction orientation canonicalization
    /// into a [`TriangulationConstructionError`].
    ///
    /// Structural / data-structure errors (missing simplices, broken invariants) become
    /// [`OrientationCanonicalizationInternal`](TriangulationConstructionError::OrientationCanonicalizationInternal)
    /// because they indicate algorithmic bugs rather than bad input geometry.
    /// Geometry-related failures (degenerate predicates, conflict regions, etc.) become
    /// [`OrientationCanonicalizationGeometric`](TriangulationConstructionError::OrientationCanonicalizationGeometric).
    /// Orientation capability and coordinate-lift failures retain their Level 4
    /// sources in [`InsertionRealizationValidation`](TriangulationConstructionError::InsertionRealizationValidation)
    /// and do not trigger shuffled construction retries.
    ///
    /// NOTE: This match is intentionally exhaustive over `InsertionError`.
    /// When adding new variants, decide whether the failure mode is an internal
    /// bug or an input-geometry problem.
    pub(crate) fn map_orientation_canonicalization_error(
        error: InsertionError,
    ) -> TriangulationConstructionError {
        match error {
            InsertionError::OrientationValidationFailed { source } => {
                if matches!(
                    source,
                    TriangulationRealizationValidationError::NegativeSimplexOrientation { .. }
                        | TriangulationRealizationValidationError::DegenerateSimplex { .. }
                ) {
                    TriangulationConstructionError::OrientationCanonicalizationGeometric {
                        source: Box::new(InsertionError::OrientationValidationFailed { source }),
                    }
                } else if matches!(source, TriangulationRealizationValidationError::Tds { .. }) {
                    TriangulationConstructionError::OrientationCanonicalizationInternal {
                        source: Box::new(InsertionError::OrientationValidationFailed { source }),
                    }
                } else {
                    TriangulationConstructionError::InsertionRealizationValidation { source }
                }
            }
            // Geometric orientation errors (degenerate or negative) are
            // geometry problems, not internal bugs.
            source @ (InsertionError::TopologyValidation {
                source: TdsError::Geometric { source: _ },
            }
            | InsertionError::ConflictRegion { source: _ }
            | InsertionError::Location { source: _ }
            | InsertionError::NonManifoldTopology { .. }
            | InsertionError::HullExtension { .. }
            | InsertionError::RealizationValidationFailed { .. }
            | InsertionError::DelaunayValidationFailed { .. }
            | InsertionError::DuplicateCoordinates { .. }
            | InsertionError::PerturbedCoordinateInvalid { .. }) => {
                TriangulationConstructionError::OrientationCanonicalizationGeometric {
                    source: Box::new(source),
                }
            }
            // Structural / data-structure errors indicate algorithmic bugs,
            // not input-geometry problems.
            //
            // NOTE: OrientationViolation (coherent-orientation invariant breach between
            // adjacent simplices) lands here rather than in the geometry arm above. After
            // normalize_coherent_orientation() BFS, a surviving violation would mean the
            // normalization algorithm failed its post-condition — an internal bug, not
            // bad input geometry. DegenerateOrientation / NegativeOrientation capture
            // the actual FP-related geometry failures.
            source @ (InsertionError::TopologyValidation { source: _ }
            | InsertionError::PublishedOwnerBootstrapRequiresBuilder { .. }
            | InsertionError::TopologyValidationFailed { .. }
            | InsertionError::CavityFilling { .. }
            | InsertionError::NeighborWiring { .. }
            | InsertionError::DuplicateUuid { .. }) => {
                TriangulationConstructionError::OrientationCanonicalizationInternal {
                    source: Box::new(source),
                }
            }
            InsertionError::SpatialIndexConstruction { reason } => {
                TriangulationConstructionError::SpatialIndexConstruction { reason }
            }
            InsertionError::MaxSimplicesRemovedExceeded {
                max_simplices_removed,
                attempted,
            } => TriangulationConstructionError::LocalRepairBudgetExceeded {
                max_simplices_removed,
                attempted,
            },
            InsertionError::DelaunayRepairFailed { source, context } => {
                let is_geometric = is_geometric_repair_error(source.as_ref());
                let source = Box::new(InsertionError::DelaunayRepairFailed { source, context });
                if is_geometric {
                    TriangulationConstructionError::OrientationCanonicalizationGeometric { source }
                } else {
                    TriangulationConstructionError::OrientationCanonicalizationInternal { source }
                }
            }
        }
    }

    /// Classifies insertion-layer failures as input degeneracy or internal
    /// inconsistency for construction callers.
    pub(crate) fn map_insertion_error(error: InsertionError) -> TriangulationConstructionError {
        match error {
            InsertionError::PublishedOwnerBootstrapRequiresBuilder { dimension } => {
                TriangulationConstructionError::InternalInconsistency {
                    message: format!(
                        "published {dimension}D owner entered the unpublished construction path"
                    ),
                }
            }
            InsertionError::CavityFilling { reason } => {
                TriangulationConstructionError::InsertionCavityFilling { source: reason }
            }
            InsertionError::NeighborWiring { reason } => {
                TriangulationConstructionError::InsertionNeighborWiring { source: reason }
            }
            InsertionError::TopologyValidation { source } => {
                TriangulationConstructionError::from(TdsConstructionError::ValidationError {
                    source,
                })
            }
            InsertionError::DuplicateUuid { entity, uuid } => {
                TriangulationConstructionError::from(TdsConstructionError::DuplicateUuid {
                    entity,
                    uuid,
                })
            }
            InsertionError::DuplicateCoordinates { coordinates } => {
                TriangulationConstructionError::DuplicateCoordinates { coordinates }
            }
            InsertionError::DelaunayRepairFailed { source, context } => {
                TriangulationConstructionError::InsertionDelaunayRepair { context, source }
            }

            InsertionError::ConflictRegion { source } => {
                TriangulationConstructionError::InsertionConflictRegion { source }
            }
            InsertionError::Location { source } => {
                TriangulationConstructionError::InsertionLocation { source }
            }
            InsertionError::NonManifoldTopology {
                facet_hash,
                simplex_count,
            } => TriangulationConstructionError::InsertionNonManifoldTopology {
                facet_hash,
                simplex_count,
            },
            InsertionError::HullExtension { reason } => {
                TriangulationConstructionError::InsertionHullExtension { reason }
            }
            InsertionError::DelaunayValidationFailed { source } => {
                TriangulationConstructionError::InsertionDelaunayValidation { source }
            }
            InsertionError::RealizationValidationFailed { source }
            | InsertionError::OrientationValidationFailed { source } => {
                TriangulationConstructionError::InsertionRealizationValidation { source }
            }
            InsertionError::TopologyValidationFailed { context, source } => {
                TriangulationConstructionError::InsertionTopologyValidation { context, source }
            }
            InsertionError::MaxSimplicesRemovedExceeded {
                max_simplices_removed,
                attempted,
            } => TriangulationConstructionError::LocalRepairBudgetExceeded {
                max_simplices_removed,
                attempted,
            },
            InsertionError::SpatialIndexConstruction { reason } => {
                TriangulationConstructionError::SpatialIndexConstruction { reason }
            }
            InsertionError::PerturbedCoordinateInvalid { source } => {
                TriangulationConstructionError::InsertionPerturbedCoordinateInvalid { source }
            }
        }
    }

    /// Avoids retry work when construction has no incremental phase to reorder.
    pub(crate) const fn should_retry_construction(vertices: &[Vertex<U, D>]) -> bool {
        D >= 2 && vertices.len() > D + 1
    }

    /// Derives an input-order-independent seed so shuffled retries are
    /// reproducible for the same vertex set.
    pub(crate) fn construction_shuffle_seed(vertices: &[Vertex<U, D>]) -> u64 {
        let mut vertex_hashes = Vec::with_capacity(vertices.len());
        for vertex in vertices {
            let mut hasher = FastHasher::default();
            vertex.hash(&mut hasher);
            vertex_hashes.push(hasher.finish());
        }
        vertex_hashes.sort_unstable();
        stable_hash_u64_slice(&vertex_hashes)
    }

    /// Keeps construction retry shuffling deterministic for diagnostics and tests.
    pub(crate) fn shuffle_vertices(vertices: &mut [Vertex<U, D>], seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        vertices.shuffle(&mut rng);
    }
}

/// Reads the optional batch-construction progress cadence from the environment.
///
/// `DELAUNAY_BULK_PROGRESS_EVERY` is the canonical knob. The large-scale debug
/// harness also reuses `DELAUNAY_LARGE_DEBUG_PROGRESS_EVERY` so manual runs can
/// request periodic progress without additional wiring.
pub(crate) fn bulk_progress_every_from_env() -> Option<usize> {
    [
        "DELAUNAY_BULK_PROGRESS_EVERY",
        "DELAUNAY_LARGE_DEBUG_PROGRESS_EVERY",
    ]
    .into_iter()
    .find_map(|name| {
        env::var(name)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
    })
    .filter(|every| *every > 0)
}

/// Converts a measured duration to nanoseconds while saturating pathological
/// values that exceed the public telemetry counter width.
pub(crate) fn duration_nanos_saturating(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Snapshot of one batch-construction progress sample.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchProgressSample {
    pub(crate) bulk_processed: usize,
    pub(crate) bulk_inserted: usize,
    pub(crate) bulk_skipped: usize,
    pub(crate) simplex_count: usize,
    pub(crate) perturbation_seed: u64,
}

/// Rolling state used to compute periodic batch throughput summaries.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchProgressState {
    pub(crate) input_vertices: usize,
    pub(crate) initial_simplex_vertices: usize,
    pub(crate) bulk_vertices: usize,
    pub(crate) progress_every: usize,
    pub(crate) started: Instant,
    pub(crate) last_progress: Instant,
    pub(crate) last_processed: usize,
}

/// Emits periodic batch-construction progress for long-running release-mode
/// investigations such as the 4D large-scale debug harness.
///
/// Progress is emitted via `tracing::debug!`; enable with `RUST_LOG=debug` (the
/// large-scale debug harness wires this up automatically when
/// `DELAUNAY_BULK_PROGRESS_EVERY` is set).
pub(crate) fn log_bulk_progress_if_due(
    sample: BatchProgressSample,
    state: &mut Option<BatchProgressState>,
) {
    let Some(state) = state.as_mut() else {
        return;
    };
    if sample.bulk_processed == 0 {
        return;
    }

    // Always log the final sample, even when the total is not an exact multiple of the
    // requested cadence, so interrupted runs still end with a complete progress line.
    let should_log = sample.bulk_processed == state.bulk_vertices
        || sample.bulk_processed.is_multiple_of(state.progress_every);
    if !should_log {
        return;
    }

    let elapsed = state.started.elapsed();
    let chunk_elapsed = state.last_progress.elapsed();
    let chunk_processed = sample.bulk_processed.saturating_sub(state.last_processed);

    let overall_rate = safe_usize_to_scalar(sample.bulk_processed)
        .ok()
        .map(|processed| processed / elapsed.as_secs_f64().max(1e-9));
    let chunk_rate = safe_usize_to_scalar(chunk_processed)
        .ok()
        .map(|processed| processed / chunk_elapsed.as_secs_f64().max(1e-9));

    tracing::debug!(
        target: "delaunay::bulk_progress",
        perturbation_seed = format_args!("0x{:X}", sample.perturbation_seed),
        input_vertices = state.input_vertices,
        initial_simplex_vertices = state.initial_simplex_vertices,
        bulk_processed = sample.bulk_processed,
        bulk_vertices = state.bulk_vertices,
        bulk_inserted = sample.bulk_inserted,
        bulk_skipped = sample.bulk_skipped,
        simplices = sample.simplex_count,
        elapsed = ?elapsed,
        total_rate_pts_per_s = ?overall_rate,
        recent_rate_pts_per_s = ?chunk_rate,
        "bulk-construction progress"
    );

    state.last_progress = Instant::now();
    state.last_processed = sample.bulk_processed;
}

/// Emits retry-boundary events for release-mode large-scale construction runs.
pub(crate) fn log_construction_retry_start(
    attempt: usize,
    attempt_seed: u64,
    perturbation_seed: u64,
) {
    if !construction_retry_trace_enabled() {
        return;
    }

    tracing::debug!(
        target: "delaunay::bulk_retry",
        attempt,
        attempt_seed = format_args!("0x{:X}", attempt_seed),
        perturbation_seed = format_args!("0x{:X}", perturbation_seed),
        "shuffled retry attempt starting"
    );
}

/// Emits retry attempt outcomes with optional construction statistics.
pub(crate) fn log_construction_retry_result(
    attempt: usize,
    attempt_seed: Option<u64>,
    perturbation_seed: u64,
    outcome: &'static str,
    error: Option<&str>,
    stats: Option<&ConstructionStatistics>,
) {
    if !construction_retry_trace_enabled() {
        return;
    }

    let attempt_seed_display =
        attempt_seed.map_or_else(|| String::from("input-order"), |seed| format!("0x{seed:X}"));
    let error_display = error.unwrap_or("-");

    if let Some(stats) = stats {
        tracing::debug!(
            target: "delaunay::bulk_retry",
            attempt,
            attempt_seed = %attempt_seed_display,
            perturbation_seed = format_args!("0x{:X}", perturbation_seed),
            outcome,
            inserted = stats.inserted,
            skipped_duplicate = stats.skipped_duplicate,
            skipped_degeneracy = stats.skipped_degeneracy,
            total_attempts = stats.total_attempts,
            max_attempts = stats.max_attempts,
            simplices_removed_total = stats.simplices_removed_total,
            simplices_removed_max = stats.simplices_removed_max,
            error = %error_display,
            "shuffled retry attempt result (with stats)"
        );
    } else {
        tracing::debug!(
            target: "delaunay::bulk_retry",
            attempt,
            attempt_seed = %attempt_seed_display,
            perturbation_seed = format_args!("0x{:X}", perturbation_seed),
            outcome,
            error = %error_display,
            "shuffled retry attempt result"
        );
    }
}

/// Enables release-visible retry-boundary tracing for bulk construction.
fn construction_retry_trace_enabled() -> bool {
    bulk_progress_every_from_env().is_some()
        || env::var_os("DELAUNAY_DEBUG_SHUFFLE").is_some()
        || env::var_os("DELAUNAY_INSERT_TRACE").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::algorithms::flips::{
        DelaunayRepairDiagnostics, DelaunayRepairOrientationCanonicalizationFailure,
        DelaunayRepairPostconditionFailure, DelaunayRepairVerificationContext, FlipContextError,
        FlipPredicateError, FlipPredicateOperation, RepairQueueOrder,
    };
    use crate::core::tds::{EntityKind, GeometricError, TriangulationConstructionState, VertexKey};
    use crate::delaunay_test_support::init_tracing;
    use crate::geometry::coordinate_range::{CoordinateRangeError, CoordinateRangeOrdering};
    use crate::geometry::kernel::{FastKernel, RobustKernel};
    use crate::geometry::traits::coordinate::{CoordinateConversionValue, InvalidCoordinateValue};
    use crate::geometry::util::RandomPointCountError;
    use crate::topology::characteristics::euler::TopologyClassification;
    use crate::topology::traits::topological_space::GlobalTopology;
    use crate::triangulation::realization::TriangulationRealizationSimplexDetail;
    use crate::vertex;
    use slotmap::KeyData;
    use std::assert_matches;

    type TestDelaunay<const D: usize> = DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>;

    /// Supplies distinct orders so retry tests can inject failures without geometry hooks.
    fn preprocess_retry_fixture() -> (Vec<Vertex<(), 2>>, PreprocessVertices<(), 2>) {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let preprocessed = PreprocessVertices {
            primary: Some(vec![vertices[2], vertices[0], vertices[1]]),
            fallbacks: [
                Some(vec![vertices[1], vertices[2], vertices[0]]),
                Some(vertices.clone()),
            ],
            grid_cell_size: None,
        };
        (vertices, preprocessed)
    }

    /// Keeps usable simplex candidates when an outlier has no representable distance score.
    fn assert_initial_simplex_sampling_skips_overflow<const D: usize>() {
        let mut coordinates = vec![[0.0; D]];
        for axis in 0..D {
            let mut point = [0.0; D];
            point[axis] = f64::from(u32::try_from(axis + 1).unwrap());
            coordinates.push(point);
        }
        let expected: Vec<_> = std::iter::once(0).chain((1..=D).rev()).collect();

        // Both outliers have finite coordinates but no representable squared
        // distance to an ordinary candidate.
        for outlier in [1.0e200, f64::MAX] {
            let mut with_outlier = coordinates.clone();
            with_outlier.push([outlier; D]);
            let vertices: Vec<Vertex<(), D>> = with_outlier
                .iter()
                .map(|coords| vertex!(*coords).unwrap())
                .collect();

            let mut candidates = vec![0];
            extend_candidate_pool_by_farthest_points(
                &with_outlier,
                &mut candidates,
                with_outlier.len(),
            );
            assert_eq!(candidates, expected);
            assert_eq!(
                select_balanced_simplex_indices(&vertices),
                Some(expected.clone())
            );
        }

        // With no usable pair score, both heuristics exhaust their search
        // without promoting an overflowing distance to a candidate ranking.
        for point in &mut coordinates[1..] {
            for coordinate in point {
                *coordinate *= 1.0e200;
            }
        }
        let vertices: Vec<Vertex<(), D>> = coordinates
            .iter()
            .map(|coords| vertex!(*coords).unwrap())
            .collect();
        let mut candidates = vec![0];
        extend_candidate_pool_by_farthest_points(&coordinates, &mut candidates, D + 1);
        assert_eq!(candidates, [0]);
        assert_eq!(select_balanced_simplex_indices(&vertices), None);
    }

    fn into_batch_workspace<const D: usize>(
        dt: TestDelaunay<D>,
    ) -> DelaunayBatchWorkspace<AdaptiveKernel<f64>, (), (), D> {
        DelaunayBatchWorkspace {
            tri: dt.tri,
            insertion_state: dt.insertion_state,
            spatial_index: dt.spatial_index,
            euclidean_report_domain: dt.euclidean_report_domain,
            delaunay_certificate: None,
        }
    }

    macro_rules! initial_simplex_sampling_overflow_tests {
        ($($dim:literal),+ $(,)?) => {
            pastey::paste! {
                $(
                    #[test]
                    fn [<initial_simplex_sampling_skips_overflow_ $dim d>]() {
                        assert_initial_simplex_sampling_skips_overflow::<$dim>();
                    }
                )+
            }
        };
    }

    initial_simplex_sampling_overflow_tests!(2, 3, 4, 5);

    #[test]
    fn construction_certificate_requires_publishable_evidence_for_the_exact_topology_state() {
        let vertices = [
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let dt = DelaunayTriangulation::builder(&vertices).build().unwrap();
        let mut workspace = into_batch_workspace(dt);

        assert!(workspace.requires_delaunay_certification());
        workspace.certify_for_publication().unwrap();
        assert!(!workspace.requires_delaunay_certification());

        let detached_clone = workspace.clone();
        assert!(detached_clone.requires_delaunay_certification());

        workspace.tri.global_topology = GlobalTopology::Hyperbolic;
        assert!(workspace.requires_delaunay_certification());
        workspace.tri.global_topology = GlobalTopology::Euclidean;
        assert!(!workspace.requires_delaunay_certification());

        workspace.tri.tds.mark_topology_modified_for_test();
        assert!(workspace.requires_delaunay_certification());
    }

    impl FinalDelaunayEnforcement {
        const fn without_global_repair_fallback(self) -> Self {
            match self {
                Self::Strict {
                    batch_repair_policy,
                    ..
                } => Self::Strict {
                    batch_repair_policy,
                    use_global_repair_fallback: false,
                },
                Self::Disabled => Self::Disabled,
            }
        }
    }

    impl ConstructionOptions {
        /// Disables the D<4 global repair fallback in construction tests.
        #[must_use]
        pub(crate) const fn without_global_repair_fallback(mut self) -> Self {
            self.final_delaunay = self.final_delaunay.without_global_repair_fallback();
            self
        }
    }

    fn synthetic_delaunay_verification_error() -> DelaunayTriangulationValidationError {
        DelaunayTriangulationValidationError::VerificationFailed {
            source: DelaunayVerificationError::from(DelaunayRepairError::PostconditionFailed {
                reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected {
                    simplex_count: 1,
                }),
            })
            .into(),
        }
    }

    #[test]
    fn test_random_point_generation_error_variant_preserved() {
        let source = RandomPointGenerationError::InvalidCoordinateRange {
            source: CoordinateRangeError::NonIncreasing {
                ordering: CoordinateRangeOrdering::Decreasing,
                min: 5.0,
                max: 1.0,
            },
        };
        let err = DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::RandomPointGeneration {
                source: source.clone(),
            },
        };

        assert!(!matches!(
            &err,
            DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::GeometricDegeneracy { .. }
            }
        ));

        let mut current_source = std::error::Error::source(&err);
        let mut preserved_source = None;
        while let Some(source_error) = current_source {
            if let Some(random_source) = source_error.downcast_ref::<RandomPointGenerationError>() {
                preserved_source = Some(random_source);
                break;
            }
            current_source = source_error.source();
        }
        let preserved_source =
            preserved_source.expect("RandomPointGeneration should preserve its typed source");
        assert_eq!(preserved_source, &source);
    }

    #[test]
    fn test_delaunay_error_preserves_random_builder_error_source() {
        let error = DelaunayError::from(RandomTriangulationBuilderError::PointCount {
            source: RandomPointCountError::InsufficientPoints {
                actual: 2,
                expected: 3,
                dimension: 2,
            },
        });

        assert_matches!(
            error,
            DelaunayError::Construction {
                source,
            } if matches!(
                source.as_ref(),
                DelaunayTriangulationConstructionError::Triangulation { source:
                    DelaunayConstructionFailure::InsufficientVertices {
                        dimension: 2,
                        source: SimplexValidationError::VertexCountMismatch {
                            actual: 2,
                            expected: 3,
                            dimension: 2,
                        },
                    },
                 }
            )
        );
    }

    #[test]
    fn test_delaunay_constructors_default_to_pl_manifold_mode() {
        init_tracing();
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        let dt_new: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        assert_eq!(dt_new.topology_guarantee(), TopologyGuarantee::PLManifold);

        let dt_empty: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::empty();
        assert_eq!(dt_empty.topology_guarantee(), TopologyGuarantee::PLManifold);

        let dt_with_kernel: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulationBuilder::new(&vertices)
                .build_with_kernel(&FastKernel::new())
                .unwrap();
        assert_eq!(
            dt_with_kernel.topology_guarantee(),
            TopologyGuarantee::PLManifold
        );

        let dt_from_tds: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::try_restore_from_tds_with_topology_context(
                dt_new.into_triangulation().into_tds(),
                FastKernel::new(),
                TopologyGuarantee::DEFAULT,
                GlobalTopology::DEFAULT,
            )
            .unwrap();
        assert_eq!(
            dt_from_tds.topology_guarantee(),
            TopologyGuarantee::PLManifold
        );
    }

    #[test]
    fn test_finalize_bulk_construction_validates_pseudomanifold_topology() {
        init_tracing();
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0]).unwrap(),
            vertex!([0.0, 2.0]).unwrap(),
            vertex!([2.0, 1.0]).unwrap(),
        ];
        let mut dt = into_batch_workspace(
            DelaunayTriangulation::builder(&vertices)
                .topology_guarantee(TopologyGuarantee::Pseudomanifold)
                .build()
                .unwrap(),
        );
        assert!(
            dt.tri.tds.number_of_simplices() > 1,
            "regression setup needs an interior facet"
        );

        dt.tri.tds.clear_all_neighbors();

        let err = dt
            .finalize_bulk_construction(
                ValidationPolicy::OnSuspicion,
                DelaunayRepairPolicy::Never,
                FinalDelaunayEnforcement::Strict {
                    batch_repair_policy: DelaunayRepairPolicy::Never,
                    use_global_repair_fallback: true,
                },
                &[],
                &[],
                None,
            )
            .unwrap_err();

        assert_matches!(
            err,
            DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::FinalTopologyValidation { .. }
            }
        );
    }

    #[test]
    fn test_finalize_bulk_construction_restores_global_repair_fallback_policy() {
        init_tracing();
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0]).unwrap(),
            vertex!([0.0, 2.0]).unwrap(),
        ];
        let mut dt = into_batch_workspace(
            DelaunayTriangulation::builder(&vertices)
                .topology_guarantee(TopologyGuarantee::Pseudomanifold)
                .build()
                .unwrap(),
        );

        dt.insertion_state.delaunay_repair_policy = DelaunayRepairPolicy::Never;
        dt.insertion_state.use_global_repair_fallback = true;
        dt.finalize_bulk_construction(
            dt.tri.validation_policy,
            DelaunayRepairPolicy::EveryInsertion,
            FinalDelaunayEnforcement::Strict {
                batch_repair_policy: DelaunayRepairPolicy::Never,
                use_global_repair_fallback: false,
            },
            &[],
            &[],
            None,
        )
        .expect("valid triangulation should finalize");

        assert_eq!(
            dt.insertion_state.delaunay_repair_policy,
            DelaunayRepairPolicy::EveryInsertion,
            "bulk finalization should restore the caller's repair policy"
        );
        assert!(
            !dt.insertion_state.use_global_repair_fallback,
            "bulk finalization should restore the caller's fallback policy"
        );
    }

    #[test]
    fn test_seeded_construction_preserves_disabled_global_repair_fallback_policy() {
        init_tracing();
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0]).unwrap(),
            vertex!([0.0, 2.0]).unwrap(),
        ];
        let kernel = RobustKernel::<f64>::new();
        let options = ConstructionOptions::default().without_global_repair_fallback();

        let stats_dt = DelaunayTriangulationBuilder::new(&vertices)
            .topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .construction_options(options)
            .build_with_kernel_and_statistics(&kernel)
            .expect("stats construction should succeed")
            .0;
        assert!(
            !stats_dt.insertion_state.use_global_repair_fallback,
            "stats construction should preserve the disabled fallback policy"
        );

        let no_stats_dt = DelaunayTriangulationBuilder::new(&vertices)
            .topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .construction_options(options)
            .build_with_kernel(&kernel)
            .expect("non-stats construction should succeed");
        assert!(
            !no_stats_dt.insertion_state.use_global_repair_fallback,
            "non-stats construction should preserve the disabled fallback policy"
        );
    }

    macro_rules! test_batch_construction {
        ($dim:expr, [$($simplex_coords:expr),+ $(,)?], $interior_point:expr) => {
            pastey::paste! {
                #[test]
                fn [<test_batch_construction_ $dim d>]() {
                    init_tracing();
                    let mut vertices: Vec<Vertex<(), $dim>> = vec![
                        $(vertex!($simplex_coords).unwrap()),+
                    ];
                    vertices.push(vertex!($interior_point).unwrap());

                    let expected_vertices = vertices.len();
                    let dt: DelaunayTriangulation<_, (), (), $dim> =
                        DelaunayTriangulation::builder(&vertices).build().unwrap();

                    assert_eq!(dt.number_of_vertices(), expected_vertices);
                    assert!(dt.number_of_simplices() > 1);
                }
            }
        };
    }

    test_batch_construction!(2, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [0.5, 0.5]);

    test_batch_construction!(
        3,
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ],
        [0.2, 0.2, 0.2]
    );

    test_batch_construction!(
        4,
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ],
        [0.2, 0.2, 0.2, 0.2]
    );

    test_batch_construction!(
        5,
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0]
        ],
        [0.2, 0.2, 0.2, 0.2, 0.2]
    );

    #[test]
    fn test_with_kernel_fast_kernel() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        let dt: DelaunayTriangulation<FastKernel<f64>, (), (), 2> =
            DelaunayTriangulationBuilder::new(&vertices)
                .build_with_kernel(&FastKernel::new())
                .unwrap();

        assert_eq!(dt.number_of_vertices(), 3);
        assert_eq!(dt.number_of_simplices(), 1);
    }

    #[test]
    fn test_with_kernel_robust_kernel() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        let dt: DelaunayTriangulation<RobustKernel<f64>, (), (), 2> =
            DelaunayTriangulationBuilder::new(&vertices)
                .build_with_kernel(&RobustKernel::new())
                .unwrap();

        assert_eq!(dt.number_of_vertices(), 3);
        assert_eq!(dt.number_of_simplices(), 1);
    }

    #[test]
    fn test_with_kernel_insufficient_vertices_2d() {
        init_tracing();
        let vertices = vec![vertex!([0.0, 0.0]).unwrap(), vertex!([1.0, 0.0]).unwrap()];

        let result: Result<DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 2>, _> =
            DelaunayTriangulationBuilder::new(&vertices).build();

        match result.unwrap_err() {
            DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::InsufficientVertices { dimension, .. },
            } => assert_eq!(dimension, 2),
            other => panic!("Expected InsufficientVertices error, got {other:?}"),
        }
    }

    #[test]
    fn test_with_kernel_insufficient_vertices_3d() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
        ];

        let result: Result<DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 3>, _> =
            DelaunayTriangulationBuilder::new(&vertices).build();

        match result.unwrap_err() {
            DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::InsufficientVertices { dimension, .. },
            } => assert_eq!(dimension, 3),
            other => panic!("Expected InsufficientVertices error, got {other:?}"),
        }
    }

    #[test]
    fn initial_order_fallback_preserves_terminal_duplicate_uuid() {
        let origin = vertex!([0.0, 0.0]).unwrap();
        let vertices: [Vertex<(), 2>; 4] = [
            origin,
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0]).unwrap(),
            Vertex::try_new_with_uuid(Point::try_new([0.0, 2.0]).unwrap(), origin.uuid(), None)
                .unwrap(),
        ];
        let options = ConstructionOptions::default()
            .with_insertion_order(InsertionOrderStrategy::Input)
            .with_initial_simplex_strategy(InitialSimplexStrategy::Balanced)
            .with_dedup_policy(DedupPolicy::Off)
            .with_retry_policy(RetryPolicy::Disabled);
        let build = || DelaunayTriangulationBuilder::new(&vertices).construction_options(options);
        for error in [
            build().build().unwrap_err(),
            build().build_with_statistics().unwrap_err().error,
        ] {
            assert_matches!(error, DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::Tds {
                    reason: TdsConstructionFailure::DuplicateUuid { uuid, .. },
                }
            } if uuid == origin.uuid());
        }
    }

    #[test]
    fn test_with_kernel_aborts_on_duplicate_uuid_in_insertion_loop() {
        init_tracing();
        let mut vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0]).unwrap(),
            vertex!([0.0, 2.0]).unwrap(),
        ];

        let dup_uuid = vertices[0].uuid();
        vertices.push(
            Vertex::try_new_with_uuid(
                Point::try_new([0.25, 0.25]).expect("finite point coordinates"),
                dup_uuid,
                None,
            )
            .unwrap(),
        );

        let result: Result<DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 2>, _> =
            DelaunayTriangulationBuilder::new(&vertices).build();

        match result.unwrap_err() {
            DelaunayTriangulationConstructionError::Triangulation {
                source:
                    DelaunayConstructionFailure::Tds {
                        reason: TdsConstructionFailure::DuplicateUuid { entity: _, uuid },
                    },
            } => assert_eq!(uuid, dup_uuid),
            other => panic!("Expected DuplicateUuid error, got {other:?}"),
        }

        // The statistics path must also stop at the original error. Only
        // the initial simplex was inserted, even with retries available.
        let options = ConstructionOptions::default()
            .with_insertion_order(InsertionOrderStrategy::Input)
            .with_initial_simplex_strategy(InitialSimplexStrategy::First)
            .with_retry_policy(RetryPolicy::Shuffled {
                attempts: NonZeroUsize::MIN,
                base_seed: Some(7),
            });
        let err = DelaunayTriangulation::builder(&vertices)
            .construction_options(options)
            .build_with_statistics()
            .unwrap_err();
        assert_matches!(
            err.error,
            DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::Tds {
                    reason: TdsConstructionFailure::DuplicateUuid { uuid, .. },
                },
            } if uuid == dup_uuid
        );
        assert_eq!(err.statistics.inserted, 3);
    }

    #[test]
    fn shuffled_statistics_preserve_degeneracy_after_retry_exhaustion() {
        // No permutation of this input can form an initial triangle.
        let vertices = [0.0, 1.0, 2.0, 3.0].map(|x| vertex![x, 0.0].unwrap());
        let options = ConstructionOptions::default()
            .with_insertion_order(InsertionOrderStrategy::Input)
            .with_initial_simplex_strategy(InitialSimplexStrategy::First)
            .with_retry_policy(RetryPolicy::DebugOnlyShuffled {
                attempts: NonZeroUsize::MIN,
                base_seed: Some(7),
            });
        let err = DelaunayTriangulation::builder(&vertices)
            .construction_options(options)
            .build_with_statistics()
            .unwrap_err();
        let DelaunayTriangulationConstructionError::Triangulation {
            source:
                DelaunayConstructionFailure::ShuffledRetryExhausted {
                    attempt_count,
                    source,
                },
        } = err.error
        else {
            panic!("expected shuffled retry exhaustion, got {:?}", err.error);
        };
        assert_eq!(attempt_count, 2);
        assert_matches!(
            *source,
            DelaunayConstructionRetryFailure::Construction { source }
                if matches!(*source, DelaunayTriangulationConstructionError::Triangulation {
                    source: DelaunayConstructionFailure::GeometricDegeneracy { .. },
                })
        );
        assert_eq!(err.statistics.inserted, 0);
        assert_eq!(err.statistics.total_attempts, 0);
    }

    #[test]
    fn test_batch_3d_construction_with_extra_vertex_triggers_incremental_repair() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.3, 0.3, 0.3]).unwrap(),
        ];
        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        assert_eq!(dt.number_of_vertices(), 5);
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn test_batch_3d_construction_statistics_with_extra_vertex_triggers_incremental_repair() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.3, 0.3, 0.3]).unwrap(),
        ];
        let (dt, stats) = DelaunayTriangulation::builder(&vertices)
            .build_with_statistics()
            .unwrap();
        assert_eq!(dt.number_of_vertices(), 5);
        assert_eq!(stats.inserted, 5);
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn test_batch_4d_every_n_repair_cadence_runs_with_pending_seeds() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.2, 0.2, 0.2, 0.2]).unwrap(),
            vertex!([0.35, 0.25, 0.15, 0.3]).unwrap(),
        ];

        let kernel = RobustKernel::<f64>::new();
        let options = ConstructionOptions::default()
            .with_batch_repair_policy(DelaunayRepairPolicy::EveryN(NonZeroUsize::new(2).unwrap()));
        let (dt, stats) = DelaunayTriangulationBuilder::new(&vertices)
            .construction_options(options)
            .build_with_kernel_and_statistics(&kernel)
            .expect("EveryN batch repair should finish");

        assert_eq!(dt.number_of_vertices(), vertices.len());
        assert_eq!(stats.inserted, vertices.len());
        assert_eq!(stats.telemetry.local_repair_calls, 1);
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn construction_options_default_uses_batch_repair_cadence() {
        assert_eq!(
            ConstructionOptions::default().initial_simplex_strategy(),
            InitialSimplexStrategy::MaxVolume
        );
        assert_eq!(
            ConstructionOptions::default().batch_repair_policy(),
            DelaunayRepairPolicy::EveryInsertion
        );
        assert!(ConstructionOptions::default().enforces_final_delaunay());
        assert_eq!(
            DelaunayRepairPolicy::default(),
            DelaunayRepairPolicy::EveryInsertion
        );
    }

    #[test]
    fn construction_options_builder_roundtrip() {
        let opts = ConstructionOptions::default()
            .with_insertion_order(InsertionOrderStrategy::Input)
            .with_dedup_policy(DedupPolicy::Exact)
            .with_batch_repair_policy(DelaunayRepairPolicy::EveryN(NonZeroUsize::new(4).unwrap()))
            .with_retry_policy(RetryPolicy::Disabled);

        assert_eq!(opts.insertion_order(), InsertionOrderStrategy::Input);
        assert_eq!(opts.dedup_policy(), DedupPolicy::Exact);
        assert_eq!(
            opts.batch_repair_policy(),
            DelaunayRepairPolicy::EveryN(NonZeroUsize::new(4).unwrap())
        );
        assert_eq!(opts.retry_policy(), RetryPolicy::Disabled);
        assert!(opts.enforces_final_delaunay());

        let non_enforcing = opts.without_final_delaunay_enforcement();
        assert!(!non_enforcing.enforces_final_delaunay());
        assert_eq!(
            non_enforcing.batch_repair_policy(),
            DelaunayRepairPolicy::Never
        );

        let late_repair_policy = non_enforcing
            .with_batch_repair_policy(DelaunayRepairPolicy::EveryN(NonZeroUsize::new(8).unwrap()));
        assert!(!late_repair_policy.enforces_final_delaunay());
        assert_eq!(
            late_repair_policy.batch_repair_policy(),
            DelaunayRepairPolicy::Never
        );
        assert_eq!(late_repair_policy, non_enforcing);
    }

    #[test]
    fn construction_options_global_repair_fallback_toggle() {
        let default_opts = ConstructionOptions::default();
        assert!(default_opts.final_delaunay.use_global_repair_fallback());

        let disabled_opts = default_opts.without_global_repair_fallback();
        assert!(!disabled_opts.final_delaunay.use_global_repair_fallback());

        let chained_opts = ConstructionOptions::default()
            .with_insertion_order(InsertionOrderStrategy::Input)
            .without_global_repair_fallback()
            .with_retry_policy(RetryPolicy::Disabled);
        assert!(!chained_opts.final_delaunay.use_global_repair_fallback());
        assert_eq!(
            chained_opts.insertion_order(),
            InsertionOrderStrategy::Input
        );
        assert_eq!(chained_opts.retry_policy(), RetryPolicy::Disabled);
    }

    #[test]
    fn construction_statistics_bound_external_attempt_counts() {
        let mut summary = ConstructionStatistics::default();
        for attempts in [usize::MAX, usize::MAX - 1] {
            summary.record_insertion(&InsertionStatistics {
                attempts,
                simplices_removed_during_repair: 0,
                result: InsertionResult::Inserted,
            });
        }
        assert_eq!(summary.inserted, 2);
        assert_eq!(summary.total_attempts, usize::MAX);
        assert_eq!(summary.max_attempts, usize::MAX);
        assert_eq!(summary.attempts_histogram.last(), Some(&2));
        summary.skipped_duplicate = usize::MAX;
        summary.skipped_degeneracy = 1;
        assert_eq!(summary.total_skipped(), usize::MAX);
    }

    #[test]
    fn construction_statistics_record_insertion_tracks_inserted_common_fields() {
        let mut summary = ConstructionStatistics::default();
        let stats = InsertionStatistics {
            attempts: 3,
            simplices_removed_during_repair: 4,
            result: InsertionResult::Inserted,
        };

        summary.record_insertion(&stats);

        assert_eq!(summary.inserted, 1);
        assert_eq!(summary.skipped_duplicate, 0);
        assert_eq!(summary.skipped_degeneracy, 0);
        assert_eq!(summary.total_attempts, 3);
        assert_eq!(summary.max_attempts, 3);
        assert_eq!(summary.attempts_histogram.get(3).copied().unwrap_or(0), 1);
        assert_eq!(summary.used_perturbation, 1);
        assert_eq!(summary.simplices_removed_total, 4);
        assert_eq!(summary.simplices_removed_max, 4);
        assert_eq!(stats.attempts, 3);
        assert_matches!(stats.result, InsertionResult::Inserted);
    }

    #[test]
    fn construction_statistics_record_insertion_tracks_skipped_variants() {
        let mut summary = ConstructionStatistics::default();
        let skipped_duplicate = InsertionStatistics {
            attempts: 1,
            simplices_removed_during_repair: 0,
            result: InsertionResult::SkippedDuplicate,
        };
        let skipped_degeneracy = InsertionStatistics {
            attempts: 2,
            simplices_removed_during_repair: 5,
            result: InsertionResult::SkippedDegeneracy,
        };

        summary.record_insertion(&skipped_duplicate);
        summary.record_insertion(&skipped_degeneracy);

        assert_eq!(summary.inserted, 0);
        assert_eq!(summary.skipped_duplicate, 1);
        assert_eq!(summary.skipped_degeneracy, 1);
        assert_eq!(summary.total_skipped(), 2);
        assert_eq!(summary.total_attempts, 3);
        assert_eq!(summary.max_attempts, 2);
        assert_eq!(summary.attempts_histogram.get(1).copied().unwrap_or(0), 1);
        assert_eq!(summary.attempts_histogram.get(2).copied().unwrap_or(0), 1);
        assert_eq!(summary.used_perturbation, 1);
        assert_eq!(summary.simplices_removed_total, 5);
        assert_eq!(summary.simplices_removed_max, 5);
    }

    #[test]
    fn construction_statistics_record_skip_sample_caps_at_eight_samples() {
        let mut summary = ConstructionStatistics::default();
        for index in 0..10 {
            let sample_index_u32 = u32::try_from(index).unwrap();
            let coordinate_base = <f64 as std::convert::From<u32>>::from(sample_index_u32);
            summary.record_skip_sample(ConstructionSkipSample {
                index,
                uuid: Uuid::from_u128(
                    <u128 as std::convert::From<u32>>::from(sample_index_u32) + 1,
                ),
                coords: vec![
                    coordinate_base,
                    coordinate_base + 0.5,
                    coordinate_base + 1.0,
                ],
                coords_available: true,
                attempts: index + 1,
                error: InsertionError::DuplicateCoordinates {
                    coordinates: CoordinateValues::from([
                        coordinate_base,
                        coordinate_base + 0.5,
                        coordinate_base + 1.0,
                    ]),
                },
            });
        }

        assert_eq!(summary.skip_samples.len(), 8);
        assert_eq!(summary.skip_samples.first().map(|s| s.index), Some(0));
        assert_eq!(summary.skip_samples.last().map(|s| s.index), Some(7));
        assert_eq!(
            summary.skip_samples.last().map(|s| s.uuid),
            Some(Uuid::from_u128(8))
        );
    }

    #[test]
    fn construction_statistics_records_slowest_insertion_samples() {
        let mut summary = ConstructionStatistics::default();
        for index in 0..10 {
            let sample_index_u32 = u32::try_from(index).unwrap();
            summary.record_slow_insertion_sample(ConstructionSlowInsertionSample {
                index,
                uuid: Uuid::from_u128(
                    <u128 as std::convert::From<u32>>::from(sample_index_u32) + 1,
                ),
                attempts: 1,
                result: InsertionResult::Inserted,
                elapsed_nanos: <u64 as std::convert::From<u32>>::from(sample_index_u32) * 1_000,
                simplices_after: index,
                locate_calls: 1,
                locate_walk_steps_total: index,
                conflict_region_calls: 1,
                conflict_region_simplices_total: index,
                cavity_insertion_calls: 1,
                global_conflict_scans: 0,
                hull_extension_calls: 0,
                topology_validation_calls: 1,
            });
        }

        assert_eq!(summary.slow_insertions.len(), 8);
        assert_eq!(summary.slow_insertions.first().map(|s| s.index), Some(9));
        assert_eq!(summary.slow_insertions.last().map(|s| s.index), Some(2));
        assert!(
            summary
                .slow_insertions
                .windows(2)
                .all(|pair| pair[0].elapsed_nanos >= pair[1].elapsed_nanos)
        );
    }

    #[test]
    fn log_bulk_progress_if_due_updates_progress_state_only_when_due() {
        let sample = BatchProgressSample {
            bulk_processed: 5,
            bulk_inserted: 4,
            bulk_skipped: 1,
            simplex_count: 7,
            perturbation_seed: 0xCAFE,
        };

        let mut disabled = None;
        log_bulk_progress_if_due(sample, &mut disabled);
        assert!(disabled.is_none());

        let mut state = Some(BatchProgressState {
            input_vertices: 13,
            initial_simplex_vertices: 3,
            bulk_vertices: 10,
            progress_every: 5,
            started: Instant::now(),
            last_progress: Instant::now(),
            last_processed: 0,
        });

        log_bulk_progress_if_due(
            BatchProgressSample {
                bulk_processed: 0,
                ..sample
            },
            &mut state,
        );
        assert_eq!(state.as_ref().unwrap().last_processed, 0);

        log_bulk_progress_if_due(
            BatchProgressSample {
                bulk_processed: 3,
                ..sample
            },
            &mut state,
        );
        assert_eq!(state.as_ref().unwrap().last_processed, 0);

        log_bulk_progress_if_due(sample, &mut state);
        assert_eq!(state.as_ref().unwrap().last_processed, 5);

        log_bulk_progress_if_due(
            BatchProgressSample {
                bulk_processed: 10,
                bulk_inserted: 8,
                bulk_skipped: 2,
                simplex_count: 11,
                perturbation_seed: 0xBEEF,
            },
            &mut state,
        );
        assert_eq!(state.as_ref().unwrap().last_processed, 10);
    }

    #[test]
    fn test_vertex_coords_f64_converts_f64_vertex_coords() {
        init_tracing();
        let vertex: Vertex<(), 3> = vertex!([1.25, -2.5, 3.75]).unwrap();

        assert_eq!(vertex_coords_f64(&vertex), Some(vec![1.25, -2.5, 3.75]));
    }

    #[test]
    fn test_vertex_coords_f64_rejects_non_finite_coords() {
        init_tracing();
        assert!(Point::<3>::try_new([1.0, f64::NAN, 3.0]).is_err());
        assert!(Point::<3>::try_new([1.0, f64::INFINITY, 3.0]).is_err());
    }

    fn coord_sequence_2d(vertices: &[Vertex<(), 2>]) -> Vec<[f64; 2]> {
        vertices.iter().map(|v| *v.point().coords()).collect()
    }

    #[test]
    fn order_vertices_input_preserves_order() {
        init_tracing();
        let vertices = vec![
            vertex!([2.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
        ];
        let expected = coord_sequence_2d(&vertices);

        let ordered = order_vertices_by_strategy(vertices, InsertionOrderStrategy::Input, false);

        assert_eq!(coord_sequence_2d(&ordered), expected);
    }

    #[test]
    fn preprocess_hilbert_with_dedup_off_preserves_duplicate_vertices() {
        init_tracing();
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
        ];

        let preprocess = TestDelaunay::<2>::preprocess_vertices_for_construction(
            &vertices,
            DedupPolicy::Off,
            InsertionOrderStrategy::Hilbert,
            InitialSimplexStrategy::First,
        )
        .expect("preprocessing with dedup off should preserve duplicate vertices");

        assert_eq!(preprocess.primary_slice(&vertices).len(), vertices.len());
    }

    #[test]
    fn dedup_exact_without_grid() {
        init_tracing();
        let vertices = vec![
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        let mut grid = HashGridIndex::try_new(1e-10).unwrap();
        grid.remove_vertex(&0, &[f64::NAN; 2]);
        let unique = dedup_vertices_exact_hash_grid(vertices, &mut grid);

        assert_eq!(
            coord_sequence_2d(&unique),
            vec![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]
        );
    }

    #[test]
    fn dedup_grid_fallback_preserves_first_vertex_and_order() {
        let vertices: Vec<_> = [[1e6, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [1e6, 0.0]]
            .into_iter()
            .enumerate()
            .map(|(i, p)| vertex!(p; data = i).unwrap())
            .collect();
        let mut grid = HashGridIndex::try_new(1e-12).unwrap();
        assert!(!hash_grid_usable_for_vertices(&grid, &vertices));
        let kept = dedup_vertices_exact_hash_grid(vertices.clone(), &mut grid);
        assert_eq!(kept.len(), 4);
        for (actual, expected) in kept.iter().zip(&vertices) {
            assert_eq!(actual.uuid(), expected.uuid());
            assert_eq!(actual.point(), expected.point());
            assert_eq!(actual.data(), expected.data());
        }
    }

    #[test]
    fn dedup_grid_fallback_matches_distance_scan() {
        fn check<const D: usize>() {
            let epsilon = 0.055_f64;
            let vertices: Vec<_> = [
                (-2.0_f64.powi(-65), 0.0),
                (epsilon.next_down(), 0.0),
                (0.0, 1.0),
                (1e15, 0.0),
            ]
            .into_iter()
            .map(|(x, y)| {
                let mut coords = [0.0; D];
                coords[0] = x;
                coords[1] = y;
                vertex!(coords).unwrap()
            })
            .collect();
            let mut grid = HashGridIndex::try_new(epsilon).unwrap();
            assert!(!hash_grid_usable_for_vertices(&grid, &vertices));
            let expected = dedup_vertices_epsilon_n2(vertices.clone(), epsilon);
            assert_eq!(expected.len(), 3);
            let kept = dedup_vertices_epsilon_hash_grid(vertices, epsilon, &mut grid);
            assert!(
                kept.iter()
                    .map(Vertex::uuid)
                    .eq(expected.iter().map(Vertex::uuid))
            );
        }
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
    }

    #[test]
    fn dedup_exact_grid_fallback() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0]).unwrap(),
        ];
        let mut grid = HashGridIndex::<2, usize>::try_new(1.0e-10).unwrap();

        let unique = dedup_vertices_exact_hash_grid(vertices, &mut grid);

        assert_eq!(coord_sequence_2d(&unique), vec![[0.0, 0.0], [1.0, 0.0]]);

        let vertices_6d = vec![
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        ];
        let mut unusable_grid = HashGridIndex::<6, usize>::try_new(1.0e-10).unwrap();

        let fallback_unique = dedup_vertices_exact_hash_grid(vertices_6d, &mut unusable_grid);

        assert_eq!(fallback_unique.len(), 1);
    }

    #[test]
    fn epsilon_dedup_distance_scan_paths() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([0.09, 0.0]).unwrap(),
            vertex!([0.25, 0.0]).unwrap(),
        ];

        let unique = dedup_vertices_epsilon_n2(vertices, 0.1);

        assert_eq!(coord_sequence_2d(&unique), vec![[0.0, 0.0], [0.25, 0.0]]);

        let zero_epsilon_vertices =
            vec![vertex!([0.0, 0.0]).unwrap(), vertex!([0.0, 0.0]).unwrap()];
        let zero_epsilon_unique = dedup_vertices_epsilon_n2(zero_epsilon_vertices, 0.0);
        assert_eq!(zero_epsilon_unique.len(), 2);

        assert!(Point::<2>::try_new([f64::NAN, 0.0]).is_err());

        let vertices_6d = vec![
            vertex!([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.01, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        ];
        let fallback_unique = dedup_vertices_epsilon_n2(vertices_6d, 0.1);
        assert_eq!(fallback_unique.len(), 1);
    }

    #[test]
    fn dedup_epsilon_grid_fallback() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([0.05, 0.0]).unwrap(),
            vertex!([0.25, 0.0]).unwrap(),
        ];
        let mut grid = HashGridIndex::<2, usize>::try_new(0.1).unwrap();

        let unique = dedup_vertices_epsilon_hash_grid(vertices, 0.1, &mut grid);

        assert_eq!(coord_sequence_2d(&unique), vec![[0.0, 0.0], [0.25, 0.0]]);

        let fallback_vertices = vec![vertex!([0.0, 0.0]).unwrap(), vertex!([0.05, 0.0]).unwrap()];
        let mut unusable_grid = HashGridIndex::<2, usize>::try_new(0.1).unwrap();
        unusable_grid.remove_vertex(&0, &[f64::NAN, 0.0]);

        let fallback_unique =
            dedup_vertices_epsilon_hash_grid(fallback_vertices, 0.1, &mut unusable_grid);

        assert_eq!(fallback_unique.len(), 1);
    }

    #[test]
    fn epsilon_dedup_hash_grid_handles_extreme_finite_coordinates() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0e308, 1.0e308]).unwrap(),
            vertex!([1.5e308, 0.0]).unwrap(),
        ];
        let mut grid = HashGridIndex::<2, usize>::try_new(1.5e308).unwrap();

        let unique = dedup_vertices_epsilon_hash_grid(vertices, 1.5e308, &mut grid);

        assert_eq!(unique.len(), 2);
    }

    #[test]
    fn preprocess_falls_back_when_grid_unusable() {
        init_tracing();
        let exact_vertices = vec![
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        ];

        let exact = TestDelaunay::<6>::preprocess_vertices_for_construction(
            &exact_vertices,
            DedupPolicy::Exact,
            InsertionOrderStrategy::Input,
            InitialSimplexStrategy::First,
        )
        .unwrap();

        assert_eq!(exact.primary_slice(&exact_vertices).len(), 2);
        assert!(exact.grid_cell_size().is_none());

        let epsilon_vertices = vec![
            vertex!([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.01, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.5, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        ];

        let epsilon = TestDelaunay::<6>::preprocess_vertices_for_construction(
            &epsilon_vertices,
            DedupPolicy::try_epsilon(0.1).unwrap(),
            InsertionOrderStrategy::Input,
            InitialSimplexStrategy::First,
        )
        .unwrap();

        assert_eq!(epsilon.primary_slice(&epsilon_vertices).len(), 2);
        assert!(epsilon.grid_cell_size().is_none());
    }

    #[test]
    fn preprocess_zero_epsilon_keeps_base() {
        init_tracing();
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
        ];

        let preprocess = TestDelaunay::<3>::preprocess_vertices_for_construction(
            &vertices,
            DedupPolicy::try_epsilon(0.0).unwrap(),
            InsertionOrderStrategy::Input,
            InitialSimplexStrategy::Balanced,
        )
        .unwrap();

        assert!(preprocess.grid_cell_size().is_some());
        assert_eq!(preprocess.primary_slice(&vertices).len(), vertices.len());
        assert_eq!(preprocess.fallback_slices().count(), 0);
    }

    #[test]
    fn hash_grid_from_validated_cell_size_rejects_invalid_internal_tolerance() {
        init_tracing();
        let error = hash_grid_from_validated_cell_size::<3, usize>(0.0)
            .expect_err("invalid internal hash-grid tolerance should fail");

        assert_matches!(
            error,
            DelaunayTriangulationConstructionError::Triangulation { source:
                DelaunayConstructionFailure::SpatialIndexConstruction {
                    reason: SpatialIndexConstructionFailure::NonPositiveCellSize { value }
                }
             } if value == CoordinateConversionValue::from_f64(0.0)
        );
    }

    #[test]
    fn hilbert_rejects_nonfinite_coords_at_point_boundary() {
        init_tracing();
        assert!(Point::<2>::try_new([f64::NAN, 0.0]).is_err());
    }

    #[test]
    fn hilbert_fallback_for_unsupported_dim() {
        init_tracing();
        let vertices = vec![vertex!([1.0; 17]).unwrap(), vertex!([0.0; 17]).unwrap()];

        let ordered = order_vertices_hilbert(vertices, true);

        assert!(coords_equal_exact(ordered[0].point().coords(), &[0.0; 17]));
        assert!(coords_equal_exact(ordered[1].point().coords(), &[1.0; 17]));
    }

    #[test]
    fn test_select_balanced_simplex_indices_insufficient_vertices() {
        init_tracing();
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
        ];

        let result = select_balanced_simplex_indices(&vertices);
        assert!(result.is_none());
    }

    #[test]
    fn test_select_balanced_simplex_indices_non_finite_coords_rejected_at_point_boundary() {
        init_tracing();
        assert!(Point::<3>::try_new([f64::NAN, 0.0, 0.0]).is_err());
    }

    macro_rules! max_volume_axis_simplex_test {
        ($test_name:ident, $dimension:literal, [$($coords:expr),+ $(,)?], [$($expected_idx:expr),+ $(,)?]) => {
            #[test]
            fn $test_name() {
                init_tracing();
                let vertices: Vec<Vertex<(), $dimension>> = vec![$(vertex!($coords).unwrap()),+];

                let result = select_max_volume_simplex_indices(&vertices)
                    .expect("max-volume simplex selection failed");
                let expected_indices = [$($expected_idx),+];

                assert_eq!(result.len(), expected_indices.len());
                for expected_idx in expected_indices {
                    assert!(
                        result.contains(&expected_idx),
                        "expected selected simplex {result:?} to contain vertex index {expected_idx}"
                    );
                }
            }
        };
    }

    max_volume_axis_simplex_test!(
        test_select_max_volume_simplex_indices_prefers_largest_triangle_2d,
        2,
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [10.0, 0.0],
            [0.0, 10.0],
            [1.0, 1.0],
        ],
        [0, 3, 4]
    );

    max_volume_axis_simplex_test!(
        test_select_max_volume_simplex_indices_prefers_largest_tetrahedron,
        3,
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ],
        [0, 4, 5, 6]
    );

    max_volume_axis_simplex_test!(
        test_select_max_volume_simplex_indices_prefers_largest_simplex_4d,
        4,
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [10.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0, 10.0],
        ],
        [0, 5, 6, 7, 8]
    );

    max_volume_axis_simplex_test!(
        test_select_max_volume_simplex_indices_prefers_largest_simplex_5d,
        5,
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [10.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 10.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 10.0],
        ],
        [0, 6, 7, 8, 9, 10]
    );

    #[test]
    fn test_select_max_volume_simplex_indices_rejects_degenerate_pool() {
        init_tracing();
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0, 0.0]).unwrap(),
            vertex!([3.0, 0.0, 0.0]).unwrap(),
        ];

        let result = select_max_volume_simplex_indices(&vertices);
        assert!(result.is_none());
    }

    #[test]
    fn test_reorder_vertices_for_simplex_valid_and_invalid() {
        init_tracing();
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([2.0, 2.0, 2.0]).unwrap(),
        ];

        let indices = [2_usize, 0, 3, 1];
        let reordered =
            reorder_vertices_for_simplex(&vertices, &indices).expect("expected valid reorder");

        let expected_first: Vec<[f64; 3]> =
            indices.iter().map(|&i| (&vertices[i]).into()).collect();
        let actual_first: Vec<[f64; 3]> = reordered.iter().take(4).map(Into::into).collect();
        assert_eq!(actual_first, expected_first);

        let remaining_expected: Vec<[f64; 3]> = vertices
            .iter()
            .enumerate()
            .filter(|(idx, _)| !indices.contains(idx))
            .map(|(_, v)| (*v).into())
            .collect();
        let remaining_actual: Vec<[f64; 3]> = reordered.iter().skip(4).map(Into::into).collect();
        assert_eq!(remaining_actual, remaining_expected);

        assert!(reorder_vertices_for_simplex(&vertices, &[0, 1, 2]).is_none());
        assert!(reorder_vertices_for_simplex(&vertices, &[0, 1, 1, 2]).is_none());
        assert!(reorder_vertices_for_simplex(&vertices, &[0, 1, 2, 99]).is_none());
    }

    #[test]
    fn test_preprocess_vertices_for_construction_balanced_sets_fallback() {
        init_tracing();
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([2.0, 2.0, 2.0]).unwrap(),
        ];

        let preprocess = DelaunayTriangulation::<AdaptiveKernel<f64>, (), (), 3>::preprocess_vertices_for_construction(
            &vertices,
            DedupPolicy::Off,
            InsertionOrderStrategy::Input,
            InitialSimplexStrategy::Balanced,
        )
        .expect("preprocess failed");

        assert_eq!(preprocess.primary_slice(&vertices).len(), vertices.len());
        let fallbacks: Vec<_> = preprocess.fallback_slices().collect();
        assert_eq!(fallbacks.len(), 1);
        assert!(
            fallbacks[0]
                .iter()
                .map(Vertex::uuid)
                .eq(vertices.iter().map(Vertex::uuid))
        );
        assert!(preprocess.grid_cell_size().is_some());
    }

    #[test]
    fn test_preprocess_vertices_for_construction_max_volume_sets_largest_simplex_first() {
        init_tracing();
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([10.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 10.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 10.0]).unwrap(),
        ];

        let preprocess = DelaunayTriangulation::<
            AdaptiveKernel<f64>,
            (),
            (),
            3,
        >::preprocess_vertices_for_construction(
            &vertices,
            DedupPolicy::Off,
            InsertionOrderStrategy::Input,
            InitialSimplexStrategy::MaxVolume,
        )
        .expect("preprocess failed");

        let primary = preprocess.primary_slice(&vertices);
        assert!(primary.len() >= 4);
        let first_simplex = &primary[..4];
        let first_simplex_contains = |expected_coords: [f64; 3]| {
            first_simplex.iter().any(|vertex| {
                vertex
                    .point()
                    .coords()
                    .iter()
                    .zip(expected_coords)
                    .all(|(actual, expected)| (*actual - expected).abs() <= f64::EPSILON)
            })
        };

        let fallbacks: Vec<_> = preprocess.fallback_slices().collect();
        assert_eq!(fallbacks.len(), 2);
        let balanced_indices = select_balanced_simplex_indices(&vertices).unwrap();
        let balanced = reorder_vertices_for_simplex(&vertices, &balanced_indices).unwrap();
        assert!(
            fallbacks[0]
                .iter()
                .map(Vertex::uuid)
                .eq(balanced.iter().map(Vertex::uuid))
        );
        assert!(
            fallbacks[1]
                .iter()
                .map(Vertex::uuid)
                .eq(vertices.iter().map(Vertex::uuid))
        );
        assert!(first_simplex_contains([0.0, 0.0, 0.0]));
        assert!(first_simplex_contains([10.0, 0.0, 0.0]));
        assert!(first_simplex_contains([0.0, 10.0, 0.0]));
        assert!(first_simplex_contains([0.0, 0.0, 10.0]));
    }

    #[test]
    fn exhausted_certification_retries_only_geometric_failures() {
        let structural = DelaunayTriangulationValidationError::VerificationFailed {
            source: Box::new(DelaunayVerificationError::from(DelaunayRepairError::from(
                FlipError::UnsupportedDimension { dimension: 1 },
            ))),
        };
        for (cause, terminal) in [
            (synthetic_delaunay_verification_error(), false),
            (structural, true),
        ] {
            let exhausted = DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::ShuffledRetryExhausted {
                    attempt_count: 2,
                    source: Box::new(DelaunayConstructionRetryFailure::DelaunayValidation {
                        source: Box::new(cause),
                    }),
                },
            };
            assert_eq!(
                TestDelaunay::<3>::is_non_retryable_construction_error(&exhausted),
                terminal
            );
        }
    }

    #[test]
    fn shuffled_exhaustion_preserves_order_fallback_for_geometric_failures_only() {
        let (vertices, preprocessed) = preprocess_retry_fixture();
        let degeneracy = TriangulationConstructionError::GeometricDegeneracy {
            message: "collinear initial prefix".to_owned(),
        };
        let duplicate = TriangulationConstructionError::Tds {
            source: TdsConstructionError::DuplicateUuid {
                entity: EntityKind::Vertex,
                uuid: vertices[0].uuid(),
            },
        };
        for (cause, terminal) in [(degeneracy, false), (duplicate, true)] {
            let exhausted = DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::ShuffledRetryExhausted {
                    attempt_count: 2,
                    source: Box::new(DelaunayConstructionRetryFailure::Construction {
                        source: Box::new(cause.into()),
                    }),
                },
            };
            let mut attempts = 0;
            let result = preprocessed.try_build(
                &vertices,
                TestDelaunay::<2>::is_non_retryable_construction_error,
                |order| {
                    attempts += 1;
                    if order[0].uuid() == vertices[0].uuid() {
                        Ok(())
                    } else {
                        Err(exhausted.clone())
                    }
                },
            );
            if terminal {
                assert_eq!(result, Err(exhausted));
                assert_eq!(attempts, 1);
            } else {
                result.unwrap();
                assert_eq!(attempts, 3);
            }
        }
    }

    #[test]
    fn preprocessed_orders_reach_base_and_stop_at_first_success() {
        let (vertices, preprocessed) = preprocess_retry_fixture();
        let expected = [vertices[2].uuid(), vertices[1].uuid(), vertices[0].uuid()];

        for success_at in 0..=3 {
            let mut visited = Vec::new();
            let result = preprocessed.try_build(
                &vertices,
                |_| false,
                |order| {
                    let attempt = visited.len();
                    visited.push(order[0].uuid());
                    if attempt == success_at {
                        Ok(attempt)
                    } else {
                        Err(attempt)
                    }
                },
            );

            assert_eq!(visited, expected[..(success_at + 1).min(3)]);
            let expected_result = if success_at < 3 {
                Ok(success_at)
            } else {
                Err(2)
            };
            assert_eq!(result, expected_result);
        }
    }

    #[test]
    #[expect(
        clippy::result_large_err,
        reason = "Exercises the existing by-value construction-statistics error contract"
    )]
    fn preprocessed_orders_aggregate_statistics_through_base() {
        let (vertices, preprocessed) = preprocess_retry_fixture();
        let expected = [vertices[2].uuid(), vertices[1].uuid(), vertices[0].uuid()];

        for success_at in 0..=3 {
            let mut visited = Vec::new();
            let result = preprocessed.try_build_with_statistics(
                &vertices,
                |_| false,
                |order| {
                    let attempt = visited.len();
                    visited.push(order[0].uuid());
                    let statistics = ConstructionStatistics {
                        inserted: attempt + 1,
                        total_attempts: 10 * (attempt + 1),
                        max_attempts: attempt + 1,
                        attempts_histogram: vec![0, attempt + 1],
                        ..ConstructionStatistics::default()
                    };
                    if attempt == success_at {
                        Ok((attempt, statistics))
                    } else {
                        Err(DelaunayTriangulationConstructionErrorWithStatistics {
                            error:
                                DelaunayTriangulationConstructionError::Level5CertificationDisabled,
                            statistics,
                        })
                    }
                },
            );

            let attempts = (success_at + 1).min(3);
            assert_eq!(visited, expected[..attempts]);
            let statistics = match result {
                Ok((attempt, statistics)) => {
                    assert_eq!(attempt, success_at);
                    statistics
                }
                Err(error) => {
                    assert_eq!(success_at, 3);
                    assert_matches!(
                        error.error,
                        DelaunayTriangulationConstructionError::Level5CertificationDisabled
                    );
                    error.statistics
                }
            };
            let total = attempts * (attempts + 1) / 2;
            assert_eq!(statistics.inserted, total);
            assert_eq!(statistics.total_attempts, 10 * total);
            assert_eq!(statistics.max_attempts, attempts);
            assert_eq!(statistics.attempts_histogram, [0, total]);
        }
    }

    #[test]
    fn dedup_tolerance_rejects_invalid_raw_values() {
        init_tracing();

        assert_eq!(
            DedupTolerance::try_new(-1.0),
            Err(DeduplicationError::NegativeEpsilon)
        );
        assert_eq!(
            DedupTolerance::try_new(f64::NAN),
            Err(DeduplicationError::NonFiniteEpsilon)
        );
        assert_eq!(
            DedupTolerance::try_new(f64::INFINITY),
            Err(DeduplicationError::NonFiniteEpsilon)
        );

        let zero = DedupTolerance::try_new(-0.0).expect("signed zero is non-negative");
        assert_eq!(zero.get().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn dedup_policy_try_epsilon_parses_raw_tolerance() {
        init_tracing();

        let policy = DedupPolicy::try_epsilon(1.0e-10).expect("finite non-negative tolerance");
        assert_eq!(
            policy,
            DedupPolicy::epsilon(DedupTolerance::try_new(1.0e-10).unwrap())
        );

        assert_eq!(
            DedupPolicy::try_epsilon(f64::NEG_INFINITY),
            Err(DeduplicationError::NonFiniteEpsilon)
        );
    }

    fn vertices_from_coords_permutation_3d(
        coords: &[[f64; 3]],
        permutation: &[usize],
    ) -> Vec<Vertex<(), 3>> {
        permutation
            .iter()
            .map(|&i| vertex!(coords[i]).unwrap())
            .collect()
    }

    #[test]
    fn test_bulk_construction_skips_near_duplicate_coordinates_3d() {
        init_tracing();
        // Test that epsilon-based deduplication removes near-duplicates
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.25, 0.25, 0.25]).unwrap(),
            // Near-duplicate within tolerance 1e-10
            vertex!([0.25 + 5e-11, 0.25, 0.25]).unwrap(),
        ];

        let opts = ConstructionOptions::default()
            .with_dedup_policy(DedupPolicy::try_epsilon(1e-10).unwrap())
            .with_retry_policy(RetryPolicy::Disabled);
        let dt: DelaunayTriangulation<_, (), (), 3> = DelaunayTriangulation::builder(&vertices)
            .construction_options(opts)
            .build()
            .unwrap();

        assert_eq!(dt.number_of_vertices(), 5);
        assert!(dt.validate().is_ok());
    }

    fn coord_sequence_3d(vertices: &[Vertex<(), 3>]) -> Vec<[f64; 3]> {
        vertices.iter().map(Into::into).collect()
    }

    #[test]
    fn test_insertion_order_hilbert_is_deterministic_across_permutations_3d() {
        init_tracing();
        let coords: [[f64; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [2.0, 0.0, 1.0],
            [-1.0, 5.0, 0.0],
            [3.0, 2.0, 1.0],
        ];

        let permutations: [&[usize]; 4] = [
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &[7, 6, 5, 4, 3, 2, 1, 0],
            &[2, 3, 4, 5, 6, 7, 0, 1],
            &[1, 3, 5, 7, 0, 2, 4, 6],
        ];

        // Test both dedup_quantized=false (sort-only) and dedup_quantized=true
        // (the real code path used by order_vertices_by_strategy).
        let expected_no_dedup = vertices_from_coords_permutation_3d(&coords, permutations[0]);
        let expected_no_dedup =
            coord_sequence_3d(&order_vertices_hilbert(expected_no_dedup, false));

        let expected_dedup = vertices_from_coords_permutation_3d(&coords, permutations[0]);
        let expected_dedup = coord_sequence_3d(&order_vertices_hilbert(expected_dedup, true));

        for perm in &permutations[1..] {
            let vertices = vertices_from_coords_permutation_3d(&coords, perm);
            let got = coord_sequence_3d(&order_vertices_hilbert(vertices, false));
            assert_eq!(got, expected_no_dedup);

            let vertices = vertices_from_coords_permutation_3d(&coords, perm);
            let got = coord_sequence_3d(&order_vertices_hilbert(vertices, true));
            assert_eq!(got, expected_dedup);
        }
    }

    // =========================================================================
    // HILBERT DEDUP — GENERIC HELPERS
    // =========================================================================

    /// Build D+1 standard simplex vertices: origin + D unit vectors.
    fn simplex_vertices<const D: usize>() -> Vec<Vertex<(), D>> {
        let mut verts = Vec::with_capacity(D + 1);
        verts.push(vertex!([0.0; D]).unwrap());
        for i in 0..D {
            let mut coords = [0.0; D];
            coords[i] = 1.0;
            verts.push(vertex!(coords).unwrap());
        }
        verts
    }

    /// Build simplex vertices plus exact duplicates of the first two.
    fn simplex_with_duplicates<const D: usize>() -> (Vec<Vertex<(), D>>, usize) {
        let mut verts = simplex_vertices::<D>();
        let distinct = verts.len();
        // Duplicate the origin and first unit vector
        verts.push(vertex!([0.0; D]).unwrap());
        let mut unit = [0.0; D];
        unit[0] = 1.0;
        verts.push(vertex!(unit).unwrap());
        (verts, distinct)
    }

    /// Build simplex vertices plus an interior point (all distinct).
    fn simplex_with_interior<const D: usize>() -> Vec<Vertex<(), D>> {
        let mut verts = simplex_vertices::<D>();
        let dimension = safe_usize_to_scalar(D).expect("test dimensions fit in f64");
        let interior = [0.1_f64 / dimension; D];
        verts.push(vertex!(interior).unwrap());
        verts
    }

    // =========================================================================
    // HILBERT DEDUP — MACRO-GENERATED PER-DIMENSION TESTS (2D–5D)
    // =========================================================================

    /// Generate Hilbert-sort dedup tests for a given dimension:
    ///
    /// - exact duplicates are removed
    /// - distinct points are preserved
    /// - all-identical inputs collapse to 1
    macro_rules! gen_hilbert_dedup_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_hilbert_sort_dedup_removes_exact_duplicates_ $dim d>]() {
                    init_tracing();
                    let (vertices, distinct) = simplex_with_duplicates::<$dim>();
                    assert!(vertices.len() > distinct);
                    let result = order_vertices_hilbert(vertices, true);
                    assert_eq!(
                        result.len(),
                        distinct,
                        "{}D: exact duplicates should be removed",
                        $dim
                    );
                }

                #[test]
                fn [<test_hilbert_sort_dedup_preserves_distinct_points_ $dim d>]() {
                    init_tracing();
                    let vertices = simplex_with_interior::<$dim>();
                    let expected = vertices.len();
                    let result = order_vertices_hilbert(vertices, true);
                    assert_eq!(
                        result.len(),
                        expected,
                        "{}D: distinct points should all be preserved",
                        $dim
                    );
                }

                #[test]
                fn [<test_hilbert_sort_dedup_all_identical_ $dim d>]() {
                    init_tracing();
                    let vertices: Vec<Vertex<(), $dim>> = vec![
                        vertex!([0.5; $dim]).unwrap(),
                        vertex!([0.5; $dim]).unwrap(),
                        vertex!([0.5; $dim]).unwrap(),
                    ];
                    let result = order_vertices_hilbert(vertices, true);
                    assert_eq!(
                        result.len(),
                        1,
                        "{}D: all-identical inputs should collapse to 1",
                        $dim
                    );
                }
            }
        };
    }

    gen_hilbert_dedup_tests!(2);
    gen_hilbert_dedup_tests!(3);
    gen_hilbert_dedup_tests!(4);
    gen_hilbert_dedup_tests!(5);

    // =========================================================================
    // HILBERT DEDUP — STANDALONE EDGE-CASE TESTS
    // =========================================================================

    #[test]
    fn test_hilbert_dedup_empty_input() {
        let vertices: Vec<Vertex<(), 3>> = vec![];
        let result = order_vertices_hilbert(vertices, true);
        assert!(result.is_empty(), "empty input must produce empty output");
    }

    #[test]
    fn test_hilbert_dedup_single_vertex() {
        let vertices: Vec<Vertex<(), 3>> = vec![vertex!([1.0, 2.0, 3.0]).unwrap()];
        let result = order_vertices_hilbert(vertices, true);
        assert_eq!(result.len(), 1, "single vertex must be preserved");
    }

    #[test]
    fn test_hilbert_dedup_already_unique() {
        // Distinct vertices — dedup should be a no-op.
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
        ];
        let n = vertices.len();
        let result = order_vertices_hilbert(vertices, true);
        assert_eq!(result.len(), n, "already-unique input must be unchanged");
    }

    #[test]
    fn test_builder_with_options_hilbert_smoke_3d() {
        init_tracing();
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.25, 0.25, 0.25]).unwrap(),
        ];

        let opts = ConstructionOptions::default()
            .with_insertion_order(InsertionOrderStrategy::Hilbert)
            .with_retry_policy(RetryPolicy::Disabled);

        let dt: DelaunayTriangulation<_, (), (), 3> = DelaunayTriangulation::builder(&vertices)
            .construction_options(opts)
            .build()
            .unwrap();

        assert_eq!(dt.number_of_vertices(), 5);
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn test_builder_with_options_shuffled_retry_policy_smoke_3d() {
        init_tracing();
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([0.25, 0.25, 0.25]).unwrap(),
        ];

        let opts = ConstructionOptions::default()
            .with_insertion_order(InsertionOrderStrategy::Input)
            .with_retry_policy(RetryPolicy::Shuffled {
                attempts: NonZeroUsize::new(2).unwrap(),
                base_seed: Some(123),
            });

        let dt: DelaunayTriangulation<_, (), (), 3> = DelaunayTriangulation::builder(&vertices)
            .construction_options(opts)
            .build()
            .unwrap();

        assert_eq!(dt.number_of_vertices(), 5);
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn test_builder_with_options_smoke_3d() {
        init_tracing();
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
        ];

        let opts = ConstructionOptions::default().with_retry_policy(RetryPolicy::Disabled);
        let dt: DelaunayTriangulation<_, (), (), 3> = DelaunayTriangulation::builder(&vertices)
            .construction_options(opts)
            .build()
            .unwrap();

        assert_eq!(dt.number_of_vertices(), 4);
        assert_eq!(dt.number_of_simplices(), 1);
        assert!(dt.validate().is_ok());
    }

    fn assert_initial_simplex_statistics<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        init_tracing();
        let vertices = simplex_vertices::<D>();

        let (dt, stats) = DelaunayTriangulation::builder(&vertices)
            .build_with_statistics()
            .unwrap();

        assert_eq!(dt.number_of_vertices(), D + 1);
        assert_eq!(stats.inserted, D + 1);
        assert_eq!(stats.total_skipped(), 0);
        assert_eq!(stats.total_attempts, D + 1);
        assert_eq!(stats.max_attempts, 1);
        assert_eq!(stats.attempts_histogram.get(1).copied().unwrap_or(0), D + 1);
    }

    fn assert_exact_minimum_vertices<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        init_tracing();
        let vertices = simplex_vertices::<D>();

        let dt: DelaunayTriangulation<_, (), (), D> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        assert_eq!(dt.number_of_vertices(), D + 1);
        assert_eq!(dt.number_of_simplices(), 1);
    }

    fn assert_constructed_tds_state<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        init_tracing();
        let vertices = simplex_vertices::<D>();

        let dt: DelaunayTriangulation<_, (), (), D> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        assert_eq!(
            *dt.into_triangulation().into_tds().construction_state(),
            TriangulationConstructionState::Constructed
        );
    }

    fn assert_empty_partial_stats_error<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        init_tracing();
        let mut vertices = simplex_vertices::<D>();
        let _removed_vertex = vertices.pop().expect("simplex has at least one vertex");

        let err = DelaunayTriangulation::builder(&vertices)
            .build_with_statistics()
            .unwrap_err();

        assert_eq!(
            err.error,
            DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::InsufficientVertices {
                    dimension: D,
                    source: SimplexValidationError::VertexCountMismatch {
                        actual: D,
                        expected: D + 1,
                        dimension: D,
                    },
                },
            }
        );
        assert_eq!(err.statistics.inserted, 0);
        assert_eq!(err.statistics.total_skipped(), 0);
        assert_eq!(err.statistics.total_attempts, 0);
        assert!(err.statistics.slow_insertions.is_empty());
        assert!(err.statistics.skip_samples.is_empty());
    }

    fn assert_duplicate_skip_statistics<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        init_tracing();
        let mut vertices = simplex_vertices::<D>();
        vertices.push(vertex!([0.0; D]).unwrap());
        let duplicate_index = vertices.len() - 1;
        let duplicate_uuid = vertices[duplicate_index].uuid();

        let opts = ConstructionOptions::default()
            .with_insertion_order(InsertionOrderStrategy::Input)
            .with_retry_policy(RetryPolicy::Disabled);

        let (dt, stats) = DelaunayTriangulation::builder(&vertices)
            .construction_options(opts)
            .build_with_statistics()
            .unwrap();

        assert_eq!(dt.number_of_vertices(), D + 1);
        assert_eq!(stats.inserted, D + 1);
        assert_eq!(stats.skipped_duplicate, 1);
        assert_eq!(stats.skipped_degeneracy, 0);
        assert_eq!(stats.total_skipped(), 1);
        assert_eq!(stats.total_attempts, D + 2);
        assert_eq!(stats.attempts_histogram.get(1).copied().unwrap_or(0), D + 2);

        assert_eq!(stats.skip_samples.len(), 1);
        let sample = &stats.skip_samples[0];
        assert_eq!(sample.index, duplicate_index);
        assert_eq!(sample.uuid, duplicate_uuid);
        assert_eq!(sample.coords, vec![0.0; D]);
        assert!(sample.coords_available);
        assert_eq!(sample.attempts, 1);
        assert_matches!(
            &sample.error,
            InsertionError::DuplicateCoordinates { coordinates }
                if *coordinates == CoordinateValues::from([0.0; D])
        );
    }

    macro_rules! gen_constructor_statistics_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_builder_with_statistics_counts_initial_simplex_ $dim d>]() {
                    assert_initial_simplex_statistics::<$dim>();
                }

                #[test]
                fn [<test_exact_minimum_vertices_ $dim d>]() {
                    assert_exact_minimum_vertices::<$dim>();
                }

                #[test]
                fn [<test_constructed_delaunay_exposes_constructed_tds_state_ $dim d>]() {
                    assert_constructed_tds_state::<$dim>();
                }

                #[test]
                fn [<test_builder_with_statistics_error_carries_empty_partial_stats_ $dim d>]() {
                    assert_empty_partial_stats_error::<$dim>();
                }

                #[test]
                fn [<test_builder_with_options_and_statistics_skips_duplicate_ $dim d>]() {
                    assert_duplicate_skip_statistics::<$dim>();
                }
            }
        };
    }

    gen_constructor_statistics_tests!(2);
    gen_constructor_statistics_tests!(3);
    gen_constructor_statistics_tests!(4);
    gen_constructor_statistics_tests!(5);

    #[test]
    fn test_new_with_topology_guarantee_sets_pl() {
        init_tracing();
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        let dt: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::builder(&vertices)
            .topology_guarantee(TopologyGuarantee::PLManifold)
            .build()
            .unwrap();

        assert_eq!(dt.topology_guarantee(), TopologyGuarantee::PLManifold);
    }

    #[test]
    fn test_empty_topology_guarantee_derives_validation_policy() {
        init_tracing();

        let pseudomanifold: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::with_empty_kernel_and_topology_guarantee(
                FastKernel::<f64>::new(),
                TopologyGuarantee::Pseudomanifold,
            );
        assert_eq!(
            pseudomanifold.topology_guarantee(),
            TopologyGuarantee::Pseudomanifold
        );
        assert_eq!(
            pseudomanifold.validation_policy(),
            ValidationPolicy::OnSuspicion
        );

        let pl_manifold: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::with_empty_kernel_and_topology_guarantee(
                FastKernel::<f64>::new(),
                TopologyGuarantee::PLManifold,
            );
        assert_eq!(
            pl_manifold.topology_guarantee(),
            TopologyGuarantee::PLManifold
        );
        assert_eq!(
            pl_manifold.validation_policy(),
            ValidationPolicy::ExplicitOnly
        );
    }

    #[test]
    fn test_empty_creates_empty_triangulation() {
        init_tracing();
        let dt: DelaunayTriangulation<_, (), (), 3> = DelaunayTriangulation::empty();

        assert_eq!(dt.number_of_vertices(), 0);
        assert_eq!(dt.number_of_simplices(), 0);
        assert_eq!(dt.dim(), -1);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "single classification table keeps soft-fail and hard-error mapping cases together"
    )]
    fn test_repair_soft_fail_classification() {
        let nonconvergent = DelaunayRepairError::NonConvergent {
            max_flips: 1000,
            diagnostics: Box::new(DelaunayRepairDiagnostics {
                facets_checked: 0,
                flips_performed: 0,
                max_queue_len: 0,
                ambiguous_predicates: 0,
                ambiguous_predicate_samples: Vec::new(),
                predicate_failures: 0,
                cycle_detections: 0,
                cycle_signature_samples: Vec::new(),
                attempt: 1,
                queue_order: RepairQueueOrder::Fifo,
            }),
        };
        assert!(TestDelaunay::<4>::can_soft_fail(&nonconvergent));

        let postcondition = DelaunayRepairError::PostconditionFailed {
            reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected { simplex_count: 1 }),
        };
        assert!(TestDelaunay::<4>::can_soft_fail(&postcondition));

        let flip_error =
            DelaunayRepairError::from(FlipError::UnsupportedDimension { dimension: 1 });
        assert!(!TestDelaunay::<4>::can_soft_fail(&flip_error));

        let topology_error = DelaunayRepairError::InvalidTopology {
            required: TopologyGuarantee::PLManifold,
            found: TopologyGuarantee::Pseudomanifold,
            message: "local repair requires manifold topology",
        };
        assert!(!TestDelaunay::<4>::can_soft_fail(&topology_error));

        let verification_error = DelaunayRepairError::VerificationFailed {
            context: DelaunayRepairVerificationContext::LocalK3PostconditionVerification,
            source: Box::new(FlipError::InvalidFlipContext {
                reason: Box::new(FlipContextError::MissingRemovedSimplexFrame),
            }),
        };
        assert!(!TestDelaunay::<4>::can_soft_fail(&verification_error));
        assert!(is_non_retryable_repair_error(&verification_error));

        let canonicalization_error = DelaunayRepairError::OrientationCanonicalizationFailed {
            reason: Box::new(
                DelaunayRepairOrientationCanonicalizationFailure::AfterFlipRepair {
                    source: Box::new(InsertionError::DuplicateCoordinates {
                        coordinates: CoordinateValues::from([0.0, 0.0, 0.0]),
                    }),
                },
            ),
        };
        assert!(!TestDelaunay::<4>::can_soft_fail(&canonicalization_error));

        let mapped_hard = TestDelaunay::<4>::map_hard_repair_error(23, flip_error);
        assert!(
            matches!(
                mapped_hard,
                DelaunayTriangulationConstructionError::Triangulation { source:
                    DelaunayConstructionFailure::DelaunayRepair {
                        phase: DelaunayConstructionRepairPhase::BatchLocal { index: 23 },
                        ref source,
                    }
                 } if matches!(
                    source.as_ref(),
                    DelaunayRepairError::Flip {
                        source: flip_source
                    }
                        if matches!(
                            flip_source.as_ref(),
                            FlipError::UnsupportedDimension { dimension: 1 }
                        )
                )
            ),
            "deterministic hard D>=4 repair failures should stop shuffled retries: {mapped_hard:?}"
        );

        let geometric_error = DelaunayRepairError::from(FlipError::DegenerateSimplex);
        assert!(!is_non_retryable_repair_error(&geometric_error));
        let mapped_geometric = TestDelaunay::<4>::map_hard_repair_error(24, geometric_error);
        assert!(
            matches!(
                &mapped_geometric,
                DelaunayTriangulationConstructionError::Triangulation { source:
                    DelaunayConstructionFailure::DelaunayRepair {
                        phase: DelaunayConstructionRepairPhase::BatchLocal { index: 24 },
                        source,
                    }
                 } if matches!(
                    source.as_ref(),
                    DelaunayRepairError::Flip { source }
                        if matches!(source.as_ref(), FlipError::DegenerateSimplex)
                ) && !TestDelaunay::<4>::is_non_retryable_construction_error(&mapped_geometric)
            ),
            "geometric hard D>=4 repair failures should remain typed and retryable: {mapped_geometric:?}"
        );

        let simplex_creation =
            DelaunayRepairError::from(FlipError::from(SimplexValidationError::DegenerateSimplex));
        let mapped_simplex_creation =
            TestDelaunay::<4>::map_hard_repair_error(25, simplex_creation);
        assert!(
            matches!(
                &mapped_simplex_creation,
                DelaunayTriangulationConstructionError::Triangulation { source:
                    DelaunayConstructionFailure::DelaunayRepair {
                        phase: DelaunayConstructionRepairPhase::BatchLocal { index: 25 },
                        source,
                    }
                 } if matches!(source.as_ref(), DelaunayRepairError::Flip { .. })
                    && !TestDelaunay::<4>::is_non_retryable_construction_error(
                        &mapped_simplex_creation
                    )
            ),
            "geometric simplex creation failures should remain typed and retryable: {mapped_simplex_creation:?}"
        );

        let duplicate_simplex_creation =
            DelaunayRepairError::from(FlipError::from(SimplexValidationError::DuplicateVertices));
        assert!(
            !TestDelaunay::<4>::can_soft_fail(&duplicate_simplex_creation),
            "non-geometric simplex creation failures should remain hard repair errors"
        );

        let mapped_verification = TestDelaunay::<4>::map_hard_repair_error(26, verification_error);
        assert!(
            matches!(
                mapped_verification,
                DelaunayTriangulationConstructionError::Triangulation { source:
                    DelaunayConstructionFailure::DelaunayRepair {
                        phase: DelaunayConstructionRepairPhase::BatchLocal { index: 26 },
                        ref source,
                    }
                 } if matches!(**source, DelaunayRepairError::VerificationFailed { .. })
            ),
            "verification context failures should stop shuffled retries: {mapped_verification:?}"
        );

        let predicate_verification = DelaunayRepairError::VerificationFailed {
            context: DelaunayRepairVerificationContext::StrictValidation,
            source: Box::new(FlipError::PredicateFailure {
                reason: Box::new(FlipPredicateError::CoordinateConversion {
                    operation: FlipPredicateOperation::K2SimplexAInSphere,
                    source: CoordinateConversionError::ConversionFailed {
                        coordinate_index: 0,
                        coordinate_value: CoordinateConversionValue::Other(
                            "in_sphere failed".to_string(),
                        ),
                        from_type: "f64",
                        to_type: "f64",
                    },
                }),
            }),
        };
        let mapped_predicate = TestDelaunay::<4>::map_hard_repair_error(27, predicate_verification);
        assert!(
            matches!(
                &mapped_predicate,
                DelaunayTriangulationConstructionError::Triangulation { source:
                    DelaunayConstructionFailure::DelaunayRepair {
                        phase: DelaunayConstructionRepairPhase::BatchLocal { index: 27 },
                        source,
                    }
                 } if matches!(source.as_ref(), DelaunayRepairError::VerificationFailed { .. })
                    && !TestDelaunay::<4>::is_non_retryable_construction_error(&mapped_predicate)
            ),
            "verification predicate failures should remain typed and retryable: {mapped_predicate:?}"
        );
    }

    #[test]
    fn test_map_final_delaunay_validation_error_preserves_typed_source() {
        let validation_error = DelaunayTriangulationValidationError::VerificationFailed {
            source: Box::new(DelaunayVerificationError::from(DelaunayRepairError::from(
                FlipError::UnsupportedDimension { dimension: 1 },
            ))),
        };
        let mapped = TestDelaunay::<3>::map_final_delaunay_validation_error(validation_error);

        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&mapped),
            "final Delaunay validation failures should stop shuffled retries: {mapped:?}"
        );
        assert_matches!(
            mapped,
            DelaunayTriangulationConstructionError::Triangulation { source:
                DelaunayConstructionFailure::FinalDelaunayValidation {
                    context: FinalDelaunayValidationContext::ConstructionFinalize,
                    source:
                        DelaunayTriangulationValidationError::VerificationFailed {
                            source,
                        },
                }
             } if matches!(
                source.as_ref(),
                DelaunayVerificationError::FlipPredicates { source }
                    if matches!(
                        source.as_ref(),
                        DelaunayRepairError::Flip { source }
                            if matches!(
                                source.as_ref(),
                                FlipError::UnsupportedDimension { dimension: 1 }
                            )
                    )
            )
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_topology_validation_is_internal() {
        let error = InsertionError::TopologyValidation {
            source: TdsError::InconsistentDataStructure {
                message: "missing simplex".to_string(),
            },
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::OrientationCanonicalizationInternal { .. }
            ),
            "TopologyValidation should map to typed internal orientation canonicalization, got: {mapped:?}"
        );
        let msg = mapped.to_string();
        assert!(
            msg.contains("missing simplex"),
            "error message should preserve the original error: {msg}"
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_degenerate_orientation_is_degeneracy() {
        let error = InsertionError::TopologyValidation {
            source: TdsError::Geometric {
                source: GeometricError::DegenerateOrientation {
                    message: "det=0".to_string(),
                },
            },
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::OrientationCanonicalizationGeometric { .. }
            ),
            "DegenerateOrientation should map to typed geometric orientation canonicalization, got: {mapped:?}"
        );
        let msg = mapped.to_string();
        assert!(
            msg.contains("det=0"),
            "error message should preserve the original error: {msg}"
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_negative_orientation_is_degeneracy() {
        let error = InsertionError::TopologyValidation {
            source: TdsError::Geometric {
                source: GeometricError::NegativeOrientation {
                    message: "det<0 after canonicalization".to_string(),
                },
            },
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::OrientationCanonicalizationGeometric { .. }
            ),
            "NegativeOrientation should map to typed geometric orientation canonicalization, got: {mapped:?}"
        );
        let msg = mapped.to_string();
        assert!(
            msg.contains("det<0"),
            "error message should preserve the original error: {msg}"
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_isolated_vertex_is_internal() {
        let error = InsertionError::TopologyValidationFailed {
            context: InsertionTopologyValidationContext::PostInsertion,
            source: TriangulationValidationError::IsolatedVertex {
                vertex_key: VertexKey::from(KeyData::from_ffi(1)),
                vertex_uuid: Uuid::nil(),
            },
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::OrientationCanonicalizationInternal { .. }
            ),
            "IsolatedVertex should map to typed internal orientation canonicalization, got: {mapped:?}"
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_topology_validation_failed_is_internal() {
        let error = InsertionError::TopologyValidationFailed {
            context: InsertionTopologyValidationContext::PostInsertion,
            source: TriangulationValidationError::EulerCharacteristicMismatch {
                computed: 3,
                expected: 2,
                classification: TopologyClassification::Ball(3),
            },
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::OrientationCanonicalizationInternal { .. }
            ),
            "TopologyValidationFailed should map to typed internal orientation canonicalization, got: {mapped:?}"
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_cavity_filling_is_internal() {
        let error = InsertionError::CavityFilling {
            reason: CavityFillingError::EmptyFanTriangulation,
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert_matches!(
            mapped,
            TriangulationConstructionError::OrientationCanonicalizationInternal { .. }
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_neighbor_wiring_is_internal() {
        let error = InsertionError::NeighborWiring {
            reason: NeighborWiringError::MissingSimplex {
                simplex_key: SimplexKey::from(KeyData::from_ffi(1)),
            },
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert_matches!(
            mapped,
            TriangulationConstructionError::OrientationCanonicalizationInternal { .. }
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_preserves_repair_budget() {
        let error = InsertionError::MaxSimplicesRemovedExceeded {
            max_simplices_removed: 2,
            attempted: 3,
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert_matches!(
            mapped,
            TriangulationConstructionError::LocalRepairBudgetExceeded {
                max_simplices_removed: 2,
                attempted: 3,
            }
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_duplicate_uuid_is_internal() {
        let error = InsertionError::DuplicateUuid {
            entity: EntityKind::Simplex,
            uuid: Uuid::nil(),
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert_matches!(
            mapped,
            TriangulationConstructionError::OrientationCanonicalizationInternal { .. }
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_geometry_variants_are_degeneracy() {
        let geometry_errors: Vec<InsertionError> = vec![
            InsertionError::Location {
                source: LocateError::EmptyTriangulation,
            },
            InsertionError::NonManifoldTopology {
                facet_hash: 0,
                simplex_count: 3,
            },
            InsertionError::HullExtension {
                reason: HullExtensionReason::NoVisibleFacets,
            },
            InsertionError::DelaunayValidationFailed {
                source: synthetic_delaunay_verification_error(),
            },
            InsertionError::DelaunayRepairFailed {
                source: Box::new(DelaunayRepairError::PostconditionFailed {
                    reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected {
                        simplex_count: 1,
                    }),
                }),
                context: DelaunayRepairFailureContext::LocalRepair,
            },
            InsertionError::DuplicateCoordinates {
                coordinates: CoordinateValues::from([0.0, 0.0, 0.0]),
            },
        ];
        for error in geometry_errors {
            let label = format!("{error}");
            let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
            assert!(
                matches!(
                    mapped,
                    TriangulationConstructionError::OrientationCanonicalizationGeometric { .. }
                ),
                "{label} should map to typed geometric orientation canonicalization, got: {mapped:?}"
            );
        }
    }

    #[test]
    fn test_map_orientation_canonicalization_error_hard_repair_is_internal() {
        let error = InsertionError::DelaunayRepairFailed {
            source: Box::new(DelaunayRepairError::VerificationFailed {
                context: DelaunayRepairVerificationContext::LocalK3PostconditionVerification,
                source: Box::new(FlipError::InvalidFlipContext {
                    reason: Box::new(FlipContextError::MissingRemovedSimplexFrame),
                }),
            }),
            context: DelaunayRepairFailureContext::OrientationCanonicalization,
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::OrientationCanonicalizationInternal {
                    ref source
                } if matches!(
                    source.as_ref(),
                    InsertionError::DelaunayRepairFailed {
                        context: DelaunayRepairFailureContext::OrientationCanonicalization,
                        source,
                    } if matches!(source.as_ref(), DelaunayRepairError::VerificationFailed { .. })
                )
            ),
            "hard repair errors during orientation canonicalization should preserve typed source: {mapped:?}"
        );
    }

    #[test]
    fn test_map_insertion_error_cavity_filling() {
        let error = InsertionError::CavityFilling {
            reason: CavityFillingError::EmptyFanTriangulation,
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::InsertionCavityFilling {
                    source: CavityFillingError::EmptyFanTriangulation
                }
            ),
            "CavityFilling should preserve its typed construction source, got: {mapped:?}"
        );
    }

    #[test]
    fn test_map_insertion_error_published_owner_bootstrap_is_internal() {
        let mapped = TestDelaunay::<3>::map_insertion_error(
            InsertionError::PublishedOwnerBootstrapRequiresBuilder { dimension: 3 },
        );

        assert_matches!(
            mapped,
            TriangulationConstructionError::InternalInconsistency { message }
                if message == "published 3D owner entered the unpublished construction path"
        );
    }

    #[test]
    fn test_map_insertion_error_neighbor_wiring() {
        let error = InsertionError::NeighborWiring {
            reason: NeighborWiringError::MissingSimplex {
                simplex_key: SimplexKey::from(KeyData::from_ffi(1)),
            },
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::InsertionNeighborWiring {
                    source: NeighborWiringError::MissingSimplex { .. }
                }
            ),
            "NeighborWiring should preserve typed source, got: {mapped:?}"
        );
    }

    #[test]
    fn test_map_insertion_error_topology_validation() {
        let error = InsertionError::TopologyValidation {
            source: TdsError::InconsistentDataStructure {
                message: "broken".to_string(),
            },
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(error);
        assert!(
            matches!(mapped, TriangulationConstructionError::Tds { source: _ }),
            "TopologyValidation should map to Tds(ValidationError), got: {mapped:?}"
        );
    }

    #[test]
    fn test_map_insertion_error_duplicate_uuid() {
        let error = InsertionError::DuplicateUuid {
            entity: EntityKind::Simplex,
            uuid: Uuid::nil(),
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(error);
        assert!(
            matches!(mapped, TriangulationConstructionError::Tds { source: _ }),
            "DuplicateUuid should map to Tds(DuplicateUuid), got: {mapped:?}"
        );
    }

    #[test]
    fn test_map_insertion_error_duplicate_coordinates() {
        let error = InsertionError::DuplicateCoordinates {
            coordinates: CoordinateValues::from([1.0, 2.0, 3.0]),
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::DuplicateCoordinates { .. }
            ),
            "DuplicateCoordinates should be preserved, got: {mapped:?}"
        );
    }

    #[test]
    fn test_map_insertion_error_preserves_typed_insertion_sources() {
        let conflict = InsertionError::ConflictRegion {
            source: ConflictError::OpenBoundary {
                facet_count: 2,
                ridge_vertex_count: 1,
                open_simplex: SimplexKey::from(KeyData::from_ffi(1)),
            },
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(conflict);
        assert_matches!(
            mapped,
            TriangulationConstructionError::InsertionConflictRegion {
                source: ConflictError::OpenBoundary { .. },
            }
        );

        let location = InsertionError::Location {
            source: LocateError::EmptyTriangulation,
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(location);
        assert_matches!(
            mapped,
            TriangulationConstructionError::InsertionLocation {
                source: LocateError::EmptyTriangulation,
            }
        );

        let non_manifold = InsertionError::NonManifoldTopology {
            facet_hash: 0xab,
            simplex_count: 3,
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(non_manifold);
        assert_matches!(
            mapped,
            TriangulationConstructionError::InsertionNonManifoldTopology {
                facet_hash: 0xab,
                simplex_count: 3,
            }
        );

        let hull = InsertionError::HullExtension {
            reason: HullExtensionReason::NoVisibleFacets,
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(hull);
        assert_matches!(
            mapped,
            TriangulationConstructionError::InsertionHullExtension {
                reason: HullExtensionReason::NoVisibleFacets,
            }
        );

        let delaunay = InsertionError::DelaunayValidationFailed {
            source: synthetic_delaunay_verification_error(),
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(delaunay);
        assert_matches!(
            mapped,
            TriangulationConstructionError::InsertionDelaunayValidation { .. }
        );

        let topology = InsertionError::TopologyValidationFailed {
            context: InsertionTopologyValidationContext::PostInsertion,
            source: TriangulationValidationError::EulerCharacteristicMismatch {
                computed: 3,
                expected: 2,
                classification: TopologyClassification::Ball(3),
            },
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(topology);
        assert_matches!(
            mapped,
            TriangulationConstructionError::InsertionTopologyValidation { .. }
        );
    }

    #[test]
    fn test_realization_errors_preserve_witnesses_across_construction_boundaries() {
        let simplex_key = SimplexKey::from(KeyData::from_ffi(1));
        let simplex_uuid = Uuid::from_u128(5);
        let detail = Box::new(TriangulationRealizationSimplexDetail {
            key: simplex_key,
            uuid: simplex_uuid,
            vertices: (1..=4)
                .map(|key| VertexKey::from(KeyData::from_ffi(key)))
                .collect(),
            vertex_uuids: (1..=4).map(Uuid::from_u128).collect(),
        });
        for source in [
            TriangulationRealizationValidationError::NegativeSimplexOrientation {
                simplex_key,
                simplex_uuid,
                detail: detail.clone(),
                dimension: 3,
            },
            TriangulationRealizationValidationError::DegenerateSimplex {
                simplex_key,
                simplex_uuid,
                detail,
                dimension: 3,
            },
        ] {
            let orientation_error = InsertionError::OrientationValidationFailed {
                source: source.clone(),
            };
            assert_eq!(
                TestDelaunay::<3>::map_orientation_canonicalization_error(
                    orientation_error.clone()
                ),
                TriangulationConstructionError::OrientationCanonicalizationGeometric {
                    source: Box::new(orientation_error.clone()),
                }
            );
            for insertion_error in [
                orientation_error,
                InsertionError::RealizationValidationFailed {
                    source: source.clone(),
                },
            ] {
                assert_eq!(
                    TestDelaunay::<3>::map_insertion_error(insertion_error),
                    TriangulationConstructionError::InsertionRealizationValidation {
                        source: source.clone(),
                    }
                );
            }
            for builder_error in [
                TriangulationBuilderError::GeometricNondegeneracy {
                    source: Box::new(source.clone()),
                },
                TriangulationBuilderError::RealizationValidation {
                    source: Box::new(source.clone()),
                },
            ] {
                let mapped = DelaunayBatchWorkspace::<AdaptiveKernel<f64>, (), (), 3>::map_triangulation_builder_error(builder_error);
                assert_eq!(
                    mapped,
                    DelaunayTriangulationConstructionError::Triangulation {
                        source: DelaunayConstructionFailure::FinalRealizationValidation {
                            source: source.clone(),
                        },
                    }
                );
            }
        }
    }

    #[test]
    fn test_delaunay_construction_failure_preserves_typed_generic_sources() {
        let simplex_source = SimplexValidationError::VertexCountMismatch {
            actual: 2,
            expected: 3,
            dimension: 2,
        };
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::FailedToCreateSimplex {
                source: simplex_source.clone(),
            },
        );
        assert_eq!(
            failure,
            DelaunayConstructionFailure::FailedToCreateSimplex {
                source: simplex_source,
            }
        );

        let conflict_source = ConflictError::OpenBoundary {
            facet_count: 2,
            ridge_vertex_count: 1,
            open_simplex: SimplexKey::from(KeyData::from_ffi(1)),
        };
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::InsertionConflictRegion {
                source: conflict_source,
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::InsertionConflictRegion {
                source: ConflictError::OpenBoundary { .. },
            }
        );

        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::InsertionHullExtension {
                reason: HullExtensionReason::NoVisibleFacets,
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::InsertionHullExtension {
                reason: HullExtensionReason::NoVisibleFacets,
            }
        );

        let source = std::error::Error::source(&failure)
            .and_then(|source| source.downcast_ref::<HullExtensionReason>());
        assert_eq!(source, Some(&HullExtensionReason::NoVisibleFacets));

        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::InsertionDelaunayValidation {
                source: synthetic_delaunay_verification_error(),
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::InsertionDelaunayValidation {
                source: DelaunayTriangulationValidationError::VerificationFailed { .. },
            }
        );

        let vertex_key = VertexKey::from(KeyData::from_ffi(2));
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::InsertionTopologyValidation {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: TriangulationValidationError::IsolatedVertex {
                    vertex_key,
                    vertex_uuid: Uuid::nil(),
                },
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::InsertionTopologyValidation {
                context,
                source: TriangulationValidationError::IsolatedVertex {
                    vertex_key: preserved_key,
                    ..
                },
            } if context == InsertionTopologyValidationContext::PostInsertion && preserved_key == vertex_key
        );
    }

    #[test]
    fn test_delaunay_construction_failure_preserves_periodic_error_sources() {
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::PeriodicImageUnsupportedTopology {
                topology: TopologyKind::Euclidean,
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::PeriodicImageUnsupportedTopology {
                topology: TopologyKind::Euclidean,
            }
        );

        let coordinate_source = CoordinateValidationError::InvalidCoordinate {
            coordinate_index: 1,
            coordinate_value: InvalidCoordinateValue::Nan,
            dimension: 2,
        };
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::PeriodicImageCoordinateValidation {
                canonical_vertex_index: 3,
                image_index: 4,
                source: coordinate_source.clone(),
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::PeriodicImageCoordinateValidation {
                canonical_vertex_index: 3,
                image_index: 4,
                source,
            } if source == coordinate_source
        );

        let orientation_source = InsertionError::DuplicateUuid {
            entity: EntityKind::Simplex,
            uuid: Uuid::nil(),
        };
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::PeriodicImageOrientationCanonicalization {
                source: Box::new(orientation_source.clone()),
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::PeriodicImageOrientationCanonicalization {
                source,
            } if *source == orientation_source
        );

        let tds_source = TdsError::InconsistentDataStructure {
            message: "periodic orientation validation".to_string(),
        };
        let orientation_source = TriangulationRealizationValidationError::from(tds_source);
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::PeriodicImageGeometricOrientationValidation {
                source: Box::new(orientation_source.clone()),
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::PeriodicImageGeometricOrientationValidation {
                source,
            } if *source == orientation_source
        );
    }

    #[test]
    fn test_delaunay_construction_failure_preserves_periodic_quotient_error_sources() {
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::PeriodicQuotientFacetKeyDerivation {
                facet_index: 2,
                reason: PeriodicQuotientFacetKeyDerivationFailure::FacetIndexOutOfBounds {
                    facet_index: 2,
                    vertex_count: 1,
                },
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::PeriodicQuotientFacetKeyDerivation {
                facet_index: 2,
                reason: PeriodicQuotientFacetKeyDerivationFailure::FacetIndexOutOfBounds {
                    facet_index: 2,
                    vertex_count: 1,
                },
            }
        );

        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::PeriodicQuotientSelectionBoundaryFacets {
                boundary_facet_count: 5,
                search_attempts: 8,
                full_vertex_count: 27,
                full_simplex_count: 9,
                canonical_vertex_count: 4,
                candidate_count: 6,
                selected_simplex_count: 3,
            },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::PeriodicQuotientSelectionBoundaryFacets {
                boundary_facet_count: 5,
                search_attempts: 8,
                full_vertex_count: 27,
                full_simplex_count: 9,
                canonical_vertex_count: 4,
                candidate_count: 6,
                selected_simplex_count: 3,
            }
        );

        let simplex_key = SimplexKey::from(KeyData::from_ffi(7));
        let failure = DelaunayConstructionFailure::from(
            TriangulationConstructionError::PeriodicQuotientMissingNeighborVector { simplex_key },
        );
        assert_matches!(
            failure,
            DelaunayConstructionFailure::PeriodicQuotientMissingNeighborVector {
                simplex_key: preserved_key,
            } if preserved_key == simplex_key
        );
    }

    #[test]
    fn test_map_insertion_error_hard_repair_is_internal() {
        let error = InsertionError::DelaunayRepairFailed {
            source: Box::new(DelaunayRepairError::from(FlipError::UnsupportedDimension {
                dimension: 1,
            })),
            context: DelaunayRepairFailureContext::LocalRepair,
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::InsertionDelaunayRepair {
                    context: DelaunayRepairFailureContext::LocalRepair,
                    ref source,
                } if matches!(
                    source.as_ref(),
                    DelaunayRepairError::Flip { source }
                        if matches!(
                            source.as_ref(),
                            FlipError::UnsupportedDimension { dimension: 1 }
                        )
                )
            ),
            "hard repair errors during insertion should preserve typed source: {mapped:?}"
        );
    }

    #[test]
    fn test_map_insertion_error_preserves_repair_budget() {
        let error = InsertionError::MaxSimplicesRemovedExceeded {
            max_simplices_removed: 2,
            attempted: 3,
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(error);
        assert_matches!(
            mapped,
            TriangulationConstructionError::LocalRepairBudgetExceeded {
                max_simplices_removed: 2,
                attempted: 3,
            }
        );

        let public_error: DelaunayTriangulationConstructionError = mapped.into();
        assert_matches!(
            public_error,
            DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::LocalRepairBudgetExceeded {
                    max_simplices_removed: 2,
                    attempted: 3,
                }
            }
        );
    }

    #[test]
    fn test_map_insertion_error_spatial_index_construction_is_typed() {
        let error = InsertionError::SpatialIndexConstruction {
            reason: SpatialIndexConstructionFailure::NonPositiveCellSize {
                value: CoordinateConversionValue::from_f64(0.0),
            },
        };
        let mapped = TestDelaunay::<3>::map_insertion_error(error);
        assert_matches!(
            mapped,
            TriangulationConstructionError::SpatialIndexConstruction {
                reason: SpatialIndexConstructionFailure::NonPositiveCellSize { value }
            } if value == CoordinateConversionValue::from_f64(0.0)
        );
    }

    #[test]
    fn test_map_orientation_canonicalization_error_orientation_violation_is_internal_inconsistency()
    {
        let source = TdsError::OrientationViolation {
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
        };
        for error in [
            InsertionError::TopologyValidation {
                source: source.clone(),
            },
            InsertionError::OrientationValidationFailed {
                source: source.into(),
            },
        ] {
            assert_eq!(
                TestDelaunay::<3>::map_orientation_canonicalization_error(error.clone()),
                TriangulationConstructionError::OrientationCanonicalizationInternal {
                    source: Box::new(error),
                }
            );
        }
    }

    #[test]
    fn test_map_orientation_canonicalization_error_conflict_region_is_degeneracy() {
        let error = InsertionError::ConflictRegion {
            source: ConflictError::NonManifoldFacet {
                facet_hash: 0x123,
                simplex_count: 3,
            },
        };
        let mapped = TestDelaunay::<3>::map_orientation_canonicalization_error(error);
        assert!(
            matches!(
                mapped,
                TriangulationConstructionError::OrientationCanonicalizationGeometric { .. }
            ),
            "ConflictRegion should map to typed geometric orientation canonicalization, got: {mapped:?}"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_duplicate_uuid() {
        let err: DelaunayTriangulationConstructionError = TriangulationConstructionError::Tds {
            source: TdsConstructionError::DuplicateUuid {
                entity: EntityKind::Simplex,
                uuid: Uuid::nil(),
            },
        }
        .into();
        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&err),
            "DuplicateUuid should be non-retryable"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_internal_inconsistency() {
        let err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::InternalInconsistency {
                message: "test".to_string(),
            }
            .into();
        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&err),
            "InternalInconsistency should be non-retryable"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_repair_budget() {
        let err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::LocalRepairBudgetExceeded {
                max_simplices_removed: 2,
                attempted: 3,
            }
            .into();
        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&err),
            "Local repair budget exhaustion should be non-retryable"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_spatial_index_construction() {
        let err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::SpatialIndexConstruction {
                reason: SpatialIndexConstructionFailure::NonPositiveCellSize {
                    value: CoordinateConversionValue::from_f64(0.0),
                },
            }
            .into();
        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&err),
            "Spatial index construction failures should be non-retryable"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_internal_orientation_and_wiring() {
        let orientation_err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::OrientationCanonicalizationInternal {
                source: Box::new(InsertionError::TopologyValidation {
                    source: TdsError::InconsistentDataStructure {
                        message: "dangling incidence".to_string(),
                    },
                }),
            }
            .into();
        let wiring_err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::InsertionNeighborWiring {
                source: NeighborWiringError::MissingSimplex {
                    simplex_key: SimplexKey::from(KeyData::from_ffi(1)),
                },
            }
            .into();

        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&orientation_err),
            "OrientationCanonicalizationInternal should be non-retryable"
        );
        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&wiring_err),
            "InsertionNeighborWiring should be non-retryable"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_tds_validation() {
        let err: DelaunayTriangulationConstructionError = TriangulationConstructionError::Tds {
            source: TdsConstructionError::ValidationError {
                source: TdsError::InconsistentDataStructure {
                    message: "test".to_string(),
                },
            },
        }
        .into();
        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&err),
            "TDS validation failures should be non-retryable"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_topology_validation_buckets() {
        let vertex_key = VertexKey::from(KeyData::from_ffi(1));
        let insertion_err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::InsertionTopologyValidation {
                context: InsertionTopologyValidationContext::PostInsertion,
                source: TriangulationValidationError::IsolatedVertex {
                    vertex_key,
                    vertex_uuid: Uuid::nil(),
                },
            }
            .into();
        let final_err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::FinalTopologyValidation {
                context: FinalTopologyValidationContext::ConstructionFinalize,
                source: Box::new(InvariantError::Triangulation {
                    source: TriangulationValidationError::IsolatedVertex {
                        vertex_key,
                        vertex_uuid: Uuid::nil(),
                    },
                }),
            }
            .into();
        let final_delaunay_err = DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::FinalDelaunayValidation {
                context: FinalDelaunayValidationContext::ConstructionFinalize,
                source: synthetic_delaunay_verification_error(),
            },
        };

        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&insertion_err),
            "InsertionTopologyValidation should be non-retryable"
        );
        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&final_err),
            "FinalTopologyValidation should be non-retryable"
        );
        assert!(
            TestDelaunay::<3>::is_non_retryable_construction_error(&final_delaunay_err),
            "FinalDelaunayValidation should be non-retryable"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_false_for_geometric_degeneracy() {
        let err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::GeometricDegeneracy {
                message: "test".to_string(),
            }
            .into();
        assert!(
            !TestDelaunay::<3>::is_non_retryable_construction_error(&err),
            "GeometricDegeneracy should NOT be non-retryable"
        );
    }

    #[test]
    fn test_is_non_retryable_construction_error_true_for_unsupported_periodic_dimension() {
        let err: DelaunayTriangulationConstructionError =
            TriangulationConstructionError::UnsupportedPeriodicDimension {
                dimension: 4,
                max_validated_dimension: 3,
                tracking_issue: 416,
            }
            .into();
        assert!(
            TestDelaunay::<4>::is_non_retryable_construction_error(&err),
            "UnsupportedPeriodicDimension should be non-retryable"
        );
    }

    #[test]
    fn retry_policy_default_is_shuffled_in_all_profiles() {
        let policy = RetryPolicy::default();
        match policy {
            RetryPolicy::Shuffled {
                attempts,
                base_seed,
            } => {
                assert_eq!(attempts.get(), DELAUNAY_SHUFFLE_ATTEMPTS);
                assert_eq!(base_seed, None);
            }
            other => panic!("RetryPolicy::default() should be Shuffled, got {other:?}"),
        }
    }

    macro_rules! gen_local_repair_flip_budget_tests {
        ($dim:literal, $floor:ident, $factor:ident) => {
            pastey::paste! {
                #[test]
                fn [<local_repair_flip_budget_uses_dimension_specific_floor_and_factor_ $dim d>]() {
                    assert_eq!(local_repair_flip_budget::<$dim>(0), $floor);

                    let seed_count = 10;
                    let raw = seed_count * ($dim + 1) * $factor;
                    assert_eq!(local_repair_flip_budget::<$dim>(seed_count), raw.max($floor));
                }
            }
        };
    }

    gen_local_repair_flip_budget_tests!(
        2,
        LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_LT_4,
        LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_LT_4
    );
    gen_local_repair_flip_budget_tests!(
        3,
        LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_LT_4,
        LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_LT_4
    );
    gen_local_repair_flip_budget_tests!(
        4,
        LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_GE_4,
        LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_GE_4
    );
    gen_local_repair_flip_budget_tests!(
        5,
        LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_GE_4,
        LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_GE_4
    );

    #[test]
    fn local_repair_seed_backlog_threshold_uses_dimension_regimes() {
        assert_eq!(
            local_repair_seed_backlog_threshold::<3>(),
            4 * LOCAL_REPAIR_SEED_BACKLOG_FACTOR_D_LT_4
        );
        assert_eq!(
            local_repair_seed_backlog_threshold::<4>(),
            5 * LOCAL_REPAIR_SEED_BACKLOG_FACTOR_D_GE_4
        );
    }

    #[test]
    fn batch_local_repair_trigger_prefers_cadence_over_backlog() {
        let policy = DelaunayRepairPolicy::EveryN(NonZeroUsize::new(4).unwrap());
        let threshold = local_repair_seed_backlog_threshold::<3>();

        assert_eq!(
            batch_local_repair_trigger::<3>(policy, 4, TopologyGuarantee::PLManifold, threshold),
            Some(BatchLocalRepairTrigger::Cadence)
        );
    }

    #[test]
    fn batch_local_repair_trigger_runs_every_insertion_below_backlog() {
        assert_eq!(
            batch_local_repair_trigger::<3>(
                DelaunayRepairPolicy::EveryInsertion,
                1,
                TopologyGuarantee::PLManifold,
                1,
            ),
            Some(BatchLocalRepairTrigger::Cadence)
        );
        assert_eq!(
            batch_local_repair_trigger::<3>(
                DelaunayRepairPolicy::EveryInsertion,
                0,
                TopologyGuarantee::PLManifold,
                1,
            ),
            None
        );
    }

    #[test]
    fn batch_local_repair_trigger_repairs_early_on_seed_backlog() {
        let policy = DelaunayRepairPolicy::EveryN(NonZeroUsize::new(128).unwrap());
        let threshold = local_repair_seed_backlog_threshold::<3>();

        assert_eq!(
            batch_local_repair_trigger::<3>(policy, 7, TopologyGuarantee::PLManifold, threshold),
            Some(BatchLocalRepairTrigger::SeedBacklog)
        );
        assert_eq!(
            batch_local_repair_trigger::<3>(
                policy,
                7,
                TopologyGuarantee::PLManifold,
                threshold - 1
            ),
            None
        );
    }

    #[test]
    fn batch_local_repair_trigger_respects_policy_and_topology() {
        let threshold = local_repair_seed_backlog_threshold::<3>();

        assert_eq!(
            batch_local_repair_trigger::<3>(
                DelaunayRepairPolicy::Never,
                7,
                TopologyGuarantee::PLManifold,
                threshold
            ),
            None
        );
        assert_eq!(
            batch_local_repair_trigger::<3>(
                DelaunayRepairPolicy::EveryN(NonZeroUsize::new(128).unwrap()),
                7,
                TopologyGuarantee::PLManifold,
                0
            ),
            None
        );
        assert_eq!(
            batch_local_repair_trigger::<3>(
                DelaunayRepairPolicy::EveryN(NonZeroUsize::new(128).unwrap()),
                7,
                TopologyGuarantee::Pseudomanifold,
                threshold
            ),
            None
        );
    }
}
