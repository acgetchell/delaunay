//! Public prelude smoke tests.
//!
//! These tests intentionally use focused preludes instead of module-internal
//! paths so doctests, integration tests, examples, and benchmarks have a small
//! import contract to copy from.

#![forbid(unsafe_code)]
#![expect(
    clippy::result_large_err,
    reason = "tests preserve typed construction, repair, and delaunayize errors"
)]

use delaunay::builder::DelaunayTriangulationBuilder as BuilderModuleBuilder;
use delaunay::construction::{
    ConstructionOptions as ConstructionModuleOptions,
    InsertionOrderStrategy as ConstructionModuleInsertionOrderStrategy,
    PeriodicQuotientFacetKeyDerivationFailure as ConstructionModulePeriodicFacetFailure,
    dedup_vertices_epsilon,
};
use delaunay::delaunayize::{
    DelaunayRefinementBuilder as ModuleDelaunayRefinementBuilder,
    DelaunayizeError as DelaunayizeModuleError,
};
use delaunay::flips::{
    BistellarFlips, DelaunayRepairError as DirectDelaunayRepairError,
    FlipFailureKind as DirectFlipFailureKind,
    FlipOrientationCheckStage as DirectFlipOrientationCheckStage,
};
use delaunay::geometry::{
    CoordinateConversionError as GeometryModuleCoordinateConversionError,
    CoordinateRange as GeometryCoordinateRange,
    LabeledSimplexRealization as GeometryModuleLabeledSimplexRealization,
    ToroidalDomain as GeometryModuleToroidalDomain,
    ToroidalDomainError as GeometryModuleToroidalDomainError,
    validate_simplex_intersection as geometry_module_validate_simplex_intersection,
};
use delaunay::incremental_builder::{
    DelaunayIncrementalBuilder as ModuleDelaunayIncrementalBuilder,
    DelaunayIncrementalBuilderError as ModuleDelaunayIncrementalBuilderError,
};
use delaunay::pachner::PachnerMoves as DirectPachnerMoves;
use delaunay::prelude::algorithms::{ConflictError, LocateResult};
use delaunay::prelude::collections::{
    SecureHashMap as ScopedSecureHashMap, SecureHashSet as ScopedSecureHashSet,
    SimplexSecondaryMap as ScopedSimplexSecondaryMap, Uuid,
};
use delaunay::prelude::construction::{
    CavityFillingError, CavityRepairStage, ConstructionOptions, ConstructionSkipSample,
    ConstructionSlowInsertionSample, ConstructionStatistics,
    CoordinateRangeError as ConstructionCoordinateRangeError,
    CoordinateRangeOrdering as ConstructionCoordinateRangeOrdering,
    CoordinateValidationError as ConstructionCoordinateValidationError, DedupPolicy,
    DedupTolerance, DeduplicationError, DelaunayConstructionFailure,
    DelaunayConstructionRetryFailure, DelaunayError, DelaunayIncrementalBuilder,
    DelaunayIncrementalBuilderError, DelaunayRepairPolicy, DelaunayResult, DelaunayTriangulation,
    DelaunayTriangulationBuilder, DelaunayTriangulationConstructionError,
    DelaunayTriangulationConstructionErrorWithStatistics,
    DelaunayTriangulationValidationError as ConstructionDelaunayTriangulationValidationError,
    DelaunayVerificationError as ConstructionDelaunayVerificationError, ExplicitConstructionError,
    FinalDelaunayValidationContext, FinalTopologyValidationContext,
    GlobalTopologyModelError as ConstructionGlobalTopologyModelError, InsertionOrderStrategy,
    InvalidCoordinateValue as ConstructionInvalidCoordinateValue,
    InvalidPositiveScalar as ConstructionInvalidPositiveScalar,
    PeriodicQuotientFacetKeyDerivationFailure as ConstructionPeriodicFacetFailure,
    RandomPointGenerationError, SimplexValidationError,
    SpatialIndexConstructionFailure as ConstructionSpatialIndexConstructionFailure,
    SphericalDelaunayBuilder, SphericalDelaunayConstructionError, SphericalDelaunayTriangulation,
    SphericalDelaunayValidationError, SphericalSimplex, SphericalSimplexError,
    SphericalValidationLayer, TopologyGuarantee, ToroidalDomain as ConstructionToroidalDomain,
    TriangulationRealizationValidationError as ConstructionTriangulationRealizationValidationError,
    Vertex, VertexValidationError, vertex,
    vertices_from_points as construction_vertices_from_points,
};
use delaunay::prelude::delaunayize::{
    DelaunayRefinementBuilder,
    DelaunayTriangulationBuilder as DelaunayizeDelaunayTriangulationBuilder, DelaunayizeError,
    DelaunayizeOutcome, DelaunayizeResult, SimplexDataRestoreError,
};
use delaunay::prelude::deletion::{
    DeleteVertexError as FocusedDeleteVertexError, TriangulationRepairOperation,
    VertexKey as DeletionVertexKey,
};
#[cfg(feature = "diagnostics")]
use delaunay::prelude::diagnostics::debug_print_first_delaunay_violation;
use delaunay::prelude::diagnostics::{
    ConstructionTelemetry, DuplicateDetectionCollector, DuplicateDetectionMetrics,
};
use delaunay::prelude::export::{
    InvalidCoordinateValue as ExportPreludeInvalidCoordinateValue,
    PeriodicVisualizationData as ExportPreludePeriodicVisualizationData,
    VISUALIZATION_SCHEMA as ExportPreludeVisualizationSchema,
    ValidatedVisualizationData as ExportPreludeValidatedVisualizationData,
    VisualizationData as ExportPreludeVisualizationData,
    VisualizationDataValidationError as ExportPreludeVisualizationDataValidationError,
    VisualizationExportError as ExportPreludeVisualizationExportError,
    VisualizationTopologyGuarantee as ExportPreludeVisualizationTopologyGuarantee,
    VisualizationTopologyKind as ExportPreludeVisualizationTopologyKind,
};
use delaunay::prelude::generators::{
    CoordinateRange, CoordinateRangeError, InvalidPositiveScalar, RandomPointCount,
    RandomPointCountError, RandomPointGenerationError as GeneratorRandomPointGenerationError,
    RandomTriangulationBuilder, RandomTriangulationBuilderError, generate_grid_points,
    generate_random_points_in_range_seeded, try_generate_random_points_seeded,
};
use delaunay::prelude::geometry::{
    AdaptiveKernel, ArrayConversionFailureReason, CircumcenterError, CircumcenterFailureReason,
    CoordinateConversionError, CoordinateConversionValue, CoordinateValidationError,
    CoordinateValues, DegenerateGeometry, DegenerateMeasure, DegenerateSimplexReason,
    ExactPredicates, FiniteCoordinateValue, InvalidCoordinateValue, Kernel, LaError,
    LabeledSimplexRealization, LabeledSimplexRealizationError, MatrixError, PeriodicSimplexSpan,
    PeriodicTiePolicy, Point, QualitySimplexVerticesError, SimplexIntersectionFailure,
    SimplexIntersectionWitness, SimplexRealizationBuffer, SurfaceMeasureError,
    ValueConversionError, ValueConversionFailureReason, axis_aligned_bounding_boxes_overlap,
    coordinate_range_for_axis, periodic_simplex_span, validate_simplex_intersection,
};
use delaunay::prelude::insertion::{
    InitialSimplexConstructionError, InitialSimplexUnexpectedInsertionStage, InsertionError,
    InsertionErrorKind as FocusedInsertionErrorKind, InsertionTopologyValidationContext,
    NeighborRebuildError, TdsValidationFailure,
};
use delaunay::prelude::operations::{
    InsertionResult as OperationInsertionResult,
    InsertionStatistics as OperationInsertionStatistics, RepairDecision as OperationRepairDecision,
    RepairSkipReason as OperationRepairSkipReason, SuspicionFlags as OperationSuspicionFlags,
    TopologicalOperation,
};
use delaunay::prelude::ordering::{
    CoordinateRange as OrderingRange, CoordinateRangeError as OrderingRangeError, HilbertBitDepth,
    HilbertError, HilbertQuantizedBatch, MAX_HILBERT_BITS, hilbert_index_in_range,
    hilbert_indices_prequantized, hilbert_quantize_batch_in_range, hilbert_quantize_in_range,
    hilbert_sort_by_stable_in_range, hilbert_sort_by_unstable_in_range,
    hilbert_sorted_indices_in_range, try_hilbert_index, try_hilbert_quantize,
    try_hilbert_sort_by_stable, try_hilbert_sort_by_unstable, try_hilbert_sorted_indices,
};
use delaunay::prelude::pachner::{
    BistellarFlipKind as PachnerBistellarFlipKind, EdgeKey as PachnerEdgeKey,
    EdgeKeyError as PachnerEdgeKeyError, FacetError as PachnerFacetError,
    FacetHandle as PachnerFacetHandle, FlipDirection as PachnerFlipDirection,
    FlipError as PachnerFlipError, PachnerMove, PachnerMoveFeasibility, PachnerMoveResult,
    PachnerMoves, PachnerProposal, RidgeHandle as PachnerRidgeHandle,
    SimplexKey as PachnerSimplexKey, TopologyOwner as PachnerTopologyOwner,
    TopologyOwnerId as PachnerTopologyOwnerId, TriangleHandle as PachnerTriangleHandle,
    TriangleHandleError as PachnerTriangleHandleError, Vertex as PachnerVertex,
    VertexKey as PachnerVertexKey, vertex as pachner_vertex,
};
use delaunay::prelude::query::{
    AllFacetsIter as QueryAllFacetsIter, BoundaryFacetsIter as QueryBoundaryFacetsIter,
    CavityBoundary as QueryCavityBoundary, ConflictRegion as QueryConflictRegion,
    ConflictSimplexView as QueryConflictSimplexView, ConvexHull, ConvexHullConstructionError,
    ConvexHullInsufficientDataReason as QueryConvexHullInsufficientDataReason,
    ConvexHullQueryError, EdgeIndex as QueryEdgeIndex, EdgeKey as QueryEdgeKey,
    EdgeView as QueryEdgeView, FacetHandle as QueryFacetHandle,
    FacetIncidenceView as QueryFacetIncidenceView, IncidenceView as QueryIncidenceView,
    OneSidedFacetsIter as QueryOneSidedFacetsIter, QueryError,
    RidgeCandidate as QueryRidgeCandidate, RidgeCandidateError as QueryRidgeCandidateError,
    RidgeHandle as QueryRidgeHandle, RidgeLinkView as QueryRidgeLinkView,
    RidgeQuery as QueryRidgeQuery, RidgeView as QueryRidgeView,
    SimplexBarycenterError as QuerySimplexBarycenterError,
    SimplexDataFillError as QuerySimplexDataFillError, SimplexFacetsIter as QuerySimplexFacetsIter,
    SimplexNeighborIndex as QuerySimplexNeighborIndex, TopologyIndexBuildError,
    TriangulationAdjacency as QueryTriangulationAdjacency,
};
use delaunay::prelude::repair::{
    DelaunayCheckPolicy, DelaunayRepairDiagnostics, DelaunayRepairError,
    DelaunayRepairHeuristicRebuildFailure, DelaunayRepairHeuristicRebuildFailureKind,
    DelaunayRepairHeuristicVertexContext, DelaunayRepairOperation,
    DelaunayRepairOrientationCanonicalizationFailure,
    DelaunayRepairOrientationCanonicalizationFailureKind, DelaunayRepairPostconditionFailure,
    DelaunayRepairStats, DelaunayRepairVerificationContext, DelaunayTriangulationValidationError,
    FlipEdgeAdjacencyError, FlipError, FlipFailureKind,
    FlipOrientationCheckStage as RepairFlipOrientationCheckStage, FlipTriangleAdjacencyError,
    FlipVertexAdjacencyError, GlobalTopology as RepairGlobalTopology, PlManifoldRepairConfig,
    PlManifoldRepairError, PlManifoldRepairRefinementError, PlManifoldRepairStage,
    PlManifoldRepairStats, PlManifoldTdsRepairResult, RepairQueueOrder, repair_pl_manifold_tds,
};
use delaunay::prelude::tds::{
    AllFacetsIter as TdsAllFacetsIter, BoundaryFacetsIter as TdsBoundaryFacetsIter,
    DataType as TdsDataType, EdgeKeyError, EdgeView, FacetError,
    FacetIncidenceView as TdsFacetIncidenceView, FacetView, NeighborSlot,
    OneSidedFacetsIter as TdsOneSidedFacetsIter, SimplexFacetsIter as TdsSimplexFacetsIter,
    SimplexKey, Tds, TdsBuilder, TdsConstructionError, TdsDraft, TdsDraftError,
    TdsDraftInsertionError, TdsError, TdsMutationError, TopologyOwner as TdsTopologyOwner,
    TopologyOwnerId as TdsTopologyOwnerId, VertexKey,
};
use delaunay::prelude::topology::spaces::{
    GlobalTopology, GlobalTopologyModelError, LiftedLinkEdge, LiftedVertexId, SphericalMetric,
    SphericalPoint, SphericalPointError, TopologyKind, ToroidalConstructionMode, ToroidalDomain,
    ToroidalDomainError,
};
use delaunay::prelude::topology::validation::{
    GlobalTopology as TopologyValidationGlobalTopology, ManifoldError, RidgeCandidate,
    RidgeCandidateError, RidgeLinkView, RidgeQuery, RidgeView,
};
use delaunay::prelude::triangulation::{
    AllFacetsIter as TriangulationAllFacetsIter,
    BoundaryFacetsIter as TriangulationBoundaryFacetsIter,
    CavityBoundary as TriangulationCavityBoundary, ConflictRegion as TriangulationConflictRegion,
    ConflictSimplexView as TriangulationConflictSimplexView, EdgeIndex as GenericEdgeIndex,
    FastKernel as TriangulationFastKernel, IncidenceView as GenericIncidenceView,
    InsertionError as TriangulationInsertionError, ManifoldError as TriangulationManifoldError,
    OneSidedFacetsIter as TriangulationOneSidedFacetsIter,
    PeriodicQuotientFacetKeyDerivationFailure as TriangulationPeriodicFacetFailure,
    QueryError as TriangulationQueryError, RidgeCandidate as TriangulationRidgeCandidate,
    RidgeCandidateError as TriangulationRidgeCandidateError,
    RidgeHandle as TriangulationRidgeHandle, RidgeLinkView as TriangulationRidgeLinkView,
    RidgeQuery as TriangulationRidgeQuery, RidgeView as TriangulationRidgeView,
    SimplexFacetsIter as GenericSimplexFacetsIter,
    SimplexNeighborIndex as GenericSimplexNeighborIndex,
    SpatialIndexConstructionFailure as GenericSpatialIndexConstructionFailure,
    TdsError as TriangulationTdsError, TopologyGuarantee as TriangulationTopologyGuarantee,
    Triangulation as GenericTriangulation, TriangulationAdjacency as GenericTriangulationAdjacency,
    TriangulationBuildFailure as GenericTriangulationBuildFailure,
    TriangulationBuilder as GenericTriangulationBuilder,
    TriangulationConstructionError as GenericTriangulationConstructionError,
    TriangulationEditError, TriangulationValidationErrorKind,
    ValidationConfigurationError as TriangulationValidationConfigurationError,
    ValidationPolicy as TriangulationValidationPolicy, VertexRemovalError,
    vertex as triangulation_vertex,
};
use delaunay::prelude::validation::{
    DelaunayValidationError as FocusedDelaunayValidationError,
    DelaunayViolationDetail as FocusedDelaunayViolationDetail,
    DelaunayViolationReport as FocusedDelaunayViolationReport, InvariantError,
    InvariantKind as FocusedInvariantKind, InvariantViolation as FocusedInvariantViolation,
    ManifoldError as FocusedValidationManifoldError,
    SphericalDelaunayValidationError as FocusedSphericalDelaunayValidationError,
    SphericalValidationLayer as FocusedSphericalValidationLayer,
    TopologyGuarantee as FocusedValidationTopologyGuarantee,
    TriangulationValidationReport as FocusedValidationReport, ValidationCadence,
    ValidationConfigurationError as FocusedValidationConfigurationError,
    ValidationPolicy as FocusedValidationPolicy,
    delaunay_violation_report as focused_delaunay_violation_report,
    find_delaunay_violations as focused_find_delaunay_violations,
};
use delaunay::prelude::{
    ConstructionStatistics as RootPreludeConstructionStatistics,
    CoordinateRange as RootCoordinateRange, DelaunayError as RootDelaunayError,
    DelaunayIncrementalBuilder as RootPreludeDelaunayIncrementalBuilder,
    DelaunayIncrementalBuilderError as RootPreludeDelaunayIncrementalBuilderError,
    DelaunayResult as RootDelaunayResult, DelaunayTriangulation as RootDelaunayTriangulation,
    DelaunayTriangulationBuilder as RootDelaunayTriangulationBuilder,
    DelaunayTriangulationConstructionErrorWithStatistics as RootPreludeConstructionErrorWithStatistics,
    DelaunayValidationError, DelaunayViolationDetail as RootDelaunayViolationDetail,
    DelaunayViolationReport as RootDelaunayViolationReport, EdgeIndex as RootEdgeIndex,
    FacetIncidenceView as RootFacetIncidenceView, FlipFailureKind as RootFlipFailureKind,
    FlipOrientationCheckStage as RootFlipOrientationCheckStage,
    GlobalTopology as RootGlobalTopology, GlobalTopologyModelError as RootGlobalTopologyModelError,
    IncidenceView as RootIncidenceView,
    InitialSimplexUnexpectedInsertionStage as RootInitialSimplexUnexpectedInsertionStage,
    InvariantError as RootInvariantError, InvariantKind as RootInvariantKind,
    InvariantViolation as RootInvariantViolation,
    PeriodicQuotientFacetKeyDerivationFailure as RootPreludePeriodicFacetFailure,
    PlManifoldRepairStage as RootPreludePlManifoldRepairStage,
    RidgeCandidate as RootRidgeCandidate, RidgeCandidateError as RootRidgeCandidateError,
    RidgeHandle as RootRidgeHandle, RidgeLinkView as RootRidgeLinkView,
    RidgeQuery as RootRidgeQuery, RidgeView as RootRidgeView, SecureHashMap, SecureHashSet,
    SimplexBarycenterError as RootPreludeSimplexBarycenterError,
    SimplexDataFillError as RootPreludeSimplexDataFillError,
    SimplexNeighborIndex as RootSimplexNeighborIndex, TopologyError as RootTopologyError,
    TopologyGuarantee as RootTopologyGuarantee, TopologyKind as RootTopologyKind,
    ToroidalConstructionMode as RootToroidalConstructionMode, ToroidalDomain as RootToroidalDomain,
    ToroidalDomainError as RootToroidalDomainError,
    TriangulationAdjacency as RootTriangulationAdjacency,
    TriangulationValidationReport as RootTriangulationValidationReport,
    ValidationConfigurationError as RootValidationConfigurationError,
    ValidationPolicy as RootValidationPolicy,
    delaunay_violation_report as root_delaunay_violation_report, query as focused,
    vertex as root_vertex, vertices_from_points as prelude_vertices_from_points,
};
use delaunay::query::{
    AllFacetsIter as QueryFacadeAllFacetsIter, BoundaryFacetsIter as QueryFacadeBoundaryFacetsIter,
    ConvexHullInsufficientDataReason as QueryFacadeConvexHullInsufficientDataReason,
    EdgeIndex as QueryFacadeEdgeIndex, FacetHandle as QueryFacadeFacetHandle,
    IncidenceView as QueryFacadeIncidenceView, OneSidedFacetsIter as QueryFacadeOneSidedFacetsIter,
    RidgeCandidate as QueryFacadeRidgeCandidate,
    RidgeCandidateError as QueryFacadeRidgeCandidateError, RidgeHandle as QueryFacadeRidgeHandle,
    RidgeLinkView as QueryFacadeRidgeLinkView, RidgeQuery as QueryFacadeRidgeQuery,
    RidgeView as QueryFacadeRidgeView, SimplexBarycenterError as QueryFacadeSimplexBarycenterError,
    SimplexDataFillError as QueryFacadeSimplexDataFillError,
    SimplexFacetsIter as QueryFacadeSimplexFacetsIter,
    SimplexNeighborIndex as QueryFacadeSimplexNeighborIndex,
    TriangulationAdjacency as QueryFacadeTriangulationAdjacency,
};
use delaunay::repair::{
    DelaunayCheckPolicy as RepairModuleDelaunayCheckPolicy,
    DelaunayRepairPolicy as RepairModuleDelaunayRepairPolicy,
};
use delaunay::topology::{
    BoundaryFacetClassification as TopologyBoundaryFacetClassification,
    classify_boundary_facet as topology_classify_boundary_facet,
};
use delaunay::validation::{
    DelaunayTriangulationValidationError as ValidationModuleDelaunayTriangulationValidationError,
    ValidationCadence as ValidationModuleCadence,
};
use delaunay::{
    ConstructionOptions as RootConstructionOptions,
    DelaunayConstructionRetryFailure as RootConstructionRetryFailure,
    DelaunayIncrementalBuilder as RootDelaunayIncrementalBuilder,
    DelaunayIncrementalBuilderError as RootDelaunayIncrementalBuilderError,
    DelaunayTriangulationConstructionError as RootDelaunayTriangulationConstructionError,
    DelaunayTriangulationValidationError as RootDelaunayTriangulationValidationError,
    PeriodicQuotientFacetKeyDerivationFailure as RootPeriodicFacetFailure,
    PeriodicVisualizationData as RootPeriodicVisualizationData,
    PlManifoldRepairStage as RootPlManifoldRepairStage,
    SimplexBarycenterError as RootSimplexBarycenterError,
    SimplexDataFillError as RootSimplexDataFillError,
    TriangulationValidationErrorKind as RootValidationKind,
    VISUALIZATION_SCHEMA as RootVisualizationSchema,
    ValidatedVisualizationData as RootValidatedVisualizationData,
    VertexRemovalError as RootRemovalError, VisualizationData as RootVisualizationData,
    VisualizationDataValidationError as RootVisualizationDataValidationError,
    VisualizationExportError as RootVisualizationExportError,
    VisualizationTopologyGuarantee as RootVisualizationTopologyGuarantee,
    VisualizationTopologyKind as RootVisualizationTopologyKind, build_initial_simplex, prelude,
    query, vertices_from_points as root_vertices_from_points,
};

use approx::{abs_diff_eq, assert_relative_eq};
use slotmap::KeyData;

use std::f64::consts::FRAC_PI_2;
use std::{
    assert_matches, collections::HashSet, error::Error, iter, mem::size_of, num::NonZeroUsize, ptr,
};

#[derive(Debug, thiserror::Error)]
enum RootApiExportTestError {
    #[error(transparent)]
    Construction(#[from] RootDelaunayTriangulationConstructionError),
    #[error(transparent)]
    CoordinateConversion(#[from] GeometryModuleCoordinateConversionError),
    #[error(transparent)]
    Validation(#[from] RootDelaunayTriangulationValidationError),
    #[error(transparent)]
    DelaunayRepair(#[from] DirectDelaunayRepairError),
    #[error(transparent)]
    Delaunayize(#[from] DelaunayizeModuleError),
    #[error(transparent)]
    VisualizationExport(#[from] RootVisualizationExportError),
    #[error(transparent)]
    VisualizationValidation(#[from] RootVisualizationDataValidationError),
}

#[derive(Debug, thiserror::Error)]
enum PreludeExportTestError {
    #[error(transparent)]
    FlipKind(#[from] delaunay::prelude::pachner::BistellarFlipKindError),
    #[error(transparent)]
    CoordinateRange(#[from] CoordinateRangeError),
    #[error(transparent)]
    CoordinateConversion(#[from] CoordinateConversionError),
    #[error(transparent)]
    CoordinateValidation(#[from] CoordinateValidationError),
    #[error(transparent)]
    VertexValidation(#[from] VertexValidationError),
    #[error(transparent)]
    RandomPointGeneration(#[from] RandomPointGenerationError),
    #[error(transparent)]
    RandomPointCount(#[from] RandomPointCountError),
    #[error(transparent)]
    RandomTriangulationBuilder(#[from] RandomTriangulationBuilderError),
    #[error(transparent)]
    Construction(#[from] DelaunayTriangulationConstructionError),
    #[error(transparent)]
    ConstructionWithStatistics(#[from] Box<DelaunayTriangulationConstructionErrorWithStatistics>),
    #[error(transparent)]
    DelaunayValidation(#[from] DelaunayValidationError),
    #[error(transparent)]
    DelaunayTriangulationValidation(#[from] DelaunayTriangulationValidationError),
    #[error(transparent)]
    DelaunayRepair(#[from] DelaunayRepairError),
    #[error(transparent)]
    Delaunayize(#[from] DelaunayizeError),
    #[error(transparent)]
    VisualizationExport(#[from] ExportPreludeVisualizationExportError),
    #[error(transparent)]
    VisualizationValidation(#[from] ExportPreludeVisualizationDataValidationError),
    #[error(transparent)]
    Insertion(#[from] InsertionError),
    #[error(transparent)]
    Conflict(#[from] ConflictError),
    #[error(transparent)]
    Manifold(#[from] ManifoldError),
    #[error(transparent)]
    Query(#[from] QueryError),
    #[error(transparent)]
    ConvexHull(#[from] ConvexHullConstructionError),
    #[error(transparent)]
    ConvexHullQuery(#[from] ConvexHullQueryError),
    #[error(transparent)]
    TopologyIndex(#[from] TopologyIndexBuildError),
    #[error(transparent)]
    Facet(#[from] FacetError),
    #[error(transparent)]
    Tds(#[from] TdsError),
    #[error(transparent)]
    Edge(#[from] EdgeKeyError),
    #[error(transparent)]
    PachnerFlip(#[from] PachnerFlipError),
    #[error(transparent)]
    RidgeCandidate(#[from] RidgeCandidateError),
    #[error(transparent)]
    ToroidalDomain(#[from] ToroidalDomainError),
    #[error(transparent)]
    GenericTriangulationConstruction(#[from] GenericTriangulationConstructionError),
    #[error(transparent)]
    Deduplication(#[from] DeduplicationError),
    #[error(transparent)]
    ExplicitConstruction(#[from] ExplicitConstructionError),
    #[error(transparent)]
    Hilbert(#[from] HilbertError),
    #[error("invalid coordinate value: {0}")]
    InvalidCoordinateValue(InvalidCoordinateValue),
    #[error(transparent)]
    LabeledSimplexRealization(#[from] LabeledSimplexRealizationError),
    #[error(transparent)]
    SimplexIntersection(#[from] SimplexIntersectionFailure<usize>),
    #[error(transparent)]
    SphericalConstruction(#[from] SphericalDelaunayConstructionError),
    #[error(transparent)]
    SphericalPoint(#[from] SphericalPointError),
    #[error(transparent)]
    SphericalSimplex(#[from] SphericalSimplexError),
    #[error(transparent)]
    TdsDraft(#[from] TdsDraftError),
    #[error(transparent)]
    TdsDraftInsertion(#[from] TdsDraftInsertionError),
    #[error(transparent)]
    TdsConstruction(#[from] TdsConstructionError),
    #[error(transparent)]
    GenericTriangulationBuild(#[from] GenericTriangulationBuildFailure<(), (), 2>),
    #[error(transparent)]
    Invariant(#[from] InvariantError),
    #[error("expected fixture state was missing: {context}")]
    MissingFixture { context: &'static str },
}

impl From<DelaunayTriangulationConstructionErrorWithStatistics> for PreludeExportTestError {
    fn from(source: DelaunayTriangulationConstructionErrorWithStatistics) -> Self {
        Self::ConstructionWithStatistics(Box::new(source))
    }
}

impl From<InvalidCoordinateValue> for PreludeExportTestError {
    fn from(source: InvalidCoordinateValue) -> Self {
        Self::InvalidCoordinateValue(source)
    }
}

/// Proves the direct flips module keeps the expert trait bound available.
const fn assert_bistellar_flips(_: &impl BistellarFlips<3, VertexData = ()>) {}

#[test]
fn query_payloads_satisfy_the_same_tds_bounds() {
    const fn accepts_tds_payload<T: TdsDataType>() {}
    const fn accepts_query_payload<T: query::DataType>() {
        accepts_tds_payload::<T>();
    }

    accepts_query_payload::<u32>();
}

/// Proves explicit topology edits are available on kernel-backed triangulations.
const fn assert_bistellar_flips_for_kernel<T: BistellarFlips<2, VertexData = ()>>() {}

/// Proves the focused Pachner prelude exports the unified workflow trait.
const fn assert_pachner_moves(_: &impl PachnerMoves<3, VertexData = ()>) {}

/// Proves the root Pachner module exports the same unified workflow trait.
const fn assert_root_pachner_moves(_: &impl DirectPachnerMoves<3, VertexData = ()>) {}

/// Proves unified Pachner dispatch inherits the kernel-backed explicit flip contract.
const fn assert_pachner_moves_for_kernel<T: PachnerMoves<2, VertexData = ()>>() {}

/// Proves the focused Pachner prelude exposes topology-owner provenance.
const fn assert_pachner_topology_owner(_: &impl PachnerTopologyOwner) {}

/// Proves the focused TDS prelude exposes topology-owner provenance.
const fn assert_tds_topology_owner(_: &impl TdsTopologyOwner) {}

/// Proves unified Pachner dispatch remains object-safe with owner provenance.
const fn assert_pachner_moves_for_unsized_trait_objects<
    T: PachnerMoves<2, VertexData = ()> + ?Sized,
>() {
}

const fn assert_pachner_prelude_type_exports(dt: &impl PachnerMoves<3, VertexData = ()>) {
    assert_pachner_moves(dt);
    assert_root_pachner_moves(dt);
    assert_pachner_topology_owner(dt);
    let _pachner_kind_size = size_of::<PachnerBistellarFlipKind>();
    let _pachner_direction_size = size_of::<PachnerFlipDirection>();
    let _pachner_error_size = size_of::<PachnerFlipError>();
    let _pachner_move_size = size_of::<PachnerMove<(), 3>>();
    let _pachner_proposal_size = size_of::<PachnerProposal<(), 3>>();
    let _pachner_move_feasibility_size = size_of::<PachnerMoveFeasibility<3>>();
    let _pachner_result_size = size_of::<PachnerMoveResult<3>>();
    let _pachner_owner_size = size_of::<PachnerTopologyOwnerId>();
    let _pachner_edge_size = size_of::<PachnerEdgeKey<3>>();
    let _pachner_edge_error_size = size_of::<PachnerEdgeKeyError>();
    let _pachner_facet_error_size = size_of::<PachnerFacetError>();
    let _pachner_facet_size = size_of::<PachnerFacetHandle>();
    let _pachner_ridge_size = size_of::<PachnerRidgeHandle>();
    let _pachner_simplex_size = size_of::<PachnerSimplexKey>();
    let _pachner_triangle_size = size_of::<PachnerTriangleHandle>();
    let _pachner_triangle_error_size = size_of::<PachnerTriangleHandleError>();
    let _pachner_vertex_size = size_of::<PachnerVertex<(), 3>>();
    let _pachner_vertex_key_size = size_of::<PachnerVertexKey>();
}

fn assert_pachner_prelude_exports(
    dt: &impl PachnerMoves<3, VertexData = ()>,
    simplex_key: PachnerSimplexKey,
) -> Result<(), PreludeExportTestError> {
    assert_pachner_prelude_type_exports(dt);
    let pachner_vertex: PachnerVertex<(), 3> = pachner_vertex![0.25, 0.25, 0.25]?;
    let pachner_move = PachnerMove::K1Insert {
        simplex_key,
        vertex: pachner_vertex,
    };
    assert_matches!(
        pachner_move,
        PachnerMove::K1Insert { simplex_key: key, .. } if key == simplex_key
    );
    let proposal = dt.propose_pachner(pachner_move)?;
    assert_eq!(proposal.owner_id(), &dt.topology_owner_id());
    let feasibility = proposal.can_attempt_on(dt)?;
    assert_eq!(feasibility.kind, PachnerBistellarFlipKind::try_k1(3)?);
    assert!(feasibility.inserted_face_vertices.is_none());
    Ok(())
}

fn assert_repair_prelude_pl_manifold_exports() {
    let _typed_repair_stats: PlManifoldRepairStats<(), (), 3> = PlManifoldRepairStats::default();
    let _config = PlManifoldRepairConfig::default();
    assert_pl_manifold_repair_function(repair_pl_manifold_tds);
    let repair_stage = PlManifoldRepairStage::RidgeLink;
    assert_eq!(repair_stage, PlManifoldRepairStage::RidgeLink);
    let repair_error = PlManifoldRepairError::TargetedPostconditionValidation {
        source: Box::new(ManifoldError::ManifoldFacetMultiplicity {
            facet_key: 0x1234,
            simplex_count: 3,
        }),
    };
    assert!(repair_error.to_string().contains("postcondition"));
}

type PlManifoldRepairFunction =
    fn(
        Tds<(), (), 3>,
        RepairGlobalTopology<3>,
        &PlManifoldRepairConfig,
    )
        -> Result<PlManifoldTdsRepairResult<(), (), 3>, PlManifoldRepairRefinementError<(), (), 3>>;

const fn assert_pl_manifold_repair_function(_: PlManifoldRepairFunction) {}

const fn assert_send_sync_unpin<T: Send + Sync + Unpin>() {}

const fn assert_error<T: Error>() {}

#[test]
fn public_builder_stages_warn_when_discarded() -> Result<(), PreludeExportTestError> {
    // A generic passthrough isolates type-level warnings from constructor
    // attributes. Each expectation must be fulfilled independently by the compiler.
    const fn returned_stage<T>(stage: T) -> T {
        stage
    }

    let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    let simplices = [vec![0, 1, 2]];

    #[expect(unused_must_use, reason = "unfinished TDS builder must warn")]
    returned_stage(TdsBuilder::new(&vertices, &simplices));

    #[expect(unused_must_use, reason = "unfinished TDS draft must warn")]
    returned_stage(TdsDraft::<(), (), 2>::new());

    #[expect(unused_must_use, reason = "unfinished triangulation builder must warn")]
    returned_stage(GenericTriangulationBuilder::new(
        Tds::<(), (), 2>::empty(),
        AdaptiveKernel::<f64>::new(),
    ));

    #[expect(
        unused_must_use,
        reason = "successful fallible builder stage must warn"
    )]
    returned_stage(DelaunayTriangulationBuilder::new(&vertices).try_toroidal([1.0; 2])?);

    #[expect(unused_must_use, reason = "unfinished incremental builder must warn")]
    returned_stage(DelaunayIncrementalBuilder::<_, (), (), 2>::new());

    #[expect(unused_must_use, reason = "unfinished refinement builder must warn")]
    returned_stage(DelaunayRefinementBuilder::new(
        DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?,
    ));

    #[expect(
        unused_must_use,
        reason = "successful spherical parsing is not construction"
    )]
    returned_stage(SphericalDelaunayBuilder::<2>::try_new([[1.0, 0.0, 0.0]])?);

    let count = NonZeroUsize::new(3).ok_or(PreludeExportTestError::MissingFixture {
        context: "three is a valid nonzero point count",
    })?;
    #[expect(unused_must_use, reason = "unfinished random builder must warn")]
    returned_stage(RandomTriangulationBuilder::<2>::try_new(
        count,
        (-1.0, 1.0),
    )?);
    Ok(())
}

fn assert_construction_prelude_unsupported_topology_variants() {
    let unsupported_euclidean_topology =
        DelaunayConstructionFailure::EuclideanUnsupportedGlobalTopology {
            topology: TopologyKind::Spherical,
        };
    assert_matches!(
        unsupported_euclidean_topology,
        DelaunayConstructionFailure::EuclideanUnsupportedGlobalTopology {
            topology: TopologyKind::Spherical,
        }
    );
    let conflicting_periodic_topology =
        DelaunayConstructionFailure::PeriodicImageConflictingGlobalTopology {
            requested_topology: TopologyKind::Euclidean,
            requested_mode: None,
            requested_periods: None,
            expected_mode: ToroidalConstructionMode::PeriodicImagePoint,
            expected_periods: vec![1.0, 1.0],
        };
    assert_matches!(
        conflicting_periodic_topology,
        DelaunayConstructionFailure::PeriodicImageConflictingGlobalTopology {
            requested_topology: TopologyKind::Euclidean,
            requested_mode: None,
            requested_periods: None,
            expected_mode: ToroidalConstructionMode::PeriodicImagePoint,
            expected_periods,
        }
        if expected_periods.as_slice() == [1.0, 1.0]
    );
}

#[test]
fn incremental_builder_exports_cover_each_intended_public_path() {
    let _: RootDelaunayIncrementalBuilder<_, (), (), 2> = RootDelaunayIncrementalBuilder::new();
    let _: ModuleDelaunayIncrementalBuilder<_, (), (), 2> = ModuleDelaunayIncrementalBuilder::new();
    let _: DelaunayIncrementalBuilder<_, (), (), 2> = DelaunayIncrementalBuilder::new();
    let _: RootPreludeDelaunayIncrementalBuilder<_, (), (), 2> =
        RootPreludeDelaunayIncrementalBuilder::new();

    let error = DelaunayIncrementalBuilderError::IncompleteBootstrap {
        dimension: 2,
        vertex_count: 1,
    };
    let _: &RootDelaunayIncrementalBuilderError = &error;
    let _: &ModuleDelaunayIncrementalBuilderError = &error;
    let _: &RootPreludeDelaunayIncrementalBuilderError = &error;
}

#[test]
fn construction_prelude_exports_common_delaunay_error_aliases() {
    let source = CoordinateConversionError::InvalidSimplexPointCount {
        actual: 2,
        expected: 3,
        dimension: 2,
    };

    let focused_error = DelaunayError::from(source.clone());
    assert_matches!(
        focused_error,
        DelaunayError::CoordinateConversion { source: err } if err.as_ref() == &source
    );

    let root_error = RootDelaunayError::from(source.clone());
    assert_matches!(
        root_error,
        RootDelaunayError::CoordinateConversion { source: err } if err.as_ref() == &source
    );

    let no_vertices: [Vertex<(), 2>; 0] = [];
    let construction = DelaunayTriangulationBuilder::new(&no_vertices)
        .build()
        .expect_err("empty Delaunay construction should fail");
    assert_matches!(
        DelaunayError::from(construction),
        DelaunayError::Construction { source }
            if matches!(
                source.as_ref(),
                DelaunayTriangulationConstructionError::Triangulation { source:
                    DelaunayConstructionFailure::InsufficientVertices { dimension: 2, .. }
                 }
            )
    );

    let insertion = InsertionError::DuplicateCoordinates {
        coordinates: CoordinateValues::from([0.0, 0.0]),
    };
    assert_matches!(
        DelaunayError::from(insertion.clone()),
        DelaunayError::Insertion { source: err } if err.as_ref() == &insertion
    );

    let incremental_build = DelaunayIncrementalBuilderError::IncompleteBootstrap {
        dimension: 2,
        vertex_count: 1,
    };
    let root_incremental_build: RootDelaunayIncrementalBuilderError = incremental_build.clone();
    assert_matches!(
        DelaunayError::from(root_incremental_build),
        DelaunayError::IncrementalConstruction { source }
            if source.as_ref() == &incremental_build
    );

    let delete_vertex = FocusedDeleteVertexError::VertexNotFound {
        vertex_key: VertexKey::from(KeyData::from_ffi(2)),
    };
    assert_matches!(
        DelaunayError::from(delete_vertex.clone()),
        DelaunayError::DeleteVertex { source: err } if err.as_ref() == &delete_vertex
    );

    let flip = FlipError::DegenerateSimplex;
    assert_matches!(
        DelaunayError::from(flip.clone()),
        DelaunayError::Flip { source: err } if err.as_ref() == &flip
    );

    let tds_mutation = TdsMutationError::from(TdsError::SimplexNotFound {
        simplex_key: SimplexKey::from(KeyData::from_ffi(3)),
        context: "prelude smoke test".to_owned(),
    });
    assert_matches!(
        DelaunayError::from(tds_mutation.clone()),
        DelaunayError::TdsMutation { source: err } if err.as_ref() == &tds_mutation
    );
}

#[test]
fn construction_prelude_exports_low_level_delaunay_error_aliases() {
    let generic_construction = GenericTriangulationConstructionError::FailedToCreateSimplex {
        source: SimplexValidationError::VertexCountMismatch {
            actual: 2,
            expected: 3,
            dimension: 2,
        },
    };
    assert_matches!(
        DelaunayError::from(generic_construction.clone()),
        DelaunayError::TriangulationConstruction { source: err }
            if err.as_ref() == &generic_construction
    );

    let tds_construction = TdsConstructionError::ValidationError {
        source: TdsError::InconsistentDataStructure {
            message: "prelude smoke test".to_owned(),
        },
    };
    assert_matches!(
        DelaunayError::from(tds_construction.clone()),
        DelaunayError::TdsConstruction { source: err } if err.as_ref() == &tds_construction
    );

    let tds = TdsError::SimplexNotFound {
        simplex_key: SimplexKey::from(KeyData::from_ffi(4)),
        context: "prelude smoke test".to_owned(),
    };
    assert_matches!(
        DelaunayError::from(tds.clone()),
        DelaunayError::Tds { source: err } if err.as_ref() == &tds
    );

    let facet = FacetError::FacetNotFoundInTriangulation;
    assert_matches!(
        DelaunayError::from(facet.clone()),
        DelaunayError::Facet { source: err } if err.as_ref() == &facet
    );

    let simplex = SimplexValidationError::DuplicateVertices;
    assert_matches!(
        DelaunayError::from(simplex.clone()),
        DelaunayError::SimplexValidation { source: err } if err.as_ref() == &simplex
    );

    let query = QueryError::from(TdsError::InconsistentDataStructure {
        message: "prelude smoke test".to_owned(),
    });
    assert_matches!(
        DelaunayError::from(query.clone()),
        DelaunayError::Query { source: err } if err.as_ref() == &query
    );

    let local_delaunay = DelaunayValidationError::DelaunayViolation {
        simplex_key: SimplexKey::from(KeyData::from_ffi(5)),
        simplex_vertices: Box::default(),
        offending_vertex: None,
        neighbor_simplices: Box::default(),
    };
    assert_matches!(
        DelaunayError::from(local_delaunay.clone()),
        DelaunayError::DelaunayPropertyValidation { source: err }
            if err.as_ref() == &local_delaunay
    );
}

#[test]
fn construction_prelude_exports_builder_statistics_terminal() -> Result<(), PreludeExportTestError>
{
    let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];

    let (dt, focused_stats): (DelaunayTriangulation<_, (), (), 2>, ConstructionStatistics) =
        DelaunayTriangulationBuilder::new(&vertices).build_with_statistics()?;
    let root_prelude_stats: RootPreludeConstructionStatistics = focused_stats;
    assert_eq!(dt.number_of_vertices(), root_prelude_stats.inserted);
    assert!(root_prelude_stats.telemetry.has_data());

    let no_vertices: [Vertex<(), 2>; 0] = [];
    let focused_error: DelaunayTriangulationConstructionErrorWithStatistics =
        DelaunayTriangulationBuilder::new(&no_vertices)
            .build_with_statistics()
            .expect_err("empty construction should fail");
    let root_prelude_error: RootPreludeConstructionErrorWithStatistics = focused_error;
    assert_matches!(
        root_prelude_error.error,
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::InsufficientVertices { dimension: 2, .. }
        }
    );

    Ok(())
}

#[test]
fn query_preludes_export_simplex_data_fill_error() -> Result<(), PreludeExportTestError> {
    let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    let mut dt = DelaunayTriangulationBuilder::new(&vertices)
        .simplex_data_type::<usize>()
        .build()?;
    let data: ScopedSimplexSecondaryMap<(Uuid, usize)> = ScopedSimplexSecondaryMap::new();

    let err = dt
        .try_fill_simplex_data_from(&data)
        .expect_err("empty secondary map should miss the live simplex");
    let query_error: QuerySimplexDataFillError = err.clone();
    let query_facade_error: QueryFacadeSimplexDataFillError = err.clone();
    let root_prelude_error: RootPreludeSimplexDataFillError = err.clone();
    let root_error: RootSimplexDataFillError = err.clone();

    assert_matches!(
        query_error,
        QuerySimplexDataFillError::MissingSimplexData { .. }
    );
    assert_matches!(
        query_facade_error,
        QueryFacadeSimplexDataFillError::MissingSimplexData { .. }
    );
    assert_matches!(
        root_prelude_error,
        RootPreludeSimplexDataFillError::MissingSimplexData { .. }
    );
    assert_matches!(
        root_error,
        RootSimplexDataFillError::MissingSimplexData { .. }
    );
    assert_matches!(
        DelaunayError::from(err),
        DelaunayError::SimplexDataFill { source }
            if matches!(
                source.as_ref(),
                RootSimplexDataFillError::MissingSimplexData { .. }
            )
    );

    Ok(())
}

#[test]
fn query_preludes_export_convex_hull_insufficient_data_reason() {
    let reason = QueryConvexHullInsufficientDataReason::NoBoundaryFacets;
    let facade_reason: QueryFacadeConvexHullInsufficientDataReason = reason;
    let error = ConvexHullConstructionError::InsufficientData {
        reason: facade_reason,
    };

    assert_matches!(
        error,
        ConvexHullConstructionError::InsufficientData {
            reason: QueryConvexHullInsufficientDataReason::NoBoundaryFacets,
            ..
        }
    );
}

#[test]
fn query_preludes_export_simplex_barycenter_error() {
    let stale = SimplexKey::from(KeyData::from_ffi(0xCAFE));
    let err = RootSimplexBarycenterError::MissingSimplex { simplex_key: stale };
    let query_error: QuerySimplexBarycenterError = err.clone();
    let query_facade_error: QueryFacadeSimplexBarycenterError = err.clone();
    let root_prelude_error: RootPreludeSimplexBarycenterError = err.clone();
    let root_error: RootSimplexBarycenterError = err.clone();

    assert_matches!(
        query_error,
        QuerySimplexBarycenterError::MissingSimplex { simplex_key }
            if simplex_key == stale
    );
    assert_matches!(
        query_facade_error,
        QueryFacadeSimplexBarycenterError::MissingSimplex { simplex_key }
            if simplex_key == stale
    );
    assert_matches!(
        root_prelude_error,
        RootPreludeSimplexBarycenterError::MissingSimplex { simplex_key }
            if simplex_key == stale
    );
    assert_matches!(
        root_error,
        RootSimplexBarycenterError::MissingSimplex { simplex_key }
            if simplex_key == stale
    );
    assert_matches!(
        DelaunayError::from(err),
        DelaunayError::SimplexBarycenter { source }
            if matches!(
                source.as_ref(),
                RootSimplexBarycenterError::MissingSimplex { simplex_key }
                    if *simplex_key == stale
            )
    );
}

#[test]
fn construction_prelude_exports_validation_and_result_aliases() {
    let configuration =
        FocusedValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
            topology_guarantee: TopologyGuarantee::PLManifold,
            validation_policy: FocusedValidationPolicy::Never,
        };
    let expected_configuration =
        FocusedValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
            topology_guarantee: TopologyGuarantee::PLManifold,
            validation_policy: FocusedValidationPolicy::Never,
        };
    assert_matches!(
        DelaunayError::from(configuration),
        DelaunayError::ValidationConfiguration { source: err }
            if err.as_ref() == &expected_configuration
    );

    let toroidal_domain = ToroidalDomainError::InvalidPeriod {
        axis: 0,
        period: 0.0,
    };
    assert_matches!(
        DelaunayError::from(toroidal_domain),
        DelaunayError::ToroidalDomain { source }
            if matches!(
                source.as_ref(),
                ToroidalDomainError::InvalidPeriod { axis: 0, period }
                    if period.to_bits() == 0.0_f64.to_bits()
            )
    );

    let simplex_key = SimplexKey::from(KeyData::from_ffi(1));
    let validation = ConstructionDelaunayTriangulationValidationError::VerificationFailed {
        source: Box::new(ConstructionDelaunayVerificationError::from(
            DelaunayValidationError::DelaunayViolation {
                simplex_key,
                simplex_vertices: Box::default(),
                offending_vertex: None,
                neighbor_simplices: Box::default(),
            },
        )),
    };
    assert_matches!(
        DelaunayError::from(validation.clone()),
        DelaunayError::Validation { source: err } if err.as_ref() == &validation
    );

    let focused_result: DelaunayResult<()> = Ok(());
    let root_result: RootDelaunayResult<()> = focused_result;
    assert!(root_result.is_ok());
}

#[test]
fn deletion_prelude_exports_delete_vertex_error_and_key() {
    let err = FocusedDeleteVertexError::VertexNotFound {
        vertex_key: DeletionVertexKey::from(KeyData::from_ffi(9)),
    };

    assert_matches!(err, FocusedDeleteVertexError::VertexNotFound { .. });

    let source = InsertionError::CavityFilling {
        reason: CavityFillingError::EmptyFanTriangulation,
    };
    let err = FocusedDeleteVertexError::TriangulationRepairFailed {
        operation: TriangulationRepairOperation::FanTriangulation,
        source: Box::new(source.clone()),
    };
    assert_matches!(
        err,
        FocusedDeleteVertexError::TriangulationRepairFailed {
            operation: TriangulationRepairOperation::FanTriangulation,
            source: preserved,
        } if preserved.as_ref() == &source
    );
}

#[test]
fn construction_prelude_covers_dedup_policy() -> Result<(), PreludeExportTestError> {
    assert_eq!(
        DedupTolerance::try_new(-1.0),
        Err(DeduplicationError::NegativeEpsilon)
    );
    let tolerance = DedupTolerance::try_new(0.0)?;
    let dedup_policy = DedupPolicy::epsilon(tolerance);
    assert_matches!(dedup_policy, DedupPolicy::Epsilon { .. });
    let duplicates = [vertex![0.0, 0.0]?, vertex![0.0, 0.0]?];
    assert_eq!(dedup_vertices_epsilon(&duplicates, tolerance).len(), 2);
    assert_eq!(
        prelude::try_dedup_vertices_epsilon(&duplicates, 0.0)?.len(),
        2
    );
    assert_eq!(prelude::dedup_vertices_exact(&duplicates).len(), 1);
    let filtered = prelude::filter_vertices_excluding(&duplicates, &duplicates[..1]);
    assert_eq!(filtered, [] as [Vertex<(), 2>; 0]);
    Ok(())
}

#[test]
fn construction_prelude_covers_vertex_macro() -> Result<(), PreludeExportTestError> {
    let vertex: Vertex<(), 2> = vertex![0.0, 0.0]?;
    let bracketed: Vertex<(), 2> = vertex!([1.0, 0.0])?;
    let labeled: Vertex<&str, 2> = vertex![0.0, 1.0; data = "boundary"]?;
    let bracketed_labeled: Vertex<String, 2> = vertex!([1.0, 1.0]; data = String::from("corner"),)?;
    let root: Vertex<(), 2> = root_vertex![0.25, 0.75]?;
    let crate_root: Vertex<(), 2> = delaunay::vertex![0.5, 0.5]?;

    assert_relative_eq!(vertex.point().coords().as_slice(), [0.0, 0.0].as_slice());
    assert_relative_eq!(bracketed.point().coords().as_slice(), [1.0, 0.0].as_slice());
    assert_eq!(labeled.data(), Some(&"boundary"));
    assert_relative_eq!(
        bracketed_labeled.point().coords().as_slice(),
        [1.0, 1.0].as_slice()
    );
    assert_eq!(bracketed_labeled.data().map(String::as_str), Some("corner"));
    assert_relative_eq!(root.point().coords().as_slice(), [0.25, 0.75].as_slice());
    assert_relative_eq!(
        crate_root.point().coords().as_slice(),
        [0.5, 0.5].as_slice()
    );
    assert_matches!(
        vertex![f64::NAN, 0.0],
        Err(CoordinateConversionError::NonFiniteValue {
            coordinate_index: 0,
            ..
        })
    );
    Ok(())
}

#[test]
fn construction_prelude_covers_spherical_delaunay_exports() -> Result<(), PreludeExportTestError> {
    let simplex = SphericalSimplex::<2>::try_new(vec![0, 1, 2], 4)?;
    assert_eq!(simplex.vertex_indices(), &[0, 1, 2]);
    assert_matches!(
        SphericalSimplex::<2>::try_new(vec![0, 1], 4),
        Err(SphericalSimplexError::InvalidArity {
            dimension: 2,
            expected: 3,
            actual: 2,
        })
    );

    let points = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    let triangulation: SphericalDelaunayTriangulation<2> =
        SphericalDelaunayBuilder::<2>::try_new(points)?.build()?;
    assert_eq!(triangulation.number_of_simplices(), 4);

    assert_eq!(
        SphericalValidationLayer::Delaunay.to_string(),
        "Level 5 Geometric Predicates"
    );
    let _construction_error_size = size_of::<SphericalDelaunayConstructionError>();
    let _validation_error_size = size_of::<SphericalDelaunayValidationError>();
    Ok(())
}

#[test]
fn construction_prelude_covers_typed_construction_failure_variants() {
    assert_eq!(
        FinalTopologyValidationContext::ConstructionFinalize.to_string(),
        "topology validation failed after construction"
    );
    assert_eq!(
        FinalDelaunayValidationContext::PeriodicQuotientDelaunay.to_string(),
        "periodic quotient failed final Level 5 Delaunay validation"
    );
    assert_eq!(
        InsertionTopologyValidationContext::PostInsertion.to_string(),
        "post-insertion topology validation failed"
    );
    assert_matches!(
        DelaunayConstructionFailure::GeometricDegeneracy {
            message: "synthetic".to_string(),
        },
        DelaunayConstructionFailure::GeometricDegeneracy { .. }
    );
    let unsupported_periodic_dimension =
        DelaunayConstructionFailure::UnsupportedPeriodicDimension {
            dimension: 4,
            max_validated_dimension: 3,
            tracking_issue: 416,
        };
    assert_matches!(
        unsupported_periodic_dimension,
        DelaunayConstructionFailure::UnsupportedPeriodicDimension {
            dimension: 4,
            max_validated_dimension: 3,
            tracking_issue: 416,
        }
    );
    assert_construction_prelude_unsupported_topology_variants();
    let topology_model_failure = DelaunayConstructionFailure::TopologyModelConfiguration {
        source: ConstructionGlobalTopologyModelError::PeriodicOffsetsUnsupported {
            kind: TopologyKind::Euclidean,
        },
    };
    assert_matches!(
        topology_model_failure,
        DelaunayConstructionFailure::TopologyModelConfiguration {
            source: ConstructionGlobalTopologyModelError::PeriodicOffsetsUnsupported {
                kind: TopologyKind::Euclidean,
            },
        }
    );
    let vertex_canonicalization_failure = DelaunayConstructionFailure::VertexCanonicalization {
        vertex_index: 2,
        source: GlobalTopologyModelError::NonFiniteCoordinate {
            axis: 1,
            value: f64::INFINITY,
        },
    };
    assert_matches!(
        vertex_canonicalization_failure,
        DelaunayConstructionFailure::VertexCanonicalization {
            vertex_index: 2,
            source: GlobalTopologyModelError::NonFiniteCoordinate {
                axis: 1,
                value,
            },
        } if value.is_infinite()
    );
    let canonicalized_point_failure = DelaunayConstructionFailure::CanonicalizedPointValidation {
        vertex_index: 3,
        source: ConstructionCoordinateValidationError::InvalidCoordinate {
            dimension: 2,
            coordinate_index: 0,
            coordinate_value: ConstructionInvalidCoordinateValue::Nan,
        },
    };
    assert_matches!(
        canonicalized_point_failure,
        DelaunayConstructionFailure::CanonicalizedPointValidation {
            vertex_index: 3,
            source: ConstructionCoordinateValidationError::InvalidCoordinate {
                dimension: 2,
                coordinate_index: 0,
                coordinate_value: ConstructionInvalidCoordinateValue::Nan,
            },
        }
    );
    let cavity_failure = DelaunayConstructionFailure::InsertionCavityFilling {
        source: CavityFillingError::EmptyFanTriangulation,
    };
    assert_matches!(
        cavity_failure,
        DelaunayConstructionFailure::InsertionCavityFilling {
            source: CavityFillingError::EmptyFanTriangulation,
        }
    );
}

#[test]
fn construction_errors_expose_periodic_facet_failure_fields() {
    let module_reason = ConstructionModulePeriodicFacetFailure::RelativeOffsetOutOfRange {
        axis: 2,
        component: -1,
    };
    let root_reason: RootPeriodicFacetFailure = module_reason;
    let prelude_reason: RootPreludePeriodicFacetFailure = root_reason;
    let construction_reason: ConstructionPeriodicFacetFailure = prelude_reason;
    let reason: TriangulationPeriodicFacetFailure = construction_reason;
    let generic_error = GenericTriangulationConstructionError::PeriodicQuotientFacetKeyDerivation {
        facet_index: 3,
        reason,
    };
    assert_matches!(
        generic_error,
        GenericTriangulationConstructionError::PeriodicQuotientFacetKeyDerivation {
            facet_index: 3,
            reason: TriangulationPeriodicFacetFailure::RelativeOffsetOutOfRange {
                axis: 2,
                component: -1,
            },
        }
    );
    let error = DelaunayTriangulationConstructionError::from(generic_error);
    assert_matches!(
        error,
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::PeriodicQuotientFacetKeyDerivation {
                facet_index: 3,
                reason: ConstructionPeriodicFacetFailure::RelativeOffsetOutOfRange {
                    axis: 2,
                    component: -1,
                },
            },
        }
    );
}

#[test]
fn construction_prelude_covers_retry_exhaustion_source() {
    let retry_failure = DelaunayConstructionFailure::ShuffledRetryExhausted {
        attempt_count: 7,
        source: Box::new(DelaunayConstructionRetryFailure::Construction {
            source: Box::new(DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::GeometricDegeneracy {
                    message: "collinear".to_string(),
                },
            }),
        }),
    };

    assert_matches!(
        &retry_failure,
        DelaunayConstructionFailure::ShuffledRetryExhausted {
            attempt_count: 7,
            source,
        } if matches!(
            source.as_ref(),
            DelaunayConstructionRetryFailure::Construction { source }
                if matches!(
                    source.as_ref(),
                    DelaunayTriangulationConstructionError::Triangulation { source:
                        DelaunayConstructionFailure::GeometricDegeneracy { message }
                     } if message == "collinear"
                )
        )
    );
    assert!(
        retry_failure
            .to_string()
            .contains("7 construction attempts, including the initial input order")
    );
    assert!(
        !retry_failure
            .to_string()
            .contains("shuffled reconstruction attempts")
    );
}

#[test]
fn root_exports_cover_flattened_public_api() -> Result<(), RootApiExportTestError> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];

    let options: RootConstructionOptions = ConstructionModuleOptions::default()
        .with_insertion_order(ConstructionModuleInsertionOrderStrategy::Input);
    let builder: BuilderModuleBuilder<'_, (), 3> =
        RootDelaunayTriangulationBuilder::new(&vertices).construction_options(options);
    let dt: RootDelaunayTriangulation<_, (), (), 3> = builder.build()?;

    assert_eq!(dt.topology_guarantee(), RootTopologyGuarantee::PLManifold);
    assert_eq!(dt.validation_policy(), RootValidationPolicy::ExplicitOnly);
    assert_eq!(
        RootPreludePlManifoldRepairStage::RidgeLink,
        RootPlManifoldRepairStage::RidgeLink
    );
    assert_matches!(
        RootInitialSimplexUnexpectedInsertionStage::NonManifoldTopology {
            facet_hash: 0x00C0_FFEE,
            simplex_count: 3,
        },
        RootInitialSimplexUnexpectedInsertionStage::NonManifoldTopology {
            facet_hash: 0x00C0_FFEE,
            simplex_count: 3
        }
    );
    assert_matches!(
        RootConstructionRetryFailure::Construction {
            source: Box::new(DelaunayTriangulationConstructionError::Triangulation {
                source: DelaunayConstructionFailure::GeometricDegeneracy {
                    message: "synthetic".to_string(),
                },
            }),
        },
        RootConstructionRetryFailure::Construction { .. }
    );
    assert_matches!(
        ValidationModuleCadence::from_optional_every(Some(2)),
        ValidationModuleCadence::EveryN(every) if every.get() == 2
    );
    assert_eq!(
        RepairModuleDelaunayRepairPolicy::default(),
        RepairModuleDelaunayRepairPolicy::EveryInsertion
    );
    assert!(!RepairModuleDelaunayCheckPolicy::default().should_check(1));

    let validation_result: Result<(), ValidationModuleDelaunayTriangulationValidationError> =
        dt.validate();
    validation_result?;
    let root_visualization_data: RootVisualizationData<3> = dt.to_visualization_data()?;
    let periodic: Option<&RootPeriodicVisualizationData> =
        root_visualization_data.periodic.as_ref();
    assert!(periodic.is_none());
    assert_eq!(
        root_visualization_data.metadata.schema,
        RootVisualizationSchema
    );
    assert_eq!(
        root_visualization_data.metadata.topology_kind,
        RootVisualizationTopologyKind::Euclidean
    );
    assert_eq!(
        root_visualization_data.metadata.topology_guarantee,
        RootVisualizationTopologyGuarantee::PLManifold
    );
    let root_validated_data: RootValidatedVisualizationData<3> =
        root_visualization_data.into_validated()?;
    assert_eq!(
        root_validated_data.metadata().schema,
        RootVisualizationSchema
    );
    assert_bistellar_flips(dt.as_triangulation());

    let result = ModuleDelaunayRefinementBuilder::new(dt.into_triangulation())
        .repair_by_flips()
        .build()
        .map_err(delaunay::RefinementError::into_reason)?;
    assert!(!result.outcome.used_fallback_rebuild);
    Ok(())
}

#[test]
fn query_exports_cover_jaccard_comparisons() -> Result<(), focused::JaccardComputationError> {
    let cases = [
        (HashSet::from([1, 2]), HashSet::from([2]), 0.5, 0.5),
        (HashSet::from([1, 2, 3]), HashSet::from([3, 4]), 0.25, 0.75),
    ];
    for (a, b, overlap, separation) in cases {
        for index in [
            query::jaccard_index,
            focused::jaccard_index,
            prelude::jaccard_index,
        ] {
            assert_relative_eq!(index(&a, &b)?, overlap, epsilon = f64::EPSILON);
        }
        for distance in [
            query::jaccard_distance,
            focused::jaccard_distance,
            prelude::jaccard_distance,
        ] {
            assert_relative_eq!(distance(&a, &b)?, separation, epsilon = f64::EPSILON);
        }
        for report in [
            query::format_jaccard_report,
            focused::format_jaccard_report,
            prelude::format_jaccard_report,
        ] {
            let text = report(&a, &b, "left", "right")?;
            assert!(text.contains("left") && text.contains("right"));
        }
    }
    Ok(())
}

#[test]
fn flip_exports_cover_orientation_check_stage() {
    assert_bistellar_flips_for_kernel::<
        GenericTriangulation<TriangulationFastKernel<f64>, (), (), 2>,
    >();
    assert_pachner_moves_for_kernel::<GenericTriangulation<TriangulationFastKernel<f64>, (), (), 2>>(
    );
    assert_pachner_moves_for_unsized_trait_objects::<dyn PachnerMoves<2, VertexData = ()>>();
    assert_matches!(
        DirectFlipOrientationCheckStage::BeforeMutation,
        DirectFlipOrientationCheckStage::BeforeMutation
    );
    assert_matches!(
        RepairFlipOrientationCheckStage::AfterTrialMutation,
        RepairFlipOrientationCheckStage::AfterTrialMutation
    );
    assert_matches!(
        RootFlipOrientationCheckStage::AfterTrialMutation,
        RootFlipOrientationCheckStage::AfterTrialMutation
    );
}

fn assert_edge_view_exports<K>(
    dt: &DelaunayTriangulation<K, (), (), 3>,
    a: VertexKey,
    b: VertexKey,
) -> Result<(), PreludeExportTestError> {
    let edge_key = dt.edge_key(a, b)?;
    let query_edge_key: QueryEdgeKey<3> = edge_key;
    let edge_view: EdgeView<'_, (), (), 3> = dt.edge_view(edge_key)?;
    let query_edge_view: QueryEdgeView<'_, (), (), 3> = dt.edge_view(edge_key)?;

    assert_eq!(query_edge_key, edge_key);
    assert_eq!(edge_view.key(), edge_key);
    assert_eq!(query_edge_view.key(), edge_key);
    assert_ne!(edge_view.incident_simplices(), []);
    Ok(())
}

fn assert_simplex_facet_iter_exports<K>(
    dt: &DelaunayTriangulation<K, (), (), 3>,
    simplex_key: SimplexKey,
) -> Result<(), FacetError> {
    let _query_facade_simplex_facets: QueryFacadeSimplexFacetsIter<'_, (), (), 3> =
        dt.simplex_facets(simplex_key)?;
    let _query_simplex_facets: QuerySimplexFacetsIter<'_, (), (), 3> =
        dt.simplex_facets(simplex_key)?;
    let _tds_simplex_facets: TdsSimplexFacetsIter<'_, (), (), 3> =
        dt.simplex_facets(simplex_key)?;
    let _triangulation_simplex_facets: GenericSimplexFacetsIter<'_, (), (), 3> =
        dt.simplex_facets(simplex_key)?;
    Ok(())
}

fn assert_facet_incidence_exports<K>(
    dt: &DelaunayTriangulation<K, (), (), 3>,
    simplex_key: SimplexKey,
) -> Result<(), PreludeExportTestError> {
    let facet_handle = dt.facet_handle(simplex_key, 0)?;
    let query_facet_handle: QueryFacetHandle = facet_handle;
    let query_facade_facet_handle: QueryFacadeFacetHandle = facet_handle;
    let facet_view: FacetView<'_, (), (), 3> = dt.facet_view(facet_handle)?;
    assert_eq!(facet_view.handle(), facet_handle);
    assert_eq!(query_facet_handle, facet_handle);
    assert_eq!(query_facade_facet_handle, facet_handle);

    let facet_index = dt.facet_incidence_index()?;
    let incidence =
        facet_index
            .get(&facet_view.key())
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "fresh facet-incidence entry",
            })?;
    let root_incidence: RootFacetIncidenceView<'_, '_, (), (), 3> = incidence;
    let query_incidence: QueryFacetIncidenceView<'_, '_, (), (), 3> = incidence;
    let tds_incidence: TdsFacetIncidenceView<'_, '_, (), (), 3> = incidence;

    assert_eq!(root_incidence.facet_key(), query_incidence.facet_key());
    assert_eq!(query_incidence.facet_key(), tds_incidence.facet_key());
    assert!(tds_incidence.is_one_sided());
    let query_facade_one_sided_facets: Option<QueryFacadeOneSidedFacetsIter<'_, (), (), 3>> = None;
    let query_one_sided_facets: Option<QueryOneSidedFacetsIter<'_, (), (), 3>> = None;
    let tds_one_sided_facets: Option<TdsOneSidedFacetsIter<'_, (), (), 3>> = None;
    let triangulation_one_sided_facets: Option<TriangulationOneSidedFacetsIter<'_, (), (), 3>> =
        None;
    assert!(query_facade_one_sided_facets.is_none());
    assert!(query_one_sided_facets.is_none());
    assert!(tds_one_sided_facets.is_none());
    assert!(triangulation_one_sided_facets.is_none());
    let one_sided_count = dt
        .boundary_facets()?
        .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))?;
    assert!(one_sided_count > 0);

    let topology_classification =
        topology_classify_boundary_facet(incidence, GlobalTopology::Euclidean)?;
    assert_matches!(
        topology_classification,
        TopologyBoundaryFacetClassification::Boundary(_)
    );
    Ok(())
}

fn assert_ridge_handle_exports<K>(
    dt: &DelaunayTriangulation<K, (), (), 3>,
    simplex_key: SimplexKey,
) -> Result<(), PreludeExportTestError> {
    let ridge = dt.ridge_handle(simplex_key, 0, 1)?;
    let query_ridge: QueryRidgeHandle = ridge;
    let query_facade_ridge: QueryFacadeRidgeHandle = ridge;
    let root_ridge: RootRidgeHandle = ridge;
    let triangulation_ridge: TriangulationRidgeHandle = ridge;

    assert_eq!(query_ridge, ridge);
    assert_eq!(query_facade_ridge, ridge);
    assert_eq!(root_ridge, ridge);
    assert_eq!(triangulation_ridge, ridge);

    let iter_ridge =
        dt.ridge_handles()
            .next()
            .transpose()?
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "ridge in a constructed tetrahedron",
            })?;
    let query_iter_ridge: QueryRidgeHandle = iter_ridge;
    assert_eq!(query_iter_ridge.simplex_key(), iter_ridge.simplex_key());
    Ok(())
}

fn assert_export_prelude_exports<K, U, V, const D: usize>(
    dt: &DelaunayTriangulation<K, U, V, D>,
) -> Result<(), PreludeExportTestError> {
    let focused_visualization_data: ExportPreludeVisualizationData<D> =
        dt.to_visualization_data()?;
    let periodic: Option<&ExportPreludePeriodicVisualizationData> =
        focused_visualization_data.periodic.as_ref();
    assert!(periodic.is_none());
    assert_eq!(
        focused_visualization_data.metadata.schema,
        ExportPreludeVisualizationSchema
    );
    assert_eq!(
        focused_visualization_data.metadata.topology_kind,
        ExportPreludeVisualizationTopologyKind::Euclidean
    );
    assert_eq!(
        focused_visualization_data.metadata.topology_guarantee,
        ExportPreludeVisualizationTopologyGuarantee::PLManifold
    );
    let focused_validated_visualization_data: ExportPreludeValidatedVisualizationData<D> =
        focused_visualization_data.into_validated()?;
    assert_eq!(
        focused_validated_visualization_data.metadata().schema,
        ExportPreludeVisualizationSchema
    );
    assert_eq!(ExportPreludeInvalidCoordinateValue::Nan.to_string(), "NaN");
    Ok(())
}

fn assert_insertion_prelude_empty_tds_exports() {
    let empty_tds: Tds<(), (), 2> = Tds::empty();
    let _tds_all_facets: TdsAllFacetsIter<'_, (), (), 2> = empty_tds.facets();
    let tds_boundary_facets: Option<TdsBoundaryFacetsIter<'static, (), (), 2>> = None;
    assert!(tds_boundary_facets.is_none());
    assert_eq!(
        CavityRepairStage::PrimaryInsertion.to_string(),
        "primary insertion"
    );
    assert_matches!(LocateResult::Outside, LocateResult::Outside);
    let simplex_key = SimplexKey::from(KeyData::from_ffi(17));
    let conflict_error = ConflictError::FacetIndexOutOfBounds {
        simplex_key,
        facet_index: 256,
        exclusive_upper_bound: 256,
    };
    assert_matches!(
        conflict_error,
        ConflictError::FacetIndexOutOfBounds {
            simplex_key: key,
            facet_index: 256,
            exclusive_upper_bound: 256,
        } if key == simplex_key
    );
    assert_matches!(
        ValidationCadence::from_optional_every(Some(128)),
        ValidationCadence::EveryN(every) if every.get() == 128
    );
}

fn assert_misc_bench_prelude_exports() {
    assert_insertion_prelude_empty_tds_exports();
    assert_send_sync_unpin::<TdsMutationError>();
    assert_send_sync_unpin::<NeighborRebuildError>();
    assert_send_sync_unpin::<TdsValidationFailure>();
    assert_send_sync_unpin::<ConstructionSkipSample>();
    assert_send_sync_unpin::<ConstructionSlowInsertionSample>();
    assert_send_sync_unpin::<DelaunayError>();
    assert_send_sync_unpin::<RootSimplexBarycenterError>();
    assert_send_sync_unpin::<RootSimplexDataFillError>();
    assert_send_sync_unpin::<CoordinateConversionError>();
    assert_send_sync_unpin::<DegenerateSimplexReason>();
    assert_send_sync_unpin::<LaError>();
    assert_send_sync_unpin::<MatrixError>();
    assert!(NeighborSlot::Boundary.is_boundary());
    assert_eq!(
        DegenerateSimplexReason::ZeroOrientation.to_string(),
        "zero orientation"
    );
    assert_matches!(
        MatrixError::OutOfBounds {
            row: 1,
            column: 2,
            dimension: 3
        },
        MatrixError::OutOfBounds { .. }
    );

    let mut root_secure_map: SecureHashMap<[u64; 2], usize> = SecureHashMap::default();
    root_secure_map.insert([1, 2], 3);
    assert_eq!(root_secure_map.get(&[1, 2]), Some(&3));

    let mut root_secure_set: SecureHashSet<[u64; 2]> = SecureHashSet::default();
    root_secure_set.insert([1, 2]);
    assert!(root_secure_set.contains(&[1, 2]));

    let mut scoped_secure_map: ScopedSecureHashMap<[u64; 2], usize> =
        ScopedSecureHashMap::default();
    scoped_secure_map.insert([3, 4], 5);
    assert_eq!(scoped_secure_map.get(&[3, 4]), Some(&5));

    let mut scoped_secure_set: ScopedSecureHashSet<[u64; 2]> = ScopedSecureHashSet::default();
    scoped_secure_set.insert([3, 4]);
    assert!(scoped_secure_set.contains(&[3, 4]));
}

#[test]
fn diagnostics_prelude_covers_default_telemetry() {
    let telemetry = ConstructionTelemetry::default();
    assert!(!telemetry.has_data());
    let collector = DuplicateDetectionCollector::default();
    let snapshot: DuplicateDetectionMetrics = collector.snapshot();
    assert_eq!(snapshot, DuplicateDetectionMetrics::default());
}

#[test]
fn operations_prelude_covers_semantic_operation_surface() {
    let operation = TopologicalOperation::FacetFlip;
    assert!(operation.requires_pl_manifold());
    let decision = OperationRepairDecision::Skip {
        reason: OperationRepairSkipReason::PolicyDisabled,
    };
    assert_matches!(decision, OperationRepairDecision::Skip { .. });
    let statistics = OperationInsertionStatistics {
        attempts: 1,
        simplices_removed_during_repair: 0,
        result: OperationInsertionResult::Inserted,
    };
    assert!(statistics.success());
    assert!(!OperationSuspicionFlags::default().is_suspicious());
}

#[test]
fn preludes_cover_bench_apis() -> Result<(), PreludeExportTestError> {
    let _generated_points: Vec<Point<2>> = try_generate_random_points_seeded(3, (0.0, 1.0), 42)?;

    let vertices: Vec<Vertex<(), 3>> = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let options =
        ConstructionOptions::default().with_insertion_order(InsertionOrderStrategy::Input);
    assert_matches!(
        options.batch_repair_policy(),
        DelaunayRepairPolicy::EveryInsertion
    );
    let dt = DelaunayTriangulation::builder(&vertices)
        .construction_options(options)
        .build()?;

    assert_eq!(dt.topology_guarantee(), TopologyGuarantee::PLManifold);
    assert_export_prelude_exports(&dt)?;
    let _query_facade_all_facets: QueryFacadeAllFacetsIter<'_, (), (), 3> = dt.facets();
    let _query_facade_boundary_facets: QueryFacadeBoundaryFacetsIter<'_, (), (), 3> =
        dt.boundary_facets()?;
    let _query_prelude_all_facets: QueryAllFacetsIter<'_, (), (), 3> = dt.facets();
    let _query_prelude_boundary_facets: QueryBoundaryFacetsIter<'_, (), (), 3> =
        dt.boundary_facets()?;
    let (simplex_key, simplex) =
        dt.simplices()
            .next()
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "simplex in a constructed tetrahedron",
            })?;
    let simplex_uuid =
        dt.simplex_uuid_from_key(simplex_key)
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "UUID for a live simplex key",
            })?;
    assert_eq!(dt.simplex_key_from_uuid(&simplex_uuid), Some(simplex_key));
    assert!(
        dt.simplex_uuids()
            .any(|(key, uuid)| key == simplex_key && uuid == simplex_uuid)
    );
    let vertex_key = simplex.vertices()[0];
    let vertex_uuid =
        dt.vertex_uuid_from_key(vertex_key)
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "UUID for a live vertex key",
            })?;
    assert_eq!(dt.vertex_key_from_uuid(&vertex_uuid), Some(vertex_key));
    assert!(
        dt.vertex_uuids()
            .any(|(key, uuid)| key == vertex_key && uuid == vertex_uuid)
    );
    assert_edge_view_exports(&dt, simplex.vertices()[0], simplex.vertices()[1])?;
    assert_simplex_facet_iter_exports(&dt, simplex_key)?;
    assert_facet_incidence_exports(&dt, simplex_key)?;
    assert_ridge_handle_exports(&dt, simplex_key)?;
    let boundary_facet_count = dt.boundary_facets()?.try_fold(0_usize, |count, facet| {
        facet
            .map(|_| count + 1)
            .map_err(|source| QueryError::TriangulationCorrupted {
                source: Box::new(source.into()),
            })
    })?;
    assert!(boundary_facet_count > 0);
    let hull = ConvexHull::try_from_triangulation(dt.as_triangulation())?;
    assert_eq!(hull.facets().count(), boundary_facet_count);
    let generic_ridge_link_result: Result<(), TriangulationManifoldError> =
        dt.as_triangulation().validate_ridge_links();
    generic_ridge_link_result?;
    let generic_vertex_link_result: Result<(), TriangulationManifoldError> =
        dt.as_triangulation().validate_vertex_links();
    generic_vertex_link_result?;
    let focused_validation_link_result: Result<(), FocusedValidationManifoldError> =
        dt.validate_ridge_links();
    focused_validation_link_result?;
    dt.validate_ridge_links()?;
    dt.validate_vertex_links()?;
    dt.validate()?;
    let empty_tds: Tds<(), (), 3> = Tds::empty();
    assert_tds_topology_owner(&empty_tds);
    assert_bistellar_flips(dt.as_triangulation());
    assert_pachner_prelude_exports(dt.as_triangulation(), simplex_key)?;
    assert_send_sync_unpin::<PachnerProposal<(), 3>>();
    assert_send_sync_unpin::<PachnerTopologyOwnerId>();
    assert_send_sync_unpin::<TdsTopologyOwnerId>();
    assert_misc_bench_prelude_exports();
    Ok(())
}

#[test]
fn query_preludes_cover_borrowed_adjacency_view() -> Result<(), PreludeExportTestError> {
    let vertices: Vec<Vertex<(), 3>> = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let dt = DelaunayTriangulation::builder(&vertices).build()?;

    let query_adjacency: QueryTriangulationAdjacency<'_, 3> = dt.adjacency()?;
    let generic_adjacency: GenericTriangulationAdjacency<'_, 3> =
        dt.as_triangulation().adjacency()?;
    let facade_adjacency: QueryFacadeTriangulationAdjacency<'_, 3> = dt.adjacency()?;
    let root_adjacency: RootTriangulationAdjacency<'_, 3> = dt.adjacency()?;
    let query_incidence: QueryIncidenceView<'_> = dt.incidence();
    let generic_incidence: GenericIncidenceView<'_> = dt.as_triangulation().incidence();
    let facade_incidence: QueryFacadeIncidenceView<'_> = dt.incidence();
    let root_incidence: RootIncidenceView<'_> = dt.incidence();
    let query_edges: QueryEdgeIndex<'_, 3> = dt.build_edge_index()?;
    let generic_edges: GenericEdgeIndex<'_, 3> = dt.as_triangulation().build_edge_index()?;
    let facade_edges: QueryFacadeEdgeIndex<'_, 3> = dt.build_edge_index()?;
    let root_edges: RootEdgeIndex<'_, 3> = dt.build_edge_index()?;
    let query_neighbors: QuerySimplexNeighborIndex<'_> = dt.build_simplex_neighbor_index()?;
    let generic_neighbors: GenericSimplexNeighborIndex<'_> =
        dt.as_triangulation().build_simplex_neighbor_index()?;
    let facade_neighbors: QueryFacadeSimplexNeighborIndex<'_> =
        dt.build_simplex_neighbor_index()?;
    let root_neighbors: RootSimplexNeighborIndex<'_> = dt.build_simplex_neighbor_index()?;
    let (vertex_key, _) = dt
        .vertices()
        .next()
        .ok_or(PreludeExportTestError::MissingFixture {
            context: "tetrahedron vertex",
        })?;
    let (simplex_key, _) = dt
        .simplices()
        .next()
        .ok_or(PreludeExportTestError::MissingFixture {
            context: "tetrahedron simplex",
        })?;

    assert_eq!(query_adjacency.number_of_edges(), 6);
    assert_eq!(
        generic_adjacency.number_of_edges(),
        query_adjacency.number_of_edges()
    );
    assert_eq!(
        facade_adjacency.number_of_edges(),
        query_adjacency.number_of_edges()
    );
    assert_eq!(
        root_adjacency.number_of_edges(),
        query_adjacency.number_of_edges()
    );
    assert_eq!(query_incidence.number_of_adjacent_simplices(vertex_key), 1);
    assert_eq!(
        generic_incidence.number_of_adjacent_simplices(vertex_key),
        query_incidence.number_of_adjacent_simplices(vertex_key)
    );
    assert_eq!(
        facade_incidence.number_of_adjacent_simplices(vertex_key),
        query_incidence.number_of_adjacent_simplices(vertex_key)
    );
    assert_eq!(
        root_incidence.number_of_adjacent_simplices(vertex_key),
        query_incidence.number_of_adjacent_simplices(vertex_key)
    );
    assert_eq!(query_edges.number_of_edges(), 6);
    assert_eq!(
        generic_edges.number_of_edges(),
        query_edges.number_of_edges()
    );
    assert_eq!(
        facade_edges.number_of_edges(),
        query_edges.number_of_edges()
    );
    assert_eq!(root_edges.number_of_edges(), query_edges.number_of_edges());
    assert_eq!(query_neighbors.number_of_simplex_neighbors(simplex_key), 0);
    assert_eq!(
        generic_neighbors.number_of_simplex_neighbors(simplex_key),
        query_neighbors.number_of_simplex_neighbors(simplex_key)
    );
    assert_eq!(
        facade_neighbors.number_of_simplex_neighbors(simplex_key),
        query_neighbors.number_of_simplex_neighbors(simplex_key)
    );
    assert_eq!(
        root_neighbors.number_of_simplex_neighbors(simplex_key),
        query_neighbors.number_of_simplex_neighbors(simplex_key)
    );
    Ok(())
}

#[test]
fn insertion_prelude_covers_initial_simplex_stage_errors() {
    let stage = InitialSimplexUnexpectedInsertionStage::NonManifoldTopology {
        facet_hash: 0xABCD,
        simplex_count: 3,
    };
    let error = InitialSimplexConstructionError::UnexpectedInsertionStage {
        reason: Box::new(stage),
    };

    assert_matches!(
        error,
        InitialSimplexConstructionError::UnexpectedInsertionStage { reason }
            if matches!(
                *reason,
                InitialSimplexUnexpectedInsertionStage::NonManifoldTopology {
                    facet_hash: 0xABCD,
                    simplex_count: 3,
                }
            )
    );
}

#[test]
fn geometry_prelude_names_the_periodic_kernel_policy() {
    let policy: PeriodicTiePolicy = <AdaptiveKernel<f64> as Kernel<2>>::PERIODIC_TIE_POLICY;
    assert_eq!(policy, PeriodicTiePolicy::Symbolic);
}

#[test]
fn geometry_prelude_covers_typed_error_variants() -> Result<(), PreludeExportTestError> {
    let finite = FiniteCoordinateValue::try_new(1.5)?;
    assert_relative_eq!(finite.get(), 1.5, epsilon = f64::EPSILON);
    assert_eq!(
        CoordinateConversionValue::from_f64(f64::NAN),
        CoordinateConversionValue::NonFinite(InvalidCoordinateValue::Nan)
    );
    assert_eq!(
        CoordinateConversionValue::from_usize(7),
        CoordinateConversionValue::UnsignedInteger(7)
    );
    assert_eq!(DegenerateMeasure::SurfaceArea.to_string(), "surface area");
    assert_eq!(
        DegenerateGeometry::CollinearOrCoplanarPoints.to_string(),
        "collinear or coplanar points"
    );

    let circumcenter_error = CircumcenterError::InvalidMeasure {
        reason: CircumcenterFailureReason::DegenerateSimplex {
            measure: DegenerateMeasure::Volume,
            degeneracy: DegenerateGeometry::CoplanarPoints,
        },
    };
    assert_matches!(
        circumcenter_error,
        CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::DegenerateSimplex {
                measure: DegenerateMeasure::Volume,
                degeneracy: DegenerateGeometry::CoplanarPoints,
            },
        }
    );

    let conversion_error = ValueConversionError::ConversionFailed {
        value: CoordinateConversionValue::Scalar(finite),
        from_type: "f64",
        to_type: "usize",
        reason: ValueConversionFailureReason::TargetTypeRejected,
    };
    assert_matches!(
        conversion_error,
        ValueConversionError::ConversionFailed {
            reason: ValueConversionFailureReason::TargetTypeRejected,
            ..
        }
    );

    assert_matches!(
        ArrayConversionFailureReason::LengthMismatch,
        ArrayConversionFailureReason::LengthMismatch
    );

    let simplex_pair = [1, 2].map(uuid::Uuid::from_u128);
    let quality_error = QualitySimplexVerticesError::UnexpectedTdsFailure {
        source: Box::new(TdsError::DuplicateSimplices {
            simplex_pairs: vec![simplex_pair],
            message: "same vertex set appears twice".to_string(),
        }),
    };
    assert_matches!(
        quality_error,
        QualitySimplexVerticesError::UnexpectedTdsFailure { source }
            if matches!(
                *source,
                TdsError::DuplicateSimplices { ref simplex_pairs, .. }
                    if simplex_pairs == &[simplex_pair]
            )
    );

    let surface_error = SurfaceMeasureError::FacetVertices {
        source: FacetError::SimplexNotFoundInTriangulation,
    };
    assert_matches!(
        surface_error,
        SurfaceMeasureError::FacetVertices {
            source: FacetError::SimplexNotFoundInTriangulation
        }
    );
    Ok(())
}

#[test]
fn geometry_prelude_covers_simplex_realization_validation() -> Result<(), PreludeExportTestError> {
    let first =
        LabeledSimplexRealization::try_new([0_usize, 1, 2], [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])?;
    let second = LabeledSimplexRealization::try_new(
        [0_usize, 1, 3],
        [[0.0, 0.0], [1.0, 0.0], [0.25, 0.25]],
    )?;

    assert_matches!(
        coordinate_range_for_axis(&first, 0),
        Some((min, max))
            if abs_diff_eq!(min, 0.0, epsilon = f64::EPSILON)
                && abs_diff_eq!(max, 1.0, epsilon = f64::EPSILON)
    );
    assert!(axis_aligned_bounding_boxes_overlap(&first, &second));
    assert_matches!(
        validate_simplex_intersection(&first, &second),
        Err(SimplexIntersectionFailure::IntersectionOutsideSharedFace {
            witness: SimplexIntersectionWitness {
                shared,
                first_only_witness,
                second_only_witness,
            },
            ..
        }) if shared.as_slice() == [0, 1]
            && first_only_witness.as_slice() == [2]
            && second_only_witness.as_slice() == [3]
    );
    let module_root_simplex = GeometryModuleLabeledSimplexRealization::try_new(
        [10_usize, 11, 12],
        [[2.0, 2.0], [3.0, 2.0], [2.0, 3.0]],
    )?;
    geometry_module_validate_simplex_intersection(&first, &module_root_simplex)?;

    let spanning_simplex =
        LabeledSimplexRealization::try_new([4_usize, 5, 6], [[0.0, 0.0], [1.0, 0.0], [0.0, 0.25]])?;
    // Geometry's facade and both workflow preludes expose the same domain proof.
    let domain: ToroidalDomain<2> = GeometryModuleToroidalDomain::try_new([1.0, 2.0])?;
    let domain: delaunay::prelude::geometry::ToroidalDomain<2> = domain;
    let span = periodic_simplex_span(&spanning_simplex, &domain).ok_or(
        PreludeExportTestError::MissingFixture {
            context: "periodic span for a domain-crossing simplex",
        },
    )?;
    assert_eq!(span.axis(), 0);
    assert!(abs_diff_eq!(span.span(), 1.0, epsilon = f64::EPSILON));
    assert!(abs_diff_eq!(span.period(), 1.0, epsilon = f64::EPSILON));

    let duplicate = LabeledSimplexRealization::<_, 2>::try_new(
        [7_usize, 7, 8],
        [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]],
    );
    assert_matches!(
        duplicate,
        Err(LabeledSimplexRealizationError::DuplicateLabel {
            first_index: 0,
            duplicate_index: 1
        })
    );
    let invalid_domain: Result<
        delaunay::prelude::geometry::ToroidalDomain<2>,
        delaunay::prelude::geometry::ToroidalDomainError,
    > = GeometryModuleToroidalDomain::try_new([0.0, 1.0]);
    assert_matches!(
        invalid_domain,
        Err(GeometryModuleToroidalDomainError::InvalidPeriod {
            axis: 0,
            period: 0.0
        })
    );

    let _labels: SimplexRealizationBuffer<usize> = [0, 1].into_iter().collect();
    assert_send_sync_unpin::<PeriodicSimplexSpan>();
    assert_send_sync_unpin::<LabeledSimplexRealizationError>();
    assert_send_sync_unpin::<SimplexIntersectionFailure<usize>>();
    assert_error::<SimplexIntersectionFailure<usize>>();
    Ok(())
}

#[test]
fn generator_prelude_covers_validated_coordinate_ranges() -> Result<(), PreludeExportTestError> {
    let generated_range = CoordinateRange::try_new(0.0_f64, 1.0)?;
    let range_points: Vec<Point<2>> =
        generate_random_points_in_range_seeded(3, generated_range, 42)?;
    let grid_points: Vec<Point<2>> = generate_grid_points(NonZeroUsize::MIN, 1.0, [0.0, 0.0])?;
    let Some(three) = NonZeroUsize::new(3) else {
        return Ok(());
    };
    let point_count = RandomPointCount::<2>::try_new(three)?;
    assert_eq!(point_count.get(), 3);
    let builder = RandomTriangulationBuilder::<2>::try_new(three, (-1.0_f64, 1.0))?
        .seed(7)
        .insertion_order(InsertionOrderStrategy::Input);
    let _ = builder;
    let invalid_builder =
        RandomTriangulationBuilder::<2>::try_new(NonZeroUsize::MIN, (-1.0_f64, 1.0));
    assert_matches!(
        invalid_builder.err(),
        Some(RandomTriangulationBuilderError::PointCount { .. })
    );

    let root_range = RootCoordinateRange::try_new(-1.0_f64, 1.0)?;
    assert_relative_eq!(root_range.bounds().0, -1.0, epsilon = f64::EPSILON);
    assert_relative_eq!(root_range.bounds().1, 1.0, epsilon = f64::EPSILON);
    let geometry_range = GeometryCoordinateRange::try_new(-2.0_f64, -1.0)?;
    assert_relative_eq!(geometry_range.bounds().0, -2.0, epsilon = f64::EPSILON);
    assert_relative_eq!(geometry_range.bounds().1, -1.0, epsilon = f64::EPSILON);
    assert_eq!(range_points.len(), 3);
    assert_eq!(grid_points.len(), 1);
    assert_matches!(
        InvalidPositiveScalar::NonPositive { value: 0.0_f64 },
        InvalidPositiveScalar::NonPositive { value: 0.0 }
    );
    Ok(())
}

fn explicit_validation_error(
    error: DelaunayTriangulationConstructionError,
) -> Result<TdsError, PreludeExportTestError> {
    let DelaunayTriangulationConstructionError::ExplicitConstruction {
        source: ExplicitConstructionError::TdsAssembly { source },
    } = error
    else {
        return Err(error.into());
    };
    match *source {
        TdsConstructionError::ValidationError { source } => Ok(source),
        other => Err(other.into()),
    }
}

#[test]
fn construction_prelude_covers_explicit_tds_preflight_errors() -> Result<(), PreludeExportTestError>
{
    let duplicate_vertices = vec![
        vertex!([0.0_f64, 0.0])?,
        vertex!([1.0, 0.0])?,
        vertex!([0.0, 1.0])?,
    ];
    let duplicate_simplices = vec![vec![0, 1, 2], vec![0, 2, 1]];
    let duplicate_error = DelaunayTriangulationBuilder::try_from_vertices_and_simplices(
        &duplicate_vertices,
        &duplicate_simplices,
    )?
    .build()
    .expect_err("duplicate explicit topology should fail TDS assembly");
    let explicit_duplicate = explicit_validation_error(duplicate_error)?;
    assert_matches!(
        explicit_duplicate,
        TdsError::DuplicateExplicitSimplices {
            existing_simplex_index: 0,
            duplicate_simplex_index: 1,
            vertex_indices,
            ..
        } if vertex_indices == [0, 1, 2]
    );

    let overshared_vertices = vec![
        vertex!([0.0_f64, 0.0])?,
        vertex!([1.0, 0.0])?,
        vertex!([0.0, 1.0])?,
        vertex!([1.0, 1.0])?,
        vertex!([0.5, -1.0])?,
    ];
    let overshared_simplices = vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 1, 4]];
    let overshared_error = DelaunayTriangulationBuilder::try_from_vertices_and_simplices(
        &overshared_vertices,
        &overshared_simplices,
    )?
    .build()
    .expect_err("overshared explicit topology should fail TDS assembly");
    let explicit_facet_sharing = explicit_validation_error(overshared_error)?;
    assert_matches!(
        explicit_facet_sharing,
        TdsError::ExplicitFacetSharingViolation {
            facet_vertex_indices,
            attempted_incident_count: 3,
            candidate_simplex_index: 2,
            ..
        } if facet_vertex_indices == [0, 1]
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "test covers named-field construction and matching across the full explicit-error wrapper chain"
)]
fn construction_prelude_covers_typed_explicit_error_wrappers() {
    let explicit_construction = ExplicitConstructionError::StructuralValidation {
        source: Box::new(TdsError::FacetSharingViolation {
            facet_key: 42,
            existing_incident_count: 2,
            attempted_incident_count: 3,
            max_incident_count: 2,
            candidate_simplex_uuid: Uuid::default(),
            candidate_facet_index: 0,
        }),
    };
    assert_matches!(
        explicit_construction,
        ExplicitConstructionError::StructuralValidation {
            source
        } if matches!(
            source.as_ref(),
            TdsError::FacetSharingViolation {
                attempted_incident_count: 3,
                ..
            }
        )
    );

    let simplex_creation = ExplicitConstructionError::SimplexCreation {
        simplex_index: 3,
        source: SimplexValidationError::DuplicateVertices,
    };
    assert_matches!(
        simplex_creation,
        ExplicitConstructionError::SimplexCreation {
            simplex_index: 3,
            source: SimplexValidationError::DuplicateVertices,
        }
    );

    let explicit_insertion = ExplicitConstructionError::OrientationNormalization {
        source: Box::new(InsertionError::TopologyValidation {
            source: TdsError::InconsistentDataStructure {
                message: "topology validation failed".to_string(),
            },
        }),
    };
    assert_matches!(
        explicit_insertion,
        ExplicitConstructionError::OrientationNormalization { source }
            if matches!(
                source.as_ref(),
                InsertionError::TopologyValidation { source: TdsError::InconsistentDataStructure { .. } }
            )
    );

    let explicit_invariant = ExplicitConstructionError::TopologyValidation {
        source: Box::new(InvariantError::Tds {
            source: TdsError::FacetSharingViolation {
                facet_key: 42,
                existing_incident_count: 2,
                attempted_incident_count: 3,
                max_incident_count: 2,
                candidate_simplex_uuid: Uuid::default(),
                candidate_facet_index: 0,
            },
        }),
    };
    assert_matches!(
        explicit_invariant,
        ExplicitConstructionError::TopologyValidation { source }
            if matches!(source.as_ref(), InvariantError::Tds { source: TdsError::FacetSharingViolation { .. } })
    );

    let explicit_realization = ExplicitConstructionError::RealizationValidation {
        source: Box::new(ConstructionTriangulationRealizationValidationError::Tds {
            source: Box::new(TdsError::InconsistentDataStructure {
                message: "realization validation failed".to_string(),
            }),
        }),
    };
    assert_matches!(
        explicit_realization,
        ExplicitConstructionError::RealizationValidation { source }
            if matches!(
                source.as_ref(),
                ConstructionTriangulationRealizationValidationError::Tds { source: tds }
                    if matches!(tds.as_ref(), TdsError::InconsistentDataStructure { .. })
            )
    );

    let explicit_tds_construction = ExplicitConstructionError::TdsAssembly {
        source: Box::new(TdsConstructionError::ValidationError {
            source: TdsError::FacetSharingViolation {
                facet_key: 42,
                existing_incident_count: 2,
                attempted_incident_count: 3,
                max_incident_count: 2,
                candidate_simplex_uuid: Uuid::default(),
                candidate_facet_index: 0,
            },
        }),
    };
    assert_matches!(
        explicit_tds_construction,
        ExplicitConstructionError::TdsAssembly { source }
            if matches!(
                source.as_ref(),
                TdsConstructionError::ValidationError { source: TdsError::FacetSharingViolation { .. } }
            )
    );
}

#[test]
fn validation_prelude_covers_configuration_and_report_types() {
    let focused_error =
        FocusedValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
            topology_guarantee: FocusedValidationTopologyGuarantee::PLManifold,
            validation_policy: FocusedValidationPolicy::Never,
        };
    let root_error: RootValidationConfigurationError = focused_error;
    assert_matches!(
        root_error,
        RootValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
            topology_guarantee: FocusedValidationTopologyGuarantee::PLManifold,
            validation_policy: FocusedValidationPolicy::Never,
        }
    );

    let triangulation_error =
        TriangulationValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
            topology_guarantee: TriangulationTopologyGuarantee::PLManifold,
            validation_policy: TriangulationValidationPolicy::Never,
        };
    assert_matches!(
        triangulation_error,
        TriangulationValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
            topology_guarantee: TriangulationTopologyGuarantee::PLManifold,
            validation_policy: TriangulationValidationPolicy::Never,
        }
    );

    let error: RootInvariantError = InvariantError::Tds {
        source: TdsError::InconsistentDataStructure {
            message: "bad neighbors".to_string(),
        },
    };
    let kind: RootInvariantKind = FocusedInvariantKind::NeighborConsistency;
    let violation: RootInvariantViolation = FocusedInvariantViolation { kind, error };
    let focused_report = FocusedValidationReport {
        violations: vec![violation],
    };
    let root_report: RootTriangulationValidationReport = focused_report;
    assert_eq!(
        root_report.violations[0].kind,
        RootInvariantKind::NeighborConsistency
    );
    assert_matches!(
        &root_report.violations[0].error,
        RootInvariantError::Tds {
            source: TdsError::InconsistentDataStructure { message },
        } if message == "bad neighbors"
    );

    assert_eq!(
        FocusedSphericalValidationLayer::Realization.to_string(),
        "Level 4 Spherical Realization"
    );
    let _spherical_validation_error_size = size_of::<FocusedSphericalDelaunayValidationError>();
}

#[test]
fn validation_prelude_covers_delaunay_property_diagnostics() -> Result<(), PreludeExportTestError> {
    let tds: Tds<(), (), 2> = Tds::empty();

    let violations = focused_find_delaunay_violations(&tds, &GlobalTopology::Euclidean, None)?;
    assert!(violations.is_empty());

    let report = focused_delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None)?;
    let focused_report: FocusedDelaunayViolationReport = report;
    let _focused_detail: Option<FocusedDelaunayViolationDetail> = None;
    assert!(focused_report.is_valid());

    let simplex_key = SimplexKey::from(KeyData::from_ffi(11));
    let focused_error = FocusedDelaunayValidationError::DelaunayViolation {
        simplex_key,
        simplex_vertices: Box::default(),
        offending_vertex: None,
        neighbor_simplices: Box::default(),
    };
    assert_matches!(
        focused_error,
        FocusedDelaunayValidationError::DelaunayViolation {
            simplex_key: key,
            offending_vertex: None,
            ..
        } if key == simplex_key
    );

    let root_report = root_delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None)?;
    let root_typed_report: RootDelaunayViolationReport = root_report;
    let _root_typed_detail: Option<RootDelaunayViolationDetail> = None;
    assert!(root_typed_report.is_valid());

    Ok(())
}

/// Exercises both scoped import paths against the same owner-bound query results.
fn assert_borrowed_query_prelude_exports<const D: usize>() -> Result<(), PreludeExportTestError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let vertices = simplex_prelude_vertices::<D>(0.0, 1.0)?;
    let triangulation = DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?;
    let (start, stored_simplex) =
        triangulation
            .simplices()
            .next()
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "initial simplex for borrowed query prelude coverage",
            })?;
    let point = Point::try_new([0.1; D])?;
    let region: QueryConflictRegion<'_, _, (), (), D> =
        triangulation.find_conflict_region(&point, start)?;
    let region: TriangulationConflictRegion<'_, _, (), (), D> = region;
    assert_eq!(region.len(), 1);

    let simplex: QueryConflictSimplexView<'_, (), D> =
        region
            .simplices()
            .next()
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "conflict simplex for borrowed query prelude coverage",
            })?;
    let simplex: TriangulationConflictSimplexView<'_, (), D> = simplex;
    assert_eq!(simplex.key(), start);
    assert!(ptr::eq(simplex.simplex(), stored_simplex));

    let boundary: QueryCavityBoundary<'_, (), (), D> = region.boundary()?;
    let boundary: TriangulationCavityBoundary<'_, (), (), D> = boundary;
    assert_eq!(boundary.len(), D + 1);
    assert_eq!(boundary.facets().count(), D + 1);
    Ok(())
}

#[test]
fn query_preludes_cover_borrowed_conflict_views() -> Result<(), PreludeExportTestError> {
    assert_borrowed_query_prelude_exports::<2>()?;
    assert_borrowed_query_prelude_exports::<3>()?;
    assert_borrowed_query_prelude_exports::<4>()?;
    assert_borrowed_query_prelude_exports::<5>()?;
    Ok(())
}

fn simplex_prelude_vertices<const D: usize>(
    origin: f64,
    scale: f64,
) -> Result<Vec<Vertex<(), D>>, PreludeExportTestError> {
    let mut vertices = Vec::with_capacity(D + 1);
    vertices.push(vertex!([origin; D])?);

    for axis in 0..D {
        let mut coords = [origin; D];
        coords[axis] = origin + scale;
        vertices.push(vertex!(coords)?);
    }

    Ok(vertices)
}

fn ridge_star_prelude_vertices<const D: usize>()
-> Result<Vec<Vertex<(), D>>, PreludeExportTestError> {
    let mut vertices = Vec::with_capacity(D + 2);
    vertices.push(vertex!([-1.0; D])?);

    for axis in 0..D {
        let mut coords = [-1.0; D];
        coords[axis] = 1.0;
        vertices.push(vertex!(coords)?);
    }

    let mut outer = [1.0; D];
    outer[0] = 1.125;
    vertices.push(vertex!(outer)?);

    Ok(vertices)
}

fn degenerate_prelude_vertices<const D: usize>()
-> Result<Vec<Vertex<(), D>>, PreludeExportTestError> {
    let mut vertices = Vec::with_capacity(D + 1);
    let mut coordinate = 0.0;
    for _ in 0..=D {
        let mut coords = [0.0; D];
        coords[0] = coordinate;
        vertices.push(vertex!(coords)?);
        coordinate += 1.0;
    }
    Ok(vertices)
}

fn assert_ridge_query_type_exports<const D: usize>() {
    let _query_candidate_size = size_of::<QueryRidgeCandidate<D>>();
    let _query_facade_candidate_size = size_of::<QueryFacadeRidgeCandidate<D>>();
    let _root_candidate_size = size_of::<RootRidgeCandidate<D>>();
    let _triangulation_candidate_size = size_of::<TriangulationRidgeCandidate<D>>();
    let _query_query_size = size_of::<QueryRidgeQuery<'static, (), (), D>>();
    let _query_facade_query_size = size_of::<QueryFacadeRidgeQuery<'static, (), (), D>>();
    let _root_query_size = size_of::<RootRidgeQuery<'static, (), (), D>>();
    let _triangulation_query_size = size_of::<TriangulationRidgeQuery<'static, (), (), D>>();
    let _query_view_size = size_of::<QueryRidgeView<'static, (), (), D>>();
    let _query_facade_view_size = size_of::<QueryFacadeRidgeView<'static, (), (), D>>();
    let _root_view_size = size_of::<RootRidgeView<'static, (), (), D>>();
    let _triangulation_view_size = size_of::<TriangulationRidgeView<'static, (), (), D>>();
    let _query_link_size = size_of::<QueryRidgeLinkView<'static, (), (), D>>();
    let _query_facade_link_size = size_of::<QueryFacadeRidgeLinkView<'static, (), (), D>>();
    let _root_link_size = size_of::<RootRidgeLinkView<'static, (), (), D>>();
    let _triangulation_link_size = size_of::<TriangulationRidgeLinkView<'static, (), (), D>>();
    assert_send_sync_unpin::<QueryRidgeCandidateError>();
    assert_send_sync_unpin::<QueryFacadeRidgeCandidateError>();
    assert_send_sync_unpin::<RootRidgeCandidateError>();
    assert_send_sync_unpin::<TriangulationRidgeCandidateError>();
}

fn assert_single_simplex_ridge_star<const D: usize>(
    vertices: &[Vertex<(), D>],
) -> Result<(), PreludeExportTestError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    assert_ridge_query_type_exports::<D>();
    let dt = DelaunayTriangulation::builder(vertices).build()?;
    let ridge: QueryRidgeCandidate<D> =
        RidgeCandidate::<D>::try_from_vertices(dt.vertices().map(|(key, _)| key).take(D - 1))?;
    let ridge_query: RidgeQuery<'_, (), (), D> = dt.ridge_query(&ridge)?;
    let query_ridge_query: QueryRidgeQuery<'_, (), (), D> = dt.ridge_query(&ridge)?;
    let query_facade_ridge_query: QueryFacadeRidgeQuery<'_, (), (), D> = dt.ridge_query(&ridge)?;
    let root_ridge_query: RootRidgeQuery<'_, (), (), D> = dt.ridge_query(&ridge)?;
    let triangulation_ridge_query: TriangulationRidgeQuery<'_, (), (), D> =
        dt.as_triangulation().ridge_query(&ridge)?;
    let query_star = ridge_query.incident_simplices();
    let star = query_star;
    let ridge_view: RidgeView<'_, (), (), D> = dt.ridge_view(&ridge)?;
    let query_ridge_view: QueryRidgeView<'_, (), (), D> = dt.ridge_view(&ridge)?;
    let query_facade_ridge_view: QueryFacadeRidgeView<'_, (), (), D> = dt.ridge_view(&ridge)?;
    let root_ridge_view: RootRidgeView<'_, (), (), D> = dt.ridge_view(&ridge)?;
    let triangulation_ridge_view: TriangulationRidgeView<'_, (), (), D> =
        dt.as_triangulation().ridge_view(&ridge)?;
    let view_star = ridge_view.incident_simplices();
    let ridge_vertices = ridge_view.vertices();
    let ridge_links = ridge_view.links()?;
    let ridge_link: &RidgeLinkView<'_, (), (), D> =
        ridge_links
            .first()
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "link for a simplex ridge",
            })?;
    let query_ridge_link: &QueryRidgeLinkView<'_, (), (), D> = ridge_link;
    let query_facade_ridge_link: &QueryFacadeRidgeLinkView<'_, (), (), D> = ridge_link;
    let root_ridge_link: &RootRidgeLinkView<'_, (), (), D> = ridge_link;
    let triangulation_ridge_link: &TriangulationRidgeLinkView<'_, (), (), D> = ridge_link;
    let link_edges = ridge_link.edges();
    let link_edge: &LiftedLinkEdge =
        link_edges
            .first()
            .ok_or(PreludeExportTestError::MissingFixture {
                context: "edge for a single-simplex ridge link",
            })?;
    let (first_endpoint, _second_endpoint): (&LiftedVertexId, &LiftedVertexId) =
        link_edge.endpoints();

    assert_eq!(star.len(), 1);
    assert_eq!(query_star.len(), star.len());
    assert_eq!(query_ridge_query.incident_simplices().len(), star.len());
    assert_eq!(
        query_facade_ridge_query.incident_simplices().len(),
        star.len()
    );
    assert_eq!(root_ridge_query.incident_simplices().len(), star.len());
    assert_eq!(
        triangulation_ridge_query.incident_simplices().len(),
        star.len()
    );
    assert_eq!(view_star.len(), star.len());
    assert_eq!(query_ridge_view.incident_simplices().len(), star.len());
    assert_eq!(
        query_facade_ridge_view.incident_simplices().len(),
        star.len()
    );
    assert_eq!(root_ridge_view.incident_simplices().len(), star.len());
    assert_eq!(
        triangulation_ridge_view.incident_simplices().len(),
        star.len()
    );
    assert_eq!(ridge_vertices.len(), D - 1);
    assert_eq!(ridge_links.len(), 1);
    assert_eq!(ridge_link.incident_simplices().len(), star.len());
    assert_eq!(query_ridge_link.incident_simplices().len(), star.len());
    assert_eq!(
        query_facade_ridge_link.incident_simplices().len(),
        star.len()
    );
    assert_eq!(root_ridge_link.incident_simplices().len(), star.len());
    assert_eq!(
        triangulation_ridge_link.incident_simplices().len(),
        star.len()
    );
    assert_eq!(first_endpoint.vertex_key(), link_edge.vertex_keys().0);
    assert_eq!(link_edges.len(), star.len());
    Ok(())
}

fn assert_multi_simplex_ridge_star<const D: usize>() -> Result<(), PreludeExportTestError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let vertices = ridge_star_prelude_vertices::<D>()?;
    let dt = DelaunayTriangulation::builder(&vertices).build()?;
    let (_, simplex) = dt
        .simplices()
        .next()
        .ok_or(PreludeExportTestError::MissingFixture {
            context: "simplex in a multi-simplex ridge-star fixture",
        })?;
    let ridge =
        RidgeCandidate::<D>::try_from_vertices(simplex.vertices().iter().copied().take(D - 1))?;
    let ridge_query = dt.ridge_query(&ridge)?;
    let star = ridge_query.incident_simplices();

    assert_ne!(star, []);
    Ok(())
}

fn assert_ridge_candidate_reject_adversarial_keys<const D: usize>(keys: &[VertexKey]) {
    assert_matches!(
        RidgeCandidate::<D>::try_from_vertices(keys.iter().take(D.saturating_sub(2)).copied()),
        Err(RidgeCandidateError::WrongArity {
            expected,
            actual,
            ..
        }) if expected == D - 1 && actual == D.saturating_sub(2)
    );

    if D >= 3 {
        assert_matches!(
            RidgeCandidate::<D>::try_from_vertices(iter::repeat_n(keys[0], D - 1)),
            Err(RidgeCandidateError::DuplicateVertex { vertex_key }) if vertex_key == keys[0]
        );
    }
}

fn assert_topology_prelude_dimension<const D: usize>() -> Result<(), PreludeExportTestError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let simplex_vertices = simplex_prelude_vertices::<D>(0.0, 1.0)?;
    assert_single_simplex_ridge_star(&simplex_vertices)?;

    let near_boundary_vertices = simplex_prelude_vertices::<D>(f64::EPSILON, 1.0)?;
    assert_single_simplex_ridge_star(&near_boundary_vertices)?;

    let dt = DelaunayTriangulation::builder(&simplex_vertices).build()?;
    let keys = dt.vertices().map(|(key, _)| key).collect::<Vec<_>>();
    assert_ridge_candidate_reject_adversarial_keys::<D>(&keys);

    assert_multi_simplex_ridge_star::<D>()?;
    assert_matches!(
        DelaunayTriangulation::builder(&degenerate_prelude_vertices::<D>()?).build(),
        Err(DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::GeometricDegeneracy { .. }
        })
    );
    Ok(())
}

#[test]
fn topology_validation_prelude_covers_ridge_star_api() -> Result<(), PreludeExportTestError> {
    assert_topology_prelude_dimension::<2>()?;
    assert_topology_prelude_dimension::<3>()?;
    assert_topology_prelude_dimension::<4>()?;
    assert_topology_prelude_dimension::<5>()?;
    Ok(())
}

#[test]
fn topology_spaces_prelude_covers_toroidal_domain_api() -> Result<(), PreludeExportTestError> {
    let domain = ToroidalDomain::<3>::try_new([1.0, 2.0, 3.0])?;
    assert_relative_eq!(domain.periods()[0], 1.0);
    assert_relative_eq!(domain.periods()[1], 2.0);
    assert_relative_eq!(domain.periods()[2], 3.0);
    assert_eq!(domain.period(1), Some(2.0));

    let construction_domain = ConstructionToroidalDomain::<3>::try_new([1.0, 2.0, 3.0])?;
    assert_relative_eq!(construction_domain.periods()[2], 3.0);

    let validation_topology = TopologyValidationGlobalTopology::<3>::default();
    assert!(validation_topology.is_euclidean());

    let topology = GlobalTopology::try_toroidal(
        [1.0, 2.0, 3.0],
        ToroidalConstructionMode::PeriodicImagePoint,
    )?;
    assert!(topology.is_toroidal());

    let root_domain = RootToroidalDomain::<3>::try_new([1.0, 2.0, 3.0])?;
    assert_relative_eq!(
        root_domain.periods().as_slice(),
        domain.periods().as_slice()
    );
    let root_topology = RootGlobalTopology::try_toroidal(
        [1.0, 2.0, 3.0],
        RootToroidalConstructionMode::PeriodicImagePoint,
    )?;
    assert_eq!(root_topology.kind(), RootTopologyKind::Toroidal);
    let root_topology_error: Option<RootTopologyError> = None;
    let root_topology_model_error: Option<RootGlobalTopologyModelError> = None;
    assert!(root_topology_error.is_none());
    assert!(root_topology_model_error.is_none());
    assert_send_sync_unpin::<ToroidalDomainError>();
    assert_send_sync_unpin::<RootToroidalDomainError>();
    Ok(())
}

#[test]
fn topology_spaces_prelude_covers_spherical_backend_api() -> Result<(), PreludeExportTestError> {
    let zero_norm = GlobalTopologyModelError::ZeroSphericalPointNorm;
    assert!(zero_norm.to_string().contains("unit sphere"));
    let metric = SphericalMetric::<2>::unit();
    let x = SphericalPoint::<2>::try_new([1.0, 0.0, 0.0])?;
    let y = SphericalPoint::<2>::try_new([0.0, 1.0, 0.0])?;
    assert_relative_eq!(metric.try_distance(&x, &y)?, FRAC_PI_2, epsilon = 1.0e-12);
    assert_matches!(
        SphericalMetric::<2>::try_new(0.0),
        Err(SphericalPointError::InvalidRadius { radius }) if radius == 0.0
    );
    assert_send_sync_unpin::<SphericalMetric<3>>();
    assert_send_sync_unpin::<SphericalPoint<3>>();
    Ok(())
}

#[test]
fn triangulation_error_paths_share_the_same_diagnostics() {
    let kind: RootValidationKind = TriangulationValidationErrorKind::Disconnected;
    assert_eq!(
        kind,
        prelude::validation::TriangulationValidationErrorKind::Disconnected
    );

    let source: RootRemovalError = VertexRemovalError::from(TdsError::InconsistentDataStructure {
        message: "rejected removal".to_owned(),
    });
    let error = TriangulationEditError::Deletion { source };
    assert_matches!(
        error,
        TriangulationEditError::Deletion {
            source: VertexRemovalError::Invariant { .. }
        }
    );
}

#[test]
fn triangulation_prelude_covers_generic_layer() -> Result<(), PreludeExportTestError> {
    let _recoverable_failure: Option<GenericTriangulationBuildFailure<(), (), 2>> = None;
    let vertices = [
        triangulation_vertex![0.0, 0.0]?,
        triangulation_vertex![1.0, 0.0]?,
        triangulation_vertex![0.0, 1.0]?,
    ];
    let initial: Tds<(), (), 2> = build_initial_simplex(&vertices)?;
    assert_eq!(initial.number_of_simplices(), 1);

    let mut tds_draft: TdsDraft<(), (), 2> = TdsDraft::new();
    let mut vertex_keys = Vec::with_capacity(vertices.len());
    for vertex in &vertices {
        vertex_keys.push(tds_draft.insert_vertex(*vertex)?);
    }
    tds_draft.insert_simplex(vertex_keys)?;
    let tds = tds_draft.finish()?;
    assert_eq!(tds.number_of_vertices(), 3);
    assert_eq!(tds.number_of_simplices(), 1);

    let tri: GenericTriangulation<TriangulationFastKernel<f64>, (), (), 2> =
        GenericTriangulationBuilder::new(tds, TriangulationFastKernel::new())
            .topology_guarantee(TriangulationTopologyGuarantee::Pseudomanifold)
            .validation_policy(TriangulationValidationPolicy::Never)
            .build()?;
    tri.validate()?;
    let _triangulation_all_facets: TriangulationAllFacetsIter<'_, (), (), 2> = tri.facets();
    let _triangulation_boundary_facets: TriangulationBoundaryFacetsIter<'_, (), (), 2> =
        tri.boundary_facets()?;

    let simplex_keys: Vec<_> = tri.simplices().map(|(key, _)| key).collect();
    assert!(!tri.has_local_facet_issues(&simplex_keys)?);
    let boundary_facet_count = tri
        .boundary_facets()?
        .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))?;
    assert_eq!(boundary_facet_count, 3);

    assert_send_sync_unpin::<TriangulationInsertionError>();
    assert_send_sync_unpin::<TriangulationQueryError>();
    assert_send_sync_unpin::<TriangulationTdsError>();
    let generic_spatial_failure = GenericTriangulationConstructionError::SpatialIndexConstruction {
        reason: GenericSpatialIndexConstructionFailure::NonFiniteCellSize {
            value: ConstructionInvalidCoordinateValue::Nan,
        },
    };
    assert_matches!(
        generic_spatial_failure,
        GenericTriangulationConstructionError::SpatialIndexConstruction {
            reason: GenericSpatialIndexConstructionFailure::NonFiniteCellSize {
                value: ConstructionInvalidCoordinateValue::Nan,
            },
        }
    );
    Ok(())
}

#[test]
fn vertices_from_points_preserves_validated_points() -> Result<(), PreludeExportTestError> {
    let point = Point::try_new([f64::from_bits(1), -0.0])?;
    let points = [point, Point::try_new([f64::MAX, -1.0])?, point];
    let root_prelude_vertices = prelude_vertices_from_points(&points);
    let construction_prelude_vertices = construction_vertices_from_points(&points);
    let mut ids = HashSet::new();
    for vertices in [root_prelude_vertices, construction_prelude_vertices] {
        assert_eq!(vertices.len(), points.len());
        for (vertex, expected) in vertices.iter().zip(points) {
            assert_eq!(
                vertex.point().coords().map(f64::to_bits),
                expected.coords().map(f64::to_bits)
            );
            assert!(ids.insert(vertex.uuid()));
            assert!(vertex.data().is_none());
            assert!(vertex.incident_simplex().is_none());
        }
    }
    assert_eq!(root_vertices_from_points::<2>(&[]), []);
    Ok(())
}

#[test]
fn construction_prelude_covers_random_point_generation_failure_variant() {
    let width_overflow = GeneratorRandomPointGenerationError::CoordinateRangeWidthOverflow {
        min: -f64::MAX,
        max: f64::MAX,
    };
    assert_matches!(
        width_overflow,
        GeneratorRandomPointGenerationError::CoordinateRangeWidthOverflow { min, max }
            if min.to_bits() == (-f64::MAX).to_bits() && max.to_bits() == f64::MAX.to_bits()
    );

    assert_matches!(
        DelaunayConstructionFailure::RandomPointGeneration {
            source: RandomPointGenerationError::InvalidCoordinateRange {
                source: ConstructionCoordinateRangeError::NonIncreasing {
                    ordering: ConstructionCoordinateRangeOrdering::Decreasing,
                    min: 1.0,
                    max: 0.0,
                },
            },
        },
        DelaunayConstructionFailure::RandomPointGeneration { .. }
    );

    assert_matches!(
        DelaunayConstructionFailure::RandomPointGeneration {
            source: RandomPointGenerationError::InvalidBallRadius {
                reason: ConstructionInvalidPositiveScalar::NonFinite {
                    value: ConstructionInvalidCoordinateValue::Nan,
                },
            },
        },
        DelaunayConstructionFailure::RandomPointGeneration { .. }
    );

    let spatial_failure = DelaunayConstructionFailure::SpatialIndexConstruction {
        reason: ConstructionSpatialIndexConstructionFailure::NonPositiveCellSize {
            value: CoordinateConversionValue::from_f64(0.0),
        },
    };
    assert_matches!(
        spatial_failure,
        DelaunayConstructionFailure::SpatialIndexConstruction {
            reason: ConstructionSpatialIndexConstructionFailure::NonPositiveCellSize { value },
        } if value == CoordinateConversionValue::from_f64(0.0)
    );

    assert_matches!(
        DelaunayConstructionFailure::FinalDelaunayValidation {
            context: FinalDelaunayValidationContext::ConstructionFinalize,
            source: ConstructionDelaunayTriangulationValidationError::VerificationFailed {
                source: ConstructionDelaunayVerificationError::from(
                    DelaunayRepairError::PostconditionFailed {
                        reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected {
                            simplex_count: 1,
                        }),
                    },
                )
                .into(),
            },
        },
        DelaunayConstructionFailure::FinalDelaunayValidation {
            context: FinalDelaunayValidationContext::ConstructionFinalize,
            source: ConstructionDelaunayTriangulationValidationError::VerificationFailed {
                source,
            },
        } if source.to_string().contains("disconnected the triangulation")
    );

    let validation_error = ConstructionDelaunayTriangulationValidationError::VerificationFailed {
        source: ConstructionDelaunayVerificationError::from(
            DelaunayRepairError::PostconditionFailed {
                reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected {
                    simplex_count: 1,
                }),
            },
        )
        .into(),
    };
    assert_matches!(
        validation_error,
        ConstructionDelaunayTriangulationValidationError::VerificationFailed { source }
            if source.to_string().contains("disconnected the triangulation")
    );
}

#[test]
fn diagnostic_preludes_cover_repair_apis() -> Result<(), PreludeExportTestError> {
    let vertices: Vec<Vertex<(), 3>> = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let dt = DelaunayizeDelaunayTriangulationBuilder::new(&vertices).build()?;

    let repair_stats = DelaunayRepairStats::default();
    assert_eq!(repair_stats.flips_performed, 0);
    assert_eq!(
        DelaunayRepairPolicy::default(),
        DelaunayRepairPolicy::EveryInsertion
    );
    assert!(!DelaunayCheckPolicy::default().should_check(1));
    assert_eq!(RepairQueueOrder::Fifo, RepairQueueOrder::Fifo);
    let diagnostics = DelaunayRepairDiagnostics {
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
    };
    assert!(diagnostics.to_string().contains("checked"));
    assert_matches!(
        DelaunayRepairError::from(FlipError::DegenerateSimplex),
        DelaunayRepairError::Flip { .. }
    );
    assert_eq!(
        FlipFailureKind::from(&FlipError::DegenerateSimplex),
        FlipFailureKind::DegenerateSimplex
    );
    let dangling_vertex_incidence = FlipError::DanglingVertexIncidence {
        vertex_key: VertexKey::from(KeyData::from_ffi(1)),
        simplex_key: SimplexKey::from(KeyData::from_ffi(2)),
    };
    assert_eq!(
        RootFlipFailureKind::from(&dangling_vertex_incidence),
        RootFlipFailureKind::DanglingVertexIncidence
    );
    assert_eq!(
        DirectFlipFailureKind::from(&dangling_vertex_incidence),
        DirectFlipFailureKind::DanglingVertexIncidence
    );
    let orientation_reason = DelaunayRepairOrientationCanonicalizationFailure::AfterFlipRepair {
        source: Box::new(InsertionError::DuplicateCoordinates {
            coordinates: CoordinateValues::from([0.0, 0.0, 0.0]),
        }),
    };
    assert!(orientation_reason.to_string().contains("after flip repair"));
    let orientation_kind = DelaunayRepairOrientationCanonicalizationFailureKind::AfterFlipRepair {
        source_kind: FocusedInsertionErrorKind::DuplicateCoordinates,
    };
    assert_matches!(
        orientation_kind,
        DelaunayRepairOrientationCanonicalizationFailureKind::AfterFlipRepair { .. }
    );
    let heuristic_vertex: Option<DelaunayRepairHeuristicVertexContext> = None;
    assert!(heuristic_vertex.is_none());
    let heuristic_reason =
        DelaunayRepairHeuristicRebuildFailure::RecursionDepthExceeded { max_depth: 1 };
    assert!(
        heuristic_reason
            .to_string()
            .contains("recursion depth exceeded")
    );
    let heuristic_kind = DelaunayRepairHeuristicRebuildFailureKind::RecursionDepthExceeded;
    assert_eq!(
        heuristic_kind,
        DelaunayRepairHeuristicRebuildFailureKind::RecursionDepthExceeded
    );
    assert_send_sync_unpin::<FlipEdgeAdjacencyError>();
    assert_send_sync_unpin::<FlipTriangleAdjacencyError>();
    assert_send_sync_unpin::<FlipVertexAdjacencyError>();
    let validation_error = DelaunayTriangulationValidationError::RepairOperationFailed {
        operation: DelaunayRepairOperation::VertexRemoval,
        source: Box::new(DelaunayRepairError::VerificationFailed {
            context: DelaunayRepairVerificationContext::StrictValidation,
            source: Box::new(FlipError::DegenerateSimplex),
        }),
    };
    assert!(validation_error.to_string().contains("vertex removal"));

    dt.verify_via_flip_predicates()?;

    let result: DelaunayizeResult<_, (), (), 3> =
        DelaunayRefinementBuilder::new(dt.into_triangulation())
            .repair_by_flips()
            .max_flips(500)
            .default_flip_budget()
            .build()
            .map_err(delaunay::RefinementError::into_reason)?;
    assert!(!result.outcome.used_fallback_rebuild);
    let _typed_outcome: DelaunayizeOutcome = result.outcome;
    let _typed_error: Option<DelaunayizeError> = None;
    assert_repair_prelude_pl_manifold_exports();
    assert_send_sync_unpin::<SimplexDataRestoreError>();
    Ok(())
}

#[cfg(feature = "diagnostics")]
#[test]
fn diagnostics_prelude_covers_opt_in_helpers() {
    let tds: Tds<(), (), 2> = Tds::empty();
    debug_print_first_delaunay_violation(&tds, &GlobalTopology::Euclidean, None);
}

#[test]
fn ordering_prelude_covers_hilbert_apis() -> Result<(), PreludeExportTestError> {
    let coords = [[0.9_f64, 0.9], [0.1, 0.1], [0.5, 0.5]];
    assert_eq!(MAX_HILBERT_BITS, 31);
    let bits = HilbertBitDepth::try_new(8)?;
    let order = try_hilbert_sorted_indices(&coords, (0.0, 1.0), bits)?;
    assert_eq!(order.len(), coords.len());
    let bounds: Result<OrderingRange<f64>, OrderingRangeError> = OrderingRange::try_new(0.0, 1.0);
    let bounds = bounds?;
    let range_order = hilbert_sorted_indices_in_range(&coords, bounds, bits)?;
    assert_eq!(range_order, order);

    let quantized: Vec<[u32; 2]> = coords
        .iter()
        .map(|coord| try_hilbert_quantize(coord, (0.0, 1.0), bits))
        .collect::<Result<_, _>>()?;
    let range_quantized = hilbert_quantize_in_range(&coords[0], bounds, bits)?;
    assert_eq!(range_quantized, quantized[0]);
    let indices = hilbert_indices_prequantized(&quantized, bits)?;
    assert_eq!(indices.len(), coords.len());
    let quantized_batch = HilbertQuantizedBatch::try_new(&quantized, bits)?;
    assert_eq!(quantized_batch.coordinates(), quantized.as_slice());
    assert_eq!(quantized_batch.bits(), bits);
    assert_eq!(quantized_batch.indices(), indices);
    assert_eq!(
        hilbert_quantize_batch_in_range(&coords, bounds, bits, |point| *point)?.indices(),
        indices
    );

    let index = try_hilbert_index(&coords[0], (0.0, 1.0), bits)?;
    assert_eq!(index, indices[0]);
    let range_index = hilbert_index_in_range(&coords[0], bounds, bits)?;
    assert_eq!(range_index, index);

    let mut stable_payload = vec![0_usize, 1, 2];
    try_hilbert_sort_by_stable(&mut stable_payload, (0.0, 1.0), bits, |&i| coords[i])?;
    assert_eq!(stable_payload, order);
    let mut range_stable_payload = vec![0_usize, 1, 2];
    hilbert_sort_by_stable_in_range(&mut range_stable_payload, bounds, bits, |&i| coords[i])?;
    assert_eq!(range_stable_payload, order);

    let mut unstable_payload = vec![0_usize, 1, 2];
    try_hilbert_sort_by_unstable(&mut unstable_payload, (0.0, 1.0), bits, |&i| coords[i])?;
    assert_eq!(unstable_payload, order);
    let mut range_unstable_payload = vec![0_usize, 1, 2];
    hilbert_sort_by_unstable_in_range(&mut range_unstable_payload, bounds, bits, |&i| coords[i])?;
    assert_eq!(range_unstable_payload, order);

    Ok(())
}
