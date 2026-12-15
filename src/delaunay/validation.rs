//! Delaunay-level validation APIs, consuming promotion boundaries, and construction diagnostics.
//!
//! This module owns validation at the [`DelaunayTriangulation`]
//! boundary: Level 5 fast-fail checks, first diagnostics, aggregate reports,
//! cumulative validation roll-up, and construction-time candidate promotion. The
//! lower-level empty-circumsphere scan over bare [`crate::tds::Tds`] storage lives in
//! `property_validation`.

#![forbid(unsafe_code)]

use crate::core::algorithms::flips::{
    DelaunayRepairError, verify_complete_euclidean_tds_via_robust_flip_predicates,
    verify_tds_via_flip_predicates_assuming_connected,
};
use crate::core::collections::ViolationBuffer;
use crate::core::tds::{SimplexKey, Tds, TdsError, TopologyOwnerId};
use crate::delaunay_model::DelaunayTriangulation;
#[cfg(feature = "diagnostics")]
use crate::delaunay_property_validation::debug_print_first_delaunay_violation as debug_print_first_tds_delaunay_violation;
use crate::delaunay_property_validation::{
    DelaunayValidationError, DelaunayViolationReport,
    delaunay_violation_report as tds_delaunay_violation_report, is_delaunay_property_only,
};
use crate::draft::DelaunayTriangulationDraft;
use crate::geometry::kernel::Kernel;
use crate::refinement::RefinementError;
use crate::repair::DelaunayRepairOperation;
use crate::topology::traits::topological_space::GlobalTopology;
use crate::triangulation::Triangulation;
use crate::triangulation::builder::{
    TriangulationBuildFailure, TriangulationBuilder, TriangulationBuilderError,
};
use crate::triangulation::realization::TriangulationRealizationValidationError;
use crate::triangulation::validation::{
    TopologyCertificationEvidence, TopologyConstructionProvenance, TopologyGuarantee,
    TriangulationValidationError,
};
pub use crate::validation_report::{
    InvariantError, InvariantKind, InvariantViolation, TriangulationValidationReport,
};
use std::num::NonZeroUsize;
use thiserror::Error;

/// Discriminant for compact Level 5 Delaunay-validation summaries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DelaunayValidationErrorKind {
    /// Lower-layer TDS validation failed.
    Tds,
    /// Lower-layer topology validation failed.
    Triangulation,
    /// Lower-layer realized-geometry validation failed.
    Realization,
    /// Delaunay verification failed.
    VerificationFailed,
    /// Typed repair validation failed.
    RepairOperationFailed,
}

impl From<&DelaunayTriangulationValidationError> for DelaunayValidationErrorKind {
    fn from(source: &DelaunayTriangulationValidationError) -> Self {
        match source {
            DelaunayTriangulationValidationError::Tds { source: _ } => Self::Tds,
            DelaunayTriangulationValidationError::Triangulation { source: _ } => {
                Self::Triangulation
            }
            DelaunayTriangulationValidationError::Realization { source: _ } => Self::Realization,
            DelaunayTriangulationValidationError::VerificationFailed { .. } => {
                Self::VerificationFailed
            }
            DelaunayTriangulationValidationError::RepairOperationFailed { .. } => {
                Self::RepairOperationFailed
            }
        }
    }
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D> {
    /// Builds a detailed Level 5 empty-circumsphere diagnostic without claiming
    /// that this Levels 1–4 owner is Delaunay.
    ///
    /// # Errors
    ///
    /// Returns [`DelaunayValidationError`] if a simplex is malformed, a vertex
    /// reference is stale, or an exact predicate cannot be evaluated.
    ///
    /// # Examples
    ///
    /// A Levels 1–4 owner can report a Level 5 violation without claiming the
    /// stronger [`DelaunayTriangulation`] contract:
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder,
    ///     DelaunayTriangulationConstructionError,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     delaunay::vertex![0.0, 0.0]?,
    ///     delaunay::vertex![4.0, 0.0]?,
    ///     delaunay::vertex![4.0, 2.0]?,
    ///     delaunay::vertex![1.0, 2.0]?,
    /// ];
    /// let simplices = vec![vec![0, 1, 2], vec![0, 2, 3]];
    /// let triangulation =
    ///     DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, &simplices)
    ///         .map_err(DelaunayTriangulationConstructionError::from)?
    ///         .build_triangulation()?;
    ///
    /// let report = triangulation.delaunay_violation_report(None)?;
    /// assert!(!report.is_valid());
    /// # Ok(())
    /// # }
    /// ```
    pub fn delaunay_violation_report(
        &self,
        simplices_to_check: Option<&[SimplexKey]>,
    ) -> Result<DelaunayViolationReport, DelaunayValidationError> {
        tds_delaunay_violation_report(self.tds(), &self.global_topology(), simplices_to_check)
    }

    /// Logs the first Level 5 violation in this generic triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     delaunay::vertex![0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0]?,
    /// ];
    /// let triangulation = DelaunayTriangulationBuilder::new(&vertices)
    ///     .build_triangulation()?;
    /// triangulation.debug_print_first_delaunay_violation(None);
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "diagnostics")]
    #[cfg_attr(docsrs, doc(cfg(feature = "diagnostics")))]
    pub fn debug_print_first_delaunay_violation(&self, simplices_subset: Option<&[SimplexKey]>) {
        debug_print_first_tds_delaunay_violation(
            self.tds(),
            &self.global_topology(),
            simplices_subset,
        );
    }
}

/// Level 5 evidence bound to one exact topology state.
///
/// Only the validation functions in this module can create a certificate.
/// Publication checks its owner, generation, topology provenance, and evidence
/// source before using it, so validation evidence cannot outlive a topology
/// mutation or certify a stronger predicate than the one actually checked.
#[derive(Clone, Debug)]
pub(crate) struct DelaunayLevelFiveCertificate<const D: usize> {
    owner_id: TopologyOwnerId,
    generation: u64,
    global_topology: GlobalTopology<D>,
    evidence: DelaunayLevelFiveEvidence,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DelaunayLevelFiveEvidence {
    EuclideanEmptyCircumsphere,
    PeriodicEmptyCircumsphere,
    FlipPredicates,
}

impl<const D: usize> DelaunayLevelFiveCertificate<D> {
    /// Captures the exact topology state whose Level 5 predicate just passed.
    fn for_triangulation<K, U, V>(
        triangulation: &Triangulation<K, U, V, D>,
        evidence: DelaunayLevelFiveEvidence,
    ) -> Self {
        Self {
            owner_id: triangulation.tds.topology_owner_id(),
            generation: triangulation.tds.generation(),
            global_topology: triangulation.global_topology,
            evidence,
        }
    }

    /// Returns whether this evidence describes the owner's exact topology state.
    pub(crate) fn applies_to<K, U, V>(&self, triangulation: &Triangulation<K, U, V, D>) -> bool {
        self.owner_id == triangulation.tds.topology_owner_id()
            && self.generation == triangulation.tds.generation()
            && self.global_topology == triangulation.global_topology
            && match self.evidence {
                DelaunayLevelFiveEvidence::EuclideanEmptyCircumsphere => {
                    triangulation.global_topology.is_euclidean()
                }
                DelaunayLevelFiveEvidence::PeriodicEmptyCircumsphere => matches!(
                    triangulation.global_topology,
                    GlobalTopology::Toroidal { .. }
                ),
                DelaunayLevelFiveEvidence::FlipPredicates => matches!(
                    triangulation.global_topology,
                    GlobalTopology::Spherical | GlobalTopology::Hyperbolic
                ),
            }
    }
}

/// Certifies only Level 5 for a proof-bearing Levels 1–4 owner.
///
/// Delaunayize uses this borrowed form before committing its outer rollback
/// transaction, ensuring that a failed final check can still restore and return
/// the original triangulation.
pub(crate) fn certify_level_five_for_refinement<K, U, V, const D: usize>(
    triangulation: &Triangulation<K, U, V, D>,
) -> Result<DelaunayLevelFiveCertificate<D>, DelaunayTriangulationValidationError>
where
    K: Kernel<D, Scalar = f64>,
{
    if triangulation.global_topology().is_euclidean() {
        is_delaunay_property_only(&triangulation.tds).map_err(|source| {
            DelaunayTriangulationValidationError::VerificationFailed {
                source: Box::new(DelaunayVerificationError::from(source)),
            }
        })?;
    } else if matches!(
        triangulation.global_topology(),
        GlobalTopology::Toroidal { .. }
    ) {
        // Lifting to f64 can round away strict violations, even with an exact kernel.
        let report = triangulation
            .delaunay_violation_report(None)
            .map_err(
                |source| DelaunayTriangulationValidationError::VerificationFailed {
                    source: Box::new(DelaunayVerificationError::from(source)),
                },
            )?;
        if let Some(detail) = report.violation_details.into_iter().next() {
            return Err(DelaunayTriangulationValidationError::VerificationFailed {
                source: Box::new(DelaunayVerificationError::from(
                    DelaunayValidationError::from(detail),
                )),
            });
        }
    } else {
        verify_tds_via_flip_predicates_assuming_connected(
            &triangulation.tds,
            &triangulation.kernel,
            triangulation.global_topology,
        )
        .map_err(
            |source| DelaunayTriangulationValidationError::VerificationFailed {
                source: Box::new(DelaunayVerificationError::from(source)),
            },
        )?;
    }

    let evidence = if triangulation.global_topology().is_euclidean() {
        DelaunayLevelFiveEvidence::EuclideanEmptyCircumsphere
    } else if matches!(
        triangulation.global_topology(),
        GlobalTopology::Toroidal { .. }
    ) {
        DelaunayLevelFiveEvidence::PeriodicEmptyCircumsphere
    } else {
        DelaunayLevelFiveEvidence::FlipPredicates
    };
    Ok(DelaunayLevelFiveCertificate::for_triangulation(
        triangulation,
        evidence,
    ))
}

/// Typed source for Level 5 Delaunay verification failures.
///
/// Passive validation has two implementation paths:
/// - flip-predicate verification via
///   [`DelaunayTriangulation::verify_via_flip_predicates`](crate::DelaunayTriangulation::verify_via_flip_predicates),
///   used as a fast certificate for complete Euclidean point-set triangulations
///   and as the topology-aware validator for non-Euclidean triangulations
/// - empty-circumsphere validation via `is_delaunay_property_only`, used for
///   Euclidean publication and whenever the stronger flip-normal-form check is
///   inconclusive
///
/// This wrapper preserves which path failed and carries the original typed
/// error so callers can inspect predicate, topology, and simplex-key context
/// without parsing display text.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::repair::{DelaunayRepairError, DelaunayRepairPostconditionFailure};
/// use delaunay::prelude::validation::{
///     DelaunayVerificationError, DelaunayVerificationErrorKind,
/// };
///
/// let source =
///     DelaunayVerificationError::from(DelaunayRepairError::PostconditionFailed {
///         reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected { simplex_count: 1 }),
///     });
///
/// assert_eq!(
///     DelaunayVerificationErrorKind::from(&source),
///     DelaunayVerificationErrorKind::FlipPredicates,
/// );
/// ```
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum DelaunayVerificationError {
    /// Flip-predicate verification failed.
    #[error("flip-predicate verification failed: {source}")]
    FlipPredicates {
        /// Underlying flip verification error.
        #[source]
        source: Box<DelaunayRepairError>,
    },

    /// Empty-circumsphere validation failed.
    #[error("empty-circumsphere validation failed: {source}")]
    EmptyCircumsphere {
        /// Underlying Delaunay property validation error.
        #[source]
        source: Box<DelaunayValidationError>,
    },
}

impl From<DelaunayRepairError> for DelaunayVerificationError {
    fn from(source: DelaunayRepairError) -> Self {
        Self::FlipPredicates {
            source: Box::new(source),
        }
    }
}

impl From<DelaunayValidationError> for DelaunayVerificationError {
    fn from(source: DelaunayValidationError) -> Self {
        Self::EmptyCircumsphere {
            source: Box::new(source),
        }
    }
}

/// Discriminant for compact Level 5 verification-source summaries.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::repair::{DelaunayRepairError, DelaunayRepairPostconditionFailure};
/// use delaunay::prelude::validation::{
///     DelaunayVerificationError, DelaunayVerificationErrorKind,
/// };
///
/// let source =
///     DelaunayVerificationError::from(DelaunayRepairError::PostconditionFailed {
///         reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected { simplex_count: 1 }),
///     });
/// let kind = DelaunayVerificationErrorKind::from(&source);
///
/// assert_eq!(kind, DelaunayVerificationErrorKind::FlipPredicates);
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DelaunayVerificationErrorKind {
    /// Flip-predicate verification failed.
    FlipPredicates,
    /// Empty-circumsphere validation failed.
    EmptyCircumsphere,
}

impl From<&DelaunayVerificationError> for DelaunayVerificationErrorKind {
    fn from(source: &DelaunayVerificationError) -> Self {
        match source {
            DelaunayVerificationError::FlipPredicates { .. } => Self::FlipPredicates,
            DelaunayVerificationError::EmptyCircumsphere { .. } => Self::EmptyCircumsphere,
        }
    }
}

/// Errors that can occur during Delaunay triangulation validation and repair.
///
/// The first four variants are returned by [`DelaunayTriangulation::validate`](crate::DelaunayTriangulation::validate)
/// (validation Levels 1-5):
/// - [`Tds`](Self::Tds) — element or TDS structural errors (Levels 1–2).
/// - [`Triangulation`](Self::Triangulation) — topology errors (Level 3).
/// - [`Realization`](Self::Realization) — realized-geometry errors (Level 4).
/// - [`VerificationFailed`](Self::VerificationFailed) — Delaunay property violation (Level 5).
///
/// [`DelaunayTriangulation::is_valid_delaunay`](crate::DelaunayTriangulation::is_valid_delaunay) returns only the Level 5
/// [`VerificationFailed`](Self::VerificationFailed) variant.
///
/// The repair-failure variants are **not** returned by `validate()` or
/// `is_valid()`. They are produced by mutating operations that invoke
/// flip-based repair internally (e.g. [`DelaunayTriangulation::delete_vertex`](crate::DelaunayTriangulation::delete_vertex)).
///
/// When manually forwarding lower-layer validation errors, prefer
/// `DelaunayTriangulationValidationError::from(tds_error)` or `.into()` for
/// [`TdsError`] and [`TriangulationValidationError`]. The enum stores those
/// sources behind `Box` to keep `Result<_, DelaunayTriangulationValidationError>`
/// compact while preserving typed error inspection.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
/// use delaunay::prelude::validation::DelaunayTriangulationValidationError;
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![
///     delaunay::vertex![0.0, 0.0, 0.0]?,
///     delaunay::vertex![1.0, 0.0, 0.0]?,
///     delaunay::vertex![0.0, 1.0, 0.0]?,
///     delaunay::vertex![0.0, 0.0, 1.0]?,
/// ];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// let result: Result<(), DelaunayTriangulationValidationError> = dt.validate();
/// assert!(result.is_ok());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum DelaunayTriangulationValidationError {
    /// Lower-layer element or TDS structural validation error (Levels 1–2).
    #[error(transparent)]
    Tds {
        /// Boxed TDS source error.
        source: Box<TdsError>,
    },

    /// Lower-layer topology validation error (Level 3).
    #[error(transparent)]
    Triangulation {
        /// Boxed topology-validation source error.
        source: Box<TriangulationValidationError>,
    },

    /// Lower-layer realized-geometry validation error (Level 4).
    #[error(transparent)]
    Realization {
        /// Boxed realization-validation source error.
        source: Box<TriangulationRealizationValidationError>,
    },

    /// Delaunay verification detected a violation.
    ///
    /// This is returned by [`DelaunayTriangulation::is_valid_delaunay`](crate::DelaunayTriangulation::is_valid_delaunay) when Level 5
    /// validation fails. The error is a Level 5 (Delaunay property) issue, not
    /// a Level 1–2 structural problem. The [`DelaunayVerificationError`] source
    /// distinguishes flip-predicate validation from Euclidean
    /// empty-circumsphere validation.
    #[error("Delaunay verification failed: {source}")]
    VerificationFailed {
        /// Typed verification failure source.
        #[source]
        source: Box<DelaunayVerificationError>,
    },

    /// Flip-based Delaunay repair failed during a specific mutating operation.
    ///
    /// This preserves the underlying [`DelaunayRepairError`] so callers can
    /// inspect budget exhaustion, topology errors, predicate failures, and other
    /// repair causes without parsing display text. Operations that report this
    /// variant are responsible for documenting whether failure is transactional;
    /// [`delete_vertex`](crate::DelaunayTriangulation::delete_vertex)
    /// restores the pre-deletion triangulation when post-deletion repair fails.
    ///
    /// **Not** returned by `validate()` or `is_valid()` — those use
    /// [`VerificationFailed`](Self::VerificationFailed) for passive checks.
    #[error("Delaunay repair failed during {operation}: {source}")]
    RepairOperationFailed {
        /// Mutating operation that invoked repair.
        operation: DelaunayRepairOperation,
        /// Underlying flip-repair failure.
        #[source]
        source: Box<DelaunayRepairError>,
    },
}

impl From<TdsError> for DelaunayTriangulationValidationError {
    fn from(source: TdsError) -> Self {
        Self::Tds {
            source: Box::new(source),
        }
    }
}

impl From<TriangulationValidationError> for DelaunayTriangulationValidationError {
    fn from(source: TriangulationValidationError) -> Self {
        Self::Triangulation {
            source: Box::new(source),
        }
    }
}

impl From<TriangulationRealizationValidationError> for DelaunayTriangulationValidationError {
    fn from(source: TriangulationRealizationValidationError) -> Self {
        match source {
            TriangulationRealizationValidationError::Tds { source } => Self::Tds { source },
            TriangulationRealizationValidationError::Triangulation { source } => {
                Self::Triangulation { source }
            }
            source => Self::Realization {
                source: Box::new(source),
            },
        }
    }
}

/// Recoverable failure to refine a Levels 1–4 [`Triangulation`] through Level 5.
pub type DelaunayTriangulationRefinementError<K, U, V, const D: usize> =
    RefinementError<Triangulation<K, U, V, D>, DelaunayTriangulationValidationError>;

/// Stage-specific failure while composing TDS restoration through Level 5.
///
/// The variant identifies the strongest proof-bearing owner reached before
/// rejection. A Levels 3–4 failure retains the original [`Tds`]; a Level 5
/// failure retains the successfully promoted [`Triangulation`].
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub(crate) enum DelaunayTdsRestorationError<K, U, V, const D: usize> {
    /// Levels 3–4 certification failed, leaving the Levels 1–2 owner intact.
    #[error("TDS-to-triangulation refinement failed: {failure}")]
    Triangulation {
        /// Recoverable TDS and typed Levels 3–4 diagnostic.
        #[source]
        failure: TriangulationBuildFailure<U, V, D>,
    },
    /// Level 5 certification failed after Levels 3–4 succeeded.
    #[error("triangulation-to-Delaunay refinement failed: {failure}")]
    Delaunay {
        /// Recoverable triangulation and typed Level 5 diagnostic.
        #[source]
        failure: DelaunayTriangulationRefinementError<K, U, V, D>,
    },
}

/// Owner-independent typed reason extracted from a failed checkpoint restoration.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum DelaunayTdsRestorationReason {
    /// Levels 3–4 promotion failed.
    Triangulation {
        /// Typed Levels 3–4 promotion failure.
        source: TriangulationBuilderError,
    },
    /// Level 5 promotion failed.
    Delaunay {
        /// Typed Level 5 promotion failure.
        source: DelaunayTriangulationValidationError,
    },
}

impl<K, U, V, const D: usize> DelaunayTdsRestorationError<K, U, V, D> {
    /// Discards the retained lower-layer owner while preserving the typed reason.
    pub(crate) fn into_reason(self) -> DelaunayTdsRestorationReason {
        match self {
            Self::Triangulation { failure } => DelaunayTdsRestorationReason::Triangulation {
                source: failure.into_reason(),
            },
            Self::Delaunay { failure } => DelaunayTdsRestorationReason::Delaunay {
                source: failure.into_reason(),
            },
        }
    }
}

/// Cadence for explicit validation checkpoints during construction diagnostics.
///
/// This is separate from [`crate::ValidationPolicy`],
/// which controls automatic insertion-time validation inside
/// [`crate::Triangulation`]. Diagnostic
/// harnesses can use this cadence for explicit periodic
/// [`DelaunayTriangulation::is_valid_delaunay`](crate::DelaunayTriangulation::is_valid_delaunay)
/// checks without overloading repair policy or exposing raw `Option<usize>`
/// scheduling in logs.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::validation::ValidationCadence;
///
/// let cadence = ValidationCadence::from_optional_every(Some(128));
/// assert!(!cadence.should_validate(0));
/// assert!(!cadence.should_validate(127));
/// assert!(cadence.should_validate(128));
/// ```
#[must_use = "validation cadence values only affect diagnostics when they are used"]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationCadence {
    /// Disable explicit periodic validation checkpoints.
    Never,
    /// Run explicit validation every N successful insertion attempts.
    EveryN(NonZeroUsize),
}

impl ValidationCadence {
    /// Converts an optional integer cadence into a typed validation cadence.
    ///
    /// `None` and `Some(0)` disable periodic validation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::validation::ValidationCadence;
    ///
    /// std::assert_matches!(
    ///     ValidationCadence::from_optional_every(Some(32)),
    ///     ValidationCadence::EveryN(every) if every.get() == 32,
    /// );
    /// assert_eq!(
    ///     ValidationCadence::from_optional_every(None),
    ///     ValidationCadence::Never,
    /// );
    /// ```
    pub const fn from_optional_every(validate_every: Option<usize>) -> Self {
        match validate_every {
            None | Some(0) => Self::Never,
            Some(every) => {
                if let Some(every) = NonZeroUsize::new(every) {
                    Self::EveryN(every)
                } else {
                    // Logically unreachable because `Some(0)` is matched above.
                    // Keep this branch so the function remains const without
                    // introducing unsafe code to construct `NonZeroUsize`.
                    Self::Never
                }
            }
        }
    }

    /// Returns true when validation should run for a one-based insertion count.
    ///
    /// A count of `0` never triggers validation because no insertion has
    /// completed yet.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::validation::ValidationCadence;
    ///
    /// let cadence = ValidationCadence::from_optional_every(Some(4));
    /// assert!(!cadence.should_validate(0));
    /// assert!(!cadence.should_validate(3));
    /// assert!(cadence.should_validate(4));
    /// ```
    #[must_use]
    pub const fn should_validate(self, insertion_count: usize) -> bool {
        match self {
            Self::Never => false,
            Self::EveryN(every) => {
                insertion_count != 0 && insertion_count.is_multiple_of(every.get())
            }
        }
    }
}

// =============================================================================
// VALIDATION (Minimal Bounds)
// =============================================================================

impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D>
where
    K: Kernel<D, Scalar = f64>,
{
    // -------------------------------------------------------------------------
    // VALIDATION
    // -------------------------------------------------------------------------

    /// Validates the Delaunay empty-circumsphere property (Level 5).
    ///
    /// This is the Delaunay layer's `is_valid`: it checks **only** the Delaunay property
    /// and intentionally does **not** run lower-layer validation.
    ///
    /// **Performance**: Complete Euclidean point-set triangulations first use
    /// O(simplices) robust flip predicates. Because that check also enforces a
    /// stronger flip normal form, a negative result falls back to the exact
    /// O(simplices × vertices) empty-circumsphere check. Toroidal checks
    /// use exact lifted coordinates and periodic candidate images.
    ///
    /// For cumulative validation across the whole hierarchy, use [`validate`](Self::validate).
    ///
    /// # Errors
    ///
    /// Returns a [`DelaunayTriangulationValidationError`] if Level 5 verification
    /// detects a Delaunay violation, or if the underlying triangulation state is
    /// inconsistent and prevents geometric predicates from being evaluated. The
    /// [`VerificationFailed`](DelaunayTriangulationValidationError::VerificationFailed)
    /// variant preserves the typed [`DelaunayVerificationError`] source.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices_4d = [
    ///     delaunay::vertex![0.0, 0.0, 0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0, 0.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0, 0.0, 0.0]?,
    ///     delaunay::vertex![0.0, 0.0, 1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices_4d).build()?;
    ///
    /// // Level 5: Delaunay property only
    /// assert!(dt.is_valid_delaunay().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn is_valid_delaunay(&self) -> Result<(), DelaunayTriangulationValidationError> {
        if self.global_topology().is_euclidean() {
            if self.euclidean_report_domain.supports_local_certificate()
                && verify_complete_euclidean_tds_via_robust_flip_predicates(&self.tri.tds).is_ok()
            {
                return Ok(());
            }

            return is_delaunay_property_only(&self.tri.tds).map_err(|source| {
                DelaunayTriangulationValidationError::VerificationFailed {
                    source: Box::new(DelaunayVerificationError::from(source)),
                }
            });
        }

        certify_level_five_for_refinement(&self.tri).map(|_| ())
    }

    /// Returns the first actionable Level 5 Delaunay diagnostic, if any.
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
    /// assert!(dt.delaunay_diagnostic().is_none());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn delaunay_diagnostic(&self) -> Option<InvariantViolation> {
        self.delaunay_report()
            .err()
            .and_then(|report| report.violations.into_iter().next())
    }

    /// Builds a Level 5 Delaunay-property report.
    ///
    /// Euclidean triangulations produced by complete point-set insertion first
    /// use robust local flip predicates as an O(simplices) validity certificate.
    /// A successful certificate avoids the all-vertices empty-circumsphere scan.
    /// Explicit, reconstructed, or otherwise unproven connectivity delegates
    /// directly to the global scan; a failed or inconclusive local certificate
    /// also falls back so invalid reports retain every violating simplex and the
    /// same typed details. Toroidal reports use exact periodic lifts.
    ///
    /// # Errors
    ///
    /// Returns `Err(TriangulationValidationReport)` when one or more checkable
    /// Level 5 violations are found or when Delaunay predicates cannot be
    /// evaluated.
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
    /// assert!(dt.delaunay_report().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn delaunay_report(&self) -> Result<(), TriangulationValidationReport> {
        if matches!(
            self.global_topology(),
            GlobalTopology::Euclidean | GlobalTopology::Toroidal { .. }
        ) {
            return match self.delaunay_violation_report(None) {
                Ok(report) if report.is_valid() => Ok(()),
                Ok(report) => Err(TriangulationValidationReport {
                    violations: report
                        .violation_details
                        .into_iter()
                        .map(|detail| InvariantViolation {
                            kind: InvariantKind::DelaunayProperty,
                            error: InvariantError::Delaunay {
                                source: DelaunayTriangulationValidationError::VerificationFailed {
                                    source: Box::new(DelaunayVerificationError::from(
                                        DelaunayValidationError::from(detail),
                                    )),
                                },
                            },
                        })
                        .collect(),
                }),
                Err(source) => Err(TriangulationValidationReport {
                    violations: vec![InvariantViolation {
                        kind: InvariantKind::DelaunayProperty,
                        error: InvariantError::Delaunay {
                            source: DelaunayTriangulationValidationError::VerificationFailed {
                                source: Box::new(DelaunayVerificationError::from(source)),
                            },
                        },
                    }],
                }),
            };
        }

        self.is_valid_delaunay()
            .map_err(|error| TriangulationValidationReport {
                violations: vec![InvariantViolation {
                    kind: InvariantKind::DelaunayProperty,
                    error: InvariantError::Delaunay { source: error },
                }],
            })
    }
}

impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D> {
    /// Builds a detailed Delaunay empty-circumsphere violation report.
    ///
    /// This is the high-level owner-bound counterpart to the TDS-level
    /// [`delaunay_violation_report`](crate::delaunay_violation_report) helper.
    /// For a full Euclidean report over connectivity proven to triangulate the
    /// complete point set, it first uses O(simplices) robust local flip predicates
    /// as a validity certificate. Explicit, reconstructed, and other unproven
    /// connectivity delegates directly to the TDS-level brute-force scan. A
    /// failed or inconclusive certificate also delegates so the returned
    /// violation set and typed diagnostics remain exact. Subset reports delegate
    /// directly because a global invalidity outside the subset says nothing
    /// about the requested simplices.
    ///
    /// # Errors
    ///
    /// Returns [`DelaunayValidationError`] if the scan encounters invalid
    /// simplex structure, missing vertex references, or robust predicate
    /// conversion failures.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     delaunay::vertex![0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let report = dt.delaunay_violation_report(None)?;
    /// assert!(report.is_valid());
    /// # Ok(())
    /// # }
    /// ```
    pub fn delaunay_violation_report(
        &self,
        simplices_to_check: Option<&[SimplexKey]>,
    ) -> Result<DelaunayViolationReport, DelaunayValidationError> {
        if simplices_to_check.is_none()
            && self.global_topology().is_euclidean()
            && self.euclidean_report_domain.supports_local_certificate()
            && verify_complete_euclidean_tds_via_robust_flip_predicates(&self.tri.tds).is_ok()
        {
            return Ok(DelaunayViolationReport {
                number_of_vertices: self.number_of_vertices(),
                number_of_simplices: self.number_of_simplices(),
                checked_simplices: self.number_of_simplices(),
                violating_simplices: ViolationBuffer::new(),
                violation_details: Vec::new(),
            });
        }

        self.tri.delaunay_violation_report(simplices_to_check)
    }

    /// Logs detailed information for the first Delaunay violation, when present.
    ///
    /// This diagnostics-only method keeps debug workflows on the high-level
    /// triangulation owner instead of requiring public TDS access.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     delaunay::vertex![0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// dt.debug_print_first_delaunay_violation(None);
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "diagnostics")]
    #[cfg_attr(docsrs, doc(cfg(feature = "diagnostics")))]
    pub fn debug_print_first_delaunay_violation(&self, simplices_subset: Option<&[SimplexKey]>) {
        self.tri
            .debug_print_first_delaunay_violation(simplices_subset);
    }
}

impl<K: Kernel<D, Scalar = f64>, U, V, const D: usize> DelaunayTriangulation<K, U, V, D> {
    /// Verify the local Delaunay flip normal form in O(simplices).
    ///
    /// This tests k=2 facets, k=3 ridges, and their inverse configurations.
    /// For Euclidean degenerate inputs, more than one triangulation can satisfy
    /// the empty-circumsphere property while only one is in this stronger local
    /// normal form. Consequently, an error is not by itself proof of a Euclidean
    /// Level 5 violation; use [`is_valid_delaunay`](Self::is_valid_delaunay),
    /// which falls back to the global empty-circumsphere check.
    ///
    /// Ideal for property-based testing with many iterations.
    ///
    /// # Errors
    ///
    /// Returns [`DelaunayRepairError`] if any flip predicate detects a Delaunay violation.
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     delaunay::vertex![0.0, 0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// // Fast O(N) verification
    /// assert!(dt.verify_via_flip_predicates().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn verify_via_flip_predicates(&self) -> Result<(), DelaunayRepairError> {
        verify_tds_via_flip_predicates_assuming_connected(
            &self.tri.tds,
            &self.tri.kernel,
            self.tri.global_topology,
        )
    }

    /// Performs cumulative validation for Levels 1–5.
    ///
    /// This validates:
    /// - **Levels 1–4** via [`Triangulation::validate_realization`](crate::Triangulation::validate_realization)
    /// - **Level 5** via [`DelaunayTriangulation::is_valid_delaunay`](Self::is_valid_delaunay)
    ///
    /// # Errors
    ///
    /// Returns a [`DelaunayTriangulationValidationError`] if lower-layer validation fails, if
    /// Level 4 realized-geometry validation fails, or if the Delaunay property check (Level 5)
    /// fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices_4d = [
    ///     delaunay::vertex![0.0, 0.0, 0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0, 0.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0, 0.0, 0.0]?,
    ///     delaunay::vertex![0.0, 0.0, 1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices_4d).build()?;
    ///
    /// // Levels 1–5: elements + structure + topology + realization + Delaunay property
    /// assert!(dt.validate().is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate(&self) -> Result<(), DelaunayTriangulationValidationError> {
        self.tri.validate_realization()?;
        self.is_valid_delaunay()
    }

    /// Generate a comprehensive validation report for the full validation hierarchy.
    ///
    /// This is intended for debugging/telemetry (e.g. `insert_with_statistics`) where
    /// you want to see *all* violated invariants, not just the first one.
    ///
    /// # Notes
    /// - If UUID↔key mappings are inconsistent, this returns only mapping failures (other
    ///   checks may produce misleading secondary errors).
    /// - This report is **cumulative** across Levels 1–5.
    ///
    /// # Errors
    ///
    /// Returns `Err(TriangulationValidationReport)` containing all violated invariants.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     delaunay::vertex![0.0, 0.0, 0.0]?,
    ///     delaunay::vertex![1.0, 0.0, 0.0]?,
    ///     delaunay::vertex![0.0, 1.0, 0.0]?,
    ///     delaunay::vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// // Returns Ok(()) on success; otherwise returns a report listing all violations.
    /// let report = dt.validation_report();
    /// assert!(report.is_ok());
    /// # Ok(())
    /// # }
    /// ```
    pub fn validation_report(&self) -> Result<(), TriangulationValidationReport> {
        // Levels 1–3: reuse the Triangulation layer report.
        match self.tri.validation_report() {
            Ok(()) => {
                // Level 4 (realized geometry)
                let realization_report = self.tri.realization_report().map_err(|error| {
                    TriangulationValidationReport {
                        violations: vec![InvariantViolation {
                            kind: InvariantKind::Realization,
                            error: error.into(),
                        }],
                    }
                })?;
                let mut violations = Vec::new();
                if !realization_report.is_valid() {
                    violations.extend(realization_report.violations.into_iter().map(|error| {
                        InvariantViolation {
                            kind: InvariantKind::Realization,
                            error: error.into(),
                        }
                    }));
                }

                // Level 5 (Delaunay property)
                if let Err(delaunay_report) = self.delaunay_report() {
                    violations.extend(delaunay_report.violations);
                }

                if violations.is_empty() {
                    Ok(())
                } else {
                    Err(TriangulationValidationReport { violations })
                }
            }
            Err(mut report) => {
                // If mappings are inconsistent, return the lower-layer report unchanged.
                if report.violations.iter().any(|v| {
                    matches!(
                        v.kind,
                        InvariantKind::VertexMappings | InvariantKind::SimplexMappings
                    )
                }) {
                    return Err(report);
                }

                // Level 4 (realized geometry)
                match self.tri.realization_report() {
                    Ok(realization_report) => {
                        report
                            .violations
                            .extend(realization_report.violations.into_iter().map(|error| {
                                InvariantViolation {
                                    kind: InvariantKind::Realization,
                                    error: InvariantError::Realization { source: error },
                                }
                            }));
                    }
                    Err(source) => {
                        report.violations.push(InvariantViolation {
                            kind: InvariantKind::Realization,
                            error: InvariantError::Realization { source },
                        });
                    }
                }

                // Level 5 (Delaunay property)
                if let Err(delaunay_report) = self.delaunay_report() {
                    report.violations.extend(delaunay_report.violations);
                }

                if report.violations.is_empty() {
                    Ok(())
                } else {
                    Err(report)
                }
            }
        }
    }
    // -------------------------------------------------------------------------
    // PURE STRUCT ASSEMBLY
    // -------------------------------------------------------------------------
    /// Restores a checkpoint after an independent replay proved construction provenance.
    pub(crate) fn try_restore_with_provenance(
        tds: Tds<U, V, D>,
        kernel: K,
        topology_guarantee: TopologyGuarantee,
        global_topology: GlobalTopology<D>,
        construction_provenance: TopologyConstructionProvenance,
    ) -> Result<(Self, TopologyCertificationEvidence), DelaunayTdsRestorationError<K, U, V, D>>
    {
        let (triangulation, topology_evidence) = TriangulationBuilder::new(tds, kernel)
            .topology_guarantee(topology_guarantee)
            .global_topology(global_topology)
            .construction_provenance(construction_provenance)
            .build_with_topology_evidence()
            .map_err(|failure| DelaunayTdsRestorationError::Triangulation { failure })?;
        let triangulation = DelaunayTriangulationDraft::from_triangulation(triangulation)
            .try_into_delaunay()
            .map_err(|failure| DelaunayTdsRestorationError::Delaunay { failure })?;
        Ok((triangulation, topology_evidence))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::DelaunayTriangulationBuilder;
    use crate::core::algorithms::flips::{
        DelaunayRepairDiagnostics, DelaunayRepairPostconditionFailure, RepairQueueOrder,
    };
    use crate::core::tds::{TdsBuilder, VertexKey};
    use crate::core::traits::data_type::DataType;
    use crate::core::vertex::Vertex;
    use crate::delaunay_model::EuclideanDelaunayReportDomain;
    use crate::delaunay_test_support::init_tracing;
    use crate::geometry::coordinate_range::CoordinateRange;
    use crate::geometry::kernel::{AdaptiveKernel, ExactPredicates, RobustKernel};
    use crate::geometry::point::Point;
    use crate::geometry::traits::coordinate::CoordinateConversionError;
    use crate::geometry::util::generate_random_points_in_range_seeded;
    use crate::topology::traits::topological_space::ToroidalConstructionMode;
    use crate::vertex;
    use slotmap::KeyData;
    use std::{array::from_fn, assert_matches, error::Error};
    use uuid::Uuid;

    #[test]
    fn periodic_certification_preserves_sub_ulp_displacements() {
        // A common chart translation by two periods rounds 2 + delta to 2.
        // Exact power in the lower triangle is delta² - delta/2.
        for delta in [0.0, 2.0_f64.powi(-54)] {
            let (mut tds, _) =
                Tds::periodic_grid_t2_with_displacement_for_test(Some((1, [delta, 0.25])));
            let keys: Vec<_> = tds.simplex_keys().collect();
            for key in keys {
                let simplex = tds.simplex_mut(key).unwrap();
                for offset in simplex.periodic_vertex_offsets.as_mut().unwrap() {
                    offset[0] += 2;
                }
            }
            let topology = GlobalTopology::try_toroidal(
                [1.0; 2],
                ToroidalConstructionMode::PeriodicImagePoint,
            )
            .unwrap();
            let tri = TriangulationBuilder::new(tds, RobustKernel::new())
                .global_topology(topology)
                .build()
                .unwrap();
            assert_eq!(
                tri.delaunay_violation_report(None).unwrap().is_valid(),
                delta == 0.0
            );
            assert_eq!(
                certify_level_five_for_refinement(&tri).is_ok(),
                delta == 0.0
            );
        }
    }

    #[test]
    fn periodic_traversal_reports_use_lifted_grid_geometry() {
        for move_corner in [false, true] {
            let (tds, _) = Tds::periodic_grid_t2_for_test(move_corner);
            let topology = GlobalTopology::try_toroidal(
                [1.0; 2],
                ToroidalConstructionMode::PeriodicImagePoint,
            )
            .unwrap();
            let tri = TriangulationBuilder::new(tds, RobustKernel::new())
                .global_topology(topology)
                .build()
                .unwrap();
            let report = tri.delaunay_violation_report(None).unwrap();
            // Rectangular cells have empty circumcircles. Moving (0,1/4) to
            // (1/8,1/4) puts it strictly inside the circle centered at
            // (1/4,1/8), radius squared 5/64, of the unchanged lower triangle.
            assert_eq!(report.is_valid(), !move_corner);
            let keys: Vec<_> = tri.simplices().map(|(key, _)| key).collect();
            assert_eq!(tri.delaunay_violation_report(Some(&keys)).unwrap(), report);
        }
    }

    #[test]
    fn periodic_traversal_decimal_periods_preserve_exact_rectangular_cells() {
        let (mut tds, vertices) = Tds::periodic_grid_t2_for_test(false);
        let periods = [0.3, 0.7];
        for key in vertices {
            let old = *tds.vertex(key).unwrap();
            let coords = from_fn(|axis| old.point().coords()[axis] * periods[axis]);
            let mut replacement =
                Vertex::try_new_with_uuid(Point::try_new(coords).unwrap(), old.uuid(), None)
                    .unwrap();
            replacement.incident_simplex = old.incident_simplex;
            *tds.vertex_mut_for_test(key).unwrap() = replacement;
        }
        let topology =
            GlobalTopology::try_toroidal(periods, ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let tri = TriangulationBuilder::new(tds, RobustKernel::new())
            .global_topology(topology)
            .build()
            .unwrap();
        // Every cell is an axis-aligned rectangle cut along a diagonal. No
        // grid vertex is strictly inside its circle, including across seams.
        // Both corners and candidate images use exact stored-input-bit lifts.
        let report = tri.delaunay_violation_report(None).unwrap();
        assert!(report.is_valid());
        for (key, _) in tri.simplices() {
            assert!(
                tri.delaunay_violation_report(Some(&[key]))
                    .unwrap()
                    .is_valid()
            );
        }
    }

    #[test]
    fn periodic_traversal_seam_subset_reports_exact_witness() {
        for moved in [false, true] {
            let (tds, vertices) = Tds::periodic_grid_t2_with_displacement_for_test(
                moved.then_some((5, [0.75, 0.875])),
            );
            let topology = GlobalTopology::try_toroidal(
                [1.0; 2],
                ToroidalConstructionMode::PeriodicImagePoint,
            )
            .unwrap();
            let tri = TriangulationBuilder::new(tds, RobustKernel::new())
                .global_topology(topology)
                .build()
                .unwrap();
            let seam = tri
                .simplices()
                .find(|(_, simplex)| {
                    [vertices[3], vertices[0], vertices[1]]
                        .iter()
                        .all(|vertex| simplex.contains_vertex(*vertex))
                })
                .unwrap()
                .0;
            let subset = tri.delaunay_violation_report(Some(&[seam])).unwrap();
            let full = tri.delaunay_violation_report(None).unwrap();
            assert_eq!(subset.checked_simplices, 1);
            assert_eq!(subset.is_valid(), !moved);
            if moved {
                let detail = subset.first_violation().unwrap();
                assert_eq!(detail.offending_vertex, Some(vertices[5]));
                assert!(full.violation_details.contains(detail));
            } else {
                assert!(full.is_valid());
            }
        }
    }

    impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D>
    where
        K: Kernel<D, Scalar = f64>,
        U: DataType,
        V: DataType,
    {
        /// Restores a test TDS with explicit topology context and no provenance.
        pub(crate) fn try_restore_from_tds_with_topology_context(
            tds: Tds<U, V, D>,
            kernel: K,
            topology_guarantee: TopologyGuarantee,
            global_topology: GlobalTopology<D>,
        ) -> Result<Self, DelaunayTdsRestorationError<K, U, V, D>> {
            Self::try_restore_with_provenance(
                tds,
                kernel,
                topology_guarantee,
                global_topology,
                TopologyConstructionProvenance::Unproven,
            )
            .map(|(triangulation, _evidence)| triangulation)
        }
    }

    #[derive(Clone, Debug)]
    struct PanickingKernel;

    impl<const D: usize> Kernel<D> for PanickingKernel {
        type Scalar = f64;

        fn orientation(&self, _points: &[Point<D>]) -> Result<i32, CoordinateConversionError> {
            panic!("the structured report must not call its owner's kernel")
        }

        fn in_sphere(
            &self,
            _simplex_points: &[Point<D>],
            _test_point: &Point<D>,
        ) -> Result<i32, CoordinateConversionError> {
            panic!("the structured report must not call its owner's kernel")
        }
    }

    fn test_vertex<const D: usize>(coords: [f64; D]) -> Vertex<(), D> {
        vertex!(coords).unwrap()
    }

    fn non_delaunay_quad_tds() -> Tds<(), (), 2> {
        let vertices = [
            test_vertex([0.0, 0.0]),
            test_vertex([4.0, 0.0]),
            test_vertex([4.0, 2.0]),
            test_vertex([1.0, 2.0]),
        ];
        let simplices = [vec![0, 1, 2], vec![0, 2, 3]];
        TdsBuilder::new(&vertices, &simplices).build().unwrap()
    }

    fn isolated_vertex_tds_3d() -> Tds<(), (), 3> {
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let mut tds = dt.into_triangulation().into_tds();
        tds.insert_vertex_with_mapping(test_vertex([0.5, 0.5, 0.5]))
            .unwrap();
        tds
    }

    fn tds_from_2d_vertices_and_simplices(
        coords: &[[f64; 2]],
        simplices: &[Vec<usize>],
    ) -> Tds<(), (), 2> {
        let vertices: Vec<_> = coords.iter().copied().map(test_vertex).collect();
        TdsBuilder::new(&vertices, simplices).build().unwrap()
    }

    fn unchecked_test_delaunay_from_tds<const D: usize>(
        tds: Tds<(), (), D>,
    ) -> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D> {
        DelaunayTriangulationDraft::assemble_unchecked_for_test(
            tds,
            AdaptiveKernel::new(),
            TopologyGuarantee::Pseudomanifold,
            GlobalTopology::Euclidean,
        )
        .into_unproven_delaunay_for_test()
    }

    fn synthetic_flip_verification_source(message: &str) -> DelaunayVerificationError {
        let _ = message;
        DelaunayVerificationError::from(DelaunayRepairError::PostconditionFailed {
            reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected { simplex_count: 1 }),
        })
    }

    fn randomized_delaunay<const D: usize>(
        base_seed: u64,
    ) -> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        let bounds = CoordinateRange::try_new(-10.0, 10.0).unwrap();
        let points = generate_random_points_in_range_seeded::<D>(D + 8, bounds, base_seed).unwrap();
        let vertices: Vec<_> = points
            .iter()
            .map(|point| test_vertex(*point.coords()))
            .collect();
        DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .unwrap_or_else(|err| {
                panic!("failed to build {D}D fixture for seed {base_seed:#x}: {err:?}")
            })
    }

    fn shared_facet_flip_adversary<const D: usize>() -> Triangulation<AdaptiveKernel<f64>, (), (), D>
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        let dim = u32::try_from(D).unwrap();
        let high_apex_coordinate = 1.1 / f64::from(dim);
        let mut vertices = Vec::with_capacity(D + 2);
        vertices.push(test_vertex([0.0; D]));
        for axis in 0..D {
            let mut coordinates = [0.0; D];
            coordinates[axis] = 1.0;
            vertices.push(test_vertex(coordinates));
        }
        vertices.push(test_vertex([high_apex_coordinate; D]));

        let low_simplex = (0..=D).collect();
        let mut high_simplex: Vec<usize> = (1..=D).collect();
        high_simplex.push(D + 1);
        let simplices = vec![low_simplex, high_simplex];

        DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, &simplices)
            .unwrap()
            .topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .build_triangulation()
            .unwrap()
    }

    fn assert_randomized_full_report_matches_brute_force<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        for seed in [0x483, 0x483_0001, 0x483_0002] {
            let triangulation = randomized_delaunay::<D>(seed);
            assert!(triangulation.verify_via_flip_predicates().is_ok());

            let optimized = triangulation.delaunay_violation_report(None).unwrap();
            let tds = triangulation.into_triangulation().into_tds();
            let brute_force =
                tds_delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None).unwrap();
            assert_eq!(optimized, brute_force);
        }
    }

    fn assert_adversarial_full_report_matches_brute_force<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        let triangulation = shared_facet_flip_adversary::<D>();
        // The origin simplex's sphere contains the high apex. The other
        // center has equal negative coordinates, placing the origin inside.
        let report = triangulation.delaunay_violation_report(None).unwrap();
        assert!(!report.is_valid());
        assert_eq!(report.violating_simplices.len(), 2);
        assert_eq!(report.violation_details.len(), 2);
        let tds = triangulation.tds();
        for (key, simplex) in tds.simplices() {
            let opposite = tds
                .vertices()
                .find(|(v, _)| !simplex.vertices().contains(v))
                .unwrap()
                .0;
            assert!(report.violating_simplices.contains(&key));
            assert!(report.violation_details.iter().any(
                |detail| detail.simplex_key == key && detail.offending_vertex == Some(opposite)
            ));
        }
    }

    macro_rules! generate_full_report_agreement_tests {
        ($dimension:literal) => {
            pastey::paste! {
                #[test]
                fn [<randomized_full_report_matches_brute_force_ $dimension d>]() {
                    assert_randomized_full_report_matches_brute_force::<$dimension>();
                }

                #[test]
                fn [<adversarial_full_report_matches_brute_force_ $dimension d>]() {
                    assert_adversarial_full_report_matches_brute_force::<$dimension>();
                }
            }
        };
    }

    generate_full_report_agreement_tests!(2);
    generate_full_report_agreement_tests!(3);
    generate_full_report_agreement_tests!(4);
    generate_full_report_agreement_tests!(5);

    #[test]
    fn complete_point_set_report_uses_robust_predicates_instead_of_owner_kernel() {
        let source = randomized_delaunay::<2>(0x483_1001);
        assert_eq!(
            source.euclidean_report_domain,
            EuclideanDelaunayReportDomain::CompletePointSet
        );
        let topology_guarantee = source.topology_guarantee();
        let global_topology = source.global_topology();
        let source_tds = source.into_triangulation().into_tds();

        let mut triangulation = DelaunayTriangulationDraft::assemble_unchecked_for_test(
            source_tds,
            PanickingKernel,
            topology_guarantee,
            global_topology,
        )
        .into_unproven_delaunay_for_test();
        triangulation.euclidean_report_domain = EuclideanDelaunayReportDomain::CompletePointSet;

        let report = triangulation.delaunay_violation_report(None).unwrap();
        let tds = triangulation.into_triangulation().into_tds();
        let brute_force =
            tds_delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None).unwrap();
        assert_eq!(report, brute_force);
    }

    #[test]
    fn failed_complete_point_set_certificate_falls_back_to_global_report() {
        let triangulation = shared_facet_flip_adversary::<2>();
        let mut triangulation = DelaunayTriangulationDraft::from_triangulation(triangulation)
            .into_unproven_delaunay_for_test();
        triangulation.euclidean_report_domain = EuclideanDelaunayReportDomain::CompletePointSet;

        let report = triangulation.delaunay_violation_report(None).unwrap();
        let tds = triangulation.into_triangulation().into_tds();
        let brute_force =
            tds_delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None).unwrap();
        assert!(!report.is_valid());
        assert_eq!(report, brute_force);
    }

    #[test]
    fn unproven_connectivity_bypasses_local_certificate() {
        let tds = tds_from_2d_vertices_and_simplices(
            &[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.25, 0.25]],
            &[vec![0, 1, 2]],
        );
        assert!(verify_complete_euclidean_tds_via_robust_flip_predicates(&tds).is_ok());

        let triangulation = DelaunayTriangulationDraft::assemble_unchecked_for_test(
            tds,
            PanickingKernel,
            TopologyGuarantee::Pseudomanifold,
            GlobalTopology::Euclidean,
        )
        .into_unproven_delaunay_for_test();
        assert_eq!(
            triangulation.euclidean_report_domain,
            EuclideanDelaunayReportDomain::Unproven
        );

        assert_matches!(
            triangulation.is_valid_delaunay(),
            Err(DelaunayTriangulationValidationError::VerificationFailed { source })
                if matches!(
                    source.as_ref(),
                    DelaunayVerificationError::EmptyCircumsphere { source }
                        if matches!(
                            source.as_ref(),
                            DelaunayValidationError::DelaunayViolation { .. }
                        )
                )
        );

        let report = triangulation.delaunay_violation_report(None).unwrap();
        let tds = triangulation.into_triangulation().into_tds();
        let brute_force =
            tds_delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None).unwrap();
        assert!(!report.is_valid());
        assert_eq!(report, brute_force);
    }

    #[test]
    fn complete_point_set_nonflippable_pyramid_matches_global_report() {
        let vertices = [
            test_vertex([-1.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, -0.5, 0.0]),
        ];
        let simplices = [vec![0, 1, 2, 3], vec![0, 2, 1, 4]];
        let tri =
            DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, &simplices)
                .unwrap()
                .build_triangulation()
                .unwrap();
        tri.validate_realization().unwrap();
        let mut dt =
            DelaunayTriangulationDraft::from_triangulation(tri).into_unproven_delaunay_for_test();
        // The two tetrahedra cover the convex hull of all five vertices.
        // This is the geometric precondition for the optimized certificate.
        dt.euclidean_report_domain = EuclideanDelaunayReportDomain::CompletePointSet;

        // Independent analytic witness: ABCD's circumsphere is the unit sphere;
        // E is strictly inside it, despite coplanarity of the proposed ABDE.
        let global =
            tds_delaunay_violation_report(&dt.tri.tds, &dt.global_topology(), None).unwrap();
        assert!(!global.is_valid());
        assert_eq!(dt.delaunay_violation_report(None).unwrap(), global);
        assert!(dt.is_valid_delaunay().is_err());
        assert!(dt.delaunay_report().is_err());
    }

    #[test]
    fn flip_predicate_certificate_cannot_publish_euclidean_topology() {
        let vertices = [
            test_vertex([0.0, 0.0]),
            test_vertex([1.0, 0.0]),
            test_vertex([0.0, 1.0]),
        ];
        let triangulation = DelaunayTriangulationBuilder::new(&vertices)
            .build_triangulation()
            .unwrap();

        verify_tds_via_flip_predicates_assuming_connected(
            &triangulation.tds,
            &triangulation.kernel,
            triangulation.global_topology,
        )
        .unwrap();
        let flip_certificate = DelaunayLevelFiveCertificate::for_triangulation(
            &triangulation,
            DelaunayLevelFiveEvidence::FlipPredicates,
        );
        assert!(!flip_certificate.applies_to(&triangulation));

        let publication_certificate = certify_level_five_for_refinement(&triangulation).unwrap();
        assert!(publication_certificate.applies_to(&triangulation));
    }

    #[test]
    fn validation_cadence_maps_optional_every() {
        assert_eq!(
            ValidationCadence::from_optional_every(None),
            ValidationCadence::Never
        );
        assert_eq!(
            ValidationCadence::from_optional_every(Some(0)),
            ValidationCadence::Never
        );
        assert_eq!(
            ValidationCadence::from_optional_every(Some(128)),
            ValidationCadence::EveryN(NonZeroUsize::new(128).unwrap())
        );
    }

    #[test]
    fn validation_cadence_should_validate_on_multiples() {
        let cadence = ValidationCadence::EveryN(NonZeroUsize::new(64).unwrap());

        assert!(!cadence.should_validate(0));
        assert!(!cadence.should_validate(63));
        assert!(cadence.should_validate(64));
        assert!(!cadence.should_validate(65));
        assert!(cadence.should_validate(128));
        assert!(!ValidationCadence::Never.should_validate(64));
    }

    #[test]
    fn verification_failed_display_includes_context() {
        let err = DelaunayTriangulationValidationError::VerificationFailed {
            source: synthetic_flip_verification_source(
                "flip predicate detected non-Delaunay facet",
            )
            .into(),
        };
        let msg = err.to_string();

        assert!(
            msg.contains("Delaunay verification failed"),
            "Display should contain prefix: {msg}"
        );
        assert!(
            msg.contains("repair pass disconnected the triangulation"),
            "Display should contain inner message: {msg}"
        );
        let DelaunayTriangulationValidationError::VerificationFailed { source } = &err else {
            panic!("expected typed flip-predicate verification source, got {err:?}");
        };
        assert_matches!(
            source.as_ref(),
            DelaunayVerificationError::FlipPredicates { source }
                if matches!(
                    source.as_ref(),
                    DelaunayRepairError::PostconditionFailed { .. }
                )
        );
    }

    #[test]
    fn verification_error_kind_covers_empty_circumsphere_source() {
        let simplex_key = SimplexKey::default();
        let source = DelaunayVerificationError::from(DelaunayValidationError::DelaunayViolation {
            simplex_key,
            simplex_vertices: Box::default(),
            offending_vertex: None,
            neighbor_simplices: Box::default(),
        });

        assert_eq!(
            DelaunayVerificationErrorKind::from(&source),
            DelaunayVerificationErrorKind::EmptyCircumsphere,
        );
        assert!(source.to_string().contains("empty-circumsphere"));
        let DelaunayVerificationError::EmptyCircumsphere { source } = source else {
            panic!("expected empty-circumsphere source");
        };
        assert_matches!(
            source.as_ref(),
            DelaunayValidationError::DelaunayViolation {
                simplex_key: actual,
                ..
            } if *actual == simplex_key
        );
    }

    #[test]
    fn repair_operation_failed_preserves_source() {
        let source = DelaunayRepairError::NonConvergent {
            max_flips: 7,
            diagnostics: Box::new(DelaunayRepairDiagnostics {
                facets_checked: 3,
                flips_performed: 7,
                max_queue_len: 5,
                ambiguous_predicates: 0,
                ambiguous_predicate_samples: Vec::new(),
                predicate_failures: 0,
                cycle_detections: 0,
                cycle_signature_samples: Vec::new(),
                attempt: 1,
                queue_order: RepairQueueOrder::Fifo,
            }),
        };
        let err = DelaunayTriangulationValidationError::RepairOperationFailed {
            operation: DelaunayRepairOperation::VertexRemoval,
            source: Box::new(source),
        };

        let msg = err.to_string();
        assert!(msg.contains("vertex removal"));
        match &err {
            DelaunayTriangulationValidationError::RepairOperationFailed {
                operation: DelaunayRepairOperation::VertexRemoval,
                source,
            } if matches!(
                source.as_ref(),
                DelaunayRepairError::NonConvergent { max_flips: 7, .. }
            ) => {}
            other => panic!("expected typed vertex-removal repair source, got {other:?}"),
        }
        let chained = err
            .source()
            .expect("typed repair failure should expose source error")
            .to_string();
        assert!(chained.contains("failed to converge after 7 flips"));
    }

    #[test]
    fn tds_variant_display_delegates_to_source() {
        let inner = TdsError::InconsistentDataStructure {
            message: "broken link".to_string(),
        };
        let err = DelaunayTriangulationValidationError::from(inner);

        assert!(err.to_string().contains("broken link"));
    }

    #[test]
    fn triangulation_variant_display_delegates_to_source() {
        let inner = TriangulationValidationError::IsolatedVertex {
            vertex_key: VertexKey::from(KeyData::from_ffi(1)),
            vertex_uuid: Uuid::nil(),
        };
        let err = DelaunayTriangulationValidationError::from(inner);

        assert!(err.to_string().contains("Isolated vertex"));
    }

    #[test]
    fn try_from_tds_rejects_non_delaunay_connectivity() {
        init_tracing();
        let tds = non_delaunay_quad_tds();

        let err = DelaunayTriangulation::try_restore_from_tds_with_topology_context(
            tds,
            AdaptiveKernel::new(),
            TopologyGuarantee::DEFAULT,
            GlobalTopology::DEFAULT,
        )
        .expect_err("checked TDS reconstruction must reject non-Delaunay connectivity");

        let failure = match err {
            DelaunayTdsRestorationError::Delaunay { failure } => failure,
            other => panic!("expected Level 5 refinement failure, got {other:?}"),
        };
        let (triangulation, reason) = failure.into_parts();
        assert!(matches!(
            reason,
            DelaunayTriangulationValidationError::VerificationFailed { .. }
        ));
        triangulation
            .validate_realization()
            .expect("failed Level 5 refinement must return the valid Levels 1-4 owner");
    }

    #[test]
    fn report_domain_cannot_select_local_level_five_publication() {
        let triangulation = shared_facet_flip_adversary::<2>();
        let mut draft = DelaunayTriangulationDraft::from_triangulation(triangulation);
        draft.set_euclidean_report_domain_for_test(EuclideanDelaunayReportDomain::CompletePointSet);

        let failure = draft
            .try_into_delaunay()
            .expect_err("the adversarial shared facet must fail global Level 5 verification");
        let (triangulation, reason) = failure.into_parts();
        assert_matches!(
            reason,
            DelaunayTriangulationValidationError::VerificationFailed { source }
                if matches!(
                    source.as_ref(),
                    DelaunayVerificationError::EmptyCircumsphere { .. }
                )
        );
        triangulation
            .validate_realization()
            .expect("failed Level 5 promotion must return the valid Levels 1-4 owner");
    }

    #[test]
    fn tds_audit_rejects_structural_corruption_before_proof_consumption() {
        init_tracing();
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let mut tds = dt.into_triangulation().into_tds();

        let vk = tds.vertex_keys().next().unwrap();
        let uuid = tds.vertex(vk).unwrap().uuid();
        tds.remove_vertex_uuid_mapping_for_test(&uuid);

        let err = tds
            .validate()
            .expect_err("the Levels 1–2 owner audit must reject broken UUID mappings");
        assert_matches!(err, TdsError::MappingInconsistency { .. });
    }

    #[test]
    fn try_from_tds_rejects_topology_validation_failure() {
        init_tracing();
        let err = DelaunayTriangulation::try_restore_from_tds_with_topology_context(
            isolated_vertex_tds_3d(),
            AdaptiveKernel::new(),
            TopologyGuarantee::DEFAULT,
            GlobalTopology::DEFAULT,
        )
        .expect_err("checked TDS reconstruction must reject isolated vertices");
        let failure = match err {
            DelaunayTdsRestorationError::Triangulation { failure } => failure,
            other => panic!("expected Levels 3-4 refinement failure, got {other:?}"),
        };
        let (tds, reason) = failure.into_parts();
        assert_matches!(
            reason,
            TriangulationBuilderError::TopologyValidation { source }
                if matches!(
                    source.as_ref(),
                    InvariantError::Triangulation {
                        source: TriangulationValidationError::IsolatedVertex { .. }
                    }
                )
        );
        tds.validate()
            .expect("failed Levels 3-4 refinement must return the valid Levels 1-2 owner");
    }

    #[test]
    fn restoration_reason_preserves_topology_failure_without_owner() {
        let err = DelaunayTriangulation::try_restore_from_tds_with_topology_context(
            isolated_vertex_tds_3d(),
            AdaptiveKernel::new(),
            TopologyGuarantee::DEFAULT,
            GlobalTopology::DEFAULT,
        )
        .expect_err("checked TDS reconstruction must reject isolated vertices");

        assert_matches!(
            err.into_reason(),
            DelaunayTdsRestorationReason::Triangulation {
                source: TriangulationBuilderError::TopologyValidation { source }
            } if matches!(
                source.as_ref(),
                InvariantError::Triangulation {
                    source: TriangulationValidationError::IsolatedVertex { .. }
                }
            )
        );
    }

    #[test]
    fn test_validation_report_ok_for_valid_triangulation() {
        init_tracing();
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];

        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        assert!(dt.validation_report().is_ok());
    }

    #[test]
    fn test_validation_report_returns_mapping_failures_only() {
        init_tracing();
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];

        let mut dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Break UUID↔key mappings: remove one vertex UUID entry.
        let uuid = dt.tri.tds.vertices().next().unwrap().1.uuid();
        dt.tri.tds.remove_vertex_uuid_mapping_for_test(&uuid);

        let report = dt.validation_report().unwrap_err();
        assert!(!report.violations.is_empty());
        assert!(report.violations.iter().all(|v| {
            matches!(
                v.kind,
                InvariantKind::VertexMappings | InvariantKind::SimplexMappings
            )
        }));

        // Early-return on mapping failures: do not add derived invariants.
        assert!(
            report
                .violations
                .iter()
                .all(|v| v.kind != InvariantKind::DelaunayProperty)
        );
    }

    #[test]
    fn test_validation_report_includes_vertex_incidence_violation() {
        init_tracing();
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];

        let mut dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Corrupt a `Vertex::incident_simplex` pointer.
        let vertex_key = dt.tri.tds.vertices().next().unwrap().0;
        dt.tri
            .tds
            .vertex_mut_for_test(vertex_key)
            .unwrap()
            .set_incident_simplex(Some(SimplexKey::default()));

        let report = dt.validation_report().unwrap_err();
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.kind == InvariantKind::VertexIncidence)
        );
    }

    #[test]
    fn validation_report_includes_delaunay_after_realization_violations() {
        init_tracing();
        let tds = tds_from_2d_vertices_and_simplices(
            &[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [1.0, -1.0]],
            &[vec![0, 1, 2], vec![2, 1, 3], vec![3, 2, 4]],
        );
        let dt = unchecked_test_delaunay_from_tds(tds);

        let report = dt.validation_report().unwrap_err();

        assert!(
            report
                .violations
                .iter()
                .any(|v| v.kind == InvariantKind::Realization),
            "expected realization violation in report: {report:?}"
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| v.kind == InvariantKind::DelaunayProperty),
            "expected Delaunay violation in report: {report:?}"
        );
    }

    #[test]
    fn test_dt_validate_maps_tds_error_to_tds_variant() {
        init_tracing();
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let mut dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Break vertex mapping so Level 2 structural validation fails.
        let vk = dt.vertices().next().unwrap().0;
        let uuid = dt.vertex(vk).unwrap().uuid();
        dt.tds_mut_for_repair()
            .remove_vertex_uuid_mapping_for_test(&uuid);

        match dt.validate() {
            Err(DelaunayTriangulationValidationError::Tds { source })
                if matches!(source.as_ref(), TdsError::MappingInconsistency { .. }) => {}
            other => panic!(
                "Expected DelaunayTriangulationValidationError::Tds with MappingInconsistency source, got {other:?}"
            ),
        }
    }

    #[test]
    fn test_dt_validate_maps_topology_error_to_triangulation_variant() {
        init_tracing();
        let vertices = [
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let mut dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Add an isolated vertex so Level 3 (topology) fails.
        let _ = dt
            .tds_mut_for_repair()
            .insert_vertex_with_mapping(test_vertex([0.5, 0.5, 0.5]))
            .unwrap();

        match dt.validate() {
            Err(DelaunayTriangulationValidationError::Triangulation { source })
                if matches!(
                    source.as_ref(),
                    TriangulationValidationError::IsolatedVertex { .. }
                ) => {}
            other => panic!(
                "Expected DelaunayTriangulationValidationError::Triangulation with IsolatedVertex source, got {other:?}"
            ),
        }
    }
}

#[cfg(test)]
mod summary_tests {
    use super::*;
    use crate::core::algorithms::flips::DelaunayRepairPostconditionFailure;
    use crate::topology::traits::topological_space::TopologyKind;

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
    fn delaunay_validation_error_kind_from_error_preserves_all_variants() {
        let cases = [
            (
                DelaunayTriangulationValidationError::from(TdsError::InconsistentDataStructure {
                    message: "dangling simplex".to_string(),
                }),
                DelaunayValidationErrorKind::Tds,
            ),
            (
                DelaunayTriangulationValidationError::from(
                    TriangulationValidationError::Disconnected { simplex_count: 2 },
                ),
                DelaunayValidationErrorKind::Triangulation,
            ),
            (
                DelaunayTriangulationValidationError::Realization {
                    source: Box::new(
                        TriangulationRealizationValidationError::UnsupportedTopology {
                            topology: TopologyKind::Hyperbolic,
                            dimension: 2,
                        },
                    ),
                },
                DelaunayValidationErrorKind::Realization,
            ),
            (
                synthetic_delaunay_verification_error(),
                DelaunayValidationErrorKind::VerificationFailed,
            ),
            (
                DelaunayTriangulationValidationError::RepairOperationFailed {
                    operation: DelaunayRepairOperation::VertexRemoval,
                    source: Box::new(DelaunayRepairError::PostconditionFailed {
                        reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected {
                            simplex_count: 1,
                        }),
                    }),
                },
                DelaunayValidationErrorKind::RepairOperationFailed,
            ),
        ];

        for (source, expected) in cases {
            assert_eq!(DelaunayValidationErrorKind::from(&source), expected);
        }
    }
}
