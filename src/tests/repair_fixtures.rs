//! Typed repair failures shared by insertion, deletion and validation tests.

#![forbid(unsafe_code)]

use crate::core::algorithms::flips::{
    DelaunayRepairDiagnostics, DelaunayRepairError, DelaunayRepairPostconditionFailure,
    RepairQueueOrder,
};
use crate::validation::{DelaunayTriangulationValidationError, DelaunayVerificationError};

/// Distinct counters and samples expose field mix-ups in summaries.
#[must_use]
pub(crate) fn sample_repair_diagnostics() -> DelaunayRepairDiagnostics {
    DelaunayRepairDiagnostics {
        facets_checked: 7,
        flips_performed: 3,
        max_queue_len: 5,
        ambiguous_predicates: 2,
        ambiguous_predicate_samples: vec![11, 13],
        predicate_failures: 1,
        cycle_detections: 4,
        cycle_signature_samples: vec![17, 19],
        attempt: 2,
        queue_order: RepairQueueOrder::Lifo,
    }
}

/// Nonconvergence before any work completes on the specified FIFO attempt.
#[must_use]
pub(crate) fn synthetic_nonconvergent_error(
    max_flips: usize,
    attempt: usize,
) -> DelaunayRepairError {
    DelaunayRepairError::NonConvergent {
        max_flips,
        diagnostics: Box::new(DelaunayRepairDiagnostics {
            facets_checked: 0,
            flips_performed: 0,
            max_queue_len: 0,
            ambiguous_predicates: 0,
            ambiguous_predicate_samples: Vec::new(),
            predicate_failures: 0,
            cycle_detections: 0,
            cycle_signature_samples: Vec::new(),
            attempt,
            queue_order: RepairQueueOrder::Fifo,
        }),
    }
}

/// A disconnected postcondition failure wrapped as a verification error.
#[must_use]
pub(crate) fn synthetic_delaunay_verification_error() -> DelaunayTriangulationValidationError {
    DelaunayTriangulationValidationError::VerificationFailed {
        source: DelaunayVerificationError::from(DelaunayRepairError::PostconditionFailed {
            reason: Box::new(DelaunayRepairPostconditionFailure::Disconnected { simplex_count: 1 }),
        })
        .into(),
    }
}
