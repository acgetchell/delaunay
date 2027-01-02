//! Recognize the same geometric degeneracy through direct and retried construction.

#![forbid(unsafe_code)]

use delaunay::construction::DelaunayConstructionRetryFailure;
use delaunay::prelude::construction::{
    DelaunayConstructionFailure, DelaunayTriangulationConstructionError,
};

/// Return whether construction failed with a direct geometric degeneracy error.
const fn is_geometric_degeneracy_error(error: &DelaunayTriangulationConstructionError) -> bool {
    matches!(
        error,
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::GeometricDegeneracy { .. }
        }
    )
}

/// Accept direct degeneracy failures and retry exhaustion wrapping that same typed source.
pub fn is_geometric_degeneracy_or_retry_exhausted(
    error: &DelaunayTriangulationConstructionError,
) -> bool {
    match error {
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::ShuffledRetryExhausted { source, .. },
        } => matches!(
            source.as_ref(),
            DelaunayConstructionRetryFailure::Construction { source }
                if is_geometric_degeneracy_error(source)
        ),
        other => is_geometric_degeneracy_error(other),
    }
}
