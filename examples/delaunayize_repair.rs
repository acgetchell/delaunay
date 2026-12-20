#![forbid(unsafe_code)]

//! # Delaunay Refinement Repair Example
//!
//! This example demonstrates the flip-repair mode of [`DelaunayRefinementBuilder`], which
//! consumes a Levels 1–4 triangulation and performs bounded flip-based
//! Delaunay repair before Level 5 certification.
//!
//! The workflow has three steps:
//!
//! 1. **Levels 1–4 proof consumption** — accepts the validated
//!    `Triangulation` domain value without repeating its encoded checks.
//! 2. **Delaunay flip repair** — preserves Levels 1–4 transactionally while
//!    restoring the empty-circumsphere property via k=2/k=3 bistellar flips.
//! 3. **Optional fallback rebuild** — rebuilds from the vertex set if flip
//!    repair fails.
//!
//! ## Usage
//!
//! ```bash
//! cargo run --example delaunayize_repair
//! ```

use delaunay::prelude::construction::vertex;
use delaunay::prelude::delaunayize::*;
use delaunay::prelude::geometry::CoordinateConversionError;
use delaunay::prelude::pachner::{FacetError, FlipError, PachnerMove, PachnerMoves};
use delaunay::prelude::validation::{
    DelaunayTriangulationValidationError, DelaunayValidationError, DelaunayVerificationError,
};

#[derive(Debug, thiserror::Error)]
enum DelaunayizeRepairExampleError {
    #[error(transparent)]
    Construction(#[from] DelaunayTriangulationConstructionError),
    #[error(transparent)]
    Delaunayize(#[from] DelaunayizeError),
    #[error(transparent)]
    Validation(#[from] DelaunayTriangulationValidationError),
    #[error(transparent)]
    Facet(#[from] FacetError),
    #[error(transparent)]
    Flip(#[from] FlipError),
    #[error(transparent)]
    CoordinateConversion(#[from] CoordinateConversionError),
    #[error("the triangulated quadrilateral has no interior edge")]
    MissingInteriorEdge,
    #[error("the flipped diagonal unexpectedly passed the empty-circle check")]
    UnexpectedCertification,
}

#[expect(
    clippy::result_large_err,
    reason = "example preserves the crate's typed repair errors instead of erasing them"
)]
fn main() -> Result<(), DelaunayizeRepairExampleError> {
    println!("============================================================");
    println!("Delaunayize-by-Flips Repair Workflow");
    println!("============================================================\n");

    already_delaunay_3d()?;
    println!("\n------------------------------------------------------------\n");
    already_delaunay_4d()?;
    println!("\n------------------------------------------------------------\n");
    flip_then_repair_2d()?;
    println!("\n------------------------------------------------------------\n");
    custom_config_2d()?;

    println!("\n============================================================");
    println!("Example completed successfully!");
    println!("============================================================");
    Ok(())
}

/// A 3D triangulation that is already Delaunay — delaunayize is a no-op.
#[expect(
    clippy::result_large_err,
    reason = "example preserves the crate's typed repair errors instead of erasing them"
)]
fn already_delaunay_3d() -> Result<(), DelaunayizeRepairExampleError> {
    println!("1. Already-Delaunay 3D triangulation (no-op)");
    println!("--------------------------------------------\n");

    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
        vertex![0.5, 0.5, 0.5]?,
    ];
    let dt: DelaunayTriangulation<_, (), (), 3> =
        DelaunayTriangulationBuilder::new(&vertices).build()?;

    println!(
        "  Built 3D triangulation: {} vertices, {} simplices",
        dt.number_of_vertices(),
        dt.number_of_simplices()
    );

    let result = DelaunayRefinementBuilder::new(dt.into_triangulation())
        .repair_by_flips()
        .build()
        .map_err(RefinementError::into_reason)?;
    print_outcome(&result.outcome);

    result.triangulation.validate()?;
    println!("  ✓ Full validation (Levels 1–5) passed");
    Ok(())
}

/// A 4D triangulation — shows the workflow is dimension-generic.
#[expect(
    clippy::result_large_err,
    reason = "example preserves the crate's typed repair errors instead of erasing them"
)]
fn already_delaunay_4d() -> Result<(), DelaunayizeRepairExampleError> {
    println!("2. Already-Delaunay 4D triangulation (no-op)");
    println!("--------------------------------------------\n");

    let vertices = vec![
        vertex![0.0, 0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0, 0.0]?,
        vertex![0.0, 0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 0.0, 1.0]?,
    ];
    let dt: DelaunayTriangulation<_, (), (), 4> =
        DelaunayTriangulationBuilder::new(&vertices).build()?;

    println!(
        "  Built 4D triangulation: {} vertices, {} simplices",
        dt.number_of_vertices(),
        dt.number_of_simplices()
    );

    let result = DelaunayRefinementBuilder::new(dt.into_triangulation())
        .repair_by_flips()
        .build()
        .map_err(RefinementError::into_reason)?;
    print_outcome(&result.outcome);

    result.triangulation.validate()?;
    println!("  ✓ Full validation (Levels 1–5) passed");
    Ok(())
}

/// Apply a k=2 flip in 2D to break the Delaunay property, then repair.
///
/// The convex quadrilateral has one interior edge. After its flip, the
/// circle through the first three points has center (2, 1) and squared
/// radius 5. The last point lies strictly inside at squared distance 2.
#[expect(
    clippy::result_large_err,
    reason = "example preserves the crate's typed repair errors instead of erasing them"
)]
fn flip_then_repair_2d() -> Result<(), DelaunayizeRepairExampleError> {
    println!("3. Flip breaks Delaunay in 2D → delaunayize restores it");
    println!("-------------------------------------------------------\n");

    let vertices = vec![
        vertex![0.0, 0.0]?,
        vertex![4.0, 0.0]?,
        vertex![4.0, 2.0]?,
        vertex![1.0, 2.0]?,
    ];
    let dt: DelaunayTriangulation<_, (), (), 2> =
        DelaunayTriangulationBuilder::new(&vertices).build()?;

    println!(
        "  Initial: {} vertices, {} simplices",
        dt.number_of_vertices(),
        dt.number_of_simplices()
    );
    dt.validate()?;
    println!("  ✓ Initially Delaunay");

    // Topology-changing primitives require an explicit demotion to the
    // Levels 1–4 owner.
    let mut tri = dt.into_triangulation();
    let (key, slot) = tri
        .simplices()
        .find_map(|(key, simplex)| {
            let slot = simplex
                .neighbors()?
                .position(|neighbor| neighbor.is_some())?;
            Some((key, u8::try_from(slot).ok()?))
        })
        .ok_or(DelaunayizeRepairExampleError::MissingInteriorEdge)?;
    let facet = tri.facet_handle(key, slot)?;
    let applied = tri
        .propose_pachner(PachnerMove::K2 { facet })?
        .attempt_on(&mut tri)?;
    assert_eq!(applied.new_simplices.len(), 2);

    let Err(failure) = DelaunayRefinementBuilder::new(tri).build() else {
        return Err(DelaunayizeRepairExampleError::UnexpectedCertification);
    };
    let (tri, reason) = failure.into_parts();
    if let DelaunayTriangulationValidationError::VerificationFailed { source } = &reason
        && let DelaunayVerificationError::EmptyCircumsphere { source } = source.as_ref()
        && matches!(
            source.as_ref(),
            DelaunayValidationError::DelaunayViolation { .. }
        )
    {
        println!("  Applied k=2 flip and confirmed a Delaunay violation ({source})");
    } else {
        return Err(reason.into());
    }

    // Repair the exact owner returned by the failed refinement.
    let result = DelaunayRefinementBuilder::new(tri)
        .repair_by_flips()
        .build()
        .map_err(RefinementError::into_reason)?;
    print_outcome(&result.outcome);

    result.triangulation.validate()?;
    println!("  ✓ Delaunay property restored");
    Ok(())
}

/// Custom configuration with an explicit flip budget and fallback enabled.
#[expect(
    clippy::result_large_err,
    reason = "example preserves the crate's typed repair errors instead of erasing them"
)]
fn custom_config_2d() -> Result<(), DelaunayizeRepairExampleError> {
    println!("4. Custom configuration (2D, fallback enabled)");
    println!("----------------------------------------------\n");

    let vertices = vec![
        vertex![0.0, 0.0]?,
        vertex![1.0, 0.0]?,
        vertex![0.0, 1.0]?,
        vertex![1.0, 1.0]?,
        vertex![0.5, 0.5]?,
    ];
    let dt: DelaunayTriangulation<_, (), (), 2> =
        DelaunayTriangulationBuilder::new(&vertices).build()?;

    println!("  Config: max_flips=100, fallback=true");

    let result = DelaunayRefinementBuilder::new(dt.into_triangulation())
        .repair_by_flips()
        .max_flips(100)
        .fallback_rebuild(true)
        .build()
        .map_err(RefinementError::into_reason)?;
    print_outcome(&result.outcome);

    result.triangulation.validate()?;
    println!(
        "  ✓ Valid 2D triangulation: {} vertices, {} simplices",
        result.triangulation.number_of_vertices(),
        result.triangulation.number_of_simplices(),
    );
    Ok(())
}

fn print_outcome(outcome: &DelaunayizeOutcome) {
    println!(
        "  Delaunay repair: facets_checked={}, flips_performed={}",
        outcome.delaunay_repair.facets_checked, outcome.delaunay_repair.flips_performed,
    );
    println!("  Fallback rebuild used: {}", outcome.used_fallback_rebuild);
}
