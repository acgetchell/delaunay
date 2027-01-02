//! Shared geometry for properties that require full-dimensional simplices.

#![forbid(unsafe_code)]

use delaunay::prelude::geometry::Point;
use proptest::strategy::Strategy;

/// Generates non-degenerate simplex edges by construction for properties that
/// require a circumcenter or circumradius.
pub fn well_conditioned_edge_length() -> impl Strategy<Value = f64> {
    0.25_f64..50.0
}

/// Builds a full-dimensional simplex whose domain validity follows directly
/// from the positive generated side lengths.
pub fn axis_aligned_simplex<const D: usize>(
    base: [f64; D],
    side_lengths: [f64; D],
) -> Vec<Point<D>> {
    let mut simplex = Vec::with_capacity(D + 1);
    simplex.push(Point::try_new(base).expect("finite point coordinates"));
    for (axis, side_length) in side_lengths.iter().copied().enumerate() {
        let mut coords = base;
        coords[axis] += side_length;
        simplex.push(Point::try_new(coords).expect("finite point coordinates"));
    }
    simplex
}
