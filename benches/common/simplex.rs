//! Deterministic point fixtures for public geometry and triangulation benchmarks.

#![forbid(unsafe_code)]

use crate::bench_utils::OrAbort;
use delaunay::prelude::geometry::Point;

/// Abort setup if a fixture supplies a non-finite coordinate.
pub fn finite_point<const D: usize>(coords: [f64; D]) -> Point<D> {
    Point::try_new(coords).or_abort()
}

/// Keep the origin first, followed by the unit vectors in axis order.
pub fn standard_simplex<const D: usize>() -> Vec<Point<D>> {
    let mut points = Vec::with_capacity(D + 1);
    points.push(finite_point([0.0; D]));
    for axis in 0..D {
        let mut coords = [0.0; D];
        coords[axis] = 1.0;
        points.push(finite_point(coords));
    }
    points
}
