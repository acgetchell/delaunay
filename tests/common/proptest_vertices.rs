//! Vertex strategies for construction properties.

#![forbid(unsafe_code)]

#[path = "proptest_points.rs"]
mod proptest_points;

use delaunay::prelude::construction::Vertex;
use delaunay::vertices_from_points;
use proptest::prelude::*;
use proptest_points::finite_point;
use std::ops::RangeInclusive;

/// Bounded coordinates for suites that allow shrinking through zero.
pub fn finite_coordinate() -> impl Strategy<Value = f64> {
    (-100.0..100.0).prop_filter("must be finite", |x: &f64| x.is_finite())
}

/// Build the points before assigning vertex identities, retaining duplicates.
pub fn finite_vertices<const D: usize>(
    size: RangeInclusive<usize>,
) -> impl Strategy<Value = Vec<Vertex<(), D>>> {
    let point = finite_point::<D>(finite_coordinate());
    prop::collection::vec(point, size).prop_map(|points| vertices_from_points(&points))
}
