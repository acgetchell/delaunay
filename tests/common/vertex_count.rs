//! Exact coordinate counts for filtering property-test inputs before construction.

#![forbid(unsafe_code)]

use delaunay::prelude::construction::Vertex;
use delaunay::prelude::geometry::Point;
use std::collections::HashSet;

/// Count exact coordinate bit patterns before construction, including signed zeros.
pub fn unique_vertex_count<const D: usize>(vertices: &[Vertex<(), D>]) -> usize {
    unique_point_count(vertices.iter().map(Vertex::point))
}

/// Count coordinate bit patterns without allocating a separate key for each point.
pub fn unique_point_count<'a, const D: usize>(
    points: impl IntoIterator<Item = &'a Point<D>>,
) -> usize {
    points
        .into_iter()
        .map(coordinate_bits)
        .collect::<HashSet<_>>()
        .len()
}

/// Exact identity for these fixtures includes the sign of zero.
pub fn coordinate_bits<const D: usize>(point: &Point<D>) -> [u64; D] {
    point.coords().map(f64::to_bits)
}
