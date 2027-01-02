#![forbid(unsafe_code)]

//! Capacity checks shared by the two Euclidean point-generation commands.

use delaunay::prelude::{construction::Vertex, geometry::Point};

use std::{
    alloc::{Layout, LayoutError},
    num::NonZeroUsize,
};

/// The requested count would overflow a point or vertex buffer's layout.
#[derive(Debug, thiserror::Error)]
#[error("Cannot reserve buffer for {count} points in {dimension}D: {source}")]
pub struct VertexCapacityError {
    count: NonZeroUsize,
    dimension: usize,
    #[source]
    source: LayoutError,
}

/// Check both arrays without allocating. Available memory is checked at runtime.
pub fn check_vertex_capacity<const D: usize>(
    count: NonZeroUsize,
) -> Result<(), VertexCapacityError> {
    Layout::array::<Point<D>>(count.get())
        .and_then(|_| Layout::array::<Vertex<(), D>>(count.get()))
        .map(|_| ())
        .map_err(|source| VertexCapacityError {
            count,
            dimension: D,
            source,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_capacity_can_overflow_even_when_the_points_fit() {
        let count =
            NonZeroUsize::new(isize::MAX as usize / size_of::<Vertex<(), 3>>() + 1).unwrap();
        assert!(Layout::array::<Point<3>>(count.get()).is_ok());
        let error = check_vertex_capacity::<3>(count).unwrap_err();
        assert_eq!(error.count, count);
        assert_eq!(error.dimension, 3);
    }
}
