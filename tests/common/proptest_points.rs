//! Dimension-generic point generation with suite-specific coordinate distributions.

#![forbid(unsafe_code)]

use delaunay::prelude::geometry::Point;
use proptest::prelude::*;

/// Draw each axis independently from the supplied finite coordinate strategy.
pub fn finite_point<const D: usize>(
    coordinate: impl Strategy<Value = f64>,
) -> impl Strategy<Value = Point<D>> {
    prop::array::uniform::<_, D>(coordinate)
        .prop_map(|coords| Point::try_new(coords).expect("finite point coordinates"))
}
