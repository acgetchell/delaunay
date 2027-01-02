//! Repeatable planar sites and the seven-vertex T² benchmark fixture.

#![forbid(unsafe_code)]

use crate::bench_utils::OrAbort;
use delaunay::prelude::construction::{
    DelaunayTriangulation, DelaunayTriangulationBuilder, Vertex,
};
use delaunay::prelude::geometry::{AdaptiveKernel, Point};
use uuid::Uuid;

/// Give each site a repeatable identity independent of its coordinates.
pub fn site(id: u128, point: [f64; 2]) -> Vertex<(), 2> {
    let uuid = Uuid::from_u128(0x0000_0000_0000_4000_8000_0000_0000_0000 | id);
    Vertex::try_new_with_uuid(Point::try_new(point).or_abort(), uuid, None).or_abort()
}

/// Keep the same periodic input for construction, validation and link queries.
pub fn t2_sites() -> Vec<Vertex<(), 2>> {
    (1_u32..=7)
        .map(|i| {
            let x = f64::from(i);
            site(
                u128::from(i),
                [
                    0.9_f64.mul_add((x * 0.618_033_988_749_894_8).fract(), 0.05),
                    0.9_f64.mul_add((x * 0.414_213_562_373_095_03).fract(), 0.05),
                ],
            )
        })
        .collect()
}

/// Build the quotient. Each caller validates its untimed reference mesh.
pub fn torus(sites: &[Vertex<(), 2>]) -> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 2> {
    DelaunayTriangulationBuilder::new(sites)
        .try_toroidal([1.0; 2])
        .or_abort()
        .build()
        .or_abort()
}
