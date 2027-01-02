//! Independent, first-occurrence duplicate selection for construction tests.

#![forbid(unsafe_code)]

use delaunay::prelude::construction::{ConstructionOptions, DedupPolicy, Vertex};
use la_stack::BigRational;
use std::collections::HashSet;
use uuid::Uuid;

const DUPLICATE_CLOUD_EPSILON: f64 = 1e-6;

/// Apply the same strict radius to the construction and the independent oracle.
pub fn duplicate_cloud_options() -> ConstructionOptions {
    ConstructionOptions::default()
        .with_dedup_policy(DedupPolicy::try_epsilon(DUPLICATE_CLOUD_EPSILON).unwrap())
}

/// First occurrence wins before insertion ordering. Check every retained
/// point independently of the construction grid.
pub fn expected_duplicate_cloud_ids<const D: usize>(vertices: &[Vertex<(), D>]) -> HashSet<Uuid> {
    let exact = |x| BigRational::from_float(x).expect("finite duplicate-cloud input");
    let epsilon_squared = exact(DUPLICATE_CLOUD_EPSILON).pow(2);
    let mut kept: Vec<([BigRational; D], Uuid)> = Vec::new();
    for vertex in vertices {
        let coords = vertex.point().coords().map(exact);
        if kept.iter().all(|(other, _)| {
            coords
                .iter()
                .zip(other)
                .map(|(x, y)| (x - y).pow(2))
                .sum::<BigRational>()
                >= epsilon_squared
        }) {
            kept.push((coords, vertex.uuid()));
        }
    }
    kept.into_iter().map(|(_, id)| id).collect()
}
