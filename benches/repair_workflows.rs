//! A triangular bipyramid admits two tetrahedralizations. Moving the lower
//! apex across the upper tetrahedron's circumsphere reverses the required flip.

#![forbid(unsafe_code)]

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use delaunay::prelude::construction::{DelaunayTriangulationBuilder, Vertex};
use delaunay::prelude::delaunayize::{DelaunayRefinementBuilder, RefinementError};
use delaunay::prelude::geometry::{AdaptiveKernel, Point, RobustKernel};
use delaunay::prelude::triangulation::Triangulation;
use std::hint::black_box;
use uuid::Uuid;

#[path = "common/bench_utils.rs"]
pub mod bench_utils;
use bench_utils::OrAbort;

type Bipyramid = Triangulation<AdaptiveKernel<f64>, (), (), 3>;

/// Start with a valid realization that needs a flip so repair cannot exit immediately.
fn fixture(z: f64, simplices: &[Vec<usize>]) -> Bipyramid {
    let vertices: Vec<Vertex<(), 3>> = [
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0.25, 0.25, 1.],
        [0.25, 0.25, z],
    ]
    .into_iter()
    .enumerate()
    .map(|(i, p)| {
        let id = Uuid::from_u128(
            0x0000_0000_0000_4000_8000_0000_0000_0000 | u128::try_from(i).or_abort(),
        );
        Vertex::try_new_with_uuid(Point::try_new(p).or_abort(), id, None).or_abort()
    })
    .collect();
    let tri = DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, simplices)
        .or_abort()
        .build_triangulation()
        .or_abort();
    tri.validate_realization().or_abort();
    assert!(!tri.delaunay_violation_report(None).or_abort().is_valid());
    tri
}

/// Place the apex on opposite sides of the sphere to exercise both 2–3 and 3–2 flips.
fn repair(c: &mut Criterion) {
    // The upper circumsphere intersects the apex line at z = 1 and z = -3/8.
    let two = fixture(-0.125, &[vec![0, 1, 2, 3], vec![0, 2, 1, 4]]);
    let three = fixture(-1., &[vec![0, 1, 3, 4], vec![1, 2, 3, 4], vec![2, 0, 3, 4]]);
    let mut group = c.benchmark_group("repair/bipyramid_3d");
    let handles = |tri: &Bipyramid| {
        tri.ridge_handles()
            .map(OrAbort::or_abort)
            .map(black_box)
            .count()
    };
    assert_eq!(handles(&three), 18);
    group.bench_function("handles", |b| b.iter(|| handles(black_box(&three))));
    let refine = |tri| {
        DelaunayRefinementBuilder::new(tri)
            .repair_by_flips()
            .build()
            .map_err(RefinementError::into_reason)
            .or_abort()
    };
    for (name, before, expected) in [("two_to_three", two, 3), ("three_to_two", three, 2)] {
        let result = refine(before.clone());
        assert_eq!(result.outcome.delaunay_repair.flips_performed, 1);
        assert!(!result.outcome.used_fallback_rebuild);
        assert_eq!(result.triangulation.number_of_simplices(), expected);
        result.triangulation.validate().or_abort();
        group.bench_function(name, |b| {
            b.iter_batched(|| before.clone(), refine, BatchSize::SmallInput);
        });
    }
    group.finish();
}

/// The compact T^3 quotient exercises the general oriented facet search.
/// T^2 uses a specialized closed-edge search.
fn periodic(c: &mut Criterion) {
    let vertices: Vec<Vertex<(), 3>> = [
        [0.2, 0.3, 0.4],
        [0.8, 0.1, 0.2],
        [0.5, 0.7, 0.6],
        [0.1, 0.9, 0.3],
        [0.6, 0.4, 0.8],
        [0.3, 0.5, 0.9],
        [0.9, 0.2, 0.6],
    ]
    .into_iter()
    .enumerate()
    .map(|(i, p)| {
        let id = Uuid::from_u128(
            0x0000_0000_0000_4000_8000_0000_0000_0000 | u128::try_from(i).or_abort(),
        );
        Vertex::try_new_with_uuid(Point::try_new(p).or_abort(), id, None).or_abort()
    })
    .collect();
    let build = |sites: &[Vertex<(), 3>]| {
        DelaunayTriangulationBuilder::new(sites)
            .try_toroidal([1.; 3])
            .or_abort()
            .build_with_kernel(&RobustKernel::new())
            .or_abort()
    };
    let quotient = build(&vertices);
    quotient.validate().or_abort();
    assert_eq!(quotient.number_of_vertices(), vertices.len());
    assert_eq!(
        quotient
            .boundary_facets()
            .or_abort()
            .map(OrAbort::or_abort)
            .count(),
        0
    );
    c.bench_function("repair/periodic/t3", |b| {
        b.iter(|| build(black_box(&vertices)));
    });
}

criterion_group!(benches, repair, periodic);
criterion_main!(benches);
