//! Boundary enumeration on large 3D fixtures and hull snapshots in 2D through 6D.
//! Manual diagnostics; excluded from the curated release-signal experiment.

#![forbid(unsafe_code)]

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use delaunay::prelude::construction::DelaunayTriangulationBuilder;
use delaunay::prelude::geometry::{AdaptiveKernel, ExactPredicates};
use delaunay::prelude::query::ConvexHull;
use std::{hint::black_box, sync::OnceLock};
#[path = "common/bench_utils.rs"]
pub mod bench_utils;
#[path = "common/profiling_fixtures.rs"]
pub mod profiling_fixtures;
use bench_utils::OrAbort;
use profiling_fixtures::{
    PointDistribution, bench_time, benchmark_seed, criterion_config, gen_points, is_dev_mode,
    validated_fixture, vertices_from_points,
};

/// Isolates the cost of copying and certifying all facets of a validated triangulation.
fn bench_snapshot<const D: usize>(c: &mut Criterion, count: usize)
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let mut group = c.benchmark_group("hull_snapshot");
    group.measurement_time(bench_time(5));
    let fixture = OnceLock::new();
    let prepare = || {
        let dt = validated_fixture::<D>(count, benchmark_seed());
        let expected = dt
            .boundary_facets()
            .or_abort()
            .try_fold(0_usize, |n, facet| facet.map(|_| n + 1))
            .or_abort();
        let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).or_abort();
        assert!(expected > D);
        assert_eq!(hull.number_of_facets(), expected);
        assert!(hull.facets().all(|facet| facet.vertices().len() == D));
        dt
    };
    group.bench_function(BenchmarkId::new(format!("{D}d"), count), |b| {
        let tri = fixture.get_or_init(prepare).as_triangulation();
        b.iter(|| ConvexHull::try_from_triangulation(black_box(tri)).or_abort());
    });
    group.finish();
}

/// Shares validated immutable geometry across the selected read-only operations.
fn bench_hull_queries(c: &mut Criterion) {
    let count = if is_dev_mode() { 3_000 } else { 10_000 };
    bench_snapshot::<2>(c, 100);
    bench_snapshot::<3>(c, 40);
    bench_snapshot::<4>(c, 20);
    bench_snapshot::<5>(c, 12);
    bench_snapshot::<6>(c, 9);

    let fixture = OnceLock::new();
    let mut group = c.benchmark_group("algorithmic_bottlenecks");
    group.measurement_time(bench_time(15));
    let prepare = || {
        let points = gen_points::<3>(count, PointDistribution::Random, benchmark_seed());
        let vertices = vertices_from_points(&points);
        let dt = DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .or_abort();
        assert_eq!(dt.number_of_vertices(), count);
        dt.validate().or_abort();
        dt
    };
    group.bench_function(BenchmarkId::new("boundary_facets_3d", count), |b| {
        let dt = fixture.get_or_init(prepare);
        let expected = dt
            .boundary_facets()
            .or_abort()
            .collect::<Result<Vec<_>, _>>()
            .or_abort()
            .len();
        assert!(expected > 0);
        b.iter(|| {
            black_box(
                dt.boundary_facets()
                    .or_abort()
                    .try_fold(0_usize, |n, facet| facet.map(|_| n + 1))
                    .or_abort(),
            )
        });
    });
    group.bench_function(BenchmarkId::new("convex_hull_3d", count), |b| {
        let dt = fixture.get_or_init(prepare);
        let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).or_abort();
        black_box(hull.facets().count());
        b.iter(|| {
            black_box(
                ConvexHull::try_from_triangulation(black_box(dt.as_triangulation())).or_abort(),
            )
        });
    });
    group.finish();
}

criterion_group!(name = benches; config = criterion_config(); targets = bench_hull_queries);
criterion_main!(benches);
