//! Throughput evidence for scientific checkpoint manifest and wire serialization.

#![forbid(unsafe_code)]

use criterion::{
    BatchSize, BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main,
    measurement::WallTime,
};
use delaunay::prelude::checkpoint::DelaunayCheckpoint;
use delaunay::prelude::construction::{
    DelaunayTriangulation, DelaunayTriangulationBuilder, Vertex,
};
use delaunay::prelude::geometry::AdaptiveKernel;
use delaunay::prelude::tds::DataSerde;
use serde_json::{from_slice, to_vec};
use std::hint::black_box;

#[path = "common/bench_utils.rs"]
pub mod bench_utils;
use bench_utils::{OrAbort, OrAbortWithContext};

fn representative_triangulation<T: Clone>(
    mut payload: impl FnMut(u32) -> T,
) -> DelaunayTriangulation<AdaptiveKernel<f64>, T, T, 2> {
    let mut vertices = Vec::with_capacity(64);
    for row in 0_u32..8 {
        for column in 0_u32..8 {
            let jitter = f64::from((row * 17 + column * 31) % 11) * 1.0e-4;
            vertices.push(
                Vertex::try_new_with_data(
                    [f64::from(column) + jitter, f64::from(row) - jitter],
                    payload(row * 8 + column),
                )
                .or_abort(),
            );
        }
    }
    let mut triangulation = DelaunayTriangulationBuilder::new(&vertices)
        .simplex_data_type::<T>()
        .build()
        .or_abort();
    triangulation.fill_simplex_data(|_, simplex| {
        payload(u32::try_from(simplex.number_of_vertices()).or_abort())
    });
    triangulation
}

/// Verify each fixture before timing writes. Only the scalar case measures restoration.
fn register_checkpoint<T: Clone + DataSerde>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    prefix: &str,
    payload: impl FnMut(u32) -> T,
) {
    let triangulation = representative_triangulation(payload);
    let checkpoint_json = to_vec(&triangulation).or_abort();
    let expected_manifest = triangulation.checkpoint_manifest().or_abort();
    let checkpoint: DelaunayCheckpoint<T, T, 2> = from_slice(&checkpoint_json).or_abort();
    let restored = checkpoint
        .try_into_delaunay_with_kernel(AdaptiveKernel::new())
        .or_abort();
    assert_eq!(restored.checkpoint_manifest().or_abort(), expected_manifest);
    restored.validate().or_abort();
    restored
        .simplices()
        .next()
        .or_abort("restored checkpoint benchmark must contain a simplex");

    group.bench_function(format!("{prefix}manifest"), |bencher| {
        bencher.iter_batched(
            || (),
            |()| black_box(triangulation.checkpoint_manifest()).or_abort(),
            BatchSize::LargeInput,
        );
    });
    group.bench_function(format!("{prefix}json"), |bencher| {
        bencher.iter_batched(
            || (),
            |()| black_box(to_vec(black_box(&triangulation))).or_abort(),
            BatchSize::LargeInput,
        );
    });
    if !prefix.is_empty() {
        return;
    }
    group.bench_function("json_load", |bencher| {
        bencher.iter_batched(
            || (),
            |()| {
                let checkpoint: DelaunayCheckpoint<T, T, 2> =
                    from_slice(black_box(&checkpoint_json)).or_abort();
                black_box(
                    checkpoint
                        .try_into_delaunay_with_kernel(AdaptiveKernel::new())
                        .or_abort(),
                )
            },
            BatchSize::LargeInput,
        );
    });
}

fn checkpoint_benches(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("checkpoint_serialization/64_vertices");
    group.throughput(Throughput::Elements(64));
    register_checkpoint(&mut group, "", |value| value);
    // A small block of sensor readings exercises nested sequences on each entity.
    register_checkpoint(&mut group, "nested_", |value| [[value; 4]; 8]);
    group.finish();
}

criterion_group!(benches, checkpoint_benches);
criterion_main!(benches);
