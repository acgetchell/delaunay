//! Large-scale Delaunay construction in 2D–5D.
//!
//! Manual diagnostics extracted from `profiling_suite`; excluded from release signals.
//! Fixtures are initialized inside selected Criterion callbacks, before timing.

#![forbid(unsafe_code)]

use criterion::{BatchSize, Criterion, Throughput, criterion_group};
use delaunay::prelude::geometry::{AdaptiveKernel, ExactPredicates};
use std::{env, hint::black_box, sync::OnceLock};
#[path = "common/bench_utils.rs"]
pub mod bench_utils;
#[cfg(feature = "count-calls")]
#[path = "common/call_profile.rs"]
mod call_profile;
#[path = "common/diagnostic_args.rs"]
mod diagnostic_args;
use bench_utils::{OrAbort, abort_benchmark};
use diagnostic_args::Diagnostic;
#[path = "common/profiling_fixtures.rs"]
pub mod profiling_fixtures;
use profiling_fixtures::{
    bench_time, construct_triangulation, criterion_config, generated_points_in_range, scale_cases,
    seed_for_case, validated_fixture, vertices_from_points, wide_bounds,
};

/// Benchmark triangulation construction time for one dimension/count pair.
fn bench_construction<const D: usize>(c: &mut Criterion, dimension_name: &str, n_points: usize)
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let bench_name = format!("construction/{dimension_name}/{n_points}v");
    let mut group = c.benchmark_group(&bench_name);
    group.throughput(Throughput::Elements(n_points as u64));
    group.measurement_time(bench_time(5));

    let seed = seed_for_case::<D>(n_points);

    if (D == 4 && n_points >= 5000) || D == 5 {
        group.sample_size(10);
        group.measurement_time(bench_time(120));
    }

    let preflight = OnceLock::new();
    group.bench_function("construct", |b| {
        // The same seeded input must succeed and preserve all five layers.
        preflight.get_or_init(|| {
            black_box(validated_fixture::<D>(n_points, seed));
        });
        b.iter_batched_ref(
            || {
                let points = generated_points_in_range::<D>(n_points, wide_bounds(), seed);
                vertices_from_points(&points)
            },
            |vertices| {
                let dt = construct_triangulation::<D>(black_box(vertices.as_slice()), seed);
                black_box(dt)
            },
            BatchSize::LargeInput,
        );
    });

    group.finish();
}

/// Registers only large-scale construction, without query or validation fixtures.
fn bench_scaling(c: &mut Criterion) {
    scale_cases!(c, bench_construction);
}

criterion_group!(name = benches; config = criterion_config(); targets = bench_scaling);

/// Keep call counts independent of Criterion's adaptive iteration count.
fn main() {
    match Diagnostic::parse(env::args_os().skip(1)).or_abort() {
        #[cfg(feature = "count-calls")]
        Some(Diagnostic::CallProfile(dimension)) => return call_profile::run(dimension),
        #[cfg(not(feature = "count-calls"))]
        Some(Diagnostic::CallProfile(_)) => {
            abort_benchmark("--count-calls requires --features count-calls")
        }
        Some(Diagnostic::Construction { .. }) => {
            abort_benchmark("use ci_performance_suite for construction diagnostics")
        }
        None => {}
    }
    benches();
    Criterion::default().configure_from_args().final_summary();
}
