#![forbid(unsafe_code)]

//! Microbenchmark for `core::hint::cold_path` adoption in geometric predicates.
//!
//! This benchmark exercises the Stage-1 interval filters of the [`insphere`] /
//! [`insphere_lifted`] predicates in 2D–5D. The orientation predicate they both
//! invoke always uses exact integers in 5D. A secondary centered-query
//! group retains its historical `near_boundary` benchmark
//! identifier for saved-baseline compatibility, but it does not independently
//! establish Stage-2 entry. The `exact_fallback` group uses known cospherical
//! points and validates their boundary classification before timing, so it is
//! the correctness-certified Stage-2 signal for 2D-5D.
//!
//! ## Stage anatomy
//!
//! Orientation uses a determinant error bound through D = 4, followed by an
//! exact integer determinant (direct expansion through matrix order 4, then
//! Bareiss elimination); D = 5–6 goes directly to exact orientation. In-sphere
//! uses outward-rounded intervals through D = 6, followed by an exact
//! rational determinant. Both stages subtract the first simplex vertex
//! from the other vertices and the query. The query supplies the final row.
//! Non-finite or unrepresentable intermediates return typed errors.
//!
//! Well-separated inputs can pass the in-sphere interval filter even in 5D.
//! The
//! `near_boundary` group samples a small cube around the standard simplex's
//! circumsphere center. It measures a distinct centered-query workload, not a
//! proven Stage-2 workload.
//!
//! ## Usage
//!
//! ```bash
//! cargo bench --profile perf --bench cold_path_predicates
//! ```
//!
//! To save a baseline before applying `cold_path()` and compare afterwards:
//!
//! ```bash
//! cargo bench --profile perf --bench cold_path_predicates -- --save-baseline pre
//! # (edit src/geometry/predicates.rs)
//! cargo bench --profile perf --bench cold_path_predicates -- --baseline pre
//! ```

#[cfg(feature = "count-allocations")]
use allocation_counter::measure;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group,
    criterion_main, measurement::WallTime,
};
use delaunay::prelude::generators::generate_random_points_in_range_seeded;
use delaunay::prelude::geometry::{
    AdaptiveKernel, CoordinateRange, InSphere, Kernel, Point, RobustKernel, insphere,
    insphere_lifted, robust_insphere, sos_insphere_sign, sos_orientation_sign,
};
use std::hint::black_box;

/// Shared benchmark setup error helpers.
#[path = "common/bench_utils.rs"]
pub mod bench_utils;
use bench_utils::{OrAbort, abort_benchmark};
#[path = "common/simplex.rs"]
mod simplex;
use simplex::{finite_point, standard_simplex};

fn coordinate_range(min: f64, max: f64) -> CoordinateRange<f64> {
    CoordinateRange::try_new(min, max).or_abort()
}

/// Deterministic seed for query-point generation in the hot path.
const HOT_SEED: u64 = 0xC01D_BEEF_0000_CAFE_u64;
/// Deterministic seed for query-point generation in the centered-query group.
const CENTERED_QUERY_SEED: u64 = 0x0000_0000_0000_BEEF_u64;
/// Number of queries per hot-path benchmark.  Keep above the size where
/// per-iteration overhead dominates so Stage-1 improvements are visible.
const HOT_QUERIES: usize = 10_000;
/// Number of queries per centered-query benchmark.
const CENTERED_QUERIES: usize = 1_000;

/// D+1 co-hyperplanar points that require symbolic orientation resolution.
fn degenerate_orientation_points<const D: usize>() -> Vec<Point<D>> {
    let mut points = Vec::with_capacity(D + 1);
    points.push(finite_point([0.0; D]));
    for axis in 0..D.saturating_sub(1) {
        let mut coordinates = [0.0; D];
        coordinates[axis] = 1.0;
        points.push(finite_point(coordinates));
    }
    let mut barycenter = [0.0; D];
    barycenter[..D.saturating_sub(1)].fill(0.5);
    points.push(finite_point(barycenter));
    points
}

/// Check the seeded queries against the unit simplex's circumsphere before timing.
///
/// The squared distance to the center minus the squared radius is Σ xᵢ(xᵢ − 1).
/// Each term has magnitude at most 110 here. The exclusion band around zero
/// exceeds the rounding error of five such terms.
fn hot_queries<const D: usize>(simplex: &[Point<D>]) -> Vec<Point<D>> {
    let queries = generate_random_points_in_range_seeded(
        HOT_QUERIES,
        coordinate_range(-10.0, 10.0),
        HOT_SEED,
    )
    .or_abort();
    for (index, query) in queries.iter().enumerate() {
        let power: f64 = query.coords().iter().map(|&x| x * (x - 1.0)).sum();
        let expected = if power < -1e-9 {
            InSphere::INSIDE
        } else if power > 1e-9 {
            InSphere::OUTSIDE
        } else {
            abort_benchmark(format_args!(
                "{D}D hot query {index} is too close to the sphere"
            ))
        };
        if insphere(simplex, *query).or_abort() != expected
            || insphere_lifted(simplex, *query).or_abort() != expected
        {
            abort_benchmark(format_args!("{D}D hot query {index} must be {expected}"));
        }
    }
    queries
}

/// Generate centered query points for dimension `D`.
///
/// Uses a narrow range around the standard simplex's circumsphere center. For
/// the standard simplex this cube lies well inside the circumsphere, so this
/// fixture must not be used as evidence that Stage 2 is exercised.
fn centered_queries<const D: usize>(simplex: &[Point<D>]) -> Vec<Point<D>> {
    // Centered on the circumsphere center of the standard simplex. Preserve the
    // existing distribution so saved performance baselines remain comparable.
    let queries = generate_random_points_in_range_seeded(
        CENTERED_QUERIES,
        coordinate_range(0.40, 0.60),
        CENTERED_QUERY_SEED,
    )
    .or_abort();
    // Every term x(x-1) is negative throughout this cube.
    for &query in &queries {
        assert_eq!(insphere(simplex, query).or_abort(), InSphere::INSIDE);
        assert_eq!(insphere_lifted(simplex, query).or_abort(), InSphere::INSIDE);
    }
    queries
}

/// Run `insphere` across `queries` against `simplex`, black-boxing each result.
fn run_insphere<const D: usize>(simplex: &[Point<D>], queries: &[Point<D>]) {
    for q in queries {
        let result = match insphere(black_box(simplex), black_box(*q)) {
            Ok(value) => value,
            Err(error) => abort_benchmark(format_args!("insphere query failed: {error}")),
        };
        black_box(result);
    }
}

/// Run `insphere_lifted` across `queries` against `simplex`, black-boxing each result.
fn run_insphere_lifted<const D: usize>(simplex: &[Point<D>], queries: &[Point<D>]) {
    for q in queries {
        let result = match insphere_lifted(black_box(simplex), black_box(*q)) {
            Ok(value) => value,
            Err(error) => abort_benchmark(format_args!("insphere_lifted query failed: {error}")),
        };
        black_box(result);
    }
}

/// Benchmark a known cospherical query that forces exact sign resolution.
fn bench_exact_fallback_case<const D: usize>(group: &mut BenchmarkGroup<'_, WallTime>) {
    let simplex = standard_simplex::<D>();
    let boundary = finite_point([1.0; D]);

    let insphere_result = insphere(&simplex, boundary).or_abort();
    let lifted_result = insphere_lifted(&simplex, boundary).or_abort();
    if insphere_result != InSphere::BOUNDARY || lifted_result != InSphere::BOUNDARY {
        abort_benchmark(format_args!(
            "{D}D exact-fallback fixture must be cospherical: insphere={insphere_result}, lifted={lifted_result}"
        ));
    }

    group.bench_function(format!("insphere_{D}d"), |b| {
        b.iter(|| {
            let result = insphere(black_box(&simplex), black_box(boundary)).or_abort();
            black_box(result)
        });
    });
    group.bench_function(format!("insphere_lifted_{D}d"), |b| {
        b.iter(|| {
            let result = insphere_lifted(black_box(&simplex), black_box(boundary)).or_abort();
            black_box(result)
        });
    });
}

/// Benchmark correctness-certified Stage-2 exact fallback in 2D-5D.
fn bench_exact_fallback(c: &mut Criterion) {
    let mut group = c.benchmark_group("predicates/exact_fallback");
    bench_exact_fallback_case::<2>(&mut group);
    bench_exact_fallback_case::<3>(&mut group);
    bench_exact_fallback_case::<4>(&mut group);
    bench_exact_fallback_case::<5>(&mut group);
    group.finish();
}

/// Exercise both kernel conventions and the degenerate-orientation branch.
fn kernel_case<const D: usize>(group: &mut BenchmarkGroup<'_, WallTime>) {
    let simplex = standard_simplex::<D>();
    let center = finite_point([0.5; D]);
    let adaptive = AdaptiveKernel::<f64>::new();
    let robust = RobustKernel::<f64>::new();
    let degenerate = degenerate_orientation_points::<D>();
    assert_eq!(adaptive.in_sphere(&simplex, &center).or_abort(), 1);
    assert_eq!(robust.in_sphere(&simplex, &center).or_abort(), 1);
    assert_eq!(
        robust_insphere(&degenerate, &center).or_abort(),
        InSphere::BOUNDARY
    );
    group.bench_function(format!("adaptive_{D}d"), |b| {
        b.iter(|| {
            adaptive
                .in_sphere(black_box(&simplex), black_box(&center))
                .or_abort()
        });
    });
    group.bench_function(format!("robust_{D}d"), |b| {
        b.iter(|| {
            robust
                .in_sphere(black_box(&simplex), black_box(&center))
                .or_abort()
        });
    });
    group.bench_function(format!("degenerate_{D}d"), |b| {
        b.iter(|| robust_insphere(black_box(&degenerate), black_box(&center)).or_abort());
    });
}

/// Above the exact dispatch limit the robust predicate uses the distance fallback.
fn bench_kernels(c: &mut Criterion) {
    let mut group = c.benchmark_group("predicates/kernels");
    kernel_case::<2>(&mut group);
    kernel_case::<3>(&mut group);
    kernel_case::<4>(&mut group);
    kernel_case::<5>(&mut group);
    let simplex = standard_simplex::<7>();
    let center = finite_point([0.5; 7]);
    assert_eq!(
        robust_insphere(&simplex, &center).or_abort(),
        InSphere::INSIDE
    );
    group.bench_function("distance_7d", |b| {
        b.iter(|| robust_insphere(black_box(&simplex), black_box(&center)).or_abort());
    });
    group.finish();
}

/// Benchmark complete degenerate `SoS` expansion and preflight every fixture.
fn bench_sos_degenerate_case<const D: usize>(group: &mut BenchmarkGroup<'_, WallTime>) {
    let orientation_points = degenerate_orientation_points::<D>();
    let simplex = standard_simplex::<D>();
    let cospherical = finite_point([1.0; D]);

    let orientation_sign = sos_orientation_sign(&orientation_points).or_abort();
    let insphere_sign = sos_insphere_sign(&simplex, &cospherical).or_abort();
    if !matches!(orientation_sign, -1 | 1) || !matches!(insphere_sign, -1 | 1) {
        abort_benchmark(format_args!(
            "{D}D SoS fixtures must resolve to nonzero signs: orientation={orientation_sign}, insphere={insphere_sign}"
        ));
    }

    #[cfg(feature = "count-allocations")]
    {
        let orientation_allocations = measure(|| {
            black_box(sos_orientation_sign(black_box(&orientation_points)).or_abort());
        });
        let insphere_allocations = measure(|| {
            black_box(sos_insphere_sign(black_box(&simplex), black_box(&cospherical)).or_abort());
        });
        println!(
            "predicates/sos_degenerate/orientation_{D}d: allocations={}, bytes={}",
            orientation_allocations.count_total, orientation_allocations.bytes_total
        );
        println!(
            "predicates/sos_degenerate/insphere_{D}d: allocations={}, bytes={}",
            insphere_allocations.count_total, insphere_allocations.bytes_total
        );
    }

    group.bench_function(format!("orientation_{D}d"), |b| {
        b.iter(|| black_box(sos_orientation_sign(black_box(&orientation_points)).or_abort()));
    });
    group.bench_function(format!("insphere_{D}d"), |b| {
        b.iter(|| {
            black_box(sos_insphere_sign(black_box(&simplex), black_box(&cospherical)).or_abort())
        });
    });
}

/// Benchmark exact `SoS` degeneracy handling through the supported D=6 boundary.
fn bench_sos_degenerate(c: &mut Criterion) {
    let mut group = c.benchmark_group("predicates/sos_degenerate");
    group.sample_size(10);
    group.sampling_mode(SamplingMode::Flat);
    bench_sos_degenerate_case::<2>(&mut group);
    bench_sos_degenerate_case::<3>(&mut group);
    bench_sos_degenerate_case::<4>(&mut group);
    bench_sos_degenerate_case::<5>(&mut group);
    bench_sos_degenerate_case::<6>(&mut group);
    group.finish();
}

/// Benchmark the Stage-1 hot path for `insphere` and `insphere_lifted`.
fn bench_hot_path(c: &mut Criterion) {
    let mut group = c.benchmark_group("predicates/hot");
    group.throughput(Throughput::Elements(HOT_QUERIES as u64));

    // 2D
    {
        let simplex = standard_simplex::<2>();
        let queries = hot_queries(&simplex);
        group.bench_with_input(
            BenchmarkId::new("insphere_2d", HOT_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere(black_box(&simplex), black_box(&queries)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("insphere_lifted_2d", HOT_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere_lifted(black_box(&simplex), black_box(&queries)));
            },
        );
    }

    // 3D
    {
        let simplex = standard_simplex::<3>();
        let queries = hot_queries(&simplex);
        group.bench_with_input(
            BenchmarkId::new("insphere_3d", HOT_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere(black_box(&simplex), black_box(&queries)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("insphere_lifted_3d", HOT_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere_lifted(black_box(&simplex), black_box(&queries)));
            },
        );
    }

    // 4D
    {
        let simplex = standard_simplex::<4>();
        let queries = hot_queries(&simplex);
        group.bench_with_input(
            BenchmarkId::new("insphere_4d", HOT_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere(black_box(&simplex), black_box(&queries)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("insphere_lifted_4d", HOT_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere_lifted(black_box(&simplex), black_box(&queries)));
            },
        );
    }

    // In 5D, la-stack uses exact orientation. The separate in-sphere interval
    // filter can still certify well-separated queries.
    {
        let simplex = standard_simplex::<5>();
        let queries = hot_queries(&simplex);
        group.bench_with_input(
            BenchmarkId::new("insphere_5d", HOT_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere(black_box(&simplex), black_box(&queries)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("insphere_lifted_5d", HOT_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere_lifted(black_box(&simplex), black_box(&queries)));
            },
        );
    }

    group.finish();
}

/// Benchmark the historical `near_boundary` centered-query workload (2D–4D).
fn bench_centered_queries(c: &mut Criterion) {
    let mut group = c.benchmark_group("predicates/near_boundary");
    group.throughput(Throughput::Elements(CENTERED_QUERIES as u64));

    {
        let simplex = standard_simplex::<2>();
        let queries = centered_queries(&simplex);
        group.bench_with_input(
            BenchmarkId::new("insphere_2d", CENTERED_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere(black_box(&simplex), black_box(&queries)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("insphere_lifted_2d", CENTERED_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere_lifted(black_box(&simplex), black_box(&queries)));
            },
        );
    }

    {
        let simplex = standard_simplex::<3>();
        let queries = centered_queries(&simplex);
        group.bench_with_input(
            BenchmarkId::new("insphere_3d", CENTERED_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere(black_box(&simplex), black_box(&queries)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("insphere_lifted_3d", CENTERED_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere_lifted(black_box(&simplex), black_box(&queries)));
            },
        );
    }

    {
        let simplex = standard_simplex::<4>();
        let queries = centered_queries(&simplex);
        group.bench_with_input(
            BenchmarkId::new("insphere_4d", CENTERED_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere(black_box(&simplex), black_box(&queries)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("insphere_lifted_4d", CENTERED_QUERIES),
            &(),
            |b, ()| {
                b.iter(|| run_insphere_lifted(black_box(&simplex), black_box(&queries)));
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_hot_path,
    bench_centered_queries,
    bench_exact_fallback,
    bench_kernels,
    bench_sos_degenerate
);
criterion_main!(benches);
