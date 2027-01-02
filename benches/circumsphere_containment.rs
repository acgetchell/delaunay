//! Benchmarks for circumsphere containment algorithms.
//!
//! This benchmark suite compares three public helpers for
//! determining whether a vertex is contained within the circumsphere of a simplex:
//!
//! 1. **`insphere`**: Filtered-exact determinant wrapper with a simplex-vertex shortcut
//! 2. **`insphere_distance`**: Approximate distance method using an explicit circumcenter and tolerance
//! 3. **`insphere_lifted`**: The same filtered-exact engine, with orientation checks and different errors
//!
//! Agreement between the exact wrappers is supplementary shared-core evidence.
//! The distance method has a different correctness contract; timings and
//! workload-specific conclusions are recorded in `PERFORMANCE_RESULTS.md`.
//!
//! The benchmarks include:
//! - Random query tests with multiple vertices
//! - Tests across different dimensions (2D, 3D, 4D, 5D)
//! - Edge case tests with boundary and distant vertices
//! - Numerical consistency validation within the helpers' supported contracts

#![forbid(unsafe_code)]

use criterion::{Criterion, criterion_group, criterion_main};
use delaunay::prelude::generators::generate_random_points_in_range_seeded;
use delaunay::prelude::geometry::{
    CoordinateRange, InSphere, Point, circumcenter, insphere, insphere_distance, insphere_lifted,
};
use la_stack::{BigRational, RationalMatrix, RationalVector};
use std::{array::from_fn, cmp::Ordering, hint::black_box};

/// Shared benchmark setup error helpers.
#[path = "common/bench_utils.rs"]
pub mod bench_utils;
use bench_utils::{OrAbort, OrAbortWithContext, abort_benchmark};
#[path = "common/simplex.rs"]
mod simplex;
use simplex::{finite_point, standard_simplex};

fn coordinate_range(min: f64, max: f64) -> CoordinateRange<f64> {
    CoordinateRange::try_new(min, max).or_abort()
}

/// Generate a random 3D simplex (tetrahedron) for benchmarking using seeded generation
fn generate_random_simplex_3d(seed: u64) -> Vec<Point<3>> {
    generate_random_points_in_range_seeded(4, coordinate_range(-10.0, 10.0), seed).or_abort()
}

/// Generate a random 3D test point using seeded generation
fn generate_random_test_point_3d(seed: u64) -> Point<3> {
    let points = generate_random_points_in_range_seeded(1, coordinate_range(-5.0, 5.0), seed);
    let points = points.or_abort();
    points
        .into_iter()
        .next()
        .or_abort("expected exactly one test point")
}

/// Recover the affine interpolant of |x|² over the four sites. It exceeds
/// |q|² precisely inside the sphere. This uses a rational solve in absolute
/// coordinates, independent of the relative determinant and the floating LU
/// distance method. The four interpolation equations certify the coefficients.
fn sphere_oracle(simplex: &[Point<3>]) -> impl Fn(&Point<3>) -> InSphere {
    let row = |point: &Point<3>| {
        let [x, y, z] = *point.coords();
        [x, y, z, 1.0].map(|x| BigRational::from_float(x).or_abort("finite sphere coordinate"))
    };
    let squared = |row: &[BigRational; 4]| -> BigRational { row[..3].iter().map(|x| x * x).sum() };
    let matrix = RationalMatrix::<4>::try_from_rows(from_fn(|i| row(&simplex[i]))).or_abort();
    let rhs = RationalVector::try_from_fn(|i| squared(&matrix.as_rows()[i])).or_abort();
    let coefficients = matrix.solve(&rhs).or_abort();
    let classify = move |query: &Point<3>| {
        let q = RationalVector::try_new(row(query)).or_abort();
        match coefficients.dot(&q).cmp(&squared(q.as_array())) {
            Ordering::Greater => InSphere::INSIDE,
            Ordering::Equal => InSphere::BOUNDARY,
            Ordering::Less => InSphere::OUTSIDE,
        }
    };
    for vertex in simplex {
        assert_eq!(classify(vertex), InSphere::BOUNDARY);
    }
    classify
}

/// Require the approximate method to agree on this specific comparison
/// workload. This does not imply exact behavior within its tolerance band.
fn check_query<const D: usize>(simplex: &[Point<D>], query: Point<D>, expected: InSphere) {
    for (name, observed) in [
        ("insphere", insphere(simplex, query).or_abort()),
        (
            "insphere_lifted",
            insphere_lifted(simplex, query).or_abort(),
        ),
        (
            "insphere_distance",
            insphere_distance(simplex, query).or_abort(),
        ),
    ] {
        assert_eq!(
            observed, expected,
            "{D}D {name} at {query:?} for {simplex:?}"
        );
    }
}

/// Benchmark with many random queries
fn benchmark_random_queries(c: &mut Criterion) {
    // Generate a fixed simplex for consistent benchmarking using seeded generation
    let simplex_points = generate_random_simplex_3d(42);

    // Generate many test points using seeded generation for reproducible results
    let test_points =
        generate_random_points_in_range_seeded(1000, coordinate_range(-5.0, 5.0), 123);
    let test_points = test_points.or_abort();
    let classify = sphere_oracle(&simplex_points);
    for query in &test_points {
        check_query(&simplex_points, *query, classify(query));
    }

    c.bench_function("random/insphere_1000_queries", |b| {
        b.iter(|| {
            for test_point in &test_points {
                let result = match insphere(black_box(&simplex_points), black_box(*test_point)) {
                    Ok(value) => value,
                    Err(error) => abort_benchmark(format_args!("insphere query failed: {error}")),
                };
                black_box(result);
            }
        });
    });

    c.bench_function("random/insphere_distance_1000_queries", |b| {
        b.iter(|| {
            for test_point in &test_points {
                let result =
                    match insphere_distance(black_box(&simplex_points), black_box(*test_point)) {
                        Ok(value) => value,
                        Err(error) => {
                            abort_benchmark(format_args!(
                                "insphere_distance query failed: {error}"
                            ));
                        }
                    };
                black_box(result);
            }
        });
    });

    c.bench_function("random/insphere_lifted_1000_queries", |b| {
        b.iter(|| {
            for test_point in &test_points {
                let result =
                    match insphere_lifted(black_box(&simplex_points), black_box(*test_point)) {
                        Ok(value) => value,
                        Err(error) => {
                            abort_benchmark(format_args!("insphere_lifted query failed: {error}"));
                        }
                    };
                black_box(result);
            }
        });
    });
}

/// Macro to reduce duplication in benchmark functions
macro_rules! bench_simplex {
    ($c:ident, $dim:literal, $simplex:expr, $pt:expr) => {{
        // All coordinates lie strictly between zero and one, so sum x(x-1) < 0.
        check_query(&$simplex, $pt, InSphere::INSIDE);
        $c.bench_function(concat!($dim, "d/insphere"), |b| {
            b.iter(|| {
                let result = match insphere(black_box(&$simplex), black_box($pt)) {
                    Ok(value) => value,
                    Err(error) => {
                        abort_benchmark(format_args!("insphere benchmark query failed: {error}"));
                    }
                };
                black_box(result)
            })
        });
        $c.bench_function(concat!($dim, "d/insphere_distance"), |b| {
            b.iter(|| {
                let result = match insphere_distance(black_box(&$simplex), black_box($pt)) {
                    Ok(value) => value,
                    Err(error) => {
                        abort_benchmark(format_args!(
                            "insphere_distance benchmark query failed: {error}"
                        ));
                    }
                };
                black_box(result)
            })
        });
        $c.bench_function(concat!($dim, "d/insphere_lifted"), |b| {
            b.iter(|| {
                let result = match insphere_lifted(black_box(&$simplex), black_box($pt)) {
                    Ok(value) => value,
                    Err(error) => {
                        abort_benchmark(format_args!(
                            "insphere_lifted benchmark query failed: {error}"
                        ));
                    }
                };
                black_box(result)
            })
        });
    }};
}

/// Macro to reduce duplication in edge case benchmarks
macro_rules! bench_edge_case {
    ($c:ident, $dim:literal, $case:literal, $simplex:expr, $pt:expr, $expected:ident) => {{
        check_query(&$simplex, $pt, InSphere::$expected);
        $c.bench_function(
            concat!("edge_cases_", $dim, "d/", $case, "_insphere"),
            |b| {
                b.iter(|| {
                    let result = match insphere(black_box(&$simplex), black_box($pt)) {
                        Ok(value) => value,
                        Err(error) => {
                            abort_benchmark(format_args!(
                                "edge-case insphere benchmark query failed: {error}"
                            ));
                        }
                    };
                    black_box(result)
                })
            },
        );
        $c.bench_function(
            concat!("edge_cases_", $dim, "d/", $case, "_distance"),
            |b| {
                b.iter(|| {
                    let result = match insphere_distance(black_box(&$simplex), black_box($pt)) {
                        Ok(value) => value,
                        Err(error) => {
                            abort_benchmark(format_args!(
                                "edge-case insphere_distance benchmark query failed: {error}"
                            ));
                        }
                    };
                    black_box(result)
                })
            },
        );
        $c.bench_function(concat!("edge_cases_", $dim, "d/", $case, "_lifted"), |b| {
            b.iter(|| {
                let result = match insphere_lifted(black_box(&$simplex), black_box($pt)) {
                    Ok(value) => value,
                    Err(error) => {
                        abort_benchmark(format_args!(
                            "edge-case insphere_lifted benchmark query failed: {error}"
                        ));
                    }
                };
                black_box(result)
            })
        });
    }};
}

/// Benchmark with different simplex sizes (2D, 3D, 4D, 5D)
fn benchmark_different_dimensions(c: &mut Criterion) {
    // 2D case - triangle in 2D space
    let simplex_2d = standard_simplex::<2>();
    let test_point_2d = finite_point([0.3, 0.3]);
    bench_simplex!(c, 2, simplex_2d, test_point_2d);

    // 3D case - tetrahedron in 3D space
    let simplex_3d = standard_simplex::<3>();
    let test_point_3d = finite_point([0.25, 0.25, 0.25]);
    bench_simplex!(c, 3, simplex_3d, test_point_3d);

    // 4D case - 4-simplex in 4D space
    let simplex_4d = standard_simplex::<4>();
    let test_point_4d = finite_point([0.2, 0.2, 0.2, 0.2]);
    bench_simplex!(c, 4, simplex_4d, test_point_4d);

    // 5D case - 5-simplex in 5D space
    let simplex_5d = standard_simplex::<5>();
    let test_point_5d = finite_point([0.16, 0.16, 0.16, 0.16, 0.16]);
    bench_simplex!(c, 5, simplex_5d, test_point_5d);
}

/// Benchmark edge cases (points on boundary, far away, near-boundary, etc.) across all dimensions
fn benchmark_edge_cases(c: &mut Criterion) {
    // The standard simplex has power sum x(x - 1). It vanishes at the
    // origin, is positive for the far points and equals eps(eps - 1)
    // for the near queries displaced along one axis.
    // 2D edge cases - triangle
    let simplex_2d = standard_simplex::<2>();
    let boundary_point_2d = simplex_2d[0]; // Point on boundary
    let far_point_2d = finite_point([1000.0, 1000.0]);
    let eps = 1e-9;
    let near_boundary_2d = finite_point([eps, 0.0]);
    bench_edge_case!(
        c,
        2,
        "boundary_point",
        simplex_2d,
        boundary_point_2d,
        BOUNDARY
    );
    bench_edge_case!(c, 2, "far_point", simplex_2d, far_point_2d, OUTSIDE);
    bench_edge_case!(c, 2, "near_boundary", simplex_2d, near_boundary_2d, INSIDE);

    // 3D edge cases - tetrahedron
    let simplex_3d = standard_simplex::<3>();
    let boundary_point_3d = simplex_3d[0]; // Point on boundary
    let far_point_3d = finite_point([1000.0, 1000.0, 1000.0]);
    let near_boundary_3d = finite_point([eps, 0.0, 0.0]);
    bench_edge_case!(
        c,
        3,
        "boundary_point",
        simplex_3d,
        boundary_point_3d,
        BOUNDARY
    );
    bench_edge_case!(c, 3, "far_point", simplex_3d, far_point_3d, OUTSIDE);
    bench_edge_case!(c, 3, "near_boundary", simplex_3d, near_boundary_3d, INSIDE);

    // 4D edge cases - 4-simplex
    let simplex_4d = standard_simplex::<4>();
    let boundary_point_4d = simplex_4d[0]; // Point on boundary
    let far_point_4d = finite_point([1000.0, 1000.0, 1000.0, 1000.0]);
    let near_boundary_4d = finite_point([eps, 0.0, 0.0, 0.0]);
    bench_edge_case!(
        c,
        4,
        "boundary_point",
        simplex_4d,
        boundary_point_4d,
        BOUNDARY
    );
    bench_edge_case!(c, 4, "far_point", simplex_4d, far_point_4d, OUTSIDE);
    bench_edge_case!(c, 4, "near_boundary", simplex_4d, near_boundary_4d, INSIDE);

    // 5D edge cases - 5-simplex
    let simplex_5d = standard_simplex::<5>();
    let boundary_point_5d = simplex_5d[0]; // Point on boundary
    let far_point_5d = finite_point([1000.0, 1000.0, 1000.0, 1000.0, 1000.0]);
    let near_boundary_5d = finite_point([eps, 0.0, 0.0, 0.0, 0.0]);
    bench_edge_case!(
        c,
        5,
        "boundary_point",
        simplex_5d,
        boundary_point_5d,
        BOUNDARY
    );
    bench_edge_case!(c, 5, "far_point", simplex_5d, far_point_5d, OUTSIDE);
    bench_edge_case!(c, 5, "near_boundary", simplex_5d, near_boundary_5d, INSIDE);
}

/// Benchmark circumcenter's regular LU path and numerical-singularity exact fallback.
fn benchmark_circumcenter_solve_paths(c: &mut Criterion) {
    let regular = standard_simplex::<3>();
    let near_singular = vec![
        finite_point([0.0, 0.0, 0.0]),
        finite_point([1.0, 0.0, 0.0]),
        finite_point([0.0, 1.0, 0.0]),
        finite_point([0.5, 0.5, 1.0e-14]),
    ];

    // Validate both fixtures before timing. A successful `circumcenter` call
    // returns a finite-by-construction `Point`.
    let h = near_singular[3].coords()[2];
    for (simplex, z) in [(&regular, 0.5), (&near_singular, h / 2.0 - 0.25 / h)] {
        let center = circumcenter(simplex).or_abort();
        for (&actual, expected) in center.coords().iter().zip([0.5, 0.5, z]) {
            assert!(
                (actual - expected).abs() <= 16.0 * f64::EPSILON * expected.abs().max(1.0),
                "circumcenter preflight failed for {simplex:?}: {center:?}"
            );
        }
    }

    let mut group = c.benchmark_group("circumcenter/solve_path");
    group.bench_function("regular_lu_3d", |b| {
        b.iter(|| black_box(circumcenter(black_box(&regular)).or_abort()));
    });
    group.bench_function("near_singular_exact_fallback_3d", |b| {
        b.iter(|| black_box(circumcenter(black_box(&near_singular)).or_abort()));
    });
    group.finish();
}

/// Validate that every compared method succeeds and returns the same classification.
fn numerical_consistency_test() {
    const TOTAL_CASES: u64 = 1000;
    println!("\n=== Numerical Consistency Test ===");

    for i in 0..TOTAL_CASES {
        let simplex_points = generate_random_simplex_3d(1000 + i);
        let test_point = generate_random_test_point_3d(2000 + i);

        let classify = sphere_oracle(&simplex_points);
        check_query(&simplex_points, test_point, classify(&test_point));
    }

    println!("All three methods agreed for all {TOTAL_CASES} numerical consistency cases.");
}

/// Main benchmark function that runs consistency test before benchmarks
fn benchmark_with_consistency_check(c: &mut Criterion) {
    // Run consistency test first
    numerical_consistency_test();

    // Then run benchmarks
    benchmark_random_queries(c);
    benchmark_different_dimensions(c);
    benchmark_edge_cases(c);
    benchmark_circumcenter_solve_paths(c);
}

criterion_group!(benches, benchmark_with_consistency_check);
criterion_main!(benches);
