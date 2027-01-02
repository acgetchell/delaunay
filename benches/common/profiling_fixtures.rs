//! Deterministic fixtures and configuration shared by manual diagnostic targets.

#![forbid(unsafe_code)]

use crate::bench_utils::{OrAbort, OrAbortWithContext, parse_setting, setting};
use criterion::Criterion;
use delaunay::prelude::construction::{
    ConstructionOptions, DelaunayTriangulation, RetryPolicy, Vertex,
};
use delaunay::prelude::generators::generate_random_points_in_range_seeded;
use delaunay::prelude::geometry::{AdaptiveKernel, CoordinateRange, ExactPredicates, Point};
pub use delaunay::vertices_from_points;
use std::{
    hint::black_box,
    num::{NonZeroU64, NonZeroUsize},
    sync::OnceLock,
    time::Duration,
};
#[cfg(feature = "bench-logging")]
pub mod benchmark_logging;
#[cfg(feature = "bench-logging")]
use benchmark_logging::{setup_filter, with_setup_logging};

#[path = "workload_settings.rs"]
mod workload_settings;
use workload_settings::{parse_flag, parse_seed};

/// Builds a benchmark point from hard-coded finite coordinates.
#[must_use]
pub fn finite_point<const D: usize>(coords: [f64; D]) -> Point<D> {
    Point::try_new(coords).or_abort()
}

/// Parses benchmark coordinate bounds and aborts if the fixture is invalid.
pub fn coordinate_range(min: f64, max: f64) -> CoordinateRange<f64> {
    CoordinateRange::try_new(min, max).or_abort()
}

/// Returns broad bounds used by general random benchmark point clouds.
pub fn wide_bounds() -> CoordinateRange<f64> {
    coordinate_range(-100.0, 100.0)
}

/// Returns compact bounds used by adversarial benchmark point clouds.
pub fn adversarial_bounds() -> CoordinateRange<f64> {
    coordinate_range(-1.0, 1.0)
}

/// Keep profiling modes opt-in and give every mode flag the same boolean syntax.
fn mode_enabled(name: &str) -> bool {
    parse_setting(name, false, parse_flag)
}

/// Returns whether the diagnostic target should use its development workload.
#[must_use]
pub fn is_dev_mode() -> bool {
    mode_enabled("PROFILING_DEV_MODE")
}

/// Returns whether to include the larger 4D workloads.
#[must_use]
pub fn is_large_scale_mode() -> bool {
    mode_enabled("BENCH_LARGE_SCALE")
}

/// Return the deterministic base seed for random point generation.
pub fn benchmark_seed() -> u64 {
    const DEFAULT_SEED: u64 = 42;
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| parse_setting("DELAUNAY_BENCH_SEED", DEFAULT_SEED, parse_seed))
}

/// Returns the configured retry count, with zero selecting a single attempt.
pub fn benchmark_retry_attempts() -> NonZeroUsize {
    static ATTEMPTS: OnceLock<NonZeroUsize> = OnceLock::new();
    *ATTEMPTS.get_or_init(|| {
        // The documented zero override selects one attempt.
        NonZeroUsize::new(setting("DELAUNAY_BENCH_RETRY_ATTEMPTS", 6)).unwrap_or(NonZeroUsize::MIN)
    })
}

/// Derives a repeatable seed from the base seed, dimension and point count.
#[must_use]
pub fn seed_for_case<const D: usize>(n_points: usize) -> u64 {
    const SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

    let base_seed = benchmark_seed();
    base_seed
        .wrapping_add((n_points as u64).wrapping_mul(SEED_SALT))
        .wrapping_add((D as u64).wrapping_mul(SEED_SALT.rotate_left(17)))
}

/// Configures shuffled retries for the given case seed.
#[must_use]
pub fn construction_options(seed: u64) -> ConstructionOptions {
    ConstructionOptions::default().with_retry_policy(RetryPolicy::Shuffled {
        attempts: benchmark_retry_attempts(),
        base_seed: Some(seed),
    })
}

/// Builds a diagnostic triangulation and aborts the benchmark if construction fails.
#[must_use]
pub fn construct_triangulation<const D: usize>(
    vertices: &[Vertex<(), D>],
    seed: u64,
) -> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    DelaunayTriangulation::builder(vertices)
        .construction_options(construction_options(seed))
        .build()
        .or_abort()
}

/// Certifies immutable diagnostic fixtures before read-only timing begins.
///
/// # Panics
///
/// Panics if the triangulation does not contain the requested number of vertices.
#[must_use]
pub fn validated_fixture<const D: usize>(
    count: usize,
    seed: u64,
) -> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let points = generated_points_in_range::<D>(count, wide_bounds(), seed);
    let vertices = vertices_from_points(&points);
    let dt = construct_triangulation::<D>(&vertices, seed);
    assert_eq!(dt.number_of_vertices(), count);
    dt.validate().or_abort();
    dt
}

/// Generates deterministic benchmark points inside validated bounds.
#[must_use]
pub fn generated_points_in_range<const D: usize>(
    count: usize,
    bounds: CoordinateRange<f64>,
    seed: u64,
) -> Vec<Point<D>> {
    generate_random_points_in_range_seeded::<D>(count, bounds, seed).or_abort()
}

/// Criterion requires a positive measurement duration.
#[must_use]
pub fn bench_time(default_secs: u64) -> Duration {
    Duration::from_secs(setting("BENCH_MEASUREMENT_TIME", default_secs).max(1))
}

/// Input distributions for diagnostic workloads.
#[derive(Debug, Clone, Copy)]
pub enum PointDistribution {
    /// Sample points across the full benchmark coordinate range.
    Random,
    /// Cluster points around a large common offset with small perturbations.
    Adversarial,
}

/// Generates points according to the specified distribution.
#[must_use]
pub fn gen_points<const D: usize>(
    count: usize,
    distribution: PointDistribution,
    seed: u64,
) -> Vec<Point<D>> {
    match distribution {
        PointDistribution::Random => generated_points_in_range(count, wide_bounds(), seed),
        PointDistribution::Adversarial => generated_points_in_range::<D>(
            count,
            adversarial_bounds(),
            seed ^ 0xA5A5_A5A5_A5A5_A5A5,
        )
        .iter()
        .enumerate()
        .map(|(index, point)| {
            let index = u32::try_from(index).or_abort();
            let mut coords = [0.0_f64; D];
            for (axis, coord) in coords.iter_mut().enumerate() {
                let axis_number = u32::try_from(axis + 1).or_abort();
                let base: f64 = point.coords()[axis];
                let cluster_offset = f64::from(index % 7) * 1.0e-3;
                let axis_offset = f64::from(axis_number) * 0.25;
                let perturbation = f64::from((index + axis_number) % 11) * 1.0e-6;
                *coord = base.mul_add(1.0e3, 1.0e9 + axis_offset + cluster_offset + perturbation);
            }
            finite_point(coords)
        })
        .collect(),
    }
}

/// Process RSS and construction deltas in KiB.
#[derive(Debug, Clone)]
pub struct MemoryInfo {
    /// Resident memory before point generation.
    pub before: u64,
    /// Resident memory after triangulation construction.
    pub after: u64,
    /// Signed change from point generation through construction.
    pub delta: i64,
    /// Signed change during construction alone, after generating the vertices.
    pub tds_delta: i64,
}

/// Measure memory delta during triangulation construction.
///
/// # Panics
///
/// Panics if `CERTIFY` is enabled and the vertex count differs from `n_points`,
/// or if the supplied memory sampler panics.
pub fn measure_construction_with_memory<const D: usize, const CERTIFY: bool>(
    n_points: usize,
    seed: u64,
    mut memory_usage_kib: impl FnMut() -> u64,
) -> MemoryInfo
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let mem_before = memory_usage_kib();
    let points = generated_points_in_range::<D>(n_points, wide_bounds(), seed);
    let vertices = vertices_from_points(&points);

    let mem_before_tds = memory_usage_kib();
    let dt = construct_triangulation::<D>(&vertices, seed);
    let mem_after = memory_usage_kib();
    black_box(&dt);
    if CERTIFY {
        assert_eq!(dt.number_of_vertices(), n_points);
        dt.validate().or_abort();
    }

    let delta_i128 = i128::from(mem_after) - i128::from(mem_before);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to i64 range before casting"
    )]
    let delta = delta_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;

    let tds_delta_i128 = i128::from(mem_after) - i128::from(mem_before_tds);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped to i64 range before casting"
    )]
    let tds_delta = tds_delta_i128.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;

    MemoryInfo {
        before: mem_before,
        after: mem_after,
        delta,
        tds_delta,
    }
}

/// Emit a completed sample. Construction and certification precede filtering.
#[cfg(feature = "bench-logging")]
pub fn log_memory_sample(mem_info: &MemoryInfo) {
    tracing::debug!(
        target: "delaunay::bench::memory",
        before_kib = mem_info.before,
        after_kib = mem_info.after,
        delta_kib = mem_info.delta,
        tds_delta_kib = mem_info.tds_delta,
        "memory sample"
    );
}

/// Keep Criterion configuration independent of logging.
#[must_use]
pub fn criterion_config() -> Criterion {
    // Logging must never decide whether we parse a workload setting.
    let seed = benchmark_seed();
    #[cfg(not(feature = "bench-logging"))]
    let _ = seed;
    #[cfg(feature = "bench-logging")]
    with_setup_logging(setup_filter(), || {
        tracing::debug!(target: "delaunay::bench::seed", seed, hex = %format_args!("0x{seed:X}"), "benchmark seed");
    });

    let sample_size = setting("BENCH_SAMPLE_SIZE", 10_usize).max(10);
    let warm_up_secs = NonZeroU64::new(setting("BENCH_WARMUP_SECS", 10))
        .or_abort("BENCH_WARMUP_SECS must be positive");
    Criterion::default()
        .sample_size(sample_size)
        .warm_up_time(Duration::from_secs(warm_up_secs.get()))
        .measurement_time(bench_time(60))
}

/// Keeps the original large-scale input grid shared across diagnostic families.
#[allow(
    unused_macros,
    reason = "Query-only targets do not register the scaling grid"
)]
macro_rules! scale_cases {
    ($c:ident, $($bench:ident),+) => {{
        let counts: &[usize] = if $crate::profiling_fixtures::is_large_scale_mode() { &[1000, 5000, 10_000] } else { &[1000, 3000] };
        for &n in &[1000, 5000, 10_000] { $( $bench::<2>($c, "2D", n); $bench::<3>($c, "3D", n); )+ }
        for &n in counts { $( $bench::<4>($c, "4D", n); )+ }
        for &n in &[500, 1000] { $( $bench::<5>($c, "5D", n); )+ }
    }};
}
#[allow(
    unused_imports,
    reason = "Query-only targets do not register the scaling grid"
)]
pub(crate) use scale_cases;
