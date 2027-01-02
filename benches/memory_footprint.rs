//! Process RSS and instrumented construction allocation diagnostics.
//!
//! Manual diagnostics extracted from `profiling_suite`; excluded from release signals.
//! Fixtures are initialized inside selected Criterion callbacks, before timing.

#![forbid(unsafe_code)]

#[cfg(feature = "count-allocations")]
use allocation_counter::{AllocationInfo, measure};
use bench_utils::{OrAbort, OrAbortWithContext};
#[cfg(feature = "count-allocations")]
use criterion::{BenchmarkGroup, BenchmarkId, measurement::WallTime};
use criterion::{Criterion, criterion_group, criterion_main};
#[cfg(feature = "count-allocations")]
use delaunay::prelude::collections::SmallBuffer;
#[cfg(feature = "count-allocations")]
use delaunay::prelude::construction::DelaunayTriangulationBuilder;
use delaunay::prelude::geometry::{AdaptiveKernel, ExactPredicates};
use memory_stats::memory_stats;
#[cfg(feature = "count-allocations")]
use std::time::{Duration, Instant};
use std::{hint::black_box, sync::OnceLock};

#[path = "common/bench_utils.rs"]
pub mod bench_utils;
#[path = "common/profiling_fixtures.rs"]
pub mod profiling_fixtures;
#[cfg(feature = "count-allocations")]
use bench_utils::setting;
#[cfg(feature = "count-allocations")]
use profiling_fixtures::{
    PointDistribution, benchmark_seed, construction_options, gen_points, is_dev_mode,
    validated_fixture, vertices_from_points,
};
use profiling_fixtures::{
    bench_time, criterion_config, measure_construction_with_memory, scale_cases, seed_for_case,
};
#[cfg(feature = "bench-logging")]
use profiling_fixtures::{
    benchmark_logging::{setup_filter, with_setup_logging},
    log_memory_sample,
};

#[cfg(feature = "count-allocations")]
const BENCHMARK_ITERATION_BUFFER_SIZE: usize = 8;

/// Return current process memory usage in KiB.
fn memory_usage_kib() -> u64 {
    let resident_bytes = memory_stats()
        .or_abort("could not read current process RSS")
        .physical_mem;
    u64::try_from(resident_bytes).or_abort() / 1024
}

/// Benchmark process RSS deltas during construction.
fn bench_rss_memory_usage<const D: usize>(c: &mut Criterion, dimension_name: &str, n_points: usize)
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let bench_name = format!("memory/{dimension_name}/{n_points}v");
    let mut group = c.benchmark_group(&bench_name);
    group.sample_size(10);
    group.measurement_time(bench_time(5));

    let seed = seed_for_case::<D>(n_points);

    let preflight = OnceLock::new();
    group.bench_function("construction_memory_delta", |b| {
        preflight.get_or_init(|| {
            let sample =
                measure_construction_with_memory::<D, true>(n_points, seed, memory_usage_kib);
            #[cfg(feature = "bench-logging")]
            with_setup_logging(setup_filter(), || log_memory_sample(&sample));
            black_box(sample);
        });

        b.iter(|| {
            let mem_info =
                measure_construction_with_memory::<D, false>(n_points, seed, memory_usage_kib);
            black_box(mem_info)
        });
    });

    group.finish();
}

/// Read the memory summary percentile from `BENCH_PERCENTILE` (default: 95).
#[cfg(feature = "count-allocations")]
fn configured_percentile() -> usize {
    setting("BENCH_PERCENTILE", 95_usize).clamp(1, 100)
}

/// Format a percentile as an ordinal label for the memory summary.
#[cfg(feature = "count-allocations")]
fn percentile_label(percentile: usize) -> String {
    let suffix = match percentile % 100 {
        11..=13 => "th",
        _ => match percentile % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        },
    };
    format!("{percentile}{suffix}")
}

/// Return percentile from a slice of values using nearest-rank method.
#[cfg(feature = "count-allocations")]
fn percentile_nearest_rank(values: &mut [u64], percentile: usize) -> u64 {
    if values.is_empty() {
        return 0;
    }

    values.sort_unstable();
    let n = values.len();
    // nearest-rank: ceil(p/100 * n), clamped to [1, n]
    let rank = ((percentile.saturating_mul(n)).saturating_add(99))
        .saturating_div(100)
        .clamp(1, n);
    let index = rank - 1; // safe: rank in [1, n]
    values[index]
}

/// Print memory allocation summary
#[cfg(feature = "count-allocations")]
#[expect(
    clippy::cast_precision_loss,
    reason = "allocation summary reports byte ratios where f64 precision is sufficient"
)]
fn print_alloc_summary(
    info: &AllocationInfo,
    description: &str,
    actual_point_count: usize,
    percentile: usize,
    percentile_value: u64,
) {
    println!("\n=== Memory Allocation Summary for {description} ({actual_point_count} points) ===");
    println!("Total allocations: {}", info.count_total);
    println!("Current allocations: {}", info.count_current);
    println!("Max allocations: {}", info.count_max);
    println!("Total bytes allocated: {}", info.bytes_total);
    println!("Current bytes allocated: {}", info.bytes_current);
    println!(
        "Max bytes allocated: {} ({:.2} MiB)",
        info.bytes_max,
        info.bytes_max as f64 / (1024.0 * 1024.0)
    );
    println!(
        "{} percentile bytes: {} ({:.2} MiB)",
        percentile_label(percentile),
        percentile_value,
        percentile_value as f64 / (1024.0 * 1024.0)
    );
    if actual_point_count > 0 {
        println!(
            "Bytes per point (peak): {:.1}",
            info.bytes_max as f64 / actual_point_count as f64
        );
    } else {
        println!("Bytes per point (peak): n/a (0 points)");
    }
    println!("=====================================\n");
}

#[cfg(feature = "count-allocations")]
#[expect(
    clippy::cast_possible_wrap,
    reason = "sample counts fit signed indexing for percentile diagnostics"
)]
fn print_alloc_summary_from_samples<const D: usize>(
    allocation_infos: &SmallBuffer<AllocationInfo, BENCHMARK_ITERATION_BUFFER_SIZE>,
    point_count: usize,
    percentile: usize,
) {
    if allocation_infos.is_empty() {
        return;
    }

    // Safe cast for division: Criterion sample buffers here are small and non-empty.
    let divisor_unsigned = allocation_infos.len() as u64;
    let divisor_signed = allocation_infos.len() as i64;
    let avg_info = AllocationInfo {
        count_total: allocation_infos.iter().map(|i| i.count_total).sum::<u64>() / divisor_unsigned,
        count_current: allocation_infos
            .iter()
            .map(|i| i.count_current)
            .sum::<i64>()
            / divisor_signed,
        count_max: allocation_infos
            .iter()
            .map(|i| i.count_max)
            .max()
            .unwrap_or(0),
        bytes_total: allocation_infos.iter().map(|i| i.bytes_total).sum::<u64>() / divisor_unsigned,
        bytes_current: allocation_infos
            .iter()
            .map(|i| i.bytes_current)
            .sum::<i64>()
            / divisor_signed,
        bytes_max: allocation_infos
            .iter()
            .map(|i| i.bytes_max)
            .max()
            .unwrap_or(0),
    };
    let mut bytes_max_values: Vec<u64> = allocation_infos.iter().map(|i| i.bytes_max).collect();
    let percentile_value = percentile_nearest_rank(&mut bytes_max_values, percentile);

    print_alloc_summary(
        &avg_info,
        &format!("{D}D Triangulation"),
        point_count,
        percentile,
        percentile_value,
    );
}

/// Generic helper to benchmark memory usage for a specific dimension D
#[cfg(feature = "count-allocations")]
fn bench_memory_usage<const D: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    bench_id_prefix: &str,
    count: usize,
    percentile: usize,
) where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let mut allocation_infos: SmallBuffer<AllocationInfo, BENCHMARK_ITERATION_BUFFER_SIZE> =
        SmallBuffer::new();

    let seed = benchmark_seed();
    let preflight = OnceLock::new();

    group.bench_with_input(
        BenchmarkId::new(bench_id_prefix, count),
        &count,
        |b, &count| {
            preflight.get_or_init(|| {
                black_box(validated_fixture::<D>(count, seed));
            });
            b.iter_custom(|iters| {
                let options = construction_options(seed);
                let mut total_time = Duration::new(0, 0);

                for _ in 0..iters {
                    let points = gen_points::<D>(count, PointDistribution::Random, seed);
                    assert_eq!(points.len(), count);
                    let vertices = vertices_from_points(&points);
                    let start_time = Instant::now();

                    let alloc_info = measure(|| {
                        let dt = DelaunayTriangulationBuilder::new(&vertices)
                            .construction_options(options)
                            .build()
                            .or_abort();
                        black_box(dt);
                    });

                    total_time += start_time.elapsed();

                    allocation_infos.push(alloc_info);
                }

                total_time
            });
        },
    );

    print_alloc_summary_from_samples::<D>(&allocation_infos, count, percentile);
}

/// Memory usage profiling across different scales and dimensions using allocation counter
#[cfg(feature = "count-allocations")]
fn benchmark_memory_profiling(c: &mut Criterion, counts: &[usize], percentile: usize) {
    let mut group = c.benchmark_group("memory_profiling");
    group.measurement_time(bench_time(30));

    for &count in counts {
        // 2D Memory Profiling
        bench_memory_usage::<2>(&mut group, "memory_usage_2d", count, percentile);

        // 3D Memory Profiling (smaller counts due to complexity)
        if count <= 10_000 {
            bench_memory_usage::<3>(&mut group, "memory_usage_3d", count, percentile);
        }

        // 4D Memory Profiling (even smaller counts due to exponential complexity)
        if count <= 3_000 {
            bench_memory_usage::<4>(&mut group, "memory_usage_4d", count, percentile);
        }

        // 5D Memory Profiling (very small counts due to very high complexity)
        if count <= 1_000 {
            bench_memory_usage::<5>(&mut group, "memory_usage_5d", count, percentile);
        }
    }

    group.finish();
}

/// Parse the enabled workload settings before any RSS measurements start.
fn bench_memory(c: &mut Criterion) {
    #[cfg(feature = "count-allocations")]
    let counts: &[usize] = if is_dev_mode() {
        &[1_000, 10_000]
    } else {
        &[1_000, 10_000, 100_000]
    };
    #[cfg(feature = "count-allocations")]
    let percentile = configured_percentile();
    scale_cases!(c, bench_rss_memory_usage);
    #[cfg(feature = "count-allocations")]
    benchmark_memory_profiling(c, counts, percentile);
}

criterion_group!(name = benches; config = criterion_config(); targets = bench_memory);
criterion_main!(benches);
