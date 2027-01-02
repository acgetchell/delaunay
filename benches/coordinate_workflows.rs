//! Public coordinate, vertex and indexing operations used in preprocessing.
//! The inputs include repeated coordinates, signed zero and finite values
//! whose squares underflow. Fixture generation and checks precede sampling.

#![forbid(unsafe_code)]

use criterion::{Criterion, criterion_group, criterion_main};
use delaunay::prelude::construction::{dedup_vertices_exact, try_dedup_vertices_epsilon};
use delaunay::prelude::generators::{
    CoordinateRange, generate_poisson_points_in_range, generate_random_points_in_range_seeded,
};
use delaunay::prelude::geometry::{
    Coordinate, CoordinateValidationError, FiniteCheck, OrderedCmp, OrderedEq, Point,
};
use delaunay::prelude::ordering::{HilbertBitDepth, try_hilbert_quantize};
use delaunay::prelude::tds::Vertex;
use delaunay::prelude::topology::spaces::ToroidalSpace;
use delaunay::prelude::{fast_hash_map_with_capacity, fast_hash_set_with_capacity};
use std::cmp::Ordering;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use uuid::Uuid;

#[path = "common/bench_utils.rs"]
pub mod bench_utils;
use bench_utils::{OrAbort, abort_benchmark};

/// Time rejection separately so early exits cannot count as successful parses.
fn reject_nonfinite<const D: usize>(coords: [f64; D]) -> usize {
    match Point::<D>::try_new(coords) {
        Err(CoordinateValidationError::InvalidCoordinate {
            coordinate_index, ..
        }) => coordinate_index,
        _ => abort_benchmark("expected a non-finite coordinate diagnostic"),
    }
}

/// Use a fresh deterministic hasher so each key contributes an independent result.
fn hash(point: &impl Hash) -> u64 {
    let mut state = DefaultHasher::new();
    point.hash(&mut state);
    state.finish()
}

/// Parse a coordinate tuple, read it through the public trait and use it as a key.
fn point_key<const D: usize>(coords: [f64; D]) -> (u64, [f64; D]) {
    let point = <Point<D> as Coordinate<D>>::try_new(coords).or_abort();
    point.validate().or_abort();
    let _ = black_box(point.get(D - 1));
    black_box(point.to_array());
    black_box(<[f64; D]>::from(&point));
    (hash(&point), point.into())
}

/// Consume both payload-bearing and unannotated vertices through the public API.
fn vertex_pair<const D: usize>(coords: [f64; D]) -> (bool, Option<Ordering>) {
    let a = Vertex::<u32, D>::try_new(coords).or_abort();
    let b = Vertex::try_new_with_data(coords, 3_u32).or_abort();
    black_box((a.uuid(), a.dim(), a.incident_simplex(), b.data()));
    black_box(Point::from(&a));
    black_box(<[f64; D]>::from(&b));
    let result = (a == b, a.partial_cmp(&b));
    black_box(<[f64; D]>::from(a));
    result
}

/// A small lookup table whose keys are the original vertex IDs.
fn index_vertices<const D: usize>(vertices: &[Vertex<(), D>]) -> (usize, usize, usize) {
    let by_id = Vertex::try_into_hashmap(vertices.iter().copied()).or_abort();
    let mut points = fast_hash_set_with_capacity(by_id.len());
    let mut positions = fast_hash_map_with_capacity(by_id.len());
    for vertex in vertices {
        points.insert(*vertex.point());
        positions.insert(vertex.uuid(), vertex.point());
    }
    (
        black_box(by_id).len(),
        black_box(points).len(),
        black_box(positions).len(),
    )
}

/// Compare parsing, indexing and duplicate checks on the same dimensional fixtures.
fn bench_coordinates<const D: usize>(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("coordinates/{D}d"));
    let mut coords = [1.0; D];
    coords[0] = -0.0;
    let mut canonical = coords;
    canonical[0] = 0.0;
    let point = Point::<D>::try_from(canonical).or_abort();
    let (key, recovered) = point_key(coords);
    assert_eq!(key, hash(&point));
    assert_eq!(recovered.map(f64::to_bits), canonical.map(f64::to_bits));
    assert_eq!(vertex_pair(coords), (true, Some(Ordering::Equal)));
    let mut invalid = coords;
    invalid[D - 1] = f64::NAN;
    assert_eq!(reject_nonfinite(invalid), D - 1);
    group.bench_function("reject", |b| {
        b.iter(|| reject_nonfinite(black_box(invalid)));
    });
    group.bench_function("point_key", |b| b.iter(|| point_key(black_box(coords))));
    group.bench_function("vertex_pair", |b| b.iter(|| vertex_pair(black_box(coords))));

    let space = ToroidalSpace::<D>::unit();
    let bits = HilbertBitDepth::try_new(8).or_abort();
    let grid = try_hilbert_quantize(&coords, (0.0, 1.0), bits).or_abort();
    assert_eq!(grid[0], 0);
    assert!(grid[1..].iter().all(|&value| value == 255));
    assert_eq!(
        space.wrap_coord(0, -0.25).map(f64::to_bits),
        Some(0.75_f64.to_bits())
    );
    group.bench_function("grid", |b| {
        b.iter(|| try_hilbert_quantize(black_box(&coords), (0.0, 1.0), bits).or_abort());
    });
    group.bench_function("wrap", |b| {
        b.iter(|| space.wrap_coord(black_box(D - 1), black_box(-0.25)));
    });

    let vertices: Vec<Vertex<(), D>> = (0..64_u32)
        .map(|i| {
            let point = Point::try_new([f64::from(i / 2); D]).or_abort();
            let id = Uuid::from_u128(0x0000_0000_0000_4000_8000_0000_0000_0000 | u128::from(i));
            Vertex::try_new_with_uuid(point, id, None).or_abort()
        })
        .collect();
    assert_eq!(index_vertices(&vertices), (64, 32, 64));
    assert_eq!(dedup_vertices_exact(&vertices).len(), 32);
    group.bench_function("index", |b| b.iter(|| index_vertices(black_box(&vertices))));
    group.bench_function("exact_duplicates", |b| {
        b.iter(|| dedup_vertices_exact(black_box(&vertices)));
    });
    for (name, step) in [("ordinary", 1.0), ("tiny", 2.0_f64.powi(-600))] {
        let inputs: Vec<Vertex<(), D>> = (0..16_u32)
            .map(|i| {
                let mut values = [0.0; D];
                values[0] = step * f64::from(i);
                Vertex::try_new(values).or_abort()
            })
            .collect();
        let epsilon = 1.5 * step;
        let unique = try_dedup_vertices_epsilon(&inputs, epsilon).or_abort();
        assert_eq!(
            unique,
            inputs.iter().step_by(2).copied().collect::<Vec<_>>()
        );
        group.bench_function(name, |b| {
            b.iter(|| {
                try_dedup_vertices_epsilon(black_box(&inputs), black_box(epsilon)).or_abort()
            });
        });
    }
    group.finish();
}

/// Compare all-accepted, budget-limited and overflowing-square workloads.
/// Each fixture has a known output prefix of the unfiltered random stream.
fn poisson<const D: usize>(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("poisson/{D}d"));
    for (name, count, bound, spacing, accepted) in [
        ("sparse", 128, 1.0, 0.0001, 128),
        ("shortfall", 8, 1.0, 6.0, 1),
        ("large", 4, 1.0e180, 1.0e170, 4),
    ] {
        let bounds = CoordinateRange::try_new(-bound, bound).or_abort();
        let sample =
            |seed| generate_poisson_points_in_range::<D>(count, bounds, spacing, seed).or_abort();
        let expected = generate_random_points_in_range_seeded::<D>(accepted, bounds, 42).or_abort();
        assert_eq!(sample(42), expected);
        group.bench_function(name, |b| b.iter(|| sample(black_box(42))));
    }
    group.finish();
}

/// Exercise the coordinate ordering contract that treats both signed zeros as equal.
fn scalar_order(c: &mut Criterion) {
    let order = |a: f64, b: f64| {
        (
            a.is_finite_generic(),
            a.ordered_eq(&b),
            a.ordered_partial_cmp(&b),
        )
    };
    assert_eq!(order(-0.0, 0.0), (true, true, Some(Ordering::Equal)));
    c.bench_function("coordinates/scalar_order", |b| {
        b.iter(|| order(black_box(-0.0), black_box(0.0)));
    });
}

criterion_group!(
    benches,
    scalar_order,
    bench_coordinates::<2>,
    bench_coordinates::<3>,
    bench_coordinates::<4>,
    bench_coordinates::<5>,
    poisson::<2>,
    poisson::<3>,
    poisson::<4>,
    poisson::<5>
);
criterion_main!(benches);
