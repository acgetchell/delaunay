//! Exact geometry, spherical topology, Level 4 realization and periodic Level 5 validation.
//!
//! The narrow-phase cases isolate exact shared-face intersection decisions,
//! while the whole-triangulation cases measure the public Level 4 validator on
//! deterministic Euclidean Delaunay triangulations. Fixture construction and
//! invariant checks stay outside Criterion's measured closures.

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use delaunay::prelude::construction::{
    DelaunayIncrementalBuilder, DelaunayTriangulation, DelaunayTriangulationBuilder,
    SphericalDelaunayBuilder, Vertex, vertex, vertices_from_points,
};
use delaunay::prelude::generators::generate_random_points_in_range_seeded;
use delaunay::prelude::geometry::{
    AdaptiveKernel, CoordinateRange, ExactPredicates, InSphere, LabeledSimplexRealization, Point,
    SimplexIntersectionFailure, circumcenter, insphere, validate_simplex_intersection,
};

/// Shared benchmark setup error helpers.
#[path = "common/bench_utils.rs"]
pub mod bench_utils;
#[path = "common/periodic.rs"]
mod periodic;
use bench_utils::{OrAbort, abort_benchmark};
use periodic::{t2_sites, torus};

const REALISTIC_SEED: u64 = 0x482;

/// Builds the standard D-simplex with vertices at the origin and coordinate axes.
fn standard_simplex_coordinates<const D: usize>() -> Vec<[f64; D]> {
    let mut coordinates = Vec::with_capacity(D + 1);
    coordinates.push([0.0; D]);
    for axis in 0..D {
        let mut vertex = [0.0; D];
        vertex[axis] = 1.0;
        coordinates.push(vertex);
    }
    coordinates
}

/// Measures insertion through vertex D, before publishing the first simplex.
/// Rank checks run from vertex three through D, so 2D provides a control.
fn register_bootstrap_prefixes<const D: usize>(c: &mut Criterion)
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let build = |vertices: &[Vertex<(), D>]| {
        let mut builder: DelaunayIncrementalBuilder<_, (), (), D> =
            DelaunayIncrementalBuilder::new();
        for vertex in vertices.iter().copied() {
            builder.insert_vertex(vertex).or_abort();
        }
        builder
    };
    for (kind, shift) in [("axis", 0.0), ("dense", 0.1)] {
        let mut vertices = vec![vertex!([0.0; D]).or_abort()];
        for axis in 0..D - 1 {
            let mut coords = [shift; D];
            coords[axis] += 1.0;
            vertices.push(vertex!(coords).or_abort());
        }
        let builder = build(&vertices);
        assert_eq!(builder.number_of_vertices(), D);
        assert_eq!(builder.number_of_simplices(), 0);
        c.bench_function(&format!("exact727/prefix_{kind}/{D}d"), |b| {
            b.iter(|| black_box(build(black_box(&vertices))));
        });
    }
}

/// Collapsing the second simplex to an interior point forces active-set
/// enumeration. Its first-simplex weights are 1 − D/8 at the origin and 1/8
/// at each unit vertex, so every first-simplex label must be in the witness.
#[expect(
    clippy::result_large_err,
    reason = "Criterion consumes the full intersection witness, as in the original comparison"
)]
fn register_active_set<const D: usize>(c: &mut Criterion, coords: &[[f64; D]]) {
    let first = LabeledSimplexRealization::try_new(0..=D, coords.iter().copied()).or_abort();
    let second =
        LabeledSimplexRealization::try_new(D + 1..2 * D + 2, vec![[0.125; D]; D + 1]).or_abort();
    let Err(SimplexIntersectionFailure::IntersectionOutsideSharedFace { witness, .. }) =
        validate_simplex_intersection(&first, &second)
    else {
        abort_benchmark(format_args!(
            "{D}D collapsed simplex must yield an overlap witness"
        ));
    };
    assert!(witness.shared.is_empty());
    assert!(witness.first_only_witness.iter().copied().eq(0..=D));
    assert!(!witness.second_only_witness.is_empty());
    c.bench_function(&format!("exact727/active_set/{D}d"), |b| {
        b.iter(|| {
            black_box(validate_simplex_intersection(
                black_box(&first),
                black_box(&second),
            ))
        });
    });
}

/// Keep the original Criterion IDs from #727 so saved baselines remain usable.
fn register_exact_geometry<const D: usize>(c: &mut Criterion)
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    register_bootstrap_prefixes::<D>(c);
    let coords = standard_simplex_coordinates::<D>();
    register_active_set(c, &coords);

    // The opposite cube corner is cospherical and distinct from every vertex.
    let mut simplex: Vec<_> = coords
        .into_iter()
        .map(|p| Point::try_new(p).or_abort())
        .collect();
    let query = Point::try_new([1.0; D]).or_abort();
    assert_eq!(insphere(&simplex, query).or_abort(), InSphere::BOUNDARY);
    c.bench_function(&format!("exact727/insphere/{D}d"), |b| {
        b.iter(|| black_box(insphere(black_box(&simplex), black_box(query)).or_abort()));
    });

    // The last edge has squared length 1+h², which rounds to 1 in binary64.
    // The exact fallback must recover the missing height from the input points.
    let h = 2.0_f64.powi(-28);
    let mut last = [0.0; D];
    last[0] = 1.0;
    last[D - 1] = h;
    simplex[D] = Point::try_new(last).or_abort();
    let mut expected = [0.5_f64; D];
    expected[D - 1] = h / 2.0;
    assert_eq!(
        circumcenter(&simplex).or_abort().coords().map(f64::to_bits),
        expected.map(f64::to_bits)
    );
    c.bench_function(&format!("exact727/center/{D}d"), |b| {
        b.iter(|| black_box(circumcenter(black_box(&simplex)).or_abort()));
    });
}

/// Tracks public callers of la-stack's exact rational operations in 2D–5D.
fn bench_exact_geometry(c: &mut Criterion) {
    register_exact_geometry::<2>(c);
    register_exact_geometry::<3>(c);
    register_exact_geometry::<4>(c);
    register_exact_geometry::<5>(c);
}

/// Builds simplices whose exact intersection is a non-facet shared face.
fn shared_face_pair<const D: usize>(
    shared_count: usize,
    transverse_scale: f64,
) -> (
    LabeledSimplexRealization<usize, D>,
    LabeledSimplexRealization<usize, D>,
) {
    let first_coordinates = standard_simplex_coordinates::<D>();
    let mut second_coordinates = first_coordinates[..shared_count].to_vec();
    for axis in shared_count.saturating_sub(1)..D {
        let mut coordinates = [0.0; D];
        coordinates[axis] = -transverse_scale;
        second_coordinates.push(coordinates);
    }

    let first = LabeledSimplexRealization::try_new(0..=D, first_coordinates).or_abort();
    let second_labels = (0..shared_count).chain(D + 1..2 * D + 2 - shared_count);
    let second = LabeledSimplexRealization::try_new(second_labels, second_coordinates).or_abort();
    (first, second)
}

/// Registers one certified shared-face narrow-phase case.
fn register_valid_narrow_phase<const D: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    case: &str,
    shared_count: usize,
    transverse_scale: f64,
) {
    let (first, second) = shared_face_pair::<D>(shared_count, transverse_scale);
    if let Err(error) = validate_simplex_intersection(&first, &second) {
        abort_benchmark(format_args!(
            "{D}D {case} fixture must meet only in its shared face: {error}"
        ));
    }

    group.bench_function(BenchmarkId::new(case, format!("{D}d")), |b| {
        b.iter(|| {
            let _ = black_box(validate_simplex_intersection(
                black_box(&first),
                black_box(&second),
            ));
        });
    });
}

/// Measures ordinary and near-degenerate shared-face decisions in 2D-5D.
fn bench_realization_narrow_phase(c: &mut Criterion) {
    let mut group = c.benchmark_group("realization_narrow_phase");
    group.throughput(Throughput::Elements(1));

    register_valid_narrow_phase::<2>(&mut group, "shared_face_boundary", 1, 1.0);
    register_valid_narrow_phase::<3>(&mut group, "shared_face_boundary", 2, 1.0);
    register_valid_narrow_phase::<4>(&mut group, "shared_face_boundary", 3, 1.0);
    register_valid_narrow_phase::<5>(&mut group, "shared_face_boundary", 4, 1.0);
    register_valid_narrow_phase::<2>(
        &mut group,
        "near_degenerate_shared_face",
        1,
        2.0_f64.powi(-40),
    );
    register_valid_narrow_phase::<3>(
        &mut group,
        "near_degenerate_shared_face",
        2,
        2.0_f64.powi(-40),
    );
    register_valid_narrow_phase::<4>(
        &mut group,
        "near_degenerate_shared_face",
        3,
        2.0_f64.powi(-40),
    );
    register_valid_narrow_phase::<5>(
        &mut group,
        "near_degenerate_shared_face",
        4,
        2.0_f64.powi(-40),
    );
    register_valid_narrow_phase::<2>(&mut group, "single_shared_vertex", 1, 1.0);
    register_valid_narrow_phase::<3>(&mut group, "single_shared_vertex", 1, 1.0);
    register_valid_narrow_phase::<4>(&mut group, "single_shared_vertex", 1, 1.0);
    register_valid_narrow_phase::<5>(&mut group, "single_shared_vertex", 1, 1.0);

    group.finish();
}

/// Exercises the exact LP with coincident geometry and disjoint label sets.
#[expect(
    clippy::result_large_err,
    reason = "Criterion consumes the complete diagnostic result, preserving the before/after timing boundary"
)]
fn register_overlap<const D: usize>(group: &mut BenchmarkGroup<'_, WallTime>) {
    let coordinates = standard_simplex_coordinates::<D>();
    let first = LabeledSimplexRealization::try_new(0..=D, coordinates.clone()).or_abort();
    let second = LabeledSimplexRealization::try_new(D + 1..2 * D + 2, coordinates).or_abort();
    if !matches!(
        validate_simplex_intersection(&first, &second),
        Err(SimplexIntersectionFailure::IntersectionOutsideSharedFace { .. })
    ) {
        abort_benchmark(format_args!("coincident {D}D simplices must overlap"));
    }
    group.bench_function(format!("coincident/{D}d"), |b| {
        b.iter(|| {
            black_box(validate_simplex_intersection(
                black_box(&first),
                black_box(&second),
            ))
        });
    });
}

/// Measures exact LP certificates separately from inexpensive separator cases.
fn bench_realization_lp(c: &mut Criterion) {
    let mut group = c.benchmark_group("realization_lp");
    register_overlap::<2>(&mut group);
    register_overlap::<3>(&mut group);
    register_overlap::<4>(&mut group);
    register_overlap::<5>(&mut group);
    register_overlap::<6>(&mut group);
    group.finish();
}

/// Standalone geometry beyond the construction/kernel support envelope.
fn bench_realization_high_dimension(c: &mut Criterion) {
    let mut group = c.benchmark_group("realization_high_dimension");
    register_overlap::<7>(&mut group);
    register_overlap::<8>(&mut group);
    register_valid_narrow_phase::<7>(&mut group, "shared_face_boundary", 6, 1.0);
    register_valid_narrow_phase::<8>(&mut group, "shared_face_boundary", 7, 1.0);
    group.finish();
}

/// Builds one deterministic triangulation that passes Level 4 validation.
fn realistic_triangulation<const D: usize>(
    vertex_count: usize,
) -> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let bounds = CoordinateRange::try_new(-100.0, 100.0).or_abort();
    let points = generate_random_points_in_range_seeded::<D>(vertex_count, bounds, REALISTIC_SEED)
        .or_abort();
    let vertices = vertices_from_points(&points);
    let triangulation = DelaunayTriangulationBuilder::new(&vertices)
        .build()
        .unwrap_or_else(|error| {
            abort_benchmark(format_args!(
                "{D}D realization fixture seed {REALISTIC_SEED:#x} failed construction: {error}"
            ))
        });
    triangulation
        .as_triangulation()
        .validate_realization()
        .unwrap_or_else(|error| {
            abort_benchmark(format_args!(
                "{D}D realization fixture seed {REALISTIC_SEED:#x} failed validation: {error}"
            ));
        });
    triangulation
}

/// Registers one whole-triangulation Level 4 validation case.
fn register_realistic_validation<const D: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    vertex_count: usize,
) where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let triangulation = realistic_triangulation::<D>(vertex_count);
    let simplex_count = triangulation.number_of_simplices();
    group.throughput(Throughput::Elements(
        u64::try_from(simplex_count).or_abort(),
    ));
    group.bench_function(
        BenchmarkId::new(
            format!("{D}d"),
            format!("{vertex_count}v_seed_{REALISTIC_SEED:016x}"),
        ),
        |b| {
            b.iter(|| {
                let _ =
                    black_box(black_box(triangulation.as_triangulation()).is_valid_realization());
            });
        },
    );
}

/// Measures the public Level 4 validator on realistic 2D-5D triangulations.
fn bench_realization_validation(c: &mut Criterion) {
    let mut group = c.benchmark_group("realization_validation");
    register_realistic_validation::<2>(&mut group, 500);
    register_realistic_validation::<3>(&mut group, 20);
    register_realistic_validation::<4>(&mut group, 10);
    register_realistic_validation::<5>(&mut group, 8);
    group.finish();
}

/// Measures Level 4 and Level 5 scans on a certified periodic T² quotient.
///
/// This fixture covers the public periodic construction workflow in 2D; the
/// exact periodic property tests separately cover the arithmetic in 2D–5D.
fn bench_periodic_realization_validation(c: &mut Criterion) {
    let triangulation = torus(&t2_sites());
    triangulation.validate().or_abort();
    c.bench_function("periodic_property_validation/t2_7v", |b| {
        b.iter(|| black_box(black_box(&triangulation).delaunay_violation_report(None)).or_abort());
    });
    let triangulation = triangulation.into_triangulation();
    triangulation.validate_realization().or_abort();
    c.bench_function("periodic_realization_validation/t2_7v", |b| {
        b.iter(|| {
            let _ = black_box(black_box(&triangulation).is_valid_realization());
        });
    });
}

/// The normalized axes and negative diagonal enclose the origin in an ambient
/// simplex. Its boundary has D+2 facets in each supported spherical dimension.
fn bench_spherical_topology<const D: usize>(c: &mut Criterion) {
    c.bench_function(&format!("spherical_topology/s{D}"), |b| {
        let axes = (0..=D).map(|axis| {
            let mut point = vec![0.0; D + 1];
            point[axis] = 1.0;
            point
        });
        let points = axes.chain(std::iter::once(vec![-1.0; D + 1]));
        let triangulation = SphericalDelaunayBuilder::<D>::try_new(points)
            .or_abort()
            .build()
            .or_abort();
        assert_eq!(triangulation.number_of_simplices(), D + 2);
        triangulation.validate().or_abort();
        b.iter(|| black_box(&triangulation).validate_topology().or_abort());
    });
}

criterion_group!(
    benches,
    bench_exact_geometry,
    bench_realization_narrow_phase,
    bench_realization_lp,
    bench_realization_high_dimension,
    bench_realization_validation,
    bench_periodic_realization_validation,
    bench_spherical_topology::<2>,
    bench_spherical_topology::<3>
);
criterion_main!(benches);
