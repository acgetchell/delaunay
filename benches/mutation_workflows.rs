//! Production insertion, refinement and topology mutation on small fixed fixtures.
//! The one-shot probes check the postconditions independently of the timed calls.

#![forbid(unsafe_code)]

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use delaunay::prelude::construction::{
    DelaunayIncrementalBuilder, DelaunayTriangulation, DelaunayTriangulationBuilder, Vertex,
};
use delaunay::prelude::geometry::AdaptiveKernel;
use delaunay::prelude::insertion::InsertionError;
use delaunay::prelude::pachner::{PachnerMove, PachnerMoves, TopologyOwner};
use delaunay::prelude::query::extract_facet_identifier_set;
use delaunay::prelude::triangulation::{RefinementError, Triangulation, ValidationPolicy};
use std::hint::black_box;

#[path = "common/bench_utils.rs"]
pub mod bench_utils;
#[path = "common/periodic.rs"]
mod periodic;
use bench_utils::{OrAbort, OrAbortWithContext, abort_benchmark};
use periodic::{site, t2_sites, torus};

type Mesh = DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 2>;
type Site = Vertex<(), 2>;

/// Include finalization so the incremental builder returns the same kind of mesh as batch construction.
fn incremental(vertices: &[Site]) -> Mesh {
    let mut builder = DelaunayIncrementalBuilder::new();
    for &v in vertices {
        builder.insert_vertex(v).or_abort();
    }
    builder
        .finish()
        .map_err(RefinementError::into_reason)
        .or_abort()
}

/// Compare batch, instrumented and incremental construction on identical sites.
fn construction(c: &mut Criterion) {
    let sites: Vec<_> = [
        [0., 0.],
        [1., 0.],
        [0., 1.],
        [0.18, 0.22],
        [0.92, 0.91],
        [0.8, 0.3],
        [0.24, 0.6],
        [0.77, 0.58],
        [0.5, 0.79],
        [0.32, 0.41],
        [0.48, 0.12],
        [0.6, 0.43],
    ]
    .into_iter()
    .enumerate()
    .map(|(i, p)| site(u128::try_from(i).or_abort(), p))
    .collect();
    let build = |vertices: &[Site]| -> Mesh {
        DelaunayTriangulationBuilder::new(vertices)
            .build()
            .or_abort()
    };
    let observed = |vertices: &[Site]| {
        DelaunayTriangulationBuilder::new(vertices)
            .validation_policy(ValidationPolicy::Always)
            .build_with_statistics()
            .or_abort()
    };
    let (mesh, stats) = observed(&sites);
    assert_eq!(stats.inserted, sites.len());
    assert!(stats.telemetry.locate_calls > 0);
    for owner in [mesh, build(&sites), incremental(&sites)] {
        owner.validate().or_abort();
        assert_eq!(
            (owner.number_of_vertices(), owner.number_of_simplices()),
            (12, 18)
        );
    }
    let mut group = c.benchmark_group("mutation/construction_2d");
    group.bench_function("build", |b| b.iter(|| build(black_box(&sites))));
    group.bench_function("statistics", |b| b.iter(|| observed(black_box(&sites))));
    group.bench_function("incremental", |b| b.iter(|| incremental(black_box(&sites))));
    group.finish();
}

/// Use a distinct UUID to exercise coordinate rejection, including its typed error.
fn reject_duplicate(mesh: &mut Mesh, duplicate: Site) {
    if !matches!(
        mesh.insert_vertex(duplicate),
        Err(InsertionError::DuplicateCoordinates { .. })
    ) {
        abort_benchmark("expected duplicate coordinates");
    }
}

/// Start each edit from a known mesh so earlier mutations cannot change the work.
fn editing(c: &mut Criterion, mesh: &Mesh, interior: Site) {
    let duplicate = site(4, [0., 0.]);
    let exterior = site(5, [0.87, 0.77]);
    let mut probe = mesh.clone();
    reject_duplicate(&mut probe, duplicate);
    assert_eq!(probe.number_of_vertices(), 3);
    probe.validate().or_abort();
    probe
        .try_set_validation_policy(ValidationPolicy::Always)
        .or_abort();
    let mut group = c.benchmark_group("mutation/editing_2d");
    for (name, v, cells) in [("interior", interior, 3), ("exterior", exterior, 2)] {
        let mut trial = probe.clone();
        let (_, stats) = trial.insert_with_statistics(v).or_abort();
        assert!(stats.success());
        assert_eq!(trial.number_of_simplices(), cells);
        trial.validate().or_abort();
        group.bench_function(name, |b| {
            b.iter_batched_ref(
                || probe.clone(),
                |owner| owner.insert_with_statistics(black_box(v)).or_abort(),
                BatchSize::SmallInput,
            );
        });
    }
    group.bench_function("duplicate", |b| {
        b.iter_batched_ref(
            || mesh.clone(),
            |owner| reject_duplicate(owner, black_box(duplicate)),
            BatchSize::SmallInput,
        );
    });
    group.bench_function("insert", |b| {
        b.iter_batched_ref(
            || probe.clone(),
            |owner| owner.insert_vertex(black_box(interior)).or_abort(),
            BatchSize::SmallInput,
        );
    });
    let key = probe.insert_vertex(interior).or_abort();
    probe.validate().or_abort();
    let mut restored = probe.clone();
    assert_eq!(restored.delete_vertex(key).or_abort(), 3);
    restored.validate().or_abort();
    assert_eq!(
        (
            restored.number_of_vertices(),
            restored.number_of_simplices()
        ),
        (3, 1)
    );
    group.bench_function("delete", |b| {
        b.iter_batched_ref(
            || probe.clone(),
            |owner| owner.delete_vertex(black_box(key)).or_abort(),
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

/// Separate the cost of proposing a Pachner move from applying and checking it.
fn proposals(c: &mut Criterion, mesh: &Mesh, vertex: Site) {
    let tri = mesh.as_triangulation();
    let simplex_key = mesh.simplices().next().or_abort("triangle").0;
    let request = || PachnerMove::K1Insert {
        simplex_key,
        vertex,
    };
    let mut probe = tri.clone();
    let proposal = probe.propose_pachner(request()).or_abort();
    proposal.can_attempt_on(&probe).or_abort();
    let result = proposal.attempt_on(&mut probe).or_abort();
    assert_eq!(result.removed_simplices.as_slice(), &[simplex_key]);
    assert_eq!(result.new_simplices.len(), 3);
    assert_eq!(result.inserted_face_vertices.len(), 1);
    probe.validate_realization().or_abort();
    assert_eq!(
        (probe.number_of_vertices(), probe.number_of_simplices()),
        (4, 3)
    );
    let mut group = c.benchmark_group("mutation/pachner_2d");
    group.bench_function("proposal", |b| {
        b.iter(|| {
            let p = tri.propose_pachner(black_box(request())).or_abort();
            let feasibility = p.can_attempt_on(tri).or_abort();
            let _ = black_box((
                p.owner_id(),
                p.topology_generation(),
                p.request(),
                feasibility,
            ));
            p.into_request()
        });
    });
    group.bench_function("pachner", |b| {
        b.iter_batched_ref(
            || tri.clone(),
            |owner| {
                let p = owner.propose_pachner(black_box(request())).or_abort();
                p.attempt_on(owner).or_abort()
            },
            BatchSize::SmallInput,
        );
    });
    assert_eq!(extract_facet_identifier_set(tri).or_abort().len(), 3);
    assert!(tri.delaunay_violation_report(None).or_abort().is_valid());
    tri.is_valid_topology().or_abort();
    group.bench_function("topology", |b| {
        b.iter(|| black_box(tri).is_valid_topology().or_abort());
    });
    group.bench_function("snapshot", |b| {
        b.iter(|| {
            (
                TopologyOwner::topology_generation(black_box(mesh)),
                TopologyOwner::topology_generation(black_box(tri)),
                extract_facet_identifier_set(black_box(tri)).or_abort(),
                black_box(tri).delaunay_violation_report(None).or_abort(),
            )
        });
    });
    group.finish();
}

/// Validate the planar and periodic fixtures before timing their distinct mutation paths.
fn mutation(c: &mut Criterion) {
    let triangle = [site(0, [0., 0.]), site(1, [1., 0.]), site(2, [0., 1.])];
    let mesh: Mesh = DelaunayTriangulationBuilder::new(&triangle)
        .build()
        .or_abort();
    mesh.validate().or_abort();
    let interior = site(3, [0.25, 0.25]);
    editing(c, &mesh, interior);
    proposals(c, &mesh, interior);
    let periodic = t2_sites();
    let quotient = torus(&periodic);
    quotient.validate().or_abort();
    assert_eq!(
        (
            quotient.number_of_vertices(),
            quotient.number_of_simplices()
        ),
        (7, 14)
    );
    c.bench_function("mutation/periodic/t2", |b| {
        b.iter(|| torus(black_box(&periodic)));
    });
    periodic_flip(c, &quotient);
}

/// Select a legal diagonal on the quotient once. The timed operation must
/// publish two new triangles with aligned periodic offsets.
fn periodic_flip(c: &mut Criterion, quotient: &Mesh) {
    let tri = quotient.as_triangulation();
    let mut selected = None;
    for view in tri.facets() {
        let facet = view.or_abort().handle();
        let mut trial = tri.clone();
        let Ok(proposal) = trial.propose_pachner(PachnerMove::K2 { facet }) else {
            continue;
        };
        if proposal.attempt_on(&mut trial).is_ok() {
            selected = Some(facet);
            break;
        }
    }
    let facet = selected.or_abort("no flippable periodic diagonal");
    let apply = |owner: &mut Triangulation<AdaptiveKernel<f64>, (), (), 2>| {
        owner
            .propose_pachner(PachnerMove::K2 {
                facet: black_box(facet),
            })
            .or_abort()
            .attempt_on(owner)
            .or_abort()
    };
    let mut probe = tri.clone();
    let changed = apply(&mut probe);
    probe.validate_realization().or_abort();
    assert_eq!(changed.new_simplices.len(), 2);
    for &key in &changed.new_simplices {
        let simplex = probe.simplex(key).or_abort("missing new simplex");
        assert_eq!(
            simplex
                .periodic_vertex_offsets()
                .or_abort("missing chart")
                .len(),
            3
        );
    }
    c.bench_function("mutation/periodic/flip", |b| {
        b.iter_batched_ref(|| tri.clone(), apply, BatchSize::SmallInput);
    });
}

criterion_group!(benches, construction, mutation);
criterion_main!(benches);
