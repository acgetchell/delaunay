//! Public topology operations on a four-triangle fan, seeded meshes, and T².
//! Inputs and reusable indexes are constructed before Criterion starts timing.

#![forbid(unsafe_code)]

use criterion::{Criterion, criterion_group, criterion_main};
use delaunay::prelude::collections::FastHashSet;
use delaunay::prelude::construction::{DelaunayTriangulation, DelaunayTriangulationBuilder};
use delaunay::prelude::geometry::{AdaptiveKernel, ExactPredicates};
use delaunay::prelude::operations::SuspicionFlags;
use delaunay::prelude::query::jaccard_distance;
use delaunay::prelude::repair::DelaunayRepairPolicy;
use delaunay::prelude::tds::{NeighborSlot, Tds, TopologyOwner};
use delaunay::prelude::validation::{TopologyGuarantee, ValidationPolicy};
use std::hint::black_box;

#[path = "common/bench_utils.rs"]
pub mod bench_utils;
#[path = "common/periodic.rs"]
mod periodic;
#[path = "common/profiling_fixtures.rs"]
pub mod profiling_fixtures;
use bench_utils::{OrAbort, OrAbortWithContext};
use periodic::{site, t2_sites, torus};
use profiling_fixtures::validated_fixture;

type Fan = DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 2>;
type Storage = Tds<(), (), 2>;

/// Use four triangles around a common vertex to expose both interior and boundary queries.
fn fan() -> Fan {
    let vertices: Vec<_> = [[0., 0.], [1., 0.], [0., 1.], [-1., 0.], [0., -1.]]
        .into_iter()
        .enumerate()
        .map(|(i, p)| site(u128::try_from(i).or_abort(), p))
        .collect();
    let dt: Fan = DelaunayTriangulationBuilder::new(&vertices)
        .build()
        .or_abort();
    dt.validate().or_abort();
    assert_eq!((dt.number_of_vertices(), dt.number_of_simplices()), (5, 4));
    dt
}

/// Exercise the combined adjacency index through incidence, degree and neighbor queries.
fn adjacency(dt: &Fan) -> (usize, usize, usize, usize) {
    let index = dt.adjacency().or_abort();
    let mut incidences = 0;
    let mut degrees = 0;
    let mut neighbors = 0;
    for (key, _) in dt.vertices() {
        incidences += index.number_of_adjacent_simplices(key);
        degrees += index.number_of_incident_edges(key);
        index.adjacent_simplices(key).for_each(|s| {
            black_box(s);
        });
        index.incident_edges(key).for_each(|e| {
            black_box(e);
        });
    }
    for (key, _) in dt.simplices() {
        neighbors += index.number_of_simplex_neighbors(key);
        index.simplex_neighbors(key).for_each(|s| {
            black_box(s);
        });
    }
    black_box(index.edges().count());
    (incidences, degrees, neighbors, index.number_of_edges())
}

/// Visit edge endpoints and distinguish interior edges by their incident facets.
fn edges(dt: &Fan) -> (usize, usize) {
    let mut internal = 0;
    let mut facets = 0;
    for edge in dt.edges() {
        let view = dt.edge_view(edge).or_abort();
        black_box((edge.v0(), edge.v1(), edge.endpoints()));
        black_box((view.key(), view.endpoint_keys(), view.vertices()));
        internal += usize::from(dt.try_interior_facet_for_edge_2d(edge).or_abort().is_some());
        facets += dt.try_incident_facets_to_edge_2d(edge).or_abort().count();
    }
    (internal, facets)
}

/// Resolve facet handles through the incidence index, including shared facets.
fn facets(tds: &Storage) -> (usize, usize, usize) {
    let index = tds.build_facet_to_simplices_index().or_abort();
    black_box(index.is_empty());
    let mut boundary = 0;
    let mut incidences = 0;
    for item in index.iter() {
        let key = item.facet_key();
        let item = index.get(&key).or_abort("missing facet");
        incidences += item.incident_simplex_count();
        black_box((
            item.is_one_sided(),
            item.two_sided_handles(),
            index.is_one_sided_facet_key(&key),
        ));
        if let Some(handle) = item.one_sided_handle() {
            let view = handle.view(tds).or_abort();
            let _ = black_box((handle.simplex_key(), handle.facet_index(), view.handle()));
            boundary += usize::from(tds.is_one_sided_facet_with_index(&view, &index).or_abort());
        }
    }
    (index.len(), boundary, incidences)
}

/// Count ridge stars and links to check that the traversal visits both kinds of neighborhood.
fn ridges(dt: &Fan) -> (usize, usize, usize) {
    let mut stars = 0;
    let mut links = 0;
    let mut edges = 0;
    for candidate in dt.ridges() {
        let candidate = candidate.or_abort();
        let query = dt.ridge_query(&candidate).or_abort();
        black_box((
            query.ridge_candidate(),
            query.vertex_keys(),
            query.vertices(),
            query.incident_simplices(),
        ));
        let view = dt.ridge_view(&candidate).or_abort();
        black_box((view.ridge_candidate(), view.vertex_keys(), view.vertices()));
        stars += view.incident_simplices().len();
        for link in view.links().or_abort() {
            links += 1;
            black_box((link.quotient_ridge_candidate(), link.incident_simplices()));
            for vertex in link.lifted_ridge_vertices() {
                black_box((vertex.vertex_key(), vertex.offset(), vertex.is_base()));
            }
            for edge in link.edges() {
                edges += 1;
                black_box((
                    edge.endpoints(),
                    edge.vertex_keys(),
                    edge.is_quotient_self_loop(),
                ));
            }
        }
    }
    (stars, links, edges)
}

/// Follow simplex identifiers and neighbor slots across shared and boundary facets.
fn simplices(tds: &Storage) -> (usize, usize, usize) {
    let mut boundary = 0;
    let mut interior = 0;
    let mut vertices = 0;
    for (key, s) in tds.simplices() {
        black_box((
            s.dim(),
            s.data(),
            s.number_of_vertices(),
            s.vertices(),
            s.periodic_vertex_offsets(),
        ));
        let _ = black_box(s.neighbor_slots());
        black_box(s.vertex_uuids(tds).or_abort());
        for uuid in s.vertex_uuid_iter(tds) {
            black_box(uuid.or_abort());
        }
        let uuid = tds.simplex_uuid_from_key(key).or_abort("simplex ID");
        black_box((s.uuid(), tds.simplex_key_from_uuid(&uuid)));
        for &v in tds.simplex_vertices(key).or_abort() {
            let uuid = tds.vertex_uuid_from_key(v).or_abort("vertex ID");
            black_box((
                tds.vertex_key_from_uuid(&uuid),
                tds.vertex(v),
                tds.contains_vertex_key(v),
            ));
            vertices += usize::from(s.contains_vertex(v));
        }
        for (i, neighbor) in s.neighbors().or_abort("neighbor slots").enumerate() {
            let slot = NeighborSlot::from_neighbor_key(neighbor);
            black_box((s.neighbor_key(i), slot.is_unassigned()));
            boundary += usize::from(slot.is_boundary());
            if let Some(other) = slot.simplex_key() {
                let other = tds.simplex(other).or_abort("adjacent simplex");
                interior += usize::from(s.has_vertex_in_common(other));
                black_box((s == other, s.partial_cmp(other)));
            }
        }
    }
    (vertices, boundary, interior)
}

/// Measure separate incidence, edge and neighbor indexes against the combined index.
fn split_indexes(dt: &Fan) -> (usize, usize, usize) {
    let incidence = dt.incidence();
    let edges = dt.build_edge_index().or_abort();
    let neighbors = dt.build_simplex_neighbor_index().or_abort();
    let degree = dt
        .vertices()
        .map(|(v, _)| {
            incidence.adjacent_simplices(v).for_each(|s| {
                black_box(s);
            });
            incidence.number_of_adjacent_simplices(v)
        })
        .sum();
    let count = dt
        .simplices()
        .map(|(s, _)| {
            neighbors.simplex_neighbors(s).for_each(|n| {
                black_box(n);
            });
            neighbors.number_of_simplex_neighbors(s)
        })
        .sum();
    (edges.number_of_edges(), degree, count)
}

/// Reapply compatible policies so repeated updates preserve the topology guarantee.
fn metadata(dt: &mut Fan) -> bool {
    let guarantee = dt.topology_guarantee();
    let policy = dt.validation_policy();
    dt.try_set_validation_policy(policy).or_abort();
    dt.try_set_topology_guarantee(guarantee).or_abort();
    dt.try_set_global_topology(dt.global_topology()).or_abort();
    dt.set_delaunay_check_policy(dt.delaunay_check_policy());
    black_box((
        dt.topology_kind(),
        dt.as_triangulation().validation_policy(),
        guarantee.requires_vertex_links(),
        guarantee.requires_ridge_links(),
        guarantee.default_validation_policy(),
    ));
    guarantee.is_compatible_with_policy(policy)
}

/// Isolate policy updates, validation scheduling and data writes from mesh construction.
fn bench_metadata(c: &mut Criterion, dt: &Fan) {
    let mut group = c.benchmark_group("topology/policy_2d");
    let mut copy = dt.clone();
    let mut tri = dt.clone().into_triangulation();
    let v = dt.vertices().next().or_abort("vertex").0;
    let s = dt.simplices().next().or_abort("simplex").0;
    assert!(metadata(&mut copy));
    group.bench_function("policy", |b| b.iter(|| metadata(black_box(&mut copy))));
    let schedule = |count| {
        let flags = black_box(SuspicionFlags::default());
        let guarantee = black_box(TopologyGuarantee::default());
        let policy = black_box(ValidationPolicy::default());
        black_box(guarantee);
        (
            policy.should_validate(flags),
            black_box(DelaunayRepairPolicy::default()).should_repair(count),
            dt.delaunay_check_policy().should_check(count),
        )
    };
    assert_eq!(schedule(1), (false, true, false));
    group.bench_function("schedule", |b| b.iter(|| schedule(black_box(1))));
    let mut update = || {
        let vertex = black_box(copy.set_vertex_data(v, Some(())).or_abort());
        let simplex = black_box(copy.set_simplex_data(s, Some(())).or_abort());
        copy.fill_simplex_data(|_, _| ());
        let tri_vertex = black_box(tri.set_vertex_data(v, Some(())).or_abort());
        let tri_simplex = black_box(tri.set_simplex_data(s, Some(())).or_abort());
        (vertex, simplex, tri_vertex, tri_simplex)
    };
    assert_eq!(update(), (None, None, None, None));
    assert_eq!(update(), (Some(()), Some(()), Some(()), Some(())));
    group.bench_function("data", |b| b.iter(&mut update));
    copy.validate().or_abort();
    tri.validate().or_abort();
    group.finish();
}

/// Check traversal counts against the fan's known connectivity before timing.
fn topology(c: &mut Criterion) {
    let dt = fan();
    bench_metadata(c, &dt);
    let tri = dt.as_triangulation();
    let tds = tri.clone().into_tds();
    let mut group = c.benchmark_group("topology/fan_2d");
    assert_eq!(adjacency(&dt), (12, 16, 8, 8));
    assert_eq!(split_indexes(&dt), (8, 12, 8));
    assert_eq!(edges(&dt), (4, 12));
    assert_eq!(facets(&tds), (8, 4, 12));
    assert_eq!(ridges(&dt), (12, 5, 12));
    assert_eq!(simplices(&tds), (12, 4, 8));
    group.bench_function("adjacency", |b| b.iter(|| adjacency(black_box(&dt))));
    group.bench_function("split", |b| b.iter(|| split_indexes(black_box(&dt))));
    group.bench_function("validate", |b| {
        b.iter(|| black_box(&dt).validate().or_abort());
    });
    group.bench_function("boundary", |b| {
        b.iter(|| {
            black_box(&tds)
                .one_sided_facets()
                .or_abort()
                .map(OrAbort::or_abort)
                .count()
        });
    });
    let all: FastHashSet<_> = dt.edges().collect();
    let inner: FastHashSet<_> = dt
        .edges()
        .filter(|&e| dt.try_interior_facet_for_edge_2d(e).or_abort().is_some())
        .collect();
    assert_eq!(
        jaccard_distance(&all, &inner).or_abort().to_bits(),
        0.5_f64.to_bits()
    );
    group.bench_function("jaccard", |b| {
        b.iter(|| jaccard_distance(black_box(&all), black_box(&inner)).or_abort());
    });
    group.bench_function("edges", |b| b.iter(|| edges(black_box(&dt))));
    group.bench_function("facets", |b| b.iter(|| facets(black_box(&tds))));
    group.bench_function("ridges", |b| b.iter(|| ridges(black_box(&dt))));
    group.bench_function("simplices", |b| b.iter(|| simplices(black_box(&tds))));
    let boundary = tds
        .one_sided_facets()
        .or_abort()
        .next()
        .or_abort("boundary")
        .or_abort();
    assert!(tds.is_one_sided_facet(&boundary).or_abort());
    group.bench_function("one_sided", |b| {
        b.iter(|| {
            black_box(&tds)
                .is_one_sided_facet(black_box(&boundary))
                .or_abort()
        });
    });
    let counts = dt.simplex_counts().or_abort();
    let witness = tri.orientation_witness().or_abort();
    assert_eq!((counts.count(1), witness.len()), (8, 4));
    group.bench_function("identity", |b| {
        b.iter(|| {
            let _ = black_box((
                TopologyOwner::topology_owner_id(black_box(&tds)),
                TopologyOwner::topology_generation(black_box(&tds)),
            ));
            let _ = black_box((
                black_box(tri).topology_owner_id(),
                black_box(tri).topology_generation(),
            ));
            let _ = black_box((
                black_box(&dt).topology_owner_id(),
                black_box(&dt).topology_generation(),
            ));
            (
                black_box(&counts).count(1),
                black_box(&witness).len(),
                black_box(&witness).is_empty(),
            )
        });
    });
    group.finish();
}

/// Every simplex contributes one link edge for each omitted pair of slots.
fn mesh_queries<const D: usize>(
    c: &mut Criterion,
    name: &str,
    dt: &DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>,
) where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let data = dt.to_visualization_data().or_abort();
    data.validate().or_abort();
    let simplex_count = dt.number_of_simplices();
    assert_eq!(data.adjacency.len(), simplex_count * (D + 1));
    let queries: Vec<_> = dt
        .ridges()
        .map(|ridge| dt.ridge_query(&ridge.or_abort()).or_abort())
        .collect();
    let link_edges = || {
        black_box(&queries)
            .iter()
            .map(|query| {
                query
                    .links()
                    .or_abort()
                    .iter()
                    .map(|link| link.edges().len())
                    .sum::<usize>()
            })
            .sum::<usize>()
    };
    assert_eq!(link_edges(), simplex_count * D * (D + 1) / 2);
    let mut group = c.benchmark_group(format!("topology/mesh_{name}"));
    group.bench_function("links", |b| b.iter(link_edges));
    group.bench_function("validate_export", |b| {
        b.iter(|| black_box(&data).validate().or_abort());
    });
    group.finish();
}

/// Exercise the same mesh queries on Euclidean simplices and a periodic quotient.
fn meshes(c: &mut Criterion) {
    mesh_queries(c, "2d", &validated_fixture::<2>(128, 42));
    mesh_queries(c, "3d", &validated_fixture::<3>(48, 42));
    mesh_queries(c, "4d", &validated_fixture::<4>(24, 42));
    mesh_queries(c, "5d", &validated_fixture::<5>(16, 42));
    let periodic = torus(&t2_sites());
    periodic.validate().or_abort();
    mesh_queries(c, "t2", &periodic);
}

criterion_group!(benches, topology, meshes);
criterion_main!(benches);
