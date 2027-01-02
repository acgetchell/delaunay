//! Compile coverage for minimal payload bounds on queries, refinement, and borrowed wrappers.

#![forbid(unsafe_code)]

use delaunay::prelude::Triangulation;
use delaunay::prelude::algorithms::{LocateError, locate, locate_with_stats};
use delaunay::prelude::checkpoint::DelaunayCheckpoint;
use delaunay::prelude::collections::SimplexSecondaryMap;
use delaunay::prelude::construction::{
    DedupTolerance, DelaunayIncrementalBuilder, DelaunayTriangulationBuilder, GlobalTopology,
    TopologyGuarantee, Vertex, dedup_vertices_epsilon, dedup_vertices_exact,
    filter_vertices_excluding, try_dedup_vertices_epsilon,
};
use delaunay::prelude::generators::RandomTriangulationBuilder;
use delaunay::prelude::geometry::{
    AdaptiveKernel, Coordinate, CoordinateConversionError, CoordinateValidationError,
    ExactPredicates, FastKernel, Orientation, Point, QualityError, RobustKernel, normalized_volume,
    radius_ratio, simplex_orientation, surface_measure,
};
use delaunay::prelude::insertion::InsertionError;
use delaunay::prelude::pachner::{PachnerMove, PachnerMoves};
use delaunay::prelude::query::{
    CavityBoundary, ConvexHull, ConvexHullFacetView, QueryError, TopologyIndexBuildError,
    extract_edge_set, extract_facet_identifier_set, extract_vertex_coordinate_set,
};
use delaunay::prelude::tds::{
    AllFacetsIter, BoundaryFacetsIter, FacetError, FacetToSimplicesIndex, FacetView,
    OneSidedFacetsIter, Simplex, SimplexFacetsIter, SimplexKey, Tds, TdsBuilder, VertexKey,
    verify_facet_index_consistency,
};
use delaunay::prelude::topology::validation::validate_triangulation_euler;
use delaunay::prelude::triangulation::{TriangulationBuilder, build_initial_simplex};
use delaunay::prelude::validation::InvariantError;
use delaunay::{DelaunayRefinementBuilder, DelaunayTriangulation, RefinementError, vertex};

use num_traits::{NumCast, ToPrimitive};
use serde_json::{from_str, to_string};
use uuid::Uuid;

use std::{
    assert_matches, cell::Cell, fmt::Debug, hash::Hasher, hint::black_box, num::NonZeroUsize,
    rc::Rc,
};

struct Payload;
struct NotAKernel;

#[derive(Clone, PartialEq)]
struct ClonePayload(String);

struct OpaquePayload;

struct CloneOnlyPayload {
    value: usize,
    clones: Rc<Cell<usize>>,
}

impl Clone for CloneOnlyPayload {
    fn clone(&self) -> Self {
        self.clones.set(self.clones.get() + 1);
        Self {
            value: self.value,
            clones: Rc::clone(&self.clones),
        }
    }
}

type NotAKernelTriangulation = Triangulation<NotAKernel, Payload, Payload, 2>;
type NotAKernelDelaunay = DelaunayTriangulation<NotAKernel, Payload, Payload, 2>;
type GenericTrySetTopologyFn =
    fn(&mut NotAKernelTriangulation, GlobalTopology<2>) -> Result<(), InvariantError>;
type QualityMetricsFn =
    fn(&NotAKernelTriangulation, SimplexKey) -> Result<(f64, f64), QualityError>;

fn accepts_generic_try_set(_: GenericTrySetTopologyFn) {}

#[test]
fn payload_bounds_allow_owned_and_borrowed_labels_through_edits() {
    #[derive(Clone)]
    struct Label<'a>(&'a str);

    let name = String::from("original");
    let vertices =
        [[0., 0.], [1., 0.], [0., 1.]].map(|point| vertex!(point; data = Label(&name)).unwrap());
    let mut dt = DelaunayTriangulationBuilder::new(&vertices)
        .simplex_data_type::<String>()
        .build()
        .unwrap();
    let mut labels = SimplexSecondaryMap::new();
    for (key, simplex) in dt.simplices() {
        labels.insert(key, (simplex.uuid(), String::from("triangle")));
    }
    dt.try_fill_simplex_data_from(&labels).unwrap();
    for (key, simplex) in dt.simplices() {
        assert_eq!(simplex.data(), Some(&labels[key].1));
    }
    let center = dt
        .insert_vertex(vertex!([0.2, 0.2]; data = Label("center")).unwrap())
        .unwrap();
    assert_eq!(dt.vertex(center).unwrap().data().unwrap().0, "center");
    dt.validate().unwrap();
    dt.delete_vertex(center).unwrap();
    dt.validate().unwrap();
    assert_eq!(dt.number_of_vertices(), 3);
    assert!(
        dt.vertices()
            .all(|(_, vertex)| vertex.data().unwrap().0 == name)
    );

    let mut tri = dt.into_triangulation();
    let center = tri
        .insert_vertex(vertex!([0.2, 0.2]; data = Label("center")).unwrap())
        .unwrap();
    tri.delete_vertex(center).unwrap();
    tri.validate_realization().unwrap();
    let result = DelaunayRefinementBuilder::new(tri)
        .repair_by_flips()
        .build()
        .map_err(RefinementError::into_reason)
        .unwrap();
    result.triangulation.validate().unwrap();
}

fn check_move_only_edits<const D: usize>()
where
    FastKernel<f64>: ExactPredicates<D>,
{
    struct Label(usize);
    let mut builder =
        DelaunayIncrementalBuilder::<_, Label, OpaquePayload, D>::with_kernel(FastKernel::new());
    for index in 0..=D {
        let mut coords = [0.0; D];
        if index < D {
            coords[index] = 1.0;
        }
        builder
            .insert_vertex(vertex!(coords; data = Label(index)).unwrap())
            .unwrap();
    }
    let mut dt = builder
        .finish()
        .map_err(RefinementError::into_reason)
        .unwrap();
    let center = vertex!([0.1; D]; data = Label(D + 1)).unwrap();
    let uuid = center.uuid();
    let key = dt.insert_vertex(center).unwrap();
    let duplicate = vertex!([0.1; D]; data = Label(D + 2)).unwrap();
    assert_matches!(
        dt.insert_vertex(duplicate),
        Err(InsertionError::DuplicateCoordinates { .. })
    );
    assert_eq!(dt.number_of_vertices(), D + 2);
    assert_eq!(dt.vertex(key).unwrap().uuid(), uuid);
    assert_eq!(dt.vertex(key).unwrap().data().unwrap().0, D + 1);
    dt.validate().unwrap();
    dt.delete_vertex(key).unwrap();
    dt.validate().unwrap();
    assert_eq!(dt.number_of_vertices(), D + 1);
    for (_, vertex) in dt.vertices() {
        let index = vertex
            .point()
            .coords()
            .iter()
            .position(|&x| x > 0.0)
            .unwrap_or(D);
        assert_eq!(vertex.data().unwrap().0, index);
    }
    let refined = DelaunayRefinementBuilder::new(dt.into_triangulation())
        .repair_by_flips()
        .build()
        .map_err(RefinementError::into_reason)
        .unwrap();
    assert!(!refined.outcome.used_fallback_rebuild);
    refined.triangulation.validate().unwrap();
}

#[test]
fn move_only_labels_survive_insertion_duplicate_rejection_and_deletion() {
    check_move_only_edits::<2>();
    check_move_only_edits::<3>();
    check_move_only_edits::<4>();
    check_move_only_edits::<5>();
}

#[test]
fn fallback_rebuild_preserves_owned_vertex_and_simplex_labels() {
    let vertices = [0.0, 1.0].map(|x| vertex!([x]; data = x.to_string()).unwrap());
    let mut dt = DelaunayTriangulationBuilder::new(&vertices)
        .simplex_data_type::<String>()
        .build()
        .unwrap();
    dt.fill_simplex_data(|_, _| String::from("segment"));
    // 1D has no flip implementation, so the requested rebuild must run.
    let result = DelaunayRefinementBuilder::new(dt.into_triangulation())
        .repair_by_flips()
        .fallback_rebuild(true)
        .build()
        .map_err(RefinementError::into_reason)
        .unwrap();
    assert!(result.outcome.used_fallback_rebuild);
    let rebuilt = result.triangulation;
    rebuilt.validate().unwrap();
    assert_eq!(rebuilt.number_of_vertices(), vertices.len());
    for vertex in &vertices {
        let (_, stored) = rebuilt
            .vertices()
            .find(|(_, v)| v.uuid() == vertex.uuid())
            .unwrap();
        assert_eq!(stored.data(), vertex.data());
    }
    assert_eq!(rebuilt.number_of_simplices(), 1);
    let (_, segment) = rebuilt.simplices().next().unwrap();
    assert_eq!(segment.data().map(String::as_str), Some("segment"));
}

#[test]
fn payload_bounds_allow_string_data_in_generated_and_incremental_meshes() {
    let generated =
        RandomTriangulationBuilder::<2>::try_new(NonZeroUsize::new(4).unwrap(), (0., 1.))
            .unwrap()
            .seed(7)
            .vertex_data(String::from("seed"))
            .build()
            .unwrap();
    generated.validate().unwrap();
    assert_eq!(generated.number_of_vertices(), 4);
    for (_, vertex) in generated.vertices() {
        assert_eq!(vertex.data().map(String::as_str), Some("seed"));
    }
    let mut builder = DelaunayIncrementalBuilder::with_kernel(FastKernel::<f64>::new());
    for vertex in generated.vertices().map(|(_, vertex)| vertex.clone()) {
        builder.insert_vertex(vertex).unwrap();
    }
    let rebuilt: DelaunayTriangulation<_, _, (), 2> = builder
        .finish()
        .map_err(RefinementError::into_reason)
        .unwrap();
    rebuilt.validate().unwrap();
    assert_eq!(rebuilt.number_of_vertices(), 4);
    for (_, vertex) in rebuilt.vertices() {
        assert_eq!(vertex.data().map(String::as_str), Some("seed"));
    }
}

#[test]
fn direct_deserialization_borrows_vertex_and_simplex_payloads() {
    let vertices =
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(|coords| vertex!(coords; data = "site").unwrap());
    let json = to_string(&vertices[0]).unwrap();
    let vertex: Vertex<&str, 2> = from_str(&json).unwrap();
    assert_eq!(vertex.data(), Some(&"site"));

    let mut tds = build_initial_simplex::<_, &str, 2>(&vertices).unwrap();
    let key = tds.simplex_keys().next().unwrap();
    tds.set_simplex_data(key, Some("face")).unwrap();
    let json = to_string(&tds).unwrap();
    let decoded: Tds<&str, &str, 2> = from_str(&json).unwrap();
    decoded.validate().unwrap();
    assert_eq!(decoded.number_of_vertices(), 3);
    assert!(decoded.vertices().all(|(_, v)| v.data() == Some(&"site")));
    let (_, simplex) = decoded.simplices().next().unwrap();
    assert_eq!(simplex.data(), Some(&"face"));

    let record = to_string(simplex).unwrap();
    let Err(error) = from_str::<Simplex<OpaquePayload, 2>>(&record) else {
        panic!("standalone simplex must require the owner to resolve its vertices");
    };
    assert!(
        error
            .to_string()
            .contains("standalone Simplex deserialization is unsupported")
    );
}

#[test]
fn kernel_marker_traits_do_not_constrain_coordinates() {
    fn assert_traits<T: Clone + Debug + Default>() {}
    assert_traits::<FastKernel<OpaquePayload>>();
    assert_traits::<RobustKernel<OpaquePayload>>();
    assert_traits::<AdaptiveKernel<OpaquePayload>>();
}

#[test]
fn non_copy_coordinates_still_require_an_exact_round_trip() {
    #[derive(Debug, PartialEq)]
    struct Integer(i64);
    impl ToPrimitive for Integer {
        fn to_i64(&self) -> Option<i64> {
            Some(self.0)
        }

        fn to_u64(&self) -> Option<u64> {
            self.0.to_u64()
        }
    }
    impl NumCast for Integer {
        fn from<T: ToPrimitive>(value: T) -> Option<Self> {
            value.to_i64().map(Self)
        }
    }

    let point = Point::try_from([Integer(-1), Integer(2)]).unwrap();
    assert_eq!(
        Vertex::<(), 2>::try_new([Integer(-1), Integer(2)])
            .unwrap()
            .point(),
        &point
    );
    assert_eq!(point.coords(), &[-1.0, 2.0]);
    assert_matches!(
        Vertex::try_new_with_data([Integer(0), Integer((1_i64 << 53) + 1)], "site"),
        Err(CoordinateConversionError::ConversionFailed {
            coordinate_index: 1,
            ..
        })
    );
}

#[test]
fn kernel_independent_build_and_queries() {
    let vertices = [
        vertex![0.0, 0.0; data = 1.0].unwrap(),
        vertex![1.0, 0.0; data = 2.0].unwrap(),
        vertex![0.0, 1.0; data = 3.0].unwrap(),
    ];
    let tds = build_initial_simplex::<f64, OpaquePayload, 2>(&vertices).unwrap();
    assert_eq!(tds.number_of_vertices(), 3);
    let _ = NotAKernelTriangulation::duplicate_detection_metrics();
    let _ = NotAKernelDelaunay::try_set_topology_guarantee;
    let _ = NotAKernelDelaunay::delaunay_violation_report;
    #[cfg(feature = "diagnostics")]
    let _ = NotAKernelDelaunay::debug_print_first_delaunay_violation;
}

fn storage_methods_compile(tri: &mut NotAKernelTriangulation) {
    let _ = tri.set_vertex_data(VertexKey::default(), Some(Payload));
    let _ = tri.set_simplex_data(SimplexKey::default(), Some(Payload));
}

fn tds_mutation_methods_compile(tds: &mut Tds<Payload, OpaquePayload, 2>) {
    let _ = tds.remove_duplicate_simplices();
}

fn into_tds_compiles(tri: NotAKernelTriangulation) {
    let _: Tds<Payload, Payload, 2> = tri.into_tds();
}

fn triangulation_validation_compiles(tri: &NotAKernelTriangulation) {
    let _ = tri.is_valid_topology();
    let _ = tri.topology_report();
    let _ = tri.validate();
    let _ = tri.validation_report();
    let _ = tri.is_valid_realization();
    let _ = tri.realization_diagnostic();
    let _ = tri.realization_report();
    let _ = tri.validate_realization();
}

fn delaunay_validation_compiles(
    triangulation: &DelaunayTriangulation<FastKernel<f64>, Payload, Payload, 2>,
) {
    let _ = triangulation.is_valid_delaunay();
    let _ = triangulation.delaunay_diagnostic();
    let _ = triangulation.delaunay_report();
    let _ = triangulation.validate();
    let _ = triangulation.validation_report();
}

fn jaccard_extractors_compile(tri: &NotAKernelTriangulation) {
    let _ = extract_vertex_coordinate_set(tri);
    let _ = extract_edge_set(tri);
    let _ = extract_facet_identifier_set(tri);
}

fn convex_hull_constructor_compiles(
    tri: &Triangulation<NotAKernel, CloneOnlyPayload, OpaquePayload, 2>,
) {
    let _ = ConvexHull::try_from_triangulation(tri);
}

fn quality_metrics_compile(
    tri: &NotAKernelTriangulation,
    simplex_key: SimplexKey,
) -> Result<(f64, f64), QualityError> {
    Ok((
        radius_ratio(tri, simplex_key)?,
        normalized_volume(tri, simplex_key)?,
    ))
}

#[derive(Debug, thiserror::Error)]
enum TraitBoundErgonomicsError {
    #[error(transparent)]
    Adjacency {
        #[from]
        source: TopologyIndexBuildError,
    },
    #[error(transparent)]
    Query {
        #[from]
        source: QueryError,
    },
}

struct MinimalCoordinate<const D: usize> {
    coords: [f64; D],
}

impl<const D: usize> Coordinate<D> for MinimalCoordinate<D> {
    fn try_new(coords: [f64; D]) -> Result<Self, CoordinateValidationError> {
        Ok(Self { coords })
    }

    fn to_array(&self) -> [f64; D] {
        self.coords
    }

    fn get(&self, index: usize) -> Option<f64> {
        self.coords.get(index).copied()
    }

    fn validate(&self) -> Result<(), CoordinateValidationError> {
        Ok(())
    }

    fn hash_coordinate<H: Hasher>(&self, state: &mut H) {
        for coord in self.coords {
            state.write_u64(coord.to_bits());
        }
    }

    fn ordered_equals(&self, other: &Self) -> bool {
        self.coords
            .iter()
            .zip(other.coords.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits())
    }
}

/// Exercises both public promotion modes with only the agreed payload capability.
fn check_clone_only_promotion<const D: usize>() {
    let clones = Rc::new(Cell::new(0));
    let vertices: Vec<_> = (0..=D)
        .map(|index| {
            let mut coords = [0.0; D];
            if index > 0 {
                coords[index - 1] = 1.0;
            }
            vertex!(coords; data = CloneOnlyPayload {
                value: index,
                clones: Rc::clone(&clones),
            })
            .unwrap()
        })
        .collect();
    let points: Vec<_> = vertices.iter().map(|vertex| *vertex.point()).collect();
    let mut simplex: Vec<_> = (0..=D).collect();
    if simplex_orientation(&points).unwrap() == Orientation::POSITIVE {
        simplex.swap(0, 1);
    }
    let mut tds = TdsBuilder::new(&vertices, &[simplex])
        .simplex_data_type::<CloneOnlyPayload>()
        .build()
        .unwrap();
    let simplex_key = tds.simplex_keys().next().unwrap();
    tds.set_simplex_data(
        simplex_key,
        Some(CloneOnlyPayload {
            value: D + 1,
            clones: Rc::clone(&clones),
        }),
    )
    .unwrap();
    let original_order = tds.simplex_vertices(simplex_key).unwrap().to_vec();
    let original_owner = tds.topology_owner_id();
    clones.set(0);

    let canonical = TriangulationBuilder::new(tds, FastKernel::new())
        .topology_guarantee(TopologyGuarantee::Pseudomanifold)
        .canonicalizing()
        .build()
        .unwrap_or_else(|failure| panic!("{}", failure.reason()));
    canonical.validate_realization().unwrap();
    assert_ne!(
        canonical.simplex_vertices(simplex_key).unwrap(),
        original_order
    );
    assert_eq!(clones.get(), 0, "canonicalization must not clone payloads");
    let tds = canonical.into_tds();
    assert_eq!(tds.topology_owner_id(), original_owner);
    let generation = tds.generation();
    clones.set(0);

    let strict = TriangulationBuilder::new(tds, FastKernel::new())
        .topology_guarantee(TopologyGuarantee::Pseudomanifold)
        .build()
        .unwrap_or_else(|failure| panic!("{}", failure.reason()));
    strict.validate_realization().unwrap();
    assert_eq!(clones.get(), 0, "strict promotion must not clone payloads");
    let tds = strict.into_tds();
    assert_eq!(tds.topology_owner_id(), original_owner);
    assert_eq!(tds.generation(), generation);
    assert_eq!(tds.number_of_vertices(), vertices.len());
    for (_, vertex) in tds.vertices() {
        let value = vertex.data().unwrap().value;
        assert_eq!(vertex.uuid(), vertices[value].uuid());
        assert_eq!(
            vertex.point().to_array().map(f64::to_bits),
            vertices[value].point().to_array().map(f64::to_bits)
        );
    }
    assert_eq!(
        tds.simplex(simplex_key).unwrap().data().unwrap().value,
        D + 1
    );
}

macro_rules! clone_only_promotion_tests {
    ($dim:literal) => {
        pastey::paste! {
            #[test]
            fn [<triangulation_promotion_accepts_clone_only_payloads_ $dim d>]() {
                check_clone_only_promotion::<$dim>();
            }
        }
    };
}

clone_only_promotion_tests!(2);
clone_only_promotion_tests!(3);
clone_only_promotion_tests!(4);
clone_only_promotion_tests!(5);

#[test]
fn convex_hull_preserves_nan_payloads() {
    let vertices = [
        vertex![0.0, 0.0; data = f64::NAN].unwrap(),
        vertex![1.0, 0.0; data = f64::NAN].unwrap(),
        vertex![0.0, 1.0; data = f64::NAN].unwrap(),
    ];
    let tds = TdsBuilder::new(&vertices, &[vec![0, 1, 2]])
        .build()
        .unwrap();
    let triangulation = TriangulationBuilder::new(tds, FastKernel::new())
        .canonicalizing()
        .build()
        .unwrap();
    let hull = ConvexHull::try_from_triangulation(&triangulation).unwrap();
    assert_eq!(hull.facets().count(), 3);
    assert_eq!(hull.number_of_vertices(), 3);
    for vertex in hull.facets().flat_map(ConvexHullFacetView::vertices) {
        assert!(vertex.data().unwrap().is_nan());
        assert!(vertices.iter().any(|source| source.uuid() == vertex.uuid()));
    }
}

#[test]
fn payload_independent_debug_and_topology_reports_have_minimal_bounds() {
    fn assert_debug<T: Debug>() {}
    fn topology_report<K, U, V, const D: usize>(builder: &DelaunayIncrementalBuilder<K, U, V, D>) {
        let _ = builder.owner_topology_report();
    }
    fn check<const D: usize>()
    where
        FastKernel<f64>: ExactPredicates<D>,
    {
        assert_debug::<CavityBoundary<'_, Payload, OpaquePayload, D>>();
        assert_debug::<DelaunayCheckpoint<Payload, OpaquePayload, D>>();
        assert_debug::<TdsBuilder<'_, (), D, OpaquePayload>>();
        let builder: DelaunayIncrementalBuilder<_, Payload, OpaquePayload, D> =
            DelaunayIncrementalBuilder::with_kernel(FastKernel::new());
        topology_report(&builder);
        assert!(builder.owner_topology_report().is_none());
        let owner = builder
            .finish()
            .map_err(RefinementError::into_reason)
            .unwrap();
        assert_eq!(owner.number_of_vertices(), 0);
        owner.validate().unwrap();
    }
    check::<2>();
    check::<3>();
    check::<4>();
    check::<5>();
}

#[test]
fn coordinate_trait_has_minimal_bounds() {
    let coordinate = MinimalCoordinate::<2>::try_new([1.0, 2.0]).unwrap();

    assert_eq!(
        coordinate.to_array().map(f64::to_bits),
        [1.0_f64.to_bits(), 2.0_f64.to_bits()]
    );
    assert_eq!(coordinate.get(1), Some(2.0));
}

#[test]
fn vertex_uuid_constructor_accepts_non_datatype_payloads() {
    let point = Point::<2>::try_new([1.0, 2.0]).unwrap();
    let uuid = Uuid::from_u128(0x67e5_5044_10b1_426f_9247_bb68_0e5f_e0c8);

    let vertex = Vertex::<Payload, 2>::try_new_with_uuid(point, uuid, Some(Payload)).unwrap();

    assert_eq!(vertex.uuid(), uuid);
    assert!(vertex.data().is_some());
}

#[test]
fn triangulation_types_do_not_require_kernel_bounds() {
    let generic: Option<NotAKernelTriangulation> = None;
    let delaunay: Option<NotAKernelDelaunay> = None;

    assert!(generic.is_none());
    assert!(delaunay.is_none());
}

#[test]
fn storage_and_validation_methods_have_payload_agnostic_contracts() {
    let storage: fn(&mut NotAKernelTriangulation) = storage_methods_compile;
    let tds_mutation: fn(&mut Tds<Payload, OpaquePayload, 2>) = tds_mutation_methods_compile;
    let demotion: fn(NotAKernelTriangulation) = into_tds_compiles;
    let triangulation_validation: fn(&NotAKernelTriangulation) = triangulation_validation_compiles;
    let delaunay_validation: fn(&DelaunayTriangulation<FastKernel<f64>, Payload, Payload, 2>) =
        delaunay_validation_compiles;

    black_box((
        storage,
        tds_mutation,
        demotion,
        triangulation_validation,
        delaunay_validation,
    ));
}

#[test]
fn jaccard_and_convex_hull_extractors_have_minimal_payload_bounds() {
    let jaccard: fn(&NotAKernelTriangulation) = jaccard_extractors_compile;
    let hull: fn(&Triangulation<NotAKernel, CloneOnlyPayload, OpaquePayload, 2>) =
        convex_hull_constructor_compiles;

    black_box((jaccard, hull));
}

#[test]
fn quality_metrics_do_not_require_kernel_or_payload_bounds() {
    let contract: QualityMetricsFn = quality_metrics_compile;

    black_box(contract);
}

#[test]
fn triangulation_promotion_accepts_non_clone_payloads() {
    fn promote<const D: usize>(tds: Tds<Payload, OpaquePayload, D>, canonicalize: bool) {
        let builder = TriangulationBuilder::new(tds, FastKernel::new());
        let builder = if canonicalize {
            builder.canonicalizing()
        } else {
            builder
        };
        let _ = builder.build();
    }

    black_box((promote::<2>, promote::<3>, promote::<4>, promote::<5>));
}

#[test]
fn strict_delaunay_refinement_accepts_opaque_payloads() {
    fn refine<const D: usize>(tri: Triangulation<FastKernel<f64>, Payload, OpaquePayload, D>) {
        let _ = DelaunayRefinementBuilder::new(tri).build();
    }

    black_box((refine::<2>, refine::<3>, refine::<4>, refine::<5>));
}

#[test]
fn local_facet_diagnostics_do_not_require_kernel_or_payload_bounds() {
    fn query<const D: usize>(tri: &Triangulation<NotAKernel, Payload, OpaquePayload, D>) {
        let _ = tri.has_local_facet_issues(&[]);
    }

    black_box((query::<2>, query::<3>, query::<4>, query::<5>));
}

#[test]
fn borrowed_wrappers_have_payload_agnostic_clone_and_copy_contracts() {
    fn assert_clone<T: Clone>() {}
    fn assert_copy<T: Copy>() {}

    fn assert_contracts<const D: usize>() {
        assert_clone::<FacetToSimplicesIndex<'_, Payload, OpaquePayload, D>>();
        assert_clone::<SimplexFacetsIter<'_, Payload, OpaquePayload, D>>();
        assert_clone::<AllFacetsIter<'_, Payload, OpaquePayload, D>>();
        assert_clone::<BoundaryFacetsIter<'_, Payload, OpaquePayload, D>>();
        assert_clone::<OneSidedFacetsIter<'_, Payload, OpaquePayload, D>>();
        assert_copy::<ConvexHullFacetView<'_, Payload, D>>();
        assert_copy::<TdsBuilder<'_, Payload, D, OpaquePayload>>();
    }

    assert_contracts::<2>();
    assert_contracts::<3>();
    assert_contracts::<4>();
    assert_contracts::<5>();
}

#[test]
fn pachner_flip_preserves_non_copy_vertex_data_with_opaque_simplex_payloads() {
    let vertices = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        .map(|point| vertex!(point; data = format!("{point:?}")).unwrap());
    let tds = TdsBuilder::new(&vertices, &[vec![0, 1, 2], vec![0, 2, 3]])
        .simplex_data_type::<OpaquePayload>()
        .build()
        .unwrap();
    let mut tri = TriangulationBuilder::new(tds, FastKernel::new())
        .build()
        .map_err(RefinementError::into_reason)
        .unwrap();
    let (key, simplex) = tri.simplices().next().unwrap();
    let slot = simplex
        .neighbors()
        .unwrap()
        .position(|neighbor| neighbor.is_some())
        .unwrap();
    let facet = tri.facet_handle(key, u8::try_from(slot).unwrap()).unwrap();
    let info = tri
        .propose_pachner(PachnerMove::K2 { facet })
        .unwrap()
        .attempt_on(&mut tri)
        .unwrap();
    assert_eq!(info.new_simplices.len(), 2);
    tri.validate().unwrap();
    for (_, vertex) in tri.vertices() {
        assert_eq!(
            vertex.data(),
            Some(&format!("{:?}", vertex.point().coords()))
        );
    }
}

#[test]
fn facet_iterator_and_index_clones_preserve_borrowed_state() {
    let vertices = [
        vertex![0.0, 0.0; data = ClonePayload("first".to_owned())].unwrap(),
        vertex![1.0, 0.0; data = ClonePayload("second".to_owned())].unwrap(),
        vertex![0.0, 1.0; data = ClonePayload("third".to_owned())].unwrap(),
    ];
    let simplices = [vec![0, 1, 2]];
    let tds = TdsBuilder::new(&vertices, &simplices)
        .simplex_data_type::<OpaquePayload>()
        .build()
        .unwrap();
    let simplex_key = tds.simplices().next().unwrap().0;
    let mut facets = tds.try_simplex_facets(simplex_key).unwrap();
    let first = facets.next().unwrap().unwrap().key();
    let cloned = facets.clone();
    let remaining: Vec<_> = facets.map(|facet| facet.unwrap().key()).collect();

    assert_eq!(remaining.len(), 2);
    assert!(!remaining.contains(&first));
    assert_eq!(
        cloned.map(|facet| facet.unwrap().key()).collect::<Vec<_>>(),
        remaining
    );

    let index = tds.build_facet_to_simplices_index().unwrap();
    let cloned_index = index.clone();
    assert_eq!(index.len(), 3);
    assert_eq!(cloned_index.len(), index.len());
    for incidence in index.iter() {
        let cloned_incidence = cloned_index.get(&incidence.facet_key()).unwrap();
        assert_eq!(cloned_incidence.incident_simplex_count(), 1);
        assert_eq!(
            cloned_incidence.one_sided_handle(),
            incidence.one_sided_handle()
        );
    }
}

#[test]
fn tds_builder_clones_non_datatype_vertex_payloads() {
    let vertices = [
        vertex![0.0, 0.0; data = ClonePayload("first".to_owned())].unwrap(),
        vertex![1.0, 0.0; data = ClonePayload("second".to_owned())].unwrap(),
        vertex![0.0, 1.0; data = ClonePayload("third".to_owned())].unwrap(),
    ];
    let simplices = [vec![0, 1, 2]];

    let builder = TdsBuilder::new(&vertices, &simplices).simplex_data_type::<OpaquePayload>();

    // Reusing the consuming builder copies only its borrowed inputs, not either payload type.
    for tds in [builder.build().unwrap(), builder.build().unwrap()] {
        let mut payloads: Vec<_> = tds
            .vertices()
            .map(|(_, vertex)| vertex.data().map(|payload| payload.0.as_str()))
            .collect();
        payloads.sort_unstable();

        assert_eq!(payloads, [Some("first"), Some("second"), Some("third")]);
    }
}

#[test]
fn deduplication_clones_and_preserves_first_noncopy_payload() {
    let vertices = [
        vertex![0.0, 0.0; data = ClonePayload("first".to_owned())].unwrap(),
        vertex![0.0, 0.0; data = ClonePayload("duplicate".to_owned())].unwrap(),
        vertex![1.0, 0.0; data = ClonePayload("other".to_owned())].unwrap(),
    ];

    let tolerance = DedupTolerance::try_new(1.0).unwrap();
    let typed = dedup_vertices_epsilon(&vertices, tolerance);
    let raw = try_dedup_vertices_epsilon(&vertices, 1.0).unwrap();
    for result in [&typed, &raw] {
        let payloads: Vec<_> = result
            .iter()
            .map(|vertex| vertex.data().unwrap().0.as_str())
            .collect();
        assert_eq!(payloads, ["first", "other"]);
    }
    let deduplicated = dedup_vertices_exact(&vertices);
    let filtered = filter_vertices_excluding(&vertices, &vertices[2..]);

    assert_eq!(deduplicated.len(), 2);
    assert_eq!(
        deduplicated[0].data().map(|payload| payload.0.as_str()),
        Some("first")
    );
    assert_eq!(filtered.len(), 2);
    assert_eq!(
        filtered[0].data().map(|payload| payload.0.as_str()),
        Some("first")
    );
}

#[test]
fn triangulation_topology_metadata_setter_does_not_require_kernel_bounds() {
    accepts_generic_try_set(
        Triangulation::<NotAKernel, Payload, Payload, 2>::try_set_global_topology,
    );
}

#[test]
fn read_only_topology_apis_accept_non_datatype_payloads() {
    fn triangulation_queries_compile(tri: &Triangulation<FastKernel<f64>, Payload, Payload, 2>) {
        let _ = tri.number_of_vertices();
        let _ = tri.number_of_simplices();
        let _ = tri.boundary_facets();
        let _ = tri.incidence();
        let _ = tri.build_edge_index();
        let _ = tri.build_simplex_neighbor_index();
    }
    let compile_contract: fn(&Triangulation<FastKernel<f64>, Payload, Payload, 2>) =
        triangulation_queries_compile;
    black_box(compile_contract);

    let tds: Tds<Payload, Payload, 2> = Tds::empty();
    assert!(tds.build_facet_to_simplices_index().unwrap().is_empty());
    assert_eq!(tds.number_of_one_sided_facets().unwrap(), 0);

    let topology = validate_triangulation_euler(&tds, GlobalTopology::Euclidean).unwrap();
    assert!(topology.is_valid());
}

#[test]
fn locate_and_conflict_apis_accept_non_datatype_payloads() {
    fn owner_queries_compile(
        tri: &Triangulation<FastKernel<f64>, Payload, Payload, 2>,
        dt: &DelaunayTriangulation<FastKernel<f64>, Payload, Payload, 2>,
        point: &Point<2>,
    ) {
        let _ = tri.locate(point, None);
        let _ = tri.locate_with_stats(point, None);
        let _ = tri.find_conflict_region(point, SimplexKey::default());
        let _ = dt.locate(point, None);
        let _ = dt.locate_with_stats(point, None);
        let _ = dt.find_conflict_region(point, SimplexKey::default());
    }
    type OwnerQueriesCompileFn = fn(
        &Triangulation<FastKernel<f64>, Payload, Payload, 2>,
        &DelaunayTriangulation<FastKernel<f64>, Payload, Payload, 2>,
        &Point<2>,
    );
    let compile_contract: OwnerQueriesCompileFn = owner_queries_compile;
    black_box(compile_contract);

    let point = Point::try_new([0.25, 0.25]).unwrap();
    let kernel = FastKernel::new();
    let tds: Tds<Payload, Payload, 2> = Tds::empty();

    assert_matches!(
        locate(&tds, &kernel, &point, None),
        Err(LocateError::EmptyTriangulation)
    );
    assert_matches!(
        locate_with_stats(&tds, &kernel, &point, None),
        Err(LocateError::EmptyTriangulation)
    );
}

#[test]
fn tds_equality_accepts_non_datatype_payloads() {
    let left: Tds<Payload, Payload, 2> = Tds::empty();
    let right: Tds<Payload, Payload, 2> = Tds::empty();

    assert!(left == right);
}

#[test]
fn delaunay_query_wrappers_accept_non_datatype_payloads() {
    // Compile-only contract: `Payload` deliberately does not implement `DataType`.
    fn queries_compile(
        dt: &mut DelaunayTriangulation<FastKernel<f64>, Payload, Payload, 2>,
    ) -> Result<(), TraitBoundErgonomicsError> {
        let _ = dt.number_of_vertices();
        let _ = dt.number_of_simplices();
        let _ = dt.topology_guarantee();
        let _ = dt.global_topology();
        let _ = dt.topology_kind();
        dt.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();
        let _ = dt.try_set_global_topology(GlobalTopology::Euclidean);
        let _ = dt.facets();
        let _ = dt.edges();
        let _ = dt.incident_edges(VertexKey::default());
        let _ = dt.simplex_neighbors(SimplexKey::default());
        let _ = dt.simplex_vertices(SimplexKey::default());
        let _ = dt.vertex_coords(VertexKey::default());
        let incidence = dt.incidence();
        let edge_index = dt.build_edge_index()?;
        let neighbor_index = dt.build_simplex_neighbor_index()?;
        black_box(incidence.number_of_adjacent_simplices(VertexKey::default()));
        black_box(edge_index.number_of_edges());
        black_box(neighbor_index.number_of_simplex_neighbors(SimplexKey::default()));
        Ok(())
    }
    type QueriesCompileFn = fn(
        &mut DelaunayTriangulation<FastKernel<f64>, Payload, Payload, 2>,
    ) -> Result<(), TraitBoundErgonomicsError>;
    let compile_contract: QueriesCompileFn = queries_compile;
    black_box(compile_contract);

    let empty: DelaunayTriangulation<_, (), (), 2> =
        DelaunayIncrementalBuilder::new().finish().unwrap();
    let point = Point::try_new([0.25, 0.25]).unwrap();
    assert_eq!(empty.number_of_vertices(), 0);
    assert_matches!(
        empty.locate(&point, None),
        Err(LocateError::EmptyTriangulation)
    );
}

#[test]
fn facet_index_consistency_accepts_non_datatype_payloads() {
    let tds: Tds<Payload, Payload, 2> = Tds::empty();

    assert_matches!(
        verify_facet_index_consistency(&tds, SimplexKey::default(), SimplexKey::default(), 0),
        Err(FacetError::SimplexNotFoundInTriangulation)
    );
}

#[test]
fn facet_views_accept_non_datatype_payloads() {
    let tds: Tds<Payload, Payload, 2> = Tds::empty();

    assert_matches!(
        tds.try_simplex_facets(SimplexKey::default()).err(),
        Some(FacetError::SimplexNotFoundInTriangulation)
    );
}

#[test]
fn surface_measure_accepts_non_datatype_facet_views() {
    let facets: [FacetView<'_, Payload, Payload, 2>; 0] = [];
    let measure = surface_measure(&facets).unwrap();

    assert!(measure.abs() <= f64::EPSILON);
}
