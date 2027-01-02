//! Public mesh and visualization export tests.

#![forbid(unsafe_code)]

use delaunay::prelude::construction::{
    DelaunayError, DelaunayResult, DelaunayTriangulationBuilder,
    DelaunayTriangulationConstructionError, TopologyGuarantee, Vertex, vertex,
};
use delaunay::prelude::export::{
    AdjacencyRecord, InvalidCoordinateValue, PeriodicVisualizationData, SimplexRecord,
    VISUALIZATION_SCHEMA, VISUALIZATION_SCHEMA_VERSION, ValidatedVisualizationData, VertexRecord,
    VisualizationData, VisualizationDataValidationError, VisualizationExportError,
    VisualizationMetadata, VisualizationTopologyGuarantee, VisualizationTopologyKind,
};
use delaunay::prelude::geometry::{
    AdaptiveKernel, CoordinateConversionError, ExactPredicates, RobustKernel,
};
use delaunay::prelude::topology::spaces::{TopologyKind, ToroidalDomainError};

use approx::assert_ulps_eq;
use serde::{Deserialize, Serialize};
use serde_json::{Error as JsonError, Value as JsonValue};
use uuid::Uuid;

use std::{
    assert_matches,
    collections::{BTreeMap, HashMap, HashSet},
    error::Error as StdError,
};

#[derive(Debug, thiserror::Error)]
enum MeshExportTestError {
    #[error(transparent)]
    Delaunay(#[from] DelaunayError),
    #[error(transparent)]
    Construction(#[from] DelaunayTriangulationConstructionError),
    #[error(transparent)]
    Coordinate(#[from] CoordinateConversionError),
    #[error(transparent)]
    Domain(#[from] ToroidalDomainError),
    #[error(transparent)]
    Export(#[from] VisualizationExportError),
    #[error(transparent)]
    Validation(#[from] VisualizationDataValidationError),
    #[error(transparent)]
    Serde(#[from] JsonError),
}

struct OpaqueAttribute;

#[derive(Debug, PartialEq, Deserialize, Serialize)]
struct NonDefaultAttribute;

fn sample_export() -> DelaunayResult<VisualizationData<2>> {
    let vertices = vec![
        vertex![0.0, 0.0]?,
        vertex![2.0, 0.0]?,
        vertex![0.0, 2.0]?,
        vertex![0.25, 0.25]?,
    ];
    let triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;

    Ok(triangulation.to_visualization_data()?)
}

/// Builds the minimal affinely spanning fixture used by the dimension sweep.
fn sample_vertices_for_dimension<const D: usize>() -> Result<Vec<Vertex<(), D>>, MeshExportTestError>
{
    let mut vertices = Vec::with_capacity(D + 2);
    vertices.push(vertex!([0.0; D])?);
    for axis in 0..D {
        let mut coords = [0.0; D];
        coords[axis] = 1.0;
        vertices.push(vertex!(coords)?);
    }
    vertices.push(vertex!([0.125; D])?);
    Ok(vertices)
}

/// Exports one dimension-sweep fixture through the public builder path.
fn sample_export_for_dimension<const D: usize>() -> Result<VisualizationData<D>, MeshExportTestError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let vertices = sample_vertices_for_dimension::<D>()?;
    let triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
    Ok(triangulation.to_visualization_data()?)
}

/// Builds a raw DTO where distinct facets reciprocate a self-neighbor link.
fn reciprocal_self_neighbor_export() -> VisualizationData<2> {
    let vertex_ids = [
        Uuid::from_u128(0x1000_0000_0000_0000_0000_0000_0000_0001),
        Uuid::from_u128(0x1000_0000_0000_0000_0000_0000_0000_0002),
        Uuid::from_u128(0x1000_0000_0000_0000_0000_0000_0000_0003),
    ];
    let simplex_id = Uuid::from_u128(0x2000_0000_0000_0000_0000_0000_0000_0001);

    VisualizationData {
        metadata: VisualizationMetadata {
            schema: VISUALIZATION_SCHEMA.to_owned(),
            schema_version: VISUALIZATION_SCHEMA_VERSION,
            producer: "delaunay-test".to_owned(),
            dimension: 2,
            vertex_count: vertex_ids.len(),
            simplex_count: 1,
            topology_kind: VisualizationTopologyKind::Euclidean,
            topology_guarantee: VisualizationTopologyGuarantee::Pseudomanifold,
            attributes: None,
        },
        vertices: vec![
            VertexRecord {
                id: vertex_ids[0],
                coordinates: vec![0.0, 0.0],
                attributes: None,
            },
            VertexRecord {
                id: vertex_ids[1],
                coordinates: vec![1.0, 0.0],
                attributes: None,
            },
            VertexRecord {
                id: vertex_ids[2],
                coordinates: vec![0.0, 1.0],
                attributes: None,
            },
        ],
        simplices: vec![SimplexRecord {
            id: simplex_id,
            vertex_ids: vertex_ids.to_vec(),
            attributes: None,
        }],
        adjacency: vec![
            AdjacencyRecord {
                simplex_id,
                facet_index: 0,
                neighbor_simplex_id: Some(simplex_id),
                attributes: None,
            },
            AdjacencyRecord {
                simplex_id,
                facet_index: 1,
                neighbor_simplex_id: Some(simplex_id),
                attributes: None,
            },
            AdjacencyRecord {
                simplex_id,
                facet_index: 2,
                neighbor_simplex_id: None,
                attributes: None,
            },
        ],
        periodic: None,
    }
}

/// Triangulates one fundamental square along its diagonal, identifying corners.
fn one_vertex_torus_export() -> VisualizationData<2> {
    let vertex_id = Uuid::from_u128(1);
    let simplex_ids = [Uuid::from_u128(2), Uuid::from_u128(3)];
    VisualizationData {
        metadata: VisualizationMetadata {
            schema: VISUALIZATION_SCHEMA.to_owned(),
            schema_version: VISUALIZATION_SCHEMA_VERSION,
            producer: "delaunay-test".to_owned(),
            dimension: 2,
            vertex_count: 1,
            simplex_count: 2,
            topology_kind: VisualizationTopologyKind::Toroidal,
            topology_guarantee: VisualizationTopologyGuarantee::PLManifold,
            attributes: None,
        },
        vertices: vec![VertexRecord {
            id: vertex_id,
            coordinates: vec![0.0, 0.0],
            attributes: None,
        }],
        simplices: simplex_ids
            .iter()
            .map(|id| SimplexRecord {
                id: *id,
                vertex_ids: vec![vertex_id; 3],
                attributes: None,
            })
            .collect(),
        adjacency: simplex_ids
            .iter()
            .enumerate()
            .flat_map(|(index, id)| {
                let neighbor_simplex_id = Some(simplex_ids[1 - index]);
                (0..3).map(move |facet_index| AdjacencyRecord {
                    simplex_id: *id,
                    facet_index,
                    neighbor_simplex_id,
                    attributes: None,
                })
            })
            .collect(),
        periodic: Some(PeriodicVisualizationData {
            periods: vec![2.0, 3.0],
            simplex_vertex_offsets: BTreeMap::from([
                (simplex_ids[0], vec![vec![0, 0], vec![1, 0], vec![1, 1]]),
                (simplex_ids[1], vec![vec![0, 0], vec![1, 1], vec![0, 1]]),
            ]),
        }),
    }
}

#[test]
fn mesh_import_preserves_integer_coordinates_and_periods() {
    let mut raw = serde_json::to_value(one_vertex_torus_export()).unwrap();
    for path in ["/vertices/0/coordinates/1", "/periodic/periods/1"] {
        for integer in [9_007_199_254_740_993_i64, -9_007_199_254_740_993] {
            *raw.pointer_mut(path).unwrap() = integer.into();
            let error = serde_json::from_value::<VisualizationData<2>>(raw.clone())
                .expect_err("a rounded coordinate or period changes the mesh");
            assert!(error.to_string().contains("index 1"), "{error}");
            assert!(error.to_string().contains(&integer.to_string()), "{error}");
        }
        *raw.pointer_mut(path).unwrap() = 9_007_199_254_740_994_i64.into();
    }
    let mesh = serde_json::from_value::<VisualizationData<2>>(raw)
        .unwrap()
        .into_validated()
        .unwrap();
    let exact = 9_007_199_254_740_994.0_f64.to_bits();
    assert_eq!(mesh.vertices()[0].coordinates[1].to_bits(), exact);
    assert_eq!(
        mesh.as_raw().periodic.as_ref().unwrap().periods[1].to_bits(),
        exact
    );
}

/// Checks text-codec precision separately from the export's exact source copy.
fn assert_mesh_json_round_trip<const D: usize>(
    export: &VisualizationData<D>,
) -> Result<(), MeshExportTestError> {
    let decoded: VisualizationData<D> = serde_json::from_str(&serde_json::to_string(export)?)?;
    let decoded = decoded.into_validated()?.into_raw();
    assert_eq!(decoded.metadata, export.metadata);
    assert_eq!(decoded.simplices, export.simplices);
    assert_eq!(decoded.adjacency, export.adjacency);
    assert_eq!(
        serde_json::to_value(&decoded.periodic)?,
        serde_json::to_value(&export.periodic)?
    );
    assert_eq!(decoded.vertices.len(), export.vertices.len());
    // Without float_roundtrip the default serde_json decimal parser can differ
    // by one ULP on this fixture. Preserve every other field exactly and admit
    // no absolute tolerance for the parsed coordinates.
    for (decoded_vertex, exported_vertex) in decoded.vertices.iter().zip(&export.vertices) {
        assert_eq!(decoded_vertex.id, exported_vertex.id);
        assert_eq!(decoded_vertex.attributes, exported_vertex.attributes);
        assert_eq!(
            decoded_vertex.coordinates.len(),
            exported_vertex.coordinates.len()
        );
        for (decoded_coordinate, exported_coordinate) in decoded_vertex
            .coordinates
            .iter()
            .zip(&exported_vertex.coordinates)
        {
            assert_ulps_eq!(
                *decoded_coordinate,
                *exported_coordinate,
                epsilon = 0.0,
                max_ulps = 1
            );
        }
    }
    Ok(())
}

/// Verifies const-generic export invariants and serde round-trip behavior.
fn assert_mesh_export_round_trip_for_dimension<const D: usize>() -> Result<(), MeshExportTestError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let export = sample_export_for_dimension::<D>()?;
    assert_eq!(export.metadata.dimension, D);
    assert_eq!(export.metadata.vertex_count, export.vertices.len());
    assert_eq!(export.metadata.simplex_count, export.simplices.len());
    assert_eq!(export.adjacency.len(), export.simplices.len() * (D + 1));
    assert_connectivity_ids_exist(&export);
    export.validate()?;

    let json = serde_json::to_string(&export)?;
    let decoded: VisualizationData<D> = serde_json::from_str(&json)?;
    assert_connectivity_ids_exist(&decoded);
    decoded.validate()?;
    Ok(())
}

fn assert_connectivity_ids_exist<const D: usize>(export: &VisualizationData<D>) {
    let vertex_ids: HashSet<_> = export.vertices.iter().map(|vertex| vertex.id).collect();
    let simplex_ids: HashSet<_> = export.simplices.iter().map(|simplex| simplex.id).collect();

    assert_eq!(vertex_ids.len(), export.vertices.len());
    assert_eq!(simplex_ids.len(), export.simplices.len());

    for simplex in &export.simplices {
        assert_eq!(simplex.vertex_ids.len(), D + 1);
        for vertex_id in &simplex.vertex_ids {
            assert!(
                vertex_ids.contains(vertex_id),
                "simplex {} references missing vertex {}",
                simplex.id,
                vertex_id
            );
        }
    }

    for adjacency in &export.adjacency {
        assert!(
            simplex_ids.contains(&adjacency.simplex_id),
            "adjacency references missing simplex {}",
            adjacency.simplex_id
        );
        assert!(adjacency.facet_index < D + 1);
        if let Some(neighbor_id) = adjacency.neighbor_simplex_id {
            assert!(
                simplex_ids.contains(&neighbor_id),
                "adjacency references missing neighbor {neighbor_id}"
            );
        }
    }
}

fn assert_neighbor_links_are_symmetric(export: &VisualizationData<2>) {
    let neighbor_links: HashSet<_> = export
        .adjacency
        .iter()
        .filter_map(|adjacency| {
            adjacency
                .neighbor_simplex_id
                .map(|neighbor_id| (adjacency.simplex_id, neighbor_id))
        })
        .collect();

    for &(simplex_id, neighbor_id) in &neighbor_links {
        assert!(
            neighbor_links.contains(&(neighbor_id, simplex_id)),
            "neighbor link {simplex_id} -> {neighbor_id} is not reciprocal"
        );
    }
}

const fn assert_send_sync_unpin<T: Send + Sync + Unpin>() {}

#[test]
fn mesh_export_json_contains_schema_ids_and_connectivity() -> Result<(), MeshExportTestError> {
    let export = sample_export()?;

    assert_eq!(export.metadata.schema, VISUALIZATION_SCHEMA);
    assert_eq!(export.metadata.schema_version, VISUALIZATION_SCHEMA_VERSION);
    assert_eq!(export.metadata.producer, "delaunay");
    assert_eq!(export.metadata.dimension, 2);
    assert_eq!(export.metadata.vertex_count, export.vertices.len());
    assert_eq!(export.metadata.simplex_count, export.simplices.len());
    export.validate()?;
    assert_eq!(export.vertices.len(), 4);
    assert_ne!(export.simplices.as_slice(), []);
    assert_eq!(export.adjacency.len(), export.simplices.len() * 3);

    assert_connectivity_ids_exist(&export);
    assert_neighbor_links_are_symmetric(&export);

    let json = serde_json::to_value(&export)?;
    assert_eq!(json["metadata"]["schema"], VISUALIZATION_SCHEMA);
    assert_eq!(
        json["metadata"]["schema_version"],
        VISUALIZATION_SCHEMA_VERSION
    );
    assert_eq!(json["metadata"]["dimension"], 2);
    assert!(
        json["vertices"]
            .as_array()
            .is_some_and(|vertices| !vertices.is_empty())
    );
    assert!(
        json["simplices"]
            .as_array()
            .is_some_and(|simplices| !simplices.is_empty())
    );
    assert!(
        json["adjacency"]
            .as_array()
            .is_some_and(|adjacency| !adjacency.is_empty())
    );

    Ok(())
}

#[test]
fn mesh_export_periodic_source_retains_domain_and_ordered_offsets()
-> Result<(), MeshExportTestError> {
    let vertices = (0_u32..7)
        .map(|index| {
            let index = f64::from(index);
            vertex!([
                0.9_f64.mul_add(((index + 1.0) * 0.618_033_988_749_894_8).fract(), 0.05),
                0.9_f64.mul_add(((index + 1.0) * 0.414_213_562_373_095_03).fract(), 0.05),
            ])
        })
        .collect::<Result<Vec<_>, _>>()?;
    let triangulation = DelaunayTriangulationBuilder::new(&vertices)
        .try_toroidal([1.0; 2])?
        .build_with_kernel(&RobustKernel::new())?;
    let export = triangulation.to_visualization_data()?;
    export.validate()?;
    for (_, vertex) in triangulation.vertices() {
        let record = export
            .vertices
            .iter()
            .find(|record| record.id == vertex.uuid())
            .expect("exported source vertex");
        assert_eq!(
            record
                .coordinates
                .iter()
                .map(|coordinate| coordinate.to_bits())
                .collect::<Vec<_>>(),
            vertex.point().coords().map(f64::to_bits).to_vec()
        );
    }
    let periodic = export
        .periodic
        .as_ref()
        .expect("toroidal exports need realization data");
    assert_eq!(
        periodic
            .periods
            .iter()
            .map(|period| period.to_bits())
            .collect::<Vec<_>>(),
        vec![1.0_f64.to_bits(); 2]
    );
    for (_, simplex) in triangulation.simplices() {
        let offsets = simplex
            .periodic_vertex_offsets()
            .expect("periodic source offsets");
        let exported = &periodic.simplex_vertex_offsets[&simplex.uuid()];
        assert_eq!(
            exported,
            &offsets
                .iter()
                .map(|offset| offset.to_vec())
                .collect::<Vec<_>>()
        );
        let record = export
            .simplices
            .iter()
            .find(|record| record.id == simplex.uuid())
            .expect("exported simplex");
        assert_eq!(simplex.vertices().len(), record.vertex_ids.len());
        for (vertex_key, vertex_id) in simplex.vertices().iter().zip(&record.vertex_ids) {
            assert_eq!(
                triangulation
                    .vertex(*vertex_key)
                    .expect("source vertex")
                    .uuid(),
                *vertex_id
            );
        }
    }
    assert_mesh_json_round_trip(&export)?;
    Ok(())
}

#[test]
fn mesh_export_periodic_quotient_distinguishes_repeated_vertex_images()
-> Result<(), MeshExportTestError> {
    let export = one_vertex_torus_export();
    let decoded: VisualizationData<2> = serde_json::from_str(&serde_json::to_string(&export)?)?;
    let validated = decoded.into_validated()?;
    assert_eq!(validated.vertices().len(), 1);
    assert_eq!(
        serde_json::to_value(validated)?,
        serde_json::to_value(&export)?
    );

    // Different simplex charts can be separated by more than an i8 delta.
    let mut translated = export;
    for (index, offsets) in translated
        .periodic
        .as_mut()
        .unwrap()
        .simplex_vertex_offsets
        .values_mut()
        .enumerate()
    {
        let shift = if index == 0 { i8::MIN } else { i8::MAX - 1 };
        for offset in offsets {
            for value in offset {
                *value += shift;
            }
        }
    }
    translated.validate()?;
    Ok(())
}

#[test]
fn mesh_export_periodic_offsets_must_identify_distinct_matching_images() {
    let mut duplicate = one_vertex_torus_export();
    let simplex_id = duplicate.simplices[0].id;
    let vertex_id = duplicate.vertices[0].id;
    let offsets = duplicate
        .periodic
        .as_mut()
        .unwrap()
        .simplex_vertex_offsets
        .get_mut(&simplex_id)
        .unwrap();
    offsets[1] = offsets[0].clone();
    assert_eq!(
        duplicate.validate(),
        Err(VisualizationDataValidationError::DuplicateSimplexVertex {
            simplex_id,
            vertex_id
        })
    );

    let mut mismatched = one_vertex_torus_export();
    mismatched
        .periodic
        .as_mut()
        .unwrap()
        .simplex_vertex_offsets
        .get_mut(&simplex_id)
        .unwrap()[0][0] = 2;
    assert_matches!(
        mismatched.validate(),
        Err(VisualizationDataValidationError::InvalidPeriodicFacetSharing { .. })
    );
}

#[test]
fn toroidal_export_rejects_symmetric_neighbor_erasure() {
    let mut export = one_vertex_torus_export();
    for adjacency in &mut export.adjacency {
        adjacency.neighbor_simplex_id = None;
    }
    assert_matches!(
        export.validate(),
        Err(VisualizationDataValidationError::PeriodicBoundary { .. })
    );
}

#[test]
fn mesh_export_periodic_shape_is_checked_before_vertex_slots() {
    let original = one_vertex_torus_export();
    let simplex_id = original.simplices[0].id;
    let mut missing = original.clone();
    missing.periodic = None;
    assert_eq!(
        missing.validate(),
        Err(VisualizationDataValidationError::MissingPeriodicData {})
    );
    for period in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut invalid = original.clone();
        invalid.periodic.as_mut().unwrap().periods[1] = period;
        assert_eq!(
            invalid.validate(),
            Err(VisualizationDataValidationError::InvalidPeriod { axis: 1 })
        );
    }
    let mut short_domain = original.clone();
    short_domain.periodic.as_mut().unwrap().periods.pop();
    assert_eq!(
        short_domain.validate(),
        Err(VisualizationDataValidationError::InvalidPeriodCount {
            expected: 2,
            actual: 1
        })
    );
    let mut missing = original.clone();
    missing
        .periodic
        .as_mut()
        .unwrap()
        .simplex_vertex_offsets
        .remove(&simplex_id);
    assert_eq!(
        missing.validate(),
        Err(VisualizationDataValidationError::MissingPeriodicOffsets { simplex_id })
    );
    let mut short_offsets = original.clone();
    short_offsets
        .periodic
        .as_mut()
        .unwrap()
        .simplex_vertex_offsets
        .get_mut(&simplex_id)
        .unwrap()
        .pop();
    assert_eq!(
        short_offsets.validate(),
        Err(
            VisualizationDataValidationError::InvalidPeriodicOffsetCount {
                simplex_id,
                expected: 3,
                actual: 2
            }
        )
    );
    let mut short_offset = original.clone();
    short_offset
        .periodic
        .as_mut()
        .unwrap()
        .simplex_vertex_offsets
        .get_mut(&simplex_id)
        .unwrap()[0]
        .pop();
    assert_eq!(
        short_offset.validate(),
        Err(
            VisualizationDataValidationError::InvalidPeriodicOffsetDimension {
                simplex_id,
                vertex_index: 0,
                expected: 2,
                actual: 1
            }
        )
    );
    let mut unknown = original;
    let simplex_id = Uuid::from_u128(99);
    unknown
        .periodic
        .as_mut()
        .unwrap()
        .simplex_vertex_offsets
        .insert(simplex_id, vec![vec![0; 2]; 3]);
    assert_eq!(
        unknown.validate(),
        Err(VisualizationDataValidationError::UnknownPeriodicSimplex { simplex_id })
    );
}

#[test]
fn mesh_export_v1_compatibility_requires_nonperiodic_data() -> Result<(), MeshExportTestError> {
    let mut legacy = serde_json::to_value(sample_export()?)?;
    legacy["metadata"]["schema_version"] = serde_json::json!(1);
    let decoded: VisualizationData<2> = serde_json::from_value(legacy)?;
    decoded.validate()?;
    assert!(decoded.periodic.is_none());

    let mut legacy_torus = one_vertex_torus_export();
    legacy_torus.metadata.schema_version = 1;
    assert_eq!(
        legacy_torus.validate(),
        Err(VisualizationDataValidationError::MissingPeriodicData {})
    );
    let mut nonperiodic = one_vertex_torus_export();
    nonperiodic.metadata.topology_kind = VisualizationTopologyKind::Euclidean;
    assert_eq!(
        nonperiodic.validate(),
        Err(VisualizationDataValidationError::UnexpectedPeriodicData {})
    );
    Ok(())
}

#[test]
fn mesh_export_round_trips_for_dimensions_2_through_5() -> Result<(), MeshExportTestError> {
    assert_mesh_export_round_trip_for_dimension::<2>()?;
    assert_mesh_export_round_trip_for_dimension::<3>()?;
    assert_mesh_export_round_trip_for_dimension::<4>()?;
    assert_mesh_export_round_trip_for_dimension::<5>()?;
    Ok(())
}

#[test]
fn visualization_topology_schema_categories_are_stable() -> Result<(), MeshExportTestError> {
    for (source, expected, schema) in [
        (
            TopologyKind::Euclidean,
            VisualizationTopologyKind::Euclidean,
            "Euclidean",
        ),
        (
            TopologyKind::Toroidal,
            VisualizationTopologyKind::Toroidal,
            "Toroidal",
        ),
        (
            TopologyKind::Spherical,
            VisualizationTopologyKind::Spherical,
            "Spherical",
        ),
        (
            TopologyKind::Hyperbolic,
            VisualizationTopologyKind::Hyperbolic,
            "Hyperbolic",
        ),
    ] {
        let converted = VisualizationTopologyKind::from(source);

        assert_eq!(converted, expected);
        assert_eq!(converted.to_string(), schema);
        assert_eq!(serde_json::to_value(&converted)?, serde_json::json!(schema));
        assert_eq!(
            serde_json::from_value::<VisualizationTopologyKind>(serde_json::json!(schema))?,
            expected
        );
        let collision = VisualizationTopologyKind::Unknown {
            actual: schema.to_owned(),
        };
        assert!(serde_json::to_value(collision).is_err(), "{schema}");
    }

    for (source, expected, schema) in [
        (
            TopologyGuarantee::Pseudomanifold,
            VisualizationTopologyGuarantee::Pseudomanifold,
            "Pseudomanifold",
        ),
        (
            TopologyGuarantee::PLManifold,
            VisualizationTopologyGuarantee::PLManifold,
            "PLManifold",
        ),
    ] {
        let converted = VisualizationTopologyGuarantee::from(source);

        assert_eq!(converted, expected);
        assert_eq!(converted.to_string(), schema);
        assert_eq!(serde_json::to_value(&converted)?, serde_json::json!(schema));
        assert_eq!(
            serde_json::from_value::<VisualizationTopologyGuarantee>(serde_json::json!(schema))?,
            expected
        );
        let collision = VisualizationTopologyGuarantee::Unknown {
            actual: schema.to_owned(),
        };
        assert!(serde_json::to_value(collision).is_err(), "{schema}");
    }

    assert_eq!(
        serde_json::from_value::<VisualizationTopologyGuarantee>(serde_json::json!(
            "PLManifoldStrict"
        ))?,
        VisualizationTopologyGuarantee::Unknown {
            actual: "PLManifoldStrict".to_owned(),
        },
        "removed schema values must not be silently reinterpreted",
    );

    Ok(())
}

fn assert_validation_error(
    export: &VisualizationData<2>,
    expected: VisualizationDataValidationError,
) -> Result<(), MeshExportTestError> {
    let json = serde_json::to_string(&export)?;
    let decoded: VisualizationData<2> = serde_json::from_str(&json)?;

    assert_eq!(decoded.validate(), Err(expected));
    Ok(())
}

#[test]
fn mesh_export_validation_rejects_bad_metadata() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    export.metadata.schema = "not.delaunay".to_owned();
    assert_validation_error(
        &export,
        VisualizationDataValidationError::InvalidSchema {
            expected: VISUALIZATION_SCHEMA,
            actual: "not.delaunay".to_owned(),
        },
    )?;

    let mut export = sample_export()?;
    export.metadata.schema_version = 0;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::InvalidSchemaVersion {
            expected: VISUALIZATION_SCHEMA_VERSION,
            actual: 0,
        },
    )?;

    let mut export = sample_export()?;
    export.metadata.dimension = 3;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::DimensionMismatch {
            expected: 2,
            actual: 3,
        },
    )?;

    let mut export = sample_export()?;
    let actual = export.vertices.len();
    export.metadata.vertex_count = actual + 1;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::VertexCountMismatch {
            expected: actual + 1,
            actual,
        },
    )?;

    let mut export = sample_export()?;
    let actual = export.simplices.len();
    export.metadata.simplex_count = actual + 1;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::SimplexCountMismatch {
            expected: actual + 1,
            actual,
        },
    )?;

    let mut export = sample_export()?;
    export.metadata.topology_kind = VisualizationTopologyKind::Unknown {
        actual: "Cartesian".to_owned(),
    };
    assert_validation_error(
        &export,
        VisualizationDataValidationError::InvalidTopologyKind {
            actual: VisualizationTopologyKind::Unknown {
                actual: "Cartesian".to_owned(),
            },
        },
    )?;

    let mut export = sample_export()?;
    export.metadata.topology_guarantee = VisualizationTopologyGuarantee::Unknown {
        actual: "PLManifoldStrict".to_owned(),
    };
    assert_validation_error(
        &export,
        VisualizationDataValidationError::InvalidTopologyGuarantee {
            actual: VisualizationTopologyGuarantee::Unknown {
                actual: "PLManifoldStrict".to_owned(),
            },
        },
    )
}

#[test]
fn mesh_export_validation_rejects_bad_vertex_arity() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let vertex_id = export.vertices[0].id;
    export.vertices[0].coordinates.pop();
    assert_validation_error(
        &export,
        VisualizationDataValidationError::InvalidVertexCoordinateCount {
            vertex_id,
            expected: 2,
            actual: 1,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_non_finite_coordinates() -> Result<(), MeshExportTestError> {
    for (coordinate, expected_value) in [
        (f64::NAN, InvalidCoordinateValue::Nan),
        (f64::INFINITY, InvalidCoordinateValue::PositiveInfinity),
        (f64::NEG_INFINITY, InvalidCoordinateValue::NegativeInfinity),
    ] {
        let mut export = sample_export()?;
        let vertex_id = export.vertices[0].id;
        export.vertices[0].coordinates[1] = coordinate;

        assert_eq!(
            export.into_validated(),
            Err(
                VisualizationDataValidationError::InvalidVertexCoordinateValue {
                    vertex_id,
                    coordinate_index: 1,
                    value: expected_value,
                }
            )
        );
    }

    Ok(())
}

#[test]
fn mesh_export_validation_rejects_nil_vertex_ids() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    export.vertices[0].id = Uuid::nil();

    assert_validation_error(
        &export,
        VisualizationDataValidationError::NilVertexId { vertex_index: 0 },
    )
}

#[test]
fn mesh_export_validation_rejects_duplicate_vertex_ids() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let vertex_id = export.vertices[0].id;
    export.vertices[1].id = vertex_id;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::DuplicateVertexId { vertex_id },
    )
}

#[test]
fn mesh_export_validation_rejects_bad_simplex_arity() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let simplex_id = export.simplices[0].id;
    export.simplices[0].vertex_ids.pop();
    assert_validation_error(
        &export,
        VisualizationDataValidationError::InvalidSimplexVertexCount {
            simplex_id,
            expected: 3,
            actual: 2,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_nil_simplex_ids() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    export.simplices[0].id = Uuid::nil();

    assert_validation_error(
        &export,
        VisualizationDataValidationError::NilSimplexId { simplex_index: 0 },
    )
}

#[test]
fn mesh_export_validation_rejects_duplicate_simplex_ids() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let simplex_id = export.simplices[0].id;
    export.simplices[1].id = simplex_id;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::DuplicateSimplexId { simplex_id },
    )
}

#[test]
fn mesh_export_validation_rejects_duplicate_simplex_vertices() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let simplex_id = export.simplices[0].id;
    let vertex_id = export.simplices[0].vertex_ids[0];
    export.simplices[0].vertex_ids[1] = vertex_id;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::DuplicateSimplexVertex {
            simplex_id,
            vertex_id,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_missing_referenced_ids() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let missing_vertex_id = Uuid::nil();
    let simplex_id = export.simplices[0].id;
    export.simplices[0].vertex_ids[0] = missing_vertex_id;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::MissingSimplexVertex {
            simplex_id,
            vertex_id: missing_vertex_id,
        },
    )?;

    let mut export = sample_export()?;
    let missing_neighbor_id = Uuid::nil();
    let simplex_id = export.adjacency[0].simplex_id;
    let facet_index = export.adjacency[0].facet_index;
    export.adjacency[0].neighbor_simplex_id = Some(missing_neighbor_id);
    assert_validation_error(
        &export,
        VisualizationDataValidationError::MissingAdjacencyNeighbor {
            simplex_id,
            facet_index,
            neighbor_simplex_id: missing_neighbor_id,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_missing_adjacency_sources() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let simplex_id = Uuid::nil();
    export.adjacency[0].simplex_id = simplex_id;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::MissingAdjacencySimplex { simplex_id },
    )
}

#[test]
fn mesh_export_validation_rejects_invalid_facet_indices() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let simplex_id = export.adjacency[0].simplex_id;
    export.adjacency[0].facet_index = 3;
    assert_validation_error(
        &export,
        VisualizationDataValidationError::InvalidAdjacencyFacetIndex {
            simplex_id,
            facet_index: 3,
            max_exclusive: 3,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_duplicate_adjacency() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let duplicate = export.adjacency[0].clone();
    let simplex_id = duplicate.simplex_id;
    let facet_index = duplicate.facet_index;
    export.adjacency.push(duplicate);
    assert_validation_error(
        &export,
        VisualizationDataValidationError::DuplicateAdjacency {
            simplex_id,
            facet_index,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_missing_adjacency() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let removed = export.adjacency.remove(0);
    assert_validation_error(
        &export,
        VisualizationDataValidationError::MissingAdjacency {
            simplex_id: removed.simplex_id,
            facet_index: removed.facet_index,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_wrong_facet_adjacency() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let source_index = export
        .adjacency
        .iter()
        .position(|record| record.neighbor_simplex_id.is_some())
        .expect("sample export should contain an interior neighbor");
    let source_simplex_id = export.adjacency[source_index].simplex_id;
    let source_facet_index = export.adjacency[source_index].facet_index;
    let neighbor_simplex_id = export.adjacency[source_index]
        .neighbor_simplex_id
        .expect("source record should reference a neighbor");
    let (wrong_facet_index, missing_vertex_id) = {
        let source_simplex = export
            .simplices
            .iter()
            .find(|simplex| simplex.id == source_simplex_id)
            .expect("source simplex should exist");
        let neighbor_simplex = export
            .simplices
            .iter()
            .find(|simplex| simplex.id == neighbor_simplex_id)
            .expect("neighbor simplex should exist");
        source_simplex
            .vertex_ids
            .iter()
            .enumerate()
            .filter(|(facet_index, _)| *facet_index != source_facet_index)
            .find_map(|(facet_index, _)| {
                let missing_vertex_id = source_simplex
                    .vertex_ids
                    .iter()
                    .enumerate()
                    .filter(|(vertex_index, _)| *vertex_index != facet_index)
                    .map(|(_, vertex_id)| *vertex_id)
                    .find(|vertex_id| !neighbor_simplex.vertex_ids.contains(vertex_id))?;
                Some((facet_index, missing_vertex_id))
            })
            .expect("sample source should have a facet not shared by the same neighbor")
    };
    let swapped_index = export
        .adjacency
        .iter()
        .position(|record| {
            record.simplex_id == source_simplex_id && record.facet_index == wrong_facet_index
        })
        .expect("sample export should contain every source facet");
    export.adjacency[swapped_index].facet_index = source_facet_index;
    export.adjacency[source_index].facet_index = wrong_facet_index;

    assert_validation_error(
        &export,
        VisualizationDataValidationError::InvalidAdjacencyFacetSharing {
            simplex_id: source_simplex_id,
            facet_index: wrong_facet_index,
            neighbor_simplex_id,
            missing_vertex_id,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_asymmetric_adjacency() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let source = export
        .adjacency
        .iter()
        .find(|record| record.neighbor_simplex_id.is_some())
        .expect("sample export should contain an interior neighbor");
    let source_simplex_id = source.simplex_id;
    let source_facet_index = source.facet_index;
    let neighbor_simplex_id = source
        .neighbor_simplex_id
        .expect("source record should reference a neighbor");
    let reciprocal = export
        .adjacency
        .iter_mut()
        .find(|record| {
            record.simplex_id == neighbor_simplex_id
                && record.neighbor_simplex_id == Some(source_simplex_id)
        })
        .expect("sample export should contain the reciprocal neighbor link");
    reciprocal.neighbor_simplex_id = None;

    assert_validation_error(
        &export,
        VisualizationDataValidationError::AsymmetricAdjacency {
            simplex_id: source_simplex_id,
            facet_index: source_facet_index,
            neighbor_simplex_id,
        },
    )
}

#[test]
fn mesh_export_validation_rejects_one_sided_self_neighbor() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    let boundary = export
        .adjacency
        .iter_mut()
        .find(|record| record.neighbor_simplex_id.is_none())
        .expect("sample export should contain a boundary facet");
    let simplex_id = boundary.simplex_id;
    let facet_index = boundary.facet_index;
    boundary.neighbor_simplex_id = Some(simplex_id);

    assert_validation_error(
        &export,
        VisualizationDataValidationError::AsymmetricAdjacency {
            simplex_id,
            facet_index,
            neighbor_simplex_id: simplex_id,
        },
    )
}

#[test]
fn mesh_export_rejects_an_unpaired_third_self_link() -> Result<(), MeshExportTestError> {
    let mut export = reciprocal_self_neighbor_export();
    let simplex_id = export.simplices[0].id;
    export.adjacency[2].neighbor_simplex_id = Some(simplex_id);
    assert_validation_error(
        &export,
        VisualizationDataValidationError::AsymmetricAdjacency {
            simplex_id,
            facet_index: 0,
            neighbor_simplex_id: simplex_id,
        },
    )
}

#[test]
fn mesh_export_requires_same_facet_for_distinct_reciprocal_neighbors()
-> Result<(), MeshExportTestError> {
    let mut export = reciprocal_self_neighbor_export();
    let first = export.simplices[0].id;
    let second = Uuid::from_u128(2);
    let mut other = export.simplices[0].clone();
    other.id = second;
    export.simplices.push(other);
    export.metadata.simplex_count = 2;
    for record in &mut export.adjacency {
        record.neighbor_simplex_id = (record.facet_index == 0).then_some(second);
    }
    for facet_index in 0..3 {
        export.adjacency.push(AdjacencyRecord {
            simplex_id: second,
            facet_index,
            neighbor_simplex_id: (facet_index == 1).then_some(first),
            attributes: None,
        });
    }
    assert_validation_error(
        &export,
        VisualizationDataValidationError::AsymmetricAdjacency {
            simplex_id: first,
            facet_index: 0,
            neighbor_simplex_id: second,
        },
    )?;
    export.adjacency[3].neighbor_simplex_id = Some(first);
    export.adjacency[4].neighbor_simplex_id = None;
    export.validate()?;

    // Permuting the neighbor changes the reciprocal slot but keeps the facet.
    export.simplices[1].vertex_ids.swap(0, 1);
    export.adjacency[3].neighbor_simplex_id = None;
    export.adjacency[4].neighbor_simplex_id = Some(first);
    export.validate()?;

    // Two unmatched facets must report the first record in input order.
    export.adjacency[0].neighbor_simplex_id = None;
    export.adjacency[1].neighbor_simplex_id = Some(second);
    export.adjacency.reverse();
    assert_validation_error(
        &export,
        VisualizationDataValidationError::AsymmetricAdjacency {
            simplex_id: second,
            facet_index: 1,
            neighbor_simplex_id: first,
        },
    )?;
    Ok(())
}

#[test]
fn mesh_export_validation_accepts_reciprocal_self_neighbor() -> Result<(), MeshExportTestError> {
    let export = reciprocal_self_neighbor_export();

    let validated = export.into_validated()?;

    assert_eq!(
        validated
            .adjacency()
            .iter()
            .filter(|record| record.neighbor_simplex_id == Some(record.simplex_id))
            .count(),
        2
    );
    Ok(())
}

#[test]
fn delaunay_result_accepts_mesh_export_error_families() -> DelaunayResult<()> {
    let mut export = sample_export()?;
    export.validate()?;

    export.metadata.schema_version = 0;
    let expected_validation_error = VisualizationDataValidationError::InvalidSchemaVersion {
        expected: VISUALIZATION_SCHEMA_VERSION,
        actual: 0,
    };
    let validation_error = export.validate().expect_err("schema version should fail");
    assert_eq!(validation_error, expected_validation_error);
    let err = DelaunayError::from(validation_error);
    let source = StdError::source(&err)
        .and_then(|source| source.downcast_ref::<Box<VisualizationDataValidationError>>())
        .expect("DelaunayError should expose the typed boxed visualization validation source");
    assert_eq!(source.as_ref(), &expected_validation_error);
    assert_matches!(&err, DelaunayError::VisualizationDataValidation { .. });

    let export_error = VisualizationExportError::UnassignedNeighborBuffer {
        simplex_id: Uuid::nil(),
    };
    let err = DelaunayError::from(export_error.clone());
    let source = StdError::source(&err)
        .and_then(|source| source.downcast_ref::<Box<VisualizationExportError>>())
        .expect("DelaunayError should expose the typed boxed visualization export source");
    assert_eq!(source.as_ref(), &export_error);
    assert_matches!(&err, DelaunayError::VisualizationExport { .. });

    Ok(())
}

#[test]
fn mesh_export_ids_match_triangulation_uuids() -> Result<(), MeshExportTestError> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
    let export = triangulation.to_visualization_data()?;

    let exported_vertices: HashMap<_, _> = export
        .vertices
        .iter()
        .map(|vertex| (vertex.id, vertex.coordinates.as_slice()))
        .collect();
    for (_, vertex) in triangulation.vertices() {
        assert_eq!(
            exported_vertices.get(&vertex.uuid()).copied(),
            Some(vertex.point().coords().as_slice())
        );
    }

    let exported_simplices: HashSet<_> =
        export.simplices.iter().map(|simplex| simplex.id).collect();
    for (_, simplex) in triangulation.simplices() {
        assert!(exported_simplices.contains(&simplex.uuid()));
    }

    Ok(())
}

#[test]
fn visualization_records_support_downstream_attributes() {
    assert_send_sync_unpin::<VisualizationData<3, u8, u16, u32, u64>>();
    assert_send_sync_unpin::<ValidatedVisualizationData<3, u8, u16, u32, u64>>();
    assert_send_sync_unpin::<VertexRecord<3, &'static str>>();
    assert_send_sync_unpin::<SimplexRecord<&'static str>>();
    assert_send_sync_unpin::<AdjacencyRecord<&'static str>>();
    assert_send_sync_unpin::<VisualizationMetadata<&'static str>>();
}

#[test]
fn visualization_validation_does_not_require_attribute_traits() -> Result<(), MeshExportTestError> {
    let VisualizationData {
        metadata,
        vertices,
        simplices,
        adjacency,
        periodic,
    } = sample_export()?;

    let export: VisualizationData<
        2,
        OpaqueAttribute,
        OpaqueAttribute,
        OpaqueAttribute,
        OpaqueAttribute,
    > = VisualizationData {
        metadata: VisualizationMetadata {
            schema: metadata.schema,
            schema_version: metadata.schema_version,
            producer: metadata.producer,
            dimension: metadata.dimension,
            vertex_count: metadata.vertex_count,
            simplex_count: metadata.simplex_count,
            topology_kind: metadata.topology_kind,
            topology_guarantee: metadata.topology_guarantee,
            attributes: None,
        },
        vertices: vertices
            .into_iter()
            .map(|vertex| VertexRecord {
                id: vertex.id,
                coordinates: vertex.coordinates,
                attributes: None,
            })
            .collect(),
        simplices: simplices
            .into_iter()
            .map(|simplex| SimplexRecord {
                id: simplex.id,
                vertex_ids: simplex.vertex_ids,
                attributes: None,
            })
            .collect(),
        adjacency: adjacency
            .into_iter()
            .map(|record| AdjacencyRecord {
                simplex_id: record.simplex_id,
                facet_index: record.facet_index,
                neighbor_simplex_id: record.neighbor_simplex_id,
                attributes: None,
            })
            .collect(),
        periodic,
    };

    export.validate()?;
    Ok(())
}

#[test]
fn visualization_data_into_validated_carries_validation_proof() -> Result<(), MeshExportTestError> {
    let export = sample_export()?;
    let validated: ValidatedVisualizationData<2> = export.clone().into_validated()?;

    assert_eq!(validated.as_raw(), &export);
    assert_eq!(validated.metadata().schema, VISUALIZATION_SCHEMA);
    assert_eq!(validated.vertices().len(), export.vertices.len());
    assert_eq!(validated.simplices().len(), export.simplices.len());
    assert_eq!(validated.adjacency().len(), export.adjacency.len());
    assert_eq!(
        serde_json::to_value(&validated)?,
        serde_json::to_value(&export)?
    );
    assert_eq!(validated.into_raw(), export);

    Ok(())
}

#[test]
fn visualization_data_try_from_carries_validation_proof() -> Result<(), MeshExportTestError> {
    let export = sample_export()?;
    let validated = ValidatedVisualizationData::<2>::try_from(export.clone())?;

    assert_eq!(validated.as_raw(), &export);

    let mut invalid = export;
    let actual = invalid.simplices.len();
    invalid.metadata.simplex_count = actual + 1;
    assert_eq!(
        ValidatedVisualizationData::<2>::try_from(invalid),
        Err(VisualizationDataValidationError::SimplexCountMismatch {
            expected: actual + 1,
            actual,
        })
    );

    Ok(())
}

#[test]
fn visualization_data_into_validated_rejects_invalid_raw_dto() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    export.metadata.schema_version = 0;

    let converted = ValidatedVisualizationData::try_from(export.clone());
    let parsed = export.into_validated();
    assert_eq!(converted, parsed);
    assert_eq!(
        parsed,
        Err(VisualizationDataValidationError::InvalidSchemaVersion {
            expected: VISUALIZATION_SCHEMA_VERSION,
            actual: 0,
        })
    );

    Ok(())
}

#[test]
fn visualization_data_into_validated_canonicalizes_record_order() -> Result<(), MeshExportTestError>
{
    let canonical = sample_export()?;
    assert!(canonical.vertices.is_sorted_by_key(|vertex| vertex.id));
    assert!(canonical.simplices.is_sorted_by_key(|simplex| simplex.id));
    assert!(
        canonical
            .adjacency
            .is_sorted_by_key(|record| (record.simplex_id, record.facet_index))
    );
    let mut raw = canonical.clone();
    raw.vertices.reverse();
    raw.simplices.reverse();
    raw.adjacency.reverse();

    let converted = ValidatedVisualizationData::try_from(raw.clone())?;
    let validated = raw.into_validated()?;
    assert_eq!(converted, validated);
    assert_eq!(validated.as_raw(), &canonical);
    Ok(())
}

#[test]
fn visualization_attributes_preserve_present_nulls() -> Result<(), MeshExportTestError> {
    let mut export = sample_export()?;
    export.metadata.attributes = Some(());
    export.vertices[0].attributes = Some(());
    export.simplices[0].attributes = Some(());
    export.adjacency[0].attributes = Some(());
    let encoded = serde_json::to_value(export.clone().into_validated()?)?;
    assert_eq!(
        encoded["vertices"][0].get("attributes"),
        Some(&JsonValue::Null)
    );
    assert!(encoded["vertices"][1].get("attributes").is_none());
    let decoded: VisualizationData<2> = serde_json::from_value(encoded.clone())?;
    assert_eq!(decoded.into_validated()?.into_raw(), export);

    assert!(serde_json::from_value::<VisualizationData<2, u32>>(encoded.clone()).is_err());
    let nullable: VisualizationData<2, Option<u32>> = serde_json::from_value(encoded)?;
    assert_eq!(nullable.vertices[0].attributes, Some(None));
    assert_eq!(nullable.vertices[1].attributes, None);
    Ok(())
}

#[test]
fn visualization_attributes_deserialize_without_default_bound() -> Result<(), MeshExportTestError> {
    let json = serde_json::to_string(&sample_export()?)?;
    let decoded: VisualizationData<
        2,
        NonDefaultAttribute,
        NonDefaultAttribute,
        NonDefaultAttribute,
        NonDefaultAttribute,
    > = serde_json::from_str(&json)?;

    let validated = decoded.into_validated()?;
    assert!(validated.metadata().attributes.is_none());
    assert!(
        validated
            .vertices()
            .iter()
            .all(|vertex| vertex.attributes.is_none())
    );
    assert!(
        validated
            .simplices()
            .iter()
            .all(|simplex| simplex.attributes.is_none())
    );
    assert!(
        validated
            .adjacency()
            .iter()
            .all(|adjacency| adjacency.attributes.is_none())
    );
    Ok(())
}
