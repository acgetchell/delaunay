//! Comprehensive tests for `insert_with_statistics` methods.
//!
//! This module tests:
//! - `DelaunayTriangulation::insert_with_statistics`
//! - `DelaunayTriangulation::insert_best_effort_with_statistics`
//!
//! Triangulation-layer insertion tests live in `src/triangulation/insertion.rs`.
//!
//! Coverage includes:
//! - Basic insertion and statistics tracking
//! - Hint caching behavior
//! - Perturbation retry mechanism
//! - Skipped vertex handling
//! - Non-retryable errors
//! - Bootstrap phase (< D+1 vertices)
//! - Post-bootstrap phase (≥ D+1 vertices)

#![forbid(unsafe_code)]

use delaunay::prelude::construction::{
    DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError, TopologyGuarantee, Vertex,
};
use delaunay::prelude::geometry::{AdaptiveKernel, CoordinateValues, ExactPredicates};
use delaunay::prelude::insertion::{InsertionError, InsertionOutcome};
use delaunay::prelude::tds::TdsDraft;
use delaunay::{RefinementError, vertex};

use std::assert_matches;

#[test]
fn incremental_boundary_retry_preserves_identity_and_reports_changed_point() {
    struct Label(u32);
    let mut builder =
        DelaunayIncrementalBuilder::<AdaptiveKernel<f64>, Label, (), 3>::with_kernel_and_topology_guarantee(
            AdaptiveKernel::new(), TopologyGuarantee::PLManifold,
        );
    for coords in [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]] {
        builder
            .insert_vertex(vertex!(coords; data = Label(0)).unwrap())
            .unwrap();
    }
    let input = vertex![0.25, 0.25, 0.; data = Label(42)].unwrap();
    let uuid = input.uuid();
    let coords = input.point().coords().map(f64::to_bits);
    let label = input.data().unwrap().0;
    let (inserted, stats) = builder.insert_with_statistics(input).unwrap();
    let stored = builder.vertex(inserted.vertex_key).unwrap();
    assert_eq!(stored.uuid(), uuid);
    assert_eq!(stored.data().unwrap().0, label);
    assert!(stats.used_perturbation(), "{stats:?}");
    assert_ne!(stored.point().coords().map(f64::to_bits), coords);
    builder
        .finish()
        .map_err(RefinementError::into_reason)
        .unwrap()
        .validate()
        .unwrap();
}

fn unit_simplex_vertices<const D: usize>() -> Vec<Vertex<(), D>> {
    let mut vertices = vec![vertex!([0.0; D]).unwrap()];
    for axis in 0..D {
        let mut coordinates = [0.0; D];
        coordinates[axis] = 1.0;
        vertices.push(vertex!(coordinates).unwrap());
    }
    vertices
}

fn check_copied_vertices<const D: usize>()
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let mut source = TdsDraft::<usize, (), D>::new();
    let mut keys = Vec::with_capacity(D + 1);
    for (index, v) in unit_simplex_vertices::<D>().iter().enumerate() {
        let vertex = vertex!(*v.point().coords(); data = index).unwrap();
        keys.push(source.insert_vertex(vertex).unwrap());
    }
    source.insert_simplex(keys.clone()).unwrap();
    let published = source.finish().unwrap();

    let mut draft = TdsDraft::<usize, (), D>::new();
    let mut builder =
        DelaunayIncrementalBuilder::<_, usize, (), D>::with_kernel(AdaptiveKernel::new());
    let mut new_keys = Vec::new();
    for key in keys {
        let copied = *published.vertex(key).unwrap();
        assert!(copied.incident_simplex().is_some());
        let staged = draft.insert_vertex(copied).unwrap();
        new_keys.push(staged);
        let inserted = builder.insert_vertex(copied).unwrap();
        for vertex in [
            draft.vertex(staged).unwrap(),
            builder.vertex(inserted).unwrap(),
        ] {
            assert_eq!(vertex.uuid(), copied.uuid());
            assert_eq!(vertex.point(), copied.point());
            assert_eq!(vertex.data(), copied.data());
        }
        assert!(draft.vertex(staged).unwrap().incident_simplex().is_none());
        if builder.number_of_simplices() == 0 {
            assert!(
                builder
                    .vertex(inserted)
                    .unwrap()
                    .incident_simplex()
                    .is_none()
            );
        }
        draft.validate_structure().unwrap();
        builder.validate_structure().unwrap();
    }
    draft.insert_simplex(new_keys).unwrap();
    draft.finish().unwrap().validate().unwrap();
    builder.finish().unwrap().validate().unwrap();
}

#[test]
fn copied_vertices_drop_foreign_incidence_before_publication() {
    check_copied_vertices::<2>();
    check_copied_vertices::<3>();
    check_copied_vertices::<4>();
    check_copied_vertices::<5>();
}

fn duplicate_coordinates(error: DelaunayIncrementalBuilderError) -> CoordinateValues {
    match error {
        DelaunayIncrementalBuilderError::Insertion { source } => match *source {
            InsertionError::DuplicateCoordinates { coordinates } => coordinates,
            other => panic!("expected DuplicateCoordinates, got {other:?}"),
        },
        other => panic!("expected insertion error, got {other:?}"),
    }
}

macro_rules! test_near_duplicate_stage_parity {
    ($($dim:literal),+ $(,)?) => {
        pastey::paste! {
            $(
                #[test]
                fn [<near_duplicate_policy_matches_before_and_after_publication_ $dim d>]() {
                    let simplex = unit_simplex_vertices::<$dim>();
                    let candidate = [5.0e-11; $dim];
                    let expected_coordinates = CoordinateValues::from(candidate);

                    let mut bootstrap: DelaunayIncrementalBuilder<_, (), (), $dim> =
                        DelaunayIncrementalBuilder::new();
                    for vertex in simplex.iter().take($dim) {
                        bootstrap.insert_vertex(*vertex).unwrap();
                    }
                    assert_eq!(bootstrap.number_of_vertices(), $dim);
                    assert_eq!(bootstrap.number_of_simplices(), 0);

                    let bootstrap_error = bootstrap
                        .insert_vertex(vertex!(candidate).unwrap())
                        .expect_err("unit-scale bootstrap should reject a near-duplicate");
                    assert_eq!(duplicate_coordinates(bootstrap_error), expected_coordinates);
                    assert_eq!(bootstrap.number_of_vertices(), $dim);
                    assert_eq!(bootstrap.number_of_simplices(), 0);
                    bootstrap.validate_structure().unwrap();

                    let mut published: DelaunayIncrementalBuilder<_, (), (), $dim> =
                        DelaunayIncrementalBuilder::new();
                    for vertex in simplex {
                        published.insert_vertex(vertex).unwrap();
                    }
                    let published_vertex_count = published.number_of_vertices();
                    let published_simplex_count = published.number_of_simplices();
                    assert_eq!(published_vertex_count, $dim + 1);
                    assert!(published_simplex_count > 0);

                    let published_error = published
                        .insert_vertex(vertex!(candidate).unwrap())
                        .expect_err("published owner should reject the same near-duplicate");
                    assert_eq!(duplicate_coordinates(published_error), expected_coordinates);
                    assert_eq!(published.number_of_vertices(), published_vertex_count);
                    assert_eq!(published.number_of_simplices(), published_simplex_count);
                    published.finish().unwrap().validate().unwrap();
                }
            )+
        }
    };
}

test_near_duplicate_stage_parity!(2, 3, 4, 5);

// =============================================================================
// DELAUNAY TRIANGULATION TESTS
// =============================================================================

#[test]
fn delaunay_insert_with_statistics_basic_2d() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 2> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    // Insert first vertex
    let (outcome, stats) = dt
        .insert_with_statistics(vertex!([0.0, 0.0]).unwrap())
        .expect("insertion should succeed");

    assert!(dt.vertex(outcome.vertex_key).is_some());
    assert_eq!(stats.attempts, 1);
    assert!(!stats.used_perturbation());
    assert!(!stats.skipped());
    assert!(stats.success());
    assert_eq!(stats.simplices_removed_during_repair, 0);
    assert_eq!(dt.number_of_vertices(), 1);
    assert_eq!(dt.number_of_simplices(), 0);

    // Insert second vertex
    let (outcome, stats) = dt
        .insert_with_statistics(vertex!([1.0, 0.0]).unwrap())
        .expect("insertion should succeed");

    assert!(dt.vertex(outcome.vertex_key).is_some());
    assert_eq!(stats.attempts, 1);
    assert_eq!(dt.number_of_vertices(), 2);

    // Insert third vertex (completes simplex)
    let (outcome, stats) = dt
        .insert_with_statistics(vertex!([0.5, 1.0]).unwrap())
        .expect("insertion should succeed");

    assert!(outcome.hint.is_some());
    assert_eq!(stats.attempts, 1);
    assert!(stats.success());
    assert_eq!(dt.number_of_vertices(), 3);
    assert_eq!(dt.number_of_simplices(), 1);
}

#[test]
fn delaunay_insert_with_statistics_hint_caching_3d() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    // Build initial simplex
    dt.insert_with_statistics(vertex!([0.0, 0.0, 0.0]).unwrap())
        .unwrap();
    dt.insert_with_statistics(vertex!([1.0, 0.0, 0.0]).unwrap())
        .unwrap();
    dt.insert_with_statistics(vertex!([0.0, 1.0, 0.0]).unwrap())
        .unwrap();
    let (outcome, _) = dt
        .insert_with_statistics(vertex!([0.0, 0.0, 1.0]).unwrap())
        .unwrap();

    // After simplex creation, hint should be available
    assert!(outcome.hint.is_some());

    // Insert interior point - should benefit from hint
    let (outcome, stats) = dt
        .insert_with_statistics(vertex!([0.25, 0.25, 0.25]).unwrap())
        .unwrap();

    assert!(outcome.hint.is_some());
    assert_eq!(stats.attempts, 1);
    assert!(stats.success());
    assert_eq!(dt.number_of_vertices(), 5);
    assert!(dt.number_of_simplices() > 1);
}

#[test]
fn delaunay_insert_with_statistics_multiple_vertices_4d() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 4> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    let vertices = vec![
        vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
        vertex!([0.2, 0.2, 0.2, 0.2]).unwrap(),
        vertex!([0.8, 0.1, 0.1, 0.1]).unwrap(),
    ];

    let input_count = vertices.len();

    let mut total_attempts = 0;
    let mut successful_insertions = 0;
    let mut skipped = 0;

    for v in vertices {
        match dt.insert_best_effort_with_statistics(v) {
            Ok((InsertionOutcome::Inserted { .. }, stats)) => {
                total_attempts += stats.attempts;
                successful_insertions += 1;
                assert!(stats.success());
                assert!(!stats.skipped());
            }
            Ok((InsertionOutcome::Skipped { .. }, stats)) => {
                total_attempts += stats.attempts;
                skipped += 1;
                assert!(stats.skipped());
                assert!(!stats.success());
            }
            Err(e) => panic!("unexpected non-retryable error: {e}"),
        }
    }

    assert_eq!(successful_insertions + skipped, input_count);
    assert_eq!(successful_insertions, input_count);
    assert_eq!(dt.number_of_vertices(), successful_insertions);
    assert!(total_attempts >= input_count); // At least 1 attempt per vertex
    let published = dt.finish().unwrap();
    published.validate().unwrap();
    assert!(
        published
            .as_triangulation()
            .delaunay_violation_report(None)
            .unwrap()
            .is_valid()
    );
}

#[test]
fn delaunay_insert_with_statistics_handles_degenerate_k2_flips_4d() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 4> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    let vertices = vec![
        vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
        vertex!([0.2, 0.2, 0.2, 0.2]).unwrap(),
        vertex!([0.8, 0.1, 0.1, 0.1]).unwrap(),
    ];

    for &v in &vertices {
        let result = dt.insert_with_statistics(v);
        assert!(result.is_ok(), "4D insertion failed: {result:?}");
    }

    assert_eq!(dt.number_of_vertices(), 7);
    let published = dt.finish().unwrap();
    published.validate().unwrap();
    // The global scan supplies a separate check from the owner's local certificate.
    assert!(
        published
            .as_triangulation()
            .delaunay_violation_report(None)
            .unwrap()
            .is_valid()
    );
    for input in &vertices {
        let (_, actual) = published
            .vertices()
            .find(|(_, vertex)| vertex.uuid() == input.uuid())
            .unwrap();
        assert_eq!(
            actual.point().coords().map(f64::to_bits),
            input.point().coords().map(f64::to_bits)
        );
    }
    let mut actual_simplices: Vec<Vec<_>> = published
        .simplices()
        .map(|(_, simplex)| {
            let mut indices: Vec<_> = simplex
                .vertices()
                .iter()
                .map(|&key| {
                    let uuid = published.vertex(key).unwrap().uuid();
                    vertices
                        .iter()
                        .position(|vertex| vertex.uuid() == uuid)
                        .unwrap()
                })
                .collect();
            indices.sort_unstable();
            indices
        })
        .collect();
    actual_simplices.sort_unstable();
    // Independent oracle: exact rational circumcenters for all 21 five-point
    // subsets of the original f64 coordinates. Retain only empty spheres;
    // no full-dimensional subset has a cospherical tie with another input.
    assert_eq!(
        actual_simplices,
        [
            [0, 1, 2, 3, 6],
            [0, 1, 2, 4, 6],
            [0, 1, 3, 4, 6],
            [0, 2, 3, 4, 5],
            [0, 2, 3, 5, 6],
            [0, 2, 4, 5, 6],
            [0, 3, 4, 5, 6],
            [2, 3, 4, 5, 6],
        ]
    );
}

#[test]
fn delaunay_insert_with_statistics_duplicate_coordinates_2d() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 2> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    // Insert first vertex
    dt.insert_with_statistics(vertex!([1.0, 2.0]).unwrap())
        .expect("first insertion should succeed");

    // The strict statistics API reports skipped insertions as errors so callers
    // using `?` cannot miss them.
    let result = dt.insert_with_statistics(vertex!([1.0, 2.0]).unwrap());
    let duplicate_coordinates = CoordinateValues::from([1.0, 2.0]);
    assert!(
        matches!(
            result,
            Err(DelaunayIncrementalBuilderError::Insertion { ref source })
                if matches!(
                    source.as_ref(),
                    InsertionError::DuplicateCoordinates { coordinates }
                        if coordinates == &duplicate_coordinates
                )
        ),
        "expected duplicate coordinate error, got: {result:?}"
    );

    // The explicitly best-effort API preserves the skipped outcome plus telemetry.
    let result = dt.insert_best_effort_with_statistics(vertex!([1.0, 2.0]).unwrap());

    match result {
        Ok((
            InsertionOutcome::Skipped {
                error: InsertionError::DuplicateCoordinates { coordinates },
            },
            stats,
        )) => {
            assert_eq!(coordinates, duplicate_coordinates);
            assert!(stats.skipped_duplicate());
            assert_eq!(stats.attempts, 1);
        }
        other => {
            panic!("expected best-effort Ok(Skipped) with DuplicateCoordinates, got: {other:?}")
        }
    }

    // Still in bootstrap (no simplices yet), so validate only Levels 1–2 (elements + structure).
    assert!(dt.validate_structure().is_ok());
    assert_eq!(dt.number_of_vertices(), 1);
}

#[test]
fn delaunay_insert_with_statistics_bootstrap_happy_path_3d() {
    // Happy path: inserting D+1 well-separated vertices should succeed without retries.
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    // Build simplex with well-separated points
    let vertices = vec![
        vertex!([0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0]).unwrap(),
    ];

    for v in vertices {
        let (outcome, stats) = dt.insert_best_effort_with_statistics(v).unwrap();
        assert_matches!(outcome, InsertionOutcome::Inserted { .. });
        assert_eq!(stats.attempts, 1);
    }

    assert_eq!(dt.number_of_vertices(), 4);
}

#[test]
fn delaunay_insert_with_statistics_statistics_fields_3d() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    // Bootstrap phase
    for i in 0..4 {
        let mut coords = [0.0; 3];
        if i > 0 {
            coords[i - 1] = 1.0;
        }

        let (outcome, stats) = dt.insert_with_statistics(vertex!(coords).unwrap()).unwrap();

        // Verify all statistics fields
        assert!(dt.vertex(outcome.vertex_key).is_some());
        assert!(stats.attempts >= 1);
        assert!(!stats.skipped());
        assert!(stats.success());
        assert_eq!(stats.simplices_removed_during_repair, 0);

        if i < 3 {
            assert!(!stats.used_perturbation());
        }
    }

    assert_eq!(dt.number_of_vertices(), 4);
    assert_eq!(dt.number_of_simplices(), 1);
}
// =============================================================================
// PROPERTY TESTS (STATISTICS INVARIANTS)
// =============================================================================

#[test]
fn statistics_invariants() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    // Build simplex
    let vertices = vec![
        vertex!([0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0]).unwrap(),
        vertex!([0.25, 0.25, 0.25]).unwrap(),
    ];

    for v in vertices {
        let (outcome, stats) = dt.insert_with_statistics(v).unwrap();

        assert!(dt.vertex(outcome.vertex_key).is_some());
        // Invariant: success => attempts >= 1
        assert!(
            stats.attempts >= 1,
            "successful insertion must have ≥1 attempt"
        );

        // Invariant: success => success flag set
        assert!(
            stats.success(),
            "successful insertion must set success flag"
        );

        // Invariant: success => not skipped
        assert!(!stats.skipped(), "successful insertion must not be skipped");

        // Invariant: used_perturbation => attempts > 1
        if stats.used_perturbation() {
            assert!(stats.attempts > 1, "perturbation implies multiple attempts");
        }
    }
}
// =============================================================================
// DIMENSIONAL COVERAGE
// =============================================================================

#[test]
fn insert_with_statistics_2d_coverage() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 2> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    let vertices = vec![
        vertex!([0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0]).unwrap(),
        vertex!([0.5, 0.5]).unwrap(),
    ];

    for v in vertices {
        let result = dt.insert_with_statistics(v);
        assert!(result.is_ok(), "2D insertion failed: {result:?}");
    }

    assert_eq!(dt.number_of_vertices(), 4);
}

#[test]
fn insert_with_statistics_3d_coverage() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    let vertices = vec![
        vertex!([0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0]).unwrap(),
        vertex!([0.5, 0.5, 0.5]).unwrap(),
    ];

    for v in vertices {
        let result = dt.insert_with_statistics(v);
        assert!(result.is_ok(), "3D insertion failed: {result:?}");
    }

    assert_eq!(dt.number_of_vertices(), 5);
}

#[test]
fn insert_with_statistics_4d_coverage() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 4> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    let vertices = vec![
        vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
        vertex!([0.2, 0.2, 0.2, 0.2]).unwrap(),
    ];

    for v in vertices {
        let result = dt.insert_with_statistics(v);
        assert!(result.is_ok(), "4D insertion failed: {result:?}");
    }

    assert_eq!(dt.number_of_vertices(), 6);
}

#[test]
fn insert_with_statistics_5d_coverage() {
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 5> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    let vertices = vec![
        vertex!([0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
    ];

    for v in vertices {
        let result = dt.insert_with_statistics(v);
        assert!(result.is_ok(), "5D insertion failed: {result:?}");
    }

    assert_eq!(dt.number_of_vertices(), 6);
}
