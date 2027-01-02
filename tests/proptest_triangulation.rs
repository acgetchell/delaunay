//! Property-based tests for Triangulation layer invariants.
//!
//! This module tests the proof-bearing layer that combines a `Kernel` with a
//! Levels 1–2 `Tds`. `Triangulation` owns Level 3 intrinsic PL topology, Level 4
//! realization, and generic kernel-backed geometric operations.
//!
//! ## Architectural Context
//!
//! Following CGAL's architecture:
//! - **Tds** - Levels 1–2 element and combinatorial consistency (tested in `proptest_tds.rs`)
//! - **Triangulation** - Levels 3–4 topology and realization with a kernel (tested here)
//! - **`DelaunayTriangulation`** - Delaunay-specific operations (tested in `proptest_delaunay_triangulation.rs`)
//!
//! ## Tests Included
//!
//! ### Geometric Quality Metrics
//! Property-based tests for quality metrics including:
//! - Radius ratio bounds (R/r ≥ D for D-dimensional simplex)
//! - Radius ratio scaling and translation invariance
//! - Normalized volume invariance properties
//! - Quality metric consistency (degeneracy detection)
//! - Quality degradation under deformation
//!
//! **Note**: Tests use `DelaunayTriangulation` for construction (most convenient way
//! to obtain valid triangulations), but the properties tested are generic
//! Triangulation-layer concerns applicable to any triangulation with a kernel.
//!
//! ### Future Tests
//!
//! - **Facet iteration** - `facets()`, `boundary_facets()` consistency
//! - **Boundary detection** - Correct identification of hull facets
//! - **Topology repair** - `detect_local_facet_issues` + `repair_local_facet_issues` preserve validity
//! - **Kernel consistency** - Geometric predicates produce consistent results
//!
//! Tests are generated for dimensions 2D-5D using macros to reduce duplication.

#![forbid(unsafe_code)]

#[path = "common/high_dim_smoke.rs"]
mod high_dim_smoke;
#[macro_use]
#[path = "common/proptest_config.rs"]
mod proptest_config;
#[path = "common/proptest_tracing.rs"]
mod proptest_tracing;
#[path = "common/proptest_vertices.rs"]
mod proptest_vertices;
#[path = "../src/tests/tracing_support.rs"]
mod tracing_support;
#[path = "common/vertex_count.rs"]
mod vertex_count;
use delaunay::prelude::construction::{
    DelaunayTriangulation, DelaunayTriangulationBuilder, TopologyGuarantee, Vertex,
};
use delaunay::prelude::geometry::*;
use delaunay::prelude::tds::SimplexKey;
use delaunay::{vertex, vertices_from_points};

use ::uuid::Uuid;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use proptest_vertices::{finite_coordinate, finite_vertices};
use tracing_support::test_tracing;
use vertex_count::unique_vertex_count;

use std::array::from_fn;
use std::cmp::Ordering;
use std::collections::HashMap;

// =============================================================================
// HELPER FUNCTIONS
// =============================================================================

/// Positive diagonal lengths and bounded shear give full-rank triangular edges.
/// This admits inputs independently of any production geometric calculation.
fn well_conditioned_simplex<const D: usize>(
    base: [f64; D],
    lengths: [f64; D],
    shear: f64,
) -> Vec<Point<D>> {
    let mut points = vec![Point::try_new(base).expect("finite fixture coordinates")];
    for (axis, length) in lengths.into_iter().enumerate() {
        let coordinates = from_fn(|coordinate| {
            base[coordinate]
                + match coordinate.cmp(&axis) {
                    Ordering::Less => shear * length,
                    Ordering::Equal => length,
                    Ordering::Greater => 0.0,
                }
        });
        points.push(Point::try_new(coordinates).expect("finite fixture coordinates"));
    }
    points
}

/// Every admitted quality fixture must produce finite positive radii and a ratio.
fn checked_simplex_radius_ratio<const D: usize>(
    points: &[Point<D>],
    context: &str,
) -> Result<f64, TestCaseError> {
    let outer = circumradius(points).map_err(|error| {
        TestCaseError::fail(format!(
            "{context}: {D}D circumradius failed for {points:?}: {error:?}"
        ))
    })?;
    let inner = inradius(points).map_err(|error| {
        TestCaseError::fail(format!(
            "{context}: {D}D inradius failed for {points:?}: {error:?}"
        ))
    })?;
    prop_assert!(
        outer.is_finite() && outer > 0.0 && inner.is_finite() && inner > 0.0,
        "{context}: {D}D radii must be finite and positive: R={outer}, r={inner}, points={points:?}"
    );
    let ratio = outer / inner;
    prop_assert!(
        ratio.is_finite(),
        "{context}: {D}D ratio overflowed: R={outer}, r={inner}"
    );
    Ok(ratio)
}

#[derive(Clone, Copy, Debug)]
enum QualityMetric {
    RadiusRatio,
    NormalizedVolume,
}

/// Transform each vertex and record its new identity together, in input order.
fn assert_metric_invariance<const D: usize>(
    vertices: &[Vertex<(), D>],
    metric: QualityMetric,
    transformation: &str,
    mut transform: impl FnMut([f64; D]) -> [f64; D],
) -> Result<(), TestCaseError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let build = |input: &[Vertex<(), D>], stage: &str| {
        DelaunayTriangulationBuilder::new(input)
            .topology_guarantee(TopologyGuarantee::PLManifold)
            .build()
            .map_err(|error| {
                TestCaseError::fail(format!(
                    "{D}D {transformation} {metric:?} {stage} construction failed: {error:?}"
                ))
            })
    };
    let original = build(vertices, "source")?;
    let (transformed, uuid_map): (Vec<Vertex<(), D>>, HashMap<_, _>) = vertices
        .iter()
        .map(|vertex| {
            let coords = transform(*vertex.point().coords());
            let moved = vertex!(coords).expect("bounded transform has finite coordinates");
            let mapping = (vertex.uuid(), moved.uuid());
            (moved, mapping)
        })
        .unzip();
    let transformed = build(&transformed, "transformed")?;
    let (floor, tolerance) = match metric {
        QualityMetric::RadiusRatio => (1.0, 0.05),
        QualityMetric::NormalizedVolume => (1e-6, 0.01),
    };
    let measure = |dt: &DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>, key, stage: &str| {
        match metric {
            QualityMetric::RadiusRatio => radius_ratio(dt.as_triangulation(), key),
            QualityMetric::NormalizedVolume => normalized_volume(dt.as_triangulation(), key),
        }
        .map_err(|error| {
            TestCaseError::fail(format!(
                "{D}D {transformation} {stage} {metric:?} failed for simplex {key:?}: {error:?}"
            ))
        })
    };
    compare_transformed_simplices(&original, &transformed, &uuid_map, |orig_key, trans_key| {
        let before = measure(&original, orig_key, "source")?;
        let after = measure(&transformed, trans_key, "transformed")?;
        let relative_difference = (before - after).abs() / before.max(floor);
        prop_assert!(
            relative_difference < tolerance,
            "{}D {:?} should be invariant under {}: {} vs {} (diff: {})",
            D,
            metric,
            transformation,
            before,
            after,
            relative_difference
        );
        Ok(())
    })
}

/// Match simplices by unordered vertex UUIDs and compare in original simplex order.
/// Removing each signature on use enforces a one-to-one match even for degenerate inputs.
fn compare_transformed_simplices<const D: usize, F>(
    dt_orig: &DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>,
    dt_transformed: &DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>,
    uuid_map: &HashMap<Uuid, Uuid>,
    mut compare_fn: F,
) -> Result<(), TestCaseError>
where
    F: FnMut(SimplexKey, SimplexKey) -> Result<(), TestCaseError>,
{
    let orig_simplex_count = dt_orig.number_of_simplices();
    let transformed_simplex_count = dt_transformed.number_of_simplices();
    prop_assert_eq!(
        orig_simplex_count,
        transformed_simplex_count,
        "transformed triangulation must have the same simplex count for a one-to-one match"
    );
    let mut unmatched = HashMap::with_capacity(transformed_simplex_count);
    for (key, simplex) in dt_transformed.simplices() {
        let mut signature = simplex
            .vertices()
            .iter()
            .map(|&vertex_key| {
                dt_transformed
                    .vertex_uuid_from_key(vertex_key)
                    .ok_or_else(|| {
                        TestCaseError::fail(format!("missing transformed vertex {vertex_key:?}"))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        signature.sort_unstable();
        prop_assert!(
            unmatched.insert(signature, key).is_none(),
            "duplicate transformed simplex at {key:?}"
        );
    }

    for (orig_key, simplex) in dt_orig.simplices() {
        let mut signature = simplex
            .vertices()
            .iter()
            .map(|&vertex_key| {
                let uuid = dt_orig.vertex_uuid_from_key(vertex_key).ok_or_else(|| {
                    TestCaseError::fail(format!("missing original vertex {vertex_key:?}"))
                })?;
                uuid_map.get(&uuid).copied().ok_or_else(|| {
                    TestCaseError::fail(format!("missing transformed UUID mapping for {uuid}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        signature.sort_unstable();
        let trans_key = unmatched.remove(&signature).ok_or_else(|| {
            TestCaseError::fail(format!(
                "missing transformed simplex matching original simplex {orig_key:?}"
            ))
        })?;
        compare_fn(orig_key, trans_key)?;
    }
    prop_assert!(
        unmatched.is_empty(),
        "every transformed simplex must be matched"
    );
    Ok(())
}

// =============================================================================
// UUID MAPPING REGRESSIONS
// =============================================================================

fn assert_transformed_simplex_mapping_contract<const D: usize>()
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let points = well_conditioned_simplex::<D>([0.0; D], [1.0; D], 0.0);
    let vertices = vertices_from_points(&points);
    let dt = DelaunayTriangulationBuilder::new(&vertices)
        .build()
        .expect("unit simplex fixture should build");
    assert_eq!(dt.number_of_simplices(), 1);
    let mut uuid_map: HashMap<_, _> = dt
        .vertices()
        .map(|(_, vertex)| (vertex.uuid(), vertex.uuid()))
        .collect();
    let mut compared_pairs = Vec::new();

    compare_transformed_simplices(&dt, &dt, &uuid_map, |orig, transformed| {
        compared_pairs.push((orig, transformed));
        Ok(())
    })
    .expect("complete identity mapping should compare the simplex");
    assert_eq!(compared_pairs.len(), 1);
    assert_eq!(compared_pairs[0].0, compared_pairs[0].1);

    let error = compare_transformed_simplices(&dt, &dt, &uuid_map, |_, _| {
        Err(TestCaseError::fail("metric comparison failed"))
    })
    .unwrap_err();
    assert!(
        matches!(error, TestCaseError::Fail(reason) if reason.to_string() == "metric comparison failed")
    );

    let missing_uuid = vertices[D].uuid();
    assert!(uuid_map.remove(&missing_uuid).is_some());
    compared_pairs.clear();
    let error = compare_transformed_simplices(&dt, &dt, &uuid_map, |orig, transformed| {
        compared_pairs.push((orig, transformed));
        Ok(())
    })
    .unwrap_err();
    assert!(matches!(error, TestCaseError::Fail(reason)
            if reason.to_string() == format!("missing transformed UUID mapping for {missing_uuid}")));
    assert_eq!(compared_pairs.as_slice(), []);
}

#[test]
fn transformed_simplex_mapping_contract_2d() {
    assert_transformed_simplex_mapping_contract::<2>();
}

#[test]
fn transformed_simplex_mapping_contract_3d() {
    assert_transformed_simplex_mapping_contract::<3>();
}

#[test]
fn transformed_simplex_mapping_contract_4d() {
    assert_transformed_simplex_mapping_contract::<4>();
}

#[test]
fn transformed_simplex_mapping_contract_5d() {
    assert_transformed_simplex_mapping_contract::<5>();
}

// =============================================================================
// DIMENSIONAL TEST GENERATION MACROS
// =============================================================================

/// Macro to generate simplex-only quality metric property tests for a given dimension
macro_rules! test_simplex_quality_properties {
    ($dim:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                /// Property: Radius ratio R/r ≥ D for non-degenerate D-simplices
                $(#[$attr])*
                #[test]
                fn [<prop_radius_ratio_lower_bound_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    lengths in prop::array::[<uniform $dim>](0.5f64..2.0f64),
                    shear in -0.25f64..0.25f64
                ) {
                    let points = well_conditioned_simplex::<$dim>(base, lengths, shear);
                    let ratio = checked_simplex_radius_ratio(&points, "lower bound")?;
                    prop_assert!(
                        ratio >= f64::from($dim) - 1e-8,
                        "{}D radius ratio {ratio} must be >= {} for {points:?}",
                        $dim, $dim
                    );
                }

                /// Property: Radius ratio is scale-invariant
                $(#[$attr])*
                #[test]
                fn [<prop_radius_ratio_scale_invariant_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    lengths in prop::array::[<uniform $dim>](0.5f64..2.0f64),
                    shear in -0.25f64..0.25f64,
                    scale in 0.1f64..10.0f64
                ) {
                    let points = well_conditioned_simplex::<$dim>(base, lengths, shear);
                    let ratio = checked_simplex_radius_ratio(&points, "before scaling")?;
                    let scaled: Vec<_> = points.iter().map(|point| {
                        Point::try_new(point.coords().map(|coordinate| coordinate * scale))
                            .expect("bounded scaled coordinates")
                    }).collect();
                    let scaled_ratio = checked_simplex_radius_ratio(&scaled, "after scaling")?;
                    prop_assert!(
                        (ratio - scaled_ratio).abs() <= 1e-8 * ratio.max(scaled_ratio),
                        "{}D radius ratio changed under scale {scale}: {ratio} vs {scaled_ratio}; points={points:?}",
                        $dim
                    );
                }

                /// Property: Equal axis lengths give a lower ratio than an elongated simplex.
                $(#[$attr])*
                #[test]
                fn [<prop_elongation_worsens_ratio_ $dim d>](
                    base_scale in 0.1f64..10.0f64
                ) {
                    // Create a right simplex with equal axis lengths.
                    let mut axis_points = Vec::new();

                    // First vertex at origin (scaled)
                    let origin = [0.0f64; $dim];
                    axis_points.push(Point::try_new(origin).expect("finite point coordinates"));

                    // D more vertices with one coordinate = base_scale
                    for i in 0..$dim {
                        let mut coords = [0.0f64; $dim];
                        coords[i] = base_scale;
                        axis_points.push(Point::try_new(coords).expect("finite point coordinates"));
                    }

                    // Create a flatter simplex (still valid but lower quality)
                    // Make it elongated in one direction with small extent in others
                    let mut elongated_points = Vec::with_capacity($dim + 1);
                    elongated_points.push(Point::try_new([0.0f64; $dim]).expect("finite point coordinates"));
                    for i in 0..$dim {
                        let mut coords = [0.0f64; $dim];
                        let i_f64: f64 = safe_usize_to_scalar(i).unwrap();
                        coords[0] = (10.0 + i_f64) * base_scale;
                        let axis = (i + 1) % $dim;
                        coords[axis] = 0.05_f64.mul_add(base_scale, coords[axis]);
                        elongated_points.push(Point::try_new(coords).expect("finite point coordinates"));
                    }

                    let axis_ratio = checked_simplex_radius_ratio(&axis_points, "equal axes")?;
                    let elongated_ratio = checked_simplex_radius_ratio(&elongated_points, "elongated")?;
                    prop_assert!(
                        axis_ratio < elongated_ratio * 0.9,
                        "{}D equal-axis ratio ({axis_ratio}) should be better than elongated ({elongated_ratio}), scale={base_scale}",
                        $dim
                    );
                }

                /// Property: Compressing one axis degrades quality without losing rank.
                $(#[$attr])*
                #[test]
                fn [<prop_compression_worsens_ratio_ $dim d>](
                    base_scale in 0.1f64..10.0f64
                ) {
                    // Create a right simplex with equal axis lengths.
                    let mut axis_points = Vec::new();
                    axis_points.push(Point::try_new([0.0f64; $dim]).expect("finite point coordinates"));
                    for i in 0..$dim {
                        let mut coords = [0.0f64; $dim];
                        coords[i] = base_scale;
                        axis_points.push(Point::try_new(coords).expect("finite point coordinates"));
                    }

                    // Compress the final axis to one percent of its original length.
                    let mut compressed_points = axis_points.clone();
                    let last = compressed_points.last_mut().expect("simplex has D+1 vertices");
                    *last = Point::try_new(last.coords().map(|coordinate| coordinate * 0.01))
                        .expect("finite point coordinates");

                    // The compressed simplex should have a larger radius ratio.
                    let axis_ratio = checked_simplex_radius_ratio(&axis_points, "equal axes")?;
                    let compressed_ratio = checked_simplex_radius_ratio(&compressed_points, "compressed axis")?;
                    prop_assert!(
                        compressed_ratio > axis_ratio * 1.5,
                        "{}D compressed-axis ratio ({compressed_ratio}) should be worse than equal-axis ({axis_ratio}), scale={base_scale}",
                        $dim
                    );
                }
            }
        }
    };
}

/// Macro to generate quality metric property tests for a given dimension
macro_rules! test_quality_properties {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {

                /// Property: Radius ratio is always positive for valid simplices
                $(#[$attr])*
                #[test]
                fn [<prop_radius_ratio_positive_ $dim d>](
                    vertices in finite_vertices::<$dim>($min_vertices..=$max_vertices)
                ) {
                    let dt = DelaunayTriangulationBuilder::new(&vertices)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D positive-radius-ratio fixture construction failed: {error:?}",
                            $dim,
                        )))?;
                    let tri = dt.as_triangulation();
                    for (simplex_key, _) in dt.simplices() {
                        let ratio = radius_ratio(tri, simplex_key).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D radius ratio failed for simplex {simplex_key:?}: {error:?}",
                                $dim,
                            ))
                        })?;
                        prop_assert!(
                            ratio > 0.0,
                            "{}D radius ratio should be positive, got {}",
                            $dim,
                            ratio
                        );
                    }
                }


                /// Property: Radius ratio is translation-invariant
                $(#[$attr])*
                #[test]
                fn [<prop_radius_ratio_translation_invariant_ $dim d>](
                    vertices in finite_vertices::<$dim>($min_vertices..=$max_vertices),
                    translation in prop::array::[<uniform $dim>](finite_coordinate())
                ) {
                    assert_metric_invariance(
                        &vertices,
                        QualityMetric::RadiusRatio,
                        "translation",
                        |coords| from_fn(|axis| coords[axis] + translation[axis]),
                    )?;
                }

                /// Property: Normalized volume is translation-invariant
                $(#[$attr])*
                #[test]
                fn [<prop_normalized_volume_translation_invariant_ $dim d>](
                    vertices in finite_vertices::<$dim>($min_vertices..=$max_vertices),
                    translation in prop::array::[<uniform $dim>](finite_coordinate())
                ) {
                    assert_metric_invariance(
                        &vertices,
                        QualityMetric::NormalizedVolume,
                        "translation",
                        |coords| from_fn(|axis| coords[axis] + translation[axis]),
                    )?;
                }

                /// Property: Normalized volume is scale-invariant (uniform scaling)
                $(#[$attr])*
                #[test]
                fn [<prop_normalized_volume_scale_invariant_ $dim d>](
                    vertices in finite_vertices::<$dim>($min_vertices..=$max_vertices),
                    scale in 0.1f64..10.0f64
                ) {
                    assert_metric_invariance(
                        &vertices,
                        QualityMetric::NormalizedVolume,
                        "uniform scaling",
                        |coords| coords.map(|value| value * scale),
                    )?;
                }

                /// Property: Each metric respects its own dimensionally correct cutoff
                $(#[$attr])*
                #[test]
                fn [<prop_degeneracy_consistency_ $dim d>](
                    vertices in finite_vertices::<$dim>($min_vertices..=$max_vertices)
                ) {
                    let dt = DelaunayTriangulationBuilder::new(&vertices)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D degeneracy-consistency fixture construction failed: {error:?}",
                            $dim,
                        )))?;
                    let tri = dt.as_triangulation();
                    prop_assert!(dt.number_of_simplices() > 0);
                    for (key, simplex) in dt.simplices() {
                        let points: Vec<_> = simplex.vertices().iter()
                            .map(|&v| *tri.vertex(v).unwrap().point()).collect();
                        let mut sum = 0.0;
                        let mut count = 0_u32;
                        for (i, p) in points.iter().enumerate() {
                            for q in &points[..i] {
                                sum += p.coords().iter().zip(q.coords()).fold(
                                    0.0_f64, |length, (x, y)| length.hypot(x-y)
                                );
                                count += 1;
                            }
                        }
                        let mean = sum / f64::from(count);
                        let epsilon = (1e-8 * mean).max(1e-12);
                        let radius = inradius(&points).map_err(|e| TestCaseError::fail(
                            format!("{}D {key:?} reference inradius: {e:?}", $dim)))?;
                        let volume = simplex_volume(&points).map_err(|e| TestCaseError::fail(
                            format!("{}D {key:?} reference volume: {e:?}", $dim)))?;
                        let threshold = epsilon.powi($dim);
                        let rr = radius_ratio(tri, key);
                        let nv = normalized_volume(tri, key);
                        let rr_ok = if radius < epsilon {
                            matches!(rr, Err(QualityError::DegenerateSimplex {
                                measure: QualityDegeneracyMeasure::Inradius, ..
                            }))
                        } else { matches!(rr, Ok(x) if x.is_finite() && x > 0.0) };
                        prop_assert!(rr_ok, "{}D {key:?} r={radius} cutoff={epsilon} ratio={rr:?}", $dim);
                        let nv_ok = if volume < threshold {
                            matches!(nv, Err(QualityError::DegenerateSimplex {
                                measure: QualityDegeneracyMeasure::Volume, ..
                            }))
                        } else if mean < epsilon {
                            matches!(nv, Err(QualityError::DegenerateSimplex {
                                measure: QualityDegeneracyMeasure::AverageEdgeLength, ..
                            }))
                        } else { matches!(nv, Ok(x) if x.is_finite() && x > 0.0) };
                        prop_assert!(nv_ok, "{}D {key:?} V={volume} cutoff={threshold} normalized={nv:?}", $dim);
                    }
                }

            }
        }
    };
}

// Generate tests for dimensions 2-5
// Simplex-only quality metrics (D+1 points)
test_simplex_quality_properties!(2);
test_simplex_quality_properties!(3);
test_simplex_quality_properties!(4);
test_simplex_quality_properties!(5);
// Parameters: dimension, min_vertices, max_vertices
test_quality_properties!(2, 4, 10);
test_quality_properties!(3, 5, 12);
test_quality_properties!(4, 6, 14, #[cfg(feature = "slow-tests")]);
test_quality_properties!(5, 7, 16, #[cfg(feature = "slow-tests")]);

// =============================================================================
// FACET TOPOLOGY INVARIANT TESTS
// =============================================================================

/// Macro to generate facet topology invariant property tests for a given dimension.
///
/// These tests verify the **critical manifold topology invariant**: each facet
/// must be incident to at most 2 simplices (one-sided or two-sided). This
/// invariant is essential for facet walking used in point location.
///
/// The localized validation functions (`detect_local_facet_issues`,
/// `repair_local_facet_issues`) maintain this invariant in O(k) time.
macro_rules! test_facet_topology_invariant {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                /// Property: All simplices in a valid triangulation have no over-shared facets
                $(#[$attr])*
                #[test]
                fn [<prop_no_over_shared_facets_ $dim d>](
                    vertices in prop::collection::vec(
                        prop::array::[<uniform $dim>](finite_coordinate()).prop_map(|coords| vertex!(coords).unwrap()),
                        $min_vertices..$max_vertices
                    )
                ) {
                    // Exact coordinate duplicates can leave the generator below the construction domain.
                    prop_assume!(unique_vertex_count(&vertices) > $dim);
                    let dt = DelaunayTriangulation::builder(&vertices)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D no-over-shared-facets fixture construction failed: {error:?}",
                            $dim,
                        )))?;
                    let tri = dt.as_triangulation();

                    // Get all simplex keys
                    let simplex_keys: Vec<_> = tri.simplices().map(|(k, _)| k).collect();

                    // Validate no over-shared facets
                    let has_issues = tri.has_local_facet_issues(&simplex_keys)?;
                    prop_assert!(
                        !has_issues,
                        "{}D: Triangulation has over-shared facets (violates manifold topology invariant)",
                        $dim
                    );
                }

                /// Property: Repeated keys cannot invent over-sharing on a valid owner
                $(#[$attr])*
                #[test]
                fn [<prop_repeated_keys_preserve_facet_degree_ $dim d>](
                    vertices in prop::collection::vec(
                        prop::array::[<uniform $dim>](finite_coordinate()).prop_map(|coords| vertex!(coords).unwrap()),
                        $min_vertices..$max_vertices
                    )
                ) {
                    // Exact coordinate duplicates can leave the generator below the construction domain.
                    prop_assume!(unique_vertex_count(&vertices) > $dim);
                    let dt = DelaunayTriangulation::builder(&vertices)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D facet-repair fixture construction failed: {error:?}",
                            $dim,
                        )))?;
                    let tri = dt.into_triangulation();
                    let keys: Vec<_> = tri.simplices().map(|(k, _)| k).collect();
                    prop_assert!(!keys.is_empty());
                    prop_assert!(!tri.has_local_facet_issues(&keys.repeat(3))?);
                    tri.validate().map_err(|err| TestCaseError::fail(format!("{err:?}")))?;
                }

                /// Property: Empty simplex list returns no issues
                $(#[$attr])*
                #[test]
                fn [<prop_empty_simplex_list_no_issues_ $dim d>](
                    vertices in prop::collection::vec(
                        prop::array::[<uniform $dim>](finite_coordinate()).prop_map(|coords| vertex!(coords).unwrap()),
                        $min_vertices..$max_vertices
                    )
                ) {
                    // Exact coordinate duplicates can leave the generator below the construction domain.
                    prop_assume!(unique_vertex_count(&vertices) > $dim);
                    let dt = DelaunayTriangulation::builder(&vertices)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D empty-facet-scope fixture construction failed: {error:?}",
                            $dim,
                        )))?;
                    let tri = dt.as_triangulation();

                    // Empty simplex list should always return None
                    let issues = tri.has_local_facet_issues(&[])?;
                    prop_assert!(
                        !issues,
                        "{}D: Empty simplex list should have no issues",
                        $dim
                    );
                }
            }
        }
    };
}

// Generate facet topology invariant tests for dimensions 2-5
// Parameters: dimension, min_vertices, max_vertices
test_facet_topology_invariant!(2, 4, 10);
test_facet_topology_invariant!(3, 5, 12);
test_facet_topology_invariant!(4, 6, 14, #[cfg(feature = "slow-tests")]);
test_facet_topology_invariant!(5, 7, 16, #[cfg(feature = "slow-tests")]);

// =============================================================================
// FAST HIGH-DIMENSIONAL FACET TOPOLOGY SMOKE TESTS
// =============================================================================

macro_rules! gen_high_dim_facet_topology_smoke {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal) => {
        pastey::paste! {
            #[test]
            fn [<prop_high_dim_facet_topology_active_smoke_ $dim d>]() {
                let _tracing = test_tracing("warn");
                let strategy = prop::collection::vec(
                    prop::array::[<uniform $dim>](finite_coordinate()).prop_map(|coords| vertex!(coords).unwrap()),
                    $min_vertices..=$max_vertices,
                );
                high_dim_smoke::run(
                    concat!("prop_high_dim_facet_topology_active_smoke_", stringify!($dim), "d"),
                    &strategy,
                    |vertices| DelaunayTriangulation::builder(vertices)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build(),
                    |dt| {
                        let tri = dt.as_triangulation();
                        let simplex_keys: Vec<_> = tri.simplices().map(|(key, _)| key).collect();
                        let issues = tri.has_local_facet_issues(&simplex_keys)?;
                        prop_assert!(
                            !issues,
                            "{}D active facet-topology smoke should have no over-shared facets",
                            $dim
                        );

                        let empty_issues = tri.has_local_facet_issues(&[])?;
                        prop_assert!(
                            !empty_issues,
                            "{}D active facet-topology smoke empty scope should have no issues",
                            $dim
                        );
                        Ok(())
                    },
                );
            }
        }
    };
}

gen_high_dim_facet_topology_smoke!(4, 6, 8);
gen_high_dim_facet_topology_smoke!(5, 7, 9);
