//! Property-based tests for `DelaunayTriangulation` invariants.
//!
//! This module tests all Delaunay-specific properties including both structural
//! invariants and the expensive geometric Delaunay property validation.
//!
//! ## Architectural Context
//!
//! Following CGAL's architecture:
//! - **Tds** - Levels 1–2 element and combinatorial consistency (tested in `proptest_tds.rs`)
//! - **Triangulation** - Levels 3–4 topology and realization with a kernel (tested in `proptest_triangulation.rs`)
//! - **`DelaunayTriangulation`** - Level 5 Delaunay certification and operations (tested here)
//!
//! ## Invariants Tested
//!
//! ### Structural Invariants (Fast)
//! - **Incremental insertion validity** - Triangulation remains valid after each insertion
//! - **Duplicate coordinate rejection** - Geometric duplicate detection at insertion time
//!
//! ### Delaunay Property
//! - **Empty circumsphere condition** - No vertex lies strictly inside any simplex's circumsphere (2D-5D)
//! - **Insertion-order robustness** - Levels 1–5 across input orders in 2D–5D and identical tetrahedra in 3D general position.
//! - **Duplicate cloud integration** - Full pipeline with messy real-world inputs (2D-5D: duplicates + near-duplicates)
//!
//! All structural tests construct with `DelaunayTriangulation::builder(...).topology_guarantee(TopologyGuarantee::PLManifold).build()`
//! and then use `insert()`, ensuring PL-manifoldness by construction while maintaining
//! invariants through the incremental cavity-based insertion algorithm.
//!
//! ## Performance Note
//!
//! Delaunay property validation uses a fast local certificate for the common
//! case and the exact global empty-circumsphere check when the stronger local
//! flip-normal-form check is inconclusive.

#![forbid(unsafe_code)]

#[path = "common/duplicate_cloud.rs"]
mod duplicate_cloud;
#[path = "common/owner_snapshot.rs"]
mod owner_snapshot;
#[macro_use]
#[path = "common/proptest_config.rs"]
mod proptest_config;
#[path = "common/proptest_points.rs"]
mod proptest_points;
#[path = "common/proptest_tracing.rs"]
mod proptest_tracing;
#[path = "../src/tests/tracing_support.rs"]
mod tracing_support;
#[path = "common/vertex_count.rs"]
mod vertex_count;
use delaunay::prelude::construction::{
    ConstructionOptions, DedupPolicy, DelaunayIncrementalBuilder, DelaunayTriangulation,
    InsertionOrderStrategy, TopologyGuarantee, Vertex,
};
use delaunay::prelude::geometry::*;
use delaunay::prelude::insertion::{InsertionError, InsertionOutcome};
use delaunay::prelude::validation::ValidationPolicy;
use delaunay::{vertex, vertices_from_points};

use duplicate_cloud::{duplicate_cloud_options, expected_duplicate_cloud_ids};
use la_stack::{BigInt, BigRational};
use num_traits::{One, Zero};
use owner_snapshot::{FailureSnapshot, snapshot_failure_state};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestCaseError, TestRunner};
use proptest_config::{repository_default, with_default_cases};
use proptest_points::finite_point;
use proptest_tracing::report_cases;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Error as JsonError, Value};
use tracing_support::test_tracing;
use uuid::Uuid;
use vertex_count::{coordinate_bits, unique_point_count, unique_vertex_count};

use std::cmp::Ordering;
use std::process::Command;
use std::{array, cell::RefCell, collections::HashSet, env, time::Instant};

/// Include runtime identities and incidence omitted by UUID-based serialization.
fn rollback_state<K, const D: usize>(
    triangulation: &DelaunayTriangulation<K, (), (), D>,
) -> Result<(FailureSnapshot<D>, Value), JsonError>
where
    K: Clone,
{
    let state = snapshot_failure_state(triangulation.as_triangulation());
    let tds = triangulation.clone().into_triangulation().into_tds();
    serde_json::to_value(tds).map(|snapshot| (state, snapshot))
}

// =============================================================================
// TEST CONFIGURATION
// =============================================================================

const PROPTEST_COORD_NONZERO_EPS: f64 = 1e-6;

/// Strategy for generating finite `f64` coordinates in a reasonable range.
///
/// ### Why filter out near-zero values?
///
/// Proptest shrinkers aggressively drive floating-point values toward `0.0`. In this crate, a
/// large fraction of the `~0` input space corresponds to geometric degeneracies (many coordinates
/// exactly `0`, many points on coordinate hyperplanes, coincident/near-coincident vertices, etc.).
/// Those cases are useful to test, but they tend to dominate shrinking and can turn unrelated
/// failures into “degenerate topology” noise.
///
/// We therefore exclude `|x| < 1e-6` as a **shrink guard**. The value `1e-6` is intentionally tiny
/// relative to the generated range `[-100, 100]` (1e-8 of the range), and is **not** intended to
/// be a geometric tolerance.
///
/// Coverage note: small-coordinate edge cases are exercised via targeted deterministic tests (see
/// [`tests/delaunay_edge_cases.rs`](tests/delaunay_edge_cases.rs:1)), which can be expanded if we
/// need stronger coverage of coordinate-scaling issues.
fn finite_coordinate() -> impl Strategy<Value = f64> {
    let eps = PROPTEST_COORD_NONZERO_EPS;
    prop_oneof![(-100.0..=-eps), (eps..=100.0)]
}

/// Strategy for generating non-finite `f64` coordinates.
fn non_finite_coordinate() -> impl Strategy<Value = f64> {
    prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY),]
}

/// Keep the first vertex at each exact coordinate in input order.
fn dedup_vertices_by_coords<const D: usize>(
    mut vertices: Vec<Vertex<(), D>>,
) -> Vec<Vertex<(), D>> {
    let mut seen = HashSet::with_capacity(vertices.len());
    vertices.retain(|vertex| seen.insert(coordinate_bits(vertex.point())));
    vertices
}

/// Guardrail filter: reject pathological shrink targets with too many points lying exactly on any
/// coordinate hyperplane (`x_i == 0.0`).
///
/// This is currently redundant with `finite_coordinate()` (we filter out `|x| <= 1e-6`), but we
/// keep it as defense-in-depth in case the generators change.
///
/// Returns `true` iff **no** coordinate hyperplane contains `>= D` input vertices.
fn has_no_coordinate_hyperplane_degeneracy<const D: usize>(vertices: &[Vertex<(), D>]) -> bool {
    let mut axis_counts = [0usize; D];

    for v in vertices {
        let coords = *v.point().coords();
        for a in 0..D {
            if coords[a] == 0.0 {
                axis_counts[a] += 1;
            }
        }
    }

    axis_counts.iter().all(|&count| count < D)
}

/// Conservative “general position” filter for the specialized 3D insertion-order property.
///
/// This rejects point sets that contain *any* nearly-coplanar tetrahedron (4-point subset).
///
/// Rationale:
/// - Nearly-coplanar tetrahedra are a common proptest shrink target and correlate with 3D
///   cavity-boundary ridge-fan degeneracy / topology-repair edge cases.
/// - This property is specifically scoped to the “standard incremental path” where we want
///   the same validated tetrahedralization across insertion orders,
///   leaving degenerate/perturbation behavior to dedicated suites.
fn has_no_nearly_coplanar_tetrahedra_3d(vertices: &[Vertex<(), 3>]) -> bool {
    // Relative threshold: volume6 scales with L^3, so compare against scale^3.
    // Intentionally loose: we only want to drop “shrink-pathological” nearly-coplanar cases,
    // not typical random inputs.
    const REL_EPS: f64 = 1e-12;

    fn sub(lhs: [f64; 3], rhs: [f64; 3]) -> [f64; 3] {
        [lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]]
    }

    fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
        [
            u[1].mul_add(v[2], -(u[2] * v[1])),
            u[2].mul_add(v[0], -(u[0] * v[2])),
            u[0].mul_add(v[1], -(u[1] * v[0])),
        ]
    }

    fn dot(u: [f64; 3], v: [f64; 3]) -> f64 {
        u[2].mul_add(v[2], u[0].mul_add(v[0], u[1] * v[1]))
    }

    fn norm2(u: [f64; 3]) -> f64 {
        dot(u, u).sqrt()
    }

    let vertex_count = vertices.len();
    if vertex_count < 4 {
        return true;
    }

    for i in 0..vertex_count {
        for j in (i + 1)..vertex_count {
            for k in (j + 1)..vertex_count {
                for l in (k + 1)..vertex_count {
                    let point_a = *vertices[i].point().coords();
                    let point_b = *vertices[j].point().coords();
                    let point_c = *vertices[k].point().coords();
                    let point_d = *vertices[l].point().coords();

                    let ab = sub(point_b, point_a);
                    let ac = sub(point_c, point_a);
                    let ad = sub(point_d, point_a);

                    let volume6 = dot(ab, cross(ac, ad)).abs();
                    let scale = norm2(ab).max(norm2(ac)).max(norm2(ad));

                    // If scale is 0 (or NaN), we treat as degenerate (reject),
                    // though earlier dedup should have removed exact duplicates.
                    if scale.partial_cmp(&0.0) != Some(Ordering::Greater) {
                        return false;
                    }

                    let threshold = REL_EPS * scale.powi(3);
                    if volume6 <= threshold {
                        return false;
                    }
                }
            }
        }
    }

    true
}

/// Conservative “general position” filter for the specialized 3D insertion-order property.
///
/// Rejects point sets that contain any co-spherical degeneracy among 5 points.
///
/// Rationale:
/// - In a non-degenerate 3D Delaunay triangulation, no 5 points lie on the same sphere.
/// - Co-spherical inputs are exactly where the cavity boundary can become non-manifold
///   (ridge fan: >2 boundary facets sharing an edge) and where insertion-order can change
///   the chosen triangulation.
/// - This property is intentionally scoped to a slice of 3D space where we expect insertion-order
///   invariance of the tetrahedron set without depending on perturbation heuristics.
fn has_no_cospherical_5_tuples_3d(vertices: &[Vertex<(), 3>]) -> Result<bool, TestCaseError> {
    const MAX_N: usize = 15;
    let n = vertices.len();
    if n < 5 {
        return Ok(true);
    }
    // One independent 4x4 determinant per unordered tuple, rather than five
    // calls to the production predicate whose behavior this property exercises.
    let allow_slow = env::var_os("DELAUNAY_ALLOW_SLOW_COSPHERICAL_FILTER").is_some();
    assert!(
        n <= MAX_N || allow_slow,
        "cospherical admission exceeds MAX_N={MAX_N}; set DELAUNAY_ALLOW_SLOW_COSPHERICAL_FILTER=1 for intentional larger inputs"
    );
    let lifted = vertices
        .iter()
        .map(|vertex| {
            let mut row = array::from_fn::<_, 4, _>(|_| BigRational::zero());
            for (axis, &coordinate) in vertex.point().coords().iter().enumerate() {
                row[axis] = BigRational::from_float(coordinate)
                    .ok_or_else(|| TestCaseError::fail("nonfinite admission coordinate"))?;
            }
            row[3] = row[..3]
                .iter()
                .map(|coordinate| coordinate * coordinate)
                .sum();
            Ok(row)
        })
        .collect::<Result<Vec<_>, TestCaseError>>()?;
    // Every stored f64 and its exact squared norm is dyadic. Multiplying each
    // column by its largest (positive, power-of-two) denominator preserves
    // determinant zero and clears all fractions once for the whole point set.
    // Integer expansion avoids a rational GCD for every product in every tuple.
    let scales: [BigInt; 4] = array::from_fn(|column| {
        lifted
            .iter()
            .map(|row| row[column].denom())
            .max()
            .unwrap()
            .clone()
    });
    let lifted: Vec<[BigInt; 4]> = lifted
        .iter()
        .map(|row| {
            array::from_fn(|column| row[column].numer() * (&scales[column] / row[column].denom()))
        })
        .collect();
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                for l in (k + 1)..n {
                    for m in (l + 1)..n {
                        let indices = [i, j, k, l];
                        let matrix = array::from_fn(|row| {
                            array::from_fn(|column| {
                                &lifted[indices[row]][column] - &lifted[m][column]
                            })
                        });
                        if determinant_four_by_expansion(&matrix).is_zero() {
                            return Ok(false);
                        }
                    }
                }
            }
        }
    }
    Ok(true)
}

/// Leibniz expansion over 24 permutations, independent of the production
/// filtered determinant and Bareiss backend. Only exact zero is used here.
fn determinant_four_by_expansion(matrix: &[[BigInt; 4]; 4]) -> BigInt {
    let mut determinant = BigInt::zero();
    for a in 0..4 {
        for b in (0..4).filter(|&b| b != a) {
            for c in (0..4).filter(|&c| c != a && c != b) {
                let permutation = [a, b, c, 6 - a - b - c];
                let inversions = (0..4)
                    .map(|i| {
                        ((i + 1)..4)
                            .filter(|&j| permutation[i] > permutation[j])
                            .count()
                    })
                    .sum::<usize>();
                let term = permutation
                    .iter()
                    .enumerate()
                    .fold(BigInt::one(), |product, (row, &column)| {
                        product * &matrix[row][column]
                    });
                if inversions.is_multiple_of(2) {
                    determinant += term;
                } else {
                    determinant -= term;
                }
            }
        }
    }
    determinant
}

#[test]
fn independent_cospherical_admission_has_exact_controls() {
    // The unit tetrahedron sphere is sum(x_i^2 - x_i) = 0.
    let mut vertices = vec![
        vertex!([0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0]).unwrap(),
        vertex!([1.0, 1.0, 1.0]).unwrap(),
    ];
    assert!(!has_no_cospherical_5_tuples_3d(&vertices).unwrap());
    let scaled: Vec<_> = vertices
        .iter()
        .map(|vertex| {
            vertex!(
                vertex
                    .point()
                    .coords()
                    .map(|coordinate| coordinate.mul_add(0.125, 0.25))
            )
            .unwrap()
        })
        .collect();
    assert!(!has_no_cospherical_5_tuples_3d(&scaled).unwrap());
    vertices[4] = vertex!([2.0, 2.0, 2.0]).unwrap(); // power = 6, strictly outside.
    assert!(has_no_cospherical_5_tuples_3d(&vertices).unwrap());
    vertices.swap(0, 3);
    assert!(has_no_cospherical_5_tuples_3d(&vertices).unwrap());
}

/// Assert the layered validation contract we rely on in these properties:
/// - Levels 1–3 only (elements + structure + topology)
/// - Levels 4–5 (realization + Delaunay empty-circumsphere) are intentionally NOT asserted here
macro_rules! prop_assert_levels_1_to_3_valid {
    ($dim:expr, $dt:expr, $context:expr) => {{
        let validation = ($dt).as_triangulation().validate();
        prop_assert!(
            validation.is_ok(),
            "{}D: {} failed Levels 1–3 validation: {:?}",
            $dim,
            $context,
            validation.err()
        );
    }};
}

/// Build the four corners of an axis-aligned rectangle.
///
/// Rectangle corners are exactly cocircular, so randomized insertion orders
/// exercise the `OnSuspicion` validation cadence on an adversarial boundary
/// between valid Delaunay triangulations.
fn rectangle_corners_2d(origin: [i32; 2], side_lengths: [i32; 2]) -> Vec<Point<2>> {
    let x0 = f64::from(origin[0]);
    let y0 = f64::from(origin[1]);
    let x1 = x0 + f64::from(side_lengths[0]);
    let y1 = y0 + f64::from(side_lengths[1]);

    vec![
        Point::try_new([x0, y0]).expect("finite point coordinates"),
        Point::try_new([x1, y0]).expect("finite point coordinates"),
        Point::try_new([x0, y1]).expect("finite point coordinates"),
        Point::try_new([x1, y1]).expect("finite point coordinates"),
    ]
}

/// Build the eight corners of an axis-aligned cuboid.
///
/// Cuboid corners are exactly cospherical. This keeps the property focused on
/// topology and Delaunay validation under degenerate but finite inputs.
fn cuboid_corners_3d(origin: [i32; 3], side_lengths: [i32; 3]) -> Vec<Point<3>> {
    let x0 = f64::from(origin[0]);
    let y0 = f64::from(origin[1]);
    let z0 = f64::from(origin[2]);
    let x1 = x0 + f64::from(side_lengths[0]);
    let y1 = y0 + f64::from(side_lengths[1]);
    let z1 = z0 + f64::from(side_lengths[2]);

    vec![
        Point::try_new([x0, y0, z0]).expect("finite point coordinates"),
        Point::try_new([x1, y0, z0]).expect("finite point coordinates"),
        Point::try_new([x0, y1, z0]).expect("finite point coordinates"),
        Point::try_new([x0, y0, z1]).expect("finite point coordinates"),
        Point::try_new([x1, y1, z0]).expect("finite point coordinates"),
        Point::try_new([x1, y0, z1]).expect("finite point coordinates"),
        Point::try_new([x0, y1, z1]).expect("finite point coordinates"),
        Point::try_new([x1, y1, z1]).expect("finite point coordinates"),
    ]
}

/// Shuffle points with a deterministic seed supplied by proptest.
fn shuffle_points<const D: usize>(mut points: Vec<Point<D>>, seed: u64) -> Vec<Point<D>> {
    let mut rng = StdRng::seed_from_u64(seed);
    points.shuffle(&mut rng);
    points
}

/// Insert an adversarial point sequence under `OnSuspicion` and assert that
/// validation succeeds after each attempted insertion and at the end of the
/// sequence.
fn assert_on_suspicion_sequence_valid<const D: usize>(
    points: &[Point<D>],
) -> Result<(), TestCaseError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let mut dt: DelaunayIncrementalBuilder<AdaptiveKernel<f64>, (), (), D> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);
    dt.try_set_validation_policy(ValidationPolicy::OnSuspicion)
        .unwrap();

    for (idx, point) in points.iter().copied().enumerate() {
        let result = dt.insert_best_effort_with_statistics(vertex!(point.into()).unwrap());
        prop_assert!(
            matches!(&result, Ok((InsertionOutcome::Inserted { .. }, _))),
            "{D}D corner {idx} {point:?}: {result:?}"
        );
        prop_assert_eq!(dt.number_of_vertices(), idx + 1);

        if dt.number_of_simplices() > 0 {
            let structure_validation = dt.validate_structure();
            prop_assert!(
                structure_validation.is_ok(),
                "{D}D OnSuspicion structure validation failed after cospherical attempt {idx}: result={result:?}, validation={:?}",
                structure_validation.err()
            );

            let topology_validation = dt
                .owner_topology_report()
                .expect("a nonempty simplex set has a published owner");
            prop_assert!(
                topology_validation.is_ok(),
                "{D}D OnSuspicion topology validation failed after cospherical attempt {idx}: result={result:?}, validation={:?}",
                topology_validation.err()
            );
        }
    }

    prop_assert!(
        dt.number_of_simplices() > 0,
        "{D}D OnSuspicion cospherical sequence did not create any simplices"
    );

    let owner = dt.finish().map_err(|failure| TestCaseError::fail(format!(
        "{D}D OnSuspicion final Levels 1-5 validation failed after cospherical sequence: {failure:?}"
    )))?;
    prop_assert_eq!(owner.number_of_vertices(), points.len());
    for point in points {
        prop_assert!(
            owner
                .vertices()
                .any(|(_, vertex)| vertex.point().coords().map(f64::to_bits)
                    == point.coords().map(f64::to_bits)),
            "missing {D}D corner {point:?}"
        );
    }

    Ok(())
}

/// Build a fixed non-degenerate unit simplex for non-finite insertion tests.
fn unit_simplex_vertices<const D: usize>() -> Vec<Vertex<(), D>> {
    let mut points = Vec::with_capacity(D + 1);
    points.push(Point::try_new([0.0; D]).expect("finite point coordinates"));

    for axis in 0..D {
        let mut coords = [0.0; D];
        coords[axis] = 1.0;
        points.push(Point::try_new(coords).expect("finite point coordinates"));
    }

    vertices_from_points(&points)
}

/// Build coordinate input with one non-finite coordinate and finite filler elsewhere.
fn non_finite_coords<const D: usize>(axis: usize, value: f64) -> [f64; D] {
    let mut coords = [0.25; D];
    for (idx, coord) in coords.iter_mut().enumerate() {
        if idx % 2 == 1 {
            *coord = -0.25;
        }
    }
    coords[axis] = value;
    coords
}

const fn invalid_coordinate_value(value: f64) -> InvalidCoordinateValue {
    if value.is_nan() {
        InvalidCoordinateValue::Nan
    } else if value.is_sign_positive() {
        InvalidCoordinateValue::PositiveInfinity
    } else {
        InvalidCoordinateValue::NegativeInfinity
    }
}

/// Assert non-finite public coordinates are rejected before insertion can mutate topology.
fn assert_non_finite_point_rejected_and_preserves_validity<const D: usize>(
    initial_vertices: &[Vertex<(), D>],
    coords: [f64; D],
    axis: usize,
    value: f64,
) -> Result<(), TestCaseError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    prop_assert_eq!(
        Point::<D>::try_new(coords),
        Err(CoordinateValidationError::InvalidCoordinate {
            coordinate_index: axis,
            coordinate_value: invalid_coordinate_value(value),
            dimension: D,
        })
    );

    let empty: DelaunayIncrementalBuilder<AdaptiveKernel<f64>, (), (), D> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    prop_assert_eq!(empty.number_of_vertices(), 0);
    prop_assert_eq!(empty.number_of_simplices(), 0);
    prop_assert!(empty.finish().is_ok());

    let dt = DelaunayTriangulation::builder(initial_vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .build()
        .map_err(|err| {
            TestCaseError::fail(format!(
                "{D}D finite initial simplex construction failed: {err:?}"
            ))
        })?;
    let vertex_count = dt.number_of_vertices();
    let simplex_count = dt.number_of_simplices();

    prop_assert_eq!(dt.number_of_vertices(), vertex_count);
    prop_assert_eq!(dt.number_of_simplices(), simplex_count);

    let validation = dt.validate();
    prop_assert!(
        validation.is_ok(),
        "{D}D triangulation became invalid after rejected non-finite insertion: {:?}",
        validation.err()
    );

    Ok(())
}

/// Performs a clean 3D incremental run and fails with the exact insertion
/// context if production needs a retry, skips an input, or returns an error.
///
/// This makes the contract explicit in the test: admitted inputs require "clean" runs where insertion
/// succeeded on the first attempt for every vertex and did not skip any input.
fn insert_vertices_3d_no_retry_or_skip(
    dt: &mut DelaunayIncrementalBuilder<AdaptiveKernel<f64>, (), (), 3>,
    vertices: &[Vertex<(), 3>],
) -> Result<(), TestCaseError> {
    for (idx, v) in vertices.iter().enumerate() {
        let (outcome, stats) = dt.insert_best_effort_with_statistics(*v).map_err(|error| {
            TestCaseError::fail(format!(
                "3D insertion-order run failed at input {idx} ({:?}): {error:?}",
                v.point(),
            ))
        })?;

        if stats.attempts != 1 {
            return Err(TestCaseError::fail(format!(
                "3D insertion-order run required {} attempts at input {idx} ({:?}): {stats:?}",
                stats.attempts,
                v.point(),
            )));
        }

        if let InsertionOutcome::Skipped { error } = outcome {
            return Err(TestCaseError::fail(format!(
                "3D insertion-order run skipped input {idx} ({:?}): {error:?}; stats={stats:?}",
                v.point(),
            )));
        }
    }
    Ok(())
}

#[test]
fn regression_insertion_order_3d_case_001() {
    let points = vec![
        Point::try_new([
            -44.945_005_120_296_535,
            99.756_651_886_055_48,
            -42.335_053_700_056_505,
        ])
        .expect("finite point coordinates"),
        Point::try_new([
            73.700_964_567_587_9,
            -63.612_148_894_577_96,
            74.105_780_529_266_97,
        ])
        .expect("finite point coordinates"),
        Point::try_new([
            17.617_609_442_986_858,
            82.105_819_037_825_37,
            96.704_584_226_450_41,
        ])
        .expect("finite point coordinates"),
        Point::try_new([
            -84.890_821_270_170_35,
            -81.870_190_740_455_77,
            -15.370_417_803_763_095,
        ])
        .expect("finite point coordinates"),
        Point::try_new([
            91.801_310_819_317_69,
            -59.048_589_230_347_44,
            32.595_036_426_462_01,
        ])
        .expect("finite point coordinates"),
        Point::try_new([
            71.577_209_178_042_41,
            67.758_811_346_527_74,
            -13.549_441_576_893_503,
        ])
        .expect("finite point coordinates"),
        Point::try_new([
            13.014_109_789_682_385,
            -44.307_776_868_547_734,
            12.429_638_278_179_98,
        ])
        .expect("finite point coordinates"),
        Point::try_new([
            56.289_801_257_128_175,
            8.701_429_811_815_13,
            -74.980_558_102_554_71,
        ])
        .expect("finite point coordinates"),
        Point::try_new([
            -94.434_209_076_643_74,
            -18.606_000_110_184_25,
            4.127_801_687_310_058,
        ])
        .expect("finite point coordinates"),
    ];
    let vertices = vertices_from_points(&points);
    let mut dt: DelaunayIncrementalBuilder<_, (), (), 3> =
        DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);

    for (idx, v) in vertices.iter().enumerate() {
        let result = dt.insert_best_effort_with_statistics(*v);
        match result {
            Ok((InsertionOutcome::Inserted { .. }, _stats)) => {}
            Ok((InsertionOutcome::Skipped { error }, _stats)) => {
                panic!("insertion skipped at index {idx}: {error}");
            }
            Err(err) => {
                panic!("insertion error at index {idx}: {err}");
            }
        }
    }
    let owner = dt
        .finish()
        .expect("regression sequence must publish a Delaunay owner");
    assert_eq!(owner.number_of_vertices(), vertices.len());
    owner
        .validate()
        .expect("regression sequence must satisfy all five levels");
}

// =============================================================================
// INCREMENTAL INSERTION VALIDITY TESTS
// =============================================================================

/// A hint simplex can span at most the bounds of its containing point set.
fn duplicate_tolerance_bound<const D: usize>(lo: &[f64; D], hi: &[f64; D]) -> f64 {
    let span = lo
        .iter()
        .zip(hi)
        .fold(0.0_f64, |length, (a, b)| length.hypot(b - a));
    let scale = lo.iter().chain(hi).fold(0.0_f64, |m, x| m.max(x.abs()));
    (1e-10 * span).max(16.0 * f64::EPSILON * scale)
}

/// Bound the duplicate policy independently of the private cached location hint.
/// With no hint, the relative term is a fraction of the nearest distance and
/// cannot admit a nonzero distance. A live hint can also use its simplex span.
fn duplicate_distance_bounds<const D: usize>(
    dt: &DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>,
    candidate: &[f64; D],
) -> (f64, f64, f64) {
    let nearest = dt
        .vertices()
        .map(|(_, vertex)| {
            candidate
                .iter()
                .zip(vertex.point().coords())
                .fold(0.0_f64, |length, (a, b)| length.hypot(a - b))
        })
        .reduce(f64::min)
        .expect("nonempty fixture");
    let magnitude = candidate.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let floor = 16.0 * f64::EPSILON * magnitude;
    // Building just the initial simplex leaves no bulk insertion hint.
    if nearest <= floor || dt.number_of_vertices() == D + 1 {
        return (nearest, floor, floor);
    }
    let mut upper = floor;
    for (_, simplex) in dt.simplices() {
        let mut lo = *candidate;
        let mut hi = *candidate;
        for &key in simplex.vertices() {
            let coords = dt.vertex(key).unwrap().point().coords();
            for i in 0..D {
                lo[i] = lo[i].min(coords[i]);
                hi[i] = hi[i].max(coords[i]);
            }
        }
        upper = upper.max(duplicate_tolerance_bound(&lo, &hi));
    }
    (nearest, floor, upper)
}

fn check_incremental_insertion<const D: usize>(
    initial_vertices: &[Vertex<(), D>],
    additional_vertex: Vertex<(), D>,
) -> Result<(), TestCaseError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let add_coords = *additional_vertex.point().coords();
    let mut dt = DelaunayTriangulation::builder(initial_vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .build()
        .map_err(|error| TestCaseError::fail(format!(
            "{D}D incremental-insertion fixture construction failed after input admission: {error:?}"
        )))?;
    prop_assert_levels_1_to_3_valid!(D, &dt, "initial triangulation");

    let (nearest, floor, upper) = duplicate_distance_bounds(&dt, &add_coords);
    let vertex_count_before = dt.number_of_vertices();
    let simplex_count_before = dt.number_of_simplices();
    let rollback_state_before = rollback_state(&dt).map_err(|error| {
        TestCaseError::fail(format!(
            "{D}D failed-insertion rollback snapshot could not be encoded: {error:?}"
        ))
    })?;
    let expected_uuid = additional_vertex.uuid();
    let result = dt.insert_vertex(additional_vertex);

    prop_assert_levels_1_to_3_valid!(D, &dt, "after insertion attempt");
    if result.is_err() {
        prop_assert_eq!(
            dt.number_of_vertices(),
            vertex_count_before,
            "{}D failed insertion must preserve the vertex count: {:?}",
            D,
            result
        );
        prop_assert_eq!(
            dt.number_of_simplices(),
            simplex_count_before,
            "{}D failed insertion must preserve the simplex count: {:?}",
            D,
            result
        );
        let rollback_state_after = rollback_state(&dt).map_err(|error| {
            TestCaseError::fail(format!(
                "{D}D failed-insertion rollback result could not be encoded: {error:?}"
            ))
        })?;
        prop_assert_eq!(
            rollback_state_after,
            rollback_state_before,
            "{}D failed insertion must restore the exact TDS and topology generation: {:?}",
            D,
            result
        );
    }
    match result {
        Err(InsertionError::DuplicateCoordinates { .. }) => {
            prop_assert!(
                nearest <= upper,
                "{D}D rejected distinct point {add_coords:?}, distance {nearest} exceeds {upper}"
            );
        }
        Err(error) => {
            return Err(TestCaseError::fail(format!(
                "{D}D admitted insertion {add_coords:?} failed: {error:?}"
            )));
        }
        Ok(key) => {
            prop_assert!(
                nearest > floor,
                "{D}D accepted duplicate {add_coords:?} within {floor}"
            );
            prop_assert_eq!(dt.number_of_vertices(), vertex_count_before + 1);
            prop_assert_eq!(dt.vertex(key).map(Vertex::uuid), Some(expected_uuid));
        }
    }
    dt.validate().map_err(|error| {
        TestCaseError::fail(format!(
            "{D}D validation after inserting {add_coords:?}: {error:?}"
        ))
    })?;
    Ok(())
}

#[test]
fn incremental_insertion_rejects_near_duplicate_without_mutation() {
    let initial = [
        vertex![32.0, 32.0].unwrap(),
        vertex![64.0, 32.0].unwrap(),
        vertex![32.0, 64.0].unwrap(),
    ];
    let near = 32.0 + 2.0_f64.powi(-45);
    check_incremental_insertion(&initial, vertex![near, near].unwrap()).unwrap();
}

macro_rules! gen_incremental_insertion_validity {
    ($dim:literal, $min:literal, $max:literal $(, cases = $cases:literal)? $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(
                    #![proptest_config(with_default_cases($cases))]
                )?
                $(#[$attr])*
                #[test]
                fn [<prop_incremental_insertion_maintains_validity_ $dim d>](
                    initial_points in prop::collection::vec(finite_point::<$dim>(finite_coordinate()), $min..=$max),
                    additional_point in finite_point::<$dim>(finite_coordinate()),
                ) {
                    let _tracing = test_tracing("warn");
                    // Dedup exact duplicates to avoid pathological degeneracies during shrinking.
                    let initial_vertices =
                        dedup_vertices_by_coords::<$dim>(
                            vertices_from_points(&initial_points),
                        );

                    // Require at least D+1 distinct vertices for valid simplices.
                    prop_assume!(initial_vertices.len() > $dim);

                    // Reject pathological shrink targets with too many points on a coordinate hyperplane (x_i == 0).
                    // This is redundant with `finite_coordinate()` today (|x| > 1e-6), but kept as a guardrail if the
                    // generator changes.
                    prop_assume!(has_no_coordinate_hyperplane_degeneracy(&initial_vertices));

                    let additional_vertex =
                        vertex!(additional_point.into())
                            .unwrap();

                    check_incremental_insertion(&initial_vertices, additional_vertex)?;
                }
            }
        }
    };
}

gen_incremental_insertion_validity!(2, 3, 5);
repo_proptest! {
    #[test]
    fn prop_incremental_insertion_maintains_validity_3d(
        initial_points in prop::collection::vec(finite_point::<3>(finite_coordinate()), 4..=6),
        additional_point in finite_point::<3>(finite_coordinate()),
    ) {
        let _tracing = test_tracing("warn");
        // Dedup exact duplicates to avoid pathological degeneracies during shrinking.
        let initial_vertices =
            dedup_vertices_by_coords::<3>(
                vertices_from_points(&initial_points),
            );

        // Require at least D+1 distinct vertices for valid simplices.
        prop_assume!(initial_vertices.len() > 3);

        // Reject pathological shrink targets with too many points on a coordinate hyperplane (x_i == 0).
        prop_assume!(has_no_coordinate_hyperplane_degeneracy(&initial_vertices));

        // Scope to general-position inputs for 3D incremental insertion.
        prop_assume!(has_no_nearly_coplanar_tetrahedra_3d(&initial_vertices));
        let initial_has_no_cospherical_tuples =
            has_no_cospherical_5_tuples_3d(&initial_vertices)?;
        prop_assume!(initial_has_no_cospherical_tuples);

        let additional_vertex =
            vertex!(additional_point.into()).unwrap();

        // Avoid duplicate insertion cases here; duplicate-handling is tested in dedicated suites.
        let add_coords = coordinate_bits(additional_vertex.point());
        let is_dup = initial_vertices.iter().any(|vertex| coordinate_bits(vertex.point()) == add_coords);
        prop_assume!(!is_dup);

        // Ensure the combined set (including the new vertex) remains in general position.
        let mut all_vertices = initial_vertices.clone();
        all_vertices.push(additional_vertex);
        prop_assume!(has_no_coordinate_hyperplane_degeneracy(&all_vertices));
        prop_assume!(has_no_nearly_coplanar_tetrahedra_3d(&all_vertices));
        let combined_has_no_cospherical_tuples = has_no_cospherical_5_tuples_3d(&all_vertices)?;
        prop_assume!(combined_has_no_cospherical_tuples);

        let mut dt = DelaunayTriangulation::builder(&initial_vertices)
            .topology_guarantee(TopologyGuarantee::PLManifold)
            .build()
            .map_err(|error| TestCaseError::fail(format!(
                "3D incremental-insertion fixture construction failed after general-position admission: {error:?}"
            )))?;
        prop_assert_levels_1_to_3_valid!(3, &dt, "initial triangulation");

        let (outcome, stats) = dt
            .insert_best_effort_with_statistics(additional_vertex)
            .map_err(|error| TestCaseError::fail(format!(
                "3D incremental insertion failed after general-position admission: {error:?}"
            )))?;
        match outcome {
            InsertionOutcome::Inserted { .. } => {}
            InsertionOutcome::Skipped { error } => {
                return Err(TestCaseError::fail(format!(
                    "3D incremental insertion skipped an admitted input: {error:?}; stats={stats:?}"
                )));
            }
        }
        prop_assert_eq!(
            stats.attempts,
            1,
            "3D incremental insertion required perturbation retry after general-position admission: {:?}",
            stats
        );
        prop_assert_levels_1_to_3_valid!(3, &dt, "after insertion");
    }
}
gen_incremental_insertion_validity!(4, 5, 7);
gen_incremental_insertion_validity!(5, 6, 8, cases = 12);

repo_proptest! {
    #![proptest_config(with_default_cases(64))]

    #[test]
    fn prop_on_suspicion_validates_cocircular_2d_sequences(
        origin in prop::array::uniform2(-16i32..=16),
        side_lengths in prop::array::uniform2(1i32..=16),
        seed in any::<u64>(),
    ) {
        let _tracing = test_tracing("warn");
        let points = shuffle_points(rectangle_corners_2d(origin, side_lengths), seed);

        assert_on_suspicion_sequence_valid(&points)?;
    }

    #[test]
    fn prop_on_suspicion_validates_cospherical_3d_sequences(
        origin in prop::array::uniform3(-8i32..=8),
        side_lengths in prop::array::uniform3(1i32..=8),
        seed in any::<u64>(),
    ) {
        let _tracing = test_tracing("warn");
        let mut points = cuboid_corners_3d(origin, side_lengths);
        let tail = points.split_off(4);
        points.extend(shuffle_points(tail, seed));

        assert_on_suspicion_sequence_valid(&points)?;
    }
}

macro_rules! gen_non_finite_insert_rejection_tests {
    ($($dim:literal),+ $(,)?) => {
        pastey::paste! {
            repo_proptest! {
                $(
                    #[test]
                    fn [<prop_non_finite_point_rejected_before_insert_preserves_topology_ $dim d>](
                        value in non_finite_coordinate(),
                        axis in 0usize..$dim,
                    ) {
                        let _tracing = test_tracing("warn");
                        let vertices = unit_simplex_vertices::<$dim>();
                        let coords = non_finite_coords::<$dim>(axis, value);

                        assert_non_finite_point_rejected_and_preserves_validity(
                            &vertices,
                            coords,
                            axis,
                            value,
                        )?;
                    }
                )+
            }
        }
    };
}

gen_non_finite_insert_rejection_tests!(2, 3, 4, 5);

// =============================================================================
// DUPLICATE COORDINATE REJECTION TESTS
// =============================================================================

fn check_duplicate_rejection<const D: usize>(
    dt: &mut DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>,
    duplicate: Vertex<(), D>,
) -> Result<(), TestCaseError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let incidences = |owner: &DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>| {
        owner
            .vertices()
            .map(|(key, v)| {
                (
                    key,
                    v.uuid(),
                    owner
                        .as_triangulation()
                        .adjacent_simplices(key)
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    };
    let state = rollback_state(dt).unwrap();
    let keys = incidences(dt);
    let result = dt.insert_vertex(duplicate);
    let Err(InsertionError::DuplicateCoordinates { coordinates }) = result else {
        return Err(TestCaseError::fail(format!(
            "{D}D expected duplicate coordinates for {duplicate:?}, got {result:?}"
        )));
    };
    prop_assert_eq!(
        coordinates,
        CoordinateValues::from(*duplicate.point().coords())
    );
    prop_assert_eq!(rollback_state(dt).unwrap(), state);
    prop_assert_eq!(incidences(dt), keys);
    dt.validate().map_err(|error| {
        TestCaseError::fail(format!("duplicate rejection invalidated owner: {error:?}"))
    })?;
    Ok(())
}

macro_rules! gen_duplicate_coords_test {
    ($dim:literal, $min:literal, $max:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                /// Tests that duplicate coordinates are rejected during insertion.
                ///
                /// **Status**: Active in the default suite in 2D/3D/4D; 5D remains
                /// gated by `slow-tests`.
                $(#[$attr])*
                #[test]
                fn [<prop_duplicate_coordinates_rejected_ $dim d>](
                    vertices in prop::collection::vec(
                        finite_point::<$dim>(finite_coordinate()),
                        $min..=$max
                    ).prop_map(|v| vertices_from_points(&v))
                ) {
                    // Exact duplicates can leave fewer than D+1 vertices, outside the
                    // construction domain exercised by this property.
                    prop_assume!(unique_vertex_count(&vertices) > $dim);

                    let options = ConstructionOptions::default()
                        .with_dedup_policy(DedupPolicy::Exact);
                    let mut dt = DelaunayTriangulation::builder(&vertices)
                        .construction_options(options)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D duplicate-coordinate fixture construction failed: {error:?}",
                            $dim,
                        )))?;
                    dt.try_set_validation_policy(ValidationPolicy::ExplicitOnly)
                        .expect("explicit-only validation policy should be compatible");
                    // Select a vertex that is actually present in the triangulation.
                    // `DelaunayTriangulation::builder(...).construction_options(...).build()` may skip some input vertices (e.g., due to degeneracy),
                    // so we must use stored vertices to test duplicate rejection.
                    let (_, existing_vertex) = dt.vertices().next()
                        .expect("builder construction returned Ok but has no vertices");
                    let p = *existing_vertex.point();
                    let dup = vertices_from_points(&[p])[0];
                    check_duplicate_rejection(&mut dt,dup)?;
                }
            }
        }
    };
}

gen_duplicate_coords_test!(2, 3, 10);
gen_duplicate_coords_test!(3, 4, 12);
gen_duplicate_coords_test!(4, 5, 14);
gen_duplicate_coords_test!(5, 6, 16, #[cfg(feature = "slow-tests")]);

#[test]
fn invalid_circumsphere_limit_cannot_silently_change_the_workload() {
    const KEY: &str = "DELAUNAY_EMPTY_CIRCUMSPHERE_MAX_VERTICES_4D";
    for raw in ["not-a-count", "5", "0"] {
        let output = Command::new(env::current_exe().unwrap())
            .args(["--exact", "prop_empty_circumsphere_4d", "--nocapture"])
            .env(KEY, raw)
            .env("PROPTEST_CASES", "1")
            .output()
            .unwrap();
        assert!(
            !output.status.success() && String::from_utf8_lossy(&output.stderr).contains(KEY),
            "invalid cap {raw:?} should name {KEY}: {output:?}"
        );
    }
}

/// Allow runtime tuning for the empty-circumsphere property in higher dimensions.
///
/// These tests are expensive in 4D/5D; you can clamp the max vertex count (in addition to
/// `PROPTEST_CASES`) via:
/// - `DELAUNAY_EMPTY_CIRCUMSPHERE_MAX_VERTICES_4D`
/// - `DELAUNAY_EMPTY_CIRCUMSPHERE_MAX_VERTICES_5D`
fn empty_circumsphere_max_vertices(dim: usize, min_vertices: usize, default_max: usize) -> usize {
    let env_key = match dim {
        4 => "DELAUNAY_EMPTY_CIRCUMSPHERE_MAX_VERTICES_4D",
        5 => "DELAUNAY_EMPTY_CIRCUMSPHERE_MAX_VERTICES_5D",
        _ => return default_max,
    };

    let Some(value) = env::var_os(env_key) else {
        return default_max;
    };
    value
        .to_str()
        .and_then(|text| text.parse::<usize>().ok())
        .filter(|&count| count >= min_vertices)
        .unwrap_or_else(|| {
            panic!("{env_key} must be an integer of at least {min_vertices}, got {value:?}")
        })
        .min(default_max)
}

macro_rules! empty_circumsphere_vertices {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal) => {
        pastey::paste! {{
            let max_vertices = empty_circumsphere_max_vertices($dim, $min_vertices, $max_vertices);
            prop::collection::vec(finite_point::<$dim>(finite_coordinate()), $min_vertices..=max_vertices)
                .prop_map(|pts| {
                    dedup_vertices_by_coords::<$dim>(
                        vertices_from_points(&pts),
                    )
                })
        }}
    };
}

// =============================================================================
// DELAUNAY EMPTY CIRCUMSPHERE PROPERTY
// =============================================================================

/// The unit simplex has sphere power F(x) = Σ(xᵢ² − xᵢ). For p = (1/8, …),
/// F(p) = −7D/64 and every barycentric coordinate λᵢ(p) is positive for D < 8.
/// Replacing vertex i by p gives sphere power F(x) − F(p) λᵢ(x) / λᵢ(p).
/// This vanishes on the new cell and is strictly positive at its only other
/// site, the omitted vertex. Thus all D+1 replacements are required, and the
/// original simplex is forbidden, independently of the production validator.
#[test]
fn every_cell_matches_the_analytic_empty_sphere_subdivision() {
    fn check<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        let mut vertices = unit_simplex_vertices::<D>();
        let basis: Vec<_> = vertices.iter().map(|v| *v.point()).collect();
        let site = vertex!([0.125; D]).unwrap();
        let interior = *site.point();
        assert_eq!(insphere(&basis, interior).unwrap(), InSphere::INSIDE);
        vertices.push(site);
        let dt = DelaunayTriangulation::builder(&vertices).build().unwrap();
        assert_eq!(dt.number_of_vertices(), D + 2);
        assert_eq!(dt.number_of_simplices(), D + 1);

        // Replacing row i scales the homogeneous determinant (−1)^D by λᵢ(p).
        let orientation = if D.is_multiple_of(2) {
            Orientation::POSITIVE
        } else {
            Orientation::NEGATIVE
        };
        for (i, &omitted) in basis.iter().enumerate() {
            let mut cell = basis.clone();
            cell[i] = interior;
            assert_eq!(simplex_orientation(&cell).unwrap(), orientation);
            assert_eq!(insphere(&cell, omitted).unwrap(), InSphere::OUTSIDE);
            assert!(
                dt.simplices().any(|(_, simplex)| {
                    cell.iter().all(|point| {
                        simplex
                            .vertices()
                            .iter()
                            .any(|&key| dt.vertex(key).unwrap().point() == point)
                    })
                }),
                "{D}D cell opposite site {i} missing"
            );
        }
        dt.validate().unwrap();
    }
    check::<2>();
    check::<3>();
    check::<4>();
    check::<5>();
    check::<6>();
}

macro_rules! test_empty_circumsphere {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
repo_proptest! {
                /// Property: For every simplex, no other vertex lies strictly inside
                /// the circumsphere defined by that simplex (Delaunay condition).
                $(#[$attr])*
                #[test]
                fn [<prop_empty_circumsphere_ $dim d>](
                    vertices in empty_circumsphere_vertices!($dim, $min_vertices, $max_vertices)
                ) {
                    let _tracing = test_tracing("warn");
                    // Build Delaunay triangulation with PL-manifold guarantee, triangulating all vertices together.
                    // This ensures the entire triangulation (including initial simplex) satisfies Delaunay property

                    // Require at least D+1 distinct vertices to form valid D-simplices
                    prop_assume!(vertices.len() > $dim);

                    // General position filter: reject pathological shrink targets with too many points lying exactly on a
                    // coordinate hyperplane (x_i == 0.0).
                    prop_assume!(has_no_coordinate_hyperplane_degeneracy(&vertices));

                    // Use the builder topology guarantee to triangulate ALL vertices together.
                    let dt = DelaunayTriangulation::builder(&vertices)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D empty-circumsphere construction failed: {error:?}",
                            $dim,
                        )))?;

                    // Verify the triangulation satisfies the Delaunay property (Level 5).
                    // The validator uses the fast local flip certificate when conclusive and
                    // falls back to the exact global empty-circumsphere check for degenerate
                    // Euclidean inputs that can have multiple valid local normal forms.
                    let delaunay_result = dt.is_valid_delaunay();
                    prop_assert!(
                        delaunay_result.is_ok(),
                        "{}D triangulation should satisfy Delaunay property: {:?}",
                        $dim,
                        delaunay_result.err()
                    );
                }
            }
        }
    };
}

// 2D–5D coverage (keep ranges small to bound runtime)
test_empty_circumsphere!(2, 6, 10);
test_empty_circumsphere!(3, 6, 10);
test_empty_circumsphere!(4, 6, 12);
test_empty_circumsphere!(5, 7, 12, #[cfg(feature = "slow-tests")]);

// =============================================================================
// FAST HIGH-DIMENSIONAL CI SMOKE TESTS
// =============================================================================

macro_rules! gen_high_dim_delaunay_smoke {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal) => {
        pastey::paste! {
            #[test]
            #[expect(
                clippy::too_many_lines,
                reason = "Smoke test intentionally covers construction, duplicate handling, and validation telemetry together"
            )]
            fn [<prop_high_dim_delaunay_active_smoke_ $dim d>]() {
                #[derive(Debug, Default)]
                struct SmokeStats {
                    generated: usize,
                    accepted: usize,
                    rejected_too_few_unique: usize,
                    rejected_coordinate_hyperplane: usize,
                    construction_failures: usize,
                    duplicate_cloud_failures: usize,
                }

                let _tracing = test_tracing("warn");

                let config = Config {
                    max_shrink_iters: 16,
                    ..with_default_cases(6)
                };
                let target_cases = config.cases;
                let mut runner = TestRunner::new(config);
                let strategy = prop::collection::vec(
                    finite_point::<$dim>(finite_coordinate()),
                    $min_vertices..=$max_vertices,
                )
                .prop_map(|pts| {
                    dedup_vertices_by_coords::<$dim>(
                        vertices_from_points(&pts),
                    )
                });
                let stats = RefCell::new(SmokeStats::default());

                let run_result = runner.run(&strategy, |vertices| {
                    let mut stats = stats.borrow_mut();
                    stats.generated += 1;

                    if vertices.len() <= $dim {
                        stats.rejected_too_few_unique += 1;
                        return Err(TestCaseError::reject(format!(
                            "{}D: fewer than {} unique vertices after deduplication",
                            $dim,
                            $dim + 1
                        )));
                    }

                    if !has_no_coordinate_hyperplane_degeneracy(&vertices) {
                        stats.rejected_coordinate_hyperplane += 1;
                        return Err(TestCaseError::reject(format!(
                            "{}D: coordinate-hyperplane degeneracy present",
                            $dim
                        )));
                    }

                    let mut dt = match DelaunayTriangulation::builder(&vertices).topology_guarantee(TopologyGuarantee::PLManifold).build() {
                        Ok(dt) => dt,
                        Err(err) => {
                            stats.construction_failures += 1;
                            return Err(TestCaseError::fail(format!(
                                "{}D: construction failed in active smoke test after input admission: {err:?}",
                                $dim
                            )));
                        }
                    };
                    prop_assert_levels_1_to_3_valid!($dim, &dt, "active smoke construction");

                    let delaunay_result = dt.verify_via_flip_predicates();
                    prop_assert!(
                        delaunay_result.is_ok(),
                        "{}D active smoke triangulation should satisfy Level 5 Delaunay validation: {:?}",
                        $dim,
                        delaunay_result.err()
                    );

                    let (_, existing_vertex) = dt
                        .vertices()
                        .next()
                        .expect("successfully constructed triangulation should contain vertices");
                    let duplicate = vertices_from_points(&[*existing_vertex.point()])[0];
                    check_duplicate_rejection(&mut dt,duplicate)?;

                    let mut cloud_points: Vec<Point<$dim>> =
                        vertices.iter().map(|v| *v.point()).collect();
                    if cloud_points.len() >= 2 {
                        cloud_points.push(cloud_points[0]);
                        let mut jittered = *cloud_points[1].coords();
                        for coord in &mut jittered {
                            *coord += 1e-7;
                        }
                        cloud_points.push(Point::try_new(jittered).expect("finite point coordinates"));
                    }

                    let cloud_vertices =
                        vertices_from_points(&cloud_points);
                    let cloud_dt = match DelaunayTriangulation::builder(&cloud_vertices)
                        .construction_options(duplicate_cloud_options())
                        .build()
                    {
                        Ok(dt) => dt,
                        Err(err) => {
                            stats.duplicate_cloud_failures += 1;
                            return Err(TestCaseError::fail(format!(
                                "{}D: duplicate-cloud construction failed in active smoke test after source admission: {err:?}",
                                $dim
                            )));
                        }
                    };
                    prop_assert_levels_1_to_3_valid!(
                        $dim,
                        &cloud_dt,
                        "active smoke duplicate-cloud construction"
                    );
                    let cloud_delaunay = cloud_dt.is_valid_delaunay();
                    prop_assert!(
                        cloud_delaunay.is_ok(),
                        "{}D active smoke duplicate cloud should be globally Delaunay: {:?}",
                        $dim,
                        cloud_delaunay.err()
                    );

                    stats.accepted += 1;
                    Ok(())
                });

                let stats = stats.into_inner();
                report_cases(
                    concat!("prop_high_dim_delaunay_active_smoke_", stringify!($dim), "d"),
                    target_cases,
                    stats.generated,
                    stats.accepted,
                    &stats,
                    run_result,
                );
                let expected_accepted = usize::try_from(target_cases)
                    .expect("configured proptest case count should fit usize");
                assert_eq!(
                    stats.accepted,
                    expected_accepted,
                    "prop_high_dim_delaunay_active_smoke_{}d should accept every configured case after input admission",
                    $dim
                );
            }
        }
    };
}

gen_high_dim_delaunay_smoke!(4, 6, 8);
gen_high_dim_delaunay_smoke!(5, 7, 9);

// =============================================================================
// INSERTION-ORDER INVARIANCE (2D-5D)
// =============================================================================

/// General position makes the tetrahedralization unique. Comparing UUIDs
/// ignores allocation order and orientation but catches different incidence.
fn general_position_cells(
    dt: &DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 3>,
    input: &[Vertex<(), 3>],
) -> Result<Vec<Vec<Uuid>>, TestCaseError> {
    dt.validate().map_err(|e| {
        TestCaseError::fail(format!(
            "3D clean publication failed validation for {input:?}: {e:?}"
        ))
    })?;
    prop_assert_eq!(dt.number_of_vertices(), input.len());
    let sites = |v: &Vertex<(), 3>| (v.uuid(), v.point().coords().map(f64::to_bits));
    prop_assert_eq!(
        dt.vertices().map(|(_, v)| sites(v)).collect::<HashSet<_>>(),
        input.iter().map(sites).collect::<HashSet<_>>()
    );
    let mut cells = Vec::new();
    for (_, simplex) in dt.simplices() {
        let mut ids = Vec::new();
        for &key in simplex.vertices() {
            let v = dt.vertex(key).ok_or_else(|| {
                TestCaseError::fail(format!("3D tetrahedron refers to missing site {key:?}"))
            })?;
            ids.push(v.uuid());
        }
        prop_assert_eq!(ids.len(), 4);
        ids.sort_unstable();
        cells.push(ids);
    }
    prop_assert!(!cells.is_empty());
    cells.sort_unstable();
    Ok(cells)
}

fn check_input_orders<const D: usize>(
    a: &[Vertex<(), D>],
    b: &[Vertex<(), D>],
) -> Result<(), TestCaseError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    prop_assert!(!a.iter().map(Vertex::uuid).eq(b.iter().map(Vertex::uuid)));
    for input in [a, b] {
        let builder = || {
            DelaunayTriangulation::builder(input)
                .topology_guarantee(TopologyGuarantee::PLManifold)
                .construction_options(
                    ConstructionOptions::default()
                        .with_insertion_order(InsertionOrderStrategy::Input),
                )
        };
        let dt = builder()
            .build()
            .map_err(|error| TestCaseError::fail(format!("{D}D input order failed: {error:?}")))?;
        dt.validate()
            .map_err(|error| TestCaseError::fail(format!("{D}D input order invalid: {error:?}")))?;
        let retained: HashSet<_> = dt.vertices().map(|(_, vertex)| vertex.uuid()).collect();
        let missing: Vec<_> = input
            .iter()
            .filter(|vertex| !retained.contains(&vertex.uuid()))
            .collect();
        prop_assert_eq!(dt.number_of_vertices() + missing.len(), input.len());
        if missing.is_empty() {
            continue;
        }

        // Bit-distinct sites can be duplicates for a particular insertion hint.
        // Verify both the reported reason and a geometric bound independent
        // of the hint, which may no longer exist in the finished triangulation.
        let (reported, stats) = builder().build_with_statistics().map_err(|error| {
            TestCaseError::fail(format!("{D}D statistics build failed: {error:?}"))
        })?;
        prop_assert_eq!(
            reported
                .vertices()
                .map(|(_, v)| v.uuid())
                .collect::<HashSet<_>>(),
            retained
        );
        prop_assert_eq!(stats.skipped_degeneracy, 0);
        prop_assert_eq!(stats.skipped_duplicate, missing.len());
        let mut lo = *input[0].point().coords();
        let mut hi = lo;
        for v in input {
            for (axis, &x) in v.point().coords().iter().enumerate() {
                lo[axis] = lo[axis].min(x);
                hi[axis] = hi[axis].max(x);
            }
        }
        let bound = duplicate_tolerance_bound(&lo, &hi);
        for v in &missing {
            let (nearest, _, _) = duplicate_distance_bounds(&dt, v.point().coords());
            prop_assert!(
                nearest <= bound,
                "missing vertex {:?} is {nearest} from the nearest site, beyond {bound}",
                v.uuid()
            );
        }
        let mut sampled = HashSet::new();
        prop_assert_eq!(stats.skip_samples.len(), missing.len().min(8));
        for sample in &stats.skip_samples {
            prop_assert!(sampled.insert(sample.uuid));
            prop_assert!(missing.iter().any(|v| v.uuid() == sample.uuid
                && v.point().coords().as_slice() == sample.coords.as_slice()));
            prop_assert!(
                matches!(sample.error, InsertionError::DuplicateCoordinates { .. }),
                "unexpected skip: {:?}",
                sample.error
            );
        }
    }
    Ok(())
}

#[test]
fn input_orders_account_for_near_duplicates() {
    let a = [
        vertex!([1.0, 1.0]).unwrap(),
        vertex!([2.0, 1.0]).unwrap(),
        vertex!([1.0, 2.0]).unwrap(),
        vertex!([1.25, 1.25]).unwrap(),
        vertex!([1.25_f64.next_up(), 1.25]).unwrap(),
    ];
    let mut b = a;
    b.swap(3, 4);
    check_input_orders(&a, &b).unwrap();
}

#[test]
fn distinct_orders_after_bootstrap() {
    let mut a = unit_simplex_vertices::<2>();
    a.extend([vertex!([0.2, 0.3]).unwrap(), vertex!([0.4, 0.2]).unwrap()]);
    let mut b = a.clone();
    b.swap(3, 4);
    check_input_orders(&a, &b).unwrap();
}

macro_rules! gen_insertion_order_robustness_test {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal) => {
        pastey::paste! {
            repo_proptest! {
                /// Property: Delaunay triangulations remain valid across different insertion orders.
                ///
                /// Check both explicit input order and default builder order through
                /// Level 5. Cospherical inputs may have different valid simplex sets.
                /// The test uses filtering to reduce degeneracies:
                /// - Deduplicates exact coordinate matches
                /// - Rejects configurations with > D points on any axis
                #[test]
                fn [<prop_insertion_order_robustness_ $dim d>](
                    points in prop::collection::vec(
                        finite_point::<$dim>(finite_coordinate()),
                        $min_vertices..=$max_vertices
                    ).prop_map(|pts| {
                        dedup_vertices_by_coords::<$dim>(
                            vertices_from_points(&pts),
                        )
                    })
                ) {
                    // Require at least D+1 distinct vertices for valid simplices
                    prop_assume!(points.len() > $dim);

                    // General position filter: reject pathological shrink targets with too many points lying exactly on a
                    // coordinate hyperplane (x_i == 0.0).
                    prop_assume!(has_no_coordinate_hyperplane_degeneracy(&points));

                    // Build first triangulation with natural order
                    let dt_a = DelaunayTriangulation::builder(&points)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D natural-order construction failed: {error:?}",
                            $dim,
                        )))?;

                    let validation_a = dt_a.validate();
                    prop_assert!(
                        validation_a.is_ok(),
                        "{}D: Triangulation A failed cumulative validation: {:?}",
                        $dim,
                        validation_a.err()
                    );

                    // Build second triangulation with shuffled order
                    let mut rng = StdRng::seed_from_u64(0x00DE_C0DE);
                    let mut points_shuffled = points.clone();
                    points_shuffled.shuffle(&mut rng);
                    if points_shuffled.iter().map(Vertex::uuid).eq(points.iter().map(Vertex::uuid)) {
                        points_shuffled.rotate_left(1);
                    }
                    check_input_orders(&points, &points_shuffled)?;

                    let dt_b = DelaunayTriangulation::builder(&points_shuffled)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D shuffled-order construction failed: {error:?}",
                            $dim,
                        )))?;

                    let validation_b = dt_b.validate();
                    prop_assert!(
                        validation_b.is_ok(),
                        "{}D: Triangulation B failed cumulative validation: {:?}",
                        $dim,
                        validation_b.err()
                    );

                    prop_assert!(dt_a.number_of_vertices() > $dim);
                    prop_assert!(dt_b.number_of_vertices() > $dim);
                }
            }
        }
    };
}

// Generate tests for 2D-5D
gen_insertion_order_robustness_test!(2, 6, 10);

// 3D is specialized below because 3D incremental insertion has a larger surface area
// for “almost-degenerate” inputs to trigger topology-repair edge cases (e.g. ridge-fan
// non-manifold cavity boundaries when points are nearly coplanar or nearly cospherical).
//
// Why this test is more complex than 2D/4D/5D:
// - We want a *pure insertion-order robustness* signal for typical (non-degenerate) 3D inputs.
// - Proptest shrinking aggressively produces nearly-coplanar / nearly-cospherical configurations,
//   and those cases are known to correlate with occasional Level-3 (topology/Euler) validation failures.
// - The insertion algorithm sometimes resolves degeneracy by retrying with perturbation. Those
//   runs are useful for robustness tracking, but they add noise to this property (and can make the
//   test “pass/fail” depend more on perturbation heuristics than on insertion order).
//
// Coverage note:
// - The filters below intentionally trade breadth for determinism and debuggability.
// - Degenerate/perturbation paths are exercised by unit regressions in
//   `src/triangulation/` and the curated edge-case suites in
//   [`tests/delaunay_edge_cases.rs`](tests/delaunay_edge_cases.rs:1) /
//   [`tests/delaunay_incremental_insertion.rs`](tests/delaunay_incremental_insertion.rs:1).
// - If these filters start rejecting a large fraction of generated cases, that is a signal
//   to improve the generator or to strengthen the underlying 3D robustness (rather than to
//   further weaken the property).
#[test]
fn prop_insertion_order_robustness_3d() {
    /// Generator-admission tracking for the specialized 3D insertion-order property.
    ///
    /// Every production operation fails the property after the raw generated
    /// input passes these independently computed scope filters.
    ///
    /// To print the summary (captured unless `cargo test -- --nocapture`):
    ///   `RUST_LOG=delaunay::proptest::rejects=debug cargo test prop_insertion_order_robustness_3d --test proptest_delaunay_triangulation -- --nocapture`
    #[derive(Debug, Default)]
    struct RejectStats {
        generated: usize,
        accepted: usize,

        rejected_too_few_unique: usize,
        rejected_nearly_coplanar: usize,
        rejected_cospherical: usize,
    }

    let _tracing = test_tracing("warn");

    let config = repository_default();
    let target_cases = config.cases;
    let mut runner = TestRunner::new(config);

    let strategy = prop::collection::vec(
        prop::array::uniform3(finite_coordinate())
            .prop_map(|coords| Point::try_new(coords).expect("finite point coordinates")),
        6..=10,
    )
    .prop_map(|pts| dedup_vertices_by_coords::<3>(vertices_from_points(&pts)));

    // `TestRunner::run` takes an `Fn` (not `FnMut`) closure, so use interior mutability to
    // track rejection rates.
    let stats = RefCell::new(RejectStats::default());

    let run_result = runner.run(&strategy, |points| {
        let mut stats = stats.borrow_mut();
        stats.generated += 1;

        // Require at least D+1 distinct vertices for valid simplices.
        if points.len() <= 3 {
            stats.rejected_too_few_unique += 1;
            return Err(TestCaseError::reject(
                "3D: <4 unique points after dedup (out of scope)",
            ));
        }

        // Reject point sets that contain nearly-coplanar tetrahedra (4-point subsets).
        if !has_no_nearly_coplanar_tetrahedra_3d(&points) {
            stats.rejected_nearly_coplanar += 1;
            return Err(TestCaseError::reject(
                "3D: nearly-coplanar tetrahedron present (out of scope)",
            ));
        }

        // Reject point sets with co-spherical 5-tuples (degenerate Delaunay cases).
        if !has_no_cospherical_5_tuples_3d(&points)? {
            stats.rejected_cospherical += 1;
            return Err(TestCaseError::reject(
                "3D: co-spherical 5-tuple present (out of scope)",
            ));
        }

        // Each admitted order must succeed without skipping or perturbing a site.
        let incremental_cells = |input: &[Vertex<(), 3>]| {
            let mut builder =
                DelaunayIncrementalBuilder::with_topology_guarantee(TopologyGuarantee::PLManifold);
            insert_vertices_3d_no_retry_or_skip(&mut builder, input)?;
            let dt = builder.finish().map_err(|error| {
                TestCaseError::fail(format!(
                    "3D incremental publication failed for {input:?}: {error:?}"
                ))
            })?;
            general_position_cells(&dt, input)
        };
        let expected_cells = incremental_cells(&points)?;

        let mut rng = StdRng::seed_from_u64(0x00DE_C0DE);
        let mut points_shuffled = points.clone();
        points_shuffled.shuffle(&mut rng);
        if points_shuffled
            .iter()
            .map(Vertex::uuid)
            .eq(points.iter().map(Vertex::uuid))
        {
            points_shuffled.rotate_left(1);
        }

        prop_assert_eq!(&incremental_cells(&points_shuffled)?, &expected_cells);

        // Exercise the high-level builder on both raw orders as well.
        for input in [&points, &points_shuffled] {
            let dt = DelaunayTriangulation::builder(input)
                .topology_guarantee(TopologyGuarantee::PLManifold)
                .build()
                .map_err(|error| {
                    TestCaseError::fail(format!(
                        "3D batch construction failed for {input:?}: {error:?}"
                    ))
                })?;
            prop_assert_eq!(&general_position_cells(&dt, input)?, &expected_cells);
        }

        stats.accepted += 1;
        Ok(())
    });

    let stats = stats.into_inner();
    report_cases(
        "prop_insertion_order_robustness_3d",
        target_cases,
        stats.generated,
        stats.accepted,
        &stats,
        run_result,
    );
    let expected_accepted =
        usize::try_from(target_cases).expect("configured proptest case count should fit usize");
    assert_eq!(
        stats.accepted, expected_accepted,
        "prop_insertion_order_robustness_3d should accept every configured case after input admission"
    );
}

macro_rules! gen_insertion_order_robustness_high_dim_impl {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal $(, $attr:meta)*) => {
        pastey::paste! {
            #[test]
            $(#[$attr])*
            #[expect(
                clippy::too_many_lines,
                reason = "Large property-based test with generator-admission tracking and diagnostics"
            )]
            fn [<prop_insertion_order_robustness_ $dim d>]() {
                /// Rejection-rate tracking for the high-dimensional insertion-order property.
                ///
                /// To print the summary (captured unless `cargo test -- --nocapture`):
                ///   `RUST_LOG=delaunay::proptest::rejects=debug cargo test prop_insertion_order_robustness_4d --test proptest_delaunay_triangulation -- --nocapture`
                #[derive(Debug, Default)]
                struct RejectStats {
                    generated: usize,
                    accepted: usize,

                    rejected_too_few_unique: usize,
                    rejected_coordinate_hyperplane: usize,
                }

                let _tracing = test_tracing("warn");

                let config = repository_default();
                let target_cases = config.cases;
                let mut runner = TestRunner::new(config);

                let strategy = prop::collection::vec(
                    finite_point::<$dim>(finite_coordinate()),
                    $min_vertices..=$max_vertices,
                )
                .prop_map(|pts| {
                    dedup_vertices_by_coords::<$dim>(
                        vertices_from_points(&pts),
                    )
                });

                // `TestRunner::run` takes an `Fn` (not `FnMut`) closure, so use interior mutability to
                // track rejection rates.
                let stats = RefCell::new(RejectStats::default());

                let run_result = runner.run(&strategy, |points| {
                    let mut stats = stats.borrow_mut();
                    stats.generated += 1;

                    if points.len() <= $dim {
                        stats.rejected_too_few_unique += 1;
                        return Err(TestCaseError::reject(format!(
                            "{}D: <{} unique points after dedup (out of scope)",
                            $dim,
                            $dim + 1
                        )));
                    }

                    if !has_no_coordinate_hyperplane_degeneracy(&points) {
                        stats.rejected_coordinate_hyperplane += 1;
                        return Err(TestCaseError::reject(format!(
                            "{}D: coordinate-hyperplane degeneracy present (out of scope)",
                            $dim
                        )));
                    }

                    let dt_a = DelaunayTriangulation::builder(&points)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D: builder PL-manifold construction failed for admitted order A: {error:?}",
                            $dim,
                        )))?;

                    dt_a.validate().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D: Triangulation A failed cumulative publication validation: {error:?}",
                            $dim,
                        ))
                    })?;

                    let mut rng = StdRng::seed_from_u64(0x00DE_C0DE);
                    let mut points_shuffled = points.clone();
                    points_shuffled.shuffle(&mut rng);
                    if points_shuffled.iter().map(Vertex::uuid).eq(points.iter().map(Vertex::uuid)) {
                        points_shuffled.rotate_left(1);
                    }
                    check_input_orders(&points,&points_shuffled)?;

                    let dt_b = DelaunayTriangulation::builder(&points_shuffled)
                        .topology_guarantee(TopologyGuarantee::PLManifold)
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D: builder PL-manifold construction failed for admitted order B: {error:?}",
                            $dim,
                        )))?;

                    dt_b.validate().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D: Triangulation B failed cumulative publication validation: {error:?}",
                            $dim,
                        ))
                    })?;

                    let verts_a = dt_a.number_of_vertices();
                    let verts_b = dt_b.number_of_vertices();

                    prop_assert!(
                        verts_a > $dim,
                        "{}D: Triangulation A should have > {} vertices, got {}",
                        $dim,
                        $dim,
                        verts_a
                    );
                    prop_assert!(
                        verts_b > $dim,
                        "{}D: Triangulation B should have > {} vertices, got {}",
                        $dim,
                        $dim,
                        verts_b
                    );

                    stats.accepted += 1;
                    Ok(())
                });

                let stats = stats.into_inner();
                report_cases(
                    concat!("prop_insertion_order_robustness_", stringify!($dim), "d"),
                    target_cases,
                    stats.generated,
                    stats.accepted,
                    &stats,
                    run_result,
                );
                let expected_accepted = usize::try_from(target_cases)
                    .expect("configured proptest case count should fit usize");
                assert_eq!(
                    stats.accepted,
                    expected_accepted,
                    "prop_insertion_order_robustness_{}d should accept every configured case after input admission",
                    $dim
                );
            }
        }
    };
}

macro_rules! gen_insertion_order_robustness_high_dim {
    ($dim:literal, $min_vertices:literal, $max_vertices:literal, ignore $(, #[$attr:meta])*) => {
        gen_insertion_order_robustness_high_dim_impl!(
            $dim,
            $min_vertices,
            $max_vertices,
            ignore = "Insertion order issues; see plan 72755302-2c93-43bb-879c-ef6ed21f5560"
            $(, $attr)*
        );
    };
    ($dim:literal, $min_vertices:literal, $max_vertices:literal $(, #[$attr:meta])*) => {
        gen_insertion_order_robustness_high_dim_impl!($dim, $min_vertices, $max_vertices $(, $attr)*);
    };
}

gen_insertion_order_robustness_high_dim!(4, 6, 12);
gen_insertion_order_robustness_high_dim!(5, 7, 12, #[cfg(feature = "slow-tests")]);

// =============================================================================
// DUPLICATE CLOUD INTEGRATION TESTS
// =============================================================================

macro_rules! gen_duplicate_cloud_test {
    ($dim:literal, $min_vertices:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            /// Generate random point cloud with exact duplicates and near-duplicates (1e-7 jitter).
            /// Tests full construction pipeline with realistic messy inputs.
            $(#[$attr])*
            fn [<cloud_with_duplicates_ $dim d>]() -> impl Strategy<Value = Vec<Point<$dim>>> {
                prop::collection::vec(
                    finite_point::<$dim>(finite_coordinate()),
                    6..=12,
                )
                .prop_map(|mut pts| {
                    if pts.len() >= 3 {
                        // Exact duplicate of the first point
                        let dup = pts[0];
                        pts.push(dup);

                        // Jittered near-duplicate of the second point
                        let mut coords = *pts[1].coords();
                        for c in &mut coords {
                            *c += 1e-7;
                        }
                        pts.push(Point::try_new(coords).expect("finite point coordinates"));
                    }
                    pts
                })
            }

            repo_proptest! {
                /// Property: Random clouds with duplicates and near-duplicates
                /// produce triangulations that are globally Delaunay for the kept subset.
                ///
                /// **Status**: Enabled - flip repair in place; validates Delaunay for the kept subset.
                ///
                /// This integration test exercises the full construction pipeline with messy real-world
                /// inputs (exact duplicates + near-duplicates).
                ///
                /// See: Issue #120, src/core/algorithms/flips/
                $(#[$attr])*
                #[test]
                fn [<prop_cloud_with_duplicates_is_delaunay_ $dim d>](
                    points in [<cloud_with_duplicates_ $dim d>]()
                ) {
                    let _tracing = test_tracing("warn");
                    // Require at least D+1 distinct points
                    let unique = unique_point_count(&points);
                    prop_assume!(unique > $min_vertices);

                    let vertices: Vec<Vertex<(), $dim>> =
                        vertices_from_points(&points);

                    let build_start = ($dim >= 4 && tracing::event_enabled!(
                        target: "delaunay::proptest::coverage", tracing::Level::INFO,
                        message, dim, points, unique, kept_vertices, build_elapsed
                    )).then(Instant::now);
                    let dt = DelaunayTriangulation::builder(&vertices)
                        .construction_options(duplicate_cloud_options())
                        .build()
                        .map_err(|error| TestCaseError::fail(format!(
                            "{}D duplicate-cloud construction failed: {error:?}",
                            $dim,
                        )))?;
                    if let Some(start) = build_start {
                        tracing::info!(target: "delaunay::proptest::coverage",
                            dim = $dim,
                            points = points.len(),
                            unique = unique,
                            kept_vertices = dt.number_of_vertices(),
                            build_elapsed = ?start.elapsed(),
                            "prop_cloud_with_duplicates_is_delaunay build complete"
                        );
                    }

                    prop_assert_eq!(
                        dt.vertices().map(|(_, v)| v.uuid()).collect::<HashSet<_>>(),
                        expected_duplicate_cloud_ids(&vertices)
                    );

                    // Structural/topological validity (Levels 1–3) for kept subset
                    prop_assert_levels_1_to_3_valid!($dim, &dt, "triangulation (kept subset)");

                    // Delaunay validity (Level 5) for kept subset
                    let validate_start = ($dim >= 4 && tracing::event_enabled!(
                        target: "delaunay::proptest::coverage", tracing::Level::INFO,
                        message, dim, validate_elapsed
                    )).then(Instant::now);
                    let delaunay = dt.is_valid_delaunay();
                    if let Some(start) = validate_start {
                        tracing::info!(target: "delaunay::proptest::coverage",
                            dim = $dim,
                            validate_elapsed = ?start.elapsed(),
                            "prop_cloud_with_duplicates_is_delaunay is_valid complete"
                        );
                    }
                    prop_assert!(
                        delaunay.is_ok(),
                        "{}D triangulation should satisfy Delaunay property: {:?}",
                        $dim,
                        delaunay.err()
                    );
                }
            }
        }
    };
}

gen_duplicate_cloud_test!(2, 2);
gen_duplicate_cloud_test!(3, 3);
gen_duplicate_cloud_test!(4, 4);
gen_duplicate_cloud_test!(5, 5, #[cfg(feature = "slow-tests")]);

#[test]
fn duplicate_cloud_4d_ignores_geometrically_unavailable_inverse_flips() {
    let _tracing = test_tracing("warn");
    let points = [
        [1e-6, -93.508_455_015_806_32, -78.945_537_198_317_24, 1e-6],
        [1e-6, -1e-6, 32.624_409_067_227_11, -91.061_618_050_876_49],
        [1e-6, -1e-6, 1e-6, 63.126_514_742_920_96],
        [
            -1e-6,
            66.319_734_204_548_9,
            -51.253_018_808_818_474,
            -85.511_003_761_007_96,
        ],
        [
            -92.095_497_651_501_38,
            -61.369_257_763_013_76,
            -33.243_436_198_884_43,
            1e-6,
        ],
        [
            -41.192_702_672_956_16,
            -3.020_677_560_415_026,
            -38.161_731_404_340_33,
            -18.561_637_984_897_34,
        ],
        [
            -89.670_231_108_311_33,
            -41.645_135_709_705_634,
            -79.897_625_724_736_46,
            92.874_569_322_774_19,
        ],
        [1e-6, -93.508_455_015_806_32, -78.945_537_198_317_24, 1e-6],
        [1.1e-6, -9e-7, 32.624_409_167_227_114, -91.061_617_950_876_5],
    ]
    .map(|coords| Point::try_new(coords).expect("finite point coordinates"));
    let vertices = vertices_from_points(&points);
    let dt = DelaunayTriangulation::builder(&vertices)
        .construction_options(duplicate_cloud_options())
        .build()
        .expect("the globally Delaunay duplicate cloud should publish");

    assert_eq!(dt.number_of_vertices(), 7);
    dt.verify_via_flip_predicates()
        .expect("inverse moves that invert replacement simplices must not fail verification");
    dt.validate()
        .expect("the deduplicated cloud must satisfy Levels 1-5");
}
