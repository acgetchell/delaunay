//! Property-based tests for geometric utility functions.
//!
//! This module uses proptest to verify fundamental geometric properties including:
//! - Circumcenter equidistance (all simplex vertices equidistant from circumcenter)
//! - Circumradius consistency (distance from circumcenter to any vertex)
//! - Circumradius agreement between direct and precomputed-center code paths
//! - Exact in-sphere agreement between absolute and relative determinant paths
//! - Volume and inradius against closed forms for axis-aligned simplices
//!
//! Tests are generated for dimensions 2D-5D using macros to reduce duplication.

#![forbid(unsafe_code)]

#[path = "common/axis_aligned_simplex.rs"]
mod axis_aligned_simplex;
#[macro_use]
#[path = "common/proptest_config.rs"]
mod proptest_config;

use core::array;

use axis_aligned_simplex::{axis_aligned_simplex, well_conditioned_edge_length};
use delaunay::prelude::geometry::*;
use la_stack::{BigRational, Vector};
use num_traits::Zero;
use proptest::prelude::*;
use std::cmp::Ordering;

// =============================================================================
// TEST CONFIGURATION
// =============================================================================

/// Strategy for generating finite f64 coordinates
fn finite_coordinate() -> impl Strategy<Value = f64> {
    -100.0_f64..100.0
}

fn nonzero_scale() -> impl Strategy<Value = f64> {
    (-90.0_f64..90.0).prop_map(|exponent| 10.0_f64.powf(exponent))
}

/// The sphere through the origin vertex and each axis endpoint has power
/// `sum((x_i - base_i) * (x_i - endpoint_i))`. Use the stored endpoints so
/// rounding during fixture construction cannot turn a tie into a strict sign.
fn axis_sphere_classification<const D: usize>(simplex: &[Point<D>], query: [f64; D]) -> InSphere {
    let exact = |x| BigRational::from_float(x).expect("finite binary64 fixture");
    let power: BigRational = query
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let x = exact(value);
            (&x - exact(simplex[0].coords()[i])) * (&x - exact(simplex[i + 1].coords()[i]))
        })
        .sum();
    match power.cmp(&BigRational::zero()) {
        Ordering::Less => InSphere::INSIDE,
        Ordering::Equal => InSphere::BOUNDARY,
        Ordering::Greater => InSphere::OUTSIDE,
    }
}

fn prop_assert_relative_close(actual: f64, expected: f64) -> Result<(), TestCaseError> {
    let tolerance = 1e-10 * expected.abs().max(1.0e-300);
    prop_assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected:e}, got {actual:e}"
    );
    Ok(())
}

// =============================================================================
// DIMENSIONAL TEST GENERATION MACROS
// =============================================================================

/// Macro to generate geometric property tests for a given dimension
macro_rules! test_geometry_properties {
    ($dim:literal) => {
        pastey::paste! {
            repo_proptest! {
                /// Property: All simplex vertices are equidistant from the circumcenter
                #[test]
                fn [<prop_circumcenter_equidistance_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length())
                ) {
                    let simplex_points = axis_aligned_simplex::<$dim>(base, side_lengths);
                    let center = circumcenter(&simplex_points).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D axis-aligned simplex circumcenter failed: {error:?}",
                            $dim,
                        ))
                    })?;
                    let center_coords = *center.coords();
                    for axis in 0..$dim {
                        let offset = center_coords[axis] - base[axis];
                        prop_assert_relative_close(offset, side_lengths[axis] / 2.0)?;
                    }
                    let mut distances = simplex_points.iter().map(|point| {
                        let point_coords = *point.coords();
                        let diff: [f64; $dim] =
                            array::from_fn(|i| point_coords[i] - center_coords[i]);
                        Vector::try_new(diff).unwrap().norm().unwrap()
                    });
                    let first_dist = distances.next().expect("simplex fixture contains vertices");
                    for dist in distances {
                        prop_assert!(
                            (dist - first_dist).abs() < 1e-6 * first_dist.max(1.0)
                        );
                    }
                }

                /// Property: Circumradius equals distance from circumcenter to any vertex
                #[test]
                fn [<prop_circumradius_matches_distance_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length())
                ) {
                    let simplex_points = axis_aligned_simplex::<$dim>(base, side_lengths);
                    let center = circumcenter(&simplex_points).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D axis-aligned simplex circumcenter failed: {error:?}",
                            $dim,
                        ))
                    })?;
                    let radius = circumradius(&simplex_points).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D axis-aligned simplex circumradius failed: {error:?}",
                            $dim,
                        ))
                    })?;
                    let center_coords = *center.coords();
                    let first_point = simplex_points.first().expect("simplex fixture contains vertices");
                    let point_coords = *first_point.coords();
                    let diff: [f64; $dim] =
                        array::from_fn(|i| point_coords[i] - center_coords[i]);
                    let dist = Vector::try_new(diff).unwrap().norm().unwrap();
                    prop_assert!((dist - radius).abs() < 1e-6 * radius.max(1.0));
                }

                /// Property: Circumradius agrees between direct and precomputed-center paths
                #[test]
                fn [<prop_circumradius_agrees_with_precomputed_center_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length())
                ) {
                    let simplex = axis_aligned_simplex::<$dim>(base, side_lengths);
                    let center = circumcenter(&simplex).map_err(|err| {
                        TestCaseError::fail(format!(
                            "{dim}D axis-aligned simplex should have a circumcenter: {err:?}",
                            dim = $dim,
                        ))
                    })?;
                    let direct = circumradius(&simplex).map_err(|err| {
                        TestCaseError::fail(format!(
                            "{dim}D axis-aligned simplex should have a direct circumradius: {err:?}",
                            dim = $dim,
                        ))
                    })?;
                    let with_center = circumradius_with_center(&simplex, &center).map_err(|err| {
                        TestCaseError::fail(format!(
                            "{dim}D axis-aligned simplex should have a circumradius from center: {err:?}",
                            dim = $dim,
                        ))
                    })?;

                    prop_assert!(direct.is_finite(), "direct radius must be finite");
                    prop_assert!(with_center.is_finite(), "precomputed-center radius must be finite");
                    prop_assert!(direct > 0.0, "direct radius must be positive");
                    prop_assert!(with_center > 0.0, "precomputed-center radius must be positive");
                    prop_assert_relative_close(with_center, direct)?;
                    let diagonal = side_lengths.into_iter().fold(0.0_f64, f64::hypot);
                    prop_assert_relative_close(direct, diagonal / 2.0)?;
                }

                /// Property: The absolute and relative filtered-exact in-sphere
                /// predicates agree for well-conditioned simplices.
                #[test]
                fn [<prop_insphere_lifted_agrees_with_insphere_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length()),
                    query in prop::array::[<uniform $dim>](finite_coordinate())
                ) {
                    let simplex = axis_aligned_simplex::<$dim>(base, side_lengths);
                    let test_point = Point::try_new(query).expect("finite point coordinates");
                    let absolute = insphere(&simplex, test_point).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{dim}D absolute in-sphere predicate failed: {error:?}",
                            dim = $dim,
                        ))
                    })?;
                    let relative = insphere_lifted(&simplex, test_point).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{dim}D relative in-sphere predicate failed: {error:?}",
                            dim = $dim,
                        ))
                    })?;
                    prop_assert_eq!(absolute, axis_sphere_classification(&simplex, query));
                    prop_assert_eq!(relative, absolute);

                    let mut reversed = simplex;
                    reversed.swap(0, 1);
                    let reversed_absolute = insphere(&reversed, test_point).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{dim}D reversed absolute in-sphere predicate failed: {error:?}",
                            dim = $dim,
                        ))
                    })?;
                    let reversed_relative = insphere_lifted(&reversed, test_point).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{dim}D reversed relative in-sphere predicate failed: {error:?}",
                            dim = $dim,
                        ))
                    })?;
                    prop_assert_eq!(reversed_absolute, absolute);
                    prop_assert_eq!(reversed_relative, relative);
                }

                /// Property: Volume of non-degenerate simplex is positive
                #[test]
                fn [<prop_volume_positivity_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length())
                ) {
                    let simplex_points = axis_aligned_simplex::<$dim>(base, side_lengths);
                    let volume = simplex_volume(&simplex_points).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D non-degenerate simplex volume failed: {error:?}",
                            $dim,
                        ))
                    })?;
                    let radius = circumradius(&simplex_points).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D non-degenerate simplex circumradius failed: {error:?}",
                            $dim,
                        ))
                    })?;
                    prop_assert!(radius > 0.0);
                    prop_assert!(volume > 0.0);
                    let factorial = (1..=$dim).map(f64::from).product::<f64>();
                    prop_assert_relative_close(volume, side_lengths.iter().product::<f64>() / factorial)?;
                }

                /// Property: Inradius of non-degenerate simplex is positive
                #[test]
                fn [<prop_inradius_positivity_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length())
                ) {
                    let simplex_points = axis_aligned_simplex::<$dim>(base, side_lengths);
                    let inrad = inradius(&simplex_points).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D non-degenerate simplex inradius failed: {error:?}",
                            $dim,
                        ))
                    })?;
                    let volume = simplex_volume(&simplex_points).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D non-degenerate simplex volume failed: {error:?}",
                            $dim,
                        ))
                    })?;
                    prop_assert!(volume > 0.0);
                    prop_assert!(inrad > 0.0);
                    // The incenter is r from each coordinate plane and from
                    // the opposite hyperplane sum(x_i / length_i) = 1.
                    let normal = side_lengths.map(f64::recip);
                    let norm = normal.into_iter().fold(0.0_f64, f64::hypot);
                    prop_assert_relative_close(inrad, (normal.iter().sum::<f64>() + norm).recip())?;
                }
            }
        }
    };
}

// Generate tests for dimensions 2-5
test_geometry_properties!(2);
test_geometry_properties!(3);
test_geometry_properties!(4);
test_geometry_properties!(5);

repo_proptest! {
    /// Property: Low-dimensional simplex volume remains scale-aware across many orders
    /// of magnitude. This guards against fixed absolute degeneracy thresholds.
    #[test]
    fn prop_low_dimensional_simplex_volume_accepts_scaled_valid_simplices(scale in nonzero_scale()) {
        let segment = vec![Point::try_new([0.0]).expect("finite point coordinates"), Point::try_new([scale]).expect("finite point coordinates")];
        let length = simplex_volume(&segment).unwrap();
        prop_assert_relative_close(length, scale)?;

        let triangle = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([scale, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, scale]).expect("finite point coordinates"),
        ];
        let area = simplex_volume(&triangle).unwrap();
        prop_assert_relative_close(area, scale * scale / 2.0)?;

        let tetrahedron = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([scale, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, scale, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, scale]).expect("finite point coordinates"),
        ];
        let volume = simplex_volume(&tetrahedron).unwrap();
        prop_assert_relative_close(volume, scale * scale * scale / 6.0)?;
    }

    /// Property: Low-dimensional facet measure remains scale-aware for valid facets.
    #[test]
    fn prop_low_dimensional_facet_measure_accepts_scaled_valid_facets(scale in nonzero_scale()) {
        let segment = vec![Point::try_new([0.0, 0.0]).expect("finite point coordinates"), Point::try_new([scale, 0.0]).expect("finite point coordinates")];
        let length = facet_measure(&segment).unwrap();
        prop_assert_relative_close(length, scale)?;

        let triangle = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([scale, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, scale, 0.0]).expect("finite point coordinates"),
        ];
        let area = facet_measure(&triangle).unwrap();
        prop_assert_relative_close(area, scale * scale / 2.0)?;
    }
}
