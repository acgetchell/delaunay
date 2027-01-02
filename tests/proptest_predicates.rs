//! Property-based tests for geometric predicates.
//!
//! This module uses proptest to verify mathematical properties of geometric
//! predicates that must hold universally, including:
//! - Orientation sign consistency under coordinate permutations
//! - Insphere transitivity and symmetry properties
//! - Robustness under small perturbations

#![forbid(unsafe_code)]

#[path = "common/axis_aligned_simplex.rs"]
mod axis_aligned_simplex;
#[macro_use]
#[path = "common/proptest_config.rs"]
mod proptest_config;
#[path = "common/proptest_points.rs"]
mod proptest_points;

use axis_aligned_simplex::{axis_aligned_simplex, well_conditioned_edge_length};
use delaunay::prelude::geometry::Orientation::{DEGENERATE, NEGATIVE, POSITIVE};
use delaunay::prelude::geometry::*;
use proptest::prelude::*;
use proptest_points::finite_point;

// =============================================================================
// TEST CONFIGURATION
// =============================================================================

/// Strategy for generating finite f64 coordinates in a reasonable range
fn finite_coordinate() -> impl Strategy<Value = f64> {
    // Avoid extremely large values that might cause numerical issues
    (-1000.0..1000.0).prop_filter("must be finite", |x: &f64| x.is_finite())
}

// =============================================================================
// ORIENTATION AND INSPHERE MACROS
// =============================================================================

// Generates orientation sign-flip property across dimensions
macro_rules! gen_orientation_sign_flip {
    ($dim:literal) => {
        pastey::paste! {
            repo_proptest! {
                #[test]
                fn [<prop_orientation_sign_flip_ $dim d>](
                    simplex in prop::collection::vec(finite_point::<$dim>(finite_coordinate()), $dim + 1)
                ) {
                    let simplex1 = simplex.clone();
                    let mut simplex2 = simplex.clone();
                    let len = simplex2.len();
                    simplex2.swap(len - 1, len - 2);

                    let orient1 = simplex_orientation(&simplex1).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D source orientation predicate failed: {error:?}",
                            $dim,
                        ))
                    })?;
                    let orient2 = simplex_orientation(&simplex2).map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D swapped orientation predicate failed: {error:?}",
                            $dim,
                        ))
                    })?;

                    if orient1 == Orientation::DEGENERATE || orient2 == Orientation::DEGENERATE {
                        prop_assert_eq!(orient1, Orientation::DEGENERATE);
                        prop_assert_eq!(orient2, Orientation::DEGENERATE);
                    } else {
                        match (orient1, orient2) {
                            (Orientation::POSITIVE, Orientation::NEGATIVE)
                            | (Orientation::NEGATIVE, Orientation::POSITIVE) => {}
                            _ => {
                                prop_assert!(false, "Expected opposite orientations, got {:?} and {:?}", orient1, orient2);
                            }
                        }
                    }
                }
            }
        }
    };
}

// 2D-only: cyclic permutation preserves orientation (3-cycle is even)
macro_rules! gen_orientation_cyclic_invariance {
    ($dim:literal) => {
        pastey::paste! {
            repo_proptest! {
                #[test]
                fn [<prop_orientation_cyclic_invariance_ $dim d>](
                    simplex in prop::collection::vec(finite_point::<$dim>(finite_coordinate()), $dim + 1)
                ) {
                    // For 2D: simplex has 3 points
                    let simplex1 = simplex.clone();
                    let simplex2 = [simplex1[1], simplex1[2], simplex1[0]];
                    let simplex3 = [simplex1[2], simplex1[0], simplex1[1]];

                    let o1 = simplex_orientation(&simplex1).map_err(|error| {
                        TestCaseError::fail(format!("2D source orientation failed: {error:?}"))
                    })?;
                    let o2 = simplex_orientation(&simplex2).map_err(|error| {
                        TestCaseError::fail(format!("2D first cyclic orientation failed: {error:?}"))
                    })?;
                    let o3 = simplex_orientation(&simplex3).map_err(|error| {
                        TestCaseError::fail(format!("2D second cyclic orientation failed: {error:?}"))
                    })?;
                    prop_assert_eq!(o1, o2, "First cyclic permutation changed orientation");
                    prop_assert_eq!(o2, o3, "Second cyclic permutation changed orientation");
                }
            }
        }
    };
}

// A defining vertex makes a relative in-sphere determinant row exactly zero.
macro_rules! gen_insphere_simplex_vertices_on_boundary {
    ($dim:literal) => {
        pastey::paste! {
            repo_proptest! {
                #[test]
                fn [<prop_insphere_simplex_vertices_on_boundary_ $dim d>](
                    simplex in prop::collection::vec(finite_point::<$dim>(finite_coordinate()), $dim + 1)
                ) {
                    for vertex in &simplex {
                        let result = insphere(&simplex, *vertex).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D simplex-vertex in-sphere predicate failed: {error:?}",
                                $dim,
                            ))
                        })?;
                        prop_assert_eq!(result, InSphere::BOUNDARY);
                    }
                }
            }
        }
    };
}

// The centroid of a right triangle lies one third of a radius from its circumcenter.
macro_rules! gen_insphere_inward_scaling_inside {
    ($dim:literal) => {
        pastey::paste! {
            repo_proptest! {
                #[test]
                fn [<prop_insphere_inward_scaling_makes_point_inside_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length())
                ) {
                        let simplex = axis_aligned_simplex::<$dim>(base, side_lengths);
                        let center = circumcenter(&simplex).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D inward-scaling circumcenter failed: {error:?}",
                                $dim,
                            ))
                        })?;
                        let center_coords = *center.coords();

                        // Compute centroid
                        let mut centroid = [0.0_f64; $dim];
                        for p in &simplex {
                            let c = *p.coords();
                            for i in 0..$dim { centroid[i] += c[i]; }
                        }
                        let inv_len: f64 = 1.0 / f64::from($dim + 1);
                        for i in 0..$dim { centroid[i] *= inv_len; }

                        // Use centroid, which is guaranteed to lie inside the simplex
                        let interior_point = Point::try_new(centroid).expect("finite point coordinates");

                        let result = insphere(&simplex, interior_point).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D inward-scaling in-sphere predicate failed: {error:?}",
                                $dim,
                            ))
                        })?;
                        let mut dist_sq = 0.0;
                        for i in 0..$dim {
                            let d = center_coords[i] - centroid[i];
                            dist_sq = d.mul_add(d, dist_sq);
                        }
                        prop_assert!(dist_sq > 1e-6, "the bounded triangle must have a strict margin");
                        prop_assert_eq!(result, InSphere::INSIDE);
                }
            }
        }
    };
}

// D-dimensional: place point at 10x circumradius along a direction -> OUTSIDE
macro_rules! gen_insphere_distant_point_outside_by_radius {
    ($dim:literal) => {
        pastey::paste! {
            repo_proptest! {
                #[test]
                fn [<prop_insphere_distant_point_is_outside_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length())
                ) {
                        let simplex = axis_aligned_simplex::<$dim>(base, side_lengths);
                        let center = circumcenter(&simplex).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D distant-point circumcenter failed: {error:?}",
                                $dim,
                            ))
                        })?;
                        let radius = circumradius(&simplex).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D distant-point circumradius failed: {error:?}",
                                $dim,
                            ))
                        })?;
                        let center_coords = *center.coords();
                        // Build a direction: normalize center if nonzero; else use e0
                        let mut norm_sq = 0.0;
                        for i in 0..$dim { norm_sq = center_coords[i].mul_add(center_coords[i], norm_sq); }
                        let mut dir = [0.0_f64; $dim];
                        if norm_sq > 1e-8 {
                            let inv_norm = norm_sq.sqrt().recip();
                            for i in 0..$dim { dir[i] = center_coords[i] * inv_norm; }
                        } else {
                            dir[0] = 1.0;
                        }
                        let distance = radius * 10.0;
                        let mut far = [0.0_f64; $dim];
                        for i in 0..$dim {
                            far[i] = dir[i].mul_add(distance, center_coords[i]);
                        }
                        let far_point = Point::try_new(far).expect("finite point coordinates");
                        let result = insphere(&simplex, far_point).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D distant-point in-sphere predicate failed: {error:?}",
                                $dim,
                            ))
                        })?;
                        prop_assert!(result == InSphere::OUTSIDE, "Point at 10x circumradius from center should be OUTSIDE, got {:?}", result);
                }
            }
        }
    };
}

// 4D/5D: scale circumcenter coordinates far away -> OUTSIDE (if not near origin)
macro_rules! gen_insphere_scale_center_outside {
    ($dim:literal) => {
        pastey::paste! {
            repo_proptest! {
                #[test]
                fn [<prop_insphere_scaling_makes_point_outside_ $dim d>](
                    base in prop::array::[<uniform $dim>](finite_coordinate()),
                    side_lengths in prop::array::[<uniform $dim>](well_conditioned_edge_length())
                ) {
                        let simplex = axis_aligned_simplex::<$dim>(base, side_lengths);
                        let center = circumcenter(&simplex).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D scaled-center circumcenter failed: {error:?}",
                                $dim,
                            ))
                        })?;
                        let center_coords = *center.coords();
                        let scale = 10000.0;
                        let mut far = [0.0_f64; $dim];
                        for i in 0..$dim { far[i] = center_coords[i] * scale; }
                        let far_point = Point::try_new(far).expect("finite point coordinates");
                        let result = insphere(&simplex, far_point).map_err(|error| {
                            TestCaseError::fail(format!(
                                "{}D scaled-center in-sphere predicate failed: {error:?}",
                                $dim,
                            ))
                        })?;
                        if center_coords.iter().any(|&c| c.abs() > 0.01) {
                            prop_assert!(result == InSphere::OUTSIDE, "Point scaled away from circumcenter should be OUTSIDE, got {:?}", result);
                        }
                }
            }
        }
    };
}

// =============================================================================
// ORIENTATION PROPERTY TESTS
// =============================================================================

gen_orientation_sign_flip!(2);
gen_orientation_sign_flip!(3);
gen_orientation_sign_flip!(4);
gen_orientation_sign_flip!(5);

gen_orientation_cyclic_invariance!(2);

repo_proptest! {
    #[test]
    fn prop_orientation_cyclic_sign_flip_3d(
        base in prop::array::uniform3(finite_coordinate()),
        side_lengths in prop::array::uniform3(well_conditioned_edge_length()),
    ) {
        // With a trailing column of ones the initial determinant is -dx * dy * dz.
        // Moving the first row to the end takes three swaps, reversing its sign.
        let tetrahedron = axis_aligned_simplex(base, side_lengths);
        let mut coplanar = tetrahedron.clone();
        coplanar[3] = Point::try_new([base[0] + side_lengths[0], base[1] + side_lengths[1], base[2]])
            .map_err(|error| TestCaseError::fail(format!("3D coplanar vertex failed: {error:?}")))?;

        for (mut vertices, signs) in [
            (tetrahedron, [NEGATIVE, POSITIVE, NEGATIVE, POSITIVE]),
            (coplanar, [DEGENERATE; 4]),
        ] {
            for (shift, expected) in signs.into_iter().enumerate() {
                let actual = simplex_orientation(&vertices).map_err(|error| {
                    TestCaseError::fail(format!("3D cyclic shift {shift} failed: {error:?}"))
                })?;
                prop_assert_eq!(actual, expected, "3D cyclic shift {}", shift);
                vertices.rotate_left(1);
            }
        }
    }
}

// =============================================================================
// INSPHERE PROPERTY TESTS
// =============================================================================

gen_insphere_simplex_vertices_on_boundary!(2);
gen_insphere_simplex_vertices_on_boundary!(3);
gen_insphere_simplex_vertices_on_boundary!(4);
gen_insphere_simplex_vertices_on_boundary!(5);

gen_insphere_inward_scaling_inside!(2);

gen_insphere_distant_point_outside_by_radius!(2);
gen_insphere_distant_point_outside_by_radius!(3);
gen_insphere_distant_point_outside_by_radius!(4);
gen_insphere_distant_point_outside_by_radius!(5);

gen_insphere_scale_center_outside!(4);
gen_insphere_scale_center_outside!(5);

repo_proptest! {
    /// Large translations near the f64 squared-norm overflow boundary should
    /// not change robust insphere classification when the local simplex scale
    /// remains finite.
    #[test]
    fn prop_robust_insphere_large_translated_3d(
        base in prop_oneof![
            Just(1.0e150),
            Just(-1.0e150),
            Just(1.0e154),
            Just(-1.0e154),
        ],
        delta_multiplier in 1.0_f64..8.0,
    ) {
        let delta = 1.0e140 * delta_multiplier;
        prop_assume!(2.0_f64.mul_add(delta, base).is_finite());
        prop_assume!((base + delta).to_bits() != base.to_bits());

        let local_simplex = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([delta, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, delta, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, delta]).expect("finite point coordinates"),
        ];
        let local_inside = Point::try_new([0.25 * delta, 0.25 * delta, 0.25 * delta]).expect("finite point coordinates");
        let local_outside = Point::try_new([2.0 * delta, 2.0 * delta, 2.0 * delta]).expect("finite point coordinates");

        let translated_simplex = vec![
            Point::try_new([base, base, base]).expect("finite point coordinates"),
            Point::try_new([base + delta, base, base]).expect("finite point coordinates"),
            Point::try_new([base, base + delta, base]).expect("finite point coordinates"),
            Point::try_new([base, base, base + delta]).expect("finite point coordinates"),
        ];
        let inside_coord = 0.25_f64.mul_add(delta, base);
        let outside_coord = 2.0_f64.mul_add(delta, base);
        let translated_inside = Point::try_new([inside_coord, inside_coord, inside_coord]).expect("finite point coordinates");
        let translated_outside = Point::try_new([outside_coord, outside_coord, outside_coord]).expect("finite point coordinates");

        let local_inside_result = robust_insphere(&local_simplex, &local_inside)
            .map_err(|error| TestCaseError::fail(format!("{error:?}")))?;
        let local_outside_result = robust_insphere(&local_simplex, &local_outside)
            .map_err(|error| TestCaseError::fail(format!("{error:?}")))?;

        let translated_inside_result = robust_insphere(&translated_simplex, &translated_inside)
            .map_err(|error| TestCaseError::fail(format!("{error:?}")))?;
        let translated_outside_result = robust_insphere(&translated_simplex, &translated_outside)
            .map_err(|error| TestCaseError::fail(format!("{error:?}")))?;

        prop_assert_eq!(local_inside_result, InSphere::INSIDE);
        prop_assert_eq!(local_outside_result, InSphere::OUTSIDE);
        prop_assert_eq!(translated_inside_result, local_inside_result);
        prop_assert_eq!(translated_outside_result, local_outside_result);
    }
}

// =============================================================================
// CROSS-PREDICATE CONSISTENCY TESTS
// =============================================================================

repo_proptest! {
    /// Property: A simplex vertex remains on the in-sphere boundary even when
    /// the simplex approaches or reaches degenerate orientation.
    ///
    /// This test verifies that we handle degenerate cases gracefully.
    #[test]
    fn prop_degenerate_orientation_insphere_robustness_2d(
        p0 in finite_point::<2>(finite_coordinate()),
        scale in 0.0..1.0,  // Small scale to create near-degenerate simplices
    ) {
        // Create a nearly degenerate simplex (three nearly collinear points)
        let coords0 = *p0.coords();
        let p1 = Point::try_new([coords0[0] + 1.0, coords0[1]]).expect("finite point coordinates");
        let p2 = Point::try_new([coords0[0] + 2.0, f64::mul_add(scale, 0.01, coords0[1])]).expect("finite point coordinates");  // Very small y offset

        let simplex = [p0, p1, p2];

        let orientation = simplex_orientation(&simplex).map_err(|error| {
            TestCaseError::fail(format!(
                "2D near-degenerate orientation predicate failed: {error:?}"
            ))
        })?;
        let in_sphere = insphere(&simplex, p0).map_err(|error| {
            TestCaseError::fail(format!(
                "2D simplex-vertex in-sphere predicate failed for {orientation:?} orientation: {error:?}"
            ))
        })?;
        prop_assert_eq!(in_sphere, InSphere::BOUNDARY);
    }
}
