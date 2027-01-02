//! # Circumsphere Debug Tools
//!
//! This test module provides interactive debugging and testing tools for circumsphere
//! calculations. It demonstrates and compares three methods for testing whether a point
//! lies inside the circumsphere of a simplex in 2D, 3D, and 4D.
//!
//! ## Usage
//!
//! Run specific test functions with:
//! ```bash
//! cargo test --test circumsphere_debug_tools test_2d_circumsphere_debug -- --nocapture
//! cargo test --test circumsphere_debug_tools test_3d_circumsphere_debug -- --nocapture
//! cargo test --test circumsphere_debug_tools -- --nocapture
//! ```

#![forbid(unsafe_code)]

use delaunay::prelude::construction::Vertex;
use delaunay::prelude::geometry::*;
use delaunay::vertex;

use la_stack::{BigRational, Vector};
use num_traits::{One, Zero};

use std::f64::consts::FRAC_1_SQRT_2;
use std::{assert_matches, cmp::Ordering};

/// The sphere through `0,e_1,...,e_D` has center `(1/2,...,1/2)`,
/// radius squared `D/4` and power `sum(q_i * (q_i - 1))`. Evaluate that
/// polynomial exactly on the stored input bits, independently of determinants.
fn unit_sphere_classification<const D: usize>(coords: &[f64; D]) -> InSphere {
    let power: BigRational = coords
        .iter()
        .map(|&coordinate| {
            let value = BigRational::from_float(coordinate).expect("finite fixture coordinate");
            &value * (&value - BigRational::one())
        })
        .sum();
    match power.cmp(&BigRational::zero()) {
        Ordering::Less => InSphere::INSIDE,
        Ordering::Equal => InSphere::BOUNDARY,
        Ordering::Greater => InSphere::OUTSIDE,
    }
}

fn assert_unit_sphere_geometry<const D: usize>(center: &[f64; D], radius: f64) {
    assert!(
        center
            .iter()
            .all(|&coordinate| (coordinate - 0.5).abs() < 1e-12)
    );
    let dimension = u32::try_from(D).expect("small fixture dimension");
    assert!(radius.mul_add(radius, -f64::from(dimension) / 4.0).abs() < 1e-12);
}

fn assert_unit_sphere_methods<const D: usize>(points: &[Point<D>], coords: [f64; D]) {
    let expected = unit_sphere_classification(&coords);
    let query = Point::try_new(coords).expect("finite fixture");
    assert_eq!(insphere(points, query).unwrap(), expected);
    assert_eq!(insphere_lifted(points, query).unwrap(), expected);
    let approximate = insphere_distance(points, query).unwrap();
    // Distance classification deliberately has a tolerance band. These fixtures
    // only enter that band at exact boundary or at the retained 1e-15 query.
    let power = coords
        .iter()
        .map(|&coordinate| coordinate * (coordinate - 1.0))
        .sum::<f64>();
    if power.abs() < 1e-12 && expected != InSphere::BOUNDARY {
        assert!(approximate == expected || approximate == InSphere::BOUNDARY);
    } else {
        assert_eq!(approximate, expected);
    }
}

// Macro for standard test output formatting
macro_rules! test_output {
    ($name:expr, $vertices:expr, $test_points:expr) => {
        test_circumsphere_generic($name, $vertices, $test_points)
    };
}

// Macro for creating test point arrays with descriptions
macro_rules! test_points {
    ($($coords:expr => $desc:expr),* $(,)?) => {
        vec![$( ($coords, $desc) ),*]
    };
}

// Macro for printing test results with consistent formatting
macro_rules! print_result {
    ($method:expr, $result:expr) => {
        println!(
            "  {:<18} {}",
            format!("{}:", $method),
            match $result {
                &Ok(InSphere::INSIDE) => "INSIDE",
                &Ok(InSphere::BOUNDARY) => "BOUNDARY",
                &Ok(InSphere::OUTSIDE) => "OUTSIDE",
                &Err(_) => "ERROR",
            }
        );
    };
}

fn distance<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    let mut diff = [0.0f64; D];
    for i in 0..D {
        diff[i] = a[i] - b[i];
    }
    Vector::try_new(diff)
        .expect("finite displacement")
        .norm()
        .expect("finite distance")
}

fn matrix_set<const D: usize>(m: &mut Matrix<D>, r: usize, c: usize, value: f64) {
    m.set(r, c, value)
        .unwrap_or_else(|_| panic!("matrix index out of bounds: ({r}, {c})"));
}

fn matrix_get<const D: usize>(m: &Matrix<D>, r: usize, c: usize) -> f64 {
    m.get(r, c)
        .unwrap_or_else(|| panic!("matrix index out of bounds: ({r}, {c})"))
}

// Test functions organized by category
#[test]
fn test_2d_circumsphere_debug() {
    test_2d_circumsphere();
}

#[test]
fn test_3d_circumsphere_debug() {
    test_3d_circumsphere();
}

#[test]
fn test_4d_circumsphere_debug() {
    test_4d_circumsphere();
}

#[test]
fn test_all_orientations_debug() {
    test_all_orientations();
}

#[test]
fn test_3d_simplex_analysis_debug() {
    test_3d_simplex_analysis();
}

#[test]
fn test_3d_matrix_analysis_debug() {
    test_3d_matrix_analysis();
}

#[test]
fn test_3d_properties_debug() {
    debug_3d_circumsphere_properties();
}

#[test]
fn test_4d_properties_debug() {
    debug_4d_circumsphere_properties();
}

#[test]
fn test_compare_methods_debug() {
    compare_circumsphere_methods();
}

#[test]
fn test_orientation_impact_debug() {
    demonstrate_orientation_impact_on_circumsphere();
}

#[test]
fn test_containment_debug() {
    test_circumsphere_containment();
}

#[test]
fn test_4d_methods_debug() {
    test_4d_circumsphere_methods();
}

#[test]
fn test_single_2d_point_debug() {
    test_single_2d_point();
}

#[test]
fn test_single_3d_point_debug() {
    test_single_3d_point();
}

#[test]
fn test_single_4d_point_debug() {
    test_single_4d_point();
}

/// Test 2D circumsphere methods with a triangle
fn test_2d_circumsphere() {
    let vertices = vec![
        vertex!([0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0]; data = 2).unwrap(),
    ];

    let test_points = test_points!(
        [0.5, 0.5] => "circumcenter_region",
        [0.1, 0.1] => "clearly_inside",
        [0.9, 0.9] => "inside_circumcircle",
        [2.0, 2.0] => "far_outside",
        [0.0, 0.0] => "vertex_origin",
        [0.5, 0.0] => "edge_midpoint",
        [0.25, 0.25] => "inside_triangle",
        [FRAC_1_SQRT_2, 0.0] => "inside_on_axis", // x(x-1) < 0
        [1e-15, 1e-15] => "numerical_precision", // test floating point precision issues
    );

    test_output!("2D", &vertices, test_points);
}

/// Generic function to test circumsphere methods for any dimension
fn test_circumsphere_generic<const D: usize>(
    dimension_name: &str,
    vertices: &[Vertex<i32, D>],
    test_points: Vec<([f64; D], &str)>,
) {
    println!("Testing {dimension_name} circumsphere methods");
    println!("=============================================");

    // Print vertices
    println!("{dimension_name} vertices:");
    for (i, vertex) in vertices.iter().enumerate() {
        let coords = *vertex.point().coords();
        println!("  v{i}: {coords:?}");
    }
    println!();

    // Calculate circumcenter and circumradius
    let vertex_points: Vec<Point<D>> = vertices.iter().map(Point::from).collect();
    match (circumcenter(&vertex_points), circumradius(&vertex_points)) {
        (Ok(center), Ok(radius)) => {
            println!("Circumcenter: {:?}", center.to_array());
            println!("Circumradius: {radius:.6}");
            println!();

            for (coords, description) in test_points {
                test_point_generic(vertices, coords, description, &center.to_array(), radius);
            }
        }
        (Err(e), _) => panic!("Error calculating circumcenter: {e}"),
        (_, Err(e)) => panic!("Error calculating circumradius: {e}"),
    }

    println!("{dimension_name} circumsphere testing completed.\n");
}

/// Generic function to test a single point against circumsphere methods
fn test_point_generic<const D: usize>(
    vertices: &[Vertex<i32, D>],
    coords: [f64; D],
    description: &str,
    center: &[f64; D],
    radius: f64,
) {
    let test_vertex: Vertex<i32, D> = vertex!(coords; data = 99).unwrap();

    let vertex_points: Vec<Point<D>> = vertices.iter().map(Point::from).collect();
    let result_insphere = insphere(&vertex_points, Point::from(&test_vertex));
    let result_distance = insphere_distance(&vertex_points, Point::from(&test_vertex));
    let result_lifted = insphere_lifted(&vertex_points, Point::from(&test_vertex));
    assert_unit_sphere_geometry(center, radius);
    assert_unit_sphere_methods(&vertex_points, coords);

    // Calculate actual distance to center
    let distance_to_center = distance(center, &coords);

    println!("Point {description} {coords:?}:");
    println!("  Distance to center: {distance_to_center:.6}");
    println!("  Expected inside: {}", distance_to_center <= radius);
    print_result!("determinant-based", &result_insphere);
    print_result!("distance-based", &result_distance);
    print_result!("matrix-based", &result_lifted);

    // Check agreement between methods
    let methods_agree =
        if let (Ok(r1), Ok(r2), Ok(r3)) = (&result_insphere, &result_distance, &result_lifted) {
            r1 == r2 && r2 == r3
        } else {
            false
        };

    if methods_agree {
        println!("  ✓ All methods agree");
    } else {
        println!("  ⚠ Methods disagree");
    }
    println!();
}

/// Test 3D circumsphere methods with a tetrahedron
fn test_3d_circumsphere() {
    // Create a unit tetrahedron: (0,0,0), (1,0,0), (0,1,0), (0,0,1)
    let vertices = vec![
        vertex!([0.0, 0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0, 0.0]; data = 2).unwrap(),
        vertex!([0.0, 0.0, 1.0]; data = 3).unwrap(),
    ];

    let test_points = test_points!(
        [0.5, 0.5, 0.5] => "circumcenter_region",
        [0.1, 0.1, 0.1] => "clearly_inside",
        [0.9, 0.9, 0.9] => "inside_circumsphere",
        [2.0, 2.0, 2.0] => "far_outside",
        [0.0, 0.0, 0.0] => "vertex_origin",
        [0.25, 0.25, 0.0] => "face_center",
        [0.2, 0.2, 0.2] => "inside_tetrahedron",
    );

    test_output!("3D (tetrahedron)", &vertices, test_points);
}

/// Test 4D circumsphere methods with a 4-simplex
fn test_4d_circumsphere() {
    // Create a unit 4-simplex: vertices at origin and unit vectors along each axis
    let vertices = vec![
        vertex!([0.0, 0.0, 0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0]; data = 2).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0]; data = 3).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0]; data = 4).unwrap(),
    ];

    let test_points = test_points!(
        [0.5, 0.5, 0.5, 0.5] => "circumcenter",
        [0.1, 0.1, 0.1, 0.1] => "clearly_inside",
        [0.9, 0.9, 0.9, 0.9] => "inside_circumsphere",
        [2.0, 2.0, 2.0, 2.0] => "far_outside",
        [0.0, 0.0, 0.0, 0.0] => "vertex_origin",
        [0.25, 0.0, 0.0, 0.0] => "axis_point",
        [0.2, 0.2, 0.2, 0.2] => "inside_simplex",
    );

    test_output!("4D (4-simplex)", &vertices, test_points);
}

/// Run all orientation tests for 2D, 3D, and 4D
fn test_all_orientations() {
    println!("=============================================");
    println!("Testing 2D, 3D, and 4D simplex orientations");
    println!("=============================================");
    test_simplex_orientation();
    println!("Orientation tests completed\n");
}

/// Test and compare both 4D circumsphere containment methods
fn test_4d_circumsphere_methods() {
    println!("=============================================");
    println!("Testing 4D circumsphere containment methods:");
    println!("  circumsphere_contains_vertex vs circumsphere_contains_vertex_matrix");
    println!("=============================================");

    // Create a unit 4-simplex: vertices at origin and unit vectors along each axis
    let vertices: Vec<Vertex<i32, 4>> = vec![
        vertex!([0.0, 0.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0]; data = 2).unwrap(),
    ];

    // Calculate circumcenter and circumradius for reference
    let vertex_points: Vec<Point<4>> = vertices.iter().map(Point::from).collect();
    match circumcenter(&vertex_points) {
        Ok(center) => {
            println!("Circumcenter: {:?}", center.to_array());
            match circumradius(&vertex_points) {
                Ok(radius) => {
                    println!("Circumradius: {radius}");
                    println!();

                    // Test various points
                    let test_points = vec![
                        ([0.5, 0.5, 0.5, 0.5], "circumcenter"),
                        ([0.1, 0.1, 0.1, 0.1], "clearly_inside"),
                        ([0.9, 0.9, 0.9, 0.9], "inside_circumsphere"),
                        ([10.0, 10.0, 10.0, 10.0], "far_outside"),
                        ([0.0, 0.0, 0.0, 0.0], "origin"),
                        ([0.25, 0.0, 0.0, 0.0], "axis_point"),
                        ([0.5, 0.5, 0.0, 0.0], "equidistant"),
                    ];

                    for (coords, description) in test_points {
                        test_point_generic(
                            vertices.as_slice(),
                            coords,
                            description,
                            &center.to_array(),
                            radius,
                        );
                    }
                }
                Err(e) => panic!("Error calculating circumradius: {e}"),
            }
        }
        Err(e) => panic!("Error calculating circumcenter: {e}"),
    }

    println!("4D method comparison completed.\n");
}

#[expect(
    clippy::too_many_lines,
    reason = "Intentional verbose debug harness; kept as a single flow for manual inspection"
)]
fn test_circumsphere_containment() {
    println!("Testing circumsphere containment:");
    println!("  determinant-based (insphere) vs distance-based (insphere_distance)");
    println!("=============================================");

    // Define the five vertices of a unit 4-simplex
    // This creates a 4D simplex with vertices at the origin and unit vectors
    // along each coordinate axis. The circumcenter is at [0.5, 0.5, 0.5, 0.5] and
    // the circumradius is √4/2 = 1.0.
    let vertices: [Vertex<i32, 4>; 5] = [
        vertex!([0.0, 0.0, 0.0, 0.0]; data = 0).unwrap(), // Origin
        vertex!([1.0, 0.0, 0.0, 0.0]; data = 1).unwrap(), // Unit vector along x-axis
        vertex!([0.0, 1.0, 0.0, 0.0]; data = 2).unwrap(), // Unit vector along y-axis
        vertex!([0.0, 0.0, 1.0, 0.0]; data = 3).unwrap(), // Unit vector along z-axis
        vertex!([0.0, 0.0, 0.0, 1.0]; data = 4).unwrap(), // Unit vector along w-axis
    ];

    println!("4D simplex vertices:");
    for (i, vertex) in vertices.iter().enumerate() {
        let coords = *vertex.point().coords();
        println!(
            "  v{}: [{}, {}, {}, {}]",
            i, coords[0], coords[1], coords[2], coords[3]
        );
    }
    println!();

    // Interior queries plus the defining origin on the sphere boundary.
    let test_points_inside: [Vertex<i32, 4>; 5] = [
        vertex!([0.25, 0.25, 0.25, 0.25]; data = 10).unwrap(),
        vertex!([0.1, 0.1, 0.1, 0.1]; data = 11).unwrap(),
        vertex!([0.2, 0.2, 0.2, 0.2]; data = 12).unwrap(),
        vertex!([0.3, 0.2, 0.1, 0.0]; data = 13).unwrap(),
        vertex!([0.0, 0.0, 0.0, 0.0]; data = 14).unwrap(), // Defining vertex: exactly on the sphere
    ];

    // Calculate circumcenter and circumradius for testing
    let vertex_points: Vec<Point<4>> = vertices.iter().map(Point::from).collect();
    let (Ok(center), Ok(radius)) = (circumcenter(&vertex_points), circumradius(&vertex_points))
    else {
        panic!("Error calculating circumcenter or circumradius");
    };

    println!("Testing interior points and the defining origin:");
    for point in test_points_inside {
        let coords = *point.point().coords();
        test_point_generic(&vertices, coords, "inside", &center.to_array(), radius);
    }
    println!();

    // Retain this mixed original fixture: [0.8;4] has power approximately -0.64
    // (inside), [1;4] has power 0, and the remaining points are outside.
    let mixed_test_points: [Vertex<i32, 4>; 6] = [
        vertex!([2.0, 2.0, 2.0, 2.0]; data = 20).unwrap(),
        vertex!([1.0, 1.0, 1.0, 1.0]; data = 21).unwrap(), // boundary
        vertex!([0.8, 0.8, 0.8, 0.8]; data = 22).unwrap(),
        vertex!([1.5, 0.0, 0.0, 0.0]; data = 23).unwrap(),
        vertex!([0.0, 1.5, 0.0, 0.0]; data = 24).unwrap(),
        vertex!([0.0, 0.0, 1.5, 0.0]; data = 25).unwrap(),
    ];

    println!("Testing mixed inside, boundary and outside points:");
    for (i, point) in mixed_test_points.iter().enumerate() {
        let vertex_points: Vec<Point<4>> = vertices.iter().map(Point::from).collect();
        assert_unit_sphere_methods(&vertex_points, *point.point().coords());
        let result_determinant = insphere(&vertex_points, Point::from(point));
        let result_distance = insphere_distance(&vertex_points, Point::from(point));
        let coords = *point.point().coords();
        println!(
            "  Point {}: [{}, {}, {}, {}] -> Det: {}, Dist: {}",
            i,
            coords[0],
            coords[1],
            coords[2],
            coords[3],
            match result_determinant {
                Ok(InSphere::INSIDE) => "INSIDE",
                Ok(InSphere::BOUNDARY) => "BOUNDARY",
                Ok(InSphere::OUTSIDE) => "OUTSIDE",
                Err(_) => "ERROR",
            },
            match result_distance {
                Ok(InSphere::INSIDE) => "INSIDE",
                Ok(InSphere::BOUNDARY) => "BOUNDARY",
                Ok(InSphere::OUTSIDE) => "OUTSIDE",
                Err(_) => "ERROR",
            }
        );
    }
    println!();

    // Test edge cases - points on the simplex vertices themselves
    // These should be on the boundary of the circumsphere (distance = radius)
    println!("Testing the simplex vertices themselves:");
    for (i, vertex) in vertices.iter().enumerate() {
        let vertex_points: Vec<Point<4>> = vertices.iter().map(Point::from).collect();
        assert_unit_sphere_methods(&vertex_points, *vertex.point().coords());
        let result = insphere(&vertex_points, Point::from(vertex));
        let coords = *vertex.point().coords();
        println!(
            "  Vertex {}: [{}, {}, {}, {}] -> {}",
            i,
            coords[0],
            coords[1],
            coords[2],
            coords[3],
            match result {
                Ok(InSphere::INSIDE) => "INSIDE",
                Ok(InSphere::BOUNDARY) => "BOUNDARY",
                Ok(InSphere::OUTSIDE) => "OUTSIDE",
                Err(_) => "ERROR",
            }
        );
    }
    println!();

    // Simplex edge/face/interior points are strictly inside its circumsphere.
    // The simplex boundary and its circumsphere are different geometric sets.
    let boundary_points: [Vertex<i32, 4>; 5] = [
        vertex!([0.5, 0.5, 0.0, 0.0]; data = 30).unwrap(),
        vertex!([0.5, 0.0, 0.5, 0.0]; data = 31).unwrap(),
        vertex!([0.0, 0.5, 0.5, 0.0]; data = 32).unwrap(),
        vertex!([0.33, 0.33, 0.33, 0.01]; data = 33).unwrap(),
        vertex!([0.25, 0.25, 0.25, 0.25]; data = 34).unwrap(),
    ];

    println!("Testing boundary/edge points:");
    for (i, point) in boundary_points.iter().enumerate() {
        let vertex_points: Vec<Point<4>> = vertices.iter().map(Point::from).collect();
        assert_unit_sphere_methods(&vertex_points, *point.point().coords());
        let result = insphere(&vertex_points, Point::from(point));
        let coords = *point.point().coords();
        println!(
            "  Point {}: [{}, {}, {}, {}] -> {}",
            i,
            coords[0],
            coords[1],
            coords[2],
            coords[3],
            match result {
                Ok(InSphere::INSIDE) => "INSIDE",
                Ok(InSphere::BOUNDARY) => "BOUNDARY",
                Ok(InSphere::OUTSIDE) => "OUTSIDE",
                Err(_) => "ERROR",
            }
        );
    }
}

fn test_simplex_orientation() {
    println!("\n=============================================");
    println!("Testing simplex orientation:");
    println!("=============================================");

    // Create vertices for testing
    let vertices = create_unit_4d_simplex();

    // Test the original 4D simplex's orientation
    let vertex_points: Vec<Point<4>> = vertices.iter().map(Point::from).collect();
    let orientation_original = simplex_orientation(&vertex_points);
    assert_matches!(&orientation_original, Ok(Orientation::POSITIVE));
    println!(
        "Original 4D simplex orientation: {}",
        match orientation_original {
            Ok(Orientation::POSITIVE) => "POSITIVE",
            Ok(Orientation::NEGATIVE) => "NEGATIVE",
            Ok(Orientation::DEGENERATE) => "DEGENERATE",
            Err(_) => "ERROR",
        }
    );

    // Create a negatively oriented 4D simplex by swapping two vertices
    let vertices_negative = create_negative_4d_simplex();

    let vertex_points_negative: Vec<Point<4>> = vertices_negative.iter().map(Point::from).collect();
    let orientation_negative = simplex_orientation(&vertex_points_negative);
    assert_matches!(&orientation_negative, Ok(Orientation::NEGATIVE));
    println!(
        "Negatively oriented 4D simplex: {}",
        match orientation_negative {
            Ok(Orientation::POSITIVE) => "POSITIVE",
            Ok(Orientation::NEGATIVE) => "NEGATIVE",
            Ok(Orientation::DEGENERATE) => "DEGENERATE",
            Err(_) => "ERROR",
        }
    );

    // Test 3D orientation (tetrahedron) for comparison
    let tetrahedron_vertices: [Vertex<i32, 3>; 4] = [
        vertex!([0.0, 0.0, 0.0]; data = 0).unwrap(), // Origin
        vertex!([1.0, 0.0, 0.0]; data = 1).unwrap(), // Unit vector along x-axis
        vertex!([0.0, 1.0, 0.0]; data = 2).unwrap(), // Unit vector along y-axis
        vertex!([0.0, 0.0, 1.0]; data = 3).unwrap(), // Unit vector along z-axis
    ];

    let tetrahedron_points: Vec<Point<3>> = tetrahedron_vertices.iter().map(Point::from).collect();
    let orientation_3d = simplex_orientation(&tetrahedron_points);
    // The homogeneous matrix [coordinates, 1] has determinant (-1)^D
    // for the ordered right simplex 0,e_1,...,e_D.
    assert_matches!(&orientation_3d, Ok(Orientation::NEGATIVE));
    println!(
        "3D tetrahedron orientation: {}",
        match orientation_3d {
            Ok(Orientation::POSITIVE) => "POSITIVE",
            Ok(Orientation::NEGATIVE) => "NEGATIVE",
            Ok(Orientation::DEGENERATE) => "DEGENERATE",
            Err(_) => "ERROR",
        }
    );

    // Test 2D orientation (triangle)
    let triangle_vertices: [Vertex<i32, 2>; 3] = [
        vertex!([0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0]; data = 2).unwrap(),
    ];

    let triangle_points: Vec<Point<2>> = triangle_vertices.iter().map(Point::from).collect();
    let orientation_2d = simplex_orientation(&triangle_points);
    assert_matches!(&orientation_2d, Ok(Orientation::POSITIVE));
    println!(
        "2D triangle orientation: {}",
        match orientation_2d {
            Ok(Orientation::POSITIVE) => "POSITIVE",
            Ok(Orientation::NEGATIVE) => "NEGATIVE",
            Ok(Orientation::DEGENERATE) => "DEGENERATE",
            Err(_) => "ERROR",
        }
    );

    // Test 2D orientation with reversed vertex order
    let triangle_vertices_reversed: [Vertex<i32, 2>; 3] = [
        vertex!([0.0, 0.0]; data = 0).unwrap(),
        vertex!([0.0, 1.0]; data = 2).unwrap(), // Swapped order
        vertex!([1.0, 0.0]; data = 1).unwrap(), // Swapped order
    ];

    let triangle_points_reversed: Vec<Point<2>> =
        triangle_vertices_reversed.iter().map(Point::from).collect();
    let orientation_2d_reversed = simplex_orientation(&triangle_points_reversed);
    assert_matches!(&orientation_2d_reversed, Ok(Orientation::NEGATIVE));
    println!(
        "2D triangle (reversed order): {}",
        match orientation_2d_reversed {
            Ok(Orientation::POSITIVE) => "POSITIVE",
            Ok(Orientation::NEGATIVE) => "NEGATIVE",
            Ok(Orientation::DEGENERATE) => "DEGENERATE",
            Err(_) => "ERROR",
        }
    );

    // Test degenerate case (collinear points in 2D)
    let collinear_vertices: [Vertex<i32, 2>; 3] = [
        vertex!([0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0]; data = 1).unwrap(),
        vertex!([2.0, 0.0]; data = 2).unwrap(), // Collinear point
    ];

    let collinear_points: Vec<Point<2>> = collinear_vertices.iter().map(Point::from).collect();
    let orientation_collinear = simplex_orientation(&collinear_points);
    assert_matches!(&orientation_collinear, Ok(Orientation::DEGENERATE));
    println!(
        "Collinear 2D points: {}",
        match orientation_collinear {
            Ok(Orientation::POSITIVE) => "POSITIVE",
            Ok(Orientation::NEGATIVE) => "NEGATIVE",
            Ok(Orientation::DEGENERATE) => "DEGENERATE",
            Err(_) => "ERROR",
        }
    );
}

fn create_unit_4d_simplex() -> [Vertex<i32, 4>; 5] {
    [
        vertex!([0.0, 0.0, 0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0]; data = 2).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0]; data = 3).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0]; data = 4).unwrap(),
    ]
}

fn create_negative_4d_simplex() -> [Vertex<i32, 4>; 5] {
    [
        vertex!([0.0, 0.0, 0.0, 0.0]; data = 0).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0]; data = 2).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0]; data = 3).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0]; data = 4).unwrap(),
    ]
}

fn demonstrate_orientation_impact_on_circumsphere() {
    println!("\n--- Impact of orientation on circumsphere testing ---");

    // Create vertices for testing
    let vertices = create_unit_4d_simplex();
    let vertices_negative = create_negative_4d_simplex();

    let test_point: Vertex<i32, 4> = vertex!([0.25, 0.25, 0.25, 0.25]; data = 100).unwrap();

    let vertex_points: Vec<Point<4>> = vertices.iter().map(Point::from).collect();
    let vertex_points_negative: Vec<Point<4>> = vertices_negative.iter().map(Point::from).collect();
    let inside_positive = insphere(&vertex_points, Point::from(&test_point));
    let inside_negative = insphere(&vertex_points_negative, Point::from(&test_point));
    assert_matches!(&inside_positive, Ok(InSphere::INSIDE));
    assert_matches!(&inside_negative, Ok(InSphere::INSIDE));

    println!(
        "Point [0.25, 0.25, 0.25, 0.25] in positive 4D simplex: {}",
        match inside_positive {
            Ok(InSphere::INSIDE) => "INSIDE",
            Ok(InSphere::BOUNDARY) => "BOUNDARY",
            Ok(InSphere::OUTSIDE) => "OUTSIDE",
            Err(_) => "ERROR",
        }
    );
    println!(
        "Point [0.25, 0.25, 0.25, 0.25] in negative 4D simplex: {}",
        match inside_negative {
            Ok(InSphere::INSIDE) => "INSIDE",
            Ok(InSphere::BOUNDARY) => "BOUNDARY",
            Ok(InSphere::OUTSIDE) => "OUTSIDE",
            Err(_) => "ERROR",
        }
    );

    println!("\nNote: The insphere function automatically handles");
    println!("      orientation by calling simplex_orientation internally.");
    println!("      Both results should be the same regardless of vertex ordering!");

    println!("\nTest completed!");
}

fn test_3d_simplex_analysis() {
    println!("\n=============================================");
    println!("3D Simplex Analysis for Test Debugging");
    println!("=============================================");

    let simplex_vertices_3d = create_3d_test_simplex();

    let simplex_points_3d: Vec<Point<3>> = simplex_vertices_3d.iter().map(Point::from).collect();
    match circumcenter(&simplex_points_3d) {
        Ok(circumcenter_3d) => match circumradius(&simplex_points_3d) {
            Ok(circumradius_3d) => {
                print_3d_simplex_info(&circumcenter_3d, circumradius_3d);
                test_point_against_3d_simplex(
                    &simplex_vertices_3d,
                    &circumcenter_3d,
                    circumradius_3d,
                );
            }
            Err(e) => panic!("Error calculating circumradius: {e}"),
        },
        Err(e) => panic!("Error calculating circumcenter: {e}"),
    }
}

fn create_3d_test_simplex() -> Vec<Vertex<i32, 3>> {
    let vertex1_3d: Vertex<i32, 3> = vertex!([0.0, 0.0, 0.0]; data = 1).unwrap();
    let vertex2_3d = vertex!([1.0, 0.0, 0.0]; data = 1).unwrap();
    let vertex3_3d = vertex!([0.0, 1.0, 0.0]; data = 1).unwrap();
    let vertex4_3d = vertex!([0.0, 0.0, 1.0]; data = 2).unwrap();
    vec![vertex1_3d, vertex2_3d, vertex3_3d, vertex4_3d]
}

fn print_3d_simplex_info(circumcenter_3d: &Point<3>, circumradius_3d: f64) {
    assert_unit_sphere_geometry(circumcenter_3d.coords(), circumradius_3d);
    println!("3D Simplex vertices:");
    println!("  v1: (0, 0, 0)");
    println!("  v2: (1, 0, 0)");
    println!("  v3: (0, 1, 0)");
    println!("  v4: (0, 0, 1)");
    println!();
    println!("Circumcenter: {:?}", circumcenter_3d.to_array());
    println!("Circumradius: {circumradius_3d:.6}");
    println!();
}

fn test_point_against_3d_simplex(
    simplex_vertices_3d: &[Vertex<i32, 3>],
    circumcenter_3d: &Point<3>,
    circumradius_3d: f64,
) {
    // Test the point [0.9, 0.9, 0.9]
    let test_vertex_3d = vertex!([0.9, 0.9, 0.9]; data = 3).unwrap();

    // Calculate distance from circumcenter to test point
    let distance_to_test_3d = distance(&circumcenter_3d.to_array(), &[0.9, 0.9, 0.9]);

    println!("Test point [0.9, 0.9, 0.9]:");
    println!("  Distance from circumcenter: {distance_to_test_3d:.6}");
    println!("  Circumradius: {circumradius_3d:.6}");
    println!(
        "  Inside circumsphere: {}",
        (distance_to_test_3d - circumradius_3d).abs() < f64::EPSILON
            || distance_to_test_3d < circumradius_3d
    );
    println!();

    // Test both methods
    test_circumsphere_methods(simplex_vertices_3d, test_vertex_3d);
    test_boundary_vertex_case(simplex_vertices_3d);
}

fn test_circumsphere_methods(simplex_vertices: &[Vertex<i32, 3>], test_vertex: Vertex<i32, 3>) {
    let simplex_points: Vec<Point<3>> = simplex_vertices.iter().map(Point::from).collect();
    assert_unit_sphere_methods(&simplex_points, *test_vertex.point().coords());
    match insphere(&simplex_points, Point::from(&test_vertex)) {
        Ok(standard_method_3d) => match insphere_lifted(&simplex_points, Point::from(&test_vertex))
        {
            Ok(matrix_method_3d) => {
                println!("Determinant-based method result: {standard_method_3d:?}");
                println!("Matrix-based method result: {matrix_method_3d:?}");
            }
            Err(e) => panic!("Matrix method error: {e}"),
        },
        Err(e) => panic!("Standard method error: {e}"),
    }
}

fn test_boundary_vertex_case(simplex_vertices: &[Vertex<i32, 3>]) {
    println!();
    println!("Testing boundary vertex (vertex1):");
    let vertex1 = simplex_vertices[0];
    assert_eq!(
        unit_sphere_classification(vertex1.point().coords()),
        InSphere::BOUNDARY
    );
    let simplex_points: Vec<Point<3>> = simplex_vertices.iter().map(Point::from).collect();
    assert_unit_sphere_methods(&simplex_points, *vertex1.point().coords());
    match insphere(&simplex_points, Point::from(&vertex1)) {
        Ok(standard_vertex) => match insphere_lifted(&simplex_points, Point::from(&vertex1)) {
            Ok(matrix_vertex) => {
                println!("Determinant-based method for vertex1: {standard_vertex:?}");
                println!("Matrix-based method for vertex1: {matrix_vertex:?}");
            }
            Err(e) => panic!("Matrix method error for vertex1: {e}"),
        },
        Err(e) => {
            println!("Standard method error for vertex1: {e}");
        }
    }
}

// Type alias to simplify complex return type
type Setup3DResult = (Vec<Vertex<i32, 3>>, [f64; 3], Vertex<i32, 3>);

/// Set up the 3D test matrix data
fn setup_3d_matrix_test() -> Setup3DResult {
    println!("\n=============================================");
    println!("3D Matrix Method Analysis - Step by Step");
    println!("=============================================");

    // Create the 3D simplex: vertices at (0,0,0), (1,0,0), (0,1,0), (0,0,1)
    let vertex1: Vertex<i32, 3> = vertex!([0.0, 0.0, 0.0]; data = 1).unwrap();
    let vertex2 = vertex!([1.0, 0.0, 0.0]; data = 1).unwrap();
    let vertex3 = vertex!([0.0, 1.0, 0.0]; data = 1).unwrap();
    let vertex4 = vertex!([0.0, 0.0, 1.0]; data = 2).unwrap();
    let simplex_vertices = vec![vertex1, vertex2, vertex3, vertex4];

    println!("3D Simplex vertices:");
    println!("  v0: (0, 0, 0)");
    println!("  v1: (1, 0, 0)");
    println!("  v2: (0, 1, 0)");
    println!("  v3: (0, 0, 1)");
    println!();

    // Test point
    let test_point = [0.9, 0.9, 0.9];
    let test_vertex = vertex!(test_point; data = 3).unwrap();

    // Get reference vertex (first vertex)
    let ref_coords = [0.0, 0.0, 0.0];
    println!("Reference vertex (v0): {ref_coords:?}");
    println!();

    (simplex_vertices, test_point, test_vertex)
}

/// Build and analyze the matrix for the 3D test
fn build_and_analyze_matrix(simplex_vertices: &[Vertex<i32, 3>]) -> (f64, bool) {
    // Manually build the matrix as in the matrix method
    let mut matrix = Matrix::<4>::zero(); // D+1 x D+1 for D=3

    println!("Building matrix rows:");

    // Row 0: v1 - v0 = (1,0,0) - (0,0,0) = (1,0,0), ||v1-v0||² = 1
    let v1_rel = [1.0, 0.0, 0.0];
    let v1_norm2 = 1.0;
    matrix_set(&mut matrix, 0, 0, v1_rel[0]);
    matrix_set(&mut matrix, 0, 1, v1_rel[1]);
    matrix_set(&mut matrix, 0, 2, v1_rel[2]);
    matrix_set(&mut matrix, 0, 3, v1_norm2);
    println!(
        "  Row 0 (v1-v0): [{}, {}, {}, {}]",
        v1_rel[0], v1_rel[1], v1_rel[2], v1_norm2
    );

    // Row 1: v2 - v0 = (0,1,0) - (0,0,0) = (0,1,0), ||v2-v0||² = 1
    let v2_rel = [0.0, 1.0, 0.0];
    let v2_norm2 = 1.0;
    matrix_set(&mut matrix, 1, 0, v2_rel[0]);
    matrix_set(&mut matrix, 1, 1, v2_rel[1]);
    matrix_set(&mut matrix, 1, 2, v2_rel[2]);
    matrix_set(&mut matrix, 1, 3, v2_norm2);
    println!(
        "  Row 1 (v2-v0): [{}, {}, {}, {}]",
        v2_rel[0], v2_rel[1], v2_rel[2], v2_norm2
    );

    // Row 2: v3 - v0 = (0,0,1) - (0,0,0) = (0,0,1), ||v3-v0||² = 1
    let v3_rel = [0.0, 0.0, 1.0];
    let v3_norm2 = 1.0;
    matrix_set(&mut matrix, 2, 0, v3_rel[0]);
    matrix_set(&mut matrix, 2, 1, v3_rel[1]);
    matrix_set(&mut matrix, 2, 2, v3_rel[2]);
    matrix_set(&mut matrix, 2, 3, v3_norm2);
    println!(
        "  Row 2 (v3-v0): [{}, {}, {}, {}]",
        v3_rel[0], v3_rel[1], v3_rel[2], v3_norm2
    );

    // Row 3: test_point - v0 = (0.9,0.9,0.9) - (0,0,0) = (0.9,0.9,0.9), ||test-v0||² = 0.9² + 0.9² + 0.9² = 2.43
    let test_rel = [0.9, 0.9, 0.9];
    let test_norm2 = Vector::try_new(test_rel)
        .expect("finite displacement")
        .norm_squared()
        .expect("finite squared distance");
    matrix_set(&mut matrix, 3, 0, test_rel[0]);
    matrix_set(&mut matrix, 3, 1, test_rel[1]);
    matrix_set(&mut matrix, 3, 2, test_rel[2]);
    matrix_set(&mut matrix, 3, 3, test_norm2);
    println!(
        "  Row 3 (test-v0): [{}, {}, {}, {}]",
        test_rel[0], test_rel[1], test_rel[2], test_norm2
    );

    println!();
    println!("Matrix:");
    for i in 0..4 {
        println!(
            "  [{:5.1}, {:5.1}, {:5.1}, {:5.1}]",
            matrix_get(&matrix, i, 0),
            matrix_get(&matrix, i, 1),
            matrix_get(&matrix, i, 2),
            matrix_get(&matrix, i, 3)
        );
    }

    let det = matrix
        .det()
        .expect("manual in-sphere matrix determinant should be finite");
    println!();
    println!("Determinant: {det:.6}");
    // Eliminating the identity block gives q^2 - sum(q), approximately
    // 3*(0.81-0.9) = -0.27 for the stored binary64 coordinates.
    assert!((det + 0.27).abs() < 1e-12);

    // Check simplex orientation and return determinant and matrix result
    let simplex_points: Vec<Point<3>> = simplex_vertices.iter().map(Point::from).collect();
    match simplex_orientation(&simplex_points) {
        Ok(is_positive_orientation) => {
            let is_positive = matches!(is_positive_orientation, Orientation::POSITIVE);
            println!(
                "Simplex orientation: {} (positive: {})",
                if is_positive { "POSITIVE" } else { "NEGATIVE" },
                is_positive
            );

            // Apply the sign interpretation from the matrix method
            let eps = 1e-12;
            let matrix_result = if det.abs() <= eps {
                // boundary; treat as inside for comparison, or print explicitly
                true
            } else if is_positive {
                det > 0.0 // This relative 4x4 matrix has the same sign as the 3D homogeneous orientation inside.
            } else {
                det < 0.0
            };

            println!(
                "Matrix method interpretation: det {} 0.0 means {}",
                if det < 0.0 { "<" } else { ">" },
                if matrix_result { "INSIDE" } else { "OUTSIDE" }
            );
            println!(
                "Matrix method result: {}",
                if matrix_result { "INSIDE" } else { "OUTSIDE" }
            );

            (det, matrix_result)
        }
        Err(e) => {
            println!("Error determining simplex orientation: {e}");
            (det, false)
        }
    }
}

/// Compare methods with geometry for the 3D test
fn compare_methods_with_geometry(
    simplex_vertices: &[Vertex<i32, 3>],
    test_point: [f64; 3],
    test_vertex: Vertex<i32, 3>,
) -> Option<(f64, f64, bool, InSphere, InSphere)> {
    let simplex_points: Vec<Point<3>> = simplex_vertices.iter().map(Point::from).collect();
    match circumcenter(&simplex_points) {
        Ok(circumcenter) => {
            match circumradius(&simplex_points) {
                Ok(circumradius) => {
                    let distance_to_test = distance(&circumcenter.to_array(), &test_point);

                    println!();
                    println!("Geometric verification:");
                    println!("  Circumcenter: {:?}", circumcenter.to_array());
                    println!("  Circumradius: {circumradius:.6}");
                    println!("  Distance to test point: {distance_to_test:.6}");
                    println!(
                        "  Geometric truth (distance < radius): {}",
                        (distance_to_test - circumradius).abs() < f64::EPSILON
                            || distance_to_test < circumradius
                    );

                    // Compare with both methods
                    match insphere(&simplex_points, Point::from(&test_vertex)) {
                        Ok(standard_result) => {
                            match insphere_lifted(&simplex_points, Point::from(&test_vertex)) {
                                Ok(matrix_method_result) => Some((
                                    distance_to_test,
                                    circumradius,
                                    (distance_to_test - circumradius).abs() < f64::EPSILON
                                        || distance_to_test < circumradius,
                                    standard_result,
                                    matrix_method_result,
                                )),
                                Err(e) => {
                                    println!("Matrix method error: {e}");
                                    None
                                }
                            }
                        }
                        Err(e) => {
                            println!("Standard method error: {e}");
                            None
                        }
                    }
                }
                Err(e) => {
                    println!("Error calculating circumradius: {e}");
                    None
                }
            }
        }
        Err(e) => {
            println!("Error calculating circumcenter: {e}");
            None
        }
    }
}

/// Print the comparison results for the 3D test
fn print_method_comparison_results(
    geometric_truth: bool,
    standard_result: InSphere,
    matrix_method_result: InSphere,
) {
    println!();
    println!("Method comparison:");
    println!("  Standard method: {standard_result:?}");
    println!("  Matrix method: {matrix_method_result:?}");
    println!("  Geometric truth: {geometric_truth}");

    println!();
    let standard_inside = matches!(standard_result, InSphere::INSIDE | InSphere::BOUNDARY);
    if standard_inside == geometric_truth {
        println!("✓ Standard method matches geometric truth");
    } else {
        println!("✗ Standard method disagrees with geometric truth");
    }

    let matrix_inside = matches!(matrix_method_result, InSphere::INSIDE | InSphere::BOUNDARY);
    let matrix_agrees = matrix_inside == geometric_truth;
    let methods_agree = standard_inside == matrix_inside;

    if matrix_agrees {
        println!("✓ Matrix method matches geometric truth");
    } else {
        println!("✗ Matrix method disagrees with geometric truth");
        println!("  NOTE: This disagreement is expected for this simplex geometry");
        println!("        due to the matrix method's inverted sign convention.");
    }

    println!();
    if methods_agree {
        println!("✓ Both methods agree with each other");
    } else {
        println!("⚠ Methods disagree (expected for this matrix formulation)");
        println!("  The matrix method uses coordinates relative to the first ");
        println!("  which produces an inverted sign convention compared to the standard method.");
        println!("  Both methods are mathematically correct but use different interpretations.");
    }
}

/// Main function for 3D matrix analysis - orchestrates all the smaller functions
fn test_3d_matrix_analysis() {
    let (simplex_vertices, test_point, test_vertex) = setup_3d_matrix_test();
    let (_, matrix_inside) = build_and_analyze_matrix(&simplex_vertices);
    assert!(matrix_inside);

    if let Some((
        _distance_to_test,
        _circumradius,
        geometric_truth,
        standard_result,
        matrix_method_result,
    )) = compare_methods_with_geometry(&simplex_vertices, test_point, test_vertex)
    {
        assert!(geometric_truth);
        assert_eq!(standard_result, InSphere::INSIDE);
        assert_eq!(matrix_method_result, InSphere::INSIDE);
        print_method_comparison_results(geometric_truth, standard_result, matrix_method_result);
    } else {
        panic!("the original nondegenerate matrix fixture must evaluate successfully");
    }
}

/// Debug 3D circumsphere properties analysis
fn debug_3d_circumsphere_properties() {
    println!("=== 3D Unit Tetrahedron Analysis ===");

    // Unit tetrahedron: vertices at (0,0,0), (1,0,0), (0,1,0), (0,0,1)
    let vertex1: Vertex<i32, 3> = vertex!([0.0, 0.0, 0.0]; data = 1).unwrap();
    let vertex2 = vertex!([1.0, 0.0, 0.0]; data = 1).unwrap();
    let vertex3 = vertex!([0.0, 1.0, 0.0]; data = 1).unwrap();
    let vertex4 = vertex!([0.0, 0.0, 1.0]; data = 2).unwrap();
    let simplex_vertices = [vertex1, vertex2, vertex3, vertex4];

    let simplex_points: Vec<Point<3>> = simplex_vertices.iter().map(Point::from).collect();
    let center = circumcenter(&simplex_points).unwrap();
    let radius = circumradius(&simplex_points).unwrap();

    println!("Circumcenter: {:?}", center.to_array());
    println!("Circumradius: {radius}");
    assert_unit_sphere_geometry(center.coords(), radius);
    assert_unit_sphere_methods(&simplex_points, [0.9; 3]);

    // Test the point (0.9, 0.9, 0.9)
    let distance_to_center = distance(&center.to_array(), &[0.9, 0.9, 0.9]);
    println!("Point (0.9, 0.9, 0.9) distance to circumcenter: {distance_to_center}");
    println!(
        "Is point inside circumsphere (distance < radius)? {}",
        distance_to_center < radius
    );

    let test_vertex: Vertex<i32, 3> = vertex!([0.9, 0.9, 0.9]; data = 4).unwrap();

    let standard_result = insphere_distance(&simplex_points, Point::from(&test_vertex)).unwrap();
    let matrix_result = insphere_lifted(&simplex_points, Point::from(&test_vertex)).unwrap();

    println!("Standard method result: {standard_result:?}");
    println!("Matrix method result: {matrix_result:?}");
}

/// Debug 4D circumsphere properties analysis
fn debug_4d_circumsphere_properties() {
    println!("\n=== 4D Symmetric Simplex Analysis ===");

    // Cospherical 4D simplex; all vertices have squared norm 4.
    let vertex1: Vertex<(), 4> = vertex!([1.0, 1.0, 1.0, 1.0]).unwrap();
    let vertex2 = vertex!([1.0, -1.0, -1.0, -1.0]).unwrap();
    let vertex3 = vertex!([-1.0, 1.0, -1.0, -1.0]).unwrap();
    let vertex4 = vertex!([-1.0, -1.0, 1.0, -1.0]).unwrap();
    let vertex5 = vertex!([-1.0, -1.0, -1.0, 1.0]).unwrap();
    let simplex_vertices_4d = [vertex1, vertex2, vertex3, vertex4, vertex5];

    let simplex_points_4d: Vec<Point<4>> = simplex_vertices_4d.iter().map(Point::from).collect();
    let center_4d = circumcenter(&simplex_points_4d).unwrap();
    let radius_4d = circumradius(&simplex_points_4d).unwrap();

    println!("4D Circumcenter: {:?}", center_4d.to_array());
    println!("4D Circumradius: {radius_4d}");
    assert!(
        center_4d
            .coords()
            .iter()
            .all(|coordinate| coordinate.abs() < 1e-12)
    );
    assert!((radius_4d - 2.0).abs() < 1e-12);

    // Test the origin (0, 0, 0, 0)
    let distance_to_center_4d = distance(&center_4d.to_array(), &[0.0, 0.0, 0.0, 0.0]);
    println!("Origin distance to circumcenter: {distance_to_center_4d}");
    println!(
        "Is origin inside circumsphere (distance < radius)? {}",
        distance_to_center_4d < radius_4d
    );

    let origin_vertex: Vertex<(), 4> = vertex!([0.0, 0.0, 0.0, 0.0]).unwrap();

    let standard_result_4d =
        insphere_distance(&simplex_points_4d, Point::from(&origin_vertex)).unwrap();
    let matrix_result_4d =
        insphere_lifted(&simplex_points_4d, Point::from(&origin_vertex)).unwrap();

    assert_eq!(standard_result_4d, InSphere::INSIDE);
    assert_eq!(matrix_result_4d, InSphere::INSIDE);
    println!("Standard method result for origin: {standard_result_4d:?}");
    println!("Matrix method result for origin: {matrix_result_4d:?}");
}

/// Compare results between standard and matrix methods
fn compare_circumsphere_methods() {
    println!("\n=== Comparing Circumsphere Methods ===");

    // Compare results between standard and matrix methods
    let vertex1: Vertex<(), 2> = vertex!([0.0, 0.0]).unwrap();
    let vertex2 = vertex!([1.0, 0.0]).unwrap();
    let vertex3 = vertex!([0.0, 1.0]).unwrap();
    let simplex_vertices = [vertex1, vertex2, vertex3];

    // Test various points
    let test_points = [
        Point::try_new([0.1, 0.1]).expect("finite point coordinates"), // Should be inside
        Point::try_new([0.5, 0.5]).expect("finite point coordinates"), // Circumcenter region
        Point::try_new([10.0, 10.0]).expect("finite point coordinates"), // Far outside
        Point::try_new([0.25, 0.25]).expect("finite point coordinates"), // Inside
        Point::try_new([2.0, 2.0]).expect("finite point coordinates"), // Outside
    ];

    for (i, point) in test_points.iter().enumerate() {
        let test_vertex: Vertex<(), 2> = vertex!(point.to_array()).unwrap();
        let simplex_points: Vec<Point<2>> = simplex_vertices.iter().map(Point::from).collect();

        let standard_result =
            insphere_distance(&simplex_points, Point::from(&test_vertex)).unwrap();
        let matrix_result = insphere_lifted(&simplex_points, Point::from(&test_vertex)).unwrap();
        assert_unit_sphere_methods(&simplex_points, *point.coords());

        println!(
            "Point {i}: {:?} -> Standard: {:?}, Matrix: {:?}",
            point.to_array(),
            standard_result,
            matrix_result
        );
    }
}

/// Test a single specific 2D point against triangle circumsphere
fn test_single_2d_point() {
    println!("Testing single 2D point against triangle circumsphere");
    println!("=====================================================");

    // Create a unit triangle: (0,0), (1,0), (0,1)
    let vertices = vec![
        vertex!([0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0]; data = 2).unwrap(),
    ];

    // Calculate circumcenter and circumradius
    let vertex_points: Vec<Point<2>> = vertices.iter().map(Point::from).collect();
    match (circumcenter(&vertex_points), circumradius(&vertex_points)) {
        (Ok(center), Ok(radius)) => {
            println!("Triangle vertices:");
            for (i, vertex) in vertices.iter().enumerate() {
                let coords = *vertex.point().coords();
                println!("  v{i}: {coords:?}");
            }
            println!();
            println!("Circumcenter: {:?}", center.to_array());
            println!("Circumradius: {radius:.6}");
            println!();

            // Test a specific interesting point: (0.3, 0.3) - should be inside
            test_point_generic(
                &vertices,
                [0.3, 0.3],
                "test_point",
                &center.to_array(),
                radius,
            );
        }
        (Err(e), _) => panic!("Error calculating circumcenter: {e}"),
        (_, Err(e)) => panic!("Error calculating circumradius: {e}"),
    }

    println!("Single 2D point test completed.\n");
}

/// Test a single specific 3D point against tetrahedron circumsphere
fn test_single_3d_point() {
    println!("Testing single 3D point against tetrahedron circumsphere");
    println!("========================================================");

    // Create a unit tetrahedron: (0,0,0), (1,0,0), (0,1,0), (0,0,1)
    let vertices = vec![
        vertex!([0.0, 0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0, 0.0]; data = 2).unwrap(),
        vertex!([0.0, 0.0, 1.0]; data = 3).unwrap(),
    ];

    // Calculate circumcenter and circumradius
    let vertex_points: Vec<Point<3>> = vertices.iter().map(Point::from).collect();
    match (circumcenter(&vertex_points), circumradius(&vertex_points)) {
        (Ok(center), Ok(radius)) => {
            println!("Tetrahedron vertices:");
            for (i, vertex) in vertices.iter().enumerate() {
                let coords = *vertex.point().coords();
                println!("  v{i}: {coords:?}");
            }
            println!();
            println!("Circumcenter: {:?}", center.to_array());
            println!("Circumradius: {radius:.6}");
            println!();

            // Test a specific interesting point: (0.4, 0.4, 0.4) - should be inside
            test_point_generic(
                &vertices,
                [0.4, 0.4, 0.4],
                "test_point",
                &center.to_array(),
                radius,
            );
        }
        (Err(e), _) => panic!("Error calculating circumcenter: {e}"),
        (_, Err(e)) => panic!("Error calculating circumradius: {e}"),
    }

    println!("Single 3D point test completed.\n");
}

/// Test a single specific 4D point against 4D simplex circumsphere
fn test_single_4d_point() {
    println!("Testing single 4D point against 4D simplex circumsphere");
    println!("=======================================================");

    // Create a unit 4-simplex: vertices at origin and unit vectors along each axis
    let vertices = vec![
        vertex!([0.0, 0.0, 0.0, 0.0]; data = 0).unwrap(),
        vertex!([1.0, 0.0, 0.0, 0.0]; data = 1).unwrap(),
        vertex!([0.0, 1.0, 0.0, 0.0]; data = 2).unwrap(),
        vertex!([0.0, 0.0, 1.0, 0.0]; data = 3).unwrap(),
        vertex!([0.0, 0.0, 0.0, 1.0]; data = 4).unwrap(),
    ];

    // Calculate circumcenter and circumradius
    let vertex_points: Vec<Point<4>> = vertices.iter().map(Point::from).collect();
    match (circumcenter(&vertex_points), circumradius(&vertex_points)) {
        (Ok(center), Ok(radius)) => {
            println!("4D simplex vertices:");
            for (i, vertex) in vertices.iter().enumerate() {
                let coords = *vertex.point().coords();
                println!("  v{i}: {coords:?}");
            }
            println!();
            println!("Circumcenter: {:?}", center.to_array());
            println!("Circumradius: {radius:.6}");
            println!();

            // Test a specific interesting point: (0.3, 0.3, 0.3, 0.3) - should be inside
            test_point_generic(
                &vertices,
                [0.3, 0.3, 0.3, 0.3],
                "test_point",
                &center.to_array(),
                radius,
            );
        }
        (Err(e), _) => panic!("Error calculating circumcenter: {e}"),
        (_, Err(e)) => panic!("Error calculating circumradius: {e}"),
    }

    println!("Single 4D point test completed.\n");
}
