//! Property-based tests for Vertex data structure.
//!
//! This module uses proptest to verify fundamental properties of Vertex operations,
//! including:
//! - Vertex equality is reflexive, symmetric, and transitive
//! - Vertex hashing consistency with equality (Eq/Hash contract)
//! - UUID uniqueness across generated vertices
//! - Vertex coordinate validation (rejects NaN/Infinity)
//! - Vertex ordering consistency (lexicographic by coordinates)
//!
//! Tests are generated for dimensions 2D-5D using macros to reduce duplication.

#![forbid(unsafe_code)]

#[macro_use]
#[path = "common/proptest_config.rs"]
mod proptest_config;

use delaunay::prelude::construction::{Vertex, VertexValidationError};
use delaunay::prelude::geometry::{CoordinateConversionError, InvalidCoordinateValue, Point};
use delaunay::prelude::tds::UuidValidationError;

use proptest::prelude::*;
use proptest::test_runner::TestCaseResult;
use uuid::Uuid;

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

// =============================================================================
// TEST CONFIGURATION
// =============================================================================

/// Strategy for generating finite f64 coordinates
fn finite_coordinate() -> impl Strategy<Value = f64> {
    (-100.0..100.0).prop_filter("must be finite", |x: &f64| x.is_finite())
}

/// Strategy for generating non-finite f64 coordinates (NaN, Infinity)
fn non_finite_coordinate() -> impl Strategy<Value = f64> {
    prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY),]
}

// =============================================================================
// HELPER FUNCTIONS
// =============================================================================

/// Hash a vertex for testing hash consistency.
fn hash_of<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Coordinate equality independently predicts `HashMap`'s last-write-wins value.
#[expect(
    clippy::float_cmp,
    reason = "finite-coordinate equality is the independent oracle for exact hash keys"
)]
fn assert_hashmap_values<const D: usize>(coords_list: &[[f64; D]]) -> TestCaseResult {
    let mut map = HashMap::new();
    for (index, coords) in coords_list.iter().enumerate() {
        map.insert(Vertex::<(), D>::try_new(*coords).unwrap(), index);
    }
    for coords in coords_list {
        let expected = coords_list
            .iter()
            .rposition(|candidate| candidate == coords);
        let vertex = Vertex::<(), D>::try_new(*coords).unwrap();
        prop_assert_eq!(map.get(&vertex).copied(), expected);
    }
    Ok(())
}

#[test]
fn hashmap_duplicate_coordinates_keep_the_last_value() {
    assert_hashmap_values(&[[0.0; 2], [1.0; 2], [0.0; 2]]).unwrap();
    assert_hashmap_values(&[[0.0; 3], [1.0; 3], [0.0; 3]]).unwrap();
    assert_hashmap_values(&[[0.0; 4], [1.0; 4], [0.0; 4]]).unwrap();
    assert_hashmap_values(&[[0.0; 5], [1.0; 5], [0.0; 5]]).unwrap();
}

// =============================================================================
// DIMENSIONAL TEST GENERATION MACROS
// =============================================================================

/// Macro to generate vertex property tests for a given dimension
macro_rules! test_vertex_properties {
    ($dim:literal) => {
        pastey::paste! {
            repo_proptest! {
                /// Property: Vertex equality is reflexive (v == v)
                #[test]
                fn [<prop_vertex_equality_reflexive_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let vertex: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    prop_assert_eq!(vertex, vertex, "{}D: Vertex should equal itself", $dim);
                }

                /// Property: Vertex equality is symmetric (v1 == v2 implies v2 == v1)
                #[test]
                fn [<prop_vertex_equality_symmetric_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let v1: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    let v2: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    prop_assert_eq!(v1, v2, "{}D: Vertices with same coords should be equal", $dim);
                    prop_assert_eq!(v2, v1, "{}D: Equality should be symmetric", $dim);
                }

                /// Property: Vertex equality is transitive (v1 == v2 and v2 == v3 implies v1 == v3)
                #[test]
                fn [<prop_vertex_equality_transitive_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let v1: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    let v2: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    let v3: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();

                    prop_assert_eq!(v1, v2, "{}D: v1 should equal v2", $dim);
                    prop_assert_eq!(v2, v3, "{}D: v2 should equal v3", $dim);
                    prop_assert_eq!(v1, v3, "{}D: v1 should equal v3 (transitivity)", $dim);
                }

                /// Property: Equal vertices have equal hashes (Eq/Hash contract)
                #[test]
                fn [<prop_vertex_hash_consistency_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let v1: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    let v2: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();

                    prop_assert_eq!(v1, v2, "{}D: Vertices should be equal", $dim);

                    let hash1 = hash_of(&v1);
                    let hash2 = hash_of(&v2);
                    prop_assert_eq!(
                        hash1, hash2,
                        "{}D: Equal vertices must have equal hashes", $dim
                    );
                }

                /// Property: Vertices with different coordinates have different equality
                #[test]
                fn [<prop_vertex_inequality_ $dim d>](coords1 in prop::array::[<uniform $dim>](finite_coordinate()), coords2 in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let v1: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords1).unwrap();
                    let v2: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords2).unwrap();

                    let equal = coords1.partial_cmp(&coords2) == Some(Ordering::Equal);
                    prop_assert_eq!(v1 == v2, equal);
                    let mut neighbor = coords1;
                    neighbor[$dim - 1] = neighbor[$dim - 1].next_up();
                    prop_assert_ne!(v1, Vertex::<(), _>::try_new(neighbor).unwrap());
                }

                /// Property: UUIDs are unique across generated vertices
                #[test]
                fn [<prop_vertex_uuid_uniqueness_ $dim d>](coords_list in prop::collection::vec(prop::array::[<uniform $dim>](finite_coordinate()), 1..=20_usize)) {
                    let vertices: Vec<Vertex<(), $dim>> = coords_list
                        .into_iter()
                        .map(|coords| Vertex::<(), _>::try_new(coords).unwrap())
                        .collect();

                    let mut seen_uuids = HashSet::new();
                    for vertex in &vertices {
                        prop_assert!(
                            seen_uuids.insert(vertex.uuid()),
                            "{}D: Each vertex should have a unique UUID",
                            $dim
                        );
                    }

                    prop_assert_eq!(
                        seen_uuids.len(),
                        vertices.len(),
                        "{}D: All UUIDs should be unique",
                        $dim
                    );
                }

                /// Property: Vertices can be stored in `HashMap` with consistent lookup
                #[test]
                fn [<prop_vertex_hashmap_usage_ $dim d>](coords_list in prop::collection::vec(prop::array::[<uniform $dim>](finite_coordinate()), 1..=10_usize)) {
                    assert_hashmap_values(&coords_list)?;
                }

                /// Property: Vertex dimension matches const parameter
                #[test]
                fn [<prop_vertex_dimension_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let vertex: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    prop_assert_eq!(vertex.dim(), $dim, "{}D: Vertex dimension should match D", $dim);
                }

                /// Property: Valid vertices pass validation
                #[test]
                fn [<prop_vertex_validation_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let vertex: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    prop_assert!(
                        vertex.is_valid().is_ok(),
                        "{}D: Vertex with finite coordinates should be valid",
                        $dim
                    );
                }

                /// Property: Vertex ordering is consistent with lexicographic coordinate order
                #[test]
                fn [<prop_vertex_ordering_ $dim d>](coords1 in prop::array::[<uniform $dim>](finite_coordinate()), coords2 in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let v1: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords1).unwrap();
                    let v2: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords2).unwrap();

                    // Compare vertices
                    let vertex_cmp = v1.partial_cmp(&v2);

                    // Compare coordinate arrays lexicographically
                    let coords_cmp = coords1.partial_cmp(&coords2);

                    prop_assert_eq!(
                        vertex_cmp, coords_cmp,
                        "{}D: Vertex ordering should match lexicographic coordinate order",
                        $dim
                    );
                }

                /// Property: Vertex data is preserved
                #[test]
                fn [<prop_vertex_data_preservation_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate()), data in prop::num::i32::ANY) {
                    let vertex: Vertex<i32, $dim> = Vertex::<_, _>::try_new_with_data(coords, data).unwrap();
                    prop_assert_eq!(
                    vertex.data().copied(),
                        Some(data),
                        "{}D: Vertex data should be preserved",
                        $dim
                    );
                }

                /// Property: `Vertex::point()` returns correct coordinates
                #[test]
                fn [<prop_vertex_point_access_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let vertex: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    let point = vertex.point();
                    let point_coords = *point.coords();

                    prop_assert_eq!(point_coords.map(f64::to_bits), coords.map(|x| (x + 0.0).to_bits()));
                }

                /// Property: Vertices can be converted to coordinate arrays
                #[test]
                fn [<prop_vertex_to_array_conversion_ $dim d>](coords in prop::array::[<uniform $dim>](finite_coordinate())) {
                    let vertex: Vertex<(), $dim> = Vertex::<(), _>::try_new(coords).unwrap();
                    let array: [f64; $dim] = vertex.into();

                    prop_assert_eq!(array.map(f64::to_bits), coords.map(|x| (x + 0.0).to_bits()));
                }
            }
        }
    };
}

// Generate tests for dimensions 2-5
test_vertex_properties!(2);
test_vertex_properties!(3);
test_vertex_properties!(4);
test_vertex_properties!(5);

// =============================================================================
// CROSS-DIMENSIONAL TESTS
// =============================================================================

repo_proptest! {
    /// Property: Vertex constructors reject non-finite coordinates before storage.
    #[test]
    fn prop_vertex_rejects_non_finite_2d(valid_coord in finite_coordinate(), non_finite_coord in non_finite_coordinate(), non_finite_index in 0..2_usize) {
        let mut coords = [valid_coord; 2];
        coords[non_finite_index] = non_finite_coord;

        let coordinate_value = if non_finite_coord.is_nan() {
            InvalidCoordinateValue::Nan
        } else if non_finite_coord.is_sign_positive() {
            InvalidCoordinateValue::PositiveInfinity
        } else {
            InvalidCoordinateValue::NegativeInfinity
        };
        let expected = CoordinateConversionError::NonFiniteValue {
            coordinate_index: non_finite_index,
            coordinate_value,
        };
        prop_assert_eq!(&Vertex::<(), 2>::try_new(coords).unwrap_err(), &expected);
        prop_assert_eq!(&Vertex::<i32, 2>::try_new_with_data(coords, 7).unwrap_err(), &expected);
        prop_assert_eq!(Point::<2>::try_from(coords).unwrap_err(), expected);
    }


}

/// Property: nil UUIDs are rejected before a vertex can be stored.
#[test]
fn prop_try_new_with_uuid_rejects_nil_uuid_3d() {
    let point = Point::try_from([0.0, 0.0, 0.0]).unwrap();
    let validation_result = Vertex::<(), 3>::try_new_with_uuid(point, Uuid::nil(), None);
    assert_eq!(
        validation_result.unwrap_err(),
        VertexValidationError::InvalidUuid {
            source: UuidValidationError::NilUuid,
        }
    );
}
