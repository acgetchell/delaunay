//! Property-based tests for Tds (Triangulation Data Structure) invariants.
//!
//! This module primarily tests the Levels 1–2 element and
//! combinatorial-consistency invariants owned by the `Tds` layer through vertex
//! keys, simplex keys, neighbor relationships, and mappings. The
//! `gen_is_valid_topology` properties and active high-dimensional smoke tests
//! also construct a `DelaunayTriangulation`, whose construction may evaluate
//! geometric predicates, then check Level 3 through
//! `as_triangulation().is_valid_topology()`.
//!
//! The `Tds` is geometry-independent; Level 3 intrinsic PL topology belongs to
//! `Triangulation`.
//!
//! ## Invariants Tested
//!
//! - **Vertex mappings** - UUID↔key consistency for all vertices
//! - **Simplex mappings** - UUID↔key consistency for all simplices
//! - **No duplicate simplices** - No two simplices share the same vertex set
//! - **Simplex validity** - Each simplex has correct vertex count and passes internal consistency checks
//! - **Simplex vertex count** - Maximal simplices have exactly D+1 vertices (fundamental Tds constraint)
//! - **Facet sharing** - Each facet is shared by at most 2 simplices
//! - **Neighbor consistency** - Neighbor relationships are mutual and reference shared facets
//! - **Vertex-simplex incidence** - All simplex vertices exist in the TDS
//! - **Vertex count consistency** - Vertex key count matches reported vertex count
//! - **Dimension consistency** - Reported dimension matches actual structure
//!
//! Tests that construct through the Delaunay owner use owner-level Level 2
//! structural validation instead of borrowing the underlying storage.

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
use tracing_support::test_tracing;

use delaunay::prelude::collections::{SimplexVertexBuffer, SimplexVertexKeyBuffer};
use delaunay::prelude::construction::{DelaunayTriangulation, Vertex};
use delaunay::prelude::query::*;
use delaunay::prelude::tds::Tds;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use proptest_vertices::finite_vertices;
use std::collections::HashSet;

#[test]
fn tds_empty_does_not_require_coordinate_scalar() {
    #[derive(Clone, Copy, Debug)]
    struct NotAScalar;

    let tds: Tds<NotAScalar, (), 3> = Tds::empty();

    assert_eq!(tds.number_of_vertices(), 0);
    assert_eq!(tds.number_of_simplices(), 0);
    assert_eq!(tds.dim(), -1);
    assert!(tds.vertex_keys().next().is_none());
    assert!(tds.simplex_keys().next().is_none());
    assert!(tds.is_valid().is_ok());
}

// =============================================================================
// TEST CONFIGURATION
// =============================================================================

/// Preserve the 2D through 5D input budgets of 4–10, 5–12, 6–14 and 7–16 vertices.
fn small_vertex_set<const D: usize>() -> impl Strategy<Value = Vec<Vertex<(), D>>> {
    finite_vertices::<D>(D + 2..=2 * D + 6)
}

// =============================================================================
// TDS VALIDITY TESTS
// =============================================================================

// Macros to generate dimension-specific property tests
macro_rules! gen_tds_validity {
    ($dim:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_tds_from_vertices_is_valid_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D TDS fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                    prop_assert!(dt.is_valid_structure().is_ok(),
                        "{}D Tds should be valid: {:?}",
                        $dim, dt.is_valid_structure().err());
                }
            }
        }
    };
}

macro_rules! gen_neighbor_symmetry {
    ($dim:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_neighbor_symmetry_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D neighbor-symmetry fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                        for (simplex_key, simplex) in dt.simplices() {
                            if let Some(neighbors) = simplex.neighbors() {
                                let simplex_neighbors: HashSet<_> = neighbors.flatten().collect();
                                for neighbor_key in &simplex_neighbors {
                                    let found_reciprocal = dt
                                        .simplex(*neighbor_key)
                                        .and_then(|c| c.neighbors())
                                        .is_some_and(|mut nn| nn.any(|n| n == Some(simplex_key)));

                                    if !found_reciprocal {
                                        // Enhanced diagnostics with Jaccard similarity
                                        let neighbor_neighbors: HashSet<_> = dt
                                            .simplex(*neighbor_key)
                                            .and_then(|c| c.neighbors())
                                            .map(|nn| nn.flatten().collect())
                                            .unwrap_or_default();

                                        let similarity = jaccard_index(&simplex_neighbors, &neighbor_neighbors)
                                            .expect("Jaccard computation should not overflow for neighbor sets");
                                        let intersection: Vec<_> = simplex_neighbors
                                            .intersection(&neighbor_neighbors)
                                            .take(5)
                                            .collect();

                                        prop_assert!(
                                            false,
                                            "{}D neighbor relationship should be symmetric\n\
                                             Simplex {:?} has neighbor {:?}, but reciprocal not found\n\
                                             Jaccard similarity between neighbor sets: {:.6}\n\
                                             Simplex neighbors: {} total\n\
                                             Neighbor's neighbors: {} total\n\
                                             Common neighbors (first 5): {:?}",
                                            $dim,
                                            simplex_key,
                                            neighbor_key,
                                            similarity,
                                            simplex_neighbors.len(),
                                            neighbor_neighbors.len(),
                                            intersection
                                        );
                                    }
                                }
                            }
                        }
                }
            }
        }
    };
}

macro_rules! gen_neighbor_index_semantics {
    ($dim:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_neighbor_index_semantics_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    // Use stack-allocated buffer for D facet vertices (D ≤ 7 typical)
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D neighbor-index fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                        prop_assert!(
                            dt.is_valid_structure().is_ok(),
                            "{}D neighbor-index fixture must pass structural validation: {:?}",
                            $dim,
                            dt.is_valid_structure().err(),
                        );
                        for (simplex_key, simplex) in dt.simplices() {
                            if let Some(neighbors) = simplex.neighbors() {
                                let a_vertices = simplex.vertices();
                                for (i, nb) in neighbors.enumerate() {
                                    if let Some(b_key) = nb {
                                        let b_simplex = dt.simplex(b_key).unwrap();
                                        let b_vertices = b_simplex.vertices();
                                        let mut a_facet: SimplexVertexBuffer<_> = a_vertices.iter().enumerate()
                                            .filter_map(|(idx, &vk)| (idx != i).then_some(vk))
                                            .collect();
                                        a_facet.sort_unstable();
                                        let mut found_j = None;
                                        for j in 0..b_vertices.len() {
                                            let mut b_facet: SimplexVertexBuffer<_> = b_vertices.iter().enumerate()
                                                .filter_map(|(idx, &vk)| (idx != j).then_some(vk))
                                                .collect();
                                            b_facet.sort_unstable();
                                            if b_facet == a_facet { found_j = Some(j); break; }
                                        }
                                        prop_assert!(found_j.is_some(), "Facet mismatch between neighbor simplices");
                                        if let Some(j) = found_j {
                                            prop_assert_eq!(b_simplex.neighbor_key(j).flatten(), Some(simplex_key),
                                                "Reciprocal neighbor at correct index not found");
                                        }
                                    }
                                }
                            }
                        }
                }
            }
        }
    };
}

macro_rules! gen_simplex_vertices_exist_in_tds {
    ($dim:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_simplex_vertices_exist_in_tds_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D simplex-incidence fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                        let all_vertex_keys: HashSet<_> = dt.vertices().map(|(key, _)| key).collect();
                        for (_simplex_key, simplex) in dt.simplices() {
                            for vertex_key in simplex.vertices() {
                                prop_assert!(all_vertex_keys.contains(vertex_key),
                                    "{}D simplex vertex should exist in TDS", $dim);
                            }
                        }
                }
            }
        }
    };
}

macro_rules! gen_no_duplicate_simplices {
    ($dim:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_no_duplicate_simplices_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D simplex-uniqueness fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                        let mut seen = HashSet::new();
                        for (_simplex_key, simplex) in dt.simplices() {
                            // Use stack-allocated buffer for D+1 vertices (D ≤ 7 typical)
                            let mut vs: SimplexVertexKeyBuffer = simplex.vertices().iter().copied().collect();
                            vs.sort_unstable();
                            prop_assert!(seen.insert(vs), "Found duplicate {}D simplex", $dim);
                        }
                }
            }
        }
    };
}

macro_rules! gen_dimension_consistency {
    ($dim:literal, $min_vertices:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_dimension_consistency_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D dimension-consistency fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                    if dt.number_of_vertices() >= $min_vertices && dt.number_of_simplices() > 0 {
                        prop_assert_eq!(dt.dim(), $dim as i32, "{}D Tds dimension mismatch", $dim);
                    }
                }
            }
        }
    };
}

macro_rules! gen_vertex_count_consistency {
    ($dim:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_vertex_count_consistency_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D vertex-count fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                    let keys = dt.vertices().count();
                    let n = dt.number_of_vertices();
                    prop_assert_eq!(keys, n, "{}D vertex keys count should match number_of_vertices", $dim);
                }
            }
        }
    };
}

macro_rules! gen_simplex_vertex_count {
    ($dim:literal, $expected:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_simplex_vertex_count_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D simplex-cardinality fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                    for (_, c) in dt.simplices() {
                        prop_assert_eq!(c.number_of_vertices(), $expected,
                            "{}D simplices must have exactly {} vertices (D+1)", $dim, $expected);
                    }
                }
            }
        }
    };
}

// =============================================================================
// TDS VALIDITY TESTS (2D-5D)
// =============================================================================

gen_tds_validity!(2);
gen_tds_validity!(3);
gen_tds_validity!(4);
gen_tds_validity!(5, #[cfg(feature = "slow-tests")]);

// =============================================================================
// NEIGHBOR SYMMETRY TESTS (2D-5D)
// =============================================================================

gen_neighbor_symmetry!(2);

gen_neighbor_symmetry!(3);

gen_neighbor_symmetry!(4);

gen_neighbor_symmetry!(5, #[cfg(feature = "slow-tests")]);

// =============================================================================
// NEIGHBOR INDEX SEMANTICS TESTS (2D-5D)
// =============================================================================

gen_neighbor_index_semantics!(2);

gen_neighbor_index_semantics!(3);

gen_neighbor_index_semantics!(4);

gen_neighbor_index_semantics!(5, #[cfg(feature = "slow-tests")]);

// =============================================================================
// VERTEX-SIMPLEX INCIDENCE TESTS (2D-5D)
// =============================================================================

gen_simplex_vertices_exist_in_tds!(2);

gen_simplex_vertices_exist_in_tds!(3);

gen_simplex_vertices_exist_in_tds!(4);

gen_simplex_vertices_exist_in_tds!(5, #[cfg(feature = "slow-tests")]);

// =============================================================================
// NO DUPLICATE SIMPLICES TESTS (2D-5D)
// =============================================================================

gen_no_duplicate_simplices!(2);

gen_no_duplicate_simplices!(3);

gen_no_duplicate_simplices!(4);

gen_no_duplicate_simplices!(5, #[cfg(feature = "slow-tests")]);

// =============================================================================
// DIMENSION CONSISTENCY TESTS (2D-5D)
// =============================================================================

gen_dimension_consistency!(2, 3);

gen_dimension_consistency!(3, 4);

gen_dimension_consistency!(4, 5);

gen_dimension_consistency!(5, 6, #[cfg(feature = "slow-tests")]);

// =============================================================================
// VERTEX COUNT CONSISTENCY TESTS (2D-5D)
// =============================================================================

gen_vertex_count_consistency!(2);

gen_vertex_count_consistency!(3);

gen_vertex_count_consistency!(4);

gen_vertex_count_consistency!(5, #[cfg(feature = "slow-tests")]);

// =============================================================================
// SIMPLEX VERTEX COUNT TESTS (2D-5D)
// =============================================================================

gen_simplex_vertex_count!(2, 3);

gen_simplex_vertex_count!(3, 4);

gen_simplex_vertex_count!(4, 5);

gen_simplex_vertex_count!(5, 6, #[cfg(feature = "slow-tests")]);

// =============================================================================
// TOPOLOGY VALIDITY TESTS (2D-5D)
// =============================================================================
//
// Property: every successfully-constructed Delaunay triangulation satisfies the
// public Level 3 topology validator.

macro_rules! gen_is_valid_topology {
    ($dim:literal $(, #[$attr:meta])*) => {
        pastey::paste! {
            repo_proptest! {
                $(#[$attr])*
                #[test]
                fn [<prop_triangulation_is_valid_topology_ $dim d>](vertices in small_vertex_set::<$dim>()) {
                    let dt = DelaunayTriangulation::builder(&vertices).build().map_err(|error| {
                        TestCaseError::fail(format!(
                            "{}D topology fixture construction failed for {} generated vertices: {error:?}",
                            $dim,
                            vertices.len(),
                        ))
                    })?;
                    let topology_result = dt.as_triangulation().is_valid_topology();
                    prop_assert!(
                        topology_result.is_ok(),
                        "{}D successfully-built triangulation must satisfy Level 3 topology ({} simplices): {:?}",
                        $dim,
                        dt.number_of_simplices(),
                        topology_result.err()
                    );
                }
            }
        }
    };
}

gen_is_valid_topology!(2);

gen_is_valid_topology!(3);

gen_is_valid_topology!(4);

gen_is_valid_topology!(5, #[cfg(feature = "slow-tests")]);

// =============================================================================
// FAST HIGH-DIMENSIONAL CI SMOKE TESTS
// =============================================================================

macro_rules! gen_high_dim_tds_smoke {
    ($dim:literal) => {
        pastey::paste! {
            #[test]
            fn [<prop_high_dim_tds_active_smoke_ $dim d>]() {
                let _tracing = test_tracing("warn");
                high_dim_smoke::run(
                    concat!("prop_high_dim_tds_active_smoke_", stringify!($dim), "d"),
                    &small_vertex_set::<$dim>(),
                    |vertices| DelaunayTriangulation::builder(vertices).build(),
                    |dt| {
                        let structure_result = dt.is_valid_structure();
                        prop_assert!(
                            structure_result.is_ok(),
                            "{}D active TDS smoke should pass structural validation: {:?}",
                            $dim,
                            structure_result.err()
                        );
                        let topology_result = dt.as_triangulation().is_valid_topology();
                        prop_assert!(
                            topology_result.is_ok(),
                            "{}D construction fixture for the active TDS smoke should satisfy owner-level Level 3 topology: {:?}",
                            $dim,
                            topology_result.err()
                        );
                        prop_assert_eq!(
                            dt.dim(),
                            $dim,
                            "{}D active TDS smoke should report the expected dimension",
                            $dim
                        );
                        prop_assert_eq!(
                            dt.number_of_vertices(),
                            dt.vertices().count(),
                            "{}D active TDS smoke vertex count should match key iteration",
                            $dim
                        );

                        for (simplex_key, simplex) in dt.simplices() {
                            if let Some(neighbors) = simplex.neighbors() {
                                for neighbor_key in neighbors.flatten() {
                                    let reciprocal = dt
                                        .simplex(neighbor_key)
                                        .and_then(|neighbor| neighbor.neighbors())
                                        .is_some_and(|mut neighbor_neighbors| {
                                            neighbor_neighbors.any(|entry| entry == Some(simplex_key))
                                        });
                                    prop_assert!(
                                        reciprocal,
                                        "{}D active TDS smoke neighbor {:?} should point back to {:?}",
                                        $dim,
                                        neighbor_key,
                                        simplex_key
                                    );
                                }
                            }
                        }
                        Ok(())
                    },
                );
            }
        }
    };
}

gen_high_dim_tds_smoke!(4);
gen_high_dim_tds_smoke!(5);
