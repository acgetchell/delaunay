//! Facet key utilities.

#![forbid(unsafe_code)]

use crate::core::collections::{MAX_PRACTICAL_DIMENSION_SIZE, SmallBuffer};
use crate::core::facet::{FacetError, facet_key_from_vertices};
use crate::core::simplex::Simplex;
use crate::core::tds::{SimplexKey, Tds, VertexKey};
use crate::core::util::hashing::stable_hash_u64_slice;
use crate::topology::spaces::toroidal::{
    LiftedVertexBuffer, lifted_vertex_id, periodic_simplex_key,
};
use slotmap::Key;
use thiserror::Error;
use uuid::Uuid;

/// Identity of a simplex-local face modulo a common lattice translation.
/// Slots are supplied by validated simplex combinatorics, preserving repeated
/// quotient vertices and distinct periodic classes.
pub(crate) fn simplex_face_key<V, const D: usize>(
    simplex: &Simplex<V, D>,
    slots: impl Iterator<Item = usize>,
) -> u64 {
    let lifted: LiftedVertexBuffer = slots
        .map(|slot| {
            let offset = simplex
                .periodic_vertex_offsets()
                .map_or([0; D], |offsets| offsets[slot]);
            lifted_vertex_id(simplex.vertices()[slot], offset.map(i16::from))
        })
        .collect();
    periodic_simplex_key(&lifted)
}

/// Derives a stable facet identifier from owner-independent vertex identities.
///
/// Hull snapshots and cross-owner comparisons cannot retain TDS-local
/// [`VertexKey`] values. Sorting the UUIDs before hashing makes the identifier
/// independent of both facet ordering and the source owner's slot layout.
pub(crate) fn stable_facet_identifier_from_vertex_uuids(vertex_uuids: &[Uuid]) -> u64 {
    let mut sorted_uuids: SmallBuffer<u128, MAX_PRACTICAL_DIMENSION_SIZE> =
        vertex_uuids.iter().map(Uuid::as_u128).collect();
    sorted_uuids.sort_unstable();

    let mut packed_uuids: SmallBuffer<u64, { MAX_PRACTICAL_DIMENSION_SIZE * 2 }> =
        SmallBuffer::with_capacity(sorted_uuids.len().saturating_mul(2));
    for uuid in sorted_uuids {
        packed_uuids
            .push(u64::try_from(uuid >> 64).expect("the upper half of a UUID always fits in u64"));
        packed_uuids.push(
            u64::try_from(uuid & u128::from(u64::MAX))
                .expect("the lower half of a UUID always fits in u64"),
        );
    }

    stable_hash_u64_slice(packed_uuids.as_slice())
}

/// Derives a facet key directly from vertex keys.
///
/// Checks the arity and hashes the unordered vertex keys within one TDS.
/// This lookup applies to ordinary facets and periodic facets whose vertices
/// share a common offset. For other periodic facets, use the owning simplex
/// and opposite slot to look up the lifted occurrence in the TDS facet index.
/// Bare vertex keys lose relative lattice offsets.
///
/// If you have `Vertex` instances instead of `VertexKey`s, obtain the keys via the TDS
/// using the vertex's UUID (e.g., `tds.vertex_key_from_uuid(vertex.uuid())`).
///
/// # Arguments
///
/// * `facet_vertex_keys` - The vertex keys that make up the facet
///
/// # Returns
///
/// A `Result` containing the facet key or a `FacetError` if validation fails.
///
/// # Errors
///
/// Returns `FacetError::InsufficientVertices` if the vertex count doesn't equal `D`
///
/// # Examples
///
/// ```
/// use delaunay::prelude::{construction::*, tds::*};
/// use delaunay::prelude::tds::checked_facet_key_from_vertex_keys;
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Facet(#[from] delaunay::prelude::tds::FacetError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let vertices = vec![
///     delaunay::vertex![0.0, 0.0, 0.0]?,
///     delaunay::vertex![1.0, 0.0, 0.0]?,
///     delaunay::vertex![0.0, 1.0, 0.0]?,
///     delaunay::vertex![0.0, 0.0, 1.0]?,
/// ];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// // Get facet vertex keys from a simplex - no need to materialize Vertex objects
/// if let Some((_, simplex)) = dt.simplices().next() {
///     let facet_vertex_keys: Vec<_> = simplex.vertices().iter().skip(1).copied().collect(); // Skip 1 vertex to get D vertices
///     assert_eq!(facet_vertex_keys.len(), 3); // For 3D triangulation, facet has 3 vertices
///     let facet_key = checked_facet_key_from_vertex_keys::<3>(&facet_vertex_keys)?;
///     println!("Facet key: {}", facet_key);
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Performance
///
/// - Time Complexity: O(D log D) where D is the facet dimension (for sorting vertex keys)
/// - Space Complexity: O(D) for the temporary sorted buffer (stack-allocated via `SmallBuffer`)
/// - Improves cache locality by working only with compact `VertexKey` types
///
/// # See Also
///
/// - [`crate::prelude::tds::facet_key_from_vertices`] - Low-level function that computes the hash from keys
pub fn checked_facet_key_from_vertex_keys<const D: usize>(
    facet_vertex_keys: &[VertexKey],
) -> Result<u64, FacetError> {
    // Validate that the number of vertex keys matches the expected dimension
    // In a D-dimensional triangulation, a facet should have exactly D vertices
    if facet_vertex_keys.len() != D {
        return Err(FacetError::InsufficientVertices {
            expected: D,
            actual: facet_vertex_keys.len(),
            dimension: D,
        });
    }

    // Directly compute the facet key from vertex keys
    // facet_key_from_vertices handles the sorting internally
    Ok(facet_key_from_vertices(facet_vertex_keys))
}

/// Errors that can occur while deriving a periodic facet signature from lifted vertices.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub(crate) enum PeriodicFacetKeyDerivationError {
    /// The lifted simplex does not have the expected simplex arity (`D + 1` vertices).
    #[error("Invalid lifted simplex arity: expected {expected} vertices, got {actual}")]
    InvalidLiftedSimplexArity {
        /// Expected number of lifted vertices (`D + 1`).
        expected: usize,
        /// Actual lifted vertex count provided by the caller.
        actual: usize,
    },

    /// The requested facet index exceeds the lifted-vertex count.
    #[error("Facet index {facet_index} out of bounds for lifted vertex count {vertex_count}")]
    FacetIndexOutOfBounds {
        /// Requested facet index.
        facet_index: usize,
        /// Number of lifted vertices available.
        vertex_count: usize,
    },

    /// Relative periodic offset component is outside the encodable byte-delta range.
    #[error(
        "Periodic offset component {component} (axis {axis}) is out of encodable range 0..=255"
    )]
    RelativeOffsetOutOfRange {
        /// Axis whose shifted component failed.
        axis: usize,
        /// Shifted component value.
        component: i16,
    },
}

/// Computes a translation-invariant periodic facet key from lifted simplex vertices.
///
/// `lifted_vertices` must represent one full lifted simplex as `(vertex_key, lattice_offset)` pairs.
/// The facet opposite `facet_index` is selected first. Keys are sorted for
/// permutation invariance, and offsets are normalized against the first facet
/// vertex so equivalent periodic facets hash identically.
pub(crate) fn periodic_facet_key_from_lifted_vertices<const D: usize>(
    lifted_vertices: &[(VertexKey, [i8; D])],
    facet_index: usize,
) -> Result<u64, PeriodicFacetKeyDerivationError> {
    let expected_arity = D + 1;
    if lifted_vertices.len() != expected_arity {
        return Err(PeriodicFacetKeyDerivationError::InvalidLiftedSimplexArity {
            expected: expected_arity,
            actual: lifted_vertices.len(),
        });
    }

    if facet_index >= lifted_vertices.len() {
        return Err(PeriodicFacetKeyDerivationError::FacetIndexOutOfBounds {
            facet_index,
            vertex_count: lifted_vertices.len(),
        });
    }

    let mut lifted_facet: SmallBuffer<(u64, [i8; D]), MAX_PRACTICAL_DIMENSION_SIZE> =
        SmallBuffer::new();
    for (idx, (vertex_key, offset)) in lifted_vertices.iter().enumerate() {
        if idx != facet_index {
            lifted_facet.push((vertex_key.data().as_ffi(), *offset));
        }
    }
    // Sort by (vertex_key_value, offset) to make ordering deterministic when keys are equal
    lifted_facet
        .as_mut_slice()
        .sort_unstable_by(|(key_a, offset_a), (key_b, offset_b)| {
            key_a.cmp(key_b).then_with(|| offset_a.cmp(offset_b))
        });
    let facet_anchor_offset = lifted_facet
        .first()
        .map_or([0_i8; D], |(_, offset)| *offset);

    // Missing offsets denote the base chart. A facet whose vertices all share
    // one offset is a common translation of that same base-chart facet, even
    // when the opposite simplex vertex has a different offset.
    if lifted_facet
        .iter()
        .all(|(_, offset)| *offset == facet_anchor_offset)
    {
        let facet_vertices: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> = lifted_vertices
            .iter()
            .enumerate()
            .filter_map(|(index, &(vertex, _))| (index != facet_index).then_some(vertex))
            .collect();
        return Ok(facet_key_from_vertices(&facet_vertices));
    }

    let mut packed_signature: SmallBuffer<
        u64,
        { MAX_PRACTICAL_DIMENSION_SIZE * MAX_PRACTICAL_DIMENSION_SIZE },
    > = SmallBuffer::new();
    for (vertex_key_value, offset) in lifted_facet {
        packed_signature.push(vertex_key_value);
        for axis in 0..D {
            let shifted = i16::from(offset[axis]) - i16::from(facet_anchor_offset[axis]) + 128;
            if !(0..=255).contains(&shifted) {
                return Err(PeriodicFacetKeyDerivationError::RelativeOffsetOutOfRange {
                    axis,
                    component: shifted,
                });
            }
            packed_signature
                .push(u64::try_from(shifted).expect("validated shifted offset is in 0..=255"));
        }
    }

    Ok(stable_hash_u64_slice(packed_signature.as_slice()))
}

/// Verifies facet index consistency between two neighboring simplices.
///
/// This function checks that a shared facet computed from both simplices' perspectives
/// produces the same facet key, which is critical for catching subtle neighbor
/// assignment errors in triangulation algorithms.
///
/// # Arguments
///
/// * `tds` - The triangulation data structure
/// * `simplex1_key` - Key of the first simplex
/// * `simplex2_key` - Key of the second (neighboring) simplex
/// * `facet_idx` - Index of the facet in simplex1 that should match a facet in simplex2
///
/// # Returns
///
/// `Ok(true)` if a matching facet is found in simplex2 with the same facet key.
/// `Ok(false)` if no matching facet is found.
/// `Err(FacetError)` if there's an error accessing simplex or facet data.
///
/// # Errors
///
/// Returns `FacetError` if:
/// - Either simplex cannot be found in the TDS
/// - The facet index is out of bounds
/// - Either simplex has malformed simplex arity for dimension `D`
///
/// # Examples
///
/// ```rust,no_run
/// use delaunay::prelude::tds::{FacetError, Tds, verify_facet_index_consistency};
///
/// fn validate_neighbor_consistency(
///     tds: &Tds<(), (), 3>,
/// ) -> Result<bool, FacetError> {
///     // Get two neighboring simplex keys
///     let simplex_keys: Vec<_> = tds.simplex_keys().take(2).collect();
///     if simplex_keys.len() >= 2 {
///         // Check if facet 0 of simplex1 matches a facet in simplex2
///         let consistent = verify_facet_index_consistency(
///             tds,
///             simplex_keys[0],
///             simplex_keys[1],
///             0,
///         )?;
///
///         if consistent {
///             println!("Facet indices are consistent");
///             Ok(true)
///         } else {
///             Ok(false)
///         }
///     } else {
///         Ok(true)
///     }
/// }
/// ```
///
/// # Performance
///
/// - Time Complexity: O(D²) where D is the dimension (iterates over facets and vertices)
/// - Space Complexity: O(D) for temporary vertex buffers
pub fn verify_facet_index_consistency<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex1_key: SimplexKey,
    simplex2_key: SimplexKey,
    facet_idx: usize,
) -> Result<bool, FacetError> {
    let simplex1 = tds
        .simplex(simplex1_key)
        .ok_or(FacetError::SimplexNotFoundInTriangulation)?;
    let simplex2 = tds
        .simplex(simplex2_key)
        .ok_or(FacetError::SimplexNotFoundInTriangulation)?;

    // Check facet index bounds
    let simplex1_facet_count = simplex1.number_of_vertices();
    if facet_idx >= simplex1_facet_count {
        return Err(facet_index_error(facet_idx, simplex1_facet_count));
    }

    // Get the facet from simplex1 and compute its key
    let simplex1_key_value = tds
        .facet_key_for_simplex_facet(simplex1_key, facet_idx)
        .map_err(|source| FacetError::FacetKeyDerivationFailed {
            source: source.into(),
        })?;

    // Find matching facet in simplex2
    for simplex2_facet_idx in 0..simplex2.number_of_vertices() {
        let simplex2_key_value = tds
            .facet_key_for_simplex_facet(simplex2_key, simplex2_facet_idx)
            .map_err(|source| FacetError::FacetKeyDerivationFailed {
                source: source.into(),
            })?;
        if simplex1_key_value == simplex2_key_value {
            return Ok(true);
        }
    }

    Ok(false) // No matching facet found
}

fn facet_index_error(index: usize, facet_count: usize) -> FacetError {
    u8::try_from(index).map_or_else(
        |_| FacetError::InvalidFacetIndexOverflow {
            original_index: index,
            facet_count,
        },
        |index| FacetError::InvalidFacetIndex { index, facet_count },
    )
}

/// Helper function to safely convert usize to u8 for facet indices.
///
/// This function provides a centralized, safe conversion from `usize` to `u8`
/// that is commonly needed throughout the triangulation codebase for facet indexing.
/// It handles the conversion error gracefully by returning appropriate `FacetError`
/// variants with detailed error information.
///
/// # Arguments
///
/// * `idx` - The usize index to convert
/// * `facet_count` - The number of facets (for error reporting)
///
/// # Returns
///
/// A `Result` containing the converted u8 index or a `FacetError`.
///
/// # Errors
///
/// Returns `FacetError::InvalidFacetIndexOverflow` if the index cannot fit in a u8.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::tds::usize_to_u8;
///
/// // Successful conversion
/// assert_eq!(usize_to_u8(0, 4), Ok(0));
/// assert_eq!(usize_to_u8(255, 256), Ok(255));
///
/// // Failed conversion
/// let result = usize_to_u8(256, 10);
/// assert!(result.is_err());
/// ```
pub fn usize_to_u8(idx: usize, facet_count: usize) -> Result<u8, FacetError> {
    u8::try_from(idx).map_err(|_| FacetError::InvalidFacetIndexOverflow {
        original_index: idx,
        facet_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tds::TdsBuilder;
    use crate::vertex;
    use std::assert_matches;

    /// Verifies that every axis rejects the full `i8` relative-offset span.
    fn assert_periodic_facet_key_extreme_delta_rejected<const D: usize>() {
        assert!(D >= 2);
        for axis in 0..D {
            let mut lifted_vertices = vec![(VertexKey::null(), [0_i8; D]); D + 1];
            lifted_vertices[0].1[axis] = i8::MIN;
            lifted_vertices[1].1[axis] = i8::MAX;

            let error = periodic_facet_key_from_lifted_vertices::<D>(&lifted_vertices, D)
                .expect_err("full i8 delta cannot fit in normalized periodic facet key");
            assert_matches!(
                error,
                PeriodicFacetKeyDerivationError::RelativeOffsetOutOfRange {
                    axis: error_axis,
                    ..
                } if error_axis == axis
            );
        }
    }

    /// Generates extreme-offset checks in every practical dimension.
    macro_rules! gen_periodic_facet_key_extreme_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<periodic_facet_key_rejects_extreme_delta_on_every_axis_ $dim d>]() {
                    assert_periodic_facet_key_extreme_delta_rejected::<$dim>();
                }
            }
        };
    }

    gen_periodic_facet_key_extreme_tests!(2);
    gen_periodic_facet_key_extreme_tests!(3);
    gen_periodic_facet_key_extreme_tests!(4);
    gen_periodic_facet_key_extreme_tests!(5);

    #[test]
    fn periodic_facet_key_matches_absent_offsets_under_common_translation() {
        fn assert_base_facets<const D: usize>() {
            let mut tds = Tds::<(), (), D>::empty();
            let vertices: Vec<_> = (0..=D)
                .map(|index| {
                    let mut point = [0.0; D];
                    if index > 0 {
                        point[index - 1] = 1.0;
                    }
                    tds.insert_vertex_with_mapping(vertex!(point).unwrap())
                        .unwrap()
                })
                .collect();
            for facet_index in 0..=D {
                let bare: Vec<_> = vertices
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &key)| (index != facet_index).then_some(key))
                    .collect();
                let expected = facet_key_from_vertices(&bare);
                for translation in [i8::MIN, 0, i8::MAX] {
                    let mut lifted: Vec<_> = vertices
                        .iter()
                        .map(|&key| (key, [translation; D]))
                        .collect();
                    // This corner is not part of the facet and must not affect
                    // whether the selected facet is a translated base image.
                    lifted[facet_index].1 = [translation.wrapping_add(1); D];
                    assert_eq!(
                        periodic_facet_key_from_lifted_vertices(&lifted, facet_index).unwrap(),
                        expected
                    );
                }
            }
        }
        assert_base_facets::<2>();
        assert_base_facets::<3>();
        assert_base_facets::<4>();
        assert_base_facets::<5>();
    }

    #[test]
    fn periodic_structure_facet_consistency_distinguishes_lifted_faces() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let a = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(vertex!([0.25, 0.0]).unwrap())
            .unwrap();
        let c = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.25]).unwrap())
            .unwrap();
        let mut keys = Vec::new();
        for offsets in [
            vec![[0, 0], [0, 0], [0, 0]],
            vec![[0, 0], [1, 0], [0, 0]],
            vec![[1, 1], [1, 1], [2, 1]],
        ] {
            keys.push(
                tds.insert_simplex_with_mapping(
                    Simplex::try_new_periodic(vec![a, b, c], offsets).unwrap(),
                )
                .unwrap(),
            );
        }
        assert!(!verify_facet_index_consistency(&tds, keys[0], keys[1], 2).unwrap());
        assert!(verify_facet_index_consistency(&tds, keys[0], keys[2], 2).unwrap());
    }

    #[test]
    fn periodic_facet_key_rejects_invalid_lifted_simplex_arity() {
        let lifted_vertices = vec![
            (VertexKey::null(), [0_i8; 2]),
            (VertexKey::null(), [0_i8; 2]),
        ];
        let err = periodic_facet_key_from_lifted_vertices::<2>(&lifted_vertices, 0).unwrap_err();
        assert_matches!(
            err,
            PeriodicFacetKeyDerivationError::InvalidLiftedSimplexArity {
                expected: 3,
                actual: 2
            }
        );
    }

    #[test]
    fn periodic_facet_key_happy_path_translation_invariance_and_distinctness() {
        let lifted_base = vec![
            (VertexKey::null(), [0_i8, 0_i8]),
            (VertexKey::null(), [1_i8, 0_i8]),
            (VertexKey::null(), [0_i8, 1_i8]),
        ];
        let lifted_translated = vec![
            (VertexKey::null(), [7_i8, -3_i8]),
            (VertexKey::null(), [8_i8, -3_i8]),
            (VertexKey::null(), [7_i8, -2_i8]),
        ];
        let lifted_distinct = vec![
            (VertexKey::null(), [0_i8, 0_i8]),
            (VertexKey::null(), [2_i8, 0_i8]),
            (VertexKey::null(), [0_i8, 1_i8]),
        ];

        let base_key: Result<u64, PeriodicFacetKeyDerivationError> =
            periodic_facet_key_from_lifted_vertices::<2>(&lifted_base, 0);
        let translated_key: Result<u64, PeriodicFacetKeyDerivationError> =
            periodic_facet_key_from_lifted_vertices::<2>(&lifted_translated, 0);
        let distinct_key: Result<u64, PeriodicFacetKeyDerivationError> =
            periodic_facet_key_from_lifted_vertices::<2>(&lifted_distinct, 0);

        assert!(base_key.is_ok());
        assert!(translated_key.is_ok());
        assert!(distinct_key.is_ok());
        let base_key = base_key.unwrap();
        let translated_key = translated_key.unwrap();
        let distinct_key = distinct_key.unwrap();
        assert_eq!(
            base_key, translated_key,
            "uniform global translation should preserve periodic facet key",
        );
        assert_ne!(
            base_key, distinct_key,
            "different relative offsets should produce a distinct periodic facet key",
        );
    }

    #[test]
    fn periodic_facet_key_rejects_out_of_bounds_facet_index() {
        let lifted_vertices = vec![
            (VertexKey::null(), [0_i8; 2]),
            (VertexKey::null(), [0_i8; 2]),
            (VertexKey::null(), [0_i8; 2]),
        ];
        let err = periodic_facet_key_from_lifted_vertices::<2>(&lifted_vertices, 3).unwrap_err();
        assert_matches!(
            err,
            PeriodicFacetKeyDerivationError::FacetIndexOutOfBounds {
                facet_index: 3,
                vertex_count: 3
            }
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "facet-key test keeps related canonicalization cases together"
    )]
    fn test_checked_facet_key_from_vertex_keys_comprehensive() {
        tracing::debug!("Testing checked_facet_key_from_vertex_keys comprehensively");

        // Create a triangulation
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
        ];
        let simplices = [vec![0, 1, 2, 3]];
        let tds = TdsBuilder::new(&vertices, &simplices).build().unwrap();

        // Test 1: Basic functionality - successful key derivation
        tracing::debug!("  Testing basic functionality...");
        let simplex = tds.simplices().map(|(_, simplex)| simplex).next().unwrap();
        let facet_vertex_keys: Vec<_> = simplex.vertices().iter().skip(1).copied().collect();

        let result = checked_facet_key_from_vertex_keys::<3>(&facet_vertex_keys);
        assert!(
            result.is_ok(),
            "Facet key derivation should succeed for valid vertex keys"
        );

        let facet_key = result.unwrap();
        tracing::debug!("    Derived facet key: {facet_key}");

        // Test deterministic behavior - same vertex keys produce same key
        let result2 = checked_facet_key_from_vertex_keys::<3>(&facet_vertex_keys);
        assert!(result2.is_ok(), "Second derivation should also succeed");
        assert_eq!(
            facet_key,
            result2.unwrap(),
            "Same vertex keys should produce same facet key"
        );

        // Test different vertex keys produce different keys
        let all_vertex_keys = simplex.vertices();
        let different_facet_vertex_keys: Vec<_> = all_vertex_keys.iter().take(3).copied().collect();
        if different_facet_vertex_keys.len() == 3
            && different_facet_vertex_keys != facet_vertex_keys
        {
            let result3 = checked_facet_key_from_vertex_keys::<3>(&different_facet_vertex_keys);
            assert!(
                result3.is_ok(),
                "Different facet key derivation should succeed"
            );
            let different_facet_key = result3.unwrap();
            assert_ne!(
                facet_key, different_facet_key,
                "Different vertex keys should produce different facet keys"
            );
            tracing::debug!("    Different facet key: {different_facet_key}");
        }

        // Test 2: Error cases
        tracing::debug!("  Testing error handling...");

        // Wrong vertex key count
        let single_key: Vec<VertexKey> = vec![facet_vertex_keys[0]];
        let result_count = checked_facet_key_from_vertex_keys::<3>(&single_key);
        assert!(
            result_count.is_err(),
            "Should return error for wrong vertex key count"
        );
        if let Err(error) = result_count {
            match error {
                FacetError::InsufficientVertices {
                    expected,
                    actual,
                    dimension,
                } => {
                    assert_eq!(expected, 3, "Expected 3 vertex keys for 3D");
                    assert_eq!(actual, 1, "Got 1 vertex key");
                    assert_eq!(dimension, 3, "Dimension should be 3");
                }
                _ => panic!("Expected InsufficientVertices error, got: {error:?}"),
            }
        }

        // Empty vertex keys
        let empty_keys: Vec<VertexKey> = vec![];
        let result_empty = checked_facet_key_from_vertex_keys::<3>(&empty_keys);
        assert!(
            result_empty.is_err(),
            "Empty vertex keys should fail validation"
        );
        if let Err(error) = result_empty {
            match error {
                FacetError::InsufficientVertices {
                    expected,
                    actual,
                    dimension,
                } => {
                    assert_eq!(expected, 3, "Expected 3 vertex keys for 3D");
                    assert_eq!(actual, 0, "Got 0 vertex keys");
                    assert_eq!(dimension, 3, "Dimension should be 3");
                }
                _ => {
                    panic!(
                        "Expected InsufficientVertices error for empty vertex keys, got: {error:?}"
                    )
                }
            }
        }

        // Test 3: Consistency with TDS cache
        tracing::debug!("  Testing consistency with TDS...");
        let cache = tds
            .build_facet_to_simplices_map()
            .expect("Should build facet map in test");
        let mut keys_tested = 0;

        for (simplex_key, simplex) in tds.simplices() {
            let simplex_vertex_keys = simplex.vertices();
            for skip_vertex_idx in 0..simplex_vertex_keys.len() {
                let facet_vertex_keys: Vec<_> = simplex_vertex_keys
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != skip_vertex_idx)
                    .map(|(_, &vk)| vk)
                    .collect();

                let derived_key = checked_facet_key_from_vertex_keys::<3>(&facet_vertex_keys)
                    .expect("every tetrahedron facet must have a canonical key");
                let incidents = cache
                    .get(&derived_key)
                    .expect("every derived facet key must occur in the TDS cache");
                assert_eq!(
                    incidents.len(),
                    1,
                    "single tetrahedron facets are boundary facets"
                );
                assert_eq!(incidents[0].simplex_key(), simplex_key);
                assert_eq!(usize::from(incidents[0].facet_index()), skip_vertex_idx);
                keys_tested += 1;
            }
        }

        assert_eq!(
            keys_tested, 4,
            "all four tetrahedron facets must be checked"
        );
        assert_eq!(
            cache.len(),
            4,
            "the cache must contain exactly those facets"
        );
        tracing::debug!("  ✓ All facet key derivation tests passed");
    }

    #[test]
    fn test_verify_facet_index_consistency_true_false_and_error_cases() {
        // True case: comparing a simplex to itself.
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
        ];
        let simplices = [vec![0, 1, 2, 3]];
        let tds = TdsBuilder::new(&vertices, &simplices).build().unwrap();
        let simplex_key = tds.simplex_keys().next().unwrap();
        assert!(verify_facet_index_consistency(&tds, simplex_key, simplex_key, 0).unwrap());

        // Error case: facet index out of bounds.
        let err = verify_facet_index_consistency(&tds, simplex_key, simplex_key, 99).unwrap_err();
        assert_matches!(err, FacetError::InvalidFacetIndex { .. });

        // Logging: demonstrate behavior for large out-of-bounds facet index
        let err_large =
            verify_facet_index_consistency(&tds, simplex_key, simplex_key, 300).unwrap_err();
        tracing::debug!("    Large facet_idx=300 error: {err_large:?}");
        assert_matches!(err_large, FacetError::InvalidFacetIndexOverflow { .. });

        // False case: two disjoint triangles in the same TDS share no facet keys.
        let mut tds2: Tds<(), (), 2> = Tds::empty();
        let v_a = tds2
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let v_b = tds2
            .insert_vertex_with_mapping(vertex!([1.0, 0.0]).unwrap())
            .unwrap();
        let v_c = tds2
            .insert_vertex_with_mapping(vertex!([0.0, 1.0]).unwrap())
            .unwrap();
        let v_d = tds2
            .insert_vertex_with_mapping(vertex!([10.0, 10.0]).unwrap())
            .unwrap();
        let v_e = tds2
            .insert_vertex_with_mapping(vertex!([11.0, 10.0]).unwrap())
            .unwrap();
        let v_f = tds2
            .insert_vertex_with_mapping(vertex!([10.0, 11.0]).unwrap())
            .unwrap();

        let c1 = tds2
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_a, v_b, v_c], None).unwrap(),
            )
            .unwrap();
        let c2 = tds2
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_d, v_e, v_f], None).unwrap(),
            )
            .unwrap();

        assert!(!verify_facet_index_consistency(&tds2, c1, c2, 0).unwrap());
    }

    #[test]
    fn test_usize_to_u8_conversion_comprehensive() {
        // Sub-test: Successful conversions
        assert_eq!(usize_to_u8(0, 4), Ok(0));
        assert_eq!(usize_to_u8(1, 4), Ok(1));
        assert_eq!(usize_to_u8(255, 256), Ok(255));
        assert_eq!(usize_to_u8(u8::MAX as usize, 256), Ok(u8::MAX));

        // Sub-test: All valid u8 values (0..=255)
        for i in 0u8..=255 {
            let result = usize_to_u8(i as usize, 256);
            assert_eq!(result, Ok(i), "Failed to convert {i}");
        }

        // Sub-test: Edge cases around u8::MAX boundary
        assert_eq!(usize_to_u8(254, 300), Ok(254));
        assert_eq!(usize_to_u8(255, 300), Ok(255));
        assert!(usize_to_u8(256, 300).is_err());
        assert!(usize_to_u8(257, 300).is_err());

        // Sub-test: Different facet_count values
        let facet_counts = [1, 10, 100, 255, 256, 1000, usize::MAX];
        for &count in &facet_counts {
            assert_eq!(
                usize_to_u8(0, count),
                Ok(0),
                "Valid conversion should succeed"
            );
            let result_invalid = usize_to_u8(256, count);
            assert!(result_invalid.is_err(), "Invalid conversion should fail");
            if let Err(FacetError::InvalidFacetIndexOverflow { facet_count, .. }) = result_invalid {
                assert_eq!(facet_count, count);
            }
        }

        // Sub-test: Deterministic behavior
        for i in 0..10 {
            assert_eq!(
                usize_to_u8(i, 20),
                usize_to_u8(i, 20),
                "Should be deterministic"
            );
        }
        for i in [256, 1000, usize::MAX] {
            assert_eq!(
                usize_to_u8(i, 100),
                usize_to_u8(i, 100),
                "Error cases should be deterministic"
            );
        }
    }

    #[test]
    fn test_usize_to_u8_error_handling() {
        // Sub-test: Basic error cases
        let result = usize_to_u8(256, 10);
        assert!(result.is_err());
        if let Err(FacetError::InvalidFacetIndexOverflow {
            original_index,
            facet_count,
        }) = result
        {
            assert_eq!(original_index, 256);
            assert_eq!(facet_count, 10);
        } else {
            panic!("Expected InvalidFacetIndexOverflow error");
        }

        let result = usize_to_u8(usize::MAX, 5);
        assert!(result.is_err());
        if let Err(FacetError::InvalidFacetIndexOverflow {
            original_index,
            facet_count,
        }) = result
        {
            assert_eq!(original_index, usize::MAX);
            assert_eq!(facet_count, 5);
        } else {
            panic!("Expected InvalidFacetIndexOverflow error");
        }

        // Sub-test: Error consistency across various inputs
        let test_cases = [
            (256, 100),
            (300, 500),
            (1000, 1500),
            (usize::MAX, 42),
            (65536, 10),
        ];
        for &(idx, count) in &test_cases {
            let result = usize_to_u8(idx, count);
            assert!(result.is_err(), "Should fail for index {idx}");
            match result {
                Err(FacetError::InvalidFacetIndexOverflow {
                    original_index,
                    facet_count,
                }) => {
                    assert_eq!(original_index, idx, "Should preserve original index");
                    assert_eq!(facet_count, count, "Should preserve facet_count");
                }
                _ => panic!("Expected InvalidFacetIndex error for index {idx}"),
            }
        }

        // Sub-test: Large values
        let large_values = [257, 1000, 10000, 65536, usize::MAX];
        for &val in &large_values {
            let result = usize_to_u8(val, val);
            assert!(result.is_err(), "Should fail for value {val}");
            if let Err(FacetError::InvalidFacetIndexOverflow {
                original_index,
                facet_count,
            }) = result
            {
                assert_eq!(original_index, val);
                assert_eq!(facet_count, val);
            }
        }

        // Sub-test: Error message quality
        let result = usize_to_u8(300, 42);
        assert!(result.is_err());
        if let Err(error) = result {
            let error_string = format!("{error}");
            assert!(
                error_string.contains("InvalidFacetIndex") || error_string.contains("index"),
                "Error message should indicate invalid index: {error_string}"
            );
        }

        let result = usize_to_u8(usize::MAX, 7);
        if let Err(FacetError::InvalidFacetIndexOverflow {
            original_index,
            facet_count,
        }) = result
        {
            assert_eq!(original_index, usize::MAX);
            assert_eq!(facet_count, 7);
        } else {
            panic!("Expected InvalidFacetIndexOverflow error");
        }
    }
}
