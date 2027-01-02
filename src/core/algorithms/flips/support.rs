//! Shared local topology, periodic-frame, and predicate helpers.

#![forbid(unsafe_code)]

use super::{
    Cow, FastHashSet, FlipContextError, FlipError, FlipPredicateError, GlobalTopologyModel,
    GlobalTopologyModelAdapter, MAX_PRACTICAL_DIMENSION_SIZE, Point, Simplex, SimplexKey,
    SimplexKeyBuffer, SmallBuffer, Tds, VertexKey,
};
use crate::core::util::facet_keys::simplex_face_key;

/// Extracts facet vertices by omitted slot so facet hashing matches the simplex's
/// current vertex ordering.
pub(super) fn facet_vertices_from_simplex<V, const D: usize>(
    simplex: &Simplex<V, D>,
    facet_index: usize,
) -> SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> {
    let mut vertices: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> =
        SmallBuffer::with_capacity(D + 1);
    for (i, &vkey) in simplex.vertices().iter().enumerate() {
        if i != facet_index {
            vertices.push(vkey);
        }
    }
    vertices
}

/// Extracts ridge vertices by omitted slots so ridge handles remain compact but
/// can still be converted into stable vertex sets.
pub(super) fn ridge_vertices_from_simplex<V, const D: usize>(
    simplex: &Simplex<V, D>,
    omit_a: usize,
    omit_b: usize,
) -> SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> {
    let mut vertices: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> =
        SmallBuffer::with_capacity(D + 1);
    for (i, &vkey) in simplex.vertices().iter().enumerate() {
        if i != omit_a && i != omit_b {
            vertices.push(vkey);
        }
    }
    vertices
}

/// Finds the two vertices opposite a ridge in one simplex while validating that the
/// requested ridge is actually incident to that simplex.
pub(super) fn simplex_extras_for_ridge<V, const D: usize>(
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
    ridge: &SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>,
) -> Result<SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>, FlipError> {
    if !ridge.iter().all(|v| simplex.contains_vertex(*v)) {
        return Err(FlipError::InvalidRidgeAdjacency { simplex_key });
    }

    let mut extras: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> =
        SmallBuffer::with_capacity(2);
    for &vkey in simplex.vertices() {
        if !ridge.contains(&vkey) {
            extras.push(vkey);
        }
    }
    Ok(extras)
}

/// Identifies the one opposite vertex needed to complete a k=3 cavity cycle.
pub(super) fn missing_opposite_for_simplex(
    extras: &[VertexKey; 2],
    opposites: &[VertexKey; 3],
) -> Option<VertexKey> {
    opposites
        .iter()
        .copied()
        .find(|v| *v != extras[0] && *v != extras[1])
}

/// Walks the neighbor graph around a ridge so k=3 context construction uses the
/// local star rather than a global incidence scan.
///
/// When `max_simplices` is set, the walk stops after discovering more than that
/// many incident simplices. Repair uses this to reject non-k=3 edge stars as soon
/// as they are known to be too large, while public flip construction leaves the
/// value unset to preserve exact multiplicity diagnostics.
pub(super) fn collect_simplices_around_ridge<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    start_simplex: SimplexKey,
    ridge: &SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>,
    ridge_identity: Option<u64>,
    max_simplices: Option<usize>,
) -> Result<SimplexKeyBuffer, FlipError> {
    let mut queue: SimplexKeyBuffer = SimplexKeyBuffer::new();
    // The common three-cell star fits inline. Promote larger stars once
    // while retaining discovery order in the result.
    let mut visited: Option<FastHashSet<SimplexKey>> = None;
    let mut simplices: SimplexKeyBuffer = SimplexKeyBuffer::new();
    let mut queue_cursor = 0usize;

    queue.push(start_simplex);

    while queue_cursor < queue.len() {
        let simplex_key = queue[queue_cursor];
        queue_cursor += 1;

        if simplices.len() == 4 && visited.is_none() {
            visited = Some(simplices.iter().copied().collect());
        }
        if visited.as_mut().map_or_else(
            || simplices.contains(&simplex_key),
            |seen| !seen.insert(simplex_key),
        ) {
            continue;
        }

        let simplex = tds
            .simplex(simplex_key)
            .ok_or(FlipError::MissingSimplex { simplex_key })?;
        if !ridge.iter().all(|v| simplex.contains_vertex(*v)) {
            return Err(FlipError::InvalidRidgeAdjacency { simplex_key });
        }

        let mut omit_indices: SmallBuffer<usize, 2> = SmallBuffer::with_capacity(2);
        for (i, &vkey) in simplex.vertices().iter().enumerate() {
            if !ridge.contains(&vkey) {
                omit_indices.push(i);
            }
        }
        if omit_indices.len() != 2 {
            return Err(FlipError::InvalidRidgeAdjacency { simplex_key });
        }
        if ridge_identity.is_some_and(|key| {
            simplex_face_key(
                simplex,
                (0..simplex.number_of_vertices()).filter(|slot| !omit_indices.contains(slot)),
            ) != key
        }) {
            return Err(FlipError::InvalidRidgeAdjacency { simplex_key });
        }

        simplices.push(simplex_key);
        if max_simplices.is_some_and(|limit| simplices.len() > limit) {
            return Ok(simplices);
        }

        for &omit_idx in &omit_indices {
            if let Some(neighbor_key) = simplex.neighbor_key(omit_idx).flatten() {
                let Some(neighbor_simplex) = tds.simplex(neighbor_key) else {
                    return Err(FlipError::DanglingRidgeNeighbor {
                        simplex_key,
                        neighbor_key,
                    });
                };
                if !ridge.iter().all(|v| neighbor_simplex.contains_vertex(*v)) {
                    return Err(FlipError::InvalidRidgeAdjacency {
                        simplex_key: neighbor_key,
                    });
                }
                queue.push(neighbor_key);
            }
        }
    }

    Ok(simplices)
}

/// Returns a vertex's Euclidean point without applying topology-frame lifting.
pub(super) fn vertex_point<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    vertex_key: VertexKey,
) -> Result<Point<D>, FlipError> {
    let vertex = tds
        .vertex(vertex_key)
        .ok_or(FlipError::MissingVertex { vertex_key })?;
    Ok(*vertex.point())
}

/// Converts vertex keys to Euclidean points for predicates that do not need a
/// periodic frame.
pub(super) fn vertices_to_points<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    vertices: &[VertexKey],
) -> Result<SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE>, FlipError> {
    let mut points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> =
        SmallBuffer::with_capacity(vertices.len());
    for &vkey in vertices {
        points.push(vertex_point(tds, vkey)?);
    }
    Ok(points)
}

/// Builds predicate points in one periodic frame so quotient-simplex coordinates
/// compare as lifted representatives.
pub(super) fn vertices_to_points_with_optional_lift<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology_model: &GlobalTopologyModelAdapter<D>,
    vertices: &[VertexKey],
    source_simplex: Option<SimplexKey>,
    source_simplices: &[SimplexKey],
) -> Result<SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE>, FlipError> {
    let mut points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> =
        SmallBuffer::with_capacity(vertices.len());
    for &vkey in vertices {
        points.push(vertex_point_lifted_into_simplex(
            tds,
            topology_model,
            vkey,
            source_simplex,
            source_simplices,
        )?);
    }
    Ok(points)
}

/// Applies a simplex-local periodic offset when the vertex is already present in
/// the selected source simplex.
pub(super) fn vertex_point_with_optional_lift<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology_model: &GlobalTopologyModelAdapter<D>,
    vertex_key: VertexKey,
    source_simplex: Option<SimplexKey>,
) -> Result<Point<D>, FlipError> {
    let periodic_offset = if topology_model.supports_periodic_orientation_offsets() {
        match source_simplex {
            Some(simplex_key) => periodic_offset_for_simplex_vertex(tds, simplex_key, vertex_key)?,
            None => None,
        }
    } else {
        None
    };
    lift_vertex_point(tds, topology_model, vertex_key, periodic_offset)
}

/// Lifts a vertex into a target simplex's frame, aligning from neighboring source
/// simplices instead of falling back to bare periodic coordinates.
pub(super) fn vertex_point_lifted_into_simplex<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology_model: &GlobalTopologyModelAdapter<D>,
    vertex_key: VertexKey,
    target_simplex: Option<SimplexKey>,
    source_simplices: &[SimplexKey],
) -> Result<Point<D>, FlipError> {
    let Some(target_simplex_key) = target_simplex else {
        return vertex_point_with_optional_lift(tds, topology_model, vertex_key, None);
    };

    if !topology_model.supports_periodic_orientation_offsets() {
        return lift_vertex_point(tds, topology_model, vertex_key, None);
    }

    let offset =
        periodic_offset_lifted_into_simplex(tds, vertex_key, target_simplex_key, source_simplices)?;
    lift_vertex_point(tds, topology_model, vertex_key, Some(offset))
}

/// Aligns a vertex's periodic offset into a target simplex frame.
pub(super) fn periodic_offset_lifted_into_simplex<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    vertex_key: VertexKey,
    target_simplex_key: SimplexKey,
    source_simplices: &[SimplexKey],
) -> Result<[i8; D], FlipError> {
    let target_offset = periodic_offset_for_simplex_vertex(tds, target_simplex_key, vertex_key)?;
    if let Some(offset) = target_offset {
        return Ok(offset);
    }

    let target_simplex = tds
        .simplex(target_simplex_key)
        .ok_or(FlipError::MissingSimplex {
            simplex_key: target_simplex_key,
        })?;
    let target_offsets = periodic_offsets_or_zero_frame(target_simplex_key, target_simplex)?;

    for &source_simplex_key in source_simplices {
        let Some(source_simplex) = tds.simplex(source_simplex_key) else {
            continue;
        };
        if !source_simplex.contains_vertex(vertex_key) {
            continue;
        }
        let source_offsets = periodic_offsets_or_zero_frame(source_simplex_key, source_simplex)?;
        let Some(source_vertex_offset) = consistent_periodic_vertex_offset(
            source_simplex_key,
            vertex_key,
            source_simplex.vertices(),
            source_offsets.as_ref(),
        )?
        else {
            continue;
        };
        let shared_indices = shared_vertex_indices(target_simplex, source_simplex);
        if shared_indices.is_empty() {
            continue;
        }
        let mut aligned_offset: Option<[i8; D]> = None;
        for (target_shared_index, source_shared_index) in shared_indices {
            let target_offset = target_offsets[target_shared_index];
            let source_offset = source_offsets[source_shared_index];
            let candidate_offset =
                align_periodic_offset(source_vertex_offset, source_offset, target_offset)?;
            if let Some(expected_offset) = aligned_offset {
                if candidate_offset != expected_offset {
                    return Err(FlipContextError::ConflictingPeriodicFrameTranslation {
                        vertex_key,
                        source_simplex_key,
                        target_simplex_key,
                        expected_offset: expected_offset.into(),
                        found_offset: candidate_offset.into(),
                    }
                    .into());
                }
            } else {
                aligned_offset = Some(candidate_offset);
            }
        }
        if let Some(offset) = aligned_offset {
            return Ok(offset);
        }
    }

    Err(FlipContextError::PeriodicVertexAlignmentFailed {
        vertex_key,
        target_simplex_key,
    }
    .into())
}

/// Centralizes topology-model lifting so missing vertices and non-liftable
/// offsets become typed flip errors.
pub(super) fn lift_vertex_point<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology_model: &GlobalTopologyModelAdapter<D>,
    vertex_key: VertexKey,
    periodic_offset: Option<[i8; D]>,
) -> Result<Point<D>, FlipError> {
    let vertex = tds
        .vertex(vertex_key)
        .ok_or(FlipError::MissingVertex { vertex_key })?;
    let lifted_coords = topology_model
        .lift_for_orientation(*vertex.point().coords(), periodic_offset)
        .map_err(|source| FlipPredicateError::PeriodicVertexLift { vertex_key, source })?;
    Point::try_new(lifted_coords).map_err(|source| {
        FlipPredicateError::PeriodicLiftedPointValidation { vertex_key, source }.into()
    })
}

/// Looks up the offset paired with a vertex slot, preserving the invariant that
/// periodic offsets are indexed exactly like simplex vertices.
pub(super) fn periodic_offset_for_simplex_vertex<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
    vertex_key: VertexKey,
) -> Result<Option<[i8; D]>, FlipError> {
    let simplex = tds
        .simplex(simplex_key)
        .ok_or(FlipError::MissingSimplex { simplex_key })?;
    let offsets = periodic_offsets_or_zero_frame(simplex_key, simplex)?;
    consistent_periodic_vertex_offset(
        simplex_key,
        vertex_key,
        simplex.vertices(),
        offsets.as_ref(),
    )
}

/// Rejects an ambiguous lifted representative instead of selecting whichever
/// repeated vertex slot happens to appear first.
fn consistent_periodic_vertex_offset<const D: usize>(
    simplex_key: SimplexKey,
    vertex_key: VertexKey,
    vertices: &[VertexKey],
    offsets: &[[i8; D]],
) -> Result<Option<[i8; D]>, FlipError> {
    let mut matching_offsets = vertices
        .iter()
        .zip(offsets)
        .filter_map(|(&candidate, &offset)| (candidate == vertex_key).then_some(offset));
    let Some(expected_offset) = matching_offsets.next() else {
        return Ok(None);
    };
    for found_offset in matching_offsets {
        if found_offset != expected_offset {
            return Err(FlipContextError::ConflictingPeriodicVertexOffset {
                simplex_key,
                vertex_key,
                expected_offset: expected_offset.into(),
                found_offset: found_offset.into(),
            }
            .into());
        }
    }
    Ok(Some(expected_offset))
}

/// Borrows stored periodic offsets, or treats a periodic simplex without explicit
/// offsets as a zero-offset frame.
pub(super) fn periodic_offsets_or_zero_frame<V, const D: usize>(
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
) -> Result<Cow<'_, [[i8; D]]>, FlipError> {
    let offsets = simplex.periodic_vertex_offsets().map_or_else(
        // The fallback frame is synthesized locally, so `Cow::Owned` keeps the
        // temporary vector alive while the stored-offset path can stay borrowed.
        || Cow::Owned(vec![[0_i8; D]; simplex.number_of_vertices()]),
        Cow::Borrowed,
    );
    validate_periodic_offset_len(simplex_key, simplex, offsets.as_ref())?;
    Ok(offsets)
}

/// Rejects malformed quotient simplices before offset indexing can desynchronize
/// vertices from their lifted representatives.
pub(super) fn validate_periodic_offset_len<V, const D: usize>(
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
    offsets: &[[i8; D]],
) -> Result<(), FlipError> {
    if offsets.len() == simplex.number_of_vertices() {
        return Ok(());
    }
    Err(FlipContextError::PeriodicOffsetCountMismatch {
        simplex_key,
        offset_count: offsets.len(),
        vertex_count: simplex.number_of_vertices(),
    }
    .into())
}

/// Finds every common vertex to act as a consistency check when aligning two
/// periodic simplex frames.
pub(super) fn shared_vertex_indices<V, const D: usize>(
    target_simplex: &Simplex<V, D>,
    source_simplex: &Simplex<V, D>,
) -> SmallBuffer<(usize, usize), MAX_PRACTICAL_DIMENSION_SIZE> {
    let mut shared = SmallBuffer::new();
    for (target_index, &target_vertex) in target_simplex.vertices().iter().enumerate() {
        if let Some(source_index) = source_simplex
            .vertices()
            .iter()
            .position(|&source_vertex| source_vertex == target_vertex)
        {
            shared.push((target_index, source_index));
        }
    }
    shared
}

/// Aligns a periodic vertex offset from a source simplex's frame into a target
/// simplex's frame so cross-simplex insphere predicates see consistent lifted
/// coordinates.
pub(super) fn align_periodic_offset<const D: usize>(
    source_vertex_offset: [i8; D],
    source_reference_offset: [i8; D],
    target_reference_offset: [i8; D],
) -> Result<[i8; D], FlipError> {
    let mut aligned = [0_i8; D];
    for axis in 0..D {
        // A common translation can span the entire i8 range even when
        // the aligned vertex is representable. Narrow only the final sum.
        let delta =
            i16::from(target_reference_offset[axis]) - i16::from(source_reference_offset[axis]);
        let offset = i16::from(source_vertex_offset[axis]) + delta;
        aligned[axis] = i8::try_from(offset).map_err(|_| {
            if i8::try_from(delta).is_err() {
                FlipContextError::PeriodicOffsetSubtractionOverflow { axis }
            } else {
                FlipContextError::PeriodicOffsetAdditionOverflow { axis }
            }
        })?;
    }
    Ok(aligned)
}

/// Reuses an existing removed simplex as the predicate frame when the candidate
/// simplex exactly matches that simplex.
pub(super) fn matching_source_simplex<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    vertices: &[VertexKey],
    source_simplices: &[SimplexKey],
) -> Option<SimplexKey> {
    source_simplices.iter().copied().find(|&simplex_key| {
        tds.simplex(simplex_key).is_some_and(|simplex| {
            simplex.number_of_vertices() == vertices.len()
                && vertices
                    .iter()
                    .all(|&vertex_key| simplex.contains_vertex(vertex_key))
        })
    })
}

/// Selects a concrete removed-simplex frame for inverse predicates, where no
/// forward replacement simplex may match exactly.
pub(super) fn removed_simplex_frame(
    source_simplices: &[SimplexKey],
) -> Result<SimplexKey, FlipError> {
    source_simplices
        .first()
        .copied()
        .ok_or_else(|| FlipContextError::MissingRemovedSimplexFrame.into())
}

#[cfg(test)]
pub(super) mod test_support {
    use super::super::RidgeHandle;
    use super::{Simplex, SimplexKey, Tds, VertexKey};

    use crate::core::algorithms::insertion::test_support::repair_neighbor_pointers;
    use crate::core::test_support::{insert_standard_simplex_vertices, unit_vector};
    use crate::vertex;

    use std::iter::once;

    /// Flip fixtures supply finite coordinates and a fresh identity for each vertex.
    fn insert_vertex<const D: usize>(tds: &mut Tds<(), (), D>, coords: [f64; D]) -> VertexKey {
        let vertex = vertex!(coords).expect("finite flip fixture coordinates");
        tds.insert_vertex_with_mapping(vertex)
            .expect("distinct flip fixture vertex")
    }

    /// Flip fixtures supply D + 1 distinct live keys and insert each simplex only once.
    fn insert_simplex<const D: usize>(
        tds: &mut Tds<(), (), D>,
        vertices: Vec<VertexKey>,
    ) -> SimplexKey {
        let simplex = Simplex::try_new_with_data(vertices, None)
            .expect("flip fixture simplex has D + 1 distinct vertices");
        tds.insert_simplex_with_mapping(simplex)
            .expect("distinct flip fixture simplex")
    }

    /// Store the chart offsets with the simplex so tests can distinguish periodic images.
    pub(in crate::core::algorithms::flips) fn insert_periodic_simplex_with_offsets<
        const D: usize,
    >(
        tds: &mut Tds<(), (), D>,
        vertices: Vec<VertexKey>,
        offsets: Vec<[i8; D]>,
    ) -> SimplexKey {
        let mut simplex = Simplex::try_new_with_data(vertices, None)
            .expect("periodic flip fixture has D + 1 distinct vertices");
        simplex
            .set_periodic_vertex_offsets(offsets)
            .expect("one lattice offset per fixture vertex");
        tds.insert_simplex_with_mapping(simplex)
            .expect("distinct periodic flip fixture simplex")
    }

    /// Break coordinate symmetries in flip fixtures with a distinct value on each axis.
    pub(in crate::core::algorithms::flips) fn skewed_point<const D: usize>() -> [f64; D] {
        let mut coords = [0.0; D];
        for (i, coord) in coords.iter_mut().enumerate() {
            let idx = f64::from(u32::try_from(i + 1).expect("index fits in u32"));
            *coord = 0.11 * idx;
        }
        coords
    }

    /// Two simplices share the axis facet. Keep neighbor wiring with the
    /// caller so the invalid inverse-edge test can exercise the raw pair.
    pub(in crate::core::algorithms::flips) fn raw_k2_pair<const D: usize>(
        opposite: f64,
    ) -> (Tds<(), (), D>, SimplexKey, [VertexKey; 2]) {
        let mut tds = Tds::empty();
        let shared: Vec<_> = (0..D)
            .map(|axis| insert_vertex(&mut tds, unit_vector::<D>(axis)))
            .collect();
        let endpoints = [[0.0; D], [opposite; D]].map(|coords| insert_vertex(&mut tds, coords));
        let [first, _] = endpoints.map(|apex| {
            let vertices: Vec<_> = shared.iter().copied().chain(once(apex)).collect();
            insert_simplex(&mut tds, vertices)
        });
        (tds, first, endpoints)
    }

    /// Three 5D simplices cyclically link the same four-vertex ridge.
    pub(in crate::core::algorithms::flips) fn k3_ridge_5d() -> (Tds<(), (), 5>, RidgeHandle) {
        let mut tds = Tds::empty();
        let [r0, r1, r2, r3, a, b]: [VertexKey; 6] = insert_standard_simplex_vertices(&mut tds)
            .try_into()
            .expect("a 5D simplex has six vertices");
        let c = insert_vertex(&mut tds, [0.2, 0.2, 0.2, 0.2, 0.5]);
        let [first, _, _] = [[a, b], [b, c], [c, a]]
            .map(|[u, v]| insert_simplex(&mut tds, vec![r0, r1, r2, r3, u, v]));
        repair_neighbor_pointers(&mut tds).expect("the three simplices form a cyclic ridge link");
        (tds, RidgeHandle::from_validated(first, 4, 5))
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::test_support::{insert_periodic_simplex_with_offsets, skewed_point};
    use super::*;

    use crate::core::algorithms::insertion::test_support::repair_neighbor_pointers;
    use crate::core::test_support::{insert_standard_simplex_vertices, unit_vector};
    use crate::geometry::kernel::AdaptiveKernel;
    use crate::topology::traits::topological_space::ToroidalConstructionMode;
    use crate::vertex;

    use approx::assert_relative_eq;
    use slotmap::KeyData;

    use std::assert_matches;
    use std::f64::consts::TAU;
    use std::iter::once;

    #[test]
    fn ridge_walk_preserves_exact_multiplicity_and_bounded_prefix() {
        let mut tds: Tds<(), (), 3> = Tds::empty();
        let [a, b] = [-1.0, 1.0].map(|z| {
            tds.insert_vertex_with_mapping(vertex!([0.0, 0.0, z]).unwrap())
                .unwrap()
        });
        let ring: Vec<_> = (0..64)
            .map(|i| {
                let angle = f64::from(i) * TAU / 64.0;
                tds.insert_vertex_with_mapping(vertex!([angle.cos(), angle.sin(), 0.0]).unwrap())
                    .unwrap()
            })
            .collect();
        let cells: Vec<_> = (0..ring.len())
            .map(|i| {
                insert_plain_simplex(&mut tds, vec![a, b, ring[i], ring[(i + 1) % ring.len()]])
            })
            .collect();
        tds.assign_neighbors().unwrap();
        let ridge = [a, b].into_iter().collect();
        let walk =
            |limit| collect_simplices_around_ridge(&tds, cells[0], &ridge, None, limit).unwrap();
        let all = walk(None);
        assert_eq!(all.len(), cells.len());
        assert!(cells.iter().all(|key| all.contains(key)));
        assert_eq!(walk(Some(3)).as_slice(), &all[..4]);
    }

    #[test]
    fn collect_simplices_around_ridge_reports_invalid_neighbor_key() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let ridge_vertex = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let start_vertices = vec![
            ridge_vertex,
            tds.insert_vertex_with_mapping(vertex!([1.0, 0.0]).unwrap())
                .unwrap(),
            tds.insert_vertex_with_mapping(vertex!([0.0, 1.0]).unwrap())
                .unwrap(),
        ];
        let neighbor_vertices = vec![
            tds.insert_vertex_with_mapping(vertex!([2.0, 0.0]).unwrap())
                .unwrap(),
            tds.insert_vertex_with_mapping(vertex!([2.0, 1.0]).unwrap())
                .unwrap(),
            tds.insert_vertex_with_mapping(vertex!([3.0, 0.0]).unwrap())
                .unwrap(),
        ];
        let start_simplex = insert_plain_simplex(&mut tds, start_vertices);
        let neighbor_simplex = insert_plain_simplex(&mut tds, neighbor_vertices);
        let omit_index = tds
            .simplex(start_simplex)
            .unwrap()
            .vertices()
            .iter()
            .position(|&candidate| candidate != ridge_vertex)
            .unwrap();
        let mut neighbors = [None; 3];
        neighbors[omit_index] = Some(neighbor_simplex);
        tds.simplex_mut(start_simplex)
            .unwrap()
            .set_neighbors_from_keys(neighbors)
            .unwrap();
        let ridge: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> =
            once(ridge_vertex).collect();

        let error = collect_simplices_around_ridge(&tds, start_simplex, &ridge, None, None)
            .expect_err("neighbor without the full ridge should be rejected");

        assert_eq!(
            error,
            FlipError::InvalidRidgeAdjacency {
                simplex_key: neighbor_simplex,
            }
        );
    }

    #[test]
    fn consistent_periodic_vertex_offset_accepts_agreeing_repeated_slots() {
        let simplex_key = SimplexKey::from(KeyData::from_ffi(1));
        let vertex_key = VertexKey::from(KeyData::from_ffi(2));

        let result = consistent_periodic_vertex_offset(
            simplex_key,
            vertex_key,
            &[vertex_key, vertex_key],
            &[[1, -1], [1, -1]],
        );

        assert_eq!(result.unwrap(), Some([1, -1]));
    }

    #[test]
    fn periodic_source_alignment_rejects_conflicting_repeated_vertex_offsets() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let shared_vertex = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let repeated_vertex = tds
            .insert_vertex_with_mapping(vertex!([0.5, 0.0]).unwrap())
            .unwrap();
        let target_vertices = vec![
            shared_vertex,
            tds.insert_vertex_with_mapping(vertex!([0.0, 0.5]).unwrap())
                .unwrap(),
            tds.insert_vertex_with_mapping(vertex!([0.5, 0.5]).unwrap())
                .unwrap(),
        ];
        let target_simplex =
            insert_periodic_simplex_with_offsets(&mut tds, target_vertices, vec![[0, 0]; 3]);
        let source_simplex = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_periodic(
                    vec![shared_vertex, repeated_vertex, repeated_vertex],
                    vec![[0, 0], [0, 0], [1, 0]],
                )
                .expect("distinct lifted identities should form a periodic simplex"),
            )
            .unwrap();

        let error = periodic_offset_lifted_into_simplex(
            &tds,
            repeated_vertex,
            target_simplex,
            &[source_simplex],
        )
        .expect_err("conflicting repeated representatives should be rejected");

        assert_matches!(
            error,
            FlipError::InvalidFlipContext { ref reason }
                if matches!(
                    reason.as_ref(),
                    FlipContextError::ConflictingPeriodicVertexOffset {
                        simplex_key,
                        vertex_key,
                        expected_offset,
                        found_offset,
                    } if *simplex_key == source_simplex
                        && *vertex_key == repeated_vertex
                        && expected_offset == &[0, 0]
                        && found_offset == &[1, 0]
                )
        );
    }

    macro_rules! gen_align_periodic_offset_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_align_periodic_offset_identity_ $dim d>]() {
                    // Same reference offset in source and target -> no change.
                    let mut source_vertex_offset = [0_i8; $dim];
                    source_vertex_offset[$dim - 1] = 1;
                    let result = align_periodic_offset(
                        source_vertex_offset,
                        [0_i8; $dim],
                        [0_i8; $dim],
                    )
                    .unwrap();
                    assert_eq!(result, source_vertex_offset);
                }

                #[test]
                fn [<test_align_periodic_offset_shifts_by_delta_ $dim d>]() {
                    // delta = target reference - source reference.
                    let mut source_vertex_offset = [0_i8; $dim];
                    source_vertex_offset[0] = 1;
                    let mut target_reference_offset = [0_i8; $dim];
                    target_reference_offset[$dim - 1] = 1;
                    let mut expected = source_vertex_offset;
                    expected[$dim - 1] = expected[$dim - 1].saturating_add(1);

                    let result = align_periodic_offset(
                        source_vertex_offset,
                        [0_i8; $dim],
                        target_reference_offset,
                    )
                    .unwrap();
                    assert_eq!(result, expected);
                }

                #[test]
                fn [<test_align_periodic_offset_negative_delta_ $dim d>]() {
                    let source_vertex_offset = [1_i8; $dim];
                    let mut source_reference_offset = [0_i8; $dim];
                    source_reference_offset[0] = 1;
                    let mut expected = source_vertex_offset;
                    expected[0] = 0;

                    let result = align_periodic_offset(
                        source_vertex_offset,
                        source_reference_offset,
                        [0_i8; $dim],
                    )
                    .unwrap();
                    assert_eq!(result, expected);
                }

                #[test]
                fn [<test_align_periodic_offset_wide_translation_ $dim d>]() {
                    for (source, target) in [(i8::MIN, i8::MAX), (i8::MAX, i8::MIN)] {
                        let aligned = align_periodic_offset([source; $dim], [source; $dim], [target; $dim]);
                        assert_eq!(aligned.unwrap(), [target; $dim]);
                    }
                }

                #[test]
                fn [<test_align_periodic_offset_subtraction_overflow_ $dim d>]() {
                    for axis in 0..$dim {
                        // i8::MIN - 1 overflows.
                        let mut source_reference_offset = [0_i8; $dim];
                        source_reference_offset[axis] = 1;
                        let mut target_reference_offset = [0_i8; $dim];
                        target_reference_offset[axis] = i8::MIN;

                        let result = align_periodic_offset(
                            [0_i8; $dim],
                            source_reference_offset,
                            target_reference_offset,
                        );
                        assert_eq!(result, Err(FlipContextError::PeriodicOffsetSubtractionOverflow { axis }.into()));
                    }
                }

                #[test]
                fn [<test_align_periodic_offset_addition_overflow_ $dim d>]() {
                    for axis in 0..$dim {
                        // i8::MAX + 1 overflows.
                        let mut source_vertex_offset = [0_i8; $dim];
                        source_vertex_offset[axis] = i8::MAX;
                        let mut target_reference_offset = [0_i8; $dim];
                        target_reference_offset[axis] = 1;

                        let result = align_periodic_offset(
                            source_vertex_offset,
                            [0_i8; $dim],
                            target_reference_offset,
                        );
                        assert_eq!(result, Err(FlipContextError::PeriodicOffsetAdditionOverflow { axis }.into()));
                    }
                }
            }
        };
    }

    gen_align_periodic_offset_tests!(2);
    gen_align_periodic_offset_tests!(3);
    gen_align_periodic_offset_tests!(4);
    gen_align_periodic_offset_tests!(5);

    fn toroidal_model<const D: usize>() -> GlobalTopologyModelAdapter<D> {
        GlobalTopology::try_toroidal([1.0; D], ToroidalConstructionMode::PeriodicImagePoint)
            .unwrap()
            .model()
    }

    #[test]
    fn k1_periodic_preflight_uses_lifted_repeated_vertex_slots() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let repeated_vertex = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let other_vertex = tds
            .insert_vertex_with_mapping(vertex!([0.0, 1.0]).unwrap())
            .unwrap();
        let simplex = Simplex::try_new_periodic(
            vec![repeated_vertex, other_vertex, repeated_vertex],
            vec![[0, 0], [0, 0], [1, 0]],
        )
        .expect("distinct lifted identities should form a periodic simplex");
        let simplex_key = tds.insert_simplex_with_mapping(simplex).unwrap();
        let topology_model = toroidal_model::<2>();
        let interior_candidate = vertex!([0.25, 0.25]).unwrap();

        let (feasibility, offset) = validate_bistellar_flip_k1_insert(
            &tds,
            &topology_model,
            simplex_key,
            &interior_candidate,
        )
        .expect("lifted replacement simplices should be non-degenerate");
        assert_eq!(feasibility.kind, BistellarFlipKind::from_validated(1, 2));
        assert_eq!(offset, Some([0, 0]));

        let boundary_candidate = vertex!([0.5, 0.0]).unwrap();
        assert_eq!(
            validate_bistellar_flip_k1_insert(
                &tds,
                &topology_model,
                simplex_key,
                &boundary_candidate,
            )
            .expect_err("candidate on a lifted facet should be degenerate"),
            FlipError::DegenerateSimplex
        );

        let exterior_candidate = vertex!([0.9, 0.25]).unwrap();

        let error = validate_bistellar_flip_k1_insert(
            &tds,
            &topology_model,
            simplex_key,
            &exterior_candidate,
        )
        .expect_err("candidate should cross the facet opposite slot zero");

        assert_eq!(
            FlipFailureKind::from(&error),
            FlipFailureKind::K1InsertionOutsideSimplex
        );
        assert_matches!(
            error,
            FlipError::K1InsertionOutsideSimplex {
                simplex_key: rejected,
                opposite_vertex,
                opposite_vertex_index: 0,
            } if rejected == simplex_key && opposite_vertex == repeated_vertex
        );
    }

    #[test]
    fn k1_periodic_preflight_excludes_overflowing_images_outside_finite_bounds() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let vertices = vec![
            tds.insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
                .unwrap(),
            tds.insert_vertex_with_mapping(vertex!([0.0, 0.5]).unwrap())
                .unwrap(),
            tds.insert_vertex_with_mapping(vertex!([1.0, 0.0]).unwrap())
                .unwrap(),
        ];
        let simplex = Simplex::try_new_periodic(vertices, vec![[1, 0], [0, 0], [0, 0]]).unwrap();
        let simplex_key = tds.insert_simplex_with_mapping(simplex).unwrap();
        let topology_model = GlobalTopology::try_toroidal(
            [f64::MAX, 1.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        )
        .unwrap()
        .model();
        let candidate = vertex!([f64::MAX, 0.25]).unwrap();

        let error =
            validate_bistellar_flip_k1_insert(&tds, &topology_model, simplex_key, &candidate)
                .expect_err("every finite image lies outside this simplex");
        assert_matches!(
            error,
            FlipError::K1InsertionOutsideSimplex { simplex_key: rejected, .. }
                if rejected == simplex_key
        );
    }

    #[test]
    fn k1_periodic_preflight_rejects_degenerate_lifted_source() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let vertices = vec![
            tds.insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
                .unwrap(),
            tds.insert_vertex_with_mapping(vertex!([0.25, 0.0]).unwrap())
                .unwrap(),
            tds.insert_vertex_with_mapping(vertex!([0.75, 0.0]).unwrap())
                .unwrap(),
        ];
        let simplex = Simplex::try_new_periodic(vertices, vec![[0, 0]; 3]).unwrap();
        let simplex_key = tds.insert_simplex_with_mapping(simplex).unwrap();
        let topology_model = toroidal_model::<2>();
        let candidate = vertex!([0.5, 0.25]).unwrap();

        assert_eq!(
            validate_bistellar_flip_k1_insert(&tds, &topology_model, simplex_key, &candidate,)
                .expect_err("degenerate lifted source should fail preflight"),
            FlipError::DegenerateSimplex
        );
    }

    fn check_k1_periodic_wrapping_and_slot_order<const D: usize>() {
        // Lifted simplex: a=(-1/4,...,-1/4), a+(1/2)e_i.
        // The candidate (-3/16,...,-3/16) has exact barycentric coordinates
        // 1/8 at each axis vertex and 1-D/8 at a, all positive for D=2..5.
        // Its canonical representative is (13/16,...,13/16).
        for rotation in 0..=D {
            let mut tds: Tds<(), (), D> = Tds::empty();
            let mut vertices = vec![
                tds.insert_vertex_with_mapping(vertex!([0.75; D]).unwrap())
                    .unwrap(),
            ];
            let mut offsets = vec![[-1; D]];
            for axis in 0..D {
                let mut coords = [0.75; D];
                coords[axis] = 0.25;
                vertices.push(
                    tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                        .unwrap(),
                );
                let mut offset = [-1; D];
                offset[axis] = 0;
                offsets.push(offset);
            }
            vertices.rotate_left(rotation);
            offsets.rotate_left(rotation);
            let simplex_key = tds
                .insert_simplex_with_mapping(Simplex::try_new_periodic(vertices, offsets).unwrap())
                .unwrap();
            let model = toroidal_model::<D>();
            let lifted = vertex!([-0.1875; D]).unwrap();
            let (_, lifted_offset) =
                validate_bistellar_flip_k1_insert(&tds, &model, simplex_key, &lifted).unwrap();
            assert_eq!(lifted_offset, Some([0; D]));

            let canonical = vertex!([0.8125; D]).unwrap();
            let uuid = canonical.uuid();
            let bits = canonical.point().coords().map(f64::to_bits);
            let (_, chosen_offset) =
                validate_bistellar_flip_k1_insert(&tds, &model, simplex_key, &canonical).unwrap();
            assert_eq!(chosen_offset, Some([-1; D]));
            let info = apply_bistellar_flip_k1_raw(
                &model,
                &mut tds,
                simplex_key,
                canonical,
                chosen_offset,
            )
            .unwrap();
            let inserted = tds.vertex_key_from_uuid(&uuid).unwrap();
            assert_eq!(
                tds.vertex(inserted)
                    .unwrap()
                    .point()
                    .coords()
                    .map(f64::to_bits),
                bits
            );
            assert_eq!(tds.vertex(inserted).unwrap().uuid(), uuid);
            for key in info.new_simplices {
                let simplex = tds.simplex(key).unwrap();
                let slot = simplex
                    .vertices()
                    .iter()
                    .position(|&key| key == inserted)
                    .unwrap();
                assert_eq!(simplex.periodic_vertex_offsets().unwrap()[slot], [-1; D]);
            }
            tds.is_valid().unwrap();
        }
    }

    #[test]
    fn k1_periodic_wrapping_and_slot_order_2d_through_5d() {
        check_k1_periodic_wrapping_and_slot_order::<2>();
        check_k1_periodic_wrapping_and_slot_order::<3>();
        check_k1_periodic_wrapping_and_slot_order::<4>();
        check_k1_periodic_wrapping_and_slot_order::<5>();
    }

    fn k1_periodic_scaled_simplex<const D: usize>(scale: f64) -> (Tds<(), (), D>, SimplexKey) {
        let mut tds = Tds::empty();
        let mut vertices = vec![
            tds.insert_vertex_with_mapping(vertex!([0.0; D]).unwrap())
                .unwrap(),
        ];
        for axis in 0..D {
            let mut coords = [0.0; D];
            coords[axis] = scale;
            vertices.push(
                tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                    .unwrap(),
            );
        }
        let key = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_periodic(vertices, vec![[0; D]; D + 1]).unwrap(),
            )
            .unwrap();
        repair_neighbor_pointers(&mut tds).unwrap();
        (tds, key)
    }

    #[test]
    fn k1_periodic_raw_requires_selected_image_and_rolls_back() {
        let (mut tds, simplex_key) = k1_periodic_scaled_simplex::<2>(1.0);
        tds.is_valid().unwrap();
        let before = serde_json::to_value(&tds).unwrap();
        let candidate = vertex!([0.25; 2]).unwrap();
        let uuid = candidate.uuid();
        {
            let mut transaction = TdsRollbackTransaction::begin(&mut tds);
            let error = apply_bistellar_flip_k1_raw(
                &GlobalTopology::Euclidean.model(),
                transaction.tds_mut(),
                simplex_key,
                candidate,
                None,
            )
            .unwrap_err();
            assert_matches!(error, FlipError::InvalidFlipContext { reason } if matches!(*reason, FlipContextError::MissingInsertedVertexPeriodicOffset { simplex_key: key, .. } if key == simplex_key));
        }
        assert_eq!(serde_json::to_value(&tds).unwrap(), before);
        assert!(tds.vertex_key_from_uuid(&uuid).is_none());
        tds.is_valid().unwrap();
    }

    #[test]
    fn k1_periodic_preflight_rejects_ambiguous_images() {
        let (tds, simplex_key) = k1_periodic_scaled_simplex::<2>(3.0);
        let before = serde_json::to_value(&tds).unwrap();
        // Both (1/4,1/4) and (5/4,1/4) are strictly inside x+y<3.
        let error = validate_bistellar_flip_k1_insert(
            &tds,
            &toroidal_model(),
            simplex_key,
            &vertex!([0.25; 2]).unwrap(),
        )
        .unwrap_err();
        assert_matches!(error, FlipError::PredicateFailure { reason } if matches!(*reason, FlipPredicateError::K1PeriodicImageAmbiguous { simplex_key: key } if key == simplex_key));
        assert_eq!(serde_json::to_value(&tds).unwrap(), before);
    }

    #[test]
    fn k1_periodic_preflight_rejects_unrepresentable_image_bounds() {
        let (tds, simplex_key) = k1_periodic_scaled_simplex::<2>(1.0);
        let before = serde_json::to_value(&tds).unwrap();
        // The unique interior image is (1/4,1/4), requiring offset +129.
        let error = validate_bistellar_flip_k1_insert(
            &tds,
            &toroidal_model(),
            simplex_key,
            &vertex!([-128.75, 0.25]).unwrap(),
        )
        .unwrap_err();
        assert_matches!(error, FlipError::PredicateFailure { reason } if matches!(*reason, FlipPredicateError::K1PeriodicImageOffsetRange { simplex_key: key, axis: 0 } if key == simplex_key));
        assert_eq!(serde_json::to_value(&tds).unwrap(), before);
    }

    #[test]
    fn k1_periodic_preflight_bounds_cartesian_search() {
        let (tds, simplex_key) = k1_periodic_scaled_simplex::<3>(17.0);
        let before = serde_json::to_value(&tds).unwrap();
        // 17 choices on each axis exceed the 4096-image predicate budget.
        let error = validate_bistellar_flip_k1_insert(
            &tds,
            &toroidal_model(),
            simplex_key,
            &vertex!([0.25; 3]).unwrap(),
        )
        .unwrap_err();
        assert_matches!(error, FlipError::PredicateFailure { reason } if matches!(*reason, FlipPredicateError::K1PeriodicImageSearchLimit { simplex_key: key, limit: 4096 } if key == simplex_key));
        assert_eq!(serde_json::to_value(&tds).unwrap(), before);
    }

    fn insert_periodic_simplex_with_lifted_vertex<const D: usize>(
        tds: &mut Tds<(), (), D>,
        vertices: Vec<VertexKey>,
        lifted_vertex: VertexKey,
    ) -> SimplexKey {
        let mut offsets = vec![[0_i8; D]; vertices.len()];
        if let Some(index) = vertices.iter().position(|&vkey| vkey == lifted_vertex) {
            offsets[index][0] = 1;
        }
        insert_periodic_simplex_with_offsets(tds, vertices, offsets)
    }

    fn insert_plain_simplex<const D: usize>(
        tds: &mut Tds<(), (), D>,
        vertices: Vec<VertexKey>,
    ) -> SimplexKey {
        tds.insert_simplex_with_mapping(Simplex::try_new_with_data(vertices, None).unwrap())
            .unwrap()
    }

    fn assert_dangling_vertex_incidence(
        err: &FlipError,
        expected_vertex: VertexKey,
        expected_simplex: SimplexKey,
    ) {
        assert_matches!(
            err,
            FlipError::DanglingVertexIncidence {
                vertex_key,
                simplex_key,
            } if *vertex_key == expected_vertex && *simplex_key == expected_simplex
        );
    }

    macro_rules! gen_k2_edge_adjacency_validation_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<build_k2_inverse_context_rejects_missing_endpoint_incidence_as_adjacency_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let vertices = insert_standard_simplex_vertices(&mut tds);
                    let simplex_key = insert_plain_simplex(&mut tds, vertices.clone());
                    tds.clear_vertex_incidence_for_test(vertices[1]);

                    let edge = EdgeKey::from_validated_endpoints(vertices[0], vertices[1]);
                    let err = build_k2_flip_context_from_edge(&tds, edge).unwrap_err();

                    assert_matches!(
                        err,
                        FlipError::InvalidEdgeAdjacency { reason }
                            if matches!(
                                reason.as_ref(),
                                FlipEdgeAdjacencyError::MissingVertexIncidence {
                                    vertex_key,
                                    simplex_key: reported_simplex,
                                } if *vertex_key == vertices[1] && *reported_simplex == simplex_key
                            )
                    );
                }

                #[test]
                fn [<build_k2_inverse_context_rejects_missing_edge_incidence_as_adjacency_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let vertices = insert_standard_simplex_vertices(&mut tds);
                    insert_plain_simplex(&mut tds, vertices.clone());
                    tds.clear_vertex_incidence_for_test(vertices[0]);
                    tds.clear_vertex_incidence_for_test(vertices[1]);

                    let edge = EdgeKey::from_validated_endpoints(vertices[0], vertices[1]);
                    let err = build_k2_flip_context_from_edge(&tds, edge).unwrap_err();

                    assert_matches!(
                        err,
                        FlipError::InvalidEdgeAdjacency { reason }
                            if matches!(
                                reason.as_ref(),
                                FlipEdgeAdjacencyError::MissingEdgeIncidence { v0, v1 }
                                    if (*v0, *v1) == edge.endpoints()
                            )
                    );
                }

                #[test]
                fn [<build_k2_inverse_context_rejects_vertex_incidence_mismatch_as_adjacency_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let vertices = insert_standard_simplex_vertices(&mut tds);
                    insert_plain_simplex(&mut tds, vertices.clone());
                    let mut extra_coords = [0.0_f64; $dim];
                    extra_coords[0] = 2.0;
                    let extra_vertex = tds
                        .insert_vertex_with_mapping(vertex!(extra_coords).unwrap())
                        .unwrap();
                    let mut mismatched_vertices = vertices[1..].to_vec();
                    mismatched_vertices.push(extra_vertex);
                    let mismatched_simplex = insert_plain_simplex(&mut tds, mismatched_vertices);
                    tds.add_simplex_to_vertex_incidence_for_test(vertices[0], mismatched_simplex);

                    let edge = EdgeKey::from_validated_endpoints(vertices[0], vertices[1]);
                    let err = build_k2_flip_context_from_edge(&tds, edge).unwrap_err();

                    assert_matches!(
                        err,
                        FlipError::InvalidEdgeAdjacency { reason }
                            if matches!(
                                reason.as_ref(),
                                FlipEdgeAdjacencyError::VertexIncidenceMismatch {
                                    vertex_key,
                                    simplex_key,
                                } if *vertex_key == vertices[0] && *simplex_key == mismatched_simplex
                            )
                    );
                }
            }
        };
    }

    gen_k2_edge_adjacency_validation_tests!(3);
    gen_k2_edge_adjacency_validation_tests!(4);
    gen_k2_edge_adjacency_validation_tests!(5);

    macro_rules! gen_stale_incidence_context_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<find_surviving_coface_rejects_stale_incidence_key_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let vertices = insert_standard_simplex_vertices(&mut tds);
                    let stale_simplex = insert_plain_simplex(&mut tds, vertices.clone());
                    tds.remove_simplex_storage_only_for_test(stale_simplex);

                    let err = find_surviving_coface(
                        &tds,
                        &vertices[..2],
                        None,
                        &SimplexKeyBuffer::new(),
                    )
                    .unwrap_err();

                    assert_dangling_vertex_incidence(&err, vertices[0], stale_simplex);
                }

                #[test]
                fn [<build_k1_inverse_context_rejects_stale_incidence_before_multiplicity_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let vertices = insert_standard_simplex_vertices(&mut tds);
                    let stale_simplex = insert_plain_simplex(&mut tds, vertices.clone());
                    tds.remove_simplex_storage_only_for_test(stale_simplex);

                    let err = build_k1_inverse_context(&tds, vertices[0]).unwrap_err();

                    assert_dangling_vertex_incidence(&err, vertices[0], stale_simplex);
                }
            }
        };
    }

    macro_rules! gen_k2_stale_incidence_context_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<build_k2_inverse_context_rejects_stale_incidence_key_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let vertices = insert_standard_simplex_vertices(&mut tds);
                    let stale_simplex = insert_plain_simplex(&mut tds, vertices.clone());
                    tds.remove_simplex_storage_only_for_test(stale_simplex);

                    let edge = EdgeKey::from_validated_endpoints(vertices[0], vertices[1]);
                    let err = build_k2_flip_context_from_edge(&tds, edge).unwrap_err();

                    assert_dangling_vertex_incidence(&err, vertices[0], stale_simplex);
                }
            }
        };
    }

    macro_rules! gen_k3_stale_incidence_context_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<build_k3_inverse_context_rejects_stale_incidence_key_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let vertices = insert_standard_simplex_vertices(&mut tds);
                    let stale_simplex = insert_plain_simplex(&mut tds, vertices.clone());
                    tds.remove_simplex_storage_only_for_test(stale_simplex);

                    let triangle =
                        TriangleHandle::try_new(vertices[0], vertices[1], vertices[2]).unwrap();
                    let err = build_k3_flip_context_from_triangle(&tds, triangle).unwrap_err();

                    assert_dangling_vertex_incidence(&err, vertices[0], stale_simplex);
                }
            }
        };
    }

    gen_stale_incidence_context_tests!(2);
    gen_stale_incidence_context_tests!(3);
    gen_stale_incidence_context_tests!(4);
    gen_stale_incidence_context_tests!(5);
    gen_k2_stale_incidence_context_tests!(3);
    gen_k2_stale_incidence_context_tests!(4);
    gen_k2_stale_incidence_context_tests!(5);
    gen_k3_stale_incidence_context_tests!(4);
    gen_k3_stale_incidence_context_tests!(5);

    fn periodic_helper_vertices<const D: usize>(
        tds: &mut Tds<(), (), D>,
        count: usize,
    ) -> Vec<VertexKey> {
        (0..count)
            .map(|index| {
                let mut coords = [0.0; D];
                coords[index % D] =
                    0.05 * f64::from(u32::try_from(index + 1).expect("test index fits in u32"));
                let next_index = (index + 1) % D;
                coords[next_index] = 0.01_f64.mul_add(
                    f64::from(u32::try_from(index + 2).expect("test index fits in u32")),
                    coords[next_index],
                );
                tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                    .unwrap()
            })
            .collect()
    }

    macro_rules! gen_periodic_lift_helper_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_periodic_lift_helpers_use_simplex_offsets_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let lifted_vertex = tds
                        .insert_vertex_with_mapping(vertex!(unit_vector::<$dim>(0)).unwrap())
                        .unwrap();
                    let mut simplex_vertices = Vec::with_capacity($dim + 1);
                    simplex_vertices.push(lifted_vertex);
                    simplex_vertices.extend(periodic_helper_vertices::<$dim>(&mut tds, $dim));
                    let mut offsets = vec![[0_i8; $dim]; simplex_vertices.len()];
                    offsets[0][0] = 1;
                    let simplex_key =
                        insert_periodic_simplex_with_offsets(&mut tds, simplex_vertices.clone(), offsets);
                    let topology_model = toroidal_model::<$dim>();

                    let direct = vertex_point_with_optional_lift(
                        &tds,
                        &topology_model,
                        lifted_vertex,
                        Some(simplex_key),
                    )
                    .unwrap();
                    let mut expected = unit_vector::<$dim>(0);
                    expected[0] += 1.0;
                    assert_relative_eq!(direct.coords().as_slice(), expected.as_slice());

                    let framed = vertex_point_lifted_into_simplex(
                        &tds,
                        &topology_model,
                        lifted_vertex,
                        Some(simplex_key),
                        &[],
                    )
                    .unwrap();
                    assert_relative_eq!(framed.coords().as_slice(), expected.as_slice());

                    let points = vertices_to_points_with_optional_lift(
                        &tds,
                        &topology_model,
                        &[lifted_vertex],
                        Some(simplex_key),
                        &[simplex_key],
                    )
                    .unwrap();
                    assert_relative_eq!(points[0].coords().as_slice(), expected.as_slice());
                    assert_eq!(matching_source_simplex(&tds, &simplex_vertices, &[simplex_key]), Some(simplex_key));
                }

                #[test]
                fn [<test_periodic_lift_treats_missing_source_offsets_as_zero_frame_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let shared_vertex = tds
                        .insert_vertex_with_mapping(vertex!([0.0; $dim]).unwrap())
                        .unwrap();
                    let lifted_vertex = tds
                        .insert_vertex_with_mapping(vertex!(unit_vector::<$dim>(0)).unwrap())
                        .unwrap();

                    let mut target_vertices = Vec::with_capacity($dim + 1);
                    target_vertices.push(shared_vertex);
                    target_vertices.extend(periodic_helper_vertices::<$dim>(&mut tds, $dim));
                    let target_offsets = vec![[0_i8; $dim]; target_vertices.len()];
                    let target_simplex =
                        insert_periodic_simplex_with_offsets(&mut tds, target_vertices, target_offsets);

                    let mut source_vertices = Vec::with_capacity($dim + 1);
                    source_vertices.push(shared_vertex);
                    source_vertices.push(lifted_vertex);
                    source_vertices.extend(periodic_helper_vertices::<$dim>(
                        &mut tds,
                        $dim - 1,
                    ));
                    let source_simplex = insert_plain_simplex(&mut tds, source_vertices);
                    let topology_model = toroidal_model::<$dim>();

                    let result = vertex_point_lifted_into_simplex(
                        &tds,
                        &topology_model,
                        lifted_vertex,
                        Some(target_simplex),
                        &[source_simplex],
                    );
                    let lifted = result.unwrap();
                    assert_relative_eq!(
                        lifted.coords().as_slice(),
                        unit_vector::<$dim>(0).as_slice()
                    );
                }

                #[test]
                fn [<test_periodic_lift_rejects_conflicting_shared_translations_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let shared_a = tds
                        .insert_vertex_with_mapping(vertex!([0.0; $dim]).unwrap())
                        .unwrap();
                    let mut shared_b_coords = [0.0; $dim];
                    shared_b_coords[0] = 0.2;
                    let shared_b = tds
                        .insert_vertex_with_mapping(vertex!(shared_b_coords).unwrap())
                        .unwrap();
                    let lifted_vertex = tds
                        .insert_vertex_with_mapping(vertex!(unit_vector::<$dim>(0)).unwrap())
                        .unwrap();

                    let mut target_vertices = Vec::with_capacity($dim + 1);
                    target_vertices.push(shared_a);
                    target_vertices.push(shared_b);
                    target_vertices.extend(periodic_helper_vertices::<$dim>(&mut tds, $dim - 1));
                    let mut target_offsets = vec![[0_i8; $dim]; target_vertices.len()];
                    target_offsets[1][0] = 1;
                    let target_simplex =
                        insert_periodic_simplex_with_offsets(&mut tds, target_vertices, target_offsets);

                    let mut source_vertices = Vec::with_capacity($dim + 1);
                    source_vertices.push(shared_a);
                    source_vertices.push(shared_b);
                    source_vertices.push(lifted_vertex);
                    source_vertices.extend(periodic_helper_vertices::<$dim>(
                        &mut tds,
                        $dim - 2,
                    ));
                    let source_offsets = vec![[0_i8; $dim]; source_vertices.len()];
                    let source_simplex =
                        insert_periodic_simplex_with_offsets(&mut tds, source_vertices, source_offsets);
                    let topology_model = toroidal_model::<$dim>();

                    let result = vertex_point_lifted_into_simplex(
                        &tds,
                        &topology_model,
                        lifted_vertex,
                        Some(target_simplex),
                        &[source_simplex],
                    );
                    assert!(
                        matches!(
                            result,
                            Err(FlipError::InvalidFlipContext { ref reason })
                                if matches!(
                                    reason.as_ref(),
                                    FlipContextError::ConflictingPeriodicFrameTranslation { .. }
                                )
                        ),
                        "conflicting shared translations should be rejected: {result:?}"
                    );
                }

                #[test]
                fn [<test_removed_simplex_frame_requires_source_simplex_ $dim d>]() {
                    let result = removed_simplex_frame(&[]);
                    assert_matches!(result, Err(FlipError::InvalidFlipContext { .. }));
                }
            }
        };
    }

    gen_periodic_lift_helper_tests!(2);
    gen_periodic_lift_helper_tests!(3);
    gen_periodic_lift_helper_tests!(4);
    gen_periodic_lift_helper_tests!(5);

    #[test]
    fn periodic_strict_insphere_survives_common_translation() {
        let delta = 2.0_f64.powi(-55);
        for shift in [0, 1] {
            let mut tds = Tds::<(), (), 2>::empty();
            let [a, b, c, q] = [
                [0., 0.],
                [0.25, 0.],
                [0., 0.25],
                [
                    (-3.0_f64).mul_add(delta, 0.25),
                    2.0_f64.mul_add(delta, 0.25),
                ],
            ]
            .map(|coords| {
                tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                    .unwrap()
            });
            let sources = [vec![a, b, c], vec![q, c, b]].map(|vertices| {
                insert_periodic_simplex_with_offsets(&mut tds, vertices, vec![[shift, 0]; 3])
            });
            let config = RepairAttemptConfig {
                attempt: 0,
                queue_order: RepairQueueOrder::Fifo,
                max_flips_override: None,
            };
            // q.x(q.x-1/4) + q.y(q.y-1/4) = -delta/4 + 13 delta² < 0.
            for (first, second) in [(0, 1), (1, 0)] {
                assert!(
                    delaunay_violation_k2_for_facet(
                        &tds,
                        &AdaptiveKernel::<f64>::new(),
                        &toroidal_model(),
                        &[b, c],
                        [a, q][first],
                        [a, q][second],
                        &[sources[first], sources[second]],
                        Some(sources[first]),
                        &config,
                        &mut RepairDiagnostics::default(),
                    )
                    .unwrap(),
                    "missed strict violation in chart {shift}"
                );
            }
        }
    }

    fn periodic_inverse_k2_fixture<const D: usize>() -> (
        Tds<(), (), D>,
        Vec<VertexKey>,
        VertexKey,
        VertexKey,
        SimplexKeyBuffer,
    ) {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let mut face_vertices = Vec::with_capacity(D);
        for axis in 0..D {
            face_vertices.push(
                tds.insert_vertex_with_mapping(vertex!(unit_vector::<D>(axis)).unwrap())
                    .unwrap(),
            );
        }
        let opposite_a = tds
            .insert_vertex_with_mapping(vertex!([0.0; D]).unwrap())
            .unwrap();
        let opposite_b = tds
            .insert_vertex_with_mapping(vertex!([0.25; D]).unwrap())
            .unwrap();

        let lifted_vertex = face_vertices[0];
        let mut removed_simplices = SimplexKeyBuffer::new();
        for skip in 0..D {
            let mut vertices = Vec::with_capacity(D + 1);
            vertices.push(opposite_a);
            vertices.push(opposite_b);
            for (index, &vertex) in face_vertices.iter().enumerate() {
                if index != skip {
                    vertices.push(vertex);
                }
            }
            removed_simplices.push(insert_periodic_simplex_with_lifted_vertex(
                &mut tds,
                vertices,
                lifted_vertex,
            ));
        }

        (
            tds,
            face_vertices,
            opposite_a,
            opposite_b,
            removed_simplices,
        )
    }

    fn periodic_inverse_k3_fixture<const D: usize>() -> (
        Tds<(), (), D>,
        Vec<VertexKey>,
        Vec<VertexKey>,
        SimplexKeyBuffer,
    ) {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let mut ridge_vertices = Vec::with_capacity(D - 1);
        for axis in 0..(D - 1) {
            ridge_vertices.push(
                tds.insert_vertex_with_mapping(vertex!(unit_vector::<D>(axis)).unwrap())
                    .unwrap(),
            );
        }
        let a = tds
            .insert_vertex_with_mapping(vertex!([0.0; D]).unwrap())
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(vertex!(unit_vector::<D>(D - 1)).unwrap())
            .unwrap();
        let c = tds
            .insert_vertex_with_mapping(vertex!(skewed_point::<D>()).unwrap())
            .unwrap();
        let triangle_vertices = vec![a, b, c];

        let lifted_vertex = ridge_vertices[0];
        let mut removed_simplices = SimplexKeyBuffer::new();
        for skip in 0..(D - 1) {
            let mut vertices = Vec::with_capacity(D + 1);
            vertices.extend_from_slice(&triangle_vertices);
            for (index, &vertex) in ridge_vertices.iter().enumerate() {
                if index != skip {
                    vertices.push(vertex);
                }
            }
            removed_simplices.push(insert_periodic_simplex_with_lifted_vertex(
                &mut tds,
                vertices,
                lifted_vertex,
            ));
        }

        (tds, ridge_vertices, triangle_vertices, removed_simplices)
    }

    macro_rules! gen_periodic_inverse_predicate_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_periodic_inverse_k2_uses_removed_simplex_frame_ $dim d>]() {
                    let (tds, face_vertices, opposite_a, opposite_b, removed_simplices) =
                        periodic_inverse_k2_fixture::<$dim>();
                    let mut target_simplex_vertices = face_vertices.clone();
                    target_simplex_vertices.push(opposite_a);
                    target_simplex_vertices.sort_unstable_by_key(|v| v.data().as_ffi());
                    assert!(
                        matching_source_simplex(&tds, &target_simplex_vertices, &removed_simplices)
                            .is_none(),
                        "inverse k=2 target simplex should require explicit frame alignment",
                    );

                    let topology_model = toroidal_model::<$dim>();
                    let frame_simplex = removed_simplex_frame(&removed_simplices).unwrap();
                    let lifted = vertex_point_lifted_into_simplex(
                        &tds,
                        &topology_model,
                        face_vertices[0],
                        Some(frame_simplex),
                        &removed_simplices,
                    )
                    .unwrap();
                    let mut expected = unit_vector::<$dim>(0);
                    expected[0] += 1.0;
                    assert_relative_eq!(lifted.coords().as_slice(), expected.as_slice());

                    let kernel = AdaptiveKernel::<f64>::new();
                    let config = RepairAttemptConfig {
                        attempt: 0,
                        queue_order: RepairQueueOrder::Fifo,
                        max_flips_override: None,
                    };
                    let mut diagnostics = RepairDiagnostics::default();
                    let result = delaunay_violation_k2_for_facet(
                        &tds,
                        &kernel,
                        &topology_model,
                        &face_vertices,
                        opposite_a,
                        opposite_b,
                        &removed_simplices,
                        Some(frame_simplex),
                        &config,
                        &mut diagnostics,
                    );
                    assert!(result.is_ok(), "inverse k=2 predicate should align periodic frame: {result:?}");
                }

                #[test]
                fn [<test_periodic_inverse_k3_uses_removed_simplex_frame_ $dim d>]() {
                    let (tds, ridge_vertices, triangle_vertices, removed_simplices) =
                        periodic_inverse_k3_fixture::<$dim>();
                    let mut target_simplex_vertices = ridge_vertices.clone();
                    target_simplex_vertices.extend_from_slice(&triangle_vertices[1..]);
                    target_simplex_vertices.sort_unstable_by_key(|v| v.data().as_ffi());
                    assert!(
                        matching_source_simplex(&tds, &target_simplex_vertices, &removed_simplices)
                            .is_none(),
                        "inverse k=3 target simplex should require explicit frame alignment",
                    );

                    let topology_model = toroidal_model::<$dim>();
                    let frame_simplex = removed_simplex_frame(&removed_simplices).unwrap();
                    let lifted = vertex_point_lifted_into_simplex(
                        &tds,
                        &topology_model,
                        ridge_vertices[0],
                        Some(frame_simplex),
                        &removed_simplices,
                    )
                    .unwrap();
                    let mut expected = unit_vector::<$dim>(0);
                    expected[0] += 1.0;
                    assert_relative_eq!(lifted.coords().as_slice(), expected.as_slice());

                    let kernel = AdaptiveKernel::<f64>::new();
                    let config = RepairAttemptConfig {
                        attempt: 0,
                        queue_order: RepairQueueOrder::Fifo,
                        max_flips_override: None,
                    };
                    let mut diagnostics = RepairDiagnostics::default();
                    let result = delaunay_violation_k3_for_ridge(
                        &tds,
                        &kernel,
                        &topology_model,
                        &ridge_vertices,
                        &triangle_vertices,
                        &removed_simplices,
                        Some(frame_simplex),
                        &config,
                        &mut diagnostics,
                    );
                    assert!(result.is_ok(), "inverse k=3 predicate should align periodic frame: {result:?}");
                }
            }
        };
    }

    gen_periodic_inverse_predicate_tests!(4);
    gen_periodic_inverse_predicate_tests!(5);

    #[test]
    fn test_non_periodic_lift_ignores_stored_periodic_offsets() {
        let (tds, face_vertices, _opposite_a, _opposite_b, removed_simplices) =
            periodic_inverse_k2_fixture::<4>();
        let lifted_vertex = face_vertices[0];
        let source_simplex = removed_simplices
            .iter()
            .copied()
            .find(|&simplex_key| {
                tds.simplex(simplex_key)
                    .is_some_and(|simplex| simplex.contains_vertex(lifted_vertex))
            })
            .expect("fixture should contain a removed simplex with the lifted vertex");
        let topology_model = GlobalTopology::Euclidean.model();

        let direct = vertex_point_with_optional_lift(
            &tds,
            &topology_model,
            lifted_vertex,
            Some(source_simplex),
        )
        .unwrap();
        assert_relative_eq!(direct.coords().as_slice(), unit_vector::<4>(0).as_slice());

        let framed = vertex_point_lifted_into_simplex(
            &tds,
            &topology_model,
            lifted_vertex,
            Some(source_simplex),
            &removed_simplices,
        )
        .unwrap();
        assert_relative_eq!(framed.coords().as_slice(), unit_vector::<4>(0).as_slice());
    }

    #[test]
    fn test_periodic_inverse_k2_alignment_failure_is_error() {
        let (tds, face_vertices, opposite_a, opposite_b, removed_simplices) =
            periodic_inverse_k2_fixture::<4>();
        let topology_model = toroidal_model::<4>();
        let frame_simplex = removed_simplex_frame(&removed_simplices).unwrap();
        let truncated_removed_simplices: SimplexKeyBuffer = once(frame_simplex).collect();
        let lift_result = vertex_point_lifted_into_simplex(
            &tds,
            &topology_model,
            face_vertices[0],
            Some(frame_simplex),
            &truncated_removed_simplices,
        );
        assert_matches!(lift_result, Err(FlipError::InvalidFlipContext { .. }));

        let kernel = AdaptiveKernel::<f64>::new();
        let config = RepairAttemptConfig {
            attempt: 0,
            queue_order: RepairQueueOrder::Fifo,
            max_flips_override: None,
        };
        let mut diagnostics = RepairDiagnostics::default();

        let result = delaunay_violation_k2_for_facet(
            &tds,
            &kernel,
            &topology_model,
            &face_vertices,
            opposite_a,
            opposite_b,
            &truncated_removed_simplices,
            Some(frame_simplex),
            &config,
            &mut diagnostics,
        );

        assert_matches!(result, Err(FlipError::InvalidFlipContext { .. }));
    }
}
