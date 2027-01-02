//! Failure-atomic bistellar flip validation and mutation primitives.

#![forbid(unsafe_code)]

#[cfg(debug_assertions)]
use super::FlipOrientationCheckStage;
use super::repair_queue::FACET_TRACE_TARGET;
use super::{
    AppliedFlip, BistellarFlipKind, FacetError, FacetHandle, FastHashMap, FastHashSet, FlipContext,
    FlipContextDyn, FlipContextError, FlipDirection, FlipError, FlipInfo, FlipMutationError,
    FlipNeighborWiringError, FlipPredicateError, FlipPredicateOperation, GlobalTopologyModel,
    GlobalTopologyModelAdapter, MAX_PRACTICAL_DIMENSION_SIZE, NeighborSlot,
    NeighborValidationError, Orientation, PreparedFlip, RemovedSimplexVertexSnapshot,
    ReplacementPeriodicOffsets, ReplacementSimplexVertices, Simplex, SimplexKey, SimplexKeyBuffer,
    SmallBuffer, Tds, TdsValidationFailure, VertexKey, VertexKeyList, external_facets_for_boundary,
    extract_cavity_boundary, facet_order, normalized_facet_order_with_offsets,
    orient_replacement_simplices, periodic_offsets_or_zero_frame,
    replacement_simplex_periodic_offsets, validate_periodic_offset_len,
    validate_replacement_orientation, vertices_to_points, wire_cavity_neighbors,
};

use crate::core::util::permutation::permutation_odd;
use crate::geometry::predicates::{
    exact_lift_orientation, exact_periodic_image, simplex_orientation,
};

pub(super) fn snapshot_removed_simplex_vertices<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    removed_simplices: &SimplexKeyBuffer,
) -> Result<RemovedSimplexVertexSnapshot, FlipError> {
    removed_simplices
        .iter()
        .copied()
        .map(|simplex_key| {
            let simplex = tds
                .simplex(simplex_key)
                .ok_or(FlipError::MissingSimplex { simplex_key })?;
            Ok(simplex.vertices().iter().copied().collect())
        })
        .collect()
}

/// Applies a bistellar flip without rollback.
///
/// The caller owns transaction rollback if this returns an error or if later
/// postconditions fail.
#[expect(
    clippy::too_many_arguments,
    reason = "Raw flip mutation needs explicit move, cavity, policy, and validation inputs"
)]
pub(super) fn apply_bistellar_flip_with_k_raw<U, V, const D: usize>(
    topology_model: &GlobalTopologyModelAdapter<D>,
    tds: &mut Tds<U, V, D>,
    k_move: usize,
    removed_face_vertices: &[VertexKey],
    inserted_face_vertices: &[VertexKey],
    removed_simplices: &SimplexKeyBuffer,
    direction: FlipDirection,
    orientation_policy: ReplacementOrientationPolicy,
    validation_scope: FlipValidationScope,
    newly_inserted_vertex: Option<(VertexKey, [i8; D])>,
) -> Result<AppliedFlip<D>, FlipError> {
    let PreparedFlip {
        kind,
        direction,
        removed_simplices,
        removed_face_vertices,
        inserted_face_vertices,
        new_simplex_vertices,
        new_simplex_offsets,
        external_facets,
        removed_simplex_vertices,
    } = prepare_bistellar_flip(
        topology_model,
        tds,
        k_move,
        removed_face_vertices,
        inserted_face_vertices,
        removed_simplices,
        direction,
        orientation_policy,
        newly_inserted_vertex,
    )?;

    let new_simplices = apply_prepared_flip_mutation(
        tds,
        new_simplex_vertices,
        new_simplex_offsets,
        &external_facets,
        &removed_simplices,
        k_move,
        direction,
        validation_scope,
    )?;

    Ok(AppliedFlip {
        info: FlipInfo {
            kind,
            direction,
            removed_simplices,
            new_simplices,
            removed_face_vertices,
            inserted_face_vertices,
        },
        removed_simplex_vertices,
    })
}

/// Applies a generic k-move without rollback.
///
/// The caller owns transaction rollback if this returns an error or if later
/// postconditions fail.
pub(crate) fn apply_bistellar_flip_raw<U, V, const D: usize, const K_MOVE: usize>(
    topology_model: &GlobalTopologyModelAdapter<D>,
    tds: &mut Tds<U, V, D>,
    context: &FlipContext<D, K_MOVE>,
) -> Result<FlipInfo<D>, FlipError> {
    Ok(apply_bistellar_flip_with_k_raw(
        topology_model,
        tds,
        K_MOVE,
        &context.removed_face_vertices,
        &context.inserted_face_vertices,
        &context.removed_simplices,
        context.direction,
        ReplacementOrientationPolicy::AllowSigned,
        FlipValidationScope::FullTds,
        None,
    )?
    .info)
}

/// Applies a runtime-k generic move without rollback.
///
/// The caller owns transaction rollback if this returns an error or if later
/// postconditions fail.
pub(crate) fn apply_bistellar_flip_dynamic_raw<U, V, const D: usize>(
    topology_model: &GlobalTopologyModelAdapter<D>,
    tds: &mut Tds<U, V, D>,
    k_move: usize,
    context: &FlipContextDyn<D>,
) -> Result<FlipInfo<D>, FlipError> {
    Ok(apply_bistellar_flip_with_k_raw(
        topology_model,
        tds,
        k_move,
        &context.removed_face_vertices,
        &context.inserted_face_vertices,
        &context.removed_simplices,
        context.direction,
        ReplacementOrientationPolicy::AllowSigned,
        FlipValidationScope::FullTds,
        None,
    )?
    .info)
}

/// Builds and validates the replacement side of a bistellar flip without mutating storage.
///
/// This shared preparation step is the source of truth for both immutable
/// feasibility checks and the mutating executor's deterministic pre-commit
/// checks.
#[expect(
    clippy::too_many_lines,
    reason = "Keep exact feasibility checks aligned with the mutating flip preflight"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Preparation carries the selected periodic image only for k=1 insertion"
)]
pub(super) fn prepare_bistellar_flip<U, V, const D: usize>(
    topology_model: &GlobalTopologyModelAdapter<D>,
    tds: &Tds<U, V, D>,
    k_move: usize,
    removed_face_vertices: &[VertexKey],
    inserted_face_vertices: &[VertexKey],
    removed_simplices: &SimplexKeyBuffer,
    direction: FlipDirection,
    orientation_policy: ReplacementOrientationPolicy,
    newly_inserted_vertex: Option<(VertexKey, [i8; D])>,
) -> Result<PreparedFlip<D>, FlipError> {
    if k_move == 0 || k_move > D + 1 {
        return Err(FlipContextError::InvalidMoveSize {
            k_move,
            dimension: D,
        }
        .into());
    }

    let expected_removed_face = D + 2 - k_move;
    if removed_face_vertices.len() != expected_removed_face {
        return Err(FlipContextError::WrongRemovedFaceArity {
            expected: expected_removed_face,
            found: removed_face_vertices.len(),
        }
        .into());
    }
    if inserted_face_vertices.len() != k_move {
        return Err(FlipContextError::WrongInsertedFaceArity {
            k_move,
            expected: k_move,
            found: inserted_face_vertices.len(),
        }
        .into());
    }
    if removed_simplices.len() != k_move {
        return Err(FlipContextError::WrongRemovedSimplexCount {
            expected: k_move,
            found: removed_simplices.len(),
        }
        .into());
    }
    if removed_face_vertices
        .iter()
        .any(|v| inserted_face_vertices.contains(v))
    {
        return Err(FlipContextError::OverlappingFaces.into());
    }
    #[cfg(debug_assertions)]
    {
        // Coherent orientation is a validation-scale invariant. Keep the typed
        // diagnostic in debug/test builds, but do not scan the whole TDS inside
        // every release-mode flip on construction/repair hot paths.
        if !tds.is_coherently_oriented() {
            return Err(FlipContextError::CoherentOrientationViolation {
                stage: FlipOrientationCheckStage::BeforeMutation,
                k_move,
                direction,
            }
            .into());
        }
    }

    let mut new_simplex_vertices =
        ReplacementSimplexVertices::with_capacity(removed_face_vertices.len());

    for &omit in removed_face_vertices {
        let mut vertices: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> =
            SmallBuffer::with_capacity(D + 1);
        vertices.extend(inserted_face_vertices);
        for &v in removed_face_vertices {
            if v != omit {
                vertices.push(v);
            }
        }

        new_simplex_vertices.push(vertices);
    }

    let boundary_facets = extract_cavity_boundary(tds, removed_simplices).map_err(|source| {
        FlipError::from(FlipNeighborWiringError::BoundaryExtraction { source })
    })?;

    let external_facets = external_facets_for_boundary(tds, removed_simplices, &boundary_facets)
        .map_err(FlipNeighborWiringError::from)?;

    if k_move == 1 && newly_inserted_vertex.is_none() {
        for &simplex_key in removed_simplices {
            if tds
                .simplex(simplex_key)
                .is_some_and(|simplex| simplex.periodic_vertex_offsets().is_some())
            {
                return Err(FlipContextError::MissingInsertedVertexPeriodicOffset {
                    vertex_key: inserted_face_vertices[0],
                    simplex_key,
                }
                .into());
            }
        }
    }
    let mut new_simplex_offsets = replacement_simplex_periodic_offsets(
        tds,
        &new_simplex_vertices,
        removed_simplices,
        &external_facets,
        newly_inserted_vertex,
    )?;

    // Every replacement and every new internal facet contains the inserted
    // face. Its surviving star must be empty. In a periodic quotient compare
    // the entire face modulo one common translation, never just vertex keys.
    // The inserted vertices form the prefix of every replacement before orientation.
    let face_offsets = new_simplex_offsets[0]
        .as_deref()
        .map(|offsets| &offsets[..k_move]);
    if let Some(existing_simplex) =
        find_surviving_coface(tds, inserted_face_vertices, face_offsets, removed_simplices)?
    {
        if k_move < D && k_move > 1 {
            return Err(FlipError::InsertedSimplexAlreadyExists {
                k_move,
                simplex_vertices: Box::new(inserted_face_vertices.iter().copied().collect()),
                existing_simplex,
            });
        }
        if k_move > D
            || new_simplex_vertices
                .iter()
                .zip(&new_simplex_offsets)
                .any(|(vertices, offsets)| {
                    tds.simplex(existing_simplex).is_some_and(|simplex| {
                        contains_lifted_face(simplex, vertices, offsets.as_deref())
                    })
                })
        {
            return Err(FlipError::DuplicateSimplex);
        }
        return Err(FlipError::NonManifoldFacet);
    }

    for (vertices, offsets) in new_simplex_vertices
        .iter_mut()
        .zip(&mut new_simplex_offsets)
    {
        // A periodic k=1 preflight already proved strict containment and all
        // replacement orientations in the selected lifted chart. Raw canonical
        // coordinates can be collinear even when those lifted simplices are not.
        if newly_inserted_vertex.is_some() {
            continue;
        }
        match replacement_orientation(
            tds,
            topology_model,
            vertices,
            offsets.as_deref(),
            FlipPredicateOperation::ReplacementSimplexOrientation,
        )? {
            Orientation::DEGENERATE => {
                tracing::debug!(
                    target: FACET_TRACE_TARGET,
                    k_move,
                    ?direction,
                    removed_face = ?removed_face_vertices,
                    inserted_face = ?inserted_face_vertices,
                    ?vertices,
                    "degenerate replacement simplex"
                );
                return Err(FlipError::DegenerateSimplex);
            }
            Orientation::NEGATIVE => {
                // Canonicalize to positive orientation by swapping two vertices.
                vertices.swap(0, 1);
                if let Some(offsets) = offsets {
                    offsets.swap(0, 1);
                }
            }
            Orientation::POSITIVE => {}
        }
    }

    orient_replacement_simplices(
        tds,
        &mut new_simplex_vertices,
        &mut new_simplex_offsets,
        &external_facets,
    )?;
    if matches!(
        orientation_policy,
        ReplacementOrientationPolicy::RequirePositive
    ) {
        validate_replacement_orientation(
            topology_model,
            tds,
            &new_simplex_vertices,
            &new_simplex_offsets,
        )?;
    }

    // Snapshot the removed simplices' vertex lists before any TDS mutation so an
    // unexpected missing simplex aborts without leaving replacement simplices behind.
    // After `tds.remove_simplices_by_keys` runs, `tds.simplex(removed_key)` returns
    // `None`, which would strip the most useful context from predecessor-flip
    // traces (see #204 investigation).
    let removed_simplex_vertices = snapshot_removed_simplex_vertices(tds, removed_simplices)?;
    let inserted_face_vertex_list: VertexKeyList = inserted_face_vertices.iter().copied().collect();

    Ok(PreparedFlip {
        kind: BistellarFlipKind::from_validated(k_move, D),
        direction,
        removed_simplices: removed_simplices.iter().copied().collect(),
        removed_face_vertices: removed_face_vertices.iter().copied().collect(),
        inserted_face_vertices: inserted_face_vertex_list,
        new_simplex_vertices,
        new_simplex_offsets,
        external_facets,
        removed_simplex_vertices,
    })
}

/// Mutates an already-prepared flip cavity inside the caller's rollback window.
///
/// This helper exists so public, transaction-backed flips and raw Pachner
/// primitives share the same insertion, neighbor wiring, removal, and
/// post-mutation validation sequence without each owning its own snapshot.
#[expect(
    clippy::too_many_arguments,
    reason = "Prepared flip mutation needs explicit replacement storage and validation policy"
)]
pub(super) fn apply_prepared_flip_mutation<U, V, const D: usize>(
    tds: &mut Tds<U, V, D>,
    new_simplex_vertices: ReplacementSimplexVertices,
    new_simplex_offsets: ReplacementPeriodicOffsets<D>,
    external_facets: &[FacetHandle],
    removed_simplices: &SimplexKeyBuffer,
    k_move: usize,
    direction: FlipDirection,
    validation_scope: FlipValidationScope,
) -> Result<SimplexKeyBuffer, FlipError> {
    let mut new_simplices = SimplexKeyBuffer::new();

    for (vertices, periodic_offsets) in new_simplex_vertices.into_iter().zip(new_simplex_offsets) {
        let mut simplex = Simplex::try_new(vertices)?;
        if let Some(offsets) = periodic_offsets {
            simplex.set_periodic_vertex_offsets(offsets)?;
        }
        let simplex_key = tds
            .insert_simplex_with_prechecked_topology(simplex)
            .map_err(|source| FlipMutationError::SimplexInsertion {
                source: source.into(),
            })?;
        new_simplices.push(simplex_key);
    }

    wire_cavity_neighbors(
        tds,
        &new_simplices,
        external_facets.iter().copied(),
        Some(removed_simplices),
    )
    .map_err(FlipNeighborWiringError::from)?;

    tds.remove_simplices_by_keys(removed_simplices)
        .map_err(|source| FlipError::from(FlipMutationError::SimplexRemoval { source }))?;

    let validation_result = match validation_scope {
        FlipValidationScope::FullTds => tds.is_valid().map_err(TdsValidationFailure::from),
        FlipValidationScope::LocalCavity => {
            validate_flip_trial_cavity(tds, &new_simplices, external_facets, removed_simplices)
        }
    };
    validation_result.map_err(|source| {
        FlipError::from(FlipMutationError::TrialValidation {
            k_move,
            direction,
            source,
        })
    })?;

    #[cfg(debug_assertions)]
    {
        // This is intentionally debug/test-only for the same reason as the
        // pre-flip scan above: production validation already checks coherent
        // orientation at explicit validation boundaries.
        if !tds.is_coherently_oriented() {
            return Err(FlipError::from(
                FlipMutationError::CoherentOrientationViolation {
                    stage: FlipOrientationCheckStage::AfterTrialMutation,
                    k_move,
                    direction,
                },
            ));
        }
    }

    Ok(new_simplices)
}

/// Selects whether a flip is only topological or must preserve Delaunay geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReplacementOrientationPolicy {
    /// Allow coherent replacement simplices regardless of geometric sign.
    AllowSigned,
    /// Require replacement simplices to stay in positive canonical orientation.
    RequirePositive,
}

/// Selects the amount of TDS structure checked before committing a flip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlipValidationScope {
    /// Validate the whole triangulation data structure.
    FullTds,
    /// Validate only the simplices whose adjacency can change during a cavity flip.
    LocalCavity,
}

/// Checks the flip cavity after mutation without rescanning the full TDS.
pub(super) fn validate_flip_trial_cavity<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    new_simplices: &[SimplexKey],
    external_facets: &[FacetHandle],
    removed_simplices: &[SimplexKey],
) -> Result<(), TdsValidationFailure> {
    for &simplex_key in removed_simplices {
        if tds.contains_simplex(simplex_key) {
            return Err(TdsValidationFailure::RemovedSimplexStillPresent { simplex_key });
        }
    }
    // Removed keys cannot be resolved through storage. Check the UUID index
    // cardinality here and validate affected live mappings below.
    tds.validate_simplex_mapping_count()?;

    let mut affected_simplices = SimplexKeyBuffer::new();
    let mut affected_set = FastHashSet::default();
    for &simplex_key in new_simplices {
        push_unique_simplex_key(simplex_key, &mut affected_simplices, &mut affected_set);
    }
    for facet in external_facets {
        push_unique_simplex_key(
            facet.simplex_key(),
            &mut affected_simplices,
            &mut affected_set,
        );
    }

    validate_flip_trial_local_facet_sharing(tds, &affected_simplices)?;

    for &simplex_key in &affected_simplices {
        validate_flip_trial_simplex(tds, simplex_key, removed_simplices)?;
    }

    Ok(())
}

/// Adds a simplex to a small worklist while preserving first-seen order.
pub(super) fn push_unique_simplex_key(
    simplex_key: SimplexKey,
    simplices: &mut SimplexKeyBuffer,
    seen: &mut FastHashSet<SimplexKey>,
) {
    if seen.insert(simplex_key) {
        simplices.push(simplex_key);
    }
}

/// Ensures affected replacement simplices agree on shared facets and multiplicity.
pub(super) fn validate_flip_trial_local_facet_sharing<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    affected_simplices: &[SimplexKey],
) -> Result<(), TdsValidationFailure> {
    type FacetIncidents = SmallBuffer<(SimplexKey, u8), 2>;
    let mut facet_to_simplices: FastHashMap<u64, FacetIncidents> = FastHashMap::default();

    for &simplex_key in affected_simplices {
        let simplex =
            tds.simplex(simplex_key)
                .ok_or_else(|| TdsValidationFailure::SimplexNotFound {
                    simplex_key,
                    context: "flip trial local facet sharing".to_string(),
                })?;
        if simplex.number_of_vertices() != D + 1 {
            return Err(TdsValidationFailure::DimensionMismatch {
                expected: D + 1,
                actual: simplex.number_of_vertices(),
                context: format!("flip trial simplex {simplex_key:?} arity"),
            });
        }

        for facet_idx in 0..simplex.number_of_vertices() {
            let facet_idx_u8 =
                u8::try_from(facet_idx).map_err(|_| TdsValidationFailure::IndexOutOfBounds {
                    index: facet_idx,
                    bound: usize::from(u8::MAX),
                    context: "flip trial facet index".to_string(),
                })?;
            facet_to_simplices
                .entry(
                    tds.facet_key_for_simplex_facet(simplex_key, facet_idx)
                        .map_err(TdsValidationFailure::from)?,
                )
                .or_default()
                .push((simplex_key, facet_idx_u8));
        }
    }

    for (facet_key, incidents) in facet_to_simplices {
        match incidents.as_slice() {
            [_] => {}
            [(simplex_a, facet_a), (simplex_b, facet_b)] => {
                validate_flip_trial_mutual_facet_neighbors(
                    tds,
                    facet_key,
                    *simplex_a,
                    usize::from(*facet_a),
                    *simplex_b,
                    usize::from(*facet_b),
                )?;
            }
            _ => {
                return Err(TdsValidationFailure::Facet {
                    source: FacetError::InvalidFacetMultiplicity {
                        facet_key,
                        found: incidents.len(),
                    },
                });
            }
        }
    }

    Ok(())
}

/// Checks one affected simplex's local references after a flip mutation.
pub(super) fn validate_flip_trial_simplex<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
    removed_simplices: &[SimplexKey],
) -> Result<(), TdsValidationFailure> {
    let simplex =
        tds.simplex(simplex_key)
            .ok_or_else(|| TdsValidationFailure::SimplexNotFound {
                simplex_key,
                context: "flip trial local simplex validation".to_string(),
            })?;
    tds.validate_simplex_uuid_mapping(simplex_key, simplex.uuid())?;

    if simplex.number_of_vertices() != D + 1 {
        return Err(TdsValidationFailure::DimensionMismatch {
            expected: D + 1,
            actual: simplex.number_of_vertices(),
            context: format!("flip trial simplex {simplex_key:?} arity"),
        });
    }

    validate_flip_trial_simplex_vertices(tds, simplex_key, simplex)?;
    validate_flip_trial_simplex_neighbors(tds, simplex_key, simplex, removed_simplices)
}

/// Verifies that affected simplices reference existing vertices with valid incidence.
pub(super) fn validate_flip_trial_simplex_vertices<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
) -> Result<(), TdsValidationFailure> {
    let mut seen_vertices: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE> =
        SmallBuffer::with_capacity(simplex.number_of_vertices());
    for &vertex_key in simplex.vertices() {
        if seen_vertices.contains(&vertex_key) {
            return Err(TdsValidationFailure::RepeatedSimplexVertex {
                simplex_key,
                vertex_key,
            });
        }
        seen_vertices.push(vertex_key);

        let vertex =
            tds.vertex(vertex_key)
                .ok_or_else(|| TdsValidationFailure::VertexNotFound {
                    vertex_key,
                    context: format!("flip trial simplex {simplex_key:?} vertex reference"),
                })?;
        tds.validate_vertex_uuid_mapping(vertex_key, vertex.uuid())?;
        let Some(incident_simplex_key) = vertex.incident_simplex() else {
            continue;
        };
        let incident_simplex = tds.simplex(incident_simplex_key).ok_or_else(|| {
            TdsValidationFailure::SimplexNotFound {
                simplex_key: incident_simplex_key,
                context: format!("dangling incident_simplex pointer from vertex {vertex_key:?}"),
            }
        })?;
        if !incident_simplex.contains_vertex(vertex_key) {
            return Err(TdsValidationFailure::IncidentSimplexMismatch {
                vertex_key,
                simplex_key: incident_simplex_key,
            });
        }
    }

    Ok(())
}

/// Verifies affected-simplex neighbor links, mirror facets, and orientation parity.
pub(super) fn validate_flip_trial_simplex_neighbors<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
    removed_simplices: &[SimplexKey],
) -> Result<(), TdsValidationFailure> {
    let Some(neighbors) = simplex.neighbor_slots() else {
        return Ok(());
    };
    if neighbors.len() != D + 1 {
        return Err(TdsValidationFailure::InvalidNeighbors {
            reason: NeighborValidationError::LengthMismatch {
                actual: neighbors.len(),
                expected: D + 1,
                context: "flip trial neighbor validation".to_string(),
            },
        });
    }

    for (facet_idx, neighbor_slot) in neighbors.iter().copied().enumerate() {
        let neighbor_key = match neighbor_slot {
            NeighborSlot::Unassigned => {
                return Err(TdsValidationFailure::InvalidNeighbors {
                    reason: NeighborValidationError::UnassignedNeighborSlot {
                        simplex_key,
                        simplex_uuid: simplex.uuid(),
                        facet_index: facet_idx,
                        context: "flip trial neighbor validation".to_string(),
                    },
                });
            }
            NeighborSlot::Boundary => continue,
            NeighborSlot::Neighbor(neighbor_key) => neighbor_key,
        };
        if removed_simplices.contains(&neighbor_key) {
            return Err(TdsValidationFailure::InvalidNeighbors {
                reason: NeighborValidationError::ReferencedRemovedNeighbor {
                    simplex_key,
                    simplex_uuid: simplex.uuid(),
                    facet_index: facet_idx,
                    neighbor_key,
                },
            });
        }
        if neighbor_key == simplex_key && !Tds::<U, V, D>::allows_periodic_self_neighbor(simplex) {
            return Err(TdsValidationFailure::InvalidNeighbors {
                reason: NeighborValidationError::NonPeriodicSelfNeighbor {
                    simplex_key,
                    simplex_uuid: simplex.uuid(),
                    facet_index: facet_idx,
                },
            });
        }

        let neighbor_simplex =
            tds.simplex(neighbor_key)
                .ok_or_else(|| TdsValidationFailure::InvalidNeighbors {
                    reason: NeighborValidationError::MissingNeighborSimplex {
                        simplex_key,
                        simplex_uuid: simplex.uuid(),
                        facet_index: facet_idx,
                        neighbor_key,
                        context: "flip trial neighbor validation".to_string(),
                    },
                })?;
        let mirror_idx = Tds::<U, V, D>::orientation_mirror_facet_index(
            simplex,
            facet_idx,
            neighbor_simplex,
            "flip trial neighbor validation",
        )
        .map_err(TdsValidationFailure::from)?;
        validate_flip_trial_mutual_facet_neighbors(
            tds,
            tds.facet_key_for_simplex_facet(simplex_key, facet_idx)
                .map_err(TdsValidationFailure::from)?,
            simplex_key,
            facet_idx,
            neighbor_key,
            mirror_idx,
        )?;
        validate_flip_trial_neighbor_orientation(
            simplex_key,
            simplex,
            facet_idx,
            neighbor_key,
            neighbor_simplex,
            mirror_idx,
        )?;
    }

    Ok(())
}

/// Requires two simplices sharing an affected facet to point back to each other.
pub(super) fn validate_flip_trial_mutual_facet_neighbors<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    facet_key: u64,
    source_simplex_key: SimplexKey,
    source_facet: usize,
    target_simplex_key: SimplexKey,
    target_facet: usize,
) -> Result<(), TdsValidationFailure> {
    let source_simplex =
        tds.simplex(source_simplex_key)
            .ok_or_else(|| TdsValidationFailure::SimplexNotFound {
                simplex_key: source_simplex_key,
                context: "flip trial mutual neighbor validation".to_string(),
            })?;
    let target_simplex =
        tds.simplex(target_simplex_key)
            .ok_or_else(|| TdsValidationFailure::SimplexNotFound {
                simplex_key: target_simplex_key,
                context: "flip trial mutual neighbor validation".to_string(),
            })?;

    let source_neighbor = source_simplex.neighbor_key(source_facet).flatten();
    let target_neighbor = target_simplex.neighbor_key(target_facet).flatten();

    if source_neighbor != Some(target_simplex_key) || target_neighbor != Some(source_simplex_key) {
        return Err(TdsValidationFailure::InvalidNeighbors {
            reason: NeighborValidationError::InteriorFacetNeighborMismatch {
                facet_key,
                first_simplex_key: source_simplex_key,
                first_simplex_uuid: source_simplex.uuid(),
                first_facet_index: source_facet,
                first_neighbor: source_neighbor,
                second_simplex_key: target_simplex_key,
                second_simplex_uuid: target_simplex.uuid(),
                second_facet_index: target_facet,
                second_neighbor: target_neighbor,
            },
        });
    }

    Ok(())
}

/// Checks coherent orientation across one locally affected neighbor pair.
pub(super) fn validate_flip_trial_neighbor_orientation<V, const D: usize>(
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
    facet_idx: usize,
    neighbor_key: SimplexKey,
    neighbor_simplex: &Simplex<V, D>,
    mirror_idx: usize,
) -> Result<(), TdsValidationFailure> {
    let (observed_odd_permutation, expected_odd_permutation) =
        flip_trial_neighbor_orientation_parity(
            simplex_key,
            simplex,
            facet_idx,
            neighbor_key,
            neighbor_simplex,
            mirror_idx,
        )
        .map_err(|source| TdsValidationFailure::InvalidNeighbors {
            reason: NeighborValidationError::FacetOrderUnavailable {
                simplex_key,
                simplex_uuid: simplex.uuid(),
                facet_index: facet_idx,
                neighbor_key,
                neighbor_uuid: neighbor_simplex.uuid(),
                mirror_index: mirror_idx,
                source: Box::new(source),
            },
        })?;
    if observed_odd_permutation != expected_odd_permutation {
        return Err(TdsValidationFailure::OrientationViolation {
            simplex1_key: simplex_key,
            simplex1_uuid: simplex.uuid(),
            simplex2_key: neighbor_key,
            simplex2_uuid: neighbor_simplex.uuid(),
            simplex1_facet_index: facet_idx,
            simplex2_facet_index: mirror_idx,
            facet_vertex_orderings: Box::new([
                simplex
                    .vertices()
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &key)| (index != facet_idx).then_some(key))
                    .collect(),
                neighbor_simplex
                    .vertices()
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &key)| (index != mirror_idx).then_some(key))
                    .collect(),
            ]),
            observed_odd_permutation,
            expected_odd_permutation,
        });
    }

    Ok(())
}

/// Computes local neighbor-orientation parity, including periodic facet offsets.
fn flip_trial_neighbor_orientation_parity<V, const D: usize>(
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
    facet_idx: usize,
    neighbor_key: SimplexKey,
    neighbor_simplex: &Simplex<V, D>,
    mirror_idx: usize,
) -> Result<(bool, bool), FlipError> {
    let expected_odd_permutation = (facet_idx + mirror_idx).is_multiple_of(2);
    if simplex.periodic_vertex_offsets().is_some()
        || neighbor_simplex.periodic_vertex_offsets().is_some()
    {
        let source_offsets = periodic_offsets_or_zero_frame(simplex_key, simplex)?;
        let target_offsets = periodic_offsets_or_zero_frame(neighbor_key, neighbor_simplex)?;
        let source_order = normalized_facet_order_with_offsets(
            simplex_key,
            simplex.vertices(),
            source_offsets.as_ref(),
            facet_idx,
        )?;
        let target_order = normalized_facet_order_with_offsets(
            neighbor_key,
            neighbor_simplex.vertices(),
            target_offsets.as_ref(),
            mirror_idx,
        )?;
        let observed_odd_permutation = permutation_odd(&source_order, &target_order)
            .ok_or(FlipContextError::FacetOrderParityUnavailable)?;
        return Ok((observed_odd_permutation, expected_odd_permutation));
    }

    let source_order = facet_order(simplex.vertices(), facet_idx)?;
    let target_order = facet_order(neighbor_simplex.vertices(), mirror_idx)?;
    let observed_odd_permutation = permutation_odd(&source_order, &target_order)
        .ok_or(FlipContextError::FacetOrderParityUnavailable)?;
    Ok((observed_odd_permutation, expected_odd_permutation))
}

/// Use the same exact image coordinates as Level 4 before and after cavity ordering.
pub(super) fn replacement_orientation<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology_model: &GlobalTopologyModelAdapter<D>,
    vertices: &[VertexKey],
    offsets: Option<&[[i8; D]]>,
    operation: FlipPredicateOperation,
) -> Result<Orientation, FlipError> {
    let points = vertices_to_points(tds, vertices)?;
    let sign = if let Some(offsets) = offsets
        && topology_model.supports_periodic_orientation_offsets()
        && let Some(domain) = topology_model.periodic_domain()
    {
        let mut lifted = Vec::with_capacity(points.len());
        for ((&vertex_key, point), &offset) in vertices.iter().zip(&points).zip(offsets) {
            // The model still rejects unrepresentable images. Its rounded
            // output cannot certify the sign of a nearly flat replacement.
            topology_model
                .lift_for_orientation(*point.coords(), Some(offset))
                .map_err(|source| FlipPredicateError::PeriodicVertexLift { vertex_key, source })?;
            lifted.push(exact_periodic_image(
                point.coords(),
                domain.periods(),
                offset.map(i64::from),
            ));
        }
        exact_lift_orientation(&lifted)
    } else {
        simplex_orientation(&points)
    };
    sign.map_err(|source| FlipPredicateError::coordinate_conversion(operation, source).into())
}

/// A face is present if every vertex matches under the same lattice translation.
/// Try each occurrence of the anchor because quotient vertices can repeat.
fn contains_lifted_face<V, const D: usize>(
    simplex: &Simplex<V, D>,
    face: &[VertexKey],
    offsets: Option<&[[i8; D]]>,
) -> bool {
    let Some(&anchor) = face.first() else {
        return false;
    };
    let stored = simplex.periodic_vertex_offsets();
    if offsets.is_none() && stored.is_none() {
        return face.iter().all(|&key| simplex.contains_vertex(key));
    }
    let lift = |values: Option<&[[i8; D]]>, slot: usize| {
        values.map_or([0; D], |values| values[slot].map(i16::from))
    };
    let origin = lift(offsets, 0);
    simplex.vertices().iter().enumerate().any(|(start, &key)| {
        if key != anchor {
            return false;
        }
        let base = lift(stored, start);
        face.iter().enumerate().all(|(i, &wanted)| {
            simplex.vertices().iter().enumerate().any(|(j, &found)| {
                if wanted != found {
                    return false;
                }
                let a = lift(offsets, i);
                let b = lift(stored, j);
                (0..D).all(|axis| a[axis] - origin[axis] == b[axis] - base[axis])
            })
        })
    })
}

/// Detects replacement simplices that already exist outside the flip cavity.
///
/// This protects the bistellar link condition while also treating stale
/// incidence entries as structural corruption instead of silently ignoring
/// them.
///
/// # Errors
///
/// Returns [`FlipError::DanglingVertexIncidence`] if
/// [`Tds::simplex_keys_containing_vertex`] yields a simplex key that is no
/// longer present in storage.
pub(super) fn find_surviving_coface<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_vertices: &[VertexKey],
    offsets: Option<&[[i8; D]]>,
    removed_simplices: &[SimplexKey],
) -> Result<Option<SimplexKey>, FlipError> {
    let Some(&first) = simplex_vertices.first() else {
        return Ok(None);
    };

    for simplex_key in tds.simplex_keys_containing_vertex(first) {
        let Some(simplex) = tds.simplex(simplex_key) else {
            return Err(FlipError::DanglingVertexIncidence {
                vertex_key: first,
                simplex_key,
            });
        };

        if removed_simplices.contains(&simplex_key) {
            continue;
        }

        if let Some(stored) = simplex.periodic_vertex_offsets() {
            validate_periodic_offset_len(simplex_key, simplex, stored)?;
        }
        if contains_lifted_face(simplex, simplex_vertices, offsets) {
            return Ok(Some(simplex_key));
        }
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::super::support::test_support::{insert_periodic_simplex_with_offsets, skewed_point};
    use super::super::*;
    use super::*;

    use crate::core::algorithms::insertion::test_support::repair_neighbor_pointers;
    use crate::core::facet::facet_key_from_vertices;
    use crate::core::tds::{TdsRollbackTransaction, UuidMappingError};
    use crate::core::test_support::{
        assert_same_vertex_simplex_topology, insert_standard_simplex_vertices, snapshot_topology,
        triangle_tds, unit_vector,
    };
    use crate::tests::test_tracing;
    use crate::vertex;

    use proptest::prelude::*;
    use slotmap::KeyData;

    use std::assert_matches;
    use std::iter::once;

    /// Two valid simplices on opposite sides of their shared facet.
    fn flip_trial_pair<const D: usize>() -> (Tds<(), (), D>, SimplexKey, SimplexKey) {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let vertices = insert_standard_simplex_vertices(&mut tds);
        let mut neighbor_vertices = vertices[..D].to_vec();
        let simplex_key = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vertices, None).unwrap())
            .unwrap();
        let mut reflected = [0.0; D];
        reflected[D - 1] = -1.0;
        neighbor_vertices.push(
            tds.insert_vertex_with_mapping(vertex!(reflected).unwrap())
                .unwrap(),
        );
        // Opposite sides of the shared facet need opposite facet orderings.
        neighbor_vertices.swap(0, 1);
        let neighbor_key = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(neighbor_vertices, None).unwrap(),
            )
            .unwrap();
        tds.assign_neighbors().unwrap();
        tds.is_valid().unwrap();
        (tds, simplex_key, neighbor_key)
    }

    /// A retired key must leave both storage and all neighbor lists.
    fn assert_flip_trial_rejects_removed_neighbor<const D: usize>() {
        let (tds, simplex_key, neighbor_key) = flip_trial_pair::<D>();
        validate_flip_trial_cavity(&tds, &[simplex_key], &[], &[]).unwrap();
        assert_eq!(
            validate_flip_trial_cavity(&tds, &[simplex_key], &[], &[neighbor_key]),
            Err(TdsValidationFailure::RemovedSimplexStillPresent {
                simplex_key: neighbor_key,
            })
        );

        let simplex = tds.simplex(simplex_key).unwrap();
        assert_eq!(simplex.neighbor_key(D), Some(Some(neighbor_key)));
        validate_flip_trial_simplex_neighbors(&tds, simplex_key, simplex, &[]).unwrap();
        let neighbor = tds.simplex(neighbor_key).unwrap();
        validate_flip_trial_simplex_neighbors(&tds, neighbor_key, neighbor, &[]).unwrap();

        assert_eq!(
            validate_flip_trial_simplex_neighbors(&tds, simplex_key, simplex, &[neighbor_key]),
            Err(TdsValidationFailure::InvalidNeighbors {
                reason: NeighborValidationError::ReferencedRemovedNeighbor {
                    simplex_key,
                    simplex_uuid: simplex.uuid(),
                    facet_index: D,
                    neighbor_key,
                },
            })
        );
        tds.is_valid().unwrap();
    }

    /// A live neighbor cannot serve as the incident simplex of the opposite vertex.
    fn assert_flip_trial_checks_vertex_incidence<const D: usize>() {
        let (mut tds, simplex_key, neighbor_key) = flip_trial_pair::<D>();
        let simplex = tds.simplex(simplex_key).unwrap();
        let opposite = simplex.vertices()[D];
        let repeated = simplex.vertices()[0];
        let mut malformed = simplex.clone();
        malformed.clear_vertex_keys();
        for &vertex in &simplex.vertices()[..D] {
            malformed.push_vertex_key(vertex);
        }
        malformed.push_vertex_key(repeated);
        assert_eq!(
            validate_flip_trial_simplex_vertices(&tds, simplex_key, &malformed),
            Err(TdsValidationFailure::RepeatedSimplexVertex {
                simplex_key,
                vertex_key: repeated,
            })
        );

        tds.vertex_mut_for_test(opposite)
            .unwrap()
            .set_incident_simplex(Some(neighbor_key));
        assert_eq!(
            validate_flip_trial_simplex(&tds, simplex_key, &[]),
            Err(TdsValidationFailure::IncidentSimplexMismatch {
                vertex_key: opposite,
                simplex_key: neighbor_key,
            })
        );
    }

    /// A flip trial must reject a missing UUID mapping even when the simplex geometry is valid.
    fn assert_flip_trial_rejects_missing_mapping<const D: usize>(entity: EntityKind) {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let vertices = insert_standard_simplex_vertices(&mut tds);
        let vertex_key = vertices[0];
        let key = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vertices, None).unwrap())
            .unwrap();
        tds.assign_incident_simplices().unwrap();
        validate_flip_trial_simplex(&tds, key, &[]).unwrap();

        let expected = match entity {
            EntityKind::Simplex => {
                let uuid = tds.simplex(key).unwrap().uuid();
                tds.remove_simplex_uuid_mapping_for_test(&uuid);
                UuidMappingError::SimplexKeyMismatch {
                    uuid,
                    expected: key,
                    actual: None,
                }
            }
            EntityKind::Vertex => {
                let uuid = tds.vertex(vertex_key).unwrap().uuid();
                tds.remove_vertex_uuid_mapping_for_test(&uuid);
                UuidMappingError::VertexKeyMismatch {
                    uuid,
                    expected: vertex_key,
                    actual: None,
                }
            }
        };
        assert_eq!(expected.entity(), entity);
        assert_eq!(
            validate_flip_trial_simplex(&tds, key, &[]),
            Err(TdsValidationFailure::MappingInconsistency { source: expected })
        );
    }

    /// Reject flip trials with an unindexed simplex UUID in dimensions 2 through 5.
    #[test]
    fn flip_trial_rejects_missing_simplex_uuid_mapping() {
        assert_flip_trial_rejects_missing_mapping::<2>(EntityKind::Simplex);
        assert_flip_trial_rejects_missing_mapping::<3>(EntityKind::Simplex);
        assert_flip_trial_rejects_missing_mapping::<4>(EntityKind::Simplex);
        assert_flip_trial_rejects_missing_mapping::<5>(EntityKind::Simplex);
    }

    /// A live vertex key cannot replace a missing UUID mapping in a flip trial.
    #[test]
    fn flip_trial_rejects_missing_vertex_uuid_mapping() {
        assert_flip_trial_rejects_missing_mapping::<2>(EntityKind::Vertex);
        assert_flip_trial_rejects_missing_mapping::<3>(EntityKind::Vertex);
        assert_flip_trial_rejects_missing_mapping::<4>(EntityKind::Vertex);
        assert_flip_trial_rejects_missing_mapping::<5>(EntityKind::Vertex);
    }

    /// Checks that flip-trial self-links require periodic chart metadata.
    fn assert_flip_trial_self_neighbor_requires_periodic_offsets<const D: usize>() {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let vertices = insert_standard_simplex_vertices(&mut tds);
        let simplex_key = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vertices, None).unwrap())
            .unwrap();
        let mut neighbors = vec![None; D + 1];
        neighbors[D] = Some(simplex_key);
        tds.simplex_mut(simplex_key)
            .unwrap()
            .set_neighbors_from_keys(neighbors)
            .unwrap();

        let simplex = tds.simplex(simplex_key).unwrap();
        assert_eq!(
            validate_flip_trial_simplex_neighbors(&tds, simplex_key, simplex, &[]),
            Err(TdsValidationFailure::InvalidNeighbors {
                reason: NeighborValidationError::NonPeriodicSelfNeighbor {
                    simplex_key,
                    simplex_uuid: simplex.uuid(),
                    facet_index: D,
                },
            })
        );

        // Offsetting the omitted vertex does not create a second occurrence
        // of the self-linked facet. Its distinct quotient keys exclude every
        // other local facet, and a finite nonempty set cannot equal its own
        // nonzero lattice translate. Preserve this exact invalid input.
        let mut offsets = vec![[0_i8; D]; D + 1];
        offsets[D] = [1_i8; D];
        tds.simplex_mut(simplex_key)
            .unwrap()
            .set_periodic_vertex_offsets(offsets)
            .unwrap();
        let simplex = tds.simplex(simplex_key).unwrap();
        assert!(matches!(
            validate_flip_trial_simplex_neighbors(&tds, simplex_key, simplex, &[]),
            Err(TdsValidationFailure::InvalidNeighbors {
                reason: NeighborValidationError::MirrorFacetMissing { .. }
            })
        ));
    }

    #[test]
    fn periodic_traversal_flip_trial_checks_all_grid_facet_classes() {
        let (tds, _) = Tds::periodic_grid_t2_for_test(false);
        let keys: Vec<_> = tds.simplex_keys().collect();
        validate_flip_trial_local_facet_sharing(&tds, &keys).unwrap();
        for (key, simplex) in tds.simplices() {
            validate_flip_trial_simplex_neighbors(&tds, key, simplex, &[]).unwrap();
        }
    }

    /// A wrong mirror slot must identify both neighbors and preserve the original parity failure.
    fn assert_wrong_mirror_preserves_source<const D: usize>(
        simplex_key: SimplexKey,
        simplex: &Simplex<(), D>,
        neighbor_key: SimplexKey,
        neighbor: &Simplex<(), D>,
    ) {
        let mismatch = validate_flip_trial_neighbor_orientation(
            simplex_key,
            simplex,
            D,
            neighbor_key,
            neighbor,
            0,
        )
        .unwrap_err();
        let TdsValidationFailure::InvalidNeighbors {
            reason:
                NeighborValidationError::FacetOrderUnavailable {
                    simplex_uuid,
                    neighbor_uuid,
                    facet_index,
                    mirror_index,
                    source,
                    ..
                },
        } = mismatch
        else {
            panic!("expected a local facet-order failure, got {mismatch:?}");
        };
        assert_eq!(
            (simplex_uuid, neighbor_uuid),
            (simplex.uuid(), neighbor.uuid())
        );
        assert_eq!((facet_index, mirror_index), (D, 0));
        assert_matches!(*source, FlipError::InvalidFlipContext { reason }
            if *reason == FlipContextError::FacetOrderParityUnavailable);
    }

    fn assert_local_orientation_error_preserves_facet_evidence<const D: usize>() {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let vertices = insert_standard_simplex_vertices(&mut tds);
        let shared_order = vertices[..D].to_vec();
        let simplex_key = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vertices, None).unwrap())
            .unwrap();

        let mut reflected = [0.0; D];
        reflected[D - 1] = -1.0;
        let opposite_key = tds
            .insert_vertex_with_mapping(vertex!(reflected).unwrap())
            .unwrap();
        let mut neighbor_vertices = shared_order.clone();
        neighbor_vertices.push(opposite_key);
        let neighbor_key = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(neighbor_vertices.clone(), None).unwrap(),
            )
            .unwrap();
        let simplex = tds.simplex(simplex_key).unwrap();
        let neighbor = tds.simplex(neighbor_key).unwrap();

        assert_wrong_mirror_preserves_source(simplex_key, simplex, neighbor_key, neighbor);

        // Identical facet orderings at equal opposite-vertex indices violate
        // coherent orientation, even though the shared vertex sets agree.
        let error = validate_flip_trial_neighbor_orientation(
            simplex_key,
            simplex,
            D,
            neighbor_key,
            neighbor,
            D,
        )
        .unwrap_err();
        let TdsValidationFailure::OrientationViolation {
            simplex1_key,
            simplex1_uuid,
            simplex2_key,
            simplex2_uuid,
            simplex1_facet_index,
            simplex2_facet_index,
            facet_vertex_orderings,
            observed_odd_permutation,
            expected_odd_permutation,
        } = error
        else {
            panic!("expected an orientation violation, got {error:?}");
        };
        assert_eq!(
            (simplex1_key, simplex1_uuid, simplex1_facet_index),
            (simplex_key, simplex.uuid(), D)
        );
        assert_eq!(
            (simplex2_key, simplex2_uuid, simplex2_facet_index),
            (neighbor_key, neighbor.uuid(), D)
        );
        assert_eq!(
            *facet_vertex_orderings,
            [shared_order.clone(), shared_order]
        );
        assert!(!observed_odd_permutation);
        assert!(expected_odd_permutation);

        // Reversing only the shared-facet permutation resolves the violation.
        neighbor_vertices.swap(0, 1);
        let coherent_neighbor =
            Simplex::<(), D>::try_new_with_data(neighbor_vertices, None).unwrap();
        assert!(
            validate_flip_trial_neighbor_orientation(
                simplex_key,
                simplex,
                D,
                neighbor_key,
                &coherent_neighbor,
                D,
            )
            .is_ok()
        );
    }

    macro_rules! local_orientation_evidence_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<local_orientation_error_preserves_facet_evidence_ $dim d>]() {
                    assert_local_orientation_error_preserves_facet_evidence::<$dim>();
                }
            }
        };
    }

    local_orientation_evidence_tests!(2);
    local_orientation_evidence_tests!(3);
    local_orientation_evidence_tests!(4);
    local_orientation_evidence_tests!(5);

    macro_rules! flip_trial_neighbor_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<flip_trial_self_neighbor_requires_periodic_offsets_ $dim d>]() {
                    assert_flip_trial_self_neighbor_requires_periodic_offsets::<$dim>();
                }

                #[test]
                fn [<flip_trial_rejects_removed_neighbor_ $dim d>]() {
                    assert_flip_trial_rejects_removed_neighbor::<$dim>();
                }

                #[test]
                fn [<flip_trial_checks_vertex_incidence_ $dim d>]() {
                    assert_flip_trial_checks_vertex_incidence::<$dim>();
                }
            }
        };
    }

    flip_trial_neighbor_tests!(2);
    flip_trial_neighbor_tests!(3);
    flip_trial_neighbor_tests!(4);
    flip_trial_neighbor_tests!(5);

    /// Asserts exact vertex-to-periodic-offset slot pairing independent of simplex orientation.
    fn assert_simplex_offsets_by_vertex<const D: usize>(
        tds: &Tds<(), (), D>,
        simplex_key: SimplexKey,
        expected_offsets: &[(VertexKey, [i8; D])],
    ) {
        let simplex = tds.simplex(simplex_key).unwrap();
        let offsets = simplex
            .periodic_vertex_offsets()
            .expect("simplex should carry periodic offsets");
        assert_eq!(offsets.len(), simplex.number_of_vertices());
        assert_eq!(expected_offsets.len(), simplex.number_of_vertices());
        for &(vertex_key, expected_offset) in expected_offsets {
            let index = simplex
                .vertices()
                .iter()
                .position(|&candidate| candidate == vertex_key)
                .expect("expected vertex should be present in simplex");
            assert_eq!(
                offsets[index], expected_offset,
                "unexpected periodic offset for vertex {vertex_key:?} in simplex {simplex_key:?}"
            );
        }
    }

    /// Creates a non-axis-aligned point for high-dimensional roundtrip fixtures.
    /// Builds a translated and scaled simplex-basis coordinate for proptests.
    fn translated_scaled_unit_vector<const D: usize>(
        index: usize,
        offset: f64,
        scale: f64,
    ) -> [f64; D] {
        let mut coords = [offset; D];
        coords[index] += scale;
        coords
    }

    /// Creates a translated non-axis-aligned point for k=3 flip proptests.
    fn translated_scaled_skewed_point<const D: usize>(offset: f64, scale: f64) -> [f64; D] {
        let mut coords = [offset; D];
        for (i, coord) in coords.iter_mut().enumerate().take(D) {
            let idx = f64::from(u32::try_from(i + 1).expect("index fits in u32"));
            *coord = (scale * 0.11).mul_add(idx, *coord);
        }
        coords
    }

    /// Returns inserted-face vertices after verifying the expected flip arity.
    fn inserted_face_vertices<const D: usize>(
        info: &FlipInfo<D>,
        expected: usize,
    ) -> Result<Vec<VertexKey>, TestCaseError> {
        let vertices: Vec<_> = info.inserted_face_vertices.iter().copied().collect();
        if vertices.len() != expected {
            return Err(TestCaseError::fail(format!(
                "flip reported {} inserted-face vertices, expected {expected}",
                vertices.len()
            )));
        }
        Ok(vertices)
    }
    macro_rules! gen_removed_simplex_snapshot_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_snapshot_removed_simplex_vertices_captures_vertices_and_reports_missing_simplex_ $dim d>]() {
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let vertices = insert_standard_simplex_vertices::<$dim>(&mut tds);
                    let simplex_key = tds
                        .insert_simplex_with_mapping(Simplex::try_new_with_data(vertices.clone(), None).unwrap())
                        .unwrap();

                    let removed_simplices: SimplexKeyBuffer = once(simplex_key).collect();
                    let snapshot = snapshot_removed_simplex_vertices(&tds, &removed_simplices).unwrap();
                    assert_eq!(snapshot.len(), 1);
                    assert_eq!(snapshot[0].iter().copied().collect::<Vec<_>>(), vertices);

                    let missing_simplex = SimplexKey::from(KeyData::from_ffi(999_999 + $dim));
                    let missing_simplices: SimplexKeyBuffer = once(missing_simplex).collect();
                    let err = snapshot_removed_simplex_vertices(&tds, &missing_simplices).unwrap_err();
                    assert_matches!(
                        err,
                        FlipError::MissingSimplex { simplex_key } if simplex_key == missing_simplex
                    );
                }

                #[test]
                fn [<test_last_applied_flip_preserves_removed_simplex_vertex_snapshots_ $dim d>]() {
                    let removed_simplex = SimplexKey::from(KeyData::from_ffi(101 + $dim));
                    let new_simplex = SimplexKey::from(KeyData::from_ffi(102 + $dim));
                    let v1 = VertexKey::from(KeyData::from_ffi(201 + $dim));
                    let v2 = VertexKey::from(KeyData::from_ffi(202 + $dim));
                    let v3 = VertexKey::from(KeyData::from_ffi(203 + $dim));
                    let v4 = VertexKey::from(KeyData::from_ffi(204 + $dim));

                    let mut removed_simplex_vertices = RemovedSimplexVertexSnapshot::new();
                    removed_simplex_vertices.push([v1, v2, v3].into_iter().collect::<VertexKeyList>());

                    let applied = AppliedFlip::<$dim> {
                        info: FlipInfo {
                            kind: BistellarFlipKind::from_validated(2, $dim),
                            direction: FlipDirection::Forward,
                            removed_simplices: once(removed_simplex).collect(),
                            new_simplices: once(new_simplex).collect(),
                            removed_face_vertices: [v3, v1].into_iter().collect(),
                            inserted_face_vertices: [v4, v2].into_iter().collect(),
                        },
                        removed_simplex_vertices,
                    };

                    let last = LastAppliedFlip::from_applied_flip(&applied);
                    assert_eq!(last.kind, BistellarFlipKind::from_validated(2, $dim));
                    assert_eq!(
                        last.removed_face_vertices
                            .iter()
                            .copied()
                            .collect::<Vec<_>>(),
                        vec![v1, v3]
                    );
                    assert_eq!(
                        last.inserted_face_vertices
                            .iter()
                            .copied()
                            .collect::<Vec<_>>(),
                        vec![v2, v4]
                    );
                    assert_eq!(
                        last.removed_simplices.iter().copied().collect::<Vec<_>>(),
                        vec![removed_simplex]
                    );
                    assert_eq!(
                        last.new_simplices.iter().copied().collect::<Vec<_>>(),
                        vec![new_simplex]
                    );

                    let lines = last.removed_simplex_vertex_lines();
                    assert_eq!(lines.len(), 1);
                    assert!(lines[0].contains(&format!("{removed_simplex:?}: vertices=")));
                    assert!(!lines[0].contains("missing-snapshot"));

                    let mut placeholder =
                        LastAppliedFlip::from_validated_flip_faces(
                            BistellarFlipKind::from_validated(2, $dim),
                            &[v1],
                            &[v2],
                        );
                    placeholder.removed_simplices.push(removed_simplex);
                    assert_eq!(
                        placeholder.removed_simplex_vertex_lines(),
                        vec![format!("{removed_simplex:?}: missing-snapshot")]
                    );
                }
            }
        };
    }

    gen_removed_simplex_snapshot_tests!(2);
    gen_removed_simplex_snapshot_tests!(3);
    gen_removed_simplex_snapshot_tests!(4);
    gen_removed_simplex_snapshot_tests!(5);
    fn facet_index_for_edge_2d(
        tds: &Tds<(), (), 2>,
        simplex_key: SimplexKey,
        edge_start: VertexKey,
        edge_end: VertexKey,
    ) -> u8 {
        let simplex = tds
            .simplex(simplex_key)
            .expect("simplex key missing in TDS");
        for facet_idx in 0..simplex.number_of_vertices() {
            let facet = facet_vertices_from_simplex(simplex, facet_idx);
            if facet.len() == 2 && facet.contains(&edge_start) && facet.contains(&edge_end) {
                return u8::try_from(facet_idx).expect("facet index fits in u8");
            }
        }

        panic!("edge ({edge_start:?}, {edge_end:?}) not found in simplex {simplex_key:?}");
    }
    #[test]
    fn test_resolve_facet_handle_for_key_remaps_after_slot_swap() {
        let (mut tds, _, simplex_key) = triangle_tds();
        let stale_handle = FacetHandle::from_validated(simplex_key, 0);
        let stable_key = {
            let simplex = tds.simplex(simplex_key).unwrap();
            let facet_vertices =
                facet_vertices_from_simplex(simplex, usize::from(stale_handle.facet_index()));
            facet_key_from_vertices(&facet_vertices)
        };

        // Reorder slots so the original index no longer identifies the same facet.
        tds.simplex_mut(simplex_key)
            .unwrap()
            .swap_vertex_slots(0, 1);

        let resolved = resolve_facet_handle_for_key(&tds, stale_handle, stable_key)
            .expect("facet handle should be recoverable by stable key");
        assert_eq!(resolved.simplex_key(), simplex_key);
        assert_eq!(usize::from(resolved.facet_index()), 1);

        let resolved_key = {
            let simplex = tds.simplex(simplex_key).unwrap();
            let facet_vertices =
                facet_vertices_from_simplex(simplex, usize::from(resolved.facet_index()));
            facet_key_from_vertices(&facet_vertices)
        };
        assert_eq!(resolved_key, stable_key);
    }

    #[test]
    fn test_resolve_ridge_handle_for_key_remaps_after_slot_swap() {
        let mut tds: Tds<(), (), 3> = Tds::empty();
        let v0 = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0, 0.0]).unwrap())
            .unwrap();
        let v1 = tds
            .insert_vertex_with_mapping(vertex!([1.0, 0.0, 0.0]).unwrap())
            .unwrap();
        let v2 = tds
            .insert_vertex_with_mapping(vertex!([0.0, 1.0, 0.0]).unwrap())
            .unwrap();
        let v3 = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0, 1.0]).unwrap())
            .unwrap();

        let simplex_key = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2, v3], None).unwrap(),
            )
            .unwrap();
        let stale_handle = RidgeHandle::from_validated(simplex_key, 0, 1);
        let stable_key = {
            let simplex = tds.simplex(simplex_key).unwrap();
            let ridge_vertices = ridge_vertices_from_simplex(
                simplex,
                usize::from(stale_handle.omit_a()),
                usize::from(stale_handle.omit_b()),
            );
            facet_key_from_vertices(&ridge_vertices)
        };

        // Reorder slots so the original omit pair no longer identifies the same ridge.
        tds.simplex_mut(simplex_key)
            .unwrap()
            .swap_vertex_slots(0, 2);

        let resolved = resolve_ridge_handle_for_key(&tds, stale_handle, stable_key)
            .expect("ridge handle should be recoverable by stable key");
        assert_eq!(resolved.simplex_key(), simplex_key);
        assert_eq!((resolved.omit_a(), resolved.omit_b()), (1, 2));

        let resolved_key = {
            let simplex = tds.simplex(simplex_key).unwrap();
            let ridge_vertices = ridge_vertices_from_simplex(
                simplex,
                usize::from(resolved.omit_a()),
                usize::from(resolved.omit_b()),
            );
            facet_key_from_vertices(&ridge_vertices)
        };
        assert_eq!(resolved_key, stable_key);
    }

    #[test]
    fn test_k2_flip_rewires_external_neighbors_across_cavity_boundary() {
        let _tracing = test_tracing("warn");
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let v_left_bottom = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let v_right_bottom = tds
            .insert_vertex_with_mapping(vertex!([2.0, 0.0]).unwrap())
            .unwrap();
        let v_left_top = tds
            .insert_vertex_with_mapping(vertex!([0.0, 2.0]).unwrap())
            .unwrap();
        let v_right_top = tds
            .insert_vertex_with_mapping(vertex!([2.0, 2.0]).unwrap())
            .unwrap();
        let v_external = tds
            .insert_vertex_with_mapping(vertex!([-1.0, 1.0]).unwrap())
            .unwrap();

        // Flip cavity: two triangles sharing the bottom edge.
        let simplex_cavity_left = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_left_bottom, v_right_bottom, v_left_top], None)
                    .unwrap(),
            )
            .unwrap();
        let simplex_cavity_right = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_right_bottom, v_left_bottom, v_right_top], None)
                    .unwrap(),
            )
            .unwrap();

        // External simplex glued along the left edge of the cavity.
        let simplex_external_left = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v_left_bottom, v_left_top, v_external], None)
                    .unwrap(),
            )
            .unwrap();

        repair_neighbor_pointers(&mut tds).unwrap();
        assert!(tds.is_valid().is_ok());

        let facet_idx_flip_edge =
            facet_index_for_edge_2d(&tds, simplex_cavity_left, v_left_bottom, v_right_bottom);
        let ctx = build_k2_flip_context(
            &tds,
            FacetHandle::from_validated(simplex_cavity_left, facet_idx_flip_edge),
        )
        .unwrap();

        let info =
            apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &ctx).unwrap();

        assert!(!tds.contains_simplex(simplex_cavity_left));
        assert!(!tds.contains_simplex(simplex_cavity_right));
        assert!(tds.contains_simplex(simplex_external_left));

        // External simplex must be rewired from the removed simplex to a newly inserted simplex.
        let facet_idx_glue_edge =
            facet_index_for_edge_2d(&tds, simplex_external_left, v_left_bottom, v_left_top);
        let external_simplex = tds.simplex(simplex_external_left).unwrap();
        let neighbor_key_glue = external_simplex
            .neighbor_key(usize::from(facet_idx_glue_edge))
            .expect("external neighbors should exist")
            .expect("external simplex should have a neighbor across the glue edge after the flip");

        assert!(tds.contains_simplex(neighbor_key_glue));
        assert!(
            info.new_simplices
                .iter()
                .copied()
                .any(|k| k == neighbor_key_glue),
            "expected external neighbor across glue edge to be one of the flip-inserted simplices"
        );

        // Neighbor relation must be symmetric.
        let neighbor_simplex = tds.simplex(neighbor_key_glue).unwrap();
        let mirror_idx = external_simplex
            .mirror_facet_index(usize::from(facet_idx_glue_edge), neighbor_simplex)
            .expect("mirror facet index should exist");
        let neighbor_back = neighbor_simplex.neighbor_key(mirror_idx).flatten();
        assert_eq!(neighbor_back, Some(simplex_external_left));

        // Ensure flip did not leave any dangling neighbor pointers in the newly inserted simplices.
        for &simplex_key in &info.new_simplices {
            let simplex = tds.simplex(simplex_key).unwrap();
            if let Some(ns) = simplex.neighbors() {
                for neighbor_key in ns.flatten() {
                    assert!(
                        tds.contains_simplex(neighbor_key),
                        "dangling neighbor pointer from {simplex_key:?} to {neighbor_key:?}"
                    );
                }
            }
        }

        assert!(tds.is_valid().is_ok());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "regression test keeps the periodic flip fixture explicit"
    )]
    fn test_k2_flip_preserves_periodic_external_offsets() {
        let _tracing = test_tracing("warn");
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let v_left_bottom = tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.0]).unwrap())
            .unwrap();
        let v_right_bottom = tds
            .insert_vertex_with_mapping(vertex!([2.0, 0.0]).unwrap())
            .unwrap();
        let v_left_top = tds
            .insert_vertex_with_mapping(vertex!([0.0, 2.0]).unwrap())
            .unwrap();
        let v_right_top = tds
            .insert_vertex_with_mapping(vertex!([2.0, 2.0]).unwrap())
            .unwrap();
        let v_external = tds
            .insert_vertex_with_mapping(vertex!([-1.0, 1.0]).unwrap())
            .unwrap();

        let offset_left_bottom = [0_i8, 0_i8];
        let offset_right_bottom = [1_i8, 0_i8];
        let offset_left_top = [0_i8, 1_i8];
        let offset_right_top = [1_i8, 1_i8];
        let offset_external = [0_i8, -1_i8];
        let simplex_cavity_left = insert_periodic_simplex_with_offsets(
            &mut tds,
            vec![v_left_bottom, v_right_bottom, v_left_top],
            vec![offset_left_bottom, offset_right_bottom, offset_left_top],
        );
        let simplex_cavity_right = insert_periodic_simplex_with_offsets(
            &mut tds,
            vec![v_right_bottom, v_left_bottom, v_right_top],
            vec![offset_right_bottom, offset_left_bottom, offset_right_top],
        );
        let simplex_external_left = insert_periodic_simplex_with_offsets(
            &mut tds,
            vec![v_left_bottom, v_left_top, v_external],
            vec![offset_left_bottom, offset_left_top, offset_external],
        );

        repair_neighbor_pointers(&mut tds).unwrap();
        assert!(tds.is_valid().is_ok());

        let facet_idx_flip_edge =
            facet_index_for_edge_2d(&tds, simplex_cavity_left, v_left_bottom, v_right_bottom);
        let ctx = build_k2_flip_context(
            &tds,
            FacetHandle::from_validated(simplex_cavity_left, facet_idx_flip_edge),
        )
        .unwrap();

        let info = {
            let mut transaction = TdsRollbackTransaction::begin(&mut tds);
            let applied = apply_bistellar_flip_with_k_raw(
                &GlobalTopology::Euclidean.model(),
                transaction.tds_mut(),
                2,
                &ctx.removed_face_vertices,
                &ctx.inserted_face_vertices,
                &ctx.removed_simplices,
                ctx.direction,
                ReplacementOrientationPolicy::AllowSigned,
                FlipValidationScope::LocalCavity,
                None,
            )
            .unwrap();
            transaction.commit();
            applied.info
        };

        assert!(!tds.contains_simplex(simplex_cavity_left));
        assert!(!tds.contains_simplex(simplex_cavity_right));
        assert!(tds.contains_simplex(simplex_external_left));
        let expected_left_replacement = [
            (v_left_bottom, offset_left_bottom),
            (v_left_top, offset_left_top),
            (v_right_top, offset_right_top),
        ];
        let expected_right_replacement = [
            (v_right_bottom, offset_right_bottom),
            (v_left_top, offset_left_top),
            (v_right_top, offset_right_top),
        ];
        for &simplex_key in &info.new_simplices {
            let simplex = tds.simplex(simplex_key).unwrap();
            let expected = if simplex.contains_vertex(v_left_bottom) {
                &expected_left_replacement
            } else {
                &expected_right_replacement
            };
            assert_simplex_offsets_by_vertex(&tds, simplex_key, expected);
        }

        let facet_idx_glue_edge =
            facet_index_for_edge_2d(&tds, simplex_external_left, v_left_bottom, v_left_top);
        let external_simplex = tds.simplex(simplex_external_left).unwrap();
        let neighbor_key_glue = external_simplex
            .neighbor_key(usize::from(facet_idx_glue_edge))
            .expect("external neighbors should exist")
            .expect("external simplex should have a replacement neighbor across the glue edge");
        assert!(
            info.new_simplices
                .iter()
                .copied()
                .any(|simplex_key| simplex_key == neighbor_key_glue),
            "expected periodic external facet to be wired to a flip replacement simplex"
        );
        assert_simplex_offsets_by_vertex(
            &tds,
            simplex_external_left,
            &[
                (v_left_bottom, offset_left_bottom),
                (v_left_top, offset_left_top),
                (v_external, offset_external),
            ],
        );
        assert_simplex_offsets_by_vertex(&tds, neighbor_key_glue, &expected_left_replacement);
        assert!(tds.is_valid().is_ok());
    }

    #[test]
    fn test_flip_trial_validation_rejects_unassigned_neighbor_slot() {
        let (mut tds, _, simplex_key) = triangle_tds();
        tds.assign_neighbors().unwrap();

        {
            let simplex = tds.simplex_mut(simplex_key).unwrap();
            simplex.ensure_neighbors_buffer_mut()[0] = NeighborSlot::Unassigned;
        }

        let simplex = tds.simplex(simplex_key).unwrap();
        let err =
            validate_flip_trial_simplex_neighbors(&tds, simplex_key, simplex, &[]).unwrap_err();

        assert_matches!(
            err,
            TdsValidationFailure::InvalidNeighbors {
                reason: NeighborValidationError::UnassignedNeighborSlot { facet_index: 0, .. },
            }
        );
    }

    /// Checks that a k=2 flip and its inverse preserve topology in dimension `D`.
    #[expect(
        clippy::too_many_lines,
        reason = "The property fixture keeps k=2 setup, forward flip, inverse flip, and invariant checks together so failing cases shrink with full context."
    )]
    fn prop_bistellar_k2_roundtrip_for_dim<const D: usize>(
        offset: f64,
        scale: f64,
    ) -> Result<(), TestCaseError> {
        let _tracing = test_tracing("warn");
        let mut tds: Tds<(), (), D> = Tds::empty();
        let mut shared_vertices = Vec::with_capacity(D);
        for i in 0..D {
            let vertex = tds
                .insert_vertex_with_mapping(
                    vertex!(translated_scaled_unit_vector::<D>(i, offset, scale)).unwrap(),
                )
                .map_err(|err| {
                    TestCaseError::fail(format!("shared vertex insertion failed: {err:?}"))
                })?;
            shared_vertices.push(vertex);
        }

        let opposite_a = tds
            .insert_vertex_with_mapping(vertex!([offset; D]).unwrap())
            .map_err(|err| TestCaseError::fail(format!("opposite A insertion failed: {err:?}")))?;
        let opposite_b = tds
            .insert_vertex_with_mapping(vertex!([offset + scale; D]).unwrap())
            .map_err(|err| TestCaseError::fail(format!("opposite B insertion failed: {err:?}")))?;

        let mut vertices_with_first_opposite = shared_vertices.clone();
        vertices_with_first_opposite.push(opposite_a);
        let simplex_a = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vertices_with_first_opposite, None).map_err(|err| {
                    TestCaseError::fail(format!("simplex A creation failed: {err:?}"))
                })?,
            )
            .map_err(|err| TestCaseError::fail(format!("simplex A insertion failed: {err:?}")))?;

        let mut vertices_with_second_opposite = shared_vertices.clone();
        vertices_with_second_opposite.push(opposite_b);
        tds.insert_simplex_with_mapping(
            Simplex::try_new_with_data(vertices_with_second_opposite, None).map_err(|err| {
                TestCaseError::fail(format!("simplex B creation failed: {err:?}"))
            })?,
        )
        .map_err(|err| TestCaseError::fail(format!("simplex B insertion failed: {err:?}")))?;

        repair_neighbor_pointers(&mut tds)
            .map_err(|err| TestCaseError::fail(format!("neighbor repair failed: {err:?}")))?;

        let before = snapshot_topology(&tds);
        let facet = FacetHandle::from_validated(
            simplex_a,
            u8::try_from(D).map_err(|err| {
                TestCaseError::fail(format!("facet index conversion failed: {err:?}"))
            })?,
        );
        let context = build_k2_flip_context(&tds, facet)
            .map_err(|err| TestCaseError::fail(format!("k=2 context build failed: {err:?}")))?;
        let info = apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &context)
            .map_err(|err| TestCaseError::fail(format!("k=2 flip failed: {err:?}")))?;
        tds.is_valid()
            .map_err(|err| TestCaseError::fail(format!("post k=2 TDS invalid: {err:?}")))?;

        if D == 2 {
            let mut inverse_facet: Option<FacetHandle> = None;
            for &simplex_key in &info.new_simplices {
                let simplex = tds
                    .simplex(simplex_key)
                    .ok_or_else(|| TestCaseError::fail("new k=2 simplex missing"))?;
                if simplex.contains_vertex(opposite_a) && simplex.contains_vertex(opposite_b) {
                    let facet_index = simplex
                        .vertices()
                        .iter()
                        .position(|&vertex| vertex != opposite_a && vertex != opposite_b)
                        .ok_or_else(|| TestCaseError::fail("missing inverse k=2 facet vertex"))?;
                    inverse_facet = Some(FacetHandle::from_validated(
                        simplex_key,
                        u8::try_from(facet_index).map_err(|err| {
                            TestCaseError::fail(format!(
                                "inverse facet index conversion failed: {err:?}"
                            ))
                        })?,
                    ));
                    break;
                }
            }

            let facet =
                inverse_facet.ok_or_else(|| TestCaseError::fail("inverse k=2 facet not found"))?;
            let context_back = build_k2_flip_context(&tds, facet).map_err(|err| {
                TestCaseError::fail(format!("inverse k=2 context build failed: {err:?}"))
            })?;
            apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &context_back)
                .map_err(|err| TestCaseError::fail(format!("inverse k=2 flip failed: {err:?}")))?;
        } else {
            let inserted = inserted_face_vertices(&info, 2)?;
            let edge = match inserted.as_slice() {
                [a, b] => EdgeKey::from_validated_endpoints(*a, *b),
                _ => {
                    return Err(TestCaseError::fail(
                        "validated k=2 inserted-face arity changed",
                    ));
                }
            };
            let context_back = build_k2_flip_context_from_edge(&tds, edge).map_err(|err| {
                TestCaseError::fail(format!("inverse k=2 context build failed: {err:?}"))
            })?;
            apply_bistellar_flip_dynamic_raw(
                &GlobalTopology::Euclidean.model(),
                &mut tds,
                D,
                &context_back,
            )
            .map_err(|err| TestCaseError::fail(format!("inverse k=2 flip failed: {err:?}")))?;
        }

        tds.is_valid()
            .map_err(|err| TestCaseError::fail(format!("post inverse k=2 TDS invalid: {err:?}")))?;
        let after = snapshot_topology(&tds);
        prop_assert_eq!(after.vertices, before.vertices);
        prop_assert_eq!(after.simplex_vertices, before.simplex_vertices);
        Ok(())
    }

    /// Checks that a k=3 flip and its inverse preserve topology in dimension `D`.
    #[expect(
        clippy::too_many_lines,
        reason = "The property fixture keeps k=3 setup, forward flip, inverse flip, and invariant checks together so failing cases shrink with full context."
    )]
    fn prop_bistellar_k3_roundtrip_for_dim<const D: usize>(
        offset: f64,
        scale: f64,
    ) -> Result<(), TestCaseError> {
        let _tracing = test_tracing("warn");
        let ridge_vertex_count = D
            .checked_sub(1)
            .ok_or_else(|| TestCaseError::fail("k=3 fixture requires D >= 1"))?;
        let mut tds: Tds<(), (), D> = Tds::empty();
        let mut ridge_vertices = Vec::with_capacity(ridge_vertex_count);
        for i in 0..ridge_vertex_count {
            let vertex = tds
                .insert_vertex_with_mapping(
                    vertex!(translated_scaled_unit_vector::<D>(i, offset, scale)).unwrap(),
                )
                .map_err(|err| {
                    TestCaseError::fail(format!("ridge vertex insertion failed: {err:?}"))
                })?;
            ridge_vertices.push(vertex);
        }

        let a = tds
            .insert_vertex_with_mapping(vertex!([offset; D]).unwrap())
            .map_err(|err| TestCaseError::fail(format!("opposite A insertion failed: {err:?}")))?;
        let b = tds
            .insert_vertex_with_mapping(
                vertex!(translated_scaled_unit_vector::<D>(
                    ridge_vertex_count,
                    offset,
                    scale,
                ))
                .unwrap(),
            )
            .map_err(|err| TestCaseError::fail(format!("opposite B insertion failed: {err:?}")))?;
        let c = tds
            .insert_vertex_with_mapping(
                vertex!(translated_scaled_skewed_point::<D>(offset, scale)).unwrap(),
            )
            .map_err(|err| TestCaseError::fail(format!("opposite C insertion failed: {err:?}")))?;

        let mut first_vertices = ridge_vertices.clone();
        first_vertices.push(a);
        first_vertices.push(b);
        let first_simplex = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(first_vertices, None).map_err(
                |err| TestCaseError::fail(format!("simplex A creation failed: {err:?}")),
            )?)
            .map_err(|err| TestCaseError::fail(format!("simplex A insertion failed: {err:?}")))?;

        let mut second_vertices = ridge_vertices.clone();
        second_vertices.push(b);
        second_vertices.push(c);
        tds.insert_simplex_with_mapping(
            Simplex::try_new_with_data(second_vertices, None).map_err(|err| {
                TestCaseError::fail(format!("simplex B creation failed: {err:?}"))
            })?,
        )
        .map_err(|err| TestCaseError::fail(format!("simplex B insertion failed: {err:?}")))?;

        let mut third_vertices = ridge_vertices.clone();
        third_vertices.push(c);
        third_vertices.push(a);
        tds.insert_simplex_with_mapping(
            Simplex::try_new_with_data(third_vertices, None).map_err(|err| {
                TestCaseError::fail(format!("simplex C creation failed: {err:?}"))
            })?,
        )
        .map_err(|err| TestCaseError::fail(format!("simplex C insertion failed: {err:?}")))?;

        repair_neighbor_pointers(&mut tds)
            .map_err(|err| TestCaseError::fail(format!("neighbor repair failed: {err:?}")))?;

        let before = snapshot_topology(&tds);
        let ridge = RidgeHandle::from_validated(
            first_simplex,
            u8::try_from(ridge_vertex_count).map_err(|err| {
                TestCaseError::fail(format!("ridge index conversion failed: {err:?}"))
            })?,
            u8::try_from(D).map_err(|err| {
                TestCaseError::fail(format!("ridge index conversion failed: {err:?}"))
            })?,
        );
        let context = build_k3_flip_context(&tds, ridge)
            .map_err(|err| TestCaseError::fail(format!("k=3 context build failed: {err:?}")))?;
        let info = apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &context)
            .map_err(|err| TestCaseError::fail(format!("k=3 flip failed: {err:?}")))?;
        tds.is_valid()
            .map_err(|err| TestCaseError::fail(format!("post k=3 TDS invalid: {err:?}")))?;

        if D == 3 {
            let mut inverse_facet: Option<FacetHandle> = None;
            for &simplex_key in &info.new_simplices {
                let simplex = tds
                    .simplex(simplex_key)
                    .ok_or_else(|| TestCaseError::fail("new k=3 simplex missing"))?;
                if simplex.contains_vertex(a)
                    && simplex.contains_vertex(b)
                    && simplex.contains_vertex(c)
                {
                    let facet_index = simplex
                        .vertices()
                        .iter()
                        .position(|&vertex| vertex != a && vertex != b && vertex != c)
                        .ok_or_else(|| TestCaseError::fail("missing inverse k=3 facet vertex"))?;
                    inverse_facet = Some(FacetHandle::from_validated(
                        simplex_key,
                        u8::try_from(facet_index).map_err(|err| {
                            TestCaseError::fail(format!(
                                "inverse facet index conversion failed: {err:?}"
                            ))
                        })?,
                    ));
                    break;
                }
            }

            let facet =
                inverse_facet.ok_or_else(|| TestCaseError::fail("inverse k=3 facet not found"))?;
            let context_back = build_k2_flip_context(&tds, facet).map_err(|err| {
                TestCaseError::fail(format!("inverse k=3 context build failed: {err:?}"))
            })?;
            apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &context_back)
                .map_err(|err| TestCaseError::fail(format!("inverse k=3 flip failed: {err:?}")))?;
        } else {
            let inserted = inserted_face_vertices(&info, 3)?;
            let triangle = match inserted.as_slice() {
                [a, b, c] => TriangleHandle::try_new(*a, *b, *c).map_err(|err| {
                    TestCaseError::fail(format!("invalid inserted triangle: {err}"))
                })?,
                _ => {
                    return Err(TestCaseError::fail(
                        "validated k=3 inserted-face arity changed",
                    ));
                }
            };
            let context_back =
                build_k3_flip_context_from_triangle(&tds, triangle).map_err(|err| {
                    TestCaseError::fail(format!("inverse k=3 context build failed: {err:?}"))
                })?;
            apply_bistellar_flip_dynamic_raw(
                &GlobalTopology::Euclidean.model(),
                &mut tds,
                ridge_vertex_count,
                &context_back,
            )
            .map_err(|err| TestCaseError::fail(format!("inverse k=3 flip failed: {err:?}")))?;
        }

        tds.is_valid()
            .map_err(|err| TestCaseError::fail(format!("post inverse k=3 TDS invalid: {err:?}")))?;
        let after = snapshot_topology(&tds);
        prop_assert_eq!(after.vertices, before.vertices);
        prop_assert_eq!(after.simplex_vertices, before.simplex_vertices);
        Ok(())
    }

    macro_rules! gen_bistellar_k2_roundtrip_properties {
        ($($dim:literal),+ $(,)?) => {
            pastey::paste! {
                $(
                    proptest! {
                        #![proptest_config(ProptestConfig::with_cases(16))]

                        #[test]
                        fn [<prop_bistellar_k2_roundtrip_ $dim d>](
                            offset in -2.0_f64..2.0,
                            scale in 0.5_f64..2.0,
                        ) {
                            prop_bistellar_k2_roundtrip_for_dim::<$dim>(offset, scale)?;
                        }
                    }
                )+
            }
        };
    }

    /// Exercises the 2D k=2 roundtrip fixture under non-proptest coverage runs.
    #[test]
    fn test_bistellar_k2_roundtrip_smoke_2d() {
        prop_bistellar_k2_roundtrip_for_dim::<2>(0.25, 1.0).unwrap();
    }

    /// Exercises the higher-dimensional k=2 inverse path under non-proptest coverage runs.
    #[test]
    fn test_bistellar_k2_roundtrip_smoke_4d() {
        prop_bistellar_k2_roundtrip_for_dim::<4>(-0.25, 1.25).unwrap();
    }

    macro_rules! gen_bistellar_k3_roundtrip_properties {
        ($($dim:literal),+ $(,)?) => {
            pastey::paste! {
                $(
                    proptest! {
                        #![proptest_config(ProptestConfig::with_cases(16))]

                        #[test]
                        fn [<prop_bistellar_k3_roundtrip_ $dim d>](
                            offset in -2.0_f64..2.0,
                            scale in 0.5_f64..2.0,
                        ) {
                            prop_bistellar_k3_roundtrip_for_dim::<$dim>(offset, scale)?;
                        }
                    }
                )+
            }
        };
    }

    /// Exercises the 3D k=3 roundtrip fixture under non-proptest coverage runs.
    #[test]
    fn test_bistellar_k3_roundtrip_smoke_3d() {
        prop_bistellar_k3_roundtrip_for_dim::<3>(0.25, 1.0).unwrap();
    }

    /// Exercises the higher-dimensional k=3 inverse path under non-proptest coverage runs.
    #[test]
    fn test_bistellar_k3_roundtrip_smoke_4d() {
        prop_bistellar_k3_roundtrip_for_dim::<4>(-0.25, 1.25).unwrap();
    }

    gen_bistellar_k2_roundtrip_properties!(2, 3, 4, 5);
    gen_bistellar_k3_roundtrip_properties!(3, 4, 5);

    macro_rules! test_bistellar_roundtrip_dimension {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_bistellar_k1_roundtrip_ $dim d>]() {
                    let _tracing = test_tracing("warn");
                    let mut tds: Tds<(), (), $dim> = Tds::empty();

                    let origin = tds.insert_vertex_with_mapping(vertex!([0.0; $dim]).unwrap()).unwrap();
                    let mut vertices = Vec::with_capacity($dim + 1);
                    vertices.push(origin);
                    for i in 0..$dim {
                        let v = tds
                            .insert_vertex_with_mapping(vertex!(unit_vector::<$dim>(i)).unwrap())
                            .unwrap();
                        vertices.push(v);
                    }

                    let simplex_key = tds
                        .insert_simplex_with_mapping(Simplex::try_new_with_data(vertices, None).unwrap())
                        .unwrap();

                    let before = snapshot_topology(&tds);

                    let new_vertex = vertex!([0.1; $dim]).unwrap();
                    let new_uuid = new_vertex.uuid();
                    let _info = apply_bistellar_flip_k1_raw(&GlobalTopology::Euclidean.model(), &mut tds, simplex_key, new_vertex, None)
                        .unwrap();
                    assert!(tds.is_valid().is_ok());

                    let new_key = tds.vertex_key_from_uuid(&new_uuid).unwrap();
                    let _info_back =
                        apply_bistellar_flip_k1_inverse_raw(&GlobalTopology::Euclidean.model(), &mut tds, new_key).unwrap();
                    assert!(tds.is_valid().is_ok());

                    assert_eq!(snapshot_topology(&tds), before);
                }

                #[test]
                fn [<test_bistellar_k2_roundtrip_ $dim d>]() {
                    let _tracing = test_tracing("warn");
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let mut shared_vertices = Vec::with_capacity($dim);
                    for i in 0..$dim {
                        let v = tds
                            .insert_vertex_with_mapping(vertex!(unit_vector::<$dim>(i)).unwrap())
                            .unwrap();
                        shared_vertices.push(v);
                    }

                    let opposite_a = tds
                        .insert_vertex_with_mapping(vertex!([0.0; $dim]).unwrap())
                        .unwrap();
                    let opposite_b = tds
                        .insert_vertex_with_mapping(vertex!([1.0; $dim]).unwrap())
                        .unwrap();

                    let mut vertices_with_first_opposite = shared_vertices.clone();
                    vertices_with_first_opposite.push(opposite_a);
                    let simplex_a = tds
                        .insert_simplex_with_mapping(
                            Simplex::try_new_with_data(vertices_with_first_opposite, None).unwrap(),
                        )
                        .unwrap();

                    let mut vertices_with_second_opposite = shared_vertices.clone();
                    vertices_with_second_opposite.push(opposite_b);
                    let _simplex_b = tds
                        .insert_simplex_with_mapping(
                            Simplex::try_new_with_data(vertices_with_second_opposite, None).unwrap(),
                        )
                        .unwrap();

                    repair_neighbor_pointers(&mut tds).unwrap();

                    let before = snapshot_topology(&tds);

                    let facet = FacetHandle::from_validated(simplex_a, u8::try_from($dim).unwrap());
                    let context = build_k2_flip_context(&tds, facet).unwrap();
                    let info = apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &context).unwrap();
                    assert!(tds.is_valid().is_ok());

                    if $dim == 2 {
                        let mut inverse_facet: Option<FacetHandle> = None;
                        for &simplex_key in &info.new_simplices {
                            let simplex = tds.simplex(simplex_key).unwrap();
                            if simplex.contains_vertex(opposite_a) && simplex.contains_vertex(opposite_b) {
                                let facet_index = simplex
                                    .vertices()
                                    .iter()
                                    .position(|&v| v != opposite_a && v != opposite_b)
                                    .expect("missing shared vertex for inverse k=2");
                                inverse_facet = Some(FacetHandle::from_validated(
                                    simplex_key,
                                    u8::try_from(facet_index).unwrap(),
                                ));
                                break;
                            }
                        }

                        let facet = inverse_facet.expect("inverse k=2 facet not found");
                        let context_back = build_k2_flip_context(&tds, facet).unwrap();
                        let _info_back =
                            apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &context_back).unwrap();
                    } else {
                        let edge = EdgeKey::from_validated_endpoints(opposite_a, opposite_b);
                        let context_back = build_k2_flip_context_from_edge(&tds, edge).unwrap();
                        let _info_back =
                            apply_bistellar_flip_dynamic_raw(&GlobalTopology::Euclidean.model(), &mut tds, $dim, &context_back)
                                .unwrap();
                    }

                    assert!(tds.is_valid().is_ok());
                    let after = snapshot_topology(&tds);
                    assert_same_vertex_simplex_topology(&after, &before);
                }
            }
        };
        ($dim:literal, k3) => {
            test_bistellar_roundtrip_dimension!($dim);
            pastey::paste! {
                #[test]
                fn [<test_bistellar_k3_roundtrip_ $dim d>]() {
                    let _tracing = test_tracing("warn");
                    let mut tds: Tds<(), (), $dim> = Tds::empty();
                    let mut ridge_vertices = Vec::with_capacity($dim - 1);
                    for i in 0..($dim - 1) {
                        let v = tds
                            .insert_vertex_with_mapping(vertex!(unit_vector::<$dim>(i)).unwrap())
                            .unwrap();
                        ridge_vertices.push(v);
                    }

                    let a = tds
                        .insert_vertex_with_mapping(vertex!([0.0; $dim]).unwrap())
                        .unwrap();
                    let b = tds
                        .insert_vertex_with_mapping(vertex!(unit_vector::<$dim>($dim - 1)).unwrap())
                        .unwrap();
                    let c = tds
                        .insert_vertex_with_mapping(vertex!(skewed_point::<$dim>()).unwrap())
                        .unwrap();

                    let mut c1_vertices = ridge_vertices.clone();
                    c1_vertices.push(a);
                    c1_vertices.push(b);
                    let c1 = tds
                        .insert_simplex_with_mapping(Simplex::try_new_with_data(c1_vertices, None).unwrap())
                        .unwrap();

                    let mut c2_vertices = ridge_vertices.clone();
                    c2_vertices.push(b);
                    c2_vertices.push(c);
                    let _c2 = tds
                        .insert_simplex_with_mapping(Simplex::try_new_with_data(c2_vertices, None).unwrap())
                        .unwrap();

                    let mut c3_vertices = ridge_vertices.clone();
                    c3_vertices.push(c);
                    c3_vertices.push(a);
                    let _c3 = tds
                        .insert_simplex_with_mapping(Simplex::try_new_with_data(c3_vertices, None).unwrap())
                        .unwrap();

                    repair_neighbor_pointers(&mut tds).unwrap();

                    let before = snapshot_topology(&tds);

                    let ridge = RidgeHandle::from_validated(
                        c1,
                        u8::try_from($dim - 1).unwrap(),
                        u8::try_from($dim).unwrap(),
                    );
                    let context = build_k3_flip_context(&tds, ridge).unwrap();
                    let info = apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &context).unwrap();
                    assert!(tds.is_valid().is_ok());

                    if $dim == 3 {
                        let mut inverse_facet: Option<FacetHandle> = None;
                        for &simplex_key in &info.new_simplices {
                            let simplex = tds.simplex(simplex_key).unwrap();
                            if simplex.contains_vertex(a)
                                && simplex.contains_vertex(b)
                                && simplex.contains_vertex(c)
                            {
                                let facet_index = simplex
                                    .vertices()
                                    .iter()
                                    .position(|&v| v != a && v != b && v != c)
                                    .expect("missing ridge vertex for inverse k=3");
                                inverse_facet = Some(FacetHandle::from_validated(
                                    simplex_key,
                                    u8::try_from(facet_index).unwrap(),
                                ));
                                break;
                            }
                        }

                        let facet = inverse_facet.expect("inverse k=3 facet not found");
                        let context_back = build_k2_flip_context(&tds, facet).unwrap();
                        let _info_back =
                            apply_bistellar_flip_raw(&GlobalTopology::Euclidean.model(), &mut tds, &context_back).unwrap();
                    } else {
                        let triangle = TriangleHandle::try_new(a, b, c).unwrap();
                        let context_back =
                            build_k3_flip_context_from_triangle(&tds, triangle).unwrap();
                        let _info_back = apply_bistellar_flip_dynamic_raw(&GlobalTopology::Euclidean.model(),
                            &mut tds,
                            $dim - 1,
                            &context_back,
                        )
                        .unwrap();
                    }

                    assert!(tds.is_valid().is_ok());
                    let after = snapshot_topology(&tds);
                    assert_same_vertex_simplex_topology(&after, &before);
                }
            }
        };
    }

    test_bistellar_roundtrip_dimension!(2);
    test_bistellar_roundtrip_dimension!(3, k3);
    test_bistellar_roundtrip_dimension!(4, k3);
    test_bistellar_roundtrip_dimension!(5, k3);
}
