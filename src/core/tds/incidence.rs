//! Canonical vertex-to-simplices incidence index for TDS storage.

#![forbid(unsafe_code)]

#[cfg(feature = "count-calls")]
use crate::call_counts::Operation;
use crate::core::collections::{
    Entry, MAX_PRACTICAL_DIMENSION_SIZE, SmallBuffer, VertexToSimplicesMap,
    fast_hash_map_with_capacity,
};
use crate::core::tds::errors::{TdsError, VertexIncidenceIndexError};
use crate::core::tds::{SimplexKey, VertexKey};

/// Invariant-bearing owner of the exact vertex → incident simplices relation.
///
/// Isolated vertices are represented by present-but-empty entries. All mutation
/// methods are relation-specific so callers cannot accidentally create entries
/// for missing vertices or remove vertices that still own simplex incidence.
#[derive(Clone, Debug, Default)]
pub(crate) struct VertexIncidenceIndex {
    map: VertexToSimplicesMap,
}

/// Rollback record for an exact simplex-incidence removal.
///
/// A successful removal may use unordered buffer operations for speed, but a
/// failed multi-step mutation must be able to restore every touched incidence
/// buffer exactly. This record stores the removed simplex and the per-vertex
/// positions needed to undo [`VertexIncidenceIndex::remove_simplex`].
#[derive(Clone, Debug)]
pub(super) struct SimplexIncidenceRemoval {
    simplex_key: SimplexKey,
    removed_vertices: SmallBuffer<RemovedVertexIncidence, MAX_PRACTICAL_DIMENSION_SIZE>,
}

/// Before-image of one vertex's canonical incidence buffer.
pub(super) type VertexIncidenceSnapshot =
    Option<SmallBuffer<SimplexKey, MAX_PRACTICAL_DIMENSION_SIZE>>;

/// Position of one removed simplex key inside one vertex incidence buffer.
///
/// `remove_simplex` uses `swap_remove` on the success path, so rollback needs
/// both the vertex and original position to restore the displaced tail element.
#[derive(Clone, Copy, Debug)]
struct RemovedVertexIncidence {
    vertex_key: VertexKey,
    position: usize,
}

impl VertexIncidenceIndex {
    /// Captures one incidence entry for a proportional rollback journal.
    pub(super) fn snapshot_entry(&self, vertex_key: VertexKey) -> VertexIncidenceSnapshot {
        self.map.get(&vertex_key).cloned()
    }

    /// Restores one incidence entry from a proportional rollback journal.
    pub(super) fn restore_entry(
        &mut self,
        vertex_key: VertexKey,
        incident_simplices: VertexIncidenceSnapshot,
    ) {
        if let Some(incident_simplices) = incident_simplices {
            self.map.insert(vertex_key, incident_simplices);
        } else {
            self.map.remove(&vertex_key);
        }
    }

    /// Creates an empty incidence index with capacity for `vertex_capacity` vertices.
    #[must_use]
    pub(super) fn with_vertex_capacity(vertex_capacity: usize) -> Self {
        Self {
            map: fast_hash_map_with_capacity(vertex_capacity),
        }
    }

    /// Returns the compact backing map for validation and diagnostics.
    #[must_use]
    pub(in crate::core) const fn as_map(&self) -> &VertexToSimplicesMap {
        &self.map
    }

    /// Returns every simplex key incident to `vertex_key`.
    ///
    /// The returned order is an implementation detail of the incidence buffers
    /// and is not part of the public adjacency-query contract.
    pub(in crate::core) fn simplex_keys(
        &self,
        vertex_key: VertexKey,
    ) -> impl Iterator<Item = SimplexKey> + '_ {
        #[cfg(feature = "count-calls")]
        Operation::IncidentSimplices.record(None);
        self.map
            .get(&vertex_key)
            .into_iter()
            .flat_map(|simplices| simplices.iter().copied())
    }

    /// Returns one simplex incident to `vertex_key`, when the vertex is not isolated.
    ///
    /// The returned key is a canonical incidence-index lookup, not a scan of
    /// simplex storage. Callers that need to expose the key as a vertex hint
    /// should still validate that the simplex exists before storing it.
    #[must_use]
    #[inline]
    pub(in crate::core) fn first_simplex(&self, vertex_key: VertexKey) -> Option<SimplexKey> {
        self.map
            .get(&vertex_key)
            .and_then(|simplices| simplices.first().copied())
    }

    /// Returns the number of incident simplices for `vertex_key`.
    #[must_use]
    pub(crate) fn number_of_simplices(&self, vertex_key: VertexKey) -> usize {
        let Some(incident_simplices) = self.map.get(&vertex_key) else {
            return 0;
        };
        incident_simplices.len()
    }

    /// Registers a newly inserted isolated vertex.
    ///
    /// # Errors
    ///
    /// Returns [`TdsError::InvalidIncidenceIndex`] if the vertex already has
    /// an incidence entry.
    pub(super) fn insert_vertex(&mut self, vertex_key: VertexKey) -> Result<(), TdsError> {
        let Entry::Vacant(entry) = self.map.entry(vertex_key) else {
            return Err(TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::DuplicateVertex { vertex_key },
            });
        };
        entry.insert(SmallBuffer::new());
        Ok(())
    }

    /// Removes an isolated vertex entry.
    ///
    /// # Errors
    ///
    /// Returns [`TdsError::InvalidIncidenceIndex`] if the vertex has no entry or still has incident
    /// simplices.
    pub(super) fn remove_isolated_vertex(&mut self, vertex_key: VertexKey) -> Result<(), TdsError> {
        let Entry::Occupied(entry) = self.map.entry(vertex_key) else {
            return Err(TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::MissingVertex {
                    vertex_key,
                    simplex_key: None,
                },
            });
        };

        if !entry.get().is_empty() {
            return Err(TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::VertexStillIncident {
                    vertex_key,
                    count: entry.get().len(),
                },
            });
        }

        entry.remove();
        Ok(())
    }

    /// Registers `simplex_key` under each of its vertices.
    ///
    /// # Errors
    ///
    /// Returns a typed error if a vertex is missing from the index or if this
    /// simplex is already recorded for any listed vertex. Repeated vertex keys
    /// contribute one canonical incidence, as required by periodic lifted cells.
    pub(super) fn insert_simplex(
        &mut self,
        simplex_key: SimplexKey,
        vertices: &[VertexKey],
    ) -> Result<(), TdsError> {
        self.register_simplex::<true>(simplex_key, vertices)
    }

    /// Storage yields each live simplex once when rebuilding a fresh index.
    /// Repeated vertex slots in a periodic cell still count just once.
    pub(super) fn append_unique_simplex(
        &mut self,
        simplex_key: SimplexKey,
        vertices: &[VertexKey],
    ) -> Result<(), TdsError> {
        self.register_simplex::<false>(simplex_key, vertices)
    }

    fn register_simplex<const CHECK_DUPLICATE: bool>(
        &mut self,
        simplex_key: SimplexKey,
        vertices: &[VertexKey],
    ) -> Result<(), TdsError> {
        let mut inserted_vertices =
            SmallBuffer::<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>::with_capacity(vertices.len());

        for &vertex_key in vertices {
            if inserted_vertices.contains(&vertex_key) {
                continue;
            }
            let Some(incident_simplices) = self.map.get_mut(&vertex_key) else {
                self.rollback_inserted_simplex(simplex_key, &inserted_vertices);
                return Err(TdsError::InvalidIncidenceIndex {
                    source: VertexIncidenceIndexError::MissingVertex {
                        vertex_key,
                        simplex_key: Some(simplex_key),
                    },
                });
            };

            if CHECK_DUPLICATE && incident_simplices.contains(&simplex_key) {
                self.rollback_inserted_simplex(simplex_key, &inserted_vertices);
                return Err(TdsError::InvalidIncidenceIndex {
                    source: VertexIncidenceIndexError::DuplicateSimplex {
                        vertex_key,
                        simplex_key,
                    },
                });
            }

            incident_simplices.push(simplex_key);
            inserted_vertices.push(vertex_key);
        }

        Ok(())
    }

    /// Removes `simplex_key` from each of its vertices.
    ///
    /// On success, returns a rollback record that can restore the exact previous
    /// incidence buffers. Callers that are completing the mutation should drop
    /// the record; callers aborting a larger transaction should pass it to
    /// [`Self::rollback_removed_simplex`].
    ///
    /// Successful removal does not preserve the order of each vertex's incident
    /// simplex buffer. Query APIs therefore expose this relation as unordered.
    ///
    /// # Errors
    ///
    /// Returns a typed error if a vertex is missing from the index or if this
    /// simplex is not currently recorded for any listed vertex. Repeated vertex
    /// keys remove one canonical incidence. If an error occurs after some
    /// vertex incidence entries have been removed, those entries are rolled back
    /// before the error is returned.
    pub(super) fn remove_simplex(
        &mut self,
        simplex_key: SimplexKey,
        vertices: &[VertexKey],
    ) -> Result<SimplexIncidenceRemoval, TdsError> {
        let mut removal = SimplexIncidenceRemoval {
            simplex_key,
            removed_vertices:
                SmallBuffer::<RemovedVertexIncidence, MAX_PRACTICAL_DIMENSION_SIZE>::with_capacity(
                    vertices.len(),
                ),
        };

        for &vertex_key in vertices {
            if removal
                .removed_vertices
                .iter()
                .any(|removed| removed.vertex_key == vertex_key)
            {
                continue;
            }
            let Some(incident_simplices) = self.map.get_mut(&vertex_key) else {
                self.rollback_removed_simplex(&removal);
                return Err(TdsError::InvalidIncidenceIndex {
                    source: VertexIncidenceIndexError::MissingVertex {
                        vertex_key,
                        simplex_key: Some(simplex_key),
                    },
                });
            };

            let Some(position) = incident_simplices
                .iter()
                .position(|candidate| *candidate == simplex_key)
            else {
                self.rollback_removed_simplex(&removal);
                return Err(TdsError::InvalidIncidenceIndex {
                    source: VertexIncidenceIndexError::MissingSimplex {
                        vertex_key,
                        simplex_key,
                    },
                });
            };

            incident_simplices.swap_remove(position);
            removal.removed_vertices.push(RemovedVertexIncidence {
                vertex_key,
                position,
            });
        }

        Ok(removal)
    }

    /// Removes an already-inserted simplex from partially updated vertices.
    ///
    /// This is the insertion-side rollback path for [`Self::insert_simplex`].
    /// It restores the relation as a set; insertion rollback is only used before
    /// the simplex becomes externally visible, so buffer order is not observable.
    fn rollback_inserted_simplex(&mut self, simplex_key: SimplexKey, vertices: &[VertexKey]) {
        for &vertex_key in vertices {
            if let Some(incident_simplices) = self.map.get_mut(&vertex_key)
                && let Some(position) = incident_simplices
                    .iter()
                    .position(|candidate| *candidate == simplex_key)
            {
                incident_simplices.swap_remove(position);
            }
        }
    }

    /// Restores a previous [`Self::remove_simplex`] operation exactly.
    ///
    /// This rollback is order-preserving: each touched incidence buffer is
    /// restored to its state before the corresponding removal. `Tds` batch
    /// mutation uses this to keep failed removals from perturbing later
    /// adjacency queries or diagnostics.
    pub(super) fn rollback_removed_simplex(&mut self, removal: &SimplexIncidenceRemoval) {
        for removed_vertex in removal.removed_vertices.iter().rev() {
            if let Some(incident_simplices) = self.map.get_mut(&removed_vertex.vertex_key) {
                if removed_vertex.position < incident_simplices.len() {
                    let displaced_simplex = incident_simplices[removed_vertex.position];
                    incident_simplices.push(displaced_simplex);
                    incident_simplices[removed_vertex.position] = removal.simplex_key;
                } else {
                    incident_simplices.push(removal.simplex_key);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slotmap::KeyData;

    impl VertexIncidenceIndex {
        /// Returns `true` when a fixture index has no vertex entries.
        #[must_use]
        pub(crate) fn is_empty(&self) -> bool {
            self.map.is_empty()
        }

        /// Returns whether a fixture index contains `vertex_key`.
        #[must_use]
        pub(crate) fn contains_vertex(&self, vertex_key: VertexKey) -> bool {
            self.map.contains_key(&vertex_key)
        }

        /// Clears one fixture incidence list without removing its vertex entry.
        pub(in crate::core) fn clear_vertex_for_test(&mut self, vertex_key: VertexKey) {
            if let Some(incident_simplices) = self.map.get_mut(&vertex_key) {
                incident_simplices.clear();
            }
        }
    }

    fn vertex_key(raw: u64) -> VertexKey {
        VertexKey::from(KeyData::from_ffi(raw))
    }

    fn simplex_key(raw: u64) -> SimplexKey {
        SimplexKey::from(KeyData::from_ffi(raw))
    }

    #[test]
    fn insert_vertex_rejects_duplicate_entry() {
        let mut index = VertexIncidenceIndex::default();
        let vertex = vertex_key(1);
        index.insert_vertex(vertex).unwrap();

        let err = index.insert_vertex(vertex).unwrap_err();

        assert_eq!(
            err,
            TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::DuplicateVertex { vertex_key: vertex }
            }
        );
        assert!(index.contains_vertex(vertex));
        assert_eq!(index.number_of_simplices(vertex), 0);
    }

    #[test]
    fn fresh_index_keeps_one_incidence_per_periodic_cell() {
        for degree in [32, 128, 512] {
            let mut index = VertexIncidenceIndex::default();
            let hub = vertex_key(1);
            index.insert_vertex(hub).unwrap();
            for id in 1..=degree {
                index
                    .append_unique_simplex(simplex_key(id), &[hub, hub, hub])
                    .unwrap();
            }
            let before = index.as_map().clone();
            let error = index
                .append_unique_simplex(simplex_key(degree + 1), &[hub, vertex_key(2)])
                .unwrap_err();
            assert_eq!(
                error,
                TdsError::InvalidIncidenceIndex {
                    source: VertexIncidenceIndexError::MissingVertex {
                        vertex_key: vertex_key(2),
                        simplex_key: Some(simplex_key(degree + 1))
                    }
                }
            );
            assert_eq!(index.as_map(), &before);
            assert_eq!(
                index.number_of_simplices(hub),
                usize::try_from(degree).unwrap()
            );
        }
    }

    #[test]
    fn insert_simplex_rejects_missing_vertex_entry() {
        let mut index = VertexIncidenceIndex::default();
        let err = index
            .insert_simplex(simplex_key(1), &[vertex_key(1)])
            .unwrap_err();
        assert_eq!(
            err,
            TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::MissingVertex {
                    vertex_key: vertex_key(1),
                    simplex_key: Some(simplex_key(1))
                }
            }
        );
    }

    #[test]
    fn insert_simplex_rolls_back_when_later_vertex_entry_is_missing() {
        let mut index = VertexIncidenceIndex::default();
        let existing = vertex_key(1);
        let missing = vertex_key(2);
        let simplex = simplex_key(1);
        index.insert_vertex(existing).unwrap();

        let err = index
            .insert_simplex(simplex, &[existing, missing])
            .unwrap_err();

        assert_eq!(
            err,
            TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::MissingVertex {
                    vertex_key: missing,
                    simplex_key: Some(simplex)
                }
            }
        );
        assert_eq!(index.number_of_simplices(existing), 0);
    }

    #[test]
    fn insert_simplex_records_repeated_vertex_key_once() {
        let mut index = VertexIncidenceIndex::default();
        let vertex = vertex_key(1);
        let simplex = simplex_key(1);
        index.insert_vertex(vertex).unwrap();

        index
            .insert_simplex(simplex, &[vertex, vertex])
            .expect("periodic lifted slots share one canonical incidence");

        assert_eq!(index.number_of_simplices(vertex), 1);
        assert_eq!(
            index.simplex_keys(vertex).collect::<Vec<_>>(),
            vec![simplex]
        );
    }

    #[test]
    fn insert_simplex_rejection_at_later_duplicate_restores_full_index_and_allows_retry() {
        let mut index = VertexIncidenceIndex::default();
        let first = vertex_key(1);
        let second = vertex_key(2);
        let isolated = vertex_key(3);
        let existing = simplex_key(1);
        let candidate = simplex_key(2);
        for vertex in [first, second, isolated] {
            index.insert_vertex(vertex).unwrap();
        }
        index.insert_simplex(existing, &[first, second]).unwrap();
        index.insert_simplex(candidate, &[second]).unwrap();
        let before = index.as_map().clone();

        let err = index
            .insert_simplex(candidate, &[first, second])
            .unwrap_err();

        assert_eq!(
            err,
            TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::DuplicateSimplex {
                    vertex_key: second,
                    simplex_key: candidate
                }
            }
        );
        assert_eq!(index.as_map(), &before);

        index.remove_simplex(candidate, &[second]).unwrap();
        index.insert_simplex(candidate, &[first, second]).unwrap();
        assert_eq!(
            index.simplex_keys(first).collect::<Vec<_>>(),
            vec![existing, candidate]
        );
        assert_eq!(
            index.simplex_keys(second).collect::<Vec<_>>(),
            vec![existing, candidate]
        );
        assert_eq!(index.number_of_simplices(isolated), 0);
    }

    #[test]
    fn first_simplex_returns_one_incident_simplex_without_scanning() {
        let mut index = VertexIncidenceIndex::default();
        let vertex = vertex_key(1);
        let isolated = vertex_key(2);
        let first = simplex_key(1);
        let second = simplex_key(2);
        index.insert_vertex(vertex).unwrap();
        index.insert_vertex(isolated).unwrap();

        index.insert_simplex(first, &[vertex]).unwrap();
        index.insert_simplex(second, &[vertex]).unwrap();

        assert_eq!(index.first_simplex(vertex), Some(first));
        assert_eq!(index.first_simplex(isolated), None);
        assert_eq!(index.first_simplex(vertex_key(3)), None);
    }

    #[test]
    fn remove_isolated_vertex_rejects_non_isolated_entry() {
        let mut index = VertexIncidenceIndex::default();
        let vertex = vertex_key(1);
        let simplex = simplex_key(1);
        index.insert_vertex(vertex).unwrap();
        index.insert_simplex(simplex, &[vertex]).unwrap();

        let err = index.remove_isolated_vertex(vertex).unwrap_err();
        assert_eq!(
            err,
            TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::VertexStillIncident {
                    vertex_key: vertex,
                    count: 1
                }
            }
        );
    }

    #[test]
    fn remove_isolated_vertex_rejects_missing_entry() {
        let mut index = VertexIncidenceIndex::default();

        let err = index.remove_isolated_vertex(vertex_key(1)).unwrap_err();

        assert_eq!(
            err,
            TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::MissingVertex {
                    vertex_key: vertex_key(1),
                    simplex_key: None
                }
            }
        );
        assert!(index.is_empty());
    }

    #[test]
    fn remove_simplex_removes_repeated_vertex_key_once() {
        let mut index = VertexIncidenceIndex::default();
        let vertex = vertex_key(1);
        let simplex = simplex_key(1);
        index.insert_vertex(vertex).unwrap();
        index.insert_simplex(simplex, &[vertex]).unwrap();

        let removal = index
            .remove_simplex(simplex, &[vertex, vertex])
            .expect("periodic lifted slots remove one canonical incidence");

        assert_eq!(removal.removed_vertices.len(), 1);
        assert_eq!(index.number_of_simplices(vertex), 0);
    }

    #[test]
    fn remove_simplex_rolls_back_order_exactly_when_later_vertex_is_missing() {
        let mut index = VertexIncidenceIndex::default();
        let vertex = vertex_key(1);
        let missing = vertex_key(2);
        let before = [simplex_key(1), simplex_key(2), simplex_key(3)];
        index.insert_vertex(vertex).unwrap();
        for simplex in before {
            index.insert_simplex(simplex, &[vertex]).unwrap();
        }

        let err = index
            .remove_simplex(before[1], &[vertex, missing])
            .unwrap_err();

        assert_eq!(
            err,
            TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::MissingVertex {
                    vertex_key: missing,
                    simplex_key: Some(before[1])
                }
            }
        );
        assert_eq!(
            index.simplex_keys(vertex).collect::<Vec<_>>(),
            before.to_vec()
        );
    }

    #[test]
    fn rollback_removed_simplex_restores_multiple_removals_exactly() {
        let mut index = VertexIncidenceIndex::default();
        let vertex = vertex_key(1);
        let before = [
            simplex_key(1),
            simplex_key(2),
            simplex_key(3),
            simplex_key(4),
        ];
        index.insert_vertex(vertex).unwrap();
        for simplex in before {
            index.insert_simplex(simplex, &[vertex]).unwrap();
        }

        let first_removal = index.remove_simplex(before[1], &[vertex]).unwrap();
        let second_removal = index.remove_simplex(before[2], &[vertex]).unwrap();
        index.rollback_removed_simplex(&second_removal);
        index.rollback_removed_simplex(&first_removal);

        assert_eq!(
            index.simplex_keys(vertex).collect::<Vec<_>>(),
            before.to_vec()
        );
    }

    #[test]
    fn remove_simplex_rejection_at_later_missing_incidence_restores_order_and_allows_retry() {
        let mut index = VertexIncidenceIndex::default();
        let first = vertex_key(1);
        let second = vertex_key(2);
        let isolated = vertex_key(3);
        let simplices = [simplex_key(1), simplex_key(2), simplex_key(3)];
        for vertex in [first, second, isolated] {
            index.insert_vertex(vertex).unwrap();
        }
        for simplex in simplices {
            index.insert_simplex(simplex, &[first]).unwrap();
        }
        index.insert_simplex(simplices[0], &[second]).unwrap();
        let before = index.as_map().clone();

        let err = index
            .remove_simplex(simplices[1], &[first, second])
            .unwrap_err();

        assert_eq!(
            err,
            TdsError::InvalidIncidenceIndex {
                source: VertexIncidenceIndexError::MissingSimplex {
                    vertex_key: second,
                    simplex_key: simplices[1]
                }
            }
        );
        assert_eq!(index.as_map(), &before);

        index.insert_simplex(simplices[1], &[second]).unwrap();
        let repaired = index.as_map().clone();
        let removal = index
            .remove_simplex(simplices[1], &[first, second])
            .unwrap();
        assert_eq!(
            index.simplex_keys(first).collect::<Vec<_>>(),
            vec![simplices[0], simplices[2]]
        );
        assert_eq!(
            index.simplex_keys(second).collect::<Vec<_>>(),
            vec![simplices[0]]
        );
        assert_eq!(index.number_of_simplices(isolated), 0);
        index.rollback_removed_simplex(&removal);
        assert_eq!(index.as_map(), &repaired);
    }

    #[test]
    fn simplex_incidence_round_trip_updates_only_listed_vertices() {
        let mut index = VertexIncidenceIndex::default();
        let a = vertex_key(1);
        let b = vertex_key(2);
        let isolated = vertex_key(3);
        let simplex = simplex_key(1);
        index.insert_vertex(a).unwrap();
        index.insert_vertex(b).unwrap();
        index.insert_vertex(isolated).unwrap();

        index.insert_simplex(simplex, &[a, b]).unwrap();
        assert_eq!(index.simplex_keys(a).collect::<Vec<_>>(), vec![simplex]);
        assert_eq!(index.simplex_keys(b).collect::<Vec<_>>(), vec![simplex]);
        assert_eq!(index.number_of_simplices(isolated), 0);

        index.remove_simplex(simplex, &[a, b]).unwrap();
        assert_eq!(index.number_of_simplices(a), 0);
        assert_eq!(index.number_of_simplices(b), 0);
        assert_eq!(index.number_of_simplices(isolated), 0);
    }
}
