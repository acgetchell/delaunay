//! Unpublished TDS assembly state.

#![forbid(unsafe_code)]

use super::model::UnverifiedTds;
use super::{
    SimplexKey, Tds, TdsConstructionError, TdsError, TdsMutationError, TdsRollbackSavepoint,
    VertexKey,
};
use crate::core::collections::{SimplexVertexKeyBuffer, collect_bounded};
use crate::core::simplex::{Simplex, SimplexValidationError};
use crate::core::vertex::Vertex;
use crate::refinement::RefinementError;
use thiserror::Error;

/// Typed failures while staging an explicit simplex in a [`TdsDraft`].
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum TdsDraftInsertionError {
    /// The supplied vertex-key list does not define a simplex of dimension `D`.
    #[error("the explicit simplex specification is invalid: {source}")]
    SimplexCreation {
        /// Typed simplex construction failure.
        #[source]
        source: SimplexValidationError,
    },
    /// The simplex conflicts with connectivity already staged in the draft.
    #[error("the explicit simplex could not be inserted into the TDS draft: {source}")]
    SimplexInsertion {
        /// Typed TDS insertion failure.
        #[source]
        source: Box<TdsConstructionError>,
    },
}

/// Typed failures while deriving and publishing a [`TdsDraft`].
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum TdsDraftError {
    /// Reciprocal simplex neighbors could not be derived.
    #[error("neighbor assignment failed while publishing a TDS draft: {source}")]
    NeighborAssignment {
        /// Typed TDS structural failure.
        #[source]
        source: Box<TdsError>,
    },
    /// Vertex-to-simplex incidence could not be derived.
    #[error("incident-simplex assignment failed while publishing a TDS draft: {source}")]
    IncidentAssignment {
        /// Typed TDS mutation failure.
        #[source]
        source: Box<TdsMutationError>,
    },
    /// Coherent combinatorial orientation could not be established.
    #[error("orientation normalization failed while publishing a TDS draft: {source}")]
    OrientationNormalization {
        /// Typed TDS orientation failure.
        #[source]
        source: Box<TdsError>,
    },
    /// Final cumulative Levels 1–2 validation failed.
    #[error("Levels 1-2 validation failed while publishing a TDS draft: {source}")]
    Validation {
        /// Typed TDS validation failure.
        #[source]
        source: Box<TdsError>,
    },
}

/// Mutable, unpublished assembly state for a [`Tds`].
///
/// A draft accepts explicit vertices and maximal simplices without choosing a
/// geometry-specific connectivity algorithm. It may temporarily lack enough
/// elements for a complete `D`-dimensional complex. Consuming
/// [`finish`](Self::finish) derives adjacency, incidence, and coherent
/// orientation before the storage can cross the public Levels 1–2 boundary.
///
/// Use [`TdsBuilder`](crate::tds::TdsBuilder) when the complete vertex slice and
/// index-based simplex specifications are already available. Use `TdsDraft`
/// when those explicit elements must be staged incrementally.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::CoordinateConversionError;
/// use delaunay::prelude::tds::{
///     TdsConstructionError, TdsDraft, TdsDraftError, TdsDraftInsertionError,
/// };
/// use delaunay::prelude::construction::vertex;
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Coordinate(#[from] CoordinateConversionError),
/// #     #[error(transparent)]
/// #     VertexInsertion(#[from] TdsConstructionError),
/// #     #[error(transparent)]
/// #     SimplexInsertion(#[from] TdsDraftInsertionError),
/// #     #[error(transparent)]
/// #     Publication(#[from] TdsDraftError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let mut draft: TdsDraft<(), (), 2> = TdsDraft::new();
/// let a = draft.insert_vertex(vertex![0.0, 0.0]?)?;
/// let b = draft.insert_vertex(vertex![1.0, 0.0]?)?;
/// let c = draft.insert_vertex(vertex![0.0, 1.0]?)?;
/// draft.insert_simplex([a, b, c])?;
///
/// let tds = draft.finish()?;
/// assert_eq!(tds.number_of_simplices(), 1);
/// assert!(tds.validate().is_ok());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
#[must_use = "call finish to publish the accumulated topology"]
pub struct TdsDraft<U, V, const D: usize> {
    storage: UnverifiedTds<U, V, D>,
}

impl<U, V, const D: usize> TdsDraft<U, V, D> {
    /// Creates an empty unpublished assembly workspace.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let draft = TdsDraft::<(), (), 2>::new();
    /// assert_eq!(draft.number_of_vertices(), 0);
    /// ```
    pub fn new() -> Self {
        Self {
            storage: UnverifiedTds::empty_unpublished(),
        }
    }

    /// Inserts a vertex into the unpublished assembly workspace.
    ///
    /// The returned key may be used to construct explicit [`Simplex`] values
    /// for [`insert_simplex`](Self::insert_simplex).
    ///
    /// # Errors
    ///
    /// Returns [`TdsConstructionError`] when the vertex cannot be inserted
    /// without violating a local TDS invariant.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let mut draft = TdsDraft::<(), (), 2>::new();
    /// let key = draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// assert!(draft.vertex(key).is_some());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn insert_vertex(
        &mut self,
        vertex: Vertex<U, D>,
    ) -> Result<VertexKey, TdsConstructionError> {
        self.storage.insert_vertex_with_mapping(vertex)
    }

    /// Inserts an explicit maximal simplex into the unpublished workspace.
    ///
    /// Supply keys issued by this draft. The draft checks simplex arity, key
    /// membership, duplicate connectivity, and facet multiplicity. A key from
    /// another owner can name a live slot here, so membership alone cannot
    /// establish its origin. [`finish`](Self::finish) derives neighbor links
    /// and establishes the cumulative Levels 1–2 proof.
    ///
    /// # Errors
    ///
    /// Returns [`TdsDraftInsertionError`] when the keys do not form a simplex
    /// of dimension `D` or the simplex violates a local TDS invariant.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    /// use delaunay::prelude::tds::{
    ///     TdsConstructionError, TdsDraft, TdsDraftError, TdsDraftInsertionError,
    /// };
    /// use delaunay::prelude::construction::vertex;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// #     #[error(transparent)]
    /// #     Vertex(#[from] TdsConstructionError),
    /// #     #[error(transparent)]
    /// #     Simplex(#[from] TdsDraftInsertionError),
    /// #     #[error(transparent)]
    /// #     Publication(#[from] TdsDraftError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let mut draft = TdsDraft::<(), (), 2>::new();
    /// let a = draft.insert_vertex(vertex![0.0, 0.0]?)?;
    /// let b = draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// let c = draft.insert_vertex(vertex![0.0, 1.0]?)?;
    /// draft.insert_simplex([a, b, c])?;
    /// assert_eq!(draft.finish()?.number_of_simplices(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert_simplex(
        &mut self,
        vertices: impl IntoIterator<Item = VertexKey>,
    ) -> Result<SimplexKey, TdsDraftInsertionError> {
        self.insert_simplex_with_data(vertices, None)
    }

    /// Inserts an explicit maximal simplex and optional payload.
    /// Use only keys from this draft, as in [`Self::insert_simplex`].
    ///
    /// # Errors
    ///
    /// Returns [`TdsDraftInsertionError`] when the keys do not form a simplex
    /// of dimension `D` or the simplex violates a local TDS invariant.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    /// use delaunay::prelude::tds::{
    ///     TdsConstructionError, TdsDraft, TdsDraftError, TdsDraftInsertionError,
    /// };
    /// use delaunay::prelude::construction::vertex;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// #     #[error(transparent)]
    /// #     Vertex(#[from] TdsConstructionError),
    /// #     #[error(transparent)]
    /// #     Simplex(#[from] TdsDraftInsertionError),
    /// #     #[error(transparent)]
    /// #     Publication(#[from] TdsDraftError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let mut draft = TdsDraft::<(), u8, 2>::new();
    /// let a = draft.insert_vertex(vertex![0.0, 0.0]?)?;
    /// let b = draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// let c = draft.insert_vertex(vertex![0.0, 1.0]?)?;
    /// let key = draft.insert_simplex_with_data([a, b, c], Some(7))?;
    /// let tds = draft.finish()?;
    /// assert_eq!(tds.simplex(key).and_then(|s| s.data()), Some(&7));
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert_simplex_with_data(
        &mut self,
        vertices: impl IntoIterator<Item = VertexKey>,
        data: Option<V>,
    ) -> Result<SimplexKey, TdsDraftInsertionError> {
        let expected = D.saturating_add(1);
        let (vertex_keys, actual): (SimplexVertexKeyBuffer, _) =
            collect_bounded(vertices, expected);
        if actual != expected {
            return Err(TdsDraftInsertionError::SimplexCreation {
                source: SimplexValidationError::VertexCountMismatch {
                    actual,
                    expected,
                    dimension: D,
                },
            });
        }
        let simplex = Simplex::try_new_with_data(vertex_keys, data)
            .map_err(|source| TdsDraftInsertionError::SimplexCreation { source })?;
        self.storage
            .insert_simplex_with_mapping(simplex)
            .map_err(|source| TdsDraftInsertionError::SimplexInsertion {
                source: Box::new(source),
            })
    }

    /// Returns the number of vertices currently staged by the draft.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let mut draft = TdsDraft::<(), (), 2>::new();
    /// draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// assert_eq!(draft.number_of_vertices(), 1);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn number_of_vertices(&self) -> usize {
        self.storage.number_of_vertices()
    }

    /// Returns the number of maximal simplices currently staged by the draft.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let mut draft = TdsDraft::<(), (), 2>::new();
    /// draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// assert_eq!(draft.number_of_simplices(), 0);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn number_of_simplices(&self) -> usize {
        self.storage.number_of_simplices()
    }

    /// Returns the dimension implied by the currently staged vertex count.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let draft = TdsDraft::<(), (), 2>::new();
    /// assert_eq!(draft.dim(), -1);
    /// ```
    #[must_use]
    pub fn dim(&self) -> i32 {
        self.storage.dim()
    }

    /// Returns a staged vertex by key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let mut draft = TdsDraft::<(), (), 2>::new();
    /// let key = draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// assert_eq!(draft.vertex(key).map(|v| v.dim()), Some(2));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn vertex(&self, key: VertexKey) -> Option<&Vertex<U, D>> {
        self.storage.vertex(key)
    }

    /// Iterates over the vertices currently staged by the draft.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let mut draft = TdsDraft::<(), (), 2>::new();
    /// let key = draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// assert_eq!(draft.vertices().map(|(k, _)| k).collect::<Vec<_>>(), [key]);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn vertices(&self) -> impl Iterator<Item = (VertexKey, &Vertex<U, D>)> {
        self.storage.vertices()
    }

    /// Returns whether the currently staged simplices are coherently oriented.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let mut draft = TdsDraft::<(), (), 2>::new();
    /// draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// assert!(draft.is_coherently_oriented());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn is_coherently_oriented(&self) -> bool {
        self.storage.is_coherently_oriented()
    }

    /// Validates the currently staged Levels 1–2 state.
    ///
    /// This checks the current unpublished storage's structural invariants.
    /// Construction completion is checked separately by [`Self::finish`];
    /// structural success alone does not publish a partial bootstrap.
    ///
    /// # Errors
    ///
    /// Returns the first cumulative Levels 1–2 validation failure.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let mut draft = TdsDraft::<(), (), 2>::new();
    /// draft.insert_vertex(vertex![1.0, 0.0]?)?;
    /// draft.validate_structure()?;
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn validate_structure(&self) -> Result<(), TdsError> {
        self.storage.validate()
    }

    /// Inserts a simplex after the caller has proved cross-simplex topology.
    pub(crate) fn insert_simplex_prechecked_topology(
        &mut self,
        simplex: Simplex<V, D>,
    ) -> Result<SimplexKey, TdsConstructionError> {
        self.storage
            .insert_simplex_with_prechecked_topology(simplex)
    }

    /// Consumes the draft and publishes it only after Levels 1–2 validation.
    ///
    /// # Errors
    ///
    /// Returns [`TdsDraftError`] when derived adjacency, incidence,
    /// orientation, or cumulative validation fails. The rejected workspace is
    /// dropped rather than exposed as a `Tds`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::tds::TdsDraft;
    ///
    /// let draft = TdsDraft::<(), (), 2>::new();
    /// let result = draft.finish();
    /// assert!(result.is_ok_and(|tds| tds.number_of_vertices() == 0));
    /// ```
    pub fn finish(self) -> Result<Tds<U, V, D>, TdsDraftError> {
        self.finish_recoverable()
            .map_err(RefinementError::into_reason)
    }

    /// Opens a move-safe rollback journal for a consuming publication attempt.
    pub(crate) fn begin_rollback_savepoint(&mut self) -> TdsRollbackSavepoint {
        self.storage.begin_rollback_savepoint()
    }

    /// Restores a rejected consuming publication attempt.
    pub(crate) fn rollback_savepoint(&mut self, savepoint: TdsRollbackSavepoint) {
        self.storage.rollback_savepoint(savepoint);
    }

    /// Commits a consuming publication attempt that did not leave this draft layer.
    pub(crate) fn commit_savepoint(&mut self, savepoint: TdsRollbackSavepoint) {
        self.storage.commit_savepoint(savepoint);
    }

    /// Publishes while retaining rejected storage for an internal rollback boundary.
    pub(crate) fn finish_recoverable(
        mut self,
    ) -> Result<Tds<U, V, D>, RefinementError<Self, TdsDraftError>> {
        if let Err(source) = self.storage.assign_neighbors() {
            return Err(RefinementError::new(
                self,
                TdsDraftError::NeighborAssignment {
                    source: Box::new(source),
                },
            ));
        }
        if let Err(source) = self.storage.assign_incident_simplices() {
            return Err(RefinementError::new(
                self,
                TdsDraftError::IncidentAssignment {
                    source: Box::new(source),
                },
            ));
        }
        if let Err(source) = self.storage.normalize_coherent_orientation() {
            return Err(RefinementError::new(
                self,
                TdsDraftError::OrientationNormalization {
                    source: Box::new(source),
                },
            ));
        }
        self.storage.publish_recoverable().map_err(|failure| {
            let (storage, source) = (*failure).into_parts();
            RefinementError::new(
                Self { storage },
                TdsDraftError::Validation {
                    source: Box::new(source),
                },
            )
        })
    }

    /// Returns unpublished storage to the draft, including any open savepoint.
    pub(crate) const fn from_unpublished_storage(storage: Tds<U, V, D>) -> Self {
        Self {
            storage: UnverifiedTds { storage },
        }
    }
}

impl<U, V, const D: usize> Default for TdsDraft<U, V, D> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod test_support {
    use super::super::TopologyOwnerId;
    use super::*;

    impl<U, V, const D: usize> TdsDraft<U, V, D> {
        /// Detects a leaked savepoint even when a rejected insert changed no slots.
        pub(crate) fn has_active_savepoint(&self) -> bool {
            !self.storage.rollback_journals.is_empty()
        }

        /// Returns the staged storage identity for rollback regression tests.
        pub(crate) fn topology_owner_id(&self) -> TopologyOwnerId {
            self.storage.topology_owner_id()
        }

        /// Returns the staged structural generation for rollback regression tests.
        pub(crate) fn topology_generation(&self) -> u64 {
            self.storage.generation()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tds::TriangulationConstructionState;
    use crate::vertex;
    use std::iter::repeat_n;
    use std::{assert_matches, iter};

    #[test]
    fn empty_draft_publishes_as_the_verified_empty_complex() {
        let draft: TdsDraft<(), (), 2> = TdsDraft::new();
        let tds = draft.finish().unwrap();

        assert_eq!(tds.number_of_vertices(), 0);
        assert_eq!(tds.number_of_simplices(), 0);
        assert_matches!(
            tds.construction_state(),
            TriangulationConstructionState::Constructed
        );
    }

    #[test]
    fn draft_rejects_unbounded_arity_without_mutation() {
        let mut draft: TdsDraft<(), (), 2> = TdsDraft::new();
        let key = draft.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        let keys = repeat_n(key, 4).chain(iter::from_fn(|| panic!("read beyond excess vertex")));
        assert_matches!(
            draft.insert_simplex(keys),
            Err(TdsDraftInsertionError::SimplexCreation {
                source: SimplexValidationError::VertexCountMismatch { actual: 4, .. }
            })
        );
        assert_matches!(
            draft.insert_simplex(repeat_n(key, usize::MAX)),
            Err(TdsDraftInsertionError::SimplexCreation {
                source: SimplexValidationError::VertexCountMismatch {
                    actual: usize::MAX,
                    expected: 3,
                    dimension: 2,
                }
            })
        );
        assert_eq!(draft.number_of_vertices(), 1);
        assert_eq!(draft.number_of_simplices(), 0);
    }

    #[test]
    fn partial_bootstrap_draft_cannot_publish() {
        let mut draft: TdsDraft<(), (), 2> = TdsDraft::new();
        draft.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();

        let error = draft.finish().unwrap_err();
        assert_matches!(
            error,
            TdsDraftError::Validation {
                source
            } if matches!(
                *source,
                TdsError::IncompleteConstruction {
                    dimension: 2,
                    vertex_count: 1,
                    simplex_count: 0,
                }
            )
        );
    }

    #[test]
    fn duplicate_simplex_rejection_preserves_the_staged_payload_and_topology() {
        let mut draft: TdsDraft<(), usize, 2> = TdsDraft::default();
        assert_eq!(draft.number_of_vertices(), 0);
        assert_eq!(draft.number_of_simplices(), 0);
        assert_eq!(draft.dim(), -1);

        let v0 = draft.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        let v1 = draft.insert_vertex(vertex![1.0, 0.0].unwrap()).unwrap();
        let v2 = draft.insert_vertex(vertex![0.0, 1.0].unwrap()).unwrap();
        let simplex_key = draft
            .insert_simplex_with_data([v0, v1, v2], Some(7))
            .unwrap();

        assert_eq!(draft.number_of_vertices(), 3);
        assert_eq!(draft.number_of_simplices(), 1);
        assert_eq!(draft.dim(), 2);
        assert_matches!(
            draft.insert_simplex([v0, v1, v2]),
            Err(TdsDraftInsertionError::SimplexInsertion { source })
                if matches!(
                    source.as_ref(),
                    TdsConstructionError::ValidationError {
                        source: TdsError::DuplicateSimplices { .. }
                    }
                )
        );

        let tds = draft.finish().unwrap();
        assert_eq!(tds.number_of_simplices(), 1);
        assert_eq!(tds.simplex(simplex_key).unwrap().data(), Some(&7));
        assert!(tds.validate().is_ok());
    }

    #[test]
    fn explicit_connectivity_publishes_without_a_geometry_specific_algorithm() {
        let mut draft: TdsDraft<(), (), 2> = TdsDraft::new();
        let v0 = draft.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
        let v1 = draft.insert_vertex(vertex![1.0, 0.0].unwrap()).unwrap();
        let v2 = draft.insert_vertex(vertex![0.0, 1.0].unwrap()).unwrap();
        draft.insert_simplex([v0, v1, v2]).unwrap();

        let tds = draft.finish().unwrap();
        assert_eq!(tds.number_of_vertices(), 3);
        assert_eq!(tds.number_of_simplices(), 1);
        assert!(tds.validate().is_ok());
    }
}
