//! Unified Pachner move workflow API.
//!
//! This module is the local editing layer above the explicit bistellar flip
//! primitives in [`crate::flips`]. It lets callers choose a local
//! [`PachnerMove`] request first, parse it into a provenanced
//! [`PachnerProposal`], and then
//! attempt the proposal through a fluent terminal method while preserving the
//! primitive flip APIs for deterministic editing workflows. Move requests that
//! contain topology handles are raw detached input: use borrowed topology views
//! for immediate observation, and collapse them to
//! [`PachnerMove`] only when a queued or randomized
//! workflow needs a storable request.
//!
//! A star is the **closed star** `st(A, K) = A ⋆ lk(A, K)`, including faces,
//! following [Lickorish, §2](https://arxiv.org/html/math/9911256v1).
//! Move support lists count only maximal D-simplices. An admissible bistellar
//! move replaces `A ⋆ ∂B` with `∂A ⋆ B`; the attaching faces remain in the
//! complex. Forward k=1 is stellar subdivision of a D-simplex at a point in
//! its relative interior (§3), and inverse k=1 is the corresponding weld.
//! See the [terminology and triangle example](https://github.com/acgetchell/delaunay/blob/main/docs/topology.md#simplicial-terminology-and-notation).

#![forbid(unsafe_code)]

use crate::TopologyGuarantee;
use crate::collections::{MAX_PRACTICAL_DIMENSION_SIZE, SimplexKeyBuffer, SmallBuffer};
use crate::core::vertex::Vertex;
use crate::flips::{
    BistellarFlipKind, BistellarFlips, FlipDirection, FlipError, FlipFeasibility, FlipInfo,
    RidgeHandle, TriangleHandle,
};
use crate::tds::{EdgeKey, FacetHandle, SimplexKey, TopologyOwner, TopologyOwnerId, VertexKey};
use crate::topology::traits::GlobalTopology;

/// Raw Pachner move request for explicit triangulation editing.
///
/// The enum stores the vertex payload or detached topology handle needed by
/// the corresponding low-level flip primitive. Forward k=1 moves need an owned
/// [`Vertex`] because they create new geometry; the other moves refer to local
/// topology through runtime handles. A `PachnerMove` is not proof that the
/// referenced topology is still live or that it came from a particular
/// triangulation. Parse it through [`PachnerMoves::propose_pachner`] before
/// attempting a unified Pachner move.
///
/// Equality compares the move kind and its fields. For an insertion, the
/// simplex key and vertex coordinates determine equality, following [`Vertex`].
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
/// };
/// use delaunay::prelude::pachner::{
///     FlipDirection, PachnerMove, PachnerMoves, vertex,
/// };
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
/// ];
/// let mut dt = DelaunayTriangulationBuilder::new(&vertices)
///     .topology_guarantee(TopologyGuarantee::PLManifold)
///     .build_triangulation()?;
/// # assert_eq!(dt.number_of_simplices(), 1);
/// let Some((simplex_key, _)) = dt.simplices().next() else {
///     return Ok(());
/// };
///
/// let result = dt
///     .propose_pachner(PachnerMove::K1Insert {
///         simplex_key,
///         vertex: vertex![0.2, 0.2, 0.2]?,
///     })?
///     .attempt_on(&mut dt)?;
/// assert_eq!((result.kind.k(), result.kind.d()), (1, 3));
/// assert_eq!(result.direction, FlipDirection::Forward);
/// assert_eq!(result.inserted_face_vertices.len(), 1);
/// assert_eq!(result.new_simplices.len(), 4);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug)]
#[must_use]
#[non_exhaustive]
pub enum PachnerMove<U, const D: usize> {
    /// Split one simplex by inserting a new vertex into it.
    K1Insert {
        /// Simplex to split.
        simplex_key: SimplexKey,
        /// Vertex inserted into the simplex.
        vertex: Vertex<U, D>,
    },
    /// Remove a vertex whose closed star is the stellar subdivision of a D-simplex.
    K1Remove {
        /// Vertex to remove.
        vertex_key: VertexKey,
    },
    /// Apply a forward k=2 move across an interior facet.
    K2 {
        /// Interior facet whose two incident simplices form the move support.
        facet: FacetHandle,
    },
    /// Apply the inverse k=2 move from an edge star.
    K2Inverse {
        /// Edge whose star is collapsed by the inverse move.
        edge: EdgeKey<D>,
    },
    /// Apply a forward k=3 move around a ridge.
    K3 {
        /// Ridge whose three incident D-simplices form the move support.
        ridge: RidgeHandle,
    },
    /// Apply the inverse k=3 move from a triangle star.
    ///
    /// Requires `D >= 4`. In 3D, reverse a 3→2 move with [`Self::K2`] on
    /// the triangular facet shared by the two resulting tetrahedra.
    K3Inverse {
        /// Triangle whose star is collapsed by the inverse move.
        triangle: TriangleHandle,
    },
}

// Deriving equality would require the payload to implement it, even though
// Vertex compares coordinates independently of its payload.
impl<U, const D: usize> PartialEq for PachnerMove<U, D> {
    fn eq(&self, other: &Self) -> bool {
        match self {
            Self::K1Insert {
                simplex_key,
                vertex,
            } => matches!(
                other,
                Self::K1Insert { simplex_key: key, vertex: rhs }
                    if simplex_key == key && vertex == rhs
            ),
            Self::K1Remove { vertex_key } => {
                matches!(other, Self::K1Remove { vertex_key: key } if vertex_key == key)
            }
            Self::K2 { facet } => matches!(other, Self::K2 { facet: rhs } if facet == rhs),
            Self::K2Inverse { edge } => {
                matches!(other, Self::K2Inverse { edge: rhs } if edge == rhs)
            }
            Self::K3 { ridge } => matches!(other, Self::K3 { ridge: rhs } if ridge == rhs),
            Self::K3Inverse { triangle } => {
                matches!(other, Self::K3Inverse { triangle: rhs } if triangle == rhs)
            }
        }
    }
}

impl<U, const D: usize> Eq for PachnerMove<U, D> {}

/// Provenanced Pachner move proposal parsed from a raw [`PachnerMove`].
///
/// A proposal carries the topology owner identity and structural generation of
/// the triangulation that parsed it. This lets mutation and dry-run APIs reject
/// proposals from another owner or an older topology version before
/// interpreting runtime-local keys. It also carries the immutable feasibility
/// report proven when the raw request was parsed. The raw request is still
/// revalidated at commit time, so owner/generation checks complement rather
/// than replace mutating local topology validation.
/// Equality includes the request, owner, generation, topology context and
/// feasibility report. Vertex payloads need no equality implementation.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
/// };
/// use delaunay::prelude::pachner::{PachnerMove, PachnerMoves, TopologyOwner, vertex};
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
/// let dt = DelaunayTriangulationBuilder::new(&vertices)
///     .topology_guarantee(TopologyGuarantee::PLManifold)
///     .build_triangulation()?;
/// # assert_eq!(dt.number_of_simplices(), 1);
/// let Some((simplex_key, _)) = dt.simplices().next() else {
///     return Ok(());
/// };
///
/// let proposal = dt.propose_pachner(PachnerMove::K1Insert {
///     simplex_key,
///     vertex: vertex![0.25, 0.25]?,
/// })?;
/// assert_eq!(proposal.topology_generation(), dt.topology_generation());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
#[must_use]
pub struct PachnerProposal<U, const D: usize> {
    owner_id: TopologyOwnerId,
    topology_generation: u64,
    topology_context: Option<(TopologyGuarantee, GlobalTopology<D>)>,
    pachner_move: PachnerMove<U, D>,
    feasibility: PachnerMoveFeasibility<D>,
}

impl<U, const D: usize> PartialEq for PachnerProposal<U, D> {
    fn eq(&self, other: &Self) -> bool {
        self.owner_id == other.owner_id
            && self.topology_generation == other.topology_generation
            && self.topology_context == other.topology_context
            && self.pachner_move == other.pachner_move
            && self.feasibility == other.feasibility
    }
}

impl<U, const D: usize> Eq for PachnerProposal<U, D> {}

impl<U, const D: usize> PachnerProposal<U, D> {
    /// Builds a proposal after the owning triangulation has validated the raw request.
    const fn from_validated(
        owner_id: TopologyOwnerId,
        topology_generation: u64,
        topology_context: Option<(TopologyGuarantee, GlobalTopology<D>)>,
        pachner_move: PachnerMove<U, D>,
        feasibility: PachnerMoveFeasibility<D>,
    ) -> Self {
        Self {
            owner_id,
            topology_generation,
            topology_context,
            pachner_move,
            feasibility,
        }
    }

    /// Returns the topology owner identity that parsed this proposal.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
    /// };
    /// use delaunay::prelude::pachner::{PachnerMove, PachnerMoves, TopologyOwner, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build_triangulation()?;
    /// # assert_eq!(dt.number_of_simplices(), 1);
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let proposal = dt.propose_pachner(PachnerMove::K1Insert {
    ///     simplex_key,
    ///     vertex: vertex![0.25, 0.25]?,
    /// })?;
    ///
    /// assert_eq!(proposal.owner_id(), &dt.topology_owner_id());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn owner_id(&self) -> &TopologyOwnerId {
        &self.owner_id
    }

    /// Returns the structural topology generation observed when this proposal was parsed.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
    /// };
    /// use delaunay::prelude::pachner::{PachnerMove, PachnerMoves, TopologyOwner, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build_triangulation()?;
    /// # assert_eq!(dt.number_of_simplices(), 1);
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let proposal = dt.propose_pachner(PachnerMove::K1Insert {
    ///     simplex_key,
    ///     vertex: vertex![0.25, 0.25]?,
    /// })?;
    ///
    /// assert_eq!(proposal.topology_generation(), dt.topology_generation());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn topology_generation(&self) -> u64 {
        self.topology_generation
    }

    /// Returns the raw request stored in this proposal without discarding
    /// provenance.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
    /// };
    /// use delaunay::prelude::pachner::{PachnerMove, PachnerMoves, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build_triangulation()?;
    /// # assert_eq!(dt.number_of_simplices(), 1);
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let proposal = dt.propose_pachner(PachnerMove::K1Insert {
    ///     simplex_key,
    ///     vertex: vertex![0.25, 0.25]?,
    /// })?;
    ///
    /// let PachnerMove::K1Insert {
    ///     simplex_key: stored_key,
    ///     ..
    /// } = proposal.request()
    /// else {
    ///     unreachable!("proposal should store the original request");
    /// };
    /// assert_eq!(*stored_key, simplex_key);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn request(&self) -> &PachnerMove<U, D> {
        &self.pachner_move
    }

    /// Consumes this proposal and returns its raw request.
    ///
    /// This discards the owner and generation proof. Parse the returned request
    /// again with [`PachnerMoves::propose_pachner`] before attempting it.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
    /// };
    /// use delaunay::prelude::pachner::{PachnerMove, PachnerMoves, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build_triangulation()?;
    /// # assert_eq!(dt.number_of_simplices(), 1);
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let proposal = dt.propose_pachner(PachnerMove::K1Insert {
    ///     simplex_key,
    ///     vertex: vertex![0.25, 0.25]?,
    /// })?;
    ///
    /// let request = proposal.into_request();
    /// let PachnerMove::K1Insert {
    ///     simplex_key: stored_key,
    ///     ..
    /// } = request
    /// else {
    ///     unreachable!("proposal should store the original request");
    /// };
    /// assert_eq!(stored_key, simplex_key);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn into_request(self) -> PachnerMove<U, D> {
        self.pachner_move
    }

    /// Validates this provenanced proposal against a topology owner without mutating it.
    ///
    /// This checks owner identity, generation, and topology context before returning the
    /// deterministic pre-mutation flip conditions proven when the proposal was
    /// parsed. The returned feasibility report is borrowed from the proposal;
    /// clone it explicitly when a detached before/after comparison must outlive
    /// proposal consumption.
    ///
    /// # Errors
    ///
    /// Returns [`FlipError::WrongTopologyOwner`] when this proposal was parsed
    /// by another topology owner, or [`FlipError::StaleTopologyProposal`] when
    /// it was parsed before the current structural generation. A change in
    /// guarantee or global topology can also invalidate a proposal without
    /// mutating storage ([`FlipError::StaleTopologyContext`]). Raw-request
    /// validation failures are returned by [`PachnerMoves::propose_pachner`],
    /// before a proposal exists.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
    /// };
    /// use delaunay::prelude::pachner::{
    ///     FlipDirection, PachnerMove, PachnerMoves, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build_triangulation()?;
    /// # assert_eq!(dt.number_of_simplices(), 1);
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let proposal = dt.propose_pachner(PachnerMove::K1Insert {
    ///     simplex_key,
    ///     vertex: vertex![0.25, 0.25]?,
    /// })?;
    /// let feasibility = proposal.can_attempt_on(&dt)?;
    /// assert_eq!((feasibility.kind.k(), feasibility.kind.d()), (1, 2));
    /// assert_eq!(feasibility.direction, FlipDirection::Forward);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn can_attempt_on<T>(&self, moves: &T) -> Result<&PachnerMoveFeasibility<D>, FlipError>
    where
        T: BistellarFlips<D, VertexData = U> + TopologyOwner + ?Sized,
    {
        can_attempt_proposal(moves, self)
    }

    /// Attempts this provenanced proposal on a topology owner.
    ///
    /// Proposal provenance is checked before any runtime-local key is
    /// interpreted, so wrong-owner and stale-generation errors return before
    /// mutation.
    ///
    /// # Errors
    ///
    /// Returns [`FlipError::WrongTopologyOwner`] when this proposal was parsed
    /// by another topology owner, [`FlipError::StaleTopologyProposal`] when it
    /// was parsed before the current structural generation,
    /// [`FlipError::StaleTopologyContext`] for changed topology assumptions, or another
    /// [`FlipError`] from the selected flip primitive when the local
    /// configuration cannot be mutated. On error, the selected primitive
    /// preserves its usual failure-atomic mutation contract.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
    /// };
    /// use delaunay::prelude::pachner::{
    ///     FlipDirection, PachnerMove, PachnerMoves, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build_triangulation()?;
    /// # assert_eq!(dt.number_of_simplices(), 1);
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let result = dt
    ///     .propose_pachner(PachnerMove::K1Insert {
    ///         simplex_key,
    ///         vertex: vertex![0.25, 0.25]?,
    ///     })?
    ///     .attempt_on(&mut dt)?;
    /// assert_eq!((result.kind.k(), result.kind.d()), (1, 2));
    /// assert_eq!(result.direction, FlipDirection::Forward);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn attempt_on<T>(self, moves: &mut T) -> Result<PachnerMoveResult<D>, FlipError>
    where
        T: BistellarFlips<D, VertexData = U> + TopologyOwner + ?Sized,
    {
        attempt_proposal(moves, self)
    }
}

/// Result returned by [`PachnerProposal::attempt_on`].
///
/// The fields mirror [`FlipInfo`] so callers can inspect the exact topology
/// change without allocating conversion vectors. Use [`From`] to convert
/// between the unified result and the lower-level flip result when sharing code
/// with existing flip workflows.
/// The result owns detached keys because the move has already ended the mutable
/// borrow and may have deleted some referenced simplices. Revalidate any key
/// against the current triangulation before using it for later topology lookup,
/// especially after another mutation.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
/// };
/// use delaunay::prelude::pachner::{
///     FlipDirection, PachnerMove, PachnerMoves, vertex,
/// };
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
/// ];
/// let mut dt = DelaunayTriangulationBuilder::new(&vertices)
///     .topology_guarantee(TopologyGuarantee::PLManifold)
///     .build_triangulation()?;
/// # assert_eq!(dt.number_of_simplices(), 1);
/// let Some((simplex_key, _)) = dt.simplices().next() else {
///     return Ok(());
/// };
///
/// let result = dt
///     .propose_pachner(PachnerMove::K1Insert {
///         simplex_key,
///         vertex: vertex![0.2, 0.2, 0.2]?,
///     })?
///     .attempt_on(&mut dt)?;
/// assert_eq!((result.kind.k(), result.kind.d()), (1, 3));
/// assert_eq!(result.direction, FlipDirection::Forward);
/// assert_eq!(result.inserted_face_vertices.len(), 1);
/// assert_eq!(result.new_simplices.len(), 4);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
#[non_exhaustive]
pub struct PachnerMoveResult<const D: usize> {
    /// Flip kind (k, d).
    pub kind: BistellarFlipKind,
    /// Flip direction.
    pub direction: FlipDirection,
    /// Simplex keys removed by the move.
    ///
    /// These keys are historical after a successful move and are intended for
    /// diagnostics, accounting, or inverse-candidate construction, not live
    /// simplex lookup.
    pub removed_simplices: SimplexKeyBuffer,
    /// Newly created simplex keys that are live immediately after a successful move.
    ///
    /// Later triangulation mutations may stale these runtime-local keys.
    pub new_simplices: SimplexKeyBuffer,
    /// Vertices of the removed face shared by removed simplices.
    ///
    /// These are detached vertex keys describing the post-move report, not
    /// borrowed access to live vertex storage.
    pub removed_face_vertices: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>,
    /// Vertices of the inserted complementary face.
    ///
    /// These are detached vertex keys describing the post-move report, not
    /// borrowed access to live vertex storage.
    pub inserted_face_vertices: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>,
}

impl<const D: usize> From<FlipInfo<D>> for PachnerMoveResult<D> {
    fn from(info: FlipInfo<D>) -> Self {
        Self {
            kind: info.kind,
            direction: info.direction,
            removed_simplices: info.removed_simplices,
            new_simplices: info.new_simplices,
            removed_face_vertices: info.removed_face_vertices,
            inserted_face_vertices: info.inserted_face_vertices,
        }
    }
}

impl<const D: usize> From<PachnerMoveResult<D>> for FlipInfo<D> {
    fn from(result: PachnerMoveResult<D>) -> Self {
        Self {
            kind: result.kind,
            direction: result.direction,
            removed_simplices: result.removed_simplices,
            new_simplices: result.new_simplices,
            removed_face_vertices: result.removed_face_vertices,
            inserted_face_vertices: result.inserted_face_vertices,
        }
    }
}

/// Result returned by [`PachnerProposal::can_attempt_on`].
///
/// This report describes the local move that passed immutable feasibility
/// validation. It intentionally omits post-mutation simplex keys because those
/// keys are allocated only by [`PachnerProposal::attempt_on`]. For forward
/// k=1 insertion, [`inserted_face_vertices`](Self::inserted_face_vertices) is
/// `None` because the inserted vertex key is likewise allocated by the
/// mutating operation.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
/// };
/// use delaunay::prelude::pachner::{
///     FlipDirection, PachnerMove, PachnerMoves, vertex,
/// };
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
/// let dt = DelaunayTriangulationBuilder::new(&vertices)
///     .topology_guarantee(TopologyGuarantee::PLManifold)
///     .build_triangulation()?;
/// # assert_eq!(dt.number_of_simplices(), 1);
/// let Some((simplex_key, _)) = dt.simplices().next() else {
///     return Ok(());
/// };
///
/// let proposal = dt.propose_pachner(PachnerMove::K1Insert {
///     simplex_key,
///     vertex: vertex![0.25, 0.25]?,
/// })?;
/// let feasibility = proposal.can_attempt_on(&dt)?;
/// assert_eq!((feasibility.kind.k(), feasibility.kind.d()), (1, 2));
/// assert_eq!(feasibility.direction, FlipDirection::Forward);
/// assert!(feasibility.inserted_face_vertices.is_none());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
#[non_exhaustive]
pub struct PachnerMoveFeasibility<const D: usize> {
    /// Flip kind (k, d).
    pub kind: BistellarFlipKind,
    /// Flip direction.
    pub direction: FlipDirection,
    /// Simplex keys the corresponding mutating move would remove.
    pub removed_simplices: SimplexKeyBuffer,
    /// Vertices of the removed face shared by removed simplices.
    pub removed_face_vertices: SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>,
    /// Vertices of the inserted complementary face when all are already live.
    ///
    /// This is `None` for forward k=1 insertion because the inserted vertex key
    /// is allocated only by the mutating operation.
    pub inserted_face_vertices: Option<SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>>,
}

impl<const D: usize> From<FlipFeasibility<D>> for PachnerMoveFeasibility<D> {
    fn from(feasibility: FlipFeasibility<D>) -> Self {
        Self {
            kind: feasibility.kind,
            direction: feasibility.direction,
            removed_simplices: feasibility.removed_simplices,
            removed_face_vertices: feasibility.removed_face_vertices,
            inserted_face_vertices: feasibility.inserted_face_vertices,
        }
    }
}

/// Unified Pachner move proposal parser for local editing workflows.
///
/// This extension trait is implemented for every type that implements
/// [`BistellarFlips`] and [`TopologyOwner`]. It parses raw detached
/// [`PachnerMove`] requests into provenanced [`PachnerProposal`] values. The
/// proposal exposes the fluent dry-run and mutation terminal methods, so
/// mutation still consumes a proof-bearing value and rejects cross-owner or
/// stale proposals before runtime-local keys are interpreted.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::pachner::{PachnerMove, PachnerMoves};
/// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
///
/// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
/// let tri = DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?;
/// for (simplex_key, _) in tri.simplices() {
///     let proposal = tri.propose_pachner(PachnerMove::K1Insert {
///         simplex_key,
///         vertex: vertex![0.25, 0.25]?,
///     })?;
///     assert_eq!(proposal.topology_generation(), tri.topology_generation());
/// }
/// # Ok::<(), DelaunayError>(())
/// ```
pub trait PachnerMoves<const D: usize>: BistellarFlips<D> + TopologyOwner {
    /// Parse a raw Pachner move request into a provenanced proposal.
    ///
    /// Raw handles select the current owner's slots. Reordering a simplex can
    /// change the face selected by a facet or ridge handle. Create the proposal
    /// before queuing a move so the owner and generation checks protect it
    /// across subsequent edits.
    ///
    /// # Errors
    ///
    /// Returns [`FlipError`] if a handle fails to resolve, the move is
    /// inadmissible or geometrically degenerate, or a deterministic local
    /// topology check fails. No proposal is issued on error.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
    /// };
    /// use delaunay::prelude::pachner::{PachnerMove, PachnerMoves, TopologyOwner, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build_triangulation()?;
    /// # assert_eq!(dt.number_of_simplices(), 1);
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let proposal = dt.propose_pachner(PachnerMove::K1Insert {
    ///     simplex_key,
    ///     vertex: vertex![0.25, 0.25]?,
    /// })?;
    /// assert_eq!(proposal.topology_generation(), dt.topology_generation());
    /// # Ok(())
    /// # }
    /// ```
    fn propose_pachner(
        &self,
        pachner_move: PachnerMove<Self::VertexData, D>,
    ) -> Result<PachnerProposal<Self::VertexData, D>, FlipError>;
}

/// Validates raw Pachner request topology before it is stamped as a proposal.
///
/// This keeps proposal parsing and mutation dispatch on the same primitive flip
/// predicates so public Pachner APIs agree on accepted and rejected local
/// configurations.
fn validate_request<const D: usize, T>(
    moves: &T,
    pachner_move: &PachnerMove<T::VertexData, D>,
) -> Result<FlipFeasibility<D>, FlipError>
where
    T: BistellarFlips<D> + ?Sized,
{
    match pachner_move {
        PachnerMove::K1Insert {
            simplex_key,
            vertex,
        } => moves.can_flip_k1_insert(*simplex_key, vertex),
        PachnerMove::K1Remove { vertex_key } => moves.can_flip_k1_remove(*vertex_key),
        PachnerMove::K2 { facet } => moves.can_flip_k2(*facet),
        PachnerMove::K2Inverse { edge } => moves.can_flip_k2_inverse_from_edge(*edge),
        PachnerMove::K3 { ridge } => moves.can_flip_k3(*ridge),
        PachnerMove::K3Inverse { triangle } => moves.can_flip_k3_inverse_from_triangle(*triangle),
    }
}

/// Rejects proposals whose owner or generation no longer matches the target.
///
/// This protects public Pachner APIs from interpreting runtime-local keys after
/// they cross topology owners or outlive a structural mutation.
fn validate_proposal_provenance<const D: usize, T, U>(
    owner: &T,
    proposal: &PachnerProposal<U, D>,
) -> Result<(), FlipError>
where
    T: TopologyOwner + BistellarFlips<D> + ?Sized,
{
    let expected = owner.topology_owner_id();
    if proposal.owner_id() != &expected {
        return Err(FlipError::WrongTopologyOwner {
            expected,
            found: proposal.owner_id().clone(),
        });
    }

    let current_generation = owner.topology_generation();
    if proposal.topology_generation() != current_generation {
        return Err(FlipError::StaleTopologyProposal {
            proposal_generation: proposal.topology_generation(),
            current_generation,
        });
    }

    // Strict TDS promotion can preserve storage identity and generation
    // while changing both the admissible moves and the periodic chart.
    if proposal.topology_context != owner.flip_topology_context() {
        return Err(FlipError::StaleTopologyContext);
    }

    Ok(())
}

/// Attempts a provenanced proposal after checking it still belongs to `moves`.
fn attempt_proposal<const D: usize, T>(
    moves: &mut T,
    proposal: PachnerProposal<T::VertexData, D>,
) -> Result<PachnerMoveResult<D>, FlipError>
where
    T: BistellarFlips<D> + TopologyOwner + ?Sized,
{
    validate_proposal_provenance(moves, &proposal)?;
    let info = match proposal.into_request() {
        PachnerMove::K1Insert {
            simplex_key,
            vertex,
        } => moves.flip_k1_insert(simplex_key, vertex)?,
        PachnerMove::K1Remove { vertex_key } => moves.flip_k1_remove(vertex_key)?,
        PachnerMove::K2 { facet } => moves.flip_k2(facet)?,
        PachnerMove::K2Inverse { edge } => moves.flip_k2_inverse_from_edge(edge)?,
        PachnerMove::K3 { ridge } => moves.flip_k3(ridge)?,
        PachnerMove::K3Inverse { triangle } => moves.flip_k3_inverse_from_triangle(triangle)?,
    };
    Ok(info.into())
}

/// Returns the stored feasibility proof after checking it still belongs to `moves`.
fn can_attempt_proposal<'proposal, const D: usize, T>(
    moves: &T,
    proposal: &'proposal PachnerProposal<T::VertexData, D>,
) -> Result<&'proposal PachnerMoveFeasibility<D>, FlipError>
where
    T: BistellarFlips<D> + TopologyOwner + ?Sized,
{
    validate_proposal_provenance(moves, proposal)?;
    Ok(&proposal.feasibility)
}

impl<const D: usize, T> PachnerMoves<D> for T
where
    T: BistellarFlips<D> + TopologyOwner + ?Sized,
{
    #[inline]
    fn propose_pachner(
        &self,
        pachner_move: PachnerMove<Self::VertexData, D>,
    ) -> Result<PachnerProposal<Self::VertexData, D>, FlipError> {
        let feasibility = validate_request(self, &pachner_move)?.into();
        Ok(PachnerProposal::from_validated(
            self.topology_owner_id(),
            self.topology_generation(),
            self.flip_topology_context(),
            pachner_move,
            feasibility,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::simplex::Simplex;
    use crate::prelude::validation::ValidationPolicy;
    use crate::tds::Tds;
    use crate::topology::traits::topological_space::ToroidalConstructionMode;
    use crate::triangulation::Triangulation;
    use crate::{
        DelaunayTriangulationBuilder, TriangulationBuilder,
        geometry::kernel::{AdaptiveKernel, RobustKernel},
        vertex,
    };

    use slotmap::KeyData;

    use std::array::from_fn;
    use std::assert_matches;

    type Tri2 = Triangulation<AdaptiveKernel<f64>, (), (), 2>;
    type RobustTri2 = Triangulation<RobustKernel<f64>, (), (), 2>;
    type Tri3 = Triangulation<AdaptiveKernel<f64>, (), (), 3>;
    type Tri4 = Triangulation<AdaptiveKernel<f64>, (), (), 4>;

    #[derive(Debug)]
    enum Payload {
        First,
        Second,
    }

    fn require_eq<T: Eq>() {}

    fn check_move_equality<const D: usize>() {
        require_eq::<PachnerMove<Payload, D>>();
        require_eq::<PachnerProposal<Payload, D>>();
        let insert = |key, coordinate, data| PachnerMove::K1Insert {
            simplex_key: SimplexKey::from(KeyData::from_ffi(key)),
            vertex: vertex![[coordinate; D]; data = data].expect("valid test vertex"),
        };
        let request = insert(11, 0.25, Payload::First);
        assert_eq!(request, insert(11, 0.25, Payload::Second));
        assert_ne!(request, insert(12, 0.25, Payload::First));
        assert_ne!(request, insert(11, 0.5, Payload::First));
        assert_ne!(
            request,
            PachnerMove::K1Remove {
                vertex_key: VertexKey::from(KeyData::from_ffi(11)),
            }
        );
    }

    fn triangle_dt() -> Tri2 {
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex![0.0, 0.0].expect("test vertex should be valid"),
            vertex![1.0, 0.0].expect("test vertex should be valid"),
            vertex![0.0, 1.0].expect("test vertex should be valid"),
        ];
        DelaunayTriangulationBuilder::new(&vertices)
            .topology_guarantee(TopologyGuarantee::PLManifold)
            .build()
            .expect("minimal 2D simplex should build")
            .into_triangulation()
    }

    fn first_simplex_key(dt: &Tri2) -> SimplexKey {
        dt.simplices()
            .next()
            .map(|(simplex_key, _)| simplex_key)
            .expect("minimal triangulation should contain a simplex")
    }

    /// Builds the smallest 3D complex supporting a k=2 forward/inverse roundtrip.
    fn k2_roundtrip_dt() -> Tri3 {
        let vertices = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
        .map(|coords| vertex!(coords).expect("k=2 fixture vertex should be valid"));
        let simplices = vec![vec![0, 1, 2, 3], vec![0, 1, 2, 4]];

        DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, &simplices)
            .expect("k=2 fixture connectivity should parse")
            .build_triangulation()
            .expect("k=2 roundtrip fixture should build")
    }

    /// Builds the smallest 4D complex supporting a k=3 forward/inverse roundtrip.
    fn k3_roundtrip_dt() -> Tri4 {
        let vertices = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, -1.0],
        ]
        .map(|coords| vertex!(coords).expect("k=3 fixture vertex should be valid"));

        DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .expect("k=3 roundtrip fixture should build from proven construction")
            .into_triangulation()
    }

    /// Finds a facet whose Levels 1–4 k=2 move succeeds on a cloned fixture.
    fn flippable_k2_facet(dt: &Tri3) -> FacetHandle {
        for facet in dt.facets() {
            let facet = facet.expect("k=2 fixture facets should reborrow").handle();
            let mut trial = dt.clone();
            let Ok(proposal) = trial.propose_pachner(PachnerMove::K2 { facet }) else {
                continue;
            };
            if proposal.attempt_on(&mut trial).is_ok() {
                return facet;
            }
        }
        panic!("k=2 fixture should contain a Levels 1–4-preserving move")
    }

    /// Finds a ridge whose Levels 1–4 k=3 move succeeds on a cloned fixture.
    fn flippable_k3_ridge(dt: &Tri4) -> RidgeHandle {
        for ridge in dt.ridge_handles() {
            let ridge = ridge.expect("k=3 fixture ridges should reborrow");
            let mut trial = dt.clone();
            let Ok(proposal) = trial.propose_pachner(PachnerMove::K3 { ridge }) else {
                continue;
            };
            if proposal.attempt_on(&mut trial).is_ok() {
                return ridge;
            }
        }
        panic!("k=3 fixture should contain a Levels 1–4-preserving move")
    }

    /// Resolves the live edge reported as a k=2 move's inserted face.
    fn inserted_edge<const D: usize>(
        dt: &Triangulation<AdaptiveKernel<f64>, (), (), D>,
        inserted_face_vertices: &[VertexKey],
    ) -> EdgeKey<D> {
        let [a, b] = inserted_face_vertices else {
            panic!("k=2 move should report an inserted edge")
        };
        dt.edges()
            .find(|edge| {
                let (first, second) = edge.endpoints();
                (first == *a && second == *b) || (first == *b && second == *a)
            })
            .expect("reported k=2 inserted edge should be live")
    }

    fn flip_t2_diagonal(shift: i8) -> (RobustTri2, [VertexKey; 12]) {
        // The diagonal 4--1 flips to 0--5. In triangle [0, 4, 5] the
        // determinant is 2^-52, but rounding the image at x + 32 loses it.
        let mut tds = Tds::<(), (), 2>::empty();
        let keys: [_; 12] = from_fn(|index| {
            let point = match index {
                4 => [0.25 + 2.0_f64.powi(-50), 0.125],
                1 => [0.25, 0.375],
                _ => [
                    [0.0, 0.5, 0.75][index / 4],
                    [0.0, 0.25, 0.625, 0.8125][index % 4],
                ],
            };
            tds.insert_vertex_with_mapping(vertex!(point).unwrap())
                .unwrap()
        });
        for i in 0..3 {
            for j in 0..4 {
                for slots in [
                    [(i, j), (i + 1, j), (i, j + 1)],
                    [(i + 1, j), (i + 1, j + 1), (i, j + 1)],
                ] {
                    let vertices = slots.map(|(x, y)| keys[(x % 3) * 4 + y % 4]);
                    let offsets = slots.map(|(x, y)| [shift + i8::from(x == 3), i8::from(y == 4)]);
                    tds.insert_simplex_with_mapping(
                        Simplex::try_new_periodic(vertices.as_slice(), offsets.as_slice()).unwrap(),
                    )
                    .unwrap();
                }
            }
        }
        tds.assign_neighbors().unwrap();
        tds.assign_incident_simplices().unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let mut tri = TriangulationBuilder::new(tds, RobustKernel::new())
            .global_topology(topology)
            .validation_policy(ValidationPolicy::ExplicitOnly)
            .build()
            .unwrap();
        tri.validate_realization().unwrap();
        let facet = tri
            .simplices()
            .find_map(|(key, simplex)| {
                (simplex.vertices() == [keys[0], keys[4], keys[1]])
                    .then(|| tri.facet_handle(key, 0).unwrap())
            })
            .expect("first grid triangle");
        let result = tri
            .propose_pachner(PachnerMove::K2 { facet })
            .expect("strictly positive replacement in either chart")
            .attempt_on(&mut tri)
            .unwrap();
        assert_eq!(result.direction, FlipDirection::Forward);
        tri.validate_realization().unwrap();
        (tri, keys)
    }

    fn flipped_t2_grid(shift: i8) -> Vec<[usize; 3]> {
        let (tri, keys) = flip_t2_diagonal(shift);
        let mut triangles: Vec<[usize; 3]> = tri
            .simplices()
            .map(|(_, simplex)| {
                let mut face = from_fn(|i| {
                    keys.iter()
                        .position(|&k| k == simplex.vertices()[i])
                        .unwrap()
                });
                face.sort_unstable();
                face
            })
            .collect();
        triangles.sort_unstable();
        triangles
    }

    #[test]
    fn pachner_equality_is_independent_of_vertex_payload_traits() {
        check_move_equality::<2>();
        check_move_equality::<3>();
        check_move_equality::<4>();
        check_move_equality::<5>();
    }

    #[test]
    fn pachner_equality_distinguishes_move_kinds_and_targets() {
        let dt = k3_roundtrip_dt();
        let mut vertices = dt.vertices().map(|(key, _)| key);
        let [a, b, c, d] = from_fn(|_| vertices.next().unwrap());
        let mut facets = dt.facets().map(|facet| facet.unwrap().handle());
        let mut edges = dt.edges();
        let mut ridges = dt.ridge_handles().map(Result::unwrap);
        let mut moves = |key| -> [PachnerMove<Payload, 4>; 5] {
            [
                PachnerMove::K1Remove { vertex_key: key },
                PachnerMove::K2 {
                    facet: facets.next().unwrap(),
                },
                PachnerMove::K2Inverse {
                    edge: edges.next().unwrap(),
                },
                PachnerMove::K3 {
                    ridge: ridges.next().unwrap(),
                },
                PachnerMove::K3Inverse {
                    triangle: TriangleHandle::try_new(a, b, key).unwrap(),
                },
            ]
        };
        let first = moves(c);
        let other = moves(d);
        for (index, request) in first.iter().enumerate() {
            assert_ne!(request, &other[index]);
            for (other_index, candidate) in first.iter().enumerate() {
                assert_eq!(request == candidate, index == other_index);
            }
        }
    }

    #[test]
    fn pachner_proposal_equality_includes_provenance_and_feasibility() {
        let dt = triangle_dt();
        let proposal = dt
            .propose_pachner(PachnerMove::K1Insert {
                simplex_key: first_simplex_key(&dt),
                vertex: vertex![0.25, 0.25].unwrap(),
            })
            .unwrap();
        let mut other = proposal.clone();
        assert_eq!(proposal, other);
        other.owner_id = triangle_dt().topology_owner_id();
        assert_ne!(proposal, other);
        other = proposal.clone();
        other.topology_generation += 1;
        assert_ne!(proposal, other);
        other = proposal.clone();
        other.topology_context = None;
        assert_ne!(proposal, other);
        other = proposal.clone();
        other.pachner_move = PachnerMove::K1Insert {
            simplex_key: first_simplex_key(&dt),
            vertex: vertex![0.125, 0.25].unwrap(),
        };
        assert_ne!(proposal, other);
        other = proposal.clone();
        other.feasibility.direction = FlipDirection::Inverse;
        assert_ne!(proposal, other);
    }

    #[test]
    fn pachner_move_result_roundtrips_through_flip_info() {
        let mut removed_simplices = SimplexKeyBuffer::new();
        removed_simplices.push(SimplexKey::from(KeyData::from_ffi(11)));
        removed_simplices.push(SimplexKey::from(KeyData::from_ffi(12)));

        let mut new_simplices = SimplexKeyBuffer::new();
        new_simplices.push(SimplexKey::from(KeyData::from_ffi(21)));
        new_simplices.push(SimplexKey::from(KeyData::from_ffi(22)));
        new_simplices.push(SimplexKey::from(KeyData::from_ffi(23)));

        let mut removed_face_vertices = SmallBuffer::new();
        removed_face_vertices.push(VertexKey::from(KeyData::from_ffi(31)));
        removed_face_vertices.push(VertexKey::from(KeyData::from_ffi(32)));
        removed_face_vertices.push(VertexKey::from(KeyData::from_ffi(33)));

        let mut inserted_face_vertices = SmallBuffer::new();
        inserted_face_vertices.push(VertexKey::from(KeyData::from_ffi(41)));
        inserted_face_vertices.push(VertexKey::from(KeyData::from_ffi(42)));

        let result = PachnerMoveResult::<3> {
            kind: BistellarFlipKind::try_k2(3).unwrap(),
            direction: FlipDirection::Forward,
            removed_simplices,
            new_simplices,
            removed_face_vertices,
            inserted_face_vertices,
        };

        let info: FlipInfo<3> = result.clone().into();

        assert_eq!(info.kind, result.kind);
        assert_eq!(info.direction, result.direction);
        assert_eq!(info.removed_simplices, result.removed_simplices);
        assert_eq!(info.new_simplices, result.new_simplices);
        assert_eq!(info.removed_face_vertices, result.removed_face_vertices);
        assert_eq!(info.inserted_face_vertices, result.inserted_face_vertices);
        assert_eq!(PachnerMoveResult::from(info), result);
    }

    #[test]
    fn attempt_on_commits_levels_1_through_4_k1_insert() {
        let mut dt = triangle_dt();
        let simplex_key = first_simplex_key(&dt);
        let previous_generation = dt.topology_generation();
        let result = dt
            .propose_pachner(PachnerMove::K1Insert {
                simplex_key,
                vertex: vertex![0.25, 0.25].expect("inserted vertex should be valid"),
            })
            .expect("k=1 insert proposal should be valid")
            .attempt_on(&mut dt)
            .expect("Levels 1-4 k=1 insert should commit");

        assert_eq!(result.kind, BistellarFlipKind::try_k1(2).unwrap());
        assert_eq!(result.direction, FlipDirection::Forward);
        assert_eq!(result.inserted_face_vertices.len(), 1);
        assert_eq!(dt.number_of_vertices(), 4);
        assert!(dt.topology_generation() > previous_generation);
        dt.validate()
            .expect("Pachner move should preserve Levels 1-3");
        dt.validate_realization()
            .expect("Pachner move should preserve Level 4");
    }

    #[test]
    fn pachner_k1_remove_preserves_levels_1_through_4() {
        let interior_vertex = vertex![0.25, 0.25].expect("interior vertex should be valid");
        let interior_uuid = interior_vertex.uuid();
        let vertices = vec![
            vertex![0.0, 0.0].expect("test vertex should be valid"),
            vertex![1.0, 0.0].expect("test vertex should be valid"),
            vertex![0.0, 1.0].expect("test vertex should be valid"),
            interior_vertex,
        ];
        let mut dt: Tri2 = DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .expect("subdivided triangle should build")
            .into_triangulation();
        let interior_key = dt
            .vertices()
            .find_map(|(vertex_key, vertex)| (vertex.uuid() == interior_uuid).then_some(vertex_key))
            .expect("interior vertex should be present");
        let result = dt
            .propose_pachner(PachnerMove::K1Remove {
                vertex_key: interior_key,
            })
            .expect("interior vertex should support a k=1 inverse proposal")
            .attempt_on(&mut dt)
            .expect("Levels 1-4 k=1 inverse should commit");

        assert_eq!(result.direction, FlipDirection::Inverse);
        assert!(!dt.contains_vertex_key(interior_key));
        dt.validate()
            .expect("k=1 inverse should preserve Levels 1-3");
        dt.validate_realization()
            .expect("k=1 inverse should preserve Level 4");
    }

    #[test]
    fn t2_k2_flip_preserves_connectivity_under_common_image_shift() {
        let faces = flipped_t2_grid(0);
        assert!(faces.contains(&[0, 4, 5]));
        assert!(faces.contains(&[0, 1, 5]));
        assert_eq!(flipped_t2_grid(32), faces);
    }

    #[test]
    fn t2_k1_insertion_after_flip_preserves_strict_containment_under_image_shift() {
        for shift in [0, 32] {
            let (mut tri, keys) = flip_t2_diagonal(shift);
            let simplex_key = tri
                .simplices()
                .find(|(_, face)| [0, 4, 5].iter().all(|&i| face.contains_vertex(keys[i])))
                .unwrap()
                .0;
            // Barycentric weights (1/4, 1/2, 1/4) in the thin replacement.
            let vertex = vertex!([0.25 + 2.0_f64.powi(-51), 0.125]).unwrap();
            let result = tri
                .propose_pachner(PachnerMove::K1Insert {
                    simplex_key,
                    vertex,
                })
                .expect("strictly interior point in either image")
                .attempt_on(&mut tri)
                .unwrap();
            assert_eq!(result.new_simplices.len(), 3);
            tri.validate_realization().unwrap();
        }
    }

    #[test]
    fn periodic_domain_change_invalidates_cached_feasibility() {
        let (tds, _) = Tds::periodic_grid_t2_for_test(false);
        let topology = |x| {
            GlobalTopology::try_toroidal([x, 1.0], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap()
        };
        let mut tri = TriangulationBuilder::new(tds, AdaptiveKernel::new())
            .global_topology(topology(1.0))
            .build()
            .unwrap();
        let proposal = tri
            .simplices()
            .find_map(|(simplex_key, _)| {
                tri.propose_pachner(PachnerMove::K1Insert {
                    simplex_key,
                    vertex: vertex!([0.25, 0.0625]).unwrap(),
                })
                .ok()
            })
            .expect("the grid contains the interior query point");
        tri.try_set_global_topology(topology(1.0)).unwrap();
        proposal.can_attempt_on(&tri).unwrap();
        assert!(
            tri.try_set_global_topology(GlobalTopology::Hyperbolic)
                .is_err()
        );
        proposal.can_attempt_on(&tri).unwrap();
        tri.try_set_global_topology(topology(1.125)).unwrap();
        let before = serde_json::to_value(&tri.tds).unwrap();
        assert_matches!(
            proposal.can_attempt_on(&tri),
            Err(FlipError::StaleTopologyContext)
        );
        assert_matches!(
            proposal.attempt_on(&mut tri),
            Err(FlipError::StaleTopologyContext)
        );
        assert_eq!(serde_json::to_value(&tri.tds).unwrap(), before);
        tri.validate_realization().unwrap();
    }

    #[test]
    fn strict_repromotion_invalidates_proposals_under_a_weaker_guarantee() {
        let tri = k2_roundtrip_dt();
        let facet = flippable_k2_facet(&tri);
        let proposal = tri.propose_pachner(PachnerMove::K2 { facet }).unwrap();
        let mut rebuilt = TriangulationBuilder::new(tri.into_tds(), AdaptiveKernel::new())
            .topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .build()
            .unwrap();
        assert_eq!(
            rebuilt.topology_generation(),
            proposal.topology_generation()
        );
        let before = serde_json::to_value(&rebuilt.tds).unwrap();
        assert_matches!(
            rebuilt.can_flip_k2(facet),
            Err(FlipError::FlipTopologyNotAdmissible { .. })
        );
        assert_matches!(
            proposal.can_attempt_on(&rebuilt),
            Err(FlipError::StaleTopologyContext)
        );
        assert_matches!(
            proposal.attempt_on(&mut rebuilt),
            Err(FlipError::StaleTopologyContext)
        );
        assert_eq!(serde_json::to_value(&rebuilt.tds).unwrap(), before);
    }

    #[test]
    fn guarantee_change_invalidates_feasibility_before_mutation() {
        let mut tri = k2_roundtrip_dt();
        let facet = flippable_k2_facet(&tri);
        let proposal = tri.propose_pachner(PachnerMove::K2 { facet }).unwrap();
        tri.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();
        let before = serde_json::to_value(&tri.tds).unwrap();
        assert_matches!(
            proposal.can_attempt_on(&tri),
            Err(FlipError::StaleTopologyProposal { .. })
        );
        assert_matches!(
            proposal.attempt_on(&mut tri),
            Err(FlipError::StaleTopologyProposal { .. })
        );
        assert_eq!(serde_json::to_value(&tri.tds).unwrap(), before);
    }

    #[test]
    fn pachner_k2_roundtrip_preserves_triangulation_domain() {
        let mut dt = k2_roundtrip_dt();
        let facet = flippable_k2_facet(&dt);
        let forward = dt
            .propose_pachner(PachnerMove::K2 { facet })
            .expect("k=2 fixture facet should support a proposal")
            .attempt_on(&mut dt)
            .expect("Levels 1-4 k=2 move should commit");

        let edge = inserted_edge(&dt, &forward.inserted_face_vertices);

        let inverse = dt
            .propose_pachner(PachnerMove::K2Inverse { edge })
            .expect("inserted edge should support the inverse proposal")
            .attempt_on(&mut dt)
            .expect("Levels 1-4 inverse k=2 move should commit");

        assert_eq!(inverse.direction, FlipDirection::Inverse);
        dt.validate()
            .expect("k=2 roundtrip should preserve Levels 1-3");
        dt.validate_realization()
            .expect("k=2 roundtrip should preserve Level 4");
    }

    #[test]
    fn pachner_k3_roundtrip_preserves_triangulation_domain() {
        let mut dt = k3_roundtrip_dt();
        let ridge = flippable_k3_ridge(&dt);
        let forward = dt
            .propose_pachner(PachnerMove::K3 { ridge })
            .expect("k=3 fixture ridge should support a proposal")
            .attempt_on(&mut dt)
            .expect("Levels 1-4 k=3 move should commit");

        let [a, b, c] = forward.inserted_face_vertices.as_slice() else {
            panic!("k=3 move should report an inserted triangle")
        };
        let triangle = TriangleHandle::try_new(*a, *b, *c)
            .expect("reported k=3 inserted triangle should be valid");
        let inverse = dt
            .propose_pachner(PachnerMove::K3Inverse { triangle })
            .expect("inserted triangle should support the inverse proposal")
            .attempt_on(&mut dt)
            .expect("Levels 1-4 inverse k=3 move should commit");

        assert_eq!(inverse.direction, FlipDirection::Inverse);
        dt.validate()
            .expect("k=3 roundtrip should preserve Levels 1-3");
        dt.validate_realization()
            .expect("k=3 roundtrip should preserve Level 4");
    }

    #[test]
    fn attempt_on_rejects_stale_proposal_before_mutation() {
        let mut dt = triangle_dt();
        let simplex_key = first_simplex_key(&dt);
        let proposal = dt
            .propose_pachner(PachnerMove::K1Insert {
                simplex_key,
                vertex: vertex![0.25, 0.25].expect("inserted vertex should be valid"),
            })
            .expect("k=1 insert proposal should be valid");
        let proposal_generation = proposal.topology_generation();

        let committed = proposal
            .clone()
            .attempt_on(&mut dt)
            .expect("first Levels 1-4 k=1 insert should commit");
        assert_eq!(committed.kind, BistellarFlipKind::try_k1(2).unwrap());
        assert_eq!(committed.direction, FlipDirection::Forward);
        let vertex_count_after_commit = dt.number_of_vertices();
        let current_generation = dt.topology_generation();

        let err = proposal
            .attempt_on(&mut dt)
            .expect_err("reusing a stale topology proposal should fail");

        assert_matches!(
            err,
            FlipError::StaleTopologyProposal {
                proposal_generation: observed_proposal_generation,
                current_generation: observed_current_generation,
            } if observed_proposal_generation == proposal_generation
                && observed_current_generation == current_generation
        );
        assert_eq!(dt.number_of_vertices(), vertex_count_after_commit);
        dt.validate()
            .expect("rejected stale proposal should preserve Levels 1-3");
        dt.validate_realization()
            .expect("rejected stale proposal should preserve Level 4");
    }
}
