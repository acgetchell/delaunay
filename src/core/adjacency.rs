//! Optional, opt-in topology indexes for fast repeated topology queries.
//!
//! The TDS maintains the canonical vertex→simplices incidence relation internally.
//! [`IncidenceView`] borrows that relation directly, while [`EdgeIndex`] and
//! [`SimplexNeighborIndex`] derive only the maps needed for repeated richer
//! queries (e.g. mesh analysis, FEM assembly, graph algorithms).
//!
//! This index is:
//! - immutable once built
//! - built as a read-only view over the current triangulation snapshot
//! - never stored inside the triangulation (no interior mutability)
//! - lifetime-bound to the source TDS

#![forbid(unsafe_code)]

use crate::core::collections::{
    FastHashMap, MAX_PRACTICAL_DIMENSION_SIZE, SmallBuffer, fast_hash_map_with_capacity,
};
use crate::core::edge::{EdgeKey, EdgeSet};
use crate::core::simplex::NeighborSlot;
use crate::core::tds::incidence::VertexIncidenceIndex;
use crate::core::tds::{SimplexKey, Tds, TdsError, VertexKey};
use thiserror::Error;

/// Errors that can occur while building optional topology indexes.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::query::TopologyIndexBuildError;
/// use delaunay::prelude::tds::{SimplexKey, VertexKey};
/// use slotmap::KeyData;
///
/// let simplex_key = SimplexKey::from(KeyData::from_ffi(1));
/// let vertex_key = VertexKey::from(KeyData::from_ffi(2));
/// let err = TopologyIndexBuildError::MissingVertexKey { simplex_key, vertex_key };
/// std::assert_matches!(err, TopologyIndexBuildError::MissingVertexKey { .. });
/// ```
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum TopologyIndexBuildError {
    /// A simplex references a vertex key that does not exist in vertex storage.
    #[error("Simplex {simplex_key:?} references missing vertex key {vertex_key:?}")]
    MissingVertexKey {
        /// The simplex that referenced the missing vertex.
        simplex_key: SimplexKey,
        /// The missing vertex key.
        vertex_key: VertexKey,
    },

    /// A simplex references a neighbor key that does not exist in simplex storage.
    #[error("Simplex {simplex_key:?} references missing neighbor simplex {neighbor_key:?}")]
    MissingNeighborSimplex {
        /// The simplex that referenced the missing neighbor.
        simplex_key: SimplexKey,
        /// The missing neighbor simplex key.
        neighbor_key: SimplexKey,
    },

    /// The maintained vertex-to-simplices incidence relation is inconsistent.
    #[error("Vertex-to-simplices incidence index is inconsistent: {source}")]
    InvalidVertexIncidenceIndex {
        /// Underlying TDS invariant failure.
        #[source]
        source: TdsError,
    },
}

/// Borrowed view over the canonical vertex→simplices incidence relation.
///
/// This view does not derive edge or simplex-neighbor maps. Use it for repeated
/// vertex→simplex incidence queries when the canonical TDS relation is the only
/// data structure needed. Build it with [`Triangulation::incidence`].
///
/// [`Triangulation::incidence`]: crate::Triangulation::incidence
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
///
/// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?, vertex![1.0, 1.5]?];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let tri = dt.as_triangulation();
/// let incidence = tri.incidence();
/// let shared = tri.vertices()
///     .filter(|(key, _)| incidence.number_of_adjacent_simplices(*key) == 2)
///     .count();
/// assert_eq!(shared, 2);
/// # Ok::<(), DelaunayError>(())
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
#[must_use]
pub struct IncidenceView<'tds> {
    /// Borrowed canonical vertex → incident simplices relation.
    vertex_to_simplices: &'tds VertexIncidenceIndex,
}

/// Derived vertex→edge index for one triangulation snapshot.
///
/// This index owns the edge map it derives from simplex storage and remains
/// lifetime-bound to the triangulation snapshot that produced it. Build it with
/// [`Triangulation::build_edge_index`] when edge queries are needed without a
/// composite [`TriangulationAdjacency`] value.
///
/// [`Triangulation::build_edge_index`]: crate::Triangulation::build_edge_index
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
///
/// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?, vertex![1.0, 1.5]?];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let tri = dt.as_triangulation();
/// let edges = tri.build_edge_index()?;
/// assert_eq!(edges.number_of_edges(), 5);
/// assert_eq!(edges.edges().count(), 5);
/// # Ok::<(), DelaunayError>(())
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
#[must_use]
pub struct EdgeIndex<'tds, const D: usize> {
    /// Vertex → incident edges.
    vertex_to_edges: FastHashMap<VertexKey, SmallBuffer<EdgeKey<D>, MAX_PRACTICAL_DIMENSION_SIZE>>,

    /// Number of unique edges in the triangulation snapshot.
    edge_count: usize,

    /// Canonical incidence relation for the same owner as the derived edges.
    incidence: IncidenceView<'tds>,
}

/// Keep constant-time counts while lending the original facet slots in order.
#[derive(Clone, Copy, Debug)]
struct NeighborRow<'tds> {
    slots: &'tds [NeighborSlot],
    count: usize,
}

/// Keep facet order and repeated neighbors when skipping empty boundary slots.
fn occupied_neighbors(slots: &[NeighborSlot]) -> impl Iterator<Item = SimplexKey> + '_ {
    slots.iter().filter_map(|slot| slot.simplex_key())
}

/// Derived simplex→neighbor index for one triangulation snapshot.
///
/// The index borrows each simplex's neighbor slots and caches the number of
/// occupied slots. Build it with [`Triangulation::build_simplex_neighbor_index`]
/// for repeated neighbor queries without edge indexing.
///
/// [`Triangulation::build_simplex_neighbor_index`]: crate::Triangulation::build_simplex_neighbor_index
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
///
/// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?, vertex![1.0, 1.5]?];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let tri = dt.as_triangulation();
/// let neighbors = tri.build_simplex_neighbor_index()?;
/// for (key, _) in tri.simplices() {
///     assert_eq!(neighbors.number_of_simplex_neighbors(key), 1);
/// }
/// # Ok::<(), DelaunayError>(())
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
#[must_use]
pub struct SimplexNeighborIndex<'tds> {
    simplex_to_neighbors: FastHashMap<SimplexKey, NeighborRow<'tds>>,
}

/// Borrowed adjacency view for one triangulation snapshot.
///
/// The view owns the derived edge and simplex-neighbor indexes, while its
/// [`IncidenceView`] borrows the canonical TDS vertex-to-simplices relation for
/// `'tds`. Holding this value therefore keeps the source triangulation
/// immutably borrowed, so Rust prevents mutation through the same owner while
/// callers are traversing adjacency.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::{construction::*, query::*};
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Adjacency(#[from] delaunay::prelude::query::TopologyIndexBuildError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let vertices = vec![
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
/// ];
/// let dt: DelaunayTriangulation<_, (), (), 3> =
///     DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let adjacency = dt.as_triangulation().adjacency()?;
///
/// assert_eq!(adjacency.number_of_edges(), 6);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
#[non_exhaustive]
#[must_use]
pub struct TriangulationAdjacency<'tds, const D: usize> {
    /// Derived vertex → edge index and its canonical incidence view.
    edges: EdgeIndex<'tds, D>,
    /// Derived simplex → neighbor index.
    simplex_neighbors: SimplexNeighborIndex<'tds>,
}

impl<'tds, const D: usize> TriangulationAdjacency<'tds, D> {
    /// Derive all relations from one owner. A shared lifetime alone cannot prove identity.
    pub(crate) fn try_from_tds<U, V>(
        tds: &'tds Tds<U, V, D>,
        edge_capacity: usize,
    ) -> Result<Self, TopologyIndexBuildError> {
        Ok(Self {
            edges: EdgeIndex::try_from_tds(tds, edge_capacity)?,
            simplex_neighbors: SimplexNeighborIndex::try_from_tds(tds)?,
        })
    }

    /// Returns an iterator over all simplices incident to `v`.
    ///
    /// If `v` is not present in this view, the iterator is empty. Iteration
    /// order is not specified.
    ///
    /// The iterator borrows the canonical TDS incidence relation, not this
    /// composite index, so it can outlive the index while the TDS remains borrowed.
    /// Simplex-neighbor iterators also borrow the TDS. Edge iterators borrow the index.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::TriangulationAdjacency;
    /// use delaunay::prelude::tds::{SimplexKey, VertexKey};
    ///
    /// fn incident<'tds>(
    ///     adjacency: TriangulationAdjacency<'tds, 2>,
    ///     vertex: VertexKey,
    /// ) -> impl Iterator<Item = SimplexKey> + 'tds + use<'tds> {
    ///     adjacency.adjacent_simplices(vertex)
    /// }
    /// ```
    #[must_use = "this iterator is lazy and does nothing unless consumed"]
    #[inline]
    pub fn adjacent_simplices(
        &self,
        v: VertexKey,
    ) -> impl Iterator<Item = SimplexKey> + 'tds + use<'tds, D> {
        self.edges.incidence.adjacent_simplices(v)
    }

    /// Returns the number of simplices incident to `v`.
    ///
    /// If `v` is not present in this view, returns 0.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.adjacency()?;
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(index.number_of_adjacent_simplices(v), 1);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn number_of_adjacent_simplices(&self, v: VertexKey) -> usize {
        self.edges.incidence.number_of_adjacent_simplices(v)
    }

    /// Returns an iterator over all unique edges incident to `v`.
    ///
    /// If `v` is not present in this view, the iterator is empty. Iteration
    /// order is not specified.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.adjacency()?;
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(index.incident_edges(v).count(), 2);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use = "this iterator is lazy and does nothing unless consumed"]
    #[inline]
    pub fn incident_edges(&self, v: VertexKey) -> impl Iterator<Item = EdgeKey<D>> + '_ {
        self.edges.incident_edges(v)
    }

    /// Returns the number of unique edges incident to `v`.
    ///
    /// If `v` is not present in this view, returns 0.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.adjacency()?;
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(index.number_of_incident_edges(v), 2);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn number_of_incident_edges(&self, v: VertexKey) -> usize {
        self.edges.number_of_incident_edges(v)
    }

    /// Returns an iterator over all neighbors of a simplex.
    ///
    /// If `c` is not present in this view, the iterator is empty. Boundary
    /// facets are omitted because they have no neighboring simplex. The iterator
    /// borrows the source TDS and can outlive this index.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.adjacency()?;
    /// for (key, _) in tri.simplices() {
    ///     assert_eq!(index.simplex_neighbors(key).count(), 0);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use = "this iterator is lazy and does nothing unless consumed"]
    #[inline]
    pub fn simplex_neighbors(
        &self,
        c: SimplexKey,
    ) -> impl Iterator<Item = SimplexKey> + 'tds + use<'tds, D> {
        self.simplex_neighbors.simplex_neighbors(c)
    }

    /// Returns the number of neighbors of a simplex.
    ///
    /// If `c` is not present in this view, returns 0.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.adjacency()?;
    /// for (key, _) in tri.simplices() {
    ///     assert_eq!(index.number_of_simplex_neighbors(key), 0);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn number_of_simplex_neighbors(&self, c: SimplexKey) -> usize {
        self.simplex_neighbors.number_of_simplex_neighbors(c)
    }

    /// Returns an iterator over all unique edges in the triangulation snapshot.
    ///
    /// Iteration order is not specified.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.adjacency()?;
    /// assert!(index.edges().all(|edge| edge.displacement() == [0, 0]));
    /// assert_eq!(index.edges().count(), 3);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use = "this iterator is lazy and does nothing unless consumed"]
    #[inline]
    pub fn edges(&self) -> impl Iterator<Item = EdgeKey<D>> + '_ {
        self.edges.edges()
    }

    /// Returns the number of unique edges in the triangulation snapshot.
    ///
    /// This is equivalent to `self.edges().count()`, but uses the count
    /// computed while building the immutable index.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.adjacency()?;
    /// assert_eq!(index.number_of_edges(), 3);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    #[inline]
    pub const fn number_of_edges(&self) -> usize {
        self.edges.number_of_edges()
    }
}

impl<'tds> IncidenceView<'tds> {
    /// Borrows the incidence relation maintained by the owner.
    #[inline]
    pub(crate) const fn from_tds<U, V, const D: usize>(tds: &'tds Tds<U, V, D>) -> Self {
        Self {
            vertex_to_simplices: tds.vertex_to_simplices_index(),
        }
    }

    /// Returns an iterator over all simplices incident to `v`.
    ///
    /// If `v` is not present in this view, the iterator is empty.
    /// Iteration order is not specified.
    ///
    /// The iterator borrows the canonical TDS relation for `'tds`, independently
    /// of this view's lifetime. The source owner must remain alive and cannot be
    /// mutably borrowed until the iterator's last use.
    ///
    /// # Examples
    ///
    /// The temporary view can be dropped before consuming its iterator:
    ///
    /// ```rust
    /// use delaunay::prelude::query::IncidenceView;
    /// use delaunay::prelude::tds::{SimplexKey, VertexKey};
    ///
    /// fn incident<'tds>(
    ///     view: IncidenceView<'tds>,
    ///     vertex: VertexKey,
    /// ) -> impl Iterator<Item = SimplexKey> + 'tds + use<'tds> {
    ///     view.adjacent_simplices(vertex)
    /// }
    /// ```
    ///
    /// The iterator cannot outlive its source owner:
    ///
    /// ```compile_fail,E0515
    /// use delaunay::prelude::tds::{SimplexKey, VertexKey};
    /// use delaunay::prelude::triangulation::{FastKernel, Triangulation};
    ///
    /// fn detached(
    ///     owner: Triangulation<FastKernel<f64>, (), (), 2>,
    ///     vertex: VertexKey,
    /// ) -> impl Iterator<Item = SimplexKey> + 'static {
    ///     owner.incidence().adjacent_simplices(vertex)
    /// }
    /// ```
    ///
    /// Dropping the view does not permit mutation while its iterator is live:
    ///
    /// ```compile_fail,E0506
    /// use delaunay::prelude::tds::VertexKey;
    /// use delaunay::prelude::triangulation::{FastKernel, Triangulation};
    ///
    /// fn replace_while_iterating(
    ///     owner: &mut Triangulation<FastKernel<f64>, (), (), 2>,
    ///     replacement: Triangulation<FastKernel<f64>, (), (), 2>,
    ///     vertex: VertexKey,
    /// ) {
    ///     let simplices = owner.incidence().adjacent_simplices(vertex);
    ///     *owner = replacement;
    ///     let _ = simplices.count();
    /// }
    /// ```
    #[must_use = "this iterator is lazy and does nothing unless consumed"]
    #[inline]
    pub fn adjacent_simplices(
        &self,
        v: VertexKey,
    ) -> impl Iterator<Item = SimplexKey> + 'tds + use<'tds> {
        self.vertex_to_simplices.simplex_keys(v)
    }

    /// Returns the number of simplices incident to `v`.
    ///
    /// If `v` is not present in this view, returns 0.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.incidence();
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(index.number_of_adjacent_simplices(v), 1);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn number_of_adjacent_simplices(&self, v: VertexKey) -> usize {
        self.vertex_to_simplices.number_of_simplices(v)
    }
}

impl<'tds, const D: usize> EdgeIndex<'tds, D> {
    /// Reject dangling vertex keys before deriving the edges incident to each endpoint.
    pub(crate) fn try_from_tds<U, V>(
        tds: &'tds Tds<U, V, D>,
        edge_capacity: usize,
    ) -> Result<Self, TopologyIndexBuildError> {
        for (simplex_key, simplex) in tds.simplices() {
            for &vertex_key in simplex.vertices() {
                if !tds.contains_vertex_key(vertex_key) {
                    return Err(TopologyIndexBuildError::MissingVertexKey {
                        simplex_key,
                        vertex_key,
                    });
                }
            }
        }

        let mut vertex_to_edges: FastHashMap<
            VertexKey,
            SmallBuffer<EdgeKey<D>, MAX_PRACTICAL_DIMENSION_SIZE>,
        > = fast_hash_map_with_capacity(tds.number_of_vertices());
        let edges = EdgeSet::from_tds(tds, edge_capacity);
        let edge_count = edges.len();
        for edge in edges {
            let (a, b) = edge.endpoints();
            vertex_to_edges.entry(a).or_default().push(edge);
            if a != b {
                vertex_to_edges.entry(b).or_default().push(edge);
            }
        }
        for (key, _) in tds.vertices() {
            vertex_to_edges.entry(key).or_default();
        }

        Ok(Self {
            vertex_to_edges,
            edge_count,
            incidence: IncidenceView::from_tds(tds),
        })
    }

    /// Returns an iterator over all unique edges incident to `v`.
    ///
    /// If `v` is not present in this index, the iterator is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.build_edge_index()?;
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(index.incident_edges(v).count(), 2);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use = "this iterator is lazy and does nothing unless consumed"]
    #[inline]
    pub fn incident_edges(&self, v: VertexKey) -> impl Iterator<Item = EdgeKey<D>> + '_ {
        self.vertex_to_edges
            .get(&v)
            .into_iter()
            .flat_map(|edges| edges.iter().copied())
    }

    /// Returns the number of unique edges incident to `v`.
    ///
    /// If `v` is not present in this index, returns 0.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.build_edge_index()?;
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(index.number_of_incident_edges(v), 2);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn number_of_incident_edges(&self, v: VertexKey) -> usize {
        self.vertex_to_edges.get(&v).map_or(0, SmallBuffer::len)
    }

    /// Returns an iterator over all unique edges in the triangulation snapshot.
    ///
    /// This emits each edge exactly once by only yielding it from its canonical
    /// `v0()` endpoint. Iteration order is not specified.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.build_edge_index()?;
    /// assert!(index.edges().all(|edge| edge.displacement() == [0, 0]));
    /// assert_eq!(index.edges().count(), 3);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use = "this iterator is lazy and does nothing unless consumed"]
    pub fn edges(&self) -> impl Iterator<Item = EdgeKey<D>> + '_ {
        self.vertex_to_edges.iter().flat_map(|(vk, edges)| {
            let vk = *vk;
            edges.iter().copied().filter(move |edge| edge.v0() == vk)
        })
    }

    /// Returns the number of unique edges in the triangulation snapshot.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.build_edge_index()?;
    /// assert_eq!(index.number_of_edges(), 3);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn number_of_edges(&self) -> usize {
        self.edge_count
    }
}

impl<'tds> SimplexNeighborIndex<'tds> {
    /// Validate occupied slots before caching their count alongside the borrowed row.
    pub(crate) fn try_from_tds<U, V, const D: usize>(
        tds: &'tds Tds<U, V, D>,
    ) -> Result<Self, TopologyIndexBuildError> {
        let mut simplex_to_neighbors = fast_hash_map_with_capacity(tds.number_of_simplices());
        for (simplex_key, simplex) in tds.simplices() {
            let Some(slots) = simplex.neighbor_slots() else {
                continue;
            };
            let mut count = 0;
            for neighbor_key in occupied_neighbors(slots) {
                if !tds.contains_simplex(neighbor_key) {
                    return Err(TopologyIndexBuildError::MissingNeighborSimplex {
                        simplex_key,
                        neighbor_key,
                    });
                }
                count += 1;
            }
            if count > 0 {
                simplex_to_neighbors.insert(simplex_key, NeighborRow { slots, count });
            }
        }
        Ok(Self {
            simplex_to_neighbors,
        })
    }

    /// Returns neighbors in facet order, preserving repeated neighbors and
    /// skipping slots without a neighbor. Missing keys yield an empty iterator.
    /// The iterator borrows the TDS slots and can outlive this index.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// for (key, _) in tri.simplices() {
    ///     let neighbors = tri.build_simplex_neighbor_index()?.simplex_neighbors(key);
    ///     assert_eq!(neighbors.count(), 0);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    ///
    /// The TDS must remain borrowed until the iterator's last use.
    ///
    /// ```compile_fail,E0506
    /// use delaunay::prelude::query::TopologyIndexBuildError;
    /// use delaunay::prelude::tds::SimplexKey;
    /// use delaunay::prelude::triangulation::{FastKernel, Triangulation};
    ///
    /// type Mesh = Triangulation<FastKernel<f64>, (), (), 2>;
    /// fn replace_while_iterating(
    ///     owner: &mut Mesh, replacement: Mesh, key: SimplexKey,
    /// ) -> Result<(), TopologyIndexBuildError> {
    ///     let neighbors = owner.build_simplex_neighbor_index()?.simplex_neighbors(key);
    ///     *owner = replacement;
    ///     let _ = neighbors.count();
    ///     Ok(())
    /// }
    /// ```
    #[must_use = "this iterator is lazy and does nothing unless consumed"]
    #[inline]
    pub fn simplex_neighbors(
        &self,
        c: SimplexKey,
    ) -> impl Iterator<Item = SimplexKey> + 'tds + use<'tds> {
        let slots = self.simplex_to_neighbors.get(&c).map(|row| row.slots);
        occupied_neighbors(slots.unwrap_or_default())
    }

    /// Returns the number of neighbors of a simplex.
    ///
    /// If `c` is not present in this index, returns 0.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let index = tri.build_simplex_neighbor_index()?;
    /// for (key, _) in tri.simplices() {
    ///     assert_eq!(index.number_of_simplex_neighbors(key), 0);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn number_of_simplex_neighbors(&self, c: SimplexKey) -> usize {
        self.simplex_to_neighbors.get(&c).map_or(0, |row| row.count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::kernel::FastKernel;
    use crate::triangulation::Triangulation;
    use crate::triangulation::construction::build_initial_simplex;
    use crate::{DelaunayTriangulation, vertex};
    use slotmap::SlotMap;
    use std::collections::HashSet;

    #[test]
    fn topology_index_build_error_display_is_informative() {
        let mut vertices: SlotMap<VertexKey, ()> = SlotMap::with_key();
        let mut simplices: SlotMap<SimplexKey, ()> = SlotMap::with_key();

        let vk = vertices.insert(());
        let ck = simplices.insert(());

        let err = TopologyIndexBuildError::MissingVertexKey {
            simplex_key: ck,
            vertex_key: vk,
        };
        let msg = err.to_string();
        assert!(msg.contains("references missing vertex key"));

        let err = TopologyIndexBuildError::MissingNeighborSimplex {
            simplex_key: ck,
            neighbor_key: ck,
        };
        let msg = err.to_string();
        assert!(msg.contains("references missing neighbor simplex"));
    }

    /// An empty owner must yield empty incidence, edge and neighbor indexes.
    #[test]
    fn split_topology_indexes_empty_triangulation_is_empty() {
        let tri: Triangulation<FastKernel<f64>, (), (), 3> =
            Triangulation::new_empty(FastKernel::new());

        let incidence = tri.incidence();
        let edge_index = tri.build_edge_index().unwrap();
        let neighbor_index = tri.build_simplex_neighbor_index().unwrap();
        assert!(incidence.vertex_to_simplices.is_empty());
        assert!(neighbor_index.simplex_to_neighbors.is_empty());
        assert!(edge_index.vertex_to_edges.is_empty());
    }

    /// An isolated vertex remains addressable even when it has no incident simplex or edge.
    #[test]
    fn split_topology_indexes_include_isolated_vertex_entries() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        let isolated_vertex = tri
            .tds
            .insert_vertex_with_mapping(vertex!([10.0, 10.0]).unwrap())
            .unwrap();
        let incidence = tri.incidence();
        let edge_index = tri.build_edge_index().unwrap();

        assert!(
            incidence
                .vertex_to_simplices
                .contains_vertex(isolated_vertex)
        );
        assert_eq!(incidence.number_of_adjacent_simplices(isolated_vertex), 0);
        assert!(
            edge_index
                .vertex_to_edges
                .get(&isolated_vertex)
                .is_some_and(SmallBuffer::is_empty)
        );
    }

    #[test]
    fn topology_indexes_are_send_sync_unpin() {
        fn assert_auto_traits<T: Send + Sync + Unpin>() {}
        assert_auto_traits::<IncidenceView<'static>>();
        assert_auto_traits::<EdgeIndex<'static, 2>>();
        assert_auto_traits::<SimplexNeighborIndex<'static>>();
        assert_auto_traits::<TriangulationAdjacency<'static, 2>>();
    }

    #[test]
    fn split_topology_query_helpers_are_consistent() {
        // Two tetrahedra sharing a triangular facet.
        let vertices: Vec<_> = vec![
            // Shared triangle
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 2.0, 0.0]).unwrap(),
            // Two apices
            vertex!([1.0, 0.7, 1.5]).unwrap(),
            vertex!([1.0, 0.7, -1.5]).unwrap(),
        ];

        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let tri = dt.as_triangulation();
        let incidence = tri.incidence();
        let edge_index = tri.build_edge_index().unwrap();
        let neighbor_index = tri.build_simplex_neighbor_index().unwrap();

        // Shared vertex is incident to both simplices.
        let shared_vertex_key = tri
            .vertices()
            .find_map(|(vk, _)| (tri.vertex_coords(vk)? == [0.0, 0.0, 0.0]).then_some(vk))
            .unwrap();

        assert_eq!(
            incidence.adjacent_simplices(shared_vertex_key).count(),
            incidence.number_of_adjacent_simplices(shared_vertex_key)
        );

        assert_eq!(
            edge_index.incident_edges(shared_vertex_key).count(),
            edge_index.number_of_incident_edges(shared_vertex_key)
        );
        assert!(edge_index.number_of_incident_edges(shared_vertex_key) > 0);

        // Each simplex has exactly one neighbor across the shared facet.
        let simplex_keys: Vec<_> = tri.simplices().map(|(ck, _)| ck).collect();
        for &ck in &simplex_keys {
            assert_eq!(
                neighbor_index.simplex_neighbors(ck).count(),
                neighbor_index.number_of_simplex_neighbors(ck)
            );
            assert_eq!(neighbor_index.number_of_simplex_neighbors(ck), 1);
        }

        // Global edges view is consistent.
        let edges: HashSet<_> = edge_index.edges().collect();
        assert_eq!(edges.len(), edge_index.number_of_edges());
        assert!(edges.iter().all(|e| e.v0() <= e.v1()));

        // Missing keys yield empty iterators / zero counts.
        assert_eq!(
            incidence.adjacent_simplices(VertexKey::default()).count(),
            0
        );
        assert_eq!(
            incidence.number_of_adjacent_simplices(VertexKey::default()),
            0
        );
        assert_eq!(edge_index.incident_edges(VertexKey::default()).count(), 0);
        assert_eq!(edge_index.number_of_incident_edges(VertexKey::default()), 0);
        assert_eq!(
            neighbor_index
                .simplex_neighbors(SimplexKey::default())
                .count(),
            0
        );
        assert_eq!(
            neighbor_index.number_of_simplex_neighbors(SimplexKey::default()),
            0
        );
    }
}
