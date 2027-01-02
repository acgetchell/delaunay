//! Read-only queries for generic [`Triangulation`].
//!
//! This module owns zero-mutation accessors and topology traversal helpers for
//! the generic triangulation layer. Mutation APIs stay with the construction and
//! editing modules; validation orchestration stays in [`crate::prelude::validation`].

#![forbid(unsafe_code)]

use crate::core::adjacency::{
    EdgeIndex, IncidenceView, SimplexNeighborIndex, TopologyIndexBuildError, TriangulationAdjacency,
};
use crate::core::algorithms::flips::{FlipError, RidgeHandle};
#[cfg(feature = "diagnostics")]
use crate::core::algorithms::locate::find_conflict_region as traverse_conflicts;
use crate::core::algorithms::locate::{
    ConflictError, LocateError, LocateResult, LocateStats,
    all_conflicts as find_conflict_region_in_tds,
    extract_cavity_boundary as extract_cavity_boundary_from_tds, locate as locate_in_tds,
    locate_with_stats as locate_with_stats_in_tds,
};
use crate::core::collections::{
    FastHashSet, SimplexKeyBuffer, SmallBuffer, Uuid, VertexKeyBuffer, fast_hash_set_with_capacity,
};
use crate::core::edge::{EdgeKey, EdgeKeyError, EdgeSet, EdgeView};
use crate::core::facet::{
    AllFacetsIter, BoundaryFacetsIter, FacetError, FacetHandle, FacetToSimplicesIndex, FacetView,
    SimplexFacetsIter,
};
use crate::core::simplex::Simplex;
use crate::core::tds::{SimplexKey, TdsError, VertexKey};
use crate::core::util::usize_to_u8;
use crate::core::vertex::Vertex;
use crate::geometry::kernel::Kernel;
use crate::geometry::matrix::{ExactF64Conversion, LaError};
use crate::geometry::point::Point;
use crate::geometry::predicates::exact_periodic_image;
use crate::geometry::traits::coordinate::{
    CoordinateConversionError, CoordinateConversionValue, CoordinateValidationError,
};
use crate::topology::manifold::{ManifoldError, boundary_facet_handles_from_index};
use crate::topology::ridge::{RidgeCandidate, RidgeCandidateError, RidgeQuery, RidgeView};
use crate::topology::spaces::toroidal::{LiftedVertexBuffer, lifted_vertex_id};
use crate::topology::traits::{
    GlobalTopologyModelError, global_topology_model::GlobalTopologyModel,
};
use crate::triangulation::Triangulation;

use la_stack::{BigRational, FromPrimitive};
#[cfg(feature = "diagnostics")]
use tracing::Level;

use std::fmt;
use std::slice::Iter;

/// One simplex in an owner-bound [`ConflictRegion`].
#[derive(Debug)]
pub struct ConflictSimplexView<'tri, V, const D: usize> {
    key: SimplexKey,
    simplex: &'tri Simplex<V, D>,
}

impl<V, const D: usize> Copy for ConflictSimplexView<'_, V, D> {}

impl<V, const D: usize> Clone for ConflictSimplexView<'_, V, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'tri, V, const D: usize> ConflictSimplexView<'tri, V, D> {
    /// Returns the runtime-local key under the region's borrowed owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     for conflict in region.simplices() {
    ///         assert_eq!(conflict.key(), start);
    ///     }
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn key(&self) -> SimplexKey {
        self.key
    }

    /// Returns the borrowed simplex.
    ///
    /// The reference borrows the canonical triangulation for `'tri`, not this
    /// view or its conflict region. It may outlive those wrappers, but keeps
    /// their source owner immutably borrowed until its last use.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConflictSimplexView;
    /// use delaunay::prelude::tds::Simplex;
    ///
    /// fn simplex<'tri, V, const D: usize>(
    ///     view: ConflictSimplexView<'tri, V, D>,
    /// ) -> &'tri Simplex<V, D> {
    ///     view.simplex()
    /// }
    /// ```
    ///
    /// Dropping the view cannot extend the source owner's lifetime:
    ///
    /// ```compile_fail
    /// use delaunay::prelude::query::ConflictSimplexView;
    /// use delaunay::prelude::tds::Simplex;
    ///
    /// fn detached(view: ConflictSimplexView<'_, (), 2>) -> &'static Simplex<(), 2> {
    ///     view.simplex()
    /// }
    /// ```
    #[must_use]
    pub const fn simplex(&self) -> &'tri Simplex<V, D> {
        self.simplex
    }
}

/// Borrowed, already-parsed facets on a conflict-region cavity boundary.
///
/// Extract the boundary with [`ConflictRegion::boundary`] and traverse its
/// borrowed facets with [`Self::facets`].
pub struct CavityBoundary<'tri, U, V, const D: usize> {
    facets: Vec<FacetView<'tri, U, V, D>>,
}

impl<U, V, const D: usize> fmt::Debug for CavityBoundary<'_, U, V, D> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CavityBoundary")
            .field("facets", &self.facets)
            .finish()
    }
}

impl<'tri, U, V, const D: usize> CavityBoundary<'tri, U, V, D> {
    /// Returns the number of boundary facets.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     let boundary = region.boundary()?;
    ///     assert_eq!(boundary.len(), 3);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn len(&self) -> usize {
        self.facets.len()
    }

    /// Returns whether the boundary has no facets.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     let boundary = region.boundary()?;
    ///     assert!(!boundary.is_empty());
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.facets.is_empty()
    }

    /// Returns the boundary facet at `index`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     let boundary = region.boundary()?;
    ///     assert!(boundary.facet(0).is_some());
    ///     assert!(boundary.facet(boundary.len()).is_none());
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn facet(&self, index: usize) -> Option<&FacetView<'tri, U, V, D>> {
        self.facets.get(index)
    }

    /// Iterates over parsed boundary facets.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     let boundary = region.boundary()?;
    ///     assert!(boundary.facets().all(|f| f.simplex_key() == start));
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn facets(&self) -> Iter<'_, FacetView<'tri, U, V, D>> {
        self.facets.iter()
    }
}

/// An owner-bound conflict region produced by a triangulation query.
///
/// The view retains an immutable borrow of its topology owner and parsed simplex
/// references. This prevents intervening mutation and avoids asking callers to
/// pair a detached key buffer with a TDS manually. With diagnostics enabled, it
/// also stores the query point and starting simplex for a traversal check.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
///
/// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let tri = dt.as_triangulation();
/// let p = vertex![0.25, 0.25]?;
/// for (start, _) in tri.simplices() {
///     let region = tri.find_conflict_region(p.point(), start)?;
///     let boundary = region.boundary()?;
///     assert_eq!(region.simplices().len(), 1);
///     assert_eq!(boundary.facets().len(), 3);
/// }
/// # Ok::<(), DelaunayError>(())
/// ```
#[must_use]
pub struct ConflictRegion<'tri, K, U, V, const D: usize> {
    triangulation: &'tri Triangulation<K, U, V, D>,
    #[cfg(feature = "diagnostics")]
    point: Point<D>,
    #[cfg(feature = "diagnostics")]
    start_simplex: SimplexKey,
    simplices: Vec<ConflictSimplexView<'tri, V, D>>,
}

impl<'tri, K, U, V, const D: usize> ConflictRegion<'tri, K, U, V, D> {
    fn try_new(
        triangulation: &'tri Triangulation<K, U, V, D>,
        point: Point<D>,
        start_simplex: SimplexKey,
        simplex_keys: SimplexKeyBuffer,
    ) -> Result<Self, ConflictError> {
        let simplices = simplex_keys
            .into_iter()
            .map(|key| {
                let simplex = triangulation
                    .tds
                    .simplex(key)
                    .ok_or(ConflictError::ConflictSimplexNotFound { simplex_key: key })?;
                Ok::<_, ConflictError>(ConflictSimplexView { key, simplex })
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "diagnostics"))]
        let _ = (point, start_simplex);
        Ok(Self {
            triangulation,
            #[cfg(feature = "diagnostics")]
            point,
            #[cfg(feature = "diagnostics")]
            start_simplex,
            simplices,
        })
    }

    /// Returns the number of conflict simplices.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     assert_eq!(region.len(), 1);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn len(&self) -> usize {
        self.simplices.len()
    }

    /// Returns whether no simplices conflict with the query point.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     assert!(!region.is_empty());
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.simplices.is_empty()
    }

    /// Iterates over owner-bound conflict simplices.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     assert_eq!(region.simplices().map(|s| s.key()).collect::<Vec<_>>(), [start]);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn simplices(&self) -> impl ExactSizeIterator<Item = ConflictSimplexView<'tri, V, D>> + '_ {
        self.simplices.iter().copied()
    }

    /// Parses the cavity boundary into owner-bound facet views.
    ///
    /// # Errors
    ///
    /// Returns [`ConflictError`] if cavity topology is invalid or a computed
    /// facet cannot be promoted against this region's owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let p = vertex![0.25, 0.25]?;
    /// for (start, _) in tri.simplices() {
    ///     let region = tri.find_conflict_region(p.point(), start)?;
    ///     let boundary = region.boundary()?;
    ///     assert_eq!(boundary.len(), 3);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn boundary(&self) -> Result<CavityBoundary<'tri, U, V, D>, ConflictError> {
        let simplex_keys: SimplexKeyBuffer = self
            .simplices
            .iter()
            .map(ConflictSimplexView::key)
            .collect();
        let handles = extract_cavity_boundary_from_tds(&self.triangulation.tds, &simplex_keys)?;
        let facets = handles
            .into_iter()
            .map(|handle| {
                handle
                    .view(&self.triangulation.tds)
                    .map_err(|source| ConflictError::InvalidBoundaryFacet { source })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(CavityBoundary { facets })
    }

    /// Counts conflicts missed by neighbor traversal from the original start simplex.
    ///
    /// Requires the `diagnostics` feature.
    ///
    /// The region itself contains every conflict. A positive count means that
    /// the seeded search did not reach all of them, which can be legitimate for
    /// generic triangulations with disconnected conflict components.
    ///
    /// # Errors
    ///
    /// Returns [`ConflictError`] if a simplex or its predicate cannot be evaluated.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::Point;
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// # let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let query = Point::try_from([0.2, 0.2])?;
    /// let keys: Vec<_> = dt.simplices().map(|(key, _)| key).collect();
    /// assert_eq!(keys.len(), 1);
    /// let region = dt.find_conflict_region(&query, keys[0])?;
    /// assert_eq!(region.len(), 1);
    /// assert_eq!(region.number_of_missed_simplices()?, 0);
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "diagnostics")]
    #[cfg_attr(docsrs, doc(cfg(feature = "diagnostics")))]
    pub fn number_of_missed_simplices(&self) -> Result<usize, ConflictError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        const SAMPLE_LIMIT: usize = 16;
        let visited: FastHashSet<_> = traverse_conflicts(
            &self.triangulation.tds,
            &self.triangulation.kernel,
            &self.point,
            self.start_simplex,
        )?
        .into_iter()
        .collect();
        let mut missed = 0_usize;
        for view in self.simplices() {
            if visited.contains(&view.key()) {
                continue;
            }
            missed += 1;
            if missed <= SAMPLE_LIMIT
                && tracing::event_enabled!(
                    target: "delaunay::verify::conflict", Level::TRACE,
                    message, simplex_key, vertex_keys, neighbor_in_bfs, reachable
                )
            {
                let simplex = view.simplex();
                let neighbor_in_bfs = simplex
                    .neighbor_keys()
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter(|key| visited.contains(key))
                    .count();
                tracing::trace!(target: "delaunay::verify::conflict",
                    simplex_key = ?view.key(), vertex_keys = ?simplex.vertices(),
                    neighbor_in_bfs, reachable = neighbor_in_bfs > 0,
                    "conflict outside the seeded traversal");
            }
        }
        tracing::trace!(target: "delaunay::verify::conflict",
            bfs_conflict = visited.len(), brute_force_conflict = self.len(),
            missed, omitted = missed.saturating_sub(SAMPLE_LIMIT),
            start_simplex = ?self.start_simplex, query_point = ?self.point,
            "conflict comparison complete");
        Ok(missed)
    }
}

/// Errors returned by read-only triangulation queries.
///
/// These errors indicate that a read-only query could not safely use the
/// requested topology view. This can happen because the underlying
/// triangulation state is inconsistent.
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
/// #     Query(#[from] delaunay::query::QueryError),
/// #     #[error(transparent)]
/// #     Facet(#[from] delaunay::prelude::tds::FacetError),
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
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// let boundary_count = dt
///     .as_triangulation()
///     .boundary_facets()?
///     .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))?;
/// assert_eq!(boundary_count, 4);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum QueryError {
    /// The triangulation could not build a facet index for a read-only query.
    #[error("Triangulation data structure is corrupted: {source}")]
    TriangulationCorrupted {
        /// Typed TDS validation or bookkeeping error that prevented the query.
        #[source]
        source: Box<TdsError>,
    },

    /// The triangulation's topology metadata rejects the requested boundary query.
    #[error("Triangulation topology is invalid for this query: {source}")]
    TopologyInvalid {
        /// Typed topology validation error that prevented the query.
        #[source]
        source: Box<ManifoldError>,
    },

    /// A simplex-local ridge handle cannot represent the omitted vertex index.
    #[error(
        "ridge index {original_index} for simplex {simplex_key:?} cannot fit in u8 handle storage; simplex has {vertex_count} vertices"
    )]
    RidgeIndexCapacityExceeded {
        /// Simplex whose local ridge index overflowed handle storage.
        simplex_key: SimplexKey,
        /// Local omitted-vertex index that could not fit in `u8`.
        original_index: usize,
        /// Number of vertices in the simplex.
        vertex_count: usize,
    },

    /// A simplex produced invalid ridge vertices while building a topology ridge query.
    #[error("simplex {simplex_key:?} produced an invalid topology ridge: {source}")]
    InvalidRidgeCandidate {
        /// Simplex whose vertex set produced the invalid ridge candidate.
        simplex_key: SimplexKey,
        /// Typed ridge-candidate validation failure.
        #[source]
        source: RidgeCandidateError,
    },
}

impl From<TdsError> for QueryError {
    fn from(source: TdsError) -> Self {
        Self::TriangulationCorrupted {
            source: Box::new(source),
        }
    }
}

impl From<ManifoldError> for QueryError {
    fn from(source: ManifoldError) -> Self {
        match source {
            ManifoldError::Tds { source } => Self::from(source),
            source => Self::TopologyInvalid {
                source: Box::new(source),
            },
        }
    }
}

/// Error returned when computing a simplex barycenter.
///
/// The error preserves whether the failure came from stale topology keys,
/// malformed periodic-offset storage, topology-model lifting/wrapping, or the
/// final point validation boundary.
#[derive(Clone, Debug, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum SimplexBarycenterError {
    /// A lifted coordinate could not be represented as a finite rational.
    #[error("non-finite coordinate on axis {axis} of lifted vertex {vertex_key:?}")]
    NonFiniteLift {
        /// Vertex in the selected chart.
        vertex_key: VertexKey,
        /// Coordinate within the vertex.
        axis: usize,
    },
    /// A periodic chart contained a non-finite period.
    #[error("non-finite period on axis {axis} for simplex {simplex_key:?}")]
    NonFinitePeriod {
        /// Simplex being averaged.
        simplex_key: SimplexKey,
        /// Axis with the invalid period.
        axis: usize,
    },
    /// The exact mean could not be rounded to a finite chart coordinate.
    #[error("failed to round simplex {simplex_key:?} barycenter on axis {axis}: {source}")]
    MeanConversion {
        /// Simplex being averaged.
        simplex_key: SimplexKey,
        /// Coordinate within the mean.
        axis: usize,
        /// Exact conversion failure.
        #[source]
        source: LaError,
    },
    /// The requested simplex key is not live in this triangulation.
    #[error("simplex {simplex_key:?} is not live in this triangulation")]
    MissingSimplex {
        /// Missing or stale simplex key supplied by the caller.
        simplex_key: SimplexKey,
    },
    /// A live simplex does not have the expected `D + 1` vertices.
    #[error("simplex {simplex_key:?} has {actual} vertices, expected {expected}")]
    InvalidSimplexArity {
        /// Simplex with an unexpected vertex count.
        simplex_key: SimplexKey,
        /// Expected vertex count (`D + 1`).
        expected: usize,
        /// Actual vertex count.
        actual: usize,
    },
    /// A simplex references a vertex key that is not live in this triangulation.
    #[error("simplex {simplex_key:?} references missing vertex {vertex_key:?}")]
    MissingVertex {
        /// Simplex whose vertex reference was stale.
        simplex_key: SimplexKey,
        /// Missing vertex key.
        vertex_key: VertexKey,
    },
    /// Stored periodic offsets are not aligned with simplex vertices.
    #[error(
        "simplex {simplex_key:?} has {offset_count} periodic offsets for {vertex_count} vertices"
    )]
    PeriodicOffsetCountMismatch {
        /// Simplex with malformed periodic-offset storage.
        simplex_key: SimplexKey,
        /// Stored periodic-offset count.
        offset_count: usize,
        /// Stored simplex vertex count.
        vertex_count: usize,
    },
    /// Stored periodic offsets cannot be interpreted by the active topology.
    #[error(
        "simplex {simplex_key:?} stores periodic offsets, but the active topology does not support periodic orientation offsets"
    )]
    PeriodicOffsetsUnsupported {
        /// Simplex carrying incompatible periodic metadata.
        simplex_key: SimplexKey,
    },
    /// The vertex count could not be converted to an exact rational divisor.
    #[error(
        "failed to convert barycenter divisor {vertex_count} for simplex {simplex_key:?}: {source}"
    )]
    DivisorConversion {
        /// Simplex whose barycenter divisor failed conversion.
        simplex_key: SimplexKey,
        /// Number of vertices used as the divisor.
        vertex_count: usize,
        /// Underlying coordinate conversion failure.
        #[source]
        source: CoordinateConversionError,
    },
    /// Topology-model lifting failed for a simplex vertex.
    #[error(
        "failed to lift vertex {vertex_key:?} while computing simplex {simplex_key:?} barycenter: {source}"
    )]
    VertexLift {
        /// Simplex whose barycenter was being computed.
        simplex_key: SimplexKey,
        /// Vertex whose coordinate lift failed.
        vertex_key: VertexKey,
        /// Underlying topology-model failure.
        #[source]
        source: GlobalTopologyModelError,
    },
    /// Topology-model canonicalization failed for the averaged point.
    #[error("failed to canonicalize barycenter for simplex {simplex_key:?}: {source}")]
    BarycenterCanonicalization {
        /// Simplex whose barycenter could not be wrapped/canonicalized.
        simplex_key: SimplexKey,
        /// Underlying topology-model failure.
        #[source]
        source: GlobalTopologyModelError,
    },
    /// The computed barycenter was rejected by [`Point`] validation.
    #[error("computed barycenter for simplex {simplex_key:?} is not a valid point: {source}")]
    PointValidation {
        /// Simplex whose barycenter failed point validation.
        simplex_key: SimplexKey,
        /// Underlying point-coordinate validation failure.
        #[source]
        source: CoordinateValidationError,
    },
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D> {
    /// Computes the canonical barycenter of a live simplex.
    ///
    /// Each coordinate is summed and divided exactly before rounding the mean
    /// once to binary64. Periodic triangulations are averaged in their simplex-local lifted
    /// chart and then canonicalized back into the topology model's coordinate
    /// domain. Rounding can move the candidate onto a facet. A k=1 Pachner
    /// proposal checks strict containment before accepting it.
    ///
    /// # Errors
    ///
    /// Returns [`SimplexBarycenterError`] when the simplex is stale or
    /// malformed, a referenced vertex is missing, periodic metadata is
    /// inconsistent, or coordinate lifting, averaging, canonicalization, or
    /// point validation fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![3.0, 0.0]?,
    ///     vertex![0.0, 3.0]?,
    /// ];
    /// let triangulation = DelaunayTriangulationBuilder::new(&vertices)
    ///     .build_triangulation()?;
    /// let Some((simplex_key, _)) = triangulation.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let barycenter = triangulation.simplex_barycenter(simplex_key)?;
    /// assert_eq!(barycenter.coords(), &[1.0, 1.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplex_barycenter(
        &self,
        simplex_key: SimplexKey,
    ) -> Result<Point<D>, SimplexBarycenterError> {
        let simplex = self
            .tds
            .simplex(simplex_key)
            .ok_or(SimplexBarycenterError::MissingSimplex { simplex_key })?;

        let vertex_count = simplex.number_of_vertices();
        let expected = D + 1;
        if vertex_count != expected {
            return Err(SimplexBarycenterError::InvalidSimplexArity {
                simplex_key,
                expected,
                actual: vertex_count,
            });
        }

        let model = self.global_topology().model();
        let periodic_offsets = simplex.periodic_vertex_offsets();
        if periodic_offsets.is_some() && !model.supports_periodic_orientation_offsets() {
            return Err(SimplexBarycenterError::PeriodicOffsetsUnsupported { simplex_key });
        }
        if let Some(offsets) = periodic_offsets
            && offsets.len() != vertex_count
        {
            return Err(SimplexBarycenterError::PeriodicOffsetCountMismatch {
                simplex_key,
                offset_count: offsets.len(),
                vertex_count,
            });
        }

        let divisor = BigRational::from_usize(vertex_count).ok_or_else(|| {
            SimplexBarycenterError::DivisorConversion {
                simplex_key,
                vertex_count,
                source: CoordinateConversionError::ConversionFailed {
                    coordinate_index: 0,
                    coordinate_value: CoordinateConversionValue::from_usize(vertex_count),
                    from_type: "usize",
                    to_type: "BigRational",
                },
            }
        })?;
        let mut sums = [const { BigRational::ZERO }; D];
        for (vertex_index, &vertex_key) in simplex.vertices().iter().enumerate() {
            let vertex =
                self.tds
                    .vertex(vertex_key)
                    .ok_or(SimplexBarycenterError::MissingVertex {
                        simplex_key,
                        vertex_key,
                    })?;
            let periodic_offset = periodic_offsets.map(|offsets| offsets[vertex_index]);
            let lifted = model
                .lift_for_orientation(*vertex.point().coords(), periodic_offset)
                .map_err(|source| SimplexBarycenterError::VertexLift {
                    simplex_key,
                    vertex_key,
                    source,
                })?;
            if let Some(domain) = model.periodic_domain() {
                let exact = exact_periodic_image(
                    vertex.point().coords(),
                    domain.periods(),
                    periodic_offset.unwrap_or([0; D]).map(i64::from),
                );
                for (sum, coordinate) in sums.iter_mut().zip(exact) {
                    *sum += coordinate;
                }
                continue;
            }
            for axis in 0..D {
                sums[axis] += BigRational::from_float(lifted[axis])
                    .ok_or(SimplexBarycenterError::NonFiniteLift { vertex_key, axis })?;
            }
        }

        let mut barycenter = [0.0_f64; D];
        for (axis, sum) in sums.into_iter().enumerate() {
            let mut mean = sum / &divisor;
            if let Some(domain) = model.periodic_domain() {
                let period = BigRational::from_float(domain.periods()[axis])
                    .ok_or(SimplexBarycenterError::NonFinitePeriod { simplex_key, axis })?;
                mean -= (&mean / &period).floor() * period;
            }
            barycenter[axis] =
                mean.to_rounded_f64()
                    .map_err(|source| SimplexBarycenterError::MeanConversion {
                        simplex_key,
                        axis,
                        source,
                    })?;
        }

        model
            .canonicalize_point_in_place(&mut barycenter)
            .map_err(
                |source| SimplexBarycenterError::BarycenterCanonicalization {
                    simplex_key,
                    source,
                },
            )?;
        Point::try_new(barycenter).map_err(|source| SimplexBarycenterError::PointValidation {
            simplex_key,
            source,
        })
    }
}

impl<K, U, V, const D: usize> Triangulation<K, U, V, D> {
    /// Returns an iterator over all simplices in the triangulation.
    ///
    /// Delegates to the underlying Tds.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Query(#[from] delaunay::query::QueryError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    ///
    /// // Iterate over simplices
    /// for (_simplex_key, simplex) in tri.simplices() {
    ///     assert_eq!(simplex.number_of_vertices(), 3); // 2D triangle
    /// }
    /// assert_eq!(tri.simplices().count(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplices(&self) -> impl Iterator<Item = (SimplexKey, &Simplex<V, D>)> {
        self.tds.simplices()
    }

    /// Returns simplex keys paired with their stable UUIDs.
    ///
    /// This is a zero-allocation identity iterator for diagnostics, snapshots,
    /// and downstream bookkeeping that should not borrow the storage owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, simplex_uuid)) = tri.simplex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(tri.simplex_uuid_from_key(simplex_key), Some(simplex_uuid));
    /// assert_eq!(tri.simplex_key_from_uuid(&simplex_uuid), Some(simplex_key));
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplex_uuids(&self) -> impl Iterator<Item = (SimplexKey, Uuid)> + '_ {
        self.tds
            .simplices()
            .map(|(simplex_key, simplex)| (simplex_key, simplex.uuid()))
    }

    /// Returns a read-only simplex view by key.
    ///
    /// This is the keyed counterpart to [`Triangulation::simplices`](Self::simplices).
    /// It lends only the requested element instead of exposing the underlying
    /// topology owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::SimplexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, _)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert!(tri.simplex(simplex_key).is_some());
    /// assert!(tri.simplex(SimplexKey::default()).is_none());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn simplex(&self, key: SimplexKey) -> Option<&Simplex<V, D>> {
        self.tds.simplex(key)
    }

    /// Returns a simplex key for a stable simplex UUID.
    ///
    /// This is the owner-bound counterpart to
    /// [`Tds::simplex_key_from_uuid`](crate::prelude::tds::Tds::simplex_key_from_uuid).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use uuid::Uuid;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, simplex_uuid)) = tri.simplex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(tri.simplex_key_from_uuid(&simplex_uuid), Some(simplex_key));
    /// assert_eq!(tri.simplex_key_from_uuid(&Uuid::nil()), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn simplex_key_from_uuid(&self, simplex_uuid: &Uuid) -> Option<SimplexKey> {
        self.tds.simplex_key_from_uuid(simplex_uuid)
    }

    /// Returns the stable UUID for a live simplex key.
    ///
    /// This is the owner-bound counterpart to
    /// [`Tds::simplex_uuid_from_key`](crate::prelude::tds::Tds::simplex_uuid_from_key).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::SimplexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, simplex_uuid)) = tri.simplex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(tri.simplex_uuid_from_key(simplex_key), Some(simplex_uuid));
    /// assert_eq!(tri.simplex_uuid_from_key(SimplexKey::default()), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn simplex_uuid_from_key(&self, simplex_key: SimplexKey) -> Option<Uuid> {
        self.tds.simplex_uuid_from_key(simplex_key)
    }

    /// Returns `true` when `key` identifies a live simplex in this triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::SimplexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, _)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert!(tri.contains_simplex(simplex_key));
    /// assert!(!tri.contains_simplex(SimplexKey::default()));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn contains_simplex(&self, key: SimplexKey) -> bool {
        self.tds.contains_simplex(key)
    }

    /// Returns an iterator over all vertices in the triangulation.
    ///
    /// Delegates to the underlying Tds.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Query(#[from] delaunay::query::QueryError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    ///
    /// // Iterate over vertices
    /// for (_vertex_key, vertex) in tri.vertices() {
    ///     assert_eq!(vertex.dim(), 2); // 2D vertices
    /// }
    /// assert_eq!(tri.vertices().count(), 3);
    /// # Ok(())
    /// # }
    /// ```
    pub fn vertices(&self) -> impl Iterator<Item = (VertexKey, &Vertex<U, D>)> {
        self.tds.vertices()
    }

    /// Returns vertex keys paired with their stable UUIDs.
    ///
    /// This is a zero-allocation identity iterator for diagnostics, snapshots,
    /// and downstream bookkeeping that should not borrow the storage owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((vertex_key, vertex_uuid)) = tri.vertex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(tri.vertex_uuid_from_key(vertex_key), Some(vertex_uuid));
    /// assert_eq!(tri.vertex_key_from_uuid(&vertex_uuid), Some(vertex_key));
    /// # Ok(())
    /// # }
    /// ```
    pub fn vertex_uuids(&self) -> impl Iterator<Item = (VertexKey, Uuid)> + '_ {
        self.tds
            .vertices()
            .map(|(vertex_key, vertex)| (vertex_key, vertex.uuid()))
    }

    /// Returns a read-only vertex view by key.
    ///
    /// This is the keyed counterpart to [`Triangulation::vertices`](Self::vertices).
    /// It lends only the requested element instead of exposing the underlying
    /// topology owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::VertexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((vertex_key, _)) = tri.vertices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert!(tri.vertex(vertex_key).is_some());
    /// assert!(tri.vertex(VertexKey::default()).is_none());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn vertex(&self, key: VertexKey) -> Option<&Vertex<U, D>> {
        self.tds.vertex(key)
    }

    /// Returns a vertex key for a stable vertex UUID.
    ///
    /// This is the owner-bound counterpart to
    /// [`Tds::vertex_key_from_uuid`](crate::prelude::tds::Tds::vertex_key_from_uuid).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use uuid::Uuid;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((vertex_key, vertex_uuid)) = tri.vertex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(tri.vertex_key_from_uuid(&vertex_uuid), Some(vertex_key));
    /// assert_eq!(tri.vertex_key_from_uuid(&Uuid::nil()), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn vertex_key_from_uuid(&self, vertex_uuid: &Uuid) -> Option<VertexKey> {
        self.tds.vertex_key_from_uuid(vertex_uuid)
    }

    /// Returns the stable UUID for a live vertex key.
    ///
    /// This is the owner-bound counterpart to
    /// [`Tds::vertex_uuid_from_key`](crate::prelude::tds::Tds::vertex_uuid_from_key).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::VertexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((vertex_key, vertex_uuid)) = tri.vertex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(tri.vertex_uuid_from_key(vertex_key), Some(vertex_uuid));
    /// assert_eq!(tri.vertex_uuid_from_key(VertexKey::default()), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn vertex_uuid_from_key(&self, vertex_key: VertexKey) -> Option<Uuid> {
        self.tds.vertex_uuid_from_key(vertex_key)
    }

    /// Returns `true` when `key` identifies a live vertex in this triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::VertexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((vertex_key, _)) = tri.vertices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert!(tri.contains_vertex_key(vertex_key));
    /// assert!(!tri.contains_vertex_key(VertexKey::default()));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn contains_vertex_key(&self, key: VertexKey) -> bool {
        self.tds.contains_vertex_key(key)
    }

    /// Returns the number of vertices in the triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Query(#[from] delaunay::query::QueryError),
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
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.as_triangulation().number_of_vertices(), 4);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn number_of_vertices(&self) -> usize {
        self.tds.number_of_vertices()
    }

    /// Returns the number of simplices in the triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Query(#[from] delaunay::query::QueryError),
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
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.as_triangulation().number_of_simplices(), 1); // Single tetrahedron
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn number_of_simplices(&self) -> usize {
        self.tds.number_of_simplices()
    }

    /// Returns the topology generation counter for this triangulation.
    ///
    /// The value changes after topology mutations and is useful for detecting
    /// stale detached handles in tests and diagnostics.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    ///
    /// assert_eq!(tri.topology_generation(), tri.topology_generation());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn topology_generation(&self) -> u64 {
        self.tds.generation()
    }

    /// Returns whether adjacent simplices have coherent opposite facet orientations.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// assert!(dt.as_triangulation().is_coherently_oriented());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn is_coherently_oriented(&self) -> bool {
        self.tds.is_coherently_oriented()
    }

    /// Returns the dimension of the triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::*;
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::Tds;
    /// use delaunay::prelude::triangulation::{
    ///     TriangulationBuildFailure, TriangulationBuilder,
    /// };
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Source(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// #     #[error(transparent)]
    /// #     Triangulation(#[from] TriangulationBuildFailure<(), (), 3>),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// // Empty triangulation has dimension -1
    /// let empty = TriangulationBuilder::new(
    ///     Tds::<(), (), 3>::empty(),
    ///     FastKernel::new(),
    /// )
    /// .build()?;
    /// assert_eq!(empty.dim(), -1);
    ///
    /// // 3D tetrahedron has dimension 3
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.as_triangulation().dim(), 3);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn dim(&self) -> i32 {
        self.tds.dim()
    }

    /// Returns an iterator over all facets in the triangulation.
    ///
    /// This provides efficient access to all facets without pre-allocating a vector.
    /// Each successful facet is a lightweight `FacetView` that references the
    /// underlying triangulation data.
    ///
    /// # Returns
    ///
    /// An iterator yielding `Result<FacetView, FacetError>` items for all facets
    /// in the triangulation.
    ///
    /// Individual iterator items return [`FacetError`]
    /// if a facet view cannot be constructed from the current TDS state.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Query(#[from] delaunay::query::QueryError),
    /// #     #[error(transparent)]
    /// #     Facet(#[from] delaunay::prelude::tds::FacetError),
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
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// // Iterate over all facets
    /// let facet_count = dt
    ///     .as_triangulation()
    ///     .facets()
    ///     .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))?;
    /// assert_eq!(facet_count, 4); // Tetrahedron has 4 facets
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn facets(&self) -> AllFacetsIter<'_, U, V, D> {
        self.tds.facets()
    }

    /// Returns an iterator over all facets of one simplex.
    ///
    /// # Errors
    ///
    /// Returns [`FacetError`] if `simplex_key` is missing or this dimension
    /// cannot be represented by public facet-index storage.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, _)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(tri.simplex_facets(simplex_key)?.count(), 4);
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplex_facets(
        &self,
        simplex_key: SimplexKey,
    ) -> Result<SimplexFacetsIter<'_, U, V, D>, FacetError> {
        self.tds.try_simplex_facets(simplex_key)
    }

    /// Validates and returns a simplex-local facet handle.
    ///
    /// This is the owner-bound counterpart to [`FacetHandle::try_new`]. It lets
    /// callers validate a runtime simplex key and facet index without borrowing
    /// the underlying storage.
    ///
    /// # Errors
    ///
    /// Returns [`FacetError`] if `simplex_key` is missing or `facet_index` is
    /// outside the simplex's local facet range.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, _)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let facet = tri.facet_handle(simplex_key, 0)?;
    /// assert_eq!(facet.simplex_key(), simplex_key);
    /// # Ok(())
    /// # }
    /// ```
    pub fn facet_handle(
        &self,
        simplex_key: SimplexKey,
        facet_index: u8,
    ) -> Result<FacetHandle, FacetError> {
        FacetHandle::try_new(&self.tds, simplex_key, facet_index)
    }

    /// Revalidates a facet handle and returns a borrowed facet view.
    ///
    /// # Errors
    ///
    /// Returns [`FacetError`] if the handle is stale or no longer identifies a
    /// live simplex-local facet.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, _)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    /// let facet = tri.facet_handle(simplex_key, 0)?;
    ///
    /// let view = tri.facet_view(facet)?;
    /// assert_eq!(view.handle(), facet);
    /// # Ok(())
    /// # }
    /// ```
    pub fn facet_view(&self, facet: FacetHandle) -> Result<FacetView<'_, U, V, D>, FacetError> {
        facet.view(&self.tds)
    }

    /// Builds the owner-bound facet-to-simplices incidence index.
    ///
    /// # Errors
    ///
    /// Returns [`TdsError`] if the triangulation's facet incidence is
    /// structurally inconsistent.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    ///
    /// let index = tri.facet_incidence_index()?;
    /// assert_eq!(index.iter().filter(|facet| facet.is_one_sided()).count(), 3);
    /// # Ok(())
    /// # }
    /// ```
    pub fn facet_incidence_index(&self) -> Result<FacetToSimplicesIndex<'_, U, V, D>, TdsError> {
        self.tds.build_facet_to_simplices_index()
    }

    /// Returns unique topology ridges in the triangulation.
    ///
    /// A ridge is a codimension-two face. In 2D, ridges are vertices; in 3D,
    /// ridges are edges. Dimensions below 2 have no topological ridges and
    /// yield an empty iterator.
    ///
    /// ## Allocation and iteration order
    ///
    /// In periodic simplices the normalized relative images distinguish
    /// parallel ridges and loops. Use [`RidgeCandidate::lifted_vertices`] to
    /// inspect them. A bare-key query can still span multiple images.
    ///
    /// This method streams ridge candidates while maintaining an internal
    /// deduplication set for ridges shared by multiple simplices. The iteration
    /// order follows the current simplex storage order and is not stable across
    /// topology edits.
    ///
    /// # Errors
    ///
    /// Individual iterator items return [`QueryError::InvalidRidgeCandidate`]
    /// if stored simplex vertices cannot form a valid codimension-two ridge.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Query(#[from] delaunay::query::QueryError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let ridge_count = dt
    ///     .as_triangulation()
    ///     .ridges()
    ///     .try_fold(0_usize, |count, ridge| ridge.map(|_| count + 1))?;
    /// assert_eq!(ridge_count, 3);
    /// # Ok(())
    /// # }
    /// ```
    pub fn ridges(&self) -> impl Iterator<Item = Result<RidgeCandidate<D>, QueryError>> + '_ {
        let simplex_cap = self.tds.number_of_simplices();
        let periodic = self.global_topology().is_toroidal();
        let ridges_per_simplex = (D + 1).saturating_mul(D) / 2;
        let mut seen = fast_hash_set_with_capacity(simplex_cap.saturating_mul(ridges_per_simplex));

        self.tds
            .simplices()
            .filter(move |_| D >= 2)
            .flat_map(move |(simplex_key, simplex)| {
                let vertices = simplex.vertices();
                (0..vertices.len()).flat_map(move |omit_a| {
                    ((omit_a + 1)..vertices.len()).map(move |omit_b| {
                        ridge_candidate_from_simplex_vertices::<D>(
                            simplex_key,
                            vertices,
                            simplex.periodic_vertex_offsets(),
                            periodic,
                            omit_a,
                            omit_b,
                        )
                    })
                })
            })
            .filter_map(move |result| match result {
                Ok(ridge) => {
                    if seen.insert(ridge.clone()) {
                        Some(Ok(ridge))
                    } else {
                        None
                    }
                }
                Err(error) => Some(Err(error)),
            })
    }

    /// Returns simplex-local ridge handles for `K3` Pachner moves.
    ///
    /// These handles identify codimension-two faces by a containing simplex and
    /// two omitted vertex indices, matching the representation required by
    /// `K3` Pachner moves. Dimensions below 3 have no `K3` Pachner ridge
    /// candidates and yield an empty iterator.
    ///
    /// ## Allocation and iteration order
    ///
    /// This method streams handles in the current simplex storage order. The
    /// order is not stable across topology edits.
    ///
    /// # Errors
    ///
    /// Individual iterator items return [`QueryError::RidgeIndexCapacityExceeded`]
    /// if a simplex-local omitted vertex index cannot fit in the public
    /// [`RidgeHandle`] index storage.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Query(#[from] delaunay::query::QueryError),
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
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let ridge_count = dt
    ///     .as_triangulation()
    ///     .ridge_handles()
    ///     .try_fold(0_usize, |count, ridge| ridge.map(|_| count + 1))?;
    /// assert_eq!(ridge_count, 6);
    /// # Ok(())
    /// # }
    /// ```
    pub fn ridge_handles(&self) -> impl Iterator<Item = Result<RidgeHandle, QueryError>> + '_ {
        self.tds
            .simplices()
            .filter(move |_| D >= 3)
            .flat_map(|(simplex_key, simplex)| {
                ridge_handles_for_simplex(simplex_key, simplex.number_of_vertices())
            })
    }

    /// Validates and returns a simplex-local ridge handle.
    ///
    /// This is the owner-bound counterpart to [`RidgeHandle::try_new`]. It lets
    /// callers validate runtime omitted-vertex indices without borrowing the
    /// underlying storage.
    ///
    /// # Errors
    ///
    /// Returns [`FlipError`] if the dimension does not support ridge flips, the
    /// simplex key is missing, or either omitted vertex index is invalid.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((simplex_key, _)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let ridge = tri.ridge_handle(simplex_key, 0, 1)?;
    /// assert_eq!(ridge.simplex_key(), simplex_key);
    /// # Ok(())
    /// # }
    /// ```
    pub fn ridge_handle(
        &self,
        simplex_key: SimplexKey,
        omit_a: u8,
        omit_b: u8,
    ) -> Result<RidgeHandle, FlipError> {
        RidgeHandle::try_new(&self.tds, simplex_key, omit_a, omit_b)
    }

    /// Revalidates a ridge candidate and returns a borrowed ridge query.
    ///
    /// Unlike [`Triangulation::ridge_view`], the query permits an empty
    /// incident D-simplex support. For an existing ridge, taking all faces of
    /// this support recovers the closed star; see [`RidgeQuery`].
    ///
    /// # Errors
    ///
    /// Returns [`ManifoldError`] if any ridge vertex is stale or incidence
    /// bookkeeping cannot be traversed.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let ridges = tri.ridges().collect::<Result<Vec<_>, _>>()?;
    /// assert_eq!(ridges.len(), 3);
    /// for ridge in ridges {
    ///     let query = tri.ridge_query(&ridge)?;
    ///     assert_eq!(query.ridge_candidate(), &ridge);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn ridge_query(
        &self,
        ridge_candidate: &RidgeCandidate<D>,
    ) -> Result<RidgeQuery<'_, U, V, D>, ManifoldError> {
        ridge_candidate.query(&self.tds)
    }

    /// Revalidates a ridge candidate and returns a borrowed ridge view.
    ///
    /// # Errors
    ///
    /// Returns [`ManifoldError`] if any ridge vertex is stale, incidence
    /// bookkeeping cannot be traversed, or no D-simplex contains the candidate.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let ridges = tri.ridges().collect::<Result<Vec<_>, _>>()?;
    /// assert_eq!(ridges.len(), 3);
    /// for ridge in ridges {
    ///     let view = tri.ridge_view(&ridge)?;
    ///     assert_eq!(view.ridge_candidate(), &ridge);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn ridge_view(
        &self,
        ridge_candidate: &RidgeCandidate<D>,
    ) -> Result<RidgeView<'_, U, V, D>, ManifoldError> {
        ridge_candidate.view(&self.tds)
    }

    /// Returns an iterator over boundary (hull) facets in the triangulation.
    ///
    /// Boundary facets are one-sided facets not identified by closed periodic
    /// topology. This method computes the facet-to-simplices index internally
    /// for convenience.
    ///
    /// # Returns
    ///
    /// An iterator yielding `Result<FacetView, FacetError>` items for boundary
    /// facets only.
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
    /// #     Query(#[from] delaunay::query::QueryError),
    /// #     #[error(transparent)]
    /// #     Facet(#[from] delaunay::prelude::tds::FacetError),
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
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let boundary_count = dt
    ///     .as_triangulation()
    ///     .boundary_facets()?
    ///     .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))?;
    /// assert_eq!(boundary_count, 4); // All facets are on boundary
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`QueryError::TriangulationCorrupted`] if facet-incidence index
    /// construction detects invalid simplex or facet bookkeeping. The variant
    /// preserves the underlying [`TdsError`] so callers can inspect the
    /// structural failure. Returns [`QueryError::TopologyInvalid`] if
    /// topology-aware boundary classification detects a closed topology that
    /// cannot contain open boundary facets, or another manifold-boundary
    /// inconsistency.
    /// Individual iterator items return [`FacetError`]
    /// if a boundary facet handle cannot be reborrowed as a view.
    pub fn boundary_facets(&self) -> Result<BoundaryFacetsIter<'_, U, V, D>, QueryError> {
        let facet_index = self
            .tds
            .build_facet_to_simplices_index()
            .map_err(QueryError::from)?;
        let boundary_facet_handles =
            boundary_facet_handles_from_index(&facet_index, self.global_topology)
                .map_err(QueryError::from)?;
        BoundaryFacetsIter::try_new(&facet_index, boundary_facet_handles)
            .map_err(TdsError::from)
            .map_err(QueryError::from)
    }

    /// Returns an iterator over all unique edges in the triangulation.
    ///
    /// Edges are inferred from the vertex lists of each simplex; they are not stored explicitly.
    ///
    /// ## Allocation and iteration order
    ///
    /// This method allocates an internal set to deduplicate edges. The iteration order is
    /// not specified.
    ///
    /// If you need fast repeated topology queries against the same triangulation,
    /// prefer [`Triangulation::build_edge_index`](Self::build_edge_index) for
    /// edge-only traversal, or the lifetime-bound [`TriangulationAdjacency`]
    /// view returned by [`Triangulation::adjacency`](Self::adjacency) when a
    /// caller needs all topology query families.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use std::collections::HashSet;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Source(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// // A single 3D tetrahedron has 6 unique edges.
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt: DelaunayTriangulation<_, (), (), 3> =
    ///     DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    ///
    /// let edges: HashSet<_> = tri.edges().collect();
    /// assert_eq!(edges.len(), 6);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// The owned keys describe the topology at collection time. Payload changes
    /// do not invalidate them. Resolve them again after topology changes.
    pub fn edges(&self) -> impl Iterator<Item = EdgeKey<D>> + use<K, U, V, D> {
        self.collect_edges().into_iter()
    }

    /// Validates and returns an edge key for two live vertices.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeKeyError`] if the vertices are stale, have no edge, or
    /// identify several periodic lattice classes. Use [`Self::edge_key_from_simplex`]
    /// to select a particular occurrence.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((_simplex_key, simplex)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let edge = tri.edge_key(simplex.vertices()[0], simplex.vertices()[1])?;
    /// assert!(tri.edges().any(|candidate| candidate == edge));
    /// # Ok(())
    /// # }
    /// ```
    pub fn edge_key(&self, a: VertexKey, b: VertexKey) -> Result<EdgeKey<D>, EdgeKeyError> {
        EdgeKey::try_new(&self.tds, a, b)
    }

    /// Selects an edge by two local vertex slots of a stored simplex.
    ///
    /// This distinguishes parallel periodic edges with the same quotient endpoints.
    ///
    /// # Errors
    /// Returns [`EdgeKeyError`] for invalid slots, missing endpoints or invalid incidence.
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
    ///     let edge = tri.edge_key_from_simplex(key, [0, 1])?;
    ///     assert_eq!(edge.displacement(), [0, 0]);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn edge_key_from_simplex(
        &self,
        simplex_key: SimplexKey,
        vertices: [usize; 2],
    ) -> Result<EdgeKey<D>, EdgeKeyError> {
        EdgeKey::try_from_simplex(&self.tds, simplex_key, vertices)
    }

    /// Revalidates an edge key and returns a borrowed edge view.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeKeyError`] if the key is stale or the maintained incidence
    /// relation cannot prove a live edge star.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((_simplex_key, simplex)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let key = tri.edge_key(simplex.vertices()[0], simplex.vertices()[1])?;
    /// let view = tri.edge_view(key)?;
    /// assert_eq!(view.key(), key);
    /// # Ok(())
    /// # }
    /// ```
    pub fn edge_view(&self, edge: EdgeKey<D>) -> Result<EdgeView<'_, U, V, D>, EdgeKeyError> {
        edge.view(&self.tds)
    }

    /// Returns the number of unique edges in the triangulation.
    ///
    /// This is equivalent to `self.edges().count()`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Source(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// // A single 2D triangle has 3 unique edges.
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt: DelaunayTriangulation<_, (), (), 2> =
    ///     DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    ///
    /// assert_eq!(tri.number_of_edges(), 3);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn number_of_edges(&self) -> usize {
        self.collect_edges().len()
    }

    /// Returns an iterator over all simplices adjacent (incident) to a vertex.
    ///
    /// If `v` is not present in this triangulation, the iterator is empty.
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
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(tri.adjacent_simplices(v).count(), 1);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn adjacent_simplices(&self, v: VertexKey) -> impl Iterator<Item = SimplexKey> + '_ {
        self.tds.simplex_keys_containing_vertex(v)
    }

    /// Returns an iterator over all neighbors of a simplex.
    ///
    /// Boundary facets are omitted (only existing neighbors are yielded). If `c` is not
    /// present, the iterator is empty.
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
    /// for (key, _) in tri.simplices() {
    ///     assert_eq!(tri.simplex_neighbors(key).count(), 0);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn simplex_neighbors(&self, c: SimplexKey) -> impl Iterator<Item = SimplexKey> + '_ {
        self.tds
            .simplex(c)
            .and_then(Simplex::neighbors)
            .into_iter()
            .flat_map(IntoIterator::into_iter)
            .flatten()
            .filter(|&neighbor_key| self.tds.contains_simplex(neighbor_key))
    }

    /// Locates a point in this triangulation using the owner's kernel.
    ///
    /// This is the owner-bound counterpart to the low-level
    /// [`locate_in_tds`](crate::prelude::algorithms::locate) function. It keeps
    /// callers on the `Triangulation` API while preserving the same typed
    /// location result.
    ///
    /// Only Euclidean coordinate models are supported. Periodic owners require
    /// location in aligned covering-space charts and are rejected explicitly.
    ///
    /// # Errors
    ///
    /// Returns [`LocateError::UnsupportedTopology`] for non-Euclidean owners,
    /// or another [`LocateError`] if structural data or predicates fail.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::algorithms::{LocateError, LocateResult};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Locate(#[from] LocateError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let query = Point::try_from([0.2, 0.2])?;
    ///
    /// let location = dt.as_triangulation().locate(&query, None)?;
    /// std::assert_matches!(location, LocateResult::InsideSimplex(_));
    /// # Ok(())
    /// # }
    /// ```
    pub fn locate(
        &self,
        point: &Point<D>,
        hint: Option<SimplexKey>,
    ) -> Result<LocateResult, LocateError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        if !self.global_topology.is_euclidean() {
            return Err(LocateError::UnsupportedTopology {
                topology: self.topology_kind(),
            });
        }
        locate_in_tds(&self.tds, &self.kernel, point, hint)
    }

    /// Locates a point and returns facet-walk traversal statistics.
    ///
    /// Like [`Self::locate`], this supports only Euclidean coordinate models.
    ///
    /// # Errors
    ///
    /// Returns [`LocateError::UnsupportedTopology`] for non-Euclidean owners,
    /// or another [`LocateError`] if structural data or predicates fail.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::algorithms::LocateError;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Locate(#[from] LocateError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let query = Point::try_from([0.2, 0.2])?;
    ///
    /// let (_location, stats) = dt.as_triangulation().locate_with_stats(&query, None)?;
    /// assert!(!stats.fell_back_to_scan());
    /// # Ok(())
    /// # }
    /// ```
    pub fn locate_with_stats(
        &self,
        point: &Point<D>,
        hint: Option<SimplexKey>,
    ) -> Result<(LocateResult, LocateStats), LocateError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        if !self.global_topology.is_euclidean() {
            return Err(LocateError::UnsupportedTopology {
                topology: self.topology_kind(),
            });
        }
        locate_with_stats_in_tds(&self.tds, &self.kernel, point, hint)
    }

    /// Finds every conflict for `point`, checking that the start simplex is live.
    ///
    /// A full scan includes disconnected conflicts on non-Delaunay triangulations.
    ///
    /// The returned [`ConflictRegion`] retains this triangulation borrow and can
    /// parse its cavity boundary without a separate TDS argument.
    ///
    /// # Errors
    ///
    /// Returns [`ConflictError::UnsupportedTopology`] for non-Euclidean owners.
    /// Other [`ConflictError`] variants identify a stale start simplex,
    /// inconsistent structural data, or a failed predicate. Boundary extraction
    /// can fail separately when calling [`ConflictRegion::boundary`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::algorithms::{ConflictError, LocateError, LocateResult};
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Locate(#[from] LocateError),
    /// #     #[error(transparent)]
    /// #     Conflict(#[from] ConflictError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let query = Point::try_from([0.2, 0.2])?;
    ///
    /// if let LocateResult::InsideSimplex(start) = tri.locate(&query, None)? {
    ///     let conflict: ConflictRegion<'_, _, (), (), 2> = tri.find_conflict_region(&query, start)?;
    ///     assert!(!conflict.is_empty());
    ///     let boundary: CavityBoundary<'_, (), (), 2> = conflict.boundary()?;
    ///     assert_eq!(boundary.len(), 3);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn find_conflict_region(
        &self,
        point: &Point<D>,
        start_simplex: SimplexKey,
    ) -> Result<ConflictRegion<'_, K, U, V, D>, ConflictError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        if !self.global_topology().is_euclidean() {
            return Err(ConflictError::UnsupportedTopology {
                topology: self.global_topology().kind(),
            });
        }
        let simplex_keys =
            find_conflict_region_in_tds(&self.tds, &self.kernel, point, start_simplex)?;
        ConflictRegion::try_new(self, *point, start_simplex, simplex_keys)
    }

    /// Returns an iterator over all unique edges incident to a vertex.
    ///
    /// If `v` is not present in this triangulation, the iterator is empty.
    ///
    /// The owned keys describe the topology at collection time. Payload changes
    /// do not invalidate them. Resolve them again after topology changes.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(tri.incident_edges(v).count(), 2);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn incident_edges(
        &self,
        v: VertexKey,
    ) -> impl Iterator<Item = EdgeKey<D>> + use<K, U, V, D> {
        self.collect_incident_edges(v).into_iter()
    }

    /// Returns the number of unique edges incident to a vertex.
    ///
    /// If `v` is not present in this triangulation, returns 0.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(tri.number_of_incident_edges(v), 2);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn number_of_incident_edges(&self, v: VertexKey) -> usize {
        self.collect_incident_edges(v).len()
    }

    /// Returns a slice view of a simplex's vertex keys.
    ///
    /// This is a zero-allocation accessor that validates the simplex key and
    /// referenced vertex keys before lending the canonical slice.
    ///
    /// # Errors
    ///
    /// Returns [`TdsError`] if `c` does not identify a simplex in this
    /// triangulation, or if the simplex references a missing vertex key.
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
    ///     assert_eq!(tri.simplex_vertices(key)?.len(), 3);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn simplex_vertices(&self, c: SimplexKey) -> Result<&[VertexKey], TdsError> {
        self.tds.simplex_vertices(c)
    }

    /// Returns a slice view of a vertex's coordinates.
    ///
    /// This is a zero-allocation accessor. If `v` is not present, returns `None`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// for (v, _) in tri.vertices() {
    ///     assert_eq!(tri.vertex_coords(v).map(<[f64]>::len), Some(2));
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn vertex_coords(&self, v: VertexKey) -> Option<&[f64]> {
        self.tds
            .vertex(v)
            .map(|vertex| &vertex.point().coords()[..])
    }

    /// Builds a lifetime-bound adjacency view for fast repeated topology queries.
    ///
    /// The returned view owns the derived maps and keeps the source TDS
    /// immutably borrowed for its lifetime. Use this when all indexed queries
    /// are against the triangulation that built the view.
    ///
    /// # Errors
    ///
    /// Returns an error if the triangulation data structure is internally inconsistent
    /// (e.g., a simplex references a missing vertex key or a missing neighbor simplex key).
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
    pub fn adjacency(&self) -> Result<TriangulationAdjacency<'_, D>, TopologyIndexBuildError> {
        TriangulationAdjacency::try_from_tds(&self.tds, self.edge_capacity_hint())
    }

    /// Borrows the canonical vertex→simplices incidence relation.
    ///
    /// Use this for repeated adjacent-simplex queries without building derived
    /// edge or simplex-neighbor maps.
    ///
    /// The public [`Triangulation`] owner already carries the Levels 1–2 proof
    /// that includes this maintained relation. Explicit candidate, hydration,
    /// and corruption checks continue to use the TDS incidence validator at
    /// their publication boundary; constructing a borrowed view does not repeat
    /// that global audit.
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
    pub const fn incidence(&self) -> IncidenceView<'_> {
        IncidenceView::from_tds(&self.tds)
    }

    /// Builds only the derived vertex→edge index for this triangulation snapshot.
    ///
    /// Use this for repeated edge and incident-edge queries without deriving a
    /// simplex-neighbor map or validating canonical vertex→simplices incidence.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyIndexBuildError::MissingVertexKey`] if a simplex
    /// references a vertex key that is absent from vertex storage.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let edges = tri.build_edge_index()?;
    /// assert_eq!(edges.number_of_edges(), 3);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn build_edge_index(&self) -> Result<EdgeIndex<'_, D>, TopologyIndexBuildError> {
        EdgeIndex::try_from_tds(&self.tds, self.edge_capacity_hint())
    }

    /// Builds only the derived simplex→neighbor index for this triangulation snapshot.
    ///
    /// Use this for repeated simplex-neighbor queries without deriving edge maps
    /// or validating canonical vertex→simplices incidence.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyIndexBuildError::MissingNeighborSimplex`] if a simplex
    /// references a neighbor key that is absent from simplex storage.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let neighbors = tri.build_simplex_neighbor_index()?;
    /// for (simplex, _) in tri.simplices() {
    ///     assert_eq!(neighbors.number_of_simplex_neighbors(simplex), 0);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn build_simplex_neighbor_index(
        &self,
    ) -> Result<SimplexNeighborIndex<'_>, TopologyIndexBuildError> {
        SimplexNeighborIndex::try_from_tds(&self.tds)
    }

    /// Bounds initial edge-set reservation by both occurrences and vertex pairs.
    ///
    /// Shared edges can occur in many simplices, especially in higher dimensions.
    /// Include self-pairs because periodic quotient simplices may repeat a vertex
    /// key. This is only a reservation hint: insertion and validation are unchanged.
    #[must_use]
    fn edge_capacity_hint(&self) -> usize {
        let vertex_count = self.tds.number_of_vertices();
        let edges_per_simplex = (D + 1).saturating_mul(D) / 2;
        let occurrences = self
            .tds
            .number_of_simplices()
            .saturating_mul(edges_per_simplex);
        let vertex_pairs = vertex_count.saturating_mul(vertex_count.saturating_add(1)) / 2;
        occurrences.min(vertex_pairs)
    }

    #[must_use]
    fn collect_edges(&self) -> EdgeSet<D> {
        EdgeSet::from_tds(&self.tds, self.edge_capacity_hint())
    }

    #[must_use]
    fn collect_incident_edges(&self, v: VertexKey) -> FastHashSet<EdgeKey<D>> {
        let mut edges: FastHashSet<EdgeKey<D>> = FastHashSet::default();

        for simplex_key in self.adjacent_simplices(v) {
            let Some(simplex) = self.tds.simplex(simplex_key) else {
                continue;
            };

            for i in 0..simplex.number_of_vertices() {
                for j in i + 1..simplex.number_of_vertices() {
                    if simplex.vertices()[i] == v || simplex.vertices()[j] == v {
                        edges.insert(EdgeKey::from_simplex_slots(simplex, i, j));
                    }
                }
            }
        }

        edges
    }
}

/// Builds one topology ridge candidate from a simplex after omitting two vertices.
fn ridge_candidate_from_simplex_vertices<const D: usize>(
    simplex_key: SimplexKey,
    vertices: &[VertexKey],
    offsets: Option<&[[i8; D]]>,
    periodic: bool,
    omit_a: usize,
    omit_b: usize,
) -> Result<RidgeCandidate<D>, QueryError> {
    if periodic || offsets.is_some() {
        if let Some(offsets) = offsets
            && offsets.len() != vertices.len()
        {
            return Err(QueryError::InvalidRidgeCandidate {
                simplex_key,
                source: RidgeCandidateError::OffsetCount {
                    vertices: vertices.len(),
                    offsets: offsets.len(),
                },
            });
        }
        let images: LiftedVertexBuffer = vertices
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != omit_a && *index != omit_b)
            .map(|(i, &key)| {
                let offset = offsets.map_or([0; D], |values| values[i]);
                lifted_vertex_id(key, offset.into_iter().map(i16::from))
            })
            .collect();
        return RidgeCandidate::try_from_images(&images).map_err(|source| {
            QueryError::InvalidRidgeCandidate {
                simplex_key,
                source,
            }
        });
    }
    let mut ridge_vertices = VertexKeyBuffer::with_capacity(D.saturating_sub(1));
    for (index, &vertex_key) in vertices.iter().enumerate() {
        if index != omit_a && index != omit_b {
            ridge_vertices.push(vertex_key);
        }
    }

    RidgeCandidate::try_from_vertices(ridge_vertices).map_err(|source| {
        QueryError::InvalidRidgeCandidate {
            simplex_key,
            source,
        }
    })
}

/// Streams simplex-local Pachner ridge handles for one simplex.
fn ridge_handles_for_simplex(
    simplex_key: SimplexKey,
    vertex_count: usize,
) -> impl Iterator<Item = Result<RidgeHandle, QueryError>> {
    (0..vertex_count).flat_map(move |omit_a| {
        ((omit_a + 1)..vertex_count).map(move |omit_b| {
            let omit_a =
                u8::try_from(omit_a).map_err(|_| QueryError::RidgeIndexCapacityExceeded {
                    simplex_key,
                    original_index: omit_a,
                    vertex_count,
                })?;
            let omit_b =
                u8::try_from(omit_b).map_err(|_| QueryError::RidgeIndexCapacityExceeded {
                    simplex_key,
                    original_index: omit_b,
                    vertex_count,
                })?;
            Ok(RidgeHandle::from_validated(simplex_key, omit_a, omit_b))
        })
    })
}

impl<K, U, V> Triangulation<K, U, V, 2> {
    /// Returns one simplex-local facet handle for an interior 2D edge.
    ///
    /// In 2D, a cell is a triangle and each cell facet is an edge. This query
    /// maps a live interior [`EdgeKey`] to one of the two incident
    /// [`FacetHandle`] values that can be passed to 2D local-edit APIs such as
    /// Pachner k=2 flips.
    ///
    /// Edges that do not have exactly two incident 2D facets return `Ok(None)`.
    /// In a valid 2D PL-manifold this means a boundary edge, but callers working
    /// with deliberately invalid low-level topology can inspect the exact
    /// multiplicity with [`Self::try_incident_facets_to_edge_2d`]. Stale edge
    /// keys and keys that no longer identify a live edge return the
    /// [`EdgeKeyError`] produced while parsing the edge. Use
    /// [`Self::try_incident_facets_to_edge_2d`] when callers need to distinguish
    /// boundary edges from interior edges by multiplicity.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeKeyError`] if `edge` is stale, no longer identifies a live
    /// edge, or exposes inconsistent maintained incidence metadata in this
    /// triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::EdgeKey;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Edge(#[from] delaunay::prelude::tds::EdgeKeyError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((_simplex_key, simplex)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let boundary_edge = tri.edge_key(simplex.vertices()[0], simplex.vertices()[1])?;
    /// assert!(tri.try_interior_facet_for_edge_2d(boundary_edge)?.is_none());
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_interior_facet_for_edge_2d(
        &self,
        edge: EdgeKey<2>,
    ) -> Result<Option<FacetHandle>, EdgeKeyError> {
        let edge_view = edge.view(&self.tds)?;
        let facets = Self::collect_incident_facets_to_edge_2d(&edge_view);
        Ok((facets.len() == 2).then(|| facets[0]))
    }

    /// Returns the simplex-local facet handles incident to a 2D edge.
    ///
    /// In a valid 2D triangulation, this yields one handle for a boundary edge
    /// and two handles for an interior edge. Stale edge keys and keys that no
    /// longer identify a live edge return the [`EdgeKeyError`] produced while
    /// parsing the edge.
    ///
    /// The query is computed from the current TDS vertex→simplices incidence
    /// relation, so it reflects local topology mutations without requiring a
    /// public mutable cache.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeKeyError`] if `edge` is stale, no longer identifies a live
    /// edge, or exposes inconsistent maintained incidence metadata in this
    /// triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::{construction::*, query::*};
    /// use delaunay::prelude::tds::EdgeKey;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Edge(#[from] delaunay::prelude::tds::EdgeKeyError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let Some((_simplex_key, simplex)) = tri.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let boundary_edge = tri.edge_key(simplex.vertices()[0], simplex.vertices()[1])?;
    /// assert_eq!(tri.try_incident_facets_to_edge_2d(boundary_edge)?.count(), 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// The returned handles are owned snapshots of the original topology.
    pub fn try_incident_facets_to_edge_2d(
        &self,
        edge: EdgeKey<2>,
    ) -> Result<impl Iterator<Item = FacetHandle> + use<K, U, V>, EdgeKeyError> {
        let edge_view = edge.view(&self.tds)?;
        Ok(Self::collect_incident_facets_to_edge_2d(&edge_view).into_iter())
    }

    /// Builds the edge-to-facet answer from a parsed live edge star without storing a cache.
    ///
    /// Public callers reach this helper only after [`EdgeKey::view`] has proven
    /// that the detached key is a live edge in this TDS, so the collector stays
    /// infallible and preserves parse failures at the public query boundary.
    fn collect_incident_facets_to_edge_2d(
        edge_view: &EdgeView<'_, U, V, 2>,
    ) -> SmallBuffer<FacetHandle, 2> {
        let mut facets = SmallBuffer::new();

        for &simplex_key in edge_view.incident_simplices() {
            let simplex = edge_view
                .tds()
                .simplex(simplex_key)
                .expect("validated EdgeView contains only live incident simplices");
            for [i, j] in edge_view.key().slots_in(simplex) {
                let facet_index = usize_to_u8(3 - i - j, 3).expect("triangle slot fits in u8");
                facets.push(FacetHandle::from_validated(simplex_key, facet_index));
            }
        }

        facets
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::algorithms::locate::LocateFallbackReason;
    use crate::core::tds::{Tds, TdsBuilder};
    use crate::core::test_support::tds_with_triangle_vertices;
    use crate::delaunay_model::DelaunayTriangulation;
    use crate::geometry::kernel::{FastKernel, RobustKernel};
    use crate::query::extract_edge_set;
    #[cfg(feature = "diagnostics")]
    use crate::tests::capture_trace;
    use crate::topology::traits::topological_space::{GlobalTopology, ToroidalConstructionMode};
    use crate::triangulation::builder::TriangulationBuilder;
    use crate::triangulation::construction::build_initial_simplex;
    use crate::triangulation::pachner::{PachnerMove, PachnerMoves};
    use crate::vertex;

    use slotmap::KeyData;

    use std::assert_matches;
    use std::collections::HashSet;
    use std::iter::once;
    use std::thread;

    fn check_periodic_grid_round_trip(shift: i8) {
        let (mut tds, keys) = Tds::periodic_grid_t2_for_test(false);
        // Translate one whole triangle. Its relative offsets, and therefore
        // its lifted edge identities, must remain unchanged.
        let other = tds
            .simplices()
            .find(|(_, simplex)| simplex.vertices() == [keys[0], keys[4], keys[1]])
            .unwrap()
            .0;
        tds.simplex_mut(other)
            .unwrap()
            .set_periodic_vertex_offsets(vec![[shift, 0]; 3])
            .unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let mut tri = TriangulationBuilder::new(tds, RobustKernel::new())
            .global_topology(topology)
            .build()
            .unwrap();
        let before: HashSet<_> = tri.edges().collect();
        // Adjacent strips have the same key triples in different lifts.
        // Exercise both an interior diagonal and one crossing both seams.
        for ([a, b, c], offsets) in [
            ([keys[0], keys[3], keys[4]], [[0; 2]; 3]),
            ([keys[5], keys[2], keys[0]], [[0, 0], [1, 0], [1, 1]]),
        ] {
            let (mut key, _) = tri
                .simplices()
                .find(|(_, simplex)| {
                    simplex.vertices() == [a, b, c]
                        && simplex.periodic_vertex_offsets() == Some(offsets.as_slice())
                })
                .unwrap();
            for opposite in [b, a] {
                let simplex = tri.simplex(key).unwrap();
                let slot = simplex
                    .vertices()
                    .iter()
                    .position(|&v| v == opposite)
                    .unwrap();
                let facet = tri.facet_handle(key, u8::try_from(slot).unwrap()).unwrap();
                let info = tri
                    .propose_pachner(PachnerMove::K2 { facet })
                    .unwrap()
                    .attempt_on(&mut tri)
                    .unwrap();
                tri.validate().unwrap();
                assert_eq!(tri.edges().count(), 18);
                if opposite == b {
                    let after: HashSet<_> = tri.edges().collect();
                    assert_eq!(after.symmetric_difference(&before).count(), 2);
                    key = *info
                        .new_simplices
                        .iter()
                        .find(|&&k| tri.simplex(k).unwrap().contains_vertex(a))
                        .unwrap();
                }
            }
            assert_eq!(tri.edges().collect::<HashSet<_>>(), before);
        }
    }

    fn disconnected_conflict_fixture() -> Triangulation<RobustKernel<f64>, (), (), 2> {
        let vertices = [
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
            vertex![-1.0, 0.0].unwrap(),
            vertex![-0.5, -0.0625].unwrap(),
        ];
        let tds: Tds<(), (), 2> =
            TdsBuilder::new(&vertices, &[vec![0, 1, 2], vec![0, 2, 3], vec![0, 3, 4]])
                .build()
                .unwrap();
        TriangulationBuilder::new(tds, RobustKernel::new())
            .canonicalizing()
            .build()
            .unwrap()
    }

    #[test]
    fn barycenter_survives_cancellation_in_every_cyclic_order() {
        let m = 2.0_f64.powi(55);
        let mut vertices = [
            vertex!([m, m]).unwrap(),
            vertex!([2.625, 3.375]).unwrap(),
            vertex!([-m, -m]).unwrap(),
        ];
        for _ in 0..3 {
            let tds = TdsBuilder::new(&vertices, &[vec![0, 1, 2]])
                .build()
                .unwrap();
            let tri = TriangulationBuilder::new(tds, RobustKernel::new())
                .canonicalizing()
                .build()
                .unwrap();
            let key = tri.simplices().next().unwrap().0;
            let center = tri.simplex_barycenter(key).unwrap();
            assert_eq!(
                center.coords().map(f64::to_bits),
                [0.875, 1.125].map(f64::to_bits)
            );
            vertices.rotate_left(1);
        }
    }

    #[test]
    fn periodic_ridge_rejects_missing_offsets_and_repeated_images() {
        let (tds, key) = Tds::periodic_one_vertex_t3_for_test();
        let simplex = tds.simplex_keys().next().unwrap();
        let query = |offsets: &[[i8; 3]]| {
            ridge_candidate_from_simplex_vertices(simplex, &[key; 4], Some(offsets), true, 2, 3)
        };
        assert_matches!(
            query(&[[0; 3]; 3]),
            Err(QueryError::InvalidRidgeCandidate {
                simplex_key, source: RidgeCandidateError::OffsetCount { vertices: 4, offsets: 3 }
            }) if simplex_key == simplex
        );
        assert_matches!(
            query(&[[0; 3]; 4]),
            Err(QueryError::InvalidRidgeCandidate {
                simplex_key, source: RidgeCandidateError::DuplicateVertex { vertex_key }
            }) if simplex_key == simplex && vertex_key == key
        );
    }

    #[test]
    fn one_vertex_t3_distinguishes_all_seven_lifted_ridges() {
        let (tds, vertex_key) = Tds::periodic_one_vertex_t3_for_test();
        // All seven edge directions share the same two bare endpoint keys.
        let tri = Triangulation::new_with_tds(FastKernel::<f64>::new(), tds);
        let ridges = tri.ridges().collect::<Result<Vec<_>, _>>().unwrap();
        assert_eq!(ridges.len(), 7);
        for ridge in ridges {
            assert_eq!(ridge.as_slice(), &[vertex_key; 2]);
            let images = ridge.lifted_vertices().unwrap();
            assert_ne!(images[0], images[1]);
            let query = tri.ridge_query(&ridge).unwrap();
            let links = query.links().unwrap();
            assert_eq!(links.len(), 1);
            assert_eq!(links[0].lifted_ridge_vertices(), images);
            assert_eq!(links[0].incident_simplices(), query.incident_simplices());
        }
    }

    #[test]
    fn periodic_grid_diagonal_flip_round_trip_preserves_lifted_edges() {
        for shift in [0, i8::MIN] {
            check_periodic_grid_round_trip(shift);
        }
    }

    #[test]
    fn periodic_traversal_grid_has_eighteen_distinct_edges_and_stars() {
        let (tds, _) = Tds::periodic_grid_t2_for_test(false);
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let tri = TriangulationBuilder::new(tds, RobustKernel::new())
            .global_topology(topology)
            .build()
            .unwrap();
        let edges: HashSet<_> = tri.edges().collect();
        assert_eq!(edges.len(), 18);
        let pairs = extract_edge_set(&tri).unwrap();
        // Six distinct endpoint UUIDs give at most 15 unordered pairs.
        assert!(pairs.len() <= 15 && pairs.len() < edges.len());
        assert_eq!(tri.number_of_vertices(), 6);
        assert_eq!(tri.number_of_simplices(), 12);
        let index = tri.build_edge_index().unwrap();
        assert_eq!(index.edges().collect::<HashSet<_>>(), edges);
        for edge in edges {
            assert_eq!(tri.edge_view(edge).unwrap().incident_simplices().len(), 2);
            assert_eq!(tri.try_incident_facets_to_edge_2d(edge).unwrap().count(), 2);
        }
    }

    #[test]
    fn periodic_traversal_mixed_offset_storage_preserves_grid_edges() {
        let (mut tds, _) = Tds::periodic_grid_t2_for_test(false);
        let simplex_keys: Vec<_> = tds.simplex_keys().collect();
        for simplex_key in simplex_keys {
            let simplex = tds.simplex_mut(simplex_key).unwrap();
            if simplex
                .periodic_vertex_offsets()
                .unwrap()
                .iter()
                .all(|offset| *offset == [0; 2])
            {
                // Absence denotes exactly the same zero-offset chart. The
                // later seam simplices still require full lattice identities.
                simplex.periodic_vertex_offsets = None;
            }
        }
        assert!(
            tds.simplices()
                .next()
                .unwrap()
                .1
                .periodic_vertex_offsets()
                .is_none()
        );
        assert!(
            tds.simplices()
                .any(|(_, simplex)| simplex.periodic_vertex_offsets().is_some())
        );
        // Public persistence reconstructs the same mixed representation and
        // must accept the same mathematical quotient before owner refinement.
        let encoded = serde_json::to_string(&tds).unwrap();
        let tds: Tds<(), (), 2> = serde_json::from_str(&encoded).unwrap();
        assert_eq!(
            tds.simplices()
                .filter(|(_, simplex)| simplex.periodic_vertex_offsets().is_none())
                .count(),
            4
        );
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let tri = TriangulationBuilder::new(tds, RobustKernel::new())
            .global_topology(topology)
            .build()
            .unwrap();
        tri.validate_realization().unwrap();
        let edges: HashSet<_> = tri.edges().collect();
        let ridges = tri.ridges().collect::<Result<Vec<_>, _>>().unwrap();
        assert_eq!(ridges.len(), 6);
        assert!(ridges.iter().all(|ridge| ridge.lifted_vertices().is_some()));
        // The 2-by-3 grid has six horizontal, six vertical and six diagonal
        // quotient edges. Bare endpoint pairs collapse parallel seam edges.
        assert_eq!(edges.len(), 18);
        let endpoint_pairs: HashSet<_> = edges.iter().map(|edge| edge.endpoints()).collect();
        assert!(endpoint_pairs.len() < edges.len());
        let index = tri.build_edge_index().unwrap();
        assert_eq!(index.number_of_edges(), 18);
        assert_eq!(index.edges().collect::<HashSet<_>>(), edges);
        for edge in edges {
            assert_eq!(tri.edge_view(edge).unwrap().incident_simplices().len(), 2);
            assert_eq!(tri.try_incident_facets_to_edge_2d(edge).unwrap().count(), 2);
        }
    }

    #[test]
    fn periodic_traversal_conflict_region_rejects_periodic_owner() {
        let (tds, _) = Tds::periodic_grid_t2_for_test(false);
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let tri = TriangulationBuilder::new(tds, RobustKernel::new())
            .global_topology(topology)
            .build()
            .unwrap();
        let seam = tri
            .simplices()
            .find(|(_, simplex)| {
                simplex
                    .periodic_vertex_offsets()
                    .unwrap()
                    .iter()
                    .flatten()
                    .any(|&offset| offset != 0)
            })
            .unwrap()
            .0;
        assert!(matches!(
            tri.find_conflict_region(&Point::try_new([0.25, 0.5]).unwrap(), seam),
            Err(ConflictError::UnsupportedTopology { .. })
        ));
    }

    #[test]
    fn generic_conflict_search_includes_disconnected_components() {
        let tri = disconnected_conflict_fixture();
        let keys: Vec<_> = tri.simplices().map(|(key, _)| key).collect();
        let query = Point::try_new([0.25, 0.25]).unwrap();
        let missing = SimplexKey::from(KeyData::from_ffi(u64::MAX));
        assert!(matches!(
            tri.find_conflict_region(&query, missing),
            Err(ConflictError::InvalidStartSimplex { simplex_key }) if simplex_key == missing
        ));
        // Powers in ABC, ACD, ADE are -3/8, +1/8, -39/64.
        let region = tri.find_conflict_region(&query, keys[0]).unwrap();
        let found: Vec<_> = region
            .simplices
            .iter()
            .map(ConflictSimplexView::key)
            .collect();
        assert_eq!(found, [keys[0], keys[2]]);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn number_of_missed_simplices_counts_disconnected_conflict() {
        let tri = disconnected_conflict_fixture();
        let start = tri.simplices().next().unwrap().0;
        let query = Point::try_new([0.25, 0.25]).unwrap();
        let region = tri.find_conflict_region(&query, start).unwrap();
        let (count, output) = capture_trace("delaunay::verify::conflict", Level::TRACE, || {
            region.number_of_missed_simplices().unwrap()
        });
        assert_eq!(count, 1);
        assert!(output.contains("reachable=false"), "{output}");
        assert!(output.contains("omitted=0"), "{output}");
    }

    #[test]
    fn locate_nonconvex_disk_from_every_hint() {
        let vertices = [
            vertex!([0.0, 0.0]).unwrap(), // A
            vertex!([2.0, 0.0]).unwrap(), // B
            vertex!([2.0, 1.0]).unwrap(), // C
            vertex!([1.0, 1.0]).unwrap(), // D
            vertex!([1.0, 2.0]).unwrap(), // E
            vertex!([0.0, 2.0]).unwrap(), // F
        ];
        let simplices = [vec![0, 1, 3], vec![1, 2, 3], vec![0, 3, 5], vec![3, 4, 5]];
        let tds: Tds<(), (), 2> = TdsBuilder::new(&vertices, &simplices).build().unwrap();
        let tri = TriangulationBuilder::new(tds, RobustKernel::new())
            .canonicalizing()
            .build()
            .unwrap();
        tri.validate_realization().unwrap();
        let simplex_with_vertices = |indices: [usize; 3]| {
            tri.simplices()
                .find(|(_, simplex)| {
                    indices.iter().all(|&index| {
                        simplex.vertices().iter().any(|&key| {
                            tri.tds.vertex(key).unwrap().uuid() == vertices[index].uuid()
                        })
                    })
                })
                .map(|(key, _)| key)
                .unwrap()
        };
        let containing = simplex_with_vertices([1, 2, 3]);
        let misleading_hint = simplex_with_vertices([3, 4, 5]);
        // Strict barycentric weights in BCD are (1/4, 1/2, 1/4).
        let inside = Point::try_new([1.75, 0.75]).unwrap();
        let hints = once(None).chain(tri.simplices().map(|(key, _)| Some(key)));
        for hint in hints {
            let expected = LocateResult::InsideSimplex(containing);
            assert_eq!(tri.locate(&inside, hint).unwrap(), expected);
            let (located, stats) = tri.locate_with_stats(&inside, hint).unwrap();
            assert_eq!(located, expected);
            if hint == Some(misleading_hint) {
                assert_eq!(
                    stats.fallback.unwrap().reason,
                    LocateFallbackReason::BoundaryReached
                );
            }
            // The notch is within the convex hull but outside the realized disk.
            for coords in [[1.5, 1.5], [3.0, 3.0]] {
                let outside = Point::try_new(coords).unwrap();
                assert_eq!(tri.locate(&outside, hint).unwrap(), LocateResult::Outside);
                assert_eq!(
                    tri.locate_with_stats(&outside, hint).unwrap().0,
                    LocateResult::Outside
                );
            }
        }
    }

    #[test]
    fn simplex_barycenter_rejects_periodic_offsets_under_euclidean_topology() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let simplex_key = tds.simplex_keys().next().unwrap();
        tds.simplex_mut(simplex_key)
            .unwrap()
            .set_periodic_vertex_offsets(vec![[0, 0], [0, 0], [1, 0]])
            .unwrap();
        let triangulation =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        assert_matches!(
            triangulation.simplex_barycenter(simplex_key),
            Err(SimplexBarycenterError::PeriodicOffsetsUnsupported {
                simplex_key: rejected_key,
            }) if rejected_key == simplex_key
        );
    }

    /// Builds two D-simplices sharing one facet so split topology indexes can be
    /// tested without depending on Delaunay construction tie-breaking.
    fn split_topology_fixture<const D: usize>() -> Triangulation<FastKernel<f64>, (), (), D> {
        let mut tds = Tds::empty();
        let mut shared_vertex_keys = Vec::with_capacity(D);
        for point_idx in 0..D {
            let mut coords = [0.0; D];
            if point_idx > 0 {
                coords[point_idx - 1] = 1.0;
            }
            let vertex_key = tds
                .insert_vertex_with_mapping(vertex!(coords).unwrap())
                .unwrap();
            shared_vertex_keys.push(vertex_key);
        }

        let mut positive_apex = [0.2; D];
        positive_apex[D - 1] = 1.0;
        let positive_apex_key = tds
            .insert_vertex_with_mapping(vertex!(positive_apex).unwrap())
            .unwrap();

        let mut negative_apex = [0.2; D];
        negative_apex[D - 1] = -1.0;
        let negative_apex_key = tds
            .insert_vertex_with_mapping(vertex!(negative_apex).unwrap())
            .unwrap();

        let mut positive_simplex_vertices = shared_vertex_keys.clone();
        positive_simplex_vertices.push(positive_apex_key);
        let positive_simplex_key = tds
            .insert_simplex_with_mapping(Simplex::try_new(positive_simplex_vertices).unwrap())
            .unwrap();

        let mut negative_simplex_vertices = shared_vertex_keys;
        negative_simplex_vertices.push(negative_apex_key);
        let negative_simplex_key = tds
            .insert_simplex_with_mapping(Simplex::try_new(negative_simplex_vertices).unwrap())
            .unwrap();

        let mut neighbors = vec![None; D + 1];
        neighbors[D] = Some(negative_simplex_key);
        tds.set_neighbors_by_key(positive_simplex_key, &neighbors)
            .unwrap();
        let mut neighbors = vec![None; D + 1];
        neighbors[D] = Some(positive_simplex_key);
        tds.set_neighbors_by_key(negative_simplex_key, &neighbors)
            .unwrap();

        Triangulation::new_with_tds(FastKernel::new(), tds)
    }

    /// Builds an invalid 2D complex with three triangles sharing the same edge.
    fn overshared_edge_fixture_2d() -> (
        Triangulation<FastKernel<f64>, (), (), 2>,
        VertexKey,
        VertexKey,
    ) {
        let (mut tds, [left_endpoint, right_endpoint, upper_apex]) = tds_with_triangle_vertices();
        let lower_apex = tds
            .insert_vertex_with_mapping(vertex!([0.0, -1.0]).unwrap())
            .unwrap();
        let extra_apex = tds
            .insert_vertex_with_mapping(vertex!([0.5, 0.5]).unwrap())
            .unwrap();

        for apex in [upper_apex, lower_apex, extra_apex] {
            tds.insert_simplex_with_prechecked_topology(
                Simplex::try_new(vec![left_endpoint, right_endpoint, apex]).unwrap(),
            )
            .unwrap();
        }

        (
            Triangulation::new_with_tds(FastKernel::new(), tds),
            left_endpoint,
            right_endpoint,
        )
    }

    /// Returns the edge count for two D-simplices sharing one facet.
    const fn expected_split_topology_fixture_edges<const D: usize>() -> usize {
        D * (D + 3) / 2
    }

    /// Finds one shared-facet vertex in the split topology fixture.
    fn shared_fixture_vertex<const D: usize>(
        tri: &Triangulation<FastKernel<f64>, (), (), D>,
    ) -> VertexKey {
        fixture_vertex_by_coords(tri, [0.0; D])
    }

    /// Finds one fixture vertex by exact coordinates chosen by the deterministic helper.
    fn fixture_vertex_by_coords<const D: usize>(
        tri: &Triangulation<FastKernel<f64>, (), (), D>,
        coords: [f64; D],
    ) -> VertexKey {
        tri.vertices()
            .find_map(|(vk, _)| (tri.vertex_coords(vk)? == coords).then_some(vk))
            .unwrap()
    }

    /// Checks that each returned 2D facet handle resolves to the queried edge.
    fn assert_facet_handles_match_edge_2d(
        tri: &Triangulation<FastKernel<f64>, (), (), 2>,
        edge: EdgeKey<2>,
        facets: impl IntoIterator<Item = FacetHandle>,
    ) {
        let (v0, v1) = edge.endpoints();

        for facet in facets {
            let view = facet
                .view(&tri.tds)
                .expect("edge-to-facet query should return live facet handles");
            let facet_index = usize::from(facet.facet_index());
            let mut facet_vertices = view
                .simplex()
                .vertices()
                .iter()
                .enumerate()
                .filter_map(|(index, &vertex_key)| (index != facet_index).then_some(vertex_key));

            assert_matches!(
                (
                    facet_vertices.next(),
                    facet_vertices.next(),
                    facet_vertices.next()
                ),
                (Some(a), Some(b), None) if (a == v0 && b == v1) || (a == v1 && b == v0),
                "facet {facet:?} should describe queried edge {edge:?}"
            );
        }
    }

    /// Basic accessor tests across dimensions.
    macro_rules! test_basic_accessors {
        ($dim:expr, [$($simplex_coords:expr),+ $(,)?]) => {
            pastey::paste! {
                #[test]
                fn [<test_basic_accessors_ $dim d>]() {
                    let empty: Triangulation<FastKernel<f64>, (), (), $dim> =
                        Triangulation::new_empty(FastKernel::new());
                    assert_eq!(empty.number_of_vertices(), 0);
                    assert_eq!(empty.number_of_simplices(), 0);
                    assert_eq!(empty.dim(), -1);
                    assert_eq!(empty.simplices().count(), 0);
                    assert_eq!(empty.vertices().count(), 0);
                    assert_eq!(
                        empty
                            .facets()
                            .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))
                            .unwrap(),
                        0
                    );
                    assert_eq!(
                        empty
                            .boundary_facets()
                            .unwrap()
                            .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))
                            .unwrap(),
                        0
                    );
                    assert_eq!(
                        empty
                            .ridges()
                            .try_fold(0_usize, |count, ridge| ridge.map(|_| count + 1))
                            .unwrap(),
                        0
                    );
                    assert_eq!(
                        empty
                            .ridge_handles()
                            .try_fold(0_usize, |count, ridge| ridge.map(|_| count + 1))
                            .unwrap(),
                        0
                    );

                    let vertices = vec![
                        $(vertex!($simplex_coords).unwrap()),+
                    ];
                    let expected_vertex_count = vertices.len();
                    let expected_ridge_count = if $dim >= 2 {
                        expected_vertex_count * (expected_vertex_count - 1) / 2
                    } else {
                        0
                    };
                    let expected_ridge_handle_count = if $dim >= 3 {
                        expected_ridge_count
                    } else {
                        0
                    };

                    let tds =
                        crate::triangulation::construction::build_initial_simplex::<(), (), $dim>(&vertices)
                            .unwrap();
                    let tri = Triangulation::<FastKernel<f64>, (), (), $dim>::new_with_tds(
                        FastKernel::new(),
                        tds,
                    );

                    assert_eq!(tri.number_of_vertices(), expected_vertex_count);
                    assert_eq!(tri.number_of_simplices(), 1);
                    assert_eq!(tri.dim(), $dim as i32);
                    assert_eq!(tri.simplices().count(), 1);
                    assert_eq!(tri.vertices().count(), expected_vertex_count);
                    assert_eq!(
                        tri.facets()
                            .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))
                            .unwrap(),
                        expected_vertex_count
                    );
                    assert_eq!(
                        tri.boundary_facets()
                            .unwrap()
                            .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))
                            .unwrap(),
                        expected_vertex_count
                    );
                    assert_eq!(
                        tri.ridges()
                            .try_fold(0_usize, |count, ridge| ridge.map(|_| count + 1))
                            .unwrap(),
                        expected_ridge_count
                    );
                    assert_eq!(
                        tri.ridge_handles()
                            .try_fold(0_usize, |count, ridge| ridge.map(|_| count + 1))
                            .unwrap(),
                        expected_ridge_handle_count
                    );
                }
            }
        };
    }

    test_basic_accessors!(2, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    test_basic_accessors!(
        3,
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ]
    );
    test_basic_accessors!(
        4,
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ]
    );
    test_basic_accessors!(
        5,
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0]
        ]
    );

    #[test]
    fn test_boundary_facets_reports_corrupted_facet_map() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let (simplex_key, _) = tds.simplices().next().unwrap();
        let first_vertex = tds.simplex(simplex_key).unwrap().vertices()[0];

        {
            let simplex = tds.simplex_mut(simplex_key).unwrap();
            while simplex.number_of_vertices() <= usize::from(u8::MAX) + 1 {
                simplex.push_vertex_key(first_vertex);
            }
        }

        let tri = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);

        match tri.boundary_facets() {
            Ok(_) => panic!("corrupted facet map should return a query error"),
            Err(QueryError::TriangulationCorrupted { source })
                if matches!(*source, TdsError::IndexOutOfBounds { .. }) => {}
            Err(err) => panic!("expected index-out-of-bounds query error, got {err:?}"),
        }
    }

    #[test]
    fn query_error_preserves_tds_provenance_from_manifold_error() {
        let source = TdsError::InconsistentDataStructure {
            message: "facet incidence".to_string(),
        };

        assert_matches!(
            QueryError::from(ManifoldError::Tds { source }),
            QueryError::TriangulationCorrupted { source }
                if matches!(
                    source.as_ref(),
                    TdsError::InconsistentDataStructure { message }
                        if message == "facet incidence"
                )
        );
    }

    #[test]
    fn topology_edges_triangle_2d() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        let dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let tri = dt.as_triangulation();

        assert_eq!(tri.number_of_simplices(), 1);
        assert_eq!(tri.number_of_vertices(), 3);
        assert_eq!(tri.number_of_edges(), 3);

        let edges: HashSet<_> = tri.edges().collect();
        assert_eq!(edges.len(), 3);

        let edge_index = tri.build_edge_index().unwrap();
        let indexed_edges: HashSet<_> = edge_index.edges().collect();
        assert_eq!(indexed_edges, edges);
        assert_eq!(edge_index.number_of_edges(), 3);

        assert!(edges.iter().all(|edge| {
            let (a, b) = edge.endpoints();
            a != b && tri.vertex_coords(a).is_some() && tri.vertex_coords(b).is_some()
        }));
    }

    #[test]
    fn edge_to_facet_queries_classify_2d_boundary_and_interior_edges() {
        let tri = split_topology_fixture::<2>();
        let shared_left = fixture_vertex_by_coords(&tri, [0.0, 0.0]);
        let shared_right = fixture_vertex_by_coords(&tri, [1.0, 0.0]);
        let positive_apex = fixture_vertex_by_coords(&tri, [0.2, 1.0]);

        let interior_edge = EdgeKey::try_new(&tri.tds, shared_left, shared_right).unwrap();
        let incident_facets: HashSet<_> = tri
            .try_incident_facets_to_edge_2d(interior_edge)
            .unwrap()
            .collect();
        let interior_facet = tri
            .try_interior_facet_for_edge_2d(interior_edge)
            .unwrap()
            .expect("shared edge should be interior");

        assert_eq!(incident_facets.len(), 2);
        assert!(incident_facets.contains(&interior_facet));
        assert_facet_handles_match_edge_2d(&tri, interior_edge, incident_facets.iter().copied());
        assert_facet_handles_match_edge_2d(&tri, interior_edge, [interior_facet]);

        let boundary_edge = EdgeKey::try_new(&tri.tds, shared_left, positive_apex).unwrap();
        let boundary_facets: Vec<_> = tri
            .try_incident_facets_to_edge_2d(boundary_edge)
            .unwrap()
            .collect();
        assert_eq!(boundary_facets.len(), 1);
        assert_facet_handles_match_edge_2d(&tri, boundary_edge, boundary_facets);
        assert!(
            tri.try_interior_facet_for_edge_2d(boundary_edge)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn edge_to_facet_queries_expose_non_manifold_2d_multiplicity() {
        let (tri, a, b) = overshared_edge_fixture_2d();
        let overshared_edge = EdgeKey::try_new(&tri.tds, a, b).unwrap();

        let incident_facets: Vec<_> = tri
            .try_incident_facets_to_edge_2d(overshared_edge)
            .unwrap()
            .collect();

        assert_eq!(incident_facets.len(), 3);
        assert_facet_handles_match_edge_2d(&tri, overshared_edge, incident_facets);
        assert!(
            tri.try_interior_facet_for_edge_2d(overshared_edge)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn edge_to_facet_query_preserves_incidence_parse_errors() {
        let mut tri = split_topology_fixture::<2>();
        let shared_left = fixture_vertex_by_coords(&tri, [0.0, 0.0]);
        let shared_right = fixture_vertex_by_coords(&tri, [1.0, 0.0]);
        let edge = EdgeKey::try_new(&tri.tds, shared_left, shared_right).unwrap();
        let (first, _) = edge.endpoints();

        tri.tds.clear_vertex_incidence_for_test(first);

        match tri.try_incident_facets_to_edge_2d(edge) {
            Err(EdgeKeyError::MissingVertexIncidence { vertex_key, .. }) if vertex_key == first => {
            }
            Err(err) => panic!("expected missing vertex incidence for {first:?}, got {err:?}"),
            Ok(_) => panic!("expected missing vertex incidence for {first:?}, got facets"),
        }
        assert_matches!(
            tri.try_interior_facet_for_edge_2d(edge),
            Err(EdgeKeyError::MissingVertexIncidence { vertex_key, .. })
                if vertex_key == first
        );
    }

    #[test]
    fn edge_queries_bound_reservation_across_dimensions() {
        fn assert_reservation<const D: usize>() {
            let tri = split_topology_fixture::<D>();
            let vertices = tri.number_of_vertices();
            let occurrences = tri.number_of_simplices() * D * (D + 1) / 2;
            let vertex_pairs = vertices * (vertices + 1) / 2;
            let reference: FastHashSet<EdgeKey<D>> =
                fast_hash_set_with_capacity(occurrences.min(vertex_pairs));
            let edges = tri.collect_edges();

            assert_eq!(edges.len(), expected_split_topology_fixture_edges::<D>());
            assert_eq!(edges.capacity(), reference.capacity());
            assert_eq!(tri.edge_capacity_hint(), occurrences.min(vertex_pairs));
        }

        assert_reservation::<2>();
        assert_reservation::<3>();
        assert_reservation::<4>();
        assert_reservation::<5>();

        let empty = Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(
            FastKernel::new(),
            Tds::empty(),
        );
        assert_eq!(empty.edge_capacity_hint(), 0);
        assert_eq!(empty.collect_edges().capacity(), 0);
    }

    #[test]
    fn edge_queries_match_split_simplex_combinatorics() {
        fn assert_edges<const D: usize>() {
            let tri = split_topology_fixture::<D>();
            let vertices: Vec<_> = tri.vertices().map(|(key, _)| key).collect();
            let mut positive = [0.2; D];
            positive[D - 1] = 1.0;
            let mut negative = [0.2; D];
            negative[D - 1] = -1.0;
            let apices = [
                fixture_vertex_by_coords(&tri, positive),
                fixture_vertex_by_coords(&tri, negative),
            ];
            // Two simplices glued along a facet contain every vertex pair
            // except the two opposite apices, independently of local ordering.
            let mut expected = HashSet::new();
            for (i, &a) in vertices.iter().enumerate() {
                for &b in &vertices[i + 1..] {
                    if !(apices.contains(&a) && apices.contains(&b)) {
                        expected.insert(EdgeKey::from_validated_endpoints(a, b));
                    }
                }
            }
            assert_eq!(expected.len(), D * (D + 3) / 2);
            let mut iter = tri.edges();
            assert_eq!(iter.size_hint(), (expected.len(), Some(expected.len())));
            let first = iter.next().unwrap();
            let remaining = expected.len() - 1;
            assert_eq!(iter.size_hint(), (remaining, Some(remaining)));
            let mut actual: HashSet<_> = iter.collect();
            actual.insert(first);
            assert_eq!(actual, expected);
            let index = tri.build_edge_index().unwrap();
            assert_eq!(index.edges().collect::<HashSet<_>>(), expected);
            for edge in expected {
                let (a, b) = edge.endpoints();
                let star_size = if apices.contains(&a) || apices.contains(&b) {
                    1
                } else {
                    2
                };
                assert_eq!(edge.displacement(), [0; D]);
                assert_eq!(
                    tri.edge_view(edge).unwrap().incident_simplices().len(),
                    star_size
                );
                assert!(index.incident_edges(a).any(|candidate| candidate == edge));
                assert!(index.incident_edges(b).any(|candidate| candidate == edge));
            }
        }

        assert_edges::<2>();
        assert_edges::<3>();
        assert_edges::<4>();
        assert_edges::<5>();
    }

    #[test]
    fn topology_edges_and_incident_edges_double_tetrahedron_3d() {
        let vertices = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 2.0, 0.0]).unwrap(),
            vertex!([1.0, 0.7, 1.5]).unwrap(),
            vertex!([1.0, 0.7, -1.5]).unwrap(),
        ];

        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let tri = dt.as_triangulation();

        assert_eq!(tri.number_of_simplices(), 2);
        assert_eq!(tri.number_of_vertices(), 5);
        assert_eq!(tri.number_of_edges(), 9);

        let base_vertex_key = tri
            .vertices()
            .find_map(|(vk, _)| (tri.vertex_coords(vk)? == [0.0, 0.0, 0.0]).then_some(vk))
            .unwrap();
        assert_eq!(tri.number_of_incident_edges(base_vertex_key), 4);

        let incidence = tri.incidence();
        let edge_index = tri.build_edge_index().unwrap();
        let neighbor_index = tri.build_simplex_neighbor_index().unwrap();
        assert_eq!(edge_index.number_of_edges(), 9);
        assert_eq!(tri.adjacent_simplices(base_vertex_key).count(), 2);
        assert_eq!(incidence.adjacent_simplices(base_vertex_key).count(), 2);
        assert_eq!(incidence.number_of_adjacent_simplices(base_vertex_key), 2);
        assert_eq!(edge_index.incident_edges(base_vertex_key).count(), 4);
        assert_eq!(edge_index.number_of_incident_edges(base_vertex_key), 4);

        let apex_vertex_key = tri
            .vertices()
            .find_map(|(vk, _)| (tri.vertex_coords(vk)? == [1.0, 0.7, 1.5]).then_some(vk))
            .unwrap();
        assert_eq!(tri.number_of_incident_edges(apex_vertex_key), 3);
        assert_eq!(incidence.adjacent_simplices(apex_vertex_key).count(), 1);
        assert_eq!(incidence.number_of_adjacent_simplices(apex_vertex_key), 1);

        for (simplex_key, _) in tri.simplices() {
            assert_eq!(neighbor_index.simplex_neighbors(simplex_key).count(), 1);
            assert_eq!(neighbor_index.number_of_simplex_neighbors(simplex_key), 1);
        }
    }

    fn assert_split_topology_indexes_cover_independent_query_families<const D: usize>() {
        let tri = split_topology_fixture::<D>();
        let base_vertex_key = shared_fixture_vertex(&tri);
        let expected_edges = expected_split_topology_fixture_edges::<D>();

        let incidence = tri.incidence();
        assert_eq!(incidence.number_of_adjacent_simplices(base_vertex_key), 2);
        assert_eq!(incidence.adjacent_simplices(base_vertex_key).count(), 2);

        let edge_index = tri.build_edge_index().unwrap();
        assert_eq!(edge_index.number_of_edges(), expected_edges);
        assert_eq!(edge_index.number_of_incident_edges(base_vertex_key), D + 1);
        assert_eq!(
            edge_index.edges().collect::<HashSet<_>>().len(),
            expected_edges
        );

        let neighbor_index = tri.build_simplex_neighbor_index().unwrap();
        for (simplex_key, _) in tri.simplices() {
            assert_eq!(neighbor_index.number_of_simplex_neighbors(simplex_key), 1);
            assert_eq!(neighbor_index.simplex_neighbors(simplex_key).count(), 1);
        }
    }

    #[test]
    fn topology_queries_missing_keys_are_empty_or_none() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let tri = dt.as_triangulation();
        let incidence = tri.incidence();
        let edge_index = tri.build_edge_index().unwrap();
        let neighbor_index = tri.build_simplex_neighbor_index().unwrap();

        let missing_vertex_key = VertexKey::default();
        assert_eq!(tri.adjacent_simplices(missing_vertex_key).count(), 0);
        assert_eq!(incidence.adjacent_simplices(missing_vertex_key).count(), 0);
        assert_eq!(
            incidence.number_of_adjacent_simplices(missing_vertex_key),
            0
        );
        assert_eq!(tri.incident_edges(missing_vertex_key).count(), 0);
        assert_eq!(edge_index.incident_edges(missing_vertex_key).count(), 0);
        assert_eq!(tri.number_of_incident_edges(missing_vertex_key), 0);
        assert_eq!(edge_index.number_of_incident_edges(missing_vertex_key), 0);
        assert!(tri.vertex_coords(missing_vertex_key).is_none());

        let missing_simplex_key = SimplexKey::default();
        assert_eq!(tri.simplex_neighbors(missing_simplex_key).count(), 0);
        assert_eq!(
            neighbor_index
                .simplex_neighbors(missing_simplex_key)
                .count(),
            0
        );
        assert_eq!(
            neighbor_index.number_of_simplex_neighbors(missing_simplex_key),
            0
        );
        assert_matches!(
            tri.simplex_vertices(missing_simplex_key),
            Err(TdsError::SimplexNotFound { .. })
        );
    }

    #[test]
    fn topology_geometry_accessors_round_trip() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        let dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let tri = dt.as_triangulation();

        let vertex_key = tri
            .vertices()
            .find_map(|(vk, _)| (tri.vertex_coords(vk)? == [1.0, 0.0]).then_some(vk))
            .unwrap();
        assert_eq!(tri.vertex_coords(vertex_key).unwrap(), [1.0, 0.0]);

        let simplex_key = tri.simplices().next().unwrap().0;
        let simplex_vertices = tri.simplex_vertices(simplex_key).unwrap();
        assert_eq!(simplex_vertices.len(), 3);
        assert!(simplex_vertices.contains(&vertex_key));
    }

    fn assert_split_topology_indexes_basic_invariants<const D: usize>() {
        let tri = split_topology_fixture::<D>();
        let incidence = tri.incidence();
        let edge_index = tri.build_edge_index().unwrap();
        let neighbor_index = tri.build_simplex_neighbor_index().unwrap();

        let simplex_keys: Vec<_> = tri.simplices().map(|(ck, _)| ck).collect();
        assert_eq!(simplex_keys.len(), 2);
        for &simplex_key in &simplex_keys {
            let mut neighbors = neighbor_index.simplex_neighbors(simplex_key);
            let other = neighbors.next().unwrap();
            assert!(neighbors.next().is_none());
            assert!(simplex_keys.contains(&other));
            assert_ne!(other, simplex_key);
        }

        for (vertex_key, _) in tri.vertices() {
            assert!(incidence.number_of_adjacent_simplices(vertex_key) > 0);
            assert!(edge_index.number_of_incident_edges(vertex_key) > 0);
            assert!(edge_index.incident_edges(vertex_key).all(
                |edge| matches!(edge.endpoints(), (a, b) if a == vertex_key || b == vertex_key)
            ));
        }
    }

    fn assert_split_topology_indexes_match_direct_queries<const D: usize>() {
        let tri = split_topology_fixture::<D>();
        let incidence = tri.incidence();
        let edge_index = tri.build_edge_index().unwrap();
        let neighbor_index = tri.build_simplex_neighbor_index().unwrap();

        let idx_edges: HashSet<_> = edge_index.edges().collect();
        let direct_edges: HashSet<_> = tri.edges().collect();
        assert_eq!(idx_edges, direct_edges);
        assert_eq!(edge_index.number_of_edges(), tri.number_of_edges());

        let vertex_key = tri.vertices().next().unwrap().0;
        let idx_adj: HashSet<_> = incidence.adjacent_simplices(vertex_key).collect();
        let direct_adj: HashSet<_> = tri.adjacent_simplices(vertex_key).collect();
        assert_eq!(idx_adj, direct_adj);
        assert_eq!(
            incidence.number_of_adjacent_simplices(vertex_key),
            direct_adj.len()
        );

        let simplex_key = tri.simplices().next().unwrap().0;
        let direct_neighbors: Vec<_> = tri.simplex_neighbors(simplex_key).collect();
        assert_eq!(
            neighbor_index.simplex_neighbors(simplex_key).count(),
            direct_neighbors.len()
        );
        assert_eq!(
            neighbor_index.number_of_simplex_neighbors(simplex_key),
            direct_neighbors.len()
        );

        let idx_incident: HashSet<_> = edge_index.incident_edges(vertex_key).collect();
        let direct_incident: HashSet<_> = tri.incident_edges(vertex_key).collect();
        assert_eq!(idx_incident, direct_incident);
        assert_eq!(
            edge_index.number_of_incident_edges(vertex_key),
            direct_incident.len()
        );
    }

    fn assert_triangulation_adjacency_view_methods_match_direct_queries<const D: usize>() {
        let tri = split_topology_fixture::<D>();
        let adjacency = tri.adjacency().unwrap();

        let view_edges: HashSet<_> = adjacency.edges().collect();
        let direct_edges: HashSet<_> = tri.edges().collect();
        assert_eq!(view_edges, direct_edges);
        assert_eq!(adjacency.number_of_edges(), direct_edges.len());

        let vertex_key = tri.vertices().next().unwrap().0;
        let view_adjacent: HashSet<_> = adjacency.adjacent_simplices(vertex_key).collect();
        let direct_adjacent: HashSet<_> = tri.adjacent_simplices(vertex_key).collect();
        assert_eq!(view_adjacent, direct_adjacent);
        assert_eq!(
            adjacency.number_of_adjacent_simplices(vertex_key),
            direct_adjacent.len()
        );

        let view_incident: HashSet<_> = adjacency.incident_edges(vertex_key).collect();
        let direct_incident: HashSet<_> = tri.incident_edges(vertex_key).collect();
        assert_eq!(view_incident, direct_incident);
        assert_eq!(
            adjacency.number_of_incident_edges(vertex_key),
            direct_incident.len()
        );

        let simplex_key = tri.simplices().next().unwrap().0;
        let view_neighbors: HashSet<_> = adjacency.simplex_neighbors(simplex_key).collect();
        let direct_neighbors: HashSet<_> = tri.simplex_neighbors(simplex_key).collect();
        assert_eq!(view_neighbors, direct_neighbors);
        assert_eq!(
            adjacency.number_of_simplex_neighbors(simplex_key),
            direct_neighbors.len()
        );
    }

    macro_rules! gen_split_topology_index_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<split_topology_indexes_cover_independent_query_families_ $dim d>]() {
                    assert_split_topology_indexes_cover_independent_query_families::<$dim>();
                }

                #[test]
                fn [<split_topology_indexes_basic_invariants_ $dim d>]() {
                    assert_split_topology_indexes_basic_invariants::<$dim>();
                }

                #[test]
                fn [<split_topology_indexes_match_direct_queries_ $dim d>]() {
                    assert_split_topology_indexes_match_direct_queries::<$dim>();
                }

                #[test]
                fn [<triangulation_adjacency_view_methods_match_direct_queries_ $dim d>]() {
                    assert_triangulation_adjacency_view_methods_match_direct_queries::<$dim>();
                }
            }
        };
    }

    gen_split_topology_index_tests!(2);
    gen_split_topology_index_tests!(3);
    gen_split_topology_index_tests!(4);
    gen_split_topology_index_tests!(5);

    #[test]
    fn explicit_incidence_validation_rejects_stale_test_fixture() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        let vertex_key = tri.tds.vertex_keys().next().unwrap();

        tri.tds.clear_vertex_incidence_for_test(vertex_key);

        assert_matches!(
            tri.tds.validate_vertex_to_simplices_index(),
            Err(TdsError::VertexIncidenceCountMismatch {
                actual: 2,
                expected: 3,
            })
        );
    }

    #[test]
    fn scoped_neighbor_readers_share_a_generation_until_the_next_edit() {
        let mut tds = split_topology_fixture::<3>().into_tds();
        let generation = tds.generation();
        let (a, b) = {
            let mut keys = tds.simplex_keys();
            (keys.next().unwrap(), keys.next().unwrap())
        };
        thread::scope(|scope| {
            let owner = &tds;
            let index = SimplexNeighborIndex::try_from_tds(owner).unwrap();
            for (key, neighbor) in [(a, b), (b, a)] {
                let neighbors = index.simplex_neighbors(key);
                scope.spawn(move || {
                    assert_eq!(owner.generation(), generation);
                    assert!(neighbors.eq([neighbor]));
                });
            }
        });

        assert_eq!(tds.remove_simplices_by_keys(&[b]).unwrap(), 1);
        assert_ne!(tds.generation(), generation);
        let index = SimplexNeighborIndex::try_from_tds(&tds).unwrap();
        assert_eq!(index.number_of_simplex_neighbors(a), 0);
        tds.validate().unwrap();
    }

    #[test]
    fn neighbor_iterators_outlive_indexes_and_preserve_repeated_t2_neighbors() {
        let (tds, _) = Tds::periodic_one_vertex_t2_for_test();
        let tri = Triangulation::new_with_tds(FastKernel::<f64>::new(), tds);
        let mut keys = tri.simplices().map(|(key, _)| key);
        let first = keys.next().unwrap();
        let other = keys.next().unwrap();
        // All three edges of the first triangle lead to the other triangle.
        let (split, combined) = {
            let index = tri.build_simplex_neighbor_index().unwrap();
            let adjacency = tri.adjacency().unwrap();
            assert_eq!(index.number_of_simplex_neighbors(first), 3);
            assert_eq!(adjacency.number_of_simplex_neighbors(first), 3);
            (
                index.simplex_neighbors(first),
                adjacency.simplex_neighbors(first),
            )
        };
        assert!(split.eq([other; 3]));
        assert!(combined.eq([other; 3]));
    }

    #[test]
    fn simplex_neighbor_index_errors_on_missing_neighbor_simplex() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        let simplex_key = tri.tds.simplex_keys().next().unwrap();

        let mut missing_neighbor = SimplexKey::default();
        if tri.tds.contains_simplex(missing_neighbor) {
            missing_neighbor = SimplexKey::from(KeyData::from_ffi(u64::MAX));
        }
        assert!(!tri.tds.contains_simplex(missing_neighbor));

        tri.tds
            .simplex_mut(simplex_key)
            .unwrap()
            .set_neighbors_from_keys([Some(missing_neighbor), None, None])
            .unwrap();

        match tri.build_simplex_neighbor_index() {
            Err(TopologyIndexBuildError::MissingNeighborSimplex {
                simplex_key: err_simplex_key,
                neighbor_key,
            }) => {
                assert_eq!(err_simplex_key, simplex_key);
                assert_eq!(neighbor_key, missing_neighbor);
            }
            other => panic!("Expected MissingNeighborSimplex, got {other:?}"),
        }
    }

    #[test]
    fn simplex_neighbors_filters_missing_neighbor_simplex() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        let simplex_key = tri.tds.simplex_keys().next().unwrap();
        let missing_neighbor = SimplexKey::from(KeyData::from_ffi(u64::MAX));
        assert!(!tri.tds.contains_simplex(missing_neighbor));

        tri.tds
            .simplex_mut(simplex_key)
            .unwrap()
            .set_neighbors_from_keys([Some(missing_neighbor), None, None])
            .unwrap();

        assert_eq!(tri.simplex_neighbors(simplex_key).count(), 0);
    }

    #[test]
    fn edge_index_errors_on_missing_vertex_key() {
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let mut tri =
            Triangulation::<FastKernel<f64>, (), (), 2>::new_with_tds(FastKernel::new(), tds);
        let simplex_key = tri.tds.simplex_keys().next().unwrap();
        let existing_vertices = tri.tds.simplex(simplex_key).unwrap().vertices().to_vec();

        let mut missing_vertex = VertexKey::default();
        if tri.tds.contains_vertex_key(missing_vertex) {
            missing_vertex = VertexKey::from(KeyData::from_ffi(u64::MAX));
        }
        assert!(!tri.tds.contains_vertex_key(missing_vertex));

        {
            let simplex = tri.tds.simplex_mut(simplex_key).unwrap();
            simplex.clear_vertex_keys();
            simplex.push_vertex_key(existing_vertices[0]);
            simplex.push_vertex_key(existing_vertices[1]);
            simplex.push_vertex_key(missing_vertex);
        }

        match tri.build_edge_index() {
            Err(TopologyIndexBuildError::MissingVertexKey {
                simplex_key: err_simplex_key,
                vertex_key,
            }) => {
                assert_eq!(err_simplex_key, simplex_key);
                assert_eq!(vertex_key, missing_vertex);
            }
            other => panic!("Expected MissingVertexKey, got {other:?}"),
        }
    }

    #[test]
    fn topology_queries_on_two_tet_triangulation() {
        let vertices = [
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
            vertex!([1.0, 1.0, 1.0]).unwrap(),
        ];
        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let tri = dt.as_triangulation();

        let edge_count = tri.number_of_edges();
        let edges_collected: HashSet<_> = tri.edges().collect();
        assert_eq!(edges_collected.len(), edge_count);
        assert!(edge_count >= 6);

        assert!(tri.facets().next().transpose().unwrap().is_some());
        assert!(
            tri.boundary_facets()
                .unwrap()
                .next()
                .transpose()
                .unwrap()
                .is_some()
        );

        let (simplex_key, _) = tri.simplices().next().unwrap();
        let simplex_vertices = tri.simplex_vertices(simplex_key).unwrap();
        assert_eq!(simplex_vertices.len(), 4);
        for &vertex_key in simplex_vertices {
            let coords = tri.vertex_coords(vertex_key).unwrap();
            assert_eq!(coords.len(), 3);
        }

        assert_matches!(
            tri.simplex_vertices(SimplexKey::from(KeyData::from_ffi(0xDEAD))),
            Err(TdsError::SimplexNotFound { .. })
        );
        assert!(
            tri.vertex_coords(VertexKey::from(KeyData::from_ffi(0xBEEF)))
                .is_none()
        );

        let vertex_key = tri.vertices().next().unwrap().0;
        assert!(tri.adjacent_simplices(vertex_key).next().is_some());
        assert!(tri.simplex_neighbors(simplex_key).next().is_some());

        let incident_edges: Vec<_> = tri.incident_edges(vertex_key).collect();
        assert_ne!(incident_edges.as_slice(), []);
        assert_eq!(
            tri.number_of_incident_edges(vertex_key),
            incident_edges.len()
        );
    }
}
