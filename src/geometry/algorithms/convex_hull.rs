//! Owned convex-hull snapshots for d-dimensional triangulations.
//!
//! [`ConvexHull::try_from_triangulation`] is a parsing boundary: it copies the
//! boundary geometry and vertex payloads out of the source triangulation,
//! verifies that every stored facet is nondegenerate and supports every source
//! vertex, and publishes a [`ConvexHull`] only after those checks succeed. A
//! published hull is therefore self-contained; it neither stores runtime-local
//! TDS handles nor needs the source triangulation for later queries.
//!
//! # Examples
//!
//! ```rust
//! use delaunay::prelude::construction::{DelaunayTriangulationBuilder, vertex};
//! use delaunay::prelude::query::{ConvexHull, Point};
//!
//! # #[derive(Debug, thiserror::Error)]
//! # enum ExampleError {
//! #     #[error(transparent)]
//! #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
//! #     #[error(transparent)]
//! #     HullConstruction(#[from] delaunay::prelude::query::ConvexHullConstructionError),
//! #     #[error(transparent)]
//! #     HullQuery(#[from] delaunay::prelude::query::ConvexHullQueryError),
//! #     #[error(transparent)]
//! #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
//! # }
//! # fn main() -> Result<(), ExampleError> {
//! let vertices = [
//!     vertex![0.0, 0.0, 0.0]?,
//!     vertex![1.0, 0.0, 0.0]?,
//!     vertex![0.0, 1.0, 0.0]?,
//!     vertex![0.0, 0.0, 1.0]?,
//! ];
//! let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
//! let hull = ConvexHull::try_from_triangulation(dt.as_triangulation())?;
//! let outside = Point::try_from([2.0, 2.0, 2.0])?;
//!
//! assert!(hull.is_point_outside(&outside)?);
//! assert_eq!(hull.facets().count(), 4);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

use core::array::from_fn;
use la_stack::rational_dot;
use thiserror::Error;
use uuid::Uuid;

use crate::core::collections::{
    Entry, FastHashMap, FastHashSet, MAX_PRACTICAL_DIMENSION_SIZE, SmallBuffer,
};
use crate::core::facet::FacetError;
use crate::core::util::stable_facet_identifier_from_vertex_uuids;
use crate::core::vertex::Vertex;
use crate::geometry::matrix::{BigRational, ExactF64Conversion, Interval, LaError, LaVector};
use crate::geometry::point::Point;
use crate::geometry::predicates::{Orientation, simplex_orientation};
use crate::geometry::traits::coordinate::CoordinateConversionError;
use crate::triangulation::Triangulation;
use crate::triangulation::query::QueryError;

/// Reasons that a triangulation cannot define a convex hull.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ConvexHullInsufficientDataReason {
    /// The triangulation contains no vertices.
    #[error("triangulation contains no vertices")]
    NoVertices,
    /// The triangulation contains vertices but no simplices.
    #[error("triangulation contains no simplices")]
    NoSimplices,
    /// The triangulation has no boundary facets, as for a closed topology.
    #[error("triangulation contains no boundary facets")]
    NoBoundaryFacets,
}

/// Errors returned while parsing a triangulation boundary into a convex hull.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum ConvexHullConstructionError {
    /// The topology-aware boundary query failed.
    #[error("failed to extract boundary facets from triangulation: {source}")]
    BoundaryFacetExtractionFailed {
        /// Underlying boundary-query error.
        #[source]
        source: Box<QueryError>,
    },
    /// The source does not contain enough structure to define a hull.
    #[error("insufficient data for convex hull construction: {reason}")]
    InsufficientData {
        /// Typed reason that construction cannot proceed.
        #[source]
        reason: ConvexHullInsufficientDataReason,
    },
    /// A boundary facet did not parse as a D-vertex facet.
    #[error("boundary facet {facet_index} is invalid: {source}")]
    InvalidFacet {
        /// Zero-based boundary-facet index.
        facet_index: usize,
        /// Underlying facet error.
        #[source]
        source: FacetError,
    },
    /// A boundary facet repeats one vertex identity.
    #[error("boundary facet {facet_index} repeats vertex {vertex_uuid}")]
    DuplicateFacetVertex {
        /// Zero-based boundary-facet index.
        facet_index: usize,
        /// Repeated stable vertex identity.
        vertex_uuid: Uuid,
    },
    /// Two boundary records describe the same canonical facet.
    #[error("boundary contains duplicate facet key {facet_key:016x}")]
    DuplicateFacet {
        /// Canonical facet identifier.
        facet_key: u64,
    },
    /// One stable vertex identity resolved to conflicting point coordinates.
    #[error("vertex {vertex_uuid} resolved to conflicting point coordinates")]
    ConflictingVertexIdentity {
        /// Conflicting stable vertex identity.
        vertex_uuid: Uuid,
    },
    /// Predicate setup failed while certifying a boundary facet.
    #[error("orientation failed while certifying boundary facet {facet_index}: {source}")]
    FacetOrientation {
        /// Zero-based boundary-facet index.
        facet_index: usize,
        /// Underlying coordinate conversion error.
        #[source]
        source: CoordinateConversionError,
    },
    /// A facet and its containing simplex have degenerate orientation.
    #[error("boundary facet {facet_index} has a degenerate inside witness")]
    DegenerateFacet {
        /// Zero-based boundary-facet index.
        facet_index: usize,
    },
    /// A source vertex lies outside one proposed supporting facet.
    #[error(
        "boundary facet {facet_index} is not supporting: vertex {vertex_uuid} lies on side \
         {vertex_side:?}, opposite the certified inside side {inside_side:?}"
    )]
    NonConvexBoundary {
        /// Zero-based boundary-facet index.
        facet_index: usize,
        /// Source vertex that disproves convexity.
        vertex_uuid: Uuid,
        /// Certified side containing the source simplex interior.
        inside_side: Orientation,
        /// Side containing `vertex_uuid`.
        vertex_side: Orientation,
    },
    /// The exact facet mean could not be represented as a coordinate.
    #[error("failed to compute boundary facet {facet_index} centroid: {source}")]
    FacetCentroid {
        /// Zero-based boundary-facet index.
        facet_index: usize,
        /// Underlying coordinate conversion error.
        #[source]
        source: CoordinateConversionError,
    },
}

/// Errors returned by geometric queries on an already certified hull.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum ConvexHullQueryError {
    /// A query-to-centroid displacement or distance is not representable.
    #[error("distance failed while querying boundary facet {facet_index}: {source}")]
    FacetDistance {
        /// Zero-based boundary-facet index.
        facet_index: usize,
        /// Underlying vector construction or norm failure.
        #[source]
        source: LaError,
    },
    /// Predicate setup failed for a query point and hull facet.
    #[error("orientation failed while querying boundary facet {facet_index}: {source}")]
    FacetOrientation {
        /// Zero-based boundary-facet index.
        facet_index: usize,
        /// Underlying coordinate conversion error.
        #[source]
        source: CoordinateConversionError,
    },
}

/// An owned vertex in a convex-hull snapshot.
///
/// The snapshot deliberately omits the source TDS incident-simplex key because
/// that runtime-local handle would be meaningless after the source is mutated or
/// dropped.
///
/// Read these vertices through [`ConvexHullFacetView::vertices`]. Match
/// [`Self::uuid`] against the source if you need to look up other metadata.
#[derive(Clone, Copy, Debug)]
pub struct ConvexHullVertex<U, const D: usize> {
    point: Point<D>,
    uuid: Uuid,
    data: Option<U>,
}

impl<U, const D: usize> ConvexHullVertex<U, D> {
    /// Returns the stable identity copied from the source vertex.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHullVertex;
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    ///
    /// let source = vertex![1.0, 2.0; data = 42]?;
    /// let snapshot = ConvexHullVertex::from(&source);
    /// assert_eq!(snapshot.uuid(), source.uuid());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn uuid(&self) -> Uuid {
        self.uuid
    }

    /// Returns the copied point.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHullVertex;
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    ///
    /// let source = vertex![1.0, 2.0; data = 42]?;
    /// let snapshot = ConvexHullVertex::from(&source);
    /// assert_eq!(snapshot.point(), source.point());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn point(&self) -> &Point<D> {
        &self.point
    }

    /// Returns the copied optional payload.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHullVertex;
    /// use delaunay::prelude::construction::{DelaunayError, vertex};
    ///
    /// let source = vertex![1.0, 2.0; data = 42]?;
    /// let snapshot = ConvexHullVertex::from(&source);
    /// assert_eq!(snapshot.data(), Some(&42));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn data(&self) -> Option<&U> {
        self.data.as_ref()
    }
}

impl<U: Clone, const D: usize> From<&Vertex<U, D>> for ConvexHullVertex<U, D> {
    fn from(vertex: &Vertex<U, D>) -> Self {
        Self {
            point: *vertex.point(),
            uuid: vertex.uuid(),
            data: vertex.data().cloned(),
        }
    }
}

#[derive(Clone, Debug)]
struct StoredConvexHullFacet<const D: usize> {
    key: u64,
    vertex_indices: [usize; D],
    inside_side: Orientation,
    centroid: [f64; D],
}

#[derive(Debug)]
struct ConvexHullDraft<U, const D: usize> {
    vertices: Vec<ConvexHullVertex<U, D>>,
    facets: Vec<StoredConvexHullFacet<D>>,
}

/// A borrowed facet view over a self-contained [`ConvexHull`].
///
/// Use [`ConvexHull::facet`] to borrow one facet or [`ConvexHull::facets`]
/// to visit them all. [`Self::vertices`] borrows the snapshot's vertices.
#[derive(Debug)]
pub struct ConvexHullFacetView<'hull, U, const D: usize> {
    index: usize,
    facet: &'hull StoredConvexHullFacet<D>,
    vertices: &'hull [ConvexHullVertex<U, D>],
}

impl<U, const D: usize> Clone for ConvexHullFacetView<'_, U, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<U, const D: usize> Copy for ConvexHullFacetView<'_, U, D> {}

impl<'hull, U, const D: usize> ConvexHullFacetView<'hull, U, D> {
    /// Returns this facet's zero-based index in the hull.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// assert!(hull.is_ok_and(|h| h.facet(1).is_some_and(|face| face.index() == 1)));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Returns a hash of the facet's sorted vertex UUIDs.
    ///
    /// Reordering the vertices leaves this identifier unchanged. Compare the
    /// UUIDs themselves when a hash collision would affect correctness.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// assert!(hull.is_ok_and(|h| h.facets().all(|face| {
    ///     h.facet(face.index()).is_some_and(|same| same.key() == face.key())
    /// })));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn key(&self) -> u64 {
        self.facet.key
    }

    /// Iterates over the facet's owned snapshot vertices.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// assert!(hull.is_ok_and(|h| h.facets().all(|face| {
    ///     face.vertices().all(|v| vertices.iter().any(|source| source.uuid() == v.uuid()))
    /// })));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn vertices(self) -> impl ExactSizeIterator<Item = &'hull ConvexHullVertex<U, D>> + 'hull {
        self.facet
            .vertex_indices
            .iter()
            .map(move |&vertex_index| &self.vertices[vertex_index])
    }

    /// Tests whether this facet is visible from `point`.
    ///
    /// Visibility requires strictly opposite exact orientation signs for the
    /// query and the hull interior. There is no distance tolerance.
    ///
    /// A point on the supporting hyperplane cannot see this facet, even
    /// beyond the facet itself. For example, (2, 0) is collinear with the
    /// edge from (0, 0) to (1, 0) but outside the triangle completed by (0, 1).
    /// Use [`ConvexHull::is_point_outside`] to test the whole hull.
    ///
    /// # Errors
    ///
    /// Returns [`ConvexHullQueryError::FacetOrientation`] if exact predicate
    /// setup cannot represent the supplied coordinates.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayTriangulationBuilder, DelaunayTriangulationConstructionError, vertex,
    /// };
    /// use delaunay::prelude::geometry::{CoordinateConversionError, Point};
    /// use delaunay::prelude::query::{
    ///     ConvexHull, ConvexHullConstructionError, ConvexHullQueryError,
    /// };
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     HullConstruction(#[from] ConvexHullConstructionError),
    /// #     #[error(transparent)]
    /// #     HullQuery(#[from] ConvexHullQueryError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let hull = ConvexHull::try_from_triangulation(triangulation.as_triangulation())?;
    /// let point = Point::try_from([2.0, 0.0])?;
    /// assert!(hull.is_point_outside(&point)?);
    /// let mut supporting_edges = 0;
    /// for facet in hull.facets() {
    ///     if facet.vertices().all(|v| v.point().coords()[1] == 0.0) {
    ///         assert!(!facet.is_visible_from_point(&point)?);
    ///         supporting_edges += 1;
    ///     }
    /// }
    /// assert_eq!(supporting_edges, 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn is_visible_from_point(&self, point: &Point<D>) -> Result<bool, ConvexHullQueryError> {
        let mut points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> = self
            .facet
            .vertex_indices
            .iter()
            .map(|&vertex_index| *self.vertices[vertex_index].point())
            .collect();
        points.push(*point);
        let query_side = simplex_orientation(&points).map_err(|source| {
            ConvexHullQueryError::FacetOrientation {
                facet_index: self.index,
                source,
            }
        })?;

        Ok(self.facet.inside_side.is_opposite(query_side))
    }
}

/// A certified, immutable, and self-contained convex-hull snapshot.
///
/// Construction copies only hull vertices, their stable identities and payloads,
/// and the geometric evidence needed by visibility queries. It does not retain
/// source `SimplexKey`, `VertexKey`, or `FacetHandle` values. Consequently the
/// hull remains usable after the source triangulation is changed or dropped.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::query::ConvexHull;
/// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
///
/// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let snapshot = ConvexHull::try_from_triangulation(dt.as_triangulation());
/// drop(dt);
/// assert!(snapshot.is_ok_and(|h| h.facets().len() == 3));
/// # Ok::<(), DelaunayError>(())
/// ```
#[must_use]
#[derive(Clone, Debug)]
pub struct ConvexHull<U, const D: usize> {
    vertices: Vec<ConvexHullVertex<U, D>>,
    facets: Vec<StoredConvexHullFacet<D>>,
}

impl<U, const D: usize> ConvexHull<U, D> {
    /// Returns the number of unique vertices stored by this hull.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// assert!(hull.is_ok_and(|h| h.number_of_vertices() == 3));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn number_of_vertices(&self) -> usize {
        self.vertices.len()
    }

    /// Returns the number of facets stored by this hull.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// assert!(hull.is_ok_and(|h| h.number_of_facets() == 3));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn number_of_facets(&self) -> usize {
        self.facets.len()
    }

    /// Returns the compile-time ambient dimension.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// assert!(hull.is_ok_and(|h| h.dimension() == 2));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn dimension(&self) -> usize {
        D
    }

    /// Borrows the facet at a zero-based snapshot index, or returns `None` if out of range.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// assert!(hull.is_ok_and(|h| h.facet(0).is_some() && h.facet(3).is_none()));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn facet(&self, index: usize) -> Option<ConvexHullFacetView<'_, U, D>> {
        self.facets.get(index).map(|facet| ConvexHullFacetView {
            index,
            facet,
            vertices: &self.vertices,
        })
    }

    /// Iterates over all facets as owner-bound views.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// assert!(hull.is_ok_and(|h| h.facets().all(|edge| edge.vertices().len() == 2)));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn facets(&self) -> impl ExactSizeIterator<Item = ConvexHullFacetView<'_, U, D>> + '_ {
        self.facets
            .iter()
            .enumerate()
            .map(|(index, facet)| ConvexHullFacetView {
                index,
                facet,
                vertices: &self.vertices,
            })
    }
}

impl<U, const D: usize> ConvexHull<U, D>
where
    U: Clone,
{
    /// Parses and certifies a convex hull from a triangulation boundary.
    ///
    /// The source may be any triangulation whose boundary is actually convex;
    /// construction does not assume that Level 3–4 triangulation validity proves
    /// convexity. Every source vertex is therefore checked against every proposed
    /// supporting facet before the owned hull is published.
    ///
    /// # Errors
    ///
    /// Returns [`ConvexHullConstructionError`] when boundary extraction fails,
    /// the input is empty or closed, a facet is malformed or degenerate, or a
    /// source vertex disproves boundary convexity.
    ///
    /// Vertex payloads are cloned once per source vertex into the owned hull.
    /// Stable UUIDs and certified coordinates identify repeated boundary
    /// vertices; application payload equality is not part of that identity.
    /// Thus `U` requires only [`Clone`], and source simplex payloads impose no
    /// bound on `V`.
    ///
    /// # Performance
    ///
    /// Each facet stores exactly `D` indices into the copied boundary vertices.
    /// Construction converts each boundary vertex to exact coordinates once
    /// and releases those temporary coordinates before certification.
    /// Certification checks each supporting plane against every source vertex
    /// outside its facet. Later queries inspect only the owned hull.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayTriangulationBuilder, DelaunayTriangulationConstructionError, vertex,
    /// };
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    /// use delaunay::prelude::query::{
    ///     ConvexHull, ConvexHullConstructionError, ConvexHullQueryError, Point,
    /// };
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// #     #[error(transparent)]
    /// #     HullConstruction(#[from] ConvexHullConstructionError),
    /// #     #[error(transparent)]
    /// #     HullQuery(#[from] ConvexHullQueryError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = [
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let hull = ConvexHull::try_from_triangulation(triangulation.as_triangulation())?;
    /// let outside = Point::try_from([2.0, 2.0, 2.0])?;
    ///
    /// assert!(hull.is_point_outside(&outside)?);
    /// assert_eq!(hull.facets().count(), 4);
    /// # Ok(())
    /// # }
    /// ```
    #[expect(
        clippy::too_many_lines,
        reason = "the publication boundary keeps ordered parsing and proof checks visible together"
    )]
    pub fn try_from_triangulation<K, V>(
        tri: &Triangulation<K, U, V, D>,
    ) -> Result<Self, ConvexHullConstructionError> {
        if tri.number_of_vertices() == 0 {
            return Err(ConvexHullConstructionError::InsufficientData {
                reason: ConvexHullInsufficientDataReason::NoVertices,
            });
        }
        if tri.number_of_simplices() == 0 {
            return Err(ConvexHullConstructionError::InsufficientData {
                reason: ConvexHullInsufficientDataReason::NoSimplices,
            });
        }

        let boundary = tri.boundary_facets().map_err(|source| {
            ConvexHullConstructionError::BoundaryFacetExtractionFailed {
                source: Box::new(source),
            }
        })?;
        let mut vertices: Vec<ConvexHullVertex<U, D>> = Vec::new();
        // Share the hull's vertex indices so adjacent facets reuse each conversion.
        let mut exact_vertices = Vec::new();
        let mut vertex_indices = FastHashMap::<Uuid, usize>::default();
        let mut facets = Vec::with_capacity(boundary.len());
        let mut facet_keys = FastHashSet::default();
        // Every boundary facet has D vertices. Reuse the same exact weights.
        let centroid_weights = from_fn(|_| BigRational::new(1.into(), D.into()));

        for (facet_index, facet_result) in boundary.enumerate() {
            let facet = facet_result.map_err(|source| {
                ConvexHullConstructionError::BoundaryFacetExtractionFailed {
                    source: Box::new(QueryError::TriangulationCorrupted {
                        source: Box::new(source.into()),
                    }),
                }
            })?;
            let source_vertices = facet.vertices();
            if source_vertices.len() != D {
                return Err(ConvexHullConstructionError::InvalidFacet {
                    facet_index,
                    source: FacetError::InsufficientVertices {
                        expected: D,
                        actual: source_vertices.len(),
                        dimension: D,
                    },
                });
            }

            // The checked iterator fills exactly D slots. Only the initialized
            // prefix participates in duplicate detection, even for a nil UUID.
            let mut facet_vertex_uuids = [Uuid::nil(); D];
            let mut stored_indices = [0; D];
            for (slot, vertex) in source_vertices.enumerate() {
                let vertex_uuid = vertex.uuid();
                if facet_vertex_uuids[..slot].contains(&vertex_uuid) {
                    return Err(ConvexHullConstructionError::DuplicateFacetVertex {
                        facet_index,
                        vertex_uuid,
                    });
                }

                let stored_index = match vertex_indices.entry(vertex_uuid) {
                    Entry::Occupied(entry) => {
                        let index = *entry.get();
                        if vertices[index].point() != vertex.point() {
                            return Err(ConvexHullConstructionError::ConflictingVertexIdentity {
                                vertex_uuid,
                            });
                        }
                        index
                    }
                    Entry::Vacant(entry) => {
                        let index = vertices.len();
                        vertices.push(ConvexHullVertex::from(vertex));
                        exact_vertices.push(vertex.point().coords().map(exact_coordinate));
                        entry.insert(index);
                        index
                    }
                };
                facet_vertex_uuids[slot] = vertex_uuid;
                stored_indices[slot] = stored_index;
            }

            let facet_key = stable_facet_identifier_from_vertex_uuids(&facet_vertex_uuids);
            if !facet_keys.insert(facet_key) {
                return Err(ConvexHullConstructionError::DuplicateFacet { facet_key });
            }

            let facet_points = stored_indices.map(|index| vertices[index].point());
            let mut inside_points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> =
                facet_points.into_iter().copied().collect();
            inside_points.push(*facet.opposite_vertex().point());
            let inside_side = simplex_orientation(&inside_points).map_err(|source| {
                ConvexHullConstructionError::FacetOrientation {
                    facet_index,
                    source,
                }
            })?;
            if inside_side == Orientation::DEGENERATE {
                return Err(ConvexHullConstructionError::DegenerateFacet { facet_index });
            }

            let exact_points = stored_indices.map(|index| &exact_vertices[index]);
            let centroid = facet_centroid(exact_points, &centroid_weights).map_err(|source| {
                ConvexHullConstructionError::FacetCentroid {
                    facet_index,
                    source,
                }
            })?;

            facets.push(StoredConvexHullFacet {
                key: facet_key,
                vertex_indices: stored_indices,
                inside_side,
                centroid,
            });
        }

        drop(exact_vertices);
        if facets.is_empty() {
            return Err(ConvexHullConstructionError::InsufficientData {
                reason: ConvexHullInsufficientDataReason::NoBoundaryFacets,
            });
        }

        ConvexHullDraft { vertices, facets }.certify(tri)
    }
}

impl<U, const D: usize> ConvexHull<U, D> {
    /// Finds all facets visible from `point` in snapshot order.
    ///
    /// Tests every facet and returns an empty vector for points on or inside
    /// the hull. Use [`Self::is_point_outside`] to stop at the first visible facet.
    ///
    /// # Errors
    ///
    /// Returns [`ConvexHullQueryError::FacetOrientation`] if an orientation
    /// predicate cannot be evaluated for the query coordinates.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// let eye = vertex![1.0, 1.0]?;
    /// assert!(hull.is_ok_and(|h| {
    ///     h.find_visible_facets(eye.point()).is_ok_and(|visible| visible.len() == 1)
    /// }));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn find_visible_facets(
        &self,
        point: &Point<D>,
    ) -> Result<Vec<ConvexHullFacetView<'_, U, D>>, ConvexHullQueryError> {
        self.facets()
            .filter_map(|facet| match facet.is_visible_from_point(point) {
                Ok(true) => Some(Ok(facet)),
                Ok(false) => None,
                Err(error) => Some(Err(error)),
            })
            .collect()
    }

    /// Finds the visible facet whose centroid is nearest to `point`.
    ///
    /// Returns `Ok(None)` when no facet is visible, including for points on or
    /// inside the hull. Distances are Euclidean distances to facet centroids,
    /// not minimum distances to the facets themselves.
    /// Disjoint squared-distance bounds decide the ordering directly. Overlapping
    /// bounds trigger exact comparison from the original vertex coordinates.
    /// Equal distances retain the first visible facet in iteration order.
    ///
    /// # Errors
    ///
    /// Returns [`ConvexHullQueryError::FacetOrientation`] if visibility
    /// classification fails, or [`ConvexHullQueryError::FacetDistance`] if a
    /// query-to-centroid displacement or distance is not representable.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayTriangulationBuilder, DelaunayTriangulationConstructionError, vertex,
    /// };
    /// use delaunay::prelude::geometry::{CoordinateConversionError, Point};
    /// use delaunay::prelude::query::{
    ///     ConvexHull, ConvexHullConstructionError, ConvexHullQueryError,
    /// };
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     HullConstruction(#[from] ConvexHullConstructionError),
    /// #     #[error(transparent)]
    /// #     HullQuery(#[from] ConvexHullQueryError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let hull = ConvexHull::try_from_triangulation(triangulation.as_triangulation())?;
    /// let outside = Point::try_from([2.0, 2.0])?;
    /// let nearest = hull.find_nearest_visible_facet(&outside)?;
    /// assert!(nearest.is_some());
    /// if let Some(facet) = nearest {
    ///     assert!(facet.is_visible_from_point(&outside)?);
    ///     assert_eq!(facet.vertices().len(), 2);
    /// }
    ///
    /// let interior = Point::try_from([0.25, 0.25])?;
    /// assert!(hull.find_nearest_visible_facet(&interior)?.is_none());
    /// # Ok(())
    /// # }
    /// ```
    pub fn find_nearest_visible_facet(
        &self,
        point: &Point<D>,
    ) -> Result<Option<ConvexHullFacetView<'_, U, D>>, ConvexHullQueryError> {
        let mut nearest: Option<(ConvexHullFacetView<'_, U, D>, Option<Interval>)> = None;
        for facet in self.facets() {
            if !facet.is_visible_from_point(point)? {
                continue;
            }

            let bounds = centroid_distance_bounds(point.coords(), &facet.facet.centroid).map_err(
                |source| ConvexHullQueryError::FacetDistance {
                    facet_index: facet.index,
                    source,
                },
            )?;
            if nearest.is_none_or(|(best, best_bounds)| {
                if let (Some(candidate), Some(current)) = (bounds, best_bounds) {
                    if candidate.upper() < current.lower() {
                        return true;
                    }
                    if current.upper() < candidate.lower() {
                        return false;
                    }
                }
                scaled_centroid_distance_squared(facet, point)
                    < scaled_centroid_distance_squared(best, point)
            }) {
                nearest = Some((facet, bounds));
            }
        }

        Ok(nearest.map(|(facet, _)| facet))
    }

    /// Returns whether `point` lies strictly outside the closed hull.
    ///
    /// # Errors
    ///
    /// Returns [`ConvexHullQueryError::FacetOrientation`] if an orientation
    /// predicate cannot be evaluated for the query coordinates.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::query::ConvexHull;
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let tri = dt.as_triangulation();
    /// let hull = ConvexHull::try_from_triangulation(tri);
    /// let boundary = vertex![0.5, 0.5]?;
    /// std::assert_matches!(hull.map(|h| h.is_point_outside(boundary.point())), Ok(Ok(false)));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn is_point_outside(&self, point: &Point<D>) -> Result<bool, ConvexHullQueryError> {
        for facet in self.facets() {
            if facet.is_visible_from_point(point)? {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl<U, const D: usize> ConvexHullDraft<U, D> {
    fn certify<K, V>(
        self,
        tri: &Triangulation<K, U, V, D>,
    ) -> Result<ConvexHull<U, D>, ConvexHullConstructionError> {
        for (facet_index, facet) in self.facets.iter().enumerate() {
            let facet_uuids = facet
                .vertex_indices
                .map(|index| self.vertices[index].uuid());
            let mut points: SmallBuffer<Point<D>, MAX_PRACTICAL_DIMENSION_SIZE> = facet
                .vertex_indices
                .iter()
                .map(|&index| *self.vertices[index].point())
                .collect();

            for (_, source_vertex) in tri.vertices() {
                if facet_uuids.contains(&source_vertex.uuid()) {
                    continue;
                }
                points.push(*source_vertex.point());
                let vertex_side = simplex_orientation(&points).map_err(|source| {
                    ConvexHullConstructionError::FacetOrientation {
                        facet_index,
                        source,
                    }
                })?;
                points.pop();
                if facet.inside_side.is_opposite(vertex_side) {
                    return Err(ConvexHullConstructionError::NonConvexBoundary {
                        facet_index,
                        vertex_uuid: source_vertex.uuid(),
                        inside_side: facet.inside_side,
                        vertex_side,
                    });
                }
            }
        }

        Ok(ConvexHull {
            vertices: self.vertices,
            facets: self.facets,
        })
    }
}

fn exact_coordinate(value: f64) -> BigRational {
    BigRational::from_float(value).expect("finite point coordinate")
}

/// Round each exact mean once so cancellation cannot make it depend on vertex order.
fn facet_centroid<const D: usize>(
    points: [&[BigRational; D]; D],
    weights: &[BigRational; D],
) -> Result<[f64; D], CoordinateConversionError> {
    let mut centroid = [0.0; D];
    for (axis, coordinate) in centroid.iter_mut().enumerate() {
        let values = points.map(|point| point[axis].clone());
        *coordinate = rational_dot(&values, weights)?.to_rounded_f64()?;
    }
    Ok(centroid)
}

/// Each exact centroid coordinate lies between the neighbors of its once-rounded
/// mean. Enclose the subtraction too, including when the query is far away.
fn centroid_distance_bounds<const D: usize>(
    point: &[f64; D],
    centroid: &[f64; D],
) -> Result<Option<Interval>, LaError> {
    // Bound the distance to the box of possible exact centroids. On each
    // axis, the larger signed gap is the distance to the near face (zero
    // inside the box). The opposite of the smaller gap reaches the far face.
    // Subtraction and fused multiply-add each round only once, so one step
    // outward per operation encloses the real result, even at underflow.
    let mut lower = 0.0;
    let mut upper = 0.0;
    for (&x, &c) in point.iter().zip(centroid) {
        let left = c.next_down() - x;
        let right = x - c.next_up();
        let near = left.max(right).next_down().max(0.0);
        let far = (-left.min(right)).next_up();
        lower = near.mul_add(near, lower).next_down();
        upper = far.mul_add(far, upper).next_up();
    }
    if let Ok(bounds) = Interval::try_new(lower.max(0.0), upper) {
        return Ok(Some(bounds));
    }
    // An overflowing square does not imply an overflowing length. Preserve
    // the public displacement and length errors before comparing exactly.
    LaVector::<D>::try_new(from_fn(|i| point[i] - centroid[i]))?.norm()?;
    Ok(None)
}

/// All facets have D vertices, so the common D² denominator cancels.
#[cold]
fn scaled_centroid_distance_squared<U, const D: usize>(
    facet: ConvexHullFacetView<'_, U, D>,
    point: &Point<D>,
) -> BigRational {
    let mut squared = BigRational::ZERO;
    for (axis, &coordinate) in point.coords().iter().enumerate() {
        let query = exact_coordinate(coordinate);
        let delta = facet.vertices().fold(BigRational::ZERO, |sum, vertex| {
            sum + (&query - exact_coordinate(vertex.point().coords()[axis]))
        });
        squared += &delta * &delta;
    }
    squared
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::DelaunayTriangulationBuilder;
    use crate::core::tds::TdsBuilder;
    use crate::geometry::kernel::AdaptiveKernel;
    use crate::geometry::util::safe_usize_to_scalar;
    use crate::tests::standard_delaunay_simplex;
    use crate::triangulation::builder::TriangulationBuilder;
    use crate::vertex;
    use approx::assert_relative_eq;
    use std::{assert_matches, sync::mpsc, thread};

    // Recompute from each facet's own vertices, independently of the shared
    // coordinate storage and the weighted dot product used during construction.
    fn assert_exact_centroids<const D: usize>(hull: &ConvexHull<(), D>) {
        let divisor = BigRational::from_integer(D.into());
        for facet in hull.facets() {
            for (axis, actual) in facet.facet.centroid.iter().enumerate() {
                let sum = facet
                    .vertices()
                    .map(|vertex| BigRational::from_float(vertex.point().coords()[axis]).unwrap())
                    .sum::<BigRational>();
                let expected = (sum / &divisor).to_rounded_f64().unwrap();
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "facet {}, axis {axis}",
                    facet.index()
                );
            }
        }
    }

    macro_rules! simplex_hull_test {
        ($name:ident, $dimension:literal) => {
            #[test]
            fn $name() {
                let dt = standard_delaunay_simplex::<$dimension>();
                let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();

                assert_eq!(hull.dimension(), $dimension);
                assert_eq!(hull.number_of_vertices(), $dimension + 1);
                assert_eq!(hull.number_of_facets(), $dimension + 1);
                assert_exact_centroids(&hull);
                assert!(
                    hull.facets()
                        .all(|facet| facet.vertices().len() == $dimension)
                );
            }
        };
    }

    simplex_hull_test!(simplex_hull_2d, 2);
    simplex_hull_test!(simplex_hull_3d, 3);
    simplex_hull_test!(simplex_hull_4d, 4);
    simplex_hull_test!(simplex_hull_5d, 5);
    simplex_hull_test!(simplex_hull_6d, 6);

    #[test]
    fn facet_centroid_rounds_only_after_averaging() {
        // Multiplying 10 by a rounded 1/3 gives the preceding binary64 value.
        let vertices: [Vertex<(), 3>; 4] = [
            vertex![10.0, 0.0, 0.0].unwrap(),
            vertex![0.0, 11.0, 0.0].unwrap(),
            vertex![0.0, 0.0, 13.0].unwrap(),
            vertex![0.0, 0.0, 0.0].unwrap(),
        ];
        let dt = DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .unwrap();
        let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        let facet = hull
            .facets()
            .find(|facet| facet.vertices().all(|v| v.uuid() != vertices[3].uuid()))
            .unwrap();
        let expected = [10.0 / 3.0, 11.0 / 3.0, 13.0 / 3.0];
        assert_eq!(
            facet.facet.centroid.map(f64::to_bits),
            expected.map(f64::to_bits)
        );
    }

    #[test]
    fn nearest_visible_facet_preserves_cancelling_centroid() {
        let m = 3.0 * 2.0_f64.powi(55);
        let vertices: [Vertex<(), 3>; 4] =
            [[3., 0.75, 0.], [m, 0., 0.], [-m, 0., 0.], [0., 0., 1.5]]
                .map(|coords| vertex!(coords).unwrap());
        for simplex in [vec![0, 1, 2, 3], vec![1, 2, 0, 3], vec![2, 0, 1, 3]] {
            let tds = TdsBuilder::new(&vertices, &[simplex]).build().unwrap();
            let tri = TriangulationBuilder::new(tds, AdaptiveKernel::new())
                .canonicalizing()
                .build()
                .unwrap();
            let hull = ConvexHull::try_from_triangulation(&tri).unwrap();
            assert_exact_centroids(&hull);
            let query = Point::try_new([0., -1., -1.]).unwrap();
            let nearest = hull.find_nearest_visible_facet(&query).unwrap().unwrap();
            for expected in &vertices[1..] {
                assert!(nearest.vertices().any(|v| v.uuid() == expected.uuid()));
            }
        }
    }

    #[test]
    fn centroid_distance_interval_encloses_the_whole_rounding_box() {
        let exact = |x| BigRational::from_float(x).unwrap();
        for scale in [
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            2.0_f64.powi(-537),
            1.0,
            2.0_f64.powi(53),
            2.0_f64.powi(508),
        ] {
            let center = [scale, -scale, 0.0];
            for query in [
                center,
                [scale.next_down(), (-scale).next_up(), 0.0],
                [-scale, 2.0 * scale, scale],
            ] {
                let bounds = centroid_distance_bounds(&query, &center).unwrap().unwrap();
                // Check the exact extrema independently. The maximum occurs
                // at a corner. Clamping the query gives the minimum.
                for corner in 0_u8..=8 {
                    let mut distance = BigRational::ZERO;
                    for (i, (&x, &c)) in query.iter().zip(&center).enumerate() {
                        let y = if corner == 8 {
                            x.clamp(c.next_down(), c.next_up())
                        } else if corner & (1 << i) == 0 {
                            c.next_down()
                        } else {
                            c.next_up()
                        };
                        distance += (exact(x) - exact(y)).pow(2);
                    }
                    assert!(exact(bounds.lower()) <= distance && distance <= exact(bounds.upper()));
                }
            }
        }
    }

    #[test]
    fn nearest_visible_facet_survives_rounding_in_either_visit_order() {
        // The query sees the two edges meeting at the right angle. For the
        // first triangle the distances to (2, 0) and (0, 1) round to the
        // same value. The vertical edge is closer by 2 * 2^60 + 3 in d².
        // Translating the second triangle by 2^53 rounds the horizontal
        // midpoint from offset 3 to 4. Its true d² is 233 versus 244,
        // while the rounded centroid would give 260 and reverse the order.
        let t = 2.0_f64.powi(53);
        let far = -2.0_f64.powi(60);
        for (origin, width, height, query, expected_axis) in [
            (0.0, 4.0, 2.0, [far, far], 0),
            (t, 6.0, 8.0, [t - 10.0, t - 8.0], 1),
        ] {
            let vertices: [Vertex<(), 2>; 3] = [
                [origin, origin],
                [origin + width, origin],
                [origin, origin + height],
            ]
            .map(|coords| vertex!(coords).unwrap());
            let tds = TdsBuilder::new(&vertices, &[vec![0, 1, 2]])
                .build()
                .unwrap();
            let tri = TriangulationBuilder::new(tds, AdaptiveKernel::new())
                .canonicalizing()
                .build()
                .unwrap();
            let mut hull = ConvexHull::try_from_triangulation(&tri).unwrap();
            let query = Point::try_new(query).unwrap();
            for _ in 0..2 {
                let nearest = hull.find_nearest_visible_facet(&query).unwrap().unwrap();
                assert!(
                    nearest
                        .vertices()
                        .all(|v| v.point().coords()[expected_axis].to_bits() == origin.to_bits()),
                    "wrong nearest edge for {query:?}"
                );
                hull.facets.reverse();
            }
        }
    }

    #[test]
    fn nearest_visible_facet_keeps_the_first_exact_tie() {
        let dt = standard_delaunay_simplex::<2>();
        let mut hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        let query = Point::try_new([-1.0, -1.0]).unwrap();
        for _ in 0..2 {
            let visible = hull.find_visible_facets(&query).unwrap();
            assert_eq!(visible.len(), 2);
            let nearest = hull.find_nearest_visible_facet(&query).unwrap().unwrap();
            assert_eq!(nearest.index(), visible[0].index());
            hull.facets.reverse();
        }
    }

    #[test]
    fn nearest_visible_facet_orders_distances_whose_squares_overflow() {
        let vertices: [Vertex<(), 2>; 3] = [
            vertex![0.0, 0.0].unwrap(),
            vertex![4.0e200, 0.0].unwrap(),
            vertex![0.0, 2.0e200].unwrap(),
        ];
        let dt = DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .unwrap();
        dt.validate().unwrap();
        let mut hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        // Visit the farther visible edge first: two infinite squares would tie.
        hull.facets
            .sort_by(|a, b| b.centroid[0].total_cmp(&a.centroid[0]));
        let query = Point::try_new([-1.0e200, -1.0e200]).unwrap();
        let nearest = hull.find_nearest_visible_facet(&query).unwrap().unwrap();
        assert_relative_eq!(nearest.facet.centroid[0], 0.0);
        assert_relative_eq!(nearest.facet.centroid[1] / 1.0e200, 1.0);

        let query = Point::try_new([-f64::MAX, -f64::MAX]).unwrap();
        assert_matches!(
            hull.find_nearest_visible_facet(&query),
            Err(ConvexHullQueryError::FacetDistance {
                source: LaError::NonFinite { .. },
                ..
            })
        );
    }

    #[test]
    fn snapshot_outlives_source_and_answers_queries() {
        let hull = {
            let dt = standard_delaunay_simplex::<3>();
            ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap()
        };
        let inside = Point::try_new([0.2, 0.2, 0.2]).unwrap();
        let outside = Point::try_new([2.0, 2.0, 2.0]).unwrap();
        let surface = Point::try_new([0.2, 0.3, 0.0]).unwrap();

        assert!(!hull.is_point_outside(&inside).unwrap());
        assert!(hull.is_point_outside(&outside).unwrap());
        assert!(!hull.is_point_outside(&surface).unwrap());
        assert!(!hull.find_visible_facets(&outside).unwrap().is_empty());
        assert!(hull.find_nearest_visible_facet(&outside).unwrap().is_some());
    }

    #[test]
    fn snapshot_copies_vertex_payload_without_tds_handles() {
        let vertices: [Vertex<u8, 2>; 3] = [
            vertex![0.0, 0.0; data = 10_u8].unwrap(),
            vertex![1.0, 0.0; data = 11_u8].unwrap(),
            vertex![0.0, 1.0; data = 12_u8].unwrap(),
        ];
        let dt = DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .unwrap();
        let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        let payloads: FastHashSet<u8> = hull
            .facets()
            .flat_map(|facet| facet.vertices().filter_map(|vertex| vertex.data().copied()))
            .collect();

        assert_eq!(payloads, [10, 11, 12].into_iter().collect());
    }

    #[test]
    fn rejects_valid_triangulation_with_nonconvex_boundary() {
        let vertices: [Vertex<(), 2>; 4] = [
            vertex![0.0, 0.0].unwrap(),
            vertex![2.0, 0.0].unwrap(),
            vertex![1.0, 0.5].unwrap(),
            vertex![0.0, 2.0].unwrap(),
        ];
        let simplices = [vec![0, 1, 2], vec![0, 2, 3]];
        let tds = TdsBuilder::new(&vertices, &simplices).build().unwrap();
        let triangulation = TriangulationBuilder::new(tds, AdaptiveKernel::new())
            .canonicalizing()
            .build()
            .unwrap();

        let error = ConvexHull::try_from_triangulation(&triangulation)
            .expect_err("a concave boundary must not publish as a convex hull");

        assert_matches!(error, ConvexHullConstructionError::NonConvexBoundary { .. });
    }

    #[test]
    fn owner_bound_facet_view_reports_visibility() {
        let dt = standard_delaunay_simplex::<3>();
        let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        let outside = Point::try_new([2.0, 2.0, 2.0]).unwrap();

        assert!(
            hull.facets()
                .any(|facet| facet.is_visible_from_point(&outside).unwrap())
        );
    }

    #[test]
    fn self_contained_queries_are_synchronized_by_immutable_borrows() {
        const WORKERS: usize = 4;
        let dt = standard_delaunay_simplex::<3>();
        let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        drop(dt);

        // Sharing immutable stack borrows requires neither Arc nor 'static.
        // The scope joins every worker and propagates panics automatically.
        thread::scope(|scope| {
            // Dropping the senders on partial startup also releases every waiter.
            let mut starts = Vec::new();
            for worker in 0..WORKERS {
                let hull = &hull;
                let (start, ready) = mpsc::channel();
                starts.push(start);
                scope.spawn(move || {
                    if ready.recv().is_err() {
                        return;
                    }
                    let coordinate = 2.0 + safe_usize_to_scalar(worker).unwrap();
                    let point = Point::try_new([coordinate, 2.0, 2.0]).unwrap();
                    assert!(
                        hull.is_point_outside(&point).unwrap(),
                        "worker {worker} should classify its point as outside"
                    );
                });
            }
            for start in starts {
                start.send(()).unwrap();
            }
        });
    }
}
