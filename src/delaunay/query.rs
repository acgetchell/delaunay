//! Delaunay triangulation query, traversal, accessor, and payload-fill methods.
//!
//! This module owns the high-level forwarding surface for inspecting a
//! `DelaunayTriangulation`: counts, iterator access, TDS views, topology
//! metadata accessors, adjacency traversal helpers, and checked follow-on
//! payload assignment. It also keeps the small cache invalidation helpers next
//! to the accessors they protect.

#![forbid(unsafe_code)]

use crate::core::adjacency::{
    EdgeIndex, IncidenceView, SimplexNeighborIndex, TopologyIndexBuildError, TriangulationAdjacency,
};
use crate::core::algorithms::flips::{FlipError, RidgeHandle};
use crate::core::algorithms::locate::{ConflictError, LocateError, LocateResult, LocateStats};
use crate::core::collections::{SimplexSecondaryMap, Uuid};
use crate::core::edge::{EdgeKey, EdgeKeyError, EdgeView};
use crate::core::facet::{
    AllFacetsIter, BoundaryFacetsIter, FacetError, FacetHandle, FacetToSimplicesIndex, FacetView,
    SimplexFacetsIter,
};
use crate::core::simplex::Simplex;
use crate::core::tds::{
    SimplexKey, TdsError, TdsInvariantViolation, TdsMutationError, TdsValidationReport, VertexKey,
};
use crate::core::vertex::Vertex;
use crate::delaunay_model::{DelaunayTriangulation, EuclideanDelaunayReportDomain};
use crate::geometry::kernel::Kernel;
use crate::geometry::point::Point;
use crate::repair::DelaunayCheckPolicy;
use crate::topology::characteristics::{
    euler::{FVector, TopologyClassification},
    validation::TopologyCheckResult,
};
use crate::topology::manifold::ManifoldError;
use crate::topology::ridge::{RidgeCandidate, RidgeQuery, RidgeView};
use crate::topology::traits::topological_space::{GlobalTopology, TopologyError, TopologyKind};
use crate::triangulation::Triangulation;
use crate::triangulation::query::{ConflictRegion, QueryError, SimplexBarycenterError};
use crate::triangulation::validation::{
    TopologyGuarantee, ValidationConfigurationError, ValidationPolicy,
};
use crate::validation::DelaunayTriangulationValidationError;
use crate::validation_report::InvariantError;
use thiserror::Error;

/// Error returned when filling simplex payloads from a secondary map.
///
/// The error is reported before any payload mutation when the supplied map is
/// incomplete or names a simplex key outside the receiving triangulation.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum SimplexDataFillError {
    /// A live simplex did not have a corresponding secondary-map entry.
    #[error("secondary simplex data is missing live simplex key {simplex_key:?}")]
    MissingSimplexData {
        /// Live simplex key with no supplied data.
        simplex_key: SimplexKey,
    },
    /// The secondary map contains a non-live key or mismatched simplex UUID.
    #[error("secondary simplex data contains stale simplex key {simplex_key:?}")]
    StaleSimplexData {
        /// Stale or foreign simplex key supplied by the secondary map.
        simplex_key: SimplexKey,
    },
    /// The final payload write failed after preflight.
    #[error("failed to set simplex data for {simplex_key:?}: {source}")]
    TdsMutation {
        /// Simplex key whose payload write failed.
        simplex_key: SimplexKey,
        /// Underlying TDS mutation failure.
        #[source]
        source: Box<TdsMutationError>,
    },
}

// =============================================================================
// QUERY, ACCESSORS, AND CONFIGURATION (Minimal Bounds)
// =============================================================================
//
impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D> {
    // -------------------------------------------------------------------------
    // QUERY / ACCESSORS
    // -------------------------------------------------------------------------

    /// Returns the number of vertices in the triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 0.0, 1.0]?,
    ///     vertex![0.2, 0.2, 0.2, 0.2]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.number_of_vertices(), 6);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn number_of_vertices(&self) -> usize {
        self.tri.number_of_vertices()
    }

    /// Returns the number of simplices in the triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// // One 4-simplex in 4D
    /// assert_eq!(dt.number_of_simplices(), 1);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn number_of_simplices(&self) -> usize {
        self.tri.number_of_simplices()
    }

    /// Returns simplex keys paired with their stable UUIDs.
    ///
    /// This is a zero-allocation identity iterator for diagnostics, snapshots,
    /// and downstream bookkeeping.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, simplex_uuid)) = dt.simplex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(dt.simplex_uuid_from_key(simplex_key), Some(simplex_uuid));
    /// assert_eq!(dt.simplex_key_from_uuid(&simplex_uuid), Some(simplex_key));
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplex_uuids(&self) -> impl Iterator<Item = (SimplexKey, Uuid)> + '_ {
        self.tri.simplex_uuids()
    }

    /// Returns a simplex key for a stable simplex UUID.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use uuid::Uuid;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, simplex_uuid)) = dt.simplex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(dt.simplex_key_from_uuid(&simplex_uuid), Some(simplex_key));
    /// assert_eq!(dt.simplex_key_from_uuid(&Uuid::nil()), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn simplex_key_from_uuid(&self, simplex_uuid: &Uuid) -> Option<SimplexKey> {
        self.tri.simplex_key_from_uuid(simplex_uuid)
    }

    /// Returns the stable UUID for a live simplex key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::tds::SimplexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, simplex_uuid)) = dt.simplex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(dt.simplex_uuid_from_key(simplex_key), Some(simplex_uuid));
    /// assert_eq!(dt.simplex_uuid_from_key(SimplexKey::default()), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn simplex_uuid_from_key(&self, simplex_key: SimplexKey) -> Option<Uuid> {
        self.tri.simplex_uuid_from_key(simplex_key)
    }

    /// Returns vertex keys paired with their stable UUIDs.
    ///
    /// This is a zero-allocation identity iterator for diagnostics, snapshots,
    /// and downstream bookkeeping.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((vertex_key, vertex_uuid)) = dt.vertex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(dt.vertex_uuid_from_key(vertex_key), Some(vertex_uuid));
    /// assert_eq!(dt.vertex_key_from_uuid(&vertex_uuid), Some(vertex_key));
    /// # Ok(())
    /// # }
    /// ```
    pub fn vertex_uuids(&self) -> impl Iterator<Item = (VertexKey, Uuid)> + '_ {
        self.tri.vertex_uuids()
    }

    /// Returns a vertex key for a stable vertex UUID.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use uuid::Uuid;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((vertex_key, vertex_uuid)) = dt.vertex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(dt.vertex_key_from_uuid(&vertex_uuid), Some(vertex_key));
    /// assert_eq!(dt.vertex_key_from_uuid(&Uuid::nil()), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn vertex_key_from_uuid(&self, vertex_uuid: &Uuid) -> Option<VertexKey> {
        self.tri.vertex_key_from_uuid(vertex_uuid)
    }

    /// Returns the stable UUID for a live vertex key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::tds::VertexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((vertex_key, vertex_uuid)) = dt.vertex_uuids().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(dt.vertex_uuid_from_key(vertex_key), Some(vertex_uuid));
    /// assert_eq!(dt.vertex_uuid_from_key(VertexKey::default()), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn vertex_uuid_from_key(&self, vertex_key: VertexKey) -> Option<Uuid> {
        self.tri.vertex_uuid_from_key(vertex_key)
    }

    /// Returns the dimension of the triangulation.
    ///
    /// Returns `-1` for an empty owner and `D` as an `i32` for a nonempty,
    /// full-dimensional published owner, following [`Triangulation::dim`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.dim(), 4);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn dim(&self) -> i32 {
        self.tri.dim()
    }

    /// Returns the topology generation counter for this triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let revision = dt.topology_generation();
    /// dt.validate()?;
    /// assert_eq!(dt.topology_generation(), revision);
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub const fn topology_generation(&self) -> u64 {
        self.tri.topology_generation()
    }

    /// Returns whether adjacent simplices have coherent opposite facet orientations.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert!(dt.is_coherently_oriented());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn is_coherently_oriented(&self) -> bool {
        self.tri.is_coherently_oriented()
    }

    /// Fast-fail Level 2 structural validation.
    ///
    /// This checks the underlying combinatorial structure without exposing the
    /// storage owner. Use [`DelaunayTriangulation::validate`](Self::validate)
    /// for cumulative Levels 1-5 validation.
    ///
    /// # Errors
    ///
    /// Returns the first [`TdsError`] encountered by structural validation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// dt.is_valid_structure()?;
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn is_valid_structure(&self) -> Result<(), TdsError> {
        self.tri.is_valid_structure()
    }

    /// Cumulative Levels 1-2 validation for the triangulation structure.
    ///
    /// # Errors
    ///
    /// Returns the first [`TdsError`] encountered by element or structural
    /// validation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// dt.validate_structure()?;
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn validate_structure(&self) -> Result<(), TdsError> {
        self.tri.validate_structure()
    }

    /// Returns the first actionable Level 2 structural diagnostic, if any.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert!(dt.structure_diagnostic().is_none());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    #[must_use]
    pub fn structure_diagnostic(&self) -> Option<TdsInvariantViolation> {
        self.tri.structure_diagnostic()
    }

    /// Runs Level 2 structure checks and returns all checkable failures.
    ///
    /// # Errors
    ///
    /// Returns a [`TdsValidationReport`] containing all invariant
    /// violations if any structural validation step fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert!(dt.structure_report().is_ok());
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn structure_report(&self) -> Result<(), TdsValidationReport> {
        self.tri.structure_report()
    }

    /// Counts simplices by dimension for this triangulation.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if counts cannot be computed from the current topology.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let counts = dt.simplex_counts();
    /// assert!(counts.is_ok_and(|f| f.by_dim == [3, 3, 1]));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn simplex_counts(&self) -> Result<FVector, TopologyError> {
        self.tri.simplex_counts()
    }

    /// Counts simplices on the topology-approved boundary only.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if boundary facets cannot be classified or enumerated.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let boundary = dt.boundary_simplex_counts();
    /// assert!(boundary.is_ok_and(|f| f.count(1) == 3 && f.count(2) == 0));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn boundary_simplex_counts(&self) -> Result<FVector, TopologyError> {
        self.tri.boundary_simplex_counts()
    }

    /// Classifies this triangulation for Euler-characteristic checks.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if facet incidence cannot be classified for the provided topology.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::topology::validation::TopologyClassification;
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let class = dt.topology_classification_for(dt.global_topology());
    /// std::assert_matches!(class, Ok(TopologyClassification::SingleSimplex(2)));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn topology_classification_for(
        &self,
        global_topology: GlobalTopology<D>,
    ) -> Result<TopologyClassification, TopologyError> {
        self.tri.topology_classification_for(global_topology)
    }

    /// Validates this triangulation's Euler characteristic against its topology metadata.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if simplex counts or boundary classification cannot be computed.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert!(dt.euler_check().is_ok_and(|check| check.is_valid()));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn euler_check(&self) -> Result<TopologyCheckResult, TopologyError> {
        self.tri.euler_check()
    }

    /// Validates this triangulation's Euler characteristic against explicit topology metadata.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError`] if simplex counts or boundary classification cannot be computed.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayError, DelaunayTriangulationBuilder, GlobalTopology, vertex,
    /// };
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let check = dt.euler_check_for_topology(GlobalTopology::Euclidean);
    /// assert!(check.is_ok_and(|result| result.is_valid()));
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn euler_check_for_topology(
        &self,
        global_topology: GlobalTopology<D>,
    ) -> Result<TopologyCheckResult, TopologyError> {
        self.tri.euler_check_for_topology(global_topology)
    }

    /// Validates all ridge links for the Level 3 PL-manifold codimension-2 condition.
    ///
    /// Ridge-link validation checks that every `(D-2)`-simplex has a
    /// 1-dimensional link that is a connected path for boundary ridges or a
    /// connected cycle for interior ridges. It is a useful local diagnostic, but
    /// in dimensions `D >= 3` it is not by itself a complete PL-manifold
    /// certificate.
    ///
    /// # Errors
    ///
    /// Returns [`ManifoldError::Tds`] if storage is inconsistent while resolving
    /// ridge stars. Returns [`ManifoldError::RidgeLinkNotManifold`] when a
    /// ridge link is not a connected path or cycle.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// dt.validate_ridge_links()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_ridge_links(&self) -> Result<(), ManifoldError> {
        self.tri.validate_ridge_links()
    }

    /// Validates ridge links incident to a selected set of simplices.
    ///
    /// This localized Level 3 diagnostic checks only ridges touching the
    /// supplied simplex keys. Missing simplex keys are ignored because they may
    /// have been removed by a preceding local topology edit.
    ///
    /// # Errors
    ///
    /// Returns [`ManifoldError::Tds`] if storage is inconsistent while resolving
    /// ridge stars. Returns [`ManifoldError::RidgeLinkNotManifold`] when a
    /// checked ridge link is not a connected path or cycle.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let touched = dt.simplices().map(|(key, _)| key);
    ///
    /// dt.validate_ridge_links_for_simplices(touched)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_ridge_links_for_simplices(
        &self,
        simplices: impl IntoIterator<Item = SimplexKey>,
    ) -> Result<(), ManifoldError> {
        self.tri.validate_ridge_links_for_simplices(simplices)
    }

    /// Validates all vertex links for the canonical Level 3 PL-manifold condition.
    ///
    /// This check verifies that every vertex link is a `(D-1)`-sphere for
    /// interior vertices or a `(D-1)`-ball for boundary vertices, using this
    /// triangulation's global-topology metadata to distinguish true boundary
    /// facets from periodic identifications.
    ///
    /// # Errors
    ///
    /// Returns [`ManifoldError::Tds`] if facet incidence cannot be built from
    /// current storage. Returns [`ManifoldError::VertexLinkNotManifold`] when a
    /// vertex link fails the expected sphere/ball manifold condition.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// dt.validate_vertex_links()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_vertex_links(&self) -> Result<(), ManifoldError> {
        self.tri.validate_vertex_links()
    }

    /// Returns an iterator over all simplices in the triangulation.
    ///
    /// This method provides access to the simplices stored in the underlying
    /// triangulation data structure. The iterator yields `(SimplexKey, &Simplex)`
    /// pairs for each simplex in the triangulation.
    ///
    /// # Returns
    ///
    /// An iterator over `(SimplexKey, &Simplex<V, D>)` pairs.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::*;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// for (simplex_key, simplex) in dt.simplices() {
    ///     println!("Simplex {:?} has {} vertices", simplex_key, simplex.number_of_vertices());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplices(&self) -> impl Iterator<Item = (SimplexKey, &Simplex<V, D>)> {
        self.tri.tds.simplices()
    }

    /// Returns a read-only simplex view by key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::tds::SimplexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert!(dt.simplex(simplex_key).is_some());
    /// assert!(dt.simplex(SimplexKey::default()).is_none());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn simplex(&self, key: SimplexKey) -> Option<&Simplex<V, D>> {
        self.tri.simplex(key)
    }

    /// Returns `true` when `key` identifies a live simplex in this triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::tds::SimplexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert!(dt.contains_simplex(simplex_key));
    /// assert!(!dt.contains_simplex(SimplexKey::default()));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn contains_simplex(&self, key: SimplexKey) -> bool {
        self.tri.contains_simplex(key)
    }

    /// Computes a topology-aware barycenter of a live simplex.
    ///
    /// For ordinary Euclidean simplices, this is the arithmetic average of the
    /// simplex vertex coordinates. For periodic image-point triangulations, the
    /// method first lifts each vertex into the simplex-local covering-space
    /// frame using the simplex's stored periodic offsets, averages those lifted
    /// coordinates, and then canonicalizes the result back into the topology's
    /// coordinate domain. For a valid nondegenerate simplex, the lifted
    /// exact barycenter lies in the simplex-local interior. The rounded [`Point`]
    /// may land on a facet. Check the proposal before attempting
    /// [`PachnerMove::K1Insert`](crate::pachner::PachnerMove::K1Insert).
    ///
    /// # Errors
    ///
    /// Returns:
    ///
    /// - [`SimplexBarycenterError::MissingSimplex`] when `simplex_key` is stale.
    /// - [`SimplexBarycenterError::InvalidSimplexArity`] when the live simplex
    ///   does not contain exactly `D + 1` vertices.
    /// - [`SimplexBarycenterError::MissingVertex`] when the simplex references a
    ///   stale vertex key.
    /// - [`SimplexBarycenterError::PeriodicOffsetCountMismatch`] when stored
    ///   periodic offsets are not aligned with simplex vertices.
    /// - [`SimplexBarycenterError::DivisorConversion`] when the vertex count
    ///   cannot be converted to the coordinate scalar.
    /// - [`SimplexBarycenterError::VertexLift`] or
    ///   [`SimplexBarycenterError::BarycenterCanonicalization`] when topology
    ///   model lifting or wrapping fails.
    /// - [`SimplexBarycenterError::PointValidation`] when the averaged
    ///   coordinates fail [`Point`] validation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee, vertex,
    /// };
    /// use delaunay::prelude::pachner::{PachnerMove, PachnerMoves};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let barycenter = dt.simplex_barycenter(simplex_key)?;
    /// let mut tri = dt.into_triangulation();
    /// let result = tri
    ///     .propose_pachner(PachnerMove::K1Insert {
    ///         simplex_key,
    ///         vertex: vertex!(*barycenter.coords())?,
    ///     })?
    ///     .attempt_on(&mut tri)?;
    /// assert_eq!(result.inserted_face_vertices.len(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplex_barycenter(
        &self,
        simplex_key: SimplexKey,
    ) -> Result<Point<D>, SimplexBarycenterError> {
        self.as_triangulation().simplex_barycenter(simplex_key)
    }

    /// Returns an iterator over all vertices in the triangulation.
    ///
    /// This method provides access to the vertices stored in the underlying
    /// triangulation data structure. The iterator yields `(VertexKey, &Vertex)`
    /// pairs for each vertex in the triangulation.
    ///
    /// # Returns
    ///
    /// An iterator over `(VertexKey, &Vertex<U, D>)` pairs.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::*;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// for (vertex_key, vertex) in dt.vertices() {
    ///     println!("Vertex {:?} at {:?}", vertex_key, vertex.point());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn vertices(&self) -> impl Iterator<Item = (VertexKey, &Vertex<U, D>)> {
        self.tri.vertices()
    }

    /// Returns a read-only vertex view by key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::tds::VertexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((vertex_key, _)) = dt.vertices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert!(dt.vertex(vertex_key).is_some());
    /// assert!(dt.vertex(VertexKey::default()).is_none());
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn vertex(&self, key: VertexKey) -> Option<&Vertex<U, D>> {
        self.tri.vertex(key)
    }

    /// Returns `true` when `key` identifies a live vertex in this triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::tds::VertexKey;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((vertex_key, _)) = dt.vertices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert!(dt.contains_vertex_key(vertex_key));
    /// assert!(!dt.contains_vertex_key(VertexKey::default()));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn contains_vertex_key(&self, key: VertexKey) -> bool {
        self.tri.contains_vertex_key(key)
    }

    /// Sets the auxiliary data on a vertex, returning the previous value.
    ///
    /// This is a safe O(1) operation that modifies only the user-data field.
    /// It does not affect geometry, topology, or Delaunay invariants, so
    /// no caches are invalidated.
    ///
    /// # Returns
    ///
    /// The old `Option<U>` value when the key exists.
    ///
    /// # Errors
    ///
    /// Returns [`TdsMutationError`] if `key` does not identify a vertex in the
    /// underlying TDS.
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, Vertex, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices: [Vertex<i32, 2>; 3] = [
    ///     vertex![0.0, 0.0; data = 10i32]?,
    ///     vertex![1.0, 0.0; data = 20]?,
    ///     vertex![0.0, 1.0; data = 30]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((key, _)) = dt.vertices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let prev = dt.set_vertex_data(key, Some(99))?;
    /// assert!(prev.is_some());
    ///
    /// // Clear data
    /// let prev = dt.set_vertex_data(key, None)?;
    /// assert_eq!(prev, Some(99));
    /// assert_eq!(dt.vertex(key).map(|v| v.data()), Some(None));
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn set_vertex_data(
        &mut self,
        key: VertexKey,
        data: Option<U>,
    ) -> Result<Option<U>, TdsMutationError> {
        self.tri.tds.set_vertex_data(key, data)
    }

    /// Sets the auxiliary data on a simplex, returning the previous value.
    ///
    /// This is a safe O(1) operation that modifies only the user-data field.
    /// It does not affect geometry, topology, or Delaunay invariants, so
    /// no caches are invalidated.
    ///
    /// # Returns
    ///
    /// The old `Option<V>` value when the key exists.
    ///
    /// # Errors
    ///
    /// Returns [`TdsMutationError`] if `key` does not identify a simplex in
    /// the underlying TDS.
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).simplex_data_type::<i32>().build()?;
    /// let Some((key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let prev = dt.set_simplex_data(key, Some(42))?;
    /// assert_eq!(prev, None);
    ///
    /// // Clear data
    /// let prev = dt.set_simplex_data(key, None)?;
    /// assert_eq!(prev, Some(42));
    /// assert_eq!(dt.simplex(key).map(|s| s.data()), Some(None));
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn set_simplex_data(
        &mut self,
        key: SimplexKey,
        data: Option<V>,
    ) -> Result<Option<V>, TdsMutationError> {
        self.tri.tds.set_simplex_data(key, data)
    }

    /// Fills every existing simplex with data computed from a borrowed simplex view.
    ///
    /// This is the ergonomic follow-on step for triangulations whose simplex
    /// payload type was selected at construction time. It does not change
    /// geometry, topology, runtime keys, UUIDs, or validation generation.
    ///
    /// The method stages one replacement per simplex before writing any slot.
    /// If the callback unwinds, all original payloads remain in their slots.
    /// The entire batch is installed before any replaced payload is dropped.
    /// Side effects of user code, including interior mutations, are outside
    /// this guarantee.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulation, DelaunayTriangulationBuilder, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    ///
    /// let mut dt: DelaunayTriangulation<_, _, usize, 2> =
    ///     DelaunayTriangulationBuilder::new(&vertices)
    ///         .simplex_data_type::<usize>()
    ///         .build()?;
    /// dt.fill_simplex_data(|_, simplex| simplex.number_of_vertices());
    ///
    /// for (_, simplex) in dt.simplices() {
    ///     assert_eq!(simplex.data(), Some(&3));
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn fill_simplex_data<F>(&mut self, data_for: F)
    where
        F: FnMut(SimplexKey, &Simplex<V, D>) -> V,
    {
        self.tri.tds.fill_simplex_data(data_for);
    }

    /// Fills every existing simplex from a complete secondary map.
    ///
    /// This method clones values from the borrowed map. Use [`Self::fill_simplex_data`]
    /// to compute a new value for each simplex without cloning.
    ///
    /// Pair each payload with its simplex UUID. Slot keys alone can collide
    /// across owners, even when the payload map appears complete.
    ///
    /// The method preflights the entire map before mutating canonical simplex
    /// storage. It returns [`SimplexDataFillError::StaleSimplexData`] if the
    /// map contains a key that does not belong to this triangulation, and
    /// [`SimplexDataFillError::MissingSimplexData`] if any live simplex has no
    /// entry. Neither rejection clones any values. As with [`Self::fill_simplex_data`],
    /// all replacements are staged before commit and old payloads are dropped
    /// only after the full batch is installed.
    ///
    /// # Errors
    ///
    /// Returns [`SimplexDataFillError`] when the secondary map is stale or incomplete.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::collections::SimplexSecondaryMap;
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulation, DelaunayTriangulationBuilder, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    ///
    /// let mut dt: DelaunayTriangulation<_, _, usize, 2> =
    ///     DelaunayTriangulationBuilder::new(&vertices)
    ///         .simplex_data_type::<usize>()
    ///         .build()?;
    /// let mut data = SimplexSecondaryMap::new();
    /// for (simplex_key, simplex) in dt.simplices() {
    ///     data.insert(simplex_key, (simplex.uuid(), simplex.number_of_vertices()));
    /// }
    ///
    /// dt.try_fill_simplex_data_from(&data)?;
    /// for (_, simplex) in dt.simplices() {
    ///     assert_eq!(simplex.data(), Some(&3));
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_fill_simplex_data_from(
        &mut self,
        data: &SimplexSecondaryMap<(Uuid, V)>,
    ) -> Result<(), SimplexDataFillError>
    where
        V: Clone,
    {
        for (simplex_key, (uuid, _)) in data {
            if self
                .tri
                .tds
                .simplex(simplex_key)
                .is_none_or(|simplex| simplex.uuid() != *uuid)
            {
                return Err(SimplexDataFillError::StaleSimplexData { simplex_key });
            }
        }

        // Every supplied key is live and unique. Only a shorter map can
        // lack coverage, and we must report it before invoking V::clone.
        if data.len() < self.number_of_simplices()
            && let Some(simplex_key) = self
                .tri
                .tds
                .simplex_keys()
                .find(|&key| !data.contains_key(key))
        {
            return Err(SimplexDataFillError::MissingSimplexData { simplex_key });
        }
        self.fill_simplex_data(|key, _| data[key].1.clone());
        Ok(())
    }

    pub(crate) const fn invalidate_locate_hint_cache(&mut self) {
        self.insertion_state.last_inserted_simplex = None;
    }

    /// Revokes the proof required to replace the global Euclidean report scan.
    pub(crate) const fn invalidate_euclidean_report_domain(&mut self) {
        self.euclidean_report_domain = EuclideanDelaunayReportDomain::Unproven;
    }

    /// Returns a reference to the underlying `Triangulation` (kernel + tds).
    ///
    /// This is useful when you need to pass the triangulation to methods that
    /// expect a `&Triangulation`, such as
    /// [`ConvexHull::try_from_triangulation`](crate::geometry::algorithms::convex_hull::ConvexHull::try_from_triangulation).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::ConvexHull;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Hull(#[from] delaunay::query::ConvexHullConstructionError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices: Vec<_> = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let hull = ConvexHull::try_from_triangulation(dt.as_triangulation())?;
    /// assert_eq!(hull.number_of_facets(), 4);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn as_triangulation(&self) -> &Triangulation<K, U, V, D> {
        &self.tri
    }

    /// Consumes this Delaunay owner and returns the underlying triangulation.
    ///
    /// Use this when a workflow intentionally leaves the Delaunay-specific
    /// owner and continues with generic topology editing. This moves the
    /// canonical triangulation instead of cloning a topology snapshot.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let tri = dt.into_triangulation();
    /// assert_eq!(tri.number_of_vertices(), 3);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn into_triangulation(self) -> Triangulation<K, U, V, D> {
        self.tri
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
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let boundary_count = dt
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
    /// preserves the lower-level [`TdsError`] for diagnostics. Returns
    /// [`QueryError::TopologyInvalid`] when topology-aware boundary
    /// classification rejects the declared global topology or detects another
    /// manifold-boundary inconsistency.
    /// Individual iterator items return [`FacetError`]
    /// if a boundary facet handle cannot be reborrowed as a view.
    pub fn boundary_facets(&self) -> Result<BoundaryFacetsIter<'_, U, V, D>, QueryError> {
        self.tri.boundary_facets()
    }

    /// Returns the insertion-time global topology validation policy used by the underlying
    /// triangulation.
    ///
    /// This policy controls when Level 3 (`Triangulation::is_valid_topology()`) is run automatically
    /// during incremental insertion (as part of the topology safety net).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::validation::ValidationPolicy;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// assert_eq!(dt.validation_policy(), ValidationPolicy::ExplicitOnly);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn validation_policy(&self) -> ValidationPolicy {
        self.tri.validation_policy
    }

    /// Tries to set the insertion-time global topology validation policy used by the underlying
    /// triangulation.
    ///
    /// This affects subsequent incremental insertions. (Construction-time behavior is determined
    /// by the policy active during the builder's `build()` / `build_with_kernel()`.)
    ///
    /// # Errors
    ///
    /// Returns [`ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy`] when the
    /// requested policy is incompatible with the current topology guarantee.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError,
    /// };
    /// use delaunay::prelude::validation::{
    ///     ValidationConfigurationError, ValidationPolicy, RefinementError,
    /// };
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Incremental(#[from] DelaunayIncrementalBuilderError),
    /// #     #[error(transparent)]
    /// #     Validation(#[from] ValidationConfigurationError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let mut dt = DelaunayIncrementalBuilder::<_, (), (), 2>::new()
    ///     .finish().map_err(RefinementError::into_reason)?;
    ///
    /// dt.try_set_validation_policy(ValidationPolicy::Always)?;
    /// assert_eq!(
    ///     dt.validation_policy(),
    ///     ValidationPolicy::Always
    /// );
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn try_set_validation_policy(
        &mut self,
        policy: ValidationPolicy,
    ) -> Result<(), ValidationConfigurationError> {
        self.tri.try_set_validation_policy(policy)
    }

    /// Tries to set the topology guarantee used for Level 3 topology validation.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy`] when the
    /// requested guarantee cannot be represented with the current validation policy. Strengthening
    /// to [`TopologyGuarantee::PLManifold`] can also return
    /// [`ValidationConfigurationError::TopologyGuaranteeValidation`] when the current triangulation
    /// cannot prove the stronger Level 3 contract.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError,
    /// };
    /// use delaunay::prelude::validation::{
    ///     TopologyGuarantee, ValidationConfigurationError, RefinementError,
    /// };
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Incremental(#[from] DelaunayIncrementalBuilderError),
    /// #     #[error(transparent)]
    /// #     Validation(#[from] ValidationConfigurationError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let mut dt = DelaunayIncrementalBuilder::<_, (), (), 3>::new()
    ///     .finish().map_err(RefinementError::into_reason)?;
    /// dt.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)?;
    ///
    /// assert_eq!(dt.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn try_set_topology_guarantee(
        &mut self,
        guarantee: TopologyGuarantee,
    ) -> Result<(), ValidationConfigurationError> {
        self.tri.try_set_topology_guarantee(guarantee)
    }

    /// Returns the automatic global Delaunay validation policy.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::repair::DelaunayCheckPolicy;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// assert_eq!(dt.delaunay_check_policy(), DelaunayCheckPolicy::EndOnly);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn delaunay_check_policy(&self) -> DelaunayCheckPolicy {
        self.insertion_state.delaunay_check_policy
    }

    /// Sets the automatic global Delaunay validation policy.
    ///
    /// The new schedule applies to future insertions. Changing it runs no
    /// immediate check. Euclidean triangulations without proof of complete
    /// point-set coverage still check all vertices after each insertion that
    /// leaves simplices. A local cavity cannot rule out distant conflicts.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::repair::DelaunayCheckPolicy;
    /// use std::num::NonZeroUsize;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some(every_two) = NonZeroUsize::new(2) else {
    ///     return Ok(());
    /// };
    ///
    /// dt.set_delaunay_check_policy(DelaunayCheckPolicy::EveryN(every_two));
    /// assert_eq!(dt.delaunay_check_policy(), DelaunayCheckPolicy::EveryN(every_two));
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn set_delaunay_check_policy(&mut self, policy: DelaunayCheckPolicy) {
        self.insertion_state.delaunay_check_policy = policy;
    }
}

// =============================================================================
// CONFIGURATION & TRAVERSAL (Minimal Bounds, continued)
// =============================================================================

impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D> {
    // -------------------------------------------------------------------------
    // CONFIGURATION
    // -------------------------------------------------------------------------

    /// Returns the topology guarantee used for Level 3 topology validation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.topology_guarantee(), TopologyGuarantee::PLManifold);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn topology_guarantee(&self) -> TopologyGuarantee {
        self.tri.topology_guarantee()
    }

    /// Returns runtime global topology metadata associated with this triangulation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, GlobalTopology, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert!(dt.global_topology().is_euclidean());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn global_topology(&self) -> GlobalTopology<D> {
        self.tri.global_topology()
    }

    /// Returns the high-level topology kind (`Euclidean`, `Toroidal`, etc.).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyKind, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// assert_eq!(dt.topology_kind(), TopologyKind::Euclidean);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn topology_kind(&self) -> TopologyKind {
        self.tri.topology_kind()
    }

    /// Sets runtime global topology metadata after validating it against current topology.
    ///
    /// The update is atomic: if the current triangulation does not satisfy the
    /// requested global topology, the previous metadata is restored before the
    /// error is returned.
    ///
    /// # Errors
    ///
    /// Returns [`DelaunayTriangulationValidationError::Tds`] if lower-level
    /// structure is invalid while checking topology, or
    /// [`DelaunayTriangulationValidationError::Triangulation`] when Level 3
    /// topology violates the requested metadata, for example when Euclidean
    /// boundary facets are relabeled as closed spherical or toroidal topology,
    /// [`DelaunayTriangulationValidationError::Realization`] when Level 4 rejects
    /// the requested realization model, or
    /// [`DelaunayTriangulationValidationError::VerificationFailed`] when Level 5
    /// Delaunay validation fails. The previous topology metadata is restored
    /// before the error is returned.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, GlobalTopology, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// dt.try_set_global_topology(GlobalTopology::Euclidean)?;
    /// assert!(dt.global_topology().is_euclidean());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn try_set_global_topology(
        &mut self,
        global_topology: GlobalTopology<D>,
    ) -> Result<(), DelaunayTriangulationValidationError>
    where
        K: Kernel<D, Scalar = f64>,
    {
        let previous_topology = self.global_topology();
        if previous_topology == global_topology {
            return Ok(());
        }
        let previous_report_domain = self.euclidean_report_domain;
        match self.tri.try_set_global_topology(global_topology) {
            Ok(()) => {
                self.invalidate_euclidean_report_domain();
                if let Err(error) = self.is_valid_delaunay() {
                    self.tri.global_topology = previous_topology;
                    self.euclidean_report_domain = previous_report_domain;
                    return Err(error);
                }
                Ok(())
            }
            Err(InvariantError::Tds { source: err }) => Err(err.into()),
            Err(InvariantError::Triangulation { source: err }) => Err(err.into()),
            Err(InvariantError::Realization { source: err }) => Err(err.into()),
            Err(InvariantError::Delaunay { source: err }) => Err(err),
        }
    }

    /// Returns an iterator over all facets in the triangulation.
    ///
    /// Delegates to the underlying `Triangulation` layer. This provides
    /// efficient access to all facets without pre-allocating a vector.
    ///
    /// # Returns
    ///
    /// An iterator yielding `Result<FacetView, FacetError>` items for all facets.
    ///
    /// Individual iterator items return
    /// [`FacetError`] if a facet view cannot be
    /// constructed from the current TDS state.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let facet_count = dt
    ///     .facets()
    ///     .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))?;
    /// assert_eq!(facet_count, 4); // Tetrahedron has 4 facets
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn facets(&self) -> AllFacetsIter<'_, U, V, D> {
        self.tri.facets()
    }

    /// Returns an iterator over all facets of one simplex.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::simplex_facets`](crate::Triangulation::simplex_facets).
    ///
    /// # Errors
    ///
    /// Returns [`FacetError`] if `simplex_key` is missing or this dimension
    /// cannot be represented by public facet-index storage.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(dt.simplex_facets(simplex_key)?.count(), 4);
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplex_facets(
        &self,
        simplex_key: SimplexKey,
    ) -> Result<SimplexFacetsIter<'_, U, V, D>, FacetError> {
        self.tri.simplex_facets(simplex_key)
    }

    /// Validates and returns a simplex-local facet handle.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::facet_handle`](crate::Triangulation::facet_handle).
    ///
    /// # Errors
    ///
    /// Returns [`FacetError`] if `simplex_key` is missing or `facet_index` is
    /// outside the simplex's local facet range.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let facet = dt.facet_handle(simplex_key, 0)?;
    /// assert_eq!(facet.simplex_key(), simplex_key);
    /// # Ok(())
    /// # }
    /// ```
    pub fn facet_handle(
        &self,
        simplex_key: SimplexKey,
        facet_index: u8,
    ) -> Result<FacetHandle, FacetError> {
        self.tri.facet_handle(simplex_key, facet_index)
    }

    /// Revalidates a facet handle and returns a borrowed facet view.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::facet_view`](crate::Triangulation::facet_view).
    ///
    /// # Errors
    ///
    /// Returns [`FacetError`] if the handle is stale or no longer identifies a
    /// live simplex-local facet.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    /// let facet = dt.facet_handle(simplex_key, 0)?;
    ///
    /// let view = dt.facet_view(facet)?;
    /// assert_eq!(view.handle(), facet);
    /// # Ok(())
    /// # }
    /// ```
    pub fn facet_view(&self, facet: FacetHandle) -> Result<FacetView<'_, U, V, D>, FacetError> {
        self.tri.facet_view(facet)
    }

    /// Builds the owner-bound facet-to-simplices incidence index.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::facet_incidence_index`](crate::Triangulation::facet_incidence_index).
    ///
    /// # Errors
    ///
    /// Returns [`TdsError`] if the triangulation's facet incidence is
    /// structurally inconsistent.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let index = dt.facet_incidence_index()?;
    /// assert_eq!(index.iter().filter(|facet| facet.is_one_sided()).count(), 3);
    /// # Ok(())
    /// # }
    /// ```
    pub fn facet_incidence_index(&self) -> Result<FacetToSimplicesIndex<'_, U, V, D>, TdsError> {
        self.tri.facet_incidence_index()
    }

    /// Returns unique topology ridge candidates in the triangulation.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::ridges`](crate::Triangulation::ridges).
    /// It yields [`RidgeCandidate`] values: in 2D, ridges are vertices; in 3D,
    /// ridges are edges.
    ///
    /// # Errors
    ///
    /// Individual iterator items return [`QueryError::InvalidRidgeCandidate`] if
    /// stored simplex vertices cannot form a valid codimension-two ridge.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// assert_eq!(dt.ridges().try_fold(0_usize, |count, ridge| ridge.map(|_| count + 1))?, 3);
    /// # Ok(())
    /// # }
    /// ```
    pub fn ridges(&self) -> impl Iterator<Item = Result<RidgeCandidate<D>, QueryError>> + '_ {
        self.tri.ridges()
    }

    /// Returns simplex-local ridge handles for `K3` Pachner moves.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::ridge_handles`](crate::Triangulation::ridge_handles).
    /// Dimensions below 3 have no `K3` Pachner ridge candidates and yield an
    /// empty iterator.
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
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// assert_eq!(
    ///     dt.ridge_handles()
    ///         .try_fold(0_usize, |count, ridge| ridge.map(|_| count + 1))?,
    ///     6,
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn ridge_handles(&self) -> impl Iterator<Item = Result<RidgeHandle, QueryError>> + '_ {
        self.tri.ridge_handles()
    }

    /// Validates and returns a simplex-local ridge handle.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::ridge_handle`](crate::Triangulation::ridge_handle).
    ///
    /// # Errors
    ///
    /// Returns [`FlipError`] if the dimension does not support ridge flips, the
    /// simplex key is missing, or either omitted vertex index is invalid.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let ridge = dt.ridge_handle(simplex_key, 0, 1)?;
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
        self.tri.ridge_handle(simplex_key, omit_a, omit_b)
    }

    /// Revalidates a ridge candidate and returns a borrowed ridge query.
    ///
    /// Unlike [`DelaunayTriangulation::ridge_view`], the query permits an empty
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
    /// let ridges = dt.ridges().collect::<Result<Vec<_>, _>>()?;
    /// assert_eq!(ridges.len(), 3);
    /// for ridge in ridges {
    ///     let query = dt.ridge_query(&ridge)?;
    ///     assert!(!query.incident_simplices().is_empty());
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn ridge_query(
        &self,
        ridge_candidate: &RidgeCandidate<D>,
    ) -> Result<RidgeQuery<'_, U, V, D>, ManifoldError> {
        self.tri.ridge_query(ridge_candidate)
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
    /// let ridges = dt.ridges().collect::<Result<Vec<_>, _>>()?;
    /// assert_eq!(ridges.len(), 3);
    /// for ridge in ridges {
    ///     let view = dt.ridge_view(&ridge)?;
    ///     assert_eq!(view.ridge_candidate(), &ridge);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn ridge_view(
        &self,
        ridge_candidate: &RidgeCandidate<D>,
    ) -> Result<RidgeView<'_, U, V, D>, ManifoldError> {
        self.tri.ridge_view(ridge_candidate)
    }

    /// Builds a lifetime-bound adjacency view for fast repeated topology queries.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::adjacency`](crate::Triangulation::adjacency). Prefer
    /// the narrower [`DelaunayTriangulation::incidence`](Self::incidence),
    /// [`DelaunayTriangulation::build_edge_index`](Self::build_edge_index), or
    /// [`DelaunayTriangulation::build_simplex_neighbor_index`](Self::build_simplex_neighbor_index)
    /// when a caller only needs one topology query family.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying triangulation data structure is internally inconsistent
    /// (e.g., a simplex references a missing vertex key or a missing neighbor simplex key).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::*;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let adjacency = dt.adjacency()?;
    ///
    /// assert_eq!(adjacency.number_of_edges(), 6);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn adjacency(&self) -> Result<TriangulationAdjacency<'_, D>, TopologyIndexBuildError> {
        self.as_triangulation().adjacency()
    }

    /// Borrows the canonical vertex→simplices incidence relation.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::incidence`](crate::Triangulation::incidence).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((vertex_key, _)) = dt.vertices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let incidence = dt.incidence();
    /// assert_eq!(incidence.number_of_adjacent_simplices(vertex_key), 1);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub const fn incidence(&self) -> IncidenceView<'_> {
        self.as_triangulation().incidence()
    }

    /// Builds only the derived vertex→edge index for this triangulation snapshot.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::build_edge_index`](crate::Triangulation::build_edge_index).
    ///
    /// # Errors
    ///
    /// Returns an error if a simplex references a missing vertex key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let edge_index = dt.build_edge_index()?;
    /// assert_eq!(edge_index.number_of_edges(), 6);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn build_edge_index(&self) -> Result<EdgeIndex<'_, D>, TopologyIndexBuildError> {
        self.as_triangulation().build_edge_index()
    }

    /// Builds only the derived simplex→neighbor index for this triangulation snapshot.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::build_simplex_neighbor_index`](crate::Triangulation::build_simplex_neighbor_index).
    ///
    /// # Errors
    ///
    /// Returns an error if a simplex references a missing neighbor key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let neighbor_index = dt.build_simplex_neighbor_index()?;
    /// assert_eq!(neighbor_index.number_of_simplex_neighbors(simplex_key), 0);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn build_simplex_neighbor_index(
        &self,
    ) -> Result<SimplexNeighborIndex<'_>, TopologyIndexBuildError> {
        self.as_triangulation().build_simplex_neighbor_index()
    }

    /// Returns an iterator over all unique edges in the triangulation.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::edges`](crate::Triangulation::edges).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::*;
    /// use std::collections::HashSet;
    ///
    /// // A single 3D tetrahedron has 6 unique edges.
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let edges: HashSet<_> = dt.edges().collect();
    /// assert_eq!(edges.len(), 6);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// The owned keys describe the topology at collection time. Payload changes
    /// do not invalidate them. Resolve them again after topology changes.
    pub fn edges(&self) -> impl Iterator<Item = EdgeKey<D>> + use<K, U, V, D> {
        self.as_triangulation().edges()
    }

    /// Validates and returns an edge key for two live vertices.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::edge_key`](crate::Triangulation::edge_key).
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
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((_simplex_key, simplex)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let edge = dt.edge_key(simplex.vertices()[0], simplex.vertices()[1])?;
    /// assert!(dt.edges().any(|candidate| candidate == edge));
    /// # Ok(())
    /// # }
    /// ```
    pub fn edge_key(&self, a: VertexKey, b: VertexKey) -> Result<EdgeKey<D>, EdgeKeyError> {
        self.as_triangulation().edge_key(a, b)
    }

    /// Selects an edge by two local vertex slots of a stored simplex.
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
    /// for (key, _) in dt.simplices() {
    ///     let edge = dt.edge_key_from_simplex(key, [0, 1])?;
    ///     assert_eq!(edge.displacement(), [0, 0]);
    /// }
    /// # Ok::<(), DelaunayError>(())
    /// ```
    pub fn edge_key_from_simplex(
        &self,
        simplex_key: SimplexKey,
        vertices: [usize; 2],
    ) -> Result<EdgeKey<D>, EdgeKeyError> {
        self.as_triangulation()
            .edge_key_from_simplex(simplex_key, vertices)
    }

    /// Revalidates an edge key and returns a borrowed edge view.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::edge_view`](crate::Triangulation::edge_view).
    ///
    /// # Errors
    ///
    /// Returns [`EdgeKeyError`] if the key is stale or the maintained incidence
    /// relation cannot prove a live edge star.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((_simplex_key, simplex)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let key = dt.edge_key(simplex.vertices()[0], simplex.vertices()[1])?;
    /// let view = dt.edge_view(key)?;
    /// assert_eq!(view.key(), key);
    /// # Ok(())
    /// # }
    /// ```
    pub fn edge_view(&self, edge: EdgeKey<D>) -> Result<EdgeView<'_, U, V, D>, EdgeKeyError> {
        self.as_triangulation().edge_view(edge)
    }

    /// Returns an iterator over all unique edges incident to a vertex.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::incident_edges`](crate::Triangulation::incident_edges).
    ///
    /// If `v` is not present in this triangulation, the iterator is empty.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::*;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((v0, _)) = dt.vertices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// // In a tetrahedron, each vertex has degree 3.
    /// assert_eq!(dt.incident_edges(v0).count(), 3);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// The owned keys describe the topology at collection time. Payload changes
    /// do not invalidate them. Resolve them again after topology changes.
    pub fn incident_edges(
        &self,
        v: VertexKey,
    ) -> impl Iterator<Item = EdgeKey<D>> + use<K, U, V, D> {
        self.as_triangulation().incident_edges(v)
    }

    /// Returns an iterator over all neighbors of a simplex.
    ///
    /// Boundary facets are omitted (only existing neighbors are yielded). If `c` is not
    /// present, the iterator is empty.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::simplex_neighbors`](crate::Triangulation::simplex_neighbors).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::*;
    ///
    /// // A single tetrahedron has no simplex neighbors.
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    ///
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    /// assert_eq!(dt.simplex_neighbors(simplex_key).count(), 0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplex_neighbors(&self, c: SimplexKey) -> impl Iterator<Item = SimplexKey> + '_ {
        self.as_triangulation().simplex_neighbors(c)
    }

    /// Locates a point in this triangulation using the triangulation's kernel.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::locate`](crate::Triangulation::locate).
    /// Only Euclidean coordinate models are supported; periodic location needs
    /// aligned covering-space charts and returns a typed error.
    ///
    /// # Errors
    ///
    /// Returns [`LocateError::UnsupportedTopology`] for non-Euclidean owners,
    /// or another [`LocateError`] if structural data or predicates fail.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::algorithms::LocateResult;
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::geometry::Point;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let query = Point::try_from([0.2, 0.2])?;
    ///
    /// let location = dt.locate(&query, None)?;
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
        self.as_triangulation().locate(point, hint)
    }

    /// Locates a point and returns facet-walk traversal statistics.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::locate_with_stats`](crate::Triangulation::locate_with_stats).
    /// Only Euclidean coordinate models are supported.
    ///
    /// # Errors
    ///
    /// Returns [`LocateError::UnsupportedTopology`] for non-Euclidean owners,
    /// or another [`LocateError`] if structural data or predicates fail.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::geometry::Point;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let query = Point::try_from([0.2, 0.2])?;
    ///
    /// let (_location, stats) = dt.locate_with_stats(&query, None)?;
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
        self.as_triangulation().locate_with_stats(point, hint)
    }

    /// Finds the conflict region for inserting `point` from a known start simplex.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::find_conflict_region`](crate::Triangulation::find_conflict_region).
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
    /// use delaunay::prelude::algorithms::LocateResult;
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::geometry::Point;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let query = Point::try_from([0.2, 0.2])?;
    ///
    /// if let LocateResult::InsideSimplex(start) = dt.locate(&query, None)? {
    ///     let conflict = dt.find_conflict_region(&query, start)?;
    ///     assert!(!conflict.is_empty());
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
        self.as_triangulation()
            .find_conflict_region(point, start_simplex)
    }

    /// Returns a slice view of a simplex's vertex keys.
    ///
    /// This is a zero-allocation accessor that validates the simplex key and
    /// referenced vertex keys before lending the canonical slice.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::simplex_vertices`](crate::Triangulation::simplex_vertices).
    ///
    /// # Errors
    ///
    /// Returns [`TdsError`] if `c` does not identify a simplex in this
    /// triangulation, or if the simplex references a missing vertex key.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::*;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    /// let simplex_vertices = dt.simplex_vertices(simplex_key)?;
    /// assert_eq!(simplex_vertices.len(), 3); // D+1 for a 2D simplex
    /// # Ok(())
    /// # }
    /// ```
    pub fn simplex_vertices(&self, c: SimplexKey) -> Result<&[VertexKey], TdsError> {
        self.as_triangulation().simplex_vertices(c)
    }

    /// Returns a slice view of a vertex's coordinates.
    ///
    /// This is a zero-allocation accessor. If `v` is not present, returns `None`.
    ///
    /// This is a convenience wrapper around
    /// [`Triangulation::vertex_coords`](crate::Triangulation::vertex_coords).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    /// use delaunay::prelude::query::*;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    ///
    /// // Find the key for a known vertex by matching coordinates.
    /// let Some(v_key) = dt
    ///     .vertices()
    ///     .find_map(|(vk, _)| (dt.vertex_coords(vk)? == [1.0, 0.0]).then_some(vk))
    /// else {
    ///     return Ok(());
    /// };
    ///
    /// assert_eq!(dt.vertex_coords(v_key), Some([1.0, 0.0].as_slice()));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn vertex_coords(&self, v: VertexKey) -> Option<&[f64]> {
        self.as_triangulation().vertex_coords(v)
    }
}

// =============================================================================
// 2D SIMPLEX-LOCAL INCIDENCE QUERIES
// =============================================================================

impl<K, U, V> DelaunayTriangulation<K, U, V, 2> {
    /// Returns one simplex-local facet handle for an interior 2D edge.
    ///
    /// In 2D, a cell is a triangle and each cell facet is an edge. This query
    /// maps a live interior [`EdgeKey`] to one of the two incident
    /// [`FacetHandle`] values that can be passed to local-edit APIs such as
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
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((_simplex_key, simplex)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let boundary_edge = dt.edge_key(simplex.vertices()[0], simplex.vertices()[1])?;
    /// assert!(dt.try_interior_facet_for_edge_2d(boundary_edge)?.is_none());
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn try_interior_facet_for_edge_2d(
        &self,
        edge: EdgeKey<2>,
    ) -> Result<Option<FacetHandle>, EdgeKeyError> {
        self.as_triangulation().try_interior_facet_for_edge_2d(edge)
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
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = [
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let Some((_simplex_key, simplex)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let boundary_edge = dt.edge_key(simplex.vertices()[0], simplex.vertices()[1])?;
    /// assert_eq!(dt.try_incident_facets_to_edge_2d(boundary_edge)?.count(), 1);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    ///
    /// The returned handles are owned snapshots of the original topology.
    pub fn try_incident_facets_to_edge_2d(
        &self,
        edge: EdgeKey<2>,
    ) -> Result<impl Iterator<Item = FacetHandle> + use<K, U, V>, EdgeKeyError> {
        self.as_triangulation().try_incident_facets_to_edge_2d(edge)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    use crate::builder::DelaunayTriangulationBuilder;
    use crate::construction::{ConstructionOptions, DelaunayError, DelaunayResult, RetryPolicy};
    use crate::core::operations::DelaunayInsertionState;
    use crate::core::tds::Tds;
    use crate::draft::DelaunayTriangulationDraft;
    use crate::geometry::kernel::{AdaptiveKernel, ExactPredicates, FastKernel};
    use crate::geometry::util::safe_usize_to_scalar;
    use crate::tests::{standard_delaunay_simplex, test_tracing};
    use crate::topology::traits::GlobalTopologyModelError;
    use crate::topology::traits::topological_space::ToroidalConstructionMode;
    use crate::triangulation::realization::TriangulationRealizationValidationError;
    use crate::triangulation::validation::TriangulationValidationError;
    use crate::vertex;

    use approx::assert_relative_eq;
    use slotmap::KeyData;

    use std::iter::once;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::{assert_matches, collections::HashSet, num::NonZeroUsize};

    impl<K, U, V, const D: usize> DelaunayTriangulation<K, U, V, D> {
        /// Returns the kernel to crate-internal test fixtures.
        #[must_use]
        pub(crate) const fn kernel(&self) -> &K {
            &self.tri.kernel
        }

        fn invalidate_repair_caches(&mut self) {
            self.invalidate_locate_hint_cache();
            self.spatial_index = None;
        }

        /// Returns mutable TDS access to crate-internal malformed-state fixtures.
        pub(crate) fn tds_mut_for_repair(&mut self) -> &mut Tds<U, V, D> {
            self.invalidate_repair_caches();
            self.invalidate_euclidean_report_domain();
            &mut self.tri.tds
        }
    }

    struct Payload;
    #[derive(Clone)]
    struct CloneOnly;

    /// Exercises both public owners against certified periodic seam queries.
    fn assert_periodic_locate_rejected<const D: usize>(vertices: &[Vertex<(), D>])
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        assert!(vertices.iter().all(|vertex| {
            vertex
                .point()
                .coords()
                .iter()
                .all(|&coordinate| coordinate > 0.0 && coordinate < 1.0)
        }));
        let options = ConstructionOptions::default().with_retry_policy(RetryPolicy::Shuffled {
            attempts: NonZeroUsize::new(24).unwrap(),
            base_seed: Some(0x210_0557),
        });
        let dt: DelaunayTriangulation<_, (), (), D> = DelaunayTriangulationBuilder::new(vertices)
            .try_toroidal([1.0; D])
            .unwrap()
            .construction_options(options)
            .build()
            .unwrap();
        // The builder certifies the quotient through Levels 1–4 and then performs
        // strict Level 5 refinement. Querying this unchanged owner retains that
        // evidence; repeating cumulative validation would redo periodic pair checks.
        assert!(dt.global_topology().is_periodic());
        assert!(dt.number_of_simplices() > 0);
        assert!(dt.vertices().all(|(_, vertex)| {
            vertex
                .point()
                .coords()
                .iter()
                .all(|&coordinate| coordinate > 0.0 && coordinate < 1.0)
        }));
        let tri = dt.as_triangulation();
        // These three representatives denote the same point of the unit torus.
        // Zero also lies outside the convex hull of the stored positive coordinates.
        for coords in [[0.0; D], [1.0; D], [-1.0; D]] {
            let point = Point::try_new(coords).unwrap();
            let hints = once(None).chain(dt.simplices().map(|(key, _)| Some(key)));
            for hint in hints {
                for result in [dt.locate(&point, hint), tri.locate(&point, hint)] {
                    assert_matches!(
                        result,
                        Err(LocateError::UnsupportedTopology {
                            topology: TopologyKind::Toroidal
                        })
                    );
                }
                for result in [
                    dt.locate_with_stats(&point, hint),
                    tri.locate_with_stats(&point, hint),
                ] {
                    assert_matches!(
                        result,
                        Err(LocateError::UnsupportedTopology {
                            topology: TopologyKind::Toroidal
                        })
                    );
                }
            }
        }
    }

    #[test]
    fn locate_rejects_certified_periodic_t2_seams() {
        let vertices = [
            vertex!([0.20, 0.30]).unwrap(),
            vertex!([0.80, 0.10]).unwrap(),
            vertex!([0.50, 0.70]).unwrap(),
            vertex!([0.10, 0.90]).unwrap(),
            vertex!([0.60, 0.40]).unwrap(),
            vertex!([0.30, 0.50]).unwrap(),
            vertex!([0.90, 0.20]).unwrap(),
        ];
        assert_periodic_locate_rejected(&vertices);
    }

    #[cfg(feature = "slow-tests")]
    #[test]
    fn locate_rejects_certified_periodic_t3_seams() {
        let vertices = [
            vertex!([0.20, 0.30, 0.40]).unwrap(),
            vertex!([0.80, 0.10, 0.20]).unwrap(),
            vertex!([0.50, 0.70, 0.60]).unwrap(),
            vertex!([0.10, 0.90, 0.30]).unwrap(),
            vertex!([0.60, 0.40, 0.80]).unwrap(),
            vertex!([0.30, 0.50, 0.90]).unwrap(),
            vertex!([0.90, 0.20, 0.60]).unwrap(),
        ];
        assert_periodic_locate_rejected(&vertices);
    }

    /// Asserts that the simplex barycenter of the standard fixture is `1 / (D + 1)`.
    fn assert_standard_simplex_barycenter<const D: usize>()
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        let dt = standard_delaunay_simplex::<D>();
        let (simplex_key, _) = dt
            .simplices()
            .next()
            .expect("standard simplex fixture should contain one simplex");

        let barycenter = dt
            .simplex_barycenter(simplex_key)
            .expect("standard simplex barycenter should be computable");
        let divisor = safe_usize_to_scalar(D + 1).expect("small dimension fits in f64");
        for &coordinate in barycenter.coords() {
            assert_relative_eq!(coordinate, 1.0 / divisor, epsilon = 1e-15);
        }
    }

    /// Builds a periodic image-point simplex whose lifted barycenter must wrap into the unit cell.
    fn periodic_image_point_barycenter_fixture() -> (
        DelaunayTriangulation<FastKernel<f64>, (), (), 2>,
        SimplexKey,
    ) {
        let topology = GlobalTopology::try_toroidal(
            [1.0_f64, 1.0_f64],
            ToroidalConstructionMode::PeriodicImagePoint,
        )
        .expect("unit toroidal domain is valid");
        let mut dt: DelaunayTriangulation<FastKernel<f64>, (), (), 2> =
            DelaunayTriangulation::new_unverified_for_test(
                FastKernel::new(),
                TopologyGuarantee::Pseudomanifold,
                topology,
            );
        let a = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.9, 0.1]).unwrap())
            .unwrap();
        let b = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.8, 0.1]).unwrap())
            .unwrap();
        let c = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.9, 0.9]).unwrap())
            .unwrap();
        let mut simplex = Simplex::try_new_with_data(vec![a, b, c], None).unwrap();
        simplex
            .set_periodic_vertex_offsets(vec![[0_i8, 0_i8], [1_i8, 0_i8], [0_i8, 0_i8]])
            .unwrap();
        let simplex_key = dt.tri.tds.insert_simplex_with_mapping(simplex).unwrap();
        (dt, simplex_key)
    }

    macro_rules! gen_simplex_barycenter_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<simplex_barycenter_matches_standard_simplex_centroid_ $dim d>]() {
                    assert_standard_simplex_barycenter::<$dim>();
                }
            }
        };
    }

    gen_simplex_barycenter_tests!(2);
    gen_simplex_barycenter_tests!(3);
    gen_simplex_barycenter_tests!(4);
    gen_simplex_barycenter_tests!(5);

    #[test]
    fn simplex_barycenter_wraps_periodic_lifted_average() {
        let (dt, simplex_key) = periodic_image_point_barycenter_fixture();

        let barycenter = dt
            .simplex_barycenter(simplex_key)
            .expect("periodic simplex barycenter should be computable");

        assert_relative_eq!(barycenter.coords()[0], 0.2, epsilon = 1e-15);
        assert_relative_eq!(barycenter.coords()[1], 11.0 / 30.0, epsilon = 1e-15);
    }

    #[test]
    fn simplex_barycenter_avoids_overflowing_intermediate_sum() {
        let huge = f64::MAX / 2.0;
        let mut dt: DelaunayTriangulation<FastKernel<f64>, (), (), 2> =
            DelaunayTriangulation::with_empty_kernel(FastKernel::new());
        let a = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([huge, huge]).unwrap())
            .unwrap();
        let b = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([huge, huge]).unwrap())
            .unwrap();
        let c = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([huge, huge]).unwrap())
            .unwrap();
        let simplex = Simplex::try_new_with_data(vec![a, b, c], None).unwrap();
        let simplex_key = dt.tri.tds.insert_simplex_with_mapping(simplex).unwrap();

        let barycenter = dt
            .simplex_barycenter(simplex_key)
            .expect("finite simplex barycenter should remain finite");

        for &coordinate in barycenter.coords() {
            assert!(coordinate.is_finite());
            assert_relative_eq!(coordinate, huge, max_relative = 1e-15);
        }
    }

    #[test]
    fn simplex_barycenter_retains_a_constant_maximum_coordinate() {
        let mut dt: DelaunayTriangulation<FastKernel<f64>, (), (), 2> =
            DelaunayTriangulation::with_empty_kernel(FastKernel::new());
        let a = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([f64::MAX, 0.0]).unwrap())
            .unwrap();
        let b = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([f64::MAX, 0.25]).unwrap())
            .unwrap();
        let c = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([f64::MAX, 0.75]).unwrap())
            .unwrap();
        let simplex = Simplex::try_new_with_data(vec![a, b, c], None).unwrap();
        let simplex_key = dt.tri.tds.insert_simplex_with_mapping(simplex).unwrap();

        // Averaging three identical finite coordinates must preserve their bits.
        let mean = dt.simplex_barycenter(simplex_key).unwrap();
        assert_eq!(
            mean.coords().map(f64::to_bits),
            [f64::MAX, 1.0 / 3.0].map(f64::to_bits)
        );
    }

    #[test]
    fn simplex_barycenter_rejects_stale_simplex_key() {
        let dt: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::empty();
        let stale = SimplexKey::from(KeyData::from_ffi(0xCAFE));

        assert_matches!(
            dt.simplex_barycenter(stale),
            Err(SimplexBarycenterError::MissingSimplex { simplex_key }) if simplex_key == stale
        );
    }

    #[test]
    fn simplex_barycenter_rejects_malformed_simplex_arity() {
        let mut dt = standard_delaunay_simplex::<2>();
        let (simplex_key, _) = dt
            .simplices()
            .next()
            .expect("standard simplex fixture should contain one simplex");
        let extra_vertex_key = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([2.0, 2.0]).unwrap())
            .expect("extra finite vertex should insert into test storage");
        dt.tri
            .tds
            .push_first_simplex_vertex_key_storage_only_for_test(extra_vertex_key);

        assert_matches!(
            dt.simplex_barycenter(simplex_key),
            Err(SimplexBarycenterError::InvalidSimplexArity {
                simplex_key: key,
                expected: 3,
                actual: 4,
            }) if key == simplex_key
        );
    }

    #[test]
    fn simplex_barycenter_rejects_missing_referenced_vertex() {
        let mut dt = standard_delaunay_simplex::<2>();
        let (simplex_key, simplex) = dt
            .simplices()
            .next()
            .expect("standard simplex fixture should contain one simplex");
        let removed_vertex_key = simplex.vertices()[0];
        dt.tri
            .tds
            .remove_vertex_storage_only_for_test(removed_vertex_key);

        assert_matches!(
            dt.simplex_barycenter(simplex_key),
            Err(SimplexBarycenterError::MissingVertex {
                simplex_key: key,
                vertex_key,
            }) if key == simplex_key && vertex_key == removed_vertex_key
        );
    }

    #[test]
    fn simplex_barycenter_rejects_periodic_offset_count_mismatch() {
        let (mut dt, simplex_key) = periodic_image_point_barycenter_fixture();
        dt.tri
            .tds
            .set_first_simplex_periodic_offsets_storage_only_for_test(Some(
                vec![[0_i8, 0_i8], [1_i8, 0_i8]].into(),
            ));

        assert_matches!(
            dt.simplex_barycenter(simplex_key),
            Err(SimplexBarycenterError::PeriodicOffsetCountMismatch {
                simplex_key: key,
                offset_count: 2,
                vertex_count: 3,
            }) if key == simplex_key
        );
    }

    #[test]
    fn simplex_barycenter_wraps_a_constant_maximum_coordinate() {
        let topology = GlobalTopology::try_toroidal(
            [1.0_f64, 1.0_f64],
            ToroidalConstructionMode::PeriodicImagePoint,
        )
        .expect("unit toroidal domain is valid");
        let mut dt: DelaunayTriangulation<FastKernel<f64>, (), (), 2> =
            DelaunayTriangulation::new_unverified_for_test(
                FastKernel::new(),
                TopologyGuarantee::Pseudomanifold,
                topology,
            );
        let a = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([f64::MAX, 0.0]).unwrap())
            .unwrap();
        let b = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([f64::MAX, 0.25]).unwrap())
            .unwrap();
        let c = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([f64::MAX, 0.75]).unwrap())
            .unwrap();
        let simplex = Simplex::try_new_with_data(vec![a, b, c], None).unwrap();
        let simplex_key = dt.tri.tds.insert_simplex_with_mapping(simplex).unwrap();

        // MAX is an integer, so the exact mean wraps to zero modulo one.
        let mean = dt.simplex_barycenter(simplex_key).unwrap();
        assert_eq!(
            mean.coords().map(f64::to_bits),
            [0.0, 1.0 / 3.0].map(f64::to_bits)
        );
    }

    #[test]
    fn simplex_barycenter_reports_periodic_vertex_lift_failure() {
        let topology = GlobalTopology::try_toroidal(
            [f64::MAX, 1.0_f64],
            ToroidalConstructionMode::PeriodicImagePoint,
        )
        .expect("huge finite toroidal domain is valid");
        let mut dt: DelaunayTriangulation<FastKernel<f64>, (), (), 2> =
            DelaunayTriangulation::new_unverified_for_test(
                FastKernel::new(),
                TopologyGuarantee::Pseudomanifold,
                topology,
            );
        let overflowing_vertex_key = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([f64::MAX, 0.25]).unwrap())
            .unwrap();
        let b = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.25]).unwrap())
            .unwrap();
        let c = dt
            .tri
            .tds
            .insert_vertex_with_mapping(vertex!([0.0, 0.75]).unwrap())
            .unwrap();
        let mut simplex = Simplex::try_new_with_data(vec![overflowing_vertex_key, b, c], None)
            .expect("distinct vertex keys form a simplex fixture");
        simplex
            .set_periodic_vertex_offsets(vec![[1_i8, 0_i8], [0_i8, 0_i8], [0_i8, 0_i8]])
            .expect("offset arity matches simplex vertices");
        let simplex_key = dt.tri.tds.insert_simplex_with_mapping(simplex).unwrap();

        assert_matches!(
            dt.simplex_barycenter(simplex_key),
            Err(SimplexBarycenterError::VertexLift {
                simplex_key: key,
                vertex_key,
                source: GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, value },
            }) if key == simplex_key
                && vertex_key == overflowing_vertex_key
                && value.is_infinite()
                && value.is_sign_positive()
        );
    }

    #[test]
    fn test_set_topology_guarantee_updates_underlying_triangulation() {
        let _tracing = test_tracing("warn");
        let mut dt: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::empty();

        assert_eq!(dt.topology_guarantee(), TopologyGuarantee::PLManifold);
        assert_eq!(dt.tri.topology_guarantee, TopologyGuarantee::PLManifold);

        dt.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();
        assert_eq!(dt.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
        assert_eq!(dt.tri.topology_guarantee, TopologyGuarantee::Pseudomanifold);
    }

    #[test]
    fn test_try_global_topology_setter_rejects_closed_metadata_for_euclidean_boundary() {
        let _tracing = test_tracing("warn");
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        assert!(dt.euclidean_report_domain.supports_local_certificate());

        let err = dt
            .try_set_global_topology(GlobalTopology::Spherical)
            .unwrap_err();

        assert_matches!(
            err,
            DelaunayTriangulationValidationError::Triangulation { source }
                if matches!(
                    &*source,
                    TriangulationValidationError::BoundaryFacetInClosedTopology {
                        topology: TopologyKind::Spherical,
                        ..
                    }
                )
        );
        assert_eq!(dt.global_topology(), GlobalTopology::Euclidean);
        assert!(dt.euclidean_report_domain.supports_local_certificate());
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn idempotent_global_topology_set_preserves_euclidean_report_domain() {
        let mut dt = standard_delaunay_simplex::<2>();
        assert!(dt.euclidean_report_domain.supports_local_certificate());

        dt.try_set_global_topology(GlobalTopology::Euclidean)
            .unwrap();

        assert!(dt.euclidean_report_domain.supports_local_certificate());
    }

    #[test]
    fn unsupported_global_topology_change_preserves_euclidean_report_domain() {
        let mut dt: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::empty();
        dt.euclidean_report_domain = EuclideanDelaunayReportDomain::CompletePointSet;

        let error = dt
            .try_set_global_topology(GlobalTopology::Hyperbolic)
            .expect_err("unsupported Level 4 metadata must be rejected");

        assert_matches!(
            error,
            DelaunayTriangulationValidationError::Realization { source }
                if matches!(
                    source.as_ref(),
                    TriangulationRealizationValidationError::UnsupportedTopology {
                        topology: TopologyKind::Hyperbolic,
                        dimension: 2,
                    }
                )
        );
        assert_eq!(dt.global_topology(), GlobalTopology::Euclidean);
        assert!(dt.euclidean_report_domain.supports_local_certificate());
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn level_five_topology_change_rejection_restores_topology_and_report_domain() {
        let vertices = [
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([0.55, 0.55]).unwrap(),
        ];
        let simplices = [vec![0, 1, 2], vec![1, 2, 3]];
        let triangulation =
            DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, &simplices)
                .expect("non-Delaunay fixture connectivity should parse")
                .build_triangulation()
                .expect("non-Delaunay fixture should satisfy Levels 1–4");
        let mut dt = DelaunayTriangulationDraft::from_triangulation(triangulation)
            .into_unproven_delaunay_for_test();
        dt.tri.global_topology = GlobalTopology::Spherical;
        dt.euclidean_report_domain = EuclideanDelaunayReportDomain::CompletePointSet;
        let previous_topology = dt.global_topology();
        let previous_report_domain = dt.euclidean_report_domain;

        let error = dt
            .try_set_global_topology(GlobalTopology::Euclidean)
            .expect_err("the Level 5-invalid fixture must reject Euclidean promotion");

        assert_matches!(
            error,
            DelaunayTriangulationValidationError::VerificationFailed { .. }
        );
        assert_eq!(dt.global_topology(), previous_topology);
        assert_eq!(dt.euclidean_report_domain, previous_report_domain);
    }

    #[test]
    fn mutable_repair_tds_access_invalidates_euclidean_report_domain() {
        let mut dt = standard_delaunay_simplex::<2>();
        assert!(dt.euclidean_report_domain.supports_local_certificate());

        let _ = dt.tds_mut_for_repair();

        assert!(!dt.euclidean_report_domain.supports_local_certificate());
    }

    #[test]
    fn test_set_delaunay_check_policy_updates_state() {
        let _tracing = test_tracing("warn");
        let mut dt: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::empty();
        assert_eq!(dt.delaunay_check_policy(), DelaunayCheckPolicy::EndOnly);

        let policy = DelaunayCheckPolicy::EveryN(NonZeroUsize::new(3).unwrap());
        dt.set_delaunay_check_policy(policy);
        assert_eq!(dt.delaunay_check_policy(), policy);
    }

    #[test]
    fn test_boundary_facets_propagates_core_query_error() {
        let _tracing = test_tracing("warn");
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let (simplex_key, _) = dt.tri.tds.simplices().next().unwrap();
        let first_vertex = dt.tri.tds.simplex(simplex_key).unwrap().vertices()[0];

        {
            let simplex = dt.tri.tds.simplex_mut(simplex_key).unwrap();
            while simplex.number_of_vertices() <= usize::from(u8::MAX) + 1 {
                simplex.push_vertex_key(first_vertex);
            }
        }

        match dt.boundary_facets() {
            Ok(_) => panic!("corrupted facet map should return a query error"),
            Err(QueryError::TriangulationCorrupted { source })
                if matches!(*source, TdsError::IndexOutOfBounds { .. }) => {}
            Err(err) => panic!("expected index-out-of-bounds query error, got {err:?}"),
        }
    }

    #[test]
    fn test_boundary_facets_accepts_non_datatype_payloads() {
        let dt: DelaunayTriangulation<FastKernel<f64>, Payload, Payload, 2> =
            DelaunayTriangulation {
                tri: Triangulation::new_empty(FastKernel::new()),
                insertion_state: DelaunayInsertionState::new(),
                spatial_index: None,
                euclidean_report_domain: EuclideanDelaunayReportDomain::Unproven,
            };

        assert_eq!(
            dt.boundary_facets()
                .unwrap()
                .try_fold(0_usize, |count, facet| facet.map(|_| count + 1))
                .unwrap(),
            0
        );
    }

    #[test]
    fn test_fill_simplex_data_accepts_non_datatype_payloads() {
        let mut dt: DelaunayTriangulation<FastKernel<f64>, Payload, Payload, 2> =
            DelaunayTriangulation {
                tri: Triangulation::new_empty(FastKernel::new()),
                insertion_state: DelaunayInsertionState::new(),
                spatial_index: None,
                euclidean_report_domain: EuclideanDelaunayReportDomain::Unproven,
            };

        dt.fill_simplex_data(|_, _| Payload);

        assert_eq!(dt.number_of_simplices(), 0);
    }

    #[test]
    fn test_try_fill_simplex_data_from_accepts_clone_only_payloads() {
        let mut dt: DelaunayTriangulation<FastKernel<f64>, Payload, CloneOnly, 2> =
            DelaunayTriangulation {
                tri: Triangulation::new_empty(FastKernel::new()),
                insertion_state: DelaunayInsertionState::new(),
                spatial_index: None,
                euclidean_report_domain: EuclideanDelaunayReportDomain::Unproven,
            };
        let data = SimplexSecondaryMap::new();

        dt.try_fill_simplex_data_from(&data).unwrap();

        assert_eq!(dt.number_of_simplices(), 0);
    }

    #[test]
    fn foreign_simplex_payloads_with_matching_slots_are_rejected() {
        let triangle = |x| {
            let vertices = [
                vertex![x, 0.0].unwrap(),
                vertex![x + 1.0, 0.0].unwrap(),
                vertex![x, 1.0].unwrap(),
            ];
            DelaunayTriangulationBuilder::new(&vertices)
                .simplex_data_type::<usize>()
                .build()
                .unwrap()
        };
        let source = triangle(0.0);
        let mut target = triangle(3.0);
        target.fill_simplex_data(|_, _| 7);
        let (key, simplex) = source.simplices().next().unwrap();
        assert_ne!(target.simplex(key).unwrap().uuid(), simplex.uuid());
        let mut data = SimplexSecondaryMap::new();
        data.insert(key, (simplex.uuid(), 99));
        assert_eq!(
            target.try_fill_simplex_data_from(&data),
            Err(SimplexDataFillError::StaleSimplexData { simplex_key: key })
        );
        assert_eq!(target.simplex(key).unwrap().data(), Some(&7));
    }

    fn payload_fixture<V>() -> DelaunayTriangulation<AdaptiveKernel<f64>, (), V, 2> {
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
            vertex!([0.25, 0.25]).unwrap(),
        ];
        let dt = DelaunayTriangulationBuilder::new(&vertices)
            .simplex_data_type::<V>()
            .build()
            .unwrap();
        assert!(dt.number_of_simplices() > 1);
        dt
    }

    #[test]
    fn fill_simplex_data_callback_unwind_preserves_every_slot() {
        let mut dt = payload_fixture::<usize>();
        dt.fill_simplex_data(|_, _| 7);
        let owner = dt.tri.tds.topology_owner_id();
        let generation = dt.tri.tds.generation();
        let before: Vec<_> = dt.simplices().map(|(key, s)| (key, s.uuid())).collect();
        let result = catch_unwind(AssertUnwindSafe(|| {
            dt.fill_simplex_data(|key, _| {
                assert!(key != before[1].0, "injected callback panic");
                9
            });
        }));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"injected callback panic")
        );
        assert_eq!(dt.tri.tds.topology_owner_id(), owner);
        assert_eq!(dt.tri.tds.generation(), generation);
        for (key, uuid) in before {
            let simplex = dt.simplex(key).unwrap();
            assert_eq!(simplex.uuid(), uuid);
            assert_eq!(simplex.data(), Some(&7));
        }
        dt.fill_simplex_data(|_, simplex| simplex.data().unwrap() + 1);
        assert!(dt.simplices().all(|(_, s)| s.data() == Some(&8)));
        dt.validate().unwrap();
    }

    #[derive(Debug)]
    enum BatchPayload {
        Value(usize),
        PanicOnDrop,
        PanicOnClone,
    }

    impl Clone for BatchPayload {
        fn clone(&self) -> Self {
            match self {
                Self::Value(value) => Self::Value(*value),
                Self::PanicOnDrop => Self::PanicOnDrop,
                Self::PanicOnClone => panic!("injected clone panic"),
            }
        }
    }

    impl Drop for BatchPayload {
        fn drop(&mut self) {
            assert!(
                !matches!(self, Self::PanicOnDrop),
                "injected payload drop panic"
            );
        }
    }

    #[test]
    fn fill_simplex_data_drops_callback_before_commit() {
        let mut dt = payload_fixture::<usize>();
        dt.fill_simplex_data(|_, _| 7);
        let captured = BatchPayload::PanicOnDrop;
        let result = catch_unwind(AssertUnwindSafe(|| {
            dt.fill_simplex_data(move |_, _| {
                let _keep_alive = &captured;
                9
            });
        }));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"injected payload drop panic")
        );
        assert!(dt.simplices().all(|(_, s)| s.data() == Some(&7)));
        dt.validate().unwrap();
    }

    #[test]
    fn try_fill_simplex_data_from_checks_coverage_before_cloning() {
        let mut dt = payload_fixture();
        dt.fill_simplex_data(|_, _| BatchPayload::Value(7));
        let keys: Vec<_> = dt.simplices().map(|(key, s)| (key, s.uuid())).collect();
        let mut data = SimplexSecondaryMap::new();
        data.insert(keys[0].0, (keys[0].1, BatchPayload::PanicOnClone));
        assert_eq!(
            dt.try_fill_simplex_data_from(&data),
            Err(SimplexDataFillError::MissingSimplexData {
                simplex_key: keys[1].0
            })
        );
        for &(key, uuid) in &keys[1..] {
            data.insert(key, (uuid, BatchPayload::Value(9)));
        }
        let result = catch_unwind(AssertUnwindSafe(|| dt.try_fill_simplex_data_from(&data)));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"injected clone panic")
        );
        assert!(
            dt.simplices()
                .all(|(_, s)| matches!(s.data(), Some(BatchPayload::Value(7))))
        );
        dt.validate().unwrap();
    }

    #[test]
    fn try_fill_simplex_data_from_retires_payloads_after_full_commit() {
        let mut dt = payload_fixture();
        let first = dt.simplices().next().unwrap().0;
        dt.fill_simplex_data(|key, _| {
            if key == first {
                BatchPayload::PanicOnDrop
            } else {
                BatchPayload::Value(7)
            }
        });
        let mut data = SimplexSecondaryMap::new();
        for (key, simplex) in dt.simplices() {
            data.insert(key, (simplex.uuid(), BatchPayload::Value(9)));
        }
        let result = catch_unwind(AssertUnwindSafe(|| dt.try_fill_simplex_data_from(&data)));
        assert_eq!(
            result.unwrap_err().downcast_ref::<&str>(),
            Some(&"injected payload drop panic")
        );
        assert!(
            dt.simplices()
                .all(|(_, s)| matches!(s.data(), Some(BatchPayload::Value(9))))
        );
        dt.validate().unwrap();
    }

    #[test]
    fn test_try_fill_simplex_data_from_updates_all_live_simplices() {
        let mut dt = payload_fixture::<usize>();
        let simplex_identity_before: HashSet<_> = dt.simplex_uuids().collect();
        let vertex_identity_before: HashSet<_> = dt.vertex_uuids().collect();

        let mut data = SimplexSecondaryMap::new();
        for (simplex_key, simplex) in dt.simplices() {
            data.insert(simplex_key, (simplex.uuid(), simplex.number_of_vertices()));
        }

        dt.try_fill_simplex_data_from(&data).unwrap();

        let simplex_identity_after: HashSet<_> = dt.simplex_uuids().collect();
        let vertex_identity_after: HashSet<_> = dt.vertex_uuids().collect();

        assert_eq!(simplex_identity_after, simplex_identity_before);
        assert_eq!(vertex_identity_after, vertex_identity_before);
        for (_, simplex) in dt.simplices() {
            assert_eq!(simplex.data(), Some(&3));
        }
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn test_fill_simplex_data_preserves_topology_identity() {
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let mut dt = DelaunayTriangulationBuilder::new(&vertices)
            .simplex_data_type::<usize>()
            .build()
            .unwrap();
        let simplex_identity_before: HashSet<_> = dt.simplex_uuids().collect();
        let vertex_identity_before: HashSet<_> = dt.vertex_uuids().collect();

        dt.fill_simplex_data(|_, simplex| simplex.number_of_vertices());

        let simplex_identity_after: HashSet<_> = dt.simplex_uuids().collect();
        let vertex_identity_after: HashSet<_> = dt.vertex_uuids().collect();

        assert_eq!(simplex_identity_after, simplex_identity_before);
        assert_eq!(vertex_identity_after, vertex_identity_before);
        for (_, simplex) in dt.simplices() {
            assert_eq!(simplex.data(), Some(&3));
        }
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn test_try_fill_simplex_data_from_missing_entry_has_no_side_effects() {
        let mut dt = payload_fixture::<usize>();
        dt.fill_simplex_data(|_, _| 7);

        let mut data = SimplexSecondaryMap::new();
        let Some((first_simplex_key, _)) = dt.simplices().next() else {
            panic!("fixture should contain at least one simplex");
        };
        data.insert(
            first_simplex_key,
            (dt.simplex(first_simplex_key).unwrap().uuid(), 3),
        );

        let err = dt.try_fill_simplex_data_from(&data).unwrap_err();
        assert_matches!(err, SimplexDataFillError::MissingSimplexData { .. });
        for (_, simplex) in dt.simplices() {
            assert_eq!(simplex.data(), Some(&7));
        }
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn test_try_fill_simplex_data_from_stale_entry_has_no_side_effects() {
        let mut dt = payload_fixture::<usize>();
        dt.fill_simplex_data(|_, _| 7);

        let mut data = SimplexSecondaryMap::new();
        for (simplex_key, simplex) in dt.simplices() {
            data.insert(simplex_key, (simplex.uuid(), simplex.number_of_vertices()));
        }
        let stale = SimplexKey::from(KeyData::from_ffi(0xFEED));
        data.insert(stale, (Uuid::nil(), 99));

        let err = dt.try_fill_simplex_data_from(&data).unwrap_err();
        assert_matches!(
            err,
            SimplexDataFillError::StaleSimplexData { simplex_key } if simplex_key == stale
        );
        for (_, simplex) in dt.simplices() {
            assert_eq!(simplex.data(), Some(&7));
        }
        assert!(dt.validate().is_ok());
    }

    #[test]
    fn test_delaunay_result_accepts_simplex_data_fill_errors() {
        fn attempt_fill_from_incomplete_map() -> DelaunayResult<()> {
            let vertices: Vec<Vertex<(), 2>> = vec![
                vertex!([0.0, 0.0])?,
                vertex!([1.0, 0.0])?,
                vertex!([0.0, 1.0])?,
            ];
            let mut dt = DelaunayTriangulationBuilder::new(&vertices)
                .simplex_data_type::<usize>()
                .build()?;
            let data = SimplexSecondaryMap::new();
            dt.try_fill_simplex_data_from(&data)?;
            Ok(())
        }

        let err = attempt_fill_from_incomplete_map().unwrap_err();
        assert_matches!(
            err,
            DelaunayError::SimplexDataFill { source }
                if matches!(
                    source.as_ref(),
                    SimplexDataFillError::MissingSimplexData { .. }
            )
        );
    }

    #[test]
    fn test_delaunay_result_accepts_simplex_barycenter_errors() {
        fn attempt_stale_barycenter(simplex_key: SimplexKey) -> DelaunayResult<()> {
            let dt: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::empty();
            dt.simplex_barycenter(simplex_key)?;
            Ok(())
        }

        let stale = SimplexKey::from(KeyData::from_ffi(0xBEEF));
        let err = attempt_stale_barycenter(stale).unwrap_err();
        assert_matches!(
            err,
            DelaunayError::SimplexBarycenter { source }
                if matches!(
                    source.as_ref(),
                    SimplexBarycenterError::MissingSimplex { simplex_key }
                        if *simplex_key == stale
                )
        );
    }

    #[test]
    fn test_validation_policy_defaults_to_topology_guarantee_policy() {
        let _tracing = test_tracing("warn");
        // empty() -> Triangulation::new_empty() -> TopologyGuarantee::DEFAULT policy.
        let dt_empty: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::empty();
        assert_eq!(dt_empty.validation_policy(), ValidationPolicy::ExplicitOnly);

        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        // new() -> with_kernel() -> explicit validation_policy initialization
        let dt_new: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        assert_eq!(dt_new.validation_policy(), ValidationPolicy::ExplicitOnly);

        // with_kernel() constructor path should also use the default policy
        let dt_with_kernel: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulationBuilder::new(&vertices)
                .build()
                .unwrap();
        assert_eq!(
            dt_with_kernel.validation_policy(),
            ValidationPolicy::ExplicitOnly
        );

        // Internal serde reconstruction should also default to the topology
        // guarantee policy after validation succeeds.
        let tds = DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .unwrap()
            .into_triangulation()
            .into_tds();
        let dt_from_tds: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::try_restore_from_tds_with_topology_context(
                tds,
                FastKernel::new(),
                TopologyGuarantee::DEFAULT,
                GlobalTopology::DEFAULT,
            )
            .unwrap();
        assert_eq!(
            dt_from_tds.validation_policy(),
            ValidationPolicy::ExplicitOnly
        );
    }

    #[test]
    fn test_validation_policy_setter_and_getter_roundtrip() {
        let _tracing = test_tracing("warn");
        let vertices = vec![
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];

        let mut dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Getter reflects the underlying Triangulation policy.
        assert_eq!(dt.validation_policy(), ValidationPolicy::ExplicitOnly);
        assert_eq!(dt.tri.validation_policy, ValidationPolicy::ExplicitOnly);

        dt.try_set_validation_policy(ValidationPolicy::Always)
            .unwrap();
        assert_eq!(dt.validation_policy(), ValidationPolicy::Always);
        assert_eq!(dt.tri.validation_policy, ValidationPolicy::Always);

        dt.try_set_validation_policy(ValidationPolicy::ExplicitOnly)
            .unwrap();
        assert_eq!(dt.validation_policy(), ValidationPolicy::ExplicitOnly);
        assert_eq!(dt.tri.validation_policy, ValidationPolicy::ExplicitOnly);

        assert_eq!(
            dt.try_set_validation_policy(ValidationPolicy::Never),
            Err(
                ValidationConfigurationError::IncompatibleTopologyAndValidationPolicy {
                    topology_guarantee: TopologyGuarantee::PLManifold,
                    validation_policy: ValidationPolicy::Never,
                }
            )
        );

        dt.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .unwrap();
        dt.try_set_validation_policy(ValidationPolicy::Never)
            .unwrap();
        assert_eq!(dt.validation_policy(), ValidationPolicy::Never);
        assert_eq!(dt.tri.validation_policy, ValidationPolicy::Never);

        dt.try_set_validation_policy(ValidationPolicy::OnSuspicion)
            .unwrap();
        assert_eq!(dt.validation_policy(), ValidationPolicy::OnSuspicion);
        assert_eq!(dt.tri.validation_policy, ValidationPolicy::OnSuspicion);
    }

    #[test]
    fn test_number_of_vertices_minimal_simplex() {
        let _tracing = test_tracing("warn");
        let dt = standard_delaunay_simplex::<3>();

        assert_eq!(dt.number_of_vertices(), 4);
    }

    #[test]
    fn test_number_of_simplices_minimal_simplex() {
        let _tracing = test_tracing("warn");
        let dt = standard_delaunay_simplex::<3>();

        // Minimal 3D simplex has exactly 1 tetrahedron
        assert_eq!(dt.number_of_simplices(), 1);
    }

    #[test]
    fn test_number_of_simplices_after_insertion() {
        let _tracing = test_tracing("warn");
        let mut dt = standard_delaunay_simplex::<2>();

        assert_eq!(dt.number_of_simplices(), 1);

        // Insert interior point - should create 3 triangles
        dt.insert_vertex(vertex![0.3, 0.3].unwrap()).unwrap();
        assert_eq!(dt.number_of_simplices(), 3);
    }

    #[test]
    fn test_dim_returns_correct_dimension() {
        let _tracing = test_tracing("warn");
        assert_eq!(standard_delaunay_simplex::<2>().dim(), 2);
        assert_eq!(standard_delaunay_simplex::<3>().dim(), 3);
        assert_eq!(standard_delaunay_simplex::<4>().dim(), 4);
    }

    #[test]
    fn data_setters_delegate_to_the_canonical_tds() {
        let vertices = [
            vertex!([0.0, 0.0]; data = 10i32).unwrap(),
            vertex!([1.0, 0.0]; data = 20).unwrap(),
            vertex!([0.0, 1.0]; data = 30).unwrap(),
        ];
        let mut dt = DelaunayTriangulationBuilder::new(&vertices)
            .simplex_data_type::<i32>()
            .build()
            .unwrap();

        let vertex_key = dt.vertices().next().unwrap().0;
        let previous_vertex_data = dt.vertex(vertex_key).unwrap().data;
        assert_eq!(
            dt.set_vertex_data(vertex_key, Some(99)).unwrap(),
            previous_vertex_data
        );
        assert_eq!(dt.vertex(vertex_key).unwrap().data, Some(99));

        let simplex_key = dt.simplices().next().unwrap().0;
        assert_eq!(dt.set_simplex_data(simplex_key, Some(42)).unwrap(), None);
        assert_eq!(dt.simplex(simplex_key).unwrap().data(), Some(&42));
        dt.validate().unwrap();
    }

    #[test]
    fn test_topology_traversal_methods_are_forwarded() {
        let _tracing = test_tracing("warn");
        // Single tetrahedron: 4 vertices, 1 simplex, 6 unique edges.
        let dt = standard_delaunay_simplex::<3>();
        let tri = dt.as_triangulation();

        let edges_dt: HashSet<_> = dt.edges().collect();
        let edges_tri: HashSet<_> = tri.edges().collect();
        assert_eq!(edges_dt, edges_tri);
        assert_eq!(edges_dt.len(), 6);

        let edge_index_dt = dt.build_edge_index().unwrap();
        let edge_index_tri = tri.build_edge_index().unwrap();
        let edges_dt_index: HashSet<_> = edge_index_dt.edges().collect();
        let edges_tri_index: HashSet<_> = edge_index_tri.edges().collect();
        assert_eq!(edges_dt_index, edges_tri_index);
        assert_eq!(edges_dt_index, edges_dt);

        let adjacency_dt = dt.adjacency().unwrap();
        let adjacency_tri = tri.adjacency().unwrap();
        let edges_dt_view: HashSet<_> = adjacency_dt.edges().collect();
        let edges_tri_view: HashSet<_> = adjacency_tri.edges().collect();
        assert_eq!(edges_dt_view, edges_tri_view);
        assert_eq!(edges_dt_view, edges_dt);
        assert_eq!(adjacency_dt.number_of_edges(), edges_dt.len());

        let v0 = dt.vertices().next().unwrap().0;
        let incident_dt: HashSet<_> = dt.incident_edges(v0).collect();
        let incident_tri: HashSet<_> = tri.incident_edges(v0).collect();
        assert_eq!(incident_dt, incident_tri);
        assert_eq!(incident_dt.len(), 3);

        let incident_dt_index: HashSet<_> = edge_index_dt.incident_edges(v0).collect();
        let incident_tri_index: HashSet<_> = edge_index_tri.incident_edges(v0).collect();
        assert_eq!(incident_dt_index, incident_tri_index);
        assert_eq!(incident_dt_index, incident_dt);
        assert_eq!(
            adjacency_dt.incident_edges(v0).collect::<HashSet<_>>(),
            incident_dt
        );
        assert_eq!(adjacency_dt.number_of_incident_edges(v0), incident_dt.len());
        assert_eq!(
            adjacency_dt.adjacent_simplices(v0).collect::<HashSet<_>>(),
            tri.adjacent_simplices(v0).collect::<HashSet<_>>()
        );
        assert_eq!(
            adjacency_dt.number_of_adjacent_simplices(v0),
            tri.adjacent_simplices(v0).count()
        );

        let simplex_key = dt.simplices().next().unwrap().0;
        let neighbors_dt: Vec<_> = dt.simplex_neighbors(simplex_key).collect();
        let neighbors_tri: Vec<_> = tri.simplex_neighbors(simplex_key).collect();
        assert_eq!(neighbors_dt, neighbors_tri);
        assert_eq!(neighbors_dt.as_slice(), []);

        let neighbor_index_dt = dt.build_simplex_neighbor_index().unwrap();
        let neighbor_index_tri = tri.build_simplex_neighbor_index().unwrap();
        let neighbors_dt_index: Vec<_> = neighbor_index_dt.simplex_neighbors(simplex_key).collect();
        let neighbors_tri_index: Vec<_> =
            neighbor_index_tri.simplex_neighbors(simplex_key).collect();
        assert_eq!(neighbors_dt_index, neighbors_tri_index);
        assert_eq!(neighbors_dt_index, neighbors_dt);
        assert_eq!(
            adjacency_dt
                .simplex_neighbors(simplex_key)
                .collect::<Vec<_>>(),
            neighbors_dt
        );
        assert_eq!(
            adjacency_dt.number_of_simplex_neighbors(simplex_key),
            neighbors_dt.len()
        );

        // Geometry/topology accessors should be forwarded as well.
        let simplex_vertices_dt = dt.simplex_vertices(simplex_key).unwrap();
        let simplex_vertices_tri = tri.simplex_vertices(simplex_key).unwrap();
        assert_eq!(simplex_vertices_dt, simplex_vertices_tri);
        assert_eq!(simplex_vertices_dt.len(), 4);

        let coords_dt = dt.vertex_coords(v0).unwrap();
        let coords_tri = tri.vertex_coords(v0).unwrap();
        assert_eq!(coords_dt, coords_tri);

        // Missing keys should behave the same as on `Triangulation`.
        assert!(dt.vertex_coords(VertexKey::default()).is_none());
        assert_matches!(
            dt.simplex_vertices(SimplexKey::default()),
            Err(TdsError::SimplexNotFound { .. })
        );
    }
}
