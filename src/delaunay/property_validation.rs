//! Delaunay empty-circumsphere property scans over triangulation storage.
//!
//! This module is the reusable Level 5 property engine: it answers whether a
//! topology storage violates the Delaunay empty-circumsphere condition and returns
//! repair-oriented keys for offending simplices, vertices, and neighbors. It
//! does not own wrapper-level validation policy, cumulative roll-up, or
//! construction proofs; those live in `validation`.

#![forbid(unsafe_code)]

use crate::core::collections::{
    KeyBasedVertexMap, NeighborBuffer, SimplexVertexKeyBuffer, ViolationBuffer,
};
use crate::core::simplex::{NeighborSlot, Simplex, SimplexValidationError};
use crate::core::tds::{SimplexKey, Tds, TdsError, VertexKey};
use crate::geometry::matrix::{BigRational, LaError};
use crate::geometry::point::Point;
use crate::geometry::predicates::{InSphere, Orientation, circumsphere_coordinate_bounds};
use crate::geometry::robust_predicates::{
    robust_insphere, robust_orientation, strict_insphere_consistency_enabled,
};
use crate::geometry::traits::coordinate::CoordinateConversionError;
use crate::geometry::util::circumsphere::exact_circumcenter_from_coordinates;
use crate::topology::traits::global_topology_model::{
    GlobalTopologyModel, GlobalTopologyModelAdapter, GlobalTopologyModelError,
};
use crate::topology::traits::topological_space::{GlobalTopology, TopologyKind};
use smallvec::SmallVec;
use std::array::from_fn;
use thiserror::Error;

/// Errors that can occur during Delaunay property validation.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::tds::SimplexKey;
/// use delaunay::prelude::validation::DelaunayValidationError;
/// use slotmap::KeyData;
///
/// let simplex_key = SimplexKey::from(KeyData::from_ffi(1));
/// let err = DelaunayValidationError::DelaunayViolation {
///     simplex_key,
///     simplex_vertices: Default::default(),
///     offending_vertex: None,
///     neighbor_simplices: Default::default(),
/// };
/// std::assert_matches!(err, DelaunayValidationError::DelaunayViolation { .. });
/// ```
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum DelaunayValidationError {
    /// Stored periodic metadata is incompatible with the requested model.
    #[error("Incompatible geometry model for simplex {simplex_key:?}: {source}")]
    IncompatibleTopology {
        /// Simplex carrying incompatible periodic metadata.
        simplex_key: SimplexKey,
        /// Established model/offset boundary error.
        source: GlobalTopologyModelError,
    },
    /// This topology has no implemented global empty-sphere report.
    #[error("Global Delaunay reports are unsupported for {topology:?} topology")]
    UnsupportedTopology {
        /// Requested geometry model.
        topology: TopologyKind,
    },
    /// A lifted covering-space chart could not be represented.
    #[error("Cannot lift vertex {vertex_key:?} in simplex {simplex_key:?}: {source}")]
    TopologyModel {
        /// Simplex being checked.
        simplex_key: SimplexKey,
        /// Vertex whose chart construction failed.
        vertex_key: VertexKey,
        /// Typed model failure.
        source: GlobalTopologyModelError,
    },
    /// Affine dependence prevents a unique Euclidean circumsphere.
    #[error("Simplex {simplex_key:?} has no unique circumsphere")]
    DegenerateSimplex {
        /// Simplex whose orientation is zero.
        simplex_key: SimplexKey,
    },
    /// The simplex orientation could not be evaluated.
    #[error("Cannot determine orientation of simplex {simplex_key:?}: {source}")]
    Orientation {
        /// Simplex being checked.
        simplex_key: SimplexKey,
        /// Typed predicate failure.
        source: CoordinateConversionError,
    },
    /// The exact circumsphere certificate could not be formed.
    #[error("Cannot form circumsphere of simplex {simplex_key:?}: {source}")]
    Circumsphere {
        /// Simplex being checked.
        simplex_key: SimplexKey,
        /// Typed exact linear algebra failure. Boxed because its alignment
        /// otherwise inflates every report-error variant, including common
        /// structural failures that do not carry this cold diagnostic.
        source: Box<LaError>,
    },
    /// A simplex violates the Delaunay property (has an external vertex inside its circumsphere).
    #[error(
        "Simplex {simplex_key:?} violates Delaunay property; offending vertex: {offending_vertex:?}"
    )]
    DelaunayViolation {
        /// The key of the simplex that violates the Delaunay property.
        simplex_key: SimplexKey,
        /// Vertex keys stored by the violating simplex at report time.
        ///
        /// Boxed to keep the error enum small while preserving typed repair
        /// context.
        simplex_vertices: Box<SimplexVertexKeyBuffer>,
        /// First external vertex found inside the simplex circumsphere, if one could
        /// be identified.
        offending_vertex: Option<VertexKey>,
        /// Neighbor slots of the violating simplex, preserving facet-index order.
        ///
        /// Boxed to keep the error enum small while preserving typed repair
        /// context.
        neighbor_simplices: Box<NeighborBuffer<NeighborSlot>>,
    },
    /// TDS data structure corruption or other structural issues detected during validation.
    #[error("TDS corruption: {source}")]
    TriangulationState {
        /// The underlying TDS validation error (TDS-level invariants).
        #[source]
        source: TdsError,
    },
    /// Invalid simplex structure detected during validation.
    #[error("Invalid simplex {simplex_key:?}: {source}")]
    InvalidSimplex {
        /// The key of the invalid simplex.
        simplex_key: SimplexKey,
        /// The underlying simplex error.
        #[source]
        source: SimplexValidationError,
    },
    /// Numeric predicate failure during Delaunay validation.
    #[error(
        "Numeric predicate failure while validating Delaunay property for simplex {simplex_key:?} against vertex {vertex_key:?}: {source}"
    )]
    NumericPredicateError {
        /// The key of the simplex whose circumsphere was being tested.
        simplex_key: SimplexKey,
        /// The key of the vertex being classified relative to the circumsphere.
        vertex_key: VertexKey,
        /// Underlying robust predicate error (e.g., conversion failure).
        #[source]
        source: CoordinateConversionError,
    },
}

/// Structured summary of Delaunay empty-circumsphere violations.
///
/// This diagnostic report is intended for repair planning, bug reports,
/// regression tests, and local investigation. It records runtime topology
/// handles rather than copying every coordinate; callers can inspect the source
/// triangulation through public owner accessors such as
/// [`DelaunayTriangulation::simplex`](crate::DelaunayTriangulation::simplex),
/// [`DelaunayTriangulation::vertex`](crate::DelaunayTriangulation::vertex), and
/// [`DelaunayTriangulation::simplex_vertices`](crate::DelaunayTriangulation::simplex_vertices).
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::validation::delaunay_violation_report;
/// use delaunay::prelude::{construction::*, validation::*};
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![
///     delaunay::vertex![0.0, 0.0]?,
///     delaunay::vertex![1.0, 0.0]?,
///     delaunay::vertex![0.0, 1.0]?,
/// ];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// let report = dt.delaunay_violation_report(None)?;
/// assert!(report.is_valid());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct DelaunayViolationReport {
    /// Number of vertices in the triangulation when the report was generated.
    pub number_of_vertices: usize,
    /// Number of simplices in the triangulation when the report was generated.
    pub number_of_simplices: usize,
    /// Number of requested simplices considered by the report.
    ///
    /// When `simplices_to_check` is `None`, this is the triangulation simplex
    /// count. When a subset is provided, this is the subset length; missing
    /// simplex keys are still counted as requested work and are skipped by the
    /// violation scan.
    pub checked_simplices: usize,
    /// Simplices that failed the empty-circumsphere property.
    pub violating_simplices: ViolationBuffer,
    /// Details for each violating simplex that was still present in the TDS.
    pub violation_details: Vec<DelaunayViolationDetail>,
}

impl DelaunayViolationReport {
    /// Returns `true` when no Delaunay violations were found.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::validation::DelaunayViolationReport;
    ///
    /// let report = DelaunayViolationReport {
    ///     number_of_vertices: 0,
    ///     number_of_simplices: 0,
    ///     checked_simplices: 0,
    ///     violating_simplices: Default::default(),
    ///     violation_details: Vec::new(),
    /// };
    /// assert!(report.is_valid());
    /// ```
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.violating_simplices.is_empty() && self.violation_details.is_empty()
    }

    /// Returns the first violating-simplex detail, if one is present.
    ///
    /// This borrowed view is derived from
    /// [`violation_details`](Self::violation_details), avoiding a second owned
    /// copy that could diverge from the report's canonical detail list.
    #[must_use]
    pub fn first_violation(&self) -> Option<&DelaunayViolationDetail> {
        self.violation_details.first()
    }
}

/// Details for the first simplex in a [`DelaunayViolationReport`].
///
/// The detail record keeps the report compact and key-oriented. Use
/// [`simplex_key`](Self::simplex_key), [`simplex_vertices`](Self::simplex_vertices), and
/// [`offending_vertex`](Self::offending_vertex) with the source triangulation's
/// public accessors to recover full vertex or simplex records.
///
/// [`neighbor_simplices`](Self::neighbor_simplices) preserves the violating simplex's raw
/// [`NeighborSlot`] state for each facet so diagnostics can distinguish
/// [`Boundary`](NeighborSlot::Boundary) hull facets,
/// [`Unassigned`](NeighborSlot::Unassigned) missing wiring, and
/// [`Neighbor`](NeighborSlot::Neighbor) simplex links.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct DelaunayViolationDetail {
    /// Violating simplex key.
    pub simplex_key: SimplexKey,
    /// Vertex keys stored by the violating simplex at report time.
    pub simplex_vertices: SimplexVertexKeyBuffer,
    /// First vertex with an image strictly inside the simplex circumsphere, if
    /// identified. In a periodic model this can be another image of one of the
    /// simplex's own quotient vertices.
    pub offending_vertex: Option<VertexKey>,
    /// Neighbor slots of the violating simplex, preserving facet-index order.
    pub neighbor_simplices: NeighborBuffer<NeighborSlot>,
}

// =============================================================================
// DELAUNAY PROPERTY VALIDATION
// =============================================================================

/// Internal helper: Check if a single simplex violates the Delaunay property.
///
/// Returns `Ok(None)` if the simplex satisfies the Delaunay property,
/// `Ok(Some(simplex_key))` if it violates (has an external vertex inside its circumsphere),
/// or `Err(...)` if validation fails due to structural or numeric issues.
fn validate_simplex_delaunay<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
    simplex_vertex_points: &mut SmallVec<[Point<D>; 8]>,
    use_bounds: bool,
) -> Result<Option<SimplexKey>, DelaunayValidationError> {
    Ok(
        first_delaunay_violation_witness(tds, simplex_key, simplex_vertex_points, use_bounds)?
            .map(|_| simplex_key),
    )
}

/// Finds one external vertex that witnesses a simplex's Delaunay violation.
fn first_delaunay_violation_witness<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
    simplex_vertex_points: &mut SmallVec<[Point<D>; 8]>,
    use_bounds: bool,
) -> Result<Option<VertexKey>, DelaunayValidationError> {
    let Some(simplex) = tds.simplex(simplex_key) else {
        // Simplex doesn't exist (possibly removed), skip validation
        return Ok(None);
    };

    // Validate simplex structure first
    simplex
        .is_valid()
        .map_err(|source| DelaunayValidationError::InvalidSimplex {
            simplex_key,
            source,
        })?;

    // Get the simplex's vertex set for exclusion
    let simplex_vertex_keys: SmallVec<[VertexKey; 8]> =
        simplex.vertices().iter().copied().collect();

    // Build the simplex's circumsphere
    simplex_vertex_points.clear();
    for &vkey in &simplex_vertex_keys {
        let Some(v) = tds.vertex(vkey) else {
            return Err(DelaunayValidationError::TriangulationState {
                source: TdsError::MissingSimplexVertex {
                    vertex_key: vkey,
                    simplex_key,
                    context: "Delaunay property validation",
                },
            });
        };
        simplex_vertex_points.push(*v.point());
    }

    // A bare TDS carries no realization proof. Even an empty external
    // vertex set cannot certify an undefined circumsphere.
    if robust_orientation(simplex_vertex_points).map_err(|source| {
        DelaunayValidationError::Orientation {
            simplex_key,
            source,
        }
    })? == Orientation::DEGENERATE
    {
        return Err(DelaunayValidationError::DegenerateSimplex { simplex_key });
    }

    let bounds = use_bounds
        .then(|| circumsphere_coordinate_bounds(simplex_vertex_points))
        .flatten();

    // Check every external vertex, excluding only certified outside points.
    for (test_vkey, test_vertex) in tds.vertices() {
        // Skip if this vertex is part of the simplex
        if simplex_vertex_keys.contains(&test_vkey) {
            continue;
        }

        if bounds.as_ref().is_some_and(|bounds| {
            test_vertex
                .point()
                .coords()
                .iter()
                .zip(bounds)
                .any(|(&coordinate, &[lower, upper])| coordinate < lower || coordinate > upper)
        }) {
            continue;
        }

        // Test if this vertex is inside the simplex's circumsphere using ROBUST predicates
        match robust_insphere(simplex_vertex_points, test_vertex.point()) {
            Ok(InSphere::INSIDE) => return Ok(Some(test_vkey)),
            Ok(InSphere::BOUNDARY | InSphere::OUTSIDE) => {
                // Vertex is outside/on boundary; continue checking other vertices
            }
            Err(source) => {
                // Surface robust predicate failures as explicit validation errors
                return Err(DelaunayValidationError::NumericPredicateError {
                    simplex_key,
                    vertex_key: test_vkey,
                    source,
                });
            }
        }
    }

    Ok(None)
}

/// Preserve numeric-error and opt-in diagnostic behavior of exhaustive scans.
fn can_bound_circumsphere_scan<U, V, const D: usize>(tds: &Tds<U, V, D>) -> bool {
    // D<=6 is the exact predicate envelope. This conservative coordinate cap
    // ensures every relative squared norm is representable (<=24e300), so
    // the broad phase stays within its binary64 envelope. Extreme coordinates
    // use the exhaustive scan and the predicate's exact rational cold path.
    (1..=6).contains(&D)
        && !strict_insphere_consistency_enabled()
        && tds.vertices().all(|(_, vertex)| {
            vertex
                .point()
                .coords()
                .iter()
                .all(|coordinate| coordinate.is_finite() && coordinate.abs() <= 1.0e150)
        })
}

/// Internal helper: validate the Delaunay empty-circumsphere property only.
///
/// This performs the expensive geometric check but intentionally does **not** run
/// `tds.is_valid()` up front. Callers that want cumulative validation should run
/// lower-layer checks separately.
///
/// # Errors
///
/// Returns [`DelaunayValidationError`] when a simplex cannot be interpreted as
/// a geometric simplex, a robust predicate fails, or a vertex lies inside a
/// simplex circumsphere and therefore violates the Delaunay property.
pub fn is_delaunay_property_only<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
) -> Result<(), DelaunayValidationError> {
    // Reusable buffer to minimize allocations
    let mut simplex_vertex_points: SmallVec<[Point<D>; 8]> = SmallVec::with_capacity(D + 1);
    let use_bounds = can_bound_circumsphere_scan(tds);

    // Check each simplex using the shared validation helper
    for simplex_key in tds.simplex_keys() {
        if let Some(violating_simplex) =
            validate_simplex_delaunay(tds, simplex_key, &mut simplex_vertex_points, use_bounds)?
        {
            let detail = build_violation_detail(tds, violating_simplex).unwrap_or_else(|| {
                DelaunayViolationDetail {
                    simplex_key: violating_simplex,
                    simplex_vertices: SimplexVertexKeyBuffer::new(),
                    offending_vertex: None,
                    neighbor_simplices: NeighborBuffer::new(),
                }
            });
            return Err(detail.into());
        }
    }

    Ok(())
}

/// Find simplices that violate the Delaunay property.
///
/// This is a variant of the crate-private Delaunay-property-only check that returns ALL violating
/// simplices instead of stopping at the first violation. This is useful for iterative cavity
/// refinement and debugging.
///
/// # Arguments
///
/// * `tds` - The triangulation data structure
/// * `topology` - The geometry model and periodic domain belonging to this storage.
/// * `simplices_to_check` - Optional subset of simplices to check. If `None`, checks all simplices.
///   Missing simplices (e.g., already removed during refinement) are silently skipped.
///
/// # Returns
///
/// A vector of `SimplexKey`s for simplices that violate the Delaunay property.
///
/// # Errors
///
/// Returns [`DelaunayValidationError`] if:
/// - A simplex references a non-existent vertex (TDS corruption)
/// - A simplex has invalid structure (simplex-level corruption)
/// - Robust geometric predicates fail (numerical issues)
/// - The requested geometry is unsupported
///   ([`DelaunayValidationError::UnsupportedTopology`]) or incompatible with stored offsets
///   ([`DelaunayValidationError::IncompatibleTopology`])
/// - A periodic chart cannot be represented ([`DelaunayValidationError::TopologyModel`])
///   or its exact circumsphere cannot be formed ([`DelaunayValidationError::Circumsphere`])
///
/// Note: Missing simplices in `simplices_to_check` are silently skipped and do not cause errors,
/// as they may have been legitimately removed during iterative refinement.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::{construction::*, validation::*};
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![
///     delaunay::vertex![0.0, 0.0, 0.0]?,
///     delaunay::vertex![1.0, 0.0, 0.0]?,
///     delaunay::vertex![0.0, 1.0, 0.0]?,
///     delaunay::vertex![0.0, 0.0, 1.0]?,
/// ];
///
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// // Find all violating simplices (should be empty for valid Delaunay triangulation)
/// let report = dt.delaunay_violation_report(None)?;
/// assert!(report.violating_simplices.is_empty());
/// # Ok(())
/// # }
/// ```
pub fn find_delaunay_violations<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology: &GlobalTopology<D>,
    simplices_to_check: Option<&[SimplexKey]>,
) -> Result<ViolationBuffer, DelaunayValidationError> {
    validate_report_model(tds, topology)?;
    if matches!(topology, GlobalTopology::Toroidal { .. }) {
        return Ok(
            periodic_delaunay_violation_report(tds, &topology.model(), simplices_to_check)?
                .violating_simplices,
        );
    }
    let mut violating_simplices = ViolationBuffer::new();
    let mut simplex_vertex_points: SmallVec<[Point<D>; 8]> = SmallVec::with_capacity(D + 1);
    let use_bounds = can_bound_circumsphere_scan(tds);

    #[cfg(any(test, debug_assertions))]
    if let Some(keys) = simplices_to_check {
        tracing::debug!(
            "[Delaunay debug] find_delaunay_violations: checking {} requested simplices",
            keys.len()
        );
    } else {
        tracing::debug!("[Delaunay debug] find_delaunay_violations: checking all simplices");
    }

    #[cfg(any(test, debug_assertions))]
    let mut processed_simplices = 0usize;

    // Helper closure to process simplices
    let mut process_simplex = |simplex_key: SimplexKey| -> Result<(), DelaunayValidationError> {
        #[cfg(any(test, debug_assertions))]
        {
            processed_simplices += 1;
        }

        if let Some(violating_simplex) =
            validate_simplex_delaunay(tds, simplex_key, &mut simplex_vertex_points, use_bounds)?
        {
            violating_simplices.push(violating_simplex);
        }
        Ok(())
    };

    // Process simplices based on input
    match simplices_to_check {
        Some(keys) => {
            for &simplex_key in keys {
                process_simplex(simplex_key)?;
            }
        }
        None => {
            for simplex_key in tds.simplex_keys() {
                process_simplex(simplex_key)?;
            }
        }
    }

    #[cfg(any(test, debug_assertions))]
    tracing::debug!(
        "[Delaunay debug] find_delaunay_violations: processed {} simplices, found {} violating simplices",
        processed_simplices,
        violating_simplices.len()
    );

    Ok(violating_simplices)
}

/// Build a structured Delaunay violation report.
///
/// This is the structured counterpart to
/// `debug_print_first_delaunay_violation`. It uses the same robust
/// empty-circumsphere scan as [`find_delaunay_violations`] and returns compact,
/// key-based diagnostics that can be attached to bug reports or inspected by
/// tests without relying on tracing output.
///
/// # Arguments
///
/// * `tds` - The triangulation data structure to inspect.
/// * `topology` - The geometry model and periodic domain belonging to this storage.
/// * `simplices_to_check` - Optional subset of simplices to check. Missing simplices are
///   skipped by the underlying scan but still counted in
///   [`DelaunayViolationReport::checked_simplices`].
///
/// # Errors
///
/// Returns [`DelaunayValidationError`] if the underlying Delaunay scan finds
/// invalid simplex structure, missing vertex references, or robust predicate
/// conversion failures. Unsupported geometry returns
/// [`DelaunayValidationError::UnsupportedTopology`]; offsets incompatible with the
/// geometry return [`DelaunayValidationError::IncompatibleTopology`]. Periodic
/// chart and exact circumsphere failures return
/// [`DelaunayValidationError::TopologyModel`] and
/// [`DelaunayValidationError::Circumsphere`], respectively.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::{construction::*, validation::*};
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![
///     delaunay::vertex![0.0, 0.0, 0.0]?,
///     delaunay::vertex![1.0, 0.0, 0.0]?,
///     delaunay::vertex![0.0, 1.0, 0.0]?,
///     delaunay::vertex![0.0, 0.0, 1.0]?,
/// ];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// let report = dt.delaunay_violation_report(None)?;
/// assert!(report.violating_simplices.is_empty());
/// # Ok(())
/// # }
/// ```
pub fn delaunay_violation_report<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology: &GlobalTopology<D>,
    simplices_to_check: Option<&[SimplexKey]>,
) -> Result<DelaunayViolationReport, DelaunayValidationError> {
    if matches!(topology, GlobalTopology::Toroidal { .. }) {
        validate_report_model(tds, topology)?;
        return periodic_delaunay_violation_report(tds, &topology.model(), simplices_to_check);
    }
    let violating_simplices = find_delaunay_violations(tds, topology, simplices_to_check)?;
    let checked_simplices =
        simplices_to_check.map_or_else(|| tds.number_of_simplices(), <[_]>::len);
    let violation_details: Vec<_> = violating_simplices
        .iter()
        .filter_map(|&simplex_key| build_violation_detail(tds, simplex_key))
        .collect();

    Ok(DelaunayViolationReport {
        number_of_vertices: tds.number_of_vertices(),
        number_of_simplices: tds.number_of_simplices(),
        checked_simplices,
        violating_simplices,
        violation_details,
    })
}

/// Rejects missing/incompatible geometry context before a bare-TDS scan.
fn validate_report_model<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology: &GlobalTopology<D>,
) -> Result<(), DelaunayValidationError> {
    let model = topology.model();
    if !model.supports_affine_chart_realization_validation() {
        return Err(DelaunayValidationError::UnsupportedTopology {
            topology: topology.kind(),
        });
    }
    if !model.supports_periodic_orientation_offsets()
        && let Some((simplex_key, _)) = tds
            .simplices()
            .find(|(_, simplex)| simplex.periodic_vertex_offsets().is_some())
        && let Err(source) = model.lift_for_orientation([0.0; D], Some([0; D]))
    {
        return Err(DelaunayValidationError::IncompatibleTopology {
            simplex_key,
            source,
        });
    }
    Ok(())
}

/// Scans the entire periodic covering set, including other images of vertices
/// belonging to the tested simplex. Squared distance separates by coordinate:
/// rounding each exact (center - point) / period to the nearest integer finds
/// a nearest lattice image. All ties have equal distance, so one suffices for
/// this strict empty-sphere report (which deliberately does not apply `SoS`).
fn periodic_delaunay_violation_report<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    model: &GlobalTopologyModelAdapter<D>,
    simplices_to_check: Option<&[SimplexKey]>,
) -> Result<DelaunayViolationReport, DelaunayValidationError> {
    let mut report = DelaunayViolationReport {
        number_of_vertices: tds.number_of_vertices(),
        number_of_simplices: tds.number_of_simplices(),
        checked_simplices: simplices_to_check.map_or_else(|| tds.number_of_simplices(), <[_]>::len),
        violating_simplices: ViolationBuffer::new(),
        violation_details: Vec::new(),
    };
    let periods = model
        .periodic_domain()
        .expect("periodic report requires a periodic model")
        .into_periods()
        .map(|value| BigRational::from_float(value).expect("validated finite period"));
    // This report borrows immutable storage, so one exact conversion per vertex
    // remains valid for every simplex and candidate image in the scan.
    let exact_points: KeyBasedVertexMap<[BigRational; D]> = tds
        .vertices()
        .map(|(key, vertex)| {
            let coordinates = vertex
                .point()
                .coords()
                .map(|value| BigRational::from_float(value).expect("validated finite point"));
            (key, coordinates)
        })
        .collect();
    let mut scan_simplex = |simplex_key| -> Result<(), DelaunayValidationError> {
        let Some(simplex) = tds.simplex(simplex_key) else {
            return Ok(());
        };
        simplex
            .is_valid()
            .map_err(|source| DelaunayValidationError::InvalidSimplex {
                simplex_key,
                source,
            })?;
        let points = exact_periodic_simplex_points(
            tds,
            simplex_key,
            simplex,
            model,
            &periods,
            &exact_points,
        )?;
        let center =
            exact_circumcenter_from_coordinates(&points[0], points.iter().skip(1).cloned())
                .map_err(|source| DelaunayValidationError::Circumsphere {
                    simplex_key,
                    source: Box::new(source),
                })?
                .into_array();
        let radius_squared: BigRational = center
            .iter()
            .zip(&points[0])
            .map(|(center, point)| {
                let delta = center - point;
                &delta * &delta
            })
            .sum();
        let offending_vertex = tds.vertex_keys().find(|&vertex_key| {
            let point = &exact_points[&vertex_key];
            let distance_squared: BigRational = (0..D)
                .map(|axis| {
                    let delta = &center[axis] - &point[axis];
                    let image = (&delta / &periods[axis]).round();
                    let residual = delta - &periods[axis] * image;
                    &residual * &residual
                })
                .sum();
            distance_squared < radius_squared
        });
        if let Some(offending_vertex) = offending_vertex {
            report.violating_simplices.push(simplex_key);
            report.violation_details.push(DelaunayViolationDetail {
                simplex_key,
                simplex_vertices: simplex.vertices().iter().copied().collect(),
                offending_vertex: Some(offending_vertex),
                neighbor_simplices: simplex
                    .neighbor_slots()
                    .map_or_else(NeighborBuffer::new, |slots| slots.iter().copied().collect()),
            });
        }
        Ok(())
    };
    if let Some(keys) = simplices_to_check {
        for &key in keys {
            scan_simplex(key)?;
        }
    } else {
        for key in tds.simplex_keys() {
            scan_simplex(key)?;
        }
    }
    Ok(report)
}

/// Constructs corners in the same exact lattice geometry used for candidate
/// images, while enforcing the model's chart representability boundary first.
fn exact_periodic_simplex_points<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
    model: &GlobalTopologyModelAdapter<D>,
    periods: &[BigRational; D],
    exact_points: &KeyBasedVertexMap<[BigRational; D]>,
) -> Result<SmallVec<[[BigRational; D]; 8]>, DelaunayValidationError> {
    simplex
        .vertices()
        .iter()
        .enumerate()
        .map(|(slot, &vertex_key)| {
            let vertex = tds.vertex(vertex_key).ok_or_else(|| {
                DelaunayValidationError::TriangulationState {
                    source: TdsError::MissingSimplexVertex {
                        vertex_key,
                        simplex_key,
                        context: "periodic Delaunay report",
                    },
                }
            })?;
            let offset = simplex
                .periodic_vertex_offsets()
                .filter(|_| model.supports_periodic_orientation_offsets())
                .map_or([0; D], |offsets| offsets[slot]);
            model
                .lift_for_orientation(
                    *vertex.point().coords(),
                    simplex.periodic_vertex_offsets().map(|_| offset),
                )
                .map_err(|source| DelaunayValidationError::TopologyModel {
                    simplex_key,
                    vertex_key,
                    source,
                })?;
            Ok(from_fn(|axis| {
                &exact_points[&vertex_key][axis]
                    + &periods[axis] * BigRational::from_integer(offset[axis].into())
            }))
        })
        .collect()
}

/// Builds the compact detail record for a violating simplex that still exists in the TDS.
fn build_violation_detail<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
) -> Option<DelaunayViolationDetail> {
    let simplex = tds.simplex(simplex_key)?;
    let simplex_vertices = simplex.vertices().iter().copied().collect();
    let neighbor_simplices = simplex
        .neighbor_slots()
        .map_or_else(NeighborBuffer::new, |slots| slots.iter().copied().collect());
    let offending_vertex = first_offending_vertex(tds, simplex_key);

    Some(DelaunayViolationDetail {
        simplex_key,
        simplex_vertices,
        offending_vertex,
        neighbor_simplices,
    })
}

/// Finds one external vertex that witnesses a simplex's Delaunay violation, if available.
fn first_offending_vertex<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
) -> Option<VertexKey> {
    let mut simplex_vertex_points: SmallVec<[Point<D>; 8]> = SmallVec::with_capacity(D + 1);
    first_delaunay_violation_witness(
        tds,
        simplex_key,
        &mut simplex_vertex_points,
        can_bound_circumsphere_scan(tds),
    )
    .ok()
    .flatten()
}

impl From<DelaunayViolationDetail> for DelaunayValidationError {
    fn from(detail: DelaunayViolationDetail) -> Self {
        Self::DelaunayViolation {
            simplex_key: detail.simplex_key,
            simplex_vertices: Box::new(detail.simplex_vertices),
            offending_vertex: detail.offending_vertex,
            neighbor_simplices: Box::new(detail.neighbor_simplices),
        }
    }
}

/// Debug helper: print detailed information about the first detected Delaunay
/// violation (or all vertices if none are found) to aid in debugging.
///
/// This function is intended for diagnostics-enabled debugging workflows. It uses the
/// same robust predicates as [`find_delaunay_violations`] (and the crate-private Delaunay-property-only check)
/// and prints:
/// - A triangulation summary (vertex and simplex counts)
/// - All vertices (keys, UUIDs, coordinates)
/// - All violating simplices' vertices
/// - For the first violating simplex:
///   - At least one offending external vertex (if found)
///   - Neighbor information for each facet
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::tds::Tds;
/// use delaunay::prelude::diagnostics::debug_print_first_delaunay_violation;
/// use delaunay::prelude::topology::spaces::GlobalTopology;
///
/// let tds: Tds<(), (), 3> = Tds::empty();
/// debug_print_first_delaunay_violation(&tds, &GlobalTopology::Euclidean, None);
/// ```
#[cfg(feature = "diagnostics")]
#[cfg_attr(docsrs, doc(cfg(feature = "diagnostics")))]
#[expect(
    clippy::too_many_lines,
    reason = "Debug-only helper with intentionally verbose logging"
)]
pub fn debug_print_first_delaunay_violation<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology: &GlobalTopology<D>,
    simplices_subset: Option<&[SimplexKey]>,
) {
    // First, build the structured report used by downstream diagnostics.
    let report = match delaunay_violation_report(tds, topology, simplices_subset) {
        Ok(report) => report,
        Err(e) => {
            tracing::warn!(
                "[Delaunay debug] debug_print_first_delaunay_violation: error while finding violations: {e}"
            );
            return;
        }
    };
    let violations = &report.violating_simplices;
    tracing::debug!(
        "[Delaunay debug] Triangulation summary: {} vertices, {} simplices, {} checked simplices",
        report.number_of_vertices,
        report.number_of_simplices,
        report.checked_simplices,
    );

    // Dump all input vertices once for reproducibility.
    for (vkey, vertex) in tds.vertices() {
        tracing::debug!(
            "[Delaunay debug] Vertex {:?}: uuid={}, point={:?}",
            vkey,
            vertex.uuid(),
            vertex.point()
        );
    }

    if violations.is_empty() {
        tracing::debug!(
            "[Delaunay debug] No Delaunay violations detected for requested simplex subset"
        );
        return;
    }
    tracing::debug!(
        "[Delaunay debug] Delaunay violations detected in {} simplex(s):",
        violations.len()
    );

    // Dump each violating simplex with its vertices.
    for simplex_key in violations {
        match tds.simplex(*simplex_key) {
            Some(simplex) => {
                tracing::debug!(
                    "[Delaunay debug]  Simplex {:?}: uuid={}, vertices:",
                    simplex_key,
                    simplex.uuid()
                );
                for &vkey in simplex.vertices() {
                    match tds.vertex(vkey) {
                        Some(v) => {
                            tracing::debug!(
                                "[Delaunay debug]    vkey={:?}, uuid={}, point={:?}",
                                vkey,
                                v.uuid(),
                                v.point()
                            );
                        }
                        None => {
                            tracing::debug!("[Delaunay debug]    vkey={vkey:?} (missing in TDS)");
                        }
                    }
                }
            }
            None => {
                tracing::debug!(
                    "[Delaunay debug]  Simplex {simplex_key:?} not found in TDS during violation dump"
                );
            }
        }
    }

    // Focus on the first violating simplex to identify at least one offending
    // external vertex and neighbor information.
    let first_simplex_key = violations[0];
    let Some(simplex) = tds.simplex(first_simplex_key) else {
        tracing::debug!(
            "[Delaunay debug] First violating simplex {first_simplex_key:?} not found in TDS"
        );
        return;
    };

    let offending = report.first_violation().and_then(|detail| detail.offending_vertex).and_then(|vkey| {
        tds.vertex(vkey)
            .map(|vertex| (vkey, *vertex.point()))
            .or_else(|| {
                tracing::warn!(
                    "[Delaunay debug] First offending vertex {vkey:?} for simplex {first_simplex_key:?} was not found in TDS",
                );
                None
            })
    });

    if let Some((off_vkey, off_point)) = offending {
        tracing::debug!(
            "[Delaunay debug]  Offending external vertex: vkey={off_vkey:?}, point={off_point:?}",
        );
    } else {
        tracing::debug!(
            "[Delaunay debug]  No offending external vertex found for first violating simplex (possible degeneracy or removed vertices)"
        );
    }

    // Neighbor information for the first violating simplex.
    if let Some(neighbors) = simplex.neighbor_slots() {
        for (facet_idx, neighbor_slot) in neighbors.iter().copied().enumerate() {
            match neighbor_slot {
                NeighborSlot::Neighbor(neighbor_key) => {
                    if let Some(neighbor_simplex) = tds.simplex(neighbor_key) {
                        tracing::debug!(
                            "[Delaunay debug]  facet {facet_idx}: slot=Assigned, neighbor simplex {neighbor_key:?}, uuid={}",
                            neighbor_simplex.uuid()
                        );
                    } else {
                        tracing::debug!(
                            "[Delaunay debug]  facet {facet_idx}: slot=Assigned, neighbor simplex {neighbor_key:?} missing from TDS",
                        );
                    }
                }
                NeighborSlot::Boundary => {
                    tracing::debug!(
                        "[Delaunay debug]  facet {facet_idx}: slot=Boundary (hull facet)"
                    );
                }
                NeighborSlot::Unassigned => {
                    tracing::debug!(
                        "[Delaunay debug]  facet {facet_idx}: slot=Unassigned (missing neighbor wiring)"
                    );
                }
            }
        }
    } else {
        tracing::debug!(
            "[Delaunay debug]  First violating simplex has no neighbors assigned (neighbors() == None)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::algorithms::insertion::repair_neighbor_pointers;
    use crate::core::tds::TdsBuilder;
    use crate::core::vertex::Vertex;
    use crate::delaunay_model::DelaunayTriangulation;
    use crate::delaunay_test_support::init_tracing;
    use crate::geometry::kernel::FastKernel;
    use crate::geometry::traits::coordinate::InvalidCoordinateValue;
    use crate::geometry::util::circumsphere::CircumcenterError;
    use crate::topology::traits::topological_space::ToroidalConstructionMode;
    use crate::triangulation::Triangulation;
    use crate::vertex;
    use slotmap::KeyData;
    use std::{
        assert_matches,
        error::Error,
        mem::{align_of, size_of},
        ptr,
    };
    #[cfg(feature = "diagnostics")]
    use std::{
        io::{self, Write},
        sync::{Arc, Mutex},
    };

    #[test]
    fn euclidean_property_rejects_a_singular_simplex_without_external_vertices() {
        let vertices = [
            vertex![0.0, 0.0].unwrap(),
            vertex![0.25, 0.0].unwrap(),
            vertex![0.5, 0.0].unwrap(),
        ];
        let tds: Tds<(), (), 2> = TdsBuilder::new(&vertices, &[vec![0, 1, 2]])
            .build()
            .unwrap();
        let key = tds.simplex_keys().next().unwrap();
        for error in [
            is_delaunay_property_only(&tds).unwrap_err(),
            delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None).unwrap_err(),
        ] {
            assert_matches!(error, DelaunayValidationError::DegenerateSimplex { simplex_key } if simplex_key == key);
        }
    }

    #[test]
    fn periodic_traversal_singular_chart_keeps_exact_source() {
        // Three collinear corners have no finite circle, independently of
        // lattice images. This is a property-scan error fixture, not Level 4.
        let vertices = [
            vertex![0.0, 0.0].unwrap(),
            vertex![0.25, 0.0].unwrap(),
            vertex![0.5, 0.0].unwrap(),
        ];
        let tds: Tds<(), (), 2> = TdsBuilder::new(&vertices, &[vec![0, 1, 2]])
            .build()
            .unwrap();
        let key = tds.simplex_keys().next().unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let error = delaunay_violation_report(&tds, &topology, None).unwrap_err();
        assert!(
            matches!(&error, DelaunayValidationError::Circumsphere { simplex_key, source } if *simplex_key == key && matches!(source.as_ref(), LaError::Singular { .. }))
        );
        let source = error
            .source()
            .unwrap()
            .downcast_ref::<Box<LaError>>()
            .unwrap();
        assert!(matches!(source.as_ref(), LaError::Singular { .. }));
        println!(
            "error layout bytes: broad_circumcenter={} exact_la={} broad_source_with_key={} exact_source_with_key={} report_error={} exact_source_alignment={} report_alignment={}",
            size_of::<CircumcenterError>(),
            size_of::<LaError>(),
            size_of::<(SimplexKey, CircumcenterError)>(),
            size_of::<(SimplexKey, LaError)>(),
            size_of::<DelaunayValidationError>(),
            align_of::<LaError>(),
            align_of::<DelaunayValidationError>()
        );
    }

    #[test]
    fn periodic_traversal_free_reports_require_compatible_geometry_context() {
        let (tds, _) = Tds::periodic_grid_t2_for_test(false);
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        assert!(
            delaunay_violation_report(&tds, &topology, None)
                .unwrap()
                .is_valid()
        );
        assert!(
            find_delaunay_violations(&tds, &topology, None)
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None),
            Err(DelaunayValidationError::IncompatibleTopology {
                source: GlobalTopologyModelError::PeriodicOffsetsUnsupported {
                    kind: TopologyKind::Euclidean
                },
                ..
            })
        ));
        assert!(matches!(
            find_delaunay_violations(&tds, &GlobalTopology::Euclidean, None),
            Err(DelaunayValidationError::IncompatibleTopology { .. })
        ));
    }

    #[test]
    fn property_reports_reject_unsupported_geometry_even_for_empty_storage() {
        let tds: Tds<(), (), 2> = Tds::empty();
        for topology in [GlobalTopology::Spherical, GlobalTopology::Hyperbolic] {
            let expected = DelaunayValidationError::UnsupportedTopology {
                topology: topology.kind(),
            };
            assert_eq!(
                delaunay_violation_report(&tds, &topology, None),
                Err(expected.clone())
            );
            assert_eq!(
                find_delaunay_violations(&tds, &topology, None),
                Err(expected)
            );
        }
    }

    #[test]
    fn periodic_report_counts_missing_requested_simplices_without_scanning_them() {
        let (tds, _) = Tds::periodic_one_vertex_t2_for_test();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let live = tds.simplex_keys().next().unwrap();
        let keys = [SimplexKey::default(), live];
        let report = delaunay_violation_report(&tds, &topology, Some(&keys)).unwrap();
        assert_eq!(report.checked_simplices, keys.len());
        assert_eq!(report.number_of_simplices, tds.number_of_simplices());
        assert!(report.is_valid());
        assert_eq!(report.violation_details, [] as [DelaunayViolationDetail; 0]);
    }

    #[test]
    fn periodic_report_retains_missing_vertex_error_context() {
        let (mut tds, vertex_key) = Tds::periodic_one_vertex_t2_for_test();
        let simplex_key = tds.simplex_keys().next().unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        tds.remove_vertex_storage_only_for_test(vertex_key);
        let error = delaunay_violation_report(&tds, &topology, Some(&[simplex_key])).unwrap_err();
        assert_matches!(error, DelaunayValidationError::TriangulationState {
            source: TdsError::MissingSimplexVertex { vertex_key: missing, simplex_key: found, context: "periodic Delaunay report" },
        } if missing == vertex_key && found == simplex_key);
    }

    #[test]
    fn periodic_report_rejects_malformed_simplex_before_exact_geometry() {
        let (mut tds, _) = Tds::periodic_one_vertex_t2_for_test();
        let simplex_key = tds.simplex_keys().next().unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        tds.simplex_mut(simplex_key)
            .unwrap()
            .ensure_neighbors_buffer_mut()
            .truncate(2);
        assert_eq!(
            delaunay_violation_report(&tds, &topology, Some(&[simplex_key])),
            Err(DelaunayValidationError::InvalidSimplex {
                simplex_key,
                source: SimplexValidationError::InvalidNeighborsLength {
                    actual: 2,
                    expected: 3,
                    dimension: 2,
                }
            })
        );
    }

    #[cfg(feature = "diagnostics")]
    #[derive(Clone, Default)]
    struct DiagnosticBuffer(Arc<Mutex<Vec<u8>>>);

    #[cfg(feature = "diagnostics")]
    impl Write for DiagnosticBuffer {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn periodic_debug_report_preserves_the_periodic_image_witness() {
        // Every quotient vertex belongs to the simplex. Only another periodic
        // image can witness this violation, so a Euclidean rescan finds none.
        let vertices = [
            vertex![0.0, 0.0].unwrap(),
            vertex![0.75, 0.0].unwrap(),
            vertex![0.5, 1.0 / 1024.0].unwrap(),
        ];
        let tds: Tds<(), (), 2> = TdsBuilder::new(&vertices, &[vec![0, 1, 2]])
            .build()
            .unwrap();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        let report = delaunay_violation_report(&tds, &topology, None).unwrap();
        let detail = report.first_violation().unwrap();
        let offending = detail.offending_vertex.unwrap();
        assert_eq!(first_offending_vertex(&tds, detail.simplex_key), None);

        let output = DiagnosticBuffer::default();
        let writer = output.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            debug_print_first_delaunay_violation(&tds, &topology, None);
        });
        let text = String::from_utf8(output.0.lock().unwrap().clone()).unwrap();
        assert!(
            text.contains(&format!("Offending external vertex: vkey={offending:?}")),
            "{text}"
        );
        assert!(!text.contains("No offending external vertex"));
    }

    #[test]
    fn periodic_traversal_skinny_cells_test_other_images_of_their_own_vertices() {
        fn check<const D: usize>() {
            let vertices: Vec<_> = (0..=D)
                .map(|slot| {
                    let mut point = [0.0; D];
                    if slot == 1 {
                        point[0] = 0.75;
                    }
                    if slot == 2 {
                        point[0] = 0.5;
                        point[1] = 1.0 / 1024.0;
                    }
                    if slot > 2 {
                        point[slot - 1] = 0.25;
                    }
                    vertex!(point).unwrap()
                })
                .collect();
            let tds: Tds<(), (), D> = TdsBuilder::new(&vertices, &[(0..=D).collect()])
                .build()
                .unwrap();
            let model = GlobalTopology::try_toroidal(
                [1.0; D],
                ToroidalConstructionMode::PeriodicImagePoint,
            )
            .unwrap()
            .model();
            let report = periodic_delaunay_violation_report(&tds, &model, None).unwrap();
            // Center coordinate y = -64 + 1/2048. The origin's image at
            // y=-64 is strictly inside, although the only quotient vertices
            // are the simplex's own vertices.
            assert_eq!(report.violating_simplices.len(), 1);
            assert!(report.first_violation().unwrap().offending_vertex.is_some());
        }
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
    }

    #[test]
    fn periodic_traversal_unrepresentable_chart_returns_typed_model_error() {
        let (mut tds, _) = Tds::periodic_grid_t2_for_test(false);
        let key = tds.simplex_keys().next().unwrap();
        let mut offsets = tds
            .simplex(key)
            .unwrap()
            .periodic_vertex_offsets()
            .unwrap()
            .to_vec();
        offsets[0][0] = 2;
        tds.simplex_mut(key)
            .unwrap()
            .set_periodic_vertex_offsets(offsets)
            .unwrap();
        let model = GlobalTopology::try_toroidal(
            [f64::MAX, 1.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        )
        .unwrap()
        .model();
        assert!(
            matches!(periodic_delaunay_violation_report(&tds, &model, Some(&[key])), Err(DelaunayValidationError::TopologyModel { simplex_key, source: GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, .. }, .. }) if simplex_key == key)
        );
    }

    #[test]
    fn periodic_traversal_nearest_image_ties_remain_raw_boundaries() {
        let (tds, _) = Tds::periodic_one_vertex_t2_for_test();
        let model =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap()
                .model();
        // Four nearest images tie on the circle centered at (1/2,1/2),
        // radius squared 1/2. The detailed report does not apply SoS.
        assert!(
            periodic_delaunay_violation_report(&tds, &model, None)
                .unwrap()
                .is_valid()
        );
    }

    fn test_vertex<const D: usize>(coords: [f64; D]) -> Vertex<(), D> {
        vertex!(coords).unwrap()
    }

    fn assert_bounded_scan_preserves_witness<const D: usize>() {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let mut simplex_vertices = vec![
            tds.insert_vertex_with_mapping(test_vertex([0.0; D]))
                .unwrap(),
        ];
        for axis in 0..D {
            let mut coordinate = [0.0; D];
            coordinate[axis] = 1.0;
            simplex_vertices.push(
                tds.insert_vertex_with_mapping(test_vertex(coordinate))
                    .unwrap(),
            );
        }
        let simplex = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(simplex_vertices, None).unwrap(),
            )
            .unwrap();
        for distance in 10..30 {
            tds.insert_vertex_with_mapping(test_vertex([f64::from(distance); D]))
                .unwrap();
        }
        let mut buffer = SmallVec::new();
        assert_eq!(
            first_delaunay_violation_witness(&tds, simplex, &mut buffer, true).unwrap(),
            None
        );
        assert_eq!(
            first_delaunay_violation_witness(&tds, simplex, &mut buffer, false).unwrap(),
            None
        );
        // Deliberately unused vertices also participate in the global property;
        // the optimization makes no connectivity or convex-hull assumption.
        let boundary = tds
            .insert_vertex_with_mapping(test_vertex([1.0; D]))
            .unwrap();
        assert_eq!(
            first_delaunay_violation_witness(&tds, simplex, &mut buffer, true).unwrap(),
            None
        );
        assert_eq!(
            first_delaunay_violation_witness(&tds, simplex, &mut buffer, false).unwrap(),
            None
        );
        let inside = tds
            .insert_vertex_with_mapping(test_vertex([0.5; D]))
            .unwrap();
        assert_eq!(
            first_delaunay_violation_witness(&tds, simplex, &mut buffer, true).unwrap(),
            Some(inside)
        );
        assert_eq!(
            first_delaunay_violation_witness(&tds, simplex, &mut buffer, false).unwrap(),
            Some(inside)
        );
        let report = delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None).unwrap();
        assert_eq!(report.checked_simplices, 1);
        assert_eq!(report.violating_simplices.as_slice(), &[simplex]);
        assert_eq!(
            report.first_violation().unwrap().offending_vertex,
            Some(inside)
        );
        assert_ne!(inside, boundary);
    }

    macro_rules! gen_bounded_scan_tests {
        ($dimension:literal) => {
            pastey::paste! {
                #[test]
                fn [<bounded_global_scan_preserves_witness_ $dimension d>]() {
                    assert_bounded_scan_preserves_witness::<$dimension>();
                }
            }
        };
    }

    gen_bounded_scan_tests!(2);
    gen_bounded_scan_tests!(3);
    gen_bounded_scan_tests!(4);
    gen_bounded_scan_tests!(5);
    gen_bounded_scan_tests!(6);

    #[test]
    fn bounded_scan_retains_exhaustive_path_for_extreme_coordinates() {
        let mut tds: Tds<(), (), 2> = Tds::empty();
        let keys: Vec<_> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            .into_iter()
            .map(|coords| tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap())
            .collect();
        let simplex = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(keys, None).unwrap())
            .unwrap();
        tds.insert_vertex_with_mapping(test_vertex([1.0e308, 0.0]))
            .unwrap();
        assert!(!can_bound_circumsphere_scan(&tds));
        let mut buffer = SmallVec::new();
        let exhaustive = first_delaunay_violation_witness(&tds, simplex, &mut buffer, false);
        assert_eq!(
            first_delaunay_violation_witness(
                &tds,
                simplex,
                &mut buffer,
                can_bound_circumsphere_scan(&tds)
            ),
            exhaustive,
        );
        // The existing exact-rational predicate can represent this squared
        // norm even though it overflows binary64; retain that behavior too.
        assert_eq!(exhaustive.unwrap(), None);
    }

    #[test]
    fn delaunay_validator_reports_no_violations_for_simple_tetrahedron() {
        init_tracing();
        tracing::debug!("Testing Delaunay validator and debug helper on a simple 3D tetrahedron");

        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];

        let dt = DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Public owner-level Delaunay helpers should report no violations.
        assert!(
            dt.is_valid_delaunay().is_ok(),
            "Simple tetrahedron should satisfy the Delaunay property"
        );
        let violations = dt.delaunay_violation_report(None).unwrap();
        assert!(
            violations.is_valid(),
            "owner-level Delaunay report should have no violating simplices for a tetrahedron"
        );

        // Smoke test for the debug helper: it should not panic and should print a
        // summary indicating that no violations were found.
        #[cfg(feature = "diagnostics")]
        dt.debug_print_first_delaunay_violation(None);
    }

    fn build_non_delaunay_quad_2d() -> (Tds<(), (), 2>, SimplexKey, SimplexKey) {
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let a = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0]))
            .unwrap();
        let c = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0]))
            .unwrap();
        let d = tds
            .insert_vertex_with_mapping(test_vertex([0.8, 0.8]))
            .unwrap();

        let simplex_1 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![a, b, c], None).unwrap())
            .unwrap();
        let simplex_2 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![a, c, d], None).unwrap())
            .unwrap();

        tds.assign_incident_simplices().unwrap();
        repair_neighbor_pointers(&mut tds).unwrap();

        (tds, simplex_1, simplex_2)
    }

    #[test]
    fn delaunay_validator_reports_violation_for_non_delaunay_quad_2d() {
        init_tracing();
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let a = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0]))
            .unwrap();
        let c = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0]))
            .unwrap();
        let d = tds
            .insert_vertex_with_mapping(test_vertex([0.8, 0.8]))
            .unwrap();

        let simplex_1 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![a, b, c], None).unwrap())
            .unwrap();
        let simplex_2 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![a, c, d], None).unwrap())
            .unwrap();
        tds.assign_incident_simplices().unwrap();

        match is_delaunay_property_only(&tds) {
            Err(DelaunayValidationError::DelaunayViolation {
                simplex_key,
                offending_vertex,
                ..
            }) => {
                assert!(simplex_key == simplex_1 || simplex_key == simplex_2);
                assert!(offending_vertex.is_some());
            }
            other => panic!("Expected DelaunayViolation, got {other:?}"),
        }
    }

    #[test]
    fn find_delaunay_violations_subset_skips_missing_simplices() {
        init_tracing();
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let a = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0]))
            .unwrap();
        let c = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0]))
            .unwrap();
        let d = tds
            .insert_vertex_with_mapping(test_vertex([0.8, 0.8]))
            .unwrap();

        let simplex_1 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![a, b, c], None).unwrap())
            .unwrap();
        let _simplex_2 = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![a, c, d], None).unwrap())
            .unwrap();
        tds.assign_incident_simplices().unwrap();

        let violations = find_delaunay_violations(
            &tds,
            &GlobalTopology::Euclidean,
            Some(&[simplex_1, SimplexKey::default()]),
        )
        .unwrap();
        assert_eq!(violations.len(), 1);
        assert!(violations.contains(&simplex_1));
    }

    #[test]
    fn delaunay_validation_handles_empty_tds() {
        init_tracing();
        let tds: Tds<(), (), 2> = Tds::empty();

        assert!(is_delaunay_property_only(&tds).is_ok());
        let violations = find_delaunay_violations(&tds, &GlobalTopology::Euclidean, None).unwrap();
        assert!(violations.is_empty());
    }

    #[test]
    fn find_delaunay_violations_subset_filters_non_violating_simplex() {
        init_tracing();
        let (tds, simplex_1, simplex_2) = build_non_delaunay_quad_2d();

        let violations = find_delaunay_violations(&tds, &GlobalTopology::Euclidean, None).unwrap();
        assert_eq!(violations.len(), 1);
        let violating_simplex = violations[0];
        let non_violating_simplex = if violating_simplex == simplex_1 {
            simplex_2
        } else {
            simplex_1
        };

        let subset = find_delaunay_violations(
            &tds,
            &GlobalTopology::Euclidean,
            Some(&[non_violating_simplex]),
        )
        .unwrap();
        assert!(subset.is_empty());
    }

    #[test]
    fn delaunay_property_only_rejects_non_finite_vertex_at_point_boundary() {
        init_tracing();
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let a = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0]))
            .unwrap();
        let c = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0]))
            .unwrap();

        tds.insert_simplex_with_mapping(Simplex::try_new_with_data(vec![a, b, c], None).unwrap())
            .unwrap();

        assert!(Point::<2>::try_new([f64::NAN, 0.0]).is_err());

        assert!(
            is_delaunay_property_only(&tds).is_ok(),
            "delaunay_property_only should remain valid when non-finite vertices are rejected before insertion"
        );
    }

    #[test]
    fn numeric_predicate_error_display_includes_context() {
        let simplex_key = SimplexKey::from(KeyData::from_ffi(1));
        let vertex_key = VertexKey::from(KeyData::from_ffi(2));
        let source = CoordinateConversionError::NonFiniteValue {
            coordinate_index: 0,
            coordinate_value: InvalidCoordinateValue::Nan,
        };
        let err = DelaunayValidationError::NumericPredicateError {
            simplex_key,
            vertex_key,
            source,
        };
        let message = err.to_string();

        assert!(message.contains("Numeric predicate failure"));
        assert!(message.contains("simplex"));
        assert!(message.contains("vertex"));
        assert!(message.contains("Non-finite value"));
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn debug_print_first_delaunay_violation_handles_violations() {
        init_tracing();
        let (tds, _, _) = build_non_delaunay_quad_2d();

        debug_print_first_delaunay_violation(&tds, &GlobalTopology::Euclidean, None);
    }

    #[test]
    fn delaunay_violation_report_summarizes_valid_tds() {
        init_tracing();
        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];
        let dt = DelaunayTriangulation::builder(&vertices).build().unwrap();

        let report = dt.delaunay_violation_report(None).unwrap();

        assert!(report.is_valid());
        assert_eq!(report.number_of_vertices, 4);
        assert_eq!(report.number_of_simplices, 1);
        assert_eq!(report.checked_simplices, 1);
        assert!(report.first_violation().is_none());
    }

    #[test]
    fn delaunay_violation_report_includes_first_violation_detail() {
        init_tracing();
        let (tds, simplex_1, simplex_2) = build_non_delaunay_quad_2d();

        let report = delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None).unwrap();

        assert!(!report.is_valid());
        assert_eq!(report.violating_simplices.len(), 1);
        let detail = report
            .first_violation()
            .expect("violating report should include first violation details");
        assert!(ptr::eq(
            ptr::from_ref(detail),
            ptr::from_ref(&report.violation_details[0]),
        ));
        assert!(detail.simplex_key == simplex_1 || detail.simplex_key == simplex_2);
        assert_eq!(detail.simplex_vertices.len(), 3);
        assert_eq!(detail.neighbor_simplices.len(), 3);
        let expected_neighbor = if detail.simplex_key == simplex_1 {
            simplex_2
        } else {
            simplex_1
        };
        assert!(
            detail.neighbor_simplices.iter().copied().any(
                |slot| matches!(slot, NeighborSlot::Neighbor(key) if key == expected_neighbor)
            ),
            "violation detail should preserve the assigned neighbor slot"
        );
        assert!(detail.offending_vertex.is_some());
    }

    #[test]
    fn delaunay_violation_detail_preserves_neighbor_slot_state() {
        let mut tds: Tds<(), (), 2> = Tds::empty();

        let a = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 0.0]))
            .unwrap();
        let b = tds
            .insert_vertex_with_mapping(test_vertex([1.0, 0.0]))
            .unwrap();
        let c = tds
            .insert_vertex_with_mapping(test_vertex([0.0, 1.0]))
            .unwrap();
        let simplex_key = tds
            .insert_simplex_with_mapping(Simplex::try_new_with_data(vec![a, b, c], None).unwrap())
            .unwrap();
        tds.assign_neighbors().unwrap();

        {
            let simplex = tds.simplex_mut(simplex_key).unwrap();
            simplex.ensure_neighbors_buffer_mut()[1] = NeighborSlot::Unassigned;
        }

        let detail = build_violation_detail(&tds, simplex_key).unwrap();

        assert_eq!(
            detail.neighbor_simplices.as_slice(),
            &[
                NeighborSlot::Boundary,
                NeighborSlot::Unassigned,
                NeighborSlot::Boundary
            ]
        );
    }

    #[test]
    fn delaunay_violation_report_tracks_requested_subset_size() {
        init_tracing();
        let (tds, simplex_1, _) = build_non_delaunay_quad_2d();

        let report = delaunay_violation_report(
            &tds,
            &GlobalTopology::Euclidean,
            Some(&[simplex_1, SimplexKey::default()]),
        )
        .unwrap();

        assert_eq!(report.checked_simplices, 2);
        assert_eq!(report.violating_simplices.as_slice(), &[simplex_1]);
        assert_eq!(
            report.first_violation().map(|detail| detail.simplex_key),
            Some(simplex_1)
        );
    }

    #[test]
    fn delaunay_property_only_reports_triangulation_state_on_missing_vertex() {
        init_tracing();
        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];

        let mut tds =
            Triangulation::<FastKernel<f64>, (), (), 3>::build_initial_simplex(&vertices).unwrap();
        let simplex_key = tds.simplex_keys().next().unwrap();
        let original_vertices = {
            let simplex = tds.simplex(simplex_key).unwrap();
            simplex.vertices().to_vec()
        };
        let invalid_vkey = VertexKey::from(KeyData::from_ffi(u64::MAX));

        {
            let simplex = tds.simplex_mut(simplex_key).unwrap();
            simplex.clear_vertex_keys();
            for (idx, &vkey) in original_vertices.iter().enumerate() {
                if idx == 0 {
                    simplex.push_vertex_key(invalid_vkey);
                } else {
                    simplex.push_vertex_key(vkey);
                }
            }
        }

        let err = is_delaunay_property_only(&tds).unwrap_err();
        assert_matches!(
            err,
            DelaunayValidationError::TriangulationState {
                source: TdsError::MissingSimplexVertex {
                    vertex_key,
                    simplex_key: found,
                    context: "Delaunay property validation",
                },
            } if vertex_key == invalid_vkey && found == simplex_key
        );
    }

    #[test]
    fn is_delaunay_property_only_reports_invalid_simplex() {
        init_tracing();
        let vertices = vec![
            test_vertex([0.0, 0.0]),
            test_vertex([1.0, 0.0]),
            test_vertex([0.0, 1.0]),
        ];

        let mut tds =
            Triangulation::<FastKernel<f64>, (), (), 2>::build_initial_simplex(&vertices).unwrap();
        let simplex_key = tds.simplex_keys().next().unwrap();
        let simplex = tds.simplex_mut(simplex_key).unwrap();
        simplex.ensure_neighbors_buffer_mut().truncate(2); // wrong length (expected 3)

        let err = is_delaunay_property_only(&tds).unwrap_err();
        assert_matches!(err, DelaunayValidationError::InvalidSimplex { .. });
    }
}
