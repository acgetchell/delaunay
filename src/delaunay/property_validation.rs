//! Delaunay empty-circumsphere property scans over triangulation storage.
//!
//! This module is the reusable Level 5 property engine: it answers whether a
//! topology storage violates the Delaunay empty-circumsphere condition and returns
//! repair-oriented keys for offending simplices, vertices, and neighbors. It
//! does not own wrapper-level validation policy, cumulative roll-up, or
//! construction proofs; those live in `validation`.

#![forbid(unsafe_code)]

use crate::core::collections::{
    GeometricPointBuffer, KeyBasedVertexMap, NeighborBuffer, SimplexVertexBuffer,
    SimplexVertexKeyBuffer, ViolationBuffer,
};
use crate::core::simplex::{NeighborSlot, Simplex, SimplexValidationError};
use crate::core::tds::{SimplexKey, Tds, TdsError, VertexKey};
#[cfg(feature = "diagnostics")]
use crate::core::vertex::Vertex;
use crate::diagnostics::count_diagnostic_work;
#[cfg(feature = "diagnostics")]
use crate::diagnostics::deferred_display;
use crate::geometry::matrix::{BigRational, LaError, RationalVector};
#[cfg(feature = "diagnostics")]
use crate::geometry::periodic::ToroidalDomain;
use crate::geometry::periodic::minimum_image_delta;
use crate::geometry::point::Point;
use crate::geometry::predicates::{
    InSphere, Orientation, circumsphere_coordinate_bounds, simplex_orientation,
};
use crate::geometry::robust_predicates::robust_insphere_positive_oriented;
use crate::geometry::traits::coordinate::CoordinateConversionError;
use crate::geometry::util::circumsphere::exact_circumsphere_from_coordinates;
use crate::topology::traits::global_topology_model::{
    GlobalTopologyModel, GlobalTopologyModelAdapter, GlobalTopologyModelError,
};
use crate::topology::traits::topological_space::{GlobalTopology, TopologyKind};

use thiserror::Error;
#[cfg(feature = "diagnostics")]
use tracing::Level;

use std::array::from_fn;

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
/// use delaunay::prelude::validation::*;
/// use delaunay::prelude::construction::*;
///
/// # fn main() -> DelaunayResult<()> {
/// let vertices = vec![
///     vertex![0.0, 0.0]?,
///     vertex![1.0, 0.0]?,
///     vertex![0.0, 1.0]?,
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
    pub const fn is_valid(&self) -> bool {
        self.violating_simplices.is_empty() && self.violation_details.is_empty()
    }

    /// Returns the first violating-simplex detail, if one is present.
    ///
    /// This borrowed view is derived from
    /// [`violation_details`](Self::violation_details), avoiding a second owned
    /// copy that could diverge from the report's canonical detail list.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DelaunayError, DelaunayTriangulationBuilder, vertex};
    ///
    /// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    /// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let report = dt.delaunay_violation_report(None)?;
    /// assert!(report.first_violation().is_none());
    /// # Ok::<(), DelaunayError>(())
    /// ```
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

/// Finds one external vertex that witnesses a simplex's Delaunay violation.
fn first_delaunay_violation_witness<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplex_key: SimplexKey,
    simplex: &Simplex<V, D>,
    simplex_vertex_points: &mut SimplexVertexBuffer<Point<D>>,
    use_bounds: bool,
) -> Result<Option<VertexKey>, DelaunayValidationError> {
    // Validate simplex structure first
    simplex
        .is_valid()
        .map_err(|source| DelaunayValidationError::InvalidSimplex {
            simplex_key,
            source,
        })?;

    // Get the simplex's vertex set for exclusion
    let simplex_vertex_keys = simplex.vertices();

    // Build the simplex's circumsphere
    simplex_vertex_points.clear();
    for &vkey in simplex_vertex_keys {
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
    let orientation = simplex_orientation(simplex_vertex_points).map_err(|source| {
        DelaunayValidationError::Orientation {
            simplex_key,
            source,
        }
    })?;
    if orientation == Orientation::DEGENERATE {
        return Err(DelaunayValidationError::DegenerateSimplex { simplex_key });
    }

    // Normalize the scratch copy once for the exact determinant path.
    // Leave the higher-dimensional distance fallback in its original order.
    if D <= 6 && orientation == Orientation::NEGATIVE {
        simplex_vertex_points.swap(0, 1);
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
        count_diagnostic_work!(PREDICATE_CALLS);

        // Test if this vertex is inside the simplex's circumsphere using ROBUST predicates
        match robust_insphere_positive_oriented(simplex_vertex_points, test_vertex.point()) {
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

/// Preserve numeric-error behavior of exhaustive scans.
fn can_bound_circumsphere_scan<U, V, const D: usize>(tds: &Tds<U, V, D>) -> bool {
    // D<=6 is the exact predicate envelope. This conservative coordinate cap
    // ensures every relative squared norm is representable (<=24e300), so
    // the broad phase stays within its binary64 envelope. Extreme coordinates
    // use the exhaustive scan and the predicate's exact rational cold path.
    (1..=6).contains(&D)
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
pub(crate) fn is_delaunay_property_only<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
) -> Result<(), DelaunayValidationError> {
    // Reusable buffer to minimize allocations
    let mut simplex_vertex_points = SimplexVertexBuffer::with_capacity(D + 1);
    let use_bounds = can_bound_circumsphere_scan(tds);

    for (simplex_key, simplex) in tds.simplices() {
        if let Some(witness) = first_delaunay_violation_witness(
            tds,
            simplex_key,
            simplex,
            &mut simplex_vertex_points,
            use_bounds,
        )? {
            return Err(violation_detail(simplex, simplex_key, witness).into());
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
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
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
    let mut keys = ViolationBuffer::new();
    scan_violations(tds, topology, simplices_to_check, None, |key, _, _| {
        keys.push(key);
    })?;
    Ok(keys)
}

/// Preserve request order and duplicates. Retired keys count toward the requested
/// scope but have no simplex to visit. An unrestricted scan borrows each live slot.
fn visit_requested_simplices<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    subset: Option<&[SimplexKey]>,
    mut visit: impl FnMut(SimplexKey, &Simplex<V, D>) -> Result<(), DelaunayValidationError>,
) -> Result<(), DelaunayValidationError> {
    if let Some(keys) = subset {
        for &key in keys {
            if let Some(simplex) = tds.simplex(key) {
                visit(key, simplex)?;
            }
        }
    } else {
        for (key, simplex) in tds.simplices() {
            visit(key, simplex)?;
        }
    }
    Ok(())
}

/// Record the first witness per violating simplex without repeating a
/// predicate or looking the simplex up again to construct a report.
fn scan_violations<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology: &GlobalTopology<D>,
    subset: Option<&[SimplexKey]>,
    first_image: Option<&mut Option<[BigRational; D]>>,
    record: impl FnMut(SimplexKey, &Simplex<V, D>, VertexKey),
) -> Result<(), DelaunayValidationError> {
    validate_report_model(tds, topology)?;
    if matches!(topology, GlobalTopology::Toroidal { .. }) {
        scan_periodic_violations(tds, &topology.model(), subset, first_image, record)
    } else {
        scan_euclidean_violations(tds, subset, record)
    }
}

fn scan_euclidean_violations<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    simplices_to_check: Option<&[SimplexKey]>,
    mut record: impl FnMut(SimplexKey, &Simplex<V, D>, VertexKey),
) -> Result<(), DelaunayValidationError> {
    let mut simplex_vertex_points = SimplexVertexBuffer::with_capacity(D + 1);
    let use_bounds = can_bound_circumsphere_scan(tds);
    #[cfg(any(test, debug_assertions))]
    tracing::debug!(target: "delaunay::validation::scan",
        requested = simplices_to_check.map(<[_]>::len),
        all = simplices_to_check.is_none(),
        "scanning Euclidean simplices"
    );
    visit_requested_simplices(tds, simplices_to_check, |key, simplex| {
        if let Some(witness) = first_delaunay_violation_witness(
            tds,
            key,
            simplex,
            &mut simplex_vertex_points,
            use_bounds,
        )? {
            record(key, simplex, witness);
        }
        Ok(())
    })?;

    #[cfg(any(test, debug_assertions))]
    tracing::debug!(target: "delaunay::validation::scan",
        checked = simplices_to_check.map_or_else(|| tds.number_of_simplices(), <[_]>::len),
        "Euclidean scan complete"
    );
    Ok(())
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
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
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
    let mut report = DelaunayViolationReport {
        number_of_vertices: tds.number_of_vertices(),
        number_of_simplices: tds.number_of_simplices(),
        checked_simplices: simplices_to_check.map_or_else(|| tds.number_of_simplices(), <[_]>::len),
        violating_simplices: ViolationBuffer::new(),
        violation_details: Vec::new(),
    };
    scan_violations(
        tds,
        topology,
        simplices_to_check,
        None,
        |key, simplex, witness| {
            report.violating_simplices.push(key);
            report
                .violation_details
                .push(violation_detail(simplex, key, witness));
        },
    )?;
    Ok(report)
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

/// Exact chart geometry shared by certification and periodic Bowyer–Watson insertion.
/// Each sphere lives in its own cell's lift, including arbitrary lattice translations.
pub(crate) struct PeriodicCoordinates<const D: usize> {
    pub(crate) periods: [BigRational; D],
    pub(crate) points: KeyBasedVertexMap<[BigRational; D]>,
}

impl<const D: usize> PeriodicCoordinates<D> {
    pub(crate) fn new<U, V>(tds: &Tds<U, V, D>, model: &GlobalTopologyModelAdapter<D>) -> Self {
        let periods = model
            .periodic_domain()
            .expect("periodic coordinates require a periodic model")
            .into_periods()
            .map(|value| BigRational::from_float(value).expect("validated finite period"));
        // The scan borrows immutable storage, so one exact conversion per vertex
        // remains valid for every simplex and candidate image in the scan.
        let exact_points: KeyBasedVertexMap<[BigRational; D]> =
            tds.vertices()
                .map(|(key, vertex)| {
                    let coordinates = vertex.point().coords().map(|value| {
                        BigRational::from_float(value).expect("validated finite point")
                    });
                    (key, coordinates)
                })
                .collect();
        Self {
            periods,
            points: exact_points,
        }
    }

    pub(crate) fn sphere<U, V>(
        &self,
        tds: &Tds<U, V, D>,
        simplex_key: SimplexKey,
        simplex: &Simplex<V, D>,
        model: &GlobalTopologyModelAdapter<D>,
    ) -> Result<(RationalVector<D>, BigRational), DelaunayValidationError> {
        let mut points = exact_periodic_simplex_points(
            tds,
            simplex_key,
            simplex,
            model,
            &self.periods,
            &self.points,
        )?
        .into_iter();
        let reference = points
            .next()
            .ok_or(DelaunayValidationError::InvalidSimplex {
                simplex_key,
                source: SimplexValidationError::VertexCountMismatch {
                    actual: 0,
                    expected: D + 1,
                    dimension: D,
                },
            })?;
        let sphere_error = |source| DelaunayValidationError::Circumsphere {
            simplex_key,
            source: Box::new(source),
        };
        let (center, offset) =
            exact_circumsphere_from_coordinates(&reference, points).map_err(sphere_error)?;
        let radius_squared = offset.dot(&offset);
        Ok((center, radius_squared))
    }

    fn nearest_residual(
        &self,
        center: &RationalVector<D>,
        point: &[BigRational; D],
    ) -> Result<RationalVector<D>, LaError> {
        RationalVector::try_from_fn(|axis| {
            let delta = &center.as_array()[axis] - &point[axis];
            minimum_image_delta(&delta, &self.periods[axis])
        })
    }
}

/// Scans the entire periodic covering set, including other images of vertices
/// belonging to the tested simplex. Squared distance separates by coordinate:
/// rounding each exact (center - point) / period to the nearest integer finds
/// a nearest lattice image. All ties have equal distance, so one suffices for
/// this strict empty-sphere report (which deliberately does not apply `SoS`).
fn scan_periodic_violations<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    model: &GlobalTopologyModelAdapter<D>,
    simplices_to_check: Option<&[SimplexKey]>,
    mut first_image: Option<&mut Option<[BigRational; D]>>,
    mut record: impl FnMut(SimplexKey, &Simplex<V, D>, VertexKey),
) -> Result<(), DelaunayValidationError> {
    let geometry = PeriodicCoordinates::new(tds, model);
    visit_requested_simplices(tds, simplices_to_check, |simplex_key, simplex| {
        simplex
            .is_valid()
            .map_err(|source| DelaunayValidationError::InvalidSimplex {
                simplex_key,
                source,
            })?;
        let (center, radius_squared) = geometry.sphere(tds, simplex_key, simplex, model)?;
        for vertex_key in tds.vertex_keys() {
            let residual = geometry
                .nearest_residual(&center, &geometry.points[&vertex_key])
                .map_err(|source| DelaunayValidationError::Circumsphere {
                    simplex_key,
                    source: Box::new(source),
                })?;
            if residual.dot(&residual) >= radius_squared {
                continue;
            }
            if let Some(image) = first_image.take() {
                // Recover the exact nearest image from this predicate's residual.
                *image = Some(from_fn(|axis| {
                    &center.as_array()[axis] - &residual.as_array()[axis]
                }));
            }
            record(simplex_key, simplex, vertex_key);
            break;
        }
        Ok(())
    })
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
) -> Result<GeometricPointBuffer<BigRational, D>, DelaunayValidationError> {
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

/// Attach the observed vertex and neighbor slots without replaying predicates.
fn violation_detail<V, const D: usize>(
    simplex: &Simplex<V, D>,
    simplex_key: SimplexKey,
    witness: VertexKey,
) -> DelaunayViolationDetail {
    count_diagnostic_work!(DETAIL_BUILDS);
    let simplex_vertices = simplex.vertices().iter().copied().collect();
    let neighbor_simplices = simplex
        .neighbor_slots()
        .map_or_else(NeighborBuffer::new, |slots| slots.iter().copied().collect());

    DelaunayViolationDetail {
        simplex_key,
        simplex_vertices,
        offending_vertex: Some(witness),
        neighbor_simplices,
    }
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

/// Keep only the first witness while counting the entire requested scan.
#[cfg(feature = "diagnostics")]
fn first_violation_summary<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology: &GlobalTopology<D>,
    subset: Option<&[SimplexKey]>,
    image: Option<&mut Option<[BigRational; D]>>,
) -> Result<(usize, Option<DelaunayViolationDetail>), DelaunayValidationError> {
    let mut count = 0;
    let mut first = None;
    scan_violations(tds, topology, subset, image, |key, simplex, witness| {
        count += 1;
        first.get_or_insert_with(|| violation_detail(simplex, key, witness));
    })?;
    Ok((count, first))
}

/// Keep the failure category and simplex searchable at WARN while reserving
/// the full error chain and its geometric details for TRACE.
#[cfg(feature = "diagnostics")]
const fn violation_failure(error: &DelaunayValidationError) -> (&'static str, Option<SimplexKey>) {
    match error {
        DelaunayValidationError::IncompatibleTopology { simplex_key, .. } => {
            ("IncompatibleTopology", Some(*simplex_key))
        }
        DelaunayValidationError::UnsupportedTopology { .. } => ("UnsupportedTopology", None),
        DelaunayValidationError::TopologyModel { simplex_key, .. } => {
            ("TopologyModel", Some(*simplex_key))
        }
        DelaunayValidationError::DegenerateSimplex { simplex_key, .. } => {
            ("DegenerateSimplex", Some(*simplex_key))
        }
        DelaunayValidationError::Orientation { simplex_key, .. } => {
            ("Orientation", Some(*simplex_key))
        }
        DelaunayValidationError::Circumsphere { simplex_key, .. } => {
            ("Circumsphere", Some(*simplex_key))
        }
        DelaunayValidationError::DelaunayViolation { simplex_key, .. } => {
            ("DelaunayViolation", Some(*simplex_key))
        }
        DelaunayValidationError::TriangulationState { source } => {
            let key = match source {
                TdsError::MissingSimplexVertex { simplex_key, .. }
                | TdsError::SimplexNotFound { simplex_key, .. }
                | TdsError::IncidentSimplexMismatch { simplex_key, .. }
                | TdsError::MissingOrientationAssignment { simplex_key }
                | TdsError::RemovedSimplexStillIncident { simplex_key, .. }
                | TdsError::VertexIncidenceMismatch { simplex_key, .. }
                | TdsError::OrientationViolation {
                    simplex1_key: simplex_key,
                    ..
                } => Some(*simplex_key),
                TdsError::DisconnectedReplacement { .. }
                | TdsError::PeriodicFacetKey { .. }
                | TdsError::InvalidVertex { .. }
                | TdsError::InvalidSimplex { .. }
                | TdsError::InvalidNeighbors { .. }
                | TdsError::DuplicateSimplices { .. }
                | TdsError::DuplicateExplicitSimplices { .. }
                | TdsError::FacetSharingViolation { .. }
                | TdsError::ExplicitFacetSharingViolation { .. }
                | TdsError::FailedToCreateSimplex { .. }
                | TdsError::NotNeighbors { .. }
                | TdsError::MappingInconsistency { .. }
                | TdsError::VertexKeyRetrievalFailed { .. }
                | TdsError::VertexNotFound { .. }
                | TdsError::DimensionMismatch { .. }
                | TdsError::IncompleteConstruction { .. }
                | TdsError::IndexOutOfBounds { .. }
                | TdsError::InvalidIncidenceIndex { .. }
                | TdsError::RemovedVertexStillPresent { .. }
                | TdsError::VertexIncidenceCountMismatch { .. }
                | TdsError::ContradictoryOrientationConstraints { .. }
                | TdsError::InconsistentDataStructure { .. }
                | TdsError::Geometric { .. }
                | TdsError::FacetError { .. }
                | TdsError::DuplicateCoordinatesInSimplex { .. } => None,
            };
            ("TriangulationState", key)
        }
        DelaunayValidationError::InvalidSimplex { simplex_key, .. } => {
            ("InvalidSimplex", Some(*simplex_key))
        }
        DelaunayValidationError::NumericPredicateError { simplex_key, .. } => {
            ("NumericPredicateError", Some(*simplex_key))
        }
    }
}

/// Logs a summary and the first violation's keys at DEBUG.
///
/// Requires the `diagnostics` feature. TRACE includes coordinates for that
/// simplex and its witness. A clean report
/// emits no geometry. Use [`delaunay_violation_report`] for all violations
/// or typed scan failures.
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
pub fn debug_print_first_delaunay_violation<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    topology: &GlobalTopology<D>,
    simplices_subset: Option<&[SimplexKey]>,
) {
    const TARGET: &str = "delaunay::validation::violation";
    let geometry = tracing::event_enabled!(target: TARGET, Level::TRACE, message, vkey, point);
    let periodic_geometry = matches!(topology, GlobalTopology::Toroidal { .. })
        && tracing::event_enabled!(target: TARGET, Level::TRACE, message, vkey, point, offset, periods);
    if !tracing::event_enabled!(target: TARGET, Level::DEBUG, message, vertices, simplices, checked, violations)
        && !tracing::event_enabled!(target: TARGET, Level::DEBUG, message, simplex_key, vkey, neighbors)
        && !geometry
        && !periodic_geometry
        && !tracing::event_enabled!(target: TARGET, Level::WARN, message, error, simplex_key)
        && !tracing::event_enabled!(target: TARGET, Level::TRACE, message, source)
    {
        return;
    }
    let mut image = None;
    let scan = first_violation_summary(
        tds,
        topology,
        simplices_subset,
        (geometry || periodic_geometry).then_some(&mut image),
    );
    let (violations, first) = match scan {
        Ok(summary) => summary,
        Err(error) => {
            let (category, simplex_key) = violation_failure(&error);
            tracing::warn!(target: TARGET, error = category, ?simplex_key, "Delaunay violation scan failed");
            tracing::trace!(target: TARGET, source = %error, "Delaunay violation failure detail");
            return;
        }
    };
    tracing::debug!(target: TARGET,
        vertices = tds.number_of_vertices(), simplices = tds.number_of_simplices(),
        checked = simplices_subset.map_or_else(|| tds.number_of_simplices(), <[_]>::len),
        violations, "Delaunay validation summary");
    let Some(detail) = first else {
        return;
    };
    if let Some(vkey) = detail.offending_vertex {
        tracing::debug!(target: TARGET, simplex_key = ?detail.simplex_key,
            ?vkey, neighbors = ?detail.neighbor_simplices, "Offending external vertex");
    }
    if let Some(image) = image {
        let model = topology.model();
        let periods = model.periodic_domain().map(ToroidalDomain::into_periods);
        let offsets = tds
            .simplex(detail.simplex_key)
            .and_then(Simplex::periodic_vertex_offsets)
            .filter(|_| model.supports_periodic_orientation_offsets());
        for (slot, &vkey) in detail.simplex_vertices.iter().enumerate() {
            tracing::trace!(target: TARGET, ?vkey, point = ?tds.vertex(vkey).map(Vertex::point),
                offset = ?offsets.map_or([0; D], |values| values[slot]), ?periods,
                "simplex image (base point plus offset times periods)");
        }
        if let Some(vkey) = detail.offending_vertex {
            tracing::trace!(target: TARGET, ?vkey,
                point = %deferred_display(|| format!("[{}]", image.each_ref().map(ToString::to_string).join(", "))),
                "offending periodic image");
        }
    } else if geometry {
        for &vkey in detail
            .simplex_vertices
            .iter()
            .chain(detail.offending_vertex.iter())
        {
            tracing::trace!(target: TARGET, ?vkey, point = ?tds.vertex(vkey).map(Vertex::point),
                "first violation geometry");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::algorithms::insertion::test_support::repair_neighbor_pointers;
    use crate::core::tds::TdsBuilder;
    use crate::core::test_support::insert_standard_simplex_vertices;
    #[cfg(not(feature = "diagnostics"))]
    use crate::core::vertex::Vertex;
    use crate::delaunay_model::DelaunayTriangulation;
    use crate::geometry::point::test_support::assert_nonfinite_point;
    use crate::geometry::traits::coordinate::InvalidCoordinateValue;
    use crate::geometry::util::circumsphere::CircumcenterError;
    #[cfg(feature = "diagnostics")]
    use crate::tests::capture_trace;
    use crate::tests::{check_retired_switch, test_tracing};
    use crate::topology::traits::topological_space::ToroidalConstructionMode;
    use crate::triangulation::construction::build_initial_simplex;
    use crate::vertex;

    use slotmap::KeyData;
    #[cfg(feature = "diagnostics")]
    use tracing::subscriber::with_default;
    #[cfg(feature = "diagnostics")]
    use tracing_subscriber::fmt as tracing_fmt;

    use std::{
        assert_matches,
        cell::Cell,
        error::Error,
        mem::{align_of, size_of},
        ptr,
    };
    #[cfg(feature = "diagnostics")]
    use std::{
        io::{self, Write},
        sync::{Arc, Mutex},
    };
    thread_local! {
        pub(super) static DETAIL_BUILDS: Cell<usize> = const { Cell::new(0) };
        pub(super) static PREDICATE_CALLS: Cell<usize> = const { Cell::new(0) };
    }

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
        assert_bounded_first_violation(&tds, &topology);
        let offending = detail.offending_vertex.unwrap();
        assert_eq!(
            first_delaunay_violation_witness(
                &tds,
                detail.simplex_key,
                tds.simplex(detail.simplex_key).unwrap(),
                &mut SimplexVertexBuffer::new(),
                false
            )
            .unwrap(),
            None
        );

        let output = DiagnosticBuffer::default();
        let writer = output.clone();
        let subscriber = tracing_fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(Level::DEBUG)
            .with_writer(move || writer.clone())
            .finish();
        with_default(subscriber, || {
            debug_print_first_delaunay_violation(&tds, &topology, None);
        });
        let text = String::from_utf8(output.0.lock().unwrap().clone()).unwrap();
        assert!(
            text.contains("Offending external vertex")
                && text.contains(&format!("vkey={offending:?}")),
            "{text}"
        );
        assert!(!text.contains("No offending external vertex"));
        assert!(!text.contains("point="), "{text}");
        let ((), trace) = capture_trace("delaunay::validation::violation", Level::TRACE, || {
            debug_print_first_delaunay_violation(&tds, &topology, None);
        });
        // The center is (3/8, -64 + 1/2048). The origin's nearest image
        // lies 64 periods below the unshifted vertex.
        assert!(trace.contains("point=[0, -64]"), "{trace}");
        assert!(trace.contains("simplex image"), "{trace}");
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
            let topology = GlobalTopology::try_toroidal(
                [1.0; D],
                ToroidalConstructionMode::PeriodicImagePoint,
            )
            .unwrap();
            let report = delaunay_violation_report(&tds, &topology, None).unwrap();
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
        let topology = GlobalTopology::try_toroidal(
            [f64::MAX, 1.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        )
        .unwrap();
        #[cfg(feature = "diagnostics")]
        for level in [Level::WARN, Level::DEBUG, Level::TRACE] {
            let ((), log) = capture_trace("delaunay::validation::violation", level, || {
                debug_print_first_delaunay_violation(&tds, &topology, Some(&[key]));
            });
            assert!(
                log.contains("TopologyModel") && log.contains(&format!("{key:?}")),
                "{log}"
            );
            assert_eq!(log.contains("source="), level == Level::TRACE, "{log}");
        }
        assert!(
            matches!(delaunay_violation_report(&tds, &topology, Some(&[key])), Err(DelaunayValidationError::TopologyModel { simplex_key, source: GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, .. }, .. }) if simplex_key == key)
        );
    }

    #[test]
    fn periodic_traversal_nearest_image_ties_remain_raw_boundaries() {
        let (tds, _) = Tds::periodic_one_vertex_t2_for_test();
        let topology =
            GlobalTopology::try_toroidal([1.0; 2], ToroidalConstructionMode::PeriodicImagePoint)
                .unwrap();
        // Four nearest images tie on the circle centered at (1/2,1/2),
        // radius squared 1/2. The detailed report does not apply SoS.
        assert!(
            delaunay_violation_report(&tds, &topology, None)
                .unwrap()
                .is_valid()
        );
    }

    fn test_vertex<const D: usize>(coords: [f64; D]) -> Vertex<(), D> {
        vertex!(coords).unwrap()
    }

    fn assert_bounded_scan_preserves_witness<const D: usize>() {
        let mut tds: Tds<(), (), D> = Tds::empty();
        let simplex_vertices = insert_standard_simplex_vertices(&mut tds);
        let simplex = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(simplex_vertices, None).unwrap(),
            )
            .unwrap();
        for distance in 10..30 {
            tds.insert_vertex_with_mapping(test_vertex([f64::from(distance); D]))
                .unwrap();
        }
        let mut buffer = SimplexVertexBuffer::new();
        let mut check_witness = |tds: &Tds<(), (), D>, expected| {
            let cell = tds.simplex(simplex).unwrap();
            for bounded in [true, false] {
                let witness =
                    first_delaunay_violation_witness(tds, simplex, cell, &mut buffer, bounded)
                        .unwrap();
                assert_eq!(witness, expected, "bounded = {bounded}");
            }
        };
        check_witness(&tds, None);
        // Deliberately unused vertices also participate in the global property;
        // the optimization makes no connectivity or convex-hull assumption.
        let boundary = tds
            .insert_vertex_with_mapping(test_vertex([1.0; D]))
            .unwrap();
        check_witness(&tds, None);
        let inside = tds
            .insert_vertex_with_mapping(test_vertex([0.5; D]))
            .unwrap();
        check_witness(&tds, Some(inside));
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
    fn diagnostic_switch_preserves_bounded_insphere_scan() {
        check_retired_switch("DELAUNAY_STRICT_INSPHERE_CONSISTENCY", || {
            let mut tds: Tds<(), (), 2> = Tds::empty();
            let points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
            let keys: Vec<_> = points
                .into_iter()
                .map(|coords| tds.insert_vertex_with_mapping(test_vertex(coords)).unwrap())
                .collect();
            let simplex = tds
                .insert_simplex_with_mapping(Simplex::try_new_with_data(keys, None).unwrap())
                .unwrap();
            let inside = tds
                .insert_vertex_with_mapping(test_vertex([0.2, 0.3]))
                .unwrap();
            assert!(can_bound_circumsphere_scan(&tds));
            assert_eq!(
                first_delaunay_violation_witness(
                    &tds,
                    simplex,
                    tds.simplex(simplex).unwrap(),
                    &mut SimplexVertexBuffer::new(),
                    true
                )
                .unwrap(),
                Some(inside)
            );
        });
    }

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
        let mut buffer = SimplexVertexBuffer::new();
        let cell = tds.simplex(simplex).unwrap();
        let exhaustive = first_delaunay_violation_witness(&tds, simplex, cell, &mut buffer, false);
        assert_eq!(
            first_delaunay_violation_witness(
                &tds,
                simplex,
                cell,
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
        let _tracing = test_tracing("warn");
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

    fn non_delaunay_quad_without_neighbors() -> (Tds<(), (), 2>, SimplexKey, SimplexKey) {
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
        (tds, simplex_1, simplex_2)
    }

    fn build_non_delaunay_quad_2d() -> (Tds<(), (), 2>, SimplexKey, SimplexKey) {
        let (mut tds, simplex_1, simplex_2) = non_delaunay_quad_without_neighbors();
        repair_neighbor_pointers(&mut tds).unwrap();
        (tds, simplex_1, simplex_2)
    }

    #[test]
    fn delaunay_validator_reports_violation_for_non_delaunay_quad_2d() {
        let _tracing = test_tracing("warn");
        let (tds, simplex_1, simplex_2) = non_delaunay_quad_without_neighbors();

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
        let _tracing = test_tracing("warn");
        let (tds, simplex_1, _) = non_delaunay_quad_without_neighbors();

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
        let _tracing = test_tracing("warn");
        let tds: Tds<(), (), 2> = Tds::empty();

        assert!(is_delaunay_property_only(&tds).is_ok());
        let violations = find_delaunay_violations(&tds, &GlobalTopology::Euclidean, None).unwrap();
        assert!(violations.is_empty());
    }

    #[test]
    fn find_delaunay_violations_subset_filters_non_violating_simplex() {
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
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

        assert_nonfinite_point::<2>([f64::NAN, 0.0], 0);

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
    fn assert_bounded_first_violation(tds: &Tds<(), (), 2>, topology: &GlobalTopology<2>) {
        let key = delaunay_violation_report(tds, topology, None)
            .unwrap()
            .first_violation()
            .unwrap()
            .simplex_key;
        let requested = [key; 17];
        let before = PREDICATE_CALLS.get();
        let report = delaunay_violation_report(tds, topology, Some(&requested)).unwrap();
        let calls = PREDICATE_CALLS.get() - before;
        assert_eq!(report.violation_details.len(), requested.len());
        for level in [Level::DEBUG, Level::TRACE] {
            let before = PREDICATE_CALLS.get();
            let details = DETAIL_BUILDS.get();
            let ((), output) = capture_trace("delaunay::validation::violation", level, || {
                debug_print_first_delaunay_violation(tds, topology, Some(&requested));
            });
            assert_eq!(PREDICATE_CALLS.get() - before, calls);
            assert_eq!(DETAIL_BUILDS.get() - details, 1);
            assert!(output.contains("violations=17"), "{output}");
            assert_eq!(output.matches("Offending external vertex").count(), 1);
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn debug_print_first_delaunay_violation_retains_structural_key() {
        let (mut tds, key, _) = build_non_delaunay_quad_2d();
        let missing = tds.simplex(key).unwrap().vertices()[0];
        tds.remove_vertex_storage_only_for_test(missing);

        for level in [Level::WARN, Level::DEBUG, Level::TRACE] {
            let ((), output) = capture_trace("delaunay::validation::violation", level, || {
                debug_print_first_delaunay_violation(
                    &tds,
                    &GlobalTopology::Euclidean,
                    Some(&[key]),
                );
            });
            assert!(output.contains("TriangulationState"), "{output}");
            assert!(
                output.contains(&format!("simplex_key=Some({key:?})")),
                "{output}"
            );
            assert_eq!(
                output.contains("source="),
                level == Level::TRACE,
                "{output}"
            );
            assert_eq!(
                output.contains(&format!("{missing:?}")),
                level == Level::TRACE,
                "{output}"
            );
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn debug_print_first_delaunay_violation_handles_violations() {
        let (tds, _, _) = build_non_delaunay_quad_2d();
        assert_bounded_first_violation(&tds, &GlobalTopology::Euclidean);
        for level in [Level::DEBUG, Level::TRACE] {
            let ((), output) = capture_trace("delaunay", level, || {
                debug_print_first_delaunay_violation(&tds, &GlobalTopology::Euclidean, None);
            });
            assert!(output.contains("Offending external vertex"), "{output}");
            assert_eq!(output.contains("point="), level == Level::TRACE, "{output}");
            assert!(!output.contains("uuid="), "{output}");
            let ((), clean) = capture_trace("delaunay", level, || {
                debug_print_first_delaunay_violation(&tds, &GlobalTopology::Euclidean, Some(&[]));
            });
            assert!(
                !clean.contains("point=") && !clean.contains("uuid="),
                "{clean}"
            );
        }
    }

    #[test]
    fn delaunay_violation_report_summarizes_valid_tds() {
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
        let (tds, simplex_1, simplex_2) = build_non_delaunay_quad_2d();

        let before = PREDICATE_CALLS.get();
        let keys = find_delaunay_violations(&tds, &GlobalTopology::Euclidean, None).unwrap();
        let key_calls = PREDICATE_CALLS.get() - before;
        assert!(key_calls > 0);
        let before = PREDICATE_CALLS.get();
        let report = delaunay_violation_report(&tds, &GlobalTopology::Euclidean, None).unwrap();

        assert_eq!(PREDICATE_CALLS.get() - before, key_calls);
        assert_eq!(report.violating_simplices, keys);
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

        let witness = tds
            .insert_vertex_with_mapping(test_vertex([0.2, 0.2]))
            .unwrap();
        let detail = violation_detail(tds.simplex(simplex_key).unwrap(), simplex_key, witness);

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
    fn requested_simplex_visit_preserves_order_duplicates_and_first_error() {
        let (tds, first, second) = build_non_delaunay_quad_2d();
        let subset = [second, SimplexKey::default(), second, first, second];
        let mut visited = Vec::new();
        let result = visit_requested_simplices(&tds, Some(&subset), |key, simplex| {
            assert_eq!(simplex.uuid(), tds.simplex(key).unwrap().uuid());
            visited.push(key);
            if key == first {
                return Err(DelaunayValidationError::DegenerateSimplex { simplex_key: key });
            }
            Ok(())
        });
        assert_matches!(
            result,
            Err(DelaunayValidationError::DegenerateSimplex { simplex_key }) if simplex_key == first
        );
        assert_eq!(visited, [second, second, first]);
    }

    #[test]
    fn delaunay_violation_report_tracks_requested_subset_size() {
        let _tracing = test_tracing("warn");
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
        let _tracing = test_tracing("warn");
        let vertices = vec![
            test_vertex([0.0, 0.0, 0.0]),
            test_vertex([1.0, 0.0, 0.0]),
            test_vertex([0.0, 1.0, 0.0]),
            test_vertex([0.0, 0.0, 1.0]),
        ];

        let mut tds = build_initial_simplex::<(), (), 3>(&vertices).unwrap();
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
        let _tracing = test_tracing("warn");
        let vertices = vec![
            test_vertex([0.0, 0.0]),
            test_vertex([1.0, 0.0]),
            test_vertex([0.0, 1.0]),
        ];

        let mut tds = build_initial_simplex::<(), (), 2>(&vertices).unwrap();
        let simplex_key = tds.simplex_keys().next().unwrap();
        let simplex = tds.simplex_mut(simplex_key).unwrap();
        simplex.ensure_neighbors_buffer_mut().truncate(2); // wrong length (expected 3)

        let err = is_delaunay_property_only(&tds).unwrap_err();
        assert_matches!(err, DelaunayValidationError::InvalidSimplex { .. });
    }
}
