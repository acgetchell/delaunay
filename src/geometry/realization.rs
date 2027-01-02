//! Pure predicates for labeled simplex realizations.
//!
//! This module has no TDS, topology, or triangulation storage dependencies. It
//! answers geometric questions about labeled maximal simplices after another
//! layer has chosen the appropriate affine chart. Algorithmic provenance for
//! the Level 4 overlap broad phase is summarized in `REFERENCES.md`,
//! "Realized-Simplex Overlap Detection (Level 4 Validation)".
//!
//! Use [`Triangulation::realization_report`](crate::Triangulation::realization_report)
//! when validating a stored triangulation. Use this module directly when a
//! caller already has chart-local simplex coordinates and wants the pure
//! geometric Level 4 predicate without TDS storage.
//!
//! # Examples
//!
//! ```rust
//! use delaunay::prelude::geometry::{
//!     LabeledSimplexRealization, LabeledSimplexRealizationError, SimplexIntersectionFailure,
//!     validate_simplex_intersection,
//! };
//!
//! # fn main() -> Result<(), LabeledSimplexRealizationError> {
//! let first = LabeledSimplexRealization::try_new(
//!     [0_usize, 1, 2],
//!     [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
//! )?;
//! let second = LabeledSimplexRealization::try_new(
//!     [0_usize, 1, 3],
//!     [[0.0, 0.0], [1.0, 0.0], [0.25, 0.25]],
//! )?;
//!
//! std::assert_matches!(
//!     validate_simplex_intersection(&first, &second),
//!     Err(SimplexIntersectionFailure::IntersectionOutsideSharedFace { .. })
//! );
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

use std::cmp::Ordering;

use la_stack::BigRational;
use thiserror::Error;

use crate::core::collections::{MAX_PRACTICAL_DIMENSION_SIZE, SmallBuffer, collect_bounded};
use crate::geometry::periodic::ToroidalDomain;
use crate::geometry::point::{Point, ValidatedCoordinates};
use crate::geometry::predicates::{Orientation, simplex_orientation};
use crate::geometry::traits::coordinate::{CoordinateConversionError, InvalidCoordinateValue};
use crate::geometry::util::simplex_lp::{
    IntersectionLinearProgramResult, coordinates_are_identical, intersection_of_exact_lifts,
    intersection_via_legacy_active_sets, intersection_via_linear_program,
    shared_face_fast_confinement,
};

/// Stack-backed buffer for per-simplex realization labels and coordinates.
pub type SimplexRealizationBuffer<T> = SmallBuffer<T, MAX_PRACTICAL_DIMENSION_SIZE>;

/// Validated coordinates for one labeled D-simplex in an affine chart.
///
/// Labels implement [`Eq`] and are unique within the simplex so intersection
/// witnesses can distinguish shared faces from accidental duplicate vertices.
/// Coordinates are finite `f64` values ready to be converted into exact
/// predicate inputs by the triangulation-level realization validator.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{LabeledSimplexRealization, LabeledSimplexRealizationError};
///
/// let triangle = LabeledSimplexRealization::try_new(
///     ["origin", "east", "north"], [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
/// )?;
/// assert_eq!(triangle.labels()[1], "east");
/// assert_eq!(triangle.coordinates()[1], [1.0, 0.0]);
/// # Ok::<(), LabeledSimplexRealizationError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LabeledSimplexRealization<L, const D: usize> {
    labels: SimplexRealizationBuffer<L>,
    coordinates: SimplexRealizationBuffer<[f64; D]>,
}

/// Report the first repeated occurrence of this label in the remaining rows.
fn check_unique_label<L: Eq>(
    labels: &[L],
    first_index: usize,
) -> Result<(), LabeledSimplexRealizationError> {
    if let Some(offset) = labels[first_index + 1..]
        .iter()
        .position(|other| &labels[first_index] == other)
    {
        return Err(LabeledSimplexRealizationError::DuplicateLabel {
            first_index,
            duplicate_index: first_index + offset + 1,
        });
    }
    Ok(())
}

fn validate_labels<L: Eq>(labels: &[L]) -> Result<(), LabeledSimplexRealizationError> {
    (0..labels.len()).try_for_each(|i| check_unique_label(labels, i))
}

impl<L, const D: usize> LabeledSimplexRealization<L, D> {
    /// Builds a labeled D-simplex realization after checking arity, uniqueness, and finite coordinates.
    ///
    /// This is the parse boundary for pure simplex-realization predicates: callers
    /// supply labels and coordinates in matching order, and the constructor
    /// stores only realizations with exactly `D + 1` distinct labels. Labels use
    /// [`Eq`] because they represent vertex identity, not an approximate value.
    ///
    /// # Errors
    ///
    /// Returns [`LabeledSimplexRealizationError::LabelCoordinateLengthMismatch`]
    /// when the two iterators produce different lengths,
    /// [`LabeledSimplexRealizationError::InvalidArity`] when the simplex does not
    /// contain exactly `D + 1` vertices,
    /// [`LabeledSimplexRealizationError::DuplicateLabel`] when a label appears
    /// more than once, or
    /// [`LabeledSimplexRealizationError::NonFiniteCoordinate`] when any coordinate
    /// is NaN or infinite.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::{
    ///     LabeledSimplexRealization, LabeledSimplexRealizationError,
    /// };
    ///
    /// # fn main() -> Result<(), LabeledSimplexRealizationError> {
    /// let simplex = LabeledSimplexRealization::try_new(
    ///     ["a", "b", "c"],
    ///     [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    /// )?;
    ///
    /// assert_eq!(simplex.labels(), ["a", "b", "c"]);
    /// assert_eq!(simplex.coordinates().len(), 3);
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_new(
        labels: impl IntoIterator<Item = L>,
        coordinates: impl IntoIterator<Item = [f64; D]>,
    ) -> Result<Self, LabeledSimplexRealizationError>
    where
        L: Eq,
    {
        let expected = D.saturating_add(1);
        let (labels, label_count) = collect_bounded(labels, expected);
        let (coordinates, coordinate_count) = collect_bounded(coordinates, expected);
        if label_count != coordinate_count {
            return Err(
                LabeledSimplexRealizationError::LabelCoordinateLengthMismatch {
                    label_count,
                    coordinate_count,
                },
            );
        }
        if label_count != expected {
            return Err(LabeledSimplexRealizationError::InvalidArity {
                expected,
                actual: label_count,
            });
        }
        validate_labels(&labels)?;
        validate_coordinate_rows(&coordinates)?;

        Ok(Self {
            labels,
            coordinates,
        })
    }

    /// Returns labels in the same order as the simplex coordinates.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::{
    ///     LabeledSimplexRealization, LabeledSimplexRealizationError,
    /// };
    ///
    /// # fn main() -> Result<(), LabeledSimplexRealizationError> {
    /// let simplex = LabeledSimplexRealization::try_new(
    ///     ["left", "right", "apex"],
    ///     [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
    /// )?;
    ///
    /// assert_eq!(simplex.labels(), ["left", "right", "apex"]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn labels(&self) -> &[L] {
        &self.labels
    }

    /// Returns the D-dimensional coordinates paired with [`labels`](Self::labels).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use approx::assert_abs_diff_eq;
    /// use delaunay::prelude::geometry::{
    ///     LabeledSimplexRealization, LabeledSimplexRealizationError,
    /// };
    ///
    /// # fn main() -> Result<(), LabeledSimplexRealizationError> {
    /// let simplex = LabeledSimplexRealization::try_new(
    ///     [0_usize, 1, 2],
    ///     [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
    /// )?;
    ///
    /// assert_abs_diff_eq!(simplex.coordinates()[2][0], 0.5, epsilon = f64::EPSILON);
    /// assert_abs_diff_eq!(simplex.coordinates()[2][1], 1.0, epsilon = f64::EPSILON);
    /// # Ok(())
    /// # }
    /// ```
    pub fn coordinates(&self) -> &[[f64; D]] {
        &self.coordinates
    }

    /// Rehydrates a validated coordinate row as a [`Point`] without rechecking finiteness.
    pub(crate) fn point_at(&self, vertex_index: usize) -> Option<Point<D>> {
        self.coordinates
            .get(vertex_index)
            .copied()
            .map(Self::point_from_row)
    }

    /// Reuse the finite-coordinate guarantee established when the row entered the realization.
    fn point_from_row(coords: [f64; D]) -> Point<D> {
        Point::from_validated_coordinates(ValidatedCoordinates::from_prevalidated_finite_values(
            coords,
        ))
    }

    /// Keep all `D + 1` stored rows in simplex order when evaluating orientation.
    fn orientation_points(&self) -> SimplexRealizationBuffer<Point<D>> {
        let vertex_count = D + 1;
        let mut points = SimplexRealizationBuffer::with_capacity(vertex_count);
        for index in 0..vertex_count {
            points.push(Self::point_from_row(self.coordinates[index]));
        }
        points
    }

    /// Returns a realization translated by integer multiples of the periodic domain.
    ///
    /// The translated coordinates are re-validated so overflow to non-finite
    /// values becomes a typed realization error rather than a hidden predicate
    /// input.
    ///
    /// # Errors
    ///
    /// Returns [`LabeledSimplexRealizationError::NonFiniteCoordinate`] if translating by
    /// `shift * period` produces a NaN or infinite coordinate. Returns
    /// [`LabeledSimplexRealizationError::DuplicateLabel`] if cloned labels
    /// are no longer distinct.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use approx::assert_abs_diff_eq;
    /// use delaunay::prelude::geometry::{
    ///     LabeledSimplexRealization, LabeledSimplexRealizationError, ToroidalDomain,
    /// };
    ///
    /// # fn main() -> Result<(), LabeledSimplexRealizationError> {
    /// let simplex = LabeledSimplexRealization::try_new(
    ///     [0_usize, 1, 2],
    ///     [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]],
    /// )?;
    /// let translated = simplex.try_translated(&ToroidalDomain::unit(), &[1, -1])?;
    ///
    /// assert_abs_diff_eq!(translated.coordinates()[0][0], 1.0, epsilon = f64::EPSILON);
    /// assert_abs_diff_eq!(translated.coordinates()[0][1], -1.0, epsilon = f64::EPSILON);
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_translated(
        &self,
        domain: &ToroidalDomain<D>,
        shift: &[i32; D],
    ) -> Result<Self, LabeledSimplexRealizationError>
    where
        L: Clone + Eq,
    {
        let labels = self.labels.clone();
        validate_labels(&labels)?;
        let periods = domain.periods();
        let mut translated_coordinates = self.coordinates.clone();
        for coords in &mut translated_coordinates {
            for axis in 0..D {
                coords[axis] = f64::from(shift[axis]).mul_add(periods[axis], coords[axis]);
            }
        }
        validate_coordinate_rows(&translated_coordinates)?;
        Ok(Self {
            labels,
            coordinates: translated_coordinates,
        })
    }
}

/// Validates translated or newly parsed coordinate rows before predicate use.
fn validate_coordinate_rows<const D: usize>(
    coordinates: &SimplexRealizationBuffer<[f64; D]>,
) -> Result<(), LabeledSimplexRealizationError> {
    for (vertex_index, coords) in coordinates.iter().enumerate() {
        for (coordinate_index, coordinate) in coords.iter().enumerate() {
            if !coordinate.is_finite() {
                return Err(LabeledSimplexRealizationError::NonFiniteCoordinate {
                    vertex_index,
                    coordinate_index,
                    coordinate_value: InvalidCoordinateValue::from_debug(coordinate),
                });
            }
        }
    }
    Ok(())
}

/// Errors produced while parsing a labeled simplex realization.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum LabeledSimplexRealizationError {
    /// The label and coordinate iterators produced different lengths.
    #[error("label count {label_count} does not match coordinate count {coordinate_count}")]
    LabelCoordinateLengthMismatch {
        /// Number of labels supplied by the caller.
        label_count: usize,
        /// Number of coordinate rows supplied by the caller.
        coordinate_count: usize,
    },
    /// The realization did not contain exactly D + 1 vertices.
    #[error("invalid simplex realization arity: expected {expected}, got {actual}")]
    InvalidArity {
        /// Required vertex count for one maximal D-simplex.
        expected: usize,
        /// Actual vertex count supplied by the caller.
        actual: usize,
    },
    /// A simplex label appeared more than once.
    #[error("duplicate simplex realization label at indices {first_index} and {duplicate_index}")]
    DuplicateLabel {
        /// First index containing the duplicated label.
        first_index: usize,
        /// Later index containing the same label.
        duplicate_index: usize,
    },
    /// A coordinate was NaN or infinite.
    #[error(
        "non-finite coordinate at vertex {vertex_index}, coordinate {coordinate_index}: {coordinate_value}"
    )]
    NonFiniteCoordinate {
        /// Index of the vertex with the invalid coordinate.
        vertex_index: usize,
        /// Coordinate axis containing the invalid value.
        coordinate_index: usize,
        /// Classified invalid floating-point value.
        coordinate_value: InvalidCoordinateValue,
    },
}

/// Barycentric witness showing where two simplex realizations overlap illegally.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimplexIntersectionWitness<L> {
    /// Labels appearing in both simplex realizations.
    pub shared: SimplexRealizationBuffer<L>,
    /// Labels from the first simplex with positive witness weight outside the shared face.
    pub first_only_witness: SimplexRealizationBuffer<L>,
    /// Labels from the second simplex with positive witness weight outside the shared face.
    pub second_only_witness: SimplexRealizationBuffer<L>,
}

/// Failure modes for exact simplex-intersection validation.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum SimplexIntersectionFailure<L> {
    /// Label equality changed after construction of one of the operands.
    #[error("invalid labels in simplex operand {operand}: {source}")]
    InvalidLabels {
        /// Zero-based index of the invalid operand.
        operand: usize,
        /// Duplicate label positions.
        source: LabeledSimplexRealizationError,
    },
    /// Exact intersection certification requires a matrix larger than the backend supports.
    #[error(
        "exact simplex-intersection validation does not support dimension {dimension} (maximum {max})"
    )]
    UnsupportedDimension {
        /// Requested coordinate dimension.
        dimension: usize,
        /// Largest dimension supported by the complete exact fallback.
        max: usize,
    },
    /// The first simplex basis is singular, so barycentric coordinates are undefined.
    #[error("simplex barycentric basis is singular")]
    SingularBarycentricBasis,
    /// Exact certification failed for a reason other than a singular candidate.
    #[error("exact simplex-intersection solver failed: {source}")]
    SolverFailed {
        /// Typed backend diagnostic; no geometric classification was made.
        #[source]
        source: CoordinateConversionError,
    },
    /// Enumerating all candidate vertices exceeded the explicit work limit.
    #[error("simplex-intersection active-set budget of {limit} candidates exhausted")]
    ActiveSetBudgetExceeded {
        /// Maximum number of candidate systems permitted.
        limit: usize,
    },
    /// The simplices intersect at a point involving non-shared vertices.
    #[error("simplices intersect outside their shared face")]
    #[non_exhaustive]
    IntersectionOutsideSharedFace {
        /// Barycentric witness for the illegal intersection.
        witness: SimplexIntersectionWitness<L>,
    },
}

/// Coordinate-span witness for a simplex that is too wide for one periodic chart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeriodicSimplexSpan {
    /// Periodic axis whose coordinate span reaches or exceeds the period.
    axis: usize,
    /// Coordinate span along [`axis`](Self::axis).
    span: f64,
    /// Fundamental-domain period along [`axis`](Self::axis).
    period: f64,
}

impl PeriodicSimplexSpan {
    /// Periodic axis whose coordinate span reaches or exceeds the period.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::{
    ///     LabeledSimplexRealization, LabeledSimplexRealizationError, ToroidalDomain, periodic_simplex_span,
    /// };
    ///
    /// let simplex = LabeledSimplexRealization::try_new(
    ///     [0, 1, 2], [[0.0, 0.0], [1.25, 0.0], [0.0, 0.25]],
    /// )?;
    /// let violation = periodic_simplex_span(&simplex, &ToroidalDomain::unit());
    /// assert_eq!(violation.map(|v| v.axis()), Some(0));
    /// # Ok::<(), LabeledSimplexRealizationError>(())
    /// ```
    #[must_use]
    pub const fn axis(&self) -> usize {
        self.axis
    }

    /// Coordinate span along [`axis`](Self::axis).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::{
    ///     LabeledSimplexRealization, LabeledSimplexRealizationError, ToroidalDomain, periodic_simplex_span,
    /// };
    ///
    /// let simplex = LabeledSimplexRealization::try_new(
    ///     [0, 1, 2], [[0.0, 0.0], [1.25, 0.0], [0.0, 0.25]],
    /// )?;
    /// let violation = periodic_simplex_span(&simplex, &ToroidalDomain::unit());
    /// assert_eq!(violation.map(|v| v.span()), Some(1.25));
    /// # Ok::<(), LabeledSimplexRealizationError>(())
    /// ```
    #[must_use]
    pub const fn span(&self) -> f64 {
        self.span
    }

    /// Fundamental-domain period along [`axis`](Self::axis).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::{
    ///     LabeledSimplexRealization, LabeledSimplexRealizationError, ToroidalDomain, periodic_simplex_span,
    /// };
    ///
    /// let simplex = LabeledSimplexRealization::try_new(
    ///     [0, 1, 2], [[0.0, 0.0], [1.25, 0.0], [0.0, 0.25]],
    /// )?;
    /// let violation = periodic_simplex_span(&simplex, &ToroidalDomain::unit());
    /// assert_eq!(violation.map(|v| v.period()), Some(1.0));
    /// # Ok::<(), LabeledSimplexRealizationError>(())
    /// ```
    #[must_use]
    pub const fn period(&self) -> f64 {
        self.period
    }
}

/// Returns the closed coordinate range of a simplex along one axis.
///
/// Returns [`None`] when `axis >= D`.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{
///     LabeledSimplexRealization, LabeledSimplexRealizationError, coordinate_range_for_axis,
/// };
/// use approx::abs_diff_eq;
///
/// # fn main() -> Result<(), LabeledSimplexRealizationError> {
/// let simplex = LabeledSimplexRealization::try_new(
///     [0_usize, 1, 2],
///     [[-1.0, 0.0], [2.0, 0.5], [0.0, 1.0]],
/// )?;
///
/// std::assert_matches!(
///     coordinate_range_for_axis(&simplex, 0),
///     Some((min, max))
///         if abs_diff_eq!(min, -1.0, epsilon = f64::EPSILON)
///             && abs_diff_eq!(max, 2.0, epsilon = f64::EPSILON)
/// );
/// assert_eq!(coordinate_range_for_axis(&simplex, 2), None);
/// # Ok(())
/// # }
/// ```
pub fn coordinate_range_for_axis<L, const D: usize>(
    simplex: &LabeledSimplexRealization<L, D>,
    axis: usize,
) -> Option<(f64, f64)> {
    if axis >= D {
        return None;
    }

    Some(simplex.coordinates.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(min_coord, max_coord), coords| (min_coord.min(coords[axis]), max_coord.max(coords[axis])),
    ))
}

/// Returns whether two simplex axis-aligned bounding boxes overlap.
///
/// This is a conservative broad-phase predicate: a `true` result means the
/// boxes overlap and exact simplex-intersection validation may be needed, not
/// that the simplices themselves necessarily intersect.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{
///     LabeledSimplexRealization, LabeledSimplexRealizationError,
///     axis_aligned_bounding_boxes_overlap,
/// };
///
/// # fn main() -> Result<(), LabeledSimplexRealizationError> {
/// let first = LabeledSimplexRealization::try_new(
///     [0_usize, 1, 2],
///     [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
/// )?;
/// let second = LabeledSimplexRealization::try_new(
///     [3_usize, 4, 5],
///     [[2.0, 2.0], [3.0, 2.0], [2.0, 3.0]],
/// )?;
///
/// assert!(!axis_aligned_bounding_boxes_overlap(&first, &second));
/// # Ok(())
/// # }
/// ```
pub fn axis_aligned_bounding_boxes_overlap<L1, L2, const D: usize>(
    first: &LabeledSimplexRealization<L1, D>,
    second: &LabeledSimplexRealization<L2, D>,
) -> bool {
    (0..D).all(|axis| {
        let Some((first_min, first_max)) = coordinate_range_for_axis(first, axis) else {
            return false;
        };
        let Some((second_min, second_max)) = coordinate_range_for_axis(second, axis) else {
            return false;
        };
        first_max >= second_min && second_max >= first_min
    })
}

/// Finds the first periodic axis whose simplex span cannot fit in one chart.
///
/// The domain already carries finite, strictly positive periods. A span that
/// overflows `f64` still exceeds its finite period and produces a witness.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{
///     LabeledSimplexRealization, LabeledSimplexRealizationError,
///     ToroidalDomain, periodic_simplex_span,
/// };
///
/// # fn main() -> Result<(), LabeledSimplexRealizationError> {
/// let simplex = LabeledSimplexRealization::try_new(
///     [0_usize, 1, 2],
///     [[0.0, 0.0], [1.0, 0.0], [0.0, 0.25]],
/// )?;
///
/// let span = periodic_simplex_span(&simplex, &ToroidalDomain::unit());
/// assert_eq!(span.map(|witness| witness.axis()), Some(0));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn periodic_simplex_span<L, const D: usize>(
    simplex: &LabeledSimplexRealization<L, D>,
    domain: &ToroidalDomain<D>,
) -> Option<PeriodicSimplexSpan> {
    for (axis, &period) in domain.periods().iter().enumerate() {
        let (min_coord, max_coord) = simplex.coordinates().iter().fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(min_coord, max_coord), coords| {
                let coord = coords[axis];
                (min_coord.min(coord), max_coord.max(coord))
            },
        );
        let span = max_coord - min_coord;
        // On rounded equality use the FastTwoSum residual, with the larger
        // magnitude first. The residual is the exact span minus its rounded value.
        let spans_period = match span.total_cmp(&period) {
            Ordering::Less => false,
            Ordering::Greater => true,
            Ordering::Equal if max_coord.abs() >= min_coord.abs() => max_coord - span >= min_coord,
            Ordering::Equal => -min_coord - span >= -max_coord,
        };
        if spans_period {
            return Some(PeriodicSimplexSpan { axis, span, period });
        }
    }
    None
}

/// Validates that two simplex realizations meet only along labels they share.
///
/// This is the pure geometric core of Level 4 overlap validation. It uses
/// exact rational barycentric arithmetic after coordinates have been parsed as
/// finite f64 values. Exact intersection certification currently supports
/// dimensions through 8, using exact systems through order ten. This standalone
/// API does not extend point-driven construction, `ExactPredicates`, or complete
/// `SoS` support beyond their separate D ≤ 6 contracts. Provisional floating-point
/// bases require exact certification; the fallback visits at most 50,000 active
/// sets (the complete D=8 envelope has 43,758).
///
/// # Errors
///
/// Label equality must stay stable during the call. Returns
/// [`SimplexIntersectionFailure::InvalidLabels`] for duplicates introduced since construction.
/// Returns [`SimplexIntersectionFailure::UnsupportedDimension`] above dimension 8.
/// Backend and work-limit failures remain explicit through
/// [`SimplexIntersectionFailure::SolverFailed`] and
/// [`SimplexIntersectionFailure::ActiveSetBudgetExceeded`].
/// Returns [`SimplexIntersectionFailure::SingularBarycentricBasis`] when the
/// first simplex cannot define barycentric coordinates, or
/// [`SimplexIntersectionFailure::IntersectionOutsideSharedFace`] when the
/// intersection extends beyond the common labeled face. This includes touching
/// at an unshared vertex even when the interiors are disjoint.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{
///     LabeledSimplexRealization, LabeledSimplexRealizationError, SimplexIntersectionFailure,
///     validate_simplex_intersection,
/// };
///
/// # fn main() -> Result<(), LabeledSimplexRealizationError> {
/// let first = LabeledSimplexRealization::try_new(
///     [0_usize, 1, 2],
///     [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
/// )?;
/// let second = LabeledSimplexRealization::try_new(
///     [0_usize, 1, 3],
///     [[0.0, 0.0], [1.0, 0.0], [0.25, 0.25]],
/// )?;
///
/// std::assert_matches!(
///     validate_simplex_intersection(&first, &second),
///     Err(SimplexIntersectionFailure::IntersectionOutsideSharedFace { .. })
/// );
/// # Ok(())
/// # }
/// ```
pub fn validate_simplex_intersection<L, const D: usize>(
    first: &LabeledSimplexRealization<L, D>,
    second: &LabeledSimplexRealization<L, D>,
) -> Result<(), SimplexIntersectionFailure<L>>
where
    L: Clone + Eq,
{
    let face = SharedFace::try_new(first, second)?;
    // Only the general solver and its witnesses need owned labels.
    let shared_labels = || face.labels(first);
    let basis_orientation = realization_orientation(first);
    if basis_orientation == Some(Orientation::DEGENERATE) {
        return Err(SimplexIntersectionFailure::SingularBarycentricBasis);
    }
    if basis_orientation.is_none() {
        // Above the orientation predicate's envelope, establish exact basis
        // admissibility before any geometric separator can accept the pair.
        return intersection_result(intersection_via_linear_program(
            first,
            second,
            &shared_labels(),
            true,
        ));
    }
    let second_orientation = realization_orientation(second);
    if second_orientation == Some(Orientation::DEGENERATE) {
        return intersection_result(intersection_via_legacy_active_sets(
            first,
            second,
            &shared_labels(),
        ));
    }
    if shared_face_fast_confinement(first, second, face) {
        return Ok(());
    }
    if let Some(orientation) = basis_orientation
        && (simplex_is_strictly_outside_a_facet(first, second, orientation)
            || second_orientation.is_some_and(|orientation| {
                simplex_is_strictly_outside_a_facet(second, first, orientation)
            })
            || intersection_is_confined_by_orientation(first, second, face, orientation))
    {
        return Ok(());
    }

    intersection_result(intersection_via_linear_program(
        first,
        second,
        &shared_labels(),
        false,
    ))
}

/// Validate an image pair with a previously certified, nonsingular first basis.
pub(crate) fn validate_lifted_intersection<L: Clone + Eq, const D: usize>(
    first: &LabeledSimplexRealization<L, D>,
    second: &LabeledSimplexRealization<L, D>,
    basis: &[[BigRational; D]],
    points: &[[BigRational; D]],
) -> Result<(), SimplexIntersectionFailure<L>> {
    let face = SharedFace::try_new(first, second)?;
    intersection_result(intersection_of_exact_lifts(
        first,
        second,
        &face.labels(first),
        basis,
        points,
    ))
}

/// Maps one private exact-intersection result onto the public typed error surface.
fn intersection_result<L>(
    result: IntersectionLinearProgramResult<L>,
) -> Result<(), SimplexIntersectionFailure<L>> {
    match result {
        IntersectionLinearProgramResult::Valid => Ok(()),
        IntersectionLinearProgramResult::Invalid(witness) => {
            Err(SimplexIntersectionFailure::IntersectionOutsideSharedFace { witness })
        }
        IntersectionLinearProgramResult::SingularBarycentricBasis => {
            Err(SimplexIntersectionFailure::SingularBarycentricBasis)
        }
        IntersectionLinearProgramResult::SolverFailed { source } => {
            Err(SimplexIntersectionFailure::SolverFailed {
                source: (*source).into(),
            })
        }
        IntersectionLinearProgramResult::ActiveSetBudgetExceeded { limit } => {
            Err(SimplexIntersectionFailure::ActiveSetBudgetExceeded { limit })
        }
    }
}

/// Computes one simplex orientation through the filtered-exact predicate path.
fn realization_orientation<L, const D: usize>(
    simplex: &LabeledSimplexRealization<L, D>,
) -> Option<Orientation> {
    simplex_orientation(&simplex.orientation_points()).ok()
}

/// Proves disjointness when one simplex lies strictly beyond a facet of another.
///
/// Replacing facet-opposite basis vertex `i` with a point `p` scales the basis
/// orientation by the barycentric coordinate of `p` at `i`. If every vertex of
/// the other simplex has the opposite non-zero sign for one `i`, convexity
/// places that entire simplex in the open exterior half-space.
fn simplex_is_strictly_outside_a_facet<L, const D: usize>(
    basis: &LabeledSimplexRealization<L, D>,
    other: &LabeledSimplexRealization<L, D>,
    basis_orientation: Orientation,
) -> bool {
    let basis_points = basis.orientation_points();

    (0..basis.labels().len()).any(|basis_index| {
        let mut replaced_points = basis_points.clone();
        (0..other.coordinates().len()).all(|other_index| {
            let Some(other_point) = other.point_at(other_index) else {
                return false;
            };
            replaced_points[basis_index] = other_point;
            simplex_orientation(&replaced_points).is_ok_and(|orientation| {
                orientation != basis_orientation && orientation != Orientation::DEGENERATE
            })
        })
    })
}

/// Uses filtered-exact orientation signs to prove confinement to the shared face.
///
/// Replacing basis vertex `i` with a point `p` changes the orientation
/// determinant by the barycentric coordinate of `p` at `i`. Therefore, when
/// every vertex of the other simplex has a zero or opposite determinant sign
/// for each non-shared basis vertex, convexity proves that any point in both
/// simplices has zero weight outside the shared face.
fn intersection_is_confined_by_orientation<L, const D: usize>(
    basis: &LabeledSimplexRealization<L, D>,
    other: &LabeledSimplexRealization<L, D>,
    face: SharedFace,
    basis_orientation: Orientation,
) -> bool {
    if !face.coincident {
        return false;
    }

    let basis_points = basis.orientation_points();

    for basis_index in 0..basis.labels().len() {
        if face.in_first(basis_index) {
            continue;
        }
        let mut replaced_points = basis_points.clone();
        for other_index in 0..other.coordinates().len() {
            let Some(other_point) = other.point_at(other_index) else {
                return false;
            };
            replaced_points[basis_index] = other_point;
            let Ok(replaced_orientation) = simplex_orientation(&replaced_points) else {
                return false;
            };
            if replaced_orientation == basis_orientation {
                return false;
            }
        }
    }
    true
}

/// Shared vertex membership for one intersection query. Each mask is in its
/// own simplex's row order. Matching labels can have different coordinates.
#[derive(Clone, Copy, Debug)]
pub(super) struct SharedFace {
    first: u16,
    second: u16,
    pub(super) coincident: bool,
}

impl SharedFace {
    /// Recheck both operands because interior mutability can change equality
    /// between queries. Never cache a match across calls.
    fn try_new<L: Eq, const D: usize>(
        first: &LabeledSimplexRealization<L, D>,
        second: &LabeledSimplexRealization<L, D>,
    ) -> Result<Self, SimplexIntersectionFailure<L>> {
        // The LP uses order D + 2 through D = 8, so each mask needs at most nine bits.
        if D > 8 {
            return Err(SimplexIntersectionFailure::UnsupportedDimension {
                dimension: D,
                max: 8,
            });
        }
        let mut face = Self {
            first: 0,
            second: 0,
            coincident: true,
        };
        for (i, label) in first.labels().iter().enumerate() {
            check_unique_label(first.labels(), i).map_err(|source| {
                SimplexIntersectionFailure::InvalidLabels { operand: 0, source }
            })?;
            if let Some(j) = second.labels().iter().position(|other| label == other) {
                face.first |= 1 << i;
                face.second |= 1 << j;
                face.coincident &=
                    coordinates_are_identical(&first.coordinates()[i], &second.coordinates()[j]);
            }
        }
        validate_labels(second.labels())
            .map_err(|source| SimplexIntersectionFailure::InvalidLabels { operand: 1, source })?;
        Ok(face)
    }

    pub(super) const fn in_first(self, i: usize) -> bool {
        self.first & (1 << i) != 0
    }

    pub(super) const fn in_second(self, i: usize) -> bool {
        self.second & (1 << i) != 0
    }

    pub(super) const fn len(self) -> usize {
        self.first.count_ones() as usize
    }

    pub(super) const fn single_vertex(self) -> Option<(usize, usize)> {
        if self.len() == 1 {
            Some((
                self.first.trailing_zeros() as usize,
                self.second.trailing_zeros() as usize,
            ))
        } else {
            None
        }
    }

    pub(super) fn labels<L: Clone, const D: usize>(
        self,
        first: &LabeledSimplexRealization<L, D>,
    ) -> SimplexRealizationBuffer<L> {
        first
            .labels()
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.in_first(i))
            .map(|(_, label)| label.clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::geometry::matrix::{LaError, StackMatrixDispatchError};

    use approx::assert_abs_diff_eq;

    use std::cell::Cell;
    use std::{assert_matches, iter};

    #[test]
    fn intersection_result_preserves_solver_failure_and_budget() {
        let source = LaError::non_finite_input_matrix(2, 5);
        assert_eq!(
            intersection_result::<u8>(IntersectionLinearProgramResult::SolverFailed {
                source: Box::new(StackMatrixDispatchError::La { source }),
            }),
            Err(SimplexIntersectionFailure::SolverFailed {
                source: CoordinateConversionError::LinearAlgebraFailure {
                    source: Box::new(source),
                },
            })
        );
        assert_eq!(
            intersection_result::<u8>(IntersectionLinearProgramResult::ActiveSetBudgetExceeded {
                limit: 17,
            }),
            Err(SimplexIntersectionFailure::ActiveSetBudgetExceeded { limit: 17 })
        );
    }

    #[test]
    fn labeled_simplex_realization_rejects_label_coordinate_length_mismatch() {
        let err =
            LabeledSimplexRealization::<_, 2>::try_new(vec![0, 1, 2], vec![[0.0, 0.0], [1.0, 0.0]])
                .unwrap_err();

        assert_matches!(
            err,
            LabeledSimplexRealizationError::LabelCoordinateLengthMismatch {
                label_count: 3,
                coordinate_count: 2,
            }
        );
    }

    #[test]
    fn labeled_simplex_realization_rejects_invalid_arity() {
        let err = LabeledSimplexRealization::<_, 2>::try_new(
            vec![0, 1, 2, 3],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        )
        .unwrap_err();

        assert_matches!(
            err,
            LabeledSimplexRealizationError::InvalidArity {
                expected: 3,
                actual: 4,
            }
        );
    }

    #[test]
    fn intersection_rechecks_mutable_labels_on_both_operands() {
        let first = LabeledSimplexRealization::try_new(
            [0, 1, 2].map(Cell::new),
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap();
        let second = LabeledSimplexRealization::try_new(
            [0, 3, 4].map(Cell::new),
            [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]],
        )
        .unwrap();
        first.labels()[1].set(0);
        assert!(matches!(
            first.try_translated(&ToroidalDomain::unit(), &[1, 0]),
            Err(LabeledSimplexRealizationError::DuplicateLabel {
                first_index: 0,
                duplicate_index: 1
            })
        ));
        first.labels()[2].set(0);
        for (index, (a, b)) in [(&first, &second), (&second, &first)]
            .into_iter()
            .enumerate()
        {
            assert!(matches!(validate_simplex_intersection(a,b),
                Err(SimplexIntersectionFailure::InvalidLabels { operand, .. }) if operand == index));
        }
    }

    #[test]
    fn labeled_simplex_bounds_streamed_input() {
        let rows = iter::from_fn(|| Some([0.0; 2]));
        let labels = (0..).inspect(|i| assert!(*i < 4));
        assert!(matches!(
            LabeledSimplexRealization::try_new(labels, rows),
            Err(LabeledSimplexRealizationError::InvalidArity { .. }
                | LabeledSimplexRealizationError::LabelCoordinateLengthMismatch { .. })
        ));
    }

    #[test]
    fn labeled_simplex_realization_rejects_duplicate_labels() {
        let err = LabeledSimplexRealization::<_, 2>::try_new(
            vec![0, 1, 0],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap_err();

        assert_matches!(
            err,
            LabeledSimplexRealizationError::DuplicateLabel {
                first_index: 0,
                duplicate_index: 2,
            }
        );
    }

    #[test]
    fn coordinate_range_rejects_out_of_bounds_axis() {
        let simplex = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap();

        assert_eq!(coordinate_range_for_axis(&simplex, 2), None);
    }

    #[test]
    fn shared_face_tracks_reordered_and_mutable_labels() {
        let first = LabeledSimplexRealization::try_new(
            [0, 1, 2].map(Cell::new),
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap();
        let second = LabeledSimplexRealization::try_new(
            [3, 4, 1].map(Cell::new),
            [[2.0, 0.0], [1.0, -1.0], [1.0, 0.0]],
        )
        .unwrap();
        let face = SharedFace::try_new(&first, &second).unwrap();
        assert_eq!(face.single_vertex(), Some((1, 2)));
        assert!(face.coincident);
        assert_eq!(validate_simplex_intersection(&first, &second), Ok(()));
        second.labels()[2].set(5);
        assert_eq!(SharedFace::try_new(&first, &second).unwrap().len(), 0);
        assert_matches!(
            validate_simplex_intersection(&first, &second),
            Err(SimplexIntersectionFailure::IntersectionOutsideSharedFace { witness })
                if witness.first_only_witness.iter().any(|label| label.get() == 1)
                    && witness.second_only_witness.iter().any(|label| label.get() == 5)
        );
    }

    #[test]
    fn disjoint_triangles_do_not_intersect_outside_shared_face() {
        let first = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap();
        let second = LabeledSimplexRealization::try_new(
            vec![3, 4, 5],
            vec![[2.0, 2.0], [3.0, 2.0], [2.0, 3.0]],
        )
        .unwrap();

        assert!(validate_simplex_intersection(&first, &second).is_ok());
    }

    #[test]
    fn orientation_confinement_rejects_mismatched_shared_coordinates() {
        let first =
            LabeledSimplexRealization::try_new([0, 1, 2], [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
                .unwrap();
        let second = LabeledSimplexRealization::try_new(
            [0, 3, 4],
            [[-1.0, -1.0], [-2.0, -1.0], [-1.0, -2.0]],
        )
        .unwrap();
        let orientation = realization_orientation(&first).expect("standard triangle is oriented");

        assert!(!intersection_is_confined_by_orientation(
            &first,
            &second,
            SharedFace::try_new(&first, &second).unwrap(),
            orientation,
        ));
    }

    #[test]
    fn labeled_simplex_realization_rejects_non_finite_coordinates() {
        let err = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[0.0, 0.0], [1.0, f64::NAN], [0.0, 1.0]],
        )
        .unwrap_err();

        assert_matches!(
            err,
            LabeledSimplexRealizationError::NonFiniteCoordinate {
                vertex_index: 1,
                coordinate_index: 1,
                coordinate_value: InvalidCoordinateValue::Nan,
            }
        );
    }

    #[test]
    fn labeled_simplex_realization_rehydrates_points_from_validated_rows() {
        let simplex = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[-0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap();

        let point = simplex.point_at(0).expect("vertex index exists");

        assert_eq!(point.coords()[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(point.coords()[1].to_bits(), 0.0_f64.to_bits());
        assert!(simplex.point_at(3).is_none());
    }

    #[test]
    fn translated_realization_rejects_non_finite_coordinates() {
        let simplex = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap();

        let err = simplex
            .try_translated(&ToroidalDomain::try_new([f64::MAX, 1.0]).unwrap(), &[2, 0])
            .unwrap_err();

        assert_matches!(
            err,
            LabeledSimplexRealizationError::NonFiniteCoordinate {
                vertex_index: 0,
                coordinate_index: 0,
                coordinate_value: InvalidCoordinateValue::PositiveInfinity,
            }
        );
    }

    #[test]
    fn periodic_realization_preserves_validated_domain_across_translations() {
        let simplex = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )
        .unwrap();

        let domain = ToroidalDomain::try_new([2.5, 3.25]).unwrap();
        let translated = simplex.try_translated(&domain, &[1, -1]).unwrap();
        let expected = [[2.5, -3.25], [3.5, -3.25], [2.5, -2.25]];
        assert_eq!(translated.coordinates().len(), expected.len());
        for (actual, expected) in translated.coordinates().iter().zip(expected) {
            for (actual, expected) in actual.iter().zip(expected) {
                assert_abs_diff_eq!(*actual, expected, epsilon = f64::EPSILON);
            }
        }
        assert_eq!(translated.labels(), simplex.labels());
        assert!(periodic_simplex_span(&simplex, &domain).is_none());
        assert!(periodic_simplex_span(&translated, &domain).is_none());
        let restored = translated.try_translated(&domain, &[-1, 1]).unwrap();
        assert_eq!(restored, simplex);
    }

    #[test]
    fn translated_realization_clones_non_copy_labels() {
        let simplex = LabeledSimplexRealization::try_new(
            ["a", "b", "c"].map(String::from),
            [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]],
        )
        .unwrap();

        let translated = simplex
            .try_translated(&ToroidalDomain::unit(), &[1, 0])
            .expect("translation preserves already-validated labels");

        assert_eq!(translated.labels(), simplex.labels());
        assert_abs_diff_eq!(translated.coordinates()[1][0], 1.5, epsilon = f64::EPSILON);
    }

    #[test]
    fn crossing_triangles_report_positive_nonshared_witnesses() {
        let first = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]],
        )
        .unwrap();
        let second = LabeledSimplexRealization::try_new(
            vec![3, 4, 5],
            vec![[2.0, 2.0], [1.0, -1.0], [3.0, 2.0]],
        )
        .unwrap();

        let err = validate_simplex_intersection(&first, &second).unwrap_err();
        assert_matches!(
            err,
            SimplexIntersectionFailure::IntersectionOutsideSharedFace { witness, .. }
                if witness.first_only_witness.iter().any(|label| [0, 1, 2].contains(label))
                    && witness.second_only_witness.iter().any(|label| [3, 4, 5].contains(label))
        );
    }

    #[test]
    fn nine_dimensional_intersections_fail_closed() {
        let mut coords = vec![[0.0; 9]];
        for axis in 0..9 {
            let mut point = [0.0; 9];
            point[axis] = 1.0;
            coords.push(point);
        }
        let first = LabeledSimplexRealization::try_new(0..10, coords.clone()).unwrap();
        let second = LabeledSimplexRealization::try_new(10..20, coords).unwrap();
        // The two labeled simplices coincide geometrically, with no shared face.
        assert_matches!(
            validate_simplex_intersection(&first, &second),
            Err(SimplexIntersectionFailure::UnsupportedDimension {
                dimension: 9,
                max: 8
            })
        );
        // Even a shared-face shortcut must respect the advertised support bound.
        assert_matches!(
            validate_simplex_intersection(&first, &first),
            Err(SimplexIntersectionFailure::UnsupportedDimension {
                dimension: 9,
                max: 8
            })
        );
    }

    #[test]
    fn periodic_span_compares_exact_difference_at_rounded_equality() {
        let delta = 2.0_f64.powi(-55);
        for (min, max, spans) in [
            (delta, 1.0, false),
            (0.0, 1.0, true),
            (-delta, 1.0, true),
            (-1.0, -delta, false),
            (-1.0, 0.0, true),
            (-1.0, delta, true),
        ] {
            let simplex = LabeledSimplexRealization::try_new(
                [0, 1, 2],
                [[min, 0.0], [max, 0.0], [min, 0.25]],
            )
            .unwrap();
            assert_eq!(
                periodic_simplex_span(&simplex, &ToroidalDomain::unit()).is_some(),
                spans
            );
        }
    }

    #[test]
    fn spanning_periodic_simplex_is_detected() {
        let simplex = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 0.25]],
        )
        .unwrap();

        let span = periodic_simplex_span(&simplex, &ToroidalDomain::unit()).unwrap();
        assert_eq!(span.axis(), 0);
        assert_abs_diff_eq!(span.span(), 1.0, epsilon = f64::EPSILON);
        assert_abs_diff_eq!(span.period(), 1.0, epsilon = f64::EPSILON);
    }

    #[test]
    fn periodic_simplex_span_detects_unrepresentable_coordinate_span() {
        let simplex = LabeledSimplexRealization::try_new(
            vec![0, 1, 2],
            vec![[-f64::MAX, 0.0], [f64::MAX, 0.0], [0.0, 0.25]],
        )
        .unwrap();

        let domain = ToroidalDomain::try_new([f64::MAX, 1.0]).unwrap();
        let span = periodic_simplex_span(&simplex, &domain).unwrap();
        assert_eq!(span.axis(), 0);
        assert!(span.span().is_infinite());
        assert_eq!(span.period().to_bits(), f64::MAX.to_bits());
    }
}
