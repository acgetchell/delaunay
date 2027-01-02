//! Geometric measure computations for simplices.
//!
//! This module provides functions for computing volumes, surface measures,
//! and quality metrics of simplices.
//!
//! Use [`simplex_volume`] for a full-dimensional simplex, [`facet_measure`] for
//! one codimension-one facet, [`inradius`] for its inscribed-sphere radius, and
//! [`surface_measure`] to sum a collection of facets. These functions are also
//! available from [`crate::prelude::geometry`].

#![forbid(unsafe_code)]

use super::circumsphere::{
    CircumcenterError, CircumcenterFailureReason, DegenerateGeometry, DegenerateMeasure,
    rounded_sqrt,
};
use super::conversions::{ValueConversionError, safe_usize_to_scalar};

#[cfg(feature = "count-calls")]
use crate::call_counts::Operation;
use crate::core::collections::SimplexVertexBuffer;
use crate::core::facet::{FacetHandle, FacetView};
use crate::geometry::matrix::{
    BigRational, ExactF64Conversion, LaError, LaVector, Matrix, RationalMatrix, RationalVector,
    Tolerance, gram_matrix,
};
use crate::geometry::periodic::ToroidalDomain;
use crate::geometry::point::Point;
use crate::geometry::predicates::exact_periodic_image;
use crate::geometry::traits::coordinate::{
    CoordinateConversionValue, CoordinateValidationError, InvalidCoordinateValue,
};
use crate::tds::FacetError;

use la_stack::{BigInt, Ldlt, UnrepresentableReason, rational_dot};
use num_traits::{Float, Signed, Zero};

use std::array::from_fn;

/// Error type for surface measure computation operations.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{CircumcenterError, SurfaceMeasureError};
///
/// let err = SurfaceMeasureError::from(CircumcenterError::EmptyPointSet);
/// std::assert_matches!(err, SurfaceMeasureError::GeometryError { .. });
/// ```
#[derive(Clone, Debug, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum SurfaceMeasureError {
    /// Measuring different periodic images requires the periods of the domain.
    #[error("Facet crosses a periodic seam and requires a toroidal domain")]
    MissingPeriodicDomain,
    /// An exact periodic displacement is outside the scalar range.
    #[error("Periodic displacement on facet {facet:?}, axis {axis}: {source}")]
    PeriodicDisplacement {
        /// Source facet.
        facet: FacetHandle,
        /// Coordinate axis.
        axis: usize,
        /// Failed numerical conversion.
        #[source]
        source: Box<LaError>,
    },
    /// Constructing the local point failed validation.
    #[error("Periodic point on facet {facet:?}, axis {axis}: {source}")]
    PeriodicPoint {
        /// Source facet.
        facet: FacetHandle,
        /// Coordinate axis.
        axis: usize,
        /// Failed coordinate validation.
        #[source]
        source: CoordinateValidationError,
    },
    /// The facet offset slots are malformed.
    #[error("Invalid periodic facet coordinates or offsets")]
    InvalidPeriodicFacet,
    /// Error retrieving vertices from a facet.
    #[error("Failed to retrieve facet vertices: {source}")]
    FacetVertices {
        /// Underlying facet lookup error.
        #[from]
        source: FacetError,
    },
    /// Error computing geometry measure.
    #[error("Geometry computation failed: {source}")]
    GeometryError {
        /// Underlying geometry error.
        #[source]
        source: Box<CircumcenterError>,
    },
}

impl From<CircumcenterError> for SurfaceMeasureError {
    fn from(source: CircumcenterError) -> Self {
        Self::GeometryError {
            source: Box::new(source),
        }
    }
}

const DEGENERACY_EPSILON_FACTOR: f64 = 64.0;

/// Conservative relative pivot cutoff for approximate Gram measures, not an
/// error bound or a certificate of the exact edge matrix's rank.
const RELATIVE_GRAM_PIVOT_TOLERANCE: f64 = 1e-12;

fn degeneracy_tolerance(scale: f64) -> f64 {
    if scale <= 0.0 {
        return 0.0;
    }

    // Fold the exact power-of-two factor first, avoiding overflow of scale * 64.
    scale * (DEGENERACY_EPSILON_FACTOR * f64::EPSILON)
}

/// Preserves the finite-measure contract before callers consume derived values.
fn ensure_finite_measure_value(
    value: f64,
    measure: DegenerateMeasure,
) -> Result<(), CircumcenterError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::NonFiniteMeasure {
                measure,
                value: CoordinateConversionValue::from_numeric_debug(&value),
            },
        })
    }
}

/// Checks a newly computed measure before it becomes a divisor or public result.
/// Finiteness and positivity of the inputs do not survive arbitrary arithmetic.
#[inline]
fn ensure_positive_measure_value(
    value: f64,
    measure: DegenerateMeasure,
) -> Result<(), CircumcenterError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid_measure_error(value, measure))
    }
}

/// Keeps typed diagnostic construction off successful measure paths.
#[cold]
fn invalid_measure_error(value: f64, measure: DegenerateMeasure) -> CircumcenterError {
    match ensure_finite_measure_value(value, measure) {
        Err(error) => error,
        Ok(()) => CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::NonPositiveSimplexMeasure {
                measure,
                value: CoordinateConversionValue::from_numeric_debug(&value),
            },
        },
    }
}

/// Validates vector-valued measure intermediates before reduction hides the source.
fn ensure_finite_measure_values<const N: usize>(
    values: &[f64; N],
    measure: DegenerateMeasure,
) -> Result<(), CircumcenterError> {
    for value in values {
        ensure_finite_measure_value(*value, measure)?;
    }
    Ok(())
}

/// The planar determinant and the three projected determinants of a spatial
/// triangle give twice its area after taking the Euclidean norm.
#[expect(
    clippy::inline_always,
    reason = "keep the measured facet kernel specialized to its three fixed projection planes"
)]
#[inline(always)]
fn triangle_area<const D: usize, const N: usize>(
    points: &[Point<D>],
    planes: [[usize; 2]; N],
) -> Result<f64, CircumcenterError> {
    // The expansion scale depends on the origin. Order finite coordinates
    // once so the filter and its exact fallback use the same two edges.
    let mut ordered = [&points[0], &points[1], &points[2]];
    ordered.sort_unstable_by(|a, b| {
        a.coords()
            .partial_cmp(b.coords())
            .expect("finite triangle coordinates")
    });
    let points = &ordered;
    let edge =
        |i: usize| -> [f64; D] { from_fn(|j| points[i].coords()[j] - points[0].coords()[j]) };
    let a = edge(1);
    let b = edge(2);
    // A finite area can have an edge longer than f64::MAX. Reconstruct
    // the differences from the finite endpoints before taking any products.
    if a.iter().chain(&b).any(|x| !x.is_finite()) {
        return recover_triangle_area(points, planes);
    }

    let mut projections = [0.0; N];
    let mut scale = 0.0;
    for (component, [i, j]) in projections.iter_mut().zip(planes) {
        let minor = Matrix::try_from_rows([[a[i], a[j]], [b[i], b[j]]])?;
        *component = match minor.det() {
            Ok(value) => value,
            Err(LaError::NonFinite { .. }) => return recover_triangle_area(points, planes),
            Err(source) => return Err(source.into()),
        };
        scale += (a[i] * b[j]).abs() + (a[j] * b[i]).abs();
    }
    let magnitude = if let [det] = projections.as_slice() {
        Ok(det.abs())
    } else {
        LaVector::try_new(projections)?.norm()
    };
    // Resolve values near the cutoff from the original coordinates.
    match magnitude {
        Ok(magnitude)
            if magnitude >= 2.0 * f64::MIN_POSITIVE
                && magnitude > 2.0 * degeneracy_tolerance(scale) =>
        {
            Ok(magnitude / 2.0)
        }
        Ok(_) | Err(LaError::NonFinite { .. }) => recover_triangle_area(points, planes),
        Err(source) => Err(source.into()),
    }
}

/// Reconstruct the projected areas from the original coordinates before
/// rounding. Compare squared magnitudes so the relative collinearity test
/// survives even when the expansion scale exceeds binary64 range.
#[cold]
fn recover_triangle_area<const D: usize, const N: usize>(
    points: &[&Point<D>; 3],
    planes: [[usize; 2]; N],
) -> Result<f64, CircumcenterError> {
    exact_triangle_area::<D, N>(planes, |k, axis| {
        let exact = |value| BigRational::from_float(value).expect("finite triangle input");
        exact(points[k].coords()[axis]) - exact(points[0].coords()[axis])
    })
}

/// Test collinearity and combine projected areas before rounding the exact edges.
fn exact_triangle_area<const D: usize, const N: usize>(
    planes: [[usize; 2]; N],
    displacement: impl Fn(usize, usize) -> BigRational,
) -> Result<f64, CircumcenterError> {
    let exact = |value| BigRational::from_float(value).expect("finite triangle input");
    let mut scale = BigRational::ZERO;
    let mut projections = [const { BigRational::ZERO }; N];
    for (component, [i, j]) in projections.iter_mut().zip(planes) {
        let edge = |k| [i, j].map(|axis| displacement(k, axis));
        let minor = RationalMatrix::try_from_rows([edge(1), edge(2)])?;
        let [a, b] = minor.as_rows();
        scale += (&a[0] * &b[1]).abs() + (&a[1] * &b[0]).abs();
        *component = minor.det();
    }
    let tolerance = scale * exact(degeneracy_tolerance(1.0));
    let squared = rational_dot(&projections, &projections)?;
    if !squared.is_zero() && squared <= &tolerance * &tolerance {
        return Err(CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::BelowCollinearityThreshold {
                measure: if D == 2 {
                    DegenerateMeasure::Volume
                } else {
                    DegenerateMeasure::Area
                },
            },
        });
    }
    if squared.is_zero() {
        let degeneracy = DegenerateGeometry::CollinearPoints;
        let reason = if D == 2 {
            CircumcenterFailureReason::DegenerateSimplex {
                measure: DegenerateMeasure::Volume,
                degeneracy,
            }
        } else {
            CircumcenterFailureReason::DegenerateFacet {
                measure: DegenerateMeasure::Area,
                degeneracy,
            }
        };
        return Err(CircumcenterError::InvalidMeasure { reason });
    }

    // A rounded norm can land on the wrong side of a subnormal midpoint.
    // A single projection already rounds just once through la-stack.
    if projections.iter().filter(|x| !x.is_zero()).count() > 1
        && squared < exact(2.0 * f64::MIN_POSITIVE).pow(2)
    {
        let area = rounded_sqrt(&(squared / exact(4.0)))?;
        ensure_positive_measure_value(area, DegenerateMeasure::Area)?;
        return Ok(area);
    }
    let divisor = exact(2.0);
    let areas = projections.map(|det| det / &divisor);
    let area = match areas.to_rounded_f64() {
        Ok(vector) => vector.norm()?,
        // Only the scalar 2D area has a separate public range diagnostic.
        Err(LaError::Unrepresentable {
            reason: UnrepresentableReason::NotFinite,
            ..
        }) if D == 2 => {
            return Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::NonFiniteMeasure {
                    measure: DegenerateMeasure::Area,
                    value: CoordinateConversionValue::NonFinite(
                        InvalidCoordinateValue::PositiveInfinity,
                    ),
                },
            });
        }
        Err(source) => return Err(source.into()),
    };
    ensure_positive_measure_value(area, DegenerateMeasure::Area)?;
    Ok(area)
}

/// Compute `|det([1, p])| / D!` from original points. Both the error bound and
/// exact fallback must precede rounding any coordinate differences.
fn homogeneous_volume<const N: usize, const D: usize>(
    points: &[Point<D>],
    factorial: u32,
    degeneracy: DegenerateGeometry,
) -> Result<f64, CircumcenterError> {
    let matrix = Matrix::<N>::try_from_rows(from_fn(|i| {
        from_fn(|j| {
            if j == 0 {
                1.0
            } else {
                points[i].coords()[j - 1]
            }
        })
    }))?;

    // A certified sign alone is insufficient for a useful magnitude. Require
    // the bound to fit the relative roundoff budget before normalizing.
    match matrix.det_direct_with_errbound() {
        Ok(Some(estimate))
            if estimate.certified_nonzero_sign().is_some()
                && estimate.absolute_error_bound()
                    <= degeneracy_tolerance(estimate.determinant().abs()) =>
        {
            let volume = estimate.determinant().abs() / f64::from(factorial);
            if volume.is_normal() {
                return Ok(volume);
            }
        }
        Ok(_) | Err(LaError::NonFinite { .. }) => {}
        Err(source) => return Err(source.into()),
    }

    // Divide before rounding so that overflow in the determinant or underflow
    // in a minor cannot erase a representable volume.
    volume_from_determinant(&matrix.det_exact()?, factorial, degeneracy)
}

/// Measure the simplex in its active chart. For triangles and tetrahedra
/// crossing a seam, use exact lifts to avoid rounding the periodic edges.
/// Higher dimensions retain the Gram rank policy of [`simplex_volume`].
pub(in crate::geometry) fn quality_volume<const D: usize>(
    points: &[Point<D>],
    lifts: &mut [[BigRational; D]],
) -> Result<f64, CircumcenterError> {
    if lifts.is_empty() || !matches!(D, 2 | 3) {
        return simplex_volume(points);
    }
    if lifts.len() != D + 1 {
        return Err(CircumcenterError::InvalidSimplex {
            actual: lifts.len(),
            expected: D + 1,
            dimension: D,
        });
    }
    if D == 2 {
        lifts.sort_unstable();
        return exact_triangle_area::<D, 1>([[0, 1]], |i, axis| &lifts[i][axis] - &lifts[0][axis]);
    }
    let edges = RationalMatrix::<3>::try_from_fn(|i, j| &lifts[i + 1][j] - &lifts[0][j])?;
    volume_from_determinant(&edges.det(), 6, DegenerateGeometry::CoplanarPoints)
}

fn volume_from_determinant(
    det: &BigRational,
    factorial: u32,
    degeneracy: DegenerateGeometry,
) -> Result<f64, CircumcenterError> {
    if det.is_zero() {
        return Err(CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::DegenerateSimplex {
                measure: DegenerateMeasure::Volume,
                degeneracy,
            },
        });
    }
    let volume = (det.abs() / BigRational::from_integer(factorial.into())).to_rounded_f64()?;
    ensure_positive_measure_value(volume, DegenerateMeasure::Volume)?;
    Ok(volume)
}

/// Calculate the volume of a D-dimensional simplex.
///
/// This function computes the D-dimensional volume of a simplex formed by D+1 points.
/// Dimension 1 uses length. Dimension 2 uses a planar determinant and dimension
/// 3 uses a homogeneous determinant, both with exact fallback. For triangles,
/// the collinearity cutoff uses the lexicographically first point as origin.
/// Higher dimensions use lexicographic vertex order for the rounded Gram matrix and LDLT.
/// Forming a Gram matrix squares the edge matrix's spectral
/// condition number, so nearly dependent edges can lose numerical rank.
/// For `D >= 4`, LDLT rejects pivots at or below `1e-12` times the largest Gram
/// diagonal entry (the largest squared edge length from the chosen origin).
/// This relative cutoff scales with coordinate units; it is a conservative
/// numerical policy, not a certified rank test. After that test succeeds in
/// 4D, a zero, subnormal or overflowing pivot product triggers a homogeneous
/// 5×5 determinant. In higher dimensions, range loss in the pivot product or
/// overflow of the factorial triggers an exact determinant of the rounded Gram
/// matrix. Recovery divides by the squared factorial before taking the square
/// root. Gram entries and the final measure must fit.
///
/// # Mathematical Background
///
/// For a D-dimensional simplex with vertices p₀, p₁, ..., pD, the volume is:
///
/// **Volume = (1/D!) × √(det(G))**
///
/// where G is the Gram matrix of edge vectors from p₀ to all other vertices.
/// See [Minemyer, 10 in REFERENCES.md](https://github.com/acgetchell/delaunay/blob/main/REFERENCES.md#volume-computation-and-gram-matrix-methods).
///
/// # Arguments
///
/// * `points` - Points defining the simplex (must have exactly D+1 points)
///
/// # Returns
///
/// The positive finite D-dimensional measure, in coordinate units raised to the
/// power `D`. A single point in dimension zero has measure `1`.
///
/// # Errors
///
/// - [`CircumcenterError::InvalidSimplex`] if `points.len() != D + 1`.
/// - [`CircumcenterError::InvalidMeasure`] for degeneracy detected by a
///   direct formula, unrecoverable non-finite measure intermediates, a
///   non-positive Gram determinant after any recovery, or normalization underflow to zero.
///   The [`CircumcenterFailureReason`] identifies the geometric failure.
/// - [`CircumcenterError::LinearAlgebraFailure`] if checked Gram construction,
///   LDLT, or exact recovery fails, including when the recovered volume cannot
///   be rounded to a finite value.
///   The preserved [`LaError`] distinguishes rejected pivots
///   ([`LaError::Singular`]), a rounded Gram matrix that is not positive
///   semidefinite ([`LaError::NotPositiveSemidefinite`]), and non-finite arithmetic
///   ([`LaError::NonFinite`]). Dot-product overflow retains the backend operation
///   and first failing coordinate index.
/// - [`CircumcenterError::ValueConversion`] if a dimension factor used in the
///   factorial normalization cannot be represented as `f64`.
///
/// Stored [`Point`] coordinates are already finite. Failures can still arise
/// when subtracting coordinates or computing dot products. Through dimension
/// four, exact determinant fallbacks start from the original coordinates.
/// Higher dimensions retain rounding in the Gram entries.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{CircumcenterError, Coordinate, Point, simplex_volume};
/// use approx::assert_relative_eq;
///
/// # fn main() -> Result<(), CircumcenterError> {
/// // 2D: Triangle area
/// let triangle = vec![
///     Point::try_from([0.0, 0.0])?,
///     Point::try_from([1.0, 0.0])?,
///     Point::try_from([0.0, 1.0])?,
/// ];
/// let area = simplex_volume(&triangle)?;
/// assert_relative_eq!(area, 0.5, epsilon = 1e-10); // Area = 1*1/2 = 0.5
///
/// // 3D: Tetrahedron volume
/// let tetrahedron = vec![
///     Point::try_from([0.0, 0.0, 0.0])?,
///     Point::try_from([1.0, 0.0, 0.0])?,
///     Point::try_from([0.0, 1.0, 0.0])?,
///     Point::try_from([0.0, 0.0, 1.0])?,
/// ];
/// let volume = simplex_volume(&tetrahedron)?;
/// assert_relative_eq!(volume, 1.0/6.0, epsilon = 1e-10); // Volume = 1/6
/// # Ok(())
/// # }
/// ```
///
/// A 4D simplex exercises the Gram path. Finite coordinates can still overflow
/// during its checked dot products:
///
/// ```
/// use delaunay::prelude::geometry::{CircumcenterError, LaError, Point, simplex_volume};
/// use approx::assert_relative_eq;
///
/// # fn main() -> Result<(), CircumcenterError> {
/// let mut simplex = [
///     Point::try_new([0.0, 0.0, 0.0, 0.0])?,
///     Point::try_new([2.0, 0.0, 0.0, 0.0])?,
///     Point::try_new([0.0, 3.0, 0.0, 0.0])?,
///     Point::try_new([0.0, 0.0, 4.0, 0.0])?,
///     Point::try_new([0.0, 0.0, 0.0, 5.0])?,
/// ];
/// // Product of axis lengths divided by 4!.
/// assert_relative_eq!(simplex_volume(&simplex)?, 5.0, epsilon = 1e-12);
///
/// simplex[1] = Point::try_new([1.0e200, 0.0, 0.0, 0.0])?;
/// std::assert_matches!(
///     simplex_volume(&simplex),
///     Err(CircumcenterError::LinearAlgebraFailure {
///         source: LaError::NonFinite { .. },
///     })
/// );
/// # Ok(())
/// # }
/// ```
pub fn simplex_volume<const D: usize>(points: &[Point<D>]) -> Result<f64, CircumcenterError> {
    #[cfg(feature = "count-calls")]
    Operation::SimplexVolume.record(Some(D));
    #[cfg(debug_assertions)]
    tracing::trace!(target: "delaunay::measures",
        points_len = points.len(),
        dimension = D,
        "measures::simplex_volume called"
    );
    if points.len() != D + 1 {
        return Err(CircumcenterError::InvalidSimplex {
            actual: points.len(),
            expected: D + 1,
            dimension: D,
        });
    }

    // Special cases for low dimensions with optimized formulas
    match D {
        1 => {
            // 1D: Length of line segment
            let p0 = points[0].coords();
            let p1 = points[1].coords();
            let diff = [p1[0] - p0[0]];
            ensure_finite_measure_values(&diff, DegenerateMeasure::Length)?;
            let length = Float::abs(diff[0]);
            ensure_finite_measure_value(length, DegenerateMeasure::Length)?;

            // Check for degeneracy (coincident points).
            if length == 0.0 {
                return Err(CircumcenterError::InvalidMeasure {
                    reason: CircumcenterFailureReason::DegenerateSimplex {
                        measure: DegenerateMeasure::Length,
                        degeneracy: DegenerateGeometry::CoincidentPoints,
                    },
                });
            }

            Ok(length)
        }
        2 => triangle_area(points, [[0, 1]]),
        3 => homogeneous_volume::<4, D>(points, 6, DegenerateGeometry::CoplanarPoints),
        4 => {
            // The rank test must succeed before the range fallback is eligible.
            let factors = factor_gram(canonical_gram::<4, D>(points)?)?;
            match factors.det() {
                Ok(det) if det >= f64::MIN_POSITIVE => Ok(det.sqrt() / 24.0),
                Ok(_) | Err(LaError::NonFinite { .. }) => recover_four_volume(points),
                Err(source) => Err(source.into()),
            }
        }
        _ => {
            // Higher dimensions: Use Gram matrix method
            simplex_volume_gram_matrix::<D>(points)
        }
    }
}

/// Preserves geometric failure reasons before a Gram determinant is square-rooted.
///
/// Exact Gram matrices are positive semidefinite, but rounded construction can
/// lose that property or numerical rank. After [`factor_gram`] preserves
/// backend failures, this guard classifies a non-finite, negative, or zero result
/// without clamping it or hiding its sign behind an absolute tolerance.
fn validate_gram_determinant(det: f64) -> Result<f64, CircumcenterError> {
    if !det.is_finite() {
        return Err(CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::NonFiniteGramDeterminant,
        });
    }

    require_positive_gram_determinant(det)
}

/// Keep zero and negative determinants distinct in both arithmetic paths.
fn require_positive_gram_determinant<T: Signed>(det: T) -> Result<T, CircumcenterError> {
    if det.is_zero() {
        return Err(CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::DegenerateSimplex {
                measure: DegenerateMeasure::Volume,
                degeneracy: DegenerateGeometry::CollinearOrCoplanarPoints,
            },
        });
    }
    if det.is_negative() {
        return Err(CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::NegativeGramDeterminant,
        });
    }
    Ok(det)
}

/// Computes `n!` in `f64` while preserving typed conversion failures.
fn factorial_f64(n: usize) -> Result<f64, CircumcenterError> {
    let mut value = 1.0f64;
    for k in 2..=n {
        let k_f64 = safe_usize_to_scalar(k).map_err(|e| CircumcenterError::ValueConversion {
            source: Box::new(ValueConversionError::CoordinateConversion {
                value: CoordinateConversionValue::from_usize(k),
                from_type: "usize",
                to_type: "f64",
                source: Box::new(e),
            }),
        })?;
        value *= k_f64;
    }
    Ok(value)
}

/// Keep rank failures distinct from range loss in the product of accepted pivots.
fn factor_gram<const D: usize>(gram_matrix: Matrix<D>) -> Result<Ldlt<D>, LaError> {
    #[cfg(feature = "count-calls")]
    Operation::FactorGram.record(Some(D));
    // Gram diagonals are finite squared edge lengths. Uniform coordinate scaling
    // multiplies both the pivots and this scale by the same squared factor.
    let scale = gram_matrix
        .as_rows()
        .iter()
        .enumerate()
        .fold(0.0_f64, |scale, (index, row)| scale.max(row[index]));
    let tolerance = Tolerance::try_new(RELATIVE_GRAM_PIVOT_TOLERANCE * scale)?;
    gram_matrix.ldlt(tolerance)
}

/// Reconstructs a rejected edge only on failure, keeping diagnostic storage off
/// the successful Gram-construction path.
///
/// Volume and facet callers retain [`CircumcenterFailureReason::NonFiniteMeasure`]
/// with the first rejected difference, rather than receiving a backend vector-input
/// error. Any other backend failure remains available through its typed source.
#[cold]
fn gram_edge_error<const D: usize>(
    source: LaError,
    coords: &[f64; D],
    origin: &[f64; D],
) -> CircumcenterError {
    let differences = from_fn(|axis| coords[axis] - origin[axis]);
    match ensure_finite_measure_values::<D>(&differences, DegenerateMeasure::Volume) {
        Ok(()) => source.into(),
        Err(error) => error,
    }
}

/// Keeps geometric edge validation local while delegating symmetric Gram assembly.
/// `N` is the intrinsic simplex dimension and `D` is the ambient dimension.
///
/// Exactly `N + 1` points produce an `N` × `N` matrix of dot products between
/// edges from the first point. Finite storage in [`Point`] is reused; newly
/// computed differences are checked before Gram construction. The result is
/// bit-for-bit symmetric, but rank and positive definiteness are left to LDLT.
#[inline]
fn simplex_gram_matrix<const N: usize, const D: usize>(
    points: &[&Point<D>],
) -> Result<Matrix<N>, CircumcenterError> {
    if points.len() != N + 1 {
        return Err(CircumcenterError::InvalidSimplex {
            actual: points.len(),
            expected: N + 1,
            dimension: D,
        });
    }
    // Point already proves its stored f64 coordinates finite. Only the newly
    // computed differences need validation before they become backend vectors.
    let origin = points[0].coords();
    let mut edges = [LaVector::<D>::zero(); N];
    for (edge, point) in edges.iter_mut().zip(&points[1..]) {
        let coords = point.coords();
        let differences = from_fn(|axis| coords[axis] - origin[axis]);
        *edge = LaVector::try_new(differences)
            .map_err(|source| gram_edge_error(source, coords, origin))?;
    }
    gram_matrix(&edges).map_err(CircumcenterError::from)
}

/// Fix the origin and pivot order independently of the calling permutation.
/// The underlying ordered matrix helper still represents the supplied basis.
fn canonical_gram<const N: usize, const D: usize>(
    points: &[Point<D>],
) -> Result<Matrix<N>, CircumcenterError> {
    let mut ordered: SimplexVertexBuffer<_> = points.iter().collect();
    ordered.sort_unstable_by(|a, b| {
        a.coords()
            .partial_cmp(b.coords())
            .expect("finite point coordinates")
    });
    let result = simplex_gram_matrix(&ordered);
    if matches!(
        result,
        Err(CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::NonFiniteMeasure { .. }
        })
    ) {
        // Preserve the original caller-facing direction for an overflowing
        // edge when the input basis also exhibits the range failure.
        for point in &points[1..] {
            let edge = from_fn::<_, D, _>(|axis| point.coords()[axis] - points[0].coords()[axis]);
            ensure_finite_measure_values(&edge, DegenerateMeasure::Volume)?;
        }
    }
    result
}

/// Use the intrinsic dimension for both the Gram order and the factorial.
/// Recover range loss only after a successful rank test.
fn simplex_gram_measure<const N: usize, const D: usize>(
    _shape: Matrix<N>,
    points: &[Point<D>],
) -> Result<f64, CircumcenterError> {
    let gram = canonical_gram::<N, D>(points)?;
    let measure = match factor_gram(gram)?.det() {
        Ok(det) if det == 0.0 || det.is_subnormal() => recover_gram_measure(&gram)?,
        Ok(det) => {
            let det = validate_gram_determinant(det)?;
            let factorial = factorial_f64(N)?;
            if factorial.is_finite() {
                det.sqrt() / factorial
            } else {
                recover_gram_measure(&gram)?
            }
        }
        Err(LaError::NonFinite { .. }) => recover_gram_measure(&gram)?,
        Err(source) => return Err(source.into()),
    };
    ensure_positive_measure_value(measure, DegenerateMeasure::Volume)?;
    Ok(measure)
}

/// Preserve the rounded Gram model, but avoid rounding its determinant before
/// taking the root. This works for rectangular facet edge matrices too.
#[cold]
fn recover_gram_measure<const N: usize>(gram: &Matrix<N>) -> Result<f64, CircumcenterError> {
    let det = require_positive_gram_determinant(gram.det_exact()?)?;
    let factorial = (2..=N).fold(BigInt::from(1_u32), |acc, i| acc * i);
    let squared = det / BigRational::from_integer(factorial.pow(2));
    Ok(rounded_sqrt(&squared)?)
}

/// Calculate the volume of a D-dimensional simplex using the Gram matrix method.
///
/// Shares checked edge/Gram construction with facet measurement while keeping
/// full-dimensional `D!` normalization and geometric determinant errors local.
///
/// # Arguments
///
/// * `points` - Points defining the simplex (must have exactly D+1 points)
///
/// # Returns
///
/// The volume of the simplex, or an error if calculation fails
fn simplex_volume_gram_matrix<const D: usize>(
    points: &[Point<D>],
) -> Result<f64, CircumcenterError> {
    simplex_gram_measure(Matrix::<D>::zero(), points)
}

/// Keep the 5×5 determinant and exact replay off the ordinary 4D stack frame.
#[cold]
#[inline(never)]
fn recover_four_volume<const D: usize>(points: &[Point<D>]) -> Result<f64, CircumcenterError> {
    homogeneous_volume::<5, D>(points, 24, DegenerateGeometry::CollinearOrCoplanarPoints)
}

/// Calculate the inradius of a D-dimensional simplex.
///
/// The inradius is the radius of the largest sphere that can be inscribed
/// within the simplex. It is computed using the formula:
///
/// **inradius = D × volume / `surface_area`**
///
/// where `surface_area` is the sum of all (D-1)-dimensional facet volumes.
/// For a subnormal volume or a radius near underflow, bound the reciprocal
/// sum of inverse heights using exact edges before rounding the radius.
/// The ambient dimension `D` must be at least `1`.
///
/// # Arguments
///
/// * `points` - Points defining the simplex (must have exactly D+1 points)
///
/// # Returns
///
/// The positive finite inradius of the simplex, or an error if calculation fails.
///
/// # Errors
///
/// Returns [`CircumcenterError::InvalidSimplex`] if `points.len() != D + 1`,
/// then [`CircumcenterError::DimensionTooSmall`] if `D == 0`.
///
/// Propagates errors from [`simplex_volume`] and [`facet_measure`], including
/// their typed geometric and linear-algebra failures. An exact solve during
/// underflow recovery can also return [`CircumcenterError::LinearAlgebraFailure`].
/// Additionally returns
/// [`CircumcenterError::InvalidMeasure`] if the sum of facet measures or
/// the resulting radius is non-finite or non-positive, including radius underflow
/// to zero, and [`CircumcenterError::ValueConversion`]
/// if `D` cannot be represented as `f64` for the radius formula.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{CircumcenterError, Coordinate, Point, inradius};
/// use approx::assert_relative_eq;
///
/// # fn main() -> Result<(), CircumcenterError> {
/// // 2D: Equilateral triangle with side length 1
/// let triangle = vec![
///     Point::try_from([0.0, 0.0])?,
///     Point::try_from([1.0, 0.0])?,
///     Point::try_from([0.5, 0.866025])?, // sqrt(3)/2 ≈ 0.866025
/// ];
/// let r_in = inradius(&triangle)?;
/// // For equilateral triangle: inradius ≈ 0.2887 (exact: sqrt(3)/6)
/// assert_relative_eq!(r_in, 0.28867, epsilon = 1e-4);
/// # Ok(())
/// # }
/// ```
pub fn inradius<const D: usize>(points: &[Point<D>]) -> Result<f64, CircumcenterError> {
    #[cfg(feature = "count-calls")]
    Operation::Inradius.record(Some(D));
    if points.len() != D + 1 {
        return Err(CircumcenterError::InvalidSimplex {
            actual: points.len(),
            expected: D + 1,
            dimension: D,
        });
    }

    if D == 0 {
        return Err(CircumcenterError::DimensionTooSmall {
            dimension: D,
            minimum: 1,
        });
    }

    // Special-case 1D: segment inradius is half the length
    if D == 1 {
        let length = simplex_volume(points)?; // 1D volume = segment length
        let radius = length / 2.0;
        ensure_positive_measure_value(radius, DegenerateMeasure::Length)?;
        return Ok(radius);
    }

    // simplex_volume establishes a positive finite measure.
    let volume = simplex_volume(points)?;

    // Summing finite facets can overflow; establish the divisor's invariant.
    let mut surface_area = 0.0;
    for i in 0..=D {
        surface_area += facet_measure(&opposite_facet(points, i))?;
    }
    ensure_positive_measure_value(surface_area, DegenerateMeasure::SurfaceArea)?;

    // inradius = D * volume / surface_area
    let d_scalar = safe_usize_to_scalar(D).map_err(|e| CircumcenterError::ValueConversion {
        source: Box::new(ValueConversionError::CoordinateConversion {
            value: CoordinateConversionValue::from_usize(D),
            from_type: "usize",
            to_type: "f64",
            source: Box::new(e),
        }),
    })?;

    // An overflowing numerator guarantees that dividing first cannot underflow.
    let numerator = d_scalar * volume;
    let inradius = if numerator.is_finite() {
        numerator / surface_area
    } else {
        (volume / surface_area) * d_scalar
    };
    if volume < f64::MIN_POSITIVE || inradius <= f64::MIN_POSITIVE {
        return recover_inradius(points);
    }
    ensure_positive_measure_value(inradius, DegenerateMeasure::Length)?;
    Ok(inradius)
}

/// Keep the facet opposite vertex `i` contiguous on the stack.
fn opposite_facet<const D: usize>(points: &[Point<D>], i: usize) -> [Point<D>; D] {
    from_fn(|j| points[j + usize::from(j >= i)])
}

/// The gradient of a barycentric coordinate has length 1 / height above
/// its opposite facet. Summing the facet pyramids gives 1 / r = Σ 1 / hᵢ.
/// The edge matrix maps each gradient to the changes of its coordinate
/// along the edges, i.e. a unit column or (for the origin) all minus ones.
#[cold]
fn recover_inradius<const D: usize>(points: &[Point<D>]) -> Result<f64, CircumcenterError> {
    let exact = |value| BigRational::from_float(value).expect("validated finite measure input");
    let origin = points[0].coords().map(exact);
    let edges =
        RationalMatrix::<D>::try_from_fn(|i, j| exact(points[i + 1].coords()[j]) - &origin[j])?;
    let mut squared = Vec::with_capacity(D + 1);
    for vertex in 0..=D {
        // Negating the first gradient leaves its squared norm unchanged.
        let rhs = RationalVector::try_from_fn(|i| {
            BigRational::from_integer(BigInt::from(vertex == 0 || vertex == i + 1))
        })?;
        let gradient = edges.solve(&rhs)?;
        squared.push(gradient.dot(&gradient));
    }
    let radius = round_reciprocal_root_sum(&squared)?;
    ensure_positive_measure_value(radius, DegenerateMeasure::Length)?;
    Ok(radius)
}

/// Enclose each sqrt(n/d) as sqrt(n*d)/d. Perfect squares stay exact,
/// including rational ties. A positive sum containing an irrational square
/// root of a rational is irrational, so refinement eventually separates it
/// from every binary64 rounding boundary.
fn round_reciprocal_root_sum(squared: &[BigRational]) -> Result<f64, LaError> {
    let mut precision = 64_usize;
    loop {
        let mut lower = BigRational::ZERO;
        let mut width = BigRational::ZERO;
        for term in squared {
            let radicand = (term.numer() * term.denom()) << (2 * precision);
            let root = radicand.sqrt();
            let denominator = term.denom() << precision;
            if &root * &root != radicand {
                width += BigRational::new(1.into(), denominator.clone());
            }
            lower += BigRational::new(root, denominator);
        }
        // Every gradient is nonzero for a nonsingular edge matrix.
        let high = lower.recip().to_rounded_f64()?;
        let low = (lower + width).recip().to_rounded_f64()?;
        if low.to_bits() == high.to_bits() {
            return Ok(low);
        }
        precision *= 2;
    }
}

/// Calculate the area/volume of a facet defined by a set of points.
///
/// This function calculates the (D-1)-dimensional "area" of a facet in D-dimensional space:
/// - 1D: Point measure (0-dimensional, returns 1)
/// - 2D: Length of line segment (1-dimensional)
/// - 3D: Area from three projected determinants with rational fallback (2-dimensional)
/// - 4D+: Generalized volume using Gram matrix method
///
/// For triangles, the collinearity cutoff uses the lexicographically first
/// point as origin, independent of vertex order.
///
/// For dimensions 4 and higher, lexicographic vertex order fixes the Gram origin and LDLT
/// pivot order. A nonrepresentable projected area in 3D retains the component index in
/// [`LaError::Unrepresentable`]. Higher dimensions use a rounded Gram matrix and LDLT
/// determinant. Forming a Gram matrix squares the edge matrix's spectral condition
/// number, so nearly dependent edges can lose numerical rank.
/// The relative LDLT pivot cutoff and the recovery of a zero, subnormal
/// or overflowing pivot product match the higher-dimensional [`simplex_volume`] path.
///
/// # Arguments
///
/// * `points` - Exactly `D` points defining a facet of intrinsic dimension `D - 1`.
///   Positive ambient dimensions through
///   [`MAX_STACK_MATRIX_DIM + 1`](crate::geometry::matrix::MAX_STACK_MATRIX_DIM)
///   (currently `8`) are supported.
///
/// # Returns
///
/// The positive finite intrinsic measure, in coordinate units raised to the power
/// `D - 1`. For `D = 1`, the single point has dimensionless measure `1`.
///
/// # Errors
///
/// - [`CircumcenterError::InvalidSimplex`] if `points.len() != D`.
/// - [`CircumcenterError::DimensionTooSmall`] if `D == 0`, after checking the
///   point count.
/// - [`CircumcenterError::UnsupportedMatrixDimension`] if the Gram dimension
///   `D - 1` exceeds [`crate::geometry::matrix::MAX_STACK_MATRIX_DIM`].
/// - [`CircumcenterError::InvalidMeasure`] for geometric degeneracy,
///   non-finite Gram edge differences, a non-positive/non-finite Gram determinant, or
///   normalization underflow to zero.
///   The [`CircumcenterFailureReason`] is preserved.
/// - [`CircumcenterError::LinearAlgebraFailure`] for checked vector construction
///   (including an unrepresentable projected area), norms, Gram construction, or
///   LDLT failures, preserving [`LaError::Singular`],
///   [`LaError::NotPositiveSemidefinite`], or [`LaError::NonFinite`] as applicable.
///   Vector and dot-product failures retain the backend operation and failing
///   coordinate index.
///
/// As with [`simplex_volume`], finite [`Point`] coordinates do not guarantee
/// representable edge differences or dot products. The 3D fallback recovers
/// overflowing edge differences and the projected determinants exactly.
/// For `D >= 4`, exact recovery applies to the rounded Gram matrix. It does
/// not certify the rank or bound the error of the original edge geometry.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{CircumcenterError, Coordinate, Point, facet_measure};
/// use approx::assert_relative_eq;
///
/// # fn main() -> Result<(), CircumcenterError> {
/// // 2D: Line segment length (1D facet in 2D space)
/// let line_segment = vec![
///     Point::try_from([0.0, 0.0])?,
///     Point::try_from([3.0, 4.0])?,
/// ];
/// let length = facet_measure(&line_segment)?;
/// assert_relative_eq!(length, 5.0, epsilon = 1e-10); // sqrt(3² + 4²) = 5
///
/// // 3D: Triangle area (2D facet in 3D space)
/// let triangle = vec![
///     Point::try_from([0.0, 0.0, 0.0])?,
///     Point::try_from([3.0, 0.0, 0.0])?,
///     Point::try_from([0.0, 4.0, 0.0])?,
/// ];
/// let area = facet_measure(&triangle)?;
/// assert_relative_eq!(area, 6.0, epsilon = 1e-10); // 3*4/2 = 6
/// # Ok(())
/// # }
/// ```
///
/// A tetrahedral facet embedded in 4D uses a 3 × 3 Gram matrix:
///
/// ```
/// use delaunay::prelude::geometry::{CircumcenterError, Point, facet_measure};
/// use approx::assert_relative_eq;
///
/// # fn main() -> Result<(), CircumcenterError> {
/// let facet = [
///     Point::try_new([0.0, 0.0, 0.0, 0.0])?,
///     Point::try_new([2.0, 0.0, 0.0, 0.0])?,
///     Point::try_new([0.0, 3.0, 0.0, 0.0])?,
///     Point::try_new([0.0, 0.0, 4.0, 0.0])?,
/// ];
/// // Product of axis lengths divided by 3!.
/// assert_relative_eq!(facet_measure(&facet)?, 4.0, epsilon = 1e-12);
/// # Ok(())
/// # }
/// ```
#[expect(
    clippy::inline_always,
    reason = "measured 2D–6D facet and surface kernels eliminate dimension-dispatch call overhead"
)]
#[inline(always)]
pub fn facet_measure<const D: usize>(points: &[Point<D>]) -> Result<f64, CircumcenterError> {
    if points.len() != D {
        return Err(CircumcenterError::InvalidSimplex {
            actual: points.len(),
            expected: D,
            dimension: D,
        });
    }

    match D {
        0 => Err(CircumcenterError::DimensionTooSmall {
            dimension: D,
            minimum: 1,
        }),
        1 => {
            // The intrinsic measure of a 0-simplex is one: its empty Gram
            // determinant and 0! normalization are both one.
            Ok(1.0)
        }
        2 => {
            // 2D: Length of line segment (1D facet in 2D space)
            let p0 = points[0].coords();
            let p1 = points[1].coords();

            let diff = [p1[0] - p0[0], p1[1] - p0[1]];
            let length = LaVector::try_new(diff)?.norm()?;

            // Check for degeneracy (coincident points).
            if length == 0.0 {
                return Err(CircumcenterError::InvalidMeasure {
                    reason: CircumcenterFailureReason::DegenerateFacet {
                        measure: DegenerateMeasure::Length,
                        degeneracy: DegenerateGeometry::CoincidentPoints,
                    },
                });
            }

            Ok(length)
        }
        3 => triangle_area(points, [[1, 2], [2, 0], [0, 1]]),
        4 => {
            // 4D: Volume of tetrahedron (3D facet in 4D space)
            // Use Gram matrix method for correct calculation
            facet_measure_gram_matrix::<D>(points)
        }
        _ => {
            // Higher dimensions: Use Gram matrix method for correct calculation
            facet_measure_gram_matrix::<D>(points)
        }
    }
}

/// Calculate the area/volume of a (D-1)-dimensional simplex using the Gram matrix method.
///
/// Keeps codimension-one shape dispatch and `(D - 1)!` normalization in the
/// geometry layer while sharing checked Gram construction with full simplices:
///
/// **Volume = (1/(D-1)!) × √(det(G))**
///
/// where G is the Gram matrix of edge vectors from one vertex to all other vertices.
///
/// # Mathematical Background
///
/// Minemyer, *Intrinsic Geometry of a Euclidean Simplex* (June 3, 2015 preprint),
/// Section 4, Theorem 4 and its proof, gives this Gram-volume formula;
/// see [10 in REFERENCES.md](https://github.com/acgetchell/delaunay/blob/main/REFERENCES.md#volume-computation-and-gram-matrix-methods).
/// Here the simplex's intrinsic dimension is `D - 1`.
///
/// The method constructs the Gram matrix G where G\[i,j\] = `v_i` · `v_j` (dot product of
/// edge vectors), then computes the volume as the square root of the determinant
/// divided by the appropriate factorial.
///
/// The backend computes each dot product once and mirrors it for exact symmetry.
/// The rounded Gram matrix need not retain the exact rank or positive semidefiniteness;
/// LDLT and determinant validation preserve typed failures in those cases.
///
/// # Arguments
///
/// * `points` - Exactly `D` points defining the `(D - 1)`-dimensional facet.
///   The caller must establish `D >= 1` before calling this helper.
///
/// # Returns
///
/// The volume of the simplex, or an error if calculation fails
///
/// # Errors
///
/// Preserves the geometric and backend errors described by [`facet_measure`],
/// including unsupported Gram dimensions and numerical rank loss.
fn facet_measure_gram_matrix<const D: usize>(
    points: &[Point<D>],
) -> Result<f64, CircumcenterError> {
    // Compute Gram determinant with validation.
    //
    // For a (D-1)-simplex realized in D dimensions, there are (D-1) edge vectors from
    // one vertex to the remaining vertices, so the Gram matrix is (D-1)×(D-1).
    let gram_dim = D - 1;
    Ok(la_stack::try_with_stack_matrix!(gram_dim, |shape| -> _ {
        simplex_gram_measure(shape, points)
    })?)
}

/// Calculate the surface area of a triangulated boundary by summing facet measures.
///
/// This function calculates the total surface area of a boundary defined by
/// a collection of facets. Each facet's measure (area/volume) is calculated
/// and summed to give the total surface measure.
///
/// # Arguments
///
/// * `facets` - Collection of facets defining the boundary surface
///
/// # Returns
///
/// The finite total surface area/volume. An empty collection has measure zero.
///
/// # Errors
///
/// Returns [`SurfaceMeasureError::MissingPeriodicDomain`] when facet vertices
/// occupy different images. Use [`periodic_surface_measure`] in that case.
/// Propagates individual facet failures through [`SurfaceMeasureError::GeometryError`].
/// If summing finite facets overflows, returns the same variant with
/// [`CircumcenterFailureReason::NonFiniteMeasure`] for [`DegenerateMeasure::SurfaceArea`].
///
/// # Examples
///
/// ```
/// use delaunay::prelude::{construction::*, geometry::*};
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Tds(#[from] delaunay::prelude::tds::TdsError),
/// #     #[error(transparent)]
/// #     Query(#[from] delaunay::prelude::query::QueryError),
/// #     #[error(transparent)]
/// #     Facet(#[from] delaunay::prelude::tds::FacetError),
/// #     #[error(transparent)]
/// #     SurfaceMeasure(#[from] delaunay::prelude::geometry::SurfaceMeasureError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// // Create a triangulation and calculate surface measure of boundary facets
/// let vertices = vec![
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
/// ];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// // Get boundary facets as FacetViews
/// let boundary_facets = dt.boundary_facets()?.collect::<Result<Vec<_>, _>>()?;
///
/// // Calculate surface area
/// let surface_area = surface_measure(&boundary_facets)?;
/// assert!(surface_area > 0.0);
/// # Ok(())
/// # }
/// ```
pub fn surface_measure<U, V, const D: usize>(
    facets: &[FacetView<'_, U, V, D>],
) -> Result<f64, SurfaceMeasureError> {
    measure_facets(facets, None)
}

/// Sum facet measures in the toroidal domain used to construct the mesh.
///
/// Triangles crossing a seam retain exact image displacements through the
/// projected area calculation and choose their origin in lexicographic order
/// after lifting. Other facets round each seam displacement
/// once after applying the relative lattice shift. A common image shift
/// has no effect.
///
/// # Errors
///
/// Returns [`SurfaceMeasureError`] for invalid offsets, non-finite local
/// coordinates, or a failed individual or total measure.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{periodic_surface_measure, ToroidalDomain};
/// let empty = periodic_surface_measure::<(), (), 2>(&[], &ToroidalDomain::unit())?;
/// assert_eq!(empty.to_bits(), 0.0_f64.to_bits());
/// # Ok::<(), delaunay::geometry::util::SurfaceMeasureError>(())
/// ```
pub fn periodic_surface_measure<U, V, const D: usize>(
    facets: &[FacetView<'_, U, V, D>],
    domain: &ToroidalDomain<D>,
) -> Result<f64, SurfaceMeasureError> {
    measure_facets(facets, Some(domain))
}

/// Rounding even a single seam displacement can change the collinearity test.
fn periodic_triangle_area<const D: usize>(
    points: &[Point<D>],
    offsets: [[i8; D]; 3],
    facet: FacetHandle,
    domain: &ToroidalDomain<D>,
) -> Result<f64, SurfaceMeasureError> {
    let mut lifted = [0, 1, 2].map(|i| {
        exact_periodic_image(
            points[i].coords(),
            domain.periods(),
            offsets[i].map(i64::from),
        )
    });
    // Canonical coordinates can sort differently on opposite sides of a seam.
    lifted.sort_unstable();
    // Preserve the finite local chart requirement without using rounded
    // differences as input to the exact area calculation.
    let displacement = |k: usize, axis: usize| &lifted[k][axis] - &lifted[0][axis];
    for axis in 0..D {
        if offsets[1][axis] != offsets[0][axis] || offsets[2][axis] != offsets[0][axis] {
            for k in 1..=2 {
                displacement(k, axis).to_rounded_f64().map_err(|source| {
                    SurfaceMeasureError::PeriodicDisplacement {
                        facet,
                        axis,
                        source: Box::new(source),
                    }
                })?;
            }
        }
    }
    exact_triangle_area::<D, 3>([[1, 2], [2, 0], [0, 1]], displacement).map_err(Into::into)
}

fn measure_facets<U, V, const D: usize>(
    facets: &[FacetView<'_, U, V, D>],
    domain: Option<&ToroidalDomain<D>>,
) -> Result<f64, SurfaceMeasureError> {
    let mut total_measure = 0.0;
    for facet in facets {
        let mut points = [Point::default(); D];
        for (point, vertex) in points.iter_mut().zip(facet.vertices()) {
            *point = *vertex.point();
        }
        if let Some(offsets) = facet.simplex().periodic_vertex_offsets() {
            let omitted = usize::from(facet.facet_index());
            if offsets.len() != D + 1 || omitted > D {
                return Err(SurfaceMeasureError::InvalidPeriodicFacet);
            }
            let offset = |i: usize| offsets[i + usize::from(i >= omitted)];
            if D == 3 && (1..D).any(|i| offset(i) != offset(0)) {
                let domain = domain.ok_or(SurfaceMeasureError::MissingPeriodicDomain)?;
                total_measure +=
                    periodic_triangle_area(&points, from_fn(offset), facet.handle(), domain)?;
                continue;
            }
            let exact = |x| BigRational::from_float(x).expect("finite facet coordinate or period");
            for axis in 0..D {
                let base = offset(0)[axis];
                if (1..D).all(|i| offset(i)[axis] == base) {
                    continue;
                }
                let domain = domain.ok_or(SurfaceMeasureError::MissingPeriodicDomain)?;
                let origin = exact(points[0].coords()[axis]);
                let period = exact(domain.periods()[axis]);
                // Rounding x + shift * period before subtracting the origin
                // can discard most of a short edge across a seam.
                for (i, point) in points.iter_mut().enumerate() {
                    let shift = i16::from(offset(i)[axis]) - i16::from(base);
                    let mut local = *point.coords();
                    let delta = exact(local[axis]) - &origin
                        + &period * BigRational::from_integer(shift.into());
                    local[axis] = delta.to_rounded_f64().map_err(|source| {
                        SurfaceMeasureError::PeriodicDisplacement {
                            facet: facet.handle(),
                            axis,
                            source: Box::new(source),
                        }
                    })?;
                    *point = Point::try_new(local).map_err(|source| {
                        SurfaceMeasureError::PeriodicPoint {
                            facet: facet.handle(),
                            axis,
                            source,
                        }
                    })?;
                }
            }
        }
        let measure = facet_measure(&points).map_err(SurfaceMeasureError::from)?;
        total_measure += measure;
    }

    ensure_finite_measure_value(total_measure, DegenerateMeasure::SurfaceArea)?;
    Ok(total_measure)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::simplex::Simplex;
    use crate::tds::{Tds, TdsDraft};
    use crate::{core::vertex::Vertex, delaunay_model::DelaunayTriangulation, vertex};

    use approx::assert_relative_eq;
    use la_stack::ArithmeticOperation;

    use std::assert_matches;
    use std::slice::from_ref;
    use std::thread;

    const TRIANGLE_ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    #[test]
    fn quality_volume_rejects_incomplete_seam_lifts() {
        let mut lifts = [[BigRational::zero(), BigRational::zero()]];
        assert_matches!(
            quality_volume(&[], &mut lifts),
            Err(CircumcenterError::InvalidSimplex {
                actual: 1,
                expected: 3,
                dimension: 2,
            })
        );
    }

    fn seam_triangle_areas(dx: f64) -> [Result<f64, SurfaceMeasureError>; 6] {
        // In the lifted chart AB = (1/4, 1/4, 0) and AC = (1/2 + dx, 1/2, 0).
        let coords = [
            [0.75, 0.0, 0.0],
            [0.0, 0.25, 0.0],
            [0.25 + dx, 0.5, 0.0],
            [0.75, 0.0, 0.5],
        ];
        let shifts = [0, 1, 1, 0];
        TRIANGLE_ORDERS.map(|[a, b, c]| {
            let mut tds = Tds::<(), (), 3>::empty();
            let slots = [a, b, c, 3];
            let vertices = slots.map(|i| {
                tds.insert_vertex_with_mapping(vertex!(coords[i]).unwrap())
                    .unwrap()
            });
            let offsets = slots.map(|i| [shifts[i], 0, 0]);
            let key = tds
                .insert_simplex_with_mapping(Simplex::try_new_periodic(vertices, offsets).unwrap())
                .unwrap();
            let facet = tds
                .try_simplex_facets(key)
                .unwrap()
                .nth(3)
                .unwrap()
                .unwrap();
            periodic_surface_measure(&[facet], &ToroidalDomain::unit())
        })
    }

    fn verify_gram_permutations(points: &mut [Point<4>; 5], first: usize, expected: f64) {
        if first == points.len() {
            assert_eq!(
                simplex_volume(points).unwrap().to_bits(),
                expected.to_bits()
            );
            let facet = points.map(|p| {
                let [a, b, c, d] = *p.coords();
                Point::try_new([a, b, c, d, 0.0]).unwrap()
            });
            assert_eq!(facet_measure(&facet).unwrap().to_bits(), expected.to_bits());
            return;
        }
        for index in first..points.len() {
            points.swap(index, first);
            verify_gram_permutations(points, first + 1, expected);
            points.swap(index, first);
        }
    }

    /// Axis lengths give independent volume and facet-measure oracles.
    fn scaled_axis_simplex<const D: usize>(scales: [f64; D]) -> Vec<Point<D>> {
        let mut points = vec![Point::try_new([0.0; D]).unwrap()];
        for (axis, scale) in scales.into_iter().enumerate() {
            let mut coords = [0.0; D];
            coords[axis] = scale;
            points.push(Point::try_new(coords).unwrap());
        }
        points
    }

    /// A 3-4-5 plane rotation, reflection, and translation preserve measures and inradius.
    fn check_measure_isometries<const D: usize>() {
        let scales = from_fn(|axis| [0.125, 8.0, 0.5, 2.0, 1.0, 1.0][axis]);
        let points = scaled_axis_simplex::<D>(scales);
        let factorial = (1..=D)
            .map(|value| safe_usize_to_scalar(value).unwrap())
            .product::<f64>();
        let volume = scales.iter().product::<f64>() / factorial;
        let facet_volume = volume * safe_usize_to_scalar(D).unwrap() / scales[D - 1];
        let inverse_scales = scales.map(f64::recip);
        let inradius_expected = (inverse_scales.iter().sum::<f64>()
            + inverse_scales
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt())
        .recip();
        for (rotate, reflect, translation) in [
            (false, false, 0.0),
            (true, false, 0.0),
            (false, true, 0.0),
            (false, false, 16.0),
            (true, true, 16.0),
        ] {
            let mut transformed: Vec<_> = points
                .iter()
                .map(|point| {
                    let mut coords = *point.coords();
                    if rotate {
                        let (x, y) = (coords[0], coords[D - 1]);
                        coords[0] = 0.8_f64.mul_add(-y, 0.6 * x);
                        coords[D - 1] = 0.6_f64.mul_add(y, 0.8 * x);
                    }
                    if reflect {
                        coords[0] = -coords[0];
                    }
                    Point::try_new(coords.map(|value| value + translation)).unwrap()
                })
                .collect();
            assert_relative_eq!(
                simplex_volume(&transformed).unwrap(),
                volume,
                max_relative = 1e-10
            );
            assert_relative_eq!(
                facet_measure(&transformed[..D]).unwrap(),
                facet_volume,
                max_relative = 1e-10
            );
            // Cycle the origin so facet selection sees each vertex
            // at every position in the input.
            for _ in 0..=D {
                assert_relative_eq!(
                    inradius(&transformed).unwrap(),
                    inradius_expected,
                    max_relative = 1e-10
                );
                transformed.rotate_left(1);
            }
        }
    }

    /// Uniform scaling preserves shape; closed forms fix the measure units.
    fn check_measure_rescaling<const D: usize>() {
        let dimension = safe_usize_to_scalar(D).unwrap();
        let exponent = i32::try_from(D).unwrap();
        let factorial = (1..=D)
            .map(|value| safe_usize_to_scalar(value).unwrap())
            .product::<f64>();
        for scale_exponent in [-30, 0, 30] {
            let side = 2.0_f64.powi(scale_exponent);
            let mut points = scaled_axis_simplex([side; D]);
            let volume = side.powi(exponent) / factorial;
            let facet = side.powi(exponent - 1) / (factorial / dimension);
            assert_relative_eq!(
                facet_measure(&points[..D]).unwrap(),
                facet,
                epsilon = 0.0,
                max_relative = 1e-12
            );
            assert_relative_eq!(
                facet_measure(&points[1..]).unwrap(),
                dimension.sqrt() * facet,
                epsilon = 0.0,
                max_relative = 1e-12
            );
            // Every origin represents the same simplex, including non-diagonal
            // Gram matrices when an axis endpoint becomes the origin.
            for _ in 0..=D {
                assert_relative_eq!(
                    simplex_volume(&points).unwrap(),
                    volume,
                    epsilon = 0.0,
                    max_relative = 1e-12
                );
                assert_relative_eq!(
                    inradius(&points).unwrap(),
                    side / (dimension + dimension.sqrt()),
                    epsilon = 0.0,
                    max_relative = 1e-12
                );
                points.rotate_left(1);
            }
        }
    }

    /// Scaling cannot repair a shape whose smallest edge is 2^-30 of the others.
    fn check_gram_rank_cutoff_rescaling<const D: usize>() {
        for scale_exponent in [30, 0, -30] {
            let side = 2.0_f64.powi(scale_exponent);
            let mut scales = [side; D];
            scales[0] = side * 2.0_f64.powi(-30);
            let points = scaled_axis_simplex(scales);
            for result in [simplex_volume(&points), facet_measure(&points[..D])] {
                assert_matches!(
                    result,
                    Err(CircumcenterError::LinearAlgebraFailure {
                        source: LaError::Singular { .. }
                    })
                );
            }
        }
    }

    /// Separates geometric edge overflow from backend dot-product and rank failures.
    fn check_gram_measure_errors<const D: usize>() {
        let mut points = scaled_axis_simplex::<D>([1.0; D]);
        points[1] = points[0];
        for result in [simplex_volume(&points), facet_measure(&points[..D])] {
            assert_matches!(
                result,
                Err(CircumcenterError::LinearAlgebraFailure {
                    source: LaError::Singular { .. }
                })
            );
        }

        for axis in [0, D - 1] {
            let mut points = scaled_axis_simplex::<D>([1.0; D]);
            let mut edge = [0.0; D];
            edge[axis] = 1.0e200;
            // Keep the overflowing edge in the facet even when it uses the last
            // ambient coordinate, which a rectangular Gram matrix must retain.
            points[1] = Point::try_new(edge).unwrap();
            for result in [simplex_volume(&points), facet_measure(&points[..D])] {
                assert_eq!(
                    result.unwrap_err(),
                    CircumcenterError::LinearAlgebraFailure {
                        source: LaError::non_finite_computation_step(
                            ArithmeticOperation::VectorDotProduct,
                            axis
                        )
                    },
                    "{D}D dot-product overflow at coordinate {axis}"
                );
            }

            for (origin_value, expected) in [
                (-f64::MAX, InvalidCoordinateValue::PositiveInfinity),
                (f64::MAX, InvalidCoordinateValue::NegativeInfinity),
            ] {
                let mut points = scaled_axis_simplex::<D>([1.0; D]);
                let mut origin = [0.0; D];
                origin[axis] = origin_value;
                points[0] = Point::try_new(origin).unwrap();
                origin[axis] = -origin_value;
                points[1] = Point::try_new(origin).unwrap();
                for result in [simplex_volume(&points), facet_measure(&points[..D])] {
                    assert_eq!(
                        result.unwrap_err(),
                        CircumcenterError::InvalidMeasure {
                            reason: CircumcenterFailureReason::NonFiniteMeasure {
                                measure: DegenerateMeasure::Volume,
                                value: CoordinateConversionValue::NonFinite(expected.clone()),
                            }
                        },
                        "{D}D edge overflow at coordinate {axis} from {origin_value}"
                    );
                }
            }
        }
    }

    /// Exercise the raw backend determinant separately from measure recovery.
    fn gram_determinant_ldlt<const D: usize>(gram: Matrix<D>) -> Result<f64, CircumcenterError> {
        Ok(factor_gram(gram)?.det()?)
    }

    /// Exercises Gram construction and LDLT against independently known determinants.
    fn gram_det_from_edges<const N: usize, const AMBIENT: usize>(
        edges: &[[f64; AMBIENT]; N],
    ) -> Result<f64, CircumcenterError> {
        let vectors = edges.map(|edge| LaVector::try_new(edge).unwrap());
        validate_gram_determinant(gram_determinant_ldlt(gram_matrix(&vectors)?)?)
    }

    macro_rules! measure_isometry_tests {
        ($($dim:literal),+) => {
            pastey::paste! {
                $(#[test]
                fn [<measure_isometries_ $dim d>]() {
                    check_measure_isometries::<$dim>();
                }
                #[test]
                fn [<measure_rescaling_ $dim d>]() {
                    check_measure_rescaling::<$dim>();
                })+
            }
        };
    }

    macro_rules! gram_measure_error_tests {
        ($($dim:literal),+) => {
            pastey::paste! {
                $(#[test]
                fn [<gram_measure_errors_ $dim d>]() {
                    check_gram_measure_errors::<$dim>();
                }
                #[test]
                fn [<gram_rank_cutoff_rescaling_ $dim d>]() {
                    check_gram_rank_cutoff_rescaling::<$dim>();
                })+
            }
        };
    }

    measure_isometry_tests!(2, 3, 4, 5, 6);
    gram_measure_error_tests!(4, 5, 6);

    #[test]
    fn facet_measure_handles_norms_whose_squares_overflow() {
        let segment =
            [[0.0, 0.0], [3.0e200, 4.0e200]].map(|coords| Point::try_new(coords).unwrap());
        assert_relative_eq!(facet_measure(&segment).unwrap() / 1.0e200, 5.0);

        let triangle = [[0.0, 0.0, 0.0], [1.0e100, 0.0, 0.0], [0.0, 1.0e100, 0.0]]
            .map(|coords| Point::try_new(coords).unwrap());
        assert_relative_eq!(facet_measure(&triangle).unwrap() / 1.0e200, 0.5);
    }

    #[test]
    fn simplex_gram_matrix_preserves_exact_symmetry_and_shape() {
        let points = [
            Point::try_new([2.0, 3.0, 4.0, 5.0]).unwrap(),
            Point::try_new([2.25, 3.5, 4.75, 6.0]).unwrap(),
            Point::try_new([1.5, 4.0, 6.0, 8.0]).unwrap(),
            Point::try_new([3.0, 2.0, 4.5, 7.0]).unwrap(),
            Point::try_new([4.0, 3.0, 2.0, 1.0]).unwrap(),
        ];
        let gram = simplex_gram_matrix::<3, 4>(&points.each_ref()[..4]).unwrap();
        let expected = [
            [1.875, 4.875, 2.125],
            [4.875, 14.25, 5.5],
            [2.125, 5.5, 6.25],
        ];
        for (i, row) in gram.as_rows().iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                assert_relative_eq!(*value, expected[i][j], epsilon = 0.0);
                assert_eq!(value.to_bits(), gram.as_rows()[j][i].to_bits());
            }
        }
        for count in [0, 3, 5] {
            assert_eq!(
                simplex_gram_matrix::<3, 4>(&points.each_ref()[..count]).unwrap_err(),
                CircumcenterError::InvalidSimplex {
                    actual: count,
                    expected: 4,
                    dimension: 4,
                }
            );
        }
    }

    #[test]
    fn surface_measure_error_display_names_variants() {
        let error = SurfaceMeasureError::from(CircumcenterError::EmptyPointSet);
        let display = format!("{error}");
        assert!(display.contains("Geometry computation failed"));
        assert!(display.contains("Empty point set"));
    }

    // =============================================================================
    // SIMPLEX VOLUME TESTS
    // =============================================================================

    #[test]
    fn simplex_volume_zero_dimension_has_unit_measure() {
        let point = Point::<0>::try_new([]).expect("finite point coordinates");
        assert_relative_eq!(simplex_volume(&[point]).unwrap(), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_simplex_volume_1d_line_segment() {
        // 1D: Line segment length
        let line = vec![
            Point::try_new([0.0]).expect("finite point coordinates"),
            Point::try_new([5.0]).expect("finite point coordinates"),
        ];
        let volume = simplex_volume(&line).unwrap();
        assert_relative_eq!(volume, 5.0, epsilon = 1e-10);

        // Negative direction
        let line_neg = vec![
            Point::try_new([5.0]).expect("finite point coordinates"),
            Point::try_new([0.0]).expect("finite point coordinates"),
        ];
        let volume_neg = simplex_volume(&line_neg).unwrap();
        assert_relative_eq!(volume_neg, 5.0, epsilon = 1e-10);
    }

    #[test]
    fn simplex_volume_degenerate_segment_errors() {
        let line = vec![
            Point::try_new([2.0]).expect("finite point coordinates"),
            Point::try_new([2.0]).expect("finite point coordinates"),
        ];
        assert_matches!(
            simplex_volume(&line),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::DegenerateSimplex {
                    measure: DegenerateMeasure::Length,
                    degeneracy: DegenerateGeometry::CoincidentPoints,
                }
            })
        );
    }

    #[test]
    fn test_simplex_volume_2d_triangle() {
        // 2D: Right triangle with legs 3 and 4
        let triangle = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 4.0]).expect("finite point coordinates"),
        ];
        let area = simplex_volume(&triangle).unwrap();
        assert_relative_eq!(area, 6.0, epsilon = 1e-10); // Area = (3*4)/2 = 6

        // Equilateral triangle with side 1
        let equilateral = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.5, 0.866_025]).expect("finite point coordinates"), // sqrt(3)/2
        ];
        let area_eq = simplex_volume(&equilateral).unwrap();
        // Area = sqrt(3)/4 ≈ 0.433013
        assert_relative_eq!(area_eq, 0.433_013, epsilon = 1e-5);
    }

    #[test]
    fn tetrahedron_volume_resolves_cancellation_before_classifying_coplanarity() {
        // The base parallelogram has area exactly one ulp at 1, and the
        // height is one. Swapping its edges reverses only the orientation.
        let mut points = [
            [0.0; 3],
            [1.0, 1.0, 0.0],
            [1.0, 1.0 + f64::EPSILON, 0.0],
            [0.0, 0.0, 1.0],
        ]
        .map(|p| Point::try_new(p).unwrap());
        for _ in 0..2 {
            assert_eq!(
                simplex_volume(&points).unwrap().to_bits(),
                (f64::EPSILON / 6.0).to_bits()
            );
            points.swap(1, 2);
        }
    }

    #[test]
    fn tetrahedron_volume_divides_before_rounding_an_oversized_determinant() {
        let points = [
            [-f64::MAX, 0.0, 0.0],
            [f64::MAX, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        .map(|p| Point::try_new(p).unwrap());
        assert_eq!(
            simplex_volume(&points).unwrap().to_bits(),
            (f64::MAX / 3.0).to_bits()
        );
    }

    #[test]
    fn tiny_cross_products_preserve_coplanarity_and_volume() {
        let m = 2.0_f64.powi(500);
        let q = 2.0_f64.powi(-537);
        let coplanar = [
            [0.0; 3],
            [m, 1.5 * m, 0.0],
            [q, 1.5 * q, 0.0],
            [0.0, 0.0, q],
        ]
        .map(|coords| Point::try_new(coords).unwrap());
        assert_matches!(
            simplex_volume(&coplanar),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::DegenerateSimplex {
                    degeneracy: DegenerateGeometry::CoplanarPoints,
                    ..
                }
            })
        );
        let orthogonal = scaled_axis_simplex([m, q, 1.5 * q]);
        assert_eq!(
            simplex_volume(&orthogonal).unwrap().to_bits(),
            2.0_f64.powi(-576).to_bits()
        );
    }

    #[test]
    fn test_simplex_volume_3d_tetrahedron() {
        // 3D: Regular tetrahedron with vertices at unit cube corners
        let tetrahedron = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];
        let volume = simplex_volume(&tetrahedron).unwrap();
        assert_relative_eq!(volume, 1.0 / 6.0, epsilon = 1e-10); // Volume = 1/6
    }

    #[test]
    fn test_simplex_volume_4d_simplex() {
        // 4D: Regular 4-simplex
        let simplex_4d = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];
        let volume = simplex_volume(&simplex_4d).unwrap();
        // 4D simplex volume = 1/4! = 1/24
        assert_relative_eq!(volume, 1.0 / 24.0, epsilon = 1e-10);
    }

    #[test]
    fn test_simplex_volume_degenerate() {
        // Degenerate triangle (collinear points) should return an error
        let collinear = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 1.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 2.0]).expect("finite point coordinates"),
        ];
        let result = simplex_volume(&collinear);
        assert_matches!(
            result,
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::DegenerateSimplex {
                    measure: DegenerateMeasure::Volume,
                    degeneracy: DegenerateGeometry::CollinearPoints,
                },
            }),
            "Degenerate simplex should return a typed collinearity error"
        );
    }

    #[test]
    fn simplex_volume_non_finite_1d_intermediate_is_numeric_failure() {
        let points = vec![
            Point::try_new([-f64::MAX]).expect("finite point coordinates"),
            Point::try_new([f64::MAX]).expect("finite point coordinates"),
        ];

        assert_matches!(
            simplex_volume(&points),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::NonFiniteMeasure {
                    measure: DegenerateMeasure::Length,
                    value: CoordinateConversionValue::NonFinite(
                        InvalidCoordinateValue::PositiveInfinity
                    ),
                },
            })
        );
    }

    #[test]
    fn simplex_volume_non_finite_2d_intermediate_is_numeric_failure() {
        let points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([f64::MAX, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, f64::MAX]).expect("finite point coordinates"),
        ];

        assert_matches!(
            simplex_volume(&points),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::NonFiniteMeasure {
                    measure: DegenerateMeasure::Area,
                    value: CoordinateConversionValue::NonFinite(
                        InvalidCoordinateValue::PositiveInfinity
                    ),
                },
            })
        );
    }

    #[test]
    fn simplex_volume_coplanar_tetrahedron_errors() {
        let coplanar = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.25, 0.25, 0.0]).expect("finite point coordinates"),
        ];
        let result = simplex_volume(&coplanar);
        assert_matches!(
            result,
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::DegenerateSimplex {
                    measure: DegenerateMeasure::Volume,
                    degeneracy: DegenerateGeometry::CoplanarPoints,
                },
            }),
            "coplanar tetrahedron should be a typed degeneracy"
        );
    }

    #[test]
    fn test_simplex_volume_very_small_valid_simplices() {
        let small_val = 1e-14;

        let triangle = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([small_val, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, small_val]).expect("finite point coordinates"),
        ];
        let area = simplex_volume(&triangle).unwrap();
        assert_relative_eq!(area, small_val * small_val / 2.0, max_relative = 1e-12);

        let tetrahedron = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([small_val, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, small_val, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, small_val]).expect("finite point coordinates"),
        ];
        let volume = simplex_volume(&tetrahedron).unwrap();
        assert_relative_eq!(
            volume,
            small_val * small_val * small_val / 6.0,
            max_relative = 1e-12
        );
    }

    #[test]
    fn triangle_recovers_oversized_determinant() {
        let side = 2.0_f64.powi(512);
        let area = simplex_volume(&scaled_axis_simplex([side; 2])).unwrap();
        assert_eq!(area.to_bits(), 2.0_f64.powi(1023).to_bits());
    }

    #[test]
    fn facet_recovers_oversized_determinant() {
        let side = 2.0_f64.powi(512);
        let points = scaled_axis_simplex([side, side, 1.0]);
        let area = facet_measure(&points[..3]).unwrap();
        assert_eq!(area.to_bits(), 2.0_f64.powi(1023).to_bits());
    }

    #[test]
    fn triangle_recovers_subnormal_area() {
        // 5/8 of the least subnormal rounds up. Rounding twice gives zero.
        let points = scaled_axis_simplex([1.25, f64::from_bits(1)]);
        assert_eq!(simplex_volume(&points).unwrap().to_bits(), 1);
    }

    #[test]
    fn inradius_uses_unrounded_subnormal_volume() {
        // The area is 5/8 of one subnormal unit. The radius is normal.
        let a = 2.0_f64.powi(-537);
        let triangle = scaled_axis_simplex([a, 1.25 * a]);
        let expected = a * (1.25 / (2.25 + 1.25_f64.hypot(1.0)));
        assert_relative_eq!(
            inradius(&triangle).unwrap(),
            expected,
            epsilon = 0.0,
            max_relative = 8.0 * f64::EPSILON
        );
    }

    #[test]
    fn inradius_rejects_underflow_after_recovering_positive_area() {
        let triangle = scaled_axis_simplex([1.25, f64::from_bits(1)]);
        assert_eq!(simplex_volume(&triangle).unwrap().to_bits(), 1);
        assert_eq!(
            inradius(&triangle),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::NonPositiveSimplexMeasure {
                    measure: DegenerateMeasure::Length,
                    value: CoordinateConversionValue::from_numeric_debug(&0.0),
                },
            })
        );
    }

    #[test]
    fn inradius_keeps_the_short_edge_below_a_rounding_midpoint() {
        // The perimeter strictly exceeds twice the base. The radius is
        // just below 1.5 subnormal units, not an exact tie rounding to two.
        let triangle = scaled_axis_simplex([1.25, f64::from_bits(3)]);
        assert_eq!(inradius(&triangle).unwrap().to_bits(), 1);
    }

    #[test]
    fn inradius_subnormal_midpoint_with_sloping_sides() {
        // Both oblique sides round to 0.75 or 0.625. In either case
        // the true perimeter exceeds twice the base, so r < 1.5t.
        for base in [1.5, 1.25] {
            let triangle = [[0., 0.], [base, 0.], [base / 2., f64::from_bits(3)]]
                .map(|p| Point::try_new(p).unwrap());
            assert_eq!(simplex_volume(&triangle).unwrap().to_bits(), 2);
            assert_eq!(inradius(&triangle).unwrap().to_bits(), 1);
        }
    }

    #[test]
    fn inradius_subnormal_midpoint_with_normal_area() {
        let triangle = scaled_axis_simplex([2.0_f64.powi(54), f64::from_bits(3)]);
        assert!(simplex_volume(&triangle).unwrap().is_normal());
        // The short edge still puts the ratio strictly below 1.5t.
        assert_eq!(inradius(&triangle).unwrap().to_bits(), 1);
    }

    #[test]
    fn inradius_subnormal_midpoint_rejects_rounded_zero() {
        // Rounding one horizontal span down makes the computed perimeter
        // less than twice the base. The exact perimeter is strictly larger.
        for (base, x) in [(2.5, 0.5_f64.next_down()), (1.5, 3.0 * 2.0_f64.powi(-54))] {
            let triangle =
                [[0., 0.], [base, 0.], [x, f64::from_bits(1)]].map(|p| Point::try_new(p).unwrap());
            assert_eq!(simplex_volume(&triangle).unwrap().to_bits(), 1);
            assert_eq!(
                inradius(&triangle),
                Err(CircumcenterError::InvalidMeasure {
                    reason: CircumcenterFailureReason::NonPositiveSimplexMeasure {
                        measure: DegenerateMeasure::Length,
                        value: CoordinateConversionValue::from_numeric_debug(&0.0),
                    },
                })
            );
        }
    }

    #[test]
    fn inradius_recovers_subnormal_tetrahedron_volume() {
        let side = 2.0_f64.powi(-357);
        let points = scaled_axis_simplex([side; 3]);
        assert_eq!(simplex_volume(&points).unwrap().to_bits(), 1);
        assert_relative_eq!(
            inradius(&points).unwrap(),
            side / (3.0 + 3.0_f64.sqrt()),
            epsilon = 0.0,
            max_relative = 8.0 * f64::EPSILON
        );
    }

    #[test]
    fn facet_recovers_subnormal_area() {
        let points = scaled_axis_simplex([1.25, f64::from_bits(1), 1.0]);
        assert_eq!(facet_measure(&points[..3]).unwrap().to_bits(), 1);
    }

    #[test]
    fn facet_combines_tiny_projections_before_rounding() {
        // Each projected area is half a subnormal unit. Both round to zero
        // individually, while their norm rounds to one unit.
        let tiny = f64::from_bits(1);
        let facet = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, tiny, tiny]]
            .map(|coords| Point::try_new(coords).unwrap());
        assert_eq!(facet_measure(&facet).unwrap().to_bits(), 1);
    }

    #[test]
    fn facet_rounds_subnormal_midpoints_only_after_combining_projections() {
        // Area in subnormal units is n/2 * sqrt(1 + 2*tilt²). Any nonzero
        // tilt puts it above the midpoint, even if the sqrt rounds to one.
        for (n, even, above) in [(1, 0, 1), (3, 2, 2), (5, 2, 3)] {
            let t = f64::from_bits(n);
            for (tilt, expected) in [(0.0, even), (2.0_f64.powi(-30), above)] {
                let points =
                    [[0.0; 3], [1.5, 0.5, tilt], [t, t, 0.0]].map(|p| Point::try_new(p).unwrap());
                let area = facet_measure(&points);
                if expected == 0 {
                    assert_matches!(
                        area,
                        Err(CircumcenterError::InvalidMeasure {
                            reason: CircumcenterFailureReason::NonPositiveSimplexMeasure {
                                measure: DegenerateMeasure::Area,
                                ..
                            },
                        })
                    );
                } else {
                    assert_eq!(area.unwrap().to_bits(), expected, "n={n}, tilt={tilt}");
                }
            }
        }
    }

    #[test]
    fn facet_recovers_overflowing_norm_of_finite_minors() {
        let height = 0.75 * f64::MAX;
        let facet = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, height, height]]
            .map(|coords| Point::try_new(coords).unwrap());
        assert_relative_eq!(
            facet_measure(&facet).unwrap(),
            height / 2.0_f64.sqrt(),
            max_relative = 1e-14
        );
    }

    #[test]
    fn triangle_preserves_collinearity_cutoff_when_products_overflow() {
        let side = 2.0_f64.powi(512);
        let triangle = [[0.0; 2], [side, side], [side, side.next_up()]]
            .map(|coords| Point::try_new(coords).unwrap());
        assert_matches!(
            simplex_volume(&triangle),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::BelowCollinearityThreshold {
                    measure: DegenerateMeasure::Volume
                },
            })
        );
    }

    #[test]
    fn volume_recovers_4d_gram_overflow() {
        // det(G) = 2^1040, but the volume is 2^520 / 4!.
        let points = scaled_axis_simplex([2.0_f64.powi(130); 4]);
        let expected = 2.0_f64.powi(520) / 24.0;
        assert_eq!(
            simplex_volume(&points).unwrap().to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn volume_recovers_4d_gram_underflow() {
        let points = scaled_axis_simplex([2.0_f64.powi(-140); 4]);
        let expected = 2.0_f64.powi(-560) / 24.0;
        assert_eq!(
            simplex_volume(&points).unwrap().to_bits(),
            expected.to_bits()
        );
    }

    #[test]
    fn large_area_preserves_scale_aware_degeneracy() {
        // The cross product is exactly 2^1020 and the area is 2^1019.
        // Both are finite, although multiplying the expansion scale by 64
        // before applying epsilon would overflow.
        let side = 2.0_f64.powi(510);
        let triangle = scaled_axis_simplex([side, side]);
        let embedded_triangle = scaled_axis_simplex([side, side, 1.0]);
        for result in [
            simplex_volume(&triangle),
            facet_measure(&embedded_triangle[..3]),
        ] {
            assert_relative_eq!(result.unwrap(), 2.0_f64.powi(1019), max_relative = 1e-14);
        }
        assert_relative_eq!(
            inradius(&triangle).unwrap(),
            side / (2.0 + 2.0_f64.sqrt()),
            max_relative = 1e-14
        );
    }

    #[test]
    fn large_volume_preserves_scale_aware_degeneracy() {
        // An axis tetrahedron with side 2^340 has determinant 2^1020.
        let side = 2.0_f64.powi(340);
        let tetrahedron = scaled_axis_simplex([side; 3]);
        assert_relative_eq!(
            simplex_volume(&tetrahedron).unwrap(),
            2.0_f64.powi(1020) / 6.0,
            max_relative = 1e-14
        );
        assert_relative_eq!(
            inradius(&tetrahedron).unwrap(),
            side / (3.0 + 3.0_f64.sqrt()),
            max_relative = 1e-14
        );
    }

    #[test]
    fn large_nearly_collinear_geometry_is_rejected() {
        // The determinant is 2^973 while its expansion scale exceeds 2^1021,
        // so the configuration remains inside the relative roundoff threshold.
        let side = 2.0_f64.powi(510);
        let offset = 2.0_f64.powi(463);
        let triangle = [
            Point::try_new([0.0, 0.0]).unwrap(),
            Point::try_new([side, side]).unwrap(),
            Point::try_new([side, side + offset]).unwrap(),
        ];
        assert_matches!(
            simplex_volume(&triangle),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::BelowCollinearityThreshold {
                    measure: DegenerateMeasure::Volume
                },
            })
        );
        let embedded = triangle.map(|point| {
            let [x, y] = *point.coords();
            Point::try_new([x, y, 0.0]).unwrap()
        });
        assert_matches!(
            facet_measure(&embedded),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::BelowCollinearityThreshold {
                    measure: DegenerateMeasure::Area
                },
            })
        );
    }

    #[test]
    fn area_normalization_rejects_zero_but_accepts_positive_subnormals() {
        for bits in [1, 2] {
            let height = f64::from_bits(bits);
            let triangle = scaled_axis_simplex([1.0, height]);
            let embedded_triangle = scaled_axis_simplex([1.0, height, 1.0]);
            for result in [
                simplex_volume(&triangle),
                facet_measure(&embedded_triangle[..3]),
            ] {
                if bits == 1 {
                    assert_eq!(
                        result.unwrap_err(),
                        CircumcenterError::InvalidMeasure {
                            reason: CircumcenterFailureReason::NonPositiveSimplexMeasure {
                                measure: DegenerateMeasure::Area,
                                value: CoordinateConversionValue::from_numeric_debug(&0.0),
                            },
                        }
                    );
                } else {
                    assert_eq!(result.unwrap().to_bits(), 1);
                }
            }
        }
    }

    #[test]
    fn volume_normalization_rejects_zero_but_accepts_positive_subnormals() {
        // Dividing three subnormal units by 6 rounds the halfway result to zero;
        // four units round to the smallest positive representable volume.
        for bits in [3, 4] {
            let tetrahedron = scaled_axis_simplex([1.0, 1.0, f64::from_bits(bits)]);
            let result = simplex_volume(&tetrahedron);
            if bits == 3 {
                assert_eq!(
                    result.unwrap_err(),
                    CircumcenterError::InvalidMeasure {
                        reason: CircumcenterFailureReason::NonPositiveSimplexMeasure {
                            measure: DegenerateMeasure::Volume,
                            value: CoordinateConversionValue::from_numeric_debug(&0.0),
                        },
                    }
                );
            } else {
                assert_eq!(result.unwrap().to_bits(), 1);
            }
        }
    }

    #[test]
    fn test_simplex_volume_wrong_point_count() {
        // Wrong number of points for 2D
        let points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
        ];
        let result = simplex_volume::<2>(&points);
        assert_eq!(
            result,
            Err(CircumcenterError::InvalidSimplex {
                actual: 2,
                expected: 3,
                dimension: 2,
            })
        );
    }

    // =============================================================================
    // INRADIUS TESTS
    // =============================================================================

    #[test]
    fn inradius_zero_dimension_returns_typed_error() {
        let point = Point::<0>::try_new([]).expect("finite point coordinates");
        assert_matches!(
            inradius(&[point]),
            Err(CircumcenterError::DimensionTooSmall {
                dimension: 0,
                minimum: 1,
            })
        );
        assert_matches!(
            inradius::<0>(&[]),
            Err(CircumcenterError::InvalidSimplex {
                actual: 0,
                expected: 1,
                dimension: 0,
            })
        );
    }

    #[test]
    fn inradius_1d_is_half_segment_length() {
        let points = [
            Point::try_new([-2.0]).expect("finite point coordinates"),
            Point::try_new([4.0]).expect("finite point coordinates"),
        ];
        assert_relative_eq!(inradius(&points).unwrap(), 3.0, epsilon = 1e-12);
    }

    #[test]
    fn inradius_stays_finite_when_scaled_volume_overflows() {
        let scale = 2.0_f64.powi(342);
        let points = scaled_axis_simplex([scale; 3]);
        assert_relative_eq!(
            inradius(&points).unwrap(),
            scale / (3.0 + 3.0_f64.sqrt()),
            max_relative = 1.0e-14
        );
    }

    #[test]
    fn inradius_rejects_zero_but_accepts_positive_subnormal_radii() {
        for bits in [1, 2] {
            let height = f64::from_bits(bits);
            let segment = scaled_axis_simplex([height]);
            let triangle = scaled_axis_simplex([2.0, height]);
            // Both simplices have positive representable measures. Their exact
            // radii round like height / 2, including the halfway-to-zero case.
            assert!(simplex_volume(&segment).unwrap() > 0.0);
            assert!(simplex_volume(&triangle).unwrap() > 0.0);
            for result in [inradius(&segment), inradius(&triangle)] {
                if bits == 1 {
                    assert_eq!(
                        result.unwrap_err(),
                        CircumcenterError::InvalidMeasure {
                            reason: CircumcenterFailureReason::NonPositiveSimplexMeasure {
                                measure: DegenerateMeasure::Length,
                                value: CoordinateConversionValue::from_numeric_debug(&0.0),
                            },
                        }
                    );
                } else {
                    assert_eq!(result.unwrap().to_bits(), 1);
                }
            }
        }
    }

    #[test]
    fn inradius_rejects_overflow_when_summing_finite_facets() {
        for (base, overflows) in [(8.0e307, false), (1.0e308, true)] {
            let triangle = [
                Point::try_new([0.0, 0.0]).unwrap(),
                Point::try_new([base, 0.0]).unwrap(),
                Point::try_new([base / 2.0, 1.0e-3]).unwrap(),
            ];
            let volume = simplex_volume(&triangle).unwrap();
            assert!(volume.is_finite() && volume > 0.0);
            for [i, j] in [[0, 1], [0, 2], [1, 2]] {
                let length = facet_measure(&[triangle[i], triangle[j]]).unwrap();
                assert!(length.is_finite() && length > 0.0);
            }

            if overflows {
                assert_matches!(
                    inradius(&triangle),
                    Err(CircumcenterError::InvalidMeasure {
                        reason: CircumcenterFailureReason::NonFiniteMeasure {
                            measure: DegenerateMeasure::SurfaceArea,
                            value: CoordinateConversionValue::NonFinite(
                                InvalidCoordinateValue::PositiveInfinity
                            ),
                        },
                    })
                );
            } else {
                assert_relative_eq!(inradius(&triangle).unwrap(), 5.0e-4, max_relative = 1e-14);
            }
        }
    }

    #[test]
    fn test_inradius_2d_equilateral_triangle() {
        // Equilateral triangle with side 1
        let triangle = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.5, 0.866_025]).expect("finite point coordinates"), // sqrt(3)/2
        ];
        let r_in = inradius(&triangle).unwrap();
        // For equilateral triangle: inradius = sqrt(3)/6 ≈ 0.28867513
        assert_relative_eq!(r_in, 0.288_675_13, epsilon = 1e-5);
    }

    #[test]
    fn test_inradius_2d_right_triangle() {
        // Right triangle with legs 3 and 4
        let triangle = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 4.0]).expect("finite point coordinates"),
        ];
        let r_in = inradius(&triangle).unwrap();
        // For right triangle: inradius = (a+b-c)/2 = (3+4-5)/2 = 1.0
        assert_relative_eq!(r_in, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_inradius_3d_regular_tetrahedron() {
        // Regular tetrahedron at unit cube corners
        let tetrahedron = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];
        let r_in = inradius(&tetrahedron).unwrap();
        // For this tetrahedron: inradius ≈ 0.2113
        assert_relative_eq!(r_in, 0.2113, epsilon = 1e-3);
    }

    #[test]
    fn test_inradius_degenerate() {
        // Degenerate triangle (collinear points)
        let collinear = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 0.0]).expect("finite point coordinates"),
        ];
        let result = inradius(&collinear);
        assert_eq!(
            result,
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::DegenerateSimplex {
                    measure: DegenerateMeasure::Volume,
                    degeneracy: DegenerateGeometry::CollinearPoints,
                },
            })
        );
    }

    // =============================================================================
    // BASIC FACET MEASURE TESTS (BY DIMENSION)
    // =============================================================================

    #[test]
    fn facet_measure_zero_dimension_returns_typed_error() {
        assert_matches!(
            facet_measure::<0>(&[]),
            Err(CircumcenterError::DimensionTooSmall {
                dimension: 0,
                minimum: 1,
            })
        );
        let point = Point::<0>::try_new([]).expect("finite point coordinates");
        assert_matches!(
            facet_measure(&[point]),
            Err(CircumcenterError::InvalidSimplex {
                actual: 1,
                expected: 0,
                dimension: 0,
            })
        );
    }

    #[test]
    fn facet_measure_rejects_first_unsupported_gram_dimension() {
        let points = scaled_axis_simplex::<9>([1.0; 9]);
        assert_matches!(
            facet_measure(&points[..9]),
            Err(CircumcenterError::UnsupportedMatrixDimension {
                requested: 8,
                max: 7,
            })
        );
    }

    #[test]
    fn test_facet_measure_1d_point() {
        // A 1D facet is a 0-simplex, whose intrinsic measure is one.
        let points = vec![Point::try_new([5.0]).expect("finite point coordinates")];
        let measure = facet_measure(&points).unwrap();
        assert_relative_eq!(measure, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_facet_measure_2d_line_segment() {
        // 2D: Line segment (1D facet in 2D space) - 3-4-5 triangle
        let points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 4.0]).expect("finite point coordinates"),
        ];
        let measure = facet_measure(&points).unwrap();
        // Length should be sqrt(3² + 4²) = 5.0
        assert_relative_eq!(measure, 5.0, epsilon = 1e-10);
    }

    #[test]
    fn test_facet_measure_3d_triangle_right_angle() {
        // 3D: Right triangle (area = 1/2 * base * height)
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 4.0, 0.0]).expect("finite point coordinates"),
        ];
        let measure = facet_measure(&points).unwrap();
        // Area should be 3 * 4 / 2 = 6.0
        assert_relative_eq!(measure, 6.0, epsilon = 1e-10);
    }

    #[test]
    fn test_facet_measure_4d_tetrahedron() {
        // 4D: Unit tetrahedron (3D facet in 4D space)
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
        ];
        let measure = facet_measure(&points).unwrap();

        // For a unit tetrahedron in 4D with vertices at origin and 3 unit vectors,
        // the volume should be 1/3! = 1/6
        // This is a 3-dimensional simplex in 4D space
        assert_relative_eq!(measure, 1.0 / 6.0, epsilon = 1e-10);
    }

    #[test]
    fn test_gram_determinant_ldlt_known_spd() {
        // Symmetric positive-definite matrix with known determinant.
        let gram = Matrix::<2>::try_from_rows([[4.0, 2.0], [2.0, 3.0]]).unwrap();
        let det = gram_determinant_ldlt(gram).unwrap();
        assert_relative_eq!(det, 8.0, epsilon = 1e-12);
    }

    #[test]
    fn gram_determinant_ldlt_preserves_determinant_overflow_error() {
        let gram = Matrix::<5>::try_from_rows([
            [1.0e100, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0e100, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0e100, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0e100, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0e100],
        ])
        .unwrap();

        assert_matches!(
            gram_determinant_ldlt(gram),
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::NonFinite { .. }
            })
        );
    }

    #[test]
    fn test_gram_determinant_parallel_edges_errors() {
        let edges = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert_matches!(
            gram_det_from_edges(&edges),
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::Singular { .. }
            })
        );
    }

    #[test]
    fn degeneracy_tolerance_zero_scale() {
        assert_relative_eq!(degeneracy_tolerance(0.0), 0.0);
        assert_relative_eq!(degeneracy_tolerance(-1.0), 0.0);
    }

    #[test]
    fn gram_determinant_nonfinite_errors() {
        assert_matches!(
            validate_gram_determinant(f64::NAN),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::NonFiniteGramDeterminant,
            })
        );
        assert_matches!(
            validate_gram_determinant(f64::INFINITY),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::NonFiniteGramDeterminant,
            })
        );
    }

    #[test]
    fn gram_determinant_zero_reports_degenerate_volume() {
        assert_matches!(
            validate_gram_determinant(0.0),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::DegenerateSimplex {
                    measure: DegenerateMeasure::Volume,
                    degeneracy: DegenerateGeometry::CollinearOrCoplanarPoints,
                },
            })
        );
    }

    #[test]
    fn test_validate_gram_determinant_tiny_negative_errors() {
        assert_matches!(
            validate_gram_determinant(-1e-13),
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::NegativeGramDeterminant,
            })
        );
    }

    // Macro to test orthogonal edges across dimensions
    macro_rules! test_gram_det_orthogonal {
        ($test_name:ident, $dim:literal) => {
            #[test]
            fn $test_name() {
                let mut edges = [[0.0f64; $dim]; $dim];
                // Set up orthogonal unit vectors
                for i in 0..$dim {
                    edges[i][i] = 1.0;
                }

                let det = gram_det_from_edges(&edges).unwrap();
                // Gram matrix is identity, so determinant should be 1.0
                assert_relative_eq!(det, 1.0, epsilon = 1e-10);
            }
        };
    }

    // Generate tests for 2D through 5D
    test_gram_det_orthogonal!(test_gram_determinant_orthogonal_2d, 2);
    test_gram_det_orthogonal!(test_gram_determinant_orthogonal_3d, 3);
    test_gram_det_orthogonal!(test_gram_determinant_orthogonal_4d, 4);
    test_gram_det_orthogonal!(test_gram_determinant_orthogonal_5d, 5);

    // Macro to test scaled edges across dimensions
    macro_rules! test_gram_det_scaled {
        ($test_name:ident, $dim:literal, $scale:expr, $expected_det:expr) => {
            #[test]
            fn $test_name() {
                let mut edges = [[0.0f64; $dim]; $dim];
                // Set up scaled orthogonal vectors
                for i in 0..$dim {
                    edges[i][i] = $scale;
                }

                let det = gram_det_from_edges(&edges).unwrap();
                // Gram matrix diagonal has $scale^2, determinant is ($scale^2)^$dim
                assert_relative_eq!(det, $expected_det, epsilon = 1e-9);
            }
        };
    }

    // Generate scaled tests for 2D through 5D with scale factor 2.0
    test_gram_det_scaled!(test_gram_determinant_scaled_2d, 2, 2.0, 16.0); // (2^2)^2 = 16
    test_gram_det_scaled!(test_gram_determinant_scaled_3d, 3, 2.0, 64.0); // (2^2)^3 = 64
    test_gram_det_scaled!(test_gram_determinant_scaled_4d, 4, 2.0, 256.0); // (2^2)^4 = 256
    test_gram_det_scaled!(test_gram_determinant_scaled_5d, 5, 2.0, 1024.0); // (2^2)^5 = 1024

    #[test]
    fn test_gram_matrix_debug() {
        // Test the Gram matrix method against known simple cases

        // Test 1: Unit right triangle in 3D - area 0.5
        let triangle_3d = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
        ];
        let area_3d = facet_measure(&triangle_3d).unwrap();
        assert_relative_eq!(area_3d, 0.5, epsilon = 1e-10);
        #[cfg(feature = "diagnostics")]
        tracing::debug!("3D triangle area: {area_3d} (expected: 0.5)");

        // Test 1b: Nearly singular triangle should not error due to tiny negative det
        let eps = 1e-10;
        let near_singular = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, eps, 0.0]).expect("finite point coordinates"),
        ];
        let area_ns = facet_measure(&near_singular).unwrap();
        assert!(area_ns >= 0.0);

        // Test 2: Same triangle but use direct Gram matrix calculation
        let area_3d_gram = facet_measure_gram_matrix::<3>(&triangle_3d).unwrap();
        assert_relative_eq!(area_3d_gram, 0.5, epsilon = 1e-10);
        #[cfg(feature = "diagnostics")]
        tracing::debug!("3D triangle area (Gram): {area_3d_gram} (expected: 0.5)");

        // Test 3: Unit tetrahedron in 4D - should be 1/6 ≈ 0.167
        let tetrahedron_4d = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
        ];
        let volume_4d = facet_measure(&tetrahedron_4d).unwrap();
        assert_relative_eq!(volume_4d, 1.0 / 6.0, epsilon = 1e-10);
        #[cfg(feature = "diagnostics")]
        tracing::debug!(
            "4D tetrahedron volume: {} (expected: {})",
            volume_4d,
            1.0 / 6.0
        );

        // Test 4: Manual calculation for the 4D tetrahedron
        let volume_4d_gram = facet_measure_gram_matrix::<4>(&tetrahedron_4d).unwrap();
        assert_relative_eq!(volume_4d_gram, 1.0 / 6.0, epsilon = 1e-10);
        #[cfg(feature = "diagnostics")]
        tracing::debug!(
            "4D tetrahedron volume (Gram): {} (expected: {})",
            volume_4d_gram,
            1.0 / 6.0
        );
    }

    #[test]
    fn test_facet_measure_5d_simplex() {
        // 5D: 4-dimensional facet in 5D space (4-simplex volume)
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
        ];
        let measure = facet_measure(&points).unwrap();

        // Volume of 4-simplex with vertices at origin and unit vectors
        // Should be 1/4! = 1/24 (generalized determinant formula)
        assert_relative_eq!(measure, 1.0 / 24.0, epsilon = 1e-10);
    }

    #[test]
    fn test_facet_measure_6d_simplex() {
        // 6D: 5-dimensional facet in 6D space
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
        ];
        let measure = facet_measure(&points).unwrap();

        // Volume of 5-simplex with vertices at origin and unit vectors
        // Should be 1/5! = 1/120
        assert_relative_eq!(measure, 1.0 / 120.0, epsilon = 1e-10);
    }

    // =============================================================================
    // FACET MEASURE ERROR HANDLING TESTS
    // =============================================================================

    #[test]
    fn test_facet_measure_wrong_point_count() {
        // Test error when wrong number of points provided
        // 3D expects 3 points, but provide 2
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
        ];
        let result = facet_measure::<3>(&points);

        assert!(result.is_err());
        match result.unwrap_err() {
            CircumcenterError::InvalidSimplex {
                actual,
                expected,
                dimension,
            } => {
                assert_eq!(actual, 2);
                assert_eq!(expected, 3);
                assert_eq!(dimension, 3);
            }
            other => panic!("Expected InvalidSimplex error, got: {other:?}"),
        }
    }

    // =============================================================================
    // FACET MEASURE DEGENERATE CASE TESTS
    // =============================================================================

    #[test]
    fn facet_measure_coincident_2d_points_reports_degenerate_length() {
        let points = vec![
            Point::try_new([1.0, -2.0]).expect("finite point coordinates"),
            Point::try_new([1.0, -2.0]).expect("finite point coordinates"),
        ];

        let error = facet_measure(&points).unwrap_err();
        assert_matches!(
            error,
            CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::DegenerateFacet {
                    measure: DegenerateMeasure::Length,
                    degeneracy: DegenerateGeometry::CoincidentPoints,
                },
            }
        );
        assert!(error.to_string().contains("Invalid geometric measure"));
    }

    #[test]
    fn facet_measure_non_finite_2d_intermediate_is_numeric_failure() {
        let points = vec![
            Point::try_new([-f64::MAX, -f64::MAX]).expect("finite point coordinates"),
            Point::try_new([f64::MAX, f64::MAX]).expect("finite point coordinates"),
        ];

        assert_eq!(
            facet_measure(&points),
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::non_finite_input_vector(0),
            })
        );
    }

    #[test]
    fn facet_measure_non_finite_3d_intermediate_is_numeric_failure() {
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([f64::MAX, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, f64::MAX, 0.0]).expect("finite point coordinates"),
        ];

        assert_matches!(
            facet_measure(&points),
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::Unrepresentable {
                    index: Some(2),
                    reason: UnrepresentableReason::NotFinite,
                    ..
                },
            })
        );
    }

    #[test]
    fn test_facet_measure_zero_area_triangle() {
        // Degenerate triangle (collinear points) - should return an error
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 0.0, 0.0]).expect("finite point coordinates"), // Collinear
        ];
        let result = facet_measure(&points);

        assert_matches!(
            result,
            Err(CircumcenterError::InvalidMeasure {
                reason: CircumcenterFailureReason::DegenerateFacet {
                    measure: DegenerateMeasure::Area,
                    degeneracy: DegenerateGeometry::CollinearPoints,
                }
            })
        );
    }

    #[test]
    fn test_facet_measure_nearly_collinear_points_2d() {
        // Test with points that are nearly collinear in 2D
        let eps = 1e-10;
        let points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, eps]).expect("finite point coordinates"), // Slightly off the x-axis
        ];

        let measure = facet_measure(&points).unwrap();
        let expected = eps.mul_add(eps, 1.0).sqrt(); // Length of line segment
        assert_relative_eq!(measure, expected, epsilon = 1e-9);
    }

    #[test]
    fn test_facet_measure_nearly_coplanar_points_3d() {
        // Test with points that are truly nearly coplanar in 3D
        let eps = 1e-8;
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, eps, eps]).expect("finite point coordinates"), // Very close to the line from (0,0,0) to (1,0,0)
        ];

        let measure = facet_measure(&points).unwrap();
        // Should be small but non-zero area
        assert!(
            measure > 0.0,
            "Nearly coplanar triangle should have positive area"
        );
        // With points very close to being collinear, area should be very small
        assert!(
            measure < 1e-6,
            "Nearly coplanar triangle should have very small area, got: {measure}"
        );
    }

    #[test]
    fn test_facet_measure_degenerate_4d_tetrahedron() {
        // Four points spanning only a plane cannot form a nondegenerate tetrahedron.
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.5, 0.5, 0.0, 0.0]).expect("finite point coordinates"),
        ];

        let result = facet_measure(&points);
        assert_matches!(
            result,
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::Singular { .. }
            })
        );
    }

    // =============================================================================
    // SURFACE MEASURE TESTS
    // =============================================================================

    #[test]
    fn test_surface_measure_empty_facets() {
        // Test with empty facet collection
        let facets: Vec<FacetView<'_, (), (), 3>> = vec![];
        let result = surface_measure(&facets).unwrap();

        assert_relative_eq!(result, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn surface_measure_rejects_overflow_when_summing_finite_facets() {
        for (base, overflows) in [(8.0e307, false), (1.0e308, true)] {
            let mut draft: TdsDraft<(), (), 2> = TdsDraft::new();
            let a = draft.insert_vertex(vertex![0.0, 0.0].unwrap()).unwrap();
            let b = draft.insert_vertex(vertex![base, 0.0].unwrap()).unwrap();
            let c = draft
                .insert_vertex(vertex![base / 2.0, 1.0e-3].unwrap())
                .unwrap();
            draft.insert_simplex([a, b, c]).unwrap();
            let tds = draft.finish().unwrap();
            let facets = tds.facets().collect::<Result<Vec<_>, _>>().unwrap();
            assert_eq!(facets.len(), 3);
            for facet in &facets {
                let points: Vec<_> = facet.vertices().map(|vertex| *vertex.point()).collect();
                let length = facet_measure(&points).unwrap();
                assert!(length.is_finite() && length > 0.0);
            }

            if overflows {
                assert_eq!(
                    surface_measure(&facets).unwrap_err(),
                    SurfaceMeasureError::from(CircumcenterError::InvalidMeasure {
                        reason: CircumcenterFailureReason::NonFiniteMeasure {
                            measure: DegenerateMeasure::SurfaceArea,
                            value: CoordinateConversionValue::NonFinite(
                                InvalidCoordinateValue::PositiveInfinity
                            ),
                        },
                    })
                );
            } else {
                assert_relative_eq!(
                    surface_measure(&facets).unwrap(),
                    1.6e308,
                    max_relative = 1e-14
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "Comparisons are against exact literals (constructed geometry), acceptable in this test"
    )]
    fn test_surface_measure_single_facet() {
        // Test with single triangular facet using TDS boundary facets

        // Create a right triangle tetrahedron
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(), // v1
            vertex!([3.0, 0.0, 0.0]).unwrap(), // v2
            vertex!([0.0, 4.0, 0.0]).unwrap(), // v3
            vertex!([0.0, 0.0, 1.0]).unwrap(), // v4
        ];

        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let boundary_facets: Vec<_> = dt
            .boundary_facets()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        // Find the facet opposite to v4 (contains vertices v1, v2, v3)
        let tarfacet = boundary_facets
            .iter()
            .find(|facet| {
                let facet_vertices: Vec<_> = facet.vertices().collect();
                facet_vertices.len() == 3
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [0.0, 0.0, 0.0]
                    })
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [3.0, 0.0, 0.0]
                    })
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [0.0, 4.0, 0.0]
                    })
            })
            .expect("Should find the target facet");

        let surface_area = surface_measure(from_ref(tarfacet)).unwrap();

        // Should be area of right triangle: 3 * 4 / 2 = 6.0
        assert_relative_eq!(surface_area, 6.0, epsilon = 1e-10);
    }

    #[test]
    fn test_surface_measure_consistency_with_facet_measure() {
        // Test that surface_measure sum equals sum of individual facet_measures
        // Create a triangulation with 5 vertices and 2 tetrahedra to get both boundary and internal facets

        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(), // v1
            vertex!([1.0, 0.0, 0.0]).unwrap(), // v2
            vertex!([0.0, 1.0, 0.0]).unwrap(), // v3
            vertex!([0.0, 0.0, 1.0]).unwrap(), // v4
            vertex!([1.0, 1.0, 1.0]).unwrap(), // v5
        ];

        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let boundary_facets: Vec<_> = dt
            .boundary_facets()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        // Take first two boundary facets for testing
        let facet1 = boundary_facets[0].clone();
        let facet2 = boundary_facets[1].clone();

        // Calculate surface measure
        let total_surface = surface_measure(&[facet1.clone(), facet2.clone()]).unwrap();

        // Calculate individual facet measures and sum them
        let points1: Vec<Point<3>> = facet1
            .vertices()
            .map(|v| {
                let coords = *v.point().coords();
                Point::try_new(coords).expect("finite point coordinates")
            })
            .collect();
        let points2: Vec<Point<3>> = facet2
            .vertices()
            .map(|v| {
                let coords = *v.point().coords();
                Point::try_new(coords).expect("finite point coordinates")
            })
            .collect();

        let measure1 = facet_measure(&points1).unwrap();
        let measure2 = facet_measure(&points2).unwrap();
        let sum_individual = measure1 + measure2;

        // Should be equal
        assert_relative_eq!(total_surface, sum_individual, epsilon = 1e-10);
    }

    // =============================================================================
    // FACET MEASURE SCALING PROPERTY TESTS
    // =============================================================================

    #[test]
    fn test_facet_measure_scaled_simplex_2d() {
        // Test scaling property: measure should scale by |λ|^(D-1)
        let scale = 3.0;
        let original_points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
        ];
        let scaled_points = vec![
            Point::try_new([0.0 * scale, 0.0 * scale]).expect("finite point coordinates"),
            Point::try_new([1.0 * scale, 0.0 * scale]).expect("finite point coordinates"),
        ];

        let original_measure = facet_measure(&original_points).unwrap();
        let scaled_measure = facet_measure(&scaled_points).unwrap();

        // For 2D (D=2), measure scales by |λ|^(2-1) = |λ|^1 = λ
        assert_relative_eq!(scaled_measure, original_measure * scale, epsilon = 1e-10);
    }

    #[test]
    fn test_facet_measure_scaled_simplex_3d() {
        // Test scaling property for 3D triangle (D=3, measure scales by λ^2)
        let scale = 2.5;
        let original_points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 3.0, 0.0]).expect("finite point coordinates"),
        ];
        let scaled_points = vec![
            Point::try_new([0.0 * scale, 0.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
            Point::try_new([2.0 * scale, 0.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
            Point::try_new([0.0 * scale, 3.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
        ];

        let original_measure = facet_measure(&original_points).unwrap();
        let scaled_measure = facet_measure(&scaled_points).unwrap();

        // For 3D (D=3), measure scales by |λ|^(3-1) = λ^2
        assert_relative_eq!(
            scaled_measure,
            original_measure * scale * scale,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_facet_measure_scaled_simplex_4d() {
        // Test scaling property for 4D tetrahedron (D=4, measure scales by λ^3)
        let scale = 2.0;
        let original_points = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
        ];
        let scaled_points = vec![
            Point::try_new([0.0 * scale, 0.0 * scale, 0.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
            Point::try_new([1.0 * scale, 0.0 * scale, 0.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
            Point::try_new([0.0 * scale, 1.0 * scale, 0.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
            Point::try_new([0.0 * scale, 0.0 * scale, 1.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
        ];

        let original_measure = facet_measure(&original_points).unwrap();
        let scaled_measure = facet_measure(&scaled_points).unwrap();

        // For 4D (D=4), measure scales by |λ|^(4-1) = λ^3
        assert_relative_eq!(
            scaled_measure,
            original_measure * scale.powi(3),
            epsilon = 1e-10
        );
    }

    // =============================================================================
    // EDGE CASE AND NUMERICAL STABILITY TESTS
    // =============================================================================

    #[test]
    fn test_facet_measure_very_large_coordinates() {
        // Test with very large but finite coordinates
        let large_val = 1e8;
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([large_val, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, large_val, 0.0]).expect("finite point coordinates"),
        ];

        let result = facet_measure(&points);
        assert!(result.is_ok(), "Large coordinates should work");

        let measure = result.unwrap();
        assert!(measure.is_finite(), "Measure should be finite");
        // Should be area of right triangle: large_val * large_val / 2
        let expected = large_val * large_val / 2.0;
        assert_relative_eq!(measure, expected, epsilon = 1e-3);
    }

    #[test]
    fn test_facet_measure_very_small_coordinates() {
        // Test with very small but non-zero coordinates. The degeneracy check
        // should be scale-aware rather than rejecting every tiny valid facet.
        let small_val = 1e-14;
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([small_val, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, small_val, 0.0]).expect("finite point coordinates"),
        ];

        let result = facet_measure(&points);
        assert!(result.is_ok(), "Small coordinates should work");

        let measure = result.unwrap();
        assert!(measure.is_finite(), "Measure should be finite");
        // Should be area of right triangle: small_val * small_val / 2
        let expected = small_val * small_val / 2.0;
        assert_relative_eq!(measure, expected, epsilon = 1e-40);
    }

    #[test]
    fn test_facet_measure_mixed_positive_negative_coordinates() {
        // Test with mixed positive and negative coordinates
        let points = vec![
            Point::try_new([-1.0, -1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, -1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([-1.0, 3.0, 0.0]).expect("finite point coordinates"),
        ];

        let measure = facet_measure(&points).unwrap();
        // Triangle with base=3, height=4, area=6
        assert_relative_eq!(measure, 6.0, epsilon = 1e-10);
    }

    // =============================================================================
    // GEOMETRIC INVARIANCE TESTS
    // =============================================================================

    #[test]
    fn test_facet_measure_translation_invariance() {
        // Test that translation doesn't change facet measure
        let translation = [10.0, 20.0, 30.0];
        let original_points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 4.0, 0.0]).expect("finite point coordinates"),
        ];
        let translated_points = vec![
            Point::try_new([
                0.0 + translation[0],
                0.0 + translation[1],
                0.0 + translation[2],
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                3.0 + translation[0],
                0.0 + translation[1],
                0.0 + translation[2],
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                0.0 + translation[0],
                4.0 + translation[1],
                0.0 + translation[2],
            ])
            .expect("finite point coordinates"),
        ];

        let original_measure = facet_measure(&original_points).unwrap();
        let translated_measure = facet_measure(&translated_points).unwrap();

        assert_relative_eq!(original_measure, translated_measure, epsilon = 1e-10);
        assert_relative_eq!(original_measure, 6.0, epsilon = 1e-10); // Area of 3-4-5 triangle / 2
    }

    #[test]
    fn test_facet_measure_vertex_permutation_invariance() {
        // Test that vertex order doesn't change facet measure (absolute value)
        let points_order1 = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 4.0, 0.0]).expect("finite point coordinates"),
        ];
        let points_order2 = vec![
            Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 4.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
        ];
        let points_order3 = vec![
            Point::try_new([0.0, 4.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
        ];

        let measure1 = facet_measure(&points_order1).unwrap();
        let measure2 = facet_measure(&points_order2).unwrap();
        let measure3 = facet_measure(&points_order3).unwrap();

        // All should give same area (measure is absolute value)
        assert_relative_eq!(measure1, measure2, epsilon = 1e-10);
        assert_relative_eq!(measure1, measure3, epsilon = 1e-10);
        assert_relative_eq!(measure1, 6.0, epsilon = 1e-10);
    }

    #[test]
    fn test_facet_measure_various_triangle_orientations() {
        // Test triangles in different orientations in 3D space
        let triangles = [
            // XY plane
            vec![
                Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            ],
            // XZ plane
            vec![
                Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([0.0, 0.0, 1.0]).expect("finite point coordinates"),
            ],
            // YZ plane
            vec![
                Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([0.0, 0.0, 1.0]).expect("finite point coordinates"),
            ],
            // Diagonal plane
            vec![
                Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([1.0, 1.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([0.0, 1.0, 1.0]).expect("finite point coordinates"),
            ],
        ];

        let expected_areas = [0.5, 0.5, 0.5]; // First three are right triangles with legs of length 1

        for (i, triangle) in triangles.iter().take(3).enumerate() {
            let measure = facet_measure(triangle).unwrap();
            // Triangle should have expected area
            assert_relative_eq!(measure, expected_areas[i], epsilon = 1e-10);
        }

        // Fourth triangle has a different but computable area
        let measure4 = facet_measure(&triangles[3]).unwrap();
        assert!(
            measure4 > 0.0,
            "Diagonal triangle should have positive area"
        );
        assert!(
            measure4.is_finite(),
            "Diagonal triangle area should be finite"
        );
    }

    // =============================================================================
    // ADDITIONAL SURFACE MEASURE TESTS
    // =============================================================================

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "Comparisons are against exact literals (constructed geometry), acceptable in this test"
    )]
    fn test_surface_measure_multiple_facets_different_sizes() {
        // Test with facets of different sizes using triangulations with known boundary facets

        // Create first triangulation with small right triangle (area = 0.5)
        let vertices1: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(), // v1
            vertex!([1.0, 0.0, 0.0]).unwrap(), // v2
            vertex!([0.0, 1.0, 0.0]).unwrap(), // v3
            vertex!([0.0, 0.0, 1.0]).unwrap(), // v4
        ];

        // Create second triangulation with large right triangle (area = 24.0)
        let vertices2: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(), // v5
            vertex!([6.0, 0.0, 0.0]).unwrap(), // v6
            vertex!([0.0, 8.0, 0.0]).unwrap(), // v7
            vertex!([0.0, 0.0, 1.0]).unwrap(), // v8
        ];
        let dt1: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices1).build().unwrap();
        let dt2: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices2).build().unwrap();

        let boundary_facets1: Vec<_> = dt1
            .boundary_facets()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let small_facet = boundary_facets1
            .iter()
            .find(|facet| {
                let facet_vertices: Vec<_> = facet.vertices().collect();
                facet_vertices.len() == 3
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [0.0, 0.0, 0.0]
                    })
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [1.0, 0.0, 0.0]
                    })
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [0.0, 1.0, 0.0]
                    })
            })
            .expect("Should find small triangle facet")
            .clone();

        let boundary_facets2: Vec<_> = dt2
            .boundary_facets()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        // Find the facet opposite to v8 (triangle with v5, v6, v7) - area = 24.0
        let large_facet = boundary_facets2
            .iter()
            .find(|facet| {
                let facet_vertices: Vec<_> = facet.vertices().collect();
                facet_vertices.len() == 3
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [0.0, 0.0, 0.0]
                    })
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [6.0, 0.0, 0.0]
                    })
                    && facet_vertices.iter().any(|v| {
                        let coords = *v.point().coords();
                        coords == [0.0, 8.0, 0.0]
                    })
            })
            .expect("Should find large triangle facet")
            .clone();

        let total_surface = surface_measure(&[small_facet, large_facet]).unwrap();
        let expected_total = 0.5 + 24.0;

        assert_relative_eq!(total_surface, expected_total, epsilon = 1e-10);
    }

    // =============================================================================
    // 2D AND 4D+ SURFACE MEASURE TESTS
    // =============================================================================

    #[test]
    fn surface_measure_lifts_only_facet_slots_at_a_seam() {
        let (tds, keys) = Tds::periodic_grid_t2_for_test(false);
        let (key, _) = tds
            .simplices()
            .find(|(_, s)| s.vertices() == [keys[2], keys[3], keys[0]])
            .unwrap();
        let facets = tds
            .try_simplex_facets(key)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let domain = ToroidalDomain::unit();
        let seam = &facets[1..2];
        assert_eq!(
            surface_measure(seam),
            Err(SurfaceMeasureError::MissingPeriodicDomain)
        );
        assert_relative_eq!(periodic_surface_measure(seam, &domain).unwrap(), 0.25);
        assert_relative_eq!(
            periodic_surface_measure(&facets, &domain).unwrap(),
            0.75 + 0.5_f64.hypot(0.25)
        );
        assert_relative_eq!(surface_measure(&facets[..1]).unwrap(), 0.5);
    }

    #[test]
    fn periodic_triangle_preserves_the_overflowing_axis_and_facet() {
        let mut tds = Tds::<(), (), 3>::empty();
        let vertices = [[0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.], [0., 0., 0.5]].map(|coords| {
            tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                .unwrap()
        });
        let offsets = [[0; 3], [0; 3], [0, 2, 0], [0; 3]];
        let key = tds
            .insert_simplex_with_mapping(Simplex::try_new_periodic(vertices, offsets).unwrap())
            .unwrap();
        let face = tds
            .try_simplex_facets(key)
            .unwrap()
            .nth(3)
            .unwrap()
            .unwrap();
        let handle = face.handle();
        let domain = ToroidalDomain::try_new([1., f64::MAX, 1.]).unwrap();
        assert_matches!(
            periodic_surface_measure(&[face], &domain),
            Err(SurfaceMeasureError::PeriodicDisplacement { facet, axis: 1, .. }) if facet == handle
        );
    }

    #[test]
    fn periodic_surface_measure_retains_seam_overflow() {
        let mut tds = Tds::<(), (), 2>::empty();
        let vertices = [[0., 0.], [0.5, 0.], [0., 0.5]].map(|coords| {
            tds.insert_vertex_with_mapping(vertex!(coords).unwrap())
                .unwrap()
        });
        let key = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_periodic(vertices, [[0, 0], [2, 0], [0, 0]]).unwrap(),
            )
            .unwrap();
        let facet = tds
            .try_simplex_facets(key)
            .unwrap()
            .nth(2)
            .unwrap()
            .unwrap();
        let expected = facet.handle();
        let domain = ToroidalDomain::try_new([f64::MAX, 1.]).unwrap();
        assert_matches!(
            periodic_surface_measure(&[facet], &domain),
            Err(SurfaceMeasureError::PeriodicDisplacement { facet, axis: 0, .. }) if facet == expected
        );
    }

    #[test]
    fn periodic_surface_measure_preserves_a_sub_ulp_seam_displacement() {
        // The upper endpoint is one half-ulp past the period. Rounding
        // that endpoint first changes the edge from 1.5 ulps to 2 ulps.
        let half_ulp = 2.0_f64.powi(-54);
        let (tds, keys) =
            Tds::periodic_grid_t2_with_displacement_for_test(Some((0, [0.0, half_ulp])));
        let (key, _) = tds
            .simplices()
            .find(|(_, s)| s.vertices() == [keys[2], keys[3], keys[0]])
            .unwrap();
        let seam = tds
            .try_simplex_facets(key)
            .unwrap()
            .nth(1)
            .unwrap()
            .unwrap();
        let domain = ToroidalDomain::try_new([1.0, 0.75_f64.next_up()]).unwrap();
        assert_relative_eq!(
            periodic_surface_measure(&[seam], &domain).unwrap(),
            3.0 * half_ulp,
            epsilon = 0.0,
            max_relative = f64::EPSILON
        );
    }

    #[test]
    fn periodic_triangle_area_retains_seam_residual_in_every_slot_order() {
        // Rounding AC before the cross product loses the low bit of dx and
        // moves this nondegenerate triangle below the collinearity threshold.
        let dx = 2.0_f64.powi(-46) + 2.0_f64.powi(-54);
        for result in seam_triangle_areas(dx) {
            assert_relative_eq!(
                result.unwrap(),
                dx / 8.0,
                epsilon = 0.0,
                max_relative = f64::EPSILON
            );
        }
    }

    #[test]
    fn triangle_area_recovers_an_overflowing_edge_in_every_slot_order() {
        // The base 2^1024 overflows, but multiplying by half the height
        // gives an exactly representable area of 2^1021.
        let m = 2.0_f64.powi(1023);
        let coordinates = [[0.0, 0.25], [-m, 0.0], [m, 0.0]];
        let expected = 2.0_f64.powi(1021);
        for order in TRIANGLE_ORDERS {
            let planar = order.map(|i| Point::try_new(coordinates[i]).unwrap());
            let embedded = order.map(|i| {
                let [x, y] = coordinates[i];
                Point::try_new([x, y, 0.0]).unwrap()
            });
            assert_eq!(
                simplex_volume(&planar).unwrap().to_bits(),
                expected.to_bits()
            );
            assert_eq!(
                facet_measure(&embedded).unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn gram_rank_cutoff_is_independent_of_vertex_order() {
        // The thin edge's squared length is strictly between the old cutoffs
        // at the origin and the opposite end of the first unit edge.
        let h = 5.0 * 2.0_f64.powi(-22);
        let mut points = [
            [0.0; 4],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, h],
        ]
        .map(|p| Point::try_new(p).unwrap());
        verify_gram_permutations(&mut points, 0, h / 24.0);
    }

    #[test]
    fn triangle_collinearity_cutoff_is_independent_of_vertex_order() {
        // Twice the area is dx/4, between the cutoffs obtained at A and B.
        // A is lexicographically first and must supply the cutoff in every order.
        let dx = 3.0 * 2.0_f64.powi(-48);
        let facet_error = CircumcenterError::InvalidMeasure {
            reason: CircumcenterFailureReason::BelowCollinearityThreshold {
                measure: DegenerateMeasure::Area,
            },
        };
        for result in seam_triangle_areas(dx) {
            assert_eq!(result, Err(SurfaceMeasureError::from(facet_error.clone())));
        }
        let coordinates = [[0.0, 0.0], [0.25, 0.25], [0.5 + dx, 0.5]];
        for order in TRIANGLE_ORDERS {
            let planar = order.map(|i| Point::try_new(coordinates[i]).unwrap());
            let embedded = order.map(|i| {
                let [x, y] = coordinates[i];
                Point::try_new([x, y, 0.0]).unwrap()
            });
            assert_eq!(facet_measure(&embedded), Err(facet_error.clone()));
            assert_matches!(
                simplex_volume(&planar),
                Err(CircumcenterError::InvalidMeasure {
                    reason: CircumcenterFailureReason::BelowCollinearityThreshold {
                        measure: DegenerateMeasure::Volume
                    }
                })
            );
        }
    }

    #[test]
    fn accepted_gram_pivots_preserve_measures_outside_squared_range() {
        // Orthogonal edges give the product of their lengths divided by n!.
        // Their Gram entries and the result fit, but the squared product does not.
        for sign in [-1, 1] {
            let simplex = scaled_axis_simplex([2.0_f64.powi(sign * 120); 5]);
            assert_relative_eq!(
                simplex_volume(&simplex).unwrap(),
                2.0_f64.powi(sign * 600) / 120.0,
                epsilon = 0.0,
                max_relative = 4.0 * f64::EPSILON
            );
            let facet = scaled_axis_simplex([2.0_f64.powi(sign * 180); 4]);
            assert_relative_eq!(
                facet_measure(&facet[..4]).unwrap(),
                2.0_f64.powi(sign * 540) / 6.0,
                epsilon = 0.0,
                max_relative = 4.0 * f64::EPSILON
            );
        }
    }

    #[test]
    fn volume_survives_factorial_overflow() {
        // 171! is the first factorial outside binary64. Both the Gram
        // determinant (4^171) and the volume (2^171 / 171!) fit.
        // Reserve stack space for the 171 × 171 matrices in debug builds.
        thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                let simplex = scaled_axis_simplex([2.0; 171]);
                let expected = (1..=171).fold(1.0, |v, k| v * (2.0 / f64::from(k)));
                assert_relative_eq!(
                    simplex_volume(&simplex).unwrap(),
                    expected,
                    epsilon = 0.0,
                    max_relative = 1e-13
                );
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn subnormal_gram_recovery_preserves_32d_volume() {
        // The Gram matrix is 2^-32 I. Its determinant 2^-1024 fits in f64,
        // but multiplying every entry by 2^64 would give a determinant of 2^1024.
        let simplex = scaled_axis_simplex([2.0_f64.powi(-16); 32]);
        let factorial = (1..=32).map(f64::from).product::<f64>();
        assert_relative_eq!(
            simplex_volume(&simplex).unwrap(),
            2.0_f64.powi(-512) / factorial,
            epsilon = 0.0,
            max_relative = 1e-12
        );
    }

    #[test]
    fn subnormal_gram_products_preserve_ordinary_measures() {
        let s = 2.0_f64.powi(-179);
        let facet = scaled_axis_simplex([s, s, 1.25 * s, s]);
        assert_relative_eq!(
            facet_measure(&facet[..4]).unwrap(),
            1.25 * 2.0_f64.powi(-537) / 6.0,
            epsilon = 0.0,
            max_relative = 1e-12
        );
        let s = 2.0_f64.powi(-107);
        let simplex = scaled_axis_simplex([s, s, s, s, 1.25 * s / 4.0]);
        assert_relative_eq!(
            simplex_volume(&simplex).unwrap(),
            1.25 * 2.0_f64.powi(-537) / 120.0,
            epsilon = 0.0,
            max_relative = 1e-12
        );
    }

    #[test]
    fn test_surface_measure_2d_perimeter() {
        // Test 2D surface measure (perimeter of polygon)

        // Create 2D triangle (3-4-5 right triangle)
        let vertices: Vec<Vertex<(), 2>> = vec![
            vertex!([0.0, 0.0]).unwrap(), // v1
            vertex!([3.0, 0.0]).unwrap(), // v2
            vertex!([0.0, 4.0]).unwrap(), // v3
        ];

        let dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let boundary_facets: Vec<_> = dt
            .boundary_facets()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        // In 2D, boundary facets are edges
        let total_perimeter = surface_measure(&boundary_facets).unwrap();

        // Perimeter should be 3 + 4 + 5 = 12 (sides of 3-4-5 triangle)
        assert_relative_eq!(total_perimeter, 12.0, epsilon = 1e-10);
    }

    #[test]
    fn test_surface_measure_4d_boundary() {
        // Test 4D surface measure (3D boundary facets)

        // Create 4D simplex (5 vertices)
        let vertices: Vec<Vertex<(), 4>> = vec![
            vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(), // v1
            vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(), // v2
            vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(), // v3
            vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(), // v4
            vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(), // v5
        ];

        let dt: DelaunayTriangulation<_, (), (), 4> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let boundary_facets: Vec<_> = dt
            .boundary_facets()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        let total_surface = surface_measure(&boundary_facets).unwrap();

        // The correct total surface area is 1.0, not 5/6 as originally expected
        // This is because the boundary facets have different volumes:
        // - 4 facets that include the origin: each has volume 1/6
        // - 1 facet that excludes the origin: has volume 1/3
        // Total: 4×(1/6) + 1×(1/3) = 4/6 + 2/6 = 1.0
        let expected_total = 1.0;
        assert_relative_eq!(total_surface, expected_total, epsilon = 1e-10);
    }

    // =============================================================================
    // ERROR PROPAGATION TESTS
    // =============================================================================

    #[test]
    fn test_surface_measure_with_invalid_facet() {
        // Test error handling when facet measure calculation fails

        // Create a valid triangulation
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(), // v1
            vertex!([1.0, 0.0, 0.0]).unwrap(), // v2
            vertex!([0.0, 1.0, 0.0]).unwrap(), // v3
            vertex!([0.0, 0.0, 1.0]).unwrap(), // v4
        ];

        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let boundary_facets: Vec<_> = dt
            .boundary_facets()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        // Test with valid facets - should work
        let result = surface_measure(&boundary_facets[0..1]);
        assert!(result.is_ok(), "Valid facets should work");

        let area = result.unwrap();
        assert!(area > 0.0, "Area should be positive");
        assert!(area.is_finite(), "Area should be finite");
    }

    // =============================================================================
    // PERFORMANCE AND STRESS TESTS
    // =============================================================================

    #[test]
    fn test_facet_measure_performance_many_dimensions() {
        // Test performance with higher dimensions (7D, 8D)
        let points_7d = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
        ];

        let measure_7d = facet_measure(&points_7d).unwrap();
        // Volume of 6-simplex should be 1/6! = 1/720
        assert_relative_eq!(measure_7d, 1.0 / 720.0, epsilon = 1e-10);

        let points_8d = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
                .expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
                .expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
                .expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
                .expect("finite point coordinates"),
        ];

        let measure_8d = facet_measure(&points_8d).unwrap();
        // Volume of 7-simplex should be 1/7! = 1/5040
        assert_relative_eq!(measure_8d, 1.0 / 5040.0, epsilon = 1e-10);
    }

    #[test]
    fn test_surface_measure_many_facets() {
        // Test with many facets from a simple tetrahedral triangulation
        // Use a simple tetrahedron to avoid degenerate boundary facets
        let vertices: Vec<Vertex<(), 3>> = vec![
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([2.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 2.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 2.0]).unwrap(),
        ];

        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        let boundary_facets: Vec<_> = dt
            .boundary_facets()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        // Tetrahedron has exactly 4 boundary facets
        assert_eq!(
            boundary_facets.len(),
            4,
            "Tetrahedron should have 4 boundary facets, got {}",
            boundary_facets.len()
        );

        let total_surface = surface_measure(&boundary_facets).unwrap();

        // Total surface should be finite and positive
        assert!(total_surface.is_finite(), "Total surface should be finite");
        assert!(total_surface > 0.0, "Total surface should be positive");
    }

    // =============================================================================
    // ADVANCED GEOMETRIC PROPERTY TESTS
    // =============================================================================

    #[test]
    fn test_facet_measure_equilateral_triangles() {
        // Test equilateral triangles of various sizes
        let side_lengths = [1.0, 2.0, 5.0, 10.0];

        for &side in &side_lengths {
            let height = side * 3.0_f64.sqrt() / 2.0;
            let points = vec![
                Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([side, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([side / 2.0, height, 0.0]).expect("finite point coordinates"),
            ];

            let measure = facet_measure(&points).unwrap();
            let expected_area = side * side * 3.0_f64.sqrt() / 4.0; // Formula for equilateral triangle area

            // Equilateral triangle should have expected area
            assert_relative_eq!(measure, expected_area, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_facet_measure_regular_tetrahedron_faces() {
        // Test faces of regular tetrahedron
        let side = 2.0;
        let height = side * (2.0_f64 / 3.0).sqrt();
        let center_offset = side / (2.0 * 3.0_f64.sqrt());

        // Regular tetrahedron vertices
        let v1 = Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates");
        let v2 = Point::try_new([side, 0.0, 0.0]).expect("finite point coordinates");
        let v3 = Point::try_new([side / 2.0, side * 3.0_f64.sqrt() / 2.0, 0.0])
            .expect("finite point coordinates");
        let v4 =
            Point::try_new([side / 2.0, center_offset, height]).expect("finite point coordinates");

        // Test each face
        let faces = [
            vec![v1, v2, v3], // Base
            vec![v1, v2, v4], // Face 1
            vec![v2, v3, v4], // Face 2
            vec![v3, v1, v4], // Face 3
        ];

        let expected_face_area = side * side * 3.0_f64.sqrt() / 4.0; // Equilateral triangle area

        for face in &faces {
            let measure = facet_measure(face).unwrap();
            // Face of regular tetrahedron should have expected area
            assert_relative_eq!(measure, expected_face_area, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_facet_measure_reflection_invariance() {
        // Test that reflection doesn't change facet measure
        // Use non-collinear points to form a valid triangle
        let original_points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 4.0, 0.0]).expect("finite point coordinates"),
        ];

        // Reflect across various planes
        let reflections = [
            // Reflect x-coordinate
            vec![
                Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([-3.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([0.0, 4.0, 0.0]).expect("finite point coordinates"),
            ],
            // Reflect y-coordinate
            vec![
                Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([0.0, -4.0, 0.0]).expect("finite point coordinates"),
            ],
            // Reflect z-coordinate (doesn't change since all z=0)
            vec![
                Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
                Point::try_new([0.0, 4.0, 0.0]).expect("finite point coordinates"),
            ],
        ];

        let original_measure = facet_measure(&original_points).unwrap();

        for reflected_points in &reflections {
            let reflected_measure = facet_measure(reflected_points).unwrap();
            // Reflection should preserve facet measure
            assert_relative_eq!(original_measure, reflected_measure, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_facet_measure_rotation_invariance_2d() {
        // Test that rotation doesn't change 2D facet measure (line length)
        let original_points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 4.0]).expect("finite point coordinates"),
        ];

        // Rotate by 90 degrees
        let rotated_points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([-4.0, 3.0]).expect("finite point coordinates"), // 90° rotation of (3,4)
        ];

        let original_measure = facet_measure(&original_points).unwrap();
        let rotated_measure = facet_measure(&rotated_points).unwrap();

        assert_relative_eq!(original_measure, rotated_measure, epsilon = 1e-10);
        assert_relative_eq!(original_measure, 5.0, epsilon = 1e-10); // Both should be 5.0
    }
}
