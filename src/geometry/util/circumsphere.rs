//! Circumsphere calculations for simplices.
//!
//! This module provides functions for computing the circumcenter and circumradius
//! of simplices in d-dimensional space.

#![forbid(unsafe_code)]

use core::{array::from_fn, fmt, hint::cold_path};
use la_stack::{BigInt, rational_dot};

use super::conversions::ValueConversionError;
#[cfg(feature = "count-calls")]
use crate::call_counts::Operation;
use crate::geometry::matrix::{
    BigRational, DEFAULT_SINGULAR_TOL, ExactF64Conversion, LaError, LaVector, Matrix, MatrixError,
    RationalMatrix, RationalVector, SingularityReason, StackMatrixDispatchError, Tolerance,
    matrix_set,
};
use crate::geometry::point::Point;
use crate::geometry::traits::coordinate::{
    CoordinateConversionError, CoordinateConversionValue, CoordinateValidationError,
};

/// Geometric measure involved in a degenerate simplex or facet calculation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DegenerateMeasure {
    /// One-dimensional length.
    Length,
    /// Two-dimensional area.
    Area,
    /// Full-dimensional volume.
    Volume,
    /// Sum of boundary facet measures.
    SurfaceArea,
}

impl fmt::Display for DegenerateMeasure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Length => f.write_str("length"),
            Self::Area => f.write_str("area"),
            Self::Volume => f.write_str("volume"),
            Self::SurfaceArea => f.write_str("surface area"),
        }
    }
}

/// Geometric degeneracy category for simplex and facet measure failures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DegenerateGeometry {
    /// Points coincide, producing zero length.
    CoincidentPoints,
    /// Points are collinear.
    CollinearPoints,
    /// Points are coplanar.
    CoplanarPoints,
    /// Points are collinear or coplanar; the Gram determinant cannot distinguish which.
    CollinearOrCoplanarPoints,
}

impl fmt::Display for DegenerateGeometry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoincidentPoints => f.write_str("coincident points"),
            Self::CollinearPoints => f.write_str("collinear points"),
            Self::CoplanarPoints => f.write_str("coplanar points"),
            Self::CollinearOrCoplanarPoints => f.write_str("collinear or coplanar points"),
        }
    }
}

/// Structured reason a geometric measure is invalid or unrepresentable.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CircumcenterFailureReason {
    /// A simplex has zero measure because its points are degenerate.
    DegenerateSimplex {
        /// Measure that collapsed to zero.
        measure: DegenerateMeasure,
        /// Geometric degeneracy category.
        degeneracy: DegenerateGeometry,
    },
    /// A facet has zero measure because its points are degenerate.
    DegenerateFacet {
        /// Measure that collapsed to zero.
        measure: DegenerateMeasure,
        /// Geometric degeneracy category.
        degeneracy: DegenerateGeometry,
    },
    /// The exact triangle measure is nonzero but within the relative cutoff.
    BelowCollinearityThreshold {
        /// Rejected measure.
        measure: DegenerateMeasure,
    },
    /// A Gram determinant was NaN or infinite.
    NonFiniteGramDeterminant,
    /// A Gram determinant was negative.
    NegativeGramDeterminant,
    /// A derived simplex measure was non-positive.
    NonPositiveSimplexMeasure {
        /// Measure that was expected to be positive.
        measure: DegenerateMeasure,
        /// Rejected measure value.
        value: CoordinateConversionValue,
    },
    /// A derived simplex or facet measure was NaN or infinite.
    NonFiniteMeasure {
        /// Measure that was expected to be finite.
        measure: DegenerateMeasure,
        /// Rejected measure value.
        value: CoordinateConversionValue,
    },
}

impl fmt::Display for CircumcenterFailureReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DegenerateSimplex {
                measure,
                degeneracy,
            } => write!(f, "degenerate simplex with zero {measure} ({degeneracy})"),
            Self::DegenerateFacet {
                measure,
                degeneracy,
            } => write!(f, "degenerate facet with zero {measure} ({degeneracy})"),
            Self::BelowCollinearityThreshold { measure } => write!(
                f,
                "nonzero {measure} within the relative collinearity threshold"
            ),
            Self::NonFiniteGramDeterminant => f.write_str("Gram determinant is non-finite"),
            Self::NegativeGramDeterminant => {
                f.write_str("Gram matrix has negative determinant (degenerate simplex)")
            }
            Self::NonPositiveSimplexMeasure { measure, value } => {
                write!(f, "degenerate simplex with {measure} ≈ {value}")
            }
            Self::NonFiniteMeasure { measure, value } => {
                write!(f, "{measure} calculation produced non-finite value {value}")
            }
        }
    }
}

/// Structured reason for array conversion failures.
#[derive(Clone, Copy, Debug, thiserror::Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum ArrayConversionFailureReason {
    /// The input length did not match the fixed-size target array.
    #[error("array length mismatch")]
    LengthMismatch,
}

/// Errors that can occur during circumcenter and simplex-measure calculations.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::CircumcenterError;
///
/// let err = CircumcenterError::EmptyPointSet;
/// std::assert_matches!(err, CircumcenterError::EmptyPointSet);
/// ```
#[derive(Clone, Debug, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum CircumcenterError {
    /// Empty point set provided.
    #[error("Empty point set")]
    EmptyPointSet,

    /// Points do not form a valid simplex.
    #[error(
        "Points do not form a valid simplex: expected {expected} points for dimension {dimension}, got {actual}"
    )]
    InvalidSimplex {
        /// Number of points provided.
        actual: usize,
        /// Number of points required by the operation (`D + 1` for a full
        /// simplex, or `D` for a codimension-one facet).
        expected: usize,
        /// Dimension.
        dimension: usize,
    },

    /// The ambient dimension is below the minimum required by the operation.
    #[error("Ambient dimension {dimension} is below the required minimum {minimum}")]
    DimensionTooSmall {
        /// Ambient dimension of the input points.
        dimension: usize,
        /// Minimum ambient dimension supported by the operation.
        minimum: usize,
    },

    /// A simplex or facet measure is degenerate, invalid, or unrepresentable.
    ///
    /// Failures from matrix factorization or vector operations are reported
    /// separately as [`Self::LinearAlgebraFailure`].
    #[error("Invalid geometric measure: {reason}")]
    InvalidMeasure {
        /// Structured reason for rejecting the geometric measure.
        reason: CircumcenterFailureReason,
    },

    /// Runtime-dispatched stack matrix dimension is unsupported.
    #[error("Unsupported stack matrix dimension {requested} (maximum supported is {max})")]
    UnsupportedMatrixDimension {
        /// Requested matrix dimension.
        requested: usize,
        /// Maximum supported matrix dimension.
        max: usize,
    },

    /// Internal matrix dispatch requested an active block whose size does not
    /// match the concrete stack matrix.
    ///
    /// Public geometry APIs surface this as a typed error rather than silently
    /// classifying structurally invalid predicate state as degenerate geometry.
    #[error(
        "Active matrix block size {active} does not match concrete matrix dimension {matrix_dimension}"
    )]
    MatrixDimensionMismatch {
        /// Requested active matrix dimension.
        active: usize,
        /// Concrete matrix dimension.
        matrix_dimension: usize,
    },

    /// Linear algebra backend operation failed.
    #[error("Linear algebra failure: {source}")]
    LinearAlgebraFailure {
        /// Typed source error from the linear algebra backend.
        #[source]
        source: LaError,
    },

    /// Matrix operation failed while building or solving a geometry helper matrix.
    #[error("Matrix error: {source}")]
    MatrixError {
        /// Typed source error from matrix operations.
        #[from]
        source: MatrixError,
    },

    /// Array conversion failed.
    #[error("Array conversion failed: {reason}")]
    ArrayConversionFailed {
        /// Structured reason for the array conversion failure.
        reason: ArrayConversionFailureReason,
    },

    /// Coordinate conversion failed while preparing predicate or measure inputs.
    #[error("Coordinate conversion error: {source}")]
    CoordinateConversion {
        /// Typed source error from coordinate conversion.
        #[from]
        source: CoordinateConversionError,
    },

    /// Coordinate validation failed while constructing the circumcenter point.
    #[error("Coordinate validation error: {source}")]
    CoordinateValidation {
        /// Typed source error from coordinate validation.
        #[from]
        source: CoordinateValidationError,
    },

    /// Scalar value conversion failed while converting dimensions or derived measures.
    #[error("Value conversion error: {source}")]
    ValueConversion {
        /// Typed source error from value conversion.
        #[source]
        source: Box<ValueConversionError>,
    },
}

impl From<ValueConversionError> for CircumcenterError {
    fn from(source: ValueConversionError) -> Self {
        Self::ValueConversion {
            source: Box::new(source),
        }
    }
}

impl From<StackMatrixDispatchError> for CircumcenterError {
    fn from(source: StackMatrixDispatchError) -> Self {
        match source {
            StackMatrixDispatchError::UnsupportedDim { k, max } => {
                Self::UnsupportedMatrixDimension { requested: k, max }
            }
            StackMatrixDispatchError::ActiveBlockDimensionMismatch { k, dim } => {
                Self::MatrixDimensionMismatch {
                    active: k,
                    matrix_dimension: dim,
                }
            }
            StackMatrixDispatchError::La { source } => Self::LinearAlgebraFailure { source },
            StackMatrixDispatchError::Matrix { source } => Self::MatrixError { source },
        }
    }
}

impl From<LaError> for CircumcenterError {
    fn from(source: LaError) -> Self {
        Self::from(StackMatrixDispatchError::from(source))
    }
}

/// Calculate the circumcenter of a set of points forming a simplex.
///
/// The circumcenter is the unique point equidistant from all points of
/// the simplex. Returns an error if the points do not form a valid simplex or
/// if the computation fails due to degeneracy or numerical issues.
///
/// Using the approach from:
///
/// Lévy, Bruno, and Yang Liu.
/// "Lp Centroidal Voronoi Tessellation and Its Applications."
/// ACM Transactions on Graphics 29, no. 4 (July 26, 2010): 119:1-119:11.
/// <https://doi.org/10.1145/1778765.1778856>.
///
/// Each edge vector `vᵢ = xᵢ − x₀` is normal to the perpendicular bisector
/// of that edge. Equidistance gives the row equation
/// `vᵢ · (C − x₀) = ‖vᵢ‖² / 2` for the circumcenter `C`.
///
/// The fast path solves `A y = b` by LU, with rows `vᵢ` and entries
/// `bᵢ = ‖vᵢ‖²`, then computes `C = x₀ + y / 2`. If forming a row or its
/// squared norm overflows, the squared norm is subnormal or zero, LU flags
/// a small pivot, the pivot product cannot establish affine rank, or
/// substitution overflows, the fallback rebuilds and solves
/// the system from the original coordinates in exact rational arithmetic.
/// The pivot threshold is the larger of the backend's absolute tolerance
/// and `sqrt(sqrt(f64::EPSILON) * max(b))`. This guards against partial as
/// well as complete loss of a squared height in the right-hand side. It is
/// a heuristic, not an error bound on the center for arbitrary simplices.
/// Above dimension eight the solve always uses the original rational inputs.
///
/// # Arguments
///
/// * `points` - A slice of points that form the simplex
///
/// # Returns
/// The circumcenter as a `Point<D>` if successful, or an error if the
/// simplex is degenerate or the linear solve fails.
///
/// # Errors
///
/// Returns an error if:
/// - The points do not form a valid simplex
/// - The linear solve fails due to degeneracy
/// - The computed center cannot be represented with finite coordinates
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{CircumcenterError, Coordinate, Point, circumcenter};
///
/// # fn main() -> Result<(), CircumcenterError> {
/// let point1 = Point::try_from([0.0, 0.0, 0.0])?;
/// let point2 = Point::try_from([1.0, 0.0, 0.0])?;
/// let point3 = Point::try_from([0.0, 1.0, 0.0])?;
/// let point4 = Point::try_from([0.0, 0.0, 1.0])?;
/// let points = vec![point1, point2, point3, point4];
/// let center = circumcenter(&points)?;
/// assert_eq!(center, Point::try_from([0.5, 0.5, 0.5])?);
/// # Ok(())
/// # }
/// ```
pub fn circumcenter<const D: usize>(points: &[Point<D>]) -> Result<Point<D>, CircumcenterError> {
    Ok(solve_circumsphere(points)?.center)
}

/// Keep the relative solution separate from the rounded absolute center.
/// A representable center can still lie more than `f64::MAX` from a vertex.
pub(crate) struct CircumsphereSolution<const D: usize> {
    pub(crate) center: Point<D>,
    offset: CircumsphereOffset<D>,
}

enum CircumsphereOffset<const D: usize> {
    Rounded(LaVector<D>),
    Subnormal { vector: LaVector<D>, radius: f64 },
    Unrepresentable(LaError),
}

impl<const D: usize> CircumsphereSolution<D> {
    /// Defer the norm so callers that need only the center do not require
    /// a representable displacement or radius.
    pub(crate) fn offset_and_radius(self) -> Result<(LaVector<D>, f64), LaError> {
        match self.offset {
            CircumsphereOffset::Rounded(vector) => Ok((vector, vector.norm()?)),
            CircumsphereOffset::Subnormal { vector, radius } => Ok((vector, radius)),
            CircumsphereOffset::Unrepresentable(error) => Err(error),
        }
    }
}

pub(crate) fn solve_circumsphere<const D: usize>(
    points: &[Point<D>],
) -> Result<CircumsphereSolution<D>, CircumcenterError> {
    // LCOV_EXCL_START
    #[cfg(debug_assertions)]
    tracing::trace!(target: "delaunay::circumsphere",
        "circumsphere::circumcenter called (points_len={}, D={})",
        points.len(),
        D
    );
    // LCOV_EXCL_STOP
    if points.is_empty() {
        return Err(CircumcenterError::EmptyPointSet);
    }

    let dim = points.len() - 1;
    if dim != D {
        return Err(CircumcenterError::InvalidSimplex {
            actual: points.len(),
            expected: D + 1,
            dimension: D,
        });
    }
    if D > 8 {
        return exact_circumcenter_from_points(points);
    }

    // Build matrix A and vector b for the linear system A * x = b.
    //
    // Here, A is D×D and b is length D, so we can solve with stack-allocated la-stack types.
    let coords_0 = points[0].coords();

    let mut a = Matrix::<D>::zero();
    let mut b_arr = [0.0f64; D];
    let mut max_squared_distance = 0.0_f64;
    for i in 0..D {
        let coords_point = points[i + 1].coords();

        // Points already prove finite coordinates. Subtraction creates new
        // values, so parse the displacement once before using it in the system.
        let difference =
            match LaVector::<D>::try_new(from_fn(|axis| coords_point[axis] - coords_0[axis])) {
                Ok(difference) => difference,
                Err(LaError::NonFinite { .. }) => return exact_circumcenter_from_points(points),
                Err(source) => return Err(source.into()),
            };
        for (j, &coordinate) in difference.as_array().iter().enumerate() {
            matrix_set(&mut a, i, j, coordinate)?;
        }

        // la-stack rejects nonfinite squared lengths. Zero and subnormal
        // lengths also need the original inputs to avoid a rounded-away row.
        match difference.norm_squared() {
            Ok(squared_distance) if squared_distance >= f64::MIN_POSITIVE => {
                b_arr[i] = squared_distance;
                max_squared_distance = max_squared_distance.max(squared_distance);
            }
            Ok(_) | Err(LaError::NonFinite { .. }) => {
                return exact_circumcenter_from_points(points);
            }
            Err(source) => return Err(source.into()),
        }
    }

    // Solve for x, then C = x0 + 1/2 * x.
    //
    // A height h can survive as a pivot while h² loses most of its bits in
    // b. For a right triangle the relative error in the recovered h² scales
    // as ε max(b) / h². Switch to the original points before this exceeds
    // √ε (roughly half the significand lost). LU compares lengths, not squares.
    let relative_cutoff = (f64::EPSILON.sqrt() * max_squared_distance).sqrt();
    let tolerance = Tolerance::try_new(DEFAULT_SINGULAR_TOL.get().max(relative_cutoff))?;
    let b_vec = LaVector::<D>::try_new(b_arr)?;
    let solution = a.lu(tolerance).and_then(|lu| {
        // Individually acceptable pivots can hide dependence in the original
        // points. Through D=3 the cutoff already implies a sufficient product
        // (see the rank bound in docs/numerical_robustness_guide.md).
        if D >= 4 {
            let pairs = i32::try_from(D / 2).expect("dimension is at most eight");
            let mut limit = f64::EPSILON.sqrt() * max_squared_distance.powi(pairs);
            if !D.is_multiple_of(2) {
                limit *= max_squared_distance.sqrt();
            }
            if lu.det()?.abs() <= limit {
                return Ok(None);
            }
        }
        lu.solve(b_vec).map(Some)
    });
    match solution {
        Ok(Some(solution)) => {
            let solution = solution.into_array();
            let center = Point::try_new(from_fn(|index| {
                0.5_f64.mul_add(solution[index], coords_0[index])
            }))?;
            let offset = LaVector::try_new(solution.map(|value| 0.5 * value))?;
            Ok(CircumsphereSolution {
                center,
                offset: CircumsphereOffset::Rounded(offset),
            })
        }
        Ok(None)
        | Err(
            LaError::Singular {
                reason: SingularityReason::Numerical { .. },
                ..
            }
            | LaError::NonFinite { .. },
        ) => {
            // A small pivot product calls for exact replay, not rejection.
            // The rational solve also recovers terms lost forming b.
            cold_path();
            // LCOV_EXCL_START
            #[cfg(debug_assertions)]
            tracing::debug!(target: "delaunay::circumsphere",
                "circumcenter<{D}>: LU could not resolve the system, retrying rationally"
            );
            // LCOV_EXCL_STOP
            exact_circumcenter_from_points(points)
        }
        Err(e) => {
            cold_path();
            Err(e.into())
        }
    }
}

/// Forms and solves the circumcenter system entirely in exact rational arithmetic.
#[cold]
fn exact_circumcenter_from_points<const D: usize>(
    points: &[Point<D>],
) -> Result<CircumsphereSolution<D>, CircumcenterError> {
    // Point construction already proves finiteness, and every finite binary64
    // coordinate has an exact rational representation.
    let reference = points[0].coords().map(|coordinate| {
        BigRational::from_float(coordinate).expect("validated Point coordinates are finite")
    });
    let others = points.iter().skip(1).map(|point| {
        point.coords().map(|coordinate| {
            BigRational::from_float(coordinate).expect("validated Point coordinates are finite")
        })
    });
    let (exact, offset) = exact_circumsphere_from_coordinates(&reference, others)?;
    let center = Point::try_new(exact.to_rounded_f64()?.into_array())?;
    let vector = match offset.to_rounded_f64() {
        Ok(vector) => vector,
        Err(error) => {
            return Ok(CircumsphereSolution {
                center,
                offset: CircumsphereOffset::Unrepresentable(error),
            });
        }
    };
    // A component can round to zero even when the combined length rounds
    // up. Only a uniformly tiny displacement needs the exact squared norm.
    if vector
        .as_array()
        .iter()
        .all(|x| x.abs() <= f64::MIN_POSITIVE)
    {
        let squared = offset.dot(&offset);
        let minimum = BigRational::from_float(f64::MIN_POSITIVE).expect("finite constant");
        if squared <= minimum.pow(2) {
            return Ok(CircumsphereSolution {
                center,
                offset: CircumsphereOffset::Subnormal {
                    vector,
                    radius: rounded_sqrt(&squared)?,
                },
            });
        }
    }
    Ok(CircumsphereSolution {
        center,
        offset: CircumsphereOffset::Rounded(vector),
    })
}

/// Round a nonnegative square root once without requiring the square to fit.
/// Express the root in units of t = 2^-1074. Above the subnormal range,
/// keep 53 significant bits and compare with the midpoint on that grid.
pub(super) fn rounded_sqrt(squared: &BigRational) -> Result<f64, LaError> {
    let numerator = squared.numer() << 2148_usize;
    let denominator = squared.denom();
    let units = (&numerator / denominator).sqrt();
    let shift = units.bits().saturating_sub(u64::from(f64::MANTISSA_DIGITS));
    let lower = units >> shift;
    let midpoint = ((&lower * 2_u32 + 1_u32).pow(2) * denominator) << (2 * shift);
    let scaled = numerator << 2_usize;
    let round_up = scaled > midpoint || (scaled == midpoint && lower.bit(0));
    let rounded = lower + u32::from(round_up);
    if shift == 0 {
        return Ok(f64::from_bits(
            u64::try_from(rounded).expect("at most 53 bits plus carry"),
        ));
    }
    // This conversion only places the significand and checks for overflow.
    BigRational::new(rounded << shift, BigInt::from(1_u32) << 1074_usize).to_rounded_f64()
}

/// Returns the exact center and its offset from the reference vertex.
/// For each edge e the offset satisfies e · offset = (e · e) / 2.
/// Keeping the offset lets periodic scans measure the radius directly and
/// preserves information lost when an absolute center rounds to binary64.
pub(crate) fn exact_circumsphere_from_coordinates<const D: usize>(
    reference: &[BigRational; D],
    others: impl Iterator<Item = [BigRational; D]>,
) -> Result<(RationalVector<D>, RationalVector<D>), LaError> {
    let half = BigRational::new(1.into(), 2.into());
    let mut matrix = RationalMatrix::<D>::zero();
    let mut rhs = [const { BigRational::ZERO }; D];

    for (row, coordinates) in others.enumerate() {
        for (column, origin) in reference.iter().enumerate() {
            matrix.set(row, column, &coordinates[column] - origin)?;
        }
        let edge = &matrix.as_rows()[row];
        rhs[row] = rational_dot(edge, edge)? * &half;
    }

    let offset = matrix.solve(&RationalVector::try_new(rhs)?)?;
    let center = RationalVector::<D>::try_from_fn(|i| &reference[i] + &offset.as_array()[i])?;
    Ok((center, offset))
}

/// Calculate the circumradius of a set of points forming a simplex.
///
/// The circumradius is the distance from the circumcenter to any point of the simplex.
///
/// # Arguments
///
/// * `points` - A slice of points that form the simplex
///
/// # Returns
/// The finite circumradius in coordinate units if successful, or an error if
/// the center or radius computation fails.
///
/// # Errors
///
/// Propagates the solve errors documented for [`circumcenter`].
/// Even when the center is finite, an unrepresentable center-to-vertex
/// displacement or norm returns [`CircumcenterError::LinearAlgebraFailure`]
/// with the underlying [`LaError`].
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{CircumcenterError, Coordinate, Point, circumradius};
/// use approx::assert_relative_eq;
///
/// # fn main() -> Result<(), CircumcenterError> {
/// let point1 = Point::try_from([0.0, 0.0, 0.0])?;
/// let point2 = Point::try_from([1.0, 0.0, 0.0])?;
/// let point3 = Point::try_from([0.0, 1.0, 0.0])?;
/// let point4 = Point::try_from([0.0, 0.0, 1.0])?;
/// let points = vec![point1, point2, point3, point4];
/// let radius = circumradius(&points)?;
/// let expected_radius = (3.0_f64.sqrt() / 2.0);
/// assert_relative_eq!(radius, expected_radius, epsilon = 1e-9);
/// # Ok(())
/// # }
/// ```
#[expect(
    clippy::inline_always,
    reason = "measured 2D and 4D circumradius calls benefit from inlining"
)]
#[inline(always)]
pub fn circumradius<const D: usize>(points: &[Point<D>]) -> Result<f64, CircumcenterError> {
    #[cfg(feature = "count-calls")]
    Operation::Circumradius.record(Some(D));
    let (_, radius) = solve_circumsphere(points)?.offset_and_radius()?;
    Ok(radius)
}

/// Calculate the circumradius given a precomputed circumcenter.
///
/// This measures the distance from the supplied center to `points[0]` and
/// accepts any nonempty slice. The caller must supply the correct center.
/// This function does not check simplex arity, nondegeneracy, or equidistance
/// from the remaining points.
///
/// Prefer [`circumradius`] when a large translation can round the center
/// onto a vertex. It measures the offset before adding the first vertex.
///
/// # Arguments
///
/// * `points` - A nonempty slice whose first point supplies the radius measurement
/// * `circumcenter` - The precomputed circumcenter
///
/// # Returns
/// The finite non-negative `f64` distance in coordinate units. The result is
/// zero when the first point equals the supplied center.
///
/// # Errors
///
/// Returns an error if:
/// - [`CircumcenterError::EmptyPointSet`] if the points slice is empty.
/// - [`CircumcenterError::LinearAlgebraFailure`] if a displacement or its norm
///   is not representable, preserving the underlying [`LaError`].
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{
///     CircumcenterError, Coordinate, Point, circumcenter, circumradius_with_center,
/// };
/// use approx::assert_relative_eq;
///
/// # fn main() -> Result<(), CircumcenterError> {
/// let point1 = Point::try_from([0.0, 0.0, 0.0])?;
/// let point2 = Point::try_from([1.0, 0.0, 0.0])?;
/// let point3 = Point::try_from([0.0, 1.0, 0.0])?;
/// let point4 = Point::try_from([0.0, 0.0, 1.0])?;
/// let points = vec![point1, point2, point3, point4];
/// let center = circumcenter(&points)?;
/// let radius = circumradius_with_center(&points, &center)?;
/// let expected_radius = (3.0_f64.sqrt() / 2.0);
/// assert_relative_eq!(radius, expected_radius, epsilon = 1e-9);
/// # Ok(())
/// # }
/// ```
pub fn circumradius_with_center<const D: usize>(
    points: &[Point<D>],
    circumcenter: &Point<D>,
) -> Result<f64, CircumcenterError> {
    if points.is_empty() {
        return Err(CircumcenterError::EmptyPointSet);
    }

    let point_coords = points[0].coords();
    let circumcenter_coords = circumcenter.coords();

    // The distance may be finite even when its square is unrepresentable.
    let mut diff_coords = [0.0; D];
    for i in 0..D {
        diff_coords[i] = circumcenter_coords[i] - point_coords[i];
    }
    Ok(LaVector::try_new(diff_coords)?.norm()?)
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use approx::assert_relative_eq;
    use la_stack::UnrepresentableReason;

    use super::*;
    use crate::geometry::predicates::{InSphere, insphere_distance};
    use crate::geometry::util::conversions::{ValueConversionFailureReason, safe_usize_to_scalar};

    #[test]
    fn rounded_sqrt_breaks_exact_midpoint_ties_to_even() {
        for lower in [
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE.next_down(),
            f64::MIN_POSITIVE,
            1.0,
            1.0_f64.next_up(),
            2.0_f64.powi(601),
            f64::MAX.next_down(),
        ] {
            let upper = lower.next_up();
            let midpoint = (BigRational::from_float(lower).unwrap()
                + BigRational::from_float(upper).unwrap())
                / BigInt::from(2_u32);
            let expected = if lower.to_bits().is_multiple_of(2) {
                lower
            } else {
                upper
            };
            assert_eq!(
                rounded_sqrt(&midpoint.pow(2)).unwrap().to_bits(),
                expected.to_bits(),
                "lower endpoint {lower:e}"
            );
        }
    }

    #[test]
    fn translated_circumsphere_preserves_offset_and_inside_query() {
        for origin in [0.0, 2.0_f64.powi(53)] {
            let point = |x, y| Point::try_new([origin + x, origin + y]).unwrap();
            let triangle = |leg| [point(0.0, 0.0), point(leg, 0.0), point(0.0, leg)];
            // The center is (1, 1) relative to the first vertex. At 2^53 both
            // absolute coordinates round back to that vertex.
            assert_relative_eq!(circumradius(&triangle(2.0)).unwrap(), 2.0_f64.sqrt());
            // 31^2 + 33^2 < 2 * 33^2, well outside the tolerance band.
            assert_eq!(
                insphere_distance(&triangle(66.0), point(64.0, 66.0)).unwrap(),
                InSphere::INSIDE
            );
        }
    }

    #[test]
    fn circumradius_subnormal_midpoint_preserves_offset_norm() {
        // All center components round to zero. The true radius in units
        // of the least subnormal is sqrt(D) / 2, which rounds to one.
        fn check<const D: usize>() {
            let points: Vec<_> = (0..=D)
                .map(|i| {
                    Point::try_new(from_fn(
                        |j| if i == j + 1 { f64::from_bits(1) } else { 0.0 },
                    ))
                    .unwrap()
                })
                .collect();
            assert_eq!(
                circumcenter(&points).unwrap(),
                Point::try_new([0.; D]).unwrap()
            );
            assert_eq!(circumradius(&points).unwrap().to_bits(), 1);
        }
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
    }

    #[test]
    fn circumradius_is_normal_when_tiny_components_combine() {
        // The 3-4-5 triangle has radius 5u, even though its center
        // components are at or below the smallest normal value, 4u.
        let u = f64::MIN_POSITIVE / 4.0;
        let points = [[0.0, 0.0], [6.0 * u, 0.0], [0.0, 8.0 * u]]
            .map(|coords| Point::try_new(coords).unwrap());
        assert_eq!(
            circumradius(&points).unwrap().to_bits(),
            (5.0 * u).to_bits()
        );
    }

    #[test]
    fn circumradius_subnormal_midpoint_rounds_ties_to_even() {
        // Scaled 3-4-5 triangles have radii exactly 2.5t and 7.5t.
        for (scale, expected) in [(1, 2), (3, 8)] {
            let points = [
                [0., 0.],
                [f64::from_bits(3 * scale), 0.],
                [0., f64::from_bits(4 * scale)],
            ]
            .map(|coords| Point::try_new(coords).unwrap());
            assert_eq!(circumradius(&points).unwrap().to_bits(), expected);
        }
    }

    #[test]
    fn exact_fallback_preserves_offset_when_absolute_center_rounds() {
        let origin = 2.0_f64.powi(53);
        let point = |x, y| Point::try_new([origin + x, y]).unwrap();
        // Squaring the short leg underflows. The exact center of this right
        // triangle is the hypotenuse midpoint, 33 units from the origin in x.
        let points = [point(0.0, 0.0), point(66.0, 0.0), point(0.0, 1.0e-200)];
        assert_eq!(points[2].coords()[1].powi(2), 0.0);
        assert_eq!(circumcenter(&points).unwrap(), point(32.0, 5.0e-201));
        assert_relative_eq!(circumradius(&points).unwrap(), 33.0);
        // Using the rounded center would put this point on the boundary.
        assert_eq!(
            insphere_distance(&points, point(64.0, 0.0)).unwrap(),
            InSphere::INSIDE
        );
    }

    #[test]
    fn exact_center_can_be_finite_when_its_offset_is_unrepresentable() {
        let x = 1.6e308;
        let points = [
            Point::try_new([-x, 0.0]).unwrap(),
            Point::try_new([-x / 2.0, x]).unwrap(),
            Point::try_new([-x / 2.0, -x]).unwrap(),
        ];
        // Symmetry gives y = 0. Equating squared distances gives x/4 for
        // the center coordinate, so the first displacement is 5x/4.
        assert_eq!(
            circumcenter(&points).unwrap(),
            Point::try_new([x / 4.0, 0.0]).unwrap()
        );
        assert_matches!(
            circumradius(&points),
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::Unrepresentable {
                    index: Some(0),
                    reason: UnrepresentableReason::NotFinite,
                    ..
                },
            })
        );
    }

    /// Known lengths exercise the geometry boundary independently of the backend norm.
    fn assert_stable_radius<const D: usize>() {
        let origin = Point::try_new([0.0; D]).unwrap();
        for scale in [1.0e-200, 1.0, 1.0e200] {
            let mut coords = [0.0; D];
            coords[0] = -3.0 * scale;
            coords[1] = 4.0 * scale;
            let point = Point::try_new(coords).unwrap();
            let radius = circumradius_with_center(&[point], &origin).unwrap();
            assert_relative_eq!(radius / scale, 5.0, max_relative = 1e-14);
        }
        for (large, small) in [
            (1.0e200, 1.0e-200),
            (f64::MIN_POSITIVE / 2.0, 0.0),
            (f64::MAX, 0.0),
        ] {
            let mut coords = [small; D];
            coords[0] = large;
            let point = Point::try_new(coords).unwrap();
            let radius = circumradius_with_center(&[point], &origin).unwrap();
            assert_relative_eq!(radius / large, 1.0, max_relative = 1e-14);
        }
        assert_relative_eq!(circumradius_with_center(&[origin], &origin).unwrap(), 0.0);

        // Orthogonal equal axes have center (scale/2, ..., scale/2), including
        // when relative squares underflow or overflow in the fast system.
        for scale in [1.0e-200, 1.0, 1.0e200] {
            let mut simplex = vec![origin];
            for axis in 0..D {
                let mut coords = [0.0; D];
                coords[axis] = scale;
                simplex.push(Point::try_new(coords).unwrap());
            }
            let center = circumcenter(&simplex).unwrap();
            for coordinate in center.coords() {
                assert_relative_eq!(coordinate / scale, 0.5, max_relative = 1e-14);
            }
            let expected = safe_usize_to_scalar(D).unwrap().sqrt() / 2.0;
            assert_relative_eq!(
                circumradius(&simplex).unwrap() / scale,
                expected,
                max_relative = 1e-14
            );
        }
    }

    /// Exact equal squared distances certify the cold-path solve independently
    /// of the matrix backend, including cancellation of enormous relative offsets.
    fn assert_rational_circumcenter_round_trip<const D: usize>() {
        for (origin, opposite, expected) in [(1.25, -0.75, 0.25), (-1.0e308, 1.0e308, 0.0)] {
            let mut points = vec![Point::try_new([origin; D]).unwrap()];
            for axis in 0..D {
                let mut coords = [origin; D];
                coords[axis] = opposite;
                points.push(Point::try_new(coords).unwrap());
            }
            points.swap(1, D);
            let solution = exact_circumcenter_from_points(&points).unwrap();
            let center = *solution.center.coords();
            for coordinate in center {
                assert_relative_eq!(coordinate, expected);
            }
            let squared_distances: Vec<_> = points
                .iter()
                .map(|point| {
                    point
                        .coords()
                        .iter()
                        .zip(center)
                        .map(|(&coordinate, center)| {
                            let delta = BigRational::from_float(coordinate).unwrap()
                                - BigRational::from_float(center).unwrap();
                            &delta * &delta
                        })
                        .sum::<BigRational>()
                })
                .collect();
            assert!(
                squared_distances
                    .iter()
                    .all(|distance| *distance == squared_distances[0])
            );
            if origin.abs() > 1.0e300 {
                let public_center = circumcenter(&points).unwrap();
                for coordinate in public_center.coords() {
                    assert_relative_eq!(*coordinate, expected);
                }
            }
        }
    }

    /// Orthogonal extra edges keep the first two bisector equations unchanged.
    fn check_circumcenter_recovery<const D: usize>(triangle: [[f64; 2]; 3], expected: [f64; 2]) {
        let width = triangle[1][0];
        let mut points = triangle
            .map(|xy| {
                let mut coords = [0.0; D];
                coords[..2].copy_from_slice(&xy);
                Point::try_new(coords).unwrap()
            })
            .to_vec();
        for axis in 2..D {
            let mut coords = *points[0].coords();
            coords[axis] = width;
            points.push(Point::try_new(coords).unwrap());
        }
        // Every choice of anchor and both vertex orders must agree.
        for _ in 0..3 {
            for _ in 0..2 {
                let center = circumcenter(&points).unwrap();
                let mut oracle = [width / 2.0; D];
                oracle[..2].copy_from_slice(&expected);
                assert_eq!(center.coords().map(f64::to_bits), oracle.map(f64::to_bits));
                points.swap(1, 2);
            }
            points[..3].rotate_left(1);
        }
    }

    macro_rules! rational_circumcenter_test {
        ($dimension:literal) => {
            pastey::paste! {
                #[test]
                fn [<rational_circumcenter_round_trip_ $dimension d>]() {
                    assert_rational_circumcenter_round_trip::<$dimension>();
                }
                #[test]
                fn [<stable_radius_ $dimension d>]() {
                    assert_stable_radius::<$dimension>();
                }
                #[test]
                fn [<circumcenter_recovers_partial_square_ $dimension d>]() {
                    // Width² + 25 rounds to width² + 32. The hypotenuse
                    // midpoint still has y = -1/2 for every anchor.
                    let w = 2.0_f64.powi(28);
                    check_circumcenter_recovery::<$dimension>(
                        [[0.0, -3.0], [w, -3.0], [w, 2.0]],
                        [w / 2.0, -0.5],
                    );
                }
                #[test]
                fn [<circumcenter_recovers_lu_overflow_ $dimension d>]() {
                    // Both squared lengths fit, but adding them during
                    // substitution overflows. The bisectors give y = 9b/4.
                    let b = 1.5 * 2.0_f64.powi(511);
                    check_circumcenter_recovery::<$dimension>(
                        [[0.0, 0.0], [b, 0.0], [-b, b / 2.0]],
                        [b / 2.0, 2.25 * b],
                    );
                }
            }
        };
    }

    rational_circumcenter_test!(2);
    rational_circumcenter_test!(3);
    rational_circumcenter_test!(4);
    rational_circumcenter_test!(5);
    rational_circumcenter_test!(6);

    #[test]
    fn rational_circumcenter_reports_unrepresentable_coordinate() {
        let points = [
            Point::try_new([0.0, 0.0]).unwrap(),
            Point::try_new([1.0, 0.0]).unwrap(),
            Point::try_new([0.5, f64::from_bits(1)]).unwrap(),
        ];
        assert_matches!(
            circumcenter(&points),
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::Unrepresentable {
                    index: Some(1),
                    reason: UnrepresentableReason::NotFinite,
                    ..
                },
            })
        );
    }

    #[test]
    fn circumcenter_error_display_names_variants() {
        let empty_error = CircumcenterError::EmptyPointSet;
        let display = format!("{empty_error}");
        assert!(display.contains("Empty point set"));

        let simplex_error = CircumcenterError::InvalidSimplex {
            actual: 2,
            expected: 3,
            dimension: 2,
        };
        let display = format!("{simplex_error}");
        assert!(display.contains("Points do not form a valid simplex"));
    }

    #[test]
    fn degenerate_measure_display_names_all_variants() {
        assert_eq!(DegenerateMeasure::Length.to_string(), "length");
        assert_eq!(DegenerateMeasure::Area.to_string(), "area");
        assert_eq!(DegenerateMeasure::Volume.to_string(), "volume");
        assert_eq!(DegenerateMeasure::SurfaceArea.to_string(), "surface area");
    }

    #[test]
    fn degenerate_geometry_display_names_all_variants() {
        assert_eq!(
            DegenerateGeometry::CoincidentPoints.to_string(),
            "coincident points"
        );
        assert_eq!(
            DegenerateGeometry::CollinearPoints.to_string(),
            "collinear points"
        );
        assert_eq!(
            DegenerateGeometry::CoplanarPoints.to_string(),
            "coplanar points"
        );
        assert_eq!(
            DegenerateGeometry::CollinearOrCoplanarPoints.to_string(),
            "collinear or coplanar points"
        );
    }

    #[test]
    fn circumcenter_failure_reason_display_preserves_typed_payloads() {
        let degenerate_simplex = CircumcenterFailureReason::DegenerateSimplex {
            measure: DegenerateMeasure::Volume,
            degeneracy: DegenerateGeometry::CoplanarPoints,
        };
        assert_eq!(
            degenerate_simplex.to_string(),
            "degenerate simplex with zero volume (coplanar points)"
        );

        let degenerate_facet = CircumcenterFailureReason::DegenerateFacet {
            measure: DegenerateMeasure::Length,
            degeneracy: DegenerateGeometry::CoincidentPoints,
        };
        assert_eq!(
            degenerate_facet.to_string(),
            "degenerate facet with zero length (coincident points)"
        );

        assert_eq!(
            CircumcenterFailureReason::NonFiniteGramDeterminant.to_string(),
            "Gram determinant is non-finite"
        );
        assert_eq!(
            CircumcenterFailureReason::NegativeGramDeterminant.to_string(),
            "Gram matrix has negative determinant (degenerate simplex)"
        );
        assert_eq!(
            CircumcenterFailureReason::NonPositiveSimplexMeasure {
                measure: DegenerateMeasure::SurfaceArea,
                value: CoordinateConversionValue::from_f64(0.0),
            }
            .to_string(),
            "degenerate simplex with surface area ≈ 0.0"
        );
        assert_eq!(
            CircumcenterFailureReason::NonFiniteMeasure {
                measure: DegenerateMeasure::Volume,
                value: CoordinateConversionValue::from_f64(f64::INFINITY),
            }
            .to_string(),
            "volume calculation produced non-finite value inf"
        );
    }

    #[test]
    fn circumcenter_error_conversions_preserve_typed_payloads() {
        let value_error = ValueConversionError::ConversionFailed {
            value: CoordinateConversionValue::from_usize(4),
            from_type: "usize",
            to_type: "f64",
            reason: ValueConversionFailureReason::TargetTypeRejected,
        };
        assert_matches!(
            CircumcenterError::from(value_error),
            CircumcenterError::ValueConversion { source }
                if matches!(
                    *source,
                    ValueConversionError::ConversionFailed {
                        value: CoordinateConversionValue::UnsignedInteger(4),
                        from_type: "usize",
                        to_type: "f64",
                        reason: ValueConversionFailureReason::TargetTypeRejected,
                    }
                )
        );

        assert_eq!(
            CircumcenterError::from(StackMatrixDispatchError::ActiveBlockDimensionMismatch {
                k: 4,
                dim: 3,
            }),
            CircumcenterError::MatrixDimensionMismatch {
                active: 4,
                matrix_dimension: 3,
            }
        );
    }

    #[test]
    fn predicates_circumcenter() {
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];
        let center = circumcenter(&points).unwrap();

        assert_eq!(
            center,
            Point::try_new([0.5, 0.5, 0.5]).expect("finite point coordinates")
        );
    }

    #[test]
    fn predicates_circumcenter_fail() {
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
        ];
        let center = circumcenter(&points);

        assert_eq!(
            center,
            Err(CircumcenterError::InvalidSimplex {
                actual: 3,
                expected: 4,
                dimension: 3,
            })
        );
    }

    #[test]
    fn predicates_circumradius() {
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];
        let radius = circumradius(&points).unwrap();
        let expected_radius: f64 = 3.0_f64.sqrt() / 2.0;

        assert_relative_eq!(radius, expected_radius, epsilon = 1e-9);
    }

    #[test]
    fn circumradius_rejects_unrepresentable_finite_tetrahedron_radius() {
        let magnitude = 1.1e308;
        let points = vec![
            Point::try_new([-magnitude, -magnitude, -magnitude]).expect("finite point coordinates"),
            Point::try_new([magnitude, -magnitude, -magnitude]).expect("finite point coordinates"),
            Point::try_new([-magnitude, magnitude, -magnitude]).expect("finite point coordinates"),
            Point::try_new([-magnitude, -magnitude, magnitude]).expect("finite point coordinates"),
        ];

        assert_matches!(
            circumradius(&points),
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::NonFinite { .. },
            })
        );
    }

    #[test]
    fn predicates_circumcenter_2d() {
        let points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 2.0]).expect("finite point coordinates"),
        ];
        let center = circumcenter(&points).unwrap();

        // For this triangle, circumcenter should be at (1.0, 0.75)
        assert_relative_eq!(center.coords()[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(center.coords()[1], 0.75, epsilon = 1e-10);
    }

    #[test]
    fn test_circumradius_with_center_empty_point_set() {
        // Hits the `points.is_empty()` early-return branch in
        // `circumradius_with_center` (previously only exercised by
        // `circumcenter`).
        let points: Vec<Point<3>> = Vec::new();
        let center = Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates");
        match circumradius_with_center(&points, &center) {
            Err(CircumcenterError::EmptyPointSet) => {}
            other => panic!("expected EmptyPointSet, got {other:?}"),
        }
    }

    #[test]
    fn predicates_circumradius_2d() {
        let points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0]).expect("finite point coordinates"),
        ];
        let radius = circumradius(&points).unwrap();

        // For a right triangle with legs of length 1, circumradius is sqrt(2)/2
        let expected_radius = 2.0_f64.sqrt() / 2.0;
        assert_relative_eq!(radius, expected_radius, epsilon = 1e-10);
    }

    #[test]
    fn predicates_circumradius_with_center() {
        // Test the circumradius_with_center function
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];

        let center = circumcenter(&points).unwrap();
        let radius_with_center = circumradius_with_center(&points, &center);
        let radius_direct = circumradius(&points).unwrap();

        assert_relative_eq!(radius_with_center.unwrap(), radius_direct, epsilon = 1e-10);
    }

    #[test]
    fn test_circumcenter_regular_simplex_3d() {
        // Test with a regular tetrahedron - use simpler vertices
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.5, 3.0_f64.sqrt() / 2.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.5, 3.0_f64.sqrt() / 6.0, (2.0 / 3.0_f64).sqrt()])
                .expect("finite point coordinates"),
        ];
        let center = circumcenter(&points).unwrap();

        // For this tetrahedron, verify circumcenter exists and is finite
        let center_coords = center.coords();
        for coord in center_coords {
            assert!(
                coord.is_finite(),
                "Circumcenter coordinates should be finite"
            );
        }

        // Verify all points are equidistant from circumcenter
        let mut distances = points.iter().map(|p| {
            let p_coords = *p.coords();
            let diff = [
                p_coords[0] - center_coords[0],
                p_coords[1] - center_coords[1],
                p_coords[2] - center_coords[2],
            ];
            LaVector::try_new(diff).unwrap().norm().unwrap()
        });

        // All distances should be equal
        let first_distance = distances.next().expect("fixture has vertices");
        for distance in distances {
            assert_relative_eq!(first_distance, distance, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_circumcenter_regular_simplex_4d() {
        // Test 4D simplex - use orthonormal basis plus origin
        let points: Vec<Point<4>> = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];
        let center = circumcenter(&points).unwrap();

        // For this symmetric configuration, circumcenter should be at equal coordinates
        let center_coords = center.coords();
        for &coord in center_coords {
            assert!(
                coord.is_finite(),
                "Circumcenter coordinates should be finite"
            );
            // Should be around 0.5 for this configuration
            assert_relative_eq!(coord, 0.5, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_circumcenter_right_triangle_2d() {
        // Test with right triangle - circumcenter should be at hypotenuse midpoint
        let points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([4.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 3.0]).expect("finite point coordinates"),
        ];
        let center = circumcenter(&points).unwrap();

        // For right triangle, circumcenter is at midpoint of hypotenuse
        let center_coords = center.coords();
        assert_relative_eq!(center_coords[0], 2.0, epsilon = 1e-10);
        assert_relative_eq!(center_coords[1], 1.5, epsilon = 1e-10);
    }

    #[test]
    fn test_circumcenter_scaled_simplex() {
        // Test that scaling preserves circumcenter properties
        let scale = 10.0;
        let points = vec![
            Point::try_new([0.0 * scale, 0.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
            Point::try_new([1.0 * scale, 0.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
            Point::try_new([0.0 * scale, 1.0 * scale, 0.0 * scale])
                .expect("finite point coordinates"),
            Point::try_new([0.0 * scale, 0.0 * scale, 1.0 * scale])
                .expect("finite point coordinates"),
        ];
        let center = circumcenter(&points).unwrap();

        // Scaled simplex should have scaled circumcenter
        let expected_center = Point::try_new([0.5 * scale, 0.5 * scale, 0.5 * scale])
            .expect("finite point coordinates");
        let center_coords = center.coords();
        let expected_coords = expected_center.coords();

        for i in 0..3 {
            assert_relative_eq!(center_coords[i], expected_coords[i], epsilon = 1e-9);
        }
    }

    #[test]
    fn test_circumcenter_translated_simplex() {
        // Test that translation preserves relative circumcenter position
        let translation = [10.0, 20.0, 30.0];
        let points = vec![
            Point::try_new([
                0.0 + translation[0],
                0.0 + translation[1],
                0.0 + translation[2],
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                1.0 + translation[0],
                0.0 + translation[1],
                0.0 + translation[2],
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                0.0 + translation[0],
                1.0 + translation[1],
                0.0 + translation[2],
            ])
            .expect("finite point coordinates"),
            Point::try_new([
                0.0 + translation[0],
                0.0 + translation[1],
                1.0 + translation[2],
            ])
            .expect("finite point coordinates"),
        ];
        let center = circumcenter(&points).unwrap();

        // Get the circumcenter of the untranslated simplex for comparison
        let untranslated_points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];
        let untranslated_center = circumcenter(&untranslated_points).unwrap();

        // Translated circumcenter should be untranslated circumcenter + translation
        let center_coords = center.coords();
        let untranslated_coords = untranslated_center.coords();

        for i in 0..3 {
            assert_relative_eq!(
                center_coords[i],
                untranslated_coords[i] + translation[i],
                epsilon = 1e-9
            );
        }

        // Also verify the expected absolute values for this specific tetrahedron
        let expected = [10.5, 20.5, 30.5];
        for i in 0..3 {
            assert_relative_eq!(center_coords[i], expected[i], epsilon = 1e-9);
        }
    }

    #[test]
    fn test_circumcenter_nearly_degenerate_simplex() {
        // The two independent off-axis displacements give nonzero volume.
        let eps = 1e-3;
        let points: Vec<Point<3>> = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.5, eps, 0.0]).expect("finite point coordinates"), // Slightly off the line
            Point::try_new([0.5, 0.0, eps]).expect("finite point coordinates"), // Slightly off the plane
        ];

        let center = circumcenter(&points)
            .expect("finite non-degenerate tetrahedron must have a circumcenter");
        // The base edge gives x = 1/2. Equating squared distances to the
        // origin and either off-axis vertex gives 2*eps*y = eps² - 1/4,
        // with z = y by symmetry.
        let off_axis = eps.mul_add(eps, -0.25) / (2.0 * eps);
        for (&actual, expected) in center.coords().iter().zip([0.5, off_axis, off_axis]) {
            assert_relative_eq!(actual, expected, epsilon = 0.0, max_relative = 1e-14);
        }
    }

    #[test]
    fn test_circumcenter_wrong_dimension() {
        // Test with 2 points for 3D (need 4 points for 3D circumcenter)
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
        ];
        let result = circumcenter(&points);

        assert!(result.is_err());
        match result.unwrap_err() {
            CircumcenterError::InvalidSimplex {
                actual,
                expected,
                dimension,
            } => {
                assert_eq!(actual, 2);
                assert_eq!(expected, 4); // D + 1 where D = 3
                assert_eq!(dimension, 3);
            }
            other => panic!("Expected InvalidSimplex error, got: {other:?}"),
        }
    }

    #[test]
    fn test_circumcenter_equilateral_triangle_properties() {
        // Test that circumcenter has expected properties for equilateral triangle
        let side_length = 2.0;
        let height = side_length * 3.0_f64.sqrt() / 2.0;

        let points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([side_length, 0.0]).expect("finite point coordinates"),
            Point::try_new([side_length / 2.0, height]).expect("finite point coordinates"),
        ];

        let center = circumcenter(&points).unwrap();
        let center_coords = center.coords();

        // For equilateral triangle, circumcenter should be at centroid
        let expected_x = side_length / 2.0;
        let expected_y = height / 3.0;

        assert_relative_eq!(center_coords[0], expected_x, epsilon = 1e-10);
        assert_relative_eq!(center_coords[1], expected_y, epsilon = 1e-10);

        // Verify all vertices are equidistant from circumcenter
        let mut distances = points.iter().map(|p| {
            let p_coords = *p.coords();
            let diff = [
                p_coords[0] - center_coords[0],
                p_coords[1] - center_coords[1],
            ];
            LaVector::try_new(diff).unwrap().norm().unwrap()
        });

        // All distances should be equal
        let first_distance = distances.next().expect("fixture has vertices");
        for distance in distances {
            assert_relative_eq!(first_distance, distance, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_circumcenter_numerical_stability() {
        // A small translated right triangle has a known hypotenuse midpoint.
        let points: Vec<Point<2>> = vec![
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.000_000_1, 0.0]).expect("finite point coordinates"), // Very close to first point
            Point::try_new([1.000_000_1, 0.000_000_1]).expect("finite point coordinates"), // Forms very thin triangle
        ];

        let center = circumcenter(&points)
            .expect("finite non-degenerate right triangle must have a circumcenter");
        for (&actual, expected) in center.coords().iter().zip([1.000_000_05, 5e-8]) {
            assert_relative_eq!(actual, expected, epsilon = 0.0, max_relative = 1e-14);
        }
    }

    #[test]
    fn test_circumcenter_1d_case() {
        // Test 1D case (2 points)
        let points = vec![
            Point::try_new([0.0]).expect("finite point coordinates"),
            Point::try_new([2.0]).expect("finite point coordinates"),
        ];

        let center = circumcenter(&points).unwrap();
        let center_coords = center.coords();

        // 1D circumcenter should be at midpoint
        assert_relative_eq!(center_coords[0], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_circumcenter_high_dimension() {
        // Test higher dimensional case (5D)
        let points: Vec<Point<5>> = vec![
            Point::try_new([0.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 0.0, 0.0, 1.0]).expect("finite point coordinates"),
        ];

        let result = circumcenter(&points);
        assert!(result.is_ok(), "5D circumcenter should work");

        let center = result.unwrap();
        let center_coords = center.coords();

        // Verify circumcenter has finite coordinates
        for coord in center_coords {
            assert!(
                coord.is_finite(),
                "Circumcenter coordinates should be finite"
            );
        }

        // For this configuration, all points are equidistant from circumcenter
        // Verify all points are at same distance from circumcenter
        let mut distances = points.iter().map(|p| {
            let p_coords = *p.coords();
            let diff = [
                p_coords[0] - center_coords[0],
                p_coords[1] - center_coords[1],
                p_coords[2] - center_coords[2],
                p_coords[3] - center_coords[3],
                p_coords[4] - center_coords[4],
            ];
            LaVector::try_new(diff).unwrap().norm().unwrap()
        });

        // All distances should be equal
        let first_distance = distances.next().expect("fixture has vertices");
        for distance in distances {
            assert_relative_eq!(first_distance, distance, epsilon = 1e-9);
        }
    }

    #[test]
    fn predicates_circumcenter_precise_values() {
        // Test with precisely known circumcenter values
        // Using a simplex where we can calculate the circumcenter analytically
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([6.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 8.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 0.0, 10.0]).expect("finite point coordinates"),
        ];

        let center = circumcenter(&points).unwrap();
        let center_coords = center.coords();

        // For this configuration, circumcenter should be at (3, 4, 5)
        assert_relative_eq!(center_coords[0], 3.0, epsilon = 1e-10);
        assert_relative_eq!(center_coords[1], 4.0, epsilon = 1e-10);
        assert_relative_eq!(center_coords[2], 5.0, epsilon = 1e-10);
    }

    #[test]
    fn test_circumcenter_empty_point_set() {
        let empty_points: Vec<Point<3>> = vec![];
        let result = circumcenter(&empty_points);

        assert_matches!(result, Err(CircumcenterError::EmptyPointSet));
    }

    #[test]
    fn test_circumcenter_invalid_simplex() {
        // Test wrong number of points for dimension
        let points_2d = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            // Missing third point for 2D circumcenter
        ];

        let result = circumcenter(&points_2d);
        assert_eq!(
            result,
            Err(CircumcenterError::InvalidSimplex {
                actual: 2,
                expected: 3,
                dimension: 2,
            })
        );

        // Test too many points
        let points_extra = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0]).expect("finite point coordinates"),
            Point::try_new([0.5, 0.5]).expect("finite point coordinates"), // Extra point for 2D
        ];

        let result = circumcenter(&points_extra);
        assert_eq!(
            result,
            Err(CircumcenterError::InvalidSimplex {
                actual: 4,
                expected: 3,
                dimension: 2,
            })
        );
    }

    #[test]
    fn test_circumcenter_collinear_3d() {
        let points = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 0.0, 0.0]).expect("finite point coordinates"),
        ];

        assert_eq!(
            circumcenter(&points),
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::singular_exact(1),
            })
        );
    }

    #[test]
    fn test_circumcenter_degenerate_matrix() {
        // Test collinear points in 2D (should cause matrix inversion to fail)
        let collinear_points = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 0.0]).expect("finite point coordinates"), // Collinear with first two
        ];

        let result = circumcenter(&collinear_points);
        assert_matches!(
            result,
            Err(CircumcenterError::LinearAlgebraFailure {
                source: LaError::Singular { .. }
            })
        );
    }

    #[test]
    fn rank_check_preserves_independent_axes() {
        fn check<const D: usize>(sides: [f64; D]) {
            let mut points = vec![Point::try_new([0.0; D]).unwrap()];
            for (axis, side) in sides.into_iter().enumerate() {
                let mut coords = [0.0; D];
                coords[axis] = side;
                points.push(Point::try_new(coords).unwrap());
            }
            let expected = sides.map(|side| side / 2.0);
            assert_eq!(
                circumcenter(&points).unwrap(),
                Point::try_new(expected).unwrap()
            );
        }
        // Small pivot product, overflowing product, and the two sides of
        // the dimension bound all have the same independent midpoint oracle.
        let h = 2.0_f64.powi(-12);
        check([1.0, h, h, h]);
        check([2.0_f64.powi(300); 5]);
        check([1.0; 8]);
        check([1.0; 9]);
    }

    #[test]
    fn rounded_edges_cannot_admit_a_singular_circumsphere() {
        let u = 2.0_f64.powi(-12);
        let t = 2.0_f64.powi(-53);
        let mut coords = [[-1.0, -0.75, 0.0, 0.0, 0.0, 0.0]; 7];
        coords[1] = [0.0; 6];
        for (i, row) in coords.iter_mut().enumerate().take(6).skip(2) {
            row[i - 1] += u;
            row[i] += 1.0;
        }
        // Vertices 0, 1 and 6 are exactly collinear. Subtracting vertex
        // zero rounds the first two coordinates inconsistently in row six.
        coords[6] = [t, 0.75 * t, 0.0, 0.0, 0.0, 0.0];
        let points = coords.map(|p| Point::try_new(p).unwrap());
        for anchor in 0..points.len() {
            let mut ordered = points;
            ordered.swap(0, anchor);
            for result in [
                circumcenter(&ordered).map(|_| ()),
                circumradius(&ordered).map(|_| ()),
            ] {
                assert_matches!(
                    result,
                    Err(CircumcenterError::LinearAlgebraFailure {
                        source: LaError::Singular {
                            reason: SingularityReason::Exact,
                            ..
                        }
                    }),
                    "anchor={anchor}"
                );
            }
        }
    }

    #[test]
    fn test_circumcenter_exact_fallback_near_singular_3d() {
        // Near-degenerate tetrahedron: the fourth vertex lies barely off the
        // plane of the first three. The resulting linear system is
        // ill-conditioned enough to trip DEFAULT_SINGULAR_TOL, exercising the
        // rationally formed fallback path.
        let eps = 1e-14; // Perturbation small enough to make LU reject
        let points: Vec<Point<3>> = vec![
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.5, 0.5, eps]).expect("finite point coordinates"), // Barely off the z=0 plane
        ];

        let system = Matrix::try_from_rows([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, eps]])
            .expect("finite system matrix");
        assert_matches!(
            system.lu(DEFAULT_SINGULAR_TOL),
            Err(LaError::Singular {
                reason: SingularityReason::Numerical { .. },
                ..
            })
        );

        let center =
            circumcenter(&points).expect("exact fallback should handle near-singular system");
        // The two axis edges give x = y = 1/2. Equating squared distances
        // to the origin and (1/2, 1/2, eps) gives 2*eps*z = eps² - 1/2.
        // Direct coordinates detect the wrong sign/magnitude that rounded
        // distance comparisons can hide at this scale (z ≈ -2.5e13).
        let expected_z = eps.mul_add(eps, -0.5) / (2.0 * eps);
        for (&actual, expected) in center.coords().iter().zip([0.5, 0.5, expected_z]) {
            assert_relative_eq!(actual, expected, epsilon = 0.0, max_relative = 1e-14);
        }
    }

    #[test]
    fn test_circumcenter_exact_fallback_near_singular_2d() {
        // Near-collinear triangle with a tiny altitude: LU must reject the
        // small pivot, while the exact system remains nonsingular.
        let eps = 1e-15;
        let points: Vec<Point<2>> = vec![
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.5, eps]).expect("finite point coordinates"), // Nearly collinear
        ];

        let system = Matrix::try_from_rows([[1.0, 0.0], [0.5, eps]]).expect("finite system matrix");
        assert_matches!(
            system.lu(DEFAULT_SINGULAR_TOL),
            Err(LaError::Singular {
                reason: SingularityReason::Numerical { .. },
                ..
            })
        );

        let center =
            circumcenter(&points).expect("exact fallback should handle near-singular 2D system");
        // The base edge gives x = 1/2. Equating squared distances to the
        // origin and (1/2, eps) gives 2*eps*y = eps² - 1/4 (y ≈ -1.25e14).
        let expected_y = eps.mul_add(eps, -0.25) / (2.0 * eps);
        for (&actual, expected) in center.coords().iter().zip([0.5, expected_y]) {
            assert_relative_eq!(actual, expected, epsilon = 0.0, max_relative = 1e-14);
        }
    }

    #[test]
    fn circumcenter_preserves_height_lost_in_rounded_rhs() {
        // Include a pivot below the absolute tolerance, one above it, and
        // the same thin triangle scaled until its short edge has unit length.
        for (width, h) in [
            (1.0, f64::EPSILON),
            (1.0, 2.0_f64.powi(-28)),
            (2.0_f64.powi(28), 1.0),
        ] {
            // Even the correctly rounded solve of the stored system loses h
            // because width² + h² has already rounded to width².
            let rows = [[width, 0.0], [width, h]];
            let matrix = Matrix::try_from_rows(rows).unwrap();
            let rhs = LaVector::try_new([width * width, h.mul_add(h, width * width)]).unwrap();
            let direct = matrix.solve_direct(rhs).unwrap().expect("order two");
            let runtime = matrix.solve(rhs).unwrap();
            for solution in [direct, runtime] {
                assert_eq!(solution.as_array()[1].abs().to_bits(), 0);
            }

            let points = [
                Point::try_new([0.0, 0.0]).unwrap(),
                Point::try_new(rows[0]).unwrap(),
                Point::try_new(rows[1]).unwrap(),
            ];
            let center = circumcenter(&points).unwrap();
            // The circumcenter of a right triangle bisects its hypotenuse.
            assert_eq!(
                center.coords().map(f64::to_bits),
                [width / 2.0, h / 2.0].map(f64::to_bits),
                "width={width}, height={h}"
            );
        }
    }

    #[test]
    fn test_circumcenter_rational_system_handles_finite_difference_overflow() {
        let points = [
            Point::try_new([-1.0e308, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0e308, 0.0]).expect("finite point coordinates"),
            Point::try_new([-1.0e308, 2.0]).expect("finite point coordinates"),
        ];

        let center = circumcenter(&points)
            .expect("finite source coordinates should bypass overflowing f64 differences");
        assert_relative_eq!(center.coords()[0], 0.0);
        assert_relative_eq!(center.coords()[1], 1.0);
    }
}
