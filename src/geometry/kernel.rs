//! Geometric kernel abstraction following CGAL's design.
//!
//! The `Kernel` trait defines the interface for geometric predicates used by
//! higher-level triangulation algorithms. This separation allows swapping
//! between filtered-exact, diagnostic, and symbolic-perturbation policies.
//!
//! # Choosing a kernel
//!
//! **`AdaptiveKernel`** (default) — best for Delaunay triangulation.
//! Provably correct predicates with zero configuration. Insphere uses
//! Simulation of Simplicity (`SoS`) to break cospherical ties
//! deterministically for well-formed inputs in dimensions 1 through 6.
//! In dimension zero the lifted polynomial vanishes, yielding a typed error.
//!
//! **`RobustKernel`** — exact-arithmetic predicates that preserve explicit
//! `BOUNDARY`/`DEGENERATE` signals. Prefer this when you need to detect cospherical or
//! coplanar configurations directly. Use the explicit-kernel constructors
//! (`with_kernel`, `build_with_kernel`, etc.) to opt in.
//!
//! **`FastKernel`** — the lean filtered-exact policy. It preserves explicit
//! `BOUNDARY`/`DEGENERATE` signals and requires exact insphere support.
//!
//! For an explicit distance comparison, use
//! [`robust_insphere_checked`](crate::geometry::robust_predicates::robust_insphere_checked).
//!
//! Kernels remain generic over `T` to compose with the crate's combinatorial
//! storage types, but the only currently supported caller-visible coordinate
//! scalar is `f64`. Exact arithmetic is used internally by robust predicates;
//! exact-coordinate input would be introduced as an explicit documented API if
//! supported in a future release.

#![forbid(unsafe_code)]

use core::{fmt, marker::PhantomData};

use crate::core::simplex::SimplexValidationError;
use crate::geometry::matrix::DeterminantSign;
use crate::geometry::point::Point;
use crate::geometry::predicates::{
    InSphere, Orientation, insphere_lifted, positive_insphere, relative_insphere_classification,
    relative_insphere_determinant_sign, relative_insphere_signs, simplex_orientation,
};
use crate::geometry::robust_predicates::{robust_insphere, robust_insphere_positive_oriented};
use crate::geometry::sos::{sos_insphere_sign, sos_orientation_sign};
use crate::geometry::traits::coordinate::{
    CoordinateConversionError, CoordinateConversionValue, DegenerateSimplexReason,
};

/// Classify the result of a user-provided kernel before geometric use.
#[inline]
pub(crate) fn kernel_orientation<const D: usize>(
    kernel: &impl Kernel<D>,
    points: &[Point<D>],
) -> Result<Orientation, CoordinateConversionError> {
    Orientation::try_from_sign(kernel.orientation(points)?)
}

/// Classify the result of a user-provided kernel before geometric use.
#[inline]
pub(crate) fn kernel_insphere<const D: usize>(
    kernel: &impl Kernel<D>,
    simplex: &[Point<D>],
    query: &Point<D>,
) -> Result<InSphere, CoordinateConversionError> {
    InSphere::try_from_sign(kernel.in_sphere(simplex, query)?)
}

/// Geometric kernel trait defining predicates for triangulation algorithms.
///
/// Following CGAL's architecture, the kernel encapsulates all geometric
/// operations, allowing the triangulation data structure to remain purely
/// combinatorial.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{
///     Coordinate, CoordinateConversionError, FastKernel, Kernel, Point,
/// };
///
/// # fn main() -> Result<(), CoordinateConversionError> {
/// let kernel = FastKernel::<f64>::new();
///
/// // Test orientation of a 2D triangle
/// let points = [
///     Point::try_from([0.0, 0.0])?,
///     Point::try_from([1.0, 0.0])?,
///     Point::try_from([0.5, 1.0])?,
/// ];
/// let orientation = kernel.orientation(&points)?;
/// assert!(orientation != 0); // Not degenerate
///
/// // Test if point is inside circumcircle
/// let test_point = Point::try_from([0.5, 0.3])?;
/// let result = kernel.in_sphere(&points, &test_point)?;
/// assert_eq!(result, 1); // Inside
/// # Ok(())
/// # }
/// ```
pub trait Kernel<const D: usize>: Clone {
    /// The scalar type used for coordinates.
    ///
    /// The currently supported caller-visible scalar is `f64`.
    type Scalar;

    /// How flip predicates resolve an exact tie when a periodic lift cannot
    /// be represented by ordinary point coordinates. Custom kernels preserve
    /// boundary by default.
    const PERIODIC_TIE_POLICY: PeriodicTiePolicy = PeriodicTiePolicy::Boundary;

    /// Compute the orientation of a simplex.
    ///
    /// Returns the sign of the determinant:
    /// - `-1`: Negative orientation
    /// - `0`: Degenerate (points are coplanar/collinear)
    /// - `+1`: Positive orientation
    ///
    /// **Note:** For D ≤ 6, [`AdaptiveKernel`] resolves finite degenerate cases
    /// via a complete Simulation-of-Simplicity expansion and returns ±1 even
    /// when coordinate values repeat. For larger dimensions, its orientation
    /// fallback can return
    /// [`CoordinateConversionError::UnsupportedMatrixDimension`]. Other
    /// kernels (`FastKernel`, `RobustKernel`) can return `0` for any degenerate
    /// input. Generic code should handle all three values.
    ///
    /// # Arguments
    ///
    /// * `points` - Slice of exactly D+1 points forming the simplex
    ///
    /// # Returns
    ///
    /// Returns an `i32` indicating the orientation: -1, 0, or +1.
    ///
    /// # Errors
    ///
    /// Returns `CoordinateConversionError` if:
    /// - The number of points is not exactly D+1
    /// - Coordinate conversion fails
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::geometry::{
    ///     Coordinate, CoordinateConversionError, FastKernel, Kernel, Point,
    /// };
    ///
    /// # fn main() -> Result<(), CoordinateConversionError> {
    /// let kernel = FastKernel::<f64>::new();
    ///
    /// // 3D tetrahedron
    /// let points = [
    ///     Point::try_from([0.0, 0.0, 0.0])?,
    ///     Point::try_from([1.0, 0.0, 0.0])?,
    ///     Point::try_from([0.0, 1.0, 0.0])?,
    ///     Point::try_from([0.0, 0.0, 1.0])?,
    /// ];
    /// let orientation = kernel.orientation(&points)?;
    /// assert!(orientation == -1 || orientation == 1); // Non-degenerate
    /// # Ok(())
    /// # }
    /// ```
    fn orientation(&self, points: &[Point<D>]) -> Result<i32, CoordinateConversionError>;

    /// Test if a point is inside, on, or outside the circumsphere of a simplex.
    ///
    /// Returns:
    /// - `-1`: Point is outside the circumsphere
    /// - `0`: Point is on the circumsphere according to the kernel's predicate
    /// - `+1`: Point is inside the circumsphere
    ///
    /// Check the unperturbed simplex orientation before interpreting zero as
    /// cosphericity. A flat simplex has no unique circumsphere. [`FastKernel`]
    /// can reject it, [`RobustKernel`] returns zero, and [`AdaptiveKernel`]
    /// uses Simulation of Simplicity for exact ties.
    ///
    /// # Arguments
    ///
    /// * `simplex_points` - Slice of exactly D+1 points forming the simplex
    /// * `test_point` - The point to test for containment
    ///
    /// # Returns
    ///
    /// Returns an `i32` indicating the position: -1 (outside), 0 (boundary), or +1 (inside).
    ///
    /// # Errors
    ///
    /// Returns `CoordinateConversionError` if:
    /// - The number of simplex points is not exactly D+1
    /// - The predicate does not support the dimension or coordinate conversion fails
    /// - [`FastKernel`] detects a degenerate simplex with zero orientation
    /// - [`AdaptiveKernel`] returns [`CoordinateConversionError::DegenerateSimplex`]
    ///   in dimension zero because the lifted symbolic polynomial vanishes
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::geometry::{
    ///     Coordinate, CoordinateConversionError, FastKernel, Kernel, Point,
    /// };
    ///
    /// # fn main() -> Result<(), CoordinateConversionError> {
    /// let kernel = FastKernel::<f64>::new();
    ///
    /// // 3D tetrahedron
    /// let simplex = [
    ///     Point::try_from([0.0, 0.0, 0.0])?,
    ///     Point::try_from([1.0, 0.0, 0.0])?,
    ///     Point::try_from([0.0, 1.0, 0.0])?,
    ///     Point::try_from([0.0, 0.0, 1.0])?,
    /// ];
    ///
    /// // Point inside the circumsphere
    /// let inside = Point::try_from([0.25, 0.25, 0.25])?;
    /// assert_eq!(kernel.in_sphere(&simplex, &inside)?, 1);
    ///
    /// // Point outside the circumsphere
    /// let outside = Point::try_from([2.0, 2.0, 2.0])?;
    /// assert_eq!(kernel.in_sphere(&simplex, &outside)?, -1);
    /// # Ok(())
    /// # }
    /// ```
    fn in_sphere(
        &self,
        simplex_points: &[Point<D>],
        test_point: &Point<D>,
    ) -> Result<i32, CoordinateConversionError>;

    /// Test circumsphere containment when the simplex is already known to have
    /// positive orientation.
    ///
    /// The default implementation preserves existing kernel semantics by calling
    /// [`Kernel::in_sphere`]. Kernels with an exact positive-orientation fast path
    /// can override this to avoid recomputing the orientation determinant.
    ///
    /// Callers must only use this when `simplex_points` are ordered with positive
    /// geometric orientation under the same coordinate frame used for the predicate.
    /// If that precondition is not true, optimized implementations can return an
    /// inverted classification. Require a positive unperturbed [`simplex_orientation`]
    /// in that chart. An adaptive kernel can give a positive symbolic sign even
    /// to three collinear points.
    ///
    /// Returns:
    /// - `-1`: Point is outside the circumsphere
    /// - `0`: Point is on the circumsphere
    /// - `+1`: Point is inside the circumsphere
    ///
    /// # Errors
    ///
    /// Returns [`CoordinateConversionError`] if the simplex has the wrong number
    /// of points, contains non-convertible coordinates, or predicate evaluation
    /// cannot complete.
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::geometry::{
    ///     Coordinate, CoordinateConversionError, FastKernel, Kernel, Orientation, Point,
    ///     simplex_orientation,
    /// };
    ///
    /// # fn main() -> Result<(), CoordinateConversionError> {
    /// let kernel = FastKernel::<f64>::new();
    /// let simplex = [
    ///     Point::try_from([0.0, 0.0])?,
    ///     Point::try_from([1.0, 0.0])?,
    ///     Point::try_from([0.0, 1.0])?,
    /// ];
    ///
    /// let flat = [simplex[0], simplex[1], Point::try_from([2.0, 0.0])?];
    /// assert_eq!(simplex_orientation(&flat)?, Orientation::DEGENERATE);
    /// assert_eq!(simplex_orientation(&simplex)?, Orientation::POSITIVE);
    ///
    /// let inside = Point::try_from([0.25, 0.25])?;
    /// assert_eq!(kernel.in_sphere_positive_oriented(&simplex, &inside)?, 1);
    /// # Ok(())
    /// # }
    /// ```
    fn in_sphere_positive_oriented(
        &self,
        simplex_points: &[Point<D>],
        test_point: &Point<D>,
    ) -> Result<i32, CoordinateConversionError> {
        kernel_insphere(self, simplex_points, test_point).map(InSphere::sign)
    }
}

/// Tie handling for exact periodic in-sphere determinants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PeriodicTiePolicy {
    /// Report zero for a flat simplex or cospherical query.
    Boundary,
    /// Report an error for a flat simplex and zero for cospherical points.
    RejectFlat,
    /// Perturb exact coordinates using the kernel's row order.
    Symbolic,
}

/// Marker trait for kernels that provide exact geometric predicates.
///
/// Exact-predicate kernels guarantee that [`Kernel::orientation`] and
/// [`Kernel::in_sphere`] preserve strict signs in the supported dimension `D`.
/// On exact zeros the adaptive kernel applies symbolic perturbation, the robust
/// kernel preserves zero, and the fast kernel can reject a flat simplex.
///
/// The exact relative-coordinate path currently supports insphere predicates through `D <= 6`.
/// Higher dimensions can still use deterministic robust fallbacks, but they do not implement this
/// marker because flip repair uses it as a compile-time exactness gate.
///
/// # Implementors
///
/// - [`AdaptiveKernel`] — exact arithmetic + Simulation of Simplicity
///   (never returns `0` for distinct points)
/// - [`RobustKernel`] — filtered-exact arithmetic (may return `0` for
///   boundary/degenerate) and a higher-dimensional distance fallback
/// - [`FastKernel`] — filtered-exact arithmetic with explicit
///   boundary/degenerate results
///
/// # Examples
///
/// This marker inherits [`Kernel`] so exactness and kernel usability remain one
/// contract. Functions that require predicate correctness for safety — such as
/// flip-based Delaunay repair and point-driven construction that carries
/// high-dimensional PL-link provenance — should bound their kernel parameter
/// with this trait:
///
/// ```rust
/// use delaunay::prelude::geometry::ExactPredicates;
///
/// fn repair<K, const D: usize>(_kernel: &K)
/// where
///     K: ExactPredicates<D>,
/// { /* ... */ }
/// ```
///
/// `FastKernel` satisfies the same dimension-bounded exactness contract:
///
/// ```
/// use delaunay::prelude::geometry::{ExactPredicates, FastKernel};
/// fn requires_exact<T: ExactPredicates<3>>() {}
/// requires_exact::<FastKernel<f64>>();
/// ```
///
/// Dimension-bound exactness is also enforced:
///
/// ```
/// use delaunay::prelude::geometry::{AdaptiveKernel, ExactPredicates};
/// fn requires_exact<T: ExactPredicates<6>>() {}
/// requires_exact::<AdaptiveKernel<f64>>();
/// ```
pub trait ExactPredicates<const D: usize>: Kernel<D, Scalar = f64> {}

macro_rules! impl_exact_predicates_for_supported_dims {
    ($($dim:literal),* $(,)?) => {
        $(
            impl ExactPredicates<$dim> for FastKernel<f64> {}
            impl ExactPredicates<$dim> for RobustKernel<f64> {}
            impl ExactPredicates<$dim> for AdaptiveKernel<f64> {}
        )*
    };
}

impl_exact_predicates_for_supported_dims!(0, 1, 2, 3, 4, 5, 6);

// These policies store only a marker. Deriving these traits would also
// require the corresponding trait on the coordinate type.
macro_rules! impl_kernel_marker_traits {
    ($kernel:ident) => {
        impl<T> Clone for $kernel<T> {
            fn clone(&self) -> Self {
                Self::new()
            }
        }

        impl<T> Default for $kernel<T> {
            fn default() -> Self {
                Self::new()
            }
        }

        impl<T> fmt::Debug for $kernel<T> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($kernel))
                    .field("_phantom", &self._phantom)
                    .finish()
            }
        }
    };
}

impl_kernel_marker_traits!(FastKernel);
impl_kernel_marker_traits!(RobustKernel);
impl_kernel_marker_traits!(AdaptiveKernel);

/// Lean filtered-exact kernel.
///
/// `FastKernel` uses provable f64 filters and falls back to exact
/// determinant signs when a filter is inconclusive. It therefore preserves
/// explicit `BOUNDARY`/`DEGENERATE` results and implements [`ExactPredicates`]
/// through D ≤ 6.
///
/// Use [`AdaptiveKernel`] (the default) when cospherical and coplanar ties should
/// be resolved deterministically with Simulation of Simplicity. Use
/// [`RobustKernel`] for the higher-dimensional distance fallback.
///
/// # Performance
///
/// `FastKernel` wraps the standard filtered-exact predicates from
/// [`crate::geometry::predicates`]. Predicate cost depends on dimension and
/// degeneracy. Use the repository benchmarks for workload-specific decisions.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{
///     Coordinate, CoordinateConversionError, FastKernel, Kernel, Point,
/// };
///
/// # fn main() -> Result<(), CoordinateConversionError> {
/// // Create a fast kernel for f64 coordinates
/// let kernel = FastKernel::<f64>::new();
///
/// // Test with a 2D triangle
/// let points = [
///     Point::try_from([0.0, 0.0])?,
///     Point::try_from([1.0, 0.0])?,
///     Point::try_from([0.0, 1.0])?,
/// ];
///
/// // Check orientation
/// let orientation = kernel.orientation(&points)?;
/// assert!(orientation != 0);
///
/// // Test insphere predicate
/// let test_point = Point::try_from([0.25, 0.25])?;
/// let result = kernel.in_sphere(&points, &test_point)?;
/// assert_eq!(result, 1); // Inside circumcircle
/// # Ok(())
/// # }
/// ```
pub struct FastKernel<T> {
    _phantom: PhantomData<T>,
}

impl<T> FastKernel<T> {
    /// Create a new fast kernel.
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::geometry::FastKernel;
    ///
    /// let kernel = FastKernel::<f64>::new();
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
}

impl<const D: usize> Kernel<D> for FastKernel<f64> {
    type Scalar = f64;
    const PERIODIC_TIE_POLICY: PeriodicTiePolicy = PeriodicTiePolicy::RejectFlat;

    fn orientation(&self, points: &[Point<D>]) -> Result<i32, CoordinateConversionError> {
        simplex_orientation(points).map(Orientation::sign)
    }

    fn in_sphere(
        &self,
        simplex_points: &[Point<D>],
        test_point: &Point<D>,
    ) -> Result<i32, CoordinateConversionError> {
        // Use the smaller relative-coordinate determinant. Its fast filter
        // falls back to an exact sign whenever the result is inconclusive.
        let result = insphere_lifted(simplex_points, *test_point).map_err(|e| {
            // Preserve original CoordinateConversionError if present
            match e {
                SimplexValidationError::CoordinateConversion { source } => source,
                SimplexValidationError::VertexCountMismatch {
                    actual,
                    expected,
                    dimension,
                } => CoordinateConversionError::InvalidSimplexPointCount {
                    actual,
                    expected,
                    dimension,
                },
                SimplexValidationError::DegenerateSimplex => {
                    CoordinateConversionError::DegenerateSimplex {
                        dimension: D,
                        reason: DegenerateSimplexReason::ZeroOrientation,
                    }
                }
                SimplexValidationError::InvalidVertex { .. }
                | SimplexValidationError::InvalidUuid { .. }
                | SimplexValidationError::DuplicateVertices
                | SimplexValidationError::InvalidNeighborsLength { .. }
                | SimplexValidationError::UnassignedNeighborSlot { .. }
                | SimplexValidationError::PeriodicOffsetLengthMismatch { .. }
                | SimplexValidationError::OwnerMismatch { .. }
                | SimplexValidationError::VertexKeyNotFound { .. } => {
                    CoordinateConversionError::ConversionFailed {
                        coordinate_index: 0,
                        coordinate_value: CoordinateConversionValue::Other(e.to_string()),
                        from_type: "insphere_lifted",
                        to_type: "in_sphere",
                    }
                }
            }
        })?;
        Ok(result.sign())
    }

    fn in_sphere_positive_oriented(
        &self,
        simplex_points: &[Point<D>],
        test_point: &Point<D>,
    ) -> Result<i32, CoordinateConversionError> {
        let result = positive_insphere(simplex_points, test_point)?;
        Ok(result.sign())
    }
}

/// Robust exact-arithmetic kernel.
///
/// Uses the same filtered-exact core as [`FastKernel`] and a distance fallback
/// for insphere queries above the exact dimension range.
///
/// # When to use `RobustKernel` over [`AdaptiveKernel`]
///
/// Choose `RobustKernel` for explicit `DEGENERATE` or `BOUNDARY` results
/// when detecting coplanar or cospherical configurations directly.
///
/// Use [`robust_insphere_checked`](crate::geometry::robust_predicates::robust_insphere_checked)
/// to compare a specific query with the distance method.
///
/// For standard Delaunay triangulation, [`AdaptiveKernel`] is the better
/// default: zero configuration, provable error bounds, and `SoS`
/// tie-breaking on insphere eliminates `BOUNDARY` ambiguity.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{
///     Coordinate, CoordinateConversionError, Kernel, Point, RobustKernel,
/// };
///
/// # fn main() -> Result<(), CoordinateConversionError> {
/// let kernel = RobustKernel::<f64>::new();
///
/// let points = [
///     Point::try_from([0.0, 0.0, 0.0])?,
///     Point::try_from([1.0, 0.0, 0.0])?,
///     Point::try_from([0.0, 1.0, 0.0])?,
///     Point::try_from([0.0, 0.0, 1.0])?,
/// ];
///
/// let orientation = kernel.orientation(&points)?;
/// assert!(orientation != 0); // Non-degenerate
///
/// let test_point = Point::try_from([0.25, 0.25, 0.25])?;
/// let result = kernel.in_sphere(&points, &test_point)?;
/// assert_eq!(result, 1); // Inside circumsphere
/// # Ok(())
/// # }
/// ```
pub struct RobustKernel<T> {
    _phantom: PhantomData<T>,
}

impl<T> RobustKernel<T> {
    /// Create a new robust kernel.
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::geometry::RobustKernel;
    ///
    /// let kernel = RobustKernel::<f64>::new();
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
}

impl<const D: usize> Kernel<D> for RobustKernel<f64> {
    type Scalar = f64;

    fn orientation(&self, points: &[Point<D>]) -> Result<i32, CoordinateConversionError> {
        simplex_orientation(points).map(Orientation::sign)
    }

    fn in_sphere(
        &self,
        simplex_points: &[Point<D>],
        test_point: &Point<D>,
    ) -> Result<i32, CoordinateConversionError> {
        let result = robust_insphere(simplex_points, test_point)?;
        Ok(result.sign())
    }

    fn in_sphere_positive_oriented(
        &self,
        simplex_points: &[Point<D>],
        test_point: &Point<D>,
    ) -> Result<i32, CoordinateConversionError> {
        let result = robust_insphere_positive_oriented(simplex_points, test_point)?;
        Ok(result.sign())
    }
}

/// Adaptive precision kernel with Simulation of Simplicity.
///
/// This is the **default kernel** for [`DelaunayTriangulation`] builder
/// construction and empty triangulation constructors.
///
/// [`DelaunayTriangulation`]: crate::DelaunayTriangulation
///
/// # When to use `AdaptiveKernel`
///
/// Use this kernel (the default) for Delaunay triangulation. It provides:
/// - **Zero configuration** — no tolerance to tune or get wrong
/// - **Provable error bounds** on the fast filter (no heuristic tolerance)
/// - **`SoS` orientation** — finite degenerate ties are broken deterministically
///   and return ±1, including repeated coordinate values
/// - **`SoS` insphere** — for `1 ≤ D ≤ 6`, cospherical ties receive a
///   deterministic sign (±1). In dimension zero the lifted polynomial
///   vanishes and tie-breaking returns a typed degeneracy error.
///
/// If you need exact `BOUNDARY`/`DEGENERATE` signals without symbolic
/// tie-breaking, use [`RobustKernel`] via
/// the explicit-kernel constructors (`with_kernel`, `build_with_kernel`).
///
/// # Evaluation strategy
///
/// **Orientation** (exact + `SoS` tie-breaking):
/// 1. [`la_stack::Matrix::det_sign_exact`] filters the homogeneous determinant for D ≤ 4.
/// 2. The same call resolves uncertain signs and higher dimensions with exact
///    integer expansion through order four and Bareiss elimination above it.
/// 3. **`SoS` tie-breaking**: Simulation of Simplicity for degenerate cases
///
/// **Insphere** (exact + `SoS` tie-breaking):
/// 1. **Fast filter** uses outward-rounded intervals for displacements from
///    the first simplex vertex, with the query displacement last, through D = 6.
/// 2. **Exact arithmetic** evaluates that same determinant over rationals.
/// 3. **`SoS` tie-breaking**: Simulation of Simplicity for cospherical cases
///
/// # Examples
///
/// ```
/// use delaunay::prelude::geometry::{
///     AdaptiveKernel, Coordinate, CoordinateConversionError, Kernel, Point,
/// };
///
/// # fn main() -> Result<(), CoordinateConversionError> {
/// let kernel = AdaptiveKernel::<f64>::new();
///
/// // Collinear points get a deterministic SoS sign (never 0)
/// let collinear = [
///     Point::try_from([0.0, 0.0])?,
///     Point::try_from([1.0, 0.0])?,
///     Point::try_from([2.0, 0.0])?,
/// ];
/// let orientation = kernel.orientation(&collinear)?;
/// assert!(orientation == 1 || orientation == -1); // SoS: always non-zero
/// # Ok(())
/// # }
/// ```
pub struct AdaptiveKernel<T> {
    _phantom: PhantomData<T>,
}

impl<T> AdaptiveKernel<T> {
    /// Create a new adaptive kernel.
    ///
    /// # Examples
    ///
    /// ```
    /// use delaunay::prelude::geometry::AdaptiveKernel;
    ///
    /// let kernel = AdaptiveKernel::<f64>::new();
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        Self {
            _phantom: PhantomData,
        }
    }
}

impl<const D: usize> Kernel<D> for AdaptiveKernel<f64> {
    type Scalar = f64;
    const PERIODIC_TIE_POLICY: PeriodicTiePolicy = PeriodicTiePolicy::Symbolic;

    fn orientation(&self, points: &[Point<D>]) -> Result<i32, CoordinateConversionError> {
        if points.len() != D + 1 {
            return Err(CoordinateConversionError::InvalidSimplexPointCount {
                actual: points.len(),
                expected: D + 1,
                dimension: D,
            });
        }

        // Layers 1+2: fast filter followed by exact integer determinant evaluation.
        // Delegates to simplex_orientation to avoid duplicating the homogeneous
        // matrix construction and exact determinant pipeline.
        let exact = simplex_orientation(points)?;
        if exact != Orientation::DEGENERATE {
            return Ok(exact.sign());
        }

        // Layer 3: SoS tie-breaking for truly degenerate orientation.
        sos_orientation_sign(points)
    }

    fn in_sphere(
        &self,
        simplex_points: &[Point<D>],
        test_point: &Point<D>,
    ) -> Result<i32, CoordinateConversionError> {
        if simplex_points.len() != D + 1 {
            return Err(CoordinateConversionError::InvalidSimplexPointCount {
                actual: simplex_points.len(),
                expected: D + 1,
                dimension: D,
            });
        }

        let signs = relative_insphere_signs(simplex_points, test_point)?;
        let rel_orient_sign = signs.relative_orientation;
        let insphere_det_sign = signs.insphere_determinant;

        // Fast path: both non-degenerate.
        if rel_orient_sign != DeterminantSign::Zero && insphere_det_sign != DeterminantSign::Zero {
            return Ok(relative_insphere_classification(signs).sign());
        }

        // Resolve orientation factor.
        let orient_factor: i32 = match rel_orient_sign {
            DeterminantSign::Negative => 1,
            DeterminantSign::Positive => -1,
            DeterminantSign::Zero => {
                // Orientation degenerate → SoS gives absolute orientation sign.
                // rel_orient = (-1)^D × abs_orient
                // orient_factor = -rel_orient = (-1)^(D+1) × abs_orient
                let sos_abs = sos_orientation_sign(simplex_points)?;
                if D.is_multiple_of(2) {
                    -sos_abs
                } else {
                    sos_abs
                }
            }
        };

        // Resolve insphere sign.
        let insphere_effective: i32 = match insphere_det_sign {
            DeterminantSign::Negative => -1,
            DeterminantSign::Positive => 1,
            DeterminantSign::Zero => sos_insphere_sign(simplex_points, test_point)?,
        };

        Ok((insphere_effective * orient_factor).signum())
    }

    fn in_sphere_positive_oriented(
        &self,
        simplex_points: &[Point<D>],
        test_point: &Point<D>,
    ) -> Result<i32, CoordinateConversionError> {
        if simplex_points.len() != D + 1 {
            return Err(CoordinateConversionError::InvalidSimplexPointCount {
                actual: simplex_points.len(),
                expected: D + 1,
                dimension: D,
            });
        }

        let determinant_sign = relative_insphere_determinant_sign(simplex_points, test_point)?;
        let orient_factor = if D.is_multiple_of(2) { -1 } else { 1 };
        let insphere_effective = match determinant_sign {
            DeterminantSign::Negative => -1,
            DeterminantSign::Positive => 1,
            DeterminantSign::Zero => sos_insphere_sign(simplex_points, test_point)?,
        };

        Ok((insphere_effective * orient_factor).signum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::test_support::InvalidSignKernel;
    use crate::geometry::point::test_support::degenerate_simplex;

    // =========================================================================
    // GENERIC HELPER FUNCTIONS
    // =========================================================================

    /// Standard D-simplex: origin + D unit vectors (non-degenerate).
    fn standard_simplex<const D: usize>() -> Vec<Point<D>> {
        let mut points = Vec::with_capacity(D + 1);
        points.push(Point::try_new([0.0; D]).expect("finite point coordinates"));
        for i in 0..D {
            let mut coords = [0.0; D];
            coords[i] = 1.0;
            points.push(Point::try_new(coords).expect("finite point coordinates"));
        }
        points
    }

    /// Point clearly inside the circumsphere of the standard simplex.
    fn inside_point<const D: usize>() -> Point<D> {
        Point::try_new([0.1; D]).expect("finite point coordinates")
    }

    /// Point clearly outside the circumsphere of the standard simplex.
    fn outside_point<const D: usize>() -> Point<D> {
        Point::try_new([2.0; D]).expect("finite point coordinates")
    }

    /// Co-spherical test point: (1,1,…,1) lies on the circumsphere of the
    /// standard simplex for all D ≥ 2.
    fn cospherical_test<const D: usize>() -> Point<D> {
        Point::try_new([1.0; D]).expect("finite point coordinates")
    }

    /// Test point off the degenerate hyperplane (last coord nonzero).
    fn off_plane_test<const D: usize>() -> Point<D> {
        let mut coords = [0.0; D];
        coords[D - 1] = 1.0;
        Point::try_new(coords).expect("finite point coordinates")
    }

    /// Test point in the degenerate hyperplane but far from the simplex.
    fn coplanar_far_test<const D: usize>() -> Point<D> {
        let mut coords = [0.0; D];
        coords[0] = 3.0;
        Point::try_new(coords).expect("finite point coordinates")
    }

    // =========================================================================
    // MACRO — FastKernel + RobustKernel PER-DIMENSION TESTS (2D–6D)
    // =========================================================================

    /// Generate orientation + insphere tests for a standard (non-`SoS`) kernel.
    macro_rules! gen_standard_kernel_tests {
        ($dim:literal, $name:ident, $kernel:expr) => {
            pastey::paste! {
                #[test]
                fn [<test_ $name _orientation_ $dim d_nondegenerate>]() {
                    let kernel = $kernel;
                    let simplex = standard_simplex::<$dim>();
                    let result = kernel.orientation(&simplex).unwrap();
                    assert!(
                        result == 1 || result == -1,
                        "expected ±1, got {result}"
                    );
                }

                #[test]
                fn [<test_ $name _orientation_ $dim d_degenerate>]() {
                    let kernel = $kernel;
                    let simplex = degenerate_simplex::<$dim>();
                    let result = kernel.orientation(&simplex).unwrap();
                    assert_eq!(result, 0, "degenerate simplex must give 0");
                }

                #[test]
                fn [<test_ $name _insphere_ $dim d_inside>]() {
                    let kernel = $kernel;
                    let simplex = standard_simplex::<$dim>();
                    let test = inside_point::<$dim>();
                    let result = kernel.in_sphere(&simplex, &test).unwrap();
                    assert_eq!(result, 1, "point should be INSIDE");
                }

                #[test]
                fn [<test_ $name _insphere_ $dim d_outside>]() {
                    let kernel = $kernel;
                    let simplex = standard_simplex::<$dim>();
                    let test = outside_point::<$dim>();
                    let result = kernel.in_sphere(&simplex, &test).unwrap();
                    assert_eq!(result, -1, "point should be OUTSIDE");
                }
            }
        };
    }

    gen_standard_kernel_tests!(2, fast, FastKernel::<f64>::new());
    gen_standard_kernel_tests!(3, fast, FastKernel::<f64>::new());
    gen_standard_kernel_tests!(4, fast, FastKernel::<f64>::new());
    gen_standard_kernel_tests!(5, fast, FastKernel::<f64>::new());
    gen_standard_kernel_tests!(6, fast, FastKernel::<f64>::new());

    gen_standard_kernel_tests!(2, robust, RobustKernel::<f64>::new());
    gen_standard_kernel_tests!(3, robust, RobustKernel::<f64>::new());
    gen_standard_kernel_tests!(4, robust, RobustKernel::<f64>::new());
    gen_standard_kernel_tests!(5, robust, RobustKernel::<f64>::new());
    gen_standard_kernel_tests!(6, robust, RobustKernel::<f64>::new());

    // =========================================================================
    // NON-MACRO — EDGE CASES AND SPECIAL CONFIGURATIONS
    // =========================================================================

    #[test]
    fn test_orientation_collinear_diagonal_2d() {
        let kernel = FastKernel::<f64>::new();

        // Three collinear points on diagonal
        let collinear = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 1.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 2.0]).expect("finite point coordinates"),
        ];

        let orientation = kernel.orientation(&collinear).unwrap();
        assert_eq!(
            orientation, 0,
            "Diagonal collinear points should have zero orientation"
        );
    }

    #[test]
    fn test_orientation_nearly_collinear_2d_robust() {
        let kernel = RobustKernel::<f64>::new();

        // Nearly collinear points (small perturbation)
        let nearly_collinear = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 1e-10]).expect("finite point coordinates"), // Tiny deviation from collinearity
        ];

        // The determinant is exactly the stored positive height.
        assert_eq!(kernel.orientation(&nearly_collinear).unwrap(), 1);
        let [a, b, c] = nearly_collinear;
        assert_eq!(kernel.orientation(&[b, a, c]).unwrap(), -1);
    }

    #[test]
    fn test_orientation_extreme_coordinates_2d() {
        let kernel = RobustKernel::<f64>::new();

        // Triangle with large coordinates
        let large_triangle = [
            Point::try_new([1e6, 1e6]).expect("finite point coordinates"),
            Point::try_new([1e6 + 1.0, 1e6]).expect("finite point coordinates"),
            Point::try_new([1e6, 1e6 + 1.0]).expect("finite point coordinates"),
        ];

        let orientation = kernel.orientation(&large_triangle).unwrap();
        assert_ne!(
            orientation, 0,
            "Triangle with large coordinates should be non-degenerate"
        );
    }

    #[test]
    fn test_orientation_small_but_valid_2d() {
        let kernel = FastKernel::<f64>::new();

        // Very small but valid triangle
        let small_triangle = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1e-6, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1e-6]).expect("finite point coordinates"),
        ];

        let orientation = kernel.orientation(&small_triangle).unwrap();
        assert_ne!(
            orientation, 0,
            "Small but valid triangle should be non-degenerate"
        );
    }

    #[test]
    fn test_kernel_default_trait() {
        // Test that both kernels implement Default (required for simplex validation)
        let _fast: FastKernel<f64> = FastKernel::default();
        let _robust: RobustKernel<f64> = RobustKernel::default();
    }

    #[test]
    fn test_fast_kernel_in_sphere_insufficient_vertices() {
        // Exercises the SimplexValidationError::VertexCountMismatch mapping.
        let kernel = FastKernel::<f64>::new();
        let simplex: [Point<3>; 2] = [
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
        ];
        let test_point = Point::try_new([0.5, 0.5, 0.5]).expect("finite point coordinates");
        let result = kernel.in_sphere(&simplex, &test_point);
        assert_eq!(
            result,
            Err(CoordinateConversionError::InvalidSimplexPointCount {
                actual: 2,
                expected: 4,
                dimension: 3,
            })
        );
    }

    #[test]
    fn test_fast_kernel_in_sphere_degenerate_simplex() {
        // Exercises the SimplexValidationError::DegenerateSimplex mapping.
        let kernel = FastKernel::<f64>::new();
        let simplex = [
            Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 1.0, 0.0]).expect("finite point coordinates"), // Coplanar — degenerate
        ];
        let test_point = Point::try_new([0.5, 0.5, 0.5]).expect("finite point coordinates");
        let result = kernel.in_sphere(&simplex, &test_point);
        assert_eq!(
            result,
            Err(CoordinateConversionError::DegenerateSimplex {
                dimension: 3,
                reason: DegenerateSimplexReason::ZeroOrientation,
            })
        );
    }

    /// Reject an invalid custom kernel sign even when the caller guarantees positive orientation.
    #[test]
    fn default_positive_oriented_rejects_invalid_kernel_sign() {
        let triangle = [[0., 0.], [1., 0.], [0., 1.]].map(|p| Point::try_new(p).unwrap());
        let query = Point::try_new([0.25, 0.25]).unwrap();
        assert_eq!(
            InvalidSignKernel(2).in_sphere_positive_oriented(&triangle, &query),
            Err(CoordinateConversionError::InvalidInsphereSign { sign: 2 })
        );
    }

    #[test]
    fn fast_positive_oriented_uses_only_the_supported_determinant() {
        let kernel = FastKernel::<f64>::new();
        let mut simplex = [Point::<7>::default(); 8];
        for (axis, vertex) in simplex[1..].iter_mut().enumerate() {
            let mut coords = [0.0; 7];
            coords[axis] = 1.0;
            *vertex = Point::try_new(coords).unwrap();
        }
        simplex.swap(1, 2); // The original homogeneous determinant is (-1)^7.
        let test = Point::try_new([0.125; 7]).unwrap();
        assert!(matches!(
            kernel.in_sphere_positive_oriented(&simplex, &test),
            Err(CoordinateConversionError::UnsupportedMatrixDimension {
                requested: 8,
                max: 7
            })
        ));
        let triangle = [[0., 0.], [1., 0.], [0., 1.]].map(|p| Point::try_new(p).unwrap());
        for (query, sign) in [
            ([0., 0.], 0),
            ([0.5, 0.5], 1),
            ([1., 1.0_f64.next_up()], -1),
        ] {
            assert_eq!(
                kernel
                    .in_sphere_positive_oriented(&triangle, &Point::try_new(query).unwrap())
                    .unwrap(),
                sign
            );
        }
    }

    #[test]
    fn test_robust_kernel_positive_oriented_insphere_boundary_maps_to_zero() {
        let kernel = RobustKernel::<f64>::new();
        let simplex = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0]).expect("finite point coordinates"),
        ];

        assert_eq!(kernel.orientation(&simplex).unwrap(), 1);
        assert_eq!(
            kernel
                .in_sphere_positive_oriented(
                    &simplex,
                    &Point::try_new([1.0, 1.0]).expect("finite point coordinates")
                )
                .unwrap(),
            0
        );
    }

    #[test]
    fn test_robust_kernel_positive_oriented_insphere_wrong_arity_errors() {
        let kernel = RobustKernel::<f64>::new();
        let simplex: [Point<2>; 2] = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
        ];

        let err = kernel
            .in_sphere_positive_oriented(
                &simplex,
                &Point::try_new([0.25, 0.25]).expect("finite point coordinates"),
            )
            .unwrap_err();

        assert_eq!(
            err,
            CoordinateConversionError::InvalidSimplexPointCount {
                actual: 2,
                expected: 3,
                dimension: 2,
            }
        );
    }

    // =========================================================================
    // MACRO — AdaptiveKernel PER-DIMENSION TESTS (2D–6D)
    // =========================================================================

    /// Generate `AdaptiveKernel` tests for a given dimension: agreement with
    /// `FastKernel` on non-degenerate inputs, `SoS` resolution of degenerate
    /// orientation and cospherical insphere, determinism, and branch coverage
    /// for orient-degenerate and both-degenerate insphere paths.
    macro_rules! gen_adaptive_kernel_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_adaptive_orientation_ $dim d_agrees>]() {
                    let adaptive = AdaptiveKernel::<f64>::new();
                    let fast = FastKernel::<f64>::new();
                    let simplex = standard_simplex::<$dim>();
                    assert_eq!(
                        adaptive.orientation(&simplex).unwrap(),
                        fast.orientation(&simplex).unwrap(),
                        "AdaptiveKernel must agree with FastKernel on non-degenerate"
                    );
                }

                #[test]
                fn [<test_adaptive_orientation_ $dim d_degenerate_sos_nonzero>]() {
                    // SoS orientation returns ±1 for degenerate inputs (never 0).
                    let kernel = AdaptiveKernel::<f64>::new();
                    let simplex = degenerate_simplex::<$dim>();
                    let result = kernel.orientation(&simplex).unwrap();
                    assert!(
                        result == 1 || result == -1,
                        "AdaptiveKernel SoS orientation must never return 0, got {result}"
                    );
                }

                #[test]
                fn [<test_adaptive_orientation_ $dim d_degenerate_deterministic>]() {
                    let kernel = AdaptiveKernel::<f64>::new();
                    let simplex = degenerate_simplex::<$dim>();
                    let results: Vec<i32> = (0..10)
                        .map(|_| kernel.orientation(&simplex).unwrap())
                        .collect();
                    assert!(
                        results.iter().all(|&r| r == results[0]),
                        "Degenerate SoS orientation must be deterministic"
                    );
                }

                #[test]
                fn [<test_adaptive_insphere_ $dim d_agrees>]() {
                    let adaptive = AdaptiveKernel::<f64>::new();
                    let fast = FastKernel::<f64>::new();
                    let simplex = standard_simplex::<$dim>();
                    let inside = inside_point::<$dim>();
                    assert_eq!(
                        adaptive.in_sphere(&simplex, &inside).unwrap(),
                        fast.in_sphere(&simplex, &inside).unwrap(),
                        "Must agree on clearly inside point"
                    );
                    let outside = outside_point::<$dim>();
                    assert_eq!(
                        adaptive.in_sphere(&simplex, &outside).unwrap(),
                        fast.in_sphere(&simplex, &outside).unwrap(),
                        "Must agree on clearly outside point"
                    );
                }

                #[test]
                fn [<test_adaptive_positive_oriented_insphere_ $dim d_agrees>]() {
                    let kernel = AdaptiveKernel::<f64>::new();
                    let mut simplex = standard_simplex::<$dim>();
                    if kernel.orientation(&simplex).unwrap() < 0 {
                        simplex.swap(0, 1);
                    }
                    assert_eq!(kernel.orientation(&simplex).unwrap(), 1);

                    for test in [
                        inside_point::<$dim>(),
                        outside_point::<$dim>(),
                        cospherical_test::<$dim>(),
                    ] {
                        assert_eq!(
                            kernel.in_sphere_positive_oriented(&simplex, &test).unwrap(),
                            kernel.in_sphere(&simplex, &test).unwrap(),
                            "positive-oriented fast path must preserve AdaptiveKernel semantics"
                        );
                    }
                }

                #[test]
                fn [<test_adaptive_insphere_ $dim d_cospherical_nonzero>]() {
                    let kernel = AdaptiveKernel::<f64>::new();
                    let simplex = standard_simplex::<$dim>();
                    let test = cospherical_test::<$dim>();
                    let result = kernel.in_sphere(&simplex, &test).unwrap();
                    assert!(
                        result == 1 || result == -1,
                        "AdaptiveKernel insphere must never return 0, got {result}"
                    );
                }

                #[test]
                fn [<test_adaptive_insphere_ $dim d_cospherical_deterministic>]() {
                    let kernel = AdaptiveKernel::<f64>::new();
                    let simplex = standard_simplex::<$dim>();
                    let test = cospherical_test::<$dim>();
                    let first = kernel.in_sphere(&simplex, &test).unwrap();
                    let second = kernel.in_sphere(&simplex, &test).unwrap();
                    assert_eq!(first, second, "Degenerate insphere must be deterministic");
                }

                #[test]
                fn [<test_adaptive_insphere_ $dim d_orient_degenerate>]() {
                    // Degenerate simplex + off-plane test → orientation is
                    // degenerate but insphere determinant may not be.
                    let kernel = AdaptiveKernel::<f64>::new();
                    let simplex = degenerate_simplex::<$dim>();
                    let test = off_plane_test::<$dim>();
                    let result = kernel.in_sphere(&simplex, &test).unwrap();
                    assert!(
                        result == 1 || result == -1,
                        "Must resolve orient-degenerate insphere, got {result}"
                    );
                }

                #[test]
                fn [<test_adaptive_insphere_ $dim d_both_degenerate>]() {
                    // Degenerate simplex + coplanar test → both orientation
                    // and insphere determinants may be zero.
                    let kernel = AdaptiveKernel::<f64>::new();
                    let simplex = degenerate_simplex::<$dim>();
                    let test = coplanar_far_test::<$dim>();
                    let result = kernel.in_sphere(&simplex, &test).unwrap();
                    assert!(
                        result == 1 || result == -1,
                        "Must resolve both-degenerate insphere, got {result}"
                    );
                }
            }
        };
    }

    gen_adaptive_kernel_tests!(2);
    gen_adaptive_kernel_tests!(3);
    gen_adaptive_kernel_tests!(4);
    gen_adaptive_kernel_tests!(5);
    gen_adaptive_kernel_tests!(6);

    // =========================================================================
    // MACRO — Kernel Consistency Across All Three Implementations (2D–6D)
    // =========================================================================

    /// Verify that `FastKernel`, `RobustKernel`, and `AdaptiveKernel` agree on
    /// clearly non-degenerate inputs.
    macro_rules! gen_kernel_consistency_tests {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_kernel_consistency_ $dim d_orientation>]() {
                    let fast = FastKernel::<f64>::new();
                    let robust = RobustKernel::<f64>::new();
                    let adaptive = AdaptiveKernel::<f64>::new();
                    let simplex = standard_simplex::<$dim>();
                    let f = fast.orientation(&simplex).unwrap();
                    let r = robust.orientation(&simplex).unwrap();
                    let a = adaptive.orientation(&simplex).unwrap();
                    assert_eq!(f, r, "Fast vs Robust");
                    assert_eq!(f, a, "Fast vs Adaptive");
                }

                #[test]
                fn [<test_kernel_consistency_ $dim d_insphere>]() {
                    let fast = FastKernel::<f64>::new();
                    let robust = RobustKernel::<f64>::new();
                    let adaptive = AdaptiveKernel::<f64>::new();
                    let simplex = standard_simplex::<$dim>();
                    let test = inside_point::<$dim>();
                    let f = fast.in_sphere(&simplex, &test).unwrap();
                    let r = robust.in_sphere(&simplex, &test).unwrap();
                    let a = adaptive.in_sphere(&simplex, &test).unwrap();
                    assert_eq!(f, r, "Fast vs Robust");
                    assert_eq!(f, a, "Fast vs Adaptive");
                }
            }
        };
    }

    gen_kernel_consistency_tests!(2);
    gen_kernel_consistency_tests!(3);
    gen_kernel_consistency_tests!(4);
    gen_kernel_consistency_tests!(5);
    gen_kernel_consistency_tests!(6);

    #[test]
    fn test_adaptive_kernel_default_trait() {
        let _adaptive: AdaptiveKernel<f64> = AdaptiveKernel::default();
    }

    #[test]
    fn test_adaptive_kernel_wrong_point_count() {
        let kernel = AdaptiveKernel::<f64>::new();
        let points = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
        ];
        let wrong_count = CoordinateConversionError::InvalidSimplexPointCount {
            actual: 2,
            expected: 3,
            dimension: 2,
        };
        assert_eq!(kernel.orientation(&points), Err(wrong_count.clone()));

        let simplex = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
        ];
        let test = Point::try_new([0.5, 0.5]).expect("finite point coordinates");
        assert_eq!(kernel.in_sphere(&simplex, &test), Err(wrong_count));
    }

    // =========================================================================
    // SoS IDENTICAL-POINTS REGRESSION
    // =========================================================================

    /// Repeated coordinates remain ordered by their symbolic row identities.
    macro_rules! gen_sos_identical_points_test {
        ($dim:literal) => {
            pastey::paste! {
                #[test]
                fn [<test_adaptive_sos_identical_points_ $dim d>]() {
                    let kernel = AdaptiveKernel::<f64>::new();
                    let points: Vec<Point<$dim>> =
                        vec![Point::try_new([0.42; $dim]).expect("finite point coordinates"); $dim + 1];
                    let result = kernel.orientation(&points).unwrap();
                    assert_ne!(result, 0, "{}D: SoS must totalize the ordering", $dim);
                }
            }
        };
    }

    gen_sos_identical_points_test!(2);
    gen_sos_identical_points_test!(3);
    gen_sos_identical_points_test!(4);
    gen_sos_identical_points_test!(5);
    gen_sos_identical_points_test!(6);

    // =========================================================================
    // ExactPredicates MARKER TRAIT — COMPILE-TIME ASSERTIONS
    // =========================================================================

    /// Helper that requires `T: ExactPredicates<D>` — compilation succeeds only
    /// for types that implement the marker trait in the requested dimension.
    const fn assert_exact_predicates<T, const D: usize>()
    where
        T: ExactPredicates<D>,
    {
    }

    #[test]
    fn test_adaptive_kernel_implements_exact_predicates() {
        assert_exact_predicates::<AdaptiveKernel<f64>, 2>();
        assert_exact_predicates::<AdaptiveKernel<f64>, 5>();
        assert_exact_predicates::<AdaptiveKernel<f64>, 6>();
    }

    #[test]
    fn test_robust_kernel_implements_exact_predicates() {
        assert_exact_predicates::<RobustKernel<f64>, 2>();
        assert_exact_predicates::<RobustKernel<f64>, 5>();
        assert_exact_predicates::<RobustKernel<f64>, 6>();
    }

    #[test]
    fn test_fast_kernel_implements_exact_predicates_in_supported_dimensions() {
        assert_exact_predicates::<FastKernel<f64>, 0>();
        assert_exact_predicates::<FastKernel<f64>, 1>();
        assert_exact_predicates::<FastKernel<f64>, 2>();
        assert_exact_predicates::<FastKernel<f64>, 3>();
        assert_exact_predicates::<FastKernel<f64>, 4>();
        assert_exact_predicates::<FastKernel<f64>, 5>();
        assert_exact_predicates::<FastKernel<f64>, 6>();
    }
}
