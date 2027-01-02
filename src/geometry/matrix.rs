//! Finite binary64 and exact rational matrix operations.
//!
//! This module is Delaunay's boundary around the stack-allocated linear algebra
//! functionality provided by `la-stack`.  Geometry code should depend on the
//! local [`Matrix`] alias, checked access helpers, and
//! error conversions here rather than reaching into `la-stack` internals
//! directly.
//!
//! Keeping that shim in one file preserves a narrow API boundary: `la-stack`
//! can evolve its dispatch macros, exact-arithmetic fallbacks, tolerance names,
//! and diagnostic variants while the rest of Delaunay keeps speaking in
//! geometry-level concepts such as predicate matrices, checked active blocks,
//! and public construction errors.
//!
//! Delaunay assembles geometric coefficients and interprets predicate signs;
//! `la-stack` owns interval arithmetic, certified vector reductions, and exact
//! matrix elimination. Already-derived rational inputs
//! stay exact through `RationalMatrix` and `RationalVector`, with explicit
//! rounding only at a public coordinate boundary.
//! Provisional intersection bases use backend LU, Gram construction, and
//! checked dot products; their tolerance and exact certificate checks remain
//! geometry policy. The backend also owns rectangular column-basis selection,
//! rational dot products, and sparse-polynomial determinants; geometry owns
//! their admission rules and symbolic perturbation order.
//!
//! Provisional LP directions use [`Matrix::solve_direct`] for correctly rounded
//! components through order five and [`Matrix::solve`] at larger orders. The
//! basis has already passed a scale-aware pivot check. Neither solver can
//! restore bits lost while assembling a system. Circumcenters use a nonzero
//! LU tolerance and rebuild uncertain systems from the original points.
//!
//! Spherical projection and radius checks use [`la_stack::norm_factors`]
//! directly on ambient slices, avoiding an unrepresentable full length.
//! Fixed-size distances use [`la_stack::Vector::norm`], which can return a finite
//! length even when its square overflows. Rounded squared quantities use
//! [`la_stack::Vector::norm_squared`]. Exact lifting forms squares from rational
//! source coordinates. The former `geometry::util::{hypot,
//! squared_norm}` helpers and their prelude exports have been removed. Downstream
//! callers replacing those imports must declare their own direct `la-stack`
//! dependency. Construct a vector with [`la_stack::Vector::try_new`], choose
//! the length or squared length above, and handle the typed backend errors.
//!
//! The former `determinant(&matrix)` helper has also been removed. Use
//! [`Matrix::det`] for a floating-point estimate, preserving numerical
//! singularity errors, or [`Matrix::det_sign_exact`] when an exact sign or
//! exact singularity classification is required.

#![forbid(unsafe_code)]

use core::array::from_fn;

/// Typed errors from the stack-allocated linear algebra backend.
///
/// Delaunay re-exports this backend error type at the matrix boundary so public
/// geometry errors can preserve exact failure context without
/// exposing the rest of `la-stack` to downstream callers.
pub use la_stack::LaError;
pub(crate) use la_stack::{
    BigRational, DEFAULT_SINGULAR_TOL, DeterminantSign, ExactF64Conversion, Interval,
    IntervalDeterminantSign, IntervalMatrix, RationalMatrix, RationalVector, Signed,
    SingularityReason, Tolerance, Vector as LaVector, gram_matrix,
};
use la_stack::{MAX_STACK_MATRIX_DISPATCH_DIM, Matrix as LaMatrix};
use thiserror::Error;

/// Stack-matrix dispatch limit.
///
/// This is chosen so that common predicate matrices can be built as:
/// - orientation: (D+1)×(D+1)
/// - relative-coordinate insphere: (D+1)×(D+1)
///
/// With `MAX_STACK_MATRIX_DIM = 7`, the relative predicate supports through
/// `D = 6`. Absolute lifted matrices still require `D+2` rows and therefore
/// have a lower stack limit.
pub const MAX_STACK_MATRIX_DIM: usize = MAX_STACK_MATRIX_DISPATCH_DIM;

/// Stack-allocated matrix type used by this crate for fixed-size linear algebra.
///
/// This alias is Delaunay's public matrix boundary around `la-stack`: callers
/// can build small matrices for diagnostics and helper APIs without depending
/// on backend module paths.
pub type Matrix<const D: usize> = LaMatrix<D>;

/// Error type for matrix operations.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::MatrixError;
///
/// let err = MatrixError::SingularMatrix;
/// std::assert_matches!(err, MatrixError::SingularMatrix);
/// ```
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum MatrixError {
    /// Matrix is singular.
    #[error("Matrix is singular!")]
    SingularMatrix,
    /// Matrix row or column index is outside the concrete stack matrix.
    #[error("matrix index out of bounds: ({row}, {column}) for {dimension}x{dimension}")]
    OutOfBounds {
        /// Requested row index.
        row: usize,
        /// Requested column index.
        column: usize,
        /// Concrete matrix dimension.
        dimension: usize,
    },
}

/// Error type for stack-matrix dispatch and active-block access.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub(crate) enum StackMatrixDispatchError {
    /// The requested matrix size is not supported by the stack-matrix dispatcher.
    #[error("unsupported stack matrix size: {k} (max {max})")]
    UnsupportedDim {
        /// Requested matrix dimension.
        k: usize,
        /// Maximum supported matrix dimension.
        max: usize,
    },
    /// The requested active block size does not match the concrete matrix type.
    #[error("active matrix block size {k} does not match concrete matrix dimension {dim}")]
    ActiveBlockDimensionMismatch {
        /// Requested active matrix dimension.
        k: usize,
        /// Concrete matrix dimension.
        dim: usize,
    },
    /// A linear algebra error originating from `la-stack`.
    #[error(transparent)]
    La {
        /// Typed source error from the linear algebra backend.
        source: LaError,
    },
    /// A matrix access failed inside a dispatched stack-matrix operation.
    #[error(transparent)]
    Matrix {
        /// Typed source error from matrix operations.
        #[from]
        source: MatrixError,
    },
}

impl From<LaError> for StackMatrixDispatchError {
    fn from(source: LaError) -> Self {
        match source {
            LaError::UnsupportedDimension { requested, max, .. } => {
                Self::UnsupportedDim { k: requested, max }
            }
            LaError::IndexOutOfBounds { row, col, dim, .. } => Self::Matrix {
                source: MatrixError::OutOfBounds {
                    row,
                    column: col,
                    dimension: dim,
                },
            },
            source => Self::La { source },
        }
    }
}

/// Write one finite entry into a stack matrix, preserving backend diagnostics.
///
/// This wrapper is the boundary where predicate matrix construction rejects
/// non-finite values and out-of-bounds indices before later determinant stages
/// can accidentally classify invalid matrix state as geometric degeneracy.
#[inline]
pub(crate) fn matrix_set<const D: usize>(
    m: &mut Matrix<D>,
    row: usize,
    column: usize,
    value: f64,
) -> Result<(), StackMatrixDispatchError> {
    m.set(row, column, value).map_err(Into::into)
}

/// Solves original finite binary64 equations exactly, without first allocating
/// dynamic rational rows. Shared-face constraints through D=8 need order eight;
/// derived rational LP coefficients use their separate exact-input adapter.
pub(crate) fn solve_exact_runtime_system(
    matrix: &[Vec<f64>],
    rhs: &[f64],
) -> Option<Result<Vec<BigRational>, StackMatrixDispatchError>> {
    let dimension = rhs.len();
    if matrix.len() != dimension || matrix.iter().any(|row| row.len() != dimension) {
        return None;
    }
    if dimension == 8 {
        return Some(solve_exact_f64_basis(Matrix::<8>::zero(), matrix, rhs));
    }
    Some(la_stack::try_with_stack_matrix!(
        dimension,
        |stack_matrix| -> _ { solve_exact_f64_basis(stack_matrix, matrix, rhs) }
    ))
}

/// Adapts an admitted original-coordinate system to the exact binary64 solver.
fn solve_exact_f64_basis<const N: usize>(
    _shape: Matrix<N>,
    rows: &[Vec<f64>],
    rhs: &[f64],
) -> Result<Vec<BigRational>, StackMatrixDispatchError> {
    let matrix = Matrix::<N>::try_from_rows(from_fn(|i| from_fn(|j| rows[i][j])))?;
    let rhs = LaVector::try_new(from_fn(|index| rhs[index]))?;
    matrix
        .solve_exact(rhs)
        .map(|solution| solution.into_array().into_iter().collect())
        .map_err(Into::into)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::{Matrix, StackMatrixDispatchError};

    /// Keeps checked matrix reads available to predicate diagnostics in unit tests.
    pub(crate) fn matrix_get<const D: usize>(
        matrix: &Matrix<D>,
        row: usize,
        column: usize,
    ) -> Result<f64, StackMatrixDispatchError> {
        matrix.try_get(row, column).map_err(Into::into)
    }

    /// Dispatch a runtime `k` to a stack-allocated matrix for concise unit tests.
    macro_rules! with_la_stack_matrix {
        ($k:expr, |$m:ident| $body:block) => {{
            la_stack::try_with_stack_matrix!($k, |mut $m| -> Result<_, la_stack::LaError> {
                Ok($body)
            })
            .expect("test requested an unsupported stack matrix size")
        }};
    }

    pub(crate) use with_la_stack_matrix;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::assert_matches;

    #[test]
    fn stack_matrix_dispatch_preserves_unsupported_dimension() {
        let k = MAX_STACK_MATRIX_DIM + 1;
        let res: Result<(), StackMatrixDispatchError> =
            la_stack::try_with_stack_matrix!(k, |_| -> _ { Ok(()) });
        assert_matches!(
            res,
            Err(StackMatrixDispatchError::UnsupportedDim {
                k: requested,
                max
            }) if requested == k && max == MAX_STACK_MATRIX_DIM
        );
    }

    #[test]
    fn solve_exact_runtime_system_rejects_malformed_shapes() {
        assert_eq!(
            solve_exact_runtime_system(&[vec![1.0, 0.0]], &[1.0, 0.0]),
            None
        );
        assert_eq!(
            solve_exact_runtime_system(&[vec![1.0], vec![0.0, 1.0]], &[1.0, 0.0]),
            None
        );
    }

    #[test]
    fn solve_exact_runtime_system_order_eight_preserves_rational_solution() {
        // 3*x[i] + 3*x[i+1] = 2*i+3, with 3*x[7] = 8.
        // Rotating the equations forces pivoting without changing x[i]=(i+1)/3.
        let mut matrix = vec![vec![0.0; 8]; 8];
        for (index, row) in matrix.iter_mut().enumerate() {
            row[index] = 3.0;
            if index + 1 < 8 {
                row[index + 1] = 3.0;
            }
        }
        let mut rhs = vec![3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 8.0];
        matrix.rotate_left(1);
        rhs.rotate_left(1);

        let solution = solve_exact_runtime_system(&matrix, &rhs)
            .expect("order eight is supported")
            .expect("triangular equations remain invertible after row permutation");
        let expected: Vec<_> = (1..=8)
            .map(|numerator| BigRational::new(numerator.into(), 3.into()))
            .collect();
        assert_eq!(solution, expected);
    }

    #[test]
    fn solve_exact_runtime_system_order_eight_retains_singularity_context() {
        let mut matrix = vec![vec![0.0; 8]; 8];
        for (index, row) in matrix.iter_mut().enumerate() {
            row[index] = 1.0;
        }
        matrix[7] = matrix[0].clone();

        assert_eq!(
            solve_exact_runtime_system(&matrix, &[1.0; 8]),
            Some(Err(StackMatrixDispatchError::La {
                source: LaError::singular_exact(7),
            }))
        );
    }

    #[test]
    fn solve_exact_runtime_system_order_eight_rejects_non_finite_coefficients() {
        let mut matrix = vec![vec![0.0; 8]; 8];
        for (index, row) in matrix.iter_mut().enumerate() {
            row[index] = 1.0;
        }
        matrix[2][5] = f64::INFINITY;

        assert_eq!(
            solve_exact_runtime_system(&matrix, &[1.0; 8]),
            Some(Err(StackMatrixDispatchError::La {
                source: LaError::non_finite_input_matrix(2, 5),
            }))
        );
    }

    #[test]
    fn la_index_error_maps_to_matrix_error_with_context() {
        let err = StackMatrixDispatchError::from(LaError::index_out_of_bounds(3, 4, 2));

        assert_eq!(
            err,
            StackMatrixDispatchError::Matrix {
                source: MatrixError::OutOfBounds {
                    row: 3,
                    column: 4,
                    dimension: 2,
                },
            }
        );
    }

    #[test]
    fn stack_matrix_dispatch_error_clones_and_displays_la_error_source() {
        let source = LaError::singular_exact(3);
        let error = StackMatrixDispatchError::La { source };

        assert_eq!(error.clone(), error);
        assert_eq!(error.to_string(), source.to_string());
    }

    #[test]
    fn matrix_set_returns_error_on_out_of_bounds_index() {
        let mut matrix = Matrix::<2>::zero();
        let err = matrix_set(&mut matrix, 0, 2, 1.0).unwrap_err();
        assert_eq!(
            err,
            StackMatrixDispatchError::Matrix {
                source: MatrixError::OutOfBounds {
                    row: 0,
                    column: 2,
                    dimension: 2,
                },
            }
        );
    }
}
