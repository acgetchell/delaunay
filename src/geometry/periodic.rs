//! Validated periodic domains shared by geometry and topology.
//!
//! [`ToroidalDomain`] stores one finite,
//! strictly positive period per coordinate
//! axis, in the same units as the chart coordinates. Parse raw periods once
//! with [`ToroidalDomain::try_new`](crate::geometry::periodic::ToroidalDomain::try_new),
//! then reuse the domain for geometry and topology operations.
//!
//! For chart-local geometry, use
//! [`LabeledSimplexRealization::try_translated`](crate::geometry::realization::LabeledSimplexRealization::try_translated)
//! to shift a simplex by integer periods and
//! [`crate::geometry::realization::periodic_simplex_span`]
//! to find an axis spanning at least a full period. The domain proves period
//! validity; translations still check newly computed coordinate representability.

#![forbid(unsafe_code)]

use crate::core::util::DedupTolerance;
use crate::geometry::matrix::BigRational;
use crate::geometry::point::{Point, ValidatedCoordinates};
use std::array::from_fn;
use thiserror::Error;

/// Signed separation from the nearest image on one periodic axis. Convert
/// before subtracting so cancellation and large translations remain exact.
pub(crate) fn minimum_image_delta(delta: &BigRational, period: &BigRational) -> BigRational {
    delta - period * (delta / period).round()
}

/// Errors that can occur while parsing a toroidal fundamental domain.
///
/// Toroidal domains require every period to be finite and strictly positive.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{ToroidalDomain, ToroidalDomainError};
///
/// std::assert_matches!(
///     ToroidalDomain::<2>::try_new([1.0, 0.0]),
///     Err(ToroidalDomainError::InvalidPeriod { axis: 1, period })
///         if period.abs() < f64::EPSILON
/// );
/// ```
#[derive(Clone, Copy, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum ToroidalDomainError {
    /// A domain period was not finite and strictly positive.
    #[error("Invalid toroidal period {period:?} on axis {axis}; expected finite value > 0")]
    InvalidPeriod {
        /// Axis index containing the invalid period.
        axis: usize,
        /// Invalid period value.
        period: f64,
    },
}

/// Validated toroidal fundamental-domain periods.
///
/// This type carries the invariant that every period is finite and strictly
/// positive, so geometry and topology consumers can use the periods without
/// reparsing them.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::ToroidalDomain;
///
/// # fn main() -> Result<(), delaunay::prelude::geometry::ToroidalDomainError> {
/// let domain = ToroidalDomain::<2>::try_new([1.0, 2.0])?;
/// assert_eq!(domain.periods(), &[1.0, 2.0]);
/// # Ok(())
/// # }
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToroidalDomain<const D: usize> {
    periods: [f64; D],
}

// Construction excludes NaN, so equality of the stored periods is reflexive.
impl<const D: usize> Eq for ToroidalDomain<D> {}

impl<const D: usize> ToroidalDomain<D> {
    /// Store an equivalent site close to the origin so relative lattice
    /// offsets fit in the quotient. A negative remainder can be too small
    /// for the positive chart to represent, e.g. -2^-60 at period 1.
    pub(crate) fn insertion_representative(&self, point: &Point<D>) -> Point<D> {
        let coordinates = from_fn(|axis| {
            let period = self.periods[axis];
            let remainder = point.coords()[axis] % period;
            if remainder >= 0.0 {
                return remainder;
            }
            let positive = period + remainder;
            // If |remainder| >= period/2 the sum is exact. Otherwise
            // Sterbenz's lemma makes the reverse subtraction exact.
            if (positive - period).to_bits() == remainder.to_bits() {
                positive
            } else {
                remainder
            }
        });
        // Finite input and positive finite periods bound the magnitude
        // of both representatives by the corresponding period.
        Point::from_validated_coordinates(ValidatedCoordinates::from_prevalidated_finite_values(
            coordinates,
        ))
    }

    /// Compare in the quotient, including across a seam or several full periods.
    /// The input coordinates and the scale-aware tolerance are finite by construction.
    pub(crate) fn within_distance(
        &self,
        a: &Point<D>,
        b: &Point<D>,
        tolerance: DedupTolerance,
    ) -> bool {
        let exact = |x| BigRational::from_float(x).expect("finite coordinate or length");
        let tolerance = tolerance.get();
        let mut remaining = exact(tolerance) * exact(tolerance);
        for ((&x, &y), &period) in a.coords().iter().zip(b.coords()).zip(self.periods()) {
            let residual = minimum_image_delta(&(exact(x) - exact(y)), &exact(period));
            remaining -= &residual * &residual;
            if remaining < BigRational::ZERO {
                return false;
            }
        }
        true
    }

    /// Creates a validated toroidal domain from raw periods.
    ///
    /// # Errors
    ///
    /// Returns [`ToroidalDomainError::InvalidPeriod`] when any period is
    /// non-finite, zero, or negative.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::{ToroidalDomain, ToroidalDomainError};
    ///
    /// # fn main() -> Result<(), ToroidalDomainError> {
    /// let domain = ToroidalDomain::<2>::try_new([1.0, 2.0])?;
    /// assert_eq!(domain.periods(), &[1.0, 2.0]);
    ///
    /// std::assert_matches!(
    ///     ToroidalDomain::<2>::try_new([0.0, 2.0]),
    ///     Err(ToroidalDomainError::InvalidPeriod { axis: 0, period })
    ///         if period.abs() < f64::EPSILON
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub fn try_new(periods: [f64; D]) -> Result<Self, ToroidalDomainError> {
        for (axis, period) in periods.iter().copied().enumerate() {
            if !period.is_finite() || period <= 0.0 {
                return Err(ToroidalDomainError::InvalidPeriod { axis, period });
            }
        }
        Ok(Self { periods })
    }

    /// Creates a unit toroidal domain with period `1.0` on every axis.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::ToroidalDomain;
    ///
    /// let domain = ToroidalDomain::<3>::unit();
    /// assert_eq!(domain.periods(), &[1.0, 1.0, 1.0]);
    /// ```
    pub const fn unit() -> Self {
        Self { periods: [1.0; D] }
    }

    /// Returns the validated periods.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::ToroidalDomain;
    ///
    /// # fn main() -> Result<(), delaunay::prelude::geometry::ToroidalDomainError> {
    /// let domain = ToroidalDomain::<2>::try_new([2.0, 3.0])?;
    /// assert_eq!(domain.periods(), &[2.0, 3.0]);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn periods(&self) -> &[f64; D] {
        &self.periods
    }

    /// Returns the period for one axis.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::ToroidalDomain;
    ///
    /// # fn main() -> Result<(), delaunay::prelude::geometry::ToroidalDomainError> {
    /// let domain = ToroidalDomain::<2>::try_new([2.0, 3.0])?;
    /// assert_eq!(domain.period(0), Some(2.0));
    /// assert_eq!(domain.period(2), None);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn period(&self, axis: usize) -> Option<f64> {
        self.periods.get(axis).copied()
    }

    /// Consumes the domain and returns the validated raw periods.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::ToroidalDomain;
    ///
    /// # fn main() -> Result<(), delaunay::prelude::geometry::ToroidalDomainError> {
    /// let domain = ToroidalDomain::<2>::try_new([2.0, 3.0])?;
    /// assert_eq!(domain.into_periods(), [2.0, 3.0]);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn into_periods(self) -> [f64; D] {
        self.periods
    }
}

impl<const D: usize> TryFrom<[f64; D]> for ToroidalDomain<D> {
    type Error = ToroidalDomainError;

    fn try_from(value: [f64; D]) -> Result<Self, Self::Error> {
        Self::try_new(value)
    }
}

/// Wraps a coordinate into `[0, period)` for a validated finite positive period.
///
/// `rem_euclid` can round a tiny negative remainder up to `period`. That endpoint
/// represents the same periodic position as zero, but is outside the canonical
/// half-open chart. Exact negative multiples can produce `-0.0`. Give the
/// origin one bit representation across all period translations.
/// Non-finite inputs retain the arithmetic's NaN result. Fallible callers
/// must reject them before modifying caller-owned coordinates.
#[inline]
pub(crate) fn wrap_coordinate(value: f64, period: f64) -> f64 {
    let wrapped = value.rem_euclid(period);
    if wrapped == 0.0 || wrapped >= period {
        0.0
    } else {
        wrapped
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn check_insertion_representative<const D: usize>() {
        let domain = ToroidalDomain::unit();
        let tiny = -2.0_f64.powi(-60);
        let mut coords = [-130.25; D];
        coords[0] = tiny;
        let point = Point::try_new(coords).unwrap();
        let stored = domain.insertion_representative(&point);
        let mut expected = [0.75; D];
        expected[0] = tiny;
        assert_eq!(stored, Point::try_new(expected).unwrap());
        let zero = DedupTolerance::try_new(0.0).unwrap();
        assert!(domain.within_distance(&stored, &point, zero));
        expected[0] = 0.0;
        let seam = Point::try_new(expected).unwrap();
        assert!(!domain.within_distance(&stored, &seam, zero));
        assert!(domain.within_distance(
            &stored,
            &seam,
            DedupTolerance::try_new(tiny.abs()).unwrap()
        ));
    }

    macro_rules! representative_tests {
        ($($dim:literal),+) => { pastey::paste! { $(
            #[test]
            fn [<insertion_representative_preserves_seam_separation_ $dim d>]() {
                check_insertion_representative::<$dim>();
            }
        )+ } };
    }

    representative_tests!(2, 3, 4, 5);

    #[test]
    fn test_toroidal_domain_try_new_rejects_invalid_periods() {
        let zero = ToroidalDomain::<2>::try_new([1.0, 0.0]).unwrap_err();
        assert_matches!(
            zero,
            ToroidalDomainError::InvalidPeriod { axis: 1, period }
                if period.abs() < f64::EPSILON
        );

        let negative = ToroidalDomain::<2>::try_new([-1.0, 1.0]).unwrap_err();
        assert_matches!(
            negative,
            ToroidalDomainError::InvalidPeriod { axis: 0, period }
                if period < 0.0
        );

        let nan = ToroidalDomain::<2>::try_new([f64::NAN, 1.0]).unwrap_err();
        assert_matches!(
            nan,
            ToroidalDomainError::InvalidPeriod { axis: 0, period }
                if period.is_nan()
        );

        let infinite = ToroidalDomain::<2>::try_new([1.0, f64::INFINITY]).unwrap_err();
        assert_matches!(
            infinite,
            ToroidalDomainError::InvalidPeriod { axis: 1, period }
                if period.is_infinite()
        );
    }

    #[test]
    fn test_toroidal_domain_try_from_and_into_periods_preserve_validation() {
        let periods = [1.0, 2.0, 4.0];
        let domain = ToroidalDomain::<3>::try_from(periods).unwrap();
        let expected_bits = periods.map(f64::to_bits);
        assert_eq!(domain.periods().map(f64::to_bits), expected_bits);
        assert_eq!(domain.into_periods().map(f64::to_bits), expected_bits);

        let invalid = ToroidalDomain::<3>::try_from([1.0, f64::NEG_INFINITY, 4.0]).unwrap_err();
        assert_matches!(
            invalid,
            ToroidalDomainError::InvalidPeriod { axis: 1, period }
                if period.is_infinite() && period.is_sign_negative()
        );
    }
}
