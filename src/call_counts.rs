//! Opt-in operation counts for a single thread. Requires `count-calls`.
//!
//! Counts include rejected calls and nested operations. Read each worker's
//! counters separately. Collect timings in a separate uninstrumented build.
//!
//! # Examples
//!
//! ```rust
//! use delaunay::call_counts::{self, Dimension, Operation};
//! use delaunay::prelude::geometry::{CircumcenterError, Point, simplex_volume};
//!
//! # fn main() -> Result<(), CircumcenterError> {
//! let points = [Point::try_new([0., 0.])?, Point::try_new([1., 0.])?, Point::try_new([0., 1.])?];
//! call_counts::reset();
//! assert_eq!(simplex_volume(&points)?, 0.5);
//! let counts = call_counts::take();
//! assert_eq!(counts.get(Operation::SimplexVolume, Dimension::Exact(2)), 1);
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

use std::array::from_fn;
use std::cell::Cell;

/// Production operations tracked by the profiling build.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Operation {
    /// Entries to `contains_vertex`.
    ContainsVertex,
    /// Entries to `simplex_keys`.
    IncidentSimplices,
    /// Visits to repair trace groups before subscriber filtering.
    /// Queue seed counts and their sample count as one group. A skipped flip's
    /// reason and its associated context likewise count together.
    RepairTrace,
    /// Entries to `hilbert_quantize_batch_in_range`.
    HilbertBatch,
    /// Entries to `parse_hilbert_bounds`.
    HilbertBounds,
    /// Entries to `try_hilbert_quantize`.
    HilbertQuantize,
    /// Entries to `try_hilbert_index`.
    HilbertIndex,
    /// Entries to `radius_ratio`.
    RadiusRatio,
    /// Entries to `normalized_volume`.
    NormalizedVolume,
    /// Entries to `scale_aware_epsilon`.
    ScaleAwareEpsilon,
    /// Entries to `simplex_volume`.
    SimplexVolume,
    /// Entries to `factor_gram`.
    FactorGram,
    /// Entries to `inradius`.
    Inradius,
    /// Entries to `circumradius`.
    Circumradius,
    /// Entries to `simplex_orientation`.
    Orientation,
    /// Entries to `insphere`.
    Insphere,
    /// Entries to `relative_insphere_determinant_sign`.
    RelativeDeterminant,
    /// Exact fallback within the relative in-sphere determinant.
    ExactDeterminant,
}

const OPERATIONS: &[Operation] = &[
    Operation::ContainsVertex,
    Operation::IncidentSimplices,
    Operation::RepairTrace,
    Operation::HilbertBatch,
    Operation::HilbertBounds,
    Operation::HilbertQuantize,
    Operation::HilbertIndex,
    Operation::RadiusRatio,
    Operation::NormalizedVolume,
    Operation::ScaleAwareEpsilon,
    Operation::SimplexVolume,
    Operation::FactorGram,
    Operation::Inradius,
    Operation::Circumradius,
    Operation::Orientation,
    Operation::Insphere,
    Operation::RelativeDeterminant,
    Operation::ExactDeterminant,
];

// Keep higher dimensions visible without unbounded storage on the hot path.
const MAX_DIMENSION: usize = 6;
const BUCKETS: usize = MAX_DIMENSION + 3;

/// Dimension bucket for an operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dimension {
    /// A dimension from zero through six.
    Exact(usize),
    /// All higher dimensions combined.
    Higher,
    /// A helper with no dimension parameter.
    Independent,
}

impl Dimension {
    /// Keep high dimensions and dimensionless operations in distinct bounded slots.
    const fn index(self) -> usize {
        match self {
            Self::Exact(d) if d <= MAX_DIMENSION => d,
            Self::Exact(_) | Self::Higher => MAX_DIMENSION + 1,
            Self::Independent => MAX_DIMENSION + 2,
        }
    }
}

thread_local! {
    static COUNTS: [[Cell<u64>; BUCKETS]; OPERATIONS.len()] =
        const { [const { [const { Cell::new(0) }; BUCKETS] }; OPERATIONS.len()] };
}

impl Operation {
    /// Count on the calling thread and saturate so long runs cannot wrap to zero.
    pub(crate) fn record(self, dimension: Option<usize>) {
        let bucket = dimension.map_or(Dimension::Independent, Dimension::Exact);
        COUNTS.with(|counts| {
            let value = &counts[self as usize][bucket.index()];
            value.set(value.get().saturating_add(1));
        });
    }
}

/// Counts since the last reset or snapshot, saturating at `u64::MAX`.
///
/// # Examples
///
/// ```rust
/// use delaunay::call_counts::{reset, take};
/// use delaunay::prelude::geometry::simplex_volume;
///
/// reset();
/// assert!(simplex_volume::<2>(&[]).is_err());
/// let interval = take();
/// assert!(interval.iter().next().is_some());
/// assert!(take().iter().next().is_none());
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CallCounts {
    values: [[u64; BUCKETS]; OPERATIONS.len()],
}

impl CallCounts {
    /// Returns a bucket's count. Dimensions above six share the higher bucket.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::call_counts::{Dimension, Operation, reset, take};
    /// use delaunay::prelude::geometry::simplex_volume;
    ///
    /// reset();
    /// assert!(simplex_volume::<3>(&[]).is_err());
    /// let counts = take();
    /// assert_eq!(counts.get(Operation::SimplexVolume, Dimension::Exact(3)), 1);
    /// assert_eq!(counts.get(Operation::SimplexVolume, Dimension::Exact(2)), 0);
    /// ```
    #[must_use]
    pub const fn get(&self, operation: Operation, dimension: Dimension) -> u64 {
        self.values[operation as usize][dimension.index()]
    }

    /// Visits nonzero counts in operation and dimension order.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::call_counts::{Dimension, Operation, reset, take};
    /// use delaunay::prelude::geometry::simplex_volume;
    ///
    /// reset();
    /// assert!(simplex_volume::<3>(&[]).is_err());
    /// assert!(simplex_volume::<2>(&[]).is_err());
    /// let counts = take();
    /// assert!(counts.iter().eq([
    ///     (Operation::SimplexVolume, Dimension::Exact(2), 1),
    ///     (Operation::SimplexVolume, Dimension::Exact(3), 1),
    /// ]));
    /// ```
    pub fn iter(&self) -> impl Iterator<Item = (Operation, Dimension, u64)> + '_ {
        OPERATIONS.iter().copied().flat_map(move |op| {
            (0..=MAX_DIMENSION)
                .map(Dimension::Exact)
                .chain([Dimension::Higher, Dimension::Independent])
                .filter_map(move |d| {
                    let n = self.get(op, d);
                    (n != 0).then_some((op, d, n))
                })
        })
    }
}

/// Returns the calling thread's counters and clears them for the next phase.
///
/// # Examples
///
/// ```rust
/// use delaunay::call_counts::take;
/// use delaunay::prelude::geometry::simplex_volume;
///
/// assert!(simplex_volume::<2>(&[]).is_err());
/// let first = take();
/// assert_eq!(take().iter().count(), 0);
/// assert!(first.iter().next().is_some());
/// ```
#[must_use]
pub fn take() -> CallCounts {
    COUNTS.with(|counts| CallCounts {
        values: from_fn(|op| from_fn(|d| counts[op][d].take())),
    })
}

/// Starts a fresh interval on this thread, discarding previous counts.
///
/// # Examples
///
/// ```rust
/// use delaunay::call_counts::{reset, take};
/// use delaunay::prelude::geometry::simplex_volume;
///
/// assert!(simplex_volume::<2>(&[]).is_err());
/// reset();
/// assert_eq!(take().iter().count(), 0);
/// ```
pub fn reset() {
    let _ = take();
}

#[cfg(test)]
mod tests {
    use super::{COUNTS, Dimension, OPERATIONS, Operation, reset, take};
    use crate::core::util::hilbert::{HilbertBitDepth, try_hilbert_quantize};
    use crate::geometry::{InSphere, Point, insphere};
    use std::thread::spawn;

    /// Equal predicate results can take different paths through the exact fallback.
    #[test]
    fn counters_distinguish_exact_and_short_circuit() {
        let points = [[0., 0.], [1., 0.], [0., 1.]].map(|p| Point::try_new(p).unwrap());
        reset();
        for query in [points[0], Point::try_new([1., 1.]).unwrap()] {
            assert_eq!(insphere(&points, query).unwrap(), InSphere::BOUNDARY);
        }
        let counts = take();
        let d = Dimension::Exact(2);
        assert_eq!(counts.get(Operation::Insphere, d), 2);
        assert_eq!(counts.get(Operation::RelativeDeterminant, d), 1);
        assert_eq!(counts.get(Operation::ExactDeterminant, d), 1);
        assert_eq!(take().iter().count(), 0);
    }

    /// Rejected inputs still count as attempts, and neither outcome leaks across threads.
    #[test]
    fn rejected_and_successful_calls_belong_to_the_calling_thread() {
        let bits = HilbertBitDepth::try_new(4).unwrap();
        reset();
        assert!(try_hilbert_quantize(&[0.; 2], (1., 0.), bits).is_err());
        let other = spawn(move || {
            assert_eq!(take().iter().count(), 0);
            assert_eq!(
                try_hilbert_quantize(&[0.; 3], (0., 1.), bits).unwrap(),
                [0; 3]
            );
            take()
        })
        .join()
        .unwrap();
        let here = take();
        for (counts, d) in [(here, 2), (other, 3)] {
            assert_eq!(
                counts.get(Operation::HilbertBounds, Dimension::Independent),
                1
            );
            assert_eq!(
                counts.get(Operation::HilbertQuantize, Dimension::Exact(d)),
                1
            );
            assert_eq!(counts.iter().count(), 2);
        }
    }

    /// A full bucket must neither wrap nor corrupt adjacent dimensions or the next snapshot.
    #[test]
    fn buckets_are_disjoint_saturating_and_resettable() {
        reset();
        let op = Operation::SimplexVolume;
        COUNTS.with(|counts| counts[op as usize][0].set(u64::MAX));
        for d in [0, 6, 7, usize::MAX] {
            op.record(Some(d));
        }
        let counts = take();
        assert_eq!(counts.get(op, Dimension::Exact(0)), u64::MAX);
        assert_eq!(counts.get(op, Dimension::Exact(6)), 1);
        assert_eq!(counts.get(op, Dimension::Higher), 2);
        assert_eq!(counts.get(op, Dimension::Independent), 0);
        for (i, &operation) in OPERATIONS.iter().enumerate() {
            assert_eq!(operation as usize, i);
            operation.record(Some(4));
        }
        assert_eq!(take().iter().count(), OPERATIONS.len());
        op.record(Some(5));
        reset();
        assert_eq!(take().iter().count(), 0);
    }
}
