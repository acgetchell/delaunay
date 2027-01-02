//! Vertex deduplication utilities.

#![forbid(unsafe_code)]

use core::cmp::Ordering;

use thiserror::Error;

use crate::core::vertex::Vertex;
use crate::geometry::point::{DistanceRequirement, compare_distance};
use crate::geometry::traits::coordinate::OrderedEq;

/// Errors returned by fallible vertex deduplication helpers.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeduplicationError {
    /// Epsilon must be non-negative for distance-based deduplication.
    #[error("epsilon must be non-negative")]
    NegativeEpsilon,

    /// Epsilon must be finite for distance-based deduplication.
    #[error("epsilon must be finite")]
    NonFiniteEpsilon,
}

/// Non-negative finite Euclidean tolerance for epsilon deduplication.
///
/// This is the proof-carrying value stored by [`DedupPolicy::Epsilon`](crate::DedupPolicy::Epsilon).
/// Construct it with [`Self::try_new`] at raw numeric boundaries; after
/// construction, [`Self::get`] is infallible.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{DedupPolicy, DedupTolerance};
///
/// # fn main() -> Result<(), delaunay::prelude::construction::DeduplicationError> {
/// let tolerance = DedupTolerance::try_new(1.0e-9)?;
/// let policy = DedupPolicy::epsilon(tolerance);
///
/// assert_eq!(tolerance.get(), 1.0e-9);
/// std::assert_matches!(policy, DedupPolicy::Epsilon { .. });
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[must_use]
pub struct DedupTolerance(f64);

impl DedupTolerance {
    /// Relative length-scale threshold for incremental duplicate detection.
    pub(crate) const DEFAULT_RELATIVE: Self = Self(1.0e-10);

    /// Parses a raw `f64` into a non-negative finite deduplication tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`DeduplicationError::NonFiniteEpsilon`] for NaN or infinite
    /// values, and [`DeduplicationError::NegativeEpsilon`] for negative values.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{DeduplicationError, DedupTolerance};
    ///
    /// std::assert_matches!(
    ///     DedupTolerance::try_new(-1.0),
    ///     Err(DeduplicationError::NegativeEpsilon)
    /// );
    /// ```
    #[inline]
    pub fn try_new(tolerance: f64) -> Result<Self, DeduplicationError> {
        if !tolerance.is_finite() {
            return Err(DeduplicationError::NonFiniteEpsilon);
        }

        if tolerance < 0.0 {
            return Err(DeduplicationError::NegativeEpsilon);
        }

        Ok(Self(if tolerance == 0.0 { 0.0 } else { tolerance }))
    }

    /// Returns the validated non-negative finite tolerance.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::DedupTolerance;
    ///
    /// # fn main() -> Result<(), delaunay::prelude::construction::DeduplicationError> {
    /// let tolerance = DedupTolerance::try_new(0.25)?;
    /// assert_eq!(tolerance.get(), 0.25);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for DedupTolerance {
    type Error = DeduplicationError;

    fn try_from(tolerance: f64) -> Result<Self, Self::Error> {
        Self::try_new(tolerance)
    }
}

/// Filters vertices to remove exact coordinate duplicates.
///
/// Uses `OrderedFloat`-based comparison to detect exact floating-point matches.
/// This treats NaN as equal to NaN and +0.0 as equal to -0.0, which is appropriate
/// for deduplication. More strict than epsilon-based comparison.
///
/// # Complexity
///
/// O(n²) where n is the number of vertices. This is acceptable for small to moderate
/// vertex counts (hundreds to low thousands). For very large point clouds, consider
/// spatial indexing structures or sorting-based approaches.
///
/// # Arguments
///
/// * `vertices` - Slice of vertices to deduplicate
///
/// # Returns
///
/// A new vector containing only unique vertices (by coordinates). The first
/// occurrence of each unique coordinate is kept.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::construction::{Vertex, dedup_vertices_exact, vertex};
///
/// # fn main() -> Result<(), delaunay::prelude::geometry::CoordinateConversionError> {
/// let v1: Vertex<(), 2> = vertex![0.0, 0.0]?;
/// let v2: Vertex<(), 2> = vertex![0.0, 0.0]?; // Duplicate
/// let v3: Vertex<(), 2> = vertex![1.0, 1.0]?;
///
/// let vertices = vec![v1, v2, v3];
/// let unique = dedup_vertices_exact(&vertices);
/// assert_eq!(unique.len(), 2); // Only v1 and v3
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn dedup_vertices_exact<U, const D: usize>(vertices: &[Vertex<U, D>]) -> Vec<Vertex<U, D>>
where
    U: Clone,
{
    let mut unique: Vec<Vertex<U, D>> = Vec::with_capacity(vertices.len());

    for v in vertices {
        if unique
            .iter()
            .any(|u| coords_equal_exact(v.point().coords(), u.point().coords()))
        {
            continue;
        }

        unique.push(v.clone());
    }

    unique
}

/// Filters vertices to remove near-duplicates within epsilon tolerance.
///
/// Uses Euclidean distance to detect vertices within `epsilon` of each other.
/// This is more lenient than exact comparison and helps prevent numerical issues
/// from near-duplicate insertions.
/// Distance is compared exactly for the stored binary64 coordinates and
/// threshold. A distance equal to the threshold keeps the vertex.
///
/// # Complexity
///
/// O(n²) where n is the number of vertices. This is acceptable for small to moderate
/// vertex counts (hundreds to low thousands). For very large point clouds, consider
/// spatial indexing structures (e.g., k-d tree, octree) for efficient nearest-neighbor queries.
///
/// # Arguments
///
/// * `vertices` - Slice of vertices to deduplicate
/// * `epsilon` - Distance threshold below which vertices are considered duplicates
///
/// Use [`dedup_vertices_epsilon`] if you already have a [`DedupTolerance`].
///
/// # Errors
///
/// Returns [`DeduplicationError::NegativeEpsilon`] when `epsilon` is negative.
/// Returns [`DeduplicationError::NonFiniteEpsilon`] when `epsilon` is NaN or
/// infinite.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DeduplicationError, try_dedup_vertices_epsilon, vertex,
/// };
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Source(#[from] DeduplicationError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let vertices = vec![
///     vertex![0.0, 0.0]?,
///     vertex![0.0, 0.0]?,
///     vertex![1.0, 0.0]?,
/// ];
///
/// let deduped = try_dedup_vertices_epsilon(&vertices, 1e-9)?;
/// assert_eq!(deduped.len(), 2);
///
/// std::assert_matches!(
///     try_dedup_vertices_epsilon(&vertices, f64::NAN),
///     Err(DeduplicationError::NonFiniteEpsilon)
/// );
/// # Ok(())
/// # }
/// ```
pub fn try_dedup_vertices_epsilon<U, const D: usize>(
    vertices: &[Vertex<U, D>],
    epsilon: f64,
) -> Result<Vec<Vertex<U, D>>, DeduplicationError>
where
    U: Clone,
{
    let tolerance = DedupTolerance::try_new(epsilon)?;
    Ok(dedup_vertices_epsilon(vertices, tolerance))
}

/// Removes near-duplicate vertices using a validated Euclidean tolerance.
///
/// Visits vertices in input order, cloning a vertex and its payload only if
/// its distance from every retained vertex is at least `epsilon`. A zero
/// tolerance keeps all vertices, including exact duplicates. To remove those
/// by coordinate equality, use [`dedup_vertices_exact`].
///
/// This quadratic scan uses the same exact distance comparison as
/// [`try_dedup_vertices_epsilon`], which accepts a raw threshold.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DedupPolicy, DedupTolerance, dedup_vertices_epsilon, vertex,
/// };
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Tolerance(#[from] delaunay::prelude::construction::DeduplicationError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let vertices = [vertex![0.0, 0.0]?, vertex![0.1, 0.0]?];
/// let tolerance = DedupTolerance::try_new(0.5)?;
/// let unique = dedup_vertices_epsilon(&vertices, tolerance);
/// assert_eq!(unique.len(), 1);
/// let policy = DedupPolicy::epsilon(tolerance);
/// std::assert_matches!(policy, DedupPolicy::Epsilon { .. });
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn dedup_vertices_epsilon<U, const D: usize>(
    vertices: &[Vertex<U, D>],
    epsilon: DedupTolerance,
) -> Vec<Vertex<U, D>>
where
    U: Clone,
{
    let mut unique: Vec<Vertex<U, D>> = Vec::with_capacity(vertices.len());

    for v in vertices {
        if unique
            .iter()
            .any(|u| coords_within_epsilon(v.point().coords(), u.point().coords(), epsilon))
        {
            continue;
        }

        unique.push(v.clone());
    }

    unique
}

/// Filters vertices to exclude those matching reference coordinates.
///
/// Useful for removing vertices that coincide with an initial simplex or other
/// fixed reference points. Uses `OrderedFloat`-based exact comparison (NaN-aware).
///
/// # Complexity
///
/// O(n·m) where n is the number of vertices and m is the number of reference vertices.
/// Typically m is small (D+1 for an initial simplex in dimension D), making this effectively
/// O(n) in practice.
///
/// # Arguments
///
/// * `vertices` - Slice of vertices to filter
/// * `reference` - Reference vertices to exclude matches against
///
/// # Returns
///
/// A new vector containing only vertices whose coordinates don't match any
/// reference vertex coordinates.
///
/// # Examples
///
/// ```
/// use delaunay::prelude::construction::{Vertex, filter_vertices_excluding, vertex};
///
/// # fn main() -> Result<(), delaunay::prelude::geometry::CoordinateConversionError> {
/// let v1: Vertex<(), 2> = vertex![0.0, 0.0]?;
/// let v2: Vertex<(), 2> = vertex![1.0, 1.0]?;
///
/// let reference = vec![v1]; // Exclude origin
/// let vertices = vec![v1, v2];
///
/// let filtered = filter_vertices_excluding(&vertices, &reference);
/// assert_eq!(filtered.len(), 1); // Only v2 remains
/// # Ok(())
/// # }
/// ```
pub fn filter_vertices_excluding<U, const D: usize>(
    vertices: &[Vertex<U, D>],
    reference: &[Vertex<U, D>],
) -> Vec<Vertex<U, D>>
where
    U: Clone,
{
    let mut filtered = Vec::with_capacity(vertices.len());

    for v in vertices {
        if reference
            .iter()
            .any(|ref_v| coords_equal_exact(v.point().coords(), ref_v.point().coords()))
        {
            continue;
        }

        filtered.push(v.clone());
    }

    filtered
}

/// Check if two coordinate arrays are exactly equal.
///
/// Uses `OrderedEq` which provides NaN-aware equality comparison.
/// For f64, this ensures consistent comparison including special values.
#[inline]
pub(crate) fn coords_equal_exact<const D: usize>(a: &[f64; D], b: &[f64; D]) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| x.ordered_eq(y))
}

/// Reject distant pairs without forming a squared norm. Rounding is monotone
/// and the threshold is representable, so only a strict gap certifies separation.
#[expect(
    clippy::inline_always,
    reason = "measured 2D–5D deduplication kernels avoid a comparison call for every vertex pair"
)]
#[inline(always)]
fn compare_coordinate_distance_to_threshold<const D: usize>(
    a: &[f64; D],
    b: &[f64; D],
    tolerance: DedupTolerance,
) -> Ordering {
    let threshold = tolerance.get();
    if a.iter().zip(b).any(|(&x, &y)| (x - y).abs() > threshold) {
        return Ordering::Greater;
    }
    if coords_equal_exact(a, b) {
        return if threshold == 0.0 {
            Ordering::Equal
        } else {
            Ordering::Less
        };
    }
    compare_distance(a, b, threshold, DistanceRequirement::OrderingOnly).expect(
        "finite coordinates and tolerance form valid rationals without requiring a finite norm",
    )
}

/// Checks whether Euclidean distance is strictly less than epsilon.
#[inline]
pub(crate) fn coords_within_epsilon<const D: usize>(
    a: &[f64; D],
    b: &[f64; D],
    epsilon: DedupTolerance,
) -> bool {
    let comparison = compare_coordinate_distance_to_threshold(a, b, epsilon);

    #[cfg(debug_assertions)]
    if comparison == Ordering::Equal {
        tracing::debug!(target: "delaunay::dedup", "distance equals epsilon; keeping point (strict < epsilon)");
    }

    comparison == Ordering::Less
}

/// Checks whether Euclidean distance is less than or equal to epsilon.
#[inline]
pub(crate) fn coords_within_epsilon_inclusive<const D: usize>(
    a: &[f64; D],
    b: &[f64; D],
    tolerance: DedupTolerance,
) -> bool {
    matches!(
        compare_coordinate_distance_to_threshold(a, b, tolerance),
        Ordering::Less | Ordering::Equal
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::geometry::point::{Point, test_support::assert_nonfinite_point};
    use crate::{vertex, vertices_from_points};

    use approx::assert_relative_eq;

    fn vertex(coords: [f64; 2]) -> Vertex<(), 2> {
        vertex!(coords).expect("finite vertex coordinates")
    }

    #[test]
    fn test_dedup_vertices_exact_comprehensive() {
        // Sub-test: Basic deduplication
        let v1 = vertex([0.0, 0.0]);
        let v2 = vertex([0.0, 0.0]);
        let v3 = vertex([1.0, 1.0]);
        let vertices = vec![v1, v2, v3];
        let unique = dedup_vertices_exact(&vertices);
        assert_eq!(unique.len(), 2, "Should remove exact duplicate");

        assert_nonfinite_point::<2>([f64::NAN, f64::NAN], 0);

        // Sub-test: Zero handling - +0.0 should equal -0.0
        let v1_pos_zero = vertex([0.0, 0.0]);
        let v2_neg_zero = vertex([-0.0, -0.0]);
        let v3_one = vertex([1.0, 1.0]);
        let vertices_zero = vec![v1_pos_zero, v2_neg_zero, v3_one];
        let unique_zero = dedup_vertices_exact(&vertices_zero);
        assert_eq!(
            unique_zero.len(),
            2,
            "+0.0 and -0.0 should be considered equal for deduplication"
        );
    }

    #[test]
    fn test_dedup_vertices_epsilon_basic() {
        // Near-duplicates should be filtered
        let v1 = vertex([0.0, 0.0]);
        let v2 = vertex([1e-11, 1e-11]);
        let v3 = vertex([1.0, 1.0]);

        let vertices = vec![v1, v2, v3];
        let unique = try_dedup_vertices_epsilon(&vertices, 1e-10).unwrap();
        assert_eq!(
            unique.len(),
            2,
            "Near-duplicate within epsilon should be removed"
        );
    }

    #[test]
    fn test_dedup_vertices_epsilon_boundary() {
        // Test strict < epsilon semantics (distance = epsilon should NOT be filtered)
        let v1 = vertex([0.0, 0.0]);
        // Distance exactly epsilon (1e-10) in x direction
        let v2 = vertex([1e-10, 0.0]);
        // Distance slightly less than epsilon
        let v3 = vertex([0.99e-10, 0.0]);

        let vertices = vec![v1, v2, v3];
        let unique = try_dedup_vertices_epsilon(&vertices, 1e-10).unwrap();
        // v1 kept, v3 filtered (< epsilon), v2 kept (= epsilon, not < epsilon)
        assert_eq!(
            unique.len(),
            2,
            "Distance exactly equal to epsilon should NOT be filtered (strict < semantics)"
        );
    }

    #[test]
    fn test_coords_within_epsilon_exact_boundary_keeps_point() {
        let a = [0.0, 0.0];
        let b = [1.0, 0.0];

        let tolerance = DedupTolerance::try_new(1.0).unwrap();
        assert!(!coords_within_epsilon(&a, &b, tolerance));
        assert!(coords_within_epsilon_inclusive(&a, &b, tolerance));
    }

    #[test]
    fn test_coords_within_epsilon_handles_extreme_finite_coordinates() {
        let a = [0.0, 0.0];
        let b = [1.0e308, 1.0e308];

        assert!(coords_within_epsilon(
            &a,
            &b,
            DedupTolerance::try_new(1.5e308).unwrap()
        ));
        assert!(!coords_within_epsilon(
            &a,
            &b,
            DedupTolerance::try_new(1.3e308).unwrap()
        ));

        let subnormal = [1.0e-310, 0.0];
        assert!(coords_within_epsilon(
            &a,
            &subnormal,
            DedupTolerance::try_new(2.0e-310).unwrap()
        ));
        assert!(!coords_within_epsilon(
            &a,
            &subnormal,
            DedupTolerance::try_new(5.0e-311).unwrap()
        ));

        let positive_extreme = [f64::MAX, f64::MAX];
        let negative_extreme = [-f64::MAX, -f64::MAX];
        let maximum = DedupTolerance::try_new(f64::MAX).unwrap();
        assert!(!coords_within_epsilon_inclusive(
            &a,
            &positive_extreme,
            maximum
        ));
        assert!(!coords_within_epsilon(
            &positive_extreme,
            &negative_extreme,
            maximum
        ));
        assert!(!coords_within_epsilon_inclusive(
            &positive_extreme,
            &negative_extreme,
            maximum
        ));
    }

    #[test]
    fn test_coordinate_distance_comparison_rejects_invalid_thresholds() {
        for threshold in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let reason = if threshold.is_finite() {
                DeduplicationError::NegativeEpsilon
            } else {
                DeduplicationError::NonFiniteEpsilon
            };
            assert_eq!(DedupTolerance::try_new(threshold), Err(reason.clone()));
            let vertices: [Vertex<(), 2>; 0] = [];
            assert_eq!(
                try_dedup_vertices_epsilon(&vertices, threshold),
                Err(reason)
            );
        }
    }

    #[test]
    fn epsilon_comparison_preserves_order_when_squares_are_subnormal() {
        fn check<const D: usize>() {
            let unit = 2.0_f64.powi(-539);
            let origin = [0.0; D];
            // Squaring 3*unit and 4*unit rounds both to the smallest
            // subnormal. Squaring each 2.5*unit component rounds to zero,
            // although the diagonal is longer than 3*unit: 12.5 > 9.
            for (x, y, threshold, expected) in [
                (3.0, 0.0, 4.0, Ordering::Less),
                (4.0, 0.0, 3.0, Ordering::Greater),
                (2.5, 2.5, 3.0, Ordering::Greater),
                (3.0, 0.0, 3.0, Ordering::Equal),
            ] {
                let mut point = origin;
                point[0] = x * unit;
                point[1] = y * unit;
                let threshold = threshold * unit;
                let tolerance = DedupTolerance::try_new(threshold).unwrap();
                assert_eq!(
                    compare_coordinate_distance_to_threshold(&origin, &point, tolerance),
                    expected,
                    "{D}D displacement ({x}, {y}) at threshold {threshold:e}"
                );
                assert_eq!(
                    coords_within_epsilon(&origin, &point, tolerance),
                    expected == Ordering::Less
                );
                assert_eq!(
                    coords_within_epsilon_inclusive(&origin, &point, tolerance),
                    expected != Ordering::Greater
                );
            }
        }
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
    }

    #[test]
    fn strict_dedup_preserves_the_side_of_a_rounded_tie() {
        for radius in [2.0_f64.powi(-600), 1.0, 2.0_f64.powi(600)] {
            let first = vertex([radius, 0.0]);
            // The exact gap is r(1 - 2^-55), but subtraction rounds it to r.
            let inside = vertex([radius * 2.0_f64.powi(-55), 0.0]);
            let tied = vertex([0.0, 0.0]);
            let sites = [first, inside, tied];
            assert_eq!(
                try_dedup_vertices_epsilon(&sites, radius).unwrap(),
                [first, tied],
                "strict threshold {radius:e}"
            );
        }
    }

    #[test]
    fn inclusive_distance_rejects_a_lost_transverse_component() {
        fn check<const D: usize>() {
            for radius in [
                f64::from_bits(1),
                2.0_f64.powi(-600),
                1.0,
                2.0_f64.powi(600),
                f64::MAX,
            ] {
                let mut point = [0.0; D];
                point[0] = radius;
                let tolerance = DedupTolerance::try_new(radius).unwrap();
                assert!(coords_within_epsilon_inclusive(
                    &point, &[0.0; D], tolerance
                ));
                // r² + h² > r² for every nonzero h, even below the smallest square.
                point[D - 1] = (radius * 2.0_f64.powi(-27)).max(f64::from_bits(1));
                assert!(
                    !coords_within_epsilon_inclusive(&point, &[0.0; D], tolerance),
                    "{D}D, r={radius:e}"
                );
            }
        }
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
        check::<6>();
    }

    #[test]
    fn epsilon_deduplication_preserves_tiny_distance_clusters() {
        let unit = 2.0_f64.powi(-539);
        let origin = vertex([0.0, 0.0]);
        let near = vertex([3.0 * unit, 0.0]);
        let distant = vertex([2.5 * unit, 2.5 * unit]);
        assert_eq!(
            try_dedup_vertices_epsilon(&[origin, near], 4.0 * unit).unwrap(),
            vec![origin]
        );
        assert_eq!(
            try_dedup_vertices_epsilon(&[origin, distant], 3.0 * unit).unwrap(),
            vec![origin, distant]
        );
    }

    #[test]
    fn test_try_dedup_vertices_epsilon_negative_epsilon_returns_error() {
        let vertices: Vec<Vertex<(), 2>> =
            vertices_from_points(&[Point::try_new([0.0, 0.0]).expect("finite point coordinates")]);

        let err = try_dedup_vertices_epsilon(&vertices, -1.0).unwrap_err();

        assert_eq!(err, DeduplicationError::NegativeEpsilon);
    }

    #[test]
    fn test_try_dedup_vertices_epsilon_non_finite_epsilon_returns_error() {
        let vertices: Vec<Vertex<(), 2>> =
            vertices_from_points(&[Point::try_new([0.0, 0.0]).expect("finite point coordinates")]);

        for epsilon in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = try_dedup_vertices_epsilon(&vertices, epsilon).unwrap_err();

            assert_eq!(err, DeduplicationError::NonFiniteEpsilon);
        }
    }

    #[test]
    fn test_dedup_vertices_epsilon_preserves_first_occurrence() {
        // Verify that first occurrence is kept, later duplicates removed
        let points = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1e-11, 1e-11]).expect("finite point coordinates"), // Near-duplicate of first
            Point::try_new([1.0, 1.0]).expect("finite point coordinates"),
            Point::try_new([1.0 + 1e-11, 1.0 + 1e-11]).expect("finite point coordinates"), // Near-duplicate of third
        ];
        let vertices: Vec<Vertex<(), 2>> = vertices_from_points(&points);

        let unique = try_dedup_vertices_epsilon(&vertices, 1e-10).unwrap();
        assert_eq!(unique.len(), 2, "Should keep first of each cluster");

        // Verify first occurrences are kept
        let unique_coords: Vec<_> = unique
            .iter()
            .map(<&Vertex<_, _> as Into<[f64; 2]>>::into)
            .collect();
        assert_relative_eq!(unique_coords[0][0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(unique_coords[0][1], 0.0, epsilon = 1e-12);
        assert_relative_eq!(unique_coords[1][0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(unique_coords[1][1], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn test_filter_vertices_excluding_comprehensive() {
        // Sub-test: Basic exclusion
        let v1 = vertex([0.0, 0.0]);
        let v2 = vertex([1.0, 1.0]);
        let v3 = vertex([2.0, 2.0]);
        let reference_basic = vec![v1];
        let vertices_basic = vec![v1, v2, v3];
        let filtered_basic = filter_vertices_excluding(&vertices_basic, &reference_basic);
        assert_eq!(
            filtered_basic.len(),
            2,
            "Should exclude vertex matching reference"
        );

        assert_nonfinite_point::<2>([f64::NAN, f64::NAN], 0);

        // Sub-test: Zero exclusion - +0.0 reference should match -0.0 vertices
        let v_pos_zero = vertex([0.0, 0.0]);
        let reference_zero = vec![v_pos_zero];
        let vertices_with_neg_zero: Vec<Vertex<(), 2>> = vertices_from_points(&[
            Point::try_new([-0.0, -0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 1.0]).expect("finite point coordinates"),
        ]);
        let filtered_zero = filter_vertices_excluding(&vertices_with_neg_zero, &reference_zero);
        assert_eq!(
            filtered_zero.len(),
            1,
            "+0.0 reference should exclude -0.0 vertex"
        );

        // Sub-test: Multiple reference vertices
        let points = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 1.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 2.0]).expect("finite point coordinates"),
            Point::try_new([3.0, 3.0]).expect("finite point coordinates"),
        ];
        let vertices: Vec<Vertex<(), 2>> = vertices_from_points(&points);

        let reference = vec![vertices[0], vertices[2]]; // Exclude first and third
        let filtered = filter_vertices_excluding(&vertices, &reference);

        assert_eq!(filtered.len(), 2, "Should exclude both reference vertices");

        // Verify remaining vertices are second and fourth
        let filtered_coords: Vec<_> = filtered
            .iter()
            .map(<&Vertex<_, _> as Into<[f64; 2]>>::into)
            .collect();
        assert_relative_eq!(filtered_coords[0][0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(filtered_coords[0][1], 1.0, epsilon = 1e-12);
        assert_relative_eq!(filtered_coords[1][0], 3.0, epsilon = 1e-12);
        assert_relative_eq!(filtered_coords[1][1], 3.0, epsilon = 1e-12);
    }

    #[test]
    fn test_filter_vertices_excluding_empty_reference() {
        let vertices: Vec<Vertex<(), 1>> = vec![
            vertex!([0.0]).unwrap(),
            vertex!([1.0]).unwrap(),
            vertex!([2.0]).unwrap(),
        ];
        let reference: Vec<Vertex<(), 1>> = vec![];
        let filtered = filter_vertices_excluding(&vertices, &reference);
        assert_eq!(filtered.len(), vertices.len());
    }
}
