//! Spatial hash-grid acceleration structures.
//!
//! This module provides a lightweight spatial index used to accelerate insertion.
//!
//! The primary use cases are:
//! - accelerate duplicate (near-duplicate) coordinate detection
//! - provide better starting hints for point location when no hint is available
//!
//! ## Rollback / transactional semantics
//!
//! The index can be used as ephemeral state (e.g. local to bulk insertion) so that
//! triangulation rollbacks do not need to snapshot/restore it.
//!
//! It can also be used as a persistent, performance-only cache for incremental
//! insertion. In that case, callers should remove committed vertex deletions
//! explicitly. Query call sites that keep the grid across transactional rollback
//! must validate returned keys against the live triangulation because stale keys
//! from rolled-back insertions can remain in the cache.

#![forbid(unsafe_code)]

use super::{SecureHashMap, SmallBuffer};
use crate::core::tds::VertexKey;
use crate::core::util::DedupTolerance;
use crate::geometry::traits::coordinate::{HashCoordinate, InvalidCoordinateValue, OrderedEq};
use std::hash::{Hash, Hasher};

/// Maximum dimension supported by the hash-grid neighborhood walk.
///
/// The neighbor search enumerates the 3^D Moore neighborhood, which grows quickly.
const MAX_HASH_GRID_DIMENSION: usize = 5;

const BUCKET_INLINE_CAPACITY: usize = 8;

/// Errors that can occur while constructing a spatial hash-grid index.
///
/// Cell size is parsed at construction so [`HashGridIndex`] never stores a
/// non-finite or non-positive divisor. Unsupported dimensions are not
/// construction errors; they create an unusable index that callers can detect
/// with [`HashGridIndex::is_usable`] and treat as a linear-scan fallback.
#[derive(Clone, Debug, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub(crate) enum HashGridIndexError {
    /// The cell size is non-finite.
    #[error("invalid hash-grid cell size: {value}; cell size must be finite and positive")]
    NonFiniteCellSize {
        /// The non-finite cell size category.
        value: InvalidCoordinateValue,
    },
    /// The finite cell size is zero or negative.
    #[error("invalid hash-grid cell size {value:?}; cell size must be positive")]
    NonPositiveCellSize {
        /// The finite non-positive cell size.
        value: f64,
    },
}

/// Hashable grid-cell key for a D-dimensional grid.
///
/// Internally, this stores integer-valued cell coordinates as finite `f64`
/// values produced by `floor(coord / cell_size)`.
#[derive(Clone, Copy, Debug)]
struct GridKey<const D: usize>([f64; D]);

impl<const D: usize> PartialEq for GridKey<D> {
    fn eq(&self, other: &Self) -> bool {
        self.0
            .iter()
            .zip(other.0.iter())
            .all(|(a, b)| a.ordered_eq(b))
    }
}

impl<const D: usize> Eq for GridKey<D> {}

impl<const D: usize> Hash for GridKey<D> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for coord in &self.0 {
            coord.hash_scalar(state);
        }
    }
}

/// Spatial hash grid mapping grid cells to nearby keys.
///
/// The grid uses a fixed `cell_size` and indexes vertices by the floored cell
/// coordinates `floor(coord / cell_size)`. [`HashGridIndex::try_new`] validates
/// that the stored cell size is finite and strictly positive, so lookup methods
/// only need to handle dimensional support and coordinate keyability.
#[derive(Clone, Debug)]
pub(crate) struct HashGridIndex<const D: usize, K = VertexKey> {
    cell_size: GridCellSize,
    usable: bool,
    // Grid keys are derived directly from public coordinate input, so this map
    // uses randomized hashing instead of the crate's fast non-cryptographic
    // hasher.
    cells: SecureHashMap<GridKey<D>, SmallBuffer<K, BUCKET_INLINE_CAPACITY>>,
}

/// A finite, strictly positive width. A zero deduplication tolerance is
/// valid for comparisons but cannot be used as a divisor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GridCellSize(f64);

impl GridCellSize {
    pub(crate) const DEFAULT_DUPLICATE: Self = Self(1.0e-10);

    pub(crate) fn try_new(cell_size: f64) -> Result<Self, HashGridIndexError> {
        if !cell_size.is_finite() {
            return Err(HashGridIndexError::NonFiniteCellSize {
                value: InvalidCoordinateValue::from_debug(&cell_size),
            });
        }
        if cell_size <= 0.0 {
            return Err(HashGridIndexError::NonPositiveCellSize { value: cell_size });
        }
        Ok(Self(cell_size))
    }
}

impl<const D: usize, K> HashGridIndex<D, K> {
    /// Returns whether the index is usable for accelerated lookup.
    ///
    /// This is `false` when `D` exceeds the bounded neighborhood walk supported
    /// by the grid, or after a coordinate could not be converted into a stable
    /// grid key. A `false` result tells callers to use the conservative
    /// linear-scan path.
    pub(crate) const fn is_usable(&self) -> bool {
        self.usable
    }

    /// Returns whether this const-generic dimension can use hash-grid indexing.
    pub(crate) const fn supports_dimension() -> bool {
        D <= MAX_HASH_GRID_DIMENSION
    }

    /// Returns the configured grid cell size.
    ///
    /// The returned value was parsed by [`HashGridIndex::try_new`] and is
    /// guaranteed to be finite and strictly positive for supported
    /// f64 coordinate model.
    pub(crate) const fn cell_size(&self) -> f64 {
        self.cell_size.0
    }

    /// Remove every indexed bucket without changing the configured cell size.
    ///
    /// A disabled index stays disabled; construct a new index to enable it again.
    pub(crate) fn clear(&mut self) {
        self.cells.clear();
    }
}

impl<const D: usize, K> HashGridIndex<D, K> {
    /// Creates a new grid index with a finite, positive cell size.
    ///
    /// Unsupported dimensions produce an unusable index, but invalid cell sizes
    /// are rejected before storage. This keeps all later grid-key arithmetic on
    /// validated scalar state.
    ///
    /// # Errors
    ///
    /// Returns [`HashGridIndexError::NonFiniteCellSize`] if `cell_size` is
    /// `NaN` or infinite, or [`HashGridIndexError::NonPositiveCellSize`] if it
    /// is finite and not strictly positive.
    pub(crate) fn try_new(cell_size: f64) -> Result<Self, HashGridIndexError> {
        Ok(Self::from_cell_size(GridCellSize::try_new(cell_size)?))
    }

    pub(crate) fn from_cell_size(cell_size: GridCellSize) -> Self {
        Self {
            cell_size,
            usable: Self::supports_dimension(),
            cells: SecureHashMap::default(),
        }
    }

    /// Marks the index unusable so callers fall back to a conservative scan.
    const fn disable(&mut self) {
        self.usable = false;
    }

    /// Returns whether `coords` can be mapped to a stable grid key.
    pub(crate) fn can_key_coords(&self, coords: &[f64; D]) -> bool {
        self.key_for_coords(coords).is_some()
    }

    /// Every coordinate of a point within the exact distance threshold lies
    /// between x - r and x + r. Round these endpoints outward once. Division
    /// by the positive cell size and floor are monotone, so the endpoint keys
    /// enclose every candidate key, even for subnormal or enormous radii.
    pub(crate) fn covers_distance(&self, coords: &[f64; D], tolerance: DedupTolerance) -> bool {
        let radius = tolerance.get();
        if radius == 0.0 || self.cell_size() < radius {
            return false;
        }
        let Some(base) = self.key_for_coords(coords) else {
            return false;
        };
        let lower = coords.map(|coordinate| (coordinate - radius).next_down());
        let upper = coords.map(|coordinate| (coordinate + radius).next_up());
        let (Some(lower), Some(upper)) = (self.key_for_coords(&lower), self.key_for_coords(&upper))
        else {
            return false;
        };
        (0..D)
            .all(|axis| lower.0[axis] >= base.0[axis] - 1.0 && upper.0[axis] <= base.0[axis] + 1.0)
    }

    /// Insert a vertex into the appropriate grid cell.
    ///
    /// If the index is not usable, or the point cannot be keyed robustly, the
    /// index is disabled (so callers can fall back to linear scans).
    pub(crate) fn insert_vertex(&mut self, vertex_key: K, coords: &[f64; D]) {
        if !self.usable {
            return;
        }

        let Some(key) = self.key_for_coords(coords) else {
            self.disable();
            return;
        };

        self.cells.entry(key).or_default().push(vertex_key);
    }

    /// Remove a vertex from the appropriate grid cell.
    ///
    /// If the coordinates cannot be keyed, the index is disabled so callers fall
    /// back to a full scan instead of querying a cache that may contain a stale
    /// entry we could not remove.
    pub(crate) fn remove_vertex(&mut self, vertex_key: &K, coords: &[f64; D])
    where
        K: PartialEq,
    {
        if !self.usable {
            return;
        }

        let Some(key) = self.key_for_coords(coords) else {
            self.disable();
            return;
        };

        let Some(bucket) = self.cells.get_mut(&key) else {
            return;
        };
        bucket.retain(|candidate| candidate != vertex_key);

        if bucket.is_empty() {
            self.cells.remove(&key);
        }
    }

    /// Visit all candidate vertex keys in the 3^D neighborhood around `coords`.
    ///
    /// Returns `true` if the index was used for the query (even if it yielded zero
    /// candidates). Returns `false` if the index was unusable for this query.
    /// The callback returns `true` to continue visiting or `false` to stop early.
    /// Stopping early still returns `true` from this method: the return value
    /// reports whether the index was usable, not whether traversal completed.
    pub(crate) fn for_each_candidate_vertex_key<F>(&self, coords: &[f64; D], mut f: F) -> bool
    where
        K: Copy,
        F: FnMut(K) -> bool,
    {
        if !self.usable {
            return false;
        }

        let Some(base_key) = self.key_for_coords(coords) else {
            return false;
        };

        let base = base_key.0;
        let mut current = base;

        let _completed = Self::visit_neighbor_cells(0, &base, &mut current, &mut |neighbor| {
            if let Some(bucket) = self.cells.get(&neighbor) {
                for &vkey in bucket {
                    if !f(vkey) {
                        return false;
                    }
                }
            }
            true
        });

        true
    }

    /// Converts finite coordinates into a grid key when neighbor enumeration remains stable.
    fn key_for_coords(&self, coords: &[f64; D]) -> Option<GridKey<D>> {
        if !self.usable {
            return None;
        }

        let mut key = [0.0; D];

        for (i, coord) in coords.iter().enumerate() {
            if !coord.is_finite() {
                return None;
            }

            let cell_coord = (*coord / self.cell_size()).floor();
            if !cell_coord.is_finite() {
                return None;
            }

            // Both neighbors must be distinct: at the negative unit-resolution
            // boundary, subtracting one can round back to the original cell.
            if (cell_coord + 1.0).ordered_eq(&cell_coord)
                || (cell_coord - 1.0).ordered_eq(&cell_coord)
            {
                return None;
            }

            key[i] = cell_coord;
        }

        Some(GridKey(key))
    }

    /// Recursively visits the Moore neighborhood around `base` and stops early on callback failure.
    fn visit_neighbor_cells<F>(
        axis: usize,
        base: &[f64; D],
        current: &mut [f64; D],
        f: &mut F,
    ) -> bool
    where
        F: FnMut(GridKey<D>) -> bool,
    {
        if axis == D {
            return f(GridKey(*current));
        }

        let offsets = [-1.0, 0.0, 1.0];

        for offset in offsets {
            current[axis] = base[axis] + offset;
            if !Self::visit_neighbor_cells(axis + 1, base, current, f) {
                return false;
            }
        }

        true
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::HashGridIndex;
    use std::fmt::Debug;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct HashGridIndexSnapshot {
        cell_size: String,
        usable: bool,
        cells: Vec<String>,
    }

    impl<const D: usize, K> HashGridIndex<D, K> {
        pub(crate) fn debug_snapshot(&self) -> HashGridIndexSnapshot
        where
            K: Debug,
        {
            let mut cells = self
                .cells
                .iter()
                .map(|(key, bucket)| format!("{key:?}={bucket:?}"))
                .collect::<Vec<_>>();
            cells.sort();
            HashGridIndexSnapshot {
                cell_size: format!("{:?}", self.cell_size()),
                usable: self.usable,
                cells,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::collections::FastHashSet;

    use approx::assert_abs_diff_eq;
    use slotmap::SlotMap;
    use std::assert_matches;

    /// Count callbacks directly so repeated neighboring cells cannot hide in a set.
    fn assert_unit_resolution_boundary<const D: usize>() {
        let boundary = 9_007_199_254_740_992.0;
        for sign in [-1.0, 1.0] {
            let mut grid = HashGridIndex::<D, usize>::try_new(1.0).unwrap();
            let near = [sign * (boundary - 1.0); D];
            grid.insert_vertex(7, &near);
            let mut visits = Vec::new();
            assert!(grid.for_each_candidate_vertex_key(&near, |key| {
                visits.push(key);
                true
            }));
            assert_eq!(visits, vec![7]);

            visits.clear();
            assert!(
                !grid.for_each_candidate_vertex_key(&[sign * boundary; D], |key| {
                    visits.push(key);
                    true
                })
            );
            assert_eq!(visits, [] as [usize; 0]);
        }
    }

    #[test]
    fn unit_resolution_boundaries_never_repeat_candidates() {
        assert_unit_resolution_boundary::<2>();
        assert_unit_resolution_boundary::<3>();
        assert_unit_resolution_boundary::<4>();
        assert_unit_resolution_boundary::<5>();
    }

    #[test]
    fn test_rounded_distance_coverage_requires_a_conservative_key_range() {
        let grid: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();
        let unit = DedupTolerance::try_new(1.0).unwrap();
        assert!(grid.covers_distance(&[0.25, 0.25], unit));
        assert!(!grid.covers_distance(&[-f64::from_bits(1), 0.25], unit));
        assert!(!grid.covers_distance(&[f64::MAX, 0.25], unit));
        for raw in [0.0, 1.0_f64.next_up(), 1.0e200] {
            let tolerance = DedupTolerance::try_new(raw).unwrap();
            assert!(!grid.covers_distance(&[0.25, 0.25], tolerance));
        }
        // A square below the representable range no longer forces a scan
        // when the complete distance interval lies inside one cell.
        let tiny = DedupTolerance::try_new(1.0e-200).unwrap();
        assert!(grid.covers_distance(&[0.25, 0.25], tiny));
        let tiny_grid: HashGridIndex<2> = HashGridIndex::try_new(tiny.get()).unwrap();
        assert!(!tiny_grid.covers_distance(&[0.0, 0.0], tiny));
        let wide: HashGridIndex<2> = HashGridIndex::try_new(1.0e200).unwrap();
        assert!(!wide.covers_distance(&[0.25, 0.25], DedupTolerance::try_new(1.0e200).unwrap()));
    }

    #[test]
    fn test_hash_grid_index_try_new_rejects_invalid_cell_size() {
        let grid: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();
        assert!(grid.is_usable());
        assert_abs_diff_eq!(grid.cell_size(), 1.0, epsilon = f64::EPSILON);

        assert_matches!(
            HashGridIndex::<2>::try_new(0.0),
            Err(HashGridIndexError::NonPositiveCellSize { value: 0.0 })
        );
        assert_matches!(
            HashGridIndex::<2>::try_new(-1.0),
            Err(HashGridIndexError::NonPositiveCellSize { value: -1.0 })
        );
        assert_matches!(
            HashGridIndex::<2>::try_new(f64::NAN),
            Err(HashGridIndexError::NonFiniteCellSize {
                value: InvalidCoordinateValue::Nan
            })
        );
        assert_matches!(
            HashGridIndex::<2>::try_new(f64::INFINITY),
            Err(HashGridIndexError::NonFiniteCellSize {
                value: InvalidCoordinateValue::PositiveInfinity
            })
        );
        assert_matches!(
            HashGridIndex::<2>::try_new(f64::NEG_INFINITY),
            Err(HashGridIndexError::NonFiniteCellSize {
                value: InvalidCoordinateValue::NegativeInfinity
            })
        );
    }

    #[test]
    fn test_hash_grid_index_keying_and_candidate_lookup_2d() {
        let mut slots: SlotMap<VertexKey, i32> = SlotMap::default();
        let v1 = slots.insert(1);
        let v2 = slots.insert(2);

        let mut grid: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();

        grid.insert_vertex(v1, &[0.2, 0.2]);
        grid.insert_vertex(v2, &[-0.2, 0.2]);

        let mut found: FastHashSet<VertexKey> = FastHashSet::default();
        let used = grid.for_each_candidate_vertex_key(&[0.9, 0.1], |vkey| {
            found.insert(vkey);
            true
        });

        assert!(used);
        assert!(found.contains(&v1));
        assert!(found.contains(&v2));
    }

    #[test]
    fn test_hash_grid_index_candidate_visit_counts_2d() {
        let mut slots: SlotMap<VertexKey, i32> = SlotMap::default();
        let mut grid: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();

        let mut expected: FastHashSet<VertexKey> = FastHashSet::default();

        for x in [-1.0, 0.0, 1.0] {
            for y in [-1.0, 0.0, 1.0] {
                let v = slots.insert(1);
                expected.insert(v);
                grid.insert_vertex(v, &[x + 0.25, y + 0.25]);
            }
        }

        let mut found: FastHashSet<VertexKey> = FastHashSet::default();
        let used = grid.for_each_candidate_vertex_key(&[0.25, 0.25], |vkey| {
            found.insert(vkey);
            true
        });

        assert!(used);
        assert_eq!(found.len(), expected.len());
        for v in expected {
            assert!(found.contains(&v));
        }
    }

    #[test]
    fn test_hash_grid_index_remove_vertex_prunes_bucket() {
        let mut slots: SlotMap<VertexKey, i32> = SlotMap::default();
        let v1 = slots.insert(1);
        let v2 = slots.insert(2);
        let mut grid: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();

        grid.insert_vertex(v1, &[0.25, 0.25]);
        grid.insert_vertex(v2, &[0.25, 0.25]);
        grid.remove_vertex(&v1, &[0.25, 0.25]);

        let mut found: FastHashSet<VertexKey> = FastHashSet::default();
        let used = grid.for_each_candidate_vertex_key(&[0.25, 0.25], |vkey| {
            found.insert(vkey);
            true
        });

        assert!(used);
        assert!(!found.contains(&v1));
        assert!(found.contains(&v2));

        grid.remove_vertex(&v2, &[0.25, 0.25]);
        let mut visited = false;
        assert!(grid.for_each_candidate_vertex_key(&[0.25, 0.25], |_| {
            visited = true;
            true
        }));
        assert!(!visited);
    }

    #[test]
    fn test_hash_grid_index_remove_vertex_noops_for_unusable_or_missing_bucket() {
        let mut slots: SlotMap<VertexKey, i32> = SlotMap::default();
        let v1 = slots.insert(1);
        let v2 = slots.insert(2);

        let mut unsupported: HashGridIndex<6> = HashGridIndex::try_new(1.0).unwrap();
        assert!(!unsupported.is_usable());
        unsupported.remove_vertex(&v1, &[0.0; 6]);
        assert!(!unsupported.is_usable());

        let mut grid: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();
        grid.insert_vertex(v1, &[0.25, 0.25]);
        grid.remove_vertex(&v2, &[20.25, 20.25]);

        let mut found = FastHashSet::default();
        assert!(grid.for_each_candidate_vertex_key(&[0.25, 0.25], |vkey| {
            found.insert(vkey);
            true
        }));
        assert!(found.contains(&v1));
        assert!(!found.contains(&v2));
    }

    #[test]
    fn test_hash_grid_index_remove_vertex_disables_on_unkeyable_coordinates() {
        let mut slots: SlotMap<VertexKey, i32> = SlotMap::default();
        let v = slots.insert(1);
        let mut grid: HashGridIndex<2> = HashGridIndex::try_new(1.0).unwrap();

        grid.insert_vertex(v, &[0.25, 0.25]);
        assert!(grid.is_usable());

        grid.remove_vertex(&v, &[f64::NAN, 0.25]);

        assert!(!grid.is_usable());
        assert!(!grid.for_each_candidate_vertex_key(&[0.25, 0.25], |_| true));
    }

    #[test]
    fn test_hash_grid_index_candidate_visit_counts_5d() {
        let mut slots: SlotMap<VertexKey, i32> = SlotMap::default();
        let mut grid: HashGridIndex<5> = HashGridIndex::try_new(1.0).unwrap();

        let mut expected: FastHashSet<VertexKey> = FastHashSet::default();

        let offsets = [-1.0, 0.0, 1.0];
        for a in offsets {
            for b in offsets {
                for c in offsets {
                    for d in offsets {
                        for e in offsets {
                            let v = slots.insert(1);
                            expected.insert(v);
                            grid.insert_vertex(
                                v,
                                &[a + 0.25, b + 0.25, c + 0.25, d + 0.25, e + 0.25],
                            );
                        }
                    }
                }
            }
        }

        let mut found: FastHashSet<VertexKey> = FastHashSet::default();
        let used = grid.for_each_candidate_vertex_key(&[0.25, 0.25, 0.25, 0.25, 0.25], |vkey| {
            found.insert(vkey);
            true
        });

        assert!(used);
        assert_eq!(found.len(), 243);
        assert_eq!(found.len(), expected.len());
    }
}
