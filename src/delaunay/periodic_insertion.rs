//! Bowyer–Watson insertion in a periodic cover (REFERENCES.md [2, 3]).
//!
//! Construct only the star of one image of the admitted vertex. Other
//! images can cut this star and introduce edges between copies of that same
//! vertex. Quotienting before these cuts would lose exactly those edges.

#![forbid(unsafe_code)]

use crate::core::algorithms::insertion::{CavityFillingError, InsertionError};
use crate::core::collections::{PeriodicOffsetBuffer, SimplexKeyBuffer, SimplexVertexKeyBuffer};
use crate::core::simplex::Simplex;
use crate::core::tds::{SimplexKey, Tds, VertexKey};
use crate::delaunay_property_validation::{DelaunayValidationError, PeriodicCoordinates};
use crate::geometry::kernel::PeriodicTiePolicy;
use crate::geometry::matrix::{BigRational, RationalVector};
use crate::geometry::predicates::{
    InSphere, Orientation, exact_lift_insphere, exact_lift_orientation,
};
use crate::geometry::traits::coordinate::CoordinateConversionError;
use crate::geometry::util::circumsphere::exact_circumsphere_from_coordinates;
use crate::topology::traits::global_topology_model::GlobalTopologyModelAdapter;
use crate::validation::DelaunayTriangulationValidationError;
use num_traits::{Signed, ToPrimitive};
use std::array::from_fn;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

// Keep translations wide until a whole cell can be placed in a stored chart.
type Image<const D: usize> = (VertexKey, [i32; D]);
type Boundary<const D: usize> = BTreeMap<Vec<Image<D>>, Cell<D>>;

struct Cell<const D: usize> {
    source: SimplexKey,
    corners: Vec<Image<D>>,
}

fn verification_error(error: DelaunayValidationError) -> InsertionError {
    InsertionError::DelaunayValidationFailed {
        source: DelaunayTriangulationValidationError::VerificationFailed {
            source: Box::new(error.into()),
        },
    }
}

/// Generate only old-cell copies that can meet the final star. An empty
/// periodic ball has each incident site within half a period of its center
/// on every axis (or a translate would be closer). Thus any surviving old
/// neighbor is within one period of the apex, and centers incident on such
/// neighbors are within 3/2 periods. This bound is independent of aspect ratio.
fn conflict_images<const D: usize>(
    key: SimplexKey,
    center: &RationalVector<D>,
    radius_squared: BigRational,
    query: &[BigRational; D],
    periods: &[BigRational; D],
) -> Result<Vec<[i32; D]>, InsertionError> {
    let mut images = vec![([0; D], radius_squared)];
    for axis in 0..D {
        let delta = &center.as_array()[axis] - &query[axis];
        let period = &periods[axis];
        let nearest = (&delta / period).round();
        let residual = delta - &nearest * period;
        let mut next = Vec::new();
        for step in -2..=2 {
            let distance = &residual - period * BigRational::from_integer(step.into());
            if &distance.abs() * BigRational::from_integer(2.into())
                > period * BigRational::from_integer(3.into())
            {
                continue;
            }
            let square = &distance * &distance;
            for (image, remaining) in &images {
                if square < *remaining {
                    let mut shifted = *image;
                    shifted[axis] = i32::from(nearest.to_i16().ok_or(
                        CavityFillingError::PeriodicOffsetOutOfRange {
                            simplex_key: key,
                            axis,
                        },
                    )?) + step;
                    next.push((shifted, remaining - &square));
                }
            }
        }
        if next.is_empty() {
            return Ok(Vec::new());
        }
        images = next;
    }
    Ok(images.into_iter().map(|(offset, _)| offset).collect())
}

struct Star<const D: usize> {
    apex: Image<D>,
    geometry: PeriodicCoordinates<D>,
}

impl<const D: usize> Star<D> {
    fn point(&self, (key, offset): Image<D>) -> [BigRational; D] {
        from_fn(|axis| {
            &self.geometry.points[&key][axis]
                + &self.geometry.periods[axis] * BigRational::from_integer(offset[axis].into())
        })
    }

    // A final simplex has an old corner: a ball through D+1 independent
    // lattice copies alone would contain an image of every other site.
    // Keep the complete incidence of each potential old neighbor, also
    // during intermediate cuts. This prevents false facets at the cover rim.
    fn relevant(&self, image: Image<D>) -> bool {
        image.0 != self.apex.0
            && self.point(image).iter().enumerate().all(|(axis, x)| {
                (x - &self.geometry.points[&self.apex.0][axis]).abs() <= self.geometry.periods[axis]
            })
    }

    fn cone_boundary(&self, cell: &Cell<D>, site: Image<D>, boundary: &mut Boundary<D>) {
        for omitted in 0..cell.corners.len() {
            // During a cut only facets still containing the central apex
            // contribute cells incident on it.
            if cell.corners[omitted] == self.apex {
                continue;
            }
            let mut face = cell.corners.clone();
            face.swap_remove(omitted);
            if !face.iter().any(|&image| self.relevant(image)) {
                continue;
            }
            face.sort_unstable();
            if boundary.remove(&face).is_none() {
                // Replacing the opposite slot keeps the oriented facet parity.
                let mut corners = cell.corners.clone();
                corners[omitted] = site;
                boundary.insert(
                    face,
                    Cell {
                        source: cell.source,
                        corners,
                    },
                );
            }
        }
    }

    /// The apex is a nearest image exactly inside its half-period box.
    /// Outside it, a single axial neighbor suffices to remove this cone.
    /// On the box boundary include all tied images, including diagonals.
    fn schedule_cuts(
        &self,
        cell: &Cell<D>,
        pending: &mut BTreeSet<[i32; D]>,
    ) -> Result<(), InsertionError> {
        let others = cell
            .corners
            .iter()
            .copied()
            .filter(|&corner| corner != self.apex)
            .map(|corner| self.point(corner));
        let (_, offset) =
            exact_circumsphere_from_coordinates(&self.geometry.points[&self.apex.0], others)
                .map_err(|source| {
                    verification_error(DelaunayValidationError::Circumsphere {
                        simplex_key: cell.source,
                        source: Box::new(source),
                    })
                })?;
        let mut ties = vec![[0; D]];
        for (axis, delta) in offset.as_array().iter().enumerate() {
            let direction = if delta.is_positive() { 1 } else { -1 };
            match (delta + delta).abs().cmp(&self.geometry.periods[axis]) {
                Ordering::Greater => {
                    let mut image = [0; D];
                    image[axis] = direction;
                    pending.insert(image);
                    return Ok(());
                }
                Ordering::Equal => {
                    for i in 0..ties.len() {
                        let mut image = ties[i];
                        image[axis] = direction;
                        ties.push(image);
                    }
                }
                Ordering::Less => {}
            }
        }
        pending.extend(ties.into_iter().skip(1));
        Ok(())
    }

    /// Every facet containing the central apex has both its cofaces in the
    /// star. Only newly formed cones can require additional images.
    fn cut(
        &self,
        cells: &mut Vec<Cell<D>>,
        site: Image<D>,
        pending: &mut BTreeSet<[i32; D]>,
    ) -> Result<(), InsertionError> {
        let query = self.point(site);
        let mut boundary = BTreeMap::new();
        let mut retained = Vec::new();
        for cell in cells.drain(..) {
            let mut points: Vec<_> = cell
                .corners
                .iter()
                .map(|&corner| self.point(corner))
                .collect();
            points.push(query.clone());
            let conflict = cell.conflicts(&mut points, site).map_err(|source| {
                verification_error(DelaunayValidationError::NumericPredicateError {
                    simplex_key: cell.source,
                    vertex_key: site.0,
                    source,
                })
            })?;
            if conflict {
                self.cone_boundary(&cell, site, &mut boundary);
            } else {
                retained.push(cell);
            }
        }
        for cone in boundary.into_values() {
            self.schedule_cuts(&cone, pending)?;
            retained.push(cone);
        }
        *cells = retained;
        Ok(())
    }
}

impl<const D: usize> Cell<D> {
    /// Resolve co-spherical copies in translation-invariant lexicographic
    /// order. Give each new image an infinitesimal positive lifting height,
    /// with later images dominant. Old ties retain the input triangulation.
    /// At equality a raised corner lifts the sphere above the query exactly
    /// when its barycentric coefficient there is positive (Cramer's rule).
    fn conflicts(
        &self,
        points: &mut [[BigRational; D]],
        site: Image<D>,
    ) -> Result<bool, CoordinateConversionError> {
        match exact_lift_insphere(points, PeriodicTiePolicy::RejectFlat)? {
            InSphere::INSIDE => return Ok(true),
            InSphere::OUTSIDE => return Ok(false),
            InSphere::BOUNDARY => {}
        }
        let mut later: Vec<_> = self
            .corners
            .iter()
            .enumerate()
            .filter(|(_, corner)| corner.0 == site.0 && corner.1 > site.1)
            .collect();
        later.sort_unstable_by_key(|&(_, corner)| corner.1);
        for (slot, _) in later.into_iter().rev() {
            points.swap(slot, D + 1);
            let orientation = exact_lift_orientation(&points[..=D])?;
            points.swap(slot, D + 1);
            if orientation != Orientation::DEGENERATE {
                // Every source and every oriented cone has positive orientation.
                return Ok(orientation == Orientation::POSITIVE);
            }
        }
        Ok(false)
    }

    fn into_simplex<V>(self) -> Result<Simplex<V, D>, InsertionError> {
        // Translate the entire chart as little as possible. If the interval
        // of feasible shifts is empty, checked conversion below rejects it.
        let shift: [i32; D] = from_fn(|axis| {
            let (min, max) = self.corners.iter().fold((0, 0), |(lo, hi), (_, image)| {
                (lo.min(image[axis]), hi.max(image[axis]))
            });
            (i32::from(i8::MIN) - min)
                .max(0)
                .min(i32::from(i8::MAX) - max)
        });
        let mut keys = SimplexVertexKeyBuffer::new();
        let mut offsets = PeriodicOffsetBuffer::new();
        for (key, image) in self.corners {
            let mut offset = [0; D];
            for (axis, value) in offset.iter_mut().enumerate() {
                *value = i8::try_from(image[axis] + shift[axis]).map_err(|_| {
                    CavityFillingError::PeriodicOffsetOutOfRange {
                        simplex_key: self.source,
                        axis,
                    }
                })?;
            }
            keys.push(key);
            offsets.push(offset);
        }
        Ok(Simplex::try_new_periodic(keys, offsets).map_err(CavityFillingError::from)?)
    }
}

pub(super) fn insertion_cavity<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    model: &GlobalTopologyModelAdapter<D>,
    vertex: VertexKey,
) -> Result<(SimplexKeyBuffer, Vec<Simplex<V, D>>), InsertionError> {
    let star = Star {
        apex: (vertex, [0; D]),
        geometry: PeriodicCoordinates::new(tds, model),
    };
    let mut removed = SimplexKeyBuffer::new();
    let mut boundary = BTreeMap::new();
    for (key, cell) in tds.simplices() {
        let (center, radius_squared) = star
            .geometry
            .sphere(tds, key, cell, model)
            .map_err(verification_error)?;
        let images = conflict_images(
            key,
            &center,
            radius_squared,
            &star.geometry.points[&vertex],
            &star.geometry.periods,
        )?;
        if images.is_empty() {
            continue;
        }
        removed.push(key);
        for image in images {
            let corners = cell
                .vertices()
                .iter()
                .enumerate()
                .map(|(slot, &v)| {
                    let base = cell
                        .periodic_vertex_offsets()
                        .map_or([0; D], |all| all[slot]);
                    (v, from_fn(|i| i32::from(base[i]) - image[i]))
                })
                .collect();
            star.cone_boundary(
                &Cell {
                    source: key,
                    corners,
                },
                star.apex,
                &mut boundary,
            );
        }
    }
    let mut cells: Vec<_> = boundary.into_values().collect();
    // At most 3^D - 1 distinct neighbors. A star strictly inside the
    // half-period box needs no secondary insertions.
    let mut pending = BTreeSet::new();
    let mut processed = BTreeSet::new();
    for cell in &cells {
        star.schedule_cuts(cell, &mut pending)?;
    }
    while let Some(offset) = pending.pop_first() {
        if processed.insert(offset) {
            star.cut(&mut cells, (vertex, offset), &mut pending)?;
        }
    }
    // One quotient cell per orbit: retain it exactly in the chart of its
    // lexicographically first occurrence of the new site.
    let replacements = cells
        .into_iter()
        .filter(|cell| {
            cell.corners
                .iter()
                .all(|&(v, offset)| v != vertex || offset >= [0; D])
        })
        .map(Cell::into_simplex)
        .collect::<Result<Vec<_>, _>>()?;
    if replacements.is_empty() {
        return Err(CavityFillingError::EmptyFanTriangulation.into());
    }
    Ok((removed, replacements))
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use slotmap::KeyData;

    use super::*;

    fn source() -> SimplexKey {
        SimplexKey::from(KeyData::from_ffi(1))
    }

    fn check_conflict_images<const D: usize>() {
        let origin = from_fn(|_| BigRational::ZERO);
        let center = RationalVector::try_from_fn(|_| BigRational::ZERO).unwrap();
        let periods = from_fn(|_| BigRational::ONE);
        // The origin is inside. Each nearest axial neighbor is exactly on
        // the sphere, so no translated image should enter the conflict set.
        let images =
            conflict_images::<D>(source(), &center, BigRational::ONE, &origin, &periods).unwrap();
        assert_eq!(images, [[0; D]]);
        let mut boundary = origin;
        boundary[D - 1] = BigRational::ONE;
        let images =
            conflict_images(source(), &center, BigRational::ONE, &boundary, &periods).unwrap();
        let mut expected = [0; D];
        expected[D - 1] = -1;
        assert_eq!(images, [expected]);
    }

    macro_rules! conflict_tests {
        ($($dim:literal),+) => { pastey::paste! { $(
            #[test]
            fn [<conflict_images_exclude_sphere_boundary_ $dim d>]() {
                check_conflict_images::<$dim>();
            }
        )+ } };
    }

    conflict_tests!(2, 3, 4, 5);

    #[test]
    fn cospherical_cut_uses_the_later_copy_and_restores_rows() {
        let a = VertexKey::from(KeyData::from_ffi(1));
        let b = VertexKey::from(KeyData::from_ffi(2));
        let square = [(a, [0, 0]), (b, [0, 0]), (a, [0, 1]), (b, [0, 1])];
        for (order, expected) in [([0, 1, 2, 3], false), ([3, 2, 0, 1], true)] {
            let [first, second, third, site] = order.map(|i| square[i]);
            let cell = Cell {
                source: source(),
                corners: vec![first, second, third],
            };
            // Both triangles are positive. The other copy of b has
            // coefficient +1 at the missing corner in either ordering.
            let mut points =
                order.map(|i| [i % 2, i / 2].map(|x| BigRational::from_integer(x.into())));
            let before = points.clone();
            assert_eq!(cell.conflicts(&mut points, site).unwrap(), expected);
            assert_eq!(points, before);
        }
    }

    #[test]
    fn chart_translation_fits_exactly_the_signed_byte_range() {
        let cell = |lo, hi| Cell {
            source: source(),
            corners: [([lo, 0], 1), ([hi, 0], 2), ([lo, 1], 3)]
                .map(|(image, id)| (VertexKey::from(KeyData::from_ffi(id)), image))
                .to_vec(),
        };
        for (lo, hi) in [(-129, 126), (-128, 127), (-127, 128)] {
            let simplex = cell(lo, hi).into_simplex::<()>().unwrap();
            assert_eq!(
                simplex.periodic_vertex_offsets().unwrap(),
                &[[i8::MIN, 0], [i8::MAX, 0], [i8::MIN, 1]]
            );
        }
        assert_matches!(
            cell(-128, 128).into_simplex::<()>(),
            Err(InsertionError::CavityFilling {
                reason: CavityFillingError::PeriodicOffsetOutOfRange { simplex_key, axis: 0 },
            }) if simplex_key == source()
        );
    }
}
