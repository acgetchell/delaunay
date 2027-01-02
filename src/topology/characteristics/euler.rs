//! Euler characteristic computation for triangulated spaces.
//!
//! This module implements dimensional-generic Euler characteristic calculation
//! using the formula: χ = Σ(-1)^k · `f_k` where `f_k` is the number of `k`-simplices.
//!
//! # Examples
//!
//! ```rust
//! use delaunay::prelude::{construction::*, topology::validation::*};
//!
//! # #[derive(Debug, thiserror::Error)]
//! # enum ExampleError {
//! #     #[error(transparent)]
//! #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
//! #     #[error(transparent)]
//! #     Topology(#[from] delaunay::topology::TopologyError),
//! #     #[error(transparent)]
//! #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
//! # }
//! # fn main() -> Result<(), ExampleError> {
//! let vertices = vec![
//!     vertex![0.0, 0.0, 0.0]?,
//!     vertex![1.0, 0.0, 0.0]?,
//!     vertex![0.0, 1.0, 0.0]?,
//!     vertex![0.0, 0.0, 1.0]?,
//! ];
//! let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
//!
//! let result = dt.euler_check()?;
//! assert_eq!(result.chi, 1);  // Single tetrahedron has χ = 1
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

use crate::core::{
    collections::{
        FastHashMap, FastHashSet, SimplexVertexBuffer, SmallBuffer, VertexKeyBuffer,
        fast_hash_map_with_capacity,
    },
    tds::{Tds, VertexKey},
    util::permutation::for_each_combination,
};
use crate::topology::manifold::{ValidatedFacetDegreeMap, boundary_facet_keys_from_index};
use crate::topology::traits::topological_space::{GlobalTopology, TopologyError};
use std::hash::Hash;

type LiftedCellKey<const D: usize> = SimplexVertexBuffer<(VertexKey, [i16; D])>;

/// Counts of k-simplices for all dimensions 0 ≤ k ≤ D.
///
/// Stores the f-vector (f₀, f₁, ..., `f_D`) where `f_k` is the number of
/// `k`-dimensional simplices:
/// - `f₀` = vertices (`0`-simplices)
/// - `f₁` = edges (`1`-simplices)
/// - `f₂` = triangular faces (`2`-simplices)
/// - `f₃` = tetrahedral simplices (`3`-simplices)
/// - `f_D` = `D`-dimensional simplices
///
/// In the topology literature this is commonly called the **f-vector**.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::topology::validation::FVector;
///
/// // 2D triangle: 3 vertices, 3 edges, 1 face
/// let counts = FVector {
///     by_dim: vec![3, 3, 1],
/// };
///
/// assert_eq!(counts.count(0), 3);  // vertices
/// assert_eq!(counts.count(1), 3);  // edges
/// assert_eq!(counts.count(2), 1);  // faces
/// assert_eq!(counts.dimension(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FVector {
    /// `by_dim[k]` = `f_k` = number of `k`-simplices
    pub by_dim: Vec<usize>,
}

impl FVector {
    /// Get the number of `k`-simplices.
    ///
    /// Returns 0 if `k` is out of range.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::topology::validation::FVector;
    ///
    /// let counts = FVector {
    ///     by_dim: vec![4, 6, 4, 1],  // 3D tetrahedron
    /// };
    ///
    /// assert_eq!(counts.count(0), 4);  // 4 vertices
    /// assert_eq!(counts.count(1), 6);  // 6 edges
    /// assert_eq!(counts.count(2), 4);  // 4 faces
    /// assert_eq!(counts.count(3), 1);  // 1 simplex
    /// assert_eq!(counts.count(4), 0);  // out of range
    /// ```
    #[must_use]
    #[inline]
    pub fn count(&self, k: usize) -> usize {
        self.by_dim.get(k).copied().unwrap_or(0)
    }

    /// Returns the represented dimension: the last stored face-count index.
    ///
    /// Trailing zero counts still contribute to this extent. Empty storage
    /// returns zero; this is not a search for the largest nonzero face count.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::topology::validation::FVector;
    ///
    /// let counts_3d = FVector {
    ///     by_dim: vec![4, 6, 4, 1],
    /// };
    /// assert_eq!(counts_3d.dimension(), 3);
    ///
    /// let counts_2d = FVector {
    ///     by_dim: vec![3, 3, 1],
    /// };
    /// assert_eq!(counts_2d.dimension(), 2);
    /// assert_eq!(FVector { by_dim: vec![3, 3, 0] }.dimension(), 2);
    /// assert_eq!(FVector { by_dim: vec![] }.dimension(), 0);
    /// ```
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.by_dim.len().saturating_sub(1)
    }
}

/// Euler-check classification of a triangulation.
///
/// This is a coarse classification used to choose an expected Euler
/// characteristic after boundary facets have been interpreted under the
/// declared global topology. It is not a complete topological invariant:
/// different manifolds can share the same Euler characteristic.
///
/// # Variants
///
/// - `Empty`: No simplices (χ = 0)
/// - `SingleSimplex(D)`: One D-simplex (χ = 1)
/// - `Ball(D)`: D-ball with boundary (χ = 1)
/// - `ClosedSphere(D)`: Closed D-sphere without boundary (χ = 1 + (-1)^D)
/// - `ClosedToroid(D)`: Closed D-torus (χ = 0 for D ≥ 1; χ = 1 for D = 0)
/// - `Unknown`: Cannot determine topology
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::topology::validation::TopologyClassification;
///
/// let ball = TopologyClassification::Ball(3);
/// assert_eq!(format!("{:?}", ball), "Ball(3)");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyClassification {
    /// Empty triangulation (no simplices).
    Empty,

    /// Single D-simplex (first simplex).
    ///
    /// The value represents the dimension D.
    SingleSimplex(usize),

    /// Topological D-ball (has boundary).
    ///
    /// Most finite Delaunay triangulations fall into this category.
    /// The value represents the dimension D.
    Ball(usize),

    /// Closed D-sphere (no boundary).
    ///
    /// Requires spherical construction, such as the boundary of a simplex.
    /// The value represents the dimension D.
    ClosedSphere(usize),

    /// Closed D-torus (no boundary).
    ///
    /// A toroidal mesh constructed with periodic boundary identification.
    /// The Euler characteristic of `T^D` is 0 for D ≥ 1. The empty product
    /// `T^0` is a point and has Euler characteristic 1.
    /// The value represents the dimension D.
    ClosedToroid(usize),

    /// Cannot determine or doesn't fit known categories.
    Unknown,
}

/// Count all k-simplices in the triangulation.
///
/// Computes the complete f-vector (f₀, f₁, ..., `f_D`) where `f_k` is the
/// number of `k`-dimensional simplices.
///
/// # Algorithm
///
/// - `f₀` (vertices): Direct count from Tds - O(1)
/// - `f_D` (simplices): Direct count from Tds - O(1)
/// - `f_{D-1}` (facets, for D ≥ 2): Use the internal facet-incidence map - O(N·D²)
/// - Intermediate `k`: Enumerate combinations from simplices - O(N · C(D+1, k+1))
///
/// For practical dimensions (D ≤ 5), this is efficient.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::{construction::*, topology::validation::*};
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Topology(#[from] delaunay::topology::TopologyError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let vertices = vec![
///     vertex![0.0, 0.0]?,
///     vertex![1.0, 0.0]?,
///     vertex![0.5, 1.0]?,
/// ];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// let counts = dt.simplex_counts()?;
/// assert_eq!(counts.count(0), 3);  // 3 vertices
/// assert_eq!(counts.count(1), 3);  // 3 edges
/// assert_eq!(counts.count(2), 1);  // 1 face
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`TopologyError::FacetMapBuild`] if simplex enumeration fails.
pub fn count_simplices<U, V, const D: usize>(tds: &Tds<U, V, D>) -> Result<FVector, TopologyError> {
    // Raw counts are also defined for non-manifold TDSs. Only dimensions
    // above one need a facet map, and we can drop it before counting faces.
    let facet_count = if D > 1 && tds.number_of_simplices() != 0 {
        tds.build_facet_to_simplices_map()
            .map_err(|source| TopologyError::FacetMapBuild { source })?
            .len()
    } else {
        0
    };
    Ok(count_simplices_with_facet_count(tds, facet_count))
}

/// Reuses the complete map and its owner as a single input during Level 3.
pub(crate) fn count_simplices_from_facets<U, V, const D: usize>(
    facets: ValidatedFacetDegreeMap<'_, U, V, D>,
) -> FVector {
    count_simplices_with_facet_count(facets.tds(), facets.as_map().len())
}

/// Use the same face counts whether the caller built a facet index or supplied one.
fn count_simplices_with_facet_count<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    facet_count: usize,
) -> FVector {
    // Stored vertices include isolated vertices. In D=0 they are maximal
    // simplices and in D=1 they can outnumber the incident endpoints.
    let mut by_dim = vec![0usize; D + 1];
    by_dim[0] = tds.number_of_vertices();
    if D == 0 {
        return FVector { by_dim };
    }
    by_dim[D] = tds.number_of_simplices();
    if D == 1 || by_dim[D] == 0 {
        return FVector { by_dim };
    }
    by_dim[D - 1] = facet_count;

    // Intermediate dimensions (1 ≤ k ≤ D-2): enumerate combinations.
    //
    // We keep a set per k and fill them in a single pass over simplices, which is faster than
    // re-iterating all simplices once per k.
    // Skip if D <= 2 (no intermediate dimensions)
    if D > 2 {
        let mut intermediate_simplex_sets: Vec<FastHashSet<LiftedCellKey<D>>> =
            (0..(D - 2)).map(|_| FastHashSet::default()).collect();

        for (_simplex_key, simplex) in tds.simplices() {
            for simplex_dimension in 1..=D - 2 {
                let simplex_set =
                    &mut intermediate_simplex_sets[simplex_dimension.saturating_sub(1)];
                let simplex_size = simplex_dimension + 1; // k-simplex has k+1 vertices
                insert_lifted_simplices_of_size(
                    simplex.vertices(),
                    simplex.periodic_vertex_offsets(),
                    simplex_size,
                    simplex_set,
                );
            }
        }

        for simplex_dimension in 1..=D - 2 {
            by_dim[simplex_dimension] =
                intermediate_simplex_sets[simplex_dimension.saturating_sub(1)].len();
        }
    }

    FVector { by_dim }
}

fn insert_lifted_simplices_of_size<const D: usize>(
    vertex_keys: &[VertexKey],
    periodic_offsets: Option<&[[i8; D]]>,
    simplex_size: usize,
    simplex_set: &mut FastHashSet<LiftedCellKey<D>>,
) {
    for_each_combination(vertex_keys.len(), simplex_size, |indices| {
        let mut cell: LiftedCellKey<D> = indices
            .iter()
            .map(|&index| {
                let offset =
                    periodic_offsets.map_or([0; D], |offsets| offsets[index].map(i16::from));
                (vertex_keys[index], offset)
            })
            .collect();
        // Sort by key and then image. A common translation preserves that
        // order, and every difference of two i8 components fits in i16.
        cell.sort_unstable();
        if let Some(&(_, anchor)) = cell.first() {
            for (_, offset) in &mut cell {
                for (component, shift) in offset.iter_mut().zip(anchor) {
                    *component -= shift;
                }
            }
        }
        simplex_set.insert(cell);
    });
}

fn insert_simplices_of_size(
    vertex_keys: &[VertexKey],
    simplex_size: usize,
    simplex_set: &mut FastHashSet<VertexKeyBuffer>,
) {
    for_each_combination(vertex_keys.len(), simplex_size, |indices| {
        simplex_set.insert(indices.iter().map(|&index| vertex_keys[index]).collect());
    });
}

/// Count simplices on the boundary defined by the declared global topology.
///
/// A closed complex, such as a periodic triangulation of `T^2`, has no
/// boundary facets. Its boundary counts are all zero (in this case `[0, 0]`)
/// and its empty boundary has Euler characteristic zero.
///
/// # Algorithm
///
/// 1. Classify facets from the TDS incidence index using the global topology
/// 2. Collect unique vertices that appear on the boundary
/// 3. Count (D-1)-simplices (the boundary facets themselves)
/// 4. For intermediate dimensions k < D-1, enumerate k-simplices
///    from the boundary facets' vertex combinations
///
/// # Expected Euler Characteristics
///
/// For a triangulated D-ball, including a full-dimensional Euclidean convex
/// hull, the boundary is a (D-1)-sphere. The following values apply in that case.
/// - 2D triangulation: boundary is S¹ (circle) with χ = 0
/// - 3D triangulation: boundary is S² (sphere) with χ = 2
/// - 4D triangulation: boundary is S³ with χ = 0
/// - 5D triangulation: boundary is S⁴ with χ = 2
/// - Generally: χ(S^k) = 1 + (-1)^k
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::{construction::*, topology::validation::*};
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Topology(#[from] delaunay::topology::TopologyError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// // 3D tetrahedron - boundary is S² (sphere)
/// let vertices = vec![
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
/// ];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// let boundary_counts = dt.boundary_simplex_counts()?;
/// let boundary_chi = euler::euler_characteristic(&boundary_counts)?;
/// assert_eq!(boundary_chi, 2);  // S² has χ = 2
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`TopologyError::BoundaryFacetEnumeration`] if the facet index cannot
/// be built, [`TopologyError::BoundaryClassification`] if the declared global
/// topology is incompatible with the observed facet incidences, or
/// [`TopologyError::BoundaryFacetSimplexAccess`] if a matching facet view cannot
/// be reconstructed from the TDS.
pub fn count_boundary_simplices<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    global_topology: GlobalTopology<D>,
) -> Result<FVector, TopologyError> {
    // Get topology-approved boundary facets.
    let facet_index = tds
        .build_facet_to_simplices_index()
        .map_err(|source| TopologyError::BoundaryFacetEnumeration { source })?;
    let boundary_facet_keys = boundary_facet_keys_from_index(&facet_index, global_topology)
        .map_err(|source| TopologyError::BoundaryClassification {
            source: Box::new(source),
        })?;
    // Count boundary facets and unique boundary vertices in one pass. Keep the
    // facet-view construction in the pass so corrupt facet reconstruction still
    // surfaces as BoundaryFacetSimplexAccess.
    let mut num_boundary_facets = 0_usize;
    let mut boundary_vertices = FastHashSet::default();
    let mut intermediate_simplex_sets: Option<Vec<FastHashSet<VertexKeyBuffer>>> =
        (D > 2).then(|| (0..(D - 2)).map(|_| FastHashSet::default()).collect());

    for facet in tds.facets() {
        let facet = facet.map_err(|source| TopologyError::BoundaryFacetSimplexAccess { source })?;
        if !boundary_facet_keys.contains(&facet.key()) {
            continue;
        }

        num_boundary_facets += 1;
        let simplex = facet.simplex();
        let facet_index = usize::from(facet.facet_index());
        let mut facet_vertex_keys = VertexKeyBuffer::new();

        for (vertex_position, &vertex_key) in simplex.vertices().iter().enumerate() {
            if vertex_position != facet_index {
                boundary_vertices.insert(vertex_key);
                facet_vertex_keys.push(vertex_key);
            }
        }

        let Some(intermediate_simplex_sets) = intermediate_simplex_sets.as_mut() else {
            continue;
        };

        // Sort once so every generated combination is already canonical,
        // avoiding per-combination sorting.
        facet_vertex_keys.sort();
        for simplex_dimension in 1..=D - 2 {
            let simplex_set = &mut intermediate_simplex_sets[simplex_dimension.saturating_sub(1)];
            let simplex_size = simplex_dimension + 1; // k-simplex has k+1 vertices
            insert_simplices_of_size(&facet_vertex_keys, simplex_size, simplex_set);
        }
    }

    if D == 0 || num_boundary_facets == 0 {
        // The empty facet of a point contributes no nonnegative-dimensional faces.
        return Ok(FVector { by_dim: vec![0; D] });
    }

    let num_boundary_vertices = boundary_vertices.len();

    // Initialize counts for (D-1)-dimensional complex
    // by_dim[0] = vertices, by_dim[1] = edges, ..., by_dim[D-1] = (D-1)-simplices
    let mut by_dim = vec![0; D];
    by_dim[0] = num_boundary_vertices;
    by_dim[D - 1] = num_boundary_facets;

    // Count intermediate k-simplices (1 ≤ k < D-1) by enumerating combinations
    // from boundary facets.
    if let Some(intermediate_simplex_sets) = intermediate_simplex_sets {
        for simplex_dimension in 1..=D - 2 {
            by_dim[simplex_dimension] =
                intermediate_simplex_sets[simplex_dimension.saturating_sub(1)].len();
        }
    }

    Ok(FVector { by_dim })
}

/// Compute Euler characteristic from simplex counts.
///
/// Uses the alternating sum formula: χ = Σ(-1)^k · `f_k`
///
/// Counts are accumulated exactly before checking the result's range, so large
/// terms that cancel do not cause a spurious overflow. This accepts arbitrary
/// [`FVector`] counts; it does not certify that they describe a simplicial complex.
///
/// # Formula
///
/// ```text
/// χ = f₀ - f₁ + f₂ - f₃ + ... ± f_D
///   = Σ(k=0 to D) (-1)^k · f_k
/// ```
///
/// # Errors
///
/// Returns [`TopologyError::EulerCharacteristicOutOfRange`] if the exact sum
/// does not fit in `isize`. Its `value` field preserves the exact result.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::topology::validation::{FVector, euler_characteristic};
/// # fn main() -> Result<(), delaunay::topology::TopologyError> {
///
/// // 2D triangle: V=3, E=3, F=1 → χ = 3-3+1 = 1
/// let counts = FVector {
///     by_dim: vec![3, 3, 1],
/// };
/// assert_eq!(euler_characteristic(&counts)?, 1);
///
/// // 3D tetrahedron: V=4, E=6, F=4, C=1 → χ = 4-6+4-1 = 1
/// let counts_3d = FVector {
///     by_dim: vec![4, 6, 4, 1],
/// };
/// assert_eq!(euler_characteristic(&counts_3d)?, 1);
/// # Ok(())
/// # }
/// ```
pub fn euler_characteristic(counts: &FVector) -> Result<isize, TopologyError> {
    let value = euler_characteristic_wide(&counts.by_dim);
    isize::try_from(value).map_err(|_| TopologyError::EulerCharacteristicOutOfRange {
        value: Box::new(value),
    })
}

/// Accumulates arbitrary face counts without losing cancellation.
///
/// On Rust's 16-, 32-, and 64-bit targets, each term has at most 64 bits and an
/// `[usize]` slice has fewer than 2^63 entries. Even the sum of their
/// absolute values therefore fits in `i128`.
pub(in crate::topology) fn euler_characteristic_wide(counts: &[usize]) -> i128 {
    counts
        .iter()
        .enumerate()
        .map(|(k, &f_k)| {
            let sign = if k % 2 == 0 { 1 } else { -1 };
            sign * (f_k as i128)
        })
        .sum()
}

/// Borrow complete vertex identities, including any periodic offsets, for the
/// duration of one link check. A repeated edge contributes to incidence but
/// contributes only once to the degrees and Euler characteristic.
pub(in crate::topology) struct LinkGraph<'a, V> {
    edges: FastHashMap<[&'a V; 2], usize>,
    pub(in crate::topology) vertex_count: usize,
    pub(in crate::topology) max_degree: usize,
    pub(in crate::topology) degree_one_vertices: usize,
    pub(in crate::topology) connected: bool,
}

type LinkAdjacency<'a, V> = FastHashMap<&'a V, SmallBuffer<&'a V, 4>>;

impl<'a, V: Ord + Hash> LinkGraph<'a, V> {
    /// Include isolated vertices when deriving link connectivity from maximal faces.
    pub(in crate::topology) fn from_simplices<const N: usize>(
        simplices: &'a [SmallBuffer<V, N>],
    ) -> Self {
        let edges = simplices.iter().flat_map(|simplex| {
            simplex
                .iter()
                .enumerate()
                .flat_map(|(i, a)| simplex[i + 1..].iter().map(move |b| (a, b)))
        });
        let isolated = simplices
            .iter()
            .filter_map(|simplex| match simplex.as_slice() {
                [v] => Some(v),
                _ => None,
            });
        Self::build(simplices.len(), edges, isolated)
    }

    /// Let explicit link edges use the same degree and connectivity checks as simplex links.
    pub(in crate::topology) fn from_edges(edges: &'a [(V, V)]) -> Self {
        Self::build(
            edges.len(),
            edges.iter().map(|(a, b)| (a, b)),
            std::iter::empty(),
        )
    }

    /// Track edge multiplicity for boundary detection while counting each neighbor once.
    fn build(
        capacity: usize,
        edges: impl Iterator<Item = (&'a V, &'a V)>,
        isolated: impl Iterator<Item = &'a V>,
    ) -> Self {
        let mut counts = fast_hash_map_with_capacity(capacity);
        let mut adjacency: LinkAdjacency<'a, V> =
            fast_hash_map_with_capacity(capacity.saturating_mul(2));
        for (a, b) in edges {
            let edge = if b < a { [b, a] } else { [a, b] };
            let count = counts.entry(edge).or_insert(0_usize);
            *count += 1;
            if *count == 1 {
                adjacency.entry(a).or_default().push(b);
                adjacency.entry(b).or_default().push(a);
            }
        }
        for vertex in isolated {
            adjacency.entry(vertex).or_default();
        }

        let vertex_count = adjacency.len();
        let mut max_degree = 0;
        let mut degree_one_vertices = 0;
        for neighbors in adjacency.values() {
            max_degree = max_degree.max(neighbors.len());
            degree_one_vertices += usize::from(neighbors.len() == 1);
        }
        if let Some(&start) = adjacency.keys().next() {
            Self::drain_component(&mut adjacency, start, &mut SmallBuffer::new());
        }
        Self {
            edges: counts,
            vertex_count,
            max_degree,
            degree_one_vertices,
            connected: adjacency.is_empty(),
        }
    }

    /// Removing each reached vertex doubles as the visited set. The caller
    /// consumes the graph only after it has recorded all degrees.
    fn drain_component(
        adjacency: &mut LinkAdjacency<'a, V>,
        start: &'a V,
        stack: &mut SmallBuffer<&'a V, 16>,
    ) {
        stack.push(start);
        while let Some(vertex) = stack.pop() {
            if let Some(neighbors) = adjacency.remove(vertex) {
                stack.extend(neighbors);
            }
        }
    }

    /// Count each undirected edge once for the Euler characteristic, even when faces share it.
    pub(in crate::topology) fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// The caller has established that each maximal face is a triangle.
    pub(in crate::topology) fn surface_euler_characteristic(&self, faces: usize) -> i128 {
        euler_characteristic_wide(&[self.vertex_count, self.edge_count(), faces])
    }

    /// Count separate boundary loops using only edges incident to a single triangle.
    pub(in crate::topology) fn surface_boundary_component_count(&self) -> usize {
        let mut boundary = LinkAdjacency::default();
        for (&[a, b], &count) in &self.edges {
            if count == 1 {
                boundary.entry(a).or_default().push(b);
                boundary.entry(b).or_default().push(a);
            }
        }
        let starts: SmallBuffer<_, 16> = boundary.keys().copied().collect();
        let mut stack = SmallBuffer::new();
        let mut components = 0;
        for start in starts {
            if boundary.contains_key(start) {
                components += 1;
                Self::drain_component(&mut boundary, start, &mut stack);
            }
        }
        components
    }
}

/// Classifies a triangulation for Euler-characteristic compatibility checks.
///
/// This is a coarse classification, not a complete topology detector. Boundary
/// structure is interpreted through the supplied [`GlobalTopology`] so raw
/// one-sided incidence in a periodic quotient is not mistaken for boundary.
///
/// Raw TDS classification deliberately recognizes only cases whose topology is
/// directly visible without a construction theorem. Nontrivial ball and torus
/// classifications are added by the proof-bearing `Triangulation` owner when
/// its crate-controlled construction provenance matches the requested global
/// topology.
///
/// # Classification Logic
///
/// - No simplices → `Empty`
/// - One simplex with true boundary → `SingleSimplex(D)`
/// - Every other complex → `Unknown`
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::{construction::*, topology::validation::*};
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Construction(#[from] delaunay::DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Topology(#[from] delaunay::topology::TopologyError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] delaunay::prelude::geometry::CoordinateConversionError),
/// # }
/// # fn main() -> Result<(), ExampleError> {
/// let vertices = vec![
///     vertex![0.0, 0.0, 0.0]?,
///     vertex![1.0, 0.0, 0.0]?,
///     vertex![0.0, 1.0, 0.0]?,
///     vertex![0.0, 0.0, 1.0]?,
/// ];
/// let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
///
/// let classification = dt.topology_classification_for(dt.global_topology())?;
/// assert_eq!(classification, TopologyClassification::SingleSimplex(3));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`TopologyError::BoundaryFacetCount`] if the facet index cannot be
/// built, or [`TopologyError::BoundaryClassification`] if the declared global
/// topology is incompatible with the observed facet incidences. The latter
/// includes open one-sided facets in closed topology and periodic
/// self-identifications in non-periodic topology metadata.
pub fn classify_triangulation<U, V, const D: usize>(
    tds: &Tds<U, V, D>,
    global_topology: GlobalTopology<D>,
) -> Result<TopologyClassification, TopologyError> {
    let num_simplices = tds.number_of_simplices();

    // Empty triangulation
    if num_simplices == 0 {
        return Ok(TopologyClassification::Empty);
    }

    let facet_index = tds
        .build_facet_to_simplices_index()
        .map_err(|source| TopologyError::BoundaryFacetCount { source })?;
    let has_boundary = !boundary_facet_keys_from_index(&facet_index, global_topology)
        .map_err(|source| TopologyError::BoundaryClassification {
            source: Box::new(source),
        })?
        .is_empty();

    if num_simplices == 1 && has_boundary {
        Ok(TopologyClassification::SingleSimplex(D))
    } else {
        // Incidence alone does not prove a ball, sphere, or torus. The
        // proof-bearing triangulation owner applies construction provenance
        // when a value-level Euler law is justified.
        Ok(TopologyClassification::Unknown)
    }
}

/// Get expected χ for a topological classification.
///
/// # Expected Values
///
/// - `Empty`: χ = 0
/// - `SingleSimplex(_)`: χ = 1
/// - `Ball(_)`: χ = 1
/// - `ClosedSphere(d)`: χ = 1 + (-1)^d
/// - `ClosedToroid(d)`: χ = 0 for d ≥ 1; χ = 1 for d = 0
/// - `Unknown`: None
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::topology::validation::{TopologyClassification, expected_chi_for};
///
/// assert_eq!(expected_chi_for(&TopologyClassification::Empty), Some(0));
/// assert_eq!(expected_chi_for(&TopologyClassification::Ball(3)), Some(1));
/// assert_eq!(expected_chi_for(&TopologyClassification::ClosedSphere(2)), Some(2));
/// assert_eq!(expected_chi_for(&TopologyClassification::ClosedSphere(3)), Some(0));
/// assert_eq!(expected_chi_for(&TopologyClassification::ClosedToroid(0)), Some(1));
/// assert_eq!(expected_chi_for(&TopologyClassification::ClosedToroid(2)), Some(0));
/// assert_eq!(expected_chi_for(&TopologyClassification::Unknown), None);
/// ```
#[must_use]
pub fn expected_chi_for(classification: &TopologyClassification) -> Option<isize> {
    match classification {
        TopologyClassification::Empty => Some(0),
        TopologyClassification::SingleSimplex(_) | TopologyClassification::Ball(_) => Some(1),
        TopologyClassification::ClosedSphere(d) => {
            // χ(S^d) = 1 + (-1)^d
            Some(1 + if d % 2 == 0 { 1 } else { -1 })
        }
        TopologyClassification::ClosedToroid(d) => Some(isize::from(*d == 0)),
        TopologyClassification::Unknown => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tds::TdsBuilder;
    use crate::core::test_support::{single_simplex_tds, tds_with_square_vertices};
    use crate::vertex;
    use std::assert_matches;

    use crate::core::simplex::Simplex;
    use slotmap::{KeyData, SlotMap};

    #[test]
    fn mixed_zero_offset_storage_preserves_shared_edges_and_euler_characteristic() {
        let vertices = [
            vertex![0.0, 0.0, 0.0].unwrap(),
            vertex![1.0, 0.0, 0.0].unwrap(),
            vertex![0.0, 1.0, 0.0].unwrap(),
            vertex![0.0, 0.0, 1.0].unwrap(),
            vertex![0.0, 0.0, -1.0].unwrap(),
        ];
        let specs = [vec![0, 1, 2, 3], vec![0, 2, 1, 4]];
        let mut tds = TdsBuilder::new(&vertices, &specs).build().unwrap();
        let key = tds.simplex_keys().next().unwrap();
        tds.simplex_mut(key).unwrap().periodic_vertex_offsets =
            Some([[0; 3]; 4].into_iter().collect());
        let encoded = serde_json::to_string(&tds).unwrap();
        let restored: Tds<(), (), 3> = serde_json::from_str(&encoded).unwrap();
        let counts = count_simplices(&restored).unwrap();
        assert_eq!(counts.by_dim, vec![5, 9, 7, 2]);
        assert_eq!(euler_characteristic(&counts).unwrap(), 1);
    }

    #[test]
    fn lifted_cell_identity_preserves_relative_images_and_ignores_chart_translation() {
        let mut slots: SlotMap<VertexKey, ()> = SlotMap::default();
        let keys = [slots.insert(()), slots.insert(()), slots.insert(())];
        let mut cells = FastHashSet::default();
        insert_lifted_simplices_of_size::<3>(&keys, None, 2, &mut cells);
        assert_eq!(cells.len(), 3);
        insert_lifted_simplices_of_size(&keys, Some(&[[0; 3]; 3]), 2, &mut cells);
        insert_lifted_simplices_of_size(&keys, Some(&[[2, -1, 3]; 3]), 2, &mut cells);
        assert_eq!(cells.len(), 3);
        insert_lifted_simplices_of_size(&keys, Some(&[[0; 3], [1, 0, 0], [0; 3]]), 2, &mut cells);
        assert_eq!(cells.len(), 5);
    }

    /// Preserve the difference between extreme image offsets in either vertex order.
    #[test]
    fn lifted_cell_offsets_preserve_the_full_signed_image_span() {
        let mut slots: SlotMap<VertexKey, ()> = SlotMap::default();
        let key = slots.insert(());
        let mut cells = FastHashSet::default();
        for offsets in [[[i8::MIN], [i8::MAX]], [[i8::MAX], [i8::MIN]]] {
            insert_lifted_simplices_of_size(&[key, key], Some(&offsets), 2, &mut cells);
        }
        assert_eq!(cells.len(), 1);
        assert_eq!(
            cells.iter().next().unwrap().as_slice(),
            &[(key, [0]), (key, [255])]
        );
    }

    #[test]
    fn test_simplex_counts() {
        let counts = FVector {
            by_dim: vec![3, 3, 1],
        };

        assert_eq!(counts.count(0), 3);
        assert_eq!(counts.count(1), 3);
        assert_eq!(counts.count(2), 1);
        assert_eq!(counts.count(3), 0); // out of range
        assert_eq!(counts.dimension(), 2);
    }

    #[test]
    fn count_simplices_1d_includes_isolated_tds_vertices() {
        let vertices = [
            vertex!([0.0]).unwrap(),
            vertex!([1.0]).unwrap(),
            vertex!([2.0]).unwrap(),
        ];
        let simplices = [vec![0, 1]];
        let tds = TdsBuilder::new(&vertices, &simplices).build().unwrap();

        let counts = count_simplices(&tds).unwrap();

        assert_eq!(counts.by_dim, vec![3, 1]);
        assert_eq!(euler_characteristic(&counts).unwrap(), 2);
    }

    macro_rules! single_simplex_f_vector_test {
        ($name:ident, $vertices:expr, $expected:expr) => {
            #[test]
            fn $name() {
                let tds = single_simplex_tds(&$vertices);
                let counts = count_simplices(&tds).unwrap();

                assert_eq!(counts.by_dim, $expected);
                assert_eq!(euler_characteristic(&counts).unwrap(), 1);
            }
        };
    }

    single_simplex_f_vector_test!(
        count_single_simplex_1d,
        [vertex!([0.0]).unwrap(), vertex!([1.0]).unwrap()],
        vec![2, 1]
    );
    single_simplex_f_vector_test!(
        count_single_simplex_2d,
        [
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ],
        vec![3, 3, 1]
    );
    single_simplex_f_vector_test!(
        count_single_simplex_3d,
        [
            vertex!([0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0]).unwrap(),
        ],
        vec![4, 6, 4, 1]
    );
    single_simplex_f_vector_test!(
        count_single_simplex_4d,
        [
            vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0]).unwrap(),
        ],
        vec![5, 10, 10, 5, 1]
    );
    single_simplex_f_vector_test!(
        count_single_simplex_5d,
        [
            vertex!([0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 1.0, 0.0]).unwrap(),
            vertex!([0.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
        ],
        vec![6, 15, 20, 15, 6, 1]
    );

    #[test]
    fn test_insert_simplices_of_size() {
        let mut vertex_slots: SlotMap<VertexKey, ()> = SlotMap::default();
        let v0 = vertex_slots.insert(());
        let v1 = vertex_slots.insert(());
        let v2 = vertex_slots.insert(());
        let v3 = vertex_slots.insert(());

        // n < simplex_size => no combinations.
        let mut simplex_set = FastHashSet::default();
        insert_simplices_of_size(&[v0, v1], 3, &mut simplex_set);
        assert!(simplex_set.is_empty());

        // simplex_size == n => exactly one combination.
        let mut simplex_set = FastHashSet::default();
        let mut keys = vec![v2, v0, v1]; // deliberately unsorted
        keys.sort();
        insert_simplices_of_size(&keys, 3, &mut simplex_set);
        assert_eq!(simplex_set.len(), 1);

        let mut expected = VertexKeyBuffer::new();
        expected.push(v0);
        expected.push(v1);
        expected.push(v2);
        expected.sort();
        assert!(simplex_set.contains(&expected));

        // simplex_size == 1 => n singleton combinations.
        let mut simplex_set = FastHashSet::default();
        let mut keys = vec![v3, v1, v0]; // deliberately unsorted
        keys.sort();
        insert_simplices_of_size(&keys, 1, &mut simplex_set);
        assert_eq!(simplex_set.len(), keys.len());

        for &vk in &keys {
            let mut singleton = VertexKeyBuffer::new();
            singleton.push(vk);
            assert!(simplex_set.contains(&singleton));
        }

        // C(3, 2) = 3 combinations.
        let mut simplex_set = FastHashSet::default();
        let mut keys = vec![v0, v2, v1]; // deliberately unsorted
        keys.sort();
        insert_simplices_of_size(&keys, 2, &mut simplex_set);
        assert_eq!(simplex_set.len(), 3);

        let expected_pairs = [(v0, v1), (v0, v2), (v1, v2)];
        for (a, b) in expected_pairs {
            let mut pair = VertexKeyBuffer::new();
            pair.push(a);
            pair.push(b);
            pair.sort();
            assert!(simplex_set.contains(&pair));
        }
    }

    #[test]
    fn test_euler_characteristic_2d() {
        // 2D triangle: V=3, E=3, F=1 → χ = 3-3+1 = 1
        let counts = FVector {
            by_dim: vec![3, 3, 1],
        };
        assert_eq!(euler_characteristic(&counts).unwrap(), 1);
    }

    #[test]
    fn euler_characteristic_preserves_large_count_cancellation() {
        let max = isize::MAX.cast_unsigned();
        for (by_dim, expected) in [
            (vec![], 0),
            (vec![usize::MAX, usize::MAX], 0),
            (vec![usize::MAX, 0, 1, usize::MAX], 1),
            (vec![max, 0, max, max], isize::MAX),
            (vec![max + 1, 1], isize::MAX),
            (vec![0, max + 1], isize::MIN),
        ] {
            assert_eq!(euler_characteristic(&FVector { by_dim }).unwrap(), expected);
        }
    }

    #[test]
    fn euler_characteristic_reports_exact_out_of_range_value() {
        let max = isize::MAX.cast_unsigned();
        for (by_dim, expected) in [
            (vec![max, 0, 1], isize::MAX as i128 + 1),
            (vec![usize::MAX], usize::MAX as i128),
            (vec![0, usize::MAX], -(usize::MAX as i128)),
            (vec![0, max + 1, 0, 1], isize::MIN as i128 - 1),
        ] {
            assert_matches!(
                euler_characteristic(&FVector { by_dim }),
                Err(TopologyError::EulerCharacteristicOutOfRange { value }) if *value == expected
            );
        }
    }

    #[test]
    fn test_euler_characteristic_3d() {
        // 3D tetrahedron: V=4, E=6, F=4, C=1 → χ = 4-6+4-1 = 1
        let counts = FVector {
            by_dim: vec![4, 6, 4, 1],
        };
        assert_eq!(euler_characteristic(&counts).unwrap(), 1);
    }

    fn tri(a: VertexKey, b: VertexKey, c: VertexKey) -> VertexKeyBuffer {
        let mut t: VertexKeyBuffer = VertexKeyBuffer::with_capacity(3);
        t.push(a);
        t.push(b);
        t.push(c);
        t
    }

    #[test]
    fn test_triangulated_surface_euler_characteristic_single_triangle_is_one() {
        let a = VertexKey::from(KeyData::from_ffi(1));
        let b = VertexKey::from(KeyData::from_ffi(2));
        let c = VertexKey::from(KeyData::from_ffi(3));

        let mut triangles: SmallBuffer<VertexKeyBuffer, 8> = SmallBuffer::new();
        triangles.push(tri(a, b, c));

        assert_eq!(
            LinkGraph::from_simplices(&triangles).surface_euler_characteristic(triangles.len()),
            1
        );
    }

    #[test]
    fn test_triangulated_surface_boundary_component_count_single_triangle_is_one() {
        let a = VertexKey::from(KeyData::from_ffi(1));
        let b = VertexKey::from(KeyData::from_ffi(2));
        let c = VertexKey::from(KeyData::from_ffi(3));

        let mut triangles: SmallBuffer<VertexKeyBuffer, 8> = SmallBuffer::new();
        triangles.push(tri(a, b, c));

        assert_eq!(
            LinkGraph::from_simplices(&triangles).surface_boundary_component_count(),
            1
        );
    }

    #[test]
    fn test_triangulated_surface_two_triangles_sharing_edge_is_disk() {
        // Square split into two triangles (a,b,c) and (a,c,d).
        // V=4, E=5, F=2 => χ=1 (disk); boundary is one cycle.
        let a = VertexKey::from(KeyData::from_ffi(1));
        let b = VertexKey::from(KeyData::from_ffi(2));
        let c = VertexKey::from(KeyData::from_ffi(3));
        let d = VertexKey::from(KeyData::from_ffi(4));

        let mut triangles: SmallBuffer<VertexKeyBuffer, 8> = SmallBuffer::new();
        triangles.push(tri(a, b, c));
        triangles.push(tri(a, c, d));

        let graph = LinkGraph::from_simplices(&triangles);
        assert_eq!(graph.surface_euler_characteristic(triangles.len()), 1);
        assert_eq!(graph.surface_boundary_component_count(), 1);
    }

    #[test]
    fn test_triangulated_surface_tetrahedron_boundary_is_sphere() {
        // Boundary of a tetrahedron: V=4, E=6, F=4 => χ=2 (S^2), no boundary.
        let a = VertexKey::from(KeyData::from_ffi(1));
        let b = VertexKey::from(KeyData::from_ffi(2));
        let c = VertexKey::from(KeyData::from_ffi(3));
        let d = VertexKey::from(KeyData::from_ffi(4));

        let mut triangles: SmallBuffer<VertexKeyBuffer, 8> = SmallBuffer::new();
        triangles.push(tri(a, b, c));
        triangles.push(tri(a, b, d));
        triangles.push(tri(a, c, d));
        triangles.push(tri(b, c, d));

        let graph = LinkGraph::from_simplices(&triangles);
        assert_eq!(graph.surface_euler_characteristic(triangles.len()), 2);
        assert_eq!(graph.surface_boundary_component_count(), 0);
    }

    #[test]
    fn test_triangulated_surface_two_disjoint_triangles_have_two_boundary_components() {
        // Disjoint union of two triangles:
        // χ = 1 + 1 = 2, and boundary has two connected components.
        let a0 = VertexKey::from(KeyData::from_ffi(1));
        let a1 = VertexKey::from(KeyData::from_ffi(2));
        let a2 = VertexKey::from(KeyData::from_ffi(3));
        let b0 = VertexKey::from(KeyData::from_ffi(4));
        let b1 = VertexKey::from(KeyData::from_ffi(5));
        let b2 = VertexKey::from(KeyData::from_ffi(6));

        let mut triangles: SmallBuffer<VertexKeyBuffer, 8> = SmallBuffer::new();
        triangles.push(tri(a0, a1, a2));
        triangles.push(tri(b0, b1, b2));

        let graph = LinkGraph::from_simplices(&triangles);
        assert_eq!(graph.surface_euler_characteristic(triangles.len()), 2);
        assert_eq!(graph.surface_boundary_component_count(), 2);
    }

    #[test]
    fn test_triangulated_surface_periodic_grid_torus_has_chi_zero_and_no_boundary() {
        // A small triangulated torus (T^2): χ(T^2) = 0 and it has no boundary.
        const N: usize = 3;
        const M: usize = 3;
        const BASE: u64 = 1_000;

        let v = |i: usize, j: usize| -> VertexKey {
            let idx = i * M + j;
            let idx_u64 = u64::try_from(idx).unwrap();
            VertexKey::from(KeyData::from_ffi(BASE + idx_u64))
        };

        let mut triangles: SmallBuffer<VertexKeyBuffer, 8> = SmallBuffer::new();
        for i in 0..N {
            for j in 0..M {
                let i1 = (i + 1) % N;
                let j1 = (j + 1) % M;

                let v00 = v(i, j);
                let v10 = v(i1, j);
                let v01 = v(i, j1);
                let v11 = v(i1, j1);

                triangles.push(tri(v00, v10, v01));
                triangles.push(tri(v10, v11, v01));
            }
        }

        let graph = LinkGraph::from_simplices(&triangles);
        assert_eq!(graph.surface_euler_characteristic(triangles.len()), 0);
        assert_eq!(graph.surface_boundary_component_count(), 0);
    }

    #[test]
    fn test_expected_chi_for() {
        assert_eq!(expected_chi_for(&TopologyClassification::Empty), Some(0));
        assert_eq!(
            expected_chi_for(&TopologyClassification::SingleSimplex(3)),
            Some(1)
        );
        assert_eq!(expected_chi_for(&TopologyClassification::Ball(3)), Some(1));
        assert_eq!(
            expected_chi_for(&TopologyClassification::ClosedSphere(2)),
            Some(2)
        );
        assert_eq!(
            expected_chi_for(&TopologyClassification::ClosedSphere(3)),
            Some(0)
        );
        assert_eq!(expected_chi_for(&TopologyClassification::Unknown), None);
        assert_eq!(
            expected_chi_for(&TopologyClassification::ClosedToroid(0)),
            Some(1)
        );
        assert_eq!(
            expected_chi_for(&TopologyClassification::ClosedToroid(2)),
            Some(0)
        );
        assert_eq!(
            expected_chi_for(&TopologyClassification::ClosedToroid(3)),
            Some(0)
        );
    }

    fn build_closed_2d_surface_tds() -> Tds<(), (), 2> {
        // Build the boundary of a tetrahedron as a 2D simplicial complex (a closed S^2):
        // 4 triangles on 4 vertices, with every edge shared by exactly 2 triangles.
        let (mut tds, [v0, v1, v2, v3]) = tds_with_square_vertices();

        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v2], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v1, v3], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v0, v2, v3], None).unwrap(),
            )
            .unwrap();
        let _ = tds
            .insert_simplex_with_mapping(
                Simplex::try_new_with_data(vec![v1, v2, v3], None).unwrap(),
            )
            .unwrap();

        tds
    }

    #[test]
    fn raw_closed_s2_incidence_remains_unclassified_without_provenance() {
        let tds = build_closed_2d_surface_tds();

        let classification = classify_triangulation(&tds, GlobalTopology::Euclidean).unwrap();
        assert_eq!(classification, TopologyClassification::Unknown);

        let counts = count_simplices(&tds).unwrap();
        assert_eq!(counts.by_dim, vec![4, 6, 4]);
        assert_eq!(euler_characteristic(&counts).unwrap(), 2);
    }

    #[test]
    fn point_has_empty_boundary_vector() {
        let vertices = [vertex!([0.0_f64; 0]).unwrap()];
        let tds = TdsBuilder::new(&vertices, &[vec![0]]).build().unwrap();
        let boundary = count_boundary_simplices(&tds, GlobalTopology::Euclidean).unwrap();
        assert_eq!(boundary.by_dim, [] as [usize; 0]);
        assert_eq!(euler_characteristic(&boundary).unwrap(), 0);
    }

    #[test]
    fn test_count_boundary_simplices_no_boundary_is_zero() {
        let tds = build_closed_2d_surface_tds();

        let boundary_counts = count_boundary_simplices(&tds, GlobalTopology::Euclidean).unwrap();
        assert_eq!(boundary_counts.by_dim, vec![0, 0]);
        assert_eq!(euler_characteristic(&boundary_counts).unwrap(), 0);
    }
}
