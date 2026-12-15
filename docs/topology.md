# Topology

This document describes the topology-related parts of the `delaunay` crate:
Level 3 Intrinsic PL Topology validation, Euler characteristic checks, and
support for different topological spaces. Euclidean and toroidal workflows are
fully integrated; spherical support provides a real `S^D` coordinate/metric
backend plus a bounded `S^2`/`S^3` construction and validation prototype, while
full spherical integration and hyperbolic support remain future work.

If you want the user-facing guide to the full validation stack (Levels 1–5), start
with `docs/construction_and_validation.md`.

For the theoretical background and rationale behind the invariants themselves, see
[`invariants.md`](invariants.md).

## Simplicial terminology and notation

We follow [Lickorish, §2, pp. 300–301][lickorish-text] for simplices,
joins, links, and stars; §3 explains stellar subdivision and welds.
The existing [bibliography entry][lickorish-reference] owns the citation.
Write `A ≤ B` for a face and `|K|` for the geometric realization of a complex.
When used as a complex, `A` includes **all** faces of the simplex, including `∅`.
The empty simplex is a face of every simplex; the complex `{∅}` is different
from the empty collection of simplices.

| Concept | Mathematical meaning / notation | Library representation or operation |
|---|---|---|
| Join | `A ⋆ B`, `K ⋆ L` | Particular admissible joins in Pachner moves; no general join API. |
| Link | `lk(A, K)` | Vertex-link validation; `RidgeQuery::links()` / `RidgeView::links()`. |
| Star | Closed star `st(A, K) = A ⋆ lk(A, K)` | Edge/ridge `incident_simplices()` returns maximal support, with faces implicit. |
| Closure | `cl_Y(X)` in a specified space `Y`; face closure for a complex | Implicit faces; no general closure API. |
| Interior | `relint(A)` in its affine hull; `int_Y(X)` in `Y` | Realized point-location/insertion; no general interior set API. |

An abstract join combines disjoint vertex sets. A geometric simplex join
requires their combined vertices to be affinely independent. The complex join
`K ⋆ L = {A ⋆ B : A ∈ K, B ∈ L}` requires a compatible realization of all
these joins. The empty simplex satisfies `∅ ⋆ A = A`, so `{∅} ⋆ K = K`.
An arbitrary union of vertex lists is not a certified geometric join.

The link is `lk(A, K) = {B ∈ K : A ∩ B = ∅ and A ⋆ B ∈ K}`. Vertex-link
validation extracts complementary vertices from incident D-simplices, with
their faces implicit. `RidgeLinkView::edges()` returns the maximal edges of a
ridge's 1-dimensional link, with endpoints and `∅` implicit.

Unqualified **star** means the **closed star**: all simplices containing `A`
**and all their faces**. `EdgeView::incident_simplices()` and the ridge
views/queries return only incident D-simplex keys, which generate that closed
star by taking faces. They do not enumerate the closed star or an open star.

### Closed star and open star: a vertex in a triangle

Let `K` consist of triangle `abc` and its faces. Then `lk(a, K)` is edge `bc`
and its faces, and `st(a, K) = a ⋆ lk(a, K)` is **the whole triangle complex**:
`abc`, `ab`, `ac`, `bc`, `a`, `b`, `c`, and `∅`. In particular, the opposite
edge `bc` and its endpoints belong to the closed star even though they do not
contain `a`. The stored incident maximal-simplex list is just `[abc]`.

The **open star** is a subset of `|K|`: the union of `relint(B)` over simplices
`B` containing `a`. It contains `a`, the relative interiors of `ab` and `ac`,
and the relative interior of `abc`. It excludes `bc`, `b`, and `c`. It is not a
subcomplex. Here `int_|K|(|st(a, K)|) = |K|`, so it is **not** the open star.
Neither is the interior of the triangle in its affine plane, which omits `a`
and the two incident edges. An equality involving an interior must name and
justify its ambient space.

### Realization, closure, and boundary qualifications

For `X ⊆ Y`, `cl_Y(X)` is the smallest closed subset of `Y` containing `X`,
and `int_Y(X)` is the largest open subset of `Y` contained in `X`.
Combinatorial **face closure** adds every face of each selected simplex.
No general geometric-closure or face-closure
API is exposed. For a finite valid realization, the realization of face closure
equals the geometric closure of the union of the selected relative interiors.
Here closure can be taken in `|K|` or its Euclidean embedding space.

Lickorish's geometric simplices are convex hulls of affinely independent
vertices. `relint(A)` is the interior of a geometric simplex in its affine hull.
A nonempty simplex has strictly positive barycentric coordinates on
its relative interior; a vertex is its own relative interior. A triangle in
`R^3` has empty interior in `R^3` but a nonempty relative interior in its affine
plane. Its relative interior has closure equal to the closed triangle, whether
closure is taken in that plane or in `R^3`.

The face-closure correspondence above assumes finitely many simplices
with a valid realization; it does not certify arbitrary TDS coordinates.
Combinatorial subtraction also needs care: removing incident D-simplex records
leaves faces shared with surviving records. It is not set-theoretic deletion
of every face of a closed star. In stellar subdivision (§3), the replacement
`a ⋆ ∂A ⋆ lk(A, K)` retains the attaching faces of the replaced neighborhood;
the inserted point lies in `relint(A)`.

For a manifold with boundary, an **interior simplex** means a simplex not in
the boundary subcomplex: its relative interior lies in the manifold interior
`|K| \ |∂K|`. Its own boundary faces can still meet `|∂K|`. A **closed manifold**
is compact and has no manifold boundary. The library's **boundary closure**
checks mean “no boundary of the boundary” via incidence; they are not a
geometric closure operation. See [Boundary semantics](#boundary-semantics)
for periodic identifications.

The table describes ordinary simplicial complexes and local lifted periodic
complexes. In a periodic quotient, a bare vertex key can have multiple lifted
images. Ridge links use `LiftedVertexId` and translation-normalized offsets;
discarding these identities can merge distinct faces or link edges. Closed-star
and link formulas apply in those lifted complexes before quotienting.

### Audit and API scope

The terminology audit covers public edge/ridge traversal, TDS incidence,
vertex/ridge manifold validation, Pachner moves and deletion, and the active
invariant, scientific, API, and usage guides and examples:

| Surface | Interpretation |
|---|---|
| `EdgeKey::parse_edge_star`, `simplex_star_simplices`, incidence indexes, `star_simplices` | Maximal support; faces implicit. |
| `RidgeQuery` with no incident D-simplices | Empty support query; see the isolated-vertex qualification below. |
| `RidgeView`, `EdgeView` | Require nonempty incident maximal support; existing names and signatures remain appropriate. |
| Vertex/ridge links and manifold checks | Complementary maximal faces generate the link; boundary/interior is the manifold classification. |
| Pachner, deletion, “star-split” insertion | Local replacements of maximal support; counts of star simplices count D-simplices only. |
| Rust closures, path/string joins, adjacency/neighbor links | Programming meanings, unrelated to the topological operations. |

`EdgeKey::parse_edge_star` is private. A “star-split” is stellar subdivision
of the containing simplex, subject to the operation's geometric checks.
An isolated stored vertex has itself as a mathematical closed star even though
`RidgeQuery` returns no D-simplex support; Level 3 excludes isolated vertices.

No API rename or migration is needed. The empty-simplex identities
`lk(∅, K) = K`, `st(∅, K) = K`, and `lk(A, A) = {∅}` are mathematical
conventions, not additional supported queries: runtime edge/ridge keys have
nonzero arity, and the internal star helper rejects an empty vertex list.
No `SimplexKey` represents `∅`. The f-vector counts dimensions `0..=D` and
uses the ordinary, unreduced Euler characteristic.

Executable evidence lives in the edge/ridge rustdoc examples and the
`topology::ridge` unit tests, which expand implicit faces on small complexes
and check `st(A, K) = A ⋆ lk(A, K)`. The manifold tests separately verify
boundary path links and interior cycle links. These test helpers do not add a
general topology subsystem to the library.

[lickorish-reference]: ../REFERENCES.md#lickorish1999
[lickorish-text]: https://arxiv.org/html/math/9911256v1

## Intrinsic 2D triangle gluings

Use `delaunay::prelude::topology::triangle_gluing` to represent a surface from
explicit triangle and edge incidences. Each edge has a caller-chosen ID, so
parallel edges can share endpoints and loop edges can retain two distinct ends
in a vertex link. A triangle lists three directed edge uses in cyclic order.
Two sides are glued by using the same edge ID.

`TriangleGluing::try_new(Cells)` checks identities, triangle boundaries, edge
incidence, and vertex links. `components()` reports the boundary-circle count,
orientability, and Euler characteristic of each connected component. Call
`validate_orientability()` to require every component to be orientable.
`try_apply(Edit)` checks the whole candidate surface before committing and
returns the inverse edit. Versioned Serde data preserves caller-supplied IDs
and revalidates the cells on load.

This owner represents intrinsic topology without coordinates. The geometric
`Tds`, `Triangulation`, and `DelaunayTriangulation` workflows use their own
[construction and validation contracts](construction_and_validation.md).
See the [Rust API](https://docs.rs/delaunay/latest/delaunay/topology/triangle_gluing/)
for construction and edit examples and the [topology references](../REFERENCES.md#topological-manifolds-realizations-and-pl-topology-levels-3-4-validation)
for the vertex-link criterion and Δ-complex background.

## Code layout

Relevant modules (lexicographically sorted):

```text
src/
├── core/
│   ├── facet_incidence.rs
│   └── tds/
│       └── validation.rs
├── delaunay/
│   ├── query.rs
│   ├── repair.rs
│   └── validation.rs
├── geometry/
├── lib.rs
├── topology/
│   ├── characteristics/
│   │   ├── euler.rs
│   │   └── validation.rs
│   ├── manifold.rs
│   ├── ridge.rs
│   ├── spaces/
│   │   ├── euclidean.rs
│   │   ├── spherical.rs
│   │   └── toroidal.rs
│   ├── traits/
│   │   ├── global_topology_model.rs
│   │   └── topological_space.rs
│   └── triangle_gluing.rs
└── triangulation/
    ├── flips.rs
    ├── query.rs
    └── validation.rs
```

Notes:

- This repository does not use `mod.rs`; module declarations live in `src/lib.rs`.
- Topology is combinatorial: core types (`Tds`, `Simplex`, `Vertex`) keep
  topology and payload data separate from coordinate parsing. The currently
  supported caller-visible coordinate scalar is finite `f64`, stored through
  validated `Point` coordinates; exact-coordinate input, if added in the future,
  should be an explicit documented API rather than incidental generic support.
- `Tds` owns Levels 1–2 storage and checked mutation. `Triangulation` consumes
  that proof and adds the topology metadata required for Level 3; Level 3 code
  never receives raw mutable access to canonical TDS fields.

## Level 3 Intrinsic PL Topology validation (`Triangulation::is_valid_topology()`)

`Triangulation::is_valid_topology()` validates realization-independent PL-topology
invariants (Level 3). It intentionally does **not** validate lower layers
(elements or combinatorial TDS consistency), nor does it certify Level 4
realization validity or Level 5 geometric predicates.

For cumulative validation, use `Triangulation::validate()` (Levels 1–3) or
`DelaunayTriangulation::validate()` (Levels 1–5).

### Always-checked invariants

Level 3 always checks:

- **Codimension-1 facet degree** (pseudomanifold / manifold-with-boundary):
  every (D−1)-facet is incident to exactly 1 or 2 D-simplices. Public facet
  incidence APIs parse this into the owner-bound `FacetToSimplicesIndex` via
  `Tds::build_facet_to_simplices_index`; Level 3 validation builds one raw
  `FacetToSimplicesMap`, binds it to its source TDS as a
  `ValidatedFacetDegreeMap`, and reuses that owner-bound proof so boundary,
  ridge-link, vertex-link, and Euler checks cannot pair it with another topology
  owner or rebuild the same facet-degree evidence. Boundary classification also
  excludes admissible periodic self-identifications, which are closed quotient
  topology rather than boundary.
- **Codimension-2 boundary manifoldness**: if a boundary exists, it is closed
  ("no boundary of boundary"). (`topology::manifold::validate_closed_boundary`)
- **Connectedness**: a single connected component in the simplex neighbor graph.
- **No isolated vertices**: every vertex is incident to at least one simplex.
- **Euler characteristic** for the full D-dimensional simplicial complex.
  (`topology::characteristics::validation::validate_triangulation_euler_from_validated_facet_map`)

### `TopologyGuarantee`-dependent checks

`TopologyGuarantee` controls which additional PL-manifold checks Level 3 runs:

- `TopologyGuarantee::Pseudomanifold`: no additional link or orientability checks.
- `TopologyGuarantee::PLManifold`: adds ridge- and vertex-link validation and,
  in 2D/3D, intrinsic orientability. Every full Level 3 audit checks this same
  mathematical contract; `ValidationPolicy` independently selects audit cadence.

For D ≥ 4, the implemented local incidence tests are necessary but are not a
general decision procedure for whether a vertex link is a PL sphere or ball.
Accordingly, a nontrivial `PLManifold` owner in those dimensions also requires
crate-held construction provenance: Euclidean construction starts with a
simplex and preserves link type through checked cavity replacements, while the
periodic builder uses its checked image-point quotient. Explicit connectivity
and raw TDS promotion do not acquire that proof merely by requesting
`PLManifold`; they are rejected with `HighDimensionalVertexLinkUnproven` unless
the complex is the directly recognizable single-simplex case. Callers that need
only the incidence contract can request `Pseudomanifold`.

Euclidean Delaunay checkpoint restoration has a separate verified path in
D ≥ 4: it independently replays point construction and requires matching exact
vertex/coordinate and maximal-simplex signatures before restoring provenance.
Failed replay or mismatched signatures cannot supply that proof. Periodic
D ≥ 4 restoration remains unsupported. See the
[checkpoint restoration contract](construction_and_validation.md#level-2-combinatorial-consistency).

The provenance is not public metadata and cannot be selected through a fluent
builder option. It belongs to the verified owner, survives only checked
link-preserving mutations, and is deliberately lost by `Triangulation::into_tds`
and is not trusted from serialized metadata. Checkpoint replay must establish
fresh evidence; arbitrary simplex lists cannot turn local link checks into a
PL-manifold certificate.

Point-driven builders require an `ExactPredicates<D>` kernel. The built-in
kernels implement that contract through D=6, so an approximate conflict region
cannot mint the private cavity provenance used for high-dimensional publication.
In D >= 4, heuristic cavity reshaping, fan-based vertex-star retriangulation, or
arbitrary simplex-removal repair drops the evidence; a PL-manifold postcondition
then rejects and rolls back the mutation.

`Triangulation::orientation_witness()` returns the opaque coherent assignment
used by the 2D/3D Level 3 check. The witness immutably borrows its topology
owner, so its simplex-key assignments cannot survive owner mutation or be paired
with another triangulation. This is independent of Level 2 stored-ordering
coherence and Level 4 positive geometric orientation. Periodic quotient facets
contribute parity constraints through translation-normalized lifted vertex
identities, including explicit self-identifications.

Implementation pointers:

- Level 3 entry points and validation vocabulary:
  `src/triangulation/validation.rs`
  (`Triangulation::is_valid_topology`, `Triangulation::orientation_witness`,
  `OrientationWitness`, and `Triangulation::validate`)
- Owner-level topology validators: `src/triangulation/validation.rs` and
  `src/delaunay/query.rs`
  (`Triangulation::validate_ridge_links`,
  `Triangulation::validate_ridge_links_for_simplices`,
  `Triangulation::validate_vertex_links`, and the matching
  `DelaunayTriangulation` forwarding methods)
- Storage-level manifold validators: `src/topology/manifold.rs`
  (`validate_closed_boundary`, `validate_vertex_links`, `validate_ridge_links`)
- Internal raw-map reuse helpers: `src/topology/manifold.rs`
  (`ValidatedFacetDegreeMap::try_from_facet_map`, which binds and verifies both
  the source TDS and raw map,
  `validate_closed_boundary_from_validated_facet_map`,
  `validate_vertex_links_from_validated_facet_map`)
- Euler characteristic helpers: `src/topology/characteristics/{euler.rs,validation.rs}`

## Boundary semantics

Facet incidence by itself does **not** prove that a facet is a manifold boundary.
It describes how many simplex-local facet occurrences share a canonical lifted
facet identity in the TDS.
The current API keeps this distinction explicit:

- `Triangulation::facet_incidence_index()` and
  `DelaunayTriangulation::facet_incidence_index()` report raw facet incidence;
  `FacetIncidenceView::is_one_sided()` identifies one-sided incidences. This is
  a Level 1–2 incidence fact, not a topology-aware boundary classification.
- `Triangulation::boundary_facets()` and `DelaunayTriangulation::boundary_facets()`
  report true boundary facets after interpreting the incidence under the
  triangulation's `GlobalTopology`.
- `topology::manifold::classify_boundary_facet` is the semantic boundary
  classifier used by validation and query code.

This matters for periodic quotient topology. A closed self-identification
requires two distinct local facet occurrences with the same normalized lifted
identity and reciprocal neighbor slots. Both occurrences may belong to one
stored simplex; the facet is still two-sided. A facet cannot be its own mirror
occurrence. An unmatched one-sided facet in a closed topology (`Toroidal`,
`Spherical`, or `Hyperbolic`) is an invariant error, not a valid boundary.

The validation order is therefore:

1. Parse facet incidence and reject non-manifold multiplicity.
2. Classify one-sided incidences against `GlobalTopology`.
3. Validate boundary closure, ridge links, vertex links, and connectedness.
4. Use Euler characteristic as a compatibility check for the already classified
   topology.

## Euler characteristic (`topology::characteristics`)

Level 3 uses Euler characteristic (χ) as a global combinatorial consistency check.

### What is computed?

`topology::characteristics::euler::count_simplices` computes the f-vector
(f₀…f_D) for the **full** simplicial complex represented by the TDS. At the
Levels 1–2 boundary, f₀ includes every stored vertex, including an isolated
vertex not yet admitted by Level 3; a published `Triangulation` has no such
vertices. The Euler characteristic is:

```text
χ = Σ(k=0..D) (-1)^k · f_k
```

### Expected values (simple classification)

`topology::characteristics::validation::validate_triangulation_euler*` produces a
`TopologyCheckResult` containing χ, an expected value (when known), a coarse
classification, the full f-vector, and diagnostic notes.

The f-vector is an exact descriptor of the current subdivision, not a
PL-homeomorphism invariant. Bistellar moves generally change its entries while
preserving χ. Level 3 therefore recomputes the f-vector from canonical topology
at its validation boundary and derives χ from that evidence; it does not trust
an independently mutable cached count.

The expected χ is determined only when the topology is directly recognizable
or the owner carries matching construction provenance:

- `Empty` (no simplices): expected χ = 0
- `SingleSimplex(D)`: expected χ = 1
- `Ball(D)` (has boundary): expected χ = 1
- `ClosedSphere(D)` (no boundary): expected χ = 1 + (-1)^D
- `ClosedToroid(D)` (periodic quotient): expected χ = 0
- `Unknown`: no expected χ (treated as "can't decide")

Finite triangulations produced by the checked Euclidean Delaunay insertion
workflow carry the proof that their complex is a ball; when they have a
boundary, their expected classification is therefore `Ball(D)` and χ = 1.
An arbitrary complex with a boundary remains `Unknown`: annuli and many other
non-ball spaces also have boundary, so `has_boundary` does not imply χ = 1.
Likewise, toroidal metadata alone does not prove a torus; `ClosedToroid(D)` is
reserved for the checked periodic quotient construction.

Euler characteristic is not a topology detector by itself. It is an invariant
used after the manifold and boundary checks above. Many non-homeomorphic
manifolds share the same χ, especially in higher dimensions, so χ must not bless
an arbitrary gluing as toroidal or spherical without the corresponding
topological construction and local manifold checks.

### Boundary-only χ (not used by Level 3)

For research/debugging, `topology::characteristics::euler::count_boundary_simplices`
computes simplex counts for the boundary complex only (a (D−1)-dimensional
simplicial complex). This is currently not part of Level 3 validation.

## PL-manifold validators (`topology::manifold`)

The public owner-level entry points for PL-manifold link checks are:

- `Triangulation::validate_ridge_links()` and
  `DelaunayTriangulation::validate_ridge_links()` for the global codimension-2
  ridge-link screen.
- `Triangulation::validate_ridge_links_for_simplices()` and
  `DelaunayTriangulation::validate_ridge_links_for_simplices()` for localized
  post-edit diagnostics over a touched simplex frontier.
- `Triangulation::validate_vertex_links()` and
  `DelaunayTriangulation::validate_vertex_links()` for the canonical
  vertex-link PL-manifold certification.

These owner methods are the preferred API for papers, examples, tests, and
application code because they carry the triangulation's topology metadata and
avoid exposing raw TDS storage.

`src/topology/manifold.rs` also contains storage-level combinatorial validators
for manifold and PL-manifold invariants (no geometric predicates):

- `validate_closed_boundary`
- `validate_ridge_links`
- `validate_vertex_links`

The module docs explain which conditions are necessary versus sufficient,
especially for D ≥ 4, where nontrivial PL sphere/ball link recognition requires
the owner-held construction proof described above.

## Topological spaces

### Architecture: Metadata vs Behavior Models

The topology system uses a two-layer architecture to separate public API stability from
internal implementation flexibility:

**Public metadata layer**: `GlobalTopology<D>` (in `src/topology/traits/topological_space.rs`)

- Runtime enum exposed through public API
- Stores topology configuration (e.g., toroidal domain periods)
- Remains stable across implementation refactoring
- Accessible via `Triangulation::global_topology()` and `DelaunayTriangulation::global_topology()`

**Internal behavior layer**: `GlobalTopologyModel<D>` trait
(in `src/topology/traits/global_topology_model.rs`)

- Dimension-generic trait defining topology-specific operations on `f64` coordinates:
  - `canonicalize_point_in_place`: normalize coordinates to fundamental domain
  - `lift_for_orientation`: apply periodic offsets for orientation predicates
  - `periodic_domain`: expose domain periods for periodic topologies
  - `supports_periodic_facet_signatures`: indicate periodic simplex support
- Concrete implementations:
  - `EuclideanModel`: identity operations (no wrapping or lifting)
  - `ToroidalModel`: domain wrapping and lattice-offset lifting
  - `SphericalModel`: unit-sphere projection for finite nonzero
    `GlobalTopology` coordinate arrays
  - `HyperbolicModel`: scaffold for hyperbolic model operations (future work)
- Accessed internally via `GlobalTopology::model()` adapter method

This separation allows core triangulation and builder code to delegate topology-specific
behavior to model implementations without branching on the `GlobalTopology` enum throughout
the codebase.

**Topology helpers and coordinate backends** (in `src/topology/spaces/`):

- `EuclideanSpace`, `ToroidalSpace`: `f64`-oriented `TopologicalSpace` helper types
- Separate from the dimension-generic core algorithms' `GlobalTopologyModel` dispatch
- Provide utilities for specific topology computations
- Spherical Delaunay construction uses `SphericalPoint<D>` and `SphericalMetric<D>`
  as the coordinate/metric backend: `D` is the intrinsic dimension of `S^D`, and
  points carry `D + 1` ambient coordinates in `R^(D+1)`. `SphericalModel`
  remains internal metadata/model plumbing for `GlobalTopology::Spherical`, so
  its `D` is the coordinate-array length seen by `GlobalTopologyModel<D>` rather
  than the spherical Delaunay intrinsic dimension.

### Toroidal topology support

Toroidal workflows use periodic quotient construction through
`DelaunayTriangulationBuilder`. The image-point path is release-validated on
`T^2` and for compact `T^3` inputs:

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, vertex,
};
use delaunay::prelude::geometry::RobustKernel;

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.2, 0.3]?,
        vertex![0.8, 0.1]?,
        vertex![0.5, 0.7]?,
        vertex![0.1, 0.9]?,
        vertex![0.6, 0.4]?,
        vertex![0.3, 0.5]?,
        vertex![0.9, 0.2]?,
    ];

    let dt = DelaunayTriangulationBuilder::new(&vertices)
        .try_toroidal([1.0, 1.0])?
        .build_with_kernel(&RobustKernel::new())?;

    dt.validate()?;
    Ok(())
}
```

The validated image-point path currently covers `T^2` and compact `T^3`
fixtures. `T^4`/`T^5` periodic quotients fail fast pending scalable construction
work in issue #416.

For examples, see
[Builder API: toroidal construction](USING_TRIANGULATIONS.md#builder-api-toroidal-construction)
and
[`DelaunayTriangulationBuilder::try_toroidal`](https://docs.rs/delaunay/latest/delaunay/builder/struct.DelaunayTriangulationBuilder.html#method.try_toroidal).

### Future work

Spherical topology is defined in metadata/behavior-model layers and
canonicalizes finite nonzero coordinates onto the unit sphere. The bounded
`SphericalDelaunayBuilder` prototype constructs `S^2`/`S^3` Delaunay simplices from
ambient `R^3`/`R^4` points by convex-hull duality, while keeping Level 3
PL-topology validation separate from spherical Level 4/5 geometry. Full
spherical integration across `S^2`-`S^5` and hyperbolic integration remain future
work.

## Triangulation editing (`src/triangulation/`)

`src/triangulation/flips.rs` exposes explicit bistellar-flip editing APIs
(`BistellarFlips`) built on `core::algorithms::flips`. These operations:

- change the combinatorial triangulation while preserving the certified
  PL-homeomorphism class when their admissibility checks succeed,
- may change the f-vector while preserving its alternating sum, the Euler
  characteristic, and
- do not automatically restore the Delaunay property.

They operate on `Triangulation`, not `DelaunayTriangulation`, because an edit
can invalidate Level 5. After batch edits, use strict certification or the
consuming Delaunay conversion workflow (see `docs/api_design.md` and
`docs/construction_and_validation.md`). The PL-homeomorphism and regular-triangulation results
behind these operations are listed under
[Bistellar (Pachner) Moves and Delaunay Repair](../REFERENCES.md#bistellar-pachner-moves-and-delaunay-repair).

## Further reading

Primary references used throughout the topology and validation code:

1. A. Hatcher, *Algebraic Topology*, Cambridge University Press, 2002.
   - <https://pi.math.cornell.edu/~hatcher/AT/ATpage.html>
2. J. R. Munkres, *Elements of Algebraic Topology*, Addison–Wesley, 1984.
3. C. P. Rourke & B. J. Sanderson, *Introduction to Piecewise-Linear Topology*,
   Springer, 1972.
4. H. Edelsbrunner & J. Harer, *Computational Topology: An Introduction*, AMS, 2010.
5. A. Zomorodian, *Topology for Computing*, Cambridge University Press, 2005.
6. David S. Richeson, *Euler’s Gem: The Polyhedron Formula and the Birth of Topology*,
   Princeton University Press, 2008.
7. CGAL documentation (triangulation validation patterns and invariants):
   <https://doc.cgal.org/latest/Triangulation_3/index.html>
