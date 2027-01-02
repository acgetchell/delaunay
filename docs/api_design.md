# API Design: Construction and Local Move Editing

This document explains the public API design for working with Delaunay
triangulations: construction and vertex lifecycle APIs for maintaining Delaunay
triangulations, and the Pachner move API for explicit local topology edits.

## Overview

This guide covers two workflows for geometric triangulations:

1. **Builder API** (`DelaunayTriangulation::insert_vertex` / `::delete_vertex`)
   - High-level construction and maintenance of Delaunay triangulations
   - Automatically maintains the Delaunay property (empty circumsphere)
   - Designed for building triangulations from point sets
   - Uses cavity-based insertion and fan retriangulation

2. **Pachner Move API** (`prelude::pachner::PachnerMoves` trait)
   - Explicit local topology editing via Pachner move requests
   - Explicit control over individual topology operations
   - Does **not** automatically restore the Delaunay property
   - Designed for topology manipulation, research, and custom algorithms
   - Keeps raw flip primitives out of preludes; expert callers who need that
     lower-level contract import `delaunay::flips` directly

For coordinate-free 2D surfaces with explicit edge identities, use
[`TriangleGluing`](topology.md#intrinsic-2d-triangle-gluings).

Examples that derive `thiserror::Error` assume the example crate includes
`thiserror`; run `cargo add thiserror` alongside `delaunay` when copying those
snippets into an application.

## When to Use Each API

### Use the Builder API when

- Building a Delaunay triangulation from a set of points
- Adding/deleting vertices while maintaining the Delaunay property
- You need automatic geometric property preservation
- Working with standard computational geometry workflows

**Example use cases:**

- Computing convex hulls
- Nearest-neighbor queries
- Supplying triangulation data to downstream Voronoi/dual-simplex analysis
  (the crate does not yet extract Voronoi diagrams directly)
- Mesh generation
- Scientific simulations requiring Delaunay meshes

### Use the Pachner Move API when

- Implementing custom topological algorithms
- Researching bistellar flip sequences
- Building non-Delaunay triangulations with specific properties
- Experimenting with topology transformations
- You need explicit control over topology changes

**Example use cases:**

- Implementing custom Delaunay repair strategies
- Topology optimization algorithms
- Research on triangulation properties
- Building triangulations with non-Delaunay constraints
- Educational demonstrations of bistellar flip theory

## Builder API Reference

Construction builders mirror the proof hierarchy. Use `TdsBuilder` when the
vertices and maximal-simplex connectivity are already known,
`TriangulationBuilder` when that TDS must be certified for a topology and
coordinate realization, `DelaunayRefinementBuilder` when a `Triangulation`
must cross Level 5, and `DelaunayTriangulationBuilder` when connectivity must be
inferred from a point set. Each `build()` is a failure-atomic publication
boundary: it returns a fully valid owner for that layer or a typed error.

Each proof transition has one public fluent builder. `TriangulationBuilder`
defaults to non-mutating Levels 3–4 certification; `.canonicalizing()` selects
transactional orientation normalization before that proof. Strict success preserves owner identity, generation, simplex
ordering, and avoids a rollback snapshot. Canonicalizing success may normalize
simplex orientation and advance the structural generation. A rollback journal
records the original structure of touched simplices. Both modes use the same
final Levels 3–4 certification, preserve payloads without cloning them, and
return the unchanged input TDS on failure.

`DelaunayRefinementBuilder` likewise defaults to strict Level 5 certification.
`.repair_by_flips()` changes its type state and enables `.max_flips(...)` and
`.fallback_rebuild(...)`. Strict certification neither mutates the
triangulation nor allocates a rollback snapshot. Repair mode is transactional
and returns the exact Levels 1–4 owner on failure. Neither builder infers
connectivity at these proof boundaries. See
[`invariants.md`](invariants.md#builder-publication-contracts) for the complete
contract.

Public staged construction uses `TdsDraft` for explicit vertices and maximal
simplices, and `DelaunayIncrementalBuilder` for point-driven connectivity
inference. Both expose genuine mutations before `finish()` returns the
corresponding proof-bearing owner, but their nouns reflect different scopes:
`TdsDraft` belongs to one Levels 1–2 publication boundary, while the incremental
builder orchestrates every boundary through Level 5. The generic layer has no
public `TriangulationDraft`: once a TDS exists, its
explicit connectivity is complete, so `TriangulationBuilder` is the single
publication API with strict and canonicalizing modes. An internal `TriangulationDraft` remains only
as unpublished implementation state shared by that builder and higher-layer
construction. The verified empty complex is publishable, while a non-empty TDS
bootstrap without a maximal simplex is not.

Internally, `TdsDraft` and `TriangulationDraft` use distinct crate-private
unpublished wrappers, so incomplete or uncertified storage cannot be mistaken
for its published owner without adding caller-selectable typestate parameters
to the public types. `DelaunayIncrementalBuilder` uses a private
`DelaunayBootstrapWorkspace` that stores `TdsDraft` together with its kernel and
topology options. The first maximal
simplex must pass Levels 1–5 before the
builder changes state to a verified `DelaunayTriangulation`; a failed transition
restores the exact pre-insertion bootstrap, while successful publication keeps
the `VertexKey`s already returned to the caller. Subsequent insertions use the
verified owner's transactional path. The private, mutation-free
`DelaunayTriangulationDraft` is reserved for the final
`Triangulation`-to-`DelaunayTriangulation` proof transition and is shared by
strict refinement, repair, batch construction, incremental-builder publication, and
restoration. The separate private `DelaunayBatchWorkspace` owns the mutable
algorithm and cache state used by point-set batch construction; it is not a
proof-bearing draft.

The Delaunay builder parses explicit simplex indices once and carries that
typed evidence into `TdsBuilder`; the lower builder does not reinterpret the
same raw vectors. Likewise, Level 5 publication accepts retained fast-path
evidence only as a validation-created certificate tied to owner identity,
generation, and global topology. Callers cannot select that fast path with
metadata alone.

The valid empty complex may be published, but positive-dimensional insertion on
that published owner cannot expose a partial bootstrap. Construct incrementally
from empty through `DelaunayIncrementalBuilder`; use
`DelaunayTriangulation::insert_vertex` only after a maximal simplex exists.

### Simple Construction: `DelaunayTriangulationBuilder`

For most use cases, the builder with default options is sufficient:

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, vertex,
};

fn main() -> DelaunayResult<()> {
    // Simple construction from vertices (Euclidean space, default options)
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    // Incremental insertion (maintains Delaunay property)
    let new_vertex = vertex![0.5, 0.5, 0.5]?;
    let inserted_key = dt.insert_vertex(new_vertex)?;

    // Vertex deletion certifies Levels 1–5 on success and rolls back on failure.
    dt.delete_vertex(inserted_key)?;
    dt.validate()?;
    Ok(())
}
```

### Advanced Construction: `DelaunayTriangulationBuilder`

For advanced configuration (toroidal topology, custom validation policies, etc.),
use `DelaunayTriangulationBuilder`:

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee, vertex,
};
use delaunay::prelude::validation::ValidationPolicy;

fn main() -> DelaunayResult<()> {
    // Euclidean triangulation with an explicit topology guarantee.
    let vertices = vec![
        vertex![0.0, 0.0]?,
        vertex![1.0, 0.0]?,
        vertex![0.0, 1.0]?,
    ];

    let mut dt = DelaunayTriangulationBuilder::new(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .validation_policy(ValidationPolicy::Always)
        .build()?;

    // Works like any other DelaunayTriangulation
    dt.insert_vertex(vertex![0.25, 0.75]?)?;
    Ok(())
}
```

**When to use the Builder:**

- **Toroidal construction**: Use `.try_toroidal([1.0, 1.0])` for periodic image-point construction.
  This path is release-validated on `T^2` and compact `T^3`; `T^4`/`T^5`
  fail fast pending scalable quotient construction in issue #416.
- **Custom topology guarantees**: Choose PL-manifold or pseudomanifold invariants
- **Custom validation policies**: Configure `ValidationPolicy` independently via
  the builder or `dt.try_set_validation_policy(...)`, which returns typed
  feedback for incompatible policy/guarantee pairs.
- **Batch repair policies**: Configure construction-time Delaunay repair cadence
  through `ConstructionOptions::with_batch_repair_policy`

See `docs/topology.md` for more on toroidal triangulations and `docs/construction_and_validation.md`
for topology guarantee and validation policy details.

### Key Characteristics

- **Automatic property preservation**: Insertion and deletion publish only
  after their checked repair/certification paths preserve the Delaunay
  empty-circumsphere property; failures roll back the owner
- **Cavity-based insertion**: New vertices are inserted by identifying conflicting simplices, removing them, and filling the cavity
- **Transactional vertex deletion**: Vertex deletion uses an inverse k=1 fast path
  when possible and fan-based retriangulation otherwise. If post-deletion
  Delaunay repair or orientation canonicalization fails, the triangulation and
  internal caches are restored to their pre-deletion state.
- **Auxiliary data**: Vertices and simplices carry optional user data (`U` / `V`). Read via `vertex.data()` /
  `simplex.data()`, write via checked `dt.set_vertex_data(key, data)?` /
  `dt.set_simplex_data(key, data)?` calls (O(1), invariant-preserving, typed failure for stale keys).
  See [`USING_TRIANGULATIONS.md`](USING_TRIANGULATIONS.md) for examples.
- **Error handling**: Operations fail gracefully if they would violate invariants (see
  [`invariants.md`](invariants.md)). Mutating operations that invoke repair use
  typed repair diagnostics where available, for example
  `RepairOperationFailed { operation, source }`.
- **Validation**: The active `ValidationPolicy` (set with
  `dt.try_set_validation_policy(...)`) governs automatic
  full-complex Levels 1–4 audits. Changed-scope Levels 1–4 postconditions remain mandatory.

### Simplex Barycenters For Local Editing

`Triangulation::simplex_barycenter(simplex_key)` computes a topology-aware barycenter for
a live `D`-simplex. Mathematically, the barycenter of a nondegenerate simplex lies in its
relative interior (in its affine hull); floating-point averaging is still subject to the
insertion operation's geometric checks. In Euclidean triangulations it returns the arithmetic average of the simplex
vertices. In periodic image-point triangulations it lifts vertices through their stored periodic
offsets before averaging, then canonicalizes the result back into the topology domain.

Use the returned point when a workflow needs a deterministic local-editing coordinate, especially for
k=1 Pachner insert proposals. The method revalidates the detached `SimplexKey` against the live
triangulation and returns `SimplexBarycenterError` for stale keys, malformed simplex arity, missing
vertices, offset mismatches, topology lift/canonicalization failures, and invalid averaged points.

## Pachner Move API Reference

Import `PachnerMoves` from `prelude::pachner`. Calling `propose_pachner`
checks a move against the current triangulation. You can inspect the proposal
with `can_attempt_on` before consuming it with `attempt_on`. Both operations
check the owner and its topology generation.

This example splits one tetrahedron and reverses the split. For k=2 and k=3,
see [the topology editing example](../examples/topology_editing.rs), which
selects interior facets and ridges from a larger mesh.

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, vertex,
};
use delaunay::prelude::pachner::{PachnerMove, PachnerMoves};

fn main() -> DelaunayResult<()> {
    // Start with a valid triangulation
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let mut dt = DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?;

    // k=1 move: Insert a vertex into a simplex (splits simplex into D+1 simplices)
    let Some((simplex_key, _)) = dt.simplices().next() else {
        return Ok(());
    };
    let proposal = dt.propose_pachner(PachnerMove::K1Insert {
        simplex_key,
        vertex: vertex![0.25, 0.25, 0.25]?,
    })?;
    let preview = proposal.can_attempt_on(&dt)?;
    assert_eq!(preview.removed_simplices.len(), 1);
    let info = proposal.attempt_on(&mut dt)?;
    assert_eq!(info.new_simplices.len(), 4);

    // k=1 inverse: Remove a vertex (collapses its star)
    let vertex_key = info.inserted_face_vertices[0];
    let removed = dt.propose_pachner(PachnerMove::K1Remove { vertex_key })?
        .attempt_on(&mut dt)?;
    assert_eq!(removed.removed_simplices.len(), 4);
    assert_eq!(dt.number_of_simplices(), 1);
    dt.validate()?;
    Ok(())
}
```

### Available Flip Operations

Here **star** means the closed star, with faces implicit when only incident
D-simplices are listed. The admissible replacement is `A ⋆ ∂B` ↔ `∂A ⋆ B`
([Lickorish §2, Definition 2.3](../REFERENCES.md#lickorish1999)); see the
[terminology and closed/open-star example](topology.md#simplicial-terminology-and-notation).

#### k=1 Moves (Simplex Split/Merge)

- **Forward (`PachnerMove::K1Insert`)**: Insert a vertex into a simplex, splitting it into D+1 simplices
  - Valid for D ≥ 1
  - Replaces 1 simplex with D+1 simplices
  - Removed face: the entire simplex (D-simplex)
  - Inserted face: the new vertex (0-simplex)

- **Inverse (`PachnerMove::K1Remove`)**: Remove a vertex, collapsing its star
  - Requires the closed star to be a stellar subdivision of a D-simplex: the vertex link is its boundary, with D+1 incident D-simplices
  - Replaces D+1 simplices with 1 simplex

#### k=2 Moves (Facet Flip)

- **Forward (`PachnerMove::K2`)**: Flip a facet shared by 2 simplices
  - Valid for D ≥ 2
  - Replaces 2 simplices with D simplices
  - Removed face: the shared facet ((D-1)-simplex)
  - Inserted face: an edge (1-simplex)

- **Inverse (`PachnerMove::K2Inverse`)**: Flip from an edge star
  - Valid for D ≥ 3; D < 3 returns `FlipError::UnsupportedDimension`
  - Requires an edge with D incident D-simplices and the admissible link pattern
  - Replaces D simplices with 2 simplices

#### k=3 Moves (Ridge Flip)

- **Forward (`PachnerMove::K3`)**: Flip a ridge
  - Valid for D ≥ 3
  - Replaces 3 simplices with D-1 simplices
  - Removed face: a ridge ((D-2)-simplex)
  - Inserted face: a triangle (2-simplex)

- **Inverse (`PachnerMove::K3Inverse`)**: Flip from a triangle star
  - Valid for D ≥ 4; D < 4 returns `FlipError::UnsupportedDimension`
  - Requires a triangle with D-1 incident D-simplices and the admissible link pattern
  - Replaces D-1 simplices with 3 simplices

In 3D, a triangle is a facet: reverse a `K3` move with `K2` on the inserted
triangular facet. `K3Inverse` is the dedicated triangle-star operation for D ≥ 4.

### Key Characteristics

- **Explicit control**: You specify exactly which flip to perform
- **Provenanced proposals**: Raw `PachnerMove` values are parsed into
  `PachnerProposal` values before dry-run or mutation
- **No automatic property preservation**: The Delaunay property is **not** maintained automatically
- **Reversible**: Each forward move has a corresponding inverse
- **Geometric validation**: Flips check for degeneracy and manifold preservation
- **Flexible**: Can be used to build custom repair or optimization algorithms

### Proposal Provenance

`PachnerMove` is a raw detached request. It can be stored, randomized, or queued,
but it is not proof that its handles are still live or that they came from the
target triangulation. `propose_pachner(...)` is the raw-to-provenanced
boundary: it validates the local move preconditions, then stamps the resulting
`PachnerProposal` with the current topology owner and structural generation
while carrying the proven feasibility report inward.

Two runtime-only TDS primitives provide that provenance:

- `TopologyOwnerId` is an opaque identity for one live topology owner. Ordinary
  clones and deserialization get fresh identities, while internal rollback
  snapshots preserve identity so failure-atomic mutation paths can restore the
  same owner.
- The topology generation increments on structural mutation. It is an
  invalidation stamp for caches, proposals, and detached topology artifacts; it
  is not serialized.

`PachnerProposal::can_attempt_on(...)` and `PachnerProposal::attempt_on(...)`
are the dry-run and mutation paths. They reject proposals from another owner
with `FlipError::WrongTopologyOwner` and proposals from an older generation with
`FlipError::StaleTopologyProposal` before interpreting runtime-local keys.
`can_attempt_on(...)` returns the feasibility proof stored in the proposal after
that provenance check; `attempt_on(...)` still revalidates through the selected
primitive mutation path before changing topology.

This design supports future concurrent proposal workflows: worker threads can
compute or filter candidate moves against an immutable snapshot, then a
coordinator can attempt selected proposals against the canonical owner and treat
losing stale proposals as typed, expected failures. It does not by itself make
topology mutation concurrent; shared mutable access still needs an explicit
synchronization or transaction design.

### Important Caveats

⚠️ **The Pachner Move API does not preserve the Delaunay property automatically.**

Pachner moves therefore operate on `Triangulation`, the Levels 1–4 owner. After
applying flips, you should:

1. Call `tri.validate_realization()?` to check Level 4 before requesting Level 5
   certification.

2. Consume the edited value with
   `DelaunayRefinementBuilder::new(tri).repair_by_flips().build()` when you need
   a `DelaunayTriangulation` again. Add `.fallback_rebuild(true)` for bounded
   rebuild recovery.

## Combining Both APIs

You can mix both APIs in the same workflow:

```rust
use delaunay::prelude::construction::{
    DelaunayError, DelaunayResult, DelaunayTriangulationBuilder, vertex,
};
use delaunay::prelude::delaunayize::{DelaunayRefinementBuilder, DelaunayizeError};
use delaunay::prelude::geometry::AdaptiveKernel;
use delaunay::prelude::pachner::{PachnerMove, PachnerMoves};
use delaunay::prelude::triangulation::Triangulation;
use delaunay::RefinementError;

#[derive(Debug, thiserror::Error)]
enum ExampleError {
    #[error(transparent)]
    Delaunay(#[from] DelaunayError),
    #[error(transparent)]
    Delaunayize(#[from] DelaunayizeError),
}

fn edit_topology() -> DelaunayResult<Triangulation<AdaptiveKernel<f64>, (), (), 3>> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let mut tri = DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?;

    // Successful construction of these four affinely independent vertices
    // produces one tetrahedron. Keep the empty branch explicit instead of panicking.
    let Some((simplex_key, _)) = tri.simplices().next() else {
        return Ok(tri);
    };
    let split = tri.propose_pachner(PachnerMove::K1Insert {
        simplex_key,
        vertex: vertex![0.25, 0.25, 0.25]?,
    })?
    .attempt_on(&mut tri)?;
    assert_eq!(split.new_simplices.len(), 4);
    Ok(tri)
}

fn main() -> Result<(), ExampleError> {
    let tri = edit_topology()?;
    let converted = DelaunayRefinementBuilder::new(tri)
        .repair_by_flips()
        .build()
        .map_err(RefinementError::into_reason)?;
    converted
        .triangulation
        .validate()
        .map_err(DelaunayError::from)?;
    Ok(())
}
```

## Validation and Guarantees

Both APIs work with the same validation framework but have different guarantees:

### Builder API Guarantees

- ✅ Maintains **Element Validity** and **Combinatorial Consistency** (Levels 1-2)
- ✅ Maintains **Intrinsic PL Topology** (Level 3, controlled by `TopologyGuarantee`)
- ✅ Designed to maintain **Valid Realization** (Level 4) and the implemented
  **Geometric Predicates** for Delaunay (Level 5)
- ✅ Fails gracefully if invariants cannot be maintained

### Pachner Move API Guarantees

- ✅ Maintains **Element Validity** and **Combinatorial Consistency** (Levels 1-2)
- ✅ Preserves the certified **Intrinsic PL Topology** (Level 3) under the
  triangulation's `TopologyGuarantee`
- ✅ The ordinary `PachnerProposal::attempt_on` path revalidates **Valid
  Realization** (Level 4) and rolls back a move that cannot preserve it
- ✅ Checks **geometric degeneracy** (prevents degenerate flips)
- ⚠️ Does **not** automatically maintain Delaunay property
- ✅ The result remains represented as `Triangulation`, so it cannot claim
  Level 5 until consuming certification succeeds

### Validation Levels

Use the layer-specific checks to inspect one invariant. Use
`validation_report()` to collect diagnostics across all five levels.

```rust
use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};

fn main() -> DelaunayResult<()> {
    let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    let tri = dt.as_triangulation();
    assert!(dt.is_valid_structure().is_ok());  // Level 2
    assert!(tri.is_valid_topology().is_ok());  // Level 3
    assert!(tri.is_valid_realization().is_ok()); // Level 4
    assert!(dt.is_valid_delaunay().is_ok());   // Level 5
    assert!(dt.validation_report().is_ok());
    Ok(())
}
```

The free TDS-based `delaunay_violation_report`, `find_delaunay_violations`, and
`debug_print_first_delaunay_violation` functions require `&GlobalTopology<D>`
after the TDS argument, because storage alone does not carry domain periods.
Owner methods supply their stored topology and retain their existing signatures.
Periodic detailed reports check all lattice images using the exact stored
coordinate and period bits, including other images of a simplex's own vertices.
They report strict empty-sphere violations; cospherical boundaries do not apply
symbolic tie-breaking. Incompatible model/offset combinations return typed errors.

## Implementation Details

### Internal Organization

- **Builder API**: Implemented in `delaunay::construction`, `delaunay::builder`,
  and `delaunay::incremental_builder`; shared insertion primitives and failures
  live separately in `core::algorithms::insertion`
- **Pachner Move API**: Implemented in `delaunay::pachner` over the primitive
  `delaunay::flips` trait and `core::algorithms::flips` internals
- **Low-level primitives**: Context builders and flip application functions are `pub(crate)` in `core::algorithms::flips`

### Borrowed Views, Handles, Snapshots, And Rollback State

Topology APIs use names to make ownership visible:

- `*View` values borrow the canonical owner or are lifetime-bound to it, so they
  cannot outlive the storage they observe. Examples include `FacetView<'tds>`,
  `EdgeView<'tds>`, `RidgeView<'tds>`, `RidgeLinkView<'tds>`,
  `IncidenceView<'tds>`, `EdgeIndex<'tds, D>`, `SimplexNeighborIndex<'tds>`,
  and `TriangulationAdjacency<'tds, D>`.
- `FacetToSimplicesIndex` owns its incidence map and borrows the TDS that
  produced it. An entry borrows the index. A complete index covers each
  simplex-local facet slot exactly once, including both sides of periodic
  identifications. A local insertion check covers only the touched facet
  stars and cannot supply evidence for whole-mesh checks.
- Borrowed slices over canonical storage follow the same rule. For example,
  `Tds::simplex_vertices(simplex_key)` validates the key relation, then returns
  the simplex's stored `&[VertexKey]` instead of copying detached keys into a
  buffer.
- `*Handle` and `*Key` values are detached, copyable runtime references. They
  may be queued, stored, or returned from snapshots, but callers must validate
  them against a live owner before reading through them. Examples include
  `VertexKey`, `SimplexKey`, `FacetHandle`, `RidgeHandle`, `EdgeKey<D>`, and
  `TriangleHandle`. Facet and ridge handles select slots in the current
  simplex ordering. To queue a move across edits, create a `PachnerProposal`
  while the intended face is current. Its owner and generation identify
  the state in which the move was checked.
- Proof-bearing runtime candidates such as `RidgeCandidate<D>` may validate
  local arity, uniqueness, and canonical ordering without borrowing an owner,
  but they are still detached storage-local values. Convert them to
  `RidgeQuery<'tds>` before asking live-TDS questions that may have an empty
  answer, or to `RidgeView<'tds>` when the API requires an existing ridge.
  `RidgeView` construction proves the candidate vertices are live and have a
  nonempty incident D-simplex support.
- Toroidal covering-space identities such as `LiftedVertexId` and
  `LiftedLinkEdge` live under `topology::spaces::toroidal`. They are runtime
  graph identities, not TDS storage entries or durable IDs. They preserve
  periodic image identity for link traversal and validation; collapsing them to
  bare `VertexKey`s is an explicit quotient-space operation.
- Owned snapshots are allowed only when the data must cross a persistence,
  detached-analysis, or cache boundary. `TdsSnapshot`/`RawTdsSnapshot` are the
  durable UUID persistence boundary. `ConvexHull` is an immutable geometric
  snapshot: construction copies hull vertices and payloads, omits runtime-local
  TDS handles, and certifies nondegenerate supporting facets before publication.
  `ConvexHull::facets()` then returns views borrowed from that owned snapshot,
  so hull queries remain valid after the source triangulation changes or drops.
- Derived mutation inputs retain their owner borrow. `ConflictRegion<'tri>`
  binds conflict simplices and cavity facets to one immutable triangulation.
  Local facet repair runs inside a mutation. Raw conflict buffers and
  facet-issue maps stay implementation details.
- Transactional rollback state owns exact touched-record before-images while an
  operation is in flight. The owner-bound TDS journal preserves generational
  keys with transaction tombstones and restores canonical incidence, topology,
  generation, and owner-coupled state. The incremental bootstrap carries the
  same identity-checked journal through its private Levels 1–5 publication
  transition, committing only after final certification. Detached
  copy-on-success workspaces are distinct from canonical-owner rollback and may
  still clone their own input.

### Simplex-Local Incidence Query Vocabulary

The public incidence-query surface names topology by simplex dimension, not by
one downstream move type:

| Concept | Simplex dimension | Current public shape |
|---|---:|---|
| Vertex | 0 | `VertexKey`, `adjacent_simplices(vertex)` |
| Edge | 1 | `EdgeKey<D>`, `EdgeView`, `incident_edges(vertex)` |
| Ridge | `D - 2` | `RidgeCandidate<D>`, `RidgeQuery<'tds>`, `RidgeView<'tds>` |
| Facet | `D - 1` | `FacetHandle`, `FacetView<'tds>`, `FacetToSimplicesIndex<'tds, ...>` |
| Cell | `D` | `SimplexKey`, `Simplex<V, D>` |

`EdgeKey<D>` includes the relative lattice displacement between its canonical
endpoints. Periodic edges with equal quotient endpoints can therefore remain
distinct, and nonzero-displacement self-loops are represented. `edge_key(a, b)`
returns `EdgeKeyError::AmbiguousEndpoints` when several classes join the pair;
select an occurrence with `edge_key_from_simplex(simplex_key, [i, j])` instead.
`EdgeView::incident_occurrences()` retains local slot multiplicity, while
`incident_simplices()` returns the maximal simplex support of that class.

In 2D, an edge is also a cell facet. The first public edge-to-facet bridge is
therefore 2D-specific:

```rust
use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};

fn main() -> DelaunayResult<()> {
    let vertices = [
        vertex![0.0, 0.0]?, vertex![1.0, 0.0]?,
        vertex![0.0, 1.0]?, vertex![1.0, 1.0]?,
    ];
    let tri = DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?;
    let mut diagonals = 0;
    for edge in tri.edges() {
        let facets = tri.try_incident_facets_to_edge_2d(edge)?;
        let interior = tri.try_interior_facet_for_edge_2d(edge)?;
        assert_eq!(interior.is_some(), facets.count() == 2);
        diagonals += usize::from(interior.is_some());
    }
    assert_eq!(diagonals, 1);
    Ok(())
}
```

`try_incident_facets_to_edge_2d` parses the detached edge key against the
current TDS and returns the current simplex-local facet handles for that edge:
one handle for a boundary edge and two for an interior edge in a valid 2D PL
manifold. `try_interior_facet_for_edge_2d` returns one of those handles only
when the edge has exactly two incident 2D facets, making it suitable for
consumer code that needs a `FacetHandle` for a 2D k=2 local move. On
deliberately invalid low-level topology, non-manifold edge multiplicity is
visible through `try_incident_facets_to_edge_2d`; the narrower
`try_interior_facet_for_edge_2d` still returns `Ok(None)` because the edge is not
a two-sided 2D move support.

These queries are read-only and do not expose a mutable cache. Implementations
may use neighbor walks, maintained TDS incidence, or lifetime-bound derived
indexes internally, but the public contract is stable: detached `*Key` and
`*Handle` inputs are revalidated against the current live owner. Stale keys and
corrupted incidence metadata return typed parse errors rather than being
silently conflated with empty topology. Higher-dimensional incidence should
generalize through simplex-key and ridge/facet/cell vocabulary instead of
treating edge-to-facet as universal.

Runtime generation or identity checks remain appropriate for detached handles,
owned snapshots, serialization boundaries, persistent performance caches, and
tests that intentionally construct inconsistent topology. They should not be
used as a substitute for lifetimes when a value is truly a view over live
canonical storage.

Algorithms follow the same phase split. Read-only traversal, classification,
and validation should work through borrowed views or lifetime-bound indexes
where practical. Canonical Levels 1–2 storage edits belong to checked methods
on `Tds`; higher-level mutating APIs take `&mut Triangulation` and delegate the
storage transition instead of acquiring raw mutable TDS fields. TDS-owned
transactions hold the mutable borrow for the mutation or rollback window.
Handles and keys may appear inside that guard as short-lived, validated commit
identifiers; they are not proof that topology still exists by themselves. Keep
views in lexical scopes that end before mutation so Rust enforces both
existence and mutable versus immutable access.

### Design Rationale

The separation serves several purposes:

1. **Clear contracts**: Builder API guarantees Delaunay property; Pachner Move API does not
2. **Safety**: Focused preludes expose the staged Pachner workflow; expert callers
   can import public raw flip primitives directly from `delaunay::flips`.
   Internal context-building and application helpers remain crate-private.
3. **Flexibility**: Pachner Move API enables research and custom algorithms without restricting the design
4. **Documentation**: Clear distinction between "construction" and "manipulation" workflows

## Examples

See the [runnable workflow coverage index](../examples/README.md) for the full
examples/notebooks split. The examples most directly related to this design are:

- `examples/topology_editing.rs` - 2D+3D example showing both APIs
- `examples/triangulation_and_hull.rs` - 3D–5D Builder API, traversal, quality, location, and convex hull queries
- `examples/delaunayize_repair.rs` - Delaunayize workflow (2D/3D/4D, flip-then-repair, custom config)

## Delaunay Refinement Workflow

`DelaunayRefinementBuilder` is the canonical `Triangulation` →
`DelaunayTriangulation` boundary. Strict mode certifies Level 5 without repair;
flip-repair mode exposes repair-only options through the same staged builder:

```rust
use delaunay::prelude::construction::{
    DelaunayTriangulationBuilder,
    DelaunayTriangulationConstructionError, vertex,
};
use delaunay::prelude::delaunayize::{DelaunayRefinementBuilder, DelaunayizeError};
use delaunay::prelude::geometry::CoordinateConversionError;
use delaunay::RefinementError;

#[derive(Debug, thiserror::Error)]
enum ExampleError {
    #[error(transparent)]
    Construction(#[from] DelaunayTriangulationConstructionError),
    #[error(transparent)]
    Validation(#[from] delaunay::DelaunayTriangulationValidationError),
    #[error(transparent)]
    Delaunayize(#[from] DelaunayizeError),
    #[error(transparent)]
    Coordinate(#[from] CoordinateConversionError),
}

fn main() -> Result<(), ExampleError> {
    let vertices = vec![
        vertex![0.0, 0.0]?,
        vertex![4.0, 0.0]?,
        vertex![4.0, 2.0]?,
        vertex![1.0, 2.0]?,
    ];
    let simplices = vec![vec![0, 1, 2], vec![0, 2, 3]];
    let tri =
        DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, &simplices)
            .map_err(DelaunayTriangulationConstructionError::from)?
            .build_triangulation()?;

    let result = DelaunayRefinementBuilder::new(tri)
        .repair_by_flips()
        .build()
        .map_err(RefinementError::into_reason)?;
    result.triangulation.validate()?;
    Ok(())
}
```

### Steps

1. **Levels 1–4 proof consumption** — accept the proof-bearing
   `Triangulation` without revalidating its encoded invariants.
2. **Delaunay flip repair** — transactional k=2/k=3 bistellar flips preserve
   Levels 1–4 while restoring the empty-circumsphere property.
3. **Optional fallback rebuild** — rebuild from the vertex set when flip repair
   fails
   (`.fallback_rebuild(true)`).
4. **Level 5 certification** — publish `DelaunayTriangulation` only after the
   refinement predicate succeeds.

If any repairing step fails, the `DelaunayizeRefinementError` contains the
original Levels 1–4 `Triangulation` after rollback plus the typed
`DelaunayizeError`. This makes changing a budget or enabling fallback and
retrying an explicit composition instead of requiring a defensive clone.

### Repair options

After `.repair_by_flips()`, the builder accepts:

- `.fallback_rebuild(true)`: rebuild from vertices on failure, restoring
  simplex data for rebuilt simplices whose sorted vertex UUID set still matches
  exactly one original simplex.
- `.max_flips(n)`: cap the flips in each repair attempt. Omitting it, or calling
  `.default_flip_budget()`, uses the dimension-dependent default.

### Data Preservation

The fallback rebuild path preserves simplex payloads
when a rebuilt simplex has the same vertex UUID set as exactly one original simplex;
changed or ambiguous simplices receive no payload.

### Related Topology Repair

Boundary-ridge multiplicity, ridge-link manifoldness, and vertex-link
manifoldness repairs are available through `delaunay::repair_pl_manifold_tds`.
That topology repair workflow is separate from the Delaunay builder's
flip-based geometric repair.

## Further Reading

- **Bistellar flip theory**: See
  [Bistellar (Pachner) Moves and Delaunay Repair](../REFERENCES.md#bistellar-pachner-moves-and-delaunay-repair)
- **Validation framework**: See `docs/construction_and_validation.md` for detailed validation guide
- **Invariant rationale**: See [`invariants.md`](invariants.md) for theory and implementation pointers
- **Topology analysis**: See `docs/topology.md` for topological concepts
- **API implementation**: See `delaunay::pachner` and `delaunay::flips` module documentation
