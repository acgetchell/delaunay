# Construction and Validation Guide

<!-- markdownlint-configure-file { "MD033": { "allowed_elements": ["img"] } } -->

This document is the developer-facing construction and validation contract for
the `delaunay` library. It defines the proof-bearing construction vocabulary,
explains how representations are promoted through the validation hierarchy,
and gives practical guidance on when and how to use each validation level.

## Construction vocabulary

The type name states what role a representation plays. These terms are not
interchangeable:

| Term | Visibility | Contract |
|---|---|---|
| **Builder** | Usually public | Configurable construction workflow returning an owner or typed error; it may cross several proof boundaries. |
| **Draft** | Usually crate-private | Unpublished state at one proof boundary, containing the lower representation needed for promotion. |
| **Workspace** | Private | Mutable bootstrap, repair, retry, cache, or scheduling state; its existence proves no invariant. |
| **Owner** | Public | Domain value whose type carries cumulative invariants: `Tds` 1–2, `Triangulation` 1–4, Delaunay 1–5. |

A builder is not called a draft merely because it has not finished, and a
workspace is not called a draft merely because it is private. The ambiguous
name *candidate* is avoided for construction state: a single-boundary proof
value is a draft, while mutable algorithm state is a workspace.

The current names apply that vocabulary directly:

- `TdsBuilder`, `TriangulationBuilder`, `DelaunayRefinementBuilder`,
  `DelaunayTriangulationBuilder`, and `DelaunayIncrementalBuilder` are public
  workflows with caller-selected options.
- `TdsDraft`, `TriangulationDraft`, and the crate-private
  `DelaunayTriangulationDraft` are unpublished representations associated with
  one proof boundary.
- `DelaunayBootstrapWorkspace` and `DelaunayBatchWorkspace` are private
  mutable algorithm state. They must produce the appropriate draft or verified
  lower owner before publication.

## Incremental proof pipeline

Construction proceeds from weaker representations to stronger proof-bearing
owners. Each promotion preserves the proofs already established and checks only
the missing layer unless the caller explicitly requests a cumulative audit:

```text
raw vertices + explicit simplex specifications
    -> TdsBuilder / TdsDraft
    -> Tds                                  [Levels 1–2]
    -> TriangulationBuilder / TriangulationDraft
    -> Triangulation                        [Levels 1–4]
    -> DelaunayRefinementBuilder / DelaunayTriangulationDraft
    -> DelaunayTriangulation                [Levels 1–5]
```

Point-driven construction adds orchestration without reversing this dependency:

```text
DelaunayTriangulationBuilder -> DelaunayBatchWorkspace
DelaunayIncrementalBuilder   -> DelaunayBootstrapWorkspace(TdsDraft)

both -> Tds -> Triangulation -> DelaunayTriangulationDraft
     -> DelaunayTriangulation
```

The incremental builder spans more than one proof boundary, which is exactly
why it is a builder rather than a Delaunay draft. Before a first maximal simplex
exists, its bootstrap workspace owns a `TdsDraft`. Once connectivity is
publishable, it establishes Levels 1–2, then Levels 3–4, then Level 5. Later
insertions use the verified owner's transactional mutation path.

`DelaunayIncrementalBuilder::finish()` returns a `RefinementError` on failure,
retaining the unchanged builder and its `DelaunayIncrementalBuilderError` reason.
For an incomplete bootstrap, recover it with `into_owner()`, insert the remaining
vertices, and retry `finish()`. Use `reason()` to inspect the rejection or
`into_parts()` to retain both values. Callers that intentionally abandon the
builder can use `.map_err(RefinementError::into_reason)` to propagate only the
diagnostic.

Construction and insertion are separate responsibilities even though both may
process vertices one at a time:

| Module | Responsibility |
|---|---|
| `delaunay/incremental_builder.rs` | Public construction lifecycle from an empty bootstrap workspace to a finished Levels 1–5 owner. |
| `triangulation/insertion.rs` | Transactional insertion into a Levels 1–4 `Triangulation`. |
| `delaunay/insertion.rs` | Post-construction insertion into a Levels 1–5 owner, including Delaunay repair and rollback. |
| `core/algorithms/insertion.rs` | Shared cavity and neighbor helpers plus insertion failures; it owns no builder or owner. |

The core insertion module is therefore an implementation dependency of both
builder-driven and post-construction insertion, not an alternative incremental
builder.

Every terminal has the same correctness rule: success returns a valid owner for
that layer; failure returns a typed error and does not expose an invalid owner.
Consuming owner-to-owner promotions return the original lower owner on failure
when retry is meaningful. Strict promotion checks only the missing proof and
avoids rollback storage; an explicitly selected mutating mode uses a workspace
and rollback. Level 5 fast-path evidence is accepted only when validation binds
it to the exact owner identity, generation, and topology being promoted.

Some Level 3 facts are not recoverable by recomputing local incidence. In D ≥ 4,
the current vertex-link checks cannot in general prove that a nontrivial link is
a PL sphere or ball; similarly, the presence of boundary and a particular Euler
value do not prove that a complex is a ball. Checked Euclidean Delaunay
construction therefore attaches crate-private provenance for its simplex seed
and link-preserving cavity replacements, and checked periodic construction
attaches provenance for its image-point quotient. This evidence is not a public
builder option. Explicit simplex lists, deserialized TDS storage, and values
demoted with `Triangulation::into_tds` must re-establish the proof or select the
weaker `Pseudomanifold` contract; copying topology metadata cannot forge it.
Point-driven construction is consequently gated by `ExactPredicates<D>`, which
the built-in kernels implement through D=6. In D >= 4, heuristic cavity
reshaping, fan-based vertex-star retriangulation, and arbitrary simplex-removal
repair invalidate provenance and cannot commit under the `PLManifold` contract.

Derived proof-bearing values follow the same rule without joining the five-level
owner hierarchy. `ConvexHull::try_from_triangulation` builds private draft
storage, copies only stable vertex data, certifies facet arity, uniqueness,
nondegeneracy, and global supporting-hyperplane convexity, and only then returns
`ConvexHull`. The published hull contains no TDS keys or handles and needs no
later `validate(source)` call; its facet identifiers are derived from sorted
vertex UUIDs rather than source-local slot keys. By contrast, derived topology used immediately by
another operation remains borrowed: `ConflictRegion<'tri>` binds read-only
conflict and cavity views to one triangulation. Mutations handle local facet
repair internally before publishing the validated triangulation.

## Notebook-generated validation gallery

The deterministic [validation notebook](../notebooks/01_validation.ipynb)
renders the same five-layer hierarchy described below. Refresh the tracked
reviewer diagrams with `just validation-doc-figures`; routine notebook checks
write only under `target/`.
The [reviewer artifact guide](archive/ARTIFACT.md) indexes this notebook
workflow and its paper-claim mapping.

<img src="assets/validation/validation_hierarchy.png"
     alt="Five-level validation hierarchy: Tds owns Levels 1–2, Triangulation adds Levels 3–4, and DelaunayTriangulation adds Level 5"
     width="760">

The figures label the proof-bearing ownership boundary directly: `Tds` owns
Levels 1–2, `Triangulation` adds Levels 3–4, and `DelaunayTriangulation` adds
Level 5. The Level 3–5 panels also make the critical separation explicit:
intrinsic topology can be valid while a realization overlaps, and a valid
realization can still violate the Delaunay empty-circumsphere predicate.

### Level 1 — Element Validity

<img src="assets/validation/validation_level_1_element_validity.png"
     alt="Level 1 element-validity checks within the cumulative Levels 1–2 proof owned by Tds"
     width="720">

### Level 2 — Combinatorial Consistency

<img src="assets/validation/validation_level_2_combinatorial_consistency.png"
     alt="Level 2 combinatorial-consistency checks within the cumulative Levels 1–2 proof owned by Tds"
     width="720">

### Level 3 — Intrinsic PL Topology

<img src="assets/validation/validation_level_3_intrinsic_pl_topology.png"
     alt="Level 3 intrinsic PL-topology checks within the cumulative Levels 1–4 proof owned by Triangulation"
     width="720">

### Level 4 — Valid Realization

<img src="assets/validation/validation_level_4_valid_realization.png"
     alt="Level 4 valid-realization checks within the cumulative Levels 1–4 proof owned by Triangulation"
     width="720">

### Level 5 — Geometric Predicates

<img src="assets/validation/validation_level_5_geometric_predicates.png"
     alt="Level 5 geometric-predicate check within the cumulative Levels 1–5 proof owned by DelaunayTriangulation"
     width="420">

For the theoretical background, rationale, and implementation pointers behind the invariants, see
[`invariants.md`](invariants.md).

For publication-facing exposition, see
[the manuscript source](https://github.com/acgetchell/Papers/blob/main/delaunay-validation/validation.tex) and
[reviewer PDF](https://github.com/acgetchell/Papers/blob/main/delaunay-validation/validation.pdf) in acgetchell/Papers. For
reproducible figures used by the paper, see
[`../notebooks/01_validation.ipynb`](../notebooks/01_validation.ipynb).

Examples that derive `thiserror::Error` assume the example crate includes
`thiserror`; run `cargo add thiserror` alongside `delaunay` when copying those
snippets into an application.

## Overview

The library provides **five levels of validation**, each answering a different
correctness question while building on the previous level:

1. **Element Validity** - Are individual geometric and combinatorial objects internally valid?
2. **Combinatorial Consistency** - Does the TDS satisfy its incidence, adjacency, index, and stored-orientation invariants?
3. **Intrinsic PL Topology** - Does the abstract complex represent the intended PL topology, including orientability when required?
4. **Valid Realization** - Does the complex satisfy model-specific orientation and nondegeneracy constraints with only shared-face intersections?
5. **Geometric Predicates** - Does a valid realization satisfy the selected geometry-specific predicate family?

| Level | Concern | Depends on realization? |
|---|---|---|
| 1 | Local object correctness | No |
| 2 | Combinatorial structure | No |
| 3 | Intrinsic PL topology | No |
| 4 | Valid Realization | Yes |
| 5 | Geometric predicates | Yes |

This separation is why Level 3 does not change when spherical support is added:
PL-manifoldness is intrinsic, while spherical realization belongs in Level 4 and
spherical Delaunay belongs in Level 5.

## Construction and Validation Hierarchy

```text
Level 1: Element Validity
    ↓ (cumulative validation adds)
Level 2: Combinatorial Consistency
    ↓ (cumulative validation adds)
Level 3: Intrinsic PL Topology
    ↓ (cumulative validation adds)
Level 4: Valid Realization
    ↓ (cumulative validation adds)
Level 5: Geometric Predicates
```

Euclidean and toroidal `is_valid_*` checks target individual layers.
The spherical owner also checks prerequisites. Its `is_valid_realization()`
runs topology validation (Levels 1–3) before Level 4, and
`is_valid_delaunay()` runs that full realization check before Level 5.
Cumulative `validate()` and `validation_report()` APIs include every lower
layer owned by the receiver.

## Validation API Pattern

Each validation layer exposes the same public API shape when the layer can
support it without hiding useful failures:

- **Fast-fail check**: `is_valid()` is used when the owner already identifies
  the invariant scope (`Vertex`, `Simplex`, and `Tds`); `is_valid_*` is used
  for higher-level owners with multiple validation layers.
- **Repair/retry diagnostic**: `*_diagnostic` returns the first actionable
  layer-local diagnostic with keys, UUIDs, or other repair context where the
  layer can provide it.
- **Aggregate reports** collect the layer-local diagnostics reached by each
  check. Topology can report connectedness and one further failure.
  Realization setup can block later checks. Revalidate after each repair.
- **Cumulative validation**: `validate()` and `validation_report()` roll lower
  layers up through the owning abstraction.

Report names identify the layer being checked: `structure_report`,
`topology_report`, `realization_report`, and `delaunay_report`.

Higher-level reports roll up lower-level diagnostics as structured enum values,
not strings. This keeps `DelaunayTriangulation::validation_report()` useful both
for diagnosing failures and as input to future repair workflows.

---

## Level 4 adapter workflows

Mutable geometry adapters can retain `Triangulation` after edits that preserve
realization but invalidate the Delaunay predicate. The public workflows are:

| Workflow | `Triangulation` contract | `DelaunayTriangulation` contract |
|---|---|---|
| `to_visualization_data()` | Export the current geometry and UUID connectivity. | Delegate to the Level 4 export. |
| Serde persistence | Preserve exact storage; restore through Levels 1–4. | Restore through Levels 1–5 with the Delaunay checkpoint format. |
| `insert_vertex()` | Euclidean simplex subdivision or hull extension. | Preserve Levels 1–5, with Delaunay repair as needed. |
| `delete_vertex()` | Euclidean cavity fan retriangulation; no Level 5 check or repair. | Preserve Levels 1–5 after deletion and repair. |
| Pachner proposals | Transactional moves in Euclidean or supported toroidal charts. | Requires explicit demotion to `Triangulation`. |

General Level 4 insertion and deletion validate the complete candidate through
Level 4 before committing, regardless of `ValidationPolicy`. Failed edits
restore the owner, generational keys, payloads, and construction evidence.
`TriangulationEditError` retains the typed insertion, cavity-operation, or
invariant diagnostic. Insertion preserves the supplied vertex UUID, payload,
and coordinate bits. New simplices have no payload; surviving entities retain
theirs. A missing deletion key returns zero. Empty owners require a builder to
bootstrap, and unsupported degenerate insertion locations return an error.

General cavity editing currently accepts Euclidean geometry. Toroidal callers
use `PachnerMove::K1Insert { simplex_key, vertex }` to choose a simplex in its
lifted chart and `PachnerMove::K1Remove { vertex_key }` for the inverse stellar
deletion. Use `simplex_barycenter` for a candidate. The rounded mean can land on
a facet even when the exact mean is interior. Check strict containment with
[`propose_pachner`](USING_TRIANGULATIONS.md#pachner-move-api-simplex-barycenter-insert-point) and consume a successful proposal with
`attempt_on`. Other
Pachner moves can reshape the vertex star before an inverse stellar deletion.
Each proposal execution is failure-atomic; a sequence of separately committed
proposals is not one transaction. Use a detached trial owner and publish it only
after the complete sequence succeeds when the adapter needs sequence-wide
atomicity. Arbitrary periodic cavity deletion is not currently supported by the
general Euclidean fan routine.

Serialize `&triangulation` directly, without cloning payloads or assembling a
TDS snapshot. The versioned envelope embeds CBOR storage to preserve coordinate
bits independently of the outer JSON/CBOR codec. It includes vertex/simplex
UUIDs, simplex vertex order, neighbor slots, periodic lift offsets, topology
guarantee, global topology, validation policy, and payloads. Runtime slotmap keys
and incidence are rebuilt from UUIDs. Kernel configuration is chosen on load:
deserialize `TriangulationSnapshot<U, V, D>` and call
`try_into_triangulation(kernel)` for a typed, recoverable certification failure,
or deserialize `Triangulation<K, U, V, D>` to use `K::default()`.

Restoration performs no orientation normalization, connectivity repair, or
Level 5 work. Stored construction provenance is not accepted as proof: a
nontrivial high-dimensional PL-manifold snapshot can fail strict restoration
when its link proof cannot be re-established. General high-dimensional fan
deletion has the same proof limitation. Serialization also rejects present
payloads containing CBOR null/unit values, whose nested `Option` states cannot
all be distinguished by that codec; use explicitly tagged payload enums.
Both checkpoint writers allow at most 248 nested payload containers, including maps, arrays and CBOR tags.
Absent entity payloads are supported. `DelaunayRefinementBuilder` remains the
consuming, explicit boundary for subsequent Level 5 certification or repair.

## Automatic validation during incremental insertion (`ValidationPolicy`)

The library always provides **explicit** validation APIs (Levels 1–5) that you can call when you need them.

Separately, incremental construction (`new()` / `insert*()`) can run an **automatic**
global Levels 1–4 audit after an insertion attempt, controlled by a `ValidationPolicy`
on the triangulation.

This is a performance vs certainty knob: Level 3 (`Triangulation::is_valid_topology()`) and full
pairwise Level 4 (`Triangulation::is_valid_realization()`) are relatively expensive. The default depends
on the topology guarantee chosen for the incremental construction path:

- `TopologyGuarantee::PLManifold` starts with `ValidationPolicy::ExplicitOnly`, so normal insertions
  preserve changed-scope invariants and callers request global Levels 1–4 checks explicitly.
- `TopologyGuarantee::Pseudomanifold` starts with `ValidationPolicy::OnSuspicion`, so automatic
  global Levels 1–4 audits run only when an insertion reports a suspicious
  local condition.

### What is validated automatically?

When the policy triggers automatic validation, it runs **Level 3**
(`Triangulation::is_valid_topology()`), using the triangulation’s current `TopologyGuarantee`
(default: `PLManifold`):

- Codimension-1 manifoldness (facet degree: 1 or 2 incident simplices per facet)
- Codimension-2 boundary manifoldness (the boundary is closed; "no boundary of boundary")
- Ridge-link fail-fast followed by comprehensive vertex-link validation (when
  `TopologyGuarantee::PLManifold`); ridge links alone do not certify this level
- Intrinsic orientability for 2D/3D PL-manifold guarantees, including ordinary
  and periodic quotient parity constraints
- Connectedness (single component)
- No isolated vertices
- Euler characteristic

Note: neighbor-pointer consistency is a **Level 2 Combinatorial Consistency** invariant checked by
`Tds::is_valid()` / `Tds::validate()`, and is intentionally not part of Level 3.

The same automatic validation pass then runs the complete **Level 4 realization** audit. Every
mutating operation preserves the proof-layer postconditions applicable to its topology guarantee:
changed-scope pseudomanifold and realization checks run on every commit, while ridge-link checks
are additionally required for `TopologyGuarantee::PLManifold`. A policy-triggered audit rescans
the whole realized complex and includes vertex-link certification for the PL-manifold guarantee.
It does **not** run Level 5
Delaunay empty-circumsphere validation. If you need complete Level 4 realization validation or a Level 5
geometric-predicate check, call `dt.as_triangulation().validate_realization()`, `dt.is_valid_delaunay()`,
`dt.delaunay_report()`, or `dt.validate()` explicitly.

### Defaults and explicit overrides

Without an explicit builder override, the initial policy is derived from the active
`TopologyGuarantee`: `PLManifold` uses `ValidationPolicy::ExplicitOnly`, and
`Pseudomanifold` uses `ValidationPolicy::OnSuspicion`. Use
`DelaunayTriangulationBuilder::validation_policy(...)` to select cadence independently.

With `ValidationPolicy::OnSuspicion`, global Levels 1–4 audits run only when
insertion deviates from the happy-path and trips internal **suspicion flags**, e.g.:

- A perturbation retry was required (geometric degeneracy).
- The insertion fell back to a conservative “star-split” of the containing simplex.
- Non-manifold facet issues were detected and repaired (simplices removed).
- Neighbor pointers had to be repaired **and at least one pointer actually changed** (running the repair routine is not, by itself, considered suspicious).

### Available policies

- `ValidationPolicy::Never`: never run automatic global Levels 1–4 audits; compatible only with
  `TopologyGuarantee::Pseudomanifold`.
- `ValidationPolicy::ExplicitOnly` *(default for `PLManifold`)*: do not run policy-triggered
  global Levels 1–4 audits during insertion; caller-owned explicit validation APIs remain available,
  and every mutation still enforces changed-scope postconditions required by the active domain proof.
- `ValidationPolicy::OnSuspicion` *(default for `Pseudomanifold`)*: run global Levels 1–4 audits
  only when insertion is suspicious.
- `ValidationPolicy::Always`: run global Levels 1–4 audits after every insertion attempt
  (slowest, best for tests).
- `ValidationPolicy::DebugOnly`: always run global Levels 1–4 audits in debug builds; in release
  behaves like `OnSuspicion`.

### Example: configuring validation policy

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee, vertex,
};
use delaunay::prelude::validation::ValidationPolicy;

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];

    let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    // Default PL-manifold mode: caller-owned full validation checkpoints.
    assert_eq!(dt.validation_policy(), ValidationPolicy::ExplicitOnly);

    // For test/debug: validate topology after every insertion.
    dt.try_set_validation_policy(ValidationPolicy::Always)?;

    // For caller-owned full validation checkpoints with the default PL-manifold guarantee.
    dt.try_set_validation_policy(ValidationPolicy::ExplicitOnly)?;

    // `Never` is reserved for the relaxed pseudomanifold guarantee.
    dt.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)?;
    dt.try_set_validation_policy(ValidationPolicy::Never)?;
    Ok(())
}
```

---

## Choosing Level 3 Intrinsic PL Topology guarantee (`TopologyGuarantee`)

Level 3 Intrinsic PL Topology validation can be configured to enforce either:

- **PL-manifold** invariants (default, including ridge- and vertex-link checks), or
- **Pseudomanifold / manifold-with-boundary** invariants (relaxed mode).

This is separate from [`ValidationPolicy`](#automatic-validation-during-incremental-insertion-validationpolicy),
which controls *when* Level 3 is run automatically during incremental insertion.
The builder derives a default policy from `TopologyGuarantee`, but exposes
`.validation_policy(...)` so callers can select the cadence independently.

### Default: `PLManifold`

`PLManifold` certifies ridge links, vertex links, and the other Level 3 invariants
before construction publishes the domain value. `Triangulation::validate()`
repeats the cumulative Levels 1–3 audit; `validate_realization()` adds Level 4.

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee, vertex,
};

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];

    let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
    assert_eq!(dt.topology_guarantee(), TopologyGuarantee::PLManifold);

    // Optional: relax topology checks for speed (weaker guarantees).
    dt.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)?;

    // Now Level 3 skips vertex-link validation entirely.
    assert!(dt.as_triangulation().is_valid_topology().is_ok());
    Ok(())
}
```

### Always-on audits: `ValidationPolicy::Always`

Select `.validation_policy(ValidationPolicy::Always)` when tests or diagnostic
workloads should repeat complete Levels 1–4 validation after every insertion.
The resulting domain guarantee remains `TopologyGuarantee::PLManifold`.

---

## Strict construction and realized-state reconstruction

Fresh construction and restoration of evolved state have different validation
boundaries:

- `TriangulationBuilder` is the sole Levels 3–4 publication path. It restores
  the supplied `TopologyGuarantee`, `GlobalTopology`, and optional validation
  policy. The consumed `Tds` already proves Levels 1–2, so publication checks
  only Level 3 intrinsic topology and Level 4 realization.
- The default `build()` terminal selects strict certification-only publication. It preserves owner
  identity, generation, simplex ordering, and stored orientation; neither
  checks nor repairs Level 5 and avoids a rollback snapshot.
- Explicit `.canonicalizing()` mode may normalize geometric orientation before
  the same final Levels 3–4 proof. That successful transformation may change
  simplex ordering and generation. A journal records structural changes so
  rollback preserves the original payloads without cloning them.
  Both modes return `TriangulationBuildFailure` with
  the exact input TDS if publication fails. Orientation normalization preserves
  `TriangulationRealizationValidationError` through
  `InsertionError::OrientationValidationFailed`, including predicate and
  periodic-lift causes with simplex/vertex identities. Unsupported predicate
  dimensions and numerical range failures are not perturbation-retryable;
  negative or degenerate local orientations retain their geometric retry policy.
- `DelaunayRefinementBuilder` is the sole Level 5 publication path from an
  existing `Triangulation`. Its default `.build()` terminal checks Level 5
  without mutation or a rollback snapshot. Its `.repair_by_flips()` type state
  enables bounded repair, `.max_flips(...)`, and
  `.fallback_rebuild(...)`; it publishes a Levels 1–5 owner only after final
  certification. The input type supplies the lower four proofs; successful
  transactional flips preserve them rather than causing the boundary to
  revalidate them. The flip stage follows the
  regular-triangulation framework cited under
  [Bistellar (Pachner) Moves and Delaunay Repair](../REFERENCES.md#bistellar-pachner-moves-and-delaunay-repair),
  while typed budget exhaustion and rollback define the narrower executable
  contract.
- Batch point-set construction and transactional refinement may reuse a
  successful Level 5 predicate pass through a private certificate created by
  the validation boundary and bound to the exact topology owner, generation,
  and global topology. Report-domain metadata alone cannot bypass the ordinary
  Level 5 publication check; stale or missing evidence triggers that check
  again.
- Restoring a Delaunay value from TDS storage uses those same boundaries in
  order: strict `TriangulationBuilder`, then strict
  `DelaunayRefinementBuilder`. There is no public shortcut with a stage-union
  error. The owner type returned by the failed builder identifies the stage.

All consuming promotions are recoverable. `RefinementError<T, E>` couples the
still-valid lower-layer owner `T` to the typed rejection reason `E`; callers can
borrow either part or consume the carrier with `into_parts()`. Repair mode keeps
one touched-record rollback journal open through flips and final Level 5
certification, and returns the restored Levels 1–4 owner on every failure.

Use the realized-state boundary for checkpoints created after valid local moves
when Delaunay optimality is not an invariant of the evolved model. Use
`delaunay_violation_report` for Level 5 diagnostics without promotion, or one
of the explicit conversion boundaries when a Delaunay owner is required.
Malformed storage, invalid intrinsic topology, and invalid realization remain
structured reconstruction errors.

### Topology-specific proof contracts

The published owner carries the proof for its geometry. A reusable internal
Level 5 certificate also binds the checked owner identity, generation, and
global topology. The refinement terminal checks those bindings and the
predicate family before reuse.

- **Euclidean.** Reconstruction crosses `TriangulationBuilder` to establish
  the requested intrinsic topology and nondegenerate affine realization.
  Strict `DelaunayRefinementBuilder` then checks empty circumspheres before
  returning `DelaunayTriangulation`.
- **Toroidal image quotient.** The image cover supplies candidates. The
  quotient pairs lifted facets by translation-normalized signatures and proves
  its own topology and lifted realization through `TriangulationBuilder`.
  When a lattice shift would round a coordinate, Level 4 uses the exact sum
  of the stored coordinate and the integer multiple of the period. Translating
  a whole simplex by one lattice vector preserves its orientation.
  The refinement terminal checks each lifted simplex against the nearest
  periodic images of the vertices using an exact empty-circumsphere test
  before returning `DelaunayTriangulation`.
- **Spherical prototype (`S^2` and `S^3`).** `SphericalDelaunayBuilder`
  establishes point and simplex validity, closed intrinsic manifold topology,
  and nondegenerate center-separated simplices from the ambient convex hull.
  Each simplex must support the unit directions with the center on the
  interior side, certifying the [empty-cap predicate](../REFERENCES.md#spherical-delaunay-facets).
  The support test uses homogeneous rows `[x, ‖x‖]` for each stored vector
  `x`. If interval bounds cannot determine the sign, the test compares
  the resulting square roots exactly. If a direction violates a candidate
  facet, the builder rebuilds the hull from the directions and validates it
  again before returning `SphericalDelaunayTriangulation`.

For affine and periodic workflows that need only Levels 1–4, use
`Triangulation`; topology surgery also has unpublished draft storage. The
toroidal terminal returns the Levels 1–4 owner before refinement, so it needs
no structural-only Delaunay wrapper. Any future spherical construction path
must establish full intrinsic sphere topology, a nonoverlapping geodesic
realization, and the spherical empty-cap predicate before publication. A path
that does not construct the boundary of a hull enclosing the center must
establish its realization proof independently.

### Abstract triangle gluings

Use `delaunay::prelude::topology::triangle_gluing` for intrinsic 2D surfaces
with explicitly paired sides. The caller supplies vertex, edge, and triangle
IDs and a directed cycle of side uses for each triangle. To wrap two sides,
assign them the same edge ID and assign the identified corners the same
vertex IDs. Use different edge IDs for distinct edges with the same endpoints.
This supports the square torus with two triangles, three edges, and one
vertex. Both ends of each loop edge remain distinct in the vertex link.

Each edge has one or two incident side uses. At each vertex, adjacency
between the incident edge ends must form a single path or cycle. Component
summaries report boundary circles, orientability, and Euler characteristic
using edge occurrence counts. A twisted identification can produce a valid
Möbius band. Use `validate_orientability()` to require the intrinsic
orientation condition and obtain a typed error for a nonorientable component.

Apply a local replacement by supplying its exact removed and inserted cell
records. The owner validates the full candidate before publishing it and
returns the inverse replacement. Existing IDs survive the edit and the
versioned serialization round trip. This contract is intrinsic, so a
realization or a CDT foliation and probability law belongs to the caller.
See the [topology references](../REFERENCES.md#topological-manifolds-realizations-and-pl-topology-levels-3-4-validation)
for the link criterion and the marked cylinder strip fixture.

---

## Error Types by Layer

The library separates **construction-time** failures from **validation-time** invariant violations, and also separates errors by layer.

### Construction errors (building a triangulation)

- `TdsConstructionError` (Level 2 construction): internal TDS insertion/mapping failures
  (e.g. duplicate UUIDs).
- `TriangulationConstructionError` (Level 3 construction): wraps `TdsConstructionError` and adds
  triangulation-layer failures (e.g. `GeometricDegeneracy`, `DuplicateCoordinates`,
  `InsufficientVertices`).
- `DelaunayTriangulationConstructionError` (Level 5 construction): wraps
  `TriangulationConstructionError` and currently certifies the Delaunay predicate family.

### Validation errors (checking invariants)

- `TdsError` (Levels 1–2): element + structural invariants.
- `TriangulationValidationError` (Level 3 topology validation): reports
  codimension-1 manifoldness + codimension-2 boundary manifoldness (closed boundary) +
  (optional) link-based PL-manifold checks + 2D/3D intrinsic orientability +
  connectedness + isolated-vertex + Euler characteristic checks. The type also
  carries `OrientationPromotionNonConvergence` when a triangulation-layer repair
  cannot restore positive simplex orientation; that variant is a repair diagnostic,
  not an intrinsic-topology invariant.
- `InvariantError` (cumulative layer wrapper): preserves `TdsError`,
  `TriangulationValidationError`, `TriangulationRealizationValidationError`, or
  `DelaunayTriangulationValidationError` according to the failing level.
- `TriangulationRealizationValidationError` (Level 4): preserves lower-layer
  `TdsError` and `TriangulationValidationError` values and adds
  Euclidean/toroidal affine-chart orientation, nondegeneracy, and overlap checks.
- `SphericalDelaunayValidationError` (spherical prototype Levels 3-5): reports
  intrinsic PL-topology failures, spherical realization failures, and spherical
  Delaunay predicate failures for the bounded `S^2`/`S^3` backend.
- `DelaunayTriangulationValidationError` (Level 5): preserves lower-layer
  `TdsError`, `TriangulationValidationError`, and
  `TriangulationRealizationValidationError` values and adds the implemented
  geometric predicate checks, currently Delaunay.

### Reporting (full diagnostics)

`Tds::structure_report()` and `Tds::validation_report()` return
`Result<(), TdsValidationReport>` for Level 2 and cumulative Levels 1–2,
respectively. Each `TdsInvariantViolation` contains a `TdsInvariantKind` and a
typed `TdsError`. The structural forwarding methods on `Triangulation` and
`DelaunayTriangulation` return these same local report/diagnostic types.
Import them from `delaunay::prelude::tds`.

`DelaunayTriangulation::validation_report()` returns `Result<(), TriangulationValidationReport>`.
On failure, the `Err(TriangulationValidationReport)` contains a `Vec<InvariantViolation>`; each
`InvariantViolation` stores an `InvariantKind` plus an `InvariantError` **enum** that wraps the
structured error from the failing layer (`TdsError`, `TriangulationValidationError`,
`TriangulationRealizationValidationError`, or `DelaunayTriangulationValidationError`).
These whole-stack types belong to `delaunay::validation` and
`delaunay::prelude::validation`. Converting a `TdsValidationReport` with `.into()`
preserves the order, category, and typed cause of every local violation.

---

## Level 1: Element Validity

### Purpose

Validates basic data integrity of individual vertices and simplices.

### Methods

- `Simplex::is_valid()` - Fast-fail simplex structure check
- `Simplex::simplex_diagnostic()` - First simplex repair/retry diagnostic
- `Simplex::simplex_report()` - Aggregate simplex validation report
- `Vertex::is_valid()` - Fast-fail vertex coordinate and UUID check
- `Vertex::vertex_diagnostic()` - First vertex repair/retry diagnostic
- `Vertex::vertex_report()` - Aggregate vertex validation report
- `Tds::validate()` / `Tds::validation_report()` - Cumulative Levels 1–2 APIs that can resolve
  simplex vertex keys for local coordinate-uniqueness checks

### What It Checks

- **Vertices**: Finite coordinates, non-nil version-4 UUIDs, dimension consistency
- **Simplices**: Exactly D+1 local vertices and a non-nil version-4 UUID.
  Ordinary simplices require distinct vertex keys; periodic simplices require
  distinct lifted `(vertex key, lattice offset)` identities, so a canonical key
  may occur at multiple offsets.
- **Resolved simplex coordinates**: Different canonical vertex keys in one
  simplex resolve to different stored points. Repeated occurrences of the same
  key are distinguished by their periodic offsets, not by this coordinate check.

### Complexity

- Standalone element checks have constant cost only when dimension D is fixed.
  They inspect coordinate arrays, local vertex identities, UUIDs, and slots.
- The cumulative TDS coordinate roll-up compares O(D²) vertex pairs per simplex;
  each coordinate comparison inspects up to D components, giving O(N×D³) work
  for this component over N maximal simplices.
- Standalone and pairwise-check workspace is bounded for fixed D; this does not
  include the maps used by cumulative Level 2 validation.

### When to Use

- Building blocks for higher-level validation
- Rarely called directly by users
- Automatically included by cumulative Levels 1–2 validation

### Example

```rust
use delaunay::prelude::construction::{DelaunayResult, vertex};

fn main() -> DelaunayResult<()> {
    let v = vertex![0.0, 0.0, 0.0]?;
    assert!(v.is_valid().is_ok());
    Ok(())
}
```

---

## Level 2: Combinatorial Consistency

### Purpose

Validates the combinatorial structure of the simplicial complex as represented
by the Triangulation Data Structure.

`Tds` is the proof-bearing owner for Levels 1–2, not a raw transport DTO.
Deserialization and raw assembly validate before publishing it. Canonical
storage is private to the TDS module, and checked TDS methods own element,
mapping, incidence, neighbor, orientation, and construction-state mutations.
Higher owners may query the TDS or request those checked transitions, but they
cannot obtain mutable storage or edit its fields directly. An incomplete
`Tds` can still be valid at Levels 1–2; construction completion additionally
requires a full-dimensional simplex and an atomic cumulative audit.

In particular, removing every simplex may leave a valid `Tds` containing only
vertices. Its serialized snapshot can be loaded again, preserving vertex UUIDs,
coordinates, and payloads. Loading this snapshot establishes Levels 1–2 while
keeping construction incomplete: nonempty `TdsBuilder` construction still
requires explicit simplices, and `TriangulationBuilder` rejects the restored
vertex-only state. The completely empty complex remains a completed state.

The serde boundaries mirror those proof owners. Serializing `Tds` produces a
Levels 1–2 snapshot. Serializing `DelaunayTriangulation` produces a versioned
schema-v2 owner checkpoint containing that TDS, its proof context, and a
scientific integrity manifest. Loading the owner checkpoint verifies the
manifest, reparses topology metadata, and re-proves Levels 3–5; a legacy
TDS-only payload is rejected instead of silently acquiring default higher-layer
context. Ordinary schema-v2 loading rejects schema-v1 owners explicitly because
they have no integrity manifest. The dedicated
`DelaunayCheckpointV1<U, V, D>` compatibility loader is the executable migration
bridge: deserialize the legacy owner, call `try_into_delaunay` (or
`try_into_delaunay_with_kernel`), then serialize the returned validated owner to
emit schema v2. Legacy outer codecs may already have rounded coordinates or
collapsed payload states, and schema v1 cannot retrospectively supply integrity
evidence.

### Owner checkpoint manifests

`DelaunayTriangulation::checkpoint_manifest` recomputes the evidence embedded
by serialization. It is not an authoritative mutable cache. The manifest stores
the compile-time dimension, the complete Level-3 f-vector, its alternating-sum
Euler characteristic, and a versioned SHA-256 digest. Every field remains
untrusted on load. In particular, no manifest value selects a proof path,
reconstructs topology, or suppresses Levels 1–5 validation.
Downstream tooling can call
`DelaunayTriangulation::verify_checkpoint_manifest` for typed integrity
failures against an existing owner; this evidence check does not replace
`DelaunayTriangulation::validate`.

Digest version 1 hashes a crate-defined canonical byte representation rather
than bytes from the outer serde codec. The representation includes:

- checkpoint schema, digest-representation version, and compile-time dimension;
- topology guarantee, global-topology variant, exact toroidal period bits and
  construction mode when periodic, and validation policy;
- every vertex UUID, exact `f64::to_bits` coordinate, and serialized user
  payload value;
- every simplex UUID and serialized user payload value, its ordered vertex-UUID
  slots, ordered neighbor-UUID slots, and ordered periodic offsets.

Vertex and simplex records are sorted by UUID. The canonical payload serializer
streams scalar, declared-length sequence, tuple, and enum events directly into
the digest. It buffers only map key/value fragments needed for deterministic
sorting and rejects duplicate canonical map keys rather than accepting a
last-key-wins representation. Slotmap keys, hash-map iteration, snapshot record
order, and codec map order therefore do not affect the digest. Local simplex
slots remain ordered because vertex, neighbor, and periodic-offset positions
have aligned semantics. Ephemeral locate hints, spatial indexes, cached reports,
insertion scheduling state, and the derived manifest fields themselves do not
participate.

Schema v2 embeds the validated TDS as a CBOR byte image. JSON and
other outer codecs therefore transport exact coordinate bits without parsing
coordinate decimals and do not require downstream `serde_json/float_roundtrip`
feature unification. The envelope's toroidal periods are likewise stored as
`f64::to_bits` integers. Present user payloads whose Serde value contains a
null/unit state are rejected because the current canonical payload model cannot
distinguish `None`, `Some(())`, and unit injectively; absent payloads remain
supported. Custom sequences must declare their length so the streaming digest
can encode the collection prefix without buffering the entire value.

The f-vector records the face count in every dimension for the current
subdivision; it does not uniquely identify that subdivision. A valid bistellar
move may therefore change both the f-vector and digest. The
Euler characteristic is the alternating-sum PL invariant and is preserved by
such a move. Neither value alone is a checksum or proof of topology, and
different topology can share the same f-vector. Restoration verifies the digest,
recomputes the f-vector through the same periodic-aware Level-3 implementation,
binds those metrics to the restored TDS identity and generation, checks manifest
Euler consistency from that single proof pass, and still validates through
Level 5.

Deserialize `DelaunayCheckpoint<U, V, D>` first when tooling needs typed load
failures. `try_into_delaunay` restores `RobustKernel<f64>`;
`try_into_delaunay_with_kernel` restores the same TDS, topology guarantee,
global topology, and validation policy with a caller-supplied exact kernel.
Within `DelaunayCheckpointLoadError::Checkpoint`, malformed embedded CBOR returns
`DelaunayCheckpointError::TdsCodec` with a typed `DelaunayCheckpointCodecError`
source: I/O kind, syntax byte offset, semantic detail with an optional byte
offset, or recursion-limit failure. An authenticated value rejected by the
requested vertex or simplex payload type returns `PayloadDeserialization`. Its
`DelaunayCheckpointPayloadError` source retains the concrete Ciborium error.
Schema and digest checks run before user payload deserialization.
The direct `Deserialize` implementation for `DelaunayTriangulation` is only the
convenience adapter for `RobustKernel<f64>` and necessarily converts domain
failures into the outer codec's error type. In D >= 4, multi-simplex Euclidean
PL-manifold restoration independently replays point construction and compares
the exact vertex/coordinate and maximal-cell signatures before reattaching
construction provenance. Periodic D >= 4 restoration remains a typed rejection
until trusted periodic construction is available in those dimensions.

### Methods

- `Tds::is_valid()` - Level 2 Combinatorial Consistency checks only (fast-fail).
- `Tds::structure_diagnostic()` - First actionable Level 2 diagnostic.
- `Tds::structure_report()` - All checkable Level 2 combinatorial failures.
- `Tds::validate()` - Levels 1–2 (Element Validity + Combinatorial Consistency).
- `Triangulation::is_valid_structure()` /
  `DelaunayTriangulation::is_valid_structure()` - Owner-level Level 2
  fast-fail validation without exposing storage.
- `Triangulation::validate_structure()` /
  `DelaunayTriangulation::validate_structure()` - Owner-level Levels 1–2
  validation.
- `Triangulation::structure_diagnostic()` /
  `DelaunayTriangulation::structure_diagnostic()` - Owner-level first
  actionable Level 2 diagnostic.
- `Triangulation::structure_report()` /
  `DelaunayTriangulation::structure_report()` - Owner-level aggregate Level 2
  diagnostics.
- `DelaunayTriangulation::validation_report()` - Cumulative diagnostic report across Levels 1–5.

### What It Checks

`Tds::is_valid()` (Level 2) checks:

1. **UUID ↔ Key Mappings**: Bidirectional consistency for vertices and simplices
2. **Resolved References**: Every simplex vertex, simplex neighbor, and optional
   vertex incident-simplex hint resolves to a compatible stored object
3. **Vertex-to-Simplices Index**: The derived incidence index exactly matches
   simplex membership
4. **No Duplicate Simplices**: Vertex UUIDs identify an ordinary simplex.
   Periodic simplex identity also includes each vertex's relative lattice
   offset. Translating all offsets by the same vector preserves that identity.
5. **Facet Sharing Invariant**: Each facet shared by at most 2 simplices
6. **Neighbor Consistency**: Mutual neighbor relationships are correct:
   manifold boundary facets are open, interior facets have reciprocal
   neighbors, and admissible periodic self-neighbors are closed topology.
7. **Stored Coherent Orientation**: Adjacent simplex orderings induce compatible
   opposite facet orientations. Periodic facets compare translation-normalized
   lifted `(vertex, offset)` identities, including quotient self-identifications.

`Tds::validate()` (Levels 1–2) additionally rolls up these Level 1 checks:

- **Vertex Validity**: All vertices pass `Vertex::is_valid()`
- **Simplex Validity**: All simplices pass `Simplex::is_valid()`
- **Simplex Coordinate Uniqueness**: Different canonical vertex keys in a simplex
  must have different stored coordinates (exact `OrderedFloat` comparison).
  Periodic occurrences of the same key are permitted at distinct lattice
  offsets. SoS does not replace this storage check or certify nondegenerate
  unperturbed geometry; Level 4 checks the realized simplex in its chart.
  **Note**: Level 2 `is_valid()` and `structure_report()` do **not** check coordinate uniqueness.
  Use cumulative `validate()` or `validation_report()` for the stronger Level 1 guarantee.

### Complexity

- With N maximal simplices, there are O(N×D) local facet occurrences to inspect.
  Identity construction, neighbor matching, and orientation parity add
  dimension-dependent work. Coherent orientation alone performs O(D²) parity
  work per facet, an O(N×D³) component; this is not a tight bound for all checks.
- Space follows stored facet identities, incidence entries, and UUID/key maps.
  At fixed D these maps grow with the numbers of vertices and simplices; when D
  varies, each facet identity also contains dimension-dependent data.
- Cumulative `Tds::validate()` additionally includes the Level 1 coordinate
  roll-up described above. No O(N×D²) bound is claimed for either API.

### When to Use

- **Production**: After construction or major modifications
- **Tests**: In test suites to catch structural bugs
- **Development builds**: Run explicit validation and propagate the typed error

### Example

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, vertex,
};

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    // Quick Combinatorial Consistency check (Level 2)
    assert!(dt.is_valid_structure().is_ok());

    // Report showing detected violations across Levels 1–5 (on failure)
    match dt.validation_report() {
        Ok(()) => println!("✓ All invariants satisfied"),
        Err(report) => {
            for violation in report.violations {
                eprintln!("Invariant violation: {:?}", violation);
            }
        }
    }
    Ok(())
}
```

### Diagnostics

For most users, start with `dt.is_valid_structure()` (fast-fail) or `dt.validation_report()` (full diagnostics across Levels 1–5).

---

## Level 3: Intrinsic PL Topology

### Purpose

Validates that the triangulation satisfies the requested intrinsic PL-topology
contract, ranging from relaxed pseudomanifold checks to strict PL-manifold
certification.

### Methods

- `Triangulation::is_valid_topology()` - Level 3 Intrinsic PL Topology fast-fail validation only.
- `Triangulation::topology_diagnostic()` - First actionable Level 3 diagnostic.
- `Triangulation::topology_report()` - All checkable Level 3 Intrinsic PL Topology failures.
- `Triangulation::validate_ridge_links()` - Explicit global ridge-link
  PL-manifold diagnostic.
- `Triangulation::validate_ridge_links_for_simplices()` - Explicit localized
  ridge-link diagnostic for a touched simplex frontier.
- `Triangulation::validate_vertex_links()` - Explicit vertex-link
  PL-manifold certification.
- `Triangulation::validate()` - Levels 1–3 (Element Validity + Combinatorial Consistency +
  Intrinsic PL Topology).

### What It Checks

`Triangulation::is_valid_topology()` (Level 3 Intrinsic PL Topology) checks:

1. **Codimension-1 manifoldness (facet degree)**: Each facet belongs to exactly 1 simplex (boundary) or exactly 2 simplices (interior)
   - Stronger than Level 2's "≤2 simplices per facet"
2. **Codimension-2 boundary manifoldness (closed boundary)**: Each (d−2)-ridge on the boundary must be incident to exactly 2 boundary facets
   - This is the "no boundary of boundary" condition
   - Interior ridges can have higher degree; only boundary ridges are constrained
3. **PL-manifold ridge-link condition** (when `TopologyGuarantee::PLManifold`):
   The link of every checked ridge is a connected path or cycle. Use
   `dt.validate_ridge_links()` for a global explicit check, or
   `dt.validate_ridge_links_for_simplices(touched)` after a local edit.
4. **PL-manifold vertex-link condition** (when `TopologyGuarantee::PLManifold`):
   For every vertex `v`, the link `Lk(v)` must be a (D−1)-sphere (interior vertex) or (D−1)-ball (boundary vertex).
   Use `dt.validate_vertex_links()` for an explicit owner-level check.
5. **Intrinsic orientability** (for the 2D/3D PL-manifold guarantees):
   Ordinary and periodic shared-facet parity constraints must admit a coherent assignment.
   Use `Triangulation::orientation_witness()` to obtain the opaque,
   owner-borrowing simplex-reversal certificate directly. Its simplex keys
   cannot outlive or span mutation of their source topology. A parity obstruction
   is reported as the typed Level 3
   `TriangulationValidationError::NonOrientable` diagnostic.
6. **Connectedness**: All simplices form a single connected component in the simplex neighbor graph
   - Detected via a graph traversal over neighbor pointers (O(N·D))
7. **No isolated vertices**: Every vertex must be incident to at least one simplex
8. **f-vector and Euler characteristic**: Level 3 recomputes the full f-vector
   from canonical topology, derives χ as its alternating sum, and compares χ with
   the expected topology when an expectation is defined
   - Empty: χ = 0
   - Single simplex / Ball(D): χ = 1
   - Closed sphere S^D: χ = 1 + (-1)^D
   - Unknown: χ is computed but not enforced

The f-vector describes the exact current triangulation rather than its
PL-homeomorphism class. A successful bistellar move may change individual
`f_k` counts while preserving their alternating sum χ. It is therefore
recomputed at validation boundaries instead of maintained as authoritative
mutable state.

Intrinsic orientability is distinct from Level 2 stored-ordering coherence:
reversing one stored simplex can violate `Tds::is_valid()` without changing
whether the underlying complex is orientable, while reversing every simplex
preserves coherence. Euler characteristic and manifold-link checks do not imply
orientability. Positive geometric orientation belongs to Level 4 and is not a
substitute for the intrinsic Level 3 certificate. Periodic quotient facets use
translation-normalized lifted vertex identities, and self-identifications
contribute explicit quotient parity constraints.

`Triangulation::validate()` (Levels 1–3) additionally runs `Tds::validate()` first.
The `DelaunayTriangulation` wrapper forwards the explicit ridge-link and
vertex-link validators to its owned `Triangulation`, so Delaunay workflows can
call `dt.validate_ridge_links()`, `dt.validate_ridge_links_for_simplices(...)`,
and `dt.validate_vertex_links()` directly.

### Complexity

- Work depends on the enumerated faces and the sizes of vertex/ridge links.
  A D-simplex has `2^(D+1) - 1` nonempty faces; f-vector construction enumerates
  intermediate faces and deduplicates their identities. This dependence is
  exponential in D, even though D is fixed in each compiled triangulation type.
- Connectedness traverses O(N×D) neighbor slots. Link construction and validation
  add work determined by incident stars and link complexes, so no single tight
  total bound is asserted here.
- Space follows the distinct face identities, incidence maps, and temporary
  link complexes. Cumulative `Triangulation::validate()` adds Levels 1–2 costs.

### When to Use

- **Tests**: Verify topological correctness in test suites
- **Debug builds**: After complex operations that might break manifold structure
- **Production**: Only when topological guarantees are critical
- **Not recommended**: Hot paths or large triangulations (expensive)

### Example

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, vertex,
};

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
        vertex![0.25, 0.25, 0.25]?, // Interior point
    ];
    let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    // Thorough topology validation (includes Levels 1–2 TDS checks)
    match dt.as_triangulation().validate() {
        Ok(()) => println!("✓ Valid manifold with correct Euler characteristic"),
        Err(e) => eprintln!("✗ Topology validation failed: {}", e),
    }
    Ok(())
}
```

---

## Level 4: Valid Realization

### Purpose

Validates that the coordinate realization of the abstract triangulation is geometrically valid in
the active model.

The terminology separates the generic Level 4 contract from its model-specific implementations:

```text
Level 4: Valid Realization
  Euclidean/toroidal: valid affine-chart realization
  Spherical: valid spherical realization
Level 5: Geometric Predicate Satisfaction / Delaunay Optimality
```

For Euclidean and toroidal affine-chart models, the Level 4 contract is: the vertex map is
injective, every abstract simplex is realized with positive orientation and nonzero volume in the
active chart, and any two realized simplices intersect exactly in the realization of their shared
abstract face:

```text
|sigma| ∩ |tau| = |sigma ∩ tau|
```

This is a validation contract over the finite coordinate realization the crate constructs or accepts.
It is not a general realization algorithm for an arbitrary abstract PL-manifold into
coordinates.

### Methods

- `Triangulation::is_valid_realization()` - Level 4 realization fast-fail validation only.
- `Triangulation::realization_diagnostic()` - First actionable Level 4 diagnostic.
- `Triangulation::realization_report()` - Level 4 diagnostic report with offending
  simplex and vertex keys/UUIDs.
- `Triangulation::validate_realization()` - Levels 1–4 (elements + combinatorics + intrinsic topology + realization).

### What It Checks

- **Positive affine-chart orientation**: every Euclidean/toroidal maximal simplex has the canonical
  positive geometric sign in its active chart.
- **Nondegenerate affine-chart simplices**: every Euclidean/toroidal maximal simplex has nonzero
  `D`-volume by the robust orientation predicate.
- **No affine-chart overlap outside shared faces**: any two Euclidean/toroidal maximal simplices may
  intersect only in the realization of the face spanned by their shared vertices.
- **Toroidal periodic images**: toroidal topology is checked in covering-space charts, including
  periodic translates that can overlap across the fundamental-domain boundary.
  Chart comparisons retain canonical vertex coordinates and compose the stored
  lift and comparison shift as integers before evaluating `offset * period + coordinate`
  with one fused operation. Equal vertex/image identities therefore receive equal
  finite predicate inputs; an already rounded lifted coordinate is never translated
  again. Exact intersection arithmetic certifies those constructed chart coordinates.
- **Spherical prototype simplices**: `SphericalDelaunayTriangulation` validates `S^2`/`S^3`
  maximal simplices as nondegenerate spherical simplices realized in `S^D \subset R^(D+1)`.
- **Geometric validity, not optimality**: Level 4 does not evaluate empty-circumsphere,
  empty-cap, regular, weighted, or constrained predicates. It catches invalid realizations before
  Level 5 asks whether the realized triangulation satisfies the selected predicate family.

General spherical integration with the ordinary mutable triangulation surface, dimensions beyond
the bounded `S^2`/`S^3` prototype, and hyperbolic topology still return unsupported-topology errors
until model-specific chart validators are implemented.

### Complexity

The following bounds describe the ordinary Euclidean/toroidal affine-chart validator; the bounded
spherical prototype uses its separate model-specific realization checks.

- **Time**: O(simplices² × f(D)) for pairwise simplex-intersection checks in fixed dimension, with
  bounding-box pruning before exact rational barycentric witness construction.
- **Space**: O(D²) to O(simplices) temporary space depending on the number of candidate overlaps.

For the broad-phase overlap-detection references, see the
[Realized-Simplex Overlap Detection](../REFERENCES.md#realized-simplex-overlap-detection-level-4-validation)
section of `REFERENCES.md`.

### When to Use

- **Tests**: After construction or manual edits when realized correctness matters.
- **Debug**: Investigating folded, self-overlapping, or zero-volume triangulations.
- **Before geometric-predicate certification**: Level 5 validation runs Level 4 first so Delaunay
  or future predicates are evaluated only on a valid realization.
- **Repair planning**: `Triangulation::realization_report()` reports simplex keys, UUIDs, shared
  vertices, and witness vertices that can guide explicit rollback or deletion-based repair. The
  validator itself is pure and does not delete vertices.

### Pachner and Orientation Failure Modes

Pachner and raw bistellar transactions keep orientation and realization contracts distinct. Level 2
coherent orientation is combinatorial: adjacent simplices must induce opposite orientations on their
shared facets. The triangulation storage contract also promotes affected maximal simplices to
positive geometric orientation before the edited state is accepted. Level 4 realization validation
then certifies that affine-chart maximal simplices have positive sign and nonzero volume, and that
realized simplices do not fold or overlap outside shared faces.

A local move can satisfy one contract while violating the other.
`PachnerProposal::attempt_on` canonicalizes replacement simplex orientation, checks changed-scope
topology and realized geometry, and rolls back with a typed `FlipError` if the repaired state still
violates the Levels 1–4 contract. A `Triangulation` mutation has no topology-only committing bypass.

### Example

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, vertex,
};

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    // Realization validation (Levels 1-4)
    match dt.as_triangulation().validate_realization() {
        Ok(()) => println!("valid realized triangulation"),
        Err(e) => eprintln!("realization violation: {}", e),
    }
    Ok(())
}
```

---

## Level 5: Geometric Predicates

### Purpose

Validates geometry-specific predicates on a valid realization. This is the geometric optimality
layer: the implemented predicate family today is Delaunay, and the layer is intentionally broad
enough for future regular, weighted, Gabriel, alpha, constrained, or related predicates.

### Methods

- `DelaunayTriangulation::is_valid_delaunay()` - Level 5 Delaunay predicate only; cumulative
  `validate()` runs Level 4 realization validation first.
- `DelaunayTriangulation::verify_via_flip_predicates()` - Fast local
  flip-normal-form diagnostic. This is useful for testing repair algorithms,
  but an error is not by itself proof of a Euclidean Level 5 violation.
- `DelaunayTriangulation::delaunay_diagnostic()` - First actionable Level 5 diagnostic, including the
  violating simplex, its vertices, neighbor slots, and an offending vertex when available.
- `DelaunayTriangulation::delaunay_report()` - All checkable Level 5 Delaunay failures with the same
  repair-oriented detail where it can be reconstructed.
- `DelaunayTriangulation::validate()` - Levels 1–5 (elements + combinatorics + intrinsic topology +
  realization + geometric predicates).

### What It Checks

- **Euclidean owners** can certify a complete point set with robust local flip predicates. If the
  certificate fails or connectivity lacks that provenance, Level 5 checks the global empty-circumsphere
  condition exactly. The separate `verify_via_flip_predicates()` diagnostic uses the owner's kernel.
- **Toroidal owners** use an exact periodic scan. For each lifted simplex, compute its circumcenter and
  check the nearest lattice image of every quotient vertex, including other images of simplex vertices.
  A point strictly inside the circumsphere fails the check. Exact ties are allowed.
- **Spherical prototype**: `SphericalDelaunayTriangulation` keeps Level 5 Geometric Predicates
  backend-specific. Its `S^2`/`S^3` path checks the spherical empty-cap
  condition by requiring each simplex to be an ambient supporting hull facet in
  `R^(D+1)`, with all non-simplex vertices on the same side as the sphere center
  or on the facet hyperplane. Euclidean and toroidal triangulations keep using
  their existing empty-circumsphere validators.
- **Layered after Levels 1-4**: `validate()` checks elements, combinatorics, intrinsic topology,
  and realization before the geometric-predicate layer.
- **Flip-based repair**: Insertions run k=2/k=3 flip repairs with inverse edge/triangle queues in
  higher dimensions by default. Published Delaunay owners certify Levels 1–5
  before committing an insertion or deletion; repair or certification failure
  returns a typed error and restores the prior owner. Batch construction repair
  cadence applies to unpublished candidates and does not disable this guarantee.
  A Levels 1–4 `Triangulation` may still require Delaunay refinement. The
  [Issue #120 investigation](archive/issue_120_investigation.md) records
  historical repair limitations.
- **Fallback rebuild**: If flip-based conversion does not converge, a Levels
  1–4 `Triangulation` can opt into bounded rebuild recovery through
  `DelaunayRefinementBuilder::new(tri).repair_by_flips().fallback_rebuild(true).build()`.
  This requires `TopologyGuarantee::PLManifold` and `K: ExactPredicates`.
  See [Numerical Robustness Guide](numerical_robustness_guide.md).

### Local Flip Normal Form vs. Level 5 Validity

`verify_via_flip_predicates()` checks that no repair-driving local bistellar
move remains applicable. It examines forward k=2 facet and k=3 ridge
configurations together with inverse k=2 edge and inverse k=3 triangle
configurations. Passing this O(simplices) check is a sufficient fast certificate
for a complete Euclidean point-set triangulation.

The converse does not hold for degenerate Euclidean inputs. Exact cospherical
or otherwise tie-bound configurations can admit multiple triangulations that
all satisfy the unperturbed empty-circumsphere condition, while symbolic
perturbation selects only one stronger local normal form. Consequently, an
error such as `LocalInverseK2Violation` means that a locally preferred move
remains under the tie-breaking policy; it does not necessarily mean that a
vertex lies strictly inside a simplex's circumsphere.

Use `is_valid_delaunay()` when deciding whether a Euclidean triangulation
satisfies Level 5. It accepts a successful local certificate and, when the
flip-normal-form check fails or is inconclusive, falls back to the exact global
empty-circumsphere check. Use `verify_via_flip_predicates()` directly only when
the stronger local normal form is itself the contract, such as repair-algorithm
tests and diagnostics.

### Complexity

- **Time**:
  - For toroidal owners, all four APIs below spend O(simplices × vertices) on Level 5 at fixed dimension.
  - `DelaunayTriangulation::is_valid_delaunay()` (Level 5 only): O(simplices) when the local
    certificate succeeds; O(simplices × vertices) for the exact Euclidean fallback.
  - `DelaunayTriangulation::validate()` (Levels 1–5): Levels 1-4 plus the same certified Level 5 path.
  - `DelaunayTriangulation::delaunay_report()` (Level 5 only): O(simplices) when complete Euclidean
    point-set provenance and robust local predicates certify a valid report; O(simplices × vertices)
    for the exact fallback when Euclidean connectivity is unproven or the local certificate fails or
    is inconclusive.
  - `DelaunayTriangulation::validation_report()` (Levels 1–5): Levels 1-4 plus the certified
    O(simplices) Level 5 path, or Levels 1-4 plus the O(simplices × vertices) Level 5 fallback.
- **Space**: O(simplices) auxiliary space for the local verifier at fixed
  dimension: repair queues and deduplication sets hold facets, ridges, edges,
  and triangles, with dimension-dependent face counts. Reports additionally
  store their reported violations.

Strict proof promotions move their input owners and do not clone canonical TDS
storage. `delaunayize` requires O(vertices + simplices) rollback storage while
repair is in progress; the same single snapshot serves retry, final
certification, and recovery rather than nesting a second transaction. Enabling
fallback rebuild additionally snapshots vertices and simplex payload identity.

### When to Use

- **Critical Applications**: When Delaunay guarantees are essential (interpolation, mesh quality)
- **Tests**: After construction to verify correctness
- **Debug**: Investigating geometric issues or suspected violations
- **Avoid**: Repeated Level 5 validation in hot loops, especially when connectivity
  is unproven or degenerate and may require the O(simplices × vertices) fallback.

### Example

```rust
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulationBuilder, vertex,
};

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];
    let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    // Delaunay geometric-predicate validation (Level 5)
    match dt.is_valid_delaunay() {
        Ok(()) => println!("✓ All simplices satisfy empty circumsphere property"),
        Err(e) => eprintln!("✗ Delaunay violation: {}", e),
    }
    Ok(())
}
```

---

## Decision Tree: Which Validation Level to Use?

```text
Start: Do you need to validate?
    │
    ├─ Writing tests / CI? → Always validate (start with Level 2; add Levels 3/4/5 as needed)
    │
    ├─ Just built triangulation?
    │   ├─ Production hot path? → Usually skip (but validate during integration testing / when debugging)
    │   └─ Need certainty? → Validate (Level 2 or 3; add Level 4 if realization matters, Level 5 if predicates matter)
    │
    ├─ After manual topology mutation? → Level 2 (`dt.is_valid_structure()`)
    │
    ├─ Debugging realized-geometry issues? → Level 4 (`dt.as_triangulation().validate_realization()`)
    │
    ├─ Debugging Delaunay or other geometric-predicate issues? → Level 5 (`dt.is_valid_delaunay()`)
    │
    ├─ Production validation?
    │   ├─ Performance critical? → Level 2 (`dt.is_valid_structure()`)
    │   ├─ Topological correctness critical? → Level 3 (`dt.as_triangulation().is_valid_topology()`)
    │   ├─ Realization correctness critical? → Level 4 (`dt.as_triangulation().validate_realization()`)
    │   └─ Delaunay or geometric-predicate correctness critical? → Level 5 (`dt.is_valid_delaunay()`)
    │
    └─ Paranoid mode? → All levels (`dt.validate()`)
```

---

## Performance notes

- Level 2 Combinatorial Consistency processes facet occurrences, neighbor slots,
  and dimension-dependent parity checks. Level 3 Intrinsic PL Topology also
  enumerates lower-dimensional faces and validates links. Treat D as fixed
  when comparing scaling with simplex count; these are not uniformly quadratic
  algorithms in D. See the component costs under each validation level.
- Level 4 Valid Realization checks simplex degeneracy and pairwise realized-simplex
  intersections, using bounding boxes before exact rational witness construction.
- Level 5 `DelaunayTriangulation::is_valid_delaunay()` audits only the implemented
  Delaunay predicate family, relying on the owner's lower-layer proof. For
  complete Euclidean point sets it accepts a successful local certificate and
  otherwise uses the exact global empty-circumsphere check. Use `validate()` for
  an explicit cumulative Levels 1–5 audit, including Level 4 realization.
- The O(simplices × vertices) empty-circumsphere path is the Euclidean fallback
  when connectivity lacks complete-point-set provenance or the stronger local
  flip-normal-form check fails or is inconclusive.
  Toroidal owners always use the periodic scan at that cost.

In practice, `DelaunayTriangulation::validate()` is usually dominated by Level 3 Intrinsic PL Topology work or
Level 4 pairwise realization checks, depending on mesh size and overlap candidates.
As a post-construction acceptance check, the current 7,500-vertex 3D large-scale
debug harness is the default near-one-minute `validation_report` run for Levels
1–5; on maintainer Apple M4 Max hardware the final report itself is a
low-single-digit-second step.
The explicit 10,000-vertex 3D run is a heavier characterization probe that has
also passed Levels 1–5 validation, but it is not the default local acceptance
helper.

---

## Common Patterns

`Triangulation::is_valid_topology()` returns `InvariantError`, the public wrapper enum
used for validation failures across Levels 1–4. Its variants preserve the
failing layer's typed error: `TdsError` for Levels 1–2,
`TriangulationValidationError` for Level 3 Intrinsic PL Topology failures, and
`TriangulationRealizationValidationError` for Level 4 realization failures. In normal
Level 3 code, handle the wrapper as shown in Patterns 2 and 3 rather than
expecting `TriangulationValidationError` directly.

### Pattern 1: Test Suite Validation

```rust
#[test]
fn test_my_triangulation_operation() {
    let mut dt = create_test_triangulation();

    // Perform operation
    my_operation(&mut dt);

    // Validate at appropriate level
    assert!(dt.is_valid_structure().is_ok()); // Level 2: Combinatorial Consistency
    assert!(dt.as_triangulation().is_valid_topology().is_ok()); // Level 3: Intrinsic PL Topology
    assert!(dt.as_triangulation().validate_realization().is_ok()); // Level 4: Valid Realization
    assert!(dt.is_valid_delaunay().is_ok());        // Level 5: Geometric Predicates (Delaunay)
    assert!(dt.validate().is_ok());                 // Levels 1–5: Full validation
}
```

### Pattern 2: Development Validation

```rust
use delaunay::prelude::query::*;
use delaunay::prelude::validation::InvariantError;
use delaunay::prelude::tds::TdsError;

#[derive(Debug, thiserror::Error)]
pub enum DevelopmentValidationError {
    #[error(transparent)]
    Tds(#[from] TdsError),
    #[error(transparent)]
    Topology(#[from] InvariantError),
}

pub fn my_algorithm(
    dt: &mut DelaunayTriangulation<FastKernel<f64>, (), (), 3>,
) -> Result<(), DevelopmentValidationError> {
    // Do work...

    #[cfg(debug_assertions)]
    {
        dt.validate_structure()?;
        dt.as_triangulation().is_valid_topology()?;
    }

    Ok(())
}
```

### Pattern 3: Conditional Deep Validation

```rust
use delaunay::prelude::query::*;
use delaunay::prelude::validation::InvariantError;
use delaunay::prelude::tds::TdsError;
use delaunay::prelude::validation::{
    DelaunayTriangulationValidationError, TriangulationRealizationValidationError,
};

#[derive(Debug, thiserror::Error)]
pub enum ValidationLevelError {
    #[error(transparent)]
    Tds(#[from] TdsError),
    #[error(transparent)]
    Topology(#[from] InvariantError),
    #[error(transparent)]
    Realization(#[from] TriangulationRealizationValidationError),
    #[error(transparent)]
    Delaunay(#[from] DelaunayTriangulationValidationError),
    #[error("unsupported validation level {level}; expected 2, 3, 4, or 5")]
    UnsupportedLevel { level: u8 },
}

pub fn validate_with_level(
    dt: &DelaunayTriangulation<FastKernel<f64>, (), (), 3>,
    level: u8,
) -> Result<(), ValidationLevelError> {
    match level {
        2 => dt.validate_structure().map_err(ValidationLevelError::from),
        3 => dt
            .as_triangulation()
            .is_valid_topology()
            .map_err(ValidationLevelError::from),
        4 => dt
            .as_triangulation()
            .validate_realization()
            .map_err(ValidationLevelError::from),
        5 => dt.is_valid_delaunay().map_err(ValidationLevelError::from),
        _ => Err(ValidationLevelError::UnsupportedLevel { level }),
    }
}
```

---

## Troubleshooting

### Validation Fails at Level 2

**Problem**: Structural invariants violated
**Likely Cause**: Bug in construction or mutation code
**Fix**: Check for duplicate simplices, incorrect neighbor assignments, mapping/index inconsistencies,
or incompatible stored simplex orderings across ordinary or periodic facets

### Validation Passes Level 2, Fails at Level 3

**Problem**: Codimension-1 manifoldness violated (facet has 0 or >2 simplices), boundary is not closed ("boundary of boundary"),
triangulation disconnected, isolated vertex present, intrinsic orientation constraints are contradictory,
or Euler characteristic is wrong
**Likely Cause**: Non-manifold topology, missing/broken neighbor wiring, boundary topology corruption,
non-orientable 2D/3D PL topology, contradictory periodic quotient parity, or disconnected components
**Fix**: Check facet-to-simplices mapping, ensure boundary ridges have degree 2 within boundary facets,
ensure no isolated vertices, verify the simplex neighbor graph is connected, and inspect
`orientation_witness()` / `TriangulationValidationError::NonOrientable`

### Validation Passes Level 3, Fails at Level 4

**Problem**: Invalid realized-simplex orientation, degeneracy, or overlap outside shared faces
**Likely Cause**: Negative affine-chart orientation, folded realization, duplicate/collinear/coplanar coordinates,
or a toroidal periodic image that overlaps across the fundamental-domain boundary
**Fix**: Inspect the realization error's simplex keys, UUIDs, shared vertices, and witness vertices.
If this happened during insertion, rollback or explicit deletion-based repair can use those witnesses,
but the validator itself does not mutate the triangulation.

### Validation Passes Level 4, Fails at Level 5

**Problem**: Delaunay property violated (vertex inside circumsphere)
**Likely Cause**: A Levels 1–4 `Triangulation` has not yet been refined, or an
unpublished candidate needs repair that cannot converge within its budget.
Successful mutation of a published Delaunay owner certifies Levels 1–5; failure
returns a typed error and restores the prior owner.
**Fix**: Handle the typed construction or mutation error, inspect its geometric
diagnostics, and select the kernel whose tie-handling policy
matches the workflow. Flip-repair refinement requires `K: ExactPredicates`; `AdaptiveKernel`,
`RobustKernel`, and `FastKernel` satisfy that bound through D ≤ 6. If conversion
fails to converge, enable the opt-in rebuild through
`.repair_by_flips().fallback_rebuild(true)` (requires
PL-manifold + `ExactPredicates`).

---

## API Reference Summary

| Level | Method | Module | Complexity |
|-------|--------|--------|------------|
| 1 | `Simplex::is_valid()` / `simplex_report()` | `tds` | Constant only for fixed D; local identities/slots |
| 1 | `Vertex::is_valid()` / `vertex_report()` | `tds` | O(D) coordinate scan plus UUID check |
| 2 | `Tds::is_valid()` | `tds` | Facet/neighbor/map work; see [Level 2](#level-2-combinatorial-consistency) |
| 2 | `Tds::validate()` | `tds` | Level 2 plus element checks and O(N×D³) coordinate roll-up |
| 3 | `Triangulation::is_valid_topology()` | `triangulation` | Face enumeration and link checks; see [Level 3](#level-3-intrinsic-pl-topology) |
| 3 | `Triangulation::validate()` | `triangulation` | Levels 1–2 plus face enumeration and link checks |
| 4 | `Triangulation::is_valid_realization()` | `triangulation` | O(simplices² × f(D)) |
| 4 | `Triangulation::validate_realization()` | `triangulation` | Levels 1–3 plus O(simplices² × f(D)) |
| 5 | `DelaunayTriangulation::is_valid_delaunay()` | `delaunay` | O(simplices) Euclidean certificate or O(simplices × vertices) fallback or toroidal scan |
| 5 | `DelaunayTriangulation::validate()` | `delaunay` | Levels 1-4 + Euclidean certificate, exact fallback or toroidal scan |
| — | `DelaunayTriangulation::validation_report()` | `delaunay` | Levels 1–4 plus the same Level 5 costs |

---

## See Also

- [Invariants](invariants.md) - Theoretical background and rationale for the invariants
- [Topology](topology.md) - Level 3 Intrinsic PL Topology invariants and combinatorial checks
- [Code Organization](code_organization.md) - Where to find validation code
- [CGAL Triangulation](https://doc.cgal.org/latest/Triangulation/index.html) - Inspiration for validation design
