# Rust Development Guidelines Reference

Rust coding conventions for this repository.

Agents must follow these rules when modifying or adding Rust code.

---

## Contents

- [Core Principles](#core-principles)
- [Safety](#safety)
- [Dimension Generic Architecture](#dimension-generic-architecture)
- [Numeric Conversions](#numeric-conversions)
- [Floating-Point Arithmetic](#floating-point-arithmetic)
- [Borrowing and Ownership](#borrowing-and-ownership)
- [Error Handling](#error-handling)
- [Fluent Workflow APIs](#fluent-workflow-apis)
- [Constructor Naming](#constructor-naming)
- [Panic Policy](#panic-policy)
- [Error Types](#error-types)
  - [Orthogonal variants](#orthogonal-variants)
  - [Struct‑with‑named‑fields throughout](#structwithnamedfields-throughout)
  - [Preserve typed sources — no boxing, no `dyn Error`](#preserve-typed-sources--no-boxing-no-dyn-error)
  - [Do not stringify; carry typed context instead](#do-not-stringify-carry-typed-context-instead)
  - [Derive `Clone, Debug, Error, PartialEq, Eq`](#derive-clone-debug-error-partialeq-eq)
- [Naming and Paths](#naming-and-paths)
- [Imports](#imports)
- [Module Layout](#module-layout)
- [Prelude Design](#prelude-design)
- [Documentation](#documentation)
- [Integration Tests](#integration-tests)
- [Testing Expectations](#testing-expectations)
- [Performance](#performance)
- [External Dependencies](#external-dependencies)
- [Toolchain and Package Boundary](#toolchain-and-package-boundary)
- [Formatting and Lints](#formatting-and-lints)
- [API Stability](#api-stability)
- [Logging and Diagnostics](#logging-and-diagnostics)
- [Preferred Patch Style](#preferred-patch-style)

---

## Core Principles

This project is a **scientific computational geometry library**.

Key goals:

- Correctness
- Predictable performance
- API stability
- Zero unsafe code
- Dimension-generic architecture

All design decisions should prioritize these goals.

---

## Safety

Unsafe Rust is forbidden.

The crate enforces:

```rust
#![forbid(unsafe_code)]
```

Put this attribute after the module documentation and before the first item
in every Rust file under `src/`, `benches/`, `examples/`, and `tests/`, including
shared helpers. Only the deliberate rule fixtures under `tests/semgrep/` are
exempt. Cargo enforces the package lint and `just semgrep` checks each file.

Agents must never introduce:

- `unsafe`
- `unsafe fn`
- `unsafe impl`
- `unsafe` blocks

---

## Dimension Generic Architecture

The library is generic over dimension using const generics:

```rust
const D: usize
```

Code must remain compatible with:

- 2D
- 3D
- 4D
- 5D

Avoid hard‑coding dimension assumptions unless they are explicitly isolated.

Prefer patterns like:

```rust
struct Point<const D: usize> {
    coords: [f64; D],
}
```

Algorithms should operate generically over `D` whenever practical.

---

## Numeric Conversions

Avoid unchecked numeric casts in geometry, topology, tests, and benchmarks when
precision or range can matter.

Prefer repository helpers from `crate::geometry::util`, for example:

- `safe_usize_to_scalar(value)` converts a `usize` to `f64` with precision checking.
- `try_finite_coords(&coords)` checks an `[f64; D]` and reports the first
  non-finite coordinate's zero-based index.
- `try_finite_scalar(value)` checks an `f64` and reports index zero on failure.

The finite checks return unchanged values, preserving every finite bit pattern,
including signed zero. Failures retain typed `CoordinateConversionError`
diagnostics.

Do not silence `clippy::cast_precision_loss` with `#[expect(...)]` simply
because the current values are small. Use a safe conversion helper and handle
or justify the `Result` at the call site. A lint expectation is appropriate only
when no safe conversion applies and the invariant is documented in the code.

Avoid fallback conversions such as `unwrap_or(f64::NAN)`,
`unwrap_or(f64::INFINITY)`, or silently clamping failed conversions. These hide
the numerical state that geometric predicates and validation layers need in
order to fail explicitly.

---

## Floating-Point Arithmetic

Prefer explicit `mul_add` for multiply-add expressions when its single rounding
is compatible with the algorithm. It provides correctly rounded IEEE-754 fused
arithmetic and does not permit arbitrary algebraic reassociation. The
`algebraic_*` operations remain forbidden by `AGENTS.md`.

Before applying a `clippy::suboptimal_flops` suggestion, check any error bound,
error-free transformation, or required bitwise compatibility that depends on
separate rounding. Keep exact integer and rational paths exact. Suppress the
lint only with a specific mathematical or compatibility justification;
determinism alone does not require separate multiplication and addition.

---

## Borrowing and Ownership

Prefer **borrowing APIs** whenever possible.

### Function arguments

Prefer:

```rust
fn foo(points: &[Point<D>])
```

Instead of:

```rust
fn foo(points: Vec<Point<D>>)
```

### Return values

Prefer borrowed results:

```rust
fn vertex(&self, key: VertexKey) -> Option<&Vertex<D>>
```

Avoid unnecessary allocations.

Public APIs should also avoid unnecessary cloning. Prefer returning references
or iterators over internal data instead of cloning structures.

Avoid patterns like:

```rust
fn vertices(&self) -> Vec<Vertex<D>> {
    self.vertices.clone()
}
```

Prefer borrowed views instead:

```rust
fn vertices(&self) -> &[Vertex<D>] {
    &self.vertices
}
```

Cloning large structures in public APIs can introduce hidden performance
costs and should only be done when ownership transfer is required.

Only return owned values (`Vec`, `String`, etc.) when necessary.

### Lifetime-bound views and query helpers

Use Rust lifetimes to encode same-owner freshness whenever an API consults a
data structure or derived view. If a function returns an iterator, view, or
borrowed result over canonical storage, its signature should tie that result to
the lifetime of the storage it reads instead of relying only on runtime checks.

Prefer:

```rust
fn incident_simplices<'tds>(
    &'tds self,
    index: &'tds IncidenceView<'tds>,
) -> impl Iterator<Item = SimplexKey> + 'tds
```

or, when the returned iterator only borrows a derived index whose internal data
borrows the owner:

```rust
fn indexed_edges<'idx, 'tds, const D: usize>(
    index: &'idx EdgeIndex<'tds, D>,
) -> impl Iterator<Item = EdgeKey<D>> + 'idx
```

Prefer first-class borrowed views such as `IncidenceView<'tds>`,
`EdgeIndex<'tds, D>`, `SimplexNeighborIndex<'tds>`, and composite
`TriangulationAdjacency<'tds, D>` when a caller should build derived traversal
state once and query it many times. The view should own only the data it needs
and either borrow canonical relations for `'tds` or carry a lifetime tie to the
source snapshot for derived maps, so mutation through the same owner is
impossible while the view is alive.

Names should match ownership. A `*View` type or a method described as returning
views must borrow the canonical owner, or return values lifetime-bound to that
owner, so the view cannot outlive the data it observes. Detached, copyable
runtime references should be named `*Handle` or `*Key` instead, and APIs that
turn handles back into views must revalidate the handle against a live owner at
the conversion boundary. For example, `ConflictRegion<'tri>` keeps its source
triangulation borrowed and publishes owner-bound simplex and cavity-facet views.
`ConvexHull` is intentionally different: it is a self-contained owned snapshot,
and `ConvexHull::facets()` borrows copied geometry from the hull rather than the
source triangulation.

Borrowed slices over canonical topology storage follow the same convention:
return `&[Key]` when the slice lives in the owner and the caller should not keep
it across mutation. For example, `Tds::simplex_vertices(simplex_key)` validates
the relation and lends the simplex's stored `&[VertexKey]`.

Algorithm implementations should use borrowed views for read-only observation,
classification, and validation phases. Mutation APIs that change canonical
topology should take `&mut Tds`/`&mut Triangulation` directly, or expose a guard
that holds that mutable borrow for the whole mutation or rollback window. This
ties existence and aliasing to the real owner: missing topology fails at view or
guard construction, and Rust prevents mutation while immutable views remain
live. Inside the mutable scope, collapse short-lived views into validated
`*Handle`/`*Key` commit identifiers before mutating; a live view must not span a
topology mutation.

For failure-atomic topology mutation windows, prefer scoped rollback guards over
loose `(snapshot, restore)` pairs. Use the TDS rollback primitives in
`core::tds::rollback` for free functions that already own a `&mut Tds`, and use
`TriangulationRollbackTransaction` from `core::rollback` for `Triangulation`
methods that need to call back into `self` during the rollback window. Both
compose through the same touched-record TDS journal, restore on drop unless
committed explicitly, and preserve exact generational keys across retries.
Higher-level
`DelaunayTriangulation` operations must use the Delaunay-level rollback guard
when they also mutate insertion hints, spatial indexes, or repair bookkeeping;
the guard must restore or intentionally invalidate that auxiliary state
alongside the TDS. Do not wrap only the TDS when owner-coupled state can change.

Treat every fallible topology move, mutation, and repair as a two-outcome
transaction whose input owner is already valid through the operation's promised
validation layers. A successful operation validates the candidate through those
layers before commit. A failed operation restores the complete pre-operation
owner state and leaves it valid through the same layers; it must never return an
error with a partially applied edit. Complete restoration includes canonical
storage, reverse maps and indexes, caches and hints, owner identity, generation,
and validation or provenance evidence unless the API explicitly documents safe
invalidation of a derived value.

Issue #364 completed the rollback-infrastructure audit; the separate
`remove_vertex` orientation-correctness work was resolved in #448.

Detached trial/scratch workspaces are a separate pattern: they may clone when
the canonical owner is not mutated until the detached trial has validated and
is swapped into place. Canonical-owner mutation must use the journal guards;
whole-owner clones are not a rollback mechanism for insertion or flip repair.

Keep runtime identity or generation checks for detached handles, separately
supplied indexes, serialization boundaries, and tests that intentionally corrupt
metadata. Those checks complement lifetimes at API boundaries where Rust cannot
prove that two borrowed values came from the same owner.

---

## Error Handling

Public APIs must **not panic**.

Use explicit error propagation.

### Fallible public functions

Return `Result`:

```rust
pub fn insert_vertex(...) -> Result<VertexKey, InsertError>
```

### Lookup functions

Return `Option`:

```rust
pub fn vertex(&self, key: VertexKey) -> Option<&Vertex<D>>
```

### Infallible APIs

These should return values directly:

Infallible functions **must not return `Result`**.
If a function cannot fail under normal operation, it should return its value
directly rather than wrapping it in `Result`. Returning `Result` from
infallible APIs is considered unidiomatic and unnecessarily complicates
callers.

- `len()`
- `is_empty()`
- iterators
- accessors
- builder setters

Example:

```rust
pub fn len(&self) -> usize
```

Examples of infallible APIs include:

- accessors (`len`, `dimension`, `capacity`)
- iterators and views
- builder setters
- simple queries over internal state

If a function may fail due to invalid input or algorithmic conditions, it
should return `Result`. If the value may or may not exist (e.g. lookup by key),
return `Option`.

Do not introduce artificial error types simply to satisfy a `Result` return type.

### Builder pattern

Builder setters return `Self`.

Errors occur in `build()`.

Example:

```rust
builder
    .with_capacity(100)
    .with_seed(seed)
    .build()?;
```

---

## Fluent Workflow APIs

Fluent APIs are a reviewed design preference for public workflows, not a
repository-wide requirement. Prefer staged method chains when the operation
naturally proceeds through configuration, proposal, transaction, dry-run,
commit, execution, or report phases.

Good fluent APIs make the valid sequence obvious and keep fallibility visible:

```rust
let result = owner
    .propose_change(raw_request)?
    .attempt_on(&mut owner)?;
```

Use fluent stages when they preserve useful evidence, such as a builder that
stores validated options, a proposal that carries owner/generation provenance,
or a transaction guard that owns rollback state. Coordinate this with
parse-don't-validate design: once raw input has been parsed into a
proof-bearing value, later stages should consume or borrow that value rather
than reaccepting the raw input.

Keep mutation explicit at the terminal method. Prefer names such as `build`,
`attempt_on`, `apply_to`, `commit`, `execute`, or `finish` when that method is
the point where side effects happen. Public samples should not hide mutation in
closures such as `and_then`, `map`, `inspect`, or `for_each` when a named stage
would be clearer.

Do not force fluent style onto accessors, iterators, simple queries, passive
reports, primitive/expert APIs, standard trait implementations, or one-step
operations with no meaningful intermediate state. Keep non-fluent functions
when they provide real orthogonality, such as trait dispatch hooks or low-level
primitive operations; remove or hide them when they only duplicate the fluent
workflow and broaden public surface without adding capability.

---

## Constructor Naming

Constructor names must show where raw input is parsed into proof-bearing domain
types and where already-validated values are merely assembled.

Use fallible names for raw or invariant-bearing input:

- `try_new*` is the default smart-constructor family for raw values becoming a
  proof-bearing domain type.
- `try_from_*`, `TryFrom`, and clearly named `parse` methods are appropriate
  when the source shape matters, especially conversions from another
  representation, deserialized snapshot data, or textual/raw DTO input. Prefer
  these names over owned `from_str` constructors so fallibility remains visible
  in the repository's constructor taxonomy.
- `try_<variant>` is appropriate for fallible enum variant constructors, such as
  `DedupPolicy::try_epsilon`, when the variant name is the clearest API.
- `try_<builder_option>` is appropriate for fallible builder setters, such as
  `DelaunayTriangulationBuilder::try_toroidal`, when the builder remains an
  intermediate state and final construction still happens at `build`.
- All of these names parse caller input and reject invalid values before storage.
- Raw numeric coordinates, slotmap keys, facet indexes, dimensions, UUIDs,
  explicit connectivity, deserialized snapshots, and topology data are
  invariant-bearing input unless a narrower validated type already carries the
  proof.
- The canonical pattern is `Point::try_new`, `Vertex::try_new`, and
  `FacetHandle::try_new`: validate the raw values, then store only values whose
  invariants have been proved.

Use `from_validated*` only for infallible construction from proof-bearing input:

- `from_validated*` means validation evidence already exists at the call site.
- These functions should be private by default. Use `pub(crate)` only when a
  non-test sibling module needs the trusted path after proving the invariant.
  Do not expose `from_validated*` as public API.
- Keep trusted constructors scarce. Prefer one `from_validated*` constructor
  that accepts all already-proved state (for example optional payload data) over
  parallel variants such as `from_validated_*_with_data`.
- The pattern in `FacetHandle::try_new` followed by
  `FacetHandle::from_validated` is the preferred shape for internal helpers.

Intentional idiomatic exceptions are allowed when no raw invalidable state is
being parsed:

- Zero-state strategies and markers may use `new`, such as geometry kernels and
  simple topology-space marker values.
- Empty containers and empty triangulations may use `empty`, `new_empty`, or
  `with_empty_*` because no user geometry or topology is accepted.
- Builder creation may use `Builder::new` when validation is explicitly deferred
  to `build`; fallible builder setters must use descriptive `try_*` names, while
  infallible builder setters keep `with_*` or domain-specific names and return
  `Self`.
- Configuration and statistics types may derive or implement `Default` when the
  default value is valid and documented as a policy choice or accumulator state.
- `from_*` is acceptable for passive report/view extraction or infallible
  standard conversions that cannot fail for representable input. Trusted
  construction from proof-bearing input should use `from_validated*` internally.

Current migration targets for API-normalization work:

- Public Delaunay construction examples should teach
  `DelaunayTriangulationBuilder::new(&vertices).build()?` and its fluent
  option setters/terminal variants as the canonical default-kernel workflow,
  with `DelaunayTriangulation::builder(&vertices)` acceptable only as a terse
  builder alias in tests and benchmarks. Public examples must not discard a
  successfully constructed triangulation with an underscore-prefixed binding.
  End-to-end construction examples with no more specific follow-on operation
  should retain the result and finish with `dt.validate()?`; examples teaching
  another API should use the result for that operation instead of adding a
  redundant validation call mechanically. Do not add local helpers whose whole
  purpose is hiding `DelaunayTriangulation::builder(...).build()` or the
  equivalent `DelaunayTriangulationBuilder::new(...).build()` chain; such
  helpers mask API friction instead of testing the canonical fluent workflow.
  The legacy `DelaunayTriangulation::try_new*` and `try_with_*` wrappers are not
  public API and should not exist, even as hidden compatibility shims. Use the builder
  terminals (`build`, `build_with_statistics`, `build_with_kernel`, and
  `build_with_kernel_and_statistics`) at call sites so options, topology
  expectations, statistics, and kernels remain visible in domain order.
  Shared implementation hooks should stay crate-private, named as builder
  backends, and unreachable from downstream callers. Infallible empty constructors
  remain `empty` and `with_empty_*` because they accept no user geometry or topology.
- `DelaunayTriangulationBuilder::try_from_vertices_and_simplices*` validates
  explicit simplex specs before storing them in a private proof-bearing wrapper.
  Full TDS/topology/Delaunay validation still happens at `build`, where the
  assembled triangulation exists.
- `ConvexHull::try_from_triangulation` is the fallible hull-snapshot
  constructor. It copies boundary data, rejects malformed or degenerate facets,
  and verifies that every facet supports every source vertex before publishing
  the self-contained hull. Reserve `from_*` for infallible conversions from
  proof-bearing input or passive view/report extraction.
- Broad public `from_*` helpers should be reviewed case by case. Keep them when
  they consume proof-bearing inputs and cannot fail; rename to `try_from_*` when
  they parse raw invalidable state.

Semgrep guardrails for constructor names should stay narrow and repo-specific.
They enforce that fallible constructor definitions do not use misleading `new`
or `from_*` names, and they protect established public parse boundaries such as
`DelaunayTriangulation` and `ConvexHull`. Do not make the rules require every
fallible boundary to be named `try_new*`; descriptive `try_*` names are allowed
for builder setters and enum variant constructors when they better describe the
operation.
Do not add `from_unchecked_*` constructors; use an explicit candidate type for
temporarily assembled state, then consume validation proof before converting to
the final domain type. Other infallible `from_*` names remain acceptable only
for total conversions, passive report/view extraction, or proof-bearing input.

Candidate promotion should keep validation evidence attached to the candidate.
Prefer a consuming `try_into_*` transition that validates `self` and publishes
the stronger owner in one operation. Do not return detached, freely movable unit
proofs from one method and accept them in a second promotion method: such a proof
can accidentally be paired with a different candidate of the same Rust type.

### Vertex construction in public samples

Prefer `vertex!` for user-facing vertex construction examples. This includes
`README.md`, active workflow/design docs, crate-level examples, doctests,
integration-style examples under `examples/`, and benchmarks where vertex
construction is incidental setup. Integration tests should follow the same
default when they exercise a higher-level workflow such as Pachner moves,
flips, insertion, repair, or triangulation construction rather than vertex
construction itself.

Use the direct constructors only when they are the subject of the example:

- API docs for `Vertex::try_new`, `Vertex::try_new_with_data`, and related
  constructor semantics.
- Tests that specifically exercise constructor behavior, type inference, error
  propagation, coordinate parsing, UUID handling, or vertex-data storage.
- Explanatory text that compares `vertex!` with the constructor it expands to.
- Internal invariant tests where direct constructor calls make the tested
  boundary clearer than macro syntax.

The public sample default should look like:

```rust
let vertex = vertex![0.0, 1.0]?;
let labeled: Vertex<u32, 2> = vertex![0.0, 1.0; data = 7]?;
```

Keep `Vertex::try_new` and `Vertex::try_new_with_data` visible in their own
rustdocs so users can still see the fallible smart constructors and the typed
errors that the macro preserves.

---

## Panic Policy

Panics should be avoided in library code.

User-facing Rust surfaces must also avoid panic-based examples. Do not use
unwrap or expect calls in committed examples, benchmarks, Markdown Rust blocks,
or doctests. These artifacts are copied by users and should model typed error
propagation with `?`, local `thiserror` enums, or crate error types. Reserve
unwrap and expect calls for unit tests and test-only fixtures, where a panic
clearly reports a broken test assumption.

Acceptable panic situations:

- internal invariants violated
- unreachable logic errors

Do not use `debug_assert!`, `debug_assert_eq!`, or `debug_assert_ne!` in
production source. Debug-only assertions disappear in release builds, so they
cannot protect library invariants or serve as parse-don't-validate boundaries.
Encode the invariant in a type, return a typed error, or cover the assumption
with tests instead.

Prefer returning:

- `Result`
- `Option`

instead of panicking.

---

## Error Types

Errors should be defined **within the module where they are used**.

Avoid large centralized error enums.

Example:

```rust
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum InsertError {
    #[error("duplicate vertex")]
    DuplicateVertex,
}
```

The sub‑sections below spell out the conventions that keep error values
**debuggable, composable, and stable**. They apply to every new error enum
and to edits of existing ones.

### Orthogonal variants

Every variant represents a **distinct failure mode**. Two variants must not
overlap in meaning: if a caller can't decide which one to match on, the
taxonomy is wrong.

When the same underlying condition occurs in two different contexts
(e.g. primary failure vs. failure during fallback), model it with
**separate variants that each carry the full typed context**, not with a
single variant and a free‑form `context: String` field.

Good:

```rust
pub enum DelaunayizeError {
    DelaunayRepairFailed {
        source: DelaunayRepairError,
    },
    DelaunayRepairFailedWithRebuild {
        source: DelaunayRepairError,
        rebuild_error: DelaunayTriangulationConstructionError,
    },
    DelaunayRepairFailedWithRebuildRestore {
        source: DelaunayRepairError,
        restore_error: SimplexDataRestoreError,
    },
}
```

The variants are **orthogonal**: the caller always knows whether fallback was
attempted and whether construction or payload restoration failed.

### Struct‑with‑named‑fields throughout

Prefer **struct variants with named fields** over positional (tuple) variants,
even for single‑field carriers. Named fields:

- document the semantics of each payload at the declaration site,
- keep `Display` format strings readable (`{source}`, `{rebuild_error}`),
- let downstream code pattern‑match by field name without caring about
  positional order,
- remain additive: adding a new field is a compile‑error surface that
  forces callers to consider it.

Prefer:

```rust
#[error("Invalid facet index {index} for simplex with {facet_count} facets")]
InvalidFacetIndex {
    index: u8,
    facet_count: usize,
},
```

Avoid:

```rust
#[error("Invalid facet index {0} for simplex with {1} facets")]
InvalidFacetIndex(u8, usize),
```

### Preserve typed sources — no boxing, no `dyn Error`

Source and "secondary" errors must be stored **by value as typed enums**.
Do not erase them behind dynamic error objects, `anyhow::Error`, or
`message: String` fields. The whole point of the taxonomy is that consumers
can pattern-match the full structured error, while [`Error::source`] exposes
whichever field is annotated as the primary source.

- Use `#[source]` (and `#[from]` where the conversion is unambiguous) on
  the typed field so `thiserror` wires up the source chain.
- Use `Box<T>` only when the **typed** payload would make the enum
  unbalanced in size (e.g. `NonConvergent` carries a fat diagnostics
  struct); the inner type is still fully typed.
- Never replace a typed error with a `String` just because the enum lived
  in a different crate — that erases variant and source information.

```rust
// Good: typed rebuild error preserved by value; primary source chain intact.
DelaunayRepairFailedWithRebuild {
    #[source]
    source: DelaunayRepairError,
    rebuild_error: DelaunayTriangulationConstructionError,
},
```

```rust
// Bad: stringification erases the typed variant.
DelaunayRepairFailedWithRebuild {
    source: DelaunayRepairError,
    rebuild_message: String,
},
```

### Do not stringify; carry typed context instead

Free‑form `message: String` fields are only acceptable when the context is
genuinely unstructured prose (rare). In practice, **most** "context" is
structured — indices, counts, keys, UUIDs, other enums — and belongs in
named fields of a struct variant.

Prefer:

```rust
#[error("Ridge indices ({omit_a}, {omit_b}) out of bounds for simplex {simplex_key:?} with {vertex_count} vertices")]
InvalidRidgeIndex {
    simplex_key: SimplexKey,
    omit_a: u8,
    omit_b: u8,
    vertex_count: usize,
},
```

Avoid:

```rust
#[error("Ridge indices out of bounds: {message}")]
InvalidRidgeIndex {
    message: String,
},
```

Structured payloads support:

- test assertions via `assert_eq!` / `matches!` without string parsing,
- diagnostic tools that filter or aggregate by field,
- localization and richer `Display` implementations without rewriting
  call‑sites.

### Derive `Clone, Debug, Error, PartialEq, Eq`

All error enums should derive the standard set:

```rust
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum FooError { ... }
```

- `Clone` — lets callers attach the error to multiple diagnostics paths
  and lets tests construct expected values once and compare them.
- `Debug` — required for `Error`.
- `thiserror::Error` — wires up `Display` and `source()`.
- `PartialEq, Eq` — deriveable whenever all payload types are `Eq`
  (integers, strings, UUIDs, keys, other `Eq` enums, `Arc<T>` /
  `Box<T>` where `T: Eq`). All error enums in this crate satisfy
  this today. Skip these only when a payload genuinely cannot be `Eq`
  (e.g. `f64`, `io::Error`, dynamically erased error objects) — none of
  which belong in error values anyway.
- `#[non_exhaustive]` — new variants must remain additive; downstream
  matches need a `_` arm.

Use `assert_eq!` for fixed‑shape variants in tests; prefer `matches!` for
"just check the variant" when the payload contains long free‑form strings
or nondeterministic samples.

---

## Naming and Paths

Function names should be concise but specific. Prefer short verbs and domain
terms over names that restate the module, type, or every implementation detail.

Prefer:

```rust
fn align_offsets(...)
fn validate_link(...)
fn rebuild_candidate(...)
```

Avoid:

```rust
fn align_periodic_vertex_offsets_for_source_simplex_to_target_simplex(...)
fn validate_manifold_link_consistency_for_all_ridges(...)
fn rebuild_delaunay_triangulation_candidate_after_repair_failure(...)
```

Use short, unqualified paths inside function bodies. If a function needs a type,
trait, constant, or helper from another module, import it at the top of the
module and refer to the item by its short name locally.

---

## Imports

Always import types at the top of the module rather than using fully‑qualified
paths inline. This keeps code readable and consistent.

Prefer:

```rust
use crate::core::tds::TdsError;

fn check(err: &TdsError) -> bool { ... }
```

Instead of:

```rust
fn check(err: &crate::core::tds::TdsError) -> bool { ... }
```

Group imports from the same module into a single `use` statement with braces:

```rust
use crate::core::tds::{
    SimplexKey, EntityKind, Tds, TdsError, VertexKey,
};
```

Do not add `use` statements inside function bodies just to shorten a path.
Move those imports to the top of the module. Local imports are acceptable only
when they are intentionally scoped for conditional compilation, tests, macro
expansion, or to avoid a documented name collision.

If a test module already has `use super::*;`, do not re‑import items that are
already brought into scope by the parent module's imports.

---

## Module Layout

Never use `mod.rs`.

Modules are declared from `src/lib.rs`.

Example:

```rust
pub mod core;
pub mod geometry;
pub mod algorithms;
```

Nested modules may use inline declaration:

```rust
pub mod core {
    pub mod triangulation;
    pub mod vertex;
}
```

---

## Prelude Design

Focused preludes should remain **small, orthogonal, and purpose-specific**.

A focused prelude should import only the items needed for a specific task.
Bundle only related, non-overlapping functionality in a focused prelude; do
not use one focused prelude as a compatibility bucket for adjacent workflows.
If a focused prelude has grown too broad or ambiguous, prefer fixing the
taxonomy over preserving backwards compatibility for unrelated re-exports.
Create a new focused prelude when a distinct workflow needs one.

Name exports explicitly where an implementation module meets the public API.
The `tds`, `algorithms`, `collections` and `query` preludes mirror their curated
public modules. Maintain each list at the public module and inline it in the
matching prelude so rustdoc shows the available items. Keep independently
scoped preludes selective.

The library denies `unreachable_pub` and `unnameable_types`. Use private,
`pub(super)` or `pub(crate)` visibility for internal helpers, even inside a
private module. Give types in public signatures an intentional public path.
Exercise it in a downstream test or doctest, including the relevant features.

Prefer focused preludes in doctests, integration tests, examples, and benchmarks
because they make intent visible at the import site.

Examples:

```text
delaunay::prelude
delaunay::prelude::checkpoint
delaunay::prelude::triangulation
delaunay::prelude::construction
delaunay::prelude::pachner
delaunay::prelude::insertion
delaunay::prelude::deletion
delaunay::prelude::operations
delaunay::prelude::repair
delaunay::prelude::delaunayize
delaunay::prelude::validation
delaunay::prelude::query
delaunay::prelude::algorithms
delaunay::prelude::geometry
delaunay::prelude::generators
delaunay::prelude::diagnostics
delaunay::prelude::export
delaunay::prelude::ordering
delaunay::prelude::collections
delaunay::prelude::tds
delaunay::prelude::topology::triangle_gluing
delaunay::prelude::topology::validation
delaunay::prelude::topology::spaces
```

Keep raw bistellar flip primitives out of preludes. Downstream examples should
use `delaunay::prelude::pachner` for local move workflows, the construction
prelude for `DelaunayTriangulation::insert_vertex`, and
`delaunay::prelude::deletion` when matching typed `delete_vertex` failures.
The public primitive layer remains available for expert callers through a
direct `delaunay::flips` import, but it is intentionally excluded from every
prelude. Tests, benchmarks, and primitive-layer documentation should use that
same direct import.

The root `delaunay::prelude::*` is intentionally available as the
kitchen-sink prelude for new users, quick experiments, and exploratory tests.
Avoid using it in committed examples, benchmarks, and doctests when a focused
prelude communicates the workflow more clearly.

---

## Documentation

All public items must have documentation. Public functions must include a
doctest in their documentation.

Example:

```rust
/// Inserts a vertex into the triangulation.
///
/// Returns the key of the inserted vertex.
///
/// # Examples
///
/// ```rust
/// # use delaunay::prelude::construction::{
/// #     DelaunayResult, DelaunayTriangulationBuilder, vertex,
/// # };
/// # fn main() -> DelaunayResult<()> {
/// let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
/// let mut triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
/// let key = triangulation.insert_vertex(vertex![0.25, 0.25]?)?;
/// assert!(triangulation.contains_vertex_key(key));
/// # Ok(())
/// # }
/// ```
pub fn insert_vertex(...)
```

### Private functions

Private functions must have a brief doc comment (`///`) explaining **why they
exist** — what problem they solve or what invariant they maintain. The *what*
is often clear from the signature; the *why* is not.

Prefer:

```rust
/// Aligns source-simplex periodic offsets into the target-simplex frame so
/// cross-simplex insphere predicates see consistent lifted coordinates.
fn align_periodic_offset<const D: usize>(...) -> Result<[i8; D], FlipError>
```

Use normal comments (`//`) for documentation inside function bodies or other
implementation-local notes:

```rust
fn align_periodic_offset<const D: usize>(...) -> Result<[i8; D], FlipError> {
    // Compare deltas in each coordinate so conflicting frame translations are
    // rejected before lifted coordinates are constructed.
    ...
}
```

A bare signature with no context forces readers to reverse-engineer
intent from the implementation.

After Rust changes, verify documentation builds:

```bash
just doc-check
```

or

```bash
cargo doc
```

---

## Integration Tests

Integration tests live in:

```text
tests/
```

Each integration test crate should include a crate‑level doc comment:

```rust
//! Integration tests for triangulation invariants.
```

This satisfies `clippy::missing_docs` in CI.

Fixed-bug regression integration tests belong in `tests/regressions.rs` unless
they need separate crate-level configuration, feature flags, or profile
isolation.

---

## Testing Expectations

Use `just check` during iterative review and fixes, alongside targeted tests
for changed behavior. Focused test buckets include:

```bash
just test-unit
just test-doc
just test-integration
```

For a local handoff, choose the focused validators in
[`commands.md`](../commands.md). Every initial or corrective PR push requires
the [full push gate](../commands.md#local-coderabbit-review), including `just ci`.

Property tests are preferred for geometric invariants such as:

- Euler characteristic checks
- simplex adjacency invariants
- manifold consistency

---

## Performance

For performance-sensitive Rust changes, follow the benchmark-before-and-after
workflow in [`TUNING-PERFORMANCE.md`](../TUNING-PERFORMANCE.md). Add a representative benchmark
when none exists, and cover 2D through 5D for dimension-generic hot paths
whenever feasible.

Avoid unnecessary allocations.

Prefer:

- iterators
- slices
- stack arrays `[T; D]`
- fixed‑size containers

Avoid cloning large structures unless necessary.

Repair benchmarks sometimes need topology states that ordinary construction
must reject, such as codimension-1 facets incident to more than two simplices.
Keep those states behind `#[cfg(feature = "bench")]` fixture helpers and type
the fixture errors. Do not broaden normal public constructors or treat
`TopologyGuarantee::Pseudomanifold` as an invalid-topology bypass; it still
requires facet degree 1 or 2, boundary consistency, connectedness, isolated
vertex checks, and Euler validation when Level 3 runs.

---

## External Dependencies

Dependencies should be minimal.

Before adding a dependency, consider:

1. compile time impact
2. MSRV compatibility
3. maintenance status
4. dependency tree size

---

## Toolchain and Package Boundary

`Cargo.toml` owns the MSRV, and `rust-toolchain.toml` pins local and CI Rust to
that version. Keep the toolchain profile minimal and the default component set
limited to `clippy`, `rustfmt`, `rust-src`, and `llvm-tools-preview` (for
`cargo-llvm-cov` coverage). Workflows or developers that need cross targets or
other components should install them explicitly.

Keep `trim-paths = "all"` in the development and release profiles of both the
crate and the standalone checkpoint fixture. Cargo's `*.trim-paths.json` files
map sanitized paths back to local source directories. Use them locally with
LLDB's `target.source-map` or GDB's `set substitute-path`. Exclude them from
shared artifacts. Check binaries and debug symbols separately before sharing.
On macOS, the linker can retain local object paths in debug maps even when
Rust source paths are remapped.

The explicit `Cargo.toml` package `include` list is the crates.io distribution
boundary. Keep it aligned with the public library, examples, benchmarks,
integration tests, active documentation, citation/release metadata, and assets
needed by docs.rs or published examples. Do not add CI-only tooling, Python
automation, or unrelated repository history to the crate artifact. Validate
changes to this boundary with:

```bash
just publish-check
```

---

## Formatting and Lints

Code must pass non-mutating checks:

```bash
just rust-core-check
```

Apply formatters and auto-fixes after reviewing check output:

```bash
just fix
```

CI treats warnings as errors.

### Lint Suppression

When suppressing a lint, use `#[expect(...)]` instead of `#[allow(...)]`.

`expect` causes a compiler warning if the lint is no longer triggered,
ensuring suppressions are removed when they become unnecessary.

Cargo enables Clippy's `allow_attributes_without_reason` lint to enforce
documented suppressions, including multiline attributes. Semgrep retains the
narrow ban on Clippy `allow` attributes; shared benchmark fixtures may need
documented `allow(dead_code)` because usage varies between including targets.

Always include a `reason`:

```rust
#[expect(clippy::too_many_lines, reason = "test covers multiple cases")]
fn test_large_dataset_performance() { ... }
```

---

## API Stability

The crate is intended for external use, but it is still pre-1.0.0. Intentional
breaking changes to public types, functions, and modules are acceptable when
they improve correctness, invariants, orthogonality, or the constructor taxonomy
described above.

Do not preserve stale public APIs by adding deprecated compatibility aliases,
compatibility re-exports, or shim functions. Prefer a clean public surface with
clear migration guidance in docs and changelog material. For example,
`GlobalTopology::model` is crate-private behavior-model plumbing, and raw
toroidal input is parsed through public domain constructors such as
`ToroidalDomain::try_new` and `GlobalTopology::try_toroidal`; do not reintroduce
a public `ToroidalModel::try_new` alias.

---

## Logging and Diagnostics

Keep library diagnostics observational. With fixed inputs and policy, changes
to the subscriber, filter or build profile must preserve the algorithm, predicate
calls, validation coverage, typed failures, rollback and final state. Select
retries, global rebuilds and validation strength through explicit policy.
A debug build may add events. It must preserve the release failure path.

- Emit facts already known at the decision. Use stable `tracing` targets,
  structured fields and an operation span or identifier. Applications and
  harnesses own subscribers, filters, destinations and `RUST_LOG`.
- Keep errors useful with no subscriber. Preserve the original keys, witnesses
  and typed source chain through conversions. Carry actionable coordinates in
  the error when appropriate. At DEBUG record the decision, category and keys.
  Check `Display`, derived `Debug`, spans and nested sources for accidental
  geometry. Reserve bounded geometry for TRACE. Exclude sensitive inputs.
- Put fallible comparisons, exhaustive scans and replays behind explicit
  queries or reports. For example, callers can request a conflict comparison
  with `ConflictRegion::number_of_missed_simplices`. A filter must never
  perform extra kernel calls. Reuse the original witness in a report and
  distinguish an incomplete probe from agreement or an operation failure.
  Preserve periodic face identity and the lattice image that witnessed a
  violation. A quotient vertex key alone cannot identify either one.
- Defer expensive fields until formatting. Cached callsite interest can
  evaluate macro arguments on an unobserved thread. Memoize each value per
  event so multiple recording layers share the work. For separate event
  preparation, match the actual target, level, kind and fields, including
  `message`, with `tracing::event_enabled!` or `tracing::span_enabled!`.
  Check feature unification and any `log` fallback before relying on a guard.
- Bound both event counts and entries per event. Report totals, omissions
  or truncation. Keep algorithm inputs intact. Spend a sample only for an
  eligible event and carry the remaining budget through all phases of its
  operation, including postcondition verification. Treat counts from a
  capped traversal as lower bounds when testing a sample threshold.
- Keep telemetry local unless the caller explicitly shares it. Document
  reset, overflow, nesting, worker ownership and unwind behavior. Skip
  clocks and expensive snapshots when collection is disabled. Account for
  failures and early returns when timing is requested. Update the
  [target reference](../debug_env_vars.md) when a control changes.

For a field that multiple subscribers may format, borrow the input and
defer the collection until the first formatting request.

```rust
use std::cell::LazyCell;
use std::fmt::{self, Debug};

fn deferred_debug<T: Debug>(collect: impl FnOnce() -> T) -> impl Debug {
    let value = LazyCell::new(collect);
    fmt::from_fn(move |formatter| Debug::fmt(&*value, formatter))
}
```

### Tests and Benchmarks

- Compare OFF, DEBUG and TRACE with the same successful and failing fixtures.
  Count ordinary work and payload construction separately. Check exact errors,
  witnesses, adjacency and rollback. Overlap callers with different filters,
  exercise multiple recording layers, and verify restoration after unwind.
  Test retired environment switches in subprocesses.
- Use the `diagnostics` feature for optional reports. Keep failure evidence
  in assertions even when all events are filtered.
- Scope `bench-logging` subscribers to setup. Drop them before timing or
  counting allocations, including library work inside measured closures.
  The shared fatal adapter must still print the underlying error with
  `eprintln!` without a subscriber or with `RUST_LOG=off`.

---

## Preferred Patch Style

When modifying Rust code:

- make **small focused changes**
- avoid large refactors
- maintain existing naming conventions
- preserve module boundaries
