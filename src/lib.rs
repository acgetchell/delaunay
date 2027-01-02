#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(any(doc, doctest), doc = include_str!("../README.md"))]

//! ---
//! # Documentation map
//!
//! The README above is included verbatim and serves as the **user-facing introduction** to the
//! crate (overview, features, and quick-start examples).
//!
//! Everything below this line specifies the **semantic and correctness contract** of the
//! `delaunay` crate and is intended for users who need stronger guarantees, deeper understanding
//! of invariants, or who are extending the implementation.
//!
//! This crate’s documentation is intentionally layered by audience and intent:
//!
//! - **README.md** (included above):
//!   User-facing overview, feature list, and quick-start examples.
//!
//! - **Crate-level documentation (`lib.rs`)** (this document):
//!   The programming contract of the library: what invariants are enforced, when validation runs,
//!   and what errors mean.
//!
//!   In particular, this document covers:
//!   - The validation hierarchy and invariant stack (Levels 1–5)
//!   - Topological guarantees ([`TopologyGuarantee`]) and insertion-time validation policy ([`ValidationPolicy`])
//!   - High-level error semantics and programming contract (transactional operations, duplicate rejection)
//!
//! - **[Scientific basis](https://github.com/acgetchell/delaunay/blob/main/docs/scientific_basis.md)**:
//!   API selection, geometric scope, shared assumptions, and method summaries
//!   linked to the detailed contracts and bibliography.
//!
//! - **[`docs/USING_TRIANGULATIONS.md`](https://github.com/acgetchell/delaunay/blob/main/docs/USING_TRIANGULATIONS.md)**:
//!   Task-oriented, end-to-end usage recipes (Builder API, Edit API, validation,
//!   repairs, diagnostics, and statistics).
//!
//! - **[Construction and validation](https://github.com/acgetchell/delaunay/blob/main/docs/construction_and_validation.md)**:
//!   Construction vocabulary, proof-bearing promotion boundaries, formal
//!   definitions of validation Levels 1–5, their costs, and guidance on when
//!   each level should be applied.
//!
//! - **[Diagnostics](https://github.com/acgetchell/delaunay/blob/main/docs/diagnostics.md)**:
//!   Opt-in diagnostic helpers, structured reports, tracing targets, and guidance for
//!   producing useful failure reports without expanding the default API surface.
//!
//! - **[Invariants](https://github.com/acgetchell/delaunay/blob/main/docs/invariants.md)**:
//!   Deeper theoretical discussion of topological and geometric invariants
//!   (PL-manifold conditions, ridge/vertex links, ordering heuristics, and
//!   convergence assumptions), plus algorithmic background and limitations.
//!
//! ## Which import do I need?
//!
//! The crate provides several focused prelude modules.  Pick the one that
//! matches your task:
//!
//! | Task | Import |
//! |---|---|
//! | Construct/configure a Delaunay triangulation | [`use delaunay::prelude::construction::*`](crate::prelude::construction) |
//! | Decode, migrate, inspect, or verify versioned checkpoints | [`use delaunay::prelude::checkpoint::*`](crate::prelude::checkpoint) |
//! | Build/validate/repair generic triangulations | [`use delaunay::prelude::triangulation::*`](crate::prelude::triangulation) |
//! | Incremental insertion diagnostics and result types | [`use delaunay::prelude::insertion::*`](crate::prelude::insertion) |
//! | Post-construction vertex deletion errors and keys | [`use delaunay::prelude::deletion::*`](crate::prelude::deletion) |
//! | Topological operation outcomes, repair decisions, and telemetry | [`use delaunay::prelude::operations::*`](crate::prelude::operations) |
//! | Read-only queries, traversal, ridge views, simplex barycenters, convex hull | [`use delaunay::prelude::query::*`](crate::prelude::query) |
//! | Point location and conflict-region algorithms | [`use delaunay::prelude::algorithms::*`](crate::prelude::algorithms) |
//! | Geometry helpers, simplex realizations, coordinate ranges, predicates, points | [`use delaunay::prelude::geometry::*`](crate::prelude::geometry) |
//! | Random points / triangulations for examples and tests | [`use delaunay::prelude::generators::*`](crate::prelude::generators) |
//! | Hilbert ordering and quantization utilities | [`use delaunay::prelude::ordering::*`](crate::prelude::ordering) |
//! | Unified Pachner move workflow | [`use delaunay::prelude::pachner::*`](crate::prelude::pachner) |
//! | Delaunay repair, policies (`DelaunayRepairPolicy`), and flip-based Level 5 validation | [`use delaunay::prelude::repair::*`](crate::prelude::repair) |
//! | Levels 1–4 to Level 5 Delaunay conversion | [`use delaunay::prelude::delaunayize::*`](crate::prelude::delaunayize) |
//! | Construction telemetry diagnostics | [`use delaunay::prelude::diagnostics::*`](crate::prelude::diagnostics) |
//! | Export stable mesh and visualization primitives | [`use delaunay::prelude::export::*`](crate::prelude::export) |
//! | Validation policies, errors, reports, PL-manifold link errors, and Level 5 diagnostics | [`use delaunay::prelude::validation::*`](crate::prelude::validation) |
//! | Topology validation, Euler characteristic, ridge queries | [`use delaunay::prelude::topology::validation::*`](crate::prelude::topology::validation) |
//! | Construct, edit, or inspect [intrinsic 2D surfaces](topology::triangle_gluing) | [`use delaunay::prelude::topology::triangle_gluing::*`](crate::prelude::topology::triangle_gluing) |
//! | Topological spaces, topology traits, spherical point/metric backends, lifted toroidal IDs | [`use delaunay::prelude::topology::spaces::*`](crate::prelude::topology::spaces) |
//! | Construct, stage, inspect, or validate low-level TDS values | [`use delaunay::prelude::tds::*`](crate::prelude::tds) |
//! | Collection types (`FastHashMap`, etc.) | [`use delaunay::prelude::collections::*`](crate::prelude::collections) |
//! | Broad convenience import for exploratory code | [`use delaunay::prelude::*`](crate::prelude) |
//!
//! ## Cargo features
//!
//! The default build enables no optional features. Construction, structured
//! validation reports and the [focused preludes](crate::prelude) are available
//! without extra flags.
//!
//! - `diagnostics` adds helpers for logging Level 5 violations and inspecting
//!   conflict searches. See the [diagnostics prelude](crate::prelude::diagnostics).
//! - `count-calls` records operation counts on each thread for profiling.
//! - `count-allocations` enables allocation measurement and installs a process-wide
//!   global allocator. Applications that define their own allocator cannot enable it.
//! - `cli` builds the artifact and diagnostic command-line tools.
//! - `bench` exposes internal benchmark fixtures. `bench-logging` adds benchmark
//!   logging. `slow-tests` includes longer correctness tests.
//!
//! ## Public low-level namespace policy
//!
//! High-level Delaunay APIs are available directly from the crate root and
//! focused root modules: [`DelaunayTriangulation`], [`DelaunayTriangulationBuilder`],
//! [`construction`], [`flips`],
//! [`repair`], [`validation`], and
//! [`delaunayize`].  The nested `delaunay::delaunay::*`
//! facade is intentionally not part of the public API; use the crate root or a
//! focused prelude instead.
//!
//! ```compile_fail
//! use delaunay::delaunay::DelaunayTriangulation;
//! ```
//!
//! The low-level implementation namespace is private. The public low-level
//! surface is exposed through curated modules:
//! [`tds`], [`collections`],
//! [`algorithms`], and [`query`], plus the
//! matching focused preludes. These names describe the data structures and
//! workflows users compose without colliding with Rust's standard `core`
//! vocabulary.
//!
//! Prefer these curated modules and focused preludes in examples, doctests,
//! benchmarks, and downstream-style integration tests. High-level Delaunay
//! construction remains outside the low-level TDS/query surface.
//!
//! ## Thread safety and execution
//!
//! Library operations are synchronous: the crate does not spawn workers or
//! require an async runtime. Moving CPU-intensive work off an async executor is
//! the caller's responsibility; dropping an external task handle does not cancel
//! an already-running synchronous operation.
//!
//! Owners and borrowed views follow Rust's automatic `Send`/`Sync` rules for
//! their stored payloads and kernels. Immutable queries may share an owner when
//! those types are `Sync`; mutation still requires exclusive access. Use scoped
//! threads for borrowed work rather than imposing unnecessary `'static` bounds.
//! Generation counters are invalidation tags, not locks or publication barriers.
//!
//! [`diagnostics::DuplicateDetectionCollector`] records checks within a scope
//! on the current thread. Install a clone on each participating worker to share
//! coherent snapshots. Each [`diagnostics::TraceOptions::scope`] has independent
//! sampling budgets and restores the enclosing scope on return or unwind.
//!
//! ## Examples (contract-oriented)
//!
//! ### Validation hierarchy (Levels 1–5)
//!
//! ```rust
//! use delaunay::prelude::construction::{
//!     DelaunayResult, DelaunayTriangulationBuilder, vertex,
//! };
//!
//! # fn main() -> DelaunayResult<()> {
//! let vertices = vec![
//!     vertex![0.0, 0.0, 0.0]?,
//!     vertex![1.0, 0.0, 0.0]?,
//!     vertex![0.0, 1.0, 0.0]?,
//!     vertex![0.0, 0.0, 1.0]?,
//! ];
//! let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
//!
//! // Levels 1–2: Element Validity + Combinatorial Consistency
//! assert!(dt.validate_structure().is_ok());
//!
//! // Levels 1–3: + Intrinsic PL Topology
//! assert!(dt.as_triangulation().validate().is_ok());
//!
//! // Levels 1–4: elements + combinatorics + topology + realization validity
//! assert!(dt.as_triangulation().validate_realization().is_ok());
//!
//! // Level 5 only: Geometric Predicates (Delaunay today; assumes Levels 1–4)
//! assert!(dt.is_valid_delaunay().is_ok());
//!
//! // Levels 1–5: full cumulative validation
//! assert!(dt.validate().is_ok());
//! # Ok(())
//! # }
//! ```
//!
//! ### Topology guarantees and insertion-time validation (`TopologyGuarantee`, `ValidationPolicy`)
//!
//! ```rust
//! use delaunay::prelude::construction::{
//!     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee, vertex,
//! };
//! use delaunay::prelude::validation::ValidationPolicy;
//!
//! # fn main() -> DelaunayResult<()> {
//! let vertices = vec![
//!     vertex![0.0, 0.0, 0.0]?,
//!     vertex![1.0, 0.0, 0.0]?,
//!     vertex![0.0, 1.0, 0.0]?,
//!     vertex![0.0, 0.0, 1.0]?,
//! ];
//! let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
//!
//! assert_eq!(dt.topology_guarantee(), TopologyGuarantee::PLManifold);
//! assert_eq!(dt.validation_policy(), ValidationPolicy::ExplicitOnly);
//!
//! dt.try_set_topology_guarantee(TopologyGuarantee::Pseudomanifold)?;
//! dt.try_set_validation_policy(ValidationPolicy::Always)?;
//!
//! assert_eq!(dt.topology_guarantee(), TopologyGuarantee::Pseudomanifold);
//! assert_eq!(dt.validation_policy(), ValidationPolicy::Always);
//! # Ok(())
//! # }
//! ```
//!
//! ### Transactional operations and duplicate rejection
//!
//! ```rust
//! use delaunay::prelude::construction::{
//!     DelaunayResult, DelaunayTriangulationBuilder, vertex,
//! };
//! use delaunay::prelude::insertion::InsertionError;
//!
//! # fn main() -> DelaunayResult<()> {
//! let vertices = vec![
//!     vertex![0.0, 0.0]?,
//!     vertex![1.0, 0.0]?,
//!     vertex![0.0, 1.0]?,
//! ];
//! let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
//!
//! let before_vertices = dt.number_of_vertices();
//! let before_simplices = dt.number_of_simplices();
//!
//! // Duplicate coordinates are rejected.
//! let result = dt.insert_vertex(vertex![0.0, 0.0]?);
//! std::assert_matches!(result, Err(InsertionError::DuplicateCoordinates { .. }));
//!
//! // On error, the triangulation is unchanged.
//! assert_eq!(dt.number_of_vertices(), before_vertices);
//! assert_eq!(dt.number_of_simplices(), before_simplices);
//! # Ok(())
//! # }
//! ```
//!
//! # Triangulation invariants and validation hierarchy
//!
//! The crate is organized as a small **validation stack**, where each layer adds additional
//! invariants on top of the preceding one:
//!
//! - [`Vertex`](crate::tds::Vertex) and [`Simplex`](crate::tds::Simplex) provide
//!   **element validity** checks.
//!   Level 1 (elements) validation checks invariants such as:
//!   - **Vertex coordinates** – finite (no NaN/∞) and UUID is non-nil.
//!   - **Simplex shape** – exactly D+1 distinct keys, or distinct (key, lattice offset)
//!     pairs for periodic simplices, a valid UUID, and D+1 neighbor slots when present.
//!
//!   These checks are surfaced via [`Vertex::is_valid`](crate::tds::Vertex::is_valid),
//!   [`Vertex::vertex_report`](crate::tds::Vertex::vertex_report),
//!   [`Simplex::is_valid`](crate::tds::Simplex::is_valid), and
//!   [`Simplex::simplex_report`](crate::tds::Simplex::simplex_report), and are automatically run by
//!   [`Tds::validate`](crate::tds::Tds::validate) (Levels 1–2).
//!
//! - [`Tds`](crate::tds::Tds) (Triangulation Data Structure)
//!   stores the **combinatorial** representation.
//!   Level 2 (Combinatorial Consistency) validation checks invariants such as:
//!   - **Vertex mappings** – every vertex UUID has a corresponding key and vice versa.
//!   - **Simplex mappings** – every simplex UUID has a corresponding key and vice versa.
//!   - **No duplicate simplices** – compare vertex sets by UUID. In a periodic quotient,
//!     compare lifted UUIDs and offsets modulo a common lattice translation.
//!   - **Facet incidence** – each facet is one-sided or two-sided; topology
//!     metadata decides whether a one-sided facet is semantic boundary.
//!   - **Neighbor consistency** – neighbor relationships are mutual and reference a shared facet.
//!
//!   These checks are surfaced via [`Tds::is_valid`](crate::tds::Tds::is_valid)
//!   (structural only) and [`Tds::validate`](crate::tds::Tds::validate)
//!   (Levels 1–2, elements + combinatorics). For cumulative diagnostics across the full stack,
//!   use [`DelaunayTriangulation::validation_report`](crate::DelaunayTriangulation::validation_report).
//!
//! - [`Triangulation`] builds on the TDS and validates
//!   **intrinsic PL topology**.
//!   Level 3 (Intrinsic PL Topology) validation is performed by
//!   [`Triangulation::is_valid_topology`](crate::Triangulation::is_valid_topology) (Level 3 only) and
//!   [`Triangulation::validate`](crate::Triangulation::validate) (Levels 1–3), which:
//!   - Strengthens facet incidence to the **manifold facet property**:
//!     one-sided facets are valid only when the declared topology admits
//!     boundary; two-sided facets are interior.
//!   - Checks the **Euler characteristic** of the triangulation (using the topology module).
//!
//! - [`Triangulation`] also validates the **realization validity** of the abstract
//!   complex in the active ambient model. Level 4 validation is performed by
//!   [`Triangulation::is_valid_realization`](crate::Triangulation::is_valid_realization) (Level 4 only) and
//!   [`Triangulation::validate_realization`](crate::Triangulation::validate_realization) (Levels 1–4).
//!   Euclidean topology is checked directly in its ambient chart; toroidal
//!   topology is checked in periodic covering-space charts.
//!
//! - [`DelaunayTriangulation`] builds on `Triangulation` and validates the
//!   implemented **geometric predicate** family for Delaunay triangulations.
//!   Level 5 (Geometric Predicates) validation is performed by
//!   [`DelaunayTriangulation::is_valid_delaunay`](crate::DelaunayTriangulation::is_valid_delaunay) (Level 5 only) and
//!   [`DelaunayTriangulation::validate`](crate::DelaunayTriangulation::validate) (Levels 1–5).
//!   Delaunay-returning builder terminals always run final Level 5 validation.
//!   To preserve exact degenerate or externally constrained Levels 1–4
//!   connectivity, use a `build_triangulation*` terminal; those terminals
//!   disable Level 5 repair and certification automatically.
//!   Incremental insertion can run global Level 5 checks according to
//!   [`DelaunayCheckPolicy`]. If robust
//!   fallback and repair cannot certify a checked result, the operation returns a
//!   typed error rather than silently accepting a known violation.
//!
//! ## Recoverable proof refinement
//!
//! The proof owners compose in one direction:
//! [`Tds`](crate::tds::Tds) (Levels 1–2) → [`Triangulation`] (Levels 1–4) →
//! [`DelaunayTriangulation`] (Levels 1–5). Consuming promotion constructors
//! check only the invariant layers missing from their input type. If a promotion
//! fails, [`RefinementError`] retains the unchanged lower-layer owner together
//! with the typed rejection reason. Each proof boundary has one fluent builder,
//! so the owner returned on failure identifies the failed stage directly.
//!
//! Strict promotions move canonical storage without cloning it. Repair mode on
//! [`DelaunayRefinementBuilder`] keeps one touched-record rollback journal open
//! through flips, orientation normalization, and final Level 5 certification;
//! any failure restores and returns the original Levels 1–4 triangulation.
//!
//! ## Validation
//!
//! The crate exposes five validation levels
//! (Element Validity → Combinatorial Consistency → Intrinsic PL Topology →
//! Valid Realization → Geometric Predicates). The
//! canonical guide (when to use each level, complexity, examples, troubleshooting) lives in
//! `docs/construction_and_validation.md`:
//! <https://github.com/acgetchell/delaunay/blob/main/docs/construction_and_validation.md>
//!
//! In brief:
//! - Level 1 (elements / `Vertex` + `Simplex`): `Vertex::is_valid()` /
//!   `Simplex::is_valid()` for fast checks, or `vertex_report()` /
//!   `simplex_report()` for element-local diagnostics.
//! - Level 2 (Combinatorial Consistency / `Tds`): `dt.is_valid_structure()` for a quick check, or
//!   `dt.validate_structure()` for Levels 1–2.
//! - Level 3 (Intrinsic PL Topology / `Triangulation`):
//!   `dt.as_triangulation().is_valid_topology()` for topology-only checks, or
//!   `dt.as_triangulation().validate()` for Levels 1–3.
//! - Level 4 (Valid Realization / `Triangulation`): `dt.as_triangulation().validate_realization()`
//!   for cumulative realized-geometry checks, or `dt.as_triangulation().realization_report()` for layer-local diagnostics.
//! - Level 5 (Geometric Predicates / `DelaunayTriangulation`): `dt.is_valid_delaunay()` for the
//!   implemented Delaunay predicate family, or `dt.delaunay_report()` for layer-local diagnostics.
//! - Cumulative Delaunay validation: `dt.validate()` for Levels 1–5, or
//!   `dt.validation_report()` for full diagnostics.
//!
//! ### Automatic Levels 1–4 validation during insertion (`ValidationPolicy`)
//!
//! In addition to explicit validation calls, post-construction insertion through
//! [`DelaunayTriangulation::insert_vertex`] can run an automatic **global
//! Levels 1–4** validation pass, controlled by
//! [`ValidationPolicy`].
//! [`DelaunayIncrementalBuilder`] carries the same policy across its first
//! publication boundary and later insertions into its private proof-bearing
//! owner; its pre-publication bootstrap remains a construction workflow.
//!
//! The initial policy is derived from the active topology guarantee. The default
//! [`TopologyGuarantee::PLManifold`]
//! uses [`ValidationPolicy::ExplicitOnly`]:
//! mandatory changed-scope topology and realization checks still run during insertion, while automatic
//! full-complex validation is a caller-owned explicit checkpoint.
//!
//! This automatic pass runs cumulative Levels 1–3 and a full Level 4 realization scan. It does
//! **not** run Level 5 geometric-predicate validation.
//!
//! ```rust
//! use delaunay::prelude::construction::{
//!     DelaunayResult, DelaunayTriangulationBuilder, vertex,
//! };
//! use delaunay::prelude::validation::ValidationPolicy;
//!
//! # fn main() -> DelaunayResult<()> {
//! let vertices = vec![
//!     vertex![0.0, 0.0, 0.0]?,
//!     vertex![1.0, 0.0, 0.0]?,
//!     vertex![0.0, 1.0, 0.0]?,
//!     vertex![0.0, 0.0, 1.0]?,
//! ];
//! let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
//!
//! // Caller-owned validation mode: keep mandatory topology checks, but run full
//! // Level 3 validation only through explicit validation calls.
//! dt.try_set_validation_policy(ValidationPolicy::ExplicitOnly)?;
//!
//! // Do incremental work...
//! dt.insert_vertex(vertex![0.2, 0.2, 0.2]?)?;
//!
//! // ...then explicitly validate the Intrinsic PL Topology layer when you need a certificate.
//! assert!(dt.as_triangulation().validate().is_ok());
//! # Ok(())
//! # }
//! ```
//!
//! ### Choosing Level 3 Intrinsic PL Topology guarantee (`TopologyGuarantee`)
//!
//! This section specifies *what* invariants are enforced. The formal topological
//! definitions and rationale live in `docs/invariants.md`.
//!
//! Level 3 Intrinsic PL Topology validation is parameterized by
//! [`TopologyGuarantee`]. This is separate from
//! `ValidationPolicy`: it controls *what* invariants Level 3 enforces, not *when* automatic
//! validation runs.
//!
//! - [`TopologyGuarantee::PLManifold`]
//!   (default): enforces manifold facet degree, boundary closure, connectedness, Euler characteristic,
//!   and link-based manifold conditions. Mutation paths preserve scoped postconditions, and full
//!   Level 3 audits always include ridge- and vertex-link validation.
//!
//!   The formal topological definitions, link conditions, and rationale for this validation strategy
//!   are documented in `docs/invariants.md`.
//! - [`TopologyGuarantee::Pseudomanifold`]:
//!   skips vertex-link validation (may be faster), but bistellar flip convergence is not guaranteed and
//!   you may want to validate the Delaunay property explicitly for near-degenerate inputs.
//!
//! Select full-audit cadence independently with [`ValidationPolicy`]. For example,
//! [`ValidationPolicy::Always`] runs the complete global audit after every insertion.
//!
//! ```rust
//! use delaunay::prelude::construction::{
//!     DelaunayResult, DelaunayTriangulationBuilder, vertex,
//! };
//!
//! # fn main() -> DelaunayResult<()> {
//! let vertices = vec![
//!     vertex![0.0, 0.0, 0.0]?,
//!     vertex![1.0, 0.0, 0.0]?,
//!     vertex![0.0, 1.0, 0.0]?,
//!     vertex![0.0, 0.0, 1.0]?,
//! ];
//! let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
//!
//! // The focused check can repeat just the PL vertex-link condition.
//! assert!(dt.as_triangulation().validate_vertex_links().is_ok());
//! # Ok(())
//! # }
//! ```
//!
//! ```rust
//! use delaunay::prelude::construction::{
//!     DelaunayResult, DelaunayTriangulationBuilder, vertex,
//! };
//!
//! # fn main() -> DelaunayResult<()> {
//! let vertices = vec![
//!     vertex![0.0, 0.0, 0.0]?,
//!     vertex![1.0, 0.0, 0.0]?,
//!     vertex![0.0, 1.0, 0.0]?,
//!     vertex![0.0, 0.0, 1.0]?,
//! ];
//! let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;
//!
//! // `validate()` returns the first violation; `validation_report()` is intended for
//! // debugging/telemetry where you want the full set of violated invariants.
//! assert!(dt.validation_report().is_ok());
//! # Ok(())
//! # }
//! ```
//!
//! ### Coordinate scalar policy
//!
//! The default supported coordinate input type is `f64`, matching the crate's
//! current linear algebra backend and geometric-primitive correctness
//! guarantees. Exact arithmetic is already used internally for robust predicate
//! fallbacks, and exact coordinate input may be supported explicitly in the
//! future.
//!
//! # Programming contract (high-level)
//!
//! - **Transactional mutations**: Construction and incremental operations are designed to be
//!   all-or-nothing. If an operation returns `Err(_)`, the triangulation is rolled back to its
//!   previous state.
//! - **Duplicate detection**: Strict incremental insertion reports
//!   [`InsertionError::DuplicateCoordinates`] for near duplicates under a scale-aware
//!   tolerance and [`InsertionError::DuplicateUuid`] for repeated vertex IDs.
//!   Best-effort insertion and batch construction can skip inputs. Batch preprocessing
//!   can also deduplicate coordinates. Compare input and output IDs when every
//!   vertex and payload must be retained.
//! - **Explicit verification**: Use `dt.validate()` for cumulative verification (Levels 1–5), or
//!   `dt.is_valid_delaunay()` for Level 5 only.

// Forbid unsafe code throughout the entire crate
#![forbid(unsafe_code)]
#![deny(unnameable_types, unreachable_pub)]
#![expect(
    clippy::redundant_pub_crate,
    reason = "unreachable_pub requires explicit crate visibility even inside private modules"
)]

// Some probes have to run before we know which outcome to report. Check each
// possible event separately so a field filter can select just one outcome.
macro_rules! diagnostic_events_enabled {
    ($target:literal, $level:expr, $([$($field:ident),* $(,)?]),+ $(,)?) => {
        $(tracing::event_enabled!(target: $target, $level, message $(, $field)*))||+
    };
}

/// Internal low-level triangulation data structures and algorithms.
///
/// This module backs the curated public low-level modules. It includes
/// [`Tds`](crate::tds::Tds), [`Simplex`](crate::tds::Simplex),
/// [`FacetView`](crate::tds::FacetView),
/// [`Vertex`](crate::tds::Vertex), the generic
/// [`Triangulation`] wrapper, and
/// algorithm building blocks used by the crate.
///
/// Public docs, examples, benchmarks, and downstream-style tests should prefer
/// the curated public modules and focused preludes:
///
/// - [`crate::tds`] / [`crate::prelude::tds`] for TDS simplices, facets, keys,
///   validation reports, and helpers.
/// - [`crate::collections`] / [`crate::prelude::collections`] for public
///   collection aliases and small buffers.
/// - [`crate::algorithms`] / [`crate::prelude::algorithms`] for point-location
///   and conflict-region algorithms.
/// - [`crate::query`] / [`crate::prelude::query`] for read-only traversal,
///   adjacency, convex hull, and set-comparison helpers.
///
/// High-level Delaunay construction and builder APIs live at the crate root
/// and under the focused Delaunay-facing preludes, not under `core`.
mod core {
    #[cfg(test)]
    pub(crate) mod test_support {
        use crate::core::collections::SimplexVertexKeyBuffer;
        use crate::core::simplex::Simplex;
        use crate::core::tds::{SimplexKey, Tds, TdsBuilder, VertexKey};
        use crate::core::vertex::Vertex;
        use crate::geometry::kernel::Kernel;
        use crate::geometry::point::Point;
        use crate::geometry::traits::coordinate::CoordinateConversionError;
        use crate::vertex;
        use std::iter::once;
        use uuid::Uuid;

        /// Simulates a custom kernel returning a value outside the three legal signs.
        #[derive(Clone)]
        pub(crate) struct InvalidSignKernel(pub(crate) i32);

        impl<const D: usize> Kernel<D> for InvalidSignKernel {
            type Scalar = f64;

            fn orientation(&self, _: &[Point<D>]) -> Result<i32, CoordinateConversionError> {
                Ok(self.0)
            }

            fn in_sphere(
                &self,
                _: &[Point<D>],
                _: &Point<D>,
            ) -> Result<i32, CoordinateConversionError> {
                Ok(self.0)
            }
        }

        #[derive(Debug, Clone, PartialEq, Eq)]
        pub(crate) struct TopologySnapshot {
            pub(crate) vertices: Vec<Uuid>,
            pub(crate) simplex_vertices: Vec<Vec<Uuid>>,
            pub(crate) simplex_neighbors: Vec<Vec<Option<Uuid>>>,
        }

        /// One axis of the standard basis, also used by higher-dimensional flip stars.
        pub(crate) fn unit_vector<const D: usize>(axis: usize) -> [f64; D] {
            let mut coords = [0.0; D];
            coords[axis] = 1.0;
            coords
        }

        /// The first slot is the origin and the remaining slots follow axis order.
        fn basis_vertices<const D: usize>() -> impl Iterator<Item = Vertex<(), D>> {
            once([0.0; D])
                .chain((0..D).map(unit_vector::<D>))
                .map(|coords| vertex!(coords).expect("finite standard simplex vertex"))
        }

        /// Give dimension-generic tests the same nondegenerate simplex in basis order.
        pub(crate) fn standard_simplex_vertices<const D: usize>() -> Vec<Vertex<(), D>> {
            basis_vertices().collect()
        }

        /// Use distinct collinear sites for combinatorial periodic-offset fixtures.
        pub(crate) fn insert_axis_vertices<const D: usize>(
            tds: &mut Tds<(), (), D>,
            count: usize,
        ) -> Vec<VertexKey> {
            (0..count)
                .map(|index| {
                    let mut coords = [0.0; D];
                    coords[0] =
                        f64::from(u32::try_from(index).expect("test vertex index fits in u32"));
                    tds.insert_vertex_with_mapping(vertex!(coords).expect("finite coordinates"))
                        .expect("generated vertex should insert")
                })
                .collect()
        }

        /// Insert vertices only so callers can deliberately choose the incident simplices.
        pub(crate) fn insert_standard_simplex_vertices<const D: usize>(
            tds: &mut Tds<(), (), D>,
        ) -> Vec<VertexKey> {
            basis_vertices()
                .map(|vertex| {
                    tds.insert_vertex_with_mapping(vertex)
                        .expect("distinct simplex vertex")
                })
                .collect()
        }

        /// Insert the three standard 2D sites without creating a simplex.
        pub(crate) fn tds_with_triangle_vertices() -> (Tds<(), (), 2>, [VertexKey; 3]) {
            let mut tds = Tds::empty();
            let keys = insert_standard_simplex_vertices(&mut tds)
                .try_into()
                .expect("the standard triangle has three vertices");
            (tds, keys)
        }

        /// Row-major unit square, with the same first three sites as the standard triangle.
        pub(crate) fn tds_with_square_vertices() -> (Tds<(), (), 2>, [VertexKey; 4]) {
            let (mut tds, [a, b, c]) = tds_with_triangle_vertices();
            let d = tds
                .insert_vertex_with_mapping(vertex!([1.0, 1.0]).expect("finite square vertex"))
                .expect("distinct square vertex");
            (tds, [a, b, c, d])
        }

        /// Keep neighbor slots unassigned for tests of raw storage transitions.
        pub(crate) fn triangle_tds() -> (Tds<(), (), 2>, [VertexKey; 3], SimplexKey) {
            let (mut tds, keys) = tds_with_triangle_vertices();
            let simplex = Simplex::try_new(SimplexVertexKeyBuffer::from_iter(keys))
                .expect("distinct triangle vertices");
            let key = tds
                .insert_simplex_with_mapping(simplex)
                .expect("single triangle");
            (tds, keys, key)
        }

        /// Fixtures with simplex payloads must choose the builder's output type explicitly.
        pub(crate) fn tds_from_specs_with_data<U: Clone, V, const D: usize>(
            vertices: &[Vertex<U, D>],
            simplices: &[Vec<usize>],
        ) -> Tds<U, V, D> {
            TdsBuilder::new(vertices, simplices)
                .simplex_data_type::<V>()
                .build()
                .expect("shared TDS fixture should be valid")
        }

        pub(crate) fn tds_from_specs<U: Clone, const D: usize>(
            vertices: &[Vertex<U, D>],
            simplices: &[Vec<usize>],
        ) -> Tds<U, (), D> {
            tds_from_specs_with_data(vertices, simplices)
        }

        /// Preserve vertex payloads when testing a single simplex with a custom data type.
        pub(crate) fn single_simplex_tds_with_data<U: Clone, V, const D: usize>(
            vertices: &[Vertex<U, D>],
        ) -> Tds<U, V, D> {
            tds_from_specs_with_data(vertices, &[(0..vertices.len()).collect()])
        }

        pub(crate) fn single_simplex_tds<U: Clone, const D: usize>(
            vertices: &[Vertex<U, D>],
        ) -> Tds<U, (), D> {
            single_simplex_tds_with_data(vertices)
        }

        /// Two tetrahedron boundaries share just one vertex. Each edge has
        /// degree two, but the shared vertex link consists of disjoint cycles.
        /// Leave neighbors unwired for callers testing raw local incidence.
        pub(crate) fn build_wedge_two_s2_complexes_share_vertex_tds()
        -> (Tds<(), (), 2>, VertexKey, SimplexKey, SimplexKey) {
            /// Keep the UUID index complete as the two shells acquire distinct vertices.
            fn insert_vertex(tds: &mut Tds<(), (), 2>, point: [f64; 2]) -> VertexKey {
                tds.insert_vertex_with_mapping(vertex!(point).expect("finite wedge coordinates"))
                    .expect("distinct wedge vertex")
            }

            /// Build one closed shell incident to the shared vertex without joining the two
            /// vertex links.
            fn add_shell(
                tds: &mut Tds<(), (), 2>,
                shared: VertexKey,
                coords: [[f64; 2]; 3],
            ) -> (SimplexKey, SimplexKey) {
                let [a, b, c] = coords.map(|point| insert_vertex(tds, point));
                let [incident, _, _, opposite] =
                    [[shared, a, b], [shared, a, c], [shared, b, c], [a, b, c]].map(|vertices| {
                        let simplex = Simplex::try_new_with_data(vertices, None)
                            .expect("three distinct vertices per wedge triangle");
                        tds.insert_simplex_with_mapping(simplex)
                            .expect("distinct wedge triangle")
                    });
                (incident, opposite)
            }

            let mut tds = Tds::empty();
            let shared = insert_vertex(&mut tds, [0.0, 0.0]);
            let (incident, opposite) =
                add_shell(&mut tds, shared, [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
            add_shell(&mut tds, shared, [[10.0, 10.0], [11.0, 10.0], [10.0, 11.0]]);
            (tds, shared, incident, opposite)
        }

        /// Give tetrahedron tests a common initial simplex with consistent vertex mappings.
        pub(crate) fn initial_simplex_tds_3d() -> Tds<(), (), 3> {
            single_simplex_tds(&standard_simplex_vertices())
        }

        pub(crate) fn snapshot_topology<const D: usize>(tds: &Tds<(), (), D>) -> TopologySnapshot {
            let mut vertices: Vec<Uuid> = tds.vertices().map(|(_, vertex)| vertex.uuid()).collect();
            vertices.sort();

            let mut simplex_vertices: Vec<Vec<Uuid>> = tds
                .simplices()
                .map(|(_, simplex)| {
                    let mut uuids: Vec<Uuid> = simplex
                        .vertices()
                        .iter()
                        .map(|&vertex_key| {
                            tds.vertex(vertex_key)
                                .expect("vertex key missing in TDS")
                                .uuid()
                        })
                        .collect();
                    uuids.sort();
                    uuids
                })
                .collect();
            simplex_vertices.sort();

            TopologySnapshot {
                vertices,
                simplex_vertices,
                simplex_neighbors: snapshot_neighbors(tds),
            }
        }

        pub(crate) fn assert_same_vertex_simplex_topology(
            actual: &TopologySnapshot,
            expected: &TopologySnapshot,
        ) {
            assert_eq!(actual.vertices, expected.vertices);
            assert_eq!(actual.simplex_vertices, expected.simplex_vertices);
        }

        fn snapshot_neighbors<const D: usize>(tds: &Tds<(), (), D>) -> Vec<Vec<Option<Uuid>>> {
            let mut simplex_neighbors: Vec<Vec<Option<Uuid>>> = tds
                .simplices()
                .map(|(_, simplex)| {
                    let mut neighbors: Vec<Option<Uuid>> =
                        simplex.neighbors().map_or_default(|neighbor_keys| {
                            neighbor_keys
                                .map(|neighbor| {
                                    neighbor.and_then(|neighbor_key| {
                                        tds.simplex(neighbor_key).map(Simplex::uuid)
                                    })
                                })
                                .collect()
                        });
                    neighbors.sort();
                    neighbors
                })
                .collect();
            simplex_neighbors.sort();
            simplex_neighbors
        }
    }

    /// Triangulation algorithms for construction, maintenance, and querying.
    pub(crate) mod algorithms {
        /// Bistellar flip operations for triangulations.
        ///
        /// This module implements **Pachner (bistellar) moves** for Delaunay repair and topology
        /// editing. We use the standard convention where a k-move (1 ≤ k ≤ D+1) replaces the
        /// star of a `(D+1−k)`-simplex with the star of the complementary `(k−1)`-simplex:
        ///
        /// - removed D-simplices = k
        /// - inserted D-simplices = D+2−k
        /// - removed-face dimension = D+1−k
        /// - inserted-face dimension = k−1
        ///
        /// Delaunay repair uses k=2 (facets) and k=3 (ridges) only; k=1 is exposed for
        /// topological editing via the public API.
        ///
        /// # References
        ///
        /// - Edelsbrunner & Shah (1996), "Incremental Topological Flipping Works for Regular
        ///   Triangulations"
        /// - [Canonical bistellar-flip references](https://github.com/acgetchell/delaunay/blob/main/REFERENCES.md#bistellar-pachner-moves-and-delaunay-repair),
        ///   including Pachner's PL-homeomorphism result.
        pub(crate) mod flips {
            use crate::core::algorithms::insertion::{
                CavityFillingError, HullExtensionReason, InsertionError, InsertionErrorKind,
                InsertionTopologyValidationContext, NeighborWiringError,
                SpatialIndexConstructionFailure, TdsConstructionFailure, TdsValidationFailure,
                external_facets_for_boundary, wire_cavity_neighbors,
            };
            use crate::core::algorithms::locate::{
                ConflictError, LocateError, extract_cavity_boundary,
            };
            use crate::core::collections::{
                FastHashMap, FastHashSet, FastHasher, MAX_PRACTICAL_DIMENSION_SIZE,
                PeriodicOffsetBuffer, SimplexKeyBuffer, SmallBuffer,
            };
            use crate::core::edge::{EdgeKey, EdgeKeyError};
            use crate::core::facet::{AllFacetsIter, FacetError, FacetHandle};
            use crate::core::operations::TopologicalOperation;
            use crate::core::simplex::{NeighborSlot, Simplex, SimplexValidationError};
            use crate::core::tds::{
                EntityKind, NeighborValidationError, SimplexKey, Tds, TdsMutationError,
                TdsRollbackTransaction, TdsRollbackWindow, TopologyOwnerId, VertexKey,
            };
            use crate::core::vertex::Vertex;
            use crate::geometry::kernel::{Kernel, RobustKernel};
            use crate::geometry::point::Point;
            use crate::geometry::predicates::Orientation;
            use crate::geometry::traits::coordinate::{
                CoordinateConversionError, CoordinateValidationError, CoordinateValues,
            };
            use crate::topology::traits::global_topology_model::{
                GlobalTopologyModel, GlobalTopologyModelAdapter, GlobalTopologyModelError,
            };
            use crate::topology::traits::topological_space::GlobalTopology;
            use crate::triangulation::realization::TriangulationRealizationValidationError;
            use crate::triangulation::validation::{
                TopologyGuarantee, TriangulationValidationError,
            };
            use crate::validation::DelaunayTriangulationValidationError;
            use slotmap::Key;
            use std::borrow::Cow;
            use std::collections::VecDeque;
            use std::fmt;
            use std::hash::{Hash, Hasher};
            use std::iter::once;
            use std::time::{Duration, Instant};
            use thiserror::Error;

            type VertexKeyList = SmallBuffer<VertexKey, MAX_PRACTICAL_DIMENSION_SIZE>;
            type RemovedSimplexVertexSnapshot =
                SmallBuffer<VertexKeyList, MAX_PRACTICAL_DIMENSION_SIZE>;
            type ReplacementSimplexVertices =
                SmallBuffer<VertexKeyList, MAX_PRACTICAL_DIMENSION_SIZE>;
            type ExternalFacetBuffer = SmallBuffer<FacetHandle, 64>;
            type ReplacementPeriodicOffsets<const D: usize> =
                SmallBuffer<Option<PeriodicOffsetBuffer<D>>, MAX_PRACTICAL_DIMENSION_SIZE>;

            mod context;
            mod engine;
            mod errors;
            mod moves;
            mod orientation;
            mod preparation;
            mod repair;
            mod repair_queue;
            mod support;

            pub use self::context::*;
            pub(crate) use self::engine::*;
            pub use self::errors::*;
            pub use self::moves::*;
            use self::orientation::{
                debug_postcondition_facet_context, debug_ridge_context, facet_order,
                normalized_facet_order_with_offsets, orient_replacement_simplices,
                replacement_simplex_periodic_offsets, validate_replacement_orientation,
            };
            pub(crate) use self::preparation::*;
            pub use self::repair::*;
            use self::repair_queue::{
                FlipSignature, LastAppliedFlip, MAX_REPEAT_SIGNATURE, RepairAttemptConfig,
                RepairDiagnostics, RepairQueues, default_max_flips, emit_repair_debug_summary,
                enqueue_facet, enqueue_simplex_facets, flip_signature, non_convergent_error,
                pop_queue, predicate_key_from_vertices, repair_flip_is_unavailable,
                run_next_edge_repair_step, run_next_facet_repair_step, run_next_ridge_repair_step,
                run_next_triangle_repair_step, seed_repair_queues,
                should_emit_postcondition_facet_debug, should_emit_ridge_debug,
            };
            use self::support::{
                align_periodic_offset, collect_simplices_around_ridge, facet_vertices_from_simplex,
                lift_vertex_point, matching_source_simplex, missing_opposite_for_simplex,
                periodic_offset_lifted_into_simplex, periodic_offsets_or_zero_frame,
                removed_simplex_frame, ridge_vertices_from_simplex, simplex_extras_for_ridge,
                validate_periodic_offset_len, vertex_point, vertex_point_lifted_into_simplex,
                vertices_to_points, vertices_to_points_with_optional_lift,
            };
        }
        /// Shared cavity-based insertion primitives and failure types.
        pub(crate) mod insertion;
        /// Point location algorithms (facet walking).
        pub(crate) mod locate;
        /// Bounded deterministic PL-manifold topology repair.
        pub(crate) mod pl_manifold_repair;
    }

    pub(crate) mod adjacency;
    pub(crate) mod facet_incidence;
    pub(crate) mod simplex;
    /// High-performance collection types optimized for computational geometry operations.
    ///
    /// This module provides centralized type aliases for performance-critical data structures
    /// used throughout the delaunay triangulation library. These aliases allow for easy
    /// future optimization and maintenance by providing a single location to change
    /// the underlying implementation.
    ///
    /// # Performance Rationale
    ///
    /// The type aliases in this module are optimized based on the specific usage patterns
    /// in computational geometry algorithms:
    ///
    /// ## Hash-based Collections
    ///
    /// - **FastHashMap/FastHashSet**: Uses `FastHasher`, a non-cryptographic hasher
    ///   that is 2-3x faster than `SipHash` for trusted data. Perfect for internal data
    ///   where collision resistance against adversarial input is not required.
    /// - **`SecureHashMap`/`SecureHashSet`**: Use Rust's randomized default
    ///   hasher for collections whose keys are derived from public coordinate
    ///   input or other caller-controlled values.
    ///
    /// ### ⚠️ Security Warning: `DoS` Resistance
    ///
    /// **The hasher used by `FastHashMap`/`FastHashSet` is NOT DoS-resistant.** It should only be
    /// used with trusted input data. Do not use `FastHashMap` or `FastHashSet` with
    /// attacker-controlled keys, as this could lead to hash collision attacks that
    /// degrade performance to O(n) worst-case behavior.
    ///
    /// **Safe usage patterns:**
    /// - Internal geometric computations with generated/computed keys
    /// - Trusted coordinate data from known sources
    /// - UUID-based keys generated by the library itself
    ///
    /// **Misuse patterns:**
    /// - Processing untrusted coordinate data from external sources
    /// - Using user-provided keys without validation
    /// - Network-facing applications with external input
    ///
    /// Use [`SecureHashMap`](crate::collections::SecureHashMap) or
    /// [`SecureHashSet`](crate::collections::SecureHashSet) when keys
    /// are derived from public input.
    ///
    /// ## Small Collections
    ///
    /// - **`SmallVec`**: Uses stack allocation for small collections, avoiding heap
    ///   allocations for the common case where collections remain small. This is
    ///   particularly effective for:
    ///   - Vertex neighbor lists (typically D+1 neighbors)
    ///   - Facet-to-simplex mappings (typically 1-2 simplices per facet)
    ///   - Temporary collections during geometric operations
    ///
    /// # Usage Patterns
    ///
    /// The size parameters for `SmallVec` are chosen based on empirical analysis of
    /// typical triangulation patterns:
    ///
    /// - **2 elements**: Facet incidence (one-sided = 1 simplex, two-sided = 2 simplices)
    /// - **4 elements**: Small temporary collections during geometric operations
    /// - **8 elements**: Vertex degrees and simplex neighbor counts in typical triangulations
    /// - **16 elements**: Larger temporary buffers for batch operations
    ///
    /// # Future Optimization
    ///
    /// This centralized approach allows for easy experimentation with different
    /// high-performance data structures:
    /// - Alternative hash functions (ahash, seahash)
    /// - Specialized geometric data structures
    /// - SIMD-optimized containers
    /// - Memory pool allocators
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::collections::{FastHashMap, SmallBuffer};
    ///
    /// // Use optimized HashMap for temporary mappings
    /// let mut temp_map: FastHashMap<u64, usize> = FastHashMap::default();
    /// temp_map.insert(7, 3);
    ///
    /// // Use stack-allocated buffer for small collections
    /// let mut small_list: SmallBuffer<i32, 8> = SmallBuffer::new();
    /// small_list.push(1);
    /// small_list.push(2);
    ///
    /// assert_eq!(temp_map.len(), 1);
    /// ```
    ///
    /// ## Key-based internal operations
    ///
    /// The crate uses stable keys (`VertexKey`, `SimplexKey`) internally for performance.
    /// This module provides optimized maps/sets keyed by those identifiers:
    ///
    /// ```rust
    /// use delaunay::prelude::collections::{SimplexKeySet, KeyBasedSimplexMap, VertexKeySet};
    ///
    /// let mut internal_simplices: SimplexKeySet = SimplexKeySet::default();
    /// let mut internal_vertices: VertexKeySet = VertexKeySet::default();
    /// let mut key_mappings: KeyBasedSimplexMap<String> = KeyBasedSimplexMap::default();
    /// ```
    pub(crate) mod collections {
        mod aliases;
        mod buffers;
        mod helpers;
        mod key_maps;
        mod secondary_maps;
        mod triangulation_maps;

        pub(crate) mod spatial_hash_grid;

        pub use aliases::{
            Entry, FacetIndex, FastBuildHasher, FastHashMap, FastHashSet, FastHasher,
            MAX_PRACTICAL_DIMENSION_SIZE, SecureHashMap, SecureHashSet, SmallBuffer, Uuid,
        };
        pub(crate) use aliases::{StorageKeys, StorageMap};

        pub use buffers::*;
        pub use helpers::*;
        pub use key_maps::*;
        pub use secondary_maps::*;
        pub use triangulation_maps::*;
    }
    pub(crate) mod edge;
    pub(crate) mod facet;
    /// Semantic classification and telemetry for topological operations
    pub(crate) mod operations;
    /// Triangulation data structure internals.
    pub(crate) mod tds {
        mod builder;
        mod draft;
        mod equality;
        pub mod errors;
        pub(crate) mod incidence;
        mod keys;
        mod model;
        mod mutation;
        pub(crate) mod rollback;
        mod snapshot;
        mod validation;

        pub(crate) use builder::{ExplicitSimplexParseError, ParsedTdsInput};
        pub use builder::{TdsBuilder, TdsBuilderError};
        pub use draft::{TdsDraft, TdsDraftError, TdsDraftInsertionError};
        pub use errors::*;
        pub use keys::{SimplexKey, VertexKey};
        pub use model::{Tds, TopologyOwner, TopologyOwnerId};
        pub(crate) use rollback::{
            TdsOwnerRollbackTransaction, TdsRollbackOwner, TdsRollbackSavepoint,
            TdsRollbackTransaction, TdsRollbackWindow,
        };
        pub(crate) use snapshot::{
            MAX_CBOR_PAYLOAD_DEPTH, RawExactSlots, RawTdsSnapshot, TdsSnapshot, TdsSnapshotError,
            ValidatedTdsSerialization,
        };
    }

    /// General utility functions organized by functionality.
    pub(crate) mod util {
        pub(crate) mod canonical_points;
        pub(crate) mod deduplication;
        pub(crate) mod facet_keys;
        pub(crate) mod hashing;
        pub(crate) mod hilbert;
        #[cfg(feature = "count-allocations")]
        pub(crate) mod measurement;
        pub(crate) mod permutation;
        pub(crate) mod uuid;

        // Re-export utility internals within the private core namespace.
        pub use deduplication::*;
        pub use facet_keys::*;
        pub use hashing::*;
        pub use hilbert::*;
        #[cfg(feature = "count-allocations")]
        pub use measurement::*;
        pub use uuid::*;
    }

    pub(crate) mod vertex;

    /// Traits for Delaunay triangulation data structures.
    pub(crate) mod traits {
        pub(crate) mod data_type;
        pub(super) use data_type::DataSerialize;
    }

    // Import concrete internal modules directly via `crate::core::<module>`.
    // Public low-level access is exposed through crate-root facades such as
    // `crate::tds`, `crate::collections`, `crate::algorithms`, and
    // `crate::query`.
}

/// Internal Levels 3–4 realized triangulation owner and workflows.
pub(crate) mod triangulation {
    pub(crate) mod builder;
    pub(crate) mod construction;
    pub(crate) mod draft;
    pub(crate) mod editing;
    pub mod flips;
    pub(crate) mod insertion;
    pub(crate) mod jaccard;
    pub(crate) mod locality;
    pub(crate) mod model;
    pub(crate) mod orientation;
    pub mod pachner;
    pub(crate) mod query;
    pub(crate) mod realization;
    pub(crate) mod repair;
    pub(crate) mod rollback;
    pub(crate) mod serialization;
    pub(crate) mod validation;

    pub use model::Triangulation;
}

#[cfg(feature = "bench")]
#[doc(hidden)]
pub mod bench_fixtures;

#[cfg(feature = "count-calls")]
#[cfg_attr(docsrs, doc(cfg(feature = "count-calls")))]
pub mod call_counts;

/// Contains geometric types including the `Point` struct and geometry predicates.
///
/// The geometry module provides coordinate abstractions through the
/// [`Coordinate`](crate::geometry::traits::coordinate::Coordinate) trait,
/// [`CoordinateRange`](crate::geometry::coordinate_range::CoordinateRange)
/// value type, and [`Point`](crate::geometry::point::Point) type. The default
/// supported coordinate input type is `f64`, matching the crate's current
/// linear algebra backend and geometric-primitive correctness guarantees;
/// exact coordinate input may be supported explicitly in the future.
pub mod geometry {
    /// Geometric algorithms for triangulations and spatial data structures
    pub mod algorithms {
        /// Convex hull operations on d-dimensional triangulations
        pub mod convex_hull;
        pub use convex_hull::*;
    }
    /// Validated coordinate-range types.
    pub mod coordinate_range;
    /// Geometric kernel abstraction (CGAL-style).
    pub mod kernel;
    pub mod matrix;
    /// Validated periodic domains shared by geometry and topology.
    pub mod periodic;
    pub mod point;
    pub mod predicates;
    /// Geometric quality measures for d-dimensional simplices
    pub mod quality;
    /// Pure labeled-simplex realization predicates used by Level 4 validation.
    pub mod realization;
    /// Enhanced predicates with improved numerical robustness
    pub mod robust_predicates;
    /// Simulation of Simplicity (SoS) for deterministic degeneracy resolution
    pub mod sos;
    /// Geometric utility functions for d-dimensional geometry calculations
    pub mod util {
        pub mod circumsphere;
        pub mod conversions;
        pub mod measures;
        pub mod point_generation;
        pub(crate) mod simplex_lp;
        pub mod triangulation_generation;

        // Re-export all public utility items for ergonomic `crate::geometry::util::*` access.
        pub use circumsphere::*;
        pub use conversions::*;
        pub use measures::*;
        pub use point_generation::*;
        pub use triangulation_generation::*;
    }
    /// Traits module containing coordinate abstractions and reusable trait definitions.
    ///
    /// This module contains the core `Coordinate` trait that abstracts coordinate
    /// operations, along with supporting traits for validation (`FiniteCheck`),
    /// equality comparison (`OrderedEq`), and hashing (`HashCoordinate`) of
    /// floating-point coordinate values.
    pub mod traits {
        pub mod coordinate;
        pub use coordinate::*;
    }
    pub use algorithms::*;
    pub use coordinate_range::*;
    pub use matrix::*;
    pub use periodic::{ToroidalDomain, ToroidalDomainError};
    pub use point::*;
    pub use predicates::*;
    pub use quality::*;
    pub use realization::*;
    pub use traits::*;
    pub use util::*;
}

/// Fluent builder for Delaunay triangulations.
#[path = "delaunay/builder.rs"]
pub mod builder;
/// Batch construction options, errors, statistics, and policy helpers.
#[path = "delaunay/construction.rs"]
pub mod construction;
/// TDS-level implementation helpers for Delaunay's Level 5 Geometric Predicate scans.
#[path = "delaunay/property_validation.rs"]
pub(crate) mod delaunay_property_validation;
/// Read-only Delaunay query, traversal, and accessor methods.
#[path = "delaunay/query.rs"]
pub(crate) mod delaunay_query;
/// Delaunay-level rollback guards for mutation windows with auxiliary state.
#[path = "delaunay/rollback.rs"]
pub(crate) mod delaunay_rollback;
/// End-to-end Delaunay refinement workflow.
#[path = "delaunay/delaunayize.rs"]
pub mod delaunayize;
/// Post-construction vertex deletion operations.
#[path = "delaunay/deletion.rs"]
pub(crate) mod deletion;
/// Construction and performance diagnostics.
#[cfg_attr(
    not(feature = "count-allocations"),
    doc = "Allocation measurement requires the `count-allocations` feature.\n\n```compile_fail,E0432\nuse delaunay::prelude::diagnostics::measure_with_result;\n```"
)]
#[path = "delaunay/diagnostics.rs"]
pub mod diagnostics;
/// Unpublished Level 5 proof state.
#[path = "delaunay/draft.rs"]
mod draft;

#[path = "delaunay/incremental_builder.rs"]
pub mod incremental_builder;
/// Triangulation editing operations (bistellar flips).
pub use crate::triangulation::flips;
/// Post-construction vertex insertion operations.
#[path = "delaunay/insertion.rs"]
pub(crate) mod insertion;
/// Unified Pachner move workflow API for local topology editing.
pub use crate::triangulation::pachner;
/// Versioned checkpoint manifests and integrity-checked Delaunay serialization.
#[path = "delaunay/serialization.rs"]
pub mod checkpoint;
/// Level 5 Delaunay triangulation owner.
#[path = "delaunay/model.rs"]
pub(crate) mod delaunay_model;
/// Recoverable transitions between proof-bearing domain owners.
pub mod refinement;
/// Repair policies and outcomes for Delaunay triangulations.
#[path = "delaunay/repair.rs"]
pub mod repair;
/// Prototype spherical Delaunay construction via the spherical topology backend.
#[path = "delaunay/spherical.rs"]
pub mod spherical;
/// Delaunay-level validation APIs, whole-stack reports, and construction diagnostics.
#[path = "delaunay/validation.rs"]
pub mod validation;
/// Whole-stack diagnostics composed from layer-local validation failures.
mod validation_report;

/// I/O and downstream-facing export data models.
pub mod io {
    /// Generic simplicial-complex export data for notebooks and downstream tools.
    pub mod visualization;

    pub use visualization::*;
}

// Re-export commonly used Delaunay-facing types at the crate root.
pub use crate::builder::DelaunayTriangulationBuilder;
pub use crate::construction::{
    ConstructionOptions, ConstructionSkipSample, ConstructionSlowInsertionSample,
    ConstructionStatistics, DedupPolicy, DedupTolerance, DeduplicationError,
    DelaunayConstructionFailure, DelaunayConstructionRepairPhase, DelaunayConstructionRetryFailure,
    DelaunayError, DelaunayResult, DelaunayTriangulationConstructionError,
    DelaunayTriangulationConstructionErrorWithStatistics, FinalDelaunayValidationContext,
    InitialSimplexStrategy, InsertionOrderStrategy, PeriodicQuotientFacetKeyDerivationFailure,
    RetryPolicy,
};
pub use crate::core::algorithms::insertion::{
    CavityFillingError, CavityRepairStage, DelaunayRepairErrorKind, DelaunayRepairFailureContext,
    HullExtensionReason, InitialSimplexConstructionError, InitialSimplexUnexpectedInsertionStage,
    InsertionError, InsertionErrorKind, InsertionErrorSourceKind,
    InsertionTopologyValidationContext, NeighborRebuildError, NeighborWiringError,
    SpatialIndexConstructionFailure, TdsConstructionFailure, TdsValidationFailure,
};
pub use crate::core::algorithms::pl_manifold_repair::{
    PlManifoldRepairConfig, PlManifoldRepairError, PlManifoldRepairRefinementError,
    PlManifoldRepairStage, PlManifoldRepairStats, PlManifoldTdsRepairResult,
    repair_pl_manifold_tds,
};
pub use crate::core::operations::{
    InsertedVertex, InsertionOutcome, InsertionResult, InsertionStatistics, RepairDecision,
    RepairSkipReason, SuspicionFlags, TopologicalOperation,
};
pub use crate::delaunay_model::DelaunayTriangulation;
#[cfg(feature = "diagnostics")]
#[cfg_attr(docsrs, doc(cfg(feature = "diagnostics")))]
pub use crate::delaunay_property_validation::debug_print_first_delaunay_violation;
pub use crate::delaunay_property_validation::{
    DelaunayValidationError, DelaunayViolationDetail, DelaunayViolationReport,
    delaunay_violation_report, find_delaunay_violations,
};
pub use crate::delaunay_query::SimplexDataFillError;
pub use crate::delaunayize::DelaunayRefinementBuilder;
pub use crate::deletion::DeleteVertexError;
pub use crate::incremental_builder::{DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError};
pub use crate::io::visualization::{
    AdjacencyRecord, PeriodicVisualizationData, SimplexRecord, VISUALIZATION_SCHEMA,
    VISUALIZATION_SCHEMA_VERSION, ValidatedVisualizationData, VertexRecord, VisualizationData,
    VisualizationDataValidationError, VisualizationExportError, VisualizationMetadata,
    VisualizationTopologyGuarantee, VisualizationTopologyKind,
};
pub use crate::refinement::RefinementError;
pub use crate::repair::{DelaunayCheckPolicy, DelaunayRepairOperation, DelaunayRepairPolicy};
pub use crate::spherical::{
    SphericalDelaunayBuilder, SphericalDelaunayConstructionError, SphericalDelaunayTriangulation,
    SphericalDelaunayValidationError, SphericalSimplex, SphericalSimplexError,
    SphericalValidationLayer,
};
pub use crate::topology::spaces::spherical::{
    SphericalMetric, SphericalPoint, SphericalPointError,
};
pub use crate::triangulation::Triangulation;
pub use crate::triangulation::builder::{
    TriangulationBuildFailure, TriangulationBuilder, TriangulationBuilderError,
};
pub use crate::triangulation::construction::{
    FinalTopologyValidationContext, TriangulationConstructionError, build_initial_simplex,
};
pub use crate::triangulation::editing::{TriangulationEditError, VertexRemovalError};
pub use crate::triangulation::insertion::DuplicateDetectionMetrics;
pub use crate::triangulation::query::SimplexBarycenterError;
pub use crate::triangulation::realization::{
    OrientationStage, TriangulationRealizationIntersectionDetail,
    TriangulationRealizationSimplexDetail, TriangulationRealizationSimplexPairDetail,
    TriangulationRealizationValidationError, TriangulationRealizationValidationErrorKind,
    TriangulationRealizationValidationReport,
};
pub use crate::triangulation::repair::TriangulationRepairOperation;
pub use crate::triangulation::serialization::{
    TRIANGULATION_SNAPSHOT_SCHEMA_VERSION, TriangulationSnapshot,
};
pub use crate::triangulation::validation::{
    OrientationWitness, TopologyGuarantee, TriangulationValidationError,
    TriangulationValidationErrorKind, ValidationConfigurationError, ValidationPolicy,
};
pub use crate::validation::{
    DelaunayTriangulationRefinementError, DelaunayTriangulationValidationError,
    DelaunayVerificationError, DelaunayVerificationErrorKind,
};
pub use crate::validation_report::{
    InvariantError, InvariantKind, InvariantViolation, TriangulationValidationReport,
};

/// Creates one vertex per validated point, preserving order and coordinate bits.
///
/// Each vertex receives a fresh UUID, no payload and no incident simplex.
/// Use [`tds::Vertex::try_new`] for raw coordinates that still need validation.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::geometry::{CoordinateValidationError, Point};
/// use delaunay::vertices_from_points;
///
/// # fn main() -> Result<(), CoordinateValidationError> {
/// let points = [Point::try_new([0.0, 0.0])?, Point::try_new([1.0, 0.0])?];
/// let vertices = vertices_from_points(&points);
/// assert_eq!(vertices[1].point(), &points[1]);
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn vertices_from_points<const D: usize>(
    points: &[geometry::Point<D>],
) -> Vec<tds::Vertex<(), D>> {
    points
        .iter()
        .map(|&point| tds::Vertex::from_validated_point(point, None))
        .collect()
}

/// Topology analysis and validation for triangulated spaces.
///
/// This module provides traits, algorithms, and data structures for analyzing
/// and validating the topological properties of triangulations.
///
/// # Features
///
/// - **Euler Characteristic Calculation**: Compute topological invariants
/// - **Topology Classification**: Classify triangulations (Ball, Sphere, etc.)
/// - **Validation Framework**: Verify triangulation topological correctness
/// - **Dimensional Generic**: Works across all supported dimensions
///
/// # Applicability
///
/// These tools work for **any triangulation** (not just Delaunay triangulations).
/// The Euler characteristic and topological properties are combinatorial invariants
/// that depend only on the connectivity structure, not on geometric properties.
///
/// # Examples
///
/// ```rust
/// use delaunay::prelude::construction::{
///     DelaunayTriangulationBuilder, DelaunayTriangulationConstructionError, vertex,
/// };
/// use delaunay::prelude::geometry::CoordinateConversionError;
///
/// # #[derive(Debug, thiserror::Error)]
/// # enum ExampleError {
/// #     #[error(transparent)]
/// #     Construction(#[from] DelaunayTriangulationConstructionError),
/// #     #[error(transparent)]
/// #     Coordinate(#[from] CoordinateConversionError),
/// #     #[error(transparent)]
/// #     Topology(#[from] delaunay::topology::TopologyError),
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
/// let result = dt.euler_check()?;
/// assert_eq!(result.chi, 1);  // Tetrahedron has χ = 1
/// assert!(result.is_valid());
/// # Ok(())
/// # }
/// ```
pub mod topology {
    /// Traits for topological spaces and error types
    pub mod traits {
        pub(crate) mod global_topology_model;
        pub mod topological_space;
        pub use global_topology_model::GlobalTopologyModelError;
        pub use topological_space::*;
    }
    /// Topological invariants and their computation
    pub mod characteristics {
        pub mod euler;
        pub mod validation;
        pub use euler::*;
        pub use validation::*;
    }

    /// Manifold / simplicial-complex validity checks (topology-only).
    pub mod manifold;

    /// Ridge candidates, borrowed ridge queries, and lifted ridge-link views.
    pub mod ridge;

    /// Concrete topology helper and coordinate backend implementations.
    ///
    /// This module contains the Euclidean and toroidal topology-space helpers,
    /// plus the spherical coordinate/metric backend for points on `S^D`
    /// realized in `R^(D+1)`.
    pub mod spaces {
        /// Euclidean space topology
        pub mod euclidean;
        /// Spherical space topology
        pub mod spherical;
        /// Toroidal space topology
        pub mod toroidal;

        pub use euclidean::EuclideanSpace;
        pub use spherical::{SphericalMetric, SphericalPoint, SphericalPointError};
        pub use toroidal::{LiftedLinkEdge, LiftedVertexId, ToroidalSpace};
    }

    pub mod triangle_gluing;

    // Re-export commonly used types
    pub use crate::TopologyGuarantee;
    pub use characteristics::*;
    pub use manifold::{
        BoundaryFacetClassification, ManifoldError, RidgeStarError, classify_boundary_facet,
        validate_closed_boundary, validate_ridge_links, validate_vertex_links,
    };
    pub use ridge::{RidgeCandidate, RidgeCandidateError, RidgeLinkView, RidgeQuery, RidgeView};
    pub use traits::*;
}

/// Public collection aliases and small-buffer types used by low-level APIs.
///
/// This module is the public replacement for reaching through the internal
/// implementation namespace. It keeps common map, set, key-map, and
/// small-buffer aliases convenient without importing every algorithm-specific
/// scratch buffer.
///
/// # Examples
///
/// ```rust
/// use delaunay::collections::{FastHashMap, SmallBuffer};
///
/// let mut counts: FastHashMap<&'static str, usize> = FastHashMap::default();
/// counts.insert("simplices", 3);
///
/// let mut scratch: SmallBuffer<usize, 4> = SmallBuffer::new();
/// scratch.push(counts["simplices"]);
///
/// assert_eq!(scratch.as_slice(), &[3]);
/// ```
pub mod collections {
    pub use crate::core::collections::{
        Entry, FacetIndex, FacetSharingSimplicesBuffer, FastBuildHasher, FastHashMap, FastHashSet,
        FastHasher, KeyBasedSimplexMap, KeyBasedVertexMap, MAX_PRACTICAL_DIMENSION_SIZE,
        NeighborBuffer, PeriodicOffsetBuffer, SecureHashMap, SecureHashSet, SimplexKeyBuffer,
        SimplexKeySet, SimplexNeighborsMap, SimplexSecondaryMap, SimplexVertexBuffer,
        SimplexVertexKeyBuffer, SimplexVertexKeysMap, SimplexVertexUuidBuffer, SimplexVerticesMap,
        SmallBuffer, Uuid, UuidToSimplexKeyMap, UuidToVertexKeyMap, VertexKeyBuffer, VertexKeySet,
        VertexSecondaryMap, VertexToSimplicesMap, VertexUuidSet, fast_hash_map_with_capacity,
        fast_hash_set_with_capacity,
    };

    /// Expert aliases for algorithm-local scratch buffers.
    ///
    /// These remain public for advanced users and APIs that expose exact buffer
    /// shapes, but they are separated from the common collection aliases to
    /// avoid accidental broad imports.
    pub mod algorithm_buffers {
        pub use crate::core::collections::{
            CLEANUP_OPERATION_BUFFER_SIZE, CavityBoundaryBuffer, GeometricPointBuffer,
            SimplexRemovalBuffer, ViolationBuffer,
        };
    }
}

/// Public low-level topology data structures and TDS helpers.
///
/// Use this module when you need simplices, facets, keys, the
/// [`Tds`](crate::tds::Tds) container, validation reports, or TDS-specific
/// helpers without reaching into the internal implementation namespace.
///
/// Import Jaccard comparisons from [`delaunay::query`](crate::query) or
/// [`prelude::query`]. The [migration guide](https://github.com/acgetchell/delaunay/blob/main/docs/MIGRATING.md#jaccard-comparisons)
/// shows how to update imports from v0.8.5.
///
/// ```compile_fail,E0432
/// use delaunay::tds::jaccard_index;
/// ```
///
/// ```compile_fail,E0432
/// use delaunay::prelude::tds::jaccard_distance;
/// ```
///
/// # Examples
///
/// ```rust
/// use delaunay::tds::Tds;
///
/// let tds: Tds<(), (), 2> = Tds::empty();
///
/// assert_eq!(tds.number_of_vertices(), 0);
/// assert_eq!(tds.number_of_simplices(), 0);
/// ```
pub mod tds {
    pub use crate::core::adjacency::{
        EdgeIndex, IncidenceView, SimplexNeighborIndex, TopologyIndexBuildError,
        TriangulationAdjacency,
    };
    pub use crate::core::collections::{
        FacetIndex, FastHashMap, FastHashSet, NeighborBuffer, PeriodicOffsetBuffer,
        SimplexKeyBuffer, SmallBuffer, Uuid,
    };
    pub use crate::core::edge::{EdgeKey, EdgeKeyError, EdgeView};
    pub use crate::core::facet::{
        AllFacetsIter, BoundaryFacetsIter, FacetError, FacetHandle, FacetIncidenceView,
        FacetToSimplicesIndex, FacetView, OneSidedFacetsIter, SimplexFacetsIter,
        facet_key_from_vertices,
    };
    pub use crate::core::simplex::{
        NeighborSlot, Simplex, SimplexValidationError, SimplexValidationReport,
    };
    pub use crate::core::tds::{
        EntityKind, GeometricError, NeighborValidationError,
        PeriodicQuotientFacetKeyDerivationFailure, ReplacementConnectivity, ReplacementOperation,
        SharedFacetMismatchSide, SimplexKey, Tds, TdsBuilder, TdsBuilderError,
        TdsConstructionError, TdsDraft, TdsDraftError, TdsDraftInsertionError, TdsError,
        TdsErrorKind, TdsInvariantKind, TdsInvariantViolation, TdsMutationError,
        TdsValidationReport, TopologyOwner, TopologyOwnerId, UuidMappingError,
        VertexIncidenceIndexError, VertexKey, errors,
    };
    pub use crate::core::traits::data_type::{
        DataCopy, DataDebug, DataDeserialize, DataIdentity, DataSerde, DataSerialize, DataType,
    };
    pub use crate::core::util::{
        UuidValidationError, checked_facet_key_from_vertex_keys, make_uuid, stable_hash_u64_slice,
        validate_uuid, verify_facet_index_consistency,
    };
    pub use crate::core::vertex::{Vertex, VertexValidationError, VertexValidationReport};
    pub use crate::vertex;
}

/// Public low-level algorithms that are useful outside full construction.
///
/// This module currently exposes point-location and conflict-region building
/// blocks. Higher-level Delaunay construction, repair, and editing APIs are
/// available at the crate root and through the matching focused preludes.
///
/// # Examples
///
/// ```rust
/// use delaunay::algorithms::{LocateError, locate};
/// use delaunay::prelude::geometry::{AdaptiveKernel, Coordinate, Point};
/// use delaunay::tds::Tds;
///
/// # fn main() -> Result<(), delaunay::prelude::geometry::CoordinateConversionError> {
/// let tds: Tds<(), (), 2> = Tds::empty();
/// let kernel = AdaptiveKernel::new();
/// let point = Point::try_from([0.0, 0.0])?;
///
/// std::assert_matches!(
///     locate(&tds, &kernel, &point, None),
///     Err(LocateError::EmptyTriangulation)
/// );
/// # Ok(())
/// # }
/// ```
pub mod algorithms {
    pub use crate::core::algorithms::locate::{
        ConflictError, InternalInconsistencySite, LocateError, LocateFallback,
        LocateFallbackReason, LocateResult, LocateStats, locate, locate_with_stats,
    };
}

/// Public traversal, adjacency, barycenter, convex-hull, set-comparison, and query support APIs.
///
/// This module is intended for callers who need to inspect a triangulation or
/// compare derived topology without importing construction and repair surfaces,
/// or compute topology-aware local-editing points. It also re-exports
/// query-adjacent support types such as [`SimplexBarycenterError`] for
/// [`Triangulation::simplex_barycenter`] and [`SimplexDataFillError`] for
/// follow-on simplex payload assignment.
///
/// For in-sphere predicates on point coordinates, use
/// [`prelude::geometry`] instead.
///
/// ```compile_fail,E0432
/// use delaunay::query::insphere;
/// ```
///
/// # Examples
///
/// ```rust
/// use std::collections::HashSet;
///
/// use delaunay::query::{JaccardComputationError, jaccard_index};
///
/// # fn main() -> Result<(), JaccardComputationError> {
/// let a: HashSet<_> = [1, 2, 3].into_iter().collect();
/// let b: HashSet<_> = [3, 4].into_iter().collect();
///
/// let score = jaccard_index(&a, &b)?;
/// assert!((score - 0.25).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
pub mod query {
    pub use crate::assert_jaccard_gte;
    pub use crate::flips::RidgeHandle;
    pub use crate::geometry::Point;
    pub use crate::geometry::algorithms::convex_hull::{
        ConvexHull, ConvexHullConstructionError, ConvexHullFacetView,
        ConvexHullInsufficientDataReason, ConvexHullQueryError, ConvexHullVertex,
    };
    pub use crate::geometry::kernel::{
        AdaptiveKernel, ExactPredicates, FastKernel, Kernel, RobustKernel,
    };
    pub use crate::geometry::traits::coordinate::Coordinate;
    pub use crate::tds::{
        AllFacetsIter, BoundaryFacetsIter, DataCopy, DataDebug, DataDeserialize, DataIdentity,
        DataSerde, DataSerialize, DataType, EdgeIndex, EdgeKey, EdgeKeyError, EdgeView,
        FacetHandle, FacetIncidenceView, FacetToSimplicesIndex, FacetView, IncidenceView,
        OneSidedFacetsIter, Simplex, SimplexFacetsIter, SimplexKey, SimplexNeighborIndex,
        TopologyIndexBuildError, TriangulationAdjacency, Vertex, VertexKey,
    };
    pub use crate::topology::ridge::{
        RidgeCandidate, RidgeCandidateError, RidgeLinkView, RidgeQuery, RidgeView,
    };
    pub use crate::triangulation::jaccard::{
        JaccardComputationError, extract_edge_set, extract_facet_identifier_set,
        extract_hull_facet_set, extract_vertex_coordinate_set, format_jaccard_report,
        jaccard_distance, jaccard_index,
    };
    pub use crate::triangulation::query::{
        CavityBoundary, ConflictRegion, ConflictSimplexView, QueryError,
    };
    pub use crate::{DelaunayTriangulation, Triangulation};
    pub use crate::{SimplexBarycenterError, SimplexDataFillError};
}

/// A prelude module that re-exports commonly used types and macros.
/// This makes it easier to import the most commonly used items from the crate.
pub mod prelude {
    // Re-export the public low-level facades.
    pub use crate::query::{
        QueryError, RidgeCandidate, RidgeCandidateError, RidgeHandle, RidgeLinkView, RidgeQuery,
        RidgeView, SimplexBarycenterError, SimplexDataFillError,
    };
    pub use crate::tds::*;
    pub use crate::vertex;
    pub use crate::{
        ConstructionOptions, ConstructionSkipSample, ConstructionSlowInsertionSample,
        ConstructionStatistics, DedupPolicy, DedupTolerance, DelaunayCheckPolicy,
        DelaunayConstructionFailure, DelaunayConstructionRepairPhase,
        DelaunayConstructionRetryFailure, DelaunayError, DelaunayIncrementalBuilder,
        DelaunayIncrementalBuilderError, DelaunayRefinementBuilder, DelaunayRepairOperation,
        DelaunayRepairPolicy, DelaunayResult, DelaunayTriangulation, DelaunayTriangulationBuilder,
        DelaunayTriangulationConstructionError,
        DelaunayTriangulationConstructionErrorWithStatistics, DelaunayTriangulationRefinementError,
        DelaunayTriangulationValidationError, DelaunayVerificationError,
        DelaunayVerificationErrorKind, DuplicateDetectionMetrics, FinalDelaunayValidationContext,
        FinalTopologyValidationContext, InitialSimplexStrategy, InsertionOrderStrategy,
        InsertionResult, InvariantError, InvariantKind, InvariantViolation,
        PeriodicQuotientFacetKeyDerivationFailure, PlManifoldRepairError,
        PlManifoldRepairRefinementError, PlManifoldRepairStage, PlManifoldRepairStats,
        RefinementError, RepairDecision, RepairSkipReason, RetryPolicy, SphericalDelaunayBuilder,
        SphericalDelaunayConstructionError, SphericalDelaunayTriangulation,
        SphericalDelaunayValidationError, SphericalMetric, SphericalPoint, SphericalPointError,
        SphericalSimplex, SphericalSimplexError, SphericalValidationLayer, TopologicalOperation,
        TopologyGuarantee, Triangulation, TriangulationConstructionError,
        TriangulationRealizationIntersectionDetail, TriangulationRealizationSimplexDetail,
        TriangulationRealizationSimplexPairDetail, TriangulationRealizationValidationError,
        TriangulationRealizationValidationErrorKind, TriangulationRealizationValidationReport,
        TriangulationValidationError, TriangulationValidationReport, ValidationConfigurationError,
        ValidationPolicy, vertices_from_points,
    };

    // Re-export utility items, but avoid exporting the util module names themselves.
    //
    // In particular, exporting a local `uuid` module conflicts with the external `uuid`
    // crate name, making `use uuid::Uuid;` ambiguous for downstream users.
    pub use self::ordering::{
        HilbertBitDepth, HilbertError, HilbertQuantizedBatch, HilbertQuantizedVec,
        MAX_HILBERT_BITS, hilbert_index_in_range, hilbert_indices_prequantized,
        hilbert_quantize_batch_in_range, hilbert_quantize_in_range,
        hilbert_sort_by_stable_in_range, hilbert_sort_by_unstable_in_range,
        hilbert_sorted_indices_in_range, try_hilbert_index, try_hilbert_quantize,
        try_hilbert_sort_by_stable, try_hilbert_sort_by_unstable, try_hilbert_sorted_indices,
    };
    pub use crate::construction::{
        DeduplicationError, dedup_vertices_epsilon, dedup_vertices_exact,
        filter_vertices_excluding, try_dedup_vertices_epsilon,
    };
    pub use crate::delaunay_property_validation::{
        DelaunayValidationError, DelaunayViolationDetail, DelaunayViolationReport,
        delaunay_violation_report, find_delaunay_violations,
    };
    pub use crate::query::{
        JaccardComputationError, extract_edge_set, extract_facet_identifier_set,
        extract_hull_facet_set, extract_vertex_coordinate_set, format_jaccard_report,
        jaccard_distance, jaccard_index,
    };
    pub use crate::topology::{
        GlobalTopology, GlobalTopologyModelError, TopologyError, TopologyKind,
        ToroidalConstructionMode, ToroidalDomain, ToroidalDomainError,
    };

    // Re-export point location algorithms from the public algorithms facade.
    pub use crate::algorithms::{
        ConflictError, InternalInconsistencySite, LocateError, LocateFallback,
        LocateFallbackReason, LocateResult, LocateStats, locate, locate_with_stats,
    };

    /// Versioned scientific manifests for serialized Delaunay checkpoints.
    pub mod checkpoint {
        pub use crate::checkpoint::{
            DELAUNAY_CHECKPOINT_DIGEST_ALGORITHM, DELAUNAY_CHECKPOINT_DIGEST_VERSION,
            DELAUNAY_CHECKPOINT_MANIFEST_VERSION, DELAUNAY_CHECKPOINT_SCHEMA_VERSION,
            DelaunayCheckpoint, DelaunayCheckpointCodecError, DelaunayCheckpointDecodeError,
            DelaunayCheckpointDigest, DelaunayCheckpointDigestAlgorithm, DelaunayCheckpointError,
            DelaunayCheckpointLoadError, DelaunayCheckpointManifest,
            DelaunayCheckpointPayloadError, DelaunayCheckpointTdsHydrationError,
            DelaunayCheckpointV1,
        };
    }

    // Re-export incremental insertion types
    pub use crate::{
        CavityFillingError, CavityRepairStage, DelaunayRepairErrorKind,
        DelaunayRepairFailureContext, HullExtensionReason, InitialSimplexConstructionError,
        InitialSimplexUnexpectedInsertionStage, InsertionError, InsertionErrorKind,
        InsertionErrorSourceKind, InsertionTopologyValidationContext, NeighborRebuildError,
        NeighborWiringError, SpatialIndexConstructionFailure, TdsConstructionFailure,
        TdsValidationFailure,
    };
    pub use crate::{InsertedVertex, InsertionOutcome, InsertionStatistics, SuspicionFlags};

    // Re-export diagnostic types for scientific analysis of construction and repair
    pub use crate::flips::{
        DelaunayRepairDiagnostics, DelaunayRepairError, DelaunayRepairHeuristicRebuildFailure,
        DelaunayRepairHeuristicRebuildFailureKind, DelaunayRepairHeuristicVertexContext,
        DelaunayRepairOrientationCanonicalizationFailure,
        DelaunayRepairOrientationCanonicalizationFailureKind, DelaunayRepairPostconditionFailure,
        DelaunayRepairStats, DelaunayRepairVerificationContext, FlipContextError,
        FlipEdgeAdjacencyError, FlipError, FlipFailureKind, FlipMutationError,
        FlipNeighborCavityFailureKind, FlipNeighborDelaunayValidationFailureKind,
        FlipNeighborHullExtensionFailureKind, FlipNeighborRepairDiagnostics,
        FlipNeighborRepairFailure, FlipNeighborWiringError, FlipOrientationCheckStage,
        FlipPredicateError, FlipPredicateOperation, FlipTriangleAdjacencyError,
        FlipVertexAdjacencyError, RepairQueueOrder, TriangleHandleError,
    };

    // Re-export commonly used collection types from the public collections facade.
    // These are frequently used in advanced examples and downstream code
    pub use crate::collections::{
        FastHashMap, FastHashSet, SecureHashMap, SecureHashSet, SimplexNeighborsMap,
        SimplexSecondaryMap, SmallBuffer, VertexSecondaryMap, VertexToSimplicesMap,
        fast_hash_map_with_capacity, fast_hash_set_with_capacity,
    };

    // Re-export from geometry
    pub use crate::geometry::{
        algorithms::*, coordinate_range::*, kernel::*, matrix::*, point::*, predicates::*,
        quality::*, robust_predicates::*, traits::coordinate::*, util::*,
    };

    /// Delaunay construction workflows, options, and typed errors.
    ///
    /// Use [`DelaunayTriangulationBuilder`] when the input vertices are already
    /// available as a batch. Use
    /// [`DelaunayIncrementalBuilder`] when
    /// vertices arrive one at a time before a full-dimensional simplex exists.
    /// Both workflows return a proof-bearing [`DelaunayTriangulation`] without
    /// importing the broader editing and repair surface.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let triangulation = DelaunayTriangulationBuilder::new(&vertices)
    ///     .build()?;
    ///
    /// assert_eq!(triangulation.number_of_vertices(), 3);
    /// # Ok(())
    /// # }
    /// ```
    pub mod construction {
        pub use crate::builder::{DelaunayTriangulationBuilder, ExplicitConstructionError};
        pub use crate::construction::{
            ConstructionOptions, ConstructionSkipSample, ConstructionSlowInsertionSample,
            ConstructionStatistics, DedupPolicy, DedupTolerance, DeduplicationError,
            DelaunayConstructionFailure, DelaunayConstructionRepairPhase,
            DelaunayConstructionRetryFailure, DelaunayError, DelaunayResult,
            DelaunayTriangulationConstructionError,
            DelaunayTriangulationConstructionErrorWithStatistics, InitialSimplexStrategy,
            InsertionOrderStrategy, PeriodicQuotientFacetKeyDerivationFailure, RetryPolicy,
            dedup_vertices_epsilon, dedup_vertices_exact, filter_vertices_excluding,
            try_dedup_vertices_epsilon,
        };
        pub use crate::geometry::coordinate_range::{
            CoordinateRangeBound, CoordinateRangeError, CoordinateRangeOrdering,
            InvalidCoordinateValue,
        };
        pub use crate::geometry::traits::coordinate::CoordinateValidationError;
        pub use crate::geometry::util::{InvalidPositiveScalar, RandomPointGenerationError};
        pub use crate::repair::DelaunayRepairPolicy;
        pub use crate::spherical::{
            SphericalDelaunayBuilder, SphericalDelaunayConstructionError,
            SphericalDelaunayTriangulation, SphericalDelaunayValidationError, SphericalSimplex,
            SphericalSimplexError, SphericalValidationLayer,
        };
        pub use crate::tds::{
            SimplexValidationError, SimplexValidationReport, Vertex, VertexValidationError,
            VertexValidationReport,
        };
        pub use crate::topology::traits::{
            GlobalTopology, GlobalTopologyModelError, TopologyKind, ToroidalConstructionMode,
            ToroidalDomain, ToroidalDomainError,
        };
        pub use crate::validation::{
            DelaunayTriangulationValidationError, DelaunayVerificationError,
            DelaunayVerificationErrorKind,
        };
        pub use crate::vertex;
        pub use crate::{
            CavityFillingError, CavityRepairStage, DelaunayIncrementalBuilder,
            DelaunayIncrementalBuilderError, DelaunayTriangulation, FinalDelaunayValidationContext,
            FinalTopologyValidationContext, SpatialIndexConstructionFailure, TopologyGuarantee,
            Triangulation, TriangulationConstructionError, TriangulationRealizationValidationError,
            vertices_from_points,
        };
        pub use crate::{
            TriangulationBuildFailure, TriangulationBuilder, TriangulationBuilderError,
        };
    }

    /// Generic triangulation construction, validation, query, and local repair.
    ///
    /// This focused prelude is for callers working directly with
    /// [`Triangulation`] rather than the higher-level
    /// [`DelaunayTriangulation`] wrapper. It keeps the generic TDS/kernel/error
    /// types needed by public `Triangulation` methods together without pulling
    /// in Delaunay repair, delaunayize, or batch-construction APIs.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::triangulation::{
    ///     FastKernel, Triangulation, TriangulationConstructionError, vertex,
    ///     build_initial_simplex,
    /// };
    /// use delaunay::prelude::geometry::CoordinateConversionError;
    ///
    /// # #[derive(Debug, thiserror::Error)]
    /// # enum ExampleError {
    /// #     #[error(transparent)]
    /// #     Source(#[from] TriangulationConstructionError),
    /// #     #[error(transparent)]
    /// #     Coordinate(#[from] CoordinateConversionError),
    /// # }
    /// # fn main() -> Result<(), ExampleError> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let tds = build_initial_simplex::<(), (), 2>(&vertices)?;
    ///
    /// assert_eq!(tds.number_of_vertices(), 3);
    /// assert_eq!(tds.number_of_simplices(), 1);
    /// # Ok(())
    /// # }
    /// ```
    pub mod triangulation {
        pub use crate::collections::{SimplexKeyBuffer, SmallBuffer};
        pub use crate::geometry::kernel::{
            AdaptiveKernel, ExactPredicates, FastKernel, Kernel, RobustKernel,
        };
        pub use crate::geometry::point::Point;
        pub use crate::query::{
            AllFacetsIter, BoundaryFacetsIter, CavityBoundary, ConflictRegion, ConflictSimplexView,
            DataCopy, DataDebug, DataDeserialize, DataIdentity, DataSerde, DataSerialize, DataType,
            EdgeIndex, EdgeKey, EdgeKeyError, EdgeView, FacetIncidenceView, FacetToSimplicesIndex,
            FacetView, IncidenceView, OneSidedFacetsIter, QueryError, RidgeCandidate,
            RidgeCandidateError, RidgeHandle, RidgeLinkView, RidgeQuery, RidgeView,
            SimplexFacetsIter, SimplexNeighborIndex, TopologyIndexBuildError,
            TriangulationAdjacency,
        };
        pub use crate::tds::{
            FacetHandle, NeighborSlot, Simplex, SimplexKey, Tds, TdsConstructionError, TdsError,
            TdsErrorKind, TdsInvariantKind, TdsInvariantViolation, TdsMutationError,
            TdsValidationReport, UuidMappingError, Vertex, VertexIncidenceIndexError, VertexKey,
        };
        pub use crate::topology::manifold::{ManifoldError, RidgeStarError};
        pub use crate::triangulation::serialization::{
            TRIANGULATION_SNAPSHOT_SCHEMA_VERSION, TriangulationSnapshot,
        };
        pub use crate::validation_report::InvariantError;
        pub use crate::vertex;
        pub use crate::{
            InsertionError, OrientationStage, PeriodicQuotientFacetKeyDerivationFailure,
            RefinementError, SpatialIndexConstructionFailure, TopologyGuarantee, Triangulation,
            TriangulationBuildFailure, TriangulationBuilder, TriangulationBuilderError,
            TriangulationConstructionError, TriangulationEditError,
            TriangulationRealizationIntersectionDetail, TriangulationRealizationSimplexDetail,
            TriangulationRealizationSimplexPairDetail, TriangulationRealizationValidationError,
            TriangulationRealizationValidationErrorKind, TriangulationRealizationValidationReport,
            TriangulationValidationError, TriangulationValidationErrorKind,
            TriangulationValidationReport, ValidationConfigurationError, ValidationPolicy,
            VertexRemovalError, build_initial_simplex,
        };
    }

    /// Unified Pachner move workflow for local bistellar edits.
    ///
    /// This focused prelude exports the unified request/proposal/result/dispatch
    /// API, the handles and handle-construction errors needed to construct
    /// moves, result metadata needed to inspect moves, and [`vertex!`](crate::vertex)
    /// for k=1 insertion vertices. Low-level flip primitives stay under
    /// [`crate::flips`] for expert/debug workflows.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, TopologyGuarantee,
    /// };
    /// use delaunay::prelude::pachner::{
    ///     FlipDirection, PachnerMove, PachnerMoves, vertex,
    /// };
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices)
    ///     .topology_guarantee(TopologyGuarantee::PLManifold)
    ///     .build_triangulation()?;
    /// # assert_eq!(dt.number_of_simplices(), 1);
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    ///
    /// let result = dt
    ///     .propose_pachner(PachnerMove::K1Insert {
    ///         simplex_key,
    ///         vertex: vertex![0.2, 0.2, 0.2]?,
    ///     })?
    ///     .attempt_on(&mut dt)?;
    /// assert_eq!((result.kind.k(), result.kind.d()), (1, 3));
    /// assert_eq!(result.direction, FlipDirection::Forward);
    /// assert_eq!(result.inserted_face_vertices.len(), 1);
    /// assert_eq!(result.new_simplices.len(), 4);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// The focused prelude intentionally excludes the lower-level flip trait:
    ///
    /// ```compile_fail
    /// use delaunay::prelude::pachner::BistellarFlips;
    /// ```
    ///
    /// Unified Pachner imports do not expose the primitive flip methods:
    ///
    /// ```compile_fail,E0599
    /// use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder};
    /// use delaunay::prelude::pachner::*;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0, 0.0]?,
    ///     vertex![1.0, 0.0, 0.0]?,
    ///     vertex![0.0, 1.0, 0.0]?,
    ///     vertex![0.0, 0.0, 1.0]?,
    /// ];
    /// let mut dt = DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?;
    /// let Some((simplex_key, _)) = dt.simplices().next() else {
    ///     return Ok(());
    /// };
    /// let facet = dt.facet_handle(simplex_key, 0)?;
    /// let _info = dt.flip_k2(facet)?;
    /// # Ok(())
    /// # }
    /// ```
    pub mod pachner {
        pub use crate::flips::{
            BistellarFlipKind, BistellarFlipKindError, FlipDirection, FlipError, RidgeHandle,
            TriangleHandle, TriangleHandleError,
        };
        pub use crate::pachner::{
            PachnerMove, PachnerMoveFeasibility, PachnerMoveResult, PachnerMoves, PachnerProposal,
        };
        pub use crate::tds::{
            EdgeKey, EdgeKeyError, FacetError, FacetHandle, SimplexKey, TopologyOwner,
            TopologyOwnerId, Vertex, VertexKey,
        };
        pub use crate::vertex;
    }

    /// Incremental insertion diagnostics and result types.
    pub mod insertion {
        pub use crate::{
            CavityFillingError, CavityRepairStage, DelaunayRepairErrorKind,
            DelaunayRepairFailureContext, HullExtensionReason, InitialSimplexConstructionError,
            InitialSimplexUnexpectedInsertionStage, InsertionError, InsertionErrorKind,
            InsertionErrorSourceKind, InsertionTopologyValidationContext, NeighborRebuildError,
            NeighborWiringError, SpatialIndexConstructionFailure, TdsConstructionFailure,
            TdsValidationFailure,
        };
        pub use crate::{InsertedVertex, InsertionOutcome, InsertionResult, InsertionStatistics};
    }

    /// Vertex deletion errors and key types.
    ///
    /// Deletion itself is an inherent method on
    /// [`DelaunayTriangulation`], so callers
    /// usually import the triangulation type from
    /// [`prelude::construction`](crate::prelude::construction) and import this
    /// focused prelude only when they need to match deletion-specific failures.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::deletion::{DeleteVertexError, VertexKey};
    /// use slotmap::KeyData;
    ///
    /// let err = DeleteVertexError::VertexNotFound {
    ///     vertex_key: VertexKey::from(KeyData::from_ffi(42)),
    /// };
    /// std::assert_matches!(err, DeleteVertexError::VertexNotFound { .. });
    /// ```
    pub mod deletion {
        pub use crate::tds::VertexKey;
        pub use crate::{DeleteVertexError, TriangulationRepairOperation};
    }

    /// Topological operation outcomes, repair decisions, and lightweight telemetry.
    ///
    /// Import [`DelaunayRepairPolicy`] from `delaunay::prelude::repair`.
    ///
    /// This prelude intentionally overlaps [`prelude::insertion`](crate::prelude::insertion)
    /// for insertion result types: `insertion` groups the complete insertion
    /// error/result workflow, while `operations` groups cross-operation semantic
    /// classification, repair decisions, and suspicion flags.
    pub mod operations {
        pub use crate::{
            InsertedVertex, InsertionOutcome, InsertionResult, InsertionStatistics, RepairDecision,
            RepairSkipReason, SuspicionFlags, TopologicalOperation,
        };
    }

    /// PL-manifold and Delaunay repair, diagnostics, and Level 5 validation.
    ///
    /// ```rust
    /// use delaunay::prelude::repair::{
    ///     FlipNeighborHullExtensionFailureKind, FlipNeighborRepairFailure,
    /// };
    ///
    /// let reason = FlipNeighborHullExtensionFailureKind::DisconnectedVisiblePatch;
    /// std::assert_matches!(
    ///     reason,
    ///     FlipNeighborHullExtensionFailureKind::DisconnectedVisiblePatch
    /// );
    ///
    /// let _ = std::mem::size_of::<FlipNeighborRepairFailure>();
    /// ```
    pub mod repair {
        pub use crate::flips::{
            DelaunayRepairDiagnostics, DelaunayRepairError, DelaunayRepairHeuristicRebuildFailure,
            DelaunayRepairHeuristicRebuildFailureKind, DelaunayRepairHeuristicVertexContext,
            DelaunayRepairOrientationCanonicalizationFailure,
            DelaunayRepairOrientationCanonicalizationFailureKind,
            DelaunayRepairPostconditionFailure, DelaunayRepairStats,
            DelaunayRepairVerificationContext, FlipContextError, FlipEdgeAdjacencyError, FlipError,
            FlipFailureKind, FlipMutationError, FlipNeighborCavityFailureKind,
            FlipNeighborDelaunayValidationFailureKind, FlipNeighborHullExtensionFailureKind,
            FlipNeighborRepairDiagnostics, FlipNeighborRepairFailure, FlipNeighborWiringError,
            FlipOrientationCheckStage, FlipPredicateError, FlipPredicateOperation,
            FlipTriangleAdjacencyError, FlipVertexAdjacencyError, RepairQueueOrder,
            TriangleHandleError,
        };
        pub use crate::repair::{DelaunayCheckPolicy, DelaunayRepairPolicy};
        pub use crate::topology::traits::GlobalTopology;
        pub use crate::{
            DelaunayRepairErrorKind, DelaunayRepairOperation, DelaunayTriangulation,
            DelaunayTriangulationValidationError, DelaunayVerificationError,
            DelaunayVerificationErrorKind, PlManifoldRepairConfig, PlManifoldRepairError,
            PlManifoldRepairRefinementError, PlManifoldRepairStage, PlManifoldRepairStats,
            PlManifoldTdsRepairResult, repair_pl_manifold_tds,
        };
        pub use crate::{
            DelaunayValidationError, DelaunayViolationDetail, DelaunayViolationReport,
            delaunay_violation_report, find_delaunay_violations,
        };
        pub use crate::{
            TopologyGuarantee, Triangulation, ValidationConfigurationError, ValidationPolicy,
        };
    }

    /// End-to-end Delaunay refinement workflow.
    ///
    /// Self-contained: a single `use delaunay::prelude::delaunayize::*`
    /// import brings in [`DelaunayTriangulationBuilder`], [`DelaunayTriangulation`],
    /// and the refinement builder, outcomes, and typed failures.
    ///
    /// Builder state markers are intentionally excluded. Let method chaining infer
    /// the state, or name it through the direct [`crate::delaunayize`] module when
    /// writing a specialized type annotation.
    ///
    /// ```compile_fail,E0432
    /// use delaunay::prelude::delaunayize::StrictDelaunayRefinement;
    /// ```
    ///
    /// ```compile_fail,E0432
    /// use delaunay::prelude::delaunayize::FlipRepairDelaunayRefinement;
    /// ```
    pub mod delaunayize {
        pub use crate::delaunayize::{
            DelaunayRefinementBuilder, DelaunayRepairError, DelaunayRepairHeuristicRebuildFailure,
            DelaunayRepairHeuristicRebuildFailureKind, DelaunayRepairHeuristicVertexContext,
            DelaunayRepairOrientationCanonicalizationFailure,
            DelaunayRepairOrientationCanonicalizationFailureKind,
            DelaunayRepairPostconditionFailure, DelaunayRepairStats,
            DelaunayTriangulationConstructionError, DelaunayizeError, DelaunayizeOutcome,
            DelaunayizeRefinementError, DelaunayizeResult, SimplexDataRestoreError,
            SimplexValidationError,
        };
        pub use crate::{
            DelaunayTriangulation, DelaunayTriangulationBuilder,
            DelaunayTriangulationRefinementError, RefinementError,
        };
    }

    /// Delaunay-level validation APIs, reports, and construction diagnostics.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::validation::ValidationCadence;
    ///
    /// let cadence = ValidationCadence::from_optional_every(Some(32));
    /// assert!(!cadence.should_validate(31));
    /// assert!(cadence.should_validate(32));
    /// ```
    pub mod validation {
        pub use crate::tds::{TdsInvariantKind, TdsInvariantViolation, TdsValidationReport};
        pub use crate::topology::manifold::{ManifoldError, RidgeStarError};
        pub use crate::validation::{DelaunayValidationErrorKind, ValidationCadence};
        pub use crate::validation_report::{InvariantError, InvariantKind, InvariantViolation};
        pub use crate::{
            DelaunayTriangulationRefinementError, DelaunayTriangulationValidationError,
            DelaunayVerificationError, DelaunayVerificationErrorKind, OrientationStage,
            OrientationWitness, RefinementError, SphericalDelaunayValidationError,
            SphericalValidationLayer, TopologyGuarantee,
            TriangulationRealizationIntersectionDetail, TriangulationRealizationSimplexDetail,
            TriangulationRealizationSimplexPairDetail, TriangulationRealizationValidationError,
            TriangulationRealizationValidationErrorKind, TriangulationRealizationValidationReport,
            TriangulationValidationError, TriangulationValidationErrorKind,
            TriangulationValidationReport, ValidationConfigurationError, ValidationPolicy,
        };
        pub use crate::{
            DelaunayValidationError, DelaunayViolationDetail, DelaunayViolationReport,
            delaunay_violation_report, find_delaunay_violations,
        };
    }

    /// Focused exports for collection types used throughout the crate.
    ///
    /// This prelude keeps common map, set, key-map, and small-buffer aliases
    /// convenient without importing every algorithm-specific scratch buffer.
    /// Expert-only buffers remain available from [`crate::collections`]
    /// or the nested [`crate::prelude::collections::algorithm_buffers`] module.
    ///
    /// ```compile_fail
    /// use delaunay::prelude::collections::SimplexRemovalBuffer;
    /// ```
    pub mod collections {
        #[doc(inline)]
        pub use crate::collections::*;
    }

    /// Focused exports for constructing, staging, inspecting, and validating
    /// low-level topology data structures.
    ///
    /// This prelude also exposes [`TopologyOwner`] and [`TopologyOwnerId`] for
    /// proposal and borrowed-view workflows that need runtime topology identity.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::tds::Tds;
    ///
    /// let tds: Tds<(), (), 2> = Tds::empty();
    ///
    /// assert_eq!(tds.number_of_vertices(), 0);
    /// assert_eq!(tds.number_of_simplices(), 0);
    /// ```
    pub mod tds {
        #[doc(inline)]
        pub use crate::tds::*;
    }

    /// Focused exports for geometry types, periodic domains, simplex realizations,
    /// predicates, and measures.
    ///
    /// [`ToroidalDomain`] and [`ToroidalDomainError`] are shared with
    /// [`topology::spaces`] so a parsed domain
    /// can be used for both geometry and topology metadata.
    ///
    /// General vector arithmetic belongs to `la-stack`: declare a direct
    /// dependency and import [`la_stack::Vector`] for `norm` or `norm_squared`.
    /// [`LaError`] is exposed here for inspecting errors returned by Delaunay's
    /// geometry APIs.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::geometry::{ToroidalDomain, ToroidalDomainError};
    /// use delaunay::prelude::topology::spaces::{GlobalTopology, ToroidalConstructionMode};
    ///
    /// # fn main() -> Result<(), ToroidalDomainError> {
    /// let domain = ToroidalDomain::try_new([2.0, 3.0])?;
    /// let topology = GlobalTopology::Toroidal {
    ///     domain,
    ///     mode: ToroidalConstructionMode::Explicit,
    /// };
    /// assert!(topology.is_toroidal());
    /// # Ok(())
    /// # }
    /// ```
    pub mod geometry {
        pub use crate::geometry::{
            coordinate_range::{
                CoordinateRange, CoordinateRangeBound, CoordinateRangeError,
                CoordinateRangeOrdering, InvalidCoordinateValue,
            },
            kernel::{
                AdaptiveKernel, ExactPredicates, FastKernel, Kernel, PeriodicTiePolicy,
                RobustKernel,
            },
            matrix::{LaError, Matrix, MatrixError},
            periodic::{ToroidalDomain, ToroidalDomainError},
            point::Point,
            predicates::{
                InSphere, Orientation, insphere, insphere_distance, insphere_lifted,
                simplex_orientation,
            },
            quality::{
                QualityDegeneracyMeasure, QualityError, QualityNumericOperation,
                QualitySimplexVerticesError, normalized_volume, radius_ratio,
            },
            realization::{
                LabeledSimplexRealization, LabeledSimplexRealizationError, PeriodicSimplexSpan,
                SimplexIntersectionFailure, SimplexIntersectionWitness, SimplexRealizationBuffer,
                axis_aligned_bounding_boxes_overlap, coordinate_range_for_axis,
                periodic_simplex_span, validate_simplex_intersection,
            },
            robust_predicates::{
                ConsistencyResult, InsphereConsistencyError, robust_insphere,
                robust_insphere_checked, verify_insphere_consistency,
            },
            sos::{sos_insphere_sign, sos_orientation_sign},
            traits::coordinate::{
                Coordinate, CoordinateConversionError, CoordinateConversionValue,
                CoordinateIdentity, CoordinateRepresentation, CoordinateValidationError,
                CoordinateValues, DEFAULT_TOLERANCE_F64, DegenerateSimplexReason,
                F64_MANTISSA_DIGITS, FiniteCheck, FiniteCoordinateValue, HashCoordinate,
                OrderedCmp, OrderedEq,
            },
            util::{
                ArrayConversionFailureReason, CircumcenterError, CircumcenterFailureReason,
                DegenerateGeometry, DegenerateMeasure, SurfaceMeasureError, ValueConversionError,
                ValueConversionFailureReason, circumcenter, circumradius, circumradius_with_center,
                facet_measure, inradius, periodic_surface_measure, safe_usize_to_scalar,
                simplex_volume, surface_measure, try_finite_coords, try_finite_scalar,
            },
        };
    }

    /// Focused exports for core algorithms.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::algorithms::{LocateError, locate};
    /// use delaunay::prelude::geometry::{AdaptiveKernel, Coordinate, Point};
    /// use delaunay::prelude::tds::Tds;
    ///
    /// # fn main() -> Result<(), delaunay::prelude::geometry::CoordinateConversionError> {
    /// let tds: Tds<(), (), 2> = Tds::empty();
    /// let kernel = AdaptiveKernel::new();
    /// let point = Point::try_from([0.0, 0.0])?;
    ///
    /// std::assert_matches!(
    ///     locate(&tds, &kernel, &point, None),
    ///     Err(LocateError::EmptyTriangulation)
    /// );
    /// # Ok(())
    /// # }
    /// ```
    pub mod algorithms {
        #[doc(inline)]
        pub use crate::algorithms::*;
    }

    /// Focused exports for telemetry, trace sampling and opt-in debug helpers.
    ///
    /// Telemetry, collectors, [`DuplicateDetectionMetrics`] snapshots and trace
    /// options are always available. Enable
    /// `count-allocations` for `measure_with_result` and `diagnostics` for the
    /// violation helper. Structured validation reports remain in
    /// [`prelude::validation`](crate::prelude::validation).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::diagnostics::ConstructionTelemetry;
    ///
    /// let telemetry = ConstructionTelemetry::default();
    /// assert!(!telemetry.has_data());
    /// ```
    pub mod diagnostics {
        #[cfg(feature = "diagnostics")]
        #[cfg_attr(docsrs, doc(cfg(feature = "diagnostics")))]
        pub use crate::debug_print_first_delaunay_violation;
        #[cfg(feature = "count-allocations")]
        #[cfg_attr(docsrs, doc(cfg(feature = "count-allocations")))]
        pub use crate::diagnostics::measure_with_result;
        pub use crate::diagnostics::{
            BatchLocalRepairTrigger, ConstructionTelemetry, DuplicateDetectionCollector,
            DuplicateDetectionMetrics, LocalRepairSample, TraceOptions,
        };
    }

    /// Focused exports for generic simplicial-complex export data.
    ///
    /// These records are intended for notebooks, visualization tools, ML
    /// pipelines, and downstream crates that want stable vertex/simplex ids
    /// without depending on storage-local TDS handles.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::construction::{
    ///     DelaunayResult, DelaunayTriangulationBuilder, vertex,
    /// };
    /// use delaunay::prelude::export::VISUALIZATION_SCHEMA;
    ///
    /// # fn main() -> DelaunayResult<()> {
    /// let vertices = vec![
    ///     vertex![0.0, 0.0]?,
    ///     vertex![1.0, 0.0]?,
    ///     vertex![0.0, 1.0]?,
    /// ];
    /// let triangulation = DelaunayTriangulationBuilder::new(&vertices).build()?;
    /// let export = triangulation.to_visualization_data()?;
    ///
    /// assert_eq!(export.metadata.schema, VISUALIZATION_SCHEMA);
    /// # Ok(())
    /// # }
    /// ```
    pub mod export {
        pub use crate::geometry::traits::coordinate::InvalidCoordinateValue;
        pub use crate::io::visualization::{
            AdjacencyRecord, PeriodicVisualizationData, SimplexRecord, VISUALIZATION_SCHEMA,
            VISUALIZATION_SCHEMA_VERSION, ValidatedVisualizationData, VertexRecord,
            VisualizationData, VisualizationDataValidationError, VisualizationExportError,
            VisualizationMetadata, VisualizationTopologyGuarantee, VisualizationTopologyKind,
        };
    }

    /// Convenience re-exports for common **read-only** workflows (topology traversal, adjacency,
    /// ridge views, simplex barycenters, convex-hull extraction, and common input types).
    ///
    /// This prelude mirrors [`crate::query`]. Standalone predicates such as
    /// [`insphere`] belong to [`crate::prelude::geometry`].
    ///
    /// Includes:
    /// - Topology traversal: [`DelaunayTriangulation::facets`], [`DelaunayTriangulation::ridges`],
    ///   [`DelaunayTriangulation::edges`], [`DelaunayTriangulation::incident_edges`],
    ///   [`DelaunayTriangulation::simplex_neighbors`]
    /// - Fast repeated queries: [`DelaunayTriangulation::incidence`], [`DelaunayTriangulation::build_edge_index`],
    ///   [`DelaunayTriangulation::build_simplex_neighbor_index`], and composite
    ///   [`DelaunayTriangulation::adjacency`] / [`TriangulationAdjacency`]
    /// - Zero-allocation geometry accessors: [`DelaunayTriangulation::vertex_coords`],
    ///   [`DelaunayTriangulation::simplex_vertices`]
    /// - Owner-bound conflict queries: [`ConflictRegion`](crate::query::ConflictRegion),
    ///   [`ConflictSimplexView`](crate::query::ConflictSimplexView), and
    ///   [`CavityBoundary`](crate::query::CavityBoundary); query failures use
    ///   [`crate::prelude::algorithms`]
    /// - Local-editing coordinates: [`Triangulation::simplex_barycenter`] and
    ///   [`SimplexBarycenterError`]
    /// - Convex hull extraction: [`ConvexHull::try_from_triangulation`]
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::collections::HashSet;
    ///
    /// use delaunay::prelude::query::{JaccardComputationError, jaccard_index};
    ///
    /// # fn main() -> Result<(), JaccardComputationError> {
    /// let a: HashSet<_> = [1, 2, 3].into_iter().collect();
    /// let b: HashSet<_> = [3, 4].into_iter().collect();
    ///
    /// let score = jaccard_index(&a, &b)?;
    /// assert!((score - 0.25).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub mod query {
        #[doc(inline)]
        pub use crate::query::*;
    }

    /// Focused exports for generating fixture data in doctests, integration tests,
    /// examples, and benchmarks.
    ///
    /// This module is intentionally separate from [`prelude::query`](crate::prelude::query)
    /// so read-only traversal imports do not need to imply random data generation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::generators::{
    ///     CoordinateRange, RandomPointGenerationError, generate_random_points_in_range_seeded,
    /// };
    /// use delaunay::prelude::geometry::Point;
    ///
    /// # fn main() -> Result<(), RandomPointGenerationError> {
    /// let range = CoordinateRange::try_new(0.0_f64, 1.0)?;
    /// let points: Vec<Point<3>> =
    ///     generate_random_points_in_range_seeded(4, range, 42)?;
    ///
    /// assert_eq!(points.len(), 4);
    /// # Ok(())
    /// # }
    /// ```
    pub mod generators {
        pub use crate::TopologyGuarantee;
        pub use crate::construction::InsertionOrderStrategy;
        pub use crate::geometry::coordinate_range::{
            CoordinateRange, CoordinateRangeBound, CoordinateRangeError, CoordinateRangeOrdering,
            InvalidCoordinateValue,
        };
        pub use crate::geometry::util::{
            InvalidPositiveScalar, RandomPointCount, RandomPointCountError,
            RandomPointGenerationError, RandomTriangulationBuilder,
            RandomTriangulationBuilderError, generate_grid_points,
            generate_poisson_points_in_range, generate_random_points_in_ball,
            generate_random_points_in_ball_seeded, generate_random_points_in_range,
            generate_random_points_in_range_seeded, generate_random_points_periodic,
            generate_random_triangulation_in_range,
            generate_random_triangulation_in_range_with_topology, scaled_bounds_by_point_count,
            try_generate_poisson_points, try_generate_random_points,
            try_generate_random_points_seeded, try_generate_random_triangulation,
            try_generate_random_triangulation_with_topology,
        };
    }

    /// Focused exports for Hilbert ordering and quantization utilities.
    ///
    /// For repeated operations, parse bounds once with [`CoordinateRange::try_new`]
    /// and pass the range to the `*_in_range` helpers.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use delaunay::prelude::ordering::{HilbertBitDepth, HilbertError, try_hilbert_sorted_indices};
    ///
    /// let coords = [[0.9_f64, 0.9], [0.1, 0.1], [0.5, 0.5]];
    /// let bits = HilbertBitDepth::try_new(8)?;
    /// let order = try_hilbert_sorted_indices(&coords, (0.0, 1.0), bits)?;
    ///
    /// assert_eq!(order.len(), coords.len());
    /// # Ok::<(), HilbertError>(())
    /// ```
    pub mod ordering {
        pub use crate::core::util::{
            HilbertBitDepth, HilbertError, HilbertQuantizedBatch, HilbertQuantizedVec,
            MAX_HILBERT_BITS, hilbert_index_in_range, hilbert_indices_prequantized,
            hilbert_quantize_batch_in_range, hilbert_quantize_in_range,
            hilbert_sort_by_stable_in_range, hilbert_sort_by_unstable_in_range,
            hilbert_sorted_indices_in_range, try_hilbert_index, try_hilbert_quantize,
            try_hilbert_sort_by_stable, try_hilbert_sort_by_unstable, try_hilbert_sorted_indices,
        };
        pub use crate::geometry::coordinate_range::{CoordinateRange, CoordinateRangeError};
    }

    /// Topology validation & analysis utilities.
    pub mod topology {
        /// Construct, edit, and check intrinsically glued 2D surfaces.
        pub mod triangle_gluing {
            pub use crate::topology::triangle_gluing::{
                CellId, Cells, Component, Edge, EdgeId, EdgeUse, Edit, Triangle, TriangleGluing,
                TriangleGluingError, TriangleId, VertexId,
            };
        }

        /// Euler characteristics, link checks and topology classification.
        ///
        /// The `euler` module supports qualified calls. Whole-stack validation
        /// lives in [`crate::prelude::validation`].
        pub mod validation {
            pub use crate::topology::TopologyGuarantee;
            pub use crate::topology::characteristics::{
                FVector, TopologyCheckResult, TopologyClassification, classify_triangulation,
                count_boundary_simplices, count_simplices, euler, euler_characteristic,
                expected_chi_for, validate_triangulation_euler,
            };
            pub use crate::topology::manifold::{
                BoundaryFacetClassification, ManifoldError, RidgeStarError,
                classify_boundary_facet, validate_closed_boundary, validate_ridge_links,
                validate_ridge_links_for_simplices, validate_vertex_links,
            };
            pub use crate::topology::ridge::{
                RidgeCandidate, RidgeCandidateError, RidgeLinkView, RidgeQuery, RidgeView,
            };
            pub use crate::topology::traits::{
                GlobalTopology, GlobalTopologyModelError, TopologicalSpace, TopologyError,
                TopologyKind, ToroidalConstructionMode,
            };
        }

        /// Topological space models, lifted identities and coordinate backends.
        pub mod spaces {
            pub use crate::topology::spaces::{
                EuclideanSpace, LiftedLinkEdge, LiftedVertexId, SphericalMetric, SphericalPoint,
                SphericalPointError, ToroidalSpace,
            };
            pub use crate::topology::traits::{
                GlobalTopology, GlobalTopologyModelError, TopologicalSpace, TopologyError,
                TopologyKind, ToroidalConstructionMode, ToroidalDomain, ToroidalDomainError,
            };
        }
    }
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    pub(crate) mod repair_fixtures;
    mod tracing_support;

    use tracing::Level;
    use tracing::subscriber::with_default;
    use tracing_subscriber::filter::Targets;
    use tracing_subscriber::prelude::*;
    use tracing_subscriber::{Layer, Registry, fmt as tracing_fmt, registry};

    use std::process::Command;
    use std::sync::{Arc, Mutex};
    use std::{
        assert_matches, env,
        io::{self, Write, sink},
        thread,
    };
    pub(crate) use tracing_support::test_tracing;

    use crate::core::test_support::standard_simplex_vertices;
    use crate::geometry::kernel::{AdaptiveKernel, ExactPredicates};
    use crate::geometry::matrix::LaError;
    use crate::{
        DelaunayTriangulation, PlManifoldRepairConfig, PlManifoldRepairError,
        PlManifoldRepairStage, PlManifoldRepairStats, PlManifoldTdsRepairResult,
        TriangulationBuildFailure, TriangulationBuilder,
        core::{
            adjacency::TriangulationAdjacency, edge::EdgeKey, simplex::Simplex, tds::Tds,
            vertex::Vertex,
        },
        geometry::{
            Point, algorithms::convex_hull::ConvexHull, kernel::FastKernel, util::CircumcenterError,
        },
        prelude::delaunayize::{
            DelaunayTriangulationConstructionError, DelaunayizeError, DelaunayizeOutcome,
            DelaunayizeRefinementError, SimplexDataRestoreError, SimplexValidationError,
        },
        prelude::repair::{
            DelaunayCheckPolicy, DelaunayRepairError, DelaunayRepairPolicy, DelaunayRepairStats,
            DelaunayTriangulation as RepairDelaunayTriangulation, FlipContextError, FlipError,
            RepairQueueOrder, TopologyGuarantee,
        },
        prelude::*,
        triangulation::Triangulation,
        vertex,
    };

    #[cfg(feature = "count-allocations")]
    use allocation_counter::measure;

    #[cfg(feature = "count-allocations")]
    use std::hint::black_box;

    /// Builds a fresh standard simplex, with the origin followed by the basis vertices.
    pub(crate) fn standard_delaunay_simplex<const D: usize>()
    -> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>
    where
        AdaptiveKernel<f64>: ExactPredicates<D>,
    {
        DelaunayTriangulation::builder(&standard_simplex_vertices())
            .build()
            .expect("standard simplex build should succeed")
    }

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);
    impl Write for Log {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Capture only the requested target for synchronous diagnostic assertions.
    pub(crate) fn capture_trace<R>(
        target: &'static str,
        level: Level,
        operation: impl FnOnce() -> R,
    ) -> (R, String) {
        let filter = Targets::new().with_target(target, level);
        capture_filtered_trace(filter, operation)
    }

    /// Exercise the subscriber's real metadata filter, including event kind and fields.
    pub(crate) fn capture_filtered_trace<R>(
        filter: impl Layer<Registry> + Send + Sync + 'static,
        operation: impl FnOnce() -> R,
    ) -> (R, String) {
        let log = Log::default();
        let writer = log.clone();
        let subscriber = registry().with(filter).with(
            tracing_fmt::layer()
                .without_time()
                .with_ansi(false)
                .with_writer(move || writer.clone()),
        );
        let result = with_default(subscriber, operation);
        let output = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
        (result, output)
    }

    /// Dropping the test writer must restore the subscriber that was active before capture.
    #[test]
    fn test_writer_restores_the_callers_subscriber() {
        let ((), log) = capture_trace("delaunay::test_scope", Level::INFO, || {
            tracing::info!(target: "delaunay::test_scope", "before test writer");
            {
                let _tracing = test_tracing("warn");
                tracing::info!(target: "delaunay::test_scope", "inside test writer");
            }
            tracing::info!(target: "delaunay::test_scope", "after test writer");
        });
        assert!(log.contains("before test writer"), "{log}");
        assert!(!log.contains("inside test writer"), "{log}");
        assert!(log.contains("after test writer"), "{log}");
    }

    /// Compare unobserved and fully traced execution with the same switch.
    pub(crate) fn check_retired_switch(name: &str, check: impl Fn()) {
        with_retired_switch(name, || {
            check();
            let subscriber = tracing_fmt()
                .with_max_level(Level::TRACE)
                .with_writer(sink)
                .finish();
            with_default(subscriber, check);
        });
    }

    /// Exercise the retired switch in isolation, including first-use caches.
    /// No process environment is mutated in the parallel test runner.
    pub(crate) fn with_retired_switch(name: &str, check: impl FnOnce()) {
        const CHILD: &str = "DELAUNAY_TEST_SWITCH_CHILD";
        if env::var(CHILD).as_deref() == Ok(name) {
            check();
            return;
        }
        let thread = thread::current();
        let test = thread.name().expect("named unit test");
        let output = Command::new(env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(CHILD, name)
            .env(name, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{test} with {name} failed\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    // =============================================================================
    // TYPE SAFETY TESTS
    // =============================================================================

    #[test]
    fn normal_types() {
        const fn assert_normal<T: Send + Sync + Unpin>() {}

        assert_normal::<Point<3>>();
        assert_normal::<Vertex<(), 3>>();
        assert_normal::<Simplex<(), 4>>();
        assert_normal::<Tds<(), (), 4>>();
        assert_normal::<Triangulation<FastKernel<f64>, (), (), 3>>();
        assert_normal::<DelaunayTriangulation<FastKernel<f64>, (), (), 3>>();
        assert_normal::<TriangulationBuilder<FastKernel<f64>, (), (), 3>>();
        assert_normal::<DelaunayRefinementBuilder<FastKernel<f64>, (), (), 3>>();
        assert_normal::<ConvexHull<(), 3>>();
        assert_normal::<EdgeKey<3>>();
        assert_normal::<TriangulationAdjacency<'static, 3>>();
        assert_normal::<DelaunayizeOutcome>();
        assert_normal::<DelaunayizeError>();
        assert_normal::<RefinementError<u8, DelaunayizeError>>();
        assert_normal::<DelaunayizeRefinementError<FastKernel<f64>, (), (), 3>>();
        assert_normal::<TriangulationBuildFailure<(), (), 3>>();
        assert_normal::<DelaunayTriangulationRefinementError<FastKernel<f64>, (), (), 3>>();
        assert_normal::<DelaunayRepairError>();
        assert_normal::<DelaunayRepairStats>();
        assert_normal::<PlManifoldRepairError>();
        assert_normal::<PlManifoldRepairRefinementError<(), (), 3>>();
        assert_normal::<PlManifoldRepairStage>();
        assert_normal::<PlManifoldRepairStats<(), (), 3>>();
        assert_normal::<PlManifoldRepairConfig>();
        assert_normal::<PlManifoldTdsRepairResult<(), (), 3>>();
        assert_normal::<SimplexDataRestoreError>();
        assert_normal::<SimplexValidationError>();
        assert_normal::<DelaunayError>();
        assert_normal::<DelaunayTriangulationConstructionError>();
    }

    #[test]
    fn circumcenter_error_clones_linear_algebra_source() {
        let source = LaError::non_finite_input_matrix(1, 2);
        let error = CircumcenterError::LinearAlgebraFailure { source };

        assert_eq!(error.clone(), error);
        assert!(error.to_string().contains("Linear algebra"));
    }

    #[test]
    fn la_errors_map_to_public_circumcenter_errors() {
        let unsupported = CircumcenterError::from(LaError::unsupported_dimension(9, 7));
        assert_eq!(
            unsupported,
            CircumcenterError::UnsupportedMatrixDimension {
                requested: 9,
                max: 7,
            }
        );

        let index_error = CircumcenterError::from(LaError::index_out_of_bounds(3, 4, 2));
        assert_eq!(
            index_error,
            CircumcenterError::MatrixError {
                source: MatrixError::OutOfBounds {
                    row: 3,
                    column: 4,
                    dimension: 2,
                },
            }
        );
    }

    #[test]
    fn prelude_collections_exports() {
        // Test that we can use the collections from the prelude
        let mut map: FastHashMap<u64, usize> = FastHashMap::default();
        map.insert(123, 456);
        assert_eq!(map.get(&123), Some(&456));

        let mut set: FastHashSet<u64> = FastHashSet::default();
        set.insert(789);
        assert!(set.contains(&789));

        let mut buffer: SmallBuffer<i32, 8> = SmallBuffer::new();
        buffer.push(42);
        assert_eq!(buffer.len(), 1);

        // Test capacity helpers
        let map_with_cap = fast_hash_map_with_capacity::<u64, usize>(100);
        assert!(map_with_cap.capacity() >= 100);

        let set_with_cap = fast_hash_set_with_capacity::<u64>(50);
        assert!(set_with_cap.capacity() >= 50);

        // Test domain-specific public types can be instantiated
        let _neighbors: SimplexNeighborsMap = SimplexNeighborsMap::default();
        let _vertex_simplices: VertexToSimplicesMap = VertexToSimplicesMap::default();
    }

    #[test]
    fn prelude_repair_exports() {
        let vertices = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];
        let dt: RepairDelaunayTriangulation<_, (), (), 2> =
            RepairDelaunayTriangulation::builder(&vertices)
                .build()
                .unwrap();

        assert!(dt.verify_via_flip_predicates().is_ok());
        assert!(dt.is_valid_delaunay().is_ok());

        let stats = DelaunayRepairStats::default();
        assert_eq!(stats.flips_performed, 0);
        let order = RepairQueueOrder::Fifo;
        assert_matches!(order, RepairQueueOrder::Fifo);
        assert_eq!(
            DelaunayRepairPolicy::default(),
            DelaunayRepairPolicy::EveryInsertion
        );
        assert_eq!(DelaunayCheckPolicy::default(), DelaunayCheckPolicy::EndOnly);

        let err = DelaunayRepairError::from(FlipError::DegenerateSimplex);
        assert_matches!(err, DelaunayRepairError::Flip { .. });
        let context_err = FlipContextError::ReplacementPeriodicOffsetCountMismatch {
            simplex_count: 1,
            offset_count: 0,
        };
        assert_matches!(
            context_err,
            FlipContextError::ReplacementPeriodicOffsetCountMismatch { .. }
        );
        let topo = TopologyGuarantee::PLManifold;
        assert_matches!(topo, TopologyGuarantee::PLManifold);
    }

    #[test]
    fn prelude_quality_exports() {
        // Test that quality functions are accessible from prelude
        let vertices = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];
        let dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Get a simplex to test quality functions
        let (simplex_key, _) = dt.simplices().next().unwrap();

        // Test that quality functions are accessible
        let ratio = radius_ratio(dt.as_triangulation(), simplex_key).unwrap();
        assert!(ratio > 0.0);

        let norm_vol = normalized_volume(dt.as_triangulation(), simplex_key).unwrap();
        assert!(norm_vol > 0.0);
    }

    #[test]
    fn test_prelude_kernel_exports() {
        // Test that kernel types and predicates are accessible from prelude
        let fast_kernel = FastKernel::<f64>::new();
        let robust_kernel = RobustKernel::<f64>::new();

        // Test 2D orientation predicate
        let triangle = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0]).expect("finite point coordinates"),
        ];

        let fast_orientation = fast_kernel.orientation(&triangle).unwrap();
        assert_ne!(fast_orientation, 0, "Triangle should be non-degenerate");

        let robust_sign = robust_kernel.orientation(&triangle).unwrap();
        assert_eq!(fast_orientation, robust_sign, "Both kernels should agree");

        // Test collinear detection
        let collinear = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([2.0, 0.0]).expect("finite point coordinates"),
        ];
        assert_eq!(
            fast_kernel.orientation(&collinear).unwrap(),
            0,
            "Collinear points should have zero orientation"
        );

        // Test in_sphere predicate
        let inside_point = Point::try_new([0.25, 0.25]).expect("finite point coordinates");
        let result = fast_kernel.in_sphere(&triangle, &inside_point).unwrap();
        assert_eq!(result, 1, "Point should be inside circumcircle");

        let outside_point = Point::try_new([2.0, 2.0]).expect("finite point coordinates");
        let result = fast_kernel.in_sphere(&triangle, &outside_point).unwrap();
        assert_eq!(result, -1, "Point should be outside circumcircle");
    }

    #[test]
    fn test_prelude_core_types() {
        // Test that core types are accessible and work from prelude
        // Point construction
        let p1 = Point::try_new([0.0, 0.0, 0.0]).expect("finite point coordinates");
        let p2 = Point::try_new([1.0, 0.0, 0.0]).expect("finite point coordinates");
        assert_ne!(p1, p2);

        // Vertex construction via the fallible smart constructor.
        let v1: Vertex<(), 3> = vertex!([0.0, 0.0, 0.0]).unwrap();
        let v2: Vertex<(), 3> = vertex!([1.0, 0.0, 0.0]).unwrap();
        assert_ne!(v1.point(), v2.point());

        // DelaunayTriangulation construction
        let vertices = vec![
            vertex![0.0, 0.0, 0.0].unwrap(),
            vertex![1.0, 0.0, 0.0].unwrap(),
            vertex![0.0, 1.0, 0.0].unwrap(),
            vertex![0.0, 0.0, 1.0].unwrap(),
        ];
        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();
        assert_eq!(dt.number_of_vertices(), 4);
        assert_eq!(dt.number_of_simplices(), 1);

        // Access Triangulation and simplex query types
        let tri = dt.as_triangulation();
        assert_eq!(tri.number_of_vertices(), 4);
        assert_eq!(tri.number_of_simplices(), 1);

        // Iterate over simplices
        for (simplex_key, _simplex) in tri.simplices() {
            assert!(tri.simplex(simplex_key).is_some());
        }
    }

    #[test]
    fn test_prelude_point_location() {
        // Test that point location algorithms are accessible
        let vertices = vec![
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];
        let dt: DelaunayTriangulation<_, (), (), 2> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // Test locate via the owning triangulation.
        let query_point = Point::try_new([0.3, 0.3]).expect("finite point coordinates");
        let result = dt.locate(&query_point, None);
        assert!(result.is_ok());

        // Result should be a LocateResult
        match result.unwrap() {
            LocateResult::InsideSimplex(_)
            | LocateResult::OnFacet { .. }
            | LocateResult::OnEdge { .. }
            | LocateResult::OnVertex(_) => { /* expected or acceptable */ }
            LocateResult::Outside => panic!("Point should be inside triangulation"),
        }

        // Test outside point
        let outside_point = Point::try_new([10.0, 10.0]).expect("finite point coordinates");
        let result = dt.locate(&outside_point, None);
        assert!(result.is_ok());
    }

    #[test]
    fn test_prelude_geometry_types() {
        // Test Point with Coordinate trait
        let p = Point::try_new([1.0_f64, 2.0_f64, 3.0_f64]).expect("finite point coordinates");
        assert!((p.coords()[0] - 1.0_f64).abs() < f64::EPSILON);
        assert!((p.coords()[1] - 2.0_f64).abs() < f64::EPSILON);
        assert!((p.coords()[2] - 3.0_f64).abs() < f64::EPSILON);

        // Test predicates are accessible
        let triangle = [
            Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
            Point::try_new([0.0, 1.0]).expect("finite point coordinates"),
        ];

        // simplex_orientation is exported from predicates
        let orientation = simplex_orientation(&triangle).unwrap();
        assert_ne!(orientation, Orientation::DEGENERATE);

        // Test insphere predicate
        let test_point = Point::try_new([0.25, 0.25]).expect("finite point coordinates");
        let result = insphere(&triangle, test_point).unwrap();
        assert_eq!(result, InSphere::INSIDE);
    }

    #[test]
    fn test_prelude_convex_hull() {
        // Test that convex hull operations are accessible
        let vertices = vec![
            vertex![0.0, 0.0, 0.0].unwrap(),
            vertex![1.0, 0.0, 0.0].unwrap(),
            vertex![0.0, 1.0, 0.0].unwrap(),
            vertex![0.0, 0.0, 1.0].unwrap(),
        ];
        let dt: DelaunayTriangulation<_, (), (), 3> =
            DelaunayTriangulation::builder(&vertices).build().unwrap();

        // ConvexHull type should be accessible
        let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        assert_eq!(hull.number_of_facets(), 4); // Tetrahedron has 4 faces

        // Test point visibility
        let outside_point = Point::try_new([2.0, 2.0, 2.0]).expect("finite point coordinates");
        let is_outside = hull.is_point_outside(&outside_point).unwrap();
        assert!(is_outside);

        let inside_point = Point::try_new([0.25, 0.25, 0.25]).expect("finite point coordinates");
        let is_outside = hull.is_point_outside(&inside_point).unwrap();
        assert!(!is_outside);
    }

    // =============================================================================
    // ALLOCATION COUNTING TESTS
    // =============================================================================

    /// Run these with `just test-unit-features`.
    #[cfg(feature = "count-allocations")]
    #[test]
    fn basic_alloc_counting() {
        // Test a trivial operation that should not allocate
        let result = measure(|| {
            let x = 1 + 1;
            assert_eq!(x, 2);
        });

        // Assert that the returned struct has the expected fields
        // Available fields: count_total, count_current, count_max, bytes_total, bytes_current, bytes_max
        // For a trivial operation, we expect zero allocations
        assert_eq!(
            result.count_total, 0,
            "Expected zero total allocations for trivial operation, found: {}",
            result.count_total
        );
        assert_eq!(
            result.bytes_total, 0,
            "Expected zero total bytes allocated for trivial operation, found: {}",
            result.bytes_total
        );

        // Also check that current allocations are zero (no leaked allocations)
        assert_eq!(
            result.count_current, 0,
            "Expected zero current allocations after trivial operation, found: {}",
            result.count_current
        );
        assert_eq!(
            result.bytes_current, 0,
            "Expected zero current bytes allocated after trivial operation, found: {}",
            result.bytes_current
        );
    }

    #[cfg(feature = "count-allocations")]
    #[test]
    fn alloc_counting_with_vec() {
        // Keep the allocation observable even when optimized, then drop it
        // inside the measurement so current allocation counts return to zero.
        let result = measure(|| {
            drop(black_box(vec![1_i32, 2, 3, 4, 5]));
        });

        // For this operation, we expect some allocations
        assert!(
            result.count_total > 0,
            "Expected some allocations for Vec creation, found: {}",
            result.count_total
        );
        assert!(
            result.bytes_total > 0,
            "Expected some bytes allocated for Vec creation, found: {}",
            result.bytes_total
        );

        // After the operation, current allocations should be zero (Vec was dropped)
        assert_eq!(
            result.count_current, 0,
            "Expected zero current allocations after Vec drop, found: {}",
            result.count_current
        );
        assert_eq!(
            result.bytes_current, 0,
            "Expected zero current bytes after Vec drop, found: {}",
            result.bytes_current
        );

        // Max values should be at least as large as total (they track peak usage)
        assert!(
            result.count_max >= result.count_total,
            "Max count should be >= total count"
        );
        assert!(
            result.bytes_max >= result.bytes_total,
            "Max bytes should be >= total bytes"
        );
    }
}
