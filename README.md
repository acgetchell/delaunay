# delaunay

[![DOI](https://badgen.net/badge/DOI/10.5281%2Fzenodo.16931097/blue)](https://doi.org/10.5281/zenodo.16931097)
[![Crates.io](https://badgen.net/crates/v/delaunay)](https://crates.io/crates/delaunay)
[![Downloads](https://badgen.net/crates/d/delaunay)](https://crates.io/crates/delaunay)
[![License](https://badgen.net/github/license/acgetchell/delaunay)](https://github.com/acgetchell/delaunay/blob/main/LICENSE)
[![Docs.rs](https://docs.rs/delaunay/badge.svg)](https://docs.rs/delaunay)
[![CI][ci-badge]][ci-workflow]
[![codecov](https://codecov.io/gh/acgetchell/delaunay/graph/badge.svg?token=WT7qZGT9bO)](https://codecov.io/gh/acgetchell/delaunay)
[![Codacy Code Quality][codacy-badge]][codacy-dashboard]
[![Clippy][clippy-badge]][clippy-workflow]
[![CodeQL][codeql-badge]][codeql-workflow]
[![Semgrep][semgrep-badge]][semgrep-workflow]
[![Audit dependencies][audit-badge]][audit-workflow]
[![OSV-Scanner][osv-badge]][osv-workflow]
[![Gitleaks][gitleaks-badge]][gitleaks-workflow]
[![zizmor][zizmor-badge]][zizmor-workflow]

D-dimensional [Delaunay triangulations] and [convex hulls][Convex hulls] in [Rust], with exact predicates,
deterministic degeneracy handling, explicit topology validation, and bistellar flips for finite point sets.

Security checks include source analysis, Rust and Python dependency audits, secret scanning, and GitHub Actions security analysis.
See [SECURITY.md][security-policy] for supported versions and private vulnerability reporting.

![S² Delaunay triangulation with 160 points][readme-hero]

## Contents

- [Introduction](#-introduction)
- [Use this crate for](#use-this-crate-for)
- [API at a glance](#api-at-a-glance)
- [Quickstart](#-quickstart)
  - [Migrating from earlier versions][migration-guide]
- [Features](#-features)
- [Scientific Basis](#-scientific-basis)
- [Validation Model](#-validation-model)
- [Documentation Map](#readme-documentation-map)
- [Ecosystem](#-ecosystem)
- [Benchmarking](#-benchmarking)
- [Limitations and Open Issues](#readme-limitations-and-open-issues)
- [Project History](#-project-history)
- [Contributing](#-contributing)
- [Citation](#-citation)
- [References](#-references)
- [AI Agents](#-ai-agents)
- [License](#-license)

## 📐 Introduction

Rust crate providing D-dimensional [Delaunay triangulations] and [convex hulls][Convex hulls]
constructed with a [PL-manifold] (default) or [pseudomanifold][Pseudomanifold] guarantee on finite
point sets. Euclidean construction is explicitly tested in 2D through 5D, periodic toroidal
construction is validated on T² and for compact T³ inputs, and bounded spherical S²/S³ construction
is available as a prototype. Uses [exact predicates] and [Simulation of Simplicity] for robustness and
degeneracy handling, and [Hilbert curve]s for deterministic insertion ordering and efficient spatial indexing.
Provides an explicit [5-level validation hierarchy][Construction and Validation Guide] on individual elements,
combinatorial consistency, intrinsic PL topology, valid realization in the active
model, and geometric predicates such as Delaunay. Allows for the complete set of [Pachner moves] up to D=5
using bistellar flips, vertex insertion and deletion, and the conversion of non-Delaunay
triangulations into Delaunay triangulations via bounded flip/rebuilds. Auxiliary data may be stored
directly in vertices and simplices with external [secondary maps][Secondary maps] provided for
vertex- and simplex-keyed algorithm use. Versioned snapshots support persistence with validation
on load. Written in safe Rust with no unsafe code.

<!-- Keep this compatibility anchor stable. -->
<!-- markdownlint-disable-next-line MD033 -->
<a id="use-this-crate-when"></a>

## Use this crate for

- Delaunay triangulations or convex hulls in 2D through 5D.
- Exact predicates and deterministic SoS handling for degenerate inputs.
- PL-manifold checks and explicit topology guarantees.
- PL-manifold-aware editing via bistellar flips and bounded Delaunay repair.
- General triangulations with validated geometry and topology independent of the Delaunay property.
- Typed construction, insertion, validation, topology, and repair diagnostics.
- Valid-realization checks for Euclidean, toroidal, and spherical models independent of Delaunay predicates.
- Validation reports that separate element, combinatorial, intrinsic topology, realization, and
  geometric-predicate failures.

This is not a replacement for full meshing packages such as [CGAL], TetGen, or Gmsh when you need
constrained Delaunay triangulations, direct Voronoi extraction, out-of-core meshing, GPU/parallel
meshing, or production-scale dynamic remeshing.

## API at a glance

The geometric API separates three owners: `Tds` validates elements and connectivity
through Levels 1–2, `Triangulation` adds topology and realization through Levels 3–4,
and `DelaunayTriangulation` adds the Level 5 Delaunay contract. Use `Triangulation`
for general geometric editing and `DelaunayTriangulation` when operations must
preserve the Delaunay property.

Use these public entry points with the linked recipes and runnable examples.
The full [import selector][import-selector] stays in the API documentation.
Here, `dt` is a `DelaunayTriangulation` and `tri` is a `Triangulation`.

| Capability | Public entry points | Learn by doing |
|---|---|---|
| Construction and configuration | `DelaunayTriangulationBuilder`, `TriangulationBuilder` | [Recipe][construction-recipe] |
| Insertion and vertex deletion | `dt.insert_with_statistics()`, `dt.delete_vertex()` | [Lifecycle example][lifecycle-example] |
| Payloads, checkpoints, JSON, export | `Vertex`, `Simplex`, `prelude::checkpoint` | [JSON][data-example]; [export][mesh-export-guide] |
| Queries, quality, and hulls | `dt.locate()`, `radius_ratio()`, `ConvexHull` | [Example][hull-example] |
| Repair and Pachner editing | `DelaunayRefinementBuilder`, `PachnerMoves` | [Repair][repair-example]; [editing][pachner-example] |
| Intrinsic 2D surfaces with parallel or loop edges | `TriangleGluing` | [Topology guide][triangle-gluing-guide] |
| Toroidal/spherical construction | `.try_toroidal()`, `SphericalDelaunayBuilder` | [Torus][toroidal-example]; [sphere][spherical-example] |
| Validation and diagnostics | `dt.validate()`, `dt.validation_report()`, `tri.realization_report()` | [Guide][Construction and Validation Guide] |

Toroidal construction covers `T^2` and compact `T^3`; spherical construction is a
bounded `S^2`/`S^3` prototype. These library workflows use default features. The
[diagnostics example][diagnostics-example] requires `diagnostics`; the notebook/binary
workflow below requires `cli`. [Checkpoint contracts][checkpoint-guide] describe
versioned persistence; `dt.to_visualization_data()` creates a detached export.

Use `build_triangulation()` when construction should stop at Levels 1–4, or
`build()` for a Delaunay result. For Pachner editing, consume a Delaunay owner
with `into_triangulation()`, edit the `Triangulation`, and use
`DelaunayRefinementBuilder` to certify or repair Level 5 afterward. Point location
and general vertex editing have geometry-specific restrictions; see
[scope and limitations][limitations-guide] before choosing a model or operation.

## 🚀 Quickstart

Upgrading an existing project? Follow the [version-by-version migration guide][migration-guide].

Choose the path that matches your use case:

- Consume the crate as a Rust library when your application needs D-dimensional Delaunay
  triangulations, convex hulls, validation, or local-editing APIs.
- Use the repository notebook and binary workflow when you want to generate JSON or PNG artifacts,
  reproduce the README image, or explore larger point clouds interactively.

### Rust library

Add the crate to your project:

```bash
cargo add delaunay
```

- Rust 1.101.0 or newer. The minimum supported version is declared in
  `Cargo.toml`, while `rust-toolchain.toml` pins the exact repository toolchain.
- `f64` coordinates for caller-facing construction, predicate, validation, and generator APIs.

```rust
use delaunay::prelude::construction::{DelaunayResult, DelaunayTriangulationBuilder, vertex};

fn main() -> DelaunayResult<()> {
    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
    ];

    let dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    assert_eq!(dt.dim(), 3);
    assert_eq!(dt.number_of_vertices(), 4);
    dt.validate()?;
    Ok(())
}
```

For runnable Rust workflows spanning toroidal and spherical construction,
auxiliary data, serialization, insertion statistics, deletion, queries,
quality metrics, and explicit flips, see the
[`examples/` coverage index][examples-guide].

### Notebook and binary

From a repository checkout, follow
[prerequisite setup](https://github.com/acgetchell/delaunay/blob/main/CONTRIBUTING.md#getting-started),
then discover every command and run the Rust examples:

```bash
just
just examples
```

For interactive exploration:

```bash
just notebook-setup
just notebook
```

`just notebook-setup` installs the uv-managed notebook dependency group, and `just notebook`
launches JupyterLab at the repository root. Open [`notebooks/00_quickstart.ipynb`][quickstart-notebook]; the
notebook uses the opt-in `delaunay` binary as the engine, loads generic simplicial-complex
visualization and convex-hull JSON, and writes a transparent preview under
`target/notebooks/00_quickstart/`.
The Cargo `cli` feature enables the `delaunay` and `pachner-stress` binaries and their Rust
dependencies. It is off by default. The Python notebook environment is installed separately.
The [reviewer artifact guide][artifact-guide] and paper-claim mapping consume
this visual-inspection workflow without duplicating its implementation.
For validation-layer failure visuals, open
[`notebooks/01_validation.ipynb`][validation-notebook];
it runs `delaunay validation-demo` and renders generated validation figures for docs and papers.
The quickstart and validation notebooks can run the CLI through Cargo. The
[`S²` hero notebook][spherical-notebook] requires a prebuilt binary. All three
honor `DELAUNAY_BINARY` and otherwise look in Cargo's `perf` output directory.
To build the binary and run the quickstart headlessly, use the following commands.

```bash
cargo build --locked --profile perf --features cli --bin delaunay
just notebook-execute
```

For scriptable artifacts, `just run` selects the `delaunay` binary. You can also
run it directly with Cargo. Both commands below work without Jupyter.

```bash
cargo run --locked --profile perf --features cli --bin delaunay -- validation-demo
just run generate visualization \
  --dimension 3 --vertices 1000 --distribution ball --seed 873 \
  --output target/notebooks/00_quickstart/visualization_3d.json
```

The `delaunay` binary writes JSON to stdout unless you specify `--output`.
File output replaces a new or regular destination atomically after serialization
and flush succeed. Both binaries reject destination symlinks and allow symlinked
parent directories. Errors go to stderr. The binaries exit with 0 on success,
2 for argument syntax errors and 1 for semantic or execution failures.
See the [benchmark guide][benchmarks-guide] for `pachner-stress` and its live CSV output.

## ✨ Features

- [x] Batch construction controls for insertion order, deduplication, repair cadence, and deterministic
  retries.
- [x] Complete set of bistellar flip / [Pachner moves] through D=5 on `Triangulation`, plus bounded
  Delaunay repair.
- [x] Configurable predicate kernels: `AdaptiveKernel` by default for deterministic SoS tie-breaking,
  `RobustKernel` for exact diagnostics and higher-dimensional fallbacks, and `FastKernel` for a lean
  filtered-exact path that preserves degeneracy signals through D ≤ 6.
- [x] D-dimensional [Convex hulls] and [Delaunay triangulations].
- [x] Euclidean construction and periodic `T^2`/`T^3` image-point quotients through
  `DelaunayTriangulationBuilder`.
- [x] Exact predicates, stack-allocated linear algebra through [la-stack], and deterministic SoS
  degeneracy handling.
- [x] Focused public preludes for common construction, query, geometry, repair, topology, and diagnostic
  workflows.
- [x] General `Triangulation` construction, queries, Euclidean vertex editing, and persistence through
  Levels 1–4, with explicit refinement to a `DelaunayTriangulation` when Level 5 is required.
- [x] Geometry measures and simplex quality metrics such as simplex volume, inradius, radius ratio, and
  normalized volume, plus Jaccard set-similarity diagnostics.
- [x] Incremental insertion, insertion statistics, and transactional `delete_vertex` rollback on failed
  repair/canonicalization.
- [x] JSON-exportable simplicial-complex primitives with stable vertex/simplex UUIDs for notebooks and
  downstream analysis tools.
- [x] [Jupyter] notebook interface for quickstart visualization, generated JSON artifacts, and README
  hero image reproduction.
- [x] Optional Cargo feature gates for allocation counting, diagnostics, benchmark logging, and slow
  correctness tests.
- [x] PL-manifold validation by default, with pseudomanifold checks available as an explicit opt-out.
- [x] Prototype spherical `S^2`/`S^3` construction through `SphericalDelaunayBuilder`, with
  Level 3 Intrinsic PL Topology, spherical Level 4 realization checks, and spherical Level 5
  empty-cap predicate checks.
- [x] Safe Rust: `#![forbid(unsafe_code)]`.
- [x] Versioned [JSON] snapshots with [payload and restoration limits][restoration-guide].
- [x] Topology-aware simplex barycenters for local-editing workflows, including periodic image-point
  lifting and canonicalization.
- [x] Vertex/simplex payloads plus secondary maps for caller-owned algorithm state.

See the [changelog][changelog] for released changes and [GitHub issues][issues] for planned work.

## 🧪 Scientific Basis

The crate separates the abstract simplicial complex, its coordinate realization,
and the Delaunay predicate contract through the five validation levels below.
The [scientific basis overview][scientific-basis-guide] connects API selection,
supported geometric models, numerical assumptions, and methods to their sources.
It also distinguishes correctness evidence from performance measurements.

For the detailed contracts, see [`docs/construction_and_validation.md`][Construction and Validation Guide],
[`docs/invariants.md`][invariants-guide], [`docs/topology.md`][topology-guide],
[`docs/numerical_robustness_guide.md`][exact predicates],
[`docs/limitations.md`][limitations-guide], and [`benches/README.md`][benchmarks-guide].

## ✅ Validation Model

| Level | Validates | Primary API |
|---|---|---|
| 1 | Element Validity: vertex, simplex, facet, coordinate, and local-object invariants | `is_valid()` / element reports |
| 2 | Combinatorial Consistency: TDS incidence, adjacency, indexes, and stored orientation | `is_valid_structure()` / `structure_report()` |
| 3 | Intrinsic PL Topology: manifold links, components, Euler consistency, and orientability | `is_valid_topology()` / `topology_report()` |
| 4 | Valid Realization: affine-chart validity or bounded spherical simplex nondegeneracy, by backend | `is_valid_realization()` / `realization_report()` |
| 5 | Geometric Predicates: Delaunay and future geometry-specific optimality predicates | `is_valid_delaunay()` / `delaunay_report()` |
| 1-5 | Cumulative diagnostics | `dt.validate()` / `dt.validation_report()` |

`TopologyGuarantee` controls which Level 3 Intrinsic PL Topology invariants are enforced. `ValidationPolicy`
controls when cumulative Levels 1–4 audits run during incremental insertion. Level 4 realization validation is
backend-specific: Euclidean and toroidal paths validate affine-chart realizations, with toroidal
checks lifted to periodic covering-space charts, while the spherical prototype validates simplices on
`S^D \subset R^(D+1)`. Level 5 geometric predicates are likewise
backend-specific: Euclidean/toroidal Delaunay paths use empty-circumsphere predicates, while the
spherical prototype uses the empty-cap / ambient-hull-facet predicate. Use
`dt.as_triangulation().validate_realization()` when you want
cumulative Levels 1-4 validation for ordinary triangulations. `dt.as_triangulation().realization_report()`
returns simplex keys, simplex UUIDs, and offending vertex keys/UUIDs for Level 4 repair planning. The default is
PL-manifold topology with explicit full-validation
checkpoints. Layer-local APIs use `is_valid()` for unambiguous element/TDS owners, `is_valid_*`
for higher-level fast-fail checks, and `*_diagnostic` / `*_report` for diagnostics; cumulative
APIs use `validate()` / `validation_report()`.
`orientation_witness()` exposes the supported 2D/3D Level 3 orientability certificate directly.

For generated failure pictures, public test anchors, and diagnostics for each layer, run
[`notebooks/01_validation.ipynb`][validation-notebook]. For the paper-facing mathematical
exposition, see the [manuscript source][validation-paper-source] and
[reviewer PDF][validation-paper] in acgetchell/Papers.

<!-- Keep this explicit anchor stable across GitHub and rustdoc rendering. -->
<!-- markdownlint-disable-next-line MD033 -->
<a id="readme-documentation-map"></a>

## 🗺️ Documentation Map

- [API Design][api-design-guide] - construction, vertex lifecycle, and explicit Pachner moves.
- [Artifact Guide][artifact-guide] - v0.8.0 reviewer reproduction paths, claim map, evidence, and limits.
- [Benchmarks][benchmarks-guide] - Criterion suites, perf-profile workflow, release summaries, and canary sizes.
- [Code Organization][code-organization-guide] - Architecture hub with links to module maps, focused preludes, and file layout.
- [Construction and Validation Guide] - Proof-bearing construction, validation hierarchy, and policy configuration.
- [Construction and Validation Paper][validation-paper] - Reviewer-facing architecture paper.
- [Diagnostics][diagnostics-guide] - Structured reports, telemetry, and tracing targets.
- [Examples and Notebooks][examples-guide] - Coverage map for runnable Rust workflows and visual computational artifacts.
- [GitHub Issues][issues] - Feature requests, bug reports, and release tracking.
- [Invariants][invariants-guide] - Topological and geometric invariants enforced by the crate.
- [Limitations][limitations-guide] - Supported dimensions, predicate limits, toroidal modes, and feature gaps.
- [Mesh Export][mesh-export-guide] - Stable UUID-based simplicial-complex export for notebooks and downstream tools.
- [Numerical Robustness Guide][exact predicates] - Predicate kernels, SoS, retry, and repair behavior.
- [Orientation Spec][orientation-spec] - Coherent combinatorial and geometric orientation rules.
- [Performance Report][performance-report] - Legacy release-to-release benchmark evidence without a retained artifact bundle.
- [Property Testing][property-testing-guide] - Tested invariants, configuration, and failure reproduction.
- [Releasing][releasing-guide] - Changelog, benchmark, and publish workflow.
- [Scientific Basis][scientific-basis-guide] - API selection, scientific scope, assumptions, methods, and supporting sources.
- [Topology][topology-guide] - Level 3 Intrinsic PL Topology validation, orientability, and global topology models.
- [Workflows][workflows-guide] - Practical recipes for construction, repair, toroidal domains, payloads, and flips.

Within this crate, `src/core/tds/` owns the checked TDS, `src/triangulation/` owns general
triangulations and topology editing, and `src/delaunay/` owns Delaunay construction, refinement,
and maintenance. `src/geometry/` supplies predicates and geometric helpers; `src/topology/`
supplies topology models and checks. See [Code Organization][code-organization-guide] for the ownership map.

## 🧩 Ecosystem

`delaunay` is part of a Rust research ecosystem with public libraries and shared development tooling:

- [`causal-triangulations`](https://crates.io/crates/causal-triangulations) - downstream CDT research crate built on
  Delaunay-backed geometry primitives.
- [`la-stack`](https://crates.io/crates/la-stack) - stack-allocated linear algebra, exact rational determinants, and exact linear solves.
- [`markov-chain-monte-carlo`](https://crates.io/crates/markov-chain-monte-carlo) - composable Metropolis-Hastings sampling and proposal interfaces.
- [`research-repo-tools`](https://github.com/acgetchell/research-repo-tools) - shared Python tooling for development, validation, and releases.

## 📈 Benchmarking

Benchmarking follows the same invariant-first model as the rest of the crate:
first confirm the measured workflow maintains the scientific invariants, then
compare same-machine performance, then publish curated release evidence. A fast
run that violates triangulation, predicate, topology, or diagnostic invariants
is a failed run, not a performance improvement.

See [CONTRIBUTING.md][contributing-guide] for local validation and CI checks.

Performance-sensitive work uses Criterion suites and same-machine baselines:

```bash
just performance-local  # Fresh current/baseline comparison

# Or measure absolute performance, then render without measuring again:
just bench-latest
just bench-perf-summary
```

See the legacy [`docs/performance.md`][performance-report] report for historical,
provenance-limited release evidence and [`benches/README.md`][benchmarks-guide]
for benchmark selection, fixture sizes, baseline workflows, and large-scale
profiling guidance.

Release PRs publish a compact per-case snapshot from the validated retained
`run.json` and `evidence.json` files. The per-case ratios are descriptive summaries.
The generated full report retains every benchmark result represented in that
bundle. The version labels below identify the measured revisions. During release
preparation, the previous snapshot remains in place until the candidate's
evidence is acquired and promoted.

<!-- PERFORMANCE_RELEASE_TABLE:BEGIN -->

Complete run: `4045fd56b9eeb632ab730c4e1700eed87c897425fc4c5579c204a97c2ea0024d`.

Trial 1 of this complete run (separate trial; no pooled significance claim).

Selected trial run (CSV/plot identity): `d982cc4c205ebfd51df77d4cd14a0bca4b0cdb55448b17d1eaf2d918516dc3e0`. Statistic: median. Unit: ns. Confidence level: 95%.

- Baseline v0.8.4: baseline phase, v0.8.4, revision 0ae37e2b7aed0559c97c5aa8a46871e7383c0f60.
- Current v0.8.5: current phase, v0.8.5 working-tree snapshot based on commit 526566589d899eeb5b5cd04cd9523ff1fa766188; measured source SHA-256
  7ef0dbfee443eb33ef5ae6c03159d77093e482e1cd8f20fe276405a15f9aa0a9.

| Case | Baseline v0.8.4 | Current v0.8.5 | Baseline / current |
| --- | --- | --- | --- |
| 2D construction (500 vertices) | 4.70189e+07<br>[4.69742e+07, 4.71633e+07] | 4.6485e+07<br>[4.64085e+07, 4.65877e+07] | 1.01149 |
| 3D construction (100 vertices) | 3.81963e+07<br>[3.8082e+07, 3.83753e+07] | 3.81808e+07<br>[3.81274e+07, 3.83228e+07] | 1.00041 |
| 4D construction (30 vertices) | 9.93606e+07<br>[9.93009e+07, 9.94318e+07] | 1.02849e+08<br>[1.0157e+08, 1.03622e+08] | 0.966087 |
| 5D construction (12 vertices) | 2.27595e+07<br>[2.25598e+07, 2.30618e+07] | 2.24918e+07<br>[2.23805e+07, 2.25379e+07] | 1.0119 |

Intervals are recorded marginal timing intervals; ratios are point estimates, with no ratio intervals or significance claims.
Ratio is numerator time / denominator time; greater than one means less denominator time.

- Baseline / current: ratio; numerator = Baseline v0.8.4; denominator = Current v0.8.5.

Selection coverage:

- Baseline v0.8.4: 4 selected; 0 unavailable rows; 169 phase cases omitted. Complete evidence is retained independently.
- Current v0.8.5: 4 selected; 0 unavailable rows; 169 phase cases omitted. Complete evidence is retained independently.
- [Complete run evidence][rrt-performance-link-1]
- [Evidence envelope][rrt-performance-link-2]
- [Selected timings CSV](https://github.com/acgetchell/delaunay/blob/v0.8.5/docs/assets/bench/release-performance.csv)

[rrt-performance-link-1]:
  <https://github.com/acgetchell/delaunay/blob/v0.8.5/docs/performance-runs/runs/4045fd56b9eeb632ab730c4e1700eed87c897425fc4c5579c204a97c2ea0024d/run.json>

[rrt-performance-link-2]:
  <https://github.com/acgetchell/delaunay/blob/v0.8.5/docs/performance-runs/runs/4045fd56b9eeb632ab730c4e1700eed87c897425fc4c5579c204a97c2ea0024d/evidence.json>

<!-- PERFORMANCE_RELEASE_TABLE:END -->

<!-- Keep this explicit anchor stable across GitHub and rustdoc rendering. -->
<!-- markdownlint-disable-next-line MD033 -->
<a id="readme-limitations-and-roadmap"></a>
<!-- markdownlint-disable-next-line MD033 -->
<a id="readme-limitations-and-open-issues"></a>

## 🛣️ Limitations and Open Issues

| Model | Current construction scope | Important limits |
|---|---|---|
| Euclidean | Broad 2D–5D coverage; built-in point-driven construction through D=6. | 6D coverage is more limited; cost rises with dimension. |
| Intrinsic 2D | Explicit triangle gluings with caller-assigned edge identities. | Coordinate-free surface validation and editing. |
| Toroidal | Periodic image-point quotients on `T^2` and compact `T^3`. | `T^4`/`T^5` construction fails fast. |
| Spherical | Bounded `S^2`/`S^3` construction through a separate builder. | Points must enclose the origin; general mutable integration is future work. |

Caller-facing coordinates are finite `f64`. Built-in exact predicates and complete SoS tie-breaking
are available together for 1 ≤ D ≤ 6. In dimension zero, the in-sphere test has no coordinate to
perturb. Higher-dimensional robust fallbacks do not extend the `ExactPredicates` construction
contract. See the [Numerical Robustness Guide][exact predicates] for filter and fallback details.

Point location currently requires Euclidean geometry. General `Triangulation` vertex insertion and
deletion are also Euclidean; periodic edits use chart-bound Pachner proposals. The toroidal builder
canonicalizes coordinates and applies deterministic perturbations of at most approximately `2^-32`
of each domain period, preserving vertex UUIDs and payloads.

Construction is single-threaded and in-memory. Constrained Delaunay triangulations, direct Voronoi
extraction, concurrent topology mutation, GPU/out-of-core construction, full spherical integration,
and hyperbolic triangulation semantics remain future work. Notebook visualization and JSON export
are available; a native Rust plotting or viewer layer is not provided.

See [operational limits][limitations-guide] for the supported scope and
[GitHub issues][issues] for work on these gaps.

## 🚧 Project History

This crate was originally maintained in
[`oovm/shape-rs`](https://github.com/oovm/shape-rs) through
[version `0.1.0`](https://docs.rs/delaunay/0.1.0/delaunay/).

Starting with version `0.3.4`, maintenance transferred to
[this repository](https://github.com/acgetchell/delaunay), which hosts a
rewritten d-dimensional implementation focused on computational geometry research.

## 🤝 Contributing

See [CONTRIBUTING.md][contributing-guide] for prerequisite setup, checks, fixes, tests, security scans,
PR preparation, documentation, benchmarking, and release support. Community expectations
live in [CODE_OF_CONDUCT.md][code-of-conduct]. AI assistants should follow [AGENTS.md][agent-guide].

## 📚 Citation

If you use this software in academic work or downstream research software, cite the Zenodo DOI and
include the software metadata from [CITATION.cff][citation-metadata].

- DOI: <https://doi.org/10.5281/zenodo.16931097>
- Citation metadata: [CITATION.cff][citation-metadata]

```bibtex
@software{getchell_delaunay,
  author = {Adam Getchell},
  title = {delaunay: A d-dimensional Delaunay triangulation library},
  doi = {10.5281/zenodo.16931097},
  url = {https://github.com/acgetchell/delaunay}
}
```

For version, release date, and ORCID, use `CITATION.cff` in the installed crate or the matching `vX.Y.Z` tag.
The [current project metadata][citation-metadata] tracks the main branch.

## 🔎 References

For academic references and bibliographic citations used throughout the library, see [REFERENCES.md][references-guide].

This includes foundational work on:

- Delaunay triangulations and convex hulls.
- Robust geometric predicates and exact arithmetic.
- Simulation of Simplicity.
- PL-manifold topology and Pachner moves.

<!-- Preserve links to the former AI-assisted Development heading. -->
<!-- markdownlint-disable-next-line MD033 -->
<a id="-ai-assisted-development"></a>

## 🤖 AI Agents

AI coding assistants should read [AGENTS.md][agent-guide]
before proposing or applying changes. See [CONTRIBUTING.md][ai-development-guide]
for the repository's AI-assisted development note.

## 📜 License

This project is licensed under the [BSD 3-Clause License](https://github.com/acgetchell/delaunay/blob/main/LICENSE).

---

[Rust]: https://rust-lang.org
[audit-badge]: https://github.com/acgetchell/delaunay/actions/workflows/audit.yml/badge.svg?branch=main
[audit-workflow]: https://github.com/acgetchell/delaunay/actions/workflows/audit.yml
[ci-badge]: https://github.com/acgetchell/delaunay/actions/workflows/ci.yml/badge.svg?branch=main
[ci-workflow]: https://github.com/acgetchell/delaunay/actions/workflows/ci.yml
[clippy-badge]: https://github.com/acgetchell/delaunay/actions/workflows/rust-clippy.yml/badge.svg?branch=main
[clippy-workflow]: https://github.com/acgetchell/delaunay/actions/workflows/rust-clippy.yml
[codacy-badge]: https://app.codacy.com/project/badge/Grade/3cad94f994f5434d877ae77f0daee692
[codacy-dashboard]: https://app.codacy.com/gh/acgetchell/delaunay/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade
[semgrep-badge]: https://github.com/acgetchell/delaunay/actions/workflows/semgrep-sarif.yml/badge.svg?branch=main
[semgrep-workflow]: https://github.com/acgetchell/delaunay/actions/workflows/semgrep-sarif.yml
[codeql-badge]: https://github.com/acgetchell/delaunay/actions/workflows/codeql.yml/badge.svg?branch=main
[codeql-workflow]: https://github.com/acgetchell/delaunay/actions/workflows/codeql.yml
[gitleaks-badge]: https://github.com/acgetchell/delaunay/actions/workflows/gitleaks.yml/badge.svg?branch=main
[gitleaks-workflow]: https://github.com/acgetchell/delaunay/actions/workflows/gitleaks.yml
[osv-badge]: https://github.com/acgetchell/delaunay/actions/workflows/osv.yml/badge.svg?branch=main
[osv-workflow]: https://github.com/acgetchell/delaunay/actions/workflows/osv.yml
[zizmor-badge]: https://github.com/acgetchell/delaunay/actions/workflows/zizmor.yml/badge.svg?branch=main
[zizmor-workflow]: https://github.com/acgetchell/delaunay/actions/workflows/zizmor.yml
[CGAL]: https://www.cgal.org/
[Convex hulls]: https://en.wikipedia.org/wiki/Convex_hull
[Delaunay triangulations]: https://en.wikipedia.org/wiki/Delaunay_triangulation
[exact predicates]: https://github.com/acgetchell/delaunay/blob/main/docs/numerical_robustness_guide.md
[Hilbert curve]: https://en.wikipedia.org/wiki/Hilbert_curve
[Jupyter]: https://jupyter.org/
[JSON]: https://www.json.org/json-en.html
[la-stack]: https://crates.io/crates/la-stack
[Pachner moves]: https://en.wikipedia.org/wiki/Pachner_move
[PL-manifold]: https://en.wikipedia.org/wiki/Piecewise_linear_manifold
[Pseudomanifold]: https://en.wikipedia.org/wiki/Pseudomanifold
[readme-hero]: https://raw.githubusercontent.com/acgetchell/delaunay/main/docs/assets/readme/delaunay_spherical_readme.png
[Secondary maps]: https://github.com/acgetchell/delaunay/blob/main/docs/USING_TRIANGULATIONS.md#builder-api-auxiliary-vertex-and-simplex-data
[Simulation of Simplicity]:
  <https://github.com/acgetchell/delaunay/blob/main/docs/numerical_robustness_guide.md#identity-based-sos-perturbation-via-canonical-vertex-ordering>
[Construction and Validation Guide]: https://github.com/acgetchell/delaunay/blob/main/docs/construction_and_validation.md

<!-- Repository guides follow main so links work in both GitHub and included rustdoc. -->
[agent-guide]: https://github.com/acgetchell/delaunay/blob/main/AGENTS.md
[ai-development-guide]: https://github.com/acgetchell/delaunay/blob/main/CONTRIBUTING.md#ai-assisted-development
[api-design-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/api_design.md
[artifact-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/archive/ARTIFACT.md
[benchmarks-guide]: https://github.com/acgetchell/delaunay/blob/main/benches/README.md
[changelog]: https://github.com/acgetchell/delaunay/blob/main/CHANGELOG.md
[checkpoint-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/construction_and_validation.md#owner-checkpoint-manifests
[citation-metadata]: https://github.com/acgetchell/delaunay/blob/main/CITATION.cff
[code-of-conduct]: https://github.com/acgetchell/delaunay/blob/main/CODE_OF_CONDUCT.md
[code-organization-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/code_organization.md
[contributing-guide]: https://github.com/acgetchell/delaunay/blob/main/CONTRIBUTING.md
[construction-recipe]: https://github.com/acgetchell/delaunay/blob/main/docs/USING_TRIANGULATIONS.md#builder-api-the-happy-path
[data-example]: https://github.com/acgetchell/delaunay/blob/main/examples/data_and_serialization.rs
[diagnostics-example]: https://github.com/acgetchell/delaunay/blob/main/examples/diagnostics.rs
[diagnostics-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/diagnostics.md
[examples-guide]: https://github.com/acgetchell/delaunay/blob/main/examples/README.md
[hull-example]: https://github.com/acgetchell/delaunay/blob/main/examples/triangulation_and_hull.rs
[import-selector]: https://docs.rs/delaunay/latest/delaunay/#which-import-do-i-need
[invariants-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/invariants.md
[issues]: https://github.com/acgetchell/delaunay/issues
[limitations-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/limitations.md
[lifecycle-example]: https://github.com/acgetchell/delaunay/blob/main/examples/dynamic_lifecycle.rs
[mesh-export-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/mesh_export.md
[restoration-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/construction_and_validation.md#level-4-adapter-workflows
[migration-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/MIGRATING.md
[orientation-spec]: https://github.com/acgetchell/delaunay/blob/main/docs/orientation_spec.md
[pachner-example]: https://github.com/acgetchell/delaunay/blob/main/examples/topology_editing.rs
[performance-report]: https://github.com/acgetchell/delaunay/blob/main/docs/performance.md
[property-testing-guide]: https://github.com/acgetchell/delaunay/blob/main/tests/README.md#property-tests
[quickstart-notebook]: https://github.com/acgetchell/delaunay/blob/main/notebooks/00_quickstart.ipynb
[references-guide]: https://github.com/acgetchell/delaunay/blob/main/REFERENCES.md
[releasing-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/RELEASING.md
[repair-example]: https://github.com/acgetchell/delaunay/blob/main/examples/delaunayize_repair.rs
[scientific-basis-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/scientific_basis.md
[security-policy]: https://github.com/acgetchell/delaunay/blob/main/SECURITY.md
[spherical-example]: https://github.com/acgetchell/delaunay/blob/main/examples/spherical_construction.rs
[spherical-notebook]: https://github.com/acgetchell/delaunay/blob/main/notebooks/02_spherical_hero.ipynb
[topology-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/topology.md
[triangle-gluing-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/topology.md#intrinsic-2d-triangle-gluings
[toroidal-example]: https://github.com/acgetchell/delaunay/blob/main/examples/toroidal_construction.rs
[validation-notebook]: https://github.com/acgetchell/delaunay/blob/main/notebooks/01_validation.ipynb
[validation-paper]: https://github.com/acgetchell/Papers/blob/main/delaunay-validation/validation.pdf
[validation-paper-source]: https://github.com/acgetchell/Papers/blob/main/delaunay-validation/validation.tex
[workflows-guide]: https://github.com/acgetchell/delaunay/blob/main/docs/USING_TRIANGULATIONS.md
