# Project Structure

This document maps the repository layout and top-level packaging shape. For
module ownership inside `src/`, see [`module_map.md`](module_map.md). For
development guidance, start with [`../dev/README.md`](../dev/README.md); for
developer commands, see [`../dev/commands.md`](../dev/commands.md).

## Directory Snapshot

The tree below is a human-maintained orientation aid, not a generated artifact.
Refresh it when files or major directories move.

```text
delaunay/
├── .cargo/
│   └── config.toml
├── .config/
│   └── nextest.toml
├── .github/
│   ├── actions/
│   ├── ISSUE_TEMPLATE/
│   ├── settings/
│   └── workflows/
├── benches/
│   ├── common/
│   ├── allocation_hot_paths.rs
│   ├── checkpoint_serialization.rs
│   ├── ci_performance_suite.rs
│   ├── circumsphere_containment.rs
│   ├── circumsphere_queries.rs
│   ├── cold_path_predicates.rs
│   ├── construction_scaling.rs
│   ├── delaunay_repair.rs
│   ├── delete_vertex.rs
│   ├── hull_queries.rs
│   ├── insertion_rollback.rs
│   ├── locate.rs
│   ├── math_kernels.rs
│   ├── memory_footprint.rs
│   ├── pachner_stress.rs
│   ├── pl_manifold_repair.rs
│   ├── realization_validation.rs
│   ├── tds_clone.rs
│   ├── topology_guarantee_construction.rs
│   ├── traversal.rs
│   └── validation_components.rs
├── docs/
│   ├── assets/
│   ├── architecture/
│   │   ├── README.md
│   │   ├── module_map.md
│   │   ├── module_patterns.md
│   │   ├── prelude_reference.md
│   │   └── project_structure.md
│   ├── archive/
│   │   ├── la_stack_adoption.md
│   │   ├── tooling_adoption.md
│   │   └── performance/
│   │       ├── data/
│   │       ├── insertion_rollback_performance.md
│   │       └── kernel_comparisons.md
│   ├── archives/
│   │   └── changelog/
│   ├── dev/
│   │   ├── README.md
│   │   └── upstream_integration.md
│   ├── performance-runs/
│   ├── templates/
│   ├── MIGRATING.md
│   ├── RECOVERING_RELEASES.md
│   ├── RELEASING.md
│   ├── USING_TRIANGULATIONS.md
│   ├── api_design.md
│   ├── code_organization.md
│   ├── construction_and_validation.md
│   ├── diagnostics.md
│   ├── invariants.md
│   ├── limitations.md
│   ├── mesh_export.md
│   ├── numerical_robustness_guide.md
│   ├── orientation_spec.md
│   ├── performance.md
│   ├── performance_current.md
│   ├── property_testing_summary.md
│   ├── scientific_basis.md
│   └── topology.md
├── examples/
├── notebooks/
│   ├── 00_quickstart.ipynb
│   ├── 01_validation.ipynb
│   └── 02_spherical_hero.ipynb
├── src/
│   ├── bin/
│   │   ├── delaunay/
│   │   │   ├── cli_output.rs
│   │   │   ├── config.rs
│   │   │   ├── generate.rs
│   │   │   ├── main.rs
│   │   │   ├── spherical_hero.rs
│   │   │   └── validation_demo.rs
│   │   ├── pachner_stress/
│   │   │   ├── config.rs
│   │   │   └── main.rs
│   │   └── shared/
│   │       ├── cli_output.rs
│   │       └── vertex_count.rs
│   ├── core/
│   ├── delaunay/
│   ├── geometry/
│   ├── io/
│   ├── topology/
│   ├── triangulation/
│   └── lib.rs
├── tests/
│   ├── semgrep/
│   ├── tooling/
│   ├── proptest_*.rs
│   ├── mesh_export.rs
│   ├── pachner_roundtrip.rs
│   ├── prelude_exports.rs
│   └── regressions.rs
├── tooling/
│   ├── README.md
│   ├── examples.toml
│   ├── profiling-inputs.toml
│   ├── release-assets.toml
│   ├── release-evidence.toml
│   ├── release-workflow.toml
│   └── python/
│       ├── README.md
│       ├── benchmark_history.py
│       ├── benchmark_models.py
│       ├── benchmark_utils.py
│       ├── notebook_utils.py
│       ├── notebook_validation.py
│       ├── notebook_validation_rendering.py
│       ├── notebook_visualization.py
│       ├── performance_artifacts.py
│       └── profiling_metadata.py
├── AGENTS.md
├── Cargo.toml
├── Cargo.lock
├── README.md
├── REFERENCES.md
├── justfile
├── pyproject.toml
├── rust-toolchain.toml
├── rustfmt.toml
├── semgrep.yaml
└── uv.lock
```

To generate a full tree locally:

```bash
git --no-pager ls-files | LC_ALL=C sort | \
  LC_ALL=C tree -a --charset UTF-8 --dirsfirst --noreport \
    -I 'target|.git|**/*.png|**/*.svg' -F --fromfile
```

When `tree` is unavailable, use a read-only `find` command:

```bash
find . -type f \( -name "*.rs" -o -name "*.md" -o -name "*.toml" -o -name "*.yml" -o -name "*.yaml" \) | LC_ALL=C sort
```

## Top-Level Areas

- [`tooling/`](../../tooling/README.md) contains workflow configuration.
  See [upstream integration](../dev/upstream_integration.md) for the roles of
  la-stack, RRT and the modules in `tooling/python/`.
- `src/` contains the Rust library plus feature-gated artifact and diagnostic binaries.
  See [`module_map.md`](module_map.md) for ownership and layering.
- `tests/` contains integration tests, property tests, regression tests, and
  repository-owned Semgrep fixtures.
- `benches/` contains Criterion benchmark harnesses, shared benchmark fixtures,
  and performance-result documentation. Timing-based measurements belong here,
  not in unit tests.
- `examples/` contains copyable, compile-checked Rust API workflows.
- `notebooks/` contains reproducible visualization and analysis workflows that
  orchestrate the Rust CLI. The combined public-workflow coverage map lives in
  `examples/README.md`.
- `docs/archive/ARTIFACT.md` retains the historical v0.8.0 reviewer artifact guide.
  Active manuscript sources, reviewer PDFs, pinned figure inputs, and build
  tooling live in [acgetchell/Papers](https://github.com/acgetchell/Papers/tree/main/delaunay-validation).
  Scientific notebooks, renderers, and canonical assets remain in Delaunay.
- `docs/` contains user documentation, contributor guidance, architecture
  references, archived design notes, and templates.
- `docs/dev/` contains operational rules for agents and contributors, indexed
  by [`../dev/README.md`](../dev/README.md).
- `docs/architecture/` contains focused architecture references.
- `.github/` contains issue templates, workflow definitions, and
  repository-integrated automation.

## Packaging And Tooling Shape

- `Cargo.toml` uses an explicit package allowlist so crates.io artifacts carry
  the public library surface, examples, benchmarks, integration tests, and
  active documentation without bundling CI-only tooling or archived notes.
- `docs/archive/ARTIFACT.md` is a repository-only historical reviewer signpost.
  Its commands and evidence refer to the original v0.8.0 GitHub/Zenodo release
  snapshot, which retains the paper sources and build tooling for that release.
- `rust-toolchain.toml` pins the MSRV toolchain and uses a lean profile with
  only repository-required components.
- `pyproject.toml` owns Python dependencies, the exact shared tooling pin,
  uv/Cargo tool declarations, and consumer validation/release configuration.
  The root environment and lockfile support software tooling and notebooks;
  manuscript dependencies and TeX tools are declared in acgetchell/Papers.
- `justfile` is the command entry point. Architecture docs should link to
  [`../dev/README.md`](../dev/README.md) or
  [`../dev/commands.md`](../dev/commands.md) rather than repeating command
  matrices.

## Special Purpose Areas

- `tests/semgrep/` mirrors repository-owned rule fixtures. Normal Semgrep scans
  exclude those fixture violations; `just semgrep-test` validates the rules.
- `docs/archives/changelog/` stores completed minor release series.
- `docs/archive/` stores historical plans, performance evidence, and old
  design notes. Do not update archived docs as active guidance unless an
  explicit archive-maintenance task asks for it.
- `baseline-artifact/` and `baseline-artifacts/` are ignored local benchmark
  baseline paths used by performance comparison tooling.
