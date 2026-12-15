# Documentation

These guides describe the current `delaunay` crate. Follow
[GitHub issues](https://github.com/acgetchell/delaunay/issues) for planned work and release tracking.

## Start here

- [Migrating from earlier versions](MIGRATING.md) covers import changes, dependency upgrades and validation behavior.
- [`scientific_basis.md`](scientific_basis.md): API selection, scientific scope, assumptions, and method/source map.
- [`archive/ARTIFACT.md`](archive/ARTIFACT.md): v0.8.0 reviewer reproduction paths, claim map, evidence, and limits.
- [`../examples/README.md`](../examples/README.md): public-workflow coverage across runnable Rust examples and notebooks.
- [`api_design.md`](api_design.md): construction, vertex lifecycle, and Pachner move APIs.
- [`topology.md`](topology.md): Level 3 Intrinsic PL Topology invariants and coordinate-free 2D triangle gluings.
- [`construction_and_validation.md`](construction_and_validation.md): proof-bearing construction, the five validation levels, and their configuration.
- [Validation manuscript](https://github.com/acgetchell/Papers/tree/main/delaunay-validation): source and reviewer PDF for the validation architecture paper.
- [`diagnostics.md`](diagnostics.md): opt-in diagnostic helpers, structured reports, and debug switches.
- [`mesh_export.md`](mesh_export.md): stable simplicial-complex export schema for notebooks and downstream tools.
- [`USING_TRIANGULATIONS.md`](USING_TRIANGULATIONS.md): practical recipes for construction, deletion, and local Pachner moves.
- [`limitations.md`](limitations.md): supported dimensions, predicate limits, large-scale cautions, and feature gaps.

## Reference guides

- [`code_organization.md`](code_organization.md): short architecture hub.
- [`architecture/`](architecture/): focused project-structure, module-map,
  prelude, and module-pattern references.
- [`invariants.md`](invariants.md): theoretical background and rationale for the topological and geometric invariants.
- [`numerical_robustness_guide.md`](numerical_robustness_guide.md): robustness strategies, kernels, and retry/repair behavior.
- [`orientation_spec.md`](orientation_spec.md): coherent combinatorial and geometric orientation specification.
- [`performance_current.md`](performance_current.md): most recently promoted release benchmark comparison and provenance.
- [Retained performance runs](performance-runs/README.md) list the complete benchmark evidence.
- [`performance.md`](performance.md): legacy v0.8.0 benchmark report with limited provenance.
- The [property test guide](../tests/README.md#property-tests) lists randomized invariants and explains how to reproduce a failure.
- The [property testing summary](property_testing_summary.md) links to guidance for running and writing property tests.
- [`../benches/README.md`](../benches/README.md): benchmark suites, perf-profile workflow, release summaries, and canary sizes.
- [`RELEASING.md`](RELEASING.md): release workflow (changelog + benchmarks + publish).
- [Upstream integration](dev/upstream_integration.md) explains which changes belong in la-stack, RRT or Delaunay.
- [`dev/TUNING-PERFORMANCE.md`](dev/TUNING-PERFORMANCE.md): benchmark-before/after workflow for performance changes.

## Templates and archive

- [Archive](archive/) preserves completed investigations and retired task snapshots.
- [Performance archive](archive/performance/) includes insertion rollback measurements and historical kernel comparisons.
- [Templates](templates/README.md) describe changelog generation and formatting.
