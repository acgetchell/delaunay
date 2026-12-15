# Upstream integration

Use [la-stack](https://github.com/acgetchell/la-stack) for reusable numerical
operations and [research-repo-tools (RRT)](https://github.com/acgetchell/research-repo-tools)
for reusable repository tooling. Delaunay owns geometry, topology and scientific
policy. Before writing a helper, ask whether a project with different geometry
or release criteria could use the same operation.

- [Numerical operations](#numerical-operations)
- [Repository tooling](#repository-tooling)
- [Dependency upgrades](#dependency-upgrades)
- [Open upstream gaps](#open-upstream-gaps)
- [Adoption history](#adoption-history)

## Choosing where a change belongs

| Task | Upstream responsibility | Delaunay responsibility |
|---|---|---|
| Determinant sign | la-stack evaluates the filter and exact fallback. | Construct the matrix and interpret its sign, including degeneracies. |
| Criterion run | RRT verifies IDs, counts and raw samples. | Select workloads and counts, run scientific checks and decide comparability. |
| Release | RRT verifies receipts and handles draft and registry operations. | Specify evidence, review the candidate and approve publication. |

1. Look for a supported API in the **pinned release** before adding a helper.
   Check its input range, error behavior and evidence requirements. Use the
   public Rust API, documented Python imports, CLI or declarative configuration.
2. If a reusable operation is missing or incorrect, search the upstream tracker
   and file or extend an issue there. Include the version, a minimal example,
   the expected behavior and a regression case another consumer could run.
   Keep the reproducer independent of Delaunay when possible.
3. Keep any necessary local workaround small. Link the upstream issue and name
   the condition for removing the workaround. If the shared API already
   covers the operation, keep only the code that applies Delaunay policy.
4. When a published release covers the gap, update the pin and locks, replace
   the workaround and test the original failure through the installed package.
   Remove duplicate helpers and update the [list of gaps](#open-upstream-gaps).
   Upstream tests cover the general operation. Retain Delaunay regressions for
   the caller's inputs, failure handling, scientific guarantees and integration.
   Use the [validation matrix](commands.md#validation-command-selection) to
   select local checks.

## Numerical operations

Use la-stack for matrix dispatch, Gram matrices, vector operations, certified
bounds, rational dot products, determinant signs and linear solves. It handles
denominator clearing, fraction-free Bareiss elimination, pivoting and exact
singularity diagnostics. [Cargo.toml](../../Cargo.toml) enables the `exact`
feature and disables default features. For instance, both orientation entry
points share one `Matrix::det_sign_exact()` call. The benchmark independently
checks which fixtures exercise its filter and exact fallback.

Delaunay chooses the coordinates, dimensions, matrix entries and orientation
convention. For example, the exact in-sphere path converts the original
binary64 inputs to rationals **before** subtraction and squaring. Exact
elimination cannot recover information lost while constructing that matrix.
Delaunay also selects the perturbation order, constructs separating axes,
matches shared labels and interprets intersection witnesses. For spherical
distance, la-stack computes the unsigned angle and Delaunay checks the radius
and converts the angle to arc length.

Preserve typed backend errors, including the operand, input origin and entry
index where available. Check the [numerical guarantees](../numerical_robustness_guide.md)
and the [dimension limits](../limitations.md) independently of the backend's
matrix capacity. Use the [benchmark workflow](TUNING-PERFORMANCE.md) for hot
paths and report improvements and regressions in the upgrade PR.

## Repository tooling

Use RRT for managed setup, credential isolation, dependency updates, process
execution, file discovery and publication, safe archive extraction, worktrees,
notebook execution, host probes, SARIF processing, changelogs and release
automation. Delaunay supplies [configuration](../../tooling/README.md), local
`just` recipes and the integration tests in `tests/tooling/`. The active
manuscript and its production tools live in [Papers](https://github.com/acgetchell/Papers/tree/main/delaunay-validation).

### Local Python modules

| Module in `tooling/python/` | Reason it stays local |
|---|---|
| `benchmark_models`, `benchmark_utils` | Workload eligibility, per-case counts, construction diagnostics, public API coverage and circumsphere rankings |
| `performance_artifacts` | Historical schema, complete confidence intervals, coverage and comparability across measurement sessions |
| `benchmark_history` | Interpret released Delaunay archives and check their release identities |
| `profiling_metadata` | Select the scientific target, instrumentation, mode and filter for shared provenance capture |
| `notebook_utils`, `notebook_validation` | Delaunay CLI inputs, environment bounds, mesh and validation witnesses |
| `notebook_validation_rendering`, `notebook_visualization` | Geometry checks and scientific figure construction |

### Benchmark evidence

For paired comparisons, use RRT's acquisition, comparison and publication
commands. Delaunay selects the targets, counts, harnesses and scientific
preflight in the [benchmark plans](../../benches/README.md). RRT checks
source, harness, build, compiler and host identity, verifies saved copies and
publishes validated output. Delaunay interprets construction counters and
selects the README rows, medians and ratios. Keep complete confidence
intervals and the union of both inventories. Suppress ratios for incompatible
hosts, workloads, compilers or separate hosted sessions.

- **Single checkout.** The paired command would measure twice. Compose RRT's
  public APIs for one run, preserving named baselines and construction counters.
  Retained summaries require source and harness digests. Use the means from
  the same complete sample checked against the retained medians. Key results
  by Criterion's full IDs. Only exploratory summaries without verified evidence
  may infer identities from directory names.
- **Historical archives.** Read into private scratch and check the nested
  counts, coverage and hosted sessions. Preserve original evidence.
  Never promote legacy timing records as a verified complete run.

### Workflow checks

RRT checks coupled Actions pins, checkout credentials, GitHub Script
interpolation and locked uv syncs. Delaunay selects the allowed workflows,
reviewed revisions, rule scopes and fixtures. The Codacy workflow normalizes
category-local and missing rule indices before RRT splits and validates SARIF.
Reject unrelated malformed indices. Retire this conversion when the producer
or shared reader supports the format directly.

### Dependabot automation

The [Dependabot caller](../../.github/workflows/dependabot-auto-merge.yml)
pins the reviewed RRT workflow by full commit and lists eligible Cargo, uv,
workflow and composite-action files, including both checkpoint fixture files.
The trusted base workflow uses `pull_request_target` without checking out or
executing PR code or receiving repository secrets. Only this caller's exact
path is exempt from the local trigger rule. Tests check that the same trigger
elsewhere still produces a finding.

RRT verifies signed metadata, PR identity, head, ancestry and the complete
file list before approval and native squash auto-merge. GitHub Actions needs
permission to approve PRs. Required checks, current approvals and resolved
review threads still gate merging.

## Dependency upgrades

- **la-stack.** Read the release's migration notes. Check the crate requirement,
  features and both Cargo lockfiles, including the one under
  `tests/fixtures/checkpoint_no_float_roundtrip/`. Run the original geometric
  fixtures and compare results with independent numerical oracles.
- **RRT.** Follow the [dependency commands](commands.md#justfile-usage).
  Check the source declaration in `dependency-sources.toml`, all exact PyPI
  requirements and extras, and `uv.lock`. Test the isolated release launchers
  and recipes. Review independently pinned workflows and composite actions.
  RRT sets the Rust channel and root Cargo MSRV. Delaunay selects components
  and checks the checkpoint fixture, Clippy and documentation against that
  channel. The `python-tools` extra supplies Ruff, ty and pytest. Verify the
  locked Semgrep environment and native source-build receipts.

### Release workflow validation

When upgrading RRT, run the documented shell commands and the recipes they
call against the published package with simulated providers. Test policy
parsing and recovery from the original handoff and journal. Make tests fail
on unintended installs, builds or benchmark acquisition. Keep full setup for
contributors. Select only the tools needed by each release phase through
sync, check, export and execution. Retain native prerequisites and the
explicit post-approval crate reproduction step.

Resolve `tooling/release-evidence.toml` relative to the source `--root`.
Preserve path containment and the isolated writer's external handoff copy.
Check the [signed main-push evidence](ci_validation.md#exact-commit-release-boundary)
against the declared native jobs, steps and runner labels. Candidate acceptance
binds that exact crate to the reviewed acquisition and its generated outputs.
The staged bytes and live draft inventory must pass verification in one
attempt of the original dispatch. Keep live permissions, tag writes and
publication within their authorization boundaries. Follow the
[release guide](../RELEASING.md) and [recovery procedures](../RECOVERING_RELEASES.md).

Record native checks and both cold and warm cache timings in the release
tracker. Include source and package identities, runner, cache state, run and
attempt, setup, operation and job durations, timeout and budget margin.
Separate queue and approval waits from execution. Reuse retained evidence
only when identity, context and freshness match. Command integration tests
alone require no new benchmark acquisition. RRT can ship while Delaunay
release validation is pending.

## Open upstream gaps

These requests target [la-stack v0.6.1](https://github.com/acgetchell/la-stack/milestone/16)
and [RRT v0.3.8](https://github.com/acgetchell/research-repo-tools/milestone/23).
Verify the published behavior before retiring each local implementation.

| Request | Local code | Required upstream behavior |
|---|---|---|
| [la-stack #379][norms] | Spherical norm calculations | Expose slice norm factors for normalization and ratios on extreme and subnormal inputs. |
| [RRT #365][tag] | Tag wrapper in `justfile` | Bind a named acceptance in the managed runtime and verify the annotated tag and peeled commit. |
| [RRT #366][semver] | Historical tag parsing and lookup | Validate full SemVer and resolve qualified tags with prerelease and build identifiers. |
| [RRT #367][root] | `benchmark_utils.find_project_root` | Check every ancestor through the filesystem root and report missing Cargo manifests. |

[norms]: https://github.com/acgetchell/la-stack/issues/379
[tag]: https://github.com/acgetchell/research-repo-tools/issues/365
[semver]: https://github.com/acgetchell/research-repo-tools/issues/366
[root]: https://github.com/acgetchell/research-repo-tools/issues/367

## Adoption history

[PR #719](https://github.com/acgetchell/delaunay/pull/719) records the RRT
0.3.7 and la-stack 0.6.0 changes and local benchmarks. The
[v0.8.6 tracker](https://github.com/acgetchell/delaunay/issues/720) owns the
final release checks. Earlier [numerical](../archive/la_stack_adoption.md)
and [tooling](../archive/tooling_adoption.md) records preserve migration
decisions, retired helpers, regression coverage and platform evidence.
