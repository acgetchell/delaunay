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
  - [la-stack adoption](#la-stack-adoption)
    - [Interval sign verification](#interval-sign-verification)
    - [la-stack performance](#la-stack-performance)
  - [RRT adapters to retire](#rrt-adapters-to-retire)
  - [RRT capabilities to adopt](#rrt-capabilities-to-adopt)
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
points share one `Matrix::det_sign_exact()` call. The benchmark checks analytical
signs and direct certificates separately. At order five a direct certificate
can follow exact replay, so it cannot establish which path the sign API used.

Delaunay chooses the coordinates, dimensions, matrix entries and orientation
convention. For example, the exact in-sphere path converts the original
binary64 inputs to rationals **before** subtraction and squaring. Exact
elimination cannot recover information lost while constructing that matrix.
Delaunay also selects the perturbation order, constructs separating axes,
matches shared labels and interprets intersection witnesses. For spherical
distance, la-stack computes the unsigned angle and Delaunay checks the radius
and converts the angle to arc length. If the angle loses range on a sphere
of radius greater than one, recover the arc in length units from scaled
exterior products. Projection and radius checks use `la_stack::norm_factors`
on ambient slices. Normally projection divides each component by the scale
and then by the scaled norm. Apply the radius earlier when forming a unit
direction would lose a representable transverse component. To check the radius,
compare `(scale / radius) * scaled_norm` with one. Both calculations avoid
forming a length that could overflow or round to a subnormal.

For simplex intersection, check each new basis and its transpose independently
with `lu(tolerance)`. Once a basis passes, changing the right-hand side leaves
its LU pivots unchanged. Use `Matrix::solve_direct` for entering columns and
`Matrix::solve` when the backend returns `Ok(None)`. A solver error rejects
the provisional direction. Geometric acceptance still requires a certificate.
Reuse one LU factorization when projecting multiple rays onto a shared face.

Circumcenters need an explicit pivot threshold. Even a correctly rounded
solution of a binary64 system cannot recover precision lost forming
translated edges or squared lengths. Rebuild the rational fallback from the
original coordinates.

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
| `ci/slow_tests.py` | Select the extra Delaunay release tests registered by `slow-tests` |
| `ci/normalize_codacy.py` | Repair Codacy's [legacy rule indices](#workflow-checks) before shared SARIF validation |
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

- **Release comparison.** RRT 0.3.8 fingerprints all Cargo features and
  profiles. For the v0.8.5 baseline, the [common harness](../../benches/README.md#how-the-workflow-fits-together)
  sets identical `perf` path trimming and compares the two reviewed manifest
  policies through [a release probe](../../tooling/python/ci/release_build_policy.py).
  Once v0.8.6 is the baseline and both fingerprints match, remove that probe
  from the harness and restore the direct RRT command. Check both phases with
  `just performance-local` before retiring the regression fixture.
- **Single checkout.** The paired command would measure twice. Compose RRT's
  public APIs for one run, preserving named baselines and construction counters.
  RRT's `performance cargo-fingerprint` probe tracks build settings throughout
  acquisition. Delaunay adds its workload environment and uses RRT's path
  fingerprints for the local scripts and recipes that control the run.
  Retained summaries require source and harness digests. Use the means from
  the same complete sample checked against the retained medians. Key results
  by Criterion's full IDs. Only exploratory summaries without verified evidence
  may infer identities from directory names.
- **Historical archives.** Use RRT's explicit pair or latest two published
  releases. Read from `acgetchell/delaunay` into private scratch and check the nested
  counts, coverage and hosted sessions. Preserve original evidence.
  Never promote legacy timing records as a verified complete run.

### Workflow checks

RRT checks coupled Actions pins, checkout credentials, GitHub Script
interpolation and locked uv syncs. Delaunay selects the allowed workflows,
reviewed revisions, rule scopes and fixtures. Use `ci export` for single-line
environment values and `ci export --file "$GITHUB_OUTPUT"` for step outputs.
The exporter requires nonempty values, so profiling declares the blank
filter in workflow YAML and exports a filter only when one is selected.

The Codacy workflow normalizes
category-local and missing rule indices before RRT splits and validates SARIF.
Only a single consistent offset can explain the second rule table. A finding
without a descriptor keeps its rule ID and drops the producer's `-1` index.
Remove the adapter once the pinned action ships the
[formatter fix](https://github.com/codacy/codacy-analysis-cli/issues/569)
or the shared reader supports this producer directly.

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
  fixtures and compare results with independent numerical oracles. Use the
  [la-stack v0.6.2 adoption checks](#la-stack-adoption) to select downstream tests
  and benchmarks for the changes that shipped.
- **RRT.** For v0.3.9, review the [adapters to retire](#rrt-adapters-to-retire)
  and [capabilities to adopt](#rrt-capabilities-to-adopt) separately.
  Follow the [dependency commands](commands.md#justfile-usage).
  Check the source declaration in `dependency-sources.toml`, all exact PyPI
  requirements and extras, and `uv.lock`. Test the isolated release launchers
  and recipes. Review independently pinned workflows and composite actions.
  RRT sets the Rust channel and both Cargo MSRVs. Delaunay selects components
  and synchronizes Clippy and contributor documentation with that channel.
  The `python-tools` extra supplies Ruff, ty and pytest. Verify the locked
  Semgrep environment and native source-build receipts.

### Release workflow validation

The local `release-run` bootstrap selects the pinned uv outside the checkout
before the locked controller is available. From that controller, use
`python -I -m research_repo_tools release --isolated-runtime` for release
operations and `changelog tag --isolated-runtime` for tags. RRT checks the
external tool paths and uv version before executing either operation.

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

The spherical norm, tag verification and historical SemVer requests are
covered by la-stack 0.6.1 and RRT 0.3.8. The managed tag command checks the
named acceptance and reads back the annotated tag and peeled commit.
Use `release_tags.validate_semver` and `resolve_semver_tag` for historical
evidence. Prospective releases still require stable versions.

Managed `benchmark-utils` recipes pass the repository's `--project-root`,
including for summary output. Standalone invocations retain local Cargo
ancestor discovery and its missing-manifest diagnostic. This is a Delaunay
CLI convenience and needs no upstream change.

### la-stack adoption

For v0.6.2, compare the [milestone](https://github.com/acgetchell/la-stack/milestone/17)
with the published crate and migration notes. Follow the [dependency upgrade](#dependency-upgrades)
steps and compare 0.6.1 with 0.6.2 on the same host using the same compiler,
features and fixtures. Measure any subsequent Delaunay code changes separately.
Review [la-stack #391](#release-commands-and-recovery) separately when
adopting RRT v0.3.9. The Rust crate upgrade can proceed independently.

#### Interval sign verification

[la-stack #376](https://github.com/acgetchell/la-stack/issues/376) proposes a
Lean proof of the `IntervalMatrix::det_sign` decision rule **assuming the
interval contains the exact determinant**. [la-stack #361](https://github.com/acgetchell/la-stack/issues/361)
tracks the separate enclosure proofs, including order three for Delaunay's
2D in-circle test. Check the scope of any published proof before citing it.
Keep the `interval_adapter_` tests in [predicates.rs](../../src/geometry/predicates.rs)
against the independent exact determinant. The in-sphere filter accepts only
strictly positive or negative signs. Zero, inconclusive results and arithmetic
errors still require exact evaluation from the original coordinates.

#### la-stack performance

- **[la-stack #385](https://github.com/acgetchell/la-stack/issues/385#issuecomment-8136760964) — Direction solves.**
  Repeat the [coincident-simplex comparison](../archive/performance/la_stack_exact_geometry.md#provisional-direction-solves)
  for sparse bases of orders four and five. The collapsed-simplex benchmark
  exercises the active-set fallback and misses the direction solve.
  Preserve correctly rounded results and exact fallback in `solve_direct`.
- **[la-stack #389](https://github.com/acgetchell/la-stack/issues/389) — Possible regressions from 0.6.0 to 0.6.1.**
  Check which regressions la-stack reproduced. Measure downstream effects
  on 3D orientation (4×4 determinant filter) and 5D simplex volume (5×5 Gram
  matrix) in [math_kernels](../../benches/math_kernels.rs). Check `circumcenter/solve_path`
  in [circumsphere_containment](../../benches/circumsphere_containment.rs)
  for 3D LU changes with the same pivot tolerance. For interval solve or
  division changes, rerun the `circumsphere_bounds_` tests and verify that
  [property validation](../../src/delaunay/property_validation.rs) falls back
  to an exhaustive scan when it cannot certify bounds.
- **[la-stack #392](https://github.com/acgetchell/la-stack/issues/392) — Rational basis construction.**
  Measure `RationalMatrix::try_from_fn` separately from the solve, then check
  the effect on `solve_exact_basis` in [simplex_lp.rs](../../src/geometry/util/simplex_lp.rs).
  Preserve exact coefficients and typed errors.
- **[la-stack #394](https://github.com/acgetchell/la-stack/issues/394) — 3D facet area and 4D volume.**
  Evaluate a combined exterior-product norm and a Gram determinant that
  reuses known symmetry during LDLT. Both sides of the
  [#727 comparison](../archive/performance/la_stack_exact_geometry.md#circumcenter-and-measure-recovery)
  used la-stack 0.6.1. Rerun `facet_measure/3d` and `volume/4d` on ordinary
  and thin axis simplices in [math_kernels](../../benches/math_kernels.rs).
  Check the `recovery/facet_3d` and `recovery/volume_4d` cases separately.
  Keep collinearity and rank thresholds, normalization and recovery from
  original coordinates in Delaunay.
- **[la-stack #396](https://github.com/acgetchell/la-stack/issues/396) — 4D circumradius.**
  Rerun `circumradius/4d` on ordinary and thin axis simplices in
  [math_kernels](../../benches/math_kernels.rs). In the
  [#727 trials](../archive/performance/la_stack_exact_geometry.md#repeated-comparisons),
  adding the rank check increased median time by 6.11% and 6.27% respectively
  with la-stack 0.6.1 on both sides. Compare the full checked path across
  releases, reusing one LU factorization for `det()` and `solve()`. Keep the
  pivot and determinant thresholds in [circumsphere.rs](../../src/geometry/util/circumsphere.rs).
  Verify that exact replay from the original coordinates still rejects the
  singular 6D simplex for every reference vertex and accepts independent axes.
- **[la-stack #398](https://github.com/acgetchell/la-stack/issues/398) — Correctly rounded means.**
  [Delaunay #751](https://github.com/acgetchell/delaunay/issues/751) tracks
  replacing the exact `1/D` weights and `rational_dot` in
  [hull facet centroids](../../src/geometry/algorithms/convex_hull.rs) once the
  published crate can average the original coordinates with a single rounding.
  Check cancellation, vertex permutations and nearest-facet identity. Compare
  ordinary and adversarial hull extraction in 2D through 5D.
- **[la-stack #399](https://github.com/acgetchell/la-stack/issues/399) — Exact dot products over borrowed columns.**
  [Delaunay #752](https://github.com/acgetchell/delaunay/issues/752) tracks
  removing the column copy in [simplex intersection](../../src/geometry/util/simplex_lp.rs)
  when the published API accepts noncontiguous rational entries. Check the
  first improving pivot and first arithmetic error against the slice API.
  Compare shared-face and coincident-simplex cases in 2D through 5D.

### RRT adapters to retire

The [RRT v0.3.9 milestone](https://github.com/acgetchell/research-repo-tools/milestone/24)
tracks replacements for work Delaunay still does with RRT 0.3.8. Before
removing local code, test the [pinned PyPI release](#dependency-upgrades)
through Delaunay's recipes. For shared Actions, review and pin the full commit
SHA and check the [Actions allowlist and pins](commands.md#github-actions-validation).

#### Benchmarks and notebook figures

- **[RRT #398](https://github.com/acgetchell/research-repo-tools/issues/398) — Criterion and profiling.**
  Replace the `sample-suite` dispatch and saved-baseline copying in
  [benchmark_utils.py](../../tooling/python/benchmark_utils.py). Verify that all
  preflights finish before timing, each target is timed once, and failed validation
  leaves prior samples intact. Remove [profiling_metadata.py](../../tooling/python/profiling_metadata.py),
  its `delaunay-profile-metadata` entry point and duplicate command assembly in
  [profiling-benchmarks.yml](../../.github/workflows/profiling-benchmarks.yml)
  when RRT records the actual features and filters and verifies fresh matching
  samples. Keep workload selection, per-case counts and construction checks local.
- **[RRT #412](https://github.com/acgetchell/research-repo-tools/issues/412) — Notebook figures.**
  Have the [named figure recipes](notebooks.md#generated-and-tracked-artifacts)
  call RRT for the destination checks in [notebook_utils.py](../../tooling/python/notebook_utils.py)
  and the byte comparison and publication steps in
  [notebook_validation_rendering.py](../../tooling/python/notebook_validation_rendering.py).
  Verify that comparison writes only to scratch, redirected or stale outputs
  fail, and an interrupted refresh preserves the prior hero or complete set of
  six figures. Keep PNG validation, rendering and geometric checks local.
- **[RRT #419](https://github.com/acgetchell/research-repo-tools/issues/419) — Published benchmark archives.**
  Replace [benchmark_history.py](../../tooling/python/benchmark_history.py)
  when `just performance-github-assets` can read both the v0.8.5 candidate index
  and the staged four-asset layout without a local release journal. Verify that
  RRT preserves the original measured revisions and rejects changed release
  identities, inventories or digests. Keep Delaunay's asset names, legacy
  interpretation and [comparison rules](#benchmark-evidence) local.

#### CI setup and validation

- **[RRT #403](https://github.com/acgetchell/research-repo-tools/issues/403) — File syntax.**
  Replace the per-file `jq` and inline `tomllib` commands in `json-check` and
  `toml-parse-check`. Verify the same tracked and unignored file selection,
  exactly one JSON document per file and path-specific errors. Keep Taplo
  formatting and linting separate.
- **[RRT #404](https://github.com/acgetchell/research-repo-tools/issues/404) — Coverage reports.**
  Pass the nextest JUnit path to `just coverage-report` and remove the separate
  XML existence checks in [codecov.yml](../../.github/workflows/codecov.yml).
  Require both reports to parse before upload. Preserve nextest failures,
  coverage exclusions and artifact retention.
- **[RRT #413](https://github.com/acgetchell/research-repo-tools/issues/413) — Managed setup.**
  Replace the shared installation and export steps in
  [setup-just](../../.github/actions/setup-just/action.yml). Check full, portable
  and scanner-only jobs, Windows short paths, scoped credentials and
  [cache isolation](ci_validation.md#local-ordering-and-cache-ownership).
  Retain any platform workarounds the action does not cover.
- **[RRT #414](https://github.com/acgetchell/research-repo-tools/issues/414) — Cargo audit.**
  Replace the JSON and terminal invocations and their exit-code handling in
  [audit.yml](../../.github/workflows/audit.yml). Keep the separate SARIF
  invocation and propagate its failures until RRT also covers that output.
  Verify that findings fail the job and leave current reports available.
- **[RRT #415](https://github.com/acgetchell/research-repo-tools/issues/415) — Clippy SARIF.**
  Replace the Clippy, `clippy-sarif`, `tee` and `sarif-fmt` pipeline in
  [rust-clippy.yml](../../.github/workflows/rust-clippy.yml). Preserve all targets,
  features and lint flags. Fail on errors at any stage and upload only a verified
  current report under the existing fork restrictions.
- **[RRT #420](https://github.com/acgetchell/research-repo-tools/issues/420) — Semgrep report freshness.**
  Remove path normalization and manual marker cleanup from `semgrep-scan` in
  the [justfile](../../justfile) and replace the cleanup and status checks in
  [semgrep-sarif.yml](../../.github/workflows/semgrep-sarif.yml) with RRT's
  result for the current attempt. Verify that [startup failures](../../tests/tooling/test_semgrep_rustdoc.py)
  block stale uploads even with retained reports. Fresh findings must remain
  uploadable and fail the job. Keep upload permissions and fork checks local.
- **[RRT #426](https://github.com/acgetchell/research-repo-tools/issues/426) — Packaged Rustdoc profiles.**
  RRT 0.3.8 inherits Cargo's default profile when building the packaged crate's
  documentation. Once the pinned `validation cargo-docs` command accepts a
  profile, replace both `CARGO_BUILD_PROFILE=dev` assignments in
  [`doc-package-check`](../../justfile) with `--profile dev`. Verify that
  `CARGO_BUILD_PROFILE=missing just doc-package-check` succeeds with default
  and all features. Keep the [recipe tests](../../tests/tooling/test_shared_tooling.py)
  for profile selection and failure propagation. Leave `clean` separate because
  `cargo clean --profile dev` would skip artifacts from other profiles.

#### Shared Semgrep rules

Compare the installed rules with the local [Semgrep rules](../../semgrep.yaml)
on the same fixtures and production paths. Check file selection, severity,
finding counts and source locations in JSON and SARIF. For each matching rule,
select its published ID in [pyproject.toml](../../pyproject.toml), remove the
local copy and update retained fixture annotations and suppressions together.
Run the [Semgrep checks](commands.md#semgrep) and the
[production-path tests](../../tests/tooling/test_shared_tooling.py) after migration.

- **[RRT #421](https://github.com/acgetchell/research-repo-tools/issues/421) — Rust safety headers.**
  Replace `delaunay.rust.require-forbid-unsafe-code` with the proposed
  `rrt.rust.require-forbid-unsafe-code` once it allows `#![forbid(unsafe_code)]`
  after module docs across the [Rust source scopes](rust/reference.md#safety).
  Check that missing, commented-out, conditional, nested-only and `deny`-only
  headers each produce one finding per file and that Rustdoc examples are
  excluded. Retire the [nested header](../../tests/semgrep/src/project_rules/nested_forbid.rs)
  and [benchmark helper](../../tests/semgrep/benches/common/safety_header.rs)
  fixtures when RRT covers those cases.
- **[RRT #422](https://github.com/acgetchell/research-repo-tools/issues/422) — Rust maintenance and tests.**
  Compare the [Rust fixtures](../../tests/semgrep/src/project_rules/rust_style.rs)
  for function-local imports, test-only public APIs, ignored tests, doctest
  assertions, erased errors in examples and benchmarks, and `partial_cmp`
  defaults. Verify mixed and inner Clippy attributes and diagnostics after
  test modules. Preserve ordering checks in extracted Rust examples.
- **[RRT #423](https://github.com/acgetchell/research-repo-tools/issues/423) — Numerical checks.**
  Preserve the error severity for [algebraic f64 operations](../../tests/semgrep/src/project_rules/algebraic_f64.rs).
  Check calls and function references through type aliases, nonfinite defaults
  and [Rustdoc coverage](../../tests/semgrep/docs/rustdoc_numeric.md).
  Adopt shared checks for numeric casts and retain checks for Delaunay's
  [conversion helpers](../../tests/semgrep/src/triangulation/numeric_conversions.rs).
- **[RRT #424](https://github.com/acgetchell/research-repo-tools/issues/424) — Rust APIs and errors.**
  Check public error enums, unchecked constructors, erased errors and panic
  paths across source, public API tests and examples. Preserve the stricter
  `unwrap*` policy in [Markdown examples](../../tests/semgrep/docs/validation_levels.md)
  and doctests. Keep geometry, topology and proof ownership rules local.
- **[RRT #425](https://github.com/acgetchell/research-repo-tools/issues/425) — Python and documentation.**
  Compare [process mocks, text encodings and broad exceptions](../../tests/semgrep/tests/tooling/python_exceptions.py),
  [direct subprocess calls](../../tests/semgrep/tests/tooling/python_style.py)
  and [check-before-fix examples](../../tests/semgrep/docs/command_order.sh).
  Preserve separate scopes for support scripts, tests, Markdown and the justfile.

#### Release automation

Apply the [release workflow checks](#release-workflow-validation) to these
changes. Keep repository permissions, approvals and publication decisions local.

- **[RRT #395](https://github.com/acgetchell/research-repo-tools/issues/395) — Signed handoffs.**
  Use RRT to authenticate the producer and artifact before signing in
  [ci.yml](../../.github/workflows/ci.yml). Replace the repeated handoff
  checks and offline wheel installation in
  [prepare-release.yml](../../.github/workflows/prepare-release.yml),
  [release-benchmarks.yml](../../.github/workflows/release-benchmarks.yml) and
  [publish-crates.yml](../../.github/workflows/publish-crates.yml). Reject
  digest mismatches and artifacts from another attempt. Keep the signer and
  draft writer checkout-free and recheck the crate after approval.
- **[RRT #396](https://github.com/acgetchell/research-repo-tools/issues/396) — Release launcher.**
  Replace the Bash and Python bootstrap in `release-run`. With matching and
  mismatched uv versions, verify that release and tag commands reopen the same
  isolated controller, exclude checkout executables and propagate failures.
- **[RRT #397](https://github.com/acgetchell/research-repo-tools/issues/397) — Dependency evidence.**
  Consolidate `release cargo-fetch` and `release dependency-builds` in the CI
  package job once the shared command covers both Cargo locks and Python
  source-build receipts. Require published dependencies for signing even when
  a verified development pin passes ordinary CI.
- **[RRT #408](https://github.com/acgetchell/research-repo-tools/issues/408) — Release source.**
  Replace overlapping Git and GitHub checks in `prepare-release.yml` only where
  the CLI verifies the fetched tag against the original push commit and its
  ancestry on protected `main`. Preserve the explicit default-branch check and
  the separate wait for signed evidence.
- **[RRT #409](https://github.com/acgetchell/research-repo-tools/issues/409) — Publication receipt.**
  Replace the retry, download and `cmp` steps in
  [verify-release.yml](../../.github/workflows/verify-release.yml). Simulate a
  lost upload response and accept only identical bytes from the original run
  and attempt. Reject ambiguous or conflicting artifacts.

#### Release commands and recovery

[Delaunay #745](https://github.com/acgetchell/delaunay/issues/745) tracks
adoption of RRT #399 and #418 for verified checkpoint backups and release
run discovery. Use [la-stack #391](https://github.com/acgetchell/la-stack/issues/391)
as a reference when the pinned RRT release supports both. Test restoring a lost
checkpoint and locating the correct run after a restart without repeating
measurements or dispatching another workflow. Keep Delaunay's
[release evidence checks](#release-workflow-validation) and explicit approvals.

- **[RRT #399](https://github.com/acgetchell/research-repo-tools/issues/399) — Benchmark recovery.**
  Replace the repeated checkpoint arguments in `performance-prepare` and
  `performance-release` with one shared workflow. Keep resume explicit.
  Retire the [manual acquisition backup](../RELEASING.md#13-acquire-and-back-up-benchmarks)
  once a verified independent copy restores the original owner, checkpoint and
  samples without repeating completed work. Keep signed evidence backups separate.
- **[RRT #400](https://github.com/acgetchell/research-repo-tools/issues/400) — Benchmark publication.**
  Move the `performance-capture` release default into the declaration. Check
  that `release-preflight` can verify the [README and CSV](../../tooling/performance-publication.toml)
  from the original acquisition without scratch files, writes or new timings.
  Keep the choice of rows and review of the results local.
- **[RRT #418](https://github.com/acgetchell/research-repo-tools/issues/418) — Run discovery.**
  Replace routine `gh run` lookups and manual ID copying in the
  [release](../RELEASING.md) and [recovery](../RECOVERING_RELEASES.md) guides
  once `release-status` identifies the exact run and attempt at each stage.
  Verify that missing receipts and ambiguous dispatches stop progress without
  triggering another dispatch or approving a deployment.

### RRT capabilities to adopt

These [RRT v0.3.9 proposals](https://github.com/acgetchell/research-repo-tools/milestone/24)
would extend Delaunay's checks and tooling. During the [dependency upgrade](#dependency-upgrades),
verify each capability against the published package before relying on it.

#### Benchmark evidence and planning

- **[RRT #401](https://github.com/acgetchell/research-repo-tools/issues/401) — Compiler inputs.**
  Check Cargo dependency files for the `perf` library builds on both sides of
  the [release comparison](../../tooling/measurement-release-signal.toml).
  Require [src/lib.rs](../../src/lib.rs) and reject `README.md` or
  `docs/assets/bench/release-performance.csv` as compiler inputs before timing.
  This guards against publishing results that change the measured library.
  Rustdoc and doctests should still include the README.
- **[RRT #405](https://github.com/acgetchell/research-repo-tools/issues/405) — Benchmark estimates.**
  Show verified case counts and estimated warm-up and measurement time during
  discovery for the [173-case release suite](../../benches/README.md).
  Check that discovery leaves the inventory unchanged and collects no samples.
  Keep planning estimates separate from execution timeouts.

#### Dependency and toolchain updates

- **[RRT #416](https://github.com/acgetchell/research-repo-tools/issues/416) — RRT upgrades.**
  Use one preview and apply process for automatic selection and exact versions
  of the [tooling dependency](../../dependency-sources.toml). Verify that a
  changed version or input invalidates the reviewed plan and that a failed
  synchronization restores the previous pins and lockfile.
- **[RRT #417](https://github.com/acgetchell/research-repo-tools/issues/417) — Cargo profiles.**
  The [checkpoint fixture](../../tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml)
  is a separate workspace. Both manifests set `trim-paths = "all"` for `dev`
  and `release`. Move the fixture's manual profile updates to RRT once it can
  manage both workspaces. Verify that `just tools-check` detects drift without
  writing and that updates preserve the fixture's independent lockfile and
  [feature isolation](../../tests/checkpoint_downstream.rs).

#### Semgrep coverage and reporting

- **[RRT #402](https://github.com/acgetchell/research-repo-tools/issues/402) — Nested Rust examples.**
  Exercise the [Rustdoc extractor](../../tests/tooling/test_rustdoc_imports.py)
  and [Semgrep checks](commands.md#semgrep) with Rust fences inside lists and
  blockquotes. Verify exact source locations and coverage, and confirm that
  literal examples of fence syntax produce no Rust findings.
- **[RRT #406](https://github.com/acgetchell/research-repo-tools/issues/406) — SARIF suppressions.**
  Export a separate [GitHub upload](../../.github/workflows/semgrep-sarif.yml)
  that omits findings suppressed in source. Verify that other findings remain,
  the original JSON and SARIF stay intact and the scan exit status is unchanged.
  Revisit the [Dependabot exception](#dependabot-automation) only if a narrower
  suppression still flags the same trigger in every other workflow.

## Adoption history

[PR #719](https://github.com/acgetchell/delaunay/pull/719) records the RRT
0.3.7 and la-stack 0.6.0 changes and local benchmarks. The
[v0.8.6 tracker](https://github.com/acgetchell/delaunay/issues/720) owns the
final release checks. Earlier [numerical](../archive/la_stack_adoption.md)
and [tooling](../archive/tooling_adoption.md) records preserve migration
decisions, retired helpers, regression coverage and platform evidence.
