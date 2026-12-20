# Development Commands

Development commands and validation steps for the repository.

Agents must run appropriate checks after modifying code.

---

## Contents

- [Core Workflow](#core-workflow)
- [Validation Command Selection](#validation-command-selection)
- [Local CodeRabbit Review](#local-coderabbit-review)
- [Justfile Usage](#justfile-usage)
- [Formatting](#formatting)
- [Linting](#linting)
  - [Semgrep](#semgrep)
- [Documentation Validation](#documentation-validation)
- [Full CI Validation](#full-ci-validation)
- [Test Selection](#test-selection)
- [Slow Correctness Tests](#slow-correctness-tests)
- [Benchmark Profiles](#benchmark-profiles)
- [Examples](#examples)
- [Spell Checking](#spell-checking)
- [Notebook Validation](#notebook-validation)
- [Paper Build](#paper-build)
- [Markdown Checks](#markdown-checks)
- [TOML Checks](#toml-checks)
- [YAML Checks](#yaml-checks)
- [Shell Script Validation](#shell-script-validation)
- [JSON Validation](#json-validation)
- [CITATION.cff Validation](#citationcff-validation)
- [GitHub Actions Validation](#github-actions-validation)
- [Dependency and Secret Scanning](#dependency-and-secret-scanning)
- [Recommended Command Matrix](#recommended-command-matrix)
- [CI Expectations](#ci-expectations)
- [Changelog](#changelog)

---

## Core Workflow

Available development commands:

```bash
just check
just check-fast
just fix
just test
just ci
```

These commands ensure:

- formatting
- linting
- static analysis
- tests

Treat this as a menu, not a required sequence. The validation matrix below is
the source of truth for iteration and PR readiness.

## Validation Command Selection

Use `just check` during iterative review and fixes, alongside the smallest
targeted tests that exercise changed behavior. Focused validators provide
quicker feedback on individual surfaces, and `just check-fast` is available
for compile-only feedback.

Every initial or corrective PR push requires `just security`, `just ci`, and
a completed [included CodeRabbit review](#local-coderabbit-review) on the final
outgoing changes. `just ci` includes `just check`. For local handoffs, use the
table below to validate the touched surfaces. Compose matching focused
validators once each when several surfaces change.

Core Rust code means production Rust or manifest changes that can affect library
behavior, public API, features, examples, benchmarks, or downstream users. It
does not include Rust doctest-only, unit-test-only, integration-test-only,
benchmark-only, or example-only edits when the focused validator covers the
changed surface.

Substantial Python changes include runtime or cross-module behavior, packaging,
dependency/environment policy, and CI or release orchestration. Small isolated
fixes and test-only edits use focused validators during iteration.

| Touched surface | Iteration validation | Local handoff validation |
|-----|-----|-----|
| Markdown documentation (`*.md`) | `just markdown-check` | `just check-docs` |
| Python sources and fixtures | Targeted pytest and `just python-check` | `just python-check`, `just python-fixture-lint`, and `just test-python` |
| Substantial Python changes | `just check` and targeted pytest | `just ci` |
| Jupyter notebooks (`notebooks/**/*.ipynb`) | `just notebook-check` | `just notebook-check` |
| Configuration only (JSON, TOML, YAML, CFF, workflows) | Matching config validator | `just check-config` |
| Rust unit tests only (`#[cfg(test)]` in `src/**`) | Targeted `cargo test --lib <filter>` or `just test-unit` | `just test-unit` |
| Rust doctests only (`///` examples or crate docs) | Targeted `cargo test --doc --release <filter>` or `just test-doc` | `just test-doc` |
| Rust integration tests only (`tests/**`) | Targeted `cargo nextest run --test <name>` or `just test-integration-fast` | `just test-integration` |
| Rust benchmark files only (`benches/**`) | Targeted benchmark command or `just bench-smoke` | Matching benchmark validator |
| Rust examples only (`examples/**`) | Targeted `cargo run --example <name>` or `just examples` | `just examples` |
| Core Rust code | `just check` and targeted tests | `just ci` |
| Mixed focused surfaces without core Rust or substantial Python | Each matching focused validator | Each matching focused validator |
| Mixed core Rust or substantial Python plus other surfaces | `just check` and targeted tests | `just ci` |

For Semgrep fixture changes, also run `just semgrep-test` to preserve the
deliberate positive and negative cases.

Use focused validators for local documentation, configuration, small Python,
notebook, or test-only Rust changes. Run the focused test bucket when it covers
the change and use `just test` when you need the full
default test suite. When a diff touches multiple focused test surfaces, compose
the matching recipes once each; for example, run `just test-doc` and
`just test-integration` for doctest plus integration-test changes. Broad Rust
correctness workflows compose `just test-unit`, `just test-integration`,
`just test-cli`, `just test-doc`, and `just test-features` through `just test-rust`.
For changes confined to optional-feature tests, use `just test-unit-features`
or `just test-doc-features` for the affected target class.

During fast code-writing cycles, start with the smallest changed test or
doctest rather than the whole focused bucket. For single-item rustdoc edits, run
`cargo test --doc --release <item-or-module-filter>`; for unit-test edits, run
`cargo test --lib <test-or-module-filter>`; for integration-test crate edits,
run the changed crate with `cargo nextest run --test <crate>`. Cargo's built-in
test-name filter accepts one filter per invocation, so run separate filtered
commands for unrelated changed tests or choose one shared module/name prefix
that covers the intended small group. Use `just test-doc`, `just test-unit`, or
`just test-integration` for final bucket validation or broad changes.

Focused validators own one target class. Avoid adding a compile-only smoke
recipe before a recipe that already compiles and runs the same target class.

For benchmark-only changes, run the changed benchmark with
`cargo bench --profile perf --bench <name>` when the change affects measured
behavior. Use `just bench-smoke` for public API harness-only edits, and
`just bench all` for broad diagnostic benchmark-suite changes. Explicit user
restrictions on benchmark execution take precedence; report compile-only or
mocked validation separately from measured evidence.

## Local CodeRabbit Review

The PR push gate requires `just security`, `just ci`, and a completed included
CodeRabbit CLI review for every initial or corrective PR push. A maintainer
request to publish a PR or push a correction authorizes sending its outgoing
diff to CodeRabbit through `just review` or `just review-uncommitted`. This
includes follow-up reviews of fixes within that PR's scope. For work that
stays local, run CodeRabbit only on maintainer request.

When authorized, run the review after substantive changes settle and fast
checks pass. Assess each finding against the repository's contracts, fix valid
issues, and run the affected checks.

```bash
just review                  # Branch and local changes against verified origin/main
just review main             # Explicit local base override
just review-uncommitted      # Only staged, unstaged, and new files
```

`just review [base]` includes committed branch changes and local edits;
`just review-uncommitted` excludes already committed changes. Both include
non-ignored untracked files and pass `AGENTS.md` and `.coderabbit.yml` as
additional review instructions. Before invoking either recipe, confirm that
every included staged or unstaged change and non-ignored untracked file is in
the authorized scope. If either recipe would send unrelated work, hold the
review and preserve those changes. The default `origin/main` must match the live
remote at invocation.
The shared CLI checks with `git ls-remote`, then compares the local cached ref.
Missing, stale, or unreachable remote bases fail before CodeRabbit starts. Refresh
stale refs yourself with `git fetch origin`, then retry when authorized. Explicit
local bases and uncommitted-only reviews skip remote freshness checks. The wrapper
never fetches or changes Git state.

Both recipes call the locked shared CLI and stream CodeRabbit's structured
`--agent` output. Instruction discovery requires root `AGENTS.md` and exactly
one of `.coderabbit.yml` or `.coderabbit.yaml`. Install the
[CodeRabbit CLI](https://docs.coderabbit.ai/cli) separately and authenticate with
`coderabbit auth login`. It remains an external prerequisite; setup does not
install or authenticate it, enable paid credits, or retry reviews. Start without
`--use-credits`. If CodeRabbit asks for paid consent, stop and report the quoted
scope and maximum charge. Paid consent covers a single quote, and the maintainer
runs any paid review.

CodeRabbit review is separate from `just check` and `just ci`: it uses a remote
service, authentication, and review allowances. CLI failures propagate through
the recipes. If an authorized review cannot run because of authentication,
service errors, exhausted allowances, or another access limitation, report it
as unavailable, never as a clean result. Report the scope, completion status,
actionable findings, fixes, and any remaining issues in the handoff. An
incomplete review blocks the push. Continue local validation while review
is unavailable.

For a release preparation commit, `just release-preflight [COMMIT]` verifies the
original owner's acquisition and publication receipt against the clean checkout.
Only the receipt's exact `docs/performance-runs/runs/<identity>/run.json` may
be assigned to that preflight. Review its envelope, report, index, scientific
interpretation and every other changed file. Retain the preparation and base
commits, verified path, preflight result and terminal review record together.
An unexpected skipped file blocks the push. Follow the
[receipt-backed branch review procedure][rrt-payload-review] for a large payload.

[rrt-payload-review]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.7/docs/REUSING_BENCHMARKS.md#reviewing-a-large-archived-payload

Reuse a completed review when it covers the exact outgoing changes. Use
`just review` against the PR base to cover outgoing commits and local changes.
If that result only covers the committed changes, use `just review-uncommitted`
to review the remaining local diff. After fixes, refresh the push gate for
the final content. Keep the GitHub PR review because its broader context can
produce different findings from the local CLI review.

## Justfile Usage

This repository standardizes development tasks through the `justfile`.

Run bare `just` or `just --list` for the same complete grouped command reference,
generated by Just with arguments and descriptions. The explicit private default
recipe lists commands without running validators. Public recipes are documented,
grouped, and kept in lexicographic source order. Each
public recipe owns one distinct operation; broader workflows compose those
recipes instead of repeating their commands. Shared private guards and
parameterized implementation helpers live in `just/helpers.just`.

Tool declarations live in their authoritative consumer files: exact uv and Cargo
tool pins in `pyproject.toml`, Python in `.python-version`, and Rust plus components
in `rust-toolchain.toml`. `tooling` pins `research-repo-tools==0.3.7` from PyPI
and is included by `dev`. Before the first Just invocation, run:

```bash
uv run --locked --managed-python --only-group tooling research-repo-tools setup
```

Provision Git, a POSIX shell, and platform compiler/linker prerequisites first.
The published `semgrep` extra supplies the exact scanner in the common locked
Python baseline for setup, production scans, and fixture checks.
Shared setup installs and verifies declared versions,
installs Just through its pinned `rust-just` dependency, configures shell PATH,
and synchronizes dev with managed Rust available. Open a new terminal if PATH
changed. `just setup-tools` repeats that setup. GitHub CLI, jq, and CodeRabbit remain system prerequisites for
the recipes that need them. No sibling checkout, local wheel override, generated
launcher, or editable shared-package install is used.

The uv setup command works in Bash and PowerShell. Delaunay setup and CI require
no TeX tools; manuscript production belongs to
[acgetchell/Papers](https://github.com/acgetchell/Papers/tree/main/delaunay-validation).

Managed Rust, Cargo tools, and release binaries live in the shared package's versioned cache.
Recipes select them with `toolchain run`, which verifies versions and fails when
an installation is incomplete; an ambient executable cannot satisfy a managed
pin. Managed execution borrows the prepared Python environment with `--no-sync`;
run `just setup-tools` after changing its dependencies. `just ci` synchronizes
the locked dev/notebook environment once before any checks or parallel lanes.
`just tools-check` inspects without syncing or downloading Python.
`just tools-export` exports verified paths to GitHub Actions.

`just tools-python-check` checks inherited Ruff, ty and pytest pins explicitly.
Check the shared tool version selected for this checkout with
`uv run --locked --group dev research-repo-tools --version`.
`just tools-sync-binaries` repairs only declared release binaries, including
prebuilt dprint and rumdl. `just tools-clean` previews obsolete managed installs;
include other consumers with `--keep-root PATH`, and use `--apply` only after
reviewing the plan. The separate `just clean` retains its build-artifact cleanup.
Retention roots must pass the installed shared release's Python-baseline checks.
`just update-cargo-tools --dry-run` and `just update-uv --dry-run` preview upgrades.

`just update` runs `update-tools` before `update-dependencies`, stopping on the
first failure. Completed package-manager steps remain applied. uv upgrades through
its installation owner; managed Cargo and release-binary upgrades publish verified
exact TOML pins without rerunning bootstrap or shell setup. Dependency updates
finish by auditing every maintained lockfile; audit findings fail the update.
Just follows the shared package pin and is not upgraded independently through
Cargo. These policies replace cargo-update and the legacy Just-variable reconciler.
An unsupported uv installation owner produces a diagnostic; update through that
owner and reconcile `tool.uv.required-version` before retrying.

`update-dependencies` composes Cargo and Python updates while retaining tool pins.
The Cargo override advances requirements and lockfiles for the root and isolated
`tests/fixtures/checkpoint_no_float_roundtrip/` resolution roots. Python updates
run `deps update-python --all-projects --adopt-supplier tooling` from the isolated
locked tooling group. The updater discovers compatible published RRT releases,
advances the source declaration and exact requirements with their existing extras,
and synchronizes the Rust toolchain and root Cargo MSRV with the supplier's channel.
With no eligible release it keeps
the current supplier and continues dependency maintenance. The same run updates dev pins,
preserves included tooling constraints and intentional ranges, refreshes the entire
`uv.lock`, and explicitly syncs dev with managed Rust available, including when
`default-groups = []`. Additional independent uv projects must be declared under
`tool.research-repo-tools.deps.python-projects`; none are currently needed here.
`update-tools` preserves dependency requirements and
locks. Python updates preserve configured source/constraint policy, reject retained
package downgrades, and restore selected Python projects on failure. Use the
[shared Python adopter][rrt-dependency-updates] for supplier selection and recovery.
That guide also covers attested promotion of a temporary exact Git pin back to
PyPI. Complete the [upstream integration checks](upstream_integration.md#dependency-upgrades)
for the release launchers, workflow revisions and MSRVs.
`deps update-tools` is the separate
legacy interface for user-installed tools; this repository uses managed TOML pins.

[rrt-dependency-updates]: https://github.com/acgetchell/research-repo-tools/blob/v0.3.7/docs/UPDATING_DEPENDENCIES.md

Agents should **prefer running `just` commands instead of invoking the
underlying tools directly**. The justfile ensures the correct flags,
configuration, and tool ordering are used.

For occasional shared operations, `just files`, `just templates`,
`just validate`, and `just performance` forward explicit arguments to the public
CLI. Declarative performance commands require a consumer-owned configuration;
the established Delaunay performance recipes retain their scientific policy.

Examples:

- prefer `just check` instead of running `cargo clippy` directly
- prefer `just fix` instead of running `cargo fmt` directly
- prefer `just ci` instead of manually running multiple validation steps when
  full CI is the right validation level

Direct tool invocation should only be used when a corresponding `just`
command does not exist.

---

## Formatting

Rust and justfile formatting checks are non-mutating:

```bash
just fmt-check
just justfile-fmt-check
```

Apply formatting through:

```bash
just fix
```

Run checks before mutating fixers; formatting drift should be understood before
`just fix` rewrites files. The focused mutating recipes are `just fmt` for Rust
and `just justfile-fmt` for the root and helper justfiles.

---

## Linting

Lint checks include:

```bash
cargo clippy
```

Repository warnings are denied through the manifest lint policy in
`Cargo.toml`; explicitly configured lint exceptions remain warnings. Clippy
invocations also deny warnings.

Run via:

```bash
just check
```

`just check` is the non-mutating lint/validator bundle. It does not run tests,
examples, or benchmarks.

Configuration, documentation, Python, notebook, shell, and unused-dependency
checks run before Clippy and Rustdoc so their failures surface before expensive
Rust analysis. Each recipe retains its setup prerequisites; Just runs shared
dependencies with the same arguments only once per invocation.

`just check-fast` is the cheapest compile-only check:

```bash
just check-fast
```

`rust-core-check` runs all-targets Clippy in the default and all-features
configurations. This intentionally includes the all-targets, all-features
surface uploaded by the PR Clippy SARIF workflow, so `just ci` fails locally on
the same warning classes that would become GitHub code-scanning annotations.

### Semgrep

`just semgrep-validate` uses the verified scanner to validate local and selected
shared rules. It runs in `just check` and portable CI and can contact the Semgrep
registry for rule linting. `just semgrep` scans explicit repository rule scopes, including Rust, Python,
workflow YAML, documentation, and notebooks. Shared enumeration
keeps tracked Python and Rust tests visible to both local validation and the
hosted SARIF workflow. The paired reports require complete selected-input
coverage and matching active findings. Deliberate violations
under `tests/semgrep/` remain excluded from repository scans and are exercised
only by `just semgrep-test`. Workflow and composite-action references retain
independent full-SHA and readable-comment checks. The scan and fixture recipes enable
`--rust-docs`, using the installed shared extractor and aggregate report checks.
Rust source and usage-documentation fences add numerical-safety checks;
production-only policies retain their native scopes. Design/policy fragments
and archives retain native/prose coverage, with the added extraction exclusions
declared in `tool.research-repo-tools.semgrep.rustdoc-exclude`. Fixtures retain mixed native,
prose and extracted-code assertions. See the
[archived Rustdoc scan evidence](../archive/tooling_adoption.md#aggregate-rustdoc-adoption-boundary).

A failed scan retains the previous valid report pair and writes
`<output>.attempt.json` with `published: false`; those retained reports describe
the previous attempt. The hosted SARIF workflow uploads only a pair newly
published by its current attempt, then fails on any nonzero scan status. A valid
scan with findings publishes current reports and remains a failure. The workflow
uses the shared `require_current_reports` digest/inventory check before upload.
The pinned package provides representation scopes and failure retention.

---

## Documentation Validation

`just doc-check` builds in-tree workspace documentation with private items and
warnings denied. Run the packaged public documentation check with RRT.

```bash
just doc-package-check
```

RRT builds public library docs from the Cargo archive with default and all
features on the exact stable toolchain declared in `rust-toolchain.toml`.
`just ci` and each hosted `just ci-python-docs` job run this check. The docs.rs
service uses its own compiler, targets, and configuration.

Release-facing version references are checked separately:

```bash
just docs-version-check
```

This compares the Cargo package version against `Cargo.lock`, `pyproject.toml`,
`uv.lock`, `CITATION.cff`, release-pinned README links, active documentation
dependency and `cargo add` snippets, and current-tag benchmark workflow
examples.

After generating a release changelog, run the strict final release gate:

```bash
just release-version-check
```

It invokes `research-repo-tools release check --final-release`, requiring exactly one
current-version changelog heading whose date matches `CITATION.cff`.

---

## Full CI Validation

Run `just ci` for the [PR push gate](#local-coderabbit-review) and release
validation. Use `just --jobs 1 ci` to run the same graph serially.

1. Prepare the locked environment, run `just check` and lint Python fixtures.
2. On macOS, [verify canonical figures](#notebook-validation). Ordinary
   notebook checks are lint-only.
3. Build [packaged public Rustdoc](#documentation-validation) with default
   and all features.
4. Run `just test-python` alongside a sequential lane of `just test-rust`,
   `just bench-compile` and `just examples`.

See [CI validation](ci_validation.md#validator-ownership) for the hosted
equivalents, required checks and cache boundaries.

---

## Test Selection

Use the [validation matrix](#validation-command-selection) for focused commands.
`just test-integration-compile` is a compile-only check. Skip it when running
`just test-integration`, which already builds the release targets.
The [testing guidelines](testing.md#test-commands) explain the routine buckets,
nextest profiles and timeout exceptions.

`test-features` composes `test-unit-features`, `test-doc-features`,
`test-allocation`, and `test-diagnostics-prelude`. The unit and doctest lanes use
`diagnostics,count-allocations,bench`. The unit lane uses a focused nextest
filter in debug and release modes; the doctest lane selects allocation
measurement and diagnostics examples. These selections exclude default tests
and leave `slow-tests` in its existing bucket. Adding or moving feature-gated
tests requires checking nextest discovery with and without these features and
updating `_feature_unit_filter` to cover the difference. Likewise, update the
doctest filters when adding feature-only examples. The allocation lane executes
the public `allocation_api` integration target with `count-allocations`.
The diagnostics lane selects `diagnostics_prelude_covers_opt_in_helpers` in
`prelude_exports` with `diagnostics` enabled.
The hosted `ci-rust-tests` stage reaches all four feature lanes once through
`test-features`; local `just ci` reaches them through `test-rust`.

---

## Slow Correctness Tests

The routine correctness suite has two buckets:

- `just test` runs default tests that should stay under roughly 10 seconds per
  test.
- `just test-slow` runs tests gated by the `slow-tests` feature when a
  deterministic correctness or regression case exceeds that budget.

`just test-slow` runs in release mode with the repository's `slow` nextest
profile. Debug-mode exact-predicate arithmetic can make high-dimensional tests
look like hangs, so slow correctness timing should be measured with the release
recipe. Deterministic slow tests should use `#[cfg(feature = "slow-tests")]`,
not `#[ignore]`. The recipe is the maintained execution path for every test
hidden by that feature and includes feature-gated doctests after the nextest
run. When adding or removing a gate, compare nextest discovery with and without
`--features slow-tests` so the slow-only case is demonstrably owned by this
lane.

---

## Benchmark Profiles

Follow the [tuning workflow](TUNING-PERFORMANCE.md) for before/after evidence
and [select a benchmark](../../benches/README.md#selection-guide) by workload.
Use the `perf` profile for measurements. It inherits from release and restores
ThinLTO with one codegen unit. Keep scientific checks intact in every run.

| Goal | Command |
|------|---------|
| Compile harnesses without sampling | `just bench-compile` |
| Check public API fixtures once | `just bench-smoke` (alias for `just bench-preflight`) |
| Measure the curated public API plan | `just bench`, `just bench-ci` or `just bench-latest` |
| Run the full diagnostic suite | `just bench all` |
| Measure one target | `cargo bench --profile perf --bench <name>` |
| Compare this checkout with the latest stable release | `just performance-local` or `just performance-local topology` |
| Render the retained single-run summary | `just bench-perf-summary` |
| Inspect published archives | `just performance-github-assets [CURRENT BASELINE]` |

`just bench-compile`, its `just ci` step and `just bench all` enable `bench` and
`count-allocations` so the allocation harness always links its measurement code.

Use the [Pachner stress recipes](../../benches/README.md#pachner-stress) for
direct diagnostics or stable Criterion fixtures. The aggregate command takes
`[attempts] [validate_every] [mode]`. The `-3d` and `-4d` recipes accept
`[attempts] [vertices] [validate_every] [output_dir] [mode]`.

Some repair benchmarks need feature-gated fixtures that deliberately construct
invalid-but-structurally-coherent topology. Run those harnesses with
`--features bench`; the `bench` feature exists only for benchmark fixtures and
benchmark-only dependencies, and must not expose normal construction escape
hatches:

```bash
cargo bench --profile perf --features bench --bench pl_manifold_repair -- --noplot
```

Before pushing Rust or benchmark changes, run `just perf-large-scale-smoke`
alongside the [push gate](#local-coderabbit-review). See the
[workloads and time limits](../../benches/README.md#profiles-and-local-guards).
For performance-sensitive changes and PR-ready work, also run `just performance-local`.

### Single runs and saved baselines

Use `just bench-latest` after measured inputs change. It runs
`ci_performance_suite`, `circumsphere_containment` and `locate`.
`just bench-perf-summary` only renders retained, validated measurements into
`benches/PERFORMANCE_RESULTS.md`. Missing or incompatible evidence fails the
render. For the manual topology suite, use `just bench-save-baseline <tag> topology`.

`just bench-preflight [bench_timeout]` executes fixture setup and one operation
for every case in every curated target using Criterion `--test`, without
sampling, saved baselines, or measurement sidecars. Its default and maximum
per-target ceiling is 600 seconds including compilation. `bench-latest` and
other callers of the release plan complete all preflights before sampling the
first target. Fatal benchmark errors always print to stderr without requiring
`bench-logging` or an enabled tracing subscriber.

Manual `just bench-latest` runs allow 30 minutes per target by default.
After discovery, preflight and sampling, the runner checks saved baselines
against the fresh raw files before publishing from a private tree to
`target/criterion`. Preserve that directory between the two revisions.

```bash
# At the baseline revision
just bench-save-baseline last

# At the current revision, measure and compare with last
just bench-latest-vs-last

# Render the comparison again without measuring
just bench-compare last
```

Saved baseline names must start with an ASCII letter or digit and contain only
ASCII letters, digits, dots, underscores, or hyphens. Names must be distinct
without regard to case across the saved samples; `new`, `base`, `change`, and
`report` are reserved. Conflicting existing names are rejected before discovery
or sampling with a rename diagnostic, leaving the previous output unchanged.

If you saved the baseline with an explicit release tag instead, pass that tag
to the report step, for example `just bench-compare v0.7.8`.

Use lower-level `uv run --locked benchmark-utils bench-compare --scope all-benches` only
when you explicitly want an exploratory report over every Criterion result
already present under `target/criterion/`.

### Paired comparisons and release reports

`just performance-local` measures read-only exports of the current tree and
the latest published stable release. The CI performance job uses the same
command and retains the JSON pair under `target/bench-reports/`. It fails on
execution errors or invalid evidence. Timing changes are descriptive.
The [measurement plans](../../benches/README.md#how-the-workflow-fits-together)
explain harness selection, and the [artifact inventory](../../benches/README.md#release-comparison-artifacts)
covers comparability, promotion and README publication.

For release measurements, follow the [release procedure](../RELEASING.md#19-prepare-the-benchmark-comparison).
Discovery allows 30 minutes per target. Each correctness gate and native timing
command has a six-hour ceiling. Both gates must finish before either phase is
timed. A timeout invalidates the affected phase. Recover from the original
checkpoint using the [recovery guide](../RECOVERING_RELEASES.md#110-acquire-release-benchmarks).
Hosted verification uses only the retained measurements.

New report history lives under `docs/performance-runs/` with current report
`docs/performance_current.md`. Existing `docs/performance.md`, prior archives
and old evidence remain byte-identical. Historical Delaunay asset inspection
still uses `just performance-github-assets [CURRENT BASELINE]`, retaining
original host/session metadata and suppressing ratios for separate hosted runs.
The published archive is bound to the captured release ID and tag commit. Scientific single-run
summaries, construction diagnostics and saved-baseline checks retain their
adapter for historical evidence that predates the shared benchmark-series contract.

---

## Examples

Example programs live in:

```text
examples/
```

Validate with:

```bash
just examples
```

Examples must:

- compile
- run successfully
- demonstrate correct API usage

---

## Spell Checking

Documentation and comments are spell‑checked.
`just spell-check` scans every tracked file plus unignored files that are new in
the working tree, so the same recipe covers clean CI checkouts and local work.

Run:

```bash
just spell-check
```

If a legitimate technical word fails:

Add it to:

```text
typos.toml
```

under:

```toml
[default.extend-words]
```

Allowlist the exact acronym or domain term rather than a shorter fragment.
`typos` can split some plural capitalized acronyms unexpectedly; prefer wording
such as “PNG files” over allowlisting the shorter fragment reported by the
diagnostic.

---

## Notebook Validation

Notebook policy for cell identity, source hygiene, deliberate execution, and
tracked artifacts lives in [`notebooks.md`](notebooks.md). Notebook code is
checked directly by Ruff and ty so `.ipynb` cells follow the same Python
standards as repository scripts.

Commands:

```bash
just notebook-check
just notebook-execute notebooks/00_quickstart.ipynb
just notebook-clear-outputs-all
just notebook-reset-from-git
```

`notebook-check` runs notebook hygiene and native notebook code checks without
executing notebooks. Shared lint/advice enforces the configured cell-ID pattern.
`just notebook` launches JupyterLab with caches under `target/notebooks/jupyter`;
additional arguments pass to the shared launch command. Reset is explicit:
`just notebook-reset-from-git` applies the configured index restore and scratch
cleanup; pass `HEAD` to restore that revision instead. Explicit notebook execution writes the executed notebook
under `target/notebooks/notebooks/<notebook-stem>.ipynb` with an adjacent
`.report.json`. Generated figures/data stay under
`target/notebooks/<notebook-stem>/`, leaving
the source notebook unchanged. The
quickstart Euclidean hero preview also defaults to
`target/notebooks/00_quickstart/delaunay_3d_readme.png` and is not a tracked
artifact. The tracked spherical README hero is generated separately with
`just spherical-readme-hero`. Notebook names do not encode expected runtime
because execution cost depends on chosen parameters.

`just notebook-reset-from-git` discards edits to tracked source notebooks by
restoring tracked `.ipynb` files under `notebooks/` from the Git index, removes
`target/notebooks/`, and deletes Jupyter checkpoint directories. Pass an
explicit source when needed, for example `just notebook-reset-from-git HEAD`, to
restore notebooks from a committed tree instead of the current index.

These recipes keep the CI shape stable as notebooks are added or split. The
repository intentionally has no aggregate recipe that executes every notebook.

`just spherical-readme-hero` is the deliberate, potentially long-running
refresh path for `docs/assets/readme/delaunay_spherical_readme.png`. It executes
`notebooks/02_spherical_hero.ipynb` with the perf-profile Rust CLI;
routine notebook checks do not regenerate the tracked hero.

---

## Paper Build

The active validation manuscript and its build instructions live in
[Papers/delaunay-validation](https://github.com/acgetchell/Papers/tree/main/delaunay-validation).
Paper dependencies, TeX tools, and paper CI are maintained there.

Shared validation notebooks and canonical figures remain documentation-owned.
`just notebook-cli` builds their Rust CLI; `just validation-doc-figures-check`
regenerates figures under `target/` and compares them without publication.
Normal macOS CI retains this documentation check and requires no TeX tools.
Only `just validation-doc-figures` explicitly refreshes the canonical figure set.

---

## Markdown Checks

Markdown files are checked with rumdl and spell-checking for handoff. Keep the
non-mutating check before the mutating fixer in user-facing command examples.

Commands:

```bash
just markdown-check
just markdown-fix
```

---

## TOML Checks

TOML files should parse cleanly, pass Taplo linting, and match Taplo
formatting.

Commands:

```bash
just toml-check
just toml-lint
just toml-fmt-check
just toml-fix
```

---

## YAML Checks

YAML and `CITATION.cff` files should match the dprint/pretty_yaml formatting
configuration and pass yamllint.

Commands:

```bash
just yaml-check
just yaml-fix
```

`just yaml-check` runs both `just yaml-fmt-check` and `just yaml-lint`; use
`just yaml-fix` for the mutating dprint formatter.

---

## Shell Script Validation

Shell scripts must pass:

```text
shfmt
shellcheck
```

Run the focused non-mutating validator with:

```bash
just shell-check
```

`just shell-check` composes the focused `just shell-lint` and
`just shell-fmt-check` leaves, and `just ci` includes the aggregate check.

---

## JSON Validation

JSON files should be validated after edits.

Run:

```bash
just json-check
```

---

## CITATION.cff Validation

Citation metadata should pass both YAML style linting and CFF schema
validation.

Run:

```bash
just citation-check
```

---

## GitHub Actions Validation

`just github-actions-check` composes the strict selected-actions allowlist,
pin consistency, `actionlint`, and Zizmor. The allowlist checks every workflow
and nested local composite definition, including new files, through the
installed shared parser.

Run with:

```bash
just action-allowlist
just action-pin-check
just action-lint
```

`just update-actions --dry-run` previews exact SHA and version-comment updates
for opted-in identities in `.github/action-updates.toml`. `--check` detects available updates without writing;
omit the flag to apply them deliberately. This stage stays separate from
`just update`. The publishing authentication action and privileged Dependabot
workflow retain their dedicated review and are excluded from automatic updates.
The updater and offline pin check cover `.github/workflows` and the setup-just
composite. Dependabot's routine version updates exclude `setup-uv` and the three CodeQL subpaths.

For a coordinated update, set `UV_TAG` and `CODEQL_TAG` to the proposed action tags
and `UV_SHA` and `CODEQL_SHA` to their full commits. Preview the exact pair.

```bash
just update-actions --dry-run \
  --candidate "astral-sh/setup-uv@$UV_TAG=$UV_SHA" \
  --candidate "github/codeql-action@$CODEQL_TAG=$CODEQL_SHA"
```

Review every changed location and the CodeQL release record. Copy the printed plan ID into `PLAN_ID` and apply in the same checkout.

```bash
just update-actions --apply-plan "$PLAN_ID" \
  --candidate "astral-sh/setup-uv@$UV_TAG=$UV_SHA" \
  --candidate "github/codeql-action@$CODEQL_TAG=$CODEQL_SHA"
just action-pin-check
```

RRT updates all three CodeQL targets and their reviewed tag and commit together.
The `setup-uv` selector stays at `latest` for future updates. If a tag, policy or scanned
file changes between preview and application, review a fresh plan.

`.github/settings/actions-selected.json` owns the explicit action identities and
ref constraints. Both owner-exemption flags are false. Each approved CodeQL
subpath and the Dependabot reusable-workflow path is listed separately; repository
approval does not approve other subpaths. The publishing authentication action
retains its exact reviewed SHA. Entries ending in `@*` permit an identity's refs;
independent Semgrep rules require full SHAs and readable comments in workflows
and composites. The shared checker treats `./`, `$/`, and `docker://` references
as outside its external-action policy.

`action-allowlist` is reached by `check-config`, `check`, and the single portable CI job
through `github-actions-check`. The duplicate Semgrep allowlist is retired, with
its syntax cases retained in the installed-checker regression suite. Updating
this versioned policy does not apply live GitHub repository settings; that is a
separate authorized operation. The updater policy remains a distinct opt-in
selection, preserving its privileged-action exclusions.

`just zizmor` uses the repository's pinned scanner with the `regular` persona.
It takes a token from `ZIZMOR_GITHUB_TOKEN`, `GH_TOKEN`, or `GITHUB_TOKEN`, in
that order, then tries `gh auth token` for `GH_HOST` (default `github.com`).
Tokens are passed through the environment without being printed. With
authentication, online audits include action SHA/version-comment checks;
without it, the recipe reports that it is running offline. Explicit zizmor
environment settings such as `ZIZMOR_OFFLINE` still apply.

The `zizmor.yml` SARIF workflow runs the pinned shared CLI directly with online
audits required and the same configured persona. It uploads the resulting SARIF;
scanner failures remain failures. Local `just zizmor` uses the same implementation
with the documented unauthenticated offline fallback.

---

## Dependency and Secret Scanning

`just security` composes `just audit` and `just security-secrets`, using the
published shared scanner commands. Exact Gitleaks and OSV-Scanner versions live
in `tool.research-repo-tools.toolchain.binaries`; `just setup-tools` installs and
verifies them. These network/full-history gates run separately from `just check`
and the platform `just ci` matrix.

`just audit` scans `uv.lock`, `Cargo.lock`, and
`tests/fixtures/checkpoint_no_float_roundtrip/Cargo.lock`. Advisory queries need
network access. Go/Rust call analysis is disabled, so the audit does not execute
dependency build code. The existing Cargo audit workflow checks RustSec
advisories separately.

`just security-secrets` scans all reachable Git history plus tracked/nonignored
working files, including new files. Full history is required. Shared defaults
exclude environment/build directories; ignored untracked files, unreachable
objects, binary blobs, archives, and nested repositories are outside the scan.
The shared command redacts secret values and adjacent match text and disables
inline and ambient-ignore bypasses.

The `osv.yml` and `gitleaks.yml` workflows call these same recipes on pull
requests, pushes to `main`, weekly schedules, and manual dispatch. Gitleaks
checks out full history with `fetch-depth: 0`. Both workflows use read-only
repository permissions, fail on findings or incomplete scans, and retain
JSON/SARIF reports from `target/security/` for seven days, including on findings.

---

## Recommended Command Matrix

| Task | Command |
|-----|-----|
| Run lints | `just check` |
| Audit dependencies and scan for secrets | `just security` |
| Audit maintained Python and Rust lockfiles | `just audit` |
| Scan Git history and current files for secrets | `just security-secrets` |
| Fast compile check | `just check-fast` |
| Review the outgoing PR branch and local edits with CodeRabbit | `just review [base]` |
| Review only local edits and new files with CodeRabbit | `just review-uncommitted` |
| Check formatting | `just fmt-check` |
| Check justfile formatting | `just justfile-fmt-check` |
| Apply formatters/auto-fixes | `just fix` |
| Validate Markdown-only changes | `just check-docs` |
| Validate release-version references | `just docs-version-check` |
| Validate final release changelog/citation synchronization | `just release-version-check` |
| Validate `Cargo.toml`/`Cargo.lock` synchronization | `just cargo-lock-check` |
| Validate configuration-only changes | `just check-config` |
| Validate Python scripts/tests | `just python-check` and `just test-python` |
| Lint deliberate static-analysis Python fixtures | `just python-fixture-lint` |
| Validate notebook changes | `just notebook-check` |
| Verify tracked validation figures are current | `just validation-doc-figures-check` |
| Validate shell script changes | `just shell-check` |
| Validate core Rust checks | `just rust-core-check` |
| Run all default test buckets | `just test` |
| Run Rust tests only | `just test-rust` |
| Run CLI-feature binary unit and integration tests | `just test-cli` |
| Run Rust lib unit tests only | `just test-unit` |
| Run doctests only | `just test-doc` |
| Run feature-only library tests, doctests, allocation and diagnostics integrations | `just test-features` |
| Run integration tests | `just test-integration` |
| Compile benchmark harnesses | `just bench-compile` |
| Compile release integration tests without running | `just test-integration-compile` |
| Run examples | `just examples` |
| Update dependency declarations, locks, and repo-owned Cargo tools | `just update` |
| Update Cargo declarations and Cargo/Python dependency locks | `just update-dependencies` |
| Update release metadata with the current UTC date | `just update-version vX.Y.Z` |
| Validate crates.io metadata and dry-run the package | `just publish-check` |
| Run full GitHub-equivalent CI | `just ci` (or `just --jobs 1 ci` for serial execution) |
| Run perf-profile benchmarks | `just bench` |
| Summarize retained Cobertura coverage by file | `just coverage-report [ARGS...]` |
| Inspect notebook cells without execution | `just notebook-inspect PATH [ARGS...]` |
| Preview notebook restoration and cleanup | `just notebook-reset [ARGS...]` |
| Preview obsolete managed installations | `just tools-clean [--keep-root PATH]` |
| Preview selected Actions pin updates | `just update-actions --dry-run` |

---

## CI Expectations

[Hosted CI](ci_validation.md#validator-ownership) covers the same validators as
[local CI](#full-ci-validation) across portable, native and reporting jobs.
Use the [exact-commit release rules](ci_validation.md#exact-commit-release-boundary)
when checking signed evidence.

`.codacy.yml` owns Codacy engine and path policy. Keep Codacy feedback aligned
with repository validators rather than establishing an independent style or
static-analysis regime.

Rust warnings are denied by the manifest lint policy and Clippy warnings are
denied by `just clippy`. Keep any
intentional warning-level exceptions explicit in `Cargo.toml`.

---

## Changelog

The changelog is **auto-generated**.

Never edit manually.

Regenerate with:

```bash
just changelog
```

The shared operation generates with its packaged git-cliff policy, normalizes
history, and rotates completed minor series into `docs/archives/changelog/`.
`just changelog-preview` performs the same preparation without publishing files.
`just changelog-archive` repairs rotation/navigation without regenerating commits.
`just release-notes TAG` reads retained root or archived notes.

Prepare metadata separately, then generate using its declared citation date:

```bash
just update-version vX.Y.Z --date YYYY-MM-DD --previous-release vA.B.C
just changelog-release vX.Y.Z
just release-version-check
just publish-check
```

Metadata updates default to the current UTC date and discover published stable
GitHub history when the predecessor is omitted. The `declared` date policy
permits tagging on a later day without rewriting the preparation date. If that
declared date is deliberately advanced, repeat metadata preparation and
generation. The optional ISO date in `changelog-release TAG [DATE]` overrides
the citation default.
`changelog-preview --tag TAG` uses that default without writing files and also
accepts `--date YYYY-MM-DD`. Final validation requires matching target
heading and citation dates. Create an annotated local tag only after the release
PR is merged:

```bash
just tag vX.Y.Z
```

Trusted main-push CI verifies the default and all-feature Cargo package with `just release-package DIRECTORY`. RRT prepares the crate
and source/run/tool manifest for signing. A checkout-free signer authenticates the producer artifact and retains the signed evidence for 30 days.
Use `just publish-check` for the local dry run that permits uncommitted edits.

`just release-dependency-builds` prepares Python source-build receipts and fetches both Cargo graphs. `just release-dependencies` verifies them.
From the clean merge commit, `just release-evidence` binds the original acquisition and exact generated outputs to the signed main-push selection.
`just release-status` locates the external handoff and its retained records.
`just tag` rechecks that acceptance in the managed Cargo environment and verifies the annotated ref against the reviewed commit.
For an explicit acceptance path, follow [tag recovery](../RECOVERING_RELEASES.md#23-create-and-verify-the-annotated-tag).

The tag push prepares the draft. `just release-stage` attaches the signed crate, canonical benchmark archive, policy and acceptance.
`just release-benchmarks TAG` verifies that transfer on the original hosted dispatch. `just release-inspect TAG` compares the live draft
with the recorded notes and asset inventory. `just release-review TAG` records approval, and `just release-publish TAG` publishes it.

`verify-release.yml` authenticates the immutable release in response to its original published event. `just release-upload TAG` journals that proof
and the reviewed transfer, then opens the protected registry deployment. Before and after approval, the publisher verifies the exact reproduced
Cargo archive. `just release-verify TAG` checks the immutable inventory and crates.io checksum. [Release procedures and recovery](../RELEASING.md)
