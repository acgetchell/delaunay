# Python tooling

This directory contains Delaunay-specific Python modules. Shared infrastructure
comes from the pinned `research-repo-tools` package. Prefer `just` recipes for validation and tests, and use the
`uv run --locked ...` entrypoints documented here when invoking an individual utility
directly.

## Prerequisites

Install the declared uv version, Git, and platform compiler/linker prerequisites.
Initialize the pinned PyPI toolchain with:

```bash
uv run --locked --managed-python --only-group tooling research-repo-tools setup
```

The installed package and tooling/notebook groups pin
`research-repo-tools==0.3.6`. Shared CLI commands and documented Python APIs own
setup, maintenance, source inventory, subprocesses, archive extraction, worktree
lifecycle, Criterion parsing, file transactions and notebook infrastructure.
Retained adapters own Delaunay science and policy. The
[adoption inventory](../../docs/dev/tooling_adoption.md#remaining-shared-tool-gaps)
records the v0.1.8 integrations and v0.1.9 performance adoption.

The published `semgrep` extra supplies the exact scanner in the locked Python
3.15 environment. Setup, production scans, and fixture checks call the shared
CLI through `uv run`, which activates that environment before the native launcher
resolves its helper. The scanner-selection and Rustdoc scope/retention adapters
are removed under [#673](https://github.com/acgetchell/delaunay/issues/673) and
[#676](https://github.com/acgetchell/delaunay/issues/676).

## CLI entrypoints

Consumer-owned commands are exposed by `pyproject.toml`; all support `--help`.

### Shared maintenance

```bash
just changelog
just changelog-preview
just changelog-release vX.Y.Z
just changelog-preview --tag vX.Y.Z
just changelog-archive
just release-notes vX.Y.Z
just docs-version-check
just release-version-check
just update-version vX.Y.Z --date YYYY-MM-DD --previous-release vA.B.C
just tag vX.Y.Z
uv run --locked --group dev research-repo-tools --help
```

Main-push Cargo CI verifies default and all-feature packages. RRT’s `release cargo-handoff` prepares the original crate and validation manifest.
A separate signer authenticates the producer artifact and signs its manifest. The original benchmarks, their acquisition and publication digests,
and the signed crate meet at `just release-evidence` on the clean merge commit.

RRT prepares the draft and stages the crate, canonical benchmark archive, policy and acceptance. `just release-benchmarks TAG` dispatches
verification of the staged bytes. `--recover-run RUN_ID` recovers a lost response using the original attempt’s retained inputs.
After inspection and recorded review, publish the immutable GitHub release. The read-only published-event workflow supplies the receipt for
`just release-upload TAG`. The protected publisher checks the original proof and reproduced crate before it requests a crates.io token.
`benchmark_history.py` reads the released scientific evidence, including earlier Delaunay archives. [Release steps and recovery](../../docs/RELEASING.md)

`changelog-release` and tagged previews use `changelog.date-source = "citation"`.

Changelog generation normalizes history and retains Unreleased and the latest
minor series in the root, with older series under `docs/archives/changelog/`.
Metadata preparation is separate. `update-version` defaults to UTC today
and published stable GitHub history; explicit date and predecessor arguments
allow offline preparation. The final release gate requires a matching changelog
heading and citation date, while the DOI remains fixed by consumer policy.

### Notebook utilities

```bash
just notebook-check
just notebook-execute notebooks/00_quickstart.ipynb
just notebook-reset-from-git
just validation-doc-figures-check
uv run --locked --group dev --group notebooks research-repo-tools notebooks --help
```

`just notebook-check` invokes shared JSON/output validation, native Ruff and ty
notebook checks, advice, and the declared lowercase kebab-case ID pattern directly.
The Python CLI wrapper is deleted.
It never executes cells. `just notebook-execute` uses the shared locked kernel,
writes `target/notebooks/notebooks/<notebook-stem>.ipynb` and an adjacent
`.report.json`, and leaves the source notebook unchanged. Notebook-generated
figures and data retain `target/notebooks/<notebook-stem>/`.
`just notebook-reset-from-git` restores tracked source notebooks from the Git
index, or from an explicit source such as `HEAD`, and removes generated
notebook artifacts and Jupyter checkpoints.
`just notebook` launches JupyterLab with shared launch policy and scratch caches
under `target/notebooks/jupyter`.

`just validation-doc-figures-check` executes the validation notebook into
`target/` and compares its complete generated PNG set with the tracked
documentation artifacts without publishing changes. The canonical byte check
is composed into `just ci` on macOS.

`delaunay-scripts` is repository-internal and is not distributed as a PyPI
tool. Run shared notebook commands through the locked project environment or the `just`
recipes above. The repository-managed `dev` and `notebooks` dependency groups
provide its Ruff, ty, and nbclient backends. Notebook-specific imports used by
the notebook being executed remain the notebook author's responsibility.

### Benchmark utilities

```bash
just bench-latest
just bench-save-baseline last
just bench-compare last
just bench-perf-summary
just performance-local
just performance-prepare
just performance-release
just performance-readme --preview
just performance-readme
just performance-doc
just performance-github-assets
```

Fresh release-signal workflows call the installed `research-repo-tools` schema-6 scheduler
through `tooling/measurement-release-signal.toml`. Read-only exports preserve each
revision's source provenance, and acquisition uses the current harness for both
revisions. Discovery, gates, exact per-case counts,
saved-copy verification and full raw retention precede publication of
`target/bench-reports/performance.run.json` and its evidence envelope.
The separate topology declaration uses each revision's native harness and
preserves the 12-sample 4D group.

Both complete phases survive scratch cleanup. Incompatible identities preserve
absolute timings and union coverage while suppressing ratios. Release promotion
is stricter and requires distinct labels and compatible evidence. Preparation
captures independent release/ref assertions; acquisition/promotion and README
publication remain separate retry boundaries. The report and README selections
live in consumer TOML, with immutable history under `docs/performance-runs/`.
Existing reports, timing payloads and archives remain unchanged.

The scientific single-checkout adapter still owns construction counters,
summary interpretation and named Criterion baselines.
The published complete acquisition command requires a pair; running it for
`bench-latest` would repeat measurements. The historical asset adapter retains
Delaunay's nested count/coverage and hosted-session checks. It now reads into
private scratch without creating Git worktrees, and cannot promote old evidence
as a complete run. New releases use the shared candidate archive in place of
`benchmark-utils create-release-benchmark-metadata`, which produced the legacy
metadata format. See the [ownership record](../../docs/dev/tooling_adoption.md#declarative-independent-performance-adoption).

The paired acquisition and publication declarations ship in the Python source
distribution and install from the wheel under `share/delaunay/tooling/`. Run the
commands from a source checkout with its native harnesses and reviewed local tags.

### Profiling metadata

```bash
uv run --locked delaunay-profile-metadata
```

The command captures shared host and source metadata into
`profiling-results/environment.json`. `PROFILE_METADATA_TITLE`,
`PROFILE_METADATA_MODE`, `PROFILE_METADATA_FILTER` (or `BENCH_FILTER_VALUE`),
and `GITHUB_REF_NAME` supply consumer labels. It probes the environment without
running benchmarks.

### Hardware utilities

```bash
uv run --locked research-repo-tools performance host --output target/host.json
```

The standalone `hardware-utils` command is retired. The shared command captures
versioned host observations. The local hardware module and historical text/tolerance
rules are retired; measurement reports call the shared capture API directly.

### Coverage workflow

```bash
just coverage-ci
```

`just coverage-ci` writes the Cobertura XML consumed by CI to
`coverage/cobertura.xml`.

### Dependency and tool updates

```bash
just update
just update-dependencies
just update-cargo-dependencies
just update-python-dependencies
just update-tools
just tools-check
```

`just update` upgrades tools before dependencies, updates both Cargo resolution roots, then checks every maintained lockfile.
`just update-python-dependencies` asks the isolated RRT controller to adopt a compatible published supplier from `dependency-sources.toml`.
A successful adoption updates its declaration, the exact Python requirements with their original extras, and `uv.lock` together. Rust follows the
supplier's channel. With no eligible release, routine Python dependency updates continue at the current RRT pin.

Review the supplier release notes and reconcile any separately reviewed workflow selectors and action SHAs with the new release.
`just update-tools` preserves dependency requirements and lockfiles. uv upgrades through its installation owner, and Just uses the shared
`rust-just` pin. [Dependency update commands](../../docs/dev/commands.md#justfile-usage)

## Declarative example checks

```bash
just examples
```

The shared validator consumes [`tooling/examples.toml`](../examples.toml),
which declares the release builds, feature policy, per-command timeouts, and
expected output. A Cargo metadata test keeps the example inventory complete.
See [`tooling/README.md`](../README.md) for the configuration contract.

## Linting and tests

```bash
just python-check
just python-typecheck
just test-python
just python-fix
```

## Maintenance expectations

- Keep scripts typed and covered by focused pytest tests.
- Use documented `research_repo_tools.process` runners; byte-preserving Git
  transport is required for binary diffs. Use shared diagnostic formatting for
  captured failures, whose streams may be bytes.
- Use `subprocess.CompletedProcess[str]` in tests instead of ad hoc mocks.
- Catch specific recoverable exception families; avoid broad
  `except Exception`.
- Update this README when adding, renaming, or removing `pyproject.toml`
  script entrypoints.
