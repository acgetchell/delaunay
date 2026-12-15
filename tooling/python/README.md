# Python tooling

Use `just` for validation and tests, or the locked `uv run` commands below
for an individual utility. The [module inventory](../../docs/dev/upstream_integration.md#local-python-modules)
explains which Python code belongs in Delaunay.

## Prerequisites

Install the declared uv version, Git, and platform compiler/linker prerequisites.
Initialize the pinned PyPI toolchain with:

```bash
uv run --locked --managed-python --only-group tooling research-repo-tools setup
```

The tooling and notebook groups use the same pinned research-repo-tools (RRT) release.
Run Semgrep through the locked environment so its native launcher can find
the helper supplied by the `semgrep` extra.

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

Follow the [release guide](../../docs/RELEASING.md) for signed evidence,
draft verification and registry publication. The [recovery guide](../../docs/RECOVERING_RELEASES.md)
covers lost dispatch responses and authenticated read retries.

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

See [benchmark evidence](../../docs/dev/upstream_integration.md#benchmark-evidence)
for single-checkout summaries, named baselines and historical assets.

The paired acquisition and publication declarations ship in the Python source
distribution and install from the wheel under `share/delaunay/tooling/`. Run the
commands from a source checkout with its native harnesses and reviewed local tags.

### Profiling metadata

```bash
uv run --locked delaunay-profile-metadata
```

The command writes host and source metadata to `profiling-results/environment.json` without running benchmarks.
`PROFILE_METADATA_SUITE` selects `timing` (default), `allocations`, `circumsphere_queries`, `hull_queries`,
`memory_footprint`, `traversal` or `validation_components`. A nonempty `BENCH_FILTER_VALUE` takes precedence over
`PROFILE_METADATA_FILTER`. Allocation runs default to `memory_profiling`. Set `PROFILE_METADATA_TITLE`,
`PROFILE_METADATA_MODE` and `GITHUB_REF_NAME` to override the labels.

### Hardware utilities

```bash
uv run --locked research-repo-tools performance host --output target/host.json
```

This command captures versioned host observations.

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

See [dependency update commands](../../docs/dev/commands.md#justfile-usage)
for ordering, lockfiles and recovery. Follow the
[upstream integration checks](../../docs/dev/upstream_integration.md#dependency-upgrades)
when the supplier changes.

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

Follow the [Python development guidelines](../../docs/dev/python.md) for
typing, subprocesses, failure diagnostics and tests. Update this README
when adding, renaming or removing `pyproject.toml` script entrypoints.
