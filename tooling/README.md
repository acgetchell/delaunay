# Tooling configuration

Find the configuration for a `just` recipe here. See
[upstream integration](../docs/dev/upstream_integration.md) for the roles of
research-repo-tools (RRT) and Delaunay, [Python tooling](python/README.md) for command examples,
and the [command guide](../docs/dev/commands.md#justfile-usage) for setup
and maintenance.

## Examples

[`examples.toml`](examples.toml) sets the required features, timeouts and
expected output for `just examples`. Cargo metadata supplies the inventory.
Each locked release build has a 1,800-second deadline and each example has
600 seconds on every supported platform. Output streams during execution.
Expected stdout markers catch skipped workflows, including the diagnostics stub.
New examples need entries only for feature requirements or output assertions.

## Notebook and analysis settings

[`pyproject.toml`](../pyproject.toml) configures the notebook ID pattern,
launch and reset behavior, Markdown line limits, SARIF driver and namespace,
Semgrep scan budgets and Python tool pins. See the
[notebook guide](../docs/dev/notebooks.md) for cell IDs and artifact handling.

## Measurement and publication

| File | Configuration |
|---|---|
| [`profiling-inputs.toml`](profiling-inputs.toml) | Source, harness and version probes for profiling metadata |
| [`measurement-release-signal.toml`](measurement-release-signal.toml) | Paired release measurements with one current harness |
| [`measurement-topology.toml`](measurement-topology.toml) | Topology measurements with each revision's native harness |
| [`performance-release.toml`](performance-release.toml) | Release comparison preparation and acquisition |
| [`performance-report.toml`](performance-report.toml) | Current report, archive paths and initialization checks |
| [`performance-publication.toml`](performance-publication.toml) | README rows, timing statistic, comparison ratios and CSV output |

Profiling and measurement use `research-repo-tools performance cargo-fingerprint`
to record build inputs without exposing raw values. See
[benchmark evidence](../docs/dev/upstream_integration.md#benchmark-evidence)
for single-checkout runs and historical archives.

## Release configuration

| File | Configuration |
|---|---|
| [`release-evidence.toml`](release-evidence.toml) | Trusted main jobs, steps, native runners and Cargo archive guarantee |
| [`release-assets.toml`](release-assets.toml) | Draft identity and stable title matching its tag |
| [`draft-receipt.toml`](draft-receipt.toml) | Original tag-push preparation journal used to authenticate retrieval |
| [`release-workflow.toml`](release-workflow.toml) | Benchmark archive, staged verification and registry dispatch workflows |

See [release steps](../docs/RELEASING.md) and [recovery](../docs/RECOVERING_RELEASES.md).
