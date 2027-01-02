# CI validation ownership

Local `just ci` retains every validator. Hosted CI runs portable checks once,
prepares managed compilation caches on three platforms, then runs four native
stages per platform. The retained `build (OS)` checks aggregate those results;
the separately required SARIF jobs retain their owners.
`tooling/release-evidence.toml` requires portable, preparation, actual native
stage and package jobs in the same trusted-main run/attempt. Native evidence
names the stage jobs and their runner labels, not the Linux aggregate gates.
The separate signer job authenticates the package producer's immutable
artifact by ID, digest, run and attempt, signs its original manifest, and retains
the crate, manifest and Sigstore bundle together. It executes no checkout code.

<!-- markdownlint-disable-next-line MD033 -->
<a id="timing-before-parallel-native-stages"></a>
<!-- markdownlint-disable-next-line MD033 -->
<a id="earlier-portable-native-split-baseline"></a>

The [archived CI timings](../archive/tooling_adoption.md#timing-before-parallel-native-stages)
cover the sequential native stages and the earlier portable/native split.
For a new comparison, measure hosted runs with equivalent validator and test
coverage. Record total runner usage and follow the
[timing requirements](upstream_integration.md#release-workflow-validation).

## Validator ownership

| Owner | Checks |
|-------|--------|
| `ci-portable`, Linux once | Config and Actions policy, Markdown, spelling, versions, shell/Rust format, shell lint, Semgrep validation and fixtures |
| `ci-python-docs`, Linux/macOS/Windows | Python checks and tests; notebook lint/advice; packaged public Rustdoc with default/all features |
| `ci-python-docs`, macOS | Canonical notebook CLI build, execution and tracked-figure byte comparison, in that order |
| `ci-rust-builds`, Linux/macOS/Windows | Cargo lock/dependencies; Clippy; workspace Rustdoc; benchmark compilation and examples |
| `ci-rust-integrations`, Linux/macOS/Windows | Complete default release integration suite |
| `ci-rust-tests`, Linux/macOS/Windows | Debug/release units, CLI tests, doctests, feature-only units/doctests and public allocation and diagnostics tests |
| Repository Rule SARIF | Complete production native/prose/Rustdoc Semgrep scan, blocking findings and current-generation SARIF upload |
| Clippy SARIF | Linux all-targets/all-feature diagnostics and security reporting |
| Main package producer | Clean default/all-feature native Cargo packages and immutable retained archive |
| Main package signer | Same-attempt producer authentication and signed Cargo manifest; no checkout or package execution |
| Explicit `test-slow` / `ci-slow` | Existing bounded slow correctness bucket, unchanged |

Every native stage verifies the compiler host before running its recipe.
Linux uses `x86_64-unknown-linux-gnu`, macOS uses `aarch64-apple-darwin` and
Windows uses `x86_64-pc-windows-msvc`. Installing a target alone cannot prove
native execution. The matrix has no separate Intel macOS job.

For a cross-check, `cargo check --locked --all-features --target <triple>`
covers the library and binaries. Adding `--all-targets` also builds Criterion's
`alloca` dependency, which needs a C compiler, archiver and headers for the
target. A Linux container can exercise the Linux build and tests on a Mac.
Windows execution still needs the Windows runner.

Python consumer tests start independently of the Rust stages.
Release recipe fixtures install
isolated console entry points, including Windows `.exe`
launchers; extensionless shell scripts do not intercept Windows executable
lookup. Local macOS success cannot establish Windows portability.

Consumer tests compare the complete recipe graph: the remote validator union,
including the production SARIF scan, equals local `ci`; the local environment
setup is a prerequisite, not another validator. Portable/native subsets and
the four native stages are disjoint. Clippy's reporting invocation remains deliberate overlap: native
configuration coverage and SARIF conversion have distinct evidence roles.
No scientific input, assertion, property count, feature lane or measurement plan
is reduced. Performance acquisition remains separate from correctness checks.

## Local ordering and cache ownership

`just ci` synchronizes the locked development/notebook environment, completes
`check`, Python fixture lint, the canonical figure check and packaged public
docs, then overlaps two lanes: all remaining Cargo work in one sequential lane,
and the complete Python test suite. Managed commands and test subprocesses
borrow the prepared environment with `--no-sync`; they do not race environment
installation. Figure generation stays before this overlap because it builds the
checkout's perf-profile CLI. Packaged docs use the shared isolated build helper.
`just --jobs 1 ci` runs the same graph serially. `just ci-native` remains a
sequential composition of the four hosted stage recipes after normal setup.

The [setup action](../../.github/actions/setup-just/action.yml) installs the
pinned uv and locked tooling package, provisions native libraries, synchronizes
managed tools and exports verified paths. Installed tool directories and Cargo
shims stay outside the compilation caches.

The hosted `portable` job loads the locked `dev` group and installs the selected
managed tools for its checks: Cargo with rustfmt from the pinned Rust toolchain,
dprint, rumdl, Taplo, typos, and zizmor. It uses its own managed compilation
cache key so a portable install cannot populate the native preparation cache.

Hosted preparation completes before the native matrix starts. Each stage still
installs and verifies exact tool versions in its own runner; preparation shares
only managed Cargo compilation output through RRT's managed build directory.
That cache is keyed by OS, architecture and consumer tool/dependency
declarations, without a broad restore prefix or installed executable cache.
Windows retains the short `C:/rrt` installation and `C:/rrt-build` compilation
roots. Managed Cargo tool installation on Windows uses HTTP/1.1 after hosted
HTTP/2 framing errors. Managed binary installation retries once after a failed
attempt. A cache miss rebuilds tools without removing a validator.

Preparation does not save consumer `target/` outputs. Each native stage owns a
distinct consumer compilation cache, keyed by stage, OS, architecture, Rust
toolchain, Cargo locks and source commit. Restore prefixes retain the same
stage/platform/toolchain/lock identity. A new source commit can publish refreshed
compilation output instead of competing for one immutable cache entry. Existing
GitHub branch cache isolation remains in force. Clean release-package jobs keep
both cache classes disabled.

## Exact-commit release boundary

Existing `build (OS)` and SARIF check names remain stable. The three lightweight
build gates run on Linux with `always()` and require successful portable,
preparation and complete native-matrix results. Missing, failed, cancelled or
skipped prerequisites fail the gates. Publishing still requires those checks
and `portable` from GitHub Actions app ID 15368; no live branch-rule mutation is
needed. The package producer waits for all gates, and signed evidence separately
requires every actual native stage, required step and native runner label.

RRT requires trusted main-push CI and a complete attempt for the signed Cargo archive. The package producer and signer bind the
archive to its commit, tools and native checks. A release using this policy needs a signed main-push run from the migration commit or later.

Follow [release workflow validation](upstream_integration.md#release-workflow-validation)
for the candidate handoff. Maintainer review binds both verification jobs and
any authenticated read retries to publication. Registry approval requires the
reviewed transfer and the original published-event receipt or its
[authenticated recovery](../RECOVERING_RELEASES.md#214-verify-the-immutable-github-release).
The protected job rechecks the reproduced crate before requesting a token.
