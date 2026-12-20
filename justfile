# shellcheck disable=SC2148
# Justfile for delaunay development workflow
# Install just: https://github.com/casey/just
# Usage: just <command> or just --list

# Use bash with strict error handling for all recipes
set shell := ["bash", "-euo", "pipefail", "-c"]

binary_extension := if os_family() == "windows" { ".exe" } else { "" }
perf_delaunay_binary := "target/perf/delaunay" + binary_extension

# Invoke the locked shared CLI; managed execution verifies declared tools first.
rrt := "uv run --locked --group dev research-repo-tools"
# Cargo execution must not resynchronize Python while the local CI lanes overlap.
managed_run := "uv run --locked --no-sync --group dev research-repo-tools toolchain run"
managed := managed_run + " --"
# Cargo commands use the declared toolchain. The release controller lives outside the checkout.
release_tool := "uv run --locked --no-sync research-repo-tools"
release_environment := absolute_path("../release-handoffs/.controllers/" + sha256(justfile_directory()))
release_cargo := release_tool + " toolchain run --tool cargo --"
release_entrypoint := '''
    from research_repo_tools.cli import entrypoint
    from research_repo_tools.config import load
    from research_repo_tools.release_runtime import isolated_release_runtime

    settings = load()
    with isolated_release_runtime(settings):
        import os, sys
        from pathlib import Path
        from research_repo_tools.measurement import resolve_revision
        from research_repo_tools.process import run_git_bytes
        from research_repo_tools.release_backup import evidence_directory

        if sys.argv[1:3] != ["changelog", "tag"] or any(flag in sys.argv for flag in ("--help", "-h", "--dry-run")):
            raise SystemExit(entrypoint())

        # Bind creation and the postcondition to the same clean checkout.
        for key in list(os.environ):
            if key.upper().startswith("GIT_"):
                del os.environ[key]
        tag = sys.argv[3]
        commit = resolve_revision(settings.root, "HEAD")
        if sys.argv[4:5] == ["--acceptance"]:
            expected = evidence_directory(settings.root, settings.publishing.repository, tag, commit).parent / "acceptance.json"
            if len(sys.argv) < 6 or not expected.is_file() or Path(sys.argv[5]).resolve() != expected:
                sys.exit(f"Restore the reviewed candidate acceptance at {expected} before tagging.")
            del sys.argv[4:6]
        if not any(arg == "--commit" or arg.startswith("--commit=") for arg in sys.argv[4:]):
            sys.argv.extend(["--commit", commit])
        if status := entrypoint():
            sys.exit(status)
        kind = run_git_bytes(["--no-pager", "--no-replace-objects", "cat-file", "-t", f"refs/tags/{tag}"], cwd=settings.root)
        if kind.stdout.strip() != b"tag" or resolve_revision(settings.root, tag) != commit:
            sys.exit(f"Stop before pushing. Expected annotated tag {tag} at {commit}.")
        print(f"Verified annotated tag {tag} at {commit}")
'''
actions_inputs := quote(".github/workflows") + " " + quote(".github/actions/setup-just/action.yml")

# Semgrep misreads Python 3.15's positive RLIM_INFINITY on Linux. Keep its
# inherited stack finite until https://github.com/semgrep/semgrep/issues/11979 is fixed.
semgrep_stack_limit := if os() == "linux" { 'if [[ "$(ulimit -Hs)" == unlimited ]]; then ulimit -s 1048576; fi;' } else { "" }

# Common cargo-llvm-cov arguments for all coverage runs.
# Excludes benches/examples from reports while allowing integration tests to
# exercise library code.
[private]
_coverage_base_args := '''--ignore-filename-regex '(^|/)(benches|examples)/' \
  --workspace --lib --tests \
  --verbose'''

# Feature-only library tests; keep this selection aligned with nextest discovery.
[private]
_feature_unit_filter := '''test(core::util::measurement::)
  | test(bench_fixtures::)
  | test(test_verify_conflict_region_completeness_)
  | test(number_of_missed_simplices_counts_disconnected_conflict)
  | test(debug_print_first_delaunay_violation_handles_violations)
  | test(periodic_debug_report_preserves_the_periodic_image_witness)
  | test(tests::basic_alloc_counting)
  | test(tests::alloc_counting_with_vec)
  | test(representative_manifest_allocation_budget_is_bounded)
  | test(decoded_checkpoint_manifest_inspection_is_zero_allocation)'''

import 'just/helpers.just'

# List every public command and its arguments directly from Just.
[default]
[private]
_default:
    @just --list

# Keep the locked release controller outside the checkout at a stable path across retries.
[positional-arguments]
[private]
_release-controller +args:
    just --justfile {{ quote(justfile()) }} release-run --exec-uv {{ quote(release_environment) }} run --locked --active --only-group tooling --no-build --no-python-downloads --cache-dir ../release-handoffs/.uv-cache python -I -c {{ quote(release_entrypoint) }} "$@"

# Check exact external action identities and restricted refs in workflows and composites.
[group('validation')]
action-allowlist:
    {{ rrt }} actions allowlist --policy .github/settings/actions-selected.json .github/workflows .github/actions

# GitHub Actions workflow validation
[group('validation')]
action-lint: _ensure-actionlint
    {{ rrt }} files run --include '.github/workflows/*.yml' --include '.github/workflows/*.yaml' -- uv run --locked actionlint

# Check shared Actions pin consistency and the repository's single CodeQL release.
[group('validation')]
action-pin-check:
    uv run --locked --no-sync --no-python-downloads --offline --group dev research-repo-tools actions check --policy .github/action-updates.toml {{ actions_inputs }}

# Audit every maintained Python and Rust lockfile without executing dependency code.
[group('security')]
audit:
    {{ rrt }} security osv uv.lock Cargo.lock tests/fixtures/checkpoint_no_float_roundtrip/Cargo.lock

# Measure public API performance; select all explicitly for the slow diagnostic suite.
[group('benchmarks and performance')]
[positional-arguments]
bench suite="release-signal": _ensure-uv
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "$1" == "all" ]]; then
        {{ managed }} cargo bench --workspace --profile perf --features bench,count-allocations
    else
        {{ managed }} uv run --locked benchmark-utils run-release-signal --suite "$1"
    fi

# Allocation-contract microbenchmarks for public hot paths.
[group('benchmarks and performance')]
bench-allocations:
    {{ managed }} cargo bench --profile perf --bench allocation_hot_paths --features count-allocations -- --noplot

# Run the same public API measurement plan used by CI and releases.
[group('benchmarks and performance')]
bench-ci: bench-latest

# Render a Markdown comparison against a saved Criterion baseline.
[group('benchmarks and performance')]
bench-compare baseline="last" suite="release-signal" scope="release-signal": _ensure-uv
    {{ managed }} uv run --locked benchmark-utils bench-compare {{ quote(baseline) }} --suite {{ quote(suite) }} --scope {{ quote(scope) }}

# Compile benchmark harnesses without running them.
[group('benchmarks and performance')]
bench-compile:
    @echo "Compiling benchmark harnesses without running them; this can take several minutes on Windows/MSVC."
    {{ managed }} cargo bench --workspace --no-run --features bench,count-allocations

# Run the curated release-signal benchmark set and leave Criterion `new` output.
[group('benchmarks and performance')]
bench-latest bench_timeout="1800": _ensure-uv
    {{ managed }} uv run --locked benchmark-utils run-release-signal --bench-timeout {{ quote(bench_timeout) }}

# Run latest measurements and render the latest-vs-last performance report.
[group('benchmarks and performance')]
bench-latest-vs-last baseline="last" bench_timeout="1800": (bench-latest bench_timeout) && (bench-compare baseline)

# Run Criterion's Pachner move and round-trip stress benchmark.
[group('benchmarks and performance')]
bench-pachner-stress samples="10": (_bench-pachner-stress samples)

# Render a release performance summary from retained, validated measurements.
[group('benchmarks and performance')]
bench-perf-summary: _ensure-uv
    {{ managed }} uv run --locked benchmark-utils generate-summary --strict

# Execute every curated release fixture once without producing timing evidence.
[group('benchmarks and performance')]
bench-preflight bench_timeout="600": _ensure-uv
    {{ managed }} uv run --locked benchmark-utils run-release-signal --preflight-only --bench-timeout {{ quote(bench_timeout) }}

# Save a Criterion baseline for a Delaunay benchmark suite.
[group('benchmarks and performance')]
bench-save-baseline tag suite="release-signal": _ensure-uv
    {{ managed }} uv run --locked benchmark-utils run-release-signal --suite {{ quote(suite) }} --save-baseline {{ quote(tag) }}

# Smoke-test public API fixtures once without statistical sampling.
[group('benchmarks and performance')]
bench-smoke: bench-preflight

# Build the crate in the development profile.
[group('build and setup')]
build:
    {{ managed }} cargo build

# Build the crate in the release profile.
[group('build and setup')]
build-release:
    {{ managed }} cargo build --release

# Check that Cargo.toml and Cargo.lock are synchronized.
[group('validation')]
cargo-lock-check:
    {{ managed }} cargo metadata --locked --format-version 1 > /dev/null

# Changelog management through the pinned shared package.
[group('release')]
changelog:
    {{ managed }} research-repo-tools changelog generate

# Rotate completed minor release series without regenerating history.
[group('release')]
changelog-archive:
    {{ rrt }} changelog archive

# Check generated release history and archive links.
[group('release')]
changelog-check:
    {{ rrt }} changelog check

# Preview changelog generation; tagged previews reuse the prepared citation date.
[group('release')]
[positional-arguments]
changelog-preview *args:
    {{ managed }} research-repo-tools changelog generate --dry-run "$@"

# Generate a prospective release using the citation date, or an explicit ISO date.
[group('release')]
changelog-release tag date="":
    #!/usr/bin/env bash
    set -euo pipefail
    date={{ quote(date) }}
    args=(--tag {{ quote(tag) }})
    if [[ -n "$date" ]]; then args+=(--date "$date"); fi
    {{ managed }} research-repo-tools changelog generate "${args[@]}"

# Run every non-mutating validator outside the test suites.
[group('workflows')]
check: check-config check-docs check-code
    @echo "✅ Checks complete!"

# Check Python, notebooks, shell scripts, dependency hygiene, and Rust.
[group('validation')]
check-code: python-check notebook-check shell-check unused-deps rust-core-check

# Check justfile, JSON, TOML, YAML/CFF, and GitHub Actions configuration.
[group('validation')]
check-config: justfile-fmt-check cargo-lock-check json-check toml-check yaml-check citation-check github-actions-check

# Check Markdown, spelling, and release-version references.
[group('validation')]
check-docs: markdown-check spell-check docs-version-check

# Fast compile check (no binary produced)
[group('build and setup')]
check-fast:
    {{ managed }} cargo check

# CI simulation: comprehensive validation.
[group('workflows')]
ci: _ci-setup check python-fixture-lint _validation-doc-figures-check-if-canonical doc-package-check _ci-execution
    @echo "🎯 CI checks complete!"

# Run every native stage sequentially in one checkout.
[group('workflows')]
ci-native: ci-python-docs ci-rust-builds ci-rust-tests ci-rust-integrations

# Run portable repository checks once; the SARIF workflow owns the production scan.
[group('workflows')]
ci-portable: justfile-fmt-check json-check toml-check yaml-check citation-check github-actions-check check-docs shell-check fmt-check semgrep-validate semgrep-test

# Check Python, notebook hygiene, packaged public docs and canonical figures.
[group('workflows')]
ci-python-docs: python-check notebook-check python-fixture-lint _validation-doc-figures-check-if-canonical doc-package-check test-python

# Check native Cargo policy, Clippy/Rustdoc, benchmark compilation and examples.
[group('workflows')]
ci-rust-builds: cargo-lock-check unused-deps clippy doc-check bench-compile examples

# Run the complete native release integration suite.
[group('workflows')]
ci-rust-integrations: test-integration

# Run native unit, CLI, doctest, optional-feature and allocation test buckets.
[group('workflows')]
ci-rust-tests: test-unit test-cli test-doc test-features

# CI plus the explicit slow correctness bucket.
[group('workflows')]
ci-slow: ci test-slow
    @echo "✅ CI + slow tests passed!"

# Validate CITATION.cff against the Citation File Format schema.
[group('validation')]
citation-check: _ensure-uv
    uvx --from cffconvert==2.0.0 cffconvert --validate -i CITATION.cff

# Clean build artifacts
[group('build and setup')]
clean:
    {{ managed }} cargo clean
    rm -rf target/llvm-cov
    rm -rf coverage_report
    rm -rf coverage

# Run strict Clippy checks for every target with default and all features.
[group('validation')]
clippy:
    {{ managed }} cargo clippy --workspace --all-targets -- -D warnings -W clippy::pedantic -W clippy::nursery -W clippy::cargo
    {{ managed }} cargo clippy --workspace --all-targets --all-features -- -D warnings -W clippy::pedantic -W clippy::nursery -W clippy::cargo

# Coverage analysis for local development (HTML output)
[group('tests and coverage')]
coverage: _ensure-cargo-llvm-cov
    mkdir -p target/llvm-cov
    {{ managed }} cargo llvm-cov {{ _coverage_base_args }} --html --output-dir target/llvm-cov
    @echo "📊 Coverage report generated: target/llvm-cov/html/index.html"

# Coverage analysis for CI (XML output for codecov/codacy)
[group('tests and coverage')]
coverage-ci: _ensure-cargo-llvm-cov
    mkdir -p coverage
    {{ managed }} cargo llvm-cov nextest {{ _coverage_base_args }} --cobertura --output-path coverage/cobertura.xml -P coverage

# Summarize retained Cobertura coverage by file without running tests.
[group('tests and coverage')]
[positional-arguments]
coverage-report *args:
    {{ rrt }} coverage report "$@"

# Run the large-scale 2D diagnostic fixture with progress output.
[group('diagnostics')]
debug-large-scale-2d n="36000" repair_every="1": _ensure-nextest
    DELAUNAY_BULK_PROGRESS_EVERY=2000 DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS=1800 DELAUNAY_LARGE_DEBUG_N_2D={{ quote(n) }} DELAUNAY_LARGE_DEBUG_REPAIR_EVERY={{ quote(repair_every) }} {{ managed }} cargo nextest run --release --profile slow --features slow-tests --test large_scale_debug debug_large_scale_2d -- --exact --nocapture

# Run the large-scale 3D diagnostic fixture with progress output.
[group('diagnostics')]
debug-large-scale-3d n="7500" repair_every="1": _ensure-nextest
    DELAUNAY_BULK_PROGRESS_EVERY=500 DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS=1800 DELAUNAY_LARGE_DEBUG_N_3D={{ quote(n) }} DELAUNAY_LARGE_DEBUG_REPAIR_EVERY={{ quote(repair_every) }} {{ managed }} cargo nextest run --release --profile slow --features slow-tests --test large_scale_debug debug_large_scale_3d -- --exact --nocapture

# Run the large-scale 4D diagnostic fixture with progress output.
[group('diagnostics')]
debug-large-scale-4d n="800" repair_every="1": _ensure-nextest
    DELAUNAY_BULK_PROGRESS_EVERY=100 DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS=1800 DELAUNAY_LARGE_DEBUG_N_4D={{ quote(n) }} DELAUNAY_LARGE_DEBUG_REPAIR_EVERY={{ quote(repair_every) }} {{ managed }} cargo nextest run --release --profile slow --features slow-tests --test large_scale_debug debug_large_scale_4d -- --exact --nocapture

# Run the large-scale 5D diagnostic fixture with progress output.
[group('diagnostics')]
debug-large-scale-5d n="140" repair_every="1": _ensure-nextest
    DELAUNAY_BULK_PROGRESS_EVERY=20 DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS=1800 DELAUNAY_LARGE_DEBUG_N_5D={{ quote(n) }} DELAUNAY_LARGE_DEBUG_REPAIR_EVERY={{ quote(repair_every) }} {{ managed }} cargo nextest run --release --profile slow --features slow-tests --test large_scale_debug debug_large_scale_5d -- --exact --nocapture

# Preview a declared source change; pass --apply to reconcile its manifest and lock.
[group('maintenance')]
[positional-arguments]
dependency-source name *args:
    {{ managed }} research-repo-tools deps source "$@"

# Build rustdoc for the workspace and reject warnings.
[group('validation')]
doc-check:
    RUSTDOCFLAGS='-D warnings' {{ managed }} cargo doc --workspace --no-deps --document-private-items

# Build public rustdoc from the packaged crate with default and all features.
[group('validation')]
doc-package-check:
    {{ managed }} research-repo-tools validation cargo-docs delaunay
    {{ managed }} research-repo-tools validation cargo-docs delaunay --all-features

# Check release-version references against Cargo.toml.
[group('validation')]
docs-version-check:
    {{ rrt }} release check

# Build and run every Rust example.
[group('tests and coverage')]
examples: _ensure-uv
    {{ managed }} research-repo-tools validation cargo-examples tooling/examples.toml

# List selected inputs or run a shared file operation with explicit arguments.
[group('build and setup')]
[positional-arguments]
files +args:
    {{ rrt }} files "$@"

# Fix (mutating): apply formatters/auto-fixes
[group('workflows')]
fix: justfile-fmt toml-fix fmt python-fix shell-fix markdown-fix yaml-fix
    @echo "✅ Fixes applied!"

# Format Rust source files.
[group('validation')]
fmt:
    {{ managed }} cargo fmt --all

# Check Rust source formatting without modifying files.
[group('validation')]
fmt-check:
    {{ managed_run }} --tool cargo -- cargo fmt --all -- --check

# Check the external Actions allowlist, workflow syntax, and security audits.
[group('validation')]
github-actions-check: action-allowlist action-pin-check action-lint zizmor
    @echo "✅ GitHub Actions checks complete!"

# Check JSON files parse cleanly.
[group('validation')]
json-check: _ensure-jq
    {{ rrt }} files run --include '*.json' --batch-size 1 -- jq --slurp 'if length == 1 then empty else error("expected one JSON document") end'

# Format the root and helper justfiles.
[group('validation')]
justfile-fmt:
    just --fmt
    just --fmt --justfile just/helpers.just

# Check root and helper justfile formatting without modifying them.
[group('validation')]
justfile-fmt-check:
    just --fmt --check
    just --fmt --check --justfile just/helpers.just

# Check Markdown formatting and raw line length.
[group('validation')]
markdown-check:
    {{ rrt }} files check-lines
    {{ managed_run }} --tool rumdl -- research-repo-tools files run --include '*.md' --exclude CHANGELOG.md --exclude 'docs/archive/**' --exclude 'docs/archives/changelog/**' -- rumdl check

# Apply automatic Markdown fixes.
[group('validation')]
markdown-fix:
    {{ managed_run }} --tool rumdl -- research-repo-tools files run --include '*.md' --exclude CHANGELOG.md --exclude 'docs/archive/**' --exclude 'docs/archives/changelog/**' -- rumdl check --fix

# Launch configured JupyterLab with private session caches.
[group('notebooks')]
[positional-arguments]
notebook *args: _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools notebooks launch "$@"

# Review selected notebooks with the declared shared advisory policy.
[group('notebooks')]
[positional-arguments]
notebook-advise +files: _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools notebooks advise "$@"

# Run routine non-executing notebook validation.
[group('notebooks')]
notebook-check: _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools files run --include 'notebooks/*.ipynb' --exclude '**/.ipynb_checkpoints/**' -- uv run --locked --group dev --group notebooks research-repo-tools notebooks lint
    uv run --locked --group dev --group notebooks research-repo-tools files run --include 'notebooks/*.ipynb' --exclude '**/.ipynb_checkpoints/**' -- uv run --locked --group dev --group notebooks research-repo-tools notebooks advise

# Clear outputs from one source notebook in place.
[group('notebooks')]
notebook-clear-outputs notebook="notebooks/00_quickstart.ipynb": _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools notebooks clear {{ quote(notebook) }}

# Clear outputs from every source notebook in place.
[group('notebooks')]
notebook-clear-outputs-all: _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools files run --include 'notebooks/*.ipynb' --exclude '**/.ipynb_checkpoints/**' -- uv run --locked --group dev --group notebooks research-repo-tools notebooks clear

# Build the CLI used by notebooks before nbconvert starts its execution timer.
[group('notebooks')]
notebook-cli:
    {{ managed }} cargo build --locked --profile perf --features cli --bin delaunay

# Execute one notebook into target/notebooks without modifying its source.
[group('notebooks')]
notebook-execute notebook="notebooks/00_quickstart.ipynb" output_dir="target/notebooks" timeout="600": _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools notebooks execute {{ quote(notebook) }} --output-dir {{ quote(output_dir) }} --timeout {{ quote(timeout) }}

# Inspect notebook cells and structural repair needs without execution.
[group('notebooks')]
[positional-arguments]
notebook-inspect +files: _ensure-uv
    {{ rrt }} notebooks inspect "$@"

# Check notebook structure and output hygiene without code linting.
[group('notebooks')]
notebook-output-check: _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools files run --include 'notebooks/*.ipynb' --exclude '**/.ipynb_checkpoints/**' -- uv run --locked --group dev --group notebooks research-repo-tools notebooks check

# Preview notebook restoration and cleanup; pass --apply to perform it.
[group('notebooks')]
[positional-arguments]
notebook-reset *args: _ensure-uv
    {{ rrt }} notebooks reset "$@"

# Restore tracked source notebooks and remove generated notebook artifacts.
[group('notebooks')]
notebook-reset-from-git source="index":
    #!/usr/bin/env bash
    set -euo pipefail
    source={{ quote(source) }}
    if [[ "$source" == index ]]; then
        {{ rrt }} notebooks reset --apply
    else
        {{ rrt }} notebooks reset --revision "$source" --apply
    fi

# Install the optional notebook dependency group.
[group('notebooks')]
notebook-setup: _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools notebooks sync

# Run one 3D and one 4D direct Pachner stress workload with topology-scope reports enabled.
[group('benchmarks and performance')]
pachner-stress attempts="100" validate_every="10" mode="round-trip": (_pachner-stress-dim "3d" "9000" attempts validate_every "target/pachner_stress/3d" mode) (_pachner-stress-dim "4d" "1000" attempts validate_every "target/pachner_stress/4d" mode)

# Run one 3D direct Pachner stress workload with topology-scope reports enabled.
[group('benchmarks and performance')]
pachner-stress-3d attempts="100" vertices="9000" validate_every="10" output_dir="target/pachner_stress/3d" mode="round-trip": (_pachner-stress-dim "3d" vertices attempts validate_every output_dir mode)

# Run one 4D direct Pachner stress workload with topology-scope reports enabled.
[group('benchmarks and performance')]
pachner-stress-4d attempts="100" vertices="1000" validate_every="10" output_dir="target/pachner_stress/4d" mode="round-trip": (_pachner-stress-dim "4d" vertices attempts validate_every output_dir mode)

# Quick pre-push 2D-5D large-scale wall-clock smoke guard.
[group('benchmarks and performance')]
perf-large-scale-smoke max_secs="": _ensure-nextest
    #!/usr/bin/env bash
    set -euo pipefail

    max_secs={{ quote(max_secs) }}
    if [[ -n "$max_secs" && ! "$max_secs" =~ ^[1-9][0-9]*$ ]]; then
        echo "❌ max_secs must be a positive integer, got: $max_secs" >&2
        exit 2
    fi

    status=0
    failures=()
    summaries=()

    run_case() {
        local dimension="$1"
        local test_name="$2"
        local n_env="$3"
        local n_points="$4"
        local progress_every="$5"
        local case_secs="${max_secs:-$6}"
        local log_file
        log_file="$(mktemp "${TMPDIR:-/tmp}/delaunay-large-scale-${dimension}.XXXXXX")"

        echo ""
        echo "▶ ${dimension}: ${test_name} (${n_points} vertices, ${case_secs}s cap)"
        # Construction wall-clock guard: validate Levels 1-3 + Level 5 only.
        # Level 4 retains bounded full-scope regression coverage under
        # `just test-slow`; broader Level 4/5 work remains in #482/#483.
        if env \
            DELAUNAY_BULK_PROGRESS_EVERY="$progress_every" \
            DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS="$case_secs" \
            "$n_env=$n_points" \
            DELAUNAY_LARGE_DEBUG_REPAIR_EVERY=1 \
            DELAUNAY_LARGE_DEBUG_VALIDATION=construction \
            {{ managed }} cargo nextest run --release --profile slow --features slow-tests --test large_scale_debug "$test_name" -- --exact --nocapture 2>&1 | tee "$log_file"; then
            echo "✅ ${dimension} completed within the ${case_secs}s test-runtime cap"
            case_status="PASS"
        else
            local code=$?
            echo "❌ ${dimension} failed or exceeded the ${case_secs}s test-runtime cap (exit ${code})"
            failures+=("$dimension")
            status=1
            case_status="FAIL"
        fi

        local insertion_time total_time simplices
        insertion_time="$(awk -F': ' '/Insertion wall time:/ { value=$2 } END { print value }' "$log_file")"
        total_time="$(awk -F': ' '/Total wall time:/ { value=$2 } END { print value }' "$log_file")"
        simplices="$(awk '/Triangulation size:/ { for (i = 1; i <= NF; i++) if ($i ~ /^simplices=/) { sub(/^simplices=/, "", $i); value=$i } } END { print value }' "$log_file")"
        [[ -n "$insertion_time" ]] || insertion_time="n/a"
        [[ -n "$total_time" ]] || total_time="n/a"
        [[ -n "$simplices" ]] || simplices="n/a"
        summaries+=("$dimension|$n_points|$simplices|$insertion_time|$total_time|$case_status")
        rm -f "$log_file"
    }

    run_case "2D" "debug_large_scale_2d" "DELAUNAY_LARGE_DEBUG_N_2D" "32000" "2000" "60"
    run_case "3D" "debug_large_scale_3d" "DELAUNAY_LARGE_DEBUG_N_3D" "9000" "500" "60"
    run_case "4D" "debug_large_scale_4d" "DELAUNAY_LARGE_DEBUG_N_4D" "1000" "100" "180"
    run_case "5D" "debug_large_scale_5d" "DELAUNAY_LARGE_DEBUG_N_5D" "160" "20" "60"

    echo ""
    echo "Large-scale smoke summary:"
    printf '%-4s %10s %12s %18s %18s %8s\n' "Dim" "Vertices" "Simplices" "Insertion wall" "Total wall" "Status"
    printf '%-4s %10s %12s %18s %18s %8s\n' "----" "--------" "---------" "--------------" "----------" "------"
    for row in "${summaries[@]}"; do
        IFS='|' read -r dimension n_points simplices insertion_time total_time case_status <<< "$row"
        printf '%-4s %10s %12s %18s %18s %8s\n' "$dimension" "$n_points" "$simplices" "$insertion_time" "$total_time" "$case_status"
    done

    if (( ${#failures[@]} > 0 )); then
        echo ""
        echo "❌ Large-scale smoke guard failed for: ${failures[*]}"
        exit "$status"
    fi

    echo ""
    echo "✅ Large-scale smoke guard passed for 2D-5D"

# Run a shared declarative performance operation with explicit configuration.
[group('benchmarks and performance')]
[positional-arguments]
performance +args: _ensure-uv
    {{ managed }} research-repo-tools performance "$@"

# Recover owner retention after a callback failure, without acquiring again.
[group('benchmarks and performance')]
[positional-arguments]
performance-capture *args: _ensure-uv
    {{ managed }} research-repo-tools performance capture tooling/performance-release.toml --release-intent "$@"

# Promote an explicit new complete run, or rerender the retained selection offline.
[group('benchmarks and performance')]
[positional-arguments]
performance-doc *args: _ensure-uv
    {{ managed }} research-repo-tools performance promote tooling/performance-report.toml "$@"

# Compare stored GitHub Release benchmark assets without local Cargo runs.
[group('benchmarks and performance')]
performance-github-assets current_tag="" baseline_tag="": _ensure-uv
    #!/usr/bin/env bash
    set -euo pipefail
    current_tag={{ quote(current_tag) }}
    baseline_tag={{ quote(baseline_tag) }}
    tag_pair_state="$(just --quiet _performance-tag-pair-state "$current_tag" "$baseline_tag")"
    if [[ "$tag_pair_state" == "invalid" ]]; then
        exit 2
    fi
    if [[ "$tag_pair_state" == "explicit" ]]; then
        {{ managed }} uv run --locked benchmark-utils performance-github-assets "$current_tag" "$baseline_tag"
    else
        {{ managed }} uv run --locked benchmark-utils performance-github-assets
    fi

# Compare the current tree against the latest stable release and retain a bundle.
[group('benchmarks and performance')]
performance-local suite="release-signal": _ensure-uv
    {{ managed }} research-repo-tools performance measure {{ quote("tooling/measurement-" + suite + ".toml") }} --repository acgetchell/delaunay --mode current-vs-latest --payload target/bench-reports/performance.run.json --manifest target/bench-reports/performance.evidence.json --report target/bench-reports/performance.md

# Capture independent release/ref assertions without timing or publication.
[group('benchmarks and performance')]
[positional-arguments]
performance-prepare *args: _ensure-uv
    {{ managed }} research-repo-tools performance prepare tooling/performance-release.toml --release-intent --checkpoint target/bench-reports/release-checkpoint "$@"

# Render retained raw evidence again after a report-promotion failure.
[group('benchmarks and performance')]
performance-promote: _ensure-uv
    {{ managed }} research-repo-tools performance promote tooling/performance-report.toml --payload target/bench-reports/performance.run.json --manifest target/bench-reports/performance.evidence.json

# Validate retained release measurements and atomically publish README assets/table.
[group('benchmarks and performance')]
[positional-arguments]
performance-readme *args: _ensure-uv
    {{ managed }} research-repo-tools performance readme tooling/performance-release.toml "$@"

# Acquire once and freeze independent owner assertions before promoting reports.
[group('benchmarks and performance')]
[positional-arguments]
performance-release *args: _ensure-uv
    {{ managed }} research-repo-tools performance release tooling/performance-release.toml --release-intent --checkpoint target/bench-reports/release-checkpoint --progress-cadence 300 "$@"

# Resume only the original acquisition checkpoint and owner record.
[group('benchmarks and performance')]
[positional-arguments]
performance-resume *args: _ensure-uv
    just performance-release --resume "$@"

# Run the selected CI benchmark suite for one compiler/code pair.
[group('benchmarks and performance')]
profile toolchain="" code_ref="current": _ensure-jq _ensure-toolchain
    #!/usr/bin/env bash
    set -euo pipefail

    repo_root="$(pwd)"
    requested_toolchain={{ quote(toolchain) }}
    requested_ref={{ quote(code_ref) }}
    workdir="$repo_root"
    cleanup_worktree=0

    cleanup() {
        if [[ "$cleanup_worktree" -eq 1 ]]; then
            git worktree remove --force "$workdir" >/dev/null 2>&1 || true
            rm -rf "$(dirname "$workdir")"
        fi
    }

    if [[ "$requested_ref" == "current" && -n "$requested_toolchain" ]]; then
        if [[ ! "$requested_toolchain" =~ ^([0-9]+(\.[0-9]+){0,2}|stable|beta|nightly)([-+].*)?$ ]]; then
            requested_ref="$requested_toolchain"
            requested_toolchain=""
        fi
    fi

    if [[ "$requested_ref" != "current" && "$requested_ref" != "." ]]; then
        tmp_parent="$(mktemp -d "${TMPDIR:-/tmp}/delaunay-profile.XXXXXX")"
        workdir="$tmp_parent/worktree"
        cleanup_worktree=1
        trap cleanup EXIT
        git worktree add --detach "$workdir" "$requested_ref"
    fi

    if [[ -z "$requested_toolchain" ]]; then
        requested_toolchain="$(
            grep -E '^[[:space:]]*channel[[:space:]]*=' "$workdir/rust-toolchain.toml" \
                | head -n 1 \
                | cut -d '=' -f 2 \
                | tr -d ' "' \
                || true
        )"
    fi

    if [[ -z "$requested_toolchain" ]]; then
        echo "❌ No toolchain argument provided and no rust-toolchain.toml channel found."
        exit 1
    fi

    safe_ref="$(
        if [[ "$requested_ref" == "current" || "$requested_ref" == "." ]]; then
            printf 'current'
        else
            printf '%s' "$requested_ref"
        fi | tr -c 'A-Za-z0-9._-' '_'
    )"
    safe_toolchain="$(printf '%s' "$requested_toolchain" | tr -c 'A-Za-z0-9._-' '_')"
    run_dir="$repo_root/target/profile-runs/${safe_ref}-${safe_toolchain}"
    mkdir -p "$run_dir"

    echo "📌 Code ref: $requested_ref"
    echo "🦀 Rust toolchain: $requested_toolchain"
    echo "📊 Benchmark: ci_performance_suite"
    echo "📁 Results: $run_dir"

    {{ managed }} rustup toolchain install "$requested_toolchain" --profile minimal

    rustc_version="$({{ managed }} rustup run "$requested_toolchain" rustc --version)"
    cargo_version="$({{ managed }} rustup run "$requested_toolchain" cargo --version)"

    {
        echo "# Profile Run"
        echo
        echo "- Code ref: $requested_ref"
        echo "- Workdir: $workdir"
        echo "- Commit: $(git -C "$workdir" rev-parse HEAD)"
        echo "- Dirty tree: $(if [[ "$workdir" == "$repo_root" && -n "$(git status --short)" ]]; then echo yes; else echo no; fi)"
        echo "- Requested toolchain: $requested_toolchain"
        echo "- rustc: $rustc_version"
        echo "- cargo: $cargo_version"
        echo "- Cargo profile: cargo bench --profile perf"
        echo "- Benchmark harness: ci_performance_suite"
    } > "$run_dir/profile_metadata.md"

    # Resolve the launcher here, then run Cargo in the selected revision.
    CARGO_TARGET_DIR="$run_dir/target" \
        {{ managed }} bash -c 'cd "$1" && exec rustup run "$2" cargo bench --profile perf --bench ci_performance_suite' \
            profile "$workdir" "$requested_toolchain" 2>&1 | tee "$run_dir/ci_performance_suite.log"

# Profile 3D construction with Samply in the development configuration.
[group('benchmarks and performance')]
profile-dev: _ensure-samply
    PROFILING_DEV_MODE=1 {{ managed }} samply record cargo bench --profile perf --bench construction_scaling -- "construction/3D/5000v/construct"

# Profile allocation-heavy construction with Samply.
[group('benchmarks and performance')]
profile-mem: _ensure-samply
    {{ managed }} samply record cargo bench --profile perf --bench memory_footprint --features count-allocations -- memory_profiling

# Pre-publish validation: checks crates.io metadata rules that cargo publish --dry-run does NOT catch
# Validate crates.io metadata and run cargo publish --dry-run.
[group('release')]
publish-check: _ensure-toolchain
    {{ managed }} research-repo-tools validation cargo-metadata --package delaunay
    {{ managed }} cargo publish --locked --allow-dirty --dry-run

# Run every non-mutating Python source check.
[group('validation')]
python-check: _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools python check
    @echo "✅ Python source checks complete!"

# Apply Ruff lint fixes and formatting to Python source.
[group('validation')]
python-fix: _ensure-uv
    {{ rrt }} python fix

# Lint deliberate Python fixtures with the full configured Ruff policy.
[group('validation')]
python-fixture-lint: _ensure-uv
    uv run --locked ruff check tests/semgrep/

# Check Python formatting with Ruff.
[group('validation')]
python-format-check: _ensure-uv
    {{ rrt }} files run --include '*.py' --include '*.pyi' -- uv run --locked ruff format --check --

# Lint Python source with Ruff.
[group('validation')]
python-lint: _ensure-uv
    {{ rrt }} files run --include '*.py' --include '*.pyi' -- uv run --locked ruff check --

# Synchronize development Python dependencies from the lockfile.
[group('build and setup')]
python-sync: _ensure-uv
    uv sync --locked --group dev

# Type-check Python support code with ty.
[group('validation')]
python-typecheck: _ensure-uv
    uv run --locked --group dev --group notebooks research-repo-tools python typecheck

# Inspect release assets or recover an authenticated draft.
[group('release')]
[positional-arguments]
release-assets +args:
    just _release-controller release assets "$@"

# Verify staged benchmarks, recover a dispatch receipt, or resume a failed draft read.
[group('release')]
[positional-arguments]
release-benchmarks tag *args:
    just _release-controller release workflow benchmarks "$@"

# Verify the published dependencies before release work.
[group('release')]
[positional-arguments]
release-dependencies:
    {{ release_cargo }} research-repo-tools release dependencies

# Prepare source-build receipts and fetch the reviewed Cargo graphs.
[group('release')]
[positional-arguments]
release-dependency-builds:
    uv sync --locked --group dev
    just release-fetch-dependencies
    {{ release_cargo }} research-repo-tools release dependency-builds

# Accept the original acquisition and the signed native CI selection for clean HEAD.
[group('release')]
[positional-arguments]
release-evidence:
    just _release-controller release evidence accept

# Fetch all Cargo graphs declared by the release provenance policy.
[group('release')]
[positional-arguments]
release-fetch-dependencies:
    {{ release_tool }} release cargo-fetch

# Require the immutable release event and successful checks on its exact commit.
[group('release')]
[positional-arguments]
release-gate tag:
    just _release-controller release gate "$@"

# Compare the staged files and generated notes against the original records.
[group('release')]
[positional-arguments]
release-inspect tag:
    just _release-controller release workflow inspect "$@"

# Print retained release notes for a tag.
[group('release')]
[positional-arguments]
release-notes tag:
    {{ rrt }} changelog notes "$1"

# Verify default and all-feature Cargo dry runs and optionally retain their identical crate.
[group('release')]
[positional-arguments]
release-package directory="":
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ -n "$1" ]]; then
        set -- --output "$1"
    else
        set --
    fi
    {{ release_cargo }} research-repo-tools validation cargo-package --package delaunay "$@"

# Verify clean HEAD against the original acquisition and publication receipt offline.
[group('release')]
[positional-arguments]
release-preflight commit="":
    if [[ -n "$1" && "$1" != "$(git --no-pager rev-parse HEAD)" ]]; then echo "Preflight requires the selected commit at HEAD" >&2; exit 1; fi
    just _release-controller release workflow preflight

# Publish the reviewed immutable inventory to GitHub.
[group('release')]
[positional-arguments]
release-publish tag *args:
    just _release-controller release workflow publish "$@" --approve

# Recover the original failed published event using the reviewed Cargo candidate.
[group('release')]
[positional-arguments]
release-recover-event tag +args:
    just _release-controller release workflow recover-event "$@"

# Check the exact crates.io version without uploading.
[group('release')]
[positional-arguments]
release-registry tag +args:
    just _release-controller release registry "$@"

# Freeze the reviewed digest of the staged draft and verified benchmark run.
[group('release')]
[positional-arguments]
release-review tag *args:
    just _release-controller release workflow review "$@"

# Invoke a Just recipe under the reviewed exact uv, including from a mismatched shell.
[env("RRT_RELEASE_JUST", just_executable())]
[env("RRT_RELEASE_JUSTFILE", justfile())]
[env("RRT_RELEASE_PATH", env("PATH"))]
[env("RRT_RELEASE_UV", env("UV", ""))]
[env("RRT_RELEASE_UV_RUN_RECURSION_DEPTH", env("UV_RUN_RECURSION_DEPTH", ""))]
[env("RRT_RELEASE_VIRTUAL_ENV", env("VIRTUAL_ENV", ""))]
[group('release')]
[positional-arguments]
[script("bash", "-euo", "pipefail")]
release-run +args:
    checkout=$(pwd -P)
    case "$OSTYPE" in darwin*|msys*|cygwin*) shopt -s nocasematch ;; esac
    release_uv=
    while IFS= read -r candidate; do
        [[ "$candidate" == /* && "$candidate" != "$checkout/"* ]] || continue
        directory=$(cd -P -- "${candidate%/*}" && pwd -P) || continue
        resolved=$(command -p realpath "$candidate") || continue
        [[ "$directory/" != "$checkout/"* && "$resolved" != "$checkout/"* ]] || continue
        release_uv=$resolved
        break
    done < <(type -aP uv)
    if [[ -z "$release_uv" ]]; then
        echo 'release-run requires uv outside the checkout on an absolute PATH entry' >&2
        exit 1
    fi
    bootstrap=$(command -p cat <<'PY'
    import os, re, subprocess, sys, tomllib
    from pathlib import Path
    with open("pyproject.toml", "rb") as manifest:
        tool = tomllib.load(manifest).get("tool")
    uv = tool.get("uv") if isinstance(tool, dict) else None
    pin = uv.get("required-version") if isinstance(uv, dict) else None
    if not isinstance(pin, str) or not re.fullmatch(r"==(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", pin):
        sys.exit("release-run requires [tool.uv].required-version = ==X.Y.Z")

    # The bootstrap interpreter is temporary. Restore the caller's resolver and controller identity.
    for key in ("PATH", "UV", "UV_RUN_RECURSION_DEPTH", "VIRTUAL_ENV"):
        original = os.environ.pop("RRT_RELEASE_" + key)
        if original:
            os.environ[key] = original
        else:
            os.environ.pop(key, None)
    selected = os.environ.pop("RRT_RELEASE_JUSTFILE")
    just_executable = os.environ.pop("RRT_RELEASE_JUST")
    uv_executable, *args = sys.argv[1:]
    checkout = Path(selected).resolve().parent
    entries = (Path(entry) for entry in os.get_exec_path())
    os.environ["PATH"] = os.pathsep.join([
        str(Path(uv_executable).parent),
        *(str(path) for path in entries if path.is_absolute() and not path.is_relative_to(checkout) and not path.resolve().is_relative_to(checkout)),
    ])
    if os.name == "nt":
        os.environ["NoDefaultCurrentDirectoryInExePath"] = "1"
    if args[0] == "--exec-uv":
        if len(args) < 3:
            sys.exit("release-run --exec-uv requires an environment argument and a uv command")
        environment, *arguments = args[1:]
        if environment:
            os.environ["VIRTUAL_ENV"] = environment
        command = [uv_executable, *arguments]
    else:
        command = [just_executable, "--justfile", selected, *args]
    if subprocess.check_output([uv_executable, "--version"], text=True).split()[:2] != ["uv", pin[2:]]:
        if args[0] == "--exec-uv":
            command = ["uv", *arguments]
        command = [uv_executable, "tool", "run", "--no-config", "--isolated", "--from", "uv" + pin, "--", *command]
    sys.exit(subprocess.run(command).returncode)
    PY
    )
    exec "$release_uv" run --no-config --no-project --isolated --python '>=3.11,<4' python -I -c "$bootstrap" "$release_uv" "$@"

# Stage the signed crate and original benchmark archive on the authenticated draft.
[group('release')]
[positional-arguments]
release-stage *args:
    just _release-controller release workflow stage "$@" --approve

# Show the retained release state for the current commit.
[group('release')]
[positional-arguments]
release-status *args:
    just _release-controller release workflow status "$@"

# Dispatch the protected crates.io upload or recover its recorded outcome.
[group('release')]
[positional-arguments]
release-upload tag *args:
    just _release-controller release workflow upload "$@" --approve

# Verify the published inventory and the crates.io checksum.
[group('release')]
[positional-arguments]
release-verify tag:
    just _release-controller release workflow verify "$@" --attempts 7 --interval 10

# Require matching final changelog and citation dates.
[group('release')]
release-version-check:
    {{ rrt }} release check --final-release

# Review committed and local changes against the PR base with CodeRabbit.
[group('review')]
review base="origin/main":
    {{ rrt }} review branch --base={{ quote(base) }}

# Review staged, unstaged, and new files without committed branch changes.
[group('review')]
review-uncommitted:
    {{ rrt }} review uncommitted

# Run the opt-in companion binary with the CLI feature and perf profile.
[group('build and setup')]
[positional-arguments]
run *args:
    {{ managed }} cargo run --locked --profile perf --features cli --bin delaunay -- "$@"

# Run the complete non-mutating Rust validation surface.
[group('validation')]
rust-core-check: fmt-check clippy doc-check semgrep-validate semgrep semgrep-test
    @echo "✅ Rust core checks complete!"

# Run the network-dependent vulnerability and full-history secret gates.
[group('security')]
security: audit security-secrets

# Scan reachable Git history and current files with redacted reports.
[group('security')]
security-secrets:
    {{ rrt }} security secrets

# Repository-owned Semgrep rules for project-specific Rust diagnostics.
[group('validation')]
semgrep: semgrep-scan

# Scan native inputs and Rustdoc blocks into a validated JSON/SARIF pair.
[private]
semgrep-scan output="target/semgrep": _ensure-uv
    #!/usr/bin/env bash
    set -euo pipefail
    output=$(uv run --locked --no-sync python -c 'from pathlib import Path; import sys; print((Path.cwd() / sys.argv[1]).as_posix())' {{ quote(output) }})
    rm -f -- "${output}.attempt.json"
    {{ semgrep_stack_limit }} {{ rrt }} semgrep scan --include '*.rs' --include 'tooling/python/*.py' --include 'tests/tooling/*.py' \
        --include '.github/workflows/*.yml' --include '.github/workflows/*.yaml' \
        --include '.github/actions/**/*.yml' --include '.github/actions/**/*.yaml' \
        --include '*.md' --include CITATION.cff --include justfile \
        --include 'notebooks/*.ipynb' --include 'doctests/*.txt' \
        --exclude 'tests/semgrep/**' --rust-docs --output "$output"

# Test local and shared Semgrep rules against their fixtures.
[group('validation')]
semgrep-test: _ensure-uv
    {{ semgrep_stack_limit }} {{ rrt }} semgrep check-fixtures --rust-docs

# Validate local and shared rules with the locked Semgrep scanner.
[group('validation')]
semgrep-validate: _ensure-uv
    {{ semgrep_stack_limit }} {{ rrt }} semgrep validate

# Install required tools and build the development profile.
[group('build and setup')]
setup: setup-tools build
    echo "✅ Setup complete! Run 'just' to see available commands."

# Install and verify repository development tools.
[doc('Install and verify repository development tools.')]
[group('build and setup')]
setup-tools:
    uv run --locked --managed-python --only-group tooling research-repo-tools setup

# Run ShellCheck and verify shfmt formatting.
[group('validation')]
shell-check: shell-lint shell-fmt-check
    @echo "✅ Shell checks complete!"

# Format tracked and new shell scripts with shfmt.
[group('validation')]
shell-fix: _ensure-shfmt
    {{ rrt }} files run --include '*.sh' -- uv run --locked shfmt -w

# Check tracked and new shell-script formatting with shfmt.
[group('validation')]
shell-fmt-check: _ensure-shfmt
    {{ rrt }} files run --include '*.sh' -- uv run --locked shfmt -d

# Lint tracked and new shell scripts with ShellCheck.
[group('validation')]
shell-lint: _ensure-shellcheck
    {{ rrt }} files run --include '*.sh' --batch-size 4 -- uv run --locked shellcheck -x

# Spell check (typos)
[group('validation')]
spell-check:
    {{ managed_run }} --tool typos-cli -- research-repo-tools files run --exclude typos.toml -- typos --config typos.toml --force-exclude --exclude typos.toml --

# Deliberately refresh the slow notebook-backed spherical README hero.
[group('notebooks')]
spherical-readme-hero: _ensure-uv notebook-cli
    #!/usr/bin/env bash
    set -euo pipefail
    DELAUNAY_BINARY={{ quote(perf_delaunay_binary) }} DELAUNAY_SPHERICAL_HERO_FIGURE="docs/assets/readme/delaunay_spherical_readme.png" just notebook-execute notebooks/02_spherical_hero.ipynb target/docs/notebooks 1800

# Create an annotated tag after revalidating the saved native and benchmark evidence.
[group('release')]
[positional-arguments]
tag version *args:
    just _release-controller changelog tag "$@"

# Replace the local release tag after revalidating the saved evidence.
[group('release')]
[positional-arguments]
tag-force version *args:
    just tag "$@" --force

# Preview the annotated release tag for the selected commit.
[group('release')]
[positional-arguments]
tag-preview version *args:
    just tag "$@" --dry-run

# Export a shared configuration or workflow template.
[group('build and setup')]
[positional-arguments]
templates +args: _ensure-uv
    {{ rrt }} templates "$@"

# Run Python tooling tests before the maintained Rust correctness buckets.
[group('workflows')]
test: test-python test-rust
    @echo "✅ Test workflow passed!"

# Run public allocation-contract integration tests.
[group('tests and coverage')]
test-allocation: _ensure-nextest
    {{ managed }} cargo nextest run --profile ci --test allocation_api --features count-allocations -- --nocapture

# Run CLI-feature binary unit and integration tests in the release profile.
[group('tests and coverage')]
test-cli: _ensure-nextest
    {{ managed }} cargo nextest run --release --profile ci --features cli --bin delaunay --bin pachner-stress --test cli

# Run diagnostics-feature integration tests with captured output.
[group('diagnostics')]
test-diagnostics: _ensure-nextest
    {{ managed }} cargo nextest run --profile ci --test circumsphere_debug_tools --features diagnostics -- --nocapture

# Verify the opt-in diagnostics exports without repeating default integrations.
[group('tests and coverage')]
test-diagnostics-prelude: _ensure-nextest
    {{ managed }} cargo nextest run --release --profile ci --test prelude_exports --features diagnostics -E 'test(=diagnostics_prelude_covers_opt_in_helpers)'

# Run Rust doctests in the release profile.
[group('tests and coverage')]
test-doc:
    {{ managed }} cargo test --doc --release --verbose

# Run allocation and diagnostics examples excluded from default doctests.
[group('tests and coverage')]
test-doc-features:
    {{ managed }} cargo test --doc --release --features diagnostics,count-allocations,bench measure_with_result
    {{ managed }} cargo test --doc --release --features diagnostics,count-allocations,bench debug_print_first_delaunay_violation
    {{ managed }} cargo test --doc --release --features diagnostics,count-allocations,bench number_of_missed_simplices

# Run feature-only library tests, doctests, and allocation and diagnostics integrations.
[group('tests and coverage')]
test-features: test-unit-features test-doc-features test-allocation test-diagnostics-prelude

# Run default integration tests in release mode under the normal 10-second budget.
# Narrow test-specific overrides grant headroom to boundary-running cases.
[group('tests and coverage')]
test-integration: _ensure-nextest
    {{ managed }} cargo nextest run --release --profile ci --test '*'

# Compile release integration tests without running them.
[group('tests and coverage')]
test-integration-compile: _ensure-nextest
    {{ managed }} cargo nextest run --release --test '*' --no-run

# test-integration-fast: runs integration tests but skips proptests (tests prefixed with `prop_`)
#
# Useful for quick local validation on changes that don't touch the property-test surface area.
# To run the full (slow) property suite, use: just test-integration
#
# Note: `--skip prop_` is a substring filter applied by the Rust test harness.
[doc('Run release integration tests while skipping property tests.')]
[group('tests and coverage')]
test-integration-fast: _ensure-nextest
    {{ managed }} cargo nextest run --release --profile ci --test '*' -- --skip prop_

# Run Python support-script tests with pytest.
[group('tests and coverage')]
test-python: _ensure-uv
    {{ semgrep_stack_limit }} uv run --locked --no-sync pytest

# Run default Rust target classes and feature-only coverage once.
[group('tests and coverage')]
test-rust: test-unit test-integration test-cli test-doc test-features
    @echo "✅ Rust tests passed!"

# Run correctness tests that exceed the 10s default-suite budget.
# Slow tests run in release mode because debug exact-predicate paths can turn
# a slow correctness check into a local timeout.
[doc('Run release correctness tests that exceed the default per-test budget.')]
[group('tests and coverage')]
test-slow: _ensure-nextest
    {{ managed }} cargo nextest run --release --profile slow --features slow-tests
    {{ managed }} cargo test --doc --release --features slow-tests

# Run Rust lib unit tests in debug and release profiles.
[group('tests and coverage')]
test-unit: _ensure-nextest
    {{ managed }} cargo nextest run --profile debug --lib
    {{ managed }} cargo nextest run --release --profile ci --lib

# Run feature-only lib unit tests in debug and release profiles.
[group('tests and coverage')]
test-unit-features: _ensure-nextest
    {{ managed }} cargo nextest run --profile debug --lib --features diagnostics,count-allocations,bench -E {{ quote(_feature_unit_filter) }}
    {{ managed }} cargo nextest run --release --profile ci --lib --features diagnostics,count-allocations,bench -E {{ quote(_feature_unit_filter) }}

# Run TOML parsing, lint, and formatting checks.
[group('validation')]
toml-check: toml-parse-check toml-lint toml-fmt-check
    @echo "✅ TOML checks complete!"

# Format tracked TOML files with Taplo.
[group('validation')]
toml-fix:
    {{ managed_run }} --tool taplo-cli -- research-repo-tools files run --include '*.toml' -- taplo fmt

# Check tracked TOML formatting with Taplo.
[group('validation')]
toml-fmt-check:
    {{ managed_run }} --tool taplo-cli -- research-repo-tools files run --include '*.toml' -- taplo fmt --check

# Lint tracked TOML files with Taplo.
[group('validation')]
toml-lint:
    {{ managed_run }} --tool taplo-cli -- research-repo-tools files run --include '*.toml' -- taplo lint

# Check that tracked TOML files parse cleanly.
[group('validation')]
toml-parse-check: _ensure-uv
    {{ rrt }} files run --include '*.toml' --batch-size 1 -- uv run --locked python -c 'import pathlib, sys, tomllib; tomllib.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))'

# Inspect declared tools without installing or synchronizing dependencies.
[group('build and setup')]
tools-check:
    uv run --locked --no-sync --no-python-downloads research-repo-tools toolchain check

# Preview obsolete managed installations; pass --apply to delete selected installs.
[group('build and setup')]
[positional-arguments]
tools-clean *args:
    uv run --locked --no-sync --no-python-downloads research-repo-tools toolchain clean "$@"

# Export verified managed paths for GitHub Actions.
[group('build and setup')]
tools-export:
    uv run --locked --no-sync --no-python-downloads research-repo-tools toolchain export

# Check inherited Python tool declarations, lock entries, and executables.
[group('build and setup')]
tools-python-check:
    uv run --locked --no-sync --no-python-downloads research-repo-tools toolchain python-tools-check

# Install or repair only declared release binaries in the existing environment.
[group('build and setup')]
tools-sync-binaries:
    uv run --locked --no-sync --no-python-downloads python -I -X utf8 -m research_repo_tools toolchain sync-binaries

# Check for unused direct Cargo dependencies.
[group('validation')]
unused-deps: _ensure-cargo-machete
    {{ managed }} cargo machete

# Update dependency requirements, locks, managed Cargo tools, and the active uv pin.
[group('build and setup')]
update: update-tools update-dependencies
    @echo "✅ Repository dependencies and tools updated."

# Preview or apply the explicitly selected GitHub Actions pin updates.
[group('build and setup')]
[positional-arguments]
update-actions *args: _ensure-uv
    uv run --locked --only-group tooling --inexact research-repo-tools actions update --policy .github/action-updates.toml {{ actions_inputs }} "$@"

# Advance Cargo dependency declarations and lockfile entries for every resolution root.
[doc('Update repository Cargo dependency requirements and lockfiles.')]
[group('build and setup')]
update-cargo-dependencies:
    uv run --locked --only-group tooling --inexact research-repo-tools toolchain run -- cargo upgrade --incompatible allow
    uv run --locked --only-group tooling --inexact research-repo-tools toolchain run -- cargo upgrade --manifest-path tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml --incompatible allow
    uv run --locked --only-group tooling --inexact research-repo-tools toolchain run -- cargo update
    uv run --locked --only-group tooling --inexact research-repo-tools toolchain run -- cargo update --manifest-path tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml

# Upgrade declared Cargo tools and release binaries; publish verified TOML pins.
[doc('Upgrade only declared managed Cargo tools and release binaries.')]
[group('build and setup')]
[positional-arguments]
update-cargo-tools *args:
    uv run --locked --only-group tooling --inexact research-repo-tools toolchain upgrade "$@"

# Advance dependency requirements and lockfiles, then audit every maintained lock.
[doc('Update Cargo/Python dependencies and audit all maintained lockfiles.')]
[group('build and setup')]
update-dependencies: update-cargo-dependencies update-python-dependencies audit

# Resolve latest exact Python development tools, retain ranged requirements, and sync.
[doc('Update exact dependency-groups.dev pins and uv.lock through uv.')]
[group('build and setup')]
update-python-dependencies:
    uv run --isolated --locked --only-group tooling research-repo-tools deps update-python --all-projects --adopt-supplier tooling

# Upgrade uv and declared managed tools without rerunning shell/bootstrap setup.
[group('build and setup')]
update-tools: update-uv update-cargo-tools

# Upgrade uv through its installation owner and reconcile the project declaration.
[group('build and setup')]
[positional-arguments]
update-uv *args:
    uv run --no-config --no-sync --no-python-downloads research-repo-tools deps update-uv "$@"

# Update release metadata; optional date and predecessor arguments support offline preparation.
[doc('Update package, citation, lockfile, and non-artifact documentation release versions.')]
[group('release')]
[positional-arguments]
update-version tag *args: _ensure-gh
    {{ rrt }} release update "$@"
    {{ managed }} cargo metadata --locked --format-version 1 > /dev/null

# Run explicitly configured validation commands through the managed toolchain.
[group('validation')]
[positional-arguments]
validate configuration *names: _ensure-uv
    {{ managed }} research-repo-tools validation run "$@"

# Refresh reviewer-facing validation diagrams from the reproducible notebook.
[group('notebooks')]
validation-doc-figures: _ensure-uv notebook-cli
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p docs/assets/validation
    DELAUNAY_BINARY="{{ perf_delaunay_binary }}" DELAUNAY_VALIDATION_DOC_FIGURE_DIR="docs/assets/validation" just notebook-execute notebooks/01_validation.ipynb target/docs/notebooks

# Regenerate validation diagrams under target/ and compare them with tracked artifacts.
[group('notebooks')]
validation-doc-figures-check: _ensure-uv notebook-cli
    #!/usr/bin/env bash
    set -euo pipefail
    check_root="target/docs/validation-figure-check"
    generated_dir="target/notebooks/01_validation/validation_figures"
    rm -rf "$check_root" "$generated_dir"
    unset DELAUNAY_VALIDATION_DOC_FIGURE_DIR
    DELAUNAY_BINARY="{{ perf_delaunay_binary }}" just notebook-execute notebooks/01_validation.ipynb "$check_root/notebook"
    uv run --locked --group notebooks python -m notebook_validation_rendering "$generated_dir" docs/assets/validation

# Verify repository-owned source-pattern count invariants.
[group('validation')]
verify-expect-counts:
    #!/usr/bin/env bash
    set -euo pipefail

    check_count() {
        local label="$1"
        local expected="$2"
        local pattern="$3"
        shift 3

        local actual
        actual="$( (rg -o "$pattern" "$@" || [[ $? -eq 1 ]]) | wc -l | tr -d ' ')"

        if [[ "$actual" != "$expected" ]]; then
            echo "❌ $label: expected $expected, found $actual"
            return 1
        fi

        echo "✓ $label: $actual"
    }

    check_count 'src/**/*.rs doc-comment .expect(' 0 '^\s*//[/!].*\.expect\(' src

# Run YAML/CFF lint and formatting checks.
[group('validation')]
yaml-check: yaml-fmt-check yaml-lint
    @echo "✅ YAML/CFF checks complete!"

# Format tracked YAML/CFF files with dprint.
[group('validation')]
yaml-fix:
    {{ managed_run }} --tool dprint -- research-repo-tools files run --include '*.yml' --include '*.yaml' --include CITATION.cff -- dprint fmt --incremental=false

# Check tracked YAML/CFF formatting with dprint.
[group('validation')]
yaml-fmt-check:
    {{ managed_run }} --tool dprint -- research-repo-tools files run --include '*.yml' --include '*.yaml' --include CITATION.cff -- dprint check --incremental=false

# Lint tracked YAML/CFF files with yamllint.
[group('validation')]
yaml-lint: _ensure-yamllint
    {{ rrt }} files run --include '*.yml' --include '*.yaml' --include CITATION.cff -- uv run --locked yamllint --strict -c .yamllint

# Audit GitHub Actions workflows with zizmor.
[group('validation')]
zizmor:
    {{ rrt }} zizmor check
