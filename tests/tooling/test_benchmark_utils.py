#!/usr/bin/env python3
"""
Test suite for benchmark_utils.py module.

Tests benchmark parsing, baseline generation, and performance comparison functionality,
with special focus on benchmark regression policy and summary calculations.

Note: This test file accesses private methods (prefixed with _) which is expected
and necessary for comprehensive unit testing of internal functionality.
"""

import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from contextlib import chdir
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unittest.mock import Mock, patch

import pytest
from research_repo_tools.complete_runs import serialize_policy
from research_repo_tools.criterion import SAMPLE_SCHEMA, ConfidenceInterval, Estimate, Sample, read_estimate, serialize_sample
from research_repo_tools.criterion_inventory import CriterionInventory, serialize_inventory
from research_repo_tools.evidence import Evidence, Provenance, parse_evidence, serialize_evidence
from research_repo_tools.host_metadata import HostMetadata, serialize_host
from research_repo_tools.measurement import MeasurementConfig
from research_repo_tools.process import run_command as run_safe_command
from research_repo_tools.release_discovery import PublishedRelease

import benchmark_utils
import performance_artifacts
from benchmark_models import (
    CircumspherePerformanceData,
    CircumsphereTestCase,
)
from benchmark_utils import (
    _CI_PERFORMANCE_SUITE_MANIFEST_IDS_FILE,
    _CI_PERFORMANCE_SUITE_METRICS_FILE,
    BENCHMARK_BUILD_FLAVOR,
    CiPerformanceMetric,
    CiPerformanceResult,
    CriterionReportSettings,
    PerformanceRequestOptions,
    PerformanceSummaryGenerator,
    ProjectRootNotFoundError,
    ReleaseReportConfig,
    _expand_ci_benchmark_id_pattern,
    _load_ci_performance_metrics,
    _parse_ci_performance_metrics,
    _write_ci_performance_metrics,
    collect_criterion_comparisons,
    collect_performance_rows,
    configure_logging,
    create_argument_parser,
    execute_command,
    find_project_root,
    normalize_release_tag,
    render_criterion_comparison_report,
    resolve_performance_request,
)

if TYPE_CHECKING:
    from unittest.mock import MagicMock


CI_MANIFEST_STDOUT = (
    "api_benchmark group=boundary_facets public_api=DelaunayTriangulation::boundary_facets "
    "dimensions=3 benchmark_ids=boundary_facets/boundary_facets_3d/50 note=test\n"
    "api_benchmark_metric benchmark_id=tds_new_2d/tds_new/10 vertices=10 simplices=17\n"
)
PUBLIC_API_TITLE = "### Public API Performance Contract (`ci_performance_suite`)"
CIRCUMSPHERE_TITLE = "### Circumsphere Predicate Performance"
PERFORMANCE_UPDATES_TITLE = "## Performance Data Updates"
UTF8 = "utf-8"


def completed_process(
    stdout: str = "",
    *,
    returncode: int = 0,
    stderr: str = "",
    args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Return a typed subprocess result for command-wrapper mocks."""
    return subprocess.CompletedProcess(args=args or [], returncode=returncode, stdout=stdout, stderr=stderr)


def complete_ci_performance_results() -> list[CiPerformanceResult]:
    """Return one valid parsed result for every public-API summary group."""
    return [
        CiPerformanceResult(
            group_key=group_key,
            benchmark_id=f"{group_key}/fixture/10",
            dimension="2D",
            input_size="10",
            mean_ns=1_000.0,
            low_ns=900.0,
            high_ns=1_100.0,
            confidence_level=0.95,
        )
        for group_key in benchmark_utils.CI_PERFORMANCE_SUITE_GROUP_ORDER
    ]


def complete_circumsphere_results() -> list[CircumsphereTestCase]:
    """Return one valid result for every case/method in the summary contract."""
    methods_by_case: dict[tuple[str, str], dict[str, CircumspherePerformanceData]] = {}
    for test_name, dimension, method_name in benchmark_utils._circumsphere_expected_results():
        methods = methods_by_case.setdefault((test_name, dimension), {})
        methods[method_name] = CircumspherePerformanceData(method_name, 1_000.0 + len(methods) * 100.0)
    return [
        CircumsphereTestCase(
            test_name,
            dimension,
            methods,
            is_boundary_case=test_name == "Boundary vertex",
        )
        for (test_name, dimension), methods in methods_by_case.items()
    ]


def retained_performance_bundle(*, current: str = "v0.8.0", baseline: str = "v0.7.8") -> performance_artifacts.PerformanceBundle:
    """Return a complete retained performance bundle fixture."""
    host = performance_artifacts.HostIdentity(status="recorded", cpu="Test CPU", operating_system="Test OS", architecture="test")
    toolchain = performance_artifacts.ToolchainState(
        rustc="rustc 1.98.0",
        criterion_version="0.7.0",
        cargo_profile="perf",
        cargo_lock_sha256="a" * 64,
        harness_sha256="b" * 64,
        configuration_sha256="c" * 64,
        measurement_plan_sha256="d" * 64,
    )
    return performance_artifacts.PerformanceBundle(
        context=performance_artifacts.ArtifactContext(
            release=performance_artifacts.ReleasePair(current=current, baseline=baseline),
            statistic="median",
            suite="release-signal",
            scope="release-signal",
            measurement_mode="local-worktrees",
            current_source=performance_artifacts.SourceState(
                version=current,
                commit="a" * 40,
                ref="HEAD",
                revision_timestamp="2026-08-23T12:00:00-07:00",
                git_clean=False,
                source_state_sha256="c" * 64,
            ),
            baseline_source=performance_artifacts.SourceState(
                version=baseline,
                commit="b" * 40,
                ref=baseline,
                revision_timestamp="2026-08-01T12:00:00-07:00",
                git_clean=True,
                source_state_sha256="d" * 64,
            ),
            current_commands=(("just", "bench-latest"),),
            baseline_commands=(("cargo", "bench", "--save-baseline", baseline),),
            current_completed_targets=benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS,
            baseline_completed_targets=benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS,
            current_acquisition_commands=(),
            baseline_acquisition_commands=(),
            current_toolchain=toolchain,
            baseline_toolchain=toolchain,
            current_measurement_host=host,
            baseline_measurement_host=host,
            current_artifact=performance_artifacts.MeasurementArtifact(
                origin="local-run",
                content_sha256="e" * 64,
                sample_name="new",
            ),
            baseline_artifact=performance_artifacts.MeasurementArtifact(
                origin="local-run",
                content_sha256="f" * 64,
                sample_name=baseline,
            ),
            publication_host=host,
        ),
        rows=(
            performance_artifacts.PerformanceRow(
                suite="release-signal",
                scope="release-signal",
                benchmark_id="validation/validate_3d/750",
                group="validation",
                benchmark="validate_3d/750",
                coverage_status="comparable",
                coverage_note="",
                baseline=Estimate(2_000_000.0, ConfidenceInterval(1_800_000.0, 2_200_000.0, 0.95)),
                current=Estimate(1_000_000.0, ConfidenceInterval(900_000.0, 1_100_000.0, 0.95)),
            ),
        ),
    )


def write_estimate(target_dir: Path, path_parts: tuple[str, ...], mean_ns: float, *, confidence_level: float | None = 0.95) -> None:
    """Write a base sample with a mean estimate and an optional confidence level."""
    write_named_estimate(target_dir, path_parts, "base", mean_ns, stat="mean", group_id=path_parts[0], confidence_level=confidence_level)


def write_named_estimate(  # noqa: PLR0913
    target_dir: Path,
    path_parts: tuple[str, ...],
    sample: str,
    point_ns: float,
    stat: str = "median",
    *,
    full_id: str | None = None,
    group_id: str | None = None,
    confidence_level: float | None = 0.95,
) -> None:
    """Write a minimal named Criterion sample estimates.json fixture."""
    estimates_dir = target_dir / "criterion" / Path(*path_parts) / sample
    estimates_dir.mkdir(parents=True)
    estimates = {
        stat: {
            "point_estimate": point_ns,
            "confidence_interval": {
                "confidence_level": confidence_level,
                "lower_bound": point_ns * 0.9,
                "upper_bound": point_ns * 1.1,
            },
        },
    }
    (estimates_dir / "estimates.json").write_text(json.dumps(estimates), encoding="utf-8")
    (estimates_dir / "sample.json").write_text('{"iters": [1, 2], "times": [1000, 2000]}', encoding="utf-8")
    benchmark_id = full_id or "/".join(path_parts)
    (estimates_dir / "benchmark.json").write_text(
        json.dumps({"full_id": benchmark_id, "group_id": group_id or benchmark_id.split("/", maxsplit=1)[0]}),
        encoding="utf-8",
    )


def write_complete_release_signal_coverage(project_root: Path) -> None:
    """Write one valid Criterion estimate for every planned report group."""
    for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN:
        for prefix in measurement.required_group_prefixes:
            group = f"{prefix}fixture" if prefix.endswith("_") else prefix
            write_estimate(project_root / "target", (group, "fixture"), 1_000.0)


def write_complete_summary_measurement(project_root: Path, *, cargo_profile: str | None = "perf", sample_name: str = "new", swap_storage: bool = False) -> Path:
    """Retain complete raw summary fixtures through the real evidence serializers."""
    ci_cases = (
        ("tds_new_2d/tds_new/10", 10),
        ("boundary_facets/fixture", 25),
        ("convex_hull/fixture", 20),
        ("convex_hull_queries/fixture", 20),
        ("validation/fixture", 15),
        ("incremental_insert/fixture", 15),
        ("explicit_import/fixture", 10),
        ("proof_boundaries/fixture", 10),
        ("bistellar_flips_3d/fixture", 10),
    )
    # Keep directory spelling distinct from semantic Criterion IDs, as in the
    # circumsphere benchmark. Counts are fixture inputs, not observed policy.
    cases = [("ci_performance_suite", name, name, count) for name, count in ci_cases]
    cases.extend(("circumsphere_containment", name, name, 100) for name in ("random/insphere", "circumcenter/fixture"))
    cases.extend(
        ("circumsphere_containment", f"{dimension}d_{method}", f"{dimension}d/{method}", 100)
        for dimension in range(2, 6)
        for method in ("insphere", "insphere_distance", "insphere_lifted")
    )
    cases.extend(
        ("circumsphere_containment", f"edge_cases_{dimension}d_{position}_{method}", f"edge_cases_{dimension}d/{position}_{method}", 100)
        for dimension in range(2, 6)
        for position in ("boundary_point", "far_point")
        for method in ("insphere", "distance", "lifted")
    )
    cases.extend(
        (("locate", "locate/no_hint/3d/case", "locate/no_hint/3d/case", 10),),
    )
    if swap_storage:
        exchanged = {"2d_insphere": "2d_insphere_lifted", "2d_insphere_lifted": "2d_insphere"}
        cases = [(target, exchanged.get(directory, directory), full_id, count) for target, directory, full_id, count in cases]
    criterion = project_root / "target" / "criterion"
    for _target, directory, full_id, count in cases:
        timing = 2_000.0 if swap_storage and full_id == "2d/insphere_lifted" else 1_000.0
        write_named_estimate(project_root / "target", tuple(directory.split("/")), sample_name, timing, full_id=full_id)
        sample_dir = criterion / directory / sample_name
        (sample_dir / "sample.json").write_text(json.dumps({"iters": [1] * count, "times": [timing] * count}), encoding=UTF8)
        estimates = json.loads((sample_dir / "estimates.json").read_bytes())
        estimates["mean"] = estimates["median"]
        (sample_dir / "estimates.json").write_text(json.dumps(estimates), encoding=UTF8)
    inventory = CriterionInventory(
        tuple(
            (target, tuple(full_id for owner, _directory, full_id, _count in cases if owner == target))
            for target in benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS
        ),
    )
    policy = benchmark_utils._sampling_policy(inventory.expected)
    inventory_payload = serialize_inventory(inventory)
    policy_payload = serialize_policy(policy)
    (criterion / benchmark_utils.MEASUREMENT_INVENTORY_FILE).write_bytes(inventory_payload)
    (criterion / benchmark_utils.MEASUREMENT_POLICY_FILE).write_bytes(policy_payload)
    benchmark_utils._write_ci_performance_metrics(project_root, CI_MANIFEST_STDOUT, criterion_dir=criterion)
    sample = Sample(tuple((full_id, read_estimate(criterion / directory / sample_name / "estimates.json")) for _target, directory, full_id, _count in cases))
    provenance = Provenance(
        "a" * 40,
        "b" * 64,
        "c" * 64,
        (
            *((("delaunay.cargo-profile", cargo_profile),) if cargo_profile is not None else ()),
            ("delaunay.construction-metrics", benchmark_utils._construction_metrics_json(criterion, inventory)),
            ("delaunay.inventory", json.dumps(json.loads(inventory_payload))),
            ("delaunay.sampling-policy", policy_payload.decode()),
            ("delaunay.scientific-preflight", "passed"),
            ("delaunay.completed-at", "2026-10-25T10:00:00+00:00"),
            ("release", "v0.8.3"),
            ("host", json.dumps(json.loads(serialize_host(HostMetadata("Measured OS", "test", "Measured CPU", 4, 8, 4096, (("rustc", "rustc 1.99.1"),)))))),
            ("delaunay.sample", sample_name),
            ("delaunay.raw-sample-sha256", benchmark_utils._criterion_sample_digest(criterion, sample_name)),
        ),
    )
    payload, manifest = serialize_evidence(Evidence(serialize_sample(sample), SAMPLE_SCHEMA, (("measurement", provenance),)))
    (criterion / "delaunay-sample.json").write_bytes(payload)
    (criterion / "delaunay-evidence.json").write_bytes(manifest)
    return criterion


def measure_summary_fixture(root: Path, *, cargo_profile: str, bench_timeout: int) -> dict[str, str]:
    """Only publish evidence once the summary invokes the selected plan."""
    assert bench_timeout > 0
    write_complete_summary_measurement(root, cargo_profile=cargo_profile)
    return {measurement.target: "" for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN}


def write_versioned_release_asset_metadata(
    root: Path, *, tag: str, commit: str, point_ns: float = 1_000_000.0, hashes: tuple[str, str, str, str] = ("c", "d", "e", "f")
) -> dict[str, object]:
    """Write and return complete release-asset metadata for loader tests."""
    write_named_estimate(root, ("validation", "validate_3d", "750"), "new", point_ns)
    metadata: dict[str, object] = {
        "schema_version": benchmark_utils.RELEASE_ASSET_METADATA_SCHEMA_VERSION,
        "source": {
            "version": tag,
            "commit": commit,
            "ref": tag,
            "revision_timestamp": "2026-08-01T00:00:00Z",
            "git_clean": True,
            "source_state_sha256": hashlib.sha256(f"commit {commit}\n".encode()).hexdigest(),
            "limitation": "",
        },
        "measurement_commands": [list(command) for command in benchmark_utils.RELEASE_ASSET_MEASUREMENT_COMMANDS],
        "completed_targets": list(benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS),
        "toolchain": {
            "rustc": "rustc 1.98.0",
            "criterion_version": "0.7.0",
            "cargo_profile": "perf",
            "cargo_lock_sha256": hashes[0] * 64,
            "harness_sha256": hashes[1] * 64,
            "configuration_sha256": hashes[2] * 64,
            "measurement_plan_sha256": hashes[3] * 64,
            "limitation": "",
        },
        "measurement_host": {
            "status": "recorded",
            "cpu": "GitHub test CPU",
            "operating_system": "Linux",
            "architecture": "x86_64",
            "reason": "",
        },
        "criterion": {
            "content_sha256": benchmark_utils._directory_digest(root / "criterion"),
            "sample_name": "new",
        },
    }
    (root / "metadata.json").write_text(json.dumps(metadata), encoding=UTF8)
    return metadata


@pytest.mark.parametrize("suite", ["ci", "release-signal"])
def test_manual_validation_groups_require_all_benches(tmp_path: Path, suite: str) -> None:
    for name in ("validation/validate_3d/100", "validation/3D/100v/validate_topology", "validation_components_2d_seed_1/validate"):
        for sample in ("new", "last"):
            write_named_estimate(tmp_path, tuple(name.split("/")), sample, 1_000.0)
    criterion = tmp_path / "criterion"
    for collect in (collect_criterion_comparisons, collect_performance_rows):
        assert len(collect(criterion, "last", suite=suite)) == 1
        assert len(collect(criterion, "last", suite=suite, scope="all-benches")) == 3
        with pytest.raises(ValueError, match="current Criterion sample"):
            collect(criterion, "NeW")
    note = " ".join(benchmark_utils.ReleasePair("v0.8.2", "v0.8.1").benchmark_contract_blockers)
    rows = collect_performance_rows(criterion, "last", comparison_note=note)
    assert rows[0].current is not None
    assert rows[0].baseline is not None
    assert rows[0].coverage_status == "not-comparable"


def test_cargo_package_tag_and_summary_use_inherited_version_in_mixed_checkout(tmp_path: Path) -> None:
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion.workspace = true\n[workspace.package]\nversion = "0.8.6"\n', encoding=UTF8)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "support"\nversion = "2.0.0"\n', encoding=UTF8)
    assert benchmark_utils._current_package_tag(tmp_path) == "v0.8.6"
    assert PerformanceSummaryGenerator(tmp_path).current_version == "0.8.6"


def test_cargo_package_tag_requires_package_identity(tmp_path: Path) -> None:
    (tmp_path / "Cargo.toml").write_text('[package]\nversion = "0.8.6"\n', encoding=UTF8)
    with pytest.raises(ValueError, match="name"):
        benchmark_utils._current_package_tag(tmp_path)


def test_report_identifies_imported_directory_without_assuming_profile(tmp_path: Path) -> None:
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.5"\n', encoding=UTF8)
    for sample in ("new", "last"):
        write_named_estimate(tmp_path / "other", ("validation", "fixture"), sample, 1_000.0)
    output = tmp_path / "comparison.md"
    request = benchmark_utils.CriterionReportRequest("last", output, criterion_dir=Path("other/criterion"))
    assert benchmark_utils.write_criterion_comparison_report(tmp_path, request)
    content = output.read_text(encoding=UTF8)
    assert "Raw Criterion data**: `other/criterion/`" in content
    assert "Cargo profile**: unverified" in content


@pytest.mark.parametrize("retained", [True, False])
def test_comparisons_use_estimates_captured_with_the_benchmark_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, retained: bool) -> None:
    """A replacement after inventory cannot supply a different case's timing."""
    for sample, timing in (("new", 1_000.0), ("last", 2_000.0)):
        write_named_estimate(tmp_path, ("validation", "fixture"), sample, timing)
    criterion = tmp_path / "criterion"
    in_scope = benchmark_utils._benchmark_in_compare_scope

    def replace_current(benchmark_id: str, suite: str, scope: str) -> bool:
        (criterion / "validation/fixture/new/estimates.json").write_bytes((criterion / "validation/fixture/last/estimates.json").read_bytes())
        return in_scope(benchmark_id, suite, scope)

    monkeypatch.setattr(benchmark_utils, "_benchmark_in_compare_scope", replace_current)
    if retained:
        row = collect_performance_rows(criterion, "last")[0]
        assert row.current is not None
        assert row.current.point == 1_000.0
    else:
        comparison = collect_criterion_comparisons(criterion, "last")[0]
        assert comparison.speedup == 2.0


def test_collect_criterion_comparisons_filters_release_signal_scope(tmp_path: Path) -> None:
    """Saved Criterion baseline comparison should include curated release-signal groups."""
    write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), "new", 1_000_000.0)
    write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), "last", 2_000_000.0)
    write_named_estimate(tmp_path, ("profiling_manual", "large_scale"), "new", 10_000_000.0)
    write_named_estimate(tmp_path, ("profiling_manual", "large_scale"), "last", 20_000_000.0)

    comparisons = collect_criterion_comparisons(tmp_path / "criterion", "last")

    assert [comparison.benchmark for comparison in comparisons] == ["validation/validate_3d/750"]
    comparison = comparisons[0]
    assert (-comparison.percent_reduction) == pytest.approx(-50.0)
    assert comparison.speedup == pytest.approx(2.0)


def test_collect_performance_rows_preserves_all_coverage_and_single_directory_ids(tmp_path: Path) -> None:
    """Retained rows should use Criterion metadata and keep both one-sided classes."""
    write_named_estimate(tmp_path, ("validation", "matched", "750"), "new", 1_000_000.0)
    write_named_estimate(tmp_path, ("validation", "matched", "750"), "last", 2_000_000.0)
    write_named_estimate(tmp_path, ("validation_current_only",), "new", 3_000_000.0, full_id="validation/current_only")
    write_named_estimate(tmp_path, ("validation_baseline_only",), "last", 4_000_000.0, full_id="validation/baseline_only")
    write_named_estimate(tmp_path, ("profiling_manual", "excluded"), "new", 5_000_000.0)

    rows = collect_performance_rows(tmp_path / "criterion", "last")

    assert [row.benchmark_id for row in rows] == ["validation/baseline_only", "validation/current_only", "validation/matched/750"]
    assert [row.coverage_status for row in rows] == ["baseline-only", "current-only", "comparable"]
    assert rows[0].baseline is not None
    assert rows[0].current is None
    assert rows[1].baseline is None
    assert rows[1].current is not None
    assert rows[2].baseline is not None
    assert rows[2].current is not None
    assert rows[2].baseline.confidence_level == pytest.approx(0.95)


def test_collect_performance_rows_marks_name_matches_unverified_when_provenance_differs(tmp_path: Path) -> None:
    write_named_estimate(tmp_path, ("validation", "matched", "750"), "new", 1_000_000.0)
    write_named_estimate(tmp_path, ("validation", "matched", "750"), "last", 2_000_000.0)

    rows = collect_performance_rows(tmp_path / "criterion", "last", comparison_note="measurement hosts differ")

    assert rows[0].coverage_status == "not-comparable"
    assert rows[0].coverage_note == "measurement hosts differ"


def test_collect_performance_rows_marks_confidence_level_mismatch_unverified(tmp_path: Path) -> None:
    write_named_estimate(tmp_path, ("validation", "matched", "750"), "new", 1_000_000.0, confidence_level=0.99)
    write_named_estimate(tmp_path, ("validation", "matched", "750"), "last", 2_000_000.0, confidence_level=0.95)

    rows = collect_performance_rows(tmp_path / "criterion", "last")

    assert rows[0].coverage_status == "not-comparable"
    assert "confidence levels differ" in rows[0].coverage_note


def test_release_signal_excludes_manual_topology_benchmark() -> None:
    """Release comparisons should not run the explicitly selected topology suite."""
    assert "topology_guarantee_construction" not in benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS
    assert not benchmark_utils._benchmark_in_compare_scope("topology_guarantee_construction/3d/100", "release-signal", "release-signal")
    assert benchmark_utils.BENCH_TARGET_SUITES["topology"] == ("topology_guarantee_construction",)
    assert benchmark_utils.BENCH_COMPARE_GROUP_PREFIXES_BY_SUITE["topology"] == ("topology_guarantee_construction",)


def test_release_signal_owns_public_api_workloads_without_internal_diagnostics() -> None:
    """CI and release sampling must share one public API measurement plan."""
    assert benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS == ("ci_performance_suite", "circumsphere_containment", "locate")
    assert tuple(measurement.target for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN) == benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS
    for benchmark_id in ("predicates/hot/insphere/3d", "realization_validation/case"):
        assert not benchmark_utils._benchmark_in_compare_scope(benchmark_id, "release-signal", "release-signal")


def test_release_measurement_plan_matches_workflow_and_just_recipe() -> None:
    """Local recipes retain the immutable scientific plan; release attachment never measures."""
    project_root = Path(__file__).resolve().parents[2]
    workflow = (project_root / ".github" / "workflows" / "release-benchmarks.yml").read_text(encoding=UTF8)
    justfile = (project_root / "justfile").read_text(encoding=UTF8)
    just_recipe_match = re.search(r"^bench-latest\b.*?(?=^# )", justfile, flags=re.MULTILINE | re.DOTALL)
    assert just_recipe_match is not None
    just_recipe = just_recipe_match.group()

    assert "release workflow receive-benchmark" in workflow
    assert "release workflow check-benchmark" in workflow
    assert "just bench-latest" not in workflow
    assert "cargo bench" not in workflow
    assert "benchmark-utils run-release-signal" in just_recipe
    assert "cargo bench --profile perf --bench" not in just_recipe
    assert tuple(measurement.command for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN) == benchmark_utils.RELEASE_ASSET_MEASUREMENT_COMMANDS
    assert len({measurement.target for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN}) == len(
        benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN,
    )
    assert len({measurement.report_section for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN}) == len(
        benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN,
    )
    assert all(measurement.report_section for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN)
    assert all(measurement.required_group_prefixes for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN)
    assert all(measurement.sampling_mode == "full" for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN)
    assert all(not measurement.criterion_arguments for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN)
    assert "--run-benchmarks" not in workflow
    summary_recipe = re.search(r"^bench-perf-summary\b.*?(?=^# )", justfile, flags=re.MULTILINE | re.DOTALL)
    assert summary_recipe is not None
    assert "generate-summary --strict" in summary_recipe.group()
    assert "--run-benchmarks" not in summary_recipe.group()

    expected_group_contracts = {
        "ci_performance_suite": (
            "tds_new_",
            "boundary_facets",
            "convex_hull",
            "convex_hull_queries",
            "validation",
            "incremental_insert",
            "explicit_import",
            "proof_boundaries",
            "bistellar_flips_",
        ),
        "circumsphere_containment": ("random", "2d", "3d", "4d", "5d", "edge_cases_", "circumcenter"),
        "locate": ("locate",),
    }
    assert {measurement.target: measurement.required_group_prefixes for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN} == (
        expected_group_contracts
    )


@patch("benchmark_utils.run_cargo_command")
@patch("benchmark_utils.run_cargo_live")
def test_release_preflight_runs_every_target_without_writing_evidence(mock_live: MagicMock, mock_cargo: MagicMock, tmp_path: Path) -> None:
    mock_live.side_effect = mock_cargo
    mock_cargo.return_value = completed_process(stdout=CI_MANIFEST_STDOUT)
    assert benchmark_utils.run_release_signal_measurement_plan(tmp_path, preflight_only=True) == {}
    assert [call.args[0] for call in mock_cargo.call_args_list] == [
        [*measurement.command[1:], "--", "--test"] for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN
    ]
    assert list(tmp_path.iterdir()) == []


@patch("benchmark_utils.run_cargo_live")
def test_preflight_cannot_be_saved_as_baseline(mock_cargo: MagicMock, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="preflight cannot save"):
        benchmark_utils.run_release_signal_measurement_plan(tmp_path, preflight_only=True, save_baseline="last")
    mock_cargo.assert_not_called()


@pytest.mark.parametrize("logging_enabled", [False, True])
def test_benchmark_abort_prints_underlying_error_without_subscriber(tmp_path: Path, logging_enabled: bool) -> None:
    """Run the actual shared fatal adapter, including with tracing filtered off."""
    adapter = Path(__file__).resolve().parents[2] / "benches" / "common" / "bench_utils.rs"
    source = tmp_path / "abort.rs"
    source.write_text(
        f'#[path = "{adapter.as_posix()}"] mod bench_utils;\n'
        "use bench_utils::OrAbort;\n"
        "fn main() {\n"
        '    let result: Result<(), std::io::Error> = Err(std::io::Error::other("fixture contract failed"));\n'
        "    result.or_abort();\n"
        "}\n",
        encoding="utf-8",
    )
    binary = tmp_path / ("abort.exe" if os.name == "nt" else "abort")
    args = [str(source), "--edition", "2024", "-o", str(binary)]
    if logging_enabled:
        args.extend(["--cfg", 'feature="bench-logging"'])
    run_safe_command("rustc", args, timeout=60)
    result = run_safe_command(str(binary), [], env={**os.environ, "RUST_LOG": "off"}, check=False, timeout=10)
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == "benchmark failed: fixture contract failed\n"


@pytest.mark.parametrize(("suite", "scope"), [("typo", "all-benches"), ("ci", "typo")])
def test_invalid_scope_rejected_before_comparison(tmp_path: Path, suite: str, scope: str) -> None:
    for collect in (collect_criterion_comparisons, collect_performance_rows):
        with pytest.raises(ValueError, match="unsupported benchmark"):
            collect(tmp_path, "last", suite=suite, scope=scope)


@pytest.mark.parametrize("sample", ["new", "last"])
def test_partial_estimates_cannot_disappear_from_a_report(tmp_path: Path, sample: str) -> None:
    for name in ("new", "last"):
        write_named_estimate(tmp_path, ("validation", "good"), name, 1_000.0)
    write_named_estimate(tmp_path, ("validation", "partial"), sample, 1_000.0)
    criterion = tmp_path / "criterion"
    (criterion / "validation" / "partial" / sample / "estimates.json").unlink()
    output = tmp_path / "existing.md"
    output.write_bytes(b"original")
    request = benchmark_utils.CriterionReportRequest("last", output, criterion_dir=criterion)
    with pytest.raises(FileNotFoundError, match=r"estimates\.json"):
        benchmark_utils.write_criterion_comparison_report(tmp_path, request)
    assert output.read_bytes() == b"original"


def test_archive_digests_use_case_sensitive_relative_components(tmp_path: Path) -> None:
    """Windows and POSIX must authenticate the same archive in the same order."""
    for name in ("beta", "Zeta"):
        folder = tmp_path / name / "new"
        folder.mkdir(parents=True)
        (folder / "sample.json").write_bytes(name.encode())

    expected = hashlib.sha256(b"Zeta/new/sample.json\0Zeta\0beta/new/sample.json\0beta\0").hexdigest()
    assert benchmark_utils._directory_digest(tmp_path) == expected
    assert benchmark_utils._criterion_sample_digest(tmp_path, "new") == expected


def test_release_measurement_plan_digest_binds_per_target_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    targets = benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS
    full_sampling_digest = benchmark_utils._sampling_plan_digest(targets)
    first, *remaining = benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN
    monkeypatch.setattr(
        benchmark_utils,
        "RELEASE_SIGNAL_MEASUREMENT_PLAN",
        (
            replace(
                first,
                sampling_mode="reduced",
                criterion_arguments=("--sample-size", "10"),
            ),
            *remaining,
        ),
    )

    assert benchmark_utils._sampling_plan_digest(targets) != full_sampling_digest


@pytest.mark.parametrize("relative", [False, True], ids=["absolute-output", "project-relative-output"])
def test_measurement_child_routes_cargo_and_scientific_diagnostics_to_private_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: bool) -> None:
    """The shared runner's child must not overwrite the last successful generation."""
    criterion = tmp_path / "target/private-output"
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    argument = criterion.relative_to(tmp_path) if relative else criterion
    run = Mock(return_value=completed_process(CI_MANIFEST_STDOUT))
    monkeypatch.setattr(benchmark_utils, "run_cargo_command", run)
    args = create_argument_parser().parse_args(
        ["sample-suite", "--criterion-dir", str(argument), "--targets", "ci_performance_suite", "--save-baseline", "last"]
    )
    execute_command(args, tmp_path)
    assert run.call_args.kwargs["env"]["CRITERION_HOME"] == str(criterion)
    assert run.call_args.args[0] == ["bench", "--profile", "perf", "--bench", "ci_performance_suite", "--", "--save-baseline=last"]
    assert json.loads((criterion / benchmark_utils.MEASUREMENT_OUTPUT_FILE).read_bytes()) == {"ci_performance_suite": CI_MANIFEST_STDOUT}
    assert benchmark_utils._load_ci_performance_metrics(criterion)
    assert benchmark_utils._load_ci_performance_manifest_ids(criterion) == {"boundary_facets/boundary_facets_3d/50"}
    assert json.loads(benchmark_utils._ci_performance_run_metadata_path(criterion).read_bytes())["sampling_mode"] == "full"
    assert not (tmp_path / "target/criterion").exists()
    assert not (caller / "target").exists()


@pytest.mark.parametrize(
    ("extra", "reason"),
    [(["ci_performance_suite"], "duplicate sampling"), (["--save-baseline", "../other"], "normalized repository-relative path")],
)
def test_child_rejects_invalid_sampling_before_cargo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], extra: list[str], reason: str
) -> None:
    (tmp_path / "Cargo.toml").touch()
    monkeypatch.chdir(tmp_path)
    existing = tmp_path / "existing"
    existing.write_bytes(b"preserved")
    run = Mock()
    monkeypatch.setattr(benchmark_utils, "run_cargo_command", run)
    monkeypatch.setattr(sys, "argv", ["benchmark-utils", "sample-suite", "--criterion-dir", str(tmp_path), "--targets", "ci_performance_suite", *extra])
    with pytest.raises(SystemExit) as failure:
        benchmark_utils.main()
    assert failure.value.code == 1
    assert reason in capsys.readouterr().err
    run.assert_not_called()
    assert existing.read_bytes() == b"preserved"


def test_child_rejects_conflicting_native_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    criterion = tmp_path / "criterion"
    args = create_argument_parser().parse_args(["sample-suite", "--criterion-dir", str(criterion), "--targets", "ci_performance_suite"])
    run = Mock(return_value=completed_process(CI_MANIFEST_STDOUT + CI_MANIFEST_STDOUT.replace("simplices=17", "simplices=18")))
    monkeypatch.setattr(benchmark_utils, "run_cargo_command", run)
    with pytest.raises(ValueError, match="Conflicting construction metrics"):
        execute_command(args, tmp_path)
    assert not (criterion / benchmark_utils.MEASUREMENT_OUTPUT_FILE).exists()
    run.return_value = completed_process(CI_MANIFEST_STDOUT * 2)
    execute_command(args, tmp_path)
    assert benchmark_utils._load_ci_performance_metrics(criterion)["tds_new_2d/tds_new/10"].simplices == 17


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param((1, CI_MANIFEST_STDOUT, "exited with status 1"), id="cargo-failure"),
        pytest.param((0, CI_MANIFEST_STDOUT.splitlines(keepends=True)[1], "no api_benchmark manifest"), id="missing-manifest"),
        pytest.param((0, CI_MANIFEST_STDOUT.splitlines(keepends=True)[0], "no construction metrics"), id="missing-metrics"),
    ],
)
def test_measurement_child_rejects_failed_or_incomplete_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: tuple[int, str, str],
) -> None:
    """An invalid first target must preserve diagnostics and stop the measurement."""
    returncode, stdout, message = failure
    criterion = tmp_path / "target/private-output"
    run = Mock(return_value=completed_process(stdout, returncode=returncode, stderr="child diagnostic\n"))
    monkeypatch.setattr(benchmark_utils, "run_cargo_command", run)
    args = create_argument_parser().parse_args(["sample-suite", "--criterion-dir", str(criterion), "--targets", "ci_performance_suite", "cold_path_predicates"])

    with pytest.raises(RuntimeError, match=message):
        execute_command(args, tmp_path)

    run.assert_called_once()
    assert run.call_args.args[0][-1] == "ci_performance_suite"
    captured = capsys.readouterr()
    assert stdout in captured.out
    assert "child diagnostic\n" in captured.err
    assert not (criterion / benchmark_utils.MEASUREMENT_OUTPUT_FILE).exists()


@pytest.mark.parametrize("as_bytes", [False, True], ids=["text", "bytes"])
def test_measurement_child_preserves_timeout_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    as_bytes: bool,
) -> None:
    """Captured output from timed-out Cargo runs remains visible to the parent."""
    criterion = tmp_path / "target/private-output"
    stdout = "completed fixture diagnostic\n"
    stderr = "incomplete fixture diagnostic\n"
    error = subprocess.TimeoutExpired(
        ["cargo", "bench"],
        30,
        output=stdout.encode(UTF8) if as_bytes else stdout,
        stderr=stderr.encode(UTF8) if as_bytes else stderr,
    )
    run = Mock(side_effect=error)
    monkeypatch.setattr(benchmark_utils, "run_cargo_command", run)
    args = create_argument_parser().parse_args(["sample-suite", "--criterion-dir", str(criterion), "--targets", "ci_performance_suite", "cold_path_predicates"])

    with pytest.raises(subprocess.TimeoutExpired) as raised:
        execute_command(args, tmp_path)

    assert raised.value is error
    run.assert_called_once()
    assert run.call_args.args[0][-1] == "ci_performance_suite"
    captured = capsys.readouterr()
    assert stdout in captured.err
    assert stderr in captured.err
    assert not (criterion / benchmark_utils.MEASUREMENT_OUTPUT_FILE).exists()


def test_realization_validation_stable_ids_survive_saved_baseline_comparison(tmp_path: Path) -> None:
    """Level 4 comparisons should match on dimension and fixed input size."""
    benchmark_ids = (
        ("realization_validation", "2d", "500v"),
        ("realization_validation", "3d", "20v"),
        ("realization_validation", "4d", "10v"),
        ("realization_validation", "5d", "8v"),
    )
    for benchmark_id in benchmark_ids:
        write_named_estimate(tmp_path, benchmark_id, "new", 1_000_000.0)
        write_named_estimate(tmp_path, benchmark_id, "last", 2_000_000.0)

    comparisons = collect_criterion_comparisons(tmp_path / "criterion", "last", scope="all-benches")

    assert {comparison.benchmark for comparison in comparisons} == {"/".join(benchmark_id) for benchmark_id in benchmark_ids}


def test_compare_resolves_output_once_from_relative_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = Path("relative project")
    root.mkdir()
    (root / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.5"\n', encoding=UTF8)
    monkeypatch.setattr(benchmark_utils, "_get_git_info", lambda _root: ("abc1234", "main"))
    monkeypatch.setattr(benchmark_utils, "_benchmark_report_environment_lines", lambda *_args: [])
    for name, timing in (("last", 2_000.0), ("new", 1_000.0)):
        write_named_estimate(root, ("validation", "validate_3d", "750"), name, timing)
    args = create_argument_parser().parse_args(["bench-compare", "last", "--criterion-dir", "criterion", "--output", "report.md"])
    with pytest.raises(SystemExit) as result:
        execute_command(args, root)
    assert result.value.code == 0
    assert "validate_3d" in (root / "report.md").read_text(encoding=UTF8)


@pytest.mark.parametrize("point_estimate", [float("nan"), float("inf"), 0.0, -1.0])
def test_bench_compare_cli_rejects_invalid_point_estimates(tmp_path: Path, capsys: pytest.CaptureFixture[str], point_estimate: float) -> None:
    """Non-physical timings fail at the CLI without replacing the previous report."""
    write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), "new", point_estimate)
    write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), "last", 2_000_000.0)
    output = tmp_path / "report.md"
    output.write_text("previous report\n", encoding=UTF8)
    args = create_argument_parser().parse_args(["bench-compare", "last", "--criterion-dir", str(tmp_path / "criterion"), "--output", str(output)])

    with pytest.raises(SystemExit) as failure:
        execute_command(args, tmp_path)

    assert failure.value.code == 1
    assert output.read_text(encoding=UTF8) == "previous report\n"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "bench-compare:" in captured.err
    assert re.search(r"finite|positive|JSON", captured.err)
    assert "Traceback" not in captured.err


def test_sample_suite_failure_has_one_diagnostic_and_no_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "Cargo.toml").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["benchmark-utils", "sample-suite", "--criterion-dir", str(tmp_path / "target/private"), "--targets", "ci_performance_suite"]
    )
    monkeypatch.setattr(benchmark_utils, "run_cargo_command", Mock(return_value=completed_process("", returncode=1, stderr="child diagnostic\n")))
    with pytest.raises(SystemExit) as error:
        benchmark_utils.main()
    assert error.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.count("child diagnostic") == 1
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("dimension", ["", "/", "/6d/fixture"])
def test_topology_sampling_rejects_missing_or_unsupported_dimensions(dimension: str) -> None:
    full_id = f"topology_guarantee_construction{dimension}"
    with pytest.raises(ValueError, match="2d, 3d, 4d, 5d") as error:
        benchmark_utils._sampling_policy((full_id,))
    assert repr(full_id) in str(error.value)


def test_topology_sampling_preserves_four_dimensional_count() -> None:
    full_id = "topology_guarantee_construction/4d/fixture"
    assert benchmark_utils._sampling_policy((full_id,)).count_for(full_id) == 12


@pytest.mark.parametrize("relative", [False, True])
def test_saved_sample_cannot_be_shadowed_by_a_link(tmp_path: Path, *, relative: bool) -> None:
    write_named_estimate(tmp_path, ("validation",), "last", 10.0)
    criterion = tmp_path / "criterion"
    saved = criterion / "validation/last"
    original = (saved / "estimates.json").read_bytes()
    link = saved.parent / "new"
    try:
        link.symlink_to(saved.name if relative else saved, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"Directory symlinks unavailable: {error}")
    assert link.is_symlink()
    assert link.samefile(saved)
    target = link.readlink()
    with pytest.raises(ValueError, match="must not be a link"):
        benchmark_utils._saved_baseline_inventory(criterion, None)
    assert link.is_symlink()
    assert link.samefile(saved)
    assert link.readlink() == target
    assert (saved / "estimates.json").read_bytes() == original


def test_explicit_project_root_requires_a_manifest_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "Cargo.toml").mkdir()
    monkeypatch.setattr(sys, "argv", ["benchmark-utils", "bench-compare", "last", "--project-root", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        benchmark_utils.main()
    assert error.value.code == 2
    assert "--project-root must contain Cargo.toml" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["base", "BASE", "change", "report", "../unsafe"])
def test_local_comparisons_reject_invalid_saved_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match=r"saved sample|path|name|component"):
        benchmark_utils.collect_criterion_comparisons(tmp_path, name)
    with pytest.raises(ValueError, match=r"saved sample|path|name|component"):
        collect_performance_rows(tmp_path, name)


def test_bench_compare_rejects_fresh_sample_as_its_own_baseline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.5"\n', encoding=UTF8)
    write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), "new", 1_000_000.0)
    output = tmp_path / "report.md"
    existing_report = b"previous report\n"
    output.write_bytes(existing_report)
    args = create_argument_parser().parse_args(["bench-compare", "new", "--criterion-dir", str(tmp_path / "criterion"), "--output", str(output)])

    with pytest.raises(SystemExit) as failure:
        execute_command(args, tmp_path)

    assert failure.value.code == 1
    assert output.read_bytes() == existing_report
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "'new' is the current Criterion sample" in captured.err


@pytest.mark.parametrize("stage", ["sample", "publication"])
def test_bench_compare_cli_reports_file_failure_without_replacing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stage: str
) -> None:
    """Incomplete inputs and an unwritable output produce contextual stderr."""
    for sample in ("new", "last"):
        write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), sample, 1_000_000.0)
    output = tmp_path / "report.md"
    output.write_text("previous report\n", encoding=UTF8)
    publisher = Mock(side_effect=PermissionError(13, "publication denied", str(output)))
    renderer = Mock(return_value="new report\n")
    monkeypatch.setattr(benchmark_utils, "_write_text_atomic", publisher)
    monkeypatch.setattr(benchmark_utils, "render_criterion_comparison_report", renderer)
    missing = tmp_path / "criterion" / "validation" / "validate_3d" / "750" / "new" / "sample.json"
    if stage == "sample":
        missing.unlink()
    args = create_argument_parser().parse_args(["bench-compare", "last", "--criterion-dir", str(tmp_path / "criterion"), "--output", str(output)])

    with pytest.raises(SystemExit) as failure:
        execute_command(args, tmp_path)

    assert failure.value.code == 1
    assert output.read_text(encoding=UTF8) == "previous report\n"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "bench-compare:" in captured.err
    assert repr(str(missing if stage == "sample" else output)) in captured.err
    assert "Traceback" not in captured.err
    if stage == "sample":
        renderer.assert_not_called()
        publisher.assert_not_called()
    else:
        renderer.assert_called_once()
        publisher.assert_called_once_with(output, "new report\n")
        assert "publication denied" in captured.err


def test_render_criterion_comparison_report_includes_release_workflow_footer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Markdown report should advertise the la-stack-compatible command surface."""
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.0"\n', encoding=UTF8)
    monkeypatch.setattr(benchmark_utils, "_get_git_info", lambda _root: ("abc1234", "main"))
    monkeypatch.setattr(
        benchmark_utils,
        "_benchmark_report_environment_lines",
        lambda _root, _criterion: [
            "## Environment",
            "",
            "- **Cargo profile**: `perf`",
            "- **Raw Criterion data**: `target/criterion/`",
            "- **OS**: test-os",
            "- **CPU**: test-cpu (8 cores, 8 threads)",
            "- **Memory**: test-memory",
            "- **Rust**: rustc test",
            "- **Target**: test-target",
        ],
    )
    write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), "new", 1_000_000.0)
    write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), "last", 2_000_000.0)
    comparisons = collect_criterion_comparisons(tmp_path / "criterion", "last")
    assert [comparison.benchmark for comparison in comparisons] == ["validation/validate_3d/750"]

    report = render_criterion_comparison_report(
        tmp_path,
        comparisons,
        CriterionReportSettings(
            baseline_name="last",
            stat="median",
            suite="release-signal",
            scope="release-signal",
        ),
    )

    assert "**delaunay** v0.8.0" in report
    assert "- **Raw Criterion data**: `target/criterion/`" in report
    assert "- **Rust**: rustc test" in report
    assert "| validate_3d/750 | 2.00 ms | 1.00 ms | **-50.0%** | 2.00x |" in report
    assert "just performance-local" in report
    assert "just performance-doc" in report
    assert "just performance-github-assets" in report
    assert "just performance-prepare" in report
    assert "Existing legacy archives remain loadable as provenance-limited absolute timing" in report
    assert "New release archives must contain the supported versioned measurement" in report
    assert "Each release archive must contain" not in report
    assert "GitHub-asset ratios are always suppressed" in report
    assert "legacy archives without it are rejected" not in report
    assert "Ratios are emitted only when" not in report


def test_bench_compare_cli_reports_no_baseline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Missing saved Criterion baselines should fail with an actionable hint."""
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.0"\n', encoding=UTF8)
    write_named_estimate(tmp_path, ("validation", "validate_3d", "750"), "new", 1_000_000.0)
    output = tmp_path / "target" / "bench-reports" / "performance.md"

    args = create_argument_parser().parse_args(["bench-compare", "last", "--criterion-dir", str(tmp_path / "criterion"), "--output", str(output)])
    with pytest.raises(SystemExit) as failure:
        execute_command(args, tmp_path)

    assert failure.value.code == 2
    assert not output.exists()
    captured = capsys.readouterr()
    assert "No comparison data found for baseline 'last'" in captured.err
    assert "just bench-save-baseline last" in captured.err
    assert "Check the selected Criterion directory" in captured.err


def test_bench_compare_default_directory_explains_both_recovery_steps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_named_estimate(tmp_path / "target", ("validation", "validate_3d", "750"), "new", 1_000_000.0)
    args = create_argument_parser().parse_args(["bench-compare", "last"])
    with pytest.raises(SystemExit) as failure:
        execute_command(args, tmp_path)
    assert failure.value.code == 2
    message = capsys.readouterr().err
    assert "just bench-save-baseline last" in message
    assert "just bench-latest" in message


def test_default_bench_compare_preserves_paired_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.0"\n', encoding=UTF8)
    monkeypatch.setattr(benchmark_utils, "_get_git_info", lambda _root: ("abc1234", "main"))
    monkeypatch.setattr(benchmark_utils, "_benchmark_report_environment_lines", lambda _root, _criterion: [])
    for sample in ("new", "last"):
        write_named_estimate(tmp_path / "target", ("validation", "validate_3d", "750"), sample, 1_000.0)
    report = tmp_path / "target/bench-reports/performance.md"
    report.parent.mkdir()
    paths = benchmark_utils._artifact_paths_for_output(report)
    previous = {report: b"paired", paths.payload: b"sample", paths.provenance: b"evidence"}
    for path, data in previous.items():
        path.write_bytes(data)
    with pytest.raises(SystemExit) as result:
        execute_command(create_argument_parser().parse_args(["bench-compare", "last"]), tmp_path)
    assert result.value.code == 0
    assert {path: path.read_bytes() for path in previous} == previous
    assert "| validate_3d/750 |" in report.with_name("criterion-comparison.md").read_text(encoding=UTF8)


def test_bench_compare_preserves_case_variant_of_saved_baseline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for sample in ("new", "Last"):
        write_named_estimate(tmp_path / "target", ("validation", "fixture"), sample, 1_000.0)
    saved = tmp_path / "target/criterion/validation/fixture/Last/estimates.json"
    original = saved.read_bytes()
    output = tmp_path / "report.md"
    output.write_bytes(b"previous report")
    args = create_argument_parser().parse_args(["bench-compare", "last", "--output", str(output)])
    with pytest.raises(SystemExit) as failure:
        execute_command(args, tmp_path)
    assert failure.value.code == 2
    message = capsys.readouterr().err
    assert "'Last'" in message
    assert "bench-save-baseline" not in message
    assert saved.read_bytes() == original
    assert output.read_bytes() == b"previous report"


@pytest.mark.parametrize("existing", [False, True])
def test_bench_compare_recovers_the_requested_suite(tmp_path: Path, capsys: pytest.CaptureFixture[str], *, existing: bool) -> None:
    if existing:
        write_named_estimate(tmp_path / "target", ("topology_guarantee_construction", "4d", "fixture"), "new", 1_000.0)
    args = create_argument_parser().parse_args(["bench-compare", "last", "--suite", "topology"])
    with pytest.raises(SystemExit) as failure:
        execute_command(args, tmp_path)
    assert failure.value.code == 2
    message = capsys.readouterr().err
    assert "just bench-save-baseline last topology" in message
    assert "just bench topology" in message
    assert "BENCHMARK_TIMEOUT=7200" in message
    assert "both" in message
    assert "bench-latest" not in message


def test_bench_compare_missing_custom_directory_explains_recipe_destination(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = create_argument_parser().parse_args(["bench-compare", "last", "--criterion-dir", "custom", "--suite", "topology"])
    with pytest.raises(SystemExit) as failure:
        execute_command(args, tmp_path)
    assert failure.value.code == 2
    message = capsys.readouterr().err
    assert str(tmp_path / "custom") in message
    assert "target/criterion" in message
    assert "bench-latest" not in message


def test_normalize_release_tag_accepts_bare_and_prefixed_semver() -> None:
    assert normalize_release_tag("0.8.0") == "v0.8.0"
    assert normalize_release_tag("v0.8.0") == "v0.8.0"
    assert normalize_release_tag("v1.2.3-rc.1+build.7") == "v1.2.3-rc.1+build.7"


def test_normalize_release_tag_rejects_saved_baseline_names() -> None:
    with pytest.raises(ValueError, match="semver tag"):
        normalize_release_tag("last")


def test_historical_report_rejects_same_normalized_tag_before_download(tmp_path: Path) -> None:
    config = ReleaseReportConfig(tmp_path, "0.8.0", "v0.8.0")
    with patch("benchmark_utils._download_release_baseline") as download, pytest.raises(ValueError, match="must differ"):
        benchmark_utils.generate_historical_asset_report(output=tmp_path / "report.md", config=config)
    download.assert_not_called()


def test_explicit_performance_request_normalizes_tags_without_discovery(tmp_path: Path) -> None:
    options = PerformanceRequestOptions(
        current_tag="0.8.0", baseline_tag="0.7.8", published_latest=False, infer_release=False, current_vs_latest=False, repo_root=tmp_path
    )
    with patch("benchmark_utils.published_releases", side_effect=AssertionError("unexpected release lookup")):
        request = resolve_performance_request(options)
        with pytest.raises(ValueError, match="must differ"):
            resolve_performance_request(replace(options, baseline_tag="v0.8.0"))
    assert (request.current_tag, request.baseline_tag, request.tags_to_fetch) == ("v0.8.0", "v0.7.8", ("v0.7.8",))


@pytest.mark.parametrize("infer_release", [False, True])
def test_performance_request_distinguishes_version_and_publication_order(tmp_path: Path, *, infer_release: bool) -> None:
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.0"\n', encoding=UTF8)
    releases = (
        PublishedRelease("v0.7.9", datetime(2026, 2, 1, tzinfo=UTC)),
        PublishedRelease("v0.7.8", datetime(2026, 3, 1, tzinfo=UTC)),
    )
    options = PerformanceRequestOptions(
        current_tag=None, baseline_tag=None, published_latest=not infer_release, infer_release=infer_release, current_vs_latest=False, repo_root=tmp_path
    )
    with patch("benchmark_utils.published_releases", return_value=releases):
        request = resolve_performance_request(options)
    assert request.current_tag == ("v0.8.0" if infer_release else "v0.7.8")
    assert request.baseline_tag == "v0.7.9"
    assert request.tags_to_fetch == (("v0.7.9",) if infer_release else ("v0.7.8", "v0.7.9"))


def test_resolve_performance_request_current_vs_latest_uses_package_version_and_latest_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """performance-local should compare the package version against latest published stable release."""
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.0"\n', encoding=UTF8)

    monkeypatch.setattr(
        benchmark_utils,
        "published_releases",
        lambda _root: (PublishedRelease("v0.7.8", datetime(2026, 2, 1, tzinfo=UTC)),),
    )

    request = resolve_performance_request(
        PerformanceRequestOptions(
            current_tag=None,
            baseline_tag=None,
            published_latest=False,
            infer_release=False,
            current_vs_latest=True,
            repo_root=tmp_path,
        )
    )

    assert request.current_tag == "v0.8.0"
    assert request.baseline_tag == "v0.7.8"
    assert request.tags_to_fetch == ("v0.7.8",)


def test_performance_local_accepts_same_version_scratch_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commits identify scratch measurements even when both retain the same package version."""
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.0"\n', encoding=UTF8)
    monkeypatch.setattr(
        benchmark_utils,
        "published_releases",
        lambda _root: (
            PublishedRelease(
                tag="v0.8.0",
                published_at=datetime(2026, 8, 1, tzinfo=UTC),
            ),
        ),
    )
    request = resolve_performance_request(
        PerformanceRequestOptions(
            current_tag=None,
            baseline_tag=None,
            published_latest=False,
            infer_release=False,
            current_vs_latest=True,
            repo_root=tmp_path,
        )
    )
    assert request.current_tag == request.baseline_tag == "v0.8.0"


def test_historical_asset_parser_rejects_retired_worktree_ref() -> None:
    """Historical asset selection accepts release tags and rejects ignored source controls."""
    parser = create_argument_parser()
    with pytest.raises(SystemExit) as failure:
        parser.parse_args(["performance-github-assets", "v0.8.0", "v0.7.8", "--worktree-ref", "unrelated-ref"])
    assert failure.value.code == 2


@pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
@pytest.mark.parametrize("explicit_pair", [False, True])
def test_historical_asset_cli_publishes_once_under_legacy_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str, *, explicit_pair: bool
) -> None:
    """Both supported tag routes publish unchanged scientific bytes before escaped status."""
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "0.8.0"\n', encoding=UTF8)
    bundle = retained_performance_bundle()
    payload, provenance = performance_artifacts.serialize_bundle(bundle)
    archive = tmp_path / "legacy.tar.gz"
    with tarfile.open(archive, "w:gz"):
        pass  # This CLI presentation fixture substitutes legacy bundle interpretation below.
    downloaded = benchmark_utils.DownloadedReleaseAsset(archive=archive, command=("fixture",))
    output = tmp_path / "report-Ω.md"
    args = create_argument_parser().parse_args(["performance-github-assets", *(["v0.8.0", "v0.7.8"] if explicit_pair else []), "--output", str(output)])
    monkeypatch.setattr(
        benchmark_utils,
        "published_releases",
        lambda _root: (
            PublishedRelease("v0.8.0", datetime(2026, 8, 1, tzinfo=UTC)),
            PublishedRelease("v0.7.8", datetime(2026, 2, 1, tzinfo=UTC)),
        ),
    )
    stdout, stderr = io.BytesIO(), io.BytesIO()
    out = io.TextIOWrapper(stdout, encoding=encoding, errors="strict")
    err = io.TextIOWrapper(stderr, encoding=encoding, errors="strict")
    with (
        monkeypatch.context() as streams,
        patch("benchmark_utils._download_release_baseline", return_value=downloaded),
        patch("benchmark_utils._build_historical_asset_bundle", return_value=bundle) as build,
        patch("benchmark_utils.replace_many", wraps=benchmark_utils.replace_many) as publish,
    ):
        streams.setattr(sys, "stdout", out)
        streams.setattr(sys, "stderr", err)
        with pytest.raises(SystemExit) as result:
            execute_command(args, tmp_path)
    out.flush()
    err.flush()
    assert result.value.code == 0, stderr.getvalue().decode(encoding)
    build.assert_called_once()
    assert build.call_args.kwargs["config"] == ReleaseReportConfig(tmp_path, "v0.8.0", "v0.7.8")
    assert build.call_args.kwargs["current_download"] == downloaded
    assert not build.call_args.kwargs["current_extract"].exists()
    publish.assert_called_once()
    assert output.with_suffix(".comparison.json").read_bytes() == payload
    assert output.with_suffix(".evidence.json").read_bytes() == provenance
    assert "v0.8.0" in output.read_text(encoding=UTF8)
    assert str(output).encode(encoding, errors="backslashreplace") in stdout.getvalue()
    assert b"Retained artifact bundle" in stdout.getvalue()
    assert stderr.getvalue() == b""


def test_renderer_suppresses_ratios_for_incompatible_measurement_hosts(tmp_path: Path) -> None:
    original = retained_performance_bundle()
    incompatible_context = replace(
        original.context,
        baseline_measurement_host=performance_artifacts.HostIdentity(
            status="recorded",
            cpu="Different CPU",
            operating_system="Test OS",
            architecture="test",
        ),
    )
    unverified = performance_artifacts.PerformanceBundle(
        context=incompatible_context,
        rows=(replace(original.rows[0], coverage_status="not-comparable", coverage_note="measurement hosts differ"),),
    )

    report = benchmark_utils.render_performance_bundle(
        unverified,
        evidence_paths=performance_artifacts.ArtifactPaths(
            payload=tmp_path / "performance.comparison.json",
            provenance=tmp_path / "performance.evidence.json",
        ),
        evidence_state="scratch",
    )

    assert "Ratios are suppressed" in report
    assert "2.00x" not in report
    assert "measurement hosts differ" in report
    with pytest.raises(ValueError, match="not promotable"):
        benchmark_utils.render_performance_bundle(
            unverified,
            evidence_paths=performance_artifacts.ArtifactPaths(
                payload=tmp_path / "performance.comparison.json",
                provenance=tmp_path / "performance.evidence.json",
            ),
            evidence_state="promoted",
        )


def test_renderer_hashes_exact_retained_bytes_including_json_whitespace(tmp_path: Path) -> None:
    payload, manifest = performance_artifacts.serialize_bundle(retained_performance_bundle())
    compact = json.dumps(json.loads(payload), separators=(",", ":")).encode()
    assert compact != payload
    evidence = replace(parse_evidence(payload, manifest), payload=compact)
    _, compact_manifest = serialize_evidence(evidence)
    loaded = performance_artifacts.load_bundle_bytes(compact, compact_manifest, source="compact fixture")
    report = benchmark_utils.render_performance_bundle(
        loaded,
        evidence_paths=performance_artifacts.ArtifactPaths(payload=tmp_path / "performance.comparison.json", provenance=tmp_path / "performance.evidence.json"),
        evidence_state="scratch",
    )
    assert f"Evidence SHA-256 `{hashlib.sha256(compact).hexdigest()}`" in report
    assert hashlib.sha256(payload).hexdigest() not in report
    assert replace(loaded).payload_sha256 is None

    paths = performance_artifacts.ArtifactPaths(payload=tmp_path / "published.json", provenance=tmp_path / "manifest.json")
    published = performance_artifacts.write_bundle(paths, loaded)
    updated = benchmark_utils.render_performance_bundle(published, evidence_paths=paths, evidence_state="scratch")
    assert f"Evidence SHA-256 `{hashlib.sha256(paths.payload.read_bytes()).hexdigest()}`" in updated
    assert hashlib.sha256(compact).hexdigest() not in updated


def test_prepare_github_release_assets_copies_current_and_baseline_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GitHub Release asset reports should compare extracted raw Criterion samples."""
    archives: dict[str, benchmark_utils.DownloadedReleaseAsset] = {}

    def write_asset(tag: str, point_ns: float) -> None:
        root = tmp_path / f"{tag}-asset-root"
        commit = ("a" if tag == "v0.8.0" else "b") * 40
        write_versioned_release_asset_metadata(root, tag=tag, commit=commit, point_ns=point_ns, hashes=("e", "f", "a", "b"))
        archive = tmp_path / f"delaunay-{tag}-criterion-baseline.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(root / "criterion", arcname="criterion")
            tar.add(root / "metadata.json", arcname="metadata.json")
        command = (
            "gh",
            "release",
            "download",
            tag,
            "--pattern",
            archive.name,
            "--dir",
            str(tmp_path / "scratch"),
        )
        archives[tag] = benchmark_utils.DownloadedReleaseAsset(archive=archive, command=command)

    write_asset("v0.8.0", 1_000_000.0)
    write_asset("v0.7.8", 2_000_000.0)

    def fake_download_release_baseline(*, tag: str, download_dir: Path, repo_root: Path) -> benchmark_utils.DownloadedReleaseAsset:
        del download_dir, repo_root
        return archives[tag]

    monkeypatch.setattr(benchmark_utils, "_download_release_baseline", fake_download_release_baseline)
    monkeypatch.setattr(
        benchmark_utils,
        "_expected_tag_commit",
        lambda _repo_root, tag: ("a" if tag == "v0.8.0" else "b") * 40,
    )

    target_worktree = tmp_path / "worktree"
    scratch = tmp_path / "scratch"
    current = archives["v0.8.0"]
    scratch.mkdir()
    extracted = scratch / "extracted"
    benchmark_utils._safe_extract_tar(current.archive, extracted)
    current_evidence, baseline_evidence = benchmark_utils._prepare_github_release_assets(
        config=ReleaseReportConfig(
            repo_root=tmp_path,
            current_tag="v0.8.0",
            baseline_tag="v0.7.8",
        ),
        target_worktree=target_worktree,
        current_download=current,
        current_extract=extracted,
    )

    comparisons = collect_criterion_comparisons(target_worktree / "target" / "criterion", "v0.7.8")

    assert [comparison.benchmark for comparison in comparisons] == ["validation/validate_3d/750"]
    assert comparisons[0].current.point == pytest.approx(1_000_000.0)
    assert comparisons[0].baseline.point == pytest.approx(2_000_000.0)
    assert current_evidence.revision.source.version == "v0.8.0"
    assert baseline_evidence.revision.source.version == "v0.7.8"
    assert current_evidence.revision.commands == benchmark_utils.RELEASE_ASSET_MEASUREMENT_COMMANDS
    assert current_evidence.measurement_host.cpu == "GitHub test CPU"
    assert current_evidence.artifact.content_sha256 == benchmark_utils._directory_digest(tmp_path / "v0.8.0-asset-root" / "criterion")
    assert current_evidence.acquisition_commands[0] == archives["v0.8.0"].command
    assert "--pattern" in current_evidence.acquisition_commands[0]
    assert "--dir" in current_evidence.acquisition_commands[0]

    check_historical_reader(tmp_path, monkeypatch, current.archive, archives["v0.7.8"].archive)


def test_candidate_cleanup_precedes_report_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "history.md"
    config = ReleaseReportConfig(tmp_path, "v0.8.0", "v0.7.8")
    paths = benchmark_utils._artifact_paths_for_output(output)
    previous = {output: b"old report", paths.payload: b"old payload", paths.provenance: b"old evidence"}
    for path, data in previous.items():
        path.write_bytes(data)

    def extract(_archive: Path, directory: Path) -> None:
        directory.mkdir()
        (directory / "reuse.json").touch()

    def cleanup_error(directory: tempfile.TemporaryDirectory[str]) -> None:
        cleanup(directory)
        message = "scratch cleanup failed"
        raise OSError(message)

    cleanup = tempfile.TemporaryDirectory.cleanup
    asset = benchmark_utils.DownloadedReleaseAsset(archive=tmp_path / "candidate.tar", command=("fixture",))
    evidence = Mock(sources=(("current", Mock(context=(("release", "v0.8.0"),))), ("baseline", Mock(context=(("release", "v0.7.8"),)))))
    monkeypatch.setattr(benchmark_utils, "_download_release_baseline", Mock(return_value=asset))
    monkeypatch.setattr(benchmark_utils, "_safe_extract_tar", extract)
    monkeypatch.setattr(benchmark_utils, "_expected_tag_commit", Mock(return_value="a" * 40))
    monkeypatch.setattr(benchmark_utils, "read_published_archive", Mock(return_value=evidence))
    monkeypatch.setattr(benchmark_utils, "serialize_evidence", Mock(return_value=(b"payload", b"evidence")))
    monkeypatch.setattr(benchmark_utils, "render_run", Mock(return_value=b"report"))
    with patch.object(tempfile.TemporaryDirectory, "cleanup", cleanup_error), pytest.raises(OSError, match="scratch cleanup failed"):
        benchmark_utils.generate_historical_asset_report(output=output, config=config)
    assert {path: path.read_bytes() for path in previous} == previous
    benchmark_utils.generate_historical_asset_report(output=output, config=config)
    assert (output.read_bytes(), paths.payload.read_bytes(), paths.provenance.read_bytes()) == (b"report", b"payload", b"evidence")


def check_historical_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, current: Path, baseline: Path) -> None:
    """Each archive is extracted once and the scratch data is always released."""
    host = HostMetadata("Publication OS", "test", "Publication CPU", 4, 8, 4096, ())
    monkeypatch.setattr(benchmark_utils, "capture_host", lambda _root: host)
    reader = Mock(wraps=benchmark_utils._safe_extract_tar)
    monkeypatch.setattr(benchmark_utils, "_safe_extract_tar", reader)
    output = tmp_path / "history.md"
    config = ReleaseReportConfig(tmp_path, "v0.8.0", "v0.7.8")
    benchmark_utils.generate_historical_asset_report(output=output, config=config)
    assert [call.args[0] for call in reader.call_args_list] == [current, baseline]
    assert all(not call.args[1].exists() for call in reader.call_args_list)
    previous = output.read_bytes()
    reader.reset_mock()
    reader.side_effect = [None, OSError("unpack failed")]
    with pytest.raises(OSError, match="unpack failed"):
        benchmark_utils.generate_historical_asset_report(output=output, config=config)
    assert all(not call.args[1].parent.exists() for call in reader.call_args_list)
    assert output.read_bytes() == previous


@pytest.mark.parametrize("metadata", ['{"tag": "v1.0.0", "tag": "v1.0.1"}', '{"schema_version": 1e999}'])
def test_release_asset_rejects_ambiguous_or_nonfinite_json(tmp_path: Path, metadata: str) -> None:
    (tmp_path / "metadata.json").write_text(metadata, encoding=UTF8)
    with pytest.raises(ValueError, match="lacks valid versioned metadata"):
        benchmark_utils._load_release_asset_evidence(
            requested_tag="v1.0.1",
            expected_commit="a" * 40,
            extracted_root=tmp_path,
            archive=tmp_path / "archive.tar.gz",
            acquisition_command=("gh", "release", "download"),
        )


def test_release_asset_evidence_loads_legacy_archive_as_limited_noncomparable_evidence(tmp_path: Path) -> None:
    extracted = tmp_path / "legacy"
    write_named_estimate(extracted, ("validation", "validate_3d", "750"), "new", 1_000_000.0)
    commit = "a" * 40
    (extracted / "metadata.json").write_text(
        json.dumps(
            {
                "tag": "v0.8.0",
                "commit": commit,
                "run_id": "12345",
                "generated_at": "2026-08-01T00:00:00Z",
                "cargo_profile": "perf",
                "sampling_mode": "full",
                "runner_os": "Linux",
                "runner_arch": "X64",
                "summary": "PERFORMANCE_RESULTS.md",
                "criterion_dir": "criterion",
            }
        ),
        encoding=UTF8,
    )
    archive = tmp_path / "legacy.tar.gz"
    archive.write_bytes(b"legacy archive placeholder")

    evidence = benchmark_utils._load_release_asset_evidence(
        requested_tag="v0.8.0",
        expected_commit=commit,
        extracted_root=extracted,
        archive=archive,
        acquisition_command=("gh", "release", "download", "v0.8.0"),
    )

    assert evidence.revision.source.limitation
    assert evidence.revision.toolchain.limitation
    assert evidence.revision.commands == ()
    assert evidence.revision.completed_targets == ()
    assert evidence.measurement_host.status == "unavailable"
    assert evidence.measurement_host.operating_system == "Linux"
    assert evidence.measurement_host.architecture == "X64"
    assert "12345" in evidence.measurement_host.reason
    assert evidence.artifact.content_sha256 == benchmark_utils._directory_digest(extracted / "criterion")


def check_rejected_metadata(extracted: Path, metadata: dict[str, object], commit: str, message: str) -> None:
    """Run the real loader against a single corrupted metadata field."""
    (extracted / "metadata.json").write_text(json.dumps(metadata), encoding=UTF8)
    archive = extracted.parent / "versioned.tar.gz"
    archive.write_bytes(b"versioned archive placeholder")

    with pytest.raises(ValueError, match=message):
        benchmark_utils._load_release_asset_evidence(
            requested_tag="v0.8.0",
            expected_commit=commit,
            extracted_root=extracted,
            archive=archive,
            acquisition_command=("gh", "release", "download", "v0.8.0"),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("commit", "b" * 40, "does not match tag"),
        ("git_clean", False, "does not identify a clean checkout"),
        ("source_state_sha256", "0" * 64, "digest is inconsistent with clean tag"),
    ],
)
def test_versioned_release_asset_binds_clean_source_to_requested_tag(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    extracted = tmp_path / "versioned"
    commit = "a" * 40
    metadata = write_versioned_release_asset_metadata(extracted, tag="v0.8.0", commit=commit)
    source = metadata["source"]
    assert isinstance(source, dict)
    source[field] = value
    check_rejected_metadata(extracted, metadata, commit, message)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("measurement_commands", [["cargo", "bench", "--profile", "perf"]], "measurement commands do not match"),
        ("schema_version", 2.0, "unsupported release benchmark metadata schema"),
    ],
)
def test_versioned_release_asset_rejects_invalid_metadata(tmp_path: Path, field: str, value: object, message: str) -> None:
    extracted = tmp_path / "versioned"
    commit = "a" * 40
    metadata = write_versioned_release_asset_metadata(extracted, tag="v0.8.0", commit=commit)
    metadata[field] = value
    check_rejected_metadata(extracted, metadata, commit, message)


def test_versioned_release_asset_rejects_placeholder_recorded_host(tmp_path: Path) -> None:
    extracted = tmp_path / "versioned"
    commit = "a" * 40
    metadata = write_versioned_release_asset_metadata(extracted, tag="v0.8.0", commit=commit)
    host = metadata["measurement_host"]
    assert isinstance(host, dict)
    host["cpu"] = "unknown"
    check_rejected_metadata(extracted, metadata, commit, "placeholder")


def measurement_identity(root: Path) -> Provenance:
    """Run the live RRT file inventory with a fixed revision and no tool probes."""
    config = MeasurementConfig(command=("sample-suite",), sources=benchmark_utils.MEASUREMENT_SOURCE_PATTERNS, harness=("benches/**/*.rs",))
    with patch("research_repo_tools.measurement.resolve_revision", return_value="a" * 40):
        return benchmark_utils.capture_provenance(root, config, "v0.8.2", mode="independent-release")


def measurement_tree(root: Path) -> Path:
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "benches/base.rs", "src/lib.rs"):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    return root / "src/lib.rs"


@pytest.mark.parametrize("content", [b"line\r\nnext\n", b"non-UTF-8: \xff\r\n"])
def test_measurement_binds_exact_source_bytes(tmp_path: Path, content: bytes) -> None:
    source = measurement_tree(tmp_path)
    source.write_bytes(content)
    before = measurement_identity(tmp_path)
    source.write_bytes(content.replace(b"\r\n", b"\n"))
    after = measurement_identity(tmp_path)
    assert before.source_sha256 != after.source_sha256
    assert before.harness_sha256 == after.harness_sha256


def test_untracked_workload_bytes_and_modes_affect_measurement(tmp_path: Path) -> None:
    measurement_tree(tmp_path)
    workload = tmp_path / "benches/new.rs"
    before = measurement_identity(tmp_path)
    workload.write_bytes(b"first workload")
    first = measurement_identity(tmp_path)
    workload.write_bytes(b"second workload")
    second = measurement_identity(tmp_path)
    assert len({before.harness_sha256, first.harness_sha256, second.harness_sha256}) == 3
    # Windows supports the read-only bit. POSIX also records executable bits.
    try:
        workload.chmod(0o444 if os.name == "nt" else 0o755)
        changed_mode = measurement_identity(tmp_path)
        assert changed_mode.harness_sha256 == second.harness_sha256
        assert dict(changed_mode.context)["harness-modes"] != dict(second.context)["harness-modes"]
    finally:
        workload.chmod(0o644)


def test_tag_resolution_delegates_stable_tags_and_qualifies_historical_refs(tmp_path: Path) -> None:
    with patch("benchmark_utils.resolve_revision", return_value="a" * 40) as resolve, patch("benchmark_utils.run_git_command") as git:
        git.return_value = completed_process("b" * 40)
        assert benchmark_utils._expected_tag_commit(tmp_path, "1.2.3") == "a" * 40
        for tag in ("v1.2.3-rc.1", "v1.2.3+build.1"):
            assert benchmark_utils._expected_tag_commit(tmp_path, tag) == "b" * 40
            assert git.call_args.args[0][-1] == f"refs/tags/{tag}^{{commit}}"
            assert "--no-replace-objects" in git.call_args.args[0]
        resolve.assert_called_once_with(tmp_path, "v1.2.3")


@pytest.mark.parametrize("output", ["", "HEAD", "a" * 39, "a" * 40 + "\n" + "b" * 40])
def test_worktree_revision_rejects_empty_or_malformed_git_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str) -> None:
    monkeypatch.setattr(benchmark_utils, "run_git_command", lambda *_args, **_kwargs: completed_process(output))
    with pytest.raises(ValueError, match="full commit ID"):
        benchmark_utils._expected_tag_commit(tmp_path, "v1.2.3-rc.1")


class TestDelaunayBenchmarkPolicy:
    """Keep scientific counts, canonical IDs, and strict summary admission covered."""

    def test_ci_benchmark_id_pattern_expands_braced_segments(self) -> None:
        """Test ci_performance_suite manifest brace patterns expand to concrete IDs."""
        result = _expand_ci_benchmark_id_pattern("tds_new_2d/{tds_new,tds_new_adversarial}/{10,25}")

        assert result == {
            "tds_new_2d/tds_new/10",
            "tds_new_2d/tds_new/25",
            "tds_new_2d/tds_new_adversarial/10",
            "tds_new_2d/tds_new_adversarial/25",
        }

    @pytest.mark.parametrize("conflict", ["benchmark_id=other", "vertices=12", "simplices=99"])
    def test_construction_metric_repeated_fields(self, conflict: str) -> None:
        line = "api_benchmark_metric benchmark_id=mesh vertices=10 simplices=17"
        repeated = f"{line} benchmark_id=mesh vertices=10 simplices=17"
        assert _parse_ci_performance_metrics(f"{line}\n{repeated}") == {"mesh": {"vertices": 10, "simplices": 17}}
        with pytest.raises(ValueError, match="Conflicting construction metrics"):
            _parse_ci_performance_metrics(f"{line} {conflict}")

    def test_ci_performance_metrics_parse_construction_counts(self) -> None:
        """Test parsing generated construction cell counts from benchmark stdout."""
        stdout = """
api_benchmark_metric benchmark_id=tds_new_2d/tds_new/2000 vertices=2000 simplices=3995
api_benchmark_metric benchmark_id=tds_new_3d/tds_new_adversarial/700 vertices=700 simplices=4211
api_benchmark_metric benchmark_id=tds_new_2d/tds_new/0 vertices=0 simplices=0
malformed api_benchmark_metric benchmark_id=ignored vertices=x simplices=y
"""

        metrics = _parse_ci_performance_metrics(stdout)

        assert metrics == {
            "tds_new_2d/tds_new/2000": {"vertices": 2000, "simplices": 3995},
            "tds_new_3d/tds_new_adversarial/700": {"vertices": 700, "simplices": 4211},
        }

    def test_write_ci_performance_metrics_clears_stale_file_when_required_metrics_missing(self) -> None:
        """Test missing fresh metrics clears stale simplex data and fails loudly."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            metrics_path = project_root / "target" / "criterion" / _CI_PERFORMANCE_SUITE_METRICS_FILE
            metrics_path.parent.mkdir(parents=True)
            metrics_path.write_text(
                json.dumps({"tds_new_2d/tds_new/10": {"vertices": 10, "simplices": 17}}),
                encoding="utf-8",
            )

            with pytest.raises(RuntimeError, match="emitted no construction metrics"):
                _write_ci_performance_metrics(project_root, CI_MANIFEST_STDOUT.splitlines()[0], require_metrics=True)

            assert metrics_path.read_text(encoding="utf-8") == "{}\n"

    @pytest.mark.parametrize("require_metrics", [False, True])
    def test_nontext_metrics_clear_stale_file(self, tmp_path: Path, require_metrics: bool) -> None:
        """Raw subprocess output is admitted before parsing construction metrics."""
        metrics_path = tmp_path / "target" / "criterion" / _CI_PERFORMANCE_SUITE_METRICS_FILE
        metrics_path.parent.mkdir(parents=True)
        metrics_path.write_text('{"stale": true}', encoding="utf-8")

        if require_metrics:
            with pytest.raises(TypeError, match="stdout was not text"):
                _write_ci_performance_metrics(tmp_path, None, require_metrics=True)
        else:
            _write_ci_performance_metrics(tmp_path, None)

        assert metrics_path.read_text(encoding="utf-8") == "{}\n"

    def test_load_ci_performance_metrics_rejects_malformed_json_with_path(self) -> None:
        """Test corrupt metrics sidecars fail with the offending path."""
        with tempfile.TemporaryDirectory() as temp_dir:
            criterion_dir = Path(temp_dir) / "target" / "criterion"
            criterion_dir.mkdir(parents=True)
            metrics_path = criterion_dir / _CI_PERFORMANCE_SUITE_METRICS_FILE
            metrics_path.write_text("{ invalid json", encoding=UTF8)

            with pytest.raises(ValueError, match=re.escape(str(metrics_path))):
                _load_ci_performance_metrics(criterion_dir)

    def test_load_ci_performance_metrics_returns_validated_metrics(self) -> None:
        """Loaded ci_performance_suite metrics carry typed validated counts."""
        with tempfile.TemporaryDirectory() as temp_dir:
            criterion_dir = Path(temp_dir) / "target" / "criterion"
            criterion_dir.mkdir(parents=True)
            metrics_path = criterion_dir / _CI_PERFORMANCE_SUITE_METRICS_FILE
            metrics_path.write_text(
                json.dumps(
                    {
                        "tds_new_2d/tds_new/10": {"vertices": 10, "simplices": 17},
                        "tds_new_2d/tds_new/25": {"vertices": True, "simplices": 45},
                        "tds_new_2d/tds_new/50": {"vertices": 50, "simplices": -1},
                        "tds_new_2d/tds_new/0": {"vertices": 0, "simplices": 0},
                    }
                ),
                encoding=UTF8,
            )

            metrics = _load_ci_performance_metrics(criterion_dir)

            assert metrics == {"tds_new_2d/tds_new/10": CiPerformanceMetric(vertices=10, simplices=17)}

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"vertices": 0, "simplices": 17}, "vertices must be a positive integer"),
            ({"vertices": True, "simplices": 17}, "vertices must be a positive integer"),
            ({"vertices": 10, "simplices": 0}, "simplices must be a positive integer"),
            ({"vertices": 10, "simplices": True}, "simplices must be a positive integer"),
        ],
    )
    def test_ci_performance_metric_rejects_invalid_counts(self, kwargs: dict[str, int], message: str) -> None:
        """CiPerformanceMetric rejects non-positive and bool counts."""
        with pytest.raises(ValueError, match=message):
            CiPerformanceMetric(**kwargs)

    def test_summary_retains_exact_import_proof_and_query_manifest_ids(self, tmp_path: Path) -> None:
        """Dynamic simplex-count parameters must survive strict summary validation."""
        target_dir = tmp_path / "target"
        benchmark_ids = (
            "explicit_import/import_pseudomanifold_4d/vertices_16_simplices_68",
            "proof_boundaries/promote_pseudomanifold_strict_4d/simplices_68",
            "proof_boundaries/promote_pseudomanifold_canonicalizing_4d/simplices_68",
            "proof_boundaries/certify_pl_manifold_4d/simplices_68",
            "convex_hull_queries/is_point_outside_3d/100",
        )
        for benchmark_id in benchmark_ids:
            write_estimate(target_dir, tuple(benchmark_id.split("/")), 10_000.0)
        benchmark_utils._write_ci_performance_manifest_ids(
            tmp_path,
            "\n".join(f"api_benchmark benchmark_ids={benchmark_id}" for benchmark_id in benchmark_ids),
        )
        generator = PerformanceSummaryGenerator(tmp_path)
        evidence = generator._collect_ci_performance_summary_evidence()
        assert evidence.missing_result_ids == ()
        assert {result.benchmark_id for result in evidence.results} == set(benchmark_ids)
        assert {result.benchmark_id: result.input_size for result in evidence.results} == {
            benchmark_id: benchmark_id.rsplit("/", maxsplit=1)[1] for benchmark_id in benchmark_ids
        }


class TestProjectRootHandling:
    """Test cases for find_project_root functionality."""

    def test_find_project_root_success(self) -> None:
        """Test finding project root when Cargo.toml exists."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create Cargo.toml in temp directory
            cargo_toml = temp_path / "Cargo.toml"
            cargo_toml.write_text('[package]\nname = "test"\n', encoding=UTF8)

            # Create subdirectory and change to it
            sub_dir = temp_path / "subdir"
            sub_dir.mkdir()

            with chdir(sub_dir):
                result = find_project_root()
                # Resolve both paths to handle symlinks (macOS /var -> /private/var)
                assert result.resolve() == temp_path.resolve()

    def test_find_project_root_not_found(self) -> None:
        """Test finding project root when Cargo.toml doesn't exist."""
        with patch.object(Path, "is_file", return_value=False), pytest.raises(ProjectRootNotFoundError, match=r"Could not locate Cargo\.toml"):
            find_project_root()


class TestTimeoutHandling:
    """Test cases for benchmark timeout functionality."""

    def test_parser_accepts_verbose_flag(self) -> None:
        """Test that the CLI parser accepts the shared verbose logging flag."""
        parser = create_argument_parser()
        args = parser.parse_args(["--verbose", "generate-summary"])

        assert args.verbose
        assert args.command == "generate-summary"

    def test_parser_suggests_close_subcommand_name(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Python 3.14 argparse suggestions should help recover from CLI typos."""
        parser = create_argument_parser()

        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["generate-summry"])

        captured = capsys.readouterr()
        assert exc_info.value.code == 2
        assert captured.out == ""
        assert "maybe you meant 'generate-summary'?" in captured.err
        assert "\x1b[" not in captured.err

    def test_parser_accepts_strict_summary_generation(self) -> None:
        """Test that release workflows can fail summary generation on fallback."""
        parser = create_argument_parser()
        args = parser.parse_args(
            [
                "generate-summary",
                "--run-benchmarks",
                "--strict",
                "--bench-timeout",
                "3600",
            ],
        )

        assert args.command == "generate-summary"
        assert args.run_benchmarks
        assert args.strict
        assert args.bench_timeout == 3600

    @patch("benchmark_utils.PerformanceSummaryGenerator")
    def test_execute_command_passes_strict_summary_generation(self, mock_generator_class: MagicMock) -> None:
        """Test that CLI dispatch passes strict mode and exits nonzero on summary failure."""
        parser = create_argument_parser()
        args = parser.parse_args(
            [
                "generate-summary",
                "--run-benchmarks",
                "--strict",
                "--bench-timeout",
                "3600",
                "--profile",
                "release",
                "--output",
                "summary.md",
            ],
        )
        mock_generator = mock_generator_class.return_value
        mock_generator.generate_summary.return_value = False

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)

            with pytest.raises(SystemExit) as exc_info:
                execute_command(args, project_root)

        assert exc_info.value.code == 1
        mock_generator_class.assert_called_once_with(project_root)
        mock_generator.generate_summary.assert_called_once_with(
            output_path=Path("summary.md"),
            run_benchmarks=True,
            cargo_profile="release",
            bench_timeout=3600,
            strict=True,
        )

    def test_configure_logging_uses_debug_when_verbose(self) -> None:
        """Test that verbose mode configures debug-level CLI logging."""
        with patch("benchmark_utils.logging.basicConfig") as mock_basic_config:
            configure_logging(verbose=True)

        mock_basic_config.assert_called_once_with(
            level=logging.DEBUG,
            format="%(levelname)s: %(message)s",
        )

    def test_configure_logging_defaults_to_info(self) -> None:
        """Test that non-verbose mode configures info-level CLI logging."""
        with patch("benchmark_utils.logging.basicConfig") as mock_basic_config:
            configure_logging(verbose=False)

        mock_basic_config.assert_called_once_with(
            level=logging.INFO,
            format="%(levelname)s: %(message)s",
        )


class TestPerformanceSummaryGenerator:
    """Test cases for PerformanceSummaryGenerator class."""

    def test_init(self) -> None:
        """Test PerformanceSummaryGenerator initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            assert generator.project_root == project_root
            assert generator.circumsphere_results_dir == project_root / "target" / "criterion"
            assert isinstance(generator.current_version, str)
            assert isinstance(generator.current_date, str)

    def test_rendering_defers_tag_date_until_requested(self, tmp_path: Path) -> None:
        """Rendering uses evidence or UTC, while callers can still read and override the tag date."""
        (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "1.2.3"\n', encoding=UTF8)
        with patch("benchmark_utils.run_git_command", return_value=completed_process("2024-01-15\n")) as git:
            generator = PerformanceSummaryGenerator(tmp_path)
            assert generator.generate_summary(output_path=tmp_path / "report.md")
            git.assert_not_called()
            first_date = generator.current_date
            assert first_date == "2024-01-15"
            assert generator.current_date == first_date
            generator.current_date = "2026-11-01"
            assert generator.current_date == "2026-11-01"
            git.assert_called_once_with(["log", "-1", "--format=%cd", "--date=format:%Y-%m-%d", "v1.2.3"], cwd=tmp_path)

    def test_parse_single_method_result_accepts_valid_estimate(self, tmp_path: Path) -> None:
        """Test circumsphere method parsing accepts finite ordered Criterion estimates."""
        criterion_path = tmp_path / "target" / "criterion" / "2d_insphere"
        estimates_dir = criterion_path / "base"
        estimates_dir.mkdir(parents=True)
        (estimates_dir / "estimates.json").write_text(
            json.dumps(
                {
                    "mean": {
                        "point_estimate": 100000.0,
                        "confidence_interval": {
                            "lower_bound": 90000.0,
                            "upper_bound": 110000.0,
                        },
                    },
                },
            ),
            encoding="utf-8",
        )
        generator = PerformanceSummaryGenerator(tmp_path)

        (case,) = generator._parse_circumsphere_benchmark_results()
        result = case.methods["insphere"]
        assert result.method == "insphere"
        assert result.time_ns == pytest.approx(100000.0)

    @pytest.mark.parametrize(
        "estimates_data",
        [
            [],
            {"mean": []},
            {"mean": {"point_estimate": 100000.0, "confidence_interval": []}},
            {"mean": {"point_estimate": float("nan"), "confidence_interval": {"lower_bound": 90000.0, "upper_bound": 110000.0}}},
            {"mean": {"point_estimate": 100000.0, "confidence_interval": {"lower_bound": 120000.0, "upper_bound": 110000.0}}},
        ],
    )
    def test_parse_single_method_result_rejects_invalid_estimates(self, tmp_path: Path, estimates_data: object) -> None:
        """Test circumsphere method parsing rejects malformed or invalid Criterion estimates."""
        criterion_path = tmp_path / "target" / "criterion" / "2d_insphere"
        estimates_dir = criterion_path / "base"
        estimates_dir.mkdir(parents=True)
        (estimates_dir / "estimates.json").write_text(json.dumps(estimates_data), encoding="utf-8")
        generator = PerformanceSummaryGenerator(tmp_path)

        assert generator._parse_circumsphere_benchmark_results() == []

    def test_generate_summary_parser_defaults_to_trusted_profile(self) -> None:
        """Test that fresh summary benchmarks default to the trusted Cargo profile."""
        parser = create_argument_parser()
        args = parser.parse_args(["generate-summary", "--run-benchmarks"])

        assert args.profile == BENCHMARK_BUILD_FLAVOR
        assert args.bench_timeout == 1800

    @patch("benchmark_utils.run_git_command")
    def test_get_current_version_prefers_cargo_package_version(self, mock_git_command: MagicMock) -> None:
        """Test getting current version from Cargo.toml before falling back to tags."""
        mock_git_command.side_effect = RuntimeError("git unavailable")

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            (project_root / "Cargo.toml").write_text(
                '[package]\nname = "delaunay"\nversion = "1.2.3"\n',
                encoding="utf-8",
            )

            generator = PerformanceSummaryGenerator(project_root)

            assert generator.current_version == "1.2.3"

    @patch("benchmark_utils.run_git_command")
    def test_get_current_version_with_tag(self, mock_git_command: MagicMock) -> None:
        """Test getting current version from git tags."""
        mock_git_command.return_value = completed_process("v1.2.3\n")

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            version = generator._get_current_version()
            assert version == "1.2.3"  # v prefix should be removed
            mock_git_command.assert_called_with(["describe", "--tags", "--abbrev=0", "--match=v*"], cwd=project_root)

    @patch("benchmark_utils.run_git_command")
    def test_get_current_version_fallback(self, mock_git_command: MagicMock) -> None:
        """Test fallback version detection when describe fails."""

        def side_effect(args: list[str], _cwd: Path | None = None, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            if "describe" in args:
                raise subprocess.CalledProcessError(1, "git describe", "describe failed")
            if "log" in args:
                return completed_process("2026-08-01")
            assert args == ["tag", "-l", "--sort=-version:refname"]
            return completed_process("v0.2.0\nv0.1.0")

        mock_git_command.side_effect = side_effect

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            version = generator._get_current_version()
            assert version == "0.2.0"

    @patch("benchmark_utils.run_git_command")
    def test_get_current_version_no_tags(self, mock_git_command: MagicMock) -> None:
        """Test version detection when no tags are found."""
        mock_git_command.side_effect = RuntimeError("No tags found")

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            version = generator._get_current_version()
            assert version == "unknown"

    @patch("benchmark_utils.run_git_command")
    @patch("benchmark_utils.datetime")
    def test_get_version_date_with_tag(self, mock_datetime: MagicMock, mock_git_command: MagicMock) -> None:  # noqa: ARG002
        """Test getting version date from git tag."""
        mock_git_command.return_value = completed_process("2024-01-15\n")

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)
            generator.current_version = "1.2.3"

            date = generator._get_version_date()
            assert date == "2024-01-15"
            mock_git_command.assert_called_with(["log", "-1", "--format=%cd", "--date=format:%Y-%m-%d", "v1.2.3"], cwd=project_root)

    @patch("benchmark_utils.run_git_command")
    @patch("benchmark_utils.datetime")
    def test_get_version_date_fallback(self, mock_datetime: MagicMock, mock_git_command: MagicMock) -> None:
        """Test version date fallback to current date."""
        request = ["log", "-1", "--format=%cd", "--date=format:%Y-%m-%d", "v1.2.3"]
        mock_git_command.side_effect = subprocess.CalledProcessError(128, ["git", *request])
        mock_datetime.now.return_value = datetime(2024, 1, 15, tzinfo=UTC)

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            (project_root / "Cargo.toml").write_text('[package]\nname = "fixture"\nversion = "1.2.3"\n', encoding="utf-8")
            generator = PerformanceSummaryGenerator(project_root)
            assert generator.current_version == "1.2.3"

            date = generator._get_version_date()
            assert date == "2024-01-15"
            mock_git_command.assert_called_once_with(request, cwd=project_root)
            mock_datetime.now.assert_called_once_with(UTC)

    @patch("benchmark_utils.resolve_revision")
    @patch("benchmark_utils.run_git_command")
    @patch("benchmark_utils.datetime")
    def test_generate_markdown_content(self, mock_datetime: MagicMock, mock_run_git: MagicMock, mock_git_commit: MagicMock) -> None:
        """Test generating complete markdown content."""
        # Avoid calling actual git in __init__ helpers
        mock_run_git.side_effect = RuntimeError("git unavailable in test")
        mock_git_commit.return_value = "abc123def456"
        mock_now = Mock()
        mock_now.strftime.return_value = "2024-01-15 10:30:00 UTC"
        mock_datetime.now.return_value = mock_now
        mock_datetime.UTC = Mock()

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            content = generator._generate_markdown_content()

            # Check basic structure
            assert "# Delaunay Library Performance Results" in content
            assert "- **Last Updated**: 2024-01-15 10:30:00 UTC" in content
            assert "- **Generated By**: benchmark_utils.py" in content
            assert "- **Git Commit**: abc123def456" in content
            assert "## Performance Results Summary" in content

            # Check static content sections
            assert PUBLIC_API_TITLE in content
            assert CIRCUMSPHERE_TITLE in content
            assert "## Circumsphere Predicate Analysis" not in content
            assert "### Performance Ranking" not in content
            assert "### Recommendations" not in content
            assert PERFORMANCE_UPDATES_TITLE in content

            # Retained evidence identifies the measured bytes, even after HEAD changes.
            write_complete_summary_measurement(project_root)
            with patch("benchmark_utils._load_fresh_measurement", wraps=benchmark_utils._load_fresh_measurement) as load_measurement:
                content = generator._generate_markdown_content()
            load_measurement.assert_called_once_with(generator.circumsphere_results_dir, require_release_plan=True)
            assert f"- **Measured base commit**: {'a' * 40}" in content
            assert f"- **Measured source SHA-256**: {'b' * 64}" in content
            assert f"- **Measured harness SHA-256**: {'c' * 64}" in content
            assert "- **Measured Cargo profile**: perf" in content
            assert "- **Scientific preflight**: passed; complete raw Criterion evidence verified" in content
            assert "- **Measurement provenance**: unavailable" not in content
            assert "including uncommitted changes" in content

    @pytest.mark.parametrize(("confidence_level", "label"), [(0.95, "95%"), (0.99, "99%"), (0.975, "97.5%"), (None, "unreported")])
    def test_get_ci_performance_suite_results(self, tmp_path: Path, confidence_level: float | None, label: str) -> None:
        """Keep each interval's confidence level through parsing, evidence, and rendering."""
        write_estimate(tmp_path / "target", ("tds_new_2d", "tds_new", "10"), 120_000.0)
        write_estimate(tmp_path / "target", ("boundary_facets", "boundary_facets_3d", "50"), 8_000.0)
        write_estimate(tmp_path / "target", ("boundary_facets", "boundary_facets_3d_adversarial", "50"), 7_500.0, confidence_level=confidence_level)
        write_estimate(tmp_path / "target", ("bistellar_flips_4d", "k2_roundtrip"), 950.0)

        generator = PerformanceSummaryGenerator(tmp_path)
        evidence = generator._collect_ci_performance_summary_evidence()
        lines = generator._get_ci_performance_suite_results(evidence)
        content = "\n".join(lines)

        assert PUBLIC_API_TITLE in content
        assert "#### Construction" in content
        assert "Public API: `DelaunayTriangulationBuilder::build`" in content
        assert "| `tds_new_2d/tds_new/10` | 2D | 10 | well-conditioned | 120.0 µs | 108.0 µs - 132.0 µs | 95% |" in lines
        assert "#### Boundary facets" in content
        assert "| Benchmark ID | Dimension | Input | Variant | Mean | CI | Confidence |" in lines
        assert "95% CI" not in content
        assert "| `boundary_facets/boundary_facets_3d/50` | 3D | 50 | well-conditioned | 8.0 µs | 7.2 µs - 8.8 µs | 95% |" in lines
        assert f"| `boundary_facets/boundary_facets_3d_adversarial/50` | 3D | 50 | adversarial | 7.5 µs | 6.8 µs - 8.2 µs | {label} |" in lines
        assert "#### Bistellar flips" in content
        assert "| `bistellar_flips_4d/k2_roundtrip` | 4D | fixed fixture | well-conditioned | 950 ns | 855 ns - 1.0 µs | 95% |" in lines
        result = next(row for row in evidence.results if row.benchmark_id == "boundary_facets/boundary_facets_3d_adversarial/50")
        if confidence_level is None:
            assert result.confidence_level is None
        else:
            assert result.confidence_level == pytest.approx(confidence_level)

    def test_ci_summary_names_the_timed_validation_and_import_operations(self, tmp_path: Path) -> None:
        for method in ("validate", "is_valid_delaunay", "delaunay_report"):
            write_estimate(tmp_path / "target", ("validation", f"{method}_3d", "750"), 1_000.0)
        write_estimate(tmp_path / "target", ("explicit_import", "import_pseudomanifold_3d", "vertices_30_simplices_115"), 2_000.0)
        lines = PerformanceSummaryGenerator(tmp_path)._get_ci_performance_suite_results()
        assert "Public API: `DelaunayTriangulation::{validate,is_valid_delaunay,delaunay_report}`" in lines
        assert "Public API: `DelaunayTriangulationBuilder::try_from_vertices_and_simplices(...).build_triangulation`" in lines

    def test_ci_summary_compacts_input_counts_without_changing_benchmark_ids(self, tmp_path: Path) -> None:
        """Import and proof rows keep exact IDs and timings within the line limit."""
        sizes = ((2, 120, 226, None, "unreported"), (3, 30, 115, 0.975, "97.5%"), (4, 16, 68, 0.99, "99%"), (5, 10, 20, 0.95, "95%"))
        for dimension, vertices, simplices, confidence_level, _label in sizes:
            benchmark_id = ("explicit_import", f"import_pseudomanifold_{dimension}d", f"vertices_{vertices}_simplices_{simplices}")
            write_estimate(tmp_path / "target", benchmark_id, 100_000_000.0, confidence_level=confidence_level)
            proof_id = ("proof_boundaries", f"promote_pseudomanifold_canonicalizing_{dimension}d", f"simplices_{simplices}")
            write_estimate(tmp_path / "target", proof_id, 177_176_000.0, confidence_level=confidence_level)
        generator = PerformanceSummaryGenerator(tmp_path)

        lines = generator._get_ci_performance_suite_results()

        for dimension, vertices, simplices, _confidence_level, label in sizes:
            expected_id = f"explicit_import/import_pseudomanifold_{dimension}d/vertices_{vertices}_simplices_{simplices}"
            row = next(line for line in lines if line.startswith(f"| `{expected_id}` |"))
            assert f"| {dimension}D | {vertices}v/{simplices}s |" in row
            assert row.endswith(f"| 100.000 ms | 90.000 ms - 110.000 ms | {label} |")
            proof_id = f"proof_boundaries/promote_pseudomanifold_canonicalizing_{dimension}d/simplices_{simplices}"
            proof_row = next(line for line in lines if line.startswith(f"| `{proof_id}` |"))
            assert f"| {dimension}D | {simplices}s |" in proof_row
            assert proof_row.endswith(f"| 177.176 ms | 159.458 ms - 194.894 ms | {label} |")
        assert all(len(line) <= 160 for line in lines)
        assert any("`v` for vertices and `s` for simplices" in line for line in lines)

    def test_get_circumsphere_performance_results(self) -> None:
        """Test getting circumsphere performance results."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            lines = generator._get_circumsphere_performance_results()
            content = "\n".join(lines)

            assert "### Circumsphere Predicate Performance" in content
            assert "Reference fallback timings are shown below" in content
            assert "#### Reference Fallback Timings" in content
            assert "Version unknown Results" not in content

    def test_get_update_instructions(self) -> None:
        """Test getting performance data update instructions."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            lines = generator._get_update_instructions()
            content = "\n".join(lines)

            assert PERFORMANCE_UPDATES_TITLE in content
            assert "just performance-local" in content
            assert "both revisions with the current release-signal harness" in content
            assert "just bench-perf-summary" in content
            assert "PerformanceSummaryGenerator" in content

    @patch("benchmark_utils.run_git_command")
    def test_generate_summary_success(self, mock_git: MagicMock, capsys: pytest.CaptureFixture[str]) -> None:
        """Test successful generation of performance summary."""
        mock_git.side_effect = RuntimeError("git unavailable in test")
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            output_file = Path(temp_dir) / "test_summary.md"

            success = generator.generate_summary(output_path=output_file)

            assert success is True
            assert output_file.exists()

            # Check file contains expected content
            content = output_file.read_text(encoding=UTF8)
            assert "# Delaunay Library Performance Results" in content
            assert "## Performance Results Summary" in content

            # Check success message was printed
            captured = capsys.readouterr()
            assert "Generated performance summary" in captured.out

    @pytest.mark.parametrize("bench_timeout", [0, -1])
    def test_generate_summary_rejects_non_positive_timeout(self, bench_timeout: int) -> None:
        """Direct summary calls must reject invalid benchmark budgets."""
        with tempfile.TemporaryDirectory() as temp_dir:
            generator = PerformanceSummaryGenerator(Path(temp_dir))

            with pytest.raises(ValueError, match="bench_timeout must be a positive integer"):
                generator.generate_summary(bench_timeout=bench_timeout)

    @pytest.mark.parametrize("mode", ["permissive", "strict", "fresh"])
    @pytest.mark.parametrize("stale_state", ["changed", "missing"])
    def test_generate_summary_stale_measurement_policy(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
        mode: Literal["permissive", "strict", "fresh"],
        stale_state: str,
    ) -> None:
        """Permissive reports omit stale provenance; required evidence protects prior output."""
        strict = mode == "strict"
        run_benchmarks = mode == "fresh"
        generator = PerformanceSummaryGenerator(tmp_path)
        write_complete_release_signal_coverage(tmp_path)
        measured = Provenance("a" * 40, "b" * 64, "c" * 64, (("delaunay.cargo-profile", "perf"),))
        payload, manifest = serialize_evidence(Evidence(b"{}", SAMPLE_SCHEMA, (("measurement", measured),)))
        criterion = generator.circumsphere_results_dir
        (criterion / "delaunay-evidence.json").write_bytes(manifest)
        if stale_state == "changed":
            (criterion / "delaunay-sample.json").write_bytes(payload + b"\n")
        with pytest.raises(ValueError if stale_state == "changed" else FileNotFoundError) as failure:
            benchmark_utils._load_fresh_measurement(criterion)

        output = tmp_path / "summary.md"
        output.write_text("previous report\n", encoding=UTF8)
        with (
            patch("benchmark_utils.run_release_signal_measurement_plan", return_value={}) as run_plan,
            patch.object(generator, "_parse_ci_performance_suite_results", return_value=complete_ci_performance_results()),
            patch.object(generator, "_parse_circumsphere_benchmark_results", return_value=complete_circumsphere_results()),
        ):
            success = generator.generate_summary(output_path=output, strict=strict, run_benchmarks=run_benchmarks)

        assert run_plan.call_count == int(run_benchmarks)
        assert success is not (strict or run_benchmarks)
        content = output.read_text(encoding=UTF8)
        captured = capsys.readouterr()
        if strict or run_benchmarks:
            assert content == "previous report\n"
            assert str(failure.value) in captured.err
            assert "Generated performance summary" not in captured.out
        else:
            assert "- **Measurement provenance**: unavailable; retained evidence is stale or unreadable." in content
            assert "- **Measured " not in content
            assert "- **Scientific preflight**:" not in content
            assert "including uncommitted changes" not in content
            assert PUBLIC_API_TITLE in content
            assert CIRCUMSPHERE_TITLE in content
            assert str(failure.value) in caplog.text
            assert "Generated performance summary" in captured.out
        assert list(tmp_path.glob(".summary.md.*.tmp")) == []

    def test_retained_summary_uses_criterion_ids_even_when_storage_is_exchanged(self, tmp_path: Path) -> None:
        write_complete_summary_measurement(tmp_path, swap_storage=True)
        evidence = PerformanceSummaryGenerator(tmp_path)._collect_summary_evidence(require_measurement_evidence=True)
        assert not evidence.validation_errors()
        case = next(case for case in evidence.circumsphere.test_cases if case.test_name == "Basic 2D")
        assert case.methods["insphere"].time_ns == 1_000.0
        assert case.methods["insphere_lifted"].time_ns == 2_000.0

    @pytest.mark.parametrize("sample", ["base", "new"])
    def test_exploratory_summary_tracks_ids_when_storage_is_exchanged(self, tmp_path: Path, sample: str) -> None:
        criterion = write_complete_summary_measurement(tmp_path, sample_name=sample, swap_storage=True)
        (criterion / "delaunay-evidence.json").unlink()
        generator = PerformanceSummaryGenerator(tmp_path)
        evidence = generator._collect_summary_evidence()
        assert all(section.is_complete for section in evidence.release_signal_sections)
        case = next(case for case in evidence.circumsphere.test_cases if case.test_name == "Basic 2D")
        assert case.methods["insphere"].time_ns == 1_000.0
        assert case.methods["insphere_lifted"].time_ns == 2_000.0
        assert case.lowest_mean_methods() == ("insphere", "insphere_distance")
        report = generator._generate_markdown_content(evidence=evidence)
        assert "| Basic 2D | 1.0 µs | 1.0 µs | 2.0 µs | **insphere, insphere_distance** |" in report

    def test_exploration_prefers_new_by_id_and_keeps_legacy_estimates_out_of_coverage(self, tmp_path: Path) -> None:
        target = tmp_path / "target"
        for group in ("validation", "2d"):
            full_id = "validation/fixture" if group == "validation" else "2d/insphere"
            write_named_estimate(target, (group, "old"), "base", 100.0, stat="mean", full_id=full_id)
            write_named_estimate(target, (group, "moved"), "new", 200.0, stat="mean", full_id=full_id)
        for parts in (("2d_insphere_lifted",), ("validation", "legacy")):
            write_estimate(target, parts, 300.0)
            (target / "criterion" / Path(*parts) / "base/benchmark.json").unlink()
        evidence = PerformanceSummaryGenerator(tmp_path)._collect_summary_evidence()
        assert {row.benchmark_id: row.mean_ns for row in evidence.ci_performance.results} == {"validation/fixture": 200.0, "validation/legacy": 300.0}
        assert {method: row.time_ns for method, row in evidence.circumsphere.test_cases[0].methods.items()} == {"insphere": 200.0, "insphere_lifted": 300.0}
        assert {name for section in evidence.release_signal_sections for name in section.result_ids} == {"validation/fixture", "2d/insphere"}

    def test_exploration_never_infers_identity_from_paths_with_invalid_metadata(self, tmp_path: Path) -> None:
        target = tmp_path / "target"
        for parts in (("2d_insphere",), ("validation", "fixture")):
            write_estimate(target, parts, 300.0)
            (target / "criterion" / Path(*parts) / "base/benchmark.json").write_text("{", encoding=UTF8)
        evidence = PerformanceSummaryGenerator(tmp_path)._collect_summary_evidence()
        assert not evidence.ci_performance.results
        assert evidence.circumsphere.provenance == "reference-fallback"

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("release", None),
            ("release", "vnot-a-version"),
            ("release", "0.8.3"),
            ("delaunay.completed-at", None),
            ("delaunay.completed-at", "invalid"),
            ("delaunay.completed-at", "2026-10-25T10:00:00"),
            ("delaunay.completed-at", "0001-01-01T00:00:00+01:00"),
        ],
    )
    def test_summary_rejects_invalid_measurement_metadata(self, tmp_path: Path, field: str, value: str | None) -> None:
        criterion = write_complete_summary_measurement(tmp_path)
        sample = criterion / "delaunay-sample.json"
        manifest = criterion / "delaunay-evidence.json"
        evidence = parse_evidence(sample.read_bytes(), manifest.read_bytes())
        source = evidence.sources[0][1]
        context = dict(source.context)
        if value is None:
            del context[field]
        else:
            context[field] = value
        invalid = replace(source, context=tuple(context.items()))
        _, metadata = serialize_evidence(replace(evidence, sources=(("measurement", invalid),)))
        manifest.write_bytes(metadata)
        output = tmp_path / "summary.md"
        output.write_bytes(b"previous")
        generator = PerformanceSummaryGenerator(tmp_path)
        assert not generator.generate_summary(output_path=output, strict=True)
        assert output.read_bytes() == b"previous"
        assert generator._collect_summary_evidence().retained is None
        assert generator.generate_summary(output_path=output)
        assert "Measurement provenance**: unavailable" in output.read_text(encoding=UTF8)

    def test_missing_construction_counts_preserve_prior_summary(self, tmp_path: Path) -> None:
        criterion = write_complete_summary_measurement(tmp_path)
        sample = criterion / "delaunay-sample.json"
        manifest = criterion / "delaunay-evidence.json"
        evidence = parse_evidence(sample.read_bytes(), manifest.read_bytes())
        source = evidence.sources[0][1]
        incomplete = replace(source, context=tuple(item for item in source.context if item[0] != "delaunay.construction-metrics"))
        payload, metadata = serialize_evidence(replace(evidence, sources=(("measurement", incomplete),)))
        sample.write_bytes(payload)
        manifest.write_bytes(metadata)
        output = tmp_path / "summary.md"
        output.write_bytes(b"previous")
        assert not PerformanceSummaryGenerator(tmp_path).generate_summary(output_path=output, strict=True)
        assert output.read_bytes() == b"previous"

    @pytest.mark.parametrize("missing", ["source_sha256", "harness_sha256"])
    def test_summary_requires_both_measurement_fingerprints(self, tmp_path: Path, missing: str) -> None:
        criterion = write_complete_summary_measurement(tmp_path)
        sample = criterion / "delaunay-sample.json"
        manifest = criterion / "delaunay-evidence.json"
        evidence = parse_evidence(sample.read_bytes(), manifest.read_bytes())
        measurement = evidence.sources[0][1]
        incomplete = replace(measurement, source_sha256=None) if missing == "source_sha256" else replace(measurement, harness_sha256=None)
        payload, metadata = serialize_evidence(replace(evidence, sources=(("measurement", incomplete),)))
        sample.write_bytes(payload)
        manifest.write_bytes(metadata)
        output = tmp_path / "report.md"
        output.write_bytes(b"prior report")
        generator = PerformanceSummaryGenerator(tmp_path)
        assert not generator.generate_summary(output_path=output, strict=True)
        assert output.read_bytes() == b"prior report"
        assert generator.generate_summary(output_path=output)
        text = output.read_text(encoding=UTF8)
        assert "Measurement provenance**: unavailable" in text
        assert "Measured source SHA-256" not in text
        assert "Scientific preflight**: passed" not in text

    @pytest.mark.parametrize("manifest", ["missing", "unreadable"])
    def test_exploratory_summary_does_not_reuse_a_previous_measurement_label(self, tmp_path: Path, manifest: str) -> None:
        criterion = write_complete_summary_measurement(tmp_path)
        (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "9.9.9"\n', encoding=UTF8)
        generator = PerformanceSummaryGenerator(tmp_path)
        generator.current_date = "2026-11-01"
        output = tmp_path / "report.md"
        assert generator.generate_summary(output_path=output)
        measured = output.read_text(encoding=UTF8)
        assert "Version 0.8.3 Results (2026-10-25)" in measured
        assert "These counts describe the recorded host" in measured
        path = criterion / "delaunay-evidence.json"
        if manifest == "missing":
            path.unlink()
        else:
            path.write_text("{", encoding=UTF8)
        assert generator.generate_summary(output_path=output)
        report = output.read_text(encoding=UTF8)
        assert "Measurement provenance**: unavailable" in report
        assert "Package Version**: 9.9.9" in report.split("## Report generator environment")[1]
        assert "Unverified exploratory timings" in report
        assert "Version 9.9.9 Results" not in report
        assert "Version 0.8.3 Results" not in report
        assert "| Basic 2D | 1.0 µs | 1.0 µs | 1.0 µs |" in report
        assert "timing conclusions are withheld" in report
        assert "These counts describe the recorded host" not in report
        assert "For this run" not in report

    def test_strict_summary_rejects_redistributed_inventory(self, tmp_path: Path) -> None:
        """Moving a measurement between targets preserves every flattened ID."""
        criterion = write_complete_summary_measurement(tmp_path)
        inventory_path = criterion / benchmark_utils.MEASUREMENT_INVENTORY_FILE
        original = benchmark_utils.parse_inventory(inventory_path.read_bytes())
        ci, sphere, locate = original.suites
        altered = CriterionInventory((ci, (sphere[0], sphere[1][:-1]), (locate[0], sphere[1][-1:] + locate[1])))
        assert original.expected == altered.expected
        inventory_path.write_bytes(serialize_inventory(altered))
        manifest = criterion / "delaunay-evidence.json"
        evidence = parse_evidence((criterion / "delaunay-sample.json").read_bytes(), manifest.read_bytes())
        source = evidence.sources[0][1]
        context = dict(source.context)
        context["delaunay.inventory"] = json.dumps(json.loads(inventory_path.read_bytes()))
        altered_source = replace(source, context=tuple(context.items()))
        _, metadata = serialize_evidence(replace(evidence, sources=(("measurement", altered_source),)))
        manifest.write_bytes(metadata)
        with pytest.raises(ValueError, match="belongs to circumsphere_containment"):
            PerformanceSummaryGenerator(tmp_path)._collect_summary_evidence(require_measurement_evidence=True)
        assert PerformanceSummaryGenerator(tmp_path)._collect_summary_evidence().retained is None

    def test_manifest_repeated_ids_must_agree(self) -> None:
        parse = benchmark_utils._parse_ci_performance_manifest_ids
        line = "api_benchmark benchmark_ids=validation/measured"
        assert parse(f"{line} benchmark_ids=validation/measured") == {"validation/measured"}
        with pytest.raises(ValueError, match="conflicting benchmark_ids"):
            parse(f"{line} benchmark_ids=validation/omitted")

    def test_strict_fresh_summary_rejects_incompatible_profile_before_measurement(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        output = tmp_path / "reports" / "summary.md"
        with patch.object(benchmark_utils, "run_release_signal_measurement_plan") as measure:
            assert not PerformanceSummaryGenerator(tmp_path).generate_summary(output_path=output, run_benchmarks=True, strict=True, cargo_profile="dev")
        measure.assert_not_called()
        assert not output.parent.exists()
        assert "expected Cargo profile 'perf'" in capsys.readouterr().err

    @pytest.mark.parametrize("profile", ["release", None])
    def test_strict_summary_requires_perf_profile(self, tmp_path: Path, profile: str | None, capsys: pytest.CaptureFixture[str]) -> None:
        write_complete_summary_measurement(tmp_path, cargo_profile=profile)
        output = tmp_path / "summary.md"
        output.write_bytes(b"previous")
        assert not PerformanceSummaryGenerator(tmp_path).generate_summary(output_path=output, strict=True)
        assert output.read_bytes() == b"previous"
        assert "expected Cargo profile 'perf'" in capsys.readouterr().err

    def test_exploratory_manifest_read_error_preserves_summary(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        target = tmp_path / "target"
        write_named_estimate(target, ("validation", "old"), "new", 1_000.0, stat="mean")
        generator = PerformanceSummaryGenerator(tmp_path)
        manifest = benchmark_utils._ci_performance_manifest_ids_path(target / "criterion")
        assert [row.benchmark_id for row in generator._parse_ci_performance_suite_results()] == ["validation/old"]
        manifest.write_text("validation/current\n", encoding=UTF8)
        assert not generator._parse_ci_performance_suite_results()
        output = tmp_path / "summary.md"
        output.write_bytes(b"previous")
        read = Path.read_text

        def read_manifest(path: Path, *, encoding: str) -> str:
            if path == manifest:
                message = "inventory denied"
                raise PermissionError(message)
            return read(path, encoding=encoding)

        with patch.object(Path, "read_text", read_manifest):
            assert not generator.generate_summary(output_path=output)
        assert output.read_bytes() == b"previous"
        error = capsys.readouterr().err
        assert str(manifest) in error
        assert "inventory denied" in error

    def test_strict_summary_is_repeatable_without_sampling_or_relabeling(self, tmp_path: Path) -> None:
        """Re-rendering uses the measured date, version, source and host, not today's environment."""
        write_complete_summary_measurement(tmp_path)
        (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "9.9.9"\n', encoding=UTF8)
        generator = PerformanceSummaryGenerator(tmp_path)
        output = tmp_path / "summary.md"
        with (
            patch("benchmark_utils.run_release_signal_measurement_plan") as run_plan,
            patch("benchmark_utils.capture_host") as capture_render_host,
            patch("benchmark_utils.resolve_revision") as render_commit,
            patch("benchmark_utils.datetime", wraps=datetime) as clock,
        ):
            clock.now.side_effect = AssertionError("strict rendering must not use wall-clock time")
            assert generator.generate_summary(output_path=output, strict=True)
            first = output.read_bytes()
            assert generator.generate_summary(output_path=output, strict=True)
            assert output.read_bytes() == first
            run_plan.assert_not_called()
            capture_render_host.assert_not_called()
            render_commit.assert_not_called()
        content = first.decode()
        assert "2026-10-25 10:00:00 UTC" in content
        assert "Package Version**: 0.8.3" in content
        assert "Measured CPU" in content
        assert "Measured OS" in content
        assert "9.9.9" not in content

    @pytest.mark.parametrize("mutation", ["changed-means", "removed-new"])
    @pytest.mark.parametrize("sample_name", ["last", "validation"])
    def test_strict_summary_uses_retained_named_sample(self, tmp_path: Path, mutation: str, sample_name: str) -> None:
        """Unbound new observations cannot change rows or coverage attributed to a saved run."""
        criterion = write_complete_summary_measurement(tmp_path, sample_name=sample_name)
        named_directories = [path.parent for path in criterion.glob(f"**/{sample_name}/estimates.json")]
        for directory in named_directories:
            shutil.copytree(directory, directory.with_name("new"))
            if sample_name == "validation":
                shutil.copytree(directory, directory.with_name("last"))
        generator = PerformanceSummaryGenerator(tmp_path)
        output = tmp_path / "summary.md"
        assert generator.generate_summary(output_path=output, strict=True)
        original = output.read_bytes()

        for directory in named_directories:
            new = directory.with_name("new")
            if mutation == "removed-new":
                shutil.rmtree(new)
            else:
                estimates_path = new / "estimates.json"
                estimates = json.loads(estimates_path.read_bytes())
                estimates["mean"]["point_estimate"] = 2_000_000.0
                estimates["mean"]["confidence_interval"]["lower_bound"] = 1_800_000.0
                estimates["mean"]["confidence_interval"]["upper_bound"] = 2_200_000.0
                estimates_path.write_text(json.dumps(estimates), encoding=UTF8)

        evidence, means = benchmark_utils._load_fresh_measurement(criterion)
        assert evidence.payload
        assert means.statistic == "mean"
        assert means.estimates
        assert generator.generate_summary(output_path=output, strict=True)
        assert output.read_bytes() == original
        assert b"10v/17s" in original
        assert generator.generate_summary(output_path=output)
        assert output.read_bytes() == original
        selected = named_directories[0] / "sample.json"
        selected.write_bytes(selected.read_bytes() + b" ")
        assert not generator.generate_summary(output_path=output, strict=True)
        assert output.read_bytes() == original

    @pytest.mark.parametrize("damage", ["short-manifest", "missing-metrics", "wrong-count", "wrong-input"])
    def test_strict_summary_rejects_conflicting_sidecars(self, tmp_path: Path, damage: str) -> None:
        criterion = write_complete_summary_measurement(tmp_path)
        output = tmp_path / "summary.md"
        output.write_bytes(b"prior report")
        if damage == "short-manifest":
            benchmark_utils._ci_performance_manifest_ids_path(criterion).write_text("validation/fixture\n", encoding=UTF8)
        elif damage == "missing-metrics":
            benchmark_utils._ci_performance_metrics_path(criterion).unlink()
        else:
            counts = {"vertices": 11, "simplices": 17} if damage == "wrong-input" else {"vertices": 10, "simplices": 19}
            benchmark_utils._ci_performance_metrics_path(criterion).write_text(json.dumps({"tds_new_2d/tds_new/10": counts}), encoding=UTF8)
            if damage == "wrong-input":
                with pytest.raises(ValueError, match="input vertex counts"):
                    benchmark_utils._load_fresh_measurement(criterion)
        assert not PerformanceSummaryGenerator(tmp_path).generate_summary(output_path=output, strict=True)
        assert output.read_bytes() == b"prior report"

    @pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
    @pytest.mark.parametrize("filename", ["summary.md", "summary-Ω.md"])
    def test_summary_publication_survives_legacy_terminal_encoding(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str, filename: str) -> None:
        """A completed report stays successful and byte-identical when status text needs escaping."""
        write_complete_summary_measurement(tmp_path)
        generator = PerformanceSummaryGenerator(tmp_path)
        reference = tmp_path / "reference.md"
        assert generator.generate_summary(output_path=reference, strict=True)
        output = tmp_path / filename
        stdout, stderr = io.BytesIO(), io.BytesIO()
        out = io.TextIOWrapper(stdout, encoding=encoding, errors="strict")
        err = io.TextIOWrapper(stderr, encoding=encoding, errors="strict")
        with monkeypatch.context() as streams, patch("benchmark_utils._write_text_atomic", wraps=benchmark_utils._write_text_atomic) as publish:
            streams.setattr(sys, "stdout", out)
            streams.setattr(sys, "stderr", err)
            assert generator.generate_summary(output_path=output, strict=True)
            out.flush()
            err.flush()
        publish.assert_called_once()
        assert output.read_bytes() == reference.read_bytes()
        assert str(output).encode(encoding, errors="backslashreplace") in stdout.getvalue()
        assert b"Generated performance summary" in stdout.getvalue()
        assert stderr.getvalue() == b""

    @pytest.mark.parametrize("strict", [False, True])
    def test_cli_preserves_summary_status_at_pipe_shutdown(self, tmp_path: Path, *, strict: bool) -> None:
        """A deferred pipe error at interpreter shutdown must preserve the real CLI exit code."""
        (tmp_path / "Cargo.toml").write_text('[package]\nname = "delaunay"\nversion = "1.2.3"\n', encoding=UTF8)
        output = tmp_path / "report.md"
        output.write_bytes(b"previous report")
        # Close the reader before starting the command, without a shell or a timing race.
        script = """
import os
import sys
from benchmark_utils import main

stream = sys.stderr if "--strict" in sys.argv else sys.stdout
reader, writer = os.pipe()
os.close(reader)
os.dup2(writer, stream.fileno())
os.close(writer)
main()
"""
        result = run_safe_command(
            sys.executable,
            ["-c", script, "generate-summary", "--output", str(output), *(["--strict"] if strict else [])],
            cwd=tmp_path,
            env=os.environ | {"PYTHONPATH": str(Path(benchmark_utils.__file__).parent), "PYTHONUNBUFFERED": ""},
            timeout=30,
            check=False,
        )
        if strict:
            assert output.read_bytes() == b"previous report"
            assert result.returncode == 1
        else:
            assert output.read_text(encoding=UTF8).startswith("# Delaunay Library Performance Results")
            assert result.returncode == 0, result.stderr

    def test_summary_reports_to_a_text_writer_without_encoding(self, tmp_path: Path) -> None:
        """A redirected text writer only needs to accept the status text."""
        output = tmp_path / "summary.md"
        writer = Mock(spec=["write", "flush"])
        with patch("sys.stdout", writer):
            assert PerformanceSummaryGenerator(tmp_path).generate_summary(output_path=output)
        assert output.read_text(encoding=UTF8).startswith("# Delaunay Library Performance Results")
        writer.write.assert_any_call(f"📊 Generated performance summary: {output}")

    @pytest.mark.parametrize("status", ["closed", "absent", "broken-pipe"])
    def test_summary_success_survives_unavailable_stdout(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str) -> None:
        """A failed status message cannot undo or misreport the published summary."""
        write_complete_summary_measurement(tmp_path)
        generator = PerformanceSummaryGenerator(tmp_path)
        reference = tmp_path / "reference.md"
        assert generator.generate_summary(output_path=reference, strict=True)
        output = tmp_path / "summary.md"
        with monkeypatch.context() as streams:
            stream = io.StringIO()
            if status == "closed":
                stream.close()
            elif status == "broken-pipe":
                streams.setattr(stream, "write", Mock(side_effect=BrokenPipeError))
            streams.setattr(sys, "stdout", None if status == "absent" else stream)
            success = generator.generate_summary(output_path=output, strict=True)
        assert output.read_bytes() == reference.read_bytes()
        assert success

    @pytest.mark.parametrize("encoding", ["ascii", "cp1252"])
    def test_summary_failure_preserves_report_under_legacy_terminal_encoding(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str) -> None:
        """A genuine malformed-observation failure keeps old bytes and usable diagnostics."""
        criterion = write_complete_summary_measurement(tmp_path)
        (criterion / "2d_insphere/new/estimates.json").write_text("{ invalid json", encoding=UTF8)
        with pytest.raises(ValueError, match="invalid Criterion estimates") as malformed:
            benchmark_utils._load_fresh_measurement(criterion)
        output = tmp_path / "summary-Ω.md"
        output.write_bytes(b"previous report\r\n")
        generator = PerformanceSummaryGenerator(tmp_path)
        stderr = io.BytesIO()
        err = io.TextIOWrapper(stderr, encoding=encoding, errors="strict")
        with monkeypatch.context() as streams, patch("benchmark_utils._write_text_atomic", wraps=benchmark_utils._write_text_atomic) as publish:
            streams.setattr(sys, "stderr", err)
            assert not generator.generate_summary(output_path=output, strict=True)
            err.flush()
        publish.assert_not_called()
        assert output.read_bytes() == b"previous report\r\n"
        assert str(malformed.value).encode(encoding, errors="backslashreplace") in stderr.getvalue()
        assert list(tmp_path.glob(".summary*.tmp")) == []

    def test_strict_summary_rejects_a_superseded_plan_without_resampling(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """Valid raw evidence for another plan cannot silently certify this release contract."""
        criterion = write_complete_summary_measurement(tmp_path)
        evidence, _ = benchmark_utils._load_fresh_measurement(criterion)
        measurement = evidence.sources[0][1]
        context = dict(measurement.context)
        inventory = benchmark_utils.parse_inventory(context["delaunay.inventory"].encode())
        inventory = replace(inventory, suites=(*inventory.suites[:-1], ("realization_validation", inventory.suites[-1][1])))
        inventory_payload = serialize_inventory(inventory)
        (criterion / benchmark_utils.MEASUREMENT_INVENTORY_FILE).write_bytes(inventory_payload)
        context["delaunay.inventory"] = json.dumps(json.loads(inventory_payload))
        measurement = replace(measurement, context=tuple(context.items()))
        evidence = replace(evidence, sources=(("measurement", measurement),))
        payload, manifest = serialize_evidence(evidence)
        (criterion / "delaunay-sample.json").write_bytes(payload)
        (criterion / "delaunay-evidence.json").write_bytes(manifest)
        assert benchmark_utils._load_fresh_measurement(criterion)[0] == evidence
        output = tmp_path / "summary.md"
        output.write_bytes(b"previous report\n")
        with patch("benchmark_utils.run_release_signal_measurement_plan") as run_plan:
            assert not PerformanceSummaryGenerator(tmp_path).generate_summary(output_path=output, strict=True)
            run_plan.assert_not_called()
        assert output.read_bytes() == b"previous report\n"
        assert "different benchmark plan" in capsys.readouterr().err

        assert PerformanceSummaryGenerator(tmp_path).generate_summary(output_path=output)
        report = output.read_text(encoding=UTF8)
        assert "Unverified exploratory timings" in report
        assert "Scientific preflight**: passed" not in report
        assert "| complete |" not in report
        assert "| unverified |" in report

    @patch("benchmark_utils.run_release_signal_measurement_plan")
    def test_generate_summary_with_benchmarks(self, mock_run_plan: MagicMock) -> None:
        """Test generating summary with fresh benchmark run."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)
            mock_run_plan.side_effect = measure_summary_fixture

            output_file = Path(temp_dir) / "test_summary.md"

            success = generator.generate_summary(output_path=output_file, run_benchmarks=True)

            assert success is True
            mock_run_plan.assert_called_once_with(
                project_root,
                cargo_profile=BENCHMARK_BUILD_FLAVOR,
                bench_timeout=1800,
            )
            assert "Package Version**: 0.8.3" in output_file.read_text(encoding=UTF8)

    @patch("benchmark_utils.run_release_signal_measurement_plan")
    def test_generate_summary_passes_cargo_profile_to_benchmarks(self, mock_run_plan: MagicMock) -> None:
        """Test generating a summary with fresh benchmarks under a specific Cargo profile."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)
            requested_profile = "release"
            mock_run_plan.side_effect = measure_summary_fixture

            output_file = Path(temp_dir) / "test_summary.md"

            success = generator.generate_summary(output_path=output_file, run_benchmarks=True, cargo_profile=requested_profile)

            assert success is True
            mock_run_plan.assert_called_once_with(
                project_root,
                cargo_profile=requested_profile,
                bench_timeout=1800,
            )
            assert f"Measured Cargo profile**: {requested_profile}" in output_file.read_text(encoding=UTF8)

    @pytest.mark.parametrize("strict", [False, True])
    def test_generate_summary_fresh_benchmark_failure_preserves_previous_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], strict: bool
    ) -> None:
        """The ordinary CLI retains the real saved-sample repair hint and prior output."""
        output = tmp_path / "summary.md"
        if not strict:
            output.write_text("previous report\n", encoding=UTF8)
        saved_sample = tmp_path / "target" / "criterion" / "fixture" / "last"
        saved_sample.mkdir(parents=True)
        estimates = saved_sample / "estimates.json"
        estimates.write_text("{ invalid json", encoding=UTF8)
        measure = Mock(side_effect=AssertionError("invalid saved samples must stop native measurement"))
        monkeypatch.setattr(benchmark_utils, "_measure_suite_into", measure)
        args = create_argument_parser().parse_args(
            ["generate-summary", "--run-benchmarks", "--output", str(output), *(["--strict"] if strict else [])],
        )
        assert not args.verbose

        with pytest.raises(SystemExit) as failure:
            execute_command(args, tmp_path)

        assert failure.value.code == 1
        measure.assert_not_called()
        assert estimates.read_text(encoding=UTF8) == "{ invalid json"
        if strict:
            assert not output.exists()
        else:
            assert output.read_text(encoding=UTF8) == "previous report\n"
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Fresh benchmark run failed" in captured.err
        assert f"Remove or repair saved sample {saved_sample.resolve()} before measuring" in captured.err
        assert "Traceback" not in captured.err

    def test_generate_summary_strict_rejects_structural_fallback_provenance(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Strict generation rejects fallback based on provenance, not rendered prose."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)
            output_file = Path(temp_dir) / "test_summary.md"

            success = generator.generate_summary(output_path=output_file, strict=True)

            assert success is False
            assert not output_file.exists()
            captured = capsys.readouterr()
            assert "circumsphere evidence uses reference fallback timings" in captured.err

    def test_generate_summary_strict_accepts_existing_release_workflow_results(self) -> None:
        """Complete prior Criterion evidence is sufficient; accuracy stdout is optional."""

        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)
            write_complete_summary_measurement(project_root)
            output_file = Path(temp_dir) / "test_summary.md"
            success = generator.generate_summary(
                output_path=output_file,
                run_benchmarks=False,
                strict=True,
            )

            assert success is True
            content = output_file.read_text(encoding=UTF8)
            assert "Reference fallback timings" not in content
            assert "section is incomplete" not in content
            assert "Scientific preflight**: passed; complete raw Criterion evidence verified" in content
            assert f"Measured base commit**: {'a' * 40}" in content
            assert "Measured Cargo profile**: perf" in content

    @pytest.mark.parametrize("mode", ["strict", "fresh"])
    @pytest.mark.parametrize("existing_output", [False, True])
    def test_generate_summary_requires_retained_measurement_before_replacing_output(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        mode: str,
        existing_output: bool,
    ) -> None:
        """Complete timings without their retained manifest cannot replace a report."""
        criterion = write_complete_summary_measurement(tmp_path)
        (criterion / "delaunay-evidence.json").unlink()
        raw_files = {path.relative_to(criterion): path.read_bytes() for path in criterion.rglob("*") if path.is_file()}
        output = tmp_path / "summary.md"
        prior = b"previous report\r\n"
        if existing_output:
            output.write_bytes(prior)
        generator = PerformanceSummaryGenerator(tmp_path)
        assert benchmark_utils.MISSING_MEASUREMENT in generator._collect_summary_evidence().validation_errors()
        with patch("benchmark_utils.run_release_signal_measurement_plan", return_value={}) as run_plan:
            success = generator.generate_summary(output_path=output, strict=mode == "strict", run_benchmarks=mode == "fresh")

        assert success is False
        assert run_plan.call_count == int(mode == "fresh")
        assert (output.read_bytes() if output.exists() else None) == (prior if existing_output else None)
        assert {path.relative_to(criterion): path.read_bytes() for path in criterion.rglob("*") if path.is_file()} == raw_files
        assert list(tmp_path.glob(".summary.md.*.tmp")) == []
        captured = capsys.readouterr()
        assert "requires retained measurement evidence (delaunay-evidence.json)" in captured.err
        assert "Generated performance summary" not in captured.out
        assert "Traceback" not in captured.err

    def test_release_signal_report_coverage_is_derived_from_every_planned_section(self, tmp_path: Path) -> None:
        """Every executable target should own exactly one visible report-coverage row."""
        generator = PerformanceSummaryGenerator(tmp_path)
        write_complete_release_signal_coverage(tmp_path)

        sections = generator._collect_release_signal_section_evidence()
        rendered = "\n".join(generator._release_signal_coverage_section(sections, verified=False))

        assert tuple((section.target, section.report_section) for section in sections) == tuple(
            (measurement.target, measurement.report_section) for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN
        )
        assert all(section.is_complete for section in sections)
        for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN:
            assert f"| `{measurement.target}` | {measurement.report_section} |" in rendered

    @pytest.mark.parametrize(
        ("target", "path_parts", "full_id", "group_id"),
        [
            ("circumsphere_containment", ("random_insphere_1000_queries",), "random/insphere_1000_queries", "random/insphere_1000_queries"),
            ("circumsphere_containment", ("3d_insphere",), "3d/insphere", "3d/insphere"),
            ("circumsphere_containment", ("circumcenter_solve_path", "regular_lu_3d"), "circumcenter/solve_path/regular_lu_3d", "circumcenter/solve_path"),
            (
                "locate",
                ("locate_no_hint_2d", "locate", "vertices_500_simplices_983"),
                "locate/no_hint/2d/locate/vertices_500_simplices_983",
                "locate/no_hint/2d",
            ),
        ],
    )
    def test_release_signal_coverage_uses_canonical_metadata_ids(
        self,
        tmp_path: Path,
        target: str,
        path_parts: tuple[str, ...],
        full_id: str,
        group_id: str,
    ) -> None:
        """Criterion's escaped disk paths must not hide measured release groups."""
        write_named_estimate(tmp_path / "target", path_parts, "new", 1_000.0, stat="mean", full_id=full_id, group_id=group_id)
        sections = PerformanceSummaryGenerator(tmp_path)._collect_release_signal_section_evidence()
        section = next(section for section in sections if section.target == target)

        assert section.result_ids == (full_id,)
        assert full_id.split("/", maxsplit=1)[0] not in section.missing_group_prefixes

    @pytest.mark.parametrize("sample", ["new", "base"])
    def test_exploratory_summary_excludes_manual_topology_diagnostics(self, tmp_path: Path, sample: str) -> None:
        """A manual is_valid_topology timing cannot satisfy the public validation group."""
        target = tmp_path / "target"
        manual = "validation/3D/1000v/validate_topology"
        public = "validation/validate_3d/100"
        write_named_estimate(target, ("manual",), sample, 2_000.0, stat="mean", full_id=manual, group_id="validation/3D/1000v")
        generator = PerformanceSummaryGenerator(tmp_path)
        evidence = generator._collect_summary_evidence()
        section = next(section for section in evidence.release_signal_sections if section.target == "ci_performance_suite")
        assert not evidence.ci_performance.results
        assert section.result_ids == ()
        assert "validation" in section.missing_group_prefixes

        write_named_estimate(target, ("public",), sample, 1_000.0, stat="mean", full_id=public, group_id="validation")
        evidence = generator._collect_summary_evidence()
        section = next(section for section in evidence.release_signal_sections if section.target == "ci_performance_suite")
        assert [row.benchmark_id for row in evidence.ci_performance.results] == [public]
        assert section.result_ids == (public,)
        assert "validation" not in section.missing_group_prefixes

    def test_release_signal_coverage_requires_identity_metadata(self, tmp_path: Path) -> None:
        """A plausible directory name cannot substitute for missing benchmark identity."""
        write_estimate(tmp_path / "target", ("validation", "validate_2d"), 1_000.0)
        (tmp_path / "target/criterion/validation/validate_2d/base/benchmark.json").unlink()

        sections = PerformanceSummaryGenerator(tmp_path)._collect_release_signal_section_evidence()
        section = next(section for section in sections if section.target == "ci_performance_suite")
        assert section.result_ids == ()
        assert "validation" in section.missing_group_prefixes
        assert not section.is_complete

    @pytest.mark.parametrize("sample", ["base", "new"])
    @pytest.mark.parametrize("metadata", [None, "{", "[]", '{"full_id":"","group_id":"obsolete"}', '{"full_id":"standalone","group_id":"standalone"}'])
    def test_release_signal_coverage_skips_unusable_metadata(self, tmp_path: Path, sample: str, metadata: str | None) -> None:
        """Unusable cached samples must not hide valid measured report groups."""
        write_complete_release_signal_coverage(tmp_path)
        write_named_estimate(tmp_path / "target", ("obsolete", "fixture"), sample, 1_000.0, stat="mean")
        criterion_dir = tmp_path / "target/criterion"
        metadata_path = criterion_dir / "obsolete/fixture" / sample / "benchmark.json"
        if metadata is None:
            metadata_path.unlink()
        else:
            metadata_path.write_text(metadata, encoding=UTF8)

        sections = PerformanceSummaryGenerator(tmp_path)._collect_release_signal_section_evidence()
        assert all(section.is_complete for section in sections)
        assert "obsolete/fixture" not in benchmark_utils._exploratory_means(criterion_dir).coverage_ids
        # Comparison and artifact consumers retain the strict default.
        with pytest.raises((OSError, TypeError, ValueError)):
            benchmark_utils._criterion_estimates_by_id(criterion_dir, sample)

    def test_release_signal_result_ids_preserve_samples_and_sorting(self, tmp_path: Path) -> None:
        """Collect valid base/new IDs once, with new estimates taking precedence."""
        write_named_estimate(tmp_path, ("validation", "z_base"), "base", 1_000.0, stat="mean")
        write_named_estimate(tmp_path, ("validation", "a_new"), "new", 1_000.0, stat="mean")
        write_named_estimate(tmp_path, ("validation", "shared"), "base", 1_000.0, stat="mean")
        write_named_estimate(tmp_path, ("validation", "shared"), "new", 2_000.0, stat="mean")
        write_named_estimate(tmp_path, ("validation", "invalid_new"), "base", 1_000.0, stat="mean")
        write_named_estimate(tmp_path, ("validation", "invalid_new"), "new", -1.0, stat="mean")

        assert benchmark_utils._exploratory_means(tmp_path / "criterion").coverage_ids == (
            "validation/a_new",
            "validation/shared",
            "validation/z_base",
        )

    def test_release_signal_coverage_still_rejects_duplicate_ids(self, tmp_path: Path) -> None:
        """Skipping unreadable metadata must not hide ambiguous valid identities."""
        for directory in ("first", "second"):
            write_named_estimate(tmp_path, (directory,), "new", 1_000.0, stat="mean", full_id="validation/duplicate", group_id="validation")

        with pytest.raises(ValueError, match="duplicate Criterion full_id"):
            benchmark_utils._exploratory_means(tmp_path / "criterion")

    def test_generate_summary_strict_rejects_missing_planned_report_section(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """A planned target without Criterion groups must block strict publication."""
        generator = PerformanceSummaryGenerator(tmp_path)
        for measurement in benchmark_utils.RELEASE_SIGNAL_MEASUREMENT_PLAN[:-1]:
            for prefix in measurement.required_group_prefixes:
                group = f"{prefix}fixture" if prefix.endswith("_") else prefix
                write_estimate(tmp_path / "target", (group, "fixture"), 1_000.0)

        with (
            patch.object(generator, "_parse_ci_performance_suite_results", return_value=complete_ci_performance_results()),
            patch.object(generator, "_parse_circumsphere_benchmark_results", return_value=complete_circumsphere_results()),
        ):
            success = generator.generate_summary(output_path=tmp_path / "summary.md", strict=True)

        assert success is False
        assert not (tmp_path / "summary.md").exists()
        captured = capsys.readouterr()
        assert "locate report section 'Point location' is incomplete" in captured.err

    def test_generate_summary_strict_rejects_missing_circumsphere_results(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Test that strict summary generation fails when circumsphere results are absent."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)
            output_file = Path(temp_dir) / "test_summary.md"

            with (
                patch.object(generator, "_parse_ci_performance_suite_results", return_value=complete_ci_performance_results()),
                patch.object(generator, "_parse_circumsphere_benchmark_results", return_value=[]),
            ):
                success = generator.generate_summary(output_path=output_file, strict=True)

            assert success is False
            assert not output_file.exists()
            captured = capsys.readouterr()
            assert "circumsphere evidence uses reference fallback timings" in captured.err

    def test_generate_summary_strict_rejects_partial_circumsphere_estimates(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """One missing method estimate makes the fixed circumsphere contract incomplete."""
        generator = PerformanceSummaryGenerator(tmp_path)
        circumsphere_results = complete_circumsphere_results()
        first_case = circumsphere_results[0]
        first_case.methods.pop("insphere")
        output_file = tmp_path / "summary.md"
        output_file.write_text("previous report\n", encoding=UTF8)

        with (
            patch.object(generator, "_parse_ci_performance_suite_results", return_value=complete_ci_performance_results()),
            patch.object(generator, "_parse_circumsphere_benchmark_results", return_value=circumsphere_results),
        ):
            success = generator.generate_summary(output_path=output_file, strict=True)

        assert success is False
        assert output_file.read_text(encoding=UTF8) == "previous report\n"
        captured = capsys.readouterr()
        assert "circumsphere Criterion evidence is incomplete" in captured.err
        assert "2d_insphere" in captured.err

    def test_generate_summary_strict_rejects_manifest_result_with_malformed_estimate(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """The runtime manifest makes a skipped malformed CI estimate an explicit gap."""
        generator = PerformanceSummaryGenerator(tmp_path)
        write_complete_release_signal_coverage(tmp_path)
        estimates_dir = generator.circumsphere_results_dir / "validation" / "malformed" / "20" / "base"
        estimates_dir.mkdir(parents=True)
        (estimates_dir / "estimates.json").write_text("{ invalid json", encoding=UTF8)
        manifest_path = tmp_path / "target" / "criterion" / _CI_PERFORMANCE_SUITE_MANIFEST_IDS_FILE
        manifest_path.write_text("validation/malformed/20\n", encoding=UTF8)
        output_file = tmp_path / "summary.md"

        with patch.object(generator, "_parse_circumsphere_benchmark_results", return_value=complete_circumsphere_results()):
            success = generator.generate_summary(output_path=output_file, strict=True)

        assert success is False
        assert not output_file.exists()
        captured = capsys.readouterr()
        assert "runtime-manifest" in captured.err
        assert "validation/malformed/20" in captured.err

    def test_generate_summary_atomic_replace_failure_preserves_previous_report(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """A final replacement failure leaves the previous tracked report byte-identical."""
        generator = PerformanceSummaryGenerator(tmp_path)
        write_complete_summary_measurement(tmp_path)
        output_file = tmp_path / "summary.md"
        previous_report = b"previous report\r\n"
        output_file.write_bytes(previous_report)

        with patch.object(Path, "replace", side_effect=OSError("injected replace failure")) as replace_file:
            success = generator.generate_summary(output_path=output_file, strict=True)

        assert success is False
        replace_file.assert_called_once_with(output_file.resolve())
        assert output_file.read_bytes() == previous_report
        assert list(tmp_path.glob(".summary.md.*.tmp")) == []
        captured = capsys.readouterr()
        assert "injected replace failure" in captured.err

    def test_generate_summary_exception_handling(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Test exception handling in generate_summary."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            output_file = Path(temp_dir) / "readonly" / "summary.md"
            with patch("benchmark_utils._write_text_atomic", side_effect=OSError("permission denied")):
                success = generator.generate_summary(output_path=output_file)

            assert success is False

            # Check error was printed (looking for the error message)
            captured = capsys.readouterr()
            assert "Failed to generate performance summary" in captured.err

    def test_get_static_content(self) -> None:
        """Test getting static content sections."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            lines = generator._get_static_sections()
            content = "\n".join(lines)

            assert "## Historical Version Comparison" not in content
            assert "## Implementation Notes" not in content
            assert "### Method Disagreements" not in content
            assert "## Benchmark Structure" in content

    @pytest.mark.parametrize("fastest", ["insphere", "insphere_distance", "insphere_lifted"])
    def test_get_implementation_notes(self, tmp_path: Path, fastest: str) -> None:
        """Conclusions follow the same evidence as the tables, including ties."""
        generator = PerformanceSummaryGenerator(tmp_path)
        cases = complete_circumsphere_results()
        for case in cases:
            for name, performance in case.methods.items():
                performance.time_ns = 10.0 if name == fastest else 20.0
        # A tie must credit both methods rather than depend on dictionary order.
        tied = next(name for name in cases[0].methods if name != fastest)
        cases[0].methods[tied].time_ns = 10.0
        evidence = benchmark_utils.CircumsphereSummaryEvidence(tuple(cases), "criterion", ())
        notes = "\n".join(generator._get_implementation_notes(evidence))
        tables = "\n".join(generator._get_circumsphere_performance_results(evidence))

        for dimension in ("2D", "3D", "4D", "5D"):
            counts = {name: 3 if name == fastest else 0 for name in cases[0].methods}
            if dimension == cases[0].dimension:
                counts[tied] += 1
            assert f"| {dimension} | 3 | {counts['insphere']} | {counts['insphere_distance']} | {counts['insphere_lifted']} |" in notes
        assert "Lowest mean" in tables
        assert "**" + ", ".join(sorted((fastest, tied))) + "**" in tables
        assert "statistical significance" in notes
        assert "tolerance" in notes
        assert "filtered-exact" in notes
        assert all(len(line) <= 160 for line in notes.splitlines())

    @pytest.mark.parametrize(("provenance", "missing"), [("reference-fallback", ()), ("criterion", ("missing/result",))])
    def test_implementation_notes_withhold_incomplete_conclusions(
        self, provenance: Literal["criterion", "reference-fallback"], missing: tuple[str, ...]
    ) -> None:
        """Fallback and partial results cannot support measured conclusions."""
        evidence = benchmark_utils.CircumsphereSummaryEvidence(tuple(complete_circumsphere_results()), provenance, missing)
        content = "\n".join(PerformanceSummaryGenerator._get_implementation_notes(evidence))
        assert "Complete measured predicate evidence is unavailable" in content
        assert "| 2D |" not in content

    def test_empty_benchmark_results_edge_case(self) -> None:
        """Test handling of empty benchmark results (edge case)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            # Parsing stays honest; fallback is added only by the evidence collector.
            results = generator._parse_circumsphere_benchmark_results()
            assert results == []
            evidence = generator._collect_circumsphere_summary_evidence()
            assert evidence.provenance == "reference-fallback"
            assert evidence.test_cases

    def test_malformed_estimates_json_edge_case(self) -> None:
        """Test handling of malformed estimates.json files (edge case)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)

            write_named_estimate(project_root / "target", ("2d_insphere",), "base", 1_000.0, stat="mean", full_id="2d/insphere")
            generator = PerformanceSummaryGenerator(project_root)
            valid_results = generator._parse_circumsphere_benchmark_results()
            assert len(valid_results) == 1
            assert valid_results[0].methods["insphere"].time_ns == pytest.approx(1_000.0)
            assert generator._collect_circumsphere_summary_evidence().provenance == "exploratory"

            estimates_file = project_root / "target" / "criterion" / "2d_insphere" / "base" / "estimates.json"
            estimates_file.write_text("{ invalid json", encoding=UTF8)

            # Malformed raw evidence must not be returned as measured rows.
            results = generator._parse_circumsphere_benchmark_results()
            assert results == []
            assert generator._collect_circumsphere_summary_evidence().provenance == "reference-fallback"

    def test_missing_git_info_edge_case(self) -> None:
        """Test handling when git information is not available (edge case)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            output_file = Path(temp_dir) / "test_output.md"

            with (
                patch("benchmark_utils.run_git_command") as mock_git,
                patch("benchmark_utils.resolve_revision") as mock_commit,
            ):
                mock_git.side_effect = RuntimeError("Git not available")
                mock_commit.side_effect = RuntimeError("Git not available")

                generator = PerformanceSummaryGenerator(project_root)
                success = generator.generate_summary(output_file)

                # Should still succeed
                assert success

                content = output_file.read_text(encoding=UTF8)
                assert "Reference fallback timings are shown below" in content

                # Note: The baseline file parsing extracts metadata, not performance data
                # Performance data "1000 Points (3D)" would come from benchmark parsing,
                # not baseline parsing. The important test is that the fallback file is read.

    def test_dimension_sorting_numeric_order(self) -> None:
        """Test that dimensions are sorted numerically, not lexically."""
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            generator = PerformanceSummaryGenerator(project_root)

            # Create test cases with dimensions that would sort wrong lexically
            test_cases = [
                CircumsphereTestCase("Test10", "10D", {"insphere": CircumspherePerformanceData("insphere", 1000)}),
                CircumsphereTestCase("Test2", "2D", {"insphere": CircumspherePerformanceData("insphere", 1000)}),
                CircumsphereTestCase("Test3", "3D", {"insphere": CircumspherePerformanceData("insphere", 1000)}),
                CircumsphereTestCase("Test1", "1D", {"insphere": CircumspherePerformanceData("insphere", 1000)}),
                CircumsphereTestCase("Test9", "9D", {"insphere": CircumspherePerformanceData("insphere", 1000)}),
            ]

            # Patch the generator to use our test cases instead of parsing from files
            with patch.object(generator, "_parse_circumsphere_benchmark_results", return_value=test_cases):
                # Generate the circumsphere performance results section
                result_lines = generator._get_circumsphere_performance_results()
                content = "\n".join(result_lines)

                # Find the order of dimension headers in the generated content

                dimension_headers = re.findall(r"#### Single Query Performance \((\d+D)\)", content)

                # Verify that dimensions appear in numeric order: 1D, 2D, 3D, 9D, 10D
                expected_order = ["1D", "2D", "3D", "9D", "10D"]
                assert dimension_headers == expected_order, f"Expected {expected_order}, got {dimension_headers}"

                # Also verify that each dimension's test case appears in the content
                assert "Test1" in content  # 1D test case
                assert "Test2" in content  # 2D test case
                assert "Test3" in content  # 3D test case
                assert "Test9" in content  # 9D test case
                assert "Test10" in content  # 10D test case
