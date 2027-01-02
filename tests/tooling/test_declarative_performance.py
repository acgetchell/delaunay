"""Consumer policy over the installed complete-acquisition contract.

Tiny native Python fixtures exercise workflow correctness, never performance.
Git revisions are modeled. The profile status test uses disposable repositories.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
import tomli_w
from research_repo_tools import (
    candidate_handoff,
    candidate_reuse,
    common_measurement,
    dependency_provenance,
    git_inspect,
    measurement,
    performance_release,
    release_backup,
    release_evidence,
    release_interfaces,
    release_publishing,
    release_validation,
    release_workflow,
    source_exports,
)
from research_repo_tools.cli import main
from research_repo_tools.common_measurement import CompleteMeasurementPlan, DiscoveryPolicy, measure_prepared_pair, parse_plan, validate_run_policy
from research_repo_tools.complete_runs import PerCaseCounts, ratio_incompatibilities, render_run
from research_repo_tools.config import load as load_config
from research_repo_tools.evidence import deterministic_json, load_evidence, publish_evidence
from research_repo_tools.files import replace_many
from research_repo_tools.host_metadata import HostMetadata
from research_repo_tools.measurement import load_measurement
from research_repo_tools.performance_release import load_performance_release, load_readme_plan, prepare_performance
from research_repo_tools.performance_reports import load_report_plan
from research_repo_tools.process import run_command
from research_repo_tools.publication import publish_publication
from research_repo_tools.release_assets import GitHubRelease, ReleaseTarget, serialize_release_target
from research_repo_tools.release_pairs import ReleasePair
from research_repo_tools.scheduled_runs import ScheduledRun, select_trial
from research_repo_tools.suite_measurement import SuiteMeasurementPlan
from research_repo_tools.suite_runs import SuiteRun, comparison_incompatibilities, parse_suite_run
from research_repo_tools.trial_schedule import SequentialOrder, TrialSchedule

import benchmark_history
import benchmark_utils

ROOT = Path(__file__).resolve().parents[2]
COUNTS = (10, 12, 15, 20, 25, 100)


def write_native_fixture(checkout: Path, marker: str, cases: dict[str, int]) -> None:
    """Put the script and its workload data under the same harness policy."""
    script = checkout / "benches/native.py"
    shutil.copyfile(Path(__file__).with_name("fixture_native.py"), script)
    script.with_suffix(".json").write_bytes(deterministic_json({"marker": marker, "cases": cases}))


def fixture_plan(root: Path, monkeypatch: pytest.MonkeyPatch) -> CompleteMeasurementPlan:
    """Load the real schema with native discovery, gates and heterogeneous counts."""
    declaration = tomllib.loads((ROOT / "tooling/measurement-release-signal.toml").read_text(encoding="utf-8"))
    declaration = declaration["suites"][0]["measurement"]
    declaration.update(
        sources=["src/*.rs"],
        harness=["benches/*.py", "benches/*.json"],
        workloads=["benches/*.py", "benches/*.json"],
        probes={"python": [sys.executable, "--version"]},
        dependencies={},
        backend="worktree",
        compatible=[],
    )
    declaration["harness-mode"] = "independent"
    for phase in ("baseline", "current"):
        checkout = root / phase
        (checkout / "src").mkdir(parents=True)
        (checkout / "src/lib.rs").write_text(f"// {phase} scientific source\n", encoding="utf-8")
        (checkout / "benches").mkdir()
        cases = {f"workload / count {count}": count for count in COUNTS}
        cases[f"workload / {phase} only"] = 10
        write_native_fixture(checkout, phase, cases)
        if phase == "baseline":
            (checkout / "benches/baseline_only.py").write_bytes(b"# original baseline-only harness\n")
        declaration["phases"][phase] = {
            "command": [sys.executable, "benches/native.py", "measure"],
            "gate": [sys.executable, "benches/native.py", "gate"],
            "sample-counts": cases,
            "environment": {"EVENTS": str(root / "events.log"), "CRITERION_HOME": "target/criterion"},
            "discovery": {"required": list(cases), "suites": [{"name": "native", "command": [sys.executable, "benches/native.py", "list"]}]},
        }
    # The installed parser is the same loader used by the actual consumer CLI.
    monkeypatch.setattr(measurement, "resolve_revision", lambda checkout, _reference: ("b" if checkout.name == "baseline" else "a") * 40)
    return parse_plan(declaration)


def test_retained_report_migration_preserves_frozen_history() -> None:
    """Verify all historical bytes without inventing a schedule for old evidence."""
    archive = "docs/performance-runs"
    before = {path: path.read_bytes() for path in (ROOT / archive).rglob("*") if path.is_file()}
    legacy = f"{archive}/runs/09e66eef3fc9e342931ff0f995ed3f2db4d8aed748c757b2f9c2533aa0dec4ad"
    payload, manifest = f"{legacy}/run.json", f"{legacy}/evidence.json"
    historical = load_evidence(ROOT / payload, ROOT / manifest)
    assert historical.payload_schema == "research-repo-tools/complete-run/v3"
    # A historic acquisition remains readable, but cannot meet the new policy.
    with pytest.raises(ValueError, match="scheduled run"):
        load_report_plan(ROOT, "tooling/performance-report.toml", payload=payload, manifest=manifest)
    assert {path: path.read_bytes() for path in before} == before


def test_release_signal_counts_match_retained_observations() -> None:
    """Check both phases against the frozen v0.8.5 comparison, without rerunning benchmarks."""
    archive = ROOT / "docs/performance-runs/runs/4045fd56b9eeb632ab730c4e1700eed87c897425fc4c5579c204a97c2ea0024d"
    evidence = load_evidence(archive / "run.json", archive / "evidence.json")
    observations = parse_suite_run(select_trial(evidence, 1)).observations
    assert {phase for _, phase, _, _ in observations} == {"baseline", "current"}
    for _, _, sample, _ in observations:
        policy = benchmark_utils._sampling_policy(sample.policy.expected)
        assert len(sample.cases) == 173
        assert all(case.sample_count == policy.count_for(case.full_id) for case in sample.cases)


def test_actual_declarations_preserve_scientific_counts_and_release_membership() -> None:
    plan = load_measurement(ROOT, "tooling/measurement-release-signal.toml")
    assert isinstance(plan, SuiteMeasurementPlan)
    assert plan.schedule == TrialSchedule(1, SequentialOrder())
    assert plan.outputs == ("README.md", "docs/assets/bench/release-performance.csv")
    assert len(plan.suites) == 1
    plan = plan.suites[0].measurement
    assert isinstance(plan, CompleteMeasurementPlan)
    assert (plan.harness_mode, plan.backend, plan.saved_sample, plan.raw_files) == ("common", "export", "retained", ("tukey.json",))
    for phase in (plan.baseline, plan.current):
        assert isinstance(phase.policy, DiscoveryPolicy)
        assert isinstance(phase.policy.sampling, PerCaseCounts)
        counts = dict(phase.policy.sampling.assignments)
        assert len(counts) == 173
        assert set(counts.values()) == {10, 15, 20, 25, 100}
        assert benchmark_utils._sampling_policy(tuple(counts)).sampling == phase.policy.sampling
        assert tuple(suite.name for suite in phase.policy.discovery.suites) == benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS
        assert set(phase.policy.discovery.required) == set(counts)
        assert all(target not in phase.command for target in ("memory_footprint", "traversal", "validation_components", "hull_queries", "construction_scaling"))
    topology = load_measurement(ROOT, "tooling/measurement-topology.toml")
    assert isinstance(topology, CompleteMeasurementPlan)
    assert isinstance(topology.current.policy.sampling, PerCaseCounts)
    counts = dict(topology.current.policy.sampling.assignments)
    assert {count for name, count in counts.items() if "/4d/" in name} == {12}
    assert benchmark_utils._sampling_policy(tuple(counts)).sampling == topology.current.policy.sampling
    profiling = load_measurement(ROOT, "tooling/profiling-inputs.toml")
    assert isinstance(profiling, measurement.MeasurementConfig)
    adapter = "tooling/python/ci/release_build_policy.py"
    assert adapter in plan.harness
    assert dict(plan.measurement.probes)["build-policy"] == ("python", "-I", adapter)
    for config in (topology.measurement, profiling):
        assert dict(config.probes)["build-policy"] == ("research-repo-tools", "performance", "cargo-fingerprint")


def test_release_harness_includes_rust_path_modules() -> None:
    """A baseline export has only the shared harness and its own historical files."""
    plan = load_measurement(ROOT, "tooling/measurement-release-signal.toml")
    assert isinstance(plan, SuiteMeasurementPlan)
    harness = {path for pattern in plan.suites[0].measurement.harness for path in ROOT.glob(pattern)}
    required = {ROOT / "benches" / f"{name}.rs" for name in benchmark_utils.RELEASE_SIGNAL_BENCH_TARGETS}
    for source in harness:
        if source.suffix == ".rs":
            modules = re.findall(r'^\s*#\[path\s*=\s*"([^"]+)"\]', source.read_text(encoding="utf-8"), re.MULTILINE)
            required.update(source.parent / module for module in modules)
    assert required <= harness, sorted(path.relative_to(ROOT).as_posix() for path in required - harness)


def test_release_build_policy_compares_v085_with_uninstrumented_rust_1101(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduce the v0.8.5 comparison without fetching tags or timing benchmarks."""
    monkeypatch.delenv("RUSTFLAGS", raising=False)
    suites = load_measurement(ROOT, "tooling/measurement-release-signal.toml")
    assert isinstance(suites, SuiteMeasurementPlan)
    plan = suites.suites[0].measurement
    probe = dict(plan.measurement.probes)["build-policy"]
    for path in plan.harness:
        if path.endswith(".py"):
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, tmp_path / path)

    def policy(manifest: bytes, environment: dict[str, str]) -> str:
        (tmp_path / "Cargo.toml").write_bytes(manifest)
        return run_command(probe[0], probe[1:], cwd=tmp_path, env=os.environ | environment).stdout

    current = (ROOT / "Cargo.toml").read_bytes()
    previous = tomllib.loads(current.decode("utf-8"))
    assert previous["features"].pop("count-calls") == []
    for profile in ("dev", "release"):
        assert previous["profile"].pop(profile) == {"trim-paths": "all"}
    baseline = tomli_w.dumps(previous).encode()
    before = policy(baseline, dict(plan.baseline.environment))
    settings = dict(plan.current.environment)
    assert policy(current, settings) == before
    assert json.loads(before)["schema"] == "delaunay/release-build-policy/v1"
    for phase in (plan.baseline, plan.current):
        assert dict(phase.environment)["CARGO_PROFILE_PERF_TRIM_PATHS"] == "all"
        assert isinstance(phase.policy, DiscoveryPolicy)
        for command in (phase.command, phase.gate, *(suite.command for suite in phase.policy.discovery.suites)):
            assert command[command.index("--profile") + 1] == "perf"
            assert not any(arg.startswith(("--all-features", "--features", "-F", "--config")) for arg in command)
    for trimming in ("none", "diagnostics"):
        unaligned = settings | {"CARGO_PROFILE_PERF_TRIM_PATHS": trimming}
        assert policy(baseline, unaligned) != policy(current, unaligned)
    altered = tomllib.loads(current.decode("utf-8"))
    altered["profile"]["perf"]["lto"] = "fat"
    assert policy(tomli_w.dumps(altered).encode(), settings) != before
    instrumented = tomllib.loads(current.decode("utf-8"))
    instrumented["features"]["default"] = ["count-calls"]
    assert policy(tomli_w.dumps(instrumented).encode(), settings) != before
    assert policy(current, settings | {"RUSTFLAGS": "-Copt-level=1"}) != before
    (tmp_path / ".cargo").mkdir()
    (tmp_path / ".cargo/config.toml").write_text('[build]\nrustflags = ["-Copt-level=2"]\n', encoding="utf-8")
    assert policy(current, settings) != before


@pytest.mark.parametrize("suite", ["release-signal", "topology"])
def test_cargo_fingerprint_tracks_build_overrides_but_excludes_credentials(tmp_path: Path, suite: str) -> None:
    """Use the declared probe and check sensitivity without persisting raw flags."""
    plan = load_measurement(ROOT, f"tooling/measurement-{suite}.toml")
    if isinstance(plan, SuiteMeasurementPlan):
        plan = plan.suites[0].measurement
    assert isinstance(plan, CompleteMeasurementPlan)
    probe = dict(plan.measurement.probes)["build-policy"]

    def fingerprint(settings: dict[str, str]) -> str:
        observed = run_command(probe[0], probe[1:], cwd=ROOT, env=os.environ | dict(plan.current.environment) | settings).stdout
        assert "fixture-credential" not in observed
        assert "CARGO_REGISTRY_TOKEN" not in observed
        assert "-Cdebug-assertions" not in observed
        return observed

    linker = tmp_path / "fixture linker"
    linker.write_bytes(b"first linker")
    flags = {
        "RUSTFLAGS": "-Cdebug-assertions=off",
        "CARGO_PROFILE_PERF_LTO": "thin",
        "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER": str(linker),
        "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER": "runner --token=fixture-credential",
    }
    baseline = fingerprint(flags)
    record = json.loads(baseline)
    if suite == "release-signal":
        assert set(record) == {"schema", "compatible_manifest_sha256", "configuration_sha256", "environment_sha256"}
        assert record["schema"] == "delaunay/release-build-policy/v1"
    else:
        assert set(record) == {"schema", "manifest_sha256", "configuration_sha256", "environment_sha256"}
        assert record["schema"] == "research-repo-tools/cargo-build-fingerprint/v1"
    assert fingerprint(flags | {"CARGO_REGISTRY_TOKEN": "fixture-credential"}) == baseline
    for changed in ({"RUSTFLAGS": "-Cdebug-assertions=on"}, {"CARGO_PROFILE_PERF_LTO": "fat"}):
        assert json.loads(fingerprint(flags | changed))["environment_sha256"] != record["environment_sha256"]
    linker.write_bytes(b"second linker")
    assert json.loads(fingerprint(flags))["environment_sha256"] != record["environment_sha256"]


@pytest.mark.parametrize("suite", ["release-signal", "topology"])
def test_complete_measurement_commands_do_not_add_positional_filters(suite: str) -> None:
    """Original native harnesses interpret bare option values as case filters."""
    plan = load_measurement(ROOT, f"tooling/measurement-{suite}.toml")
    if isinstance(plan, SuiteMeasurementPlan):
        plan = plan.suites[0].measurement
    assert isinstance(plan, CompleteMeasurementPlan)
    for phase in (plan.baseline, plan.current):
        criterion_arguments = phase.command[phase.command.index("--") + 1 :]
        assert all(argument.startswith("-") for argument in criterion_arguments)


def test_release_harness_unifies_changed_fixtures_before_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changed harness bytes become comparable without rewriting library source."""
    release_plan = load_measurement(ROOT, "tooling/measurement-release-signal.toml")
    assert isinstance(release_plan, SuiteMeasurementPlan)
    release_plan = release_plan.suites[0].measurement
    assert isinstance(release_plan, CompleteMeasurementPlan)
    fixture = fixture_plan(tmp_path, monkeypatch)
    plan = replace(fixture, harness_mode=release_plan.harness_mode, baseline=replace(fixture.baseline, policy=fixture.current.policy))
    original_sources = {phase: (tmp_path / phase / "src/lib.rs").read_bytes() for phase in ("baseline", "current")}
    current_script = (tmp_path / "current/benches/native.py").read_bytes()
    current_harness = (tmp_path / "current/benches/native.json").read_bytes()
    retained = measure_prepared_pair(tmp_path / "baseline", tmp_path / "current", plan, ReleasePair("v0.8.4", "v0.8.3"))
    run = validate_run_policy(retained, plan, release=True)
    assert not ratio_incompatibilities(retained)
    assert isinstance(fixture.current.policy.sampling, PerCaseCounts)
    for phase, sample in run.phases:
        assert (tmp_path / phase / "src/lib.rs").read_bytes() == original_sources[phase]
        assert (tmp_path / phase / "benches/native.json").read_bytes() == current_harness
        assert (tmp_path / phase / "benches/native.py").read_bytes() == current_script
        assert {case.full_id: case.sample_count for case in sample.cases} == dict(fixture.current.policy.sampling.assignments)
    assert not (tmp_path / "baseline/benches/baseline_only.py").exists()
    assert (tmp_path / "events.log").read_text(encoding="utf-8").splitlines() == [
        "current:list",
        "current:list",
        "current:gate",
        "current:gate",
        "current:measure",
        "current:measure",
    ]


@pytest.mark.parametrize("same_release", [False, True])
def test_installed_independent_pair_preserves_native_harnesses_and_union_after_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    same_release: bool,
) -> None:
    plan = fixture_plan(tmp_path, monkeypatch)
    scripts = {phase: (tmp_path / phase / "benches/native.py").read_bytes() for phase in ("baseline", "current")}
    harness = {phase: (tmp_path / phase / "benches/native.json").read_bytes() for phase in ("baseline", "current")}
    retained = measure_prepared_pair(
        tmp_path / "baseline",
        tmp_path / "current",
        plan,
        ReleasePair("v0.8.3", "v0.8.3" if same_release else "v0.8.2"),
        working_tree=same_release,
    )
    run = validate_run_policy(retained, plan)
    for phase, sample in run.phases:
        assert (tmp_path / phase / "benches/native.json").read_bytes() == harness[phase]
        assert (tmp_path / phase / "benches/native.py").read_bytes() == scripts[phase]
        for case in sample.cases:
            assert len(json.loads(case.sample)["times"]) == sample.policy.count_for(case.full_id)
            assert dict(case.raw_files)["tukey.json"] == b"[1,2,3,4]\r\n"
    events = (tmp_path / "events.log").read_text(encoding="utf-8").splitlines()
    assert events == ["baseline:list", "current:list", "baseline:gate", "current:gate", "baseline:measure", "current:measure"]
    assert (tmp_path / "baseline/benches/baseline_only.py").read_bytes() == b"# original baseline-only harness\n"
    publish_evidence(retained, tmp_path / "run.json", tmp_path / "evidence.json")
    for phase in ("baseline", "current"):
        shutil.rmtree(tmp_path / phase)
    offline = load_evidence(tmp_path / "run.json", tmp_path / "evidence.json")
    assert validate_run_policy(offline, plan) == run
    report = render_run(offline).decode()
    assert "baseline only" in report
    assert "current only" in report
    assert "count 100" in report
    assert "suppressed" in report
    assert any("harness_sha256" in reason for reason in ratio_incompatibilities(offline))
    with pytest.raises(ValueError, match="ineligible"):
        validate_run_policy(offline, plan, release=True)
    # Exercise installed CLI entry points outside the source tree after cleanup.
    run_command(
        sys.executable,
        ["-m", "research_repo_tools", "--root", str(tmp_path), "performance", "verify", "run.json", "evidence.json"],
        cwd=tmp_path,
    )
    run_command(
        sys.executable,
        ["-m", "research_repo_tools", "--root", str(tmp_path), "performance", "render", "run.json", "evidence.json", "--output", "offline.md"],
        cwd=tmp_path,
    )
    assert "baseline only" in (tmp_path / "offline.md").read_text(encoding="utf-8")
    configuration = tmp_path / "report.toml"
    configuration.write_text('schema = 2\ncurrent = "report.md"\narchive = "history"\ntitle = "Consumer fixture"\nrelease = false\n', encoding="utf-8")
    publication = load_report_plan(tmp_path, "report.toml", payload="run.json", manifest="evidence.json")
    publish_publication(publication)
    (tmp_path / "run.json").unlink()
    (tmp_path / "evidence.json").unlink()
    rerender = load_report_plan(tmp_path, "report.toml")
    assert not rerender.changed_paths
    prior = {path: path.read_bytes() for path in (tmp_path / "history").rglob("*") if path.is_file()}
    prior[tmp_path / "report.md"] = (tmp_path / "report.md").read_bytes()
    configuration.write_text(configuration.read_text(encoding="utf-8") + "# changed after planning\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        publish_publication(rerender)
    assert {path: path.read_bytes() for path in prior} == prior


@pytest.mark.parametrize(
    ("damage", "stage", "reason"),
    [
        ("gate", "gate", "current preflight gate failed"),
        ("count", "measure", "expected .* raw samples"),
        ("saved", "measure", "saved baseline differs from fresh measurement"),
        ("missing", "list", "missing|omits required"),
        ("unexpected", "measure", "unexpected"),
        ("changed-input", "measure", "current .*inputs.*changed"),
    ],
)
def test_invalid_acquisition_never_replaces_previous_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str, stage: str, reason: str) -> None:
    plan = fixture_plan(tmp_path, monkeypatch)
    config = tmp_path / "current/benches/native.json"
    config.write_bytes(deterministic_json({**json.loads(config.read_bytes()), "fault": damage}))
    prior = {tmp_path / "run.json": b"previous payload", tmp_path / "evidence.json": b"previous evidence"}
    replace_many(prior)

    def measure_and_publish() -> None:
        retained = measure_prepared_pair(tmp_path / "baseline", tmp_path / "current", plan, ReleasePair("v0.8.3", "v0.8.2"))
        publish_evidence(retained, tmp_path / "run.json", tmp_path / "evidence.json")

    with pytest.raises(ValueError, match=reason):
        measure_and_publish()
    events = (tmp_path / "events.log").read_text(encoding="utf-8").splitlines()
    assert events[-1] == f"current:{stage}"
    assert {path: path.read_bytes() for path in prior} == prior


def test_changed_acquisition_policy_rejects_retained_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = fixture_plan(tmp_path, monkeypatch)
    retained = measure_prepared_pair(tmp_path / "baseline", tmp_path / "current", plan, ReleasePair("v0.8.3", "v0.8.2"))
    with pytest.raises(ValueError, match="mode/schema"):
        validate_run_policy(retained, replace(plan, harness_mode="common"))


def test_same_label_pair_requires_distinct_scientific_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = fixture_plan(tmp_path, monkeypatch)
    (tmp_path / "current/src/lib.rs").write_bytes((tmp_path / "baseline/src/lib.rs").read_bytes())
    with pytest.raises(ValueError, match="distinct source"):
        measure_prepared_pair(tmp_path / "baseline", tmp_path / "current", plan, ReleasePair("v0.8.3", "v0.8.3"), working_tree=True)


def publication_fixture(tmp_path: Path) -> SuiteMeasurementPlan:
    """Keep real selections/counts while substituting a tiny native executable."""
    declaration = tomllib.loads((ROOT / "tooling/measurement-release-signal.toml").read_text(encoding="utf-8"))
    cases = declaration["suites"][0]["measurement"]["phases"]["current"]["sample-counts"]
    (tmp_path / "tooling").mkdir()
    for name in ("performance-report.toml", "performance-publication.toml", "performance-release.toml", "release-evidence.toml", "release-workflow.toml"):
        shutil.copyfile(ROOT / "tooling" / name, tmp_path / "tooling" / name)
    publishing = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["research-repo-tools"]["publishing"]
    (tmp_path / "pyproject.toml").write_bytes(tomli_w.dumps({"tool": {"research-repo-tools": {"publishing": publishing}}}).encode())
    # The native executable, input paths, host and export boundary are modeled.
    # The counts, semantic IDs and publication selections are the consumer's.
    sections = [
        'schema = 4\nharness-mode = "common"\nbackend = "export"\n'
        'sources = ["src/*.rs"]\nharness = ["benches/*.py","benches/*.json"]\nworkloads = ["benches/*.py","benches/*.json"]\n'
        'saved-sample = "retained"\nraw-files = ["tukey.json"]\n'
        '[context]\nrepository = "acgetchell/delaunay"\nacquisition-owner = "local"\n'
        "[probes]\npython = " + json.dumps([sys.executable, "--version"], ensure_ascii=False) + "\n",
    ]
    for phase in ("baseline", "current"):
        checkout = tmp_path / phase
        (checkout / "src").mkdir(parents=True)
        (checkout / "src/lib.rs").write_text(f"// {phase} scientific source\n", encoding="utf-8")
        (checkout / "benches").mkdir()
        write_native_fixture(checkout, "baseline", cases)
        (checkout / "benches/baseline_only.py").write_bytes(b"# original baseline-only harness\n")
        sections.append(
            f"[phases.{phase}]\ncommand = {json.dumps([sys.executable, 'benches/native.py', 'measure'], ensure_ascii=False)}\n"
            f"gate = {json.dumps([sys.executable, 'benches/native.py', 'gate'], ensure_ascii=False)}\n"
            f"environment = {{ EVENTS = {json.dumps(str(tmp_path / 'events.log'), ensure_ascii=False)}, CRITERION_HOME = 'target/criterion' }}\n"
            f"[phases.{phase}.sample-counts]\n"
            + "\n".join(f"{json.dumps(name)} = {count}" for name, count in cases.items())
            + f"\n[phases.{phase}.discovery]\nrequired = {json.dumps(list(cases))}\n"
            f"[[phases.{phase}.discovery.suites]]\nname = 'native'\n"
            f"command = {json.dumps([sys.executable, 'benches/native.py', 'list'], ensure_ascii=False)}\n",
        )
    sections.extend(f'[[series]]\nname = "{phase}"\nphase = "{phase}"\nselect = {{ include = ["*"] }}\n' for phase in ("baseline", "current"))
    leaf = "\n".join(sections)
    leaf = "\n".join(line.replace("[", "[suites.measurement.", 1) if line.startswith("[") else line for line in leaf.splitlines())
    leaf = leaf.replace("[suites.measurement.[", "[[suites.measurement.")
    wrapper = (
        'schema = 6\noutputs = ["README.md", "docs/assets/bench/release-performance.csv"]\n'
        '[schedule]\norder = "sequential"\ntrials = 1\n'
        '[[suites]]\nname = "release-signal"\ncontract = "delaunay-public-api-v1"\n[suites.measurement]\n'
    )
    (tmp_path / "tooling/measurement-release-signal.toml").write_text(wrapper + leaf, encoding="utf-8", newline="\n")
    plan = load_measurement(tmp_path, "tooling/measurement-release-signal.toml")
    assert isinstance(plan, SuiteMeasurementPlan)
    return plan


def configure_series_fixture(root: Path, *, inaugural: bool) -> SuiteMeasurementPlan:
    """Opt the fixture into an explicitly declared workload series with published history."""
    series = "benchmark-series/release-signal.toml"
    declaration = tomllib.loads((root / "tooling/measurement-release-signal.toml").read_text(encoding="utf-8"))
    cases = declaration["suites"][0]["measurement"]["phases"]["current"]["sample-counts"]
    declaration["benchmark-series"] = {
        "id": "release-signal",
        "first-release": "v0.8.3" if inaugural else "v0.8.2",
        "workloads": {"release-signal": list(cases)},
    }
    if inaugural:
        declaration["schema"] = 5
        del declaration["schedule"]
    (root / series).parent.mkdir()
    (root / series).write_bytes(tomli_w.dumps(declaration).encode())
    for name in ("performance-release", "performance-report", "performance-publication"):
        path = root / "tooling" / f"{name}.toml"
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        config["measurement"] = series
        if name == "performance-release":
            config["order"] = "version"
        if name == "performance-publication" and inaugural:
            del config["trial"], config["comparisons"], config["provenance"]["baseline"]
            del config["table"]["comparison-columns"], config["table"]["ratio-headings"]
            config["series"] = [item for item in config["series"] if item["name"] == "release-signal/current"]
            config["references"] = [item for item in config["references"] if item["source"] != "previous-tag"]
        path.write_bytes(tomli_w.dumps(config).encode())
    plan = load_measurement(root, series)
    assert isinstance(plan, SuiteMeasurementPlan)
    return plan


def source_revisions(root: Path, *, inaugural: bool) -> dict[str, dict[str, bytes]]:
    current = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for name in ("src", "benches", "tooling", "benchmark-series")
        for path in (root / name).rglob("*")
        if path.is_file()
    }
    current.update({name: (root / name).read_bytes() for name in ("Cargo.toml", "README.md")})
    baseline = {**current, "src/lib.rs": b"// baseline scientific source\n"}
    if inaugural:
        del baseline["benchmark-series/release-signal.toml"]
    elif (prior := baseline.get("benchmark-series/release-signal.toml")) is not None:
        initial = tomllib.loads(prior.decode())
        initial["schema"] = 5
        del initial["schedule"]
        baseline["benchmark-series/release-signal.toml"] = tomli_w.dumps(initial).encode()
    return {"b" * 40: baseline, "a" * 40: current}


def model_source_reads(root: Path, monkeypatch: pytest.MonkeyPatch, *, inaugural: bool = False) -> dict[str, dict[str, bytes]]:
    """Model immutable Git blobs, retaining actual export and native fixture execution."""
    revisions = source_revisions(root, inaugural=inaugural)

    def oid(data: bytes) -> bytes:
        return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data, usedforsecurity=False).hexdigest().encode()

    def tree(*args: str) -> bytes:
        if args[:2] == ("ls-tree", "--full-tree"):
            name = args[-1]
            data = revisions[args[3]][name]
            return b"100644 blob " + str(len(data)).encode() + b" " + oid(data) + b"\n"
        return b"".join(b"100644 blob " + oid(data) + b"\t" + name.encode() + b"\0" for name, data in sorted(revisions[args[-1]].items()))

    def git(_directory: Path, *args: str, input: bytes | None = None) -> bytes:  # noqa: A002 - Match the Git fixture interface.
        if args == ("rev-parse", "--show-prefix"):
            return b""
        if args[0] in ("show-ref", "rev-parse"):
            ref = args[-1].removeprefix("refs/tags/").removesuffix("^{commit}")
            return ((ref if ref in revisions else "b" * 40 if ref == "v0.8.2" else next(reversed(revisions))) + "\n").encode()
        if args[0] == "ls-tree":
            return tree(*args)
        if args[:2] == ("--literal-pathspecs", "ls-tree"):
            name = args[-1]
            return b"100644 blob " + oid(data) + b"\t" + name.encode() + b"\0" if (data := revisions[args[3]].get(name)) is not None else b""
        if args[:2] == ("cat-file", "blob"):
            return next(data for files in revisions.values() for data in files.values() if oid(data).decode() == args[2])
        assert args == ("cat-file", "--batch"), args
        assert input is not None
        blobs = {oid(data): data for files in revisions.values() for data in files.values()}
        return b"".join(key + b" blob " + str(len(blobs[key])).encode() + b"\n" + blobs[key] + b"\n" for key in input.splitlines())

    monkeypatch.setattr(source_exports, "_git", git)
    monkeypatch.setattr(source_exports, "select_files", lambda *_args, **_kwargs: tuple(sorted(next(reversed(revisions.values())))))
    return revisions


@pytest.mark.parametrize("ref", ["current", "v0.8.2"])
@pytest.mark.parametrize("status", [0, 23])
def test_profile_uses_selected_source_and_cleans_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: str, status: int) -> None:
    """Use RRT's real source export. Simulate Git reads and the native benchmark only."""
    root = tmp_path / "profile project"
    root.mkdir()
    (root / "Cargo.toml").write_bytes(b'[package]\nname = "fixture"\n')
    (root / "README.md").write_bytes(b"fixture")
    (root / "rust-toolchain.toml").write_bytes(b'[toolchain]\nchannel = "stable"\n')
    revisions = model_source_reads(root, monkeypatch)
    revisions["b" * 40]["rust-toolchain.toml"] = b'[toolchain]\nchannel = "1.99.0"\n'
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "unrelated.git"))
    monkeypatch.setattr(benchmark_utils, "resolve_revision", lambda *_args: "a" * 40)
    monkeypatch.setattr(benchmark_utils, "git_status_bytes", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, stdout=b" M README.md\0"))

    def resolve(args: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        assert cwd == root
        assert args[-2:] == ["--end-of-options", "v0.8.2^{commit}"]
        assert "GIT_DIR" not in env
        return subprocess.CompletedProcess(args, 0, stdout="b" * 40 + "\n")

    selected: list[Path] = []

    def profile(command: str, args: list[str], *, cwd: Path, timeout: float | None, env: dict[str, str] | None = None) -> None:
        assert command == "just"
        assert args[0] == "_profile-run"
        assert cwd == root
        checkout = Path(args[1])
        selected.append(checkout)
        if ref == "current":
            assert checkout.samefile(root)
            assert args[2:6] == ["stable", "current", "a" * 40, "yes"]
        else:
            assert not checkout.samefile(root)
            assert (checkout / "src/lib.rs").read_bytes() == b"// baseline scientific source\n"
            assert args[2:6] == ["1.99.0", ref, "b" * 40, "no"]
        output = Path(args[6])
        assert env is not None
        assert Path(env["CRITERION_HOME"]) == output / "target/criterion"
        assert output.parent == root / "target/profile-runs"
        assert output.name.startswith(f"{ref}-{args[2]}-{args[4][:12]}-")
        assert output.is_dir()
        if status:
            raise subprocess.CalledProcessError(status, args)

    monkeypatch.setattr(benchmark_utils, "run_git_command", resolve)
    monkeypatch.setattr(benchmark_utils, "run_command_live", profile)
    args = benchmark_utils.create_argument_parser().parse_args(["profile", f"--code-ref={ref}"])
    if status:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            benchmark_utils.execute_command(args, root)
        assert failure.value.returncode == status
    else:
        benchmark_utils.execute_command(args, root)
    assert len(selected) == 1
    assert selected[0].exists() == (ref == "current")
    assert (root / "README.md").read_bytes() == b"fixture"


def test_profile_dirty_state_belongs_to_selected_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambient clean repository must not hide uncommitted profile inputs."""
    selected, ambient = tmp_path / "selected", tmp_path / "ambient"
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    for root in (selected, ambient):
        root.mkdir()
        run_command("git", ["--no-pager", "init", "--quiet"], cwd=root, env=env)
    (selected / "Cargo.toml").write_text('[package]\nname = "fixture"\n', encoding="utf-8")
    monkeypatch.setenv("GIT_DIR", str(ambient / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(ambient))
    monkeypatch.setattr(benchmark_utils, "resolve_revision", lambda *_args: "a" * 40)
    launches: list[list[str]] = []

    def profile(_command: str, args: list[str], **_kwargs: object) -> None:
        launches.append(args)

    monkeypatch.setattr(benchmark_utils, "run_command_live", profile)
    args = benchmark_utils.create_argument_parser().parse_args(["profile", "--toolchain=lab", "--code-ref=current"])
    benchmark_utils.execute_command(args, selected)
    assert len(launches) == 1
    assert Path(launches[0][1]).samefile(selected)
    assert launches[0][2:6] == ["lab", "current", "a" * 40, "yes"]


@pytest.mark.parametrize("inherited", ["absolute", "relative"])
def test_profile_retains_colliding_refs_and_failed_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inherited: str) -> None:
    """A failed attempt must leave all earlier evidence intact, even at the same revision."""
    (tmp_path / "Cargo.toml").write_bytes(b'[package]\nname = "fixture"\n')
    (tmp_path / "README.md").write_bytes(b"fixture")
    model_source_reads(tmp_path, monkeypatch)
    monkeypatch.setattr(benchmark_utils, "run_git_command", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, stdout="b" * 40))
    shared = tmp_path / "shared samples"
    monkeypatch.setenv("CRITERION_HOME", str(shared) if inherited == "absolute" else "samples")
    outputs: list[Path] = []

    def profile(command: str, args: list[str], *, cwd: Path, timeout: float | None, env: dict[str, str] | None = None) -> None:
        output = Path(args[6])
        outputs.append(output)
        home = Path(args[1]) / (os.environ if env is None else env)["CRITERION_HOME"]
        home.mkdir(parents=True, exist_ok=True)
        (home / "sample.json").write_text(str(len(outputs)), encoding="utf-8")
        (output / "profile_metadata.md").write_text(args[3], encoding="utf-8")
        if len(outputs) > 1:
            raise subprocess.CalledProcessError(23, args)

    monkeypatch.setattr(benchmark_utils, "run_command_live", profile)
    parser = benchmark_utils.create_argument_parser()
    for ref in ("feature/x", "feature_x", "feature/x"):
        args = parser.parse_args(["profile", "--toolchain=stable", f"--code-ref={ref}"])
        if not outputs:
            benchmark_utils.execute_command(args, tmp_path)
        else:
            with pytest.raises(subprocess.CalledProcessError):
                benchmark_utils.execute_command(args, tmp_path)
    assert len(set(outputs)) == 3
    assert not shared.exists()
    assert [(path / "target/criterion/sample.json").read_text(encoding="utf-8") for path in outputs] == ["1", "2", "3"]
    assert [(path / "profile_metadata.md").read_text(encoding="utf-8") for path in outputs] == ["feature/x", "feature_x", "feature/x"]


def test_profile_setup_timeout_reports_captured_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "Cargo.toml").touch()
    monkeypatch.setattr(sys, "argv", ["benchmark-utils", "profile", "--code-ref=topic", "--project-root", str(tmp_path)])

    def timeout(*_args: object, **_kwargs: object) -> None:
        raise subprocess.TimeoutExpired(["git", "rev-parse"], 30, output=b"partial revision", stderr=b"lookup stalled")

    monkeypatch.setattr(benchmark_utils, "run_git_command", timeout)
    with pytest.raises(SystemExit) as error:
        benchmark_utils.main()
    assert error.value.code == 1
    diagnostic = capsys.readouterr().err
    assert diagnostic.count("lookup stalled") == 1
    assert diagnostic.count("partial revision") == 1


def acquire_owned_fixture(root: Path, monkeypatch: pytest.MonkeyPatch, *, phases: int = 2) -> Path:
    """Acquire with the installed controller and resume promotion from the same bytes."""
    monkeypatch.setattr(dependency_provenance, "check_release_dependencies", lambda *_args, **_kwargs: ())
    monkeypatch.setattr(release_backup, "handoff_directory", lambda *_args: root.parent / (root.name + "-handoff"))
    monkeypatch.delenv("RRT_RELEASE_ACQUISITION", raising=False)
    owner = release_backup.acquisition_directory(root, benchmark_history.REPOSITORY, "v0.8.3")
    arguments = ["--root", str(root), "performance"]
    declaration = "tooling/performance-release.toml"
    release = [*arguments, "release", declaration, "--release-intent", "--checkpoint", "target/checkpoint", "--progress", "none"]
    if phases == 1:
        # Stop after measurement, before the original owner receipt is written.
        with monkeypatch.context() as interrupted:

            def interrupt_capture(*_args: object, **_kwargs: object) -> None:
                msg = "interrupted capture"
                raise InterruptedError(msg)

            interrupted.setattr(candidate_handoff, "capture_candidate_handoff", interrupt_capture)
            assert main(release) != 0
        assert not owner.exists()
    else:
        assert main(release) == 0
    events = (root / "events.log").read_bytes()
    assert events.count(b":measure\n") == phases
    assert events.count(b":gate\n") >= phases
    monkeypatch.setattr(common_measurement, "run_command_live", lambda *_args, **_kwargs: pytest.fail("publication retries must not acquire"))
    assert main([*arguments, "capture", declaration, "--release-intent", "--promote"]) == 0
    assert (owner / "publication.sha256").read_text(encoding="utf-8").strip() == hashlib.sha256((owner / "publication.json").read_bytes()).hexdigest()
    assert main(release) != 0
    assert (root / "events.log").read_bytes() == events
    return owner


def model_signed_evidence(root: Path, commit: str, monkeypatch: pytest.MonkeyPatch) -> bytes:
    """Supply exact-byte native evidence and the required final-commit check runs."""
    signed = b"original CI evidence"
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["research-repo-tools"]["publishing"]
    checks = [
        {"id": index, "name": check["name"], "head_sha": commit, "app": {"id": check["app-id"]}, "status": "completed", "conclusion": "success"}
        for index, check in enumerate(config["required-checks"], 1)
    ]
    monkeypatch.setattr(release_publishing, "_api", lambda *_args, **_kwargs: [{"total_count": len(checks), "check_runs": checks}])
    native = deterministic_json(
        {
            "policy": {
                "guarantee": "cargo-archive",
                "repository": benchmark_history.REPOSITORY,
                "event": "push",
                "ref": "refs/heads/main",
                "signing_job": tomllib.loads((root / "tooling/release-evidence.toml").read_text(encoding="utf-8"))["signing-job"]["name"],
            },
            "package": {"name": "delaunay", "version": "0.8.3"},
            "run": {"id": 123, "run_attempt": 1, "head_sha": commit, "path": ".github/workflows/ci.yml"},
            "artifact": {"id": 456, "digest": "sha256:" + hashlib.sha256(signed).hexdigest()},
        }
    )

    def native_evidence(*_args: object, expected: bytes | None = None, backup: release_validation.ArtifactBackup | None = None, **_kwargs: object) -> bytes:
        if expected is not None:
            assert expected == native
        if backup is not None:
            path = backup.directory / "456.zip"
            if backup.replay:
                assert path.read_bytes() == signed
            else:
                path.write_bytes(signed)
        return native

    monkeypatch.setattr(release_evidence, "verify_release_evidence", native_evidence)
    monkeypatch.setattr(candidate_reuse, "verify_release_evidence", native_evidence)
    return native


def assert_final_candidate_binding(root: Path, owner: Path, revisions: dict[str, dict[str, bytes]], monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept final-main through the public RRT controller with synthetic original native evidence."""
    commit = "c" * 40
    final = {name: (root / name).read_bytes() for name in revisions["a" * 40]}
    final.update({path.relative_to(root).as_posix(): path.read_bytes() for path in (root / "docs").rglob("*") if path.is_file()})
    revisions[commit] = final
    monkeypatch.setattr(candidate_reuse, "require_release_checkout", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(release_interfaces, "require_release_checkout", lambda *_args: None)
    monkeypatch.setattr(release_interfaces, "resolve_revision", lambda *_args: commit)
    monkeypatch.setattr(measurement, "resolve_revision", lambda *_args: commit)
    monkeypatch.setattr(release_workflow, "require_release_checkout", lambda *_args: None)
    monkeypatch.setattr(release_publishing, "run_git_command", lambda *args, **_kwargs: subprocess.CompletedProcess(args, 0, commit, ""))
    native = model_signed_evidence(root, commit, monkeypatch)
    original_events = (root / "events.log").read_bytes()
    base = ["--root", str(root), "release"]
    assert main([*base, "workflow", "preflight"]) == 0
    accept = [*base, "evidence", "accept"]
    state = release_backup.evidence_directory(root, benchmark_history.REPOSITORY, "v0.8.3", commit).parent
    assert main(accept) == 0
    accepted = state / "acceptance.json"
    selected = accepted.read_bytes()
    assert (state / "evidence/selection.json").read_bytes() == native
    assert main(accept) == 0
    assert (state / "revalidated.json").read_bytes() == selected
    # RRT stages the original measurements and acceptance on the same commit.
    config = load_config(root=root)
    workflow = tomllib.loads((root / "tooling/release-workflow.toml").read_text(encoding="utf-8"))
    artifact = root / "delaunay-v0.8.3-criterion-baseline.tar.gz"
    accepted_policy = (state / "policy.json").read_bytes()
    staged: list[bytes] = []
    for _attempt in range(2):
        files = release_workflow._benchmark_files(config, state, workflow["benchmark-asset"], "v0.8.3")
        assert files.keys() == {"policy.json", "acceptance.json", artifact.name}
        assert files["policy.json"] == accepted_policy
        assert files["acceptance.json"] == selected
        staged.append(files[artifact.name])
        artifact.write_bytes(files[artifact.name])
    assert staged[0] == staged[1]
    original = artifact.read_bytes()
    for legacy in (False, True):
        assert_published_candidate_reader(owner, accepted, artifact, monkeypatch, legacy=legacy)
    assert (root / "events.log").read_bytes() == original_events
    before = final["src/lib.rs"]
    final["src/lib.rs"] = b"// changed measured source\n"
    (root / "src/lib.rs").write_bytes(final["src/lib.rs"])
    assert main(accept) != 0
    final["src/lib.rs"] = before
    (root / "src/lib.rs").write_bytes(before)
    assert accepted.read_bytes() == selected
    assert artifact.read_bytes() == original


def assert_published_candidate_reader(owner: Path, accepted: Path, artifact: Path, monkeypatch: pytest.MonkeyPatch, *, legacy: bool) -> None:
    """Inspect a published layout after native CI artifacts have expired."""
    target = ReleaseTarget(benchmark_history.REPOSITORY, "v0.8.3", 42, "c" * 40, "v0.8.3")
    payloads = {"policy.json": (accepted.parent / "policy.json").read_bytes(), "acceptance.json": accepted.read_bytes(), artifact.name: artifact.read_bytes()}
    directory = owner / "historical-reader"
    directory.mkdir(exist_ok=True)
    if legacy:
        original = {"policy": "policy.json", "acceptance": "acceptance.json", "archive": "original.tar.gz", "publication": "publication.json"}
        payloads["publication.json"] = (owner / "publication.json").read_bytes()
        payloads["original.tar.gz"] = payloads[artifact.name]
        selected = {**original, "attached": artifact.name}
        assets = {
            role: {"name": name, "id": list(payloads).index(name) + 1, "sha256": hashlib.sha256(payloads[name]).hexdigest()} for role, name in selected.items()
        }
        index = {
            "schema": 1,
            "target": json.loads(serialize_release_target(target)),
            "acquisition": (owner / "acquisition.sha256").read_text(encoding="utf-8").strip(),
            "publication": assets["publication"]["sha256"],
            "assets": assets,
        }
        payloads[f"delaunay-{target.tag}-candidate.json"] = deterministic_json(index)
    else:
        payloads["delaunay-0.8.3.crate"] = b"signed fixture crate"
    release = GitHubRelease(
        target.repository,
        target.tag,
        target.release_id,
        draft=False,
        immutable=True,
        prerelease=False,
        title=target.tag,
        assets=tuple((name, i, len(data), hashlib.sha256(data).hexdigest()) for i, (name, data) in enumerate(payloads.items(), 1)),
        asset_states=tuple((i, "uploaded") for i in range(1, len(payloads) + 1)),
    )

    def download(_root: Path, _repo: str, _tag: str, name: str, destination: Path, *, expected_sha256: str | None = None) -> None:
        data = payloads[name]
        if expected_sha256 is not None:
            assert hashlib.sha256(data).hexdigest() == expected_sha256
        destination.write_bytes(data)

    with monkeypatch.context() as patch:
        reordered = replace(release, body="Updated release notes", assets=release.assets[::-1], asset_states=release.asset_states[::-1])
        observations = iter((release, reordered))
        patch.setattr(benchmark_history, "lookup_release", lambda *_args: next(observations))
        patch.setattr(benchmark_history, "download_release_asset", download)
        evidence = benchmark_history.read_published_archive(artifact.parent, target.tag, target.commit, artifact, directory)
        assert evidence.payload == (owner / "run.json").read_bytes()
        assert dict(evidence.sources)["current"].revision == "a" * 40
        changed = replace(release, assets=tuple((name, identifier + 100, size, digest) for name, identifier, size, digest in release.assets))
        observations = iter((release, changed))
        with pytest.raises(ValueError, match="immutable release changed"):
            benchmark_history.read_published_archive(artifact.parent, target.tag, target.commit, artifact, directory)


@pytest.fixture
def publication_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Model existing-baseline and absent-prospective tag reads only."""

    def git_read(arguments: list[str], *, cwd: Path, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert cwd == tmp_path
        if arguments[-4:] == ["show-ref", "--verify", "--quiet", "refs/tags/v0.8.3"]:
            return subprocess.CompletedProcess(arguments, 1, b"", b"")
        assert "--no-replace-objects" in arguments
        if arguments[-2:] in (["rev-parse", "--show-prefix"], ["check-ref-format", "refs/tags/v0.8.2"]):
            return subprocess.CompletedProcess(arguments, 0, b"", b"")
        if arguments[-4:] == ["show-ref", "--verify", "--hash", "refs/tags/v0.8.2"]:
            return subprocess.CompletedProcess(arguments, 0, b"c" * 40 + b"\n", b"")
        assert arguments[-3:] == ["rev-parse", "--verify", "c" * 40 + "^{commit}"]
        return subprocess.CompletedProcess(arguments, 0, b"b" * 40 + b"\n", b"")

    monkeypatch.setattr(git_inspect, "run_git_bytes", git_read)


def publication_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, newline: str, scenario: str
) -> tuple[SuiteMeasurementPlan, dict[str, dict[str, bytes]]]:
    """Provide a portable host and the original published release tree for each scenario."""
    plan = publication_fixture(tmp_path)
    inaugural = scenario == "initial"
    if scenario != "paired":
        plan = configure_series_fixture(tmp_path, inaugural=inaugural)
    pair = ReleasePair("v0.8.3", "v0.8.2")
    # Model a complete, stable host before acquisition so the success path is
    # portable to restricted hosts; these synthetic timings make no speed claim.
    monkeypatch.setattr(
        measurement,
        "capture_host",
        lambda *_args, **_kwargs: HostMetadata("fixture OS", "fixture arch", "fixture CPU", 4, 8, 1024, (("python", "fixture Python"),)),
    )
    monkeypatch.setattr(measurement, "resolve_revision", lambda checkout, _reference: ("b" if checkout.name == "baseline" else "a") * 40)
    # Publication checks the original measured current inputs, never a later host.
    for name in ("src", "benches"):
        shutil.copytree(tmp_path / "current" / name, tmp_path / name)
    (tmp_path / "Cargo.toml").write_bytes('[package]\nname = "delaunay"\nversion = "0.8.3"\n'.replace("\n", newline).encode("utf-8"))
    (tmp_path / "README.md").write_bytes(
        "prefix\n<!-- PERFORMANCE_RELEASE_TABLE:BEGIN -->\nold snapshot\n<!-- PERFORMANCE_RELEASE_TABLE:END -->\nsuffix\n".replace("\n", newline).encode()
    )
    revisions = model_source_reads(tmp_path, monkeypatch, inaugural=inaugural)
    # Read-only Git/ref/provider boundaries are modeled; no repository is created.
    if scenario == "paired":
        monkeypatch.setattr(performance_release, "select_measurement_pair", lambda *_args, **_kwargs: (pair, True))
    else:

        def read(endpoint: str, *, repository: str) -> object:
            assert repository == benchmark_history.REPOSITORY
            if endpoint == "git/ref/tags/v0.8.2":
                return {"ref": "refs/tags/v0.8.2", "object": {"type": "commit", "sha": "b" * 40}}
            assert endpoint == "releases?per_page=100&page=1", endpoint
            return [{"id": 1, "tag_name": "v0.8.2", "published_at": "2026-01-01T00:00:00Z", "draft": False, "prerelease": False}]

        monkeypatch.setattr(release_validation, "api", read)
        monkeypatch.setattr(release_interfaces, "api", read)
    monkeypatch.setattr(performance_release, "resolve_revision", lambda _root, ref: ("b" if ref == pair.baseline else "a") * 40)
    monkeypatch.setattr(performance_release, "run_git_bytes", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, b"", b""))
    return plan, revisions


@pytest.mark.usefixtures("publication_git")
@pytest.mark.parametrize(("newline", "scenario"), [("\n", "paired"), ("\r\n", "paired"), ("\n", "initial"), ("\n", "successor")])
def test_consumer_preparation_strict_promotion_and_readme_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, newline: str, scenario: str) -> None:
    """Execute the real report/README declarations over synthetic native observations."""
    plan, revisions = publication_history(tmp_path, monkeypatch, newline, scenario)
    settings = load_performance_release(tmp_path, "tooling/performance-release.toml")
    inaugural = scenario == "initial"
    record = prepare_performance(tmp_path, settings)
    identities = {"current": ("v0.8.3", "a" * 40)}
    if not inaugural:
        identities["baseline"] = ("v0.8.2", "b" * 40)
    assert record.identities == identities
    owner = acquire_owned_fixture(tmp_path, monkeypatch, phases=len(identities))
    retained = load_evidence(owner / "run.json", owner / "evidence.json")
    run = validate_run_policy(retained, plan, release=True)
    if inaugural:
        assert isinstance(run, SuiteRun)
        assert run.series_baseline
        observations = run.observations
    else:
        assert isinstance(run, ScheduledRun)
        trial = select_trial(retained, 1)
        assert not comparison_incompatibilities(trial, ("baseline", "tds_new_2d/tds_new/500"), ("current", "tds_new_2d/tds_new/500"))
        observations = parse_suite_run(trial).observations
    assert len(observations) == len(identities)
    assert all(len(sample.cases) == 173 for _suite, _phase, sample, _source in observations)
    shutil.rmtree(tmp_path / "baseline")
    shutil.rmtree(tmp_path / "current")
    (tmp_path / settings.payload).unlink()
    (tmp_path / settings.manifest).unlink()
    assert not (tmp_path / "docs/assets/bench/release-performance.csv").exists()
    publication = load_readme_plan(tmp_path, settings)
    publish_publication(publication)
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("prefix\n")
    assert readme.endswith("\nsuffix\n")
    assert ("Baseline v0.8.2" in readme) == (not inaugural)
    assert "Current v0.8.3" in readme
    measurements = "100<br>[90, 110]" if inaugural else "100<br>[90, 110] | 100<br>[90, 110] | 1"
    assert f"| 5D construction (12 vertices) | {measurements} |" in readme.splitlines()
    assert ("Baseline / current" in readme) == (not inaugural)
    count = len(identities)
    assert f"{4 * count} of {173 * count} release-signal measurements shown ({169 * count} omitted)." in readme
    assert f"working-tree snapshot based on commit {'a' * 40}" in readme
    measured = next(source for _, phase, _, source in observations if phase == "current")
    assert f"measured source SHA-256 {measured.source_sha256}" in " ".join(readme.split())
    assert (tmp_path / "docs/assets/bench/release-performance.csv").is_file()
    run_command(
        "uv",
        [
            "run",
            "--locked",
            "--no-sync",
            "--group",
            "dev",
            "research-repo-tools",
            "toolchain",
            "run",
            "--",
            "rumdl",
            "check",
            "--config",
            str(ROOT / "pyproject.toml"),
            "--no-cache",
            str(tmp_path / "README.md"),
        ],
        cwd=ROOT,
    )
    assert not load_readme_plan(tmp_path, settings).changed_paths
    if newline == "\n":
        assert_final_candidate_binding(tmp_path, owner, revisions, monkeypatch)
    assert_stale_publication_rejected(tmp_path)


def assert_stale_publication_rejected(tmp_path: Path) -> None:
    """Keep the reviewed README and CSV intact if scientific source changes after planning."""
    settings = load_performance_release(tmp_path, "tooling/performance-release.toml")
    stale = load_readme_plan(tmp_path, settings)
    outputs = (tmp_path / "README.md", tmp_path / "docs/assets/bench/release-performance.csv")
    previous = [path.read_bytes() for path in outputs]
    (tmp_path / "src/lib.rs").write_text("// changed after measurement\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from measured inputs"):
        load_readme_plan(tmp_path, settings)
    assert [path.read_bytes() for path in outputs] == previous
    with pytest.raises(ValueError, match="changed after planning"):
        publish_publication(stale)
    assert [path.read_bytes() for path in outputs] == previous
