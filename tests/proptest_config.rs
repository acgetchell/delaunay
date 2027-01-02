#![forbid(unsafe_code)]

//! Integration tests for suite-specific Proptest case-count defaults.

#[macro_use]
#[path = "common/proptest_config.rs"]
mod proptest_config;

use proptest::prelude::*;
use proptest::test_runner::Config as ProptestConfig;
use proptest_config::{REPOSITORY_DEFAULT_CASES, repository_default, with_default_cases};

use std::cell::Cell;
use std::env;
use std::process::Command;

const CHILD_EXPECTED_CASES: &str = "DELAUNAY_PROPTEST_CONFIG_CHILD_EXPECTED_CASES";
const REPOSITORY_WRAPPER_TEST: &str = "repository_wrapper_runs_with_shared_configuration";
const LOCAL_DEFAULT_CASES: u32 = 12;

thread_local! {
    static CASES_RUN: Cell<u32> = const { Cell::new(0) };
}

repo_proptest! {
    fn count_repository_cases(_value in any::<u8>()) {
        CASES_RUN.set(CASES_RUN.get() + 1);
    }
}

repo_proptest! {
    #![proptest_config(with_default_cases(LOCAL_DEFAULT_CASES))]
    fn count_suite_cases(_value in any::<u8>()) {
        CASES_RUN.set(CASES_RUN.get() + 1);
    }
}

#[test]
fn repository_wrapper_runs_with_shared_configuration() {
    assert_cases_in_isolated_process(
        REPOSITORY_WRAPPER_TEST,
        repository_default,
        count_repository_cases,
        env::var("PROPTEST_CASES").ok().as_deref(),
        repository_default().cases,
    );
}

#[test]
fn zero_cases_cannot_silently_disable_properties() {
    assert_invalid_cases("0");
}

#[test]
fn malformed_cases_cannot_silently_select_a_different_budget() {
    for raw in ["", "-1", "32x", "4294967296"] {
        assert_invalid_cases(raw);
    }
}

fn isolated_test(test_name: &str) -> Command {
    let executable = env::current_exe().expect("current integration-test executable");
    let mut command = Command::new(executable);
    command.args(["--exact", test_name, "--nocapture"]);
    command
}

#[test]
fn case_counting_works_with_fork_and_timeout_overrides() {
    for (fork, timeout) in [("true", "0"), ("false", "10000")] {
        let output = isolated_test(REPOSITORY_WRAPPER_TEST)
            .env("PROPTEST_CASES", "3")
            .env("PROPTEST_FORK", fork)
            .env("PROPTEST_TIMEOUT", timeout)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "case counting failed with fork={fork}, timeout={timeout}: {output:?}"
        );
    }
}

fn assert_invalid_cases(raw: &str) {
    let output = isolated_test(REPOSITORY_WRAPPER_TEST)
        .env("PROPTEST_CASES", raw)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success()
            && stderr.contains("PROPTEST_CASES")
            && stderr.contains("positive"),
        "case count {raw:?} must be rejected explicitly: {output:?}"
    );
}

/// Reads the repository declaration without adding a TOML parser dependency to
/// the integration-test support surface.
fn declared_repository_default_cases() -> u32 {
    include_str!("../proptest.toml")
        .lines()
        .find_map(|line| line.strip_prefix("cases = "))
        .expect("proptest.toml must declare `cases = <u32>`")
        .parse()
        .expect("the proptest.toml case count must be a valid u32")
}

/// Runs each precedence check in a fresh process so Proptest reads the intended
/// environment before its default configuration is cached.
fn assert_cases_in_isolated_process(
    test_name: &str,
    config: fn() -> ProptestConfig,
    exercise: fn(),
    proptest_cases: Option<&str>,
    expected_cases: u32,
) {
    if let Some(expected_cases) = env::var_os(CHILD_EXPECTED_CASES) {
        let expected_cases = expected_cases
            .to_string_lossy()
            .parse::<u32>()
            .expect("child expected case count must be a valid u32");
        assert_eq!(config().cases, expected_cases);
        CASES_RUN.set(0);
        exercise();
        assert_eq!(CASES_RUN.get(), expected_cases);
        println!("verified {expected_cases} generated cases");
        return;
    }

    let mut command = isolated_test(test_name);
    command
        // Only the counting probes require each case to run on the thread
        // that reads CASES_RUN. A nonzero timeout also enables forking.
        .env_remove("PROPTEST_FORK")
        .env_remove("PROPTEST_TIMEOUT")
        .env(CHILD_EXPECTED_CASES, expected_cases.to_string());
    if let Some(proptest_cases) = proptest_cases {
        command.env("PROPTEST_CASES", proptest_cases);
    } else {
        command.env_remove("PROPTEST_CASES");
    }

    let output = command
        .output()
        .expect("the isolated integration-test process must run");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout)
                .contains(&format!("verified {expected_cases} generated cases")),
        "isolated case-count check failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn repository_default_matches_toml_declaration() {
    assert_eq!(
        REPOSITORY_DEFAULT_CASES,
        declared_repository_default_cases()
    );
}

#[test]
fn repository_default_applies_without_proptest_cases() {
    assert_cases_in_isolated_process(
        "repository_default_applies_without_proptest_cases",
        repository_default,
        count_repository_cases,
        None,
        REPOSITORY_DEFAULT_CASES,
    );
}

#[test]
fn suite_default_applies_without_proptest_cases() {
    assert_cases_in_isolated_process(
        "suite_default_applies_without_proptest_cases",
        || with_default_cases(LOCAL_DEFAULT_CASES),
        count_suite_cases,
        None,
        LOCAL_DEFAULT_CASES,
    );
}

#[test]
fn proptest_cases_takes_precedence_over_suite_default() {
    const OVERRIDE_CASES: u32 = 37;
    assert_cases_in_isolated_process(
        "proptest_cases_takes_precedence_over_suite_default",
        || with_default_cases(LOCAL_DEFAULT_CASES),
        count_suite_cases,
        Some("37"),
        OVERRIDE_CASES,
    );
}
