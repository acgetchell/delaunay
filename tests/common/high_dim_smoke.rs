//! Shared admission, construction and reporting for high-dimensional smoke cases.

#![forbid(unsafe_code)]

use super::proptest_config::with_default_cases;
use super::proptest_tracing::report_cases;
use super::vertex_count::unique_vertex_count;
use delaunay::prelude::construction::Vertex;
use proptest::strategy::Strategy;
use proptest::test_runner::{Config, TestCaseError, TestCaseResult, TestRunner};
use std::{cell::RefCell, fmt::Debug};

#[derive(Debug, Default)]
struct SmokeStats {
    generated: usize,
    accepted: usize,
    rejected_too_few_unique: usize,
    construction_failures: usize,
}

/// Only insufficient distinct coordinates justify rejecting a generated case.
///
/// # Panics
///
/// Panics on a failed property or when the requested case count is not reached.
pub fn run<T, E: Debug, const D: usize>(
    property: &str,
    strategy: &impl Strategy<Value = Vec<Vertex<(), D>>>,
    build: impl Fn(&[Vertex<(), D>]) -> Result<T, E>,
    check: impl Fn(&T) -> TestCaseResult,
) {
    let config = Config {
        max_shrink_iters: 16,
        ..with_default_cases(6)
    };
    let target_cases = config.cases;
    let mut runner = TestRunner::new(config);
    let stats = RefCell::new(SmokeStats::default());
    let result = runner.run(strategy, |vertices| {
        let mut stats = stats.borrow_mut();
        stats.generated += 1;
        if unique_vertex_count(&vertices) <= D {
            stats.rejected_too_few_unique += 1;
            return Err(TestCaseError::reject(format!(
                "{D}D: fewer than {} coordinate-distinct generated vertices",
                D + 1
            )));
        }
        let dt = build(&vertices).map_err(|error| {
            stats.construction_failures += 1;
            TestCaseError::fail(format!(
                "{property}: construction failed after admission: {error:?}"
            ))
        })?;
        check(&dt)?;
        stats.accepted += 1;
        Ok(())
    });
    let stats = stats.into_inner();
    report_cases(
        property,
        target_cases,
        stats.generated,
        stats.accepted,
        &stats,
        result,
    );
    assert_eq!(
        stats.accepted,
        usize::try_from(target_cases).expect("configured proptest case count should fit usize"),
        "{property} should accept every configured case after input admission"
    );
}
