//! Rejection summaries shared by the property test binaries.

#![forbid(unsafe_code)]

use std::fmt::Debug;

/// Keep failure context available even when the subscriber filters every event.
///
/// # Panics
///
/// Panics with the rejection summary and original error when the property fails.
pub fn report_cases(
    property: &str,
    target_cases: u32,
    generated: usize,
    accepted: usize,
    stats: &impl Debug,
    result: Result<(), impl Debug>,
) {
    let rate = (accepted as u128 * 10_000) / generated.max(1) as u128;
    let rejected_total = generated.saturating_sub(accepted);
    tracing::debug!(
        target: "delaunay::proptest::rejects",
        property, target_cases, generated, accepted, rejected_total,
        acceptance_rate = %format_args!("{}.{:02}%", rate / 100, rate % 100),
        ?stats,
        "property case summary"
    );
    if let Err(error) = result {
        panic!(
            "{property} failed with target_cases={target_cases}, rejected_total={rejected_total}, \
             acceptance_rate={}.{:02}%, {stats:?}\n{error:?}",
            rate / 100,
            rate % 100
        );
    }
}
