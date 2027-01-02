//! Shared case budgets for property tests and local overrides.

#![forbid(unsafe_code)]

use proptest::test_runner::Config as ProptestConfig;
use std::{env, num::NonZeroU32};

/// Repository-wide fallback for property tests without a narrower local budget.
pub const REPOSITORY_DEFAULT_CASES: u32 = 32;

/// Applies the repository fallback to an otherwise unconfigured `proptest!` block.
pub fn repository_default() -> ProptestConfig {
    with_default_cases(REPOSITORY_DEFAULT_CASES)
}

/// Preserves a suite-specific local default while honoring `PROPTEST_CASES`.
pub fn with_default_cases(default_cases: u32) -> ProptestConfig {
    // Proptest itself warns and falls back to its cached default on malformed
    // overrides. A repository test run must use the requested budget or fail.
    let cases = match env::var("PROPTEST_CASES") {
        Ok(raw) => raw.parse::<NonZeroU32>().ok(),
        Err(env::VarError::NotPresent) => NonZeroU32::new(default_cases),
        Err(env::VarError::NotUnicode(_)) => None,
    };
    ProptestConfig {
        cases: cases.expect("PROPTEST_CASES must be a positive u32").get(),
        ..ProptestConfig::default()
    }
}

/// Gives every integration property a repository fallback while preserving
/// explicit suite configuration and Proptest's environment overrides.
macro_rules! repo_proptest {
    (#![proptest_config($config:expr)] $($tokens:tt)*) => {
        ::proptest::proptest! {
            #![proptest_config($config)]
            $($tokens)*
        }
    };
    ($($tokens:tt)*) => {
        ::proptest::proptest! {
            #![proptest_config($crate::proptest_config::repository_default())]
            $($tokens)*
        }
    };
}
