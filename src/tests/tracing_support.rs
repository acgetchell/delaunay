//! Scoped subscriber shared by unit, integration and property tests.

#![forbid(unsafe_code)]

use tracing::dispatcher::DefaultGuard;
use tracing::subscriber::set_default;
use tracing_subscriber::{EnvFilter, fmt};

/// Read the harness filter for this test and restore the caller's dispatcher on drop.
#[must_use = "keep the guard alive for the test operation"]
#[expect(
    clippy::redundant_pub_crate,
    reason = "integration tests include this module directly and the library re-exports the helper across test modules"
)]
pub(crate) fn test_tracing(fallback: &str) -> DefaultGuard {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(fallback));
    let subscriber = fmt().with_env_filter(filter).with_test_writer().finish();
    set_default(subscriber)
}
