//! Scope each benchmark subscriber to setup, before Criterion enters the measured loop.

#![forbid(unsafe_code)]

use tracing::subscriber::with_default;
use tracing_subscriber::{EnvFilter, fmt};

/// Restore the previous dispatcher on return or unwind so even broad filters
/// cannot charge library trace formatting to later measurements.
pub fn with_setup_logging(filter: EnvFilter, setup: impl FnOnce()) {
    let subscriber = fmt().with_env_filter(filter).finish();
    with_default(subscriber, setup);
}

/// Interpret process logging preferences only in the benchmark harness.
#[must_use]
pub fn setup_filter() -> EnvFilter {
    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
}
