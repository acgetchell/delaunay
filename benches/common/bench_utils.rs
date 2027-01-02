//! Shared benchmark setup helpers for fatal setup failures.
//!
//! Criterion benchmark targets cannot return [`Result`] from ordinary setup
//! helpers. These adapters keep benchmark setup code concise while preserving
//! the original error message from fallible constructors and setup routines.

#![forbid(unsafe_code)]

use std::{env, fmt::Display, num::NonZeroUsize, process, str::FromStr};

/// Salt shared by the fixed location and clone workloads.
pub const SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// Derive a deterministic, dimension-specific seed for one benchmark case.
#[must_use]
pub fn seed_for_case<const D: usize>(requested_vertices: usize, seed_base: u64) -> u64 {
    let vertices = u64::try_from(requested_vertices).or_abort();
    let dimension = u64::try_from(D).or_abort();
    seed_base ^ vertices.wrapping_mul(SEED_SALT) ^ dimension.rotate_left(32)
}

/// Only an absent setting selects the default workload.
pub fn setting<T: FromStr>(name: &str, default: T) -> T
where
    T::Err: Display,
{
    parse_setting(name, default, str::parse)
}

/// Parse an explicit override before any measurements use it.
pub fn parse_setting<T, E: Display>(
    name: &str,
    default: T,
    parse: impl FnOnce(&str) -> Result<T, E>,
) -> T {
    match env::var(name) {
        Ok(raw) => parse(raw.trim()).unwrap_or_else(|error| {
            abort_benchmark(format_args!("invalid {name}={raw:?}: {error}"))
        }),
        Err(env::VarError::NotPresent) => default,
        Err(error) => abort_benchmark(format_args!("invalid {name}: {error}")),
    }
}

/// Parses the nonzero retry count in a fixed benchmark policy.
#[must_use]
pub fn retry_attempts(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap_or_else(|| abort_benchmark("retry count must be positive"))
}

/// Prints fatal setup or measured-operation failures regardless of logging configuration.
pub fn abort_benchmark(message: impl Display) -> ! {
    eprintln!("benchmark failed: {message}");
    process::exit(1);
}

/// Converts fallible [`Result`] benchmark setup values into abort-on-failure values.
pub trait OrAbort {
    /// The successful setup value.
    type Output;

    /// Returns the setup value or aborts the benchmark with the underlying error.
    fn or_abort(self) -> Self::Output;
}

impl<T, E: Display> OrAbort for Result<T, E> {
    type Output = T;

    fn or_abort(self) -> Self::Output {
        match self {
            Ok(value) => value,
            Err(error) => abort_benchmark(error),
        }
    }
}

/// Converts optional [`Option`] benchmark setup values into abort-on-missing values.
pub trait OrAbortWithContext {
    /// The successful setup value.
    type Output;

    /// Returns the setup value or aborts the benchmark with context.
    fn or_abort(self, context: impl Display) -> Self::Output;
}

impl<T> OrAbortWithContext for Option<T> {
    type Output = T;

    fn or_abort(self, context: impl Display) -> Self::Output {
        self.unwrap_or_else(|| abort_benchmark(context))
    }
}
