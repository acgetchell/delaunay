//! Text formats shared by the profiling benchmarks and large-scale debug tests.

#![forbid(unsafe_code)]

use std::num::ParseIntError;

/// An explicit seed must fit in a `u64`, in decimal or prefixed hexadecimal.
pub fn parse_seed(raw: &str) -> Result<u64, ParseIntError> {
    let raw = raw.trim();
    raw.strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        // from_str_radix accepts a leading '+'. Only strip a prefix followed
        // by a digit so an internal sign stays invalid in the original input.
        .filter(|hex| hex.as_bytes().first().is_some_and(u8::is_ascii_hexdigit))
        .map_or_else(|| raw.parse(), |hex| u64::from_str_radix(hex, 16))
}

/// A setting is neither an enabled nor a disabled flag.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("expected a boolean flag (1/0, true/false, yes/no, on/off or empty)")]
pub struct InvalidFlag;

/// Empty flags are disabled. Unrecognized words must never opt into a mode.
pub fn parse_flag(raw: &str) -> Result<bool, InvalidFlag> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "" | "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(InvalidFlag),
    }
}
