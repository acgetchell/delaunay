//! Explicit, single-purpose benchmark diagnostics. Ordinary arguments remain with Criterion.

#![forbid(unsafe_code)]

use std::{
    ffi::OsString,
    num::{NonZeroUsize, ParseIntError},
};

/// A rejected diagnostic invocation, before starting any benchmark workload.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DiagnosticArgumentError {
    #[error("benchmark argument {position} must be valid UTF-8")]
    NonUtf8 { position: usize },
    #[error("expected --count-calls=2, 3, 4 or 5, got {argument:?}")]
    CallDimension { argument: String },
    #[error("use --count-calls alone, once per invocation")]
    MixedCallProfile,
    #[error("expected a construction filter, got {argument:?}")]
    ConstructionFilter { argument: String },
    #[error("expected a positive seed search limit, got {argument:?}: {source}")]
    SeedLimit {
        argument: String,
        #[source]
        source: ParseIntError,
    },
    #[error("expected --discover-seeds [filter] [limit]")]
    ExtraDiscoveryArgument,
    #[error("expected --export-metrics [filter]")]
    ExtraExportArgument,
}

/// A single dimension per profiling process keeps thread-local counts comparable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfileDimension {
    D2,
    D3,
    D4,
    D5,
}

/// Construction diagnostics never enter Criterion's measurement loop.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConstructionTask {
    DiscoverSeeds { limit: NonZeroUsize },
    ExportMetrics,
}

/// Only a complete standalone request can bypass Criterion.
#[derive(Debug, Eq, PartialEq)]
pub enum Diagnostic {
    CallProfile(ProfileDimension),
    Construction {
        task: ConstructionTask,
        filter: String,
    },
}

impl Diagnostic {
    /// Parse arguments following the executable name, including Cargo's optional suffix.
    pub fn parse(
        args: impl IntoIterator<Item = OsString>,
    ) -> Result<Option<Self>, DiagnosticArgumentError> {
        let mut args = args
            .into_iter()
            .enumerate()
            .map(|(index, arg)| {
                arg.into_string()
                    .map_err(|_| DiagnosticArgumentError::NonUtf8 {
                        position: index + 1,
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if args.last().is_some_and(|arg| arg == "--bench") {
            args.pop();
        }
        let mut args = args.into_iter();
        let Some(first) = args.next() else {
            return Ok(None);
        };
        let task = match first.as_str() {
            "--discover-seeds" | "--export-metrics" => first,
            "--count-calls" => {
                return Err(DiagnosticArgumentError::CallDimension { argument: first });
            }
            flag if flag.starts_with("--count-calls=") => {
                if args.next().is_some() {
                    return Err(DiagnosticArgumentError::MixedCallProfile);
                }
                let dimension = match flag {
                    "--count-calls=2" => ProfileDimension::D2,
                    "--count-calls=3" => ProfileDimension::D3,
                    "--count-calls=4" => ProfileDimension::D4,
                    "--count-calls=5" => ProfileDimension::D5,
                    _ => return Err(DiagnosticArgumentError::CallDimension { argument: first }),
                };
                return Ok(Some(Self::CallProfile(dimension)));
            }
            _ => return Ok(None),
        };
        let filter = args.next().unwrap_or_default();
        if filter.starts_with('-') {
            return Err(DiagnosticArgumentError::ConstructionFilter { argument: filter });
        }
        let task = if task == "--discover-seeds" {
            let argument = args.next().unwrap_or_else(|| "2000".to_owned());
            let limit = argument
                .parse()
                .map_err(|source| DiagnosticArgumentError::SeedLimit { argument, source })?;
            if args.next().is_some() {
                return Err(DiagnosticArgumentError::ExtraDiscoveryArgument);
            }
            ConstructionTask::DiscoverSeeds { limit }
        } else {
            if args.next().is_some() {
                return Err(DiagnosticArgumentError::ExtraExportArgument);
            }
            ConstructionTask::ExportMetrics
        };
        Ok(Some(Self::Construction { task, filter }))
    }
}
