#![forbid(unsafe_code)]

//! Parse stress options once and expose only validated commands and run settings.

use std::{num::NonZeroUsize, path::PathBuf};

use clap::{Parser, ValueEnum};

use super::{
    PachnerStressArtifacts, PachnerStressCountArgument, PachnerStressError, run_pachner_stress,
};
use crate::vertex_count::check_vertex_capacity;

const DEFAULT_3D_VERTICES: usize = 10_000;
const DEFAULT_4D_VERTICES: usize = 1_000;
const DEFAULT_ATTEMPTS: usize = 100_000;
const DEFAULT_KEY_REFRESH_EVERY: usize = 256;
const DEFAULT_RETRY_ATTEMPTS: usize = 24;
const DEFAULT_VALIDATE_EVERY: usize = 1_000;
const DEFAULT_VERTEX_GROWTH_DIVISOR: usize = 10;
const DEFAULT_VERTEX_SHRINK_DIVISOR: usize = 20;

/// Raw command-line arguments for the `pachner-stress` diagnostic binary.
#[derive(Debug, Parser)]
#[command(
    name = "pachner-stress",
    version,
    about = "Run validated Pachner-move stress diagnostics"
)]
struct PachnerStressArgs {
    /// Stress dimension.
    #[arg(long, value_enum, default_value = "3d")]
    dimension: PachnerStressDimension,
    /// Stress workload to execute.
    #[arg(long, value_enum, default_value = "round-trip")]
    mode: PachnerStressMode,
    /// Initial vertices (minimum 4 in 3D, 5 in 4D). Defaults to 10000 in 3D and 1000 in 4D.
    #[arg(long)]
    vertices: Option<usize>,
    /// Workload steps: a pair in round-trip mode or one proposal in random-walk mode.
    #[arg(long, default_value_t = DEFAULT_ATTEMPTS)]
    attempts: usize,
    /// Validation and progress-reporting cadence.
    #[arg(long, default_value_t = DEFAULT_VALIDATE_EVERY)]
    validate_every: usize,
    /// Cached-key refresh cadence.
    #[arg(long, default_value_t = DEFAULT_KEY_REFRESH_EVERY)]
    key_refresh_every: usize,
    /// Randomized construction retry attempts.
    #[arg(long, default_value_t = DEFAULT_RETRY_ATTEMPTS)]
    retry_attempts: usize,
    /// Random seed. Defaults to a dimension-specific seed.
    #[arg(long)]
    seed: Option<u64>,
    /// Stream periodic progress to a new or regular CSV file.
    #[arg(long)]
    progress_csv: Option<PathBuf>,
    /// Write the final JSON summary to a separate new or regular file.
    #[arg(long)]
    summary_json: Option<PathBuf>,
    /// Suppress stdout telemetry.
    #[arg(long)]
    quiet: bool,
}

impl PachnerStressArgs {
    /// Check the workload and reject conflicting artifact paths before starting the run.
    fn into_validated(self) -> Result<PachnerStressCommand, PachnerStressError> {
        let config = PachnerStressConfig::try_new(&self)?;
        let artifacts =
            PachnerStressArtifacts::try_new(self.progress_csv, self.summary_json, !self.quiet)?;
        Ok(PachnerStressCommand { config, artifacts })
    }
}

/// Opaque validated Pachner stress command accepted by the CLI dispatcher.
#[derive(Debug)]
pub struct PachnerStressCommand {
    config: PachnerStressConfig,
    artifacts: PachnerStressArtifacts,
}

impl PachnerStressCommand {
    /// Keep raw command-line values out of the dispatcher until all run settings are valid.
    pub(super) fn try_from_args() -> Result<Self, PachnerStressError> {
        PachnerStressArgs::parse().into_validated()
    }

    /// Execute the validated workload with its paired output destinations.
    pub(super) fn run(&self) -> Result<(), PachnerStressError> {
        run_pachner_stress(self.config, &self.artifacts).map(|_| ())
    }
}

/// Supported dimensions for the manual Pachner stress diagnostic.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum PachnerStressDimension {
    /// Three-dimensional Pachner stress case.
    #[value(name = "3d", alias = "3")]
    Three,
    /// Four-dimensional Pachner stress case.
    #[value(name = "4d", alias = "4")]
    Four,
}

impl PachnerStressDimension {
    /// Return the dimension as a const-generic runtime value for diagnostics.
    pub(super) const fn value(self) -> usize {
        match self {
            Self::Three => 3,
            Self::Four => 4,
        }
    }

    /// Return the label used in telemetry and artifact names.
    const fn label(self) -> &'static str {
        match self {
            Self::Three => "3d",
            Self::Four => "4d",
        }
    }

    /// Return the default vertex count for this dimension.
    const fn default_vertices(self) -> usize {
        match self {
            Self::Three => DEFAULT_3D_VERTICES,
            Self::Four => DEFAULT_4D_VERTICES,
        }
    }

    /// Return the default RNG seed for this dimension.
    const fn default_seed(self) -> u64 {
        match self {
            Self::Three => 0x0253_0000_0000_0003,
            Self::Four => 0x0253_0000_0000_0004,
        }
    }
}

/// Pachner stress workload selected by the CLI.
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum PachnerStressMode {
    /// Apply a forward move and immediately apply its inverse witness.
    #[value(name = "round-trip")]
    RoundTrip,
    /// Apply accepted valid moves over an evolving triangulation.
    #[value(name = "random-walk")]
    RandomWalk,
}

impl PachnerStressMode {
    /// Return the label used in telemetry and artifacts.
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::RoundTrip => "round-trip",
            Self::RandomWalk => "random-walk",
        }
    }
}

/// Configuration for one exact Pachner stress workload.
#[derive(Clone, Copy, Debug)]
pub struct PachnerStressConfig {
    mode: PachnerStressMode,
    dimension: PachnerStressDimension,
    vertex_count: NonZeroUsize,
    move_attempts: NonZeroUsize,
    validate_every: NonZeroUsize,
    key_refresh_every: NonZeroUsize,
    retry_attempts: NonZeroUsize,
    seed: u64,
}

impl PachnerStressConfig {
    /// Require positive counts and enough addressable vertices for a full simplex.
    /// Cap the validation interval at the run length so even short runs reach a checkpoint.
    fn try_new(args: &PachnerStressArgs) -> Result<Self, PachnerStressError> {
        let move_attempts = positive_nonzero(PachnerStressCountArgument::Attempts, args.attempts)?;
        let validate_every = positive_nonzero(
            PachnerStressCountArgument::ValidateEvery,
            args.validate_every,
        )?;
        let key_refresh_every = positive_nonzero(
            PachnerStressCountArgument::KeyRefreshEvery,
            args.key_refresh_every,
        )?;
        let retry_attempts = positive_nonzero(
            PachnerStressCountArgument::RetryAttempts,
            args.retry_attempts,
        )?;
        let dimension = args.dimension;
        let vertices = args
            .vertices
            .unwrap_or_else(|| dimension.default_vertices());
        let minimum = dimension.value() + 1;
        let vertex_count = NonZeroUsize::new(vertices)
            .filter(|count| count.get() >= minimum)
            .ok_or(PachnerStressError::TooFewVertices {
                dimension: dimension.value(),
                vertices,
                minimum,
            })?;
        match dimension {
            PachnerStressDimension::Three => check_vertex_capacity::<3>(vertex_count)?,
            PachnerStressDimension::Four => check_vertex_capacity::<4>(vertex_count)?,
        }
        Ok(Self {
            mode: args.mode,
            dimension,
            vertex_count,
            move_attempts,
            validate_every: validate_every.min(move_attempts),
            key_refresh_every,
            retry_attempts,
            seed: args.seed.unwrap_or_else(|| dimension.default_seed()),
        })
    }

    /// Select the const-generic driver for the validated dimension.
    pub(super) const fn dimension(self) -> PachnerStressDimension {
        self.dimension
    }

    /// Choose between paired inverse moves and a random walk.
    pub(super) const fn mode(self) -> PachnerStressMode {
        self.mode
    }

    /// Record the resolved seed so a run using dimension defaults can be replayed.
    pub(super) const fn seed(self) -> u64 {
        self.seed
    }

    /// Supply the validated starting size for random triangulation construction.
    pub(super) const fn vertex_count(self) -> NonZeroUsize {
        self.vertex_count
    }

    /// Redirect removals at 95% of the starting count, rounded up and bounded below by D + 1.
    pub(super) fn min_vertex_count(self) -> usize {
        let count = self.vertex_count.get();
        count
            .saturating_sub(count / DEFAULT_VERTEX_SHRINK_DIVISOR)
            .max(self.dimension.value() + 1)
    }

    /// Redirect insertions once the count grows by 10% (rounded down) or D + 1, whichever is larger.
    pub(super) fn max_vertex_count(self) -> usize {
        let count = self.vertex_count.get();
        let growth = (count / DEFAULT_VERTEX_GROWTH_DIVISOR).max(self.dimension.value() + 1);
        count.saturating_add(growth)
    }

    /// Positive number of workload steps in this exact workload.
    pub(super) const fn move_attempts(self) -> NonZeroUsize {
        self.move_attempts
    }

    /// Positive periodic validation cadence.
    pub(super) const fn validate_every(self) -> NonZeroUsize {
        self.validate_every
    }

    /// Positive cached-key refresh cadence.
    pub(super) const fn key_refresh_every(self) -> NonZeroUsize {
        self.key_refresh_every
    }

    /// Retry attempts for randomized Delaunay construction.
    pub(super) const fn retry_attempts(self) -> NonZeroUsize {
        self.retry_attempts
    }

    /// Stable dimension label written to telemetry and artifacts.
    pub(super) const fn label(self) -> &'static str {
        self.dimension.label()
    }
}

/// Convert a raw positive count into `NonZeroUsize`.
fn positive_nonzero(
    argument: PachnerStressCountArgument,
    value: usize,
) -> Result<NonZeroUsize, PachnerStressError> {
    NonZeroUsize::new(value).ok_or(PachnerStressError::NonPositive { argument, value })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PachnerStressCounters, StressValidationContext};

    #[test]
    fn positive_count_errors_preserve_typed_argument() {
        let error = positive_nonzero(PachnerStressCountArgument::ValidateEvery, 0)
            .expect_err("zero should fail positive-count validation");

        let PachnerStressError::NonPositive { argument, value } = error else {
            panic!("expected NonPositive error, got {error:?}");
        };
        assert_eq!(argument, PachnerStressCountArgument::ValidateEvery);
        assert_eq!(argument.to_string(), "--validate-every");
        assert_eq!(value, 0);
    }

    #[test]
    fn zero_vertices_preserve_typed_too_few_vertices_error() {
        let error = PachnerStressArgs::try_parse_from([
            "pachner-stress",
            "--mode",
            "round-trip",
            "--dimension",
            "3d",
            "--vertices",
            "0",
            "--attempts",
            "2",
            "--validate-every",
            "1",
            "--key-refresh-every",
            "7",
            "--retry-attempts",
            "4",
            "--seed",
            "42",
        ])
        .unwrap()
        .into_validated()
        .expect_err("zero vertices should fail Pachner stress validation");

        let PachnerStressError::TooFewVertices {
            dimension,
            vertices,
            minimum,
        } = error
        else {
            panic!("expected TooFewVertices error, got {error:?}");
        };
        assert_eq!(dimension, 3);
        assert_eq!(vertices, 0);
        assert_eq!(minimum, 4);
    }

    #[test]
    fn config_clamps_validate_every_to_move_attempts() {
        let config = PachnerStressArgs::try_parse_from([
            "pachner-stress",
            "--mode",
            "round-trip",
            "--dimension",
            "3d",
            "--vertices",
            "5",
            "--attempts",
            "2",
            "--validate-every",
            "100",
            "--key-refresh-every",
            "7",
            "--retry-attempts",
            "4",
            "--seed",
            "42",
        ])
        .unwrap()
        .into_validated()
        .expect("valid 3D Pachner stress config should build")
        .config;

        assert_eq!(config.vertex_count.get(), 5);
        assert_eq!(config.move_attempts().get(), 2);
        assert_eq!(config.validate_every().get(), 2);
        assert_eq!(config.key_refresh_every().get(), 7);
        assert_eq!(config.retry_attempts().get(), 4);
    }

    #[test]
    fn validation_diagnostics_identify_the_replay_seed_and_failed_step() {
        let config = PachnerStressArgs::try_parse_from([
            "pachner-stress",
            "--seed",
            "42",
            "--attempts",
            "2",
        ])
        .unwrap()
        .into_validated()
        .unwrap()
        .config;
        let initial = StressValidationContext::Initial { config };
        let progress = StressValidationContext::Progress {
            config,
            completed_steps: 1,
            counters: PachnerStressCounters {
                proposal_attempts: 2,
                accepted_mutations: 2,
                ..Default::default()
            },
        };

        assert!(initial.to_string().contains("seed=42"));
        let diagnostic = progress.to_string();
        assert!(diagnostic.contains("seed=42"));
        assert!(diagnostic.contains("completed_steps=1 configured_steps=2"));
        assert!(diagnostic.contains("proposal_attempts=2 accepted_mutations=2"));
    }

    #[test]
    fn attempts_accept_the_full_usize_domain_in_both_modes() {
        let maximum = usize::MAX.to_string();
        for mode in ["round-trip", "random-walk"] {
            let args = PachnerStressArgs::try_parse_from([
                "pachner-stress",
                "--mode",
                mode,
                "--vertices",
                "4",
                "--attempts",
                maximum.as_str(),
            ])
            .expect("usize::MAX should parse as a raw attempt count");
            let command = args
                .into_validated()
                .expect("usize::MAX should remain valid through semantic parsing");

            assert_eq!(command.config.move_attempts().get(), usize::MAX);
        }
    }
}
