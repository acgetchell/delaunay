#![forbid(unsafe_code)]
#![deny(dead_code_pub_in_binary)]

//! Standalone validated Pachner-move stress diagnostic.

#[path = "../shared/cli_output.rs"]
mod cli_output;
mod config;
#[path = "../shared/vertex_count.rs"]
mod vertex_count;

use crate::{
    cli_output::{
        ArtifactOutputError, ArtifactPath, ArtifactPathIdentity, artifact_path_identity,
        exit_with_error, write_json_output,
    },
    config::{
        PachnerStressCommand, PachnerStressConfig, PachnerStressDimension, PachnerStressMode,
    },
    vertex_count::VertexCapacityError,
};
use delaunay::{
    InvariantError,
    flips::{FlipEdgeAdjacencyError, FlipFailureKind},
    prelude::{
        construction::{
            ConstructionOptions, DelaunayTriangulationBuilder,
            DelaunayTriangulationConstructionError, RetryPolicy, TopologyGuarantee, Vertex, vertex,
        },
        generators::{RandomPointGenerationError, generate_random_points_in_range_seeded},
        geometry::{CoordinateRange, CoordinateRangeError, ExactPredicates, RobustKernel},
        pachner::{
            EdgeKey, FacetHandle, FlipError, PachnerMove, PachnerMoveResult, PachnerMoves,
            RidgeHandle, SimplexKey, TriangleHandle, TriangleHandleError, VertexKey,
        },
        query::QueryError,
        tds::{FacetError, TdsError},
        triangulation::Triangulation,
    },
    vertices_from_points,
};

use num_traits::ToPrimitive;
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
use serde::Serialize;

use std::{
    fmt::{self, Display},
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    process::{self, ExitCode},
    time::Instant,
};

type PachnerStressTriangulation<const D: usize> = Triangulation<RobustKernel<f64>, (), (), D>;

const PACHNER_STRESS_VALIDATION_SCOPE_LABEL: &str = "topology";
const PACHNER_STRESS_EXPORT_SCHEMA: &str = "delaunay.pachner_stress";
const PACHNER_STRESS_EXPORT_SCHEMA_VERSION: u32 = 2;
const ARTIFACT_COLLISION_PROBE_ATTEMPTS: u32 = 128;

fn main() -> ExitCode {
    PachnerStressCommand::try_from_args()
        .and_then(|command| command.run())
        .map_or_else(exit_with_error, |()| ExitCode::SUCCESS)
}

/// Positive count arguments validated by the Pachner stress diagnostic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
enum PachnerStressCountArgument {
    /// Configured workload steps.
    Attempts,
    /// Validation and progress-reporting cadence.
    ValidateEvery,
    /// Cached-key refresh cadence.
    KeyRefreshEvery,
    /// Randomized construction retry attempts.
    RetryAttempts,
}

/// Stress move context for an inserted-face arity diagnostic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
enum PachnerStressInsertedFaceContext {
    /// Any forward move whose inserted face should determine an inverse move.
    ForwardMove,
    /// The edge witness expected after a k=2 forward move.
    K2Move,
}

impl Display for PachnerStressInsertedFaceContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::ForwardMove => "forward Pachner move",
            Self::K2Move => "k=2",
        };
        f.write_str(label)
    }
}

/// Expected inserted-face arity for a stress move witness.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
enum PachnerStressInsertedFaceArity {
    /// A forward move must insert a vertex, edge, or triangle for supported inverses.
    InvertibleForwardMove,
    /// A k=2 forward move must insert an edge.
    Edge,
}

impl Display for PachnerStressInsertedFaceArity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::InvertibleForwardMove => "1, 2, or 3",
            Self::Edge => "2",
        };
        f.write_str(label)
    }
}

impl PachnerStressCountArgument {
    /// Return the CLI flag spelling used in user-facing diagnostics.
    const fn as_str(self) -> &'static str {
        match self {
            Self::Attempts => "--attempts",
            Self::ValidateEvery => "--validate-every",
            Self::KeyRefreshEvery => "--key-refresh-every",
            Self::RetryAttempts => "--retry-attempts",
        }
    }
}

impl Display for PachnerStressCountArgument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Filesystem operation used to compare exact missing artifact names.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
enum PachnerStressArtifactProbeOperation {
    /// Create the isolated probe directory.
    CreateDirectory,
    /// Create parent directories for the first exact suffix.
    CreateParent,
    /// Create the first exact suffix as a file.
    CreateFile,
    /// Inspect whether the second exact suffix resolves.
    InspectAlias,
    /// Compare two resolved probe entries.
    CompareIdentity,
    /// Remove the isolated probe directory.
    RemoveDirectory,
}

impl Display for PachnerStressArtifactProbeOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::CreateDirectory => "create probe directory",
            Self::CreateParent => "create probe parent",
            Self::CreateFile => "create probe file",
            Self::InspectAlias => "inspect probe alias",
            Self::CompareIdentity => "compare probe identity",
            Self::RemoveDirectory => "remove probe directory",
        };
        f.write_str(label)
    }
}

/// Artifact paths and stdout behavior for one diagnostic run.
#[derive(Debug)]
struct PachnerStressArtifacts {
    progress_csv: Option<ArtifactPath>,
    summary_json: Option<ArtifactPath>,
    stdout: bool,
}

impl PachnerStressArtifacts {
    /// Build a validated artifact configuration for one diagnostic run.
    fn try_new(
        progress_csv: Option<PathBuf>,
        summary_json: Option<PathBuf>,
        stdout: bool,
    ) -> Result<Self, PachnerStressError> {
        let progress_csv = progress_csv.map(ArtifactPath::try_new).transpose()?;
        let summary_json = summary_json.map(ArtifactPath::try_new).transpose()?;
        if let (Some(progress_csv), Some(summary_json)) = (&progress_csv, &summary_json)
            && artifact_paths_conflict(progress_csv, summary_json)?
        {
            return Err(PachnerStressError::DuplicateArtifactPath {
                progress_path: progress_csv.as_path().to_owned(),
                summary_path: summary_json.as_path().to_owned(),
            });
        }

        Ok(Self {
            progress_csv,
            summary_json,
            stdout,
        })
    }
}

/// The sampler caches handles between refreshes. A cached candidate may no
/// longer exist, or the proposed local replacement may be inadmissible.
fn expected_candidate_rejection(error: &FlipError) -> bool {
    // A boundary edge can have the right number of incident simplices but
    // an open link. Missing or inconsistent incidence records remain fatal.
    if let FlipError::InvalidEdgeAdjacency { reason } = error {
        return matches!(
            reason.as_ref(),
            FlipEdgeAdjacencyError::InvalidOppositeVertexIncidence { .. }
        );
    }
    expected_candidate_kind(FlipFailureKind::from(error))
}

const fn expected_candidate_kind(kind: FlipFailureKind) -> bool {
    matches!(
        kind,
        FlipFailureKind::BoundaryFacet
            | FlipFailureKind::MissingSimplex
            | FlipFailureKind::MissingVertex
            | FlipFailureKind::InvalidRidgeMultiplicity
            | FlipFailureKind::InvalidEdgeMultiplicity
            | FlipFailureKind::InvalidTriangleMultiplicity
            | FlipFailureKind::InvalidVertexMultiplicity
            | FlipFailureKind::DegenerateSimplex
            | FlipFailureKind::K1InsertionOutsideSimplex
            | FlipFailureKind::NegativeOrientation
            | FlipFailureKind::DuplicateSimplex
            | FlipFailureKind::NonManifoldFacet
            | FlipFailureKind::InsertedSimplexAlreadyExists
    )
}

/// Compare artifact destinations without normalizing their exact component names.
fn artifact_paths_conflict(
    first: &ArtifactPath,
    second: &ArtifactPath,
) -> Result<bool, PachnerStressError> {
    let first_identity = artifact_path_identity(first.as_path())?;
    let second_identity = artifact_path_identity(second.as_path())?;
    // An output file cannot serve as the other output's parent directory.
    let first_path = first_identity
        .existing_prefix
        .join(&first_identity.missing_suffix);
    let second_path = second_identity
        .existing_prefix
        .join(&second_identity.missing_suffix);
    if first_path.starts_with(&second_path) || second_path.starts_with(&first_path) {
        return Ok(true);
    }
    // create_dir_all must create even a missing component later canceled by
    // '..'. Never let it create a directory at the other output's path.
    for (artifact, other, target) in [
        (first, &second_path, &second_identity),
        (second, &first_path, &first_identity),
    ] {
        for parent in artifact.as_path().ancestors().skip(1) {
            if parent.file_name().is_some() && parent.parent().is_some() {
                let identity = artifact_path_identity(parent)?;
                if identity
                    .existing_prefix
                    .join(&identity.missing_suffix)
                    .starts_with(other)
                    || (!identity.missing_suffix.as_os_str().is_empty()
                        && identity.missing_suffix.components().count()
                            == target.missing_suffix.components().count()
                        && existing_prefixes_match(&identity, target)?
                        && probe_missing_artifact_collision(
                            &identity.existing_prefix,
                            &identity.missing_suffix,
                            &target.missing_suffix,
                        )?)
                {
                    return Ok(true);
                }
            }
        }
    }
    if first_identity.missing_suffix.as_os_str().is_empty()
        || second_identity.missing_suffix.as_os_str().is_empty()
    {
        return Ok(first_identity.missing_suffix.as_os_str().is_empty()
            && second_identity.missing_suffix.as_os_str().is_empty()
            && existing_prefixes_match(&first_identity, &second_identity)?);
    }
    if !existing_prefixes_match(&first_identity, &second_identity)? {
        return Ok(false);
    }
    probe_missing_artifact_collision(
        &first_identity.existing_prefix,
        &first_identity.missing_suffix,
        &second_identity.missing_suffix,
    )
}

/// Compare the filesystem identities that own two exact missing suffixes.
fn existing_prefixes_match(
    first: &ArtifactPathIdentity,
    second: &ArtifactPathIdentity,
) -> Result<bool, PachnerStressError> {
    if first.existing_prefix == second.existing_prefix {
        return Ok(true);
    }
    same_file::is_same_file(&first.existing_prefix, &second.existing_prefix).map_err(|source| {
        PachnerStressError::ArtifactCompareIdentity {
            first: first.existing_prefix.clone(),
            second: second.existing_prefix.clone(),
            source,
        }
    })
}

/// Ask the destination filesystem whether two exact missing suffixes alias.
fn probe_missing_artifact_collision(
    existing_prefix: &Path,
    first_suffix: &Path,
    second_suffix: &Path,
) -> Result<bool, PachnerStressError> {
    if first_suffix == second_suffix {
        return Ok(true);
    }
    if first_suffix.as_os_str().is_empty() || second_suffix.as_os_str().is_empty() {
        return Ok(false);
    }
    if !fs::metadata(existing_prefix)
        .map_err(|source| ArtifactOutputError::Inspect {
            path: existing_prefix.to_owned(),
            source,
        })?
        .is_dir()
    {
        return Ok(false);
    }

    let probe = ArtifactCollisionProbe::try_new(existing_prefix)?;
    let first = probe.directory().join(first_suffix);
    if let Some(parent) = first.parent() {
        fs::create_dir_all(parent).map_err(|source| {
            PachnerStressError::ArtifactCollisionProbe {
                operation: PachnerStressArtifactProbeOperation::CreateParent,
                path: parent.to_owned(),
                source,
            }
        })?;
    }
    let first_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&first)
        .map_err(|source| PachnerStressError::ArtifactCollisionProbe {
            operation: PachnerStressArtifactProbeOperation::CreateFile,
            path: first.clone(),
            source,
        })?;
    let second = probe.directory().join(second_suffix);
    let conflict = match second.try_exists() {
        Ok(true) if second.is_dir() => Ok(true),
        Ok(true) => same_file::is_same_file(&first, &second).map_err(|source| {
            PachnerStressError::ArtifactCollisionProbe {
                operation: PachnerStressArtifactProbeOperation::CompareIdentity,
                path: second,
                source,
            }
        }),
        Ok(false) => Ok(false),
        Err(source) => Err(PachnerStressError::ArtifactCollisionProbe {
            operation: PachnerStressArtifactProbeOperation::InspectAlias,
            path: second,
            source,
        }),
    };
    drop(first_file);
    let conflict = conflict?;
    probe.finish()?;
    Ok(conflict)
}

/// Short-lived directory that inherits the destination filesystem's name rules.
struct ArtifactCollisionProbe {
    directory: PathBuf,
    cleanup_pending: bool,
}

impl ArtifactCollisionProbe {
    /// Reserve a unique probe directory without transforming target path names.
    fn try_new(parent: &Path) -> Result<Self, PachnerStressError> {
        for attempt in 0..ARTIFACT_COLLISION_PROBE_ATTEMPTS {
            let directory = parent.join(format!(
                ".pachner-stress-path-probe-{}-{attempt}",
                process::id()
            ));
            match fs::create_dir(&directory) {
                Ok(()) => {
                    return Ok(Self {
                        directory,
                        cleanup_pending: true,
                    });
                }
                Err(source) if source.kind() == io::ErrorKind::AlreadyExists => {}
                Err(source) => {
                    return Err(PachnerStressError::ArtifactCollisionProbe {
                        operation: PachnerStressArtifactProbeOperation::CreateDirectory,
                        path: directory,
                        source,
                    });
                }
            }
        }
        Err(PachnerStressError::ArtifactCollisionProbeExhausted {
            directory: parent.to_owned(),
            attempts: ARTIFACT_COLLISION_PROBE_ATTEMPTS,
        })
    }

    /// Borrow the unique directory while the collision probe is active.
    fn directory(&self) -> &Path {
        &self.directory
    }

    /// Remove the completed probe and surface cleanup failures.
    fn finish(mut self) -> Result<(), PachnerStressError> {
        fs::remove_dir_all(&self.directory).map_err(|source| {
            PachnerStressError::ArtifactCollisionProbe {
                operation: PachnerStressArtifactProbeOperation::RemoveDirectory,
                path: self.directory.clone(),
                source,
            }
        })?;
        self.cleanup_pending = false;
        Ok(())
    }
}

impl Drop for ArtifactCollisionProbe {
    fn drop(&mut self) {
        if self.cleanup_pending {
            let _ = fs::remove_dir_all(&self.directory);
        }
    }
}

/// Initial triangulation metadata emitted before the stress workload starts.
#[derive(Clone, Copy, Debug, Serialize)]
struct PachnerStressSource {
    dimension: usize,
    label: &'static str,
    mode: &'static str,
    validation_scope: &'static str,
    vertices: usize,
    simplices: usize,
    seed: u64,
}

/// Final aggregate metrics for one exact Pachner stress workload.
#[derive(Clone, Copy, Debug, Serialize)]
struct PachnerStressReport {
    sequence: usize,
    completed_steps: usize,
    proposal_attempts: u128,
    accepted_mutations: u128,
    candidate_misses: usize,
    proposal_rejections: u128,
    validations: usize,
    validation_nanos: u128,
    elapsed_nanos: u128,
    proposals_per_second: u128,
    final_vertices: usize,
    final_simplices: usize,
}

/// JSON summary written by the diagnostic CLI.
#[derive(Clone, Debug, Serialize)]
struct PachnerStressSummary {
    schema: &'static str,
    schema_version: u32,
    dimension: usize,
    label: &'static str,
    mode: &'static str,
    validation_scope: &'static str,
    configured_vertices: usize,
    configured_steps: usize,
    validate_every: usize,
    key_refresh_every: usize,
    retry_attempts: usize,
    min_vertex_count: usize,
    max_vertex_count: usize,
    seed: u64,
    source: PachnerStressSource,
    report: PachnerStressReport,
}

/// Per-validation progress row written to stdout and CSV.
#[derive(Clone, Copy)]
struct PachnerStressProgress {
    sequence: usize,
    completed_steps: usize,
    configured_steps: usize,
    proposal_attempts: u128,
    accepted_mutations: u128,
    candidate_misses: usize,
    proposal_rejections: u128,
    validations: usize,
    validation_nanos: u128,
    acceptance_rate: f64,
    vertices: usize,
    simplices: usize,
}

/// Mutable counters accumulated by one stress workload.
#[derive(Clone, Copy, Debug, Default)]
struct PachnerStressCounters {
    proposal_attempts: u128,
    accepted_mutations: u128,
    candidate_misses: usize,
    proposal_rejections: u128,
    validations: usize,
    validation_nanos: u128,
}

impl PachnerStressCounters {
    /// Record one proposal that committed one topology mutation.
    const fn record_accepted_mutation(&mut self) {
        self.proposal_attempts = self.proposal_attempts.saturating_add(1);
        self.accepted_mutations = self.accepted_mutations.saturating_add(1);
    }

    /// Record one proposal rejected before it could commit a mutation.
    const fn record_proposal_rejection(&mut self) {
        self.proposal_attempts = self.proposal_attempts.saturating_add(1);
        self.proposal_rejections = self.proposal_rejections.saturating_add(1);
    }
}

/// Report sink for scriptable Pachner stress artifacts.
struct PachnerStressReporter {
    stdout: bool,
    progress: Option<ProgressArtifact>,
}

/// Open progress destination retained so streaming errors keep path context.
struct ProgressArtifact {
    path: ArtifactPath,
    writer: BufWriter<File>,
}

impl PachnerStressReporter {
    /// Start setup telemetry without opening the progress destination.
    const fn new(stdout: bool) -> Self {
        Self {
            stdout,
            progress: None,
        }
    }

    /// Publish a fresh progress header only after initial topology validation.
    fn start_progress(
        &mut self,
        artifacts: &PachnerStressArtifacts,
    ) -> Result<(), PachnerStressError> {
        if let Some(summary) = &artifacts.summary_json {
            summary.create_parent()?;
            summary.preflight()?;
        }
        if let Some(path) = &artifacts.progress_csv {
            self.progress = Some(ProgressArtifact {
                path: path.clone(),
                writer: create_progress_writer(path)?,
            });
        }
        Ok(())
    }

    /// Emit initial triangulation metadata.
    fn emit_source(&self, source: PachnerStressSource) -> Result<(), PachnerStressError> {
        if self.stdout {
            let stdout = io::stdout();
            let mut handle = stdout.lock();
            writeln!(
                handle,
                "pachner_stress_source dimension={} label={} mode={} validation_scope={} vertices={} simplices={} seed={}",
                source.dimension,
                source.label,
                source.mode,
                source.validation_scope,
                source.vertices,
                source.simplices,
                source.seed
            )
            .map_err(PachnerStressError::stdout)?;
            handle.flush().map_err(PachnerStressError::stdout)?;
        }
        Ok(())
    }

    /// Emit a coarse-grained stage checkpoint for long-running setup phases.
    fn emit_stage(
        &self,
        config: PachnerStressConfig,
        stage: &'static str,
        vertices: Option<usize>,
        simplices: Option<usize>,
    ) -> Result<(), PachnerStressError> {
        if self.stdout {
            let stdout = io::stdout();
            let mut handle = stdout.lock();
            write!(
                handle,
                "pachner_stress_stage dimension={} label={} mode={} validation_scope={} stage={stage}",
                config.dimension().value(),
                config.label(),
                config.mode().label(),
                PACHNER_STRESS_VALIDATION_SCOPE_LABEL
            )
            .map_err(PachnerStressError::stdout)?;
            if let Some(vertices) = vertices {
                write!(handle, " vertices={vertices}").map_err(PachnerStressError::stdout)?;
            }
            if let Some(simplices) = simplices {
                write!(handle, " simplices={simplices}").map_err(PachnerStressError::stdout)?;
            }
            writeln!(handle).map_err(PachnerStressError::stdout)?;
            handle.flush().map_err(PachnerStressError::stdout)?;
        }
        Ok(())
    }

    /// Emit a periodic progress record.
    fn emit_progress(
        &mut self,
        config: PachnerStressConfig,
        progress: PachnerStressProgress,
    ) -> Result<(), PachnerStressError> {
        if self.stdout {
            let stdout = io::stdout();
            let mut handle = stdout.lock();
            writeln!(
                handle,
                "pachner_stress_progress schema_version={} dimension={} label={} mode={} validation_scope={} sequence={} completed_steps={} configured_steps={} \
                 proposal_attempts={} accepted_mutations={} candidate_misses={} proposal_rejections={} validations={} \
                 validation_nanos={} acceptance_rate={:.6} vertices={} simplices={}",
                PACHNER_STRESS_EXPORT_SCHEMA_VERSION,
                config.dimension().value(),
                config.label(),
                config.mode().label(),
                PACHNER_STRESS_VALIDATION_SCOPE_LABEL,
                progress.sequence,
                progress.completed_steps,
                progress.configured_steps,
                progress.proposal_attempts,
                progress.accepted_mutations,
                progress.candidate_misses,
                progress.proposal_rejections,
                progress.validations,
                progress.validation_nanos,
                progress.acceptance_rate,
                progress.vertices,
                progress.simplices
            )
            .map_err(PachnerStressError::stdout)?;
            handle.flush().map_err(PachnerStressError::stdout)?;
        }
        if let Some(progress_artifact) = &mut self.progress {
            writeln!(
                progress_artifact.writer,
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6},{},{}",
                PACHNER_STRESS_EXPORT_SCHEMA_VERSION,
                config.dimension().value(),
                config.label(),
                config.mode().label(),
                PACHNER_STRESS_VALIDATION_SCOPE_LABEL,
                progress.sequence,
                progress.completed_steps,
                progress.configured_steps,
                progress.proposal_attempts,
                progress.accepted_mutations,
                progress.candidate_misses,
                progress.proposal_rejections,
                progress.validations,
                progress.validation_nanos,
                progress.acceptance_rate,
                progress.vertices,
                progress.simplices
            )
            .map_err(|source| PachnerStressError::ArtifactWrite {
                path: progress_artifact.path.as_path().to_owned(),
                source,
            })?;
            progress_artifact
                .writer
                .flush()
                .map_err(|source| progress_artifact.path.flush_error(source))?;
        }
        Ok(())
    }

    /// Emit final aggregate metrics.
    fn emit_report(
        &self,
        config: PachnerStressConfig,
        report: PachnerStressReport,
    ) -> Result<(), PachnerStressError> {
        if self.stdout {
            let stdout = io::stdout();
            let mut handle = stdout.lock();
            writeln!(
                handle,
                "pachner_stress_metric schema_version={} dimension={} label={} mode={} validation_scope={} sequence={} completed_steps={} \
                 proposal_attempts={} accepted_mutations={} candidate_misses={} proposal_rejections={} validations={} validation_nanos={} \
                 elapsed_nanos={} proposals_per_second={} final_vertices={} final_simplices={}",
                PACHNER_STRESS_EXPORT_SCHEMA_VERSION,
                config.dimension().value(),
                config.label(),
                config.mode().label(),
                PACHNER_STRESS_VALIDATION_SCOPE_LABEL,
                report.sequence,
                report.completed_steps,
                report.proposal_attempts,
                report.accepted_mutations,
                report.candidate_misses,
                report.proposal_rejections,
                report.validations,
                report.validation_nanos,
                report.elapsed_nanos,
                report.proposals_per_second,
                report.final_vertices,
                report.final_simplices
            )
            .map_err(PachnerStressError::stdout)?;
            handle.flush().map_err(PachnerStressError::stdout)?;
        }
        Ok(())
    }

    /// Flush any open file sinks.
    fn finish(&mut self) -> Result<(), PachnerStressError> {
        if let Some(progress_artifact) = &mut self.progress {
            progress_artifact
                .writer
                .flush()
                .map_err(|source| progress_artifact.path.flush_error(source))?;
        }
        Ok(())
    }
}

/// Randomized live topology frontier used for move proposals.
#[derive(Default)]
struct MoveSampler<const D: usize> {
    simplex_keys: Vec<SimplexKey>,
    vertex_keys: Vec<VertexKey>,
    facet_handles: Vec<FacetHandle>,
    edge_keys: Vec<EdgeKey<D>>,
    ridge_handles: Vec<RidgeHandle>,
}

impl<const D: usize> MoveSampler<D> {
    /// Capture the current live key frontier used for randomized move proposals.
    fn try_from_triangulation(
        dt: &PachnerStressTriangulation<D>,
    ) -> Result<Self, PachnerStressError> {
        Self::default().refresh(dt)
    }

    /// Reuse the buffers, but publish them together only after both fallible
    /// traversals succeed. A failed refresh consumes the partial sampler.
    fn refresh(mut self, dt: &PachnerStressTriangulation<D>) -> Result<Self, PachnerStressError> {
        self.simplex_keys.clear();
        self.simplex_keys
            .extend(dt.simplices().map(|(simplex_key, _)| simplex_key));

        self.vertex_keys.clear();
        self.vertex_keys
            .extend(dt.vertices().map(|(vertex_key, _)| vertex_key));

        self.facet_handles.clear();
        for facet in dt.facets() {
            self.facet_handles.push(facet?.handle());
        }

        self.edge_keys.clear();
        self.edge_keys.extend(dt.edges());

        self.ridge_handles.clear();
        for ridge in dt.ridge_handles() {
            self.ridge_handles.push(ridge?);
        }
        Ok(self)
    }

    /// Select a cached simplex key uniformly from the last refresh.
    fn random_simplex_key(&self, rng: &mut (impl Rng + ?Sized)) -> Option<SimplexKey> {
        random_cached(&self.simplex_keys, rng)
    }

    /// Select a cached vertex key uniformly from the last refresh.
    fn random_vertex_key(&self, rng: &mut (impl Rng + ?Sized)) -> Option<VertexKey> {
        random_cached(&self.vertex_keys, rng)
    }

    /// Select a cached facet handle uniformly from the last refresh.
    fn random_facet(&self, rng: &mut (impl Rng + ?Sized)) -> Option<FacetHandle> {
        random_cached(&self.facet_handles, rng)
    }

    /// Select a cached edge key uniformly from the last refresh.
    fn random_edge(&self, rng: &mut (impl Rng + ?Sized)) -> Option<EdgeKey<D>> {
        random_cached(&self.edge_keys, rng)
    }

    /// Select a cached ridge handle uniformly from the last refresh.
    fn random_ridge(&self, rng: &mut (impl Rng + ?Sized)) -> Option<RidgeHandle> {
        random_cached(&self.ridge_handles, rng)
    }
}

/// Select a cached proposal item uniformly while preserving empty-cache misses.
fn random_cached<T: Copy>(values: &[T], rng: &mut (impl Rng + ?Sized)) -> Option<T> {
    if values.is_empty() {
        return None;
    }
    let index = rng.random_range(0..values.len());
    Some(values[index])
}

/// Dispatch one exact diagnostic workload by runtime dimension.
fn run_pachner_stress(
    config: PachnerStressConfig,
    artifacts: &PachnerStressArtifacts,
) -> Result<PachnerStressSummary, PachnerStressError> {
    match config.dimension() {
        PachnerStressDimension::Three => run_pachner_stress_dimension::<3>(config, artifacts),
        PachnerStressDimension::Four => run_pachner_stress_dimension::<4>(config, artifacts),
    }
}

/// Run one exact workload and write requested artifacts.
fn run_pachner_stress_dimension<const D: usize>(
    config: PachnerStressConfig,
    artifacts: &PachnerStressArtifacts,
) -> Result<PachnerStressSummary, PachnerStressError>
where
    RobustKernel<f64>: ExactPredicates<D>,
{
    let mut reporter = PachnerStressReporter::new(artifacts.stdout);
    let mut tri = build_pachner_stress_dt::<D>(config, &reporter)?;
    let source = PachnerStressSource {
        dimension: D,
        label: config.label(),
        mode: config.mode().label(),
        validation_scope: PACHNER_STRESS_VALIDATION_SCOPE_LABEL,
        vertices: tri.number_of_vertices(),
        simplices: tri.number_of_simplices(),
        seed: config.seed(),
    };
    reporter.emit_source(source)?;
    reporter.start_progress(artifacts)?;

    let start = Instant::now();
    let counters = match config.mode() {
        PachnerStressMode::RoundTrip => {
            run_pachner_round_trip_sequence(&mut tri, config, 1, Some(&mut reporter))?
        }
        PachnerStressMode::RandomWalk => {
            run_pachner_random_walk_sequence(&mut tri, config, 1, Some(&mut reporter))?
        }
    };
    let elapsed = start.elapsed();
    let report = PachnerStressReport {
        sequence: 1,
        completed_steps: config.move_attempts().get(),
        proposal_attempts: counters.proposal_attempts,
        accepted_mutations: counters.accepted_mutations,
        candidate_misses: counters.candidate_misses,
        proposal_rejections: counters.proposal_rejections,
        validations: counters.validations,
        validation_nanos: counters.validation_nanos,
        elapsed_nanos: elapsed.as_nanos(),
        proposals_per_second: counters.proposal_attempts.saturating_mul(1_000_000_000)
            / elapsed.as_nanos().max(1),
        final_vertices: tri.number_of_vertices(),
        final_simplices: tri.number_of_simplices(),
    };
    reporter.emit_report(config, report)?;
    reporter.finish()?;

    let summary = PachnerStressSummary {
        schema: PACHNER_STRESS_EXPORT_SCHEMA,
        schema_version: PACHNER_STRESS_EXPORT_SCHEMA_VERSION,
        dimension: D,
        label: config.label(),
        mode: config.mode().label(),
        validation_scope: PACHNER_STRESS_VALIDATION_SCOPE_LABEL,
        configured_vertices: config.vertex_count().get(),
        configured_steps: config.move_attempts().get(),
        validate_every: config.validate_every().get(),
        key_refresh_every: config.key_refresh_every().get(),
        retry_attempts: config.retry_attempts().get(),
        min_vertex_count: config.min_vertex_count(),
        max_vertex_count: config.max_vertex_count(),
        seed: config.seed(),
        source,
        report,
    };
    if let Some(path) = &artifacts.summary_json {
        write_summary_json(path, &summary)?;
    }
    Ok(summary)
}

/// Build the initial randomized triangulation for one stress workload.
fn build_pachner_stress_dt<const D: usize>(
    config: PachnerStressConfig,
    reporter: &PachnerStressReporter,
) -> Result<PachnerStressTriangulation<D>, PachnerStressError>
where
    RobustKernel<f64>: ExactPredicates<D>,
{
    reporter.emit_stage(
        config,
        "generate_points_start",
        Some(config.vertex_count().get()),
        None,
    )?;
    let points = generate_random_points_in_range_seeded::<D>(
        config.vertex_count().get(),
        stress_bounds()?,
        config.seed(),
    )?;
    reporter.emit_stage(config, "convert_vertices_start", Some(points.len()), None)?;
    let vertices = vertices_from_points(&points);
    let options = ConstructionOptions::default().with_retry_policy(RetryPolicy::Shuffled {
        attempts: config.retry_attempts(),
        base_seed: Some(config.seed() ^ 0xC0DE_0253_C0DE_0253),
    });

    reporter.emit_stage(config, "construction_start", Some(vertices.len()), None)?;
    let dt = DelaunayTriangulationBuilder::new(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .construction_options(options)
        .build_with_kernel(&RobustKernel::new())?;
    let tri = dt.into_triangulation();
    reporter.emit_stage(
        config,
        "initial_topology_validation_start",
        Some(tri.number_of_vertices()),
        Some(tri.number_of_simplices()),
    )?;
    validate_stress_topology_state(&tri, || StressValidationContext::Initial { config })?;
    reporter.emit_stage(
        config,
        "initial_topology_validation_done",
        Some(tri.number_of_vertices()),
        Some(tri.number_of_simplices()),
    )?;
    Ok(tri)
}

/// Count a sampled candidate once, whether rejected during proposal or at
/// the mutation boundary. Inverse moves must succeed and bypass this policy.
fn attempt_candidate<const D: usize>(
    dt: &mut PachnerStressTriangulation<D>,
    request: PachnerMove<(), D>,
    counters: &mut PachnerStressCounters,
) -> Result<Option<PachnerMoveResult<D>>, FlipError> {
    let outcome = match dt.propose_pachner(request) {
        Ok(proposal) => proposal.attempt_on(dt),
        Err(error) => Err(error),
    };
    match outcome {
        Ok(applied) => {
            counters.record_accepted_mutation();
            Ok(Some(applied))
        }
        Err(error) if expected_candidate_rejection(&error) => {
            counters.record_proposal_rejection();
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Execute forward/inverse Pachner pairs and validate periodically.
fn run_pachner_round_trip_sequence<const D: usize>(
    dt: &mut PachnerStressTriangulation<D>,
    config: PachnerStressConfig,
    sequence: usize,
    mut reporter: Option<&mut PachnerStressReporter>,
) -> Result<PachnerStressCounters, PachnerStressError> {
    let mut rng = StdRng::seed_from_u64(config.seed() ^ 0x0253_0253_5252_2525);
    let mut sampler = MoveSampler::try_from_triangulation(dt)?;
    let mut counters = PachnerStressCounters::default();

    for step in 1..=config.move_attempts().get() {
        if step > 1 && step.is_multiple_of(config.key_refresh_every().get()) {
            sampler = sampler.refresh(dt)?;
        }
        let Some(request) = random_round_trip_move(dt, &sampler, &mut rng) else {
            counters.candidate_misses = counters.candidate_misses.saturating_add(1);
            maybe_validate_stress_step(dt, config, step, &mut counters, &mut reporter, sequence)?;
            continue;
        };

        if let Some(forward) = attempt_candidate(dt, request, &mut counters)? {
            let inverse = inverse_move_from_forward_result(dt, &forward)?;
            let _inverse_result = dt.propose_pachner(inverse)?.attempt_on(dt)?;
            counters.record_accepted_mutation();
        }

        maybe_validate_stress_step(dt, config, step, &mut counters, &mut reporter, sequence)?;
    }
    validate_final_stress_step(dt, config, &mut counters, &mut reporter, sequence)?;
    Ok(counters)
}

/// Execute valid random Pachner moves over an evolving triangulation.
fn run_pachner_random_walk_sequence<const D: usize>(
    dt: &mut PachnerStressTriangulation<D>,
    config: PachnerStressConfig,
    sequence: usize,
    mut reporter: Option<&mut PachnerStressReporter>,
) -> Result<PachnerStressCounters, PachnerStressError> {
    let mut rng = StdRng::seed_from_u64(config.seed() ^ 0x0253_0253_0253_0253);
    let mut sampler = MoveSampler::try_from_triangulation(dt)?;
    let mut counters = PachnerStressCounters::default();

    for step in 1..=config.move_attempts().get() {
        if step > 1 && step.is_multiple_of(config.key_refresh_every().get()) {
            sampler = sampler.refresh(dt)?;
        }
        let Some(request) = random_pachner_move(dt, &sampler, &mut rng, config) else {
            counters.candidate_misses = counters.candidate_misses.saturating_add(1);
            maybe_validate_stress_step(dt, config, step, &mut counters, &mut reporter, sequence)?;
            continue;
        };

        attempt_candidate(dt, request, &mut counters)?;

        maybe_validate_stress_step(dt, config, step, &mut counters, &mut reporter, sequence)?;
    }
    validate_final_stress_step(dt, config, &mut counters, &mut reporter, sequence)?;
    Ok(counters)
}

/// Validate when a configured cadence boundary is reached.
fn maybe_validate_stress_step<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    config: PachnerStressConfig,
    step: usize,
    counters: &mut PachnerStressCounters,
    reporter: &mut Option<&mut PachnerStressReporter>,
    sequence: usize,
) -> Result<(), PachnerStressError> {
    if step.is_multiple_of(config.validate_every().get()) {
        validate_stress_step(dt, config, step, counters, reporter, sequence)?;
    }
    Ok(())
}

/// Ensure the final state is checked even when the cadence did not divide attempts.
fn validate_final_stress_step<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    config: PachnerStressConfig,
    counters: &mut PachnerStressCounters,
    reporter: &mut Option<&mut PachnerStressReporter>,
    sequence: usize,
) -> Result<(), PachnerStressError> {
    let final_step = config.move_attempts().get();
    if !final_step.is_multiple_of(config.validate_every().get()) {
        validate_stress_step(dt, config, final_step, counters, reporter, sequence)?;
    }
    Ok(())
}

/// Validate one cadence boundary and emit progress.
fn validate_stress_step<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    config: PachnerStressConfig,
    step: usize,
    counters: &mut PachnerStressCounters,
    reporter: &mut Option<&mut PachnerStressReporter>,
    sequence: usize,
) -> Result<(), PachnerStressError> {
    let validation_start = Instant::now();
    validate_stress_topology_state(dt, || StressValidationContext::Progress {
        config,
        completed_steps: step,
        counters: *counters,
    })?;
    counters.validation_nanos = counters
        .validation_nanos
        .saturating_add(validation_start.elapsed().as_nanos());
    counters.validations = counters.validations.saturating_add(1);
    if let Some(reporter) = reporter.as_mut() {
        reporter.emit_progress(
            config,
            PachnerStressProgress {
                sequence,
                completed_steps: step,
                configured_steps: config.move_attempts().get(),
                proposal_attempts: counters.proposal_attempts,
                accepted_mutations: counters.accepted_mutations,
                candidate_misses: counters.candidate_misses,
                proposal_rejections: counters.proposal_rejections,
                validations: counters.validations,
                validation_nanos: counters.validation_nanos,
                acceptance_rate: stress_acceptance_rate(*counters)?,
                vertices: dt.number_of_vertices(),
                simplices: dt.number_of_simplices(),
            },
        )?;
    }
    Ok(())
}

/// Return the coordinate range used for stress point clouds.
fn stress_bounds() -> Result<CoordinateRange<f64>, CoordinateRangeError<f64>> {
    CoordinateRange::try_new(0.0_f64, 1.0)
}

/// Validate the intrinsic topology invariants Pachner moves are expected to preserve.
fn validate_stress_topology_state<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    context: impl FnOnce() -> StressValidationContext,
) -> Result<(), PachnerStressError> {
    if let Err(source) = dt.validate() {
        return Err(PachnerStressError::TopologyValidation {
            context: Box::new(context()),
            source: Box::new(source),
        });
    }
    Ok(())
}

/// Compute the accepted-mutation ratio over proposals completed so far.
fn stress_acceptance_rate(counters: PachnerStressCounters) -> Result<f64, PachnerStressError> {
    if counters.proposal_attempts == 0 {
        Ok(0.0)
    } else {
        let accepted =
            counters
                .accepted_mutations
                .to_f64()
                .ok_or(PachnerStressError::CounterConversion {
                    value: counters.accepted_mutations,
                })?;
        let proposals =
            counters
                .proposal_attempts
                .to_f64()
                .ok_or(PachnerStressError::CounterConversion {
                    value: counters.proposal_attempts,
                })?;
        Ok(accepted / proposals)
    }
}

/// Capture replay inputs and progress only when topology validation fails.
#[derive(Debug)]
enum StressValidationContext {
    Initial {
        config: PachnerStressConfig,
    },
    Progress {
        config: PachnerStressConfig,
        completed_steps: usize,
        counters: PachnerStressCounters,
    },
}

impl Display for StressValidationContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initial { config } => write!(
                f,
                "initial Pachner stress state dimension={} label={} mode={} seed={}",
                config.dimension().value(),
                config.label(),
                config.mode().label(),
                config.seed(),
            ),
            Self::Progress {
                config,
                completed_steps,
                counters,
            } => write!(
                f,
                "Pachner stress validation label={} mode={} seed={} completed_steps={completed_steps} configured_steps={} \
                 proposal_attempts={} accepted_mutations={} candidate_misses={} proposal_rejections={}",
                config.label(),
                config.mode().label(),
                config.seed(),
                config.move_attempts().get(),
                counters.proposal_attempts,
                counters.accepted_mutations,
                counters.candidate_misses,
                counters.proposal_rejections,
            ),
        }
    }
}

/// Choose a forward move whose inverse can be derived from its result.
fn random_round_trip_move<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    sampler: &MoveSampler<D>,
    rng: &mut (impl Rng + ?Sized),
) -> Option<PachnerMove<(), D>> {
    let move_kind_count = if D >= 4 { 3 } else { 2 };
    match rng.random_range(0..move_kind_count) {
        0 => random_k1_insert(dt, sampler, rng),
        1 => sampler
            .random_facet(rng)
            .map(|facet| PachnerMove::K2 { facet }),
        2 => sampler
            .random_ridge(rng)
            .map(|ridge| PachnerMove::K3 { ridge }),
        _ => None,
    }
}

/// Choose one raw Pachner request from the current cached topology frontier.
fn random_pachner_move<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    sampler: &MoveSampler<D>,
    rng: &mut (impl Rng + ?Sized),
    config: PachnerStressConfig,
) -> Option<PachnerMove<(), D>> {
    let move_kind_count = if D >= 4 { 6 } else { 5 };
    let mut move_kind = rng.random_range(0..move_kind_count);
    let vertex_count = dt.number_of_vertices();
    if vertex_count >= config.max_vertex_count() && move_kind == 0 {
        move_kind = 1;
    } else if vertex_count <= config.min_vertex_count() && move_kind == 1 {
        move_kind = 0;
    }

    match move_kind {
        0 => random_k1_insert(dt, sampler, rng),
        1 => sampler
            .random_vertex_key(rng)
            .map(|vertex_key| PachnerMove::K1Remove { vertex_key }),
        2 => sampler
            .random_facet(rng)
            .map(|facet| PachnerMove::K2 { facet }),
        3 => sampler
            .random_edge(rng)
            .map(|edge| PachnerMove::K2Inverse { edge }),
        4 => sampler
            .random_ridge(rng)
            .map(|ridge| PachnerMove::K3 { ridge }),
        5 => random_k3_inverse(dt, sampler, rng),
        _ => None,
    }
}

/// Choose a random simplex and insert a vertex at its centroid.
fn random_k1_insert<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    sampler: &MoveSampler<D>,
    rng: &mut (impl Rng + ?Sized),
) -> Option<PachnerMove<(), D>> {
    let simplex_key = sampler.random_simplex_key(rng)?;
    let coords = random_simplex_centroid(dt, simplex_key)?;
    let vertex: Vertex<(), D> = vertex!(coords).ok()?;
    Some(PachnerMove::K1Insert {
        simplex_key,
        vertex,
    })
}

/// Choose three vertices from a random simplex as an inverse k=3 triangle candidate.
fn random_k3_inverse<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    sampler: &MoveSampler<D>,
    rng: &mut (impl Rng + ?Sized),
) -> Option<PachnerMove<(), D>> {
    let simplex_key = sampler.random_simplex_key(rng)?;
    let vertices = dt.simplex_vertices(simplex_key).ok()?;
    let [a, b, c] = three_distinct_indices(rng, vertices.len())?;
    let triangle = TriangleHandle::try_new(vertices[a], vertices[b], vertices[c]).ok()?;
    Some(PachnerMove::K3Inverse { triangle })
}

/// Build the inverse request from the inserted face reported by a forward move.
fn inverse_move_from_forward_result<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    result: &PachnerMoveResult<D>,
) -> Result<PachnerMove<(), D>, PachnerStressError> {
    match result.inserted_face_vertices.as_slice() {
        [vertex_key] => Ok(PachnerMove::K1Remove {
            vertex_key: *vertex_key,
        }),
        vertices @ [_, _] => Ok(PachnerMove::K2Inverse {
            edge: inserted_edge(dt, vertices)?,
        }),
        [a, b, c] => Ok(PachnerMove::K3Inverse {
            triangle: TriangleHandle::try_new(*a, *b, *c)?,
        }),
        vertices => Err(PachnerStressError::InsertedFaceArity {
            context: PachnerStressInsertedFaceContext::ForwardMove,
            expected: PachnerStressInsertedFaceArity::InvertibleForwardMove,
            actual: vertices.len(),
        }),
    }
}

/// Convert a reported inserted edge face into the live edge handle expected by k=2 inverse.
fn inserted_edge<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    vertices: &[VertexKey],
) -> Result<EdgeKey<D>, PachnerStressError> {
    let [a, b] = vertices else {
        return Err(PachnerStressError::InsertedFaceArity {
            context: PachnerStressInsertedFaceContext::K2Move,
            expected: PachnerStressInsertedFaceArity::Edge,
            actual: vertices.len(),
        });
    };
    dt.edges()
        .find(|edge| {
            let (first, second) = edge.endpoints();
            (first == *a && second == *b) || (first == *b && second == *a)
        })
        .ok_or(PachnerStressError::InsertedEdgeMissing {
            left: *a,
            right: *b,
        })
}

/// Compute a live simplex centroid when the cached key still exists.
fn random_simplex_centroid<const D: usize>(
    dt: &PachnerStressTriangulation<D>,
    simplex_key: SimplexKey,
) -> Option<[f64; D]> {
    let vertices = dt.simplex_vertices(simplex_key).ok()?;
    let mut coords = [0.0; D];
    for &vertex_key in vertices {
        let vertex_coords = dt.vertex_coords(vertex_key)?;
        for (coord, value) in coords.iter_mut().zip(vertex_coords) {
            *coord += *value;
        }
    }

    let vertex_count = f64::from(u32::try_from(vertices.len()).ok()?);
    for coord in &mut coords {
        *coord /= vertex_count;
    }
    Some(coords)
}

/// Choose three distinct indices from a collection length.
fn three_distinct_indices(rng: &mut (impl Rng + ?Sized), len: usize) -> Option<[usize; 3]> {
    if len < 3 {
        return None;
    }
    let first = rng.random_range(0..len);
    let mut second = rng.random_range(0..len);
    while second == first {
        second = rng.random_range(0..len);
    }
    let mut third = rng.random_range(0..len);
    while third == first || third == second {
        third = rng.random_range(0..len);
    }
    Some([first, second, third])
}

/// Open a progress CSV and write its stable header.
fn create_progress_writer(path: &ArtifactPath) -> Result<BufWriter<File>, PachnerStressError> {
    let mut temporary = path.stage()?;
    let writer = temporary.as_file_mut();
    writeln!(
        writer,
        "schema_version,dimension,label,mode,validation_scope,sequence,completed_steps,configured_steps,\
         proposal_attempts,accepted_mutations,candidate_misses,proposal_rejections,validations,\
         validation_nanos,acceptance_rate,vertices,simplices"
    )
    .map_err(|source| PachnerStressError::ArtifactWrite {
        path: path.as_path().to_owned(),
        source,
    })?;
    writer.flush().map_err(|source| path.flush_error(source))?;
    Ok(BufWriter::new(path.publish(temporary)?))
}

/// Write the stable run-level summary JSON artifact.
fn write_summary_json(
    path: &ArtifactPath,
    summary: &PachnerStressSummary,
) -> Result<(), PachnerStressError> {
    write_json_output(summary, Some(path))?;
    Ok(())
}

/// Errors surfaced by the Pachner stress diagnostic runner.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
enum PachnerStressError {
    /// A positive count was required.
    #[error("{argument} must be positive, got {value}")]
    NonPositive {
        /// Argument that received the invalid value.
        argument: PachnerStressCountArgument,
        /// Provided value.
        value: usize,
    },

    /// The requested vertex count cannot support the dimension.
    #[error("{dimension}D stress requires at least {minimum} vertices, got {vertices}")]
    TooFewVertices {
        /// Runtime dimension.
        dimension: usize,
        /// Requested vertex count.
        vertices: usize,
        /// Minimum supported vertex count.
        minimum: usize,
    },

    /// Artifact validation or file output failed.
    #[error(transparent)]
    Artifact {
        /// Typed artifact destination or output error.
        #[from]
        source: ArtifactOutputError,
    },

    /// A point or vertex buffer cannot represent the requested count.
    #[error(transparent)]
    VertexCapacity {
        #[from]
        source: VertexCapacityError,
    },

    /// Two existing diagnostic destinations could not be compared.
    #[error("failed to compare artifact paths {first:?} and {second:?}: {source}")]
    ArtifactCompareIdentity {
        /// First output path.
        first: PathBuf,
        /// Second output path.
        second: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },

    /// The target filesystem's missing-name behavior could not be probed.
    #[error("failed to {operation} at {path:?}: {source}")]
    ArtifactCollisionProbe {
        /// Probe operation that failed.
        operation: PachnerStressArtifactProbeOperation,
        /// Exact probe path involved in the failure.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },

    /// Every bounded collision-probe name was already present.
    #[error(
        "failed to reserve an artifact collision probe under {directory:?} after {attempts} attempts"
    )]
    ArtifactCollisionProbeExhausted {
        /// Existing destination directory where probes were attempted.
        directory: PathBuf,
        /// Bounded number of unique names attempted.
        attempts: u32,
    },

    /// Streaming a diagnostic artifact failed.
    #[error("failed to write artifact {path:?}: {source}")]
    ArtifactWrite {
        /// Requested artifact path.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },

    /// Writing machine-readable telemetry to stdout failed.
    #[error("failed to write Pachner stress telemetry to stdout: {source}")]
    Stdout {
        /// Underlying standard-output error.
        #[source]
        source: io::Error,
    },

    /// Coordinate range construction failed.
    #[error("failed to build random point coordinate range: {source}")]
    CoordinateRange {
        /// Underlying coordinate range error.
        #[from]
        source: CoordinateRangeError<f64>,
    },

    /// Random point generation failed.
    #[error("failed to generate random stress points: {source}")]
    PointGeneration {
        /// Underlying random point generation error.
        #[from]
        source: RandomPointGenerationError,
    },

    /// Delaunay construction failed.
    #[error("failed to construct initial Delaunay triangulation: {source}")]
    Construction {
        /// Underlying construction error.
        #[from]
        source: DelaunayTriangulationConstructionError,
    },

    /// Public topology query failed.
    #[error("Pachner stress topology query failed: {source}")]
    Query {
        /// Underlying query error.
        #[from]
        source: QueryError,
    },

    /// TDS lookup failed.
    #[error("Pachner stress TDS lookup failed: {source}")]
    Tds {
        /// Underlying TDS error.
        #[from]
        source: TdsError,
    },

    /// Topology validation failed.
    #[error("{context}: topology validation failed: {source}")]
    TopologyValidation {
        /// Diagnostic workload context.
        context: Box<StressValidationContext>,
        /// Underlying invariant error.
        #[source]
        source: Box<InvariantError>,
    },

    /// Public facet query failed.
    #[error("Pachner stress facet query failed: {source}")]
    Facet {
        /// Underlying facet query error.
        #[from]
        source: FacetError,
    },

    /// Proposal or application failed outside the expected candidate rejections.
    #[error("Pachner move failed: {source}")]
    Flip {
        /// Underlying flip error.
        #[from]
        source: FlipError,
    },

    /// A diagnostic counter could not be represented in rate telemetry.
    #[error("Pachner stress diagnostic counter {value} cannot be represented in rate telemetry")]
    CounterConversion {
        /// Counter value that could not be converted.
        value: u128,
    },

    /// A forward move reported an inserted face arity this stress mode cannot invert.
    #[error("{context} inserted face should have {expected} vertices, got {actual}")]
    InsertedFaceArity {
        /// Move whose inserted-face result could not be interpreted.
        context: PachnerStressInsertedFaceContext,
        /// Expected inserted-face arity.
        expected: PachnerStressInsertedFaceArity,
        /// Actual inserted-face arity.
        actual: usize,
    },

    /// A k=2 forward move reported an inserted edge that is not live afterward.
    #[error("inserted k=2 edge {left:?}-{right:?} is missing")]
    InsertedEdgeMissing {
        /// First reported endpoint.
        left: VertexKey,
        /// Second reported endpoint.
        right: VertexKey,
    },

    /// Triangle handle construction failed for an inverse k=3 move.
    #[error("failed to build inverse k=3 triangle handle: {source}")]
    TriangleHandle {
        /// Underlying triangle-handle error.
        #[from]
        source: TriangleHandleError,
    },

    /// Requested artifacts share a file or one requires the other as a directory.
    #[error(
        "progress CSV and summary JSON must use different paths with neither serving as a parent directory, got {progress_path:?} and {summary_path:?}"
    )]
    DuplicateArtifactPath {
        /// Requested progress CSV path.
        progress_path: PathBuf,
        /// Requested summary JSON path.
        summary_path: PathBuf,
    },
}

impl PachnerStressError {
    /// Attach the stdout destination to telemetry I/O failures.
    const fn stdout(source: io::Error) -> Self {
        Self::Stdout { source }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use approx::assert_relative_eq;
    use tempfile::tempdir;

    use std::assert_matches;
    #[cfg(unix)]
    use std::{
        ffi::OsString,
        os::unix::{ffi::OsStringExt, fs::symlink},
    };

    #[test]
    fn inserted_face_arity_errors_preserve_typed_context() {
        let error = PachnerStressError::InsertedFaceArity {
            context: PachnerStressInsertedFaceContext::ForwardMove,
            expected: PachnerStressInsertedFaceArity::InvertibleForwardMove,
            actual: 4,
        };

        let PachnerStressError::InsertedFaceArity {
            context,
            expected,
            actual,
        } = error
        else {
            panic!("expected InsertedFaceArity error, got {error:?}");
        };
        assert_eq!(context, PachnerStressInsertedFaceContext::ForwardMove);
        assert_eq!(
            expected,
            PachnerStressInsertedFaceArity::InvertibleForwardMove
        );
        assert_eq!(context.to_string(), "forward Pachner move");
        assert_eq!(expected.to_string(), "1, 2, or 3");
        assert_eq!(actual, 4);
    }

    #[test]
    fn sampled_moves_count_rejections_and_commits_separately() {
        let vertices = [
            vertex![0.0, 0.0].unwrap(),
            vertex![1.0, 0.0].unwrap(),
            vertex![0.0, 1.0].unwrap(),
        ];
        let mut tri = DelaunayTriangulationBuilder::new(&vertices)
            .build_triangulation_with_kernel(&RobustKernel::new())
            .unwrap();
        let sampler = MoveSampler::try_from_triangulation(&tri).unwrap();
        let mut counters = PachnerStressCounters::default();
        let generation = tri.topology_generation();
        let simplex_key = tri.simplices().next().unwrap().0;
        let facet = tri.facet_handle(simplex_key, 0).unwrap();
        let boundary = PachnerMove::K2 { facet };
        assert_eq!(
            attempt_candidate(&mut tri, boundary, &mut counters),
            Ok(None)
        );
        assert_eq!(tri.topology_generation(), generation);
        assert_eq!(tri.number_of_simplices(), 1);
        assert_eq!(counters.proposal_attempts, 1);
        assert_eq!(counters.proposal_rejections, 1);
        assert_eq!(counters.accepted_mutations, 0);

        let keys: Vec<_> = tri.vertices().map(|(key, _)| key).collect();
        let triangle = TriangleHandle::try_new(keys[0], keys[1], keys[2]).unwrap();
        let unsupported = PachnerMove::K3Inverse { triangle };
        assert_matches!(
            attempt_candidate(&mut tri, unsupported, &mut counters),
            Err(FlipError::UnsupportedDimension { .. })
        );
        assert_eq!(tri.topology_generation(), generation);
        assert_eq!(counters.proposal_attempts, 1);

        let request = PachnerMove::K1Insert {
            simplex_key,
            vertex: vertex![0.25, 0.25].unwrap(),
        };
        let applied = attempt_candidate(&mut tri, request, &mut counters)
            .unwrap()
            .expect("interior split must commit");
        assert_eq!(applied.new_simplices.len(), 3);
        assert_eq!(tri.number_of_simplices(), 3);
        let refreshed = sampler.refresh(&tri).unwrap();
        assert!(!refreshed.simplex_keys.contains(&simplex_key));
        assert_eq!(refreshed.simplex_keys.len(), applied.new_simplices.len());
        assert!(
            applied
                .new_simplices
                .iter()
                .all(|key| refreshed.simplex_keys.contains(key))
        );
        assert_eq!(refreshed.vertex_keys.len(), 4);
        assert_eq!(refreshed.edge_keys.len(), 6);
        assert_eq!(refreshed.facet_handles.len(), tri.facets().count());
        assert!(
            refreshed
                .facet_handles
                .iter()
                .all(|&facet| tri.facet_view(facet).is_ok())
        );
        // The sampler exposes ridge handles only from 3D onward.
        assert_eq!(refreshed.ridge_handles, []);
        tri.validate_realization().unwrap();
        assert_eq!(counters.proposal_attempts, 2);
        assert_eq!(counters.proposal_rejections, 1);
        assert_eq!(counters.accepted_mutations, 1);
    }

    #[test]
    fn candidate_rejections_do_not_hide_internal_failures() {
        assert!(expected_candidate_kind(FlipFailureKind::BoundaryFacet));
        assert!(expected_candidate_kind(FlipFailureKind::MissingSimplex));
        // Three tetrahedra around a boundary edge can form a path on four
        // opposite vertices instead of the triangle required for a 3-2 move.
        let open_link = FlipEdgeAdjacencyError::InvalidOppositeVertexIncidence {
            expected_vertices: 3,
            found_vertices: 4,
            expected_occurrences: 2,
        };
        assert!(expected_candidate_rejection(&open_link.into()));
        let corrupt_index = FlipEdgeAdjacencyError::MissingVertexIncidence {
            vertex_key: VertexKey::default(),
            simplex_key: SimplexKey::default(),
        };
        assert!(!expected_candidate_rejection(&corrupt_index.into()));
        for kind in [
            FlipFailureKind::PredicateFailure,
            FlipFailureKind::StaleTopologyProposal,
            FlipFailureKind::WrongTopologyOwner,
        ] {
            assert!(!expected_candidate_kind(kind));
        }
    }

    #[test]
    fn canceled_csv_parent_respects_filesystem_aliases() {
        let dir = tempdir().unwrap();
        let csv = dir.path().join("progress.csv");
        fs::write(&csv, b"original").unwrap();
        let case_insensitive = dir.path().join("PROGRESS.csv").exists();
        for (name, conflict) in [("report", case_insensitive), ("Report", true)] {
            let result = PachnerStressArtifacts::try_new(
                Some(dir.path().join("Report/../progress.csv")),
                Some(dir.path().join(name)),
                false,
            );
            if conflict {
                assert_matches!(
                    result,
                    Err(PachnerStressError::DuplicateArtifactPath { .. })
                );
            } else {
                result.unwrap();
            }
            assert!(!dir.path().join("Report").exists());
            assert_eq!(fs::read(&csv).unwrap(), b"original");
        }
    }

    #[test]
    fn rejected_summary_leaves_canceled_parents_absent() {
        let dir = tempdir().unwrap();
        fs::create_dir(dir.path().join("existing-dir")).unwrap();
        assert!(
            PachnerStressArtifacts::try_new(
                None,
                Some(dir.path().join("absent/../existing-dir")),
                false
            )
            .is_err()
        );
        assert!(!dir.path().join("absent").exists());
    }

    #[test]
    fn preflight_protects_existing_outputs_from_missing_parent_aliases() {
        let directory = tempdir().unwrap();
        let first = directory.path().join("progress.csv");
        let second = directory.path().join("summary.json");
        fs::write(&first, b"saved").unwrap();
        fs::hard_link(&first, &second).unwrap();
        let alias = directory.path().join("absent/../summary.json");
        let missing = directory.path().join("new");
        for (a, b) in [(&first, &alias), (&missing, &missing.join("../other"))] {
            for (progress, summary) in [(a, b), (b, a)] {
                assert_matches!(
                    PachnerStressArtifacts::try_new(
                        Some(progress.clone()),
                        Some(summary.clone()),
                        false
                    ),
                    Err(PachnerStressError::DuplicateArtifactPath { .. })
                );
            }
        }
        assert!(
            PachnerStressArtifacts::try_new(
                Some(first.clone()),
                Some(directory.path().to_owned()),
                false
            )
            .is_err()
        );
        assert!(!missing.exists());
        assert_eq!(fs::read(first).unwrap(), b"saved");
        assert_eq!(fs::read(second).unwrap(), b"saved");
    }

    #[test]
    fn artifacts_reject_duplicate_paths_before_storage() {
        let path = PathBuf::from("target/notebooks/pachner/shared.csv");
        let error = PachnerStressArtifacts::try_new(Some(path.clone()), Some(path), true)
            .expect_err("duplicate artifact paths should fail validation");

        let PachnerStressError::DuplicateArtifactPath {
            progress_path,
            summary_path,
        } = error
        else {
            panic!("expected DuplicateArtifactPath error, got {error:?}");
        };
        assert_eq!(
            progress_path,
            Path::new("target/notebooks/pachner/shared.csv")
        );
        assert_eq!(
            summary_path,
            Path::new("target/notebooks/pachner/shared.csv")
        );
    }

    #[test]
    fn reject_nested_artifacts_before_creating_either_output() {
        let scratch = tempdir().expect("scratch directory should be created");
        let parent = scratch.path().join("summary.json");
        let child = parent.join("progress.csv");
        for (progress, summary) in [(&child, &parent), (&parent, &child)] {
            assert_matches!(
                PachnerStressArtifacts::try_new(
                    Some(progress.clone()),
                    Some(summary.clone()),
                    true
                ),
                Err(PachnerStressError::DuplicateArtifactPath { .. })
            );
            assert!(!parent.exists());
        }
    }

    #[test]
    fn lexical_aliases_share_one_diagnostic_artifact_identity() {
        let scratch = tempdir().expect("scratch directory should be created");
        let directory = scratch.path().join("missing");
        let direct = ArtifactPath::try_new(directory.join("summary.json"))
            .expect("direct output path should validate");
        let alias = ArtifactPath::try_new(directory.join("nested/../summary.json"))
            .expect("aliased output path should validate");

        assert!(
            artifact_paths_conflict(&direct, &alias)
                .expect("diagnostic artifact identities should compare")
        );
    }

    #[test]
    fn distinct_missing_names_keep_distinct_artifact_identities() {
        let scratch = tempdir().expect("scratch directory should be created");
        let directory = scratch.path();
        let first = ArtifactPath::try_new(directory.join("progress.csv"))
            .expect("first output path should validate");
        let second = ArtifactPath::try_new(directory.join("summary.json"))
            .expect("second output path should validate");

        assert!(
            !artifact_paths_conflict(&first, &second)
                .expect("distinct diagnostic artifact identities should compare")
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_missing_names_keep_exact_artifact_identities() {
        let scratch = tempdir().expect("scratch directory should be created");
        let directory = scratch.path();
        let first_name = OsString::from_vec(vec![b'a', 0xfe, b'.', b'c', b's', b'v']);
        let second_name = OsString::from_vec(vec![b'a', 0xff, b'.', b'c', b's', b'v']);
        let first = directory.join(first_name);
        let second = directory.join(second_name);

        assert_ne!(
            artifact_path_identity(&first)
                .expect("first non-UTF-8 artifact identity should resolve"),
            artifact_path_identity(&second)
                .expect("second non-UTF-8 artifact identity should resolve")
        );
    }

    #[test]
    fn missing_name_collisions_follow_the_destination_filesystem_case_rules() {
        let scratch = tempdir().expect("scratch directory should be created");
        let directory = scratch.path();
        let case_probe_upper = directory.join("CaseProbe");
        let case_probe_lower = directory.join("caseprobe");
        fs::write(&case_probe_upper, b"upper").expect("case probe should be created");
        let case_sensitive = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&case_probe_lower)
        {
            Ok(file) => {
                drop(file);
                fs::remove_file(&case_probe_lower).expect("lower case probe should be removed");
                true
            }
            Err(source) if source.kind() == io::ErrorKind::AlreadyExists => false,
            Err(source) => panic!("lower case probe should be created: {source}"),
        };
        fs::remove_file(case_probe_upper).expect("upper case probe should be removed");

        let upper = ArtifactPath::try_new(directory.join("Progress.csv"))
            .expect("upper-case output path should validate");
        let lower = ArtifactPath::try_new(directory.join("progress.csv"))
            .expect("lower-case output path should validate");
        assert_eq!(
            artifact_paths_conflict(&upper, &lower)
                .expect("filesystem-aware diagnostic artifact identities should compare"),
            !case_sensitive
        );
    }

    #[test]
    fn existing_hard_link_aliases_share_one_diagnostic_artifact_identity() {
        let scratch = tempdir().expect("scratch directory should be created");
        let directory = scratch.path();
        let original = directory.join("original.json");
        let alias = directory.join("alias.json");
        fs::write(&original, b"fixture").expect("scratch artifact should be written");
        fs::hard_link(&original, &alias).expect("scratch hard link should be created");

        let original = ArtifactPath::try_new(original).expect("original path should validate");
        let alias = ArtifactPath::try_new(alias).expect("hard-link path should validate");
        assert!(
            artifact_paths_conflict(&original, &alias)
                .expect("existing diagnostic artifact identities should compare")
        );
    }

    #[cfg(unix)]
    #[test]
    fn dangling_symlink_artifacts_are_rejected_before_storage() {
        let scratch = tempdir().expect("scratch directory should be created");
        let directory = scratch.path();
        let direct = directory.join("summary.json");
        let alias = directory.join("progress.csv");
        symlink(Path::new("summary.json"), &alias)
            .expect("scratch dangling symlink should be created");
        let expected_path = fs::canonicalize(directory)
            .expect("scratch directory should resolve")
            .join("progress.csv");

        assert!(matches!(
            PachnerStressArtifacts::try_new(Some(alias.clone()), None, false),
            Err(PachnerStressError::Artifact {
                source: ArtifactOutputError::ResolveIdentity { .. }
            })
        ));
        assert!(!direct.exists());

        for (progress_path, summary_path) in [
            (alias.clone(), direct.clone()),
            (direct.clone(), alias.clone()),
        ] {
            let error =
                PachnerStressArtifacts::try_new(Some(progress_path), Some(summary_path), false)
                    .expect_err("dangling symlinks must fail before artifact creation");
            let PachnerStressError::Artifact {
                source: ArtifactOutputError::ResolveIdentity { path, source },
            } = error
            else {
                panic!("expected ResolveIdentity error, got {error:?}");
            };
            assert_eq!(path, expected_path);
            assert_eq!(source.kind(), io::ErrorKind::NotFound);
            assert!(!direct.exists(), "validation must not create the target");
            assert_eq!(
                fs::read_link(&alias).expect("validation must preserve the symlink"),
                Path::new("summary.json")
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_prefixes_share_one_missing_diagnostic_artifact_identity() {
        let scratch = tempdir().expect("scratch directory should be created");
        let directory = scratch.path();
        let real_directory = directory.join("real");
        let alias_directory = directory.join("alias");
        fs::create_dir_all(&real_directory).expect("real scratch directory should be created");
        symlink(Path::new("real"), &alias_directory)
            .expect("scratch directory symlink should be created");

        let direct = ArtifactPath::try_new(real_directory.join("summary.json"))
            .expect("direct missing-file path should validate");
        let alias = ArtifactPath::try_new(alias_directory.join("summary.json"))
            .expect("symlinked missing-file path should validate");
        assert!(
            artifact_paths_conflict(&direct, &alias)
                .expect("symlinked diagnostic artifact identities should compare")
        );
    }

    #[cfg(unix)]
    #[test]
    fn parent_traversal_resolves_existing_symlink_components_first() {
        let scratch = tempdir().expect("scratch directory should be created");
        let directory = scratch.path();
        let real_directory = directory.join("real");
        let nested_directory = real_directory.join("nested");
        let alias_directory = directory.join("alias");
        fs::create_dir_all(&nested_directory).expect("nested scratch directory should be created");
        symlink(Path::new("real/nested"), &alias_directory)
            .expect("scratch directory symlink should be created");

        let direct = ArtifactPath::try_new(real_directory.join("summary.json"))
            .expect("direct missing-file path should validate");
        let alias = ArtifactPath::try_new(alias_directory.join("../summary.json"))
            .expect("symlink-parent missing-file path should validate");
        assert!(
            artifact_paths_conflict(&direct, &alias)
                .expect("symlink-parent diagnostic artifact identities should compare")
        );
    }

    #[test]
    fn progress_writer_flushes_header_on_create() {
        let scratch = tempdir().expect("scratch directory should be created");
        let path = scratch.path().join("nested/progress.csv");
        let artifact_path =
            ArtifactPath::try_new(path.clone()).expect("progress path should validate");
        let writer = create_progress_writer(&artifact_path)
            .expect("progress writer should create parent directories and header");
        let visible_len = fs::metadata(&path)
            .expect("progress CSV should exist while writer is alive")
            .len();
        assert!(
            visible_len > 0,
            "progress CSV header should be visible before the run finishes"
        );
        drop(writer);

        let header = fs::read_to_string(&path).expect("progress CSV header should be readable");
        assert_eq!(
            header,
            "schema_version,dimension,label,mode,validation_scope,sequence,completed_steps,configured_steps,\
             proposal_attempts,accepted_mutations,candidate_misses,proposal_rejections,validations,\
             validation_nanos,acceptance_rate,vertices,simplices\n"
        );
    }

    #[test]
    fn acceptance_rate_uses_completed_proposals_not_configured_steps() {
        let counters = PachnerStressCounters {
            proposal_attempts: 2,
            accepted_mutations: 1,
            ..PachnerStressCounters::default()
        };

        assert_relative_eq!(
            stress_acceptance_rate(counters).expect("bounded counters should convert"),
            0.5
        );
    }

    #[test]
    fn acceptance_rate_covers_maximum_round_trip_proposal_domain() {
        let maximum_steps = u128::try_from(usize::MAX)
            .expect("the platform usize domain should fit u128 telemetry");
        let counters = PachnerStressCounters {
            proposal_attempts: maximum_steps * 2,
            accepted_mutations: maximum_steps * 2 - 1,
            ..PachnerStressCounters::default()
        };

        let rate = stress_acceptance_rate(counters)
            .expect("the accepted usize counter domain should convert end-to-end");
        assert!(rate.is_finite());
        assert!((0.0..=1.0).contains(&rate));
    }
}
