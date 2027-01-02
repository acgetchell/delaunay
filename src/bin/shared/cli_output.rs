#![forbid(unsafe_code)]

//! Validated artifact destinations and contextual output errors for the CLI.

use serde::Serialize;
use serde_json::Error as JsonError;
use tempfile::{Builder as TempFileBuilder, NamedTempFile};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::{
    env,
    fmt::{self, Display, Formatter},
    fs,
    io::{self, BufWriter, Write},
    path::{Component, Path, PathBuf, is_separator},
    process::ExitCode,
};

/// Report a semantic or execution failure without mixing it into stdout.
pub fn exit_with_error(error: impl Display) -> ExitCode {
    let _ = writeln!(io::stderr().lock(), "error: {error}");
    ExitCode::FAILURE
}

/// Exact path identity split at the first missing filesystem component.
#[derive(Debug, Eq, PartialEq)]
pub struct ArtifactPathIdentity {
    pub(crate) existing_prefix: PathBuf,
    pub(crate) missing_suffix: PathBuf,
}

/// Resolve the existing filesystem anchor while retaining every missing component exactly.
pub fn artifact_path_identity(path: &Path) -> Result<ArtifactPathIdentity, ArtifactOutputError> {
    let absolute = if path.is_absolute() {
        path.to_owned()
    } else {
        let working_directory = env::current_dir()
            .map_err(|source| ArtifactOutputError::WorkingDirectory { source })?;
        working_directory.join(path)
    };
    canonicalize_existing_prefix(&absolute)
}

/// Canonicalize only components whose filesystem identity already exists.
fn canonicalize_existing_prefix(path: &Path) -> Result<ArtifactPathIdentity, ArtifactOutputError> {
    let mut existing_prefix = PathBuf::new();
    let mut missing_suffix = PathBuf::new();

    let mut components = path.components().peekable();
    while let Some(component) = components.next() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if missing_suffix.as_os_str().is_empty() {
                    existing_prefix.pop();
                } else {
                    missing_suffix.pop();
                }
            }
            Component::Prefix(_) | Component::RootDir => {
                existing_prefix.push(component.as_os_str());
            }
            Component::Normal(name) if missing_suffix.as_os_str().is_empty() => {
                let candidate = existing_prefix.join(name);
                // A dangling symlink is an existing entry, not a new output name.
                // Canonicalization must reject it before either artifact is opened.
                match fs::symlink_metadata(&candidate) {
                    Ok(_) => {
                        existing_prefix = fs::canonicalize(&candidate).map_err(|source| {
                            ArtifactOutputError::ResolveIdentity {
                                path: candidate,
                                source,
                            }
                        })?;
                        // A file cannot be traversed, even by a following "..".
                        if components.peek().is_some() && !existing_prefix.is_dir() {
                            return Err(ArtifactOutputError::NotDirectory {
                                path: existing_prefix,
                            });
                        }
                    }
                    Err(source) if source.kind() == io::ErrorKind::NotFound => {
                        missing_suffix.push(name);
                    }
                    Err(source) => {
                        return Err(ArtifactOutputError::Inspect {
                            path: candidate,
                            source,
                        });
                    }
                }
            }
            Component::Normal(name) => missing_suffix.push(name),
        }
    }

    if existing_prefix.as_os_str().is_empty() {
        return Err(ArtifactOutputError::UnresolvablePath {
            path: path.to_owned(),
        });
    }
    Ok(ArtifactPathIdentity {
        existing_prefix,
        missing_suffix,
    })
}

/// A new or regular artifact destination checked before accepting a command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArtifactPath {
    requested: PathBuf,
}

impl ArtifactPath {
    /// Reject invalid file names and unsupported destinations without creating parents.
    pub fn try_new(requested: PathBuf) -> Result<Self, ArtifactOutputError> {
        if requested.as_os_str().is_empty() {
            return Err(ArtifactOutputError::EmptyPath);
        }

        // Path components normalize a trailing separator or "/.". Check
        // the original spelling before opening any companion artifact.
        let bytes = requested.as_os_str().as_encoded_bytes();
        let prefix = bytes.strip_suffix(b".").unwrap_or(bytes);
        if requested.file_name().is_none()
            || prefix
                .last()
                .is_some_and(|&byte| is_separator(char::from(byte)))
        {
            return Err(ArtifactOutputError::UnsupportedDestination { path: requested });
        }
        let destination = Self { requested };
        destination.preflight()?;
        Ok(destination)
    }

    /// Return the user-requested path used for diagnostics and file creation.
    pub fn as_path(&self) -> &Path {
        &self.requested
    }

    /// Create this destination's parent directories without opening the file.
    pub fn create_parent(&self) -> Result<(), ArtifactOutputError> {
        if let Some(parent) = self
            .requested
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent).map_err(|source| ArtifactOutputError::CreateParent {
                path: parent.to_owned(),
                source,
            })?;
        }

        Ok(())
    }

    /// Resolve the parent without creating it. Keep the leaf visible to `symlink_metadata`.
    pub(crate) fn preflight(&self) -> Result<(), ArtifactOutputError> {
        let path = self.as_path();
        let parent = artifact_path_identity(path.parent().unwrap_or_else(|| Path::new(".")))?;
        let name = path
            .file_name()
            .ok_or_else(|| ArtifactOutputError::UnsupportedDestination {
                path: path.to_owned(),
            })?;
        let resolved = parent
            .existing_prefix
            .join(parent.missing_suffix)
            .join(name);
        // Preserve the path and OS error for dangling links during argument parsing.
        if resolved.is_symlink() {
            fs::canonicalize(&resolved).map_err(|source| ArtifactOutputError::ResolveIdentity {
                path: resolved,
                source,
            })?;
            return Err(ArtifactOutputError::UnsupportedDestination {
                path: path.to_owned(),
            });
        }
        self.destination_permissions(&resolved)?;
        Ok(())
    }

    fn destination_permissions(
        &self,
        path: &Path,
    ) -> Result<Option<fs::Permissions>, ArtifactOutputError> {
        match fs::symlink_metadata(path) {
            Ok(metadata) if metadata.is_file() => Ok(Some(metadata.permissions())),
            Ok(_) => Err(ArtifactOutputError::UnsupportedDestination {
                path: self.requested.clone(),
            }),
            Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(ArtifactOutputError::Inspect {
                path: self.requested.clone(),
                source,
            }),
        }
    }

    /// Create a sibling temporary file without truncating the previous artifact.
    pub(crate) fn stage(&self) -> Result<NamedTempFile, ArtifactOutputError> {
        self.create_parent()?;
        let permissions = self.destination_permissions(self.as_path())?;
        let parent = self
            .requested
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut builder = TempFileBuilder::new();
        builder.prefix(".delaunay-artifact-");
        // Match File::create's mode for new outputs without widening an existing
        // file's permissions while its replacement is being written.
        #[cfg(unix)]
        {
            builder.permissions(permissions.unwrap_or_else(|| fs::Permissions::from_mode(0o666)));
        }
        #[cfg(not(unix))]
        let _ = permissions;
        builder
            .tempfile_in(parent)
            .map_err(|source| ArtifactOutputError::Open {
                path: self.requested.clone(),
                source,
            })
    }

    /// Publish a flushed artifact. The open handle also supports live CSV progress.
    pub(crate) fn publish(
        &self,
        temporary: NamedTempFile,
    ) -> Result<fs::File, ArtifactOutputError> {
        // Recheck after serialization, which may take time or invoke caller code.
        if let Some(permissions) = self.destination_permissions(self.as_path())? {
            temporary
                .as_file()
                .set_permissions(permissions)
                .map_err(|source| ArtifactOutputError::Publish {
                    path: self.requested.clone(),
                    source,
                })?;
        }
        temporary
            .persist(&self.requested)
            .map_err(|error| ArtifactOutputError::Publish {
                path: self.requested.clone(),
                source: error.error,
            })
    }

    fn write_json(&self, value: &impl Serialize) -> Result<(), ArtifactOutputError> {
        let mut temporary = self.stage()?;
        {
            let mut writer = BufWriter::new(temporary.as_file_mut());
            serde_json::to_writer_pretty(&mut writer, value).map_err(|source| {
                ArtifactOutputError::Serialize {
                    destination: ArtifactDestination::Path(self.requested.clone()),
                    source,
                }
            })?;
            writer.flush().map_err(|source| self.flush_error(source))?;
        }

        self.publish(temporary)?;
        Ok(())
    }

    /// Attach this destination to a final artifact-flush failure.
    pub fn flush_error(&self, source: io::Error) -> ArtifactOutputError {
        ArtifactOutputError::Flush {
            path: self.requested.clone(),
            source,
        }
    }
}

/// Write pretty JSON to a validated path or to stdout.
///
/// File output replaces the destination atomically after serialization and flush
/// succeed. Existing symlinks and non-regular files are rejected. Parent-directory
/// symlinks are allowed. This does not synchronize data to disk for crash durability.
pub fn write_json_output(
    value: &impl Serialize,
    path: Option<&ArtifactPath>,
) -> Result<(), ArtifactOutputError> {
    if let Some(path) = path {
        path.write_json(value)?;
    } else {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        serde_json::to_writer_pretty(&mut handle, value).map_err(|source| {
            ArtifactOutputError::Serialize {
                destination: ArtifactDestination::Stdout,
                source,
            }
        })?;
        writeln!(handle)
            .and_then(|()| handle.flush())
            .map_err(|source| ArtifactOutputError::WriteStdout { source })?;
    }
    Ok(())
}

/// Human-readable JSON destination carried by serialization diagnostics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ArtifactDestination {
    /// Standard output.
    Stdout,
    /// A requested file path.
    Path(PathBuf),
}

impl Display for ArtifactDestination {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stdout => formatter.write_str("stdout"),
            Self::Path(path) => write!(formatter, "{}", path.display()),
        }
    }
}

/// Typed failures while validating or writing a CLI artifact destination.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ArtifactOutputError {
    /// An empty output path cannot identify a file.
    #[error("artifact path must not be empty")]
    EmptyPath,
    /// The process working directory could not be read for path comparison.
    #[error("failed to resolve the working directory for an artifact path: {source}")]
    WorkingDirectory {
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },

    /// No existing ancestor could anchor an artifact identity.
    #[error("artifact path has no resolvable existing ancestor: {path:?}")]
    UnresolvablePath {
        /// Rejected path.
        path: PathBuf,
    },

    /// An existing path prefix could not be canonicalized.
    #[error("failed to resolve artifact path identity for {path:?}: {source}")]
    ResolveIdentity {
        /// Existing prefix being canonicalized.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },

    /// An intermediate path component cannot contain another entry.
    #[error("artifact parent {path:?} must be a directory")]
    NotDirectory {
        /// Existing non-directory component.
        path: PathBuf,
    },
    /// The destination's file type could not be inspected.
    #[error("failed to inspect artifact {path:?}: {source}")]
    Inspect {
        /// Requested artifact path.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },
    /// Artifact publication requires a missing destination or an ordinary file.
    #[error("Artifact {path:?} must be a regular file or a new path; symlinks are not allowed")]
    UnsupportedDestination {
        /// Requested artifact path.
        path: PathBuf,
    },
    /// An artifact parent directory could not be created.
    #[error("failed to create artifact directory {path:?}: {source}")]
    CreateParent {
        /// Parent directory requested by the caller.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },
    /// An artifact file could not be opened for writing.
    #[error("failed to open artifact {path:?} for writing: {source}")]
    Open {
        /// Requested artifact path.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },
    /// JSON serialization failed for the selected destination.
    #[error("failed to serialize JSON to {destination}: {source}")]
    Serialize {
        /// Requested output destination.
        destination: ArtifactDestination,
        /// Underlying JSON serialization error.
        #[source]
        source: JsonError,
    },
    /// A final artifact flush failed.
    #[error("failed to flush artifact {path:?}: {source}")]
    Flush {
        /// Requested artifact path.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },
    /// The completed temporary file could not replace the destination.
    #[error("failed to publish artifact {path:?}: {source}")]
    Publish {
        /// Requested artifact path.
        path: PathBuf,
        /// Underlying operating-system error.
        #[source]
        source: io::Error,
    },
    /// Completing or flushing stdout failed.
    #[error("failed to write JSON to stdout: {source}")]
    WriteStdout {
        /// Underlying standard-output error.
        #[source]
        source: io::Error,
    },
}
