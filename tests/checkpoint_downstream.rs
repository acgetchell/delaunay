//! Isolated downstream checkpoint regression without JSON float round-tripping or Ciborium's std feature.

#![forbid(unsafe_code)]

use serde_json::{Deserializer, Value};
#[cfg(unix)]
use std::{ffi::OsString, os::unix::ffi::OsStringExt};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

/// Preserve native checkout paths when preparing the isolated Cargo consumer.
fn downstream_command(repository: &Path) -> Command {
    let mut command = Command::new(env!("CARGO"));
    command
        .args([
            "run",
            "--profile",
            "dev",
            "--quiet",
            "--offline",
            "--locked",
            "--message-format=json-render-diagnostics",
            "--manifest-path",
        ])
        .arg(repository.join("tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml"))
        .env(
            "CARGO_TARGET_DIR",
            Path::new(env!("CARGO_TARGET_TMPDIR")).join("checkpoint-no-float-roundtrip"),
        );
    command
}

/// Check the actual fixture build so a transitive feature cannot mask a regression.
fn assert_isolated_features(stdout: &[u8]) {
    let artifacts: Vec<_> = Deserializer::from_slice(stdout)
        .into_iter::<Value>()
        .map(|message| message.expect("expected a Cargo JSON message"))
        .filter(|message| message["reason"] == "compiler-artifact")
        .collect();

    for (name, forbidden) in [("serde_json", "float_roundtrip"), ("ciborium", "std")] {
        let mut found = false;
        for artifact in artifacts.iter().filter(|a| a["target"]["name"] == name) {
            found = true;
            let features = artifact["features"]
                .as_array()
                .expect("Cargo artifact must report enabled features");
            assert!(
                !features.iter().any(|feature| feature == forbidden),
                "downstream fixture unexpectedly enabled {name}/{forbidden}"
            );
        }
        assert!(found, "Cargo reported no artifact for {name}");
    }
}

#[test]
fn downstream_json_without_float_roundtrip_preserves_checkpoint_bits() {
    let repository = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let manifest = repository.join("tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml");
    if !manifest.is_file() {
        assert!(
            repository.join(".cargo_vcs_info.json").is_file(),
            "isolated downstream fixture is missing from the repository checkout: {}",
            manifest.display()
        );
        return;
    }
    let output = downstream_command(&repository)
        // The parent workspace defines this profile, but the isolated consumer does not.
        .env("CARGO_BUILD_PROFILE", "perf")
        .output()
        .expect("isolated downstream fixture should run");
    assert!(
        output.status.success(),
        "fixture failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_isolated_features(&output.stdout);
}

#[cfg(unix)]
#[test]
fn downstream_command_preserves_non_utf8_checkout_paths() {
    let repository = PathBuf::from(OsString::from_vec(b"checkout with spaces-\xff".to_vec()));
    let command = downstream_command(&repository);
    let manifest = repository.join("tests/fixtures/checkpoint_no_float_roundtrip/Cargo.toml");
    assert_eq!(command.get_args().last(), Some(manifest.as_os_str()));
}
