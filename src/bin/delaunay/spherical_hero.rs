#![forbid(unsafe_code)]

//! Deterministic spherical-hero artifact command for the CLI.

use crate::{
    cli_output::{ArtifactPath, write_json_output},
    config::{CliError, VertexCountTarget},
};
use delaunay::prelude::construction::SphericalDelaunayBuilder;

use clap::Args;
use serde::Serialize;

use std::f64::consts::PI;
use std::{num::NonZeroU32, path::PathBuf};

const SPHERICAL_HERO_EXPORT_SCHEMA: &str = "delaunay.spherical_hero";
const SPHERICAL_HERO_EXPORT_SCHEMA_VERSION: u32 = 1;

/// Raw command-line arguments for `delaunay spherical-hero`.
#[derive(Debug, Args)]
pub struct SphericalHeroArgs {
    /// Number of deterministic Fibonacci-sphere vertices (4 through 4294967295).
    #[arg(short = 'n', long, default_value_t = 160)]
    vertices: usize,
    /// Write JSON to a new or regular file instead of stdout.
    #[arg(short, long)]
    output: Option<PathBuf>,
}

impl SphericalHeroArgs {
    /// Validate the `S^2` vertex count.
    pub fn into_validated(self) -> Result<SphericalHeroConfig, CliError> {
        let vertices = u32::try_from(self.vertices).map_err(|_| CliError::TooManyVertices {
            target: VertexCountTarget::SphericalHero,
            vertices: self.vertices,
            maximum: u32::MAX,
        })?;
        let vertices = NonZeroU32::new(vertices)
            .filter(|vertices| vertices.get() >= 4)
            .ok_or(CliError::TooFewVertices {
                target: VertexCountTarget::SphericalHero,
                vertices: self.vertices,
                minimum: 4,
            })?;
        Ok(SphericalHeroConfig {
            vertices,
            output: self.output.map(ArtifactPath::try_new).transpose()?,
        })
    }
}

/// Validated deterministic `S^2` hero configuration.
#[derive(Debug)]
pub struct SphericalHeroConfig {
    vertices: NonZeroU32,
    output: Option<ArtifactPath>,
}

/// Detached `S^2` triangulation rendered by the spherical hero notebook.
#[derive(Debug, Serialize)]
struct SphericalHeroExport {
    schema: &'static str,
    schema_version: u32,
    intrinsic_dimension: usize,
    ambient_dimension: usize,
    vertices: Vec<Vec<f64>>,
    simplices: Vec<Vec<usize>>,
}

fn spherical_buffer(vertices: usize) -> Result<Vec<[f64; 3]>, CliError> {
    let mut points = Vec::new();
    points
        .try_reserve_exact(vertices)
        .map_err(|source| CliError::SphericalPointAllocation { vertices, source })?;
    Ok(points)
}

/// Build and emit a deterministic `S^2` Delaunay triangulation in `R^3`.
///
/// Use the [spherical Fibonacci grid](https://github.com/acgetchell/delaunay/blob/main/REFERENCES.md#minimum-distance-and-spherical-sampling)
/// with midpoint heights and a golden-angle step (reflected longitude).
pub fn run(config: &SphericalHeroConfig) -> Result<(), CliError> {
    let vertex_count = config.vertices.get();
    let count = f64::from(vertex_count);
    let golden_angle = PI * (3.0 - 5.0_f64.sqrt());
    let mut points = spherical_buffer(vertex_count as usize)?;
    points.extend((0..vertex_count).map(|index| {
        let position = f64::from(index) + 0.5;
        let z = 1.0 - 2.0 * position / count;
        let radial = (-z).mul_add(z, 1.0).sqrt();
        let azimuth = golden_angle * f64::from(index);
        [radial * azimuth.cos(), radial * azimuth.sin(), z]
    }));
    let triangulation = SphericalDelaunayBuilder::<2>::try_new(points)?.build()?;
    let export = SphericalHeroExport {
        schema: SPHERICAL_HERO_EXPORT_SCHEMA,
        schema_version: SPHERICAL_HERO_EXPORT_SCHEMA_VERSION,
        intrinsic_dimension: triangulation.dimension(),
        ambient_dimension: triangulation.ambient_dimension(),
        vertices: triangulation
            .points()
            .iter()
            .map(|point| point.coords().to_vec())
            .collect(),
        simplices: triangulation
            .simplices()
            .iter()
            .map(|simplex| simplex.vertex_indices().to_vec())
            .collect(),
    };
    write_json_output(&export, config.output.as_ref())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn spherical_capacity_overflow_is_a_typed_error() {
        assert_matches!(
            spherical_buffer(usize::MAX),
            Err(CliError::SphericalPointAllocation {
                vertices: usize::MAX,
                ..
            })
        );
    }
}
