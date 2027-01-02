//! Fixed-size construction, editing, validation and quality profile.

#![forbid(unsafe_code)]

use crate::bench_utils::OrAbort;
use crate::diagnostic_args::ProfileDimension;
use crate::profiling_fixtures::{
    construct_triangulation, generated_points_in_range, seed_for_case, wide_bounds,
};
use delaunay::call_counts::{self, CallCounts, Dimension, Operation};
use delaunay::prelude::construction::Vertex;
use delaunay::prelude::geometry::{
    AdaptiveKernel, ExactPredicates, normalized_volume, radius_ratio,
};
use std::io::{self, Write};
use uuid::Uuid;

/// Let the construction benchmark run one dimension per process so external
/// coverage and thread-local counts observe the same workload.
pub fn run(dimension: ProfileDimension) {
    match dimension {
        ProfileDimension::D2 => profile::<2>(),
        ProfileDimension::D3 => profile::<3>(),
        ProfileDimension::D4 => profile::<4>(),
        ProfileDimension::D5 => profile::<5>(),
    }
}

/// Snapshot each phase separately so construction calls cannot inflate validation counts.
fn profile<const D: usize>()
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    const N: usize = 24;
    let seed = seed_for_case::<D>(N);
    let points = generated_points_in_range::<D>(N + 1, wide_bounds(), seed);
    let vertices: Vec<_> = points
        .into_iter()
        .enumerate()
        .map(|(i, point)| {
            let id = Uuid::from_u128(
                0x0000_0000_0000_4000_8000_0000_0000_0000 | u128::try_from(i).or_abort(),
            );
            Vertex::try_new_with_uuid(point, id, None).or_abort()
        })
        .collect();
    call_counts::reset();
    let mut owner = construct_triangulation(&vertices[..N], seed);
    let build = call_counts::take();
    assert_eq!(owner.number_of_vertices(), N);
    owner.insert_vertex(vertices[N]).or_abort();
    let insert = call_counts::take();
    assert_eq!(owner.number_of_vertices(), N + 1);
    owner.validate().or_abort();
    let validate = call_counts::take();
    let simplices = owner.number_of_simplices();
    assert!(simplices > 0);
    for (key, _) in owner.simplices() {
        let volume = normalized_volume(owner.as_triangulation(), key).or_abort();
        let ratio = radius_ratio(owner.as_triangulation(), key).or_abort();
        assert!(volume.is_finite() && volume > 0.0);
        assert!(ratio.is_finite() && ratio > 0.0);
    }
    let quality = call_counts::take();
    let d = Dimension::Exact(D);
    for op in [Operation::NormalizedVolume, Operation::RadiusRatio] {
        assert_eq!(quality.get(op, d), u64::try_from(simplices).or_abort());
    }
    let phases = [
        ("build", build),
        ("insert", insert),
        ("validate", validate),
        ("quality", quality),
    ];
    write_csv::<D>(seed, simplices, phases).or_abort();
}

/// Emit one row per nonzero phase, operation and bucket with the seed and final mesh size.
fn write_csv<const D: usize>(
    seed: u64,
    simplices: usize,
    phases: [(&str, CallCounts); 4],
) -> io::Result<()> {
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "dimension,seed,final_simplices,phase,operation,bucket,calls"
    )?;
    for (phase, counts) in phases {
        for (op, bucket, n) in counts.iter() {
            writeln!(out, "{D},{seed},{simplices},{phase},{op:?},{bucket:?},{n}")?;
        }
    }
    out.flush()
}
