//! Regression tests for fixed Delaunay triangulation bugs.
//!
//! Add new fixed-bug regression cases here rather than creating issue-specific
//! integration test crates, unless the case needs separate crate-level setup,
//! feature flags, or profile isolation.

#![forbid(unsafe_code)]

use delaunay::flips::{BistellarFlips, FlipError, SimplexKey};
use delaunay::geometry::kernel::{AdaptiveKernel, ExactPredicates, FastKernel, Kernel};
use delaunay::prelude::checkpoint::{
    DelaunayCheckpoint, DelaunayCheckpointLoadError, DelaunayCheckpointV1,
};
use delaunay::prelude::construction::{
    ConstructionOptions, ConstructionStatistics, DelaunayConstructionFailure,
    DelaunayIncrementalBuilder, DelaunayIncrementalBuilderError, DelaunayTriangulation,
    DelaunayTriangulationBuilder, DelaunayTriangulationConstructionError, InsertionOrderStrategy,
    RetryPolicy, TopologyGuarantee, Vertex,
};
use delaunay::prelude::delaunayize::{DelaunayRefinementBuilder, DelaunayizeError};
use delaunay::prelude::diagnostics::DuplicateDetectionCollector;
use delaunay::prelude::generators::{
    RandomPointGenerationError, RandomTriangulationBuilder, generate_grid_points,
    generate_random_points_in_ball_seeded,
};
use delaunay::prelude::geometry::{
    ConsistencyResult, CoordinateConversionError, CoordinateRange, InSphere,
    InsphereConsistencyError, Point, RobustKernel, insphere, insphere_distance, insphere_lifted,
    robust_insphere, robust_insphere_checked, verify_insphere_consistency,
};
use delaunay::prelude::insertion::{HullExtensionReason, InsertionError};
use delaunay::prelude::ordering::{
    HilbertBitDepth, hilbert_indices_prequantized, hilbert_quantize_batch_in_range,
    hilbert_quantize_in_range,
};
use delaunay::prelude::pachner::{PachnerMove, PachnerMoves};
use delaunay::prelude::query::{ConvexHull, extract_hull_facet_set};
use delaunay::prelude::repair::DelaunayRepairError;
use delaunay::prelude::tds::{Tds, TdsBuilder, TdsBuilderError, TdsMutationError, VertexKey};
use delaunay::prelude::topology::spaces::{GlobalTopology, TopologyKind, ToroidalConstructionMode};
use delaunay::prelude::triangulation::{
    Triangulation, TriangulationBuilder, TriangulationBuilderError, TriangulationEditError,
    TriangulationSnapshot, build_initial_simplex,
};
use delaunay::prelude::validation::{
    DelaunayTriangulationValidationError, InvariantError, RefinementError,
    TriangulationRealizationValidationError, TriangulationValidationError, ValidationPolicy,
};
use delaunay::vertex;

use ciborium::Value as CborValue;
use duplicate_cloud::{duplicate_cloud_options, expected_duplicate_cloud_ids};
use serde::{Deserialize, Serialize};
use serde_json::{Error as JsonError, Value};
use tracing::Level;
use tracing::subscriber::{NoSubscriber, with_default};
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

use std::array::from_fn;
use std::cell::{Cell, OnceCell};
use std::collections::HashSet;
use std::env::{current_exe, var_os};
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;
use std::rc::Rc;
use std::sync::mpsc;
use std::thread::spawn;
use std::time::Duration;
use std::{assert_matches, io};

#[cfg(not(feature = "bench-logging"))]
#[path = "../benches/common/benchmark_logging.rs"]
mod benchmark_logging;
use benchmark_logging::{setup_filter, with_setup_logging};
#[cfg(all(feature = "bench-logging", feature = "count-calls"))]
use delaunay::call_counts;
#[cfg(all(feature = "bench-logging", feature = "count-calls"))]
use profiling_fixtures::seed_for_case;
#[cfg(feature = "bench-logging")]
use profiling_fixtures::{benchmark_logging, log_memory_sample, measure_construction_with_memory};

#[path = "../benches/common/bench_utils.rs"]
pub mod bench_utils;
#[path = "../benches/common/diagnostic_args.rs"]
mod diagnostic_args;
#[path = "common/duplicate_cloud.rs"]
mod duplicate_cloud;
#[path = "../benches/common/profiling_fixtures.rs"]
pub mod profiling_fixtures;

#[test]
fn duplicate_cloud_distinguishes_rounded_and_exact_epsilon_ties() {
    let vertices = [
        vertex!([1e-6, 1e-6]).unwrap(),
        vertex!([1.6e-6_f64.next_up(), 1.8e-6_f64.next_down()]).unwrap(),
        vertex!([1e-6, 2e-6]).unwrap(),
        vertex!([0.0, 0.0]).unwrap(),
    ];
    // The second point lies just inside the radius. The third is exactly
    // epsilon from the first and must survive despite being near the second.
    let expected = HashSet::from([vertices[0].uuid(), vertices[2].uuid(), vertices[3].uuid()]);
    let dt = DelaunayTriangulation::builder(&vertices)
        .construction_options(duplicate_cloud_options())
        .build()
        .unwrap();
    assert_eq!(
        dt.vertices().map(|(_, v)| v.uuid()).collect::<HashSet<_>>(),
        expected
    );
    assert_eq!(expected_duplicate_cloud_ids(&vertices), expected);
}

#[cfg(test)]
mod benchmark_commands {
    use super::diagnostic_args::{
        ConstructionTask, Diagnostic, DiagnosticArgumentError, ProfileDimension,
    };

    #[cfg(unix)]
    use std::os::unix::ffi::OsStringExt;
    use std::{
        error::Error,
        ffi::OsString,
        num::{IntErrorKind, ParseIntError},
    };

    fn parse(args: &[&str]) -> Result<Option<Diagnostic>, DiagnosticArgumentError> {
        Diagnostic::parse(args.iter().map(OsString::from))
    }

    #[test]
    fn ordinary_requests_stay_with_criterion() {
        for args in [
            &["--bench"][..],
            &["--list", "--bench"],
            &["--test", "tds_new_3d"],
            &["--help", "--count-calls=2"],
            &["--", "--count-calls=2"],
        ] {
            assert_eq!(parse(args), Ok(None));
        }
    }

    #[test]
    fn standalone_diagnostics_accept_cargo_suffix_and_direct_execution() {
        for (argument, dimension) in [
            ("--count-calls=2", ProfileDimension::D2),
            ("--count-calls=3", ProfileDimension::D3),
            ("--count-calls=4", ProfileDimension::D4),
            ("--count-calls=5", ProfileDimension::D5),
        ] {
            for args in [&[argument][..], &[argument, "--bench"]] {
                assert_eq!(parse(args), Ok(Some(Diagnostic::CallProfile(dimension))));
            }
        }
        for (args, filter, expected) in [
            (&["--discover-seeds", "--bench"][..], "", 2000),
            (
                &["--discover-seeds", "tds_new_3d", "1", "--bench"],
                "tds_new_3d",
                1,
            ),
        ] {
            let Some(Diagnostic::Construction {
                task: ConstructionTask::DiscoverSeeds { limit },
                filter: actual,
            }) = parse(args).unwrap()
            else {
                panic!("expected a seed search for {args:?}");
            };
            assert_eq!(actual, filter);
            assert_eq!(limit.get(), expected);
        }
        assert_eq!(
            parse(&["--export-metrics", "--bench"]),
            Ok(Some(Diagnostic::Construction {
                task: ConstructionTask::ExportMetrics,
                filter: String::new()
            }))
        );
    }

    #[test]
    fn malformed_or_mixed_diagnostics_never_start_a_workload() {
        for option in ["--count-calls", "--count-calls=6"] {
            assert_eq!(
                parse(&[option]),
                Err(DiagnosticArgumentError::CallDimension {
                    argument: option.into()
                })
            );
        }
        for args in [
            &["--count-calls=2", "--count-calls=3", "--bench"][..],
            &["--count-calls=2", "--help"],
            &["--count-calls=2", "--test"],
            &["--count-calls=2", "filter"],
        ] {
            assert_eq!(
                parse(args),
                Err(DiagnosticArgumentError::MixedCallProfile),
                "{args:?}"
            );
        }
        let zero = parse(&["--discover-seeds", "tds_new", "0"]).unwrap_err();
        let DiagnosticArgumentError::SeedLimit { argument, source } = &zero else {
            panic!("expected an invalid seed limit, got {zero:?}");
        };
        assert_eq!(argument, "0");
        assert_eq!(source.kind(), &IntErrorKind::Zero);
        assert_eq!(
            zero.source()
                .and_then(|cause| cause.downcast_ref::<ParseIntError>()),
            Some(source),
        );
        assert_eq!(
            parse(&["--discover-seeds", "tds_new", "1", "extra"]),
            Err(DiagnosticArgumentError::ExtraDiscoveryArgument)
        );
        assert_eq!(
            parse(&["--export-metrics", "--list"]),
            Err(DiagnosticArgumentError::ConstructionFilter {
                argument: "--list".into()
            })
        );
        assert_eq!(
            parse(&["--export-metrics", "filter", "1"]),
            Err(DiagnosticArgumentError::ExtraExportArgument)
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_filter_returns_an_error_instead_of_panicking() {
        let result = Diagnostic::parse([
            OsString::from("--export-metrics"),
            OsString::from_vec(vec![0xff]),
        ]);
        assert_eq!(
            result,
            Err(DiagnosticArgumentError::NonUtf8 { position: 2 })
        );
    }
}

#[test]
fn random_builder_rejects_disabled_certification_before_sampling() {
    // The endpoints are valid but sampling their overflowing width would fail.
    let result = RandomTriangulationBuilder::<2>::try_new(
        NonZeroUsize::new(3).unwrap(),
        (-f64::MAX, f64::MAX),
    )
    .unwrap()
    .seed(42)
    .construction_options(ConstructionOptions::default().without_final_delaunay_enforcement())
    .build();
    assert_matches!(
        result,
        Err(DelaunayTriangulationConstructionError::Level5CertificationDisabled)
    );
}

/// Makes work performed on caller payloads observable even when a build fails.
#[derive(Debug)]
struct CountedPayload<'a>(&'a Cell<usize>);

impl Clone for CountedPayload<'_> {
    fn clone(&self) -> Self {
        self.0.set(self.0.get() + 1);
        Self(self.0)
    }
}

#[test]
fn random_builder_rejects_disabled_certification_before_cloning_payloads() {
    let clones = Cell::new(0);
    let result =
        RandomTriangulationBuilder::<2>::try_new(NonZeroUsize::new(3).unwrap(), (-1.0, 1.0))
            .unwrap()
            .construction_options(
                ConstructionOptions::default().without_final_delaunay_enforcement(),
            )
            .seed(42)
            .vertex_data(CountedPayload(&clones))
            .build();
    assert_matches!(
        result,
        Err(DelaunayTriangulationConstructionError::Level5CertificationDisabled)
    );
    assert_eq!(clones.get(), 0);
}

#[test]
fn periodic_builder_rejects_unsupported_dimension_before_cloning_payloads() {
    let clones = Cell::new(0);
    let vertices = [vertex!([0.25; 4]; data = CountedPayload(&clones)).unwrap()];
    let error = DelaunayTriangulationBuilder::new(&vertices)
        .try_toroidal([1.0; 4])
        .unwrap()
        .build()
        .unwrap_err();
    assert_matches!(
        error,
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::UnsupportedPeriodicDimension { dimension: 4, .. }
        }
    );
    assert_eq!(clones.get(), 0);
}

#[test]
fn periodic_builder_rejects_too_few_vertices_before_cloning_payloads() {
    let clones = Cell::new(0);
    let vertices = [vertex!([0.25; 2]; data = CountedPayload(&clones)).unwrap()];
    let failure = DelaunayTriangulationBuilder::new(&vertices)
        .try_toroidal([1.0; 2])
        .unwrap()
        .build_triangulation_with_statistics()
        .unwrap_err();
    assert_matches!(
        failure.error,
        DelaunayTriangulationConstructionError::Triangulation {
            source: DelaunayConstructionFailure::PeriodicImageInsufficientVertices {
                dimension: 2,
                minimum_vertex_count: 5,
                actual_vertex_count: 1,
            }
        }
    );
    assert_eq!(failure.statistics.inserted, 0);
    assert_eq!(clones.get(), 0);
}

#[test]
fn grid_limit_rejects_invalid_settings_before_generation() {
    const KEY: &str = "MAX_GRID_BYTES_SAFETY_CAP";
    const CHILD: &str = "DELAUNAY_TEST_GRID_LIMIT_CHILD";
    if var_os(CHILD).is_some() {
        let error = generate_grid_points::<1>(NonZeroUsize::MIN, 1.0, [0.0]).unwrap_err();
        assert!(error.to_string().contains(KEY), "{error}");
        assert_eq!(
            error,
            RandomPointGenerationError::InvalidGridByteCap {
                value: var_os(KEY).unwrap()
            }
        );
        return;
    }
    for raw in ["", "-1", "1GiB", "18446744073709551616"] {
        let output = Command::new(current_exe().unwrap())
            .args([
                "--exact",
                "grid_limit_rejects_invalid_settings_before_generation",
            ])
            .env(CHILD, "1")
            .env(KEY, raw)
            .output()
            .unwrap();
        assert!(output.status.success(), "{raw:?}: {output:?}");
    }
}

#[test]
fn grid_limit_rejects_unaddressable_buffers_before_coordinate_expansion() {
    const KEY: &str = "MAX_GRID_BYTES_SAFETY_CAP";
    if var_os(KEY).is_some_and(|cap| cap == usize::MAX.to_string().as_str()) {
        // The offset would collapse at index 1 if generation started.
        let result = generate_grid_points::<1>(NonZeroUsize::MAX, 1.0, [f64::MAX]);
        assert_matches!(
            result,
            Err(RandomPointGenerationError::GridAllocationTooLarge {
                required_bytes: usize::MAX, cap_bytes
            }) if cap_bytes == isize::MAX.unsigned_abs()
        );
        return;
    }
    let output = Command::new(current_exe().unwrap())
        .args([
            "--exact",
            "grid_limit_rejects_unaddressable_buffers_before_coordinate_expansion",
        ])
        .env(KEY, usize::MAX.to_string())
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
}

#[test]
fn malformed_benchmark_settings_never_select_a_different_workload() {
    const CHILD: &str = "DELAUNAY_TEST_BENCH_CONFIG_CHILD";
    if var_os(CHILD).is_some() {
        let _ = profiling_fixtures::criterion_config();
        assert_eq!(profiling_fixtures::benchmark_seed(), 0xbeef);
        assert_eq!(profiling_fixtures::benchmark_retry_attempts().get(), 1);
        assert!(profiling_fixtures::is_dev_mode());
        assert!(!profiling_fixtures::is_large_scale_mode());
        return;
    }
    let run = |key: &str, value: &str| {
        Command::new(current_exe().unwrap())
            .args([
                "--exact",
                "malformed_benchmark_settings_never_select_a_different_workload",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("DELAUNAY_BENCH_SEED", "0XBEEF")
            .env("DELAUNAY_BENCH_RETRY_ATTEMPTS", "0")
            .env("BENCH_SAMPLE_SIZE", "10")
            .env("BENCH_WARMUP_SECS", "1")
            .env("BENCH_MEASUREMENT_TIME", "1")
            .env("PROFILING_DEV_MODE", " YeS ")
            .env("BENCH_LARGE_SCALE", "OFF")
            .env(key, value)
            .output()
            .unwrap()
    };
    for seed in [" 48879 ", "0XBEEF", "0xbeef"] {
        let output = run("DELAUNAY_BENCH_SEED", seed);
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "valid benchmark seed {seed} did not run the child check: {output:?}"
        );
    }
    for (key, value) in [
        ("DELAUNAY_BENCH_SEED", "0x"),
        ("DELAUNAY_BENCH_SEED", "0x+BEEF"),
        ("DELAUNAY_BENCH_SEED", "0X+1"),
        ("DELAUNAY_BENCH_SEED", "18446744073709551616"),
        ("DELAUNAY_BENCH_RETRY_ATTEMPTS", "-1"),
        ("BENCH_SAMPLE_SIZE", "bad"),
        ("BENCH_WARMUP_SECS", "0"),
        ("BENCH_MEASUREMENT_TIME", "three"),
        ("PROFILING_DEV_MODE", "enabled"),
        ("BENCH_LARGE_SCALE", "2"),
    ] {
        let output = run(key, value);
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{key}: {diagnostic}");
        assert!(diagnostic.contains(key), "{diagnostic}");
    }
}

#[cfg(all(feature = "bench-logging", feature = "count-calls"))]
#[test]
fn benchmark_logging_keeps_call_profile_seed_silent() {
    const CHILD: &str = "DELAUNAY_TEST_CALL_PROFILE_CHILD";
    if var_os(CHILD).is_some() {
        with_setup_logging(setup_filter(), || {
            // The call profiler computes this seed before writing its CSV header.
            let _ = seed_for_case::<2>(24);
            tracing::debug!(target: "delaunay::bench::seed", "seed subscriber active");
        });
        return;
    }
    let output = Command::new(current_exe().unwrap())
        .args([
            "--exact",
            "benchmark_logging_keeps_call_profile_seed_silent",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .env("RUST_LOG", "delaunay::bench::seed=debug")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout} {stderr}");
    assert!(stdout.contains("1 passed"), "{stdout}");
    assert!(
        stdout.contains("seed subscriber active") || stderr.contains("seed subscriber active"),
        "{stdout} {stderr}"
    );
    assert!(!stdout.contains("benchmark seed"), "{stdout}");
    assert!(!stderr.contains("benchmark seed"), "{stderr}");
}

#[test]
#[cfg(feature = "bench-logging")]
fn benchmark_logging_isolates_rss_sample() {
    #[cfg(feature = "count-calls")]
    let mut baseline = None;
    for filter in ["off", "delaunay::bench::memory=debug", "delaunay=trace"] {
        let mut reads = 0;
        #[cfg(feature = "count-calls")]
        call_counts::reset();
        let sample = measure_construction_with_memory::<2, true>(12, 42, || {
            reads += 1;
            reads * 10
        });
        with_setup_logging(EnvFilter::new(filter), || {
            log_memory_sample(&sample);
        });
        assert_eq!((reads, sample.delta, sample.tds_delta), (3, 20, 10));
        #[cfg(feature = "count-calls")]
        {
            let counts = call_counts::take();
            assert!(counts.iter().any(|(_, _, count)| count > 0));
            assert_eq!(
                baseline.get_or_insert_with(|| counts.clone()),
                &counts,
                "{filter}"
            );
        }
    }
}

#[test]
fn benchmark_logging_stops_before_measured_library_work() {
    let enabled = || {
        tracing::event_enabled!(
            target: "delaunay::locate", Level::TRACE, message, mode
        )
    };
    with_default(NoSubscriber::default(), || {
        assert!(!enabled());
        with_setup_logging(EnvFilter::new("delaunay=trace"), || assert!(enabled()));
        assert!(!enabled());
        let unwind = catch_unwind(|| {
            with_setup_logging(setup_filter(), || panic!("setup failed"));
        });
        assert!(unwind.is_err());
        assert!(!enabled());
    });
}

#[test]
fn duplicate_metrics_survive_thread_local_teardown() {
    const CHILD: &str = "DELAUNAY_TEST_METRICS_TEARDOWN_CHILD";
    struct BuildOnExit(OnceCell<mpsc::Sender<bool>>);
    thread_local! {
        static CLEANUP: BuildOnExit = const { BuildOnExit(OnceCell::new()) };
    }

    fn build() {
        let vertices = [
            vertex![0.0, 0.0].unwrap(),
            vertex![4.0, 0.0].unwrap(),
            vertex![0.0, 4.0].unwrap(),
            vertex![0.25, 0.5].unwrap(),
            vertex![1.0, 0.5].unwrap(),
            vertex![0.5, 2.5].unwrap(),
        ];
        let dt = DelaunayTriangulationBuilder::new(&vertices)
            .build()
            .unwrap();
        assert_eq!(dt.number_of_vertices(), 6);
        assert_eq!(dt.number_of_simplices(), 7);
    }

    impl Drop for BuildOnExit {
        fn drop(&mut self) {
            // Never unwind out of a thread-local destructor.
            let completed = catch_unwind(|| {
                build();
                assert!(
                    Triangulation::<FastKernel<f64>, (), (), 2>::duplicate_detection_metrics()
                        .is_none()
                );
                DuplicateDetectionCollector::default().scope(build);
            });
            if let Some(sender) = self.0.take() {
                let _ = sender.send(completed.is_ok());
            }
        }
    }

    if var_os(CHILD).is_none() {
        let child = Command::new(current_exe().unwrap())
            .args([
                "--exact",
                "duplicate_metrics_survive_thread_local_teardown",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert!(
            child.status.success() && stdout.contains("both teardown orders completed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&child.stderr)
        );
        return;
    }
    for cleanup_first in [false, true] {
        let (sender, receiver) = mpsc::channel();
        spawn(move || {
            // Initialize the UUID generator before either destructor is registered.
            assert!(!vertex![0.0, 0.0].unwrap().uuid().is_nil());
            if !cleanup_first {
                build();
            }
            CLEANUP.with(|cleanup| cleanup.0.set(sender).unwrap());
            if cleanup_first {
                build();
            }
        })
        .join()
        .unwrap();
        // join() may return before thread-local destructors finish.
        assert!(
            receiver.recv_timeout(Duration::from_secs(10)).unwrap(),
            "cleanup_first={cleanup_first}"
        );
    }
    println!("both teardown orders completed");
}

#[test]
fn determinant_comparison_distinguishes_agreement_from_unavailable_distance() {
    let simplex =
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(|coords| Point::try_new(coords).unwrap());
    let query = Point::try_new([0.25, 0.25]).unwrap();
    let sign = insphere_lifted(&simplex, query).unwrap();
    assert_eq!(sign, InSphere::INSIDE);
    assert_eq!(
        verify_insphere_consistency(&simplex, &query, sign),
        ConsistencyResult::Consistent
    );
    assert_eq!(
        verify_insphere_consistency(&simplex[..2], &query, sign),
        ConsistencyResult::Unverifiable
    );
}

#[test]
fn only_direct_insphere_disagreements_are_contradictions() {
    assert!(!ConsistencyResult::Consistent.has_contradiction());
    assert!(!ConsistencyResult::Unverifiable.has_contradiction());
    for (determinant_result, distance_result) in [
        (InSphere::INSIDE, InSphere::OUTSIDE),
        (InSphere::OUTSIDE, InSphere::INSIDE),
    ] {
        let error = InsphereConsistencyError::DirectContradiction {
            determinant_result,
            distance_result,
        };
        assert!(ConsistencyResult::Inconsistent(error).has_contradiction());
    }
}

#[test]
fn checked_insphere_reports_contradiction_with_both_witnesses() {
    // For this right triangle the exact squared margin at (1/2, y) is
    // 1/4 + y * (h - y) > 0 (about 1.75e-14). The approximate center
    // solve loses precision when it subtracts 1 from the rounded 1 + h².
    let simplex =
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.001]].map(|coords| Point::try_new(coords).unwrap());
    let query = Point::try_new([0.5, 0.500_500_249_999_92]).unwrap();
    let sign = robust_insphere(&simplex, &query).unwrap();
    assert_eq!(sign, InSphere::INSIDE);
    assert_eq!(
        verify_insphere_consistency(&simplex, &query, sign),
        ConsistencyResult::Inconsistent(InsphereConsistencyError::DirectContradiction {
            determinant_result: InSphere::INSIDE,
            distance_result: InSphere::OUTSIDE,
        })
    );
    assert_eq!(
        insphere_distance(&simplex, query).unwrap(),
        InSphere::OUTSIDE
    );
    let CoordinateConversionError::InsphereInconsistency {
        source,
        simplex_points,
        test_point,
    } = robust_insphere_checked(&simplex, &query).unwrap_err()
    else {
        panic!("expected a typed in-sphere contradiction");
    };
    assert_eq!(
        source,
        InsphereConsistencyError::DirectContradiction {
            determinant_result: InSphere::INSIDE,
            distance_result: InSphere::OUTSIDE,
        }
    );
    assert_eq!(simplex_points, format!("{simplex:?}"));
    assert_eq!(test_point, format!("{query:?}"));
}

// Deliberately lacks Copy, Hash, Ord, PartialEq, and Debug.
#[derive(Clone, Deserialize, Serialize)]
struct PersistencePayload {
    label: String,
}

// Legacy records can borrow their labels directly from the input buffer.
#[derive(Deserialize, Serialize)]
struct BorrowedPayload<'a> {
    label: &'a str,
}

/// One destructor unwinds; the remaining batch values can be dropped safely.
struct PanicOncePayload(Rc<Cell<bool>>);

impl Drop for PanicOncePayload {
    fn drop(&mut self) {
        assert!(!self.0.replace(false), "injected payload destructor panic");
    }
}

#[test]
fn simplex_removal_publishes_coherent_state_before_payload_drop() {
    let vertices = [
        vertex![0.0, 0.0].unwrap(),
        vertex![1.0, 0.0].unwrap(),
        vertex![0.0, 1.0].unwrap(),
        vertex![1.0, 1.0].unwrap(),
        vertex![2.0, 0.0].unwrap(),
    ];
    let specs = [vec![0, 1, 2], vec![1, 3, 2], vec![1, 4, 3]];
    let mut tds = TdsBuilder::new(&vertices, &specs)
        .simplex_data_type::<PanicOncePayload>()
        .build()
        .unwrap();
    let keys: Vec<_> = tds.simplex_keys().collect();
    let removed_uuids: Vec<_> = keys[..2]
        .iter()
        .map(|&key| tds.simplex(key).unwrap().uuid())
        .collect();
    let armed = Rc::new(Cell::new(true));
    for &key in &keys[..2] {
        tds.set_simplex_data(key, Some(PanicOncePayload(Rc::clone(&armed))))
            .unwrap();
    }
    let generation = tds.generation();
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            tds.remove_simplices_by_keys(&keys[..2]).unwrap();
        }))
        .is_err()
    );

    assert_eq!(tds.simplex_keys().collect::<Vec<_>>(), vec![keys[2]]);
    for uuid in removed_uuids {
        assert_eq!(tds.simplex_key_from_uuid(&uuid), None);
    }
    assert_eq!(tds.generation(), generation + 1);
    // Includes canonical incidence, vertex hints, and reciprocal neighbors.
    tds.validate().unwrap();
    assert_eq!(tds.remove_simplices_by_keys(&[keys[2]]).unwrap(), 1);
    tds.validate().unwrap();
}

#[derive(Debug, thiserror::Error)]
enum PersistencePayloadRegressionError {
    #[error(transparent)]
    Coordinate {
        #[from]
        source: CoordinateConversionError,
    },
    #[error(transparent)]
    Tds {
        #[from]
        source: TdsBuilderError,
    },
    #[error(transparent)]
    Mutation {
        #[from]
        source: TdsMutationError,
    },
    #[error(transparent)]
    Triangulation {
        #[from]
        source: TriangulationBuilderError,
    },
    #[error(transparent)]
    Realization {
        #[from]
        source: TriangulationRealizationValidationError,
    },
    #[error(transparent)]
    Delaunay {
        #[from]
        source: DelaunayTriangulationValidationError,
    },
    #[error(transparent)]
    Codec {
        #[from]
        source: JsonError,
    },
    #[error(transparent)]
    Checkpoint {
        #[from]
        source: DelaunayCheckpointLoadError,
    },
    #[error("the persistence fixture unexpectedly contains no simplex")]
    MissingSimplex,
}

#[derive(Debug, thiserror::Error)]
enum VertexOnlyTdsRegressionError {
    #[error(transparent)]
    Coordinate(#[from] CoordinateConversionError),
    #[error(transparent)]
    Build(#[from] TdsBuilderError),
    #[error(transparent)]
    Mutation(#[from] TdsMutationError),
    #[error(transparent)]
    Json(#[from] JsonError),
    #[error(transparent)]
    CborEncode(#[from] ciborium::ser::Error<io::Error>),
    #[error(transparent)]
    CborDecode(#[from] ciborium::de::Error<io::Error>),
    #[error("vertex-only TDS unexpectedly promoted to a triangulation")]
    UnexpectedPromotion,
}

#[derive(Debug, thiserror::Error)]
enum IncrementalFinishRegressionError {
    #[error(transparent)]
    Coordinate(#[from] CoordinateConversionError),
    #[error(transparent)]
    Incremental(#[from] DelaunayIncrementalBuilderError),
    #[error(transparent)]
    Validation(#[from] DelaunayTriangulationValidationError),
    #[error("an incomplete builder unexpectedly published a triangulation")]
    UnexpectedPublication,
    #[error("recovered builder lost vertex at input index {index}")]
    MissingVertex { index: usize },
}

fn assert_vertex_only_tds_round_trip<const D: usize>() -> Result<(), VertexOnlyTdsRegressionError> {
    let mut vertices = vec![vertex!([0.25; D]; data = 0_usize)?];
    for axis in 0..D {
        let mut coords = [0.25; D];
        coords[axis] = 1.25;
        vertices.push(vertex!(coords; data = axis + 1)?);
    }
    // Completed construction still requires a simplex for a nonempty input.
    assert!(matches!(
        TdsBuilder::<_, D>::new(&vertices, &[]).build(),
        Err(TdsBuilderError::EmptySimplices)
    ));
    let mut original: Tds<usize, (), D> =
        TdsBuilder::new(&vertices, &[(0..=D).collect()]).build()?;
    let simplex_keys: Vec<_> = original.simplices().map(|(key, _)| key).collect();
    assert_eq!(original.remove_simplices_by_keys(&simplex_keys)?, 1);
    assert!(original.validate().is_ok());

    let json = serde_json::to_vec(&original)?;
    let from_json: Tds<usize, (), D> = serde_json::from_slice(&json)?;
    let mut cbor = Vec::new();
    ciborium::into_writer(&original, &mut cbor)?;
    let from_cbor: Tds<usize, (), D> = ciborium::from_reader(cbor.as_slice())?;
    let mut expected: Vec<_> = vertices
        .iter()
        .map(|vertex| {
            (
                vertex.uuid(),
                vertex.point().coords().map(f64::to_bits),
                vertex.data().copied(),
            )
        })
        .collect();
    expected.sort_unstable();

    for mut restored in [from_json, from_cbor] {
        assert_eq!(restored.number_of_vertices(), D + 1);
        assert_eq!(restored.number_of_simplices(), 0);
        assert!(restored.validate().is_ok());
        assert!(
            restored
                .vertices()
                .all(|(_, vertex)| vertex.incident_simplex().is_none())
        );
        let mut actual: Vec<_> = restored
            .vertices()
            .map(|(_, vertex)| {
                (
                    vertex.uuid(),
                    vertex.point().coords().map(f64::to_bits),
                    vertex.data().copied(),
                )
            })
            .collect();
        actual.sort_unstable();
        assert_eq!(actual, expected);

        // Restoring Levels 1–2 must not confer construction or higher-layer proof.
        for canonicalizing in [false, true] {
            let builder = TriangulationBuilder::new(restored, RobustKernel::new());
            let builder = if canonicalizing {
                builder.canonicalizing()
            } else {
                builder
            };
            let Err(failure) = builder.build() else {
                return Err(VertexOnlyTdsRegressionError::UnexpectedPromotion);
            };
            assert!(matches!(
                failure.reason(),
                TriangulationBuilderError::RealizationValidation { source }
                    if matches!(source.as_ref(),
                        TriangulationRealizationValidationError::IncompleteConstruction { vertex_count }
                            if *vertex_count == D + 1)
            ));
            restored = failure.into_owner();
            assert!(restored.validate().is_ok());
            assert_eq!(serde_json::to_vec(&restored)?, json);
        }
    }
    Ok(())
}

fn assert_incremental_finish_recovery<const D: usize>()
-> Result<(), IncrementalFinishRegressionError>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let mut vertices = vec![vertex!([0.0; D]; data = 0_usize)?];
    for axis in 0..D {
        let mut coords = [0.0; D];
        coords[axis] = 1.0;
        vertices.push(vertex!(coords; data = axis + 1)?);
    }
    let mut builder: DelaunayIncrementalBuilder<_, usize, (), D> =
        DelaunayIncrementalBuilder::with_kernel(AdaptiveKernel::new());
    let mut keys = Vec::new();
    for (index, vertex) in vertices[..D].iter().enumerate() {
        keys.push(builder.insert_vertex(*vertex)?);
        let Err(failure) = builder.finish() else {
            return Err(IncrementalFinishRegressionError::UnexpectedPublication);
        };
        assert!(matches!(failure.reason(),
            DelaunayIncrementalBuilderError::IncompleteBootstrap { dimension, vertex_count }
                if *dimension == D && *vertex_count == index + 1
        ));
        assert_eq!(failure.owner().number_of_vertices(), index + 1);
        builder = failure.into_owner();
        for (index, (key, expected)) in keys.iter().zip(&vertices).enumerate() {
            let Some(actual) = builder.vertex(*key) else {
                return Err(IncrementalFinishRegressionError::MissingVertex { index });
            };
            assert_eq!(actual.uuid(), expected.uuid());
            assert_eq!(
                actual.point().coords().map(f64::to_bits),
                expected.point().coords().map(f64::to_bits)
            );
            assert_eq!(actual.data(), expected.data());
        }
    }
    keys.push(builder.insert_vertex(vertices[D])?);
    let finished = builder.finish().map_err(RefinementError::into_reason)?;
    finished.validate()?;
    assert_eq!(finished.number_of_vertices(), D + 1);
    assert_eq!(finished.number_of_simplices(), 1);
    for (index, (key, expected)) in keys.iter().zip(&vertices).enumerate() {
        let Some(actual) = finished.vertex(*key) else {
            return Err(IncrementalFinishRegressionError::MissingVertex { index });
        };
        assert_eq!(actual.uuid(), expected.uuid());
        assert_eq!(
            actual.point().coords().map(f64::to_bits),
            expected.point().coords().map(f64::to_bits)
        );
        assert_eq!(actual.data(), expected.data());
    }
    Ok(())
}

// Once decoded, promotion can move both payloads without cloning or decoding again.
fn promote_snapshot<U, V, const D: usize>(
    snapshot: TriangulationSnapshot<U, V, D>,
) -> Result<Triangulation<RobustKernel<f64>, U, V, D>, TriangulationBuilderError> {
    snapshot
        .try_into_triangulation(RobustKernel::new())
        .map_err(RefinementError::into_reason)
}

fn restore_legacy_checkpoint<U, V, const D: usize>(
    checkpoint: DelaunayCheckpointV1<U, V, D>,
) -> Result<DelaunayTriangulation<RobustKernel<f64>, U, V, D>, DelaunayCheckpointLoadError>
where
    RobustKernel<f64>: ExactPredicates<D>,
{
    checkpoint.try_into_delaunay()
}

fn assert_minimal_payload_persistence<const D: usize>()
-> Result<(), PersistencePayloadRegressionError>
where
    RobustKernel<f64>: ExactPredicates<D>,
{
    let mut vertices = vec![vertex!([0.0; D]; data = PersistencePayload {
        label: "origin".to_owned(),
    })?];
    for axis in 0..D {
        let mut coords = [0.0; D];
        coords[axis] = 1.0;
        vertices.push(vertex!(coords; data = PersistencePayload {
            label: format!("axis-{axis}"),
        })?);
    }
    let tds = TdsBuilder::new(&vertices, &[(0..=D).collect()])
        .simplex_data_type::<PersistencePayload>()
        .build()?;
    let mut original = TriangulationBuilder::new(tds, RobustKernel::new())
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .validation_policy(ValidationPolicy::Always)
        .canonicalizing()
        .build()
        .map_err(RefinementError::into_reason)?;
    let simplex_key = original
        .simplices()
        .next()
        .map(|(key, _)| key)
        .ok_or(PersistencePayloadRegressionError::MissingSimplex)?;
    original.set_simplex_data(
        simplex_key,
        Some(PersistencePayload {
            label: "simplex".to_owned(),
        }),
    )?;

    let json = serde_json::to_vec(&original)?;
    let expected: Value = serde_json::from_slice(&json)?;
    let snapshot: TriangulationSnapshot<PersistencePayload, PersistencePayload, D> =
        serde_json::from_slice(&json)?;
    let promoted = promote_snapshot(snapshot)?;
    let deserialized: Triangulation<RobustKernel<f64>, PersistencePayload, PersistencePayload, D> =
        serde_json::from_slice(&json)?;
    for restored in [promoted, deserialized] {
        restored.validate_realization()?;
        assert_eq!(serde_json::to_value(&restored)?, expected);
    }

    let original = DelaunayRefinementBuilder::new(original)
        .build()
        .map_err(RefinementError::into_reason)?;
    let json = serde_json::to_vec(&original)?;
    let expected: Value = serde_json::from_slice(&json)?;
    let checkpoint: DelaunayCheckpoint<PersistencePayload, PersistencePayload, D> =
        serde_json::from_slice(&json)?;
    let restored = checkpoint.try_into_delaunay_with_kernel(RobustKernel::new())?;
    let deserialized: DelaunayTriangulation<
        RobustKernel<f64>,
        PersistencePayload,
        PersistencePayload,
        D,
    > = serde_json::from_slice(&json)?;
    for restored in [restored, deserialized] {
        restored.validate()?;
        assert_eq!(serde_json::to_value(&restored)?, expected);
    }

    let legacy_wire = serde_json::json!({
        "schema_version": 1,
        "tds": original.into_triangulation().into_tds(),
        "topology_guarantee": "pl_manifold",
        "global_topology": {"kind": "euclidean"},
        "validation_policy": "always",
    });
    let bytes = serde_json::to_vec(&legacy_wire)?;
    let borrowed: DelaunayCheckpointV1<BorrowedPayload<'_>, BorrowedPayload<'_>, D> =
        serde_json::from_slice(&bytes)?;
    let restored = restore_legacy_checkpoint(borrowed)?;
    restored.validate()?;
    assert_eq!(serde_json::to_value(&restored)?, expected);

    let legacy: DelaunayCheckpointV1<PersistencePayload, PersistencePayload, D> =
        serde_json::from_value(legacy_wire)?;
    let restored = restore_legacy_checkpoint(legacy)?;
    restored.validate()?;
    assert_eq!(serde_json::to_value(&restored)?, expected);
    Ok(())
}

macro_rules! minimal_payload_persistence_regression_tests {
    ($dim:literal) => {
        pastey::paste! {
            #[test]
            fn [<regression_minimal_payload_persistence_ $dim d>]() -> Result<(), PersistencePayloadRegressionError> {
                assert_minimal_payload_persistence::<$dim>()
            }
        }
    };
}

minimal_payload_persistence_regression_tests!(2);
minimal_payload_persistence_regression_tests!(3);
minimal_payload_persistence_regression_tests!(4);
minimal_payload_persistence_regression_tests!(5);

macro_rules! vertex_only_tds_regression_tests {
    ($dim:literal) => {
        pastey::paste! {
            #[test]
            fn [<regression_vertex_only_tds_round_trip_ $dim d>]() -> Result<(), VertexOnlyTdsRegressionError> {
                assert_vertex_only_tds_round_trip::<$dim>()
            }
        }
    };
}

vertex_only_tds_regression_tests!(2);
vertex_only_tds_regression_tests!(3);
vertex_only_tds_regression_tests!(4);
vertex_only_tds_regression_tests!(5);

macro_rules! incremental_finish_regression_tests {
    ($dim:literal) => {
        pastey::paste! {
            #[test]
            fn [<regression_incremental_finish_recovery_ $dim d>]() -> Result<(), IncrementalFinishRegressionError> {
                assert_incremental_finish_recovery::<$dim>()
            }
        }
    };
}

incremental_finish_regression_tests!(2);
incremental_finish_regression_tests!(3);
incremental_finish_regression_tests!(4);
incremental_finish_regression_tests!(5);

fn assert_coplanar_hull_extension_and_snapshot_independence<const D: usize>()
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let mut vertices = vec![vertex!([0.0; D]).unwrap()];
    for axis in 0..D {
        let mut coords = [0.0; D];
        coords[axis] = 100.0;
        vertices.push(vertex!(coords).unwrap());
    }
    // Exact coordinates from the minimized Ubuntu PR #611 failure.
    let mut exterior = [0.0; D];
    exterior[D - 1] = -20.016_852_110_193_707;
    vertices.push(vertex!(exterior).unwrap());
    let mut on_edge = [0.0; D];
    on_edge[D - 1] = 42.623_854_432_556_19;
    let inserted_vertex = vertex!(on_edge).unwrap();

    // The default bulk path must retain the CI vertex identities. Its documented
    // perturbation retries may change coordinates and the exact simplex count.
    let bulk = DelaunayTriangulationBuilder::new(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .build()
        .expect("the minimized CI input must construct through the default bulk path");
    bulk.validate()
        .expect("bulk construction must preserve Levels 1-5");
    assert_eq!(bulk.number_of_vertices(), D + 2);
    for input in &vertices {
        assert!(
            bulk.vertices()
                .any(|(_, vertex)| vertex.uuid() == input.uuid()),
            "bulk construction must retain vertex {}",
            input.uuid()
        );
    }

    for negative_axis_first in [false, true] {
        // Publish an explicit basis simplex so bulk seed selection and its
        // perturbation retries cannot change the geometric insertion oracle.
        let mut ordered_vertices = vertices.clone();
        if negative_axis_first {
            ordered_vertices.swap(D, D + 1);
        }
        let simplices = [(0..=D).collect::<Vec<_>>()];
        let tds = TdsBuilder::new(&ordered_vertices[..=D], &simplices)
            .build()
            .unwrap();
        let tri = TriangulationBuilder::new(tds, AdaptiveKernel::<f64>::new())
            .canonicalizing()
            .build()
            .unwrap();
        let mut dt = DelaunayRefinementBuilder::new(tri).build().unwrap();
        dt.insert_vertex(ordered_vertices[D + 1])
            .expect("coplanar horizon facets must not create flat simplices");
        dt.validate()
            .expect("construction must preserve Levels 1-5");
        assert_eq!(dt.number_of_vertices(), D + 2);
        for input in &vertices {
            let (_, actual) = dt
                .vertices()
                .find(|(_, vertex)| vertex.uuid() == input.uuid())
                .expect("construction must retain every vertex identity");
            assert_eq!(
                actual.point().coords().map(f64::to_bits),
                input.point().coords().map(f64::to_bits),
                "construction changed coordinates from {:?} to {:?}",
                input.point().coords(),
                actual.point().coords()
            );
        }
        // Joining the off-axis basis to the two consecutive axis segments
        // gives exactly two full-dimensional simplices, independently of SoS.
        assert_eq!(dt.number_of_simplices(), 2);

        let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        let original_facets = extract_hull_facet_set(&hull);
        assert_eq!(hull.number_of_facets(), 2 * D);

        // Boundary-edge insertion may use the documented perturbation retries.
        // Its contract here is valid publication and independence of the old hull.
        let inserted_key = dt
            .insert_vertex(inserted_vertex)
            .expect("boundary-edge insertion must preserve the published owner");
        dt.validate()
            .expect("edge insertion must preserve Levels 1-5");
        assert_eq!(dt.number_of_vertices(), D + 3);
        assert_eq!(extract_hull_facet_set(&hull), original_facets);
        let updated_hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
        assert!(updated_hull.number_of_facets() > D);
        let (_, inserted) = dt
            .vertices()
            .find(|(key, _)| *key == inserted_key)
            .expect("successful insertion must return a live vertex key");
        assert_eq!(inserted.uuid(), inserted_vertex.uuid());

        // Retrying the new point must not perturb or drop any existing vertex.
        let mut expected: Vec<_> = vertices
            .iter()
            .map(|vertex| (vertex.uuid(), vertex.point().coords().map(f64::to_bits)))
            .collect();
        let mut actual: Vec<_> = dt
            .vertices()
            .filter(|(key, _)| *key != inserted_key)
            .map(|(_, vertex)| (vertex.uuid(), vertex.point().coords().map(f64::to_bits)))
            .collect();
        expected.sort_unstable();
        actual.sort_unstable();
        assert_eq!(actual, expected);
    }
}

macro_rules! coplanar_hull_regression_tests {
    ($dim:literal) => {
        pastey::paste! {
            #[test]
            fn [<regression_coplanar_hull_extension_and_snapshot_independence_ $dim d>]() {
                assert_coplanar_hull_extension_and_snapshot_independence::<$dim>();
            }
        }
    };
}

coplanar_hull_regression_tests!(2);
coplanar_hull_regression_tests!(3);
coplanar_hull_regression_tests!(4);
coplanar_hull_regression_tests!(5);

/// Moving one coordinate of an interior facet point by one representable step
/// changes the exact sign even when summing the coordinates rounds back to scale.
fn assert_exact_hull_visibility<K: Kernel<D, Scalar = f64>, const D: usize>(kernel: &K) {
    for scale in [2.0_f64.powi(-20), 1.0, 2.0_f64.powi(20)] {
        let mut vertices = vec![vertex!([0.0; D]).unwrap()];
        for axis in 0..D {
            let mut coords = [0.0; D];
            coords[axis] = scale;
            vertices.push(vertex!(coords).unwrap());
        }
        let simplices = [(0..=D).collect::<Vec<_>>()];
        let tds = TdsBuilder::new(&vertices, &simplices).build().unwrap();
        let tri = TriangulationBuilder::new(tds, kernel.clone())
            .canonicalizing()
            .build()
            .unwrap();
        tri.validate_realization().unwrap();
        let hull = ConvexHull::try_from_triangulation(&tri).unwrap();

        // The sloping facet has equation sum(x_i) = scale. All terms are
        // dyadic and positive, so none of the coordinate planes is visible.
        let mut on = [scale / 8.0; D];
        on[D - 1] = scale;
        for _ in 1..D {
            on[D - 1] -= scale / 8.0;
        }
        let mut inside = on;
        inside[0] = on[0].next_down();
        let mut outside = on;
        outside[0] = on[0].next_up();
        for coords in [inside, on] {
            let point = Point::try_new(coords).unwrap();
            assert!(hull.find_visible_facets(&point).unwrap().is_empty());
            assert!(!hull.is_point_outside(&point).unwrap());
        }

        // Also exercise a coplanar horizon. Only the facet opposite the
        // last basis vertex may be coned to this second exterior point.
        let mut horizon = [0.0; D];
        horizon[D - 1] = -scale;
        for (coords, opposite) in [(outside, 0), (horizon, D)] {
            let apex = vertex!(coords).unwrap();
            let visible = hull.find_visible_facets(apex.point()).unwrap();
            assert_eq!(visible.len(), 1);
            assert_eq!(visible[0].vertices().len(), D);
            let hidden = vertices[opposite].uuid();
            assert!(visible[0].vertices().all(|v| v.uuid() != hidden));
            let mut extended = tri.clone();
            let key = extended.insert_vertex(apex).unwrap();
            extended.validate_realization().unwrap();
            assert_eq!(extended.number_of_simplices(), 2);
            let inserted = extended.vertex(key).unwrap().point();
            assert_eq!(
                inserted.coords().map(f64::to_bits),
                coords.map(f64::to_bits)
            );
        }
    }
}

macro_rules! exact_hull_tests {
    ($dim:literal) => {
        pastey::paste! {
            #[test]
            fn [<regression_exact_hull_visibility_ $dim d>]() {
                assert_exact_hull_visibility::<_, $dim>(&FastKernel::<f64>::new());
                assert_exact_hull_visibility::<_, $dim>(&RobustKernel::<f64>::new());
                assert_exact_hull_visibility::<_, $dim>(&AdaptiveKernel::<f64>::new());
            }
        }
    };
}

exact_hull_tests!(2);
exact_hull_tests!(3);
exact_hull_tests!(4);
exact_hull_tests!(5);
exact_hull_tests!(6);

/// Compares geometric connectivity to fixture indices without relying on UUID ordering.
fn simplex_indices_4d(
    dt: &DelaunayTriangulation<AdaptiveKernel<f64>, (), (), 4>,
    inputs: &[Vertex<(), 4>],
) -> Vec<Vec<usize>> {
    let mut simplices: Vec<Vec<_>> = dt
        .simplices()
        .map(|(_, simplex)| {
            let mut indices: Vec<_> = simplex
                .vertices()
                .iter()
                .map(|&key| {
                    let uuid = dt.vertex(key).unwrap().uuid();
                    inputs
                        .iter()
                        .position(|vertex| vertex.uuid() == uuid)
                        .unwrap()
                })
                .collect();
            indices.sort_unstable();
            indices
        })
        .collect();
    simplices.sort_unstable();
    simplices
}

/// Replays the two minimized snapshot-property failures from PR #612 CI.
fn assert_ci_hull_snapshot_insertion_4d(
    exterior: [f64; 4],
    inserted: [f64; 4],
    expected_simplices: &[[usize; 5]],
) {
    let vertices = [
        vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([100.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 100.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 100.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 0.0, 100.0]).unwrap(),
        vertex!(exterior).unwrap(),
    ];
    let mut dt = DelaunayTriangulationBuilder::new(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .build()
        .expect("the minimized CI cloud must construct");
    dt.validate()
        .expect("the initial owner must satisfy Levels 1-5");
    let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
    let original_facets = extract_hull_facet_set(&hull);
    let inserted_vertex = vertex!(inserted).unwrap();

    let key = dt
        .insert_vertex(inserted_vertex)
        .expect("the CI follow-on insertion must succeed");
    assert_eq!(dt.number_of_vertices(), vertices.len() + 1);
    assert_eq!(dt.vertex(key).unwrap().uuid(), inserted_vertex.uuid());
    dt.validate().expect("insertion must preserve Levels 1-5");
    assert_eq!(extract_hull_facet_set(&hull), original_facets);
    let updated_hull = ConvexHull::try_from_triangulation(dt.as_triangulation())
        .expect("the new boundary must support all source vertices");
    assert!(updated_hull.number_of_facets() > 4);

    let inputs: Vec<_> = vertices.into_iter().chain([inserted_vertex]).collect();
    for input in &inputs {
        let (_, actual) = dt
            .vertices()
            .find(|(_, v)| v.uuid() == input.uuid())
            .unwrap();
        assert_eq!(
            actual.point().coords().map(f64::to_bits),
            input.point().coords().map(f64::to_bits)
        );
    }
    // Independent oracle: enumerate all 21 five-vertex subsets, solve their
    // circumcenters with exact rational Gaussian elimination on the f64 inputs,
    // and retain only empty circumspheres. Neither fixture has cospherical ties.
    assert_eq!(simplex_indices_4d(&dt, &inputs), expected_simplices);
}

#[test]
fn regression_ci_windows_hull_snapshot_insertion_4d() {
    assert_ci_hull_snapshot_insertion_4d(
        [0.0, 0.0, 89.719_977_093_193_66, -35.739_945_416_741_314],
        [
            -66.201_838_062_987_39,
            -82.126_973_661_486_08,
            -43.503_631_922_452_826,
            -8.968_496_463_483_41,
        ],
        &[
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 5],
            [0, 1, 2, 4, 6],
            [0, 1, 2, 5, 6],
            [0, 1, 3, 4, 6],
            [0, 1, 3, 5, 6],
            [0, 2, 3, 4, 6],
            [0, 2, 3, 5, 6],
        ],
    );
}

#[test]
fn regression_ci_coverage_hull_snapshot_insertion_4d() {
    assert_ci_hull_snapshot_insertion_4d(
        [
            -75.903_350_682_511_5,
            -45.548_262_948_664_21,
            32.265_115_382_542_43,
            -40.680_982_453_675_39,
        ],
        [0.0, 0.0, -78.835_778_602_878_85, 0.0],
        &[
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 5],
            [0, 1, 2, 4, 6],
            [0, 1, 2, 5, 6],
            [0, 1, 3, 4, 5],
            [0, 1, 4, 5, 6],
            [0, 2, 3, 4, 5],
            [0, 2, 4, 5, 6],
        ],
    );
}

#[test]
fn regression_max_volume_seed_fallback_preserves_hull_snapshot_4d() {
    // Minimized Codecov input: the cloud spans 4D, but its spatially sorted
    // prefix need not. A failed max-volume insertion order needs another seed.
    let vertices = vec![
        vertex!([0.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([100.0, 0.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 100.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 100.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 0.0, 100.0]).unwrap(),
        vertex!([0.0, 31.016_630_588_498_18, 0.0, -61.231_812_741_336_89]).unwrap(),
        vertex!([
            19.063_652_850_997_748,
            23.974_022_946_552_093,
            0.0,
            -30.579_128_251_134_133
        ])
        .unwrap(),
    ];
    let mut dt = DelaunayTriangulationBuilder::new(&vertices)
        .build()
        .expect("the full-dimensional CI input must construct");
    dt.validate()
        .expect("construction must preserve Levels 1-5");
    assert_eq!(dt.number_of_vertices(), vertices.len());
    for input in &vertices {
        assert!(
            dt.vertices()
                .any(|(_, vertex)| vertex.uuid() == input.uuid())
        );
    }
    // Construction may use its documented perturbation retries. The follow-on
    // insertion must preserve the actual published vertices and their keys.
    let before_insertion: Vec<_> = dt.vertices().map(|(key, vertex)| (key, *vertex)).collect();

    let hull = ConvexHull::try_from_triangulation(dt.as_triangulation()).unwrap();
    let original_facets = extract_hull_facet_set(&hull);
    let inserted = vertex!([0.0, 0.0, 0.0, -89.499_405_743_184]).unwrap();
    let key = dt
        .insert_vertex(inserted)
        .expect("the CI follow-on insertion must succeed");
    assert_eq!(dt.vertex(key).unwrap().uuid(), inserted.uuid());
    dt.validate().expect("insertion must preserve Levels 1-5");
    assert!(
        dt.as_triangulation()
            .delaunay_violation_report(None)
            .unwrap()
            .is_valid()
    );
    assert_eq!(dt.number_of_vertices(), vertices.len() + 1);
    assert_eq!(extract_hull_facet_set(&hull), original_facets);
    let updated_hull = ConvexHull::try_from_triangulation(dt.as_triangulation())
        .expect("the updated triangulation must also have a valid hull");
    assert!(updated_hull.number_of_facets() >= 5);

    for (key, before) in before_insertion {
        let actual = dt
            .vertex(key)
            .expect("insertion must preserve existing keys");
        assert_eq!(actual.uuid(), before.uuid());
        assert_eq!(
            actual.point().coords().map(f64::to_bits),
            before.point().coords().map(f64::to_bits)
        );
    }
    assert_eq!(
        dt.vertex(key).unwrap().point().coords().map(f64::to_bits),
        inserted.point().coords().map(f64::to_bits)
    );
    let inputs: Vec<_> = vertices.into_iter().chain([inserted]).collect();
    // Independent oracle: enumerate all 56 five-point subsets and solve their
    // circumcenters over exact rationals representing the constructor's f64
    // output and the new point. Construction perturbs vertex 6 below z = 0;
    // the resulting 10 empty-sphere simplices have no cospherical ties.
    assert_eq!(
        simplex_indices_4d(&dt, &inputs),
        [
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 6],
            [0, 1, 2, 4, 6],
            [0, 1, 3, 6, 7],
            [0, 2, 3, 5, 6],
            [0, 3, 5, 6, 7],
            [1, 2, 3, 5, 6],
            [1, 2, 3, 5, 7],
            [1, 2, 5, 6, 7],
            [1, 3, 5, 6, 7],
        ]
    );
}

/// A supporting hull corner is clipped without replacing surviving simplices.
fn assert_hull_corner_deletion<const D: usize>(
    vertices: &[Vertex<(), D>],
) -> DelaunayTriangulation<AdaptiveKernel<f64>, (), (), D>
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    let mut dt = DelaunayTriangulationBuilder::new(vertices).build().unwrap();
    dt.validate().unwrap();
    assert_eq!(dt.number_of_vertices(), vertices.len());
    let removed = dt.vertex_key_from_uuid(&vertices[0].uuid()).unwrap();
    let survivors: Vec<_> = dt
        .vertices()
        .filter(|(key, _)| *key != removed)
        .map(|(key, vertex)| {
            (
                key,
                vertex.uuid(),
                vertex.point().coords().map(f64::to_bits),
            )
        })
        .collect();
    let retained_simplices: Vec<_> = dt
        .simplices()
        .filter(|(_, simplex)| !simplex.contains_vertex(removed))
        .map(|(key, simplex)| (key, simplex.vertices().to_vec()))
        .collect();
    assert_eq!(dt.number_of_simplices() - retained_simplices.len(), D);

    let mut tri = dt.clone().into_triangulation();
    assert_eq!(tri.delete_vertex(removed).unwrap(), D);
    tri.validate().unwrap();
    tri.validate_realization().unwrap();
    assert_eq!(dt.delete_vertex(removed).unwrap(), D);
    dt.validate().unwrap();
    assert!(
        dt.as_triangulation()
            .delaunay_violation_report(None)
            .unwrap()
            .is_valid()
    );

    for actual in [&tri, dt.as_triangulation()] {
        assert_eq!(actual.number_of_vertices(), survivors.len());
        assert!(actual.vertex(removed).is_none());
        assert_eq!(actual.number_of_simplices(), retained_simplices.len());
        for &(key, uuid, coordinate_bits) in &survivors {
            let vertex = actual
                .vertex(key)
                .expect("surviving vertex keys must remain live");
            assert_eq!(vertex.uuid(), uuid);
            assert_eq!(vertex.point().coords().map(f64::to_bits), coordinate_bits);
        }
        for (key, vertices) in &retained_simplices {
            assert_eq!(actual.simplex(*key).unwrap().vertices(), vertices);
        }
        let hull = ConvexHull::try_from_triangulation(actual)
            .expect("the exposed facets must support every surviving vertex");
        assert!(hull.number_of_facets() > D);
    }
    dt
}

fn assert_simplex_hull_corner_deletion<const D: usize>()
where
    AdaptiveKernel<f64>: ExactPredicates<D>,
{
    // For 2D through 5D, p = [1/8; D] lies strictly inside the standard
    // simplex. Removing the origin exposes its D opposite star facets. The
    // existing simplex [e1,...,eD,p] is exactly the remaining convex hull.
    let mut vertices = vec![vertex!([0.0; D]).unwrap()];
    for axis in 0..D {
        let mut point = [0.0; D];
        point[axis] = 1.0;
        vertices.push(vertex!(point).unwrap());
    }
    vertices.push(vertex!([0.125; D]).unwrap());
    let dt = assert_hull_corner_deletion(&vertices);
    assert_eq!(dt.number_of_simplices(), 1);
    let mut actual_vertices: Vec<_> = dt
        .simplices()
        .next()
        .unwrap()
        .1
        .vertices()
        .iter()
        .map(|&key| dt.vertex(key).unwrap().uuid())
        .collect();
    let mut expected_vertices: Vec<_> = vertices[1..].iter().map(Vertex::uuid).collect();
    actual_vertices.sort_unstable();
    expected_vertices.sort_unstable();
    assert_eq!(actual_vertices, expected_vertices);
}

macro_rules! hull_corner_deletion_regression_tests {
    ($dim:expr) => {
        pastey::paste! {
            #[test]
            fn [<regression_delete_hull_corner_has_no_replacement_cavity_ $dim d>]() {
                assert_simplex_hull_corner_deletion::<$dim>();
            }
        }
    };
}

hull_corner_deletion_regression_tests!(2);
hull_corner_deletion_regression_tests!(3);
hull_corner_deletion_regression_tests!(4);
hull_corner_deletion_regression_tests!(5);

#[test]
fn regression_delete_vertex_near_degenerate_benchmark_3d() {
    // Preserve the exact 50-point benchmark workload and input-index-0 target:
    // seed 0x357f_c639_dc8c_3c18, 46 rounded affine-line points, and the full
    // canonical simplex. All three origin-star facets support the survivors.
    let mut vertices = vec![
        vertex!([0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0]).unwrap(),
    ];
    let seed_offset = f64::from(u32::try_from(0x357F_C639_DC8C_3C18_u64 % 997).unwrap()) * 1.0e-14;
    for index in 0..46_u32 {
        let factor = f64::from(index + 1);
        let diagonal = factor / 47.0;
        let point = from_fn(|axis| {
            (1.0e-10 * f64::from(u32::try_from(axis + 1).unwrap()))
                .mul_add(factor, diagonal + seed_offset)
        });
        vertices.push(vertex!(point).unwrap());
    }
    let _ = assert_hull_corner_deletion(&vertices);
}

#[test]
fn regression_exact_insphere_methods_agree_on_clean_2d_boundary_and_interior() {
    let simplex = [
        Point::try_new([0.0, 0.0]).expect("finite point coordinates"),
        Point::try_new([1.0, 0.0]).expect("finite point coordinates"),
        Point::try_new([0.0, 1.0]).expect("finite point coordinates"),
    ];
    let edge_midpoint = Point::try_new([0.5, 0.0]).expect("finite point coordinates");
    let opposite_boundary = Point::try_new([1.0, 1.0]).expect("finite point coordinates");

    assert_eq!(
        insphere(&simplex, edge_midpoint).expect("absolute predicate should succeed"),
        InSphere::INSIDE
    );
    assert_eq!(
        insphere_lifted(&simplex, edge_midpoint).expect("relative predicate should succeed"),
        InSphere::INSIDE
    );
    assert_eq!(
        insphere(&simplex, opposite_boundary).expect("absolute predicate should succeed"),
        InSphere::BOUNDARY
    );
    assert_eq!(
        insphere_lifted(&simplex, opposite_boundary).expect("relative predicate should succeed"),
        InSphere::BOUNDARY
    );
}

#[test]
fn regression_issue_557_builder_validation_policy_is_order_independent() {
    let vertices = [
        vertex!([0.0_f64, 0.0]).unwrap(),
        vertex!([1.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0]).unwrap(),
    ];
    let options =
        ConstructionOptions::default().with_insertion_order(InsertionOrderStrategy::Input);

    let policy_then_options = DelaunayTriangulationBuilder::new(&vertices)
        .validation_policy(ValidationPolicy::Always)
        .construction_options(options)
        .build()
        .expect("construction options must not overwrite the builder validation policy");
    let options_then_policy = DelaunayTriangulationBuilder::new(&vertices)
        .construction_options(options)
        .validation_policy(ValidationPolicy::Always)
        .build()
        .expect("builder setter order must not change the resulting policy");

    assert_eq!(
        policy_then_options.validation_policy(),
        ValidationPolicy::Always
    );
    assert_eq!(
        options_then_policy.validation_policy(),
        ValidationPolicy::Always
    );
    policy_then_options
        .validate()
        .expect("policy-first construction must preserve the Level 5 proof");
    options_then_policy
        .validate()
        .expect("options-first construction must preserve the Level 5 proof");
}

#[test]
fn regression_issue_557_delaunay_checkpoint_preserves_proof_context() {
    let vertices = [
        vertex!([0.0_f64, 0.0]).unwrap(),
        vertex!([1.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0]).unwrap(),
    ];
    let original: DelaunayTriangulation<RobustKernel<f64>, (), (), 2> =
        DelaunayTriangulationBuilder::new(&vertices)
            .topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .validation_policy(ValidationPolicy::Never)
            .build_with_kernel(&RobustKernel::new())
            .expect("fixture construction should succeed");

    let checkpoint = serde_json::to_string(&original).expect("checkpoint should serialize");
    let restored: DelaunayTriangulation<RobustKernel<f64>, (), (), 2> =
        serde_json::from_str(&checkpoint).expect("checkpoint should re-prove Levels 1-5");

    assert_eq!(
        restored.topology_guarantee(),
        TopologyGuarantee::Pseudomanifold
    );
    assert_eq!(restored.global_topology(), GlobalTopology::Euclidean);
    assert_eq!(restored.validation_policy(), ValidationPolicy::Never);
    restored
        .validate()
        .expect("restored checkpoint must retain the cumulative Level 5 proof");

    let legacy_tds_json = serde_json::to_string(&original.into_triangulation().into_tds())
        .expect("legacy fixture should serialize");
    serde_json::from_str::<DelaunayTriangulation<RobustKernel<f64>, (), (), 2>>(&legacy_tds_json)
        .expect_err("a TDS-only payload must not silently acquire default owner context");
}

#[test]
fn regression_issue_557_delaunay_checkpoint_rejects_incompatible_policy() {
    let vertices = [
        vertex!([0.0_f64, 0.0]).unwrap(),
        vertex!([1.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0]).unwrap(),
    ];
    let original: DelaunayTriangulation<RobustKernel<f64>, (), (), 2> =
        DelaunayTriangulationBuilder::new(&vertices)
            .topology_guarantee(TopologyGuarantee::Pseudomanifold)
            .validation_policy(ValidationPolicy::Never)
            .build_with_kernel(&RobustKernel::new())
            .expect("fixture construction should succeed");

    let mut checkpoint = serde_json::to_value(&original).expect("checkpoint should serialize");
    checkpoint["topology_guarantee"] = serde_json::json!("pl_manifold");

    let error =
        serde_json::from_value::<DelaunayTriangulation<RobustKernel<f64>, (), (), 2>>(checkpoint)
            .expect_err("PL-manifold checkpoints must reject ValidationPolicy::Never");
    let message = error.to_string();
    assert!(message.contains("incompatible"));
    assert!(message.contains("PLManifold"));
    assert!(message.contains("Never"));
}

#[test]
fn regression_issue_557_triangulation_topology_setter_preserves_levels_one_through_four() {
    let mut tri: Triangulation<RobustKernel<f64>, (), (), 2> =
        TriangulationBuilder::new(Tds::empty(), RobustKernel::new())
            .build()
            .unwrap();
    let previous_topology = tri.global_topology();

    let error = tri
        .try_set_global_topology(GlobalTopology::Hyperbolic)
        .expect_err("unsupported Level 4 topology metadata must be rejected");

    assert!(matches!(
        error,
        InvariantError::Realization { source }
            if matches!(
                source,
                TriangulationRealizationValidationError::UnsupportedTopology {
                    topology: TopologyKind::Hyperbolic,
                    dimension: 2,
                }
            )
    ));
    assert_eq!(tri.global_topology(), previous_topology);
    tri.validate_realization()
        .expect("failed topology metadata update must preserve the prior Levels 1-4 value");
}

#[test]
fn regression_issue_557_delaunay_topology_setter_preserves_levels_one_through_five() {
    let mut dt: DelaunayTriangulation<_, (), (), 2> =
        DelaunayIncrementalBuilder::new().finish().unwrap();
    let previous_topology = dt.global_topology();

    let error = dt
        .try_set_global_topology(GlobalTopology::Hyperbolic)
        .expect_err("unsupported Level 4 topology metadata must be rejected");

    match error {
        DelaunayTriangulationValidationError::Realization { source } => {
            assert!(matches!(
                source.as_ref(),
                TriangulationRealizationValidationError::UnsupportedTopology {
                    topology: TopologyKind::Hyperbolic,
                    dimension: 2,
                }
            ));
        }
        other => panic!("expected a Level 4 realization error, got {other:?}"),
    }
    assert_eq!(dt.global_topology(), previous_topology);
    dt.validate()
        .expect("failed topology metadata update must preserve the prior Level 5 value");
}

/// Replays a full Hilbert ordering while keeping only the prefix that first
/// exposed issue #307, so the regression stays fast and deterministic.
fn hilbert_ordered_prefix<const D: usize>(
    points: Vec<Point<D>>,
    prefix_len: usize,
) -> Vec<Vertex<(), D>> {
    let bounds = coordinate_bounds(&points);
    let bits_per_coord = HilbertBitDepth::try_new(31).expect("test bit depth must be valid");
    let quantized: Vec<[u32; D]> = points
        .iter()
        .map(|point| {
            hilbert_quantize_in_range(point.coords(), bounds, bits_per_coord)
                .expect("finite generated points should quantize")
        })
        .collect();
    let indices = hilbert_indices_prequantized(&quantized, bits_per_coord)
        .expect("4D Hilbert indices should fit in u128");

    let mut keyed: Vec<(u128, [u32; D], Point<D>, usize)> = points
        .into_iter()
        .enumerate()
        .map(|(input_index, point)| {
            (
                indices[input_index],
                quantized[input_index],
                point,
                input_index,
            )
        })
        .collect();

    keyed.sort_by(|(a_idx, a_q, a_point, a_in), (b_idx, b_q, b_point, b_in)| {
        a_idx
            .cmp(b_idx)
            .then_with(|| a_q.cmp(b_q))
            .then_with(|| {
                a_point.partial_cmp(b_point).unwrap_or_else(|| {
                    panic!(
                        "non-finite point in regression Hilbert sort: left={a_point:?}, right={b_point:?}"
                    )
                })
            })
            .then_with(|| a_in.cmp(b_in))
    });

    keyed
        .into_iter()
        .take(prefix_len)
        .map(|(_, _, point, _)| vertex!(point.into()).unwrap())
        .collect()
}

/// Computes the scalar range used by batch Hilbert ordering so regression
/// prefixes match the original full construction order.
fn coordinate_bounds<const D: usize>(points: &[Point<D>]) -> CoordinateRange<f64> {
    let (min, max) = points
        .iter()
        .flat_map(Point::coords)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &coord| {
            (min.min(coord), max.max(coord))
        });
    CoordinateRange::try_new(min, max)
        .expect("generated regression points should span a finite non-empty range")
}

fn open_cdt_strip_vertex(
    slice: u32,
    index: u32,
    vertices_per_slice: u32,
    slice_count: u32,
    vertical_jitter: f64,
) -> ([f64; 2], u32) {
    let min_spacing = 1.0_f64 / f64::from(vertices_per_slice - 1);
    let side_jitter = min_spacing / 4.0;
    let interior_jitter = min_spacing / (16.0 * f64::from(slice_count));
    let spacing = 1.0_f64 / f64::from(vertices_per_slice - 1);
    let temporal_index = f64::from(slice);
    let temporal_span = f64::from(slice_count - 1);
    let side_arc = if temporal_span.abs() < f64::EPSILON {
        0.0
    } else {
        side_jitter * temporal_index * (temporal_span - temporal_index) / temporal_span.powi(2)
    };
    let x = if index == 0 || index == vertices_per_slice - 1 {
        let boundary = f64::from(index).mul_add(spacing, side_jitter);
        if index == 0 {
            boundary - side_arc
        } else {
            boundary + side_arc
        }
    } else {
        let sign = if (index + slice).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        interior_jitter.mul_add(sign, f64::from(index).mul_add(spacing, side_jitter))
    };
    let spatial_index = f64::from(index);
    let arc = vertical_jitter * spatial_index * f64::from(vertices_per_slice - 1 - index)
        / f64::from((vertices_per_slice - 1).pow(2));
    let base_y = f64::from(slice);
    let y = if slice == 0 {
        base_y - arc
    } else if slice + 1 == slice_count {
        base_y + arc
    } else {
        let sign = if (index + slice).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        (sign * arc).mul_add(0.5, base_y)
    };
    ([x, y], slice)
}

fn exact_open_cdt_strip_vertices(vertices_per_slice: u32, slice_count: u32) -> Vec<Vertex<u32, 2>> {
    let total_vertices = usize::try_from(vertices_per_slice)
        .expect("test vertices per slice fits usize")
        .saturating_mul(usize::try_from(slice_count).expect("test slice count fits usize"));
    let mut vertices = Vec::with_capacity(total_vertices);
    for slice in 0..slice_count {
        for index in 0..vertices_per_slice {
            let ([x, y], label) =
                open_cdt_strip_vertex(slice, index, vertices_per_slice, slice_count, 0.0);
            vertices.push(vertex![x, y; data = label].expect("finite layered strip vertex"));
        }
    }
    vertices
}

fn exact_open_cdt_strip_simplices(vertices_per_slice: u32, slice_count: u32) -> Vec<Vec<usize>> {
    let vertices_per_slice =
        usize::try_from(vertices_per_slice).expect("test vertices per slice fits usize");
    let slice_count = usize::try_from(slice_count).expect("test slice count fits usize");
    let mut simplices = Vec::with_capacity(
        2 * vertices_per_slice
            .saturating_sub(1)
            .saturating_mul(slice_count.saturating_sub(1)),
    );

    for slice in 0..slice_count.saturating_sub(1) {
        for index in 0..vertices_per_slice.saturating_sub(1) {
            let lower_left = slice * vertices_per_slice + index;
            let lower_right = lower_left + 1;
            let upper_left = (slice + 1) * vertices_per_slice + index;
            let upper_right = upper_left + 1;
            simplices.push(vec![lower_left, lower_right, upper_right]);
            simplices.push(vec![lower_left, upper_right, upper_left]);
        }
    }

    simplices
}

fn sorted_vertex_signatures(vertices: &[Vertex<u32, 2>]) -> Vec<(u64, u64, u32)> {
    let mut signatures: Vec<_> = vertices
        .iter()
        .map(|vertex| {
            let coords = vertex.point().coords();
            (
                coords[0].to_bits(),
                coords[1].to_bits(),
                *vertex.data().expect("strip vertices are labeled"),
            )
        })
        .collect();
    signatures.sort_unstable();
    signatures
}

fn sorted_triangulation_vertex_signatures<K>(
    dt: &Triangulation<K, u32, i32, 2>,
) -> Vec<(u64, u64, u32)> {
    let mut signatures: Vec<_> = dt
        .vertices()
        .map(|(_, vertex)| {
            let coords = vertex.point().coords();
            (
                coords[0].to_bits(),
                coords[1].to_bits(),
                *vertex.data().expect("strip vertices are labeled"),
            )
        })
        .collect();
    signatures.sort_unstable();
    signatures
}

fn assert_strip_vertices_use_exact_time_labels(vertices: &[Vertex<u32, 2>]) {
    for vertex in vertices {
        let coords = vertex.point().coords();
        let label = *vertex.data().expect("strip vertices are labeled");
        assert_eq!(
            coords[1].to_bits(),
            f64::from(label).to_bits(),
            "strip vertex y coordinate should exactly encode its time label: vertex={vertex:?}",
        );
    }
}

fn assert_triangulation_vertices_use_exact_time_labels<K>(dt: &Triangulation<K, u32, i32, 2>) {
    for (_, vertex) in dt.vertices() {
        let coords = vertex.point().coords();
        let label = *vertex.data().expect("strip vertices are labeled");
        assert_eq!(
            coords[1].to_bits(),
            f64::from(label).to_bits(),
            "constructed strip vertex y coordinate should exactly encode its time label: vertex={vertex:?}",
        );
    }
}

fn assert_exact_strip_construction_result(
    case: &str,
    dt: &Triangulation<RobustKernel<f64>, u32, i32, 2>,
    stats: &ConstructionStatistics,
    input_signatures: &[(u64, u64, u32)],
) {
    assert_eq!(
        dt.number_of_vertices(),
        input_signatures.len(),
        "{case} construction should preserve all distinct strip vertices; stats={stats:?}",
    );
    assert_eq!(
        stats.total_skipped(),
        0,
        "{case} construction should not skip collinear strip vertices; stats={stats:?}",
    );
    assert_eq!(
        stats.used_perturbation, 0,
        "{case} construction should not physically perturb strip vertices; stats={stats:?}",
    );
    assert_eq!(
        sorted_triangulation_vertex_signatures(dt).as_slice(),
        input_signatures,
        "{case} construction should preserve exact strip coordinate bits and labels; stats={stats:?}",
    );
    assert_triangulation_vertices_use_exact_time_labels(dt);
    dt.validate_realization()
        .expect("exact degenerate strip should satisfy Levels 1-4");
}

#[test]
fn regression_issue_447_exact_layered_strip_preserves_collinear_boundary_vertices() {
    let vertices = exact_open_cdt_strip_vertices(5, 3);
    let kernel = RobustKernel::<f64>::new();
    let input_signatures = sorted_vertex_signatures(&vertices);
    assert_strip_vertices_use_exact_time_labels(&vertices);
    let (default_dt, default_stats) = DelaunayTriangulationBuilder::new(&vertices)
        .simplex_data_type::<i32>()
        .build_triangulation_with_kernel_and_statistics(&kernel)
        .expect("exact layered CDT strip point construction should succeed");

    assert_exact_strip_construction_result(
        "exact degenerate",
        &default_dt,
        &default_stats,
        &input_signatures,
    );

    let input_options = ConstructionOptions::default()
        .with_insertion_order(InsertionOrderStrategy::Input)
        .with_retry_policy(RetryPolicy::Disabled);
    let (input_dt, input_stats) = DelaunayTriangulationBuilder::new(&vertices)
        .simplex_data_type::<i32>()
        .topology_guarantee(TopologyGuarantee::Pseudomanifold)
        .construction_options(input_options)
        .build_triangulation_with_kernel_and_statistics(&kernel)
        .expect("input-order exact layered CDT strip construction should succeed");

    assert_exact_strip_construction_result(
        "input-order",
        &input_dt,
        &input_stats,
        &input_signatures,
    );

    let no_stats_dt = DelaunayTriangulationBuilder::new(&vertices)
        .simplex_data_type::<i32>()
        .topology_guarantee(TopologyGuarantee::Pseudomanifold)
        .construction_options(
            ConstructionOptions::default()
                .with_insertion_order(InsertionOrderStrategy::Input)
                .with_retry_policy(RetryPolicy::Disabled),
        )
        .build_triangulation_with_kernel(&kernel)
        .expect("non-stat exact layered CDT strip construction should honor non-enforcing policy");

    assert_eq!(
        no_stats_dt.number_of_vertices(),
        vertices.len(),
        "non-stat construction should preserve all exact strip vertices",
    );
    assert_eq!(
        sorted_triangulation_vertex_signatures(&no_stats_dt),
        input_signatures,
        "non-stat construction should preserve exact strip coordinate bits and labels",
    );
    assert_triangulation_vertices_use_exact_time_labels(&no_stats_dt);
    no_stats_dt
        .validate_realization()
        .expect("non-stat exact strip should satisfy Levels 1-4");
}

#[test]
fn regression_issue_447_explicit_exact_strip_repairs_to_valid_delaunay() {
    let vertices = exact_open_cdt_strip_vertices(5, 3);
    let simplices = exact_open_cdt_strip_simplices(5, 3);
    let input_signatures = sorted_vertex_signatures(&vertices);

    let dt = DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, &simplices)
        .expect("exact CDT strip explicit simplex specs should validate")
        .simplex_data_type::<i32>()
        .build()
        .expect("strict explicit construction should repair the exact strip");

    assert_eq!(dt.number_of_vertices(), vertices.len());
    assert_eq!(
        sorted_triangulation_vertex_signatures(dt.as_triangulation()),
        input_signatures,
        "strict repair should preserve exact strip coordinate bits and labels",
    );
    dt.validate()
        .expect("strict explicit construction must publish a Levels 1-5 owner");
}

#[test]
fn regression_issue_447_explicit_exact_strip_preserves_vertices_without_level5_enforcement() {
    let vertices = exact_open_cdt_strip_vertices(5, 3);
    let simplices = exact_open_cdt_strip_simplices(5, 3);
    let kernel = RobustKernel::<f64>::new();
    let input_signatures = sorted_vertex_signatures(&vertices);
    assert_strip_vertices_use_exact_time_labels(&vertices);

    let dt = DelaunayTriangulationBuilder::try_from_vertices_and_simplices(&vertices, &simplices)
        .expect("exact CDT strip explicit simplex specs should validate")
        .simplex_data_type::<i32>()
        .build_triangulation_with_kernel(&kernel)
        .expect("explicit exact CDT strip should import through the Levels 1-4 terminal");

    assert_eq!(
        dt.number_of_vertices(),
        vertices.len(),
        "explicit construction should preserve every exact strip vertex",
    );
    assert_eq!(
        dt.number_of_simplices(),
        simplices.len(),
        "explicit construction should preserve the supplied strip connectivity",
    );
    assert_eq!(
        sorted_triangulation_vertex_signatures(&dt),
        input_signatures,
        "explicit construction should preserve exact strip coordinate bits and labels",
    );
    assert_triangulation_vertices_use_exact_time_labels(&dt);
    dt.validate_realization()
        .expect("explicit exact CDT strip should satisfy Levels 1-4");
    let failure = DelaunayRefinementBuilder::new(dt).build().unwrap_err();
    let (recovered, reason) = failure.into_parts();
    assert_matches!(
        reason,
        DelaunayTriangulationValidationError::VerificationFailed { .. }
    );
    assert_eq!(
        sorted_triangulation_vertex_signatures(&recovered),
        input_signatures
    );
    recovered.validate_realization().unwrap();
}

/// Batch quantization and construction ordering project the same checked grids.
/// Compare the public batch with the independent two-step path across representative
/// dimensions and adversarial inputs, including points that share a grid cell.
#[test]
fn regression_hilbert_batch_quantize_matches_two_step_path() {
    fn assert_paths_match<const D: usize>(points: &[Point<D>]) {
        let bounds = coordinate_bounds(points);
        // Mirror `order_vertices_hilbert`'s per-dimension precision so the
        // `D * bits <= 128` index-width invariant holds for every D.
        let bits_per_coord = (128_u32 / u32::try_from(D).expect("dimension fits in u32")).min(31);
        let bits = HilbertBitDepth::try_new(bits_per_coord).expect("test bit depth must be valid");

        // Original two-step path: per-point quantize, then bulk index.
        let two_step_quantized: Vec<[u32; D]> = points
            .iter()
            .map(|point| {
                hilbert_quantize_in_range(point.coords(), bounds, bits)
                    .expect("finite points should quantize")
            })
            .collect();
        let two_step_indices = hilbert_indices_prequantized(&two_step_quantized, bits)
            .expect("indices should fit in u128");

        // New single-pass proof-carrying batch path.
        let batch = hilbert_quantize_batch_in_range(points, bounds, bits, |point| *point.coords())
            .expect("finite points should quantize");
        let (batch_indices, batch_quantized) = batch.into_indices_and_coordinates();

        assert_eq!(
            batch_quantized, two_step_quantized,
            "batch quantizer must produce identical quantized cells in {D}D"
        );
        assert_eq!(
            batch_indices, two_step_indices,
            "batch quantizer must produce identical Hilbert indices in {D}D"
        );
    }

    // Adversarial mixes: negative/asymmetric ranges, clamping at both ends,
    // duplicate cells, and exact endpoints.
    assert_paths_match::<2>(&[
        Point::try_new([-2.0, -1.0]).expect("finite point coordinates"),
        Point::try_new([-1.5, 0.25]).expect("finite point coordinates"),
        Point::try_new([0.1, -0.7]).expect("finite point coordinates"),
        Point::try_new([3.0, 3.0]).expect("finite point coordinates"),
        Point::try_new([3.0, 3.0]).expect("finite point coordinates"),
    ]);
    assert_paths_match::<3>(&[
        Point::try_new([-2.0, -1.0, 0.0]).expect("finite point coordinates"),
        Point::try_new([-1.5, 0.25, 1.75]).expect("finite point coordinates"),
        Point::try_new([0.1, -0.7, 2.2]).expect("finite point coordinates"),
        Point::try_new([3.0, 3.0, -2.0]).expect("finite point coordinates"),
    ]);
    assert_paths_match::<5>(&[
        Point::try_new([-2.0, -1.0, 0.0, 1.0, 2.0]).expect("finite point coordinates"),
        Point::try_new([-1.5, 0.25, 1.75, 2.5, -0.5]).expect("finite point coordinates"),
        Point::try_new([0.1, -0.7, 2.2, -1.8, 1.4]).expect("finite point coordinates"),
        Point::try_new([3.0, 3.0, -2.0, -2.0, 0.5]).expect("finite point coordinates"),
    ]);
}

#[test]
fn regression_empty_circumsphere_2d_minimal_case() {
    let vertices = vec![
        vertex!([48.564_246_621_452_234, 23.481_505_128_710_488]).unwrap(),
        vertex!([-9.807_184_344_740_996, -36.451_902_443_093_33]).unwrap(),
        vertex!([75.784_620_110_257_45, 25.382_048_382_678_306]).unwrap(),
        vertex!([50.330_335_525_698_53, 25.294_356_716_784_847]).unwrap(),
        vertex!([77.411_339_748_608_4, -86.531_849_594_875_54]).unwrap(),
        vertex!([-93.661_180_847_043, 1.562_430_007_326_195_9]).unwrap(),
    ];

    let tri = DelaunayTriangulation::builder(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .build_triangulation()
        .unwrap();

    let dt = DelaunayRefinementBuilder::new(tri)
        .repair_by_flips()
        .build()
        .expect("Levels 1–4 fixture should convert through bounded Delaunay repair")
        .triangulation;

    dt.as_triangulation()
        .validate_realization()
        .expect("2D triangulation should preserve lower-layer invariants after global flip repair");
    assert!(
        dt.is_valid_delaunay().is_ok(),
        "2D triangulation should be a valid PL-manifold after global flip repair"
    );
}

#[test]
fn regression_issue_120_minimal_failing_input_2d() {
    // From docs/archive/issue_120_investigation.md (Example Failure Case (2D)).
    let vertices = vec![
        vertex!([0.0, 0.0]).unwrap(),
        vertex!([-54.687, 0.0]).unwrap(),
        vertex!([-85.026, 36.185]).unwrap(),
        vertex!([0.0, 38.424]).unwrap(),
    ];

    let dt: DelaunayTriangulation<_, (), (), 2> = DelaunayTriangulation::builder(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .build()
        .unwrap();

    if let Err(err) = dt.validate() {
        #[cfg(feature = "diagnostics")]
        dt.debug_print_first_delaunay_violation(None);
        panic!("Issue #120 2D regression must validate Levels 1-4: {err}");
    }
}

#[test]
fn regression_insertion_error_preserves_top_level_retryability() {
    let source = InsertionError::HullExtension {
        reason: HullExtensionReason::NoVisibleFacets,
    };
    assert!(source.is_retryable());
}

#[test]
fn regression_4d_insertion_ignores_topologically_unavailable_inverse_k2_flip() {
    let initial_vertices = [
        vertex!([1e-6, -1e-6, -1e-6, 1e-6]).unwrap(),
        vertex!([44.968_538_276_135_58, -1e-6, 1e-6, -1e-6]).unwrap(),
        vertex!([-1e-6, -1e-6, -1e-6, -69.561_408_413_802_78]).unwrap(),
        vertex!([
            1e-6,
            -94.242_383_980_695_07,
            -40.728_054_129_637_29,
            -46.750_471_675_341_814,
        ])
        .unwrap(),
        vertex!([
            -0.107_512_151_111_967_27,
            -43.033_562_842_330_35,
            -14.593_172_646_990_334,
            -22.314_067_092_344_86,
        ])
        .unwrap(),
    ];
    let additional_vertex = vertex!([
        -44.648_127_283_254_624,
        -89.217_200_892_474_4,
        91.291_232_010_327_33,
        42.971_903_095_234_275,
    ])
    .unwrap();

    let mut dt: DelaunayTriangulation<_, (), (), 4> =
        DelaunayTriangulationBuilder::new(&initial_vertices)
            .topology_guarantee(TopologyGuarantee::PLManifold)
            .build()
            .expect("the minimized initial 4D simplex should construct");

    dt.insert_vertex(additional_vertex)
        .expect("an illegal inverse k=2 candidate must not fail incremental insertion");

    assert_eq!(dt.number_of_vertices(), 6);
    dt.verify_via_flip_predicates()
        .expect("only legally applicable inverse moves belong to the local normal form");
    dt.validate()
        .expect("the inserted 4D triangulation must retain the Levels 1-5 proof");
}

/// Builds the deterministic periodic T² fixture shared by regressions #536 and #551.
fn periodic_regression_fixture_t2() -> DelaunayTriangulation<RobustKernel<f64>, (), (), 2> {
    let vertices: Vec<Vertex<(), 2>> = (0..7)
        .map(|index| {
            let index_f64 = f64::from(u32::try_from(index).expect("test index fits in u32"));
            vertex!([
                0.9_f64.mul_add(((index_f64 + 1.0) * 0.618_033_988_749_894_8).fract(), 0.05),
                0.9_f64.mul_add(((index_f64 + 1.0) * 0.414_213_562_373_095_03).fract(), 0.05),
            ])
            .unwrap()
        })
        .collect();
    let kernel = RobustKernel::<f64>::new();

    DelaunayTriangulationBuilder::new(&vertices)
        .try_toroidal([1.0_f64; 2])
        .unwrap()
        .build_with_kernel(&kernel)
        .expect("periodic T^2 build should succeed")
}

/// Replays the final successful `Move22` from the unchanged seed-3291 (4, 3) torus.
/// The retained consumer outcomes are Success, Success, Success,
/// `GeometricViolation`, Success; see the fixture's provenance document.
#[test]
fn regression_issue_668_seed_3291_periodic_move_and_global_validation_agree() {
    let tds: Tds<u32, i32, 2> = ciborium::from_reader(
        include_bytes!("fixtures/periodic_seed_3291/before_final_move.cbor").as_slice(),
    )
    .expect("retained pre-move TDS must load");
    let topology =
        GlobalTopology::try_toroidal([4.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint)
            .unwrap();
    let mut tri = TriangulationBuilder::new(tds, RobustKernel::new())
        .global_topology(topology)
        .validation_policy(ValidationPolicy::ExplicitOnly)
        .build()
        .expect("the original state after four attempts is valid");
    tri.validate_realization().unwrap();

    // Flip the edge C--(3.972615978704547, 1.9947331459086999),
    // opposite A in the stored triangle A, that vertex, C.
    let a = [3.005_476_804_546_397_3, 1.970_856_741_541_091_8].map(f64::to_bits);
    let c = [3.024_162_370_210_636, 0.017_907_303_726_276_47].map(f64::to_bits);
    let other = [3.972_615_978_704_547, 1.994_733_145_908_699_9].map(f64::to_bits);
    let facet = tri
        .simplices()
        .find_map(|(key, simplex)| {
            let bits: Vec<_> = simplex
                .vertices()
                .iter()
                .map(|&vertex| {
                    tri.vertex(vertex)
                        .unwrap()
                        .point()
                        .coords()
                        .map(f64::to_bits)
                })
                .collect();
            if bits.contains(&a) && bits.contains(&c) && bits.contains(&other) {
                let opposite = bits.iter().position(|coords| *coords == a).unwrap();
                Some(
                    tri.facet_handle(key, u8::try_from(opposite).unwrap())
                        .unwrap(),
                )
            } else {
                None
            }
        })
        .expect("original fifth move facet must exist");
    let result = tri
        .propose_pachner(PachnerMove::K2 { facet })
        .expect("original fifth move must remain feasible")
        .attempt_on(&mut tri)
        .expect("original fifth move must succeed, including its local Level 4 check");
    assert_eq!(result.new_simplices.len(), 2);
    assert_eq!(
        (tri.number_of_vertices(), tri.number_of_simplices()),
        (11, 22)
    );
    tri.validate_realization()
        .expect("global validation must agree with the local edit check");
    assert!(tri.realization_report().unwrap().is_valid());

    let final_tds: Tds<u32, i32, 2> = ciborium::from_reader(
        include_bytes!("fixtures/periodic_seed_3291/after_final_move.cbor").as_slice(),
    )
    .unwrap();
    // Ignore transient simplex IDs, slot order and common image translations.
    let connectivity = |mesh: &Triangulation<RobustKernel<f64>, u32, i32, 2>| {
        let mut cells: Vec<_> = mesh
            .simplices()
            .map(|(_, simplex)| {
                let offsets = simplex.periodic_vertex_offsets().unwrap();
                let mut slots: Vec<_> = simplex
                    .vertices()
                    .iter()
                    .zip(offsets)
                    .map(|(&key, offset)| (mesh.vertex(key).unwrap().uuid(), offset.map(i16::from)))
                    .collect();
                slots.sort_unstable();
                let base = slots[0].1;
                for (_, offset) in &mut slots {
                    offset[0] -= base[0];
                    offset[1] -= base[1];
                }
                slots
            })
            .collect();
        cells.sort_unstable();
        cells
    };
    let expected = TriangulationBuilder::new(final_tds, RobustKernel::new())
        .global_topology(topology)
        .build()
        .expect("the exact original final connectivity and offsets must also publish");
    expected.validate_realization().unwrap();
    assert_eq!(connectivity(&tri), connectivity(&expected));
}

/// Finds a periodic simplex by exact coordinate bits and lattice offsets.
fn periodic_simplex_key(
    dt: &Triangulation<RobustKernel<f64>, (), (), 2>,
    expected: [([f64; 2], [i8; 2]); 3],
) -> SimplexKey {
    let mut expected: Vec<_> = expected
        .into_iter()
        .map(|(coords, offset)| (coords.map(f64::to_bits), offset))
        .collect();
    expected.sort_unstable();

    dt.simplices()
        .find_map(|(simplex_key, simplex)| {
            let offsets = simplex.periodic_vertex_offsets()?;
            let mut actual: Vec<_> = simplex
                .vertices()
                .iter()
                .copied()
                .zip(offsets.iter().copied())
                .map(|(vertex_key, offset)| {
                    let coords = *dt
                        .vertex(vertex_key)
                        .expect("simplex should reference a live vertex")
                        .point()
                        .coords();
                    (coords.map(f64::to_bits), offset)
                })
                .collect();
            actual.sort_unstable();
            (actual == expected).then_some(simplex_key)
        })
        .expect("periodic fixture should contain the requested lifted simplex")
}

type PeriodicSimplexSnapshot = (Uuid, Vec<(Uuid, [i8; 2])>, Vec<Option<Uuid>>);

#[derive(Debug, PartialEq, Eq)]
struct PeriodicTopologySnapshot {
    vertices: Vec<(Uuid, [u64; 2])>,
    simplices: Vec<PeriodicSimplexSnapshot>,
}

/// Captures canonical periodic topology and realization state through public views.
fn snapshot_periodic_topology(
    dt: &Triangulation<RobustKernel<f64>, (), (), 2>,
) -> PeriodicTopologySnapshot {
    let mut vertices: Vec<_> = dt
        .vertices()
        .map(|(_, vertex)| (vertex.uuid(), vertex.point().coords().map(f64::to_bits)))
        .collect();
    vertices.sort_unstable_by_key(|(uuid, _)| *uuid);

    let mut simplices: Vec<_> = dt
        .simplices()
        .map(|(_, simplex)| {
            let offsets = simplex
                .periodic_vertex_offsets()
                .expect("periodic simplex should carry lifted offsets");
            let vertices = simplex
                .vertices()
                .iter()
                .copied()
                .zip(offsets.iter().copied())
                .map(|(vertex_key, offset)| {
                    let uuid = dt
                        .vertex(vertex_key)
                        .expect("simplex should reference a live vertex")
                        .uuid();
                    (uuid, offset)
                })
                .collect();
            let neighbors = simplex.neighbors().map_or_default(|keys| {
                keys.map(|neighbor_key| {
                    neighbor_key.map(|key| {
                        dt.simplex(key)
                            .expect("neighbor should reference a live simplex")
                            .uuid()
                    })
                })
                .collect()
            });
            (simplex.uuid(), vertices, neighbors)
        })
        .collect();
    simplices.sort_unstable_by_key(|(uuid, _, _)| *uuid);

    PeriodicTopologySnapshot {
        vertices,
        simplices,
    }
}

/// Builds a payload-bearing periodic T^2 fixture for realized-state reconstruction.
fn periodic_payload_fixture_t2() -> DelaunayTriangulation<RobustKernel<f64>, u32, u32, 2> {
    let vertices: Vec<Vertex<u32, 2>> = (0_u32..7)
        .map(|index| {
            let index_f64 = f64::from(index);
            vertex!(
                [
                    0.9_f64.mul_add(
                        ((index_f64 + 1.0) * 0.618_033_988_749_894_8).fract(),
                        0.05,
                    ),
                    0.9_f64.mul_add(
                        ((index_f64 + 1.0) * 0.414_213_562_373_095_03).fract(),
                        0.05,
                    ),
                ];
                data = index
            )
            .unwrap()
        })
        .collect();
    let kernel = RobustKernel::<f64>::new();
    let mut dt = DelaunayTriangulationBuilder::new(&vertices)
        .simplex_data_type::<u32>()
        .try_toroidal([1.0_f64; 2])
        .unwrap()
        .build_with_kernel(&kernel)
        .expect("periodic payload-bearing T^2 build should succeed");
    let mut next_simplex_payload = 100_u32;
    dt.fill_simplex_data(|_, _| {
        let payload = next_simplex_payload;
        next_simplex_payload += 1;
        payload
    });
    dt
}

/// Read exactly one edge or triangle from the labeled torus fixture.
fn sorted_periodic_labels<'a, const N: usize>(
    mut vertices: impl ExactSizeIterator<Item = &'a Vertex<u32, 2>>,
) -> [u32; N] {
    assert_eq!(vertices.len(), N);
    let mut labels = from_fn(|_| *vertices.next().unwrap().data().unwrap());
    labels.sort_unstable();
    labels
}

/// Applies a realized-geometry-preserving move that intentionally breaks Level 5.
fn evolve_periodic_fixture_without_delaunay(
    dt: &DelaunayTriangulation<RobustKernel<f64>, u32, u32, 2>,
) -> Triangulation<RobustKernel<f64>, u32, u32, 2> {
    let mut tri = dt.clone().into_triangulation();
    // In the unit-period chart, the edge 0–2 separates sites 5 and
    // 6 (lifted by [0, -1]). Flipping it puts site 2 strictly inside
    // the circle through 0, 5 and lifted 6 (power about -0.339).
    let facet = tri
        .facets()
        .map(|facet| facet.expect("periodic fixture facets should reborrow"))
        .find(|facet| sorted_periodic_labels(facet.vertices()) == [0, 2])
        .expect("the fixture contains the 0–2 diagonal")
        .handle();
    let result = tri
        .propose_pachner(PachnerMove::K2 { facet })
        .expect("the convex quadrilateral admits the 0–2 flip")
        .attempt_on(&mut tri)
        .expect("the 0–2 flip must preserve the realized torus");
    let labels = |keys: &[VertexKey]| {
        sorted_periodic_labels::<2>(keys.iter().map(|&key| tri.vertex(key).unwrap()))
    };
    assert_eq!(labels(&result.removed_face_vertices), [0, 2]);
    assert_eq!(labels(&result.inserted_face_vertices), [5, 6]);
    tri.validate_realization().unwrap();
    tri
}

fn assert_composed_level_five_failure_returns_triangulation(
    evolved_tds: Tds<u32, u32, 2>,
    expected_snapshot: &Value,
    topology_guarantee: TopologyGuarantee,
    global_topology: GlobalTopology<2>,
) {
    let triangulation = TriangulationBuilder::new(evolved_tds, RobustKernel::new())
        .topology_guarantee(topology_guarantee)
        .global_topology(global_topology)
        .build()
        .expect("Levels 3-4 should succeed before Level 5 rejection");
    let failure = DelaunayRefinementBuilder::new(triangulation)
        .build()
        .expect_err("strict reconstruction must continue to reject the non-Delaunay state");
    assert_eq!(
        serde_json::to_value(failure.owner().clone().into_tds())
            .expect("composed recovery owner should serialize exactly"),
        *expected_snapshot,
        "strict Level 5 certification must return the unchanged Levels 1-4 owner"
    );
    failure
        .owner()
        .validate_realization()
        .expect("composed Level 5 rejection must retain a valid Levels 1-4 owner");
}

fn assert_level_three_failure_returns_tds(
    evolved_tds: Tds<u32, u32, 2>,
    topology_guarantee: TopologyGuarantee,
    global_topology: GlobalTopology<2>,
) {
    let mut invalid_snapshot = serde_json::to_value(evolved_tds)
        .expect("valid evolved TDS should serialize for invalid-topology fixture setup");
    let isolated_vertex = vertex!([0.42_f64, 0.42]; data = 999_u32)
        .expect("isolated regression vertex should be valid by itself");
    invalid_snapshot
        .get_mut("vertices")
        .and_then(Value::as_array_mut)
        .expect("serialized TDS should contain vertex records")
        .push(
            serde_json::to_value(isolated_vertex)
                .expect("isolated regression vertex should serialize"),
        );
    let invalid_tds: Tds<u32, u32, 2> = serde_json::from_value(invalid_snapshot)
        .expect("isolated vertex should preserve Levels 1-2 snapshot validity");
    let expected_invalid_tds = serde_json::to_value(&invalid_tds)
        .expect("invalid-topology Levels 1-2 owner should serialize exactly");
    let invalid_error = TriangulationBuilder::new(invalid_tds, RobustKernel::new())
        .topology_guarantee(topology_guarantee)
        .global_topology(global_topology)
        .build()
        .expect_err("Levels 1-4 reconstruction must reject invalid toroidal topology");
    assert!(
        matches!(
            invalid_error.reason(),
            TriangulationBuilderError::TopologyValidation { source }
                if matches!(
                    source.as_ref(),
                    InvariantError::Triangulation {
                        source: TriangulationValidationError::IsolatedVertex { .. }
                    }
                )
        ),
        "invalid toroidal topology should report an isolated vertex: {invalid_error:?}"
    );
    invalid_error
        .owner()
        .validate()
        .expect("failed Levels 3-4 reconstruction must return the valid Levels 1-2 owner");
    assert_eq!(
        serde_json::to_value(invalid_error.owner())
            .expect("recovered Levels 1-2 owner should serialize exactly"),
        expected_invalid_tds,
        "failed Levels 3-4 reconstruction must return the unchanged TDS"
    );
}

#[test]
fn regression_issue_557_initial_simplex_publishes_a_valid_constructed_tds() {
    let vertices = [
        vertex!([0.0, 0.0, 0.0]).unwrap(),
        vertex!([1.0, 0.0, 0.0]).unwrap(),
        vertex!([0.0, 1.0, 0.0]).unwrap(),
        vertex!([0.0, 0.0, 1.0]).unwrap(),
    ];

    let tds = build_initial_simplex::<(), (), 3>(&vertices)
        .expect("the 3D bootstrap should publish a complete TDS");

    tds.validate()
        .expect("the published bootstrap TDS must carry the Levels 1–2 proof");
}

#[test]
fn regression_issue_557_restores_evolved_toroidal_state_through_level_4() {
    let fresh = periodic_payload_fixture_t2();
    fresh
        .validate()
        .expect("fresh T^2 state must pass Levels 1-5");
    assert!(fresh.global_topology().is_toroidal());

    let mut evolved = evolve_periodic_fixture_without_delaunay(&fresh);
    let simplex_keys: Vec<_> = evolved.simplices().map(|(key, _)| key).collect();
    for (next_simplex_payload, simplex_key) in (1_000_u32..).zip(simplex_keys) {
        evolved
            .set_simplex_data(simplex_key, Some(next_simplex_payload))
            .expect("evolved simplex payload assignment should preserve topology");
    }
    evolved
        .validate_realization()
        .expect("evolved T^2 state must preserve Levels 1-4");
    let failure = DelaunayRefinementBuilder::new(evolved.clone())
        .build()
        .unwrap_err();
    assert_matches!(
        failure.into_reason(),
        DelaunayTriangulationValidationError::VerificationFailed { .. }
    );

    let topology_guarantee = evolved.topology_guarantee();
    let global_topology = evolved.global_topology();
    let serialized = serde_json::to_string(&evolved.into_tds())
        .expect("evolved toroidal triangulation should serialize as TDS data");
    let evolved_tds: Tds<u32, u32, 2> = serde_json::from_str(&serialized)
        .expect("serialized evolved state should hydrate into validated TDS storage");
    let expected_snapshot = serde_json::to_value(&evolved_tds)
        .expect("validated evolved TDS should retain a durable snapshot");

    let restored = TriangulationBuilder::new(evolved_tds.clone(), RobustKernel::new())
        .topology_guarantee(topology_guarantee)
        .global_topology(global_topology)
        .build()
        .expect("Levels 1-4 reconstruction should accept evolved toroidal state");

    assert_eq!(restored.topology_guarantee(), topology_guarantee);
    assert_eq!(restored.global_topology(), global_topology);
    assert_eq!(
        serde_json::to_value(restored.clone().into_tds())
            .expect("restored triangulation storage should serialize exactly"),
        expected_snapshot,
        "reconstruction must preserve connectivity, periodic offsets, UUIDs, and payloads"
    );
    restored
        .validate_realization()
        .expect("restored T^2 state must preserve Levels 1-4");

    let strict_failure = DelaunayRefinementBuilder::new(restored)
        .build()
        .expect_err("strict certification must reject the non-Delaunay triangulation");
    let (restored, strict_reason) = strict_failure.into_parts();
    assert!(matches!(
        strict_reason,
        DelaunayTriangulationValidationError::VerificationFailed { .. }
    ));
    assert_eq!(
        serde_json::to_value(restored.clone().into_tds())
            .expect("recovered triangulation storage should serialize exactly"),
        expected_snapshot,
        "failed Level 5 certification must return the unchanged Levels 1-4 owner"
    );
    restored
        .validate_realization()
        .expect("failed Level 5 certification must retain a valid Levels 1-4 owner");

    let converted = DelaunayRefinementBuilder::new(restored)
        .repair_by_flips()
        .build()
        .expect("bounded toroidal flip repair should convert the realized triangulation");
    assert_eq!(converted.triangulation.global_topology(), global_topology);
    assert_eq!(
        converted.triangulation.topology_guarantee(),
        topology_guarantee
    );
    converted
        .triangulation
        .validate()
        .expect("delaunayize must publish only a cumulative Levels 1-5 value");

    assert_composed_level_five_failure_returns_triangulation(
        evolved_tds.clone(),
        &expected_snapshot,
        topology_guarantee,
        global_topology,
    );
    assert_level_three_failure_returns_tds(evolved_tds, topology_guarantee, global_topology);
}

#[test]
fn regression_issue_591_euclidean_non_delaunay_adapter_workflow() {
    let vertices = [
        vertex!([0.0, 0.0]; data = 10_u32).unwrap(),
        vertex!([2.0, 0.0]; data = 20).unwrap(),
        vertex!([2.0, 1.0]; data = 30).unwrap(),
        vertex!([0.0, 2.0]; data = 40).unwrap(),
    ];
    let tds = TdsBuilder::new(&vertices, &[vec![0, 1, 3], vec![1, 2, 3]])
        .simplex_data_type::<u32>()
        .build()
        .unwrap();
    let mut tri = TriangulationBuilder::new(tds, RobustKernel::new())
        .build()
        .unwrap();
    let failure = DelaunayRefinementBuilder::new(tri.clone())
        .build()
        .unwrap_err();
    assert_matches!(
        failure.into_reason(),
        DelaunayTriangulationValidationError::VerificationFailed { .. }
    );
    let before = serde_json::to_value(tri.to_visualization_data().unwrap()).unwrap();
    let encoded = serde_json::to_string(&tri).unwrap();
    let decoded: TriangulationSnapshot<u32, u32, 2> = serde_json::from_str(&encoded).unwrap();
    let restored = decoded.try_into_triangulation(RobustKernel::new()).unwrap();
    assert_eq!(
        serde_json::to_value(restored.to_visualization_data().unwrap()).unwrap(),
        before
    );
    let failure = DelaunayRefinementBuilder::new(restored)
        .build()
        .unwrap_err();
    failure.owner().validate_realization().unwrap();
    let key = tri
        .insert_vertex(vertex!([0.2, 0.3]; data = 99).unwrap())
        .unwrap();
    assert_eq!(tri.vertex(key).unwrap().data(), Some(&99));
    tri.delete_vertex(key).unwrap();
    tri.validate_realization().unwrap();
}

#[test]
fn regression_issue_591_evolved_torus_export_persistence_and_pachner_composition() {
    let fresh = periodic_payload_fixture_t2();
    fresh.to_visualization_data().unwrap().validate().unwrap();
    assert_eq!(
        serde_json::to_value(fresh.to_visualization_data().unwrap()).unwrap(),
        serde_json::to_value(fresh.as_triangulation().to_visualization_data().unwrap()).unwrap(),
    );
    let mut tri = evolve_periodic_fixture_without_delaunay(&fresh);
    tri.try_set_validation_policy(ValidationPolicy::Always)
        .unwrap();
    let expected_storage = serde_json::to_value(tri.clone().into_tds()).unwrap();
    let export = tri.to_visualization_data().unwrap();
    export.validate().unwrap();
    let expected_export = serde_json::to_value(export).unwrap();
    let restored: Triangulation<RobustKernel<f64>, u32, u32, 2> =
        serde_json::from_str(&serde_json::to_string(&tri).unwrap()).unwrap();
    assert_eq!(restored.global_topology(), tri.global_topology());
    assert_eq!(restored.topology_guarantee(), tri.topology_guarantee());
    assert_eq!(restored.validation_policy(), ValidationPolicy::Always);
    assert_eq!(
        serde_json::to_value(restored.to_visualization_data().unwrap()).unwrap(),
        expected_export
    );
    assert_eq!(
        serde_json::to_value(restored.clone().into_tds()).unwrap(),
        expected_storage
    );
    let failure = DelaunayRefinementBuilder::new(restored)
        .build()
        .unwrap_err();
    assert_matches!(
        failure.into_reason(),
        DelaunayTriangulationValidationError::VerificationFailed { .. }
    );

    // General Euclidean routines cannot reinterpret periodic quotient coordinates.
    let key = tri.vertices().next().unwrap().0;
    let keys_before = tri.vertices().map(|(key, _)| key).collect::<Vec<_>>();
    assert_eq!(
        tri.insert_vertex(vertex!([0.4, 0.4]; data = 99).unwrap())
            .unwrap_err(),
        TriangulationEditError::UnsupportedTopology {
            topology: TopologyKind::Toroidal
        }
    );
    assert_eq!(
        tri.delete_vertex(key).unwrap_err(),
        TriangulationEditError::UnsupportedTopology {
            topology: TopologyKind::Toroidal
        }
    );
    assert_eq!(
        tri.vertices().map(|(key, _)| key).collect::<Vec<_>>(),
        keys_before
    );
    assert_eq!(
        serde_json::to_value(tri.clone().into_tds()).unwrap(),
        expected_storage
    );

    // Subdivide the new triangle spanning the periodic seam. Another
    // admissible triangle would not exercise this chart.
    let (simplex_key, _) = tri
        .simplices()
        .find(|(_, simplex)| {
            let vertices = simplex
                .vertices()
                .iter()
                .map(|&key| tri.vertex(key).unwrap());
            sorted_periodic_labels(vertices) == [0, 5, 6]
        })
        .expect("the flip creates the 0–5–6 triangle");
    let point = tri.simplex_barycenter(simplex_key).unwrap();
    let proposal = tri
        .propose_pachner(PachnerMove::K1Insert {
            simplex_key,
            vertex: vertex!(*point.coords(); data = 123).unwrap(),
        })
        .expect("the 0–5–6 barycenter must admit an interior stellar subdivision");
    let inserted = proposal.attempt_on(&mut tri).unwrap();
    tri.validate_realization().unwrap();
    let vertex_key = inserted.inserted_face_vertices[0];
    assert_eq!(tri.vertex(vertex_key).unwrap().data(), Some(&123));
    let _removed = tri
        .propose_pachner(PachnerMove::K1Remove { vertex_key })
        .unwrap()
        .attempt_on(&mut tri)
        .unwrap();
    assert!(tri.vertex(vertex_key).is_none());
    tri.validate_realization().unwrap();
}

#[test]
fn regression_issue_557_failed_delaunayize_returns_original_triangulation() {
    let vertices = [vertex!([0.0]).unwrap(), vertex!([1.0]).unwrap()];
    let triangulation = DelaunayTriangulationBuilder::new(&vertices)
        .build_triangulation()
        .expect("one-dimensional fixture should construct");
    let expected_snapshot = serde_json::to_value(triangulation.clone().into_tds())
        .expect("original Levels 1-4 owner should serialize exactly");

    let failure = DelaunayRefinementBuilder::new(triangulation)
        .repair_by_flips()
        .build()
        .expect_err("flip repair is unsupported in one dimension without fallback");
    let (triangulation, reason) = failure.into_parts();

    assert!(matches!(
        reason,
        DelaunayizeError::DelaunayRepairFailed {
            source: DelaunayRepairError::Flip { source },
        } if matches!(source.as_ref(), FlipError::UnsupportedDimension { dimension: 1 })
    ));
    assert_eq!(
        serde_json::to_value(triangulation.clone().into_tds())
            .expect("recovered Levels 1-4 owner should serialize exactly"),
        expected_snapshot,
        "failed repairing refinement must return the unchanged triangulation"
    );
    triangulation
        .validate_realization()
        .expect("failed repairing refinement must retain a valid Levels 1-4 owner");
}

#[test]
fn regression_periodic_neighbor_validation_uses_lifted_vertex_offsets() {
    let dt = periodic_regression_fixture_t2().into_triangulation();

    assert!(
        dt.simplices()
            .any(|(_, simplex)| simplex.periodic_vertex_offsets().is_some()),
        "periodic image-point construction should populate lifted per-simplex offsets"
    );
    assert!(
        dt.is_valid_structure().is_ok(),
        "neighbor validation must compare lifted (offset) identities"
    );
}

#[test]
fn periodic_traversal_published_owner_report_and_occurrence_queries_agree() {
    let dt = periodic_regression_fixture_t2();
    let report = dt.delaunay_violation_report(None).unwrap();
    assert!(report.is_valid());
    let keys: Vec<_> = dt.simplices().map(|(key, _)| key).collect();
    assert_eq!(dt.delaunay_violation_report(Some(&keys)).unwrap(), report);
    assert_eq!(
        dt.as_triangulation()
            .delaunay_violation_report(None)
            .unwrap(),
        report
    );
    for (key, simplex) in dt.simplices() {
        for i in 0..simplex.number_of_vertices() {
            for j in i + 1..simplex.number_of_vertices() {
                let edge = dt.edge_key_from_simplex(key, [i, j]).unwrap();
                assert!(
                    dt.edge_view(edge)
                        .unwrap()
                        .incident_occurrences()
                        .any(|(incident, slots)| incident == key && slots == [i, j])
                );
            }
        }
    }
}

#[test]
fn periodic_structure_local_facet_detection_preserves_valid_t2() {
    let tri = periodic_regression_fixture_t2().into_triangulation();
    tri.validate().unwrap();
    let keys: Vec<_> = tri.simplices().map(|(key, _)| key).collect();
    let mut quotient_facets = Vec::new();
    for (_, simplex) in tri.simplices() {
        for omitted in 0..3 {
            let mut facet: Vec<_> = simplex
                .vertices()
                .iter()
                .enumerate()
                .filter_map(|(slot, key)| (slot != omitted).then_some(*key))
                .collect();
            facet.sort_unstable();
            quotient_facets.push(facet);
        }
    }
    quotient_facets.sort_unstable();
    assert!(
        quotient_facets
            .array_windows()
            .any(|[first, _, last]| first == last),
        "the fixture must contain distinct lifted facets sharing quotient endpoints"
    );
    let before = serde_json::to_value(&tri).unwrap();
    assert!(!tri.has_local_facet_issues(&keys).unwrap());
    let repeated = keys.repeat(3);
    assert!(!tri.has_local_facet_issues(&repeated).unwrap());
    assert_eq!(serde_json::to_value(&tri).unwrap(), before);
    tri.validate().unwrap();
}

#[test]
fn periodic_structure_public_snapshot_rejects_same_slot_self_neighbors() {
    let vertices = [
        vertex!([0.125, 0.125]).unwrap(),
        vertex!([0.25, 0.125]).unwrap(),
        vertex!([0.125, 0.25]).unwrap(),
    ];
    let tri = DelaunayTriangulationBuilder::new(&vertices)
        .build_triangulation()
        .unwrap();
    let mut snapshot = serde_json::to_value(&tri).unwrap();
    serde_json::from_value::<TriangulationSnapshot<(), (), 2>>(snapshot.clone())
        .unwrap()
        .try_into_triangulation(RobustKernel::new())
        .unwrap()
        .validate_realization()
        .unwrap();
    let bytes: Vec<u8> = serde_json::from_value(snapshot["tds"].clone()).unwrap();
    let mut tds: CborValue = ciborium::de::from_reader(bytes.as_slice()).unwrap();
    let fields = tds.as_map_mut().unwrap();
    let neighbors = &mut fields
        .iter_mut()
        .find(|(key, _)| key.as_text() == Some("simplex_neighbors"))
        .unwrap()
        .1;
    let (simplex_uuid, neighbor_slots) = &mut neighbors.as_map_mut().unwrap()[0];
    let simplex_uuid = simplex_uuid.clone();
    *neighbor_slots = CborValue::Array(vec![simplex_uuid.clone(); 3]);
    let offsets = &mut fields
        .iter_mut()
        .find(|(key, _)| key.as_text() == Some("simplex_vertex_offsets"))
        .unwrap()
        .1;
    *offsets = CborValue::Map(vec![(
        simplex_uuid,
        CborValue::Array(vec![
            CborValue::Array(vec![CborValue::Integer(0.into()); 2]);
            3
        ]),
    )]);
    let mut bytes = Vec::new();
    ciborium::ser::into_writer(&tds, &mut bytes).unwrap();
    snapshot["tds"] = serde_json::json!(bytes);
    snapshot["topology_guarantee"] = serde_json::json!("pseudomanifold");
    snapshot["global_topology"] = serde_json::json!({"kind": "toroidal", "period_bits": [1.0_f64.to_bits(), 1.0_f64.to_bits()], "mode": "periodic_image_point"});
    // The snapshot parse itself must reject the false Level 2 proof, before
    // it can be refined into a closed periodic triangulation.
    let error = serde_json::from_value::<TriangulationSnapshot<(), (), 2>>(snapshot).expect_err(
        "a positive small triangle with no distinct mirror cannot be a closed quotient",
    );
    assert!(
        error
            .to_string()
            .contains("Could not determine mirror facet"),
        "{error}"
    );
}

#[test]
fn regression_issue_551_periodic_k1_preflight_rejects_orientation_repair_failure() {
    let dt = periodic_regression_fixture_t2().into_triangulation();
    let simplex_key = periodic_simplex_key(
        &dt,
        [
            ([0.131_152_949_166_187_8, 0.113_961_030_586_907_43], [0, 0]),
            ([0.262_461_179_900_496_8, 0.795_584_412_305_938_3], [0, -1]),
            ([0.343_614_129_000_127_8, 0.859_545_442_942_608_2], [0, -1]),
        ],
    );
    let candidate = vertex!([0.05, 0.35]).expect("finite regression point");
    let candidate_uuid = candidate.uuid();
    let before = snapshot_periodic_topology(&dt);

    let preflight_error = dt
        .can_flip_k1_insert(simplex_key, &candidate)
        .expect_err("lifted-chart exterior point must fail immutable feasibility");
    assert!(matches!(
        preflight_error,
        FlipError::K1InsertionOutsideSimplex {
            simplex_key: rejected,
            ..
        } if rejected == simplex_key
    ));
    assert_eq!(
        snapshot_periodic_topology(&dt),
        before,
        "immutable preflight must not alter the TDS"
    );
    assert!(dt.vertex_key_from_uuid(&candidate_uuid).is_none());

    let mut trial = dt;
    let before_commit = snapshot_periodic_topology(&trial);
    let commit_error = trial
        .flip_k1_insert(simplex_key, candidate)
        .expect_err("commit must share the deterministic k=1 preflight");
    assert!(matches!(
        commit_error,
        FlipError::K1InsertionOutsideSimplex {
            simplex_key: rejected,
            ..
        } if rejected == simplex_key
    ));
    assert_eq!(
        snapshot_periodic_topology(&trial),
        before_commit,
        "rejected commit must not mutate"
    );
    trial
        .validate_realization()
        .expect("rejected insertion must preserve the original realization");
}

#[test]
fn regression_issue_551_periodic_k1_preflight_success_matches_commit() {
    let dt = periodic_regression_fixture_t2().into_triangulation();
    let simplex_key = periodic_simplex_key(
        &dt,
        [
            ([0.131_152_949_166_187_8, 0.113_961_030_586_907_43], [0, 0]),
            ([0.343_614_129_000_127_8, 0.859_545_442_942_608_2], [0, -1]),
            ([0.606_230_589_834_825_3, 0.422_792_206_212_024_2], [0, 0]),
        ],
    );
    let candidate = vertex!([0.360_332_556_000_380_3, 0.132_099_559_913_846_6])
        .expect("finite periodic interior point");
    let before = snapshot_periodic_topology(&dt);

    let feasibility = dt
        .can_flip_k1_insert(simplex_key, &candidate)
        .expect("strictly interior periodic point should pass preflight");
    assert_eq!(
        snapshot_periodic_topology(&dt),
        before,
        "successful preflight must not alter the TDS"
    );

    let mut trial = dt;
    let committed = trial
        .flip_k1_insert(simplex_key, candidate)
        .expect("successful periodic preflight should be executable");
    assert_eq!(feasibility.kind, committed.kind);
    assert_eq!(feasibility.direction, committed.direction);
    assert_eq!(feasibility.removed_simplices, committed.removed_simplices);
    assert_eq!(
        feasibility.removed_face_vertices,
        committed.removed_face_vertices
    );
    trial
        .validate_realization()
        .expect("successful periodic k=1 insertion must preserve Level 4 realization");
}

#[test]
fn regression_periodic_k1_accepts_canonical_wrapped_barycenter() {
    let mut dt = periodic_regression_fixture_t2().into_triangulation();
    let simplex_key = periodic_simplex_key(
        &dt,
        [
            ([0.131_152_949_166_187_8, 0.113_961_030_586_907_43], [0, 0]),
            ([0.262_461_179_900_496_8, 0.795_584_412_305_938_3], [0, -1]),
            ([0.343_614_129_000_127_8, 0.859_545_442_942_608_2], [0, -1]),
        ],
    );
    let coords = *dt.simplex_barycenter(simplex_key).unwrap().coords();
    assert!(
        coords[1] > 0.9,
        "negative lifted barycenter must wrap across the seam"
    );
    let candidate = vertex!(coords).unwrap();
    let uuid = candidate.uuid();
    let before = snapshot_periodic_topology(&dt);
    let feasibility = dt.can_flip_k1_insert(simplex_key, &candidate).unwrap();
    assert_eq!(snapshot_periodic_topology(&dt), before);
    let info = dt.flip_k1_insert(simplex_key, candidate).unwrap();
    assert_eq!(feasibility.removed_simplices, info.removed_simplices);
    let key = dt.vertex_key_from_uuid(&uuid).unwrap();
    assert_eq!(
        dt.vertex(key).unwrap().point().coords().map(f64::to_bits),
        coords.map(f64::to_bits)
    );
    for (_, simplex) in dt
        .simplices()
        .filter(|(_, simplex)| simplex.vertices().contains(&key))
    {
        let slot = simplex
            .vertices()
            .iter()
            .position(|&vertex| vertex == key)
            .unwrap();
        assert_eq!(simplex.periodic_vertex_offsets().unwrap()[slot], [0, -1]);
    }
    dt.validate_realization()
        .expect("canonical barycenter insertion must preserve Levels 1-4");
}

/// The 35-vertex 3D seed `0xE30C78582376677C` produces a Hilbert-ordered
/// insertion sequence where vertex 23 triggers flip-repair cycling on
/// co-spherical configurations.
///
/// With the former release-mode `MAX_REPEAT_SIGNATURE = 32` and
/// `RetryPolicy::Disabled`, construction failed deterministically. The fix
/// (#306) unified these constants so the repair has sufficient patience and
/// shuffled retries are always available.
///
/// Run with `cargo test --release --test regressions` to exercise the release
/// profile.
#[test]
fn regression_issue_306_3d_construction_succeeds() {
    let seed: u64 = 0xE30C_7858_2376_677C;
    let points = generate_random_points_in_ball_seeded::<3>(35, 100.0, seed)
        .expect("point generation should succeed");
    let vertices: Vec<Vertex<(), 3>> = points
        .into_iter()
        .map(|p| vertex!(p.into()).unwrap())
        .collect();

    let dt: Result<DelaunayTriangulation<_, (), (), 3>, _> =
        DelaunayTriangulation::builder(&vertices).build();
    assert!(
        dt.is_ok(),
        "35-vertex 3D construction with seed 0x{seed:X} should succeed \
         (requires unified repair constants); got: {}",
        dt.unwrap_err()
    );
}

/// The first 14 vertices from the 100-point 4D seed used to leave one negative
/// simplex after bulk local repair, causing the next insertion to be skipped.
#[test]
fn regression_issue_307_4d_bulk_repair_keeps_positive_orientation() {
    let seed: u64 = 0x9B77_86C9_99C5_6A16;
    let points = generate_random_points_in_ball_seeded::<4>(100, 100.0, seed)
        .expect("point generation should succeed");
    let vertices = hilbert_ordered_prefix(points, 14);

    let kernel = RobustKernel::<f64>::new();
    let options = ConstructionOptions::default()
        .with_insertion_order(InsertionOrderStrategy::Input)
        .with_retry_policy(RetryPolicy::Disabled);
    let (dt, stats) = DelaunayTriangulationBuilder::new(&vertices)
        .topology_guarantee(TopologyGuarantee::PLManifold)
        .validation_policy(ValidationPolicy::Always)
        .construction_options(options)
        .build_with_kernel_and_statistics(&kernel)
        .expect("4D bulk construction should not fail after repair orientation cleanup");

    assert_eq!(
        stats.inserted,
        vertices.len(),
        "all prefix vertices should insert without orientation-related skips",
    );
    assert_eq!(stats.total_skipped(), 0);
    assert_eq!(dt.validation_policy(), ValidationPolicy::Always);
    assert!(
        dt.as_triangulation().is_valid_topology().is_ok(),
        "bulk repair must leave all simplices in positive geometric orientation",
    );
    dt.as_triangulation()
        .validate_realization()
        .expect("bulk repair must leave the triangulation valid through Level 4");
}

/// The 4D 500-point seed `0xD225B8A07E274AE6` (ball radius 100) exhausted all
/// shuffled retries before #204: every attempt finished with skip-heavy output
/// (`inserted≈266–300`, `skipped≈200–234`) and the construction ultimately
/// failed with `Simplex violates Delaunay property: simplex contains vertex that is
/// inside circumsphere`. The dominant failure mode was a cascade of
/// `Ridge fan detected: 4 facets share ridge with 3 vertices` skips driven by
/// a per-insertion local-repair flip budget that was too tight for D≥4
/// (50-flip ceiling vs. observed `max_queue` p95 = 312).
///
/// Fix 2 of the #204 plan (see `docs/archive/issue_204_investigation.md`)
/// raised the D≥4 budget factor/floor (`LOCAL_REPAIR_FLIP_BUDGET_FACTOR_D_GE_4`
/// = 12, `LOCAL_REPAIR_FLIP_BUDGET_FLOOR_D_GE_4` = 96) and added one
/// escalation pass with a 4× budget and the full TDS as seed set before the
/// soft-fail path accepts a non-convergent repair. Post-fix, the same seed
/// inserts 500/500 vertices with zero skips and passes full Level 1–4
/// validation.
///
/// Gated behind `slow-tests` because the deterministic 500-point 4D repair
/// workload exceeds the default-suite 10-second budget in release mode; run
/// with:
///
/// ```bash
/// cargo test --release --test regressions --features slow-tests \
///     regression_issue_204_4d_500_local_repair_budget -- --nocapture
/// ```
#[cfg(feature = "slow-tests")]
#[test]
fn regression_issue_204_4d_500_local_repair_budget() {
    let seed: u64 = 0xD225_B8A0_7E27_4AE6;
    let ball_radius = 100.0;
    let n_points: usize = 500;

    let points = generate_random_points_in_ball_seeded::<4>(n_points, ball_radius, seed)
        .expect("point generation should succeed");
    let vertices: Vec<Vertex<(), 4>> = points
        .into_iter()
        .map(|p| vertex!(p.into()).unwrap())
        .collect();

    let (dt, stats) = DelaunayTriangulation::builder(&vertices)
        .build_with_statistics()
        .unwrap_or_else(|e| {
            panic!(
                "#204 regression: 4D {n_points}-point construction with seed 0x{seed:X} \
             (ball radius {ball_radius}) must succeed after Fix 2; got: {}",
                e.error
            )
        });

    assert_eq!(
        stats.inserted, n_points,
        "#204 regression: all {n_points} vertices should insert with the raised \
         D≥4 local-repair budget (seed 0x{seed:X})",
    );
    assert_eq!(
        stats.total_skipped(),
        0,
        "#204 regression: no vertex should be skipped (seed 0x{seed:X})",
    );
    dt.as_triangulation()
        .validate_realization()
        .expect("#204 regression triangulation must pass Levels 1-4 validation");
}

mod tds_equality {
    //! Coordinate-based equality across independently constructed TDS owners.

    use delaunay::prelude::geometry::{
        CoordinateConversionError, CoordinateValidationError, Point,
    };
    use delaunay::prelude::tds::{
        Tds, TdsBuilder, TdsBuilderError, TdsError, Vertex, VertexValidationError,
    };
    use delaunay::vertex;
    use uuid::Uuid;

    #[derive(Debug, thiserror::Error)]
    enum TestError {
        #[error(transparent)]
        Point {
            #[from]
            source: CoordinateValidationError,
        },
        #[error(transparent)]
        Coordinates {
            #[from]
            source: CoordinateConversionError,
        },
        #[error(transparent)]
        Vertex {
            #[from]
            source: VertexValidationError,
        },
        #[error(transparent)]
        Build {
            #[from]
            source: TdsBuilderError,
        },
        #[error(transparent)]
        Validation {
            #[from]
            source: TdsError,
        },
    }

    type TestResult<T = ()> = Result<T, TestError>;

    /// Two simplices sharing the facet opposite the origin. Swapping endpoint UUID
    /// ranks reverses UUID-based simplex ordering without changing connectivity.
    fn adjacent_simplices<const D: usize>(
        swap_uuid_ranks: bool,
        permute_storage: bool,
    ) -> TestResult<Tds<usize, (), D>> {
        let mut coords = vec![[0.0; D]];
        for axis in 0..D {
            let mut point = [0.0; D];
            point[axis] = 1.0;
            coords.push(point);
        }
        coords.push([1.0; D]);

        let mut vertices = Vec::new();
        for (index, coords) in coords.into_iter().enumerate() {
            let rank = if swap_uuid_ranks && (index == 0 || index == D + 1) {
                D + 1 - index
            } else {
                index
            };
            let uuid =
                Uuid::from_u128(0x0000_0000_0000_4000_8000_0000_0000_0000 + rank as u128 + 1);
            vertices.push(Vertex::try_new_with_uuid(
                Point::try_new(coords)?,
                uuid,
                Some(if swap_uuid_ranks { index + 100 } else { index }),
            )?);
        }
        let mut simplices = vec![(0..=D).collect::<Vec<_>>(), (1..=D + 1).collect()];
        if permute_storage {
            vertices.reverse();
            for simplex in &mut simplices {
                for index in simplex.iter_mut() {
                    *index = D + 1 - *index;
                }
                simplex.reverse();
            }
            simplices.reverse();
        }
        let tds = TdsBuilder::new(&vertices, &simplices).build()?;
        tds.validate()?;
        Ok(tds)
    }

    macro_rules! equality_dimensions {
        ($($dim:literal),+ $(,)?) => {
            pastey::paste! {
                $(
                    #[test]
                    fn [<equality_ignores_uuid_payload_and_storage_order_ $dim d>]() -> TestResult {
                        let original = adjacent_simplices::<$dim>(false, false)?;
                        let reranked = adjacent_simplices::<$dim>(true, false)?;
                        let reordered = adjacent_simplices::<$dim>(true, true)?;

                        assert_eq!(original, reranked);
                        assert_eq!(reranked, reordered);
                        assert_eq!(reordered, original);
                        Ok(())
                    }
                )+
            }
        };
    }

    equality_dimensions!(2, 3, 4, 5);

    #[test]
    fn equality_distinguishes_square_diagonals() -> TestResult {
        let vertices: [Vertex<(), 2>; 4] = [
            vertex!([0.0, 0.0])?,
            vertex!([1.0, 0.0])?,
            vertex!([0.0, 1.0])?,
            vertex!([1.0, 1.0])?,
        ];
        let left = TdsBuilder::new(&vertices, &[vec![0, 1, 2], vec![1, 2, 3]]).build()?;
        let right = TdsBuilder::new(&vertices, &[vec![0, 1, 3], vec![0, 2, 3]]).build()?;
        left.validate()?;
        right.validate()?;
        assert_ne!(left, right);
        Ok(())
    }

    #[test]
    fn equality_matches_coincident_vertices_by_their_incidence() -> TestResult {
        // Equal coordinates are allowed in distinct simplices. Reversing the two
        // origin vertices must not pair their different stars in insertion order.
        let mut vertices: [Vertex<(), 2>; 6] = [
            vertex!([0.0, 0.0])?,
            vertex!([1.0, 0.0])?,
            vertex!([0.0, 1.0])?,
            vertex!([0.0, 0.0])?,
            vertex!([-1.0, 0.0])?,
            vertex!([0.0, -1.0])?,
        ];
        let left = TdsBuilder::new(&vertices, &[vec![0, 1, 2], vec![3, 4, 5]]).build()?;
        vertices.swap(0, 3);
        let right = TdsBuilder::new(&vertices, &[vec![3, 1, 2], vec![0, 4, 5]]).build()?;
        left.validate()?;
        right.validate()?;
        assert_eq!(left, right);
        Ok(())
    }
}
