//! # Topology Editing Example
//!
//! This example demonstrates the **two-track API design** for working with
//! Delaunay triangulations in both 2D and 3D:
//!
//! 1. **Builder API** - High-level construction and maintenance
//! 2. **Pachner Move API** - Local topology editing via Pachner moves
//!
//! The example shows:
//! - Building triangulations with the Builder API
//! - Manual topology editing with the Pachner Move API (k=1, k=2, k=3 moves)
//! - The difference in Delaunay property preservation between the two APIs
//! - Dimension-specific flip operations (k=3 is only available in 3D+)
//!
//! ## Usage
//!
//! ```bash
//! cargo run --example topology_editing
//! ```

#![forbid(unsafe_code)]
#![expect(
    clippy::result_large_err,
    reason = "example preserves the crate's typed insertion and flip errors instead of erasing them"
)]

use delaunay::prelude::construction::{
    DelaunayTriangulationBuilder, DelaunayTriangulationConstructionError, vertex,
};
use delaunay::prelude::geometry::{
    AdaptiveKernel, CircumcenterError, Coordinate, CoordinateConversionError, Point, circumcenter,
};
use delaunay::prelude::insertion::InsertionError;
use delaunay::prelude::pachner::{
    EdgeKey, EdgeKeyError, FlipError, PachnerMove, PachnerMoves, PachnerProposal, TriangleHandle,
    TriangleHandleError, VertexKey,
};
use delaunay::prelude::tds::{SimplexKey, TdsError};
use delaunay::prelude::triangulation::{FacetIncidenceView, QueryError, Triangulation};
use delaunay::prelude::validation::{
    DelaunayTriangulationValidationError, DelaunayValidationError, InvariantError,
    TriangulationRealizationValidationError,
};
use la_stack::{LaError, Vector};
use std::array::from_fn;
use std::fmt;

type ExampleResult<T = ()> = Result<T, TopologyEditingExampleError>;
type Dt3 = Triangulation<AdaptiveKernel<f64>, (), (), 3>;

#[derive(Clone, Copy, Debug)]
enum Demo {
    K1In2d,
    K2In2d,
    K1In3d,
    K2In3d,
    K3In3d,
}

impl fmt::Display for Demo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::K1In2d => "2D k=1 demo",
            Self::K2In2d => "2D k=2 demo",
            Self::K1In3d => "3D k=1 demo",
            Self::K2In3d => "3D k=2 demo",
            Self::K3In3d => "3D k=3 demo",
        })
    }
}

#[derive(Debug, thiserror::Error)]
enum TopologyEditingExampleError {
    #[error("distance computation failed: {source}")]
    Distance {
        #[from]
        source: LaError,
    },
    #[error(transparent)]
    Construction(#[from] DelaunayTriangulationConstructionError),
    #[error(transparent)]
    Validation(#[from] DelaunayTriangulationValidationError),
    #[error(transparent)]
    Property(#[from] DelaunayValidationError),
    #[error(transparent)]
    Topology(#[from] InvariantError),
    #[error(transparent)]
    Realization(#[from] TriangulationRealizationValidationError),
    #[error(transparent)]
    Insertion(#[from] InsertionError),
    #[error(transparent)]
    Flip(#[from] FlipError),
    #[error(transparent)]
    Edge(#[from] EdgeKeyError),
    #[error(transparent)]
    Triangle(#[from] TriangleHandleError),
    #[error(transparent)]
    Query(#[from] QueryError),
    #[error(transparent)]
    Tds(#[from] TdsError),
    #[error(transparent)]
    Circumcenter(#[from] CircumcenterError),
    #[error(transparent)]
    CoordinateConversion(#[from] CoordinateConversionError),
    #[error("{demo} triangulation has no simplices")]
    EmptyTriangulation { demo: Demo },
    #[error("{demo} vertex key {vertex_key:?} was not found")]
    MissingVertex { demo: Demo, vertex_key: VertexKey },
    #[error("{demo} has no interior facet")]
    NoInteriorFacet { demo: Demo },
    #[error("{demo} has no roundtrip-capable k=2 facet")]
    NoRoundtripK2Facet { demo: Demo },
    #[error("{demo} has no flippable k=3 ridge")]
    NoFlippableRidge { demo: Demo },
    #[error("{demo} expected {expected} inserted-face vertices, got {actual}")]
    UnexpectedInsertedFaceVertices {
        demo: Demo,
        expected: usize,
        actual: usize,
    },
}

fn main() -> ExampleResult {
    println!("============================================================");
    println!("Topology Editing: Builder API vs Pachner Move API (2D and 3D)");
    println!("============================================================\n");

    // Part 1: 2D examples (k=1 and k=2 flips)
    demo_2d()?;

    println!("\n############################################################\n");

    // Part 2: 3D examples (k=1, k=2, and k=3 flips)
    demo_3d()?;

    println!("\n============================================================");
    println!("Example complete!");
    println!("============================================================");
    Ok(())
}

// ============================================================================
// 2D DEMONSTRATIONS
// ============================================================================

fn demo_2d() -> ExampleResult {
    println!("PART 1: 2D TRIANGULATION");
    println!("============================================================\n");

    builder_api_2d()?;
    println!("\n------------------------------------------------------------\n");
    pachner_2d_k1()?;
    println!("\n------------------------------------------------------------\n");
    pachner_2d_k2()?;
    Ok(())
}

/// Demonstrates the Builder API in 2D.
fn builder_api_2d() -> ExampleResult {
    println!("2D Builder API: Automatic Delaunay Preservation");
    println!("------------------------------------------------\n");

    // Build initial triangulation
    let vertices = vec![vertex![0.0, 0.0]?, vertex![4.0, 0.0]?, vertex![2.0, 3.0]?];

    let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    println!("Initial triangle:");
    print_stats_2d(dt.as_triangulation());
    dt.validate()?;
    println!("  ✓ Delaunay property verified\n");

    // Insert vertices using Builder API
    println!("Inserting 3 vertices using Builder API:");
    let new_vertices = vec![vertex![2.0, 1.0]?, vertex![1.0, 1.5]?, vertex![3.0, 1.5]?];

    for (i, v) in new_vertices.into_iter().enumerate() {
        dt.insert_vertex(v)?;
        println!(
            "  After insert {}: {} vertices, {} simplices",
            i + 1,
            dt.number_of_vertices(),
            dt.number_of_simplices()
        );
    }

    // Verify Delaunay property is maintained
    dt.validate()?;
    println!("\n✓ Builder API automatically maintained Delaunay property");
    Ok(())
}

/// Demonstrates k=1 flips (simplex split/merge) in 2D.
fn pachner_2d_k1() -> ExampleResult {
    println!("2D Pachner Move API: k=1 Moves (Simplex Split/Merge)");
    println!("------------------------------------------\n");

    let vertices = vec![vertex![0.0, 0.0]?, vertex![3.0, 0.0]?, vertex![1.5, 2.5]?];

    let mut dt = DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?;

    println!("Initial triangle:");
    print_stats_2d(&dt);

    // Apply k=1 flip (insert vertex into simplex)
    let (simplex_key, circumcenter_coords) = split_site(&dt, Demo::K1In2d)?;

    println!(
        "\nApplying k=1 flip (insert vertex at circumcenter [{:.2}, {:.2}]):",
        circumcenter_coords[0], circumcenter_coords[1]
    );

    let flip_info = dt
        .propose_pachner(PachnerMove::K1Insert {
            simplex_key,
            vertex: vertex!(circumcenter_coords)?,
        })?
        .attempt_on(&mut dt)?;

    println!("After k=1 forward:");
    print_stats_2d(&dt);
    println!("  Removed: {} simplices", flip_info.removed_simplices.len());
    println!("  Inserted: {} simplices", flip_info.new_simplices.len());
    println!("  New vertex: {:?}", flip_info.inserted_face_vertices);

    // Verify structural validity (always maintained)
    dt.validate_structure()?;
    println!("  ✓ Structural invariants preserved");

    // Apply inverse k=1 flip (remove vertex)
    println!("\nApplying k=1 inverse (remove vertex):");
    let vertex_to_remove = flip_info.inserted_face_vertices[0];
    let inverse_info = dt
        .propose_pachner(PachnerMove::K1Remove {
            vertex_key: vertex_to_remove,
        })?
        .attempt_on(&mut dt)?;
    assert!(!inverse_info.removed_simplices.is_empty());

    println!("After k=1 inverse:");
    print_stats_2d(&dt);

    // Verify we're back to original state
    dt.validate()?;
    println!("\n✓ k=1 move roundtrip successful (Pachner Move API)");
    Ok(())
}

/// Demonstrates k=2 flips (edge flip) in 2D.
fn pachner_2d_k2() -> ExampleResult {
    println!("2D Pachner Move API: k=2 Moves (Edge Flip)");
    println!("-----------------------------------\n");

    // Create a square with diagonal (2 triangles)
    let vertices = vec![
        vertex![0.0, 0.0]?,
        vertex![2.0, 0.0]?,
        vertex![2.0, 2.0]?,
        vertex![0.0, 2.0]?,
    ];

    let delaunay = DelaunayTriangulationBuilder::new(&vertices).build()?;
    delaunay.validate()?;
    let mut dt = delaunay.into_triangulation();

    println!("Initial square (2 triangles):");
    print_stats_2d(&dt);

    println!("  Initial Delaunay: ✓");

    // Find an interior edge to flip
    let [facet, _] = dt
        .facet_incidence_index()?
        .iter()
        .find_map(FacetIncidenceView::two_sided_handles)
        .ok_or(TopologyEditingExampleError::NoInteriorFacet { demo: Demo::K2In2d })?;

    println!("\nApplying k=2 flip (flipping diagonal edge):");
    let flip_info = dt
        .propose_pachner(PachnerMove::K2 { facet })?
        .attempt_on(&mut dt)?;

    println!("After k=2 forward:");
    print_stats_2d(&dt);
    println!("  Removed: {} simplices", flip_info.removed_simplices.len());
    println!("  Inserted: {} simplices", flip_info.new_simplices.len());

    // Check if Delaunay property changed
    let after_valid = dt.delaunay_violation_report(None)?.is_valid();
    println!(
        "  Delaunay after flip: {}",
        if after_valid { "✓" } else { "⚠️" }
    );

    if !after_valid {
        println!("  Note: Delaunay property changed (expected with Pachner Move API)");
    }

    // Note: k=2 inverse is only available in 3D+
    println!("\nNote: k=2 inverse flip (from edge star) is only available in 3D+");
    println!("      In 2D, k=2 flips are always reversible by another k=2 flip");

    println!("\n✓ k=2 move successful (Pachner Move API)");
    Ok(())
}

// ============================================================================
// 3D DEMONSTRATIONS
// ============================================================================

fn demo_3d() -> ExampleResult {
    println!("PART 2: 3D TRIANGULATION");
    println!("============================================================\n");

    builder_api_3d()?;
    println!("\n------------------------------------------------------------\n");
    pachner_3d_k1()?;
    println!("\n------------------------------------------------------------\n");
    pachner_3d_k2()?;
    println!("\n------------------------------------------------------------\n");
    pachner_3d_k3()?;
    Ok(())
}

/// Demonstrates the Builder API in 3D.
fn builder_api_3d() -> ExampleResult {
    println!("3D Builder API: Automatic Delaunay Preservation");
    println!("------------------------------------------------\n");

    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![2.0, 0.0, 0.0]?,
        vertex![1.0, 2.0, 0.0]?,
        vertex![1.0, 0.5, 1.5]?,
    ];

    let mut dt = DelaunayTriangulationBuilder::new(&vertices).build()?;

    println!("Initial tetrahedron:");
    print_stats_3d(dt.as_triangulation());
    dt.validate()?;
    println!("  ✓ Delaunay property verified\n");

    // Insert vertices using Builder API
    println!("Inserting 2 vertices using Builder API:");
    let new_vertices = vec![vertex![1.0, 0.5, 0.5]?, vertex![1.0, 0.9, 0.8]?];

    for (i, v) in new_vertices.into_iter().enumerate() {
        dt.insert_vertex(v)?;
        println!(
            "  After insert {}: {} vertices, {} simplices",
            i + 1,
            dt.number_of_vertices(),
            dt.number_of_simplices()
        );
    }

    dt.validate()?;
    println!("\n✓ Builder API automatically maintained Delaunay property");
    Ok(())
}

/// Demonstrates k=1 flips in 3D.
fn pachner_3d_k1() -> ExampleResult {
    println!("3D Pachner Move API: k=1 Moves (Simplex Split/Merge)");
    println!("------------------------------------------\n");

    let vertices = vec![
        vertex![0.0, 0.0, 0.0]?,
        vertex![2.0, 0.0, 0.0]?,
        vertex![1.0, 2.0, 0.0]?,
        vertex![1.0, 0.5, 1.5]?,
    ];

    let mut dt = DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?;

    println!("Initial tetrahedron:");
    print_stats_3d(&dt);

    // Apply k=1 flip
    let (simplex_key, circumcenter_coords) = split_site(&dt, Demo::K1In3d)?;

    println!(
        "\nApplying k=1 flip (split tetrahedron at circumcenter [{:.2}, {:.2}, {:.2}]):",
        circumcenter_coords[0], circumcenter_coords[1], circumcenter_coords[2]
    );
    let flip_info = dt
        .propose_pachner(PachnerMove::K1Insert {
            simplex_key,
            vertex: vertex!(circumcenter_coords)?,
        })?
        .attempt_on(&mut dt)?;

    println!("After k=1 forward:");
    print_stats_3d(&dt);
    println!(
        "  1 tetrahedron → {} tetrahedra",
        flip_info.new_simplices.len()
    );

    // Apply inverse
    println!("\nApplying k=1 inverse:");
    let vertex_to_remove = flip_info.inserted_face_vertices[0];
    let inverse_info = dt
        .propose_pachner(PachnerMove::K1Remove {
            vertex_key: vertex_to_remove,
        })?
        .attempt_on(&mut dt)?;
    assert!(!inverse_info.removed_simplices.is_empty());

    println!("After k=1 inverse:");
    print_stats_3d(&dt);

    println!("\n✓ k=1 flip roundtrip successful in 3D");
    Ok(())
}

/// Demonstrates k=2 flips (facet flip) in 3D.
fn pachner_3d_k2() -> ExampleResult {
    println!("3D Pachner Move API: k=2 Moves (Facet Flip: 2↔3)");
    println!("-----------------------------------------\n");

    println!("Note: k=2 flips in 3D replace 2 tetrahedra with 3 (and vice versa)");
    println!("      This demonstrates the inverse flip operation available in 3D+\n");

    let mut dt = build_stable_pachner_dt_3d()?;

    println!("Stable 3D fixture:");
    print_stats_3d(&dt);

    let proposal = find_roundtrip_k2(&dt)?
        .ok_or(TopologyEditingExampleError::NoRoundtripK2Facet { demo: Demo::K2In3d })?;
    let flip_info = proposal.attempt_on(&mut dt)?;
    println!("\nApplied k=2 flip:");
    print_stats_3d(&dt);
    println!("  Removed: {} simplices", flip_info.removed_simplices.len());
    println!("  Inserted: {} simplices", flip_info.new_simplices.len());

    println!("\nApplying k=2 inverse:");
    let edge = inserted_edge_3d(&dt, &flip_info.inserted_face_vertices, Demo::K2In3d)?;
    let inverse_info = dt
        .propose_pachner(PachnerMove::K2Inverse { edge })?
        .attempt_on(&mut dt)?;
    assert!(!inverse_info.removed_simplices.is_empty());
    dt.validate()?;
    println!("After k=2 inverse:");
    print_stats_3d(&dt);
    println!("\n✓ k=2 flip roundtrip successful in 3D");

    Ok(())
}

/// Demonstrates k=3 flips (ridge flip) in 3D.
fn pachner_3d_k3() -> ExampleResult {
    println!("3D Pachner Move API: k=3 Moves (Ridge Flip: 3↔2)");
    println!("-----------------------------------------\n");
    println!("Note: k=3 flips are only available in 3D and higher dimensions\n");

    println!("k=3 flips replace 3 tetrahedra around a ridge (edge) with");
    println!("2 tetrahedra around a triangle (and vice versa).\n");

    println!("This operation has strict geometric requirements, so the example");
    println!("searches a stable fixture for an accepted ridge before mutating:");
    println!("  - The ridge must be surrounded by exactly 3 tetrahedra");
    println!("  - The resulting configuration must not be degenerate");
    println!("  - The flip must preserve manifold topology\n");

    println!("Building a stable 3D fixture...");
    let mut dt = build_stable_pachner_dt_3d()?;
    print_stats_3d(&dt);

    let proposal = find_flippable_k3(&dt)?
        .ok_or(TopologyEditingExampleError::NoFlippableRidge { demo: Demo::K3In3d })?;
    let flip_info = proposal.attempt_on(&mut dt)?;
    dt.validate_realization()?;
    let triangle = inserted_triangle(&flip_info.inserted_face_vertices, Demo::K3In3d)?;

    println!("\n✓ k=3 flip succeeded:");
    print_stats_3d(&dt);
    println!("  Removed: {} simplices", flip_info.removed_simplices.len());
    println!("  Inserted: {} simplices", flip_info.new_simplices.len());
    println!("  Inserted triangle: {triangle:?}");
    println!("  To reverse this 3D move, use K2 on the shared triangular facet.");
    println!("\n✓ k=3 move API demonstrated (Pachner Move API - 3D+ only)");
    Ok(())
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

fn print_stats_2d<K>(dt: &Triangulation<K, (), (), 2>) {
    println!(
        "  Vertices: {}, Triangles: {}",
        dt.number_of_vertices(),
        dt.number_of_simplices()
    );
}

fn print_stats_3d<K>(dt: &Triangulation<K, (), (), 3>) {
    println!(
        "  Vertices: {}, Tetrahedra: {}",
        dt.number_of_vertices(),
        dt.number_of_simplices()
    );
}

/// Builds the stable 3D local-edit fixture used by the successful k=2/k=3 demos.
fn build_stable_pachner_dt_3d() -> ExampleResult<Dt3> {
    let vertices = [
        vertex![0.0, 0.0, 0.0]?,
        vertex![1.0, 0.0, 0.0]?,
        vertex![0.0, 1.0, 0.0]?,
        vertex![0.0, 0.0, 1.0]?,
        vertex![0.20, 0.20, 0.20]?,
        vertex![0.75, 0.15, 0.30]?,
        vertex![0.20, 0.70, 0.35]?,
        vertex![0.30, 0.25, 0.80]?,
        vertex![0.65, 0.60, 0.55]?,
    ];
    Ok(DelaunayTriangulationBuilder::new(&vertices).build_triangulation()?)
}

/// Both split demos use the first simplex and show its circumcenter distances.
fn split_site<K, const D: usize>(
    dt: &Triangulation<K, (), (), D>,
    demo: Demo,
) -> ExampleResult<(SimplexKey, [f64; D])> {
    let (key, simplex) = dt
        .simplices()
        .next()
        .ok_or(TopologyEditingExampleError::EmptyTriangulation { demo })?;
    let points = simplex
        .vertices()
        .iter()
        .map(|&vertex_key| {
            dt.vertex(vertex_key)
                .map(|vertex| *vertex.point())
                .ok_or(TopologyEditingExampleError::MissingVertex { demo, vertex_key })
        })
        .collect::<Result<Vec<Point<D>>, _>>()?;
    let center = circumcenter(&points)?.to_array();
    let distances = points
        .iter()
        .map(|point| {
            let delta: [f64; D] = from_fn(|i| point.coords()[i] - center[i]);
            Vector::try_new(delta)?.norm()
        })
        .collect::<Result<Vec<_>, _>>()?;
    println!("  Circumcenter distances to vertices: {distances:?}");
    Ok((key, center))
}

/// Keep the original proposal while trying both directions on a detached owner.
fn find_roundtrip_k2(dt: &Dt3) -> ExampleResult<Option<PachnerProposal<(), 3>>> {
    let index = dt.facet_incidence_index()?;
    for [facet, _] in index
        .iter()
        .filter_map(FacetIncidenceView::two_sided_handles)
    {
        let request = PachnerMove::K2 { facet };
        let Ok(proposal) = dt.propose_pachner(request) else {
            continue;
        };
        // The clone has its own identity and must issue its own proposal.
        let mut trial = dt.clone();
        let forward = trial.propose_pachner(request)?;
        let Ok(info) = forward.attempt_on(&mut trial) else {
            continue;
        };
        let edge = inserted_edge_3d(&trial, &info.inserted_face_vertices, Demo::K2In3d)?;
        let Ok(inverse) = trial.propose_pachner(PachnerMove::K2Inverse { edge }) else {
            continue;
        };
        if inverse.attempt_on(&mut trial).is_ok() {
            trial.validate_realization()?;
            return Ok(Some(proposal));
        }
    }
    Ok(None)
}

/// Select a feasible ridge without mutating or cloning the triangulation.
fn find_flippable_k3(dt: &Dt3) -> ExampleResult<Option<PachnerProposal<(), 3>>> {
    for ridge in dt.ridge_handles() {
        let request = PachnerMove::K3 { ridge: ridge? };
        if let Ok(proposal) = dt.propose_pachner(request) {
            return Ok(Some(proposal));
        }
    }
    Ok(None)
}

/// Parses the inserted face of a k=2 move into the edge expected by its inverse.
fn inserted_edge_3d(dt: &Dt3, vertices: &[VertexKey], demo: Demo) -> ExampleResult<EdgeKey<3>> {
    let [a, b] = vertices else {
        return Err(
            TopologyEditingExampleError::UnexpectedInsertedFaceVertices {
                demo,
                expected: 2,
                actual: vertices.len(),
            },
        );
    };
    Ok(dt.edge_key(*a, *b)?)
}

/// Parses the triangle shared by the two new tetrahedra.
fn inserted_triangle(vertices: &[VertexKey], demo: Demo) -> ExampleResult<TriangleHandle> {
    let [a, b, c] = vertices else {
        return Err(
            TopologyEditingExampleError::UnexpectedInsertedFaceVertices {
                demo,
                expected: 3,
                actual: vertices.len(),
            },
        );
    };
    Ok(TriangleHandle::try_new(*a, *b, *c)?)
}
