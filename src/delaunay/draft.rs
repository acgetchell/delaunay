//! Unpublished Level 5 proof state.

#![forbid(unsafe_code)]

use crate::core::collections::spatial_hash_grid::HashGridIndex;
use crate::core::operations::DelaunayInsertionState;
use crate::delaunay_model::{DelaunayTriangulation, EuclideanDelaunayReportDomain};
use crate::delaunayize::{
    DelaunayRepairStats, DelaunayizeError, DelaunayizeOutcome, DelaunayizeRefinementError,
    DelaunayizeResult,
};
use crate::geometry::kernel::Kernel;
use crate::refinement::RefinementError;
use crate::triangulation::Triangulation;
use crate::triangulation::rollback::TriangulationRollbackTransaction;
use crate::validation::{
    DelaunayLevelFiveCertificate, DelaunayTriangulationRefinementError,
    DelaunayTriangulationValidationError, certify_level_five_for_refinement,
};

/// Unpublished Level 5 draft containing an already proven Levels 1–4 owner.
///
/// A draft contains exactly the immediately lower proof-bearing owner needed
/// for promotion. It is distinct from a construction workspace: it never
/// contains partial connectivity or an unproven lower-layer owner. Its
/// consuming transition keeps the Level 5 check adjacent to construction of
/// the final [`DelaunayTriangulation`].
#[derive(Clone, Debug)]
pub(crate) struct DelaunayTriangulationDraft<K, U, V, const D: usize> {
    triangulation: Triangulation<K, U, V, D>,
    insertion_state: DelaunayInsertionState,
    spatial_index: Option<HashGridIndex<D>>,
    euclidean_report_domain: EuclideanDelaunayReportDomain,
}

/// Private type state proving that this exact draft passed Level 5.
struct CertifiedDelaunayTriangulationDraft<K, U, V, const D: usize> {
    draft: DelaunayTriangulationDraft<K, U, V, D>,
    _certificate: DelaunayLevelFiveCertificate<D>,
}

impl<K, U, V, const D: usize> CertifiedDelaunayTriangulationDraft<K, U, V, D> {
    /// Publishes the owner after the only constructors of this type establish
    /// fresh or retained Level 5 evidence for the draft's exact topology state.
    fn publish(self) -> DelaunayTriangulation<K, U, V, D> {
        DelaunayTriangulation {
            tri: self.draft.triangulation,
            insertion_state: self.draft.insertion_state,
            spatial_index: self.draft.spatial_index,
            euclidean_report_domain: self.draft.euclidean_report_domain,
        }
    }
}

impl<K, U, V, const D: usize> DelaunayTriangulationDraft<K, U, V, D> {
    /// Wraps a Levels 1–4 triangulation for Delaunay-specific certification.
    pub(crate) const fn from_triangulation(triangulation: Triangulation<K, U, V, D>) -> Self {
        Self {
            triangulation,
            insertion_state: DelaunayInsertionState::new(),
            spatial_index: None,
            euclidean_report_domain: EuclideanDelaunayReportDomain::Unproven,
        }
    }

    /// Retains construction-owned caches and provenance across final publication.
    pub(crate) const fn from_parts(
        triangulation: Triangulation<K, U, V, D>,
        insertion_state: DelaunayInsertionState,
        spatial_index: Option<HashGridIndex<D>>,
        euclidean_report_domain: EuclideanDelaunayReportDomain,
    ) -> Self {
        Self {
            triangulation,
            insertion_state,
            spatial_index,
            euclidean_report_domain,
        }
    }
}

impl<K, U, V, const D: usize> DelaunayTriangulationDraft<K, U, V, D>
where
    K: Kernel<D, Scalar = f64>,
{
    /// Promotes the proof-bearing Levels 1–4 owner by checking only Level 5.
    ///
    /// `Triangulation` already represents the cumulative Levels 1–4 proof.
    /// Revalidating those layers here would weaken the type into an unchecked
    /// data bag and duplicate work at every promotion boundary.
    pub(crate) fn try_into_delaunay(
        self,
    ) -> Result<DelaunayTriangulation<K, U, V, D>, DelaunayTriangulationRefinementError<K, U, V, D>>
    {
        self.try_into_delaunay_with_certificate(None)
    }

    /// Publishes using retained Level 5 evidence when it still matches exactly.
    ///
    /// Missing or stale evidence falls back to the ordinary checked transition,
    /// so this terminal cannot publish an owner from a detached generation token.
    pub(crate) fn try_into_delaunay_with_certificate(
        self,
        certificate: Option<&DelaunayLevelFiveCertificate<D>>,
    ) -> Result<DelaunayTriangulation<K, U, V, D>, DelaunayTriangulationRefinementError<K, U, V, D>>
    {
        let certificate = match Self::certificate_for(&self.triangulation, certificate.cloned()) {
            Ok(certificate) => certificate,
            Err(reason) => return Err(RefinementError::new(self.triangulation, reason)),
        };
        Ok(CertifiedDelaunayTriangulationDraft {
            draft: self,
            _certificate: certificate,
        }
        .publish())
    }

    /// Recheck Level 5 before committing if evidence is absent, stale, or from another owner.
    fn certificate_for(
        triangulation: &Triangulation<K, U, V, D>,
        certificate: Option<DelaunayLevelFiveCertificate<D>>,
    ) -> Result<DelaunayLevelFiveCertificate<D>, DelaunayTriangulationValidationError> {
        match certificate {
            Some(proof) if proof.applies_to(triangulation) => Ok(proof),
            _ => certify_level_five_for_refinement(triangulation),
        }
    }

    /// Keep the input recoverable until the exact repaired owner has Level 5 evidence.
    /// A foreign or stale certificate can require another fallible check.
    #[expect(
        clippy::result_large_err,
        reason = "recoverable Delaunayize failures preserve typed sources on a cold conversion error path"
    )]
    pub(crate) fn try_from_repair(
        mut triangulation: Triangulation<K, U, V, D>,
        repair: impl FnOnce(
            &mut TriangulationRollbackTransaction<'_, K, U, V, D>,
        ) -> Result<
            (DelaunayRepairStats, DelaunayLevelFiveCertificate<D>),
            DelaunayizeError,
        >,
    ) -> Result<DelaunayizeResult<K, U, V, D>, DelaunayizeRefinementError<K, U, V, D>> {
        let mut transaction = TriangulationRollbackTransaction::begin(&mut triangulation);
        let result = repair(&mut transaction).and_then(|(stats, certificate)| {
            Self::certificate_for(transaction.triangulation_mut(), Some(certificate))
                .map(|proof| (stats, proof))
                .map_err(|source| DelaunayizeError::FinalValidationFailed { source })
        });
        let (delaunay_repair, certificate) = match result {
            Ok(verified) => verified,
            Err(reason) => {
                transaction.rollback();
                return Err(RefinementError::new(triangulation, reason));
            }
        };
        transaction.commit();
        let certified = CertifiedDelaunayTriangulationDraft {
            draft: Self::from_triangulation(triangulation),
            _certificate: certificate,
        };
        Ok(DelaunayizeResult {
            triangulation: certified.publish(),
            outcome: DelaunayizeOutcome {
                delaunay_repair,
                used_fallback_rebuild: false,
            },
        })
    }
}

#[cfg(test)]
mod test_support {
    use super::*;
    use crate::core::tds::Tds;
    use crate::topology::traits::topological_space::GlobalTopology;
    use crate::triangulation::validation::{TopologyConstructionProvenance, TopologyGuarantee};

    impl<K, U, V, const D: usize> DelaunayTriangulationDraft<K, U, V, D> {
        /// Builds an intentionally unproven test draft from raw parts.
        pub(crate) const fn assemble_unchecked_for_test(
            tds: Tds<U, V, D>,
            kernel: K,
            topology_guarantee: TopologyGuarantee,
            global_topology: GlobalTopology<D>,
        ) -> Self {
            Self {
                triangulation: Triangulation {
                    kernel,
                    tds,
                    global_topology,
                    validation_policy: topology_guarantee.default_validation_policy(),
                    topology_guarantee,
                    topology_construction_provenance: TopologyConstructionProvenance::Unproven,
                },
                insertion_state: DelaunayInsertionState::new(),
                spatial_index: None,
                euclidean_report_domain: EuclideanDelaunayReportDomain::Unproven,
            }
        }

        /// Deliberately bypasses Level 5 promotion for validation and internal
        /// repair failure tests.
        pub(crate) fn into_unproven_delaunay_for_test(self) -> DelaunayTriangulation<K, U, V, D> {
            DelaunayTriangulation {
                tri: self.triangulation,
                insertion_state: self.insertion_state,
                spatial_index: self.spatial_index,
                euclidean_report_domain: self.euclidean_report_domain,
            }
        }

        /// Overrides report provenance for tests that exercise stale evidence.
        pub(crate) fn set_euclidean_report_domain_for_test(
            &mut self,
            euclidean_report_domain: EuclideanDelaunayReportDomain,
        ) {
            self.euclidean_report_domain = euclidean_report_domain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::DelaunayTriangulationBuilder;
    use crate::core::simplex::Simplex;
    use crate::vertex;

    #[test]
    fn foreign_level_five_certificate_cannot_publish_a_non_delaunay_draft() {
        let valid_vertices = [
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([1.0, 0.0]).unwrap(),
            vertex!([0.0, 1.0]).unwrap(),
        ];
        let valid_triangulation = DelaunayTriangulationBuilder::new(&valid_vertices)
            .build_triangulation()
            .unwrap();
        let foreign_certificate = certify_level_five_for_refinement(&valid_triangulation).unwrap();

        let invalid_vertices = [
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([4.0, 0.0]).unwrap(),
            vertex!([4.0, 2.0]).unwrap(),
            vertex!([1.0, 2.0]).unwrap(),
        ];
        let invalid_simplices = [vec![0, 1, 2], vec![0, 2, 3]];
        let invalid_triangulation = DelaunayTriangulationBuilder::try_from_vertices_and_simplices(
            &invalid_vertices,
            &invalid_simplices,
        )
        .unwrap()
        .build_triangulation()
        .unwrap();

        let failure = DelaunayTriangulationDraft::from_triangulation(invalid_triangulation)
            .try_into_delaunay_with_certificate(Some(&foreign_certificate))
            .unwrap_err();

        assert_eq!(failure.owner().number_of_vertices(), invalid_vertices.len());
        assert!(matches!(
            failure.reason(),
            DelaunayTriangulationValidationError::VerificationFailed { .. }
        ));
    }

    #[test]
    fn stale_level_five_certificate_falls_back_to_full_certification() {
        let vertices = [
            vertex!([0.0, 0.0]).unwrap(),
            vertex!([4.0, 0.0]).unwrap(),
            vertex!([4.0, 2.0]).unwrap(),
            vertex!([1.0, 2.0]).unwrap(),
        ];
        let mut triangulation = DelaunayTriangulationBuilder::new(&vertices)
            .build_triangulation()
            .unwrap();
        let certificate = certify_level_five_for_refinement(&triangulation).unwrap();
        let owner_id = triangulation.tds.topology_owner_id();
        let generation = triangulation.tds.generation();

        let vertex_keys: Vec<_> = vertices
            .iter()
            .map(|vertex| {
                triangulation
                    .tds
                    .vertex_key_from_uuid(&vertex.uuid())
                    .unwrap()
            })
            .collect();
        let simplex_keys: Vec<_> = triangulation.tds.simplex_keys().collect();
        triangulation
            .tds
            .remove_simplices_by_keys(&simplex_keys)
            .unwrap();
        for indices in [[0, 1, 2], [0, 2, 3]] {
            triangulation
                .tds
                .insert_simplex_with_mapping(
                    Simplex::try_new_with_data(
                        indices.map(|index| vertex_keys[index]).to_vec(),
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        triangulation.tds.assign_neighbors().unwrap();
        triangulation.tds.assign_incident_simplices().unwrap();

        assert_eq!(triangulation.tds.topology_owner_id(), owner_id);
        assert_ne!(triangulation.tds.generation(), generation);
        let failure = DelaunayTriangulationDraft::from_triangulation(triangulation)
            .try_into_delaunay_with_certificate(Some(&certificate))
            .unwrap_err();
        assert!(matches!(
            failure.reason(),
            DelaunayTriangulationValidationError::VerificationFailed { .. }
        ));
    }
}
