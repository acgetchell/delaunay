//! Internal behavior models for [`GlobalTopology`] metadata.
//!
//! Public APIs continue to expose [`GlobalTopology`] as runtime metadata. This module provides
//! behavior models used by core triangulation/build paths to avoid ad-hoc topology branching.
//!
//! # Overview
//!
//! The [`GlobalTopologyModel`] trait abstracts topology-specific behavior for coordinate
//! canonicalization and orientation predicate lifting. Concrete implementations include:
//!
//! - [`EuclideanModel`]: Identity operations (no wrapping or lifting)
//! - [`ToroidalModel`]: Domain wrapping and lattice-offset lifting for periodic boundaries
//! - [`SphericalModel`]: Unit-sphere projection for finite nonzero
//!   `GlobalTopology` coordinate arrays
//! - [`HyperbolicModel`]: Scaffold for future hyperbolic projection
//!
//! The [`GlobalTopologyModelAdapter`] enum provides dynamic dispatch over these models and is
//! obtained via [`GlobalTopology::model()`].
//!

#![forbid(unsafe_code)]

use crate::geometry::periodic::wrap_coordinate;
use crate::topology::{
    spaces::spherical::normalize_unit_sphere_coordinates,
    traits::topological_space::{
        GlobalTopology, TopologyKind, ToroidalConstructionMode, ToroidalDomain, ToroidalDomainError,
    },
};
use thiserror::Error;

/// Errors emitted by topology model behavior calls.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum GlobalTopologyModelError {
    /// A toroidal period is invalid (must be finite and strictly positive).
    #[error("Invalid toroidal period {period:?} on axis {axis}; expected finite value > 0")]
    InvalidToroidalPeriod {
        /// Axis index containing the invalid period.
        axis: usize,
        /// Invalid period value.
        period: f64,
    },

    /// A coordinate is non-finite and cannot be canonicalized.
    #[error("Non-finite coordinate encountered while processing axis {axis}: {value:?}")]
    NonFiniteCoordinate {
        /// Axis index where non-finite coordinate was encountered.
        axis: usize,
        /// Non-finite coordinate value.
        value: f64,
    },

    /// A spherical point is zero length, so fallible canonicalization cannot
    /// project it onto the unit sphere.
    ///
    /// The rejected coordinate array is left unchanged by spherical
    /// canonicalization.
    #[error("Cannot canonicalize zero-length spherical point onto the unit sphere")]
    ZeroSphericalPointNorm,

    /// Periodic offsets were requested for a non-periodic topology model.
    #[error("Periodic offsets are unsupported for {kind:?} topology")]
    PeriodicOffsetsUnsupported {
        /// Topology kind that rejected periodic offsets.
        kind: TopologyKind,
    },
}

impl From<ToroidalDomainError> for GlobalTopologyModelError {
    fn from(value: ToroidalDomainError) -> Self {
        match value {
            ToroidalDomainError::InvalidPeriod { axis, period } => {
                Self::InvalidToroidalPeriod { axis, period }
            }
        }
    }
}

/// Reject non-finite topology-model coordinates with axis-specific diagnostics.
///
/// This keeps fallible model APIs aligned with the public
/// [`GlobalTopologyModelError::NonFiniteCoordinate`] contract before topology
/// implementations canonicalize points or lift them for orientation predicates.
fn validate_finite_coordinates<const D: usize>(
    coords: &[f64; D],
) -> Result<(), GlobalTopologyModelError> {
    for (axis, coord) in coords.iter().copied().enumerate() {
        if !coord.is_finite() {
            return Err(GlobalTopologyModelError::NonFiniteCoordinate { axis, value: coord });
        }
    }
    Ok(())
}

/// Dimension-generic topology behavior over `f64` coordinates used by core triangulation code.
pub(crate) trait GlobalTopologyModel<const D: usize> {
    /// Returns the topology kind represented by this model.
    fn kind(&self) -> TopologyKind;

    /// Returns whether this topology allows boundary facets.
    fn allows_boundary(&self) -> bool;

    /// Validates model configuration.
    ///
    /// Defaults to no-op for models without runtime parameters.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid runtime configuration.
    fn validate_configuration(&self) -> Result<(), GlobalTopologyModelError> {
        Ok(())
    }

    /// Canonicalizes coordinates according to topology constraints.
    ///
    /// The built-in toroidal model validates all coordinates before modifying
    /// the array, leaving rejected inputs unchanged.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`GlobalTopologyModelError::InvalidToroidalPeriod`] when toroidal
    ///   domain periods are invalid.
    /// - [`GlobalTopologyModelError::NonFiniteCoordinate`] when a coordinate is
    ///   `NaN` or infinite.
    /// - [`GlobalTopologyModelError::ZeroSphericalPointNorm`] when spherical
    ///   canonicalization receives the zero vector.
    fn canonicalize_point_in_place(
        &self,
        coords: &mut [f64; D],
    ) -> Result<(), GlobalTopologyModelError>;

    /// Lifts coordinates for orientation predicates.
    ///
    /// For periodic models, `periodic_offset` applies lattice translation; for
    /// non-periodic models, passing an offset is an error.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`GlobalTopologyModelError::PeriodicOffsetsUnsupported`] when offsets
    ///   are supplied for non-periodic models.
    /// - [`GlobalTopologyModelError::InvalidToroidalPeriod`] when toroidal
    ///   domain periods are invalid.
    /// - [`GlobalTopologyModelError::NonFiniteCoordinate`] when an input or
    ///   lifted coordinate is `NaN` or infinite.
    fn lift_for_orientation(
        &self,
        coords: [f64; D],
        periodic_offset: Option<[i8; D]>,
    ) -> Result<[f64; D], GlobalTopologyModelError>;

    /// Returns the validated periodic [`ToroidalDomain`] when relevant.
    ///
    /// For periodic topologies (e.g., toroidal), this returns the fundamental
    /// domain by value. For non-periodic topologies, returns `None`.
    fn periodic_domain(&self) -> Option<ToroidalDomain<D>> {
        None
    }

    /// Indicates whether this topology has an affine chart suitable for Level 4
    /// realized-geometry validation.
    ///
    /// Euclidean topology validates directly in its ambient chart. Toroidal
    /// topology validates in its periodic covering-space charts. Curved models
    /// return `false` until they provide model-specific chart validators.
    fn supports_affine_chart_realization_validation(&self) -> bool {
        false
    }

    /// Indicates whether periodic facet/signature behavior is available.
    ///
    /// Returns `true` for periodic topologies that support lattice-offset tracking on simplices.
    /// This is used internally by the triangulation to determine whether periodic vertex offsets
    /// should be stored and processed.
    fn supports_periodic_facet_signatures(&self) -> bool {
        false
    }

    /// Indicates whether periodic offsets are supported for orientation lifting.
    ///
    /// This is checked when validating/using per-vertex periodic offsets while preparing
    /// points for orientation predicates.
    ///
    /// By default this mirrors [`supports_periodic_facet_signatures`](Self::supports_periodic_facet_signatures)
    /// to preserve current behavior.
    fn supports_periodic_orientation_offsets(&self) -> bool {
        self.supports_periodic_facet_signatures()
    }
}

/// Euclidean behavior model (identity canonicalization/lifting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EuclideanModel;

impl<const D: usize> GlobalTopologyModel<D> for EuclideanModel {
    fn kind(&self) -> TopologyKind {
        TopologyKind::Euclidean
    }

    fn allows_boundary(&self) -> bool {
        true
    }

    fn canonicalize_point_in_place(
        &self,
        coords: &mut [f64; D],
    ) -> Result<(), GlobalTopologyModelError> {
        validate_finite_coordinates(coords)
    }

    fn lift_for_orientation(
        &self,
        coords: [f64; D],
        periodic_offset: Option<[i8; D]>,
    ) -> Result<[f64; D], GlobalTopologyModelError> {
        if periodic_offset.is_some() {
            return Err(GlobalTopologyModelError::PeriodicOffsetsUnsupported {
                kind: TopologyKind::Euclidean,
            });
        }
        validate_finite_coordinates(&coords)?;
        Ok(coords)
    }

    fn supports_affine_chart_realization_validation(&self) -> bool {
        true
    }
}

/// Toroidal behavior model for domain wrapping and lattice-offset lifting.
///
/// This crate-internal model is the behavior side of
/// [`GlobalTopology::Toroidal`]:
/// public metadata stores a validated domain and construction mode, while this
/// type applies those invariants to coordinate canonicalization and periodic
/// orientation lifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ToroidalModel<const D: usize> {
    /// Validated fundamental-domain periods.
    pub domain: ToroidalDomain<D>,
    /// Construction mode controlling whether periodic offsets are meaningful.
    pub mode: ToroidalConstructionMode,
}

impl<const D: usize> ToroidalModel<D> {
    /// Creates a toroidal model from an already-validated domain.
    ///
    /// This constructor is infallible because [`ToroidalDomain`] already proves
    /// every period is finite and strictly positive.
    #[must_use]
    pub(crate) const fn new(domain: ToroidalDomain<D>, mode: ToroidalConstructionMode) -> Self {
        Self { domain, mode }
    }
}

impl<const D: usize> GlobalTopologyModel<D> for ToroidalModel<D> {
    fn kind(&self) -> TopologyKind {
        TopologyKind::Toroidal
    }

    fn allows_boundary(&self) -> bool {
        false
    }

    fn canonicalize_point_in_place(
        &self,
        coords: &mut [f64; D],
    ) -> Result<(), GlobalTopologyModelError> {
        validate_finite_coordinates(coords)?;
        for (axis, coord_ref) in coords.iter_mut().enumerate() {
            let period = self.domain.periods()[axis];
            *coord_ref = wrap_coordinate(*coord_ref, period);
        }
        Ok(())
    }

    fn lift_for_orientation(
        &self,
        mut coords: [f64; D],
        periodic_offset: Option<[i8; D]>,
    ) -> Result<[f64; D], GlobalTopologyModelError> {
        validate_finite_coordinates(&coords)?;

        // Explicit topology metadata accepts optional periodic offsets but does
        // not apply them. This differs from `EuclideanModel`, which treats any
        // provided periodic offset as unsupported and returns an error.
        if !self.supports_periodic_orientation_offsets() {
            return Ok(coords);
        }
        let Some(offset) = periodic_offset else {
            return Ok(coords);
        };

        for axis in 0..D {
            let period = self.domain.periods()[axis];
            let lifted = f64::from(offset[axis]).mul_add(period, coords[axis]);
            if !lifted.is_finite() {
                return Err(GlobalTopologyModelError::NonFiniteCoordinate {
                    axis,
                    value: lifted,
                });
            }
            coords[axis] = lifted;
        }
        Ok(coords)
    }

    fn periodic_domain(&self) -> Option<ToroidalDomain<D>> {
        Some(self.domain)
    }

    fn supports_affine_chart_realization_validation(&self) -> bool {
        true
    }

    fn supports_periodic_facet_signatures(&self) -> bool {
        matches!(self.mode, ToroidalConstructionMode::PeriodicImagePoint)
    }

    fn supports_periodic_orientation_offsets(&self) -> bool {
        self.supports_periodic_facet_signatures()
    }
}

/// Spherical behavior model for [`GlobalTopology`] metadata.
///
/// This model backs [`GlobalTopology::Spherical`] canonicalization by projecting
/// finite nonzero coordinate arrays onto the unit sphere. It is metadata/model
/// plumbing for the existing `GlobalTopologyModel<D>` trait, where `D` is the
/// coordinate-array length accepted by the trait methods. Spherical Delaunay
/// construction uses
/// [`crate::topology::spaces::spherical::SphericalPoint`] and
/// [`crate::topology::spaces::spherical::SphericalMetric`] instead, where `D`
/// is the intrinsic dimension of `S^D` and coordinates live in `R^(D+1)`.
///
/// Non-finite coordinates and zero-length vectors are reported as typed
/// [`GlobalTopologyModelError`] values instead of producing `NaN` coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SphericalModel;

impl<const D: usize> GlobalTopologyModel<D> for SphericalModel {
    fn kind(&self) -> TopologyKind {
        TopologyKind::Spherical
    }

    fn allows_boundary(&self) -> bool {
        false
    }

    fn canonicalize_point_in_place(
        &self,
        coords: &mut [f64; D],
    ) -> Result<(), GlobalTopologyModelError> {
        validate_finite_coordinates(coords)?;

        if normalize_unit_sphere_coordinates(coords) {
            Ok(())
        } else {
            Err(GlobalTopologyModelError::ZeroSphericalPointNorm)
        }
    }

    fn lift_for_orientation(
        &self,
        coords: [f64; D],
        periodic_offset: Option<[i8; D]>,
    ) -> Result<[f64; D], GlobalTopologyModelError> {
        if periodic_offset.is_some() {
            return Err(GlobalTopologyModelError::PeriodicOffsetsUnsupported {
                kind: TopologyKind::Spherical,
            });
        }
        validate_finite_coordinates(&coords)?;
        Ok(coords)
    }
}

/// Hyperbolic behavior model scaffold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HyperbolicModel;

impl<const D: usize> GlobalTopologyModel<D> for HyperbolicModel {
    fn kind(&self) -> TopologyKind {
        TopologyKind::Hyperbolic
    }

    fn allows_boundary(&self) -> bool {
        false
    }

    fn canonicalize_point_in_place(
        &self,
        coords: &mut [f64; D],
    ) -> Result<(), GlobalTopologyModelError> {
        validate_finite_coordinates(coords)
    }

    fn lift_for_orientation(
        &self,
        coords: [f64; D],
        periodic_offset: Option<[i8; D]>,
    ) -> Result<[f64; D], GlobalTopologyModelError> {
        if periodic_offset.is_some() {
            return Err(GlobalTopologyModelError::PeriodicOffsetsUnsupported {
                kind: TopologyKind::Hyperbolic,
            });
        }
        validate_finite_coordinates(&coords)?;
        Ok(coords)
    }
}

/// Internal adapter from public [`GlobalTopology`] metadata to concrete behavior models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GlobalTopologyModelAdapter<const D: usize> {
    /// Euclidean behavior.
    Euclidean(EuclideanModel),
    /// Toroidal behavior.
    Toroidal(ToroidalModel<D>),
    /// Spherical behavior.
    Spherical(SphericalModel),
    /// Hyperbolic behavior.
    Hyperbolic(HyperbolicModel),
}

impl<const D: usize> GlobalTopologyModelAdapter<D> {
    /// Builds a behavior adapter from public topology metadata.
    ///
    /// This constructor is used internally by [`GlobalTopology::model()`] to convert public
    /// topology metadata into an internal behavior model.
    #[must_use]
    pub(crate) const fn from_global_topology(topology: GlobalTopology<D>) -> Self {
        match topology {
            GlobalTopology::Euclidean => Self::Euclidean(EuclideanModel),
            GlobalTopology::Toroidal { domain, mode } => {
                Self::Toroidal(ToroidalModel::new(domain, mode))
            }
            GlobalTopology::Spherical => Self::Spherical(SphericalModel),
            GlobalTopology::Hyperbolic => Self::Hyperbolic(HyperbolicModel),
        }
    }
}

impl<const D: usize> From<GlobalTopology<D>> for GlobalTopologyModelAdapter<D> {
    fn from(value: GlobalTopology<D>) -> Self {
        Self::from_global_topology(value)
    }
}

impl<const D: usize> GlobalTopology<D> {
    /// Returns the internal behavior adapter corresponding to this metadata.
    ///
    /// This method converts the public [`GlobalTopology`] metadata into an internal behavior model
    /// that implements the `GlobalTopologyModel` trait. The returned adapter can be used internally
    /// to perform topology-specific operations like coordinate canonicalization and orientation lifting.
    #[must_use]
    pub(crate) const fn model(self) -> GlobalTopologyModelAdapter<D> {
        GlobalTopologyModelAdapter::from_global_topology(self)
    }
}

impl<const D: usize> GlobalTopologyModel<D> for GlobalTopologyModelAdapter<D> {
    fn kind(&self) -> TopologyKind {
        match self {
            Self::Euclidean(model) => GlobalTopologyModel::<D>::kind(model),
            Self::Toroidal(model) => GlobalTopologyModel::<D>::kind(model),
            Self::Spherical(model) => GlobalTopologyModel::<D>::kind(model),
            Self::Hyperbolic(model) => GlobalTopologyModel::<D>::kind(model),
        }
    }

    fn allows_boundary(&self) -> bool {
        match self {
            Self::Euclidean(model) => GlobalTopologyModel::<D>::allows_boundary(model),
            Self::Toroidal(model) => GlobalTopologyModel::<D>::allows_boundary(model),
            Self::Spherical(model) => GlobalTopologyModel::<D>::allows_boundary(model),
            Self::Hyperbolic(model) => GlobalTopologyModel::<D>::allows_boundary(model),
        }
    }

    fn validate_configuration(&self) -> Result<(), GlobalTopologyModelError> {
        match self {
            Self::Euclidean(model) => GlobalTopologyModel::<D>::validate_configuration(model),
            Self::Toroidal(model) => GlobalTopologyModel::<D>::validate_configuration(model),
            Self::Spherical(model) => GlobalTopologyModel::<D>::validate_configuration(model),
            Self::Hyperbolic(model) => GlobalTopologyModel::<D>::validate_configuration(model),
        }
    }

    fn canonicalize_point_in_place(
        &self,
        coords: &mut [f64; D],
    ) -> Result<(), GlobalTopologyModelError> {
        match self {
            Self::Euclidean(model) => {
                GlobalTopologyModel::<D>::canonicalize_point_in_place(model, coords)
            }
            Self::Toroidal(model) => {
                GlobalTopologyModel::<D>::canonicalize_point_in_place(model, coords)
            }
            Self::Spherical(model) => {
                GlobalTopologyModel::<D>::canonicalize_point_in_place(model, coords)
            }
            Self::Hyperbolic(model) => {
                GlobalTopologyModel::<D>::canonicalize_point_in_place(model, coords)
            }
        }
    }

    fn lift_for_orientation(
        &self,
        coords: [f64; D],
        periodic_offset: Option<[i8; D]>,
    ) -> Result<[f64; D], GlobalTopologyModelError> {
        match self {
            Self::Euclidean(model) => {
                GlobalTopologyModel::<D>::lift_for_orientation(model, coords, periodic_offset)
            }
            Self::Toroidal(model) => {
                GlobalTopologyModel::<D>::lift_for_orientation(model, coords, periodic_offset)
            }
            Self::Spherical(model) => {
                GlobalTopologyModel::<D>::lift_for_orientation(model, coords, periodic_offset)
            }
            Self::Hyperbolic(model) => {
                GlobalTopologyModel::<D>::lift_for_orientation(model, coords, periodic_offset)
            }
        }
    }

    fn periodic_domain(&self) -> Option<ToroidalDomain<D>> {
        match self {
            Self::Euclidean(model) => GlobalTopologyModel::<D>::periodic_domain(model),
            Self::Toroidal(model) => GlobalTopologyModel::<D>::periodic_domain(model),
            Self::Spherical(model) => GlobalTopologyModel::<D>::periodic_domain(model),
            Self::Hyperbolic(model) => GlobalTopologyModel::<D>::periodic_domain(model),
        }
    }

    fn supports_periodic_facet_signatures(&self) -> bool {
        match self {
            Self::Euclidean(model) => {
                GlobalTopologyModel::<D>::supports_periodic_facet_signatures(model)
            }
            Self::Toroidal(model) => {
                GlobalTopologyModel::<D>::supports_periodic_facet_signatures(model)
            }
            Self::Spherical(model) => {
                GlobalTopologyModel::<D>::supports_periodic_facet_signatures(model)
            }
            Self::Hyperbolic(model) => {
                GlobalTopologyModel::<D>::supports_periodic_facet_signatures(model)
            }
        }
    }

    fn supports_periodic_orientation_offsets(&self) -> bool {
        match self {
            Self::Euclidean(model) => {
                GlobalTopologyModel::<D>::supports_periodic_orientation_offsets(model)
            }
            Self::Toroidal(model) => {
                GlobalTopologyModel::<D>::supports_periodic_orientation_offsets(model)
            }
            Self::Spherical(model) => {
                GlobalTopologyModel::<D>::supports_periodic_orientation_offsets(model)
            }
            Self::Hyperbolic(model) => {
                GlobalTopologyModel::<D>::supports_periodic_orientation_offsets(model)
            }
        }
    }

    fn supports_affine_chart_realization_validation(&self) -> bool {
        match self {
            Self::Euclidean(model) => {
                GlobalTopologyModel::<D>::supports_affine_chart_realization_validation(model)
            }
            Self::Toroidal(model) => {
                GlobalTopologyModel::<D>::supports_affine_chart_realization_validation(model)
            }
            Self::Spherical(model) => {
                GlobalTopologyModel::<D>::supports_affine_chart_realization_validation(model)
            }
            Self::Hyperbolic(model) => {
                GlobalTopologyModel::<D>::supports_affine_chart_realization_validation(model)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{assert_matches, f64::consts::FRAC_1_SQRT_2};

    use approx::assert_relative_eq;

    use super::*;

    fn toroidal_model<const D: usize>(
        domain: [f64; D],
        mode: ToroidalConstructionMode,
    ) -> ToroidalModel<D> {
        ToroidalModel::new(ToroidalDomain::try_new(domain).unwrap(), mode)
    }

    fn squared_norm(coords: &[f64]) -> f64 {
        coords
            .iter()
            .fold(0.0, |acc, &coord| coord.mul_add(coord, acc))
    }

    fn assert_unit_norm(coords: &[f64]) {
        assert_relative_eq!(squared_norm(coords), 1.0, epsilon = 1e-12);
    }

    #[test]
    fn model_adapter_dispatch_matches_global_topology_metadata() {
        let euclidean = GlobalTopology::<3>::Euclidean.model();
        assert_eq!(euclidean.kind(), TopologyKind::Euclidean);
        assert!(euclidean.allows_boundary());

        let toroidal = GlobalTopology::<2>::Toroidal {
            domain: ToroidalDomain::try_new([2.0, 3.0]).unwrap(),
            mode: ToroidalConstructionMode::PeriodicImagePoint,
        }
        .model();
        assert_eq!(toroidal.kind(), TopologyKind::Toroidal);
        assert!(!toroidal.allows_boundary());
    }

    #[test]
    fn toroidal_model_canonicalization_wraps_coordinates_into_domain() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let mut coords = [2.5_f64, -1.0_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 0.5);
        assert_relative_eq!(coords[1], 2.0);
    }

    #[test]
    fn identity_charts_reject_nonfinite_coordinates() {
        for model in [
            GlobalTopology::<2>::Euclidean.model(),
            GlobalTopology::Hyperbolic.model(),
        ] {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut coords = [0.0, value];
                for result in [
                    model.canonicalize_point_in_place(&mut coords),
                    model.lift_for_orientation(coords, None).map(|_| ()),
                ] {
                    assert!(matches!(
                        result,
                        Err(GlobalTopologyModelError::NonFiniteCoordinate { axis: 1, .. })
                    ));
                }
            }
        }
    }

    #[test]
    fn toroidal_model_canonicalization_rejects_non_finite_coordinates() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let mut coords = [f64::INFINITY, 1.0_f64];
        let err = model.canonicalize_point_in_place(&mut coords).unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, value }
                if value.is_infinite() && value.is_sign_positive()
        );
    }

    #[test]
    fn toroidal_model_canonicalization_rejects_nan_coordinates() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let mut coords = [f64::NAN, 1.0_f64];
        let err = model.canonicalize_point_in_place(&mut coords).unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, value }
                if value.is_nan()
        );
    }

    #[test]
    fn toroidal_model_lift_applies_lattice_offset() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let lifted = model
            .lift_for_orientation([0.5_f64, 0.25_f64], Some([1, -1]))
            .unwrap();
        assert_relative_eq!(lifted[0], 2.5);
        assert_relative_eq!(lifted[1], -2.75);
    }

    #[test]
    fn toroidal_model_lift_rejects_non_finite_coordinates() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let err = model
            .lift_for_orientation([f64::NAN, 0.5_f64], Some([1, 0]))
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, value }
                if value.is_nan()
        );
    }

    #[test]
    fn toroidal_model_lift_rejects_non_finite_coordinates_without_offset() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let err = model
            .lift_for_orientation([0.5_f64, f64::INFINITY], None)
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 1, value }
                if value.is_infinite() && value.is_sign_positive()
        );
    }

    #[test]
    fn toroidal_model_lift_rejects_non_finite_coordinates_when_offsets_unsupported() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::Explicit);
        let err = model
            .lift_for_orientation([f64::NAN, 0.5_f64], Some([1, 0]))
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, value }
                if value.is_nan()
        );
    }

    #[test]
    fn toroidal_model_lift_rejects_overflowed_lifted_coordinates() {
        let model = toroidal_model::<2>(
            [f64::MAX, 3.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        );
        let err = model
            .lift_for_orientation([f64::MAX, 0.5_f64], Some([1, 0]))
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, value }
                if value.is_infinite() && value.is_sign_positive()
        );
    }

    #[test]
    fn toroidal_model_lift_ignores_offset_when_orientation_offsets_unsupported() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::Explicit);
        let coords = [0.5_f64, 0.25_f64];
        let lifted = model.lift_for_orientation(coords, Some([1, -1])).unwrap();
        assert_relative_eq!(lifted[0], coords[0]);
        assert_relative_eq!(lifted[1], coords[1]);
    }

    #[test]
    fn non_periodic_models_reject_periodic_offsets() {
        let model = EuclideanModel;
        let err = model
            .lift_for_orientation([0.5_f64, 0.25_f64], Some([1, 0]))
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::PeriodicOffsetsUnsupported {
                kind: TopologyKind::Euclidean,
            }
        );
    }

    // =========================================================================
    // EuclideanModel tests
    // =========================================================================

    #[test]
    fn euclidean_model_returns_correct_kind() {
        let model = EuclideanModel;
        assert_eq!(
            <EuclideanModel as GlobalTopologyModel<2>>::kind(&model),
            TopologyKind::Euclidean
        );
    }

    #[test]
    fn euclidean_model_allows_boundary() {
        let model = EuclideanModel;
        assert!(<EuclideanModel as GlobalTopologyModel<2>>::allows_boundary(
            &model
        ));
    }

    #[test]
    fn euclidean_model_validation_always_succeeds() {
        let model = EuclideanModel;
        assert!(<EuclideanModel as GlobalTopologyModel<2>>::validate_configuration(&model).is_ok());
    }

    #[test]
    fn euclidean_model_canonicalization_is_identity() {
        let model = EuclideanModel;
        let mut coords = [1.5_f64, 2.5_f64, 3.5_f64];
        <EuclideanModel as GlobalTopologyModel<3>>::canonicalize_point_in_place(
            &model,
            &mut coords,
        )
        .unwrap();
        assert_relative_eq!(coords[0], 1.5);
        assert_relative_eq!(coords[1], 2.5);
        assert_relative_eq!(coords[2], 3.5);
    }

    #[test]
    fn euclidean_model_lift_without_offset_is_identity() {
        let model = EuclideanModel;
        let coords = [1.5_f64, 2.5_f64];
        let lifted =
            <EuclideanModel as GlobalTopologyModel<2>>::lift_for_orientation(&model, coords, None)
                .unwrap();
        assert_relative_eq!(lifted[0], 1.5);
        assert_relative_eq!(lifted[1], 2.5);
    }

    #[test]
    fn euclidean_model_has_no_periodic_domain() {
        let model = EuclideanModel;
        assert_eq!(
            <EuclideanModel as GlobalTopologyModel<2>>::periodic_domain(&model),
            None
        );
    }

    #[test]
    fn euclidean_model_does_not_support_periodic_signatures() {
        let model = EuclideanModel;
        assert!(
            !<EuclideanModel as GlobalTopologyModel<2>>::supports_periodic_facet_signatures(&model)
        );
    }

    // =========================================================================
    // SphericalModel and HyperbolicModel tests
    // =========================================================================

    #[test]
    fn spherical_model_returns_correct_kind() {
        let model = SphericalModel;
        assert_eq!(
            <SphericalModel as GlobalTopologyModel<2>>::kind(&model),
            TopologyKind::Spherical
        );
    }

    #[test]
    fn spherical_model_does_not_allow_boundary() {
        let model = SphericalModel;
        assert!(!<SphericalModel as GlobalTopologyModel<2>>::allows_boundary(&model));
    }

    #[test]
    fn spherical_model_rejects_periodic_offsets() {
        let model = SphericalModel;
        let err = <SphericalModel as GlobalTopologyModel<2>>::lift_for_orientation(
            &model,
            [1.0_f64, 0.0_f64],
            Some([1, 0]),
        )
        .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::PeriodicOffsetsUnsupported {
                kind: TopologyKind::Spherical,
            }
        );
    }

    #[test]
    fn spherical_model_has_no_periodic_domain() {
        let model = SphericalModel;
        assert_eq!(
            <SphericalModel as GlobalTopologyModel<2>>::periodic_domain(&model),
            None
        );
    }

    #[test]
    fn spherical_model_canonicalizes_to_unit_sphere() {
        let model = SphericalModel;
        let mut coords = [3.0_f64, 4.0_f64, 0.0_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 0.6);
        assert_relative_eq!(coords[1], 0.8);
        assert_relative_eq!(coords[2], 0.0);
        assert_unit_norm(&coords);
    }

    #[test]
    fn spherical_model_handles_near_zero_vector() {
        let model = SphericalModel;
        let mut coords = [f64::MIN_POSITIVE, f64::MIN_POSITIVE];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], FRAC_1_SQRT_2);
        assert_relative_eq!(coords[1], FRAC_1_SQRT_2);
        assert_unit_norm(&coords);
    }

    #[test]
    fn spherical_model_rejects_zero_vector() {
        let model = SphericalModel;
        let mut coords = [0.0_f64, 0.0_f64, 0.0_f64];
        let err = model.canonicalize_point_in_place(&mut coords).unwrap_err();
        assert_matches!(err, GlobalTopologyModelError::ZeroSphericalPointNorm);
        assert_relative_eq!(coords[0], 0.0);
        assert_relative_eq!(coords[1], 0.0);
        assert_relative_eq!(coords[2], 0.0);
    }

    #[test]
    fn spherical_model_rejects_non_finite_coordinate() {
        let model = SphericalModel;
        let mut coords = [1.0_f64, f64::NAN, 0.0_f64];
        let err = model.canonicalize_point_in_place(&mut coords).unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 1, value }
                if value.is_nan()
        );
        assert_relative_eq!(coords[0], 1.0);
        assert!(coords[1].is_nan());
        assert_relative_eq!(coords[2], 0.0);
    }

    #[test]
    fn spherical_model_lift_rejects_non_finite_coordinate() {
        let model = SphericalModel;
        let err = model
            .lift_for_orientation([1.0_f64, f64::INFINITY, 0.0_f64], None)
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 1, value }
                if value.is_infinite()
        );
    }

    #[test]
    fn hyperbolic_model_returns_correct_kind() {
        let model = HyperbolicModel;
        assert_eq!(
            <HyperbolicModel as GlobalTopologyModel<2>>::kind(&model),
            TopologyKind::Hyperbolic
        );
    }

    #[test]
    fn hyperbolic_model_does_not_allow_boundary() {
        let model = HyperbolicModel;
        assert!(!<HyperbolicModel as GlobalTopologyModel<2>>::allows_boundary(&model));
    }

    #[test]
    fn hyperbolic_model_rejects_periodic_offsets() {
        let model = HyperbolicModel;
        let err = <HyperbolicModel as GlobalTopologyModel<2>>::lift_for_orientation(
            &model,
            [1.0_f64, 0.0_f64],
            Some([1, 0]),
        )
        .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::PeriodicOffsetsUnsupported {
                kind: TopologyKind::Hyperbolic,
            }
        );
    }

    #[test]
    fn hyperbolic_model_has_no_periodic_domain() {
        let model = HyperbolicModel;
        assert_eq!(
            <HyperbolicModel as GlobalTopologyModel<2>>::periodic_domain(&model),
            None
        );
    }

    // =========================================================================
    // GlobalTopologyModelAdapter delegation tests
    // =========================================================================

    #[test]
    fn adapter_delegates_kind_to_euclidean_model() {
        let adapter = GlobalTopologyModelAdapter::<2>::Euclidean(EuclideanModel);
        assert_eq!(adapter.kind(), TopologyKind::Euclidean);
    }

    #[test]
    fn adapter_delegates_allows_boundary_to_toroidal_model() {
        let adapter = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        ));
        assert!(!adapter.allows_boundary());
    }

    #[test]
    fn adapter_delegates_validate_configuration_to_toroidal_model() {
        let adapter = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        ));
        assert!(adapter.validate_configuration().is_ok());
    }

    #[test]
    fn adapter_delegates_canonicalize_to_toroidal_model() {
        let adapter = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        ));
        let mut coords = [2.5_f64, -1.0_f64];
        adapter.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 0.5);
        assert_relative_eq!(coords[1], 2.0);
    }

    #[test]
    fn adapter_delegates_lift_to_toroidal_model() {
        let adapter = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        ));
        let lifted = adapter
            .lift_for_orientation([0.5_f64, 0.25_f64], Some([1, -1]))
            .unwrap();
        assert_relative_eq!(lifted[0], 2.5);
        assert_relative_eq!(lifted[1], -2.75);
    }

    #[test]
    fn adapter_delegates_periodic_domain_to_models() {
        let euclidean = GlobalTopologyModelAdapter::<2>::Euclidean(EuclideanModel);
        assert_eq!(euclidean.periodic_domain(), None);

        let toroidal = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        ));
        assert_eq!(
            toroidal.periodic_domain(),
            Some(ToroidalDomain::try_new([2.0, 3.0]).unwrap())
        );
    }

    #[test]
    fn adapter_delegates_periodic_signatures_to_models() {
        let euclidean = GlobalTopologyModelAdapter::<2>::Euclidean(EuclideanModel);
        assert!(!euclidean.supports_periodic_facet_signatures());

        // Explicit connectivity metadata does not supply image-point facet signatures.
        let toroidal_explicit = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::Explicit,
        ));
        assert!(!toroidal_explicit.supports_periodic_facet_signatures());

        // PeriodicImagePoint mode supports periodic facet signatures
        let toroidal = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        ));
        assert!(toroidal.supports_periodic_facet_signatures());
    }

    #[test]
    fn adapter_delegates_periodic_orientation_offsets_to_models() {
        let euclidean = GlobalTopologyModelAdapter::<2>::Euclidean(EuclideanModel);
        assert!(!euclidean.supports_periodic_orientation_offsets());

        // Explicit connectivity metadata does not supply image-point orientation offsets.
        let toroidal_explicit = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::Explicit,
        ));
        assert!(!toroidal_explicit.supports_periodic_orientation_offsets());

        // PeriodicImagePoint mode supports periodic orientation offsets
        let toroidal = GlobalTopologyModelAdapter::<2>::Toroidal(toroidal_model::<2>(
            [2.0, 3.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        ));
        assert!(toroidal.supports_periodic_orientation_offsets());
    }

    #[test]
    fn spherical_normalizes_hyperbolic_identity_without_offsets() {
        let spherical = SphericalModel;
        let mut spherical_coords = [3.0_f64, -4.0_f64];
        spherical
            .canonicalize_point_in_place(&mut spherical_coords)
            .unwrap();
        let spherical_lifted = spherical
            .lift_for_orientation(spherical_coords, None)
            .unwrap();
        assert_relative_eq!(spherical_lifted[0], 0.6);
        assert_relative_eq!(spherical_lifted[1], -0.8);
        assert_unit_norm(&spherical_lifted);

        let hyperbolic = HyperbolicModel;
        let mut hyperbolic_coords = [-2.0_f64, 3.5_f64];
        hyperbolic
            .canonicalize_point_in_place(&mut hyperbolic_coords)
            .unwrap();
        let hyperbolic_lifted = hyperbolic
            .lift_for_orientation(hyperbolic_coords, None)
            .unwrap();
        assert_relative_eq!(hyperbolic_lifted[0], -2.0);
        assert_relative_eq!(hyperbolic_lifted[1], 3.5);
    }

    #[test]
    fn adapter_dispatch_covers_all_topology_variants() {
        let euclidean = GlobalTopology::<2>::Euclidean.model();
        assert_eq!(euclidean.kind(), TopologyKind::Euclidean);
        assert!(euclidean.allows_boundary());
        assert!(euclidean.validate_configuration().is_ok());
        let mut euclidean_coords = [0.2_f64, 0.7_f64];
        euclidean
            .canonicalize_point_in_place(&mut euclidean_coords)
            .unwrap();
        let euclidean_lifted = euclidean
            .lift_for_orientation(euclidean_coords, None)
            .unwrap();
        assert_relative_eq!(euclidean_lifted[0], 0.2);
        assert_relative_eq!(euclidean_lifted[1], 0.7);
        assert_eq!(euclidean.periodic_domain(), None);
        assert!(!euclidean.supports_periodic_facet_signatures());
        assert!(!euclidean.supports_periodic_orientation_offsets());

        let spherical = GlobalTopology::<2>::Spherical.model();
        assert_eq!(spherical.kind(), TopologyKind::Spherical);
        assert!(!spherical.allows_boundary());
        assert!(spherical.validate_configuration().is_ok());
        let mut spherical_coords = [1.1_f64, -0.4_f64];
        spherical
            .canonicalize_point_in_place(&mut spherical_coords)
            .unwrap();
        let spherical_lifted = spherical
            .lift_for_orientation(spherical_coords, None)
            .unwrap();
        assert_unit_norm(&spherical_lifted);
        assert_eq!(spherical.periodic_domain(), None);
        assert!(!spherical.supports_periodic_facet_signatures());
        assert!(!spherical.supports_periodic_orientation_offsets());

        let hyperbolic = GlobalTopology::<2>::Hyperbolic.model();
        assert_eq!(hyperbolic.kind(), TopologyKind::Hyperbolic);
        assert!(!hyperbolic.allows_boundary());
        assert!(hyperbolic.validate_configuration().is_ok());
        let mut hyperbolic_coords = [-0.9_f64, 2.6_f64];
        hyperbolic
            .canonicalize_point_in_place(&mut hyperbolic_coords)
            .unwrap();
        let hyperbolic_lifted = hyperbolic
            .lift_for_orientation(hyperbolic_coords, None)
            .unwrap();
        assert_relative_eq!(hyperbolic_lifted[0], -0.9);
        assert_relative_eq!(hyperbolic_lifted[1], 2.6);
        assert_eq!(hyperbolic.periodic_domain(), None);
        assert!(!hyperbolic.supports_periodic_facet_signatures());
        assert!(!hyperbolic.supports_periodic_orientation_offsets());
    }

    #[test]
    fn spherical_adapter_reports_zero_norm_error() {
        let model = GlobalTopology::<3>::Spherical.model();
        let mut coords = [0.0_f64, 0.0_f64, 0.0_f64];
        let err = model.canonicalize_point_in_place(&mut coords).unwrap_err();
        assert_matches!(err, GlobalTopologyModelError::ZeroSphericalPointNorm);
        assert_relative_eq!(coords[0], 0.0);
        assert_relative_eq!(coords[1], 0.0);
        assert_relative_eq!(coords[2], 0.0);
    }

    // =========================================================================
    // Error handling tests
    // =========================================================================

    #[test]
    fn toroidal_model_rejects_zero_period() {
        let err = ToroidalDomain::try_new([0.0, 3.0])
            .map_err(GlobalTopologyModelError::from)
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::InvalidToroidalPeriod { axis: 0, period }
                if period.abs() < f64::EPSILON
        );
    }

    #[test]
    fn toroidal_model_rejects_negative_period() {
        let err = ToroidalDomain::try_new([2.0, -1.0])
            .map_err(GlobalTopologyModelError::from)
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::InvalidToroidalPeriod { axis: 1, period }
                if period < 0.0
        );
    }

    #[test]
    fn toroidal_model_rejects_infinite_period() {
        let err = ToroidalDomain::try_new([f64::INFINITY, 3.0])
            .map_err(GlobalTopologyModelError::from)
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::InvalidToroidalPeriod { axis: 0, period }
                if period.is_infinite()
        );
    }

    #[test]
    fn toroidal_model_rejects_nan_period() {
        let err = ToroidalDomain::try_new([f64::NAN, 3.0])
            .map_err(GlobalTopologyModelError::from)
            .unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::InvalidToroidalPeriod { axis: 0, period }
                if period.is_nan()
        );
    }

    #[test]
    fn toroidal_model_canonicalization_rejects_negative_infinity() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let mut coords = [f64::NEG_INFINITY, 1.0_f64];
        let err = model.canonicalize_point_in_place(&mut coords).unwrap_err();
        assert_matches!(
            err,
            GlobalTopologyModelError::NonFiniteCoordinate { axis: 0, value }
                if value.is_infinite() && value.is_sign_negative()
        );
    }

    // =========================================================================
    // Edge case tests
    // =========================================================================

    #[test]
    fn toroidal_model_canonicalization_handles_large_coordinates() {
        const EPS: f64 = 1e-12;

        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let mut coords = [1e10_f64, -1e10_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();

        // Compute expected wrapped values
        let expected_x = (1e10_f64).rem_euclid(2.0);
        let expected_y = (-1e10_f64).rem_euclid(3.0);

        // Verify wrapped values within tolerance (floating-point precision)
        assert!(
            (coords[0] - expected_x).abs() < EPS,
            "x coordinate {} should be approximately {} (diff: {})",
            coords[0],
            expected_x,
            (coords[0] - expected_x).abs()
        );
        assert!(
            (coords[1] - expected_y).abs() < EPS,
            "y coordinate {} should be approximately {} (diff: {})",
            coords[1],
            expected_y,
            (coords[1] - expected_y).abs()
        );

        // Also verify range membership
        assert!(coords[0] >= 0.0 && coords[0] < 2.0);
        assert!(coords[1] >= 0.0 && coords[1] < 3.0);
    }

    #[test]
    fn toroidal_model_canonicalization_handles_exact_period() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let mut coords = [2.0_f64, 3.0_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 0.0);
        assert_relative_eq!(coords[1], 0.0);
    }

    #[test]
    fn toroidal_model_lift_with_zero_offset_is_identity() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let coords = [0.5_f64, 1.5_f64];
        let lifted = model.lift_for_orientation(coords, Some([0, 0])).unwrap();
        assert_relative_eq!(lifted[0], 0.5);
        assert_relative_eq!(lifted[1], 1.5);
    }

    #[test]
    fn toroidal_model_lift_with_large_offset() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let coords = [0.5_f64, 0.25_f64];
        let lifted = model
            .lift_for_orientation(coords, Some([127, -128]))
            .unwrap();
        assert_relative_eq!(lifted[0], 127.0_f64.mul_add(2.0, 0.5));
        assert_relative_eq!(lifted[1], (-128.0_f64).mul_add(3.0, 0.25));
    }

    #[test]
    fn toroidal_model_works_with_f64() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);
        let mut coords = [2.5, -1.0];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 0.5);
        assert_relative_eq!(coords[1], 2.0);
    }

    #[test]
    fn toroidal_model_works_in_higher_dimensions() {
        let model = toroidal_model::<5>(
            [2.0, 3.0, 4.0, 5.0, 6.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        );
        let mut coords = [2.5_f64, -1.0_f64, 8.5_f64, 10.5_f64, 12.5_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 0.5);
        assert_relative_eq!(coords[1], 2.0);
        assert_relative_eq!(coords[2], 0.5);
        assert_relative_eq!(coords[3], 0.5);
        assert_relative_eq!(coords[4], 0.5);
    }

    #[test]
    fn global_topology_model_adapter_from_trait_conversion() {
        let topology = GlobalTopology::<2>::Euclidean;
        let adapter: GlobalTopologyModelAdapter<2> = topology.into();
        assert_eq!(adapter.kind(), TopologyKind::Euclidean);
    }

    // =========================================================================
    // ToroidalModel edge case tests
    // =========================================================================

    #[test]
    fn toroidal_model_handles_very_small_periods() {
        let model = toroidal_model::<2>(
            [1e-6_f64, 1e-6_f64],
            ToroidalConstructionMode::PeriodicImagePoint,
        );
        assert!(model.validate_configuration().is_ok());

        let mut coords = [5e-7_f64, 1.5e-6_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert!(coords[0] >= 0.0 && coords[0] < 1e-6);
        assert!(coords[1] >= 0.0 && coords[1] < 1e-6);
    }

    #[test]
    fn toroidal_model_handles_boundary_coordinates() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);

        // Coordinate exactly at zero
        let mut coords = [0.0_f64, 0.0_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 0.0);
        assert_relative_eq!(coords[1], 0.0);

        // Coordinate just below period
        let epsilon = 1e-10_f64;
        let mut coords = [2.0 - epsilon, 3.0 - epsilon];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert!(coords[0] >= 0.0 && coords[0] < 2.0);
        assert!(coords[1] >= 0.0 && coords[1] < 3.0);
        assert_relative_eq!(coords[0], 2.0 - epsilon);
        assert_relative_eq!(coords[1], 3.0 - epsilon);
    }

    #[test]
    fn toroidal_model_handles_multi_wrap_coordinates() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);

        // Coordinate requiring multiple wraps
        let mut coords = [10.5_f64, -15.25_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 0.5);
        assert_relative_eq!(coords[1], 2.75);

        // Very large positive coordinate
        let mut coords = [1000.75_f64, 2000.5_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert!(coords[0] >= 0.0 && coords[0] < 2.0);
        assert!(coords[1] >= 0.0 && coords[1] < 3.0);

        // Very large negative coordinate
        let mut coords = [-1000.75_f64, -2000.5_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert!(coords[0] >= 0.0 && coords[0] < 2.0);
        assert!(coords[1] >= 0.0 && coords[1] < 3.0);
    }

    #[test]
    fn toroidal_model_handles_mixed_positive_negative_wrapping() {
        let model = toroidal_model::<3>(
            [2.0, 3.0, 4.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        );

        let mut coords = [5.5_f64, -1.0_f64, 0.5_f64];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_relative_eq!(coords[0], 1.5);
        assert_relative_eq!(coords[1], 2.0);
        assert_relative_eq!(coords[2], 0.5);
    }

    #[test]
    fn toroidal_model_lift_with_mixed_offsets() {
        let model = toroidal_model::<3>(
            [2.0, 3.0, 4.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        );

        let lifted = model
            .lift_for_orientation([0.5_f64, 1.0_f64, 2.0_f64], Some([1, 0, -1]))
            .unwrap();
        assert_relative_eq!(lifted[0], 2.5);
        assert_relative_eq!(lifted[1], 1.0);
        assert_relative_eq!(lifted[2], -2.0);
    }

    // =========================================================================
    // Error message quality tests
    // =========================================================================

    #[test]
    fn invalid_toroidal_period_error_includes_axis_and_value() {
        let err = ToroidalDomain::try_new([2.0, -5.0, 3.0])
            .map_err(GlobalTopologyModelError::from)
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("axis 1"),
            "Error should mention axis: {err_str}"
        );
        assert!(
            err_str.contains("-5") || err_str.contains("5.0"),
            "Error should include period value: {err_str}"
        );
        assert!(
            err_str.contains("expected finite value > 0") || err_str.contains("> 0"),
            "Error should explain expected range: {err_str}"
        );
    }

    #[test]
    fn non_finite_coordinate_error_includes_axis_and_value() {
        let model = toroidal_model::<4>(
            [2.0, 3.0, 4.0, 5.0],
            ToroidalConstructionMode::PeriodicImagePoint,
        );
        let mut coords = [1.0_f64, 2.0_f64, f64::INFINITY, 3.0_f64];
        let err = model.canonicalize_point_in_place(&mut coords).unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("axis 2"),
            "Error should mention axis: {err_str}"
        );
        assert!(
            err_str.contains("inf") || err_str.contains("Infinity"),
            "Error should indicate non-finite value: {err_str}"
        );
    }

    #[test]
    fn periodic_offsets_unsupported_error_includes_topology_kind() {
        let model = SphericalModel;
        let err = model
            .lift_for_orientation([1.0_f64, 2.0_f64, 3.0_f64], Some([1, 0, -1]))
            .unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("Spherical") || err_str.contains("spherical"),
            "Error should mention topology kind: {err_str}"
        );
        assert!(
            err_str.contains("unsupported") || err_str.contains("not supported"),
            "Error should indicate unsupported operation: {err_str}"
        );
    }

    #[test]
    fn zero_spherical_point_norm_error_explains_projection_failure() {
        let model = SphericalModel;
        let mut coords = [0.0_f64, 0.0_f64];
        let err = model.canonicalize_point_in_place(&mut coords).unwrap_err();

        let err_str = err.to_string();
        assert!(
            err_str.contains("zero-length"),
            "Error should explain missing norm: {err_str}"
        );
        assert!(
            err_str.contains("unit sphere"),
            "Error should mention the projection target: {err_str}"
        );
    }

    #[test]
    fn non_finite_coordinate_error_includes_axis_context() {
        let err = GlobalTopologyModelError::NonFiniteCoordinate {
            axis: 2,
            value: f64::INFINITY,
        };

        let err_str = err.to_string();
        assert!(
            err_str.contains("axis 2"),
            "Error should mention axis: {err_str}"
        );
        assert!(
            err_str.contains("inf") || err_str.contains("value"),
            "Error should include problematic value: {err_str}"
        );
    }

    // =========================================================================
    // f64 coordinate behavior tests
    // =========================================================================

    fn assert_toroidal_canonicalization_contract<const D: usize>() {
        let model = toroidal_model::<D>([3.0; D], ToroidalConstructionMode::PeriodicImagePoint);
        let mut coords = [-f64::EPSILON; D];
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_eq!(coords.map(f64::to_bits), [0.0_f64.to_bits(); D]);
        model.canonicalize_point_in_place(&mut coords).unwrap();
        assert_eq!(coords.map(f64::to_bits), [0.0_f64.to_bits(); D]);

        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut coords = [3.5; D];
            coords[D - 1] = invalid;
            let before = coords.map(f64::to_bits);
            let error = model.canonicalize_point_in_place(&mut coords).unwrap_err();
            assert_matches!(
                error,
                GlobalTopologyModelError::NonFiniteCoordinate { axis, value }
                    if axis == D - 1 && value.to_bits() == invalid.to_bits()
            );
            assert_eq!(coords.map(f64::to_bits), before);
        }
    }

    #[test]
    fn toroidal_model_preserves_canonicalization_contract() {
        assert_toroidal_canonicalization_contract::<2>();
        assert_toroidal_canonicalization_contract::<3>();
        assert_toroidal_canonicalization_contract::<4>();
        assert_toroidal_canonicalization_contract::<5>();
    }

    #[test]
    fn toroidal_model_canonicalizes_f64_coordinates() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);

        let mut coords_f64 = [2.5_f64, -1.0_f64];
        model.canonicalize_point_in_place(&mut coords_f64).unwrap();
        assert_relative_eq!(coords_f64[0], 0.5);
        assert_relative_eq!(coords_f64[1], 2.0);
    }

    #[test]
    fn euclidean_model_lifts_f64_coordinates() {
        let model = EuclideanModel;

        let coords_f64 = [1.5_f64, 2.5_f64];
        let lifted = model.lift_for_orientation(coords_f64, None).unwrap();
        assert_relative_eq!(lifted[0], 1.5);
        assert_relative_eq!(lifted[1], 2.5);
    }

    #[test]
    fn toroidal_model_lifts_f64_coordinates() {
        let model = toroidal_model::<2>([2.0, 3.0], ToroidalConstructionMode::PeriodicImagePoint);

        let lifted_f64 = model
            .lift_for_orientation([0.5_f64, 0.25_f64], Some([1, -1]))
            .unwrap();
        assert_relative_eq!(lifted_f64[0], 2.5);
        assert_relative_eq!(lifted_f64[1], -2.75);
    }
}
