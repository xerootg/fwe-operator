//! Kubernetes operator entry library and CLI wiring for `fwe-operator`.

use std::io;

use fwe_operator_api::{ApiError, render_crd_stream};
use thiserror::Error;

pub mod controller;
#[cfg(test)]
pub(crate) mod mock_k8s;
pub mod model;
pub mod node;
pub mod observability;
pub mod placement;
pub mod serving;

/// Top-level error type for `fwe-operator` commands and reconciliation.
#[derive(Debug, Error)]
pub enum OperatorError {
    /// CRD rendering or YAML serialization failed.
    #[error(transparent)]
    Api(#[from] ApiError),

    /// Placement calculation or `.set` parsing failed.
    #[error(transparent)]
    Place(#[from] fwe_place::PlaceError),

    /// `FweServing` template validation or offline `render` failure.
    #[error(transparent)]
    Serving(#[from] serving::ServingRenderError),

    /// Monitoring manifest (`ServiceMonitor`) validation or YAML serialization failure.
    #[error(transparent)]
    Observability(#[from] observability::ObservabilityError),

    /// Standard input/output or filesystem failure.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    /// Kubernetes client or API server error.
    #[error("kubernetes client error: {0}")]
    Kube(#[source] Box<kube::Error>),

    /// Controller reconciliation invariant or resource ownership conflict.
    #[error("reconciliation error: {0}")]
    Reconcile(String),
}

impl From<kube::Error> for OperatorError {
    fn from(err: kube::Error) -> Self {
        Self::Kube(Box::new(err))
    }
}

/// Renders the multi-document YAML stream containing all `fwe-operator` CRDs.
pub fn bundled_crds_yaml() -> Result<String, OperatorError> {
    Ok(render_crd_stream()?)
}

#[cfg(test)]
mod tests {
    use fwe_operator_api::{API_GROUP, all_crds};
    use k8s_openapi::apiextensions_apiserver::pkg::apis::apiextensions::v1::CustomResourceDefinition;

    use super::bundled_crds_yaml;

    #[test]
    fn bundled_crd_stream_round_trips_all_four_crds() -> Result<(), Box<dyn std::error::Error>> {
        let yaml = bundled_crds_yaml()?;
        let parsed: Vec<CustomResourceDefinition> = serde_saphyr::from_multiple(&yaml)?;
        let expected: Vec<CustomResourceDefinition> = all_crds().into_values().collect();
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed, expected);
        for crd in &parsed {
            assert_eq!(crd.spec.group, API_GROUP);
        }
        Ok(())
    }
}
