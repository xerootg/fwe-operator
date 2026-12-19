//! Kubernetes controllers, resource templates, and CLI wiring for `fwe-operator`.

use std::io;

use fwe_operator_api::{ApiError, render_crd_stream};
use thiserror::Error;

/// Top-level error type for `fwe-operator` commands and reconciliation.
#[derive(Debug, Error)]
pub enum OperatorError {
    /// CRD rendering or YAML serialization failed.
    #[error(transparent)]
    Api(#[from] ApiError),

    /// Placement calculation or `.set` parsing failed.
    #[error(transparent)]
    Place(#[from] fwe_place::PlaceError),

    /// Standard input/output or filesystem failure.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    /// Kubernetes client or API server error.
    #[error("kubernetes client error: {0}")]
    Kube(#[source] Box<kube::Error>),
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
    use fwe_operator_api::API_GROUP;

    use super::bundled_crds_yaml;

    #[test]
    fn bundled_crd_stream_contains_all_four_kinds() {
        let yaml = bundled_crds_yaml();
        assert!(yaml.is_ok(), "bundled_crds_yaml failed: {yaml:?}");
        let Ok(yaml) = yaml else {
            return;
        };
        assert!(yaml.contains(&format!("group: {API_GROUP}")));
        assert!(yaml.contains("kind: FweModel"));
        assert!(yaml.contains("kind: FweServing"));
        assert!(yaml.contains("kind: FweExpertPlacement"));
        assert!(yaml.contains("kind: FweNode"));
    }
}
