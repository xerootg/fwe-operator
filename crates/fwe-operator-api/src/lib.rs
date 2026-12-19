//! Kubernetes Custom Resource Definitions and shared API types for `fwe-operator`.
//!
//! This crate defines the wire schema for [`FweModel`], [`FweServing`],
//! [`FweExpertPlacement`], and [`FweNode`] without pulling in HTTP clients, TLS,
//! or the async controller runtime.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use k8s_openapi::apiextensions_apiserver::pkg::apis::apiextensions::v1::CustomResourceDefinition;
use kube::{CustomResourceExt, Resource};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Single source of truth for the Kubernetes CRD API group and version.
///
/// Both [`API_GROUP`] / [`API_VERSION`] and every `#[kube(group = ..., version = ...)]`
/// attribute expand from this single macro rule so renaming the API group is a
/// one-line change plus `cargo run -p fwe-operator-api --bin crdgen`.
macro_rules! with_fwe_api_group {
    ($callback:ident ! ($($args:tt)*)) => {
        $callback!("fwe.xerootg.github.io", "v1alpha1", $($args)*);
    };
}

macro_rules! define_api_constants {
    ($group:literal, $version:literal,) => {
        /// Kubernetes API group for all `fwe-operator` custom resources.
        pub const API_GROUP: &str = $group;

        /// Kubernetes API version for all `fwe-operator` custom resources.
        pub const API_VERSION: &str = $version;
    };
}

with_fwe_api_group!(define_api_constants!());

macro_rules! emit_fwe_custom_resource {
    (
        $group:literal,
        $version:literal,
        kube($($kube_args:tt)*);
        $(#[$meta:meta])*
        $vis:vis struct $name:ident $body:tt
    ) => {
        #[derive(
            ::kube::CustomResource,
            Clone,
            Debug,
            PartialEq,
            ::serde::Deserialize,
            ::serde::Serialize,
            ::schemars::JsonSchema,
        )]
        #[kube(
            group = $group,
            version = $version,
            derive = "PartialEq",
            $($kube_args)*
        )]
        $(#[$meta])*
        $vis struct $name $body
    };
}

macro_rules! fwe_custom_resource {
    ($($tokens:tt)*) => {
        with_fwe_api_group!(emit_fwe_custom_resource!($($tokens)*));
    };
}

/// Errors produced when rendering or writing CRD YAML manifests.
#[derive(Debug, Error)]
pub enum ApiError {
    /// Failed to serialize a [`CustomResourceDefinition`] into YAML.
    #[error("failed to serialize CRD `{name}` to YAML: {source}")]
    YamlSerialize {
        /// Resource plural filename stem.
        name: String,
        /// Underlying YAML serializer error.
        #[source]
        source: serde_saphyr::ser_error::Error,
    },

    /// Filesystem I/O failure while reading or updating `deploy/crds`.
    #[error("CRD directory I/O failed at `{path}`: {source}")]
    Io {
        /// Path being accessed.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: io::Error,
    },
}

/// Standard three-valued Kubernetes condition status (`True`, `False`, `Unknown`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum ConditionStatus {
    /// The condition holds.
    True,
    /// The condition does not hold.
    False,
    /// The operator has not yet determined whether the condition holds.
    Unknown,
}

/// Kubernetes status condition attached to an `fwe-operator` custom resource.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct Condition {
    /// PascalCase condition type (`Verified`, `Probed`, `Ready`, `Failed`).
    #[serde(rename = "type")]
    pub type_: String,
    /// Condition truth value (`True`, `False`, or `Unknown`).
    pub status: ConditionStatus,
    /// Programmatic PascalCase token describing the last transition cause.
    pub reason: String,
    /// Human-readable message naming the exact condition and next action.
    pub message: String,
    /// `.metadata.generation` observed when this condition was evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_generation: Option<i64>,
    /// RFC 3339 timestamp of the last status transition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_transition_time: Option<String>,
}

/// Supported model architecture families handled by `fwe-engine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum ModelFamily {
    /// GLM-5 / GLM-5.3-Flash hybrid KDA + MLA + MoE family.
    Glm5,
    /// Qwen3.5 / Qwen3.8 hybrid GDN + GQA family.
    Qwen35,
    /// Qwen4 model family.
    Qwen4,
}

/// Hardware backend execution kind for a serving pod or expert box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum ComputeKind {
    /// NVIDIA CUDA driver backend (`nvidia.com/gpu` + `runtimeClassName: nvidia`).
    Cuda,
    /// AMD ROCm/HIP backend (`amd.com/gpu`).
    Hip,
    /// Intel oneAPI Level Zero backend (`gpu.intel.com/i915`).
    LevelZero,
    /// Host CPU backend without accelerator device resources.
    Cpu,
}

/// Git-declared serving rollout phase (`Parked`, `Canary`, or `Serving`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum ServingPhase {
    /// Deployment scaled to zero replicas and removed from the router.
    #[default]
    Parked,
    /// Deployment active, canary digest Job runs, enters router last for spill soak on pass.
    Canary,
    /// Soak complete; backend placed at its configured router `backendOrder` position.
    Serving,
}

///Observed status subresource for [`FweModel`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FweModelStatus {
    /// Reconciled model verification conditions (`Verified`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<Condition>,
}

/// Observed status subresource for [`FweServing`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FweServingStatus {
    /// Reconciled serving rollout conditions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<Condition>,
}

/// Observed status subresource for [`FweExpertPlacement`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FweExpertPlacementStatus {
    /// Reconciled placement and advertised-set conditions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<Condition>,
}

/// Observed status subresource for [`FweNode`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FweNodeStatus {
    /// Reconciled node capability probe conditions (`Probed`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<Condition>,
}

// `kube-derive` 5.3.0 emits `.expect("valid JSONSchemaProps from schemars schema")` inside its
// generated `impl CustomResourceExt for <Root>` block without `#[automatically_derived]`.
// Scope the allow strictly to the generated CRD root modules.
mod crds {
    #![allow(clippy::expect_used)]

    use super::{
        FweExpertPlacementStatus, FweModelStatus, FweNodeStatus, FweServingStatus, ModelFamily,
        ServingPhase,
    };

    fwe_custom_resource! {
        kube(
            kind = "FweModel",
            namespaced,
            status = "FweModelStatus"
        );
        /// Declares model weight shards, optional K3XS expert store, and per-node storage roots.
        #[serde(rename_all = "camelCase")]
        pub struct FweModelSpec {
            /// Validated `fwe-engine` model architecture family.
            pub family: ModelFamily,
            /// Quantisation label (for example `UD-Q2_K_XL`); tensor types are verified by Job.
            pub quant: String,
        }
    }

    fwe_custom_resource! {
        kube(
            kind = "FweServing",
            namespaced,
            status = "FweServingStatus"
        );
        /// Declares one logical serving deployment across one or more node-pinned backends.
        #[serde(rename_all = "camelCase")]
        pub struct FweServingSpec {
            /// Desired rollout phase (`Parked`, `Canary`, or `Serving`).
            #[serde(default)]
            pub phase: ServingPhase,
        }
    }

    fwe_custom_resource! {
        kube(
            kind = "FweExpertPlacement",
            namespaced,
            status = "FweExpertPlacementStatus"
        );
        /// Declares routed-expert placement inputs (model, routing histogram, bank and box budgets).
        #[serde(rename_all = "camelCase")]
        pub struct FweExpertPlacementSpec {
            /// Name of the `FweModel` in the same namespace whose expert layout is planned.
            pub model: String,
        }
    }

    fwe_custom_resource! {
        kube(
            kind = "FweNode",
            status = "FweNodeStatus",
            derive = "Default"
        );
        /// Operator-managed cluster-scoped node hardware capability record.
        #[serde(rename_all = "camelCase")]
        #[derive(Default)]
        pub struct FweNodeSpec {
            /// Opt-in flag allowing the operator to schedule a bandwidth probe Job when idle.
            #[serde(default)]
            pub probe: bool,
        }
    }
}

pub use crds::{
    FweExpertPlacement, FweExpertPlacementSpec, FweModel, FweModelSpec, FweNode, FweNodeSpec,
    FweServing, FweServingSpec,
};

/// Returns all operator [`CustomResourceDefinition`] objects keyed by `<plural>.yaml` filename.
#[must_use]
pub fn all_crds() -> BTreeMap<String, CustomResourceDefinition> {
    let mut out = BTreeMap::new();
    out.insert(format!("{}.yaml", FweModel::plural(&())), FweModel::crd());
    out.insert(
        format!("{}.yaml", FweServing::plural(&())),
        FweServing::crd(),
    );
    out.insert(
        format!("{}.yaml", FweExpertPlacement::plural(&())),
        FweExpertPlacement::crd(),
    );
    out.insert(format!("{}.yaml", FweNode::plural(&())), FweNode::crd());
    out
}

/// Renders every operator CRD to deterministic YAML keyed by `<plural>.yaml` filename.
pub fn render_crds() -> Result<BTreeMap<String, String>, ApiError> {
    let mut rendered = BTreeMap::new();
    for (filename, crd) in all_crds() {
        let mut yaml = serde_saphyr::to_string(&crd).map_err(|source| ApiError::YamlSerialize {
            name: filename.clone(),
            source,
        })?;
        if !yaml.ends_with('\n') {
            yaml.push('\n');
        }
        rendered.insert(filename, yaml);
    }
    Ok(rendered)
}

/// Renders all operator CRDs as a multi-document YAML stream separated by `---\n`.
pub fn render_crd_stream() -> Result<String, ApiError> {
    let rendered = render_crds()?;
    let docs: Vec<&str> = rendered.values().map(String::as_str).collect();
    Ok(docs.join("---\n"))
}

/// Returns the default workspace `deploy/crds` directory path.
#[must_use]
pub fn workspace_crd_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../deploy/crds")
}

/// Synchronizes `dir` so its `.yaml` files match [`render_crds`] byte for byte,
/// removing any stale `.yaml` files left over from prior schemas.
pub fn sync_crd_dir(dir: &Path) -> Result<Vec<PathBuf>, ApiError> {
    let rendered = render_crds()?;
    fs::create_dir_all(dir).map_err(|source| ApiError::Io {
        path: dir.to_path_buf(),
        source,
    })?;

    for entry in fs::read_dir(dir).map_err(|source| ApiError::Io {
        path: dir.to_path_buf(),
        source,
    })? {
        let entry = entry.map_err(|source| ApiError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let is_yaml = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext == "yaml" || ext == "yml");
        if is_yaml {
            let keep = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| rendered.contains_key(name));
            if !keep {
                fs::remove_file(&path).map_err(|source| ApiError::Io { path, source })?;
            }
        }
    }

    let mut written = Vec::with_capacity(rendered.len());
    for (filename, content) in rendered {
        let path = dir.join(filename);
        fs::write(&path, content).map_err(|source| ApiError::Io {
            path: path.clone(),
            source,
        })?;
        written.push(path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;

    use kube::{CustomResourceExt, Resource};

    use super::{
        API_GROUP, API_VERSION, FweExpertPlacement, FweModel, FweNode, FweServing, render_crds,
        sync_crd_dir, workspace_crd_dir,
    };

    #[test]
    fn all_crds_share_single_api_group_and_version_constants() {
        assert_eq!(API_GROUP, "fwe.xerootg.github.io");
        assert_eq!(API_VERSION, "v1alpha1");
        let expected_api_version = format!("{API_GROUP}/{API_VERSION}");

        assert_eq!(FweModel::group(&()), API_GROUP);
        assert_eq!(FweModel::version(&()), API_VERSION);
        assert_eq!(FweModel::api_version(&()), expected_api_version);
        assert_eq!(FweModel::crd().spec.group, API_GROUP);

        assert_eq!(FweServing::group(&()), API_GROUP);
        assert_eq!(FweServing::version(&()), API_VERSION);
        assert_eq!(FweServing::api_version(&()), expected_api_version);
        assert_eq!(FweServing::crd().spec.group, API_GROUP);

        assert_eq!(FweExpertPlacement::group(&()), API_GROUP);
        assert_eq!(FweExpertPlacement::version(&()), API_VERSION);
        assert_eq!(FweExpertPlacement::api_version(&()), expected_api_version);
        assert_eq!(FweExpertPlacement::crd().spec.group, API_GROUP);

        assert_eq!(FweNode::group(&()), API_GROUP);
        assert_eq!(FweNode::version(&()), API_VERSION);
        assert_eq!(FweNode::api_version(&()), expected_api_version);
        assert_eq!(FweNode::crd().spec.group, API_GROUP);
        assert_eq!(FweNode::crd().spec.scope, "Cluster");
    }

    #[test]
    fn sync_crd_dir_removes_stale_files_and_writes_deterministic_yaml() {
        let tmp = tempfile::tempdir();
        assert!(tmp.is_ok(), "tempdir creation failed");
        let Ok(tmp) = tmp else {
            return;
        };
        let stale = tmp.path().join("obsolete.yaml");
        assert!(fs::write(&stale, "stale: true\n").is_ok());

        let written = sync_crd_dir(tmp.path());
        assert!(written.is_ok(), "sync_crd_dir failed: {written:?}");
        assert!(!stale.exists(), "stale YAML file should have been removed");

        let rendered = render_crds();
        assert!(rendered.is_ok());
        let Ok(rendered) = rendered else {
            return;
        };
        for (filename, expected) in rendered {
            let actual = fs::read_to_string(tmp.path().join(&filename));
            assert_eq!(actual.ok().as_deref(), Some(expected.as_str()));
        }
    }

    #[test]
    fn committed_crds_equal_generated_output() {
        let expected = render_crds();
        assert!(expected.is_ok(), "render_crds failed: {expected:?}");
        let Ok(expected) = expected else {
            return;
        };

        let dir = workspace_crd_dir();
        let entries = fs::read_dir(&dir);
        assert!(
            entries.is_ok(),
            "missing committed CRD directory `{}` (run `cargo run -p fwe-operator-api --bin crdgen`)",
            dir.display()
        );
        let Ok(entries) = entries else {
            return;
        };

        let mut committed = BTreeMap::new();
        for entry in entries {
            assert!(entry.is_ok());
            let Ok(entry) = entry else {
                return;
            };
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let content = fs::read_to_string(&path);
            assert!(content.is_ok(), "failed reading `{}`", path.display());
            let Ok(content) = content else {
                return;
            };
            committed.insert(name.to_string(), content);
        }

        let committed_names: Vec<&String> = committed.keys().collect();
        let expected_names: Vec<&String> = expected.keys().collect();
        assert_eq!(
            committed_names, expected_names,
            "committed CRD file list in deploy/crds differs from generated CRDs"
        );

        for (filename, generated_yaml) in &expected {
            let committed_yaml = committed.get(filename);
            assert_eq!(
                committed_yaml,
                Some(generated_yaml),
                "committed deploy/crds/{filename} is out of date; regenerate with `cargo run -p fwe-operator-api --bin crdgen`"
            );
        }
    }
}
