//! Kubernetes Custom Resource Definitions and shared API types for `fwe-operator`.
//!
//! This crate defines the wire schema for [`FweModel`], [`FweServing`],
//! [`FweExpertPlacement`], and [`FweNode`] without pulling in HTTP clients, TLS,
//! or the async controller runtime.

use std::collections::BTreeMap;
use std::ffi::OsString;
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
    /// Invalid command-line arguments passed to `crdgen`.
    #[error("invalid crdgen arguments: {0} (usage: crdgen [--out-dir <PATH>])")]
    CliUsage(String),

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

/// Observed status subresource for [`FweModel`].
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

/// Node CPU instruction-set architecture reported by Kubernetes (`kubernetes.io/arch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum NodeArch {
    /// 64-bit x86 (`x86_64` / `amd64`).
    Amd64,
    /// 64-bit Arm (`aarch64` / `arm64`).
    Arm64,
}

/// GPU hardware vendor discovered from NFD labels or a node probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    /// AMD GPU or unified APU (`1002:*`).
    Amd,
    /// Intel discrete or integrated GPU (`8086:*`).
    Intel,
    /// NVIDIA discrete or Grace-Hopper GPU (`10de:*`).
    Nvidia,
}

/// Kernel GPU driver probed on a cluster node (`amdgpu`, `xe`, or `nvidia`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum GpuDriver {
    /// Linux `amdgpu` DRM/KFD kernel driver.
    Amdgpu,
    /// Linux `xe` DRM kernel driver for Intel GPUs.
    Xe,
    /// NVIDIA proprietary/open kernel driver queried via NVML.
    Nvidia,
}

/// Probed accelerator device identity and declared `fwe-engine` reference arithmetic order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct NodeDeviceInfo {
    /// Normalized `<vendor>:<device>` lowercase hex PCI identifier (for example `1002:1586`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_id: Option<String>,
    /// Hardware architecture or model name (for example `gfx1151`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Backend arithmetic order identifier reported by `fwe probe-node` (for example `ieee-lane32@v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_id: Option<String>,
}

/// Node system memory, accelerator memory pools, and OS page size in bytes.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct NodeMemoryInfo {
    /// Total OS-visible host RAM in bytes (`/proc/meminfo` `MemTotal` or Node capacity).
    pub system_bytes: u64,
    /// Device VRAM pool (or BIOS GPU carve-out on unified AMD APUs) in bytes; absent on shared-memory Intel `xe` iGPUs and unified-memory NVIDIA GPUs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_bytes: Option<u64>,
    /// AMD `mem_info_gtt_total` GTT aperture in bytes; absent on `xe` and `nvidia`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gtt_bytes: Option<u64>,
    /// Kernel virtual memory page size in bytes (for example `4096` or `65536`), set once probed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_size: Option<u64>,
}

/// Sustained streaming read bandwidth measured by an opt-in node probe Job.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct NodeBandwidthInfo {
    /// Sustained accelerator streaming read bandwidth in GB/s (`0.0` before measurement).
    #[serde(rename = "gpuGBps")]
    pub gpu_gbps: f64,
    /// Sustained host CPU streaming read bandwidth in GB/s (`0.0` before measurement).
    #[serde(rename = "cpuGBps")]
    pub cpu_gbps: f64,
    /// RFC 3339 timestamp of the bandwidth measurement (`None` when unmeasured).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_at: Option<String>,
}

/// Observed status subresource for [`FweNode`].
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FweNodeStatus {
    /// Node CPU architecture (`amd64` or `arm64`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<NodeArch>,
    /// GPU hardware vendor (`amd`, `intel`, or `nvidia`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vendor: Option<GpuVendor>,
    /// Probed kernel GPU driver (`amdgpu`, `xe`, or `nvidia`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver: Option<GpuDriver>,
    /// Probed accelerator PCI id, device name, and `fwe-engine` arithmetic order id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<NodeDeviceInfo>,
    /// Host RAM, VRAM/GTT pools, and OS page size in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<NodeMemoryInfo>,
    /// Measured GPU and CPU memory bandwidth (`0.0` / `measuredAt: null` until probed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandwidth: Option<NodeBandwidthInfo>,
    /// Kubernetes extended device resource advertised on the node (for example `amd.com/gpu`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_resource: Option<String>,
    /// Required pod `runtimeClassName` when applicable (`nvidia` for NVIDIA, `None` otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_class_name: Option<String>,
    /// Controller-stamped RFC 3339 timestamp when the last successful probe was ingested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_probed_at: Option<String>,
    /// Kubernetes `metadata.uid` of the last terminal probe `Job` ingested or recorded by the operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_probe_job_uid: Option<String>,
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
        /// Declares a model architecture family and quantisation label tracked by `fwe-operator`.
        #[serde(rename_all = "camelCase")]
        pub struct FweModelSpec {
            /// Validated `fwe-engine` model architecture family.
            pub family: ModelFamily,
            /// Quantisation label (for example `UD-Q2_K_XL`).
            pub quant: String,
        }
    }

    fwe_custom_resource! {
        kube(
            kind = "FweServing",
            namespaced,
            status = "FweServingStatus"
        );
        /// Declares a logical serving resource and its target rollout phase.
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
        /// Declares a routed-expert placement resource referencing an [`FweModel`](super::FweModel).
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

/// Parses `crdgen` command-line arguments (`[--out-dir <PATH>]`), defaulting to [`workspace_crd_dir`].
pub fn parse_crdgen_args<I>(args: I) -> Result<PathBuf, ApiError>
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter();
    let mut out_dir: Option<PathBuf> = None;
    while let Some(arg) = iter.next() {
        if arg == "--out-dir" {
            let Some(val) = iter.next() else {
                return Err(ApiError::CliUsage(
                    "missing path value after `--out-dir`".to_string(),
                ));
            };
            if val.is_empty() {
                return Err(ApiError::CliUsage(
                    "`--out-dir` path must be non-empty".to_string(),
                ));
            }
            out_dir = Some(PathBuf::from(val));
        } else {
            return Err(ApiError::CliUsage(format!(
                "unexpected argument `{}`",
                arg.to_string_lossy()
            )));
        }
    }
    Ok(out_dir.unwrap_or_else(workspace_crd_dir))
}

/// Synchronizes `dir` so its `.yaml` files match [`render_crds`] byte for byte,
/// removing any stale YAML regular files left over from prior schemas.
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
        let file_type = entry.file_type().map_err(|source| ApiError::Io {
            path: path.clone(),
            source,
        })?;
        if !file_type.is_file() {
            continue;
        }
        let is_yaml = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml"));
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
    use std::ffi::OsString;
    use std::fs;
    use std::path::PathBuf;

    use kube::Resource;

    use super::{
        API_GROUP, API_VERSION, ApiError, FweExpertPlacement, FweModel, FweNode, FweServing,
        all_crds, parse_crdgen_args, render_crds, sync_crd_dir, workspace_crd_dir,
    };

    #[test]
    fn all_crds_share_single_api_group_and_version_constants() {
        assert!(
            API_GROUP.contains('.')
                && API_GROUP.bytes().all(|b| b.is_ascii_lowercase()
                    || b.is_ascii_digit()
                    || b == b'-'
                    || b == b'.'),
            "API_GROUP `{API_GROUP}` must be a valid lowercase DNS subdomain"
        );
        assert!(
            API_VERSION.starts_with('v')
                && API_VERSION.len() > 1
                && API_VERSION
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()),
            "API_VERSION `{API_VERSION}` must be a Kubernetes API version identifier"
        );
        assert_ne!(API_GROUP, API_VERSION);
        let expected_api_version = format!("{API_GROUP}/{API_VERSION}");

        assert_eq!(FweModel::group(&()), API_GROUP);
        assert_eq!(FweModel::version(&()), API_VERSION);
        assert_eq!(FweModel::api_version(&()), expected_api_version);

        assert_eq!(FweServing::group(&()), API_GROUP);
        assert_eq!(FweServing::version(&()), API_VERSION);
        assert_eq!(FweServing::api_version(&()), expected_api_version);

        assert_eq!(FweExpertPlacement::group(&()), API_GROUP);
        assert_eq!(FweExpertPlacement::version(&()), API_VERSION);
        assert_eq!(FweExpertPlacement::api_version(&()), expected_api_version);

        assert_eq!(FweNode::group(&()), API_GROUP);
        assert_eq!(FweNode::version(&()), API_VERSION);
        assert_eq!(FweNode::api_version(&()), expected_api_version);

        let crds = all_crds();
        assert_eq!(crds.len(), 4);
        for (filename, crd) in &crds {
            assert_eq!(crd.spec.group, API_GROUP, "group mismatch in {filename}");
            assert_eq!(crd.spec.versions.len(), 1, "versions count in {filename}");
            assert_eq!(
                crd.spec.versions[0].name, API_VERSION,
                "version mismatch in {filename}"
            );
        }
        assert_eq!(crds["fwenodes.yaml"].spec.scope, "Cluster");
        assert_eq!(crds["fwemodels.yaml"].spec.scope, "Namespaced");
        assert_eq!(crds["fweservings.yaml"].spec.scope, "Namespaced");
        assert_eq!(crds["fweexpertplacements.yaml"].spec.scope, "Namespaced");
    }

    #[test]
    fn parse_crdgen_args_validates_flags() {
        let default_dir = parse_crdgen_args(std::iter::empty::<OsString>());
        assert_eq!(default_dir.ok(), Some(workspace_crd_dir()));

        let custom = parse_crdgen_args([OsString::from("--out-dir"), OsString::from("/tmp/crds")]);
        assert_eq!(custom.ok(), Some(PathBuf::from("/tmp/crds")));

        let missing = parse_crdgen_args([OsString::from("--out-dir")]);
        assert!(matches!(missing, Err(ApiError::CliUsage(_))));

        let unknown = parse_crdgen_args([OsString::from("--bogus")]);
        assert!(matches!(unknown, Err(ApiError::CliUsage(_))));
    }

    #[test]
    fn sync_crd_dir_removes_stale_files_and_writes_deterministic_yaml()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let stale_lower = tmp.path().join("obsolete.yaml");
        let stale_upper = tmp.path().join("OBSOLETE.YML");
        fs::write(&stale_lower, "stale: true\n")?;
        fs::write(&stale_upper, "stale: true\n")?;

        let _written = sync_crd_dir(tmp.path())?;
        assert!(
            !stale_lower.exists(),
            "stale lowercase YAML file should have been removed"
        );
        assert!(
            !stale_upper.exists(),
            "stale uppercase YML file should have been removed"
        );

        let rendered = render_crds()?;
        for (filename, expected) in rendered {
            let actual = fs::read_to_string(tmp.path().join(&filename))?;
            assert_eq!(actual, expected);
        }
        Ok(())
    }

    #[test]
    fn committed_crds_equal_generated_output() -> Result<(), Box<dyn std::error::Error>> {
        let expected = render_crds()?;
        let dir = workspace_crd_dir();
        let entries = fs::read_dir(&dir)?;

        let mut committed = BTreeMap::new();
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            assert!(
                file_type.is_file(),
                "unexpected non-file entry `{}` in deploy/crds",
                path.display()
            );
            let name = path.file_name().and_then(|n| n.to_str());
            assert!(
                name.is_some(),
                "non-UTF-8 file name `{}` in deploy/crds",
                path.display()
            );
            if let Some(name) = name {
                let content = fs::read_to_string(&path)?;
                committed.insert(name.to_string(), content);
            }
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
        Ok(())
    }
}
