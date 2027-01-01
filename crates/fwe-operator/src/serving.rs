//! `FweServing` Kubernetes manifest templates (`ConfigMap`, `Service`, `Deployment`) and
//! offline break-glass / GitOps `render` bundle loader.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};

use fwe_operator_api::{
    API_GROUP, API_VERSION, BackendRolloutState, CanaryResult, ComputeKind, Condition,
    ConditionStatus, FweExpertPlacement, FweModel, FweNode, FweServing, FweServingSpec,
    FweServingStatus, GpuVendor, ModelNodeRootSpec, ServingBackendSpec, ServingBackendStatus,
    ServingCanaryStatus, ServingPhase, ServingRemoteBoxEndpointSpec, ServingRemoteTierSpec,
    ServingRouterSpec, ServingTolerationSpec, all_crds,
};
use fwe_place::MIB;
use jiff::Timestamp;
use k8s_openapi::api::apps::v1::{Deployment, DeploymentSpec, DeploymentStrategy};
use k8s_openapi::api::batch::v1::{Job, JobSpec};
use k8s_openapi::api::core::v1::{
    Affinity, Capabilities, ConfigMap, ConfigMapProjection, ConfigMapVolumeSource, Container,
    ContainerPort, EmptyDirVolumeSource, EnvVar, EnvVarSource, ExecAction, HTTPGetAction,
    HostPathVolumeSource, KeyToPath, Lifecycle, LifecycleHandler, NodeAffinity, NodeSelector,
    NodeSelectorRequirement, NodeSelectorTerm, Pod, PodSpec, PodTemplateSpec, Probe,
    ProjectedVolumeSource, ResourceRequirements, SecretKeySelector, SecretVolumeSource,
    SecurityContext, Service, ServicePort, ServiceSpec, Toleration, Volume, VolumeMount,
    VolumeProjection,
};
use k8s_openapi::apimachinery::pkg::api::resource::Quantity;
use k8s_openapi::apimachinery::pkg::apis::meta::v1::{LabelSelector, ObjectMeta, OwnerReference};
use k8s_openapi::apimachinery::pkg::util::intstr::IntOrString;
use kube::api::{Api, DeleteParams, ListParams, Patch, PatchParams, PostParams};
use kube::{Client, Resource, ResourceExt};
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use thiserror::Error;

use crate::OperatorError;
use crate::model::{
    JobPhase, classify_job, delete_job_if_exists, fetch_job_pod_log, normalize_sha256,
    sh_single_quote, validate_absolute_host_path as validate_model_host_path,
    validate_fwemodel_spec, validate_relative_artifact_path,
};
use crate::node::{CONDITION_PROBED, parse_k8s_cpu_millicores, parse_k8s_memory_quantity};
use crate::placement::{
    placement_set_config_map_name, placement_set_data_key, sha256_hex, validate_placement_spec,
};

const FIELD_MANAGER: &str = "fwe-operator";
const COMPONENT_SERVING_BACKEND: &str = "serving-backend";
const COMPONENT_SERVING_REMOTE_CONFIG: &str = "serving-remote-config";
const CONTAINER_NAME: &str = "fwe-engine";
const HTTP_PORT: i32 = 8080;
const DEFAULT_CLASSES_SECRET_KEY: &str = "classes.txt";
const DEFAULT_API_KEY_SECRET_KEY: &str = "api-key";
const PRESTOP_SIGINT_SCRIPT: &str = "kill -INT 1; while kill -0 1 2>/dev/null; do sleep 1; done";
const ENTRYPOINT_ULIMIT_SCRIPT: &str = "ulimit -c 0 && exec fwe \"$@\"";

/// Label key recording the sanitized owning `FweServing` name on backend resources.
#[must_use]
pub fn label_serving_key() -> String {
    format!("{API_GROUP}/serving")
}

/// Label key recording the sanitized backend name on backend resources.
#[must_use]
pub fn label_backend_key() -> String {
    format!("{API_GROUP}/backend")
}

/// Annotation key recording the exact unmutated `FweServing` name on backend resources.
#[must_use]
pub fn annotation_serving_name_key() -> String {
    format!("{API_GROUP}/serving-name")
}

/// Annotation key recording the exact unmutated backend name on backend resources.
#[must_use]
pub fn annotation_backend_name_key() -> String {
    format!("{API_GROUP}/backend-name")
}

/// Pod-template annotation key recording the SHA-256 of `remote.conf` to trigger rollout on box edits.
#[must_use]
pub fn annotation_remote_config_sha256_key() -> String {
    format!("{API_GROUP}/remote-config-sha256")
}

/// Pod-template annotation key recording the SHA-256 of the router `backends.yaml`
/// payload so `llm-router` `Deployment` pods roll whenever the rendered membership
/// changes (and only then: an empty `backends: []` never rolls the router).
#[must_use]
pub fn annotation_router_backends_checksum_key() -> String {
    format!("{API_GROUP}/router-backends-sha256")
}

/// Errors produced when validating or rendering an [`FweServing`] resource.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ServingRenderError {
    /// Invalid or inconsistent `FweServing.spec` field.
    #[error("invalid FweServing spec: {0}")]
    InvalidSpec(String),

    /// Referenced `FweModel` is missing in the target namespace.
    #[error(
        "backend `{backend}` references FweModel `{model}` which was not found in namespace `{namespace}`"
    )]
    ModelNotFound {
        /// Namespace searched.
        namespace: String,
        /// Missing `FweModel` name.
        model: String,
        /// Requesting backend name.
        backend: String,
    },

    /// Referenced `FweModel` failed spec validation.
    #[error("invalid FweModel `{model}`: {detail}")]
    InvalidModel {
        /// `FweModel` name.
        model: String,
        /// Validation failure detail.
        detail: String,
    },

    /// Referenced `FweModel` does not declare a storage root on the backend's target node.
    #[error(
        "backend `{backend}` targets node `{node}`, which is not declared in FweModel `{model}` `spec.roots`"
    )]
    MissingModelNodeRoot {
        /// `FweModel` name.
        model: String,
        /// Target node hostname.
        node: String,
        /// Backend name.
        backend: String,
    },

    /// Referenced `FweExpertPlacement` is missing in the target namespace.
    #[error(
        "backend `{backend}` references FweExpertPlacement `{placement}` which was not found in namespace `{namespace}`"
    )]
    ExpertPlacementNotFound {
        /// Namespace searched.
        namespace: String,
        /// Missing `FweExpertPlacement` name.
        placement: String,
        /// Requesting backend name.
        backend: String,
    },

    /// Referenced `FweExpertPlacement` failed validation or disagrees with the backend's model/boxes.
    #[error("invalid FweExpertPlacement `{placement}`: {detail}")]
    InvalidExpertPlacement {
        /// `FweExpertPlacement` name.
        placement: String,
        /// Mismatch or validation detail.
        detail: String,
    },

    /// Configured memory request, host expert bank, prompt cache RAM, or HBM bank exceeds `FweNode` reported memory capacity.
    #[error(
        "backend `{backend}` on node `{node}` requests {requested_bytes} bytes ({detail}), exceeding node capacity {system_bytes} bytes"
    )]
    NodeMemoryExceeded {
        /// Backend name.
        backend: String,
        /// Node name.
        node: String,
        /// Requested bytes.
        requested_bytes: u64,
        /// Reported memory pool capacity in bytes on `FweNode`.
        system_bytes: u64,
        /// Which memory budget exceeded node capacity.
        detail: String,
    },

    /// Backend `compute.kind` or `resources.gpu` disagrees with the target `FweNode` vendor or device resource.
    #[error("backend `{backend}` hardware mismatch on FweNode `{node}`: {detail}")]
    NodeHardwareMismatch {
        /// Backend name.
        backend: String,
        /// Node name.
        node: String,
        /// Hardware mismatch explanation.
        detail: String,
    },

    /// Backend `canary.orderId` disagrees with `FweNode.status.device.orderId`, `FweModel.status.goldOrderIds`, or the gold `ConfigMap`.
    #[error(
        "backend `{backend}` on node `{node}` declares canary.orderId `{canary_order_id}`, but {detail} (observed `{node_order_id}`)"
    )]
    OrderMismatch {
        /// Backend name.
        backend: String,
        /// Node name.
        node: String,
        /// `canary.orderId` declared on the backend.
        canary_order_id: String,
        /// Observed `orderId` (from `FweNode`, `FweModel.status.goldOrderIds`, or gold `ConfigMap`).
        node_order_id: String,
        /// Human-readable source and mismatch explanation.
        detail: String,
    },

    /// Referenced gold-table `ConfigMap` in the bundle has an invalid or mismatched `model_sha256` or missing required gold metadata.
    #[error("backend `{backend}` gold ConfigMap `{golds}` mismatch: {detail}")]
    GoldConfigMapMismatch {
        /// Backend name.
        backend: String,
        /// Gold `ConfigMap` name (`canary.golds`).
        golds: String,
        /// Mismatch explanation.
        detail: String,
    },

    /// Malformed, oversized, or ambiguous canary `Job` pod log that did not yield a single JSON report line.
    #[error("invalid canary Job report: {0}")]
    InvalidCanaryReport(String),

    /// Target `FweServing` name was not found in `--from`.
    #[error("FweServing `{name}` was not found{}", namespace.as_deref().map_or_else(String::new, |ns| format!(" in namespace `{ns}`")))]
    ServingNotFound {
        /// Requested `FweServing` name.
        name: String,
        /// Optional requested namespace filter.
        namespace: Option<String>,
    },

    /// Multiple `FweServing` objects with the same name exist across namespaces when `--namespace` was omitted.
    #[error(
        "multiple FweServing resources named `{name}` exist across namespaces ({}); pass `--namespace`",
        namespaces.join(", ")
    )]
    AmbiguousServingNamespace {
        /// Requested `FweServing` name.
        name: String,
        /// Matching namespaces.
        namespaces: Vec<String>,
    },

    /// Duplicate `(kind, namespace, name)` object encountered in `--from`.
    #[error("duplicate {kind} `{name}` in namespace `{namespace}` within render input")]
    DuplicateManifest {
        /// CRD kind.
        kind: String,
        /// Namespace (or `"<cluster>"` for `FweNode`).
        namespace: String,
        /// Object name.
        name: String,
    },

    /// Malformed or schema-invalid YAML input file in `--from`.
    #[error("failed to parse `{path}`: {detail}")]
    YamlParse {
        /// Source YAML file path.
        path: PathBuf,
        /// Parse or schema failure message.
        detail: String,
    },

    /// Failed to serialize rendered Kubernetes objects to YAML.
    #[error("failed to serialize rendered manifest to YAML: {0}")]
    YamlSerialize(String),

    /// Filesystem read error while loading `--from`.
    #[error("failed to read `{path}`: {detail}")]
    Io {
        /// Path being accessed.
        path: PathBuf,
        /// Underlying OS error string.
        detail: String,
    },
}

/// Rendered Kubernetes child objects for one backend in [`FweServingSpec::backends`].
#[derive(Clone, Debug, PartialEq)]
pub struct RenderedBackendResources {
    /// Backend identifier (`spec.backends[].name`).
    pub backend_name: String,
    /// Optional operator-owned `remote.conf` `ConfigMap` when `remoteTier` is configured.
    pub remote_config_map: Option<ConfigMap>,
    /// Per-backend `ClusterIP` `Service` exposing HTTP port `8080` for canary Jobs and `llm-router`.
    pub service: Service,
    /// Hardware-pinned `Recreate` `Deployment` running `fwe serve`.
    pub deployment: Deployment,
}

/// Collection of custom resources (and optional `v1/ConfigMap`s) loaded from local YAML files for [`render_serving`].
#[derive(Clone, Debug, Default)]
pub struct RenderBundle {
    /// `FweServing` resources keyed by `(namespace, name)`.
    pub servings: BTreeMap<(String, String), FweServing>,
    /// `FweModel` resources keyed by `(namespace, name)`.
    pub models: BTreeMap<(String, String), FweModel>,
    /// `FweExpertPlacement` resources keyed by `(namespace, name)`.
    pub placements: BTreeMap<(String, String), FweExpertPlacement>,
    /// Cluster-scoped `FweNode` resources keyed by `name`.
    pub nodes: BTreeMap<String, FweNode>,
    /// Namespaced `v1/ConfigMap` resources keyed by `(namespace, name)` (used to cross-check `canary.golds` when co-located).
    pub config_maps: BTreeMap<(String, String), ConfigMap>,
}

fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn fnv1a_feed_len_prefixed(hash: &mut u64, s: &str) {
    for b in (s.len() as u64).to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in s.as_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}

fn is_dns1123_label(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 63
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && (b[b.len() - 1].is_ascii_lowercase() || b[b.len() - 1].is_ascii_digit())
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
}

fn is_dns1123_subdomain(s: &str) -> bool {
    !s.is_empty() && s.len() <= 253 && s.split('.').all(is_dns1123_label)
}

fn is_valid_k8s_label_name_part(val: &str) -> bool {
    let bytes = val.as_bytes();
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    bytes[0].is_ascii_alphanumeric()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_valid_k8s_label_key(key: &str) -> bool {
    match key.split_once('/') {
        None => is_valid_k8s_label_name_part(key),
        Some((prefix, name)) => {
            !prefix.is_empty()
                && !name.is_empty()
                && !name.contains('/')
                && is_dns1123_subdomain(prefix)
                && is_valid_k8s_label_name_part(name)
        }
    }
}

fn is_valid_k8s_label_value_allow_empty(val: &str) -> bool {
    val.is_empty() || is_valid_k8s_label_name_part(val)
}

fn sanitize_label_value(raw: &str, fallback_prefix: &str) -> String {
    if is_valid_k8s_label_name_part(raw) {
        return raw.to_string();
    }
    let sanitized: String = raw
        .bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' => b as char,
            _ => '-',
        })
        .collect();
    let trimmed = sanitized.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    let hash = fnv1a_u64(raw.as_bytes());
    if trimmed.is_empty() {
        return format!("{fallback_prefix}-{hash:016x}");
    }
    let prefix =
        trimmed[..44.min(trimmed.len())].trim_end_matches(|c: char| !c.is_ascii_alphanumeric());
    if prefix.is_empty() {
        format!("{fallback_prefix}-{hash:016x}")
    } else {
        format!("{prefix}-{hash:016x}")
    }
}

fn sanitize_dns_fragment(raw: &str, max_len: usize) -> String {
    let mapped: String = raw
        .bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'0'..=b'9' | b'-' => b as char,
            b'A'..=b'Z' => (b + 32) as char,
            _ => '-',
        })
        .collect();
    let trimmed = mapped.trim_matches('-');
    trimmed[..max_len.min(trimmed.len())]
        .trim_matches('-')
        .to_string()
}

fn is_valid_config_map_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 253
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_valid_box_set_stem(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 249
        && name != "."
        && name != ".."
        && name != "bank"
        && name != "plan"
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_valid_order_id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| (0x21..=0x7e).contains(&b))
}

fn validate_absolute_host_path(path: &str, field: &str) -> Result<(), ServingRenderError> {
    validate_model_host_path(path)
        .map_err(|err| ServingRenderError::InvalidSpec(format!("`{field}`: {err}")))
}

fn validate_tcp_endpoint_addr(addr: &str, field: &str) -> Result<(), ServingRenderError> {
    if addr.is_empty()
        || addr
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control() || b == b'=')
    {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`{field}` `{addr}` must be a `<host>:<port>` endpoint without whitespace or `=`"
        )));
    }
    let port_str = if let Some(rest) = addr.strip_prefix('[') {
        let Some((ipv6_host, after_bracket)) = rest.split_once("]:") else {
            return Err(ServingRenderError::InvalidSpec(format!(
                "`{field}` `{addr}` has malformed bracketed IPv6 `<[addr]>:<port>` syntax"
            )));
        };
        if ipv6_host.parse::<Ipv6Addr>().is_err() {
            return Err(ServingRenderError::InvalidSpec(format!(
                "`{field}` `{addr}` bracketed host `{ipv6_host}` is not a valid IPv6 literal"
            )));
        }
        after_bracket
    } else {
        let Some((host, after_colon)) = addr.rsplit_once(':') else {
            return Err(ServingRenderError::InvalidSpec(format!(
                "`{field}` `{addr}` must include `:<port>`"
            )));
        };
        if host.contains(':') {
            return Err(ServingRenderError::InvalidSpec(format!(
                "`{field}` `{addr}` IPv6 literal must be bracketed as `[addr]:port`"
            )));
        }
        if host.parse::<Ipv4Addr>().is_err() && !is_dns1123_subdomain(host) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "`{field}` `{addr}` host `{host}` must be an IPv4 address or DNS-1123 hostname"
            )));
        }
        after_colon
    };
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`{field}` `{addr}` port `{port_str}` must be unsigned base-10 digits in 1..=65535"
        )));
    }
    let port = port_str.parse::<u16>().map_err(|_| {
        ServingRenderError::InvalidSpec(format!(
            "`{field}` `{addr}` port `{port_str}` must be an integer in 1..=65535"
        ))
    })?;
    if port == 0 {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`{field}` `{addr}` port must be non-zero"
        )));
    }
    Ok(())
}

fn parse_positive_k8s_memory_bytes(raw: &str, field: &str) -> Result<u64, ServingRenderError> {
    if raw.is_empty() || raw != raw.trim() {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`{field}` `{raw}` must be a positive trimmed Kubernetes memory quantity"
        )));
    }
    let Some(bytes) = parse_k8s_memory_quantity(raw) else {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`{field}` `{raw}` is not a valid positive Kubernetes memory quantity"
        )));
    };
    if bytes > i64::MAX as u64 {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`{field}` `{raw}` exceeds Kubernetes int64 Quantity limit"
        )));
    }
    Ok(bytes)
}

fn validate_positive_k8s_cpu_quantity(raw: &str, field: &str) -> Result<(), ServingRenderError> {
    if raw.is_empty() || raw != raw.trim() || parse_k8s_cpu_millicores(raw).is_none() {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`{field}` `{raw}` must be a valid positive Kubernetes CPU quantity (whole millicores)"
        )));
    }
    Ok(())
}

/// Computes the deterministic base name (`<= 56` DNS-1123 label chars) for a backend's `Deployment` and `Service`.
///
/// Uses `fwe-<serving>-<backend>` directly when both inputs are DNS-1123 labels, the result does not
/// start with the reserved `fwe-srv-` hash prefix, and its length is at most 56 characters (leaving
/// 7 characters for `-remote` within Kubernetes's 63-character label limit).
#[must_use]
pub fn serving_backend_resource_name(serving_name: &str, backend_name: &str) -> String {
    if is_dns1123_label(serving_name) && is_dns1123_label(backend_name) {
        let direct = format!("fwe-{serving_name}-{backend_name}");
        if direct.len() <= 56 && !direct.starts_with("fwe-srv-") {
            return direct;
        }
    }

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_feed_len_prefixed(&mut hash, serving_name);
    fnv1a_feed_len_prefixed(&mut hash, backend_name);
    let suffix = format!("{hash:016x}");

    let s_frag = sanitize_dns_fragment(serving_name, 14);
    let b_frag = sanitize_dns_fragment(backend_name, 14);
    match (s_frag.is_empty(), b_frag.is_empty()) {
        (false, false) => format!("fwe-srv-{s_frag}-{b_frag}-{suffix}"),
        (false, true) => format!("fwe-srv-{s_frag}-{suffix}"),
        (true, false) => format!("fwe-srv-{b_frag}-{suffix}"),
        (true, true) => format!("fwe-srv-{suffix}"),
    }
}

/// Computes the deterministic `ConfigMap` name (`<= 63` DNS-1123 label chars) for a backend's `remote.conf`.
#[must_use]
pub fn serving_remote_config_map_name(serving_name: &str, backend_name: &str) -> String {
    format!(
        "{}-remote",
        serving_backend_resource_name(serving_name, backend_name)
    )
}

const fn compute_kind_cli_flag(kind: ComputeKind) -> &'static str {
    match kind {
        ComputeKind::Cuda => "cuda",
        ComputeKind::Hip => "hip",
        ComputeKind::LevelZero => "level-zero",
        ComputeKind::Cpu => "cpu",
    }
}

const fn expected_vendor_for_kind(kind: ComputeKind) -> Option<GpuVendor> {
    match kind {
        ComputeKind::Cuda => Some(GpuVendor::Nvidia),
        ComputeKind::Hip => Some(GpuVendor::Amd),
        ComputeKind::LevelZero => Some(GpuVendor::Intel),
        ComputeKind::Cpu => None,
    }
}

fn device_resource_matches_compute_kind(resource: &str, kind: ComputeKind) -> bool {
    if !resource.contains('/') || !is_valid_k8s_label_key(resource) {
        return false;
    }
    match kind {
        ComputeKind::Cuda => resource.starts_with("nvidia.com/"),
        ComputeKind::Hip => resource.starts_with("amd.com/"),
        ComputeKind::LevelZero => resource.starts_with("gpu.intel.com/"),
        ComputeKind::Cpu => false,
    }
}

const fn default_device_resource_for_kind(kind: ComputeKind) -> Option<&'static str> {
    match kind {
        ComputeKind::Cuda => Some("nvidia.com/gpu"),
        ComputeKind::Hip => Some("amd.com/gpu"),
        ComputeKind::LevelZero => Some("gpu.intel.com/i915"),
        ComputeKind::Cpu => None,
    }
}

const fn default_runtime_class_for_kind(kind: ComputeKind) -> Option<&'static str> {
    match kind {
        ComputeKind::Cuda => Some("nvidia"),
        ComputeKind::Hip | ComputeKind::LevelZero | ComputeKind::Cpu => None,
    }
}

/// Renders the deterministic `remote.conf` text (`defaults ...` + `box name=... addr=... set=/placement/<box>.set`).
#[must_use]
pub fn render_remote_conf(remote: &ServingRemoteTierSpec) -> String {
    let mut out = String::new();
    match remote.rows {
        Some(rows) => {
            let _ = writeln!(
                out,
                "defaults deadline_us={} rows={rows}",
                remote.deadline_us
            );
        }
        None => {
            let _ = writeln!(out, "defaults deadline_us={}", remote.deadline_us);
        }
    }
    for b in &remote.boxes {
        let _ = write!(
            out,
            "box name={} addr={} set=/placement/{}.set",
            b.name, b.addr, b.name
        );
        if let Some(d) = b.deadline_us {
            let _ = write!(out, " deadline_us={d}");
        }
        if let Some(r) = b.rows {
            let _ = write!(out, " rows={r}");
        }
        if let Some(w) = b.weight {
            let _ = write!(out, " weight={w}");
        }
        out.push('\n');
    }
    out
}

fn validate_toleration(
    idx: usize,
    backend_name: &str,
    tol: &ServingTolerationSpec,
) -> Result<Toleration, ServingRenderError> {
    let op = tol.operator.as_deref().unwrap_or("Equal");
    if !matches!(op, "Equal" | "Exists") {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `tolerations[{idx}].operator` `{op}` must be `Equal` or `Exists`"
        )));
    }
    if op == "Exists" && tol.value.as_deref().is_some_and(|v| !v.is_empty()) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `tolerations[{idx}]` must omit `value` when `operator` is `Exists`"
        )));
    }
    if op == "Equal" && tol.key.as_deref().is_none_or(str::is_empty) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `tolerations[{idx}].key` must be non-empty when `operator` is `Equal`"
        )));
    }
    if let Some(key) = tol.key.as_deref()
        && !key.is_empty()
        && !is_valid_k8s_label_key(key)
    {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `tolerations[{idx}].key` `{key}` is not a valid Kubernetes qualified name"
        )));
    }
    if let Some(val) = tol.value.as_deref()
        && !is_valid_k8s_label_value_allow_empty(val)
    {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `tolerations[{idx}].value` `{val}` is not a valid Kubernetes label value"
        )));
    }
    if let Some(eff) = tol.effect.as_deref()
        && !matches!(eff, "NoSchedule" | "PreferNoSchedule" | "NoExecute")
    {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `tolerations[{idx}].effect` `{eff}` must be `NoSchedule`, `PreferNoSchedule`, or `NoExecute`"
        )));
    }
    if let Some(secs) = tol.toleration_seconds {
        if tol.effect.as_deref() != Some("NoExecute") {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{backend_name}` `tolerations[{idx}].tolerationSeconds` requires `effect: NoExecute`"
            )));
        }
        if secs < 0 {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{backend_name}` `tolerations[{idx}].tolerationSeconds` must be non-negative"
            )));
        }
    }
    Ok(Toleration {
        key: tol.key.clone(),
        operator: Some(op.to_string()),
        value: tol.value.clone(),
        effect: tol.effect.clone(),
        toleration_seconds: tol.toleration_seconds,
    })
}

fn validate_remote_box_endpoint(
    idx: usize,
    backend_name: &str,
    ep: &ServingRemoteBoxEndpointSpec,
) -> Result<(), ServingRenderError> {
    if !is_valid_box_set_stem(&ep.name) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `remoteTier.boxes[{idx}].name` `{}` is not a valid box set stem",
            ep.name
        )));
    }
    validate_tcp_endpoint_addr(
        &ep.addr,
        &format!("backends[{backend_name}].remoteTier.boxes[{idx}].addr"),
    )?;
    if ep.deadline_us == Some(0) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `remoteTier.boxes[{idx}].deadlineUs` must be > 0"
        )));
    }
    if ep.rows == Some(0) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `remoteTier.boxes[{idx}].rows` must be > 0"
        )));
    }
    if ep.weight == Some(0) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{backend_name}` `remoteTier.boxes[{idx}].weight` must be > 0"
        )));
    }
    Ok(())
}

/// Validates structural invariants of an [`FweServingSpec`] independent of external CRs.
pub fn validate_fweserving_spec(spec: &FweServingSpec) -> Result<(), ServingRenderError> {
    if spec.backends.is_empty() {
        return Err(ServingRenderError::InvalidSpec(
            "`spec.backends` must declare at least one backend".to_string(),
        ));
    }

    if let Some(router) = spec.router.as_ref() {
        let cm = router.config_map.trim();
        if cm.is_empty() || cm != router.config_map || !is_dns1123_subdomain(cm) {
            return Err(ServingRenderError::InvalidSpec(
                "`spec.router.configMap` must be a valid DNS-1123 ConfigMap name".to_string(),
            ));
        }
        if let Some(dep) = router.deployment.as_deref()
            && (dep.is_empty() || dep != dep.trim() || !is_dns1123_subdomain(dep))
        {
            return Err(ServingRenderError::InvalidSpec(
                "`spec.router.deployment` must be a valid DNS-1123 Deployment name".to_string(),
            ));
        }
        let mut seen_order = BTreeSet::new();
        for entry in &router.backend_order {
            let t = entry.trim();
            if t.is_empty() || t != entry {
                return Err(ServingRenderError::InvalidSpec(
                    "`spec.router.backendOrder` entries must be non-empty trimmed backend names"
                        .to_string(),
                ));
            }
            if !seen_order.insert(entry.as_str()) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "duplicate backend `{entry}` in `spec.router.backendOrder`"
                )));
            }
        }
    }

    if let Some(clients) = spec.clients.as_ref() {
        if let Some(sec) = clients.classes_secret.as_deref()
            && !is_dns1123_subdomain(sec)
        {
            return Err(ServingRenderError::InvalidSpec(format!(
                "`spec.clients.classesSecret` `{sec}` must be a valid DNS-1123 Secret name"
            )));
        }
        if !clients.classes_secret_key.is_empty() {
            if clients.classes_secret.is_none() {
                return Err(ServingRenderError::InvalidSpec(
                    "`spec.clients.classesSecretKey` requires `spec.clients.classesSecret` to be set"
                        .to_string(),
                ));
            }
            if !is_valid_config_map_key(&clients.classes_secret_key) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "`spec.clients.classesSecretKey` `{}` is not a valid Secret key",
                    clients.classes_secret_key
                )));
            }
        }
        if let Some(sec) = clients.api_key_secret.as_deref()
            && !is_dns1123_subdomain(sec)
        {
            return Err(ServingRenderError::InvalidSpec(format!(
                "`spec.clients.apiKeySecret` `{sec}` must be a valid DNS-1123 Secret name"
            )));
        }
        if !clients.api_key_secret_key.is_empty() {
            if clients.api_key_secret.is_none() {
                return Err(ServingRenderError::InvalidSpec(
                    "`spec.clients.apiKeySecretKey` requires `spec.clients.apiKeySecret` to be set"
                        .to_string(),
                ));
            }
            if !is_valid_config_map_key(&clients.api_key_secret_key) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "`spec.clients.apiKeySecretKey` `{}` is not a valid Secret key",
                    clients.api_key_secret_key
                )));
            }
        }
    }

    let reserved_pod_label_keys: BTreeSet<String> = [
        "app.kubernetes.io/name".to_string(),
        "app.kubernetes.io/managed-by".to_string(),
        "app.kubernetes.io/component".to_string(),
        label_serving_key(),
        label_backend_key(),
    ]
    .into_iter()
    .collect();

    let mut seen_backends = BTreeSet::new();
    let mut seen_nodes = BTreeSet::new();
    for backend in &spec.backends {
        let b_name = backend.name.as_str();
        if b_name.is_empty()
            || b_name != b_name.trim()
            || b_name.bytes().any(|b| b < 0x20 || b == 0x7f)
        {
            return Err(ServingRenderError::InvalidSpec(
                "`spec.backends[].name` must be a non-empty trimmed identifier".to_string(),
            ));
        }
        if !seen_backends.insert(b_name) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "duplicate backend name `{b_name}` in `spec.backends`"
            )));
        }

        if !is_dns1123_subdomain(&backend.node) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `node` `{}` must be a valid DNS-1123 node name",
                backend.node
            )));
        }
        if !seen_nodes.insert(backend.node.as_str()) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "duplicate target node `{}` across `spec.backends`",
                backend.node
            )));
        }
        if !is_dns1123_subdomain(&backend.model) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `model` `{}` must be a valid DNS-1123 FweModel name",
                backend.model
            )));
        }
        if let Some(mmproj_path) = backend.mmproj.as_deref() {
            validate_relative_artifact_path(mmproj_path).map_err(|err| {
                ServingRenderError::InvalidSpec(format!("backend `{b_name}` `mmproj`: {err}"))
            })?;
        }
        if let Some(alias) = backend.alias.as_deref()
            && (alias.is_empty()
                || alias != alias.trim()
                || alias.bytes().any(|b| b.is_ascii_control()))
        {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `alias` must be non-empty and free of control characters"
            )));
        }
        if backend.image.is_empty()
            || backend.image != backend.image.trim()
            || backend
                .image
                .bytes()
                .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
        {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `image` must be a non-empty container image reference"
            )));
        }
        if let Some(arch) = backend.compute.arch.as_deref()
            && (arch.is_empty()
                || arch != arch.trim()
                || arch
                    .bytes()
                    .any(|b| b.is_ascii_whitespace() || b.is_ascii_control()))
        {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `compute.arch` must be non-empty and trimmed"
            )));
        }
        if backend.threads == Some(0) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `threads` must be >= 1"
            )));
        }

        if backend.slots.count == 0 {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `slots.count` must be >= 1"
            )));
        }
        if backend.slots.reserve >= backend.slots.count {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `slots.reserve` ({}) must be strictly less than `slots.count` ({})",
                backend.slots.reserve, backend.slots.count
            )));
        }
        match (
            backend.slots.ctx_per_slot,
            backend.slots.per_slot_ctx.as_slice(),
        ) {
            (Some(ctx), []) => {
                if ctx < 16 {
                    return Err(ServingRenderError::InvalidSpec(format!(
                        "backend `{b_name}` `slots.ctxPerSlot` ({ctx}) must be >= 16"
                    )));
                }
            }
            (None, list) if !list.is_empty() => {
                if list.len() != backend.slots.count as usize {
                    return Err(ServingRenderError::InvalidSpec(format!(
                        "backend `{b_name}` `slots.perSlotCtx` length ({}) must equal `slots.count` ({})",
                        list.len(),
                        backend.slots.count
                    )));
                }
                if let Some(&small) = list.iter().find(|&&c| c < 16) {
                    return Err(ServingRenderError::InvalidSpec(format!(
                        "backend `{b_name}` `slots.perSlotCtx` entry ({small}) must be >= 16"
                    )));
                }
            }
            (Some(_), _) => {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `slots.ctxPerSlot` and `slots.perSlotCtx` are mutually exclusive"
                )));
            }
            (None, _) => {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` must specify either `slots.ctxPerSlot` or `slots.perSlotCtx`"
                )));
            }
        }

        let mut bank_host_total_mib = 0_u64;
        if let Some(bank) = backend.bank.as_ref() {
            if bank.host_mib == 0 {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `bank.hostMiB` must be >= 1 when `bank` is configured"
                )));
            }
            if backend.compute.kind == ComputeKind::Cpu && bank.hbm_mib > 0 {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` has `compute.kind: cpu` and cannot configure non-zero `bank.hbmMiB` ({})",
                    bank.hbm_mib
                )));
            }
            bank_host_total_mib = bank
                .host_mib
                .checked_add(bank.reserve_mib.unwrap_or(0))
                .ok_or_else(|| {
                    ServingRenderError::InvalidSpec(format!(
                        "backend `{b_name}` `bank.hostMiB + bank.reserveMiB` overflows u64"
                    ))
                })?;
            if bank_host_total_mib.checked_mul(MIB).is_none() {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `bank` host byte capacity overflows u64"
                )));
            }
            if bank.hbm_mib.checked_mul(MIB).is_none() {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `bank.hbmMiB` byte capacity overflows u64"
                )));
            }
            if bank.lfu_half_life == Some(0) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `bank.lfuHalfLife` must be >= 1 when specified"
                )));
            }
        }
        let cache_ram_mib = backend.prompt_cache_ram_mib.unwrap_or(0);
        if cache_ram_mib.checked_mul(MIB).is_none() {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `promptCacheRamMiB` byte capacity overflows u64"
            )));
        }
        let combined_host_mib = bank_host_total_mib
            .checked_add(cache_ram_mib)
            .ok_or_else(|| {
                ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` combined host RAM MiB (`bank` + `promptCacheRamMiB`) overflows u64"
                ))
            })?;
        if combined_host_mib.checked_mul(MIB).is_none() {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` combined host RAM byte capacity (`bank` + `promptCacheRamMiB`) overflows u64"
            )));
        }

        if let Some(disk) = backend.prompt_cache_disk.as_ref() {
            validate_absolute_host_path(
                &disk.host_path,
                &format!("backends[{b_name}].promptCacheDisk.hostPath"),
            )?;
            if disk.max_mib == 0 {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `promptCacheDisk.maxMiB` must be >= 1"
                )));
            }
            if disk.max_mib.checked_mul(MIB).is_none() {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `promptCacheDisk.maxMiB` byte capacity overflows u64"
                )));
            }
            if disk.min_free_pct >= 100 {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `promptCacheDisk.minFreePct` ({}) must be < 100",
                    disk.min_free_pct
                )));
            }
            if disk.queue == 0 {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `promptCacheDisk.queue` must be >= 1"
                )));
            }
        }

        if let Some(ep_name) = backend.expert_placement.as_deref()
            && !is_dns1123_subdomain(ep_name)
        {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `expertPlacement` `{ep_name}` must be a valid DNS-1123 name"
            )));
        }

        if let Some(rt) = backend.remote_tier.as_ref() {
            if rt.deadline_us == 0 {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `remoteTier.deadlineUs` must be > 0"
                )));
            }
            if rt.rows == Some(0) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `remoteTier.rows` must be > 0"
                )));
            }
            if let Some(host_dir) = rt.set_host_path.as_deref() {
                validate_absolute_host_path(
                    host_dir,
                    &format!("backends[{b_name}].remoteTier.setHostPath"),
                )?;
            } else if backend.expert_placement.is_none() {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `remoteTier` requires either `expertPlacement` or `remoteTier.setHostPath`"
                )));
            }
            if rt.boxes.is_empty() {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `remoteTier.boxes` must declare at least one remote box"
                )));
            }
            let mut seen_rt_boxes = BTreeSet::new();
            for (idx, ep) in rt.boxes.iter().enumerate() {
                validate_remote_box_endpoint(idx, b_name, ep)?;
                if !seen_rt_boxes.insert(ep.name.as_str()) {
                    return Err(ServingRenderError::InvalidSpec(format!(
                        "backend `{b_name}` duplicate box `{}` in `remoteTier.boxes`",
                        ep.name
                    )));
                }
            }
        }

        // `backend.router` tunes only `llm-router` scoring and health hysteresis; every
        // constraint below mirrors `llm-router`'s own config validation so a spec that
        // passes here can never CrashLoop the router on load.
        if let Some(r) = backend.router.as_ref() {
            for (field, seed) in [
                ("router.seedPrefillTokPerS", r.seed_prefill_tok_per_s),
                ("router.seedDecodeTokPerS", r.seed_decode_tok_per_s),
            ] {
                if let Some(v) = seed
                    && (!v.is_finite() || v <= 0.0)
                {
                    return Err(ServingRenderError::InvalidSpec(format!(
                        "backend `{b_name}` `{field}` ({v}) must be finite and > 0 when specified"
                    )));
                }
            }
            if let Some(n) = r.max_busy_slots
                && (n == 0 || n > backend.slots.count)
            {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `router.maxBusySlots` ({n}) must be between 1 and `slots.count` ({})",
                    backend.slots.count
                )));
            }
            if r.health_rise.is_some_and(|n| n == 0) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `router.healthRise` must be >= 1 when specified"
                )));
            }
            if r.health_fall.is_some_and(|n| n == 0) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `router.healthFall` must be >= 1 when specified"
                )));
            }
        }

        validate_positive_k8s_cpu_quantity(
            &backend.resources.cpu,
            &format!("backends[{b_name}].resources.cpu"),
        )?;
        let _ = parse_positive_k8s_memory_bytes(
            &backend.resources.memory,
            &format!("backends[{b_name}].resources.memory"),
        )?;
        if let Some(gpu) = backend.resources.gpu.as_ref() {
            if backend.compute.kind == ComputeKind::Cpu {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` has `compute.kind: cpu` and cannot request GPU resource `{}`",
                    gpu.resource
                )));
            }
            if gpu.resource != gpu.resource.trim()
                || !device_resource_matches_compute_kind(&gpu.resource, backend.compute.kind)
            {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `resources.gpu.resource` `{}` must be a valid `{}` extended device resource",
                    gpu.resource,
                    compute_kind_cli_flag(backend.compute.kind)
                )));
            }
            if gpu.count == 0 {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `resources.gpu.count` must be >= 1"
                )));
            }
        }

        if let Some(rc) = backend.runtime_class_name.as_deref()
            && !is_dns1123_subdomain(rc)
        {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `runtimeClassName` `{rc}` must be a valid DNS-1123 name"
            )));
        }
        if let Some(tols) = backend.tolerations.as_ref() {
            for (idx, tol) in tols.iter().enumerate() {
                let _ = validate_toleration(idx, b_name, tol)?;
            }
        }
        for (k, v) in &backend.pod_labels {
            if reserved_pod_label_keys.contains(k) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `podLabels` cannot override operator-managed label `{k}`"
                )));
            }
            if !is_valid_k8s_label_key(k) || !is_valid_k8s_label_value_allow_empty(v) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` `podLabels` entry `{k}: {v}` is not a valid Kubernetes label"
                )));
            }
        }

        if backend.termination_grace_period_seconds <= 0 {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `terminationGracePeriodSeconds` must be >= 1"
            )));
        }
        if !is_valid_order_id(&backend.canary.order_id) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `canary.orderId` `{}` must be 1..=128 printable non-whitespace ASCII characters",
                backend.canary.order_id
            )));
        }
        if !is_dns1123_subdomain(&backend.canary.golds) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `canary.golds` `{}` must be a valid DNS-1123 ConfigMap name",
                backend.canary.golds
            )));
        }
    }

    if let Some(router) = spec.router.as_ref() {
        let order_set: BTreeSet<&str> = router.backend_order.iter().map(String::as_str).collect();
        for backend in &spec.backends {
            if !order_set.contains(backend.name.as_str()) {
                return Err(ServingRenderError::InvalidSpec(format!(
                    "backend `{}` is missing from `spec.router.backendOrder`",
                    backend.name
                )));
            }
        }
    }

    Ok(())
}

fn build_owner_references(serving: &FweServing) -> Option<Vec<OwnerReference>> {
    let uid = serving.metadata.uid.as_deref().filter(|u| !u.is_empty())?;
    Some(vec![OwnerReference {
        api_version: FweServing::api_version(&()).into_owned(),
        kind: FweServing::kind(&()).into_owned(),
        name: serving.name_any(),
        uid: uid.to_string(),
        controller: Some(true),
        block_owner_deletion: Some(true),
    }])
}

fn build_backend_labels(
    serving_name: &str,
    backend_name: &str,
    base_name: &str,
    component: &str,
) -> BTreeMap<String, String> {
    let mut labels = BTreeMap::new();
    labels.insert(
        "app.kubernetes.io/component".to_string(),
        component.to_string(),
    );
    labels.insert(
        "app.kubernetes.io/managed-by".to_string(),
        FIELD_MANAGER.to_string(),
    );
    labels.insert("app.kubernetes.io/name".to_string(), base_name.to_string());
    labels.insert(
        label_backend_key(),
        sanitize_label_value(backend_name, "backend"),
    );
    labels.insert(
        label_serving_key(),
        sanitize_label_value(serving_name, "serving"),
    );
    labels
}

fn build_selector_labels(
    serving_name: &str,
    backend_name: &str,
    base_name: &str,
) -> BTreeMap<String, String> {
    let mut selector = BTreeMap::new();
    selector.insert("app.kubernetes.io/name".to_string(), base_name.to_string());
    selector.insert(
        label_backend_key(),
        sanitize_label_value(backend_name, "backend"),
    );
    selector.insert(
        label_serving_key(),
        sanitize_label_value(serving_name, "serving"),
    );
    selector
}

fn build_backend_annotations(serving_name: &str, backend_name: &str) -> BTreeMap<String, String> {
    let mut annotations = BTreeMap::new();
    annotations.insert(annotation_backend_name_key(), backend_name.to_string());
    annotations.insert(annotation_serving_name_key(), serving_name.to_string());
    annotations
}

/// Why a gold-table `ConfigMap` (or its embedded `golds.json`) was rejected during preflight.
#[derive(Clone, Debug, PartialEq, Eq)]
enum GoldRejection {
    /// Declared or embedded `order_id` disagrees with `canary.orderId`.
    Order {
        /// Observed arithmetic order identifier.
        observed: String,
        /// Human-readable mismatch explanation.
        detail: String,
    },
    /// Missing keys, invalid digests, or structural problems that are not order mismatches.
    Mismatch {
        /// Human-readable explanation.
        detail: String,
    },
}

fn gold_rejection_error(
    backend: &ServingBackendSpec,
    rejection: GoldRejection,
) -> ServingRenderError {
    match rejection {
        GoldRejection::Order { observed, detail } => ServingRenderError::OrderMismatch {
            backend: backend.name.clone(),
            node: backend.node.clone(),
            canary_order_id: backend.canary.order_id.clone(),
            node_order_id: observed,
            detail,
        },
        GoldRejection::Mismatch { detail } => ServingRenderError::GoldConfigMapMismatch {
            backend: backend.name.clone(),
            golds: backend.canary.golds.clone(),
            detail,
        },
    }
}

const MISSING_GOLD_KEYS_DETAIL: &str = "gold ConfigMap must declare `order_id` and `model_sha256`";

/// Validates a gold-table `ConfigMap` (`canary.golds`) against the backend's expected
/// `canary.orderId` and the `FweModel` primary shard digest, cross-checking any embedded
/// `golds.json` payload so digest comparison never runs across arithmetic orders.
///
/// The `ConfigMap` must declare `order_id` (or `orderId`) and `model_sha256` (or `modelSha256`)
/// top-level keys. When a `golds.json` entry is present, its own `order_id`, `model_sha256`, and
/// non-empty `prompts` array must agree with the top-level keys, the backend's `canary.orderId`,
/// and `FweModel.spec.files[0].sha256`.
pub fn validate_gold_config_map(
    backend: &ServingBackendSpec,
    model: &FweModel,
    gold_cm: &ConfigMap,
) -> Result<(), ServingRenderError> {
    validate_gold_config_map_inner(backend, model, gold_cm)
        .map_err(|rejection| gold_rejection_error(backend, rejection))
}

fn validate_gold_config_map_inner(
    backend: &ServingBackendSpec,
    model: &FweModel,
    gold_cm: &ConfigMap,
) -> Result<(), GoldRejection> {
    let golds_name = backend.canary.golds.as_str();
    let model_name = model.name_any();
    let mismatch = |detail: String| GoldRejection::Mismatch { detail };

    let Some(data) = gold_cm.data.as_ref() else {
        return Err(mismatch(MISSING_GOLD_KEYS_DETAIL.to_string()));
    };
    let Some(cm_order_raw) = data.get("order_id").or_else(|| data.get("orderId")) else {
        return Err(mismatch(MISSING_GOLD_KEYS_DETAIL.to_string()));
    };
    let Some(cm_sha_raw) = data.get("model_sha256").or_else(|| data.get("modelSha256")) else {
        return Err(mismatch(MISSING_GOLD_KEYS_DETAIL.to_string()));
    };

    let cm_order = cm_order_raw.trim();
    if cm_order != backend.canary.order_id {
        return Err(GoldRejection::Order {
            observed: cm_order.to_string(),
            detail: format!("gold ConfigMap `{golds_name}` declares order_id `{cm_order}`"),
        });
    }
    let primary_sha =
        normalize_sha256(&model.spec.files[0].sha256).map_err(|err| GoldRejection::Mismatch {
            detail: format!("FweModel `{model_name}` has an invalid primary shard sha256: {err}"),
        })?;
    let cm_sha = normalize_sha256(cm_sha_raw.trim()).map_err(|_| {
        mismatch(format!(
            "invalid 64-hex `model_sha256` `{}` in gold ConfigMap",
            cm_sha_raw.trim()
        ))
    })?;
    if cm_sha != primary_sha {
        return Err(mismatch(format!(
            "gold ConfigMap `model_sha256` `{cm_sha}` does not match FweModel `{model_name}` primary shard sha256 `{primary_sha}`"
        )));
    }

    if let Some(golds_json_raw) = data.get("golds.json") {
        validate_golds_json_payload(backend, golds_name, golds_json_raw, cm_order, &cm_sha)?;
    }
    Ok(())
}

fn validate_golds_json_payload(
    backend: &ServingBackendSpec,
    golds_name: &str,
    raw: &str,
    cm_order: &str,
    cm_sha: &str,
) -> Result<(), GoldRejection> {
    let mismatch = |detail: String| GoldRejection::Mismatch { detail };
    let parsed: Value = serde_json::from_str(raw).map_err(|err| {
        mismatch(format!(
            "`golds.json` in gold ConfigMap is not valid JSON: {err}"
        ))
    })?;
    let json_order = parsed
        .get("order_id")
        .or_else(|| parsed.get("orderId"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            mismatch("`golds.json` must declare `order_id` and `model_sha256`".to_string())
        })?
        .trim();
    if json_order != cm_order || json_order != backend.canary.order_id {
        return Err(GoldRejection::Order {
            observed: json_order.to_string(),
            detail: format!(
                "gold ConfigMap `{golds_name}` `golds.json` declares order_id `{json_order}`"
            ),
        });
    }
    let json_sha = parsed
        .get("model_sha256")
        .or_else(|| parsed.get("modelSha256"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            mismatch("`golds.json` must declare `order_id` and `model_sha256`".to_string())
        })?;
    let json_sha_norm = normalize_sha256(json_sha.trim())
        .map_err(|_| mismatch("invalid 64-hex `model_sha256` in `golds.json`".to_string()))?;
    if json_sha_norm != cm_sha {
        return Err(mismatch(format!(
            "`golds.json` `model_sha256` `{json_sha_norm}` does not match the gold ConfigMap top-level `model_sha256` `{cm_sha}`"
        )));
    }
    let prompts = parsed
        .get("prompts")
        .and_then(Value::as_array)
        .ok_or_else(|| mismatch("`golds.json` must declare a `prompts` array".to_string()))?;
    if prompts.is_empty() {
        return Err(mismatch(
            "`golds.json` `prompts` array must be non-empty".to_string(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn render_one_backend(
    namespace: &str,
    serving: &FweServing,
    backend: &ServingBackendSpec,
    model: &FweModel,
    root: &ModelNodeRootSpec,
    placement: Option<&FweExpertPlacement>,
    node: Option<&FweNode>,
    gold_config_map: Option<&ConfigMap>,
) -> Result<RenderedBackendResources, ServingRenderError> {
    let serving_name = serving.name_any();
    let b_name = backend.name.as_str();
    let model_name = model.name_any();
    let base_name = serving_backend_resource_name(&serving_name, b_name);
    let owner_refs = build_owner_references(serving);

    // Cross-validate `mmproj` against `FweModel.spec.files[1..]`.
    if let Some(mmproj_path) = backend.mmproj.as_deref() {
        let primary_path = &model.spec.files[0].path;
        if mmproj_path == primary_path {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `mmproj` `{mmproj_path}` cannot equal primary GGUF shard `{primary_path}`"
            )));
        }
        if !model.spec.files[1..].iter().any(|f| f.path == mmproj_path) {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` `mmproj` `{mmproj_path}` is not declared in FweModel `{model_name}` `spec.files`"
            )));
        }
    }

    // Cross-validate `snapshot`, `bank`, `expertPlacement`, and `remoteTier` against `FweModel.spec.store`.
    if model.spec.store.is_none() {
        if model.spec.snapshot.is_some() {
            return Err(ServingRenderError::InvalidModel {
                model: model_name,
                detail: "`spec.snapshot` requires `spec.store`".to_string(),
            });
        }
        if backend.bank.is_some() {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` configures expert `bank`, but FweModel `{model_name}` has no `spec.store`"
            )));
        }
        if backend.expert_placement.is_some() || backend.remote_tier.is_some() {
            return Err(ServingRenderError::InvalidSpec(format!(
                "backend `{b_name}` configures `expertPlacement` or `remoteTier`, but FweModel `{model_name}` has no `spec.store`"
            )));
        }
    }

    // Cross-validate `canary.orderId` against `FweModel.status.goldOrderIds` when populated.
    if let Some(model_st) = model.status.as_ref()
        && !model_st.gold_order_ids.is_empty()
        && !model_st
            .gold_order_ids
            .iter()
            .any(|id| id.trim() == backend.canary.order_id)
    {
        let observed = model_st.gold_order_ids.join(", ");
        return Err(ServingRenderError::OrderMismatch {
            backend: b_name.to_string(),
            node: backend.node.clone(),
            canary_order_id: backend.canary.order_id.clone(),
            node_order_id: observed.clone(),
            detail: format!(
                "FweModel `{model_name}` status.goldOrderIds [{observed}] does not include `{}`",
                backend.canary.order_id
            ),
        });
    }

    // Cross-validate against co-located gold `ConfigMap` (`canary.golds`) when present in `--from`.
    if let Some(gold_cm) = gold_config_map {
        validate_gold_config_map(backend, model, gold_cm)?;
    }

    // Cross-validate against optional `FweNode` capabilities (`vendor`, `deviceResource`, `device.orderId`, `memory`).
    let mut node_adopted_device_resource: Option<String> = None;
    if let Some(fwe_node) = node
        && let Some(node_st) = fwe_node.status.as_ref()
    {
        if let Some(want_vendor) = expected_vendor_for_kind(backend.compute.kind) {
            let node_is_probed = node_st
                .conditions
                .iter()
                .any(|c| c.type_ == CONDITION_PROBED && c.status == ConditionStatus::True)
                || node_st.driver.is_some();
            match node_st.vendor {
                Some(actual_vendor) if actual_vendor != want_vendor => {
                    return Err(ServingRenderError::NodeHardwareMismatch {
                        backend: b_name.to_string(),
                        node: backend.node.clone(),
                        detail: format!(
                            "compute.kind `{}` requires vendor `{want_vendor:?}`, but FweNode reports `{actual_vendor:?}`",
                            compute_kind_cli_flag(backend.compute.kind)
                        ),
                    });
                }
                None if node_is_probed => {
                    return Err(ServingRenderError::NodeHardwareMismatch {
                        backend: b_name.to_string(),
                        node: backend.node.clone(),
                        detail: format!(
                            "compute.kind `{}` requires an accelerator, but probed FweNode reports no GPU vendor",
                            compute_kind_cli_flag(backend.compute.kind)
                        ),
                    });
                }
                _ => {}
            }

            if let Some(node_res) = node_st.device_resource.as_deref().filter(|s| !s.is_empty()) {
                if let Some(explicit_gpu) = backend.resources.gpu.as_ref() {
                    if explicit_gpu.resource != node_res {
                        return Err(ServingRenderError::NodeHardwareMismatch {
                            backend: b_name.to_string(),
                            node: backend.node.clone(),
                            detail: format!(
                                "`resources.gpu.resource` `{}` disagrees with FweNode `deviceResource` `{node_res}`",
                                explicit_gpu.resource
                            ),
                        });
                    }
                } else if device_resource_matches_compute_kind(node_res, backend.compute.kind) {
                    node_adopted_device_resource = Some(node_res.to_string());
                } else {
                    return Err(ServingRenderError::NodeHardwareMismatch {
                        backend: b_name.to_string(),
                        node: backend.node.clone(),
                        detail: format!(
                            "FweNode `deviceResource` `{node_res}` is incompatible with compute.kind `{}`",
                            compute_kind_cli_flag(backend.compute.kind)
                        ),
                    });
                }
            }

            if let Some(node_order) = node_st
                .device
                .as_ref()
                .and_then(|d| d.order_id.as_deref())
                .filter(|s| !s.is_empty())
                && node_order != backend.canary.order_id
            {
                return Err(ServingRenderError::OrderMismatch {
                    backend: b_name.to_string(),
                    node: backend.node.clone(),
                    canary_order_id: backend.canary.order_id.clone(),
                    node_order_id: node_order.to_string(),
                    detail: format!("FweNode `{}` reports device.orderId", backend.node),
                });
            }
        }

        if let Some(mem) = node_st.memory.as_ref() {
            let req_mem_bytes = parse_positive_k8s_memory_bytes(
                &backend.resources.memory,
                &format!("backends[{b_name}].resources.memory"),
            )?;
            if req_mem_bytes > mem.system_bytes {
                return Err(ServingRenderError::NodeMemoryExceeded {
                    backend: b_name.to_string(),
                    node: backend.node.clone(),
                    requested_bytes: req_mem_bytes,
                    system_bytes: mem.system_bytes,
                    detail: format!("resources.memory `{}`", backend.resources.memory),
                });
            }
            let bank_host_mib = backend.bank.as_ref().map_or(0, |b| b.host_mib);
            let bank_reserve_mib = backend
                .bank
                .as_ref()
                .and_then(|b| b.reserve_mib)
                .unwrap_or(0);
            let cache_ram_mib = backend.prompt_cache_ram_mib.unwrap_or(0);
            let host_alloc_mib = bank_host_mib
                .checked_add(bank_reserve_mib)
                .and_then(|v| v.checked_add(cache_ram_mib))
                .ok_or_else(|| {
                    ServingRenderError::InvalidSpec(format!(
                        "backend `{b_name}` combined host RAM MiB overflows u64"
                    ))
                })?;
            let host_alloc_bytes = host_alloc_mib.checked_mul(MIB).ok_or_else(|| {
                ServingRenderError::InvalidSpec(format!(
                    "backend `{b_name}` combined host RAM byte capacity overflows u64"
                ))
            })?;
            if host_alloc_bytes > mem.system_bytes {
                return Err(ServingRenderError::NodeMemoryExceeded {
                    backend: b_name.to_string(),
                    node: backend.node.clone(),
                    requested_bytes: host_alloc_bytes,
                    system_bytes: mem.system_bytes,
                    detail: format!(
                        "bank.hostMiB ({bank_host_mib}) + bank.reserveMiB ({bank_reserve_mib}) + promptCacheRamMiB ({cache_ram_mib})"
                    ),
                });
            }
            if let Some(bank) = backend.bank.as_ref()
                && bank.hbm_mib > 0
            {
                let hbm_bytes = bank.hbm_mib.checked_mul(MIB).ok_or_else(|| {
                    ServingRenderError::InvalidSpec(format!(
                        "backend `{b_name}` `bank.hbmMiB` byte capacity overflows u64"
                    ))
                })?;
                match mem.vram_bytes {
                    Some(vram) => {
                        let device_pool_bytes = vram.saturating_add(mem.gtt_bytes.unwrap_or(0));
                        if hbm_bytes > device_pool_bytes {
                            return Err(ServingRenderError::NodeMemoryExceeded {
                                backend: b_name.to_string(),
                                node: backend.node.clone(),
                                requested_bytes: hbm_bytes,
                                system_bytes: device_pool_bytes,
                                detail: format!(
                                    "bank.hbmMiB ({}) exceeds device VRAM/GTT",
                                    bank.hbm_mib
                                ),
                            });
                        }
                        // On `amdgpu`, `gttBytes` is TTM-pinned host memory backed directly out of `systemBytes`.
                        let gtt_spill_bytes = hbm_bytes.saturating_sub(vram);
                        if gtt_spill_bytes > 0 {
                            let host_plus_gtt_bytes = host_alloc_bytes
                                .checked_add(gtt_spill_bytes)
                                .ok_or_else(|| {
                                    ServingRenderError::InvalidSpec(format!(
                                        "backend `{b_name}` combined host RAM + GTT spill byte capacity overflows u64"
                                    ))
                                })?;
                            if host_plus_gtt_bytes > mem.system_bytes {
                                return Err(ServingRenderError::NodeMemoryExceeded {
                                    backend: b_name.to_string(),
                                    node: backend.node.clone(),
                                    requested_bytes: host_plus_gtt_bytes,
                                    system_bytes: mem.system_bytes,
                                    detail: format!(
                                        "host ({host_alloc_mib} MiB) + GTT spill ({gtt_spill_bytes} bytes from bank.hbmMiB {}) exceeds systemBytes",
                                        bank.hbm_mib
                                    ),
                                });
                            }
                        }
                    }
                    None => {
                        let uma_total_bytes =
                            host_alloc_bytes.checked_add(hbm_bytes).ok_or_else(|| {
                                ServingRenderError::InvalidSpec(format!(
                                    "backend `{b_name}` combined UMA host + hbm byte capacity overflows u64"
                                ))
                            })?;
                        if uma_total_bytes > mem.system_bytes {
                            return Err(ServingRenderError::NodeMemoryExceeded {
                                backend: b_name.to_string(),
                                node: backend.node.clone(),
                                requested_bytes: uma_total_bytes,
                                system_bytes: mem.system_bytes,
                                detail: format!(
                                    "UMA host ({host_alloc_mib} MiB) + bank.hbmMiB ({}) exceeds systemBytes",
                                    bank.hbm_mib
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    // Cross-validate optional `FweExpertPlacement` and `remoteTier`.
    if let Some(ep) = placement {
        let ep_name = ep.name_any();
        validate_placement_spec(&ep.spec).map_err(|err| {
            ServingRenderError::InvalidExpertPlacement {
                placement: ep_name.clone(),
                detail: err.to_string(),
            }
        })?;
        if ep.spec.model != backend.model {
            return Err(ServingRenderError::InvalidExpertPlacement {
                placement: ep_name,
                detail: format!(
                    "targets FweModel `{}`, whereas backend `{b_name}` targets `{}`",
                    ep.spec.model, backend.model
                ),
            });
        }
        if let Some(rt) = backend.remote_tier.as_ref() {
            let declared_ep_boxes: BTreeSet<&str> =
                ep.spec.boxes.iter().map(|b| b.name.as_str()).collect();
            for rt_box in &rt.boxes {
                if !declared_ep_boxes.contains(rt_box.name.as_str()) {
                    return Err(ServingRenderError::InvalidExpertPlacement {
                        placement: ep_name,
                        detail: format!(
                            "does not declare box `{}` referenced by backend `{b_name}` `remoteTier.boxes`",
                            rt_box.name
                        ),
                    });
                }
            }
        }
    }

    // 1. Optional remote-tier `ConfigMap` (`remote.conf`).
    let mut remote_conf_sha256: Option<String> = None;
    let remote_config_map = backend.remote_tier.as_ref().map(|rt| {
        let remote_cm_name = serving_remote_config_map_name(&serving_name, b_name);
        let conf_text = render_remote_conf(rt);
        remote_conf_sha256 = Some(sha256_hex(conf_text.as_bytes()));
        let mut data = BTreeMap::new();
        data.insert("remote.conf".to_string(), conf_text);
        ConfigMap {
            metadata: ObjectMeta {
                name: Some(remote_cm_name),
                namespace: Some(namespace.to_string()),
                labels: Some(build_backend_labels(
                    &serving_name,
                    b_name,
                    &base_name,
                    COMPONENT_SERVING_REMOTE_CONFIG,
                )),
                annotations: Some(build_backend_annotations(&serving_name, b_name)),
                owner_references: owner_refs.clone(),
                ..Default::default()
            },
            data: Some(data),
            ..Default::default()
        }
    });

    // 2. Per-backend `ClusterIP` `Service`.
    let selector_labels = build_selector_labels(&serving_name, b_name, &base_name);
    let service = Service {
        metadata: ObjectMeta {
            name: Some(base_name.clone()),
            namespace: Some(namespace.to_string()),
            labels: Some(build_backend_labels(
                &serving_name,
                b_name,
                &base_name,
                COMPONENT_SERVING_BACKEND,
            )),
            annotations: Some(build_backend_annotations(&serving_name, b_name)),
            owner_references: owner_refs.clone(),
            ..Default::default()
        },
        spec: Some(ServiceSpec {
            type_: Some("ClusterIP".to_string()),
            selector: Some(selector_labels.clone()),
            ports: Some(vec![ServicePort {
                name: Some("http".to_string()),
                port: HTTP_PORT,
                protocol: Some("TCP".to_string()),
                target_port: Some(IntOrString::String("http".to_string())),
                ..Default::default()
            }]),
            ..Default::default()
        }),
        ..Default::default()
    };

    // 3. `fwe serve` CLI argument vector (zero legacy env switches).
    let mut args = vec![
        "serve".to_string(),
        format!("/models/{}", model.spec.files[0].path),
    ];
    if let Some(mmproj_path) = backend.mmproj.as_deref() {
        args.push("--mmproj".to_string());
        args.push(format!("/models/{mmproj_path}"));
    }
    args.push("--alias".to_string());
    args.push(
        backend
            .alias
            .as_deref()
            .unwrap_or(model_name.as_str())
            .to_string(),
    );
    args.push("--host".to_string());
    args.push("0.0.0.0".to_string());
    args.push("--port".to_string());
    args.push(HTTP_PORT.to_string());
    args.push("--compute".to_string());
    args.push(compute_kind_cli_flag(backend.compute.kind).to_string());
    if let Some(arch) = backend.compute.arch.as_deref() {
        args.push("--arch".to_string());
        args.push(arch.to_string());
    }
    if let Some(threads) = backend.threads {
        args.push("--threads".to_string());
        args.push(threads.to_string());
    }
    args.push("--parallel".to_string());
    args.push(backend.slots.count.to_string());
    let ctx_arg = match backend.slots.ctx_per_slot {
        Some(uniform) => uniform.to_string(),
        None => backend
            .slots
            .per_slot_ctx
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
    };
    args.push("--ctx-per-slot".to_string());
    args.push(ctx_arg);
    if backend.slots.reserve > 0 {
        args.push("--slot-reserve".to_string());
        args.push(backend.slots.reserve.to_string());
    }

    if let Some(store) = model.spec.store.as_ref() {
        args.push("--expert-store".to_string());
        args.push(format!("/store/{}", store.path));
        if let Some(snap) = model.spec.snapshot.as_ref() {
            args.push("--expert-snapshot".to_string());
            args.push(format!("/snapshot/{}", snap.path));
        }
        if let Some(bank) = backend.bank.as_ref() {
            args.push("--expert-bank-mib".to_string());
            args.push(bank.host_mib.to_string());
            if bank.hbm_mib > 0 {
                args.push("--expert-bank-hbm-mib".to_string());
                args.push(bank.hbm_mib.to_string());
            }
            if let Some(res_mib) = bank.reserve_mib {
                args.push("--expert-reserve-mib".to_string());
                args.push(res_mib.to_string());
            }
            if let Some(hl) = bank.lfu_half_life {
                args.push("--expert-lfu-half-life".to_string());
                args.push(hl.to_string());
            }
            if let Some(sc) = bank.second_chance {
                args.push("--expert-second-chance".to_string());
                args.push(sc.to_string());
            }
        }
    }

    if let Some(ram_mib) = backend.prompt_cache_ram_mib {
        args.push("--cache-ram-mib".to_string());
        args.push(ram_mib.to_string());
    }
    if let Some(disk) = backend.prompt_cache_disk.as_ref() {
        args.push("--prompt-cache-dir".to_string());
        args.push("/prompt-cache".to_string());
        args.push("--prompt-cache-mib".to_string());
        args.push(disk.max_mib.to_string());
        args.push("--prompt-cache-min-free-pct".to_string());
        args.push(disk.min_free_pct.to_string());
        args.push("--prompt-cache-queue".to_string());
        args.push(disk.queue.to_string());
    }

    let clients = serving.spec.clients.as_ref();
    if clients.and_then(|c| c.classes_secret.as_ref()).is_some() {
        args.push("--client-classes".to_string());
        args.push("/client-classes/classes.txt".to_string());
    }
    let env = if let Some(api_secret) = clients.and_then(|c| c.api_key_secret.as_ref()) {
        args.push("--api-key-env".to_string());
        args.push("FWE_API_KEY".to_string());
        let key_name = clients
            .map(|c| c.api_key_secret_key.as_str())
            .filter(|k| !k.is_empty())
            .unwrap_or(DEFAULT_API_KEY_SECRET_KEY);
        Some(vec![EnvVar {
            name: "FWE_API_KEY".to_string(),
            value: None,
            value_from: Some(EnvVarSource {
                secret_key_ref: Some(SecretKeySelector {
                    name: api_secret.clone(),
                    key: key_name.to_string(),
                    optional: Some(false),
                }),
                ..Default::default()
            }),
        }])
    } else {
        None
    };

    if backend.remote_tier.is_some() {
        args.push("--remote-experts".to_string());
        args.push("/remote/remote.conf".to_string());
    }

    // 4. Volumes & VolumeMounts.
    let mut volume_mounts = vec![VolumeMount {
        name: "models".to_string(),
        mount_path: "/models".to_string(),
        read_only: Some(true),
        ..Default::default()
    }];
    let mut volumes = vec![Volume {
        name: "models".to_string(),
        host_path: Some(HostPathVolumeSource {
            path: root.host_path.clone(),
            type_: Some("Directory".to_string()),
        }),
        ..Default::default()
    }];

    if model.spec.store.is_some() {
        let store_dir =
            root.store_host_path
                .as_ref()
                .ok_or_else(|| ServingRenderError::InvalidModel {
                    model: model_name.clone(),
                    detail: format!("node `{}` root is missing `storeHostPath`", root.node),
                })?;
        volume_mounts.push(VolumeMount {
            name: "store".to_string(),
            mount_path: "/store".to_string(),
            read_only: Some(true),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "store".to_string(),
            host_path: Some(HostPathVolumeSource {
                path: store_dir.clone(),
                type_: Some("Directory".to_string()),
            }),
            ..Default::default()
        });
    }

    if let Some(host_set_dir) = backend
        .remote_tier
        .as_ref()
        .and_then(|rt| rt.set_host_path.as_ref())
    {
        volume_mounts.push(VolumeMount {
            name: "placement".to_string(),
            mount_path: "/placement".to_string(),
            read_only: Some(true),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "placement".to_string(),
            host_path: Some(HostPathVolumeSource {
                path: host_set_dir.clone(),
                type_: Some("Directory".to_string()),
            }),
            ..Default::default()
        });
    } else if let Some(ep) = placement {
        let ep_name = ep.name_any();
        let box_names: Vec<&str> = match backend.remote_tier.as_ref() {
            Some(rt) => rt.boxes.iter().map(|b| b.name.as_str()).collect(),
            None => ep.spec.boxes.iter().map(|b| b.name.as_str()).collect(),
        };
        if !box_names.is_empty() {
            let sources: Vec<VolumeProjection> = box_names
                .into_iter()
                .map(|box_name| {
                    let cm_name = placement_set_config_map_name(&ep_name, box_name);
                    let key = placement_set_data_key(box_name);
                    VolumeProjection {
                        config_map: Some(ConfigMapProjection {
                            name: cm_name,
                            items: Some(vec![KeyToPath {
                                key: key.clone(),
                                path: key,
                                mode: None,
                            }]),
                            optional: Some(false),
                        }),
                        ..Default::default()
                    }
                })
                .collect();
            volume_mounts.push(VolumeMount {
                name: "placement".to_string(),
                mount_path: "/placement".to_string(),
                read_only: Some(true),
                ..Default::default()
            });
            volumes.push(Volume {
                name: "placement".to_string(),
                projected: Some(ProjectedVolumeSource {
                    default_mode: Some(0o444),
                    sources: Some(sources),
                }),
                ..Default::default()
            });
        }
    }

    if backend.remote_tier.is_some() {
        let remote_cm_name = serving_remote_config_map_name(&serving_name, b_name);
        volume_mounts.push(VolumeMount {
            name: "remote-config".to_string(),
            mount_path: "/remote".to_string(),
            read_only: Some(true),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "remote-config".to_string(),
            config_map: Some(ConfigMapVolumeSource {
                name: remote_cm_name,
                default_mode: Some(0o444),
                optional: Some(false),
                ..Default::default()
            }),
            ..Default::default()
        });
    }

    if model.spec.snapshot.is_some() {
        let snapshot_dir = root
            .snapshot_host_path
            .as_ref()
            .or(root.store_host_path.as_ref())
            .unwrap_or(&root.host_path);
        volume_mounts.push(VolumeMount {
            name: "snapshot".to_string(),
            mount_path: "/snapshot".to_string(),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "snapshot".to_string(),
            host_path: Some(HostPathVolumeSource {
                path: snapshot_dir.clone(),
                type_: Some("DirectoryOrCreate".to_string()),
            }),
            ..Default::default()
        });
    }

    if let Some(disk) = backend.prompt_cache_disk.as_ref() {
        volume_mounts.push(VolumeMount {
            name: "prompt-cache".to_string(),
            mount_path: "/prompt-cache".to_string(),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "prompt-cache".to_string(),
            host_path: Some(HostPathVolumeSource {
                path: disk.host_path.clone(),
                type_: Some("DirectoryOrCreate".to_string()),
            }),
            ..Default::default()
        });
    }

    if let Some(classes_sec) = clients.and_then(|c| c.classes_secret.as_ref()) {
        let classes_key = clients
            .map(|c| c.classes_secret_key.as_str())
            .filter(|k| !k.is_empty())
            .unwrap_or(DEFAULT_CLASSES_SECRET_KEY);
        volume_mounts.push(VolumeMount {
            name: "client-classes".to_string(),
            mount_path: "/client-classes".to_string(),
            read_only: Some(true),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "client-classes".to_string(),
            secret: Some(SecretVolumeSource {
                secret_name: Some(classes_sec.clone()),
                items: Some(vec![KeyToPath {
                    key: classes_key.to_string(),
                    path: "classes.txt".to_string(),
                    mode: None,
                }]),
                default_mode: Some(0o400),
                optional: Some(false),
            }),
            ..Default::default()
        });
    }

    if backend.compute.kind == ComputeKind::LevelZero {
        volume_mounts.push(VolumeMount {
            name: "dri".to_string(),
            mount_path: "/dev/dri".to_string(),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "dri".to_string(),
            host_path: Some(HostPathVolumeSource {
                path: "/dev/dri".to_string(),
                type_: Some("Directory".to_string()),
            }),
            ..Default::default()
        });
    }

    // 5. SecurityContext, Resources, Probes, RuntimeClass, and Tolerations.
    let security_context = match backend.compute.kind {
        ComputeKind::LevelZero => SecurityContext {
            privileged: Some(true),
            capabilities: Some(Capabilities {
                add: Some(vec!["IPC_LOCK".to_string(), "SYS_RESOURCE".to_string()]),
                drop: None,
            }),
            ..Default::default()
        },
        ComputeKind::Cuda | ComputeKind::Hip | ComputeKind::Cpu => SecurityContext {
            capabilities: Some(Capabilities {
                add: Some(vec!["IPC_LOCK".to_string()]),
                drop: None,
            }),
            ..Default::default()
        },
    };

    let resolved_gpu: Option<(String, u32)> = match backend.resources.gpu.as_ref() {
        Some(g) => Some((g.resource.clone(), g.count)),
        None => node_adopted_device_resource
            .map(|res| (res, 1_u32))
            .or_else(|| {
                default_device_resource_for_kind(backend.compute.kind)
                    .map(|res| (res.to_string(), 1_u32))
            }),
    };
    let mut requests = BTreeMap::new();
    requests.insert("cpu".to_string(), Quantity(backend.resources.cpu.clone()));
    requests.insert(
        "memory".to_string(),
        Quantity(backend.resources.memory.clone()),
    );
    let limits = if let Some((gpu_res, gpu_count)) = resolved_gpu {
        let q = Quantity(gpu_count.to_string());
        requests.insert(gpu_res.clone(), q.clone());
        Some(BTreeMap::from([(gpu_res, q)]))
    } else {
        None
    };

    let runtime_class_name = backend
        .runtime_class_name
        .clone()
        .or_else(|| default_runtime_class_for_kind(backend.compute.kind).map(ToString::to_string));

    let tolerations = match backend.tolerations.as_ref() {
        Some(list) if list.is_empty() => None,
        Some(list) => {
            let mut mapped = Vec::with_capacity(list.len());
            for (idx, tol) in list.iter().enumerate() {
                mapped.push(validate_toleration(idx, b_name, tol)?);
            }
            Some(mapped)
        }
        None => match backend.compute.kind {
            ComputeKind::Cuda => Some(vec![Toleration {
                key: Some("nvidia.com/gpu".to_string()),
                operator: Some("Equal".to_string()),
                value: Some("present".to_string()),
                effect: Some("NoSchedule".to_string()),
                toleration_seconds: None,
            }]),
            ComputeKind::Hip | ComputeKind::LevelZero | ComputeKind::Cpu => None,
        },
    };

    let mut pod_labels = backend.pod_labels.clone();
    pod_labels.extend(build_backend_labels(
        &serving_name,
        b_name,
        &base_name,
        COMPONENT_SERVING_BACKEND,
    ));

    let pod_annotations = remote_conf_sha256
        .map(|sha| BTreeMap::from([(annotation_remote_config_sha256_key(), sha)]));

    let replicas = match serving.spec.phase {
        ServingPhase::Parked => 0,
        ServingPhase::Canary | ServingPhase::Serving => 1,
    };

    let container = Container {
        name: CONTAINER_NAME.to_string(),
        image: Some(backend.image.clone()),
        image_pull_policy: Some("IfNotPresent".to_string()),
        command: Some(vec![
            "/bin/sh".to_string(),
            "-c".to_string(),
            ENTRYPOINT_ULIMIT_SCRIPT.to_string(),
            "fwe".to_string(),
        ]),
        args: Some(args),
        env,
        security_context: Some(security_context),
        lifecycle: Some(Lifecycle {
            pre_stop: Some(LifecycleHandler {
                exec: Some(ExecAction {
                    command: Some(vec![
                        "/bin/sh".to_string(),
                        "-c".to_string(),
                        PRESTOP_SIGINT_SCRIPT.to_string(),
                    ]),
                }),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ports: Some(vec![ContainerPort {
            name: Some("http".to_string()),
            container_port: HTTP_PORT,
            protocol: Some("TCP".to_string()),
            ..Default::default()
        }]),
        startup_probe: Some(Probe {
            http_get: Some(HTTPGetAction {
                path: Some("/health".to_string()),
                port: IntOrString::String("http".to_string()),
                ..Default::default()
            }),
            period_seconds: Some(30),
            failure_threshold: Some(120),
            ..Default::default()
        }),
        readiness_probe: Some(Probe {
            http_get: Some(HTTPGetAction {
                path: Some("/health".to_string()),
                port: IntOrString::String("http".to_string()),
                ..Default::default()
            }),
            period_seconds: Some(15),
            ..Default::default()
        }),
        resources: Some(ResourceRequirements {
            requests: Some(requests),
            limits,
            claims: None,
        }),
        volume_mounts: Some(volume_mounts),
        ..Default::default()
    };

    let (node_selector, affinity) = if is_valid_k8s_label_name_part(&backend.node) {
        (
            Some(BTreeMap::from([(
                "kubernetes.io/hostname".to_string(),
                backend.node.clone(),
            )])),
            None,
        )
    } else {
        let aff = Affinity {
            node_affinity: Some(NodeAffinity {
                required_during_scheduling_ignored_during_execution: Some(NodeSelector {
                    node_selector_terms: vec![NodeSelectorTerm {
                        match_fields: Some(vec![NodeSelectorRequirement {
                            key: "metadata.name".to_string(),
                            operator: "In".to_string(),
                            values: Some(vec![backend.node.clone()]),
                        }]),
                        ..Default::default()
                    }],
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        (None, Some(aff))
    };

    let deployment = Deployment {
        metadata: ObjectMeta {
            name: Some(base_name),
            namespace: Some(namespace.to_string()),
            labels: Some(build_backend_labels(
                &serving_name,
                b_name,
                &serving_backend_resource_name(&serving_name, b_name),
                COMPONENT_SERVING_BACKEND,
            )),
            annotations: Some(build_backend_annotations(&serving_name, b_name)),
            owner_references: owner_refs,
            ..Default::default()
        },
        spec: Some(DeploymentSpec {
            replicas: Some(replicas),
            strategy: Some(DeploymentStrategy {
                type_: Some("Recreate".to_string()),
                rolling_update: None,
            }),
            selector: LabelSelector {
                match_labels: Some(selector_labels),
                match_expressions: None,
            },
            template: PodTemplateSpec {
                metadata: Some(ObjectMeta {
                    labels: Some(pod_labels),
                    annotations: pod_annotations,
                    ..Default::default()
                }),
                spec: Some(PodSpec {
                    runtime_class_name,
                    node_selector,
                    affinity,
                    tolerations,
                    termination_grace_period_seconds: Some(
                        backend.termination_grace_period_seconds,
                    ),
                    containers: vec![container],
                    volumes: Some(volumes),
                    ..Default::default()
                }),
            },
            ..Default::default()
        }),
        ..Default::default()
    };

    Ok(RenderedBackendResources {
        backend_name: b_name.to_string(),
        remote_config_map,
        service,
        deployment,
    })
}

/// Validates and renders all backend Kubernetes objects (`ConfigMap`, `Service`, `Deployment`) for `serving`.
pub fn render_serving(
    serving: &FweServing,
    bundle: &RenderBundle,
) -> Result<Vec<RenderedBackendResources>, ServingRenderError> {
    let serving_name = serving.name_any();
    if !is_dns1123_subdomain(&serving_name) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`metadata.name` `{serving_name}` on FweServing must be a valid DNS-1123 subdomain"
        )));
    }
    let namespace = serving
        .metadata
        .namespace
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("default");
    if !is_dns1123_label(namespace) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`metadata.namespace` `{namespace}` on FweServing must be a valid DNS-1123 label"
        )));
    }

    validate_fweserving_spec(&serving.spec)?;

    let mut rendered = Vec::with_capacity(serving.spec.backends.len());
    for backend in &serving.spec.backends {
        let model_key = (namespace.to_string(), backend.model.clone());
        let model =
            bundle
                .models
                .get(&model_key)
                .ok_or_else(|| ServingRenderError::ModelNotFound {
                    namespace: namespace.to_string(),
                    model: backend.model.clone(),
                    backend: backend.name.clone(),
                })?;
        validate_fwemodel_spec(&model.spec).map_err(|err| ServingRenderError::InvalidModel {
            model: backend.model.clone(),
            detail: err.to_string(),
        })?;
        let root = model
            .spec
            .roots
            .iter()
            .find(|r| r.node == backend.node)
            .ok_or_else(|| ServingRenderError::MissingModelNodeRoot {
                model: backend.model.clone(),
                node: backend.node.clone(),
                backend: backend.name.clone(),
            })?;

        let placement = match backend.expert_placement.as_ref() {
            Some(ep_name) => {
                let ep_key = (namespace.to_string(), ep_name.clone());
                let ep = bundle.placements.get(&ep_key).ok_or_else(|| {
                    ServingRenderError::ExpertPlacementNotFound {
                        namespace: namespace.to_string(),
                        placement: ep_name.clone(),
                        backend: backend.name.clone(),
                    }
                })?;
                Some(ep)
            }
            None => None,
        };

        let node = bundle.nodes.get(&backend.node);
        let gold_cm = bundle
            .config_maps
            .get(&(namespace.to_string(), backend.canary.golds.clone()));
        rendered.push(render_one_backend(
            namespace, serving, backend, model, root, placement, node, gold_cm,
        )?);
    }

    Ok(rendered)
}

fn serialize_yaml_doc<T: Serialize>(obj: &T) -> Result<String, ServingRenderError> {
    let mut yaml = serde_saphyr::to_string(obj)
        .map_err(|e| ServingRenderError::YamlSerialize(e.to_string()))?;
    if !yaml.ends_with('\n') {
        yaml.push('\n');
    }
    Ok(yaml)
}

/// Serializes rendered backend resources into a deterministic `---\n`-separated Kubernetes YAML stream.
pub fn format_rendered_resources_yaml(
    resources: &[RenderedBackendResources],
) -> Result<String, ServingRenderError> {
    let mut docs = Vec::with_capacity(resources.len() * 3);
    for backend in resources {
        if let Some(cm) = backend.remote_config_map.as_ref() {
            docs.push(serialize_yaml_doc(cm)?);
        }
        docs.push(serialize_yaml_doc(&backend.service)?);
        docs.push(serialize_yaml_doc(&backend.deployment)?);
    }
    Ok(docs.join("---\n"))
}

fn resolve_schema_ref<'a>(schema: &'a Value, root_schema: &'a Value) -> &'a Value {
    let mut cur = schema;
    for _ in 0..8 {
        if let Some(ref_str) = cur.get("$ref").and_then(Value::as_str)
            && let Some(def_name) = ref_str
                .strip_prefix("#/$defs/")
                .or_else(|| ref_str.strip_prefix("#/definitions/"))
            && let Some(target) = root_schema
                .get("$defs")
                .and_then(|d| d.get(def_name))
                .or_else(|| root_schema.get("definitions").and_then(|d| d.get(def_name)))
        {
            cur = target;
            continue;
        }
        if let Some(all_of) = cur.get("allOf").and_then(Value::as_array)
            && let Some(first_non_null) = all_of
                .iter()
                .find(|s| s.get("type") != Some(&Value::String("null".to_string())))
        {
            cur = first_non_null;
            continue;
        }
        if let Some(any_of) = cur
            .get("anyOf")
            .or_else(|| cur.get("oneOf"))
            .and_then(Value::as_array)
            && let Some(non_null) = any_of
                .iter()
                .find(|s| s.get("type") != Some(&Value::String("null".to_string())))
        {
            cur = non_null;
            continue;
        }
        break;
    }
    cur
}

fn verify_schema_known_fields(
    val: &Value,
    schema: &Value,
    root_schema: &Value,
    field_path: &str,
) -> Result<(), String> {
    let resolved = resolve_schema_ref(schema, root_schema);
    match val {
        Value::Object(map) => {
            if let Some(props) = resolved.get("properties").and_then(Value::as_object) {
                let allow_additional = resolved
                    .get("additionalProperties")
                    .is_some_and(|ap| ap.as_bool() == Some(true) || ap.is_object());
                let additional_schema = resolved
                    .get("additionalProperties")
                    .filter(|ap| ap.is_object());
                for (k, child_val) in map {
                    let next_path = if field_path.is_empty() {
                        k.clone()
                    } else {
                        format!("{field_path}.{k}")
                    };
                    if let Some(prop_schema) = props.get(k) {
                        verify_schema_known_fields(
                            child_val,
                            prop_schema,
                            root_schema,
                            &next_path,
                        )?;
                    } else if allow_additional {
                        if let Some(add_sch) = additional_schema {
                            verify_schema_known_fields(
                                child_val,
                                add_sch,
                                root_schema,
                                &next_path,
                            )?;
                        }
                    } else {
                        return Err(format!("unknown field `{k}` at `{field_path}`"));
                    }
                }
            } else if let Some(add_sch) = resolved
                .get("additionalProperties")
                .filter(|ap| ap.is_object())
            {
                for (k, child_val) in map {
                    let next_path = if field_path.is_empty() {
                        k.clone()
                    } else {
                        format!("{field_path}.{k}")
                    };
                    verify_schema_known_fields(child_val, add_sch, root_schema, &next_path)?;
                }
            }
            Ok(())
        }
        Value::Array(items) => {
            if let Some(item_schema) = resolved.get("items") {
                for (idx, item) in items.iter().enumerate() {
                    let next_path = format!("{field_path}[{idx}]");
                    verify_schema_known_fields(item, item_schema, root_schema, &next_path)?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn build_crd_schemas_by_kind() -> Result<(BTreeMap<String, Value>, Value), ServingRenderError> {
    let mut out = BTreeMap::new();
    for crd in all_crds().into_values() {
        let kind = crd.spec.names.kind;
        if let Some(ver) = crd.spec.versions.first()
            && let Some(sch) = ver
                .schema
                .as_ref()
                .and_then(|s| s.open_api_v3_schema.as_ref())
        {
            let val = serde_json::to_value(sch)
                .map_err(|e| ServingRenderError::YamlSerialize(e.to_string()))?;
            out.insert(kind, val);
        }
    }
    let meta_schema = serde_json::to_value(schemars::schema_for!(ObjectMeta))
        .map_err(|e| ServingRenderError::YamlSerialize(e.to_string()))?;
    Ok((out, meta_schema))
}

fn validate_cr_identity(
    file_path: &Path,
    kind: &str,
    name: &str,
    namespace: Option<&str>,
) -> Result<(), ServingRenderError> {
    if name.is_empty() {
        return Err(ServingRenderError::YamlParse {
            path: file_path.to_path_buf(),
            detail: format!("{kind} is missing `metadata.name`"),
        });
    }
    if !is_dns1123_subdomain(name) {
        return Err(ServingRenderError::YamlParse {
            path: file_path.to_path_buf(),
            detail: format!("{kind} `metadata.name` `{name}` is not a valid DNS-1123 subdomain"),
        });
    }
    if let Some(ns) = namespace
        && !is_dns1123_label(ns)
    {
        return Err(ServingRenderError::YamlParse {
            path: file_path.to_path_buf(),
            detail: format!("{kind} `metadata.namespace` `{ns}` is not a valid DNS-1123 label"),
        });
    }
    Ok(())
}

fn ingest_yaml_file(
    file_path: &Path,
    crd_schemas: &BTreeMap<String, Value>,
    object_meta_schema: &Value,
    bundle: &mut RenderBundle,
) -> Result<(), ServingRenderError> {
    let content = fs::read_to_string(file_path).map_err(|err| ServingRenderError::Io {
        path: file_path.to_path_buf(),
        detail: err.to_string(),
    })?;
    let docs: Vec<Value> =
        serde_saphyr::from_multiple(&content).map_err(|err| ServingRenderError::YamlParse {
            path: file_path.to_path_buf(),
            detail: err.to_string(),
        })?;
    let target_api_version = format!("{API_GROUP}/{API_VERSION}");

    for doc in docs {
        if doc.is_null() {
            continue;
        }
        let Some(top_map) = doc.as_object() else {
            return Err(ServingRenderError::YamlParse {
                path: file_path.to_path_buf(),
                detail: "YAML document must be a mapping".to_string(),
            });
        };
        let kind_opt = top_map.get("kind").and_then(Value::as_str);
        let is_fwe_kind = matches!(
            kind_opt,
            Some("FweServing" | "FweModel" | "FweExpertPlacement" | "FweNode")
        );
        let api_version_opt = top_map.get("apiVersion").and_then(Value::as_str);
        let is_fwe_group = api_version_opt
            .is_some_and(|av| av == API_GROUP || av.starts_with(&format!("{API_GROUP}/")));

        if api_version_opt == Some("v1") && kind_opt == Some("ConfigMap") {
            for top_key in top_map.keys() {
                if !matches!(
                    top_key.as_str(),
                    "apiVersion" | "kind" | "metadata" | "immutable" | "data" | "binaryData"
                ) {
                    return Err(ServingRenderError::YamlParse {
                        path: file_path.to_path_buf(),
                        detail: format!("unknown top-level field `{top_key}` on ConfigMap"),
                    });
                }
            }
            if let Some(meta_val) = doc.get("metadata") {
                verify_schema_known_fields(
                    meta_val,
                    object_meta_schema,
                    object_meta_schema,
                    "metadata",
                )
                .map_err(|detail| ServingRenderError::YamlParse {
                    path: file_path.to_path_buf(),
                    detail,
                })?;
            }
            let mut cm: ConfigMap =
                serde_json::from_value(doc).map_err(|err| ServingRenderError::YamlParse {
                    path: file_path.to_path_buf(),
                    detail: err.to_string(),
                })?;
            let name = cm.name_any();
            let ns = cm
                .metadata
                .namespace
                .clone()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "default".to_string());
            validate_cr_identity(file_path, "ConfigMap", &name, Some(&ns))?;
            cm.metadata.namespace = Some(ns.clone());
            if bundle
                .config_maps
                .insert((ns.clone(), name.clone()), cm)
                .is_some()
            {
                return Err(ServingRenderError::DuplicateManifest {
                    kind: "ConfigMap".to_string(),
                    namespace: ns,
                    name,
                });
            }
            continue;
        }

        if api_version_opt != Some(target_api_version.as_str()) {
            if is_fwe_kind || is_fwe_group {
                let found_av = top_map
                    .get("apiVersion")
                    .map_or_else(|| "<missing>".to_string(), ToString::to_string);
                return Err(ServingRenderError::YamlParse {
                    path: file_path.to_path_buf(),
                    detail: format!(
                        "unsupported or missing apiVersion {found_av} for kind `{}`; expected `{target_api_version}`",
                        kind_opt.unwrap_or("<missing>")
                    ),
                });
            }
            continue;
        }

        for top_key in top_map.keys() {
            if !matches!(
                top_key.as_str(),
                "apiVersion" | "kind" | "metadata" | "spec" | "status"
            ) {
                return Err(ServingRenderError::YamlParse {
                    path: file_path.to_path_buf(),
                    detail: format!("unknown top-level field `{top_key}`"),
                });
            }
        }
        let kind = kind_opt.unwrap_or("").to_string();

        if let Some(meta_val) = doc.get("metadata") {
            verify_schema_known_fields(
                meta_val,
                object_meta_schema,
                object_meta_schema,
                "metadata",
            )
            .map_err(|detail| ServingRenderError::YamlParse {
                path: file_path.to_path_buf(),
                detail,
            })?;
        }

        if let Some(crd_schema) = crd_schemas.get(&kind) {
            if let Some(spec_val) = doc.get("spec")
                && let Some(spec_schema) = crd_schema.get("properties").and_then(|p| p.get("spec"))
            {
                verify_schema_known_fields(spec_val, spec_schema, crd_schema, "spec").map_err(
                    |detail| ServingRenderError::YamlParse {
                        path: file_path.to_path_buf(),
                        detail,
                    },
                )?;
            }
            if let Some(status_val) = doc.get("status")
                && !status_val.is_null()
                && let Some(status_schema) =
                    crd_schema.get("properties").and_then(|p| p.get("status"))
            {
                verify_schema_known_fields(status_val, status_schema, crd_schema, "status")
                    .map_err(|detail| ServingRenderError::YamlParse {
                        path: file_path.to_path_buf(),
                        detail,
                    })?;
            }
        }

        match kind.as_str() {
            "FweServing" => {
                let mut obj: FweServing =
                    serde_json::from_value(doc).map_err(|err| ServingRenderError::YamlParse {
                        path: file_path.to_path_buf(),
                        detail: err.to_string(),
                    })?;
                let name = obj.name_any();
                let ns = obj
                    .metadata
                    .namespace
                    .clone()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "default".to_string());
                validate_cr_identity(file_path, &kind, &name, Some(&ns))?;
                obj.metadata.namespace = Some(ns.clone());
                if bundle
                    .servings
                    .insert((ns.clone(), name.clone()), obj)
                    .is_some()
                {
                    return Err(ServingRenderError::DuplicateManifest {
                        kind,
                        namespace: ns,
                        name,
                    });
                }
            }
            "FweModel" => {
                let mut obj: FweModel =
                    serde_json::from_value(doc).map_err(|err| ServingRenderError::YamlParse {
                        path: file_path.to_path_buf(),
                        detail: err.to_string(),
                    })?;
                let name = obj.name_any();
                let ns = obj
                    .metadata
                    .namespace
                    .clone()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "default".to_string());
                validate_cr_identity(file_path, &kind, &name, Some(&ns))?;
                obj.metadata.namespace = Some(ns.clone());
                if bundle
                    .models
                    .insert((ns.clone(), name.clone()), obj)
                    .is_some()
                {
                    return Err(ServingRenderError::DuplicateManifest {
                        kind,
                        namespace: ns,
                        name,
                    });
                }
            }
            "FweExpertPlacement" => {
                let mut obj: FweExpertPlacement =
                    serde_json::from_value(doc).map_err(|err| ServingRenderError::YamlParse {
                        path: file_path.to_path_buf(),
                        detail: err.to_string(),
                    })?;
                let name = obj.name_any();
                let ns = obj
                    .metadata
                    .namespace
                    .clone()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "default".to_string());
                validate_cr_identity(file_path, &kind, &name, Some(&ns))?;
                obj.metadata.namespace = Some(ns.clone());
                if bundle
                    .placements
                    .insert((ns.clone(), name.clone()), obj)
                    .is_some()
                {
                    return Err(ServingRenderError::DuplicateManifest {
                        kind,
                        namespace: ns,
                        name,
                    });
                }
            }
            "FweNode" => {
                let obj: FweNode =
                    serde_json::from_value(doc).map_err(|err| ServingRenderError::YamlParse {
                        path: file_path.to_path_buf(),
                        detail: err.to_string(),
                    })?;
                let name = obj.name_any();
                validate_cr_identity(file_path, &kind, &name, None)?;
                if let Some(ns) = obj.metadata.namespace.as_deref() {
                    return Err(ServingRenderError::YamlParse {
                        path: file_path.to_path_buf(),
                        detail: format!(
                            "cluster-scoped FweNode `{name}` must not set `metadata.namespace` (`{ns}`)"
                        ),
                    });
                }
                if bundle.nodes.insert(name.clone(), obj).is_some() {
                    return Err(ServingRenderError::DuplicateManifest {
                        kind,
                        namespace: "<cluster>".to_string(),
                        name,
                    });
                }
            }
            other => {
                return Err(ServingRenderError::YamlParse {
                    path: file_path.to_path_buf(),
                    detail: format!("unknown kind `{other}` in API group `{API_GROUP}`"),
                });
            }
        }
    }
    Ok(())
}

/// Loads all `fwe-operator` CR manifests from a directory of `.yaml`/`.yml` files (or a single YAML file).
pub fn load_render_bundle(from_path: &Path) -> Result<RenderBundle, ServingRenderError> {
    let meta = fs::metadata(from_path).map_err(|err| ServingRenderError::Io {
        path: from_path.to_path_buf(),
        detail: err.to_string(),
    })?;
    let (crd_schemas, object_meta_schema) = build_crd_schemas_by_kind()?;
    let mut bundle = RenderBundle::default();

    if meta.is_file() {
        ingest_yaml_file(from_path, &crd_schemas, &object_meta_schema, &mut bundle)?;
        return Ok(bundle);
    }

    let mut yaml_files = Vec::new();
    for entry in fs::read_dir(from_path).map_err(|err| ServingRenderError::Io {
        path: from_path.to_path_buf(),
        detail: err.to_string(),
    })? {
        let entry = entry.map_err(|err| ServingRenderError::Io {
            path: from_path.to_path_buf(),
            detail: err.to_string(),
        })?;
        let path = entry.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with('.'))
        {
            continue;
        }
        let is_yaml = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml"));
        if !is_yaml {
            continue;
        }
        let target_meta = fs::metadata(&path).map_err(|err| ServingRenderError::Io {
            path: path.clone(),
            detail: err.to_string(),
        })?;
        if target_meta.is_file() {
            yaml_files.push(path);
        }
    }
    yaml_files.sort();

    for file_path in &yaml_files {
        ingest_yaml_file(file_path, &crd_schemas, &object_meta_schema, &mut bundle)?;
    }
    Ok(bundle)
}

/// Resolves `--serving <name>` (with optional `--namespace`) from `from_path` and renders its multi-document YAML stream.
pub fn render_serving_from_path(
    from_path: &Path,
    serving_name: &str,
    namespace: Option<&str>,
) -> Result<String, ServingRenderError> {
    let bundle = load_render_bundle(from_path)?;
    let target = if let Some(ns) = namespace {
        bundle
            .servings
            .get(&(ns.to_string(), serving_name.to_string()))
            .ok_or_else(|| ServingRenderError::ServingNotFound {
                name: serving_name.to_string(),
                namespace: Some(ns.to_string()),
            })?
    } else {
        let matches: Vec<(&String, &FweServing)> = bundle
            .servings
            .iter()
            .filter_map(|((ns, name), srv)| (name == serving_name).then_some((ns, srv)))
            .collect();
        match matches.as_slice() {
            [] => {
                return Err(ServingRenderError::ServingNotFound {
                    name: serving_name.to_string(),
                    namespace: None,
                });
            }
            [(_, sole)] => *sole,
            many => {
                let namespaces = many.iter().map(|(ns, _)| (*ns).clone()).collect();
                return Err(ServingRenderError::AmbiguousServingNamespace {
                    name: serving_name.to_string(),
                    namespaces,
                });
            }
        }
    };

    let resources = render_serving(target, &bundle)?;
    format_rendered_resources_yaml(&resources)
}

/// Container name inside operator-managed `FweServing` exactness-canary `Job` pods.
pub const CANARY_CONTAINER_NAME: &str = "canary-serving";

/// Authoritative sentinel prefix emitted before the single-line `result.json` payload by
/// operator-managed canary `Job`s so `pods/log` (which merges `canary-fwe.sh` stderr with
/// stdout) never collides with `gate.py`'s own diagnostic JSON line.
pub const CANARY_VERDICT_PREFIX: &str = "FWE-OPERATOR-CANARY-VERDICT ";

/// Default Kubernetes `JobSpec.activeDeadlineSeconds` for an exactness-canary `Job` (`30` minutes).
pub const DEFAULT_CANARY_ACTIVE_DEADLINE_SECS: i64 = 1_800;

/// Status condition type set to `True` when every backend of an `FweServing` reaches `Serving`.
pub const CONDITION_READY: &str = "Ready";

/// Status condition type set to `True` when any backend of an `FweServing` is `Failed`.
pub const CONDITION_FAILED: &str = "Failed";

/// Server-Side Apply field manager that owns `Deployment.spec.replicas` so manual
/// `kubectl scale` during maintenance windows survives reconciles that only drift templates.
const FIELD_MANAGER_SCALE: &str = "fwe-operator-scale";

/// Server-Side Apply field manager that owns only the router `Deployment` pod-template
/// checksum annotation, leaving every other field of the externally managed `llm-router`
/// `Deployment` (replicas, container args, foreign annotations) untouched.
const FIELD_MANAGER_ROUTER: &str = "fwe-operator-router";

const COMPONENT_SERVING_CANARY: &str = "serving-canary";
const MAX_CANARY_POD_LOG_BYTES: usize = 1_048_576;
const FAILURE_ORDER_MISMATCH: &str = "OrderMismatch";
const FAILURE_GOLD_CONFIG_MAP: &str = "GoldConfigMapMismatch";
const FAILURE_NODE: &str = "NodeMismatch";
const FAILURE_CANARY: &str = "CanaryFailed";
const FAILURE_SOAK: &str = "SoakFailed";

/// Annotation key recording the 16-hex FNV-1a digest of a canary `Job`'s exactness inputs.
#[must_use]
pub fn annotation_canary_spec_digest_key() -> String {
    format!("{API_GROUP}/canary-spec-digest")
}

/// Computes the deterministic, collision-free `Job` name (`<= 63` DNS-1123 label chars)
/// for the exactness canary of `(serving_name, backend_name)`.
///
/// Length-prefixed FNV-1a hashing guarantees pairs such as `("serving-a", "b-node")` and
/// `("serving", "a-b-node")` never collide in the same namespace.
#[must_use]
pub fn serving_canary_job_name(serving_name: &str, backend_name: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_feed_len_prefixed(&mut hash, serving_name);
    fnv1a_feed_len_prefixed(&mut hash, backend_name);
    let suffix = format!("{hash:016x}");

    let s_frag = sanitize_dns_fragment(serving_name, 17);
    let b_frag = sanitize_dns_fragment(backend_name, 15);
    match (s_frag.is_empty(), b_frag.is_empty()) {
        (false, false) => format!("fwe-canary-{s_frag}-{b_frag}-{suffix}"),
        (false, true) => format!("fwe-canary-{s_frag}-{suffix}"),
        (true, false) => format!("fwe-canary-{b_frag}-{suffix}"),
        (true, true) => format!("fwe-canary-{suffix}"),
    }
}

/// Computes a deterministic 16-hex FNV-1a digest of a gold `ConfigMap`'s full `.data` content
/// so editing any gold entry re-canaries every backend that references the table.
#[must_use]
pub fn gold_config_map_digest(gold_cm: &ConfigMap) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let entries = gold_cm.data.as_ref();
    fnv1a_feed_len_prefixed(&mut hash, &entries.map_or(0, BTreeMap::len).to_string());
    if let Some(data) = entries {
        for (key, value) in data {
            fnv1a_feed_len_prefixed(&mut hash, key);
            fnv1a_feed_len_prefixed(&mut hash, value);
        }
    }
    format!("{hash:016x}")
}

/// Computes a deterministic 16-hex FNV-1a digest of every canary-affecting input for one
/// backend: its serving/identity, image, compute, threads, slots, bank, `mmproj`, alias,
/// remote tier, `spec.clients` auth wiring, `canary.orderId`, `canary.golds` name, the
/// `FweModel` primary shard and store digests, and the gold `ConfigMap` content digest.
///
/// `spec.backends[].router` is deliberately excluded: it tunes only `llm-router`
/// scoring/hysteresis, never `fwe-engine` inference exactness, so editing it updates
/// the router `backends.yaml` and rolls the router `Deployment` checksum without
/// re-canarying the backend.
///
/// A recorded canary verdict is only reused while this digest matches the current inputs.
#[must_use]
pub fn canary_backend_spec_digest(
    serving: &FweServing,
    backend: &ServingBackendSpec,
    model_primary_sha256: Option<&str>,
    model_store_sha256: Option<&str>,
    golds_digest: Option<&str>,
) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_feed_len_prefixed(&mut hash, serving.name_any().as_str());
    fnv1a_feed_len_prefixed(&mut hash, serving.namespace().unwrap_or_default().as_str());
    fnv1a_feed_len_prefixed(&mut hash, &backend.name);
    fnv1a_feed_len_prefixed(&mut hash, &backend.node);
    fnv1a_feed_len_prefixed(&mut hash, &backend.model);
    fnv1a_feed_len_prefixed(&mut hash, &backend.image);
    fnv1a_feed_len_prefixed(&mut hash, compute_kind_cli_flag(backend.compute.kind));
    fnv1a_feed_len_prefixed(&mut hash, backend.compute.arch.as_deref().unwrap_or(""));
    fnv1a_feed_len_prefixed(
        &mut hash,
        &backend.threads.map_or_else(String::new, |t| t.to_string()),
    );
    fnv1a_feed_len_prefixed(&mut hash, &backend.slots.count.to_string());
    fnv1a_feed_len_prefixed(
        &mut hash,
        &backend
            .slots
            .ctx_per_slot
            .map_or_else(String::new, |c| c.to_string()),
    );
    for ctx in &backend.slots.per_slot_ctx {
        fnv1a_feed_len_prefixed(&mut hash, &ctx.to_string());
    }
    fnv1a_feed_len_prefixed(&mut hash, &backend.slots.reserve.to_string());
    if let Some(bank) = backend.bank.as_ref() {
        fnv1a_feed_len_prefixed(&mut hash, &bank.host_mib.to_string());
        fnv1a_feed_len_prefixed(&mut hash, &bank.hbm_mib.to_string());
        fnv1a_feed_len_prefixed(
            &mut hash,
            &bank.reserve_mib.map_or_else(String::new, |v| v.to_string()),
        );
        fnv1a_feed_len_prefixed(
            &mut hash,
            &bank
                .lfu_half_life
                .map_or_else(String::new, |v| v.to_string()),
        );
        fnv1a_feed_len_prefixed(
            &mut hash,
            &bank
                .second_chance
                .map_or_else(String::new, |v| v.to_string()),
        );
    } else {
        fnv1a_feed_len_prefixed(&mut hash, "bank:none");
    }
    fnv1a_feed_len_prefixed(&mut hash, backend.mmproj.as_deref().unwrap_or(""));
    fnv1a_feed_len_prefixed(&mut hash, backend.alias.as_deref().unwrap_or(""));
    fnv1a_feed_len_prefixed(
        &mut hash,
        backend
            .remote_tier
            .as_ref()
            .map_or_else(|| "remote:none".to_string(), render_remote_conf)
            .as_str(),
    );
    if let Some(clients) = serving.spec.clients.as_ref() {
        fnv1a_feed_len_prefixed(&mut hash, clients.classes_secret.as_deref().unwrap_or(""));
        fnv1a_feed_len_prefixed(&mut hash, &clients.classes_secret_key);
        fnv1a_feed_len_prefixed(&mut hash, clients.api_key_secret.as_deref().unwrap_or(""));
        fnv1a_feed_len_prefixed(&mut hash, &clients.api_key_secret_key);
    } else {
        fnv1a_feed_len_prefixed(&mut hash, "clients:none");
    }
    fnv1a_feed_len_prefixed(&mut hash, &backend.canary.order_id);
    fnv1a_feed_len_prefixed(&mut hash, &backend.canary.golds);
    fnv1a_feed_len_prefixed(&mut hash, &backend.canary.soak_hours.to_string());
    fnv1a_feed_len_prefixed(&mut hash, model_primary_sha256.unwrap_or(""));
    fnv1a_feed_len_prefixed(&mut hash, model_store_sha256.unwrap_or(""));
    fnv1a_feed_len_prefixed(&mut hash, golds_digest.unwrap_or(""));
    format!("{hash:016x}")
}

/// How the canary `Job` obtains the client bearer key(s) for `canary-fwe.sh`.
///
/// Secret values never appear in `argv` or logs: keys reach the harness through container
/// environment variables sourced from `Secret`s, and classes files are mounted read-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CanaryAuthPlan {
    /// `--no-auth`: neither `apiKeySecret` nor `classesSecret` is configured.
    None,
    /// `FWE_API_KEY` from `apiKeySecret` via `secretKeyRef`.
    ApiKeyEnv,
    /// `FWE_API_KEY` from `apiKeySecret` plus a secondary key extracted from the mounted classes file.
    ApiKeyEnvAndClasses,
    /// Both key tokens extracted from the mounted classes file (`FWE_API_KEY` + optional secondary).
    ClassesOnly,
}

fn canary_auth_plan(clients: Option<&fwe_operator_api::ServingClientsSpec>) -> CanaryAuthPlan {
    match clients {
        None => CanaryAuthPlan::None,
        Some(c) => match (c.api_key_secret.as_ref(), c.classes_secret.as_ref()) {
            (Some(_), Some(_)) => CanaryAuthPlan::ApiKeyEnvAndClasses,
            (Some(_), None) => CanaryAuthPlan::ApiKeyEnv,
            (None, Some(_)) => CanaryAuthPlan::ClassesOnly,
            (None, None) => CanaryAuthPlan::None,
        },
    }
}

/// Extracts the first and second non-empty non-`#` key tokens of the mounted classes file
/// without echoing any secret value.
const CANARY_CLASSES_EXTRACT_SNIPPET: &str = r#"k1="$(awk 'NF && $1 !~ /^#/ { print $1; exit }' /client-classes/classes.txt)"
k2="$(awk 'NF && $1 !~ /^#/ { n++; if (n == 2) { print $1; exit } }' /client-classes/classes.txt)"
"#;

fn build_canary_shell_script(service_url: &str, order_id: &str, auth: CanaryAuthPlan) -> String {
    let mut script = String::new();
    match auth {
        CanaryAuthPlan::None => {
            script.push_str("auth_args='--no-auth'\n");
        }
        CanaryAuthPlan::ApiKeyEnv => {
            script.push_str("auth_args='--api-key-env FWE_API_KEY'\n");
        }
        CanaryAuthPlan::ApiKeyEnvAndClasses => {
            script.push_str(CANARY_CLASSES_EXTRACT_SNIPPET);
            script.push_str(
                "if [ -n \"$k1\" ] && [ \"$k1\" != \"$FWE_API_KEY\" ]; then\n  FWE_SECONDARY_API_KEY=\"$k1\"\nelif [ -n \"$k2\" ] && [ \"$k2\" != \"$FWE_API_KEY\" ]; then\n  FWE_SECONDARY_API_KEY=\"$k2\"\nfi\nauth_args='--api-key-env FWE_API_KEY'\n",
            );
            script.push_str(CANARY_SECONDARY_EXPORT_SNIPPET);
        }
        CanaryAuthPlan::ClassesOnly => {
            script.push_str(CANARY_CLASSES_EXTRACT_SNIPPET);
            script.push_str(
                "FWE_API_KEY=\"$k1\"\nexport FWE_API_KEY\nif [ -n \"$k2\" ] && [ \"$k2\" != \"$FWE_API_KEY\" ]; then\n  FWE_SECONDARY_API_KEY=\"$k2\"\nfi\nauth_args='--api-key-env FWE_API_KEY'\n",
            );
            script.push_str(CANARY_SECONDARY_EXPORT_SNIPPET);
        }
    }
    let _ = write!(
        script,
        "rc=0\n/usr/local/bin/canary-fwe.sh --url {} --golds /golds --expect-order-id {} --out /tmp/canary-out $auth_args >&2 || rc=\"$?\"\n",
        sh_single_quote(service_url),
        sh_single_quote(order_id)
    );
    let _ = write!(
        script,
        "if [ -f /tmp/canary-out/result.json ]; then\n  python3 -c 'import json,sys; print({:?} + json.dumps(json.load(open(sys.argv[1])),separators=(\",\",\":\")))' /tmp/canary-out/result.json || true\nfi\nexit \"$rc\"\n",
        CANARY_VERDICT_PREFIX
    );
    script
}

const CANARY_SECONDARY_EXPORT_SNIPPET: &str = "if [ -n \"${FWE_SECONDARY_API_KEY:-}\" ]; then\n  export FWE_SECONDARY_API_KEY\n  auth_args=\"$auth_args --secondary-api-key-env FWE_SECONDARY_API_KEY\"\nfi\n";

/// Builds the exactness-canary `Job` for one backend of `serving`.
///
/// The canary talks to the backend `Service` over HTTP (no GPU resource request), mounts
/// `canary.golds` read-only at `/golds`, wires client auth exclusively through `Secret`
/// references (never `argv` or logs), and guarantees a single-line JSON verdict on stdout
/// even when `canary-fwe.sh` fails early.
pub fn build_serving_canary_job(
    serving: &FweServing,
    backend: &ServingBackendSpec,
    canary_image: Option<&str>,
    active_deadline_secs: Option<i64>,
    canary_spec_digest: &str,
) -> Result<Job, ServingRenderError> {
    let serving_name = serving.name_any();
    let b_name = backend.name.as_str();
    if serving_name.is_empty() {
        return Err(ServingRenderError::InvalidSpec(
            "`FweServing.metadata.name` must be non-empty".to_string(),
        ));
    }
    if !is_dns1123_subdomain(&serving_name) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`metadata.name` `{serving_name}` on FweServing must be a valid DNS-1123 subdomain"
        )));
    }
    let namespace = serving
        .metadata
        .namespace
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("default");
    if !is_dns1123_label(namespace) {
        return Err(ServingRenderError::InvalidSpec(format!(
            "`metadata.namespace` `{namespace}` on FweServing must be a valid DNS-1123 label"
        )));
    }
    if backend.canary.order_id.is_empty() {
        return Err(ServingRenderError::InvalidSpec(format!(
            "backend `{b_name}` `canary.orderId` must be non-empty"
        )));
    }

    let base_name = serving_backend_resource_name(&serving_name, b_name);
    let service_url = format!("http://{base_name}.{namespace}.svc:{HTTP_PORT}");
    let job_name = serving_canary_job_name(&serving_name, b_name);
    let auth = canary_auth_plan(serving.spec.clients.as_ref());
    let script = build_canary_shell_script(&service_url, &backend.canary.order_id, auth);

    let labels = build_backend_labels(&serving_name, b_name, &base_name, COMPONENT_SERVING_CANARY);
    let mut annotations = build_backend_annotations(&serving_name, b_name);
    annotations.insert(
        annotation_canary_spec_digest_key(),
        canary_spec_digest.to_string(),
    );

    let owner_references = build_owner_references(serving);

    let mut env = Vec::new();
    if matches!(
        auth,
        CanaryAuthPlan::ApiKeyEnv | CanaryAuthPlan::ApiKeyEnvAndClasses
    ) {
        let clients = serving.spec.clients.as_ref().ok_or_else(|| {
            ServingRenderError::InvalidSpec(
                "`spec.clients` must be set when `apiKeySecret` auth is planned".to_string(),
            )
        })?;
        let api_secret = clients.api_key_secret.as_ref().ok_or_else(|| {
            ServingRenderError::InvalidSpec(
                "`spec.clients.apiKeySecret` must be set for API-key canary auth".to_string(),
            )
        })?;
        let key_name = if clients.api_key_secret_key.is_empty() {
            DEFAULT_API_KEY_SECRET_KEY
        } else {
            clients.api_key_secret_key.as_str()
        };
        env.push(EnvVar {
            name: "FWE_API_KEY".to_string(),
            value: None,
            value_from: Some(EnvVarSource {
                secret_key_ref: Some(SecretKeySelector {
                    name: api_secret.clone(),
                    key: key_name.to_string(),
                    optional: Some(false),
                }),
                ..Default::default()
            }),
        });
    }

    let mut volume_mounts = vec![
        VolumeMount {
            name: "golds".to_string(),
            mount_path: "/golds".to_string(),
            read_only: Some(true),
            ..Default::default()
        },
        VolumeMount {
            name: "tmp".to_string(),
            mount_path: "/tmp".to_string(),
            ..Default::default()
        },
    ];
    let mut volumes = vec![
        Volume {
            name: "golds".to_string(),
            config_map: Some(ConfigMapVolumeSource {
                name: backend.canary.golds.clone(),
                default_mode: Some(0o444),
                optional: Some(false),
                ..Default::default()
            }),
            ..Default::default()
        },
        Volume {
            name: "tmp".to_string(),
            empty_dir: Some(EmptyDirVolumeSource::default()),
            ..Default::default()
        },
    ];
    if matches!(
        auth,
        CanaryAuthPlan::ApiKeyEnvAndClasses | CanaryAuthPlan::ClassesOnly
    ) {
        let clients = serving.spec.clients.as_ref().ok_or_else(|| {
            ServingRenderError::InvalidSpec(
                "`spec.clients` must be set when classes-file canary auth is planned".to_string(),
            )
        })?;
        let classes_sec = clients.classes_secret.as_ref().ok_or_else(|| {
            ServingRenderError::InvalidSpec(
                "`spec.clients.classesSecret` must be set for classes-file canary auth".to_string(),
            )
        })?;
        let classes_key = if clients.classes_secret_key.is_empty() {
            DEFAULT_CLASSES_SECRET_KEY
        } else {
            clients.classes_secret_key.as_str()
        };
        volume_mounts.push(VolumeMount {
            name: "client-classes".to_string(),
            mount_path: "/client-classes".to_string(),
            read_only: Some(true),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "client-classes".to_string(),
            secret: Some(SecretVolumeSource {
                secret_name: Some(classes_sec.clone()),
                items: Some(vec![KeyToPath {
                    key: classes_key.to_string(),
                    path: "classes.txt".to_string(),
                    mode: Some(0o400),
                }]),
                default_mode: Some(0o400),
                optional: Some(false),
            }),
            ..Default::default()
        });
    }

    let container = Container {
        name: CANARY_CONTAINER_NAME.to_string(),
        image: Some(canary_image.unwrap_or(&backend.image).to_string()),
        command: Some(vec!["/bin/sh".to_string(), "-c".to_string(), script]),
        env: if env.is_empty() { None } else { Some(env) },
        security_context: Some(SecurityContext {
            allow_privilege_escalation: Some(false),
            read_only_root_filesystem: Some(true),
            run_as_non_root: Some(true),
            capabilities: Some(Capabilities {
                add: None,
                drop: Some(vec!["ALL".to_string()]),
            }),
            ..Default::default()
        }),
        volume_mounts: Some(volume_mounts),
        ..Default::default()
    };

    Ok(Job {
        metadata: ObjectMeta {
            name: Some(job_name),
            namespace: Some(namespace.to_string()),
            labels: Some(labels.clone()),
            annotations: Some(annotations.clone()),
            owner_references,
            ..Default::default()
        },
        spec: Some(JobSpec {
            backoff_limit: Some(0),
            active_deadline_seconds: active_deadline_secs.filter(|&s| s > 0),
            template: PodTemplateSpec {
                metadata: Some(ObjectMeta {
                    labels: Some(labels),
                    annotations: Some(annotations),
                    ..Default::default()
                }),
                spec: Some(PodSpec {
                    restart_policy: Some("Never".to_string()),
                    automount_service_account_token: Some(false),
                    containers: vec![container],
                    volumes: Some(volumes),
                    ..Default::default()
                }),
            },
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// Structured single-line JSON verdict emitted by a canary `Job` pod (`gate.py` schema).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CanaryJobReport {
    /// Harness verdict string (`Pass`, `Fail`, or any early-failure token such as `Captured`).
    pub result: String,
    /// Optional machine-readable failure reason (for example `OrderMismatch`, `HealthTimeout`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Arithmetic `orderId` observed from the live `/props` endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_id: Option<String>,
    /// Arithmetic `orderId` the harness was told to expect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_order_id: Option<String>,
    /// Optional observed routing weights snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<String>,
    /// Number of prompt digest chains verified against the gold table.
    #[serde(default)]
    pub digests_checked: u32,
    /// Optional pod-side timestamp (ignored in favor of the controller's monotonic `now` clock).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    /// Optional human-readable summary or first mismatch report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<String>,
    /// Optional list of harness error strings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
}

/// Parses a [`CanaryJobReport`] from canary pod logs.
///
/// Operator-managed canary `Job`s emit a single authoritative [`CANARY_VERDICT_PREFIX`] line
/// sourced from `result.json`, while kubelet merges `canary-fwe.sh` stderr (which includes
/// `gate.py`'s raw JSON line) into the same pod log stream. When one or more sentinel-prefixed
/// lines appear, only sentinel lines are considered and multiple sentinel lines are rejected.
/// When no sentinel line is present (for example direct `gate.py` logs), a single bare JSON
/// report line is parsed and ambiguous multi-JSON logs are rejected.
pub fn parse_canary_job_report_from_logs(raw: &str) -> Result<CanaryJobReport, ServingRenderError> {
    if raw.len() > MAX_CANARY_POD_LOG_BYTES {
        return Err(ServingRenderError::InvalidCanaryReport(format!(
            "canary pod log size {} exceeds {} byte limit",
            raw.len(),
            MAX_CANARY_POD_LOG_BYTES
        )));
    }

    let mut sentinel_matched: Option<CanaryJobReport> = None;
    let mut saw_sentinel = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        let Some(payload) = trimmed.strip_prefix(CANARY_VERDICT_PREFIX) else {
            continue;
        };
        saw_sentinel = true;
        if sentinel_matched.is_some() {
            return Err(ServingRenderError::InvalidCanaryReport(
                "multiple sentinel canary verdict lines found in pod log".to_string(),
            ));
        }
        let report = serde_json::from_str::<CanaryJobReport>(payload.trim()).map_err(|err| {
            ServingRenderError::InvalidCanaryReport(format!(
                "invalid sentinel canary verdict JSON: {err}"
            ))
        })?;
        sentinel_matched = Some(report);
    }
    if saw_sentinel {
        return sentinel_matched.ok_or_else(|| {
            ServingRenderError::InvalidCanaryReport(
                "missing sentinel canary verdict payload".to_string(),
            )
        });
    }

    let mut matched: Option<CanaryJobReport> = None;
    let mut last_json_err: Option<String> = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        match serde_json::from_str::<CanaryJobReport>(trimmed) {
            Ok(report) => {
                if matched.is_some() {
                    return Err(ServingRenderError::InvalidCanaryReport(
                        "multiple JSON canary report lines found in pod log".to_string(),
                    ));
                }
                matched = Some(report);
            }
            Err(err) => {
                last_json_err = Some(err.to_string());
            }
        }
    }

    match matched {
        Some(report) => Ok(report),
        None => Err(ServingRenderError::InvalidCanaryReport(
            last_json_err
                .unwrap_or_else(|| "no JSON canary report line found in pod log".to_string()),
        )),
    }
}

/// Terminal classification of a parsed canary report against the backend's expected `orderId`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CanaryEvaluation {
    /// Every prompt digest matched and `/props` reported the expected arithmetic `orderId`.
    Pass {
        /// Observed `orderId` from the report.
        order_id: Option<String>,
        /// Number of prompt digest chains verified.
        digests_checked: u32,
        /// Optional human-readable harness summary.
        report: Option<String>,
    },
    /// The canary failed; `order_mismatch` distinguishes arithmetic `orderId` mismatches,
    /// which must never reach a digest comparison or the router.
    Fail {
        /// `true` when the failure was specifically an arithmetic `orderId` mismatch.
        order_mismatch: bool,
        /// Observed `orderId` from the report (when any was captured).
        order_id: Option<String>,
        /// Number of prompt digest chains verified before the failure.
        digests_checked: u32,
        /// Optional human-readable harness summary.
        report: Option<String>,
    },
}

/// Validates a parsed [`CanaryJobReport`] against `backend.canary.orderId`.
///
/// `"Captured"` is never accepted as `Pass`; a `Pass` requires `digests_checked > 0` and an
/// exact `orderId` match. Any `reason == "OrderMismatch"` or differing observed `orderId`
/// classifies as an order mismatch with `digests_checked` forced to `0`.
#[must_use]
pub fn evaluate_canary_job_report(
    report: &CanaryJobReport,
    backend: &ServingBackendSpec,
) -> CanaryEvaluation {
    let observed_order = report
        .order_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let order_matches = observed_order.as_deref() == Some(backend.canary.order_id.as_str());
    let order_mismatch = report.reason.as_deref().map(str::trim) == Some("OrderMismatch")
        || (observed_order.is_some() && !order_matches);
    if order_mismatch {
        return CanaryEvaluation::Fail {
            order_mismatch: true,
            order_id: observed_order,
            digests_checked: 0,
            report: report.report.clone(),
        };
    }
    if report.result.trim() == "Pass" && order_matches && report.digests_checked > 0 {
        return CanaryEvaluation::Pass {
            order_id: observed_order,
            digests_checked: report.digests_checked,
            report: report.report.clone(),
        };
    }
    CanaryEvaluation::Fail {
        order_mismatch: false,
        order_id: observed_order,
        digests_checked: report.digests_checked,
        report: report.report.clone(),
    }
}

/// Top-level `backends.yaml` document structure preserving unmanaged external `llm-router`
/// entries as opaque values alongside operator-rendered backend entries.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRouterBackendsDoc {
    #[serde(default)]
    backends: Vec<Value>,
}

/// One `llm-router` backend entry rendered by `fwe-operator` into `backends.yaml`.
///
/// Carries `f64` scoring fields (`seed_prefill_tok_per_s` / `seed_decode_tok_per_s`), so
/// it derives `PartialEq` without `Eq`. Every optional field stays `None` when the
/// backend declares no `spec.backends[].router`, keeping existing output byte-identical.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct RouterBackend {
    name: String,
    url: String,
    #[serde(rename = "reserve_slots")]
    reserve_slots: u32,
    signals: String,
    #[serde(
        rename = "max_busy_slots",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    max_busy_slots: Option<u32>,
    #[serde(
        rename = "seed_prefill_tok_per_s",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    seed_prefill_tok_per_s: Option<f64>,
    #[serde(
        rename = "seed_decode_tok_per_s",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    seed_decode_tok_per_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    health: Option<RouterBackendHealth>,
    capacity: RouterBackendCapacity,
}

/// `llm-router` health-check hysteresis thresholds for one backend entry; the whole
/// mapping is omitted when neither threshold is configured.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct RouterBackendHealth {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rise: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fall: Option<u32>,
}

/// Router capacity fallback fields derived from the backend slot configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct RouterBackendCapacity {
    #[serde(rename = "fallback_slots")]
    fallback_slots: u32,
    #[serde(rename = "fallback_slot_ctx")]
    fallback_slot_ctx: u32,
}

fn build_router_backend(
    serving_name: &str,
    namespace: &str,
    backend: &ServingBackendSpec,
) -> RouterBackend {
    let base_name = serving_backend_resource_name(serving_name, &backend.name);
    let fallback_slot_ctx = backend.slots.ctx_per_slot.unwrap_or_else(|| {
        backend
            .slots
            .per_slot_ctx
            .iter()
            .copied()
            .min()
            .unwrap_or_default()
    });
    let router_cfg = backend.router.as_ref();
    let health = router_cfg.and_then(|r| {
        (r.health_rise.is_some() || r.health_fall.is_some()).then_some(RouterBackendHealth {
            rise: r.health_rise,
            fall: r.health_fall,
        })
    });
    RouterBackend {
        name: backend.name.clone(),
        url: format!("http://{base_name}.{namespace}.svc:{HTTP_PORT}"),
        reserve_slots: backend.slots.reserve,
        signals: "fwe".to_string(),
        max_busy_slots: router_cfg.and_then(|r| r.max_busy_slots),
        seed_prefill_tok_per_s: router_cfg.and_then(|r| r.seed_prefill_tok_per_s),
        seed_decode_tok_per_s: router_cfg.and_then(|r| r.seed_decode_tok_per_s),
        health,
        capacity: RouterBackendCapacity {
            fallback_slots: backend.slots.count,
            fallback_slot_ctx,
        },
    }
}

fn router_entry_name(entry: &Value) -> Result<&str, String> {
    let Some(obj) = entry.as_object() else {
        return Err("each entry under `backends` must be a mapping".to_string());
    };
    let Some(name) = obj.get("name").and_then(Value::as_str) else {
        return Err("each entry under `backends` must carry a string `name`".to_string());
    };
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed != name {
        return Err("backend `name` in `backends.yaml` must be non-empty and trimmed".to_string());
    }
    Ok(name)
}

fn parse_router_backends_yaml(raw: &str) -> Result<Vec<Value>, String> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let doc: RawRouterBackendsDoc = serde_saphyr::from_str(raw).map_err(|err| err.to_string())?;
    for entry in &doc.backends {
        let _ = router_entry_name(entry)?;
    }
    Ok(doc.backends)
}

/// Computes the desired `backends.yaml` entries for one `FweServing`.
///
/// `Serving` backends come first ordered by `router.backendOrder`, then pre-existing external
/// entries (names not managed by `spec.backends` or `prev_status.backends`, preserved with all
/// their original fields intact) in their current order, then `Soaking` backends ordered by
/// `router.backendOrder`. `Parked`, `Loading`, `Canarying`, `Failed`, and removed backends of
/// this `FweServing` are excluded.
fn compute_router_backends(
    serving: &FweServing,
    states: &BTreeMap<String, BackendRolloutState>,
    managed: &BTreeSet<&str>,
    existing: &[Value],
) -> Result<Vec<Value>, String> {
    let Some(router) = serving.spec.router.as_ref() else {
        return Ok(Vec::new());
    };
    let serving_name = serving.name_any();
    let namespace = serving
        .metadata
        .namespace
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("default");
    let by_name: BTreeMap<&str, &ServingBackendSpec> = serving
        .spec
        .backends
        .iter()
        .map(|b| (b.name.as_str(), b))
        .collect();

    let mut out = Vec::new();
    for name in &router.backend_order {
        if let (Some(backend), Some(BackendRolloutState::Serving)) =
            (by_name.get(name.as_str()), states.get(name.as_str()))
        {
            let val = serde_json::to_value(build_router_backend(&serving_name, namespace, backend))
                .map_err(|err| err.to_string())?;
            out.push(val);
        }
    }
    for entry in existing {
        let name = router_entry_name(entry)?;
        if !managed.contains(name) {
            out.push(entry.clone());
        }
    }
    for name in &router.backend_order {
        if let (Some(backend), Some(BackendRolloutState::Soaking)) =
            (by_name.get(name.as_str()), states.get(name.as_str()))
        {
            let val = serde_json::to_value(build_router_backend(&serving_name, namespace, backend))
                .map_err(|err| err.to_string())?;
            out.push(val);
        }
    }
    Ok(out)
}

/// Controller configuration for [`reconcile_fweserving`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServingReconcileConfig {
    /// Optional dedicated canary container image; defaults to each backend's `image`.
    pub canary_image: Option<String>,
    /// Maximum runtime (`activeDeadlineSeconds`) for a canary `Job`; `<= 0` omits the deadline.
    pub canary_active_deadline_secs: i64,
    /// Observed router 5xx response counts per backend name used for soak health checks.
    pub observed_router_5xx: BTreeMap<String, u64>,
}

/// Action summary returned by [`reconcile_fweserving`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServingReconcileOutcome {
    /// Backend `Deployment` names newly created during this reconcile call.
    pub deployments_created: Vec<String>,
    /// Backend `Deployment` names whose `spec.replicas` was re-driven during this reconcile call.
    pub deployments_replica_patched: Vec<String>,
    /// Canary `Job` names newly created during this reconcile call.
    pub canary_jobs_scheduled: Vec<String>,
    /// Canary `Job` names deleted during this reconcile call (stale, ingested, or parked).
    pub canary_jobs_deleted: Vec<String>,
    /// Backend names whose terminal canary verdict was ingested during this reconcile call.
    pub canary_verdicts_ingested: Vec<String>,
    /// Whether the router `ConfigMap` `backends.yaml` was written during this reconcile call.
    pub router_updated: bool,
    /// Backend names of this `FweServing` present in the desired router membership.
    pub router_managed_backends: Vec<String>,
    /// Whether the router `Deployment` pod-template checksum annotation was patched during
    /// this reconcile call, triggering a rolling restart of `llm-router`.
    pub router_deployment_rolled: bool,
    /// SHA-256 of the effective `backends.yaml` payload when a non-empty membership was
    /// active this reconcile; `None` when the zero-write invariant or the empty-membership
    /// guard suppressed the router `Deployment` checksum evaluation.
    pub router_backends_sha256: Option<String>,
}

/// Fetched external resources and rendered manifests for one backend preflight.
struct BackendPreflight {
    model: FweModel,
    rendered: RenderedBackendResources,
    /// FNV-1a digest of every canary-affecting input evaluated by this preflight.
    current_digest: String,
}

/// Why preflight validation rejected a backend before any digest comparison.
enum PreflightRejection {
    /// Arithmetic `orderId` mismatch in `FweNode`, `FweModel.status.goldOrderIds`, or the gold `ConfigMap`.
    Order {
        /// Observed arithmetic order identifier.
        observed: String,
        /// Human-readable mismatch explanation.
        detail: String,
    },
    /// Gold `ConfigMap` missing keys, digest mismatch, or invalid `golds.json`.
    Gold {
        /// Human-readable explanation.
        detail: String,
    },
    /// `FweNode` vendor, device resource, memory capacity, or device `orderId` mismatch.
    Node {
        /// Human-readable explanation.
        detail: String,
    },
    /// The `canary.golds` `ConfigMap` does not exist in the namespace.
    MissingGoldConfigMap,
}

/// Preflight result for one backend: validated inputs or a rejection with the digest evaluated.
enum PreflightOutcome {
    /// Preflight passed; digest comparison and rollout may proceed.
    Ok(Box<BackendPreflight>),
    /// Preflight rejected the backend; the backend must go to `Failed` without any digest
    /// comparison and without touching the router.
    Rejected {
        /// Why preflight failed.
        rejection: PreflightRejection,
        /// Digest of the canary-affecting inputs evaluated (or partially evaluated) here.
        current_digest: String,
    },
}

/// Per-backend rollout decision computed before cluster resource and router updates.
struct BackendDecision {
    backend_name: String,
    node_name: String,
    status: ServingBackendStatus,
    /// Rendered resources to apply; `None` skips full manifest applies (render failed while Parked).
    rendered: Option<RenderedBackendResources>,
    desired_replicas: i32,
    drive_replicas: bool,
    delete_canary_job: bool,
    awaiting_model_verification: bool,
    scheduled_canary_job: Option<String>,
    deleted_stale_canary_job: Option<String>,
    ingested_canary_verdict: bool,
}

async fn fetch_cluster_facts(
    client: &Client,
    namespace: &str,
    _serving: &FweServing,
    backend: &ServingBackendSpec,
) -> Result<
    (
        FweModel,
        Option<FweExpertPlacement>,
        Option<FweNode>,
        Option<ConfigMap>,
    ),
    OperatorError,
> {
    let models_api: Api<FweModel> = Api::namespaced(client.clone(), namespace);
    let model = models_api.get_opt(&backend.model).await?.ok_or_else(|| {
        OperatorError::Reconcile(format!(
            "backend `{}` references FweModel `{}` which was not found in namespace `{namespace}`",
            backend.name, backend.model
        ))
    })?;
    let placement = match backend.expert_placement.as_deref() {
        Some(ep_name) => {
            let eps_api: Api<FweExpertPlacement> = Api::namespaced(client.clone(), namespace);
            let ep = eps_api.get_opt(ep_name).await?;
            Some(ep.ok_or_else(|| {
                OperatorError::Reconcile(format!(
                    "backend `{}` references FweExpertPlacement `{ep_name}` which was not found in namespace `{namespace}`",
                    backend.name
                ))
            })?)
        }
        None => None,
    };
    let nodes_api: Api<FweNode> = Api::all(client.clone());
    let node = nodes_api.get_opt(&backend.node).await?;
    let cms_api: Api<ConfigMap> = Api::namespaced(client.clone(), namespace);
    let gold_cm = cms_api.get_opt(&backend.canary.golds).await?;
    Ok((model, placement, node, gold_cm))
}

fn partial_canary_digest(
    serving: &FweServing,
    backend: &ServingBackendSpec,
    model: &FweModel,
    golds_digest: Option<&str>,
) -> String {
    let primary_sha = normalize_sha256(&model.spec.files[0].sha256).ok();
    let store_sha = model
        .spec
        .store
        .as_ref()
        .and_then(|s| normalize_sha256(&s.sha256).ok());
    canary_backend_spec_digest(
        serving,
        backend,
        primary_sha.as_deref(),
        store_sha.as_deref(),
        golds_digest,
    )
}

async fn preflight_backend(
    client: &Client,
    namespace: &str,
    serving: &FweServing,
    backend: &ServingBackendSpec,
) -> Result<PreflightOutcome, OperatorError> {
    let (model, placement, node, gold_cm) =
        fetch_cluster_facts(client, namespace, serving, backend).await?;
    let Some(gold_cm) = gold_cm else {
        let digest = partial_canary_digest(serving, backend, &model, None);
        return Ok(PreflightOutcome::Rejected {
            rejection: PreflightRejection::MissingGoldConfigMap,
            current_digest: digest,
        });
    };

    let Some(root) = model.spec.roots.iter().find(|r| r.node == backend.node) else {
        return Err(OperatorError::Reconcile(format!(
            "backend `{}` targets node `{}`, which is not declared in FweModel `{}` `spec.roots`",
            backend.name, backend.node, backend.model
        )));
    };
    validate_fwemodel_spec(&model.spec).map_err(|err| {
        OperatorError::Reconcile(format!("invalid FweModel `{}`: {err}", backend.model))
    })?;

    let rendered = match render_one_backend(
        namespace,
        serving,
        backend,
        &model,
        root,
        placement.as_ref(),
        node.as_ref(),
        Some(&gold_cm),
    ) {
        Ok(rendered) => rendered,
        Err(ServingRenderError::OrderMismatch {
            node_order_id,
            detail,
            ..
        }) => {
            let digest = partial_canary_digest(
                serving,
                backend,
                &model,
                Some(&gold_config_map_digest(&gold_cm)),
            );
            return Ok(PreflightOutcome::Rejected {
                rejection: PreflightRejection::Order {
                    observed: node_order_id,
                    detail,
                },
                current_digest: digest,
            });
        }
        Err(ServingRenderError::GoldConfigMapMismatch { detail, .. }) => {
            let digest = partial_canary_digest(
                serving,
                backend,
                &model,
                Some(&gold_config_map_digest(&gold_cm)),
            );
            return Ok(PreflightOutcome::Rejected {
                rejection: PreflightRejection::Gold { detail },
                current_digest: digest,
            });
        }
        Err(
            err @ (ServingRenderError::NodeHardwareMismatch { .. }
            | ServingRenderError::NodeMemoryExceeded { .. }),
        ) => {
            let digest = partial_canary_digest(
                serving,
                backend,
                &model,
                Some(&gold_config_map_digest(&gold_cm)),
            );
            return Ok(PreflightOutcome::Rejected {
                rejection: PreflightRejection::Node {
                    detail: err.to_string(),
                },
                current_digest: digest,
            });
        }
        Err(err) => return Err(OperatorError::Reconcile(err.to_string())),
    };

    let current_digest = partial_canary_digest(
        serving,
        backend,
        &model,
        Some(&gold_config_map_digest(&gold_cm)),
    );
    Ok(PreflightOutcome::Ok(Box::new(BackendPreflight {
        model,
        rendered,
        current_digest,
    })))
}

fn rejection_failure(
    serving: &FweServing,
    backend: &ServingBackendSpec,
    rejection: &PreflightRejection,
) -> (&'static str, Option<String>, String) {
    match rejection {
        PreflightRejection::Order { observed, detail } => (
            FAILURE_ORDER_MISMATCH,
            Some(observed.clone()),
            detail.clone(),
        ),
        PreflightRejection::Gold { detail } => (FAILURE_GOLD_CONFIG_MAP, None, detail.clone()),
        PreflightRejection::Node { detail } => (FAILURE_NODE, None, detail.clone()),
        PreflightRejection::MissingGoldConfigMap => (
            FAILURE_GOLD_CONFIG_MAP,
            None,
            format!(
                "gold ConfigMap `{}` was not found in namespace `{}`",
                backend.canary.golds,
                serving.namespace().unwrap_or_else(|| "default".to_string())
            ),
        ),
    }
}

fn failed_backend_status(
    serving: &FweServing,
    backend: &ServingBackendSpec,
    prev: Option<&ServingBackendStatus>,
    phase: ServingPhase,
    failure_reason: &str,
    canary: ServingCanaryStatus,
    canary_spec_digest: String,
) -> ServingBackendStatus {
    ServingBackendStatus {
        name: backend.name.clone(),
        deployment: serving_backend_resource_name(&serving.name_any(), &backend.name),
        state: BackendRolloutState::Failed,
        ready: false,
        canary: Some(canary),
        soak_started_at: None,
        in_router: false,
        last_applied_phase: Some(phase),
        canary_spec_digest: Some(canary_spec_digest),
        last_canary_job_uid: prev.and_then(|p| p.last_canary_job_uid.clone()),
        soak_baseline_restarts: None,
        soak_baseline_router_5xx: None,
        failure_reason: Some(failure_reason.to_string()),
    }
}

fn sticky_canary_fields(
    prev: Option<&ServingBackendStatus>,
) -> (Option<ServingCanaryStatus>, Option<String>, Option<String>) {
    (
        prev.and_then(|p| p.canary.clone()),
        prev.and_then(|p| p.canary_spec_digest.clone()),
        prev.and_then(|p| p.last_canary_job_uid.clone()),
    )
}

/// Kubernetes `Deployment` readiness contract for a serving backend: desired replicas above
/// zero, observed generation current, and at least one updated ready replica.
fn deployment_is_ready(dep: &Deployment) -> bool {
    let Some(spec) = dep.spec.as_ref() else {
        return false;
    };
    if spec.replicas.unwrap_or(1) <= 0 {
        return false;
    }
    let Some(status) = dep.status.as_ref() else {
        return false;
    };
    if status.observed_generation.unwrap_or(0) < dep.metadata.generation.unwrap_or(0) {
        return false;
    }
    status.ready_replicas.unwrap_or(0) >= 1 && status.updated_replicas.unwrap_or(0) >= 1
}

/// Sums container restart counts across the non-terminating pods selected by `selector_labels`.
async fn sum_backend_pod_restarts(
    client: &Client,
    namespace: &str,
    selector_labels: &BTreeMap<String, String>,
) -> Result<i32, OperatorError> {
    let selector = selector_labels
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(",");
    let pods_api: Api<Pod> = Api::namespaced(client.clone(), namespace);
    let pods = pods_api
        .list(&ListParams::default().labels(&selector))
        .await?
        .items;
    let mut total = 0_i32;
    for pod in &pods {
        if pod.metadata.deletion_timestamp.is_some() {
            continue;
        }
        if let Some(statuses) = pod
            .status
            .as_ref()
            .and_then(|s| s.container_statuses.as_ref())
        {
            for cs in statuses {
                total += cs.restart_count;
            }
        }
    }
    Ok(total)
}

async fn decide_parked_backend(
    client: &Client,
    namespace: &str,
    serving: &FweServing,
    backend: &ServingBackendSpec,
    prev: Option<&ServingBackendStatus>,
) -> Result<BackendDecision, OperatorError> {
    let base_name = serving_backend_resource_name(&serving.name_any(), &backend.name);
    let deployments_api: Api<Deployment> = Api::namespaced(client.clone(), namespace);
    let existing = deployments_api.get_opt(&base_name).await?;
    let existing_replicas = existing
        .as_ref()
        .and_then(|d| d.spec.as_ref())
        .and_then(|s| s.replicas);

    // Rendering while Parked must never block scaling to zero: on any render failure the
    // router removal has already happened, so skip resource applies for this tick.
    let rendered = match fetch_cluster_facts(client, namespace, serving, backend).await {
        Ok((model, placement, node, _gold_cm)) => {
            match model.spec.roots.iter().find(|r| r.node == backend.node) {
                Some(root) => render_one_backend(
                    namespace,
                    serving,
                    backend,
                    &model,
                    root,
                    placement.as_ref(),
                    node.as_ref(),
                    None,
                )
                .ok(),
                None => None,
            }
        }
        Err(_) => None,
    };

    let (canary, canary_spec_digest, last_canary_job_uid) = sticky_canary_fields(prev);
    Ok(BackendDecision {
        backend_name: backend.name.clone(),
        node_name: backend.node.clone(),
        status: ServingBackendStatus {
            name: backend.name.clone(),
            deployment: base_name,
            state: BackendRolloutState::Parked,
            ready: false,
            canary,
            soak_started_at: None,
            in_router: false,
            last_applied_phase: Some(ServingPhase::Parked),
            canary_spec_digest,
            last_canary_job_uid,
            soak_baseline_restarts: None,
            soak_baseline_router_5xx: None,
            failure_reason: None,
        },
        rendered,
        desired_replicas: 0,
        drive_replicas: existing_replicas != Some(0),
        delete_canary_job: true,
        awaiting_model_verification: false,
        scheduled_canary_job: None,
        deleted_stale_canary_job: None,
        ingested_canary_verdict: false,
    })
}

/// Per-backend reconcile context threaded through the rollout state-machine helpers.
struct BackendCtx<'a> {
    client: &'a Client,
    namespace: &'a str,
    serving: &'a FweServing,
    backend: &'a ServingBackendSpec,
    config: &'a ServingReconcileConfig,
    now: Timestamp,
}

fn steady_canaried_decision(
    ctx: &BackendCtx<'_>,
    prev: &ServingBackendStatus,
    preflight: &BackendPreflight,
    dep_ready: bool,
    current_restarts: i32,
) -> BackendDecision {
    let serving = ctx.serving;
    let backend = ctx.backend;
    let config = ctx.config;
    let now = ctx.now;
    let phase = serving.spec.phase;
    let in_router = serving.spec.router.is_some();
    let phase_transition = prev.last_applied_phase != Some(phase);
    let deployment_name = serving_backend_resource_name(&serving.name_any(), &backend.name);

    if prev.state == BackendRolloutState::Serving {
        let status = ServingBackendStatus {
            name: backend.name.clone(),
            deployment: deployment_name,
            state: BackendRolloutState::Serving,
            ready: dep_ready,
            canary: prev.canary.clone(),
            soak_started_at: prev.soak_started_at.clone(),
            in_router,
            last_applied_phase: Some(phase),
            canary_spec_digest: Some(preflight.current_digest.clone()),
            last_canary_job_uid: prev.last_canary_job_uid.clone(),
            soak_baseline_restarts: prev.soak_baseline_restarts,
            soak_baseline_router_5xx: prev.soak_baseline_router_5xx,
            failure_reason: None,
        };
        return BackendDecision {
            backend_name: backend.name.clone(),
            node_name: backend.node.clone(),
            status,
            rendered: Some(preflight.rendered.clone()),
            desired_replicas: 1,
            drive_replicas: phase_transition,
            delete_canary_job: false,
            awaiting_model_verification: false,
            scheduled_canary_job: None,
            deleted_stale_canary_job: None,
            ingested_canary_verdict: false,
        };
    }

    // Soaking: enforce zero-restart, zero-5xx above baseline, always-ready spill health.
    let baseline = prev.soak_baseline_restarts.unwrap_or(0);
    let stored_baseline_5xx = prev.soak_baseline_router_5xx.unwrap_or(0);
    let router_5xx = config
        .observed_router_5xx
        .get(&backend.name)
        .copied()
        .unwrap_or(stored_baseline_5xx);
    // Rebase downward when the router restarted and its monotonic counter reset below the
    // stored baseline so subsequent 5xx responses during soak are still detected immediately.
    let baseline_5xx = stored_baseline_5xx.min(router_5xx);
    let effective_baseline_5xx = Some(baseline_5xx);
    let soak_failure = if !dep_ready {
        Some("soak failed: backend Deployment has no ready replica".to_string())
    } else if current_restarts > baseline {
        Some(format!(
            "soak failed: pod container restart count {current_restarts} exceeds soak baseline {baseline}"
        ))
    } else if router_5xx > baseline_5xx {
        Some(format!(
            "soak failed: router observed {} new 5xx response(s) for this backend (count {router_5xx} exceeds baseline {baseline_5xx})",
            router_5xx - baseline_5xx
        ))
    } else {
        None
    };
    if let Some(report) = soak_failure {
        let canary = ServingCanaryStatus {
            result: CanaryResult::Fail,
            order_id: Some(backend.canary.order_id.clone()),
            digests_checked: prev.canary.as_ref().map_or(0, |c| c.digests_checked),
            at: Some(now.to_string()),
            report: Some(report),
        };
        return BackendDecision {
            backend_name: backend.name.clone(),
            node_name: backend.node.clone(),
            status: failed_backend_status(
                ctx.serving,
                ctx.backend,
                Some(prev),
                ctx.serving.spec.phase,
                FAILURE_SOAK,
                canary,
                preflight.current_digest.clone(),
            ),
            rendered: Some(preflight.rendered.clone()),
            desired_replicas: 1,
            drive_replicas: false,
            delete_canary_job: false,
            awaiting_model_verification: false,
            scheduled_canary_job: None,
            deleted_stale_canary_job: None,
            ingested_canary_verdict: false,
        };
    }

    let (started, effective_soak_started_at) = match prev
        .soak_started_at
        .as_deref()
        .and_then(|s| s.parse::<Timestamp>().ok())
    {
        Some(ts) => (ts, prev.soak_started_at.clone()),
        None => (now, Some(now.to_string())),
    };
    let elapsed = now.duration_since(started).as_secs_f64();
    let soak_secs = f64::from(backend.canary.soak_hours) * 3600.0;
    let promote =
        elapsed >= soak_secs && (serving.spec.auto_promote || phase == ServingPhase::Serving);
    let status = if promote {
        ServingBackendStatus {
            name: backend.name.clone(),
            deployment: deployment_name,
            state: BackendRolloutState::Serving,
            ready: dep_ready,
            canary: prev.canary.clone(),
            soak_started_at: None,
            in_router,
            last_applied_phase: Some(phase),
            canary_spec_digest: Some(preflight.current_digest.clone()),
            last_canary_job_uid: prev.last_canary_job_uid.clone(),
            soak_baseline_restarts: prev.soak_baseline_restarts,
            soak_baseline_router_5xx: effective_baseline_5xx,
            failure_reason: None,
        }
    } else {
        ServingBackendStatus {
            name: backend.name.clone(),
            deployment: deployment_name,
            state: BackendRolloutState::Soaking,
            ready: dep_ready,
            canary: prev.canary.clone(),
            soak_started_at: effective_soak_started_at,
            in_router,
            last_applied_phase: Some(phase),
            canary_spec_digest: Some(preflight.current_digest.clone()),
            last_canary_job_uid: prev.last_canary_job_uid.clone(),
            soak_baseline_restarts: prev.soak_baseline_restarts,
            soak_baseline_router_5xx: effective_baseline_5xx,
            failure_reason: None,
        }
    };
    BackendDecision {
        backend_name: backend.name.clone(),
        node_name: backend.node.clone(),
        status,
        rendered: Some(preflight.rendered.clone()),
        desired_replicas: 1,
        drive_replicas: phase_transition,
        delete_canary_job: false,
        awaiting_model_verification: false,
        scheduled_canary_job: None,
        deleted_stale_canary_job: None,
        ingested_canary_verdict: false,
    }
}

async fn bringup_decision(
    ctx: &BackendCtx<'_>,
    prev: Option<&ServingBackendStatus>,
    preflight: &BackendPreflight,
    dep_ready: bool,
    current_restarts: i32,
    phase_transition: bool,
) -> Result<BackendDecision, OperatorError> {
    let serving = ctx.serving;
    let backend = ctx.backend;
    let serving_name = serving.name_any();
    let phase = serving.spec.phase;
    let deployment_name = serving_backend_resource_name(&serving_name, &backend.name);

    if !dep_ready {
        let (canary, canary_spec_digest, last_canary_job_uid) = sticky_canary_fields(prev);
        return Ok(BackendDecision {
            backend_name: backend.name.clone(),
            node_name: backend.node.clone(),
            status: ServingBackendStatus {
                name: backend.name.clone(),
                deployment: deployment_name,
                state: BackendRolloutState::Loading,
                ready: false,
                canary,
                soak_started_at: None,
                in_router: false,
                last_applied_phase: Some(phase),
                canary_spec_digest,
                last_canary_job_uid,
                soak_baseline_restarts: None,
                soak_baseline_router_5xx: None,
                failure_reason: None,
            },
            rendered: Some(preflight.rendered.clone()),
            desired_replicas: 1,
            drive_replicas: phase_transition,
            delete_canary_job: true,
            awaiting_model_verification: false,
            scheduled_canary_job: None,
            deleted_stale_canary_job: None,
            ingested_canary_verdict: false,
        });
    }

    sync_canary_job(ctx, prev, preflight, current_restarts, phase_transition).await
}

async fn sync_canary_job(
    ctx: &BackendCtx<'_>,
    prev: Option<&ServingBackendStatus>,
    preflight: &BackendPreflight,
    current_restarts: i32,
    phase_transition: bool,
) -> Result<BackendDecision, OperatorError> {
    let serving = ctx.serving;
    let backend = ctx.backend;
    let namespace = ctx.namespace;
    let client = ctx.client;
    let serving_name = serving.name_any();
    let phase = serving.spec.phase;
    let deployment_name = serving_backend_resource_name(&serving_name, &backend.name);
    let canarying_status = |last_canary_job_uid: Option<String>| ServingBackendStatus {
        name: backend.name.clone(),
        deployment: deployment_name.clone(),
        state: BackendRolloutState::Canarying,
        ready: true,
        canary: None,
        soak_started_at: None,
        in_router: false,
        last_applied_phase: Some(phase),
        canary_spec_digest: None,
        last_canary_job_uid,
        soak_baseline_restarts: None,
        soak_baseline_router_5xx: None,
        failure_reason: None,
    };

    let jobs_api: Api<Job> = Api::namespaced(client.clone(), namespace);
    let job_name = serving_canary_job_name(&serving_name, &backend.name);
    let existing_job = jobs_api.get_opt(&job_name).await?;
    if let Some(ref existing) = existing_job
        && !resource_is_owned_by_serving(
            &existing.metadata,
            serving,
            COMPONENT_SERVING_CANARY,
            Some(&backend.name),
        )
    {
        return Err(OperatorError::Reconcile(format!(
            "canary Job `{job_name}` in namespace `{namespace}` exists without FweServing `{serving_name}` ownership"
        )));
    }
    if existing_job
        .as_ref()
        .is_some_and(|j| j.metadata.deletion_timestamp.is_some())
    {
        return Ok(BackendDecision {
            backend_name: backend.name.clone(),
            node_name: backend.node.clone(),
            status: canarying_status(prev.and_then(|p| p.last_canary_job_uid.clone())),
            rendered: Some(preflight.rendered.clone()),
            desired_replicas: 1,
            drive_replicas: phase_transition,
            delete_canary_job: false,
            awaiting_model_verification: false,
            scheduled_canary_job: None,
            deleted_stale_canary_job: None,
            ingested_canary_verdict: false,
        });
    }

    let digest_key = annotation_canary_spec_digest_key();
    let job_digest_matches = existing_job
        .as_ref()
        .and_then(|j| j.metadata.annotations.as_ref())
        .and_then(|a| a.get(&digest_key))
        .is_some_and(|v| v == &preflight.current_digest);
    let already_ingested = existing_job
        .as_ref()
        .and_then(|j| j.metadata.uid.as_deref())
        .is_some_and(|uid| prev.and_then(|p| p.last_canary_job_uid.as_deref()) == Some(uid));

    if existing_job.is_none() || !job_digest_matches || already_ingested {
        let mut deleted_stale = None;
        if existing_job.is_some() {
            delete_job_if_exists(&jobs_api, &job_name).await?;
            deleted_stale = Some(job_name.clone());
        }
        let job = build_serving_canary_job(
            serving,
            backend,
            ctx.config.canary_image.as_deref(),
            Some(ctx.config.canary_active_deadline_secs),
            &preflight.current_digest,
        )?;
        let scheduled_canary_job = match jobs_api.create(&PostParams::default(), &job).await {
            Ok(_) => Some(job_name),
            Err(kube::Error::Api(resp)) if resp.code == 409 => None,
            Err(err) => return Err(err.into()),
        };
        return Ok(BackendDecision {
            backend_name: backend.name.clone(),
            node_name: backend.node.clone(),
            status: canarying_status(None),
            rendered: Some(preflight.rendered.clone()),
            desired_replicas: 1,
            drive_replicas: phase_transition,
            delete_canary_job: false,
            awaiting_model_verification: false,
            scheduled_canary_job,
            deleted_stale_canary_job: deleted_stale,
            ingested_canary_verdict: false,
        });
    }

    let job = existing_job.unwrap_or_default();
    match classify_job(&job) {
        JobPhase::Running => Ok(BackendDecision {
            backend_name: backend.name.clone(),
            node_name: backend.node.clone(),
            status: canarying_status(None),
            rendered: Some(preflight.rendered.clone()),
            desired_replicas: 1,
            drive_replicas: phase_transition,
            delete_canary_job: false,
            awaiting_model_verification: false,
            scheduled_canary_job: None,
            deleted_stale_canary_job: None,
            ingested_canary_verdict: false,
        }),
        JobPhase::Succeeded | JobPhase::Failed(_) => {
            ingest_canary_verdict(ctx, &job, preflight, current_restarts, phase_transition).await
        }
    }
}

/// Classified terminal canary failure details recorded on the backend status.
struct CanaryFailure {
    order_mismatch: bool,
    order_id: Option<String>,
    digests_checked: u32,
    report: String,
    job_uid: Option<String>,
}

fn canary_fail_status(
    ctx: &BackendCtx<'_>,
    prev: Option<&ServingBackendStatus>,
    phase: ServingPhase,
    failure: CanaryFailure,
    current_digest: String,
) -> ServingBackendStatus {
    let mut status = failed_backend_status(
        ctx.serving,
        ctx.backend,
        prev,
        phase,
        if failure.order_mismatch {
            FAILURE_ORDER_MISMATCH
        } else {
            FAILURE_CANARY
        },
        ServingCanaryStatus {
            result: CanaryResult::Fail,
            order_id: failure.order_id,
            digests_checked: failure.digests_checked,
            at: Some(ctx.now.to_string()),
            report: Some(failure.report),
        },
        current_digest,
    );
    status.last_canary_job_uid = failure
        .job_uid
        .filter(|u| !u.is_empty())
        .or_else(|| prev.and_then(|p| p.last_canary_job_uid.clone()));
    status
}

async fn ingest_canary_verdict(
    ctx: &BackendCtx<'_>,
    job: &Job,
    preflight: &BackendPreflight,
    current_restarts: i32,
    phase_transition: bool,
) -> Result<BackendDecision, OperatorError> {
    let serving = ctx.serving;
    let backend = ctx.backend;
    let now = ctx.now;
    let namespace = ctx.namespace;
    let client = ctx.client;
    let serving_name = serving.name_any();
    let phase = serving.spec.phase;
    let deployment_name = serving_backend_resource_name(&serving_name, &backend.name);
    let job_name = job.name_any();
    let job_uid = job.metadata.uid.as_deref().filter(|u| !u.is_empty());
    let job_succeeded = classify_job(job) == JobPhase::Succeeded;

    let log = fetch_job_pod_log(
        client,
        namespace,
        &job_name,
        job_uid,
        CANARY_CONTAINER_NAME,
        MAX_CANARY_POD_LOG_BYTES,
    )
    .await?;
    let evaluation = match log.as_deref() {
        None => {
            if job_succeeded {
                CanaryEvaluation::Fail {
                    order_mismatch: false,
                    order_id: None,
                    digests_checked: 0,
                    report: Some(format!(
                        "completed canary Job `{job_name}` produced no pod logs"
                    )),
                }
            } else {
                CanaryEvaluation::Fail {
                    order_mismatch: false,
                    order_id: None,
                    digests_checked: 0,
                    report: Some(format!("canary Job `{job_name}` failed without a report")),
                }
            }
        }
        Some(text) => match parse_canary_job_report_from_logs(text) {
            Err(err) => CanaryEvaluation::Fail {
                order_mismatch: false,
                order_id: None,
                digests_checked: 0,
                report: Some(err.to_string()),
            },
            Ok(report) => evaluate_canary_job_report(&report, backend),
        },
    };

    match (job_succeeded, evaluation) {
        (
            true,
            CanaryEvaluation::Pass {
                order_id,
                digests_checked,
                report,
            },
        ) => {
            let promote_now = backend.canary.soak_hours == 0
                && (serving.spec.auto_promote || phase == ServingPhase::Serving);
            let baseline_router_5xx = ctx
                .config
                .observed_router_5xx
                .get(&backend.name)
                .copied()
                .unwrap_or(0);
            let status = ServingBackendStatus {
                name: backend.name.clone(),
                deployment: deployment_name,
                state: if promote_now {
                    BackendRolloutState::Serving
                } else {
                    BackendRolloutState::Soaking
                },
                ready: true,
                canary: Some(ServingCanaryStatus {
                    result: CanaryResult::Pass,
                    order_id,
                    digests_checked,
                    at: Some(now.to_string()),
                    report,
                }),
                soak_started_at: if promote_now {
                    None
                } else {
                    Some(now.to_string())
                },
                in_router: serving.spec.router.is_some(),
                last_applied_phase: Some(phase),
                canary_spec_digest: Some(preflight.current_digest.clone()),
                last_canary_job_uid: job_uid.map(ToString::to_string),
                soak_baseline_restarts: Some(current_restarts),
                soak_baseline_router_5xx: Some(baseline_router_5xx),
                failure_reason: None,
            };
            Ok(BackendDecision {
                backend_name: backend.name.clone(),
                node_name: backend.node.clone(),
                status,
                rendered: Some(preflight.rendered.clone()),
                desired_replicas: 1,
                drive_replicas: phase_transition,
                delete_canary_job: false,
                awaiting_model_verification: false,
                scheduled_canary_job: None,
                deleted_stale_canary_job: None,
                ingested_canary_verdict: true,
            })
        }
        (_, evaluation) => {
            let (order_mismatch, order_id, digests_checked, report) = match evaluation {
                CanaryEvaluation::Pass {
                    order_id,
                    digests_checked,
                    report,
                } => (false, order_id, digests_checked, report),
                CanaryEvaluation::Fail {
                    order_mismatch,
                    order_id,
                    digests_checked,
                    report,
                } => (order_mismatch, order_id, digests_checked, report),
            };
            let report = report.unwrap_or_else(|| {
                if job_succeeded {
                    "canary Job succeeded without a parseable report".to_string()
                } else {
                    "canary Job failed before producing a verdict".to_string()
                }
            });
            let status = canary_fail_status(
                ctx,
                None,
                phase,
                CanaryFailure {
                    order_mismatch,
                    order_id,
                    digests_checked,
                    report,
                    job_uid: job_uid.map(ToString::to_string),
                },
                preflight.current_digest.clone(),
            );
            Ok(BackendDecision {
                backend_name: backend.name.clone(),
                node_name: backend.node.clone(),
                status,
                rendered: Some(preflight.rendered.clone()),
                desired_replicas: 1,
                drive_replicas: phase_transition,
                delete_canary_job: false,
                awaiting_model_verification: false,
                scheduled_canary_job: None,
                deleted_stale_canary_job: None,
                ingested_canary_verdict: true,
            })
        }
    }
}

async fn decide_active_backend(
    client: &Client,
    namespace: &str,
    serving: &FweServing,
    backend: &ServingBackendSpec,
    prev: Option<&ServingBackendStatus>,
    config: &ServingReconcileConfig,
    now: Timestamp,
) -> Result<BackendDecision, OperatorError> {
    let phase = serving.spec.phase;
    let ctx = BackendCtx {
        client,
        namespace,
        serving,
        backend,
        config,
        now,
    };
    let preflight = match preflight_backend(client, namespace, serving, backend).await? {
        PreflightOutcome::Ok(preflight) => preflight,
        PreflightOutcome::Rejected {
            rejection,
            current_digest,
        } => {
            let (failure_reason, order_id, report) =
                rejection_failure(serving, backend, &rejection);
            let canary = ServingCanaryStatus {
                result: CanaryResult::Fail,
                order_id,
                digests_checked: 0,
                at: Some(now.to_string()),
                report: Some(report),
            };
            let status = failed_backend_status(
                serving,
                backend,
                prev,
                phase,
                failure_reason,
                canary,
                current_digest,
            );
            return Ok(BackendDecision {
                backend_name: backend.name.clone(),
                node_name: backend.node.clone(),
                status,
                rendered: None,
                desired_replicas: 1,
                drive_replicas: false,
                delete_canary_job: true,
                awaiting_model_verification: false,
                scheduled_canary_job: None,
                deleted_stale_canary_job: None,
                ingested_canary_verdict: false,
            });
        }
    };

    let base_name = serving_backend_resource_name(&serving.name_any(), &backend.name);
    let deployments_api: Api<Deployment> = Api::namespaced(client.clone(), namespace);
    let existing_dep = deployments_api.get_opt(&base_name).await?;
    if let Some(ref existing) = existing_dep
        && !resource_is_owned_by_serving(
            &existing.metadata,
            serving,
            COMPONENT_SERVING_BACKEND,
            Some(&backend.name),
        )
    {
        return Err(OperatorError::Reconcile(format!(
            "Deployment `{base_name}` in namespace `{namespace}` exists without FweServing `{}` backend `{}` ownership",
            serving.name_any(),
            backend.name
        )));
    }
    let dep_ready = existing_dep.as_ref().is_some_and(deployment_is_ready);
    let selector_labels = build_selector_labels(&serving.name_any(), &backend.name, &base_name);
    let current_restarts = sum_backend_pod_restarts(client, namespace, &selector_labels).await?;

    let prev_state = prev.map_or(BackendRolloutState::Parked, |p| p.state);
    let phase_transition = prev.and_then(|p| p.last_applied_phase) != Some(phase);
    let digest_matches = prev.and_then(|p| p.canary_spec_digest.as_deref())
        == Some(preflight.current_digest.as_str());
    let canary_passed =
        prev.and_then(|p| p.canary.as_ref()).map(|c| c.result) == Some(CanaryResult::Pass);

    // An already-canaried Soaking or Serving backend whose exactness inputs are unchanged
    // stays up even if `FweModel` re-verification temporarily goes pending (for example
    // after a file mtime touch); `FweModelUnverifiedWhileServing` alerts the operator to
    // park and re-verify without dropping live traffic ungracefully.
    if matches!(
        prev_state,
        BackendRolloutState::Soaking | BackendRolloutState::Serving
    ) && digest_matches
        && canary_passed
        && let Some(prev_st) = prev
    {
        return Ok(steady_canaried_decision(
            &ctx,
            prev_st,
            &preflight,
            dep_ready,
            current_restarts,
        ));
    }

    // Model verification gate (bring-up only): keep the serving Deployment at zero replicas
    // while the FweModel verification Job may still run on the same node, so store loading
    // never competes with shard hashing for RAM. Leave `last_applied_phase` as `None` until
    // model verification passes so the `0 -> 1` bring-up scale fires on the first verified
    // tick without re-driving replicas on subsequent ticks of the same phase.
    let model_verified = preflight.model.status.as_ref().is_some_and(|st| {
        st.nodes
            .iter()
            .any(|n| n.node == backend.node && n.verified)
    });
    if !model_verified {
        let (canary, canary_spec_digest, last_canary_job_uid) = sticky_canary_fields(prev);
        return Ok(BackendDecision {
            backend_name: backend.name.clone(),
            node_name: backend.node.clone(),
            status: ServingBackendStatus {
                name: backend.name.clone(),
                deployment: base_name,
                state: BackendRolloutState::Loading,
                ready: false,
                canary,
                soak_started_at: None,
                in_router: false,
                last_applied_phase: None,
                canary_spec_digest,
                last_canary_job_uid,
                soak_baseline_restarts: None,
                soak_baseline_router_5xx: None,
                failure_reason: None,
            },
            rendered: Some(preflight.rendered.clone()),
            desired_replicas: 0,
            drive_replicas: true,
            delete_canary_job: true,
            awaiting_model_verification: true,
            scheduled_canary_job: None,
            deleted_stale_canary_job: None,
            ingested_canary_verdict: false,
        });
    }

    if prev_state == BackendRolloutState::Failed
        && digest_matches
        && !phase_transition
        && let Some(prev_st) = prev
    {
        let existing_replicas = existing_dep
            .as_ref()
            .and_then(|d| d.spec.as_ref())
            .and_then(|s| s.replicas)
            .unwrap_or(1);
        return Ok(BackendDecision {
            backend_name: backend.name.clone(),
            node_name: backend.node.clone(),
            status: ServingBackendStatus {
                name: backend.name.clone(),
                deployment: base_name,
                state: BackendRolloutState::Failed,
                ready: dep_ready,
                canary: prev_st.canary.clone(),
                soak_started_at: prev_st.soak_started_at.clone(),
                in_router: false,
                last_applied_phase: Some(phase),
                canary_spec_digest: Some(preflight.current_digest.clone()),
                last_canary_job_uid: prev_st.last_canary_job_uid.clone(),
                soak_baseline_restarts: prev_st.soak_baseline_restarts,
                soak_baseline_router_5xx: prev_st.soak_baseline_router_5xx,
                failure_reason: prev_st.failure_reason.clone(),
            },
            rendered: Some(preflight.rendered.clone()),
            desired_replicas: existing_replicas,
            drive_replicas: false,
            delete_canary_job: false,
            awaiting_model_verification: false,
            scheduled_canary_job: None,
            deleted_stale_canary_job: None,
            ingested_canary_verdict: false,
        });
    }

    bringup_decision(
        &ctx,
        prev,
        &preflight,
        dep_ready,
        current_restarts,
        phase_transition,
    )
    .await
}

async fn apply_config_map_object(
    client: &Client,
    namespace: &str,
    cm: &ConfigMap,
) -> Result<(), OperatorError> {
    let api: Api<ConfigMap> = Api::namespaced(client.clone(), namespace);
    let name = cm.name_any();
    api.patch(
        &name,
        &PatchParams::apply(FIELD_MANAGER).force(),
        &Patch::Apply(cm),
    )
    .await?;
    Ok(())
}

async fn delete_config_map_if_exists(
    api: &Api<ConfigMap>,
    name: &str,
) -> Result<(), OperatorError> {
    match api.delete(name, &DeleteParams::default()).await {
        Ok(_) => Ok(()),
        Err(kube::Error::Api(resp)) if resp.code == 404 => Ok(()),
        Err(err) => Err(err.into()),
    }
}

async fn patch_deployment_replicas(
    api: &Api<Deployment>,
    name: &str,
    replicas: i32,
) -> Result<(), OperatorError> {
    let body = serde_json::json!({
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": { "name": name },
        "spec": { "replicas": replicas },
    });
    api.patch(
        name,
        &PatchParams::apply(FIELD_MANAGER_SCALE).force(),
        &Patch::Apply(&body),
    )
    .await?;
    Ok(())
}

async fn upsert_backend_deployment(
    client: &Client,
    namespace: &str,
    serving: &FweServing,
    rendered: &RenderedBackendResources,
    desired_replicas: i32,
    drive_replicas: bool,
    outcome: &mut ServingReconcileOutcome,
) -> Result<(), OperatorError> {
    let backend_name = rendered.backend_name.as_str();
    let deployment = &rendered.deployment;
    let api: Api<Deployment> = Api::namespaced(client.clone(), namespace);
    let name = deployment.name_any();
    match api.get_opt(&name).await? {
        None => {
            let mut fresh = deployment.clone();
            if let Some(spec) = fresh.spec.as_mut() {
                spec.replicas = Some(desired_replicas);
            }
            api.create(
                &PostParams {
                    field_manager: Some(FIELD_MANAGER_SCALE.to_string()),
                    ..PostParams::default()
                },
                &fresh,
            )
            .await?;
            outcome.deployments_created.push(name);
        }
        Some(current) => {
            if !resource_is_owned_by_serving(
                &current.metadata,
                serving,
                COMPONENT_SERVING_BACKEND,
                Some(backend_name),
            ) {
                return Err(OperatorError::Reconcile(format!(
                    "Deployment `{name}` in namespace `{namespace}` exists without FweServing `{}` backend `{backend_name}` ownership",
                    serving.name_any()
                )));
            }
            let mut desired = deployment.clone();
            if let Some(spec) = desired.spec.as_mut() {
                spec.replicas = None;
            }
            api.patch(
                &name,
                &PatchParams::apply(FIELD_MANAGER).force(),
                &Patch::Apply(&desired),
            )
            .await?;
            let current_replicas = current.spec.as_ref().and_then(|s| s.replicas);
            if drive_replicas && current_replicas != Some(desired_replicas) {
                patch_deployment_replicas(&api, &name, desired_replicas).await?;
                outcome.deployments_replica_patched.push(name);
            }
        }
    }
    Ok(())
}

fn resource_backend_name(meta: &ObjectMeta) -> Option<&str> {
    let ann_key = annotation_backend_name_key();
    if let Some(v) = meta
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_key))
        .filter(|s| !s.is_empty())
    {
        return Some(v.as_str());
    }
    let lbl_key = label_backend_key();
    meta.labels
        .as_ref()
        .and_then(|l| l.get(&lbl_key))
        .filter(|s| !s.is_empty())
        .map(String::as_str)
}

fn resource_is_owned_by_serving(
    meta: &ObjectMeta,
    serving: &FweServing,
    expected_component: &str,
    expected_backend: Option<&str>,
) -> bool {
    let serving_name = serving.name_any();
    let serving_uid = serving.metadata.uid.as_deref().unwrap_or("");
    let kind = FweServing::kind(&());
    let api_version = FweServing::api_version(&());

    let component_ok = meta
        .labels
        .as_ref()
        .and_then(|l| l.get("app.kubernetes.io/component"))
        .map(String::as_str)
        == Some(expected_component);
    if !component_ok {
        return false;
    }

    if let Some(owners) = meta.owner_references.as_ref() {
        let matching: Vec<&OwnerReference> = owners
            .iter()
            .filter(|o| o.kind == kind.as_ref() && o.api_version == api_version.as_ref())
            .collect();
        if !matching.is_empty() {
            let owner_ok = matching.iter().any(|o| {
                o.name == serving_name && (serving_uid.is_empty() || o.uid == serving_uid)
            });
            if !owner_ok {
                return false;
            }
            return match expected_backend {
                Some(b) => resource_backend_name(meta) == Some(b),
                None => true,
            };
        }
    }

    if !serving_uid.is_empty() {
        return false;
    }

    let managed_ok = meta
        .labels
        .as_ref()
        .and_then(|l| l.get("app.kubernetes.io/managed-by"))
        .map(String::as_str)
        == Some(FIELD_MANAGER);
    if !managed_ok {
        return false;
    }
    let ann_serving_key = annotation_serving_name_key();
    let serving_matches = meta
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_serving_key))
        .is_some_and(|v| v == &serving_name);
    if !serving_matches {
        return false;
    }
    match expected_backend {
        Some(b) => resource_backend_name(meta) == Some(b),
        None => true,
    }
}

async fn apply_owned_remote_config_map(
    client: &Client,
    namespace: &str,
    serving: &FweServing,
    backend_name: &str,
    cm: &ConfigMap,
) -> Result<(), OperatorError> {
    let api: Api<ConfigMap> = Api::namespaced(client.clone(), namespace);
    let name = cm.name_any();
    if let Some(existing) = api.get_opt(&name).await?
        && !resource_is_owned_by_serving(
            &existing.metadata,
            serving,
            COMPONENT_SERVING_REMOTE_CONFIG,
            Some(backend_name),
        )
    {
        return Err(OperatorError::Reconcile(format!(
            "remote ConfigMap `{name}` in namespace `{namespace}` exists without FweServing `{}` backend `{backend_name}` ownership",
            serving.name_any()
        )));
    }
    apply_config_map_object(client, namespace, cm).await
}

async fn apply_rendered_resources(
    client: &Client,
    namespace: &str,
    serving: &FweServing,
    rendered: &RenderedBackendResources,
    desired_replicas: i32,
    drive_replicas: bool,
    outcome: &mut ServingReconcileOutcome,
) -> Result<(), OperatorError> {
    let serving_name = serving.name_any();
    if let Some(cm) = rendered.remote_config_map.as_ref() {
        apply_owned_remote_config_map(client, namespace, serving, &rendered.backend_name, cm)
            .await?;
    } else {
        let stale_remote = serving_remote_config_map_name(&serving_name, &rendered.backend_name);
        let cms_api: Api<ConfigMap> = Api::namespaced(client.clone(), namespace);
        if let Some(existing_cm) = cms_api.get_opt(&stale_remote).await?
            && resource_is_owned_by_serving(
                &existing_cm.metadata,
                serving,
                COMPONENT_SERVING_REMOTE_CONFIG,
                Some(&rendered.backend_name),
            )
        {
            delete_config_map_if_exists(&cms_api, &stale_remote).await?;
        }
    }
    apply_service_object(
        client,
        namespace,
        serving,
        &rendered.backend_name,
        &rendered.service,
    )
    .await?;
    upsert_backend_deployment(
        client,
        namespace,
        serving,
        rendered,
        desired_replicas,
        drive_replicas,
        outcome,
    )
    .await
}

async fn apply_service_object(
    client: &Client,
    namespace: &str,
    serving: &FweServing,
    backend_name: &str,
    service: &Service,
) -> Result<(), OperatorError> {
    let api: Api<Service> = Api::namespaced(client.clone(), namespace);
    let name = service.name_any();
    if let Some(existing) = api.get_opt(&name).await?
        && !resource_is_owned_by_serving(
            &existing.metadata,
            serving,
            COMPONENT_SERVING_BACKEND,
            Some(backend_name),
        )
    {
        return Err(OperatorError::Reconcile(format!(
            "Service `{name}` in namespace `{namespace}` exists without FweServing `{}` backend `{backend_name}` ownership",
            serving.name_any()
        )));
    }
    api.patch(
        &name,
        &PatchParams::apply(FIELD_MANAGER).force(),
        &Patch::Apply(service),
    )
    .await?;
    Ok(())
}

async fn cleanup_orphaned_resources(
    client: &Client,
    namespace: &str,
    serving: &FweServing,
    parked: bool,
    outcome: &mut ServingReconcileOutcome,
) -> Result<(), OperatorError> {
    let selector = format!(
        "{}={}",
        label_serving_key(),
        sanitize_label_value(serving.name_any().as_str(), "serving")
    );
    let declared: BTreeSet<String> = serving
        .spec
        .backends
        .iter()
        .map(|b| b.name.clone())
        .collect();
    let is_orphaned =
        |meta: &ObjectMeta| resource_backend_name(meta).is_none_or(|b| !declared.contains(b));

    let params = ListParams::default().labels(&selector);
    let dep_api: Api<Deployment> = Api::namespaced(client.clone(), namespace);
    for dep in dep_api.list(&params).await?.items {
        if resource_is_owned_by_serving(&dep.metadata, serving, COMPONENT_SERVING_BACKEND, None)
            && is_orphaned(&dep.metadata)
            && let Some(name) = dep.metadata.name.as_deref()
        {
            dep_api.delete(name, &DeleteParams::default()).await?;
        }
    }

    let params = ListParams::default().labels(&selector);
    let svc_api: Api<Service> = Api::namespaced(client.clone(), namespace);
    for svc in svc_api.list(&params).await?.items {
        if resource_is_owned_by_serving(&svc.metadata, serving, COMPONENT_SERVING_BACKEND, None)
            && is_orphaned(&svc.metadata)
            && let Some(name) = svc.metadata.name.as_deref()
        {
            svc_api.delete(name, &DeleteParams::default()).await?;
        }
    }

    let params = ListParams::default().labels(&selector);
    let cms_api: Api<ConfigMap> = Api::namespaced(client.clone(), namespace);
    for cm in cms_api.list(&params).await?.items {
        if resource_is_owned_by_serving(
            &cm.metadata,
            serving,
            COMPONENT_SERVING_REMOTE_CONFIG,
            None,
        ) && is_orphaned(&cm.metadata)
            && let Some(name) = cm.metadata.name.as_deref()
        {
            cms_api.delete(name, &DeleteParams::default()).await?;
        }
    }

    let canary_selector =
        format!("{selector},app.kubernetes.io/component={COMPONENT_SERVING_CANARY}");
    let jobs_api: Api<Job> = Api::namespaced(client.clone(), namespace);
    for job in jobs_api
        .list(&ListParams::default().labels(&canary_selector))
        .await?
        .items
    {
        if !resource_is_owned_by_serving(&job.metadata, serving, COMPONENT_SERVING_CANARY, None) {
            continue;
        }
        let delete = parked || is_orphaned(&job.metadata);
        if delete && let Some(name) = job.metadata.name.as_deref() {
            delete_job_if_exists(&jobs_api, name).await?;
            if !outcome.canary_jobs_deleted.iter().any(|n| n == name) {
                outcome.canary_jobs_deleted.push(name.to_string());
            }
        }
    }
    Ok(())
}

/// Desired `backends.yaml` payload for the router `ConfigMap` plus the effective
/// membership payload needed to roll the router `Deployment` checksum.
struct RouterPlan {
    /// Payload to write, or `None` when the zero-write invariant or byte-identical
    /// skip applies.
    desired_yaml: Option<String>,
    /// Effective `backends.yaml` whenever the membership is active and non-empty,
    /// even when `desired_yaml` is `None` because the `ConfigMap` is already
    /// byte-identical. A previously missed router `Deployment` checksum patch
    /// therefore self-heals on the next reconcile. Always `None` when `desired` is
    /// empty: `llm-router` refuses `backends: []` at startup, so an emptied
    /// membership must never roll the router `Deployment`.
    effective_yaml: Option<String>,
    managed_names: Vec<String>,
}

fn compute_router_plan(
    serving: &FweServing,
    decisions: &[BackendDecision],
    prev_status: &FweServingStatus,
    router_cm: Option<&ConfigMap>,
) -> Result<RouterPlan, OperatorError> {
    let Some(router_spec) = serving.spec.router.as_ref() else {
        return Ok(RouterPlan {
            desired_yaml: None,
            effective_yaml: None,
            managed_names: Vec::new(),
        });
    };
    let serving_name = serving.name_any();
    let namespace = serving
        .namespace()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "default".to_string());
    let serving_ann_key = annotation_serving_name_key();
    if let Some(claimed_by) = router_cm
        .and_then(|cm| cm.metadata.annotations.as_ref())
        .and_then(|a| a.get(&serving_ann_key))
        .map(String::as_str)
        .filter(|s| !s.is_empty() && *s != serving_name.as_str())
    {
        return Err(OperatorError::Reconcile(format!(
            "router ConfigMap `{}` in namespace `{namespace}` is already claimed by FweServing `{claimed_by}`; each router ConfigMap belongs to at most one FweServing (remove annotation `{serving_ann_key}` to release)",
            router_spec.config_map
        )));
    }
    let states: BTreeMap<String, BackendRolloutState> = decisions
        .iter()
        .map(|d| (d.backend_name.clone(), d.status.state))
        .collect();
    let managed_names: Vec<String> = decisions
        .iter()
        .filter(|d| {
            matches!(
                d.status.state,
                BackendRolloutState::Serving | BackendRolloutState::Soaking
            )
        })
        .map(|d| d.backend_name.clone())
        .collect();

    let active_nonempty = states.values().any(|s| {
        matches!(
            s,
            BackendRolloutState::Serving | BackendRolloutState::Soaking
        )
    });
    let any_prev_in_router = prev_status.backends.iter().any(|b| b.in_router);
    let existing_raw = router_cm
        .and_then(|cm| cm.data.as_ref())
        .and_then(|d| d.get("backends.yaml"));
    let existing_entries = match existing_raw {
        None => Vec::new(),
        Some(raw) => parse_router_backends_yaml(raw).map_err(|err| {
            OperatorError::Reconcile(format!(
                "router ConfigMap `{}` has invalid `backends.yaml`: {err}",
                router_spec.config_map
            ))
        })?,
    };
    let managed_set: BTreeSet<&str> = serving
        .spec
        .backends
        .iter()
        .map(|b| b.name.as_str())
        .chain(prev_status.backends.iter().map(|b| b.name.as_str()))
        .collect();
    let cm_has_our_backends = existing_entries.iter().any(|e| {
        router_entry_name(e)
            .ok()
            .is_some_and(|n| managed_set.contains(n))
    });

    if !active_nonempty && !any_prev_in_router && !cm_has_our_backends {
        return Ok(RouterPlan {
            desired_yaml: None,
            effective_yaml: None,
            managed_names,
        });
    }

    let desired = compute_router_backends(serving, &states, &managed_set, &existing_entries)
        .map_err(|err| {
            OperatorError::Reconcile(format!(
                "router ConfigMap `{}` entry error: {err}",
                router_spec.config_map
            ))
        })?;
    let has_backends = !desired.is_empty();
    if !has_backends && router_cm.is_none() {
        return Ok(RouterPlan {
            desired_yaml: None,
            effective_yaml: None,
            managed_names,
        });
    }
    let doc = RawRouterBackendsDoc { backends: desired };
    let mut desired_yaml = serde_saphyr::to_string(&doc)
        .map_err(|err| OperatorError::Reconcile(format!("serialize `backends.yaml`: {err}")))?;
    if !desired_yaml.ends_with('\n') {
        desired_yaml.push('\n');
    }
    let has_serving_claim = router_cm
        .and_then(|cm| cm.metadata.annotations.as_ref())
        .and_then(|a| a.get(&serving_ann_key))
        .is_some_and(|v| v == serving_name.as_str());
    let needs_write =
        !has_serving_claim || !existing_raw.is_some_and(|raw| raw == desired_yaml.as_str());
    let desired_yaml_opt = needs_write.then(|| desired_yaml.clone());
    let effective_yaml = has_backends.then_some(desired_yaml);
    Ok(RouterPlan {
        desired_yaml: desired_yaml_opt,
        effective_yaml,
        managed_names,
    })
}

async fn apply_router_config_map(
    client: &Client,
    namespace: &str,
    serving_name: &str,
    router_cm_name: &str,
    desired_yaml: &str,
) -> Result<(), OperatorError> {
    let cm = ConfigMap {
        metadata: ObjectMeta {
            name: Some(router_cm_name.to_string()),
            namespace: Some(namespace.to_string()),
            annotations: Some(BTreeMap::from([(
                annotation_serving_name_key(),
                serving_name.to_string(),
            )])),
            ..Default::default()
        },
        data: Some(BTreeMap::from([(
            "backends.yaml".to_string(),
            desired_yaml.to_string(),
        )])),
        ..Default::default()
    };
    apply_config_map_object(client, namespace, &cm).await
}

/// Reports whether `meta` identifies an `fwe-engine` serving backend `Deployment` (by
/// component label or `FweServing` `OwnerReference`), which may never be targeted as an
/// `llm-router` `Deployment`.
fn is_serving_backend_deployment(meta: &ObjectMeta) -> bool {
    let component_is_backend = meta
        .labels
        .as_ref()
        .and_then(|l| l.get("app.kubernetes.io/component"))
        .map(String::as_str)
        == Some(COMPONENT_SERVING_BACKEND);
    if component_is_backend {
        return true;
    }
    let kind = FweServing::kind(&());
    let api_version = FweServing::api_version(&());
    meta.owner_references.as_ref().is_some_and(|owners| {
        owners
            .iter()
            .any(|o| o.kind == kind.as_ref() && o.api_version == api_version.as_ref())
    })
}

/// Rolls the router `Deployment` pod-template checksum annotation to the SHA-256 of the
/// effective `backends.yaml` payload so `llm-router` pods restart whenever the rendered
/// membership changes.
///
/// When `effective_yaml` is `None` — the serving declares no router, the zero-write
/// inactive invariant applied, or the desired membership is empty (`backends: []`,
/// which `llm-router` refuses at startup and would CrashLoop on) — nothing is patched
/// and no checksum is recorded. When `spec.router.deployment` is `None` the checksum
/// targets a `Deployment` named after `router.configMap` if one exists, but never
/// creates one. Each router `Deployment` belongs to at most one `FweServing`, enforced
/// via `fwe.xerootg.github.io/serving-name` on the pod template alongside the checksum
/// under [`FIELD_MANAGER_ROUTER`], leaving `spec.replicas`, container args, and foreign
/// annotations untouched, and performing zero writes when both annotations already match.
async fn sync_router_deployment_checksum(
    client: &Client,
    namespace: &str,
    serving_name: &str,
    router: &ServingRouterSpec,
    effective_yaml: Option<&str>,
    outcome: &mut ServingReconcileOutcome,
) -> Result<(), OperatorError> {
    let Some(yaml) = effective_yaml else {
        return Ok(());
    };
    let checksum = sha256_hex(yaml.as_bytes());
    outcome.router_backends_sha256 = Some(checksum.clone());
    let dep_name = router.deployment.as_deref().unwrap_or(&router.config_map);
    let dep_api: Api<Deployment> = Api::namespaced(client.clone(), namespace);
    let Some(existing) = dep_api.get_opt(dep_name).await? else {
        if router.deployment.is_some() {
            return Err(OperatorError::Reconcile(format!(
                "router Deployment `{dep_name}` was not found in namespace `{namespace}`; create it or unset `spec.router.deployment`"
            )));
        }
        return Ok(());
    };
    if is_serving_backend_deployment(&existing.metadata) {
        return Err(OperatorError::Reconcile(format!(
            "router Deployment `{dep_name}` in namespace `{namespace}` is a backend Deployment owned by FweServing; `spec.router.deployment` must name the `llm-router` Deployment instead"
        )));
    }
    let serving_ann_key = annotation_serving_name_key();
    let template_annotations = existing
        .spec
        .as_ref()
        .and_then(|s| s.template.metadata.as_ref())
        .and_then(|m| m.annotations.as_ref());
    if let Some(claimed_by) = template_annotations
        .and_then(|a| a.get(&serving_ann_key))
        .map(String::as_str)
        .filter(|s| !s.is_empty() && *s != serving_name)
    {
        return Err(OperatorError::Reconcile(format!(
            "router Deployment `{dep_name}` in namespace `{namespace}` is already claimed by FweServing `{claimed_by}`; each router Deployment belongs to at most one FweServing (remove annotation `{serving_ann_key}` to release)"
        )));
    }
    let ann_key = annotation_router_backends_checksum_key();
    let current_checksum = template_annotations.and_then(|a| a.get(&ann_key));
    let current_owner = template_annotations
        .and_then(|a| a.get(&serving_ann_key))
        .map(String::as_str);
    if current_checksum == Some(&checksum) && current_owner == Some(serving_name) {
        return Ok(());
    }
    let body = serde_json::json!({
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": { "name": dep_name },
        "spec": {
            "template": {
                "metadata": {
                    "annotations": {
                        (ann_key): checksum,
                        (serving_ann_key): serving_name,
                    },
                },
            },
        },
    });
    dep_api
        .patch(
            dep_name,
            &PatchParams::apply(FIELD_MANAGER_ROUTER).force(),
            &Patch::Apply(&body),
        )
        .await?;
    outcome.router_deployment_rolled = true;
    Ok(())
}

fn preserve_condition_time(
    prev_conditions: &[Condition],
    mut next: Condition,
    now: Timestamp,
) -> Condition {
    next.last_transition_time = match prev_conditions.iter().find(|c| c.type_ == next.type_) {
        Some(old) if old.status == next.status && old.last_transition_time.is_some() => {
            old.last_transition_time.clone()
        }
        _ => Some(now.to_string()),
    };
    next
}

fn not_ready_reason(serving: &FweServing, decisions: &[BackendDecision]) -> (String, String) {
    if serving.spec.phase == ServingPhase::Parked {
        return (
            "Parked".to_string(),
            "FweServing is Parked; backends are scaled to zero and removed from the router"
                .to_string(),
        );
    }
    if let Some(d) = decisions
        .iter()
        .find(|d| d.status.state == BackendRolloutState::Failed)
    {
        return (
            "BackendFailed".to_string(),
            format!(
                "Backend `{}` is Failed; inspect status.backends[].canary and resolve the cause before re-canarying",
                d.backend_name
            ),
        );
    }
    if let Some(d) = decisions
        .iter()
        .find(|d| d.status.state == BackendRolloutState::Canarying)
    {
        return (
            "Canarying".to_string(),
            format!(
                "Backend `{}` exactness canary Job is running",
                d.backend_name
            ),
        );
    }
    if let Some(d) = decisions
        .iter()
        .find(|d| d.status.state == BackendRolloutState::Soaking)
    {
        return (
            "Soaking".to_string(),
            format!(
                "Backend `{}` is soaking behind the router until canary.soakHours elapse",
                d.backend_name
            ),
        );
    }
    if let Some(d) = decisions.iter().find(|d| d.awaiting_model_verification) {
        return (
            "AwaitingModelVerification".to_string(),
            format!(
                "Backend `{}` waits for its FweModel verification on node `{}` before its Deployment may start",
                d.backend_name, d.node_name
            ),
        );
    }
    if let Some(d) = decisions
        .iter()
        .find(|d| d.status.state == BackendRolloutState::Loading)
    {
        return (
            "Loading".to_string(),
            format!(
                "Backend `{}` Deployment is starting or has no ready replica yet",
                d.backend_name
            ),
        );
    }
    (
        "Parked".to_string(),
        "No backend is currently active".to_string(),
    )
}

fn failed_condition_details(decisions: &[BackendDecision]) -> Option<(String, Vec<String>)> {
    let failed: Vec<&BackendDecision> = decisions
        .iter()
        .filter(|d| d.status.state == BackendRolloutState::Failed)
        .collect();
    let first = failed.first()?;
    let reason = first
        .status
        .failure_reason
        .clone()
        .unwrap_or_else(|| FAILURE_CANARY.to_string());
    let names = failed
        .iter()
        .map(|d| d.backend_name.clone())
        .collect::<Vec<_>>()
        .join(", ");
    Some((reason, vec![names]))
}

fn build_serving_conditions(
    serving: &FweServing,
    decisions: &[BackendDecision],
    prev_conditions: &[Condition],
    now: Timestamp,
) -> Vec<Condition> {
    let any_failed = decisions
        .iter()
        .any(|d| d.status.state == BackendRolloutState::Failed);
    let all_serving = !decisions.is_empty()
        && decisions
            .iter()
            .all(|d| d.status.state == BackendRolloutState::Serving);
    let ready = serving.spec.phase != ServingPhase::Parked && all_serving && !any_failed;

    let (ready_status, ready_reason, ready_message) = if ready {
        (
            ConditionStatus::True,
            "Serving".to_string(),
            format!("All {} backend(s) are Serving", decisions.len()),
        )
    } else {
        let (reason, message) = not_ready_reason(serving, decisions);
        (ConditionStatus::False, reason, message)
    };
    let ready_condition = preserve_condition_time(
        prev_conditions,
        Condition {
            type_: CONDITION_READY.to_string(),
            status: ready_status,
            reason: ready_reason,
            message: ready_message,
            observed_generation: serving.metadata.generation,
            last_transition_time: None,
        },
        now,
    );

    let failed_condition = match failed_condition_details(decisions) {
        Some((reason, names)) => {
            let message = if reason == FAILURE_ORDER_MISMATCH {
                format!(
                    "Backend(s) {} reported an arithmetic orderId mismatch; keep them out of the router and align canary.orderId with the gold table",
                    names[0]
                )
            } else {
                format!(
                    "Backend(s) {} failed rollout; keep them out of the router and inspect status.backends[].canary",
                    names[0]
                )
            };
            preserve_condition_time(
                prev_conditions,
                Condition {
                    type_: CONDITION_FAILED.to_string(),
                    status: ConditionStatus::True,
                    reason,
                    message,
                    observed_generation: serving.metadata.generation,
                    last_transition_time: None,
                },
                now,
            )
        }
        None => preserve_condition_time(
            prev_conditions,
            Condition {
                type_: CONDITION_FAILED.to_string(),
                status: ConditionStatus::False,
                reason: "NoFailures".to_string(),
                message: "No backend is in the Failed state".to_string(),
                observed_generation: serving.metadata.generation,
                last_transition_time: None,
            },
            now,
        ),
    };

    vec![ready_condition, failed_condition]
}

async fn patch_fweserving_status_if_changed(
    api: &Api<FweServing>,
    namespace: &str,
    serving_name: &str,
    current: Option<&FweServingStatus>,
    desired: &FweServingStatus,
) -> Result<(), OperatorError> {
    if current == Some(desired) {
        return Ok(());
    }
    let mut meta = serde_json::Map::new();
    meta.insert(
        "name".to_string(),
        serde_json::Value::String(serving_name.to_string()),
    );
    meta.insert(
        "namespace".to_string(),
        serde_json::Value::String(namespace.to_string()),
    );
    let body = serde_json::json!({
        "apiVersion": FweServing::api_version(&()),
        "kind": FweServing::kind(&()),
        "metadata": meta,
        "status": desired,
    });
    api.patch_status(
        serving_name,
        &PatchParams::apply(FIELD_MANAGER).force(),
        &Patch::Apply(&body),
    )
    .await?;
    Ok(())
}

/// Reconciles one [`FweServing`] through the per-backend rollout state machine:
/// preflight order-id gates (never comparing digests across orders), model verification
/// gating, exactness-canary `Job` lifecycle with soak promotion, `Deployment` replica
/// ownership that preserves manual `kubectl scale`, orphan cleanup, and router
/// `backends.yaml` membership with a zero-write invariant for fully inactive servings.
pub async fn reconcile_fweserving(
    client: &Client,
    serving: &FweServing,
    config: &ServingReconcileConfig,
    now: Timestamp,
) -> Result<ServingReconcileOutcome, OperatorError> {
    validate_fweserving_spec(&serving.spec)?;
    if serving.metadata.deletion_timestamp.is_some() {
        return Ok(ServingReconcileOutcome::default());
    }
    let serving_name = serving.name_any();
    let namespace = serving
        .namespace()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "default".to_string());
    let prev_status = serving.status.clone().unwrap_or_default();
    let prev_by_name: BTreeMap<&str, &ServingBackendStatus> = prev_status
        .backends
        .iter()
        .map(|b| (b.name.as_str(), b))
        .collect();
    let parked = serving.spec.phase == ServingPhase::Parked;

    let mut decisions = Vec::with_capacity(serving.spec.backends.len());
    for backend in &serving.spec.backends {
        let prev = prev_by_name.get(backend.name.as_str()).copied();
        let decision = if parked {
            decide_parked_backend(client, &namespace, serving, backend, prev).await?
        } else {
            decide_active_backend(client, &namespace, serving, backend, prev, config, now).await?
        };
        decisions.push(decision);
    }

    let mut outcome = ServingReconcileOutcome::default();
    for decision in &decisions {
        if let Some(ref deleted_job) = decision.deleted_stale_canary_job
            && !outcome.canary_jobs_deleted.contains(deleted_job)
        {
            outcome.canary_jobs_deleted.push(deleted_job.clone());
        }
        if let Some(ref scheduled_job) = decision.scheduled_canary_job {
            outcome.canary_jobs_scheduled.push(scheduled_job.clone());
        }
        if decision.ingested_canary_verdict {
            outcome
                .canary_verdicts_ingested
                .push(decision.backend_name.clone());
        }
    }
    let router_cm = match serving.spec.router.as_ref() {
        Some(router) => {
            let cms_api: Api<ConfigMap> = Api::namespaced(client.clone(), &namespace);
            cms_api.get_opt(&router.config_map).await?
        }
        None => None,
    };
    let (router_write, router_effective_yaml, router_parse_err) =
        match compute_router_plan(serving, &decisions, &prev_status, router_cm.as_ref()) {
            Ok(plan) => {
                outcome.router_managed_backends = plan.managed_names;
                (plan.desired_yaml, plan.effective_yaml, None)
            }
            Err(err) if parked => (None, None, Some(err)),
            Err(err) => return Err(err),
        };

    // Any transition that removes a previously routed backend from the router (`Parked`,
    // soak failure, spec removal, or spec change back into bring-up) updates
    // `router.configMap` AND rolls the router `Deployment` checksum BEFORE deleting or
    // scaling Deployments so traffic drains first.
    let removing_from_router = parked
        || prev_status.backends.iter().any(|p| {
            p.in_router
                && !decisions
                    .iter()
                    .any(|d| d.backend_name == p.name && d.status.in_router)
        });
    if removing_from_router && let Some(router) = serving.spec.router.as_ref() {
        if let Some(yaml) = &router_write {
            apply_router_config_map(client, &namespace, &serving_name, &router.config_map, yaml)
                .await?;
            outcome.router_updated = true;
        }
        sync_router_deployment_checksum(
            client,
            &namespace,
            &serving_name,
            router,
            router_effective_yaml.as_deref(),
            &mut outcome,
        )
        .await?;
    }

    cleanup_orphaned_resources(client, &namespace, serving, parked, &mut outcome).await?;

    for decision in &decisions {
        if let Some(rendered) = &decision.rendered {
            apply_rendered_resources(
                client,
                &namespace,
                serving,
                rendered,
                decision.desired_replicas,
                decision.drive_replicas,
                &mut outcome,
            )
            .await?;
        } else if decision.drive_replicas {
            let dep_api: Api<Deployment> = Api::namespaced(client.clone(), &namespace);
            if let Some(current) = dep_api.get_opt(&decision.status.deployment).await?
                && resource_is_owned_by_serving(
                    &current.metadata,
                    serving,
                    COMPONENT_SERVING_BACKEND,
                    Some(&decision.backend_name),
                )
                && current.spec.as_ref().and_then(|s| s.replicas) != Some(decision.desired_replicas)
            {
                patch_deployment_replicas(
                    &dep_api,
                    &decision.status.deployment,
                    decision.desired_replicas,
                )
                .await?;
                outcome
                    .deployments_replica_patched
                    .push(decision.status.deployment.clone());
            }
        }
        if decision.delete_canary_job {
            let jobs_api: Api<Job> = Api::namespaced(client.clone(), &namespace);
            let job_name = serving_canary_job_name(&serving_name, &decision.backend_name);
            if !outcome.canary_jobs_deleted.contains(&job_name)
                && let Some(existing_job) = jobs_api.get_opt(&job_name).await?
                && resource_is_owned_by_serving(
                    &existing_job.metadata,
                    serving,
                    COMPONENT_SERVING_CANARY,
                    Some(&decision.backend_name),
                )
            {
                delete_job_if_exists(&jobs_api, &job_name).await?;
                outcome.canary_jobs_deleted.push(job_name);
            }
        }
    }

    if !removing_from_router && let Some(router) = serving.spec.router.as_ref() {
        // Backend Deployments/Services are up to date: publish the router membership
        // (when it changed) and roll the router `Deployment` checksum (when the
        // effective payload changed or a previously missed patch needs self-healing).
        if let Some(yaml) = &router_write {
            apply_router_config_map(client, &namespace, &serving_name, &router.config_map, yaml)
                .await?;
            outcome.router_updated = true;
        }
        sync_router_deployment_checksum(
            client,
            &namespace,
            &serving_name,
            router,
            router_effective_yaml.as_deref(),
            &mut outcome,
        )
        .await?;
    }

    let serving_api: Api<FweServing> = Api::namespaced(client.clone(), &namespace);
    let conditions = build_serving_conditions(serving, &decisions, &prev_status.conditions, now);
    let backends_status: Vec<ServingBackendStatus> = decisions
        .iter()
        .map(|d| {
            let mut st = d.status.clone();
            if router_parse_err.is_some()
                && prev_by_name
                    .get(d.backend_name.as_str())
                    .is_some_and(|p| p.in_router)
            {
                st.in_router = true;
            }
            st
        })
        .collect();
    let desired_status = FweServingStatus {
        observed_generation: serving.metadata.generation,
        backends: backends_status,
        conditions,
    };
    patch_fweserving_status_if_changed(
        &serving_api,
        &namespace,
        &serving_name,
        serving.status.as_ref(),
        &desired_status,
    )
    .await?;
    if let Some(err) = router_parse_err {
        return Err(err);
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use std::collections::BTreeMap;

    use fwe_operator_api::{
        API_GROUP, API_VERSION, BackendRolloutState, CanaryResult, ConditionStatus, FweModel,
        FweModelSpec, FweModelStatus, FweServing, ModelFamily, ModelFileSpec, ModelNodeRootSpec,
        ModelNodeVerificationStatus, ServingCanarySpec, ServingClientsSpec, ServingPhase,
        ServingRouterSpec, ServingSlotsSpec,
    };
    use jiff::SignedDuration;
    use k8s_openapi::api::apps::v1::DeploymentStatus;
    use k8s_openapi::api::core::v1::{ContainerStatus, PodStatus};

    use crate::mock_k8s::MockApiserver;
    use crate::placement::sha256_hex;

    use super::{
        CONDITION_FAILED, CONDITION_READY, CanaryEvaluation, ServingReconcileConfig,
        ServingReconcileOutcome, ServingRenderError, build_serving_canary_job,
        canary_backend_spec_digest, evaluate_canary_job_report, is_dns1123_label,
        load_render_bundle, parse_canary_job_report_from_logs, reconcile_fweserving,
        render_remote_conf, render_serving, render_serving_from_path,
        serving_backend_resource_name, serving_canary_job_name, serving_remote_config_map_name,
    };

    fn testdata_dir() -> &'static Path {
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata"))
    }

    #[test]
    fn golden_render_matches_all_five_hardware_targets() -> Result<(), Box<dyn std::error::Error>> {
        let cases = [
            ("cuda-sm121", "glm-flash", "serving-cuda-sm121.yaml"),
            ("cuda-sm90", "glm-flash-sm90", "serving-cuda-sm90.yaml"),
            ("hip-gfx1151", "glm-flash-hip", "serving-hip-gfx1151.yaml"),
            ("level-zero", "qwen4-l0", "serving-level-zero.yaml"),
            ("cpu", "qwen4-cpu", "serving-cpu.yaml"),
        ];

        for (fixture_dir, serving_name, golden_file) in cases {
            let input_dir = testdata_dir().join("render").join(fixture_dir);
            let golden_path = testdata_dir().join("golden").join(golden_file);
            let expected = fs::read_to_string(&golden_path)?;
            let actual = render_serving_from_path(&input_dir, serving_name, None)?;
            assert_eq!(
                actual, expected,
                "rendered YAML mismatch for target `{fixture_dir}` (`{golden_file}`)"
            );

            // Single-file `--from <file.yaml>` produces the exact same bytes as `--from <dir>`.
            let single_file = input_dir.join("manifests.yaml");
            let from_file =
                render_serving_from_path(&single_file, serving_name, Some("inference"))?;
            assert_eq!(from_file, expected);
        }
        Ok(())
    }

    #[test]
    fn backend_resource_names_stay_within_dns_limits_and_avoid_prefix_collisions() {
        assert_eq!(
            serving_backend_resource_name("glm-flash", "sm121"),
            "fwe-glm-flash-sm121"
        );
        assert_eq!(
            serving_remote_config_map_name("glm-flash", "sm121"),
            "fwe-glm-flash-sm121-remote"
        );

        let long_s = "s".repeat(80);
        let long_b = "b".repeat(80);
        let base = serving_backend_resource_name(&long_s, &long_b);
        let remote = serving_remote_config_map_name(&long_s, &long_b);
        assert!(base.len() <= 56);
        assert!(remote.len() <= 63);
        assert!(is_dns1123_label(&base));
        assert!(is_dns1123_label(&remote));

        // Reserved `srv-` serving prefix uses hashed fallback so it cannot collide with hashed names.
        let srv_prefixed = serving_backend_resource_name("srv-test", "a");
        assert!(srv_prefixed.starts_with("fwe-srv-"));
        assert_ne!(srv_prefixed, "fwe-srv-test-a");
    }

    #[test]
    fn remote_tier_supports_hostpath_sets_per_box_overrides_and_mixed_gitops_dirs()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        // Unrelated Kubernetes manifests and comment-only documents in the same GitOps folder are ignored.
        fs::write(
            tmp.path().join("00-unrelated.yaml"),
            r"---
# Comment-only leading document
---
apiVersion: v1
kind: Service
metadata:
  name: external-router
  namespace: inference
spec:
  ports:
    - port: 80
",
        )?;

        fs::write(
            tmp.path().join("10-model.yaml"),
            format!(
                r#"apiVersion: {API_GROUP}/{API_VERSION}
kind: FweModel
metadata:
  name: glm-q2
  namespace: inference
spec:
  family: glm5
  quant: UD-Q2_K_XL
  files:
    - path: model.gguf
      sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
  store:
    path: model.k3xs
    format: k3xs-v1
    sha256: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
  roots:
    - node: node-a
      hostPath: /var/lib/fwe/models/glm-q2
      storeHostPath: /var/lib/fwe/store
"#
            ),
        )?;

        fs::write(
            tmp.path().join("20-serving.yaml"),
            format!(
                r#"apiVersion: {API_GROUP}/{API_VERSION}
kind: FweServing
metadata:
  name: glm-hostset
  namespace: inference
spec:
  phase: Parked
  backends:
    - name: box-host
      node: node-a
      model: glm-q2
      image: ghcr.io/xerootg/fwe-engine@sha256:1111111111111111111111111111111111111111111111111111111111111111
      compute:
        kind: cuda
        arch: sm_121
      slots:
        count: 3
        ctxPerSlot: 204800
        reserve: 1
      bank:
        hostMiB: 45000
      remoteTier:
        deadlineUs: 3000
        rows: 8
        setHostPath: /var/lib/fwe/placement
        boxes:
          - name: box-a
            addr: "192.0.2.21:9600"
            deadlineUs: 2500
            rows: 4
            weight: 2
          - name: box-b
            addr: "[2001:db8::22]:9600"
      resources:
        cpu: "8"
        memory: 32Gi
      tolerations: []
      canary:
        orderId: cuda-mmvq-fourwarp-fastmath@028082ef8
        golds: glm-golds
"#
            ),
        )?;

        let bundle = load_render_bundle(tmp.path())?;
        let srv = &bundle.servings[&("inference".to_string(), "glm-hostset".to_string())];
        assert_eq!(srv.spec.phase, ServingPhase::Parked);
        let rt = srv.spec.backends[0]
            .remote_tier
            .as_ref()
            .ok_or("missing remoteTier")?;
        assert_eq!(
            render_remote_conf(rt),
            "defaults deadline_us=3000 rows=8\n\
             box name=box-a addr=192.0.2.21:9600 set=/placement/box-a.set deadline_us=2500 rows=4 weight=2\n\
             box name=box-b addr=[2001:db8::22]:9600 set=/placement/box-b.set\n"
        );

        let rendered = render_serving(srv, &bundle)?;
        assert_eq!(rendered.len(), 1);
        assert_eq!(
            rendered[0]
                .deployment
                .spec
                .as_ref()
                .and_then(|s| s.replicas),
            Some(0)
        );
        let pod_spec = rendered[0]
            .deployment
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .ok_or("missing pod spec")?;
        // Empty `tolerations: []` explicitly clears the default CUDA toleration.
        assert!(pod_spec.tolerations.is_none());
        let placement_vol = pod_spec
            .volumes
            .as_ref()
            .and_then(|vs| vs.iter().find(|v| v.name == "placement"))
            .ok_or("missing placement volume")?;
        assert_eq!(
            placement_vol.host_path.as_ref().map(|h| h.path.as_str()),
            Some("/var/lib/fwe/placement")
        );
        Ok(())
    }

    #[test]
    fn render_rejects_unknown_yaml_fields_order_mismatch_memory_overflow_and_invalid_specs()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Unknown field typo (`hostMib` instead of `hostMiB`) is rejected at YAML load time.
        let tmp_typo = tempfile::tempdir()?;
        fs::write(
            tmp_typo.path().join("typo.yaml"),
            format!(
                r#"apiVersion: {API_GROUP}/{API_VERSION}
kind: FweServing
metadata:
  name: bad-typo
  namespace: inference
spec:
  backends:
    - name: a
      node: node-a
      model: m
      image: ghcr.io/xerootg/fwe-engine:test
      compute: {{kind: cpu}}
      slots: {{count: 2, ctxPerSlot: 1024}}
      bank: {{hostMib: 1000}}
      resources: {{cpu: "2", memory: 4Gi}}
      canary: {{orderId: ord@1, golds: g}}
"#
            ),
        )?;
        let typo_err = load_render_bundle(tmp_typo.path());
        assert!(
            matches!(typo_err, Err(ServingRenderError::YamlParse { ref detail, .. }) if detail.contains("hostMib")),
            "expected unknown field `hostMib` error, got {typo_err:?}"
        );

        // 2. Wrong API version in our group is rejected rather than silently skipped.
        let tmp_ver = tempfile::tempdir()?;
        fs::write(
            tmp_ver.path().join("ver.yaml"),
            format!(
                r#"apiVersion: {API_GROUP}/v1beta1
kind: FweServing
metadata:
  name: bad-ver
"#
            ),
        )?;
        assert!(matches!(
            load_render_bundle(tmp_ver.path()),
            Err(ServingRenderError::YamlParse { .. })
        ));

        // 3. Load a valid bundle (`cuda-sm121`) and mutate individual invariants to assert each error variant.
        let base_bundle = load_render_bundle(&testdata_dir().join("render/cuda-sm121"))?;
        let base_srv =
            base_bundle.servings[&("inference".to_string(), "glm-flash".to_string())].clone();

        // OrderMismatch against FweNode.status.device.orderId.
        let mut wrong_order = base_srv.clone();
        wrong_order.spec.backends[0].canary.order_id = "ieee-lane32@v1".to_string();
        assert!(matches!(
            render_serving(&wrong_order, &base_bundle),
            Err(ServingRenderError::OrderMismatch { .. })
        ));

        // NodeMemoryExceeded when hostMiB + reserveMiB exceeds FweNode.status.memory.systemBytes (128 GiB).
        let mut huge_bank = base_srv.clone();
        if let Some(bank) = huge_bank.spec.backends[0].bank.as_mut() {
            bank.host_mib = 140_000;
        }
        assert!(matches!(
            render_serving(&huge_bank, &base_bundle),
            Err(ServingRenderError::NodeMemoryExceeded { .. })
        ));

        // `slots.reserve >= slots.count`.
        let mut bad_reserve = base_srv.clone();
        bad_reserve.spec.backends[0].slots.reserve = 5;
        assert!(matches!(
            render_serving(&bad_reserve, &base_bundle),
            Err(ServingRenderError::InvalidSpec(_))
        ));

        // `mmproj` not in `FweModel.spec.files`.
        let mut bad_mmproj = base_srv.clone();
        bad_mmproj.spec.backends[0].mmproj = Some("unverified-proj.gguf".to_string());
        assert!(matches!(
            render_serving(&bad_mmproj, &base_bundle),
            Err(ServingRenderError::InvalidSpec(_))
        ));

        // Missing node root on `FweModel`.
        let mut wrong_node = base_srv.clone();
        wrong_node.spec.backends[0].node = "node-missing".to_string();
        assert!(matches!(
            render_serving(&wrong_node, &base_bundle),
            Err(ServingRenderError::MissingModelNodeRoot { .. })
        ));

        // Backend missing from `router.backendOrder`.
        let mut missing_in_router = base_srv.clone();
        if let Some(r) = missing_in_router.spec.router.as_mut() {
            r.backend_order = vec!["sm90".to_string()];
        }
        assert!(matches!(
            render_serving(&missing_in_router, &base_bundle),
            Err(ServingRenderError::InvalidSpec(_))
        ));

        // `podLabels` overriding operator-managed label `app.kubernetes.io/name`.
        let mut bad_label = base_srv.clone();
        bad_label.spec.backends[0]
            .pod_labels
            .insert("app.kubernetes.io/name".to_string(), "hijack".to_string());
        assert!(matches!(
            render_serving(&bad_label, &base_bundle),
            Err(ServingRenderError::InvalidSpec(_))
        ));

        // `compute.kind: cpu` requesting a GPU resource.
        let cpu_bundle = load_render_bundle(&testdata_dir().join("render/cpu"))?;
        let mut cpu_with_gpu =
            cpu_bundle.servings[&("inference".to_string(), "qwen4-cpu".to_string())].clone();
        cpu_with_gpu.spec.backends[0].resources.gpu =
            Some(fwe_operator_api::ServingGpuResourceSpec {
                resource: "nvidia.com/gpu".to_string(),
                count: 1,
            });
        assert!(matches!(
            render_serving(&cpu_with_gpu, &cpu_bundle),
            Err(ServingRenderError::InvalidSpec(_))
        ));

        // Dense/resident model without `spec.store` rejecting `bank` or `remoteTier`.
        let mut cpu_with_bank =
            cpu_bundle.servings[&("inference".to_string(), "qwen4-cpu".to_string())].clone();
        cpu_with_bank.spec.backends[0].bank = Some(fwe_operator_api::ServingBankSpec {
            host_mib: 1024,
            hbm_mib: 0,
            reserve_mib: Some(512),
            lfu_half_life: None,
            second_chance: None,
        });
        assert!(matches!(
            render_serving(&cpu_with_bank, &cpu_bundle),
            Err(ServingRenderError::InvalidSpec(_))
        ));

        // Multi-namespace ambiguity without `--namespace`, resolved by passing `Some("ns-b")`.
        let tmp_ns = tempfile::tempdir()?;
        for ns in ["ns-a", "ns-b"] {
            let mut m =
                cpu_bundle.models[&("inference".to_string(), "qwen4-q4".to_string())].clone();
            m.metadata.namespace = Some(ns.to_string());
            let mut s =
                cpu_bundle.servings[&("inference".to_string(), "qwen4-cpu".to_string())].clone();
            s.metadata.namespace = Some(ns.to_string());
            fs::write(
                tmp_ns.path().join(format!("{ns}.yaml")),
                format!(
                    "{}---\n{}",
                    serde_saphyr::to_string(&m)?,
                    serde_saphyr::to_string(&s)?
                ),
            )?;
        }
        assert!(matches!(
            render_serving_from_path(tmp_ns.path(), "qwen4-cpu", None),
            Err(ServingRenderError::AmbiguousServingNamespace { .. })
        ));
        let disambiguated = render_serving_from_path(tmp_ns.path(), "qwen4-cpu", Some("ns-b"))?;
        assert!(disambiguated.contains("namespace: ns-b"));
        Ok(())
    }

    #[test]
    fn enforces_node_vendor_device_resource_cpu_on_gpu_node_metadata_schema_symlinks_and_quantities()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_operator_api::{ComputeKind, GpuVendor};

        use super::validate_fweserving_spec;

        // 1. Cross-vendor mismatch (AMD `hip` backend targeting Intel `level-zero` FweNode that shares `ieee-lane32@v1`).
        let mut l0_bundle = load_render_bundle(&testdata_dir().join("render/level-zero"))?;
        let mut hip_on_intel =
            l0_bundle.servings[&("inference".to_string(), "qwen4-l0".to_string())].clone();
        hip_on_intel.spec.backends[0].compute.kind = ComputeKind::Hip;
        assert!(matches!(
            render_serving(&hip_on_intel, &l0_bundle),
            Err(ServingRenderError::NodeHardwareMismatch { .. })
        ));

        // 2. `LevelZero` adopts `gpu.intel.com/xe` automatically from `FweNode.status.deviceResource`,
        // while explicit `resources.gpu.resource: gpu.intel.com/i915` on an `xe` node is rejected.
        if let Some(st) = l0_bundle
            .nodes
            .get_mut("node-l0")
            .and_then(|n| n.status.as_mut())
        {
            st.device_resource = Some("gpu.intel.com/xe".to_string());
        }
        let l0_srv = l0_bundle.servings[&("inference".to_string(), "qwen4-l0".to_string())].clone();
        let xe_rendered = render_serving(&l0_srv, &l0_bundle)?;
        let xe_reqs = xe_rendered[0]
            .deployment
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|p| p.containers[0].resources.as_ref())
            .and_then(|r| r.requests.as_ref())
            .ok_or("missing requests")?;
        assert_eq!(
            xe_reqs.get("gpu.intel.com/xe").map(|q| q.0.as_str()),
            Some("1")
        );

        let mut mismatch_gpu_res = l0_srv.clone();
        mismatch_gpu_res.spec.backends[0].resources.gpu =
            Some(fwe_operator_api::ServingGpuResourceSpec {
                resource: "gpu.intel.com/i915".to_string(),
                count: 1,
            });
        assert!(matches!(
            render_serving(&mismatch_gpu_res, &l0_bundle),
            Err(ServingRenderError::NodeHardwareMismatch { .. })
        ));

        // 3. `compute.kind: cpu` (`ggml-cpu-neon@...`) pinned to a node that ALSO has a probed GPU `FweNode`
        // succeeds (while still checking `systemBytes`!), without false `OrderMismatch` against the GPU `orderId`.
        let mut cpu_on_gpu_node = l0_srv;
        cpu_on_gpu_node.spec.backends[0].compute = fwe_operator_api::ComputeSpec {
            kind: ComputeKind::Cpu,
            arch: None,
        };
        cpu_on_gpu_node.spec.backends[0].canary.order_id = "ggml-cpu-neon@028082ef8".to_string();
        let cpu_ok = render_serving(&cpu_on_gpu_node, &l0_bundle)?;
        assert!(
            cpu_ok[0]
                .deployment
                .spec
                .as_ref()
                .and_then(|s| s.template.spec.as_ref())
                .and_then(|p| p.containers[0].resources.as_ref())
                .and_then(|r| r.limits.as_ref())
                .is_none()
        );
        // Probed node with `vendor: None` rejects accelerator backends.
        if let Some(st) = l0_bundle
            .nodes
            .get_mut("node-l0")
            .and_then(|n| n.status.as_mut())
        {
            st.vendor = None;
            st.device_resource = None;
        }
        assert!(matches!(
            render_serving(&hip_on_intel, &l0_bundle),
            Err(ServingRenderError::NodeHardwareMismatch { .. })
        ));
        let _ = GpuVendor::Intel;

        // 4. `metadata.namspace` typo, missing/wrong `apiVersion` on FWE kinds, and symlinked YAML files.
        let tmp_meta = tempfile::tempdir()?;
        fs::write(
            tmp_meta.path().join("meta-typo.yaml"),
            format!(
                r#"apiVersion: {API_GROUP}/{API_VERSION}
kind: FweModel
metadata:
  name: m
  namspace: production
spec:
  family: qwen4
  quant: Q4_K_M
  files:
    - path: a.gguf
      sha256: "444444444444444444444444444444444444444444444444444444444444444c"
"#
            ),
        )?;
        let meta_err = load_render_bundle(tmp_meta.path());
        assert!(
            matches!(meta_err, Err(ServingRenderError::YamlParse { ref detail, .. }) if detail.contains("namspace")),
            "expected metadata.namspace rejection, got {meta_err:?}"
        );

        let tmp_kind = tempfile::tempdir()?;
        fs::write(
            tmp_kind.path().join("bad-group.yaml"),
            r"apiVersion: fwe.example.invalid/v1alpha1
kind: FweServing
metadata:
  name: bad
",
        )?;
        assert!(matches!(
            load_render_bundle(tmp_kind.path()),
            Err(ServingRenderError::YamlParse { .. })
        ));

        #[cfg(unix)]
        {
            let tmp_sym_src = tempfile::tempdir()?;
            let tmp_sym_dir = tempfile::tempdir()?;
            let target_file = testdata_dir().join("render/cpu/manifests.yaml");
            let copied = tmp_sym_src.path().join("real.yaml");
            fs::copy(&target_file, &copied)?;
            std::os::unix::fs::symlink(&copied, tmp_sym_dir.path().join("linked.yaml"))?;
            let sym_rendered = render_serving_from_path(tmp_sym_dir.path(), "qwen4-cpu", None)?;
            assert_eq!(
                sym_rendered,
                fs::read_to_string(testdata_dir().join("golden/serving-cpu.yaml"))?
            );
        }

        // 5. Quantity, `hostPath`, standalone `mmproj`, `addr`, and `bank` validation guards.
        let sm90_bundle = load_render_bundle(&testdata_dir().join("render/cuda-sm90"))?;
        let sm90_srv =
            sm90_bundle.servings[&("inference".to_string(), "glm-flash-sm90".to_string())].clone();

        for bad_cpu in ["1e3m", "0.1m", "1e300", "0", "-1"] {
            let mut s = sm90_srv.clone();
            s.spec.backends[0].resources.cpu = bad_cpu.to_string();
            assert!(
                validate_fweserving_spec(&s.spec).is_err(),
                "expected bad cpu `{bad_cpu}` to fail"
            );
        }
        for ok_mem in ["48e9", ".5Gi", "48.500000000000000000000000000000Gi"] {
            let mut s = sm90_srv.clone();
            s.spec.backends[0].resources.memory = ok_mem.to_string();
            assert!(
                validate_fweserving_spec(&s.spec).is_ok(),
                "expected valid K8s memory quantity `{ok_mem}` to pass"
            );
        }
        for bad_path in ["/", "///", "/var/lib/fwe/cache/"] {
            let mut s = sm90_srv.clone();
            if let Some(d) = s.spec.backends[0].prompt_cache_disk.as_mut() {
                d.host_path = bad_path.to_string();
            }
            assert!(
                validate_fweserving_spec(&s.spec).is_err(),
                "expected bad hostPath `{bad_path}` to fail"
            );
        }
        for bad_mmproj in ["", "../escape.gguf", "/abs.gguf"] {
            let mut s = sm90_srv.clone();
            s.spec.backends[0].mmproj = Some(bad_mmproj.to_string());
            assert!(
                validate_fweserving_spec(&s.spec).is_err(),
                "expected bad mmproj `{bad_mmproj}` to fail standalone validation"
            );
        }
        let sm121_bundle = load_render_bundle(&testdata_dir().join("render/cuda-sm121"))?;
        let sm121_srv =
            sm121_bundle.servings[&("inference".to_string(), "glm-flash".to_string())].clone();
        for bad_addr in ["192.0.2.11:+9600", "[not-ipv6]:9600", "box#comment:9600"] {
            let mut s = sm121_srv.clone();
            if let Some(rt) = s.spec.backends[0].remote_tier.as_mut() {
                rt.boxes[0].addr = bad_addr.to_string();
            }
            assert!(
                validate_fweserving_spec(&s.spec).is_err(),
                "expected bad addr `{bad_addr}` to fail"
            );
        }
        let mut zero_host_bank = sm90_srv.clone();
        if let Some(b) = zero_host_bank.spec.backends[0].bank.as_mut() {
            b.host_mib = 0;
        }
        assert!(validate_fweserving_spec(&zero_host_bank.spec).is_err());

        let mut overflow_bank = sm90_srv.clone();
        if let Some(b) = overflow_bank.spec.backends[0].bank.as_mut() {
            b.host_mib = u64::MAX;
        }
        assert!(validate_fweserving_spec(&overflow_bank.spec).is_err());

        let mut cpu_hbm = sm90_srv;
        cpu_hbm.spec.backends[0].compute.kind = ComputeKind::Cpu;
        cpu_hbm.spec.backends[0].resources.gpu = None;
        assert!(validate_fweserving_spec(&cpu_hbm.spec).is_err());

        Ok(())
    }

    #[test]
    fn enforces_gold_order_ids_gold_configmaps_extended_gpu_resources_memory_pools_and_node_identity()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_operator_api::{FweModelStatus, ServingClientsSpec, ServingGpuResourceSpec};

        use super::validate_fweserving_spec;

        // 1. `FweModel.status.goldOrderIds` enforces `canary.orderId` even on `compute.kind: cpu`.
        let mut cpu_bundle = load_render_bundle(&testdata_dir().join("render/cpu"))?;
        let cpu_srv =
            cpu_bundle.servings[&("inference".to_string(), "qwen4-cpu".to_string())].clone();
        if let Some(m) = cpu_bundle
            .models
            .get_mut(&("inference".to_string(), "qwen4-q4".to_string()))
        {
            m.status = Some(FweModelStatus {
                gold_order_ids: vec!["ieee-lane32@v1".to_string()],
                ..Default::default()
            });
        }
        assert!(matches!(
            render_serving(&cpu_srv, &cpu_bundle),
            Err(ServingRenderError::OrderMismatch { .. })
        ));
        if let Some(m) = cpu_bundle
            .models
            .get_mut(&("inference".to_string(), "qwen4-q4".to_string()))
            && let Some(st) = m.status.as_mut()
        {
            st.gold_order_ids
                .push("ggml-cpu-neon@028082ef8".to_string());
        }
        assert!(render_serving(&cpu_srv, &cpu_bundle).is_ok());

        // 2. Co-located gold `v1/ConfigMap` (`canary.golds`) in `--from` validates `order_id` and `model_sha256`.
        let tmp_gold = tempfile::tempdir()?;
        fs::copy(
            testdata_dir().join("render/cpu/manifests.yaml"),
            tmp_gold.path().join("00-manifests.yaml"),
        )?;
        fs::write(
            tmp_gold.path().join("10-golds.yaml"),
            format!(
                r#"apiVersion: v1
kind: ConfigMap
metadata:
  name: qwen4-cpu-golds
  namespace: inference
  labels:
    {API_GROUP}/component: gold-table
data:
  order_id: ggml-cpu-neon@028082ef8
  model_sha256: "444444444444444444444444444444444444444444444444444444444444444c"
"#
            ),
        )?;
        assert!(render_serving_from_path(tmp_gold.path(), "qwen4-cpu", None).is_ok());

        fs::write(
            tmp_gold.path().join("10-golds.yaml"),
            format!(
                r#"apiVersion: v1
kind: ConfigMap
metadata:
  name: qwen4-cpu-golds
  namespace: inference
  labels:
    {API_GROUP}/component: gold-table
data:
  order_id: ieee-lane32@v1
  model_sha256: "444444444444444444444444444444444444444444444444444444444444444c"
"#
            ),
        )?;
        assert!(matches!(
            render_serving_from_path(tmp_gold.path(), "qwen4-cpu", None),
            Err(ServingRenderError::OrderMismatch { .. })
        ));

        fs::write(
            tmp_gold.path().join("10-golds.yaml"),
            format!(
                r#"apiVersion: v1
kind: ConfigMap
metadata:
  name: qwen4-cpu-golds
  namespace: inference
  labels:
    {API_GROUP}/component: gold-table
data:
  order_id: ggml-cpu-neon@028082ef8
  model_sha256: "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef"
"#
            ),
        )?;
        assert!(matches!(
            render_serving_from_path(tmp_gold.path(), "qwen4-cpu", None),
            Err(ServingRenderError::GoldConfigMapMismatch { .. })
        ));

        // 3. `resources.gpu.resource` rejects `memory`, `cpu`, empty-suffix `nvidia.com/`, and cross-vendor resources.
        let sm90_bundle = load_render_bundle(&testdata_dir().join("render/cuda-sm90"))?;
        let sm90_srv =
            sm90_bundle.servings[&("inference".to_string(), "glm-flash-sm90".to_string())].clone();
        for bad_res in [
            "memory",
            "cpu",
            "nvidia.com/",
            "nvidia.com/bad$char",
            "amd.com/gpu",
            "gpu.intel.com/xe",
        ] {
            let mut s = sm90_srv.clone();
            s.spec.backends[0].resources.gpu = Some(ServingGpuResourceSpec {
                resource: bad_res.to_string(),
                count: 1,
            });
            assert!(
                validate_fweserving_spec(&s.spec).is_err(),
                "expected GPU resource `{bad_res}` on CUDA backend to fail validation"
            );
        }

        // 4. `promptCacheRamMiB`, `promptCacheDisk.maxMiB`, and `bank.hbmMiB` byte-overflow and capacity checks.
        let mut overflow_cache_ram = sm90_srv.clone();
        overflow_cache_ram.spec.backends[0].prompt_cache_ram_mib = Some(u64::MAX);
        assert!(validate_fweserving_spec(&overflow_cache_ram.spec).is_err());

        let mut overflow_cache_disk = sm90_srv.clone();
        if let Some(d) = overflow_cache_disk.spec.backends[0]
            .prompt_cache_disk
            .as_mut()
        {
            d.max_mib = u64::MAX;
        }
        assert!(validate_fweserving_spec(&overflow_cache_disk.spec).is_err());

        // `bank.hostMiB` + `promptCacheRamMiB` exceeding `systemBytes` (`~451584 MiB` on `node-sm90`).
        let mut huge_cache_ram = sm90_srv.clone();
        huge_cache_ram.spec.backends[0].prompt_cache_ram_mib = Some(300_000);
        assert!(matches!(
            render_serving(&huge_cache_ram, &sm90_bundle),
            Err(ServingRenderError::NodeMemoryExceeded { .. })
        ));

        // `bank.hbmMiB` exceeding discrete `vramBytes` (`98304 MiB` on `node-sm90`).
        let mut huge_hbm = sm90_srv.clone();
        if let Some(b) = huge_hbm.spec.backends[0].bank.as_mut() {
            b.hbm_mib = 120_000;
        }
        assert!(matches!(
            render_serving(&huge_hbm, &sm90_bundle),
            Err(ServingRenderError::NodeMemoryExceeded { .. })
        ));

        // Unified-memory node (`vramBytes: None` on `node-sm121`, `131072 MiB` `systemBytes`) sums host + hbm against `systemBytes`.
        let sm121_bundle = load_render_bundle(&testdata_dir().join("render/cuda-sm121"))?;
        let mut uma_hbm =
            sm121_bundle.servings[&("inference".to_string(), "glm-flash".to_string())].clone();
        if let Some(b) = uma_hbm.spec.backends[0].bank.as_mut() {
            b.hbm_mib = 80_000;
        }
        assert!(matches!(
            render_serving(&uma_hbm, &sm121_bundle),
            Err(ServingRenderError::NodeMemoryExceeded { .. })
        ));

        // 5. Node identity, `> 63`-char FQDN nodeAffinity fallback, namespaced `FweNode`, orphan secret keys, and dangling non-YAML symlinks.
        let mut bad_node = sm90_srv.clone();
        bad_node.spec.backends[0].node = "bad/node$name".to_string();
        assert!(validate_fweserving_spec(&bad_node.spec).is_err());

        let long_fqdn = "worker-node-alpha-01.compute-pool-west.cluster.example.invalid.local";
        assert!(long_fqdn.len() > 63);
        let mut fqdn_bundle = load_render_bundle(&testdata_dir().join("render/cpu"))?;
        if let Some(m) = fqdn_bundle
            .models
            .get_mut(&("inference".to_string(), "qwen4-q4".to_string()))
        {
            m.spec.roots[0].node = long_fqdn.to_string();
        }
        let mut fqdn_srv =
            fqdn_bundle.servings[&("inference".to_string(), "qwen4-cpu".to_string())].clone();
        fqdn_srv.spec.backends[0].node = long_fqdn.to_string();
        let fqdn_rendered = render_serving(&fqdn_srv, &fqdn_bundle)?;
        let fqdn_pod = fqdn_rendered[0]
            .deployment
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .ok_or("missing pod spec")?;
        assert!(fqdn_pod.node_selector.is_none());
        assert!(fqdn_pod.affinity.is_some());

        let mut orphan_api_key = sm90_srv.clone();
        orphan_api_key.spec.clients = Some(ServingClientsSpec {
            classes_secret: None,
            classes_secret_key: String::new(),
            api_key_secret: None,
            api_key_secret_key: "api-key".to_string(),
        });
        assert!(validate_fweserving_spec(&orphan_api_key.spec).is_err());

        let mut orphan_classes_key = sm90_srv;
        orphan_classes_key.spec.clients = Some(ServingClientsSpec {
            classes_secret: None,
            classes_secret_key: "classes.txt".to_string(),
            api_key_secret: None,
            api_key_secret_key: String::new(),
        });
        assert!(validate_fweserving_spec(&orphan_classes_key.spec).is_err());

        let tmp_ns_node = tempfile::tempdir()?;
        fs::write(
            tmp_ns_node.path().join("bad-fwenode.yaml"),
            format!(
                r#"apiVersion: {API_GROUP}/{API_VERSION}
kind: FweNode
metadata:
  name: node-a
  namespace: inference
spec:
  probe: true
"#
            ),
        )?;
        assert!(matches!(
            load_render_bundle(tmp_ns_node.path()),
            Err(ServingRenderError::YamlParse { .. })
        ));

        #[cfg(unix)]
        {
            let tmp_dangling = tempfile::tempdir()?;
            fs::copy(
                testdata_dir().join("render/cpu/manifests.yaml"),
                tmp_dangling.path().join("manifests.yaml"),
            )?;
            // Dangling non-YAML symlink is ignored.
            std::os::unix::fs::symlink(
                tmp_dangling.path().join("missing-target.txt"),
                tmp_dangling.path().join("dangling.txt"),
            )?;
            assert!(render_serving_from_path(tmp_dangling.path(), "qwen4-cpu", None).is_ok());

            // Dangling `.yaml` symlink still surfaces an I/O error.
            std::os::unix::fs::symlink(
                tmp_dangling.path().join("missing-manifest.yaml"),
                tmp_dangling.path().join("broken.yaml"),
            )?;
            assert!(matches!(
                render_serving_from_path(tmp_dangling.path(), "qwen4-cpu", None),
                Err(ServingRenderError::Io { .. })
            ));
        }

        // 6. Unlabeled co-located gold ConfigMap missing `order_id`/`model_sha256` or having top-level `dta:` typo is rejected.
        fs::write(
            tmp_gold.path().join("10-golds.yaml"),
            r"apiVersion: v1
kind: ConfigMap
metadata:
  name: qwen4-cpu-golds
  namespace: inference
data:
  unrelated_key: value
",
        )?;
        assert!(matches!(
            render_serving_from_path(tmp_gold.path(), "qwen4-cpu", None),
            Err(ServingRenderError::GoldConfigMapMismatch { .. })
        ));

        fs::write(
            tmp_gold.path().join("10-golds.yaml"),
            r#"apiVersion: v1
kind: ConfigMap
metadata:
  name: qwen4-cpu-golds
  namespace: inference
dta:
  order_id: ggml-cpu-neon@028082ef8
  model_sha256: "444444444444444444444444444444444444444444444444444444444444444c"
"#,
        )?;
        assert!(matches!(
            render_serving_from_path(tmp_gold.path(), "qwen4-cpu", None),
            Err(ServingRenderError::YamlParse { .. })
        ));

        // 7. `amdgpu` GTT spill from `bank.hbmMiB` (`hbm_bytes - vramBytes`) is charged against `systemBytes`.
        let mut hip_bundle = load_render_bundle(&testdata_dir().join("render/hip-gfx1151"))?;
        if let Some(m) = hip_bundle.models.get_mut(&(
            "inference".to_string(),
            "glm-5-3-flash-q2-resident".to_string(),
        )) {
            m.spec.store = Some(fwe_operator_api::ModelStoreSpec {
                path: "experts-q2.k3xs".to_string(),
                format: fwe_operator_api::StoreFormat::K3xsV1,
                sha256: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
                    .to_string(),
            });
            m.spec.roots[0].store_host_path = Some("/var/lib/fwe/store".to_string());
        }
        let mut hip_gtt_spill =
            hip_bundle.servings[&("inference".to_string(), "glm-flash-hip".to_string())].clone();
        // `node-gfx1151` has `systemBytes = 61 GiB` (~62464 MiB), `vramBytes = 128 GiB` (131072 MiB), `gttBytes = 31 GiB` (31744 MiB).
        // `hostMiB: 50000` + `hbmMiB: 150000` spills `18928 MiB` into GTT (`50000 + 18928 = 68928 MiB > 62464 MiB`).
        hip_gtt_spill.spec.backends[0].bank = Some(fwe_operator_api::ServingBankSpec {
            host_mib: 50_000,
            hbm_mib: 150_000,
            reserve_mib: None,
            lfu_half_life: None,
            second_chance: None,
        });
        assert!(matches!(
            render_serving(&hip_gtt_spill, &hip_bundle),
            Err(ServingRenderError::NodeMemoryExceeded { .. })
        ));

        // 8. Invalid toleration keys (`bad/key/slash`, `bad$key`) and values (`bad$val`) are rejected.
        for (bad_k, bad_v) in [
            (Some("bad/key/slash"), Some("ok")),
            (Some("bad$key"), Some("ok")),
            (Some("valid.example.invalid/key"), Some("bad$val")),
        ] {
            let mut bad_tol_srv = hip_gtt_spill.clone();
            bad_tol_srv.spec.backends[0].bank = None;
            bad_tol_srv.spec.backends[0].tolerations =
                Some(vec![fwe_operator_api::ServingTolerationSpec {
                    key: bad_k.map(ToString::to_string),
                    operator: Some("Equal".to_string()),
                    value: bad_v.map(ToString::to_string),
                    effect: Some("NoSchedule".to_string()),
                    toleration_seconds: None,
                }]);
            assert!(
                validate_fweserving_spec(&bad_tol_srv.spec).is_err(),
                "expected invalid toleration ({bad_k:?}, {bad_v:?}) to fail"
            );
        }

        Ok(())
    }

    // ---- FweServing rollout state machine tests ----

    const SERVING_NS: &str = "inference";
    const SERVING_NAME: &str = "glm-flash";
    const BACKEND_NAME: &str = "backend-a";
    const MODEL_NAME: &str = "model-q4";
    const GOLD_ORDER: &str = "cuda-mmvq-fourwarp-fastmath@028082ef8";
    const MODEL_SHA: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const BACKEND_IMAGE: &str = "ghcr.io/xerootg/fwe-engine@sha256:1111111111111111111111111111111111111111111111111111111111111111";

    fn fweservings_col() -> String {
        format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{SERVING_NS}/fweservings")
    }
    fn fwemodels_col() -> String {
        format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{SERVING_NS}/fwemodels")
    }
    fn jobs_col() -> String {
        format!("/apis/batch/v1/namespaces/{SERVING_NS}/jobs")
    }
    fn cms_col() -> String {
        format!("/api/v1/namespaces/{SERVING_NS}/configmaps")
    }
    fn deployments_col() -> String {
        format!("/apis/apps/v1/namespaces/{SERVING_NS}/deployments")
    }
    fn pods_col() -> String {
        format!("/api/v1/namespaces/{SERVING_NS}/pods")
    }

    fn sample_clients() -> ServingClientsSpec {
        ServingClientsSpec {
            classes_secret: None,
            classes_secret_key: String::new(),
            api_key_secret: Some("serving-api-key".to_string()),
            api_key_secret_key: String::new(),
        }
    }

    fn sample_backend(soak_hours: u32) -> fwe_operator_api::ServingBackendSpec {
        fwe_operator_api::ServingBackendSpec {
            name: BACKEND_NAME.to_string(),
            node: "node-a".to_string(),
            model: MODEL_NAME.to_string(),
            mmproj: None,
            alias: None,
            image: BACKEND_IMAGE.to_string(),
            compute: fwe_operator_api::ComputeSpec {
                kind: fwe_operator_api::ComputeKind::Cuda,
                arch: Some("sm_121".to_string()),
            },
            threads: Some(8),
            slots: ServingSlotsSpec {
                count: 4,
                ctx_per_slot: Some(32_768),
                per_slot_ctx: Vec::new(),
                reserve: 1,
            },
            bank: None,
            prompt_cache_ram_mib: None,
            prompt_cache_disk: None,
            expert_placement: None,
            remote_tier: None,
            router: None,
            resources: fwe_operator_api::ServingResourcesSpec {
                cpu: "8".to_string(),
                memory: "32Gi".to_string(),
                gpu: None,
            },
            runtime_class_name: None,
            tolerations: None,
            pod_labels: BTreeMap::new(),
            termination_grace_period_seconds: 300,
            canary: ServingCanarySpec {
                order_id: GOLD_ORDER.to_string(),
                golds: "golds-a".to_string(),
                soak_hours,
            },
        }
    }

    fn sample_serving(
        phase: ServingPhase,
        auto_promote: bool,
        soak_hours: u32,
        clients: Option<ServingClientsSpec>,
    ) -> FweServing {
        let mut serving = FweServing::new(
            SERVING_NAME,
            fwe_operator_api::FweServingSpec {
                phase,
                auto_promote,
                router: Some(ServingRouterSpec {
                    config_map: "router-cm".to_string(),
                    deployment: None,
                    backend_order: vec![BACKEND_NAME.to_string()],
                }),
                clients,
                backends: vec![sample_backend(soak_hours)],
            },
        );
        serving.metadata.namespace = Some(SERVING_NS.to_string());
        serving.metadata.uid = Some("00000000-0000-0000-0000-00000000c0de".to_string());
        serving
    }

    fn sample_model(gold_order_ids: Vec<String>) -> FweModel {
        let mut model = FweModel::new(
            MODEL_NAME,
            FweModelSpec {
                family: ModelFamily::Glm5,
                quant: "UD-Q4_K_XL".to_string(),
                files: vec![ModelFileSpec {
                    path: "model.gguf".to_string(),
                    sha256: MODEL_SHA.to_string(),
                }],
                store: None,
                snapshot: None,
                roots: vec![ModelNodeRootSpec {
                    node: "node-a".to_string(),
                    host_path: "/var/lib/fwe/models/q4".to_string(),
                    store_host_path: None,
                    snapshot_host_path: None,
                }],
            },
        );
        model.metadata.namespace = Some(SERVING_NS.to_string());
        model.status = Some(FweModelStatus {
            nodes: vec![ModelNodeVerificationStatus {
                node: "node-a".to_string(),
                verified: true,
                ..ModelNodeVerificationStatus::default()
            }],
            gold_order_ids,
            ..FweModelStatus::default()
        });
        model
    }

    fn sample_gold_cm(order_id: &str, model_sha: &str) -> k8s_openapi::api::core::v1::ConfigMap {
        k8s_openapi::api::core::v1::ConfigMap {
            metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                name: Some("golds-a".to_string()),
                namespace: Some(SERVING_NS.to_string()),
                ..Default::default()
            },
            data: Some(BTreeMap::from([
                ("order_id".to_string(), order_id.to_string()),
                ("model_sha256".to_string(), model_sha.to_string()),
            ])),
            ..Default::default()
        }
    }

    fn seed_common(server: &MockApiserver, serving: &FweServing, model: &FweModel) {
        server.seed(&fweservings_col(), serving).ok();
        server.seed(&fwemodels_col(), model).ok();
        server
            .seed(&cms_col(), &sample_gold_cm(GOLD_ORDER, MODEL_SHA))
            .ok();
    }

    fn stored_serving(server: &MockApiserver) -> Result<FweServing, Box<dyn std::error::Error>> {
        server
            .get_stored::<FweServing>(&fweservings_col(), SERVING_NAME)
            .ok_or_else(|| "stored FweServing missing".into())
    }

    fn backend_status(
        serving: &FweServing,
    ) -> Result<&fwe_operator_api::ServingBackendStatus, Box<dyn std::error::Error>> {
        serving
            .status
            .as_ref()
            .and_then(|st| st.backends.iter().find(|b| b.name == BACKEND_NAME))
            .ok_or_else(|| "backend status missing".into())
    }

    fn condition<'a>(
        serving: &'a FweServing,
        type_: &str,
    ) -> Result<&'a fwe_operator_api::Condition, Box<dyn std::error::Error>> {
        serving
            .status
            .as_ref()
            .and_then(|st| st.conditions.iter().find(|c| c.type_ == type_))
            .ok_or_else(|| format!("condition `{type_}` missing").into())
    }

    fn mark_deployment_ready(server: &MockApiserver) -> Result<(), Box<dyn std::error::Error>> {
        mark_named_backend_ready(server, BACKEND_NAME)
    }

    fn mark_named_backend_ready(
        server: &MockApiserver,
        backend_name: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dep_name = serving_backend_resource_name(SERVING_NAME, backend_name);
        let mut dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or_else(|| "deployment missing".to_string())?;
        let generation = dep.metadata.generation.unwrap_or(1);
        dep.status = Some(DeploymentStatus {
            observed_generation: Some(generation),
            ready_replicas: Some(1),
            updated_replicas: Some(1),
            replicas: Some(1),
            ..Default::default()
        });
        server.seed(&deployments_col(), &dep)?;
        // Seed one running pod with zero restarts so soak restart accounting starts at 0.
        let base = serving_backend_resource_name(SERVING_NAME, backend_name);
        let mut labels = BTreeMap::new();
        labels.insert("app.kubernetes.io/name".to_string(), base.clone());
        labels.insert(format!("{API_GROUP}/backend"), backend_name.to_string());
        labels.insert(format!("{API_GROUP}/serving"), SERVING_NAME.to_string());
        let pod = k8s_openapi::api::core::v1::Pod {
            metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                name: Some(format!("{base}-pod-a")),
                namespace: Some(SERVING_NS.to_string()),
                labels: Some(labels),
                ..Default::default()
            },
            status: Some(PodStatus {
                phase: Some("Running".to_string()),
                container_statuses: Some(vec![ContainerStatus {
                    name: "fwe-engine".to_string(),
                    restart_count: 0,
                    ..Default::default()
                }]),
                ..Default::default()
            }),
            ..Default::default()
        };
        server.seed(&pods_col(), &pod)?;
        Ok(())
    }

    fn canary_report_json(fields: &[(&str, String)]) -> String {
        let mut map = serde_json::Map::new();
        for (k, v) in fields {
            let val = match v.parse::<u32>() {
                Ok(n) if v.bytes().all(|b| b.is_ascii_digit()) => {
                    serde_json::Value::Number(n.into())
                }
                _ => serde_json::Value::String(v.clone()),
            };
            map.insert((*k).to_string(), val);
        }
        serde_json::Value::Object(map).to_string()
    }

    fn pass_report() -> String {
        canary_report_json(&[
            ("result", "Pass".to_string()),
            ("orderId", GOLD_ORDER.to_string()),
            ("digestsChecked", "12".to_string()),
            ("report", "12/12 prompt digests matched".to_string()),
        ])
    }

    async fn reconcile_at(
        server: &MockApiserver,
        serving: &FweServing,
        t0: jiff::Timestamp,
        offset_secs: i64,
    ) -> Result<ServingReconcileOutcome, Box<dyn std::error::Error>> {
        let cfg = ServingReconcileConfig {
            canary_image: None,
            canary_active_deadline_secs: super::DEFAULT_CANARY_ACTIVE_DEADLINE_SECS,
            observed_router_5xx: BTreeMap::new(),
        };
        let client = server.client();
        Ok(reconcile_fweserving(
            &client,
            serving,
            &cfg,
            t0 + SignedDuration::from_secs(offset_secs),
        )
        .await?)
    }

    #[test]
    fn golden_serving_canary_job_matches_committed_yaml() -> Result<(), Box<dyn std::error::Error>>
    {
        let serving = sample_serving(ServingPhase::Canary, true, 24, Some(sample_clients()));
        let backend = &serving.spec.backends[0];
        let digest = canary_backend_spec_digest(
            &serving,
            backend,
            Some(MODEL_SHA),
            None,
            Some("0123456789abcdef"),
        );
        let job = build_serving_canary_job(&serving, backend, None, Some(1_800), &digest)?;
        let mut rendered = serde_saphyr::to_string(&job)?;
        if !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        let expected = fs::read_to_string(testdata_dir().join("golden/serving-canary-job.yaml"))?;
        assert_eq!(
            rendered, expected,
            "generated canary Job YAML drifted from testdata/golden/serving-canary-job.yaml"
        );
        Ok(())
    }

    #[test]
    fn serving_canary_job_covers_all_clients_auth_combinations()
    -> Result<(), Box<dyn std::error::Error>> {
        let script_of = |job: &k8s_openapi::api::batch::v1::Job| -> String {
            job.spec
                .as_ref()
                .and_then(|s| s.template.spec.as_ref())
                .and_then(|ps| ps.containers.first())
                .and_then(|c| c.command.as_ref())
                .and_then(|cmd| cmd.get(2))
                .cloned()
                .unwrap_or_default()
        };
        let env_names = |job: &k8s_openapi::api::batch::v1::Job| -> Vec<String> {
            job.spec
                .as_ref()
                .and_then(|s| s.template.spec.as_ref())
                .and_then(|ps| ps.containers.first())
                .and_then(|c| c.env.as_ref())
                .map(|envs| envs.iter().map(|e| e.name.clone()).collect())
                .unwrap_or_default()
        };
        let has_classes_volume = |job: &k8s_openapi::api::batch::v1::Job| -> bool {
            job.spec
                .as_ref()
                .and_then(|s| s.template.spec.as_ref())
                .and_then(|ps| ps.volumes.as_ref())
                .is_some_and(|vs| vs.iter().any(|v| v.name == "client-classes"))
        };

        let none_serving = sample_serving(ServingPhase::Canary, true, 24, None);
        let job = build_serving_canary_job(
            &none_serving,
            &none_serving.spec.backends[0],
            None,
            None,
            "0123456789abcdef",
        )?;
        assert!(script_of(&job).contains("--no-auth"));
        assert!(env_names(&job).is_empty());
        assert!(!has_classes_volume(&job));
        assert!(
            job.spec
                .as_ref()
                .and_then(|s| s.active_deadline_seconds)
                .is_none()
        );

        let api_serving = sample_serving(ServingPhase::Canary, true, 24, Some(sample_clients()));
        let job = build_serving_canary_job(
            &api_serving,
            &api_serving.spec.backends[0],
            None,
            None,
            "0123456789abcdef",
        )?;
        assert!(script_of(&job).contains("--api-key-env FWE_API_KEY"));
        assert!(!script_of(&job).contains("secondary-api-key-env"));
        assert_eq!(env_names(&job), vec!["FWE_API_KEY".to_string()]);
        assert!(!has_classes_volume(&job));
        let env = job
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|ps| ps.containers.first())
            .and_then(|c| c.env.as_ref())
            .ok_or("env missing")?;
        let secret_ref = env[0]
            .value_from
            .as_ref()
            .and_then(|src| src.secret_key_ref.as_ref());
        assert_eq!(secret_ref.map(|s| s.name.as_str()), Some("serving-api-key"));
        assert_eq!(secret_ref.map(|s| s.key.as_str()), Some("api-key"));

        let mut both = sample_clients();
        both.classes_secret = Some("client-classes".to_string());
        both.classes_secret_key = String::new();
        let both_serving = sample_serving(ServingPhase::Canary, true, 24, Some(both));
        let job = build_serving_canary_job(
            &both_serving,
            &both_serving.spec.backends[0],
            None,
            None,
            "0123456789abcdef",
        )?;
        let script = script_of(&job);
        assert!(script.contains("--api-key-env FWE_API_KEY"));
        assert!(script.contains("--secondary-api-key-env FWE_SECONDARY_API_KEY"));
        assert!(script.contains("/client-classes/classes.txt"));
        assert!(!script.contains("echo"));
        assert_eq!(env_names(&job), vec!["FWE_API_KEY".to_string()]);
        assert!(has_classes_volume(&job));

        let classes_only = sample_clients();
        let mut classes_only = ServingClientsSpec {
            api_key_secret: None,
            ..classes_only
        };
        classes_only.classes_secret = Some("client-classes".to_string());
        let classes_serving = sample_serving(ServingPhase::Canary, true, 24, Some(classes_only));
        let job = build_serving_canary_job(
            &classes_serving,
            &classes_serving.spec.backends[0],
            None,
            None,
            "0123456789abcdef",
        )?;
        let script = script_of(&job);
        assert!(script.contains("FWE_API_KEY=\"$k1\""));
        assert!(script.contains("--api-key-env FWE_API_KEY"));
        assert!(env_names(&job).is_empty());
        assert!(has_classes_volume(&job));

        Ok(())
    }

    #[test]
    fn canary_job_names_and_digests_are_deterministic_and_collision_free() {
        let a = serving_canary_job_name("serving-a", "b-node");
        let b = serving_canary_job_name("serving", "a-b-node");
        assert_ne!(a, b);
        assert!(a.len() <= 63);
        assert!(b.len() <= 63);
        assert!(a.starts_with("fwe-canary-"));

        let long_s = "s".repeat(120);
        let long_b = "b".repeat(120);
        assert!(serving_canary_job_name(&long_s, &long_b).len() <= 63);

        let mut serving = sample_serving(ServingPhase::Canary, true, 24, Some(sample_clients()));
        let base = canary_backend_spec_digest(
            &serving,
            &serving.spec.backends[0],
            Some(MODEL_SHA),
            None,
            Some("abcd"),
        );
        assert_eq!(base.len(), 16);
        // Identical inputs produce identical digests.
        assert_eq!(
            canary_backend_spec_digest(
                &serving,
                &serving.spec.backends[0],
                Some(MODEL_SHA),
                None,
                Some("abcd")
            ),
            base
        );
        // Any canary-affecting input change produces a different digest.
        serving.spec.backends[0].image = "ghcr.io/xerootg/fwe-engine:other".to_string();
        assert_ne!(
            canary_backend_digest_for(&serving, Some("abcd"), None),
            base
        );
        serving = sample_serving(ServingPhase::Canary, true, 24, Some(sample_clients()));
        if let Some(c) = serving.spec.clients.as_mut() {
            c.api_key_secret = Some("other-key".to_string());
        }
        assert_ne!(
            canary_backend_digest_for(&serving, Some("abcd"), None),
            base
        );
        serving = sample_serving(ServingPhase::Canary, true, 24, Some(sample_clients()));
        assert_ne!(
            canary_backend_digest_for(&serving, Some("ffff"), None),
            base
        );
    }

    fn canary_backend_digest_for(
        serving: &FweServing,
        golds_digest: Option<&str>,
        store_sha: Option<&str>,
    ) -> String {
        canary_backend_spec_digest(
            serving,
            &serving.spec.backends[0],
            Some(MODEL_SHA),
            store_sha,
            golds_digest,
        )
    }

    #[test]
    fn canary_report_parser_and_evaluator_cover_pass_fail_and_order_mismatch()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::CanaryJobReport;

        let backend = sample_serving(ServingPhase::Canary, true, 24, None)
            .spec
            .backends
            .remove(0);

        // Tolerates diagnostic noise and parses the single JSON verdict.
        let noisy = format!(
            "health check ok\ncanary-fwe.sh: starting\n{}\ntrailing diagnostics\n",
            pass_report()
        );
        let report = parse_canary_job_report_from_logs(&noisy)?;
        assert_eq!(report.result, "Pass");
        assert_eq!(report.order_id.as_deref(), Some(GOLD_ORDER));
        assert_eq!(report.digests_checked, 12);
        assert!(
            matches!(
                evaluate_canary_job_report(&report, &backend),
                CanaryEvaluation::Pass {
                    digests_checked: 12,
                    ..
                }
            ),
            "clean Pass with matching orderId and positive digests must evaluate to Pass"
        );

        // DigestMismatch is a plain Fail (not an order mismatch) and keeps digests.
        let digest_mismatch = CanaryJobReport {
            result: "Fail".to_string(),
            reason: Some("DigestMismatch".to_string()),
            order_id: Some(GOLD_ORDER.to_string()),
            expected_order_id: Some(GOLD_ORDER.to_string()),
            weights: None,
            digests_checked: 3,
            at: None,
            report: Some("prompt 4 of 12 mismatched".to_string()),
            errors: Vec::new(),
        };
        assert!(
            matches!(
                evaluate_canary_job_report(&digest_mismatch, &backend),
                CanaryEvaluation::Fail {
                    order_mismatch: false,
                    digests_checked: 3,
                    ..
                }
            ),
            "digest mismatch must not classify as OrderMismatch"
        );

        // `reason == "OrderMismatch"` classifies as OrderMismatch with digests forced to 0.
        let order_reason = CanaryJobReport {
            reason: Some("OrderMismatch".to_string()),
            ..digest_mismatch.clone()
        };
        assert!(matches!(
            evaluate_canary_job_report(&order_reason, &backend),
            CanaryEvaluation::Fail {
                order_mismatch: true,
                digests_checked: 0,
                ..
            }
        ));

        // A differing observed orderId classifies as OrderMismatch with digests forced to 0.
        let wrong_order = CanaryJobReport {
            result: "Pass".to_string(),
            order_id: Some("other-order@v2".to_string()),
            digests_checked: 12,
            ..digest_mismatch.clone()
        };
        assert!(
            matches!(
                evaluate_canary_job_report(&wrong_order, &backend),
                CanaryEvaluation::Fail { order_mismatch: true, order_id: Some(obs), digests_checked: 0, .. } if obs == "other-order@v2"
            ),
            "a Pass with a wrong orderId must classify as OrderMismatch, never Pass"
        );

        // `Captured` is never accepted as Pass.
        let captured = CanaryJobReport {
            result: "Captured".to_string(),
            order_id: Some(GOLD_ORDER.to_string()),
            digests_checked: 12,
            ..digest_mismatch
        };
        assert!(matches!(
            evaluate_canary_job_report(&captured, &backend),
            CanaryEvaluation::Fail {
                order_mismatch: false,
                ..
            }
        ));

        // A Pass with zero digests is rejected.
        let zero_digests = CanaryJobReport {
            result: "Pass".to_string(),
            order_id: Some(GOLD_ORDER.to_string()),
            digests_checked: 0,
            ..captured
        };
        assert!(matches!(
            evaluate_canary_job_report(&zero_digests, &backend),
            CanaryEvaluation::Fail {
                order_mismatch: false,
                digests_checked: 0,
                ..
            }
        ));

        // HealthTimeout early failure is a plain Fail.
        let health_timeout = parse_canary_job_report_from_logs(&canary_report_json(&[
            ("result", "Captured".to_string()),
            ("reason", "HealthTimeout".to_string()),
            ("expectedOrderId", GOLD_ORDER.to_string()),
        ]))?;
        assert!(matches!(
            evaluate_canary_job_report(&health_timeout, &backend),
            CanaryEvaluation::Fail {
                order_mismatch: false,
                ..
            }
        ));

        // Multiple JSON report lines are rejected.
        let multi = format!("{}\n{}\n", pass_report(), pass_report());
        assert!(matches!(
            parse_canary_job_report_from_logs(&multi),
            Err(ServingRenderError::InvalidCanaryReport(_))
        ));

        // Logs over the 1 MiB limit are rejected.
        let oversized = "x".repeat(1_048_579);
        assert!(matches!(
            parse_canary_job_report_from_logs(&oversized),
            Err(ServingRenderError::InvalidCanaryReport(_))
        ));

        // A log with no JSON at all is rejected.
        assert!(parse_canary_job_report_from_logs("no json here\n").is_err());
        Ok(())
    }

    fn canary_job_name() -> String {
        serving_canary_job_name(SERVING_NAME, BACKEND_NAME)
    }

    fn router_write_indexes(server: &MockApiserver) -> (Vec<usize>, Vec<usize>) {
        let writes = server.writes();
        let router_idx: Vec<usize> = writes
            .iter()
            .enumerate()
            .filter(|(_, w)| w.path.contains("/configmaps/router-cm"))
            .map(|(i, _)| i)
            .collect();
        let scale_idx: Vec<usize> = writes
            .iter()
            .enumerate()
            .filter(|(_, w)| w.path.contains("/deployments/") && !w.is_status)
            .map(|(i, _)| i)
            .collect();
        (router_idx, scale_idx)
    }

    /// Indexes of recorded non-status writes against one named `Deployment`.
    fn deployment_write_indexes(server: &MockApiserver, dep_name: &str) -> Vec<usize> {
        let suffix = format!("/deployments/{dep_name}");
        server
            .writes()
            .iter()
            .enumerate()
            .filter(|(_, w)| !w.is_status && w.path.ends_with(&suffix))
            .map(|(i, _)| i)
            .collect()
    }

    /// Externally managed `llm-router` `Deployment` with foreign annotations, replicas,
    /// and container args that the checksum patch must never disturb.
    fn sample_router_deployment(name: &str) -> k8s_openapi::api::apps::v1::Deployment {
        k8s_openapi::api::apps::v1::Deployment {
            metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                name: Some(name.to_string()),
                namespace: Some(SERVING_NS.to_string()),
                ..Default::default()
            },
            spec: Some(k8s_openapi::api::apps::v1::DeploymentSpec {
                replicas: Some(2),
                selector: k8s_openapi::apimachinery::pkg::apis::meta::v1::LabelSelector::default(),
                template: k8s_openapi::api::core::v1::PodTemplateSpec {
                    metadata: Some(k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some("llm-router".to_string()),
                        annotations: Some(BTreeMap::from([(
                            "example.com/static-rev".to_string(),
                            "v1".to_string(),
                        )])),
                        ..Default::default()
                    }),
                    spec: Some(k8s_openapi::api::core::v1::PodSpec {
                        containers: vec![k8s_openapi::api::core::v1::Container {
                            name: "router".to_string(),
                            image: Some("ghcr.io/xerootg/llm-router:test".to_string()),
                            args: Some(vec![
                                "--config".to_string(),
                                "/etc/llm-router/router.yaml".to_string(),
                            ]),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }),
                },
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    /// Reads the router `Deployment` pod-template backends checksum annotation.
    fn stored_router_checksum(
        server: &MockApiserver,
        dep_name: &str,
    ) -> Result<Option<String>, Box<dyn std::error::Error>> {
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), dep_name)
            .ok_or("router deployment missing")?;
        Ok(dep
            .spec
            .as_ref()
            .and_then(|s| s.template.metadata.as_ref())
            .and_then(|m| m.annotations.as_ref())
            .and_then(|a| a.get(&super::annotation_router_backends_checksum_key()))
            .cloned())
    }

    /// Removes the checksum annotation from the stored router `Deployment` so the next
    /// reconcile must self-heal it.
    fn strip_router_checksum(
        server: &MockApiserver,
        dep_name: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), dep_name)
            .ok_or("router deployment missing")?;
        if let Some(annotations) = dep
            .spec
            .as_mut()
            .and_then(|s| s.template.metadata.as_mut())
            .and_then(|m| m.annotations.as_mut())
        {
            annotations.remove(&super::annotation_router_backends_checksum_key());
        }
        server.seed(&deployments_col(), &dep)?;
        Ok(())
    }

    /// Walks a fresh mock from `Parked` through a passing canary to the first
    /// post-ingest reconcile, returning the outcome of that reconcile.
    async fn walk_to_first_router_membership(
        server: &MockApiserver,
        serving: &FweServing,
        t0: jiff::Timestamp,
    ) -> Result<ServingReconcileOutcome, Box<dyn std::error::Error>> {
        seed_common(server, serving, &sample_model(Vec::new()));
        reconcile_at(server, serving, t0, 0).await?;
        let srv = stored_serving(server)?;
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(server, &canary_srv, t0, 0).await?;
        mark_deployment_ready(server)?;
        let srv = stored_serving(server)?;
        reconcile_at(server, &srv, t0, 60).await?;
        let srv = stored_serving(server)?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        reconcile_at(server, &srv, t0, 120).await
    }

    #[tokio::test]
    async fn passing_canary_walk_parks_canaries_soaks_promotes_and_parks_cleanly()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let serving = sample_serving(ServingPhase::Parked, true, 24, Some(sample_clients()));
        let model = sample_model(Vec::new());
        seed_common(&server, &serving, &model);

        // 1. Parked: Parked status, zero replicas, zero router writes (nothing was ever in it).
        reconcile_at(&server, &serving, t0, 0).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Parked);
        assert!(!b.in_router);
        assert!(b.canary.is_none());
        let dep_name = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("parked deployment missing")?;
        assert_eq!(dep.spec.as_ref().and_then(|s| s.replicas), Some(0));
        let (router_idx, _) = router_write_indexes(&server);
        assert!(
            router_idx.is_empty(),
            "parked with empty history must not write the router ConfigMap"
        );

        // 2. Canary phase, model verified, Deployment not yet ready: Loading at 1 replica.
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Loading);
        assert_eq!(b.last_applied_phase, Some(ServingPhase::Canary));
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        assert_eq!(dep.spec.as_ref().and_then(|s| s.replicas), Some(1));
        assert!(
            server
                .get_stored::<k8s_openapi::api::batch::v1::Job>(&jobs_col(), &canary_job_name())
                .is_none()
        );

        // 3. Deployment ready: canary Job is scheduled and status enters Canarying with canary cleared.
        mark_deployment_ready(&server)?;
        let mut ready_srv = srv.clone();
        ready_srv.status = srv.status.clone();
        server.seed(&fweservings_col(), &ready_srv)?;
        reconcile_at(&server, &ready_srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Canarying);
        assert!(
            b.canary.is_none(),
            "entering Canarying must clear a sticky canary verdict"
        );
        let created_job: k8s_openapi::api::batch::v1::Job = server
            .get_stored(&jobs_col(), &canary_job_name())
            .ok_or("canary Job missing")?;
        assert_eq!(
            created_job
                .metadata
                .annotations
                .as_ref()
                .and_then(|a| a.get(&super::annotation_canary_spec_digest_key()))
                .map(String::len),
            Some(16)
        );

        // 4. Passing canary report ingested: Soaking, appended to the router, baseline restarts recorded.
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        server.clear_writes();
        reconcile_at(&server, &srv, t0, 120).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Soaking);
        assert!(b.in_router);
        assert_eq!(
            b.canary.as_ref().map(|c| c.result),
            Some(CanaryResult::Pass)
        );
        assert_eq!(b.canary.as_ref().map(|c| c.digests_checked), Some(12));
        assert_eq!(b.soak_baseline_restarts, Some(0));
        assert!(b.soak_started_at.is_some());
        let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router ConfigMap missing")?;
        let backends_yaml = router_cm
            .data
            .as_ref()
            .and_then(|d| d.get("backends.yaml"))
            .ok_or("backends.yaml missing")?;
        assert!(
            backends_yaml.contains("name: backend-a"),
            "router entry missing: {backends_yaml}"
        );
        assert!(
            backends_yaml.contains("reserve_slots: 1"),
            "reserve_slots missing: {backends_yaml}"
        );
        assert!(backends_yaml.contains("http://fwe-glm-flash-backend-a.inference.svc:8080"));
        assert!(backends_yaml.contains("signals: fwe"));

        // 5. Mid-soak reconcile stays Soaking (auto-promote waits for soakHours).
        server.clear_writes();
        reconcile_at(&server, &srv, t0, 60 * 60 * 12).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Soaking);

        // 6. Clock advances past soakHours with autoPromote: promoted to Serving, Ready condition True.
        reconcile_at(&server, &srv, t0, 60 * 60 * 25).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Serving);
        assert!(b.in_router);
        assert!(b.soak_started_at.is_none());
        assert_eq!(
            condition(&srv, CONDITION_READY)?.status,
            ConditionStatus::True
        );
        assert_eq!(condition(&srv, CONDITION_READY)?.reason, "Serving");
        assert_eq!(
            condition(&srv, CONDITION_FAILED)?.status,
            ConditionStatus::False
        );
        assert_eq!(condition(&srv, CONDITION_FAILED)?.reason, "NoFailures");

        // 7. Parked again: router ConfigMap is written BEFORE the Deployment is scaled to 0,
        //    and the sticky Pass canary verdict is preserved.
        let mut parked_srv = srv.clone();
        parked_srv.spec.phase = ServingPhase::Parked;
        server.seed(&fweservings_col(), &parked_srv)?;
        server.clear_writes();
        reconcile_at(&server, &parked_srv, t0, 60 * 60 * 25).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Parked);
        assert!(!b.in_router);
        assert_eq!(
            b.canary.as_ref().map(|c| c.result),
            Some(CanaryResult::Pass),
            "sticky Pass must survive Parking"
        );
        assert!(
            b.canary_spec_digest.is_some(),
            "sticky canary digest must survive Parking"
        );
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        assert_eq!(dep.spec.as_ref().and_then(|s| s.replicas), Some(0));
        let (router_idx, dep_idx) = router_write_indexes(&server);
        assert!(
            !router_idx.is_empty(),
            "parked must write the router ConfigMap to remove the backend"
        );
        assert!(
            router_idx.iter().all(|r| dep_idx.iter().any(|d| d > r)),
            "router ConfigMap write must precede the Deployment scale-down writes (router={router_idx:?}, dep={dep_idx:?})"
        );
        let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router ConfigMap missing")?;
        let backends_yaml = router_cm
            .data
            .as_ref()
            .and_then(|d| d.get("backends.yaml"))
            .ok_or("backends.yaml")?;
        assert!(
            !backends_yaml.contains("backend-a"),
            "parked backend must leave the router: {backends_yaml}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn failing_canary_walk_fails_without_router_writes_and_recanary_clears_sticky_fail()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let serving = sample_serving(ServingPhase::Parked, true, 24, Some(sample_clients()));
        let model = sample_model(Vec::new());
        seed_common(&server, &serving, &model);

        // Bring the backend up to Canarying via the same walk as the passing test.
        reconcile_at(&server, &serving, t0, 0).await?;
        let srv = stored_serving(&server)?;
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Canarying);

        // Digest-mismatch report from a completed Job: Failed, ZERO router writes, replica count kept.
        let digest_mismatch_report = canary_report_json(&[
            ("result", "Fail".to_string()),
            ("reason", "DigestMismatch".to_string()),
            ("orderId", GOLD_ORDER.to_string()),
            ("digestsChecked", "5".to_string()),
            ("report", "prompt 6 of 12 mismatched".to_string()),
        ]);
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &digest_mismatch_report)?;
        server.clear_writes();
        reconcile_at(&server, &srv, t0, 120).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Failed);
        assert!(!b.in_router);
        assert_eq!(
            b.canary.as_ref().map(|c| c.result),
            Some(CanaryResult::Fail)
        );
        assert_eq!(b.canary.as_ref().map(|c| c.digests_checked), Some(5));
        assert_eq!(b.failure_reason.as_deref(), Some("CanaryFailed"));
        assert_eq!(
            condition(&srv, CONDITION_FAILED)?.status,
            ConditionStatus::True
        );
        assert_eq!(condition(&srv, CONDITION_FAILED)?.reason, "CanaryFailed");
        let (router_idx, _) = router_write_indexes(&server);
        assert!(
            router_idx.is_empty(),
            "a failing canary must never write the router ConfigMap"
        );
        let dep_name = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        assert_eq!(
            dep.spec.as_ref().and_then(|s| s.replicas),
            Some(1),
            "Failed backend keeps its Deployment up for inspection"
        );

        // Re-reconciling a steady Failed backend spawns no second canary Job.
        server.clear_writes();
        reconcile_at(&server, &srv, t0, 180).await?;
        let srv2 = stored_serving(&server)?;
        assert_eq!(backend_status(&srv2)?.state, BackendRolloutState::Failed);
        let jobs_after: usize = server
            .writes()
            .iter()
            .filter(|w| w.method == "POST" && w.path.contains("/jobs"))
            .count();
        assert_eq!(
            jobs_after, 0,
            "steady Failed must not re-create the canary Job"
        );

        // Parking preserves the sticky Fail verdict.
        let mut parked_srv = srv2.clone();
        parked_srv.spec.phase = ServingPhase::Parked;
        server.seed(&fweservings_col(), &parked_srv)?;
        reconcile_at(&server, &parked_srv, t0, 240).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&srv)?.canary.as_ref().map(|c| c.result),
            Some(CanaryResult::Fail)
        );

        // Re-canarying: Loading keeps the sticky Fail; entering Canarying clears it to None.
        let mut recanary_srv = srv.clone();
        recanary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &recanary_srv)?;
        reconcile_at(&server, &recanary_srv, t0, 300).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Loading);
        assert_eq!(
            backend_status(&srv)?.canary.as_ref().map(|c| c.result),
            Some(CanaryResult::Fail),
            "sticky Fail survives Loading"
        );
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 360).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Canarying);
        assert!(
            b.canary.is_none(),
            "entering Canarying must clear the sticky Fail to not-run"
        );
        Ok(())
    }

    async fn bring_to_canarying(
        server: &MockApiserver,
        t0: jiff::Timestamp,
        model: &FweModel,
    ) -> Result<FweServing, Box<dyn std::error::Error>> {
        let serving = sample_serving(ServingPhase::Parked, true, 24, Some(sample_clients()));
        seed_common(server, &serving, model);
        reconcile_at(server, &serving, t0, 0).await?;
        let srv = stored_serving(server)?;
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(server, &canary_srv, t0, 0).await?;
        mark_deployment_ready(server)?;
        let srv = stored_serving(server)?;
        reconcile_at(server, &srv, t0, 60).await?;
        stored_serving(server)
    }

    fn assert_order_mismatch_failure(
        srv: &FweServing,
        observed: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let b = backend_status(srv)?;
        assert_eq!(b.state, BackendRolloutState::Failed);
        assert!(!b.in_router);
        assert_eq!(b.failure_reason, Some("OrderMismatch".to_string()));
        let canary = b.canary.as_ref().ok_or("canary status missing")?;
        assert_eq!(canary.result, CanaryResult::Fail);
        assert_eq!(canary.order_id.as_deref(), Some(observed));
        assert_eq!(
            canary.digests_checked, 0,
            "order mismatch must never run a digest comparison"
        );
        assert_eq!(
            condition(srv, CONDITION_FAILED)?.status,
            ConditionStatus::True
        );
        assert_eq!(condition(srv, CONDITION_FAILED)?.reason, "OrderMismatch");
        Ok(())
    }

    #[tokio::test]
    async fn order_id_mismatches_fail_fast_without_digest_comparison_or_router_writes()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;

        // 1. Gold ConfigMap `order_id` differs from `canary.orderId`.
        let server = MockApiserver::new();
        let serving = sample_serving(ServingPhase::Parked, true, 24, Some(sample_clients()));
        let model = sample_model(Vec::new());
        seed_common(&server, &serving, &model);
        server.seed(&cms_col(), &sample_gold_cm("other-order@v9", MODEL_SHA))?;
        let mut canary_srv = serving.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        let srv = stored_serving(&server)?;
        assert_order_mismatch_failure(&srv, "other-order@v9")?;
        let (router_idx, _) = router_write_indexes(&server);
        assert!(
            router_idx.is_empty(),
            "order mismatch must never write the router ConfigMap"
        );
        assert!(
            server
                .get_stored::<k8s_openapi::api::batch::v1::Job>(&jobs_col(), &canary_job_name())
                .is_none(),
            "order-mismatched backends must not run a canary Job"
        );

        // 2. `golds.json` `order_id` differs from the top-level key and `canary.orderId`.
        let server = MockApiserver::new();
        seed_common(&server, &serving, &model);
        let mut gold = sample_gold_cm(GOLD_ORDER, MODEL_SHA);
        let golds_json = format!(
            r#"{{"order_id":"wrong-order@v1","model_sha256":"{MODEL_SHA}","prompts":["p1"]}}"#
        );
        gold.data
            .as_mut()
            .ok_or("gold data")?
            .insert("golds.json".to_string(), golds_json);
        server.seed(&cms_col(), &gold)?;
        let mut canary_srv = serving.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        let srv = stored_serving(&server)?;
        assert_order_mismatch_failure(&srv, "wrong-order@v1")?;

        // 3. `FweNode.status.device.orderId` differs from `canary.orderId`.
        let server = MockApiserver::new();
        seed_common(&server, &serving, &model);
        let mut fwe_node =
            fwe_operator_api::FweNode::new("node-a", fwe_operator_api::FweNodeSpec::default());
        fwe_node.status = Some(fwe_operator_api::FweNodeStatus {
            device: Some(fwe_operator_api::NodeDeviceInfo {
                pci_id: None,
                name: None,
                order_id: Some("gpu-order@v3".to_string()),
            }),
            ..fwe_operator_api::FweNodeStatus::default()
        });
        server.seed("/apis/fwe.xerootg.github.io/v1alpha1/fwenodes", &fwe_node)?;
        let mut canary_srv = serving.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        let srv = stored_serving(&server)?;
        assert_order_mismatch_failure(&srv, "gpu-order@v3")?;

        // 4. `FweModel.status.goldOrderIds` excludes `canary.orderId`.
        let server = MockApiserver::new();
        let excluding_model = sample_model(vec!["ieee-lane32@v1".to_string()]);
        seed_common(&server, &serving, &excluding_model);
        let mut canary_srv = serving.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        let srv = stored_serving(&server)?;
        assert_order_mismatch_failure(&srv, "ieee-lane32@v1")?;

        // 5. Runtime `/props` OrderMismatch report from the canary Job.
        let server = MockApiserver::new();
        let model = sample_model(Vec::new());
        let srv = bring_to_canarying(&server, t0, &model).await?;
        let runtime_mismatch = canary_report_json(&[
            ("result", "Fail".to_string()),
            ("reason", "OrderMismatch".to_string()),
            ("orderId", "drifted-order@v2".to_string()),
            ("expectedOrderId", GOLD_ORDER.to_string()),
            ("digestsChecked", "9".to_string()),
        ]);
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &runtime_mismatch)?;
        server.clear_writes();
        reconcile_at(&server, &srv, t0, 120).await?;
        let srv = stored_serving(&server)?;
        assert_order_mismatch_failure(&srv, "drifted-order@v2")?;
        let (router_idx, _) = router_write_indexes(&server);
        assert!(router_idx.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn soak_health_and_auto_promote_gates_are_enforced()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let model = sample_model(Vec::new());

        // autoPromote: false holds at Soaking past soakHours until spec.phase becomes Serving.
        let server = MockApiserver::new();
        let serving = sample_serving(ServingPhase::Parked, false, 2, Some(sample_clients()));
        seed_common(&server, &serving, &model);
        reconcile_at(&server, &serving, t0, 0).await?;
        let srv = stored_serving(&server)?;
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        reconcile_at(&server, &srv, t0, 120).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Soaking);
        reconcile_at(&server, &srv, t0, 60 * 60 * 3).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&srv)?.state,
            BackendRolloutState::Soaking,
            "autoPromote false must hold at Soaking even past soakHours"
        );
        let mut serving_phase_srv = srv.clone();
        serving_phase_srv.spec.phase = ServingPhase::Serving;
        server.seed(&fweservings_col(), &serving_phase_srv)?;
        reconcile_at(&server, &serving_phase_srv, t0, 60 * 60 * 3).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Serving);

        // A pod container restart during Soaking transitions Soaking to Failed and removes the backend.
        let server = MockApiserver::new();
        let serving = sample_serving(ServingPhase::Parked, true, 24, Some(sample_clients()));
        seed_common(&server, &serving, &model);
        reconcile_at(&server, &serving, t0, 0).await?;
        let srv = stored_serving(&server)?;
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        reconcile_at(&server, &srv, t0, 120).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Soaking);

        let base = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        let mut pod: k8s_openapi::api::core::v1::Pod = server
            .get_stored(&pods_col(), &format!("{base}-pod-a"))
            .ok_or("pod missing")?;
        if let Some(st) = pod.status.as_mut()
            && let Some(css) = st.container_statuses.as_mut()
        {
            css[0].restart_count = 2;
        }
        server.seed(&pods_col(), &pod)?;
        server.clear_writes();
        reconcile_at(&server, &srv, t0, 180).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Failed);
        assert!(!b.in_router);
        assert_eq!(b.failure_reason.as_deref(), Some("SoakFailed"));
        let (router_idx, _) = router_write_indexes(&server);
        assert!(
            !router_idx.is_empty(),
            "soak failure must remove the backend from the router ConfigMap"
        );
        let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router cm")?;
        let yaml = router_cm
            .data
            .as_ref()
            .and_then(|d| d.get("backends.yaml"))
            .ok_or("backends.yaml")?;
        assert!(
            !yaml.contains("backend-a"),
            "failed soak backend must leave the router: {yaml}"
        );

        // Router 5xx observations during Soaking also fail the soak.
        let server = MockApiserver::new();
        let serving = sample_serving(ServingPhase::Parked, true, 24, Some(sample_clients()));
        seed_common(&server, &serving, &model);
        reconcile_at(&server, &serving, t0, 0).await?;
        let srv = stored_serving(&server)?;
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        reconcile_at(&server, &srv, t0, 120).await?;
        let srv = stored_serving(&server)?;
        let cfg = ServingReconcileConfig {
            canary_image: None,
            canary_active_deadline_secs: super::DEFAULT_CANARY_ACTIVE_DEADLINE_SECS,
            observed_router_5xx: BTreeMap::from([(BACKEND_NAME.to_string(), 4_u64)]),
        };
        let client = server.client();
        let _ =
            reconcile_fweserving(&client, &srv, &cfg, t0 + SignedDuration::from_secs(180)).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Failed);
        assert_eq!(b.failure_reason.as_deref(), Some("SoakFailed"));
        assert!(
            b.canary
                .as_ref()
                .is_some_and(|c| c.report.as_deref().is_some_and(|r| r.contains("5xx")))
        );
        Ok(())
    }

    #[tokio::test]
    async fn manual_scale_zero_holds_during_unchanged_phase_and_phase_change_re_drives()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        let serving = sample_serving(ServingPhase::Parked, true, 0, Some(sample_clients()));
        let model = sample_model(Vec::new());
        seed_common(&server, &serving, &model);
        reconcile_at(&server, &serving, t0, 0).await?;
        let srv = stored_serving(&server)?;
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        reconcile_at(&server, &srv, t0, 120).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&srv)?.state,
            BackendRolloutState::Serving,
            "soakHours 0 with autoPromote promotes immediately"
        );

        let dep_name = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        // Operator scales the Deployment to zero during a maintenance window.
        let mut dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        if let Some(spec) = dep.spec.as_mut() {
            spec.replicas = Some(0);
        }
        dep.status = Some(DeploymentStatus::default());
        server.seed(&deployments_col(), &dep)?;

        server.clear_writes();
        reconcile_at(&server, &srv, t0, 180).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&srv)?.state,
            BackendRolloutState::Serving,
            "steady Serving holds across reconciles"
        );
        assert!(
            !backend_status(&srv)?.ready,
            "scaled-to-zero backend reports ready = false"
        );
        let scale_writes = server
            .writes()
            .iter()
            .filter(|w| w.path.contains("/deployments/") && !w.is_status)
            .count();
        assert!(
            scale_writes >= 1,
            "template drift must still be overwritten"
        );
        let dep_patch_count = server
            .writes()
            .iter()
            .filter(|w| w.method == "PATCH" && w.path.contains("/deployments/"))
            .count();
        assert_eq!(
            dep_patch_count, 1,
            "unchanged phase must only apply the template, never re-drive spec.replicas"
        );

        // Changing spec.phase re-drives the replicas.
        let mut phase_changed = srv.clone();
        phase_changed.spec.phase = ServingPhase::Serving;
        server.seed(&fweservings_col(), &phase_changed)?;
        server.clear_writes();
        reconcile_at(&server, &phase_changed, t0, 240).await?;
        let dep_patch_count = server
            .writes()
            .iter()
            .filter(|w| w.method == "PATCH" && w.path.contains("/deployments/"))
            .count();
        assert_eq!(
            dep_patch_count, 2,
            "a spec.phase transition must apply the template AND re-drive spec.replicas"
        );
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        assert_eq!(dep.spec.as_ref().and_then(|s| s.replicas), Some(1));
        Ok(())
    }

    #[tokio::test]
    async fn multi_backend_router_ordering_model_verify_gate_orphan_cleanup_and_breakglass_park()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();

        // 1. Awaiting FweModel verification holds Deployment at 0 replicas and names the target node.
        let mut unverified_model = sample_model(Vec::new());
        unverified_model.status = Some(FweModelStatus {
            nodes: vec![ModelNodeVerificationStatus {
                node: "node-a".to_string(),
                verified: false,
                ..ModelNodeVerificationStatus::default()
            }],
            ..FweModelStatus::default()
        });
        let serving = sample_serving(ServingPhase::Canary, true, 1, Some(sample_clients()));
        seed_common(&server, &serving, &unverified_model);
        let out_wait = reconcile_at(&server, &serving, t0, 0).await?;
        let dep_a = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        assert_eq!(out_wait.deployments_created, vec![dep_a.clone()]);
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Loading);
        assert_eq!(b.last_applied_phase, None);
        let ready_cond = condition(&srv, CONDITION_READY)?;
        assert_eq!(ready_cond.reason, "AwaitingModelVerification");
        assert!(
            ready_cond.message.contains("on node `node-a`"),
            "condition message must name node-a: {}",
            ready_cond.message
        );
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_a)
            .ok_or("deployment missing")?;
        assert_eq!(dep.spec.as_ref().and_then(|s| s.replicas), Some(0));

        // Once FweModel verifies on node-a, reconcile drives replicas 0 -> 1 and records last_applied_phase.
        let mut verified_model = sample_model(Vec::new());
        verified_model.spec.roots.push(ModelNodeRootSpec {
            node: "node-b".to_string(),
            host_path: "/var/lib/fwe/models/q4".to_string(),
            store_host_path: None,
            snapshot_host_path: None,
        });
        if let Some(st) = verified_model.status.as_mut() {
            st.nodes.push(ModelNodeVerificationStatus {
                node: "node-b".to_string(),
                verified: true,
                ..ModelNodeVerificationStatus::default()
            });
        }
        server.seed(&fwemodels_col(), &verified_model)?;
        // Seed an owned stale `<base>-remote` ConfigMap for backend-a (which has `remote_tier: None`)
        // and confirm reconcile removes the exact `<base>-remote` ConfigMap name.
        let stale_remote_name = serving_remote_config_map_name(SERVING_NAME, BACKEND_NAME);
        let stale_base = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        server.seed(
            &cms_col(),
            &k8s_openapi::api::core::v1::ConfigMap {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some(stale_remote_name.clone()),
                    namespace: Some(SERVING_NS.to_string()),
                    labels: Some(super::build_backend_labels(
                        SERVING_NAME,
                        BACKEND_NAME,
                        &stale_base,
                        super::COMPONENT_SERVING_REMOTE_CONFIG,
                    )),
                    annotations: Some(super::build_backend_annotations(SERVING_NAME, BACKEND_NAME)),
                    owner_references: super::build_owner_references(&srv),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let out_scale = reconcile_at(&server, &srv, t0, 30).await?;
        assert!(
            server
                .get_stored::<k8s_openapi::api::core::v1::ConfigMap>(&cms_col(), &stale_remote_name)
                .is_none(),
            "stale `{stale_remote_name}` ConfigMap must be deleted when remote_tier is None"
        );
        assert_eq!(out_scale.deployments_replica_patched, vec![dep_a.clone()]);
        let srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&srv)?.last_applied_phase,
            Some(ServingPhase::Canary)
        );
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_a)
            .ok_or("deployment missing")?;
        assert_eq!(dep.spec.as_ref().and_then(|s| s.replicas), Some(1));

        // 2. Two-backend + external router ordering:
        //    backendOrder = [backend-a, backend-b]; backend-b is already Serving and router-cm holds
        //    an external `external-fork` entry. When backend-a enters Soaking, order is
        //    [backend-b, external-fork, backend-a] (Soaking appended last); after soakHours elapse,
        //    order becomes [backend-a, backend-b, external-fork].
        let mut backend_b = sample_backend(0);
        backend_b.name = "backend-b".to_string();
        backend_b.node = "node-b".to_string();
        let mut two_srv = srv.clone();
        two_srv.spec.router = Some(ServingRouterSpec {
            config_map: "router-cm".to_string(),
            deployment: None,
            backend_order: vec!["backend-a".to_string(), "backend-b".to_string()],
        });
        two_srv.spec.backends.push(backend_b);
        server.seed(&fweservings_col(), &two_srv)?;
        server.seed(
            &cms_col(),
            &k8s_openapi::api::core::v1::ConfigMap {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("router-cm".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    ..Default::default()
                },
                data: Some(BTreeMap::from([(
                    "backends.yaml".to_string(),
                    "backends:\n- name: external-fork\n  url: http://external-fork.inference.svc:8080\n  reserve_slots: 1\n  signals: \"\"\n  capacity:\n    fallback_slots: 4\n    fallback_slot_ctx: 32768\n"
                        .to_string(),
                )])),
                ..Default::default()
            },
        )?;

        reconcile_at(&server, &two_srv, t0, 60).await?;
        mark_deployment_ready(&server)?;
        let dep_b = serving_backend_resource_name(SERVING_NAME, "backend-b");
        let mut dep_b_obj: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_b)
            .ok_or("dep_b missing")?;
        dep_b_obj.status = Some(DeploymentStatus {
            observed_generation: dep_b_obj.metadata.generation,
            ready_replicas: Some(1),
            updated_replicas: Some(1),
            replicas: Some(1),
            ..Default::default()
        });
        server.seed(&deployments_col(), &dep_b_obj)?;

        let two_srv = stored_serving(&server)?;
        let out_sched = reconcile_at(&server, &two_srv, t0, 90).await?;
        assert_eq!(out_sched.canary_jobs_scheduled.len(), 2);

        let job_a = serving_canary_job_name(SERVING_NAME, "backend-a");
        let job_b = serving_canary_job_name(SERVING_NAME, "backend-b");
        server.complete_job_with_log(SERVING_NS, &job_a, &pass_report())?;
        server.complete_job_with_log(SERVING_NS, &job_b, &pass_report())?;
        let two_srv = stored_serving(&server)?;
        let out_ingest = reconcile_at(&server, &two_srv, t0, 120).await?;
        assert_eq!(
            out_ingest.canary_verdicts_ingested,
            vec!["backend-a".to_string(), "backend-b".to_string()]
        );
        assert!(out_ingest.router_updated);

        let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router-cm missing")?;
        let yaml_soak = router_cm
            .data
            .as_ref()
            .and_then(|d| d.get("backends.yaml"))
            .ok_or("backends.yaml")?;
        assert!(
            yaml_soak.starts_with("backends:\n"),
            "backends.yaml must carry top-level `backends:` key: {yaml_soak}"
        );
        let parsed_soak = super::parse_router_backends_yaml(yaml_soak)?;
        let names_soak: Vec<&str> = parsed_soak
            .iter()
            .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str))
            .collect();
        assert_eq!(names_soak, vec!["backend-b", "external-fork", "backend-a"]);

        // Advance past backend-a's 1h soak -> promoted to Serving and moved to front of backendOrder.
        let two_srv = stored_serving(&server)?;
        reconcile_at(&server, &two_srv, t0, 3_720).await?;
        let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router-cm missing")?;
        let yaml_serving = router_cm
            .data
            .as_ref()
            .and_then(|d| d.get("backends.yaml"))
            .ok_or("backends.yaml")?;
        let parsed_serving = super::parse_router_backends_yaml(yaml_serving)?;
        let names_serving: Vec<&str> = parsed_serving
            .iter()
            .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str))
            .collect();
        assert_eq!(
            names_serving,
            vec!["backend-a", "backend-b", "external-fork"]
        );

        // 3. Removing backend-b from spec drains it from router-cm BEFORE deleting its owned
        //    Deployment, Service, and Job, and break-glass Parking scales backend-a's existing
        //    Deployment to 0 even when FweModel is missing.
        let mut single_srv = stored_serving(&server)?;
        single_srv.spec.backends.retain(|b| b.name == "backend-a");
        if let Some(r) = single_srv.spec.router.as_mut() {
            r.backend_order = vec!["backend-a".to_string()];
        }
        server.seed(&fweservings_col(), &single_srv)?;
        server.clear_writes();
        reconcile_at(&server, &single_srv, t0, 3_780).await?;
        assert!(
            server
                .get_stored::<k8s_openapi::api::apps::v1::Deployment>(&deployments_col(), &dep_b)
                .is_none(),
            "orphaned backend-b Deployment must be deleted"
        );
        let writes = server.writes();
        let router_rm_idx = writes
            .iter()
            .position(|w| w.path.contains("/configmaps/router-cm"))
            .ok_or("router-cm update missing on backend removal")?;
        let dep_b_del_idx = writes
            .iter()
            .position(|w| {
                w.method == "DELETE" && w.path.ends_with(&format!("/deployments/{dep_b}"))
            })
            .ok_or("dep_b DELETE missing")?;
        assert!(
            router_rm_idx < dep_b_del_idx,
            "router-cm must drop removed backend-b before its Deployment is deleted ({router_rm_idx} vs {dep_b_del_idx})"
        );
        let router_cm_after_rm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router-cm missing")?;
        let yaml_after_rm = router_cm_after_rm
            .data
            .as_ref()
            .and_then(|d| d.get("backends.yaml"))
            .ok_or("backends.yaml")?;
        let parsed_after_rm = super::parse_router_backends_yaml(yaml_after_rm)?;
        let names_after_rm: Vec<&str> = parsed_after_rm
            .iter()
            .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str))
            .collect();
        assert_eq!(names_after_rm, vec!["backend-a", "external-fork"]);

        let models_api: kube::Api<FweModel> = kube::Api::namespaced(server.client(), SERVING_NS);
        models_api
            .delete(MODEL_NAME, &kube::api::DeleteParams::default())
            .await?;
        let mut breakglass_park = stored_serving(&server)?;
        breakglass_park.spec.phase = ServingPhase::Parked;
        server.seed(&fweservings_col(), &breakglass_park)?;
        let out_park = reconcile_at(&server, &breakglass_park, t0, 3_840).await?;
        assert_eq!(out_park.deployments_replica_patched, vec![dep_a.clone()]);
        assert_eq!(out_park.canary_jobs_deleted, vec![job_a]);
        let dep_after: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_a)
            .ok_or("dep_a missing")?;
        assert_eq!(
            dep_after.spec.as_ref().and_then(|s| s.replicas),
            Some(0),
            "break-glass Parked must scale existing Deployment to 0 even when FweModel was deleted"
        );
        Ok(())
    }

    fn services_col() -> String {
        format!("/api/v1/namespaces/{SERVING_NS}/services")
    }

    #[tokio::test]
    async fn canary_job_shell_script_executes_merged_stderr_stdout_harness_logs()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::PermissionsExt as _;
        use std::process::Command;

        let dir = tempfile::tempdir()?;
        let mock_harness = dir.path().join("canary-fwe.sh");
        let out_dir = dir.path().join("canary-out");
        // Emulate real `canary-fwe.sh` + `gate.py`: prints diagnostics, `gate.py`'s compact
        // JSON verdict line, and trailing `CANARY-DONE` summary to stdout (which the Job
        // redirects `>&2`, and kubelet merges with container stdout in `pods/log`), while
        // writing pretty JSON to `${OUT_DIR}/result.json`.
        fs::write(
            &mock_harness,
            r#"#!/bin/sh
set -eu
out=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--out" ]; then
    out="$2"
    shift 2
  else
    shift
  fi
done
mkdir -p "$out"
printf '%s\n' "canary-fwe.sh: health ready"
if [ "${MOCK_EMIT_GATE_STDOUT:-1}" = "1" ]; then
  printf '%s\n' "$MOCK_REPORT_JSON"
fi
printf '%s\n' "$MOCK_REPORT_JSON" > "$out/result.json"
printf '%s\n' "lowest MemAvailable 128000000 kB; CANARY-DONE"
exit "${MOCK_EXIT:-0}"
"#,
        )?;
        let mut perms = fs::metadata(&mock_harness)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&mock_harness, perms)?;

        let serving = sample_serving(ServingPhase::Canary, true, 24, None);
        let backend = &serving.spec.backends[0];
        let job =
            build_serving_canary_job(&serving, backend, None, Some(1_800), "0123456789abcdef")?;
        let raw_script = job
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|ps| ps.containers.first())
            .and_then(|c| c.command.as_ref())
            .and_then(|cmd| cmd.get(2))
            .ok_or("canary Job command missing")?;
        let local_script = raw_script
            .replace(
                "/usr/local/bin/canary-fwe.sh",
                &mock_harness.to_string_lossy(),
            )
            .replace("/tmp/canary-out", &out_dir.to_string_lossy());
        let merged_cmd = format!("({local_script}) 2>&1");

        // 1. Passing run: merged pod log holds BOTH `gate.py`'s bare JSON line and the
        //    operator's sentinel-prefixed verdict line; parser + reconcile ingest as Soaking.
        if out_dir.exists() {
            fs::remove_dir_all(&out_dir)?;
        }
        let pass_json = canary_report_json(&[
            ("result", "Pass".to_string()),
            ("reason", "AllDigestsMatched".to_string()),
            ("orderId", GOLD_ORDER.to_string()),
            ("expectedOrderId", GOLD_ORDER.to_string()),
            ("digestsChecked", "12".to_string()),
            ("report", "12/12 prompt digests matched".to_string()),
        ]);
        let pass_out = Command::new("/bin/sh")
            .arg("-c")
            .arg(&merged_cmd)
            .env("MOCK_REPORT_JSON", &pass_json)
            .env("MOCK_EXIT", "0")
            .output()?;
        assert!(pass_out.status.success());
        let merged_pass_log = String::from_utf8(pass_out.stdout)?;
        assert_eq!(
            merged_pass_log
                .lines()
                .filter(|l| l.trim_start().starts_with('{'))
                .count(),
            1,
            "merged log must contain gate.py's bare JSON line alongside the sentinel line: {merged_pass_log}"
        );
        assert!(merged_pass_log.contains(super::CANARY_VERDICT_PREFIX));
        let parsed_pass = parse_canary_job_report_from_logs(&merged_pass_log)?;
        assert!(matches!(
            evaluate_canary_job_report(&parsed_pass, backend),
            CanaryEvaluation::Pass {
                digests_checked: 12,
                ..
            }
        ));

        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        let model = sample_model(Vec::new());
        seed_common(&server, &serving, &model);
        reconcile_at(&server, &serving, t0, 0).await?;
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 30).await?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &merged_pass_log)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Soaking);

        // 2. Runtime `/props` OrderMismatch (exit 2, two JSON lines in merged log): classified
        //    as OrderMismatch (`digestsChecked == 0`), never `CanaryFailed`.
        fs::remove_dir_all(&out_dir)?;
        let mismatch_json = canary_report_json(&[
            ("result", "Fail".to_string()),
            ("reason", "OrderMismatch".to_string()),
            ("orderId", "hip-wmma-other@deadbeef".to_string()),
            ("expectedOrderId", GOLD_ORDER.to_string()),
            ("digestsChecked", "0".to_string()),
            ("report", "runtime /props order_id mismatch".to_string()),
        ]);
        let mm_out = Command::new("/bin/sh")
            .arg("-c")
            .arg(&merged_cmd)
            .env("MOCK_REPORT_JSON", &mismatch_json)
            .env("MOCK_EXIT", "2")
            .output()?;
        assert_eq!(mm_out.status.code(), Some(2));
        let merged_mm_log = String::from_utf8(mm_out.stdout)?;
        let server_mm = MockApiserver::new();
        seed_common(&server_mm, &serving, &model);
        reconcile_at(&server_mm, &serving, t0, 0).await?;
        mark_deployment_ready(&server_mm)?;
        let srv_mm = stored_serving(&server_mm)?;
        reconcile_at(&server_mm, &srv_mm, t0, 30).await?;
        server_mm.fail_job(
            SERVING_NS,
            &canary_job_name(),
            "BackoffLimitExceeded",
            Some(&merged_mm_log),
        )?;
        let srv_mm = stored_serving(&server_mm)?;
        reconcile_at(&server_mm, &srv_mm, t0, 60).await?;
        let srv_mm = stored_serving(&server_mm)?;
        let b_mm = backend_status(&srv_mm)?;
        assert_eq!(b_mm.state, BackendRolloutState::Failed);
        assert_eq!(b_mm.failure_reason.as_deref(), Some("OrderMismatch"));
        assert_eq!(b_mm.canary.as_ref().map(|c| c.digests_checked), Some(0));
        assert_eq!(
            condition(&srv_mm, CONDITION_FAILED)?.reason,
            "OrderMismatch"
        );

        // 3. Early failure (`HealthTimeout`, no `result.txt` bare JSON line, exit 1) parses cleanly,
        //    and duplicate sentinel verdict lines are rejected.
        fs::remove_dir_all(&out_dir)?;
        let timeout_json = canary_report_json(&[
            ("result", "Fail".to_string()),
            ("reason", "HealthTimeout".to_string()),
            ("expectedOrderId", GOLD_ORDER.to_string()),
        ]);
        let to_out = Command::new("/bin/sh")
            .arg("-c")
            .arg(&merged_cmd)
            .env("MOCK_REPORT_JSON", &timeout_json)
            .env("MOCK_EMIT_GATE_STDOUT", "0")
            .env("MOCK_EXIT", "1")
            .output()?;
        assert_eq!(to_out.status.code(), Some(1));
        let merged_to_log = String::from_utf8(to_out.stdout)?;
        let parsed_to = parse_canary_job_report_from_logs(&merged_to_log)?;
        assert!(matches!(
            evaluate_canary_job_report(&parsed_to, backend),
            CanaryEvaluation::Fail {
                order_mismatch: false,
                ..
            }
        ));
        let dup_sentinel = format!(
            "{}{}\n{}{}\n",
            super::CANARY_VERDICT_PREFIX,
            pass_json,
            super::CANARY_VERDICT_PREFIX,
            pass_json
        );
        assert!(matches!(
            parse_canary_job_report_from_logs(&dup_sentinel),
            Err(ServingRenderError::InvalidCanaryReport(_))
        ));
        Ok(())
    }

    #[tokio::test]
    async fn router_preserve_external_fields_zero_write_invariants_and_corrupt_park_fallback()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        let model = sample_model(Vec::new());
        let serving = sample_serving(ServingPhase::Canary, true, 0, None);
        seed_common(&server, &serving, &model);

        // 1. Zero-write invariant when router-cm exists WITHOUT a `backends.yaml` key while
        //    the serving is inactive (`Loading` and `Parked`).
        server.seed(
            &cms_col(),
            &k8s_openapi::api::core::v1::ConfigMap {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("router-cm".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    ..Default::default()
                },
                data: Some(BTreeMap::from([(
                    "router.yaml".to_string(),
                    "listen: :8080\n".to_string(),
                )])),
                ..Default::default()
            },
        )?;
        server.clear_writes();
        reconcile_at(&server, &serving, t0, 0).await?;
        let (router_idx, _) = router_write_indexes(&server);
        assert!(
            router_idx.is_empty(),
            "inactive Loading reconcile must not touch key-less router-cm: {router_idx:?}"
        );

        // 2. Zero-write invariant when router-cm holds flow-style YAML external entries and
        //    a backend fails preflight (`OrderMismatch`).
        let flow_yaml = "backends: [{name: min-ext, url: 'http://min-ext.inference.svc:8080'}]\n";
        server.seed(
            &cms_col(),
            &k8s_openapi::api::core::v1::ConfigMap {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("router-cm".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    ..Default::default()
                },
                data: Some(BTreeMap::from([(
                    "backends.yaml".to_string(),
                    flow_yaml.to_string(),
                )])),
                ..Default::default()
            },
        )?;
        let mut wrong_order_srv = stored_serving(&server)?;
        wrong_order_srv.spec.backends[0].canary.order_id = "other-order@v1".to_string();
        server.seed(&fweservings_col(), &wrong_order_srv)?;
        server.clear_writes();
        reconcile_at(&server, &wrong_order_srv, t0, 30).await?;
        let (router_idx_fail, _) = router_write_indexes(&server);
        assert!(
            router_idx_fail.is_empty(),
            "failed preflight reconcile must not reformat external router-cm: {router_idx_fail:?}"
        );

        // 3. External entries with minimal fields (only `name` + `url`, no `signals` or
        //    `reserve_slots`) and rich llm-router fields (`api_key_env`, `fast_prefill`,
        //    `max_busy_slots`, seed rates, `health`, `capacity.max_inflight`) round-trip intact.
        let external_yaml = concat!(
            "backends:\n",
            "- name: min-ext\n",
            "  url: http://min-ext.inference.svc:8080\n",
            "- name: rich-ext\n",
            "  url: http://rich-ext.inference.svc:8080\n",
            "  api_key_env: ROUTER_UPSTREAM_KEY\n",
            "  fast_prefill: true\n",
            "  max_busy_slots: 2\n",
            "  seed_prefill_tok_per_s: 950.5\n",
            "  seed_decode_tok_per_s: 42.25\n",
            "  health:\n",
            "    path: /health\n",
            "    rise: 3\n",
            "  capacity:\n",
            "    fallback_slots: 4\n",
            "    fallback_slot_ctx: 65536\n",
            "    max_inflight: 8\n",
        );
        server.seed(
            &cms_col(),
            &k8s_openapi::api::core::v1::ConfigMap {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("router-cm".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    ..Default::default()
                },
                data: Some(BTreeMap::from([(
                    "backends.yaml".to_string(),
                    external_yaml.to_string(),
                )])),
                ..Default::default()
            },
        )?;
        let mut active_srv = stored_serving(&server)?;
        active_srv.spec.backends[0].canary.order_id = GOLD_ORDER.to_string();
        server.seed(&fweservings_col(), &active_srv)?;
        mark_deployment_ready(&server)?;
        reconcile_at(&server, &active_srv, t0, 60).await?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        let active_srv = stored_serving(&server)?;
        reconcile_at(&server, &active_srv, t0, 90).await?;

        let cm_serving: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router-cm missing")?;
        let entries = super::parse_router_backends_yaml(
            cm_serving
                .data
                .as_ref()
                .and_then(|d| d.get("backends.yaml"))
                .ok_or("backends.yaml missing")?,
        )?;
        let names: Vec<&str> = entries
            .iter()
            .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str))
            .collect();
        assert_eq!(names, vec!["backend-a", "min-ext", "rich-ext"]);
        let min_entry = entries
            .iter()
            .find(|e| e.get("name").and_then(serde_json::Value::as_str) == Some("min-ext"))
            .ok_or("min-ext missing")?;
        assert!(min_entry.get("signals").is_none());
        assert!(min_entry.get("reserve_slots").is_none());
        let rich_entry = entries
            .iter()
            .find(|e| e.get("name").and_then(serde_json::Value::as_str) == Some("rich-ext"))
            .ok_or("rich-ext missing")?;
        assert_eq!(
            rich_entry
                .get("api_key_env")
                .and_then(serde_json::Value::as_str),
            Some("ROUTER_UPSTREAM_KEY")
        );
        assert_eq!(
            rich_entry
                .get("fast_prefill")
                .and_then(serde_json::Value::as_bool),
            Some(true)
        );
        assert_eq!(
            rich_entry
                .get("max_busy_slots")
                .and_then(serde_json::Value::as_u64),
            Some(2)
        );
        assert_eq!(
            rich_entry
                .get("health")
                .and_then(|h| h.get("path"))
                .and_then(serde_json::Value::as_str),
            Some("/health")
        );
        assert_eq!(
            rich_entry
                .get("capacity")
                .and_then(|c| c.get("max_inflight"))
                .and_then(serde_json::Value::as_u64),
            Some(8)
        );

        // 4. Malformed `backends.yaml` in `router-cm` during `phase: Parked` still scales the
        //    owned Deployment to 0 and records `Parked` status before surfacing the router error.
        server.seed(
            &cms_col(),
            &k8s_openapi::api::core::v1::ConfigMap {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("router-cm".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    ..Default::default()
                },
                data: Some(BTreeMap::from([(
                    "backends.yaml".to_string(),
                    "backends: \"not-a-sequence\"\n".to_string(),
                )])),
                ..Default::default()
            },
        )?;
        let mut park_srv = stored_serving(&server)?;
        park_srv.spec.phase = ServingPhase::Parked;
        server.seed(&fweservings_col(), &park_srv)?;
        let client = server.client();
        let park_res = reconcile_fweserving(
            &client,
            &park_srv,
            &ServingReconcileConfig::default(),
            t0 + SignedDuration::from_secs(120),
        )
        .await;
        assert!(
            park_res.is_err(),
            "corrupt backends.yaml must surface an error"
        );
        let dep_name = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        assert_eq!(
            dep.spec.as_ref().and_then(|s| s.replicas),
            Some(0),
            "Parked rollback must scale Deployment to 0 even when router-cm YAML is corrupt"
        );
        assert_eq!(
            backend_status(&stored_serving(&server)?)?.state,
            BackendRolloutState::Parked
        );
        Ok(())
    }

    #[tokio::test]
    async fn serving_survives_pending_model_reverify_and_drains_router_before_digest_resync()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        let model = sample_model(Vec::new());
        let serving = sample_serving(ServingPhase::Serving, true, 0, None);
        seed_common(&server, &serving, &model);

        reconcile_at(&server, &serving, t0, 0).await?;
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 30).await?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Serving);
        assert!(backend_status(&srv)?.in_router);

        // 1. Model verification goes pending (`verified: false`, shard sha256 unchanged):
        //    the live Serving backend stays Serving (`replicas == 1`, `in_router == true`).
        let mut pending_model = sample_model(Vec::new());
        if let Some(st) = pending_model.status.as_mut() {
            st.nodes[0].verified = false;
        }
        server.seed(&fwemodels_col(), &pending_model)?;
        server.clear_writes();
        reconcile_at(&server, &srv, t0, 90).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Serving);
        assert!(b.in_router);
        let dep_name = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        let dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        assert_eq!(dep.spec.as_ref().and_then(|s| s.replicas), Some(1));

        // 2. When the model shard digest itself changes to a new unverified sha256, the backend
        //    must re-canary: router-cm drops `backend-a` BEFORE the Deployment scales to 0.
        let new_sha = "2222222222222222222222222222222222222222222222222222222222222222";
        pending_model.spec.files[0].sha256 = new_sha.to_string();
        server.seed(&fwemodels_col(), &pending_model)?;
        server.seed(&cms_col(), &sample_gold_cm(GOLD_ORDER, new_sha))?;
        server.clear_writes();
        reconcile_at(&server, &srv, t0, 120).await?;
        let srv = stored_serving(&server)?;
        let b = backend_status(&srv)?;
        assert_eq!(b.state, BackendRolloutState::Loading);
        assert!(!b.in_router);
        let (router_idx, dep_idx) = router_write_indexes(&server);
        assert!(!router_idx.is_empty());
        assert!(
            router_idx.iter().all(|r| dep_idx.iter().any(|d| d > r)),
            "router drain must precede Deployment scale-down on digest change (router={router_idx:?}, dep={dep_idx:?})"
        );
        let dep_after: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        assert_eq!(dep_after.spec.as_ref().and_then(|s| s.replicas), Some(0));
        Ok(())
    }

    #[tokio::test]
    async fn foreign_resource_ownership_guards_prevent_cross_serving_clobber_and_hijack()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        let mut model = sample_model(Vec::new());
        model.spec.store = Some(fwe_operator_api::ModelStoreSpec {
            path: "model.k3xs".to_string(),
            format: fwe_operator_api::StoreFormat::K3xsV1,
            sha256: MODEL_SHA.to_string(),
        });
        model.spec.roots[0].store_host_path = Some("/var/lib/fwe/store".to_string());
        server.seed(&fwemodels_col(), &model)?;
        server.seed(&cms_col(), &sample_gold_cm(GOLD_ORDER, MODEL_SHA))?;

        // 1. Cross-serving `fwe-{serving}-{backend}` name collision:
        //    Serving `x` / backend `y-z` (with remoteTier) owns `fwe-x-y-z` + `fwe-x-y-z-remote`.
        //    Serving `x-y` / backend `z` (without remoteTier) maps to the same resource names and
        //    must NOT delete `fwe-x-y-z-remote` or overwrite `x`'s Service / Deployment.
        let mut backend_yz = sample_backend(0);
        backend_yz.name = "y-z".to_string();
        backend_yz.remote_tier = Some(fwe_operator_api::ServingRemoteTierSpec {
            deadline_us: 1_500,
            rows: None,
            set_host_path: Some("/var/lib/fwe/sets".to_string()),
            boxes: vec![fwe_operator_api::ServingRemoteBoxEndpointSpec {
                name: "tier-a".to_string(),
                addr: "expert-tier-a.inference.svc:9100".to_string(),
                deadline_us: None,
                rows: None,
                weight: None,
            }],
        });
        let mut serving_x = FweServing::new(
            "x",
            fwe_operator_api::FweServingSpec {
                phase: ServingPhase::Canary,
                auto_promote: true,
                router: None,
                clients: None,
                backends: vec![backend_yz],
            },
        );
        serving_x.metadata.namespace = Some(SERVING_NS.to_string());
        serving_x.metadata.uid = Some("00000000-0000-0000-0000-00000000aaaa".to_string());
        server.seed(&fweservings_col(), &serving_x)?;
        reconcile_at(&server, &serving_x, t0, 0).await?;
        assert!(
            server
                .get_stored::<k8s_openapi::api::core::v1::ConfigMap>(&cms_col(), "fwe-x-y-z-remote")
                .is_some(),
            "serving `x` must create `fwe-x-y-z-remote`"
        );

        let mut backend_z = sample_backend(0);
        backend_z.name = "z".to_string();
        let mut serving_xy = FweServing::new(
            "x-y",
            fwe_operator_api::FweServingSpec {
                phase: ServingPhase::Canary,
                auto_promote: true,
                router: None,
                clients: None,
                backends: vec![backend_z],
            },
        );
        serving_xy.metadata.namespace = Some(SERVING_NS.to_string());
        serving_xy.metadata.uid = Some("00000000-0000-0000-0000-00000000bbbb".to_string());
        server.seed(&fweservings_col(), &serving_xy)?;
        let client = server.client();
        let collide_err = reconcile_fweserving(
            &client,
            &serving_xy,
            &ServingReconcileConfig::default(),
            t0 + SignedDuration::from_secs(10),
        )
        .await;
        assert!(
            collide_err.is_err(),
            "colliding FweServing `x-y` must refuse to hijack `x`'s `fwe-x-y-z` resources"
        );
        assert!(
            server
                .get_stored::<k8s_openapi::api::core::v1::ConfigMap>(&cms_col(), "fwe-x-y-z-remote")
                .is_some(),
            "`x-y` reconcile must never delete `x`'s `fwe-x-y-z-remote` ConfigMap"
        );

        // 2. Foreign objects carrying matching `serving` labels (but no `FweServing` ownership)
        //    are left untouched by orphan cleanup, and an unowned canary Job at the expected
        //    Job name is rejected without deletion or ingestion.
        let main_srv = sample_serving(ServingPhase::Canary, true, 24, None);
        server.seed(&fweservings_col(), &main_srv)?;
        let foreign_labels = BTreeMap::from([
            (super::label_serving_key(), SERVING_NAME.to_string()),
            (super::label_backend_key(), "foreign-orphan".to_string()),
            (
                "app.kubernetes.io/component".to_string(),
                super::COMPONENT_SERVING_BACKEND.to_string(),
            ),
        ]);
        server.seed(
            &deployments_col(),
            &k8s_openapi::api::apps::v1::Deployment {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("foreign-dep".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    labels: Some(foreign_labels.clone()),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        server.seed(
            &services_col(),
            &k8s_openapi::api::core::v1::Service {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("foreign-svc".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    labels: Some(foreign_labels),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        server.seed(
            &cms_col(),
            &k8s_openapi::api::core::v1::ConfigMap {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("foreign-remote".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    labels: Some(BTreeMap::from([
                        (super::label_serving_key(), SERVING_NAME.to_string()),
                        (super::label_backend_key(), "foreign-orphan".to_string()),
                        (
                            "app.kubernetes.io/component".to_string(),
                            super::COMPONENT_SERVING_REMOTE_CONFIG.to_string(),
                        ),
                    ])),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        server.seed(
            &jobs_col(),
            &k8s_openapi::api::batch::v1::Job {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some("foreign-canary-job".to_string()),
                    namespace: Some(SERVING_NS.to_string()),
                    labels: Some(BTreeMap::from([
                        (super::label_serving_key(), SERVING_NAME.to_string()),
                        (super::label_backend_key(), "foreign-orphan".to_string()),
                        (
                            "app.kubernetes.io/component".to_string(),
                            super::COMPONENT_SERVING_CANARY.to_string(),
                        ),
                    ])),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;

        reconcile_at(&server, &main_srv, t0, 20).await?;
        assert!(
            server
                .get_stored::<k8s_openapi::api::apps::v1::Deployment>(
                    &deployments_col(),
                    "foreign-dep"
                )
                .is_some()
        );
        assert!(
            server
                .get_stored::<k8s_openapi::api::core::v1::Service>(&services_col(), "foreign-svc")
                .is_some()
        );
        assert!(
            server
                .get_stored::<k8s_openapi::api::core::v1::ConfigMap>(&cms_col(), "foreign-remote")
                .is_some()
        );
        assert!(
            server
                .get_stored::<k8s_openapi::api::batch::v1::Job>(&jobs_col(), "foreign-canary-job")
                .is_some()
        );

        // Seed an unowned Job at `canary_job_name()` once the Deployment is ready.
        mark_deployment_ready(&server)?;
        server.seed(
            &jobs_col(),
            &k8s_openapi::api::batch::v1::Job {
                metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                    name: Some(canary_job_name()),
                    namespace: Some(SERVING_NS.to_string()),
                    ..Default::default()
                },
                ..Default::default()
            },
        )?;
        let ready_srv = stored_serving(&server)?;
        let job_err = reconcile_fweserving(
            &client,
            &ready_srv,
            &ServingReconcileConfig::default(),
            t0 + SignedDuration::from_secs(30),
        )
        .await;
        assert!(
            job_err.is_err(),
            "unowned Job at `serving_canary_job_name` must be refused"
        );
        assert!(
            server
                .get_stored::<k8s_openapi::api::batch::v1::Job>(&jobs_col(), &canary_job_name())
                .is_some(),
            "unowned Job at `serving_canary_job_name` must not be deleted"
        );
        Ok(())
    }

    #[tokio::test]
    async fn canary_and_soak_edge_gates_cover_generation_exit_code_reingestion_baselines_and_golds_edit()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        let model = sample_model(Vec::new());
        let serving = sample_serving(ServingPhase::Canary, true, 1, None);
        seed_common(&server, &serving, &model);
        let mut initial_golds = sample_gold_cm(GOLD_ORDER, MODEL_SHA);
        if let Some(data) = initial_golds.data.as_mut() {
            data.insert(
                "golds.json".to_string(),
                format!(
                    "{{\"order_id\":\"{GOLD_ORDER}\",\"model_sha256\":\"{MODEL_SHA}\",\"prompts\":[\"p1\"]}}"
                ),
            );
        }
        server.seed(&cms_col(), &initial_golds)?;

        reconcile_at(&server, &serving, t0, 0).await?;
        let dep_name = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);

        // 1. Stale `observedGeneration` keeps the backend in `Loading` without scheduling a canary Job.
        let mut stale_dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        stale_dep.metadata.generation = Some(2);
        stale_dep.status = Some(DeploymentStatus {
            observed_generation: Some(1),
            ready_replicas: Some(1),
            updated_replicas: Some(1),
            replicas: Some(1),
            ..Default::default()
        });
        server.seed(&deployments_col(), &stale_dep)?;
        let srv = stored_serving(&server)?;
        let out_stale = reconcile_at(&server, &srv, t0, 15).await?;
        assert!(out_stale.canary_jobs_scheduled.is_empty());
        assert_eq!(
            backend_status(&stored_serving(&server)?)?.state,
            BackendRolloutState::Loading
        );

        // Catch `observedGeneration` up -> schedules canary Job.
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 30).await?;
        assert_eq!(
            backend_status(&stored_serving(&server)?)?.state,
            BackendRolloutState::Canarying
        );

        // 2. A canary Job that is currently terminating (`deletionTimestamp` set) holds in
        //    `Canarying` without error.
        let mut terminating_job: k8s_openapi::api::batch::v1::Job = server
            .get_stored(&jobs_col(), &canary_job_name())
            .ok_or("canary job missing")?;
        terminating_job.metadata.deletion_timestamp = Some(
            k8s_openapi::apimachinery::pkg::apis::meta::v1::Time("2026-12-19T12:00:35Z".parse()?),
        );
        server.seed(&jobs_col(), &terminating_job)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 35).await?;
        assert_eq!(
            backend_status(&stored_serving(&server)?)?.state,
            BackendRolloutState::Canarying
        );
        terminating_job.metadata.deletion_timestamp = None;
        server.seed(&jobs_col(), &terminating_job)?;

        // 3. A failed Job (non-zero exit) whose pod log still emitted a `Pass` report MUST be
        //    ingested as `Failed`, never `Soaking` or `Serving`.
        server.fail_job(
            SERVING_NS,
            &canary_job_name(),
            "BackoffLimitExceeded",
            Some(&pass_report()),
        )?;
        let failed_job_snapshot: k8s_openapi::api::batch::v1::Job = server
            .get_stored(&jobs_col(), &canary_job_name())
            .ok_or("failed job missing")?;
        let failed_job_uid = failed_job_snapshot
            .metadata
            .uid
            .clone()
            .ok_or("failed job uid missing")?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 45).await?;
        let srv = stored_serving(&server)?;
        let b_fail = backend_status(&srv)?;
        assert_eq!(b_fail.state, BackendRolloutState::Failed);
        assert_eq!(
            b_fail.canary.as_ref().map(|c| c.result),
            Some(CanaryResult::Fail)
        );
        assert_eq!(
            b_fail.last_canary_job_uid.as_deref(),
            Some(failed_job_uid.as_str())
        );

        // 4. An already-ingested Job UID still sitting in the apiserver on a phase change
        //    (`Failed` -> `Serving` phase) must be deleted and replaced, never ingested twice.
        let mut retry_srv = srv.clone();
        retry_srv.spec.phase = ServingPhase::Serving;
        server.seed(&fweservings_col(), &retry_srv)?;
        server.seed(&jobs_col(), &failed_job_snapshot)?;
        let out_retry = reconcile_at(&server, &retry_srv, t0, 60).await?;
        assert_eq!(out_retry.canary_jobs_deleted, vec![canary_job_name()]);
        assert_eq!(out_retry.canary_jobs_scheduled, vec![canary_job_name()]);
        assert!(
            !out_retry
                .canary_verdicts_ingested
                .contains(&BACKEND_NAME.to_string())
        );
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Canarying);

        // 5. Non-zero pre-soak pod restarts (`3`) and pre-soak router 5xx (`5`) are recorded as
        //    baselines; steady `(3, 5)` stays `Soaking`, an unparseable `soakStartedAt` heals to
        //    `now`, and either `router_5xx == 6` or an unready Deployment fails the soak while
        //    draining the router before touching Deployments.
        let base = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        let pod_name = format!("{base}-pod-a");
        let mut pod: k8s_openapi::api::core::v1::Pod = server
            .get_stored(&pods_col(), &pod_name)
            .ok_or("pod missing")?;
        if let Some(cs) = pod
            .status
            .as_mut()
            .and_then(|s| s.container_statuses.as_mut())
            .and_then(|v| v.first_mut())
        {
            cs.restart_count = 3;
        }
        server.seed(&pods_col(), &pod)?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        let cfg_base = ServingReconcileConfig {
            canary_image: None,
            canary_active_deadline_secs: super::DEFAULT_CANARY_ACTIVE_DEADLINE_SECS,
            observed_router_5xx: BTreeMap::from([(BACKEND_NAME.to_string(), 5_u64)]),
        };
        let client = server.client();
        reconcile_fweserving(&client, &srv, &cfg_base, t0 + SignedDuration::from_secs(90)).await?;
        let mut soak_srv = stored_serving(&server)?;
        let b_soak = backend_status(&soak_srv)?;
        assert_eq!(b_soak.state, BackendRolloutState::Soaking);
        assert_eq!(b_soak.soak_baseline_restarts, Some(3));
        assert_eq!(b_soak.soak_baseline_router_5xx, Some(5));

        // Corrupt `soak_started_at` and reconcile at `(restarts=3, router_5xx=5)` -> stays Soaking
        // and heals `soak_started_at` to a valid RFC 3339 timestamp.
        if let Some(st) = soak_srv.status.as_mut() {
            st.backends[0].soak_started_at = Some("corrupt-timestamp".to_string());
        }
        server.seed(&fweservings_col(), &soak_srv)?;
        reconcile_fweserving(
            &client,
            &soak_srv,
            &cfg_base,
            t0 + SignedDuration::from_secs(120),
        )
        .await?;
        let healed_srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&healed_srv)?.state,
            BackendRolloutState::Soaking
        );
        let healed_ts = backend_status(&healed_srv)?
            .soak_started_at
            .as_deref()
            .ok_or("soak_started_at missing")?;
        assert!(
            healed_ts.parse::<jiff::Timestamp>().is_ok(),
            "corrupt soak_started_at must heal to a valid RFC 3339 timestamp: {healed_ts}"
        );

        // Snapshot before testing the two soak-failure triggers (`router_5xx` above baseline and
        // Deployment becoming unready during soak).
        let cfg_5xx_spike = ServingReconcileConfig {
            observed_router_5xx: BTreeMap::from([(BACKEND_NAME.to_string(), 6_u64)]),
            ..cfg_base.clone()
        };
        server.clear_writes();
        reconcile_fweserving(
            &client,
            &healed_srv,
            &cfg_5xx_spike,
            t0 + SignedDuration::from_secs(150),
        )
        .await?;
        let spike_srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&spike_srv)?.state,
            BackendRolloutState::Failed
        );
        assert_eq!(
            backend_status(&spike_srv)?.failure_reason.as_deref(),
            Some("SoakFailed")
        );

        // Restore `healed_srv` and test Deployment losing readiness mid-soak -> `SoakFailed` +
        // router drain BEFORE Deployment write.
        server.seed(&fweservings_col(), &healed_srv)?;
        reconcile_fweserving(
            &client,
            &healed_srv,
            &cfg_base,
            t0 + SignedDuration::from_secs(160),
        )
        .await?;
        let live_soak = stored_serving(&server)?;
        assert_eq!(
            backend_status(&live_soak)?.state,
            BackendRolloutState::Soaking
        );
        let mut unready_dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or("deployment missing")?;
        if let Some(st) = unready_dep.status.as_mut() {
            st.ready_replicas = Some(0);
        }
        server.seed(&deployments_col(), &unready_dep)?;
        server.clear_writes();
        reconcile_fweserving(
            &client,
            &live_soak,
            &cfg_base,
            t0 + SignedDuration::from_secs(170),
        )
        .await?;
        let unready_failed = stored_serving(&server)?;
        assert_eq!(
            backend_status(&unready_failed)?.state,
            BackendRolloutState::Failed
        );
        assert!(!backend_status(&unready_failed)?.in_router);
        let (router_unready_idx, dep_unready_idx) = router_write_indexes(&server);
        assert!(!router_unready_idx.is_empty());
        assert!(
            router_unready_idx
                .iter()
                .all(|r| dep_unready_idx.iter().any(|d| d > r)),
            "soak failure must remove backend from router before touching Deployment"
        );

        // 6. Promote to Serving, then edit a gold ConfigMap entry value (same keys, new value):
        //    digest changes -> removes backend from router BEFORE Deployment update and re-canaries.
        mark_deployment_ready(&server)?;
        server.seed(&fweservings_col(), &healed_srv)?;
        reconcile_fweserving(
            &client,
            &healed_srv,
            &cfg_base,
            t0 + SignedDuration::from_secs(3_800),
        )
        .await?;
        let promoted_srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&promoted_srv)?.state,
            BackendRolloutState::Serving
        );
        let mut edited_golds = sample_gold_cm(GOLD_ORDER, MODEL_SHA);
        if let Some(data) = edited_golds.data.as_mut() {
            data.insert(
                "golds.json".to_string(),
                format!(
                    "{{\"order_id\":\"{GOLD_ORDER}\",\"model_sha256\":\"{MODEL_SHA}\",\"prompts\":[\"p1\",\"p2\"]}}"
                ),
            );
        }
        server.seed(&cms_col(), &edited_golds)?;
        server.clear_writes();
        reconcile_fweserving(
            &client,
            &promoted_srv,
            &cfg_base,
            t0 + SignedDuration::from_secs(3_830),
        )
        .await?;
        let recanary_srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&recanary_srv)?.state,
            BackendRolloutState::Canarying
        );
        assert!(!backend_status(&recanary_srv)?.in_router);
        let (router_golds_idx, dep_golds_idx) = router_write_indexes(&server);
        assert!(!router_golds_idx.is_empty());
        assert!(
            router_golds_idx
                .iter()
                .all(|r| dep_golds_idx.iter().any(|d| d > r)),
            "editing gold ConfigMap values must drain router before updating Deployment"
        );
        Ok(())
    }

    #[tokio::test]
    async fn isolated_ownership_guards_router_orphan_recovery_and_terminating_job_conflict()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let base_name = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        let remote_cm_name = serving_remote_config_map_name(SERVING_NAME, BACKEND_NAME);

        // 1. Foreign Service at `<base>` (with no Deployment yet): rejected without adoption.
        {
            let server = MockApiserver::new();
            let serving = sample_serving(ServingPhase::Canary, true, 24, None);
            let model = sample_model(Vec::new());
            seed_common(&server, &serving, &model);
            server.seed(
                &services_col(),
                &k8s_openapi::api::core::v1::Service {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some(base_name.clone()),
                        namespace: Some(SERVING_NS.to_string()),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )?;
            let client = server.client();
            let res =
                reconcile_fweserving(&client, &serving, &ServingReconcileConfig::default(), t0)
                    .await;
            assert!(
                res.is_err(),
                "foreign Service at `{base_name}` must be rejected"
            );
            let svc: k8s_openapi::api::core::v1::Service = server
                .get_stored(&services_col(), &base_name)
                .ok_or("foreign Service missing")?;
            assert!(
                svc.metadata.owner_references.is_none(),
                "foreign Service must not be adopted"
            );
        }

        // 2. Service with matching labels/annotations and FweServing name, but a stale UID from a
        //    deleted-and-recreated FweServing: rejected by the UID ownership check.
        {
            let server = MockApiserver::new();
            let serving = sample_serving(ServingPhase::Canary, true, 24, None);
            let model = sample_model(Vec::new());
            seed_common(&server, &serving, &model);
            server.seed(
                &services_col(),
                &k8s_openapi::api::core::v1::Service {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some(base_name.clone()),
                        namespace: Some(SERVING_NS.to_string()),
                        labels: Some(super::build_backend_labels(
                            SERVING_NAME,
                            BACKEND_NAME,
                            &base_name,
                            super::COMPONENT_SERVING_BACKEND,
                        )),
                        annotations: Some(super::build_backend_annotations(
                            SERVING_NAME,
                            BACKEND_NAME,
                        )),
                        owner_references: Some(vec![
                            k8s_openapi::apimachinery::pkg::apis::meta::v1::OwnerReference {
                                api_version: format!("{API_GROUP}/{API_VERSION}"),
                                kind: "FweServing".to_string(),
                                name: SERVING_NAME.to_string(),
                                uid: "00000000-0000-0000-0000-ffffffffffff".to_string(),
                                controller: Some(true),
                                block_owner_deletion: Some(true),
                            },
                        ]),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )?;
            let client = server.client();
            let res =
                reconcile_fweserving(&client, &serving, &ServingReconcileConfig::default(), t0)
                    .await;
            assert!(
                res.is_err(),
                "Service owned by a stale FweServing UID must be rejected"
            );
        }

        // 3. Backend with `remoteTier` and a foreign `<base>-remote` ConfigMap (no colliding
        //    Service or Deployment): rejected without overwriting or adopting the ConfigMap.
        {
            let server = MockApiserver::new();
            let mut serving = sample_serving(ServingPhase::Canary, true, 24, None);
            serving.spec.backends[0].remote_tier = Some(fwe_operator_api::ServingRemoteTierSpec {
                deadline_us: 1_500,
                rows: None,
                set_host_path: Some("/var/lib/fwe/sets".to_string()),
                boxes: vec![fwe_operator_api::ServingRemoteBoxEndpointSpec {
                    name: "tier-a".to_string(),
                    addr: "expert-tier-a.inference.svc:9100".to_string(),
                    deadline_us: None,
                    rows: None,
                    weight: None,
                }],
            });
            let mut model = sample_model(Vec::new());
            model.spec.store = Some(fwe_operator_api::ModelStoreSpec {
                path: "model.k3xs".to_string(),
                format: fwe_operator_api::StoreFormat::K3xsV1,
                sha256: MODEL_SHA.to_string(),
            });
            model.spec.roots[0].store_host_path = Some("/var/lib/fwe/store".to_string());
            seed_common(&server, &serving, &model);
            server.seed(
                &cms_col(),
                &k8s_openapi::api::core::v1::ConfigMap {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some(remote_cm_name.clone()),
                        namespace: Some(SERVING_NS.to_string()),
                        ..Default::default()
                    },
                    data: Some(BTreeMap::from([(
                        "keep".to_string(),
                        "foreign".to_string(),
                    )])),
                    ..Default::default()
                },
            )?;
            let client = server.client();
            let res =
                reconcile_fweserving(&client, &serving, &ServingReconcileConfig::default(), t0)
                    .await;
            assert!(
                res.is_err(),
                "foreign `{remote_cm_name}` ConfigMap must not be overwritten"
            );
            let cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), &remote_cm_name)
                .ok_or("foreign remote ConfigMap missing")?;
            assert!(cm.metadata.owner_references.is_none());
            assert_eq!(
                cm.data
                    .as_ref()
                    .and_then(|d| d.get("keep"))
                    .map(String::as_str),
                Some("foreign")
            );
        }

        // 4. Backend WITHOUT `remoteTier` and a foreign `<base>-remote` ConfigMap (no colliding
        //    Service or Deployment): reconcile succeeds AND preserves the foreign ConfigMap.
        {
            let server = MockApiserver::new();
            let serving = sample_serving(ServingPhase::Canary, true, 24, None);
            let model = sample_model(Vec::new());
            seed_common(&server, &serving, &model);
            server.seed(
                &cms_col(),
                &k8s_openapi::api::core::v1::ConfigMap {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some(remote_cm_name.clone()),
                        namespace: Some(SERVING_NS.to_string()),
                        ..Default::default()
                    },
                    data: Some(BTreeMap::from([(
                        "keep".to_string(),
                        "foreign".to_string(),
                    )])),
                    ..Default::default()
                },
            )?;
            reconcile_at(&server, &serving, t0, 0).await?;
            let cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), &remote_cm_name)
                .ok_or("foreign stale-named ConfigMap must not be deleted")?;
            assert_eq!(
                cm.data
                    .as_ref()
                    .and_then(|d| d.get("keep"))
                    .map(String::as_str),
                Some("foreign")
            );
        }

        // 5. `phase: Parked` with a foreign Deployment (`replicas = 3`) at `<base>`: rejected by
        //    `upsert_backend_deployment` without scaling or adopting the foreign Deployment.
        {
            let server = MockApiserver::new();
            let serving = sample_serving(ServingPhase::Parked, true, 24, None);
            let model = sample_model(Vec::new());
            seed_common(&server, &serving, &model);
            server.seed(
                &deployments_col(),
                &k8s_openapi::api::apps::v1::Deployment {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some(base_name.clone()),
                        namespace: Some(SERVING_NS.to_string()),
                        ..Default::default()
                    },
                    spec: Some(k8s_openapi::api::apps::v1::DeploymentSpec {
                        replicas: Some(3),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )?;
            let client = server.client();
            let res =
                reconcile_fweserving(&client, &serving, &ServingReconcileConfig::default(), t0)
                    .await;
            assert!(
                res.is_err(),
                "Parked reconcile must reject a foreign Deployment at `{base_name}`"
            );
            let dep: k8s_openapi::api::apps::v1::Deployment = server
                .get_stored(&deployments_col(), &base_name)
                .ok_or("foreign Deployment missing")?;
            assert_eq!(dep.spec.as_ref().and_then(|s| s.replicas), Some(3));
            assert!(dep.metadata.owner_references.is_none());
        }

        // 6. Ready foreign Deployment at `<base>` during `phase: Canary`: rejected in
        //    `decide_active_backend` BEFORE any canary Job is scheduled.
        {
            let server = MockApiserver::new();
            let serving = sample_serving(ServingPhase::Canary, true, 24, None);
            let model = sample_model(Vec::new());
            seed_common(&server, &serving, &model);
            server.seed(
                &deployments_col(),
                &k8s_openapi::api::apps::v1::Deployment {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some(base_name.clone()),
                        namespace: Some(SERVING_NS.to_string()),
                        generation: Some(1),
                        ..Default::default()
                    },
                    spec: Some(k8s_openapi::api::apps::v1::DeploymentSpec {
                        replicas: Some(1),
                        ..Default::default()
                    }),
                    status: Some(DeploymentStatus {
                        observed_generation: Some(1),
                        ready_replicas: Some(1),
                        updated_replicas: Some(1),
                        replicas: Some(1),
                        ..Default::default()
                    }),
                },
            )?;
            let client = server.client();
            let res =
                reconcile_fweserving(&client, &serving, &ServingReconcileConfig::default(), t0)
                    .await;
            assert!(res.is_err());
            assert!(
                server
                    .get_stored::<k8s_openapi::api::batch::v1::Job>(&jobs_col(), &canary_job_name())
                    .is_none(),
                "no canary Job may be scheduled against a ready foreign Deployment"
            );
        }

        // 7. Router ConfigMap still lists `backend-a` while `FweServing.status` is empty (`None`)
        //    and `phase: Parked`: `cm_has_our_backends` cleans the stale entry out of `router-cm`.
        //    Also validates untrimmed `name` and unknown top-level keys in `backends.yaml`.
        {
            assert!(
                super::parse_router_backends_yaml(
                    "backends:\n- name: \" untrimmed \"\n  url: http://a:8080\n"
                )
                .is_err()
            );
            assert!(
                super::parse_router_backends_yaml(
                    "backends:\n- name: ok\n  url: http://a:8080\nextra_top_key: true\n"
                )
                .is_err()
            );

            let server = MockApiserver::new();
            let serving = sample_serving(ServingPhase::Parked, true, 24, None);
            let model = sample_model(Vec::new());
            seed_common(&server, &serving, &model);
            server.seed(
                &cms_col(),
                &k8s_openapi::api::core::v1::ConfigMap {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some("router-cm".to_string()),
                        namespace: Some(SERVING_NS.to_string()),
                        ..Default::default()
                    },
                    data: Some(BTreeMap::from([(
                        "backends.yaml".to_string(),
                        concat!(
                            "backends:\n",
                            "- name: backend-a\n",
                            "  url: http://stale:8080\n",
                            "- name: ext-keep\n",
                            "  url: http://ext-keep:8080\n",
                        )
                        .to_string(),
                    )])),
                    ..Default::default()
                },
            )?;
            reconcile_at(&server, &serving, t0, 0).await?;
            let cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), "router-cm")
                .ok_or("router-cm missing")?;
            let parsed = super::parse_router_backends_yaml(
                cm.data
                    .as_ref()
                    .and_then(|d| d.get("backends.yaml"))
                    .ok_or("backends.yaml missing")?,
            )?;
            let names: Vec<&str> = parsed
                .iter()
                .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str))
                .collect();
            assert_eq!(names, vec!["ext-keep"]);
        }

        // 8. Foreground-terminating canary Job (`409 AlreadyExists` on immediate create, then
        //    non-reingestion while `deletionTimestamp` remains set), `Soaking` stability across
        //    pending `FweModel` re-verification, router 5xx counter reset rebasing, and honest
        //    `in_router: true` preservation when `Parked` hits malformed `backends.yaml`.
        {
            let server = MockApiserver::new();
            let serving = sample_serving(ServingPhase::Canary, true, 24, None);
            let model = sample_model(Vec::new());
            seed_common(&server, &serving, &model);
            reconcile_at(&server, &serving, t0, 0).await?;
            mark_deployment_ready(&server)?;
            let srv = stored_serving(&server)?;
            reconcile_at(&server, &srv, t0, 10).await?;

            // Fail the initial canary Job and ingest `Failed`.
            server.fail_job(SERVING_NS, &canary_job_name(), "BackoffLimitExceeded", None)?;
            let srv = stored_serving(&server)?;
            reconcile_at(&server, &srv, t0, 20).await?;
            let srv = stored_serving(&server)?;
            assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Failed);

            // Transition phase `Canary -> Serving` while `retain_next_delete` keeps the failed
            // Job terminating (`deletionTimestamp` set): `create` hits HTTP 409 (`AlreadyExists`),
            // which reconcile tolerates (`Canarying`, `canary_jobs_scheduled` empty).
            server.retain_next_delete(&jobs_col(), &canary_job_name());
            let mut retry_srv = srv.clone();
            retry_srv.spec.phase = ServingPhase::Serving;
            server.seed(&fweservings_col(), &retry_srv)?;
            let out_409 = reconcile_at(&server, &retry_srv, t0, 30).await?;
            assert!(
                out_409.canary_jobs_scheduled.is_empty(),
                "409 conflict on foreground-terminating Job must return without error"
            );
            let srv_after_409 = stored_serving(&server)?;
            assert_eq!(
                backend_status(&srv_after_409)?.state,
                BackendRolloutState::Canarying
            );

            // Next tick while the failed Job STILL has `deletionTimestamp` set (and
            // `last_canary_job_uid` is now `None`): must hold `Canarying`, NOT re-ingest `Failed`.
            reconcile_at(&server, &srv_after_409, t0, 35).await?;
            let srv_still_term = stored_serving(&server)?;
            assert_eq!(
                backend_status(&srv_still_term)?.state,
                BackendRolloutState::Canarying,
                "terminating failed Job must never be ingested"
            );

            // Once Kubernetes finishes garbage-collecting the terminating Job, reconcile creates
            // a fresh Job and transitions to `Soaking` on Pass.
            let jobs_api: kube::Api<k8s_openapi::api::batch::v1::Job> =
                kube::Api::namespaced(server.client(), SERVING_NS);
            jobs_api
                .delete(&canary_job_name(), &kube::api::DeleteParams::default())
                .await?;
            reconcile_at(&server, &srv_still_term, t0, 40).await?;
            server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
            let srv_ready_ingest = stored_serving(&server)?;
            let client = server.client();
            let cfg_5 = ServingReconcileConfig {
                canary_image: None,
                canary_active_deadline_secs: super::DEFAULT_CANARY_ACTIVE_DEADLINE_SECS,
                observed_router_5xx: BTreeMap::from([(BACKEND_NAME.to_string(), 5_u64)]),
            };
            reconcile_fweserving(
                &client,
                &srv_ready_ingest,
                &cfg_5,
                t0 + SignedDuration::from_secs(50),
            )
            .await?;
            let soak_srv = stored_serving(&server)?;
            assert_eq!(
                backend_status(&soak_srv)?.state,
                BackendRolloutState::Soaking
            );
            assert_eq!(backend_status(&soak_srv)?.soak_baseline_router_5xx, Some(5));

            // Pending `FweModel` re-verification during `Soaking` keeps the backend `Soaking`
            // (`replicas == 1`, `in_router == true`).
            let mut unverified_model = sample_model(Vec::new());
            if let Some(st) = unverified_model.status.as_mut() {
                st.nodes[0].verified = false;
            }
            server.seed(&fwemodels_col(), &unverified_model)?;
            reconcile_fweserving(
                &client,
                &soak_srv,
                &cfg_5,
                t0 + SignedDuration::from_secs(60),
            )
            .await?;
            let soak_unverified = stored_serving(&server)?;
            assert_eq!(
                backend_status(&soak_unverified)?.state,
                BackendRolloutState::Soaking
            );
            assert!(backend_status(&soak_unverified)?.in_router);

            // Router restart resets its monotonic 5xx counter `5 -> 0`: soak rebases
            // `soak_baseline_router_5xx` to `Some(0)`, so a subsequent `1` fails the soak.
            let cfg_0 = ServingReconcileConfig {
                observed_router_5xx: BTreeMap::from([(BACKEND_NAME.to_string(), 0_u64)]),
                ..cfg_5.clone()
            };
            reconcile_fweserving(
                &client,
                &soak_unverified,
                &cfg_0,
                t0 + SignedDuration::from_secs(70),
            )
            .await?;
            let soak_rebased = stored_serving(&server)?;
            assert_eq!(
                backend_status(&soak_rebased)?.soak_baseline_router_5xx,
                Some(0)
            );

            // Corrupt `backends.yaml` while parking a routed `Soaking` backend: scales Deployment
            // to 0, returns `Err`, and keeps `status.backends[0].in_router == true` because the
            // router ConfigMap could not be rewritten.
            server.seed(
                &cms_col(),
                &k8s_openapi::api::core::v1::ConfigMap {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some("router-cm".to_string()),
                        namespace: Some(SERVING_NS.to_string()),
                        ..Default::default()
                    },
                    data: Some(BTreeMap::from([(
                        "backends.yaml".to_string(),
                        "backends: \"corrupt\"\n".to_string(),
                    )])),
                    ..Default::default()
                },
            )?;
            let mut park_corrupt = soak_rebased.clone();
            park_corrupt.spec.phase = ServingPhase::Parked;
            server.seed(&fweservings_col(), &park_corrupt)?;
            let park_err = reconcile_fweserving(
                &client,
                &park_corrupt,
                &cfg_0,
                t0 + SignedDuration::from_secs(80),
            )
            .await;
            assert!(park_err.is_err());
            let parked_after_corrupt = stored_serving(&server)?;
            assert_eq!(
                backend_status(&parked_after_corrupt)?.state,
                BackendRolloutState::Parked
            );
            assert!(
                backend_status(&parked_after_corrupt)?.in_router,
                "`in_router` must stay true when malformed `backends.yaml` prevented router removal"
            );

            // Also confirm the rebased `0` baseline catches a single new 5xx (`0 -> 1`) on soak.
            server.seed(
                &cms_col(),
                &k8s_openapi::api::core::v1::ConfigMap {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some("router-cm".to_string()),
                        namespace: Some(SERVING_NS.to_string()),
                        ..Default::default()
                    },
                    data: Some(BTreeMap::from([(
                        "backends.yaml".to_string(),
                        "backends: []\n".to_string(),
                    )])),
                    ..Default::default()
                },
            )?;
            server.seed(&fweservings_col(), &soak_rebased)?;
            let cfg_1 = ServingReconcileConfig {
                observed_router_5xx: BTreeMap::from([(BACKEND_NAME.to_string(), 1_u64)]),
                ..cfg_5
            };
            reconcile_fweserving(
                &client,
                &soak_rebased,
                &cfg_1,
                t0 + SignedDuration::from_secs(90),
            )
            .await?;
            assert_eq!(
                backend_status(&stored_serving(&server)?)?.state,
                BackendRolloutState::Failed
            );
        }

        Ok(())
    }

    #[test]
    fn router_deployment_and_backend_router_fields_are_validated()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::validate_fweserving_spec;

        let base = sample_serving(ServingPhase::Canary, true, 24, None);

        // 1. `router.deployment` must be a trimmed DNS-1123 subdomain when present.
        for bad_dep in [
            "Router_X",
            "under_score",
            " leading-slash",
            "trailing-dash-",
            "",
            "-start-dash",
            "double..dots",
        ] {
            let mut s = base.clone();
            if let Some(router) = s.spec.router.as_mut() {
                router.deployment = Some(bad_dep.to_string());
            }
            assert!(
                validate_fweserving_spec(&s.spec).is_err(),
                "expected router.deployment `{bad_dep}` to be rejected"
            );
        }
        let mut ok_dep = base.clone();
        if let Some(router) = ok_dep.spec.router.as_mut() {
            router.deployment = Some("llm-router".to_string());
        }
        assert!(validate_fweserving_spec(&ok_dep.spec).is_ok());

        let tuned_router = || fwe_operator_api::ServingBackendRouterSpec {
            seed_prefill_tok_per_s: Some(900.5),
            seed_decode_tok_per_s: Some(40.25),
            max_busy_slots: Some(3),
            health_rise: Some(3),
            health_fall: Some(5),
        };

        // 2. Seed rates must be finite and strictly positive (NaN, inf, 0, negative).
        for bad_seed in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.5] {
            for field in ["seed_prefill_tok_per_s", "seed_decode_tok_per_s"] {
                let mut s = base.clone();
                s.spec.backends[0].router = Some(fwe_operator_api::ServingBackendRouterSpec {
                    seed_prefill_tok_per_s: (field == "seed_prefill_tok_per_s").then_some(bad_seed),
                    seed_decode_tok_per_s: (field == "seed_decode_tok_per_s").then_some(bad_seed),
                    ..tuned_router()
                });
                assert!(
                    validate_fweserving_spec(&s.spec).is_err(),
                    "expected {field} `{bad_seed}` to be rejected"
                );
            }
        }

        // 3. `max_busy_slots` must be between 1 and `slots.count` (4 in the sample).
        for bad_busy in [0_u32, 5] {
            let mut s = base.clone();
            s.spec.backends[0].router = Some(fwe_operator_api::ServingBackendRouterSpec {
                max_busy_slots: Some(bad_busy),
                ..tuned_router()
            });
            assert!(
                validate_fweserving_spec(&s.spec).is_err(),
                "expected maxBusySlots {bad_busy} to be rejected"
            );
        }

        // 4. Health hysteresis thresholds must be >= 1 when specified.
        for (field, value) in [("healthRise", 0_u32), ("healthFall", 0)] {
            let mut s = base.clone();
            s.spec.backends[0].router = Some(fwe_operator_api::ServingBackendRouterSpec {
                health_rise: (field == "healthRise").then_some(value),
                health_fall: (field == "healthFall").then_some(value),
                ..tuned_router()
            });
            assert!(
                validate_fweserving_spec(&s.spec).is_err(),
                "expected {field} {value} to be rejected"
            );
        }

        // 5. The fully tuned spec itself passes, and omitting `router` entirely is valid.
        let mut tuned = base.clone();
        tuned.spec.backends[0].router = Some(tuned_router());
        assert!(validate_fweserving_spec(&tuned.spec).is_ok());
        assert!(validate_fweserving_spec(&base.spec).is_ok());
        Ok(())
    }

    #[test]
    fn backend_router_fields_never_affect_canary_spec_digest() {
        let base = sample_serving(ServingPhase::Canary, true, 24, None);
        let baseline = canary_backend_digest_for(&base, None, None);

        let mut tuned = base.clone();
        tuned.spec.backends[0].router = Some(fwe_operator_api::ServingBackendRouterSpec {
            seed_prefill_tok_per_s: Some(900.5),
            seed_decode_tok_per_s: Some(40.25),
            max_busy_slots: Some(2),
            health_rise: Some(3),
            health_fall: Some(5),
        });
        assert_eq!(
            canary_backend_digest_for(&tuned, None, None),
            baseline,
            "backend.router only tunes llm-router scoring; it must never re-canary a backend"
        );

        // Each individual field change is equally digest-neutral.
        for mutate in [
            |r: &mut fwe_operator_api::ServingBackendRouterSpec| r.seed_decode_tok_per_s = None,
            |r: &mut fwe_operator_api::ServingBackendRouterSpec| r.max_busy_slots = Some(4),
            |r: &mut fwe_operator_api::ServingBackendRouterSpec| r.health_rise = Some(9),
            |r: &mut fwe_operator_api::ServingBackendRouterSpec| r.health_fall = Some(9),
        ] {
            let mut s = tuned.clone();
            if let Some(router) = s.spec.backends[0].router.as_mut() {
                mutate(router);
            }
            assert_eq!(canary_backend_digest_for(&s, None, None), baseline);
        }
    }

    #[tokio::test]
    async fn router_deployment_checksum_rolls_membership_self_heals_and_skips_empty_membership()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        let mut serving = sample_serving(ServingPhase::Parked, true, 1, Some(sample_clients()));
        serving.spec.backends[0].router = Some(fwe_operator_api::ServingBackendRouterSpec {
            seed_prefill_tok_per_s: Some(900.5),
            seed_decode_tok_per_s: Some(40.25),
            max_busy_slots: Some(3),
            health_rise: Some(3),
            health_fall: Some(5),
        });
        // `router.deployment` unset: the checksum targets a Deployment named after
        // `router.configMap` (`router-cm`) when one exists.
        seed_common(&server, &serving, &sample_model(Vec::new()));
        server.seed(&deployments_col(), &sample_router_deployment("router-cm"))?;

        // 1. Parked with no routed history: zero router Deployment writes and no checksum.
        let out = reconcile_at(&server, &serving, t0, 0).await?;
        assert!(!out.router_deployment_rolled);
        assert_eq!(out.router_backends_sha256, None);
        assert!(deployment_write_indexes(&server, "router-cm").is_empty());

        // 2. Loading (Canary phase, Deployment not ready): still zero router Deployment writes.
        let srv = stored_serving(&server)?;
        let mut canary_srv = srv.clone();
        canary_srv.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &canary_srv)?;
        server.clear_writes();
        reconcile_at(&server, &canary_srv, t0, 0).await?;
        assert!(deployment_write_indexes(&server, "router-cm").is_empty());

        // 3. Pass ingest into Soaking: `router.configMap` carries every tuned field AND the
        //    checksum lands on the router Deployment pod template after backend readiness.
        mark_deployment_ready(&server)?;
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60).await?;
        let srv = stored_serving(&server)?;
        server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
        server.clear_writes();
        let out = reconcile_at(&server, &srv, t0, 120).await?;
        assert!(out.router_updated);
        assert!(out.router_deployment_rolled);
        assert!(out.router_backends_sha256.is_some());
        let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router ConfigMap missing")?;
        let yaml = router_cm
            .data
            .as_ref()
            .and_then(|d| d.get("backends.yaml"))
            .ok_or("backends.yaml missing")?;
        for needle in [
            "seed_prefill_tok_per_s: 900.5",
            "seed_decode_tok_per_s: 40.25",
            "max_busy_slots: 3",
            "rise: 3",
            "fall: 5",
        ] {
            assert!(
                yaml.contains(needle),
                "backends.yaml missing `{needle}`: {yaml}"
            );
        }
        let expected_checksum = sha256_hex(yaml.as_bytes());
        assert_eq!(
            out.router_backends_sha256.as_deref(),
            Some(expected_checksum.as_str())
        );
        let router_dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), "router-cm")
            .ok_or("router deployment missing")?;
        let annotations = router_dep
            .spec
            .as_ref()
            .and_then(|s| s.template.metadata.as_ref())
            .and_then(|m| m.annotations.as_ref())
            .ok_or("router pod annotations missing")?;
        assert_eq!(
            annotations
                .get(&super::annotation_router_backends_checksum_key())
                .map(String::as_str),
            Some(expected_checksum.as_str())
        );
        assert_eq!(
            annotations
                .get("example.com/static-rev")
                .map(String::as_str),
            Some("v1"),
            "foreign router annotations must survive the checksum patch"
        );
        assert_eq!(
            router_dep.spec.as_ref().and_then(|s| s.replicas),
            Some(2),
            "router spec.replicas must be untouched"
        );
        let router_args = router_dep
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|p| p.containers.first())
            .and_then(|c| c.args.as_ref())
            .ok_or("router container args missing")?;
        assert_eq!(
            router_args.len(),
            2,
            "router container args must be untouched"
        );
        let backend_dep = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        let backend_writes = deployment_write_indexes(&server, &backend_dep);
        let router_writes = deployment_write_indexes(&server, "router-cm");
        let (cm_writes, _) = router_write_indexes(&server);
        assert_eq!(
            router_writes.len(),
            1,
            "exactly one router Deployment patch"
        );
        assert_eq!(
            cm_writes.len(),
            1,
            "exactly one router ConfigMap write on bring-up"
        );
        assert!(
            !backend_writes.is_empty() && backend_writes.iter().all(|b| *b < cm_writes[0]),
            "router ConfigMap write must follow backend Deployment writes (backend={backend_writes:?}, cm={cm_writes:?})"
        );
        assert!(
            cm_writes[0] < router_writes[0],
            "bring-up must write router.configMap BEFORE patching the router Deployment checksum (cm={cm_writes:?}, router={router_writes:?})"
        );

        // 4. Steady Soaking reconcile with no membership change: zero writes to the router
        //    ConfigMap and the router Deployment.
        server.clear_writes();
        let out = reconcile_at(&server, &srv, t0, 180).await?;
        assert!(!out.router_updated);
        assert!(!out.router_deployment_rolled);
        assert!(out.router_backends_sha256.is_some());
        assert!(
            !server
                .writes()
                .iter()
                .any(|w| w.path.contains("/configmaps/router-cm")),
            "steady state must not rewrite the router ConfigMap"
        );
        assert!(deployment_write_indexes(&server, "router-cm").is_empty());

        // 5. A manually wiped checksum annotation self-heals on the next reconcile without
        //    rewriting the byte-identical router ConfigMap.
        strip_router_checksum(&server, "router-cm")?;
        server.clear_writes();
        let out = reconcile_at(&server, &srv, t0, 240).await?;
        assert!(out.router_deployment_rolled);
        assert!(!out.router_updated);
        assert!(
            !server
                .writes()
                .iter()
                .any(|w| w.path.contains("/configmaps/router-cm")),
            "self-heal must not rewrite the router ConfigMap"
        );
        assert_eq!(
            stored_router_checksum(&server, "router-cm")?.as_deref(),
            Some(expected_checksum.as_str())
        );

        // 5b. An unclaimed (or empty-string-claimed) router ConfigMap whose `backends.yaml`
        //     already matches is rewritten once to stamp `fwe.xerootg.github.io/serving-name`
        //     without re-rolling the already-claimed router Deployment.
        let claim_key = super::annotation_serving_name_key();
        for initial_claim in [None, Some("")] {
            let mut cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), "router-cm")
                .ok_or("router ConfigMap missing")?;
            match initial_claim {
                None => {
                    if let Some(ann) = cm.metadata.annotations.as_mut() {
                        ann.remove(&claim_key);
                    }
                }
                Some(v) => {
                    cm.metadata
                        .annotations
                        .get_or_insert_with(BTreeMap::new)
                        .insert(claim_key.clone(), v.to_string());
                }
            }
            server.seed(&cms_col(), &cm)?;
            server.clear_writes();
            let out = reconcile_at(&server, &srv, t0, 260).await?;
            assert!(
                out.router_updated,
                "unclaimed router ConfigMap ({initial_claim:?}) must self-heal its claim annotation"
            );
            assert!(
                !out.router_deployment_rolled,
                "ConfigMap claim self-heal must not re-patch an already-claimed router Deployment"
            );
            assert!(deployment_write_indexes(&server, "router-cm").is_empty());
            let healed_cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), "router-cm")
                .ok_or("router ConfigMap missing")?;
            assert_eq!(
                healed_cm
                    .metadata
                    .annotations
                    .as_ref()
                    .and_then(|a| a.get(&claim_key))
                    .map(String::as_str),
                Some(SERVING_NAME)
            );
        }

        // 5c. An unclaimed (or empty-string-claimed) router Deployment whose pod-template
        //     checksum already matches is patched once to stamp `fwe.xerootg.github.io/serving-name`
        //     without rewriting `router.configMap`, and the next reconcile performs zero patches.
        for initial_claim in [None, Some("")] {
            let mut dep: k8s_openapi::api::apps::v1::Deployment = server
                .get_stored(&deployments_col(), "router-cm")
                .ok_or("router Deployment missing")?;
            if let Some(ann) = dep
                .spec
                .as_mut()
                .and_then(|s| s.template.metadata.as_mut())
                .and_then(|m| m.annotations.as_mut())
            {
                match initial_claim {
                    None => {
                        ann.remove(&claim_key);
                    }
                    Some(v) => {
                        ann.insert(claim_key.clone(), v.to_string());
                    }
                }
            }
            server.seed(&deployments_col(), &dep)?;
            server.clear_writes();
            let out = reconcile_at(&server, &srv, t0, 280).await?;
            assert!(
                out.router_deployment_rolled,
                "unclaimed router Deployment ({initial_claim:?}) must self-heal its claim annotation"
            );
            assert!(!out.router_updated);
            assert!(
                !server
                    .writes()
                    .iter()
                    .any(|w| w.path.contains("/configmaps/router-cm")),
                "Deployment claim self-heal must not rewrite router.configMap"
            );
            assert_eq!(deployment_write_indexes(&server, "router-cm").len(), 1);
            let healed_dep: k8s_openapi::api::apps::v1::Deployment = server
                .get_stored(&deployments_col(), "router-cm")
                .ok_or("router Deployment missing")?;
            let healed_ann = healed_dep
                .spec
                .as_ref()
                .and_then(|s| s.template.metadata.as_ref())
                .and_then(|m| m.annotations.as_ref());
            assert_eq!(
                healed_ann
                    .and_then(|a| a.get(&claim_key))
                    .map(String::as_str),
                Some(SERVING_NAME)
            );
            assert_eq!(
                stored_router_checksum(&server, "router-cm")?.as_deref(),
                Some(expected_checksum.as_str())
            );
            server.clear_writes();
            let steady = reconcile_at(&server, &srv, t0, 290).await?;
            assert!(!steady.router_updated);
            assert!(!steady.router_deployment_rolled);
            assert!(deployment_write_indexes(&server, "router-cm").is_empty());
        }

        // 6. Promote to Serving, then change `backend.router.seedDecodeTokPerS`: state stays
        //    Serving, the canary digest is unchanged, backends.yaml updates, and the router
        //    Deployment checksum bumps.
        let srv = stored_serving(&server)?;
        reconcile_at(&server, &srv, t0, 60 * 60 * 2).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Serving);
        let digest_before = backend_status(&srv)?
            .canary_spec_digest
            .clone()
            .ok_or("canary digest missing")?;
        let mut tuned = srv.clone();
        if let Some(router) = tuned.spec.backends[0].router.as_mut() {
            router.seed_decode_tok_per_s = Some(55.5);
        }
        server.seed(&fweservings_col(), &tuned)?;
        server.clear_writes();
        let out = reconcile_at(&server, &tuned, t0, 60 * 60 * 2 + 30).await?;
        let srv = stored_serving(&server)?;
        assert_eq!(
            backend_status(&srv)?.state,
            BackendRolloutState::Serving,
            "a router scoring change must not re-canary a Serving backend"
        );
        assert_eq!(
            backend_status(&srv)?.canary_spec_digest.as_deref(),
            Some(digest_before.as_str()),
            "canary digest must be unchanged by backend.router edits"
        );
        assert!(out.router_updated);
        assert!(out.router_deployment_rolled);
        let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router ConfigMap missing")?;
        let yaml_tuned = router_cm
            .data
            .as_ref()
            .and_then(|d| d.get("backends.yaml"))
            .ok_or("backends.yaml missing")?;
        assert!(
            yaml_tuned.contains("seed_decode_tok_per_s: 55.5"),
            "{yaml_tuned}"
        );
        assert!(!yaml_tuned.contains("40.25"), "{yaml_tuned}");
        let tuned_checksum = sha256_hex(yaml_tuned.as_bytes());
        assert_ne!(tuned_checksum, expected_checksum);
        assert_eq!(
            stored_router_checksum(&server, "router-cm")?.as_deref(),
            Some(tuned_checksum.as_str())
        );

        // 7. Parking the LAST backend writes `backends: []` and never rolls the router
        //    Deployment: `llm-router` refuses an empty backends list at startup, so a roll
        //    would CrashLoop it.
        let mut parked = srv.clone();
        parked.spec.phase = ServingPhase::Parked;
        server.seed(&fweservings_col(), &parked)?;
        server.clear_writes();
        let out = reconcile_at(&server, &parked, t0, 60 * 60 * 2 + 60).await?;
        assert!(
            out.router_updated,
            "parking the last backend must write backends: []"
        );
        assert!(!out.router_deployment_rolled);
        assert_eq!(out.router_backends_sha256, None);
        assert!(deployment_write_indexes(&server, "router-cm").is_empty());
        let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
            .get_stored(&cms_col(), "router-cm")
            .ok_or("router ConfigMap missing")?;
        assert_eq!(
            router_cm
                .data
                .as_ref()
                .and_then(|d| d.get("backends.yaml"))
                .map(String::as_str),
            Some("backends: []\n")
        );
        Ok(())
    }

    #[tokio::test]
    async fn router_deployment_target_guards_and_partial_drain_ordering()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: jiff::Timestamp = "2026-12-19T12:00:00Z".parse()?;

        // 1. `router.deployment: None` with no Deployment named `router.configMap`:
        //    reconcile succeeds, never creates a stub Deployment, and an untuned backend
        //    renders none of the optional router-scoring keys.
        {
            let server = MockApiserver::new();
            let serving = sample_serving(ServingPhase::Parked, true, 0, None);
            let out = walk_to_first_router_membership(&server, &serving, t0).await?;
            let srv = stored_serving(&server)?;
            assert_eq!(backend_status(&srv)?.state, BackendRolloutState::Serving);
            assert!(out.router_backends_sha256.is_some());
            assert!(!out.router_deployment_rolled);
            assert!(deployment_write_indexes(&server, "router-cm").is_empty());
            let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), "router-cm")
                .ok_or("router ConfigMap missing")?;
            let yaml = router_cm
                .data
                .as_ref()
                .and_then(|d| d.get("backends.yaml"))
                .ok_or("backends.yaml missing")?;
            for absent in [
                "max_busy_slots",
                "seed_prefill_tok_per_s",
                "seed_decode_tok_per_s",
                "health:",
            ] {
                assert!(
                    !yaml.contains(absent),
                    "untuned backend must not render `{absent}`: {yaml}"
                );
            }
        }

        // 2. Explicit `router.deployment` naming a missing Deployment fails with
        //    `OperatorError::Reconcile` once a non-empty membership is active.
        {
            let server = MockApiserver::new();
            let mut serving = sample_serving(ServingPhase::Parked, true, 0, None);
            if let Some(router) = serving.spec.router.as_mut() {
                router.deployment = Some("missing-router".to_string());
            }
            seed_common(&server, &serving, &sample_model(Vec::new()));
            reconcile_at(&server, &serving, t0, 0).await?;
            let srv = stored_serving(&server)?;
            let mut canary_srv = srv.clone();
            canary_srv.spec.phase = ServingPhase::Canary;
            server.seed(&fweservings_col(), &canary_srv)?;
            reconcile_at(&server, &canary_srv, t0, 0).await?;
            mark_deployment_ready(&server)?;
            let srv = stored_serving(&server)?;
            reconcile_at(&server, &srv, t0, 60).await?;
            let srv = stored_serving(&server)?;
            server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
            let client = server.client();
            let err = reconcile_fweserving(
                &client,
                &srv,
                &ServingReconcileConfig::default(),
                t0 + SignedDuration::from_secs(120),
            )
            .await;
            assert!(
                matches!(&err, Err(crate::OperatorError::Reconcile(msg)) if msg.contains("missing-router")),
                "expected missing router Deployment error, got {err:?}"
            );
        }

        // 3. Pointing `router.deployment` at the operator-owned backend Deployment is
        //    rejected instead of stamping a serving Deployment with the router checksum.
        {
            let server = MockApiserver::new();
            let backend_dep = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
            let mut serving = sample_serving(ServingPhase::Parked, true, 0, None);
            if let Some(router) = serving.spec.router.as_mut() {
                router.deployment = Some(backend_dep.clone());
            }
            seed_common(&server, &serving, &sample_model(Vec::new()));
            reconcile_at(&server, &serving, t0, 0).await?;
            let srv = stored_serving(&server)?;
            let mut canary_srv = srv.clone();
            canary_srv.spec.phase = ServingPhase::Canary;
            server.seed(&fweservings_col(), &canary_srv)?;
            reconcile_at(&server, &canary_srv, t0, 0).await?;
            mark_deployment_ready(&server)?;
            let srv = stored_serving(&server)?;
            reconcile_at(&server, &srv, t0, 60).await?;
            let srv = stored_serving(&server)?;
            server.complete_job_with_log(SERVING_NS, &canary_job_name(), &pass_report())?;
            let client = server.client();
            let err = reconcile_fweserving(
                &client,
                &srv,
                &ServingReconcileConfig::default(),
                t0 + SignedDuration::from_secs(120),
            )
            .await;
            assert!(
                matches!(&err, Err(crate::OperatorError::Reconcile(msg)) if msg.contains("backend Deployment owned by FweServing")),
                "expected owned-backend rejection, got {err:?}"
            );
            let stamped: k8s_openapi::api::apps::v1::Deployment = server
                .get_stored(&deployments_col(), &backend_dep)
                .ok_or("backend deployment missing")?;
            let stamped_annotations = stamped
                .spec
                .as_ref()
                .and_then(|s| s.template.metadata.as_ref())
                .and_then(|m| m.annotations.as_ref());
            assert!(
                stamped_annotations.is_none_or(
                    |a| !a.contains_key(&super::annotation_router_backends_checksum_key())
                ),
                "backend Deployment must never receive the router checksum annotation"
            );
        }

        // 3b. Explicit `router.deployment: Some("custom-router-dep")` (distinct from
        //     `router.configMap: "router-cm"`) patches `custom-router-dep` without creating
        //     a `router-cm` Deployment, and pointing `router.deployment` at a sibling
        //     serving's backend Deployment is rejected as well.
        {
            let server = MockApiserver::new();
            let mut serving = sample_serving(ServingPhase::Parked, true, 0, None);
            if let Some(router) = serving.spec.router.as_mut() {
                router.deployment = Some("custom-router-dep".to_string());
            }
            server.seed(
                &deployments_col(),
                &sample_router_deployment("custom-router-dep"),
            )?;
            let out = walk_to_first_router_membership(&server, &serving, t0).await?;
            assert!(out.router_updated);
            assert!(out.router_deployment_rolled);
            assert!(
                server
                    .get_stored::<k8s_openapi::api::apps::v1::Deployment>(
                        &deployments_col(),
                        "router-cm"
                    )
                    .is_none(),
                "distinct `router.deployment` must never create a `router-cm` Deployment"
            );
            assert_eq!(
                stored_router_checksum(&server, "custom-router-dep")?,
                out.router_backends_sha256
            );

            // Seed a backend Deployment owned by a different FweServing (`other-serving`) and
            // point `router.deployment` at it: rejected by `is_serving_backend_deployment`.
            let mut foreign_backend = sample_router_deployment("other-serving-backend");
            foreign_backend.metadata.labels = Some(BTreeMap::from([(
                "app.kubernetes.io/component".to_string(),
                super::COMPONENT_SERVING_BACKEND.to_string(),
            )]));
            server.seed(&deployments_col(), &foreign_backend)?;
            let mut bad_srv = stored_serving(&server)?;
            if let Some(router) = bad_srv.spec.router.as_mut() {
                router.deployment = Some("other-serving-backend".to_string());
            }
            server.seed(&fweservings_col(), &bad_srv)?;
            let client = server.client();
            let err = reconcile_fweserving(
                &client,
                &bad_srv,
                &ServingReconcileConfig::default(),
                t0 + SignedDuration::from_secs(150),
            )
            .await;
            assert!(err.is_err());
        }

        // 4. Draining ONE backend (model digest change) while `backend-a` and an external
        //    entry remain: router ConfigMap write, then checksum patch, then the drained
        //    backend's Deployment scale-down to 0.
        {
            let server = MockApiserver::new();
            let model = sample_model(Vec::new());
            let mut model_b = sample_model(Vec::new());
            model_b.metadata.name = Some("model-q4-b".to_string());
            model_b.spec.roots.push(ModelNodeRootSpec {
                node: "node-b".to_string(),
                host_path: "/var/lib/fwe/models/q4".to_string(),
                store_host_path: None,
                snapshot_host_path: None,
            });
            if let Some(st) = model_b.status.as_mut() {
                st.nodes.push(ModelNodeVerificationStatus {
                    node: "node-b".to_string(),
                    verified: true,
                    ..ModelNodeVerificationStatus::default()
                });
            }
            let mut golds_b = sample_gold_cm(GOLD_ORDER, MODEL_SHA);
            golds_b.metadata.name = Some("golds-b".to_string());

            let mut serving = sample_serving(ServingPhase::Parked, true, 0, None);
            let mut backend_b = sample_backend(0);
            backend_b.name = "backend-b".to_string();
            backend_b.node = "node-b".to_string();
            backend_b.model = "model-q4-b".to_string();
            backend_b.canary.golds = "golds-b".to_string();
            serving.spec.backends.push(backend_b);
            if let Some(router) = serving.spec.router.as_mut() {
                router.backend_order = vec!["backend-a".to_string(), "backend-b".to_string()];
            }
            seed_common(&server, &serving, &model);
            server.seed(&fwemodels_col(), &model_b)?;
            server.seed(&cms_col(), &golds_b)?;
            server.seed(
                &cms_col(),
                &k8s_openapi::api::core::v1::ConfigMap {
                    metadata: k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta {
                        name: Some("router-cm".to_string()),
                        namespace: Some(SERVING_NS.to_string()),
                        ..Default::default()
                    },
                    data: Some(BTreeMap::from([(
                        "backends.yaml".to_string(),
                        "backends:\n- name: external-fork\n  url: http://external-fork.inference.svc:8080\n  reserve_slots: 1\n  signals: \"\"\n  capacity:\n    fallback_slots: 4\n    fallback_slot_ctx: 32768\n"
                            .to_string(),
                    )])),
                    ..Default::default()
                },
            )?;
            server.seed(&deployments_col(), &sample_router_deployment("router-cm"))?;

            reconcile_at(&server, &serving, t0, 0).await?;
            let srv = stored_serving(&server)?;
            let mut canary_srv = srv.clone();
            canary_srv.spec.phase = ServingPhase::Canary;
            server.seed(&fweservings_col(), &canary_srv)?;
            reconcile_at(&server, &canary_srv, t0, 0).await?;
            mark_deployment_ready(&server)?;
            mark_named_backend_ready(&server, "backend-b")?;
            let srv = stored_serving(&server)?;
            reconcile_at(&server, &srv, t0, 60).await?;
            let srv = stored_serving(&server)?;
            let job_a = serving_canary_job_name(SERVING_NAME, BACKEND_NAME);
            let job_b = serving_canary_job_name(SERVING_NAME, "backend-b");
            server.complete_job_with_log(SERVING_NS, &job_a, &pass_report())?;
            server.complete_job_with_log(SERVING_NS, &job_b, &pass_report())?;
            server.clear_writes();
            let out = reconcile_at(&server, &srv, t0, 120).await?;
            assert!(out.router_updated);
            assert!(out.router_deployment_rolled);
            let checksum_full = stored_router_checksum(&server, "router-cm")?
                .ok_or("checksum missing after both backends joined")?;
            let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), "router-cm")
                .ok_or("router ConfigMap missing")?;
            let names_full: Vec<String> = super::parse_router_backends_yaml(
                router_cm
                    .data
                    .as_ref()
                    .and_then(|d| d.get("backends.yaml"))
                    .ok_or("backends.yaml missing")?,
            )?
            .iter()
            .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str))
            .map(ToString::to_string)
            .collect();
            assert_eq!(names_full, vec!["backend-a", "backend-b", "external-fork"]);
            let srv = stored_serving(&server)?;

            // Drain only backend-b: its model goes pending re-verification with a new
            // shard digest while backend-a and the external entry remain routed.
            let new_sha = "2222222222222222222222222222222222222222222222222222222222222222";
            let mut drained_model = model_b.clone();
            drained_model.spec.files[0].sha256 = new_sha.to_string();
            if let Some(st) = drained_model.status.as_mut() {
                for node in &mut st.nodes {
                    node.verified = false;
                }
            }
            server.seed(&fwemodels_col(), &drained_model)?;
            let mut drained_golds = golds_b.clone();
            if let Some(data) = drained_golds.data.as_mut() {
                data.insert("model_sha256".to_string(), new_sha.to_string());
            }
            server.seed(&cms_col(), &drained_golds)?;
            server.clear_writes();
            let out = reconcile_at(&server, &srv, t0, 150).await?;
            assert!(out.router_updated);
            assert!(out.router_deployment_rolled);
            let srv = stored_serving(&server)?;
            assert_eq!(
                backend_status(&srv)?.state,
                BackendRolloutState::Serving,
                "backend-a must stay Serving while backend-b drains"
            );
            let backend_b_dep = serving_backend_resource_name(SERVING_NAME, "backend-b");
            let dep_b: k8s_openapi::api::apps::v1::Deployment = server
                .get_stored(&deployments_col(), &backend_b_dep)
                .ok_or("backend-b deployment missing")?;
            assert_eq!(
                dep_b.spec.as_ref().and_then(|s| s.replicas),
                Some(0),
                "drained backend-b must be scaled to 0"
            );
            let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), "router-cm")
                .ok_or("router ConfigMap missing")?;
            let yaml_drained = router_cm
                .data
                .as_ref()
                .and_then(|d| d.get("backends.yaml"))
                .ok_or("backends.yaml missing")?;
            let names_drained: Vec<String> = super::parse_router_backends_yaml(yaml_drained)?
                .iter()
                .filter_map(|e| e.get("name").and_then(serde_json::Value::as_str))
                .map(ToString::to_string)
                .collect();
            assert_eq!(names_drained, vec!["backend-a", "external-fork"]);
            let checksum_drained = stored_router_checksum(&server, "router-cm")?
                .ok_or("checksum missing after drain")?;
            assert_ne!(checksum_drained, checksum_full);
            assert_eq!(checksum_drained, sha256_hex(yaml_drained.as_bytes()));

            let writes = server.writes();
            let cm_idx = writes
                .iter()
                .position(|w| w.path.contains("/configmaps/router-cm"))
                .ok_or("router ConfigMap write missing")?;
            let checksum_idx = writes
                .iter()
                .position(|w| w.method == "PATCH" && w.path.ends_with("/deployments/router-cm"))
                .ok_or("router checksum patch missing")?;
            let dep_b_idx = writes
                .iter()
                .position(|w| w.path.ends_with(&format!("/deployments/{backend_b_dep}")))
                .ok_or("backend-b deployment write missing")?;
            assert!(
                cm_idx < checksum_idx && checksum_idx < dep_b_idx,
                "drain order must be router ConfigMap write -> checksum patch -> backend Deployment scale-down ({cm_idx} < {checksum_idx} < {dep_b_idx})"
            );
        }

        // 5. `backend.router` with seed rates only (both health thresholds unset) omits `health:`,
        //    a label-less Deployment carrying an `FweServing` OwnerReference is rejected as a
        //    `router.deployment` target, and a second `FweServing` pointing at an already-claimed
        //    `router.configMap` or `router.deployment` is rejected without rewriting or rolling.
        {
            let server = MockApiserver::new();
            let mut serving = sample_serving(ServingPhase::Parked, true, 0, None);
            serving.spec.backends[0].router = Some(fwe_operator_api::ServingBackendRouterSpec {
                seed_prefill_tok_per_s: Some(750.0),
                ..Default::default()
            });
            server.seed(&deployments_col(), &sample_router_deployment("router-cm"))?;
            let out = walk_to_first_router_membership(&server, &serving, t0).await?;
            assert!(out.router_updated);
            assert!(out.router_deployment_rolled);
            let router_cm: k8s_openapi::api::core::v1::ConfigMap = server
                .get_stored(&cms_col(), "router-cm")
                .ok_or("router ConfigMap missing")?;
            let yaml = router_cm
                .data
                .as_ref()
                .and_then(|d| d.get("backends.yaml"))
                .ok_or("backends.yaml missing")?;
            assert!(yaml.contains("seed_prefill_tok_per_s: 750"), "{yaml}");
            assert!(
                !yaml.contains("health"),
                "backend with router seeds only must not render an empty `health` block: {yaml}"
            );

            // Seed a label-less Deployment whose `ownerReferences` names an `FweServing`:
            // rejected by the `OwnerReference` branch of `is_serving_backend_deployment`.
            let mut owner_ref_only = sample_router_deployment("owner-ref-backend");
            owner_ref_only.metadata.labels = None;
            owner_ref_only.metadata.owner_references = Some(vec![
                k8s_openapi::apimachinery::pkg::apis::meta::v1::OwnerReference {
                    api_version: format!("{API_GROUP}/{API_VERSION}"),
                    kind: "FweServing".to_string(),
                    name: "other-serving".to_string(),
                    uid: "00000000-0000-0000-0000-000000009999".to_string(),
                    controller: Some(true),
                    block_owner_deletion: Some(true),
                },
            ]);
            server.seed(&deployments_col(), &owner_ref_only)?;
            let mut bad_owner_srv = stored_serving(&server)?;
            if let Some(router) = bad_owner_srv.spec.router.as_mut() {
                router.deployment = Some("owner-ref-backend".to_string());
            }
            let client = server.client();
            let err_owner = reconcile_fweserving(
                &client,
                &bad_owner_srv,
                &ServingReconcileConfig::default(),
                t0 + SignedDuration::from_secs(150),
            )
            .await;
            assert!(
                err_owner.is_err(),
                "Deployment with FweServing OwnerReference (even without labels) must be rejected"
            );
            assert_eq!(
                stored_router_checksum(&server, "owner-ref-backend")?,
                None,
                "rejected target must not be stamped"
            );

            // A second `FweServing` (`other-pool`) pointing at the already-claimed `router-cm`
            // is refused with zero writes to `router-cm` or the router Deployment.
            let mut other_serving = sample_serving(ServingPhase::Canary, true, 0, None);
            other_serving.metadata.name = Some("other-pool".to_string());
            other_serving.metadata.uid = Some("00000000-0000-0000-0000-000000007777".to_string());
            other_serving.spec.backends[0].name = "other-backend".to_string();
            if let Some(router) = other_serving.spec.router.as_mut() {
                router.backend_order = vec!["other-backend".to_string()];
            }
            server.seed(&fweservings_col(), &other_serving)?;
            server.clear_writes();
            let err_shared_cm = reconcile_fweserving(
                &client,
                &other_serving,
                &ServingReconcileConfig::default(),
                t0 + SignedDuration::from_secs(180),
            )
            .await;
            assert!(
                matches!(&err_shared_cm, Err(crate::OperatorError::Reconcile(msg)) if msg.contains("already claimed by FweServing")),
                "shared router.configMap across two FweServings must be refused: {err_shared_cm:?}"
            );
            assert!(
                !server
                    .writes()
                    .iter()
                    .any(|w| w.path.contains("/configmaps/router-cm")),
                "refused second FweServing must not write router-cm"
            );
            assert!(deployment_write_indexes(&server, "router-cm").is_empty());

            // Likewise, a second `FweServing` with its own `router.configMap` (`router-cm-b`)
            // that points `router.deployment` at the already-claimed `router-cm` Deployment is
            // refused before rolling `router-cm`.
            if let Some(router) = other_serving.spec.router.as_mut() {
                router.config_map = "router-cm-b".to_string();
                router.deployment = Some("router-cm".to_string());
                router.backend_order = vec!["other-backend".to_string()];
            }
            server.seed(&fweservings_col(), &other_serving)?;
            reconcile_at(&server, &other_serving, t0, 200).await?;
            mark_named_backend_ready_for(&server, "other-pool", "other-backend")?;
            let other_srv = server
                .get_stored::<FweServing>(&fweservings_col(), "other-pool")
                .ok_or("other-pool missing")?;
            reconcile_at(&server, &other_srv, t0, 210).await?;
            let other_job = serving_canary_job_name("other-pool", "other-backend");
            server.complete_job_with_log(SERVING_NS, &other_job, &pass_report())?;
            let other_srv = server
                .get_stored::<FweServing>(&fweservings_col(), "other-pool")
                .ok_or("other-pool missing")?;
            server.clear_writes();
            let err_shared_dep = reconcile_fweserving(
                &client,
                &other_srv,
                &ServingReconcileConfig::default(),
                t0 + SignedDuration::from_secs(220),
            )
            .await;
            assert!(
                matches!(&err_shared_dep, Err(crate::OperatorError::Reconcile(msg)) if msg.contains("already claimed by FweServing")),
                "shared router.deployment across two FweServings must be refused: {err_shared_dep:?}"
            );
            assert!(deployment_write_indexes(&server, "router-cm").is_empty());
        }

        Ok(())
    }

    fn mark_named_backend_ready_for(
        server: &MockApiserver,
        serving_name: &str,
        backend_name: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dep_name = serving_backend_resource_name(serving_name, backend_name);
        let mut dep: k8s_openapi::api::apps::v1::Deployment = server
            .get_stored(&deployments_col(), &dep_name)
            .ok_or_else(|| "deployment missing".to_string())?;
        let generation = dep.metadata.generation.unwrap_or(1);
        dep.status = Some(DeploymentStatus {
            observed_generation: Some(generation),
            ready_replicas: Some(1),
            updated_replicas: Some(1),
            replicas: Some(1),
            ..Default::default()
        });
        server.seed(&deployments_col(), &dep)?;
        Ok(())
    }
}
