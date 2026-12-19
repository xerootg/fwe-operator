//! `FweServing` Kubernetes manifest templates (`ConfigMap`, `Service`, `Deployment`) and
//! offline break-glass / GitOps `render` bundle loader.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};

use fwe_operator_api::{
    API_GROUP, API_VERSION, ComputeKind, ConditionStatus, FweExpertPlacement, FweModel, FweNode,
    FweServing, FweServingSpec, GpuVendor, ModelNodeRootSpec, ServingBackendSpec, ServingPhase,
    ServingRemoteBoxEndpointSpec, ServingRemoteTierSpec, ServingTolerationSpec, all_crds,
};
use fwe_place::MIB;
use k8s_openapi::api::apps::v1::{Deployment, DeploymentSpec, DeploymentStrategy};
use k8s_openapi::api::core::v1::{
    Affinity, Capabilities, ConfigMap, ConfigMapProjection, ConfigMapVolumeSource, Container,
    ContainerPort, EnvVar, EnvVarSource, ExecAction, HTTPGetAction, HostPathVolumeSource,
    KeyToPath, Lifecycle, LifecycleHandler, NodeAffinity, NodeSelector, NodeSelectorRequirement,
    NodeSelectorTerm, PodSpec, PodTemplateSpec, Probe, ProjectedVolumeSource, ResourceRequirements,
    SecretKeySelector, SecretVolumeSource, SecurityContext, Service, ServicePort, ServiceSpec,
    Toleration, Volume, VolumeMount, VolumeProjection,
};
use k8s_openapi::apimachinery::pkg::api::resource::Quantity;
use k8s_openapi::apimachinery::pkg::apis::meta::v1::{LabelSelector, ObjectMeta, OwnerReference};
use k8s_openapi::apimachinery::pkg::util::intstr::IntOrString;
use kube::{Resource, ResourceExt};
use serde::Serialize;
use serde_json::Value;
use thiserror::Error;

use crate::model::{
    normalize_sha256, validate_absolute_host_path as validate_model_host_path,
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
        let golds_name = backend.canary.golds.as_str();
        let data = gold_cm.data.as_ref();
        let Some(cm_order_raw) = data.and_then(|d| d.get("order_id").or_else(|| d.get("orderId")))
        else {
            return Err(ServingRenderError::GoldConfigMapMismatch {
                backend: b_name.to_string(),
                golds: golds_name.to_string(),
                detail: "gold ConfigMap must declare `order_id` and `model_sha256`".to_string(),
            });
        };
        let Some(cm_sha_raw) =
            data.and_then(|d| d.get("model_sha256").or_else(|| d.get("modelSha256")))
        else {
            return Err(ServingRenderError::GoldConfigMapMismatch {
                backend: b_name.to_string(),
                golds: golds_name.to_string(),
                detail: "gold ConfigMap must declare `order_id` and `model_sha256`".to_string(),
            });
        };

        let cm_order = cm_order_raw.trim();
        if cm_order != backend.canary.order_id {
            return Err(ServingRenderError::OrderMismatch {
                backend: b_name.to_string(),
                node: backend.node.clone(),
                canary_order_id: backend.canary.order_id.clone(),
                node_order_id: cm_order.to_string(),
                detail: format!("gold ConfigMap `{golds_name}` declares order_id `{cm_order}`"),
            });
        }
        let primary_sha = normalize_sha256(&model.spec.files[0].sha256).map_err(|err| {
            ServingRenderError::InvalidModel {
                model: model_name.clone(),
                detail: err.to_string(),
            }
        })?;
        let cm_sha = normalize_sha256(cm_sha_raw.trim()).map_err(|_| {
            ServingRenderError::GoldConfigMapMismatch {
                backend: b_name.to_string(),
                golds: golds_name.to_string(),
                detail: format!(
                    "invalid 64-hex `model_sha256` `{}` in gold ConfigMap",
                    cm_sha_raw.trim()
                ),
            }
        })?;
        if cm_sha != primary_sha {
            return Err(ServingRenderError::GoldConfigMapMismatch {
                backend: b_name.to_string(),
                golds: golds_name.to_string(),
                detail: format!(
                    "gold ConfigMap `model_sha256` `{cm_sha}` does not match FweModel `{model_name}` primary shard sha256 `{primary_sha}`"
                ),
            });
        }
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use fwe_operator_api::{API_GROUP, API_VERSION, ServingPhase};

    use super::{
        ServingRenderError, is_dns1123_label, load_render_bundle, render_remote_conf,
        render_serving, render_serving_from_path, serving_backend_resource_name,
        serving_remote_config_map_name,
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
}
