//! `FweModel` verification `Job` template, output parsers (`fwe inspect-gguf`, `fwe verify-store`,
//! per-file `sha256` with `(sizeBytes, mtimeUnix)` memoisation), and single-Job-per-node controller.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use fwe_operator_api::{
    API_GROUP, Condition, ConditionStatus, FweModel, FweModelSpec, FweModelStatus, ModelFileMemo,
    ModelNodeRootSpec, ModelNodeVerificationStatus, ModelRoutedLayerLayout, ModelSnapshotStatus,
};
use fwe_place::{PlaceError, RoutedLayer, layers_from_gguf_shards, layers_from_k3xs_json};
use jiff::{SignedDuration, Timestamp};
use k8s_openapi::api::batch::v1::{Job, JobSpec};
use k8s_openapi::api::core::v1::{
    Affinity, ConfigMap, Container, EnvVar, HostPathVolumeSource, Node, NodeAffinity, NodeSelector,
    NodeSelectorRequirement, NodeSelectorTerm, Pod, PodSpec, PodTemplateSpec, Toleration, Volume,
    VolumeMount,
};
use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, OwnerReference};
use kube::api::{Api, DeleteParams, ListParams, LogParams, Patch, PatchParams, PostParams};
use kube::{Client, Resource, ResourceExt};
use serde::{Deserialize, Serialize};
use serde_json::json;
use thiserror::Error;

use crate::OperatorError;

/// Condition type set on [`FweModelStatus`] when all declared node roots have passed verification.
pub const CONDITION_VERIFIED: &str = "Verified";

/// Container name inside operator-managed `FweModel` verification `Job` pods.
pub const VERIFY_CONTAINER_NAME: &str = "verify-model";

/// Default retry cooldown in seconds after a failed verification `Job` when neither `FweModel.spec`
/// nor observed file `(size, mtime)` stats have changed (`300` seconds = 5 minutes).
pub const DEFAULT_VERIFY_RETRY_INTERVAL_SECS: i64 = 300;

/// Default Kubernetes `JobSpec.activeDeadlineSeconds` for multi-hundred-gigabyte model verification.
pub const DEFAULT_VERIFY_ACTIVE_DEADLINE_SECS: i64 = 3_600;

const FIELD_MANAGER: &str = "fwe-operator";
const MAX_VERIFY_POD_LOG_BYTES: usize = 1_048_576;
const VERIFY_POD_LOG_TAIL_LINES: i64 = 256;

/// Label key recording the sanitized target node name on verification `Job`s.
#[must_use]
pub fn label_node_key() -> String {
    format!("{API_GROUP}/node")
}

/// Label key recording the sanitized owning `FweModel` name on verification `Job`s.
#[must_use]
pub fn label_model_key() -> String {
    format!("{API_GROUP}/model")
}

/// Annotation key recording the exact unmutated target node name on verification `Job`s.
#[must_use]
pub fn annotation_node_name_key() -> String {
    format!("{API_GROUP}/node-name")
}

/// Annotation key recording the exact unmutated owning `FweModel` name on verification `Job`s.
#[must_use]
pub fn annotation_model_name_key() -> String {
    format!("{API_GROUP}/model-name")
}

/// Annotation key recording the canonical `(FweModelSpec, ModelNodeRootSpec)` FNV-1a digest on verification `Job`s.
#[must_use]
pub fn annotation_spec_digest_key() -> String {
    format!("{API_GROUP}/spec-digest")
}

/// Annotation key recording the observed `NodeStatSnapshot` FNV-1a digest when a verification `Job` was scheduled.
#[must_use]
pub fn annotation_stats_digest_key() -> String {
    format!("{API_GROUP}/stats-digest")
}

/// Errors produced when validating `FweModel` specs, building verify `Job`s, or parsing pod output.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModelVerifyError {
    /// Invalid SHA-256 hex digest (expected 64 ASCII hexadecimal characters).
    #[error("invalid sha256 digest `{0}` (expected 64 hexadecimal characters)")]
    InvalidSha256(String),

    /// Invalid or inconsistent `FweModel.spec` field.
    #[error("invalid FweModel spec: {0}")]
    InvalidSpec(String),

    /// Malformed verify `Job` JSON report line.
    #[error("invalid model verification report JSON: {0}")]
    InvalidReportJson(String),

    /// `fwe verify-store` output did not contain a valid `verify-store OK:` summary line.
    #[error("invalid `fwe verify-store` output: {0}")]
    InvalidVerifyStoreOutput(String),

    /// `fwe inspect-gguf` output did not contain a valid `GGUF v2`/`v3` summary line.
    #[error("invalid `fwe inspect-gguf` output: {0}")]
    InvalidInspectGgufOutput(String),

    /// Digest mismatch between observed file SHA-256 and `FweModel.spec`.
    #[error("sha256 mismatch for `{path}` on node `{node}`: expected {expected}, got {actual}")]
    DigestMismatch {
        /// Node name where the mismatch occurred.
        node: String,
        /// Relative file path within the root.
        path: String,
        /// Expected lowercase hex SHA-256 digest from `FweModel.spec`.
        expected: String,
        /// Observed lowercase hex SHA-256 digest reported by the verify `Job`.
        actual: String,
    },

    /// Required (`optional: false`) warm-restore snapshot file was absent on the node.
    #[error("missing required snapshot `{path}` on node `{node}`")]
    MissingRequiredSnapshot {
        /// Node name where the snapshot was missing.
        node: String,
        /// Relative snapshot path.
        path: String,
    },
}

/// Controller configuration for [`reconcile_fwemodel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelReconcileConfig {
    /// Container image providing `fwe inspect-gguf`, `fwe verify-store`, `stat`, and `sha256sum`.
    pub verify_image: String,
    /// Minimum seconds before retrying a failed verification `Job` when spec and stats are unchanged.
    pub verify_retry_interval_secs: i64,
    /// Maximum runtime (`activeDeadlineSeconds`) allowed for a model verification `Job`.
    pub verify_active_deadline_secs: i64,
    /// Nodes on which new verification `Job`s may be scheduled. `None` verifies every declared
    /// root; `Some(set)` defers any root whose node is missing from the set (for example a
    /// parked/idle node with no active `FweServing` or `FweExpertPlacement` requiring it).
    pub eligible_nodes: Option<BTreeSet<String>>,
}

impl ModelReconcileConfig {
    /// Creates a model controller configuration with default 5-minute retry backoff and 1-hour deadline.
    #[must_use]
    pub fn new(verify_image: impl Into<String>) -> Self {
        Self {
            verify_image: verify_image.into(),
            verify_retry_interval_secs: DEFAULT_VERIFY_RETRY_INTERVAL_SECS,
            verify_active_deadline_secs: DEFAULT_VERIFY_ACTIVE_DEADLINE_SECS,
            eligible_nodes: None,
        }
    }

    /// Restricts new verification `Job`s to `nodes` (see [`ModelReconcileConfig::eligible_nodes`]).
    #[must_use]
    pub fn with_eligible_nodes(mut self, nodes: BTreeSet<String>) -> Self {
        self.eligible_nodes = Some(nodes);
        self
    }
}

/// Action summary returned by [`reconcile_fwemodel`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelReconcileOutcome {
    /// Verification `Job` names newly created during this reconcile call.
    pub scheduled_jobs: Vec<String>,
    /// Verification `Job` names still actively running or terminating for this `FweModel`.
    pub running_jobs: Vec<String>,
    /// Verification `Job` names whose successful reports were ingested during this reconcile call.
    pub completed_jobs: Vec<String>,
    /// Verification `Job` names `(job_name, reason)` that failed during this reconcile call.
    pub failed_jobs: Vec<(String, String)>,
    /// Target nodes skipped on this tick due to per-node single-Job concurrency, node readiness, or retry backoff.
    pub deferred_nodes: Vec<String>,
    /// `(root.node, wall-clock seconds)` for verification `Job`s newly ingested this reconcile
    /// call whose `status` carried valid `startTime`/`completionTime` values.
    pub completed_durations: Vec<(String, f64)>,
    /// Whether all declared roots in `FweModel.spec.roots` are verified at the end of this reconcile call.
    pub all_verified: bool,
}

/// Observed `(size_bytes, mtime_unix)` file stat snapshot on a node used to trigger re-verification
/// without waiting when a local file is replaced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NodeStatSnapshot {
    /// Map from relative `ModelFileSpec.path` to `(size_bytes, mtime_unix)`.
    pub files: BTreeMap<String, (u64, i64)>,
    /// Observed `(size_bytes, mtime_unix)` of `ModelStoreSpec.path` when `spec.store` is configured.
    pub store: Option<(u64, i64)>,
    /// Observed snapshot stat (`Some(Some((size, mtime)))` when present, `Some(None)` when absent, `None` when unobserved).
    pub snapshot: Option<Option<(u64, i64)>>,
}

/// Structured single-line JSON payload emitted at the end of a model verification `Job` pod log.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyJobReport {
    /// Target node name verified by the `Job`.
    pub node: String,
    /// Optional pod-side timestamp (ignored in favor of the controller's monotonic `now` clock).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<String>,
    /// Per-file `(path, sha256, sizeBytes, mtimeUnix)` verification results.
    pub files: Vec<ModelFileMemo>,
    /// Store `(path, sha256, sizeBytes, mtimeUnix)` verification result when `spec.store` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<ModelFileMemo>,
    /// Snapshot presence and stat metadata when `spec.snapshot` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<ModelSnapshotStatus>,
    /// Captured stdout from `fwe inspect-gguf`.
    pub inspect_gguf_stdout: String,
    /// Captured stdout from `fwe verify-store` when `spec.store` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_store_stdout: Option<String>,
    /// Optional routed-expert layer geometry extracted from GGUF headers or K3XS `.json` sidecar.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routed_layers: Vec<ModelRoutedLayerLayout>,
}

/// Parsed summary of `fwe verify-store` stdout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedVerifyStore {
    /// Number of byte-equal expert records verified.
    pub records: u64,
    /// Number of MoE layers verified.
    pub layers: u32,
    /// Total verified expert payload bytes.
    pub bytes: u64,
    /// Exact trimmed `verify-store OK: ...` summary line.
    pub summary_line: String,
}

/// Parsed summary of `fwe inspect-gguf` stdout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedInspectGguf {
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Number of GGUF shards opened by `ShardedGgufFile`.
    pub shards: u32,
    /// Total tensor count across all shards.
    pub tensors: u64,
    /// Human-readable GGUF tensor/type summary recorded in `FweModelStatus.nodes[].ggufTypes`.
    pub summary_line: String,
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

/// Validates and normalizes a 64-character lowercase hexadecimal SHA-256 digest.
pub fn normalize_sha256(raw: &str) -> Result<String, ModelVerifyError> {
    if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ModelVerifyError::InvalidSha256(raw.to_string()));
    }
    Ok(raw.to_ascii_lowercase())
}

/// Validates a relative artifact file path (`files[].path`, `store.path`, `snapshot.path`),
/// rejecting empty paths, absolute paths, `.` / `..` traversal, control characters, and shell metacharacters.
pub fn validate_relative_artifact_path(path: &str) -> Result<(), ModelVerifyError> {
    if path.is_empty() || path.len() > 255 {
        return Err(ModelVerifyError::InvalidSpec(format!(
            "artifact path `{path}` must be 1..=255 bytes"
        )));
    }
    if path.starts_with('/') || path.ends_with('/') {
        return Err(ModelVerifyError::InvalidSpec(format!(
            "artifact path `{path}` must be relative without leading or trailing `/`"
        )));
    }
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(ModelVerifyError::InvalidSpec(format!(
                "artifact path `{path}` contains an invalid `.` / `..` or empty segment"
            )));
        }
        if !segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
        {
            return Err(ModelVerifyError::InvalidSpec(format!(
                "artifact path `{path}` contains unsupported characters outside `[A-Za-z0-9._+-/]`"
            )));
        }
    }
    Ok(())
}

/// Validates a host directory path (`hostPath`, `storeHostPath`, `snapshotHostPath`).
pub fn validate_absolute_host_path(path: &str) -> Result<(), ModelVerifyError> {
    if !path.starts_with('/') || path == "/" || path.len() > 512 {
        return Err(ModelVerifyError::InvalidSpec(format!(
            "hostPath `{path}` must be a non-root absolute directory path (`<= 512` bytes)"
        )));
    }
    if path.ends_with('/') {
        return Err(ModelVerifyError::InvalidSpec(format!(
            "hostPath `{path}` must not end with a trailing `/`"
        )));
    }
    if path.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(ModelVerifyError::InvalidSpec(format!(
            "hostPath `{path}` contains control characters"
        )));
    }
    for segment in path[1..].split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(ModelVerifyError::InvalidSpec(format!(
                "hostPath `{path}` contains an empty, `.`, or `..` path segment"
            )));
        }
    }
    Ok(())
}

/// Validates all structural invariants on an [`FweModelSpec`].
pub fn validate_fwemodel_spec(spec: &FweModelSpec) -> Result<(), ModelVerifyError> {
    if spec.quant.is_empty()
        || spec.quant != spec.quant.trim()
        || spec.quant.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(ModelVerifyError::InvalidSpec(
            "`spec.quant` must be a non-empty trimmed string without control characters"
                .to_string(),
        ));
    }
    if spec.files.is_empty() {
        return Err(ModelVerifyError::InvalidSpec(
            "`spec.files` must declare at least one GGUF shard".to_string(),
        ));
    }

    let mut seen_files = BTreeSet::new();
    for file in &spec.files {
        validate_relative_artifact_path(&file.path)?;
        let _ = normalize_sha256(&file.sha256)?;
        if !seen_files.insert(file.path.as_str()) {
            return Err(ModelVerifyError::InvalidSpec(format!(
                "duplicate file path `{}` in `spec.files`",
                file.path
            )));
        }
    }

    if let Some(store) = &spec.store {
        validate_relative_artifact_path(&store.path)?;
        let _ = normalize_sha256(&store.sha256)?;
    }

    if let Some(snapshot) = &spec.snapshot {
        validate_relative_artifact_path(&snapshot.path)?;
    }

    let mut seen_nodes = BTreeSet::new();
    for root in &spec.roots {
        if root.node.is_empty()
            || root.node != root.node.trim()
            || root.node.bytes().any(|b| b < 0x20 || b == 0x7f)
        {
            return Err(ModelVerifyError::InvalidSpec(
                "`spec.roots[].node` must be a non-empty trimmed node name".to_string(),
            ));
        }
        if !seen_nodes.insert(root.node.as_str()) {
            return Err(ModelVerifyError::InvalidSpec(format!(
                "duplicate node `{}` in `spec.roots`",
                root.node
            )));
        }
        validate_absolute_host_path(&root.host_path)?;
        match (&spec.store, root.store_host_path.as_deref()) {
            (Some(_), Some(store_dir)) => validate_absolute_host_path(store_dir)?,
            (Some(_), None) => {
                return Err(ModelVerifyError::InvalidSpec(format!(
                    "root for node `{}` is missing `storeHostPath` required by `spec.store`",
                    root.node
                )));
            }
            (None, Some(store_dir)) => validate_absolute_host_path(store_dir)?,
            (None, None) => {}
        }
        if let Some(snap_dir) = root.snapshot_host_path.as_deref() {
            validate_absolute_host_path(snap_dir)?;
        }
    }
    Ok(())
}

/// Converts `fwe_place` [`RoutedLayer`] maps into [`ModelRoutedLayerLayout`] entries for [`FweModelStatus`].
#[must_use]
pub fn routed_layers_to_status(layers: &BTreeMap<u32, RoutedLayer>) -> Vec<ModelRoutedLayerLayout> {
    layers
        .values()
        .map(|lay| {
            let types = lay.types();
            let sizes = lay.part_bytes();
            ModelRoutedLayerLayout {
                layer: lay.layer(),
                n_experts: lay.n_expert(),
                gate_type: types[0],
                up_type: types[1],
                down_type: types[2],
                gate_bytes: sizes[0],
                up_bytes: sizes[1],
                down_bytes: sizes[2],
            }
        })
        .collect()
}

/// Extracts [`ModelRoutedLayerLayout`] entries from a K3XS `.json` sidecar document.
pub fn routed_layers_from_k3xs_json(
    sidecar_json: &str,
) -> Result<Vec<ModelRoutedLayerLayout>, PlaceError> {
    let layers = layers_from_k3xs_json(sidecar_json)?;
    Ok(routed_layers_to_status(&layers))
}

/// Extracts [`ModelRoutedLayerLayout`] entries from in-memory GGUF v2/v3 shard headers.
pub fn routed_layers_from_gguf_shards(
    shards: &[&[u8]],
) -> Result<Vec<ModelRoutedLayerLayout>, PlaceError> {
    let report = layers_from_gguf_shards(shards)?;
    Ok(routed_layers_to_status(report.layers()))
}

fn validate_routed_layers(
    layers: &[ModelRoutedLayerLayout],
) -> Result<Vec<ModelRoutedLayerLayout>, ModelVerifyError> {
    let mut seen = BTreeSet::new();
    let mut sorted = layers.to_vec();
    sorted.sort_by_key(|l| l.layer);
    for lay in &sorted {
        if !seen.insert(lay.layer) {
            return Err(ModelVerifyError::InvalidReportJson(format!(
                "duplicate routed layer `{}` in verification report",
                lay.layer
            )));
        }
        if lay.n_experts == 0 {
            return Err(ModelVerifyError::InvalidReportJson(format!(
                "routed layer `{}` reported zero experts",
                lay.layer
            )));
        }
        if lay.gate_bytes == 0 || lay.up_bytes == 0 || lay.down_bytes == 0 {
            return Err(ModelVerifyError::InvalidReportJson(format!(
                "routed layer `{}` reported zero matrix slice bytes",
                lay.layer
            )));
        }
        if lay
            .gate_bytes
            .checked_add(lay.up_bytes)
            .and_then(|s| s.checked_add(lay.down_bytes))
            .is_none()
        {
            return Err(ModelVerifyError::InvalidReportJson(format!(
                "routed layer `{}` record byte sum overflowed u64",
                lay.layer
            )));
        }
    }
    Ok(sorted)
}

/// Parses `fwe verify-store` stdout (`verify-store OK: layout equals the GGUF plan; <R> records in <L> layers byte-equal (<B> bytes)`).
pub fn parse_verify_store_output(stdout: &str) -> Result<ParsedVerifyStore, ModelVerifyError> {
    for line in stdout.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("verify-store OK:") else {
            continue;
        };
        let after_semi = rest
            .split_once(';')
            .map_or_else(|| rest.trim(), |(_, r)| r.trim());
        let tokens: Vec<&str> = after_semi.split_ascii_whitespace().collect();
        if tokens.len() >= 8
            && tokens[1] == "records"
            && tokens[2] == "in"
            && tokens[4] == "layers"
            && tokens[5] == "byte-equal"
            && tokens[7].starts_with("bytes)")
        {
            let records = tokens[0].parse::<u64>().map_err(|e| {
                ModelVerifyError::InvalidVerifyStoreOutput(format!("bad records count: {e}"))
            })?;
            let layers = tokens[3].parse::<u32>().map_err(|e| {
                ModelVerifyError::InvalidVerifyStoreOutput(format!("bad layers count: {e}"))
            })?;
            let Some(bytes_tok) = tokens[6].strip_prefix('(') else {
                return Err(ModelVerifyError::InvalidVerifyStoreOutput(
                    "missing `(` before byte count".to_string(),
                ));
            };
            let bytes = bytes_tok.parse::<u64>().map_err(|e| {
                ModelVerifyError::InvalidVerifyStoreOutput(format!("bad byte count: {e}"))
            })?;
            if records == 0 || layers == 0 || bytes == 0 {
                return Err(ModelVerifyError::InvalidVerifyStoreOutput(
                    "records, layers, and bytes must all be positive".to_string(),
                ));
            }
            return Ok(ParsedVerifyStore {
                records,
                layers,
                bytes,
                summary_line: trimmed.to_string(),
            });
        }
        return Err(ModelVerifyError::InvalidVerifyStoreOutput(format!(
            "malformed `verify-store OK:` line `{trimmed}`"
        )));
    }
    Err(ModelVerifyError::InvalidVerifyStoreOutput(
        "missing `verify-store OK:` summary line".to_string(),
    ))
}

/// Parses `fwe inspect-gguf` stdout (`GGUF v3 (<S> shard(s)): <T> tensors ...`).
pub fn parse_inspect_gguf_output(stdout: &str) -> Result<ParsedInspectGguf, ModelVerifyError> {
    let mut tensor_types_detail: Option<String> = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(detail) = trimmed.strip_prefix("gguf_types:") {
            let clean = detail.trim();
            if !clean.is_empty() {
                tensor_types_detail = Some(clean.to_string());
            }
            continue;
        }
        let (version, rest) = if let Some(r) = trimmed.strip_prefix("GGUF v3 (") {
            (3_u32, r)
        } else if let Some(r) = trimmed.strip_prefix("GGUF v2 (") {
            (2_u32, r)
        } else {
            continue;
        };
        let Some((shard_part, after_paren)) = rest.split_once("):") else {
            return Err(ModelVerifyError::InvalidInspectGgufOutput(format!(
                "missing `):` in GGUF summary line `{trimmed}`"
            )));
        };
        let mut shard_tokens = shard_part.split_ascii_whitespace();
        let Some(shards_str) = shard_tokens.next() else {
            return Err(ModelVerifyError::InvalidInspectGgufOutput(format!(
                "missing shard count in `{trimmed}`"
            )));
        };
        if shard_tokens.next() != Some("shard(s)") || shard_tokens.next().is_some() {
            return Err(ModelVerifyError::InvalidInspectGgufOutput(format!(
                "expected `<N> shard(s)` in `{trimmed}`"
            )));
        }
        let shards = shards_str.parse::<u32>().map_err(|e| {
            ModelVerifyError::InvalidInspectGgufOutput(format!("bad shard count: {e}"))
        })?;
        let mut after_tokens = after_paren.trim().split_ascii_whitespace();
        let Some(tensors_str) = after_tokens.next() else {
            return Err(ModelVerifyError::InvalidInspectGgufOutput(format!(
                "missing tensor count in `{trimmed}`"
            )));
        };
        let Some(tensors_word) = after_tokens.next() else {
            return Err(ModelVerifyError::InvalidInspectGgufOutput(format!(
                "missing `tensors` keyword in `{trimmed}`"
            )));
        };
        if tensors_word != "tensors" && tensors_word != "tensors," {
            return Err(ModelVerifyError::InvalidInspectGgufOutput(format!(
                "expected `<T> tensors` in `{trimmed}`"
            )));
        }
        let tensors = tensors_str.parse::<u64>().map_err(|e| {
            ModelVerifyError::InvalidInspectGgufOutput(format!("bad tensor count: {e}"))
        })?;
        if shards == 0 || tensors == 0 {
            return Err(ModelVerifyError::InvalidInspectGgufOutput(
                "shard count and tensor count must both be positive".to_string(),
            ));
        }
        let summary_line = match tensor_types_detail {
            Some(types) => format!("{types} ({trimmed})"),
            None => trimmed.to_string(),
        };
        return Ok(ParsedInspectGguf {
            version,
            shards,
            tensors,
            summary_line,
        });
    }
    Err(ModelVerifyError::InvalidInspectGgufOutput(
        "missing `GGUF v2/v3 (<N> shard(s)):` summary line".to_string(),
    ))
}

/// Parses a [`VerifyJobReport`] from container logs, tolerating non-JSON diagnostic stderr lines
/// emitted before or after the single JSON stdout report line while rejecting ambiguous multi-JSON logs.
pub fn parse_verify_job_report_from_logs(raw: &str) -> Result<VerifyJobReport, ModelVerifyError> {
    if raw.len() > MAX_VERIFY_POD_LOG_BYTES {
        return Err(ModelVerifyError::InvalidReportJson(format!(
            "verify pod log size {} exceeds {} byte limit",
            raw.len(),
            MAX_VERIFY_POD_LOG_BYTES
        )));
    }

    let mut matched: Option<VerifyJobReport> = None;
    let mut last_json_err: Option<String> = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        match serde_json::from_str::<VerifyJobReport>(trimmed) {
            Ok(report) => {
                if matched.is_some() {
                    return Err(ModelVerifyError::InvalidReportJson(
                        "multiple JSON verification report lines found in pod log".to_string(),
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
        None => Err(ModelVerifyError::InvalidReportJson(
            last_json_err
                .unwrap_or_else(|| "no JSON verification report line found in pod log".to_string()),
        )),
    }
}

/// Computes a deterministic 16-hex FNV-1a digest of an observed [`NodeStatSnapshot`].
#[must_use]
pub fn stat_snapshot_digest(stats: &NodeStatSnapshot) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_feed_len_prefixed(&mut hash, &stats.files.len().to_string());
    for (path, &(sz, mt)) in &stats.files {
        fnv1a_feed_len_prefixed(&mut hash, path);
        fnv1a_feed_len_prefixed(&mut hash, &sz.to_string());
        fnv1a_feed_len_prefixed(&mut hash, &mt.to_string());
    }
    match stats.store {
        Some((sz, mt)) => {
            fnv1a_feed_len_prefixed(&mut hash, "store:some");
            fnv1a_feed_len_prefixed(&mut hash, &sz.to_string());
            fnv1a_feed_len_prefixed(&mut hash, &mt.to_string());
        }
        None => fnv1a_feed_len_prefixed(&mut hash, "store:none"),
    }
    match stats.snapshot {
        None => fnv1a_feed_len_prefixed(&mut hash, "snap:unobserved"),
        Some(None) => fnv1a_feed_len_prefixed(&mut hash, "snap:absent"),
        Some(Some((sz, mt))) => {
            fnv1a_feed_len_prefixed(&mut hash, "snap:present");
            fnv1a_feed_len_prefixed(&mut hash, &sz.to_string());
            fnv1a_feed_len_prefixed(&mut hash, &mt.to_string());
        }
    }
    format!("{hash:016x}")
}

/// Checks whether `existing_status` for `root.node` is verified, matches the root's host directory
/// paths, matches every declared file (in exact order), store, and required snapshot in `model.spec`,
/// and (when `current_stats` is supplied) matches every recorded `(size_bytes, mtime_unix)` memo.
#[must_use]
pub fn node_verification_is_fresh(
    model: &FweModel,
    root: &ModelNodeRootSpec,
    existing_status: Option<&ModelNodeVerificationStatus>,
    current_stats: Option<&NodeStatSnapshot>,
) -> bool {
    let Some(node_st) = existing_status else {
        return false;
    };
    if !node_st.verified || node_st.node != root.node {
        return false;
    }
    if node_st.host_path.as_deref() != Some(root.host_path.as_str()) {
        return false;
    }
    if model.spec.store.is_some() && node_st.store_host_path != root.store_host_path {
        return false;
    }
    if model.spec.snapshot.is_some() {
        let want_snap_dir = root
            .snapshot_host_path
            .as_deref()
            .or(root.store_host_path.as_deref())
            .unwrap_or(&root.host_path);
        let got_snap_dir = node_st
            .snapshot_host_path
            .as_deref()
            .or(node_st.store_host_path.as_deref())
            .or(node_st.host_path.as_deref());
        if got_snap_dir != Some(want_snap_dir) {
            return false;
        }
    }
    if node_st
        .gguf_types
        .as_deref()
        .unwrap_or("")
        .trim()
        .is_empty()
    {
        return false;
    }
    if node_st.files.len() != model.spec.files.len() {
        return false;
    }

    for (spec_file, memo) in model.spec.files.iter().zip(&node_st.files) {
        if memo.path != spec_file.path {
            return false;
        }
        let Ok(want_sha) = normalize_sha256(&spec_file.sha256) else {
            return false;
        };
        let Ok(got_sha) = normalize_sha256(&memo.sha256) else {
            return false;
        };
        if got_sha != want_sha {
            return false;
        }
        if let Some(stats) = current_stats {
            let Some(&(sz, mt)) = stats.files.get(&spec_file.path) else {
                return false;
            };
            if memo.size_bytes != sz || memo.mtime_unix != mt {
                return false;
            }
        }
    }

    match (&model.spec.store, &node_st.store) {
        (None, None) => {}
        (Some(spec_store), Some(memo)) => {
            let Ok(want_sha) = normalize_sha256(&spec_store.sha256) else {
                return false;
            };
            let Ok(got_sha) = normalize_sha256(&memo.sha256) else {
                return false;
            };
            if memo.path != spec_store.path
                || got_sha != want_sha
                || node_st
                    .store_verify
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .is_empty()
            {
                return false;
            }
            if let Some(stats) = current_stats {
                let Some((sz, mt)) = stats.store else {
                    return false;
                };
                if memo.size_bytes != sz || memo.mtime_unix != mt {
                    return false;
                }
            }
        }
        _ => return false,
    }

    match (&model.spec.snapshot, &node_st.snapshot) {
        (None, None) => true,
        (Some(spec_snap), Some(snap_st)) => {
            if snap_st.path != spec_snap.path {
                return false;
            }
            if !spec_snap.optional && !snap_st.present {
                return false;
            }
            if let Some(stats) = current_stats
                && let Some(obs_snap) = stats.snapshot
            {
                match (obs_snap, snap_st.present) {
                    (None, false) => {}
                    (Some((sz, mt)), true) => {
                        if snap_st.size_bytes != Some(sz) || snap_st.mtime_unix != Some(mt) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            true
        }
        _ => false,
    }
}

fn is_valid_k8s_label_value(val: &str) -> bool {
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

fn sanitize_label_value(raw: &str, fallback_prefix: &str) -> String {
    if is_valid_k8s_label_value(raw) {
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

/// Computes a deterministic, collision-free Kubernetes `Job` name (`<= 63` DNS-1123 label chars)
/// for verifying `(model_name, node_name)`.
///
/// Length-prefixed FNV-1a hashing guarantees pairs such as `("model-a", "b-node")` and
/// `("model", "a-b-node")` never collide in the same namespace.
#[must_use]
pub fn verify_job_name(model_name: &str, node_name: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_feed_len_prefixed(&mut hash, model_name);
    fnv1a_feed_len_prefixed(&mut hash, node_name);
    let suffix = format!("{hash:016x}");

    let m_frag = sanitize_dns_fragment(model_name, 17);
    let n_frag = sanitize_dns_fragment(node_name, 15);
    match (m_frag.is_empty(), n_frag.is_empty()) {
        (false, false) => format!("fwe-verify-{m_frag}-{n_frag}-{suffix}"),
        (false, true) => format!("fwe-verify-{m_frag}-{suffix}"),
        (true, false) => format!("fwe-verify-{n_frag}-{suffix}"),
        (true, true) => format!("fwe-verify-{suffix}"),
    }
}

/// Computes a deterministic 16-hex digest of the verification inputs for `(spec, root)` so an
/// in-flight or finished verify `Job` created for a superseded `FweModel.spec` is never ingested.
#[must_use]
pub fn spec_root_digest(spec: &FweModelSpec, root: &ModelNodeRootSpec) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let family_tag = match spec.family {
        fwe_operator_api::ModelFamily::Glm5 => "glm5",
        fwe_operator_api::ModelFamily::Qwen35 => "qwen35",
        fwe_operator_api::ModelFamily::Qwen4 => "qwen4",
    };
    fnv1a_feed_len_prefixed(&mut hash, family_tag);
    fnv1a_feed_len_prefixed(&mut hash, &spec.quant);
    fnv1a_feed_len_prefixed(&mut hash, &root.node);
    fnv1a_feed_len_prefixed(&mut hash, &root.host_path);
    fnv1a_feed_len_prefixed(&mut hash, root.store_host_path.as_deref().unwrap_or(""));
    fnv1a_feed_len_prefixed(&mut hash, root.snapshot_host_path.as_deref().unwrap_or(""));

    for f in &spec.files {
        fnv1a_feed_len_prefixed(&mut hash, &f.path);
        fnv1a_feed_len_prefixed(&mut hash, &f.sha256.to_ascii_lowercase());
    }
    if let Some(store) = &spec.store {
        fnv1a_feed_len_prefixed(&mut hash, "store");
        fnv1a_feed_len_prefixed(&mut hash, &store.path);
        fnv1a_feed_len_prefixed(&mut hash, &store.sha256.to_ascii_lowercase());
    }
    if let Some(snap) = &spec.snapshot {
        fnv1a_feed_len_prefixed(&mut hash, "snapshot");
        fnv1a_feed_len_prefixed(&mut hash, &snap.path);
        fnv1a_feed_len_prefixed(&mut hash, if snap.optional { "opt" } else { "req" });
    }
    format!("{hash:016x}")
}

fn is_system_node_taint_key(key: &str) -> bool {
    key.starts_with("node.kubernetes.io/") || key.starts_with("node.cloudprovider.kubernetes.io/")
}

fn cluster_node_is_schedulable_for_verify(cluster_node: Option<&Node>) -> bool {
    let Some(node) = cluster_node else {
        return false;
    };
    if let Some(spec) = node.spec.as_ref() {
        if spec.unschedulable == Some(true) {
            return false;
        }
        if let Some(taints) = spec.taints.as_ref()
            && taints.iter().any(|t| {
                is_system_node_taint_key(&t.key)
                    && matches!(t.effect.as_str(), "NoSchedule" | "NoExecute")
            })
        {
            return false;
        }
    }
    true
}

fn build_verify_tolerations(cluster_node: Option<&Node>) -> Vec<Toleration> {
    let mut out: Vec<Toleration> = Vec::new();
    if let Some(taints) = cluster_node
        .and_then(|n| n.spec.as_ref())
        .and_then(|s| s.taints.as_ref())
    {
        for taint in taints {
            if !matches!(
                taint.effect.as_str(),
                "NoSchedule" | "PreferNoSchedule" | "NoExecute"
            ) {
                continue;
            }
            if is_system_node_taint_key(&taint.key) {
                continue;
            }
            let candidate = match taint.value.as_ref() {
                Some(val) => Toleration {
                    key: Some(taint.key.clone()),
                    operator: Some("Equal".to_string()),
                    value: Some(val.clone()),
                    effect: Some(taint.effect.clone()),
                    ..Default::default()
                },
                None => Toleration {
                    key: Some(taint.key.clone()),
                    operator: Some("Exists".to_string()),
                    value: None,
                    effect: Some(taint.effect.clone()),
                    ..Default::default()
                },
            };
            if !out.contains(&candidate) {
                out.push(candidate);
            }
        }
    }
    out
}

pub(crate) fn sh_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn build_verify_shell_script(
    model: &FweModel,
    root: &ModelNodeRootSpec,
    existing_status: Option<&ModelNodeVerificationStatus>,
) -> Result<String, ModelVerifyError> {
    let files_prior = existing_status.filter(|st| {
        st.node == root.node && st.host_path.as_deref() == Some(root.host_path.as_str())
    });
    let store_prior = existing_status.filter(|st| {
        st.node == root.node
            && root.store_host_path.is_some()
            && st.store_host_path == root.store_host_path
    });
    let first_shard = &model.spec.files[0].path;

    let mut script = String::new();
    script.push_str("set -eu\n");
    script.push_str(
        "json_str() {\n  printf '%s' \"$1\" | awk 'BEGIN { ORS=\"\"; for (n = 1; n < 32; n++) ctrl[sprintf(\"%c\", n)] = sprintf(\"\\\\u%04x\", n); ctrl[\"\\b\"] = \"\\\\b\"; ctrl[\"\\f\"] = \"\\\\f\"; ctrl[\"\\r\"] = \"\\\\r\"; ctrl[\"\\t\"] = \"\\\\t\"; print \"\\\"\" } { if (NR > 1) print \"\\\\n\"; for (i = 1; i <= length($0); i++) { c = substr($0, i, 1); if (c == \"\\\\\") print \"\\\\\\\\\"; else if (c == \"\\\"\") print \"\\\\\\\"\"; else if (c in ctrl) print ctrl[c]; else print c } } END { print \"\\\"\" }'\n}\n",
    );
    script.push_str(
        "verify_file() {\n  rel=\"$1\"; full=\"$2\"; want=\"$3\"; memo_sz=\"$4\"; memo_mt=\"$5\"; memo_sha=\"$6\"\n  if [ ! -f \"$full\" ]; then\n    echo \"missing regular file: $full\" >&2\n    exit 1\n  fi\n  st=\"$(stat -Lc '%s %Y' \"$full\")\"\n  sz=\"${st%% *}\"\n  mt=\"${st#* }\"\n  if [ -n \"$memo_sha\" ] && [ \"$sz\" = \"$memo_sz\" ] && [ \"$mt\" = \"$memo_mt\" ] && [ \"$memo_sha\" = \"$want\" ]; then\n    got=\"$memo_sha\"\n  else\n    got=\"$(sha256sum \"$full\" | awk '{print tolower($1)}')\"\n  fi\n  if [ \"$got\" != \"$want\" ]; then\n    echo \"sha256 mismatch for $rel: expected $want, got $got\" >&2\n    exit 1\n  fi\n  printf '{\"path\":\"%s\",\"sha256\":\"%s\",\"sizeBytes\":%s,\"mtimeUnix\":%s}' \"$rel\" \"$got\" \"$sz\" \"$mt\"\n}\n",
    );

    let _ = writeln!(
        script,
        "gguf_out=\"$(fwe inspect-gguf \"$FWE_MODEL_DIR/\"{})\"",
        sh_single_quote(first_shard)
    );

    let has_store = if let Some(store) = &model.spec.store {
        let want_sha = normalize_sha256(&store.sha256)?;
        let (m_sz, m_mt, m_sha) = store_prior
            .and_then(|st| st.store.as_ref())
            .filter(|m| m.path == store.path)
            .and_then(|m| {
                let norm = normalize_sha256(&m.sha256).ok()?;
                if norm == want_sha {
                    Some((m.size_bytes.to_string(), m.mtime_unix.to_string(), norm))
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let _ = writeln!(
            script,
            "store_out=\"$(fwe verify-store \"$FWE_STORE_DIR/\"{} \"$FWE_MODEL_DIR/\"{})\"",
            sh_single_quote(&store.path),
            sh_single_quote(first_shard)
        );
        let _ = writeln!(
            script,
            "store_json=\"$(verify_file {} \"$FWE_STORE_DIR/\"{} '{}' '{}' '{}' '{}')\"",
            sh_single_quote(&store.path),
            sh_single_quote(&store.path),
            want_sha,
            m_sz,
            m_mt,
            m_sha
        );
        true
    } else {
        false
    };

    script.push_str("files_json=\"\"\n");
    for file in &model.spec.files {
        let want_sha = normalize_sha256(&file.sha256)?;
        let (m_sz, m_mt, m_sha) = files_prior
            .and_then(|st| st.files.iter().find(|m| m.path == file.path))
            .and_then(|m| {
                let norm = normalize_sha256(&m.sha256).ok()?;
                if norm == want_sha {
                    Some((m.size_bytes.to_string(), m.mtime_unix.to_string(), norm))
                } else {
                    None
                }
            })
            .unwrap_or_default();
        let _ = writeln!(
            script,
            "item_json=\"$(verify_file {} \"$FWE_MODEL_DIR/\"{} '{}' '{}' '{}' '{}')\"",
            sh_single_quote(&file.path),
            sh_single_quote(&file.path),
            want_sha,
            m_sz,
            m_mt,
            m_sha
        );
        script.push_str(
            "if [ -z \"$files_json\" ]; then files_json=\"$item_json\"; else files_json=\"$files_json,$item_json\"; fi\n",
        );
    }

    let has_snapshot = if let Some(snap) = &model.spec.snapshot {
        let q_rel = sh_single_quote(&snap.path);
        let _ = writeln!(script, "snap_full=\"$FWE_SNAPSHOT_DIR/\"{q_rel}");
        if snap.optional {
            let _ = writeln!(
                script,
                "if [ -f \"$snap_full\" ]; then\n  snap_st=\"$(stat -Lc '%s %Y' \"$snap_full\")\"\n  snap_json=\"$(printf '{{\"path\":\"%s\",\"present\":true,\"sizeBytes\":%s,\"mtimeUnix\":%s}}' '{}' \"${{snap_st%% *}}\" \"${{snap_st#* }}\")\"\nelse\n  snap_json='{{\"path\":\"{}\",\"present\":false}}'\nfi",
                snap.path, snap.path
            );
        } else {
            let _ = writeln!(
                script,
                "if [ ! -f \"$snap_full\" ]; then\n  echo \"missing required snapshot: $snap_full\" >&2\n  exit 1\nfi\nsnap_st=\"$(stat -Lc '%s %Y' \"$snap_full\")\"\nsnap_json=\"$(printf '{{\"path\":\"%s\",\"present\":true,\"sizeBytes\":%s,\"mtimeUnix\":%s}}' '{}' \"${{snap_st%% *}}\" \"${{snap_st#* }}\")\"",
                snap.path
            );
        }
        true
    } else {
        false
    };

    match (has_store, has_snapshot) {
        (true, true) => {
            script.push_str(
                "printf '{\"node\":%s,\"files\":[%s],\"store\":%s,\"snapshot\":%s,\"inspectGgufStdout\":%s,\"verifyStoreStdout\":%s}\\n' \"$(json_str \"$FWE_NODE_NAME\")\" \"$files_json\" \"$store_json\" \"$snap_json\" \"$(json_str \"$gguf_out\")\" \"$(json_str \"$store_out\")\"\n",
            );
        }
        (true, false) => {
            script.push_str(
                "printf '{\"node\":%s,\"files\":[%s],\"store\":%s,\"inspectGgufStdout\":%s,\"verifyStoreStdout\":%s}\\n' \"$(json_str \"$FWE_NODE_NAME\")\" \"$files_json\" \"$store_json\" \"$(json_str \"$gguf_out\")\" \"$(json_str \"$store_out\")\"\n",
            );
        }
        (false, true) => {
            script.push_str(
                "printf '{\"node\":%s,\"files\":[%s],\"snapshot\":%s,\"inspectGgufStdout\":%s}\\n' \"$(json_str \"$FWE_NODE_NAME\")\" \"$files_json\" \"$snap_json\" \"$(json_str \"$gguf_out\")\"\n",
            );
        }
        (false, false) => {
            script.push_str(
                "printf '{\"node\":%s,\"files\":[%s],\"inspectGgufStdout\":%s}\\n' \"$(json_str \"$FWE_NODE_NAME\")\" \"$files_json\" \"$(json_str \"$gguf_out\")\"\n",
            );
        }
    }

    Ok(script)
}

/// Builds the node-pinned verification `Job` manifest for `(model, root)`.
///
/// Mounts `root.host_path` read-only at `/models` (plus `/store` and `/snapshot` read-only when
/// configured), runs `fwe inspect-gguf`, `fwe verify-store` (when `spec.store` is present), and
/// verifies per-file SHA-256 digests reusing verified `(sizeBytes, mtimeUnix)` memos for unchanged
/// shards, emitting a single [`VerifyJobReport`] JSON line on stdout.
pub fn build_model_verify_job(
    model: &FweModel,
    root: &ModelNodeRootSpec,
    existing_node_status: Option<&ModelNodeVerificationStatus>,
    cluster_node: Option<&Node>,
    active_deadline_secs: Option<i64>,
    image: &str,
) -> Result<Job, ModelVerifyError> {
    validate_fwemodel_spec(&model.spec)?;
    if !model.spec.roots.iter().any(|r| r == root) {
        return Err(ModelVerifyError::InvalidSpec(format!(
            "root for node `{}` does not match any entry in `spec.roots`",
            root.node
        )));
    }
    if image.trim().is_empty() {
        return Err(ModelVerifyError::InvalidSpec(
            "verification container image must be non-empty".to_string(),
        ));
    }

    let model_name = model.name_any();
    if model_name.is_empty() {
        return Err(ModelVerifyError::InvalidSpec(
            "`FweModel.metadata.name` must be non-empty".to_string(),
        ));
    }
    let namespace = model.namespace().unwrap_or_else(|| "default".to_string());
    let job_name = verify_job_name(&model_name, &root.node);
    let digest = spec_root_digest(&model.spec, root);

    let mut labels = BTreeMap::new();
    labels.insert(
        "app.kubernetes.io/managed-by".to_string(),
        FIELD_MANAGER.to_string(),
    );
    labels.insert(
        "app.kubernetes.io/component".to_string(),
        "model-verify".to_string(),
    );
    labels.insert(
        label_model_key(),
        sanitize_label_value(&model_name, "model"),
    );
    labels.insert(label_node_key(), sanitize_label_value(&root.node, "node"));

    let mut annotations = BTreeMap::new();
    annotations.insert(annotation_model_name_key(), model_name.clone());
    annotations.insert(annotation_node_name_key(), root.node.clone());
    annotations.insert(annotation_spec_digest_key(), digest);

    let hostname_matches = match cluster_node {
        Some(n) => n
            .metadata
            .labels
            .as_ref()
            .and_then(|l| l.get("kubernetes.io/hostname"))
            .is_some_and(|v| v == &root.node),
        None => true,
    };

    let (node_selector, affinity) = if is_valid_k8s_label_value(&root.node) && hostname_matches {
        let mut sel = BTreeMap::new();
        sel.insert("kubernetes.io/hostname".to_string(), root.node.clone());
        (Some(sel), None)
    } else {
        let aff = Affinity {
            node_affinity: Some(NodeAffinity {
                required_during_scheduling_ignored_during_execution: Some(NodeSelector {
                    node_selector_terms: vec![NodeSelectorTerm {
                        match_fields: Some(vec![NodeSelectorRequirement {
                            key: "metadata.name".to_string(),
                            operator: "In".to_string(),
                            values: Some(vec![root.node.clone()]),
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

    let mut env = vec![
        EnvVar {
            name: "FWE_NODE_NAME".to_string(),
            value: Some(root.node.clone()),
            ..Default::default()
        },
        EnvVar {
            name: "FWE_MODEL_DIR".to_string(),
            value: Some("/models".to_string()),
            ..Default::default()
        },
    ];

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

    if model.spec.store.is_some()
        && let Some(store_host) = root.store_host_path.as_ref()
    {
        env.push(EnvVar {
            name: "FWE_STORE_DIR".to_string(),
            value: Some("/store".to_string()),
            ..Default::default()
        });
        volume_mounts.push(VolumeMount {
            name: "store".to_string(),
            mount_path: "/store".to_string(),
            read_only: Some(true),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "store".to_string(),
            host_path: Some(HostPathVolumeSource {
                path: store_host.clone(),
                type_: Some("Directory".to_string()),
            }),
            ..Default::default()
        });
    }

    if model.spec.snapshot.is_some() {
        let snap_host = root
            .snapshot_host_path
            .as_deref()
            .or(root.store_host_path.as_deref())
            .unwrap_or(&root.host_path);
        env.push(EnvVar {
            name: "FWE_SNAPSHOT_DIR".to_string(),
            value: Some("/snapshot".to_string()),
            ..Default::default()
        });
        volume_mounts.push(VolumeMount {
            name: "snapshot".to_string(),
            mount_path: "/snapshot".to_string(),
            read_only: Some(true),
            ..Default::default()
        });
        volumes.push(Volume {
            name: "snapshot".to_string(),
            host_path: Some(HostPathVolumeSource {
                path: snap_host.to_string(),
                type_: Some("Directory".to_string()),
            }),
            ..Default::default()
        });
    }

    let script = build_verify_shell_script(model, root, existing_node_status)?;
    let tolerations = build_verify_tolerations(cluster_node);

    let owner_references = model
        .metadata
        .uid
        .as_ref()
        .filter(|uid| !uid.is_empty())
        .map(|uid| {
            vec![OwnerReference {
                api_version: FweModel::api_version(&()).into_owned(),
                kind: FweModel::kind(&()).into_owned(),
                name: model_name,
                uid: uid.clone(),
                controller: Some(true),
                block_owner_deletion: Some(true),
            }]
        });

    Ok(Job {
        metadata: ObjectMeta {
            name: Some(job_name),
            namespace: Some(namespace),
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
                    node_selector,
                    affinity,
                    tolerations: if tolerations.is_empty() {
                        None
                    } else {
                        Some(tolerations)
                    },
                    containers: vec![Container {
                        name: VERIFY_CONTAINER_NAME.to_string(),
                        image: Some(image.to_string()),
                        command: Some(vec!["/bin/sh".to_string(), "-c".to_string(), script]),
                        env: Some(env),
                        volume_mounts: Some(volume_mounts),
                        ..Default::default()
                    }],
                    volumes: Some(volumes),
                    ..Default::default()
                }),
            },
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// Validates a [`VerifyJobReport`] against `(model.spec, root)` and builds the resulting
/// [`ModelNodeVerificationStatus`] plus any validated [`ModelRoutedLayerLayout`] geometry.
pub fn apply_verify_job_report(
    model: &FweModel,
    root: &ModelNodeRootSpec,
    report: &VerifyJobReport,
    job_uid: Option<&str>,
    generation: Option<i64>,
    now: Timestamp,
) -> Result<(ModelNodeVerificationStatus, Vec<ModelRoutedLayerLayout>), ModelVerifyError> {
    validate_fwemodel_spec(&model.spec)?;
    if report.node != root.node {
        return Err(ModelVerifyError::InvalidReportJson(format!(
            "report node `{}` does not match target root node `{}`",
            report.node, root.node
        )));
    }

    let parsed_gguf = parse_inspect_gguf_output(&report.inspect_gguf_stdout)?;
    if (parsed_gguf.shards as usize) > model.spec.files.len() {
        return Err(ModelVerifyError::InvalidInspectGgufOutput(format!(
            "GGUF header declared {} shards, exceeding `spec.files` count {}",
            parsed_gguf.shards,
            model.spec.files.len()
        )));
    }

    if report.files.len() != model.spec.files.len() {
        return Err(ModelVerifyError::InvalidReportJson(format!(
            "expected {} file memos in report, got {}",
            model.spec.files.len(),
            report.files.len()
        )));
    }

    let mut ordered_files = Vec::with_capacity(model.spec.files.len());
    for spec_file in &model.spec.files {
        let want_sha = normalize_sha256(&spec_file.sha256)?;
        let matches: Vec<&ModelFileMemo> = report
            .files
            .iter()
            .filter(|m| m.path == spec_file.path)
            .collect();
        let [memo] = matches.as_slice() else {
            return Err(ModelVerifyError::InvalidReportJson(format!(
                "missing or duplicate file memo for `{}` in verification report",
                spec_file.path
            )));
        };
        let got_sha = normalize_sha256(&memo.sha256)?;
        if got_sha != want_sha {
            return Err(ModelVerifyError::DigestMismatch {
                node: root.node.clone(),
                path: spec_file.path.clone(),
                expected: want_sha,
                actual: got_sha,
            });
        }
        ordered_files.push(ModelFileMemo {
            path: spec_file.path.clone(),
            sha256: got_sha,
            size_bytes: memo.size_bytes,
            mtime_unix: memo.mtime_unix,
        });
    }

    let (store_memo, store_verify_line) = match (&model.spec.store, &report.store) {
        (None, None) => {
            if report.verify_store_stdout.is_some() {
                return Err(ModelVerifyError::InvalidReportJson(
                    "unexpected `verifyStoreStdout` when `spec.store` is absent".to_string(),
                ));
            }
            (None, None)
        }
        (Some(spec_store), Some(memo)) => {
            if memo.path != spec_store.path {
                return Err(ModelVerifyError::InvalidReportJson(format!(
                    "report store path `{}` does not match `spec.store.path` `{}`",
                    memo.path, spec_store.path
                )));
            }
            let want_sha = normalize_sha256(&spec_store.sha256)?;
            let got_sha = normalize_sha256(&memo.sha256)?;
            if got_sha != want_sha {
                return Err(ModelVerifyError::DigestMismatch {
                    node: root.node.clone(),
                    path: spec_store.path.clone(),
                    expected: want_sha,
                    actual: got_sha,
                });
            }
            let Some(vs_stdout) = report.verify_store_stdout.as_deref() else {
                return Err(ModelVerifyError::InvalidVerifyStoreOutput(
                    "missing `verifyStoreStdout` for declared `spec.store`".to_string(),
                ));
            };
            let parsed_vs = parse_verify_store_output(vs_stdout)?;
            (
                Some(ModelFileMemo {
                    path: spec_store.path.clone(),
                    sha256: got_sha,
                    size_bytes: memo.size_bytes,
                    mtime_unix: memo.mtime_unix,
                }),
                Some(parsed_vs.summary_line),
            )
        }
        (Some(_), None) => {
            return Err(ModelVerifyError::InvalidReportJson(
                "missing `store` memo in verification report for declared `spec.store`".to_string(),
            ));
        }
        (None, Some(_)) => {
            return Err(ModelVerifyError::InvalidReportJson(
                "unexpected `store` memo in verification report when `spec.store` is absent"
                    .to_string(),
            ));
        }
    };

    let snapshot_status = match (&model.spec.snapshot, &report.snapshot) {
        (None, None) => None,
        (Some(spec_snap), Some(rep_snap)) => {
            if rep_snap.path != spec_snap.path {
                return Err(ModelVerifyError::InvalidReportJson(format!(
                    "report snapshot path `{}` does not match `spec.snapshot.path` `{}`",
                    rep_snap.path, spec_snap.path
                )));
            }
            if !spec_snap.optional && !rep_snap.present {
                return Err(ModelVerifyError::MissingRequiredSnapshot {
                    node: root.node.clone(),
                    path: spec_snap.path.clone(),
                });
            }
            let norm_sha = match rep_snap.sha256.as_deref() {
                Some(raw) => Some(normalize_sha256(raw)?),
                None => None,
            };
            let (norm_sha, size_bytes, mtime_unix) = if rep_snap.present {
                (norm_sha, rep_snap.size_bytes, rep_snap.mtime_unix)
            } else {
                (None, None, None)
            };
            Some(ModelSnapshotStatus {
                path: spec_snap.path.clone(),
                present: rep_snap.present,
                sha256: norm_sha,
                size_bytes,
                mtime_unix,
            })
        }
        (Some(spec_snap), None) => {
            if !spec_snap.optional {
                return Err(ModelVerifyError::MissingRequiredSnapshot {
                    node: root.node.clone(),
                    path: spec_snap.path.clone(),
                });
            }
            Some(ModelSnapshotStatus {
                path: spec_snap.path.clone(),
                present: false,
                sha256: None,
                size_bytes: None,
                mtime_unix: None,
            })
        }
        (None, Some(_)) => {
            return Err(ModelVerifyError::InvalidReportJson(
                "unexpected `snapshot` entry in verification report when `spec.snapshot` is absent"
                    .to_string(),
            ));
        }
    };

    let validated_layers = validate_routed_layers(&report.routed_layers)?;
    if let (Some(vs_stdout), false) = (
        report.verify_store_stdout.as_deref(),
        validated_layers.is_empty(),
    ) {
        let parsed_vs = parse_verify_store_output(vs_stdout)?;
        if parsed_vs.layers as usize != validated_layers.len() {
            return Err(ModelVerifyError::InvalidReportJson(format!(
                "`verify-store` reported {} layers but `routedLayers` contains {}",
                parsed_vs.layers,
                validated_layers.len()
            )));
        }
    }

    let now_str = now.to_string();
    Ok((
        ModelNodeVerificationStatus {
            node: root.node.clone(),
            verified: true,
            host_path: Some(root.host_path.clone()),
            store_host_path: root.store_host_path.clone(),
            snapshot_host_path: root.snapshot_host_path.clone(),
            verified_at: Some(now_str.clone()),
            store_verify: store_verify_line,
            gguf_types: Some(parsed_gguf.summary_line),
            files: ordered_files,
            store: store_memo,
            snapshot: snapshot_status,
            observed_generation: generation,
            last_checked_at: Some(now_str),
            last_checked_stats_digest: None,
            last_verify_job_uid: job_uid.filter(|u| !u.is_empty()).map(ToString::to_string),
            message: None,
        },
        validated_layers,
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum JobPhase {
    Running,
    Succeeded,
    Failed(String),
}

pub(crate) fn classify_job(job: &Job) -> JobPhase {
    let backoff_limit = job
        .spec
        .as_ref()
        .and_then(|s| s.backoff_limit)
        .unwrap_or(6)
        .max(0);
    let Some(st) = job.status.as_ref() else {
        return JobPhase::Running;
    };
    if let Some(conds) = st.conditions.as_ref() {
        for c in conds {
            if c.type_ == "Failed" && c.status == "True" {
                let msg = c
                    .message
                    .clone()
                    .or_else(|| c.reason.clone())
                    .unwrap_or_else(|| "model verify Job failed".to_string());
                return JobPhase::Failed(msg);
            }
            if c.type_ == "Complete" && c.status == "True" {
                return JobPhase::Succeeded;
            }
        }
    }
    if st.succeeded.unwrap_or(0) > 0 {
        return JobPhase::Succeeded;
    }
    if st.active.unwrap_or(0) == 0 && st.failed.unwrap_or(0) > backoff_limit {
        return JobPhase::Failed("model verify Job failed".to_string());
    }
    JobPhase::Running
}

/// Extracts the wall-clock runtime in seconds of a terminal verification `Job` from its
/// `status.startTime` / `status.completionTime` pair, or `None` when either is missing,
/// unparseable, or yields a non-finite duration. Negative durations clamp to `0.0`.
fn completed_job_duration_secs(job: &Job) -> Option<f64> {
    let status = job.status.as_ref()?;
    let start = status.start_time.as_ref()?.0;
    let end = status.completion_time.as_ref()?.0;
    let secs = end.duration_since(start).as_secs_f64();
    if !secs.is_finite() {
        return None;
    }
    Some(secs.max(0.0))
}

fn job_target_node_name(job: &Job) -> Option<String> {
    let ann_key = annotation_node_name_key();
    if let Some(v) = job
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_key))
        .filter(|s| !s.is_empty())
    {
        return Some(v.clone());
    }
    let lbl_key = label_node_key();
    job.metadata
        .labels
        .as_ref()
        .and_then(|l| l.get(&lbl_key))
        .filter(|s| !s.is_empty())
        .cloned()
}

fn job_spec_digest(job: &Job) -> Option<&str> {
    let key = annotation_spec_digest_key();
    job.metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&key))
        .map(String::as_str)
}

fn job_stats_digest(job: &Job) -> Option<&str> {
    let key = annotation_stats_digest_key();
    job.metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&key))
        .map(String::as_str)
}

fn job_is_owned_by_fwemodel(job: &Job, model: &FweModel, expected_node: Option<&str>) -> bool {
    let model_name = model.name_any();
    let model_uid = model.metadata.uid.as_deref().unwrap_or("");
    let fwemodel_kind = FweModel::kind(&());
    let fwemodel_api_version = FweModel::api_version(&());

    if let Some(owners) = job.metadata.owner_references.as_ref() {
        let matching_owners: Vec<&OwnerReference> = owners
            .iter()
            .filter(|o| {
                o.kind == fwemodel_kind.as_ref() && o.api_version == fwemodel_api_version.as_ref()
            })
            .collect();
        if !matching_owners.is_empty() {
            let owner_ok = matching_owners
                .iter()
                .any(|o| o.name == model_name && (model_uid.is_empty() || o.uid == model_uid));
            if !owner_ok {
                return false;
            }
            return match expected_node {
                Some(node) => job_target_node_name(job).as_deref() == Some(node),
                None => true,
            };
        }
    }

    if !model_uid.is_empty() {
        // When `FweModel` has a UID, every owned Job carries an OwnerReference.
        return false;
    }

    let managed_ok = job.metadata.labels.as_ref().is_some_and(|l| {
        l.get("app.kubernetes.io/managed-by").map(String::as_str) == Some(FIELD_MANAGER)
            && l.get("app.kubernetes.io/component").map(String::as_str) == Some("model-verify")
    });
    if !managed_ok {
        return false;
    }
    let ann_model_key = annotation_model_name_key();
    let model_matches = job
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_model_key))
        .is_some_and(|v| v == &model_name);
    if !model_matches {
        return false;
    }
    match expected_node {
        Some(node) => job_target_node_name(job).as_deref() == Some(node),
        None => true,
    }
}

pub(crate) fn pod_belongs_to_job(pod: &Pod, job_uid: Option<&str>) -> bool {
    let Some(uid) = job_uid.filter(|u| !u.is_empty()) else {
        return true;
    };
    if let Some(owners) = pod.metadata.owner_references.as_ref() {
        let job_owners: Vec<&OwnerReference> = owners
            .iter()
            .filter(|o| o.kind == "Job" && o.api_version == "batch/v1")
            .collect();
        if !job_owners.is_empty() {
            return job_owners.iter().any(|o| o.uid == uid);
        }
    }
    if let Some(labels) = pod.metadata.labels.as_ref()
        && let Some(l_uid) = labels
            .get("batch.kubernetes.io/controller-uid")
            .or_else(|| labels.get("controller-uid"))
    {
        return l_uid == uid;
    }
    false
}

fn pod_phase_rank(pod: &Pod) -> u8 {
    match pod.status.as_ref().and_then(|s| s.phase.as_deref()) {
        Some("Succeeded") => 0,
        Some("Failed") => 1,
        _ => 2,
    }
}

/// Fetches the pod log of a terminal operator-managed `Job`, preferring pods owned by the
/// `Job`'s current `uid` and returning `None` when no matching pod or log exists.
pub(crate) async fn fetch_job_pod_log(
    client: &Client,
    namespace: &str,
    job_name: &str,
    job_uid: Option<&str>,
    container_name: &str,
    max_log_bytes: usize,
) -> Result<Option<String>, OperatorError> {
    let pods_api: Api<Pod> = Api::namespaced(client.clone(), namespace);
    let selector = match job_uid.filter(|u| !u.is_empty()) {
        Some(uid) => {
            format!(
                "batch.kubernetes.io/job-name={job_name},batch.kubernetes.io/controller-uid={uid}"
            )
        }
        None => format!("batch.kubernetes.io/job-name={job_name}"),
    };
    let mut pods = pods_api
        .list(&ListParams::default().labels(&selector))
        .await?
        .items;
    if pods.is_empty() {
        pods = pods_api
            .list(&ListParams::default().labels(&format!("job-name={job_name}")))
            .await?
            .items;
    }
    pods.retain(|p| p.metadata.deletion_timestamp.is_none() && pod_belongs_to_job(p, job_uid));
    pods.sort_by(|a, b| {
        pod_phase_rank(a)
            .cmp(&pod_phase_rank(b))
            .then_with(|| a.metadata.name.cmp(&b.metadata.name))
    });

    let Some(pod_name) = pods.first().and_then(|p| p.metadata.name.as_deref()) else {
        return Ok(None);
    };
    match pods_api
        .logs(
            pod_name,
            &LogParams {
                container: Some(container_name.to_string()),
                tail_lines: Some(VERIFY_POD_LOG_TAIL_LINES),
                limit_bytes: Some(i64::try_from(max_log_bytes + 1).unwrap_or(1_048_577)),
                ..Default::default()
            },
        )
        .await
    {
        Ok(log) => Ok(Some(log)),
        Err(kube::Error::Api(resp)) if matches!(resp.code, 400 | 404) => Ok(None),
        Err(err) => Err(err.into()),
    }
}

async fn fetch_verify_job_pod_log(
    client: &Client,
    namespace: &str,
    job_name: &str,
    job_uid: Option<&str>,
) -> Result<Option<String>, OperatorError> {
    fetch_job_pod_log(
        client,
        namespace,
        job_name,
        job_uid,
        VERIFY_CONTAINER_NAME,
        MAX_VERIFY_POD_LOG_BYTES,
    )
    .await
}

fn prev_status_matches_current_spec_files(
    prev_status: Option<&FweModelStatus>,
    spec: &FweModelSpec,
) -> bool {
    let Some(st) = prev_status else {
        return false;
    };
    st.nodes.iter().any(|node_st| {
        if node_st.files.len() != spec.files.len() {
            return false;
        }
        let files_match = spec.files.iter().zip(&node_st.files).all(|(spec_f, memo)| {
            if memo.path != spec_f.path {
                return false;
            }
            match (
                normalize_sha256(&spec_f.sha256),
                normalize_sha256(&memo.sha256),
            ) {
                (Ok(a), Ok(b)) => a == b,
                _ => false,
            }
        });
        if !files_match {
            return false;
        }
        match (&spec.store, &node_st.store) {
            (None, None) => true,
            (Some(spec_st), Some(memo_st)) => {
                memo_st.path == spec_st.path
                    && match (
                        normalize_sha256(&spec_st.sha256),
                        normalize_sha256(&memo_st.sha256),
                    ) {
                        (Ok(a), Ok(b)) => a == b,
                        _ => false,
                    }
            }
            _ => false,
        }
    })
}

pub(crate) async fn delete_job_if_exists(
    jobs_api: &Api<Job>,
    job_name: &str,
) -> Result<(), OperatorError> {
    match jobs_api.delete(job_name, &DeleteParams::foreground()).await {
        Ok(_) => Ok(()),
        Err(kube::Error::Api(resp)) if resp.code == 404 => Ok(()),
        Err(err) => Err(err.into()),
    }
}

fn node_verify_locks() -> &'static Mutex<BTreeMap<String, Weak<tokio::sync::Mutex<()>>>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<String, Weak<tokio::sync::Mutex<()>>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

async fn acquire_node_verify_lock(node_name: &str) -> tokio::sync::OwnedMutexGuard<()> {
    let arc_mutex = {
        let mut map = node_verify_locks()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.retain(|_, weak| weak.strong_count() > 0);
        if let Some(existing) = map.get(node_name).and_then(Weak::upgrade) {
            existing
        } else {
            let fresh = Arc::new(tokio::sync::Mutex::new(()));
            map.insert(node_name.to_string(), Arc::downgrade(&fresh));
            fresh
        }
    };
    arc_mutex.lock_owned().await
}

fn stats_differ_from_recorded_memos(
    spec: &FweModelSpec,
    node_st: &ModelNodeVerificationStatus,
    stats: &NodeStatSnapshot,
) -> bool {
    if node_st.files.len() != spec.files.len() || node_st.files.len() != stats.files.len() {
        return true;
    }
    for spec_file in &spec.files {
        let Some(memo) = node_st.files.iter().find(|m| m.path == spec_file.path) else {
            return true;
        };
        match stats.files.get(&spec_file.path) {
            Some(&(sz, mt)) if sz == memo.size_bytes && mt == memo.mtime_unix => {}
            _ => return true,
        }
    }
    match (&spec.store, &node_st.store, stats.store) {
        (None, None, None) => {}
        (Some(spec_store), Some(store_memo), Some((sz, mt)))
            if store_memo.path == spec_store.path
                && sz == store_memo.size_bytes
                && mt == store_memo.mtime_unix => {}
        _ => return true,
    }
    match (&spec.snapshot, &node_st.snapshot, stats.snapshot) {
        (None, None, None | Some(None)) => {}
        (Some(_), Some(_), None) => {}
        (Some(spec_snap), Some(snap_st), Some(obs_snap)) if snap_st.path == spec_snap.path => {
            match (obs_snap, snap_st.present) {
                (None, false) if spec_snap.optional => {}
                (Some((sz, mt)), true)
                    if snap_st.size_bytes == Some(sz) && snap_st.mtime_unix == Some(mt) => {}
                _ => return true,
            }
        }
        _ => return true,
    }
    false
}

fn verify_retry_cooldown_active(
    spec: &FweModelSpec,
    prev_node_st: Option<&ModelNodeVerificationStatus>,
    root: &ModelNodeRootSpec,
    current_generation: Option<i64>,
    current_stats: Option<&NodeStatSnapshot>,
    now: Timestamp,
    retry_interval_secs: i64,
) -> bool {
    let Some(st) = prev_node_st else {
        return false;
    };
    if st.verified {
        return false;
    }
    if st.observed_generation != current_generation {
        return false;
    }
    if let Some(prev_host) = st.host_path.as_deref()
        && prev_host != root.host_path
    {
        return false;
    }
    if st.store_host_path.is_some() && st.store_host_path != root.store_host_path {
        return false;
    }
    if st.snapshot_host_path.is_some() && st.snapshot_host_path != root.snapshot_host_path {
        return false;
    }
    if let Some(stats) = current_stats {
        let cur_digest = stat_snapshot_digest(stats);
        match st.last_checked_stats_digest.as_deref() {
            Some(prev_digest) if prev_digest == cur_digest => {}
            Some(_) => return false,
            None => {
                if stats_differ_from_recorded_memos(spec, st, stats) {
                    return false;
                }
            }
        }
    }
    let Some(ts_str) = st.last_checked_at.as_deref() else {
        return false;
    };
    let Ok(checked_at) = ts_str.parse::<Timestamp>() else {
        return false;
    };
    now.duration_since(checked_at) < SignedDuration::from_secs(retry_interval_secs)
}

struct PreservedRootMemos {
    host_path: Option<String>,
    store_host_path: Option<String>,
    snapshot_host_path: Option<String>,
    files: Vec<ModelFileMemo>,
    store: Option<ModelFileMemo>,
}

fn preserved_memos_for_root(
    prev: Option<&ModelNodeVerificationStatus>,
    root: &ModelNodeRootSpec,
) -> PreservedRootMemos {
    let same_host = prev
        .and_then(|p| p.host_path.as_deref())
        .is_some_and(|h| h == root.host_path);
    let same_store = root.store_host_path.is_some()
        && prev.is_some_and(|p| p.store_host_path == root.store_host_path);
    let same_snap = prev.is_some_and(|p| p.snapshot_host_path == root.snapshot_host_path);

    let host_path = if same_host {
        Some(root.host_path.clone())
    } else {
        None
    };
    let files = if same_host {
        prev.map_or_else(Vec::new, |p| p.files.clone())
    } else {
        Vec::new()
    };
    let store_host_path = if same_store {
        root.store_host_path.clone()
    } else {
        None
    };
    let store = if same_store {
        prev.and_then(|p| p.store.clone())
    } else {
        None
    };
    let snapshot_host_path = if same_snap {
        root.snapshot_host_path.clone()
    } else {
        None
    };
    PreservedRootMemos {
        host_path,
        store_host_path,
        snapshot_host_path,
        files,
        store,
    }
}

fn failed_node_status(
    prev: Option<&ModelNodeVerificationStatus>,
    root: &ModelNodeRootSpec,
    generation: Option<i64>,
    job_uid: Option<&str>,
    stats_digest: Option<String>,
    message: String,
    now: Timestamp,
) -> ModelNodeVerificationStatus {
    let preserved = preserved_memos_for_root(prev, root);
    ModelNodeVerificationStatus {
        node: root.node.clone(),
        verified: false,
        host_path: preserved.host_path.or_else(|| Some(root.host_path.clone())),
        store_host_path: preserved
            .store_host_path
            .or_else(|| root.store_host_path.clone()),
        snapshot_host_path: preserved
            .snapshot_host_path
            .or_else(|| root.snapshot_host_path.clone()),
        verified_at: None,
        store_verify: None,
        gguf_types: None,
        files: preserved.files,
        store: preserved.store,
        snapshot: None,
        observed_generation: generation,
        last_checked_at: Some(now.to_string()),
        last_checked_stats_digest: stats_digest,
        last_verify_job_uid: job_uid
            .filter(|u| !u.is_empty())
            .map(ToString::to_string)
            .or_else(|| prev.and_then(|p| p.last_verify_job_uid.clone())),
        message: Some(message),
    }
}

fn pending_node_status(
    prev: Option<&ModelNodeVerificationStatus>,
    root: &ModelNodeRootSpec,
    message: String,
) -> ModelNodeVerificationStatus {
    let preserved = preserved_memos_for_root(prev, root);
    ModelNodeVerificationStatus {
        node: root.node.clone(),
        verified: false,
        host_path: preserved.host_path,
        store_host_path: preserved.store_host_path,
        snapshot_host_path: preserved.snapshot_host_path,
        verified_at: None,
        store_verify: None,
        gguf_types: None,
        files: preserved.files,
        store: preserved.store,
        snapshot: None,
        observed_generation: None,
        last_checked_at: None,
        last_checked_stats_digest: None,
        last_verify_job_uid: prev.and_then(|p| p.last_verify_job_uid.clone()),
        message: Some(message),
    }
}

fn is_valid_order_id(s: &str) -> bool {
    let trimmed = s.trim();
    !trimmed.is_empty()
        && trimmed == s
        && trimmed.len() <= 128
        && trimmed.bytes().all(|b| (0x21..=0x7e).contains(&b))
}

async fn discover_gold_order_ids(
    client: &Client,
    namespace: &str,
    model: &FweModel,
) -> Result<Vec<String>, OperatorError> {
    let Some(primary_file) = model.spec.files.first() else {
        return Ok(Vec::new());
    };
    let Ok(primary_sha) = normalize_sha256(&primary_file.sha256) else {
        return Ok(Vec::new());
    };

    let cms_api: Api<ConfigMap> = Api::namespaced(client.clone(), namespace);
    let selector = format!("{API_GROUP}/component=gold-table");
    let cms = cms_api
        .list(&ListParams::default().labels(&selector))
        .await?;

    let mut orders = BTreeSet::new();
    for cm in &cms.items {
        let Some(data) = cm.data.as_ref() else {
            continue;
        };
        let Some(cm_sha_raw) = data.get("model_sha256").or_else(|| data.get("modelSha256")) else {
            continue;
        };
        let Ok(cm_sha) = normalize_sha256(cm_sha_raw.trim()) else {
            continue;
        };
        if cm_sha != primary_sha {
            continue;
        }
        if let Some(order_raw) = data.get("order_id").or_else(|| data.get("orderId")) {
            let trimmed = order_raw.trim();
            if is_valid_order_id(trimmed) {
                orders.insert(trimmed.to_string());
            }
        }
    }
    Ok(orders.into_iter().collect())
}

fn build_verified_condition(
    prev_conditions: &[Condition],
    status: ConditionStatus,
    reason: &str,
    message: String,
    generation: Option<i64>,
    now: Timestamp,
) -> Condition {
    let prev = prev_conditions
        .iter()
        .find(|c| c.type_ == CONDITION_VERIFIED);
    let last_transition_time = match prev {
        Some(old) if old.status == status && old.last_transition_time.is_some() => {
            old.last_transition_time.clone()
        }
        _ => Some(now.to_string()),
    };
    Condition {
        type_: CONDITION_VERIFIED.to_string(),
        status,
        reason: reason.to_string(),
        message,
        observed_generation: generation,
        last_transition_time,
    }
}

async fn patch_fwemodel_status_if_changed(
    api: &Api<FweModel>,
    namespace: &str,
    model_name: &str,
    resource_version: Option<&str>,
    current: Option<&FweModelStatus>,
    desired: &FweModelStatus,
) -> Result<(), OperatorError> {
    if current == Some(desired) {
        return Ok(());
    }
    let mut meta = serde_json::Map::new();
    meta.insert(
        "name".to_string(),
        serde_json::Value::String(model_name.to_string()),
    );
    meta.insert(
        "namespace".to_string(),
        serde_json::Value::String(namespace.to_string()),
    );
    if let Some(rv) = resource_version.filter(|s| !s.is_empty()) {
        meta.insert(
            "resourceVersion".to_string(),
            serde_json::Value::String(rv.to_string()),
        );
    }
    let body = json!({
        "apiVersion": FweModel::api_version(&()),
        "kind": FweModel::kind(&()),
        "metadata": meta,
        "status": desired,
    });
    let _ = api
        .patch_status(
            model_name,
            &PatchParams::apply(FIELD_MANAGER).force(),
            &Patch::Apply(&body),
        )
        .await?;
    Ok(())
}

/// Reconciles one [`FweModel`]:
/// - discovers canary gold `orderId`s keyed by `(files[0].sha256, order_id)`,
/// - enforces per-file `(sha256, sizeBytes, mtimeUnix)` memoisation so unchanged files schedule zero `Job`s,
/// - enforces cluster-wide single-Job-per-node concurrency across all `FweModel`s,
/// - ingests completed verification `Job` logs (`fwe inspect-gguf`, `fwe verify-store`, file memos),
/// - updates `FweModel/status` via Server-Side Apply with optimistic `resourceVersion` concurrency.
pub async fn reconcile_fwemodel(
    client: &Client,
    config: &ModelReconcileConfig,
    namespace: &str,
    model_name: &str,
    observed_stats: Option<&BTreeMap<String, NodeStatSnapshot>>,
    now: Timestamp,
) -> Result<ModelReconcileOutcome, OperatorError> {
    let models_api: Api<FweModel> = Api::namespaced(client.clone(), namespace);
    let jobs_api: Api<Job> = Api::namespaced(client.clone(), namespace);
    let all_jobs_api: Api<Job> = Api::all(client.clone());
    let nodes_api: Api<Node> = Api::all(client.clone());

    let Some(model) = models_api.get_opt(model_name).await? else {
        return Ok(ModelReconcileOutcome::default());
    };
    if model.metadata.deletion_timestamp.is_some() {
        return Ok(ModelReconcileOutcome::default());
    }

    let generation = model.metadata.generation;
    let resource_version = model.metadata.resource_version.clone();
    let rv = resource_version.as_deref();
    let prev_status = model.status.as_ref();
    let prev_conditions = prev_status.map_or(&[][..], |s| s.conditions.as_slice());

    let gold_order_ids = discover_gold_order_ids(client, namespace, &model).await?;

    if let Err(err) = validate_fwemodel_spec(&model.spec) {
        let ns_jobs = jobs_api
            .list(&ListParams::default().labels(
                "app.kubernetes.io/managed-by=fwe-operator,app.kubernetes.io/component=model-verify",
            ))
            .await?;
        for job in &ns_jobs.items {
            if job_is_owned_by_fwemodel(job, &model, None)
                && let Some(j_name) = job.metadata.name.as_deref()
            {
                delete_job_if_exists(&jobs_api, j_name).await?;
            }
        }

        let desired = FweModelStatus {
            nodes: Vec::new(),
            routed_layers: Vec::new(),
            gold_order_ids,
            conditions: vec![build_verified_condition(
                prev_conditions,
                ConditionStatus::False,
                "InvalidSpec",
                err.to_string(),
                generation,
                now,
            )],
        };
        patch_fwemodel_status_if_changed(
            &models_api,
            namespace,
            model_name,
            rv,
            prev_status,
            &desired,
        )
        .await?;
        return Ok(ModelReconcileOutcome::default());
    }

    // Clean up orphan verification Jobs owned by this FweModel whose target node was removed from `spec.roots`.
    let declared_nodes: BTreeSet<&str> = model.spec.roots.iter().map(|r| r.node.as_str()).collect();
    let own_expected_job_names: BTreeSet<String> = model
        .spec
        .roots
        .iter()
        .map(|r| verify_job_name(model_name, &r.node))
        .collect();

    let all_verify_jobs = all_jobs_api
        .list(&ListParams::default().labels(
            "app.kubernetes.io/managed-by=fwe-operator,app.kubernetes.io/component=model-verify",
        ))
        .await?;

    let mut busy_nodes: BTreeSet<String> = BTreeSet::new();
    for job in &all_verify_jobs.items {
        let j_ns = job.metadata.namespace.as_deref().unwrap_or("");
        let j_name = job.metadata.name.as_deref().unwrap_or("");
        if j_ns == namespace && job_is_owned_by_fwemodel(job, &model, None) {
            let target = job_target_node_name(job);
            if !target
                .as_deref()
                .is_some_and(|n| declared_nodes.contains(n))
                && !j_name.is_empty()
            {
                delete_job_if_exists(&jobs_api, j_name).await?;
                if let Some(n) = target {
                    busy_nodes.insert(n);
                }
                continue;
            }
        }

        let is_our_current_root_job = j_ns == namespace && own_expected_job_names.contains(j_name);
        if !is_our_current_root_job
            && (classify_job(job) == JobPhase::Running || job.metadata.deletion_timestamp.is_some())
            && let Some(target_node) = job_target_node_name(job)
        {
            busy_nodes.insert(target_node);
        }
    }

    if model.spec.roots.is_empty() {
        let desired = FweModelStatus {
            nodes: Vec::new(),
            routed_layers: Vec::new(),
            gold_order_ids,
            conditions: vec![build_verified_condition(
                prev_conditions,
                ConditionStatus::False,
                "NoRootsConfigured",
                "FweModel declares zero storage roots in `spec.roots`".to_string(),
                generation,
                now,
            )],
        };
        patch_fwemodel_status_if_changed(
            &models_api,
            namespace,
            model_name,
            rv,
            prev_status,
            &desired,
        )
        .await?;
        return Ok(ModelReconcileOutcome::default());
    }

    let mut outcome = ModelReconcileOutcome::default();
    let mut next_nodes: Vec<ModelNodeVerificationStatus> =
        Vec::with_capacity(model.spec.roots.len());
    let any_root_already_fresh = model.spec.roots.iter().any(|r| {
        let prev_st = prev_status.and_then(|s| s.nodes.iter().find(|n| n.node == r.node));
        let st_snap = observed_stats.and_then(|m| m.get(&r.node));
        node_verification_is_fresh(&model, r, prev_st, st_snap)
    });
    let mut latest_routed_layers: Option<Vec<ModelRoutedLayerLayout>> = if any_root_already_fresh {
        prev_status
            .map(|s| s.routed_layers.clone())
            .filter(|v| !v.is_empty())
    } else {
        None
    };
    let mut any_failed_on_current_gen = false;
    let mut any_busy_deferred = false;
    let mut any_stale_after_complete = false;
    let mut any_parked_deferred = false;
    let mut parked_deferred_nodes: Vec<String> = Vec::new();
    let mut first_unschedulable_msg: Option<String> = None;
    let mut terminal_jobs_to_delete: Vec<String> = Vec::new();

    for root in &model.spec.roots {
        let prev_node_st = prev_status.and_then(|s| s.nodes.iter().find(|n| n.node == root.node));
        let expected_digest = spec_root_digest(&model.spec, root);
        let job_name = verify_job_name(model_name, &root.node);
        let node_stats = observed_stats.and_then(|m| m.get(&root.node));

        if let Some(job) = jobs_api.get_opt(&job_name).await? {
            if !job_is_owned_by_fwemodel(&job, &model, Some(&root.node)) {
                return Err(OperatorError::Reconcile(format!(
                    "existing verify Job `{job_name}` in namespace `{namespace}` does not belong to FweModel `{model_name}` node `{}`",
                    root.node
                )));
            }

            let job_uid = job.metadata.uid.as_deref().filter(|u| !u.is_empty());
            let same_uid = match (
                job_uid,
                prev_node_st.and_then(|s| s.last_verify_job_uid.as_deref()),
            ) {
                (Some(j_uid), Some(last_uid)) => j_uid == last_uid,
                _ => false,
            };

            if job.metadata.deletion_timestamp.is_some() {
                busy_nodes.insert(root.node.clone());
                if same_uid
                    && job_spec_digest(&job) == Some(expected_digest.as_str())
                    && let Some(prev) = prev_node_st
                {
                    if prev.verified
                        && node_verification_is_fresh(&model, root, Some(prev), node_stats)
                    {
                        let mut clean = prev.clone();
                        clean.message = None;
                        next_nodes.push(clean);
                        continue;
                    }
                    if !prev.verified
                        && verify_retry_cooldown_active(
                            &model.spec,
                            Some(prev),
                            root,
                            generation,
                            node_stats,
                            now,
                            config.verify_retry_interval_secs,
                        )
                    {
                        any_failed_on_current_gen = true;
                        outcome.deferred_nodes.push(root.node.clone());
                        next_nodes.push(prev.clone());
                        continue;
                    }
                }
                outcome.running_jobs.push(job_name.clone());
                next_nodes.push(pending_node_status(
                    prev_node_st,
                    root,
                    format!("Waiting for terminating verification Job `{job_name}`"),
                ));
                continue;
            }

            if job_spec_digest(&job) != Some(expected_digest.as_str()) {
                delete_job_if_exists(&jobs_api, &job_name).await?;
                if jobs_api.get_opt(&job_name).await?.is_some() {
                    busy_nodes.insert(root.node.clone());
                    outcome.running_jobs.push(job_name.clone());
                    next_nodes.push(pending_node_status(
                        prev_node_st,
                        root,
                        format!("Replacing outdated verification Job `{job_name}`"),
                    ));
                    continue;
                }
            } else {
                let checked_stats_digest = job_stats_digest(&job).map(ToString::to_string);
                let completed_secs = completed_job_duration_secs(&job);

                match classify_job(&job) {
                    JobPhase::Running => {
                        busy_nodes.insert(root.node.clone());
                        outcome.running_jobs.push(job_name.clone());
                        next_nodes.push(pending_node_status(
                            prev_node_st,
                            root,
                            format!("Running verification Job `{job_name}`"),
                        ));
                        continue;
                    }
                    JobPhase::Succeeded if same_uid => {
                        delete_job_if_exists(&jobs_api, &job_name).await?;
                        if let Some(prev) = prev_node_st {
                            if prev.verified
                                && node_verification_is_fresh(&model, root, Some(prev), node_stats)
                            {
                                let mut clean = prev.clone();
                                clean.message = None;
                                next_nodes.push(clean);
                                continue;
                            }
                            if !prev.verified
                                && verify_retry_cooldown_active(
                                    &model.spec,
                                    Some(prev),
                                    root,
                                    generation,
                                    node_stats,
                                    now,
                                    config.verify_retry_interval_secs,
                                )
                            {
                                any_failed_on_current_gen = true;
                                outcome.deferred_nodes.push(root.node.clone());
                                next_nodes.push(prev.clone());
                                continue;
                            }
                        }
                        if jobs_api.get_opt(&job_name).await?.is_some() {
                            busy_nodes.insert(root.node.clone());
                            outcome.running_jobs.push(job_name.clone());
                            next_nodes.push(pending_node_status(
                                prev_node_st,
                                root,
                                format!("Cleaning up completed verification Job `{job_name}`"),
                            ));
                            continue;
                        }
                    }
                    JobPhase::Succeeded => {
                        let maybe_log =
                            fetch_verify_job_pod_log(client, namespace, &job_name, job_uid).await?;
                        match maybe_log {
                            None => {
                                let msg = format!(
                                    "completed verification Job `{job_name}` produced no pod logs"
                                );
                                any_failed_on_current_gen = true;
                                outcome.failed_jobs.push((job_name.clone(), msg.clone()));
                                next_nodes.push(failed_node_status(
                                    prev_node_st,
                                    root,
                                    generation,
                                    job_uid,
                                    checked_stats_digest,
                                    msg,
                                    now,
                                ));
                                terminal_jobs_to_delete.push(job_name);
                                continue;
                            }
                            Some(log_text) => {
                                let parsed_res = parse_verify_job_report_from_logs(&log_text)
                                    .and_then(|rep| {
                                        apply_verify_job_report(
                                            &model, root, &rep, job_uid, generation, now,
                                        )
                                    });
                                match parsed_res {
                                    Ok((mut verified_st, layers)) => {
                                        verified_st.last_checked_stats_digest =
                                            checked_stats_digest.clone();
                                        if !layers.is_empty() {
                                            if let Some(existing_layers) = &latest_routed_layers
                                                && existing_layers != &layers
                                            {
                                                let msg = format!(
                                                    "routed layer geometry on node `{}` disagrees with sibling verified root",
                                                    root.node
                                                );
                                                any_failed_on_current_gen = true;
                                                outcome
                                                    .failed_jobs
                                                    .push((job_name.clone(), msg.clone()));
                                                next_nodes.push(failed_node_status(
                                                    prev_node_st,
                                                    root,
                                                    generation,
                                                    job_uid,
                                                    checked_stats_digest,
                                                    msg,
                                                    now,
                                                ));
                                                terminal_jobs_to_delete.push(job_name);
                                                continue;
                                            }
                                            latest_routed_layers = Some(layers);
                                        }
                                        if !node_verification_is_fresh(
                                            &model,
                                            root,
                                            Some(&verified_st),
                                            node_stats,
                                        ) {
                                            any_stale_after_complete = true;
                                            next_nodes.push(pending_node_status(
                                                Some(&verified_st),
                                                root,
                                                format!(
                                                    "Observed file stats on node `{}` changed after verification Job `{job_name}` ran",
                                                    root.node
                                                ),
                                            ));
                                            terminal_jobs_to_delete.push(job_name);
                                            continue;
                                        }
                                        outcome.completed_jobs.push(job_name.clone());
                                        if let Some(secs) = completed_secs {
                                            outcome
                                                .completed_durations
                                                .push((root.node.clone(), secs));
                                        }
                                        next_nodes.push(verified_st);
                                        terminal_jobs_to_delete.push(job_name);
                                        continue;
                                    }
                                    Err(err) => {
                                        let msg = err.to_string();
                                        any_failed_on_current_gen = true;
                                        outcome.failed_jobs.push((job_name.clone(), msg.clone()));
                                        next_nodes.push(failed_node_status(
                                            prev_node_st,
                                            root,
                                            generation,
                                            job_uid,
                                            checked_stats_digest,
                                            msg,
                                            now,
                                        ));
                                        terminal_jobs_to_delete.push(job_name);
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    JobPhase::Failed(_) if same_uid => {
                        delete_job_if_exists(&jobs_api, &job_name).await?;
                        if let Some(prev) = prev_node_st
                            && !prev.verified
                            && verify_retry_cooldown_active(
                                &model.spec,
                                Some(prev),
                                root,
                                generation,
                                node_stats,
                                now,
                                config.verify_retry_interval_secs,
                            )
                        {
                            any_failed_on_current_gen = true;
                            outcome.deferred_nodes.push(root.node.clone());
                            next_nodes.push(prev.clone());
                            continue;
                        }
                        if jobs_api.get_opt(&job_name).await?.is_some() {
                            busy_nodes.insert(root.node.clone());
                            outcome.running_jobs.push(job_name.clone());
                            next_nodes.push(pending_node_status(
                                prev_node_st,
                                root,
                                format!("Cleaning up failed verification Job `{job_name}`"),
                            ));
                            continue;
                        }
                    }
                    JobPhase::Failed(reason) => {
                        let detail =
                            fetch_verify_job_pod_log(client, namespace, &job_name, job_uid)
                                .await
                                .ok()
                                .flatten()
                                .and_then(|log| {
                                    log.lines()
                                        .rev()
                                        .map(str::trim)
                                        .find(|l| !l.is_empty())
                                        .map(ToString::to_string)
                                });
                        let msg = match detail {
                            Some(line) if !reason.contains(&line) => format!("{reason}: {line}"),
                            _ => reason,
                        };
                        any_failed_on_current_gen = true;
                        outcome.failed_jobs.push((job_name.clone(), msg.clone()));
                        next_nodes.push(failed_node_status(
                            prev_node_st,
                            root,
                            generation,
                            job_uid,
                            checked_stats_digest,
                            msg,
                            now,
                        ));
                        terminal_jobs_to_delete.push(job_name);
                        continue;
                    }
                }
            }
        }

        // No active or un-ingested Job exists for `(model, root.node)`.
        if node_verification_is_fresh(&model, root, prev_node_st, node_stats)
            && let Some(prev) = prev_node_st
        {
            let mut clean = prev.clone();
            clean.message = None;
            next_nodes.push(clean);
            continue;
        }

        if config
            .eligible_nodes
            .as_ref()
            .is_some_and(|set| !set.contains(&root.node))
        {
            any_parked_deferred = true;
            parked_deferred_nodes.push(root.node.clone());
            outcome.deferred_nodes.push(root.node.clone());
            next_nodes.push(pending_node_status(
                prev_node_st,
                root,
                format!(
                    "Deferred model verification on idle node `{}` while no active FweServing or FweExpertPlacement requires it",
                    root.node
                ),
            ));
            continue;
        }

        if verify_retry_cooldown_active(
            &model.spec,
            prev_node_st,
            root,
            generation,
            node_stats,
            now,
            config.verify_retry_interval_secs,
        ) && let Some(prev) = prev_node_st
        {
            any_failed_on_current_gen = true;
            outcome.deferred_nodes.push(root.node.clone());
            next_nodes.push(prev.clone());
            continue;
        }

        let cluster_node = nodes_api.get_opt(&root.node).await?;
        if !cluster_node_is_schedulable_for_verify(cluster_node.as_ref()) {
            outcome.deferred_nodes.push(root.node.clone());
            let reason_msg = if cluster_node.is_none() {
                format!("Cluster Node `{}` is not registered", root.node)
            } else {
                format!("Cluster Node `{}` is cordoned or not ready", root.node)
            };
            if first_unschedulable_msg.is_none() {
                first_unschedulable_msg = Some(reason_msg.clone());
            }
            next_nodes.push(pending_node_status(prev_node_st, root, reason_msg));
            continue;
        }

        if busy_nodes.contains(&root.node) {
            any_busy_deferred = true;
            outcome.deferred_nodes.push(root.node.clone());
            next_nodes.push(pending_node_status(
                prev_node_st,
                root,
                format!(
                    "Waiting for active model verification Job on node `{}`",
                    root.node
                ),
            ));
            continue;
        }

        let mut job = build_model_verify_job(
            &model,
            root,
            prev_node_st,
            cluster_node.as_ref(),
            Some(config.verify_active_deadline_secs),
            &config.verify_image,
        )
        .map_err(|e| OperatorError::Reconcile(e.to_string()))?;
        if let Some(stats) = node_stats {
            let sd = stat_snapshot_digest(stats);
            let sd_key = annotation_stats_digest_key();
            job.metadata
                .annotations
                .get_or_insert_with(BTreeMap::new)
                .insert(sd_key.clone(), sd.clone());
            if let Some(spec) = job.spec.as_mut()
                && let Some(tmpl_meta) = spec.template.metadata.as_mut()
            {
                tmpl_meta
                    .annotations
                    .get_or_insert_with(BTreeMap::new)
                    .insert(sd_key, sd);
            }
        }

        let _node_guard = acquire_node_verify_lock(&root.node).await;
        let recheck_jobs = all_jobs_api
            .list(&ListParams::default().labels(
                "app.kubernetes.io/managed-by=fwe-operator,app.kubernetes.io/component=model-verify",
            ))
            .await?;
        let became_busy = recheck_jobs.items.iter().any(|other| {
            let j_ns = other.metadata.namespace.as_deref().unwrap_or("");
            let j_name = other.metadata.name.as_deref().unwrap_or("");
            let is_ours = j_ns == namespace && own_expected_job_names.contains(j_name);
            !is_ours
                && (classify_job(other) == JobPhase::Running
                    || other.metadata.deletion_timestamp.is_some())
                && job_target_node_name(other).as_deref() == Some(root.node.as_str())
        });
        if became_busy {
            busy_nodes.insert(root.node.clone());
            any_busy_deferred = true;
            outcome.deferred_nodes.push(root.node.clone());
            next_nodes.push(pending_node_status(
                prev_node_st,
                root,
                format!(
                    "Waiting for active model verification Job on node `{}`",
                    root.node
                ),
            ));
            continue;
        }

        match jobs_api.create(&PostParams::default(), &job).await {
            Ok(_) => {
                busy_nodes.insert(root.node.clone());
                outcome.scheduled_jobs.push(job_name.clone());
                next_nodes.push(pending_node_status(
                    prev_node_st,
                    root,
                    format!("Scheduled verification Job `{job_name}`"),
                ));
            }
            Err(kube::Error::Api(resp)) if resp.code == 409 => {
                busy_nodes.insert(root.node.clone());
                outcome.running_jobs.push(job_name.clone());
                next_nodes.push(pending_node_status(
                    prev_node_st,
                    root,
                    format!("Verification Job `{job_name}` already running"),
                ));
            }
            Err(err) => return Err(err.into()),
        }
    }

    let all_verified = !next_nodes.is_empty() && next_nodes.iter().all(|n| n.verified);
    outcome.all_verified = all_verified;

    let any_verified_for_current_primary = next_nodes.iter().any(|n| n.verified);
    let can_retain_prev_routed_layers = any_verified_for_current_primary
        && prev_status_matches_current_spec_files(prev_status, &model.spec);
    let routed_layers = match latest_routed_layers {
        Some(layers) => layers,
        None if can_retain_prev_routed_layers => {
            prev_status.map_or_else(Vec::new, |s| s.routed_layers.clone())
        }
        None => Vec::new(),
    };

    let condition = if all_verified {
        build_verified_condition(
            prev_conditions,
            ConditionStatus::True,
            "AllRootsVerified",
            format!("Verified {} node root(s)", next_nodes.len()),
            generation,
            now,
        )
    } else if any_failed_on_current_gen {
        let first_err = next_nodes
            .iter()
            .filter(|n| !n.verified && n.observed_generation == generation)
            .find_map(|n| n.message.as_deref())
            .unwrap_or("One or more node roots failed model verification");
        build_verified_condition(
            prev_conditions,
            ConditionStatus::False,
            "VerificationFailed",
            first_err.to_string(),
            generation,
            now,
        )
    } else if !outcome.scheduled_jobs.is_empty()
        || !outcome.running_jobs.is_empty()
        || any_busy_deferred
        || any_stale_after_complete
    {
        let verified_count = next_nodes.iter().filter(|n| n.verified).count();
        build_verified_condition(
            prev_conditions,
            ConditionStatus::False,
            "VerificationInProgress",
            format!(
                "Verified {verified_count}/{} node root(s); verification in progress",
                next_nodes.len()
            ),
            generation,
            now,
        )
    } else if let Some(unready_msg) = first_unschedulable_msg {
        build_verified_condition(
            prev_conditions,
            ConditionStatus::False,
            "NodeNotReady",
            unready_msg,
            generation,
            now,
        )
    } else if any_parked_deferred {
        build_verified_condition(
            prev_conditions,
            ConditionStatus::False,
            "ParkedDeferral",
            format!(
                "Model verification deferred on idle node root(s): {}",
                parked_deferred_nodes.join(", ")
            ),
            generation,
            now,
        )
    } else {
        build_verified_condition(
            prev_conditions,
            ConditionStatus::False,
            "VerificationPending",
            "Model verification pending".to_string(),
            generation,
            now,
        )
    };

    let desired_status = FweModelStatus {
        nodes: next_nodes,
        routed_layers,
        gold_order_ids,
        conditions: vec![condition],
    };

    patch_fwemodel_status_if_changed(
        &models_api,
        namespace,
        model_name,
        rv,
        prev_status,
        &desired_status,
    )
    .await?;

    for job_name in &terminal_jobs_to_delete {
        delete_job_if_exists(&jobs_api, job_name).await?;
    }

    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;

    use fwe_operator_api::{
        API_GROUP, Condition, ConditionStatus, FweModel, FweModelSpec, ModelFamily, ModelFileMemo,
        ModelFileSpec, ModelNodeRootSpec, ModelSnapshotSpec, ModelSnapshotStatus, ModelStoreSpec,
        StoreFormat,
    };
    use jiff::{SignedDuration, Timestamp};
    use k8s_openapi::api::batch::v1::Job;
    use k8s_openapi::api::core::v1::{ConfigMap, Node, NodeSpec, NodeStatus, Taint};
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, Time};
    use kube::Resource;

    use crate::mock_k8s::MockApiserver;

    use super::{
        CONDITION_VERIFIED, ModelReconcileConfig, ModelVerifyError, NodeStatSnapshot,
        VerifyJobReport, apply_verify_job_report, build_model_verify_job,
        node_verification_is_fresh, normalize_sha256, parse_inspect_gguf_output,
        parse_verify_job_report_from_logs, parse_verify_store_output, reconcile_fwemodel,
        routed_layers_from_k3xs_json, validate_absolute_host_path, validate_fwemodel_spec,
        validate_relative_artifact_path, verify_job_name,
    };

    const GOLDEN_VERIFY_JOB_YAML: &str = include_str!("../testdata/golden/model-verify-job.yaml");

    const SHA_SHARD_1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const SHA_SHARD_2: &str = "2222222222222222222222222222222222222222222222222222222222222222";
    const SHA_STORE: &str = "3333333333333333333333333333333333333333333333333333333333333333";

    fn sample_fwemodel(name: &str, namespace: &str, nodes: &[&str]) -> FweModel {
        let roots = nodes
            .iter()
            .map(|n| ModelNodeRootSpec {
                node: (*n).to_string(),
                host_path: "/var/lib/fwe/models/glm-q2".to_string(),
                store_host_path: Some("/var/lib/fwe/store".to_string()),
                snapshot_host_path: None,
            })
            .collect();
        let mut m = FweModel::new(
            name,
            FweModelSpec {
                family: ModelFamily::Glm5,
                quant: "UD-Q2_K_XL".to_string(),
                files: vec![
                    ModelFileSpec {
                        path: "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
                        sha256: SHA_SHARD_1.to_string(),
                    },
                    ModelFileSpec {
                        path: "GLM-5.3-Flash-UD-Q2_K_XL-00002-of-00002.gguf".to_string(),
                        sha256: SHA_SHARD_2.to_string(),
                    },
                ],
                store: Some(ModelStoreSpec {
                    path: "experts-q2.k3xs".to_string(),
                    format: StoreFormat::K3xsV1,
                    sha256: SHA_STORE.to_string(),
                }),
                snapshot: Some(ModelSnapshotSpec {
                    path: "experts-q2.k3sn".to_string(),
                    optional: true,
                }),
                roots,
            },
        );
        m.metadata.namespace = Some(namespace.to_string());
        m.metadata.uid = Some("00000000-0000-0000-0000-000000000001".to_string());
        m
    }

    fn sample_cluster_node(name: &str) -> Node {
        let mut labels = BTreeMap::new();
        labels.insert("kubernetes.io/hostname".to_string(), name.to_string());
        labels.insert("kubernetes.io/arch".to_string(), "amd64".to_string());
        Node {
            metadata: ObjectMeta {
                name: Some(name.to_string()),
                labels: Some(labels),
                ..Default::default()
            },
            spec: Some(NodeSpec {
                taints: Some(vec![Taint {
                    key: "nvidia.com/gpu".to_string(),
                    value: Some("present".to_string()),
                    effect: "NoSchedule".to_string(),
                    ..Default::default()
                }]),
                ..Default::default()
            }),
            status: Some(NodeStatus::default()),
        }
    }

    fn sample_report_json(node: &str, mtime_shard1: i64, mtime_shard2: i64) -> String {
        let report = VerifyJobReport {
            node: node.to_string(),
            verified_at: None,
            files: vec![
                ModelFileMemo {
                    path: "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
                    sha256: SHA_SHARD_1.to_string(),
                    size_bytes: 53_687_091_200,
                    mtime_unix: mtime_shard1,
                },
                ModelFileMemo {
                    path: "GLM-5.3-Flash-UD-Q2_K_XL-00002-of-00002.gguf".to_string(),
                    sha256: SHA_SHARD_2.to_string(),
                    size_bytes: 52_613_349_376,
                    mtime_unix: mtime_shard2,
                },
            ],
            store: Some(ModelFileMemo {
                path: "experts-q2.k3xs".to_string(),
                sha256: SHA_STORE.to_string(),
                size_bytes: 89_128_960_000,
                mtime_unix: 1_766_140_000,
            }),
            snapshot: Some(ModelSnapshotStatus {
                path: "experts-q2.k3sn".to_string(),
                present: false,
                sha256: None,
                size_bytes: None,
                mtime_unix: None,
            }),
            inspect_gguf_stdout:
                "Model: GLM-5.3-Flash\nGGUF v3 (2 shard(s)): 774 tensors (0 IQ4_XS), payload=101376.0 MiB"
                    .to_string(),
            verify_store_stdout: Some(
                "verify-store OK: layout equals the GGUF plan; 10752 records in 42 layers byte-equal (89128960000 bytes)"
                    .to_string(),
            ),
            routed_layers: Vec::new(),
        };
        serde_json::to_string(&report).unwrap_or_default()
    }

    #[test]
    fn golden_model_verify_job_template_matches_committed_yaml()
    -> Result<(), Box<dyn std::error::Error>> {
        let model = sample_fwemodel("glm-5-3-flash-q2", "inference", &["node-a"]);
        let job = build_model_verify_job(
            &model,
            &model.spec.roots[0],
            None,
            None,
            Some(3600),
            "ghcr.io/xerootg/fwe-engine@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        )?;
        let mut rendered = serde_saphyr::to_string(&job)?;
        if !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        assert_eq!(
            rendered, GOLDEN_VERIFY_JOB_YAML,
            "generated verify Job YAML drifted from testdata/golden/model-verify-job.yaml"
        );
        Ok(())
    }

    #[test]
    fn verify_job_name_prevents_hyphen_boundary_collisions_and_fits_dns_limit() {
        let a = verify_job_name("model-a", "b-node");
        let b = verify_job_name("model", "a-b-node");
        assert_ne!(a, b);
        assert!(a.len() <= 63);
        assert!(b.len() <= 63);

        let long_m = "m".repeat(120);
        let long_n = "n".repeat(120);
        let c = verify_job_name(&long_m, &long_n);
        assert!(c.len() <= 63);
        assert!(c.starts_with("fwe-verify-"));
    }

    #[test]
    fn parsers_validate_inspect_gguf_verify_store_and_paths()
    -> Result<(), Box<dyn std::error::Error>> {
        let vs = parse_verify_store_output(
            "Opening store...\nverify-store OK: layout equals the GGUF plan; 10752 records in 42 layers byte-equal (89128960000 bytes)\n",
        )?;
        assert_eq!(vs.records, 10_752);
        assert_eq!(vs.layers, 42);
        assert_eq!(vs.bytes, 89_128_960_000);
        assert!(parse_verify_store_output("verify-store FAILED").is_err());
        assert!(parse_verify_store_output(
            "verify-store OK: layout equals the GGUF plan; 0 records in 42 layers byte-equal (100 bytes)"
        ).is_err());

        let ig = parse_inspect_gguf_output(
            "gguf_types: blk.*.ffn_*_exps: IQ2_XS/IQ3_XXS/IQ4_XS, spine Q5_K/Q6_K\nGGUF v3 (4 shard(s)): 774 tensors (126 IQ4_XS), payload=103942.4 MiB\n",
        )?;
        assert_eq!(ig.version, 3);
        assert_eq!(ig.shards, 4);
        assert_eq!(ig.tensors, 774);
        assert!(ig.summary_line.contains("IQ2_XS/IQ3_XXS/IQ4_XS"));

        assert!(validate_relative_artifact_path("GLM-5.3-Flash-00001-of-00002.gguf").is_ok());
        assert!(validate_relative_artifact_path("vision/mmproj-f16.gguf").is_ok());
        assert!(validate_relative_artifact_path("../escape.gguf").is_err());
        assert!(validate_relative_artifact_path("/abs.gguf").is_err());
        assert!(validate_relative_artifact_path("bad'quote.gguf").is_err());

        assert!(validate_absolute_host_path("/var/lib/fwe/models/glm-q2").is_ok());
        assert!(validate_absolute_host_path("/").is_err());
        assert!(validate_absolute_host_path("relative/dir").is_err());
        assert!(validate_absolute_host_path("/var/lib/fwe/../etc").is_err());
        assert!(validate_absolute_host_path("/var/lib/fwe/trailing/").is_err());

        assert_eq!(
            normalize_sha256("ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789")?,
            "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
        );
        assert!(matches!(
            normalize_sha256("short"),
            Err(ModelVerifyError::InvalidSha256(_))
        ));

        let sidecar = include_str!("../../fwe-place/testdata/m.k3xs.json");
        let layers = routed_layers_from_k3xs_json(sidecar)?;
        assert_eq!(layers.len(), 4);
        assert_eq!(layers[0].layer, 3);

        let bad_model = FweModel::new(
            "bad",
            FweModelSpec {
                family: ModelFamily::Glm5,
                quant: "UD-Q2_K_XL".to_string(),
                files: Vec::new(),
                store: None,
                snapshot: None,
                roots: Vec::new(),
            },
        );
        assert!(validate_fwemodel_spec(&bad_model.spec).is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn generated_verify_shell_script_executes_and_skips_unchanged_memoized_files()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let bin_dir = tmp.path().join("bin");
        let models_dir = tmp.path().join("models");
        let store_dir = tmp.path().join("store");
        let hash_log = tmp.path().join("hashed.log");
        fs::create_dir_all(&bin_dir)?;
        fs::create_dir_all(&models_dir)?;
        fs::create_dir_all(&store_dir)?;

        let shard1_bytes = b"synthetic-gguf-shard-1-payload";
        let shard2_bytes = b"synthetic-gguf-shard-2-payload";
        let store_bytes = b"synthetic-k3xs-store-payload";
        let shard1_path = models_dir.join("shard-00001-of-00002.gguf");
        let shard2_path = models_dir.join("shard-00002-of-00002.gguf");
        let store_path = store_dir.join("experts.k3xs");
        fs::write(&shard1_path, shard1_bytes)?;
        fs::write(&shard2_path, shard2_bytes)?;
        fs::write(&store_path, store_bytes)?;

        // Compute actual sha256 digests using system sha256sum.
        let sha_of = |p: &std::path::Path| -> Result<String, Box<dyn std::error::Error>> {
            let out = Command::new("sha256sum").arg(p).output()?;
            assert!(out.status.success());
            let text = String::from_utf8(out.stdout)?;
            Ok(text
                .split_ascii_whitespace()
                .next()
                .unwrap_or("")
                .to_string())
        };
        let sha1 = sha_of(&shard1_path)?;
        let sha2 = sha_of(&shard2_path)?;
        let sha_st = sha_of(&store_path)?;

        // Stub `fwe` binary (including quotes, backslashes, and tabs in inspect-gguf output) and wrapper `sha256sum` logger.
        let real_sha256sum_out = Command::new("sh")
            .args(["-c", "command -v sha256sum"])
            .output()?;
        let real_sha256sum = String::from_utf8(real_sha256sum_out.stdout)?
            .trim()
            .to_string();

        let fwe_script = bin_dir.join("fwe");
        fs::write(
            &fwe_script,
            "#!/bin/sh\nset -eu\ncase \"$1\" in\n  inspect-gguf)\n    printf 'Model: \"GLM\"\\\\test\\t\\b\\f\\033[32march\\033[0m\\nGGUF v3 (2 shard(s)): 774 tensors (0 IQ4_XS), payload=12.5 MiB\\n'\n    ;;\n  verify-store)\n    printf 'verify-store OK: layout equals the GGUF plan; 64 records in 4 layers byte-equal (28 bytes)\\n'\n    ;;\n  *)\n    exit 2\n    ;;\nesac\n",
        )?;
        fs::set_permissions(&fwe_script, fs::Permissions::from_mode(0o755))?;

        let sha_wrapper = bin_dir.join("sha256sum");
        fs::write(
            &sha_wrapper,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$1\" >> '{}'\nexec '{}' \"$@\"\n",
                hash_log.display(),
                real_sha256sum
            ),
        )?;
        fs::set_permissions(&sha_wrapper, fs::Permissions::from_mode(0o755))?;

        let mut model = FweModel::new(
            "glm-exec",
            FweModelSpec {
                family: ModelFamily::Glm5,
                quant: "UD-Q2_K_XL".to_string(),
                files: vec![
                    ModelFileSpec {
                        path: "shard-00001-of-00002.gguf".to_string(),
                        sha256: sha1,
                    },
                    ModelFileSpec {
                        path: "shard-00002-of-00002.gguf".to_string(),
                        sha256: sha2,
                    },
                ],
                store: Some(ModelStoreSpec {
                    path: "experts.k3xs".to_string(),
                    format: StoreFormat::K3xsV1,
                    sha256: sha_st,
                }),
                snapshot: Some(ModelSnapshotSpec {
                    path: "warm.k3sn".to_string(),
                    optional: true,
                }),
                roots: vec![ModelNodeRootSpec {
                    node: "node-a".to_string(),
                    host_path: "/var/lib/fwe/models".to_string(),
                    store_host_path: Some("/var/lib/fwe/store".to_string()),
                    snapshot_host_path: None,
                }],
            },
        );
        model.metadata.namespace = Some("inference".to_string());

        let job1 = build_model_verify_job(
            &model,
            &model.spec.roots[0],
            None,
            None,
            Some(600),
            "fwe:test",
        )?;
        let script1 = job1
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|ps| ps.containers.first())
            .and_then(|c| c.command.as_ref())
            .and_then(|cmd| cmd.get(2))
            .cloned()
            .unwrap_or_default();

        let orig_path = std::env::var("PATH").unwrap_or_default();
        let test_path = format!("{}:{orig_path}", bin_dir.display());
        let out1 = Command::new("/bin/sh")
            .args(["-c", &script1])
            .env("PATH", &test_path)
            .env("FWE_NODE_NAME", "node-a")
            .env("FWE_MODEL_DIR", &models_dir)
            .env("FWE_STORE_DIR", &store_dir)
            .env("FWE_SNAPSHOT_DIR", &store_dir)
            .output()?;
        assert!(
            out1.status.success(),
            "verify script failed: {}",
            String::from_utf8_lossy(&out1.stderr)
        );
        let stdout1 = String::from_utf8(out1.stdout)?;
        let report1 = parse_verify_job_report_from_logs(&format!(
            "stderr warning before JSON\n{stdout1}trailing info\n"
        ))?;
        assert!(
            report1
                .inspect_gguf_stdout
                .contains("Model: \"GLM\"\\test\t\x08\x0c\x1b[32march\x1b[0m")
        );
        let now = "2026-12-19T12:00:00Z".parse::<Timestamp>()?;
        let (verified_status, _) = apply_verify_job_report(
            &model,
            &model.spec.roots[0],
            &report1,
            Some("uid-1"),
            Some(1),
            now,
        )?;
        assert!(verified_status.verified);

        let hashed_first = fs::read_to_string(&hash_log)?;
        assert_eq!(
            hashed_first.lines().count(),
            3,
            "first run must hash all 3 files"
        );

        // Second run with `existing_node_status = Some(&verified_status)` and unchanged files hashes 0 files:
        fs::write(&hash_log, "")?;
        let job2 = build_model_verify_job(
            &model,
            &model.spec.roots[0],
            Some(&verified_status),
            None,
            Some(600),
            "fwe:test",
        )?;
        let script2 = job2
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|ps| ps.containers.first())
            .and_then(|c| c.command.as_ref())
            .and_then(|cmd| cmd.get(2))
            .cloned()
            .unwrap_or_default();
        let out2 = Command::new("/bin/sh")
            .args(["-c", &script2])
            .env("PATH", &test_path)
            .env("FWE_NODE_NAME", "node-a")
            .env("FWE_MODEL_DIR", &models_dir)
            .env("FWE_STORE_DIR", &store_dir)
            .env("FWE_SNAPSHOT_DIR", &store_dir)
            .output()?;
        assert!(out2.status.success());
        let hashed_second = fs::read_to_string(&hash_log)?;
        assert_eq!(
            hashed_second.lines().count(),
            0,
            "memoized unchanged files must not invoke sha256sum"
        );

        // Corrupting shard 2's size/content causes memo miss + sha256sum failure (nonzero exit):
        fs::write(&shard2_path, b"corrupted-shard-2-bytes-longer-length")?;
        let out3 = Command::new("/bin/sh")
            .args(["-c", &script2])
            .env("PATH", &test_path)
            .env("FWE_NODE_NAME", "node-a")
            .env("FWE_MODEL_DIR", &models_dir)
            .env("FWE_STORE_DIR", &store_dir)
            .env("FWE_SNAPSHOT_DIR", &store_dir)
            .output()?;
        assert!(!out3.status.success(), "corrupted shard must exit nonzero");
        Ok(())
    }

    #[tokio::test]
    async fn changed_mtime_triggers_one_verify_job_while_unchanged_triggers_none()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;

        let models_col = format!(
            "/apis/{}/namespaces/inference/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );
        let jobs_col = "/apis/batch/v1/namespaces/inference/jobs";
        let cms_col = "/api/v1/namespaces/inference/configmaps";

        server.seed("/api/v1/nodes", &sample_cluster_node("node-a"))?;

        // Seed a gold-table ConfigMap keyed by primary shard sha256 to populate status.goldOrderIds.
        let mut gold_labels = BTreeMap::new();
        gold_labels.insert(format!("{API_GROUP}/component"), "gold-table".to_string());
        let mut gold_data = BTreeMap::new();
        gold_data.insert("model_sha256".to_string(), SHA_SHARD_1.to_string());
        gold_data.insert(
            "order_id".to_string(),
            "cuda-mmvq-fourwarp-fastmath@028082ef8".to_string(),
        );
        let gold_cm = ConfigMap {
            metadata: ObjectMeta {
                name: Some("glm-golds".to_string()),
                namespace: Some("inference".to_string()),
                labels: Some(gold_labels),
                ..Default::default()
            },
            data: Some(gold_data),
            ..Default::default()
        };
        server.seed(cms_col, &gold_cm)?;

        let model = sample_fwemodel("glm-5-3-flash-q2", "inference", &["node-a"]);
        server.seed(&models_col, &model)?;

        // 1. Initial reconcile schedules exactly one verify Job on `node-a`.
        let out1 =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-5-3-flash-q2", None, t0).await?;
        let job_name = verify_job_name("glm-5-3-flash-q2", "node-a");
        assert_eq!(out1.scheduled_jobs, vec![job_name.clone()]);
        assert!(!out1.all_verified);

        let created_job: Option<Job> = server.get_stored(jobs_col, &job_name);
        assert!(created_job.is_some());
        // Verify node GPU workload taint was tolerated automatically.
        let pod_tols = created_job
            .as_ref()
            .and_then(|j| j.spec.as_ref())
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|ps| ps.tolerations.as_ref());
        assert!(
            pod_tols.is_some_and(|t| t
                .iter()
                .any(|tol| tol.key.as_deref() == Some("nvidia.com/gpu"))),
            "verify Job must tolerate target node's nvidia.com/gpu workload taint"
        );

        // 2. Complete the Job and reconcile: status becomes `Verified = True` with file memos and `goldOrderIds`.
        server.complete_job_with_log(
            "inference",
            &job_name,
            &sample_report_json("node-a", 1_766_140_000, 1_766_140_000),
        )?;
        let out2 =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-5-3-flash-q2", None, t0).await?;
        assert_eq!(out2.completed_jobs, vec![job_name.clone()]);
        assert!(out2.all_verified);

        let stored_model: FweModel = server
            .get_stored(&models_col, "glm-5-3-flash-q2")
            .ok_or("missing stored FweModel")?;
        let st = stored_model
            .status
            .as_ref()
            .ok_or("missing FweModel status")?;
        assert_eq!(
            st.gold_order_ids,
            vec!["cuda-mmvq-fourwarp-fastmath@028082ef8".to_string()]
        );
        assert_eq!(st.conditions.len(), 1);
        assert_eq!(st.conditions[0].type_, CONDITION_VERIFIED);
        assert_eq!(st.conditions[0].status, ConditionStatus::True);
        assert!(node_verification_is_fresh(
            &stored_model,
            &stored_model.spec.roots[0],
            Some(&st.nodes[0]),
            None
        ));

        // 3. Unchanged `(size, mtime)` triggers ZERO verify Jobs and ZERO API writes!
        let mut unchanged_files = BTreeMap::new();
        unchanged_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
            (53_687_091_200, 1_766_140_000),
        );
        unchanged_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00002-of-00002.gguf".to_string(),
            (52_613_349_376, 1_766_140_000),
        );
        let mut stats_map = BTreeMap::new();
        stats_map.insert(
            "node-a".to_string(),
            NodeStatSnapshot {
                files: unchanged_files.clone(),
                store: Some((89_128_960_000, 1_766_140_000)),
                snapshot: Some(None),
            },
        );
        server.clear_writes();
        let out3 = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-5-3-flash-q2",
            Some(&stats_map),
            t0 + SignedDuration::from_secs(60),
        )
        .await?;
        assert!(out3.scheduled_jobs.is_empty());
        assert!(out3.all_verified);
        assert!(
            server.writes().is_empty(),
            "unchanged file stats must cause zero Job creations and zero status patch churn"
        );

        // 4. Changed `mtime` on shard 1 triggers EXACTLY ONE verify Job!
        let mut changed_files = unchanged_files;
        changed_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
            (53_687_091_200, 1_766_145_999),
        );
        stats_map.insert(
            "node-a".to_string(),
            NodeStatSnapshot {
                files: changed_files,
                store: Some((89_128_960_000, 1_766_140_000)),
                snapshot: Some(None),
            },
        );
        let out4 = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-5-3-flash-q2",
            Some(&stats_map),
            t0 + SignedDuration::from_secs(120),
        )
        .await?;
        assert_eq!(out4.scheduled_jobs, vec![job_name]);
        assert!(!out4.all_verified);
        Ok(())
    }

    #[tokio::test]
    async fn enforces_at_most_one_verify_job_per_node_across_models_and_namespaces()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;

        server.seed("/api/v1/nodes", &sample_cluster_node("node-a"))?;
        server.seed("/api/v1/nodes", &sample_cluster_node("node-b"))?;

        let col_ns1 = format!(
            "/apis/{}/namespaces/ns-alpha/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );
        let col_ns2 = format!(
            "/apis/{}/namespaces/ns-beta/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );

        let model1 = sample_fwemodel("model-one", "ns-alpha", &["node-a", "node-b"]);
        let mut model2 = sample_fwemodel("model-two", "ns-beta", &["node-a"]);
        model2.metadata.uid = Some("00000000-0000-0000-0000-000000000002".to_string());
        server.seed(&col_ns1, &model1)?;
        server.seed(&col_ns2, &model2)?;

        // 1. Reconciling `model-one` schedules one Job on `node-a` and one Job on `node-b` (distinct nodes).
        let out_m1 = reconcile_fwemodel(&client, &cfg, "ns-alpha", "model-one", None, t0).await?;
        let job_m1_a = verify_job_name("model-one", "node-a");
        let job_m1_b = verify_job_name("model-one", "node-b");
        assert_eq!(out_m1.scheduled_jobs, vec![job_m1_a.clone(), job_m1_b]);

        // 2. Reconciling `model-two` while `model-one`'s Job is active on `node-a` schedules ZERO Jobs!
        let out_m2_blocked =
            reconcile_fwemodel(&client, &cfg, "ns-beta", "model-two", None, t0).await?;
        assert!(
            out_m2_blocked.scheduled_jobs.is_empty(),
            "must never run two verify Jobs on `node-a` simultaneously"
        );
        assert_eq!(out_m2_blocked.deferred_nodes, vec!["node-a".to_string()]);

        // 3. Once `model-one`'s Job on `node-a` completes and is cleaned up, `model-two` schedules its Job on `node-a`.
        server.complete_job_with_log(
            "ns-alpha",
            &job_m1_a,
            &sample_report_json("node-a", 1_766_140_000, 1_766_140_000),
        )?;
        let _ = reconcile_fwemodel(&client, &cfg, "ns-alpha", "model-one", None, t0).await?;

        let out_m2_unblocked =
            reconcile_fwemodel(&client, &cfg, "ns-beta", "model-two", None, t0).await?;
        assert_eq!(
            out_m2_unblocked.scheduled_jobs,
            vec![verify_job_name("model-two", "node-a")]
        );
        Ok(())
    }

    #[tokio::test]
    async fn failure_cooldown_prevents_hot_loop_while_spec_update_retries_immediately()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;

        let models_col = format!(
            "/apis/{}/namespaces/inference/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );
        server.seed("/api/v1/nodes", &sample_cluster_node("node-a"))?;
        let model = sample_fwemodel("glm-fail", "inference", &["node-a"]);
        server.seed(&models_col, &model)?;

        let job_name = verify_job_name("glm-fail", "node-a");
        let out1 = reconcile_fwemodel(&client, &cfg, "inference", "glm-fail", None, t0).await?;
        assert_eq!(out1.scheduled_jobs, vec![job_name.clone()]);

        // Fail the Job with a digest mismatch message.
        server.fail_job(
            "inference",
            &job_name,
            "BackoffLimitExceeded",
            Some("sha256 mismatch for shard 1"),
        )?;
        let out2 = reconcile_fwemodel(&client, &cfg, "inference", "glm-fail", None, t0).await?;
        assert_eq!(out2.failed_jobs.len(), 1);
        assert!(!out2.all_verified);

        // Immediate watch-triggered re-reconcile within cooldown schedules ZERO Jobs (no NVMe hot loop):
        let out3 = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-fail",
            None,
            t0 + SignedDuration::from_secs(10),
        )
        .await?;
        assert!(out3.scheduled_jobs.is_empty());
        assert_eq!(out3.deferred_nodes, vec!["node-a".to_string()]);

        // Updating `FweModel.spec` (bumping `.metadata.generation`) bypasses cooldown immediately:
        let mut fixed_model: FweModel = server
            .get_stored(&models_col, "glm-fail")
            .ok_or("missing FweModel")?;
        fixed_model.metadata.generation = Some(2);
        server.seed(&models_col, &fixed_model)?;

        let out4 = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-fail",
            None,
            t0 + SignedDuration::from_secs(15),
        )
        .await?;
        assert_eq!(out4.scheduled_jobs, vec![job_name]);
        Ok(())
    }

    #[tokio::test]
    async fn handles_spec_drift_orphan_roots_invalid_spec_unready_nodes_and_foreign_jobs()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;

        let models_col = format!(
            "/apis/{}/namespaces/inference/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );
        let jobs_col = "/apis/batch/v1/namespaces/inference/jobs";

        // 1. Unregistered node defers scheduling with `NodeNotReady`:
        let model_unready = sample_fwemodel("glm-drift", "inference", &["node-missing"]);
        server.seed(&models_col, &model_unready)?;
        let out_unready =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-drift", None, t0).await?;
        assert!(out_unready.scheduled_jobs.is_empty());
        assert_eq!(out_unready.deferred_nodes, vec!["node-missing".to_string()]);

        // 2. Register `node-a` and `node-b`, schedule both, then update `spec.roots` to drop `node-b`
        // and change `node-a`'s `hostPath` while `node-a`'s old Job already completed:
        server.seed("/api/v1/nodes", &sample_cluster_node("node-a"))?;
        server.seed("/api/v1/nodes", &sample_cluster_node("node-b"))?;
        let mut model_two = sample_fwemodel("glm-drift", "inference", &["node-a", "node-b"]);
        model_two.metadata.generation = Some(2);
        server.seed(&models_col, &model_two)?;

        let out_sched =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-drift", None, t0).await?;
        let job_a = verify_job_name("glm-drift", "node-a");
        let job_b = verify_job_name("glm-drift", "node-b");
        assert_eq!(out_sched.scheduled_jobs, vec![job_a.clone(), job_b.clone()]);

        // Complete `job_a` (built for old `/var/lib/fwe/models/glm-q2`), then change `hostPath`
        // and drop `node-b` before reconciling:
        server.complete_job_with_log(
            "inference",
            &job_a,
            &sample_report_json("node-a", 1_766_140_000, 1_766_140_000),
        )?;
        let mut model_drifted: FweModel = server
            .get_stored(&models_col, "glm-drift")
            .ok_or("missing FweModel")?;
        model_drifted.spec.roots.truncate(1);
        model_drifted.spec.roots[0].host_path = "/var/lib/fwe/models/glm-q2-v2".to_string();
        model_drifted.metadata.generation = Some(3);
        server.seed(&models_col, &model_drifted)?;

        let out_drift =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-drift", None, t0).await?;
        // Stale `job_a` was discarded (not ingested!) and a fresh `job_a` was created; orphan `job_b` was deleted!
        assert!(out_drift.completed_jobs.is_empty());
        assert_eq!(out_drift.scheduled_jobs, vec![job_a]);
        assert!(!out_drift.all_verified);
        assert!(
            server.get_stored::<Job>(jobs_col, &job_b).is_none(),
            "orphan verify Job for removed root `node-b` must be deleted"
        );

        // 3. Invalid `FweModel.spec` sets `Verified = False, reason = "InvalidSpec"` and cleans up owned Jobs:
        let mut bad_spec_model: FweModel = server
            .get_stored(&models_col, "glm-drift")
            .ok_or("missing FweModel")?;
        bad_spec_model.spec.files[0].sha256 = "not-hex".to_string();
        bad_spec_model.metadata.generation = Some(4);
        server.seed(&models_col, &bad_spec_model)?;
        let out_bad = reconcile_fwemodel(&client, &cfg, "inference", "glm-drift", None, t0).await?;
        assert!(!out_bad.all_verified);
        let stored_bad: FweModel = server
            .get_stored(&models_col, "glm-drift")
            .ok_or("missing FweModel")?;
        assert_eq!(
            stored_bad
                .status
                .as_ref()
                .and_then(|s| s.conditions.first())
                .map(|c| c.reason.as_str()),
            Some("InvalidSpec")
        );

        // 4. Foreign Job collision refuses reconciliation cleanly:
        let foreign_model = sample_fwemodel("glm-foreign", "inference", &["node-a"]);
        server.seed(&models_col, &foreign_model)?;
        let colliding_name = verify_job_name("glm-foreign", "node-a");
        let foreign_job = Job {
            metadata: ObjectMeta {
                name: Some(colliding_name),
                namespace: Some("inference".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        server.seed(jobs_col, &foreign_job)?;
        assert!(
            reconcile_fwemodel(&client, &cfg, "inference", "glm-foreign", None, t0)
                .await
                .is_err()
        );
        Ok(())
    }

    #[tokio::test]
    async fn preserves_memos_across_pending_ticks_orders_status_before_delete_and_guards_paths()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_operator_api::ModelRoutedLayerLayout;
        use k8s_openapi::api::core::v1::{Pod, PodStatus};
        use k8s_openapi::apimachinery::pkg::apis::meta::v1::OwnerReference;

        let server = MockApiserver::new();
        let client = server.client();
        let cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;

        let models_col = format!(
            "/apis/{}/namespaces/inference/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );
        let jobs_col = "/apis/batch/v1/namespaces/inference/jobs";
        let pods_col = "/api/v1/namespaces/inference/pods";

        server.seed("/api/v1/nodes", &sample_cluster_node("node-a"))?;
        server.seed("/api/v1/nodes", &sample_cluster_node("node-b"))?;

        // 1. Verify `node-a` with an earlier evicted `Failed` pod (`aa-evicted`) alongside the
        // replacement `Succeeded` pod (`zz-succeeded`), and assert `/status` PATCH precedes Job DELETE:
        let model = sample_fwemodel("glm-inv", "inference", &["node-a", "node-b"]);
        server.seed(&models_col, &model)?;
        let job_a = verify_job_name("glm-inv", "node-a");
        let job_b = verify_job_name("glm-inv", "node-b");
        let out1 = reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", None, t0).await?;
        assert_eq!(out1.scheduled_jobs, vec![job_a.clone(), job_b.clone()]);

        let stored_job_a: Job = server
            .get_stored(jobs_col, &job_a)
            .ok_or("missing scheduled Job A")?;
        let job_a_uid = stored_job_a.metadata.uid.clone().unwrap_or_default();
        let mut pod_labels = BTreeMap::new();
        pod_labels.insert("batch.kubernetes.io/job-name".to_string(), job_a.clone());
        pod_labels.insert(
            "batch.kubernetes.io/controller-uid".to_string(),
            job_a_uid.clone(),
        );
        let evicted_pod = Pod {
            metadata: ObjectMeta {
                name: Some(format!("aa-evicted-{job_a}")),
                namespace: Some("inference".to_string()),
                labels: Some(pod_labels),
                owner_references: Some(vec![OwnerReference {
                    api_version: "batch/v1".to_string(),
                    kind: "Job".to_string(),
                    name: job_a.clone(),
                    uid: job_a_uid,
                    controller: Some(true),
                    block_owner_deletion: Some(true),
                }]),
                ..Default::default()
            },
            status: Some(PodStatus {
                phase: Some("Failed".to_string()),
                reason: Some("Evicted".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        server.seed(pods_col, &evicted_pod)?;

        let mut report_a: VerifyJobReport =
            serde_json::from_str(&sample_report_json("node-a", 1_766_140_000, 1_766_140_000))?;
        report_a.verify_store_stdout = Some(
            "verify-store OK: layout equals the GGUF plan; 256 records in 1 layers byte-equal (8060928 bytes)"
                .to_string(),
        );
        report_a.routed_layers = vec![ModelRoutedLayerLayout {
            layer: 3,
            n_experts: 256,
            gate_type: 17,
            up_type: 17,
            down_type: 18,
            gate_bytes: 2_424_832,
            up_bytes: 2_424_832,
            down_bytes: 3_211_264,
        }];
        server.complete_job_with_log("inference", &job_a, &serde_json::to_string(&report_a)?)?;
        server.clear_writes();

        let out2 = reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", None, t0).await?;
        assert_eq!(out2.completed_jobs, vec![job_a.clone()]);
        let writes = server.writes();
        let status_idx = writes
            .iter()
            .position(|w| w.is_status && w.method == "PATCH")
            .ok_or("missing status PATCH")?;
        let delete_idx = writes
            .iter()
            .position(|w| w.method == "DELETE" && w.path.ends_with(&job_a))
            .ok_or("missing Job DELETE")?;
        assert!(
            status_idx < delete_idx,
            "status PATCH ({status_idx}) must commit before terminal Job DELETE ({delete_idx})"
        );

        // 2. Sibling root `node-b` completing on a later tick with conflicting `routed_layers` is rejected:
        let mut report_b = report_a.clone();
        report_b.node = "node-b".to_string();
        report_b.routed_layers[0].n_experts = 128;
        server.complete_job_with_log("inference", &job_b, &serde_json::to_string(&report_b)?)?;
        let out3 = reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", None, t0).await?;
        assert_eq!(out3.failed_jobs.len(), 1);
        assert!(!out3.all_verified);

        // 3. Failure cooldown holds when `observed_stats` is `Some(...)` with unchanged stats,
        // and releases immediately when `observed_stats` changes:
        let mut b_files = BTreeMap::new();
        b_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
            (53_687_091_200, 1_766_140_000),
        );
        b_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00002-of-00002.gguf".to_string(),
            (52_613_349_376, 1_766_140_000),
        );
        let mut stats_b = BTreeMap::new();
        stats_b.insert(
            "node-b".to_string(),
            NodeStatSnapshot {
                files: b_files.clone(),
                store: Some((89_128_960_000, 1_766_140_000)),
                snapshot: Some(None),
            },
        );
        // Advance past first cooldown so a Job runs with `Some(&stats_b)` and fails:
        let t1 = t0 + SignedDuration::from_secs(400);
        let out4 =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", Some(&stats_b), t1).await?;
        assert_eq!(out4.scheduled_jobs, vec![job_b.clone()]);
        server.fail_job("inference", &job_b, "BackoffLimitExceeded", Some("corrupt"))?;
        let _ =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", Some(&stats_b), t1).await?;

        // Next tick 10s later with the SAME `Some(&stats_b)` MUST hold cooldown (zero scheduled Jobs):
        let out5 = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-inv",
            Some(&stats_b),
            t1 + SignedDuration::from_secs(10),
        )
        .await?;
        assert!(
            out5.scheduled_jobs.is_empty(),
            "cooldown must hold when observed_stats is unchanged"
        );
        assert_eq!(out5.deferred_nodes, vec!["node-b".to_string()]);

        // Changing `mtime` in `stats_b` releases cooldown immediately:
        b_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
            (53_687_091_200, 1_766_150_000),
        );
        stats_b.insert(
            "node-b".to_string(),
            NodeStatSnapshot {
                files: b_files,
                store: Some((89_128_960_000, 1_766_140_000)),
                snapshot: Some(None),
            },
        );
        let out6 = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-inv",
            Some(&stats_b),
            t1 + SignedDuration::from_secs(15),
        )
        .await?;
        assert_eq!(out6.scheduled_jobs, vec![job_b.clone()]);

        // 4. Multi-tick deferred/pending state preserves verified shard memos on `node-a`, while
        // changing `hostPath` on an already-verified root invalidates freshness and drops old-dir memos:
        let mut blocker = sample_fwemodel("blocker", "inference", &["node-a"]);
        blocker.metadata.uid = Some("00000000-0000-0000-0000-000000000099".to_string());
        server.seed(&models_col, &blocker)?;
        let out_blk = reconcile_fwemodel(&client, &cfg, "inference", "blocker", None, t1).await?;
        let job_blk = verify_job_name("blocker", "node-a");
        assert_eq!(out_blk.scheduled_jobs, vec![job_blk.clone()]);

        // Add an auxiliary `mmproj.gguf` file to `glm-inv` while `blocker` holds `node-a` busy for 2 ticks:
        let mut with_mmproj: FweModel = server
            .get_stored(&models_col, "glm-inv")
            .ok_or("missing glm-inv")?;
        with_mmproj.spec.roots.truncate(1);
        with_mmproj.spec.files.push(ModelFileSpec {
            path: "mmproj-f16.gguf".to_string(),
            sha256: "4444444444444444444444444444444444444444444444444444444444444444".to_string(),
        });
        with_mmproj.metadata.generation = Some(5);
        server.seed(&models_col, &with_mmproj)?;

        let _ = reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", None, t1).await?;
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", None, t1).await?;

        // Finish `blocker` on `node-a`, then reconcile `glm-inv`: shard 1 & 2 memos MUST still be embedded!
        server.complete_job_with_log(
            "inference",
            &job_blk,
            &sample_report_json("node-a", 1_766_140_000, 1_766_140_000),
        )?;
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "blocker", None, t1).await?;

        let out_mm = reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", None, t1).await?;
        assert_eq!(out_mm.scheduled_jobs, vec![job_a.clone()]);
        let mm_job: Job = server.get_stored(jobs_col, &job_a).ok_or("missing job_a")?;
        let mm_script = mm_job
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|ps| ps.containers.first())
            .and_then(|c| c.command.as_ref())
            .and_then(|cmd| cmd.get(2))
            .cloned()
            .unwrap_or_default();
        assert!(
            mm_script.contains("'53687091200' '1766140000'"),
            "verified shard 1 memo must survive multi-tick deferred states"
        );
        // Complete `job_a` so `node-a` is free again before testing `blocker`'s hostPath change:
        let mut report_mm = report_a.clone();
        report_mm.files.push(ModelFileMemo {
            path: "mmproj-f16.gguf".to_string(),
            sha256: "4444444444444444444444444444444444444444444444444444444444444444".to_string(),
            size_bytes: 1_048_576,
            mtime_unix: 1_766_140_000,
        });
        server.complete_job_with_log("inference", &job_a, &serde_json::to_string(&report_mm)?)?;
        let out_mm_done =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-inv", None, t1).await?;
        assert!(out_mm_done.all_verified);

        // Changing `hostPath` on an already-verified model invalidates freshness and does NOT reuse memos:
        let mut blocker_done: FweModel = server
            .get_stored(&models_col, "blocker")
            .ok_or("missing blocker")?;
        assert!(
            blocker_done
                .status
                .as_ref()
                .is_some_and(|s| s.nodes[0].verified)
        );
        blocker_done.spec.roots[0].host_path = "/var/lib/fwe/models/new-dir".to_string();
        blocker_done.metadata.generation = Some(2);
        server.seed(&models_col, &blocker_done)?;

        let out_new_dir =
            reconcile_fwemodel(&client, &cfg, "inference", "blocker", None, t1).await?;
        assert_eq!(
            out_new_dir.scheduled_jobs,
            vec![job_blk.clone()],
            "changing hostPath on verified root must schedule a new verify Job"
        );
        let new_dir_job: Job = server
            .get_stored(jobs_col, &job_blk)
            .ok_or("missing job_blk")?;
        let new_dir_script = new_dir_job
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .and_then(|ps| ps.containers.first())
            .and_then(|c| c.command.as_ref())
            .and_then(|cmd| cmd.get(2))
            .cloned()
            .unwrap_or_default();
        assert!(
            !new_dir_script.contains("'53687091200' '1766140000'"),
            "verify Job for a changed hostPath must not reuse SHA-256 memos from the old directory"
        );
        Ok(())
    }

    #[tokio::test]
    async fn foreground_terminating_jobs_preserve_ingested_status_and_mixed_deferrals_report_accurately()
    -> Result<(), Box<dyn std::error::Error>> {
        use k8s_openapi::apimachinery::pkg::apis::meta::v1::Time;

        let server = MockApiserver::new();
        let client = server.client();
        let cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;

        let models_col = format!(
            "/apis/{}/namespaces/inference/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );
        let jobs_col = "/apis/batch/v1/namespaces/inference/jobs";

        server.seed("/api/v1/nodes", &sample_cluster_node("node-a"))?;

        // 1. Succeeded Job lingers with `metadata.deletion_timestamp = Some(...)` during foreground GC:
        //    `Verified = True` MUST be preserved without flipping back to `VerificationInProgress`!
        let model = sample_fwemodel("glm-fg", "inference", &["node-a"]);
        server.seed(&models_col, &model)?;
        let job_name = verify_job_name("glm-fg", "node-a");
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "glm-fg", None, t0).await?;
        server.complete_job_with_log(
            "inference",
            &job_name,
            &sample_report_json("node-a", 1_766_140_000, 1_766_140_000),
        )?;
        let mut lingering_ok_job: Job = server
            .get_stored(jobs_col, &job_name)
            .ok_or("missing Job")?;
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "glm-fg", None, t0).await?;

        // Re-seed the already-ingested Job with `deletion_timestamp = Some(...)` simulating K8s foreground GC:
        lingering_ok_job.metadata.deletion_timestamp = Some(Time(t0));
        server.seed(jobs_col, &lingering_ok_job)?;
        server.clear_writes();
        let out_fg_ok = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-fg",
            None,
            t0 + SignedDuration::from_secs(5),
        )
        .await?;
        assert!(
            out_fg_ok.all_verified,
            "foreground-terminating ingested Succeeded Job must not clobber Verified=True"
        );
        assert!(
            server.writes().is_empty(),
            "foreground-terminating ingested Succeeded Job must cause zero status patch churn"
        );
        let _ = server.get_stored::<FweModel>(&models_col, "glm-fg");

        // 2. Non-failed pending state (`pending_node_status` after external Job deletion) must NOT
        //    trigger `verify_retry_cooldown_active`:
        let jobs_api: kube::Api<Job> = kube::Api::namespaced(client.clone(), "inference");
        let _ = jobs_api
            .delete(&job_name, &kube::api::DeleteParams::default())
            .await;
        // Trigger re-verification via changed `observed_stats` within 300s, then externally delete the new Job:
        let mut changed_files = BTreeMap::new();
        changed_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
            (53_687_091_200, 1_766_199_999),
        );
        changed_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00002-of-00002.gguf".to_string(),
            (52_613_349_376, 1_766_140_000),
        );
        let mut stats_map = BTreeMap::new();
        stats_map.insert(
            "node-a".to_string(),
            NodeStatSnapshot {
                files: changed_files,
                store: Some((89_128_960_000, 1_766_140_000)),
                snapshot: Some(None),
            },
        );
        let out_resched = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-fg",
            Some(&stats_map),
            t0 + SignedDuration::from_secs(10),
        )
        .await?;
        assert_eq!(out_resched.scheduled_jobs, vec![job_name.clone()]);
        let _ = jobs_api
            .delete(&job_name, &kube::api::DeleteParams::default())
            .await?;
        // Subsequent reconcile with `observed_stats = None` inside 300s must reschedule immediately, NOT cooldown!
        let out_after_evict = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-fg",
            None,
            t0 + SignedDuration::from_secs(20),
        )
        .await?;
        assert_eq!(
            out_after_evict.scheduled_jobs,
            vec![job_name.clone()],
            "non-failed pending state must not impose failure retry cooldown"
        );

        // 3. Failed Job lingering with `deletion_timestamp = Some(...)` preserves `VerificationFailed` diagnostic:
        server.fail_job(
            "inference",
            &job_name,
            "BackoffLimitExceeded",
            Some("sha256 mismatch for shard 1"),
        )?;
        let mut lingering_fail_job: Job = server
            .get_stored(jobs_col, &job_name)
            .ok_or("missing Job")?;
        let _ = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-fg",
            None,
            t0 + SignedDuration::from_secs(25),
        )
        .await?;
        lingering_fail_job.metadata.deletion_timestamp = Some(Time(t0));
        server.seed(jobs_col, &lingering_fail_job)?;
        let _ = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-fg",
            None,
            t0 + SignedDuration::from_secs(30),
        )
        .await?;
        let stored_fail: FweModel = server
            .get_stored(&models_col, "glm-fg")
            .ok_or("missing FweModel")?;
        let fail_cond = stored_fail
            .status
            .as_ref()
            .and_then(|s| s.conditions.first())
            .ok_or("missing condition")?;
        assert_eq!(fail_cond.reason, "VerificationFailed");
        assert!(fail_cond.message.contains("sha256 mismatch"));

        // 4. Multi-root model with busy `node-a` (occupied by `lingering_fail_job` terminating) and
        //    unregistered `node-missing` reports `VerificationInProgress` while queued, and once `node-a`
        //    is verified reports `NodeNotReady` naming `node-missing`:
        let mut mixed = sample_fwemodel("glm-mixed", "inference", &["node-a", "node-missing"]);
        mixed.metadata.uid = Some("00000000-0000-0000-0000-000000000077".to_string());
        server.seed(&models_col, &mixed)?;
        let _ = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-mixed",
            None,
            t0 + SignedDuration::from_secs(30),
        )
        .await?;
        let stored_mixed_queued: FweModel = server
            .get_stored(&models_col, "glm-mixed")
            .ok_or("missing glm-mixed")?;
        assert_eq!(
            stored_mixed_queued
                .status
                .as_ref()
                .and_then(|s| s.conditions.first())
                .map(|c| c.reason.as_str()),
            Some("VerificationInProgress")
        );

        let _ = jobs_api
            .delete(&job_name, &kube::api::DeleteParams::default())
            .await?;
        let job_mixed_a = verify_job_name("glm-mixed", "node-a");
        let _ = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-mixed",
            None,
            t0 + SignedDuration::from_secs(35),
        )
        .await?;
        server.complete_job_with_log(
            "inference",
            &job_mixed_a,
            &sample_report_json("node-a", 1_766_140_000, 1_766_140_000),
        )?;
        let _ = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "glm-mixed",
            None,
            t0 + SignedDuration::from_secs(40),
        )
        .await?;
        let stored_mixed_unready: FweModel = server
            .get_stored(&models_col, "glm-mixed")
            .ok_or("missing glm-mixed")?;
        let unready_cond = stored_mixed_unready
            .status
            .as_ref()
            .and_then(|s| s.conditions.first())
            .ok_or("missing condition")?;
        assert_eq!(unready_cond.reason, "NodeNotReady");
        assert!(unready_cond.message.contains("node-missing"));
        Ok(())
    }

    #[tokio::test]
    async fn concurrent_reconciles_and_post_job_stat_drift_enforce_strict_invariants()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;

        let models_col = format!(
            "/apis/{}/namespaces/inference/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );

        server.seed("/api/v1/nodes", &sample_cluster_node("node-race"))?;

        // 1. Concurrent `tokio::join!` reconciles targeting the same node schedule strictly 1 Job total:
        for i in 0..4_u32 {
            let mut m = sample_fwemodel(&format!("race-{i}"), "inference", &["node-race"]);
            m.metadata.uid = Some(format!("00000000-0000-0000-0000-00000000010{i}"));
            server.seed(&models_col, &m)?;
        }
        let (r0, r1, r2, r3) = tokio::join!(
            reconcile_fwemodel(&client, &cfg, "inference", "race-0", None, t0),
            reconcile_fwemodel(&client, &cfg, "inference", "race-1", None, t0),
            reconcile_fwemodel(&client, &cfg, "inference", "race-2", None, t0),
            reconcile_fwemodel(&client, &cfg, "inference", "race-3", None, t0),
        );
        let outcomes = [r0?, r1?, r2?, r3?];
        let total_scheduled: usize = outcomes.iter().map(|o| o.scheduled_jobs.len()).sum();
        let total_deferred: usize = outcomes.iter().map(|o| o.deferred_nodes.len()).sum();
        assert_eq!(
            total_scheduled, 1,
            "concurrent reconciles targeting `node-race` must create strictly 1 verify Job"
        );
        assert_eq!(total_deferred, 3);

        // 2. Completed Job whose file stats drifted before ingestion does NOT mark `Verified = True`:
        server.seed("/api/v1/nodes", &sample_cluster_node("node-drift-after"))?;
        let mut drift_model = sample_fwemodel("drift-after", "inference", &["node-drift-after"]);
        drift_model.metadata.uid = Some("00000000-0000-0000-0000-000000000201".to_string());
        server.seed(&models_col, &drift_model)?;
        let drift_job = verify_job_name("drift-after", "node-drift-after");
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "drift-after", None, t0).await?;
        server.complete_job_with_log(
            "inference",
            &drift_job,
            &sample_report_json("node-drift-after", 1_766_140_000, 1_766_140_000),
        )?;

        let mut newer_files = BTreeMap::new();
        newer_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
            (53_687_091_200, 1_766_199_999),
        );
        newer_files.insert(
            "GLM-5.3-Flash-UD-Q2_K_XL-00002-of-00002.gguf".to_string(),
            (52_613_349_376, 1_766_140_000),
        );
        let mut newer_stats = BTreeMap::new();
        newer_stats.insert(
            "node-drift-after".to_string(),
            NodeStatSnapshot {
                files: newer_files,
                store: Some((89_128_960_000, 1_766_140_000)),
                snapshot: Some(None),
            },
        );
        let out_stale = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "drift-after",
            Some(&newer_stats),
            t0 + SignedDuration::from_secs(5),
        )
        .await?;
        assert!(
            !out_stale.all_verified && out_stale.completed_jobs.is_empty(),
            "ingesting a Job whose memos lag behind observed_stats must not mark Verified=True"
        );

        // 3. Job scheduled with `observed_stats = None` that fails, followed by on-disk file fix
        //    supplied via `Some(&newer_stats)` at failure ingestion, retries immediately on the next tick:
        server.seed("/api/v1/nodes", &sample_cluster_node("node-fix-after"))?;
        let mut fix_model = sample_fwemodel("fix-after", "inference", &["node-fix-after"]);
        fix_model.metadata.uid = Some("00000000-0000-0000-0000-000000000202".to_string());
        server.seed(&models_col, &fix_model)?;
        let fix_job = verify_job_name("fix-after", "node-fix-after");
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "fix-after", None, t0).await?;
        server.fail_job(
            "inference",
            &fix_job,
            "BackoffLimitExceeded",
            Some("missing regular file"),
        )?;

        let mut fixed_stats = BTreeMap::new();
        fixed_stats.insert(
            "node-fix-after".to_string(),
            newer_stats
                .get("node-drift-after")
                .cloned()
                .unwrap_or_default(),
        );
        let _ = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "fix-after",
            Some(&fixed_stats),
            t0 + SignedDuration::from_secs(5),
        )
        .await?;
        let out_fixed_retry = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "fix-after",
            Some(&fixed_stats),
            t0 + SignedDuration::from_secs(6),
        )
        .await?;
        assert_eq!(
            out_fixed_retry.scheduled_jobs,
            vec![fix_job],
            "files fixed on disk before failure ingestion must not be locked out by cooldown"
        );

        // 4. HTTP 400 (`ContainerCreating`) or 502 (`kubelet unreachable`) on `pods/{pod}/log`
        //    during failed Job ingestion never wedges reconciliation or starves sibling roots:
        server.seed("/api/v1/nodes", &sample_cluster_node("node-log-400"))?;
        server.seed("/api/v1/nodes", &sample_cluster_node("node-log-502"))?;
        let mut log_err_model =
            sample_fwemodel("log-err", "inference", &["node-log-400", "node-log-502"]);
        log_err_model.metadata.uid = Some("00000000-0000-0000-0000-000000000203".to_string());
        server.seed(&models_col, &log_err_model)?;
        let job_400 = verify_job_name("log-err", "node-log-400");
        let job_502 = verify_job_name("log-err", "node-log-502");
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "log-err", None, t0).await?;

        server.fail_job("inference", &job_400, "DeadlineExceeded", Some("ignored"))?;
        server.fail_job("inference", &job_502, "DeadlineExceeded", Some("ignored"))?;
        let jobs_col = "/apis/batch/v1/namespaces/inference/jobs";
        let uid_400 = server
            .get_stored::<Job>(jobs_col, &job_400)
            .and_then(|j| j.metadata.uid)
            .unwrap_or_default();
        let uid_502 = server
            .get_stored::<Job>(jobs_col, &job_502)
            .and_then(|j| j.metadata.uid)
            .unwrap_or_default();
        server.set_pod_log_error(
            "inference",
            &format!("{job_400}-{uid_400}-pod-0"),
            http::StatusCode::BAD_REQUEST,
            "container verify-model in pod is waiting to start: MountVolume.SetUp failed",
        );
        server.set_pod_log_error(
            "inference",
            &format!("{job_502}-{uid_502}-pod-0"),
            http::StatusCode::BAD_GATEWAY,
            "kubelet proxy connection refused",
        );

        let out_log_errs = reconcile_fwemodel(
            &client,
            &cfg,
            "inference",
            "log-err",
            None,
            t0 + SignedDuration::from_secs(10),
        )
        .await?;
        assert_eq!(out_log_errs.failed_jobs.len(), 2);
        assert!(server.get_stored::<Job>(jobs_col, &job_400).is_none());
        assert!(server.get_stored::<Job>(jobs_col, &job_502).is_none());

        // 5. Updating `spec.files` to a new model digest without a new `routedLayers` payload
        //    clears stale `status.routedLayers` from the superseded model even if `prev_status` survived:
        use fwe_operator_api::ModelRoutedLayerLayout;
        server.seed("/api/v1/nodes", &sample_cluster_node("node-rl"))?;
        let mut rl_model = sample_fwemodel("rl-swap", "inference", &["node-rl"]);
        rl_model.metadata.uid = Some("00000000-0000-0000-0000-000000000204".to_string());
        server.seed(&models_col, &rl_model)?;
        let rl_job = verify_job_name("rl-swap", "node-rl");
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "rl-swap", None, t0).await?;
        let mut rep_with_rl: VerifyJobReport =
            serde_json::from_str(&sample_report_json("node-rl", 1_766_140_000, 1_766_140_000))?;
        rep_with_rl.verify_store_stdout = Some(
            "verify-store OK: layout equals the GGUF plan; 256 records in 1 layers byte-equal (8060928 bytes)"
                .to_string(),
        );
        rep_with_rl.routed_layers = vec![ModelRoutedLayerLayout {
            layer: 3,
            n_experts: 256,
            gate_type: 17,
            up_type: 17,
            down_type: 18,
            gate_bytes: 2_424_832,
            up_bytes: 2_424_832,
            down_bytes: 3_211_264,
        }];
        server.complete_job_with_log(
            "inference",
            &rl_job,
            &serde_json::to_string(&rep_with_rl)?,
        )?;
        let _ = reconcile_fwemodel(&client, &cfg, "inference", "rl-swap", None, t0).await?;

        // Swap `spec.files[0].sha256` to a new digest while keeping `prev_status` untouched (simulating
        // a status-patch conflict on the scheduling tick), and complete the new Job with `routed_layers = []`:
        let mut swapped: FweModel = server
            .get_stored(&models_col, "rl-swap")
            .ok_or("missing rl-swap")?;
        assert_eq!(
            swapped.status.as_ref().map(|s| s.routed_layers.len()),
            Some(1)
        );
        let new_sha = "9999999999999999999999999999999999999999999999999999999999999999";
        swapped.spec.files[0].sha256 = new_sha.to_string();
        swapped.spec.store = None;
        swapped.metadata.generation = Some(2);
        let fresh_job = build_model_verify_job(
            &swapped,
            &swapped.spec.roots[0],
            None,
            None,
            Some(600),
            "ghcr.io/xerootg/fwe-engine:test",
        )?;
        server.seed(&models_col, &swapped)?;
        server.seed(jobs_col, &fresh_job)?;
        let mut rep_dense: VerifyJobReport =
            serde_json::from_str(&sample_report_json("node-rl", 1_766_140_000, 1_766_140_000))?;
        rep_dense.files[0].sha256 = new_sha.to_string();
        rep_dense.store = None;
        rep_dense.verify_store_stdout = None;
        rep_dense.routed_layers = Vec::new();
        server.complete_job_with_log("inference", &rl_job, &serde_json::to_string(&rep_dense)?)?;

        let out_swapped =
            reconcile_fwemodel(&client, &cfg, "inference", "rl-swap", None, t0).await?;
        assert!(out_swapped.all_verified);
        let stored_swapped: FweModel = server
            .get_stored(&models_col, "rl-swap")
            .ok_or("missing rl-swap")?;
        assert!(
            stored_swapped
                .status
                .as_ref()
                .is_some_and(|s| s.routed_layers.is_empty()),
            "stale routedLayers from previous model digest must not leak onto new model"
        );
        Ok(())
    }

    fn verified_condition_of(stored: &FweModel) -> Result<&Condition, Box<dyn std::error::Error>> {
        stored
            .status
            .as_ref()
            .ok_or("FweModel status missing")?
            .conditions
            .iter()
            .find(|c| c.type_ == CONDITION_VERIFIED)
            .ok_or_else(|| "Verified condition missing".into())
    }

    #[tokio::test]
    async fn eligible_nodes_defer_new_verification_jobs_and_park_the_condition()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let models_col = format!(
            "/apis/{}/namespaces/inference/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );
        let jobs_col = "/apis/batch/v1/namespaces/inference/jobs";

        server.seed("/api/v1/nodes", &sample_cluster_node("node-a"))?;
        server.seed(
            &models_col,
            &sample_fwemodel("glm-5-3-flash-q2", "inference", &["node-a"]),
        )?;

        let mut eligible = BTreeSet::new();
        eligible.insert("node-a".to_string());
        let active_cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test")
            .with_eligible_nodes(eligible);
        let parked_cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test")
            .with_eligible_nodes(BTreeSet::new());

        // An empty eligible set defers the unverified root and records ParkedDeferral.
        let out_parked = reconcile_fwemodel(
            &client,
            &parked_cfg,
            "inference",
            "glm-5-3-flash-q2",
            None,
            t0,
        )
        .await?;
        assert_eq!(out_parked.deferred_nodes, vec!["node-a".to_string()]);
        assert!(out_parked.scheduled_jobs.is_empty());
        assert!(!out_parked.all_verified);
        let stored: FweModel = server
            .get_stored(&models_col, "glm-5-3-flash-q2")
            .ok_or("model missing")?;
        let condition = verified_condition_of(&stored)?;
        assert_eq!(condition.status, ConditionStatus::False);
        assert_eq!(condition.reason, "ParkedDeferral");
        assert!(
            condition.message.contains("node-a"),
            "{}",
            condition.message
        );
        assert!(
            server
                .get_stored::<Job>(jobs_col, &verify_job_name("glm-5-3-flash-q2", "node-a"))
                .is_none(),
            "parked deferral must not schedule a verification Job"
        );

        // An eligible node schedules normally.
        let out_active = reconcile_fwemodel(
            &client,
            &active_cfg,
            "inference",
            "glm-5-3-flash-q2",
            None,
            t0,
        )
        .await?;
        assert_eq!(out_active.scheduled_jobs.len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn completed_durations_come_from_job_times_and_survive_parked_reruns()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let models_col = format!(
            "/apis/{}/namespaces/inference/{}",
            FweModel::api_version(&()),
            FweModel::plural(&())
        );
        let jobs_col = "/apis/batch/v1/namespaces/inference/jobs";
        let report = sample_report_json("node-a", 1_766_140_000, 1_766_140_000);

        server.seed("/api/v1/nodes", &sample_cluster_node("node-a"))?;
        server.seed(
            &models_col,
            &sample_fwemodel("glm-5-3-flash-q2", "inference", &["node-a"]),
        )?;
        let cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test");

        // A completed Job with `completionTime` only (missing `startTime`) ingests without a duration.
        let first_job = verify_job_name("glm-5-3-flash-q2", "node-a");
        let out1 =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-5-3-flash-q2", None, t0).await?;
        assert_eq!(out1.scheduled_jobs, vec![first_job.clone()]);
        server.complete_job_with_log("inference", &first_job, &report)?;
        let mut half_timed: Job = server
            .get_stored(jobs_col, &first_job)
            .ok_or("first job missing")?;
        if let Some(st) = half_timed.status.as_mut() {
            st.start_time = None;
            st.completion_time = Some(Time("2026-12-19T12:00:00Z".parse::<Timestamp>()?));
        }
        server.seed(jobs_col, &half_timed)?;
        let out2 =
            reconcile_fwemodel(&client, &cfg, "inference", "glm-5-3-flash-q2", None, t0).await?;
        assert!(out2.all_verified);
        assert!(out2.completed_jobs.contains(&first_job));
        assert!(out2.completed_durations.is_empty());

        // A parked rerun keeps the fresh Verified=True condition and schedules nothing.
        let parked_cfg = ModelReconcileConfig::new("ghcr.io/xerootg/fwe-engine:test")
            .with_eligible_nodes(BTreeSet::new());
        let out3 = reconcile_fwemodel(
            &client,
            &parked_cfg,
            "inference",
            "glm-5-3-flash-q2",
            None,
            t0,
        )
        .await?;
        assert!(out3.all_verified);
        assert!(out3.deferred_nodes.is_empty());
        assert!(out3.scheduled_jobs.is_empty());
        let stored: FweModel = server
            .get_stored(&models_col, "glm-5-3-flash-q2")
            .ok_or("model missing")?;
        let condition = verified_condition_of(&stored)?;
        assert_eq!(condition.status, ConditionStatus::True);
        assert_eq!(condition.reason, "AllRootsVerified");

        // A newly ingested Job with valid times records (node, seconds) on the outcome.
        let second = sample_fwemodel("glm-second", "inference", &["node-a"]);
        server.seed(&models_col, &second)?;
        let second_job = verify_job_name("glm-second", "node-a");
        let out4 = reconcile_fwemodel(&client, &cfg, "inference", "glm-second", None, t0).await?;
        assert_eq!(out4.scheduled_jobs, vec![second_job.clone()]);
        server.complete_job_with_log("inference", &second_job, &report)?;
        let mut timed: Job = server
            .get_stored(jobs_col, &second_job)
            .ok_or("second job missing")?;
        let status = timed.status.as_mut().ok_or("second job status missing")?;
        status.start_time = Some(Time("2026-12-19T11:58:00Z".parse::<Timestamp>()?));
        status.completion_time = Some(Time("2026-12-19T12:00:00Z".parse::<Timestamp>()?));
        server.seed(jobs_col, &timed)?;

        let out5 = reconcile_fwemodel(&client, &cfg, "inference", "glm-second", None, t0).await?;
        assert_eq!(out5.completed_jobs, vec![second_job]);
        assert_eq!(out5.completed_durations.len(), 1);
        assert_eq!(out5.completed_durations[0].0, "node-a");
        assert!(
            (out5.completed_durations[0].1 - 120.0).abs() < 1e-9,
            "{:?}",
            out5.completed_durations
        );
        Ok(())
    }
}
