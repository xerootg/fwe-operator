//! Prometheus metrics exposition, `/healthz` and `/readyz` admin HTTP server, and `ServiceMonitor` rendering.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io;
use std::net::SocketAddr;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::Duration;

use fwe_operator_api::{
    BackendRolloutState, CanaryResult, FweExpertPlacement, FweModel, FweNode, FweServing,
};
use jiff::Timestamp;
use k8s_openapi::api::batch::v1::Job;
use kube::ResourceExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinHandle;

/// Content-Type returned by `GET /metrics` (Prometheus text format `0.0.4`).
pub const METRICS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Content-Type returned by `/healthz`, `/readyz`, and plain-text HTTP status responses.
pub const PLAIN_TEXT_CONTENT_TYPE: &str = "text/plain; charset=utf-8";

/// Default metadata `name` of the operator `ServiceMonitor`.
pub const DEFAULT_SERVICE_MONITOR_NAME: &str = "fwe-operator";

/// Default TCP port name targeted by the operator `ServiceMonitor`.
pub const DEFAULT_ADMIN_PORT_NAME: &str = "admin";

/// Default namespace for the operator `ServiceMonitor` template.
pub const DEFAULT_OPERATOR_NAMESPACE: &str = "fwe-system";

/// Default scrape interval on the operator `ServiceMonitor`.
pub const DEFAULT_SCRAPE_INTERVAL: &str = "30s";

/// Default scrape timeout on the operator `ServiceMonitor`.
pub const DEFAULT_SCRAPE_TIMEOUT: &str = "10s";

const MAX_HTTP_HEADER_BYTES: usize = 8 * 1024;
const MAX_CONCURRENT_ADMIN_CONNS: usize = 64;
const ADMIN_READ_TIMEOUT: Duration = Duration::from_secs(5);
const ADMIN_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const ACCEPT_ERROR_BACKOFF: Duration = Duration::from_millis(50);

/// Latency histogram upper bounds in seconds for `fwe_reconcile_seconds`.
pub const RECONCILE_DURATION_BUCKETS: [f64; 11] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

/// Canonical list of all 18 Prometheus metric family names exposed by `fwe-operator`.
pub const ALL_OPERATOR_METRIC_NAMES: [&str; 18] = [
    "fwe_model_verified",
    "fwe_model_verify_seconds",
    "fwe_model_file_age_seconds",
    "fwe_model_file_mtime_timestamp_seconds",
    "fwe_serving_phase",
    "fwe_serving_canary_result",
    "fwe_serving_canary_digests_checked",
    "fwe_serving_in_router",
    "fwe_serving_soak_remaining_seconds",
    "fwe_placement_coverage_ratio",
    "fwe_placement_set_bytes",
    "fwe_placement_served_matches_plan",
    "fwe_node_memory_bytes",
    "fwe_node_bandwidth_bytes_per_second",
    "fwe_node_page_size_bytes",
    "fwe_reconcile_total",
    "fwe_reconcile_seconds",
    "fwe_reconcile_errors_total",
];

const ALL_ROLLOUT_STATES: [(BackendRolloutState, &str); 6] = [
    (BackendRolloutState::Parked, "Parked"),
    (BackendRolloutState::Loading, "Loading"),
    (BackendRolloutState::Canarying, "Canarying"),
    (BackendRolloutState::Soaking, "Soaking"),
    (BackendRolloutState::Serving, "Serving"),
    (BackendRolloutState::Failed, "Failed"),
];

/// Operator controller identifier recorded on `fwe_reconcile_*` metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ControllerKind {
    /// `FweModel` digest and store verification controller.
    FweModel,
    /// `FweServing` rollout, canary, and router controller.
    FweServing,
    /// `FweExpertPlacement` routing plan and `.set` ConfigMap controller.
    FweExpertPlacement,
    /// `FweNode` NFD label and hardware capability probe controller.
    FweNode,
}

impl ControllerKind {
    /// All operator controller variants in deterministic exposition order.
    pub const ALL: [Self; 4] = [
        Self::FweModel,
        Self::FweServing,
        Self::FweExpertPlacement,
        Self::FweNode,
    ];

    /// Canonical lowercase `controller` label value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FweModel => "fwemodel",
            Self::FweServing => "fweserving",
            Self::FweExpertPlacement => "fweexpertplacement",
            Self::FweNode => "fwenode",
        }
    }
}

/// Errors produced when validating or rendering observability manifests (`ServiceMonitor`).
#[derive(Debug, Error)]
pub enum ObservabilityError {
    /// `ServiceMonitorConfig` breaks a cross-field rule (empty selector, timeout over interval).
    #[error("invalid ServiceMonitor configuration: {0}")]
    InvalidServiceMonitor(String),

    /// Failed to serialize a monitoring manifest to YAML.
    #[error("failed to serialize monitoring YAML: {0}")]
    YamlSerialize(#[from] serde_saphyr::ser_error::Error),
}

/// Point-in-time snapshot of observed `fwe-operator` custom resources projected into Prometheus gauges.
#[derive(Clone, Debug, Default)]
pub struct ClusterMetricsSnapshot {
    /// Observed `FweModel` resources across watched namespaces.
    pub models: Vec<FweModel>,
    /// Observed `FweServing` resources across watched namespaces.
    pub servings: Vec<FweServing>,
    /// Observed `FweExpertPlacement` resources across watched namespaces.
    pub placements: Vec<FweExpertPlacement>,
    /// Observed cluster-scoped `FweNode` resources.
    pub nodes: Vec<FweNode>,
}

#[derive(Clone, Debug, Default)]
struct ControllerStats {
    ok_total: u64,
    error_total: u64,
    bucket_counts: [u64; RECONCILE_DURATION_BUCKETS.len()],
    total_count: u64,
    duration_sum_secs: f64,
}

impl ControllerStats {
    fn observe(&mut self, duration: Duration, succeeded: bool) {
        if succeeded {
            self.ok_total = self.ok_total.saturating_add(1);
        } else {
            self.error_total = self.error_total.saturating_add(1);
        }
        let secs = duration.as_secs_f64();
        let clean_secs = if secs.is_finite() && secs >= 0.0 {
            secs
        } else {
            0.0
        };
        for (bound, bucket) in RECONCILE_DURATION_BUCKETS
            .iter()
            .zip(self.bucket_counts.iter_mut())
        {
            if clean_secs <= *bound {
                *bucket = bucket.saturating_add(1);
            }
        }
        self.total_count = self.total_count.saturating_add(1);
        self.duration_sum_secs += clean_secs;
    }
}

#[derive(Debug)]
struct MetricsInner {
    snapshot: ClusterMetricsSnapshot,
    model_verify_seconds: BTreeMap<(String, String, String), f64>,
    controllers: BTreeMap<ControllerKind, ControllerStats>,
}

impl Default for MetricsInner {
    fn default() -> Self {
        let mut controllers = BTreeMap::new();
        for kind in ControllerKind::ALL {
            controllers.insert(kind, ControllerStats::default());
        }
        Self {
            snapshot: ClusterMetricsSnapshot::default(),
            model_verify_seconds: BTreeMap::new(),
            controllers,
        }
    }
}

/// Thread-safe Prometheus metrics registry and custom-resource gauge collector for `fwe-operator`.
#[derive(Debug, Default)]
pub struct OperatorMetrics {
    inner: RwLock<MetricsInner>,
}

impl OperatorMetrics {
    /// Creates an empty [`OperatorMetrics`] registry with zero-initialized controller series.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the observed custom-resource snapshot rendered on subsequent `/metrics` scrapes.
    pub fn set_snapshot(&self, snapshot: ClusterMetricsSnapshot) {
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        let mut live_model_nodes: BTreeSet<(String, String, String)> = BTreeSet::new();
        for m in &snapshot.models {
            let Some(ns) = m.namespace() else {
                continue;
            };
            let name = m.name_any();
            if ns.is_empty() || name.is_empty() {
                continue;
            }
            for root in &m.spec.roots {
                if !root.node.is_empty() {
                    live_model_nodes.insert((ns.clone(), name.clone(), root.node.clone()));
                }
            }
            if let Some(status) = &m.status {
                for node_st in &status.nodes {
                    if !node_st.node.is_empty() {
                        live_model_nodes.insert((ns.clone(), name.clone(), node_st.node.clone()));
                    }
                }
            }
        }
        guard
            .model_verify_seconds
            .retain(|key, _| live_model_nodes.contains(key));
        guard.snapshot = snapshot;
    }

    /// Records one controller reconciliation outcome and duration into `fwe_reconcile_*` counters and histogram.
    pub fn observe_reconcile(
        &self,
        controller: ControllerKind,
        duration: Duration,
        succeeded: bool,
    ) {
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        guard
            .controllers
            .entry(controller)
            .or_default()
            .observe(duration, succeeded);
    }

    /// Records one controller `Result` outcome and duration into `fwe_reconcile_*`.
    pub fn observe_reconcile_result<T, E>(
        &self,
        controller: ControllerKind,
        duration: Duration,
        result: &Result<T, E>,
    ) {
        self.observe_reconcile(controller, duration, result.is_ok());
    }

    /// Records the observed wall-clock duration in seconds of a model verification pass on `(namespace, model, node)`.
    pub fn record_model_verify_seconds(
        &self,
        namespace: &str,
        model: &str,
        node: &str,
        seconds: f64,
    ) {
        if namespace.is_empty() || model.is_empty() || node.is_empty() || !seconds.is_finite() {
            return;
        }
        let clamped = seconds.max(0.0);
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        guard.model_verify_seconds.insert(
            (namespace.to_string(), model.to_string(), node.to_string()),
            clamped,
        );
    }

    /// Extracts `(completionTime - startTime)` from a terminal verification [`Job`] and records
    /// `fwe_model_verify_seconds{namespace,model,node}`, returning the recorded duration when valid.
    pub fn observe_verify_job_duration(
        &self,
        namespace: &str,
        model: &str,
        node: &str,
        job: &Job,
    ) -> Option<f64> {
        if namespace.is_empty() || model.is_empty() || node.is_empty() {
            return None;
        }
        let status = job.status.as_ref()?;
        let start = status.start_time.as_ref()?.0;
        let end = status.completion_time.as_ref()?.0;
        let secs = end.duration_since(start).as_secs_f64();
        if !secs.is_finite() {
            return None;
        }
        let clamped = secs.max(0.0);
        self.record_model_verify_seconds(namespace, model, node, clamped);
        Some(clamped)
    }

    /// Renders all 18 operator metric families in Prometheus `0.0.4` text exposition format using [`Timestamp::now`].
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        self.render_prometheus_at(Timestamp::now())
    }

    /// Renders all 18 operator metric families in Prometheus `0.0.4` text exposition format at deterministic `now`.
    #[must_use]
    pub fn render_prometheus_at(&self, now: Timestamp) -> String {
        let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        render_metrics_inner(&guard, now)
    }
}

fn escape_label_value(out: &mut String, raw: &str) {
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
}

fn write_metric_header(out: &mut String, name: &str, kind: &str, help: &str) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
}

fn write_sample_labels(out: &mut String, name: &str, labels: &[(&str, &str)]) {
    out.push_str(name);
    if !labels.is_empty() {
        out.push('{');
        for (idx, (k, v)) in labels.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(k);
            out.push_str("=\"");
            escape_label_value(out, v);
            out.push('"');
        }
        out.push('}');
    }
    out.push(' ');
}

fn write_f64_sample(out: &mut String, name: &str, labels: &[(&str, &str)], val: f64) {
    write_sample_labels(out, name, labels);
    if val.is_nan() {
        out.push_str("NaN\n");
    } else if val == f64::INFINITY {
        out.push_str("+Inf\n");
    } else if val == f64::NEG_INFINITY {
        out.push_str("-Inf\n");
    } else if val == 0.0 {
        out.push_str("0\n");
    } else {
        let _ = writeln!(out, "{val}");
    }
}

fn write_i64_sample(out: &mut String, name: &str, labels: &[(&str, &str)], val: i64) {
    write_sample_labels(out, name, labels);
    let _ = writeln!(out, "{val}");
}

fn write_u64_sample(out: &mut String, name: &str, labels: &[(&str, &str)], val: u64) {
    write_sample_labels(out, name, labels);
    let _ = writeln!(out, "{val}");
}

#[allow(clippy::too_many_lines)]
fn render_metrics_inner(inner: &MetricsInner, now: Timestamp) -> String {
    let now_sec = now.as_second();

    // Collect and deduplicate per-family samples in deterministic BTreeMap key order.
    let mut model_verified: BTreeMap<(String, String, String), i64> = BTreeMap::new();
    let mut model_file_age: BTreeMap<(String, String, String, String), i64> = BTreeMap::new();
    let mut model_file_mtime: BTreeMap<(String, String, String, String), i64> = BTreeMap::new();

    for model in &inner.snapshot.models {
        let Some(ns) = model.namespace() else {
            continue;
        };
        let model_name = model.name_any();
        if ns.is_empty() || model_name.is_empty() {
            continue;
        }
        for root in &model.spec.roots {
            if !root.node.is_empty() {
                model_verified
                    .entry((ns.clone(), model_name.clone(), root.node.clone()))
                    .or_insert(0);
            }
        }
        if let Some(status) = &model.status {
            for node_st in &status.nodes {
                if node_st.node.is_empty() {
                    continue;
                }
                model_verified.insert(
                    (ns.clone(), model_name.clone(), node_st.node.clone()),
                    i64::from(node_st.verified),
                );
                for memo in &node_st.files {
                    if !memo.path.is_empty() {
                        let age = now_sec.saturating_sub(memo.mtime_unix).max(0);
                        let key = (
                            ns.clone(),
                            model_name.clone(),
                            node_st.node.clone(),
                            memo.path.clone(),
                        );
                        model_file_age.insert(key.clone(), age);
                        model_file_mtime.insert(key, memo.mtime_unix);
                    }
                }
                if let Some(store_memo) = &node_st.store
                    && !store_memo.path.is_empty()
                {
                    let age = now_sec.saturating_sub(store_memo.mtime_unix).max(0);
                    let key = (
                        ns.clone(),
                        model_name.clone(),
                        node_st.node.clone(),
                        store_memo.path.clone(),
                    );
                    model_file_age.insert(key.clone(), age);
                    model_file_mtime.insert(key, store_memo.mtime_unix);
                }
                if let Some(snap_st) = &node_st.snapshot
                    && snap_st.present
                    && !snap_st.path.is_empty()
                    && let Some(mtime) = snap_st.mtime_unix
                {
                    let age = now_sec.saturating_sub(mtime).max(0);
                    let key = (
                        ns.clone(),
                        model_name.clone(),
                        node_st.node.clone(),
                        snap_st.path.clone(),
                    );
                    model_file_age.insert(key.clone(), age);
                    model_file_mtime.insert(key, mtime);
                }
            }
        }
    }

    type ServingPhaseKey = (String, String, String, String, String, &'static str);
    type ServingBackendKey = (String, String, String);
    let mut serving_phase: BTreeMap<ServingPhaseKey, i64> = BTreeMap::new();
    let mut serving_canary_result: BTreeMap<ServingBackendKey, i64> = BTreeMap::new();
    let mut serving_canary_digests: BTreeMap<ServingBackendKey, u64> = BTreeMap::new();
    let mut serving_in_router: BTreeMap<ServingBackendKey, i64> = BTreeMap::new();
    let mut serving_soak_rem: BTreeMap<ServingBackendKey, f64> = BTreeMap::new();
    let mut seen_servings: BTreeSet<(String, String)> = BTreeSet::new();

    for serving in &inner.snapshot.servings {
        let Some(ns) = serving.namespace() else {
            continue;
        };
        let serving_name = serving.name_any();
        if ns.is_empty()
            || serving_name.is_empty()
            || !seen_servings.insert((ns.clone(), serving_name.clone()))
        {
            continue;
        }
        let has_router = serving.spec.router.is_some();
        let mut status_by_name: BTreeMap<&str, _> = BTreeMap::new();
        if let Some(st) = serving.status.as_ref() {
            for b in &st.backends {
                if !b.name.is_empty() {
                    status_by_name.entry(b.name.as_str()).or_insert(b);
                }
            }
        }

        let mut seen_backends: BTreeSet<&str> = BTreeSet::new();
        for spec_b in &serving.spec.backends {
            if spec_b.name.is_empty() || !seen_backends.insert(spec_b.name.as_str()) {
                continue;
            }
            let st_b = status_by_name.get(spec_b.name.as_str()).copied();
            let active_state = st_b.map_or(BackendRolloutState::Parked, |b| b.state);

            for (variant, phase_str) in ALL_ROLLOUT_STATES {
                serving_phase.insert(
                    (
                        ns.clone(),
                        serving_name.clone(),
                        spec_b.name.clone(),
                        spec_b.model.clone(),
                        spec_b.node.clone(),
                        phase_str,
                    ),
                    i64::from(variant == active_state),
                );
            }

            let bkey = (ns.clone(), serving_name.clone(), spec_b.name.clone());
            let canary_val = match st_b.and_then(|b| b.canary.as_ref()).map(|c| c.result) {
                Some(CanaryResult::Pass) => 1,
                Some(CanaryResult::Fail) => 0,
                None => -1,
            };
            let digests_val = st_b
                .and_then(|b| b.canary.as_ref())
                .map_or(0_u64, |c| u64::from(c.digests_checked));
            let in_router_bool = st_b.is_some_and(|b| b.in_router);
            let soak_rem_val = if active_state == BackendRolloutState::Soaking {
                let total_soak = f64::from(spec_b.canary.soak_hours) * 3600.0;
                match st_b
                    .and_then(|b| b.soak_started_at.as_deref())
                    .and_then(|s| s.parse::<Timestamp>().ok())
                {
                    Some(started) => {
                        let elapsed = now.duration_since(started).as_secs_f64().max(0.0);
                        (total_soak - elapsed).max(0.0)
                    }
                    None => total_soak,
                }
            } else {
                0.0
            };

            serving_canary_result.insert(bkey.clone(), canary_val);
            serving_canary_digests.insert(bkey.clone(), digests_val);
            if has_router || in_router_bool {
                serving_in_router.insert(bkey.clone(), i64::from(in_router_bool));
            }
            serving_soak_rem.insert(bkey, soak_rem_val);
        }

        // Preserve visibility for any orphaned backend still listed in `status.backends`.
        for (&bname, &st_b) in &status_by_name {
            if seen_backends.contains(bname) {
                continue;
            }
            for (variant, phase_str) in ALL_ROLLOUT_STATES {
                serving_phase.insert(
                    (
                        ns.clone(),
                        serving_name.clone(),
                        bname.to_string(),
                        String::new(),
                        String::new(),
                        phase_str,
                    ),
                    i64::from(variant == st_b.state),
                );
            }
            let bkey = (ns.clone(), serving_name.clone(), bname.to_string());
            let canary_val = match st_b.canary.as_ref().map(|c| c.result) {
                Some(CanaryResult::Pass) => 1,
                Some(CanaryResult::Fail) => 0,
                None => -1,
            };
            let digests_val = st_b
                .canary
                .as_ref()
                .map_or(0_u64, |c| u64::from(c.digests_checked));
            serving_canary_result.insert(bkey.clone(), canary_val);
            serving_canary_digests.insert(bkey.clone(), digests_val);
            if has_router || st_b.in_router {
                serving_in_router.insert(bkey.clone(), i64::from(st_b.in_router));
            }
            serving_soak_rem.insert(bkey, 0.0);
        }
    }

    let mut placement_coverage: BTreeMap<(String, String, String), f64> = BTreeMap::new();
    let mut placement_set_bytes: BTreeMap<(String, String, String), u64> = BTreeMap::new();
    let mut placement_served_match: BTreeMap<(String, String, String), i64> = BTreeMap::new();

    for placement in &inner.snapshot.placements {
        let Some(ns) = placement.namespace() else {
            continue;
        };
        let placement_name = placement.name_any();
        if ns.is_empty() || placement_name.is_empty() {
            continue;
        }
        let Some(status) = &placement.status else {
            continue;
        };
        if let Some(plan) = &status.plan {
            if plan.coverage.bank.is_finite() {
                placement_coverage.insert(
                    (ns.clone(), placement_name.clone(), "bank".to_string()),
                    plan.coverage.bank,
                );
            }
            if plan.coverage.nvme.is_finite() {
                placement_coverage.insert(
                    (ns.clone(), placement_name.clone(), "nvme".to_string()),
                    plan.coverage.nvme,
                );
            }
            for (box_name, &share) in &plan.coverage.boxes {
                if !box_name.is_empty() && share.is_finite() {
                    placement_coverage.insert(
                        (
                            ns.clone(),
                            placement_name.clone(),
                            format!("box:{box_name}"),
                        ),
                        share,
                    );
                }
            }
            for (box_name, &down_share) in &plan.coverage.nvme_if_box_down {
                if !box_name.is_empty() && down_share.is_finite() {
                    placement_coverage.insert(
                        (
                            ns.clone(),
                            placement_name.clone(),
                            format!("nvme_if_box_down:{box_name}"),
                        ),
                        down_share,
                    );
                }
            }
        }
        for (box_name, set_st) in &status.sets {
            if !box_name.is_empty() {
                placement_set_bytes.insert(
                    (ns.clone(), placement_name.clone(), box_name.clone()),
                    set_st.bytes,
                );
            }
        }
        for (box_name, served_st) in &status.served {
            if !box_name.is_empty() {
                placement_served_match.insert(
                    (ns.clone(), placement_name.clone(), box_name.clone()),
                    i64::from(served_st.matches_plan),
                );
            }
        }
    }

    let mut node_memory: BTreeMap<(String, &'static str), u64> = BTreeMap::new();
    let mut node_bandwidth: BTreeMap<(String, &'static str), f64> = BTreeMap::new();
    let mut node_page_size: BTreeMap<String, u64> = BTreeMap::new();

    for node in &inner.snapshot.nodes {
        let node_name = node.name_any();
        if node_name.is_empty() {
            continue;
        }
        let Some(status) = &node.status else {
            continue;
        };
        if let Some(mem) = &status.memory {
            node_memory.insert((node_name.clone(), "system"), mem.system_bytes);
            if let Some(vram) = mem.vram_bytes {
                node_memory.insert((node_name.clone(), "vram"), vram);
            }
            if let Some(gtt) = mem.gtt_bytes {
                node_memory.insert((node_name.clone(), "gtt"), gtt);
            }
            if let Some(ps) = mem.page_size {
                node_page_size.insert(node_name.clone(), ps);
            }
        }
        if let Some(bw) = &status.bandwidth {
            // FweNode reports decimal GB/s; the metric exports the base unit (bytes per second).
            if bw.gpu_gbps.is_finite() && bw.gpu_gbps > 0.0 {
                node_bandwidth.insert((node_name.clone(), "gpu"), bw.gpu_gbps * 1e9);
            }
            if bw.cpu_gbps.is_finite() && bw.cpu_gbps > 0.0 {
                node_bandwidth.insert((node_name, "cpu"), bw.cpu_gbps * 1e9);
            }
        }
    }

    let mut out = String::with_capacity(4096);

    // 1. fwe_model_verified
    write_metric_header(
        &mut out,
        "fwe_model_verified",
        "gauge",
        "Whether FweModel shards, store, and required snapshot passed verification on a node (1 = verified, 0 = unverified).",
    );
    for ((ns, model, node), val) in &model_verified {
        write_i64_sample(
            &mut out,
            "fwe_model_verified",
            &[("namespace", ns), ("model", model), ("node", node)],
            *val,
        );
    }

    // 2. fwe_model_verify_seconds
    write_metric_header(
        &mut out,
        "fwe_model_verify_seconds",
        "gauge",
        "Duration in seconds of the most recent FweModel verification Job on a node.",
    );
    for ((ns, model, node), secs) in &inner.model_verify_seconds {
        write_f64_sample(
            &mut out,
            "fwe_model_verify_seconds",
            &[("namespace", ns), ("model", model), ("node", node)],
            *secs,
        );
    }

    // 3. fwe_model_file_age_seconds
    write_metric_header(
        &mut out,
        "fwe_model_file_age_seconds",
        "gauge",
        "Age in seconds since the verified file modification timestamp (mtime) on a node.",
    );
    for ((ns, model, node, file), age) in &model_file_age {
        write_i64_sample(
            &mut out,
            "fwe_model_file_age_seconds",
            &[
                ("namespace", ns),
                ("model", model),
                ("node", node),
                ("file", file),
            ],
            *age,
        );
    }

    // 4. fwe_model_file_mtime_timestamp_seconds
    // The raw mtime, not a clock-derived age: alert rules comparing it against a past
    // baseline stay immune to clock steps on the operator host.
    write_metric_header(
        &mut out,
        "fwe_model_file_mtime_timestamp_seconds",
        "gauge",
        "Verified file modification timestamp (mtime) in Unix seconds on a node.",
    );
    for ((ns, model, node, file), mtime) in &model_file_mtime {
        write_i64_sample(
            &mut out,
            "fwe_model_file_mtime_timestamp_seconds",
            &[
                ("namespace", ns),
                ("model", model),
                ("node", node),
                ("file", file),
            ],
            *mtime,
        );
    }

    // 5. fwe_serving_phase
    write_metric_header(
        &mut out,
        "fwe_serving_phase",
        "gauge",
        "One-hot rollout state-machine phase (1 = active phase, 0 = inactive) for each FweServing backend.",
    );
    for ((ns, serving, backend, model, node, phase), val) in &serving_phase {
        write_i64_sample(
            &mut out,
            "fwe_serving_phase",
            &[
                ("namespace", ns),
                ("serving", serving),
                ("backend", backend),
                ("model", model),
                ("node", node),
                ("phase", phase),
            ],
            *val,
        );
    }

    // 6. fwe_serving_canary_result
    write_metric_header(
        &mut out,
        "fwe_serving_canary_result",
        "gauge",
        "Latest canary digest verdict for an FweServing backend (1 = pass, 0 = fail, -1 = not run).",
    );
    for ((ns, serving, backend), val) in &serving_canary_result {
        write_i64_sample(
            &mut out,
            "fwe_serving_canary_result",
            &[
                ("namespace", ns),
                ("serving", serving),
                ("backend", backend),
            ],
            *val,
        );
    }

    // 7. fwe_serving_canary_digests_checked
    write_metric_header(
        &mut out,
        "fwe_serving_canary_digests_checked",
        "gauge",
        "Number of prompt digest chains verified against the gold table by the latest canary run.",
    );
    for ((ns, serving, backend), val) in &serving_canary_digests {
        write_u64_sample(
            &mut out,
            "fwe_serving_canary_digests_checked",
            &[
                ("namespace", ns),
                ("serving", serving),
                ("backend", backend),
            ],
            *val,
        );
    }

    // 8. fwe_serving_in_router
    write_metric_header(
        &mut out,
        "fwe_serving_in_router",
        "gauge",
        "Whether an FweServing backend is currently registered in the router ConfigMap (1 = in router, 0 = absent).",
    );
    for ((ns, serving, backend), val) in &serving_in_router {
        write_i64_sample(
            &mut out,
            "fwe_serving_in_router",
            &[
                ("namespace", ns),
                ("serving", serving),
                ("backend", backend),
            ],
            *val,
        );
    }

    // 9. fwe_serving_soak_remaining_seconds
    write_metric_header(
        &mut out,
        "fwe_serving_soak_remaining_seconds",
        "gauge",
        "Remaining spill-soak duration in seconds before an FweServing backend in Soaking is eligible for Serving.",
    );
    for ((ns, serving, backend), val) in &serving_soak_rem {
        write_f64_sample(
            &mut out,
            "fwe_serving_soak_remaining_seconds",
            &[
                ("namespace", ns),
                ("serving", serving),
                ("backend", backend),
            ],
            *val,
        );
    }

    // 10. fwe_placement_coverage_ratio
    write_metric_header(
        &mut out,
        "fwe_placement_coverage_ratio",
        "gauge",
        "Planned routed-expert selection share across bank, remote boxes (box:<name>), nvme, and nvme_if_box_down:<name>.",
    );
    for ((ns, placement, target), share) in &placement_coverage {
        write_f64_sample(
            &mut out,
            "fwe_placement_coverage_ratio",
            &[
                ("namespace", ns),
                ("placement", placement),
                ("target", target),
            ],
            *share,
        );
    }

    // 11. fwe_placement_set_bytes
    write_metric_header(
        &mut out,
        "fwe_placement_set_bytes",
        "gauge",
        "Total packed routed-expert record bytes assigned to each remote box in FweExpertPlacement.",
    );
    for ((ns, placement, box_name), bytes) in &placement_set_bytes {
        write_u64_sample(
            &mut out,
            "fwe_placement_set_bytes",
            &[
                ("namespace", ns),
                ("placement", placement),
                ("box", box_name),
            ],
            *bytes,
        );
    }

    // 12. fwe_placement_served_matches_plan
    write_metric_header(
        &mut out,
        "fwe_placement_served_matches_plan",
        "gauge",
        "Whether a remote expert box's advertised set matches the planned FweExpertPlacement set (1 = match, 0 = mismatch).",
    );
    for ((ns, placement, box_name), val) in &placement_served_match {
        write_i64_sample(
            &mut out,
            "fwe_placement_served_matches_plan",
            &[
                ("namespace", ns),
                ("placement", placement),
                ("box", box_name),
            ],
            *val,
        );
    }

    // 13. fwe_node_memory_bytes
    write_metric_header(
        &mut out,
        "fwe_node_memory_bytes",
        "gauge",
        "Probed node memory pool capacity in bytes by kind (system, vram, gtt).",
    );
    for ((node, kind), bytes) in &node_memory {
        write_u64_sample(
            &mut out,
            "fwe_node_memory_bytes",
            &[("node", node), ("kind", kind)],
            *bytes,
        );
    }

    // 14. fwe_node_bandwidth_bytes_per_second
    write_metric_header(
        &mut out,
        "fwe_node_bandwidth_bytes_per_second",
        "gauge",
        "Measured node sustained streaming read bandwidth in bytes per second by device (gpu, cpu).",
    );
    for ((node, device), bytes_per_second) in &node_bandwidth {
        write_f64_sample(
            &mut out,
            "fwe_node_bandwidth_bytes_per_second",
            &[("node", node), ("device", device)],
            *bytes_per_second,
        );
    }

    // 15. fwe_node_page_size_bytes
    write_metric_header(
        &mut out,
        "fwe_node_page_size_bytes",
        "gauge",
        "Probed OS virtual memory page size in bytes on each FweNode.",
    );
    for (node, ps) in &node_page_size {
        write_u64_sample(&mut out, "fwe_node_page_size_bytes", &[("node", node)], *ps);
    }

    // 16. fwe_reconcile_total
    write_metric_header(
        &mut out,
        "fwe_reconcile_total",
        "counter",
        "Total controller reconciliation attempts partitioned by controller and result (ok, error).",
    );
    for kind in ControllerKind::ALL {
        let stats = inner.controllers.get(&kind).cloned().unwrap_or_default();
        write_u64_sample(
            &mut out,
            "fwe_reconcile_total",
            &[("controller", kind.as_str()), ("result", "ok")],
            stats.ok_total,
        );
        write_u64_sample(
            &mut out,
            "fwe_reconcile_total",
            &[("controller", kind.as_str()), ("result", "error")],
            stats.error_total,
        );
    }

    // 17. fwe_reconcile_seconds
    write_metric_header(
        &mut out,
        "fwe_reconcile_seconds",
        "histogram",
        "Controller reconciliation latency distribution in seconds.",
    );
    for kind in ControllerKind::ALL {
        let stats = inner.controllers.get(&kind).cloned().unwrap_or_default();
        let ctrl = kind.as_str();
        for (bound, &count) in RECONCILE_DURATION_BUCKETS.iter().zip(&stats.bucket_counts) {
            let le_str = bound.to_string();
            write_u64_sample(
                &mut out,
                "fwe_reconcile_seconds_bucket",
                &[("controller", ctrl), ("le", &le_str)],
                count,
            );
        }
        write_u64_sample(
            &mut out,
            "fwe_reconcile_seconds_bucket",
            &[("controller", ctrl), ("le", "+Inf")],
            stats.total_count,
        );
        write_f64_sample(
            &mut out,
            "fwe_reconcile_seconds_sum",
            &[("controller", ctrl)],
            stats.duration_sum_secs,
        );
        write_u64_sample(
            &mut out,
            "fwe_reconcile_seconds_count",
            &[("controller", ctrl)],
            stats.total_count,
        );
    }

    // 18. fwe_reconcile_errors_total
    write_metric_header(
        &mut out,
        "fwe_reconcile_errors_total",
        "counter",
        "Total failed controller reconciliation passes by controller.",
    );
    for kind in ControllerKind::ALL {
        let stats = inner.controllers.get(&kind).cloned().unwrap_or_default();
        write_u64_sample(
            &mut out,
            "fwe_reconcile_errors_total",
            &[("controller", kind.as_str())],
            stats.error_total,
        );
    }

    out
}

#[derive(Debug)]
struct HealthInner {
    alive: bool,
    unready_reason: Option<String>,
}

/// Thread-safe liveness (`/healthz`) and readiness (`/readyz`) state shared with [`ObservabilityServer`].
#[derive(Debug)]
pub struct ReadinessState {
    inner: RwLock<HealthInner>,
}

impl Default for ReadinessState {
    fn default() -> Self {
        Self::unready("informer caches have not completed initial sync")
    }
}

impl ReadinessState {
    /// Constructs a [`ReadinessState`] initially alive and ready (`200 OK` on both `/healthz` and `/readyz`).
    #[must_use]
    pub fn ready() -> Self {
        Self {
            inner: RwLock::new(HealthInner {
                alive: true,
                unready_reason: None,
            }),
        }
    }

    /// Constructs a [`ReadinessState`] initially alive (`/healthz` `200 OK`) and unready (`/readyz` `503`).
    #[must_use]
    pub fn unready(reason: impl Into<String>) -> Self {
        let raw = reason.into();
        let clean = sanitize_reason(&raw, "operator is initializing");
        Self {
            inner: RwLock::new(HealthInner {
                alive: true,
                unready_reason: Some(clean),
            }),
        }
    }

    /// Marks the operator ready so `/readyz` answers `200 OK`.
    pub fn set_ready(&self) {
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        guard.unready_reason = None;
    }

    /// Marks the operator unready with a specific diagnostic reason returned by `/readyz` (`503`).
    pub fn set_unready(&self, reason: impl Into<String>) {
        let raw = reason.into();
        let clean = sanitize_reason(&raw, "operator marked not ready");
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        guard.unready_reason = Some(clean);
    }

    /// Updates the liveness flag reported by `/healthz` (`true` = `200 OK`, `false` = `503`).
    pub fn set_alive(&self, alive: bool) {
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        guard.alive = alive;
    }

    /// Whether `/healthz` currently reports healthy (`true`).
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.inner
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .alive
    }

    /// Whether `/readyz` currently reports ready (`true`).
    #[must_use]
    pub fn is_ready(&self) -> bool {
        let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        guard.alive && guard.unready_reason.is_none()
    }
}

fn sanitize_reason(raw: &str, fallback: &str) -> String {
    let single_line: String = raw
        .chars()
        .map(|c| if c == '\r' || c == '\n' { ' ' } else { c })
        .collect();
    let trimmed = single_line.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Evaluated HTTP response produced by [`handle_observability_request`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdminHttpResponse {
    /// Numeric HTTP status code (`200`, `400`, `404`, `405`, `408`, `431`, `503`).
    pub status_code: u16,
    /// HTTP reason phrase (`"OK"`, `"Service Unavailable"`, etc.).
    pub reason_phrase: &'static str,
    /// Response `Content-Type` header value.
    pub content_type: &'static str,
    /// Optional `Allow` header value on `405 Method Not Allowed`.
    pub allow: Option<&'static str>,
    /// Full body payload (used for `Content-Length`; omitted on the wire when `head_only` is `true`).
    pub body: String,
    /// Whether the request method was `HEAD` (suppresses response body bytes while keeping headers).
    pub head_only: bool,
}

impl AdminHttpResponse {
    fn encode_wire(&self) -> Vec<u8> {
        let mut head =
            String::with_capacity(256 + if self.head_only { 0 } else { self.body.len() });
        let _ = write!(
            head,
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n",
            self.status_code,
            self.reason_phrase,
            self.content_type,
            self.body.len()
        );
        if let Some(allow) = self.allow {
            let _ = write!(head, "Allow: {allow}\r\n");
        }
        head.push_str("\r\n");
        if !self.head_only {
            head.push_str(&self.body);
        }
        head.into_bytes()
    }
}

/// Evaluates an admin HTTP request (`GET` / `HEAD` for `/healthz`, `/readyz`, `/metrics`) deterministically.
#[must_use]
pub fn handle_observability_request(
    method: &str,
    target: &str,
    metrics: &OperatorMetrics,
    readiness: &ReadinessState,
    now: Timestamp,
) -> AdminHttpResponse {
    let head_only = match method {
        "GET" => false,
        "HEAD" => true,
        _ => {
            return AdminHttpResponse {
                status_code: 405,
                reason_phrase: "Method Not Allowed",
                content_type: PLAIN_TEXT_CONTENT_TYPE,
                allow: Some("GET, HEAD"),
                body: "method not allowed; use GET or HEAD\n".to_string(),
                head_only: false,
            };
        }
    };

    let path = target.split_once('?').map_or(target, |(p, _)| p);
    match path {
        "/healthz" => {
            if readiness.is_alive() {
                AdminHttpResponse {
                    status_code: 200,
                    reason_phrase: "OK",
                    content_type: PLAIN_TEXT_CONTENT_TYPE,
                    allow: None,
                    body: "ok\n".to_string(),
                    head_only,
                }
            } else {
                AdminHttpResponse {
                    status_code: 503,
                    reason_phrase: "Service Unavailable",
                    content_type: PLAIN_TEXT_CONTENT_TYPE,
                    allow: None,
                    body: "not alive: operator shutting down\n".to_string(),
                    head_only,
                }
            }
        }
        "/readyz" => {
            let (alive, unready_reason) = {
                let guard = readiness
                    .inner
                    .read()
                    .unwrap_or_else(PoisonError::into_inner);
                (guard.alive, guard.unready_reason.clone())
            };
            if !alive {
                AdminHttpResponse {
                    status_code: 503,
                    reason_phrase: "Service Unavailable",
                    content_type: PLAIN_TEXT_CONTENT_TYPE,
                    allow: None,
                    body: "not ready: operator shutting down\n".to_string(),
                    head_only,
                }
            } else if let Some(reason) = unready_reason {
                AdminHttpResponse {
                    status_code: 503,
                    reason_phrase: "Service Unavailable",
                    content_type: PLAIN_TEXT_CONTENT_TYPE,
                    allow: None,
                    body: format!("not ready: {reason}\n"),
                    head_only,
                }
            } else {
                AdminHttpResponse {
                    status_code: 200,
                    reason_phrase: "OK",
                    content_type: PLAIN_TEXT_CONTENT_TYPE,
                    allow: None,
                    body: "ready\n".to_string(),
                    head_only,
                }
            }
        }
        "/metrics" => AdminHttpResponse {
            status_code: 200,
            reason_phrase: "OK",
            content_type: METRICS_CONTENT_TYPE,
            allow: None,
            body: metrics.render_prometheus_at(now),
            head_only,
        },
        _ => AdminHttpResponse {
            status_code: 404,
            reason_phrase: "Not Found",
            content_type: PLAIN_TEXT_CONTENT_TYPE,
            allow: None,
            body: "not found; valid endpoints are /healthz, /readyz, /metrics\n".to_string(),
            head_only,
        },
    }
}

/// Async TCP HTTP server exposing `/metrics`, `/healthz`, and `/readyz` on the operator admin port.
#[derive(Debug)]
pub struct ObservabilityServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    metrics: Arc<OperatorMetrics>,
    readiness: Arc<ReadinessState>,
}

impl ObservabilityServer {
    /// Binds the admin HTTP listener to `addr` (pass `127.0.0.1:0` in tests for an ephemeral port).
    pub async fn bind(
        addr: SocketAddr,
        metrics: Arc<OperatorMetrics>,
        readiness: Arc<ReadinessState>,
    ) -> Result<Self, io::Error> {
        let listener = TcpListener::bind(addr).await?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            listener,
            local_addr,
            metrics,
            readiness,
        })
    }

    /// Bound local socket address (useful when bound to port `0`).
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Spawns the server loop onto the Tokio runtime until `shutdown` signals `true`.
    #[must_use]
    pub fn spawn(self, shutdown: watch::Receiver<bool>) -> JoinHandle<Result<(), io::Error>> {
        tokio::spawn(self.serve_until(shutdown))
    }

    /// Serves `/metrics`, `/healthz`, and `/readyz` until `shutdown` becomes `true` (or its sender drops).
    pub async fn serve_until(self, mut shutdown: watch::Receiver<bool>) -> Result<(), io::Error> {
        if *shutdown.borrow() {
            return Ok(());
        }
        let sem = Arc::new(Semaphore::new(MAX_CONCURRENT_ADMIN_CONNS));
        loop {
            tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        return Ok(());
                    }
                }
                accepted = self.listener.accept() => {
                    let (stream, _peer) = match accepted {
                        Ok(pair) => pair,
                        Err(err) if is_per_connection_accept_error(&err) => continue,
                        Err(_) => {
                            tokio::select! {
                                changed = shutdown.changed() => {
                                    if changed.is_err() || *shutdown.borrow() {
                                        return Ok(());
                                    }
                                }
                                () = tokio::time::sleep(ACCEPT_ERROR_BACKOFF) => {}
                            }
                            continue;
                        }
                    };
                    let Ok(permit) = Arc::clone(&sem).try_acquire_owned() else {
                        drop(stream);
                        continue;
                    };
                    let metrics = Arc::clone(&self.metrics);
                    let readiness = Arc::clone(&self.readiness);
                    tokio::spawn(async move {
                        let _permit = permit;
                        let _ = serve_one_connection(stream, &metrics, &readiness).await;
                    });
                }
            }
        }
    }
}

fn is_per_connection_accept_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionRefused
            | io::ErrorKind::Interrupted
            | io::ErrorKind::WouldBlock
    )
}

enum HeaderReadOutcome {
    Complete(usize),
    TooLarge,
    EofBeforeEnd(usize),
    Timeout,
}

async fn read_http_header_bytes(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
) -> Result<HeaderReadOutcome, io::Error> {
    let read_fut = async {
        let mut scratch = [0_u8; 1024];
        loop {
            if let Some(pos) = find_header_terminator(buf) {
                return Ok(HeaderReadOutcome::Complete(pos));
            }
            if buf.len() >= MAX_HTTP_HEADER_BYTES {
                return Ok(HeaderReadOutcome::TooLarge);
            }
            let max_chunk = (MAX_HTTP_HEADER_BYTES - buf.len()).min(scratch.len());
            let n = stream.read(&mut scratch[..max_chunk]).await?;
            if n == 0 {
                return Ok(HeaderReadOutcome::EofBeforeEnd(buf.len()));
            }
            buf.extend_from_slice(&scratch[..n]);
        }
    };
    match tokio::time::timeout(ADMIN_READ_TIMEOUT, read_fut).await {
        Ok(res) => res,
        Err(_) => Ok(HeaderReadOutcome::Timeout),
    }
}

fn find_header_terminator(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|idx| idx + 4)
        .or_else(|| buf.windows(2).position(|w| w == b"\n\n").map(|idx| idx + 2))
}

fn parse_request_line(header_bytes: &[u8]) -> Option<(&str, &str)> {
    let header_str = std::str::from_utf8(header_bytes).ok()?;
    let first_line = header_str.lines().next()?.trim_end_matches('\r');
    let mut parts = first_line.split_ascii_whitespace();
    let method = parts.next()?;
    let target = parts.next()?;
    let version = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if !(version == "HTTP/1.1" || version == "HTTP/1.0") {
        return None;
    }
    if !target.starts_with('/') {
        return None;
    }
    Some((method, target))
}

async fn serve_one_connection(
    mut stream: TcpStream,
    metrics: &OperatorMetrics,
    readiness: &ReadinessState,
) -> Result<(), io::Error> {
    let mut buf = Vec::with_capacity(512);
    let response = match read_http_header_bytes(&mut stream, &mut buf).await? {
        HeaderReadOutcome::Complete(end_idx) => match parse_request_line(&buf[..end_idx]) {
            Some((method, target)) => {
                handle_observability_request(method, target, metrics, readiness, Timestamp::now())
            }
            None => AdminHttpResponse {
                status_code: 400,
                reason_phrase: "Bad Request",
                content_type: PLAIN_TEXT_CONTENT_TYPE,
                allow: None,
                body: "malformed HTTP request line\n".to_string(),
                head_only: false,
            },
        },
        HeaderReadOutcome::TooLarge => AdminHttpResponse {
            status_code: 431,
            reason_phrase: "Request Header Fields Too Large",
            content_type: PLAIN_TEXT_CONTENT_TYPE,
            allow: None,
            body: "request headers exceed 8192 bytes\n".to_string(),
            head_only: false,
        },
        HeaderReadOutcome::Timeout => AdminHttpResponse {
            status_code: 408,
            reason_phrase: "Request Timeout",
            content_type: PLAIN_TEXT_CONTENT_TYPE,
            allow: None,
            body: "timed out reading HTTP request headers\n".to_string(),
            head_only: false,
        },
        HeaderReadOutcome::EofBeforeEnd(0) => return Ok(()),
        HeaderReadOutcome::EofBeforeEnd(_) => AdminHttpResponse {
            status_code: 400,
            reason_phrase: "Bad Request",
            content_type: PLAIN_TEXT_CONTENT_TYPE,
            allow: None,
            body: "incomplete HTTP request headers\n".to_string(),
            head_only: false,
        },
    };

    let wire = response.encode_wire();
    match tokio::time::timeout(ADMIN_WRITE_TIMEOUT, async {
        stream.write_all(&wire).await?;
        stream.shutdown().await
    })
    .await
    {
        Ok(res) => res,
        Err(_) => Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "timed out writing HTTP response",
        )),
    }
}

/// A `ServiceMonitor` field value that failed to parse into its typed form.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("`{value}` is not a valid {kind}")]
pub struct InvalidFieldValue {
    kind: &'static str,
    value: String,
}

impl InvalidFieldValue {
    fn new(kind: &'static str, value: &str) -> Self {
        Self {
            kind,
            value: value.to_string(),
        }
    }
}

/// Declares a string newtype that can only hold values accepted by `$accepts`, parsed through
/// `FromStr` (clap) and `TryFrom<String>` (serde) so invalid values never reach a builder.
macro_rules! parsed_string {
    ($(#[$doc:meta])* $name:ident, $kind:literal, $accepts:path) => {
        $(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(String);

        impl $name {
            /// The parsed value as a string slice.
            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl std::str::FromStr for $name {
            type Err = InvalidFieldValue;

            fn from_str(raw: &str) -> Result<Self, Self::Err> {
                if $accepts(raw) {
                    Ok(Self(raw.to_string()))
                } else {
                    Err(InvalidFieldValue::new($kind, raw))
                }
            }
        }

        impl TryFrom<String> for $name {
            type Error = InvalidFieldValue;

            fn try_from(raw: String) -> Result<Self, Self::Error> {
                raw.parse()
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.0
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

parsed_string!(
    /// A Kubernetes object name: a DNS-1123 subdomain (at most 253 characters).
    Dns1123Subdomain,
    "DNS-1123 subdomain",
    is_dns1123_subdomain
);

parsed_string!(
    /// A Kubernetes namespace name: a DNS-1123 label (at most 63 characters).
    Dns1123Label,
    "DNS-1123 label",
    is_dns1123_namespace_label
);

parsed_string!(
    /// A named `Service` port: an IANA service name (1 to 15 lowercase alphanumerics or single
    /// `-`, at least one letter).
    IanaPortName,
    "IANA port name",
    is_iana_port_name
);

parsed_string!(
    /// An HTTP scrape path: starts with `/` and contains no whitespace.
    MetricsPath,
    "HTTP scrape path",
    is_metrics_path
);

parsed_string!(
    /// A Kubernetes label key (optional DNS-1123 subdomain prefix, then a 63-character name).
    LabelKey,
    "Kubernetes label key",
    is_valid_k8s_label_key
);

/// One `key=value` Kubernetes label, as given to `fwe-operator servicemonitor --label`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelPair {
    /// Label key.
    pub key: LabelKey,
    /// Label value.
    pub value: LabelValue,
}

impl std::str::FromStr for LabelPair {
    type Err = InvalidFieldValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let (key, value) = raw
            .split_once('=')
            .ok_or_else(|| InvalidFieldValue::new("`key=value` label", raw))?;
        Ok(Self {
            key: key.parse()?,
            value: value.parse()?,
        })
    }
}

parsed_string!(
    /// A Kubernetes label value (empty, or a 63-character alphanumeric-bounded name).
    LabelValue,
    "Kubernetes label value",
    is_valid_k8s_label_value
);

/// Longest accepted scrape interval or timeout: an instant query stops returning a series 5m (the
/// lookback delta) after its last sample, and the committed gauge rules bridge scrape gaps with
/// `last_over_time(...[2m])`, so a slower interval leaves bridge windows empty for the tail of
/// each scrape interval and the gauge rules go blank between scrapes.
pub const MAX_SCRAPE_DURATION_MS: u64 = 120_000;

/// A positive Prometheus duration of at most 2m — for example `1m30s` — kept as written and as
/// milliseconds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ScrapeDuration {
    raw: String,
    millis: u64,
}

impl ScrapeDuration {
    /// The duration as written (`"30s"`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// The duration in milliseconds (always non-zero).
    #[must_use]
    pub const fn millis(&self) -> u64 {
        self.millis
    }
}

impl std::str::FromStr for ScrapeDuration {
    type Err = InvalidFieldValue;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        parse_prom_duration_ms(raw)
            .filter(|millis| *millis <= MAX_SCRAPE_DURATION_MS)
            .map(|millis| Self {
                raw: raw.to_string(),
                millis,
            })
            .ok_or_else(|| InvalidFieldValue::new("Prometheus duration in (0, 2m]", raw))
    }
}

impl TryFrom<String> for ScrapeDuration {
    type Error = InvalidFieldValue;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        raw.parse()
    }
}

impl From<ScrapeDuration> for String {
    fn from(value: ScrapeDuration) -> Self {
        value.raw
    }
}

impl std::fmt::Display for ScrapeDuration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.raw)
    }
}

/// Configuration parameters for rendering a Prometheus Operator `ServiceMonitor` manifest.
///
/// Every field is already parsed; [`build_service_monitor`] only checks the cross-field rules
/// (non-empty selector, `scrape_timeout <= interval`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceMonitorConfig {
    /// Metadata `name` of the `ServiceMonitor` (default [`DEFAULT_SERVICE_MONITOR_NAME`]).
    pub name: Dns1123Subdomain,
    /// Metadata `namespace` of the `ServiceMonitor` (default [`DEFAULT_OPERATOR_NAMESPACE`]).
    pub namespace: Dns1123Label,
    /// Extra metadata labels added to the `ServiceMonitor` (for Prometheus Operator `serviceMonitorSelector`).
    pub extra_labels: BTreeMap<LabelKey, LabelValue>,
    /// Label selector matching the `fwe-operator` admin `Service`.
    pub selector_labels: BTreeMap<LabelKey, LabelValue>,
    /// Named `Service` port exposing `/metrics` (default [`DEFAULT_ADMIN_PORT_NAME`]).
    pub port_name: IanaPortName,
    /// HTTP metrics scrape path (default `"/metrics"`).
    pub path: MetricsPath,
    /// Prometheus scrape interval (default [`DEFAULT_SCRAPE_INTERVAL`]).
    pub interval: ScrapeDuration,
    /// Prometheus scrape timeout (default [`DEFAULT_SCRAPE_TIMEOUT`], must be `<= interval`).
    pub scrape_timeout: ScrapeDuration,
}

impl Default for ServiceMonitorConfig {
    fn default() -> Self {
        // The literals below mirror the `DEFAULT_*` constants; a unit test parses each constant
        // and asserts it equals these values, so the in-module construction cannot drift.
        let mut selector_labels = BTreeMap::new();
        selector_labels.insert(
            LabelKey("app.kubernetes.io/name".to_string()),
            LabelValue("fwe-operator".to_string()),
        );
        selector_labels.insert(
            LabelKey("app.kubernetes.io/component".to_string()),
            LabelValue("controller".to_string()),
        );
        Self {
            name: Dns1123Subdomain(DEFAULT_SERVICE_MONITOR_NAME.to_string()),
            namespace: Dns1123Label(DEFAULT_OPERATOR_NAMESPACE.to_string()),
            extra_labels: BTreeMap::new(),
            selector_labels,
            port_name: IanaPortName(DEFAULT_ADMIN_PORT_NAME.to_string()),
            path: MetricsPath("/metrics".to_string()),
            interval: ScrapeDuration {
                raw: DEFAULT_SCRAPE_INTERVAL.to_string(),
                millis: 30_000,
            },
            scrape_timeout: ScrapeDuration {
                raw: DEFAULT_SCRAPE_TIMEOUT.to_string(),
                millis: 10_000,
            },
        }
    }
}

/// Typed `monitoring.coreos.com/v1` `ServiceMonitor` manifest rendered by [`build_service_monitor`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceMonitorManifest {
    /// `"monitoring.coreos.com/v1"`.
    pub api_version: String,
    /// `"ServiceMonitor"`.
    pub kind: String,
    /// Kubernetes object metadata (`name`, `namespace`, `labels`).
    pub metadata: ServiceMonitorMetadata,
    /// Prometheus Operator `ServiceMonitorSpec`.
    pub spec: ServiceMonitorSpec,
}

/// Object metadata on [`ServiceMonitorManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceMonitorMetadata {
    /// `ServiceMonitor` resource name.
    pub name: Dns1123Subdomain,
    /// `ServiceMonitor` resource namespace.
    pub namespace: Dns1123Label,
    /// Ordered metadata labels.
    pub labels: BTreeMap<LabelKey, LabelValue>,
}

/// Specification block on [`ServiceMonitorManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceMonitorSpec {
    /// Label selector matching the `fwe-operator` admin `Service`.
    pub selector: ServiceMonitorLabelSelector,
    /// Namespace selector restricting discovery to the operator's namespace.
    pub namespace_selector: ServiceMonitorNamespaceSelector,
    /// Scrape endpoint definitions.
    pub endpoints: Vec<ServiceMonitorEndpoint>,
}

/// `matchLabels` selector on [`ServiceMonitorSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceMonitorLabelSelector {
    /// Exact label key/value pairs matched against `Service` metadata labels.
    pub match_labels: BTreeMap<LabelKey, LabelValue>,
}

/// `matchNames` namespace selector on [`ServiceMonitorSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceMonitorNamespaceSelector {
    /// Explicit list of namespaces in which matching `Service` objects are scraped.
    pub match_names: Vec<Dns1123Label>,
}

/// Single HTTP metrics endpoint entry on [`ServiceMonitorSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceMonitorEndpoint {
    /// Named port on the target `Service`.
    pub port: IanaPortName,
    /// HTTP request path (`"/metrics"`).
    pub path: MetricsPath,
    /// Scrape interval (`"30s"`).
    pub interval: ScrapeDuration,
    /// Per-scrape timeout (`"10s"`).
    pub scrape_timeout: ScrapeDuration,
    /// Keeps the custom resource's `namespace` metric label from being overwritten by the scrape
    /// target's own `namespace` (the operator's namespace) on ingestion.
    pub honor_labels: bool,
}

fn is_dns1123_label(s: &str, max_len: usize) -> bool {
    if s.is_empty() || s.len() > max_len {
        return false;
    }
    let bytes = s.as_bytes();
    let first_last_ok = bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit();
    let end_ok =
        bytes[bytes.len() - 1].is_ascii_lowercase() || bytes[bytes.len() - 1].is_ascii_digit();
    first_last_ok
        && end_ok
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
}

fn is_dns1123_namespace_label(s: &str) -> bool {
    is_dns1123_label(s, 63)
}

fn is_iana_port_name(s: &str) -> bool {
    is_dns1123_label(s, 15) && s.bytes().any(|b| b.is_ascii_lowercase()) && !s.contains("--")
}

fn is_dns1123_subdomain(s: &str) -> bool {
    !s.is_empty() && s.len() <= 253 && s.split('.').all(|part| is_dns1123_label(part, 63))
}

fn is_metrics_path(s: &str) -> bool {
    s.starts_with('/') && !s.chars().any(char::is_whitespace)
}

fn is_valid_k8s_label_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 63 {
        return false;
    }
    let bytes = name.as_bytes();
    let first_ok = bytes[0].is_ascii_alphanumeric();
    let last_ok = bytes[bytes.len() - 1].is_ascii_alphanumeric();
    first_ok
        && last_ok
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(*b, b'-' | b'_' | b'.'))
}

fn is_valid_k8s_label_key(key: &str) -> bool {
    match key.split_once('/') {
        Some((prefix, name)) => is_dns1123_subdomain(prefix) && is_valid_k8s_label_name(name),
        None => is_valid_k8s_label_name(key),
    }
}

fn is_valid_k8s_label_value(val: &str) -> bool {
    val.is_empty() || is_valid_k8s_label_name(val)
}

/// Parses a positive Prometheus duration (`([0-9]+y)?([0-9]+w)?([0-9]+d)?([0-9]+h)?([0-9]+m)?([0-9]+s)?([0-9]+ms)?`)
/// into milliseconds, requiring strictly descending unit order and a non-zero total duration.
fn parse_prom_duration_ms(raw: &str) -> Option<u64> {
    if raw.is_empty() {
        return None;
    }
    let mut rest = raw;
    let mut prev_rank: u8 = 8;
    let mut total_ms: u64 = 0;
    while !rest.is_empty() {
        let digit_len = rest
            .find(|c: char| !c.is_ascii_digit())
            .filter(|&idx| idx > 0)?;
        let (digits, after_digits) = rest.split_at(digit_len);
        let num: u64 = digits.parse().ok()?;
        let unit_len = after_digits
            .find(|c: char| !c.is_ascii_alphabetic())
            .unwrap_or(after_digits.len());
        if unit_len == 0 {
            return None;
        }
        let (unit, next_rest) = after_digits.split_at(unit_len);
        let (rank, mult_ms): (u8, u64) = match unit {
            "y" => (7, 31_536_000_000),
            "w" => (6, 604_800_000),
            "d" => (5, 86_400_000),
            "h" => (4, 3_600_000),
            "m" => (3, 60_000),
            "s" => (2, 1_000),
            "ms" => (1, 1),
            _ => return None,
        };
        if rank >= prev_rank {
            return None;
        }
        prev_rank = rank;
        let seg_ms = num.checked_mul(mult_ms)?;
        total_ms = total_ms.checked_add(seg_ms)?;
        rest = next_rest;
    }
    (total_ms > 0).then_some(total_ms)
}

/// Constructs a [`ServiceMonitorManifest`] targeting `fwe-operator`'s `/metrics` endpoint.
///
/// The fields of `cfg` are already parsed; this checks only the cross-field rules: a non-empty
/// selector and `scrape_timeout <= interval`.
pub fn build_service_monitor(
    cfg: &ServiceMonitorConfig,
) -> Result<ServiceMonitorManifest, ObservabilityError> {
    if cfg.scrape_timeout.millis() > cfg.interval.millis() {
        return Err(ObservabilityError::InvalidServiceMonitor(format!(
            "scrape_timeout `{}` exceeds interval `{}`",
            cfg.scrape_timeout, cfg.interval
        )));
    }
    if cfg.selector_labels.is_empty() {
        return Err(ObservabilityError::InvalidServiceMonitor(
            "selector_labels cannot be empty".to_string(),
        ));
    }

    let mut labels = cfg.selector_labels.clone();
    for (k, v) in &cfg.extra_labels {
        labels.insert(k.clone(), v.clone());
    }

    Ok(ServiceMonitorManifest {
        api_version: "monitoring.coreos.com/v1".to_string(),
        kind: "ServiceMonitor".to_string(),
        metadata: ServiceMonitorMetadata {
            name: cfg.name.clone(),
            namespace: cfg.namespace.clone(),
            labels,
        },
        spec: ServiceMonitorSpec {
            selector: ServiceMonitorLabelSelector {
                match_labels: cfg.selector_labels.clone(),
            },
            namespace_selector: ServiceMonitorNamespaceSelector {
                match_names: vec![cfg.namespace.clone()],
            },
            endpoints: vec![ServiceMonitorEndpoint {
                port: cfg.port_name.clone(),
                path: cfg.path.clone(),
                interval: cfg.interval.clone(),
                scrape_timeout: cfg.scrape_timeout.clone(),
                honor_labels: true,
            }],
        },
    })
}

/// Renders the `ServiceMonitor` manifest for `cfg` as deterministic YAML.
pub fn render_service_monitor_yaml(
    cfg: &ServiceMonitorConfig,
) -> Result<String, ObservabilityError> {
    let manifest = build_service_monitor(cfg)?;
    let mut yaml = serde_saphyr::to_string(&manifest)?;
    if !yaml.ends_with('\n') {
        yaml.push('\n');
    }
    Ok(yaml)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::sync::Arc;
    use std::time::Duration;

    use fwe_operator_api::{
        BackendRolloutState, CanaryResult, ComputeKind, ComputeSpec, FweExpertPlacement,
        FweExpertPlacementSpec, FweExpertPlacementStatus, FweModel, FweModelSpec, FweModelStatus,
        FweNode, FweNodeSpec, FweNodeStatus, FweServing, FweServingSpec, FweServingStatus,
        GpuDriver, GpuVendor, ModelFamily, ModelFileMemo, ModelFileSpec, ModelNodeRootSpec,
        ModelNodeVerificationStatus, ModelSnapshotStatus, NodeArch, NodeBandwidthInfo,
        NodeMemoryInfo, PlacementBankSpec, PlacementBoxSetStatus, PlacementBoxSpec,
        PlacementConfigMapRef, PlacementCoverageStatus, PlacementPlanStatus, PlacementRank,
        PlacementRoutingSpec, PlacementServedBoxStatus, ServingBackendSpec, ServingBackendStatus,
        ServingCanarySpec, ServingCanaryStatus, ServingPhase, ServingResourcesSpec,
        ServingRouterSpec, ServingSlotsSpec,
    };
    use jiff::Timestamp;
    use k8s_openapi::api::batch::v1::{Job, JobStatus};
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, Time};
    use serde::Deserialize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio::sync::watch;

    use super::{
        ALL_OPERATOR_METRIC_NAMES, ClusterMetricsSnapshot, ControllerKind, DEFAULT_ADMIN_PORT_NAME,
        DEFAULT_OPERATOR_NAMESPACE, DEFAULT_SCRAPE_INTERVAL, DEFAULT_SCRAPE_TIMEOUT,
        DEFAULT_SERVICE_MONITOR_NAME, Dns1123Label, Dns1123Subdomain, IanaPortName, LabelKey,
        LabelValue, MAX_SCRAPE_DURATION_MS, METRICS_CONTENT_TYPE, MetricsPath, ObservabilityServer,
        OperatorMetrics, ReadinessState, ScrapeDuration, ServiceMonitorConfig,
        ServiceMonitorManifest, build_service_monitor, handle_observability_request,
        render_service_monitor_yaml,
    };

    const GOLDEN_SERVICEMONITOR_YAML: &str =
        include_str!("../../../deploy/monitoring/servicemonitor.yaml");
    const ALERT_RULES_YAML: &str = include_str!("../../../deploy/monitoring/alert-rules.yaml");

    fn sample_snapshot() -> ClusterMetricsSnapshot {
        let model = FweModel {
            metadata: ObjectMeta {
                name: Some("model-q4".to_string()),
                namespace: Some("inference".to_string()),
                ..ObjectMeta::default()
            },
            spec: FweModelSpec {
                family: ModelFamily::Glm5,
                quant: "UD-Q4_K_XL".to_string(),
                files: vec![ModelFileSpec {
                    path: "model-00001.gguf".to_string(),
                    sha256: "a".repeat(64),
                }],
                store: None,
                snapshot: None,
                roots: vec![
                    ModelNodeRootSpec {
                        node: "node-a".to_string(),
                        host_path: "/var/lib/fwe/models/q4".to_string(),
                        store_host_path: None,
                        snapshot_host_path: None,
                    },
                    ModelNodeRootSpec {
                        node: "node-b".to_string(),
                        host_path: "/var/lib/fwe/models/q4".to_string(),
                        store_host_path: None,
                        snapshot_host_path: None,
                    },
                ],
            },
            status: Some(FweModelStatus {
                nodes: vec![ModelNodeVerificationStatus {
                    node: "node-a".to_string(),
                    verified: true,
                    files: vec![ModelFileMemo {
                        path: "model-00001.gguf".to_string(),
                        sha256: "a".repeat(64),
                        size_bytes: 10_737_418_240,
                        mtime_unix: 1_797_634_800,
                    }],
                    snapshot: Some(ModelSnapshotStatus {
                        path: "experts-q4.k3sn".to_string(),
                        present: true,
                        sha256: Some("b".repeat(64)),
                        size_bytes: Some(1_048_576),
                        mtime_unix: Some(1_797_636_600),
                    }),
                    ..ModelNodeVerificationStatus::default()
                }],
                ..FweModelStatus::default()
            }),
        };

        let serving = FweServing {
            metadata: ObjectMeta {
                name: Some("primary-serving".to_string()),
                namespace: Some("inference".to_string()),
                ..ObjectMeta::default()
            },
            spec: FweServingSpec {
                phase: ServingPhase::Canary,
                auto_promote: true,
                router: Some(ServingRouterSpec {
                    config_map: "inference-router".to_string(),
                    deployment: None,
                    backend_order: vec!["backend-a".to_string()],
                }),
                clients: None,
                backends: vec![ServingBackendSpec {
                    name: "backend-a".to_string(),
                    node: "node-a".to_string(),
                    model: "model-q4".to_string(),
                    mmproj: None,
                    alias: None,
                    image: "ghcr.io/xerootg/fwe-engine@sha256:1111111111111111111111111111111111111111111111111111111111111111".to_string(),
                    compute: ComputeSpec {
                        kind: ComputeKind::Hip,
                        arch: Some("gfx1151".to_string()),
                    },
                    threads: Some(16),
                    slots: ServingSlotsSpec {
                        count: 4,
                        ctx_per_slot: Some(32_768),
                        per_slot_ctx: Vec::new(),
                        reserve: 1,
                    },
                    bank: None,
                    prompt_cache_ram_mib: None,
                    prompt_cache_disk: None,
                    expert_placement: Some("experts-plan".to_string()),
                    remote_tier: None,
                    router: None,
                    resources: ServingResourcesSpec {
                        cpu: "12".to_string(),
                        memory: "48Gi".to_string(),
                        gpu: None,
                    },
                    runtime_class_name: None,
                    tolerations: None,
                    pod_labels: BTreeMap::new(),
                    termination_grace_period_seconds: 300,
                    canary: ServingCanarySpec {
                        order_id: "ieee-lane32@v1".to_string(),
                        golds: "golds-ieee".to_string(),
                        soak_hours: 24,
                    },
                }],
            },
            status: Some(FweServingStatus {
                observed_generation: Some(1),
                backends: vec![ServingBackendStatus {
                    name: "backend-a".to_string(),
                    deployment: "fwe-serving-primary-serving-backend-a".to_string(),
                    state: BackendRolloutState::Soaking,
                    ready: true,
                    canary: Some(ServingCanaryStatus {
                        result: CanaryResult::Pass,
                        order_id: Some("ieee-lane32@v1".to_string()),
                        digests_checked: 32,
                        at: Some("2026-12-19T00:00:00Z".to_string()),
                        report: None,
                    }),
                    soak_started_at: Some("2026-12-18T22:00:00Z".to_string()),
                    in_router: true,
                    last_applied_phase: Some(ServingPhase::Canary),
                    canary_spec_digest: Some("0123456789abcdef".to_string()),
                    last_canary_job_uid: Some("uid-canary-1".to_string()),
                    soak_baseline_restarts: Some(0),
                    soak_baseline_router_5xx: Some(0),
                    failure_reason: None,
                }],
                conditions: Vec::new(),
            }),
        };

        let mut boxes_cov = BTreeMap::new();
        boxes_cov.insert("box-a".to_string(), 0.35);
        let mut down_cov = BTreeMap::new();
        down_cov.insert("box-a".to_string(), 0.45);
        let mut sets = BTreeMap::new();
        sets.insert(
            "box-a".to_string(),
            PlacementBoxSetStatus {
                config_map: "fwe-placement-experts-plan-box-a-set".to_string(),
                records: 512,
                bytes: 536_870_912,
                sha256: "c".repeat(64),
            },
        );
        let mut served = BTreeMap::new();
        served.insert(
            "box-a".to_string(),
            PlacementServedBoxStatus {
                matches_plan: true,
                advertised_at: Some("2026-12-19T00:00:00Z".to_string()),
                advertised_records: Some(512),
                missing_records: None,
                extra_records: None,
                message: None,
            },
        );

        let placement = FweExpertPlacement {
            metadata: ObjectMeta {
                name: Some("experts-plan".to_string()),
                namespace: Some("inference".to_string()),
                ..ObjectMeta::default()
            },
            spec: FweExpertPlacementSpec {
                model: "model-q4".to_string(),
                layers: Vec::new(),
                routing: PlacementRoutingSpec {
                    csv: PlacementConfigMapRef {
                        config_map: "routing-trace".to_string(),
                        key: None,
                    },
                    rank: PlacementRank::Decode,
                },
                bank: PlacementBankSpec {
                    mib: Some(32_768.0),
                    ..PlacementBankSpec::default()
                },
                boxes: vec![PlacementBoxSpec {
                    name: "box-a".to_string(),
                    node: Some("node-b".to_string()),
                    budget_gib: Some(16.0),
                    budget_mib: None,
                    budget_bytes: None,
                    compute: None,
                    combos: None,
                    advertised_set: None,
                }],
            },
            status: Some(FweExpertPlacementStatus {
                observed_generation: Some(1),
                plan: Some(PlacementPlanStatus {
                    bank_slots: Vec::new(),
                    coverage: PlacementCoverageStatus {
                        bank: 0.55,
                        boxes: boxes_cov,
                        nvme: 0.10,
                        nvme_if_box_down: down_cov,
                    },
                }),
                sets,
                served,
                conditions: Vec::new(),
            }),
        };

        let node = FweNode {
            metadata: ObjectMeta {
                name: Some("node-a".to_string()),
                ..ObjectMeta::default()
            },
            spec: FweNodeSpec::default(),
            status: Some(FweNodeStatus {
                arch: Some(NodeArch::Amd64),
                vendor: Some(GpuVendor::Amd),
                driver: Some(GpuDriver::Amdgpu),
                memory: Some(NodeMemoryInfo {
                    system_bytes: 137_438_953_472,
                    vram_bytes: Some(51_539_607_552),
                    gtt_bytes: Some(85_899_345_920),
                    page_size: Some(4096),
                }),
                bandwidth: Some(NodeBandwidthInfo {
                    gpu_gbps: 241.5,
                    cpu_gbps: 118.2,
                    measured_at: Some("2026-12-19T00:00:00Z".to_string()),
                }),
                ..FweNodeStatus::default()
            }),
        };

        ClusterMetricsSnapshot {
            models: vec![model],
            servings: vec![serving],
            placements: vec![placement],
            nodes: vec![node],
        }
    }

    #[test]
    fn serving_metrics_cover_canary_result_phase_router_and_soak_gauges()
    -> Result<(), Box<dyn std::error::Error>> {
        use fwe_operator_api::{
            BackendRolloutState, CanaryResult, ComputeKind, ComputeSpec, ServingBackendSpec,
            ServingCanarySpec, ServingCanaryStatus, ServingPhase, ServingSlotsSpec,
        };

        let now: Timestamp = "2026-12-19T00:00:00Z".parse()?;
        let backend = |name: &str| {
            ServingBackendSpec {
            name: name.to_string(),
            node: "node-a".to_string(),
            model: "model-q4".to_string(),
            mmproj: None,
            alias: None,
            image: "ghcr.io/xerootg/fwe-engine@sha256:1111111111111111111111111111111111111111111111111111111111111111".to_string(),
            compute: ComputeSpec { kind: ComputeKind::Cpu, arch: None },
            threads: None,
            slots: ServingSlotsSpec { count: 2, ctx_per_slot: Some(8192), per_slot_ctx: Vec::new(), reserve: 1 },
            bank: None,
            prompt_cache_ram_mib: None,
            prompt_cache_disk: None,
            expert_placement: None,
            remote_tier: None,
            router: None,
            resources: fwe_operator_api::ServingResourcesSpec {
                cpu: "4".to_string(),
                memory: "8Gi".to_string(),
                gpu: None,
            },
            runtime_class_name: None,
            tolerations: None,
            pod_labels: BTreeMap::new(),
            termination_grace_period_seconds: 300,
            canary: ServingCanarySpec {
                order_id: "ieee-lane32@v1".to_string(),
                golds: "golds".to_string(),
                soak_hours: 2,
            },
        }
        };
        let backend_status = |name: &str,
                              state: BackendRolloutState,
                              canary: Option<ServingCanaryStatus>,
                              in_router: bool,
                              soak_started_at: Option<String>| {
            ServingBackendStatus {
                name: name.to_string(),
                deployment: format!("fwe-primary-serving-{name}"),
                state,
                ready: true,
                canary,
                soak_started_at,
                in_router,
                last_applied_phase: Some(ServingPhase::Canary),
                canary_spec_digest: None,
                last_canary_job_uid: None,
                soak_baseline_restarts: None,
                soak_baseline_router_5xx: None,
                failure_reason: None,
            }
        };

        let serving = FweServing {
            metadata: ObjectMeta {
                name: Some("primary-serving".to_string()),
                namespace: Some("inference".to_string()),
                ..ObjectMeta::default()
            },
            spec: fwe_operator_api::FweServingSpec {
                phase: ServingPhase::Canary,
                auto_promote: true,
                router: Some(ServingRouterSpec {
                    config_map: "inference-router".to_string(),
                    deployment: None,
                    backend_order: vec![
                        "backend-a".to_string(),
                        "backend-b".to_string(),
                        "backend-c".to_string(),
                    ],
                }),
                clients: None,
                backends: vec![
                    backend("backend-a"),
                    backend("backend-b"),
                    backend("backend-c"),
                ],
            },
            status: Some(FweServingStatus {
                observed_generation: Some(1),
                backends: vec![
                    backend_status(
                        "backend-a",
                        BackendRolloutState::Serving,
                        Some(ServingCanaryStatus {
                            result: CanaryResult::Pass,
                            order_id: Some("ieee-lane32@v1".to_string()),
                            digests_checked: 24,
                            at: None,
                            report: None,
                        }),
                        true,
                        None,
                    ),
                    backend_status(
                        "backend-b",
                        BackendRolloutState::Failed,
                        Some(ServingCanaryStatus {
                            result: CanaryResult::Fail,
                            order_id: Some("other@v2".to_string()),
                            digests_checked: 0,
                            at: None,
                            report: None,
                        }),
                        false,
                        None,
                    ),
                    backend_status(
                        "backend-c",
                        BackendRolloutState::Soaking,
                        None,
                        true,
                        Some("2026-12-18T23:30:00Z".to_string()),
                    ),
                ],
                conditions: Vec::new(),
            }),
        };

        let metrics = OperatorMetrics::new();
        metrics.set_snapshot(ClusterMetricsSnapshot {
            servings: vec![serving],
            ..ClusterMetricsSnapshot::default()
        });
        let body = metrics.render_prometheus_at(now);

        // Canary result gauges: 1 = pass, 0 = fail, -1 = not run.
        assert!(body.contains(r#"fwe_serving_canary_result{namespace="inference",serving="primary-serving",backend="backend-a"} 1"#));
        assert!(body.contains(r#"fwe_serving_canary_result{namespace="inference",serving="primary-serving",backend="backend-b"} 0"#));
        assert!(body.contains(r#"fwe_serving_canary_result{namespace="inference",serving="primary-serving",backend="backend-c"} -1"#));
        // Digest counts track the recorded verdicts.
        assert!(body.contains(r#"fwe_serving_canary_digests_checked{namespace="inference",serving="primary-serving",backend="backend-a"} 24"#));
        assert!(body.contains(r#"fwe_serving_canary_digests_checked{namespace="inference",serving="primary-serving",backend="backend-b"} 0"#));
        // Router membership gauges.
        assert!(body.contains(r#"fwe_serving_in_router{namespace="inference",serving="primary-serving",backend="backend-a"} 1"#));
        assert!(body.contains(r#"fwe_serving_in_router{namespace="inference",serving="primary-serving",backend="backend-b"} 0"#));
        // One-hot phase gauges for each state.
        assert!(body.contains(r#"fwe_serving_phase{namespace="inference",serving="primary-serving",backend="backend-a",model="model-q4",node="node-a",phase="Serving"} 1"#));
        assert!(body.contains(r#"fwe_serving_phase{namespace="inference",serving="primary-serving",backend="backend-b",model="model-q4",node="node-a",phase="Failed"} 1"#));
        assert!(body.contains(r#"fwe_serving_phase{namespace="inference",serving="primary-serving",backend="backend-c",model="model-q4",node="node-a",phase="Soaking"} 1"#));
        // Soak remaining seconds: backend-c started 1800s before `now` with a 2h soak.
        assert!(body.contains(r#"fwe_serving_soak_remaining_seconds{namespace="inference",serving="primary-serving",backend="backend-c"} 5400"#));
        Ok(())
    }

    #[test]
    fn metrics_exposition_emits_every_registered_metric_name_and_expected_values()
    -> Result<(), Box<dyn std::error::Error>> {
        let now: Timestamp = "2026-12-19T00:00:00Z".parse()?;
        let metrics = OperatorMetrics::new();
        metrics.set_snapshot(sample_snapshot());

        let verify_job = Job {
            status: Some(JobStatus {
                start_time: Some(Time("2026-12-18T23:58:00Z".parse()?)),
                completion_time: Some(Time("2026-12-18T23:59:12Z".parse()?)),
                ..JobStatus::default()
            }),
            ..Job::default()
        };
        assert_eq!(
            metrics.observe_verify_job_duration("inference", "model-q4", "node-a", &verify_job),
            Some(72.0)
        );
        assert_eq!(
            metrics.observe_verify_job_duration("", "model-q4", "node-a", &verify_job),
            None
        );
        assert_eq!(
            metrics.observe_verify_job_duration("inference", "", "node-a", &verify_job),
            None
        );
        assert_eq!(
            metrics.observe_verify_job_duration("inference", "model-q4", "", &verify_job),
            None
        );
        metrics.observe_reconcile(ControllerKind::FweModel, Duration::from_millis(40), true);
        metrics.observe_reconcile_result::<(), &str>(
            ControllerKind::FweServing,
            Duration::from_millis(320),
            &Err("canary mismatch"),
        );

        let body = metrics.render_prometheus_at(now);

        for metric_name in ALL_OPERATOR_METRIC_NAMES {
            assert!(
                body.contains(&format!("# HELP {metric_name} ")),
                "missing # HELP header for `{metric_name}`"
            );
            assert!(
                body.contains(&format!("# TYPE {metric_name} ")),
                "missing # TYPE header for `{metric_name}`"
            );
        }
        // The exported families are exactly the registered list: no unlisted extra family.
        let exported_families: BTreeSet<&str> = body
            .lines()
            .filter_map(|line| line.strip_prefix("# TYPE "))
            .filter_map(|rest| rest.split(' ').next())
            .collect();
        let registered_families: BTreeSet<&str> = ALL_OPERATOR_METRIC_NAMES.into_iter().collect();
        assert_eq!(exported_families, registered_families);

        for expected_line in [
            r#"fwe_model_verified{namespace="inference",model="model-q4",node="node-a"} 1"#,
            r#"fwe_model_verified{namespace="inference",model="model-q4",node="node-b"} 0"#,
            r#"fwe_model_verify_seconds{namespace="inference",model="model-q4",node="node-a"} 72"#,
            r#"fwe_model_file_age_seconds{namespace="inference",model="model-q4",node="node-a",file="model-00001.gguf"} 3600"#,
            r#"fwe_model_file_age_seconds{namespace="inference",model="model-q4",node="node-a",file="experts-q4.k3sn"} 1800"#,
            r#"fwe_model_file_mtime_timestamp_seconds{namespace="inference",model="model-q4",node="node-a",file="model-00001.gguf"} 1797634800"#,
            r#"fwe_model_file_mtime_timestamp_seconds{namespace="inference",model="model-q4",node="node-a",file="experts-q4.k3sn"} 1797636600"#,
            r#"fwe_serving_phase{namespace="inference",serving="primary-serving",backend="backend-a",model="model-q4",node="node-a",phase="Soaking"} 1"#,
            r#"fwe_serving_phase{namespace="inference",serving="primary-serving",backend="backend-a",model="model-q4",node="node-a",phase="Serving"} 0"#,
            r#"fwe_serving_canary_result{namespace="inference",serving="primary-serving",backend="backend-a"} 1"#,
            r#"fwe_serving_canary_digests_checked{namespace="inference",serving="primary-serving",backend="backend-a"} 32"#,
            r#"fwe_serving_in_router{namespace="inference",serving="primary-serving",backend="backend-a"} 1"#,
            r#"fwe_serving_soak_remaining_seconds{namespace="inference",serving="primary-serving",backend="backend-a"} 79200"#,
            r#"fwe_placement_coverage_ratio{namespace="inference",placement="experts-plan",target="bank"} 0.55"#,
            r#"fwe_placement_coverage_ratio{namespace="inference",placement="experts-plan",target="box:box-a"} 0.35"#,
            r#"fwe_placement_coverage_ratio{namespace="inference",placement="experts-plan",target="nvme"} 0.1"#,
            r#"fwe_placement_coverage_ratio{namespace="inference",placement="experts-plan",target="nvme_if_box_down:box-a"} 0.45"#,
            r#"fwe_placement_set_bytes{namespace="inference",placement="experts-plan",box="box-a"} 536870912"#,
            r#"fwe_placement_served_matches_plan{namespace="inference",placement="experts-plan",box="box-a"} 1"#,
            r#"fwe_node_memory_bytes{node="node-a",kind="system"} 137438953472"#,
            r#"fwe_node_memory_bytes{node="node-a",kind="vram"} 51539607552"#,
            r#"fwe_node_memory_bytes{node="node-a",kind="gtt"} 85899345920"#,
            r#"fwe_node_bandwidth_bytes_per_second{node="node-a",device="gpu"} 241500000000"#,
            r#"fwe_node_bandwidth_bytes_per_second{node="node-a",device="cpu"} 118200000000"#,
            r#"fwe_node_page_size_bytes{node="node-a"} 4096"#,
            r#"fwe_reconcile_total{controller="fwemodel",result="ok"} 1"#,
            r#"fwe_reconcile_total{controller="fweserving",result="error"} 1"#,
            r#"fwe_reconcile_seconds_bucket{controller="fwemodel",le="0.05"} 1"#,
            r#"fwe_reconcile_seconds_bucket{controller="fweserving",le="+Inf"} 1"#,
            r#"fwe_reconcile_seconds_count{controller="fwemodel"} 1"#,
            r#"fwe_reconcile_errors_total{controller="fweserving"} 1"#,
        ] {
            assert!(
                body.lines().any(|line| line == expected_line),
                "expected exact metric sample `{expected_line}` in:\n{body}"
            );
        }

        // Verify routerless FweServing omits fwe_serving_in_router while keeping phase/canary gauges,
        // and verify per-node pruning of fwe_model_verify_seconds when a root node is removed.
        metrics.record_model_verify_seconds("inference", "model-q4", "node-b", 45.0);
        assert!(metrics.render_prometheus_at(now).contains(
            r#"fwe_model_verify_seconds{namespace="inference",model="model-q4",node="node-b"} 45"#
        ));
        let mut routerless_snap = sample_snapshot();
        routerless_snap.models[0]
            .spec
            .roots
            .retain(|r| r.node != "node-b");
        routerless_snap.servings[0].spec.router = None;
        if let Some(st) = routerless_snap.servings[0].status.as_mut() {
            st.backends[0].state = BackendRolloutState::Serving;
            st.backends[0].in_router = false;
        }
        metrics.set_snapshot(routerless_snap);
        let routerless_body = metrics.render_prometheus_at(now);
        assert!(
            !routerless_body
                .lines()
                .any(|l| l.starts_with("fwe_serving_in_router{")),
            "routerless FweServing must omit fwe_serving_in_router samples:\n{routerless_body}"
        );
        assert!(
            !routerless_body.contains(
                r#"fwe_model_verify_seconds{namespace="inference",model="model-q4",node="node-b"}"#
            ),
            "removed root node-b must prune its fwe_model_verify_seconds series:\n{routerless_body}"
        );
        assert!(routerless_body.contains(
            r#"fwe_model_verify_seconds{namespace="inference",model="model-q4",node="node-a"} 72"#
        ));

        // Duplicate backend names in an unvalidated spec snapshot must keep fwe_serving_phase strictly one-hot.
        let mut dup_backend_snap = sample_snapshot();
        let mut dup_b = dup_backend_snap.servings[0].spec.backends[0].clone();
        dup_b.node = "node-b".to_string();
        dup_backend_snap.servings[0].spec.backends.push(dup_b);
        metrics.set_snapshot(dup_backend_snap);
        let dup_body = metrics.render_prometheus_at(now);
        assert_eq!(
            dup_body
                .lines()
                .filter(|l| l.starts_with("fwe_serving_phase{") && l.ends_with("} 1"))
                .count(),
            1,
            "duplicate backend names must not emit two active phase=1 series:\n{dup_body}"
        );

        // Verify label escaping and pruning of deleted FweModel verify durations.
        metrics.record_model_verify_seconds("inference", "temp\"model\n\\x", "node-a", 12.5);
        let escaped_body = metrics.render_prometheus_at(now);
        assert!(escaped_body.contains(r#"model="temp\"model\n\\x""#));
        metrics.set_snapshot(ClusterMetricsSnapshot::default());
        let cleared_body = metrics.render_prometheus_at(now);
        assert!(!cleared_body.contains("temp\\\"model"));

        Ok(())
    }

    #[tokio::test]
    async fn admin_http_server_serves_healthz_readyz_metrics_and_method_guards()
    -> Result<(), Box<dyn std::error::Error>> {
        let metrics = Arc::new(OperatorMetrics::new());
        metrics.set_snapshot(sample_snapshot());
        let readiness = Arc::new(ReadinessState::unready("waiting for CRD discovery"));

        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let server =
            ObservabilityServer::bind(bind_addr, Arc::clone(&metrics), Arc::clone(&readiness))
                .await?;
        let addr = server.local_addr();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let handle = server.spawn(shutdown_rx);

        async fn send_raw(addr: SocketAddr, req: &[u8]) -> Result<String, std::io::Error> {
            let mut stream = TcpStream::connect(addr).await?;
            stream.write_all(req).await?;
            let mut resp = Vec::new();
            stream.read_to_end(&mut resp).await?;
            Ok(String::from_utf8_lossy(&resp).into_owned())
        }

        // /healthz returns 200 OK while /readyz returns 503 with specific reason before ready.
        let health_resp =
            send_raw(addr, b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(health_resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(health_resp.ends_with("\r\nok\n"));

        let unready_resp = send_raw(
            addr,
            b"GET /readyz?verbose=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        )
        .await?;
        assert!(unready_resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
        assert!(unready_resp.ends_with("not ready: waiting for CRD discovery\n"));

        // Flip readiness to ready -> /readyz returns 200 OK, HEAD omits body bytes.
        readiness.set_ready();
        let ready_resp = send_raw(addr, b"GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(ready_resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(ready_resp.ends_with("\r\nready\n"));

        let head_resp = send_raw(addr, b"HEAD /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(head_resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(head_resp.contains("Content-Length: 6\r\n"));
        assert!(head_resp.ends_with("\r\n\r\n"));

        // /metrics returns 200 OK with Prometheus 0.0.4 Content-Type and all 18 metric families.
        let metrics_resp =
            send_raw(addr, b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(metrics_resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(metrics_resp.contains(&format!("Content-Type: {METRICS_CONTENT_TYPE}\r\n")));
        for metric_name in ALL_OPERATOR_METRIC_NAMES {
            assert!(metrics_resp.contains(&format!("# TYPE {metric_name} ")));
        }

        // Non-GET/HEAD -> 405, unknown path -> 404, malformed -> 400, shutting down -> 503 on /healthz.
        let post_resp =
            send_raw(addr, b"POST /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(post_resp.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"));
        assert!(post_resp.contains("Allow: GET, HEAD\r\n"));

        let not_found = send_raw(addr, b"GET /unknown HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(not_found.starts_with("HTTP/1.1 404 Not Found\r\n"));

        let bad_req = send_raw(addr, b"GARBAGE\r\n\r\n").await?;
        assert!(bad_req.starts_with("HTTP/1.1 400 Bad Request\r\n"));

        readiness.set_alive(false);
        let dead_resp = send_raw(addr, b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(dead_resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));

        let now: Timestamp = "2026-12-19T00:00:00Z".parse()?;
        let dead_ready = handle_observability_request("GET", "/readyz", &metrics, &readiness, now);
        assert_eq!(dead_ready.status_code, 503);

        shutdown_tx.send(true)?;
        handle.await??;
        Ok(())
    }

    #[test]
    fn golden_servicemonitor_matches_committed_yaml_and_validates_inputs()
    -> Result<(), Box<dyn std::error::Error>> {
        let cfg = ServiceMonitorConfig::default();
        let rendered = render_service_monitor_yaml(&cfg)?;
        assert_eq!(rendered, GOLDEN_SERVICEMONITOR_YAML);

        let parsed: ServiceMonitorManifest = serde_saphyr::from_str(&rendered)?;
        assert_eq!(parsed, build_service_monitor(&cfg)?);

        // The in-module Default construction equals the parsed DEFAULT_* constants.
        assert_eq!(
            cfg.namespace,
            DEFAULT_OPERATOR_NAMESPACE.parse::<Dns1123Label>()?
        );
        assert_eq!(
            cfg.port_name,
            DEFAULT_ADMIN_PORT_NAME.parse::<IanaPortName>()?
        );
        assert_eq!(
            cfg.interval,
            DEFAULT_SCRAPE_INTERVAL.parse::<ScrapeDuration>()?
        );
        assert_eq!(
            cfg.scrape_timeout,
            DEFAULT_SCRAPE_TIMEOUT.parse::<ScrapeDuration>()?
        );
        assert_eq!(
            cfg.name,
            DEFAULT_SERVICE_MONITOR_NAME.parse::<Dns1123Subdomain>()?
        );
        assert_eq!(cfg.path, "/metrics".parse::<MetricsPath>()?);
        for (k, v) in &cfg.selector_labels {
            assert_eq!(*k, k.as_str().parse::<LabelKey>()?);
            assert_eq!(*v, v.as_str().parse::<LabelValue>()?);
        }

        // Compound Prometheus durations are accepted and compared numerically.
        let mut compound_ok = cfg.clone();
        compound_ok.interval = "1m30s".parse()?;
        compound_ok.scrape_timeout = "45s".parse()?;
        assert_eq!(compound_ok.interval.millis(), 90_000);
        assert!(build_service_monitor(&compound_ok).is_ok());

        let mut compound_exceeds = cfg.clone();
        compound_exceeds.interval = "1m10s".parse()?;
        compound_exceeds.scrape_timeout = "1m30s".parse()?;
        assert!(build_service_monitor(&compound_exceeds).is_err());

        let mut timeout_exceeds = cfg.clone();
        timeout_exceeds.interval = "10s".parse()?;
        timeout_exceeds.scrape_timeout = "30s".parse()?;
        assert!(build_service_monitor(&timeout_exceeds).is_err());

        let mut empty_sel = cfg.clone();
        empty_sel.selector_labels.clear();
        assert!(build_service_monitor(&empty_sel).is_err());

        // Invalid single-field values never become typed values.
        assert_eq!(
            "2m".parse::<ScrapeDuration>()?.millis(),
            MAX_SCRAPE_DURATION_MS
        );
        for bad_dur in [
            "", "0s", "0m0s", "30s1m", "15s15s", "30", "1.5s", "2m1s", "10m", "1h",
        ] {
            assert!(
                bad_dur.parse::<ScrapeDuration>().is_err(),
                "expected invalid duration `{bad_dur}` to be rejected"
            );
        }
        // Numeric port numbers, `--`, and over-long names are rejected as IANA port names.
        for bad_port in ["9090", "admin--http", "admin-metrics-http"] {
            assert!(
                bad_port.parse::<IanaPortName>().is_err(),
                "expected invalid IANA port name `{bad_port}` to be rejected"
            );
        }
        assert!("Bad_Namespace".parse::<Dns1123Label>().is_err());
        assert!("bad..name".parse::<Dns1123Subdomain>().is_err());
        assert!("metrics".parse::<MetricsPath>().is_err());
        assert!("/me trics".parse::<MetricsPath>().is_err());
        assert!("invalid//key".parse::<LabelKey>().is_err());
        assert!("-bad".parse::<LabelValue>().is_err());
        assert!("".parse::<LabelValue>().is_ok());

        // Deserialization goes through the same parsers: a manifest with a numeric port fails.
        let bad_manifest = rendered.replace("port: admin", "port: '9090'");
        assert_ne!(bad_manifest, rendered);
        assert!(serde_saphyr::from_str::<ServiceMonitorManifest>(&bad_manifest).is_err());

        Ok(())
    }

    #[derive(Debug, Deserialize)]
    struct RuleFileDoc {
        groups: Vec<RuleGroupDoc>,
    }

    #[derive(Debug, Deserialize)]
    struct RuleGroupDoc {
        name: String,
        rules: Vec<AlertRuleDoc>,
    }

    #[derive(Debug, Deserialize)]
    struct AlertRuleDoc {
        alert: String,
        expr: String,
    }

    #[test]
    fn committed_alert_rules_reference_only_registered_operator_metrics()
    -> Result<(), Box<dyn std::error::Error>> {
        let doc: RuleFileDoc = serde_saphyr::from_str(ALERT_RULES_YAML)?;
        assert_eq!(doc.groups.len(), 1);
        assert_eq!(doc.groups[0].name, "fwe-operator.rules");

        let alert_names: BTreeSet<&str> = doc.groups[0]
            .rules
            .iter()
            .map(|r| r.alert.as_str())
            .collect();
        for required_alert in [
            "FweServingCanaryFailed",
            "FweServingBackendLeftRouter",
            "FwePlacementServedSetMismatch",
            "FweModelFileMtimeChangedWhileServing",
            "FweModelUnverifiedWhileServing",
            "FweOperatorReconcileErrors",
        ] {
            assert!(
                alert_names.contains(required_alert),
                "missing required alert `{required_alert}` in deploy/monitoring/alert-rules.yaml"
            );
        }

        let mut valid_tokens: BTreeSet<String> = ALL_OPERATOR_METRIC_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        for suffix in ["_bucket", "_sum", "_count"] {
            valid_tokens.insert(format!("fwe_reconcile_seconds{suffix}"));
        }

        let mut referenced_fwe_metrics = BTreeSet::new();
        for rule in &doc.groups[0].rules {
            for token in rule
                .expr
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            {
                if token.starts_with("fwe_") {
                    assert!(
                        valid_tokens.contains(token),
                        "alert `{}` references unregistered metric `{token}`",
                        rule.alert
                    );
                    referenced_fwe_metrics.insert(token.to_string());
                }
            }
        }
        assert!(!referenced_fwe_metrics.is_empty());

        // Tie the rules' label names to the exporter's (see `check_rule_labels`).
        let metrics = OperatorMetrics::new();
        metrics.set_snapshot(sample_snapshot());
        let exported = exposition_label_names(&metrics.render_prometheus_at(Timestamp::now()));
        for metric in &referenced_fwe_metrics {
            assert!(
                exported.contains_key(metric),
                "sample exposition has no `{metric}` sample to check labels against"
            );
        }
        for rule in &doc.groups[0].rules {
            check_rule_labels(&rule.expr, &exported)
                .map_err(|why| format!("alert `{}`: {why}", rule.alert))?;
        }

        // The checker rejects the shapes it cannot vouch for, so it never passes vacuously.
        for (probe, expected) in [
            (
                "sum(increase(fwe_reconcile_errors_total[10m])) by (controller) > 0",
                "postfix",
            ),
            ("fwe_placement_served_matches_plan == 0", "outside"),
            (
                "max without (instance) (fwe_serving_in_router == 0) unless ignoring(pod) fwe_serving_phase",
                "forbidden",
            ),
            (
                "max by (namespace, placement, target_box) (fwe_placement_served_matches_plan == 0)",
                "does not carry",
            ),
            (
                "max by (namespace, serving, backend) (fwe_serving_phase{stage=\"Parked\"}) == 1",
                "does not carry",
            ),
            (
                "max by (namespace, model, node) (fwe_model_verified == 0) and on(namespace, model, node, file) max by (namespace, model, node) (fwe_serving_phase) == 1",
                "not kept",
            ),
            (
                "max by (namespace, serving, backend) (fwe_serving_in_router == 0) unless max by (namespace, serving, backend) (fwe_serving_phase) == 1",
                "directly",
            ),
        ] {
            match check_rule_labels(probe, &exported) {
                Ok(()) => return Err(format!("label check accepted `{probe}`").into()),
                Err(why) => assert!(why.contains(expected), "`{probe}` failed for `{why}`"),
            }
        }
        Ok(())
    }

    /// Checks one alert expression against the exporter's label sets. It accepts only the shapes
    /// the committed rules use and fails on anything it cannot vouch for:
    /// - every `fwe_*` selector sits inside a prefix `by (labels) (body)` aggregation, and every
    ///   `by` label exists on each `fwe_*` metric in its body (so no rule keeps per-pod series);
    /// - every `{label=...}` matcher exists on its metric;
    /// - every `on (labels)` list is kept by every aggregation in the rule;
    /// - every binary join (`and`, `unless`, `or`) carries its `on (...)` directly (implicit
    ///   all-label matching would make a mask silently dead, and is not vouched for);
    /// - no postfix `by`, `without`, `ignoring`, `group_left`, `group_right`, `pod` or
    ///   `instance` (scrape-target labels must never matter to a rule).
    fn check_rule_labels(
        expr: &str,
        exported: &BTreeMap<String, BTreeSet<String>>,
    ) -> Result<(), String> {
        let identifiers: Vec<&str> = expr
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .collect();
        for forbidden in [
            "without",
            "ignoring",
            "group_left",
            "group_right",
            "pod",
            "instance",
        ] {
            if identifiers.contains(&forbidden) {
                return Err(format!("forbidden token `{forbidden}`"));
            }
        }
        for keyword in ["and", "unless", "or"] {
            for idx in keyword_offsets(expr, keyword) {
                let rest = expr[idx + keyword.len()..].trim_start();
                let carries_on = rest.starts_with("on") && rest[2..].trim_start().starts_with('(');
                if !carries_on {
                    return Err(format!(
                        "a `{keyword}` join without a directly following `on (...)` list"
                    ));
                }
            }
        }
        let by_lists = by_clauses(expr);
        if keyword_paren_offsets(expr, "by").len() != by_lists.len() {
            return Err("a postfix `by` (no aggregated body follows its label list)".to_string());
        }
        let in_bodies: usize = by_lists.iter().map(|(_, body)| fwe_token_count(body)).sum();
        if by_lists.is_empty() || in_bodies != fwe_token_count(expr) {
            return Err("an fwe_* selector outside every `by (...)` aggregation".to_string());
        }
        for (by_labels, body) in &by_lists {
            for metric in fwe_metric_tokens(body) {
                let have = exported
                    .get(&metric)
                    .ok_or_else(|| format!("`{metric}` is not exported"))?;
                if let Some(label) = by_labels.iter().find(|l| !have.contains(*l)) {
                    return Err(format!(
                        "aggregates `{metric}` by `{label}`, which it does not carry"
                    ));
                }
            }
        }
        for (metric, labels) in matcher_labels(expr) {
            let have = exported
                .get(&metric)
                .ok_or_else(|| format!("`{metric}` is not exported"))?;
            if let Some(label) = labels.iter().find(|l| !have.contains(*l)) {
                return Err(format!(
                    "matches `{metric}` on `{label}`, which it does not carry"
                ));
            }
        }
        for on_labels in on_clauses(expr) {
            if let Some((by_labels, _)) = by_lists
                .iter()
                .find(|(by_labels, _)| on_labels.is_empty() || !on_labels.is_subset(by_labels))
            {
                return Err(format!(
                    "joins on {on_labels:?}, not kept by the aggregation by {by_labels:?}"
                ));
            }
        }
        Ok(())
    }

    fn fwe_token_count(expr: &str) -> usize {
        expr.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|t| t.starts_with("fwe_"))
            .count()
    }

    /// Label names per metric name over every sample line of a Prometheus text exposition.
    fn exposition_label_names(body: &str) -> BTreeMap<String, BTreeSet<String>> {
        let mut out: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for line in body
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            let name_end = line.find(['{', ' ']).unwrap_or(line.len());
            let labels = out.entry(line[..name_end].to_string()).or_default();
            let Some(mut rest) = line[name_end..].strip_prefix('{') else {
                continue;
            };
            while let Some(eq) = rest.find("=\"") {
                labels.insert(rest[..eq].to_string());
                let mut escaped = false;
                let mut value_end = None;
                for (idx, c) in rest[eq + 2..].char_indices() {
                    match (escaped, c) {
                        (true, _) => escaped = false,
                        (false, '\\') => escaped = true,
                        (false, '"') => {
                            value_end = Some(eq + 2 + idx + 1);
                            break;
                        }
                        (false, _) => {}
                    }
                }
                let Some(value_end) = value_end else { break };
                rest = rest[value_end..].trim_start_matches(',');
            }
        }
        out
    }

    /// Distinct `fwe_*` identifiers in a PromQL fragment.
    fn fwe_metric_tokens(expr: &str) -> BTreeSet<String> {
        expr.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|t| t.starts_with("fwe_"))
            .map(str::to_string)
            .collect()
    }

    /// Byte offsets of every standalone `keyword` token (not part of a longer identifier).
    fn keyword_offsets(expr: &str, keyword: &str) -> Vec<usize> {
        expr.match_indices(keyword)
            .filter(|(idx, _)| {
                let before_ok = expr[..*idx]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
                let after = &expr[*idx + keyword.len()..];
                let after_ok = after
                    .chars()
                    .next()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
                before_ok && after_ok
            })
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Byte offsets just past each standalone `keyword` that is followed by `(`.
    fn keyword_paren_offsets(expr: &str, keyword: &str) -> Vec<usize> {
        expr.match_indices(keyword)
            .filter(|(idx, _)| {
                expr[..*idx]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
            })
            .map(|(idx, _)| idx + keyword.len())
            .filter(|after| expr[*after..].trim_start().starts_with('('))
            .collect()
    }

    /// The text inside the parenthesised group `s` starts with (after whitespace), and the rest.
    fn paren_group(s: &str) -> Option<(&str, &str)> {
        let s = s.trim_start().strip_prefix('(')?;
        let mut depth = 1_usize;
        for (idx, c) in s.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((&s[..idx], &s[idx + 1..]));
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn label_list(list: &str) -> BTreeSet<String> {
        list.split(',')
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// `(labels, aggregated body)` for every `by (labels) (body)` in a PromQL expression.
    fn by_clauses(expr: &str) -> Vec<(BTreeSet<String>, String)> {
        keyword_paren_offsets(expr, "by")
            .into_iter()
            .filter_map(|after| {
                let (list, rest) = paren_group(&expr[after..])?;
                let (body, _) = paren_group(rest)?;
                Some((label_list(list), body.to_string()))
            })
            .collect()
    }

    /// Label lists of every `on (labels)` vector match in a PromQL expression.
    fn on_clauses(expr: &str) -> Vec<BTreeSet<String>> {
        keyword_paren_offsets(expr, "on")
            .into_iter()
            .filter_map(|after| paren_group(&expr[after..]).map(|(list, _)| label_list(list)))
            .collect()
    }

    /// `(metric, matcher label names)` for every `fwe_metric{...}` selector in an expression.
    fn matcher_labels(expr: &str) -> Vec<(String, BTreeSet<String>)> {
        let mut out = Vec::new();
        for (idx, _) in expr.match_indices("fwe_") {
            let name_len = expr[idx..]
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(expr.len() - idx);
            let Some(matchers) = expr[idx + name_len..].strip_prefix('{') else {
                continue;
            };
            let Some(close) = matchers.find('}') else {
                continue;
            };
            let labels = matchers[..close]
                .split(',')
                .filter_map(|m| m.split(['=', '!']).next())
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect();
            out.push((expr[idx..idx + name_len].to_string(), labels));
        }
        out
    }
}
