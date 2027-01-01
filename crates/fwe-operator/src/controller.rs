//! Live reconciliation coordinator: one periodic pass over all four controllers, the admin
//! HTTP server lifecycle, and readiness gating on the first successful snapshot.

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use fwe_operator_api::{
    BackendRolloutState, FweExpertPlacement, FweModel, FweNode, FweServing, ServingPhase,
};
use jiff::Timestamp;
use k8s_openapi::NamespaceResourceScope;
use kube::api::{Api, ListParams};
use kube::{Client, ResourceExt};
use tokio::sync::watch;

use crate::OperatorError;
use crate::model::{ModelReconcileConfig, reconcile_fwemodel};
use crate::node::{NodeReconcileConfig, reconcile_fwenode, sync_cluster_nodes};
use crate::observability::{
    ClusterMetricsSnapshot, ControllerKind, DEFAULT_OPERATOR_NAMESPACE, Dns1123Label,
    ObservabilityServer, OperatorMetrics, ReadinessState,
};
use crate::placement::reconcile_fweexpertplacement;
use crate::serving::{ServingReconcileConfig, reconcile_fweserving};

/// Default `/metrics`, `/healthz`, and `/readyz` admin listener address.
pub const DEFAULT_ADMIN_LISTEN: &str = "0.0.0.0:9090";

/// Default seconds between reconciliation passes.
pub const DEFAULT_RECONCILE_INTERVAL_SECS: u64 = 15;

/// Default container image for model verification Jobs and node probe Jobs.
pub const DEFAULT_OPERATOR_IMAGE: &str = "ghcr.io/xerootg/fwe-engine:latest";

/// Default `activeDeadlineSeconds` for exactness canary Jobs.
pub const DEFAULT_RUN_CANARY_ACTIVE_DEADLINE_SECS: i64 = 1800;

/// Smallest accepted `reconcile_interval`; anything tighter only burns API-server quota.
const MIN_RECONCILE_INTERVAL: Duration = Duration::from_millis(100);

/// Configuration for the live `fwe-operator run` controller loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperatorRunConfig {
    /// Admin HTTP listener address serving `/metrics`, `/healthz`, and `/readyz`.
    pub admin_listen: SocketAddr,
    /// Optional single namespace to watch; `None` watches all namespaces.
    pub namespace: Option<String>,
    /// Wall-clock interval between reconciliation passes.
    pub reconcile_interval: Duration,
    /// Container image providing `fwe inspect-gguf` / `fwe verify-store` for model verification Jobs.
    pub verify_image: String,
    /// Container image providing `fwe probe-node` for node probe Jobs.
    pub probe_image: String,
    /// Namespace in which node probe Jobs are created.
    pub probe_namespace: String,
    /// Optional dedicated canary container image; defaults to each backend's `image`.
    pub canary_image: Option<String>,
    /// Maximum runtime (`activeDeadlineSeconds`) for canary Jobs; `<= 0` omits the deadline.
    pub canary_active_deadline_secs: i64,
    /// Whether model verification also runs on nodes without an active serving or placement need.
    pub verify_parked_models: bool,
}

impl Default for OperatorRunConfig {
    fn default() -> Self {
        Self {
            admin_listen: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 9090),
            namespace: None,
            reconcile_interval: Duration::from_secs(DEFAULT_RECONCILE_INTERVAL_SECS),
            verify_image: DEFAULT_OPERATOR_IMAGE.to_string(),
            probe_image: DEFAULT_OPERATOR_IMAGE.to_string(),
            probe_namespace: DEFAULT_OPERATOR_NAMESPACE.to_string(),
            canary_image: None,
            canary_active_deadline_secs: DEFAULT_RUN_CANARY_ACTIVE_DEADLINE_SECS,
            verify_parked_models: false,
        }
    }
}

impl OperatorRunConfig {
    /// Validates cross-field rules, rejecting unusable values before any Kubernetes connection.
    pub fn validate(&self) -> Result<(), OperatorError> {
        if self.reconcile_interval < MIN_RECONCILE_INTERVAL {
            return Err(OperatorError::Reconcile(format!(
                "reconcile interval {:?} must be at least {:?}",
                self.reconcile_interval, MIN_RECONCILE_INTERVAL
            )));
        }
        if self.verify_image.trim().is_empty() {
            return Err(OperatorError::Reconcile(
                "verify image must not be blank".to_string(),
            ));
        }
        if self.probe_image.trim().is_empty() {
            return Err(OperatorError::Reconcile(
                "probe image must not be blank".to_string(),
            ));
        }
        if let Some(image) = &self.canary_image
            && image.trim().is_empty()
        {
            return Err(OperatorError::Reconcile(
                "canary image must not be blank when set".to_string(),
            ));
        }
        if self.canary_active_deadline_secs < 0 {
            return Err(OperatorError::Reconcile(format!(
                "canary active deadline {} must not be negative",
                self.canary_active_deadline_secs
            )));
        }
        if let Err(err) = self.probe_namespace.parse::<Dns1123Label>() {
            return Err(OperatorError::Reconcile(format!(
                "invalid probe namespace `{}`: {err}",
                self.probe_namespace
            )));
        }
        if let Some(namespace) = &self.namespace
            && let Err(err) = namespace.clone().parse::<Dns1123Label>()
        {
            return Err(OperatorError::Reconcile(format!(
                "invalid watch namespace `{namespace}`: {err}"
            )));
        }
        Ok(())
    }
}

/// Counts and errors of one `run_reconcile_pass` execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReconcilePassSummary {
    /// Number of `FweNode` resources reconciled.
    pub nodes: usize,
    /// Number of `FweModel` resources reconciled.
    pub models: usize,
    /// Number of `FweExpertPlacement` resources reconciled.
    pub placements: usize,
    /// Number of `FweServing` resources reconciled.
    pub servings: usize,
    /// `(controller, resource_key, message)` for every sibling that failed without aborting the pass.
    pub errors: Vec<(ControllerKind, String, String)>,
}

/// Lists the watched scope of `K` sorted deterministically by `(namespace, name)`.
async fn list_sorted<K>(api: Api<K>) -> Result<Vec<K>, OperatorError>
where
    K: Clone + kube::Resource<DynamicType = ()>,
    K: serde::de::DeserializeOwned + std::fmt::Debug,
{
    let mut items = api.list(&ListParams::default()).await?.items;
    items.sort_by(|a, b| {
        (a.namespace().unwrap_or_default(), a.name_any())
            .cmp(&(b.namespace().unwrap_or_default(), b.name_any()))
    });
    Ok(items)
}

fn scoped_api<K>(client: &Client, namespace: Option<&str>) -> Api<K>
where
    K: Clone + kube::Resource<DynamicType = (), Scope = NamespaceResourceScope>,
{
    match namespace {
        Some(ns) => Api::namespaced(client.clone(), ns),
        None => Api::all(client.clone()),
    }
}

/// Outcome of scanning the watched custom resources for node references and activity.
struct WatchScan {
    referenced_nodes: BTreeSet<String>,
    active_serving_nodes: BTreeSet<String>,
    /// `(namespace, model)` -> nodes with an active serving need for that model.
    model_active_nodes: BTreeMap<(String, String), BTreeSet<String>>,
    /// `(namespace, model)` -> declared root nodes, for placement-driven verification warm-up.
    model_root_nodes: BTreeMap<(String, String), BTreeSet<String>>,
    /// `(namespace, model)` pairs a placement needs but that are not yet verified or routed.
    placement_pending_models: BTreeSet<(String, String)>,
}

fn scan_watch_scope(
    servings: &[FweServing],
    models: &[FweModel],
    placements: &[FweExpertPlacement],
) -> WatchScan {
    let mut scan = WatchScan {
        referenced_nodes: BTreeSet::new(),
        active_serving_nodes: BTreeSet::new(),
        model_active_nodes: BTreeMap::new(),
        model_root_nodes: BTreeMap::new(),
        placement_pending_models: BTreeSet::new(),
    };

    for model in models {
        let namespace = model.namespace().unwrap_or_default();
        let name = model.name_any();
        if namespace.is_empty() || name.is_empty() {
            continue;
        }
        let mut roots = BTreeSet::new();
        for root in &model.spec.roots {
            if !root.node.is_empty() {
                roots.insert(root.node.clone());
                scan.referenced_nodes.insert(root.node.clone());
            }
        }
        scan.model_root_nodes.insert((namespace, name), roots);
    }

    for serving in servings {
        let namespace = serving.namespace().unwrap_or_default();
        if namespace.is_empty() {
            continue;
        }
        let phase_active = serving.spec.phase != ServingPhase::Parked;
        let status_by_name: BTreeMap<&str, BackendRolloutState> = serving
            .status
            .iter()
            .flat_map(|st| st.backends.iter().map(|b| (b.name.as_str(), b.state)))
            .collect();
        for backend in &serving.spec.backends {
            if backend.node.is_empty() {
                continue;
            }
            scan.referenced_nodes.insert(backend.node.clone());
            let status_active = status_by_name
                .get(backend.name.as_str())
                .copied()
                .is_some_and(|state| {
                    matches!(
                        state,
                        BackendRolloutState::Loading
                            | BackendRolloutState::Canarying
                            | BackendRolloutState::Soaking
                            | BackendRolloutState::Serving
                    )
                });
            if phase_active || status_active {
                scan.active_serving_nodes.insert(backend.node.clone());
                if !backend.model.is_empty() {
                    scan.model_active_nodes
                        .entry((namespace.clone(), backend.model.clone()))
                        .or_default()
                        .insert(backend.node.clone());
                }
            }
        }
    }

    for placement in placements {
        let namespace = placement.namespace().unwrap_or_default();
        let model_name = placement.spec.model.clone();
        if namespace.is_empty() {
            continue;
        }
        for box_spec in &placement.spec.boxes {
            if let Some(node) = &box_spec.node
                && !node.is_empty()
            {
                scan.referenced_nodes.insert(node.clone());
            }
        }
        if model_name.is_empty() {
            continue;
        }
        let verified_or_routed = models.iter().any(|m| {
            m.namespace().as_deref() == Some(namespace.as_str())
                && m.name_any() == model_name
                && m.status.as_ref().is_some_and(|st| {
                    !st.routed_layers.is_empty() || st.nodes.iter().any(|node_st| node_st.verified)
                })
        });
        if !verified_or_routed {
            scan.placement_pending_models
                .insert((namespace, model_name));
        }
    }

    scan
}

/// Runs one full reconciliation pass across all four controllers and refreshes the metrics snapshot.
///
/// Top-level list failures propagate as `Err` (the API server or CRDs are unreachable), while
/// individual resource reconciliations are recorded as sibling errors and never abort the pass.
pub async fn run_reconcile_pass(
    client: &Client,
    config: &OperatorRunConfig,
    metrics: &OperatorMetrics,
    now: Timestamp,
) -> Result<ReconcilePassSummary, OperatorError> {
    config.validate()?;
    let mut summary = ReconcilePassSummary::default();

    let servings: Vec<FweServing> =
        list_sorted(scoped_api(client, config.namespace.as_deref())).await?;
    let models: Vec<FweModel> =
        list_sorted(scoped_api(client, config.namespace.as_deref())).await?;
    let placements: Vec<FweExpertPlacement> =
        list_sorted(scoped_api(client, config.namespace.as_deref())).await?;

    let scan = scan_watch_scope(&servings, &models, &placements);

    // 1. FweNode phase: cluster Node discovery, then one reconcile per FweNode.
    let sync_started = Instant::now();
    let sync_result = sync_cluster_nodes(client, &scan.referenced_nodes, now).await;
    metrics.observe_reconcile_result(
        ControllerKind::FweNode,
        sync_started.elapsed(),
        &sync_result,
    );
    match sync_result {
        Err(err) => summary.errors.push((
            ControllerKind::FweNode,
            "cluster/nodes".to_string(),
            err.to_string(),
        )),
        Ok(_) => {
            let node_cfg = NodeReconcileConfig::new(&config.probe_namespace, &config.probe_image);
            let fwenodes: Vec<FweNode> = list_sorted(Api::all(client.clone())).await?;
            for node in &fwenodes {
                let name = node.name_any();
                if name.is_empty() {
                    continue;
                }
                let started = Instant::now();
                let result = reconcile_fwenode(
                    client,
                    &node_cfg,
                    &name,
                    scan.active_serving_nodes.contains(&name),
                    now,
                )
                .await;
                metrics.observe_reconcile_result(
                    ControllerKind::FweNode,
                    started.elapsed(),
                    &result,
                );
                if let Err(err) = result {
                    summary
                        .errors
                        .push((ControllerKind::FweNode, name, err.to_string()));
                } else {
                    summary.nodes += 1;
                }
            }
        }
    }

    // 2. FweModel phase: parked deferral eligibility, verification Jobs, duration metrics.
    let mut eligible_nodes: BTreeMap<(String, String), BTreeSet<String>> = BTreeMap::new();
    if !config.verify_parked_models {
        for ((namespace, model), nodes) in &scan.model_active_nodes {
            eligible_nodes
                .entry((namespace.clone(), model.clone()))
                .or_default()
                .extend(nodes.iter().cloned());
        }
        for (namespace, model) in &scan.placement_pending_models {
            if let Some(roots) = scan
                .model_root_nodes
                .get(&(namespace.clone(), model.clone()))
            {
                eligible_nodes
                    .entry((namespace.clone(), model.clone()))
                    .or_default()
                    .extend(roots.iter().cloned());
            }
        }
    }
    let model_cfg_template = ModelReconcileConfig::new(&config.verify_image);
    for model in &models {
        let namespace = model.namespace().unwrap_or_default();
        let model_name = model.name_any();
        if namespace.is_empty() || model_name.is_empty() {
            continue;
        }
        let mut model_cfg = model_cfg_template.clone();
        if !config.verify_parked_models {
            model_cfg = model_cfg.with_eligible_nodes(
                eligible_nodes
                    .get(&(namespace.clone(), model_name.clone()))
                    .cloned()
                    .unwrap_or_default(),
            );
        }
        let started = Instant::now();
        let result =
            reconcile_fwemodel(client, &model_cfg, &namespace, &model_name, None, now).await;
        metrics.observe_reconcile_result(ControllerKind::FweModel, started.elapsed(), &result);
        match result {
            Ok(outcome) => {
                for (node, secs) in outcome.completed_durations {
                    metrics.record_model_verify_seconds(&namespace, &model_name, &node, secs);
                }
                summary.models += 1;
            }
            Err(err) => summary.errors.push((
                ControllerKind::FweModel,
                format!("{namespace}/{model_name}"),
                err.to_string(),
            )),
        }
    }

    // 3. FweExpertPlacement phase.
    for placement in &placements {
        let namespace = placement.namespace().unwrap_or_default();
        let placement_name = placement.name_any();
        if namespace.is_empty() || placement_name.is_empty() {
            continue;
        }
        let started = Instant::now();
        let result = reconcile_fweexpertplacement(client, &namespace, &placement_name, now).await;
        metrics.observe_reconcile_result(
            ControllerKind::FweExpertPlacement,
            started.elapsed(),
            &result,
        );
        match result {
            Ok(_) => summary.placements += 1,
            Err(err) => summary.errors.push((
                ControllerKind::FweExpertPlacement,
                format!("{namespace}/{placement_name}"),
                err.to_string(),
            )),
        }
    }

    // 4. FweServing phase: re-fetch each serving for a fresh `resourceVersion` before reconciling.
    let serving_cfg = ServingReconcileConfig {
        canary_image: config.canary_image.clone(),
        canary_active_deadline_secs: config.canary_active_deadline_secs,
        observed_router_5xx: BTreeMap::new(),
    };
    for serving_key in servings
        .iter()
        .map(|s| (s.namespace().unwrap_or_default(), s.name_any()))
    {
        let (namespace, serving_name) = serving_key;
        if namespace.is_empty() || serving_name.is_empty() {
            continue;
        }
        let fetched = Api::<FweServing>::namespaced(client.clone(), &namespace)
            .get_opt(&serving_name)
            .await;
        let serving = match fetched {
            Ok(Some(serving)) => serving,
            Ok(None) => continue,
            Err(err) => {
                summary.errors.push((
                    ControllerKind::FweServing,
                    format!("{namespace}/{serving_name}"),
                    err.to_string(),
                ));
                continue;
            }
        };
        let started = Instant::now();
        let result = reconcile_fweserving(client, &serving, &serving_cfg, now).await;
        metrics.observe_reconcile_result(ControllerKind::FweServing, started.elapsed(), &result);
        match result {
            Ok(_) => summary.servings += 1,
            Err(err) => summary.errors.push((
                ControllerKind::FweServing,
                format!("{namespace}/{serving_name}"),
                err.to_string(),
            )),
        }
    }

    // 5. Metrics snapshot refresh from a fresh listing of the same scope.
    let snapshot = ClusterMetricsSnapshot {
        models: list_sorted(scoped_api(client, config.namespace.as_deref())).await?,
        servings: list_sorted(scoped_api(client, config.namespace.as_deref())).await?,
        placements: list_sorted(scoped_api(client, config.namespace.as_deref())).await?,
        nodes: list_sorted(Api::all(client.clone())).await?,
    };
    metrics.set_snapshot(snapshot);

    Ok(summary)
}

/// Runs the live controller loop until `shutdown` fires: periodic [`run_reconcile_pass`] calls
/// with the admin HTTP server (`/metrics`, `/healthz`, `/readyz`) bound for the whole lifetime.
///
/// `/readyz` answers `503` until the first successful pass snapshot, so a new pod never exports
/// an empty metrics scrape; sibling reconciliation errors are logged to stderr without flipping
/// readiness once the first snapshot landed.
pub async fn run_controller_until(
    client: Client,
    config: OperatorRunConfig,
    metrics: Arc<OperatorMetrics>,
    readiness: Arc<ReadinessState>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<(), OperatorError> {
    config.validate()?;

    let server = ObservabilityServer::bind(
        config.admin_listen,
        Arc::clone(&metrics),
        Arc::clone(&readiness),
    )
    .await?;
    let (server_shutdown_tx, server_shutdown_rx) = watch::channel(false);
    let server_handle = server.spawn(server_shutdown_rx);

    let mut ever_ready = false;
    loop {
        if *shutdown.borrow_and_update() {
            break;
        }
        match run_reconcile_pass(&client, &config, &metrics, Timestamp::now()).await {
            Ok(summary) => {
                ever_ready = true;
                readiness.set_ready();
                for (controller, resource_key, message) in &summary.errors {
                    eprintln!(
                        "reconcile error: controller={} resource={resource_key}: {message}",
                        controller.as_str()
                    );
                }
            }
            Err(err) => {
                if !ever_ready {
                    readiness.set_unready(err.to_string());
                }
                eprintln!("reconcile pass failed: {err}");
            }
        }
        tokio::select! {
            changed = shutdown.changed() => {
                if changed.is_err() || *shutdown.borrow_and_update() {
                    break;
                }
            }
            () = tokio::time::sleep(config.reconcile_interval) => {}
        }
    }

    readiness.set_alive(false);
    readiness.set_unready("operator shutting down");
    let _ = server_shutdown_tx.send(true);
    drop(server_shutdown_tx);
    if let Err(join_err) = server_handle.await {
        eprintln!("observability server task failed: {join_err}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    use fwe_operator_api::{
        API_GROUP, API_VERSION, BackendRolloutState, ComputeKind, ComputeSpec, ConditionStatus,
        FweModel, FweModelSpec, FweModelStatus, FweServing, FweServingSpec, ModelFamily,
        ModelFileMemo, ModelFileSpec, ModelNodeRootSpec, ModelNodeVerificationStatus,
        ServingBackendSpec, ServingCanarySpec, ServingPhase, ServingResourcesSpec,
        ServingRouterSpec, ServingSlotsSpec,
    };
    use jiff::{SignedDuration, Timestamp};
    use k8s_openapi::api::apps::v1::Deployment;
    use k8s_openapi::api::batch::v1::Job;
    use k8s_openapi::api::core::v1::{ConfigMap, Node, NodeSpec, NodeStatus, Service, Taint};
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, Time};
    use tokio::net::TcpStream;
    use tokio::sync::watch;

    use crate::controller::{
        OperatorRunConfig, ReconcilePassSummary, run_controller_until, run_reconcile_pass,
    };
    use crate::mock_k8s::MockApiserver;
    use crate::model::verify_job_name;
    use crate::observability::{ControllerKind, OperatorMetrics, ReadinessState};
    use crate::serving::{serving_backend_resource_name, serving_canary_job_name};

    const NS: &str = "inference";
    const MODEL_NAME: &str = "model-q4";
    const SERVING_NAME: &str = "glm-flash";
    const BACKEND_NAME: &str = "backend-a";
    const NODE: &str = "node-a";
    const MODEL_SHA: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const GOLD_ORDER: &str = "cuda-mmvq-fourwarp-fastmath@028082ef8";
    const BACKEND_IMAGE: &str = "ghcr.io/xerootg/fwe-engine@sha256:1111111111111111111111111111111111111111111111111111111111111111";

    fn fwemodels_col() -> String {
        format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{NS}/fwemodels")
    }

    fn fweservings_col() -> String {
        format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{NS}/fweservings")
    }

    fn fwenodes_col() -> String {
        format!("/apis/{API_GROUP}/{API_VERSION}/fwenodes")
    }

    fn jobs_col() -> String {
        format!("/apis/batch/v1/namespaces/{NS}/jobs")
    }

    fn cms_col() -> String {
        format!("/api/v1/namespaces/{NS}/configmaps")
    }

    fn deployments_col() -> String {
        format!("/apis/apps/v1/namespaces/{NS}/deployments")
    }

    fn services_col() -> String {
        format!("/api/v1/namespaces/{NS}/services")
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

    fn sample_model() -> FweModel {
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
                    node: NODE.to_string(),
                    host_path: "/var/lib/fwe/models/q4".to_string(),
                    store_host_path: None,
                    snapshot_host_path: None,
                }],
            },
        );
        model.metadata.namespace = Some(NS.to_string());
        model
    }

    fn fresh_verified_model() -> FweModel {
        let mut model = sample_model();
        model.status = Some(FweModelStatus {
            nodes: vec![ModelNodeVerificationStatus {
                node: NODE.to_string(),
                verified: true,
                host_path: Some("/var/lib/fwe/models/q4".to_string()),
                gguf_types: Some(
                    "GGUF v3 (1 shard(s)): 10 tensors (0 IQ4_XS), payload=1.0 MiB".to_string(),
                ),
                files: vec![ModelFileMemo {
                    path: "model.gguf".to_string(),
                    sha256: MODEL_SHA.to_string(),
                    size_bytes: 1024,
                    mtime_unix: 1_766_140_000,
                }],
                observed_generation: Some(1),
                ..ModelNodeVerificationStatus::default()
            }],
            gold_order_ids: vec![GOLD_ORDER.to_string()],
            ..FweModelStatus::default()
        });
        model
    }

    fn sample_serving(phase: ServingPhase) -> FweServing {
        let mut serving = FweServing::new(
            SERVING_NAME,
            FweServingSpec {
                phase,
                auto_promote: true,
                router: Some(ServingRouterSpec {
                    config_map: "router-cm".to_string(),
                    deployment: None,
                    backend_order: vec![BACKEND_NAME.to_string()],
                }),
                clients: None,
                backends: vec![ServingBackendSpec {
                    name: BACKEND_NAME.to_string(),
                    node: NODE.to_string(),
                    model: MODEL_NAME.to_string(),
                    mmproj: None,
                    alias: None,
                    image: BACKEND_IMAGE.to_string(),
                    compute: ComputeSpec {
                        kind: ComputeKind::Cuda,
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
                    resources: ServingResourcesSpec {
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
                        soak_hours: 24,
                    },
                }],
            },
        );
        serving.metadata.namespace = Some(NS.to_string());
        serving
    }

    fn gold_table_cm() -> ConfigMap {
        let mut labels = BTreeMap::new();
        labels.insert(format!("{API_GROUP}/component"), "gold-table".to_string());
        ConfigMap {
            metadata: ObjectMeta {
                name: Some("golds-table".to_string()),
                namespace: Some(NS.to_string()),
                labels: Some(labels),
                ..Default::default()
            },
            data: Some(BTreeMap::from([
                ("model_sha256".to_string(), MODEL_SHA.to_string()),
                ("order_id".to_string(), GOLD_ORDER.to_string()),
            ])),
            ..Default::default()
        }
    }

    fn canary_golds_cm() -> ConfigMap {
        ConfigMap {
            metadata: ObjectMeta {
                name: Some("golds-a".to_string()),
                namespace: Some(NS.to_string()),
                ..Default::default()
            },
            data: Some(BTreeMap::from([
                ("order_id".to_string(), GOLD_ORDER.to_string()),
                ("model_sha256".to_string(), MODEL_SHA.to_string()),
            ])),
            ..Default::default()
        }
    }

    fn verify_report_json() -> String {
        let report = crate::model::VerifyJobReport {
            node: NODE.to_string(),
            verified_at: None,
            files: vec![ModelFileMemo {
                path: "model.gguf".to_string(),
                sha256: MODEL_SHA.to_string(),
                size_bytes: 1024,
                mtime_unix: 1_766_140_000,
            }],
            store: None,
            snapshot: None,
            inspect_gguf_stdout: "GGUF v3 (1 shard(s)): 10 tensors (0 IQ4_XS), payload=1.0 MiB"
                .to_string(),
            verify_store_stdout: None,
            routed_layers: Vec::new(),
        };
        serde_json::to_string(&report).unwrap_or_default()
    }

    fn complete_verify_job_with_times(
        server: &MockApiserver,
        start: Timestamp,
        end: Timestamp,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let job_name = verify_job_name(MODEL_NAME, NODE);
        server.complete_job_with_log(NS, &job_name, &verify_report_json())?;
        let col = jobs_col();
        let mut job: Job = server
            .get_stored(&col, &job_name)
            .ok_or_else(|| "verify Job missing".to_string())?;
        let status = job.status.as_mut().ok_or("verify Job status missing")?;
        status.start_time = Some(Time(start));
        status.completion_time = Some(Time(end));
        server.seed(&col, &job)?;
        Ok(())
    }

    async fn run_pass(
        server: &MockApiserver,
        metrics: &OperatorMetrics,
        config: &OperatorRunConfig,
        now: Timestamp,
    ) -> Result<ReconcilePassSummary, crate::OperatorError> {
        let client = server.client();
        run_reconcile_pass(&client, config, metrics, now).await
    }

    fn metric_value(body: &str, prefix: &str) -> Option<u64> {
        body.lines().find_map(|line| {
            line.strip_prefix(prefix)
                .and_then(|rest| rest.trim().parse::<u64>().ok())
        })
    }

    fn stored_model_condition(
        server: &MockApiserver,
    ) -> Result<fwe_operator_api::Condition, Box<dyn std::error::Error>> {
        let stored: FweModel = server
            .get_stored(&fwemodels_col(), MODEL_NAME)
            .ok_or("FweModel missing")?;
        stored
            .status
            .as_ref()
            .ok_or("FweModel status missing")?
            .conditions
            .iter()
            .find(|c| c.type_ == "Verified")
            .cloned()
            .ok_or_else(|| "Verified condition missing".into())
    }

    fn seed_base(server: &MockApiserver) -> Result<(), Box<dyn std::error::Error>> {
        server.seed("/api/v1/nodes", &sample_cluster_node(NODE))?;
        server.seed(&fwemodels_col(), &sample_model())?;
        server.seed(&cms_col(), &gold_table_cm())?;
        server.seed(&cms_col(), &canary_golds_cm())?;
        Ok(())
    }

    #[tokio::test]
    async fn parked_serving_defers_verification_and_exports_snapshot_metrics()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        seed_base(&server)?;
        server.seed(&fweservings_col(), &sample_serving(ServingPhase::Parked))?;

        let metrics = OperatorMetrics::new();
        let config = OperatorRunConfig::default();
        let summary = run_pass(&server, &metrics, &config, t0).await?;
        assert!(summary.errors.is_empty(), "{:?}", summary.errors);
        assert!(summary.nodes >= 1, "{summary:?}");
        assert!(summary.models >= 1, "{summary:?}");
        assert!(summary.servings >= 1, "{summary:?}");

        // The referenced node is synced into an FweNode...
        assert!(
            server
                .get_stored::<fwe_operator_api::FweNode>(&fwenodes_col(), NODE)
                .is_some(),
            "referenced node must be synced"
        );
        // ...but a parked serving creates zero model-verify Jobs and zero canary Jobs
        // (the serving controller itself keeps its parked backend Deployment at 0 replicas).
        assert!(
            server
                .get_stored::<Job>(&jobs_col(), &verify_job_name(MODEL_NAME, NODE))
                .is_none()
        );
        assert!(
            server
                .get_stored::<Job>(
                    &jobs_col(),
                    &serving_canary_job_name(SERVING_NAME, BACKEND_NAME)
                )
                .is_none()
        );
        let writes = server.writes();
        for write in &writes {
            assert!(
                !write.path.contains("/jobs"),
                "parked deferral must create no verification or canary Jobs: {write:?}"
            );
        }

        // The model condition records the parked deferral.
        let condition = stored_model_condition(&server)?;
        assert_eq!(condition.status, ConditionStatus::False);
        assert_eq!(condition.reason, "ParkedDeferral");

        // The refreshed snapshot drives the expected metric families.
        let body = metrics.render_prometheus_at(t0);
        assert!(
            body.contains(
                r#"fwe_serving_phase{namespace="inference",serving="glm-flash",backend="backend-a",model="model-q4",node="node-a",phase="Parked"} 1"#
            ),
            "{body}"
        );
        assert!(
            body.contains(
                r#"fwe_model_verified{namespace="inference",model="model-q4",node="node-a"} 0"#
            ),
            "{body}"
        );
        assert!(
            metric_value(
                &body,
                r#"fwe_reconcile_total{controller="fwemodel",result="ok"} "#
            )
            .is_some_and(|v| v >= 1),
            "{body}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn unparking_schedules_verification_then_serving_advances_to_loading()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        seed_base(&server)?;
        server.seed(&fweservings_col(), &sample_serving(ServingPhase::Parked))?;

        let metrics = OperatorMetrics::new();
        let config = OperatorRunConfig::default();
        let parked = run_pass(&server, &metrics, &config, t0).await?;
        assert!(parked.errors.is_empty(), "{:?}", parked.errors);
        assert!(
            server
                .get_stored::<Job>(&jobs_col(), &verify_job_name(MODEL_NAME, NODE))
                .is_none()
        );

        // Unpark: flip the serving phase to Canary and re-run the pass.
        let mut serving: FweServing = server
            .get_stored(&fweservings_col(), SERVING_NAME)
            .ok_or("serving missing")?;
        serving.spec.phase = ServingPhase::Canary;
        server.seed(&fweservings_col(), &serving)?;

        let t1 = t0 + SignedDuration::from_secs(30);
        let scheduled = run_pass(&server, &metrics, &config, t1).await?;
        assert!(scheduled.errors.is_empty(), "{:?}", scheduled.errors);
        let job_name = verify_job_name(MODEL_NAME, NODE);
        assert!(
            server.get_stored::<Job>(&jobs_col(), &job_name).is_some(),
            "an active serving node must schedule the model verify Job"
        );

        // Complete the verify Job with a valid 120-second (startTime, completionTime) pair.
        complete_verify_job_with_times(&server, t1, t1 + SignedDuration::from_secs(120))?;

        let t2 = t1 + SignedDuration::from_secs(150);
        let ingested = run_pass(&server, &metrics, &config, t2).await?;
        assert!(ingested.errors.is_empty(), "{:?}", ingested.errors);

        // The FweModel transitions to Verified=True in this pass...
        let condition = stored_model_condition(&server)?;
        assert_eq!(condition.status, ConditionStatus::True);
        assert_eq!(condition.reason, "AllRootsVerified");
        // ...the verify duration is exported...
        let body = metrics.render_prometheus_at(t2);
        assert!(
            body.contains(r#"fwe_model_verify_seconds{namespace="inference",model="model-q4",node="node-a"} 120"#),
            "{body}"
        );
        // ...and the FweServing advanced to Loading with Deployment + Service in the SAME pass.
        let stored_serving: FweServing = server
            .get_stored(&fweservings_col(), SERVING_NAME)
            .ok_or("serving missing")?;
        let backend = stored_serving
            .status
            .as_ref()
            .ok_or("serving status missing")?
            .backends
            .iter()
            .find(|b| b.name == BACKEND_NAME)
            .ok_or("backend status missing")?;
        assert_eq!(backend.state, BackendRolloutState::Loading);
        let base = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        assert!(
            server
                .get_stored::<Deployment>(&deployments_col(), &base)
                .is_some(),
            "backend Deployment must be created"
        );
        assert!(
            server
                .get_stored::<Service>(&services_col(), &base)
                .is_some(),
            "backend Service must be created"
        );
        Ok(())
    }

    #[tokio::test]
    async fn sibling_serving_failure_is_isolated_and_recorded()
    -> Result<(), Box<dyn std::error::Error>> {
        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let server = MockApiserver::new();
        server.seed("/api/v1/nodes", &sample_cluster_node(NODE))?;
        server.seed(&fwemodels_col(), &fresh_verified_model())?;
        server.seed(&cms_col(), &gold_table_cm())?;
        server.seed(&cms_col(), &canary_golds_cm())?;
        server.seed(&fweservings_col(), &sample_serving(ServingPhase::Canary))?;
        // A conflicting sibling: an invalid FweServing spec (zero backends).
        let mut broken = FweServing::new(
            "bad-serving",
            FweServingSpec {
                phase: ServingPhase::Canary,
                auto_promote: true,
                router: None,
                clients: None,
                backends: Vec::new(),
            },
        );
        broken.metadata.namespace = Some(NS.to_string());
        server.seed(&fweservings_col(), &broken)?;

        let metrics = OperatorMetrics::new();
        let config = OperatorRunConfig::default();
        let summary = run_pass(&server, &metrics, &config, t0).await?;
        assert_eq!(summary.errors.len(), 1, "{:?}", summary.errors);
        assert_eq!(summary.errors[0].0, ControllerKind::FweServing);
        assert_eq!(summary.errors[0].1, format!("{NS}/bad-serving"));

        // The healthy sibling still reconciled in the same pass.
        let base = serving_backend_resource_name(SERVING_NAME, BACKEND_NAME);
        assert!(
            server
                .get_stored::<Deployment>(&deployments_col(), &base)
                .is_some(),
            "healthy serving must still create its backend Deployment"
        );
        let stored_serving: FweServing = server
            .get_stored(&fweservings_col(), SERVING_NAME)
            .ok_or("healthy serving missing")?;
        let backend = stored_serving
            .status
            .as_ref()
            .ok_or("healthy serving status missing")?
            .backends
            .iter()
            .find(|b| b.name == BACKEND_NAME)
            .ok_or("healthy backend status missing")?;
        assert_eq!(backend.state, BackendRolloutState::Loading);

        // The error counter and the refreshed snapshot both reflect the pass.
        let body = metrics.render_prometheus_at(t0);
        assert!(
            metric_value(
                &body,
                r#"fwe_reconcile_errors_total{controller="fweserving"} "#
            )
            .is_some_and(|v| v >= 1),
            "{body}"
        );
        assert!(
            body.contains(r#"fwe_serving_phase{namespace="inference",serving="glm-flash""#),
            "snapshot must still refresh despite the sibling error:\n{body}"
        );
        Ok(())
    }

    async fn send_raw(addr: SocketAddr, req: &[u8]) -> Result<String, std::io::Error> {
        let mut stream = TcpStream::connect(addr).await?;
        stream.write_all(req).await?;
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await?;
        Ok(String::from_utf8_lossy(&resp).into_owned())
    }

    #[tokio::test]
    async fn run_controller_until_gates_readiness_and_shuts_down_cleanly()
    -> Result<(), Box<dyn std::error::Error>> {
        // The reserved ephemeral port can race with a parallel test listener (the OS hands out
        // just-freed ports eagerly), so retry the whole scenario on a bind failure.
        for _attempt in 0..3 {
            match run_controller_until_once().await {
                Ok(()) => return Ok(()),
                Err(err) => {
                    if err.to_string().contains("Address already in use") {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
        Err("admin listener bind kept racing with parallel test listeners".into())
    }

    async fn run_controller_until_once() -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        server.seed("/api/v1/nodes", &sample_cluster_node(NODE))?;
        server.seed(&fwemodels_col(), &fresh_verified_model())?;
        server.seed(&cms_col(), &gold_table_cm())?;
        server.seed(&cms_col(), &canary_golds_cm())?;
        server.seed(&fweservings_col(), &sample_serving(ServingPhase::Canary))?;

        // Reserve an ephemeral loopback port, release it, and hand it to the operator.
        let probe =
            tokio::net::TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
                .await?;
        let admin_addr = probe.local_addr()?;
        drop(probe);

        let config = OperatorRunConfig {
            admin_listen: admin_addr,
            reconcile_interval: Duration::from_millis(200),
            ..OperatorRunConfig::default()
        };

        let metrics = Arc::new(OperatorMetrics::new());
        let readiness = Arc::new(ReadinessState::default());
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let client = server.client();
        let mut handle = tokio::spawn(run_controller_until(
            client,
            config,
            Arc::clone(&metrics),
            Arc::clone(&readiness),
            shutdown_rx,
        ));

        // A healthy run stays pending until shutdown; an early exit is a bind race or a bug.
        if let Ok(joined) = tokio::time::timeout(Duration::from_millis(250), &mut handle).await {
            joined??;
            return Err("run_controller_until exited before shutdown was signaled".into());
        }

        // /readyz must transition to 200 after the first successful pass snapshot.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let mut ready = false;
        while tokio::time::Instant::now() < deadline {
            if let Ok(resp) = send_raw(
                admin_addr,
                b"GET /readyz HTTP/1.1\r\nHost: localhost\r\n\r\n",
            )
            .await
                && resp.starts_with("HTTP/1.1 200 OK\r\n")
            {
                ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ready, "/readyz never became ready within the deadline");
        assert!(readiness.is_ready());

        let health = send_raw(
            admin_addr,
            b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n",
        )
        .await?;
        assert!(health.starts_with("HTTP/1.1 200 OK\r\n"), "{health}");

        let metrics_body = send_raw(
            admin_addr,
            b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n",
        )
        .await?;
        assert!(
            metrics_body.starts_with("HTTP/1.1 200 OK\r\n"),
            "{metrics_body}"
        );
        assert!(
            metrics_body.contains(
                r#"fwe_model_verified{namespace="inference",model="model-q4",node="node-a"} 1"#
            ),
            "{metrics_body}"
        );

        // Triggering the shutdown watch terminates the loop cleanly within 1 second.
        let started = std::time::Instant::now();
        shutdown_tx.send(true)?;
        drop(shutdown_tx);
        let joined = tokio::time::timeout(Duration::from_secs(1), handle).await??;
        joined?;
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(!readiness.is_alive());
        assert!(!readiness.is_ready());
        Ok(())
    }
}
