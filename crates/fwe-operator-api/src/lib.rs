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

/// Observed per-backend rollout state machine stage recorded in `ServingBackendStatus`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum BackendRolloutState {
    /// Scaled to zero replicas and absent from the router.
    #[default]
    Parked,
    /// Pod starting and loading model shards / expert store before `/health` is ready.
    Loading,
    /// Backend `/health` is ready and the canary digest Job is running.
    Canarying,
    /// Canary passed; backend appended last in the router for `soakHours` spill traffic.
    Soaking,
    /// Soak completed; backend promoted to its declared `router.backendOrder` slot.
    Serving,
    /// Canary failed or arithmetic `orderId` mismatched; excluded from the router.
    Failed,
}

/// Terminal verdict of a backend canary digest verification run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum CanaryResult {
    /// Every prompt digest matched the gold table for the declared `orderId`.
    Pass,
    /// At least one digest mismatched, `/props` `orderId` differed, or the canary Job failed.
    Fail,
}

/// Router `ConfigMap` target and preferred backend ordering declared on `FweServingSpec`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingRouterSpec {
    /// Name of the `llm-router` `ConfigMap` in the same namespace (each router `ConfigMap`
    /// belongs to at most one `FweServing`, enforced via `fwe.xerootg.github.io/serving-name`).
    pub config_map: String,
    /// Name of the `llm-router` `Deployment` in the same namespace whose pod-template
    /// checksum annotation is rolled whenever a non-empty `backends.yaml` change is
    /// rendered (each router `Deployment` belongs to at most one `FweServing`). When
    /// omitted, a `Deployment` named `configMap` is checksummed if it exists, but never
    /// created, and `backends: []` never triggers a rollout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployment: Option<String>,
    /// Non-empty ordered backend preference list applied once backends reach `Serving`.
    pub backend_order: Vec<String>,
}

const fn default_classes_secret_key() -> String {
    String::new()
}

fn is_empty_str(s: &str) -> bool {
    s.is_empty()
}

/// Client priority-class and bearer API-key `Secret` references declared on `FweServingSpec`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingClientsSpec {
    /// Optional `Secret` mounted read-only (`0400`) at `/client-classes/classes.txt`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classes_secret: Option<String>,
    /// Optional `.data` key inside `classesSecret` (defaults to `"classes.txt"` when empty or omitted).
    #[serde(
        default = "default_classes_secret_key",
        skip_serializing_if = "is_empty_str"
    )]
    pub classes_secret_key: String,
    /// Optional `Secret` providing the server bearer API key via `secretKeyRef`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_secret: Option<String>,
    /// Optional `.data` key inside `apiKeySecret` (defaults to `"api-key"` when empty or omitted).
    #[serde(
        default = "default_classes_secret_key",
        skip_serializing_if = "is_empty_str"
    )]
    pub api_key_secret_key: String,
}

/// Concurrent conversation slot count, per-slot context budgets, and priority reserve for one backend.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingSlotsSpec {
    /// Total concurrent conversation slots (`--parallel <count>`, must be `>= 1`).
    pub count: u32,
    /// Uniform token context ceiling per slot; mutually exclusive with `perSlotCtx`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx_per_slot: Option<u32>,
    /// Heterogeneous per-slot token context ceilings (length must equal `count`); mutually exclusive with `ctxPerSlot`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_slot_ctx: Vec<u32>,
    /// Number of slots reserved exclusively for elevated priority classes (`must be < count`).
    #[serde(default)]
    pub reserve: u32,
}

/// Host and HBM expert bank sizing and eviction parameters for one backend.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingBankSpec {
    /// Host RAM expert bank capacity in MiB (`--expert-bank-mib`, must be `>= 1`).
    #[serde(rename = "hostMiB")]
    pub host_mib: u64,
    /// Device HBM hot-tier bank capacity in MiB (`--expert-bank-hbm-mib`, `0` when disabled).
    #[serde(rename = "hbmMiB", default)]
    pub hbm_mib: u64,
    /// Optional host free-memory floor in MiB preserved by the elastic KV memory valve (`--expert-reserve-mib`).
    #[serde(
        rename = "reserveMiB",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub reserve_mib: Option<u64>,
    /// Optional decaying-LFU counter half-life in expert selections (`--expert-lfu-half-life`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lfu_half_life: Option<u64>,
    /// Optional LFU eviction second-chance counter (`--expert-second-chance`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_chance: Option<u32>,
}

const fn default_min_free_pct() -> u32 {
    20
}

const fn default_prompt_cache_queue() -> u32 {
    1
}

/// Local NVMe disk prompt-cache tier configuration for one backend.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingPromptCacheDiskSpec {
    /// Absolute host directory mounted at `/prompt-cache` (`DirectoryOrCreate`).
    pub host_path: String,
    /// Maximum on-disk prompt-cache size in MiB (`--prompt-cache-mib`).
    #[serde(rename = "maxMiB")]
    pub max_mib: u64,
    /// Minimum filesystem free-space floor percentage (`--prompt-cache-min-free-pct`, default `20`).
    #[serde(default = "default_min_free_pct")]
    pub min_free_pct: u32,
    /// Maximum concurrent background slot serialization writes (`--prompt-cache-queue`, default `1`).
    #[serde(default = "default_prompt_cache_queue")]
    pub queue: u32,
}

/// One remote expert box endpoint entry rendered into the backend's `remote.conf` `ConfigMap`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingRemoteBoxEndpointSpec {
    /// Box identifier matching `<box>.set` (and `FweExpertPlacement.spec.boxes[].name` when paired).
    pub name: String,
    /// `<ip-or-dns>:<port>` TCP endpoint of the remote expert server.
    pub addr: String,
    /// Optional per-box RPC deadline override in microseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadline_us: Option<u64>,
    /// Optional per-box maximum late rows per layer override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u32>,
    /// Optional per-box scheduling weight override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<u32>,
}

/// Remote expert tier configuration rendered into an operator-owned `remote.conf` `ConfigMap`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingRemoteTierSpec {
    /// Default per-layer remote response deadline in microseconds (`defaults deadline_us=...`).
    pub deadline_us: u64,
    /// Optional default maximum late rows per box per layer (`defaults ... rows=...`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u32>,
    /// Optional read-only `hostPath` directory containing `<box>.set` files; when omitted, `/placement` projects `FweExpertPlacement` set `ConfigMap`s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub set_host_path: Option<String>,
    /// Ordered remote expert boxes written to `remote.conf`.
    pub boxes: Vec<ServingRemoteBoxEndpointSpec>,
}

const fn default_gpu_count() -> u32 {
    1
}

/// Extended Kubernetes device-plugin resource request/limit for an accelerator backend.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingGpuResourceSpec {
    /// Extended device resource name (for example `nvidia.com/gpu`, `amd.com/gpu`, `gpu.intel.com/i915`).
    pub resource: String,
    /// Device count requested and limited on the container (default `1`).
    #[serde(default = "default_gpu_count")]
    pub count: u32,
}

/// Pod CPU, host memory reservation, and device resource sizing for one backend.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingResourcesSpec {
    /// Kubernetes CPU request quantity (for example `"12"`).
    pub cpu: String,
    /// Kubernetes memory request quantity (for example `"48Gi"`); never emitted as a memcg limit.
    pub memory: String,
    /// Optional explicit GPU device resource; when omitted, derived from `compute.kind` (`None` for `cpu`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<ServingGpuResourceSpec>,
}

/// Kubernetes pod scheduling toleration declared on `ServingBackendSpec`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingTolerationSpec {
    /// Taint key matched by this toleration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Operator (`Equal` or `Exists`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator: Option<String>,
    /// Taint value when `operator` is `Equal`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    /// Taint effect (`NoSchedule`, `PreferNoSchedule`, or `NoExecute`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect: Option<String>,
    /// Optional eviction timeout in seconds for `NoExecute` taints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub toleration_seconds: Option<i64>,
}

const fn default_soak_hours() -> u32 {
    24
}

/// Exactness canary gold table, arithmetic `orderId`, and spill-soak duration for one backend.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingCanarySpec {
    /// Reference arithmetic order identifier expected from `/props` and matched against `golds` (for example `ieee-lane32@v1`).
    pub order_id: String,
    /// Name of the `ConfigMap` in the same namespace holding the prompt -> expected digest gold table.
    pub golds: String,
    /// Hours of zero-5xx, zero-restart spill traffic required in `Soaking` before promotion to `Serving` (default `24`).
    #[serde(default = "default_soak_hours")]
    pub soak_hours: u32,
}

const fn default_termination_grace_secs() -> i64 {
    300
}

/// Per-backend `llm-router` scoring, seeding, and health-hysteresis tuning declared on
/// `ServingBackendSpec` and rendered into the router `backends.yaml` entry.
///
/// These fields only change how `llm-router` scores, seeds throughput estimates, and
/// health-gates this backend; they never alter `fwe-engine` inference exactness. Editing
/// them therefore updates `router.configMap` and rolls the router `Deployment` checksum
/// without re-running the backend's exactness canary.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingBackendRouterSpec {
    /// Seed prefill throughput estimate in tokens per second (`seed_prefill_tok_per_s`;
    /// must be finite and `> 0` when specified).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_prefill_tok_per_s: Option<f64>,
    /// Seed decode throughput estimate in tokens per second (`seed_decode_tok_per_s`;
    /// must be finite and `> 0` when specified).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_decode_tok_per_s: Option<f64>,
    /// Busy-slot ceiling at which the router stops starting new conversations on this
    /// backend (`max_busy_slots`; must be between `1` and `slots.count` when specified).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_busy_slots: Option<u32>,
    /// Consecutive health-check successes that mark a down backend up (`health.rise`;
    /// must be `>= 1` when specified).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health_rise: Option<u32>,
    /// Consecutive health-check failures that mark a healthy backend down (`health.fall`;
    /// must be `>= 1` when specified).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health_fall: Option<u32>,
}

/// One hardware-pinned `fwe-engine` serving backend Deployment specification within `FweServingSpec`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingBackendSpec {
    /// Unique backend identifier within this `FweServing` (used in `Deployment`/`Service` names and `router.backendOrder`).
    pub name: String,
    /// Target Kubernetes `Node` hostname (`kubernetes.io/hostname` selector and `FweModel.spec.roots` lookup key).
    pub node: String,
    /// Name of the `FweModel` in the same namespace providing verified shards, store, and snapshot paths.
    pub model: String,
    /// Optional multimodal projector GGUF path (must match an entry in `FweModel.spec.files`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<String>,
    /// Optional OpenAI/Anthropic model alias (`--alias`; defaults to `model` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
    /// Immutable container image reference (digest-pinned in production) running `fwe`.
    pub image: String,
    /// Hardware compute backend (`cuda`, `hip`, `level-zero`, or `cpu`) and target microarchitecture.
    pub compute: ComputeSpec,
    /// Optional CPU worker thread count (`--threads`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    /// Concurrent conversation slot count, per-slot context budgets, and priority reserve.
    pub slots: ServingSlotsSpec,
    /// Optional host and HBM expert bank sizing and LFU parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank: Option<ServingBankSpec>,
    /// Optional in-RAM prompt cache capacity in MiB (`--cache-ram-mib`).
    #[serde(
        rename = "promptCacheRamMiB",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub prompt_cache_ram_mib: Option<u64>,
    /// Optional local NVMe disk prompt-cache tier configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_disk: Option<ServingPromptCacheDiskSpec>,
    /// Optional `FweExpertPlacement` in the same namespace supplying `<box>.set` `ConfigMap`s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_placement: Option<String>,
    /// Optional remote expert box tier configuration (`remote.conf` `ConfigMap` + `/placement` mount).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_tier: Option<ServingRemoteTierSpec>,
    /// Optional `llm-router` scoring and health-hysteresis tuning rendered into this
    /// backend's `backends.yaml` entry only; changes here never re-canary the backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub router: Option<ServingBackendRouterSpec>,
    /// CPU, memory request, and accelerator device resource sizing.
    pub resources: ServingResourcesSpec,
    /// Optional pod `runtimeClassName` override (defaults to `"nvidia"` for `cuda`, `None` otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_class_name: Option<String>,
    /// Optional pod scheduling tolerations (defaults to `nvidia.com/gpu=present:NoSchedule` for `cuda` when omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerations: Option<Vec<ServingTolerationSpec>>,
    /// Optional extra labels added to the Deployment's pod template metadata (for example existing `Service` selectors).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pod_labels: BTreeMap<String, String>,
    /// Pod graceful shutdown window in seconds allowing SIGINT cache flush and `.k3sn` snapshot write (default `300`).
    #[serde(default = "default_termination_grace_secs")]
    pub termination_grace_period_seconds: i64,
    /// Canary gold table, arithmetic `orderId`, and soak requirement for this backend.
    pub canary: ServingCanarySpec,
}

/// Packed expert store binary container format (`k3xs-v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum StoreFormat {
    /// K3XS version 1 packed MoE expert store (`k3xs-v1`).
    #[serde(rename = "k3xs-v1")]
    K3xsV1,
}

/// Accelerator backend family selected for an [`FweServing`] backend or [`FweExpertPlacement`] box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum ComputeKind {
    /// NVIDIA CUDA / NVRTC backend (`cuda`).
    Cuda,
    /// AMD ROCm / HIP / HIPRTC backend (`hip`).
    Hip,
    /// Intel Level Zero / SPIR-V backend (`level-zero`).
    LevelZero,
    /// Host CPU reference / SIMD backend (`cpu`).
    Cpu,
}

/// Accelerator compute backend selector (`kind` plus optional target architecture identifier).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ComputeSpec {
    /// Accelerator backend family (`cuda`, `hip`, `level-zero`, or `cpu`).
    pub kind: ComputeKind,
    /// Optional target microarchitecture identifier (for example `sm_90`, `sm_121`, `gfx1151`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
}

/// Same-namespace `ConfigMap` reference with an optional `.data` entry key.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementConfigMapRef {
    /// Name of the `ConfigMap` in the same namespace as the [`FweExpertPlacement`].
    pub config_map: String,
    /// Optional `.data` key inside `configMap`; when omitted, defaults to a single entry or canonical filename.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
}

/// Routing selection counter mode used to rank experts and compute coverage shares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum PlacementRank {
    /// Rank experts by `decode_selections` only (default).
    #[default]
    #[serde(rename = "decode")]
    Decode,
    /// Rank experts by `decode_selections + prompt_selections`.
    #[serde(rename = "decode+prompt")]
    DecodeAndPrompt,
}

/// Routing trace histogram input configuration for [`FweExpertPlacementSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementRoutingSpec {
    /// `ConfigMap` holding the routing histogram CSV (`layer,expert,decode_selections,prompt_selections`).
    pub csv: PlacementConfigMapRef,
    /// Selection counter mode used to rank experts and compute coverage shares (`decode` or `decode+prompt`).
    #[serde(default)]
    pub rank: PlacementRank,
}

/// Host expert bank capacity, alignment, and overlap-tail configuration for [`FweExpertPlacementSpec`].
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementBankSpec {
    /// Host bank capacity in MiB (`2^20` bytes); mutually exclusive with `bytes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mib: Option<f64>,
    /// Exact host bank capacity in bytes; mutually exclusive with `mib`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    /// Bank slot alignment in MiB (defaults to `2` MiB when both `alignMiB` and `alignBytes` are omitted).
    #[serde(rename = "alignMiB", default, skip_serializing_if = "Option::is_none")]
    pub align_mib: Option<f64>,
    /// Exact power-of-two bank slot alignment in bytes; mutually exclusive with `alignMiB`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align_bytes: Option<u64>,
    /// Memory-valve bank overlap tail capacity in MiB (defaults to `0` when omitted); mutually exclusive with `overlapBytes`.
    #[serde(
        rename = "overlapMiB",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub overlap_mib: Option<f64>,
    /// Exact memory-valve bank overlap tail capacity in bytes; mutually exclusive with `overlapMiB`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlap_bytes: Option<u64>,
}

/// One remote expert box capacity and capability declaration in [`FweExpertPlacementSpec`].
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementBoxSpec {
    /// Unique box identifier (used as `<box>.set` filename stem and status map key).
    pub name: String,
    /// Optional target Kubernetes `Node` name hosting this remote expert box.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// Box resident expert budget in GiB (`2^30` bytes); mutually exclusive with `budgetMiB` and `budgetBytes`.
    #[serde(rename = "budgetGiB", default, skip_serializing_if = "Option::is_none")]
    pub budget_gib: Option<f64>,
    /// Box resident expert budget in MiB (`2^20` bytes); mutually exclusive with `budgetGiB` and `budgetBytes`.
    #[serde(rename = "budgetMiB", default, skip_serializing_if = "Option::is_none")]
    pub budget_mib: Option<f64>,
    /// Exact box resident expert budget in bytes; mutually exclusive with `budgetGiB` and `budgetMiB`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<u64>,
    /// Optional compute backend family (`level-zero`, `hip`, `cuda`, `cpu`) serving experts on this box.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute: Option<ComputeSpec>,
    /// Optional allowed `[gate_up_ggml_type, down_ggml_type]` two-element pairs; defaults to `f53q` combos when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combos: Option<Vec<Vec<u32>>>,
    /// Optional explicit `ConfigMap` reference containing the box's advertised served `.set` file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advertised_set: Option<PlacementConfigMapRef>,
}

const fn default_true() -> bool {
    true
}

/// One GGUF shard (or auxiliary projection GGUF) declared in [`FweModelSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelFileSpec {
    /// Relative file path inside the node's model `hostPath` directory.
    pub path: String,
    /// Expected 64-character hexadecimal SHA-256 digest of the file.
    pub sha256: String,
}

/// Optional packed MoE expert store declared alongside the GGUF shards in [`FweModelSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelStoreSpec {
    /// Relative store file path inside the node's `storeHostPath` directory.
    pub path: String,
    /// Packed expert store format (`k3xs-v1`).
    pub format: StoreFormat,
    /// Expected 64-character hexadecimal SHA-256 digest of the store file.
    pub sha256: String,
}

/// Warm-restore snapshot file metadata declared in [`FweModelSpec`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelSnapshotSpec {
    /// Relative snapshot file path inside the node's `snapshotHostPath` (or `storeHostPath` / `hostPath`).
    pub path: String,
    /// When `true` (the default), absence of the snapshot file on disk does not fail model verification.
    #[serde(default = "default_true")]
    pub optional: bool,
}

/// Per-node local storage roots where [`FweModelSpec`] files reside.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelNodeRootSpec {
    /// Target Kubernetes `Node` name holding this local copy of the model.
    pub node: String,
    /// Absolute host directory containing `spec.files` (mounted read-only at `/models` during verification).
    pub host_path: String,
    /// Absolute host directory containing `spec.store` (required when `spec.store` is present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_host_path: Option<String>,
    /// Optional absolute host directory containing `spec.snapshot` (defaults to `storeHostPath` or `hostPath`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_host_path: Option<String>,
}

/// Recorded `(sha256, sizeBytes, mtimeUnix)` verification memo for one file on one node.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelFileMemo {
    /// Relative file path matching [`ModelFileSpec::path`] or [`ModelStoreSpec::path`].
    pub path: String,
    /// Verified 64-character lowercase hexadecimal SHA-256 digest.
    pub sha256: String,
    /// File size in bytes observed by `stat` when the digest was verified.
    pub size_bytes: u64,
    /// File modification timestamp in Unix epoch seconds observed by `stat` when verified.
    pub mtime_unix: i64,
}

/// Observed warm-restore snapshot status on a node.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelSnapshotStatus {
    /// Relative snapshot file path matching [`ModelSnapshotSpec::path`].
    pub path: String,
    /// Whether the snapshot file exists as a regular file on the node.
    pub present: bool,
    /// Optional verified 64-character lowercase hexadecimal SHA-256 digest when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// File size in bytes when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// File modification timestamp in Unix epoch seconds when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtime_unix: Option<i64>,
}

/// Per-layer routed MoE expert matrix types and slice sizes recorded for [`FweExpertPlacement`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelRoutedLayerLayout {
    /// Zero-based transformer layer index.
    pub layer: u32,
    /// Total number of routed experts in this layer.
    pub n_experts: u32,
    /// GGML storage type id of `ffn_gate_exps.weight`.
    pub gate_type: u32,
    /// GGML storage type id of `ffn_up_exps.weight`.
    pub up_type: u32,
    /// GGML storage type id of `ffn_down_exps.weight`.
    pub down_type: u32,
    /// Byte size of one expert's `gate` matrix slice.
    pub gate_bytes: u64,
    /// Byte size of one expert's `up` matrix slice.
    pub up_bytes: u64,
    /// Byte size of one expert's `down` matrix slice.
    pub down_bytes: u64,
}

/// Per-node verification state recorded in [`FweModelStatus`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelNodeVerificationStatus {
    /// Kubernetes `Node` name corresponding to [`ModelNodeRootSpec::node`].
    pub node: String,
    /// Whether all declared files, store, and required snapshot passed verification on this node.
    pub verified: bool,
    /// Verified model `hostPath` directory corresponding to [`ModelNodeRootSpec::host_path`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_path: Option<String>,
    /// Verified store `storeHostPath` directory corresponding to [`ModelNodeRootSpec::store_host_path`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_host_path: Option<String>,
    /// Verified snapshot `snapshotHostPath` directory corresponding to [`ModelNodeRootSpec::snapshot_host_path`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_host_path: Option<String>,
    /// Controller-stamped RFC 3339 timestamp when this node most recently passed verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_at: Option<String>,
    /// Parsed `fwe verify-store` summary line when `spec.store` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_verify: Option<String>,
    /// Parsed `fwe inspect-gguf` summary / tensor-type line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gguf_types: Option<String>,
    /// Per-file `(sha256, sizeBytes, mtimeUnix)` memos avoiding 100 GB shard re-hashes when unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<ModelFileMemo>,
    /// Packed expert store `(sha256, sizeBytes, mtimeUnix)` memo when `spec.store` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<ModelFileMemo>,
    /// Observed warm-restore snapshot presence, size, and mtime when `spec.snapshot` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<ModelSnapshotStatus>,
    /// `.metadata.generation` of the [`FweModel`] evaluated by the last completed or failed verify Job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_generation: Option<i64>,
    /// Controller-stamped RFC 3339 timestamp of the last terminal verification attempt (pass or fail).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_checked_at: Option<String>,
    /// FNV-1a digest of the observed node file `(size, mtime)` snapshot evaluated by the last check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_checked_stats_digest: Option<String>,
    /// Kubernetes `metadata.uid` of the last terminal verify `Job` ingested for this node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verify_job_uid: Option<String>,
    /// Diagnostic reason when verification on this node is pending, queued, or failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Observed status subresource for [`FweModel`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FweModelStatus {
    /// Per-node verification status entries ordered to match `spec.roots`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<ModelNodeVerificationStatus>,
    /// Optional routed-expert layer geometry extracted for [`FweExpertPlacement`] planning.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routed_layers: Vec<ModelRoutedLayerLayout>,
    /// Arithmetic reference order identifiers (`orderId`) for which canary gold ConfigMaps exist.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gold_order_ids: Vec<String>,
    /// Reconciled model verification conditions (`Verified`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<Condition>,
}

/// Observed canary digest verification result for one backend in `ServingBackendStatus`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingCanaryStatus {
    /// Canary outcome (`Pass` or `Fail`).
    pub result: CanaryResult,
    /// Arithmetic `orderId` observed from `/props` and verified against `spec.backends[].canary.orderId`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_id: Option<String>,
    /// Number of prompt digest chains verified against the gold table.
    #[serde(default)]
    pub digests_checked: u32,
    /// RFC 3339 timestamp when this canary verdict was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    /// Human-readable summary or first mismatch report from the canary harness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<String>,
}

/// Observed rollout, canary, and router membership status for one backend in `FweServingStatus`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ServingBackendStatus {
    /// Backend identifier matching `spec.backends[].name`.
    pub name: String,
    /// Name of the operator-managed `Deployment` for this backend.
    pub deployment: String,
    /// Current state-machine stage (`Parked`, `Loading`, `Canarying`, `Soaking`, `Serving`, `Failed`).
    #[serde(default)]
    pub state: BackendRolloutState,
    /// Whether the backend `Deployment` currently reports a ready replica answering `/health`.
    #[serde(default)]
    pub ready: bool,
    /// Latest canary digest verification verdict when run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canary: Option<ServingCanaryStatus>,
    /// RFC 3339 timestamp when spill soak began after a passing canary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soak_started_at: Option<String>,
    /// Whether this backend is currently registered in the router `ConfigMap`.
    #[serde(default)]
    pub in_router: bool,
    /// Controller memo: the last `FweServing.spec.phase` for which `Deployment.spec.replicas`
    /// was driven. Replicas are only re-driven on a `spec.phase` transition (or deliberate
    /// bring-up), so manual `kubectl scale` during maintenance windows survives reconciles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_applied_phase: Option<ServingPhase>,
    /// Controller memo: 16-hex FNV-1a digest of the backend's canary/exactness inputs evaluated
    /// by the latest canary or preflight verdict. A recorded verdict is only reused while this
    /// digest matches the current inputs; any spec/golds/model change forces a fresh canary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canary_spec_digest: Option<String>,
    /// Controller memo: Kubernetes `metadata.uid` of the last terminal canary `Job` ingested,
    /// so a completed `Job` is never ingested twice across operator restarts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_canary_job_uid: Option<String>,
    /// Controller memo: sum of pod container restart counts observed when `Soaking` started,
    /// so container restarts during the soak window are detected accurately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soak_baseline_restarts: Option<i32>,
    /// Controller memo: cumulative router 5xx count observed for this backend when `Soaking`
    /// started, so pre-existing historical 5xx counts do not fail a new soak window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soak_baseline_router_5xx: Option<u64>,
    /// Controller memo: stable failure classification of the last backend failure
    /// (`OrderMismatch`, `GoldConfigMapMismatch`, `NodeMismatch`, `CanaryFailed`, or
    /// `SoakFailed`), used to keep the `Failed` status condition reason deterministic
    /// across operator restarts. Cleared whenever the backend leaves `Failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
}

/// Observed status subresource for `FweServing`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FweServingStatus {
    /// `.metadata.generation` observed by the serving controller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_generation: Option<i64>,
    /// Per-backend rollout, canary, and router status entries in `spec.backends` order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backends: Vec<ServingBackendStatus>,
    /// Reconciled serving rollout conditions (`Ready`, `Failed`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<Condition>,
}

/// Host bank layout group slot summary recorded in [`PlacementPlanStatus`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementBankSlotGroupStatus {
    /// Zero-based transformer layers belonging to this layout group.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<u32>,
    /// Three-element `[gate_type, up_type, down_type]` GGML storage type vector.
    pub types: Vec<u32>,
    /// Byte size of one expert record (`gate + up + down`) in this group.
    pub record_bytes: u64,
    /// Host bank slot count computed by `fwe_core::expert_bank::BankGeometry::plan`.
    pub slots: u32,
    /// Total routed experts across all layers in this group (`layers.len() * n_experts`).
    pub of: u32,
}

/// Selection share breakdown recorded in [`PlacementPlanStatus`].
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementCoverageStatus {
    /// Fraction of selections over banked layers served from the host expert bank.
    pub bank: f64,
    /// Fraction of selections served by each remote box (outside the predicted host bank).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub boxes: BTreeMap<String, f64>,
    /// Fraction of selections falling back to local NVMe when all remote boxes are online.
    pub nvme: f64,
    /// Fraction of selections falling back to local NVMe if each single remote box goes down.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nvme_if_box_down: BTreeMap<String, f64>,
}

/// Planned host bank slot counts and selection coverage recorded in [`FweExpertPlacementStatus`].
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementPlanStatus {
    /// Per-group host bank slot summaries in ascending first-layer order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bank_slots: Vec<PlacementBankSlotGroupStatus>,
    /// Selection coverage across the host bank, remote boxes, and local NVMe fallback.
    pub coverage: PlacementCoverageStatus,
}

/// Published `<box>.set` `ConfigMap` summary recorded in [`FweExpertPlacementStatus::sets`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementBoxSetStatus {
    /// Name of the operator-managed `ConfigMap` holding `<box>.set`.
    pub config_map: String,
    /// Number of `(layer, expert)` records assigned to this box.
    pub records: u64,
    /// Total packed expert record weight bytes (`sum(record_bytes)`) assigned to this box.
    pub bytes: u64,
    /// Lowercase 64-character hexadecimal SHA-256 digest of the `<box>.set` UTF-8 payload.
    pub sha256: String,
}

/// Advertised remote-box `.set` comparison recorded in [`FweExpertPlacementStatus::served`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PlacementServedBoxStatus {
    /// Whether the box's advertised `(layer, expert)` set equals the planned set (order-independent, duplicate-free).
    pub matches_plan: bool,
    /// RFC 3339 timestamp recorded for the advertised set snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advertised_at: Option<String>,
    /// Count of unique `(layer, expert)` entries in the advertised set when parseable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advertised_records: Option<u64>,
    /// Count of planned `(layer, expert)` entries missing from the advertised set (omitted when zero).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_records: Option<u64>,
    /// Count of unexpected `(layer, expert)` entries present in the advertised set (omitted when zero).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_records: Option<u64>,
    /// Human-readable mismatch or parse failure summary when `matchesPlan` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Observed status subresource for [`FweExpertPlacement`].
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FweExpertPlacementStatus {
    /// `.metadata.generation` of the [`FweExpertPlacement`] observed when `plan` and `sets` were published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_generation: Option<i64>,
    /// Computed host bank slot geometry and selection coverage shares.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlacementPlanStatus>,
    /// Published `<box>.set` `ConfigMap` metadata keyed by box name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sets: BTreeMap<String, PlacementBoxSetStatus>,
    /// Comparison of each box's advertised served `.set` against the planned set, keyed by box name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub served: BTreeMap<String, PlacementServedBoxStatus>,
    /// Reconciled placement and advertised-set conditions (`Ready`).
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
        ModelFileSpec, ModelNodeRootSpec, ModelSnapshotSpec, ModelStoreSpec, PlacementBankSpec,
        PlacementBoxSpec, PlacementRoutingSpec, ServingBackendSpec, ServingClientsSpec,
        ServingPhase, ServingRouterSpec, default_true,
    };

    fwe_custom_resource! {
        kube(
            kind = "FweModel",
            namespaced,
            status = "FweModelStatus"
        );
        /// Declares model weight files, optional K3XS expert store, optional warm-restore snapshot,
        /// and per-node storage roots verified by `fwe-operator`.
        #[serde(rename_all = "camelCase")]
        pub struct FweModelSpec {
            /// Validated `fwe-engine` model architecture family.
            pub family: ModelFamily,
            /// Quantisation label (for example `UD-Q2_K_XL`).
            pub quant: String,
            /// Ordered GGUF shards (first entry is the primary shard passed to `inspect-gguf` / `verify-store`)
            /// plus any auxiliary projection files, each with its expected SHA-256 digest.
            pub files: Vec<ModelFileSpec>,
            /// Optional packed MoE expert store (`k3xs-v1`) verified against the primary GGUF shard.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub store: Option<ModelStoreSpec>,
            /// Optional warm-restore `.k3sn` snapshot file specification.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub snapshot: Option<ModelSnapshotSpec>,
            /// Per-node host directories where the model bytes reside on local storage.
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
            pub roots: Vec<ModelNodeRootSpec>,
        }
    }

    fwe_custom_resource! {
        kube(
            kind = "FweServing",
            namespaced,
            status = "FweServingStatus"
        );
        /// Declares one or more hardware-pinned `fwe-engine` serving backends, their exactness
        /// canaries (`canary.orderId`), router membership order, and target rollout `phase`.
        #[serde(rename_all = "camelCase")]
        pub struct FweServingSpec {
            /// Desired rollout phase (`Parked`, `Canary`, or `Serving`).
            #[serde(default)]
            pub phase: ServingPhase,
            /// Whether the operator automatically promotes `Soaking` backends to `Serving` once `soakHours` elapse (default `true`).
            #[serde(default = "default_true")]
            pub auto_promote: bool,
            /// Optional `llm-router` `ConfigMap` target and preferred backend order.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub router: Option<ServingRouterSpec>,
            /// Optional client priority-class and bearer API-key `Secret` references shared across backends.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub clients: Option<ServingClientsSpec>,
            /// Hardware-pinned `fwe-engine` backends managed by this `FweServing` resource.
            pub backends: Vec<ServingBackendSpec>,
        }
    }

    fwe_custom_resource! {
        kube(
            kind = "FweExpertPlacement",
            namespaced,
            status = "FweExpertPlacementStatus"
        );
        /// Declares a routed-expert placement plan from a routing histogram `ConfigMap` and a
        /// verified `FweModel` to per-box `.set` `ConfigMap`s and coverage status.
        #[serde(rename_all = "camelCase")]
        pub struct FweExpertPlacementSpec {
            /// Name of the verified `FweModel` in the same namespace whose routed-expert layout is planned.
            pub model: String,
            /// Optional subset of zero-based layer indices eligible for remote box placement (all placeable routed layers when empty).
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
            pub layers: Vec<u32>,
            /// Routing trace histogram `ConfigMap` reference and selection counter mode (`decode` or `decode+prompt`).
            pub routing: PlacementRoutingSpec,
            /// Host expert bank capacity, alignment, and overlap-tail configuration against which remote sets are planned.
            pub bank: PlacementBankSpec,
            /// Remote expert boxes receiving disjoint assigned `.set` `ConfigMap`s.
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
            pub boxes: Vec<PlacementBoxSpec>,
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
        API_GROUP, API_VERSION, ApiError, Condition, ConditionStatus, FweExpertPlacement, FweModel,
        FweModelStatus, FweNode, FweServing, ModelFamily, ModelFileMemo, ModelFileSpec,
        ModelNodeRootSpec, ModelNodeVerificationStatus, ModelRoutedLayerLayout, ModelSnapshotSpec,
        ModelSnapshotStatus, ModelStoreSpec, StoreFormat, all_crds, parse_crdgen_args, render_crds,
        sync_crd_dir, workspace_crd_dir,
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

    #[test]
    fn fwemodel_spec_and_status_round_trip_yaml_and_defaults()
    -> Result<(), Box<dyn std::error::Error>> {
        let yaml = format!(
            r#"apiVersion: {API_GROUP}/{API_VERSION}
kind: FweModel
metadata:
  name: glm-5-3-flash-q2
  namespace: inference
spec:
  family: glm5
  quant: UD-Q2_K_XL
  files:
    - path: GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf
      sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
  store:
    path: experts-q2.k3xs
    format: k3xs-v1
    sha256: fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210
  snapshot:
    path: experts-q2.k3sn
  roots:
    - node: node-a
      hostPath: /var/lib/fwe/models/glm-q2
      storeHostPath: /var/lib/fwe/store
"#
        );
        let mut model: FweModel = serde_saphyr::from_str(&yaml)?;
        assert_eq!(model.spec.family, ModelFamily::Glm5);
        assert_eq!(model.spec.quant, "UD-Q2_K_XL");
        assert_eq!(
            model.spec.files,
            vec![ModelFileSpec {
                path: "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
                sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                    .to_string(),
            }]
        );
        assert_eq!(
            model.spec.store,
            Some(ModelStoreSpec {
                path: "experts-q2.k3xs".to_string(),
                format: StoreFormat::K3xsV1,
                sha256: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
                    .to_string(),
            })
        );
        assert_eq!(
            model.spec.snapshot,
            Some(ModelSnapshotSpec {
                path: "experts-q2.k3sn".to_string(),
                optional: true,
            })
        );
        assert_eq!(
            model.spec.roots,
            vec![ModelNodeRootSpec {
                node: "node-a".to_string(),
                host_path: "/var/lib/fwe/models/glm-q2".to_string(),
                store_host_path: Some("/var/lib/fwe/store".to_string()),
                snapshot_host_path: None,
            }]
        );

        model.status = Some(FweModelStatus {
            nodes: vec![ModelNodeVerificationStatus {
                node: "node-a".to_string(),
                verified: true,
                host_path: Some("/var/lib/fwe/models/glm-q2".to_string()),
                store_host_path: Some("/var/lib/fwe/store".to_string()),
                snapshot_host_path: None,
                verified_at: Some("2026-12-19T12:00:00Z".to_string()),
                store_verify: Some(
                    "verify-store OK: layout equals the GGUF plan; 10752 records in 42 layers byte-equal (90000000000 bytes)".to_string(),
                ),
                gguf_types: Some(
                    "GGUF v3 (2 shard(s)): 774 tensors (0 IQ4_XS), payload=103942.4 MiB".to_string(),
                ),
                files: vec![ModelFileMemo {
                    path: "GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00002.gguf".to_string(),
                    sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                        .to_string(),
                    size_bytes: 53_687_091_200,
                    mtime_unix: 1_766_145_600,
                }],
                store: Some(ModelFileMemo {
                    path: "experts-q2.k3xs".to_string(),
                    sha256: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
                        .to_string(),
                    size_bytes: 90_000_000_000,
                    mtime_unix: 1_766_145_600,
                }),
                snapshot: Some(ModelSnapshotStatus {
                    path: "experts-q2.k3sn".to_string(),
                    present: false,
                    sha256: None,
                    size_bytes: None,
                    mtime_unix: None,
                }),
                observed_generation: Some(1),
                last_checked_at: Some("2026-12-19T12:00:00Z".to_string()),
                last_checked_stats_digest: None,
                last_verify_job_uid: Some("uid-1".to_string()),
                message: None,
            }],
            routed_layers: vec![ModelRoutedLayerLayout {
                layer: 3,
                n_experts: 256,
                gate_type: 17,
                up_type: 17,
                down_type: 18,
                gate_bytes: 2_424_832,
                up_bytes: 2_424_832,
                down_bytes: 3_211_264,
            }],
            gold_order_ids: vec!["ieee-lane32@v1".to_string()],
            conditions: vec![Condition {
                type_: "Verified".to_string(),
                status: ConditionStatus::True,
                reason: "AllRootsVerified".to_string(),
                message: "Verified 1 node root(s)".to_string(),
                observed_generation: Some(1),
                last_transition_time: Some("2026-12-19T12:00:00Z".to_string()),
            }],
        });

        let encoded = serde_json::to_string(&model)?;
        let decoded: FweModel = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, model);
        Ok(())
    }

    #[test]
    fn fweexpertplacement_spec_and_status_round_trip_yaml_and_defaults()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::{
            ComputeKind, ComputeSpec, FweExpertPlacementStatus, PlacementBankSlotGroupStatus,
            PlacementBankSpec, PlacementBoxSetStatus, PlacementBoxSpec, PlacementConfigMapRef,
            PlacementCoverageStatus, PlacementPlanStatus, PlacementRank, PlacementServedBoxStatus,
        };

        let yaml = format!(
            r#"apiVersion: {API_GROUP}/{API_VERSION}
kind: FweExpertPlacement
metadata:
  name: glm-flash-boxes
  namespace: inference
spec:
  model: glm-5-3-flash-q2
  routing:
    csv:
      configMap: glm-flash-routing-csv
    rank: decode
  bank:
    mib: 45000
    alignMiB: 2
    overlapMiB: 22500
  boxes:
    - name: box-a
      node: node-a
      budgetGiB: 49.3
      compute:
        kind: level-zero
    - name: box-b
      node: node-b
      budgetGiB: 24.0
      combos:
        - [17, 18]
"#
        );
        let mut placement: FweExpertPlacement = serde_saphyr::from_str(&yaml)?;
        assert_eq!(placement.spec.model, "glm-5-3-flash-q2");
        assert!(placement.spec.layers.is_empty());
        assert_eq!(
            placement.spec.routing.csv,
            PlacementConfigMapRef {
                config_map: "glm-flash-routing-csv".to_string(),
                key: None,
            }
        );
        assert_eq!(placement.spec.routing.rank, PlacementRank::Decode);
        assert_eq!(
            placement.spec.bank,
            PlacementBankSpec {
                mib: Some(45_000.0),
                bytes: None,
                align_mib: Some(2.0),
                align_bytes: None,
                overlap_mib: Some(22_500.0),
                overlap_bytes: None,
            }
        );
        assert_eq!(
            placement.spec.boxes,
            vec![
                PlacementBoxSpec {
                    name: "box-a".to_string(),
                    node: Some("node-a".to_string()),
                    budget_gib: Some(49.3),
                    budget_mib: None,
                    budget_bytes: None,
                    compute: Some(ComputeSpec {
                        kind: ComputeKind::LevelZero,
                        arch: None,
                    }),
                    combos: None,
                    advertised_set: None,
                },
                PlacementBoxSpec {
                    name: "box-b".to_string(),
                    node: Some("node-b".to_string()),
                    budget_gib: Some(24.0),
                    budget_mib: None,
                    budget_bytes: None,
                    compute: None,
                    combos: Some(vec![vec![17, 18]]),
                    advertised_set: None,
                },
            ]
        );

        let mut boxes_cov = BTreeMap::new();
        boxes_cov.insert("box-a".to_string(), 0.07);
        boxes_cov.insert("box-b".to_string(), 0.03);
        let mut down_cov = BTreeMap::new();
        down_cov.insert("box-a".to_string(), 0.10);
        down_cov.insert("box-b".to_string(), 0.06);
        let mut sets = BTreeMap::new();
        sets.insert(
            "box-a".to_string(),
            PlacementBoxSetStatus {
                config_map: "glm-flash-boxes-box-a-set".to_string(),
                records: 2210,
                bytes: 52_900_000_000,
                sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                    .to_string(),
            },
        );
        let mut served = BTreeMap::new();
        served.insert(
            "box-a".to_string(),
            PlacementServedBoxStatus {
                matches_plan: true,
                advertised_at: Some("2026-12-19T12:00:00Z".to_string()),
                advertised_records: Some(2210),
                missing_records: None,
                extra_records: None,
                message: None,
            },
        );

        placement.status = Some(FweExpertPlacementStatus {
            observed_generation: Some(1),
            plan: Some(PlacementPlanStatus {
                bank_slots: vec![PlacementBankSlotGroupStatus {
                    layers: vec![3, 4],
                    types: vec![17, 17, 18],
                    record_bytes: 8_060_928,
                    slots: 8912,
                    of: 10_752,
                }],
                coverage: PlacementCoverageStatus {
                    bank: 0.87,
                    boxes: boxes_cov,
                    nvme: 0.03,
                    nvme_if_box_down: down_cov,
                },
            }),
            sets,
            served,
            conditions: vec![Condition {
                type_: "Ready".to_string(),
                status: ConditionStatus::True,
                reason: "PlacementReady".to_string(),
                message: "Published 2 box set ConfigMap(s)".to_string(),
                observed_generation: Some(1),
                last_transition_time: Some("2026-12-19T12:00:00Z".to_string()),
            }],
        });

        let encoded = serde_json::to_string(&placement)?;
        let decoded: FweExpertPlacement = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, placement);
        Ok(())
    }

    #[test]
    fn fweserving_spec_and_status_round_trip_yaml_and_defaults()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::{
            BackendRolloutState, CanaryResult, ComputeKind, ComputeSpec, FweServingStatus,
            ServingBackendStatus, ServingCanaryStatus, ServingPhase,
        };

        let yaml = format!(
            r#"apiVersion: {API_GROUP}/{API_VERSION}
kind: FweServing
metadata:
  name: glm-flash
  namespace: inference
spec:
  phase: Canary
  router:
    configMap: inference-router
    deployment: llm-router
    backendOrder:
      - backend-b
      - backend-a
  clients:
    classesSecret: client-classes
    apiKeySecret: serving-api-key
  backends:
    - name: backend-a
      node: node-a
      model: glm-5-3-flash-q2
      image: ghcr.io/xerootg/fwe-engine@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
      compute:
        kind: cuda
        arch: sm_121
      slots:
        count: 5
        ctxPerSlot: 204800
        reserve: 1
      router:
        seedPrefillTokPerS: 950.5
        seedDecodeTokPerS: 42.25
        maxBusySlots: 3
        healthRise: 3
        healthFall: 5
      bank:
        hostMiB: 58000
        hbmMiB: 0
        lfuHalfLife: 262144
        secondChance: 3
      expertPlacement: glm-flash-boxes
      resources:
        cpu: "12"
        memory: 48Gi
        gpu:
          resource: nvidia.com/gpu
          count: 1
      runtimeClassName: nvidia
      canary:
        orderId: cuda-mmvq-fourwarp-fastmath@028082ef8
        golds: glm-flash-cuda-golds
        soakHours: 24
"#
        );
        let mut serving: FweServing = serde_saphyr::from_str(&yaml)?;
        assert_eq!(serving.spec.phase, ServingPhase::Canary);
        assert!(serving.spec.auto_promote);
        let router = serving.spec.router.as_ref().ok_or("spec.router missing")?;
        assert_eq!(router.config_map, "inference-router");
        assert_eq!(router.deployment.as_deref(), Some("llm-router"));
        assert_eq!(serving.spec.backends.len(), 1);
        let b0 = &serving.spec.backends[0];
        assert_eq!(
            b0.router,
            Some(super::ServingBackendRouterSpec {
                seed_prefill_tok_per_s: Some(950.5),
                seed_decode_tok_per_s: Some(42.25),
                max_busy_slots: Some(3),
                health_rise: Some(3),
                health_fall: Some(5),
            })
        );
        assert_eq!(
            b0.compute,
            ComputeSpec {
                kind: ComputeKind::Cuda,
                arch: Some("sm_121".to_string()),
            }
        );
        assert_eq!(b0.canary.order_id, "cuda-mmvq-fourwarp-fastmath@028082ef8");
        assert_eq!(b0.canary.golds, "glm-flash-cuda-golds");
        assert_eq!(b0.canary.soak_hours, 24);
        assert_eq!(b0.termination_grace_period_seconds, 300);

        serving.status = Some(FweServingStatus {
            observed_generation: Some(1),
            backends: vec![ServingBackendStatus {
                name: "backend-a".to_string(),
                deployment: "fwe-glm-flash-backend-a".to_string(),
                state: BackendRolloutState::Soaking,
                ready: true,
                canary: Some(ServingCanaryStatus {
                    result: CanaryResult::Pass,
                    order_id: Some("cuda-mmvq-fourwarp-fastmath@028082ef8".to_string()),
                    digests_checked: 12,
                    at: Some("2026-12-19T12:00:00Z".to_string()),
                    report: Some("12/12 prompt digests matched".to_string()),
                }),
                soak_started_at: Some("2026-12-19T12:00:00Z".to_string()),
                in_router: true,
                last_applied_phase: Some(ServingPhase::Canary),
                canary_spec_digest: Some("0123456789abcdef".to_string()),
                last_canary_job_uid: Some("uid-canary-1".to_string()),
                soak_baseline_restarts: Some(0),
                soak_baseline_router_5xx: Some(0),
                failure_reason: None,
            }],
            conditions: vec![Condition {
                type_: "Ready".to_string(),
                status: ConditionStatus::True,
                reason: "CanaryPassed".to_string(),
                message: "Backend soaking behind router".to_string(),
                observed_generation: Some(1),
                last_transition_time: Some("2026-12-19T12:00:00Z".to_string()),
            }],
        });

        let encoded = serde_json::to_string(&serving)?;
        let decoded: FweServing = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, serving);
        Ok(())
    }
}
