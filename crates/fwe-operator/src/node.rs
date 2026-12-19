//! Node hardware capability discovery (`FweNode`), NFD label snapshotting, sysfs / NVML /
//! `fwe probe-node` report parsing, and opt-in probe `Job` reconciliation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use fwe_operator_api::{
    API_GROUP, Condition, ConditionStatus, FweNode, FweNodeSpec, FweNodeStatus, GpuDriver,
    GpuVendor, NodeArch, NodeBandwidthInfo, NodeDeviceInfo, NodeMemoryInfo,
};
use jiff::{SignedDuration, Timestamp};
use k8s_openapi::api::batch::v1::{Job, JobSpec};
use k8s_openapi::api::core::v1::{
    Affinity, Container, EnvVar, HostPathVolumeSource, Node, NodeAffinity, NodeSelector,
    NodeSelectorRequirement, NodeSelectorTerm, Pod, PodSpec, PodTemplateSpec, ResourceRequirements,
    SecurityContext, Toleration, Volume, VolumeMount,
};
use k8s_openapi::apimachinery::pkg::api::resource::Quantity;
use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, OwnerReference};
use kube::api::{Api, DeleteParams, ListParams, LogParams, Patch, PatchParams, PostParams};
use kube::{Client, Resource};
use serde::{Deserialize, Serialize};
use serde_json::json;
use thiserror::Error;

use crate::OperatorError;

/// Condition type set on [`FweNodeStatus`] after NFD discovery or probe completion.
pub const CONDITION_PROBED: &str = "Probed";

/// Container name executing `fwe probe-node` inside node probe `Job` pods.
pub const PROBE_CONTAINER_NAME: &str = "probe-node";

/// Default minimum interval between automatic bandwidth probes on the same node (`24 hours`).
pub const DEFAULT_PROBE_MIN_INTERVAL_SECS: i64 = 86_400;

/// Default `activeDeadlineSeconds` applied to node probe `Job`s (`10 minutes`) so `Pending` /
/// `ImagePullBackOff` / hung probe pods terminate into `ProbeFailed` instead of wedging forever.
pub const DEFAULT_PROBE_ACTIVE_DEADLINE_SECS: i64 = 600;

/// Configuration for the `fwenode` reconciler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeReconcileConfig {
    /// Namespace in which opt-in node probe `Job`s are created.
    pub probe_namespace: String,
    /// Container image executing `fwe probe-node`.
    pub probe_image: String,
    /// Minimum cooldown in seconds between probes on a node (`86_400` = once per day).
    pub probe_min_interval_secs: i64,
    /// Maximum runtime / scheduling deadline in seconds for a single probe `Job` (`600` = 10 min).
    pub probe_active_deadline_secs: i64,
}

impl NodeReconcileConfig {
    /// Creates a [`NodeReconcileConfig`] with the standard 24-hour probe interval and 10-minute deadline.
    #[must_use]
    pub fn new(probe_namespace: impl Into<String>, probe_image: impl Into<String>) -> Self {
        Self {
            probe_namespace: probe_namespace.into(),
            probe_image: probe_image.into(),
            probe_min_interval_secs: DEFAULT_PROBE_MIN_INTERVAL_SECS,
            probe_active_deadline_secs: DEFAULT_PROBE_ACTIVE_DEADLINE_SECS,
        }
    }
}

/// Outcome of a single [`reconcile_fwenode`] pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeReconcileOutcome {
    /// Status is up to date and no probe `Job` action was needed.
    Idle,
    /// Created a new opt-in node probe `Job`.
    ProbeScheduled {
        /// Name of the created `Job`.
        job_name: String,
    },
    /// An active node probe `Job` is still running.
    ProbeRunning {
        /// Name of the in-flight `Job`.
        job_name: String,
    },
    /// Ingested a completed probe `Job` report and marked `Probed=True`.
    ProbeCompleted {
        /// Name of the completed `Job`.
        job_name: String,
    },
    /// Recorded a probe `Job` failure (`Probed=False`, `reason="ProbeFailed"`).
    ProbeFailed {
        /// Name of the failed `Job`.
        job_name: String,
        /// Diagnostic failure message.
        message: String,
    },
}

/// Errors produced while reading sysfs directories or parsing node probe payloads.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum NodeProbeError {
    /// Malformed JSON in a probe report or sysfs fixture.
    #[error("invalid node probe JSON: {0}")]
    InvalidJson(String),

    /// Filesystem read error while scanning a DRM sysfs directory.
    #[error("sysfs I/O error at `{path}`: {detail}")]
    SysfsIo {
        /// Path that could not be read.
        path: String,
        /// Error description.
        detail: String,
    },

    /// Missing or invalid `/proc/meminfo` `MemTotal` entry.
    #[error("invalid /proc/meminfo MemTotal: {0}")]
    InvalidMeminfo(String),

    /// Invalid PCI identifier (`<4hex>:<4hex>` or NVML `0x<device4><vendor4>`) or vendor mismatch.
    #[error("invalid PCI device identifier `{0}`")]
    InvalidPciId(String),

    /// Invalid OS page size (must be a power of two >= 4096).
    #[error("invalid page size {0} bytes (expected power of two >= 4096)")]
    InvalidPageSize(u64),

    /// Invalid RFC 3339 timestamp in `measured_at`.
    #[error("invalid RFC 3339 timestamp `{0}`")]
    InvalidTimestamp(String),

    /// Driver or vendor-specific sysfs/NVML invariant failed.
    #[error("invalid {driver:?} probe payload: {detail}")]
    InvalidDriverPayload {
        /// Driver whose invariant was violated.
        driver: GpuDriver,
        /// Exact violation detail.
        detail: String,
    },

    /// Bandwidth value was negative, NaN, or infinite.
    #[error("invalid measured bandwidth for `{field}`: {detail}")]
    InvalidBandwidth {
        /// Field name (`gpu_bandwidth_gbps` or `cpu_bandwidth_gbps`).
        field: &'static str,
        /// Error detail.
        detail: String,
    },
}

/// Normalizes and validates a `<4hex>:<4hex>` PCI vendor:device string, returning `(vendor_hex, normalized_id)`.
pub fn parse_pci_id(raw: &str) -> Result<(String, String), NodeProbeError> {
    let trimmed = raw.trim();
    let Some((v_raw, d_raw)) = trimmed.split_once(':') else {
        return Err(NodeProbeError::InvalidPciId(raw.to_string()));
    };
    let v = strip_hex_prefix(v_raw);
    let d = strip_hex_prefix(d_raw);
    if v.len() != 4
        || d.len() != 4
        || !v.bytes().all(|b| b.is_ascii_hexdigit())
        || !d.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(NodeProbeError::InvalidPciId(raw.to_string()));
    }
    let v_low = v.to_ascii_lowercase();
    let d_low = d.to_ascii_lowercase();
    let full = format!("{v_low}:{d_low}");
    Ok((v_low, full))
}

/// Normalizes an NVML PCI device identifier, accepting either `<4hex>:<4hex>` or NVML's combined
/// 32-bit `0x<device4><vendor4>` format (`nvmlPciInfo_t.pciDeviceId` / `nvidia-smi --query-gpu=pci.device_id`).
pub fn parse_nvml_pci_id(raw: &str) -> Result<(String, String), NodeProbeError> {
    let trimmed = raw.trim();
    if trimmed.contains(':') {
        return parse_pci_id(trimmed);
    }
    if let Some(hex8) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        && hex8.len() == 8
        && hex8.bytes().all(|b| b.is_ascii_hexdigit())
    {
        let device = hex8[0..4].to_ascii_lowercase();
        let vendor = hex8[4..8].to_ascii_lowercase();
        let full = format!("{vendor}:{device}");
        return Ok((vendor, full));
    }
    Err(NodeProbeError::InvalidPciId(raw.to_string()))
}

fn strip_hex_prefix(s: &str) -> &str {
    s.strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s)
}

const fn expected_pci_vendor_prefix(vendor: GpuVendor) -> &'static str {
    match vendor {
        GpuVendor::Amd => "1002",
        GpuVendor::Intel => "8086",
        GpuVendor::Nvidia => "10de",
    }
}

const fn default_device_resource(vendor: GpuVendor) -> &'static str {
    match vendor {
        GpuVendor::Amd => "amd.com/gpu",
        GpuVendor::Intel => "gpu.intel.com/i915",
        GpuVendor::Nvidia => "nvidia.com/gpu",
    }
}

fn default_runtime_class(vendor: GpuVendor) -> Option<String> {
    match vendor {
        GpuVendor::Nvidia => Some("nvidia".to_string()),
        GpuVendor::Amd | GpuVendor::Intel => None,
    }
}

/// Parses `MemTotal:` in `/proc/meminfo` (`kB`, i.e., KiB = 1024 bytes) into bytes.
pub fn parse_proc_memtotal_bytes(meminfo: &str) -> Result<u64, NodeProbeError> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let mut parts = rest.split_ascii_whitespace();
            let Some(num_str) = parts.next() else {
                return Err(NodeProbeError::InvalidMeminfo("missing value".to_string()));
            };
            let kib = num_str.parse::<u64>().map_err(|err| {
                NodeProbeError::InvalidMeminfo(format!("bad integer `{num_str}`: {err}"))
            })?;
            if kib == 0 {
                return Err(NodeProbeError::InvalidMeminfo(
                    "MemTotal must be > 0".to_string(),
                ));
            }
            let unit = parts.next().unwrap_or("kB");
            if unit != "kB" {
                return Err(NodeProbeError::InvalidMeminfo(format!(
                    "unexpected unit `{unit}` (expected `kB`)"
                )));
            }
            return kib.checked_mul(1024).ok_or_else(|| {
                NodeProbeError::InvalidMeminfo("MemTotal byte count overflowed u64".to_string())
            });
        }
    }
    Err(NodeProbeError::InvalidMeminfo(
        "MemTotal line not found".to_string(),
    ))
}

/// Parses a positive Kubernetes `Quantity` string (`Ki`..`Ei`, `m`, `k`..`E`, fractional, or scientific `e`/`E`) into bytes.
///
/// Accepts an optional leading `'+'`; rejects zero, negative values, malformed strings, and values overflowing `u64`.
#[must_use]
pub fn parse_k8s_memory_quantity(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return None;
    }
    let s = match trimmed.strip_prefix('+') {
        Some(rest)
            if rest
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_digit() || b == b'.') =>
        {
            rest
        }
        Some(_) => return None,
        None => trimmed,
    };

    let binary_suffixes: &[(&str, u128)] = &[
        ("Ki", 1024),
        ("Mi", 1024_u128.pow(2)),
        ("Gi", 1024_u128.pow(3)),
        ("Ti", 1024_u128.pow(4)),
        ("Pi", 1024_u128.pow(5)),
        ("Ei", 1024_u128.pow(6)),
    ];
    for &(suf, mult) in binary_suffixes {
        if let Some(num_part) = s.strip_suffix(suf) {
            return eval_decimal_significand(num_part, mult, 0);
        }
    }

    let decimal_suffixes: &[(&str, i32)] = &[
        ("m", -3),
        ("k", 3),
        ("M", 6),
        ("G", 9),
        ("T", 12),
        ("P", 15),
        ("E", 18),
    ];
    for &(suf, exp10) in decimal_suffixes {
        if let Some(num_part) = s.strip_suffix(suf)
            && !num_part.contains(['e', 'E'])
        {
            return eval_decimal_significand(num_part, 1, exp10);
        }
    }

    if let Some((num_part, exp_part)) = s.split_once(['e', 'E']) {
        let exp10 = exp_part.parse::<i32>().ok()?;
        return eval_decimal_significand(num_part, 1, exp10);
    }

    eval_decimal_significand(s, 1, 0)
}

/// Parses a positive Kubernetes CPU `Quantity` string (for example `"500m"`, `"12"`, `"0.5"`, `"2k"`)
/// into exact integer millicores (`1..=i64::MAX as u64`), rejecting zero, negative, sub-millicore
/// fractions (`"0.1m"`, `"0.0001"`), and invalid combinations such as `"1e3m"`.
#[must_use]
pub fn parse_k8s_cpu_millicores(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return None;
    }
    let s = match trimmed.strip_prefix('+') {
        Some(rest)
            if rest
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_digit() || b == b'.') =>
        {
            rest
        }
        Some(_) => return None,
        None => trimmed,
    };

    let binary_suffixes: &[(&str, u128)] = &[
        ("Ki", 1024),
        ("Mi", 1024_u128.pow(2)),
        ("Gi", 1024_u128.pow(3)),
        ("Ti", 1024_u128.pow(4)),
        ("Pi", 1024_u128.pow(5)),
        ("Ei", 1024_u128.pow(6)),
    ];
    let (num_part, binary_mult, exp10) = if let Some((n, mult)) = binary_suffixes
        .iter()
        .find_map(|&(suf, m)| s.strip_suffix(suf).map(|n| (n, m)))
    {
        (n, mult, 3_i32)
    } else {
        let decimal_suffixes: &[(&str, i32)] = &[
            ("m", -3),
            ("k", 3),
            ("M", 6),
            ("G", 9),
            ("T", 12),
            ("P", 15),
            ("E", 18),
        ];
        if let Some((n, suf_exp)) = decimal_suffixes
            .iter()
            .find_map(|&(suf, e)| s.strip_suffix(suf).map(|n| (n, e)))
        {
            (n, 1_u128, suf_exp.checked_add(3)?)
        } else if let Some((n, exp_part)) = s.split_once(['e', 'E']) {
            let parsed_exp = exp_part.parse::<i32>().ok()?;
            (n, 1_u128, parsed_exp.checked_add(3)?)
        } else {
            (s, 1_u128, 3_i32)
        }
    };

    let millis = eval_exact_decimal_significand(num_part, binary_mult, exp10)?;
    (millis <= i64::MAX as u64).then_some(millis)
}

fn eval_exact_decimal_significand(num_part: &str, binary_mult: u128, exp10: i32) -> Option<u64> {
    if num_part.is_empty() {
        return None;
    }
    let (int_str, frac_str) = match num_part.split_once('.') {
        Some((i, f)) => (i, f),
        None => (num_part, ""),
    };
    if int_str.is_empty() && frac_str.is_empty() {
        return None;
    }
    if !int_str.bytes().all(|b| b.is_ascii_digit()) || !frac_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let frac_trimmed = frac_str.trim_end_matches('0');
    let frac_len = i32::try_from(frac_trimmed.len()).ok()?;
    let combined_digits = format!("{int_str}{frac_trimmed}");
    let trimmed_digits = combined_digits.trim_start_matches('0');
    if trimmed_digits.is_empty() {
        return None;
    }
    let significand = trimmed_digits.parse::<u128>().ok()?;
    let net_exp10 = exp10.checked_sub(frac_len)?;
    let scaled = significand.checked_mul(binary_mult)?;
    let val_u128 = if net_exp10 >= 0 {
        let pow = u32::try_from(net_exp10).ok()?;
        let factor = 10_u128.checked_pow(pow)?;
        scaled.checked_mul(factor)?
    } else {
        let pow = u32::try_from(net_exp10.checked_neg()?).ok()?;
        let divisor = 10_u128.checked_pow(pow)?;
        if !scaled.is_multiple_of(divisor) {
            return None;
        }
        scaled / divisor
    };
    if val_u128 == 0 {
        return None;
    }
    u64::try_from(val_u128).ok()
}

fn eval_decimal_significand(num_part: &str, binary_mult: u128, exp10: i32) -> Option<u64> {
    if num_part.is_empty() {
        return None;
    }
    let (int_str, frac_str) = match num_part.split_once('.') {
        Some((i, f)) => (i, f),
        None => (num_part, ""),
    };
    if int_str.is_empty() && frac_str.is_empty() {
        return None;
    }
    if !int_str.bytes().all(|b| b.is_ascii_digit()) || !frac_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let frac_trimmed = frac_str.trim_end_matches('0');
    let frac_len = i32::try_from(frac_trimmed.len()).ok()?;
    let combined_digits = format!("{int_str}{frac_trimmed}");
    let trimmed_digits = combined_digits.trim_start_matches('0');
    if trimmed_digits.is_empty() {
        return None;
    }
    let significand = trimmed_digits.parse::<u128>().ok()?;
    let net_exp10 = exp10.checked_sub(frac_len)?;

    let scaled = significand.checked_mul(binary_mult)?;
    let bytes_u128 = if net_exp10 >= 0 {
        let pow = u32::try_from(net_exp10).ok()?;
        let factor = 10_u128.checked_pow(pow)?;
        scaled.checked_mul(factor)?
    } else {
        let pow = u32::try_from(net_exp10.checked_neg()?).ok()?;
        let divisor = 10_u128.checked_pow(pow)?;
        scaled / divisor
    };
    if bytes_u128 == 0 {
        return None;
    }
    u64::try_from(bytes_u128).ok()
}

/// Structured one-line JSON payload emitted by `fwe probe-node` (carrying `DeviceCapabilities` and `order_id`).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct NodeProbeReport {
    /// CPU architecture of the probed node.
    pub arch: NodeArch,
    /// Accelerator hardware vendor.
    pub vendor: GpuVendor,
    /// Probed kernel GPU driver (`amdgpu`, `xe`, or `nvidia`).
    pub driver: GpuDriver,
    /// Normalized `<vendor>:<device>` PCI identifier.
    pub pci_id: String,
    /// Hardware device / ISA name (`DeviceCapabilities::name`, for example `gfx1151`).
    pub device_name: String,
    /// Backend arithmetic order identifier (`ieee-lane32@v1`, `cuda-mmvq-fourwarp-fastmath@...`).
    pub order_id: String,
    /// OS-visible host RAM in bytes.
    pub system_memory_bytes: u64,
    /// Device VRAM pool (or unified APU BIOS carve-out) in bytes; `None` on Intel `xe` iGPUs.
    #[serde(default)]
    pub vram_bytes: Option<u64>,
    /// AMD `mem_info_gtt_total` GTT aperture in bytes; `None` on `xe` and `nvidia`.
    #[serde(default)]
    pub gtt_bytes: Option<u64>,
    /// OS virtual memory page size in bytes (`getconf PAGESIZE`).
    pub page_size_bytes: u64,
    /// Sustained accelerator streaming read bandwidth in GB/s (`DeviceCapabilities::sustained_bandwidth_gbps`).
    #[serde(default)]
    pub gpu_bandwidth_gbps: Option<f64>,
    /// Sustained host CPU streaming read bandwidth in GB/s.
    #[serde(default)]
    pub cpu_bandwidth_gbps: Option<f64>,
    /// On-chip shared memory / SRAM per compute unit in bytes (`DeviceCapabilities::on_chip_sram_bytes`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_chip_sram_bytes: Option<u64>,
    /// Quantisation weight formats natively supported by the device (`DeviceCapabilities::supported_formats`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supported_formats: Vec<String>,
    /// RFC 3339 timestamp when the bandwidth measurement completed.
    #[serde(default)]
    pub measured_at: Option<String>,
}

fn validate_page_size(page_size: u64) -> Result<(), NodeProbeError> {
    if page_size < 4096 || !page_size.is_power_of_two() {
        return Err(NodeProbeError::InvalidPageSize(page_size));
    }
    Ok(())
}

fn validate_bandwidth(field: &'static str, val: Option<f64>) -> Result<f64, NodeProbeError> {
    match val {
        None => Ok(0.0),
        Some(v) if v.is_finite() && v >= 0.0 => Ok(if v == 0.0 { 0.0 } else { v }),
        Some(v) => Err(NodeProbeError::InvalidBandwidth {
            field,
            detail: format!("must be finite and non-negative, got {v}"),
        }),
    }
}

fn validate_optional_rfc3339(ts: Option<&str>) -> Result<(), NodeProbeError> {
    if let Some(raw) = ts {
        let _ = raw
            .parse::<Timestamp>()
            .map_err(|_| NodeProbeError::InvalidTimestamp(raw.to_string()))?;
    }
    Ok(())
}

fn validate_and_normalize_probe_report(
    mut report: NodeProbeReport,
) -> Result<NodeProbeReport, NodeProbeError> {
    validate_page_size(report.page_size_bytes)?;
    if report.system_memory_bytes == 0 {
        return Err(NodeProbeError::InvalidMeminfo(
            "system_memory_bytes must be > 0".to_string(),
        ));
    }
    let (v_prefix, normalized_pci) = match report.vendor {
        GpuVendor::Nvidia => parse_nvml_pci_id(&report.pci_id)?,
        GpuVendor::Amd | GpuVendor::Intel => parse_pci_id(&report.pci_id)?,
    };
    if v_prefix != expected_pci_vendor_prefix(report.vendor) {
        return Err(NodeProbeError::InvalidPciId(format!(
            "{} does not match vendor {:?}",
            report.pci_id, report.vendor
        )));
    }
    report.pci_id = normalized_pci;

    let trimmed_name = report.device_name.trim().to_string();
    if trimmed_name.is_empty() {
        return Err(NodeProbeError::InvalidDriverPayload {
            driver: report.driver,
            detail: "device_name must be non-empty".to_string(),
        });
    }
    report.device_name = trimmed_name;

    let trimmed_order = report.order_id.trim().to_string();
    if trimmed_order.is_empty() {
        return Err(NodeProbeError::InvalidDriverPayload {
            driver: report.driver,
            detail: "order_id must be non-empty".to_string(),
        });
    }
    report.order_id = trimmed_order;

    match (report.vendor, report.driver) {
        (GpuVendor::Amd, GpuDriver::Amdgpu) => {
            if report.vram_bytes.is_none() || report.gtt_bytes.is_none() {
                return Err(NodeProbeError::InvalidDriverPayload {
                    driver: report.driver,
                    detail: "amdgpu probe requires both vram_bytes and gtt_bytes".to_string(),
                });
            }
        }
        (GpuVendor::Intel, GpuDriver::Xe) => {
            if report.vram_bytes.is_some() || report.gtt_bytes.is_some() {
                return Err(NodeProbeError::InvalidDriverPayload {
                    driver: report.driver,
                    detail: "Intel xe iGPU sysfs probe has no local mem_info_* pools".to_string(),
                });
            }
        }
        (GpuVendor::Nvidia, GpuDriver::Nvidia) => {
            if report.vram_bytes == Some(0) || report.gtt_bytes.is_some() {
                return Err(NodeProbeError::InvalidDriverPayload {
                    driver: report.driver,
                    detail: "NVIDIA NVML probe requires positive vram_bytes (or null on unified-memory UMA) and no gtt_bytes"
                        .to_string(),
                });
            }
        }
        (vendor, driver) => {
            return Err(NodeProbeError::InvalidDriverPayload {
                driver,
                detail: format!("driver {driver:?} does not belong to vendor {vendor:?}"),
            });
        }
    }

    let gpu_bw = validate_bandwidth("gpu_bandwidth_gbps", report.gpu_bandwidth_gbps)?;
    let cpu_bw = validate_bandwidth("cpu_bandwidth_gbps", report.cpu_bandwidth_gbps)?;
    if report.gpu_bandwidth_gbps.is_some() {
        report.gpu_bandwidth_gbps = Some(gpu_bw);
    }
    if report.cpu_bandwidth_gbps.is_some() {
        report.cpu_bandwidth_gbps = Some(cpu_bw);
    }
    validate_optional_rfc3339(report.measured_at.as_deref())?;
    Ok(report)
}

fn deserialize_json_or_last_object_line<T>(json_text: &str) -> Result<T, NodeProbeError>
where
    T: serde::de::DeserializeOwned,
{
    let trimmed = json_text.trim();
    match serde_json::from_str::<T>(trimmed) {
        Ok(parsed) => Ok(parsed),
        Err(primary_err) => {
            if trimmed.contains('\n') {
                for line in trimmed
                    .lines()
                    .rev()
                    .map(str::trim)
                    .filter(|l| l.starts_with('{') && l.ends_with('}'))
                {
                    if let Ok(parsed) = serde_json::from_str::<T>(line) {
                        return Ok(parsed);
                    }
                }
            }
            Err(NodeProbeError::InvalidJson(primary_err.to_string()))
        }
    }
}

/// Parses and validates a JSON report emitted by `fwe probe-node` (tolerating diagnostic `stderr` lines
/// merged into container logs ahead of or behind the single JSON report line).
pub fn parse_probe_report_json(json_text: &str) -> Result<NodeProbeReport, NodeProbeError> {
    let report: NodeProbeReport = deserialize_json_or_last_object_line(json_text)?;
    validate_and_normalize_probe_report(report)
}

/// Raw NVML device query fields captured from an NVIDIA node.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct NvmlDeviceSnapshot {
    /// PCI identifier (`10de:<4hex>` or NVML `0x<device4>10DE`).
    pub pci_id: String,
    /// NVML product name.
    pub name: String,
    /// Total device memory reported by `nvmlDeviceGetMemoryInfo` in bytes (`None` on unified-memory UMA where NVML returns `NotSupported`).
    #[serde(default)]
    pub memory_total_bytes: Option<u64>,
    /// Optional NVIDIA kernel driver version string.
    #[serde(default)]
    pub driver_version: Option<String>,
}

/// Raw host sysfs (`/sys/class/drm/card*/device`) + `/proc/meminfo` (or NVML) snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct RawHostProbeFixture {
    /// Node CPU architecture (`amd64` or `arm64`).
    pub arch: NodeArch,
    /// OS virtual memory page size in bytes.
    pub page_size_bytes: u64,
    /// Contents of `/proc/meminfo`.
    pub proc_meminfo: String,
    /// Contents of `/sys/class/drm/cardN/device/uevent`.
    #[serde(default)]
    pub drm_uevent: Option<String>,
    /// Optional contents of `/sys/class/drm/cardN/device/vendor`.
    #[serde(default)]
    pub drm_vendor: Option<String>,
    /// Optional contents of `/sys/class/drm/cardN/device/device`.
    #[serde(default)]
    pub drm_device: Option<String>,
    /// Optional contents of `/sys/class/drm/cardN/device/mem_info_vram_total` (`amdgpu`).
    #[serde(default)]
    pub mem_info_vram_total: Option<String>,
    /// Optional contents of `/sys/class/drm/cardN/device/mem_info_gtt_total` (`amdgpu`).
    #[serde(default)]
    pub mem_info_gtt_total: Option<String>,
    /// Directory entries observed inside `/sys/class/drm/cardN/device`.
    #[serde(default)]
    pub drm_entries: Vec<String>,
    /// Optional NVML device query result (`nvidia`).
    #[serde(default)]
    pub nvml_device: Option<NvmlDeviceSnapshot>,
}

/// Scans `<sys_root>/class/drm/card<N>/device` and `proc_meminfo_path` into a [`RawHostProbeFixture`],
/// selecting the first DRM card bound to a supported accelerator driver (`amdgpu` or `xe`) in numeric
/// card order (skipping BMC / framebuffer display drivers such as `ast` or `simpledrm`).
pub fn read_drm_sysfs_snapshot(
    sys_root: &Path,
    proc_meminfo_path: &Path,
    arch: NodeArch,
    page_size_bytes: u64,
) -> Result<RawHostProbeFixture, NodeProbeError> {
    validate_page_size(page_size_bytes)?;
    let proc_meminfo =
        fs::read_to_string(proc_meminfo_path).map_err(|err| NodeProbeError::SysfsIo {
            path: proc_meminfo_path.display().to_string(),
            detail: err.to_string(),
        })?;
    let drm_dir = sys_root.join("class").join("drm");
    let read_dir = fs::read_dir(&drm_dir).map_err(|err| NodeProbeError::SysfsIo {
        path: drm_dir.display().to_string(),
        detail: err.to_string(),
    })?;

    let mut cards: Vec<(u32, std::path::PathBuf)> = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|err| NodeProbeError::SysfsIo {
            path: drm_dir.display().to_string(),
            detail: err.to_string(),
        })?;
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if let Some(digits) = name.strip_prefix("card")
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && let Ok(idx) = digits.parse::<u32>()
        {
            cards.push((idx, entry.path().join("device")));
        }
    }
    cards.sort_by_key(|(idx, _)| *idx);

    for (_idx, dev_dir) in cards {
        let uevent_path = dev_dir.join("uevent");
        let Ok(uevent) = fs::read_to_string(&uevent_path) else {
            continue;
        };
        let driver = uevent
            .lines()
            .find_map(|line| line.strip_prefix("DRIVER=").map(str::trim));
        if !matches!(driver, Some("amdgpu" | "xe")) {
            continue;
        }
        let drm_vendor = fs::read_to_string(dev_dir.join("vendor")).ok();
        let drm_device = fs::read_to_string(dev_dir.join("device")).ok();
        let mem_info_vram_total = fs::read_to_string(dev_dir.join("mem_info_vram_total")).ok();
        let mem_info_gtt_total = fs::read_to_string(dev_dir.join("mem_info_gtt_total")).ok();

        let mut drm_entries = Vec::new();
        if let Ok(entries) = fs::read_dir(&dev_dir) {
            for item in entries.flatten() {
                if let Some(s) = item.file_name().to_str() {
                    drm_entries.push(s.to_string());
                }
            }
        }
        drm_entries.sort();

        return Ok(RawHostProbeFixture {
            arch,
            page_size_bytes,
            proc_meminfo,
            drm_uevent: Some(uevent),
            drm_vendor,
            drm_device,
            mem_info_vram_total,
            mem_info_gtt_total,
            drm_entries,
            nvml_device: None,
        });
    }

    Err(NodeProbeError::SysfsIo {
        path: drm_dir.display().to_string(),
        detail: "no DRM card bound to `amdgpu` or `xe` found".to_string(),
    })
}

/// Parses a raw sysfs (`amdgpu`, `xe`) or NVML (`nvidia`) JSON snapshot into [`FweNodeStatus`].
pub fn parse_raw_host_probe_json(json_text: &str) -> Result<FweNodeStatus, NodeProbeError> {
    let raw: RawHostProbeFixture = deserialize_json_or_last_object_line(json_text)?;
    status_from_raw_host_probe(&raw, None, None)
}

/// Converts a [`RawHostProbeFixture`] into a validated `Probed=True` [`FweNodeStatus`].
pub fn status_from_raw_host_probe(
    raw: &RawHostProbeFixture,
    generation: Option<i64>,
    transition_time: Option<Timestamp>,
) -> Result<FweNodeStatus, NodeProbeError> {
    validate_page_size(raw.page_size_bytes)?;
    let system_bytes = parse_proc_memtotal_bytes(&raw.proc_meminfo)?;
    let ts_str = transition_time.map(|t| t.to_string());

    if let Some(nvml) = &raw.nvml_device {
        let (v_prefix, pci_id) = parse_nvml_pci_id(&nvml.pci_id)?;
        if v_prefix != "10de" {
            return Err(NodeProbeError::InvalidPciId(nvml.pci_id.clone()));
        }
        if nvml.memory_total_bytes == Some(0) || nvml.name.trim().is_empty() {
            return Err(NodeProbeError::InvalidDriverPayload {
                driver: GpuDriver::Nvidia,
                detail: "NVML device name must be non-empty and memory_total_bytes cannot be zero"
                    .to_string(),
            });
        }
        return Ok(FweNodeStatus {
            arch: Some(raw.arch),
            vendor: Some(GpuVendor::Nvidia),
            driver: Some(GpuDriver::Nvidia),
            device: Some(NodeDeviceInfo {
                pci_id: Some(pci_id),
                name: Some(nvml.name.trim().to_string()),
                order_id: None,
            }),
            memory: Some(NodeMemoryInfo {
                system_bytes,
                vram_bytes: nvml.memory_total_bytes,
                gtt_bytes: None,
                page_size: Some(raw.page_size_bytes),
            }),
            bandwidth: Some(NodeBandwidthInfo {
                gpu_gbps: 0.0,
                cpu_gbps: 0.0,
                measured_at: None,
            }),
            device_resource: Some(default_device_resource(GpuVendor::Nvidia).to_string()),
            runtime_class_name: default_runtime_class(GpuVendor::Nvidia),
            last_probed_at: ts_str.clone(),
            last_probe_job_uid: None,
            conditions: vec![Condition {
                type_: CONDITION_PROBED.to_string(),
                status: ConditionStatus::True,
                reason: "ProbeSucceeded".to_string(),
                message: "Probed NVIDIA device memory via NVML".to_string(),
                observed_generation: generation,
                last_transition_time: ts_str,
            }],
        });
    }

    let uevent = raw.drm_uevent.as_deref().unwrap_or("");
    let mut driver_name: Option<&str> = None;
    let mut uevent_pci: Option<&str> = None;
    for line in uevent.lines() {
        if let Some(d) = line.strip_prefix("DRIVER=") {
            driver_name = Some(d.trim());
        } else if let Some(p) = line.strip_prefix("PCI_ID=") {
            uevent_pci = Some(p.trim());
        }
    }

    let driver = match driver_name {
        Some("amdgpu") => GpuDriver::Amdgpu,
        Some("xe") => GpuDriver::Xe,
        Some(other) => {
            return Err(NodeProbeError::InvalidJson(format!(
                "unsupported DRM uevent DRIVER `{other}` (expected `amdgpu` or `xe`)"
            )));
        }
        None => {
            return Err(NodeProbeError::InvalidJson(
                "missing DRIVER= in drm_uevent and no nvml_device present".to_string(),
            ));
        }
    };

    let pci_source = match uevent_pci {
        Some(p) => p.to_string(),
        None => format!(
            "{}:{}",
            raw.drm_vendor.as_deref().unwrap_or("").trim(),
            raw.drm_device.as_deref().unwrap_or("").trim()
        ),
    };
    let (v_prefix, pci_id) = parse_pci_id(&pci_source)?;

    match driver {
        GpuDriver::Amdgpu => {
            if v_prefix != "1002" {
                return Err(NodeProbeError::InvalidPciId(pci_id));
            }
            let parse_sysfs_u64 = |opt: Option<&str>, file: &str| -> Result<u64, NodeProbeError> {
                let s = opt
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| NodeProbeError::InvalidDriverPayload {
                        driver: GpuDriver::Amdgpu,
                        detail: format!("missing sysfs `{file}`"),
                    })?;
                s.parse::<u64>()
                    .map_err(|err| NodeProbeError::InvalidDriverPayload {
                        driver: GpuDriver::Amdgpu,
                        detail: format!("invalid `{file}` integer `{s}`: {err}"),
                    })
            };
            let vram = parse_sysfs_u64(raw.mem_info_vram_total.as_deref(), "mem_info_vram_total")?;
            let gtt = parse_sysfs_u64(raw.mem_info_gtt_total.as_deref(), "mem_info_gtt_total")?;
            Ok(FweNodeStatus {
                arch: Some(raw.arch),
                vendor: Some(GpuVendor::Amd),
                driver: Some(GpuDriver::Amdgpu),
                device: Some(NodeDeviceInfo {
                    pci_id: Some(pci_id),
                    name: None,
                    order_id: None,
                }),
                memory: Some(NodeMemoryInfo {
                    system_bytes,
                    vram_bytes: Some(vram),
                    gtt_bytes: Some(gtt),
                    page_size: Some(raw.page_size_bytes),
                }),
                bandwidth: Some(NodeBandwidthInfo {
                    gpu_gbps: 0.0,
                    cpu_gbps: 0.0,
                    measured_at: None,
                }),
                device_resource: Some(default_device_resource(GpuVendor::Amd).to_string()),
                runtime_class_name: default_runtime_class(GpuVendor::Amd),
                last_probed_at: ts_str.clone(),
                last_probe_job_uid: None,
                conditions: vec![Condition {
                    type_: CONDITION_PROBED.to_string(),
                    status: ConditionStatus::True,
                    reason: "ProbeSucceeded".to_string(),
                    message: "Probed amdgpu VRAM and GTT pools from sysfs".to_string(),
                    observed_generation: generation,
                    last_transition_time: ts_str,
                }],
            })
        }
        GpuDriver::Xe => {
            if v_prefix != "8086" {
                return Err(NodeProbeError::InvalidPciId(pci_id));
            }
            if raw.mem_info_vram_total.is_some()
                || raw.mem_info_gtt_total.is_some()
                || raw.drm_entries.iter().any(|e| e.starts_with("mem_info_"))
            {
                return Err(NodeProbeError::InvalidDriverPayload {
                    driver: GpuDriver::Xe,
                    detail: "unexpected mem_info_* sysfs files on Intel xe iGPU".to_string(),
                });
            }
            Ok(FweNodeStatus {
                arch: Some(raw.arch),
                vendor: Some(GpuVendor::Intel),
                driver: Some(GpuDriver::Xe),
                device: Some(NodeDeviceInfo {
                    pci_id: Some(pci_id),
                    name: None,
                    order_id: None,
                }),
                memory: Some(NodeMemoryInfo {
                    system_bytes,
                    vram_bytes: None,
                    gtt_bytes: None,
                    page_size: Some(raw.page_size_bytes),
                }),
                bandwidth: Some(NodeBandwidthInfo {
                    gpu_gbps: 0.0,
                    cpu_gbps: 0.0,
                    measured_at: None,
                }),
                device_resource: Some(default_device_resource(GpuVendor::Intel).to_string()),
                runtime_class_name: default_runtime_class(GpuVendor::Intel),
                last_probed_at: ts_str.clone(),
                last_probe_job_uid: None,
                conditions: vec![Condition {
                    type_: CONDITION_PROBED.to_string(),
                    status: ConditionStatus::True,
                    reason: "ProbeSucceeded".to_string(),
                    message: "Probed Intel xe iGPU sysfs topology (shared system memory)"
                        .to_string(),
                    observed_generation: generation,
                    last_transition_time: ts_str,
                }],
            })
        }
        GpuDriver::Nvidia => Err(NodeProbeError::InvalidDriverPayload {
            driver: GpuDriver::Nvidia,
            detail: "NVIDIA probe uses NVML snapshot rather than DRM mem_info sysfs".to_string(),
        }),
    }
}

/// Returns whether `node` has a GPU NFD/device-plugin label, positive GPU resource, or is named in `referenced_nodes`.
#[must_use]
pub fn should_track_node(node: &Node, referenced_nodes: &BTreeSet<String>) -> bool {
    if let Some(name) = node.metadata.name.as_deref()
        && referenced_nodes.contains(name)
    {
        return true;
    }
    detect_vendor_from_node(node).is_some()
}

fn node_has_positive_allocatable(node: &Node, resource: &str) -> bool {
    let st = node.status.as_ref();
    let map = st
        .and_then(|s| s.allocatable.as_ref())
        .or_else(|| st.and_then(|s| s.capacity.as_ref()));
    map.and_then(|m| m.get(resource))
        .is_some_and(|q| parse_k8s_memory_quantity(&q.0).is_some())
}

fn node_has_gpu_hardware_capacity(node: &Node, resource: &str) -> bool {
    let check_map = |map: Option<&BTreeMap<String, Quantity>>| {
        map.and_then(|m| m.get(resource))
            .is_some_and(|q| parse_k8s_memory_quantity(&q.0).is_some())
    };
    let st = node.status.as_ref();
    check_map(st.and_then(|s| s.allocatable.as_ref()))
        || check_map(st.and_then(|s| s.capacity.as_ref()))
}

fn detect_advertised_device_resource(node: &Node, vendor: Option<GpuVendor>) -> Option<String> {
    let candidates: &[&str] = match vendor {
        Some(GpuVendor::Nvidia) => &["nvidia.com/gpu"],
        Some(GpuVendor::Amd) => &["amd.com/gpu"],
        Some(GpuVendor::Intel) => &["gpu.intel.com/i915", "gpu.intel.com/xe"],
        None => &[
            "nvidia.com/gpu",
            "amd.com/gpu",
            "gpu.intel.com/i915",
            "gpu.intel.com/xe",
        ],
    };
    for &candidate in candidates {
        if node_has_positive_allocatable(node, candidate) {
            return Some(candidate.to_string());
        }
    }
    None
}

fn detect_vendor_from_node(node: &Node) -> Option<GpuVendor> {
    let labels = node.metadata.labels.as_ref();
    let label_true = |key: &str| {
        labels
            .and_then(|m| m.get(key))
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    };

    if label_true("nvidia.com/gpu.present")
        || label_true("feature.node.kubernetes.io/pci-10de.present")
        || label_true("feature.node.kubernetes.io/pci-0300_10de.present")
        || label_true("feature.node.kubernetes.io/pci-0302_10de.present")
        || node_has_gpu_hardware_capacity(node, "nvidia.com/gpu")
    {
        Some(GpuVendor::Nvidia)
    } else if label_true("feature.node.kubernetes.io/amd-gpu")
        || label_true("amd.feature.node.kubernetes.io/gpu")
        || label_true("amd_gpu")
        || label_true("feature.node.kubernetes.io/pci-1002.present")
        || label_true("feature.node.kubernetes.io/pci-0300_1002.present")
        || label_true("feature.node.kubernetes.io/pci-0380_1002.present")
        || node_has_gpu_hardware_capacity(node, "amd.com/gpu")
    {
        Some(GpuVendor::Amd)
    } else if label_true("intel.feature.node.kubernetes.io/gpu")
        || label_true("feature.node.kubernetes.io/pci-0300_8086.present")
        || label_true("feature.node.kubernetes.io/pci-0380_8086.present")
        || node_has_gpu_hardware_capacity(node, "gpu.intel.com/i915")
        || node_has_gpu_hardware_capacity(node, "gpu.intel.com/xe")
    {
        Some(GpuVendor::Intel)
    } else {
        None
    }
}

/// Builds an unprobed [`FweNodeStatus`] snapshot purely from Kubernetes `Node` / NFD labels and capacity.
#[must_use]
pub fn status_from_node_labels(
    node: &Node,
    generation: Option<i64>,
    transition_time: Option<Timestamp>,
) -> FweNodeStatus {
    let labels = node.metadata.labels.as_ref();
    let arch = labels
        .and_then(|m| m.get("kubernetes.io/arch"))
        .and_then(|a| match a.as_str() {
            "amd64" => Some(NodeArch::Amd64),
            "arm64" => Some(NodeArch::Arm64),
            _ => None,
        });
    let vendor = detect_vendor_from_node(node);
    let driver = match vendor {
        Some(GpuVendor::Amd) => Some(GpuDriver::Amdgpu),
        Some(GpuVendor::Nvidia) => Some(GpuDriver::Nvidia),
        Some(GpuVendor::Intel) | None => None,
    };
    let memory = node
        .status
        .as_ref()
        .and_then(|s| s.capacity.as_ref())
        .and_then(|c| c.get("memory"))
        .and_then(|q| parse_k8s_memory_quantity(&q.0))
        .map(|system_bytes| NodeMemoryInfo {
            system_bytes,
            vram_bytes: None,
            gtt_bytes: None,
            page_size: None,
        });

    FweNodeStatus {
        arch,
        vendor,
        driver,
        device: None,
        memory,
        bandwidth: Some(NodeBandwidthInfo {
            gpu_gbps: 0.0,
            cpu_gbps: 0.0,
            measured_at: None,
        }),
        device_resource: detect_advertised_device_resource(node, vendor),
        runtime_class_name: vendor.and_then(default_runtime_class),
        last_probed_at: None,
        last_probe_job_uid: None,
        conditions: vec![Condition {
            type_: CONDITION_PROBED.to_string(),
            status: ConditionStatus::False,
            reason: "NoProbeYet".to_string(),
            message: "Awaiting node hardware probe Job output".to_string(),
            observed_generation: generation,
            last_transition_time: transition_time.map(|t| t.to_string()),
        }],
    }
}

/// Converts a [`NodeProbeReport`] (from `fwe probe-node`) into a validated `Probed=True` [`FweNodeStatus`].
pub fn status_from_probe_report(
    report: &NodeProbeReport,
    generation: Option<i64>,
    fallback_now: Option<Timestamp>,
) -> Result<FweNodeStatus, NodeProbeError> {
    let normalized = validate_and_normalize_probe_report(report.clone())?;
    let gpu_gbps = validate_bandwidth("gpu_bandwidth_gbps", normalized.gpu_bandwidth_gbps)?;
    let cpu_gbps = validate_bandwidth("cpu_bandwidth_gbps", normalized.cpu_bandwidth_gbps)?;
    let transition_time = fallback_now
        .map(|t| t.to_string())
        .or_else(|| normalized.measured_at.clone());
    Ok(FweNodeStatus {
        arch: Some(normalized.arch),
        vendor: Some(normalized.vendor),
        driver: Some(normalized.driver),
        device: Some(NodeDeviceInfo {
            pci_id: Some(normalized.pci_id.clone()),
            name: Some(normalized.device_name.clone()),
            order_id: Some(normalized.order_id.clone()),
        }),
        memory: Some(NodeMemoryInfo {
            system_bytes: normalized.system_memory_bytes,
            vram_bytes: normalized.vram_bytes,
            gtt_bytes: normalized.gtt_bytes,
            page_size: Some(normalized.page_size_bytes),
        }),
        bandwidth: Some(NodeBandwidthInfo {
            gpu_gbps,
            cpu_gbps,
            measured_at: normalized.measured_at,
        }),
        device_resource: Some(default_device_resource(normalized.vendor).to_string()),
        runtime_class_name: default_runtime_class(normalized.vendor),
        last_probed_at: transition_time.clone(),
        last_probe_job_uid: None,
        conditions: vec![Condition {
            type_: CONDITION_PROBED.to_string(),
            status: ConditionStatus::True,
            reason: "ProbeSucceeded".to_string(),
            message: format!(
                "Probed {} ({}) order `{}`",
                normalized.device_name, normalized.pci_id, normalized.order_id
            ),
            observed_generation: generation,
            last_transition_time: transition_time,
        }],
    })
}

fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn is_valid_k8s_label_value(val: &str) -> bool {
    let bytes = val.as_bytes();
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    let first_ok = bytes[0].is_ascii_alphanumeric();
    let last_ok = bytes[bytes.len() - 1].is_ascii_alphanumeric();
    first_ok
        && last_ok
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn sanitize_node_label_value(node_name: &str) -> String {
    if is_valid_k8s_label_value(node_name) {
        return node_name.to_string();
    }
    let sanitized: String = node_name
        .bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' => b as char,
            _ => '-',
        })
        .collect();
    let trimmed = sanitized.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    let hash = fnv1a_u64(node_name.as_bytes());
    if trimmed.is_empty() {
        return format!("node-{hash:016x}");
    }
    let prefix =
        trimmed[..45.min(trimmed.len())].trim_end_matches(|c: char| !c.is_ascii_alphanumeric());
    if prefix.is_empty() {
        format!("node-{hash:016x}")
    } else {
        format!("{prefix}-{hash:016x}")
    }
}

/// Computes the deterministic, collision-free Kubernetes `Job` name (`<= 63` DNS-1123 label chars)
/// for a node probe.
#[must_use]
pub fn probe_job_name(node_name: &str) -> String {
    let sanitized: String = node_name
        .bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'0'..=b'9' | b'-' => b as char,
            b'A'..=b'Z' => (b + 32) as char,
            _ => '-',
        })
        .collect();
    let trimmed = sanitized.trim_matches('-');
    let hash = fnv1a_u64(node_name.as_bytes());
    if trimmed.is_empty() {
        return format!("fwe-probe-{hash:016x}");
    }
    let candidate = format!("fwe-probe-{trimmed}");
    if trimmed == node_name && candidate.len() <= 63 {
        return candidate;
    }
    let prefix = trimmed[..35.min(trimmed.len())].trim_end_matches('-');
    if prefix.is_empty() {
        format!("fwe-probe-{hash:016x}")
    } else {
        format!("fwe-probe-{prefix}-{hash:016x}")
    }
}

fn is_system_node_taint_key(key: &str) -> bool {
    key.starts_with("node.kubernetes.io/") || key.starts_with("node.cloudprovider.kubernetes.io/")
}

fn cluster_node_is_schedulable_for_probe(
    cluster_node: Option<&Node>,
    vendor: Option<GpuVendor>,
) -> bool {
    let (Some(node), Some(vendor)) = (cluster_node, vendor) else {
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
    detect_advertised_device_resource(node, Some(vendor)).is_some()
}

fn build_probe_tolerations(
    vendor: Option<GpuVendor>,
    cluster_node: Option<&Node>,
) -> Vec<Toleration> {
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
            let tol = match &taint.value {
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
            if !out.contains(&tol) {
                out.push(tol);
            }
        }
    }

    let vendor_keys: &[&str] = match vendor {
        Some(GpuVendor::Nvidia) => &["nvidia.com/gpu"],
        Some(GpuVendor::Amd) => &["amd.com/gpu"],
        Some(GpuVendor::Intel) => &["gpu.intel.com/i915", "gpu.intel.com/xe"],
        None => &[],
    };
    for &key in vendor_keys {
        let already_covered = out.iter().any(|t| {
            t.key.as_deref() == Some(key)
                && t.effect.is_none()
                && t.operator.as_deref() == Some("Exists")
        });
        if !already_covered {
            out.push(Toleration {
                key: Some(key.to_string()),
                operator: Some("Exists".to_string()),
                effect: None,
                ..Default::default()
            });
        }
    }
    out
}

/// Builds the opt-in node probe `Job` template (`fwe probe-node`) pinned to `fwe_node` with read-only `/sys`
/// and requesting one advertised `device_resource` unit when present so kubelet injects accelerator devices.
#[must_use]
pub fn build_node_probe_job(
    namespace: &str,
    fwe_node: &FweNode,
    cluster_node: Option<&Node>,
    vendor: Option<GpuVendor>,
    device_resource: Option<&str>,
    active_deadline_secs: Option<i64>,
    image: &str,
) -> Job {
    let node_name = fwe_node.metadata.name.clone().unwrap_or_default();
    let job_name = probe_job_name(&node_name);

    let mut annotations = BTreeMap::new();
    annotations.insert(format!("{API_GROUP}/node-name"), node_name.clone());

    let hostname_matches = cluster_node.is_some_and(|n| {
        n.metadata
            .labels
            .as_ref()
            .and_then(|l| l.get("kubernetes.io/hostname"))
            .is_some_and(|v| v == &node_name)
    });

    let (node_selector, affinity) = if is_valid_k8s_label_value(&node_name) && hostname_matches {
        let mut sel = BTreeMap::new();
        sel.insert("kubernetes.io/hostname".to_string(), node_name.clone());
        (Some(sel), None)
    } else {
        let aff = Affinity {
            node_affinity: Some(NodeAffinity {
                required_during_scheduling_ignored_during_execution: Some(NodeSelector {
                    node_selector_terms: vec![NodeSelectorTerm {
                        match_fields: Some(vec![NodeSelectorRequirement {
                            key: "metadata.name".to_string(),
                            operator: "In".to_string(),
                            values: Some(vec![node_name.clone()]),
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

    let mut labels = BTreeMap::new();
    labels.insert(
        "app.kubernetes.io/managed-by".to_string(),
        "fwe-operator".to_string(),
    );
    labels.insert(
        "app.kubernetes.io/component".to_string(),
        "node-probe".to_string(),
    );
    labels.insert(
        format!("{API_GROUP}/node"),
        sanitize_node_label_value(&node_name),
    );

    let owner_references = fwe_node
        .metadata
        .uid
        .as_ref()
        .filter(|uid| !uid.is_empty())
        .map(|uid| {
            vec![OwnerReference {
                api_version: FweNode::api_version(&()).into_owned(),
                kind: FweNode::kind(&()).into_owned(),
                name: node_name,
                uid: uid.clone(),
                controller: Some(true),
                block_owner_deletion: Some(true),
            }]
        });

    let tolerations = build_probe_tolerations(vendor, cluster_node);

    let container_resources = device_resource.filter(|res| !res.is_empty()).map(|res| {
        let mut map = BTreeMap::new();
        map.insert(res.to_string(), Quantity("1".to_string()));
        ResourceRequirements {
            requests: Some(map.clone()),
            limits: Some(map),
            ..Default::default()
        }
    });

    Job {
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
                    node_selector,
                    affinity,
                    runtime_class_name: vendor.and_then(default_runtime_class),
                    tolerations: if tolerations.is_empty() {
                        None
                    } else {
                        Some(tolerations)
                    },
                    containers: vec![Container {
                        name: PROBE_CONTAINER_NAME.to_string(),
                        image: Some(image.to_string()),
                        args: Some(vec!["probe-node".to_string()]),
                        env: Some(vec![EnvVar {
                            name: "FWE_PROBE_SYSFS_ROOT".to_string(),
                            value: Some("/host-sys".to_string()),
                            ..Default::default()
                        }]),
                        resources: container_resources,
                        security_context: Some(SecurityContext {
                            allow_privilege_escalation: Some(false),
                            ..Default::default()
                        }),
                        volume_mounts: Some(vec![VolumeMount {
                            name: "host-sys".to_string(),
                            mount_path: "/host-sys".to_string(),
                            read_only: Some(true),
                            ..Default::default()
                        }]),
                        ..Default::default()
                    }],
                    volumes: Some(vec![Volume {
                        name: "host-sys".to_string(),
                        host_path: Some(HostPathVolumeSource {
                            path: "/sys".to_string(),
                            type_: Some("Directory".to_string()),
                        }),
                        ..Default::default()
                    }]),
                    ..Default::default()
                }),
            },
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Pure probe-scheduling decision enforcing `spec.probe`, idle-node safety, and the daily cooldown
/// across both successful and failed probe attempts (evaluated against controller-stamped `lastProbedAt` /
/// `lastTransitionTime` first so target-node RTC clock skew cannot re-trigger or lock out probes).
#[must_use]
pub fn should_schedule_probe_job(
    fwe_node: &FweNode,
    node_is_serving: bool,
    now: Timestamp,
    min_interval_secs: i64,
) -> bool {
    if !fwe_node.spec.probe || node_is_serving {
        return false;
    }
    let Some(status) = fwe_node.status.as_ref() else {
        return true;
    };
    if failure_cooldown_active(status, now, min_interval_secs) {
        return false;
    }
    let probed_cond = status
        .conditions
        .iter()
        .find(|c| c.type_ == CONDITION_PROBED);

    let last_success_raw = status
        .last_probed_at
        .as_deref()
        .or_else(|| {
            probed_cond
                .filter(|c| c.status == ConditionStatus::True)
                .and_then(|c| c.last_transition_time.as_deref())
        })
        .or_else(|| {
            probed_cond
                .filter(|c| c.status == ConditionStatus::True)
                .and(status.bandwidth.as_ref())
                .and_then(|b| b.measured_at.as_deref())
        });

    if let Some(raw) = last_success_raw {
        let Ok(probed_at) = raw.parse::<Timestamp>() else {
            return false;
        };
        return now.duration_since(probed_at) >= SignedDuration::from_secs(min_interval_secs);
    }

    true
}

/// Constructs a default cluster-scoped [`FweNode`] object for `node_name`.
#[must_use]
pub fn new_fwe_node(node_name: &str) -> FweNode {
    let mut obj = FweNode::new(node_name, FweNodeSpec::default());
    let mut labels = BTreeMap::new();
    labels.insert(
        "app.kubernetes.io/managed-by".to_string(),
        "fwe-operator".to_string(),
    );
    obj.metadata.labels = Some(labels);
    obj
}

fn new_fwe_node_for_cluster_node(node: &Node, node_name: &str) -> FweNode {
    let mut obj = new_fwe_node(node_name);
    if let Some(uid) = node.metadata.uid.as_ref().filter(|u| !u.is_empty()) {
        obj.metadata.owner_references = Some(vec![OwnerReference {
            api_version: "v1".to_string(),
            kind: "Node".to_string(),
            name: node_name.to_string(),
            uid: uid.clone(),
            controller: Some(true),
            block_owner_deletion: Some(false),
        }]);
    }
    obj
}

fn has_probed_measurements(status: &FweNodeStatus) -> bool {
    status.device.is_some() || status.memory.as_ref().and_then(|m| m.page_size).is_some()
}

fn merge_node_labels_into_status(
    existing: Option<&FweNodeStatus>,
    node: Option<&Node>,
    generation: Option<i64>,
    now: Timestamp,
) -> FweNodeStatus {
    let prev_cond =
        existing.and_then(|st| st.conditions.iter().find(|c| c.type_ == CONDITION_PROBED));

    if let Some(prev) = existing
        && (prev_cond.is_some_and(|c| c.status == ConditionStatus::True)
            || has_probed_measurements(prev))
    {
        let mut merged = prev.clone();
        if let Some(n) = node {
            let snap = status_from_node_labels(n, generation, Some(now));
            if merged.arch.is_none() {
                merged.arch = snap.arch;
            }
            merged.device_resource = detect_advertised_device_resource(n, merged.vendor);
            merged.runtime_class_name = merged.vendor.and_then(default_runtime_class);
        }
        for cond in &mut merged.conditions {
            if cond.type_ == CONDITION_PROBED {
                cond.observed_generation = generation;
            }
        }
        return merged;
    }

    let mut fresh = match node {
        Some(n) => status_from_node_labels(n, generation, Some(now)),
        None => FweNodeStatus {
            conditions: vec![Condition {
                type_: CONDITION_PROBED.to_string(),
                status: ConditionStatus::False,
                reason: "NoProbeYet".to_string(),
                message: "Awaiting node hardware probe Job output".to_string(),
                observed_generation: generation,
                last_transition_time: Some(now.to_string()),
            }],
            ..Default::default()
        },
    };

    if let Some(old_status) = existing {
        fresh.last_probed_at = old_status.last_probed_at.clone();
        fresh.last_probe_job_uid = old_status.last_probe_job_uid.clone();
    }

    if let Some(old_cond) = prev_cond {
        if matches!(old_cond.reason.as_str(), "ProbeFailed" | "ProbeInProgress") {
            let mut preserved = old_cond.clone();
            preserved.observed_generation = generation;
            fresh.conditions = vec![preserved];
        } else if old_cond.status == ConditionStatus::False
            && old_cond.reason == "NoProbeYet"
            && old_cond.last_transition_time.is_some()
        {
            fresh.conditions[0].last_transition_time = old_cond.last_transition_time.clone();
        }
    }

    fresh
}

fn with_probe_in_progress(
    base: &FweNodeStatus,
    generation: Option<i64>,
    job_name: &str,
    now: Timestamp,
) -> FweNodeStatus {
    let prev_cond = base.conditions.iter().find(|c| c.type_ == CONDITION_PROBED);
    let transition = match prev_cond {
        Some(old) if old.status == ConditionStatus::False && old.last_transition_time.is_some() => {
            old.last_transition_time.clone()
        }
        _ => Some(now.to_string()),
    };
    let mut next = base.clone();
    next.conditions = vec![Condition {
        type_: CONDITION_PROBED.to_string(),
        status: ConditionStatus::False,
        reason: "ProbeInProgress".to_string(),
        message: format!("Running node hardware probe Job `{job_name}`"),
        observed_generation: generation,
        last_transition_time: transition,
    }];
    next
}

fn with_probe_failure(
    base: &FweNodeStatus,
    generation: Option<i64>,
    message: String,
    job_uid: Option<&str>,
    now: Timestamp,
) -> FweNodeStatus {
    let mut next = base.clone();
    if let Some(uid) = job_uid.filter(|u| !u.is_empty()) {
        next.last_probe_job_uid = Some(uid.to_string());
    }
    next.conditions = vec![Condition {
        type_: CONDITION_PROBED.to_string(),
        status: ConditionStatus::False,
        reason: "ProbeFailed".to_string(),
        message,
        observed_generation: generation,
        last_transition_time: Some(now.to_string()),
    }];
    next
}

fn has_recorded_probe_failure(status: &FweNodeStatus) -> bool {
    status.conditions.iter().any(|c| {
        c.type_ == CONDITION_PROBED
            && c.status == ConditionStatus::False
            && c.reason == "ProbeFailed"
    })
}

fn job_targets_node(job: &Job, node_name: &str) -> bool {
    if let Some(owners) = job.metadata.owner_references.as_ref() {
        let fwenode_kind = FweNode::kind(&());
        let fwenode_api_version = FweNode::api_version(&());
        let fwenode_owners: Vec<&OwnerReference> = owners
            .iter()
            .filter(|o| {
                o.kind == fwenode_kind.as_ref() && o.api_version == fwenode_api_version.as_ref()
            })
            .collect();
        if !fwenode_owners.is_empty() {
            return fwenode_owners.iter().any(|o| o.name == node_name);
        }
    }
    let ann_key = format!("{API_GROUP}/node-name");
    if let Some(ann_val) = job
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_key))
    {
        return ann_val == node_name;
    }
    let lbl_key = format!("{API_GROUP}/node");
    if let Some(lbl_val) = job.metadata.labels.as_ref().and_then(|l| l.get(&lbl_key)) {
        return *lbl_val == sanitize_node_label_value(node_name);
    }
    false
}

async fn patch_fwenode_status_if_changed(
    api: &Api<FweNode>,
    node_name: &str,
    resource_version: Option<&str>,
    current: Option<&FweNodeStatus>,
    desired: &FweNodeStatus,
) -> Result<(), OperatorError> {
    if current == Some(desired) {
        return Ok(());
    }
    let mut meta = serde_json::Map::new();
    meta.insert(
        "name".to_string(),
        serde_json::Value::String(node_name.to_string()),
    );
    if let Some(rv) = resource_version.filter(|s| !s.is_empty()) {
        meta.insert(
            "resourceVersion".to_string(),
            serde_json::Value::String(rv.to_string()),
        );
    }
    let body = json!({
        "apiVersion": FweNode::api_version(&()),
        "kind": FweNode::kind(&()),
        "metadata": meta,
        "status": desired,
    });
    let params = PatchParams::apply("fwe-operator").force();
    let _ = api
        .patch_status(node_name, &params, &Patch::Apply(&body))
        .await?;
    Ok(())
}

/// Discovers GPU-labelled and serving-referenced Kubernetes `Node`s, creating missing [`FweNode`]
/// objects and snapshotting NFD labels into `FweNode.status` without clobbering probe measurements.
pub async fn sync_cluster_nodes(
    client: &Client,
    referenced_nodes: &BTreeSet<String>,
    now: Timestamp,
) -> Result<Vec<String>, OperatorError> {
    let nodes_api: Api<Node> = Api::all(client.clone());
    let fwenodes_api: Api<FweNode> = Api::all(client.clone());

    let node_list = nodes_api.list(&ListParams::default()).await?;
    let existing_list = fwenodes_api.list(&ListParams::default()).await?;
    let mut existing_map: BTreeMap<String, FweNode> = existing_list
        .items
        .into_iter()
        .filter_map(|item| item.metadata.name.clone().map(|name| (name, item)))
        .collect();

    let mut synced = Vec::new();
    for node in &node_list.items {
        let Some(name) = node.metadata.name.as_deref() else {
            continue;
        };
        if !should_track_node(node, referenced_nodes) && !existing_map.contains_key(name) {
            continue;
        }
        let fwe_node = match existing_map.remove(name) {
            Some(found) => found,
            None => {
                let to_create = new_fwe_node_for_cluster_node(node, name);
                match fwenodes_api
                    .create(&PostParams::default(), &to_create)
                    .await
                {
                    Ok(created) => created,
                    Err(kube::Error::Api(resp)) if resp.code == 409 => {
                        fwenodes_api.get(name).await?
                    }
                    Err(err) => return Err(err.into()),
                }
            }
        };
        let desired = merge_node_labels_into_status(
            fwe_node.status.as_ref(),
            Some(node),
            fwe_node.metadata.generation,
            now,
        );
        patch_fwenode_status_if_changed(
            &fwenodes_api,
            name,
            fwe_node.metadata.resource_version.as_deref(),
            fwe_node.status.as_ref(),
            &desired,
        )
        .await?;
        synced.push(name.to_string());
    }
    synced.sort();
    Ok(synced)
}

fn pod_matches_job_uid(pod: &Pod, job_uid: Option<&str>) -> bool {
    let Some(expected_uid) = job_uid.filter(|u| !u.is_empty()) else {
        return true;
    };
    if let Some(labels) = pod.metadata.labels.as_ref()
        && let Some(u) = labels
            .get("batch.kubernetes.io/controller-uid")
            .or_else(|| labels.get("controller-uid"))
    {
        return u == expected_uid;
    }
    if let Some(owners) = pod.metadata.owner_references.as_ref() {
        let job_owners: Vec<&OwnerReference> = owners
            .iter()
            .filter(|o| o.kind == "Job" && o.api_version == "batch/v1")
            .collect();
        if !job_owners.is_empty() {
            return job_owners.iter().any(|o| o.uid == expected_uid);
        }
    }
    false
}

async fn delete_job_if_exists(jobs_api: &Api<Job>, job_name: &str) -> Result<(), OperatorError> {
    match jobs_api.delete(job_name, &DeleteParams::foreground()).await {
        Ok(_) => Ok(()),
        Err(kube::Error::Api(resp)) if resp.code == 404 => Ok(()),
        Err(err) => Err(err.into()),
    }
}

fn clear_dangling_probe_in_progress(
    base: &FweNodeStatus,
    generation: Option<i64>,
    now: Timestamp,
) -> FweNodeStatus {
    let is_in_progress = base
        .conditions
        .iter()
        .any(|c| c.type_ == CONDITION_PROBED && c.reason == "ProbeInProgress");
    if !is_in_progress {
        return base.clone();
    }
    let mut next = base.clone();
    if has_probed_measurements(base) {
        let restored_ts = base
            .last_probed_at
            .clone()
            .or_else(|| Some(now.to_string()));
        next.conditions = vec![Condition {
            type_: CONDITION_PROBED.to_string(),
            status: ConditionStatus::True,
            reason: "ProbeSucceeded".to_string(),
            message: "Retained prior node hardware probe measurements".to_string(),
            observed_generation: generation,
            last_transition_time: restored_ts,
        }];
    } else {
        let prev_ts = base
            .conditions
            .iter()
            .find(|c| c.type_ == CONDITION_PROBED && c.status == ConditionStatus::False)
            .and_then(|c| c.last_transition_time.clone())
            .or_else(|| Some(now.to_string()));
        next.conditions = vec![Condition {
            type_: CONDITION_PROBED.to_string(),
            status: ConditionStatus::False,
            reason: "NoProbeYet".to_string(),
            message: "Awaiting node hardware probe Job output".to_string(),
            observed_generation: generation,
            last_transition_time: prev_ts,
        }];
    }
    next
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum JobPhase {
    Running,
    Succeeded,
    Failed(String),
}

fn classify_job(job: &Job) -> JobPhase {
    let Some(st) = job.status.as_ref() else {
        return JobPhase::Running;
    };
    if st.succeeded.unwrap_or(0) > 0
        || st.conditions.as_ref().is_some_and(|cs| {
            cs.iter()
                .any(|c| c.type_ == "Complete" && c.status == "True")
        })
    {
        return JobPhase::Succeeded;
    }
    if let Some(cond) = st.conditions.as_ref().and_then(|cs| {
        cs.iter()
            .find(|c| c.type_ == "Failed" && c.status == "True")
    }) {
        let msg = cond
            .message
            .clone()
            .or_else(|| cond.reason.clone())
            .unwrap_or_else(|| "probe Job failed".to_string());
        return JobPhase::Failed(msg);
    }
    let backoff_limit = job
        .spec
        .as_ref()
        .and_then(|s| s.backoff_limit)
        .unwrap_or(6)
        .max(0);
    if st.active.unwrap_or(0) == 0 && st.failed.unwrap_or(0) > backoff_limit {
        return JobPhase::Failed("probe Job pod exited non-zero".to_string());
    }
    JobPhase::Running
}

async fn fetch_job_pod_log(
    client: &Client,
    namespace: &str,
    job_name: &str,
    job_uid: Option<&str>,
) -> Result<Option<String>, OperatorError> {
    let pods_api: Api<Pod> = Api::namespaced(client.clone(), namespace);
    let lp = ListParams::default().labels(&format!("batch.kubernetes.io/job-name={job_name}"));
    let mut pods = pods_api.list(&lp).await?.items;
    if pods.is_empty() {
        let fallback_lp = ListParams::default().labels(&format!("job-name={job_name}"));
        pods = pods_api.list(&fallback_lp).await?.items;
    }
    pods.retain(|pod| {
        pod.metadata.deletion_timestamp.is_none() && pod_matches_job_uid(pod, job_uid)
    });
    let is_succeeded = |pod: &Pod| {
        pod.status
            .as_ref()
            .and_then(|s| s.phase.as_deref())
            .is_some_and(|phase| phase == "Succeeded")
    };
    pods.sort_by(|a, b| {
        (!is_succeeded(a))
            .cmp(&(!is_succeeded(b)))
            .then_with(|| a.metadata.name.cmp(&b.metadata.name))
    });
    let Some(pod_name) = pods.first().and_then(|p| p.metadata.name.as_deref()) else {
        return Ok(None);
    };
    let log_params = LogParams {
        container: Some(PROBE_CONTAINER_NAME.to_string()),
        tail_lines: Some(256),
        limit_bytes: Some(1_048_576),
        ..Default::default()
    };
    match pods_api.logs(pod_name, &log_params).await {
        Ok(log) => Ok(Some(log)),
        Err(kube::Error::Api(resp)) if resp.code == 404 => Ok(None),
        Err(err) => Err(err.into()),
    }
}

fn failure_cooldown_active(status: &FweNodeStatus, now: Timestamp, min_interval_secs: i64) -> bool {
    let Some(cond) = status
        .conditions
        .iter()
        .find(|c| c.type_ == CONDITION_PROBED)
    else {
        return false;
    };
    if cond.status != ConditionStatus::False || cond.reason != "ProbeFailed" {
        return false;
    }
    let Some(ts_str) = cond.last_transition_time.as_deref() else {
        return false;
    };
    let Ok(failed_at) = ts_str.parse::<Timestamp>() else {
        return false;
    };
    now.duration_since(failed_at) < SignedDuration::from_secs(min_interval_secs)
}

/// Reconciles one [`FweNode`]: snapshots NFD labels, ingests finished probe `Job` output, and
/// schedules at most one probe `Job` per day when `spec.probe` is enabled and the node is idle.
pub async fn reconcile_fwenode(
    client: &Client,
    config: &NodeReconcileConfig,
    node_name: &str,
    node_is_serving: bool,
    now: Timestamp,
) -> Result<NodeReconcileOutcome, OperatorError> {
    let fwenodes_api: Api<FweNode> = Api::all(client.clone());
    let nodes_api: Api<Node> = Api::all(client.clone());
    let jobs_api: Api<Job> = Api::namespaced(client.clone(), &config.probe_namespace);

    let Some(mut fwe_node) = fwenodes_api.get_opt(node_name).await? else {
        return Ok(NodeReconcileOutcome::Idle);
    };
    let cluster_node = nodes_api.get_opt(node_name).await?;
    let generation = fwe_node.metadata.generation;
    let resource_version = fwe_node.metadata.resource_version.clone();
    let rv = resource_version.as_deref();

    let mut baseline = merge_node_labels_into_status(
        fwe_node.status.as_ref(),
        cluster_node.as_ref(),
        generation,
        now,
    );

    let job_name = probe_job_name(node_name);
    if let Some(job) = jobs_api.get_opt(&job_name).await? {
        if !job_targets_node(&job, node_name) {
            return Err(OperatorError::Reconcile(format!(
                "existing probe Job `{job_name}` in namespace `{}` does not belong to node `{node_name}`",
                config.probe_namespace
            )));
        }
        if job.metadata.deletion_timestamp.is_some() {
            patch_fwenode_status_if_changed(
                &fwenodes_api,
                node_name,
                rv,
                fwe_node.status.as_ref(),
                &baseline,
            )
            .await?;
            return Ok(NodeReconcileOutcome::ProbeRunning { job_name });
        }

        let job_uid = job.metadata.uid.as_deref().filter(|u| !u.is_empty());
        let is_same_recorded_job = match (job_uid, baseline.last_probe_job_uid.as_deref()) {
            (Some(j_uid), Some(last_uid)) => j_uid == last_uid,
            (None, _) => has_recorded_probe_failure(&baseline),
            (Some(_), None) => false,
        };
        let already_failed_this_job = is_same_recorded_job && has_recorded_probe_failure(&baseline);
        let already_succeeded_this_job =
            is_same_recorded_job && !has_recorded_probe_failure(&baseline);

        match classify_job(&job) {
            JobPhase::Running => {
                if node_is_serving || !fwe_node.spec.probe {
                    delete_job_if_exists(&jobs_api, &job_name).await?;
                    if jobs_api.get_opt(&job_name).await?.is_some() {
                        patch_fwenode_status_if_changed(
                            &fwenodes_api,
                            node_name,
                            rv,
                            fwe_node.status.as_ref(),
                            &baseline,
                        )
                        .await?;
                        return Ok(NodeReconcileOutcome::ProbeRunning { job_name });
                    }
                } else {
                    let running_status =
                        with_probe_in_progress(&baseline, generation, &job_name, now);
                    patch_fwenode_status_if_changed(
                        &fwenodes_api,
                        node_name,
                        rv,
                        fwe_node.status.as_ref(),
                        &running_status,
                    )
                    .await?;
                    return Ok(NodeReconcileOutcome::ProbeRunning { job_name });
                }
            }
            JobPhase::Succeeded if already_succeeded_this_job => {
                patch_fwenode_status_if_changed(
                    &fwenodes_api,
                    node_name,
                    rv,
                    fwe_node.status.as_ref(),
                    &baseline,
                )
                .await?;
                delete_job_if_exists(&jobs_api, &job_name).await?;
                return Ok(NodeReconcileOutcome::ProbeCompleted { job_name });
            }
            JobPhase::Succeeded if already_failed_this_job => {
                if failure_cooldown_active(&baseline, now, config.probe_min_interval_secs)
                    || !fwe_node.spec.probe
                    || node_is_serving
                    || !cluster_node_is_schedulable_for_probe(
                        cluster_node.as_ref(),
                        baseline.vendor,
                    )
                {
                    patch_fwenode_status_if_changed(
                        &fwenodes_api,
                        node_name,
                        rv,
                        fwe_node.status.as_ref(),
                        &baseline,
                    )
                    .await?;
                    return Ok(NodeReconcileOutcome::Idle);
                }
                delete_job_if_exists(&jobs_api, &job_name).await?;
                if jobs_api.get_opt(&job_name).await?.is_some() {
                    return Ok(NodeReconcileOutcome::ProbeRunning { job_name });
                }
            }
            JobPhase::Succeeded => {
                let maybe_log =
                    fetch_job_pod_log(client, &config.probe_namespace, &job_name, job_uid).await?;
                let Some(log_text) = maybe_log else {
                    let msg = format!("completed probe Job `{job_name}` produced no pod logs");
                    let failed_status =
                        with_probe_failure(&baseline, generation, msg.clone(), job_uid, now);
                    patch_fwenode_status_if_changed(
                        &fwenodes_api,
                        node_name,
                        rv,
                        fwe_node.status.as_ref(),
                        &failed_status,
                    )
                    .await?;
                    return Ok(NodeReconcileOutcome::ProbeFailed {
                        job_name,
                        message: msg,
                    });
                };

                let parsed_status = match parse_probe_report_json(&log_text) {
                    Ok(report) => status_from_probe_report(&report, generation, Some(now)),
                    Err(report_err) => {
                        match deserialize_json_or_last_object_line::<RawHostProbeFixture>(&log_text)
                        {
                            Ok(raw) => status_from_raw_host_probe(&raw, generation, Some(now)),
                            Err(_) => Err(report_err),
                        }
                    }
                };

                match parsed_status {
                    Ok(mut probed_status) => {
                        if let Some(n) = cluster_node.as_ref() {
                            probed_status.device_resource =
                                detect_advertised_device_resource(n, probed_status.vendor);
                        }
                        probed_status.last_probed_at = Some(now.to_string());
                        probed_status.last_probe_job_uid = job_uid.map(ToString::to_string);
                        patch_fwenode_status_if_changed(
                            &fwenodes_api,
                            node_name,
                            rv,
                            fwe_node.status.as_ref(),
                            &probed_status,
                        )
                        .await?;
                        delete_job_if_exists(&jobs_api, &job_name).await?;
                        return Ok(NodeReconcileOutcome::ProbeCompleted { job_name });
                    }
                    Err(err) => {
                        let msg = format!("invalid probe output from `{job_name}`: {err}");
                        let failed_status =
                            with_probe_failure(&baseline, generation, msg.clone(), job_uid, now);
                        patch_fwenode_status_if_changed(
                            &fwenodes_api,
                            node_name,
                            rv,
                            fwe_node.status.as_ref(),
                            &failed_status,
                        )
                        .await?;
                        return Ok(NodeReconcileOutcome::ProbeFailed {
                            job_name,
                            message: msg,
                        });
                    }
                }
            }
            JobPhase::Failed(reason) => {
                if !already_failed_this_job {
                    let msg = format!("probe Job `{job_name}` failed: {reason}");
                    let failed_status =
                        with_probe_failure(&baseline, generation, msg.clone(), job_uid, now);
                    patch_fwenode_status_if_changed(
                        &fwenodes_api,
                        node_name,
                        rv,
                        fwe_node.status.as_ref(),
                        &failed_status,
                    )
                    .await?;
                    return Ok(NodeReconcileOutcome::ProbeFailed {
                        job_name,
                        message: msg,
                    });
                }
                if failure_cooldown_active(&baseline, now, config.probe_min_interval_secs)
                    || !fwe_node.spec.probe
                    || node_is_serving
                    || !cluster_node_is_schedulable_for_probe(
                        cluster_node.as_ref(),
                        baseline.vendor,
                    )
                {
                    patch_fwenode_status_if_changed(
                        &fwenodes_api,
                        node_name,
                        rv,
                        fwe_node.status.as_ref(),
                        &baseline,
                    )
                    .await?;
                    return Ok(NodeReconcileOutcome::Idle);
                }
                delete_job_if_exists(&jobs_api, &job_name).await?;
                if jobs_api.get_opt(&job_name).await?.is_some() {
                    return Ok(NodeReconcileOutcome::ProbeRunning { job_name });
                }
            }
        }
    }

    let previous_status = fwe_node.status.clone();
    fwe_node.status = Some(baseline.clone());
    if cluster_node_is_schedulable_for_probe(cluster_node.as_ref(), baseline.vendor)
        && should_schedule_probe_job(
            &fwe_node,
            node_is_serving,
            now,
            config.probe_min_interval_secs,
        )
    {
        let job = build_node_probe_job(
            &config.probe_namespace,
            &fwe_node,
            cluster_node.as_ref(),
            baseline.vendor,
            baseline.device_resource.as_deref(),
            Some(config.probe_active_deadline_secs),
            &config.probe_image,
        );
        let outcome = match jobs_api.create(&PostParams::default(), &job).await {
            Ok(_) => NodeReconcileOutcome::ProbeScheduled {
                job_name: job_name.clone(),
            },
            Err(kube::Error::Api(resp)) if resp.code == 409 => NodeReconcileOutcome::ProbeRunning {
                job_name: job_name.clone(),
            },
            Err(err) => return Err(err.into()),
        };
        baseline = with_probe_in_progress(&baseline, generation, &job_name, now);
        patch_fwenode_status_if_changed(
            &fwenodes_api,
            node_name,
            rv,
            previous_status.as_ref(),
            &baseline,
        )
        .await?;
        return Ok(outcome);
    }

    baseline = clear_dangling_probe_in_progress(&baseline, generation, now);
    patch_fwenode_status_if_changed(
        &fwenodes_api,
        node_name,
        rv,
        previous_status.as_ref(),
        &baseline,
    )
    .await?;
    Ok(NodeReconcileOutcome::Idle)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::PathBuf;

    use fwe_operator_api::{
        API_GROUP, API_VERSION, ConditionStatus, FweNode, FweNodeSpec, GpuDriver, GpuVendor,
        NodeArch,
    };
    use jiff::Timestamp;
    use k8s_openapi::api::batch::v1::Job;
    use k8s_openapi::api::core::v1::{Node, NodeStatus};
    use k8s_openapi::apimachinery::pkg::api::resource::Quantity;
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;

    use crate::mock_k8s::MockApiserver;

    use super::{
        CONDITION_PROBED, NodeProbeError, NodeReconcileConfig, NodeReconcileOutcome,
        parse_k8s_memory_quantity, parse_nvml_pci_id, parse_pci_id, parse_probe_report_json,
        parse_raw_host_probe_json, probe_job_name, read_drm_sysfs_snapshot, reconcile_fwenode,
        should_schedule_probe_job, should_track_node, status_from_node_labels,
        status_from_probe_report, sync_cluster_nodes,
    };

    fn fixture_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata")
            .join("probes")
            .join(name)
    }

    fn make_k8s_node(
        name: &str,
        arch: &str,
        extra_labels: &[(&str, &str)],
        memory: &str,
        gpu_res: Option<(&str, &str)>,
    ) -> Node {
        let mut labels = BTreeMap::new();
        labels.insert("kubernetes.io/arch".to_string(), arch.to_string());
        labels.insert("kubernetes.io/hostname".to_string(), name.to_string());
        for &(k, v) in extra_labels {
            labels.insert(k.to_string(), v.to_string());
        }
        let mut capacity = BTreeMap::new();
        capacity.insert("memory".to_string(), Quantity(memory.to_string()));
        let mut allocatable = BTreeMap::new();
        allocatable.insert("memory".to_string(), Quantity(memory.to_string()));
        if let Some((res_key, res_count)) = gpu_res {
            capacity.insert(res_key.to_string(), Quantity(res_count.to_string()));
            allocatable.insert(res_key.to_string(), Quantity(res_count.to_string()));
        }
        Node {
            metadata: ObjectMeta {
                name: Some(name.to_string()),
                labels: Some(labels),
                ..Default::default()
            },
            status: Some(NodeStatus {
                capacity: Some(capacity),
                allocatable: Some(allocatable),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn parses_committed_amdgpu_sysfs_and_probe_fixtures() -> Result<(), Box<dyn std::error::Error>>
    {
        let sysfs_json = fs::read_to_string(fixture_path("amdgpu_sysfs.json"))?;
        let sysfs_status = parse_raw_host_probe_json(&sysfs_json)?;
        assert_eq!(sysfs_status.arch, Some(NodeArch::Amd64));
        assert_eq!(sysfs_status.vendor, Some(GpuVendor::Amd));
        assert_eq!(sysfs_status.driver, Some(GpuDriver::Amdgpu));
        assert_eq!(
            sysfs_status
                .device
                .as_ref()
                .and_then(|d| d.pci_id.as_deref()),
            Some("1002:1586")
        );
        let mem = sysfs_status
            .memory
            .as_ref()
            .ok_or("missing amdgpu sysfs memory")?;
        assert_eq!(mem.system_bytes, 64_172_032 * 1024);
        assert_eq!(mem.vram_bytes, Some(137_438_953_472));
        assert_eq!(mem.gtt_bytes, Some(33_285_996_544));
        assert_eq!(mem.page_size, Some(4096));
        assert_eq!(sysfs_status.device_resource.as_deref(), Some("amd.com/gpu"));
        assert_eq!(sysfs_status.runtime_class_name, None);
        assert_eq!(sysfs_status.conditions[0].status, ConditionStatus::True);

        let probe_json = fs::read_to_string(fixture_path("amdgpu_probe.json"))?;
        let report = parse_probe_report_json(&probe_json)?;
        assert_eq!(report.order_id, "ieee-lane32@v1");
        assert_eq!(report.on_chip_sram_bytes, Some(65536));
        assert!(!report.supported_formats.is_empty());

        let probed = status_from_probe_report(&report, Some(3), None)?;
        assert_eq!(
            probed.device.as_ref().and_then(|d| d.name.as_deref()),
            Some("gfx1151")
        );
        assert_eq!(
            probed.device.as_ref().and_then(|d| d.order_id.as_deref()),
            Some("ieee-lane32@v1")
        );
        let bw = probed.bandwidth.as_ref().ok_or("missing bandwidth")?;
        assert!((bw.gpu_gbps - 241.5).abs() < 1e-9);
        assert!((bw.cpu_gbps - 118.2).abs() < 1e-9);
        assert_eq!(bw.measured_at.as_deref(), Some("2026-12-19T00:00:00Z"));

        let wire = serde_json::to_value(&probed)?;
        assert_eq!(wire["bandwidth"]["gpuGBps"], serde_json::json!(241.5));
        assert_eq!(wire["bandwidth"]["cpuGBps"], serde_json::json!(118.2));
        Ok(())
    }

    #[test]
    fn parses_committed_xe_sysfs_and_probe_fixtures() -> Result<(), Box<dyn std::error::Error>> {
        let sysfs_json = fs::read_to_string(fixture_path("xe_sysfs.json"))?;
        let sysfs_status = parse_raw_host_probe_json(&sysfs_json)?;
        assert_eq!(sysfs_status.arch, Some(NodeArch::Amd64));
        assert_eq!(sysfs_status.vendor, Some(GpuVendor::Intel));
        assert_eq!(sysfs_status.driver, Some(GpuDriver::Xe));
        assert_eq!(
            sysfs_status
                .device
                .as_ref()
                .and_then(|d| d.pci_id.as_deref()),
            Some("8086:7d51")
        );
        let mem = sysfs_status
            .memory
            .as_ref()
            .ok_or("missing xe sysfs memory")?;
        assert_eq!(mem.system_bytes, 65_536_000 * 1024);
        assert_eq!(mem.vram_bytes, None);
        assert_eq!(mem.gtt_bytes, None);
        assert_eq!(mem.page_size, Some(4096));
        assert_eq!(
            sysfs_status.device_resource.as_deref(),
            Some("gpu.intel.com/i915")
        );
        assert_eq!(sysfs_status.runtime_class_name, None);

        let probe_json = fs::read_to_string(fixture_path("xe_probe.json"))?;
        let report = parse_probe_report_json(&probe_json)?;
        let probed = status_from_probe_report(&report, Some(1), None)?;
        assert_eq!(probed.driver, Some(GpuDriver::Xe));
        assert_eq!(
            probed.device.as_ref().and_then(|d| d.order_id.as_deref()),
            Some("ieee-lane32@v1")
        );
        let probed_mem = probed.memory.as_ref().ok_or("missing xe probed memory")?;
        assert_eq!(probed_mem.vram_bytes, None);
        assert_eq!(probed_mem.gtt_bytes, None);
        Ok(())
    }

    #[test]
    fn parses_committed_nvidia_nvml_and_probe_fixtures() -> Result<(), Box<dyn std::error::Error>> {
        let nvml_json = fs::read_to_string(fixture_path("nvidia_nvml.json"))?;
        let nvml_status = parse_raw_host_probe_json(&nvml_json)?;
        assert_eq!(nvml_status.arch, Some(NodeArch::Arm64));
        assert_eq!(nvml_status.vendor, Some(GpuVendor::Nvidia));
        assert_eq!(nvml_status.driver, Some(GpuDriver::Nvidia));
        assert_eq!(
            nvml_status
                .device
                .as_ref()
                .and_then(|d| d.pci_id.as_deref()),
            Some("10de:2342")
        );
        let mem = nvml_status
            .memory
            .as_ref()
            .ok_or("missing nvidia nvml memory")?;
        assert_eq!(mem.system_bytes, 462_422_016 * 1024);
        assert_eq!(mem.vram_bytes, Some(103_079_215_104));
        assert_eq!(mem.gtt_bytes, None);
        assert_eq!(mem.page_size, Some(65_536));
        assert_eq!(
            nvml_status.device_resource.as_deref(),
            Some("nvidia.com/gpu")
        );
        assert_eq!(nvml_status.runtime_class_name.as_deref(), Some("nvidia"));

        let probe_json = fs::read_to_string(fixture_path("nvidia_probe.json"))?;
        let report = parse_probe_report_json(&probe_json)?;
        let probed = status_from_probe_report(&report, Some(2), None)?;
        assert_eq!(
            probed.device.as_ref().and_then(|d| d.order_id.as_deref()),
            Some("cuda-mmvq-fourwarp-fastmath@028082ef8")
        );
        assert_eq!(
            probed.memory.as_ref().and_then(|m| m.page_size),
            Some(65_536)
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_driver_invariants_and_malformed_fields() {
        assert_eq!(
            parse_pci_id("0x1002:0x1586").ok(),
            Some(("1002".to_string(), "1002:1586".to_string()))
        );
        assert_eq!(
            parse_nvml_pci_id("0x280310DE").ok(),
            Some(("10de".to_string(), "10de:2803".to_string()))
        );
        assert!(parse_pci_id("0x280310DE").is_err());

        // amdgpu missing gtt_bytes
        let bad_amd = r#"{
            "arch": "amd64", "vendor": "amd", "driver": "amdgpu",
            "pci_id": "1002:1586", "device_name": "gfx1151", "order_id": "ieee-lane32@v1",
            "system_memory_bytes": 65712160768, "vram_bytes": 1073741824, "page_size_bytes": 4096
        }"#;
        assert!(matches!(
            parse_probe_report_json(bad_amd),
            Err(NodeProbeError::InvalidDriverPayload {
                driver: GpuDriver::Amdgpu,
                ..
            })
        ));

        // xe unexpectedly reporting vram_bytes
        let bad_xe = r#"{
            "arch": "amd64", "vendor": "intel", "driver": "xe",
            "pci_id": "8086:7d51", "device_name": "Arc", "order_id": "ieee-lane32@v1",
            "system_memory_bytes": 67108864000, "vram_bytes": 1048576, "page_size_bytes": 4096
        }"#;
        assert!(matches!(
            parse_probe_report_json(bad_xe),
            Err(NodeProbeError::InvalidDriverPayload {
                driver: GpuDriver::Xe,
                ..
            })
        ));

        // non-power-of-two page size
        let bad_page = r#"{
            "arch": "arm64", "vendor": "nvidia", "driver": "nvidia",
            "pci_id": "10de:2342", "device_name": "Hopper", "order_id": "cuda-mmvq@v1",
            "system_memory_bytes": 67108864000, "vram_bytes": 1073741824, "page_size_bytes": 12288
        }"#;
        assert_eq!(
            parse_probe_report_json(bad_page),
            Err(NodeProbeError::InvalidPageSize(12_288))
        );

        // negative bandwidth
        let bad_bw = r#"{
            "arch": "arm64", "vendor": "nvidia", "driver": "nvidia",
            "pci_id": "10de:2342", "device_name": "Hopper", "order_id": "cuda-mmvq@v1",
            "system_memory_bytes": 67108864000, "vram_bytes": 1073741824, "page_size_bytes": 65536,
            "gpu_bandwidth_gbps": -1.0
        }"#;
        assert!(matches!(
            parse_probe_report_json(bad_bw),
            Err(NodeProbeError::InvalidBandwidth { .. })
        ));
    }

    #[test]
    fn scans_synthetic_drm_sysfs_directory_skipping_bmc_and_connectors()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let sys_root = tmp.path().join("sys");
        let drm_dir = sys_root.join("class/drm");
        let meminfo_path = tmp.path().join("meminfo");
        fs::write(&meminfo_path, "MemTotal:       64172032 kB\n")?;

        // card0: BMC VGA adapter (`DRIVER=ast`) + connector dir `card0-VGA-1`
        fs::create_dir_all(drm_dir.join("card0/device"))?;
        fs::write(
            drm_dir.join("card0/device/uevent"),
            "DRIVER=ast\nPCI_ID=1A03:2000\n",
        )?;
        fs::create_dir_all(drm_dir.join("card0-VGA-1"))?;

        // card1: AMD unified APU (`DRIVER=amdgpu`)
        fs::create_dir_all(drm_dir.join("card1/device"))?;
        fs::write(
            drm_dir.join("card1/device/uevent"),
            "DRIVER=amdgpu\nPCI_ID=1002:1586\n",
        )?;
        fs::write(
            drm_dir.join("card1/device/mem_info_vram_total"),
            "137438953472\n",
        )?;
        fs::write(
            drm_dir.join("card1/device/mem_info_gtt_total"),
            "33285996544\n",
        )?;

        let snapshot = read_drm_sysfs_snapshot(&sys_root, &meminfo_path, NodeArch::Amd64, 4096)?;
        let status = super::status_from_raw_host_probe(&snapshot, None, None)?;
        assert_eq!(status.driver, Some(GpuDriver::Amdgpu));
        assert_eq!(
            status.device.as_ref().and_then(|d| d.pci_id.as_deref()),
            Some("1002:1586")
        );
        assert_eq!(
            status.memory.as_ref().and_then(|m| m.vram_bytes),
            Some(137_438_953_472)
        );
        assert_eq!(
            status.memory.as_ref().and_then(|m| m.gtt_bytes),
            Some(33_285_996_544)
        );
        Ok(())
    }

    #[test]
    fn nfd_labels_and_k8s_quantities_snapshot_accurately() {
        assert_eq!(
            parse_k8s_memory_quantity("64Gi"),
            Some(64 * 1024_u64.pow(3))
        );
        assert_eq!(
            parse_k8s_memory_quantity("65536000Ki"),
            Some(65_536_000 * 1024)
        );
        assert_eq!(parse_k8s_memory_quantity("4096"), Some(4096));
        assert_eq!(parse_k8s_memory_quantity("-10Ki"), None);

        let amd_node = make_k8s_node(
            "node-a",
            "amd64",
            &[("feature.node.kubernetes.io/pci-1002.present", "true")],
            "64Gi",
            Some(("amd.com/gpu", "1")),
        );
        let referenced = BTreeSet::new();
        assert!(should_track_node(&amd_node, &referenced));
        let st = status_from_node_labels(&amd_node, Some(1), None);
        assert_eq!(st.arch, Some(NodeArch::Amd64));
        assert_eq!(st.vendor, Some(GpuVendor::Amd));
        assert_eq!(st.driver, Some(GpuDriver::Amdgpu));
        assert_eq!(
            st.memory.as_ref().and_then(|m| m.page_size),
            None,
            "unprobed Node snapshot must not guess OS page size"
        );
        assert_eq!(st.conditions[0].status, ConditionStatus::False);
        assert_eq!(st.conditions[0].reason, "NoProbeYet");

        let cpu_only = make_k8s_node("node-cpu", "amd64", &[], "32Gi", None);
        assert!(!should_track_node(&cpu_only, &referenced));
        let mut with_ref = BTreeSet::new();
        with_ref.insert("node-cpu".to_string());
        assert!(should_track_node(&cpu_only, &with_ref));

        let long_name = "a".repeat(70);
        assert!(probe_job_name(&long_name).len() <= 63);
    }

    #[tokio::test]
    async fn reconciler_syncs_nodes_enforces_daily_cooldown_and_handles_failures()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let fwenodes_col = format!("/apis/{API_GROUP}/{API_VERSION}/fwenodes");
        let jobs_col = "/apis/batch/v1/namespaces/fwe-system/jobs";

        // Seed 3 nodes: AMD NFD node-a, arm64 serving-referenced node-b (no NFD on arm64), and untracked node-c.
        let node_a = make_k8s_node(
            "node-a",
            "amd64",
            &[("feature.node.kubernetes.io/amd-gpu", "true")],
            "64172032Ki",
            Some(("amd.com/gpu", "1")),
        );
        let node_b = make_k8s_node(
            "node-b",
            "arm64",
            &[],
            "462422016Ki",
            Some(("nvidia.com/gpu", "1")),
        );
        let node_c = make_k8s_node("node-c", "amd64", &[], "16Gi", None);
        server.seed("/api/v1/nodes", &node_a)?;
        server.seed("/api/v1/nodes", &node_b)?;
        server.seed("/api/v1/nodes", &node_c)?;

        let t0: Timestamp = "2026-12-19T00:00:00Z".parse()?;
        let serving_refs = BTreeSet::new();
        let synced = sync_cluster_nodes(&client, &serving_refs, t0).await?;
        assert_eq!(synced, vec!["node-a".to_string(), "node-b".to_string()]);
        assert!(
            server
                .get_stored::<FweNode>(&fwenodes_col, "node-c")
                .is_none()
        );

        // Second sync with no changes performs zero writes.
        server.clear_writes();
        let _ = sync_cluster_nodes(
            &client,
            &serving_refs,
            t0 + jiff::SignedDuration::from_secs(5),
        )
        .await?;
        assert!(
            server.writes().is_empty(),
            "unchanged NFD label snapshot must not churn status patches"
        );

        let cfg = NodeReconcileConfig::new("fwe-system", "ghcr.io/xerootg/fwe-engine:test");

        // Opt-in is false by default -> no Job scheduled.
        let out_disabled = reconcile_fwenode(&client, &cfg, "node-a", false, t0).await?;
        assert_eq!(out_disabled, NodeReconcileOutcome::Idle);

        // Enable `spec.probe = true` on node-a, but mark `node_is_serving = true` -> still refuses probe.
        let mut fn_a: FweNode = server
            .get_stored(&fwenodes_col, "node-a")
            .ok_or("missing FweNode node-a")?;
        fn_a.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_a)?;

        let out_serving = reconcile_fwenode(&client, &cfg, "node-a", true, t0).await?;
        assert_eq!(out_serving, NodeReconcileOutcome::Idle);
        assert!(
            server
                .get_stored::<Job>(jobs_col, "fwe-probe-node-a")
                .is_none()
        );

        // Node is idle (`node_is_serving = false`) -> schedules `fwe-probe-node-a`.
        let out_sched = reconcile_fwenode(&client, &cfg, "node-a", false, t0).await?;
        assert_eq!(
            out_sched,
            NodeReconcileOutcome::ProbeScheduled {
                job_name: "fwe-probe-node-a".to_string()
            }
        );
        let created_job: Job = server
            .get_stored(jobs_col, "fwe-probe-node-a")
            .ok_or("missing created probe Job")?;
        let node_label_key = format!("{API_GROUP}/node");
        assert_eq!(
            created_job
                .metadata
                .labels
                .as_ref()
                .and_then(|l| l.get(&node_label_key))
                .map(String::as_str),
            Some("node-a")
        );

        // While Job is active -> returns ProbeRunning with zero duplicate creates.
        server.clear_writes();
        let out_running = reconcile_fwenode(
            &client,
            &cfg,
            "node-a",
            false,
            t0 + jiff::SignedDuration::from_secs(10),
        )
        .await?;
        assert_eq!(
            out_running,
            NodeReconcileOutcome::ProbeRunning {
                job_name: "fwe-probe-node-a".to_string()
            }
        );
        assert!(server.writes().is_empty());

        // Complete Job with committed `amdgpu_probe.json` output -> sets Probed=True and deletes Job.
        let amd_probe_stdout = fs::read_to_string(fixture_path("amdgpu_probe.json"))?;
        server.complete_job_with_log("fwe-system", "fwe-probe-node-a", &amd_probe_stdout)?;
        let out_done = reconcile_fwenode(
            &client,
            &cfg,
            "node-a",
            false,
            t0 + jiff::SignedDuration::from_secs(20),
        )
        .await?;
        assert_eq!(
            out_done,
            NodeReconcileOutcome::ProbeCompleted {
                job_name: "fwe-probe-node-a".to_string()
            }
        );
        assert!(
            server
                .get_stored::<Job>(jobs_col, "fwe-probe-node-a")
                .is_none(),
            "completed probe Job should be cleaned up after status ingestion"
        );
        let probed_fn_a: FweNode = server
            .get_stored(&fwenodes_col, "node-a")
            .ok_or("missing FweNode node-a after probe")?;
        let st_a = probed_fn_a.status.as_ref().ok_or("missing status")?;
        assert_eq!(
            st_a.device.as_ref().and_then(|d| d.order_id.as_deref()),
            Some("ieee-lane32@v1")
        );
        assert_eq!(st_a.conditions[0].type_, CONDITION_PROBED);
        assert_eq!(st_a.conditions[0].status, ConditionStatus::True);

        // Within 24 hours (t0 + 3600s) -> daily cooldown refuses launching another probe Job.
        let t_1h = t0 + jiff::SignedDuration::from_secs(3600);
        assert!(!should_schedule_probe_job(
            &probed_fn_a,
            false,
            t_1h,
            86_400
        ));
        server.clear_writes();
        let out_cooldown = reconcile_fwenode(&client, &cfg, "node-a", false, t_1h).await?;
        assert_eq!(out_cooldown, NodeReconcileOutcome::Idle);
        assert!(server.writes().is_empty());

        // After 24 hours from controller completion (`t0 + 20s` + `86_401s`) -> allowed to re-probe!
        let t_next_day = t0 + jiff::SignedDuration::from_secs(86_421);
        assert!(should_schedule_probe_job(
            &probed_fn_a,
            false,
            t_next_day,
            86_400
        ));
        let out_resched = reconcile_fwenode(&client, &cfg, "node-a", false, t_next_day).await?;
        assert_eq!(
            out_resched,
            NodeReconcileOutcome::ProbeScheduled {
                job_name: "fwe-probe-node-a".to_string()
            }
        );

        // Exercise failure path on node-b (NVIDIA): enable probe, schedule, fail Job, verify no spin-loop.
        let mut fn_b: FweNode = server
            .get_stored(&fwenodes_col, "node-b")
            .ok_or("missing FweNode node-b")?;
        fn_b.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_b)?;

        let out_b_sched = reconcile_fwenode(&client, &cfg, "node-b", false, t0).await?;
        assert_eq!(
            out_b_sched,
            NodeReconcileOutcome::ProbeScheduled {
                job_name: "fwe-probe-node-b".to_string()
            }
        );
        let b_job: Job = server
            .get_stored(jobs_col, "fwe-probe-node-b")
            .ok_or("missing NVIDIA probe Job")?;
        let b_pod_spec = b_job
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .ok_or("missing pod spec")?;
        assert_eq!(b_pod_spec.runtime_class_name.as_deref(), Some("nvidia"));
        assert!(b_pod_spec.tolerations.is_some());
        assert_eq!(
            b_pod_spec.containers[0]
                .resources
                .as_ref()
                .and_then(|r| r.limits.as_ref())
                .and_then(|m| m.get("nvidia.com/gpu")),
            Some(&Quantity("1".to_string())),
            "probe container must request advertised GPU device resource so kubelet injects accelerator devices"
        );

        server.fail_job("fwe-system", "fwe-probe-node-b", "NVML init failed", None)?;
        let t_fail = t0 + jiff::SignedDuration::from_secs(30);
        let out_b_fail = reconcile_fwenode(&client, &cfg, "node-b", false, t_fail).await?;
        assert!(matches!(
            out_b_fail,
            NodeReconcileOutcome::ProbeFailed { .. }
        ));

        // Repeat tick 10s later does NOT spin-loop or delete the failed Job.
        server.clear_writes();
        let out_b_hold = reconcile_fwenode(
            &client,
            &cfg,
            "node-b",
            false,
            t_fail + jiff::SignedDuration::from_secs(10),
        )
        .await?;
        assert_eq!(out_b_hold, NodeReconcileOutcome::Idle);
        assert!(server.writes().is_empty());
        assert!(
            server
                .get_stored::<Job>(jobs_col, "fwe-probe-node-b")
                .is_some()
        );

        // Even if the failed Job is externally removed during cooldown, should_schedule_probe_job holds off.
        let failed_fn_b: FweNode = server
            .get_stored(&fwenodes_col, "node-b")
            .ok_or("missing FweNode node-b")?;
        assert!(!should_schedule_probe_job(
            &failed_fn_b,
            false,
            t_fail + jiff::SignedDuration::from_secs(120),
            86_400
        ));

        // After 24h cooldown expires, node-b cleans up the stale failed Job and launches J2.
        let t_retry1 = t_fail + jiff::SignedDuration::from_secs(86_401);
        let out_b_retry = reconcile_fwenode(&client, &cfg, "node-b", false, t_retry1).await?;
        assert_eq!(
            out_b_retry,
            NodeReconcileOutcome::ProbeScheduled {
                job_name: "fwe-probe-node-b".to_string()
            }
        );

        // When J2 also fails 15s later, it records a fresh ProbeFailed timestamp and starts a new 24h cooldown
        // (zero spin-loop on subsequent ticks!).
        server.fail_job("fwe-system", "fwe-probe-node-b", "NVML init failed", None)?;
        let t_fail2 = t_retry1 + jiff::SignedDuration::from_secs(15);
        let out_b_fail2 = reconcile_fwenode(&client, &cfg, "node-b", false, t_fail2).await?;
        assert!(matches!(
            out_b_fail2,
            NodeReconcileOutcome::ProbeFailed { .. }
        ));
        server.clear_writes();
        let out_b_hold2 = reconcile_fwenode(
            &client,
            &cfg,
            "node-b",
            false,
            t_fail2 + jiff::SignedDuration::from_secs(10),
        )
        .await?;
        assert_eq!(out_b_hold2, NodeReconcileOutcome::Idle);
        assert!(
            server.writes().is_empty(),
            "consecutive daily probe failures must not spin-loop"
        );

        // Re-probe failure on previously Probed=True node-a (where pod exits 0 with invalid JSON):
        // must preserve previously measured hardware capability fields across subsequent ticks AND
        // recover cleanly after 24h without wedging on the stale Succeeded Job!
        server.complete_job_with_log("fwe-system", "fwe-probe-node-a", "{not-json}")?;
        let t_bad_json = t_next_day + jiff::SignedDuration::from_secs(20);
        let out_a_bad = reconcile_fwenode(&client, &cfg, "node-a", false, t_bad_json).await?;
        assert!(matches!(
            out_a_bad,
            NodeReconcileOutcome::ProbeFailed { .. }
        ));

        // Next idle tick 10s later: zero writes, and previously measured `order_id`, `vram_bytes`, `page_size` remain intact!
        server.clear_writes();
        let out_a_hold = reconcile_fwenode(
            &client,
            &cfg,
            "node-a",
            false,
            t_bad_json + jiff::SignedDuration::from_secs(10),
        )
        .await?;
        assert_eq!(out_a_hold, NodeReconcileOutcome::Idle);
        assert!(server.writes().is_empty());
        let preserved_a: FweNode = server
            .get_stored(&fwenodes_col, "node-a")
            .ok_or("missing FweNode node-a")?;
        let preserved_st = preserved_a.status.as_ref().ok_or("missing status")?;
        assert_eq!(
            preserved_st
                .device
                .as_ref()
                .and_then(|d| d.order_id.as_deref()),
            Some("ieee-lane32@v1")
        );
        assert_eq!(
            preserved_st.memory.as_ref().and_then(|m| m.vram_bytes),
            Some(137_438_953_472)
        );
        assert_eq!(
            preserved_st.memory.as_ref().and_then(|m| m.page_size),
            Some(4096)
        );

        // 24h after bad-JSON Succeeded Job: stale Succeeded Job is deleted and a fresh Job is scheduled!
        let t_recover = t_bad_json + jiff::SignedDuration::from_secs(86_401);
        let out_a_recover = reconcile_fwenode(&client, &cfg, "node-a", false, t_recover).await?;
        assert_eq!(
            out_a_recover,
            NodeReconcileOutcome::ProbeScheduled {
                job_name: "fwe-probe-node-a".to_string()
            }
        );

        // If `node-a` loses its allocatable `amd.com/gpu` (`allocatable = 0`, `capacity = 1`),
        // SSA status patching removes `deviceResource` (`Some -> None`) cleanly with zero subsequent churn.
        let mut unhealthy_node_a = node_a.clone();
        if let Some(st) = unhealthy_node_a.status.as_mut()
            && let Some(alloc) = st.allocatable.as_mut()
        {
            alloc.insert("amd.com/gpu".to_string(), Quantity("0".to_string()));
        }
        server.seed("/api/v1/nodes", &unhealthy_node_a)?;
        let _ = sync_cluster_nodes(
            &client,
            &serving_refs,
            t_recover + jiff::SignedDuration::from_secs(5),
        )
        .await?;
        let updated_a: FweNode = server
            .get_stored(&fwenodes_col, "node-a")
            .ok_or("missing FweNode node-a")?;
        assert_eq!(
            updated_a
                .status
                .as_ref()
                .and_then(|s| s.device_resource.as_deref()),
            None,
            "unhealthy allocatable=0 GPU must clear deviceResource via SSA"
        );
        server.clear_writes();
        let _ = sync_cluster_nodes(
            &client,
            &serving_refs,
            t_recover + jiff::SignedDuration::from_secs(10),
        )
        .await?;
        assert!(
            server.writes().is_empty(),
            "Some -> None status removal must be idempotent on repeat sync"
        );
        Ok(())
    }

    #[tokio::test]
    async fn handles_long_node_names_evicted_pods_quantities_and_struct_validation()
    -> Result<(), Box<dyn std::error::Error>> {
        // Quantity edge cases: reject zero, support fractional binary & scientific decimal.
        assert_eq!(parse_k8s_memory_quantity("0"), None);
        assert_eq!(parse_k8s_memory_quantity("0Ki"), None);
        assert_eq!(parse_k8s_memory_quantity("0.0Gi"), None);
        assert_eq!(parse_k8s_memory_quantity("1.5Gi"), Some(1_610_612_736));
        assert_eq!(parse_k8s_memory_quantity("64e9"), Some(64_000_000_000));
        assert_eq!(
            parse_k8s_memory_quantity("128974848e3"),
            Some(128_974_848_000)
        );

        // NFD-labelled GPU node without device-plugin resource must report `device_resource: None`.
        let nfd_only = make_k8s_node(
            "node-nfd-only",
            "amd64",
            &[("feature.node.kubernetes.io/pci-1002.present", "true")],
            "64Gi",
            None,
        );
        let nfd_st = status_from_node_labels(&nfd_only, Some(1), None);
        assert_eq!(nfd_st.vendor, Some(GpuVendor::Amd));
        assert_eq!(nfd_st.device_resource, None);

        // Direct struct validation in `status_from_probe_report` + `-0.0` canonicalization.
        let mut report =
            parse_probe_report_json(&fs::read_to_string(fixture_path("amdgpu_probe.json"))?)?;
        report.gpu_bandwidth_gbps = Some(-0.0);
        let st_neg_zero = status_from_probe_report(&report, Some(1), None)?;
        let bw = st_neg_zero.bandwidth.as_ref().ok_or("missing bw")?;
        assert!(!bw.gpu_gbps.is_sign_negative());

        let mut invalid_struct = report;
        invalid_struct.system_memory_bytes = 0;
        assert!(status_from_probe_report(&invalid_struct, Some(1), None).is_err());

        // >63-char node name and empty/hyphen job names produce valid Kubernetes labels and nodeAffinity.
        let empty_job = probe_job_name("---");
        assert!(!empty_job.ends_with('-'));
        assert!(empty_job.len() <= 63);

        let long_node_name = format!("{}.cluster.example.invalid", "a".repeat(55));
        let long_fwe_node = super::new_fwe_node(&long_node_name);
        let long_job = super::build_node_probe_job(
            "fwe-system",
            &long_fwe_node,
            None,
            Some(GpuVendor::Amd),
            Some("amd.com/gpu"),
            Some(600),
            "ghcr.io/xerootg/fwe-engine:test",
        );
        let label_key = format!("{API_GROUP}/node");
        let label_val = long_job
            .metadata
            .labels
            .as_ref()
            .and_then(|l| l.get(&label_key))
            .ok_or("missing node label")?;
        assert!(super::is_valid_k8s_label_value(label_val));
        let pod_spec = long_job
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .ok_or("missing pod spec")?;
        assert!(pod_spec.node_selector.is_none());
        assert!(pod_spec.affinity.is_some());

        // Terminating Job (`deletion_timestamp.is_some()`) short-circuits, and `fetch_job_pod_log`
        // prefers a `Succeeded` pod over an earlier evicted/failed pod.
        let server = MockApiserver::new();
        let client = server.client();
        let fwenodes_col = format!("/apis/{API_GROUP}/{API_VERSION}/fwenodes");
        let jobs_col = "/apis/batch/v1/namespaces/fwe-system/jobs";
        let pods_col = "/api/v1/namespaces/fwe-system/pods";

        let mut fn_d = super::new_fwe_node("node-d");
        fn_d.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_d)?;

        let mut deleting_job = super::build_node_probe_job(
            "fwe-system",
            &fn_d,
            None,
            Some(GpuVendor::Intel),
            None,
            Some(600),
            "ghcr.io/xerootg/fwe-engine:test",
        );
        deleting_job.metadata.deletion_timestamp =
            Some(k8s_openapi::apimachinery::pkg::apis::meta::v1::Time(
                k8s_openapi::jiff::Timestamp::UNIX_EPOCH,
            ));
        server.seed(jobs_col, &deleting_job)?;

        let cfg = NodeReconcileConfig::new("fwe-system", "ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T00:00:00Z".parse()?;
        let out_del = reconcile_fwenode(&client, &cfg, "node-d", false, t0).await?;
        assert_eq!(
            out_del,
            NodeReconcileOutcome::ProbeRunning {
                job_name: "fwe-probe-node-d".to_string()
            }
        );

        // Replace with completed Job that had:
        // (a) an un-GC'd `Succeeded` pod from a PRIOR deleted Job UID (`a-prior-job-pod` with invalid JSON),
        // (b) an evicted pod sorting ahead (`a-evicted-pod`), and
        // (c) the current Job's `Succeeded` pod emitting C library stderr lines before the JSON report line!
        deleting_job.metadata.deletion_timestamp = None;
        server.seed(jobs_col, &deleting_job)?;
        let xe_compact: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(fixture_path("xe_probe.json"))?)?;
        let mixed_stderr_and_stdout = format!(
            "/usr/share/libdrm/amdgpu.ids: No such file or directory\n{}\n",
            serde_json::to_string(&xe_compact)?
        );
        server.complete_job_with_log("fwe-system", "fwe-probe-node-d", &mixed_stderr_and_stdout)?;

        let mut stale_uid_labels = BTreeMap::new();
        stale_uid_labels.insert(
            "batch.kubernetes.io/job-name".to_string(),
            "fwe-probe-node-d".to_string(),
        );
        stale_uid_labels.insert(
            "batch.kubernetes.io/controller-uid".to_string(),
            "stale-prior-job-uid".to_string(),
        );
        let stale_prior_pod = k8s_openapi::api::core::v1::Pod {
            metadata: ObjectMeta {
                name: Some("0-stale-prior-pod".to_string()),
                namespace: Some("fwe-system".to_string()),
                labels: Some(stale_uid_labels),
                ..Default::default()
            },
            status: Some(k8s_openapi::api::core::v1::PodStatus {
                phase: Some("Succeeded".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        server.seed(pods_col, &stale_prior_pod)?;

        let active_job_d: Job = server
            .get_stored(jobs_col, "fwe-probe-node-d")
            .ok_or("missing Job fwe-probe-node-d")?;
        let active_uid_d = active_job_d.metadata.uid.clone().unwrap_or_default();

        let mut evicted_labels = BTreeMap::new();
        evicted_labels.insert(
            "batch.kubernetes.io/job-name".to_string(),
            "fwe-probe-node-d".to_string(),
        );
        evicted_labels.insert(
            "batch.kubernetes.io/controller-uid".to_string(),
            active_uid_d,
        );
        let evicted_pod = k8s_openapi::api::core::v1::Pod {
            metadata: ObjectMeta {
                name: Some("a-evicted-pod".to_string()),
                namespace: Some("fwe-system".to_string()),
                labels: Some(evicted_labels),
                ..Default::default()
            },
            status: Some(k8s_openapi::api::core::v1::PodStatus {
                phase: Some("Failed".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        server.seed(pods_col, &evicted_pod)?;

        let out_xe = reconcile_fwenode(&client, &cfg, "node-d", false, t0).await?;
        assert_eq!(
            out_xe,
            NodeReconcileOutcome::ProbeCompleted {
                job_name: "fwe-probe-node-d".to_string()
            }
        );
        let done_d: FweNode = server
            .get_stored(&fwenodes_col, "node-d")
            .ok_or("missing FweNode node-d")?;
        assert_eq!(
            done_d.status.as_ref().and_then(|s| s.driver),
            Some(GpuDriver::Xe)
        );

        // Clock-skew immunity: even if a target node's RTC reported `measured_at` years behind `now`,
        // `status_from_probe_report` stamps `Condition.last_transition_time` with controller `now`
        // so `should_schedule_probe_job` does not immediately re-trigger!
        let mut skewed_report = parse_probe_report_json(&mixed_stderr_and_stdout)?;
        skewed_report.measured_at = Some("2020-01-01T00:00:00Z".to_string());
        let skewed_status = status_from_probe_report(&skewed_report, Some(1), Some(t0))?;
        let mut skewed_node = super::new_fwe_node("node-skewed");
        skewed_node.spec = FweNodeSpec { probe: true };
        skewed_node.status = Some(skewed_status);
        assert!(!should_schedule_probe_job(
            &skewed_node,
            false,
            t0 + jiff::SignedDuration::from_secs(60),
            86_400
        ));

        // Non-NFD arm64 GPU node with `allocatable = 0, capacity = 1` stays tracked, preserves
        // `vendor = Nvidia`, and clears `device_resource` to `None`.
        let mut arm_unhealthy = make_k8s_node(
            "node-arm-gpu",
            "arm64",
            &[],
            "128Gi",
            Some(("nvidia.com/gpu", "1")),
        );
        server.seed("/api/v1/nodes", &arm_unhealthy)?;
        let _ = sync_cluster_nodes(&client, &BTreeSet::new(), t0).await?;
        if let Some(st) = arm_unhealthy.status.as_mut()
            && let Some(alloc) = st.allocatable.as_mut()
        {
            alloc.insert("nvidia.com/gpu".to_string(), Quantity("0".to_string()));
        }
        server.seed("/api/v1/nodes", &arm_unhealthy)?;
        let synced_arm = sync_cluster_nodes(
            &client,
            &BTreeSet::new(),
            t0 + jiff::SignedDuration::from_secs(5),
        )
        .await?;
        assert!(synced_arm.contains(&"node-arm-gpu".to_string()));
        let stored_arm: FweNode = server
            .get_stored(&fwenodes_col, "node-arm-gpu")
            .ok_or("missing FweNode node-arm-gpu")?;
        assert_eq!(
            stored_arm.status.as_ref().and_then(|s| s.vendor),
            Some(GpuVendor::Nvidia)
        );
        assert_eq!(
            stored_arm
                .status
                .as_ref()
                .and_then(|s| s.device_resource.as_deref()),
            None
        );

        // Dangling `ProbeInProgress` with no Job present and `node_is_serving = true` resets cleanly.
        let k8s_node_e = make_k8s_node("node-e", "amd64", &[], "64Gi", Some(("amd.com/gpu", "1")));
        server.seed("/api/v1/nodes", &k8s_node_e)?;
        let mut fn_e = super::new_fwe_node("node-e");
        fn_e.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_e)?;
        let _ = reconcile_fwenode(&client, &cfg, "node-e", false, t0).await?;
        // Simulate external Job deletion when a serving window opens (`node_is_serving = true`).
        let jobs_api: kube::Api<Job> = kube::Api::namespaced(client.clone(), "fwe-system");
        super::delete_job_if_exists(&jobs_api, "fwe-probe-node-e").await?;
        let out_e = reconcile_fwenode(
            &client,
            &cfg,
            "node-e",
            true,
            t0 + jiff::SignedDuration::from_secs(5),
        )
        .await?;
        assert_eq!(out_e, NodeReconcileOutcome::Idle);
        let stored_e: FweNode = server
            .get_stored(&fwenodes_col, "node-e")
            .ok_or("missing FweNode node-e")?;
        assert_eq!(
            stored_e
                .status
                .as_ref()
                .map(|s| s.conditions[0].reason.as_str()),
            Some("NoProbeYet"),
            "dangling ProbeInProgress must clear when no Job exists and node enters Serving"
        );
        Ok(())
    }

    #[tokio::test]
    async fn handles_job_uid_replacement_taints_deadlines_and_name_collisions()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Punctuation-distinct node names (`worker.1` vs `worker-1`, `node/1` vs `node-1`)
        // must never collide on Job name or sanitized label value.
        assert_ne!(probe_job_name("worker.1"), probe_job_name("worker-1"));
        assert_ne!(probe_job_name("Node-A"), probe_job_name("node-a"));
        assert_ne!(
            super::sanitize_node_label_value("node/1"),
            super::sanitize_node_label_value("node-1")
        );
        assert_ne!(
            super::sanitize_node_label_value("-node-1-"),
            super::sanitize_node_label_value("node-1")
        );

        // 2. Multi-tainted node (`nvidia.com/gpu=present:NoSchedule` + zone taint + cordon taint)
        // produces GPU + zone tolerations, skips `node.kubernetes.io/unschedulable`, and sets activeDeadlineSeconds.
        let mut tainted_node = make_k8s_node(
            "node-tainted",
            "arm64",
            &[],
            "128Gi",
            Some(("nvidia.com/gpu", "1")),
        );
        tainted_node.spec = Some(k8s_openapi::api::core::v1::NodeSpec {
            taints: Some(vec![
                k8s_openapi::api::core::v1::Taint {
                    key: "nvidia.com/gpu".to_string(),
                    value: Some("present".to_string()),
                    effect: "NoSchedule".to_string(),
                    time_added: None,
                },
                k8s_openapi::api::core::v1::Taint {
                    key: "topology.example.invalid/zone".to_string(),
                    value: Some("remote".to_string()),
                    effect: "NoSchedule".to_string(),
                    time_added: None,
                },
                k8s_openapi::api::core::v1::Taint {
                    key: "node.kubernetes.io/unschedulable".to_string(),
                    value: None,
                    effect: "NoSchedule".to_string(),
                    time_added: None,
                },
            ]),
            ..Default::default()
        });
        let fn_tainted = super::new_fwe_node("node-tainted");
        let tainted_job = super::build_node_probe_job(
            "fwe-system",
            &fn_tainted,
            Some(&tainted_node),
            Some(GpuVendor::Nvidia),
            Some("nvidia.com/gpu"),
            Some(600),
            "ghcr.io/xerootg/fwe-engine:test",
        );
        let j_spec = tainted_job.spec.as_ref().ok_or("missing job spec")?;
        assert_eq!(j_spec.active_deadline_seconds, Some(600));
        let tols = j_spec
            .template
            .spec
            .as_ref()
            .and_then(|s| s.tolerations.as_ref())
            .ok_or("missing tolerations")?;
        assert!(
            tols.iter()
                .any(|t| t.key.as_deref() == Some("topology.example.invalid/zone"))
        );
        assert!(
            !tols
                .iter()
                .any(|t| t.key.as_deref() == Some("node.kubernetes.io/unschedulable")),
            "cordoned node taint must not be tolerated by probe Jobs"
        );

        // 3. During a 24h `ProbeFailed` cooldown from `J1`, if an operator deletes `J1` and triggers a
        // new Job `J2` (distinct `uid`) that succeeds, `reconcile_fwenode` ingests `J2` instead of deleting it unread!
        let server = MockApiserver::new();
        let client = server.client();
        let fwenodes_col = format!("/apis/{API_GROUP}/{API_VERSION}/fwenodes");
        let jobs_col = "/apis/batch/v1/namespaces/fwe-system/jobs";
        let cfg = NodeReconcileConfig::new("fwe-system", "ghcr.io/xerootg/fwe-engine:test");
        let t0: Timestamp = "2026-12-19T00:00:00Z".parse()?;

        let k8s_node_f = make_k8s_node("node-f", "amd64", &[], "64Gi", Some(("amd.com/gpu", "1")));
        server.seed("/api/v1/nodes", &k8s_node_f)?;
        let mut fn_f = super::new_fwe_node("node-f");
        fn_f.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_f)?;

        let _ = reconcile_fwenode(&client, &cfg, "node-f", false, t0).await?;
        server.fail_job("fwe-system", "fwe-probe-node-f", "driver missing", None)?;
        let out_j1 = reconcile_fwenode(
            &client,
            &cfg,
            "node-f",
            false,
            t0 + jiff::SignedDuration::from_secs(10),
        )
        .await?;
        assert!(matches!(out_j1, NodeReconcileOutcome::ProbeFailed { .. }));

        // Operator fixes node, deletes `J1`, and runs `J2` (new UID) 60s later (inside J1's 24h cooldown):
        let jobs_api: kube::Api<Job> = kube::Api::namespaced(client.clone(), "fwe-system");
        super::delete_job_if_exists(&jobs_api, "fwe-probe-node-f").await?;
        let j2_template = super::build_node_probe_job(
            "fwe-system",
            &fn_f,
            None,
            Some(GpuVendor::Amd),
            None,
            Some(600),
            &cfg.probe_image,
        );
        let _ = jobs_api
            .create(&kube::api::PostParams::default(), &j2_template)
            .await?;
        let amd_stdout = fs::read_to_string(fixture_path("amdgpu_probe.json"))?;
        server.complete_job_with_log("fwe-system", "fwe-probe-node-f", &amd_stdout)?;

        let t_j2 = t0 + jiff::SignedDuration::from_secs(70);
        let out_j2 = reconcile_fwenode(&client, &cfg, "node-f", false, t_j2).await?;
        assert_eq!(
            out_j2,
            NodeReconcileOutcome::ProbeCompleted {
                job_name: "fwe-probe-node-f".to_string()
            }
        );
        let probed_f: FweNode = server
            .get_stored(&fwenodes_col, "node-f")
            .ok_or("missing FweNode node-f")?;
        assert_eq!(
            probed_f.status.as_ref().map(|s| s.conditions[0].status),
            Some(ConditionStatus::True)
        );

        // 4. Cancelled Day-2 re-probe preserves Day-1 `last_probed_at` (`t_j2`) rather than resetting
        // the 24h cooldown to `now`:
        let t_day2 = t_j2 + jiff::SignedDuration::from_secs(86_405);
        let out_day2_start = reconcile_fwenode(&client, &cfg, "node-f", false, t_day2).await?;
        assert!(matches!(
            out_day2_start,
            NodeReconcileOutcome::ProbeScheduled { .. }
        ));
        // Serving window opens (`node_is_serving = true`): `reconcile_fwenode` directly cancels
        // the active Day-2 probe Job so it releases the GPU immediately!
        let out_cancelled = reconcile_fwenode(
            &client,
            &cfg,
            "node-f",
            true,
            t_day2 + jiff::SignedDuration::from_secs(5),
        )
        .await?;
        assert_eq!(out_cancelled, NodeReconcileOutcome::Idle);
        assert!(
            server
                .get_stored::<Job>(jobs_col, "fwe-probe-node-f")
                .is_none(),
            "active probe Job must be deleted when node enters Serving"
        );
        // Serving window closes 30s later: Day-2 re-probe runs immediately!
        let out_after_window = reconcile_fwenode(
            &client,
            &cfg,
            "node-f",
            false,
            t_day2 + jiff::SignedDuration::from_secs(35),
        )
        .await?;
        assert_eq!(
            out_after_window,
            NodeReconcileOutcome::ProbeScheduled {
                job_name: "fwe-probe-node-f".to_string()
            },
            "cancelled Day-2 probe must not reset the 24h cooldown clock"
        );

        // 5. Foreign probe Job with mismatched target node annotation is refused rather than cross-ingested,
        // and optimistic concurrency (`resourceVersion`) rejects stale status SSA patches with 409 Conflict:
        let fn_other = super::new_fwe_node("node-other");
        let mut foreign_job = super::build_node_probe_job(
            "fwe-system",
            &fn_other,
            None,
            None,
            None,
            Some(600),
            &cfg.probe_image,
        );
        foreign_job.metadata.name = Some("fwe-probe-node-f".to_string());
        server.seed(jobs_col, &foreign_job)?;
        assert!(
            reconcile_fwenode(
                &client,
                &cfg,
                "node-f",
                false,
                t_day2 + jiff::SignedDuration::from_secs(40)
            )
            .await
            .is_err()
        );

        // Unmarked foreign Job (no operator labels, annotations, or ownerReferences) is also refused:
        let unmarked_foreign = Job {
            metadata: ObjectMeta {
                name: Some("fwe-probe-node-f".to_string()),
                namespace: Some("fwe-system".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        server.seed(jobs_col, &unmarked_foreign)?;
        assert!(
            reconcile_fwenode(
                &client,
                &cfg,
                "node-f",
                false,
                t_day2 + jiff::SignedDuration::from_secs(45)
            )
            .await
            .is_err()
        );

        let current_f: FweNode = server
            .get_stored(&fwenodes_col, "node-f")
            .ok_or("missing FweNode node-f")?;
        let desired_st = current_f.status.clone().ok_or("missing status")?;
        let fwenodes_api: kube::Api<FweNode> = kube::Api::all(client.clone());
        let stale_patch = super::patch_fwenode_status_if_changed(
            &fwenodes_api,
            "node-f",
            Some("stale-rv-0"),
            None,
            &desired_st,
        )
        .await;
        assert!(stale_patch.is_err());

        // 6. Retrying manual Job (`backoffLimit: 2`, `failed: 1, active: 1`) stays `ProbeRunning`
        // without poisoning `last_probe_job_uid`, then succeeds when retry pod #2 completes with
        // >100 trailing driver teardown stderr lines!
        let mut fn_g = super::new_fwe_node("node-g");
        fn_g.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_g)?;
        let mut retrying_job = super::build_node_probe_job(
            "fwe-system",
            &fn_g,
            None,
            Some(GpuVendor::Amd),
            None,
            Some(600),
            &cfg.probe_image,
        );
        if let Some(spec) = retrying_job.spec.as_mut() {
            spec.backoff_limit = Some(2);
        }
        retrying_job.status = Some(k8s_openapi::api::batch::v1::JobStatus {
            active: Some(1),
            failed: Some(1),
            succeeded: Some(0),
            ..Default::default()
        });
        server.seed(jobs_col, &retrying_job)?;

        let out_retrying = reconcile_fwenode(&client, &cfg, "node-g", false, t0).await?;
        assert_eq!(
            out_retrying,
            NodeReconcileOutcome::ProbeRunning {
                job_name: "fwe-probe-node-g".to_string()
            },
            "retrying Job with active=1, failed=1 <= backoffLimit must stay ProbeRunning"
        );

        let amd_compact: serde_json::Value = serde_json::from_str(&amd_stdout)?;
        let mut verbose_teardown_log = format!("{}\n", serde_json::to_string(&amd_compact)?);
        for i in 0..100 {
            verbose_teardown_log.push_str(&format!("driver teardown diagnostic line {i}\n"));
        }
        server.complete_job_with_log("fwe-system", "fwe-probe-node-g", &verbose_teardown_log)?;
        let out_retry_done = reconcile_fwenode(
            &client,
            &cfg,
            "node-g",
            false,
            t0 + jiff::SignedDuration::from_secs(10),
        )
        .await?;
        assert_eq!(
            out_retry_done,
            NodeReconcileOutcome::ProbeCompleted {
                job_name: "fwe-probe-node-g".to_string()
            }
        );

        // 7. Leading '+' Quantity, SI GPU slice quantities (`"1k"`), mismatched `kubernetes.io/hostname`
        // fallback to `nodeAffinity`, custom `NoExecute` taint toleration, and cordoned / NotReady skip:
        assert_eq!(
            parse_k8s_memory_quantity("+64Gi"),
            Some(64 * 1024_u64.pow(3))
        );
        let mut fqdn_cordoned = make_k8s_node(
            "worker-1.internal",
            "amd64",
            &[("kubernetes.io/hostname", "worker-1")],
            "64Gi",
            Some(("amd.com/gpu", "1k")),
        );
        fqdn_cordoned.spec = Some(k8s_openapi::api::core::v1::NodeSpec {
            unschedulable: Some(true),
            taints: Some(vec![k8s_openapi::api::core::v1::Taint {
                key: "dedicated.example.invalid/gpu".to_string(),
                value: Some("true".to_string()),
                effect: "NoExecute".to_string(),
                time_added: None,
            }]),
            ..Default::default()
        });
        assert!(should_track_node(&fqdn_cordoned, &BTreeSet::new()));
        let mut fn_cordoned = super::new_fwe_node("worker-1.internal");
        fn_cordoned.spec = FweNodeSpec { probe: true };
        let fqdn_job = super::build_node_probe_job(
            "fwe-system",
            &fn_cordoned,
            Some(&fqdn_cordoned),
            Some(GpuVendor::Amd),
            Some("amd.com/gpu"),
            Some(600),
            &cfg.probe_image,
        );
        let fqdn_pod = fqdn_job
            .spec
            .as_ref()
            .and_then(|s| s.template.spec.as_ref())
            .ok_or("missing fqdn pod spec")?;
        assert!(
            fqdn_pod.node_selector.is_none() && fqdn_pod.affinity.is_some(),
            "node whose kubernetes.io/hostname differs from metadata.name must use nodeAffinity"
        );
        assert!(
            fqdn_pod
                .tolerations
                .as_ref()
                .is_some_and(|ts| ts.iter().any(|t| {
                    t.key.as_deref() == Some("dedicated.example.invalid/gpu")
                        && t.effect.as_deref() == Some("NoExecute")
                }))
        );

        server.seed("/api/v1/nodes", &fqdn_cordoned)?;
        server.seed(&fwenodes_col, &fn_cordoned)?;
        let out_cordoned = reconcile_fwenode(&client, &cfg, "worker-1.internal", false, t0).await?;
        assert_eq!(
            out_cordoned,
            NodeReconcileOutcome::Idle,
            "cordoned node must not schedule a doomed Pending probe Job"
        );

        // 8. Missing `v1/Node` and zero-allocatable (`capacity=1, allocatable=0`) GPU nodes skip
        // probe Job creation, and unified-memory NVIDIA (`vram_bytes: null`) parses cleanly while
        // `vram_bytes: 0` is rejected:
        let mut fn_prejoin = super::new_fwe_node("node-prejoin");
        fn_prejoin.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_prejoin)?;
        assert_eq!(
            reconcile_fwenode(&client, &cfg, "node-prejoin", false, t0).await?,
            NodeReconcileOutcome::Idle,
            "pre-join FweNode without v1/Node must wait until Node registers"
        );

        let mut node_zero_alloc = make_k8s_node(
            "node-zero-alloc",
            "arm64",
            &[],
            "128Gi",
            Some(("nvidia.com/gpu", "1")),
        );
        if let Some(st) = node_zero_alloc.status.as_mut()
            && let Some(alloc) = st.allocatable.as_mut()
        {
            alloc.insert("nvidia.com/gpu".to_string(), Quantity("0".to_string()));
        }
        server.seed("/api/v1/nodes", &node_zero_alloc)?;
        let mut fn_zero_alloc = super::new_fwe_node("node-zero-alloc");
        fn_zero_alloc.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_zero_alloc)?;
        assert_eq!(
            reconcile_fwenode(&client, &cfg, "node-zero-alloc", false, t0).await?,
            NodeReconcileOutcome::Idle,
            "device-plugin node with capacity>0 and allocatable=0 must wait for allocatable GPU"
        );

        let uma_nvidia = r#"{
            "arch": "arm64", "vendor": "nvidia", "driver": "nvidia",
            "pci_id": "10de:2e12", "device_name": "NVIDIA Unified UMA", "order_id": "cuda-mmvq-fourwarp-fastmath@028082ef8",
            "system_memory_bytes": 137438953472, "vram_bytes": null, "gtt_bytes": null, "page_size_bytes": 4096
        }"#;
        let uma_report = parse_probe_report_json(uma_nvidia)?;
        assert_eq!(uma_report.vram_bytes, None);

        let zero_vram_nvidia = r#"{
            "arch": "arm64", "vendor": "nvidia", "driver": "nvidia",
            "pci_id": "10de:2e12", "device_name": "NVIDIA Unified UMA", "order_id": "cuda-mmvq-fourwarp-fastmath@028082ef8",
            "system_memory_bytes": 137438953472, "vram_bytes": 0, "gtt_bytes": null, "page_size_bytes": 4096
        }"#;
        assert!(parse_probe_report_json(zero_vram_nvidia).is_err());

        // 9. CPU-only (`vendor == None`), static `nvidia.com/gpu.present=true` before device-plugin
        // capacity registration, and dual-GPU (`i915` allocatable=1 + `nvidia` allocatable=0) nodes
        // all hold off probing until the target vendor's GPU resource is allocatable:
        let node_cpu_tracked = make_k8s_node("node-cpu-tracked", "amd64", &[], "32Gi", None);
        server.seed("/api/v1/nodes", &node_cpu_tracked)?;
        let mut fn_cpu_tracked = super::new_fwe_node("node-cpu-tracked");
        fn_cpu_tracked.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_cpu_tracked)?;
        assert_eq!(
            reconcile_fwenode(&client, &cfg, "node-cpu-tracked", false, t0).await?,
            NodeReconcileOutcome::Idle
        );

        let node_nv_label_only = make_k8s_node(
            "node-nv-booting",
            "amd64",
            &[("nvidia.com/gpu.present", "true")],
            "64Gi",
            None,
        );
        server.seed("/api/v1/nodes", &node_nv_label_only)?;
        let mut fn_nv_booting = super::new_fwe_node("node-nv-booting");
        fn_nv_booting.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_nv_booting)?;
        assert_eq!(
            reconcile_fwenode(&client, &cfg, "node-nv-booting", false, t0).await?,
            NodeReconcileOutcome::Idle
        );

        let mut node_dual_gpu = make_k8s_node(
            "node-dual-gpu",
            "amd64",
            &[("nvidia.com/gpu.present", "true")],
            "64Gi",
            Some(("gpu.intel.com/i915", "1")),
        );
        if let Some(st) = node_dual_gpu.status.as_mut() {
            if let Some(cap) = st.capacity.as_mut() {
                cap.insert("nvidia.com/gpu".to_string(), Quantity("1".to_string()));
            }
            if let Some(alloc) = st.allocatable.as_mut() {
                alloc.insert("nvidia.com/gpu".to_string(), Quantity("0".to_string()));
            }
        }
        server.seed("/api/v1/nodes", &node_dual_gpu)?;
        let mut fn_dual_gpu = super::new_fwe_node("node-dual-gpu");
        fn_dual_gpu.spec = FweNodeSpec { probe: true };
        server.seed(&fwenodes_col, &fn_dual_gpu)?;
        assert_eq!(
            reconcile_fwenode(&client, &cfg, "node-dual-gpu", false, t0).await?,
            NodeReconcileOutcome::Idle
        );
        Ok(())
    }
}
