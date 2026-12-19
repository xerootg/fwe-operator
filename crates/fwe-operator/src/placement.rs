//! `FweExpertPlacement` controller: routing histogram CSV ingestion, `fwe_place` planning,
//! per-box `<box>.set` `ConfigMap` publication, coverage status, and advertised-set verification.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use fwe_operator_api::{
    API_GROUP, Condition, ConditionStatus, FweExpertPlacement, FweExpertPlacementSpec,
    FweExpertPlacementStatus, FweModel, ModelRoutedLayerLayout, PlacementBankSlotGroupStatus,
    PlacementBankSpec, PlacementBoxSetStatus, PlacementBoxSpec, PlacementConfigMapRef,
    PlacementCoverageStatus, PlacementPlanStatus, PlacementRank, PlacementServedBoxStatus,
};
use fwe_place::{
    DEFAULT_BANK_ALIGN_BYTES, ExpertKey, GIB, MIB, PartSource, PlaceError, PlacementInput,
    RemoteBoxSpec, RoutedLayer, RoutingRank, make_plan, parse_set, read_routing_csvs,
};
use jiff::Timestamp;
use k8s_openapi::api::core::v1::ConfigMap;
use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, OwnerReference};
use kube::api::{Api, DeleteParams, ListParams, Patch, PatchParams, PostParams};
use kube::{Client, Resource, ResourceExt};
use serde_json::json;
use thiserror::Error;

use crate::OperatorError;
use crate::model::CONDITION_VERIFIED;

/// Condition type set on [`FweExpertPlacementStatus`] when sets are published and advertised sets match.
pub const CONDITION_READY: &str = "Ready";

const FIELD_MANAGER: &str = "fwe-operator";
const COMPONENT_PLACEMENT_SET: &str = "expert-placement-set";
const TWO_POW_64_F64: f64 = 18_446_744_073_709_551_616.0;

/// Label key recording the sanitized owning `FweExpertPlacement` name on set `ConfigMap`s.
#[must_use]
pub fn label_placement_key() -> String {
    format!("{API_GROUP}/placement")
}

/// Label key recording the sanitized box name on set `ConfigMap`s.
#[must_use]
pub fn label_box_key() -> String {
    format!("{API_GROUP}/box")
}

/// Label selector used to discover advertised-set `ConfigMap`s published by remote expert boxes.
#[must_use]
pub fn label_advertised_component_selector() -> String {
    format!("{API_GROUP}/component=advertised-set")
}

/// Annotation key recording the exact unmutated `FweExpertPlacement` name on set `ConfigMap`s.
#[must_use]
pub fn annotation_placement_name_key() -> String {
    format!("{API_GROUP}/placement-name")
}

/// Annotation key recording the exact unmutated remote box name on set `ConfigMap`s.
#[must_use]
pub fn annotation_box_name_key() -> String {
    format!("{API_GROUP}/box-name")
}

/// Annotation key recording the lowercase 64-hex SHA-256 of `<box>.set` on set `ConfigMap`s.
#[must_use]
pub fn annotation_set_sha256_key() -> String {
    format!("{API_GROUP}/set-sha256")
}

/// Annotation key recording an RFC 3339 publication timestamp on advertised-set `ConfigMap`s.
#[must_use]
pub fn annotation_advertised_at_key() -> String {
    format!("{API_GROUP}/advertised-at")
}

/// Errors returned while validating `FweExpertPlacement` specs or reconstructing model layers.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PlacementError {
    /// Invalid or inconsistent `FweExpertPlacement.spec` field.
    #[error("invalid FweExpertPlacement spec: {0}")]
    InvalidSpec(String),

    /// Invalid routed-expert layer metadata on the referenced `FweModel.status`.
    #[error("invalid FweModel routedLayers: {0}")]
    InvalidModelLayers(String),

    /// Underlying `fwe_place` planning or parsing failure.
    #[error(transparent)]
    Place(#[from] PlaceError),
}

/// Validated, unit-normalized representation of [`FweExpertPlacementSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedPlacementSpec {
    /// Trimmed `FweModel` name in the same namespace.
    pub model: String,
    /// Optional subset of zero-based layer indices eligible for remote box placement.
    pub only_layers: BTreeSet<u32>,
    /// Routing CSV `ConfigMap` reference.
    pub routing_csv: PlacementConfigMapRef,
    /// Selection counter ranking mode.
    pub rank: RoutingRank,
    /// Host bank capacity in bytes.
    pub bank_bytes: u64,
    /// Power-of-two host bank slot alignment in bytes.
    pub align_bytes: u64,
    /// Host bank memory-valve overlap tail capacity in bytes.
    pub overlap_bytes: u64,
    /// Validated remote box targets in config order.
    pub boxes: Vec<RemoteBoxSpec>,
}

/// Action summary returned by [`reconcile_fweexpertplacement`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlacementReconcileOutcome {
    /// Names of `<box>-set` `ConfigMap`s newly created during this reconcile call.
    pub created_config_maps: Vec<String>,
    /// Names of `<box>-set` `ConfigMap`s updated in place because `.set` bytes or metadata changed.
    pub updated_config_maps: Vec<String>,
    /// Names of `<box>-set` `ConfigMap`s left untouched because their `.set` bytes and metadata already matched.
    pub unchanged_config_maps: Vec<String>,
    /// Names of orphan `<box>-set` `ConfigMap`s deleted because their box left `spec.boxes`.
    pub deleted_config_maps: Vec<String>,
    /// Box names whose advertised served `.set` did not match the planned set.
    pub mismatched_boxes: Vec<String>,
    /// Whether the `FweExpertPlacement` ended this reconcile call with `Ready=True`.
    pub ready: bool,
}

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0_u32; 64];
    let (words_be, _) = block.as_chunks::<4>();
    for (dst, src) in w.iter_mut().zip(words_be) {
        *dst = u32::from_be_bytes(*src);
    }
    for i in 16..64 {
        let w15 = w[i - 15];
        let w2 = w[i - 2];
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (&k_i, &w_i) in SHA256_K.iter().zip(&w) {
        let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(sum1)
            .wrapping_add(ch)
            .wrapping_add(k_i)
            .wrapping_add(w_i);
        let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = sum0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Computes the FIPS 180-4 SHA-256 digest of `bytes` as a 64-character lowercase hexadecimal string.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut state = SHA256_H0;
    let (blocks, rem) = bytes.as_chunks::<64>();
    for block in blocks {
        sha256_compress(&mut state, block);
    }

    let mut tail = [0_u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        sha256_compress(&mut state, &tail);
        tail = [0_u8; 64];
    }
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &tail);

    let mut out = String::with_capacity(64);
    for word in state {
        let _ = write!(out, "{word:08x}");
    }
    out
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

/// Computes the deterministic `ConfigMap` name (`<= 63` DNS-1123 label characters) for `(placement_name, box_name)`.
///
/// Uses `<placement_name>-<box_name>-set` directly when both inputs are DNS-1123 labels and the
/// combined name is at most 63 characters; otherwise falls back to `fwe-set-...-<16hex>` whose
/// hex suffix is strictly disjoint from `*-set`.
#[must_use]
pub fn placement_set_config_map_name(placement_name: &str, box_name: &str) -> String {
    if is_dns1123_label(placement_name) && is_dns1123_label(box_name) {
        let direct = format!("{placement_name}-{box_name}-set");
        if direct.len() <= 63 {
            return direct;
        }
    }

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_feed_len_prefixed(&mut hash, placement_name);
    fnv1a_feed_len_prefixed(&mut hash, box_name);
    let suffix = format!("{hash:016x}");

    let p_frag = sanitize_dns_fragment(placement_name, 19);
    let b_frag = sanitize_dns_fragment(box_name, 17);
    match (p_frag.is_empty(), b_frag.is_empty()) {
        (false, false) => format!("fwe-set-{p_frag}-{b_frag}-{suffix}"),
        (false, true) => format!("fwe-set-{p_frag}-{suffix}"),
        (true, false) => format!("fwe-set-{b_frag}-{suffix}"),
        (true, true) => format!("fwe-set-{suffix}"),
    }
}

/// Returns the `.data` entry key (`"<box_name>.set"`) inside a box's set `ConfigMap`.
#[must_use]
pub fn placement_set_data_key(box_name: &str) -> String {
    format!("{box_name}.set")
}

fn scale_unit_to_bytes(val: f64, unit_bytes: u64, field: &str) -> Result<u64, PlacementError> {
    if !val.is_finite() || val < 0.0 {
        return Err(PlacementError::InvalidSpec(format!(
            "`{field}` must be a finite non-negative number (got {val})"
        )));
    }
    #[allow(clippy::cast_precision_loss)]
    let scaled = val * (unit_bytes as f64);
    if !scaled.is_finite() || !(0.0..TWO_POW_64_F64).contains(&scaled) {
        return Err(PlacementError::InvalidSpec(format!(
            "`{field}` ({val}) overflows 64-bit byte count"
        )));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(scaled as u64)
}

fn validate_config_map_ref(
    cm_ref: &PlacementConfigMapRef,
    field: &str,
) -> Result<(), PlacementError> {
    let trimmed = cm_ref.config_map.trim();
    if trimmed.is_empty() || trimmed != cm_ref.config_map {
        return Err(PlacementError::InvalidSpec(format!(
            "`{field}.configMap` must be a non-empty trimmed ConfigMap name"
        )));
    }
    if let Some(k) = cm_ref.key.as_deref()
        && !is_valid_config_map_key(k)
    {
        return Err(PlacementError::InvalidSpec(format!(
            "`{field}.key` `{k}` is not a valid Kubernetes ConfigMap key"
        )));
    }
    Ok(())
}

fn parse_bank_spec(bank: &PlacementBankSpec) -> Result<(u64, u64, u64), PlacementError> {
    let bank_bytes = match (bank.mib, bank.bytes) {
        (Some(m), None) => scale_unit_to_bytes(m, MIB, "spec.bank.mib")?,
        (None, Some(b)) => b,
        (Some(_), Some(_)) => {
            return Err(PlacementError::InvalidSpec(
                "`spec.bank.mib` and `spec.bank.bytes` are mutually exclusive".to_string(),
            ));
        }
        (None, None) => {
            return Err(PlacementError::InvalidSpec(
                "one of `spec.bank.mib` or `spec.bank.bytes` must be specified".to_string(),
            ));
        }
    };

    let align_bytes = match (bank.align_mib, bank.align_bytes) {
        (Some(m), None) => scale_unit_to_bytes(m, MIB, "spec.bank.alignMiB")?,
        (None, Some(b)) => b,
        (None, None) => DEFAULT_BANK_ALIGN_BYTES,
        (Some(_), Some(_)) => {
            return Err(PlacementError::InvalidSpec(
                "`spec.bank.alignMiB` and `spec.bank.alignBytes` are mutually exclusive"
                    .to_string(),
            ));
        }
    };
    if !align_bytes.is_power_of_two() {
        return Err(PlacementError::InvalidSpec(format!(
            "bank slot alignment `{align_bytes}` bytes must be a non-zero power of two"
        )));
    }

    let overlap_bytes = match (bank.overlap_mib, bank.overlap_bytes) {
        (Some(m), None) => scale_unit_to_bytes(m, MIB, "spec.bank.overlapMiB")?,
        (None, Some(b)) => b,
        (None, None) => 0,
        (Some(_), Some(_)) => {
            return Err(PlacementError::InvalidSpec(
                "`spec.bank.overlapMiB` and `spec.bank.overlapBytes` are mutually exclusive"
                    .to_string(),
            ));
        }
    };

    Ok((bank_bytes, align_bytes, overlap_bytes))
}

fn parse_box_spec(
    idx: usize,
    box_spec: &PlacementBoxSpec,
) -> Result<RemoteBoxSpec, PlacementError> {
    if !is_valid_box_set_stem(&box_spec.name) {
        return Err(PlacementError::InvalidSpec(format!(
            "`spec.boxes[{idx}].name` `{}` must be 1..=249 ConfigMap key characters and not `bank` or `plan`",
            box_spec.name
        )));
    }
    if let Some(node) = box_spec.node.as_deref()
        && (node.is_empty() || node != node.trim())
    {
        return Err(PlacementError::InvalidSpec(format!(
            "`spec.boxes[{idx}].node` must be non-empty and trimmed when specified"
        )));
    }
    if let Some(comp) = box_spec.compute.as_ref()
        && let Some(arch) = comp.arch.as_deref()
        && (arch.is_empty() || arch != arch.trim())
    {
        return Err(PlacementError::InvalidSpec(format!(
            "`spec.boxes[{idx}].compute.arch` must be non-empty and trimmed when specified"
        )));
    }
    if let Some(adv_ref) = box_spec.advertised_set.as_ref() {
        validate_config_map_ref(adv_ref, &format!("spec.boxes[{idx}].advertisedSet"))?;
    }

    let budget_bytes = match (
        box_spec.budget_gib,
        box_spec.budget_mib,
        box_spec.budget_bytes,
    ) {
        (Some(g), None, None) => {
            scale_unit_to_bytes(g, GIB, &format!("spec.boxes[{idx}].budgetGiB"))?
        }
        (None, Some(m), None) => {
            scale_unit_to_bytes(m, MIB, &format!("spec.boxes[{idx}].budgetMiB"))?
        }
        (None, None, Some(b)) => b,
        (None, None, None) => {
            return Err(PlacementError::InvalidSpec(format!(
                "box `{}` must specify exactly one of `budgetGiB`, `budgetMiB`, or `budgetBytes`",
                box_spec.name
            )));
        }
        _ => {
            return Err(PlacementError::InvalidSpec(format!(
                "box `{}` specifies multiple budget fields (`budgetGiB`, `budgetMiB`, `budgetBytes` are mutually exclusive)",
                box_spec.name
            )));
        }
    };

    let parsed_combos = match box_spec.combos.as_ref() {
        None => None,
        Some(list) => {
            let mut pairs = Vec::with_capacity(list.len());
            for (c_idx, pair) in list.iter().enumerate() {
                let [gate_up, down] = pair.as_slice() else {
                    return Err(PlacementError::InvalidSpec(format!(
                        "box `{}` `combos[{c_idx}]` must contain exactly 2 GGML type ids `[gate_up, down]`, found {}",
                        box_spec.name,
                        pair.len()
                    )));
                };
                pairs.push((*gate_up, *down));
            }
            Some(pairs)
        }
    };

    Ok(RemoteBoxSpec::new(
        &box_spec.name,
        budget_bytes,
        parsed_combos,
    )?)
}

/// Validates and normalizes an [`FweExpertPlacementSpec`] into byte-exact [`fwe_place`] inputs.
pub fn validate_placement_spec(
    spec: &FweExpertPlacementSpec,
) -> Result<ValidatedPlacementSpec, PlacementError> {
    let trimmed_model = spec.model.trim();
    if trimmed_model.is_empty() || trimmed_model != spec.model {
        return Err(PlacementError::InvalidSpec(
            "`spec.model` must be a non-empty trimmed FweModel name".to_string(),
        ));
    }
    validate_config_map_ref(&spec.routing.csv, "spec.routing.csv")?;

    let mut only_layers = BTreeSet::new();
    for &layer in &spec.layers {
        if !only_layers.insert(layer) {
            return Err(PlacementError::InvalidSpec(format!(
                "duplicate layer index `{layer}` in `spec.layers`"
            )));
        }
    }

    let (bank_bytes, align_bytes, overlap_bytes) = parse_bank_spec(&spec.bank)?;

    let mut seen_boxes = BTreeSet::new();
    let mut boxes = Vec::with_capacity(spec.boxes.len());
    for (idx, box_spec) in spec.boxes.iter().enumerate() {
        if !seen_boxes.insert(box_spec.name.as_str()) {
            return Err(PlacementError::InvalidSpec(format!(
                "duplicate box name `{}` in `spec.boxes`",
                box_spec.name
            )));
        }
        boxes.push(parse_box_spec(idx, box_spec)?);
    }

    let rank = match spec.routing.rank {
        PlacementRank::Decode => RoutingRank::Decode,
        PlacementRank::DecodeAndPrompt => RoutingRank::DecodeAndPrompt,
    };

    Ok(ValidatedPlacementSpec {
        model: spec.model.clone(),
        only_layers,
        routing_csv: spec.routing.csv.clone(),
        rank,
        bank_bytes,
        align_bytes,
        overlap_bytes,
        boxes,
    })
}

/// Reconstructs validated `fwe_place` [`RoutedLayer`] descriptors from [`FweModelStatus::routed_layers`](fwe_operator_api::FweModelStatus::routed_layers).
pub fn routed_layers_from_status(
    layers: &[ModelRoutedLayerLayout],
) -> Result<BTreeMap<u32, RoutedLayer>, PlacementError> {
    let mut out = BTreeMap::new();
    let mut expected_n_experts: Option<u32> = None;
    for lay in layers {
        if lay.gate_bytes == 0 || lay.up_bytes == 0 || lay.down_bytes == 0 {
            return Err(PlacementError::InvalidModelLayers(format!(
                "layer {} has a zero-byte expert matrix slice",
                lay.layer
            )));
        }
        if let Some(first_n) = expected_n_experts {
            if lay.n_experts != first_n {
                return Err(PlacementError::InvalidModelLayers(format!(
                    "layer {} reports {} experts, disagreeing with expected {}",
                    lay.layer, lay.n_experts, first_n
                )));
            }
        } else {
            expected_n_experts = Some(lay.n_experts);
        }
        let sources = [
            PartSource::new(0, 0, lay.gate_bytes),
            PartSource::new(0, 0, lay.up_bytes),
            PartSource::new(0, 0, lay.down_bytes),
        ];
        let routed = RoutedLayer::new(
            lay.layer,
            [lay.gate_type, lay.up_type, lay.down_type],
            [lay.gate_bytes, lay.up_bytes, lay.down_bytes],
            sources,
            lay.n_experts,
        )?;
        if out.insert(lay.layer, routed).is_some() {
            return Err(PlacementError::InvalidModelLayers(format!(
                "duplicate routed layer `{}` in FweModel status",
                lay.layer
            )));
        }
    }
    Ok(out)
}

/// Builds the deterministic per-box `<box>.set` [`ConfigMap`] owned by `placement`.
#[must_use]
pub fn build_set_config_map(
    namespace: &str,
    placement: &FweExpertPlacement,
    box_name: &str,
    set_text: &str,
    set_sha256: &str,
) -> ConfigMap {
    let placement_name = placement.name_any();
    let cm_name = placement_set_config_map_name(&placement_name, box_name);
    let data_key = placement_set_data_key(box_name);

    let mut labels = BTreeMap::new();
    labels.insert(
        "app.kubernetes.io/component".to_string(),
        COMPONENT_PLACEMENT_SET.to_string(),
    );
    labels.insert(
        "app.kubernetes.io/managed-by".to_string(),
        FIELD_MANAGER.to_string(),
    );
    labels.insert(label_box_key(), sanitize_label_value(box_name, "box"));
    labels.insert(
        label_placement_key(),
        sanitize_label_value(&placement_name, "placement"),
    );

    let mut annotations = BTreeMap::new();
    annotations.insert(annotation_box_name_key(), box_name.to_string());
    annotations.insert(annotation_placement_name_key(), placement_name.clone());
    annotations.insert(annotation_set_sha256_key(), set_sha256.to_string());

    let owner_references = placement
        .metadata
        .uid
        .as_deref()
        .filter(|u| !u.is_empty())
        .map(|uid| {
            vec![OwnerReference {
                api_version: FweExpertPlacement::api_version(&()).into_owned(),
                kind: FweExpertPlacement::kind(&()).into_owned(),
                name: placement_name,
                uid: uid.to_string(),
                controller: Some(true),
                block_owner_deletion: Some(true),
            }]
        });

    let mut data = BTreeMap::new();
    data.insert(data_key, set_text.to_string());

    ConfigMap {
        metadata: ObjectMeta {
            name: Some(cm_name),
            namespace: Some(namespace.to_string()),
            labels: Some(labels),
            annotations: Some(annotations),
            owner_references,
            ..Default::default()
        },
        data: Some(data),
        ..Default::default()
    }
}

/// Compares a box's raw advertised `.set` text against `planned_keys` using duplicate-free set equality.
///
/// Order differences between `fwe_place` (hottest-first for `mlock`) and `K3X_SETOUT` (`gid`-sorted)
/// are accepted when both represent the exact same set of `(layer, expert)` coordinates without duplicates.
#[must_use]
pub fn compare_advertised_set(
    planned_keys: &[ExpertKey],
    advertised_text: &str,
    advertised_at: Option<String>,
) -> PlacementServedBoxStatus {
    let parsed = match parse_set(advertised_text) {
        Ok(keys) => keys,
        Err(err) => {
            return PlacementServedBoxStatus {
                matches_plan: false,
                advertised_at,
                advertised_records: None,
                missing_records: None,
                extra_records: None,
                message: Some(format!("failed to parse advertised set: {err}")),
            };
        }
    };

    let planned_set: BTreeSet<ExpertKey> = planned_keys.iter().copied().collect();
    let mut adv_set: BTreeSet<ExpertKey> = BTreeSet::new();
    let mut duplicate_count: u64 = 0;
    for key in parsed {
        if !adv_set.insert(key) {
            duplicate_count = duplicate_count.saturating_add(1);
        }
    }

    let missing = planned_set.difference(&adv_set).count() as u64;
    let extra = adv_set.difference(&planned_set).count() as u64;
    let advertised_records = Some(adv_set.len() as u64);

    if missing == 0 && extra == 0 && duplicate_count == 0 {
        return PlacementServedBoxStatus {
            matches_plan: true,
            advertised_at,
            advertised_records,
            missing_records: None,
            extra_records: None,
            message: None,
        };
    }

    let mut parts = Vec::new();
    if missing > 0 {
        parts.push(format!("{missing} missing planned record(s)"));
    }
    if extra > 0 {
        parts.push(format!("{extra} unexpected extra record(s)"));
    }
    if duplicate_count > 0 {
        parts.push(format!("{duplicate_count} duplicate entry line(s)"));
    }

    PlacementServedBoxStatus {
        matches_plan: false,
        advertised_at,
        advertised_records,
        missing_records: (missing > 0).then_some(missing),
        extra_records: (extra > 0).then_some(extra),
        message: Some(parts.join(", ")),
    }
}

fn cm_target_box_name(cm: &ConfigMap) -> Option<&str> {
    let ann_key = annotation_box_name_key();
    if let Some(v) = cm
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_key))
        .filter(|s| !s.is_empty())
    {
        return Some(v.as_str());
    }
    let lbl_key = label_box_key();
    cm.metadata
        .labels
        .as_ref()
        .and_then(|l| l.get(&lbl_key))
        .filter(|s| !s.is_empty())
        .map(String::as_str)
}

fn set_config_map_is_owned_by(
    cm: &ConfigMap,
    placement: &FweExpertPlacement,
    expected_box: Option<&str>,
) -> bool {
    let placement_name = placement.name_any();
    let placement_uid = placement.metadata.uid.as_deref().unwrap_or("");
    let kind = FweExpertPlacement::kind(&());
    let api_version = FweExpertPlacement::api_version(&());

    if let Some(owners) = cm.metadata.owner_references.as_ref() {
        let matching: Vec<&OwnerReference> = owners
            .iter()
            .filter(|o| o.kind == kind.as_ref() && o.api_version == api_version.as_ref())
            .collect();
        if !matching.is_empty() {
            let owner_ok = matching.iter().any(|o| {
                o.name == placement_name && (placement_uid.is_empty() || o.uid == placement_uid)
            });
            if !owner_ok {
                return false;
            }
            return match expected_box {
                Some(b) => cm_target_box_name(cm) == Some(b),
                None => true,
            };
        }
    }

    if !placement_uid.is_empty() {
        return false;
    }

    let managed_ok = cm.metadata.labels.as_ref().is_some_and(|l| {
        l.get("app.kubernetes.io/managed-by").map(String::as_str) == Some(FIELD_MANAGER)
            && l.get("app.kubernetes.io/component").map(String::as_str)
                == Some(COMPONENT_PLACEMENT_SET)
    });
    if !managed_ok {
        return false;
    }
    let ann_key = annotation_placement_name_key();
    let placement_matches = cm
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_key))
        .is_some_and(|v| v == &placement_name);
    if !placement_matches {
        return false;
    }
    match expected_box {
        Some(b) => cm_target_box_name(cm) == Some(b),
        None => true,
    }
}

fn config_map_matches_desired(existing: &ConfigMap, desired: &ConfigMap) -> bool {
    if existing.immutable == Some(true) {
        return false;
    }
    if existing.binary_data.as_ref().is_some_and(|b| !b.is_empty()) {
        return false;
    }
    if existing.data != desired.data {
        return false;
    }
    if let Some(want_owners) = desired.metadata.owner_references.as_ref()
        && existing.metadata.owner_references.as_ref() != Some(want_owners)
    {
        return false;
    }
    if let Some(want_labels) = desired.metadata.labels.as_ref() {
        let Some(have_labels) = existing.metadata.labels.as_ref() else {
            return false;
        };
        if !want_labels
            .iter()
            .all(|(k, v)| have_labels.get(k) == Some(v))
        {
            return false;
        }
    }
    if let Some(want_anns) = desired.metadata.annotations.as_ref() {
        let Some(have_anns) = existing.metadata.annotations.as_ref() else {
            return false;
        };
        if !want_anns.iter().all(|(k, v)| have_anns.get(k) == Some(v)) {
            return false;
        }
    }
    true
}

fn merge_existing_config_map_meta(existing: &ConfigMap, mut desired: ConfigMap) -> ConfigMap {
    let mut labels = existing.metadata.labels.clone().unwrap_or_default();
    if let Some(want_labels) = desired.metadata.labels.take() {
        labels.extend(want_labels);
    }
    let mut annotations = existing.metadata.annotations.clone().unwrap_or_default();
    if let Some(want_anns) = desired.metadata.annotations.take() {
        annotations.extend(want_anns);
    }
    desired.metadata.labels = Some(labels);
    desired.metadata.annotations = Some(annotations);
    desired.metadata.uid.clone_from(&existing.metadata.uid);
    desired
        .metadata
        .resource_version
        .clone_from(&existing.metadata.resource_version);
    desired.binary_data = None;
    desired.immutable = None;
    desired
}

fn extract_config_map_text<'a>(
    cm: &'a ConfigMap,
    explicit_key: Option<&str>,
    fallback_keys: &[&str],
) -> Result<&'a str, String> {
    let cm_name = cm.metadata.name.as_deref().unwrap_or("<unnamed>");
    let Some(data) = cm.data.as_ref().filter(|d| !d.is_empty()) else {
        return Err(format!(
            "ConfigMap `{cm_name}` has no UTF-8 `.data` entries"
        ));
    };
    if let Some(k) = explicit_key {
        return data
            .get(k)
            .map(String::as_str)
            .ok_or_else(|| format!("ConfigMap `{cm_name}` does not contain `.data` key `{k}`"));
    }
    if data.len() == 1
        && let Some(sole) = data.values().next()
    {
        return Ok(sole.as_str());
    }
    for &candidate in fallback_keys {
        if let Some(val) = data.get(candidate) {
            return Ok(val.as_str());
        }
    }
    let keys: Vec<&str> = data.keys().map(String::as_str).collect();
    Err(format!(
        "ConfigMap `{cm_name}` has multiple `.data` keys ({}) and no explicit `key` was specified",
        keys.join(", ")
    ))
}

fn advertised_cm_matches_target(cm: &ConfigMap, placement_name: &str, box_name: &str) -> bool {
    if cm.metadata.deletion_timestamp.is_some() {
        return false;
    }
    let ann_p_key = annotation_placement_name_key();
    let lbl_p_key = label_placement_key();
    let placement_ok = if let Some(ann_p) = cm
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_p_key))
    {
        ann_p == placement_name
    } else if let Some(lbl_p) = cm.metadata.labels.as_ref().and_then(|l| l.get(&lbl_p_key)) {
        lbl_p == &sanitize_label_value(placement_name, "placement")
    } else {
        false
    };
    if !placement_ok {
        return false;
    }

    let ann_b_key = annotation_box_name_key();
    let lbl_b_key = label_box_key();
    if let Some(ann_b) = cm
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_b_key))
    {
        ann_b == box_name
    } else if let Some(lbl_b) = cm.metadata.labels.as_ref().and_then(|l| l.get(&lbl_b_key)) {
        lbl_b == &sanitize_label_value(box_name, "box")
    } else {
        false
    }
}

fn extract_advertised_at(cm: &ConfigMap) -> Result<Option<String>, String> {
    let ann_key = annotation_advertised_at_key();
    if let Some(raw) = cm
        .metadata
        .annotations
        .as_ref()
        .and_then(|a| a.get(&ann_key))
    {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if trimmed.parse::<Timestamp>().is_err() {
                let cm_name = cm.metadata.name.as_deref().unwrap_or("<unnamed>");
                return Err(format!(
                    "ConfigMap `{cm_name}` annotation `{ann_key}` (`{trimmed}`) is not a valid RFC 3339 timestamp"
                ));
            }
            return Ok(Some(trimmed.to_string()));
        }
    }
    Ok(cm
        .metadata
        .creation_timestamp
        .as_ref()
        .map(|t| t.0.to_string()))
}

fn evaluate_advertised_cm(
    cm: &ConfigMap,
    explicit_key: Option<&str>,
    box_name: &str,
    planned_keys: &[ExpertKey],
) -> PlacementServedBoxStatus {
    let advertised_at = match extract_advertised_at(cm) {
        Ok(ts) => ts,
        Err(err) => {
            return PlacementServedBoxStatus {
                matches_plan: false,
                advertised_at: None,
                advertised_records: None,
                missing_records: None,
                extra_records: None,
                message: Some(err),
            };
        }
    };
    let box_key = placement_set_data_key(box_name);
    let fallbacks = [box_key.as_str(), "served.set"];
    match extract_config_map_text(cm, explicit_key, &fallbacks) {
        Ok(text) => compare_advertised_set(planned_keys, text, advertised_at),
        Err(err) => PlacementServedBoxStatus {
            matches_plan: false,
            advertised_at,
            advertised_records: None,
            missing_records: None,
            extra_records: None,
            message: Some(err),
        },
    }
}

fn build_ready_conditions(
    prev_conditions: &[Condition],
    status: ConditionStatus,
    reason: &str,
    message: String,
    generation: Option<i64>,
    now: Timestamp,
) -> Vec<Condition> {
    let prev = prev_conditions.iter().find(|c| c.type_ == CONDITION_READY);
    let last_transition_time = match prev {
        Some(old) if old.status == status && old.last_transition_time.is_some() => {
            old.last_transition_time.clone()
        }
        _ => Some(now.to_string()),
    };
    let ready_cond = Condition {
        type_: CONDITION_READY.to_string(),
        status,
        reason: reason.to_string(),
        message,
        observed_generation: generation,
        last_transition_time,
    };

    let mut out = Vec::with_capacity(prev_conditions.len().max(1));
    out.push(ready_cond);
    for existing in prev_conditions {
        if existing.type_ != CONDITION_READY {
            out.push(existing.clone());
        }
    }
    out
}

fn status_preserving_published(
    prev_status: Option<&FweExpertPlacementStatus>,
    reason: &str,
    message: String,
    generation: Option<i64>,
    now: Timestamp,
) -> FweExpertPlacementStatus {
    let prev_conditions = prev_status.map_or(&[][..], |s| s.conditions.as_slice());
    FweExpertPlacementStatus {
        observed_generation: prev_status.and_then(|s| s.observed_generation),
        plan: prev_status.and_then(|s| s.plan.clone()),
        sets: prev_status.map(|s| s.sets.clone()).unwrap_or_default(),
        served: prev_status.map(|s| s.served.clone()).unwrap_or_default(),
        conditions: build_ready_conditions(
            prev_conditions,
            ConditionStatus::False,
            reason,
            message,
            generation,
            now,
        ),
    }
}

async fn delete_config_map_if_exists(
    api: &Api<ConfigMap>,
    name: &str,
) -> Result<(), OperatorError> {
    match api.delete(name, &DeleteParams::default()).await {
        Ok(_) => Ok(()),
        Err(kube::Error::Api(ae)) if ae.code == 404 => Ok(()),
        Err(err) => Err(OperatorError::from(err)),
    }
}

async fn patch_placement_status_if_changed(
    api: &Api<FweExpertPlacement>,
    namespace: &str,
    placement_name: &str,
    resource_version: Option<&str>,
    current: Option<&FweExpertPlacementStatus>,
    desired: &FweExpertPlacementStatus,
) -> Result<(), OperatorError> {
    if current == Some(desired) {
        return Ok(());
    }
    let mut meta = serde_json::Map::new();
    meta.insert(
        "name".to_string(),
        serde_json::Value::String(placement_name.to_string()),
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
        "apiVersion": FweExpertPlacement::api_version(&()),
        "kind": FweExpertPlacement::kind(&()),
        "metadata": meta,
        "status": desired,
    });
    let _ = api
        .patch_status(
            placement_name,
            &PatchParams::apply(FIELD_MANAGER).force(),
            &Patch::Apply(&body),
        )
        .await?;
    Ok(())
}

fn check_model_verified(model: &FweModel) -> Result<(), String> {
    if model.metadata.deletion_timestamp.is_some() {
        return Err(format!("FweModel `{}` is terminating", model.name_any()));
    }
    let Some(st) = model.status.as_ref() else {
        return Err(format!(
            "FweModel `{}` has not been verified yet (`status` is empty)",
            model.name_any()
        ));
    };
    let Some(cond) = st.conditions.iter().find(|c| c.type_ == CONDITION_VERIFIED) else {
        return Err(format!(
            "FweModel `{}` has no `{CONDITION_VERIFIED}` condition yet",
            model.name_any()
        ));
    };
    if cond.status != ConditionStatus::True {
        return Err(format!(
            "FweModel `{}` is not verified ({}: {})",
            model.name_any(),
            cond.reason,
            cond.message
        ));
    }
    match (model.metadata.generation, cond.observed_generation) {
        (Some(m_gen), Some(obs_gen)) if m_gen == obs_gen => Ok(()),
        (Some(m_gen), Some(obs_gen)) => Err(format!(
            "FweModel `{}` `{CONDITION_VERIFIED}` condition observedGeneration ({obs_gen}) lags metadata.generation ({m_gen})",
            model.name_any()
        )),
        (Some(m_gen), None) => Err(format!(
            "FweModel `{}` `{CONDITION_VERIFIED}` condition is missing observedGeneration for metadata.generation ({m_gen})",
            model.name_any()
        )),
        (None, _) => Ok(()),
    }
}

/// Reconciles one [`FweExpertPlacement`]:
/// - validates `spec` and verifies the referenced `FweModel` has `Verified=True` on its current generation,
/// - reads the routing histogram CSV `ConfigMap` and runs [`fwe_place::make_plan`],
/// - publishes per-box `<box>.set` `ConfigMap`s while writing **only** missing or changed boxes and removing orphans,
/// - compares any advertised served `.set` `ConfigMap`s against the plan (order-independent, duplicate-free),
/// - updates `FweExpertPlacement/status` via Server-Side Apply after all `ConfigMap` mutations succeed.
pub async fn reconcile_fweexpertplacement(
    client: &Client,
    namespace: &str,
    placement_name: &str,
    now: Timestamp,
) -> Result<PlacementReconcileOutcome, OperatorError> {
    let placements_api: Api<FweExpertPlacement> = Api::namespaced(client.clone(), namespace);
    let models_api: Api<FweModel> = Api::namespaced(client.clone(), namespace);
    let cms_api: Api<ConfigMap> = Api::namespaced(client.clone(), namespace);

    let Some(placement) = placements_api.get_opt(placement_name).await? else {
        return Ok(PlacementReconcileOutcome::default());
    };
    if placement.metadata.deletion_timestamp.is_some() {
        return Ok(PlacementReconcileOutcome::default());
    }

    let generation = placement.metadata.generation;
    let resource_version = placement.metadata.resource_version.clone();
    let rv = resource_version.as_deref();
    let prev_status = placement.status.as_ref();

    let validated = match validate_placement_spec(&placement.spec) {
        Ok(v) => v,
        Err(err) => {
            let desired = status_preserving_published(
                prev_status,
                "InvalidSpec",
                err.to_string(),
                generation,
                now,
            );
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
    };

    let Some(model) = models_api.get_opt(&validated.model).await? else {
        let desired = status_preserving_published(
            prev_status,
            "ModelNotFound",
            format!(
                "FweModel `{}` was not found in namespace `{namespace}`",
                validated.model
            ),
            generation,
            now,
        );
        patch_placement_status_if_changed(
            &placements_api,
            namespace,
            placement_name,
            rv,
            prev_status,
            &desired,
        )
        .await?;
        return Ok(PlacementReconcileOutcome::default());
    };

    if let Err(msg) = check_model_verified(&model) {
        let reason = if model.metadata.deletion_timestamp.is_some() {
            "ModelDeleting"
        } else {
            "ModelNotVerified"
        };
        let desired = status_preserving_published(prev_status, reason, msg, generation, now);
        patch_placement_status_if_changed(
            &placements_api,
            namespace,
            placement_name,
            rv,
            prev_status,
            &desired,
        )
        .await?;
        return Ok(PlacementReconcileOutcome::default());
    }

    let raw_routed_layers = model
        .status
        .as_ref()
        .map_or(&[][..], |s| s.routed_layers.as_slice());
    if raw_routed_layers.is_empty() {
        let desired = status_preserving_published(
            prev_status,
            "ModelHasNoRoutedLayers",
            format!(
                "FweModel `{}` status carries zero routed MoE layers",
                validated.model
            ),
            generation,
            now,
        );
        patch_placement_status_if_changed(
            &placements_api,
            namespace,
            placement_name,
            rv,
            prev_status,
            &desired,
        )
        .await?;
        return Ok(PlacementReconcileOutcome::default());
    }

    let every_layer = match routed_layers_from_status(raw_routed_layers) {
        Ok(m) => m,
        Err(err) => {
            let desired = status_preserving_published(
                prev_status,
                "InvalidModelLayers",
                err.to_string(),
                generation,
                now,
            );
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
    };

    for &layer_id in &validated.only_layers {
        if !every_layer.contains_key(&layer_id) {
            let desired = status_preserving_published(
                prev_status,
                "InvalidLayerFilter",
                format!(
                    "layer `{layer_id}` in `spec.layers` does not exist in FweModel `{}` routedLayers",
                    validated.model
                ),
                generation,
                now,
            );
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
    }

    let Some(csv_cm) = cms_api
        .get_opt(&validated.routing_csv.config_map)
        .await?
        .filter(|cm| cm.metadata.deletion_timestamp.is_none())
    else {
        let desired = status_preserving_published(
            prev_status,
            "RoutingCsvNotFound",
            format!(
                "routing CSV ConfigMap `{}` was not found in namespace `{namespace}`",
                validated.routing_csv.config_map
            ),
            generation,
            now,
        );
        patch_placement_status_if_changed(
            &placements_api,
            namespace,
            placement_name,
            rv,
            prev_status,
            &desired,
        )
        .await?;
        return Ok(PlacementReconcileOutcome::default());
    };

    let csv_text = match extract_config_map_text(
        &csv_cm,
        validated.routing_csv.key.as_deref(),
        &["routing.csv"],
    ) {
        Ok(t) => t,
        Err(msg) => {
            let desired =
                status_preserving_published(prev_status, "InvalidRoutingCsv", msg, generation, now);
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
    };

    let counts = match read_routing_csvs(&[csv_text], validated.rank) {
        Ok(c) if c.is_empty() => {
            let desired = status_preserving_published(
                prev_status,
                "InvalidRoutingCsv",
                format!(
                    "routing CSV in ConfigMap `{}` contains zero selection rows",
                    validated.routing_csv.config_map
                ),
                generation,
                now,
            );
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
        Ok(c) => c,
        Err(err) => {
            let desired = status_preserving_published(
                prev_status,
                "InvalidRoutingCsv",
                err.to_string(),
                generation,
                now,
            );
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
    };

    let input = match PlacementInput::new(
        every_layer,
        counts,
        Some(&validated.only_layers),
        validated.bank_bytes,
        validated.align_bytes,
        validated.overlap_bytes,
        validated.boxes.clone(),
    ) {
        Ok(inp) if inp.bank_layers().is_empty() => {
            let desired = status_preserving_published(
                prev_status,
                "InvalidRoutingCsv",
                format!(
                    "routing CSV layers do not overlap any routed layer in FweModel `{}`",
                    validated.model
                ),
                generation,
                now,
            );
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
        Ok(inp) => inp,
        Err(err) => {
            let desired = status_preserving_published(
                prev_status,
                "PlacementFailed",
                err.to_string(),
                generation,
                now,
            );
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
    };

    let plan = match make_plan(&input) {
        Ok(p) => p,
        Err(err) => {
            let desired = status_preserving_published(
                prev_status,
                "PlacementFailed",
                err.to_string(),
                generation,
                now,
            );
            patch_placement_status_if_changed(
                &placements_api,
                namespace,
                placement_name,
                rv,
                prev_status,
                &desired,
            )
            .await?;
            return Ok(PlacementReconcileOutcome::default());
        }
    };

    // Pre-fetch all target set ConfigMaps and verify ownership + non-terminating status before mutating any ConfigMap.
    let mut prefetched_cms: Vec<Option<ConfigMap>> =
        Vec::with_capacity(plan.assigned_boxes().len());
    for assigned_box in plan.assigned_boxes() {
        let cm_name = placement_set_config_map_name(placement_name, assigned_box.name());
        let existing_opt = cms_api.get_opt(&cm_name).await?;
        if let Some(existing) = existing_opt.as_ref() {
            if !set_config_map_is_owned_by(existing, &placement, Some(assigned_box.name())) {
                return Err(OperatorError::Reconcile(format!(
                    "existing ConfigMap `{cm_name}` in namespace `{namespace}` is not owned by FweExpertPlacement `{placement_name}` box `{}`",
                    assigned_box.name()
                )));
            }
            if existing.metadata.deletion_timestamp.is_some() {
                let desired = status_preserving_published(
                    prev_status,
                    "ConfigMapTerminating",
                    format!(
                        "owned set ConfigMap `{cm_name}` for box `{}` is terminating",
                        assigned_box.name()
                    ),
                    generation,
                    now,
                );
                patch_placement_status_if_changed(
                    &placements_api,
                    namespace,
                    placement_name,
                    rv,
                    prev_status,
                    &desired,
                )
                .await?;
                return Ok(PlacementReconcileOutcome::default());
            }
        }
        prefetched_cms.push(existing_opt);
    }

    let mut outcome = PlacementReconcileOutcome::default();
    let mut desired_cm_names = BTreeSet::new();
    let mut sets_status = BTreeMap::new();

    for (assigned_box, existing_opt) in plan.assigned_boxes().iter().zip(prefetched_cms) {
        let box_name = assigned_box.name();
        let set_text = assigned_box.set_text();
        let set_sha256 = sha256_hex(set_text.as_bytes());
        let desired_cm =
            build_set_config_map(namespace, &placement, box_name, &set_text, &set_sha256);
        let cm_name = desired_cm
            .metadata
            .name
            .clone()
            .unwrap_or_else(|| placement_set_config_map_name(placement_name, box_name));
        desired_cm_names.insert(cm_name.clone());

        match existing_opt {
            None => match cms_api.create(&PostParams::default(), &desired_cm).await {
                Ok(_) => outcome.created_config_maps.push(cm_name.clone()),
                Err(kube::Error::Api(ae)) if ae.code == 409 => {
                    let Some(raced) = cms_api.get_opt(&cm_name).await? else {
                        return Err(OperatorError::Reconcile(format!(
                            "set ConfigMap `{cm_name}` returned 409 AlreadyExists and vanished on re-fetch"
                        )));
                    };
                    if !set_config_map_is_owned_by(&raced, &placement, Some(box_name)) {
                        return Err(OperatorError::Reconcile(format!(
                            "existing ConfigMap `{cm_name}` in namespace `{namespace}` is not owned by FweExpertPlacement `{placement_name}` box `{box_name}`"
                        )));
                    }
                    if raced.metadata.deletion_timestamp.is_some() {
                        let desired = status_preserving_published(
                            prev_status,
                            "ConfigMapTerminating",
                            format!(
                                "owned set ConfigMap `{cm_name}` for box `{box_name}` is terminating"
                            ),
                            generation,
                            now,
                        );
                        patch_placement_status_if_changed(
                            &placements_api,
                            namespace,
                            placement_name,
                            rv,
                            prev_status,
                            &desired,
                        )
                        .await?;
                        return Ok(PlacementReconcileOutcome::default());
                    }
                    if config_map_matches_desired(&raced, &desired_cm) {
                        outcome.unchanged_config_maps.push(cm_name.clone());
                    } else if raced.immutable == Some(true) {
                        delete_config_map_if_exists(&cms_api, &cm_name).await?;
                        let _ = cms_api.create(&PostParams::default(), &desired_cm).await?;
                        outcome.updated_config_maps.push(cm_name.clone());
                    } else {
                        let replacement = merge_existing_config_map_meta(&raced, desired_cm);
                        let _ = cms_api
                            .replace(&cm_name, &PostParams::default(), &replacement)
                            .await?;
                        outcome.updated_config_maps.push(cm_name.clone());
                    }
                }
                Err(err) => return Err(OperatorError::from(err)),
            },
            Some(existing) => {
                if config_map_matches_desired(&existing, &desired_cm) {
                    outcome.unchanged_config_maps.push(cm_name.clone());
                } else if existing.immutable == Some(true) {
                    delete_config_map_if_exists(&cms_api, &cm_name).await?;
                    let _ = cms_api.create(&PostParams::default(), &desired_cm).await?;
                    outcome.updated_config_maps.push(cm_name.clone());
                } else {
                    let replacement = merge_existing_config_map_meta(&existing, desired_cm);
                    let _ = cms_api
                        .replace(&cm_name, &PostParams::default(), &replacement)
                        .await?;
                    outcome.updated_config_maps.push(cm_name.clone());
                }
            }
        }

        sets_status.insert(
            box_name.to_string(),
            PlacementBoxSetStatus {
                config_map: cm_name,
                records: assigned_box.keys().len() as u64,
                bytes: assigned_box.used_bytes(),
                sha256: set_sha256,
            },
        );
    }

    // Delete orphan set ConfigMaps owned by this FweExpertPlacement whose box was removed from `spec.boxes`.
    let managed_selector = format!(
        "app.kubernetes.io/managed-by={FIELD_MANAGER},app.kubernetes.io/component={COMPONENT_PLACEMENT_SET}"
    );
    let managed_cms = cms_api
        .list(&ListParams::default().labels(&managed_selector))
        .await?;
    for cm in &managed_cms.items {
        if cm.metadata.deletion_timestamp.is_some() {
            continue;
        }
        if !set_config_map_is_owned_by(cm, &placement, None) {
            continue;
        }
        let Some(cm_name) = cm.metadata.name.as_deref() else {
            continue;
        };
        if !desired_cm_names.contains(cm_name) {
            delete_config_map_if_exists(&cms_api, cm_name).await?;
            outcome.deleted_config_maps.push(cm_name.to_string());
        }
    }

    // Discover and compare advertised served sets per declared box.
    let discovered_adv = cms_api
        .list(&ListParams::default().labels(&label_advertised_component_selector()))
        .await?;
    let mut served_status = BTreeMap::new();
    let mut mismatch_details = Vec::new();

    for (box_spec, assigned_box) in placement.spec.boxes.iter().zip(plan.assigned_boxes()) {
        let box_name = box_spec.name.as_str();
        let maybe_served = if let Some(explicit_ref) = box_spec.advertised_set.as_ref() {
            match cms_api
                .get_opt(&explicit_ref.config_map)
                .await?
                .filter(|cm| cm.metadata.deletion_timestamp.is_none())
            {
                Some(cm) => Some(evaluate_advertised_cm(
                    &cm,
                    explicit_ref.key.as_deref(),
                    box_name,
                    assigned_box.keys(),
                )),
                None => Some(PlacementServedBoxStatus {
                    matches_plan: false,
                    advertised_at: None,
                    advertised_records: None,
                    missing_records: None,
                    extra_records: None,
                    message: Some(format!(
                        "advertised-set ConfigMap `{}` not found in namespace `{namespace}`",
                        explicit_ref.config_map
                    )),
                }),
            }
        } else {
            let mut matching: Vec<&ConfigMap> = discovered_adv
                .items
                .iter()
                .filter(|cm| advertised_cm_matches_target(cm, placement_name, box_name))
                .collect();
            matching.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
            match matching.as_slice() {
                [] => None,
                [sole] => Some(evaluate_advertised_cm(
                    sole,
                    None,
                    box_name,
                    assigned_box.keys(),
                )),
                many => {
                    let names: Vec<&str> = many
                        .iter()
                        .filter_map(|cm| cm.metadata.name.as_deref())
                        .collect();
                    Some(PlacementServedBoxStatus {
                        matches_plan: false,
                        advertised_at: None,
                        advertised_records: None,
                        missing_records: None,
                        extra_records: None,
                        message: Some(format!(
                            "multiple advertised-set ConfigMaps matched box `{box_name}`: {}",
                            names.join(", ")
                        )),
                    })
                }
            }
        };

        if let Some(st) = maybe_served {
            if !st.matches_plan {
                outcome.mismatched_boxes.push(box_name.to_string());
                let detail = st
                    .message
                    .as_deref()
                    .unwrap_or("advertised set differs from planned set");
                mismatch_details.push(format!("{box_name} ({detail})"));
            }
            served_status.insert(box_name.to_string(), st);
        }
    }

    let bank_slots = plan
        .groups()
        .iter()
        .map(|g| PlacementBankSlotGroupStatus {
            layers: g.layers().to_vec(),
            types: g.types().to_vec(),
            record_bytes: g.record_bytes(),
            slots: g.slots(),
            of: g.of(),
        })
        .collect();
    let cov = plan.coverage();
    let plan_status = PlacementPlanStatus {
        bank_slots,
        coverage: PlacementCoverageStatus {
            bank: cov.bank(),
            boxes: cov.boxes().iter().cloned().collect(),
            nvme: cov.nvme(),
            nvme_if_box_down: plan.nvme_if_box_down().iter().cloned().collect(),
        },
    };

    let prev_conditions = prev_status.map_or(&[][..], |s| s.conditions.as_slice());
    let conditions = if mismatch_details.is_empty() {
        outcome.ready = true;
        build_ready_conditions(
            prev_conditions,
            ConditionStatus::True,
            "PlacementReady",
            format!(
                "Published {} box set ConfigMap(s) ({} advertised set(s) verified)",
                sets_status.len(),
                served_status.len()
            ),
            generation,
            now,
        )
    } else {
        outcome.ready = false;
        build_ready_conditions(
            prev_conditions,
            ConditionStatus::False,
            "AdvertisedSetMismatch",
            format!(
                "Advertised set mismatch on {} box(es): {}",
                mismatch_details.len(),
                mismatch_details.join("; ")
            ),
            generation,
            now,
        )
    };

    let desired_status = FweExpertPlacementStatus {
        observed_generation: generation,
        plan: Some(plan_status),
        sets: sets_status,
        served: served_status,
        conditions,
    };
    patch_placement_status_if_changed(
        &placements_api,
        namespace,
        placement_name,
        rv,
        prev_status,
        &desired_status,
    )
    .await?;

    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use fwe_operator_api::{
        API_GROUP, API_VERSION, ComputeKind, ComputeSpec, Condition, ConditionStatus,
        FweExpertPlacement, FweExpertPlacementSpec, FweModel, FweModelSpec, FweModelStatus,
        ModelFamily, ModelFileSpec, ModelNodeRootSpec, ModelNodeVerificationStatus,
        PlacementBankSpec, PlacementBoxSpec, PlacementConfigMapRef, PlacementRank,
        PlacementRoutingSpec,
    };
    use fwe_place::{ExpertKey, format_set, layers_from_gguf_shards, parse_set};
    use jiff::Timestamp;
    use k8s_openapi::api::core::v1::ConfigMap;
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::{ObjectMeta, OwnerReference};

    use super::{
        CONDITION_READY, PlacementError, annotation_advertised_at_key, annotation_box_name_key,
        annotation_placement_name_key, build_set_config_map, compare_advertised_set,
        is_dns1123_label, label_box_key, label_placement_key, placement_set_config_map_name,
        placement_set_data_key, reconcile_fweexpertplacement, routed_layers_from_status,
        sha256_hex, validate_placement_spec,
    };
    use crate::OperatorError;
    use crate::mock_k8s::MockApiserver;
    use crate::model::{CONDITION_VERIFIED, routed_layers_from_gguf_shards};

    const SHARD_1: &[u8] = include_bytes!("../../fwe-place/testdata/m-00001-of-00002.gguf");
    const SHARD_2: &[u8] = include_bytes!("../../fwe-place/testdata/m-00002-of-00002.gguf");
    const ROUTING_CSV: &str = include_str!("../../fwe-place/testdata/r.csv");
    const GOLDEN_SET_CM_YAML: &str =
        include_str!("../testdata/golden/placement-box-set-configmap.yaml");

    fn verified_synthetic_model(
        namespace: &str,
        name: &str,
    ) -> Result<FweModel, fwe_place::PlaceError> {
        let routed_layers = routed_layers_from_gguf_shards(&[SHARD_1, SHARD_2])?;
        let mut model = FweModel::new(
            name,
            FweModelSpec {
                family: ModelFamily::Glm5,
                quant: "UD-Q2_K_XL".to_string(),
                files: vec![ModelFileSpec {
                    path: "m-00001-of-00002.gguf".to_string(),
                    sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                        .to_string(),
                }],
                store: None,
                snapshot: None,
                roots: vec![ModelNodeRootSpec {
                    node: "node-a".to_string(),
                    host_path: "/var/lib/fwe/models/glm-q2".to_string(),
                    store_host_path: None,
                    snapshot_host_path: None,
                }],
            },
        );
        model.metadata.namespace = Some(namespace.to_string());
        model.metadata.generation = Some(1);
        model.status = Some(FweModelStatus {
            nodes: vec![ModelNodeVerificationStatus {
                node: "node-a".to_string(),
                verified: true,
                host_path: Some("/var/lib/fwe/models/glm-q2".to_string()),
                observed_generation: Some(1),
                ..Default::default()
            }],
            routed_layers,
            gold_order_ids: Vec::new(),
            conditions: vec![Condition {
                type_: CONDITION_VERIFIED.to_string(),
                status: ConditionStatus::True,
                reason: "AllRootsVerified".to_string(),
                message: "Verified 1 node root(s)".to_string(),
                observed_generation: Some(1),
                last_transition_time: Some("2026-12-19T00:00:00Z".to_string()),
            }],
        });
        Ok(model)
    }

    fn routing_csv_cm(namespace: &str, name: &str, key: &str, csv: &str) -> ConfigMap {
        let mut data = BTreeMap::new();
        data.insert(key.to_string(), csv.to_string());
        ConfigMap {
            metadata: ObjectMeta {
                name: Some(name.to_string()),
                namespace: Some(namespace.to_string()),
                ..Default::default()
            },
            data: Some(data),
            ..Default::default()
        }
    }

    #[test]
    fn sha256_hex_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 55-byte single-block boundary and 56-byte two-block padding boundary.
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnop"),
            "aa353e009edbaebfc6e494c8d847696896cb8b398e0173a4b5c1b636292d87c7"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Exact 64-byte block boundary.
        assert_eq!(
            sha256_hex(&[b'x'; 64]),
            "7ce100971f64e7001e8fe5a51973ecdfe1ced42befe7ee8d5fd6219506b5393c"
        );
        // 1,000,000 'a' bytes.
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&million_a),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn set_config_map_naming_is_human_readable_bounded_and_collision_free() {
        assert_eq!(
            placement_set_config_map_name("glm-flash-boxes", "box-a"),
            "glm-flash-boxes-box-a-set"
        );
        assert_eq!(placement_set_data_key("box-a"), "box-a.set");

        let long_p = "p".repeat(120);
        let long_b = "b".repeat(120);
        let hashed_long = placement_set_config_map_name(&long_p, &long_b);
        assert!(hashed_long.len() <= 63, "len = {}", hashed_long.len());
        assert!(is_dns1123_label(&hashed_long));
        assert!(!hashed_long.ends_with("-set"));

        let underscore = placement_set_config_map_name("glm-flash", "box_1");
        let dotted = placement_set_config_map_name("glm-flash", "box.1");
        let dashed = placement_set_config_map_name("glm-flash", "box-1");
        assert!(is_dns1123_label(&underscore));
        assert!(is_dns1123_label(&dotted));
        assert!(is_dns1123_label(&dashed));
        assert_ne!(underscore, dotted);
        assert_ne!(underscore, dashed);
        assert_ne!(dotted, dashed);
    }

    #[test]
    fn set_config_map_template_matches_committed_golden_yaml()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut placement = FweExpertPlacement::new(
            "glm-flash-boxes",
            FweExpertPlacementSpec {
                model: "glm-5-3-flash-q2".to_string(),
                layers: Vec::new(),
                routing: PlacementRoutingSpec {
                    csv: PlacementConfigMapRef {
                        config_map: "glm-flash-routing-csv".to_string(),
                        key: None,
                    },
                    rank: PlacementRank::Decode,
                },
                bank: PlacementBankSpec {
                    mib: Some(45_000.0),
                    ..Default::default()
                },
                boxes: Vec::new(),
            },
        );
        placement.metadata.namespace = Some("inference".to_string());
        placement.metadata.uid = Some("placement-uid-1".to_string());

        let set_text = "5 2\n5 0\n3 1\n";
        let sha = sha256_hex(set_text.as_bytes());
        let cm = build_set_config_map("inference", &placement, "box-a", set_text, &sha);
        let mut rendered = serde_saphyr::to_string(&cm)?;
        if !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        assert_eq!(rendered, GOLDEN_SET_CM_YAML);
        Ok(())
    }

    #[test]
    fn validate_placement_spec_rejects_ambiguous_or_malformed_inputs() {
        let valid_base = FweExpertPlacementSpec {
            model: "glm-5-3-flash-q2".to_string(),
            layers: vec![3, 4],
            routing: PlacementRoutingSpec {
                csv: PlacementConfigMapRef {
                    config_map: "routing-cm".to_string(),
                    key: Some("r.csv".to_string()),
                },
                rank: PlacementRank::DecodeAndPrompt,
            },
            bank: PlacementBankSpec {
                mib: Some(45_000.0),
                bytes: None,
                align_mib: Some(2.0),
                align_bytes: None,
                overlap_mib: Some(22_500.0),
                overlap_bytes: None,
            },
            boxes: vec![PlacementBoxSpec {
                name: "box-a".to_string(),
                node: Some("node-a".to_string()),
                budget_gib: Some(49.3),
                budget_mib: None,
                budget_bytes: None,
                compute: Some(ComputeSpec {
                    kind: ComputeKind::LevelZero,
                    arch: None,
                }),
                combos: Some(vec![vec![17, 18]]),
                advertised_set: None,
            }],
        };
        assert!(validate_placement_spec(&valid_base).is_ok());

        let mut both_bank = valid_base.clone();
        both_bank.bank.bytes = Some(1024);
        assert!(matches!(
            validate_placement_spec(&both_bank),
            Err(PlacementError::InvalidSpec(_))
        ));

        let mut bad_align = valid_base.clone();
        bad_align.bank.align_mib = None;
        bad_align.bank.align_bytes = Some(3000);
        assert!(matches!(
            validate_placement_spec(&bad_align),
            Err(PlacementError::InvalidSpec(_))
        ));

        let mut dup_layer = valid_base.clone();
        dup_layer.layers = vec![3, 3];
        assert!(matches!(
            validate_placement_spec(&dup_layer),
            Err(PlacementError::InvalidSpec(_))
        ));

        let mut reserved_box = valid_base.clone();
        reserved_box.boxes[0].name = "bank".to_string();
        assert!(matches!(
            validate_placement_spec(&reserved_box),
            Err(PlacementError::InvalidSpec(_))
        ));

        let mut bad_combo = valid_base.clone();
        bad_combo.boxes[0].combos = Some(vec![vec![17, 18, 23]]);
        assert!(matches!(
            validate_placement_spec(&bad_combo),
            Err(PlacementError::InvalidSpec(_))
        ));

        let mut neg_budget = valid_base.clone();
        neg_budget.boxes[0].budget_gib = Some(-1.0);
        assert!(matches!(
            validate_placement_spec(&neg_budget),
            Err(PlacementError::InvalidSpec(_))
        ));

        let mut both_budgets = valid_base;
        both_budgets.boxes[0].budget_mib = Some(100.0);
        assert!(matches!(
            validate_placement_spec(&both_budgets),
            Err(PlacementError::InvalidSpec(_))
        ));
    }

    #[tokio::test]
    async fn published_set_bytes_match_fwe_place_and_changed_budget_republishes_only_changed_boxes()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let ns = "inference";
        let models_col = format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{ns}/fwemodels");
        let placements_col =
            format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{ns}/fweexpertplacements");
        let cms_col = format!("/api/v1/namespaces/{ns}/configmaps");

        let model = verified_synthetic_model(ns, "synthetic-glm")?;
        server.seed(&models_col, &model)?;
        server.seed(
            &cms_col,
            &routing_csv_cm(ns, "glm-routing-csv", "routing.csv", ROUTING_CSV),
        )?;

        let (gguf_layers, _) = layers_from_gguf_shards(&[SHARD_1, SHARD_2])?.into_parts();
        let rec3 = gguf_layers[&3].record_bytes();
        let rec5 = gguf_layers[&5].record_bytes();

        let mut placement = FweExpertPlacement::new(
            "glm-boxes",
            FweExpertPlacementSpec {
                model: "synthetic-glm".to_string(),
                layers: Vec::new(),
                routing: PlacementRoutingSpec {
                    csv: PlacementConfigMapRef {
                        config_map: "glm-routing-csv".to_string(),
                        key: None,
                    },
                    rank: PlacementRank::Decode,
                },
                bank: PlacementBankSpec {
                    bytes: Some(4 * rec3 * 4),
                    align_bytes: Some(4096),
                    overlap_bytes: Some(0),
                    ..Default::default()
                },
                boxes: vec![
                    PlacementBoxSpec {
                        name: "box-a".to_string(),
                        node: Some("node-a".to_string()),
                        budget_gib: None,
                        budget_mib: None,
                        budget_bytes: Some(3 * rec5),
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
                        budget_gib: None,
                        budget_mib: None,
                        budget_bytes: Some(4 * rec3),
                        compute: None,
                        combos: None,
                        advertised_set: None,
                    },
                    PlacementBoxSpec {
                        name: "box-c".to_string(),
                        node: Some("node-c".to_string()),
                        budget_gib: None,
                        budget_mib: None,
                        budget_bytes: Some(6 * rec3),
                        compute: None,
                        combos: Some(vec![vec![17, 18]]),
                        advertised_set: None,
                    },
                ],
            },
        );
        placement.metadata.namespace = Some(ns.to_string());
        server.seed(&placements_col, &placement)?;

        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let out1 = reconcile_fweexpertplacement(&client, ns, "glm-boxes", t0).await?;
        assert!(out1.ready);
        assert_eq!(
            out1.created_config_maps,
            vec![
                "glm-boxes-box-a-set",
                "glm-boxes-box-b-set",
                "glm-boxes-box-c-set",
            ]
        );
        assert!(out1.updated_config_maps.is_empty());
        assert!(out1.unchanged_config_maps.is_empty());

        // Gate 1: every published ConfigMap's `<box>.set` bytes equal `fwe-place` output byte for byte.
        let expected_a = include_str!("../../fwe-place/testdata/three_boxes_gguf/box-a.set");
        let expected_b = include_str!("../../fwe-place/testdata/three_boxes_gguf/box-b.set");
        let expected_c = include_str!("../../fwe-place/testdata/three_boxes_gguf/box-c.set");

        for (box_name, cm_name, expected_set) in [
            ("box-a", "glm-boxes-box-a-set", expected_a),
            ("box-b", "glm-boxes-box-b-set", expected_b),
            ("box-c", "glm-boxes-box-c-set", expected_c),
        ] {
            let cm: ConfigMap = server
                .get_stored(&cms_col, cm_name)
                .ok_or("missing published set ConfigMap")?;
            let actual = cm
                .data
                .as_ref()
                .and_then(|d| d.get(&format!("{box_name}.set")))
                .ok_or("missing <box>.set key")?;
            assert_eq!(actual, expected_set);
        }

        // Verify status plan & sets match `three_boxes_gguf/plan.json`.
        let stored_p1: FweExpertPlacement = server
            .get_stored(&placements_col, "glm-boxes")
            .ok_or("missing placement")?;
        let st1 = stored_p1.status.as_ref().ok_or("missing status")?;
        assert_eq!(st1.observed_generation, Some(1));
        assert_eq!(st1.sets["box-a"].sha256, sha256_hex(expected_a.as_bytes()));
        assert_eq!(st1.sets["box-b"].sha256, sha256_hex(expected_b.as_bytes()));
        assert_eq!(st1.sets["box-c"].sha256, sha256_hex(expected_c.as_bytes()));
        let plan_json: serde_json::Value = serde_json::from_str(include_str!(
            "../../fwe-place/testdata/three_boxes_gguf/plan.json"
        ))?;
        let plan_st = st1.plan.as_ref().ok_or("missing plan status")?;
        assert_eq!(
            plan_st.coverage.bank,
            plan_json["coverage"]["bank"].as_f64().unwrap_or(-1.0)
        );
        assert_eq!(
            plan_st.coverage.nvme,
            plan_json["coverage"]["nvme"].as_f64().unwrap_or(-1.0)
        );
        for b in ["box-a", "box-b", "box-c"] {
            assert_eq!(
                plan_st.coverage.boxes[b],
                plan_json["coverage"]["boxes"][b].as_f64().unwrap_or(-1.0)
            );
            assert_eq!(
                plan_st.coverage.nvme_if_box_down[b],
                plan_json["nvme_if_box_down"][b].as_f64().unwrap_or(-1.0)
            );
            assert_eq!(
                st1.sets[b].records,
                plan_json["boxes"][b]["records"].as_u64().unwrap_or(999)
            );
            assert_eq!(
                st1.sets[b].bytes,
                plan_json["boxes"][b]["bytes"].as_u64().unwrap_or(999)
            );
        }

        // Idempotent tick with unchanged spec performs zero API writes.
        server.clear_writes();
        let out_noop = reconcile_fweexpertplacement(&client, ns, "glm-boxes", t0).await?;
        assert!(out_noop.ready);
        assert_eq!(
            out_noop.unchanged_config_maps,
            vec![
                "glm-boxes-box-a-set",
                "glm-boxes-box-b-set",
                "glm-boxes-box-c-set",
            ]
        );
        assert!(
            server.writes().is_empty(),
            "expected zero writes on unchanged tick, got {:?}",
            server.writes()
        );

        // Gate 2: change `box-a` (serving only layer 5 combo [18, 23]) vs `box-c` (serving only [17, 18]):
        // Pin `box-a` to `[18, 23]` and `box-b` + `box-c` to `[17, 18]`, reconcile once, then shrink
        // ONLY `box-a`'s budget from `3 * rec5` to `1 * rec5`. `box-b` and `box-c` sets are completely
        // unaffected and MUST receive zero ConfigMap writes!
        let mut isolated = stored_p1;
        isolated.spec.boxes[0].combos = Some(vec![vec![18, 23]]);
        isolated.spec.boxes[1].combos = Some(vec![vec![17, 18]]);
        isolated.spec.boxes[2].combos = Some(vec![vec![17, 18]]);
        isolated.metadata.generation = Some(2);
        server.seed(&placements_col, &isolated)?;
        let _ = reconcile_fweexpertplacement(&client, ns, "glm-boxes", t0).await?;

        let mut changed_budget = server
            .get_stored::<FweExpertPlacement>(&placements_col, "glm-boxes")
            .ok_or("missing placement")?;
        changed_budget.spec.boxes[0].budget_bytes = Some(rec5);
        changed_budget.metadata.generation = Some(3);
        server.seed(&placements_col, &changed_budget)?;
        server.clear_writes();

        let t1: Timestamp = "2026-12-19T12:05:00Z".parse()?;
        let out_changed = reconcile_fweexpertplacement(&client, ns, "glm-boxes", t1).await?;
        assert!(out_changed.ready);
        assert!(out_changed.created_config_maps.is_empty());
        assert_eq!(out_changed.updated_config_maps, vec!["glm-boxes-box-a-set"]);
        assert_eq!(
            out_changed.unchanged_config_maps,
            vec!["glm-boxes-box-b-set", "glm-boxes-box-c-set"]
        );

        let cm_writes: Vec<(String, String)> = server
            .writes()
            .into_iter()
            .filter(|w| !w.is_status)
            .map(|w| (w.method, w.path))
            .collect();
        assert_eq!(
            cm_writes,
            vec![("PUT".to_string(), format!("{cms_col}/glm-boxes-box-a-set"))],
            "only the changed box's ConfigMap may be rewritten"
        );

        // Removing `box-c` from `spec.boxes` deletes only `glm-boxes-box-c-set` when `box-a` and `box-b` sets stay unchanged.
        // (`box-c` had budget 0 first? No — shrink `box-c` out by removing a zero-budget `box-d` or removing `box-a`!)
        // Removing `box-a` (the sole `[18, 23]` box) leaves `box-b` and `box-c` (`[17, 18]` boxes) 100% unchanged!
        let mut removed_a = server
            .get_stored::<FweExpertPlacement>(&placements_col, "glm-boxes")
            .ok_or("missing placement")?;
        removed_a.spec.boxes.remove(0);
        removed_a.metadata.generation = Some(4);
        server.seed(&placements_col, &removed_a)?;
        server.clear_writes();

        let out_removed = reconcile_fweexpertplacement(&client, ns, "glm-boxes", t1).await?;
        assert!(out_removed.ready);
        assert!(out_removed.created_config_maps.is_empty());
        assert!(out_removed.updated_config_maps.is_empty());
        assert_eq!(
            out_removed.unchanged_config_maps,
            vec!["glm-boxes-box-b-set", "glm-boxes-box-c-set"]
        );
        assert_eq!(out_removed.deleted_config_maps, vec!["glm-boxes-box-a-set"]);
        let del_writes: Vec<(String, String)> = server
            .writes()
            .into_iter()
            .filter(|w| !w.is_status)
            .map(|w| (w.method, w.path))
            .collect();
        assert_eq!(
            del_writes,
            vec![(
                "DELETE".to_string(),
                format!("{cms_col}/glm-boxes-box-a-set")
            )]
        );
        assert!(
            server
                .get_stored::<ConfigMap>(&cms_col, "glm-boxes-box-a-set")
                .is_none()
        );
        Ok(())
    }

    #[tokio::test]
    async fn advertised_sets_accept_gid_sorted_order_and_flag_mismatches_duplicates_or_ambiguity()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let ns = "inference";
        let models_col = format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{ns}/fwemodels");
        let placements_col =
            format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{ns}/fweexpertplacements");
        let cms_col = format!("/api/v1/namespaces/{ns}/configmaps");

        let model = verified_synthetic_model(ns, "synthetic-glm")?;
        server.seed(&models_col, &model)?;
        server.seed(
            &cms_col,
            &routing_csv_cm(ns, "glm-routing-csv", "r.csv", ROUTING_CSV),
        )?;

        let (gguf_layers, _) = layers_from_gguf_shards(&[SHARD_1, SHARD_2])?.into_parts();
        let rec3 = gguf_layers[&3].record_bytes();

        let mut placement = FweExpertPlacement::new(
            "two-box-place",
            FweExpertPlacementSpec {
                model: "synthetic-glm".to_string(),
                layers: Vec::new(),
                routing: PlacementRoutingSpec {
                    csv: PlacementConfigMapRef {
                        config_map: "glm-routing-csv".to_string(),
                        key: None,
                    },
                    rank: PlacementRank::Decode,
                },
                bank: PlacementBankSpec {
                    bytes: Some(3 * rec3 * 4),
                    align_bytes: Some(4096),
                    overlap_bytes: Some(0),
                    ..Default::default()
                },
                boxes: vec![
                    PlacementBoxSpec {
                        name: "a".to_string(),
                        node: Some("node-a".to_string()),
                        budget_gib: None,
                        budget_mib: None,
                        budget_bytes: Some(5 * rec3),
                        compute: None,
                        combos: None,
                        advertised_set: None,
                    },
                    PlacementBoxSpec {
                        name: "b".to_string(),
                        node: Some("node-b".to_string()),
                        budget_gib: None,
                        budget_mib: None,
                        budget_bytes: Some(5 * rec3),
                        compute: None,
                        combos: None,
                        advertised_set: None,
                    },
                ],
            },
        );
        placement.metadata.namespace = Some(ns.to_string());
        server.seed(&placements_col, &placement)?;

        let expected_a = include_str!("../../fwe-place/testdata/two_boxes/a.set");
        let expected_b = include_str!("../../fwe-place/testdata/two_boxes/b.set");

        // Sort `a.set` into ascending `(layer, expert)` (`gid`) order, differing from `fwe_place`'s hottest-first order.
        let mut a_keys = parse_set(expected_a)?;
        let original_a_keys = a_keys.clone();
        a_keys.sort();
        assert_ne!(
            a_keys, original_a_keys,
            "fixture `a.set` must differ between hottest-first and gid-sorted order"
        );
        let a_gid_sorted_text = format_set(&a_keys);

        let make_adv_cm = |cm_name: &str, box_name: &str, text: &str, adv_at: &str| -> ConfigMap {
            let mut labels = BTreeMap::new();
            labels.insert(
                format!("{API_GROUP}/component"),
                "advertised-set".to_string(),
            );
            labels.insert(label_placement_key(), "two-box-place".to_string());
            labels.insert(label_box_key(), box_name.to_string());
            let mut annotations = BTreeMap::new();
            annotations.insert(annotation_placement_name_key(), "two-box-place".to_string());
            annotations.insert(annotation_box_name_key(), box_name.to_string());
            annotations.insert(annotation_advertised_at_key(), adv_at.to_string());
            let mut data = BTreeMap::new();
            data.insert("served.set".to_string(), text.to_string());
            ConfigMap {
                metadata: ObjectMeta {
                    name: Some(cm_name.to_string()),
                    namespace: Some(ns.to_string()),
                    labels: Some(labels),
                    annotations: Some(annotations),
                    ..Default::default()
                },
                data: Some(data),
                ..Default::default()
            }
        };

        server.seed(
            &cms_col,
            &make_adv_cm("adv-a", "a", &a_gid_sorted_text, "2026-12-19T11:58:00Z"),
        )?;
        server.seed(
            &cms_col,
            &make_adv_cm("adv-b", "b", expected_b, "2026-12-19T11:59:00Z"),
        )?;

        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;
        let out_ok = reconcile_fweexpertplacement(&client, ns, "two-box-place", t0).await?;
        assert!(out_ok.ready);
        assert!(out_ok.mismatched_boxes.is_empty());

        let stored_ok: FweExpertPlacement = server
            .get_stored(&placements_col, "two-box-place")
            .ok_or("missing placement")?;
        let st_ok = stored_ok.status.as_ref().ok_or("missing status")?;
        assert!(st_ok.served["a"].matches_plan);
        assert_eq!(
            st_ok.served["a"].advertised_at.as_deref(),
            Some("2026-12-19T11:58:00Z")
        );
        assert!(st_ok.served["b"].matches_plan);
        assert_eq!(st_ok.conditions[0].type_, CONDITION_READY);
        assert_eq!(st_ok.conditions[0].status, ConditionStatus::True);

        // Now corrupt `b`'s advertised set: drop 1 planned expert and add 2 extra experts.
        let mut b_keys = parse_set(expected_b)?;
        let _dropped = b_keys.pop();
        b_keys.push(ExpertKey::new(99, 1));
        b_keys.push(ExpertKey::new(99, 2));
        server.seed(
            &cms_col,
            &make_adv_cm("adv-b", "b", &format_set(&b_keys), "2026-12-19T12:01:00Z"),
        )?;

        let t1: Timestamp = "2026-12-19T12:02:00Z".parse()?;
        let out_bad = reconcile_fweexpertplacement(&client, ns, "two-box-place", t1).await?;
        assert!(!out_bad.ready);
        assert_eq!(out_bad.mismatched_boxes, vec!["b"]);
        let stored_bad: FweExpertPlacement = server
            .get_stored(&placements_col, "two-box-place")
            .ok_or("missing placement")?;
        let st_bad = stored_bad.status.as_ref().ok_or("missing status")?;
        assert!(st_bad.served["a"].matches_plan);
        assert!(!st_bad.served["b"].matches_plan);
        assert_eq!(st_bad.served["b"].missing_records, Some(1));
        assert_eq!(st_bad.served["b"].extra_records, Some(2));
        assert_eq!(st_bad.conditions[0].status, ConditionStatus::False);
        assert_eq!(st_bad.conditions[0].reason, "AdvertisedSetMismatch");

        // Planned ConfigMap for `b` remains intact (`expected_b`), never overwritten with the mismatched set!
        let cm_b: ConfigMap = server
            .get_stored(&cms_col, "two-box-place-b-set")
            .ok_or("missing planned b.set ConfigMap")?;
        assert_eq!(
            cm_b.data
                .as_ref()
                .and_then(|d| d.get("b.set"))
                .map(String::as_str),
            Some(expected_b)
        );

        // Duplicate entries in an advertised set and ambiguous multiple advertised-set ConfigMaps are also rejected.
        let dup_check = compare_advertised_set(
            &[ExpertKey::new(3, 0)],
            "3 0\n3 0\n",
            Some("2026-12-19T12:03:00Z".to_string()),
        );
        assert!(!dup_check.matches_plan);
        assert!(
            dup_check
                .message
                .as_deref()
                .is_some_and(|m| m.contains("duplicate"))
        );

        server.seed(
            &cms_col,
            &make_adv_cm(
                "adv-a-second",
                "a",
                &a_gid_sorted_text,
                "2026-12-19T12:03:00Z",
            ),
        )?;
        let out_ambig = reconcile_fweexpertplacement(&client, ns, "two-box-place", t1).await?;
        assert!(!out_ambig.ready);
        assert_eq!(out_ambig.mismatched_boxes, vec!["a", "b"]);
        Ok(())
    }

    #[tokio::test]
    async fn unverified_model_missing_csv_unowned_collision_and_immutable_healing_are_enforced()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockApiserver::new();
        let client = server.client();
        let ns = "inference";
        let models_col = format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{ns}/fwemodels");
        let placements_col =
            format!("/apis/{API_GROUP}/{API_VERSION}/namespaces/{ns}/fweexpertplacements");
        let cms_col = format!("/api/v1/namespaces/{ns}/configmaps");

        let (gguf_layers, _) = layers_from_gguf_shards(&[SHARD_1, SHARD_2])?.into_parts();
        let rec3 = gguf_layers[&3].record_bytes();

        let mut placement = FweExpertPlacement::new(
            "guard-place",
            FweExpertPlacementSpec {
                model: "synthetic-glm".to_string(),
                layers: vec![3, 4],
                routing: PlacementRoutingSpec {
                    csv: PlacementConfigMapRef {
                        config_map: "glm-routing-csv".to_string(),
                        key: None,
                    },
                    rank: PlacementRank::DecodeAndPrompt,
                },
                bank: PlacementBankSpec {
                    bytes: Some(4 * rec3 * 4),
                    align_bytes: Some(4096),
                    overlap_bytes: Some(0),
                    ..Default::default()
                },
                boxes: vec![PlacementBoxSpec {
                    name: "a".to_string(),
                    node: None,
                    budget_gib: None,
                    budget_mib: None,
                    budget_bytes: Some(1 << 30),
                    compute: None,
                    combos: None,
                    advertised_set: None,
                }],
            },
        );
        placement.metadata.namespace = Some(ns.to_string());
        server.seed(&placements_col, &placement)?;

        let t0: Timestamp = "2026-12-19T12:00:00Z".parse()?;

        // 1. Model missing -> Ready=False (ModelNotFound).
        let out_no_model = reconcile_fweexpertplacement(&client, ns, "guard-place", t0).await?;
        assert!(!out_no_model.ready);
        let st_no_model = server
            .get_stored::<FweExpertPlacement>(&placements_col, "guard-place")
            .and_then(|p| p.status)
            .ok_or("missing status")?;
        assert_eq!(st_no_model.conditions[0].reason, "ModelNotFound");

        // 2. Model present with stale `observedGeneration` -> Ready=False (ModelNotVerified).
        let mut stale_model = verified_synthetic_model(ns, "synthetic-glm")?;
        stale_model.metadata.generation = Some(2);
        server.seed(&models_col, &stale_model)?;
        let out_stale = reconcile_fweexpertplacement(&client, ns, "guard-place", t0).await?;
        assert!(!out_stale.ready);
        let st_stale = server
            .get_stored::<FweExpertPlacement>(&placements_col, "guard-place")
            .and_then(|p| p.status)
            .ok_or("missing status")?;
        assert_eq!(st_stale.conditions[0].reason, "ModelNotVerified");

        // 3. Verified model + missing CSV ConfigMap -> Ready=False (RoutingCsvNotFound).
        let ok_model = verified_synthetic_model(ns, "synthetic-glm")?;
        server.seed(&models_col, &ok_model)?;
        let out_no_csv = reconcile_fweexpertplacement(&client, ns, "guard-place", t0).await?;
        assert!(!out_no_csv.ready);
        let st_no_csv = server
            .get_stored::<FweExpertPlacement>(&placements_col, "guard-place")
            .and_then(|p| p.status)
            .ok_or("missing status")?;
        assert_eq!(st_no_csv.conditions[0].reason, "RoutingCsvNotFound");

        // 4. Foreign unowned ConfigMap occupying `guard-place-a-set` -> reconcile error without overwriting it!
        server.seed(
            &cms_col,
            &routing_csv_cm(ns, "glm-routing-csv", "routing.csv", ROUTING_CSV),
        )?;
        let foreign_cm = ConfigMap {
            metadata: ObjectMeta {
                name: Some("guard-place-a-set".to_string()),
                namespace: Some(ns.to_string()),
                owner_references: Some(vec![OwnerReference {
                    api_version: "v1".to_string(),
                    kind: "Pod".to_string(),
                    name: "other-owner".to_string(),
                    uid: "foreign-uid".to_string(),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            data: Some(BTreeMap::from([(
                "keep.txt".to_string(),
                "untouched".to_string(),
            )])),
            ..Default::default()
        };
        server.seed(&cms_col, &foreign_cm)?;
        let conflict = reconcile_fweexpertplacement(&client, ns, "guard-place", t0).await;
        assert!(matches!(conflict, Err(OperatorError::Reconcile(_))));
        let after_conflict: ConfigMap = server
            .get_stored(&cms_col, "guard-place-a-set")
            .ok_or("foreign ConfigMap missing")?;
        assert_eq!(
            after_conflict
                .data
                .as_ref()
                .and_then(|d| d.get("keep.txt"))
                .map(String::as_str),
            Some("untouched")
        );

        // Remove foreign ConfigMap -> succeeds and matches `subset_decode_plus_prompt/a.set` byte for byte!
        let cms_api: kube::Api<ConfigMap> = kube::Api::namespaced(client.clone(), ns);
        let _ = cms_api
            .delete("guard-place-a-set", &kube::api::DeleteParams::default())
            .await?;
        let out_ok = reconcile_fweexpertplacement(&client, ns, "guard-place", t0).await?;
        assert!(out_ok.ready);
        let expected_subset_a =
            include_str!("../../fwe-place/testdata/subset_decode_plus_prompt/a.set");
        let published_cm: ConfigMap = server
            .get_stored(&cms_col, "guard-place-a-set")
            .ok_or("missing published ConfigMap")?;
        assert_eq!(
            published_cm
                .data
                .as_ref()
                .and_then(|d| d.get("a.set"))
                .map(String::as_str),
            Some(expected_subset_a)
        );

        // 5. External tampering (`immutable: true` + altered data) on our owned ConfigMap is healed via delete + create!
        let mut tampered = published_cm;
        tampered.immutable = Some(true);
        tampered.data = Some(BTreeMap::from([("a.set".to_string(), "3 0\n".to_string())]));
        server.seed(&cms_col, &tampered)?;
        let out_healed = reconcile_fweexpertplacement(&client, ns, "guard-place", t0).await?;
        assert!(out_healed.ready);
        assert_eq!(out_healed.updated_config_maps, vec!["guard-place-a-set"]);
        let healed_cm: ConfigMap = server
            .get_stored(&cms_col, "guard-place-a-set")
            .ok_or("missing healed ConfigMap")?;
        assert_eq!(healed_cm.immutable, None);
        assert_eq!(
            healed_cm
                .data
                .as_ref()
                .and_then(|d| d.get("a.set"))
                .map(String::as_str),
            Some(expected_subset_a)
        );

        // 6. If `FweModel` temporarily drops to `Verified=False`, previously published set ConfigMap and `status.sets` stay intact!
        let mut unverified_model = ok_model;
        if let Some(st) = unverified_model.status.as_mut() {
            st.conditions[0].status = ConditionStatus::False;
            st.conditions[0].reason = "VerificationRunning".to_string();
        }
        server.seed(&models_col, &unverified_model)?;
        let t1: Timestamp = t0.checked_add(jiff::SignedDuration::from_secs(60))?;
        let out_preserve = reconcile_fweexpertplacement(&client, ns, "guard-place", t1).await?;
        assert!(!out_preserve.ready);
        let st_preserve = server
            .get_stored::<FweExpertPlacement>(&placements_col, "guard-place")
            .and_then(|p| p.status)
            .ok_or("missing status")?;
        assert_eq!(st_preserve.conditions[0].status, ConditionStatus::False);
        assert_eq!(st_preserve.conditions[0].reason, "ModelNotVerified");
        assert!(st_preserve.sets.contains_key("a"));
        assert!(
            server
                .get_stored::<ConfigMap>(&cms_col, "guard-place-a-set")
                .is_some()
        );

        // Also check `routed_layers_from_status` rejects zero-byte slices or mismatched `n_experts`.
        let mut bad_layers = routed_layers_from_gguf_shards(&[SHARD_1, SHARD_2])?;
        bad_layers[0].n_experts = 999;
        assert!(matches!(
            routed_layers_from_status(&bad_layers),
            Err(PlacementError::InvalidModelLayers(_))
        ));
        Ok(())
    }
}
