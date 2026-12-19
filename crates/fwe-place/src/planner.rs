//! Routed-expert bank prediction, overlap tail, disjoint box assignment, coverage, and `plan.json`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io;

use fwe_core::expert_bank::{BankError, BankGeometry, BankGroupLayout, Routing};
use serde::Serialize;
use serde::ser::{SerializeMap, Serializer};
use serde_json::ser::PrettyFormatter;

use crate::model::RoutedLayer;
use crate::{ExpertKey, PlaceError, format_set};

/// Bytes in one mebibyte (`2^20`).
pub const MIB: u64 = 1 << 20;
/// Bytes in one gibibyte (`2^30`).
pub const GIB: u64 = 1 << 30;
/// Default huge-page slot alignment (`2 MiB`) used by the THP host bank.
pub const DEFAULT_BANK_ALIGN_BYTES: u64 = 2 * MIB;

/// Default `(gate/up ggml_type, down ggml_type)` pairs served by remote `f53q` boxes.
pub const F53Q_COMBOS: [(u32, u32); 11] = [
    (12, 13),
    (12, 14),
    (13, 13),
    (13, 14),
    (154, 154),
    (154, 155),
    (155, 154),
    (155, 155),
    (17, 18),
    (17, 23),
    (18, 23),
];

/// Single-rounded IEEE-754 round-to-nearest-even division `numer / denom` (`denom > 0`),
/// matching CPython's `PyLong_TrueDivide` without intermediate 53-bit double-rounding.
#[must_use]
pub fn div_u128_to_f64(numer: u128, denom: u128) -> f64 {
    if numer == 0 || denom == 0 {
        return 0.0;
    }
    let bn = (128 - numer.leading_zeros()) as i32;
    let bd = (128 - denom.leading_zeros()) as i32;
    let mut e = bn - bd;
    // Compare normalized significands to determine exact floor(log2(numer / denom)).
    let norm_ge = if e >= 0 {
        numer >= (denom << (e as u32))
    } else {
        (numer << ((-e) as u32)) >= denom
    };
    if !norm_ge {
        e -= 1;
    }
    // We want floor((numer * 2^shift) / denom) in [2^53, 2^54), where bit 0 is the 0.5-ULP guard bit.
    let shift = 53 - e;
    let (q, sticky) = if shift <= 0 {
        // Here e >= 53, so bd + (-shift) = bd + e - 53 <= bn - 53 <= 75 < 128; denom << (-shift) never overflows.
        let d_shifted = denom << ((-shift) as u32);
        (numer / d_shifted, !numer.is_multiple_of(d_shifted))
    } else {
        let lshift = shift as u32;
        let s0 = lshift.min(numer.leading_zeros());
        let cur = numer << s0;
        let rem_shifts = lshift - s0;
        let mut q_acc = cur / denom;
        let mut r = cur % denom;
        for _ in 0..rem_shifts {
            let hi = (r >> 127) != 0;
            r <<= 1;
            if hi || r >= denom {
                r = r.wrapping_sub(denom);
                q_acc = (q_acc << 1) | 1;
            } else {
                q_acc <<= 1;
            }
        }
        (q_acc, r != 0)
    };

    let guard = (q & 1) != 0;
    let mut sig53 = (q >> 1) as u64;
    let lsb = (sig53 & 1) != 0;
    if guard && (sticky || lsb) {
        sig53 += 1;
    }
    if sig53 == (1_u64 << 53) {
        sig53 >>= 1;
        e += 1;
    }
    let biased_exp = ((e + 1023) as u64) << 52;
    f64::from_bits(biased_exp | (sig53 & ((1_u64 << 52) - 1)))
}

/// Formats a finite `f64` identically to CPython's `json.dump` (`dtoa` shortest round-trip
/// with `.0` on integer fixed-point values, fixed-point for `-4 <= exp10 < 16`, and
/// `[d][.frac]e[+|-]dd` scientific notation otherwise).
pub fn format_python_float(val: f64) -> Result<String, PlaceError> {
    if !val.is_finite() {
        return Err(PlaceError::JsonSerialize(format!(
            "non-finite float {val} cannot be serialized to strict JSON"
        )));
    }
    if val == 0.0 {
        return Ok(if val.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        });
    }
    let raw = serde_json::to_string(&val).map_err(|e| PlaceError::JsonSerialize(e.to_string()))?;
    let (neg, body) = match raw.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, raw.as_str()),
    };
    let (mant, exp_part) = match body.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().unwrap_or(0)),
        None => (body, 0),
    };

    // Extract significant digits (stripping leading/trailing zeros) and base-10 scientific exponent.
    let mut digits = String::with_capacity(mant.len());
    let mut first_nonzero_pos: Option<i32> = None;
    let mut dot_index: i32 = i32::try_from(mant.len()).unwrap_or(0);
    let mut seen_digits: i32 = 0;
    for ch in mant.chars() {
        if ch == '.' {
            dot_index = seen_digits;
        } else if ch.is_ascii_digit() {
            if first_nonzero_pos.is_none() && ch != '0' {
                first_nonzero_pos = Some(seen_digits);
            }
            if first_nonzero_pos.is_some() {
                digits.push(ch);
            }
            seen_digits += 1;
        }
    }
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    let first_nz = first_nonzero_pos.unwrap_or(0);
    let exp10 = exp_part + (dot_index - 1 - first_nz);

    let mut out = String::with_capacity(digits.len() + 8);
    if neg {
        out.push('-');
    }
    if (-4..16).contains(&exp10) {
        let point_pos = exp10 + 1;
        if point_pos <= 0 {
            out.push_str("0.");
            for _ in 0..(-point_pos) {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let pp = point_pos as usize;
            if pp >= digits.len() {
                out.push_str(&digits);
                for _ in 0..(pp - digits.len()) {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..pp]);
                out.push('.');
                out.push_str(&digits[pp..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        if exp10 < 0 {
            let _ = write!(out, "e-{:02}", -exp10);
        } else {
            let _ = write!(out, "e+{exp10:02}");
        }
    }
    Ok(out)
}

struct PythonIndentFormatter<'a> {
    inner: PrettyFormatter<'a>,
}

impl<'a> PythonIndentFormatter<'a> {
    fn new() -> Self {
        Self {
            inner: PrettyFormatter::with_indent(b" "),
        }
    }
}

impl serde_json::ser::Formatter for PythonIndentFormatter<'_> {
    fn write_f64<W>(&mut self, writer: &mut W, value: f64) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        let formatted = format_python_float(value)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        writer.write_all(formatted.as_bytes())
    }

    fn write_string_fragment<W>(&mut self, writer: &mut W, fragment: &str) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        // Match Python json.dump(..., ensure_ascii=True).
        let mut ascii_start = 0;
        for (idx, ch) in fragment.char_indices() {
            if !ch.is_ascii() {
                if ascii_start < idx {
                    writer.write_all(&fragment.as_bytes()[ascii_start..idx])?;
                }
                let mut utf16_buf = [0_u16; 2];
                for unit in ch.encode_utf16(&mut utf16_buf) {
                    write!(writer, "\\u{unit:04x}")?;
                }
                ascii_start = idx + ch.len_utf8();
            }
        }
        if ascii_start < fragment.len() {
            writer.write_all(&fragment.as_bytes()[ascii_start..])?;
        }
        Ok(())
    }

    fn begin_array<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.begin_array(writer)
    }

    fn end_array<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.end_array(writer)
    }

    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.begin_array_value(writer, first)
    }

    fn end_array_value<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.end_array_value(writer)
    }

    fn begin_object<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.begin_object(writer)
    }

    fn end_object<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.end_object(writer)
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.begin_object_key(writer, first)
    }

    fn end_object_key<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.end_object_key(writer)
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.begin_object_value(writer)
    }

    fn end_object_value<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        self.inner.end_object_value(writer)
    }
}

/// Which routing selection counters rank experts and compute coverage shares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RoutingRank {
    /// Rank by `decode_selections` only (default).
    #[default]
    Decode,
    /// Rank by `decode_selections + prompt_selections`.
    DecodeAndPrompt,
}

/// Sums one or more routing CSV texts (`layer,expert,decode_selections,prompt_selections`).
pub fn read_routing_csvs(
    csv_texts: &[&str],
    rank: RoutingRank,
) -> Result<BTreeMap<ExpertKey, u64>, PlaceError> {
    let mut counts: BTreeMap<ExpertKey, u64> = BTreeMap::new();
    for (csv_idx, text) in csv_texts.iter().enumerate() {
        let mut lines = text.lines().enumerate();
        let Some((_, header_line)) = lines.find(|(_, l)| !l.trim_ascii().is_empty()) else {
            continue;
        };
        let cols: Vec<&str> = header_line.split(',').map(str::trim_ascii).collect();
        let col_idx = |want: &str| -> Result<usize, PlaceError> {
            cols.iter().position(|&c| c == want).ok_or_else(|| {
                PlaceError::InvalidRoutingCsv(format!(
                    "CSV {csv_idx}: missing required column `{want}`"
                ))
            })
        };
        let layer_col = col_idx("layer")?;
        let expert_col = col_idx("expert")?;
        let decode_col = col_idx("decode_selections")?;
        let prompt_col = match rank {
            RoutingRank::Decode => None,
            RoutingRank::DecodeAndPrompt => Some(col_idx("prompt_selections")?),
        };

        for (line_idx, raw_line) in lines {
            let trimmed = raw_line.trim_ascii();
            if trimmed.is_empty() {
                continue;
            }
            let fields: Vec<&str> = trimmed.split(',').map(str::trim_ascii).collect();
            let parse_u64 = |idx: usize, label: &str| -> Result<u64, PlaceError> {
                let s = fields.get(idx).ok_or_else(|| {
                    PlaceError::InvalidRoutingCsv(format!(
                        "CSV {csv_idx} line {}: missing `{label}` field",
                        line_idx + 1
                    ))
                })?;
                s.parse::<u64>().map_err(|err| {
                    PlaceError::InvalidRoutingCsv(format!(
                        "CSV {csv_idx} line {}: invalid `{label}` value `{s}`: {err}",
                        line_idx + 1
                    ))
                })
            };
            let layer_u64 = parse_u64(layer_col, "layer")?;
            let expert_u64 = parse_u64(expert_col, "expert")?;
            let layer = u32::try_from(layer_u64).map_err(|_| {
                PlaceError::InvalidRoutingCsv(format!(
                    "CSV {csv_idx} line {}: layer {layer_u64} exceeds u32",
                    line_idx + 1
                ))
            })?;
            let expert = u32::try_from(expert_u64).map_err(|_| {
                PlaceError::InvalidRoutingCsv(format!(
                    "CSV {csv_idx} line {}: expert {expert_u64} exceeds u32",
                    line_idx + 1
                ))
            })?;
            let decode = parse_u64(decode_col, "decode_selections")?;
            let add = match prompt_col {
                None => decode,
                Some(p_col) => {
                    let prompt = parse_u64(p_col, "prompt_selections")?;
                    decode
                        .checked_add(prompt)
                        .ok_or(PlaceError::ArithmeticOverflow)?
                }
            };
            let key = ExpertKey::new(layer, expert);
            let entry = counts.entry(key).or_insert(0);
            *entry = entry
                .checked_add(add)
                .ok_or(PlaceError::ArithmeticOverflow)?;
        }
    }
    Ok(counts)
}

/// Validated remote expert box target specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteBoxSpec {
    name: String,
    budget_bytes: u64,
    combos: Vec<(u32, u32)>,
}

impl RemoteBoxSpec {
    /// Constructs a validated remote box target.
    ///
    /// Rejects empty names, names containing `'/'`, or reserved file stems (`"bank"`, `"plan"`).
    /// When `combos` is `None`, defaults to [`F53Q_COMBOS`].
    pub fn new(
        name: impl Into<String>,
        budget_bytes: u64,
        combos: Option<Vec<(u32, u32)>>,
    ) -> Result<Self, PlaceError> {
        let name = name.into();
        if name.is_empty() || name.contains('/') || name == "bank" || name == "plan" {
            return Err(PlaceError::InvalidConfig(format!(
                "box name {name:?} is not usable as a file name"
            )));
        }
        Ok(Self {
            name,
            budget_bytes,
            combos: combos.unwrap_or_else(|| F53Q_COMBOS.to_vec()),
        })
    }

    /// Box identifier (used as `.set` and `.idx` filename stem).
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Maximum expert record bytes assigned to this box.
    #[must_use]
    pub const fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Allowed `(gate/up type, down type)` pairs for this box.
    #[must_use]
    pub fn combos(&self) -> &[(u32, u32)] {
        &self.combos
    }

    /// Whether `layer` is placeable and matches one of this box's allowed type combos.
    #[must_use]
    pub fn is_eligible(&self, layer: &RoutedLayer) -> bool {
        layer.unplaceable_reason().is_none() && self.combos.contains(&layer.combo())
    }
}

/// Group layout key: `([gate_type, up_type, down_type], [gate_bytes, up_bytes, down_bytes])`.
pub type GroupKey = ([u32; 3], [u64; 3]);

/// Groups `layers` in ascending layer order by `(types, part_bytes)` preserving first-seen group order.
#[must_use]
pub fn group_layers(layers: &BTreeMap<u32, RoutedLayer>) -> Vec<(GroupKey, Vec<RoutedLayer>)> {
    let mut groups: Vec<(GroupKey, Vec<RoutedLayer>)> = Vec::new();
    for lay in layers.values() {
        let key = (lay.types(), lay.part_bytes());
        if let Some((_, existing)) = groups.iter_mut().find(|(k, _)| *k == key) {
            existing.push(lay.clone());
        } else {
            groups.push((key, vec![lay.clone()]));
        }
    }
    groups
}

/// Computes per-group host bank slot counts by delegating to [`fwe_core::expert_bank::BankGeometry::plan`].
pub fn bank_slots(
    groups: &[(GroupKey, Vec<RoutedLayer>)],
    bank_bytes: u64,
    align_bytes: u64,
) -> Result<Vec<u32>, PlaceError> {
    if groups.is_empty() {
        return Ok(Vec::new());
    }
    for (_, ls) in groups {
        if ls.is_empty() {
            return Err(PlaceError::InvalidConfig(
                "layout group cannot be empty".to_string(),
            ));
        }
        let expected_rec = ls[0].record_bytes();
        if ls.iter().any(|l| l.record_bytes() != expected_rec) {
            return Err(PlaceError::InvalidConfig(
                "layers within one layout group disagree on record_bytes".to_string(),
            ));
        }
    }
    let first_n_expert = groups[0].1[0].n_expert();
    let max_layer = groups
        .iter()
        .flat_map(|(_, ls)| ls.iter().map(RoutedLayer::layer))
        .max()
        .unwrap_or(0);
    let n_layer = max_layer
        .checked_add(1)
        .ok_or(PlaceError::ArithmeticOverflow)?;
    let uniform_experts = groups
        .iter()
        .flat_map(|(_, ls)| ls.iter())
        .all(|l| l.n_expert() == first_n_expert);
    if !uniform_experts {
        return Err(PlaceError::InvalidModel(
            "routed expert layers disagree on n_expert".to_string(),
        ));
    }

    let routing = Routing::new(n_layer, first_n_expert, 1).map_err(PlaceError::Bank)?;
    let mut layouts = Vec::with_capacity(groups.len());
    for (_, ls) in groups {
        let layer_ids: Vec<u32> = ls.iter().map(RoutedLayer::layer).collect();
        let rec = ls[0].record_bytes();
        layouts.push(BankGroupLayout::new(layer_ids, rec, rec).map_err(PlaceError::Bank)?);
    }

    match BankGeometry::plan(bank_bytes, align_bytes, routing, layouts.clone()) {
        Ok(geom) => Ok(geom.groups().iter().map(|g| g.n_slots()).collect()),
        Err(BankError::GroupTooSmall { .. }) => {
            // At least one group received 0 slots (uncached by the host bank, e.g. bank_bytes == 0
            // or a small bank). Compute each group's exact byte share with single-rounded
            // u128/u128 -> f64 division (matching f53place.py's int(bank_bytes * host[g] / total))
            // and compensate if BankGeometry::plan's internal (budget * hb / hb) round-trips 1 ULP low.
            let mut group_host_bytes = Vec::with_capacity(groups.len());
            let mut total_host_bytes: u64 = 0;
            for (_, ls) in groups {
                let hb = u64::try_from(ls.len())
                    .ok()
                    .and_then(|n| n.checked_mul(u64::from(ls[0].n_expert())))
                    .and_then(|n| n.checked_mul(ls[0].record_bytes()))
                    .ok_or(PlaceError::ArithmeticOverflow)?;
                total_host_bytes = total_host_bytes
                    .checked_add(hb)
                    .ok_or(PlaceError::ArithmeticOverflow)?;
                group_host_bytes.push(hb);
            }

            let mut out = Vec::with_capacity(groups.len());
            for (layout, hb) in layouts.into_iter().zip(group_host_bytes) {
                let numer = u128::from(bank_bytes) * u128::from(hb);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let target_budget = div_u128_to_f64(numer, u128::from(total_host_bytes)) as u64;
                #[allow(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let roundtrip_budget = (target_budget as f64 * hb as f64 / hb as f64) as u64;
                let adjusted_budget = if roundtrip_budget < target_budget {
                    target_budget.saturating_add(1)
                } else {
                    target_budget
                };
                let single_slots =
                    match BankGeometry::plan(adjusted_budget, align_bytes, routing, vec![layout]) {
                        Ok(geom) => geom.groups()[0].n_slots(),
                        Err(BankError::GroupTooSmall { n_slots, .. }) => n_slots,
                        Err(other) => return Err(PlaceError::Bank(other)),
                    };
                out.push(single_slots);
            }
            Ok(out)
        }
        Err(other) => Err(PlaceError::Bank(other)),
    }
}

/// Steady-state predicted host bank membership, layout groups, and per-group slot counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredictedBank {
    bank: BTreeSet<ExpertKey>,
    groups: Vec<(GroupKey, Vec<RoutedLayer>)>,
    slots: Vec<u32>,
}

impl PredictedBank {
    /// Predicted resident `(layer, expert)` keys in the host bank.
    #[must_use]
    pub const fn bank(&self) -> &BTreeSet<ExpertKey> {
        &self.bank
    }

    /// Grouped routed-expert layers in ascending first-layer order.
    #[must_use]
    pub fn groups(&self) -> &[(GroupKey, Vec<RoutedLayer>)] {
        &self.groups
    }

    /// Per-group slot counts aligned with [`Self::groups`].
    #[must_use]
    pub fn slots(&self) -> &[u32] {
        &self.slots
    }
}

/// Predicts the steady-state decaying-LFU host bank membership and per-group slot counts.
pub fn predict_bank(
    bank_layers: &BTreeMap<u32, RoutedLayer>,
    counts: &BTreeMap<ExpertKey, u64>,
    bank_bytes: u64,
    align_bytes: u64,
) -> Result<PredictedBank, PlaceError> {
    let groups = group_layers(bank_layers);
    let slots = bank_slots(&groups, bank_bytes, align_bytes)?;
    let mut bank = BTreeSet::new();
    for ((_, ls), &n_slots) in groups.iter().zip(&slots) {
        let mut keys = Vec::new();
        for lay in ls {
            for x in 0..lay.n_expert() {
                keys.push(ExpertKey::new(lay.layer(), x));
            }
        }
        keys.sort_by(|a, b| {
            let ca = counts.get(a).copied().unwrap_or(0);
            let cb = counts.get(b).copied().unwrap_or(0);
            cb.cmp(&ca).then_with(|| a.cmp(b))
        });
        for &k in keys.iter().take(n_slots as usize) {
            bank.insert(k);
        }
    }
    Ok(PredictedBank {
        bank,
        groups,
        slots,
    })
}

/// Computes the memory-valve overlap tail across bank groups, interleaved coldest-first by within-group rank.
#[must_use]
pub fn overlap_tail(
    groups: &[(GroupKey, Vec<RoutedLayer>)],
    bank: &BTreeSet<ExpertKey>,
    counts: &BTreeMap<ExpertKey, u64>,
    overlap_bytes: u64,
) -> Vec<ExpertKey> {
    if overlap_bytes == 0 || bank.is_empty() || groups.is_empty() {
        return Vec::new();
    }
    let mut group_of: BTreeMap<u32, usize> = BTreeMap::new();
    for (g_idx, (_, ls)) in groups.iter().enumerate() {
        for lay in ls {
            group_of.insert(lay.layer(), g_idx);
        }
    }
    let mut per: Vec<Vec<ExpertKey>> = vec![Vec::new(); groups.len()];
    for &k in bank {
        if let Some(&g_idx) = group_of.get(&k.layer()) {
            per[g_idx].push(k);
        }
    }
    for ks in &mut per {
        ks.sort_by(|a, b| {
            let ca = counts.get(a).copied().unwrap_or(0);
            let cb = counts.get(b).copied().unwrap_or(0);
            ca.cmp(&cb).then_with(|| a.cmp(b))
        });
    }
    let mut raw_total: u128 = 0;
    for (g_idx, ks) in per.iter().enumerate() {
        if let Some(first_lay) = groups.get(g_idx).and_then(|(_, ls)| ls.first()) {
            raw_total = raw_total
                .saturating_add(u128::from(ks.len() as u64) * u128::from(first_lay.record_bytes()));
        }
    }
    let total: u128 = if raw_total == 0 { 1 } else { raw_total };

    let mut tail: Vec<(f64, ExpertKey)> = Vec::new();
    for (g_idx, ks) in per.iter().enumerate() {
        if ks.is_empty() {
            continue;
        }
        let Some(first_lay) = groups.get(g_idx).and_then(|(_, ls)| ls.first()) else {
            continue;
        };
        let rec = first_lay.record_bytes();
        if rec == 0 {
            continue;
        }
        let group_bank_bytes = u128::from(ks.len() as u64) * u128::from(rec);
        let n = match u128::from(overlap_bytes).checked_mul(group_bank_bytes) {
            Some(numer) => {
                let q_f64 = div_u128_to_f64(numer, total);
                if q_f64 >= 18_446_744_073_709_551_616.0 {
                    ks.len()
                } else {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let share_bytes = q_f64 as u64;
                    ks.len()
                        .min(usize::try_from(share_bytes / rec).unwrap_or(usize::MAX))
                }
            }
            None => ks.len(),
        };
        #[allow(clippy::cast_precision_loss)]
        let denom = ks.len() as f64;
        for (i, &k) in ks.iter().take(n).enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let rank = ((i + 1) as f64) / denom;
            tail.push((rank, k));
        }
    }
    tail.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    tail.into_iter().map(|(_, k)| k).collect()
}

/// Assignment state for one remote expert box after two-pass placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssignedBox {
    name: String,
    budget_bytes: u64,
    used_bytes: u64,
    pass_loads: [u128; 2],
    keys: Vec<ExpertKey>,
    passes: Vec<u8>,
}

impl AssignedBox {
    /// Box name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Configured capacity in bytes.
    #[must_use]
    pub const fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Assigned record bytes (`<= budget_bytes`).
    #[must_use]
    pub const fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Accumulated routing selection counts per assignment pass `[outside_bank, overlap_tail]`.
    #[must_use]
    pub const fn pass_loads(&self) -> [u128; 2] {
        self.pass_loads
    }

    /// Assigned expert keys in assignment order (hottest first within pass 0).
    #[must_use]
    pub fn keys(&self) -> &[ExpertKey] {
        &self.keys
    }

    /// Pass index (`0` = outside bank, `1` = bank overlap tail) for each entry in [`Self::keys`].
    #[must_use]
    pub fn passes(&self) -> &[u8] {
        &self.passes
    }

    /// Renders `<box>.set` (`"<layer> <expert>\n"` in assignment order).
    #[must_use]
    pub fn set_text(&self) -> String {
        format_set(&self.keys)
    }

    /// Renders `<box>.idx` (`"<gid> <offset> <gate_type> <down_type>\n"` in assignment order).
    pub fn idx_text(&self, layers: &BTreeMap<u32, RoutedLayer>) -> Result<String, PlaceError> {
        let mut out = String::with_capacity(self.keys.len().saturating_mul(24));
        let mut offset: u64 = 0;
        for &k in &self.keys {
            let lay = layers.get(&k.layer()).ok_or_else(|| {
                PlaceError::InvalidModel(format!("assigned layer {} missing from model", k.layer()))
            })?;
            let gid = u64::from(k.layer())
                .checked_mul(u64::from(lay.n_expert()))
                .and_then(|v| v.checked_add(u64::from(k.expert())))
                .ok_or(PlaceError::ArithmeticOverflow)?;
            let _ = writeln!(out, "{gid} {offset} {} {}", lay.types()[0], lay.types()[2]);
            offset = offset
                .checked_add(lay.record_bytes())
                .ok_or(PlaceError::ArithmeticOverflow)?;
        }
        Ok(out)
    }
}

/// Assigns experts disjointly across `boxes` in two passes:
/// pass 0 places experts outside `bank` (hottest per record byte first),
/// pass 1 places valid, unplaced entries from `tail` in order.
#[must_use]
pub fn assign(
    placeable_layers: &BTreeMap<u32, RoutedLayer>,
    counts: &BTreeMap<ExpertKey, u64>,
    bank: &BTreeSet<ExpertKey>,
    boxes: &[RemoteBoxSpec],
    tail: &[ExpertKey],
) -> Vec<AssignedBox> {
    let mut outside: Vec<ExpertKey> = Vec::new();
    for (&layer_id, lay) in placeable_layers {
        for x in 0..lay.n_expert() {
            let k = ExpertKey::new(layer_id, x);
            if !bank.contains(&k) {
                outside.push(k);
            }
        }
    }
    outside.sort_by(|a, b| {
        #[allow(clippy::cast_precision_loss)]
        let da = (counts.get(a).copied().unwrap_or(0) as f64)
            / (placeable_layers[&a.layer()].record_bytes() as f64);
        #[allow(clippy::cast_precision_loss)]
        let db = (counts.get(b).copied().unwrap_or(0) as f64)
            / (placeable_layers[&b.layer()].record_bytes() as f64);
        db.total_cmp(&da).then_with(|| a.cmp(b))
    });

    let mut state: Vec<AssignedBox> = boxes
        .iter()
        .map(|b| AssignedBox {
            name: b.name().to_string(),
            budget_bytes: b.budget_bytes(),
            used_bytes: 0,
            pass_loads: [0, 0],
            keys: Vec::new(),
            passes: Vec::new(),
        })
        .collect();

    let mut placed: BTreeSet<ExpertKey> = BTreeSet::new();
    for (pss, candidates) in [outside.as_slice(), tail].into_iter().enumerate() {
        for &k in candidates {
            let Some(lay) = placeable_layers.get(&k.layer()) else {
                continue;
            };
            if k.expert() >= lay.n_expert() || placed.contains(&k) {
                continue;
            }
            let mut best: Option<((f64, f64), usize)> = None;
            for (box_idx, b) in boxes.iter().enumerate() {
                if !b.is_eligible(lay) || b.budget_bytes() == 0 {
                    continue;
                }
                let s = &state[box_idx];
                let Some(next_used) = s.used_bytes.checked_add(lay.record_bytes()) else {
                    continue;
                };
                if next_used > b.budget_bytes() {
                    continue;
                }
                let budget_u128 = u128::from(b.budget_bytes());
                let key = (
                    div_u128_to_f64(s.pass_loads[pss], budget_u128),
                    div_u128_to_f64(u128::from(s.used_bytes), budget_u128),
                );
                let is_better = match best {
                    None => true,
                    Some((best_key, _)) => match key.0.total_cmp(&best_key.0) {
                        Ordering::Less => true,
                        Ordering::Equal => key.1.total_cmp(&best_key.1) == Ordering::Less,
                        Ordering::Greater => false,
                    },
                };
                if is_better {
                    best = Some((key, box_idx));
                }
            }
            if let Some((_, win_idx)) = best {
                placed.insert(k);
                let s = &mut state[win_idx];
                s.used_bytes += lay.record_bytes();
                s.pass_loads[pss] = s.pass_loads[pss]
                    .saturating_add(u128::from(counts.get(&k).copied().unwrap_or(0)));
                s.keys.push(k);
                s.passes.push(if pss == 0 { 0 } else { 1 });
            }
        }
    }
    state
}

#[derive(Clone, Debug, PartialEq)]
struct OrderedMap<V>(Vec<(String, V)>);

impl<V> OrderedMap<V> {
    pub fn iter(&self) -> std::slice::Iter<'_, (String, V)> {
        self.0.iter()
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&V> {
        self.0.iter().find_map(|(k, v)| (k == key).then_some(v))
    }
}

impl<V: Serialize> Serialize for OrderedMap<V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// Share of selections over banked layers served by the host bank, remote boxes, and host NVMe.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CoverageSummary {
    bank: f64,
    boxes: OrderedMap<f64>,
    nvme: f64,
}

impl CoverageSummary {
    /// Fraction of selections served from the host expert bank.
    #[must_use]
    pub const fn bank(&self) -> f64 {
        self.bank
    }

    /// Fraction of selections served by each remote box (in config order).
    #[must_use]
    pub fn boxes(&self) -> &[(String, f64)] {
        &self.boxes.0
    }

    /// Fraction of selections falling back to local NVMe.
    #[must_use]
    pub const fn nvme(&self) -> f64 {
        self.nvme
    }
}

/// Computes decode/selection share served by `bank`, each remote box (outside `bank` only), and NVMe.
#[must_use]
pub fn coverage(
    counts: &BTreeMap<ExpertKey, u64>,
    bank_layers: &BTreeMap<u32, RoutedLayer>,
    bank: &BTreeSet<ExpertKey>,
    assigned: &[AssignedBox],
) -> CoverageSummary {
    let raw_total: u128 = counts
        .iter()
        .filter(|(k, _)| bank_layers.contains_key(&k.layer()))
        .map(|(_, &v)| u128::from(v))
        .sum();
    let total: u128 = if raw_total == 0 { 1 } else { raw_total };
    let b_sum: u128 = bank
        .iter()
        .map(|k| u128::from(counts.get(k).copied().unwrap_or(0)))
        .sum();
    let mut per_box: Vec<(String, u128)> = Vec::with_capacity(assigned.len());
    let mut remote_sum: u128 = 0;
    for box_state in assigned {
        let s: u128 = box_state
            .keys()
            .iter()
            .filter(|k| !bank.contains(k))
            .map(|k| u128::from(counts.get(k).copied().unwrap_or(0)))
            .sum();
        remote_sum = remote_sum.saturating_add(s);
        per_box.push((box_state.name().to_string(), s));
    }
    let bank_share = div_u128_to_f64(b_sum, total);
    let boxes_share = OrderedMap(
        per_box
            .into_iter()
            .map(|(n, v)| (n, div_u128_to_f64(v, total)))
            .collect(),
    );
    let nvme_num = total.saturating_sub(b_sum).saturating_sub(remote_sum);
    let nvme_share = div_u128_to_f64(nvme_num, total);
    CoverageSummary {
        bank: bank_share,
        boxes: boxes_share,
        nvme: nvme_share,
    }
}

/// Validated placement problem input combining model layers, routing histogram, bank settings, and boxes.
#[derive(Clone, Debug)]
pub struct PlacementInput {
    placeable_layers: BTreeMap<u32, RoutedLayer>,
    bank_layers: BTreeMap<u32, RoutedLayer>,
    counts: BTreeMap<ExpertKey, u64>,
    bank_bytes: u64,
    align_bytes: u64,
    overlap_bytes: u64,
    boxes: Vec<RemoteBoxSpec>,
}

impl PlacementInput {
    /// Constructs a validated placement input matching `f53place.py`'s `load_config` rules.
    ///
    /// An empty `only_layers` set (`Some(&BTreeSet::new())`) is treated identically to `None`,
    /// matching Python's truthiness (`L in only if only else True`).
    pub fn new(
        every_layer: BTreeMap<u32, RoutedLayer>,
        counts: BTreeMap<ExpertKey, u64>,
        only_layers: Option<&BTreeSet<u32>>,
        bank_bytes: u64,
        align_bytes: u64,
        overlap_bytes: u64,
        boxes: Vec<RemoteBoxSpec>,
    ) -> Result<Self, PlaceError> {
        if !align_bytes.is_power_of_two() {
            return Err(PlaceError::InvalidConfig(format!(
                "bank alignment {align_bytes} must be a non-zero power of two"
            )));
        }
        let mut seen_names = BTreeSet::new();
        for b in &boxes {
            if !seen_names.insert(b.name()) {
                return Err(PlaceError::InvalidConfig(
                    "box names must be unique".to_string(),
                ));
            }
        }
        let only_layers = only_layers.filter(|s| !s.is_empty());
        let routed: BTreeSet<u32> = counts.keys().map(|k| k.layer()).collect();
        let mut bank_layers = BTreeMap::new();
        let mut placeable_layers = BTreeMap::new();
        for (layer_id, lay) in every_layer {
            let in_only = only_layers.is_some_and(|s| s.contains(&layer_id));
            if routed.contains(&layer_id) || in_only {
                let allowed_by_filter = only_layers.is_none_or(|s| s.contains(&layer_id));
                if lay.unplaceable_reason().is_none() && allowed_by_filter {
                    placeable_layers.insert(layer_id, lay.clone());
                }
                bank_layers.insert(layer_id, lay);
            }
        }
        Ok(Self {
            placeable_layers,
            bank_layers,
            counts,
            bank_bytes,
            align_bytes,
            overlap_bytes,
            boxes,
        })
    }

    /// Layers eligible for remote box placement.
    #[must_use]
    pub const fn placeable_layers(&self) -> &BTreeMap<u32, RoutedLayer> {
        &self.placeable_layers
    }

    /// All routed expert layers counted in the host bank model.
    #[must_use]
    pub const fn bank_layers(&self) -> &BTreeMap<u32, RoutedLayer> {
        &self.bank_layers
    }
}

/// Summary of one layout group in `plan.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PlanGroupSummary {
    layers: Vec<u32>,
    types: [u32; 3],
    record_bytes: u64,
    slots: u32,
    of: u32,
}

impl PlanGroupSummary {
    /// Layers belonging to this layout group.
    #[must_use]
    pub fn layers(&self) -> &[u32] {
        &self.layers
    }

    /// `[gate_type, up_type, down_type]`.
    #[must_use]
    pub const fn types(&self) -> [u32; 3] {
        self.types
    }

    /// Expert record byte length.
    #[must_use]
    pub const fn record_bytes(&self) -> u64 {
        self.record_bytes
    }

    /// Host bank slot count computed by [`fwe_core::expert_bank`].
    #[must_use]
    pub const fn slots(&self) -> u32 {
        self.slots
    }

    /// Total experts across all layers in this group (`layers.len() * n_expert`).
    #[must_use]
    pub const fn of(&self) -> u32 {
        self.of
    }
}

/// Per-box summary entry in `plan.json`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlanBoxSummary {
    budget_bytes: u64,
    records: usize,
    bytes: u64,
    unserved_combos: Vec<[u32; 2]>,
    outside_bank: usize,
    bank_overlap: usize,
    decode_share: f64,
}

impl PlanBoxSummary {
    /// Configured capacity in bytes.
    #[must_use]
    pub const fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Number of assigned expert records.
    #[must_use]
    pub const fn records(&self) -> usize {
        self.records
    }

    /// Total bytes of assigned expert records.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Any placed `[gate_type, down_type]` combos not in [`F53Q_COMBOS`].
    #[must_use]
    pub fn unserved_combos(&self) -> &[[u32; 2]] {
        &self.unserved_combos
    }

    /// Count of placed experts outside the predicted host bank (pass 0).
    #[must_use]
    pub const fn outside_bank(&self) -> usize {
        self.outside_bank
    }

    /// Count of placed experts from the bank overlap tail (pass 1).
    #[must_use]
    pub const fn bank_overlap(&self) -> usize {
        self.bank_overlap
    }

    /// Share of selections served by this box.
    #[must_use]
    pub const fn decode_share(&self) -> f64 {
        self.decode_share
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct PlanJsonDoc {
    bank_mib: f64,
    overlap_mib: f64,
    decode_selections: u64,
    layers: Vec<u32>,
    bank_layers: Vec<u32>,
    groups: Vec<PlanGroupSummary>,
    boxes: OrderedMap<PlanBoxSummary>,
    coverage: CoverageSummary,
    nvme_if_box_down: OrderedMap<f64>,
}

/// Complete deterministic placement result (`plan.json`, `bank.set`, `<box>.set`, and `<box>.idx`).
#[derive(Clone, Debug, PartialEq)]
pub struct PlacementPlan {
    doc: PlanJsonDoc,
    bank_set: BTreeSet<ExpertKey>,
    assigned_boxes: Vec<AssignedBox>,
    placeable_layers: BTreeMap<u32, RoutedLayer>,
}

impl PlacementPlan {
    /// Predicted host bank expert membership.
    #[must_use]
    pub const fn bank_set(&self) -> &BTreeSet<ExpertKey> {
        &self.bank_set
    }

    /// Renders `bank.set` (`"<layer> <expert>\n"` sorted by `(layer, expert)`).
    #[must_use]
    pub fn bank_set_text(&self) -> String {
        let sorted: Vec<ExpertKey> = self.bank_set.iter().copied().collect();
        format_set(&sorted)
    }

    /// Per-group layout and slot summaries.
    #[must_use]
    pub fn groups(&self) -> &[PlanGroupSummary] {
        &self.doc.groups
    }

    /// Per-box assignment details in config order.
    #[must_use]
    pub fn assigned_boxes(&self) -> &[AssignedBox] {
        &self.assigned_boxes
    }

    /// Per-box `plan.json` summary entries in config order.
    #[must_use]
    pub fn box_summaries(&self) -> &[(String, PlanBoxSummary)] {
        &self.doc.boxes.0
    }

    /// Selection coverage breakdown (`bank`, `boxes`, `nvme`).
    #[must_use]
    pub const fn coverage(&self) -> &CoverageSummary {
        &self.doc.coverage
    }

    /// NVMe selection share if each single box goes offline (`nvme + box_share`).
    #[must_use]
    pub fn nvme_if_box_down(&self) -> &[(String, f64)] {
        &self.doc.nvme_if_box_down.0
    }

    /// Renders `<box>.idx` for the named box.
    pub fn box_idx_text(&self, box_name: &str) -> Result<String, PlaceError> {
        let b = self
            .assigned_boxes
            .iter()
            .find(|b| b.name() == box_name)
            .ok_or_else(|| PlaceError::InvalidConfig(format!("unknown box `{box_name}`")))?;
        b.idx_text(&self.placeable_layers)
    }

    /// Serializes `plan.json` matching Python `json.dump(plan, f, indent=1)` byte for byte.
    pub fn to_plan_json(&self) -> Result<String, PlaceError> {
        let mut buf = Vec::new();
        let formatter = PythonIndentFormatter::new();
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
        self.doc
            .serialize(&mut ser)
            .map_err(|err| PlaceError::JsonSerialize(err.to_string()))?;
        String::from_utf8(buf).map_err(|err| PlaceError::JsonSerialize(err.to_string()))
    }
}

/// Runs the full `f53place` placement algorithm on `input`.
pub fn make_plan(input: &PlacementInput) -> Result<PlacementPlan, PlaceError> {
    let predicted = predict_bank(
        &input.bank_layers,
        &input.counts,
        input.bank_bytes,
        input.align_bytes,
    )?;
    let PredictedBank {
        bank: bank_set,
        groups,
        slots,
    } = predicted;
    let raw_tail = overlap_tail(&groups, &bank_set, &input.counts, input.overlap_bytes);
    let tail: Vec<ExpertKey> = raw_tail
        .into_iter()
        .filter(|k| input.placeable_layers.contains_key(&k.layer()))
        .collect();
    let assigned_boxes = assign(
        &input.placeable_layers,
        &input.counts,
        &bank_set,
        &input.boxes,
        &tail,
    );
    let cov = coverage(
        &input.counts,
        &input.bank_layers,
        &bank_set,
        &assigned_boxes,
    );

    let mut box_summaries = Vec::with_capacity(assigned_boxes.len());
    for b_state in &assigned_boxes {
        let mut placed_combos: BTreeSet<(u32, u32)> = BTreeSet::new();
        for k in b_state.keys() {
            if let Some(lay) = input.placeable_layers.get(&k.layer()) {
                placed_combos.insert(lay.combo());
            }
        }
        let unserved_combos: Vec<[u32; 2]> = placed_combos
            .into_iter()
            .filter(|c| !F53Q_COMBOS.contains(c))
            .map(|(g, d)| [g, d])
            .collect();
        let outside_bank = b_state.passes().iter().filter(|&&p| p == 0).count();
        let bank_overlap = b_state.passes().iter().filter(|&&p| p == 1).count();
        let decode_share = cov.boxes.get(b_state.name()).copied().unwrap_or(0.0);
        box_summaries.push((
            b_state.name().to_string(),
            PlanBoxSummary {
                budget_bytes: b_state.budget_bytes(),
                records: b_state.keys().len(),
                bytes: b_state.used_bytes(),
                unserved_combos,
                outside_bank,
                bank_overlap,
                decode_share,
            },
        ));
    }

    let total_selections: u64 = input
        .counts
        .iter()
        .filter(|(k, _)| input.bank_layers.contains_key(&k.layer()))
        .try_fold(0_u64, |acc, (_, &v)| acc.checked_add(v))
        .ok_or(PlaceError::ArithmeticOverflow)?;

    let mut group_summaries = Vec::with_capacity(groups.len());
    for ((g_key, ls), &n_slots) in groups.iter().zip(&slots) {
        let of = u32::try_from(ls.len())
            .ok()
            .and_then(|n| n.checked_mul(ls[0].n_expert()))
            .ok_or(PlaceError::ArithmeticOverflow)?;
        group_summaries.push(PlanGroupSummary {
            layers: ls.iter().map(RoutedLayer::layer).collect(),
            types: g_key.0,
            record_bytes: ls[0].record_bytes(),
            slots: n_slots,
            of,
        });
    }

    let nvme_if_box_down = OrderedMap(
        cov.boxes
            .iter()
            .map(|(n, v)| (n.clone(), cov.nvme + *v))
            .collect(),
    );

    let bank_mib = div_u128_to_f64(u128::from(input.bank_bytes), u128::from(MIB));
    let overlap_mib = div_u128_to_f64(u128::from(input.overlap_bytes), u128::from(MIB));

    let doc = PlanJsonDoc {
        bank_mib,
        overlap_mib,
        decode_selections: total_selections,
        layers: input.placeable_layers.keys().copied().collect(),
        bank_layers: input.bank_layers.keys().copied().collect(),
        groups: group_summaries,
        boxes: OrderedMap(box_summaries),
        coverage: cov,
        nvme_if_box_down,
    };

    Ok(PlacementPlan {
        doc,
        bank_set,
        assigned_boxes,
        placeable_layers: input.placeable_layers.clone(),
    })
}
