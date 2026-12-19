//! GGUF v2/v3 shard header and K3XS `.json` sidecar readers for routed-expert layer layouts.

use std::collections::BTreeMap;
use std::fmt;

use serde::Deserialize;

use crate::PlaceError;

const GGUF_PARTS: [&str; 3] = ["gate", "up", "down"];

/// Typed failure modes when sizing a single routed-expert matrix slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceBytesError {
    /// The GGML tensor storage type is not in [`ggml_expert_type_block`].
    UnsupportedGgmlType(u32),
    /// The inner row dimension (`ne0`) is not a multiple of 256 elements.
    UnalignedRowElements(u64),
    /// Multiplying blocks and rows overflowed `u64`.
    ArithmeticOverflow,
}

impl fmt::Display for SliceBytesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedGgmlType(ty) => write!(f, "ggml type {ty} has no block size here"),
            Self::UnalignedRowElements(ne0) => {
                write!(f, "row of {ne0} values is not whole 256-value blocks")
            }
            Self::ArithmeticOverflow => write!(f, "expert slice byte count overflowed u64"),
        }
    }
}

impl std::error::Error for SliceBytesError {}

/// Rounds `value` up to the next multiple of `align` (`align > 0`).
pub fn pad_to(value: u64, align: u64) -> Result<u64, PlaceError> {
    if align == 0 {
        return Err(PlaceError::InvalidConfig(
            "alignment must be non-zero".to_string(),
        ));
    }
    if value.is_multiple_of(align) {
        Ok(value)
    } else {
        value
            .checked_add(align - (value % align))
            .ok_or(PlaceError::ArithmeticOverflow)
    }
}

/// Returns `(bytes_per_256_block, per_row_header_bytes)` for supported routed-expert GGML types.
#[must_use]
pub const fn ggml_expert_type_block(ggml_type: u32) -> Option<(u64, u64)> {
    match ggml_type {
        10 => Some((84, 0)),   // Q2_K
        11 => Some((110, 0)),  // Q3_K
        12 => Some((144, 0)),  // Q4_K
        13 => Some((176, 0)),  // Q5_K
        14 => Some((210, 0)),  // Q6_K
        16 => Some((66, 0)),   // IQ2_XXS
        17 => Some((74, 0)),   // IQ2_XS
        18 => Some((98, 0)),   // IQ3_XXS
        21 => Some((110, 0)),  // IQ3_S
        22 => Some((82, 0)),   // IQ2_S
        23 => Some((136, 0)),  // IQ4_XS
        154 => Some((100, 4)), // IQ3_KT (fp32 row scale)
        155 => Some((128, 4)), // IQ4_KT (fp32 row scale)
        _ => None,
    }
}

/// Encoded byte size of one expert matrix slice (`ne1` rows of `ne0` elements, `ne0 % 256 == 0`).
pub fn slice_bytes(ggml_type: u32, ne0: u64, ne1: u64) -> Result<u64, SliceBytesError> {
    let Some((blk, hdr)) = ggml_expert_type_block(ggml_type) else {
        return Err(SliceBytesError::UnsupportedGgmlType(ggml_type));
    };
    if !ne0.is_multiple_of(256) {
        return Err(SliceBytesError::UnalignedRowElements(ne0));
    }
    let blocks = ne0 / 256;
    blocks
        .checked_mul(blk)
        .and_then(|b| b.checked_add(hdr))
        .and_then(|row| row.checked_mul(ne1))
        .ok_or(SliceBytesError::ArithmeticOverflow)
}

/// Source span metadata `(source_index, expert0_offset, expert_stride)` for one matrix part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartSource {
    source_index: usize,
    expert0_offset: u64,
    stride: u64,
}

impl PartSource {
    /// Constructs a matrix source span descriptor.
    #[must_use]
    pub const fn new(source_index: usize, expert0_offset: u64, stride: u64) -> Self {
        Self {
            source_index,
            expert0_offset,
            stride,
        }
    }

    /// Shard or store index within the input source list.
    #[must_use]
    pub const fn source_index(self) -> usize {
        self.source_index
    }

    /// Byte offset of expert 0's slice in that source.
    #[must_use]
    pub const fn expert0_offset(self) -> u64 {
        self.expert0_offset
    }

    /// Byte distance between consecutive experts `x` and `x + 1`.
    #[must_use]
    pub const fn stride(self) -> u64 {
        self.stride
    }
}

/// One routed-expert MoE layer (`gate`, `up`, `down`) extracted from GGUF shards or a K3XS index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutedLayer {
    layer: u32,
    types: [u32; 3],
    part_bytes: [u64; 3],
    record_bytes: u64,
    sources: [PartSource; 3],
    n_expert: u32,
    unplaceable_reason: Option<String>,
}

impl RoutedLayer {
    /// Constructs one routed-expert layer descriptor, marking `gate != up` type mismatches
    /// as unplaceable on remote boxes while retaining the layer for host bank sizing.
    pub fn new(
        layer: u32,
        types: [u32; 3],
        part_bytes: [u64; 3],
        sources: [PartSource; 3],
        n_expert: u32,
    ) -> Result<Self, PlaceError> {
        if n_expert == 0 {
            return Err(PlaceError::InvalidModel(format!(
                "layer {layer}: expert count must be at least 1"
            )));
        }
        let record_bytes = part_bytes[0]
            .checked_add(part_bytes[1])
            .and_then(|s| s.checked_add(part_bytes[2]))
            .ok_or(PlaceError::ArithmeticOverflow)?;
        if record_bytes == 0 {
            return Err(PlaceError::InvalidModel(format!(
                "layer {layer}: record size must be non-zero"
            )));
        }
        let unplaceable_reason = if types[0] == types[1] {
            None
        } else {
            Some(format!(
                "gate type {} != up type {}, which f53q does not take (an .idx line has one gate/up type)",
                types[0], types[1]
            ))
        };
        Ok(Self {
            layer,
            types,
            part_bytes,
            record_bytes,
            sources,
            n_expert,
            unplaceable_reason,
        })
    }

    /// Transformer layer index (`blk.<layer>`).
    #[must_use]
    pub const fn layer(&self) -> u32 {
        self.layer
    }

    /// Raw GGML type ids `[gate, up, down]`.
    #[must_use]
    pub const fn types(&self) -> [u32; 3] {
        self.types
    }

    /// Per-expert matrix slice byte sizes `[gate, up, down]`.
    #[must_use]
    pub const fn part_bytes(&self) -> [u64; 3] {
        self.part_bytes
    }

    /// Sum of `gate + up + down` bytes for one expert record.
    #[must_use]
    pub const fn record_bytes(&self) -> u64 {
        self.record_bytes
    }

    /// Per-part source spans `[gate, up, down]`.
    #[must_use]
    pub const fn sources(&self) -> [PartSource; 3] {
        self.sources
    }

    /// Number of routed experts in this layer.
    #[must_use]
    pub const fn n_expert(&self) -> u32 {
        self.n_expert
    }

    /// Reason no remote box can serve this layer (`None` when placeable).
    #[must_use]
    pub fn unplaceable_reason(&self) -> Option<&str> {
        self.unplaceable_reason.as_deref()
    }

    /// `(gate/up type, down type)` pair checked against a remote box's `combos`.
    #[must_use]
    pub const fn combo(&self) -> (u32, u32) {
        (self.types[0], self.types[2])
    }

    /// Returns `(source_index, byte_offset, byte_len)` spans for `expert` in `[gate, up, down]` order.
    pub fn expert_spans(&self, expert: u32) -> Result<[(usize, u64, u64); 3], PlaceError> {
        if expert >= self.n_expert {
            return Err(PlaceError::InvalidConfig(format!(
                "expert {expert} out of range for layer {} (n_expert={})",
                self.layer, self.n_expert
            )));
        }
        let x = u64::from(expert);
        let mut out = [(0usize, 0u64, 0u64); 3];
        for (i, slot) in out.iter_mut().enumerate() {
            let src = self.sources[i];
            let off = x
                .checked_mul(src.stride)
                .and_then(|d| src.expert0_offset.checked_add(d))
                .ok_or(PlaceError::ArithmeticOverflow)?;
            *slot = (src.source_index, off, self.part_bytes[i]);
        }
        Ok(out)
    }
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], PlaceError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| PlaceError::InvalidModel("GGUF offset overflow".to_string()))?;
        if end > self.bytes.len() {
            return Err(PlaceError::InvalidModel(
                "unexpected EOF while reading GGUF header".to_string(),
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn skip(&mut self, n: u64) -> Result<(), PlaceError> {
        let step = usize::try_from(n)
            .map_err(|_| PlaceError::InvalidModel("GGUF skip exceeds address space".to_string()))?;
        let _ = self.take(step)?;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, PlaceError> {
        let b = self.take(1)?;
        Ok(b[0])
    }

    fn read_i8(&mut self) -> Result<i8, PlaceError> {
        let b = self.take(1)?;
        Ok(i8::from_le_bytes([b[0]]))
    }

    fn read_u16(&mut self) -> Result<u16, PlaceError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, PlaceError> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, PlaceError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, PlaceError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, PlaceError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, PlaceError> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_string(&mut self) -> Result<String, PlaceError> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| {
            PlaceError::InvalidModel("GGUF string length exceeds usize".to_string())
        })?;
        let raw = self.take(len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn skip_string(&mut self) -> Result<(), PlaceError> {
        let len = self.read_u64()?;
        self.skip(len)
    }
}

const fn gguf_scalar_width(val_type: u32) -> Option<u64> {
    match val_type {
        0 | 1 | 7 => Some(1),
        2..=3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn read_gguf_alignment_value(cur: &mut ByteCursor<'_>, val_type: u32) -> Result<u64, PlaceError> {
    let signed_to_u64 = |v: i64| -> Result<u64, PlaceError> {
        u64::try_from(v).map_err(|_| {
            PlaceError::InvalidModel(format!("general.alignment cannot be negative ({v})"))
        })
    };
    let raw = match val_type {
        0 => u64::from(cur.read_u8()?),
        1 => signed_to_u64(i64::from(cur.read_i8()?))?,
        2 => u64::from(cur.read_u16()?),
        3 => signed_to_u64(i64::from(cur.read_i16()?))?,
        4 => u64::from(cur.read_u32()?),
        5 => signed_to_u64(i64::from(cur.read_i32()?))?,
        10 => cur.read_u64()?,
        11 => signed_to_u64(cur.read_i64()?)?,
        other => {
            return Err(PlaceError::InvalidModel(format!(
                "general.alignment has non-integer GGUF type {other}"
            )));
        }
    };
    Ok(if raw == 0 { 32 } else { raw })
}

fn skip_gguf_value(cur: &mut ByteCursor<'_>, val_type: u32, depth: u8) -> Result<(), PlaceError> {
    if depth > 8 {
        return Err(PlaceError::InvalidModel(
            "GGUF nested array depth exceeds 8".to_string(),
        ));
    }
    match val_type {
        8 => cur.skip_string(),
        9 => {
            let elem_type = cur.read_u32()?;
            let count = cur.read_u64()?;
            if let Some(width) = gguf_scalar_width(elem_type) {
                let bytes = count.checked_mul(width).ok_or_else(|| {
                    PlaceError::InvalidModel("GGUF array byte overflow".to_string())
                })?;
                cur.skip(bytes)
            } else {
                for _ in 0..count {
                    skip_gguf_value(cur, elem_type, depth + 1)?;
                }
                Ok(())
            }
        }
        other => {
            let Some(width) = gguf_scalar_width(other) else {
                return Err(PlaceError::InvalidModel(format!(
                    "unknown GGUF metadata value type {other}"
                )));
            };
            cur.skip(width)
        }
    }
}

#[derive(Clone, Debug)]
struct GgufTensorEntry {
    shard_index: usize,
    dims: Vec<u64>,
    ggml_type: u32,
    abs_offset: u64,
}

fn parse_gguf_header_tensors(
    shard_index: usize,
    bytes: &[u8],
) -> Result<Vec<(String, GgufTensorEntry)>, PlaceError> {
    let mut cur = ByteCursor::new(bytes);
    if cur.take(4)? != b"GGUF" {
        return Err(PlaceError::InvalidModel(format!(
            "shard {shard_index}: not a GGUF file"
        )));
    }
    let version = cur.read_u32()?;
    if version < 2 {
        return Err(PlaceError::InvalidModel(format!(
            "shard {shard_index}: GGUF version {version} unsupported"
        )));
    }
    let tensor_count = cur.read_u64()?;
    let kv_count = cur.read_u64()?;

    let mut alignment: u64 = 32;
    for _ in 0..kv_count {
        let key = cur.read_string()?;
        let val_type = cur.read_u32()?;
        if key == "general.alignment" {
            alignment = read_gguf_alignment_value(&mut cur, val_type)?;
        } else {
            skip_gguf_value(&mut cur, val_type, 0)?;
        }
    }

    // Each tensor record requires at least 24 bytes in the directory (8 name len + 4 n_dims + 4 type + 8 offset).
    let max_possible = cur.remaining() / 24;
    let prealloc = usize::try_from(tensor_count)
        .unwrap_or(max_possible)
        .min(max_possible);
    let mut raw_tensors = Vec::with_capacity(prealloc);
    for _ in 0..tensor_count {
        let name = cur.read_string()?;
        let n_dims = cur.read_u32()?;
        if n_dims > 8 {
            return Err(PlaceError::InvalidModel(format!(
                "shard {shard_index}: tensor `{name}` has {n_dims} dims"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(cur.read_u64()?);
        }
        let ggml_type = cur.read_u32()?;
        let rel_offset = cur.read_u64()?;
        raw_tensors.push((name, dims, ggml_type, rel_offset));
    }

    let base = pad_to(cur.pos as u64, alignment)?;
    let mut out = Vec::with_capacity(raw_tensors.len());
    for (name, dims, ggml_type, rel_offset) in raw_tensors {
        let abs_offset = base
            .checked_add(rel_offset)
            .ok_or(PlaceError::ArithmeticOverflow)?;
        out.push((
            name,
            GgufTensorEntry {
                shard_index,
                dims,
                ggml_type,
                abs_offset,
            },
        ));
    }
    Ok(out)
}

/// Parsed routed-expert layers and any skipped unsized layers from GGUF shard headers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufLayersReport {
    layers: BTreeMap<u32, RoutedLayer>,
    skipped: Vec<(u32, String)>,
}

impl GgufLayersReport {
    /// Sized routed-expert layers keyed by layer index.
    #[must_use]
    pub const fn layers(&self) -> &BTreeMap<u32, RoutedLayer> {
        &self.layers
    }

    /// Consumes the report and returns `(layers, skipped)`.
    #[must_use]
    pub fn into_parts(self) -> (BTreeMap<u32, RoutedLayer>, Vec<(u32, String)>) {
        (self.layers, self.skipped)
    }

    /// Layers omitted from both bank sizing and box placement because their GGML type
    /// has no block size here or their row dimension is not a multiple of 256.
    #[must_use]
    pub fn skipped(&self) -> &[(u32, String)] {
        &self.skipped
    }
}

/// Extracts routed-expert layers from one or more GGUF v2/v3 shard byte slices.
pub fn layers_from_gguf_shards(shards: &[&[u8]]) -> Result<GgufLayersReport, PlaceError> {
    let mut tensors: BTreeMap<String, GgufTensorEntry> = BTreeMap::new();
    let mut gate_names: Vec<String> = Vec::new();
    for (idx, shard) in shards.iter().enumerate() {
        for (name, entry) in parse_gguf_header_tensors(idx, shard)? {
            if !tensors.contains_key(&name)
                && name.starts_with("blk.")
                && name.ends_with(".ffn_gate_exps.weight")
            {
                gate_names.push(name.clone());
            }
            tensors.insert(name, entry);
        }
    }

    let mut out = BTreeMap::new();
    let mut skipped = Vec::new();
    for gate_name in gate_names {
        let Some(after_blk) = gate_name.strip_prefix("blk.") else {
            continue;
        };
        let Some((layer_seg, _)) = after_blk.split_once('.') else {
            continue;
        };
        if layer_seg.is_empty() || !layer_seg.bytes().all(|b| b.is_ascii_digit()) {
            return Err(PlaceError::InvalidModel(format!(
                "invalid layer index `{layer_seg}` in tensor `{gate_name}`"
            )));
        }
        let layer = layer_seg.parse::<u32>().map_err(|err| {
            PlaceError::InvalidModel(format!("invalid layer index `{layer_seg}`: {err}"))
        })?;
        let Some(gate) = tensors.get(&format!("blk.{layer}.ffn_{}_exps.weight", GGUF_PARTS[0]))
        else {
            continue;
        };
        let Some(up) = tensors.get(&format!("blk.{layer}.ffn_{}_exps.weight", GGUF_PARTS[1]))
        else {
            continue;
        };
        let Some(down) = tensors.get(&format!("blk.{layer}.ffn_{}_exps.weight", GGUF_PARTS[2]))
        else {
            continue;
        };
        let parts = [gate, up, down];
        if parts[0].dims.len() != 3 {
            return Err(PlaceError::InvalidModel(format!(
                "layer {layer}: expert tensors disagree on the expert count"
            )));
        }
        let ne_u64 = parts[0].dims[2];
        if parts
            .iter()
            .any(|t| t.dims.len() != 3 || t.dims[2] != ne_u64)
        {
            return Err(PlaceError::InvalidModel(format!(
                "layer {layer}: expert tensors disagree on the expert count"
            )));
        }
        let n_expert = u32::try_from(ne_u64).map_err(|_| {
            PlaceError::InvalidModel(format!("layer {layer}: expert count {ne_u64} exceeds u32"))
        })?;
        let types = [parts[0].ggml_type, parts[1].ggml_type, parts[2].ggml_type];
        let mut sizes = [0u64; 3];
        let mut skip_why: Option<String> = None;
        for (i, t) in parts.iter().enumerate() {
            match slice_bytes(t.ggml_type, t.dims[0], t.dims[1]) {
                Ok(sz) => sizes[i] = sz,
                Err(
                    err @ (SliceBytesError::UnsupportedGgmlType(_)
                    | SliceBytesError::UnalignedRowElements(_)),
                ) => {
                    skip_why = Some(err.to_string());
                    break;
                }
                Err(SliceBytesError::ArithmeticOverflow) => {
                    return Err(PlaceError::ArithmeticOverflow);
                }
            }
        }
        if let Some(why) = skip_why {
            skipped.push((layer, why));
            continue;
        }
        let sources = [
            PartSource::new(parts[0].shard_index, parts[0].abs_offset, sizes[0]),
            PartSource::new(parts[1].shard_index, parts[1].abs_offset, sizes[1]),
            PartSource::new(parts[2].shard_index, parts[2].abs_offset, sizes[2]),
        ];
        out.insert(
            layer,
            RoutedLayer::new(layer, types, sizes, sources, n_expert)?,
        );
    }
    Ok(GgufLayersReport {
        layers: out,
        skipped,
    })
}

#[derive(Deserialize)]
struct K3xsSidecar {
    layers: Vec<K3xsSidecarLayer>,
}

#[derive(Deserialize)]
struct K3xsTypeField {
    #[serde(rename = "type")]
    ggml_type: u32,
}

#[derive(Deserialize)]
struct K3xsSidecarLayer {
    layer: u32,
    n_expert: u32,
    record_size: u64,
    base_offset: u64,
    gate_size: u64,
    up_size: u64,
    down_size: u64,
    gate: K3xsTypeField,
    up: K3xsTypeField,
    down: K3xsTypeField,
}

/// Extracts routed-expert layers from a K3XS `.json` sidecar string.
pub fn layers_from_k3xs_json(sidecar_json: &str) -> Result<BTreeMap<u32, RoutedLayer>, PlaceError> {
    let parsed: K3xsSidecar = serde_json::from_str(sidecar_json)
        .map_err(|err| PlaceError::InvalidModel(format!("invalid K3XS sidecar JSON: {err}")))?;
    let mut out = BTreeMap::new();
    for l in parsed.layers {
        let sizes = [l.gate_size, l.up_size, l.down_size];
        let sum = sizes[0]
            .checked_add(sizes[1])
            .and_then(|s| s.checked_add(sizes[2]))
            .ok_or(PlaceError::ArithmeticOverflow)?;
        if sum != l.record_size {
            return Err(PlaceError::InvalidModel(format!(
                "layer {}: part sizes do not add up to the record size",
                l.layer
            )));
        }
        let types = [l.gate.ggml_type, l.up.ggml_type, l.down.ggml_type];
        let b1 = l
            .base_offset
            .checked_add(sizes[0])
            .ok_or(PlaceError::ArithmeticOverflow)?;
        let b2 = b1
            .checked_add(sizes[1])
            .ok_or(PlaceError::ArithmeticOverflow)?;
        let sources = [
            PartSource::new(0, l.base_offset, l.record_size),
            PartSource::new(0, b1, l.record_size),
            PartSource::new(0, b2, l.record_size),
        ];
        out.insert(
            l.layer,
            RoutedLayer::new(l.layer, types, sizes, sources, l.n_expert)?,
        );
    }
    Ok(out)
}
