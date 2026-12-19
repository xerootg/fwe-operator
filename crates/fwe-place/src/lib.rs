//! Pure routed-expert placement primitives, `f53place` planner, and `.set` / `plan.json` encoding.
//!
//! This crate is isolated from Kubernetes, network clients, filesystem I/O, and async runtimes so
//! placement arithmetic and set serialization stay deterministic and testable on slices.

pub mod model;
pub mod planner;

use std::fmt::{self, Write as _};

use fwe_core::expert_bank::BankError;
use thiserror::Error;

pub use model::{
    GgufLayersReport, PartSource, RoutedLayer, ggml_expert_type_block, layers_from_gguf_shards,
    layers_from_k3xs_json, pad_to, slice_bytes,
};
pub use planner::{
    AssignedBox, CoverageSummary, DEFAULT_BANK_ALIGN_BYTES, F53Q_COMBOS, GIB, GroupKey, MIB,
    PlacementInput, PlacementPlan, PlanBoxSummary, PlanGroupSummary, PredictedBank, RemoteBoxSpec,
    RoutingRank, assign, bank_slots, coverage, group_layers, make_plan, overlap_tail, predict_bank,
    read_routing_csvs,
};

/// Errors returned by routed-expert placement parsing and planning.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PlaceError {
    /// A `.set` line could not be parsed as `<layer> <expert>`.
    #[error("invalid expert set entry on line {line_number}: {detail}")]
    InvalidSetLine {
        /// 1-based line number in the input text.
        line_number: usize,
        /// Reason the line was rejected.
        detail: String,
    },

    /// Malformed GGUF shard header or K3XS `.json` sidecar.
    #[error("invalid model metadata: {0}")]
    InvalidModel(String),

    /// Malformed routing histogram CSV.
    #[error("invalid routing CSV: {0}")]
    InvalidRoutingCsv(String),

    /// Invalid placement or remote box configuration.
    #[error("invalid placement configuration: {0}")]
    InvalidConfig(String),

    /// Integer overflow while computing sizes, offsets, or selection totals.
    #[error("arithmetic overflow during expert placement calculation")]
    ArithmeticOverflow,

    /// Bank slot geometry calculation failed in `fwe_core::expert_bank`.
    #[error("expert bank sizing error: {0}")]
    Bank(#[from] BankError),

    /// JSON serialization error when rendering `plan.json`.
    #[error("failed to serialize plan.json: {0}")]
    JsonSerialize(String),
}

/// Identifies one routed expert by `(layer, expert)` indices.
///
/// Ordering is lexicographic on `(layer, expert)`, matching `bank.set` output order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertKey {
    layer: u32,
    expert: u32,
}

impl ExpertKey {
    /// Constructs an expert coordinate for `layer` and `expert`.
    #[must_use]
    pub const fn new(layer: u32, expert: u32) -> Self {
        Self { layer, expert }
    }

    /// Zero-based transformer layer index.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Zero-based routed expert index within the layer.
    #[must_use]
    pub const fn expert(self) -> u32 {
        self.expert
    }
}

impl fmt::Display for ExpertKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.layer, self.expert)
    }
}

/// Formats an ordered slice of [`ExpertKey`] entries into `<layer> <expert>\n` text.
///
/// Preserves the caller's slice order because remote box `.set` files record keys in
/// assignment order (hottest first for `mlock` priority), whereas `bank.set` sorts first.
#[must_use]
pub fn format_set(keys: &[ExpertKey]) -> String {
    let mut out = String::with_capacity(keys.len().saturating_mul(8));
    for key in keys {
        let _ = writeln!(out, "{} {}", key.layer(), key.expert());
    }
    out
}

fn parse_ascii_u32(token: &str, field: &str, line_number: usize) -> Result<u32, PlaceError> {
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return Err(PlaceError::InvalidSetLine {
            line_number,
            detail: format!("invalid {field} `{token}`: expected unsigned base-10 digits"),
        });
    }
    token
        .parse::<u32>()
        .map_err(|err| PlaceError::InvalidSetLine {
            line_number,
            detail: format!("invalid {field} `{token}`: {err}"),
        })
}

/// Parses `<layer> <expert>\n` text into [`ExpertKey`] entries in file order.
///
/// ASCII-blank lines are skipped; every non-blank line must contain strictly two unsigned
/// base-10 `u32` integers separated by ASCII whitespace, matching the engine's remote-set
/// reader (`while (f >> a >> b)`).
pub fn parse_set(input: &str) -> Result<Vec<ExpertKey>, PlaceError> {
    let mut keys = Vec::new();
    for (idx, raw_line) in input.lines().enumerate() {
        let line_number = idx + 1;
        let mut parts = raw_line.split_ascii_whitespace();
        let Some(layer_str) = parts.next() else {
            continue;
        };
        let Some(expert_str) = parts.next() else {
            return Err(PlaceError::InvalidSetLine {
                line_number,
                detail: "expected `<layer> <expert>`, found one token".to_string(),
            });
        };
        if parts.next().is_some() {
            return Err(PlaceError::InvalidSetLine {
                line_number,
                detail: "expected exactly two tokens `<layer> <expert>`".to_string(),
            });
        }
        let layer = parse_ascii_u32(layer_str, "layer", line_number)?;
        let expert = parse_ascii_u32(expert_str, "expert", line_number)?;
        keys.push(ExpertKey::new(layer, expert));
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{
        DEFAULT_BANK_ALIGN_BYTES, ExpertKey, MIB, PartSource, PlaceError, PlacementInput,
        RemoteBoxSpec, RoutedLayer, RoutingRank, assign, bank_slots, format_set, group_layers,
        layers_from_gguf_shards, layers_from_k3xs_json, make_plan, parse_set, read_routing_csvs,
    };

    const SHARD_1: &[u8] = include_bytes!("../testdata/m-00001-of-00002.gguf");
    const SHARD_2: &[u8] = include_bytes!("../testdata/m-00002-of-00002.gguf");
    const K3XS_JSON: &str = include_str!("../testdata/m.k3xs.json");
    const UNSERVED_K3XS_JSON: &str = include_str!("../testdata/unserved.k3xs.json");
    const ROUTING_CSV: &str = include_str!("../testdata/r.csv");

    #[test]
    fn set_round_trip_preserves_caller_order() {
        let keys = [
            ExpertKey::new(12, 204),
            ExpertKey::new(3, 7),
            ExpertKey::new(12, 1),
        ];
        let rendered = format_set(&keys);
        assert_eq!(rendered, "12 204\n3 7\n12 1\n");
        let parsed = parse_set(&rendered);
        assert_eq!(parsed, Ok(keys.to_vec()));
    }

    #[test]
    fn parse_set_skips_ascii_blank_lines_and_rejects_invalid_syntax() {
        let ok = parse_set("\n   \t  \n0 1\n  4 255 \n");
        assert_eq!(ok, Ok(vec![ExpertKey::new(0, 1), ExpertKey::new(4, 255)]));

        for (bad, expected_line) in [
            ("# comment\n0 1\n", 1),
            ("\u{00A0}\n", 1),
            ("0\u{00A0}1\n", 1),
            ("\u{00A0}0 1\n", 1),
            ("+0 1\n", 1),
            ("0 -1\n", 1),
            ("0 1\n2 3 4\n", 2),
            ("0 1\n42\n", 2),
        ] {
            let res = parse_set(bad);
            assert!(
                matches!(
                    res,
                    Err(PlaceError::InvalidSetLine {
                        line_number,
                        ..
                    }) if line_number == expected_line
                ),
                "expected line {expected_line} error for {bad:?}, got {res:?}"
            );
        }
    }

    #[test]
    fn bank_slots_reproduce_78000_mib_ud_q2_k_xl_counts() -> Result<(), PlaceError> {
        let dummy_sources = [PartSource::new(0, 0, 0); 3];
        let mut layers = BTreeMap::new();
        for l in (3..=10).chain(13..=43) {
            layers.insert(
                l,
                RoutedLayer::new(
                    l,
                    [17, 17, 18],
                    [2_424_832, 2_424_832, 3_211_264],
                    dummy_sources,
                    288,
                )?,
            );
        }
        layers.insert(
            11,
            RoutedLayer::new(
                11,
                [18, 18, 23],
                [3_211_264, 3_211_264, 4_456_448],
                dummy_sources,
                288,
            )?,
        );
        for l in [12, 44] {
            layers.insert(
                l,
                RoutedLayer::new(
                    l,
                    [17, 17, 23],
                    [2_424_832, 2_424_832, 4_456_448],
                    dummy_sources,
                    288,
                )?,
            );
        }

        let groups = group_layers(&layers);
        let slots = bank_slots(&groups, 78_000 * MIB, DEFAULT_BANK_ALIGN_BYTES)?;
        assert_eq!(slots, vec![8912, 204, 421]);
        let mut sorted = slots;
        sorted.sort_unstable();
        assert_eq!(sorted, vec![204, 421, 8912]);
        Ok(())
    }

    #[test]
    fn three_boxes_gguf_plan_json_and_sets_are_byte_equal_to_python() -> Result<(), PlaceError> {
        let (layers, skipped) = layers_from_gguf_shards(&[SHARD_1, SHARD_2])?.into_parts();
        assert!(skipped.is_empty());
        let counts = read_routing_csvs(&[ROUTING_CSV], RoutingRank::Decode)?;
        let rec3 = layers[&3].record_bytes();
        let rec5 = layers[&5].record_bytes();
        let boxes = vec![
            RemoteBoxSpec::new("box-a", 3 * rec5, None)?,
            RemoteBoxSpec::new("box-b", 4 * rec3, None)?,
            RemoteBoxSpec::new("box-c", 6 * rec3, Some(vec![(17, 18)]))?,
        ];
        let input = PlacementInput::new(layers, counts, None, 4 * rec3 * 4, 4096, 0, boxes)?;
        let plan = make_plan(&input)?;

        assert_eq!(
            plan.to_plan_json()?,
            include_str!("../testdata/three_boxes_gguf/plan.json")
        );
        assert_eq!(
            plan.bank_set_text(),
            include_str!("../testdata/three_boxes_gguf/bank.set")
        );
        assert_eq!(
            plan.assigned_boxes()[0].set_text(),
            include_str!("../testdata/three_boxes_gguf/box-a.set")
        );
        assert_eq!(
            plan.assigned_boxes()[1].set_text(),
            include_str!("../testdata/three_boxes_gguf/box-b.set")
        );
        assert_eq!(
            plan.assigned_boxes()[2].set_text(),
            include_str!("../testdata/three_boxes_gguf/box-c.set")
        );
        assert_eq!(
            plan.box_idx_text("box-a")?,
            include_str!("../testdata/three_boxes_gguf/box-a.idx")
        );
        assert_eq!(
            plan.box_idx_text("box-b")?,
            include_str!("../testdata/three_boxes_gguf/box-b.idx")
        );
        assert_eq!(
            plan.box_idx_text("box-c")?,
            include_str!("../testdata/three_boxes_gguf/box-c.idx")
        );
        Ok(())
    }

    #[test]
    fn k3xs_and_gguf_produce_identical_byte_equal_plan_json_and_indices() -> Result<(), PlaceError>
    {
        let (gguf_layers, _) = layers_from_gguf_shards(&[SHARD_1, SHARD_2])?.into_parts();
        let k3xs_layers = layers_from_k3xs_json(K3XS_JSON)?;
        let counts = read_routing_csvs(&[ROUTING_CSV], RoutingRank::Decode)?;
        let rec3 = gguf_layers[&3].record_bytes();

        for layers in [gguf_layers, k3xs_layers] {
            let boxes = vec![
                RemoteBoxSpec::new("a", 5 * rec3, None)?,
                RemoteBoxSpec::new("b", 5 * rec3, None)?,
            ];
            let input =
                PlacementInput::new(layers, counts.clone(), None, 3 * rec3 * 4, 4096, 0, boxes)?;
            let plan = make_plan(&input)?;
            assert_eq!(
                plan.to_plan_json()?,
                include_str!("../testdata/two_boxes/plan.json")
            );
            assert_eq!(
                plan.bank_set_text(),
                include_str!("../testdata/two_boxes/bank.set")
            );
            assert_eq!(
                plan.assigned_boxes()[0].set_text(),
                include_str!("../testdata/two_boxes/a.set")
            );
            assert_eq!(
                plan.assigned_boxes()[1].set_text(),
                include_str!("../testdata/two_boxes/b.set")
            );
            assert_eq!(
                plan.box_idx_text("a")?,
                include_str!("../testdata/two_boxes/a.idx")
            );
            assert_eq!(
                plan.box_idx_text("b")?,
                include_str!("../testdata/two_boxes/b.idx")
            );
        }
        Ok(())
    }

    #[test]
    fn overlap_tail_plan_json_is_byte_equal_to_python() -> Result<(), PlaceError> {
        let (layers, _) = layers_from_gguf_shards(&[SHARD_1, SHARD_2])?.into_parts();
        let counts = read_routing_csvs(&[ROUTING_CSV], RoutingRank::Decode)?;
        let rec3 = layers[&3].record_bytes();
        let boxes = vec![RemoteBoxSpec::new("a", 100 * rec3, None)?];
        let input = PlacementInput::new(layers, counts, None, 6 * rec3 * 4, 4096, 6 * rec3, boxes)?;
        let plan = make_plan(&input)?;

        assert_eq!(
            plan.to_plan_json()?,
            include_str!("../testdata/overlap_tail/plan.json")
        );
        assert_eq!(
            plan.assigned_boxes()[0].set_text(),
            include_str!("../testdata/overlap_tail/a.set")
        );
        assert_eq!(
            plan.box_idx_text("a")?,
            include_str!("../testdata/overlap_tail/a.idx")
        );
        Ok(())
    }

    #[test]
    fn layer_subset_and_decode_plus_prompt_plan_json_is_byte_equal_to_python()
    -> Result<(), PlaceError> {
        let (layers, _) = layers_from_gguf_shards(&[SHARD_1, SHARD_2])?.into_parts();
        let counts = read_routing_csvs(&[ROUTING_CSV], RoutingRank::DecodeAndPrompt)?;
        let rec3 = layers[&3].record_bytes();
        let only: BTreeSet<u32> = [3, 4].into_iter().collect();
        let boxes = vec![RemoteBoxSpec::new("a", 1 << 30, None)?];
        let input = PlacementInput::new(layers, counts, Some(&only), 4 * rec3 * 4, 4096, 0, boxes)?;
        let plan = make_plan(&input)?;

        assert_eq!(
            plan.to_plan_json()?,
            include_str!("../testdata/subset_decode_plus_prompt/plan.json")
        );
        assert_eq!(
            plan.assigned_boxes()[0].set_text(),
            include_str!("../testdata/subset_decode_plus_prompt/a.set")
        );
        Ok(())
    }

    #[test]
    fn unserved_combo_and_gate_up_mismatch_plan_json_is_byte_equal_to_python()
    -> Result<(), PlaceError> {
        let layers = layers_from_k3xs_json(UNSERVED_K3XS_JSON)?;
        assert!(layers[&3].unplaceable_reason().is_none());
        assert!(layers[&4].unplaceable_reason().is_some());
        let counts = read_routing_csvs(&[ROUTING_CSV], RoutingRank::Decode)?;
        let boxes = vec![RemoteBoxSpec::new(
            "box-a",
            MIB,
            Some(vec![(10, 10), (17, 18)]),
        )?];
        let input = PlacementInput::new(layers, counts, None, 0, 4096, 0, boxes)?;
        let plan = make_plan(&input)?;

        assert_eq!(
            plan.to_plan_json()?,
            include_str!("../testdata/unserved_and_mismatch/plan.json")
        );
        assert_eq!(plan.box_summaries()[0].1.unserved_combos(), &[[10, 10]]);
        Ok(())
    }

    #[test]
    fn load_follows_budget_and_invalid_box_configs_are_rejected() -> Result<(), PlaceError> {
        let dummy = [PartSource::new(0, 0, 10); 3];
        let mut layers = BTreeMap::new();
        layers.insert(
            3,
            RoutedLayer::new(3, [17, 17, 18], [10, 10, 10], dummy, 2000)?,
        );
        let mut counts = BTreeMap::new();
        for x in 0..2000_u32 {
            counts.insert(ExpertKey::new(3, x), 100 + u64::from((x * 73) % 100));
        }
        let boxes = vec![
            RemoteBoxSpec::new("big", 30_000, None)?,
            RemoteBoxSpec::new("small", 10_000, None)?,
        ];
        let assigned = assign(&layers, &counts, &BTreeSet::new(), &boxes, &[]);
        assert_eq!(assigned[0].keys().len() + assigned[1].keys().len(), 1333);
        #[allow(clippy::cast_precision_loss)]
        let ratio = assigned[0].pass_loads()[0] as f64 / assigned[1].pass_loads()[0] as f64;
        assert!(
            (ratio - 3.0).abs() <= 0.15,
            "load ratio {ratio} deviated from 3.0"
        );

        assert!(RemoteBoxSpec::new("bank", 1024, None).is_err());
        assert!(RemoteBoxSpec::new("plan", 1024, None).is_err());
        assert!(RemoteBoxSpec::new("bad/name", 1024, None).is_err());
        assert!(RemoteBoxSpec::new("", 1024, None).is_err());

        let dup = vec![
            RemoteBoxSpec::new("a", 1024, None)?,
            RemoteBoxSpec::new("a", 1024, None)?,
        ];
        assert!(PlacementInput::new(layers, counts, None, 0, 4096, 0, dup).is_err());
        Ok(())
    }

    #[test]
    fn gguf_reader_reports_unsized_layers_and_computes_expert_spans() -> Result<(), PlaceError> {
        let report = layers_from_gguf_shards(&[SHARD_1, SHARD_2])?;
        assert!(report.skipped().is_empty());
        let lay3 = &report.layers()[&3];
        let spans = lay3.expert_spans(5)?;
        assert_eq!(spans[0].2 + spans[1].2 + spans[2].2, lay3.record_bytes());
        assert!(lay3.expert_spans(6).is_err());

        // Synthetic GGUF v3 with one layer of unknown ggml type 99: skipped, not fatal.
        let mut odd = Vec::new();
        odd.extend_from_slice(b"GGUF");
        odd.extend_from_slice(&3_u32.to_le_bytes());
        odd.extend_from_slice(&3_u64.to_le_bytes());
        odd.extend_from_slice(&0_u64.to_le_bytes());
        for part in ["gate", "up", "down"] {
            let name = format!("blk.9.ffn_{part}_exps.weight");
            odd.extend_from_slice(&(name.len() as u64).to_le_bytes());
            odd.extend_from_slice(name.as_bytes());
            odd.extend_from_slice(&3_u32.to_le_bytes());
            for d in [512_u64, 3, 6] {
                odd.extend_from_slice(&d.to_le_bytes());
            }
            odd.extend_from_slice(&99_u32.to_le_bytes());
            odd.extend_from_slice(&0_u64.to_le_bytes());
        }
        let odd_report = layers_from_gguf_shards(&[&odd])?;
        assert!(odd_report.layers().is_empty());
        assert_eq!(odd_report.skipped().len(), 1);
        assert_eq!(odd_report.skipped()[0].0, 9);
        assert!(odd_report.skipped()[0].1.contains("ggml type 99"));
        Ok(())
    }
}
