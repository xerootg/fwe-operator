//! Pure routed-expert placement primitives and `.set` file encoding.
//!
//! This crate is isolated from Kubernetes, network clients, and async runtimes so
//! placement arithmetic and set serialization stay deterministic and testable on slices.

use std::fmt::{self, Write as _};

use thiserror::Error;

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

/// Parses `<layer> <expert>\n` text into [`ExpertKey`] entries in file order.
///
/// Blank lines and `#`-prefixed comment lines are skipped; any other line must contain
/// exactly two base-10 `u32` integers separated by ASCII whitespace.
pub fn parse_set(input: &str) -> Result<Vec<ExpertKey>, PlaceError> {
    let mut keys = Vec::new();
    for (idx, raw_line) in input.lines().enumerate() {
        let line_number = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_ascii_whitespace();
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
        let layer = layer_str
            .parse::<u32>()
            .map_err(|err| PlaceError::InvalidSetLine {
                line_number,
                detail: format!("invalid layer `{layer_str}`: {err}"),
            })?;
        let expert = expert_str
            .parse::<u32>()
            .map_err(|err| PlaceError::InvalidSetLine {
                line_number,
                detail: format!("invalid expert `{expert_str}`: {err}"),
            })?;
        keys.push(ExpertKey::new(layer, expert));
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::{ExpertKey, PlaceError, format_set, parse_set};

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
    fn parse_set_skips_comments_and_rejects_bad_lines() {
        let ok = parse_set("# header\n\n0 1\n  4 255 \n");
        assert_eq!(ok, Ok(vec![ExpertKey::new(0, 1), ExpertKey::new(4, 255)]));

        let extra = parse_set("0 1\n2 3 4\n");
        assert_eq!(
            extra,
            Err(PlaceError::InvalidSetLine {
                line_number: 2,
                detail: "expected exactly two tokens `<layer> <expert>`".to_string(),
            })
        );

        let bad_num = parse_set("0 -1\n");
        assert!(matches!(
            bad_num,
            Err(PlaceError::InvalidSetLine { line_number: 1, .. })
        ));
    }
}
