//! Model families: the registry from `config.json` to a family, and (with `engine`) the graphs.

#[cfg(feature = "engine")]
pub(crate) mod activations;
#[cfg(feature = "engine")]
mod common;
#[cfg(feature = "engine")]
mod decoder;
#[cfg(feature = "engine")]
mod delta_blocks;
#[cfg(feature = "engine")]
pub mod dflash;
#[cfg(feature = "engine")]
mod gated_delta;
#[cfg(feature = "engine")]
mod moe;
#[cfg(feature = "engine")]
mod qwen3;
#[cfg(feature = "engine")]
mod qwen3_5;
pub mod registry;
#[cfg(feature = "engine")]
pub mod vision;

#[cfg(feature = "engine")]
#[doc(hidden)]
pub use common::{SCORE_BLOCK_BYTES, set_score_block_bytes};
pub use registry::{Family, FamilyConfig, SyntaxId};

#[cfg(feature = "engine")]
use crate::tensor;

#[cfg(feature = "engine")]
pub use decoder::Model;

pub(crate) fn invalid(key: &str, reason: impl Into<String>) -> LoadError {
    LoadError::InvalidConfig {
        key: key.to_string(),
        reason: reason.into(),
    }
}

/// Where a chunk's rows sit: row `r` is KV slot `at + r`. Without `runs` every row is text
/// at rotary position `at + r + delta`; with `runs` each run says how its rows rotate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pos<'a> {
    /// The KV slot of the first row.
    pub at: i32,
    /// Rotary position minus slot of text rows when `runs` is empty (images before shorten it).
    pub delta: i32,
    /// The chunk's rows in order, when any is an image row; empty for text-only chunks.
    pub runs: &'a [Run],
}

impl Pos<'static> {
    /// Text at slot `at`, rotary position `at`.
    pub fn at(at: i32) -> Self {
        Self {
            at,
            delta: 0,
            runs: &[],
        }
    }
}

/// Consecutive rows of a chunk with one rotation rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Run {
    /// `len` text rows; the first at rotary position `offset`.
    Text { len: i32, offset: i32 },
    /// `len` rows of an image whose merged grid is `width` wide; the run's first row is the
    /// image's token `first`, and every row of the image has temporal position `base`, height
    /// `base + k / width` and width `base + k % width` for its token `k`.
    Image {
        len: i32,
        first: i32,
        width: i32,
        base: i32,
    },
}

impl Run {
    /// Rows of the run.
    pub fn rows(&self) -> i32 {
        match *self {
            Run::Text { len, .. } | Run::Image { len, .. } => len,
        }
    }
}

/// The rows of `x` `[1, B, …]`, each a `[1, 1, …]` array.
#[cfg(feature = "engine")]
pub(crate) fn rows(x: &tensor::Array) -> tensor::Result<Vec<tensor::Array>> {
    let mut start = vec![0; x.shape().len()];
    let mut stop = x.shape();
    (0..x.dim(1))
        .map(|b| {
            (start[1], stop[1]) = (b, b + 1);
            tensor::slice(x, &start, &stop)
        })
        .collect()
}

/// Builds the graph of `family` from `config.json` (`text` is its text config) and the
/// checkpoint's weights, `part` of its layers only.
#[cfg(feature = "engine")]
pub fn build(
    family: &FamilyConfig,
    root: &serde_json::Value,
    text: &serde_json::Value,
    weights: crate::load::Weights,
    part: Part,
) -> Result<Model, LoadError> {
    let kinds = &family.layer_kinds;
    match family.family.name {
        name @ ("qwen3" | "qwen3_moe") => {
            qwen3::load(text, weights, part, kinds, name == "qwen3_moe")
        }
        // `qwen3_5` is the same graph with a dense MLP (no experts in its config).
        "qwen3_5_moe" | "qwen3_5" => qwen3_5::load(root, text, weights, part, kinds),
        other => Err(invalid(
            "model_type",
            format!("'{other}' is not a family this build runs"),
        )),
    }
}

/// The layers one engine runs: all of them, or a contiguous range on one Mac of a pool.
/// The part with the head also embeds the tokens and turns the last hidden state into logits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Part {
    pub first: usize,
    /// One past the last layer.
    pub end: usize,
    pub head: bool,
}

impl Part {
    pub fn whole(layers: usize) -> Self {
        Self {
            first: 0,
            end: layers,
            head: true,
        }
    }

    pub fn contains(&self, layer: usize) -> bool {
        (self.first..self.end).contains(&layer)
    }

    /// Whether the part reads tensor `name`: its own layers', and the others only with the head.
    pub fn keeps(&self, name: &str) -> bool {
        match layer_index(name) {
            Some(i) => self.contains(i),
            None => self.head,
        }
    }
}

/// The decoder layer a tensor belongs to (`….layers.<i>.…`), if any.
fn layer_index(name: &str) -> Option<usize> {
    let rest = &name[name.find(".layers.")? + ".layers.".len()..];
    rest.split('.').next()?.parse().ok()
}

/// Why a model cannot be loaded; all are refused before any weights are read.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum LoadError {
    #[error("{}", unsupported(model_type, text_model_type.as_deref(), None))]
    UnsupportedArchitecture {
        model_type: String,
        text_model_type: Option<String>,
    },
    #[error("invalid config.json: {key} {reason}")]
    InvalidConfig { key: String, reason: String },
}

impl LoadError {
    /// The message naming the model (`org/name` or a path), as the CLI prints it.
    pub fn report(&self, model: &str) -> String {
        match self {
            Self::UnsupportedArchitecture {
                model_type,
                text_model_type,
            } => unsupported(model_type, text_model_type.as_deref(), Some(model)),
            other => other.to_string(),
        }
    }
}

fn unsupported(model_type: &str, text_model_type: Option<&str>, model: Option<&str>) -> String {
    let arch = match text_model_type {
        Some(text) => format!("{model_type}+{text}"),
        None => model_type.to_string(),
    };
    let location = model
        .map(|model| format!(" in {model}"))
        .unwrap_or_default();
    format!(
        "unsupported architecture '{arch}'{location}\n  supported families: {}",
        registry::supported()
    )
}
