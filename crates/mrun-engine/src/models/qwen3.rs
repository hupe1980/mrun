//! `qwen3` (dense, e.g. Qwen3-8B) and `qwen3_moe` (e.g. Qwen3-Coder-30B-A3B): ports of mlx-lm
//! 0.32.0 `mlx_lm/models/qwen3.py` and `qwen3_moe.py`.
//!
//! Every layer attends (GQA with per-head q/k RMSNorm and RoPE). The MoE has a sparse block in
//! place of the MLP on every `decoder_sparse_step`-th layer not listed in `mlp_only_layers`.
//! mlx-community conversions quantize the router (`mlp.gate`) to 8 bits; the per-layer settings
//! come from the config or the packed shapes (`Quantization::resolve`).

use serde_json::Value;

use super::common::{self, AttentionConfig, int, num};
use super::decoder::{Model, Plan};
use super::moe::{FfnConfig, MoeConfig};
use super::{LoadError, Part, invalid};
use crate::engine::LayerKind;
use crate::load::{Quantization, Weights};
use crate::tensor::{self, Array};

/// Attention settings of the Qwen3 dense and MoE configs: `rope_parameters` (transformers ≥ 5)
/// or top-level `rope_theta`/`rope_scaling`. mlx-lm requires a theta and ignores any scaling
/// (plain `nn.RoPE`), so a scaling other than `default` is refused rather than silently dropped.
fn attention_config(config: &Value) -> Result<AttentionConfig, LoadError> {
    let heads = int(config, "num_attention_heads")?;
    let hidden = int(config, "hidden_size")?;
    let head_dim = config["head_dim"]
        .as_i64()
        .map_or(hidden / heads.max(1), |d| d as i32);
    let rope = config.get("rope_parameters").filter(|r| r.is_object());
    let rope_theta = rope
        .and_then(|r| r["rope_theta"].as_f64())
        .or_else(|| config["rope_theta"].as_f64())
        .ok_or_else(|| invalid("rope_theta", "is missing"))? as f32;
    if common::rope_scale(rope.or(config.get("rope_scaling")))? != 1.0 {
        return Err(invalid(
            "rope_scaling",
            "only the default RoPE is supported",
        ));
    }
    Ok(AttentionConfig {
        hidden,
        heads,
        kv_heads: int(config, "num_key_value_heads")?,
        head_dim,
        rope_dims: head_dim,
        rope_theta,
        rope_scale: 1.0,
        eps: num(config, "rms_norm_eps")? as f32,
        gated: false,
        mrope: None,
    })
}

/// mlx-lm `sanitize`: unquantized Hugging Face checkpoints store each expert separately; stack
/// them into `switch_mlp.{gate,up,down}_proj` `[E, out, in]`.
fn stack_experts(weights: &mut Weights, layers: usize, experts: i32) -> Result<(), LoadError> {
    for l in 0..layers {
        let prefix = format!("model.layers.{l}.mlp");
        if !weights.contains(&format!("{prefix}.experts.0.up_proj.weight")) {
            continue;
        }
        for name in ["up_proj", "down_proj", "gate_proj"] {
            let parts = (0..experts)
                .map(|e| weights.take(&format!("{prefix}.experts.{e}.{name}.weight")))
                .collect::<Result<Vec<_>, _>>()?;
            let refs: Vec<&Array> = parts.iter().collect();
            let stacked = tensor::stack(&refs, 0)
                .map_err(|e| invalid("weights", format!("{prefix}.experts: {e}")))?;
            weights.insert(format!("{prefix}.switch_mlp.{name}.weight"), stacked);
        }
    }
    Ok(())
}

/// Loads `part` of either family; `moe` says which.
pub fn load(
    config: &Value,
    mut weights: Weights,
    part: Part,
    kinds: &[LayerKind],
    moe: bool,
) -> Result<Model, LoadError> {
    let dense = || int(config, "intermediate_size").map(FfnConfig::Dense);
    let ffn = if moe {
        let norm = config["norm_topk_prob"]
            .as_bool()
            .ok_or_else(|| invalid("norm_topk_prob", "is missing"))?;
        let moe = MoeConfig::from_config(config, norm, None)?;
        stack_experts(&mut weights, kinds.len(), moe.experts)?;
        let step = config["decoder_sparse_step"].as_u64().unwrap_or(1).max(1);
        let mlp_only = config["mlp_only_layers"].as_array();
        let sparse = |i: u64| {
            (i + 1).is_multiple_of(step)
                && !mlp_only.is_some_and(|l| l.iter().any(|v| v.as_u64() == Some(i)))
        };
        (0..kinds.len() as u64)
            .map(|i| match sparse(i) {
                true => Ok(FfnConfig::Moe(moe)),
                false => dense(),
            })
            .collect::<Result<_, _>>()?
    } else {
        vec![dense()?; kinds.len()]
    };
    let plan = Plan {
        quant: Quantization::from_config(config)?,
        attention: attention_config(config)?,
        kinds,
        delta: None,
        ffn,
        root: "model",
        lm_head: "lm_head",
        tied: config["tie_word_embeddings"].as_bool().unwrap_or(false),
    };
    Model::load(plan, weights, part)
}
