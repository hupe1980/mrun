//! `qwen3_5_moe` (Qwen3.5/3.6 MoE, e.g. Qwen3.6-35B-A3B) and `qwen3_5` (dense, e.g.
//! Qwen3.5-9B): a port of mlx-lm 0.32.0 `mlx_lm/models/qwen3_5_moe.py` → `qwen3_5.py` (text
//! model only).
//!
//! A hybrid decoder: every `full_attention_interval`-th layer is gated full attention (q/gate
//! split, q/k RMSNorm, partial RoPE, `o_proj(attn · σ(gate))`); the others are Gated DeltaNet
//! layers ([`super::gated_delta`]). Every layer's MLP is the sparse MoE with a sigmoid-gated
//! shared expert (a dense MLP when the config has no experts, as in `qwen3_5`). The vision tower
//! and multi-token-prediction weights are dropped. Every size the graph needs is read from the
//! config or refused by name.

use serde_json::Value;

use super::common::{self, AttentionConfig, int};
use super::decoder::{Model, Plan};
use super::gated_delta::DeltaConfig;
use super::moe::{FfnConfig, MoeConfig};
use super::{LoadError, Part, invalid};
use crate::engine::LayerKind;
use crate::load::{Quantization, Weights};
use crate::tensor::{self, Array};

/// mlx-lm `Model.sanitize` + `TextModel.sanitize` (+ the MoE variant's fused-expert split), so
/// names match `language_model.model.…` whether the checkpoint is a converted MLX one or a
/// Hugging Face one.
fn sanitize(weights: &mut Weights, layers: usize) -> Result<(), LoadError> {
    weights.rename(|name| {
        if name.starts_with("vision_tower") || name.starts_with("model.visual") {
            None
        } else if let Some(rest) = name.strip_prefix("model.language_model") {
            Some(format!("language_model.model{rest}"))
        } else if name.starts_with("language_model.") {
            Some(name.to_string())
        } else {
            Some(format!("language_model.{name}"))
        }
    });
    for l in 0..layers {
        let prefix = format!("language_model.model.layers.{l}.mlp");
        let Some(gate_up) = weights.take_opt(&format!("{prefix}.experts.gate_up_proj")) else {
            continue;
        };
        let halves = tensor::split(&gate_up, 2, -2)
            .map_err(|e| invalid("weights", format!("{prefix}.experts.gate_up_proj: {e}")))?;
        let [gate, up]: [Array; 2] = halves
            .try_into()
            .map_err(|_| invalid("weights", "gate_up_proj does not split in two"))?;
        weights.insert(format!("{prefix}.switch_mlp.gate_proj.weight"), gate);
        weights.insert(format!("{prefix}.switch_mlp.up_proj.weight"), up);
        let down = weights.take(&format!("{prefix}.experts.down_proj"))?;
        weights.insert(format!("{prefix}.switch_mlp.down_proj.weight"), down);
    }
    // Hugging Face checkpoints keep the conv kernel as [C, 1, K] and store the decoder norms as
    // offsets from 1 (`(1 + w) · x`); converted MLX checkpoints already hold [C, K, 1] and w.
    let is_conv =
        |name: &str, t: &Array| name.contains("conv1d.weight") && t.shape().last() != Some(&1);
    let unsanitized = weights.any(is_conv);
    weights.map(is_conv, |t| tensor::transpose(t, &[0, 2, 1]))?;
    if unsanitized {
        const NORMS: [&str; 5] = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ];
        weights.map(
            |name, t| t.shape().len() == 1 && NORMS.iter().any(|s| name.ends_with(s)),
            |t| tensor::add(t, &tensor::scalar(1.0, t.dtype())?),
        )?;
    }
    Ok(())
}

/// Loads `part` of the model; `config` is the text config (`text_config`, or the root of an
/// unwrapped config).
pub fn load(
    root: &Value,
    config: &Value,
    mut weights: Weights,
    part: Part,
    kinds: &[LayerKind],
) -> Result<Model, LoadError> {
    let hidden = int(config, "hidden_size")?;
    let heads = int(config, "num_attention_heads")?;
    let eps = config["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
    let head_dim = match config.get("head_dim") {
        None | Some(Value::Null) => hidden / heads.max(1),
        Some(_) => int(config, "head_dim")?,
    };
    // mlx-lm `TextModelArgs.__post_init__`: RoPE settings come from `rope_parameters`
    // (absent: its default, theta 1e5 and a quarter of each head rotated) unless that is
    // null or empty, then from the top-level fields.
    let rope = match config.get("rope_parameters") {
        None => Some(&Value::Null),
        Some(r) if r.as_object().is_some_and(|o| !o.is_empty()) => Some(r),
        Some(_) => None,
    };
    let field = |key: &str, default: f64| match rope {
        Some(r) => r[key].as_f64().unwrap_or(default),
        None => config[key].as_f64().unwrap_or(default),
    };
    let (partial, theta) = (
        field("partial_rotary_factor", 0.25),
        field("rope_theta", 1e5),
    );
    let scaling = match rope {
        Some(r) => r,
        None => &config["rope_scaling"],
    };
    let attention = AttentionConfig {
        hidden,
        heads,
        kv_heads: int(config, "num_key_value_heads")?,
        head_dim,
        rope_dims: (f64::from(head_dim) * partial) as i32,
        rope_theta: theta as f32,
        rope_scale: common::rope_scale(Some(scaling))?,
        eps,
        gated: true,
        mrope: rope
            .and_then(|r| r["mrope_section"].as_array())
            .filter(|s| s.len() == 3)
            .map(|s| {
                let n = |i: usize| s[i].as_i64().unwrap_or(0) as i32;
                [n(0), n(1), n(2)]
            }),
    };
    let delta = DeltaConfig {
        k_heads: int(config, "linear_num_key_heads")?,
        v_heads: int(config, "linear_num_value_heads")?,
        k_dim: int(config, "linear_key_head_dim")?,
        v_dim: int(config, "linear_value_head_dim")?,
        kernel: int(config, "linear_conv_kernel_dim")?,
        eps,
    };
    if delta.v_heads % delta.k_heads != 0 || delta.kernel < 2 {
        return Err(invalid(
            "linear_num_value_heads",
            "must be a multiple of linear_num_key_heads (and the conv kernel at least 2)",
        ));
    }
    // No experts (`qwen3_5`): a dense MLP of `intermediate_size`.
    let ffn = if config["num_experts"].as_i64().unwrap_or(0) == 0 {
        FfnConfig::Dense(int(config, "intermediate_size")?)
    } else {
        FfnConfig::Moe(MoeConfig::from_config(
            config,
            config["norm_topk_prob"].as_bool().unwrap_or(true),
            Some(int(config, "shared_expert_intermediate_size")?),
        )?)
    };
    sanitize(&mut weights, kinds.len())?;
    let plan = Plan {
        // Per-path quantization lives at the root of a wrapped config.
        quant: Quantization::from_config(root)?,
        attention,
        kinds,
        delta: Some(delta),
        ffn: vec![ffn; kinds.len()],
        root: "language_model.model",
        lm_head: "language_model.lm_head",
        tied: config["tie_word_embeddings"].as_bool().unwrap_or(false),
    };
    Model::load(plan, weights, part)
}
