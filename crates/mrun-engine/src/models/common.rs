//! Blocks the Qwen families share: config access, GQA attention with per-head q/k RMSNorm and
//! RoPE (optionally partial and output-gated, as in Qwen3-Next/Qwen3.5), the SwiGLU MLP, and the
//! embedding plus output head.

use serde_json::Value;

use super::activations;
use super::{LoadError, Pos, Run};
use crate::load::{Embedding, Linear, Quantization, RmsNorm, Weights, invalid};
use crate::state::LayerKv;
use crate::tensor::{self, Array, Dtype, fast};

/// A required number from a config object.
pub fn num(config: &Value, key: &str) -> Result<f64, LoadError> {
    config[key]
        .as_f64()
        .ok_or_else(|| invalid(key, "is missing or not a number"))
}

/// A required size or count from a config object: at least 1, at most 2²⁰.
pub fn int(config: &Value, key: &str) -> Result<i32, LoadError> {
    match config[key].as_i64() {
        Some(n @ 1..=0x10_0000) => Ok(n as i32),
        Some(n) => Err(invalid(key, format!("{n} is not in 1..=1048576"))),
        None => Err(invalid(key, "is missing or not an integer")),
    }
}

/// `factors` multiplied, refused under `key` when nuvec's `i32` shapes cannot hold it.
pub fn product(key: &str, factors: &[i32]) -> Result<i32, LoadError> {
    factors
        .iter()
        .try_fold(1i32, |n, &f| n.checked_mul(f))
        .ok_or_else(|| invalid(key, format!("{factors:?} is too large")))
}

/// RoPE scale of a `rope_scaling`/`rope_parameters` object as mlx-lm `initialize_rope` reads it:
/// `default` → 1, `linear` → 1 / factor; other types are not supported by these families.
pub fn rope_scale(scaling: Option<&Value>) -> Result<f32, LoadError> {
    let Some(scaling) = scaling.filter(|s| s.is_object()) else {
        return Ok(1.0);
    };
    let kind = scaling["type"]
        .as_str()
        .or_else(|| scaling["rope_type"].as_str())
        .unwrap_or("default");
    match kind {
        "default" => Ok(1.0),
        "linear" => Ok(1.0 / num(scaling, "factor")? as f32),
        other => Err(invalid(
            "rope_scaling",
            format!("type {other} is not supported"),
        )),
    }
}

/// Attention shape and RoPE settings.
#[derive(Clone, Copy, Debug)]
pub struct AttentionConfig {
    pub hidden: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    /// Leading features of each head that RoPE rotates (`head_dim` unless partial).
    pub rope_dims: i32,
    pub rope_theta: f32,
    pub rope_scale: f32,
    pub eps: f32,
    /// `q_proj` also emits a per-feature output gate (Qwen3-Next `Qwen3NextAttention`).
    pub gated: bool,
    /// Interleaved M-RoPE sections (t, h, w) of image rows; `None` for text-only families.
    pub mrope: Option<[i32; 3]>,
}

/// The axis (0 = t, 1 = h, 2 = w) each rotary frequency of an image row takes its position
/// from: Qwen3-VL's interleaved layout, `[t, h, w, t, h, w, …]` within the h and w sections.
pub fn mrope_axes(sections: [i32; 3], freqs: usize) -> Vec<usize> {
    (0..freqs)
        .map(|j| {
            let j32 = j as i32;
            if j % 3 == 1 && j32 < sections[1] * 3 {
                1
            } else if j % 3 == 2 && j32 < sections[2] * 3 {
                2
            } else {
                0
            }
        })
        .collect()
}

#[derive(Debug)]
pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    cfg: AttentionConfig,
    scale: f32,
}

/// The score buffer of a chunk's attention may hold at most this many bytes:
/// nuvec takes its tiled kernel instead of materialising larger scores. At 16 heads, 2,048
/// queries and 8,192 keys in bf16 it is exactly reached.
pub const SCORE_BLOCK_BYTES: u64 = 512 << 20;

thread_local! {
    static SCORE_LIMIT: std::cell::Cell<u64> = const { std::cell::Cell::new(SCORE_BLOCK_BYTES) };
}

/// Overrides [`SCORE_BLOCK_BYTES`] on this thread (tests force small blocks).
#[doc(hidden)]
pub fn set_score_block_bytes(bytes: u64) {
    SCORE_LIMIT.with(|limit| limit.set(bytes));
}

impl Attention {
    pub fn load(
        weights: &mut Weights,
        prefix: &str,
        quant: &Quantization,
        cfg: AttentionConfig,
    ) -> Result<Self, LoadError> {
        let p = |name: &str| format!("{prefix}.{name}");
        let (hidden, inner) = (cfg.hidden, cfg.heads * cfg.head_dim);
        Ok(Self {
            q_proj: Linear::load(weights, &p("q_proj"), quant, hidden)?,
            k_proj: Linear::load(weights, &p("k_proj"), quant, hidden)?,
            v_proj: Linear::load(weights, &p("v_proj"), quant, hidden)?,
            o_proj: Linear::load(weights, &p("o_proj"), quant, inner)?,
            q_norm: RmsNorm::load(weights, &p("q_norm"), cfg.eps)?,
            k_norm: RmsNorm::load(weights, &p("k_norm"), cfg.eps)?,
            cfg,
            scale: (cfg.head_dim as f32).powf(-0.5),
        })
    }

    /// Attention over `x` `[1, L, hidden]` at `pos`, writing K/V to `kv`.
    pub fn forward(&self, x: &Array, kv: &mut LayerKv, pos: Pos<'_>) -> tensor::Result<Array> {
        let projected = self.project(x)?;
        let o = self.core(&projected, kv, pos)?;
        self.o_proj.forward(&o)
    }

    /// One decode step of several lanes: row `b` of `x` `[1, B, hidden]` attends over
    /// `kvs[b]` at `positions[b]`. The projections run on every row at once, the attention per
    /// lane.
    pub fn forward_lanes(
        &self,
        x: &Array,
        kvs: &mut [&mut LayerKv],
        positions: &[Pos<'_>],
    ) -> tensor::Result<Array> {
        let [q, k, v] = self.project(x)?;
        let (q, k, v) = (super::rows(&q)?, super::rows(&k)?, super::rows(&v)?);
        let mut rows = Vec::with_capacity(kvs.len());
        for (b, kv) in kvs.iter_mut().enumerate() {
            let row = [q[b].clone(), k[b].clone(), v[b].clone()];
            rows.push(self.core(&row, kv, positions[b])?);
        }
        self.o_proj
            .forward(&tensor::concatenate(&rows.iter().collect::<Vec<_>>(), 1)?)
    }

    /// The q, k and v projections of `x` `[1, L, hidden]` (q with its gate when gated).
    fn project(&self, x: &Array) -> tensor::Result<[Array; 3]> {
        Ok([
            self.q_proj.forward(x)?,
            self.k_proj.forward(x)?,
            self.v_proj.forward(x)?,
        ])
    }

    /// Attention of projected `[q, k, v]` `[1, L, ·]` at `offset`: norms, RoPE, the K/V
    /// update, the attention and the output gate; `[1, L, heads · head_dim]` before `o_proj`.
    fn core(
        &self,
        [q, k, v]: &[Array; 3],
        kv: &mut LayerKv,
        pos: Pos<'_>,
    ) -> tensor::Result<Array> {
        let c = &self.cfg;
        let len = q.dim(1);
        let heads = |y: &Array, n: i32| tensor::reshape(y, &[1, len, n, -1]);
        let to_bhld = |y: &Array| tensor::transpose(y, &[0, 2, 1, 3]);
        let (queries, gate) = if c.gated {
            // [1, L, H, 2·D] split into the queries and the output gate, per head.
            let mut parts = tensor::split(&heads(q, c.heads)?, 2, -1)?;
            let gate = parts.pop().expect("two parts");
            let queries = parts.pop().expect("two parts");
            (queries, Some(tensor::reshape(&gate, &[1, len, -1])?))
        } else {
            (heads(q, c.heads)?, None)
        };
        let q = to_bhld(&self.q_norm.forward(&queries)?)?;
        let k = to_bhld(&self.k_norm.forward(&heads(k, c.kv_heads)?)?)?;
        let v = to_bhld(&heads(v, c.kv_heads)?)?;
        let (q, k) = (self.rope(&q, pos)?, self.rope(&k, pos)?);
        let (keys, values) = kv.update(&k, &v, pos.at)?;
        let mask = if len > 1 {
            fast::Mask::Causal
        } else {
            fast::Mask::None
        };
        let o = if by_products(c.head_dim, len as u32) {
            attention_by_products(&q, &keys, &values, self.scale)?
        } else {
            let limit = SCORE_LIMIT.with(std::cell::Cell::get);
            fast::scaled_dot_product_attention(&q, &keys, &values, self.scale, mask, limit)?
        };
        let o = tensor::reshape(&to_bhld(&o)?, &[1, len, -1])?;
        match gate {
            Some(gate) => tensor::multiply(&o, &tensor::sigmoid(&gate)?),
            None => Ok(o),
        }
    }

    /// RoPE of `y` `[1, H, L, D]` at `pos`: text rows with the fused kernel (bit for bit the
    /// text-only path, since it is elementwise per position), image rows with M-RoPE.
    fn rope(&self, y: &Array, pos: Pos<'_>) -> tensor::Result<Array> {
        let c = &self.cfg;
        let text = |y: &Array, offset: i32| {
            fast::rope(
                y,
                c.rope_dims,
                false,
                Some(c.rope_theta),
                c.rope_scale,
                offset,
                None,
            )
        };
        if pos.runs.is_empty() {
            return text(y, pos.at + pos.delta);
        }
        let shape = y.shape();
        let mut parts = Vec::with_capacity(pos.runs.len());
        let mut row = 0;
        for run in pos.runs {
            let n = run.rows();
            let piece =
                tensor::slice(y, &[0, 0, row, 0], &[shape[0], shape[1], row + n, shape[3]])?;
            parts.push(match *run {
                Run::Text { offset, .. } => text(&piece, offset)?,
                Run::Image {
                    first, width, base, ..
                } => self.mrope(&piece, first, width, base)?,
            });
            row += n;
        }
        tensor::concatenate(&parts.iter().collect::<Vec<_>>(), 2)
    }

    /// Interleaved M-RoPE of image rows `y` `[1, H, n, D]`: the image's token `k`
    /// (`first + row`) sits at (t, h, w) = (base, base + k / width, base + k % width); each
    /// frequency takes its axis from [`mrope_axes`]; halves rotated as `fast::rope` does.
    fn mrope(&self, y: &Array, first: i32, width: i32, base: i32) -> tensor::Result<Array> {
        let c = &self.cfg;
        let sections = c.mrope.unwrap_or([c.rope_dims / 2, 0, 0]);
        let half = (c.rope_dims / 2) as usize;
        let axes = mrope_axes(sections, half);
        let n = y.dim(2);
        let mut cos = Vec::with_capacity(n as usize * half);
        let mut sin = Vec::with_capacity(n as usize * half);
        for row in 0..n {
            let k = first + row;
            let at = [base, base + k / width.max(1), base + k % width.max(1)];
            for (j, &axis) in axes.iter().enumerate() {
                let inv = (c.rope_theta as f64).powf(-2.0 * j as f64 / c.rope_dims as f64);
                let angle = (f64::from(at[axis]) * f64::from(c.rope_scale) * inv) as f32;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let shape = [1, 1, n, half as i32];
        let (cos, sin) = (
            Array::try_from_f32(&cos, &shape)?,
            Array::try_from_f32(&sin, &shape)?,
        );
        let dtype = y.dtype();
        let d = y.dim(3);
        let h = y.dim(1);
        let part = |from: i32, to: i32| tensor::slice(y, &[0, 0, 0, from], &[1, h, n, to]);
        let x1 = tensor::astype(&part(0, half as i32)?, Dtype::Float32)?;
        let x2 = tensor::astype(&part(half as i32, c.rope_dims)?, Dtype::Float32)?;
        let o1 = tensor::subtract(&tensor::multiply(&x1, &cos)?, &tensor::multiply(&x2, &sin)?)?;
        let o2 = tensor::add(&tensor::multiply(&x2, &cos)?, &tensor::multiply(&x1, &sin)?)?;
        let mut out = vec![tensor::astype(&o1, dtype)?, tensor::astype(&o2, dtype)?];
        if c.rope_dims < d {
            out.push(part(c.rope_dims, d)?);
        }
        tensor::concatenate(&out.iter().collect::<Vec<_>>(), 3)
    }

    /// Activation bytes of one chunk of `len` tokens at `depth` (f32 at worst): projections, and
    /// the attention's scratch as nuvec plans it for the kernel it will run.
    pub fn chunk_scratch(&self, len: u32, depth: u32) -> u64 {
        let c = &self.cfg;
        let q_width = c.heads * c.head_dim * if c.gated { 2 } else { 1 };
        let qkv = (q_width + 2 * c.kv_heads * c.head_dim + c.heads * c.head_dim) as u64;
        let keys = depth + len;
        let planned = fast::attention_scratch_bytes(
            [1, c.heads, len as i32, c.head_dim],
            [1, c.kv_heads, keys as i32, c.head_dim],
            tensor::Dtype::Bfloat16,
            if len > 1 {
                fast::Mask::Causal
            } else {
                fast::Mask::None
            },
            SCORE_LIMIT.with(std::cell::Cell::get),
        );
        let mut scores = planned.unwrap_or(0);
        if by_products(c.head_dim, len) {
            // Keys and values made whole, the keys in f32, both again for a row that sees fewer of
            // them, and scores and weights.
            let rows = u64::from(len) * c.heads as u64 * 8;
            let size = padded(keys as i32) as u64;
            scores += size * ((c.kv_heads * c.head_dim) as u64 * 14 + rows);
        }
        u64::from(len) * 2 * qkv * 4 + scores
    }
}

/// Whether `len` rows take [`attention_by_products`]: nuvec's CUDA attention handles heads wider than
/// 128 (Qwen3.5 and Qwen3.6 have 256) in a kernel that takes 7 to 14 times as long for one row, and
/// about half as long for a prompt chunk.
fn by_products(head_dim: i32, len: u32) -> bool {
    head_dim > 128 && len <= tensor::ROW_INDEPENDENT_ROWS as u32 && tensor::on_cuda()
}

/// The size [`attention_by_products`] works in for `seen` keys. Copies that grew with every token
/// would never fit a block an earlier step freed: at 32,768 tokens that cost two thirds of the speed.
fn padded(seen: i32) -> i32 {
    const STEP: i32 = 256;
    (seen + STEP - 1) / STEP * STEP
}

/// Causal attention of a few query rows `q` `[1, H, L, D]` over `k` and `v` `[1, Hkv, T, D]`, the last
/// row at position `T − 1`, as matrix products. Each row runs alone, over a size that follows from its
/// position, so it has the bits of a decode step there.
fn attention_by_products(q: &Array, k: &Array, v: &Array, scale: f32) -> tensor::Result<Array> {
    let (heads, rows, width) = (q.dim(1), q.dim(2), q.dim(3));
    let (kv_heads, total) = (k.dim(1), k.dim(2));
    let full = padded(total);
    let fill = |x: &Array| {
        if full == total {
            return Ok(x.clone());
        }
        let rest = tensor::zeros(&[1, kv_heads, full - total, width], x.dtype())?;
        tensor::concatenate(&[x, &rest], 2)
    };
    let q = tensor::astype(q, Dtype::Float32)?;
    let q = tensor::multiply(&q, &tensor::scalar(scale, Dtype::Float32)?)?;
    let (keys, values) = (tensor::astype(&fill(k)?, Dtype::Float32)?, fill(v)?);
    let never = tensor::scalar(f32::NEG_INFINITY, Dtype::Float32)?;
    let mut outs = Vec::with_capacity(rows as usize);
    for row in 0..rows {
        let seen = total - rows + 1 + row;
        let size = padded(seen);
        let part = |x: &Array| {
            if size == full {
                return Ok(x.clone());
            }
            tensor::slice(x, &[0, 0, 0, 0], &[1, kv_heads, size, width])
        };
        let query = tensor::slice(&q, &[0, 0, row, 0], &[1, heads, row + 1, width])?;
        let query = tensor::reshape(&query, &[1, kv_heads, heads / kv_heads, width])?;
        let keys = tensor::transpose(&part(&keys)?, &[0, 1, 3, 2])?;
        let mut scores = tensor::matmul(&query, &keys)?;
        if seen < size {
            let mask: Vec<bool> = (0..size).map(|at| at < seen).collect();
            let mask = Array::try_from_bool(&mask, &[1, 1, 1, size])?;
            scores = tensor::where_(&mask, &scores, &never)?;
        }
        let weights = tensor::softmax(&scores, -1, true)?;
        let out = tensor::matmul(&tensor::astype(&weights, v.dtype())?, &part(&values)?)?;
        outs.push(tensor::reshape(&out, &[1, heads, 1, width])?);
    }
    tensor::concatenate(&outs.iter().collect::<Vec<_>>(), 2)
}

/// SwiGLU MLP: `down(swiglu(gate(x), up(x)))`.
#[derive(Debug)]
pub struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    intermediate: i32,
}

impl Mlp {
    pub fn load(
        weights: &mut Weights,
        prefix: &str,
        quant: &Quantization,
        hidden: i32,
        intermediate: i32,
    ) -> Result<Self, LoadError> {
        let p = |name: &str| format!("{prefix}.{name}");
        Ok(Self {
            gate_proj: Linear::load(weights, &p("gate_proj"), quant, hidden)?,
            up_proj: Linear::load(weights, &p("up_proj"), quant, hidden)?,
            down_proj: Linear::load(weights, &p("down_proj"), quant, intermediate)?,
            intermediate,
        })
    }

    pub fn forward(&self, x: &Array) -> tensor::Result<Array> {
        let act = activations::swiglu(&self.gate_proj.forward(x)?, &self.up_proj.forward(x)?)?;
        self.down_proj.forward(&act)
    }

    /// Activation bytes per token (gate, up and their product, f32 at worst).
    pub fn scratch_per_token(&self) -> u64 {
        3 * self.intermediate as u64 * 4
    }
}

/// Token embedding, final norm and output head (tied to the embedding when absent).
#[derive(Debug)]
pub struct Head {
    pub embed: Embedding,
    pub norm: RmsNorm,
    pub lm_head: Option<Linear>,
}

impl Head {
    /// Loads `<prefix>.embed_tokens`, `<prefix>.norm` and `<head>` (unless `tied`, in which case
    /// a stored head is dropped as mlx-lm's `sanitize` does).
    pub fn load(
        weights: &mut Weights,
        prefix: &str,
        head: &str,
        quant: &Quantization,
        hidden: i32,
        eps: f32,
        tied: bool,
    ) -> Result<Self, LoadError> {
        if tied {
            weights.retain(|name| !name.starts_with(&format!("{head}.")));
        }
        Ok(Self {
            embed: Embedding::load(weights, &format!("{prefix}.embed_tokens"), quant, hidden)?,
            norm: RmsNorm::load(weights, &format!("{prefix}.norm"), eps)?,
            lm_head: if tied {
                None
            } else {
                Some(Linear::load(weights, head, quant, hidden)?)
            },
        })
    }

    /// `x` `[1, L, hidden]` through the output projection: logits `[L, vocab]`.
    pub fn project(&self, x: &Array) -> tensor::Result<Array> {
        let logits = match &self.lm_head {
            Some(head) => head.forward(x)?,
            None => self.embed.as_linear(x)?,
        };
        let vocab = logits.dim(-1);
        tensor::reshape(&logits, &[x.dim(1), vocab])
    }
}

/// Fails on tensors no layer took (after the family dropped what it ignores).
pub fn ensure_consumed(weights: &Weights) -> Result<(), LoadError> {
    match weights.remaining().first() {
        Some(name) => Err(invalid("weights", format!("unexpected tensor {name}"))),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Device, use_device};

    fn noise(seed: u32, shape: &[i32]) -> Array {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n as u32)
            .map(|i| {
                let x = (i + 1).wrapping_mul(2_654_435_761).rotate_left(seed) >> 8;
                x as f32 / (1 << 23) as f32 - 1.0
            })
            .collect();
        let x = Array::try_from_f32(&data, shape).unwrap();
        tensor::astype(&x, Dtype::Bfloat16).unwrap()
    }

    fn values(x: &Array) -> Vec<f32> {
        let x = tensor::astype(x, Dtype::Float32).unwrap();
        x.to_vec_f32().unwrap()
    }

    /// Several rows at once compute the attention of nuvec's kernel, and each has the bits it has
    /// alone.
    #[test]
    fn attention_by_products_is_attention_row_by_row() {
        let devices: &[Device] = if tensor::gpu_available() {
            &[Device::Cpu, Device::Default]
        } else {
            &[Device::Cpu]
        };
        // The second lies on both sides of a working size, the third fills one.
        let (heads, kv_heads, width, rows) = (8, 2, 256, 5);
        for (&device, total) in devices.iter().flat_map(|d| [(d, 300), (d, 258), (d, 256)]) {
            use_device(device);
            let q = noise(3, &[1, heads, rows, width]);
            let k = noise(7, &[1, kv_heads, total, width]);
            let v = noise(11, &[1, kv_heads, total, width]);
            let scale = (width as f32).powf(-0.5);
            let all = attention_by_products(&q, &k, &v, scale).unwrap();
            let mask = fast::Mask::Causal;
            let want =
                fast::scaled_dot_product_attention(&q, &k, &v, scale, mask, u64::MAX).unwrap();
            for (a, b) in values(&all).iter().zip(values(&want)) {
                assert!((a - b).abs() < 0.02, "{device:?}: {a} instead of {b}");
            }
            for row in 0..rows {
                let seen = total - rows + 1 + row;
                let part = |x: &Array| {
                    tensor::slice(x, &[0, 0, 0, 0], &[1, kv_heads, seen, width]).unwrap()
                };
                let at = |x: &Array| {
                    tensor::slice(x, &[0, 0, row, 0], &[1, heads, row + 1, width]).unwrap()
                };
                let alone = attention_by_products(&at(&q), &part(&k), &part(&v), scale).unwrap();
                assert_eq!(values(&alone), values(&at(&all)), "{device:?} row {row}");
            }
        }
    }
}
