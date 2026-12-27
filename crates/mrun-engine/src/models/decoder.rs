//! The decoder every family runs, driven layer by layer by the engine (at most two layers in
//! flight during prefill, so cancellation is checked after every layer). Pre-norm: RMSNorm →
//! mixer (GQA attention or Gated DeltaNet) → residual → RMSNorm → MLP or sparse MoE → residual;
//! final RMSNorm and an untied or tied output head. A family's module says which of these each
//! layer has ([`Plan`]).

use super::common::{Attention, AttentionConfig, Head, ensure_consumed};
use super::gated_delta::{DeltaConfig, GatedDeltaNet};
use super::moe::{Ffn, FfnConfig};
use super::{LoadError, Part, Pos, invalid};
use crate::engine::LayerKind;
use crate::load::{Quantization, RmsNorm, Weights};
use crate::state::{LayerState, Recurrent};
use crate::tensor::{self, Array, Dtype};

/// What a family's config says about its layers and the names of its tensors.
pub(super) struct Plan<'a> {
    pub quant: Quantization,
    pub attention: AttentionConfig,
    /// Kind of each layer; linear ones need `delta`.
    pub kinds: &'a [LayerKind],
    pub delta: Option<DeltaConfig>,
    /// Feed-forward block of each layer.
    pub ffn: Vec<FfnConfig>,
    /// Prefix of the embedding, layers and final norm, and the output head's path.
    pub root: &'a str,
    pub lm_head: &'a str,
    pub tied: bool,
}

#[derive(Debug)]
enum Mixer {
    Linear(GatedDeltaNet),
    Attention(Attention),
}

#[derive(Debug)]
struct Layer {
    input_layernorm: RmsNorm,
    mixer: Mixer,
    post_attention_layernorm: RmsNorm,
    ffn: Ffn,
}

impl Layer {
    fn forward(
        &self,
        x: &Array,
        mix: impl FnOnce(&Mixer, &Array) -> tensor::Result<Array>,
    ) -> tensor::Result<Array> {
        let mixed = mix(&self.mixer, &self.input_layernorm.forward(x)?)?;
        let x = tensor::add(x, &mixed)?;
        let h = self.post_attention_layernorm.forward(&x)?;
        tensor::add(&x, &self.ffn.forward(&h)?)
    }
}

/// A loaded model, or its part on one Mac of a pool.
#[derive(Debug)]
pub struct Model {
    head: Option<Head>,
    /// The first layer of this part.
    first: usize,
    layers: Vec<Layer>,
    /// Kind of every layer of the whole model.
    kinds: Vec<LayerKind>,
    dtype: Dtype,
    hidden: i32,
}

impl Model {
    pub(super) fn load(
        plan: Plan<'_>,
        mut weights: Weights,
        part: Part,
    ) -> Result<Self, LoadError> {
        let Plan {
            quant,
            attention,
            kinds,
            ..
        } = &plan;
        let (hidden, eps) = (attention.hidden, attention.eps);
        let root = plan.root;
        let w = &mut weights;
        let head = part
            .head
            .then(|| Head::load(w, root, plan.lm_head, quant, hidden, eps, plan.tied))
            .transpose()?;
        let mut layers = Vec::with_capacity(part.end - part.first);
        for i in part.first..part.end {
            let p = |name: &str| format!("{root}.layers.{i}.{name}");
            let mixer = match (kinds[i], plan.delta) {
                (LayerKind::FullAttention, _) => {
                    Mixer::Attention(Attention::load(w, &p("self_attn"), quant, *attention)?)
                }
                (LayerKind::Linear, Some(delta)) => {
                    let path = p("linear_attn");
                    Mixer::Linear(GatedDeltaNet::load(w, &path, quant, hidden, delta)?)
                }
                (LayerKind::Linear, None) => {
                    return Err(invalid(
                        "layer_types",
                        "has linear layers this family does not have",
                    ));
                }
            };
            layers.push(Layer {
                input_layernorm: RmsNorm::load(w, &p("input_layernorm"), eps)?,
                mixer,
                post_attention_layernorm: RmsNorm::load(w, &p("post_attention_layernorm"), eps)?,
                ffn: Ffn::load(w, &p("mlp"), quant, hidden, plan.ffn[i])?,
            });
        }
        ensure_consumed(&weights)?;
        // The head's norm, else the first layer's: a part holds at least one of them.
        let norm = head.as_ref().map(|h| &h.norm);
        let dtype = norm
            .or(layers.first().map(|l| &l.input_layernorm))
            .map(|norm| norm.weight.dtype())
            .ok_or_else(|| invalid("layers", "the part holds no layers"))?;
        Ok(Self {
            head,
            first: part.first,
            layers,
            kinds: kinds.to_vec(),
            dtype,
            hidden,
        })
    }

    /// Kind of each decoder layer (`Kv` state for attention, `Recurrent` for linear).
    pub fn layer_kinds(&self) -> &[LayerKind] {
        &self.kinds
    }

    /// Layers of the whole model.
    pub fn layers(&self) -> usize {
        self.kinds.len()
    }

    /// dtype of the attention state (drives `kv_bytes_per_token`).
    pub fn state_dtype(&self) -> Dtype {
        self.dtype
    }

    /// Bytes of the recurrent state of this part's linear layers (one position).
    pub fn recurrent_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Linear(gdn) => gdn.state_bytes(self.dtype),
                Mixer::Attention(_) => 0,
            })
            .sum()
    }

    /// Width of the hidden state between layers.
    pub fn hidden(&self) -> i32 {
        self.hidden
    }

    fn head(&self) -> tensor::Result<&Head> {
        self.head
            .as_ref()
            .ok_or_else(|| tensor::Error("this part of the model has no embeddings or head".into()))
    }

    /// Token ids `[1, L]` → hidden states `[1, L, hidden]`.
    pub fn embed(&self, ids: &Array) -> tensor::Result<Array> {
        self.head()?.embed.forward(ids)
    }

    /// Decoder layer `i` over `x` at `pos`, updating its state.
    pub fn layer(
        &self,
        i: usize,
        x: &Array,
        state: &mut LayerState,
        pos: Pos<'_>,
    ) -> tensor::Result<Array> {
        self.layers[i - self.first].forward(x, |mixer, h| match mixer {
            Mixer::Linear(gdn) => gdn.forward(h, state.recurrent()?, None),
            Mixer::Attention(attn) => attn.forward(h, state.kv()?, pos),
        })
    }

    /// [`Self::layer`] for a verify pass: every row computed as the decode step at
    /// its position computes it, the state after each position but the last pushed to `captured`
    /// (linear layers; attention layers push nothing).
    pub fn layer_verify(
        &self,
        i: usize,
        x: &Array,
        state: &mut LayerState,
        pos: Pos<'_>,
        captured: &mut Vec<Recurrent>,
    ) -> tensor::Result<Array> {
        self.layers[i - self.first].forward(x, |mixer, h| match mixer {
            Mixer::Linear(gdn) => gdn.forward(h, state.recurrent()?, Some(captured)),
            Mixer::Attention(attn) => attn.forward(h, state.kv()?, pos),
        })
    }

    /// Decoder layer `i` for one decode step of several lanes: row `b` of `x`
    /// `[1, B, hidden]` is lane `b`'s token at `positions[b]` with its state `states[b]`. Each
    /// row equals [`Self::layer`] on that lane alone, bit for bit, under
    /// `tensor::with_row_exact`; the weight passes are shared across the rows.
    pub fn layer_lanes(
        &self,
        i: usize,
        x: &Array,
        states: &mut [&mut LayerState],
        positions: &[Pos<'_>],
    ) -> tensor::Result<Array> {
        self.layers[i - self.first].forward(x, |mixer, h| match mixer {
            Mixer::Linear(gdn) => {
                let states = states.iter_mut().map(|s| s.recurrent());
                gdn.forward_lanes(h, &mut states.collect::<tensor::Result<Vec<_>>>()?)
            }
            Mixer::Attention(attn) => {
                let states = states.iter_mut().map(|s| s.kv());
                let mut kvs = states.collect::<tensor::Result<Vec<_>>>()?;
                attn.forward_lanes(h, &mut kvs, positions)
            }
        })
    }

    /// Hidden states `[1, L, hidden]` → logits of the last position `[1, vocab]`.
    pub fn logits(&self, x: &Array) -> tensor::Result<Array> {
        let (len, hidden) = (x.dim(1), x.dim(2));
        self.logits_rows(&tensor::slice(x, &[0, len - 1, 0], &[1, len, hidden])?)
    }

    /// Hidden states `[1, L, hidden]` → logits of every position `[L, vocab]`.
    pub fn logits_rows(&self, x: &Array) -> tensor::Result<Array> {
        self.head_raw(&self.head()?.norm.forward(x)?)
    }

    /// Hidden states `[1, L, hidden]` → logits `[L, vocab]` through the output projection alone,
    /// without the final norm (a DFlash drafter's head).
    pub fn head_raw(&self, x: &Array) -> tensor::Result<Array> {
        self.head()?.project(x)
    }

    /// Analytic scratch of one chunk of `len` tokens at `depth`; the engine maximizes it
    /// over the chunk schedule. One layer is live at a time: the residual stream and norms
    /// (6 × hidden, f32 at worst), the largest mixer (with its unfused attention scores) and the
    /// largest feed-forward block.
    pub fn chunk_scratch(&self, len: u32, depth: u32) -> u64 {
        let (mut mixer, mut ffn) = (0, 0);
        for layer in &self.layers {
            mixer = mixer.max(match &layer.mixer {
                Mixer::Linear(gdn) => gdn.scratch(len),
                Mixer::Attention(attn) => attn.chunk_scratch(len, depth),
            });
            ffn = ffn.max(layer.ffn.scratch_per_token());
        }
        u64::from(len) * (6 * self.hidden as u64 * 4 + ffn) + mixer
    }
}
