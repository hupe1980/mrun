//! Gated DeltaNet, the linear-attention layer of the Qwen3.5 families: mlx-lm 0.32.0 `GatedDeltaNet`
//! and `mlx_lm/models/gated_delta.py` for the shapes mrun runs (one sequence, no padding mask,
//! scalar per-head gates). Fused q/k/v projection → causal depthwise conv1d over the last `K − 1`
//! inputs plus the chunk → SiLU → L2-normalized q/k → gated delta rule → gated RMSNorm with `z` →
//! `out_proj`. The recurrence itself is one backend operation, `tensor::fast::gated_delta`
//! (mlx-lm's kernels on Metal, the per-step reference elsewhere); CUDA computes a chunk's by blocks
//! ([`delta_blocks`]).

use super::{LoadError, activations, delta_blocks, invalid};
use crate::load::{Linear, Quantization, RmsNorm, Weights};
use crate::state::Recurrent;
use crate::tensor::{self, Array, Dtype, fast};

/// Linear-attention dimensions.
#[derive(Clone, Copy, Debug)]
pub struct DeltaConfig {
    pub k_heads: i32,
    pub v_heads: i32,
    pub k_dim: i32,
    pub v_dim: i32,
    pub kernel: i32,
    pub eps: f32,
}

impl DeltaConfig {
    fn key_dim(&self) -> i32 {
        self.k_heads * self.k_dim
    }

    fn value_dim(&self) -> i32 {
        self.v_heads * self.v_dim
    }

    fn conv_dim(&self) -> i32 {
        2 * self.key_dim() + self.value_dim()
    }
}

/// mlx-lm `GatedDeltaNet`.
#[derive(Debug)]
pub struct GatedDeltaNet {
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    out_proj: Linear,
    /// Depthwise kernel `[conv_dim, K, 1]`.
    conv: Array,
    dt_bias: Array,
    a_log: Array,
    /// Gated RMSNorm weight over `v_dim`.
    norm: RmsNorm,
    cfg: DeltaConfig,
}

impl GatedDeltaNet {
    pub fn load(
        weights: &mut Weights,
        prefix: &str,
        quant: &Quantization,
        hidden: i32,
        cfg: DeltaConfig,
    ) -> Result<Self, LoadError> {
        let p = |name: &str| format!("{prefix}.{name}");
        let linear =
            |w: &mut Weights, name: &str, in_dims: i32| Linear::load(w, &p(name), quant, in_dims);
        let conv = weights.take(&p("conv1d.weight"))?;
        if conv.shape() != [cfg.conv_dim(), cfg.kernel, 1] {
            return Err(invalid(
                "weights",
                format!(
                    "{} has shape {:?}, expected [{}, {}, 1]",
                    p("conv1d.weight"),
                    conv.shape(),
                    cfg.conv_dim(),
                    cfg.kernel
                ),
            ));
        }
        Ok(Self {
            in_proj_qkv: linear(weights, "in_proj_qkv", hidden)?,
            in_proj_z: linear(weights, "in_proj_z", hidden)?,
            in_proj_b: linear(weights, "in_proj_b", hidden)?,
            in_proj_a: linear(weights, "in_proj_a", hidden)?,
            out_proj: linear(weights, "out_proj", cfg.value_dim())?,
            conv,
            dt_bias: weights.take(&p("dt_bias"))?,
            a_log: weights.take(&p("A_log"))?,
            norm: RmsNorm::load(weights, &p("norm"), cfg.eps)?,
            cfg,
        })
    }

    /// The layer over `x` `[1, S, hidden]`, advancing `state` (zeros when unset) by `S`. With
    /// `captured` (a verify) every row has the bits of the decode step at its position, and the
    /// state after each but the last (conv tail and delta state) is pushed there.
    pub fn forward(
        &self,
        x: &Array,
        state: &mut Recurrent,
        captured: Option<&mut Vec<Recurrent>>,
    ) -> tensor::Result<Array> {
        let [qkv, z, b, a] = self.project(x)?;
        let out = self.core(&qkv, &b, &a, state, captured)?;
        self.finish(&out, &z)
    }

    /// One decode step of several lanes: row `r` of `x` `[1, B, hidden]` advances
    /// `states[r]`. The projections, the gated norm and `out_proj` run on every row at once,
    /// the convolution and the recurrence per lane.
    pub fn forward_lanes(&self, x: &Array, states: &mut [&mut Recurrent]) -> tensor::Result<Array> {
        let [qkv, z, b, a] = self.project(x)?;
        let (qkv, b, a) = (super::rows(&qkv)?, super::rows(&b)?, super::rows(&a)?);
        let mut outs = Vec::with_capacity(states.len());
        for (r, state) in states.iter_mut().enumerate() {
            outs.push(self.core(&qkv[r], &b[r], &a[r], state, None)?);
        }
        self.finish(
            &tensor::concatenate(&outs.iter().collect::<Vec<_>>(), 1)?,
            &z,
        )
    }

    /// The input projections of `x` `[1, L, hidden]`: `[qkv, z, b, a]`.
    fn project(&self, x: &Array) -> tensor::Result<[Array; 4]> {
        Ok([
            self.in_proj_qkv.forward(x)?,
            self.in_proj_z.forward(x)?,
            self.in_proj_b.forward(x)?,
            self.in_proj_a.forward(x)?,
        ])
    }

    /// The convolution and the recurrence of one sequence's projections: `y` `[1, L, Hv, Dv]`.
    fn core(
        &self,
        qkv: &Array,
        b: &Array,
        a: &Array,
        state: &mut Recurrent,
        captured: Option<&mut Vec<Recurrent>>,
    ) -> tensor::Result<Array> {
        let c = &self.cfg;
        let len = qkv.dim(1);
        let conv_state = match state.conv.take() {
            Some(conv) => conv,
            None => tensor::zeros(&[1, c.kernel - 1, c.conv_dim()], qkv.dtype())?,
        };
        let conv_input = tensor::concatenate(&[&conv_state, qkv], 1)?;
        // The next call's convolution needs the last K − 1 inputs: a copy of its own, since a
        // row slice is already contiguous and would keep the whole chunk's input alive (with
        // every checkpoint of it, 15–30 MB per layer and chunk).
        let total = conv_input.dim(1);
        state.conv = Some(tensor::deep_copy(&tensor::slice(
            &conv_input,
            &[0, total - (c.kernel - 1), 0],
            &[1, total, c.conv_dim()],
        )?)?);
        let conv = |input: &Array| tensor::conv1d(input, &self.conv, 1, 0, 1, c.conv_dim());
        let conv_out = if captured.is_some() {
            // Once per position over its own K inputs, the call a decode step makes.
            let outs = (0..len)
                .map(|i| {
                    conv(&tensor::slice(
                        &conv_input,
                        &[0, i, 0],
                        &[1, i + c.kernel, c.conv_dim()],
                    )?)
                })
                .collect::<tensor::Result<Vec<_>>>()?;
            tensor::concatenate(&outs.iter().collect::<Vec<_>>(), 1)?
        } else {
            conv(&conv_input)?
        };
        let conv_out = activations::silu(&conv_out)?;

        let key_dim = c.key_dim();
        let parts = tensor::split_sections(&conv_out, &[key_dim, 2 * key_dim], -1)?;
        let heads = |t: &Array, h: i32, d: i32| tensor::reshape(t, &[1, len, h, d]);
        let q = heads(&parts[0], c.k_heads, c.k_dim)?;
        let k = heads(&parts[1], c.k_heads, c.k_dim)?;
        let v = heads(&parts[2], c.v_heads, c.v_dim)?;
        let (q, k) = normalize_qk(&q, &k, f64::from(c.k_dim).powf(-0.5), 1e-6)?;
        let beta = tensor::sigmoid(b)?;
        let g = activations::compute_g(&self.a_log, a, &self.dt_bias)?;
        let before = match state.state.take() {
            Some(state) => state,
            None => tensor::zeros(&[1, c.v_heads, c.v_dim, c.k_dim], Dtype::Float32)?,
        };
        let Some(captured) = captured else {
            let update = if by_blocks(len as u32) {
                delta_blocks::gated_delta
            } else {
                fast::gated_delta
            };
            let (out, next) = update(&q, &k, &v, &g, &beta, &before)?;
            state.state = Some(next);
            return Ok(out);
        };
        // A verify: one kernel for every position, the state after each kept. Copies, so
        // the per-step tape is freed once the pass is evaluated.
        let (out, tape) = fast::gated_delta_steps(&q, &k, &v, &g, &beta, &before)?;
        let after = |t: i32| {
            let one = tensor::slice(
                &tape,
                &[0, t, 0, 0, 0],
                &[1, t + 1, c.v_heads, c.v_dim, c.k_dim],
            )?;
            tensor::deep_copy(&tensor::reshape(&one, &[1, c.v_heads, c.v_dim, c.k_dim])?)
        };
        for to in 1..len {
            // The conv tail at `to`: the K − 1 inputs before it.
            let tail = tensor::slice(
                &conv_input,
                &[0, to, 0],
                &[1, to + c.kernel - 1, c.conv_dim()],
            )?;
            captured.push(Recurrent {
                conv: Some(tensor::deep_copy(&tail)?),
                state: Some(after(to - 1)?),
            });
        }
        state.state = Some(after(len - 1)?);
        Ok(out)
    }

    /// Gated RMSNorm (mlx-lm `Qwen3NextRMSNormGated`: silu(z) · rms_norm(y) in f32) and the
    /// output projection, over `y` `[1, L, Hv, Dv]` and the projected `z`.
    fn finish(&self, out: &Array, z: &Array) -> tensor::Result<Array> {
        let c = &self.cfg;
        let len = out.dim(1);
        let z = tensor::reshape(z, &[1, len, c.v_heads, c.v_dim])?;
        let normed = fast::rms_norm(out, Some(&self.norm.weight), self.norm.eps)?;
        let out = activations::precise_swiglu(out, &z, &normed)?;
        self.out_proj
            .forward(&tensor::reshape(&out, &[1, len, c.value_dim()])?)
    }

    /// Bytes of this layer's recurrent state: the conv tail in `dtype` and the f32 delta state.
    pub fn state_bytes(&self, dtype: Dtype) -> u64 {
        let c = &self.cfg;
        let conv = (c.kernel - 1) as u64 * c.conv_dim() as u64 * dtype.size();
        let delta = c.v_heads as u64 * c.v_dim as u64 * c.k_dim as u64 * 4;
        conv + delta
    }

    /// Activation bytes of a chunk of `len` tokens, f32 at worst: the projection, conv input and output, the
    /// normalized q/k/v, `z`, the output and its gated norm. On CUDA also the blocks.
    pub fn scratch(&self, len: u32) -> u64 {
        let c = &self.cfg;
        let per_token = (4 * c.conv_dim() as u64 + 4 * c.value_dim() as u64) * 4;
        let blocks = if by_blocks(len) {
            delta_blocks::scratch(len, c.v_heads, c.v_dim, c.k_dim)
        } else {
            0
        };
        u64::from(len) * per_token + blocks
    }
}

/// Whether a chunk of `len` positions takes [`delta_blocks`]: nuvec has no CUDA kernel for the
/// recurrence.
fn by_blocks(len: u32) -> bool {
    len >= delta_blocks::MIN_POSITIONS as u32 && tensor::on_cuda()
}

/// mlx-lm `normalize_qk`: L2-normalizes q and k and folds the `Dk^−0.5` readout scale into q.
/// The reference eps is added to `sum(x²)`; `rms_norm` adds it to `mean(x²)`, hence the scaled
/// eps. The scales are Python floats, i.e. rounded to the activation dtype.
fn normalize_qk(q: &Array, k: &Array, inv_scale: f64, eps: f64) -> tensor::Result<(Array, Array)> {
    let rms_eps = (eps * inv_scale * inv_scale) as f32;
    let q = tensor::multiply(
        &tensor::scalar((inv_scale * inv_scale) as f32, q.dtype())?,
        &fast::rms_norm(q, None, rms_eps)?,
    )?;
    let k = tensor::multiply(
        &tensor::scalar(inv_scale as f32, k.dtype())?,
        &fast::rms_norm(k, None, rms_eps)?,
    )?;
    Ok((q, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Device, use_device};

    /// `[a, b, a_log, dt_bias]` → the kernels' `(g, beta)`, as the layer computes them.
    fn gates(a: &Array, b: &Array, a_log: &Array, dt_bias: &Array) -> (Array, Array) {
        (
            activations::compute_g(a_log, a, dt_bias).unwrap(),
            tensor::sigmoid(b).unwrap(),
        )
    }

    fn noise(seed: &mut u64, shape: &[i32], scale: f32) -> Array {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect();
        Array::try_from_f32(&data, shape).unwrap()
    }

    /// Positions `[a, b)` of a `[1, T, ...]` array.
    fn part(x: &Array, a: i32, b: i32) -> Array {
        let mut start = vec![0; x.shape().len()];
        let mut stop = x.shape();
        start[1] = a;
        stop[1] = b;
        tensor::slice(x, &start, &stop).unwrap()
    }

    fn bits(a: &Array) -> Vec<u32> {
        let a = tensor::astype(a, Dtype::Float32).unwrap();
        a.to_vec_f32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    /// Chunked (3 + 3) equals unchunked (6) bit for bit, on the backend's kernel (GPU, `Dk`
    /// 128: the packed path) and on its fallback (CPU), in f32 and bf16 activations.
    #[test]
    fn chunked_updates_equal_one_update() {
        let devices: &[Device] = if tensor::gpu_available() {
            &[Device::Cpu, Device::Default]
        } else {
            &[Device::Cpu]
        };
        for &device in devices {
            use_device(device);
            for (dk, dtype) in [
                (128, Dtype::Bfloat16),
                (128, Dtype::Float32),
                (64, Dtype::Float32),
            ] {
                let mut seed = 7;
                let cast = |a: Array| tensor::astype(&a, dtype).unwrap();
                let (hk, hv, dv) = (2, 4, 32);
                let q = cast(noise(&mut seed, &[1, 6, hk, dk], 1.0));
                let k = cast(noise(&mut seed, &[1, 6, hk, dk], 1.0));
                let (q, k) = normalize_qk(&q, &k, f64::from(dk).powf(-0.5), 1e-6).unwrap();
                let v = cast(noise(&mut seed, &[1, 6, hv, dv], 1.0));
                let a = cast(noise(&mut seed, &[1, 6, hv], 2.0));
                let b = cast(noise(&mut seed, &[1, 6, hv], 3.0));
                let a_log = noise(&mut seed, &[hv], 1.0);
                let dt_bias = cast(noise(&mut seed, &[hv], 1.0));
                let run = |lo: i32, hi: i32, state: &Array| {
                    let [q, k, v, a, b] = [&q, &k, &v, &a, &b].map(|x| part(x, lo, hi));
                    let (g, beta) = gates(&a, &b, &a_log, &dt_bias);
                    fast::gated_delta(&q, &k, &v, &g, &beta, state).unwrap()
                };
                let zeros = tensor::zeros(&[1, hv, dv, dk], Dtype::Float32).unwrap();
                let (y, state) = run(0, 6, &zeros);
                let (y1, s1) = run(0, 3, &zeros);
                let (y2, s2) = run(3, 6, &s1);
                let what = format!("{device:?} dk {dk} {dtype:?}");
                assert_eq!(state.dtype(), Dtype::Float32, "{what}");
                assert_eq!(bits(&state), bits(&s2), "{what}");
                assert_eq!(bits(&part(&y, 0, 3)), bits(&y1), "{what}");
                assert_eq!(bits(&part(&y, 3, 6)), bits(&y2), "{what}");
            }
        }
    }
    /// One `gated_delta_steps` over 8 positions equals 8 one-position `gated_delta`s bit for bit: every
    /// output and every intermediate state (a verify's rows and rollback points).
    #[test]
    fn steps_equal_one_position_updates() {
        let devices: &[Device] = if tensor::gpu_available() {
            &[Device::Cpu, Device::Default]
        } else {
            &[Device::Cpu]
        };
        for &device in devices {
            use_device(device);
            for (dk, dtype) in [
                (128, Dtype::Bfloat16),
                (128, Dtype::Float32),
                (64, Dtype::Float32),
            ] {
                let mut seed = 11;
                let cast = |a: Array| tensor::astype(&a, dtype).unwrap();
                let (t, hk, hv, dv) = (8, 2, 4, 32);
                let q = cast(noise(&mut seed, &[1, t, hk, dk], 1.0));
                let k = cast(noise(&mut seed, &[1, t, hk, dk], 1.0));
                let (q, k) = normalize_qk(&q, &k, f64::from(dk).powf(-0.5), 1e-6).unwrap();
                let v = cast(noise(&mut seed, &[1, t, hv, dv], 1.0));
                let a = cast(noise(&mut seed, &[1, t, hv], 2.0));
                let b = cast(noise(&mut seed, &[1, t, hv], 3.0));
                let a_log = noise(&mut seed, &[hv], 1.0);
                let dt_bias = cast(noise(&mut seed, &[hv], 1.0));
                let start = noise(&mut seed, &[1, hv, dv, dk], 0.5);
                let (g, beta) = gates(&a, &b, &a_log, &dt_bias);
                let (y, tape) = fast::gated_delta_steps(&q, &k, &v, &g, &beta, &start).unwrap();
                let what = format!("{device:?} dk {dk} {dtype:?}");
                let mut state = start.clone();
                for i in 0..t {
                    let [q, k, v, a, b] = [&q, &k, &v, &a, &b].map(|x| part(x, i, i + 1));
                    let (g, beta) = gates(&a, &b, &a_log, &dt_bias);
                    let (yi, next) = fast::gated_delta(&q, &k, &v, &g, &beta, &state).unwrap();
                    assert_eq!(bits(&part(&y, i, i + 1)), bits(&yi), "{what} y {i}");
                    let step = tensor::reshape(&part(&tape, i, i + 1), &[1, hv, dv, dk]).unwrap();
                    assert_eq!(bits(&step), bits(&next), "{what} state {i}");
                    state = next;
                }
            }
        }
    }
}
