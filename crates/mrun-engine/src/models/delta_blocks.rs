//! The gated delta rule over whole blocks of positions, for backends without a kernel of their own
//! for the recurrence (nuvec on CUDA runs it one position, about eight operations, at a time).
//!
//! Per head, with the decay `g`, the gate `β` and the state `S` `[Dv, Dk]`, position `t` does
//!
//! ```text
//! e_t = β_t (v_t − g_t S_{t−1} k_t)      S_t = g_t S_{t−1} + e_t k_tᵀ      y_t = S_t q_t
//! ```
//!
//! Within a block that starts from `S₀`, with `G_t = g_1 ⋯ g_t` and `D_ts = G_t / G_s` for `s ≤ t`
//! (else 0), unrolling gives `S_t = G_t S₀ + Σ_{s≤t} D_ts e_s k_sᵀ`, so the errors solve a unit lower
//! triangular system that does not depend on `S₀`:
//!
//! ```text
//! (I + L) E = β (V − G · K S₀ᵀ)          L_ts = β_t D_ts (k_t · k_s)  for s < t
//! ```
//!
//! Its inverse `X` comes from doubling the size of the solved diagonal blocks. All of that runs for
//! every block and head at once. Only the state goes from block to block, two products each.
//!
//! nuvec runs a stack of matrix products on CUDA as one kernel, in full f32, while each has fewer
//! than 2¹⁸ multiplications; beyond, it launches one kernel per matrix. The block size and the
//! columns the state is split into stay below that.
//!
//! The arithmetic differs from the kernels' in its rounding, so results depend on where a chunk
//! starts and ends, as those of attention do; mrun splits equal prompts equally.

use std::cell::RefCell;
use std::rc::Rc;

use crate::tensor::{self, Array, Dtype};

/// Positions per block.
const BLOCK: i32 = 32;
/// Positions whose blocks run together; bounds the memory ([`scratch`]).
const SPAN: i32 = 512;
/// Value columns per product.
const COLUMNS: i32 = 32;
/// Shorter chunks run position by position.
pub const MIN_POSITIONS: i32 = 8;

/// The constant matrices `[BLOCK, BLOCK]`.
struct Masks {
    identity: Array,
    /// `s ≤ t`, as booleans.
    lower: Array,
    /// Per doubling step, 1 where a solved block of `size` positions acts on the one after it.
    steps: Vec<Array>,
}

impl Masks {
    fn new() -> tensor::Result<Self> {
        let n = BLOCK as usize;
        let matrix = |f: &dyn Fn(usize, usize) -> bool| {
            let cells: Vec<f32> = (0..n * n)
                .map(|i| f32::from(u8::from(f(i / n, i % n))))
                .collect();
            Array::try_from_f32(&cells, &[BLOCK, BLOCK])
        };
        let lower: Vec<bool> = (0..n * n).map(|i| i % n <= i / n).collect();
        let steps = std::iter::successors(Some(1), |size| Some(size * 2))
            .take_while(|&size| size < n)
            .map(|size| matrix(&|t, s| t / size == s / size + 1 && (t / size) % 2 == 1))
            .collect::<tensor::Result<_>>()?;
        Ok(Self {
            identity: matrix(&|t, s| t == s)?,
            lower: Array::try_from_bool(&lower, &[BLOCK, BLOCK])?,
            steps,
        })
    }

    /// This thread's matrices on the active device.
    fn get() -> tensor::Result<Rc<Self>> {
        thread_local! {
            static MASKS: RefCell<[Option<Rc<Masks>>; 2]> = const { RefCell::new([None, None]) };
        }
        let slot = usize::from(tensor::on_gpu());
        if let Some(masks) = MASKS.with_borrow(|m| m[slot].clone()) {
            return Ok(masks);
        }
        let masks = Rc::new(Self::new()?);
        MASKS.with_borrow_mut(|m| m[slot] = Some(masks.clone()));
        Ok(masks)
    }
}

/// Bytes a chunk of `len` positions needs beyond its inputs and outputs, for `heads` heads: per
/// position of a span, ten rows of keys, values and block matrices, and per block two states.
pub fn scratch(len: u32, heads: i32, dv: i32, dk: i32) -> u64 {
    if len < MIN_POSITIONS as u32 {
        return 0;
    }
    let blocks = u64::from(len.min(SPAN as u32).div_ceil(BLOCK as u32));
    let block = 10 * BLOCK as u64 * (BLOCK + dk + dv) as u64 + 2 * dk as u64 * dv as u64;
    blocks * heads as u64 * block * 4
}

/// `tensor::fast::gated_delta` for one sequence: `q, k` `[1, T, Hk, Dk]`, `v` `[1, T, Hv, Dv]`,
/// `g, beta` `[1, T, Hv]`, `state` `[1, Hv, Dv, Dk]`; returns `y` `[1, T, Hv, Dv]` in `q`'s dtype
/// and the f32 state.
pub fn gated_delta(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
) -> tensor::Result<(Array, Array)> {
    let len = q.dim(1);
    let mut state = tensor::astype(state, Dtype::Float32)?;
    let mut outs = Vec::new();
    for at in (0..len).step_by(SPAN as usize) {
        let to = (at + SPAN).min(len);
        let part = |x: &Array| {
            let (mut start, mut stop) = (vec![0; x.shape().len()], x.shape());
            (start[1], stop[1]) = (at, to);
            tensor::slice(x, &start, &stop)
        };
        let (y, next) = span(
            [&part(q)?, &part(k)?, &part(v)?, &part(g)?, &part(beta)?],
            &state,
        )?;
        outs.push(y);
        state = next;
    }
    let y = tensor::concatenate(&outs.iter().collect::<Vec<_>>(), 1)?;
    Ok((tensor::astype(&y, q.dtype())?, state))
}

/// At most [`SPAN`] positions of `[q, k, v, g, beta]`.
fn span([q, k, v, g, beta]: [&Array; 5], state: &Array) -> tensor::Result<(Array, Array)> {
    let (len, heads, dv, dk) = (q.dim(1), v.dim(2), v.dim(3), q.dim(3));
    let masks = Masks::get()?;
    let blocks = (len + BLOCK - 1) / BLOCK;
    let scalar = |x: f32| tensor::scalar(x, Dtype::Float32);
    let swap = |x: &Array| tensor::transpose(x, &[0, 1, 3, 2]);
    // `[1, T, H, D]` → `[blocks, Hv, BLOCK, D]`, filled up with positions that change nothing.
    let blocked = |x: &Array, fill: f32| {
        let mut x = tensor::astype(x, Dtype::Float32)?;
        let (h, d) = (x.dim(2), if x.shape().len() == 4 { x.dim(3) } else { 1 });
        x = tensor::reshape(&x, &[1, len, h, d])?;
        let missing = blocks * BLOCK - len;
        if missing > 0 {
            let rest = tensor::zeros(&[1, missing, h, d], Dtype::Float32)?;
            x = tensor::concatenate(&[&x, &tensor::add(&rest, &scalar(fill)?)?], 1)?;
        }
        let x = tensor::reshape(&x, &[blocks, BLOCK, h, d])?;
        let x = tensor::transpose(&x, &[0, 2, 1, 3])?;
        if h == heads {
            Ok(x)
        } else {
            tensor::repeat(&x, heads / h, 1)
        }
    };
    let (q, k, v) = (blocked(q, 0.0)?, blocked(k, 0.0)?, blocked(v, 0.0)?);
    let (g, beta) = (blocked(g, 1.0)?, blocked(beta, 0.0)?);

    // G as logarithms; a decay that underflowed to 0 stays finite.
    let least = scalar(1e-30)?;
    let g = tensor::where_(&tensor::greater_equal(&g, &least)?, &g, &least)?;
    let log = tensor::cumsum(&tensor::log(&g)?, 2, false, true)?;
    let decay = tensor::subtract(&log, &swap(&log)?)?;
    let decay = tensor::exp(&tensor::where_(&masks.lower, &decay, &scalar(-1e4)?)?)?;
    let total = tensor::exp(&log)?;

    // X = (I + L)⁻¹: [[A, 0], [C, B]]⁻¹ = [[A⁻¹, 0], [−B⁻¹ C A⁻¹, B⁻¹]], doubling.
    let keys = swap(&k)?;
    let lower = tensor::multiply(
        &tensor::multiply(&beta, &decay)?,
        &tensor::matmul(&k, &keys)?,
    )?;
    let mut inverse =
        tensor::subtract(&masks.identity, &tensor::multiply(&masks.steps[0], &lower)?)?;
    for step in &masks.steps[1..] {
        let below = tensor::matmul(&tensor::multiply(step, &lower)?, &inverse)?;
        inverse = tensor::subtract(&inverse, &tensor::matmul(&inverse, &below)?)?;
    }

    // E = U − R S₀ᵀ, with the value columns in parts: `[blocks, Hv, parts, BLOCK, width]`.
    let width = if dv % COLUMNS == 0 { COLUMNS } else { dv };
    let parts = dv / width;
    let split = |x: &Array, rows: i32| {
        let x = tensor::reshape(x, &[x.dim(0), heads, rows, parts, width])?;
        tensor::transpose(&x, &[0, 1, 3, 2, 4])
    };
    // A matrix per head, the same for every part.
    let shared = |x: &Array| tensor::expand_dims(x, &[2]);
    let gated = |x: &Array| tensor::matmul(&inverse, &tensor::multiply(&beta, x)?);
    let u = split(&gated(&v)?, BLOCK)?;
    let r = shared(&gated(&tensor::multiply(&total, &k)?)?)?;

    // Block by block, the state as Sᵀ `[1, Hv, parts, Dk, width]`: Sᵀ ← G S₀ᵀ + (D K)ᵀ E, with G and
    // D's row at the block's last position.
    let last =
        |x: &Array, d: i32| tensor::slice(x, &[0, 0, BLOCK - 1, 0], &[blocks, heads, BLOCK, d]);
    let kept = shared(&last(&total, 1)?)?;
    let weighted = tensor::multiply(&last(&decay, BLOCK)?, &keys)?;
    let weighted = shared(&weighted)?;
    let block = |x: &Array, n: i32| {
        let mut stop = x.shape();
        stop[0] = n + 1;
        tensor::slice(x, &[n, 0, 0, 0, 0], &stop)
    };
    let mut state = split(&swap(state)?, dk)?;
    let (mut starts, mut errors) = (Vec::new(), Vec::new());
    for n in 0..blocks {
        let e = tensor::subtract(&block(&u, n)?, &tensor::matmul(&block(&r, n)?, &state)?)?;
        let next = tensor::add(
            &tensor::multiply(&block(&kept, n)?, &state)?,
            &tensor::matmul(&block(&weighted, n)?, &e)?,
        )?;
        starts.push(std::mem::replace(&mut state, next));
        errors.push(e);
    }
    let all = |x: &[Array]| tensor::concatenate(&x.iter().collect::<Vec<_>>(), 0);

    let reads = tensor::multiply(&decay, &tensor::matmul(&q, &keys)?)?;
    let y = tensor::add(
        &tensor::matmul(&shared(&tensor::multiply(&total, &q)?)?, &all(&starts)?)?,
        &tensor::matmul(&shared(&reads)?, &all(&errors)?)?,
    )?;
    // `[blocks, Hv, parts, BLOCK, width]` → `[1, T, Hv, Dv]`.
    let y = tensor::transpose(&y, &[0, 3, 1, 2, 4])?;
    let y = tensor::reshape(&y, &[1, blocks * BLOCK, heads, dv])?;
    let state = tensor::transpose(&state, &[0, 1, 2, 4, 3])?;
    Ok((
        tensor::slice(&y, &[0, 0, 0, 0], &[1, len, heads, dv])?,
        tensor::reshape(&state, &[1, heads, dv, dk])?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Device, fast, use_device};

    fn noise(seed: &mut u64, shape: &[i32], low: f32, high: f32) -> Array {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                low + (*seed >> 40) as f32 / (1u64 << 24) as f32 * (high - low)
            })
            .collect();
        Array::try_from_f32(&data, shape).unwrap()
    }

    fn worst(a: &Array, b: &Array) -> f32 {
        assert_eq!(a.shape(), b.shape());
        let b = b.to_vec_f32().unwrap();
        let a = a.to_vec_f32().unwrap();
        assert!(a.iter().chain(&b).all(|x| x.is_finite()));
        a.iter().zip(&b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
    }

    /// Lengths around the block and span sizes, unit keys, gates and decays over their whole range
    /// (0 and 1 included): the outputs and the state of the position-by-position rule.
    #[test]
    fn blocks_compute_the_recurrence() {
        let devices: &[Device] = if tensor::gpu_available() {
            &[Device::Cpu, Device::Default]
        } else {
            &[Device::Cpu]
        };
        let (hk, hv, dk, dv) = (2, 4, 32, 64);
        for &device in devices {
            use_device(device);
            for len in [1, 9, 32, 33, 130, 513] {
                for (decays, gates) in [
                    ((0.0, 1.0), (0.0, 1.0)),
                    ((0.98, 1.0), (0.5, 1.0)),
                    ((0.0, 0.0), (1.0, 1.0)),
                    ((1.0, 1.0), (1.0, 1.0)),
                ] {
                    let mut seed = 5 + len as u64;
                    let unit = |x: Array| {
                        let x = fast::rms_norm(&x, None, 1e-6).unwrap();
                        let scale = tensor::scalar((dk as f32).powf(-0.5), Dtype::Float32).unwrap();
                        tensor::multiply(&x, &scale).unwrap()
                    };
                    let q = unit(noise(&mut seed, &[1, len, hk, dk], -1.0, 1.0));
                    let k = unit(noise(&mut seed, &[1, len, hk, dk], -1.0, 1.0));
                    let v = noise(&mut seed, &[1, len, hv, dv], -1.0, 1.0);
                    let g = noise(&mut seed, &[1, len, hv], decays.0, decays.1);
                    let beta = noise(&mut seed, &[1, len, hv], gates.0, gates.1);
                    let start = noise(&mut seed, &[1, hv, dv, dk], -0.5, 0.5);
                    let (y, state) = gated_delta(&q, &k, &v, &g, &beta, &start).unwrap();
                    let (want_y, want) = fast::gated_delta(&q, &k, &v, &g, &beta, &start).unwrap();
                    let what = format!("{device:?} {len} positions, decays {decays:?}");
                    let (dy, ds) = (worst(&y, &want_y), worst(&state, &want));
                    assert!(dy < 2e-4 && ds < 2e-4, "{what}: y {dy}, state {ds}");
                }
            }
        }
    }
}
