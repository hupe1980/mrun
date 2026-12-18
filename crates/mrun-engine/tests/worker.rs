//! CPU and Metal controls adapted from Nuvec’s mrun attention exercise.
#![cfg(feature = "engine")]
use mrun_engine::{
    engine::CancelToken,
    state::LayerKv,
    tensor::{self, Array, fast},
};
use nuvec::{Device, default_stream, with_stream};

// Each request owns its cache. A failed or cancelled call drops all handles.
// The two layouts both have 1024 KV channels. At 16 positions a single
// zero-filled tensor crosses Nuvec's lazy 64 KiB fill threshold.
const LIMIT: u64 = 4 * 65536;

fn request(
    (heads, kv, width): (i32, i32, i32),
    chunks: &[i32],
    cancel: &CancelToken,
    after_write: impl Fn(),
    tag: f32,
) -> tensor::Result<Option<Vec<f32>>> {
    if cancel.is_cancelled() {
        return Ok(None);
    }
    let mut cache = LayerKv::bounded_f32(kv as u32, width as u32, 16, LIMIT)?;
    let mut result = Vec::new();
    let mut offset = 0;
    for &len in chunks {
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let shape = [1, kv, len, width];
        let k = Array::try_from_f32(&vec![1.; (kv * len * width) as usize], &shape)?;
        let tags: Vec<_> = (0..kv * len)
            .flat_map(|i| {
                let position = offset + i % len;
                std::iter::repeat_n(tag + (i / len * 7 + position) as f32, width as usize)
            })
            .collect();
        let v = Array::try_from_f32(&tags, &shape)?;
        let (keys, values) = cache.update(&k, &v, offset)?;
        tensor::eval(&[&keys, &values])?;
        after_write();
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let q = Array::try_from_f32(
            &vec![1.; (heads * len * width) as usize],
            &[1, heads, len, width],
        )?;
        let mask = if len == 1 {
            fast::Mask::None
        } else {
            fast::Mask::Causal
        };
        let y = fast::scaled_dot_product_attention(&q, &keys, &values, 0.125, mask, 512 << 20)?
            .to_vec_f32()?;
        assert_eq!(y.len(), (heads * len * width) as usize);
        // Return token-major values so the chunked and one-shot runs align.
        for t in 0..len {
            for h in 0..heads {
                let i = ((h * len + t) * width) as usize;
                let row = &y[i..i + width as usize];
                let mean = tag + (h / (heads / kv) * 7) as f32 + (offset + t) as f32 * 0.5;
                assert!(row.iter().all(|&x| (x - mean).abs() < 1e-5));
                result.extend_from_slice(row);
            }
        }
        offset += len;
    }
    Ok(Some(result))
}

/// Independent analytic answer. One selected feature per group in the small
/// cases and eight spread over the full K dimension for the Qwen3 key shape.
fn projection(k: usize, n: usize, tokens: usize) -> tensor::Result<()> {
    let groups = k / 64;
    let code = |o: usize, j: usize| ((o * 7 + j * 3 + j / 8) % 16) as u32;
    let scale = |i: usize| if i.is_multiple_of(2) { 0.125 } else { -0.125 };
    let bias = |i: usize| (i % 5) as f32 * 0.25 - 0.5;
    let packed = (0..n * k / 8)
        .map(|w| {
            let (o, start) = (w / (k / 8), w * 8 % k);
            (0..8).fold(0u32, |v, j| v | (code(o, start + j) << (j * 4)))
        })
        .collect::<Vec<_>>();
    let scales: Vec<_> = (0..n * groups).map(scale).collect();
    let biases: Vec<_> = (0..n * groups).map(bias).collect();
    let mut x = vec![0.; tokens * k];
    let mut expected = vec![0.; tokens * n];
    let selected = groups.min(8);
    for t in 0..tokens {
        for p in 0..selected {
            let g = p * (groups - 1) / (selected - 1).max(1);
            let j = g * 64 + (p * 11 + t * 7 + 7) % 64;
            let a = if (p + t).is_multiple_of(2) { 1. } else { -1. };
            x[t * k + j] = a;
            for o in 0..n {
                let i = o * groups + g;
                expected[t * n + o] += a * (code(o, j) as f32 * scale(i) + bias(i));
            }
        }
    }
    let w = Array::try_from_u32(&packed, &[n as i32, (k / 8) as i32])?;
    for dtype in [tensor::Dtype::Float32, tensor::Dtype::Bfloat16] {
        let float =
            |data: &[f32], shape: &[i32]| tensor::astype(&Array::try_from_f32(data, shape)?, dtype);
        let shape = [n as i32, groups as i32];
        let q = tensor::Quantized::new(
            w.clone(),
            float(&scales, &shape)?,
            Some(float(&biases, &shape)?),
            64,
            4,
        )?;
        let a = float(&x, &[1, tokens as i32, k as i32])?;
        let y = tensor::quantized_matmul(&a, &q)?;
        assert_eq!(y.dtype(), dtype);
        assert_eq!(y.shape(), [1, tokens as i32, n as i32]);
        assert_eq!(y.to_vec_f32()?, expected);
        assert_eq!(tensor::quantized_matmul(&a, &q)?.to_vec_f32()?, expected);
    }
    Ok(())
}

fn refusal() {
    assert!(LayerKv::bounded_f32(8, 128, 16, LIMIT - 1).is_err());
    assert!(LayerKv::bounded_f32(u32::MAX, u32::MAX, 16, u64::MAX).is_err());
    assert!(LayerKv::bounded_f32(0, 128, 16, LIMIT).is_err());
    assert!(Array::try_from_f32(&[1.], &[2]).is_err());
    let mut cache = LayerKv::bounded_f32(1, 2, 2, 64).unwrap();
    let a = Array::try_from_f32(&[3., 4.], &[1, 1, 1, 2]).unwrap();
    let b = Array::try_from_f32(&[5., 6.], &[1, 1, 1, 2]).unwrap();
    let bad = Array::try_from_f32(&[9.], &[1]).unwrap();
    use mrun_engine::state::SeqState;
    let dtype = tensor::Dtype::Float32;
    assert!(
        LayerKv::zeroed(1, 2, 2, tensor::Dtype::Uint32)
            .unwrap_err()
            .0
            .contains("use float16")
    );
    assert!(LayerKv::zeroed(u32::MAX, 2, 2, dtype).is_err());
    assert!(LayerKv::zeroed(i32::MAX as u32, i32::MAX as u32, 2, dtype).is_err());
    let mut state = SeqState::new(&[false], 1, 2, dtype);
    state.resize(0, 2).unwrap();
    state.layers[0].kv().unwrap().update(&a, &a, 0).unwrap();
    assert!(state.resize(1, 0).is_err());
    assert!(state.resize(3, 3).is_err());
    assert!(state.resize(1, u32::MAX).is_err());
    assert!(state.detach(2, 1, 2).is_err());
    assert!(state.detach(1, 3, 2).is_err());
    assert!(state.detach(1, 2, 0).is_err());
    for (layers, width, at) in [(2, 2, 1), (1, 3, 1), (1, 2, 2)] {
        let mut other = SeqState::new(&vec![false; layers], 1, width, dtype);
        other.resize(0, 1).unwrap();
        assert!(state.attach(at, other.detach(0, 1, 0).unwrap(), 2).is_err());
    }
    assert_eq!(state.capacity(), 2);
    let tail = state.detach(0, 1, 0).unwrap();
    state.attach(0, tail, 2).unwrap();
    let (keys, values) = state.layers[0].kv().unwrap().update(&b, &b, 1).unwrap();
    for x in [keys, values] {
        assert_eq!(x.to_vec_f32().unwrap(), [3., 4., 5., 6.]);
    }
    cache.update(&a, &a, 0).unwrap();
    let wrong = Array::try_from_f32(&[1., 2.], &[1, 2, 1, 1]).unwrap();
    assert!(cache.update(&wrong, &wrong, 0).is_err());
    for offset in [-1, 2, i32::MAX] {
        assert!(cache.update(&b, &b, offset).is_err());
    }
    assert!(cache.update(&bad, &bad, 0).is_err());
    assert!(cache.update(&a, &bad, 0).is_err());
    let (keys, values) = cache.update(&b, &b, 1).unwrap();
    for x in [keys, values] {
        assert_eq!(x.to_vec_f32().unwrap(), [3., 4., 5., 6.]);
    }
}

/// Check the adapter's upload, narrowing and readback together. Equality on
/// floats would hide a negative value rounded to negative zero.
#[test]
fn bf16_cast_preserves_subnormals_and_rounds_ties_to_even() {
    let cases = [
        (0x0000_7fff, 0x0000_0000),
        (0x0000_8000, 0x0000_0000),
        (0x0000_8001, 0x0001_0000),
        (0x0001_8000, 0x0002_0000),
        (0x007f_8000, 0x0080_0000),
        (0x8000_8000, 0x8000_0000),
        (0x8001_0000, 0x8001_0000),
        (0x3f80_8000, 0x3f80_0000),
    ];
    let inputs = cases.map(|(bits, _)| f32::from_bits(bits));
    let expected = cases.map(|(_, bits)| bits);
    let mut devices = vec![Device::cpu()];
    if tensor::metal_available() {
        devices.push(Device::gpu(0));
    }
    for device in devices {
        with_stream(device, || {
            let input = Array::try_from_f32(&inputs, &[1, 1, inputs.len() as i32]).unwrap();
            let narrowed = tensor::astype(&input, tensor::Dtype::Bfloat16).unwrap();
            tensor::eval(&[&narrowed]).unwrap();
            let bits: Vec<_> = narrowed
                .to_vec_f32()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(bits, expected, "{device:?}");
        });
    }
}

#[test]
fn cached_attention() {
    let previous = default_stream();
    let mut devices = vec![Device::cpu()];
    if tensor::metal_available() {
        devices.push(Device::gpu(0));
    }
    for worker in devices {
        with_stream(worker, || {
            assert_eq!(tensor::on_gpu(), worker != Device::cpu());
            assert_eq!(
                tensor::numerics().gpu_arch == "cpu",
                worker == Device::cpu()
            );
            refusal();
            for (k, n, tokens) in [(64, 5, 1), (320, 5, 3), (4096, 1024, 1)] {
                projection(k, n, tokens).unwrap();
            }
            for layout in [(32, 8, 128), (16, 4, 256)] {
                let token = CancelToken::new();
                assert!(
                    request(layout, &[4, 3], &token, || token.cancel(), 1000.)
                        .unwrap()
                        .is_none()
                );
                assert!(
                    request(layout, &[1], &token, || panic!("cancelled write"), 0.)
                        .unwrap()
                        .is_none()
                );
                let last = CancelToken::new();
                assert!(
                    request(layout, &[7], &last, || last.cancel(), 1000.)
                        .unwrap()
                        .is_none()
                );
                let run = |chunks: &[i32]| {
                    request(layout, chunks, &CancelToken::new(), || {}, 0.)
                        .unwrap()
                        .unwrap()
                };
                let chunked = run(&[4, 2, 1]);
                let whole = run(&[7]);
                assert_eq!(whole.len(), chunked.len());
                assert!(whole.iter().zip(chunked).all(|(a, b)| (a - b).abs() < 1e-5));
            }
        });
    }
    assert_eq!(previous, default_stream());
}

#[test]
fn refused_worker_preserves_stream_before_loading_weights() {
    use mrun_engine::{LoadOptions, NuvecEngine, NuvecLoadError};
    let previous = default_stream();
    for backend in [tensor::Backend::Cuda, tensor::Backend::Cpu] {
        let result = NuvecEngine::load(
            std::path::Path::new("missing-checkpoint"),
            LoadOptions {
                backend,
                ..Default::default()
            },
        );
        match backend {
            tensor::Backend::Cuda => {
                assert!(matches!(result, Err(NuvecLoadError::Tensor(e)) if e.0.contains("CUDA")))
            }
            _ => assert!(matches!(result, Err(NuvecLoadError::Config { .. }))),
        }
        assert_eq!(previous, default_stream());
    }
}

#[test]
fn workers_keep_independent_streams() {
    if !tensor::metal_available() {
        return;
    }
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for device in [Device::cpu(), Device::gpu(0)] {
            let barrier = &barrier;
            scope.spawn(move || {
                with_stream(device, || {
                    barrier.wait();
                    assert_eq!(default_stream().device, device);
                    assert_eq!(
                        tensor::numerics().gpu_arch == "cpu",
                        device == Device::cpu()
                    );
                    refused_worker_preserves_stream_before_loading_weights();
                });
            });
        }
    });
}

/// Check a real affine matrix against an independent low-nibble-first unpack.
/// Run alone because Nuvec's kernel profile and allocator counters are process-wide.
#[test]
#[ignore = "requires pinned Qwen3-0.6B-4bit, Metal and NUVEC_PROFILE=1"]
fn pinned_qwen3_projection() {
    use nuvec::metal::profile;
    use sha2::{Digest, Sha256};
    use std::{io::Read, path::PathBuf};
    const REV: &str = "73e3e38d981303bc594367cd910ea6eb48349da8";
    const SHA: &str = "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2";
    const PREFIX: &str = "model.layers.0.self_attn.k_proj.";
    let dir =
        PathBuf::from(std::env::var_os("QWEN3_TEST_SNAPSHOT").expect("set QWEN3_TEST_SNAPSHOT"));
    assert_eq!(dir.file_name().unwrap(), REV);
    let path = dir.join("model.safetensors");
    let mut file = std::fs::File::open(&path).unwrap();
    let mut hash = Sha256::new();
    let mut block = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut block).unwrap();
        if n == 0 {
            break;
        }
        hash.update(&block[..n]);
    }
    use std::fmt::Write;
    let mut digest = String::new();
    for byte in hash.finalize() {
        write!(digest, "{byte:02x}").unwrap();
    }
    assert_eq!(digest, SHA);
    assert!(
        tensor::metal_available() && profile::enabled(),
        "requires Metal and NUVEC_PROFILE=1"
    );
    for device in [Device::cpu(), Device::gpu(0)] {
        with_stream(device, || {
            let mut arrays: std::collections::HashMap<_, _> =
                tensor::load_safetensors_filtered(&path, |name| name.starts_with(PREFIX))
                    .unwrap()
                    .into_iter()
                    .collect();
            let mut take = |key: &str| arrays.remove(&format!("{PREFIX}{key}")).unwrap();
            let (w, s, b) = (take("weight"), take("scales"), take("biases"));
            assert_eq!(w.shape(), [1024, 128]);
            assert_eq!(s.shape(), [1024, 16]);
            assert_eq!(b.shape(), s.shape());
            let dtype = tensor::Dtype::Bfloat16;
            assert_eq!(
                (w.dtype(), s.dtype(), b.dtype()),
                (tensor::Dtype::Uint32, dtype, dtype)
            );
            let words = w.to_vec_u32().unwrap();
            let scales = s.to_vec_f32().unwrap();
            let biases = b.to_vec_f32().unwrap();
            for dtype in [tensor::Dtype::Float32, tensor::Dtype::Bfloat16] {
                let q = tensor::Quantized::new(
                    w.clone(),
                    tensor::astype(&s, dtype).unwrap(),
                    Some(tensor::astype(&b, dtype).unwrap()),
                    64,
                    4,
                )
                .unwrap();
                let mut x = vec![0.; 1024 * 8];
                let mut reference = Vec::new();
                for t in 0..8 {
                    let j = (t * 15 / 7) * 64 + 56 + t;
                    x[t * 1024 + j] = 1.;
                    for o in 0..1024 {
                        let i = o * 16 + j / 64;
                        let code = (words[o * 128 + j / 8] >> (4 * (j % 8))) & 15;
                        let product = scales[i] * code as f32;
                        let rounded = |x: f32| {
                            let bits = x.to_bits();
                            f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
                        };
                        // CPU rounds the product before addition. Metal uses a fused affine operation.
                        reference.push(if dtype == tensor::Dtype::Float32 {
                            product + biases[i]
                        } else {
                            let p = if device == Device::cpu() {
                                rounded(product)
                            } else {
                                product
                            };
                            rounded(p + biases[i])
                        });
                    }
                }
                assert_eq!(q.bytes().unwrap(), 1024 * (128 * 4 + 32 * dtype.size()));
                if device == Device::cpu() && dtype == tensor::Dtype::Float32 {
                    // Preserve batch and token axes. A full dense restore alone would
                    // need 4 MiB on the shared allocator of this Metal-capable host.
                    let token = Array::try_from_f32(&x[..1024], &[1, 1, 1024]).unwrap();
                    let before = tensor::memory::active_allocated();
                    tensor::memory::reset_peak();
                    for _ in 0..2 {
                        let y = tensor::quantized_matmul(&token, &q).unwrap();
                        assert_eq!(y.shape(), [1, 1, 1024]);
                        assert_eq!(y.to_vec_f32().unwrap(), reference[..1024]);
                    }
                    let peak = tensor::memory::peak_allocated().saturating_sub(before);
                    println!("CPU float32 single token added peak {peak} bytes");
                    assert!(peak < 4 << 20);
                }
                let input =
                    tensor::astype(&Array::try_from_f32(&x, &[8, 1024]).unwrap(), dtype).unwrap();
                let expected = reference;
                tensor::eval(&[&input]).unwrap();
                let start = tensor::memory::active_allocated();
                tensor::memory::reset_peak();
                profile::reset();
                for _ in 0..2 {
                    let actual = tensor::quantized_matmul(&input, &q)
                        .unwrap()
                        .to_vec_f32()
                        .unwrap();
                    assert_eq!(actual.len(), expected.len());
                    let mismatches = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
                    assert_eq!(mismatches, 0, "{device:?} {dtype:?}");
                }
                let kernels = profile::report();
                let peak = tensor::memory::peak_allocated().saturating_sub(start);
                println!(
                    "{device:?} {dtype:?} {:?} {REV} {SHA} added peak {peak} bytes, kernels {kernels:?}",
                    tensor::numerics()
                );
                assert!(peak <= 16 << 20);
                if device != Device::cpu() {
                    assert!(
                        kernels
                            .iter()
                            .any(|(name, n, _)| name.starts_with("nuvec_affine_qmv_") && *n == 2)
                    );
                }
            }
        });
    }
}

#[test]
fn tails_cannot_cross_worker_backends() {
    use mrun_engine::state::SeqState;
    if !tensor::metal_available() {
        return;
    }
    for (from, to) in [
        (Device::cpu(), Device::gpu(0)),
        (Device::gpu(0), Device::cpu()),
    ] {
        let new = || SeqState::new(&[false], 1, 2, tensor::Dtype::Float32);
        let (mut original, tail) = with_stream(from, || {
            let mut state = new();
            state.resize(0, 1).unwrap();
            let tail = state.detach(0, 1, 0).unwrap();
            (state, tail)
        });
        with_stream(to, || {
            assert!(original.resize(0, 1).is_err());
            let mut other = new();
            assert!(other.attach(0, tail, 1).is_err());
            assert_eq!(other.capacity(), 0);
        });
    }
}

/// Nuvec 0.20 single-row path. Unlike a uniform input this detects permutations
/// within a word, between words, and across the two affine groups.
#[test]
fn packed_single_row_preserves_code_order() {
    for backend in ["cpu", "metal"] {
        if backend == "metal" && !tensor::metal_available() {
            continue;
        }
        with_stream(Device::from_backend(backend).unwrap(), || {
            let code = |i: u32| (i + i / 8) % 16;
            let words: Vec<_> = (0..128)
                .step_by(8)
                .map(|i| (0..8).fold(0, |word, j| word | (code(i + j) << (4 * j))))
                .collect();
            let x: Vec<_> = (1..=128).map(|i| i as f32).collect();
            let input = Array::try_from_f32(&x, &[1, 1, 128]).unwrap();
            let product = |packed: &[u32]| {
                let w = tensor::Quantized::new(
                    Array::try_from_u32(packed, &[1, 16]).unwrap(),
                    Array::try_from_f32(&[0.5, 0.25], &[1, 2]).unwrap(),
                    Some(Array::try_from_f32(&[-1., 2.], &[1, 2]).unwrap()),
                    64,
                    4,
                )
                .unwrap();
                assert_eq!(w.bytes().unwrap(), 80);
                let out = tensor::quantized_matmul(&input, &w).unwrap();
                assert_eq!(out.shape(), [1, 1, 1]);
                out.to_vec_f32().unwrap()[0]
            };
            assert_eq!(product(&words), 29932.);
            let mut swapped = words.clone();
            swapped.swap(0, 1);
            assert_eq!(product(&swapped), 29708.);
            let mut groups = words.clone();
            groups.rotate_left(8);
            assert_eq!(product(&groups), 29372.);
            let reversed: Vec<_> = words
                .iter()
                .map(|w| (0..8).fold(0, |a, j| (a << 4) | ((w >> (4 * j)) & 15)))
                .collect();
            assert_eq!(product(&reversed), 29940.);
        });
    }
}

#[cfg(not(all(target_os = "linux", feature = "cuda")))]
#[test]
fn unsupported_cuda_probe_leaves_stream_unchanged() {
    let previous = default_stream();
    assert!(Device::from_backend("cuda").is_err());
    assert!(nuvec::memory::cuda_device_info().is_err());
    assert_eq!(default_stream(), previous);
}
