# mrun-engine

Model loading, memory budgeting and the inference API for [mrun](https://github.com/hupe1980/mrun).
The `engine` feature runs Qwen3 and Qwen3.5 families, including MoE variants and Qwen3.5 vision, on Apple Silicon
and on NVIDIA GPUs under Linux.

## Features

| Feature | What it adds |
|---|---|
| (none, the default here) | The contract, identity, budget and registry only. Used by the engine-independent build and the Linux agent. |
| `engine` | The engine on [nuvec](https://crates.io/crates/nuvec), a pure-Rust port of MLX. Enabled by the default `mrun` build. |
| `test-support` | Tiny random-weight checkpoints for tests (with a backend). |

`LoadOptions.backend` selects the device: Auto, CPU, Metal or CUDA. Auto uses the GPU when it is ready,
else the CPU. An explicit device that is not ready is an error. CUDA is in every Linux build and needs
only the NVIDIA driver.

## Using it

- `Quantized::bytes()` is the logical size. Budget allocator overhead and temporary buffers separately.
- `Array::try_from_f32`, `try_from_u32`, `try_from_u8` and `try_from_bool` return upload errors.
- `Engine::verify` returns a `Verification`: `tokens` is the accepted prefix and the final sample,
  `checked` counts the draft positions checked, and `rows` is the batched width, `None` when it ran one
  token at a time.
- Invalid moves of cached ranges are refused before any layer moves. After a device error during a
  move, reset the engine.

## Building with `engine`

On macOS, nuvec compiles its Metal kernels into the binary when Xcode's Metal toolchain is present
(`xcodebuild -downloadComponent MetalToolchain`). Without it they are compiled at first start, and
`mrun doctor` warns.

## License

MIT OR Apache-2.0, like mrun.
