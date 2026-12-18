# mrun-engine

Model loading, memory budgeting and the inference API for [mrun](https://github.com/hupe1980/mrun).
The `engine` feature runs Qwen3 and Qwen3.5 families, including MoE variants and Qwen3.5 vision, on Apple Silicon.

## Features

| Feature | What it adds |
|---|---|
| (none, the default here) | The contract, identity, budget and registry only. Used by the engine-independent build and the Linux agent. |
| `engine` | The Apple Silicon engine on [nuvec](https://crates.io/crates/nuvec), a pure-Rust port of MLX. Enabled by the default `mrun` build. |
| `cuda` | Enables the Nuvec CUDA build for worker experiments. Full CUDA model loads are refused before reading weights. |
| `test-support` | Tiny random-weight checkpoints for tests (with a backend). |

Choose a worker with `LoadOptions.backend` (Auto, CPU, Metal or CUDA). Auto uses the
available local backend. The engine pins [Nuvec 0.21.0](https://github.com/hupe1980/nuvec/releases/tag/v0.21.0).
Explicit CPU and Metal requests use `Device::from_backend`. Metal packaging comes from the
same dependency. The CUDA capacity query reports total memory. CUDA model loading is disabled.
`Quantized::bytes()` returns a checked logical size. Budget allocator overhead and temporary
buffers separately. Handle upload errors from
`Array::try_from_f32`, `try_from_u32`, `try_from_u8` and `try_from_bool` at the call site.
Run `cargo test --locked -p mrun-engine --features engine --test worker --test worker_memory --test load_refusal`
for worker selection, allocation recovery and checkpoint integrity. Keep the memory test in its
own process because it changes the shared allocator limit. For kernel dispatch counts, run
the [pinned projection](../../site/content/docs/benchmarks.md#verify-a-packed-projection-on-apple-silicon) separately.
Invalid cache move ranges and incompatible tails are rejected before moving any layer.
After a backend failure during a move, reset the engine before resuming.

`Engine::verify` returns `Verification`. Read `tokens` for the accepted prefix and
final sample. `checked` counts the draft positions checked, and `rows` records the
actual batched width or `None` on a serial fallback.

## Building with `engine`

On macOS, nuvec compiles its Metal kernels into the binary when Xcode's Metal toolchain is present
(`xcodebuild -downloadComponent MetalToolchain`). Without it they are compiled at first start, and
`mrun doctor` warns.

## License

MIT OR Apache-2.0, like mrun.
