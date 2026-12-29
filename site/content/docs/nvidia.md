+++
title = "NVIDIA GPUs"
description = "Run local models with mrun on an NVIDIA GPU under Linux: requirements, installation, memory, choosing a GPU and measured speeds."
weight = 55
+++

On Linux, mrun runs models on an NVIDIA GPU with the same commands as on a Mac: `serve`, `launch`,
`run` and `ui`. It needs the NVIDIA driver, but not the CUDA toolkit.

## Requirements

- Linux on x86-64 or arm64.
- An NVIDIA GPU of the Ampere generation or newer (compute capability 8.0) with driver 535 or newer.
- Enough GPU memory for the model: `mrun ls` shows what fits. Qwen3.6-35B-A3B in 4 bits has
  18.2 GiB of weights, so it needs a 32 GB GPU for long agent sessions.

## Install

```sh
brew install hupe1980/tap/mrun
mrun doctor          # names the GPU, or why it is not used
mrun launch claude-code
```

[Getting started](@/docs/getting-started.md#install) has the command for systems without Homebrew.

There is nothing to switch on. mrun opens the driver when it starts and uses the GPU if it is ready,
else the CPU, which is slow. `mrun ui` opens the window's page in your browser.

## Choose a GPU

mrun uses one GPU, the first visible one. To pick another, copy its id from `nvidia-smi -L`:

```sh
CUDA_VISIBLE_DEVICES=GPU-… mrun serve --detach
```

An empty value hides every GPU, so mrun runs on the CPU.

## Memory

The [budget](@/docs/memory.md) comes from the GPU's memory, not the computer's:

```text
budget = min(95 % of the GPU's memory, free GPU memory − 512 MiB)
```

Where the GPU and the system share one memory, as on DGX Spark, mrun leaves the system its share, as on
a Mac.

If another program takes GPU memory while mrun runs, the driver can move data to the computer's
memory. Replies then get slower, not wrong.

## Differences from a Mac

- The same prompt can give other text than on a Mac, because the arithmetic differs. On one machine,
  replies from reused prompts are identical to recomputed ones, as [everywhere](@/docs/prefix-cache.md).
- A Linux computer cannot join a [Mac pool](@/docs/pool.md).
- To use a GPU you do not own, see [`mrun cloud`](@/docs/cloud.md), which runs vLLM.

## Tested on

An NVIDIA L40S (48 GB, driver 595), with 4-bit models. All engine tests passed, and replies from reused
prompts matched recomputed ones bit for bit. For another GPU, a
[hardware report](https://github.com/hupe1980/mrun/blob/main/CONTRIBUTING.md#hardware-reports) helps.

Claude Code 2.1.358, Codex 0.180.0 and OpenCode 1.19.6 each passed 30 of 30 coding tasks with Qwen3.6, all
three working at the same time. A task took 26 to 29 seconds (median). Codex ran without its own sandbox,
which that container did not allow.

Tokens per second for one request:

| Model | Reads a prompt of 1,024 | 8,192 | 32,768 | Writes after 1,024 | 8,192 | 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 8,696 | 9,265 | 5,573 | 133 | 111 | 72 |
| Qwen3.5-4B | 10,999 | 11,934 | – | 161 | 155 | – |
| Qwen3.6-35B-A3B | 2,501 | 2,701 | 2,501 | 100 | 104 | 102 |

## The GPU is not used

`mrun doctor` names the cause under `gpu-kernels`.

| It says | What to do |
| --- | --- |
| no NVIDIA GPU is visible | Install the driver. Give a container access to the GPU (`docker run --gpus all`). Check `CUDA_VISIBLE_DEVICES` |
| the NVIDIA GPU cannot be used | Check the driver version and the GPU generation with `nvidia-smi` |
| gpu-kernels is fine, but memory is short | Stop other programs that use the GPU; `nvidia-smi` lists them |
