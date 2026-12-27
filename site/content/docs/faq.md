+++
title = "FAQ"
description = "Answers about mrun: running Claude Code with a local model, supported hardware and models, privacy and other local servers."
weight = 120
+++

## What is mrun?

mrun is a free, open-source program that runs AI models on your own computer, for chat and for coding
agents such as Claude Code, Codex and OpenCode. It runs on Macs with Apple Silicon and on Linux with an
NVIDIA GPU. It is one binary with a server, a terminal chat and a window.

## How do I install mrun?

On a Mac, `brew install hupe1980/tap/mrun`. On Linux, `cargo install mrun`. See
[Getting started](@/docs/getting-started.md).

## Can I use Claude Code with a local model?

Yes. `mrun launch claude-code` starts Claude Code with a model on your computer, for that session only.
It downloads the model and starts the server if needed. `mrun launch codex` and `mrun launch opencode`
do the same for Codex and OpenCode. See [Clients](@/docs/clients.md).

## Can I chat without a coding agent?

Yes. Open `mrun ui` and choose [Chat](@/docs/ui.md#chat), or run `mrun run` in the
terminal. After downloading a model, you can chat locally without an API key.

## How is mrun different from Ollama, LM Studio, llama.cpp or other MLX servers?

mrun serves Chat Completions, Anthropic Messages and Responses on one local port.
It shows how many tokens each turn reused, where reuse stopped and whether a prompt
fits the startup memory budget. Cached state lasts for the server session.
[Compare servers on your workload](@/docs/benchmarks.md).

## Does the prefix cache change the model's output?

With the same model, tokens and chunk schedule, a cache hit must match recomputation.
Disabling the cache can change the chunk schedule and floating-point rounding.
[How exact reuse works](@/docs/prefix-cache.md#exactness)

## Does speculative decoding change the output?

The model verifies each proposal against ordinary decoding using the same random draws.
Drafting can save time or add overhead. [Compare both](@/docs/benchmarks.md#compare-two-settings).

## Which models are supported?

`qwen3.5` (Qwen3.5-9B, a preview) and `qwen3.6` (Qwen3.6-35B-A3B); each computer gets the largest one
that leaves at least 64K tokens of context. Qwen3-8B and the Qwen3-Coder family load by repository
id. See [Models](@/docs/models.md). Larger models run on a rented GPU with
[`mrun cloud`](@/docs/cloud.md).

## What does my Mac need?

Apple Silicon (M1 or later), macOS 15 or newer and 16 GB or more. With 48 GB, Qwen3.6 gets its
full 262K context; on a 16 GB Mac, Qwen3.5-9B ([Smaller Macs](@/docs/memory.md#smaller-macs)).
`mrun ls` shows what each alias gets on your Mac.

## Which hardware has mrun been tested on?

A Mac with M4 Pro and 48 GB, and an NVIDIA L40S. Smaller Macs are simulated by lowering the memory
budget. That shows what fits, but not the speed of another chip. A
[hardware report](https://github.com/hupe1980/mrun/blob/main/CONTRIBUTING.md#hardware-reports) from your
computer helps.

## Can I use GGUF files?

No. mrun runs MLX-format models from Hugging Face, such as those published by mlx-community.

## Do MCP servers and skills work?

Yes. Your coding agent manages its tools and skills. In mrun Chat, **Add skill** imports a local
`SKILL.md` as user instructions. MCP servers and permissions are configured separately. See
[MCP and skills](@/docs/mcp-and-skills.md).

## Does it run on Linux, Windows or NVIDIA GPUs?

It runs on Linux with an NVIDIA GPU of the Ampere generation or newer, without the CUDA toolkit
([NVIDIA GPUs](@/docs/nvidia.md)). Without a supported GPU, models run on the CPU, which is slow.
Windows is not supported. To rent a GPU, use
[`mrun cloud`](@/docs/cloud.md).

## Can several agents use it at once?

Yes. Two requests run at once by default (up to four with `--lanes 4`), each bit-identical to
running alone: a title or subagent streams while the main turn reads its prompt, and side requests
start first. More requests wait in the queue; streaming requests never time out while they wait.
Each lane keeps its conversation, and the prefix cache keeps the others as branches.

## Does mrun send any data anywhere?

Local inference stays on your computer and works offline once weights are available.
Model downloads, connected agents and network tools can contact external services.
A [Mac pool](@/docs/pool.md) sends prompts to the host. [Remote GPU](@/docs/cloud.md)
sends them to RunPod. Both require opting in. Recording a trace saves prompts locally.

## How good is a local model compared to a frontier API?

The supported models are much smaller than frontier models; judge them on your own tasks. mrun
measures whether each client completes scripted tasks with each model (the
[client gate](@/docs/clients.md#client-gate)).

## What license is mrun under?

MIT or Apache-2.0, at your option. Model weights keep their own licenses.
