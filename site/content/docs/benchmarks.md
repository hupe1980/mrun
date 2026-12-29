+++
title = "Benchmarks"
description = "Measure time to first token, session time and speed of mrun and other local LLM servers with real coding-agent sessions."
weight = 100
+++

`mrun bench` measures how long a coding agent waits for each reply. It replays recorded agent
sessions against mrun and other local servers, each with its prompt cache on.

## Run a benchmark

```sh
mrun bench --suite synthetic
mrun bench --suite agent --trace ./traces/
mrun bench --compare --trace ./traces/ \
  --system mrun=http://127.0.0.1:8484 \
  --system llama.cpp=http://127.0.0.1:9931,model=qwen3.6
mrun bench --suite agent --compare --replies own --trace ./traces/
```

| Flag | Meaning |
| --- | --- |
| `--suite <SUITE>` | `agent`, `synthetic`, `cancel` or `all` (default) |
| `--trace <FILE\|DIR>` | Agent trace; required for the agent suite (repeatable) |
| `--system <SPEC>` | `NAME=URL[,apis=chat+messages+responses][,model=M][,profile=P]` (default: mrun at `http://127.0.0.1:8484`) |
| `--compare` | Benchmark several systems one at a time (without `--system`: every bundled profile) |
| `--replies <MODE>` | Whose replies the replayed history holds: `recorded` (default) or `own` ([own replies](#own-replies)) |
| `--reps <N>` | Repetitions; raises the per-suite minimums |
| `--out <DIR>` | Output directory (default `./mrun-bench/<timestamp>`) |

Results are written as `result.json` (versioned schema) and `report.md`.

## Suites

| Suite | Measures |
| --- | --- |
| `agent` | Replays agent sessions turn by turn: time to first token per turn, session time, and from a separate natural-stop pass the quality signals (malformed tool calls, empty replies). For mrun also each turn's cache miss cause and the message where reuse stopped |
| `synthetic` | Prefill and decode speed at 1K, 8K and 32K tokens and the largest context every compared server supports, each prompt starting with a nonce so no cache can serve it |
| `cancel` | mrun only: time from a disconnect until the next request's first byte |

Free memory, swap, power source, Low Power Mode and thermal state are recorded before each server
runs.

The agent suite needs a trace. The repository has
[recorded Codex and OpenCode sessions](https://github.com/hupe1980/mrun/tree/main/crates/mrun/bench/traces)
to start with; you can also [record your own](#your-own-traces).

## Results

Tokens per second for one request on a Mac with M4 Pro and 48 GB, 4-bit models, without speculative decoding:

| Model | Reads a prompt of 1,024 | 8,192 | 32,768 | Writes after 1,024 | 8,192 | 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 454 | 464 | 407 | 47 | 46 | 39 |
| Qwen3.6-35B-A3B | 993 | 935 | 670 | 87 | 82 | 69 |

[Speculative decoding](@/docs/how-it-works.md#speculative-decoding) helps most where a reply copies from
the prompt, as edits do. On the same Mac, against plain decoding:

| Reply | Qwen3.5-9B, DFlash drafter | Qwen3.6-35B-A3B, prompt lookup |
| --- | ---: | ---: |
| Code copied with one change | 2.04× | 1.47× |
| New code | 1.18× | 0.98× |
| Prose | 1.03× | 1.00× |
| Short arithmetic answer | 1.73× | 1.00× |

For speeds on an NVIDIA GPU, see [NVIDIA GPUs](@/docs/nvidia.md#tested-on). For how often each
coding agent finishes its tasks, see the [client gate](@/docs/clients.md#client-gate).

To add your computer, send a
[hardware report](https://github.com/hupe1980/mrun/blob/main/CONTRIBUTING.md#hardware-reports).

## Method

- **Same prompts for everyone.** By default (`--replies recorded`) recorded requests are sent in
  order, unchanged except for the output limit and streaming, so every server sees byte-identical
  prompts. [Own replies](#own-replies) replay the session as a live agent would.
- **Same work per turn.** In the timing pass each turn generates as many tokens as the recorded
  reply (ignoring end-of-sequence where the server supports it); time to first token is taken at
  the first content event, not at pings or keepalives.
- **Quality from a separate pass.** Quality signals come from one natural-stop replay with the
  client's own output limit (4,096 tokens when the recording named none).
- **Whole sessions or nothing.** A session with any failed or truncated turn is excluded and
  listed with the reason.
- **Truncation canary.** Each server measures, in its own tokens, a short canary line at the start
  of the prompt; a turn whose prompt count does not grow by that size was truncated. A server that
  reports no prompt counts is marked unverified.
- **Paired comparisons.** Comparisons use per-turn ratios over turns both servers completed (the
  same turn of the same trace), summarized by their geometric mean with a bootstrap 95 % interval
  (2,000 resamples, fixed seed). Whole conversations are resampled, because the turns of one
  conversation are not independent. The verdict is `mrun-faster` or `mrun-slower` when the interval
  excludes 1, `too-few` below five conversations, else `within-noise`. With several traces, the cell
  `agent` pairs the turns of all of them. Synthetic cells compare medians.
- **Each server in its best exact configuration.** Prompt cache enabled as documented, fastest
  lossless state; a lossy default such as 8-bit KV runs as an extra, labeled configuration. Caches
  are cleared before each repetition. Minimum repetitions: agent 3, synthetic 5, cancel 50
  (`--reps` raises them); the synthetic maximum-context cell is timed once.
- **One server at a time.** On a terminal, `mrun bench` pauses and asks you to stop one server and
  start the next.
- **Weights recorded.** Model format, bits per weight and state format are recorded for every
  server; lossy state formats are labeled.
- **Losing cells are always reported.**

### Own replies

A recorded reply is text the server never generated, so no server can reuse its own work across a
turn. With `--replies own` the next prompt carries the reply the server just gave, and the recorded
tool results point at that server's call ids.

- **Time to first token only.** Replies stop naturally, up to the client's own output limit (4,096
  tokens when the recording named none). Lengths differ between servers, so there is no session time.
- **Forced replies.** A reply that calls other tools than the recording, in another number or order,
  or with arguments that are not a JSON object, cannot be followed by the recorded results. The
  recorded reply takes its place and the report counts it as forced.
- **Similar prompts only.** Turns are paired by position. A turn whose prompt size differs by more
  than 10 % between mrun and the other server is left out of that pair and counted as drifted.
- **Separate numbers.** One run uses one mode, named in the report and in `result.json`
  (`method.replies`). Do not compare a run with own replies to one with recorded replies.

Failed, cut-off and truncated turns still exclude their whole session. Each session is followed by
one short request per turn for the truncation check, so a run takes longer.

## Profiles

A profile holds a server's start command, flags, context length and cache reset. The profiles for
llama.cpp, Ollama, oMLX and Splash follow the documentation and source of the release they name.
Unverified profiles are reported but kept out of the headline summary.

| Profile | Default URL | APIs | Note |
| --- | --- | --- | --- |
| `mrun` | `http://127.0.0.1:8484` | Chat, Messages, Responses | — |
| `llama.cpp` | `http://127.0.0.1:9931` | Chat, Messages, Responses | 1.2.0, GGUF weights, one slot, MTP drafting; restart by hand between repetitions |
| `ollama` | `http://127.0.0.1:11434` | Chat, Messages, Responses | 0.40.26, NVFP4 weights on its MLX runner, disk cache off so that a reset clears everything |
| `mlx-lm` | `http://127.0.0.1:8080` | Chat | Synthetic suite only |
| `omlx` | `http://127.0.0.1:8000` | Chat, Messages, Responses | 0.8.9, memory and SSD cache, DFlash drafting; restart by hand between repetitions |
| `rapid-mlx` | `http://127.0.0.1:8000` | Chat, Messages | **Unverified**; agent suite over Messages |
| `splash` | `http://127.0.0.1:8000` | Chat, Messages, Responses | 1.9.2 with bf16 KV, exact cached states and no INT8 prefill; restart by hand between repetitions |
| `splash-int8` | `http://127.0.0.1:8000` | Chat, Messages, Responses | The same with its default 8-bit KV (labeled lossy) |

## Your own traces

`mrun serve --record <dir>` records requests and responses as JSON lines; `mrun bench trace
<record.jsonl> --out <trace.jsonl>` turns a recording into a replayable trace (`--tokenizer` for
exact token counts). Recordings contain your prompts and code and stay on your machine.

Count a trace's sessions and requests before a long run:

```sh
mrun bench inspect ./traces/        # --json for scripts
```

## Compare two settings

`bench capture` and `bench pair` replay one session under two settings of the same server and
compare it turn by turn. This example compares [speculative decoding](@/docs/how-it-works.md#speculative-decoding)
off and on. Start a fresh server for each run, with the same memory budget:

```sh
mrun serve --model qwen3.5 --budget-gib 10 --lanes 1 --speculation off
```

In a second terminal, print the digest of the workload and settings, then replay:

```sh
trace=opencode.jsonl
digest=$(mrun bench capture --public-trace "$trace" --session 1)
mrun bench capture --public-trace "$trace" --session 1 --expect "$digest" --out off.jsonl
```

Restart the server with `--speculation lookup`, then replay again and compare:

```sh
mrun bench capture --public-trace "$trace" --session 1 --expect "$digest" --out lookup.jsonl
mrun bench pair off.jsonl lookup.jsonl --expect "$digest"
```

The table shows each turn's time and its time to first useful output. A capture stops before the
first prompt when the model, context, budget or other settings differ from the digest. Its file holds
counters and timings, no prompts or paths.
