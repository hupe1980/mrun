+++
title = "Benchmarks"
description = "Replay a coding session on Apple Silicon, compare latency turn by turn and verify the measurements using public captures."
weight = 100
+++

`mrun bench` measures how long an agent waits for each reply. Use a public trace to compare settings on the same Mac. [See the measured results](#measured-results).

## Inspect a trace before replay

From the source checkout, count sessions and requests before choosing a replay workload. Inspection runs offline and skips request bodies. Limits are 8,192 files, 65,536 sessions per file and 128 MiB per line.

```sh
cargo build --locked -p mrun --no-default-features
./target/debug/mrun bench inspect crates/mrun/bench/traces/
./target/debug/mrun bench inspect crates/mrun/bench/traces/ --json
```

| Public corpus inspected 27 November 2026 | Sessions | Requests | Deepest recorded prompt | Auxiliary requests with an arrival offset |
| --- | ---: | ---: | ---: | ---: |
| Codex | 4 | 67 | 26,385 tokens | 0 |
| OpenCode | 4 | 64 | 24,747 tokens | 0 |

All 131 requests are main turns. The recordings cover serial sessions. A trace without recorded prompt lengths has an unknown maximum.

## Compare a session with and without drafting

Use a **public** JSONL fixture you have reviewed. Capture sends its requests to the local
server. Use a fresh server dedicated to the run, with recording disabled. Do not use
private recordings here. The comparison measures serial replay time and cannot assess
whether an agent completed a task.

In one terminal, start a model you have already pulled. Choose a memory cap that fits
on this Mac and keep it fixed for both runs.

```sh
mrun serve --model qwen3.5 --budget-gib 10 --lanes 1 --speculation off
```

In another terminal, freeze the comparison before sending the first request. Without
`--out`, capture reads the trace and server status and prints the digest. The session
number selects a conversation in order of first appearance.

```sh
trace=crates/mrun/bench/traces/opencode.jsonl
expected=$(mrun bench capture --public-trace "$trace" --session 1)
mrun bench capture --public-trace "$trace" --session 1 --expect "$expected" --out plain.jsonl
```

Stop the dedicated server with Ctrl-C. Repeat the serve command with
`--speculation lookup`. Once it is ready, run these commands in the second terminal.

```sh
mrun bench capture --public-trace "$trace" --session 1 --expect "$expected" --out drafted.jsonl &&
  mrun bench pair plain.jsonl drafted.jsonl --expect "$expected"
```

Both captures require the original digest. A mismatch stops replay before any prompt
is sent. Check the context capacity and byte budget on the new server. If they differ,
restart with matching settings or start a new pair.

The summary separates draft proposals, checks, acceptances, target rows and worker commits. Serial verification has no measured target batch and shows `n/a`.
The table shows each turn's elapsed time and time to first useful output, measured
when the replay client receives text or a complete tool call. A positive change means
drafting was slower. The overall ratio divides summed plain request times by summed
drafted request times. Status polling, tool work and time between requests are excluded.
Use `--json` on `pair` for integer microseconds and null for unavailable observations.

Capture uses greedy sampling and the recorded reply length. It rejects auxiliary
traffic, arrival offsets, a busy or previously used server, partial replies and dropped
verification rounds. Use the same binary and machine for both runs. The digest covers
the selected workload, model content identity, reported runtime and numerical settings,
cache policy, lanes, context, memory budget and turn count. Even the same requested
context can result in different byte budgets. A mismatch or a run without any draft
verification produces no ratio.

Files contain counters, timings, verification histograms, an opaque run ID, control
metadata and a completion checksum. No prompts, token IDs, paths, tool arguments or
conversation names are exported. The checksum detects accidental corruption. It
does not authenticate measurements from another person. The offline reader limits
each file to 64 MiB and each line to 64 KiB. Existing output files are preserved.

## Measured results

**OpenCode session 1, 18 December 2026.** On the 48 GB M4 Pro, lookup drafting
was slower on five of six turns. Turn three saved 368 ms, enough to leave the
session 48 ms faster in total. This single fixed-length replay gives no reliable
reason to change defaults. It measures neither edit quality nor concurrent traffic.

| Serial replay | Total request time | Committed tokens |
| --- | ---: | ---: |
| [Drafting off](../../qualification/2026-12-18/replay/plain.jsonl) | 27.994 s | 550 |
| [Lookup](../../qualification/2026-12-18/replay/drafted.jsonl) | 27.945 s | 550 |

Lookup accepted 89 of 145 checked proposals. Both runs used the same release-mode
candidate, Nuvec 0.21.0, four-bit qwen3.5, one lane, prefix caching, a 10 GiB
budget and 90,534 tokens of capacity. Each started on a fresh server, plain first.
Cache counts matched on every turn. An earlier attempt stopped on a control mismatch.
Even a fixed byte cap can yield a slightly different capacity at startup.

Recompute the comparison offline from the repository root.

```sh
dir=site/static/qualification/2026-12-18/replay
mrun bench pair "$dir/plain.jsonl" "$dir/drafted.jsonl" \
  --expect 5f54852c6bf3710e4c98de1a224f4487744f0f50133acb7ccc8f5f4a55357d7f
```

**Nuvec 0.21.0 candidate on the 48 GB M4 Pro, 18 December 2026.** The candidate followed the 0.16.0 build’s greedy tokens on 11 prompts per model, up to 256 tokens each. All 2,816 positions matched for qwen3.6 and all 2,719 for qwen3.5. Both used the same 24 GiB ceiling, macOS 27.2.1, four-bit weights and precompiled Metal kernels. A memory refusal before inference was retried with the original ceiling. The comparison covers both the dependency and mrun changes. It measures token agreement only. The qwen3.5 run does not establish performance or fit on a smaller Mac.

[Agreement manifest](../../qualification/2026-12-18/agreement/manifest.json) · [Per-task counts](../../qualification/2026-12-18/agreement/observations/trials.jsonl)

Separate 0.21.0 tests compared cached execution with fresh computation and speculative decoding with plain decoding. **Zero output differences** across the following cases.

| Check | qwen3.6 · 24 GiB | qwen3.5 preview · 11 GiB |
| --- | --- | --- |
| Same-schedule cache | 10 cases, 7,329 reused tokens | 10 cases, 7,329 reused tokens |
| DFlash | 4 cases, 302 accepted tokens | 4 cases, 342 accepted tokens |
| Prompt lookup | 4 cases, 98 accepted tokens | 4 cases, 169 accepted tokens |

[Exactness manifest](../../qualification/2026-12-18/exactness/manifest.json) · [Per-task counts](../../qualification/2026-12-18/exactness/observations/trials.jsonl). These runs establish numerical behavior for the tested cases. They provide no timing or client edit success rate. The preview remains informational.

Recompute both decisions locally from the checkout.

```sh
for check in agreement exactness; do
  dir="site/static/qualification/2026-12-18/$check"
  python3 scripts/qualify.py report --manifest "$dir/manifest.json" \
    --observations "$dir/observations" --out "benchmark-results/2026-12-18/$check"
done
```

For client edit success, see the [client gate](@/docs/clients.md#client-gate).
For trial collection, see the [contributor guide](https://github.com/hupe1980/mrun/blob/main/CONTRIBUTING.md#client-gate).
[Earlier measurements](https://github.com/hupe1980/mrun/blob/v0.9.0/site/content/docs/benchmarks.md) cover other builds and workloads.

## Contributed results

To share measurements from your Mac, include the chip, memory, model and benchmark settings. [Hardware report instructions](https://github.com/hupe1980/mrun/blob/main/CONTRIBUTING.md#hardware-reports)

## Suites

| Suite | Measures |
| --- | --- |
| `agent` | Replays agent sessions turn by turn: time to first token per turn, session time, and from a separate natural-stop pass the quality signals (malformed tool calls, empty replies). For mrun also each turn's cache miss cause and the message where reuse stopped |
| `synthetic` | Prefill and decode speed at 1K, 8K and 32K tokens and the largest context every compared server supports, each prompt starting with a nonce so no cache can serve it |
| `cancel` | mrun only: time from a disconnect until the next request's first byte |

Free memory, swap, power source, Low Power Mode and thermal state are recorded before each server
runs.

The source repository includes eight recorded conversations in two files. They are excluded from the binary and crate archive. [Replay inputs and attribution](https://github.com/hupe1980/mrun/tree/main/crates/mrun/bench/traces)

The agent suite needs `--trace <FILE|DIR>` (a `.jsonl` trace or a
directory of them, repeatable); `--suite all` without one skips it and says so in the report. See
[Your own traces](#your-own-traces).

## Method

- **Same prompts for everyone.** Recorded requests are sent in order, unchanged except for the
  output limit and streaming, so every server sees byte-identical prompts.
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
  (2,000 resamples, fixed seed). The verdict is `mrun-faster` or `mrun-slower` when the interval
  excludes 1, else `within-noise`. Synthetic cells compare medians.
- **Each server in its best exact configuration.** Prompt cache enabled as documented, fastest
  lossless state; a lossy default such as 8-bit KV runs as an extra, labeled configuration. Caches
  are cleared before each repetition. Minimum repetitions: agent 3, synthetic 5, cancel 50
  (`--reps` raises them); the synthetic maximum-context cell is timed once.
- **One server at a time.** On a terminal, `mrun bench` pauses and asks you to stop one server and
  start the next.
- **Weights recorded.** Model format, bits per weight and state format are recorded for every
  server; lossy state formats are labeled.
- **Losing cells are always reported.**

## Profiles

Profiles ship inside the binary and hold each server's start command, flags, context length and
cache reset. Unverified profiles are reported but kept out of the headline summary.

| Profile | Default URL | APIs | Note |
| --- | --- | --- | --- |
| `mrun` | `http://127.0.0.1:8484` | Chat, Messages, Responses | — |
| `llama.cpp` | `http://127.0.0.1:9931` | Chat, Messages, Responses | One slot, GGUF weights |
| `ollama` | `http://127.0.0.1:11434` | Chat, Messages, Responses | — |
| `mlx-lm` | `http://127.0.0.1:8080` | Chat | Synthetic suite only |
| `omlx` | `http://127.0.0.1:8000` | Chat, Messages, Responses | RAM and SSD cache |
| `rapid-mlx` | `http://127.0.0.1:8000` | Chat, Messages | **Unverified**; agent suite over Messages |
| `splash` | `http://127.0.0.1:8000` | Chat | **Unverified**. Runs once with its default 8-bit KV (labeled lossy) and once with bf16 KV |

## Running it

```sh
mrun bench --suite synthetic
mrun bench --suite agent --trace ./traces/
mrun bench --compare --trace ./traces/ \
  --system mrun=http://127.0.0.1:8484 \
  --system llama.cpp=http://127.0.0.1:9931,model=qwen3.6
```

| Flag | Meaning |
| --- | --- |
| `--suite <SUITE>` | `agent`, `synthetic`, `cancel` or `all` (default) |
| `--trace <FILE\|DIR>` | Agent trace; required for the agent suite (repeatable) |
| `--system <SPEC>` | `NAME=URL[,apis=chat+messages+responses][,model=M][,profile=P]` (default: mrun at `http://127.0.0.1:8484`) |
| `--compare` | Benchmark several systems one at a time (without `--system`: every bundled profile) |
| `--reps <N>` | Repetitions; raises the per-suite minimums |
| `--out <DIR>` | Output directory (default `./mrun-bench/<timestamp>`) |

Results are written as `result.json` (versioned schema) and `report.md`.

## Your own traces

`mrun serve --record <dir>` records requests and responses as JSON lines; `mrun bench trace
<record.jsonl> --out <trace.jsonl>` turns a recording into a replayable trace (`--tokenizer` for
exact token counts). Recordings contain your prompts and code and stay on your machine.

## Verify a packed projection on Apple Silicon

Check packed code order and bfloat16 conversion without downloading a model.

```sh
cargo test --locked -p mrun-engine --features engine --test worker packed_single_row_preserves_code_order
cargo test --locked -p mrun-engine --features engine --test worker bf16_cast_preserves_subnormals
```

For a real matrix, use the [pinned Qwen3 0.6B four-bit snapshot](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8).
The test reads an existing local file. It checks the revision directory and file SHA-256 before loading the first layer’s key projection.

```sh
export QWEN3_TEST_SNAPSHOT="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/73e3e38d981303bc594367cd910ea6eb48349da8"
NUVEC_PROFILE=1 cargo test --locked -p mrun-engine --features engine \
  --test worker pinned_qwen3_projection -- --ignored --nocapture
```

Run it alone because profiling and memory counters are shared across threads. The single-token CPU float32 control checks 1,024 outputs twice and requires less than 4 MiB of additional allocator space. The eight-token control checks 8,192 values twice per precision on CPU and Metal. The test requires two packed Metal kernel launches per precision and checks that additional allocator usage peaks within 16 MiB after input setup. The file, host data and model loading are outside that measurement.

Float32 results should agree exactly. With bfloat16, the CPU reference rounds the product before adding the bias. The Metal reference rounds after addition. Compare each result with its own reference. This check covers a single matrix and gives no decoder throughput or CUDA support verdict.
