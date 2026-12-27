+++
title = "Remote GPU"
description = "Run a model too big for your computer on a rented RunPod GPU, behind the same local APIs and with cost limits."
weight = 65
+++

`mrun cloud` rents a GPU on [RunPod](https://www.runpod.io), serves the model there with
[vLLM](https://docs.vllm.ai) and relays it on `http://127.0.0.1:8484`, so `mrun launch`, `connect`
and `ps` work as with a local model. Use it for models that do not fit a Mac (Qwen3-Coder-Next
needs about 80 GB at FP8).

> **Privacy and cost.** Remote mode is opt-in. Your prompts and code are sent to a machine RunPod
> rents to you (Secure Cloud by default; `--community` also allows hosts run by third parties). You pay
> by the hour while the pod runs. mrun shows the price and asks first, the pod stops itself when
> idle, and `mrun cloud down` terminates it.

## Quick start

```sh
mrun cloud login                     # paste the key once; kept in the macOS Keychain
mrun cloud models                    # curated models, the GPU each needs, prices
mrun cloud up Qwen/Qwen3.6-35B-A3B-FP8
mrun launch claude-code              # or codex, opencode: as with a local model
mrun cloud down                      # terminate the pod
```

`cloud up` prints the GPUs it will try, the most it may cost per hour, the idle and runtime limits
and the privacy note, and asks once (`--yes` skips). It creates one pod at a time, shows its
progress and starts a local relay. A model you serve locally on that port keeps running until the
pod is ready. `mrun launch` in another terminal waits for the relay.

The key is looked up in `RUNPOD_API_KEY`, then the Keychain. `mrun cloud logout`
removes the stored one.

**In the window**: Models → *On a rented GPU* lists the same models with the cheapest GPU and its
price; Add puts any Hugging Face repo there (`mrun cloud models <repo>` sizes it). Run… opens one
sheet: the GPU, Community Cloud if it is cheaper, then the four steps while the pod starts. Now
shows the cost, time up and the idle stop, with Stop Pod; the menu bar shows the spend.

## Choosing a GPU

```sh
mrun cloud gpus                      # every GPU type with VRAM and Secure/Community $/h
mrun cloud up Qwen/Qwen3-Coder-Next-FP8 --gpu "H100 NVL"
```

Without `--gpu`, mrun tries every GPU that fits, cheapest first, up to one price limit: weights, 64K
tokens of KV cache and about 2 GiB of activations must fit in 90 % of its memory. The limit is
`--max-price`, or 1.5 times the cheapest one in stock. With `--gpu`, only that type is tried, at its
listed price. A GPU that is too small is refused with the smallest one that fits.

- **Sold out** costs nothing: the next GPU is tried at once. When none is left, `cloud up` names
  the fitting GPUs in stock outside your limits, with the flags to rent one (for example
  `--gpu "RTX PRO 6000 WK" --community`).
- **A stuck host** is given back: after 10 minutes without a first answer from the pod (it is
  still pulling the image), or 10 minutes in which the model's load makes no progress. The next GPU is
  tried; after three stuck hosts `cloud up` gives up.
- **The price is checked again** on the created pod. One above the limit is terminated.

Example: Qwen3-Coder-Next FP8 on a 96 GB RTX PRO 6000 is ready about 9 minutes after `cloud up`
(mostly the 80 GB download) and writes about 190 tokens/s.

For models outside the catalog, name a GPU with `--gpu` and set `--max-model-len`,
`--tool-parser` and `--reasoning-parser` as vLLM documents for that model.

## Cost guards

- **A failed start leaves nothing running.** Ctrl-C, a closed terminal, a signal or an error
  terminates the pod before `cloud up` exits; when that cannot be confirmed, the error names the
  pod. Only `--keep-on-error` leaves a pod whose model failed to start, and attaching to a pod that
  already runs never ends it.
- **Idle stop.** The pod stops itself after 30 minutes without a request (`--idle-stop 10m`),
  also when your Mac is closed.
- **Maximum runtime.** After 8 hours (`--max-runtime 2h`) the pod stops regardless; a running
  response gets up to 60 s to finish. Should that fail, RunPod itself stops the pod 30 minutes later.
- **`mrun ps`** shows the pod, the GPU, $/h, the time up, an estimate of the spend so far, and
  how long until the idle stop.
- **`mrun cloud down`** terminates every pod mrun created, then stops the local relay. If something
  could not be ended it says what, and exits with an error. A stopped pod is still listed in RunPod
  (its disk costs a little); `cloud down` and the next `cloud up` of the same model remove it.
- **`mrun stop`** stops only the relay, and warns that the pod still bills. Quitting the window
  asks whether to stop the pod.

Weights download every time a new pod starts. `--volume-dc EU-RO-1` caches them on a network
volume in that data center, where the pod then runs; the volume costs about $0.07 per GB per month
until `mrun cloud down --volume` deletes it. A new volume is deleted if its first `cloud up`
fails. Only a few data centers offer volumes.

## `cloud up` options

| Flag | Default | Effect |
| --- | --- | --- |
| `<MODEL>` | — | Hugging Face repo to serve (see `mrun cloud models`) |
| `--gpu <TYPE>` | cheapest that fits, then the next | Only this GPU type, id or display name (`mrun cloud gpus`) |
| `--community` | off | Also look in Community Cloud (cheaper, hosts run by third parties) |
| `--max-price <USD>` | `--gpu`'s price, else 1.5 × the cheapest in stock | Most $/h to rent at |
| `--idle-stop <DURATION>` | `30m` | Stop the pod after this long without a request |
| `--max-runtime <DURATION>` | `8h` | Stop the pod after this long regardless |
| `--max-model-len <N>` | the catalog's, else 65,536 | Context in tokens |
| `--max-num-seqs <N>` | 16 | vLLM's concurrent sequences |
| `--tool-parser <P>` | the catalog's, else `hermes` | vLLM tool-call parser |
| `--reasoning-parser <P>` | the catalog's | vLLM reasoning parser |
| `--volume-dc <DC>` | none | Cache weights on a network volume in this data center |
| `--keep-on-error` | off | Leave a pod whose model failed to start running, for inspection |
| `--port <PORT>` | 8484 (`MRUN_PORT`) | Port of the local relay |
| `-v`, `--verbose` | off | Print vLLM's output live while the pod starts |
| `--json` | off | Progress as JSON lines on stdout (needs `--yes`) |
| `-y`, `--yes` | off | Do not ask |

## Set your cloud policy once

The flags of `cloud up` can be set in the `[cloud]` table of the
[config file](@/docs/configuration.md#config-file):

```toml
[cloud]
idle-stop = "30m"
max-runtime = "8h"
community = true    # both clouds, cheapest first (Community hosts are run by third parties)
max-price = 2.6     # never rent above this
```

The file cannot skip the confirmation; values from the file are marked `(config)`. A flag
overrides the file for one run (`--idle-stop 15m`, `--community=false`).

## Security

- The pod's port is reachable through RunPod's public HTTPS proxy. Every request must carry a
  random per-pod token; requests without it get 401 and reach neither vLLM nor the GPU.
- vLLM listens on the pod's loopback only, with its own random key.
- Your RunPod API key is used only on your Mac for API calls. `mrun cloud login` stores it in the
  macOS Keychain; mrun writes it nowhere else, never logs it and never sends it to the pod. The pod
  stops itself with RunPod's pod-scoped key.

## What differs from local mode

The pod runs vLLM, not mrun's engine, so exact prefix reuse, splicing, memory budget refusals and
miss causes do not apply; vLLM has its own prefix cache. `mrun ps` and `/mrun/status` show
`backend: vllm <version>` and leave engine-only fields empty. The relay normalizes Claude Code's
per-request attribution nonce so the prefix stays stable, sends keepalives during long prefills,
cancels the remote request when your client disconnects, and reports a prompt too long for the pod
the way agents expect, so they compact. Remote errors are logged by status and type only.

## The pod agent

The pod runs a Linux build of mrun (`mrun agent`). By default the pod fetches this version's
release asset and checks its sha256. If no agent runs within 10
minutes, the pod stops itself. A development build has no release asset; build the agent on your Mac
and upload it:

```sh
cargo install cargo-zigbuild && rustup target add x86_64-unknown-linux-gnu
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28 --no-default-features -p mrun
mrun cloud up Qwen/Qwen3-4B-Instruct-2507 \
  --agent-file target/x86_64-unknown-linux-gnu/release/mrun
```

## Troubleshooting

- **Saved log.** On a failed or interrupted start (Ctrl-C included), `cloud up` saves the pod's
  full log to `~/.mrun/logs/cloud-<pod id>.log` (readable by you only) before terminating the
  pod, and prints the path and the last exception lines.
- **`--verbose` (`-v`)** prints vLLM's output live while the pod starts.
- **`mrun cloud logs`** shows the running pod's log: `--lines 100` (`-n`), `-f` to follow.

The log holds vLLM's output and the agent's own lines (`[agent] …`), each with a UTC timestamp,
but no prompt or output contents. In the pod it is `/tmp/mrun/vllm.log`, capped at 50 MB with one
rotated file.

**`max_num_seqs (1024) exceeds available Mamba cache blocks`.** Hybrid models need one Mamba cache
block per running request. mrun starts vLLM with `--max-num-seqs 16`; if a model still fails,
lower it: `mrun cloud up <repo> --max-num-seqs 8`.

## Commands

| Command | What it does |
| --- | --- |
| `mrun cloud up <repo>` | Create a pod, wait until it serves, relay it on 127.0.0.1 |
| `mrun cloud status [--json]` | The pod, its cost and the agent's phase |
| `mrun cloud logs [-f] [--lines N]` | The running pod's full log (vLLM's output) |
| `mrun cloud down [--volume] [-y]` | Terminate mrun's pods, stop the relay (and delete volumes) |
| `mrun cloud gpus [--json]` | GPU types, VRAM, prices |
| `mrun cloud models [REPO] [--json]` | Curated models with the cheapest fitting GPU, or the size and GPUs of one repo |
| `mrun cloud login`, `logout` | Store the RunPod key in the Keychain, or remove it |

See also [CLI](@/docs/cli.md#mrun-cloud) and [Clients](@/docs/clients.md).
