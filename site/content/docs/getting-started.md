+++
title = "Getting started"
description = "Install mrun on a Mac or on Linux with an NVIDIA GPU, choose a local model and launch Claude Code, Codex or OpenCode."
weight = 10
+++

## Requirements

- A Mac with Apple Silicon (M1 or later), macOS 15 or newer and 16 GB of memory or more, or
- Linux with an NVIDIA GPU of the Ampere generation or newer and driver 535 or newer
  ([NVIDIA GPUs](@/docs/nvidia.md)).

Each computer gets the largest alias that leaves at least 64K tokens of
context: `qwen3.6` (Qwen3.6-35B-A3B, ≈ 20 GB on disk) where it fits, else `qwen3.5`
(Qwen3.5-9B, ≈ 6 GB), a **preview** that gets stuck more often on harder tasks. See
[Models](@/docs/models.md#aliases) and [Memory](@/docs/memory.md).

## Install

With [Homebrew](https://brew.sh), on a Mac or on Linux:

```sh
brew install hupe1980/tap/mrun
```

On Linux without Homebrew, this puts `mrun` in `~/.local/bin`:

```sh
mkdir -p ~/.local
curl -fsSL https://github.com/hupe1980/mrun/releases/latest/download/mrun-linux-$(uname -m).tar.gz |
  tar -xz -C ~/.local --strip-components 1 --wildcards '*/bin/mrun'
```

The Linux builds are for x86-64 and arm64 with glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36).
On an older system, build with [Rust](https://rustup.rs): `cargo install mrun`.

`mrun doctor` then names the GPU, or why it is not used.

### From source on a Mac

Needs Rust and Xcode with the Metal toolchain, on Xcode 26 a separate download:

```sh
sudo xcode-select -s /Applications/Xcode.app
xcodebuild -downloadComponent MetalToolchain
cargo install mrun                  # or from a clone: cargo install --path crates/mrun
```

The Metal kernels are compiled into the
`mrun` binary, which needs no other files. Without the Metal toolchain they are compiled at first
start instead, and `mrun doctor` warns and names the command above.

## Download a model

```sh
mrun ls               # the aliases, the context each leaves on this computer and the default
mrun pull qwen3.6     # or qwen3.5, where qwen3.6 leaves less than 64K tokens
```

`pull` shows the model's size, license and whether it fits this Mac, and asks before downloading
a model that does not fit (`-y` skips the question; `--json` prints JSON lines). Downloads resume
after an interruption and are verified against pinned hashes. A model already in the Hugging Face
cache is imported from there. Models are stored in `~/.mrun/models`.

## Try it in the terminal

```sh
mrun run
```

`run` uses the running server's model, else this Mac's default, and opens an interactive chat
(`/clear` starts over, `/info` shows the memory budget, `/exit` quits). `--prompt` answers once
and exits; `--info` prints the memory budget after loading and exits.

## Start the server

```sh
mrun serve --detach
```

The server listens on `http://127.0.0.1:8484`, loopback only. `--detach` returns once the model is
loaded, or reports why loading failed.

| Command | What it does |
| --- | --- |
| `mrun ps` | Model, memory budget, active and queued requests, cache statistics and the last cache miss |
| `mrun logs` | The background server's log |
| `mrun stop` | Stops the server, also while it is generating; with nothing running it says so and exits 0 |
| `mrun ui` | A window with the server's state, a chat and agent setup ([UI](@/docs/ui.md)) |
| `mrun` | Whether a server runs, which models are pulled and the next commands to try |

## Launch your agent

```sh
mrun launch claude-code --check   # optional, read-only
mrun launch claude-code    # or: codex, opencode
```

`launch` starts the client pointed at mrun, for that process only, and pulls the model and
starts the server if needed ([Clients](@/docs/clients.md)).

To configure a client permanently, `mrun connect <client>` prints the settings; `--write` writes
them with a backup and `--restore` undoes that. See [Clients](@/docs/clients.md).

## When something is off

```sh
mrun doctor
```

`doctor` checks the computer, GPU, memory, port, server, models, disk space and each installed
client. It prints a fix for every problem and exits with code 7 when a check fails.

`mrun doctor --report` prints the findings as a Markdown block for an issue. It shows your home
directory as `~` and contains no prompts.
