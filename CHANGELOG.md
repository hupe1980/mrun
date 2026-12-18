# Changelog

All notable changes to mrun are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/) with 0.x rules: minor versions may break.

## [Unreleased]

## [0.10.0] - 2026-12-18

### Added

- Check a client launch from Agents or with `mrun launch CLIENT --check`. Use `--options` to compare local models and available context.
- Chat keeps drafts and files with each conversation. Attach and review a local `SKILL.md` and check how much room remains for the reply before sending.
- Inspect queue, prompt and generation timings in Now. Compare two recent requests with `mrun ps --compare A,B`.
- Inspect public traces, freeze replay settings and compare plain and drafted sessions with `mrun bench inspect`, `capture` and `pair`.
- Check a qualification plan offline and resume client trials from individual JSON records or consolidated JSONL.

### Verified

- On Qwen3.6-35B-A3B 4-bit, Claude Code passed 29/30 local editing trials, Codex 30/30 and OpenCode 30/30. One Claude Code test-writing attempt failed the independent grader.

### Changed

- Updated Nuvec from 0.16.0 to 0.21.0. CPU and Metal agree on subnormal bfloat16 casts. Local model execution supports CPU and Metal.
- **Rust API** — Replace `LoadOptions.cpu` with `backend`. Handle fallible array uploads via `try_from_*`. `Engine::verify` returns a `Verification` with tokens, checks and batch width.
- Launch checks the client executable before starting a server and rechecks the server before switching models.

### Fixed

- Preserve cached state after invalid writes and moves. Reject duplicate checkpoint tensors and enforce byte budgets for vision and draft models.
- Scope request IDs to the serving instance. Ignore empty text and incomplete tool calls when timing first useful output.
- Keep launch actions accessible on narrow screens and escape quoted model names in copied curl commands.
- Poll server status without opening the pool credential store.

## [0.9.0] - 2026-11-28

### Added

- `mrun bench inspect FILE|DIR [--json]` reports replay coverage before starting a server.
- Maintainers can freeze a runtime qualification manifest, resume real-client trials and reproduce a report from local evidence.

### Fixed

- The client test harness checks the engine’s memory fit before loading a model.
- The coding-task grader now rejects timeouts and failed clients even when the file edit is correct.
- Trace replay skips invalid arrival delays when scheduling concurrent requests.
- Documentation navigation and search are accessible on narrow screens.

### Changed

- Updated nuvec to 0.16.0 and enabled f32 accumulation when a model requests precise softmax. The default Qwen3.6 model passed all 90 coding-task trials across Claude Code, Codex and OpenCode on the 48 GB M4 Pro.

## [0.8.0] - 2026-11-17

### Added

- A DFlash drafter for `qwen3.5` and `qwen3.6`: `mrun pull` brings it with the alias, and a small
  model drafts from the model's own hidden states. The output stays bit for bit what plain
  decoding produces; with `qwen3.5`, copy-heavy replies decode 1.77× and short answers 1.52×
  faster ([Benchmarks](https://hupe1980.github.io/mrun/docs/benchmarks/)).
  `--speculation auto|dflash|lookup|off`: `auto` uses the drafter when it leaves 64K tokens of
  context, else prompt lookup. `mrun show`, `mrun ps`, `/mrun/status`, `/metrics` and the window
  name who drafted.

### Changed

- Speculative decoding starts after one plain step and judges its speed over four rounds, so a
  reply that does not gain decodes plainly sooner.
- `/mrun/status` reports the chosen `speculation.mode` (`auto`, `dflash`, `lookup` or `off`).
- nuvec 0.14.0: batches of 3–16 requests decode faster on 4- and 8-bit models.
- pageon 0.4.1 for the browser tools: editors, the clipboard, IndexedDB, script-created and
  sandboxed iframes, and faster layouts (GitHub's home page uses a third of the CPU).

### Fixed

- Settings › Tools no longer reloads the list without end when no tool servers are set up.

## [0.7.0] - 2026-11-15

### Added

- A built-in browser for mrun's chats, [pageon](https://github.com/hupe1980/pageon) 0.2.0: `mrun mcp
  add browser` or *Add Browser* in Settings › Tools. The model opens pages, reads them as element
  lists, clicks, types, scrolls and uses tabs; page content runs sandboxed and each call asks
  first. `--origin` keeps it to named sites, `--allow-local` lets it
  open this Mac's dev servers, `--secret NAME@SITE` types a login the model never sees.
  `mrun mcp serve browser` serves it to any MCP client.
- Web search for mrun's chats: `mrun mcp add search` or *Add Search* in Settings › Tools. Exa
  without a key by default, or `--provider brave` (`BRAVE_API_KEY`) or `--provider searxng --url`;
  the card and the privacy line name the service.
- Images: `qwen3.6` and `qwen3.5` read images in user messages and tool results on all three APIs
  (inline base64 or `data:` URLs; scaled to at most 2,560 tokens), and the window's Chat takes
  them by drop, paste or attach. Reuse stays exact: the same image is never encoded twice, and
  another image in its place is a miss with the new cause `image`. `mrun serve --vision
  auto|on|off`; `auto` loads the vision tower unless that leaves less than 64K tokens of context.
  `/v1/models` lists `input_modalities`; `launch` and `connect opencode` declare image input.

### Changed

- `fetch` follows redirects only on the host the call named; a redirect to another host is
  returned to the model. URLs with a user name or password are refused.
- The pool's default port is 8486 (`--pool-port`, `MRUN_POOL_PORT`); 8485 is the window's.
- Fit verdicts count the vision tower when `--vision auto` would load it.
- nuvec 0.12.0.

## [0.6.0] - 2026-11-15

### Added

- Parallel lanes: up to four requests decode at once (`mrun serve --lanes N`, `lanes` in
  config.toml; two by default when the context holds 32K tokens each), sharing each weight pass
  and each bit-identical to running alone. A title or subagent streams while the main turn reads
  its prompt; side requests (`x-claude-code-request-class` other than `main`) start first; a
  client that stops reading pauses only its own lane.
- Lanes in `/mrun/status` (`lanes.configured`, `busy`, each request's `lane`), `mrun ps`, the
  startup line and the window (Now, Settings › Server).

### Fixed

- Hybrid models (`qwen3.6`, `qwen3.5`) held up to 2.7× the memory the budget counted for stored
  conversations and checkpoints, so a long agent session could end in `engine failure: out of
  memory`.

### Changed

- nuvec 0.11.0. Speculative decoding verifies drafts in one pass on the CPU too; the M5
  Neural Accelerator kernels run by default on M5-class Macs (`NUVEC_NAX=off` keeps them off).

## [0.5.0] - 2026-11-11

### Added

- Tools in mrun's own chats: the window's Chat and `mrun run --mcp` use MCP servers from
  `~/.mrun/mcp.json` (stdio and streamable HTTP), and every call waits for Allow, Always or Deny.
- Local MCP servers run sandboxed by default (procage: Seatbelt on macOS, Landlock on Linux); a denial offers
  *Allow …*, also as `mrun mcp allow`.
- mrun's own tools as MCP servers: `workspace` (read, write, edit, glob, grep, bash in one folder)
  and `fetch`.
- `mrun mcp ls|import|add|allow|serve` and Settings › Tools.

## [0.4.3] - 2026-11-11

### Fixed

- A chat that was not kept on disk was gone after switching to another place and back; Chat now
  keeps its chats, draft and a streaming reply while you look elsewhere.

## [0.4.2] - 2026-11-10

### Fixed

- Eject, Delete All Chats, Remove key and Stop Pod did nothing in the native window: its webview
  has no `confirm()`. They now ask in a sheet of the window's own.
- Closing the window quits mrun and ejects the model it started, also after the window was
  restarted; a server started in a terminal keeps running.
- The loop guard caught neither a reply that mentioned a tool call while thinking nor a repeated
  paragraph: a call opener inside the reasoning is text now, and repeats of up to 256 tokens end
  the reply.

## [0.4.1] - 2026-11-10

### Added

- Eject in the window: beside the model chip on every place and on the model in use in Models,
  and Stop Serving in the menu bar menu (`mrun stop`).

### Changed

- Quit ejects the model the window started; a server started in a terminal keeps running.
  Without the menu bar item, closing the window quits.
- Settings › Server opens the server log in Console, which follows it live.

## [0.4.0] - 2026-11-10

### Added

- `--context` on `serve` and `run` (`MRUN_CONTEXT`): memory by context length. The budget becomes
  exactly what that many tokens need and the rest stays free; a context that does not fit is
  refused before loading (E042), never shortened. `mrun ls --context` and a per-model picker in
  Models show what each context uses.

### Fixed

- Settings: the Server tab opened nothing; it now lists the server's settings and where each
  comes from.

## [0.3.0] - 2026-11-10

### Added

- Speculative decoding: mrun drafts the next tokens from the prompt and the reply so far and
  checks up to 7 at once, keeping only what plain decoding would produce (bit-identical, greedy
  or seeded). It drafts only while measured faster on the request: 1.43× on a copy-heavy reply
  with `qwen3.6`, unchanged on prose. `--speculation auto|off`; tokens per pass in `mrun ps`,
  `/mrun/status`, `/metrics`, Now and each chat reply.

### Changed

- nuvec 0.8.0.

## [0.2.0] - 2026-11-06

### Added

- Sessions in the window: each coding-agent session as a skyline of its requests (main
  conversation, subagents, side requests), live, with every miss's cause and the text that
  changed. `mrun ps --sessions`, `GET /mrun/sessions` and `GET /mrun/requests/{id}/excerpt`.
- Mac pool (`mrun pool`, Pool in the window): Macs on one network run one model none of them
  fits alone, each a range of layers, with the same replies and reuse as one Mac.
  - Joining with a code both Macs show; a plan per Mac before anything loads.
  - Encrypted traffic between Macs; a host may choose unencrypted for a trusted link.
  - A lost Mac is named within 5 s and the pool serves again on the rest; Rejoin needs no code.
  - A member downloads only its layers.

### Changed

- nuvec 0.7.0.

## [0.1.1] - 2026-11-05

### Fixed

- `mrun` is on crates.io (`cargo install mrun`): 0.1.0 reached GitHub and Homebrew, but its
  crates.io upload failed. The crates are now published with Trusted Publishing.

## [0.1.0] - 2026-11-05

The first release.

### Added

- **Server** (`mrun serve`): Anthropic Messages (with `count_tokens`), OpenAI Chat Completions and
  OpenAI Responses (stateless) on `127.0.0.1:8484`: streaming, tool calls, reasoning, structured
  output, keepalives, a bounded queue and cancellation on disconnect. Chat Completions accepts
  `chat_template_kwargs.enable_thinking`, as vLLM and SGLang do.
- **Models**: `qwen3.6` (Qwen3.6-35B-A3B 4-bit), the default where it leaves 64K tokens of
  context, and `qwen3.5` (Qwen3.5-9B 4-bit, a preview) on smaller Macs; Qwen3-8B and the
  Qwen3-Coder family by repo id. Affine 4- and 8-bit quantization. Greedy output matches mlx-lm
  token for token.
- **Engine** on nuvec, a pure-Rust port of MLX: Metal kernels built into the binary, prefill in
  interruptible chunks, pipelined decode, cancellation after every layer.
- **Exact prefix cache** across turns, subagents and side requests, with the model's own reply
  tokens spliced back so tool loops hit. Every response reports cached and processed tokens and,
  on a miss, its cause (`new`, `diverged`, `evicted`, `gap`, `disabled`) and the message where the
  prompt changed.
- **Memory budget** fixed at startup: `min(Metal working set, physical − 2 GiB, available −
  margin)`, covering weights, state, cache and scratch. Requests that cannot fit are refused with
  the numbers; memory pressure sheds cache first.
- **Model store** in `~/.mrun/models`: `pull` shows size, license and fit, resumes downloads,
  verifies every file against the Hub and lays weights out to be mapped from disk. A model the
  Hugging Face cache already holds is imported instead of downloaded; mrun never writes to that
  cache. `--dry-run` and `--json`.
- **CLI**: `launch` (pulls this Mac's default model and starts the server), `connect` (with
  `--write` and `--restore`), `run`, `ls`, `show`, `rm`, `verify`, `ps [--watch]`, `logs`,
  `stop`, `cache clear`, `doctor [--report]`, `config`, `completions`; `--json` where scripts need
  it.
- **Clients**: `launch` and `connect` set up Claude Code, Codex and OpenCode (OpenCode's titles
  run without thinking), and print settings for Crush and Zed.
- **The mrun window** (`mrun ui`): a menu bar item and one window. Now (budget, live requests, a
  reuse ribbon per request), Chat (files, reuse and speed per reply, thinking, export), Models
  (fit verdicts, download, use, remove), Agents (connect in one click), Settings. Every action is
  an `mrun` command (Copy as Command).
- **Remote GPU** (opt-in): `mrun cloud up|down|status|gpus|models|logs` rents a RunPod GPU, runs
  vLLM there and relays it on `127.0.0.1`, so `launch` and `connect` work unchanged. Prompts and
  code are sent to RunPod; the pod stops itself when idle. In the window: Models → On a rented
  GPU, Now's cost card, the spend in the menu bar; `mrun cloud login` keeps the key in the
  Keychain.
- **Config file** `~/.mrun/config.toml`, a table per command; `mrun config show` prints every
  setting and its source.
- **Observability**: `/mrun/status`, `/metrics` (Prometheus) and `mrun ps --watch`.
- **`mrun bench`**: replays agent sessions against mrun and other local servers with their
  caches on, with paired comparisons and a truncation canary.
- One release archive for macOS 15 and later, a Homebrew formula, and three crates on
  crates.io.

[Unreleased]: https://github.com/hupe1980/mrun/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/hupe1980/mrun/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/hupe1980/mrun/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/hupe1980/mrun/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/hupe1980/mrun/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/hupe1980/mrun/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/hupe1980/mrun/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/hupe1980/mrun/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/hupe1980/mrun/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/hupe1980/mrun/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/hupe1980/mrun/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/hupe1980/mrun/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/hupe1980/mrun/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/hupe1980/mrun/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/hupe1980/mrun/releases/tag/v0.1.0
