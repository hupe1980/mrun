# mrun

**Run local AI models for chat and coding agents**, on a Mac with Apple Silicon or on Linux with an
NVIDIA GPU. Chat in the app or terminal, or connect Claude Code, Codex and OpenCode to the same model.
mrun keeps the conversation in an exact prompt cache, so each turn reads only what is new.

[![The mrun window: memory budget, live requests and how much of each prompt was reused](site/static/screenshots/now.png)](site/static/screenshots/now.png)

**[Documentation](https://hupe1980.github.io/mrun/)** ·
[Getting started](https://hupe1980.github.io/mrun/docs/getting-started/) ·
[Models](https://hupe1980.github.io/mrun/docs/models/) ·
[NVIDIA GPUs](https://hupe1980.github.io/mrun/docs/nvidia/) ·
[FAQ](https://hupe1980.github.io/mrun/docs/faq/)

## Install

| Computer | Command |
| --- | --- |
| Mac with Apple Silicon, macOS 15 or later | `brew install hupe1980/tap/mrun` |
| Linux with an NVIDIA GPU (Ampere or newer, driver 535 or newer) | `brew install hupe1980/tap/mrun`, or [without Homebrew](https://hupe1980.github.io/mrun/docs/getting-started/#install) |

The CUDA toolkit is not needed. `cargo install mrun` builds it from source, on a Mac with Xcode's Metal
toolchain.

## Quick start

```sh
mrun ls                      # the models, and how much context each gets on this computer
mrun pull qwen3.6            # or qwen3.5, if mrun ls says so
mrun run                     # chat in the terminal
mrun launch claude-code      # or: codex, opencode
mrun ui                      # the window: chat, sessions, models, agents
```

`qwen3.6` (Qwen3.6-35B-A3B, 4-bit) is the default where it leaves at least 64K tokens of context.
`qwen3.5` (Qwen3.5-9B, 4-bit) is a preview for smaller computers. If something is off, `mrun doctor` names
the problem and the fix.

## What you get

- **Exact prompt reuse.** Matching tokens are reused across turns, edits, subagents and tool calls. A
  reused prompt gives the same reply as a recomputed one.
- **Every miss explained.** mrun shows how much of each prompt it reused and where it changed.
- **A fixed memory budget.** Weights, cache and working memory share one limit. A request that cannot
  fit is refused with the numbers.
- **Three APIs, one binary.** OpenAI Chat Completions, OpenAI Responses and Anthropic Messages on
  `http://127.0.0.1:8484`.
- **Tools in chat.** MCP servers run in a sandbox, and each call asks first.
- **Local by default.** After the download, it works offline. No account, no telemetry.

<table>
  <tr>
    <td><a href="site/static/screenshots/chat.png"><img src="site/static/screenshots/chat.png" alt="Chat: a reply with its reuse, time to first token and speed"></a></td>
    <td><a href="site/static/screenshots/models.png"><img src="site/static/screenshots/models.png" alt="Models: a fit verdict for this Mac, the model in use and the best one"></a></td>
  </tr>
  <tr>
    <td><a href="site/static/screenshots/agents.png"><img src="site/static/screenshots/agents.png" alt="Agents showing the local model, available context and a one-session Codex launch"></a></td>
    <td><a href="site/static/screenshots/chat-thinking-dark.png"><img src="site/static/screenshots/chat-thinking-dark.png" alt="Dark mode: a reply while the model thinks, with seconds and tokens"></a></td>
  </tr>
</table>

## Models too big for one computer

Both options are opt-in.

- **[Mac pool](https://hupe1980.github.io/mrun/docs/pool/)** splits a model across Macs on your
  network. Traffic is encrypted. The host can read the prompts.
- **[Remote GPU](https://hupe1980.github.io/mrun/docs/cloud/)** rents a GPU on RunPod with
  `mrun cloud up <repo>`. Your prompts and code go to RunPod, and you pay by the hour. mrun shows the
  price and asks first, and the pod stops itself when idle.

## Contributing

Build, test and report instructions are in [CONTRIBUTING.md](CONTRIBUTING.md). A
[hardware report](CONTRIBUTING.md#hardware-reports) from your computer helps.

## License

MIT OR Apache-2.0; see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). Model
weights keep their own licenses, shown by `mrun pull`.
