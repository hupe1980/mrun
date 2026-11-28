# mrun

mrun runs coding models on Apple Silicon and serves Claude Code, Codex and OpenCode on localhost.
It reuses matching prompt tokens across turns and tool calls, reports where reuse stopped, and
checks each request against the memory available at startup.

[![The mrun window: memory budget, live requests and how much of each prompt was reused](site/static/screenshots/now.png)](site/static/screenshots/now.png)

**[Documentation](https://hupe1980.github.io/mrun/)** ·
[Getting started](https://hupe1980.github.io/mrun/docs/getting-started/) ·
[How it works](https://hupe1980.github.io/mrun/docs/how-it-works/) ·
[Benchmarks](https://hupe1980.github.io/mrun/docs/benchmarks/) · [Roadmap](ROADMAP.md)

## Quick start

An Apple Silicon Mac with macOS 15 or later:

```sh
brew install hupe1980/tap/mrun

mrun ls                      # the aliases, the context each leaves here and this Mac's default
mrun pull qwen3.6            # use qwen3.5 if mrun ls selects the smaller preview
mrun run                     # chat in the terminal
mrun serve --detach          # serve on http://127.0.0.1:8484
mrun launch claude-code      # or: codex, opencode
mrun ui                      # the window: status, chat, sessions, pool, models, agents
```

`mrun ls` reports context capacity for each alias. The default is the 4-bit Qwen3.6-35B-A3B
where it leaves at least 64K tokens. The smaller 4-bit Qwen3.5-9B is a preview.
[Model guide](https://hupe1980.github.io/mrun/docs/models/) · [Client results](https://hupe1980.github.io/mrun/docs/clients/#client-gate)

To build from source instead (Rust and Xcode's Metal toolchain): `cargo install mrun`, or see
[Getting started](https://hupe1980.github.io/mrun/docs/getting-started/).

`mrun launch` also offers to pull this Mac's default model and start the server. The binary
embeds its Metal kernels, so no files are needed next to it. `mrun doctor` checks the
machine, the server and the clients.

## The window

`mrun ui` shows memory use, live requests and the first message that missed the cache. Use it
to choose a model, connect an agent or chat with files, images and tools. Open it in your
browser with `mrun ui --browser`. [Window guide](https://hupe1980.github.io/mrun/docs/ui/)

<table>
  <tr>
    <td><a href="site/static/screenshots/chat.png"><img src="site/static/screenshots/chat.png" alt="Chat: a reply with its reuse, time to first token and speed"></a></td>
    <td><a href="site/static/screenshots/models.png"><img src="site/static/screenshots/models.png" alt="Models: a fit verdict for this Mac, the model in use and the best one"></a></td>
  </tr>
  <tr>
    <td><a href="site/static/screenshots/agents.png"><img src="site/static/screenshots/agents.png" alt="Agents: connect Claude Code, Codex or OpenCode in one click"></a></td>
    <td><a href="site/static/screenshots/chat-thinking-dark.png"><img src="site/static/screenshots/chat-thinking-dark.png" alt="Dark mode: a reply while the model thinks, with seconds and tokens"></a></td>
  </tr>
</table>

## Mac pool (opt-in)

Macs on one network, colleagues' included, run a model none of them fits alone: `mrun pool start`
on one, `mrun pool join` on the others, compare a six-digit code, then `mrun pool serve <model>`.
Each Mac runs a range of layers; replies and reuse are as on one Mac, and agents keep using their
own `127.0.0.1:8484`. The host reads the prompts. Traffic between Macs is encrypted by default. See
[Mac pool](https://hupe1980.github.io/mrun/docs/pool/).

## Remote GPU (RunPod, opt-in)

For models that don't fit a Mac, `mrun cloud up --model <repo>` rents a GPU on RunPod, serves the
model there with vLLM and relays it on `127.0.0.1:8484`, so `launch` and `connect` work as usual.
**This sends your prompts and code to RunPod and costs money by the hour.** mrun shows the price
and asks first, the pod stops itself when idle, and `mrun cloud down` terminates it. In the
window it is Models → *On a rented GPU*. See
[Remote GPU](https://hupe1980.github.io/mrun/docs/cloud/).

## Configuration

mrun needs no configuration. Defaults can be changed with flags, `MRUN_*` variables or an optional
config file, `~/.mrun/config.toml`, whose tables mirror the commands (`[serve]`, `[cloud]`, …) and
whose keys are the flag names. `mrun config show` prints every setting and where it comes from;
`mrun config schema` gives editors a JSON Schema. See
[Configuration](https://hupe1980.github.io/mrun/docs/configuration/).

## Development

```sh
cargo test --workspace                         # on a Mac: every suite, CPU and GPU
cargo test --workspace --no-default-features   # without the engine (Linux, CI): the rest
```

The window's page lives in `crates/mrun/ui` (Svelte, built to `ui/dist`, which is committed and
embedded at build time, so Rust builds need no Node). After changing it:
`cd crates/mrun/ui && npm ci && npm test && npm run build`. `npm run shots` renders every place
in light and dark from fixed data into `ui/shots/` without a model; the screenshots in
`site/static/screenshots` come from there.

The website is a [Zola](https://www.getzola.org/) site in `site/` (`zola --root site serve`).

## License

MIT OR Apache-2.0; see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). Model
weights keep their own licenses, shown by `mrun pull`.
