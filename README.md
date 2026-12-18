# mrun

mrun runs coding models on Apple Silicon and serves Claude Code, Codex and OpenCode on localhost.
It reuses matching prompt tokens across turns and tool calls, reports where reuse stopped, and
checks each request against the memory available at startup.

[![The mrun window: memory budget, live requests and how much of each prompt was reused](site/static/screenshots/now.png)](site/static/screenshots/now.png)

**[Documentation](https://hupe1980.github.io/mrun/)** ·
[Getting started](https://hupe1980.github.io/mrun/docs/getting-started/) ·
[How it works](https://hupe1980.github.io/mrun/docs/how-it-works/) ·
[Benchmarks](https://hupe1980.github.io/mrun/docs/benchmarks/)

## Quick start

An Apple Silicon Mac with macOS 15 or later:

```sh
brew install hupe1980/tap/mrun

mrun ls                      # the aliases, the context each leaves here and this Mac's default
mrun pull qwen3.6            # use qwen3.5 if mrun ls selects the smaller preview
mrun run                     # chat in the terminal
mrun serve --detach          # serve on http://127.0.0.1:8484
mrun launch claude-code --check  # check installation, destination and context
mrun launch claude-code      # or: codex, opencode
mrun ui                      # the window: status, chat, sessions, pool, models, agents
```

`mrun ls` reports context capacity for each alias. The default is the 4-bit Qwen3.6-35B-A3B
where it leaves at least 64K tokens. The smaller 4-bit Qwen3.5-9B is a preview.
[Model guide](https://hupe1980.github.io/mrun/docs/models/) · [Client results](https://hupe1980.github.io/mrun/docs/clients/#client-gate)

To build from source instead (Rust and Xcode's Metal toolchain): `cargo install mrun`, or see
[Getting started](https://hupe1980.github.io/mrun/docs/getting-started/).

Check an installed client with `mrun launch codex --check`. Add `--options` to compare
context estimates without starting a server or downloading weights. Run `mrun doctor`
to diagnose setup problems.

## The window

Open `mrun ui` or `mrun ui --browser`. [Window guide](https://hupe1980.github.io/mrun/docs/ui/)

- **Agents** checks the destination, model and context before launch.
- **Chat** keeps drafts per conversation. Review a local [SKILL.md](examples/skills/review-change/SKILL.md) and check reply space before sending.
- **Now** shows cache misses and request timing. Compare recent turns here or with `mrun ps --compare 41,42`.

For repeatable measurements, [replay a public session](https://hupe1980.github.io/mrun/docs/benchmarks/#compare-a-session-with-and-without-drafting).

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

## Mac pool (opt-in)

Split a model across trusted Macs on one network. Run `mrun pool start` on the host
and `mrun pool join` on each member. Compare the six-digit code before serving.
Traffic is encrypted by default. **The host can read prompts.**
[Mac pool guide](https://hupe1980.github.io/mrun/docs/pool/)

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

Before collecting runtime evidence, [check the frozen trial plan](CONTRIBUTING.md#client-gate)
with `python3 scripts/qualify.py preflight --manifest FILE`. To inspect an interrupted
run offline, use `python3 scripts/client_gate.py --manifest FILE --cell ID --observations DIR --status`.

For a local engine change, [check a real four-bit projection](https://hupe1980.github.io/mrun/docs/benchmarks/#verify-a-packed-projection-on-apple-silicon)
on CPU and Metal using a cached checkpoint. The default tests require no model download.

The window's page lives in `crates/mrun/ui` (Svelte, built to `ui/dist`, which is committed and
embedded at build time, so Rust builds need no Node). After changing it:
`cd crates/mrun/ui && npm ci && npm test && npm run build`. `npm run shots` renders every place
in light and dark from fixed data into `ui/shots/` without a model; the screenshots in
`site/static/screenshots` come from there.

Run `cd crates/mrun/ui && npm run recovery` to simulate five launch problems in light and dark
mode using local Chrome or Chromium. The 12 cases include a 320 CSS pixel layout in each theme.
Run `MRUN_REFLOW=1 npm run recovery` in the same directory for all 80 combinations of problem,
theme and width. Both runs use a stub server and an isolated clipboard. Run `npm run decisions`
to exercise option review, turn selection, restart invalidation and warm swap latency in the built window.

The website is a [Zola](https://www.getzola.org/) site in `site/` (`zola --root site serve`).

## License

MIT OR Apache-2.0; see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). Model
weights keep their own licenses, shown by `mrun pull`.
