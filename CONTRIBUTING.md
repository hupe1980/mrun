# Contributing to mrun

mrun is 0.x: minor versions may break.

You need Rust (the version in `rust-toolchain.toml`) and, on a Mac, Xcode's Metal toolchain
(`xcodebuild -downloadComponent MetalToolchain`), which compiles the GPU kernels into the binary;
without it they compile at first start (`mrun doctor` says so).

```sh
cargo build --release      # the binary, with the engine (nuvec)
cargo test --workspace     # every Rust suite, on the CPU and the GPU if there is one
```

On Linux the engine uses an NVIDIA GPU when the driver is ready. CI has none, so a change to the
engine's device code also needs a run on one. This fails if the GPU is not used:

```sh
MRUN_TEST_DEVICE=gpu cargo test --release -p mrun-engine --features engine,test-support
```

Before a pull request, also run what CI runs:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --no-default-features --all-targets -- -D warnings   # the Linux agent
cargo test --workspace --no-default-features
```

Remote GPU mode: its tests run on loopback with a stub upstream and need no account. A live
check costs money and needs a RunPod key (`mrun cloud login`, or `RUNPOD_API_KEY`) and a Linux
build of the agent, cross-built on the Mac:

```sh
cargo install cargo-zigbuild && rustup target add x86_64-unknown-linux-gnu
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28 --no-default-features -p mrun
```

Run the transport checks on a CPU pod first ($0.06/h):
`mrun cloud up stub --cpu --agent-file target/x86_64-unknown-linux-gnu/release/mrun` (both flags are
hidden from `--help`). Finish with `mrun cloud down`.

## The window and the website

The window's page is in `crates/mrun/ui` (Svelte). Its build, `ui/dist`, is committed and embedded in
the binary, so Rust builds need no Node. After a change, in that folder:

```sh
npm ci && npm test && npm run build
npm run shots       # every place in light and dark, on fixed data, into ui/shots/
npm run recovery    # launch problems in the built window (MRUN_REFLOW=1: every width and theme)
npm run decisions   # option review, turn selection and restarts in the built window
```

`shots`, `recovery` and `decisions` need Chrome or Chromium, not a model. The screenshots in
`site/static/screenshots` come from `npm run shots`.

The website is a [Zola](https://www.getzola.org/) site in `site/`: `zola --root site serve`.

## Tests with real models

The default tests download nothing. Tests that need weights are ignored by default and use models you
have pulled:

```sh
cargo test --release -p mrun-engine --features engine,test-support --test exactness -- --ignored
```

`tests/client_gate/local_routes.py` checks the three APIs against a real model. Stop other local
servers first; it starts its own:

```sh
MRUN=target/release/mrun python3 tests/client_gate/local_routes.py qwen3.6
```

## Client gate

The client gate runs ten coding tasks three times through `mrun launch` with Claude Code, Codex and
OpenCode. A client passes when the lower end of the Wilson 95 % interval is at least 0.8. For a quick
try with a pulled model:

```sh
cargo build --release --locked
python3 scripts/client_gate.py --model qwen3.5 --clients codex --runs 1 --tasks 01,09 \
  --out benchmark-results/client-smoke.jsonl
```

Published results come from a frozen plan, the manifest. It names the binary, model, clients, tasks and
settings before the first trial. [Schema and example](tests/qualification/)

1. Start a server for the run and print each client's identity for the manifest:

   ```sh
   export MRUN="$PWD/target/release/mrun"
   "$MRUN" serve --model qwen3.6 --port 8484 --detach
   python3 scripts/client_gate.py --identity --clients codex --tasks 01,02,03,04,05,06,07,08,09,10
   ```

2. Check the manifest, collect the trials and write the report:

   ```sh
   python3 scripts/qualify.py preflight --manifest "$MANIFEST"
   python3 scripts/client_gate.py --manifest "$MANIFEST" --cell "$CELL" --observations "$OBSERVATIONS"
   python3 scripts/qualify.py report --manifest "$MANIFEST" --observations "$OBSERVATIONS" \
     --out benchmark-results/report
   ```

Run the same command again to continue an interrupted run; `--status` shows what is left and `--limit 1`
runs one trial. Failed trials and timeouts count and are never repeated. Do not change the collector or
the manifest during a run. A new manifest needs a new observations directory. Keep private logs out of
it. The [tasks and their checkers](crates/mrun/tests/clients/tasks/) are in the repository.

## Hardware reports

mrun is tested on a Mac with M4 Pro and 48 GB and on an NVIDIA L40S. Smaller Macs are simulated with
`--budget-gib`, which cannot show the speed of another chip or real memory pressure. Reports are most
useful for:

- M1, M2 and M3 Macs, and Macs with 16 or 24 GB,
- M5 Macs, with the NAX kernels (the default) and with `NUVEC_NAX=off`,
- any NVIDIA GPU other than the L40S.

1. Build mrun (see the [README](README.md#install)) and pull the model `mrun ls` marks as
   the default.
2. Run `mrun doctor --report`. It prints a Markdown block with the mrun version, the
   hardware, the system, the pulled models and the findings. It contains no prompts and shows your home
   directory as `~`; read it before you paste it.
3. Optionally run `mrun bench` (for example `mrun bench --suite agent`) and keep its
   `result.json` and `report.md`. Note whether the computer was otherwise idle.
4. Open a [hardware report](https://github.com/hupe1980/mrun/issues/new?template=hardware-report.yml)
   issue with the block, the bench files and which models you ran.
