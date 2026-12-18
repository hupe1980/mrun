# Contributing to mrun

mrun is 0.x: minor versions may break.

You need Rust (the version in `rust-toolchain.toml`) and, on a Mac, Xcode's Metal toolchain
(`xcodebuild -downloadComponent MetalToolchain`), which compiles the GPU kernels into the binary;
without it they compile at first start (`mrun doctor` says so).

```sh
cargo build --release      # the binary, with the engine (nuvec)
cargo test --workspace     # every Rust suite, CPU and GPU (a Mac)
```

Before a pull request, also run what CI runs:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --no-default-features --all-targets -- -D warnings   # the Linux agent
cargo test --workspace --no-default-features
```

Remote GPU mode: its tests run on loopback with a stub upstream and need no account. A live
check needs a RunPod key in `RUNPOD_API_KEY` or `./.env` (git-ignored; never commit or log it) and
a Linux build of the agent, cross-built on the Mac:

```sh
cargo install cargo-zigbuild && rustup target add x86_64-unknown-linux-gnu
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28 --no-default-features -p mrun
```

Run the transport checks on a CPU pod first (`mrun cloud up --cpu --model stub`, $0.06/h), name test pods
`mrun-test-*`, and finish with `mrun cloud down`.

## Client gate

From the repository root, reproduce the example qualification report using only Python's standard library.

```sh
python3 scripts/qualify.py preflight --manifest tests/qualification/manifest.json
python3 scripts/qualify.py report --manifest tests/qualification/manifest.json \
  --observations tests/qualification/observations --out benchmark-results/example
cat benchmark-results/example/qualification.md
```

Preflight checks the plan without loading weights or contacting clients. Add `--json` for the manifest digest, readiness flag and sorted cell issues. Exit 0 means required cells are ready for collection, 1 means a required cell needs correction and 2 means invalid input. Optional issues stay visible. The collector checks the selected cell independently, including optional previews. Use the exploratory command below for smaller schedules. After changing a manifest, start a separate observations directory.

The example deliberately contains a cache mismatch. Its expected verdict is `blocked`. A successful render exits zero for every valid verdict. CI checking promotion should read the JSON `verdict` field. A short exploratory run on a Mac with Metal, a pulled model and the selected client installed takes this form.

```sh
cargo build --release --locked
python3 scripts/client_gate.py --model qwen3.5 --clients codex --runs 1 --tasks 01,09 \
  --out benchmark-results/client-smoke.jsonl
```

To exercise the three APIs with real weights and simulated requests, finish the other GPU tests first and stop any local inference server. With both aliases pulled, run the following command after the release build. Pass one alias to check only that model.

```sh
MRUN=target/release/mrun python3 tests/client_gate/local_routes.py qwen3.5 qwen3.6
```

The test starts and stops a dedicated loopback server for each alias in sequence. It checks JSON, stream termination and per-API counters. It runs no coding client and produces no edit-quality observations.

For a qualification claim, start a dedicated candidate server and capture the observed identity for each client before running any trials.

```sh
export MRUN="$PWD/target/release/mrun"
"$MRUN" serve --model qwen3.6 --port 8484 --detach
python3 scripts/client_gate.py --identity --clients codex --tasks 01,02,03,04,05,06,07,08,09,10
```

Freeze the ordered tasks, three trials per task, and one cell per client. Record hardware and settings under `environment` and use distinct executable hashes for baseline and candidate. Keep the collector, timeout and dedicated server fixed. The collector reads the loaded model ID. [Manifest schema and example](tests/qualification/)

```sh
python3 scripts/qualify.py preflight --manifest "$MANIFEST" &&
python3 scripts/client_gate.py --manifest "$MANIFEST" --cell "$CELL" \
  --observations "$OBSERVATIONS"
python3 scripts/qualify.py report --manifest "$MANIFEST" --observations "$OBSERVATIONS" \
  --out benchmark-results/physical
```

Before starting the server, add `--status` to the frozen client command to see completed, failed and remaining trials and the next round and task number. Add `--json` for automation. A missing directory starts at zero. Status exits 0 for readable, comparable evidence even if trials failed. Collection exits 1 if any stored or new trial failed. The report applies the separate Wilson threshold.

Keep one collector per server and observations directory. Both individual JSON files and consolidated JSONL work. Exact duplicates count once. Conflicts prevent collection. Keep the original manifest and collector for an interrupted run because the collector hash is frozen.

Use `--limit 1` to check the first trial. Rerunning resumes missing trials and retains failures. Each trial needs a clean client exit, a terminal success event, a request on the expected API and a passing fixture check. A timeout counts as a failure. Qualification requires at least ten tasks, three trials each and a Wilson 95% lower bound of 0.8 per client. Keep private logs and exploratory JSONL outside the observations directory. [Task fixtures and checkers](crates/mrun/tests/clients/tasks/)

## Hardware reports

mrun is qualified on one Mac: the maintainer's M4 Pro with 48 GB. Smaller Macs are
simulated there with `--budget-gib` set to their measured working set, which reproduces fit, the
default model, the 64K floor and admission. What simulation cannot show is published as
unmeasured until someone measures it:

- cancellation latency on a slower GPU (M1, M2, M3),
- speed on an M5, with the NAX kernels (on by default) and with `NUVEC_NAX=off`,
- real memory pressure on a 16 or 24 GB Mac (other apps, swap).

If you have one of these Macs, a report helps everyone:

1. Build mrun (see the [README](README.md#quick-start)) and pull the model this Mac defaults to
   (`mrun ls` shows it).
2. Run `mrun doctor --report`. It prints a Markdown block with the mrun version and numerics
   class, chip and GPU family, physical memory, Metal's recommended working set, macOS version, NAX
   availability, the pulled models with their identity, the calibration table and the doctor
   findings. It contains no prompts and shows your home directory as `~`; read it before you
   paste it.
3. Optionally run `mrun bench` (for example `mrun bench --suite agent`) and keep its
   `result.json` and `report.md`. Note whether the Mac was otherwise idle.
4. Open a [hardware report](https://github.com/hupe1980/mrun/issues/new?template=hardware-report.yml)
   issue with the block, the bench files and which models you ran.

Contributed results are listed on the
[benchmarks page](https://hupe1980.github.io/mrun/docs/benchmarks/) by contributor, chip and date,
with your handle if you want. They never gate a release.
