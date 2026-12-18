#!/usr/bin/env python3
"""Client gate (002 SC-001, D057): scripted agent tasks through `mrun launch`.

Exploratory runs launch a real client in a temporary copy of each public fixture, grade its
terminal result and edit, and write a private journal. Use --identity before freezing a
manifest. Use --manifest, --cell and --observations to collect and resume typed local trials.
Add --status to check frozen progress offline before starting a server.

A frozen trial requires a dedicated local server at the selected port. It verifies model,
binary and fixture identity and checks per-API request outcomes. On macOS a preflight refuses
another inference server; before loading a model it checks the serving binary’s fit verdict.
"""
import argparse
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

import qualify
from qualify import wilson

ROOT = pathlib.Path(__file__).resolve().parent.parent
TASKS = ROOT / "crates/mrun/tests/clients/tasks"
MRUN = os.environ.get("MRUN", str(ROOT / "target/release/mrun"))
if os.sep in MRUN:
    MRUN = os.path.abspath(MRUN)


def client_args(client, prompt):
    if client == "opencode":
        # A private server per run: the shared background service keeps the working directory
        # it was started in and would edit files there instead of in the task's copy.
        return ["run", "--standalone", "--format", "json", "--auto", prompt]
    if client == "claude-code":
        tools = ["Read", "Edit", "Write", "Glob", "Grep", "Bash(python3:*)", "Bash(ls:*)",
                 "Bash(cat:*)", "Bash(grep:*)"]
        return ["-p", prompt, "--output-format", "json", "--permission-mode", "acceptEdits", "--allowedTools", *tools]
    if client == "codex":
        return ["exec", "--json", "--skip-git-repo-check", "-s", "workspace-write", prompt]
    raise SystemExit(f"unknown client {client}")


GIB = 1 << 30


def server_kind(command):
    """The known inference server a command line runs, or None (mirrors bench/preflight.rs)."""
    tokens = command.split()
    if not tokens:
        return None
    exe = pathlib.Path(tokens[0]).name
    args = tokens[1:]
    if exe.startswith("python") and args:
        if args[:2] == ["-m", "mlx_lm.server"] or args[0].endswith("mlx_lm/server.py"):
            return "mlx_lm"
        exe, args = pathlib.Path(args[0]).name, args[1:]
    if exe in ("mlx_lm.server", "llama-server"):
        return "mlx_lm" if exe == "mlx_lm.server" else exe
    if exe in ("omlx", "rapid-mlx", "splash", "mrun", "ollama") and args[:1] == ["serve"]:
        return exe
    if exe == "ollama" and args[:1] == ["runner"]:
        return exe
    if exe == "mlx_lm" and args[:1] == ["server"]:
        return exe
    return None


def servers_in(ps_text, own, serving_pid=None):
    """Known server kinds in `ps -axo pid=,command=` output, without the process `own`."""
    kinds = set()
    for line in ps_text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) not in (own, serving_pid):
            kind = server_kind(parts[1])
            if kind:
                kinds.add(kind)
    return sorted(kinds)


def top_users(ps_text, n=3):
    """The largest processes by resident memory from `ps -axo rss=,comm=`: names only."""
    rows = []
    for line in ps_text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((int(parts[0]) * 1024, parts[1].rsplit("/", 1)[-1]))
    rows.sort(reverse=True)
    return ", ".join(f"{name} {size / GIB:.1f} GiB" for size, name in rows[:n])


def preflight(model, port):
    """D062: one server at a time, and only into memory that is there."""
    if sys.platform != "darwin":
        return
    # A server already serving on the gate's port (a local model, or a relay to a cloud pod, whose
    # status has no engine cache fields) is the one the gate uses.
    ours = serving(port)
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    ours_pid = server_status(port).get("pid") if ours else None
    others = servers_in(ps, os.getpid(), ours_pid)
    if others:
        raise SystemExit(f"preflight: {', '.join(others)} is running; stop it (and wait until it "
                         f"has exited) before the gate starts mrun")
    if ours:
        return  # the model is loaded already; its memory is in use, not missing
    result = subprocess.run([MRUN, "show", model, "--json"], capture_output=True)
    if result.returncode:
        raise SystemExit(f"preflight: cannot inspect {model}; check 'mrun show {model}'")
    info = json.loads(result.stdout)
    if info.get("status") != "ready":
        raise SystemExit(f"preflight: {model} is not ready; check 'mrun show {model}'")
    fit = info.get("fit")
    if not fit or type(fit.get("fits")) is not bool:
        raise SystemExit(f"preflight: no memory fit verdict for {model}")
    if not fit["fits"]:
        rss = subprocess.run(["ps", "-axo", "rss=,comm="], capture_output=True, text=True).stdout
        raise SystemExit(f"preflight: {model} does not fit the {fit['budget'] / GIB:.1f} GiB "
                         f"budget; largest memory users: {top_users(rss)}. Quit some and rerun")


def serving(port):
    """Whether an mrun server on `port` reports a loaded model on /health."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return bool(json.load(r).get("loaded"))
    except Exception:
        return False


def server_status(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/mrun/status", timeout=5) as r:
            return json.load(r)
    except Exception:
        return {}


def tree_hash(path):
    """Content hash of a fixture tree (bytecode ignored): the run must never change it."""
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        name = f.relative_to(path).as_posix().encode()
        h.update(len(name).to_bytes(4, "big") + name)
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


APIS = {"claude-code": "messages", "codex": "responses", "opencode": "chat"}


def terminal_success(log, client):
    """Read only the client's structured lifecycle events from stdout."""
    success = False
    with log.open(errors="replace") as source:
        for line in source:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind in ("error", "turn.failed"):
                return False
            if client == "claude-code" and kind == "result":
                if event.get("is_error") is not False or event.get("subtype") != "success":
                    return False
                success = True
            elif client == "codex" and kind == "turn.completed":
                success = True
            elif client == "opencode" and kind == "step_finish":
                part = event.get("part")
                if isinstance(part, dict) and part.get("reason") == "stop":
                    success = True
    return success


def request_counts(port, client):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        text = response.read().decode()
    counts = {key: int(value) for key, value in re.findall(
        r'^mrun_requests_total\{api="' + APIS[client] + r'",outcome="([a-z]+)"\} (\d+)$',
        text, re.MULTILINE)}
    if counts.keys() != {"completed", "cancelled", "failed", "rejected"}:
        raise ValueError("missing per-API request counters on the local server")
    return counts


def clean_requests(before, after):
    return after["completed"] > before["completed"] and all(
        after[key] == before[key] for key in ("failed", "rejected", "cancelled"))


def trial_outcome(exit_code, protocol_ok, grader_exit):
    if exit_code == "timeout":
        return "timeout"
    if exit_code != 0:
        return "nonzero-exit"
    if not protocol_ok:
        return "protocol-error"
    return "grader-failure" if grader_exit else "pass"


def client_version(client):
    command = "claude" if client == "claude-code" else client
    version = subprocess.check_output([command, "--version"], text=True, timeout=15)
    match = re.search(r'(?<![\w.])v?(\d+\.\d+\.\d+(?:[-+][\w.-]+)?)(?![\w.])', version)
    if not match:
        raise ValueError(f"could not read {client} version")
    return match.group(1)


def observed_identity(port, client, tasks, timeout):
    st = server_status(port)
    pid = st.get("pid")
    model = st.get("model") or {}
    backend = (st.get("engine") or {}).get("backend") or {}
    numerics = st.get("numerics") or {}
    if (type(pid) is not int or pid < 1 or not model.get("identity") or st.get("pool")
            or numerics.get("gpu_family") in (None, "scripted") or not backend.get("version")):
        raise ValueError("start a dedicated local model with the candidate mrun serve binary first")
    # macOS reports the executable's path in comm. Linux provides the executable itself.
    proc = pathlib.Path(f"/proc/{pid}/exe")
    path = proc if proc.exists() else pathlib.Path(subprocess.check_output(
        ["ps", "-p", str(pid), "-o", "comm="], text=True).strip())
    candidate = shutil.which(MRUN)
    if not candidate or not path.is_file() or not os.path.samefile(path, candidate):
        raise ValueError("MRUN must point to the executable serving this port")
    with path.open("rb") as binary:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: binary.read(1 << 20), b""):
            hasher.update(chunk)
        binary_sha = hasher.hexdigest()
    identity = dict(candidate_sha256=binary_sha, model_sha256=model["identity"], model=model["id"],
                    suite_sha256=qualify.digest([[t, tree_hash(TASKS / t)] for t in tasks]),
                    client=client, client_version=client_version(client), api=APIS[client],
                    collector_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
                    timeout_seconds=str(timeout),
                    numerics=f"{numerics['gpu_family']}/{backend['numerics']}", gpu=numerics["gpu_family"],
                    nax=numerics["nax"], nuvec=backend["version"], kernel_mode=backend["kernels"],
                    launch_route="mrun-launch", mrun=st["version"], lanes=str(st["lanes"]["configured"]),
                    budget_bytes=str(st["budget"]["budget"]))
    if platform.system() == "Darwin":
        identity["macos"] = platform.mac_ver()[0]
    qualify.validate_identity(identity, "client")
    return identity


def collect(args):
    """Freeze verified observations after each trial. An interruption leaves other trials intact."""
    manifest = qualify.parse(qualify.read_file(args.manifest))
    cells = qualify.validate_manifest(manifest)
    cell = cells.get(args.cell)
    if not cell or cell["kind"] != "client" or cell["scope"] not in ("preview", "physical"):
        raise ValueError("select a physical or preview client cell")
    issues = qualify.plan_issues(cell, manifest.get("target_scope", "physical"),
                                set(manifest.get("change_axes", [])))
    if issues:
        raise ValueError("review the selected cell with qualify.py preflight (" +
                         ", ".join(sorted(issues)) + ")")
    client = cell["identity"]["client"]
    tasks = cell["tasks"]
    expected = cell["identity"]
    directory = args.observations
    evidence = qualify.observations(directory) if os.path.lexists(directory) else ()
    report = qualify.classify(manifest, evidence)
    row = next(r for r in report["cells"] if r["id"] == cell["id"])
    if row["status"] == "incomparable":
        raise ValueError("incomparable evidence (" + ", ".join(row["reasons"]) + ")")

    missing = {(item["trial"], item["task"]) for item in row["missing"]}
    queue = [(trial, index, task) for trial in range(1, cell["trials"] + 1)
             for index, task in enumerate(tasks, 1) if (trial, task) in missing]
    failed = row["completed"] - row["metrics"]["successes"]
    upcoming = dict(trial=queue[0][0], task_index=queue[0][1]) if queue else None
    offline = getattr(args, "status", False)
    if offline and args.json:
        print(json.dumps(dict(schema_version=1, cell=cell["id"], expected=row["expected"],
                              completed=row["completed"], failed=failed, remaining=len(queue),
                              next=upcoming), sort_keys=True))
        return 0
    hint = f"next round {queue[0][0]}, task {queue[0][1]}" if queue else "complete"
    summary = (f"{cell['id']}  {row['completed']}/{row['expected']} completed, "
               f"{failed} failed, {len(queue)} remaining, {hint}")
    if offline:
        print(summary)
        return 0
    model = (cell.get("environment", {}) | expected).get("model")
    if model and args.model and args.model != model:
        raise ValueError("--model differs from the frozen model ID")
    if not queue:
        print(summary)
        return int(bool(failed))

    available = {p.name for p in TASKS.iterdir() if p.is_dir()}
    if any(t not in available for t in tasks):
        raise ValueError("manifest tasks must use exact fixture directory names")
    mid = report["manifest_id"]
    pending = [(trial, task, directory / (qualify.digest([mid, cell["id"], task, trial]) + ".json"))
               for trial, _, task in queue]
    if any(os.path.lexists(path) for _, _, path in pending):
        raise ValueError("pending output already occupied, preserve imported evidence as JSONL")

    def verify(model):
        seen = observed_identity(args.port, client, tasks, args.timeout)
        model = model or seen["model"]
        if args.model and args.model != model:
            raise ValueError("--model differs from the dedicated server model ID")
        if seen.get("model") != model or any(seen.get(k) != v for k, v in expected.items()):
            raise ValueError("live identity differs from the frozen cell, use --identity to inspect")
        return model

    keep_awake()
    print(summary, flush=True)
    logdir = None
    for trial, task, path in pending[:args.limit]:
        model = verify(model)
        preflight(model, args.port)
        if logdir is None:
            directory.mkdir(parents=True, exist_ok=True)
            logdir = pathlib.Path(tempfile.mkdtemp(prefix="gate-logs-"))
            print(f"Private client logs: {logdir}", flush=True)
        pid = server_status(args.port).get("pid")
        if type(pid) is not int or pid < 1:
            raise ValueError("dedicated server unavailable before trial")
        outcome = run_one(client, task, model, args.port, args.timeout, logdir, frozen=True)["outcome"]
        verify(model)
        if server_status(args.port).get("pid") != pid:
            raise ValueError("server restarted during the trial")
        record = dict(schema_version=1, manifest_id=mid, cell_id=cell["id"], task=task,
                      trial=trial, identity=expected, metrics={}, outcome=outcome)
        # Publish only complete records and never replace a peer's result.
        with tempfile.NamedTemporaryFile(dir=directory.parent, delete=False) as temp:
            temp_path = pathlib.Path(temp.name)
            try:
                temp.write(qualify.canonical(record))
                temp.flush()
                os.link(temp_path, path)
            finally:
                temp_path.unlink(missing_ok=True)
        print(f"{client}  {task}  {trial}/{cell['trials']}  {outcome}", flush=True)
        failed += outcome != "pass"
    if args.limit and args.limit < len(queue):
        print("Trial limit reached. Reuse this manifest to resume.", flush=True)
    return int(bool(failed))


def end_group(process):
    """End the client or grader and descendants, including a child outliving its parent."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_one(client, task, model, port, timeout, logdir, frozen=False):
    fixture = TASKS / task
    pristine = tree_hash(fixture)
    prompt = (fixture / "PROMPT.txt").read_text().strip()
    with tempfile.TemporaryDirectory(prefix=f"gate-{task}-") as temp:
        return run_copy(client, task, model, port, timeout, logdir, frozen, fixture, pristine,
                        prompt, pathlib.Path(temp))


def run_copy(client, task, model, port, timeout, logdir, frozen, fixture, pristine, prompt, work):
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    for item in fixture.iterdir():
        if item.name in ("PROMPT.txt", "check.sh", "__pycache__"):
            continue
        if item.is_dir():
            shutil.copytree(item, work / item.name, ignore=skip)
        else:
            shutil.copy2(item, work / item.name)
    subprocess.run(["git", "init", "-q"], cwd=work, check=True)
    subprocess.run(["git", "add", "-A"], cwd=work, check=True)
    subprocess.run(["git", "-c", "user.name=gate", "-c", "user.email=gate@local", "commit", "-qm",
                    "fixture"], cwd=work, check=True)
    # PWD too: OpenCode takes its project root from PWD, not from the process working directory.
    env = dict(os.environ, MRUN_PORT=str(port), PWD=str(work))
    before = server_status(port).get("cache") or {}
    counters = request_counts(port, client) if frozen else None
    started = time.monotonic()
    log = logdir / f"{client}-{task}-{time.time_ns()}.log"
    stalled = None
    with open(log, "w") as out, log.with_suffix(".stderr").open("w") as err:
        # Own process group: a timeout must also end the client `mrun launch` started, or it
        # keeps the server's single lane busy and every later run queues behind it.
        start_flags = [] if frozen or serving(port) else ["--yes"]
        p = subprocess.Popen([MRUN, "launch", client, "--model", model, *start_flags, "--",
                              *client_args(client, prompt)], cwd=work, env=env, stdout=out,
                             stderr=err, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        try:
            exit_code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            exit_code = "timeout"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/mrun/status", timeout=5) as r:
                    stalled = json.load(r).get("requests")
            except Exception:
                pass
            end_group(p)
    elapsed = time.monotonic() - started
    with log.with_suffix(".grader").open("w") as output:
        grader = subprocess.Popen(["sh", str(fixture / "check.sh")], cwd=work,
                                  env=dict(os.environ, FIXTURE=str(fixture)),
                                  stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            grader_exit = grader.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            end_group(grader)
            grader_exit = "timeout"
    after = server_status(port).get("cache") or {}
    protocol_ok = terminal_success(log, client)
    if frozen:
        protocol_ok = clean_requests(counters, request_counts(port, client)) and protocol_ok
    outcome = trial_outcome(exit_code, protocol_ok, grader_exit)
    delta = lambda k: (after.get(k) or 0) - (before.get(k) or 0)
    # Turns that could reuse the model's own previous reply, and turns that did (003 FR-020).
    splice = lambda st, field: sum(v.get(field, 0) for v in (st.get("splice") or {}).values())
    turns_seen = splice(after, "seen") - splice(before, "seen")
    turns_spliced = splice(after, "spliced") - splice(before, "spliced")
    for cache in fixture.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    if tree_hash(fixture) != pristine:
        raise SystemExit(f"{client} changed the fixture {fixture} outside its working copy; "
                         f"restore it (git status) and fix the client's isolation. Log: {log}")
    return {"client": client, "task": task, "model": model, "passed": outcome == "pass",
            "outcome": outcome,
            "exit": exit_code, "seconds": round(elapsed, 1), "prompt_tokens": delta("prompt_tokens_total"),
            "cached_tokens": delta("cached_tokens_total"), "spliced_tokens": delta("spliced_tokens_total"),
            "turns_seen": turns_seen, "turns_spliced": turns_spliced,
            "log": str(log), "stalled_requests": stalled}


def keep_awake():
    # Keep the Mac awake for the whole gate (an overnight sleep broke a 90-run gate).
    if sys.platform == "darwin" and not os.environ.get("CLIENT_GATE_AWAKE"):
        os.environ["CLIENT_GATE_AWAKE"] = "1"
        os.execvp("caffeinate", ["caffeinate", "-dimsu", sys.executable, *sys.argv])


def main():
    class GateParser(argparse.ArgumentParser):
        def error(self, message):
            if "--status" in sys.argv and not message.startswith(("--status ", "cannot review ")):
                message = "invalid status arguments, see --help"
            super().error(message)

    ap = GateParser(allow_abbrev=False)
    ap.add_argument("--model", help="exploratory default: qwen3.6; frozen cells use the loaded model ID")
    ap.add_argument("--clients", default="claude-code,codex,opencode")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("benchmark-results/client-gate.jsonl"),
                    help="private exploratory trial journal (default: benchmark-results/client-gate.jsonl)")
    ap.add_argument("--manifest", type=pathlib.Path, help="frozen qualification manifest")
    ap.add_argument("--cell", help="client cell to collect from the manifest")
    ap.add_argument("--observations", type=pathlib.Path, help="typed observations directory")
    ap.add_argument("--limit", type=int, help="maximum new trials to collect from this cell on this invocation")
    ap.add_argument("--identity", action="store_true", help="inspect a running local server and one client before freezing a manifest")
    ap.add_argument("--self-test", action="store_true", help="check the Wilson bound and exit")
    ap.add_argument("--status", action="store_true", help="inspect frozen trial progress offline")
    ap.add_argument("--json", action="store_true", help="emit --status as versioned JSON")
    a = ap.parse_args()
    if a.json and not a.status:
        ap.error("--json requires --status")
    if a.status:
        if not all((a.manifest, a.cell, a.observations)):
            ap.error("--status requires --manifest, --cell and --observations")
        if (a.identity or a.self_test or a.limit is not None or a.tasks or a.model
                or a.port is not None or a.out != ap.get_default("out") or a.timeout != ap.get_default("timeout")
                or a.clients != ap.get_default("clients") or a.runs != ap.get_default("runs")):
            ap.error("--status takes only frozen inputs and optional --json")
        try:
            return collect(a)
        except (OSError, ValueError, RecursionError):
            ap.error("cannot review frozen inputs, check the manifest, cell and observations")
    if a.self_test:
        # 002 SC-001: 30/30 → 0.886, 29/30 → 0.833 meet the 0.8 bound; 28/30 → 0.787 does not.
        for k, want, meets in ((30, 0.886, True), (29, 0.833, True), (28, 0.787, False)):
            lo = wilson(k, 30)[0]
            assert abs(lo - want) < 0.0015 and (lo >= 0.8) == meets, (k, lo)
        print("wilson ok")
        ps = (" 1 /sbin/launchd\n 7 /Applications/Ollama.app/Contents/Resources/ollama serve\n"
              " 8 /opt/homebrew/bin/mrun serve --model qwen3.6\n 9 /venv/bin/python -m mlx_lm.server\n"
              " 10 mrun bench --compare\n 11 llama-server -m q.gguf\n 12 omlx serve --model-dir d\n")
        assert servers_in(ps, 1) == ["llama-server", "mlx_lm", "mrun", "ollama", "omlx"], servers_in(ps, 1)
        assert servers_in(ps, 8) == ["llama-server", "mlx_lm", "ollama", "omlx"]
        rss = "33868800 /S/com.apple.Virtualization.VirtualMachine\n100 launchd\n4508876 /x/rust-analyzer\n"
        assert top_users(rss, 2) == "com.apple.Virtualization.VirtualMachine 32.3 GiB, rust-analyzer 4.3 GiB"
        print("preflight ok")
        return 0
    if a.port is None:
        try:
            a.port = int(os.environ.get("MRUN_PORT", 8484))
        except ValueError:
            ap.error("MRUN_PORT must be an integer")
    if a.runs <= 0 or a.timeout <= 0 or not 0 < a.port <= 65535:
        ap.error("runs and timeout must be positive, port must be between 1 and 65535")
    if a.limit is not None and (a.limit < 1 or not a.manifest):
        ap.error("--limit requires a manifest and a positive trial count")
    if any((a.manifest, a.cell, a.observations)):
        if not all((a.manifest, a.cell, a.observations)):
            ap.error("provide --manifest, --cell and --observations together")
        if a.identity or a.tasks or a.clients != ap.get_default("clients") or a.runs != ap.get_default("runs"):
            ap.error("the manifest supplies clients, tasks and trials")
        return collect(a)
    clients = a.clients.split(",")
    if set(clients) - set(APIS) or len(set(clients)) != len(clients):
        ap.error("select unique clients from " + ", ".join(APIS))
    tasks = sorted(p.name for p in TASKS.iterdir() if p.is_dir())
    if a.tasks:
        requested = a.tasks.split(",")
        by_name = {key: t for t in tasks for key in (t, t.split("-")[0])}
        if any(key not in by_name for key in requested):
            ap.error("unknown task; use fixture names or their two-digit prefixes")
        tasks = [by_name[key] for key in requested]
        if len(set(tasks)) != len(tasks):
            ap.error("each task must appear once")
    if a.identity:
        if len(clients) != 1 or a.manifest or a.cell or a.observations:
            ap.error("--identity takes one --clients value and no collection options")
        print(json.dumps(observed_identity(a.port, clients[0], tasks, a.timeout), indent=2, sort_keys=True))
        return 0
    keep_awake()
    a.model = a.model or "qwen3.6"

    logdir = pathlib.Path(tempfile.mkdtemp(prefix="gate-logs-"))
    rows = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a") as out:
        for client in a.clients.split(","):
            for run in range(1, a.runs + 1):
                for task in tasks:
                    preflight(a.model, a.port)
                    r = run_one(client, task, a.model, a.port, a.timeout, logdir)
                    r["run"] = run
                    rows.append(r)
                    out.write(json.dumps(r) + "\n")
                    out.flush()
                    mark = "pass" if r["passed"] else "FAIL"
                    print(f"{client:12} run {run} {task:24} {mark}  {r['seconds']:6.1f}s  "
                          f"cached {r['cached_tokens']}/{r['prompt_tokens']}", flush=True)
    print(f"\nmodel {a.model}; logs in {logdir}")
    print(f"{'client':12} {'passed':>9} {'rate':>6}  {'wilson 95%':>15}  {'median s':>8}  {'cached':>7}  {'spliced':>9}")
    for client in a.clients.split(","):
        rs = [r for r in rows if r["client"] == client]
        k, n = sum(r["passed"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        secs = sorted(r["seconds"] for r in rs)
        med = secs[len(secs) // 2] if secs else 0
        p, c = sum(r["prompt_tokens"] for r in rs), sum(r["cached_tokens"] for r in rs)
        gate = "exploratory run"
        seen, spliced = sum(r["turns_seen"] for r in rs), sum(r["turns_spliced"] for r in rs)
        print(f"{client:12} {k:>4}/{n:<4} {k / max(n, 1):6.0%}  [{lo:.2f}, {hi:.2f}]  {med:8.1f}  "
              f"{c / max(p, 1):7.0%}  {spliced:>4}/{seen:<4}  {gate}")
    failed = [f"{r['client']}/{r['task']}/run{r['run']}" for r in rows if not r["passed"]]
    if failed:
        print("failed:", ", ".join(failed))
    return int(bool(failed))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        sys.exit(f"client gate: {error}")
