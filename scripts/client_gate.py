#!/usr/bin/env python3
"""Client gate (002 SC-001, D057): scripted agent tasks through `mrun launch`.

Exploratory runs launch a real client in a temporary copy of each public fixture, grade its
terminal result and edit, and write a private journal. Use --identity before freezing a
manifest. Use --manifest, --cell and --observations to collect and resume typed local trials.

A frozen trial requires a dedicated local server at the selected port. It verifies model,
binary and fixture identity and checks per-API request outcomes. On macOS a preflight refuses
another inference server; when starting a model it also checks available memory plus a margin.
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
MARGIN = 6 * GIB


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


def available_from_vm_stat(text):
    """free + inactive + purgeable + speculative pages, in bytes (as mrun's budget counts)."""
    lines = text.splitlines()
    page = int(lines[0].split("page size of ")[1].split()[0])
    counts = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        value = value.strip().rstrip(".")
        if value.isdigit():
            counts[key.strip()] = int(value)
    keys = ("Pages free", "Pages inactive", "Pages purgeable", "Pages speculative")
    return sum(counts.get(k, 0) for k in keys) * page


def top_users(ps_text, n=3):
    """The largest processes by resident memory from `ps -axo rss=,comm=`: names only."""
    rows = []
    for line in ps_text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((int(parts[0]) * 1024, parts[1].rsplit("/", 1)[-1]))
    rows.sort(reverse=True)
    return ", ".join(f"{name} {size / GIB:.1f} GiB" for size, name in rows[:n])


def model_size(model):
    """Bytes of `model` from `mrun ls --json` (an alias or a repo id); None when unknown."""
    try:
        rows = json.loads(subprocess.run([MRUN, "ls", "--json"], capture_output=True,
                                         check=True).stdout)
    except Exception:
        return None
    for row in rows:
        if model in (row.get("alias"), row.get("repo")):
            return row.get("size")
    return None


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
    size = model_size(model)
    if size is None:
        raise SystemExit(f"preflight: {model} is not in 'mrun ls --json'; pull it first")
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    available = available_from_vm_stat(vm)
    if available < size + MARGIN:
        rss = subprocess.run(["ps", "-axo", "rss=,comm="], capture_output=True, text=True).stdout
        raise SystemExit(f"preflight: {model} needs {size / GIB:.1f} GiB plus a "
                         f"{MARGIN / GIB:.0f} GiB margin, but only {available / GIB:.1f} GiB are "
                         f"available; largest memory users: {top_users(rss)}. Quit some and rerun")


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
    client = cell["identity"]["client"]
    tasks = cell["tasks"]
    available = {p.name for p in TASKS.iterdir() if p.is_dir()}
    if any(t not in available for t in tasks):
        raise ValueError("manifest tasks must use exact fixture directory names")
    expected = cell["identity"]

    def verify():
        seen = observed_identity(args.port, client, tasks, args.timeout)
        if any(seen.get(k) != v for k, v in expected.items()):
            raise ValueError("live identity differs from the frozen cell; use --identity to inspect")
        if args.model and args.model != seen["model"]:
            raise ValueError("--model differs from the dedicated server's model ID; omit it to use the frozen cell")
        return seen

    observed = verify()
    model = observed["model"]
    seen = {k: observed[k] for k in expected}
    args.observations.mkdir(parents=True, exist_ok=True)
    mid = qualify.digest(manifest)
    logdir = pathlib.Path(tempfile.mkdtemp(prefix="gate-logs-"))
    print(f"Private client logs: {logdir}", flush=True)
    failed = False
    collected = 0
    for trial in range(1, cell["trials"] + 1):
        for task in tasks:
            record = dict(schema_version=1, manifest_id=mid, cell_id=cell["id"], task=task,
                          trial=trial, identity=seen, metrics={})
            path = args.observations / (qualify.digest([mid, cell["id"], task, trial]) + ".json")
            if path.exists():
                existing = qualify.parse(qualify.read_file(path))
                outcome = existing.pop("outcome", None)
                if existing != record or outcome not in qualify.CLIENT_OUTCOMES:
                    raise ValueError("existing observation conflicts with this trial")
            else:
                if args.limit is not None and collected >= args.limit:
                    print("Trial limit reached. Reuse this manifest to resume.", flush=True)
                    return int(failed)
                preflight(model, args.port)
                verify()
                pid = server_status(args.port).get("pid")
                row = run_one(client, task, model, args.port, args.timeout, logdir, frozen=True)
                verify()
                if not pid or server_status(args.port).get("pid") != pid:
                    raise ValueError("server restarted during the trial")
                outcome = row["outcome"]
                # A same-filesystem hard link publishes a completed file without replacing a peer's result.
                with tempfile.NamedTemporaryFile(dir=args.observations.parent, delete=False) as temp:
                    temp_path = pathlib.Path(temp.name)
                    try:
                        temp.write(qualify.canonical(dict(record, outcome=outcome)))
                        temp.flush()
                        os.link(temp_path, path)
                        collected += 1
                    finally:
                        temp_path.unlink(missing_ok=True)
            print(f"{client}  {task}  {trial}/{cell['trials']}  {outcome}", flush=True)
            failed |= outcome != "pass"
    return int(failed)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="exploratory default: qwen3.6; frozen cells use the loaded model ID")
    ap.add_argument("--clients", default="claude-code,codex,opencode")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--port", type=int, default=int(os.environ.get("MRUN_PORT", 8484)))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("benchmark-results/client-gate.jsonl"),
                    help="private exploratory trial journal (default: benchmark-results/client-gate.jsonl)")
    ap.add_argument("--manifest", type=pathlib.Path, help="frozen qualification manifest")
    ap.add_argument("--cell", help="client cell to collect from the manifest")
    ap.add_argument("--observations", type=pathlib.Path, help="typed observations directory")
    ap.add_argument("--limit", type=int, help="maximum new trials to collect from this cell on this invocation")
    ap.add_argument("--identity", action="store_true", help="inspect a running local server and one client before freezing a manifest")
    ap.add_argument("--self-test", action="store_true", help="check the Wilson bound and exit")
    a = ap.parse_args()
    if a.self_test:
        # 002 SC-001: 30/30 → 0.886, 29/30 → 0.833 meet the 0.8 bound; 28/30 → 0.787 does not.
        for k, want, meets in ((30, 0.886, True), (29, 0.833, True), (28, 0.787, False)):
            lo = wilson(k, 30)[0]
            assert abs(lo - want) < 0.0015 and (lo >= 0.8) == meets, (k, lo)
        print("wilson ok")
        vm = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 10.\n"
              "Pages active: 99.\nPages inactive: 20.\nPages speculative: 3.\nPages purgeable: 1.\n")
        assert available_from_vm_stat(vm) == 34 * 16384
        ps = (" 1 /sbin/launchd\n 7 /Applications/Ollama.app/Contents/Resources/ollama serve\n"
              " 8 /opt/homebrew/bin/mrun serve --model qwen3.6\n 9 /venv/bin/python -m mlx_lm.server\n"
              " 10 mrun bench --compare\n 11 llama-server -m q.gguf\n 12 omlx serve --model-dir d\n")
        assert servers_in(ps, 1) == ["llama-server", "mlx_lm", "mrun", "ollama", "omlx"], servers_in(ps, 1)
        assert servers_in(ps, 8) == ["llama-server", "mlx_lm", "ollama", "omlx"]
        rss = "33868800 /S/com.apple.Virtualization.VirtualMachine\n100 launchd\n4508876 /x/rust-analyzer\n"
        assert top_users(rss, 2) == "com.apple.Virtualization.VirtualMachine 32.3 GiB, rust-analyzer 4.3 GiB"
        print("preflight ok")
        return 0
    if a.runs <= 0 or a.timeout <= 0 or not 0 < a.port <= 65535:
        ap.error("runs and timeout must be positive, port must be between 1 and 65535")
    if a.limit is not None and (a.limit < 1 or not a.manifest):
        ap.error("--limit requires a manifest and a positive trial count")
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
    # Keep the Mac awake for the whole gate (an overnight sleep broke a 90-run gate).
    if sys.platform == "darwin" and not os.environ.get("CLIENT_GATE_AWAKE"):
        os.environ["CLIENT_GATE_AWAKE"] = "1"
        os.execvp("caffeinate", ["caffeinate", "-dimsu", sys.executable, *sys.argv])
    if any((a.manifest, a.cell, a.observations)):
        if not all((a.manifest, a.cell, a.observations)):
            ap.error("provide --manifest, --cell and --observations together")
        if a.tasks or a.clients != ap.get_default("clients") or a.runs != ap.get_default("runs"):
            ap.error("the manifest supplies clients, tasks and trials")
        return collect(a)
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
