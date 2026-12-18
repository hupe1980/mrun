"""Opt-in local model smoke test. Run after GPU tests, one alias at a time.

MRUN=target/debug/mrun python3 tests/client_gate/local_routes.py qwen3.5 qwen3.6
"""
import argparse
import http.client
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import client_gate as gate


def probe(port, model, route, stream):
    prompt = "Return the string OK."
    fields = ({"input": prompt, "max_output_tokens": 16} if route == "responses" else
              {"messages": [{"role": "user", "content": prompt}], "max_tokens": 16})
    body = json.dumps(dict(model=model, stream=stream, **fields))
    # Direct loopback only. No proxy settings or redirects.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", "/v1/" + route, body,
                     {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{route} returned HTTP {response.status}")
        raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise RuntimeError("unexpected response size")
        if not stream:
            result = json.loads(raw)
            usage = result["usage"]
            if result["model"] != model or usage.get("input_tokens", usage.get("prompt_tokens", 0)) <= 0:
                raise RuntimeError(f"{route} missing model or usage")
            return
        if response.headers.get_content_type() != "text/event-stream":
            raise RuntimeError(f"{route} missing event stream")
        lines = [line for line in raw.splitlines() if line.startswith((b"event:", b"data:"))]
        if route == "chat/completions":
            valid = lines and lines[-1] == b"data: [DONE]"
        else:
            events = [line.split(b":", 1)[1].strip() for line in lines if line.startswith(b"event:")]
            ends = {b"message_stop"} if route == "messages" else {b"response.completed", b"response.incomplete"}
            valid = events and events[-1] in ends and b"error" not in events
        if not valid:
            raise RuntimeError(f"{route} missing terminal event")
    finally:
        conn.close()


def exercise(model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    gate.preflight(model, port)
    command = [gate.MRUN, "serve", "--port", str(port), "--model", model, "--lanes", "1",
               "--vision", "off", "--speculation", "off", "--context", "8192"]
    process = subprocess.Popen(command)
    try:
        deadline = time.monotonic() + 180
        while process.poll() is None and time.monotonic() < deadline:
            if gate.serving(port) and gate.server_status(port).get("pid") == process.pid:
                break
            time.sleep(1)
        else:
            raise RuntimeError(f"{model} dedicated server did not become ready")
        for client, route in (("claude-code", "messages"), ("opencode", "chat/completions"),
                              ("codex", "responses")):
            before = gate.request_counts(port, client)
            for stream in (False, True):
                probe(port, model, route, stream)
            after = gate.request_counts(port, client)
            if not gate.clean_requests(before, after) or after["completed"] != before["completed"] + 2:
                raise RuntimeError(f"{route} expected exactly two clean requests")
            print(model, route, "JSON and stream passed", flush=True)
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=("qwen3.5", "qwen3.6"))
    try:
        for alias in parser.parse_args().models:
            exercise(alias)
    except (RuntimeError, ValueError, OSError, http.client.HTTPException) as error:
        sys.exit(f"route check: {error}")
