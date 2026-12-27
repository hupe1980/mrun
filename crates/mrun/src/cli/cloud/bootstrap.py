# mrun pod bootstrap. Runs as `python3 -c "exec(os.environ['MRUN_BOOTSTRAP'])"`
# in the pod: fetches the agent from MRUN_AGENT_URL, or accepts one upload (`PUT /mrun/agent`
# with the pod token) on the agent port; checks MRUN_AGENT_SHA256; runs `<agent> agent`.
# The pod bills while it runs, and RunPod restarts a container that exits: without an agent after
# LIMIT seconds, or once the agent is gone, it stops its own pod with the pod-scoped key.
import hashlib, hmac, http.server, json, os, subprocess, threading, time, urllib.request

DST = "/tmp/mrun-agent"
WANT = os.environ["MRUN_AGENT_SHA256"].strip().lower()
PORT = int(os.environ.get("MRUN_AGENT_PORT", "8000"))
TOKEN = os.environ["MRUN_POD_TOKEN"]
URL = os.environ.get("MRUN_AGENT_URL", "")
LIMIT = @LIMIT@
health = {"status": "bootstrap"}
uploaded = threading.Event()


def say(text):
    print("mrun bootstrap: " + text, flush=True)


def stop_pod(why):
    say(why + "; stopping the pod")
    health.update(status="failed", error=why)
    pod, key = os.environ.get("RUNPOD_POD_ID"), os.environ.get("RUNPOD_API_KEY")
    if not pod or not key:
        os._exit(1)
    while True:
        # Long enough for `mrun cloud up` to read why on /health.
        time.sleep(min(15, LIMIT / 10))
        try:
            headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "@USER_AGENT@"}
            req = urllib.request.Request("@V2@/pods/" + pod + "/action", b'{"action":"stop"}', headers)
            urllib.request.urlopen(req, timeout=30).read()
        except Exception as e:
            say("stopping failed: %s" % e)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch():
    req = urllib.request.Request(URL, headers={"User-Agent": "@USER_AGENT@"})
    with urllib.request.urlopen(req, timeout=60) as r, open(DST, "wb") as f:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, health)
        else:
            self.reply(404, {"error": "not found"})

    def do_PUT(self):
        auth = self.headers.get("Authorization", "")
        if URL or self.path != "/mrun/agent" or not hmac.compare_digest(auth, "Bearer " + TOKEN):
            return self.reply(401, {"error": "unauthorized"})
        part = "%s.%d" % (DST, threading.get_ident())
        left = int(self.headers.get("Content-Length", "0"))
        with open(part, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left or digest(part) != WANT:
            os.remove(part)
            return self.reply(400, {"error": "incomplete upload or sha256 mismatch"})
        os.replace(part, DST)
        self.reply(200, {"status": "ok"})
        uploaded.set()


watchdog = threading.Timer(LIMIT, stop_pod, ["no agent after %d s" % LIMIT])
watchdog.daemon = True
watchdog.start()
try:
    server = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if URL:
        say("fetching the agent")
        fetch()
    else:
        say("waiting for the agent upload")
        uploaded.wait()
    if digest(DST) != WANT:
        raise ValueError("the agent's sha256 does not match")
    os.chmod(DST, 0o755)
    watchdog.cancel()
    server.shutdown()
    server.server_close()
    say("starting the agent")
    code = subprocess.call([DST, "agent"])
except Exception as e:
    stop_pod("the agent did not start: %s" % e)
stop_pod("the agent exited (%d)" % code)
