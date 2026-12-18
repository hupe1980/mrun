from contextlib import redirect_stdout
from io import StringIO
import subprocess
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import client_gate as gate
import qualify


class ClientGate(unittest.TestCase):
    def test_passing_edit_still_needs_successful_client_exit_and_protocol(self):
        for code, ok, expected in [(0, True, "pass"), ("timeout", True, "timeout"),
                                   (2, True, "nonzero-exit"), (0, False, "protocol-error")]:
            self.assertEqual(gate.trial_outcome(code, ok, 0), expected)
        self.assertEqual(gate.trial_outcome(0, True, 1), "grader-failure")

    def test_cold_preflight_uses_the_engine_fit_verdict(self):
        def run(args, **kwargs):
            if args[0] == "ps":
                return SimpleNamespace(stdout="")
            self.assertEqual(args, [gate.MRUN, "show", "qwen3.6", "--json"])
            return SimpleNamespace(returncode=0, stdout=json.dumps(info))

        with patch.object(gate.sys, "platform", "darwin"), patch.object(gate, "serving", return_value=False), patch.object(gate.subprocess, "run", side_effect=run):
            info = {"status": "ready", "fit": {"fits": True, "budget": 30 * gate.GIB}}
            gate.preflight("qwen3.6", 18484)
            info["fit"]["fits"] = False
            with self.assertRaisesRegex(SystemExit, "does not fit"):
                gate.preflight("qwen3.6", 18484)
            info["fit"] = None
            with self.assertRaisesRegex(SystemExit, "no memory fit verdict"):
                gate.preflight("qwen3.6", 18484)

    def test_structured_terminal_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private.log"
            for client, event in [
                ("codex", {"type": "turn.completed"}),
                ("claude-code", {"type": "result", "subtype": "success", "is_error": False}),
                ("opencode", {"type": "step_finish", "part": {"reason": "stop"}}),
            ]:
                path.write_text(json.dumps({"type": "text", "text": json.dumps(event)}))
                self.assertFalse(gate.terminal_success(path, client))
                path.write_text(json.dumps(event) + "\n")
                self.assertTrue(gate.terminal_success(path, client))
                with path.open("a") as out:
                    out.write('{"type":"error"}\n')
                self.assertFalse(gate.terminal_success(path, client))

    def test_versions_as_printed_by_the_real_clients(self):
        for client, output, expected in [("codex", "codex-cli 0.163.0", "0.163.0"),
                                         ("opencode", "opencode v2.3.0", "2.3.0"),
                                         ("claude-code", "2.1.311 (Claude Code)", "2.1.311")]:
            with patch.object(gate.subprocess, "check_output", return_value=output):
                self.assertEqual(gate.client_version(client), expected)

    def test_expected_api_must_complete_without_any_failed_requests(self):
        counts = dict(completed=2, rejected=1, cancelled=0, failed=0)
        self.assertFalse(gate.clean_requests(counts, counts))
        self.assertTrue(gate.clean_requests(counts, dict(counts, completed=3)))
        self.assertFalse(gate.clean_requests(counts, dict(counts, completed=3, rejected=2)))

    def test_second_server_remains_visible(self):
        self.assertEqual(gate.servers_in(
            "11 mrun serve --port 1234\n12 mrun serve --port 2345\n13 sh -c llama-server", 9, 11),
            ["mrun"])

    def test_frozen_trials_resume_and_reject_a_changed_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = sorted(p.name for p in gate.TASKS.iterdir() if p.is_dir())[:10]
            identity = dict(model="m", client="codex", client_version="1.2.3", api="responses",
                            candidate_sha256="a"*64, model_sha256="b"*64, suite_sha256="c"*64,
                            numerics="gpu/nuvec", launch_route="mrun-launch",
                            collector_sha256="d"*64, timeout_seconds="1",
                            nuvec="0.21.0", kernel_mode="precompiled")
            cell = dict(id="client", kind="client", required=True, scope="physical",
                        identity=identity, tasks=tasks, trials=2,
                        environment={k: "fixed" for k in qualify.PHYSICAL_CONTEXT - identity.keys()})
            manifest = dict(schema_version=1, policy_version=1, purpose="smoke",
                            date="2026-11-27", cells=[cell])
            args = SimpleNamespace(manifest=root/"manifest.json", cell="client", model="m",
                                   port=1, timeout=1, limit=1, observations=root/"observations")
            args.manifest.write_text(json.dumps(manifest))
            with (patch.object(gate, "keep_awake"), patch.object(gate, "observed_identity", return_value=identity) as inspect,
                  patch.object(gate, "preflight"), patch.object(gate, "server_status", return_value={"pid": 11}),
                  patch.object(gate, "run_one", return_value={"outcome": "timeout"}) as run,
                  patch.object(gate.tempfile, "mkdtemp", return_value=tmp)):
                with self.assertRaisesRegex(ValueError, "insufficient-trial-design"):
                    gate.collect(args)
                inspect.assert_not_called()
                run.assert_not_called()
                self.assertFalse(args.observations.exists())
                cell["trials"] = 3
                args.manifest.write_text(json.dumps(manifest))
                self.assertEqual(gate.collect(args), 1)
                inspect.return_value = dict(identity, model_sha256="f"*64)
                with self.assertRaisesRegex(ValueError, "live identity differs"):
                    gate.collect(args)
                inspect.return_value = identity
                args.limit = None
                run.return_value = {"outcome": "pass"}
                self.assertEqual(gate.collect(args), 1)
                self.assertEqual(run.call_count, 30)
                args.model = "wrong-alias"
                with self.assertRaisesRegex(ValueError, "--model differs"):
                    gate.collect(args)
                self.assertEqual(run.call_count, 30)
                args.model = None
                evidence = list(qualify.observations(args.observations))
                self.assertEqual(sum(r["outcome"] == "timeout" for r in evidence), 1)
                self.assertNotIn(tmp, json.dumps(evidence))
                inspect.reset_mock()
                self.assertEqual(gate.collect(args), 1)
                inspect.assert_not_called()
                self.assertEqual(run.call_count, 30)

    def test_grader_stays_outside_the_working_copy_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "tasks" / "01-example"
            fixture.mkdir(parents=True)
            (fixture / "value").write_text("before\n")
            (fixture / "check.sh").write_text('test "$(cat value)" = after && test ! -e check.sh')
            (fixture / "PROMPT.txt").write_text("Update value")
            runner = root / "runner"
            logs = root / "logs"
            logs.mkdir()
            for command, expected in [
                ('echo \'{"type":"turn.completed"}\'', "pass"), ("exit 1", "nonzero-exit"),
                ('echo \'{"type":"error"}\'', "protocol-error"), ("sleep 2", "timeout")]:
                runner.write_text("#!/bin/sh\necho after > value\n" + command + "\n")
                runner.chmod(0o700)
                with patch.object(gate, "TASKS", root / "tasks"), patch.object(gate, "MRUN", str(runner)):
                    row = gate.run_one("codex", fixture.name, "m", 1, 1, logs)
                self.assertEqual(row["outcome"], expected)
                self.assertEqual((fixture / "value").read_text(), "before\n")
            (fixture / "check.sh").write_text("sleep 5")
            runner.write_text("#!/bin/sh\necho '" + json.dumps({"type": "turn.completed"}) + "'\n")
            with patch.object(gate, "TASKS", root / "tasks"), patch.object(gate, "MRUN", str(runner)):
                row = gate.run_one("codex", fixture.name, "m", 1, 1, logs)
            self.assertEqual(row["outcome"], "grader-failure")



class Resume(unittest.TestCase):
    archive = Path(__file__).resolve().parents[2] / "site/static/qualification/2026-11-28/clients"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "private-results"
        self.manifest = json.loads((self.archive / "manifest.json").read_text())
        self.cell = self.manifest["cells"][0]
        self.args = SimpleNamespace(manifest=self.root / "manifest.json", observations=self.directory,
                                    cell=self.cell["id"], model=None, port=1, timeout=1, limit=1)
        self.args.manifest.write_text(json.dumps(self.manifest))
        self.enterContext(patch.object(gate, "keep_awake"))
        self.probe = self.enterContext(patch.object(gate, "observed_identity", return_value=self.cell["identity"]))
        self.pid = self.enterContext(patch.object(gate, "server_status", return_value={"pid": 11}))
        self.run_client = self.enterContext(patch.object(gate, "run_one", return_value={"outcome": "pass"}))
        self.enterContext(patch.object(gate, "preflight"))
        self.logs = self.enterContext(patch.object(gate.tempfile, "mkdtemp", return_value=tmp.name))
        self.out = self.enterContext(redirect_stdout(StringIO()))

    def status(self, *extra):
        return subprocess.run([sys.executable, gate.__file__, "--status", "--manifest", self.args.manifest,
                               "--cell", self.args.cell, "--observations", self.args.observations, *extra],
                              capture_output=True, text=True)

    def test_offline(self):
        fresh = self.status("--json")
        self.assertEqual(json.loads(fresh.stdout)["next"], dict(trial=1, task_index=1))
        self.assertFalse(self.directory.exists())
        self.args.observations = self.archive / "observations"
        for cell in self.manifest["cells"]:
            self.args.cell = cell["id"]
            result = self.status("--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), dict(schema_version=1, cell=cell["id"],
                             expected=30, completed=30, failed=0, remaining=0, next=None))
            self.assertEqual(gate.collect(self.args), 0)
        self.probe.assert_not_called()
        self.logs.assert_not_called()
        self.args.manifest = self.root / "secret-path"
        for opts in [(), ("--limit", "1"), ("--unknown", "secret-path")]:
            result = self.status(*opts)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertNotIn("secret-path", result.stderr)

    def test_limits(self):
        self.directory.symlink_to(self.root / "absent")
        with self.assertRaises(ValueError):
            gate.collect(self.args)
        self.directory.unlink()
        self.directory.mkdir()
        with (self.directory / "large.json").open("wb") as stream:
            stream.truncate(qualify.MAX_FILE + 1)
        with self.assertRaises(ValueError):
            gate.collect(self.args)
        self.probe.assert_not_called()
        self.logs.assert_not_called()
        self.run_client.assert_not_called()

    def test_late_failure(self):
        self.directory.mkdir()
        path = self.directory / "batch.jsonl"
        record = dict(schema_version=1, manifest_id=qualify.digest(self.manifest), cell_id=self.cell["id"],
                      task=self.cell["tasks"][-1], trial=3, identity=self.cell["identity"],
                      outcome="timeout", metrics={})
        for change in (dict(outcome="pass"), dict(identity=dict(record["identity"], model="other")),
                       dict(manifest_id="a"*64)):
            path.write_text(json.dumps(record) + "\n" + json.dumps(record | change))
            with self.assertRaisesRegex(ValueError, "incomparable"):
                gate.collect(self.args)
        self.probe.assert_not_called()
        self.run_client.assert_not_called()
        self.assertEqual(list(self.directory.iterdir()), [path])
        path.write_text((json.dumps(record) + "\n") * 2)
        self.assertEqual(gate.collect(self.args), 1)
        self.assertEqual(self.run_client.call_count, 1)
        status = self.status("--json")
        self.assertEqual(status.returncode, 0)
        self.assertEqual(json.loads(status.stdout), dict(schema_version=1, cell=self.cell["id"],
                         expected=30, completed=2, failed=1, remaining=28, next=dict(trial=1, task_index=2)))
        self.assertNotIn(record["task"], self.status().stdout)

    def test_occupied_pending_path(self):
        self.directory.mkdir()
        mid = qualify.digest(self.manifest)
        task = self.cell["tasks"][-1]
        path = self.directory / (qualify.digest([mid, self.args.cell, task, 3]) + ".json")
        record = dict(schema_version=1, manifest_id=mid, cell_id=self.args.cell, task=task,
                      trial=2, identity=self.cell["identity"], outcome="pass", metrics={})
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "occupied"):
            gate.collect(self.args)
        self.probe.assert_not_called()
        self.assertEqual(json.loads(path.read_text()), record)

    def test_restart(self):
        self.pid.return_value = {}
        with self.assertRaisesRegex(ValueError, "unavailable"):
            gate.collect(self.args)
        self.run_client.assert_not_called()
        self.pid.side_effect = [{"pid": 11}, {"pid": 12}]
        with self.assertRaisesRegex(ValueError, "restarted"):
            gate.collect(self.args)
        self.assertFalse(list(self.directory.iterdir()))

    def test_six_cells(self):
        other = json.loads(json.dumps(self.manifest["cells"]))
        for cell in other:
            cell["id"] += "-small"
            cell["identity"]["model"] = "qwen3.5"
            cell["tasks"].reverse()
        self.manifest["cells"].extend(other)
        self.args.manifest.write_text(json.dumps(self.manifest))
        batch = self.directory / "batch.jsonl"
        expected = []
        for limit in (1, None):
            self.args.limit = limit
            for cell in self.manifest["cells"]:
                self.args.cell = cell["id"]
                self.probe.return_value = identity = cell["identity"]
                self.assertEqual(gate.collect(self.args), 0)
                order = cell["tasks"] * 3
                expected.extend((identity["client"], task, identity["model"])
                                for task in (order[:1] if limit else order[1:]))
            if limit:
                files = list(self.directory.glob("*.json"))
                self.assertEqual(len(files), 6)
                batch.write_text("".join(p.read_text().strip() + "\n" for p in files))
                for path in files:
                    path.unlink()
        self.assertEqual([call.args[:3] for call in self.run_client.call_args_list], expected)
        records = list(qualify.observations(self.directory))
        self.assertEqual(len(records), 180)
        self.assertEqual(len({(r["cell_id"], r["task"], r["trial"]) for r in records}), 180)


if __name__ == "__main__":
    unittest.main()
