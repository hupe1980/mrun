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
            task = "01-fix-median"
            identity = dict(model="m", client="codex", client_version="1.2.3", api="responses",
                            candidate_sha256="a"*64, model_sha256="b"*64, suite_sha256="c"*64,
                            numerics="gpu/nuvec")
            cell = dict(id="client", kind="client", required=True, scope="physical",
                        identity=identity, tasks=[task], trials=1)
            manifest = dict(schema_version=1, policy_version=1, purpose="smoke",
                            date="2026-11-27", cells=[cell])
            args = SimpleNamespace(manifest=root/"manifest.json", cell="client", model="m",
                                   port=1, timeout=1, limit=None, observations=root/"observations")
            args.manifest.write_text(json.dumps(manifest))
            with (patch.object(gate, "observed_identity", return_value=identity) as inspect,
                  patch.object(gate, "preflight"), patch.object(gate, "server_status", return_value={"pid": 11}),
                  patch.object(gate, "run_one", return_value={"outcome": "timeout"}) as run,
                  patch.object(gate.tempfile, "mkdtemp", return_value=tmp)):
                self.assertEqual(gate.collect(args), 1)
                self.assertEqual(gate.collect(args), 1)
                self.assertEqual(run.call_count, 1)
                args.model = "wrong-alias"
                with self.assertRaisesRegex(ValueError, "--model differs"):
                    gate.collect(args)
                self.assertEqual(run.call_count, 1)
                args.model = None
                evidence = list(qualify.observations(args.observations))
                self.assertEqual(evidence[0]["outcome"], "timeout")
                self.assertNotIn(tmp, json.dumps(evidence))
                inspect.return_value = dict(identity, model_sha256="f"*64)
                with self.assertRaisesRegex(ValueError, "live identity differs"):
                    gate.collect(args)
                self.assertEqual(run.call_count, 1)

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



if __name__ == "__main__":
    unittest.main()
