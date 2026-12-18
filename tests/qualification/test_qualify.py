"""Regression fixtures for the offline runtime qualification report."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import qualify


def frozen(kind):
    manifest = json.loads((HERE / "manifest.json").read_text())
    manifest["cells"] = [c for c in manifest["cells"] if c["kind"] == kind]
    return manifest


def observe(manifest, outcome="measured", metrics=None, *, task=None, trial=1, cell=None):
    cell = cell or manifest["cells"][0]
    return {"schema_version": 1, "manifest_id": qualify.digest(manifest), "cell_id": cell["id"],
            "task": task or cell["tasks"][0], "trial": trial, "identity": cell["identity"].copy(),
            "outcome": outcome, "metrics": metrics or {}}


def classify_one(manifest, rows):
    return qualify.classify(manifest, rows)["cells"][0]


class QualificationTests(unittest.TestCase):
    def test_preflight_is_bounded_and_private(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "private"
            link = path.with_suffix(".link")
            link.symlink_to(path)
            for source, data in [(path, b"x" * (qualify.MAX_FILE + 1)), (link, b"{}"),
                                 (path, b'{"private":1,"private":2}')]:
                path.write_bytes(data)
                with redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()) as out:
                    self.assertEqual(2, qualify.main(["preflight", "--manifest", str(source)]))
                self.assertEqual("", out.getvalue())
                self.assertNotIn(tmp, err.getvalue())
                self.assertNotIn("private", err.getvalue())

    def test_preflight_is_deterministic_and_does_not_predict_results(self):
        path = HERE / "manifest.json"
        args = ["preflight", "--manifest", str(path)]
        with redirect_stdout(StringIO()) as first:
            self.assertEqual(0, qualify.main(args + ["--json"]))
        with redirect_stdout(StringIO()) as second:
            self.assertEqual(0, qualify.main(args + ["--json"]))
        self.assertEqual(first.getvalue(), second.getvalue())
        plan = json.loads(first.getvalue())
        self.assertTrue(plan["ready"])
        self.assertEqual(qualify.digest(json.loads(path.read_text())), plan["manifest_id"])
        ids = [row["id"] for row in plan["cells"]]
        self.assertEqual(sorted(ids), ids)
        self.assertEqual(4, len(ids))
        self.assertNotIn("verdict", plan)
        with redirect_stdout(StringIO()) as human:
            self.assertEqual(0, qualify.main(args))
        for text in (human.getvalue(), first.getvalue()):
            self.assertNotIn("fixture-machine", text)
            self.assertNotIn("public-prompt", text)

    def test_preflight_matches_report_and_isolates_optional_issues(self):
        manifest = frozen("client")
        cell = manifest["cells"][0]
        cell["scope"] = manifest["target_scope"] = "physical"
        cell["trials"] = 2
        row = classify_one(manifest, [observe(manifest, "pass")])
        reasons = qualify.preflight(manifest)["cells"][0]["reasons"]
        self.assertEqual(sorted(set(row["reasons"]) - {"missing-trials"}), reasons)
        for reason in ("insufficient-trial-design", "missing-collector_sha256", "missing-timeout_seconds"):
            self.assertIn(reason, reasons)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest))
            with redirect_stdout(StringIO()) as human:
                self.assertEqual(1, qualify.main(["preflight", "--manifest", str(path)]))
            self.assertIn("10 tasks", human.getvalue())
        cell["required"] = False
        manifest["target_scope"] = "fixture"
        manifest["cells"] += frozen("agreement")["cells"]
        plan = qualify.preflight(manifest)
        self.assertTrue(plan["ready"])
        self.assertTrue(next(c for c in plan["cells"] if not c["required"])["reasons"])
        cell["required"] = True
        self.assertIn("scope-mismatch", qualify.preflight(manifest)["cells"][0]["reasons"])

    def test_fixtures_have_four_distinct_outcomes(self):
        manifest = qualify.parse(qualify.read_file(HERE / "manifest.json"))
        report = qualify.classify(manifest, qualify.observations(HERE / "observations"))
        self.assertEqual("blocked", report["verdict"])
        self.assertEqual({r["id"]: r["status"] for r in report["cells"]},
                         {"greedy-drift": "pass", "cache-exact": "fail",
                          "codex-quality": "partial", "drafter-exact": "unmeasured"})

    def test_raw_agreement_boundary_zero_and_malformed_counts(self):
        manifest = frozen("agreement")
        for total, matches, ties, status in [(100, 95, 5, "pass"), (100, 94, 6, "fail"),
                                            (0, 0, 0, "unmeasured")]:
            metrics = dict(matches=matches, positions=total, near_ties=ties, other_divergences=0)
            report = qualify.classify(manifest, [observe(manifest, metrics=metrics)])
            row = report["cells"][0]
            self.assertEqual(status, row["status"])
            self.assertEqual(matches / total if total else None, row["metrics"]["agreement_rate"])
            self.assertIn(f"agreement {matches / total:.2%}" if total else "agreement unmeasured",
                          qualify.markdown(report))
        with self.assertRaises(qualify.Invalid):
            qualify.classify(manifest, [observe(manifest, metrics=dict(
                matches=2, positions=1, near_ties=0, other_divergences=0))])

    def test_shortcuts_require_actual_exercise_and_flag_mismatch(self):
        manifest = frozen("speculation")
        for cases, tokens, diff, status in [(0, 0, 0, "unmeasured"), (1, 0, 0, "unmeasured"),
                                            (1, 1, 0, "partial"), (1, 1, 1, "fail")]:
            obs = observe(manifest, metrics=dict(cases=cases, exercised_tokens=tokens, differences=diff))
            self.assertEqual(status, classify_one(manifest, [obs])["status"])

    def test_client_wilson_three_clients_and_failed_trial_reasons(self):
        manifest = frozen("client")
        base = manifest["cells"][0]
        manifest["cells"] = []
        for client, api in qualify.CLIENTS.items():
            cell = deepcopy(base)
            cell["id"] = client
            cell["identity"].update(client=client, api=api)
            manifest["cells"].append(cell)
        observations = []
        for i, cell in enumerate(manifest["cells"]):
            outcomes = ["pass"] * 30
            outcomes[0] = "timeout"
            if i == 0:
                outcomes[1] = "protocol-error"
            for n, outcome in enumerate(outcomes[:-1] if i == 2 else outcomes):
                observations.append(observe(manifest, outcome, cell=cell, trial=n % 3 + 1,
                                            task=cell["tasks"][n // 3]))
        result = qualify.classify(manifest, observations)
        cells = {r["id"]: r for r in result["cells"]}
        self.assertEqual("blocked", result["verdict"])
        self.assertEqual("fail", cells["claude-code"]["status"])
        self.assertLess(cells["claude-code"]["metrics"]["wilson_95"][0], 0.8)
        self.assertEqual("pass", cells["codex"]["status"])
        self.assertGreater(cells["codex"]["metrics"]["wilson_95"][0], 0.8)
        self.assertEqual("partial", cells["opencode"]["status"])
        self.assertEqual(29, cells["opencode"]["metrics"]["terminal"])
        self.assertEqual(1, cells["claude-code"]["outcomes"]["protocol-error"])
        self.assertEqual(1, cells["codex"]["outcomes"]["timeout"])

    def test_missing_scope_identity_and_stale_manifest_never_qualify(self):
        manifest = frozen("cache")
        manifest["target_scope"] = "physical"
        row = observe(manifest, metrics=dict(cases=1, exercised_tokens=19, differences=0))
        for scope in ("simulated", "preview", "contributed", "fixture"):
            manifest["cells"][0]["scope"] = scope
            row["manifest_id"] = qualify.digest(manifest)
            self.assertIn("scope-mismatch", classify_one(manifest, [row])["reasons"])
        manifest["cells"][0]["scope"] = "physical"
        self.assertIn("manifest-mismatch", classify_one(manifest, [row])["reasons"])
        row["manifest_id"] = qualify.digest(manifest)
        row["identity"]["model_sha256"] = "a" * 64
        self.assertIn("identity-mismatch", classify_one(manifest, [row])["reasons"])
        self.assertEqual("incomplete", qualify.classify(manifest, [])["verdict"])

    def test_physical_provenance_and_declared_comparison_axes(self):
        manifest = frozen("agreement")
        cell = manifest["cells"][0]
        cell["scope"] = manifest["target_scope"] = "physical"
        cell["identity"].update(gpu="applegpu_g16s", numerics="applegpu_g16s/nuvec",
                                baseline_numerics="applegpu_g16s/nuvec", baseline_kernel_mode="precompiled")
        cell["environment"] = dict(macos="26.6", model_revision="1234567", baseline_mrun="0.8.0", quantization="affine-4",
                                   kv="bf16", context="65536", budget_bytes="24000000000", lanes="1",
                                   sampling="greedy", chunk_schedule="2048", toolchain="1.99.0", speculation="off")
        value = dict(matches=100, positions=100, near_ties=0, other_divergences=0)

        def reviewed():
            return classify_one(manifest, [observe(manifest, metrics=value)])

        self.assertEqual("pass", reviewed()["status"])
        for field, other in (("model_sha256", "f" * 64), ("candidate_sha256", "e" * 64),
                             ("gpu", "cpu"), ("numerics", "cpu/nuvec")):
            with self.subTest(mismatch=field):
                row = observe(manifest, metrics=value)
                row["identity"][field] = other
                result = classify_one(manifest, [row])
                self.assertEqual("incomparable", result["status"])
                self.assertIn("identity-mismatch", result["reasons"])
        with patch.dict(manifest, change_axes=["candidate_sha256", "nuvec", "numerics", "kernel_mode",
                                               "revision", "mrun"]):
            for field, placeholder in (("numerics", "unknown"), ("baseline_numerics", "applegpu_g16s/Unset"),
                                 ("baseline_kernel_mode", "unverified"), ("baseline_nuvec", "unspecified"),
                                 ("baseline_revision", "unavailable"), ("baseline_mrun", "unknown")):
                target = cell["identity"] if field in cell["identity"] else cell["environment"]
                with self.subTest(field=field), patch.dict(target, {field: placeholder}):
                    row = reviewed()
                    self.assertEqual("incomparable", row["status"])
                    self.assertIn("missing-" + field, row["reasons"])
            for field in ("baseline_revision", "baseline_mrun"):
                target = cell["identity"] if field in cell["identity"] else cell["environment"]
                with self.subTest(missing=field), patch.dict(target):
                    del target[field]
                    self.assertIn("missing-" + field, reviewed()["reasons"])
        manifest["change_axes"].remove("nuvec")
        self.assertIn("undeclared-nuvec", reviewed()["reasons"])
        del cell["environment"]["kv"]
        self.assertIn("missing-kv", reviewed()["reasons"])
        cell["environment"]["speculation"] = "dflash"
        self.assertIn("missing-drafter_sha256", reviewed()["reasons"])
        cell["environment"]["hardware"] = "rewritten"
        with self.assertRaises(qualify.Invalid):
            reviewed()

    def test_real_client_collector_identity_and_timeout(self):
        manifest = frozen("client")
        cell = manifest["cells"][0]
        cell["scope"] = manifest["target_scope"] = "physical"
        cell["environment"] = dict(macos="26.6", model_revision="1234567", quantization="affine-4",
                                   kv="bf16", context="65536", budget_bytes="24000000000", lanes="1",
                                   sampling="greedy", chunk_schedule="2048", toolchain="1.99.0", speculation="off")

        def measured():
            return [observe(manifest, "pass", task=t, trial=n) for t in cell["tasks"] for n in (1, 2, 3)]

        row = classify_one(manifest, measured())
        self.assertEqual(30, row["metrics"]["successes"])
        self.assertEqual("incomparable", row["status"])
        self.assertEqual(["missing-collector_sha256", "missing-timeout_seconds"], row["reasons"])
        cell["identity"].update(collector_sha256="a" * 64, timeout_seconds="600")
        self.assertEqual("pass", classify_one(manifest, measured())["status"])
        records = measured()
        records[0]["identity"]["timeout_seconds"] = "60"
        self.assertEqual("incomparable", classify_one(manifest, records)["status"])
        for bad in ("0", "01", "-1", "1.5", "five", 30):
            with self.subTest(timeout=bad), patch.dict(cell["identity"], timeout_seconds=bad):
                with self.assertRaises(qualify.Invalid):
                    qualify.validate_manifest(manifest)

    def test_independent_exactness_failure_survives_conflicting_other_slot(self):
        manifest = frozen("speculation")
        tasks = manifest["cells"][0]["tasks"]
        metrics = dict(cases=1, exercised_tokens=19, differences=1)
        fail = observe(manifest, metrics=metrics, task=tasks[0])
        other = observe(manifest, metrics=metrics, task=tasks[1])
        conflicting = deepcopy(other)
        conflicting["metrics"]["differences"] = 0
        row = classify_one(manifest, [fail, other, conflicting])
        self.assertEqual("fail", row["status"])
        self.assertIn("conflicting-trial", row["reasons"])
        self.assertEqual("incomparable", classify_one(manifest, [other, conflicting])["status"])

    def test_resume_dedup_conflict_and_deterministic_rerender(self):
        manifest = frozen("cache")
        pending = observe(manifest, "missing-model")
        good = observe(manifest, metrics=dict(cases=1, exercised_tokens=17, differences=0))
        bad = deepcopy(good)
        bad["metrics"]["differences"] = 1
        self.assertEqual("unmeasured", classify_one(manifest, [pending])["status"])
        rows = [pending, good]
        expected = qualify.classify(manifest, rows)
        self.assertEqual("qualified", expected["verdict"])
        rows += rows
        random.Random(42).shuffle(rows)
        self.assertEqual(expected, qualify.classify(manifest, rows))
        self.assertEqual("incomparable", classify_one(manifest, [good, bad])["status"])

    def test_private_fields_and_untrusted_strings_are_rejected(self):
        manifest = frozen("cache")
        good = observe(manifest, metrics=dict(cases=1, exercised_tokens=12, differences=0))
        for key, value in [("prompt", "private prompt sentinel"), ("tokens", [42]),
                           ("credential", "secret private credential"), ("log", "/Users/private/secret")]:
            with self.assertRaises(qualify.Invalid):
                qualify.classify(manifest, [good | {key: value}])
        for value in ["https://evil.invalid/credential", "/Users/person/secret", "$(touch private)",
                      "user@host", "../private"]:
            obj = deepcopy(good)
            obj["identity"]["model"] = value
            with self.assertRaises(qualify.Invalid):
                qualify.classify(manifest, [obj])

    def test_unknown_schema_duplicate_key_and_malformed_input(self):
        for raw in [b'{"x":1,"x":2}', b'{', b'NaN', b'\xff']:
            with self.assertRaises(qualify.Invalid):
                qualify.parse(raw)
        for key, val in [("schema_version", 2), ("policy_version", True), ("date", "2026-02-29")]:
            with self.assertRaises(qualify.Invalid):
                qualify.validate_manifest(frozen("client") | {key: val})
        manifest = frozen("agreement")
        manifest["cells"][0]["required"] = False
        with self.assertRaises(qualify.Invalid):
            qualify.validate_manifest(manifest)

    def test_directory_limits_symlinks_and_input_export_separation(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "record.json").write_bytes(b"x" * 16)
            with patch.object(qualify, "MAX_FILE", 8), self.assertRaises(qualify.Invalid):
                list(qualify.observations(directory))
            (directory / "record.json").unlink()
            (directory / "record.json").symlink_to(HERE / "manifest.json")
            with self.assertRaises(qualify.Invalid):
                list(qualify.observations(directory))
            args = ["report", "--manifest", str(HERE / "manifest.json"), "--observations",
                    str(directory), "--out", str(directory / "export")]
            with redirect_stderr(StringIO()):
                self.assertEqual(2, qualify.main(args))

    def test_interruption_preserves_pair_and_resume_switches_snapshot(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "public"
            manifest = frozen("cache")
            pending = qualify.classify(manifest, [])
            measured = qualify.classify(manifest, [observe(manifest, metrics=dict(
                cases=1, exercised_tokens=12, differences=0))])
            qualify.publish(pending, output)
            original = (output / "current").resolve()
            with patch.object(os, "replace", side_effect=InterruptedError), self.assertRaises(OSError):
                qualify.publish(measured, output)
            self.assertEqual(original, (output / "current").resolve())
            self.assertIn("incomplete", (output / "qualification.md").read_text())
            qualify.publish(measured, output)
            qualify.publish(measured, output)
            self.assertEqual(measured, json.loads((output / "qualification.json").read_text()))
            self.assertEqual(qualify.markdown(measured), (output / "qualification.md").read_text())
            self.assertTrue((original / "qualification.json").is_file())

    def test_offline_cli_from_separate_working_directory(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as stdout:
            stem = ["--manifest", str(HERE / "manifest.json")]
            self.assertEqual(0, qualify.main(["manifest-id", *stem]))
            mid = stdout.getvalue().strip()
            self.assertRegex(mid, r"^[0-9a-f]{64}$")
            out = Path(tmp) / "public"
            self.assertEqual(0, qualify.main(["report", *stem, "--observations", str(HERE / "observations"),
                                              "--out", str(out)]))
            self.assertEqual(mid, json.loads((out / "qualification.json").read_text())["manifest_id"])


if __name__ == "__main__":
    unittest.main()
