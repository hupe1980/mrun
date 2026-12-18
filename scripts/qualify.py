#!/usr/bin/env python3
"""Reproduce a frozen runtime qualification decision from local, typed evidence."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json
import os
from pathlib import Path
from io import BytesIO
import re
import stat
import sys
import tempfile

import math


class Invalid(ValueError):
    """An input cannot be used to produce a qualification report."""


MAX_FILE = 8 * 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024
MAX_RECORDS = 80_000
MAX_TRIALS = 20_000
SHA = r"[0-9a-f]{64}"
SLUG = r"[a-zA-Z0-9][a-zA-Z0-9._+-]{0,95}"
KINDS = {"agreement", "cache", "speculation", "client", "linked"}
SCOPES = {"physical", "simulated", "contributed", "fixture", "preview"}
IDENTITY_KEYS = set("""
candidate_sha256 baseline_sha256 model_sha256 suite_sha256 drafter_sha256 numerics
nuvec baseline_nuvec kernel_mode macos gpu nax model_revision kv quantization context
lanes sampling seed chunk_schedule model toolchain hardware budget_bytes client client_version
api launch_route mrun baseline_mrun revision baseline_revision patch_sha256 baseline_patch_sha256
baseline_numerics baseline_kernel_mode speculation memory_bytes drafter source_gate source_version
collector_sha256 timeout_seconds
""".split())
OPERATOR_KEYS = set("""
macos hardware model model_revision kv quantization context budget_bytes memory_bytes lanes
sampling seed chunk_schedule toolchain revision baseline_revision patch_sha256 baseline_patch_sha256
mrun baseline_mrun speculation drafter_sha256 drafter source_gate source_version
""".split())
PHYSICAL_CONTEXT = set("""
nuvec kernel_mode numerics hardware macos model_revision quantization kv context budget_bytes lanes sampling
chunk_schedule toolchain revision mrun speculation
""".split())
BASELINE_PAIRS = {"baseline_sha256": "candidate_sha256", "baseline_nuvec": "nuvec",
                  "baseline_numerics": "numerics", "baseline_kernel_mode": "kernel_mode",
                  "baseline_revision": "revision", "baseline_mrun": "mrun",
                  "baseline_patch_sha256": "patch_sha256"}
CLIENTS = {"claude-code": "messages", "codex": "responses", "opencode": "chat"}
UNAVAILABLE = {"missing-model", "missing-client", "skipped", "unavailable"}
CLIENT_OUTCOMES = {"pass", "timeout", "nonzero-exit", "grader-failure", "protocol-error"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def require(condition, message):
    if not condition:
        raise Invalid(message)


def keys(value, required, optional=()):
    require(isinstance(value, dict), "expected an object")
    actual = set(value)
    require(set(required) <= actual, "missing required field")
    require(actual <= set(required) | set(optional), "unknown field")


def integer(value, lo=0, hi=2**53 - 1):
    require(type(value) is int and lo <= value <= hi, "integer outside allowed range")


def token(value, pattern=SLUG):
    require(isinstance(value, str) and re.fullmatch(pattern, value), "invalid identifier")


def option(value, choices):
    require(isinstance(value, str) and value in choices, "unknown enum value")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate object key")
        result[key] = value
    return result


def parse(data):
    def nonfinite(_):
        raise Invalid("non-finite numbers are invalid")
    try:
        return json.loads(data, object_pairs_hook=unique_object, parse_constant=nonfinite)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise Invalid("invalid JSON") from error


def read_file(path):
    require(path.is_file() and not path.is_symlink(), "expected a regular local file")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        require(stat.S_ISREG(os.fstat(fd).st_mode), "expected a regular local file")
        data = source.read(MAX_FILE + 1)
    require(len(data) <= MAX_FILE, "input file limit exceeded")
    return data


def validate_identity(identity, kind, *, complete=True):
    required = {"candidate_sha256", "model_sha256", "suite_sha256", "numerics"}
    if kind == "agreement":
        required.add("baseline_sha256")
    if kind == "client":
        required.update(("client", "client_version", "api"))
    keys(identity, required if complete else (), IDENTITY_KEYS)
    for key, value in identity.items():
        if key.endswith("_sha256"):
            token(value, SHA)
        elif key == "timeout_seconds":
            token(value, r"[1-9][0-9]{0,8}")
        elif key in {"numerics", "baseline_numerics", "model"}:
            token(value, rf"{SLUG}(/{SLUG})?")
        elif key == "client":
            option(value, CLIENTS)
        elif key == "api":
            option(value, CLIENTS.values())
        else:
            token(value)
    if complete and kind == "client":
        require(CLIENTS[identity["client"]] == identity["api"], "incompatible client/API")


def validate_manifest(manifest):
    keys(manifest, ("schema_version", "policy_version", "purpose", "date", "cells"),
         ("change_axes", "target_scope"))
    integer(manifest["schema_version"], 1, 1)
    integer(manifest["policy_version"], 1, 1)
    token(manifest["purpose"])
    token(manifest["date"], r"\d{4}-\d{2}-\d{2}")
    try:
        date.fromisoformat(manifest["date"])
    except ValueError as error:
        raise Invalid("invalid manifest date") from error
    option(manifest.get("target_scope", "physical"), SCOPES - {"preview"})
    axes = manifest.get("change_axes", [])
    require(isinstance(axes, list) and len(axes) <= len(IDENTITY_KEYS), "invalid change axes")
    for axis in axes:
        option(axis, IDENTITY_KEYS)
    require(len(axes) == len(set(axes)), "duplicate change axis")
    items = manifest["cells"]
    require(isinstance(items, list) and 0 < len(items) <= 256, "cell count outside limits")
    cells = {}
    expected = 0
    for cell in items:
        keys(cell, ("id", "kind", "scope", "required", "identity", "tasks", "trials"), ("environment",))
        token(cell["id"])
        require(cell["id"] not in cells, "duplicate cell")
        option(cell["kind"], KINDS)
        option(cell["scope"], SCOPES)
        require(type(cell["required"]) is bool, "required must be a boolean")
        validate_identity(cell["identity"], cell["kind"])
        environment = cell.get("environment", {})
        keys(environment, (), OPERATOR_KEYS)
        validate_identity(environment, cell["kind"], complete=False)
        require(not environment.keys() & cell["identity"].keys(), "declared and observed identity overlap")
        tasks = cell["tasks"]
        require(isinstance(tasks, list) and 0 < len(tasks) <= 1024, "invalid task count")
        for task in tasks:
            token(task)
        require(len(set(tasks)) == len(tasks), "duplicate task")
        integer(cell["trials"], 1, 100)
        expected += len(tasks) * cell["trials"]
        require(expected <= MAX_TRIALS, "planned trial limit exceeded")
        cells[cell["id"]] = cell
    require(any(c["required"] for c in items), "a claim requires a required cell")
    return cells


def observations(directory):
    require(directory.is_dir() and not directory.is_symlink(), "expected a local evidence directory")
    size = count = 0
    for file_index, path in enumerate(directory.iterdir(), 1):
        require(file_index <= 2048, "evidence file count limit exceeded")
        require(path.suffix in {".json", ".jsonl"}, "unexpected evidence file type")
        data = read_file(path)
        size += len(data)
        require(size <= MAX_TOTAL, "evidence directory size limit exceeded")
        lines = [data] if path.suffix == ".json" else BytesIO(data)
        for line in lines:
            count += 1
            require(count <= MAX_RECORDS, "observation count limit exceeded")
            yield parse(line)


def validate_metrics(kind, outcome, metrics):
    if outcome in UNAVAILABLE:
        keys(metrics, ())
        return
    if kind == "client":
        option(outcome, CLIENT_OUTCOMES)
        keys(metrics, ())
    elif kind == "linked":
        option(outcome, {"pass", "fail"})
        keys(metrics, ("evidence_sha256",))
        token(metrics["evidence_sha256"], SHA)
    else:
        option(outcome, {"measured"})
        required = (("positions", "matches", "near_ties", "other_divergences")
                    if kind == "agreement" else ("cases", "exercised_tokens", "differences"))
        keys(metrics, required)
        for number in metrics.values():
            integer(number)
        if kind == "agreement":
            require(metrics["positions"] == sum(metrics[k] for k in required[1:]),
                    "inconsistent agreement counts")
        elif not metrics["cases"]:
            require(not metrics["differences"], "differences reported without a case")


def classify(manifest, evidence):
    cells = validate_manifest(manifest)
    manifest_id = digest(manifest)
    slots = defaultdict(dict)
    reasons = defaultdict(set)
    hashes = defaultdict(set)
    for record in evidence:
        keys(record, ("schema_version", "manifest_id", "cell_id", "task", "trial",
                      "identity", "outcome", "metrics"))
        integer(record["schema_version"], 1, 1)
        token(record["manifest_id"], SHA)
        token(record["cell_id"])
        cell_id = record["cell_id"]
        require(cell_id in cells, "unexpected evidence cell")
        cell = cells[cell_id]
        token(record["task"])
        integer(record["trial"], 1, 100)
        require(record["task"] in cell["tasks"] and record["trial"] <= cell["trials"],
                "unexpected trial")
        outcome = record["outcome"]
        require(isinstance(outcome, str), "invalid outcome")
        validate_identity(record["identity"], cell["kind"], complete=False)
        validate_metrics(cell["kind"], outcome, record["metrics"])
        record_id = digest(record)
        hashes[cell_id].add(record_id)
        if record["manifest_id"] != manifest_id:
            reasons[cell_id].add("manifest-mismatch")
            continue
        instance = (record["task"], record["trial"])
        # A missing checkpoint or interrupted run can later produce a terminal observation.
        if outcome in UNAVAILABLE:
            slot = slots[cell_id].setdefault(instance, {"pending": set(), "final": {}})
            slot["pending"].add(outcome)
            continue
        if record["identity"] != cell["identity"]:
            reasons[cell_id].add("identity-mismatch")
            continue
        slot = slots[cell_id].setdefault(instance, {"pending": set(), "final": {}})
        slot["final"][record_id] = record
    rows = [cell_result(cells[key], slots[key], reasons[key], hashes[key],
                        manifest.get("target_scope", "physical"), set(manifest.get("change_axes", [])))
            for key in sorted(cells)]
    required = {r["status"] for r in rows if r["required"]}
    verdict = "blocked" if "fail" in required else "qualified" if required == {"pass"} else "incomplete"
    return {"schema_version": 1, "policy_version": 1, "manifest_id": manifest_id,
            "purpose": manifest["purpose"], "date": manifest["date"],
            "target_scope": manifest.get("target_scope", "physical"),
            "change_axes": sorted(manifest.get("change_axes", [])), "verdict": verdict, "cells": rows}


def provenance_gaps(cell, axes):
    """Return missing settings and undeclared changes affecting physical comparability."""
    if cell["scope"] == "fixture":
        return set()
    observed = cell["identity"]
    effective = cell.get("environment", {}) | observed
    needed = set(PHYSICAL_CONTEXT)
    if effective.get("sampling") in {"seeded", "fixed-seed"}:
        needed.add("seed")
    if effective.get("speculation") == "dflash":
        needed.add("drafter_sha256")
    if effective.get("speculation") == "auto" and effective.get("drafter") != "off":
        needed.add("drafter_sha256")
    if cell["kind"] == "linked":
        needed.update(("source_gate", "source_version"))
    if cell["kind"] == "client":
        needed.update(("collector_sha256", "timeout_seconds"))
    if cell["kind"] == "agreement":
        needed.update(("baseline_nuvec", "baseline_kernel_mode", "baseline_numerics",
                       "baseline_revision", "baseline_mrun"))
    absent = {"unknown", "unset", "unverified", "unavailable", "unspecified"}
    problems = {"missing-" + field for field in needed
                if absent.intersection(effective.get(field, "unknown").lower().split("/"))}
    if cell["kind"] == "client" and observed.get("launch_route") != "mrun-launch":
        problems.add("unverified-client-route")
    if cell["kind"] == "agreement":
        for baseline, candidate in BASELINE_PAIRS.items():
            if baseline in effective and candidate in effective:
                if effective[baseline] != effective[candidate] and candidate not in axes:
                    problems.add("undeclared-" + candidate)
    return problems


def plan_issues(cell, target_scope, axes, *, check_context=True):
    issues = provenance_gaps(cell, axes) if check_context else set()
    if cell["required"] and cell["scope"] != target_scope:
        issues.add("scope-mismatch")
    if cell["kind"] == "client" and (len(cell["tasks"]) < 10 or cell["trials"] != 3):
        issues.add("insufficient-trial-design")
    return issues


def preflight(manifest):
    cells = validate_manifest(manifest)
    scope = manifest.get("target_scope", "physical")
    axes = set(manifest.get("change_axes", []))
    rows = [{"id": key, "required": cell["required"],
             "expected": len(cell["tasks"]) * cell["trials"],
             "reasons": sorted(plan_issues(cell, scope, axes))}
            for key, cell in sorted(cells.items())]
    return {"schema_version": 1, "manifest_id": digest(manifest), "cells": rows,
            "ready": not any(row["required"] and row["reasons"] for row in rows)}


def correction(reason):
    if reason.startswith("missing-"):
        return "freeze " + reason.removeprefix("missing-")
    if reason.startswith("undeclared-"):
        return "verify and declare the change to " + reason.removeprefix("undeclared-")
    return {"scope-mismatch": "match the required cell to the target scope",
            "insufficient-trial-design": "select at least 10 tasks and exactly 3 trials each",
            "unverified-client-route": "capture the client identity using mrun launch"}[reason]


def describe_plan(plan):
    lines = ["Manifest " + plan["manifest_id"]]
    for row in plan["cells"]:
        role = "required" if row["required"] else "optional"
        status = "review" if row["reasons"] else "ready"
        lines.append(f"{row['id']}  {role}  {row['expected']} planned  {status}")
        lines.extend(f"  {reason} — {correction(reason)}" for reason in row["reasons"])
    lines.append("Required cells ready for collection. Results unmeasured." if plan["ready"]
                 else "Fix required cells before collection.")
    return "\n".join(lines)


def cell_result(cell, slots, invalid, evidence_hashes, target_scope, axes):
    kind = cell["kind"]
    reasons = set(invalid)
    counts = Counter()
    outcomes = Counter()
    pending = set()
    completed = set()
    source_digests = set()
    evidence_failed = False
    for key, slot in slots.items():
        if len(slot["final"]) > 1:
            invalid.add("conflicting-trial")
            continue
        if not slot["final"]:
            pending.update(slot["pending"])
            continue
        record = next(iter(slot["final"].values()))
        outcome, values = record["outcome"], record["metrics"]
        if kind == "agreement" and not values["positions"]:
            pending.add("zero-positions")
            continue
        if kind in {"cache", "speculation"} and (not values["cases"] or not values["exercised_tokens"]):
            pending.add("unexercised-path")
            continue
        completed.add(key)
        outcomes[outcome] += 1
        if kind in {"cache", "speculation", "agreement"}:
            counts.update(values)
        if kind == "linked":
            source_digests.add(values["evidence_sha256"])
        evidence_failed |= outcome == "fail" or values.get("differences", 0) > 0

    provenance = plan_issues(cell, target_scope, axes, check_context=bool(completed))

    expected = len(cell["tasks"]) * cell["trials"]
    n = len(completed)
    metrics = dict(sorted(counts.items()))
    if source_digests:
        metrics["source_sha256"] = sorted(source_digests)
    if kind == "client":
        k = outcomes["pass"]
        lo, hi = wilson(k, n)
        metrics.update(successes=k, terminal=n, wilson_95=[lo, hi] if n else None)
        evidence_failed |= n == expected and lo < 0.8
    if kind == "agreement":
        metrics["agreement_rate"] = counts["matches"] / counts["positions"] if counts["positions"] else None
        evidence_failed |= n == expected and 100 * counts["matches"] < 95 * counts["positions"]
    if provenance:
        status = "incomparable"
    elif evidence_failed and kind in {"cache", "speculation"}:
        # The positive violation in an independently comparable trial remains decisive.
        status = "fail"
    elif invalid:
        status = "incomparable"
    elif evidence_failed:
        status = "fail"
    elif n == expected:
        status = "pass"
    else:
        status = "partial" if n else "unmeasured"
    if n != expected:
        reasons.add("missing-trials")
    if evidence_failed:
        reasons.add("gate-failed")
    missing = [{"task": task, "trial": trial} for task in sorted(cell["tasks"])
               for trial in range(1, cell["trials"] + 1) if (task, trial) not in completed]
    return {"id": cell["id"], "kind": kind, "scope": cell["scope"], "required": cell["required"],
            "identity": cell["identity"], "environment": cell.get("environment", {}),
            "expected": expected, "completed": n, "missing": missing,
            "status": status, "reasons": sorted(reasons | invalid | pending | provenance), "metrics": metrics,
            "outcomes": dict(sorted(outcomes.items())), "evidence_sha256": digest(sorted(evidence_hashes))}


def markdown(report):
    lines = [f"# {report['purpose']} · {report['date']}", "",
             f"Qualification on **{report['target_scope']}** · **{report['verdict']}**", "",
             f"Manifest `{report['manifest_id']}`", "",
             "| Cell | Scope | Required | Result | Trials | Evidence |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in report["cells"]:
        metrics = row["metrics"]
        if row["kind"] == "client":
            bounds = metrics["wilson_95"]
            details = f"{metrics['successes']}/{metrics['terminal']} passed"
            if bounds:
                details += f", Wilson 95% [{bounds[0]:.3f}, {bounds[1]:.3f}]"
        else:
            details = ", ".join(f"{k} {v}" for k, v in metrics.items() if k != "agreement_rate")
            if row["kind"] == "agreement":
                rate = metrics["agreement_rate"]
                details = ", ".join(filter(None, [details, f"agreement {rate:.2%}" if rate is not None
                                                  else "agreement unmeasured"]))
        details = ", ".join(filter(None, [details, ", ".join(row["reasons"])])) or "—"
        lines.append(f"| {row['id']} | {row['scope']} | {'yes' if row['required'] else 'no'} | "
                     f"{row['status']} | {row['completed']}/{row['expected']} | {details} |")
    for row in report["cells"]:
        lines.extend(["", f"### {row['id']}", "",
                      " · ".join(f"{k} `{v}`" for k, v in sorted(row["identity"].items())),
                      "", f"Evidence digest `{row['evidence_sha256']}`"])
        if row["environment"]:
            lines.extend(["", "Declared environment. " +
                          " · ".join(f"{k} `{v}`" for k, v in sorted(row["environment"].items()))])
        if row["outcomes"]:
            lines.extend(["", ", ".join(f"{k} {v}" for k, v in row["outcomes"].items())])
    return "\n".join(lines) + "\n"


def publish(report, output):
    """A single symlink switch exposes the two files from one immutable snapshot."""
    output.mkdir(parents=True, exist_ok=True)
    require(not output.is_symlink(), "output must be a local directory")
    names = ("qualification.json", "qualification.md")
    for name in names:
        link = output / name
        if link.exists() or link.is_symlink():
            require(link.is_symlink() and os.readlink(link) == f"current/{name}",
                    "output already contains unrelated files")
    current = output / "current"
    require(not current.exists() or current.is_symlink(), "invalid snapshot pointer")
    snapshots = output / "snapshots"
    snapshots.mkdir(exist_ok=True)
    require(not snapshots.is_symlink(), "invalid snapshot directory")
    json_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md_text = markdown(report)
    snapshot_id = digest([json_text, md_text])
    target = snapshots / snapshot_id
    with tempfile.TemporaryDirectory(dir=output, prefix=".publish-") as temporary:
        staging = Path(temporary)
        generation = staging / "generation"
        generation.mkdir()
        for file, content in zip(names, (json_text, md_text)):
            (generation / file).write_text(content, encoding="utf-8")
        try:
            generation.rename(target)
        except OSError:
            # Another renderer may have published the identical snapshot concurrently.
            if not target.is_dir() or target.is_symlink():
                raise
            for name, content in zip(names, (json_text, md_text)):
                existing = target / name
                require(not existing.is_symlink() and existing.is_file()
                        and existing.stat().st_size == len(content.encode())
                        and existing.read_bytes() == content.encode(), "snapshot integrity failure")
        for name in names:
            try:
                (output / name).symlink_to(f"current/{name}")
            except FileExistsError:
                require((output / name).is_symlink() and os.readlink(output / name) == f"current/{name}",
                        "invalid public artifact link")
        pointer = staging / "pointer"
        pointer.symlink_to(f"snapshots/{snapshot_id}")
        os.replace(pointer, current)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    identify = sub.add_parser("manifest-id", help="validate a manifest and print its SHA-256")
    identify.add_argument("--manifest", type=Path, required=True)
    check = sub.add_parser("preflight", help="check the planned comparison before collecting evidence")
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--json", action="store_true", help="print machine-readable readiness")
    render = sub.add_parser("report", help="render a valid report regardless of its verdict")
    render.add_argument("--manifest", type=Path, required=True)
    render.add_argument("--observations", type=Path, required=True)
    render.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = parse(read_file(args.manifest))
        if args.command == "preflight":
            plan = preflight(manifest)
            print(canonical(plan).decode() if args.json else describe_plan(plan))
            return 0 if plan["ready"] else 1
        if args.command == "manifest-id":
            validate_manifest(manifest)
            print(digest(manifest))
        else:
            source, output = args.observations.resolve(), args.out.resolve()
            require(source != output and source not in output.parents and output not in source.parents,
                    "evidence and output directories must be separate")
            report = classify(manifest, observations(args.observations))
            publish(report, args.out)
            print(report["verdict"])
        return 0
    except (Invalid, OSError, RecursionError, ValueError) as error:
        # Private evidence and machine paths must never leak through a parser or OS exception.
        print(f"qualification: {error if isinstance(error, Invalid) else 'could not process local data'}",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
