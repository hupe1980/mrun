#!/usr/bin/env python3
"""Generate crates/mrun/bench/traces/concurrent.jsonl.

One coding conversation of ten turns starts three helpers that share its system prompt and tools
and run beside it for three turns. Everything is written here, so the trace is free to publish;
recorded Claude Code sessions are not. The output is the same on every run.
"""
import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parents[1] / "crates/mrun/bench/traces/concurrent.jsonl"
MAIN_TURNS, HELPERS, HELPER_TURNS, FIRST_HELPER_TURN = 10, 3, 3, 2
AREAS = ["parsing", "storage", "network", "billing", "search", "reports", "accounts", "alerts"]


def tool(name, description, **properties):
    schema = {"type": "object", "required": list(properties)}
    schema["properties"] = {k: {"type": "string", "description": v} for k, v in properties.items()}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


TOOLS = [
    tool("read_file", "Return the text of one file in the project.", path="Path from the project root"),
    tool("run_command", "Run a shell command in the project and return its output.", command="The command"),
    tool("replace_text", "Replace one exact occurrence of a text in a file.", path="Path from the project root",
         old="Text to replace", new="Replacement"),
]
SYSTEM = "\n".join(
    ["You are a coding assistant working in a Python project. Use the tools to read files, make small "
     "changes and run the tests. Answer briefly."]
    + [f"Rule {i + 1}. In the {area} package, keep public functions documented, raise ValueError for bad "
       f"input, never print, and add a test in tests/test_{area}_{i}.py for every changed branch."
       for i, area in enumerate(AREAS * 8)]
)


def source(area, n, lines):
    out = [f'"""{area.title()} helpers, part {n}."""', "", "LIMIT = " + str(100 + n), ""]
    for i in range(lines):
        out += [f"def {area}_step_{n}_{i}(items, limit=LIMIT):",
                f"    kept = [item for item in items if item.rank > {i} and item.size < limit]",
                f"    return sorted(kept, key=lambda item: (item.group, -item.rank))[:{i + 5}]", ""]
    return "\n".join(out)


def call(call_id, name, **arguments):
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": function}]}


def conversation(name, task, turns, lines):
    """The messages before each turn's reply."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    for turn in range(turns):
        yield list(messages)
        area, call_id = AREAS[(turn + len(name)) % len(AREAS)], f"call_{name}_{turn}"
        if turn % 3 == 2:
            messages.append(call(call_id, "run_command", command=f"python -m pytest tests/test_{area}.py -q"))
            result = f"{turn + 11} passed, 1 failed\nFAILED tests/test_{area}.py::test_limit - assert 7 == {turn}"
        else:
            messages.append(call(call_id, "read_file", path=f"app/{area}_{turn}.py"))
            result = source(area, turn, lines)
        messages.append({"role": "tool", "tool_call_id": call_id, "content": result})


def record(name, messages, **extra):
    body = {"model": "trace", "messages": messages, "tools": TOOLS, "stream": True}
    return {"api": "chat", "conversation": name, "client": "other", "class": "main", "body": body,
            "prompt_tokens": 0, "reply_tokens": 96, **extra}


def records():
    helpers = [list(conversation(f"helper-{h}", f"Read the {AREAS[h]} package and list every function that ignores "
                                 "its limit argument.", HELPER_TURNS, 12)) for h in range(HELPERS)]
    main = conversation("main", "The limit tests fail. Find out why and fix the smallest thing.", MAIN_TURNS, 20)
    for turn, messages in enumerate(main):
        yield record("main", messages)
        at = turn - FIRST_HELPER_TURN
        if 0 <= at < HELPER_TURNS:
            for h, helper in enumerate(helpers):
                yield record(f"helper-{h}", helper[at], **{"class": "auxiliary", "offset_ms": 50.0 * (h + 1)})


OUT.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records()))
