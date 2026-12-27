+++
title = "MCP and skills"
description = "Use MCP servers and skills with local models: in Claude Code, Codex and OpenCode, and sandboxed in mrun's own chat."
weight = 25
+++

Claude Code, Codex and OpenCode manage their own MCP servers and skills. They send tool definitions
and messages to mrun. Chat can also import a skill and use its own tools. See
[Tools in mrun's chats](#tools-in-mrun-s-chats).

## MCP tools

| Client | How MCP tools arrive |
| --- | --- |
| Claude Code | Plain tools named `mcp__<server>__<tool>` |
| Codex | A *namespace* per server; mrun flattens them to `<namespace>__<tool>` for the model and restores the namespace on the calls it returns |
| OpenCode | Tools named `<server>_<tool>` |

A few MCP servers can add tens of thousands of tokens to every prompt. The Qwen chat templates
put tool definitions in the system prompt, so the first request after a server connects or
changes its tools is processed from the start (miss cause `new`, divergence in message 0, role
`system`). Later turns are cached as usual.

## Deferred tool loading

With many MCP tools, let the agent load definitions on demand. The agent marks most tools
`defer_loading`; mrun leaves them out of the prompt, and when the agent's tool search returns a
tool (`tool_reference`), mrun inserts its definition at that point in the conversation. The prompt
stays append-only, so nothing earlier is processed again.

Claude Code turns tool search off behind a custom base URL. `mrun launch claude-code` sets
`ENABLE_TOOL_SEARCH=auto:10`: MCP tools stay in the prompt while their definitions are small and
are deferred once they exceed 10 % of the context. Set `ENABLE_TOOL_SEARCH` in the client's
environment to change that.

## Skills

Skills are text the agent manages: a short catalog in the prompt and the full `SKILL.md` when one
is used. Nothing needs configuring on the server. A client that rewrites the system prompt when
its skill catalog changes causes one miss; changes appended to the conversation keep the cache.

### Add a skill in Chat

Choose **Add skill** and open a local `SKILL.md`. **Review instructions** shows the text that will be
sent; **Remove skill** drops it. Then ask your question and attach the files the skill needs.

<figure class="screenshot"><a href="../../screenshots/chat-skill.png" title="Open full size"><img src="../../screenshots/chat-skill.png" alt="A review-change instruction dialog showing the text to send, with Remove skill and Done buttons" width="1100" height="800" loading="lazy" decoding="async"></a><figcaption>Review the instructions while they are still part of the draft.</figcaption></figure>

Try the [review-change example](https://github.com/hupe1980/mrun/blob/main/examples/skills/review-change/SKILL.md)
with a small diff attached.

Chat supports single-file skills in the [Agent Skills format](https://agentskills.io/specification), in
UTF-8 and up to 64 KiB. It sends the name and instructions as part of your message, so they stay in the
conversation. It reads no scripts or other files next to the skill and ignores `allowed-tools`: only the
tools you turned on can run.

## Tools in mrun's chats

The window's Chat and `mrun run` are MCP clients. Their servers are in `~/.mrun/mcp.json`, in the
`mcpServers` format other clients use (`command`, `args`, `env`, `cwd`, or `url`, `headers`):

```sh
mrun mcp add workspace          # mrun's own tools in this folder
mrun mcp add fetch              # web pages as text
mrun mcp add browser            # websites in a sandboxed browser
mrun mcp add search             # web search (Exa, no key)
mrun mcp import claude-code     # or claude-desktop: their servers, names you have are kept
mrun mcp ls                     # each server with its tools, sandbox and errors
mrun run qwen3.6 --mcp workspace
```

In the window, the tools button in the message field turns servers on for one chat and shows
how many prompt tokens their definitions add; Settings › Tools adds, imports and lists them.

<figure class="screenshot"><a href="../../screenshots/tools.png" title="Open full size"><img src="../../screenshots/tools.png" alt="Chat: the model asks to run cargo test in the workspace; Deny, Always Allow and Allow" width="1100" height="720" loading="lazy" decoding="async"></a><figcaption>Every call waits for you: Allow (<kbd>Return</kbd>), Always Allow in this chat (<kbd>⌥Return</kbd>) or Deny (<kbd>Esc</kbd>)</figcaption></figure>

**Each call asks first.** The card says what will happen: the command, the file and its diff, or
the host a call reaches. In `mrun run`, *always* for a tool that takes a URL covers that
host only. Deny sends the model an error result. A reply may call tools up to 20
times; then it stops and says so. In `mrun run` the question is `[y]es / [a]lways / [n]o`;
if the call is too long to show, `[v]iew all of it` prints it and asks again.

**Images.** A tool's images, such as the browser's screenshots, reach a model that reads images
and show on the call's card; click the card to see them large. A model that reads none gets a short
note in their place, and the card says so. mrun takes PNG, JPEG, WebP and GIF, sent inline, up to 4
per result and 12 MB per chat, and never fetches an address a tool returns. An image it refuses is
named in the result with the reason. `mrun run` passes images on too and prints how many came.

**mrun's own tools.** `workspace` has `read`, `write`, `edit` (replaces one exact string),
`glob`, `grep` and `bash` (120 s, 30,000 characters of output: its start and end), every path inside its folder.
`search` finds pages: up to 8 results with title, URL, date and a passage. Queries go to
[Exa](https://exa.ai) without a key (`EXA_API_KEY` if set), or to a service you choose: `--provider brave` with
`BRAVE_API_KEY`, or `--provider searxng --url http://127.0.0.1:8888` for your own SearXNG
instance (`json` in its `search.formats`). The card and the privacy line name the service; keys stay in
`mcp.json`. `fetch` reads a page as text; a redirect to another host is returned, not
followed, so the next call names that host. It reaches public
addresses only and uses no proxy; `mrun mcp add fetch --allow-local` also allows localhost and
private networks. `browser` ([pageon](https://github.com/hupe1980/pageon), built in)
is for pages that need JavaScript or interaction: it shows the page as elements with refs
(`button e12 "Pay now"`) and clicks, types, scrolls, uses tabs and rewinds.
Page content runs in a sandbox with no files, network or programs of its own; private-network addresses are
refused unless the entry allows them:

```sh
mrun mcp add browser --allow-local                      # also localhost and your dev servers
mrun mcp add browser --origin github.com --origin docs.rs   # only these sites
PAGEON_SECRET_SHOP=… mrun mcp add browser --secret shop@shop.example   # a login
```

The model types a secret as `secret://shop`; it never sees the value, which stays in the entry's
`env` in `mcp.json`. In the window, *Add Browser…* offers any site, any site and local servers, or
only the sites you name. All four are ordinary MCP servers (`mrun mcp serve workspace --root DIR`, `mrun mcp
serve fetch`, `mrun mcp serve browser`, `mrun mcp serve search`), so any agent can use them.

**Sandboxed by default.** Local servers run in a [procage](https://github.com/hupe1980/procage)
sandbox (Seatbelt on macOS, Landlock on Linux). A server gets a private folder,
`~/.mrun/mcp/<name>`, to work in; a `cwd` you set is read-only instead. Your secrets, startup files,
Hugging Face token and the settings of mrun, Claude, Codex and OpenCode stay hidden. The network reaches only npm, PyPI and
GitHub so `npx` and `uvx` servers can start; each server keeps its own package cache in its folder,
so its first start downloads. Where the system cannot sandbox (Linux without Landlock), a sandboxed server does not
start; the error says so. A `sandbox` block widens it:

```json
{"mcpServers": {"notes": {"command": "npx", "args": ["-y", "notes-mcp"],
  "sandbox": {"workspace": "~/notes", "write": true, "hosts": ["api.notes.app"]}}}}
```

When the sandbox stops a call, the card shows what was denied and *Allow …*, which adds it to
the server's block (`mrun mcp allow notes --write ~/notes/x` or `--host api.notes.app`).
`"sandbox": false` runs a server unconfined; agents run all MCP servers that way.

**Remote servers.** A `url` server receives your calls; a redirect to another origin is not
followed, so your headers stay with it; its host shows on the card and on the
privacy line while a chat uses it. Env values and headers stay in `mcp.json` (mode 0600) and
never appear in the window, logs or `mrun mcp ls`.

## What mrun refuses

Anthropic's `mcp_servers` and `container` fields and server-executed tools ask the server to run
tools. mrun's server executes nothing, so these requests are refused with an error naming the
field.
