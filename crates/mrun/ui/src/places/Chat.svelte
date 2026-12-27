<script lang="ts">
  // Chat with the served model through the public Messages API, as any agent would.
  // A flat list of chats, a reply that streams and stops on Esc keeping what arrived, a stats
  // line under each reply, and the inspector for the system prompt and sampling.
  import { here } from "../lib/machine";
  import { onMount, tick } from "svelte";
  import SkillReview from "../components/SkillReview.svelte";
  import Attachments from "../components/Attachments.svelte";
  import Inspector from "../components/Inspector.svelte";
  import Message from "../components/Message.svelte";
  import Symbol from "../components/Symbol.svelte";
  import ToolsPicker from "../components/ToolsPicker.svelte";
  import { ask as confirmAction, asking } from "../lib/ask.svelte";
  import { readSkill } from "../lib/skill";
  import { blocks, fence, keepResult, readAttachment, resultContent } from "../lib/attach";
  import { promptFit, type Fit, host, streamMessages } from "../lib/api";
  import { exportMarkdown, searchHit, tokens } from "../lib/format";
  import { copyText } from "../lib/clipboard";
  import { live } from "../lib/live.svelte";
  import { contextMenu } from "../lib/native.svelte";
  import { serviceHost, tools } from "../lib/tools.svelte";
  import type { Attachment, Chat, Message as Msg, Sampling, Stats, ToolCall } from "../lib/types";

  let { active }: { active: boolean } = $props();

  let sequence = 0;
  const fresh = (): Chat => {
    const now = new Date().toISOString();
    return {
      id: Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, "0")).join(""),
      title: ++sequence === 1 ? "New Chat" : `New Chat ${sequence}`,
      created: now,
      updated: now,
      model: null,
      system: null,
      sampling: {},
      thinking: null,
      messages: [],
    };
  };

  let chats = $state<Chat[]>([fresh()]);
  // svelte-ignore state_referenced_locally
  let currentId = $state(chats[0]!.id);
  let query = $state("");
  let streaming = $state<AbortController | null>(null);
  /** The running reply, so Edit and Regenerate can stop it and wait. */
  let running: Promise<void> | null = null;
  /** The served model reads images (`/v1/models` `input_modalities`). */
  let vision = $state(false);

  let picker: HTMLInputElement | undefined = $state();
  let dragging = $state(false);
  let inspector = $state(false);
  let defaults = $state<Record<string, any>>({ temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0 });
  let thinkingFamily = $state(false);
  let scroller: HTMLElement | undefined = $state();
  /** Tools: the picker, the calls waiting for the user, and whether a reply's tools run. */
  let toolsOpen = $state(false);
  let toolsBusy = $state(false);
  const decisions = new Map<string, (d: Decision) => void>();
  type Decision = "once" | "always" | "deny" | "retry" | "continue";
  /** The most tool rounds one reply may take. */
  const ROUNDS = 20;
  let composer: HTMLTextAreaElement | undefined = $state();

  const current = $derived(chats.find((c) => c.id === currentId) ?? chats[0]!);
  // Titles and message text, with the matching excerpt.
  const visible = $derived(
    chats
      .map((c) => ({ c, hit: searchHit(c, query) }))
      .filter((x) => x.hit !== null)
      .sort((a, b) => b.c.updated.localeCompare(a.c.updated)),
  );
  const model = $derived(live.status?.model?.id ?? null);
  const keep = $derived(live.app?.prefs?.keep_chats ?? null);
  const ask = $derived(keep === null && current.messages.length === 0 && chats.length === 1);
  const ready = $derived(live.state !== "stopped" && live.state !== "loading" && model !== null);
  const toolsOn = $derived(current.tools ?? []);
  type Slot = { id: number; bytes: number; name: string; skill: boolean; item?: Attachment };
  function empty() {
    return { text: "", bytes: 0, slots: [] as Slot[], editing: null as number | null, editText: "",
      refused: [] as { name: string; reason: string }[], notice: "", destination: "", unknown: false, locked: false };
  }
  type Draft = ReturnType<typeof empty>;
  // Separate from Chat so serialization, search and exports can only see committed turns.
  // svelte-ignore state_referenced_locally
  let drafts = $state<Record<string, Draft>>({ [currentId]: empty() });
  const work = $derived(drafts[currentId]!);
  const pending = $derived(work.slots.flatMap(s => s.item ? [s.item] : []));
  const files = $derived(work.slots.flatMap(s => !s.skill && s.item ? [s.item] : []));
  const reading = $derived(work.slots.length !== pending.length);
  const occupied = (d?: Draft) => !!d && Boolean(d.text || d.slots.length || d.editing !== null || d.refused.length || d.unknown);
  let slotId = 0;
  let skillPicker = $state<HTMLInputElement>();
  let submitting = $state("");
  let fit = $state<Fit | null>(null);
  let fitStatus = $state("");
  let check: AbortController | undefined;
  const remote = $derived(Boolean(live.status?.remote || live.status?.pod || live.status?.pool));
  const generation = $derived(live.status?.generation);
  const destination = $derived(JSON.stringify([model, generation, live.status?.model?.identity, live.status?.pod?.id,
    live.status?.pool?.name, remote, live.app?.server.port]));
  const changed = $derived(Boolean(work.destination && work.destination !== destination));
  const canCheck = $derived(!changed && !work.unknown && work.editing === null && ready && !remote && !!generation && !reading && !work.locked && !streaming && !toolsBusy);
  const hasInput = $derived(Boolean(work.text.trim() || pending.length));
  const blocked = $derived(work.editing !== null || !hasInput || !ready || reading || work.locked || work.unknown || changed || !!fit?.remove);

  function invalidate() {
    check?.abort();
    check = undefined;
    fit = null;
    fitStatus = "";
  }

  // Observe only small settings and revision signals. Never render a prompt per keystroke.
  $effect(() => {
    void [currentId, destination, ready, active, thinkingFamily, work.text, pending,
      current.system, current.thinking, current.messages.length, JSON.stringify(current.sampling),
      JSON.stringify(current.tools), tools.list, work.editing];
    invalidate();
    return () => check?.abort();
  });

  async function review() {
    if (!canCheck || !generation || !hasInput || check || fit) return;
    const controller = new AbortController();
    check = controller;
    fitStatus = "Checking fit…";
    const timeout = setTimeout(() => {
      if (check !== controller) return;
      invalidate();
      fitStatus = "Check timed out. Try again.";
    }, 2000);
    try {
      const result = await promptFit(proposal().body, generation, controller.signal);
      if (controller.signal.aborted) return;
      fit = result;
      fitStatus = "";
    } catch {
      if (!controller.signal.aborted) fitStatus = "Fit unavailable. Check the local model and retry.";
    } finally {
      clearTimeout(timeout);
      if (check === controller) check = undefined;
    }
  }

  function reserve(d: Draft, delta: number) {
    if (delta <= 0 && occupied(d)) { d.notice = ""; return true; }
    const all = Object.values(drafts);
    if ((!occupied(d) && all.filter(occupied).length >= 8) ||
        all.reduce((n, x) => n + x.bytes + x.slots.reduce((a,b) => a + b.bytes, 0), 0) + delta > 32 * 1024 ** 2) {
      d.notice = "Draft limit reached (8 drafts or 32 MiB). Remove a file or discard a draft.";
      return false;
    }
    d.notice = "";
    if (!occupied(d)) d.destination = destination;
    return true;
  }

  function typeText(value: string, editing = false) {
    const key = editing ? "editText" : "text";
    // A long paste followed by typing must not allocate a copy of the entire draft twice per key.
    const old = work[key];
    const delta = value.startsWith(old) && !/[\uD800-\uDBFF]$/.test(old)
      ? new TextEncoder().encode(value.slice(old.length)).length
      : new TextEncoder().encode(value).length - new TextEncoder().encode(old).length;
    if (work.locked || !reserve(work,delta)) { if (!editing && composer) composer.value = work.text; return; }
    work.bytes += delta;
    work[key] = value;
    if (!occupied(work)) work.destination = "";
    invalidate();
  }

  function select(id: string) {
    drafts[id] ??= empty();
    currentId = id;
    toolsOpen = false;
    invalidate();
    void tick().then(() => composer?.focus());
  }

  async function confirmLoss(id: string, deleting: boolean) {
    const owner = drafts[id];
    const selection = currentId;
    const chat = chats.find(c => c.id === id);
    if (!chat || owner?.locked || asking.question) return false;
    const text = owner?.text;
    const edit = owner?.editText;
    const slots = owner?.slots;
    const answer = await confirmAction(
      deleting ? `Delete “${chat.title}” and its draft?` : `Discard draft in “${chat.title}”?`,
      deleting ? "Delete" : "Discard",
      { destructive: true, detail: deleting ? "This removes the conversation and unsent work." : "Sent messages will stay." },
    );
    return answer && selection === currentId && drafts[id] === owner && owner?.text === text &&
      owner?.editText === edit && owner?.slots === slots && !owner?.locked && submitting !== id;
  }

  async function discard() {
    const id = currentId;
    if (await confirmLoss(id, false)) {
      drafts[id] = empty();
      invalidate();
    }
    composer?.focus();
  }

  // The privacy line names the remote hosts this chat's tools reach.
  $effect(() => {
    tools.hosts = toolsOn
      .map((n) => tools.server(n))
      .map((s) => (s?.kind === "http" ? s.host : serviceHost(s)))
      .filter((h): h is string => Boolean(h));
  });
  $effect(() => {
    if (toolsOn.length && !tools.list) void tools.load("start");
  });

  onMount(async () => {
    if (live.app?.prefs?.keep_chats) {
      try {
        const initial = currentId;
        const list = await host.chats();
        const loaded = await Promise.all(list.map((c) => host.chat(c.id)));
        if (loaded.length && live.app?.prefs?.keep_chats) {
          const untouched = initial === currentId && !occupied(work) && !current.messages.length;
          chats = [...chats.filter(c => !untouched || c.id !== initial), ...loaded.filter(c => !chats.some(x => x.id === c.id))];
          if (untouched && chats.length) select(chats[0]!.id);
        }
      } catch {
        /* kept chats unreadable: start empty */
      }
    }
  });

  // The model's own sampling defaults and whether it thinks (from the public models route).
  $effect(() => {
    const expected = destination;
    vision = thinkingFamily = false;
    if (!model) return;
    host
      .modelInfo(model)
      .then((info) => {
        if (expected !== destination) return;
        const d = (info as any).defaults;
        if (d) defaults = d;
        thinkingFamily = Boolean((info as any).thinking);
        vision = ((info as any).input_modalities ?? []).includes("image");
      })
      .catch(() => {});
  });

  async function persist(chat: Chat) {
    if (live.app?.prefs?.keep_chats) await host.saveChat($state.snapshot(chat) as Chat).catch(() => {});
  }

  function newChat() {
    const c = fresh();
    chats = [c, ...chats.filter(x => x.messages.length || occupied(drafts[x.id]) || x.id === submitting)];
    for (const id of Object.keys(drafts)) if (!chats.some(x => x.id === id)) delete drafts[id];
    query = "";
    select(c.id);
  }

  async function choose(keepChats: boolean) {
    await host.prefs({ keep_chats: keepChats }).catch(() => {});
    await live.tick();
  }

  function request(chat: Chat): Record<string, unknown> {
    const sampling: Sampling = chat.sampling;
    const body: Record<string, unknown> = {
      model,
      max_tokens: sampling.max_tokens ?? 8192,
      messages: chat.messages.filter((m) => !m.error || m.text || m.tools?.length).flatMap(turn),
    };
    const defs = tools.definitions(chat.tools ?? []);
    if (defs.length) body.tools = defs;
    if (chat.system) body.system = chat.system;
    for (const k of ["temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed"] as const) {
      if (sampling[k] !== undefined) body[k] = sampling[k];
    }
    if (thinkingFamily && chat.thinking !== false) body.thinking = { type: "enabled", budget_tokens: 8192 };
    return body;
  }

  /** A message as the API's turns: a reply that called tools is followed by their results. */
  function turn(m: Msg): Record<string, unknown>[] {
    if (m.role === "user") return [{ role: "user", content: blocks(m) }];
    if (!m.tools?.length) return [{ role: "assistant", content: m.text }];
    return [
      {
        role: "assistant",
        content: [...(m.text ? [{ type: "text", text: m.text }] : []), ...m.tools.map((t) => ({ type: "tool_use", id: t.id, name: t.name, input: t.input }))],
      },
      {
        role: "user",
        content: m.tools.map((t) => ({
          type: "tool_result",
          tool_use_id: t.id,
          content: resultContent(t, vision),
          is_error: t.state !== "done",
        })),
      },
    ];
  }

  function proposal() {
    const question: Msg = { role: "user", text: work.text.trim(), ...(pending.length ? { attachments: pending } : {}) };
    return { question, body: request({ ...current, messages: [...current.messages, question] }) };
  }

  type Submission = { body: Record<string, unknown>; accept: () => void };
  async function send() {
    if (blocked || streaming || toolsBusy || submitting || asking.question) return;
    const chat = current;
    const owner = work;
    const { question, body } = proposal();
    owner.locked = true;
    owner.notice = "";
    invalidate();
    try {
      await reply(chat, { body, accept() {
        if (drafts[chat.id] !== owner) return;
        if (!chat.messages.length) chat.title = (question.text.split("\n")[0] || question.attachments?.[0]?.name || "Chat").slice(0,60);
        chat.model = String(body.model);
        chat.messages.push(question);
        drafts[chat.id] = empty();
      } });
    } finally {
      owner.locked = false;
    }
  }

  async function addFiles(files: Iterable<File>, skill = false) {
    const d = work;
    if (d.locked || asking.question) return;
    const id = currentId;
    for (const file of files) {
      if (d.slots.length >= 32) { d.notice = "Remove a file before adding more (32 per draft)."; break; }
      if (!reserve(d, file.size)) break;
      const slot = ++slotId;
      d.slots.push({ id: slot, bytes: file.size, name: file.name.slice(0,255), skill });
      const read = skill ? readSkill(file) : readAttachment(file, vision);
      void read.catch(() => ({ ok: false as const, name: file.name, reason: "Could not read the file." })).then(result => {
        if (drafts[id] !== d) return;
        const target = d.slots.find(s => s.id === slot);
        if (!target) return;
        if (!result.ok) {
          d.refused = [...d.refused.slice(-7), { name: result.name, reason: result.reason }];
          d.slots = d.slots.filter(s => s !== target);
        } else target.item = { ...result.attachment, estimated: true };
      });
    }
  }
  function onDrop(e: DragEvent) {
    dragging = false;
    if (!e.dataTransfer?.files.length) return;
    e.preventDefault();
    void addFiles(e.dataTransfer.files);
  }

  function onPaste(e: ClipboardEvent) {
    const files = e.clipboardData?.files;
    if (files?.length) {
      e.preventDefault();
      void addFiles(files);
    }
  }

  async function exportChat(c: Chat, save: boolean) {
    const owner = work;
    const text = exportMarkdown(c, fence);
    if (!save) {
      if (!(await copyText(text))) owner.refused = [{ name: c.title, reason: "Couldn't copy." }];
      return;
    }
    await host.exportChat(c.title, text).catch((e) => (owner.refused = [{ name: c.title, reason: String((e as Error).message) }]));
  }

  function reply(chat: Chat, submission?: Submission): Promise<void> {
    submitting = chat.id;
    running = converse(chat, submission).finally(() => { running = null; submitting = ""; });
    return running;
  }

  /** Replies, runs the tools a reply calls (each allowed first), and replies again. */
  async function converse(chat: Chat, submission?: Submission) {
    const target = destination;
    for (let round = 1; ; round++) {
      if (destination !== target) return;
      const msg = await replyNow(chat, round === 1 ? submission : undefined);
      if (destination !== target || !msg.tools?.length || msg.error || msg.stats?.stop === "stopped") return;
      if (!(await runTools(chat, msg))) return;
      await persist(chat);
      if (round >= ROUNDS) {
        msg.error = `Stopped after ${ROUNDS} tool rounds. Send a message to continue.`;
        return;
      }
    }
  }

  /** Waits for the card's buttons (or the keyboard) on one call. */
  function decide(call: ToolCall, state: "asking" | "blocked"): Promise<Decision> {
    // Stopped meanwhile: nobody will answer, so the answer is no.
    if (!toolsBusy) return Promise.resolve("deny");
    call.state = state;
    void scrollDown();
    return new Promise((resolve) => decisions.set(call.id, resolve));
  }

  function onDecide(id: string, d: Decision) {
    decisions.get(id)?.(d);
    decisions.delete(id);
  }

  /** "Allow …" on a denial: the server's block gains it; Run Again then uses it. */
  async function onAllow(id: string, index: number) {
    const call = current.messages.flatMap((m) => m.tools ?? []).find((t) => t.id === id);
    const found = call && tools.resolve(call.name, toolsOn);
    const den = call?.denials?.[index];
    if (!call || !found || !den?.fix) return;
    try {
      await host.mcpAllow(found.server.name, den.fix);
      call.denials = call.denials!.map((d, i) => (i === index ? { text: `Allowed: ${d.label?.replace(/^Allow /, "")}`, fix: undefined } : d));
    } catch (e) {
      call.denials = [...call.denials!, { text: (e as Error).message }];
    }
  }

  /** Runs a reply's calls in order; false when the user stopped. */
  async function runTools(chat: Chat, msg: Msg): Promise<boolean> {
    toolsBusy = true;
    try {
      for (const call of msg.tools!) {
        const found = tools.resolve(call.name, chat.tools ?? []);
        if (!found) {
          call.state = "failed";
          call.result = `No tool ${call.name} is on in this chat.`;
          continue;
        }
        let d: Decision = (chat.always ?? []).includes(call.name) ? "once" : await decide(call, "asking");
        if (!toolsBusy) return false;
        call.auto = d === "once" && (chat.always ?? []).includes(call.name);
        if (d === "deny") {
          call.state = "denied";
          call.result = "The user declined this call.";
          continue;
        }
        if (d === "always") chat.always = [...(chat.always ?? []), call.name];
        for (;;) {
          call.state = "running";
          const r = await host.mcpCall(found.server.name, found.tool, call.input).catch((e) => ({ text: String((e as Error).message), is_error: true, images: [], denials: [] }));
          keepResult(chat.messages, call, r.text, r.images);
          call.denials = r.denials;
          call.state = r.is_error ? "failed" : "done";
          if (!toolsBusy) return false;
          if (!r.denials?.some((x) => x.fix)) break;
          d = await decide(call, "blocked");
          if (!toolsBusy) return false;
          if (d !== "retry") {
            call.state = r.is_error ? "failed" : "done";
            break;
          }
        }
      }
      return true;
    } finally {
      toolsBusy = false;
    }
  }

  async function replyNow(chat: Chat, submission?: Submission) {
    const body = submission?.body ?? request(chat);
    const owner = drafts[chat.id]!;
    let accepted = false;
    let complete = false;
    let msg: Msg = { role: "assistant", text: "" };
    function accept() {
      if (accepted) return;
      accepted = true;
      submission?.accept();
      chat.messages.push(msg);
      msg = chat.messages.at(-1)!;
    }
    if (!submission) accept();
    const controller = new AbortController();
    streaming = controller;
    const started = performance.now();
    let first: number | null = null;
    let thinkStart: number | null = null;
    let output = 0;
    const calls = new Map<number, ToolCall>();
    const stats: Stats = { prompt_tokens: 0, cached_tokens: 0, ttft_ms: null, decode_tps: null, stop: "end" };
    void scrollDown();
    try {
      for await (const ev of streamMessages(body, controller.signal)) {
        if (ev.type === "usage") accept();
        if (!accepted) {
          if (ev.type === "error" && ev.refused) owner.notice = "Message refused. Check the input and context size, then try again.";
          continue;
        }
        switch (ev.type) {
          case "meta":
            stats.miss = ev.miss;
            stats.cached_tokens = ev.miss.cached;
            stats.prompt_tokens = ev.miss.cached + ev.miss.processed;
            break;
          case "usage":
            if (!stats.prompt_tokens) {
              stats.prompt_tokens = ev.input;
              stats.cached_tokens = ev.cached;
            }
            break;
          case "thinking":
            first ??= performance.now();
            thinkStart ??= performance.now();
            msg.reasoning_started ??= Date.now();
            // mrun streams one delta per token.
            msg.reasoning_tokens = (msg.reasoning_tokens ?? 0) + 1;
            msg.reasoning = (msg.reasoning ?? "") + ev.text;
            break;
          case "text":
            first ??= performance.now();
            if (thinkStart !== null && msg.reasoning_ms === undefined) msg.reasoning_ms = performance.now() - thinkStart;
            msg.text += ev.text;
            void scrollDown();
            break;
          case "output":
            output = ev.tokens;
            break;
          case "stop":
            complete = true;
            stats.stop = ev.reason === "max_tokens" ? "length" : ev.reason === "tool_use" ? "tools" : "end";
            break;
          case "speculation":
            stats.speculation = ev.speculation;
            break;
          case "error":
            msg.error = ev.message;
            stats.stop = "error";
            break;
          case "tool_start": {
            first ??= performance.now();
            msg.tools = [...(msg.tools ?? []), { id: ev.id, name: ev.name, input: {}, raw: "", state: "pending" }];
            calls.set(ev.index, msg.tools[msg.tools.length - 1]!);
            void scrollDown();
            break;
          }
          case "tool_args": {
            const c = calls.get(ev.index);
            if (c) c.raw = (c.raw ?? "") + ev.json;
            break;
          }
        }
      }
    } catch (e) {
      if (controller.signal.aborted) stats.stop = "stopped";
      else {
        msg.error = "The connection to mrun was lost.";
        stats.stop = "error";
      }
    }
    if (!accepted) {
      streaming = null;
      if (!owner.notice) owner.unknown = true;
      return { role: "assistant", text: "", error: "Not confirmed" } as Msg;
    }
    if (!complete && !msg.error && stats.stop !== "stopped") {
      msg.error = "The reply ended before completion.";
      stats.stop = "error";
    }
    const end = performance.now();
    if (first !== null) {
      stats.ttft_ms = first - started;
      if (output > 1 && end > first) stats.decode_tps = (output - 1) / ((end - first) / 1000);
    }
    if (thinkStart !== null && msg.reasoning_ms === undefined) msg.reasoning_ms = end - thinkStart;
    for (const c of msg.tools ?? []) {
      try {
        c.input = c.raw ? JSON.parse(c.raw) : {};
      } catch {
        c.state = "failed";
        c.result = "The model's arguments were not valid JSON.";
      }
      delete c.raw;
    }
    // A stopped reply's calls never run.
    if (stats.stop === "stopped" || msg.error) msg.tools = msg.tools?.filter((c) => c.state !== "pending");
    msg.stats = stats;
    streaming = null;
    chat.updated = new Date().toISOString();
    await persist(chat);
    return msg;
  }

  function stop() {
    streaming?.abort();
    // Stop while tools wait or run: deny what is asked and end the turn.
    toolsBusy = false;
    for (const id of [...decisions.keys()]) onDecide(id, "deny");
  }

  /** Stops a running reply (as Stop does) and waits until it has settled. */
  async function settle() {
    if (!running) return;
    stop();
    await running;
  }

  async function regenerate() {
    const chat = current;
    if (submitting && submitting !== chat.id) return;
    await settle();
    if (chat !== current || !ready || changed || submitting || work.unknown || chat.messages.at(-1)?.role !== "assistant") return;
    const messages = chat.messages.slice(0, -1);
    await submitRevision(chat, messages, () => { chat.messages = messages; });
  }

  function startEdit(index: number) {
    const m = current.messages[index];
    if (m?.role !== "user" || work.locked) return;
    const bytes = new TextEncoder().encode(m.text).length;
    if (!reserve(work, bytes - new TextEncoder().encode(work.editText).length)) return;
    work.bytes += bytes - new TextEncoder().encode(work.editText).length;
    work.editText = m.text;
    work.editing = index;
  }

  function cancelEdit() {
    if (work.locked) return;
    work.bytes -= new TextEncoder().encode(work.editText).length;
    work.editText = "";
    work.editing = null;
    composer?.focus();
  }

  /** Sends an edited question: the chat continues from it, the later turns are dropped. */
  async function commitEdit(index: number, text: string) {
    const chat = current;
    if (submitting && submitting !== chat.id) return;
    await settle();
    if (chat !== current) return;
    if (!ready || changed || submitting || work.unknown || work.editing !== index) return;
    const original = chat.messages[index]!;
    const messages = [...chat.messages.slice(0,index), { ...original, text }];
    await submitRevision(chat, messages, () => {
      if (index === 0 && chat.title === original.text.split("\n")[0]!.slice(0,60))
        chat.title = text.split("\n")[0]!.slice(0,60);
      chat.messages = messages;
      const owner = drafts[chat.id]!;
      owner.bytes -= new TextEncoder().encode(owner.editText).length;
      owner.editText = "";
      owner.editing = null;
    });
  }

  async function submitRevision(chat: Chat, messages: Msg[], accept: () => void) {
    const owner = work;
    owner.locked = true;
    owner.notice = "";
    invalidate();
    try {
      await reply(chat, { body: request({ ...chat, messages }), accept });
    } finally {
      owner.locked = false;
    }
  }

  function chatMenu(e: MouseEvent | KeyboardEvent, c: Chat) {
    const some = c.messages.length > 0;
    void contextMenu(e, [
      { id: "open", title: "Open" },
      "-",
      { id: "copy-md", title: "Copy as Markdown", enabled: some },
      { id: "save-md", title: "Save as Markdown…", enabled: some },
      "-",
      { id: "delete", title: "Delete Chat", destructive: true, enabled: some },
    ]).then((id) => {
      if (id === "open") select(c.id);
      else if (id === "copy-md" || id === "save-md") void exportChat(c, id === "save-md");
      else if (id === "delete") void remove(c.id);
    });
  }

  async function remove(id: string) {
    if (id === submitting) return;
    if (occupied(drafts[id]) && !(await confirmLoss(id, true))) return;
    delete drafts[id];
    chats = chats.filter((c) => c.id !== id);
    if (!chats.length) chats = [fresh()];
    if (currentId === id) select(chats[0]!.id);
    if (live.app?.prefs?.keep_chats) await host.deleteChat(id).catch(() => {});
  }

  async function scrollDown() {
    await tick();
    scroller?.scrollTo({ top: scroller.scrollHeight });
  }

  function onKey(e: KeyboardEvent) {
    if (!active || asking.question) return;
    const cmd = e.metaKey || e.ctrlKey;
    if ((e.key === "Escape" || (cmd && e.key === ".")) && (streaming || toolsBusy)) {
      e.preventDefault();
      stop();
    } else if (cmd && e.key.toLowerCase() === "n" && !e.shiftKey) {
      e.preventDefault();
      newChat();
    } else if (cmd && e.key.toLowerCase() === "r") {
      e.preventDefault();
      void regenerate();
    } else if (cmd && e.key.toLowerCase() === "e") {
      e.preventDefault();
      inspector = true;
      void tick().then(() => document.getElementById("system-prompt")?.focus());
    } else if (cmd && e.altKey && e.key.toLowerCase() === "i") {
      e.preventDefault();
      inspector = !inspector;
    }
  }

  function onComposerKey(e: KeyboardEvent) {
    if (e.key === "ArrowUp" && !work.text && !streaming) {
      // ↑ in an empty composer edits the last question, as in Messages.
      const last = current.messages.map((m) => m.role).lastIndexOf("user");
      if (last >= 0) {
        e.preventDefault();
        startEdit(last);
      }
    } else if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      void send();
    }
  }

  export function focusComposer() {
    composer?.focus();
  }
</script>

<svelte:window onkeydown={onKey} />

<div class="chat">
  <nav class="list" aria-label="Chats">
    <div class="list-head">
      <input type="search" placeholder="Search" aria-label="Search chats" bind:value={query} />
      <button class="btn plain" onclick={newChat} aria-label="New chat (⌘N)" title="New Chat (⌘N)"><Symbol name="plus" size={15} /></button>
    </div>
    <ul>
      {#each visible as { c, hit } (c.id)}
        <li>
          <button class="item" class:current={c.id === currentId} onclick={() => select(c.id)} oncontextmenu={(e) => chatMenu(e, c)} onkeydown={(e) => (e.key === "ContextMenu" || (e.shiftKey && e.key === "F10")) && chatMenu(e, c)}>
            <span class="title">{c.title}</span>
            {#if occupied(drafts[c.id])}<span class="sub">Draft</span>
            {:else if hit?.excerpt}
              <span class="sub excerpt">{hit.excerpt}</span>
            {:else}
              <span class="sub">{c.messages.length ? `${Math.ceil(c.messages.length / 2)} ${c.messages.length > 2 ? "turns" : "turn"}` : "Empty"}</span>
            {/if}
          </button>
          {#if (c.messages.length || occupied(drafts[c.id])) && submitting !== c.id}
            <button class="del" aria-label="Delete chat {c.title}" onclick={() => remove(c.id)}><Symbol name="trash" size={12} /></button>
          {/if}
        </li>
      {/each}
    </ul>
    {#if keep === false}<p class="hint">Chats are not kept. Settings › General changes this.</p>{/if}
  </nav>

  <!-- Files dropped anywhere on the conversation are attached. -->
  <section
    class="conversation"
    class:dragging
    aria-label="Conversation"
    ondragover={(e) => {
      if (e.dataTransfer?.types.includes("Files")) {
        e.preventDefault();
        dragging = true;
      }
    }}
    ondragleave={(e) => e.currentTarget === e.target && (dragging = false)}
    ondrop={onDrop}
  >
    <div class="scroll" bind:this={scroller}>
      {#if current.messages.length === 0}
        <div class="welcome">
          <div class="mark" aria-hidden="true"><Symbol name="chat" size={28} /></div>
          <h2>Chat with {model ?? "the local model"}</h2>
          <p>Review the destination and enabled tools before sending. Each reply shows how much of the conversation mrun reused instead of reading it again.</p>
        </div>
      {:else}
        <div class="messages">
          {#each current.messages as m, i (i)}
            <Message
              message={m}
              streaming={submitting === currentId && streaming !== null && i === current.messages.length - 1}
              last={i === current.messages.length - 1}
              editing={work.editing === i} editText={work.editText} ontype={(v) => typeText(v, true)}
              onedit={() => startEdit(i)}
              oncommit={(text) => void commitEdit(i, text)}
              oncancel={cancelEdit}
              onregenerate={() => void regenerate()}
              tools={toolsOn}
              {vision}
              ondecide={onDecide}
              onallow={(id, i) => void onAllow(id, i)}
            />
          {/each}
        </div>
      {/if}
    </div>

    {#if ask}
      <div class="ask" role="group" aria-label="Keep chats">
        <Symbol name="lock" size={14} />
        <span>Keep chats on {here}?</span>
        <button class="btn" onclick={() => choose(false)}>Don’t Keep</button>
        <button class="btn primary" onclick={() => choose(true)}>Keep</button>
      </div>
    {/if}

    <form class="composer" aria-label="Message in {current.title}" onsubmit={(e) => { e.preventDefault(); void send(); }}>
      <div class="review">
        <button type="button" class="btn plain" disabled={work.locked} onclick={() => skillPicker?.click()} title="Review and attach a local SKILL.md">Add skill</button>
        <input bind:this={skillPicker} hidden type="file" accept=".md" aria-label="Skill instructions" onchange={(e) => { if (e.currentTarget.files) void addFiles([...e.currentTarget.files], true); e.currentTarget.value = ""; }} />
        {#if hasInput && !remote && generation}
          <button type="button" class="btn" disabled={!canCheck} onclick={review}>Check fit</button>
        {/if}
        {#if occupied(work)}<button type="button" class="btn plain" disabled={work.locked} onclick={discard}>Discard</button>{/if}
      </div>
      {#each work.slots as slot (slot.id)}
        {#if !slot.item}
          <button type="button" class="btn" onclick={() => work.slots = work.slots.filter(s => s.id !== slot.id)}>Cancel reading {slot.name}</button>
        {:else if slot.skill}
          <SkillReview item={slot.item} disabled={work.locked} onremove={() => {
            work.slots = work.slots.filter(s => s.id !== slot.id);
            composer?.focus();
          }} />
        {/if}
      {/each}
      <Attachments items={files} refused={work.refused} disabled={work.locked} onremove={(i) => { work.slots = work.slots.filter(s => s.item !== files[i]); composer?.focus(); }} ondismiss={() => (work.refused = [])} />
      <div class="result" role="status" aria-atomic="true">
        {#if work.unknown}Delivery unknown. Check the conversation before sending again.
        {:else if work.notice}{work.notice}
        {:else if changed}Destination changed. Review before sending to {remote ? "the remote or pooled model" : model}.
        {:else if remote}Remote or pooled destination · Fit unavailable.
        {:else if fit}
          {tokens(fit.prompt)} input / {tokens(fit.capacity)} context · {tokens(fit.available)} available · {tokens(fit.requested)} requested.
          {#if fit.remove}Remove {tokens(fit.remove)} {fit.remove === 1 ? "token" : "tokens"} for a reply. Edit the message or remove a file.
          {:else if fit.effective < fit.requested}Reply limited to {tokens(fit.effective)} {fit.effective === 1 ? "token" : "tokens"}.{/if}
        {:else}{fitStatus}{/if}
      </div>
      {#if work.unknown}<button type="button" class="btn" onclick={() => work.unknown = false}>I reviewed delivery</button>
      {:else if changed}<button type="button" class="btn" disabled={!ready} onclick={() => work.destination = destination}>Use current destination</button>{/if}
      <button type="button" class="btn plain icon" onclick={() => picker?.click()} aria-label={vision ? "Attach files or images" : "Attach files"} title={vision ? "Attach Files or Images" : "Attach Files"}>
        <Symbol name="clip" size={16} />
      </button>
      <input bind:this={picker} type="file" multiple hidden tabindex="-1" aria-label="Files to attach" onchange={(e) => { const f = e.currentTarget.files; if (f) void addFiles([...f]); e.currentTarget.value = ""; }} />
      <textarea
        bind:this={composer}
        bind:value={() => work.text, (v) => typeText(v)} readonly={work.locked}
        rows="1"
        placeholder={ready ? `Message ${model}` : "Start the server to chat"}
        aria-label="Message"
        onkeydown={onComposerKey}
        onpaste={onPaste}
        disabled={!ready}
      ></textarea>
      <span class="tools-anchor">
        <button type="button" class="btn plain icon" class:on={toolsOn.length > 0} onclick={() => (toolsOpen = !toolsOpen)} aria-label="Tools ({toolsOn.length} on)" aria-expanded={toolsOpen} title="Tools">
          <Symbol name="tool" size={16} />
          {#if toolsOn.length}<i class="badge num">{toolsOn.length}</i>{/if}
        </button>
        {#if toolsOpen}
          <ToolsPicker
            bind:on={() => toolsOn, (v) => (current.tools = v)}
            model={remote ? null : model}
            onclose={() => (toolsOpen = false)}
            onmanage={() => ((toolsOpen = false), window.dispatchEvent(new CustomEvent("mrun:menu", { detail: { item: "settings", target: "tools" } })))}
          />
        {/if}
      </span>
      <button type="button" class="btn plain icon" class:on={inspector} onclick={() => (inspector = !inspector)} aria-label="Chat settings (⌥⌘I)" title="Chat Settings (⌥⌘I)">
        <Symbol name="inspector" size={16} />
      </button>
      {#if streaming || toolsBusy}
        <button type="button" class="send stop" onclick={stop} aria-label="Stop (Esc)" title="Stop (Esc)"><Symbol name="stop" size={12} /></button>
      {:else}
        <button type="submit" class="send" disabled={blocked || !!submitting} aria-label="Send (Return)"><Symbol name="send" size={15} weight={2} /></button>
      {/if}
    </form>
  </section>

  {#if inspector}
    <Inspector bind:chat={chats[chats.findIndex((c) => c.id === currentId)]!} defaults={defaults as any} {thinkingFamily} onclose={() => (inspector = false)} />
  {/if}
</div>

<style>
  .chat {
    position: relative;
    display: flex;
    height: 100%;
    min-height: 0;
  }
  .list {
    width: 220px;
    flex: none;
    border-right: 0.5px solid var(--separator);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .list-head {
    display: flex;
    gap: 4px;
    padding: var(--s3);
  }
  .list-head input {
    flex: 1;
    min-width: 0;
  }
  .list ul {
    list-style: none;
    margin: 0;
    padding: 0 var(--s2);
    overflow-y: auto;
    flex: 1;
  }
  .list li {
    position: relative;
  }
  .item {
    width: 100%;
    display: grid;
    text-align: left;
    padding: 7px 10px;
    border: none;
    border-radius: var(--r-sm);
    background: none;
  }
  .item.current {
    background: var(--accent-soft);
  }
  .item .title {
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    padding-right: 18px;
  }
  .item .sub {
    font-size: 11px;
    color: var(--muted);
  }
  .del {
    position: absolute;
    right: 6px;
    top: 9px;
    border: none;
    background: none;
    color: var(--muted);
    opacity: 0;
  }
  li:hover .del,
  .del:focus-visible {
    opacity: 1;
  }
  .hint {
    color: var(--muted);
    font-size: 11px;
    padding: 0 var(--s3);
  }
  .conversation {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
  }
  .conversation.dragging {
    box-shadow: inset 0 0 0 2px var(--accent);
    background: var(--accent-soft);
  }
  .excerpt {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .scroll {
    flex: 1;
    overflow-y: auto;
    padding: var(--s5) var(--s5) var(--s3);
  }
  .messages {
    display: grid;
    gap: var(--s5);
    max-width: 800px;
    margin: 0 auto;
  }
  .welcome {
    max-width: 420px;
    margin: 12vh auto 0;
    text-align: center;
  }
  .welcome .mark {
    width: 56px;
    height: 56px;
    border-radius: 16px;
    display: grid;
    place-items: center;
    margin: 0 auto var(--s3);
    color: #fff;
    background: linear-gradient(160deg, var(--accent), var(--generating-fill));
  }
  .welcome h2 {
    font: 650 18px/1.3 var(--display);
    margin: 0 0 6px;
  }
  .welcome p {
    color: var(--muted);
    margin: 0;
  }
  .ask {
    display: flex;
    align-items: center;
    gap: var(--s2);
    margin: 0 auto var(--s2);
    padding: 6px 8px 6px 14px;
    border-radius: 999px;
    background: var(--surface);
    box-shadow: var(--shadow);
  }
  .ask span {
    margin-right: var(--s2);
  }
  .composer {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: var(--s2);
    width: min(800px, calc(100% - 2 * var(--s5)));
    margin: 0 auto var(--s4);
    padding: 6px 6px 6px 14px;
    border-radius: 20px;
    background: var(--surface);
    border: 0.5px solid var(--separator);
    box-shadow: var(--shadow);
  }
  .composer textarea {
    flex: 1;
    min-width: 0;
    border: none;
    background: none;
    resize: none;
    padding: 6px 0;
    font-size: 14px;
    max-height: 200px;
    field-sizing: content;
    outline: none;
  }
  .icon {
    width: 30px;
    height: 30px;
    padding: 0;
    justify-content: center;
    color: var(--muted);
  }
  .icon.on {
    color: var(--accent-ink);
  }
  .tools-anchor {
    position: relative;
    display: inline-flex;
  }
  .badge {
    position: absolute;
    top: 1px;
    right: 0;
    min-width: 14px;
    height: 14px;
    padding: 0 3px;
    border-radius: 7px;
    background: var(--accent);
    color: #fff;
    font: 600 9px/14px var(--font);
    font-style: normal;
    text-align: center;
  }
  .send {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    border: none;
    display: grid;
    place-items: center;
    background: var(--accent);
    color: #fff;
  }
  .send:disabled {
    background: var(--fill-2);
  }
  .send.stop {
    background: var(--text);
    color: var(--surface);
  }
  .review, .result { flex: 1 0 100%; min-width: 0; overflow-wrap: anywhere; }
  .review { display: flex; flex-wrap: wrap; gap: 4px; }
  .result { font-size: 13px; }
  .result:empty { display: none; }
  .composer { max-height: 75%; overflow-y: auto; }
  .review button:last-child:not(:first-child) { margin-left: auto; }
  .item.current .sub { font-weight: 500; }

  .conversation { min-height: 0; }
  .composer textarea:focus-visible { outline: 2px solid var(--accent); }
  @media(max-width: 1100px) {
    .chat > :global(aside) { position: absolute; z-index: 20; inset: 0 0 0 auto; max-width: 100%; }
  }
  @media(max-width: 860px) {
    .chat { flex-direction: column; }
    .list { width: 100%; height: 128px; }
    .list-head { padding: 4px; }
    .hint { display: none; }
    .welcome { margin: 0 auto; }
    .scroll { padding: 8px; }
    .composer { width: calc(100% - 12px); padding: 6px; margin-bottom: 6px; }
    .composer textarea { order: -1; flex: 1 0 100%; }
    .ask { flex-wrap: wrap; border-radius: 8px; }
    .del { opacity: 1; }
  }
</style>
