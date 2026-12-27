import turnCases from "./fixtures/turns.json";
import { flushSync } from "svelte";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { live } from "../src/lib/live.svelte";
import type { CloudListing, ConfigView, ModelEntry, Status } from "../src/lib/types";
import CloudSheet from "../src/components/CloudSheet.svelte";
import Agents from "../src/places/Agents.svelte";
import Models from "../src/places/Models.svelte";
import Now from "../src/places/Now.svelte";
import Pool from "../src/places/Pool.svelte";
import PlanSheet from "../src/components/PlanSheet.svelte";
import Sessions from "../src/places/Sessions.svelte";
import Settings from "../src/places/Settings.svelte";
import { render, settle, violations } from "./dom";
import { memoryAt } from "../src/lib/context";
import { bytes } from "../src/lib/format";

const gib = 1024 ** 3;
const status: Status = {
  version: "0.1.0",
  model: { id: "qwen3.6", identity: "x", family: "qwen3_5_moe", syntax: "qwen" },
  numerics: { backend: "nuvec", nax: "off", gpu_family: "applegpu_g16s" },
  budget: { budget: 32 * gib, weights: 19.5 * gib, scratch: gib, kv_capacity_tokens: 262144, kv_bytes_per_token: 20480 },
  queued: 0,
  cache: { live_tokens: 14380, buffer_bytes: gib / 4, checkpoint_bytes: gib / 8, prompt_tokens_total: 100000, cached_tokens_total: 92000, enabled: true },
  last: null,
  requests: [
    { id: 9, api: "messages", lane: 0, phase: "prefill", prompt_tokens: 30000, cached: 17600, progress: 24000, cause: null, unreused: 0, generated: 0, decode_tps: null, age_ms: 900 },
  ],
  finished: [
    { id: 8, api: "messages", prompt_tokens: 14380, generated: 210, ttft_ms: 310, decode_tps: 42.1, stop: "end", cached: 14212, processed: 168, cause: "diverged", divergence: 14000, message: { index: 3, role: "user" }, unreused: 0 },
  ],
  lanes: { configured: 1, busy: 1 },
};

const model = (m: Partial<ModelEntry>): ModelEntry => ({
  name: "qwen3.6", alias: "qwen3.6", repo: "mlx-community/Qwen3.6-35B-A3B-4bit", revision: "abc", size: 20 * gib,
  pulled: false, fit: "fits", verdict: "Fits with 262144 tokens.", max_context: 262144, recommended: false,
  preview: false, serving: false, ...m,
});

// Places fetch on mount; answer with empty listings instead of a real host.
beforeEach(() => {
  vi.stubGlobal("fetch", async () => new Response("[]", { status: 200, headers: { "content-type": "application/json" } }));
});

describe("Now", () => {
  it.each(turnCases)("matches terminal timing for $case", async ({ timing, stop, display, total }) => {
    live.status = { ...status, finished: [{ ...status.finished![0]!, timing, stop }] };
    live.reachable = true;
    const { target, destroy } = render(Now, { onAction: () => {} });
    const details = target.querySelector("details")!;
    expect(details.querySelector("summary")!.textContent).toContain(total + " on server");
    expect([...details.querySelectorAll("dd")].map(d => d.textContent)).toEqual(display);
    if (stop === "stopped") expect(target.textContent).not.toContain("stopped by you");
    await destroy();
  });
  it("distinguishes measured zero from unobserved timing", async () => {
    const timing = { queue_us: 0, prefill_us: 830, worker_ttft_us: 11699, committed_tokens: 2, first_commit_us: 11700, last_commit_us: 120000, total_us: 123000, client_useful_us: null };
    const verification = { bins: [{ source: "model" as const, proposed: 3, checked: 3, rows: 4, accepted: 0, count: 2 }], dropped: 1 };
    live.status = { ...status, finished: [{ ...status.finished![0]!, timing, verification }] };
    live.reachable = true;
    const { target } = render(Now, { onAction: () => {} });
    const details = target.querySelector("details")!;
    details.querySelector("summary")!.click();
    expect(details.textContent).toContain("123 ms on server");
    expect(details.textContent).toContain("Worker committed 2 tokens · first 11 ms · last 120 ms");
    expect([...details.querySelectorAll("td")].map((c) => c.textContent)).toEqual(["Model", "3", "3", "4", "0", "2"]);
    expect(details.textContent).toContain("1 round omitted");
    expect([...details.querySelectorAll("dd")].map((d) => d.textContent)).toEqual(["0 ms", "830 µs", "11 ms", "Unavailable"]);
    expect(await violations()).toEqual([]);
  });
  it("shows the state, the budget, real progress and every request's reuse", async () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.status = status;
    live.reachable = true;
    const { target } = render(Now, { onAction: () => {} });
    flushSync();
    const text = target.textContent ?? "";
    expect(text).toContain("qwen3.6 is working");
    expect(text).toContain("Reading prompt · 24,000 of 30,000 tokens");
    // One finished request is not yet a share worth a headline.
    expect(text).not.toContain("92 %");
    expect(text).toContain("168 computed · edited at message 4 (user)");
    expect(target.querySelector("[role=progressbar]")?.getAttribute("aria-valuenow")).toBe("24000");
    expect(await violations()).toEqual([]);
  });

  it("shows the lifetime share once there is history, never as success green", () => {
    const one = status.finished![0]!;
    live.status = { ...status, finished: [one, { ...one, id: 6 }, { ...one, id: 7 }] };
    const { target } = render(Now, { onAction: () => {} });
    flushSync();
    expect(target.textContent).toContain("92 %");
  });

  it("paints only unintended recomputes amber", () => {
    const one = status.finished![0]!;
    live.status = {
      ...status,
      finished: [
        { ...one, id: 1, cause: "new", message: null, cached: 0, processed: 900, prompt_tokens: 900 },
        { ...one, id: 2, cause: "diverged", message: { index: 6, role: "tool" }, cached: 400, processed: 1980, prompt_tokens: 2380 },
      ],
    };
    const { target } = render(Now, { onAction: () => {} });
    flushSync();
    const ribbons = [...target.querySelectorAll(".recent .ribbon")];
    // Newest first: the tool rewrite, then the new conversation.
    expect(ribbons[0]?.classList.contains("attention")).toBe(true);
    expect(ribbons[0]?.textContent).toContain("1,980 computed · client changed message 7 (tool)");
    expect(ribbons[1]?.classList.contains("attention")).toBe(false);
    expect(ribbons[1]?.textContent).toContain("900 computed · a new conversation");
  });

  it("shows speculative decoding's tokens per pass, overall and per request (006)", () => {
    const one = { ...status.finished![0]!, speculation: { drafted: 120, accepted: 96, passes: 40 } };
    live.status = {
      ...status,
      finished: [one, { ...one, id: 6 }, { ...one, id: 7 }],
      speculation: { mode: "auto", drafted: 530, accepted: 412, passes: 200 },
    };
    const { target } = render(Now, { onAction: () => {} });
    flushSync();
    const text = target.textContent ?? "";
    expect(text).toContain("3.1 tokens per pass, drafted from the prompt");
    expect(text).toContain("3.4 tokens per pass");
    // The model's DFlash drafter says so.
    live.status = {
      ...status,
      finished: [one, { ...one, id: 6 }, { ...one, id: 7 }],
      speculation: { mode: "auto", drafter: "dflash", drafted: 700, accepted: 350, passes: 100 },
    };
    const dflash = render(Now, { onAction: () => {} });
    flushSync();
    expect(dflash.target.textContent).toContain("4.5 tokens per pass, drafted by DFlash");
    live.status = { ...status, speculation: { mode: "off", drafted: 0, accepted: 0, passes: 0 } };
    const off = render(Now, { onAction: () => {} });
    flushSync();
    expect(off.target.textContent).not.toContain("per pass");
  });

  it("offers Start when the server is not running", () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: false, started_by: null }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.status = null;
    live.reachable = false;
    const { target } = render(Now, { onAction: () => {} });
    expect(target.textContent).toContain("mrun is not running");
    expect([...target.querySelectorAll("button")].some((b) => b.textContent?.includes("Start"))).toBe(true);
  });
});

describe("Models", () => {
  it("shows the CLI's verdicts verbatim and never loads a model that won't fit", async () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.models = [
      model({ recommended: true, pulled: true, serving: true }),
      model({ name: "qwen3.5", alias: "qwen3.5", pulled: true, fit: "tight", verdict: "Fits with 40960 tokens. Enough context for Codex, below the minimum for Claude Code and OpenCode." }),
      model({ name: "big", alias: null, repo: "org/big", fit: "wont_fit", verdict: "Does not fit the budget of 36.0 GB." }),
    ];
    const { target } = render(Models, { onError: () => {} });
    const text = target.textContent ?? "";
    expect(text).toContain("Fits with 262144 tokens.");
    expect(text).toContain("Fits with 40960 tokens. Enough context for Codex, below the minimum for Claude Code and OpenCode.");
    expect(text).toContain("Does not fit the budget of 36.0 GB.");
    expect(text).toContain("Best for this Mac");
    const rows = [...target.querySelectorAll("li")].filter((li) => li.textContent?.includes("Does not fit"));
    const download = [...(rows[0]?.querySelectorAll("button") ?? [])].find((b) => b.textContent?.includes("Download"));
    expect(download?.disabled).toBe(true);
    expect(await violations()).toEqual([]);
  });

  it("marks the served model In Use from the server, with one filled button", () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.status = { ...status, model: { ...status.model!, id: "qwen3.5" } };
    live.reachable = true;
    live.models = [
      model({ recommended: true, pulled: true }),
      model({ name: "qwen3.5", alias: "qwen3.5", pulled: true }),
      model({ name: "other", alias: null, repo: "org/other", pulled: true }),
    ];
    const { target } = render(Models, { onError: () => {} });
    const row = [...target.querySelectorAll("li")].find((li) => li.textContent?.includes("qwen3.5"))!;
    expect(row.textContent).toContain("In Use");
    expect([...row.querySelectorAll("button")].some((b) => b.textContent?.trim() === "Use")).toBe(false);
    expect(target.querySelectorAll(".btn.primary").length).toBe(1);
    expect(target.querySelector("h1")).toBeNull();
  });

  it("picks a context per model and shows what it uses, as mrun ls --context (027)", async () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.status = { ...status, model: { ...status.model!, id: "other" } };
    const memory = { fixed: 19 * gib, per_token: 20 * 1024 };
    live.models = [model({ pulled: true, max_context: 217_088, memory, budget: 32 * gib })];
    const sent: any[] = [];
    vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
      if (String(url).includes("/app/actions")) sent.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify(String(url).includes("/app/actions") ? { job: { id: "1", kind: "use", target: "", state: "done", progress: null, error: null } } : []), { status: 200, headers: { "content-type": "application/json" } });
    });
    const { target } = render(Models, { onError: () => {} });
    const select = target.querySelector<HTMLSelectElement>("select[aria-label='Context for qwen3.6']")!;
    expect([...select.options].map((o) => o.textContent)).toEqual([
      "Context: automatic, up to 212K",
      "Context: 16K tokens",
      "Context: 32K tokens",
      "Context: 64K tokens",
      "Context: 128K tokens",
    ]);
    select.value = "65536";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    // The line is the cost model of the `ls --json` row, fixed + tokens × per_token.
    expect(target.querySelector(".context")?.textContent).toContain(`uses ${bytes(memoryAt({ memory }, 65536)!)} of ${bytes(32 * gib)}`);
    [...target.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Use")!.click();
    await settle();
    expect(sent.at(-1)).toMatchObject({ kind: "use", target: "qwen3.6|65536" });
    expect(await violations()).toEqual([]);
  });

  it("ejects the model in use from its row (mrun stop)", async () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.status = status;
    live.reachable = true;
    live.models = [model({ pulled: true, serving: true })];
    const sent: any[] = [];
    vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
      if (String(url).includes("/app/actions")) sent.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify(String(url).includes("/app/actions") ? { job: { id: "1", kind: "stop", target: "", state: "done", progress: null, error: null } } : []), { status: 200, headers: { "content-type": "application/json" } });
    });
    const { target } = render(Models, { onError: () => {} });
    const eject = [...target.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Eject")!;
    expect(eject.title).toBe("Free its memory (mrun stop)");
    eject.click();
    await settle();
    expect(sent.at(-1)).toMatchObject({ kind: "stop" });
    expect(await violations()).toEqual([]);
  });

  it("asks in the window's own sheet before ejecting a model started elsewhere", async () => {
    const { default: Ask } = await import("../src/components/Ask.svelte");
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "other" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.status = status;
    live.reachable = true;
    live.models = [model({ pulled: true, serving: true })];
    const sent: any[] = [];
    vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
      if (String(url).includes("/app/actions")) sent.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify(String(url).includes("/app/actions") ? { job: { id: "1", kind: "stop", target: "", state: "done", progress: null, error: null } } : []), { status: 200, headers: { "content-type": "application/json" } });
    });
    const sheet = render(Ask, {});
    const { target } = render(Models, { onError: () => {} });
    const eject = () => [...target.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Eject")!;
    const button = (label: string) => [...sheet.target.querySelectorAll("button")].find((b) => b.textContent?.trim() === label)!;
    eject().click();
    await settle();
    expect(sheet.target.querySelector("[role=alertdialog]")?.textContent).toContain("Eject qwen3.6?");
    button("Cancel").click();
    await settle();
    expect(sent).toEqual([]);
    eject().click();
    await settle();
    button("Eject").click();
    await settle();
    expect(sent.at(-1)).toMatchObject({ kind: "stop", confirm: true });
    expect(await violations()).toEqual([]);
  });

  it("offers Apply for the model in use only when its context changes (027)", () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.status = { ...status, budget: { ...status.budget!, kv_capacity_tokens: 65536, binding: "context" } };
    live.reachable = true;
    live.models = [model({ pulled: true, serving: true, max_context: 217_088, memory: { fixed: 19 * gib, per_token: 20 * 1024 }, budget: 32 * gib })];
    const { target } = render(Models, { onError: () => {} });
    const select = target.querySelector<HTMLSelectElement>("select")!;
    expect(select.value).toBe("65536");
    const apply = () => [...target.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Apply");
    expect(apply()).toBeUndefined();
    select.value = "32768";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    flushSync();
    expect(apply()).toBeDefined();
  });

  it("shows skeleton rows before the first listing", async () => {
    live.models = null;
    const { target } = render(Models, { onError: () => {} });
    const list = target.querySelector("[aria-busy=true]");
    expect(list?.getAttribute("aria-label")).toBe("Loading models");
    expect(list?.querySelectorAll(".skeleton").length).toBeGreaterThan(0);
    expect(await violations()).toEqual([]);
  });

  it("opens the row's actions on right-click, keyboard-navigable", async () => {
    live.models = [model({ recommended: true, pulled: true })];
    live.status = null;
    const { target } = render(Models, { onError: () => {} });
    const { default: ContextMenu } = await import("../src/components/ContextMenu.svelte");
    const { mount } = await import("svelte");
    mount(ContextMenu, { target: document.body, props: {} });
    target.querySelector("li")!.dispatchEvent(new MouseEvent("contextmenu", { bubbles: true, cancelable: true, clientX: 40, clientY: 40 }));
    flushSync();
    const items = [...document.querySelectorAll("[role=menu] [role=menuitem]")].map((b) => b.textContent);
    expect(items).toEqual(["Use", "Copy as Command", "Remove…"]);
    expect(await violations()).toEqual([]);
  });
});

describe("Agents", () => {
  it("shows the last rows at once and skeletons only before the first listing", () => {
    live.agents = null;
    const first = render(Agents, { onError: () => {} });
    expect(first.target.querySelector("[aria-busy=true]")?.getAttribute("aria-label")).toBe("Loading agents");
    first.destroy();
    live.agents = [{ client: "claude-code", installed: true, connected: true, version: "2.1", refusal: null, files: [] } as any];
    const { target } = render(Agents, { onError: () => {} });
    expect(target.textContent).toContain("Connected to mrun");
    expect(target.querySelector("h1")).toBeNull();
  });
});

describe("Settings", () => {
  it("uses switches for every on/off preference", async () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: true, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    const { target } = render(Settings, { onclose: () => {} });
    const boxes = [...target.querySelectorAll<HTMLInputElement>("input[type=checkbox]")];
    expect(boxes.length).toBeGreaterThanOrEqual(3);
    expect(boxes.every((b) => b.getAttribute("role") === "switch")).toBe(true);
    expect(await violations()).toEqual([]);
  });

  it("switches to Server and shows mrun config show's settings with their sources", async () => {
    const setting = (key: string, value: unknown, source = "default") => ({ key, value, source });
    const configView: ConfigView = {
      path: "/Users/you/.mrun/config.toml",
      exists: true,
      settings: [
        setting("port", 8484),
        setting("model", "qwen3.6", "file:2"),
        setting("budget-gib", null),
        setting("serve.queue", 4, "file:5"),
        setting("serve.no-cache", null),
        setting("serve.speculation", "auto"),
        setting("run.max-tokens", 2048),
      ],
    };
    vi.stubGlobal("fetch", async (url: string) =>
      new Response(JSON.stringify(String(url).includes("/app/config") ? configView : null), { status: 200, headers: { "content-type": "application/json" } }),
    );
    const { target } = render(Settings, { onclose: () => {} });
    await new Promise((r) => setTimeout(r, 0));
    const tab = (name: string) => [...target.querySelectorAll<HTMLButtonElement>("[role=tab]")].find((t) => t.textContent?.includes(name))!;
    tab("Server").click();
    flushSync();
    expect(tab("Server").getAttribute("aria-selected")).toBe("true");
    const rows = [...target.querySelectorAll(".form .row")].map((r) => r.textContent?.replace(/\s+/g, " ").trim());
    expect(rows).toContain("Modelconfig.toml, line 2qwen3.6");
    expect(rows).toContain("Queueconfig.toml, line 54");
    expect(rows).toContain("Memory budget (GiB)defaultautomatic");
    expect(rows).toContain("Speculative decodingdefaultauto");
    expect(rows).toContain("Prefix cachedefaulton");
    expect(target.textContent).not.toContain("Open mrun at login");
    tab("General").click();
    flushSync();
    expect(target.textContent).toContain("Open mrun at login");
    expect(await violations()).toEqual([]);
  });
});

describe("Sheets", () => {
  it("Enter never confirms a destructive question, and the focus goes back afterwards", async () => {
    const { default: Ask } = await import("../src/components/Ask.svelte");
    const { ask, choose } = await import("../src/lib/ask.svelte");
    const sheet = render(Ask, {});
    const before = document.createElement("button");
    document.body.append(before);
    before.focus();
    const label = () => document.activeElement?.textContent?.trim();
    const enter = () => window.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));

    const danger = ask("Remove it?", "Remove", { destructive: true });
    await settle();
    expect(sheet.target.querySelector("dialog")?.open).toBe(true);
    expect(label()).toBe("Cancel");
    enter();
    await settle();
    expect(sheet.target.querySelector("dialog")).not.toBeNull();
    document.activeElement!.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    expect(await danger).toBe(false);
    await settle();
    expect(document.activeElement).toBe(before);

    const plain = choose("Quit?", ["Quit, Keep Pod", "Stop Pod and Quit"]);
    await settle();
    expect(label()).toBe("Stop Pod and Quit");
    (document.activeElement as HTMLButtonElement).click();
    expect(await plain).toBe("Stop Pod and Quit");
  });
});

describe("Cloud in the window (024)", () => {
  const listing = (key: CloudListing["status"]["key"]): CloudListing => ({
    offers: [
      { repo: "Qwen/Qwen3.6-35B-A3B-FP8", weights_bytes: 35e9, context: 262144, min_vram_gb: 48, note: "the local qwen3.6 at full precision", secure: key ? ["NVIDIA L40S", 0.86] : null, community: key ? ["NVIDIA L40S", 0.69] : null, fits: key ? ["NVIDIA L40S", "NVIDIA A100 80GB PCIe"] : [] },
    ],
    gpus: key
      ? [
          { id: "NVIDIA A100 80GB PCIe", name: "A100 80GB", memory_gb: 80, secure_per_hr: 1.19, community_per_hr: null, secure_stock: "Low", community_stock: null },
          { id: "NVIDIA L40S", name: "L40S", memory_gb: 48, secure_per_hr: 0.86, community_per_hr: 0.69, secure_stock: "High", community_stock: "High" },
          { id: "NVIDIA RTX A5000", name: "RTX A5000", memory_gb: 24, secure_per_hr: 0.16, community_per_hr: null, secure_stock: "High", community_stock: null },
        ]
      : [],
    status: { pods: [], key },
    added: [{ repo: "org/mine", weights_bytes: 30e9 }],
    limits: { idle_stop: "45m", max_runtime: "6h", volume_dc: null },
  });
  const serve = (value: CloudListing) =>
    vi.stubGlobal("fetch", async (url: string) =>
      new Response(JSON.stringify(String(url).startsWith("/app/cloud") ? value : []), { status: 200, headers: { "content-type": "application/json" } }),
    );

  it("Models lists the catalog and added models, priced once a key is set", async () => {
    live.models = [];
    serve(listing(null));
    const first = render(Models, { onError: () => {} });
    await settle();
    expect(first.target.textContent).toContain("On a rented GPU · RunPod");
    expect(first.target.textContent).toContain("No RunPod key");
    expect(first.target.textContent).toContain("price after you add your key");
    expect(first.target.textContent).toContain("needs about 40 GB");
    first.destroy();
    serve(listing("keychain"));
    const { target } = render(Models, { onError: () => {} });
    await settle();
    expect(target.textContent).toContain("Key in Keychain");
    expect(target.textContent).toContain("NVIDIA L40S · $0.86/h");
    expect(await violations()).toEqual([]);
  });

  it("the sheet asks for the key first when none is set", async () => {
    live.cloud = listing(null);
    const { target } = render(CloudSheet, { pick: { repo: "org/mine", weights_bytes: 30e9, need: 40 }, onclose: () => {}, onstarted: () => {} });
    await settle();
    expect(target.querySelector("input[type=password]")).not.toBeNull();
    expect(target.textContent).toContain("kept in your Keychain");
    expect(await violations()).toEqual([]);
  });

  it("the sheet offers fitting GPUs, cheapest in stock first, Community only as a saving", async () => {
    live.cloud = listing("keychain");
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: false, started_by: null }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    const { target } = render(CloudSheet, {
      pick: { repo: "Qwen/Qwen3.6-35B-A3B-FP8", weights_bytes: 35e9, need: 48, fits: ["NVIDIA L40S", "NVIDIA A100 80GB PCIe"] },
      onclose: () => {},
      onstarted: () => {},
    });
    await settle();
    const gpus = [...target.querySelectorAll(".gpu .gname")].map((n) => n.textContent);
    expect(gpus).toEqual(["L40S", "A100 80GB"]);
    expect(target.querySelector<HTMLInputElement>(".gpu input")?.checked).toBe(true);
    expect(target.textContent).toContain("Cheaper on Community Cloud: $0.69/h");
    expect(target.textContent).toContain("Your prompts and code go to RunPod");
    expect(target.textContent).toContain("Stops itself after 45m without a request, at most 6h.");
    expect(target.querySelector(".footer .primary")?.textContent?.trim()).toBe("Start · $0.86/h");
    expect(await violations()).toEqual([]);
  });

  it("the sheet starts the GPU it showed at the price it showed", async () => {
    live.cloud = listing("keychain");
    const app = (live.app = { ui_version: "0.1.0", server: { port: 8484, running: false, started_by: null }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] });
    const sent: any[] = [];
    vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
      if (String(url).includes("/app/actions")) sent.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify(String(url).includes("/app/actions") ? { job: { id: "1", kind: "cloud-up", target: "", state: "done", progress: null, error: null } } : String(url).includes("/app/state") ? app : String(url).includes("/mrun/status") ? live.status : []), { status: 200, headers: { "content-type": "application/json" } });
    });
    const { target } = render(CloudSheet, { pick: { repo: "org/mine", weights_bytes: 30e9, need: 40 }, onclose: () => {}, onstarted: () => {} });
    await settle();
    // Renting costs money: Enter on a GPU does not start it.
    target.querySelector(".gpu input")!.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    await settle();
    expect(sent.filter((s) => s.kind === "cloud-up")).toEqual([]);
    target.querySelector<HTMLButtonElement>(".footer .primary")!.click();
    await settle();
    expect(sent.at(-1)).toMatchObject({ kind: "cloud-up", target: "org/mine|NVIDIA L40S|secure|0.86" });
  });

  it("ejecting a rented GPU asks and ends its billing, not only the relay", async () => {
    const { default: Ask } = await import("../src/components/Ask.svelte");
    const app = (live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] });
    live.reachable = true;
    live.status = { ...status, budget: null, cache: null, requests: [], finished: [], pod: { id: "p1", gpu: "NVIDIA L40S", cost_per_hr: 0.86, reachable: true } };
    live.models = [model({ pulled: true, serving: true })];
    const sent: any[] = [];
    vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
      if (String(url).includes("/app/actions")) sent.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify(String(url).includes("/app/actions") ? { job: { id: "1", kind: "cloud-down", target: "", state: "done", progress: null, error: null } } : String(url).includes("/app/state") ? app : String(url).includes("/mrun/status") ? live.status : []), { status: 200, headers: { "content-type": "application/json" } });
    });
    const sheet = render(Ask, {});
    const { target } = render(Models, { onError: () => {} });
    [...target.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Eject")!.click();
    await settle();
    expect(sheet.target.textContent).toContain("Stop the pod?");
    [...sheet.target.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Stop Pod")!.click();
    await settle();
    expect(sent.map((s) => s.kind)).toEqual(["cloud-down"]);
    live.status = status;
  });

  it("Now shows the pod's cost and when it stops by itself", async () => {
    live.app = { ui_version: "0.1.0", server: { port: 8484, running: true, started_by: "ui" }, prefs: { keep_chats: null, menu_bar: true, open_at_login: false, server_port: 8484 }, jobs: [] };
    live.reachable = true;
    live.status = { ...status, budget: null, cache: null, requests: [], finished: [], pod: { id: "p1", gpu: "NVIDIA L40S", cost_per_hr: 0.86, reachable: true, uptime_s: 42 * 60, spend_usd: 0.6, idle_s: 12 * 60, idle_stop_s: 1800 } };
    const { target } = render(Now, { onAction: () => {} });
    flushSync();
    const text = target.textContent ?? "";
    expect(text).toContain("on RunPod · NVIDIA L40S");
    expect(text).toContain("$0.86/h");
    expect(text).toContain("up 42 min");
    expect(text).toContain("about $0.60 so far");
    expect(text).toContain("stops in 18 min unless used");
    expect(text).toContain("Stop Pod");
    expect(await violations()).toEqual([]);
    live.status = status;
  });

  it("Settings says where the key comes from", async () => {
    serve(listing("env"));
    const { target } = render(Settings, { onclose: () => {} });
    await settle();
    expect(target.textContent).toContain("From RUNPOD_API_KEY.");
    expect(target.textContent).not.toContain("Add…");
  });
});

describe("Sessions (025)", () => {
  const rec = (id: number, row: string, over: Record<string, unknown> = {}) => ({
    id, session: "s1", row, client: "claude-cli", ended_ms: id * 1000, attention: false, excerpt: false,
    api: "messages", prompt_tokens: 40000 + id, cached: 39800 + id, processed: 200, generated: 120,
    ttft_ms: 300 + id, decode_tps: 41.8, stop: "end", cause: null, divergence: null, message: null, unreused: 0,
    ...over,
  });
  const body = {
    kept: 2000, dropped: 0, remote: false,
    sessions: [{
      id: "s1", client: "claude-cli", label: "Claude Code", first_ms: 1000, last_ms: 5000, requests: 5,
      prompt_tokens: 200015, cached_tokens: 180000, attention: 1,
      rows: [{ id: "main", kind: "main", requests: 3 }, { id: "sub1", kind: "subagent", requests: 1 }, { id: "side", kind: "side", requests: 1 }],
    }],
    requests: [
      rec(1, "main"), rec(2, "side", { prompt_tokens: 900, cached: 0, cause: "new" }), rec(3, "sub1"),
      rec(4, "main", { cached: 12000, cause: "diverged", message: { index: 6, role: "tool" }, attention: true, excerpt: true }),
      rec(5, "main"),
    ],
  };
  const excerpt = { id: 4, message: { index: 6, role: "tool" }, context: "build ok in 1", before: "2.4s and the tests pass", after: "1.9s and the tests pass" };
  const serve = (sessions: unknown) =>
    vi.stubGlobal("fetch", async (url: string) => {
      const u = String(url);
      const value = u.startsWith("/mrun/sessions") ? sessions : u.includes("/excerpt") ? excerpt : [];
      return new Response(JSON.stringify(value), { status: 200, headers: { "content-type": "application/json" } });
    });

  it("draws the session's rows and summary, and the keys move the selection", async () => {
    live.status = status;
    serve(body);
    const { target } = render(Sessions, {});
    await settle(12);
    const text = target.textContent ?? "";
    expect(text).toContain("5 requests · 90 % of prompt tokens reused · 1 worth fixing");
    expect([...target.querySelectorAll(".labels span")].map((t) => t.textContent)).toEqual(["Main", "Subagent 1", "Side requests"]);
    const sky = target.querySelector<HTMLElement>("[role=listbox]")!;
    expect(target.querySelectorAll("[role=option]").length).toBe(5);
    const key = (k: string, alt = false) => {
      sky.dispatchEvent(new KeyboardEvent("keydown", { key: k, altKey: alt, bubbles: true }));
      flushSync();
    };
    key("ArrowRight", true);
    expect(sky.getAttribute("aria-activedescendant")).toBe("col-4");
    expect(target.querySelector("#col-4")?.getAttribute("aria-label")).toContain("Worth fixing.");
    await settle(12);
    // The inspector: the cause, the change marked, the hint.
    const inspector = target.querySelector("aside")!;
    expect(inspector.textContent).toContain("Client changed message 7 (tool)");
    expect(inspector.querySelector("del")?.textContent).toBe("2.4");
    expect(inspector.querySelector("ins")?.textContent).toBe("1.9");
    expect(inspector.textContent).toContain("tool result");
    key("ArrowLeft");
    expect(sky.getAttribute("aria-activedescendant")).toBe("col-1");
    key("ArrowDown");
    expect(sky.getAttribute("aria-activedescendant")).toBe("col-3");
    key("Escape");
    expect(target.querySelector("aside")).toBeNull();
    expect(await violations()).toEqual([]);
  });

  it("says when there is nothing to show, and that remote mode is not covered", async () => {
    serve({ ...body, sessions: [], requests: [] });
    let { target } = render(Sessions, {});
    await settle(12);
    expect(target.textContent).toContain("No requests yet.");
    serve({ ...body, sessions: [], requests: [], remote: true });
    ({ target } = render(Sessions, {}));
    await settle(12);
    expect(target.textContent).toContain("Session replay covers models on this Mac.");
  });

  it("opens a request Now points at", async () => {
    serve(body);
    let done = false;
    const { target } = render(Sessions, { focus: 3, onfocused: () => (done = true) });
    await settle(12);
    expect(done).toBe(true);
    expect(target.querySelector("[role=listbox]")?.getAttribute("aria-activedescendant")).toBe("col-3");
    expect(target.querySelector("aside")?.textContent).toContain("Request 3");
  });
});

describe("Pool (026)", () => {
  const me = { mac_id: "ben0000000000000", name: "Ben's MacBook Pro", chip: "Apple M4 Max", memory_bytes: 48 * 1024 ** 3 };
  const member = { mac_id: "anna000000000000", name: "Anna's MacBook Pro", chip: "Apple M4 Pro", memory_bytes: 48 * 1024 ** 3, power: "battery", address: "10.0.0.5:8485", state: "serving" };
  const serve = (view: unknown) =>
    vi.stubGlobal("fetch", async (url: string) => {
      const value = String(url).startsWith("/mrun/pool") ? view : [];
      return new Response(JSON.stringify(value), { status: 200, headers: { "content-type": "application/json" } });
    });

  it("asks a joining Mac to compare the code, saying what lending means", async () => {
    serve({ this: me, pool: null, joining: { pool: "Ben's pool", host: "Ben's MacBook Pro", code: "482913" }, nearby: [] });
    const { target } = render(Pool, { onError: () => {} });
    await settle(12);
    const sheet = document.querySelector("dialog")!;
    expect(sheet.textContent).toContain("Join Ben's pool?");
    expect(sheet.querySelector("#join-code")?.getAttribute("aria-label")).toBe("Code 4 8 2 9 1 3");
    expect(sheet.textContent).toContain("Your prompts are read on Ben's MacBook Pro");
    expect(target).toBeTruthy();
    expect(await violations()).toEqual([]);
  });

  it("tells a joining Mac when the pool does not encrypt its model traffic; Start offers the choice", async () => {
    serve({ this: me, pool: null, joining: { pool: "Ben's pool", host: "Ben's MacBook Pro", code: "482913", unencrypted: true }, nearby: [] });
    render(Pool, { onError: () => {} });
    await settle(12);
    const sheet = document.querySelector("dialog")!;
    expect(sheet.textContent).toContain("Ben's pool does not encrypt those numbers between the Macs; prompts and replies stay encrypted.");
    document.body.innerHTML = "";
    serve({ this: me, pool: null, joining: null, nearby: [] });
    const { target } = render(Pool, { onError: () => {} });
    await settle(12);
    const box = target.querySelector<HTMLInputElement>(".encrypt input")!;
    expect(box.checked).toBe(true);
    box.click();
    flushSync();
    expect(target.querySelector(".encrypt")?.textContent).toContain("Prompts and replies stay encrypted, and members are told.");
    expect(await violations()).toEqual([]);
  });

  it("shows the host the Mac waiting with the same code, and the ring of members", async () => {
    serve({
      this: me, joining: null,
      pool: { role: "host", name: "Ben's pool", model: null, degraded: null, address: null, plan: null,
        members: [member],
        waiting: [{ mac_id: "dana000000000000", name: "Dana's MacBook Air", chip: "Apple M3", memory_bytes: 24 * 1024 ** 3, power: "adapter", code: "105577", waiting_s: 3 }] },
    });
    render(Pool, { onError: () => {} });
    await settle(12);
    const sheet = document.querySelector("dialog")!;
    expect(sheet.textContent).toContain("Dana's MacBook Air wants to join");
    expect(sheet.querySelector("#join-code")?.textContent).toBe("105577");
    const tiles = [...document.querySelectorAll(".tile")].map((t) => t.getAttribute("aria-label"));
    expect(tiles[1]).toContain("Anna's MacBook Pro, Apple M4 Pro");
    expect(tiles[1]).toContain("on battery");
    expect(await violations()).toEqual([]);
  });

  it("shows an id beside every name, so two Macs or pools of one name differ", async () => {
    const twin = { ...member, mac_id: "feed000000000000" };
    serve({
      this: me, joining: null,
      pool: { role: "host", name: "Ben's pool", model: null, degraded: null, address: null, plan: null, members: [member, twin], waiting: [] },
    });
    render(Pool, { onError: () => {} });
    await settle(12);
    const rows = [...document.querySelectorAll(".members li")].map((li) => li.textContent);
    expect(rows[0]).toContain("ben00000");
    expect(rows[1]).toContain("anna0000");
    expect(rows[2]).toContain("feed0000");
    expect(await violations()).toEqual([]);
    document.body.innerHTML = "";

    const near = { name: "Ben's pool", host: "Ben's MacBook Pro", members: 1, model: null, addresses: ["10.0.0.2:8485"] };
    serve({ this: me, pool: null, joining: null, nearby: [{ ...near, host_id: "aaaa000000000000" }, { ...near, host_id: "bbbb000000000000" }] });
    render(Pool, { onError: () => {} });
    await settle(12);
    const pools = [...document.querySelectorAll(".nearby li")].map((li) => li.textContent);
    expect(pools[0]).toContain("aaaa0000");
    expect(pools[1]).toContain("bbbb0000");
  });

  it("waits for a lost Mac with one way forward: the largest model that fits the rest", async () => {
    serve({
      this: me, joining: null,
      pool: { role: "host", name: "Ben's pool", model: "qwen3-235b", degraded: "Anna's MacBook Pro stopped answering", address: null,
        recovery: { wait: "Anna's MacBook Pro", smaller: "qwen3.6" }, replanning: false, plan: null,
        members: [{ ...member, state: "lost" }], waiting: [] },
    });
    render(Pool, { onError: () => {} });
    await settle(12);
    const banner = document.querySelector("[role=alert]")!;
    expect(banner.textContent).toContain("Anna's MacBook Pro stopped answering.");
    expect(banner.textContent).toContain("serves again when Anna's Mac is back");
    const buttons = [...banner.querySelectorAll("button")];
    expect(buttons.map((b) => b.textContent?.trim())).toEqual(["Run qwen3.6 instead"]);
    expect(buttons[0]!.classList.contains("primary")).toBe(true);
    expect(document.querySelector(".tile.lost")?.textContent).toContain("Stopped answering");
    expect(await violations()).toEqual([]);
  });

  it("offers Re-plan for a Mac that is back, and Rejoin to a member out of its pool", async () => {
    const stages = [{ mac_id: me.mac_id, name: me.name, first: 0, end: 94 }];
    serve({
      this: me, joining: null,
      pool: { role: "host", name: "Ben's pool", model: "qwen3-235b", degraded: null, address: null, replanning: false,
        plan: { stages }, members: [{ ...member, state: "joined" }], waiting: [] },
    });
    render(Pool, { onError: () => {} });
    await settle(12);
    const back = document.querySelector(".banner.calm")!;
    expect(back.textContent).toContain("Anna's MacBook Pro is back.");
    expect(back.querySelector("button")?.textContent?.trim()).toBe("Re-plan");
    document.body.innerHTML = "";

    serve({ this: { ...me, name: "Anna's MacBook Pro" }, pool: null, joining: null, nearby: [], rejoin: { host: "Ben's MacBook Pro", mac_id: me.mac_id } });
    render(Pool, { onError: () => {} });
    await settle(12);
    const rejoin = document.querySelector(".banner.calm")!;
    expect(rejoin.textContent).toContain("This Mac was in Ben's pool.");
    expect(rejoin.querySelector("button")?.textContent?.trim()).toBe("Rejoin");
  });

  it("Models marks what the pool holds and a part; Now shows the pool compactly", async () => {
    const pooled = {
      this: me, joining: null,
      pool: { role: "host", name: "Ben's pool", model: null, degraded: null, address: null, plan: null, members: [member], waiting: [] },
    };
    serve(pooled);
    live.models = [
      { name: "big", alias: null, repo: "org/big", revision: "a", size: 60e9, pulled: true, fit: "wont_fit", verdict: "Does not fit the budget of 36.0 GB.", max_context: 0, recommended: false, preview: false, serving: false },
      { name: "huge", alias: null, repo: "org/huge", revision: "a", size: 30e9, pulled: true, fit: "wont_fit", verdict: "", max_context: 0, recommended: false, preview: false, serving: false, part: [24, 48] },
    ];
    let toPool = false;
    const { target } = render(Models, { onError: () => {}, onpool: () => (toPool = true) });
    await settle(12);
    const text = target.textContent ?? "";
    expect(text).toContain("Fits the pool · 2 Macs");
    expect(text).toContain("Layers 25–48 · for pools");
    const plan = [...target.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Plan on the Pool")!;
    plan.click();
    expect(toPool).toBe(true);
    document.body.innerHTML = "";

    live.status = { ...status, pool: { ...pooled.pool, role: "host", queue: { running: null, waiting: [{ member: member.mac_id, waiting: 2 }] } } as Status["pool"] };
    const now = render(Now, { onAction: () => {} });
    flushSync();
    const card = now.target.querySelector("[aria-label=Pool]")!;
    expect(card.textContent).toContain("Ben's pool on 2 Macs · you host");
    expect(card.textContent).toContain("2 waiting in turns");
    live.status = status;
  });

  it("a plan that does not fit says why and cannot start", async () => {
    const plan = { model: "qwen3-235b", fits: false, context_tokens: 0, speed: { low: 0, high: 0 }, pace: null, numerics_match: true,
      refusal: "qwen3-235b does not fit: Ben's MacBook Pro needs 12.0 GB more",
      stages: [
        { mac_id: me.mac_id, name: me.name, first: 0, end: 50, weights_bytes: 60e9, state_bytes: 1e9, scratch_bytes: 1e9, budget: 40e9, fits: false, short_bytes: 12e9, ms_per_token: 30 },
        { mac_id: member.mac_id, name: member.name, first: 50, end: 94, weights_bytes: 30e9, state_bytes: 1e9, scratch_bytes: 1e9, budget: 40e9, fits: true, short_bytes: 0, ms_per_token: 20 },
      ] };
    render(PlanSheet, { plan, members: [member], hostName: me.name, onstart: () => {}, onclose: () => {} });
    flushSync();
    const sheet = document.querySelector("dialog")!;
    expect(sheet.textContent).toContain("needs 12.0 GB more");
    expect([...sheet.querySelectorAll("button")].find((b) => b.textContent?.trim() === "Start")?.hasAttribute("disabled")).toBe(true);
    expect(sheet.textContent).toContain("layers 51–94");
  });
});
