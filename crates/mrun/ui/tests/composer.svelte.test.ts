import { asking } from "../src/lib/ask.svelte";
import { flushSync } from "svelte";
import { afterEach, describe, expect, it, vi } from "vitest";
import Chat from "../src/places/Chat.svelte";
import { live } from "../src/lib/live.svelte";
import { readSkill } from "../src/lib/skill";
import { render, settle } from "./dom";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});
function defer<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((r) => (resolve = r));
  return { resolve, promise };
}
const skill = (body: string) => new File([body], "SKILL.md");
const valid =
  "---\nname: build-review\ndescription: |\n  Verify the build\nallowed-tools: shell\n---\nCheck tests. <img src=x>";
const fit = (prompt = 8191) =>
  new Response(
    JSON.stringify({
      prompt,
      capacity: 8192,
      requested: 8192,
      available: Math.max(8192 - prompt, 0),
      effective: Math.max(8192 - prompt, 0),
      remove: Math.max(prompt - 8191, 0),
    }),
  );
const started = () =>
  new Response(
    'event: message_start\ndata: {"type":"message_start"}\n\nevent: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
  );
function setup(answer: (url: string) => Promise<Response> | Response = () => fit()) {
  live.app = { prefs: { keep_chats: false }, server: { port: 8484, running: true } } as any;
  live.status = { model: { id: "local" }, generation: "123", requests: [] } as any;
  live.reachable = true;
  const calls: { url: string; body: any }[] = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    if (!init?.body) return new Response('{"thinking":true}');
    calls.push({ url, body: JSON.parse(String(init.body)) });
    return answer(url);
  });
  const { target } = render(Chat, { active: true });
  const field = target.querySelector<HTMLTextAreaElement>("textarea[aria-label=Message]")!;
  function type(text: string) {
    field.value = text;
    field.dispatchEvent(new Event("input", { bubbles: true }));
    flushSync();
  }
  function click(name: string) {
    const b = [...target.querySelectorAll("button")].find(
      (b) => b.textContent?.trim() === name || b.getAttribute("aria-label")?.startsWith(name),
    )!;
    b.click();
    flushSync();
  }
  function drop(...files: File[]) {
    target
      .querySelector(".conversation")!
      .dispatchEvent(Object.assign(new Event("drop", { bubbles: true }), { dataTransfer: { files, types: ["Files"] } }));
    flushSync();
  }
  return { calls, target, field, click, type, drop };
}

describe("review and delivery", () => {
  it("uses the same skill and thinking body for fit and Send without tool grants", async () => {
    const { target, calls, click, type } = setup((url) => (url.includes("fit") ? fit() : started()));
    await settle(10);
    const input = target.querySelector<HTMLInputElement>("[aria-label='Skill instructions']")!;
    Object.defineProperty(input, "files", { value: [skill(valid)] });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await vi.waitFor(() => expect(target.querySelector("dialog pre")?.textContent).toContain("Check tests."));
    expect(target.querySelector("dialog img")).toBeNull();
    expect(target.querySelector("dialog")?.textContent).toContain("kept with this conversation");
    expect(target.querySelector("dialog")?.textContent).toContain("Enabled tools still apply");
    type("Review");
    expect(calls).toHaveLength(0);
    click("Check fit");
    click("Check fit");
    await settle(10);
    expect(target.textContent).toContain("Reply limited to 1 token");
    click("Send");
    await settle(20);
    expect(calls.map((c) => c.url)).toEqual(["/mrun/prompt-fit", "/v1/messages"]);
    expect(calls[0]!.body).toEqual(calls[1]!.body);
    expect(calls[0]!.body.thinking.type).toBe("enabled");
    expect(JSON.stringify(calls[0])).not.toContain("shell");
    expect(calls[0]!.body.messages[0].content).toContain("Check tests.");
  });
  it("keeps a skill in message order when a neighboring file is removed", async () => {
    const { target, calls, click, drop, type } = setup();
    drop(new File(["before"], "first.txt"));
    const input = target.querySelector<HTMLInputElement>("[aria-label='Skill instructions']")!;
    Object.defineProperty(input, "files", { value: [skill(valid)] });
    input.dispatchEvent(new Event("change", { bubbles: true }));
    drop(new File(["after"], "last.txt"));
    await vi.waitFor(() => expect(target.querySelectorAll(".attachments .chip")).toHaveLength(2));
    await vi.waitFor(() => expect(target.querySelector(".skill .open")).toBeTruthy());
    type("Review");
    click("Remove last.txt");
    expect(calls).toHaveLength(0);
    click("Check fit");
    await settle(10);
    const sent = calls[0]!.body.messages[0].content;
    expect(sent).toContain("first.txt");
    expect(sent).not.toContain("last.txt");
    expect(sent.split("Check tests.")).toHaveLength(2);
    expect(sent.indexOf("first.txt")).toBeLessThan(sent.indexOf("Check tests."));
    click("Remove Skill");
    expect(target.querySelector("dialog")).toBeNull();
    expect(target.querySelector(".attachments .chip")?.textContent).toContain("first.txt");
    expect(target.textContent).not.toContain("Reply limited");
  });
  it("coalesces review and repairs overflow without automatic transfers", async () => {
    const { calls, click, type, target, drop } = setup(() => fit(8193));
    for (let i = 0; i < 100; i++) type("draft" + i);
    drop(...Array.from({ length: 5 }, () => new File(["abc"], "a.txt")));
    await settle(15);
    expect(calls).toHaveLength(0);
    click("Check fit");
    click("Check fit");
    await settle(15);
    expect(target.textContent).toContain("Remove 2 tokens");
    click("Send");
    expect(calls).toHaveLength(1);
    click("Remove a.txt");
    expect(target.textContent).not.toContain("Remove 2 tokens");
    expect(target.querySelectorAll(".chip")).toHaveLength(4);
    expect(calls).toHaveLength(1);
  });
  for (const change of ["text", "file", "chat", "model", "generation", "pool", "remote", "identity"])
    it("ignores stale " + change, async () => {
      const delayed = defer<Response>();
      const { type, click, target, drop, calls } = setup(() => delayed.promise);
      await settle(10);
      type("private");
      click("Check fit");
      if (change === "text") type("changed");
      else if (change === "file") drop(new File(["x"], "x"));
      else if (change === "chat") click("New chat");
      else if (change === "model") live.status!.model!.id = "other";
      else if (change === "identity") live.status!.model!.identity = "replacement";
      else (live.status as any)[change] = change === "generation" ? "124" : true;
      flushSync();
      delayed.resolve(fit(8192));
      await settle(10);
      expect(target.textContent).not.toContain("Remove 1 token");
      expect(calls).toHaveLength(1);
      if (["pool", "remote"].includes(change)) {
        expect(target.textContent).not.toContain("Check fit");
        click("Send");
        expect(calls).toHaveLength(1);
      }
    });
  it("preserves refusal and locks unknown delivery until review", async () => {
    let n = 0;
    const { field, click, type, calls, target } = setup(() =>
      ++n === 1 ? new Response("private", { status: 400 }) : Promise.reject(Error("lost")),
    );
    type("secret");
    click("Send");
    await settle(10);
    expect(field.value).toBe("secret");
    expect(target.textContent).toContain("Message refused");
    await settle(40);
    click("Send");
    await settle(40);
    click("Send");
    expect(target.textContent).toContain("Delivery unknown");
    expect(calls).toHaveLength(2);
    expect(target.querySelector(".user")).toBeNull();
  });
  it("commits an acknowledgement only in the submitted chat", async () => {
    const delayed = defer<Response>();
    const { field, click, type, target } = setup(() => delayed.promise);
    type("only in A");
    click("Send");
    click("New chat");
    type("B");
    delayed.resolve(started());
    await settle(15);
    expect(field.value).toBe("B");
    expect(target.querySelector(".user")).toBeNull();
    expect(target.querySelector("nav")?.textContent).toContain("only in A");
  });
  it("cancels a late read, isolates duplicate names and renders labels as text", async () => {
    const { drop, click, target, calls } = setup();
    const delayed = defer<ArrayBuffer>();
    const file = new File(["data"], "<img onerror=x>");
    vi.spyOn(file, "arrayBuffer").mockReturnValue(delayed.promise);
    drop(file);
    click("Cancel reading <img onerror=x>");
    click("New chat");
    drop(new File(["b"], file.name));
    delayed.resolve(new ArrayBuffer(4));
    await settle(20);
    expect(target.querySelectorAll(".chip")).toHaveLength(1);
    expect(target.querySelector(".chip img")).toBeNull();
    expect(calls).toHaveLength(0);
  });
  it("reserves aggregate bytes before concurrent reads and refuses a ninth draft", async () => {
    const { drop, type, click, target } = setup();
    const file = new File(["a"], "test.png", { type: "image/png" });
    Object.defineProperty(file, "size", { value: 18 * 1024 ** 2 });
    const second = new File(["a"], "b.txt");
    Object.defineProperty(second, "size", { value: 15 * 1024 ** 2 });
    const spy = vi.spyOn(second, "arrayBuffer");
    drop(file, second);
    expect(target.textContent).toContain("Draft limit");
    expect(spy).not.toHaveBeenCalled();
    await settle(10);
    for (let i = 0; i < 8; i++) {
      type("x");
      click("New chat");
    }
    type("overflow");
    expect(target.textContent).toContain("Draft limit");
    expect(target.querySelectorAll(".item")).toHaveLength(9);
  });
  it("requires confirmation for discard and delete and rejects stale confirmation", async () => {
    const { type, click, field, target } = setup();
    type("private");
    click("Discard");
    asking.question!.answer(false);
    await settle();
    click("Delete chat");
    asking.question!.answer(false);
    await settle();
    expect(field.value).toBe("private");
    click("Discard");
    type("newer");
    asking.question!.answer(true);
    await settle();
    expect(field.value).toBe("newer");
    click("Discard");
    asking.question!.answer(true);
    await settle();
    expect(field.value).toBe("");
    expect(target.textContent).not.toContain("Draft");
  });
  it("times out without accepting a late response", async () => {
    const delayed = defer<Response>();
    const { click, type, target } = setup(() => delayed.promise);
    await settle(10);
    type("a");
    click("Check fit");
    await new Promise((r) => setTimeout(r, 2050));
    flushSync();
    expect(target.textContent).toContain("timed out");
    delayed.resolve(fit());
    await settle(10);
    expect(target.textContent).not.toContain("Reply limited");
  });
});

it("refuses invalid skill names, metadata, aliases, sizes and empty bodies", async () => {
  for (const s of [
    "x",
    valid.replace("build-review", "Invalid"),
    valid.replace("description", "none"),
    valid.replace("Check tests. <img src=x>", ""),
    valid.replace("build-review", "a--b"),
    valid.replace("build-review", "a".repeat(65)),
    valid.replace("shell", "*missing"),
    "x".repeat(65537),
  ])
    expect((await readSkill(skill(s))).ok).toBe(false);
});

it("merges delayed saved history without persisting or searching a draft", async () => {
  const listing = defer<Response>();
  const writes: string[] = [];
  live.app = { prefs: { keep_chats: true }, server: { port: 8484, running: true } } as any;
  live.status = { model: { id: "local" }, generation: "42", requests: [] } as any;
  live.reachable = true;
  const saved = {
    id: "0123456789abcdef",
    title: "Saved",
    updated: "2026",
    sampling: {},
    messages: [{ role: "user", text: "previous" }],
  };
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    if (init?.body) writes.push(String(init.body));
    if (url === "/app/chats") return listing.promise;
    if (url === "/v1/messages") return started();
    return new Response(JSON.stringify(url.includes(saved.id) ? saved : {}));
  });
  const { target } = render(Chat, { active: true });
  const field = target.querySelector<HTMLTextAreaElement>("textarea[aria-label=Message]")!;
  field.value = "canary";
  field.dispatchEvent(new Event("input"));
  listing.resolve(new Response(JSON.stringify([saved])));
  await settle(60);
  expect(field.value).toBe("canary");
  const search = target.querySelector<HTMLInputElement>("input[type=search]")!;
  search.value = "canary";
  search.dispatchEvent(new Event("input"));
  flushSync();
  expect(target.querySelectorAll(".item")).toHaveLength(0);
  search.value = "";
  search.dispatchEvent(new Event("input"));
  flushSync();
  target.querySelector<HTMLButtonElement>(".item:not(.current)")!.click();
  flushSync();
  expect(field.value).toBe("");
  field.value = "other";
  field.dispatchEvent(new Event("input"));
  field.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  await settle(80);
  expect(writes.length).toBeGreaterThan(1);
  expect(writes.join("")).not.toContain("canary");
});

it("drops a removed skill read and refuses malformed fit responses without echoing private data", async () => {
  const { target, type, click, calls } = setup(() => new Response('{"prompt":"<img src=secret>"}'));
  const input = target.querySelector<HTMLInputElement>("[aria-label='Skill instructions']")!;
  const file = skill(valid);
  const bytes = await file.arrayBuffer();
  const slow = defer<ArrayBuffer>();
  vi.spyOn(file, "arrayBuffer").mockReturnValue(slow.promise);
  Object.defineProperty(input, "files", { value: [file] });
  input.dispatchEvent(new Event("change", { bubbles: true }));
  flushSync();
  click("Cancel reading SKILL.md");
  slow.resolve(bytes);
  await settle(50);
  expect(target.querySelector("dialog")).toBeNull();
  expect(calls).toHaveLength(0);
  type("canary");
  click("Check fit");
  await settle(40);
  expect(target.textContent).toContain("Fit unavailable");
  expect(target.textContent).not.toContain("secret");
  expect(target.querySelector(".result img")).toBeNull();
});

it("keeps an acknowledged partial reply but never starts an unfinished tool", async () => {
  const events = [
    { type: "message_start" },
    { type: "content_block_delta", delta: { type: "text_delta", text: "partial" } },
    {
      type: "content_block_start",
      index: 0,
      content_block: { type: "tool_use", name: "bad", id: "missing-end", input: {} },
    },
  ];
  const { type, click, field, calls, target } = setup(
    () => new Response(events.map((e) => "data: " + JSON.stringify(e) + "\n\n").join("")),
  );
  type("submit once");
  click("Send");
  await settle(80);
  expect(field.value).toBe("");
  expect(target.querySelectorAll(".user")).toHaveLength(1);
  expect(target.textContent).toContain("ended before completion");
  expect(calls).toHaveLength(1);
});

it("bounds UTF-8 metadata and rejects aliases even with valid YAML anchors",async()=>{
  for (const input of [
    skill(valid.replace("Verify the build","💡".repeat(2100))),
    skill("---\nname: &id read\ndescription: *id\n---\nRun"),
    new File([new Uint8Array([0xff,0xff])],"SKILL.md"),
    new File([valid],"readme.md"),
  ]) expect((await readSkill(input)).ok).toBe(false);
});
