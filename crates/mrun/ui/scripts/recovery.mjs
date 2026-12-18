// Exercise the built UI in fresh browser contexts. Only the fixture changes the
// external condition. Nothing is installed, launched or written to the OS clipboard.
import assert from "node:assert/strict";
import { join } from "node:path";
import { agents } from "./fixtures.mjs";

const scenarios = [
  ["codex", "Codex", "missing", 1100],
  ["opencode", "OpenCode", "missing", 760],
  ["claude-code", "Claude Code", "short", 1100],
  ["codex", "Codex", "short", 550],
  ["opencode", "OpenCode", "unverified", 760],
];

// Keep the routine smoke test short. Exercise both sides of each responsive
// breakpoint when reviewing layout changes.
const cases = process.env.MRUN_REFLOW === "1"
  ? scenarios.flatMap(([client, title, problem]) =>
      [320, 499, 500, 550, 760, 799, 800, 1100].map(width => [client, title, problem, width]))
  : [...scenarios, ["codex", "Codex", "short", 320]];

async function run(page, base, token, root, scheme, [client, title, problem, width]) {
  const minimum = client === "codex" ? 32768 : 65536;
  const ready = {
    schema_version: 1, client, port: 8484, state: "ready", destination: "local", model: "qwen3.6",
    required_tokens: minimum, context_tokens: minimum, provenance: "observed",
    reason: "compatible", action: "Launch for one session.",
  };
  const unknown = {
    ...ready, destination: "unverified", model: "unknown", context_tokens: null, provenance: "missing",
    state: "unknown", reason: "destination_unverified", action: "Review the port and destination with mrun ps.",
  };
  const initial = {
    missing: { ...unknown, state: "blocked", reason: "client_missing",
      action: client === "codex" ? "npm install -g @openai/codex (or brew install codex)" : "npm install -g opencode-ai (or brew install opencode)" },
    short: { ...ready, state: "blocked", reason: "insufficient_context", context_tokens: minimum - 1,
      action: "Choose a smaller model or increase the context budget." },
    unverified: unknown,
  }[problem];
  let fixed = false;
  let checks = 0;
  const errors = [];
  page.setDefaultTimeout(4000);
  page.on("pageerror", e => errors.push(e.message));
  await page.setViewport({ width, height: 720 });
  await page.emulateMediaFeatures([
    { name: "prefers-color-scheme", value: scheme },
    { name: "prefers-reduced-motion", value: "reduce" },
  ]);
  await page.evaluateOnNewDocument(() => {
    window.copies = [];
    Object.defineProperty(navigator, "clipboard", { value: { writeText: async text => window.copies.push(text) } });
  });
  await page.setRequestInterception(true);
  page.on("request", req => {
    const { origin, pathname } = new URL(req.url());
    const reply = body => req.respond({ contentType: "application/json", body: JSON.stringify(body) });
    if (origin !== base || req.method() !== "GET") {
      errors.push(req.method() + " " + pathname);
      return req.abort();
    }
    if (pathname === "/app/agents") {
      if (checks) errors.push("Agent listing requested during check");
      const installed = problem !== "missing";
      return reply(agents.map(a => a.client === client ? { ...a, installed, version: null, connected: false } : a));
    }
    if (pathname.startsWith("/app/launch-check/")) {
      if (pathname !== "/app/launch-check/" + client) errors.push(pathname);
      checks++;
      return reply(fixed ? ready : initial);
    }
    return req.continue();
  });
  await page.goto(base + "/#t=" + token);
  await page.waitForSelector(".now");
  await page.addScriptTag({ path: join(root, "node_modules/axe-core/axe.min.js") });
  // Navigate by keyboard from the initial focus. Never focus a target by script.
  async function activate(label, reverse = false) {
    for (let i = 0; i < 50; i++) {
      if (await page.evaluate(label => {
        const el = document.activeElement;
        return el.matches("button:focus-visible") && (el.getAttribute("aria-label") || el.innerText.trim()) === label;
      }, label)) return page.keyboard.press("Enter");
      if (reverse) await page.keyboard.down("Shift");
      await page.keyboard.press("Tab");
      if (reverse) await page.keyboard.up("Shift");
    }
    throw Error("Unreachable by Tab: " + label);
  }
  await activate(problem === "short" ? "Agents" : "Check launch in Agents →");
  await page.waitForSelector(".agents .actions");
  assert.equal(checks, 0);
  await activate("Check launch for " + title);
  const command = "mrun launch " + client + " --port 8484";
  for (const result of [initial, ready]) {
    await page.waitForFunction(action => document.querySelector(".verdict [role=status]")?.innerText.includes(action), {}, result.action);
    const status = await page.$(".verdict [role=status]");
    const tree = await page.accessibility.snapshot({ root: status, interestingOnly: false });
    assert.equal(tree?.role, "status");
    const text = JSON.stringify(tree);
    for (const part of [title, "8484", result.destination === "local" ? "This Mac" : "Unverified destination",
      result.reason.replaceAll("_", " "), result.action]) assert.ok(text.includes(part), "Missing accessible text: " + part);
    const numbers = await page.$eval(".verdict [role=status]", el => el.innerText.replace(/[^0-9]/g, ""));
    assert.ok(numbers.includes(String(minimum)));
    if (result.context_tokens !== null) assert.ok(numbers.includes(String(result.context_tokens)));
    assert.ok(await page.$eval(".verdict", el => {
      const box = el.getBoundingClientRect();
      return box.left >= 0 && box.right <= innerWidth && el.scrollWidth <= el.clientWidth + 1;
    }), "Clipped result");
    assert.equal(await page.$eval(".verdict", el => el.innerText.includes("Copy launch")), fixed);
    const issues = await page.evaluate(async () => (await window.axe.run(document.querySelector(".agents"), {
      runOnly: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"],
    })).violations.map(v => [v.id, v.nodes.map(n => n.target)]));
    assert.deepEqual(issues, []);
    const primary = await page.$eval(".verdict", el => el.closest("li").querySelector("button.primary")?.innerText);
    assert.equal(primary, fixed ? "Copy launch" : "Check again");
    if (client === "codex" && problem === "short" && (width === 550 || width === 320) && !fixed) {
      await page.evaluate(() => document.querySelector(".verdict").scrollIntoView({ block: "center" }));
      await page.screenshot({ path: join(root, "shots", scheme + (width === 320 ? "-launch-320.png" : "-launch-narrow.png")) });
    }
    if (!fixed) {
      await activate("Copy as Command");
      assert.deepEqual(await page.evaluate(() => window.copies), [command + " --check"]);
      assert.equal(checks, 1);
      fixed = true;
      await activate("Check again for " + title, true);
    }
  }
  await activate("Copy launch");
  assert.deepEqual(await page.evaluate(() => window.copies), [command + " --check", command]);
  assert.ok(!await page.$eval(".verdict", el => el.closest("li").innerText.includes("Not installed")));
  await page.keyboard.press("Escape");
  await page.waitForFunction(() => !document.querySelector(".verdict"));
  assert.equal(await page.evaluate(() => document.activeElement.getAttribute("aria-label")), "Check launch for " + title);
  assert.equal(checks, 2);
  assert.deepEqual(errors, []);
}

export async function simulate(browser, base, token, root) {
  const failures = [];
  for (const scheme of ["light", "dark"]) for (const scenario of cases) {
    const context = await browser.createBrowserContext();
    const id = [scheme, ...scenario].join(" ");
    try {
      await run(await context.newPage(), base, token, root, scheme, scenario);
      console.log("PASS", id);
    } catch (error) {
      failures.push(id);
      console.error("FAIL", id, error);
    } finally {
      await context.close();
    }
  }
  assert.equal(failures.length, 0, failures.join(", "));
}
