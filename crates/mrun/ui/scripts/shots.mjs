// `npm run shots`: every place, light and dark, against fixed stub data, written to
// shots/. No model, no server, no network beyond loopback: the built page is served with stub
// host routes, and a locally installed Chrome renders it (puppeteer-core never downloads one).

import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { createServer } from "node:http";
import { execFileSync } from "node:child_process";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";
import * as data from "./fixtures.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const dist = join(root, "dist");
const out = join(root, "shots");
const token = "0".repeat(64);

function chrome() {
  const candidates = [
    process.env.CHROME,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
  ];
  for (const name of ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]) {
    try {
      candidates.push(execFileSync("which", [name]).toString().trim());
    } catch {
      /* not installed */
    }
  }
  const found = candidates.find((c) => c && existsSync(c));
  if (!found) throw new Error("No Chrome or Chromium found; set CHROME to its path.");
  return found;
}

const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml" };

function json(res, body) {
  res.writeHead(200, { "content-type": "application/json" });
  res.end(JSON.stringify(body));
}

// The second half of the run shows a rented GPU serving.
let remote = false;
// Session replay: the 140-request session, none, or 2,000 requests (timing).
let replay = "session";
// Whether the served model reads images.
let sees = true;
// Mac pool: which pool state the stub serves.
let poolMode = "empty";

const server = createServer(async (req, res) => {
  const url = new URL(req.url, "http://127.0.0.1");
  const path = url.pathname;
  if (path === "/app/state") return json(res, data.appState);
  if (path === "/mrun/status") {
    if (remote) return json(res, data.podStatus);
    // The pool serving: Now shows it compactly.
    if (poolMode === "serving") return json(res, { ...data.status, pool: { ...data.poolView("serving").pool, queue: { running: null, waiting: [{ member: "5e90d3b7a1c2486f", waiting: 1 }] } } });
    return json(res, data.status);
  }
  if (path === "/mrun/sessions") {
    const all = replay === "none" ? { kept: 2000, dropped: 0, remote: false, now_ms: 0, sessions: [], requests: [] } : data.sessions(replay === "big" ? 1940 : 140);
    const since = Number(url.searchParams.get("since") ?? -1);
    return json(res, { ...all, requests: all.requests.filter((r) => r.id > since) });
  }
  if (path.endsWith("/excerpt")) return json(res, data.excerpt);
  if (path === "/mrun/pool") return json(res, data.poolView(poolMode));
  if (path === "/mrun/pool/plan") return json(res, data.poolPlan);
  if (path === "/app/cloud") return json(res, data.cloud);
  if (path === "/app/actions" && req.method === "POST") return json(res, { job: data.cloudJob });
  if (path.startsWith("/app/jobs/")) return json(res, data.cloudJob);
  if (path === "/app/command") return json(res, { argv: [], text: "" });
  if (path === "/health") return json(res, { status: "ok" });
  if (path === "/app/models") return json(res, data.models);
  if (path === "/app/launch-check/codex") return json(res, {
    schema_version: 1, client: "codex", port: 8484, state: "ready", destination: "local",
    model: "qwen3.6", required_tokens: 32768, context_tokens: 65536, provenance: "observed",
    reason: "compatible", action: "Launch for one session."
  });
  if (path === "/app/agents") return json(res, data.agents);
  if (path === "/app/chats") return json(res, []);
  if (path === "/app/config") return json(res, data.configView);
  if (path.startsWith("/v1/models/")) return json(res, sees ? data.modelInfo : { ...data.modelInfo, input_modalities: ["text"] });
  if (path === "/app/plan") return json(res, data.plan);
  if (path === "/app/apps") return json(res, data.apps);
  if (path === "/app/mcp") return json(res, data.mcpList);
  if (path === "/app/mcp/call") {
    let body = "";
    for await (const chunk of req) body += chunk;
    return json(res, JSON.parse(body).server === "browser" ? data.screenshot : data.testRun);
  }
  if (path === "/v1/messages/count_tokens") {
    let body = "";
    for await (const chunk of req) body += chunk;
    const counted = JSON.parse(body);
    return json(res, { input_tokens: Math.ceil(JSON.stringify([counted.messages, counted.tools ?? []]).length / 3.6) });
  }
  if (path === "/v1/messages") {
    let body = "";
    for await (const chunk of req) body += chunk;
    const last = JSON.parse(body).messages.at(-1)?.content ?? "";
    res.writeHead(200, { "content-type": "text/event-stream" });
    const frames = typeof last === "string" && last.includes("tests") ? data.toolUse() : typeof last === "string" && last.includes("page look") ? data.screenshotUse() : last.includes("think") ? data.thinking() : data.reply();
    // Paced like a real stream, so times and rates read as they would.
    for (const f of frames) {
      res.write(f);
      await new Promise((r) => setTimeout(r, 24));
    }
    if (!last.includes("think")) res.end();
    return;
  }
  if (path.startsWith("/app/")) return json(res, {});
  const file = normalize(join(dist, path === "/" ? "index.html" : path));
  if (!file.startsWith(dist) || !existsSync(file)) {
    res.writeHead(404);
    return res.end();
  }
  res.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" });
  res.end(readFileSync(file));
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const base = `http://127.0.0.1:${server.address().port}`;
mkdirSync(out, { recursive: true });

const browser = await puppeteer.launch({
  executablePath: chrome(),
  headless: true,
  pipe: true,
  protocolTimeout: 30_000,
  args: ["--no-proxy-server"],
});
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
const written = [];
try {
  if (process.argv.includes("--composer")) {
    const { composer } = await import("./composer.mjs");
    await composer(browser, base, token, root);
  } else if (process.argv.includes("--decisions")) {
    const { decisions } = await import("./decisions.mjs");
    await decisions(browser, base, token, root);
  } else if (process.argv.includes("--recovery")) {
    const { simulate } = await import("./recovery.mjs");
    await simulate(browser, base, token, root);
  } else for (const scheme of ["light", "dark"]) {
    const page = await browser.newPage();
    // The pictures show a Mac, whatever machine takes them.
    await page.evaluateOnNewDocument(() => Object.defineProperty(navigator, "platform", { value: "MacIntel" }));
    await page.setViewport({ width: 1100, height: 720, deviceScaleFactor: 2 });
    await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: scheme }]);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(`${base}/#t=${token}`, { waitUntil: "networkidle0" });
    const shot = async (name) => {
      await pause(400);
      const file = join(out, `${scheme}-${name}.png`);
      await page.screenshot({ path: file });
      written.push(file);
    };
    const go = (title) =>
      page.evaluate((t) => [...document.querySelectorAll("nav[aria-label=Places] button")].find((b) => b.textContent.trim().startsWith(t))?.click(), title);
    const ask = async (text) => {
      await page.type("textarea[aria-label=Message]", text);
      await page.keyboard.press("Enter");
    };

    // The DOM-only tests cannot judge contrast. Audit the rendered launch path too.
    await page.addScriptTag({ path: join(root, "node_modules/axe-core/axe.min.js") });
    const audit = async (selector) => {
      const failures = await page.evaluate(async (selector) => {
        const report = await window.axe.run(document.querySelector(selector), {
          runOnly: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"],
        });
        return report.violations.flatMap((v) => v.nodes.map((n) => `${v.id} ${n.target}: ${n.failureSummary}`));
      }, selector);
      errors.push(...failures);
    };
    await shot("1-now");
    await page.click(".recent summary");
    await page.evaluate(() => document.querySelector(".recent details")?.scrollIntoView({ block: "center" }));
    await shot("1b-timing");
    await audit(".now");
    const attach = join(mkdtempSync(join(tmpdir(), "mrun-shots-")), "parser.rs");
    writeFileSync(attach, data.sourceFile);
    await go("Chat");
    await ask("Write a haiku about caches, then explain it.");
    await page.waitForSelector(".assistant .stats", { timeout: 15000 });
    await page.hover(".assistant");
    await shot("2-chat");
    await ask("Now think about why the prefix matters");
    await pause(1500);
    await shot("3-chat-thinking");
    await page.click("button[aria-label='Stop (Esc)']");
    // Tools: the picker, then a call waiting for Allow.
    await page.keyboard.down("Meta");
    await page.keyboard.press("n");
    await page.keyboard.up("Meta");
    await page.click("button[aria-label^=Tools]");
    await page.waitForSelector("[aria-label='Tools for this chat'] input[role=switch]", { timeout: 5000 });
    await page.click("[aria-label='Tools for this chat'] input[role=switch]");
    await shot("4b-chat-tools");
    await page.keyboard.press("Escape");
    await ask("Why do the parser tests fail?");
    await page.waitForSelector(".card.asking", { timeout: 10000 });
    await shot("4c-chat-tool-call");
    await page.keyboard.press("Enter");
    await page.waitForSelector(".card.failed", { timeout: 10000 });
    const replied = () => page.waitForFunction(() => document.querySelectorAll(".assistant .stats").length === 2, { timeout: 15000 });
    const fresh = async () => {
      await page.keyboard.down("Meta");
      await page.keyboard.press("n");
      await page.keyboard.up("Meta");
    };
    // A screenshot a tool returns: on its card, then large with the result's text, then for a
    // model that reads no images.
    const screenshot = async (name) => {
      await fresh();
      await page.click("button[aria-label^=Tools]");
      await page.waitForSelector("[aria-label='Tools for this chat'] input[role=switch]", { timeout: 5000 });
      await page.evaluate(() => document.querySelectorAll("[aria-label='Tools for this chat'] input[role=switch]")[2].click());
      await page.keyboard.press("Escape");
      await ask("How does the page look?");
      await page.waitForSelector(".card.asking", { timeout: 10000 });
      await page.keyboard.press("Enter");
      await page.waitForSelector(".card.done .images img", { timeout: 10000 });
      await replied();
      await page.evaluate(() => document.querySelector(".card")?.scrollIntoView({ block: "start" }));
      await audit(".card");
      await shot(name);
    };
    await replied();
    await screenshot("4d-chat-tool-image");
    await page.click(".card .line");
    await page.evaluate(() => document.querySelector(".card")?.scrollIntoView({ block: "start" }));
    await shot("4e-chat-tool-image-open");
    for (sees of [false, true]) {
      await page.reload({ waitUntil: "networkidle0" });
      await page.addScriptTag({ path: join(root, "node_modules/axe-core/axe.min.js") });
      await go("Chat");
      if (!sees) await screenshot("4f-chat-tool-image-unread");
    }
    await (await page.$("input[type=file][multiple]")).uploadFile(attach);
    await page.waitForSelector(".attachments .chip", { timeout: 5000 });
    await page.type("textarea[aria-label=Message]", "Why does this panic on empty input?");
    await shot("4-chat-file");
    await go("Models");
    await shot("5-models");
    await page.type("input[aria-label='Model to add']", "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit");
    await page.keyboard.press("Enter");
    await page.waitForSelector(".plan", { timeout: 5000 });
    await page.evaluate(() => document.querySelector(".add")?.scrollIntoView({ block: "end" }));
    await shot("6-models-add");
    await page.evaluate(() => document.querySelector(".cloud")?.scrollIntoView({ block: "start" }));
    await shot("6b-models-cloud");
    await page.evaluate(() => [...document.querySelectorAll(".cloud button")].find((b) => b.textContent.trim() === "Run…")?.click());
    await page.waitForSelector(".gpus", { timeout: 5000 });
    await shot("6c-cloud-sheet");
    await page.evaluate(() => document.querySelector(".sheet .footer .primary")?.click());
    await page.waitForSelector(".stepper", { timeout: 5000 });
    await shot("6d-cloud-starting");
    await page.evaluate(() => [...document.querySelectorAll(".sheet button")].find((b) => b.textContent.trim() === "Hide")?.click());
    await go("Agents");
    await shot("7-agents");
    await page.focus('button[aria-label="Check launch for Codex"]');
    await page.keyboard.press("Enter");
    await page.waitForSelector(".verdict .ready", { timeout: 5000 });
    await shot("7b-check");
    await audit(".agents");
    await page.click(".verdict .plain");
    await page.evaluate(() => document.querySelector(".code")?.scrollIntoView({ block: "start" }));
    await shot("8-agents-code");
    await page.keyboard.down("Meta");
    await page.keyboard.press(",");
    await page.keyboard.up("Meta");
    await shot("9-settings");
    await page.evaluate(() => [...document.querySelectorAll("[role=tab]")].find((t) => t.textContent?.includes("Server"))?.click());
    await shot("9-settings-server");
    await page.evaluate(() => [...document.querySelectorAll("[role=tab]")].find((t) => t.textContent?.includes("Tools"))?.click());
    await shot("9-settings-tools");
    await page.keyboard.press("Escape");
    await page.keyboard.down("Meta");
    await page.keyboard.press("k");
    await page.keyboard.up("Meta");
    await shot("10-palette");
    await page.keyboard.press("Escape");
    await page.evaluate(() => document.querySelector("button[aria-label='Close settings']")?.click());
    await go("Sessions");
    await page.waitForSelector("[role=option]", { timeout: 5000 });
    await shot("13-sessions-follow");
    await page.evaluate(() => {
      const option = [...document.querySelectorAll("[role=option]")].find((o) => o.getAttribute("aria-label")?.includes("Worth fixing"));
      option?.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      option?.scrollIntoView({ inline: "center", block: "nearest" });
    });
    await page.waitForSelector("aside ins", { timeout: 5000 });
    await shot("14-sessions");
    replay = "none";
    await go("Now");
    await go("Sessions");
    await pause(1200);
    await shot("15-sessions-empty");
    if (scheme === "light") {
      // 2,000 requests render and scroll without stutter.
      replay = "big";
      await go("Now");
      const started = Date.now();
      await go("Sessions");
      await page.waitForFunction(() => document.querySelectorAll("[role=option]").length >= 2000, { timeout: 10000 });
      const shown = Date.now() - started;
      const frames = await page.evaluate(async () => {
        const sky = document.querySelector(".skyline");
        const times = [];
        let last = performance.now();
        for (let i = 0; i < 60; i++) {
          sky.scrollLeft = (sky.scrollWidth * i) / 60;
          await new Promise((r) => requestAnimationFrame(r));
          const now = performance.now();
          times.push(now - last);
          last = now;
        }
        return times.sort((a, b) => a - b)[Math.floor(times.length * 0.95)];
      });
      console.log(`2,000 requests: shown in ${shown} ms, 95th percentile frame while scrolling ${frames.toFixed(1)} ms`);
    }
    replay = "session";
    // Mac pool.
    poolMode = "empty";
    await go("Pool");
    await pause(1200);
    await shot("16-pool-empty");
    poolMode = "join";
    await pause(1800);
    await shot("17-pool-join");
    await page.keyboard.press("Escape");
    poolMode = "open";
    await pause(1700);
    await page.select("select[aria-label=Model]", "qwen3.6");
    await page.evaluate(() => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === "Plan")?.click());
    await page.waitForSelector("[aria-labelledby=plan-title]", { timeout: 5000 });
    await shot("18-pool-plan");
    await page.keyboard.press("Escape");
    poolMode = "serving";
    await pause(1700);
    await shot("19-pool-serving");
    await go("Now");
    await pause(1500);
    await shot("21-now-pool");
    await go("Pool");
    poolMode = "lost";
    await pause(1700);
    await shot("20-pool-lost");
    poolMode = "empty";
    remote = true;
    await go("Now");
    await pause(1500);
    await shot("11-now-pod");
    await page.keyboard.down("Meta");
    await page.keyboard.press(",");
    await page.keyboard.up("Meta");
    await shot("12-settings-key");
    await page.keyboard.press("Escape");
    remote = false;
    if (errors.length) throw new Error(`page errors (${scheme}): ${errors.join("; ")}`);
    await page.close();
  }
} finally {
  await browser.close();
  server.close();
}
if (written.length) console.log(`${written.length} screenshots in ${out}`);
