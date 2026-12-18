// Built-window keyboard and privacy regression. Uses the same loopback stub as the screenshots.
import assert from "node:assert/strict";
import { join } from "node:path";
import { status, appState } from "./fixtures.mjs";
export async function composer(browser, base, token, root) {
  for (const width of [320, 550, 1100])
    for (const scheme of ["light", "dark"]) {
      const page = await browser.newPage();
      page.setDefaultTimeout(6000);
      await page.setViewport({ width, height: 800 });
      await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: scheme }]);
      const errors = [];
      let reviews = 0;
      page.on("pageerror", (e) => errors.push(e.message));
      await page.setRequestInterception(true);
      page.on("request", (r) => {
        const u = new URL(r.url());
        const send = (data) => r.respond({ contentType: "application/json", body: JSON.stringify(data) });
        if (u.pathname === "/mrun/status") return send({ ...status, generation: "42" });
        if (u.pathname === "/app/state")
          return send({ ...appState, prefs: { ...appState.prefs, keep_chats: scheme === "light" } });
        if (u.pathname === "/mrun/prompt-fit") {
          reviews++;
          return send({ prompt: 8192, capacity: 8192, available: 0, requested: 8192, effective: 0, remove: 1 });
        }
        if (u.origin !== base || r.method() !== "GET") {
          errors.push(u.pathname);
          return r.abort();
        }
        return r.continue();
      });
      await page.goto(base + "/#t=" + token);
      await page.waitForSelector(".now");
      const activate = async (name) => {
        const found = await page.evaluate((name) => {
          const el = [...document.querySelectorAll("button")].find(
            (b) => b.offsetWidth && (b.textContent.trim() === name || b.getAttribute("aria-label")?.startsWith(name)),
          );
          el?.focus();
          return !!el;
        }, name);
        assert.ok(found, name);
        await page.keyboard.press("Enter");
      };
      await activate("Chat");
      const field = "textarea[aria-label=Message]";
      await page.waitForSelector(field + ":enabled");
      await page.type(field, "private");
      await (await page.$("input[aria-label='Files to attach']")).uploadFile(join(root, "tests/fixtures/comparison.json"));
      await page.waitForSelector(".attachments .chip");
      await activate("New chat");
      assert.equal(await page.$eval(field, (e) => e.value), "");
      assert.equal(await page.$(".attachments .chip"), null);
      await page.focus(".item:not(.current)");
      await page.keyboard.press("Enter");
      assert.equal(await page.$eval(field, (e) => e.value), "private");
      await activate("Now");
      await activate("Chat");
      assert.equal(await page.$eval(field, (e) => e.value), "private");
      await page.keyboard.down("Control");
      await page.keyboard.press("n");
      await page.keyboard.up("Control");
      assert.equal(await page.$eval(field, (e) => e.value), "");
      await page.focus(".item:not(.current)");
      await page.keyboard.press("Enter");
      assert.equal(await page.$eval(field, (e) => e.value), "private");
      assert.equal(reviews, 0);
      await activate("Check fit");
      await page.waitForFunction(() => document.querySelector(".result")?.textContent.includes("Remove 1 token"));
      await page.addScriptTag({ path: join(root, "node_modules/axe-core/axe.min.js") });
      const issues = await page.evaluate(async () => {
        const area = document.querySelector(".chat");
        return (await axe.run(area)).violations.map((v) => [v.id, v.nodes.map((n) => n.target)]);
      });
      assert.deepEqual(issues, []);
      const clipped = await page.evaluate(() =>
        [...document.querySelectorAll(".composer button,.composer textarea,.list button")]
          .filter((b) => {
            const r = b.getBoundingClientRect();
            return r.left < 0 || r.right > innerWidth + 1;
          })
          .map((b) => b.outerHTML.slice(0, 100)),
      );
      assert.deepEqual(clipped, []);
      await page.screenshot({ path: join(root, "shots", `composer-${width}-${scheme}.png`) });
      await activate("Remove comparison.json");
      await page.waitForFunction(() => !document.querySelector(".result").textContent.trim());
      const timing = await page.evaluate(async () => {
        // Two animation frames include a paint opportunity after dispatch.
        const measure = async (action) => {
          const times = [];
          for (let i = 0; i < 55; i++) {
            const start = performance.now();
            action(i);
            await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
            if (i >= 5) times.push(performance.now() - start);
          }
          return times.sort((a, b) => a - b)[47];
        };
        const field = document.querySelector("textarea[aria-label=Message]");
        const edit = await measure((i) => {
          field.value = "private" + i;
          field.dispatchEvent(new Event("input", { bubbles: true }));
        });
        const swap = await measure(() => document.querySelector(".item:not(.current)").click());
        return { edit, swap };
      });
      await page.focus(".item:not(.current)");
      await page.keyboard.press("Enter");
      for (const [name, yes] of [
        ["Delete chat", false],
        ["Discard", false],
        ["Discard", true],
      ]) {
        await activate(name);
        await page.waitForSelector("[role=alertdialog]");
        await page.keyboard.press(yes ? "Enter" : "Escape");
        await page.waitForSelector("[role=alertdialog]", { hidden: true });
        await page.waitForFunction(
          (yes) => Boolean(document.querySelector("textarea[aria-label=Message]").value) !== yes,
          {},
          yes,
        );
      }
      await (
        await page.$("input[aria-label='Skill instructions']")
      ).uploadFile(join(root, "../../../examples/skills/review-change/SKILL.md"));
      await page.waitForSelector(".skill .open");
      await page.focus(".skill .open");
      await page.keyboard.press("Enter");
      assert.ok(await page.$eval("dialog[open] pre", (el) => el.textContent.includes("regression test")));
      await page.screenshot({ path: join(root, "shots", `skill-${width}-${scheme}.png`) });
      assert.ok(await page.$eval("dialog[open] pre", (el) =>
        el === document.activeElement && el.clientHeight >= Math.min(el.scrollHeight, 320) && el.scrollWidth <= el.clientWidth + 1));
      assert.deepEqual(await page.evaluate(async () => (await axe.run(document.querySelector("dialog[open]"))).violations.map(v => v.id)), []);
      await page.keyboard.press("End");
      await page.waitForFunction(() => {
        const el = document.querySelector("dialog[open] pre");
        return el.scrollTop + el.clientHeight >= el.scrollHeight - 1;
      });
      await page.keyboard.press("Escape");
      await page.waitForFunction(() => document.activeElement?.matches(".skill .open"));
      await page.keyboard.press("Enter");
      assert.equal(await page.$eval("dialog[open] pre", (el) => el.scrollTop), 0);
      await activate("Remove skill");
      assert.equal(await page.$(".skill"), null);
      assert.equal(await page.$eval(field, (el) => el === document.activeElement), true);
      // Long unbroken text and a keyboard-only reader must work at narrow widths.
      await page.$eval("input[aria-label='Skill instructions']", (input) => {
        const files = new DataTransfer();
        files.items.add(new File(["---\nname: lengthy\ndescription: Check\n---\n" + "read".repeat(1200)], "SKILL.md"));
        input.files = files.files;
        input.dispatchEvent(new Event("change", { bubbles: true }));
      });
      await page.waitForSelector(".skill .open");
      await page.focus(".skill .open");
      await page.keyboard.press("Enter");
      assert.ok(await page.$eval("dialog[open] pre", (el) =>
        el.clientHeight >= 320 && el.scrollHeight > el.clientHeight && el.scrollWidth <= el.clientWidth + 1));
      await page.keyboard.press("End");
      await page.waitForFunction(() => {
        const el = document.querySelector("dialog[open] pre");
        return el.scrollTop + el.clientHeight >= el.scrollHeight - 1;
      });
      await activate("Done");
      await page.waitForFunction(() => document.activeElement?.matches(".skill .open"));
      await activate("Remove Skill");
      assert.equal(reviews, 1);
      assert.deepEqual(errors, []);
      console.log("COMPOSER", width, scheme, JSON.stringify(timing));
      assert.ok(timing.swap <= 100 && timing.edit < 100);
      await page.close();
    }
}
