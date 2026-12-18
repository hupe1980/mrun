// Built-window exercises with a local synthetic server. Keep private data out of every projection.
import assert from "node:assert/strict";
import { join } from "node:path";
import { status } from "./fixtures.mjs";

export async function decisions(browser, base, token, root) {
  for (const width of [320, 550, 1100]) for (const scheme of ["light", "dark"]) {
    const context = await browser.createBrowserContext();
    const page = await context.newPage();
    page.setDefaultTimeout(6000);
    await page.setViewport({ width, height: 800 });
    await page.emulateMediaFeatures([{name:"prefers-color-scheme",value:scheme}]);
    let generation = "18446744073709551614";
    let moved = false;
    let stale = false;
    const errors = [];
    const calls = [];
    const turn = (id, queue, prefill, worker) => ({
      ...status.finished[0], id, api:"chat", excerpt:"PRIVATE_SENTINEL", prompt_tokens:1000, cached:200,
      processed:800, generated:70, timing:{queue_us:queue, prefill_us:prefill, worker_ttft_us:worker, total_us:3200000},
    });
    const check = {schema_version:1, client:"codex", port:8484, state:"blocked", reason:"insufficient_context",
      destination:"local", provenance:"observed", model:"qwen3.6", context_tokens:32000, required_tokens:32768,
      action:"Choose a smaller model or increase the context budget."};
    page.on("pageerror", e => errors.push(e.message));
    await page.setRequestInterception(true);
    page.on("request", req => {
      const url = new URL(req.url());
      const send = obj => req.respond({contentType:"application/json", body:JSON.stringify(obj)});
      if (url.origin !== base || req.method() !== "GET" || /sessions|excerpt/.test(url.pathname)) {
        errors.push(req.method() + url.pathname);
        return req.abort();
      }
      calls.push(url.pathname);
      if (url.pathname === "/mrun/status") return send({...status, generation, turn_diagnostics:true,
        finished: moved ? Array.from({length:20},(_,i)=>turn(44+i,0,1,1)) :
        [turn(41,100000,1200000,1300000),turn(42,900000,400000,500000)]});
      if (url.pathname === "/app/launch-check/codex") return send(check);
      if (url.pathname === "/app/launch-options/codex") {
        if (url.search) {
          if (url.searchParams.get("alias") !== "qwen3.5" || url.searchParams.get("review") !== "b".repeat(64)) errors.push("selection");
          if (stale) return req.respond({status:409,body:"{}"});
          return send({...check, model:"qwen3.5",reason:"replacement_required", state:"action_required",action:"Review the running model before replacing it."});
        }
        return send({...check,review:"b".repeat(64),observed_alias:"qwen3.6",observed_tokens:32000,deficit_tokens:768,options:[
          {alias:"qwen3.5",installation:"installed",decision:"eligible",preview:true,usable_tokens:65536,cap_tokens:null,max_tokens:65536},
          {alias:"qwen3.6",installation:"installed",decision:"memory",preview:false,usable_tokens:32000,cap_tokens:null,max_tokens:32000}
        ]});
      }
      return req.continue();
    });
    await page.goto(base + "/#t=" + token);
    await page.waitForSelector(".comparison button");
    await page.addScriptTag({path:join(root,"node_modules/axe-core/axe.min.js")});
    const press = async label => {
      for(let i=0;i<70;i++){
        if(await page.evaluate(text => {
          const el=document.activeElement;
          return el.matches("button:focus-visible") && (el.getAttribute("aria-label") || el.innerText.trim())===text;
        },label)) return page.keyboard.press("Enter");
        await page.keyboard.press("Tab");
      }
      throw Error("No keyboard action " + label);
    };
    const inspect = async selector => {
      const problems = await page.$eval(selector, async node => {
        const rect=node.getBoundingClientRect();
        const issues=(await window.axe.run(node)).violations.map(v=>v.id);
        if (rect.left<0 || rect.right>innerWidth+1 || node.scrollWidth>node.clientWidth+1) issues.push("overflow");
        if (node.innerText.includes("PRIVATE_SENTINEL")) issues.push("content");
        return issues;
      });
      assert.deepEqual(problems,[]);
      await page.$eval(selector,el=>el.scrollIntoView({block:"center"}));
      await page.screenshot({path:join(root,"shots",scheme+"-"+selector.slice(1)+"-"+width+".png")});
    };
    await press("Compare turns");
    await press("#41 · end");
    await press("#42 · end");
    await page.waitForSelector(".comparison table");
    await inspect(".comparison");
    moved = true;
    const periods = calls.filter(p=>p==="/mrun/status").length;
    await page.waitForFunction(()=>document.querySelectorAll(".recent > li").length===12);
    assert.ok(calls.filter(p=>p==="/mrun/status").length>periods);
    assert.match(await page.$eval(".comparison",el=>el.innerText),/\+800\b/);
    await press("Swap turns");
    assert.match(await page.$eval(".comparison",el=>el.innerText),/-800\b/);
    const samples = await page.evaluate(async () => {
      const button = [...document.querySelectorAll(".comparison button")].find(el=>el.innerText==="Swap turns");
      const samples=[];
      for(let i=0;i<50;i++){
        const start=performance.now();
        button.click();
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
        samples.push(performance.now()-start);
      }
      return samples.sort((a,b)=>a-b);
    });
    const polls=calls.filter(p=>p==="/mrun/status").length;
    assert.ok(polls<=calls.filter(p=>p==="/app/state").length);
    assert.ok(samples[47]<=100, "Slow swap " + samples[47]);
    moved = false; // The replacement process reuses the original IDs.
    generation = "18446744073709551615";
    await page.waitForFunction(()=>!document.querySelector(".comparison table"));
    assert.equal(await page.evaluate(()=>document.activeElement.innerText),"Compare turns");
    await press("Agents");
    await page.waitForSelector(".agents .actions");
    await press("Check launch for Codex");
    await page.waitForSelector(".options");
    await press("Review options");
    await page.waitForSelector(".option");
    await inspect(".options");
    await press("Check qwen3.5");
    await page.waitForFunction(()=>document.querySelector(".options").innerText.includes("before replacing"));
    assert.equal(calls.filter(p=>p==="/app/launch-options/codex").length,2);
    await page.keyboard.press("Escape");
    assert.equal(await page.evaluate(()=>document.activeElement.innerText),"Review options");
    stale = true;
    await press("Review options");
    await page.waitForSelector(".option");
    await press("Check qwen3.5");
    await page.waitForFunction(()=>document.querySelector(".options").innerText.includes("changed"));
    assert.equal(await page.$(".option"), null);
    assert.equal(await page.evaluate(()=>document.activeElement.innerText),"Review options");
    assert.deepEqual(errors,[]);
    console.log("DECISION",width,scheme,"swap p95",samples[47].toFixed(1),"ms");
    await context.close();
  }
}
