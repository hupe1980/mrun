<script lang="ts">
  import { onDestroy } from "svelte";
  import { host, type LaunchCheck, type Review } from "../lib/api";

  let { check }: { check: LaunchCheck } = $props();
  let review = $state<Review | null>(null);
  let message = $state("");
  let trigger: HTMLButtonElement;
  let pending = $state<AbortController>();
  const reasons = {
    eligible: "Estimated to fit", unknown: "Couldn’t verify files, settings or capacity", capped: "Limited by context setting",
    invalid_cap: "Context setting exceeds capacity", memory: "Insufficient memory budget", model_limit: "Model context limit",
  };
  function close() {
    pending?.abort();
    pending = undefined;
    review = null;
    message = "";
    trigger.focus();
  }
  onDestroy(() => pending?.abort());

  async function inspect(alias?: string) {
    const req = new AbortController();
    pending = req;
    const timeout = setTimeout(() => req.abort(), 2000);
    const { client, port } = check;
    message = "Checking local options…";
    try {
      if (alias && review) {
        const r = await host.recheck(client, alias, review.review, req.signal);
        if (pending !== req) return;
        if (r.model !== alias || r.client !== client || r.port !== port || r.destination !== "local" || r.schema_version !== 1) throw Error();
        message = alias + " · " + r.action;
      } else {
        const r = await host.options(client, req.signal);
        if (pending !== req) return;
        if (r.schema_version !== 1 || r.client !== client || r.port !== port || r.observed_alias !== check.model || r.observed_tokens !== check.context_tokens ||
            r.required_tokens !== check.required_tokens || r.options.length > 2 ||
            r.options.some(o => !["qwen3.5","qwen3.6"].includes(o.alias))) throw Error();
        review = r;
        message = "Estimates only. The current server stays running.";
      }
    } catch {
      if (pending === req) {
        review = null;
        message = "Options unavailable or changed. Check again.";
        trigger.focus();
      }
    } finally {
      clearTimeout(timeout);
      if (pending === req) pending = undefined;
    }
  }
</script>

<svelte:window onkeydowncapture={e => {
  if (e.key === "Escape" && (review || pending)) {
    e.stopPropagation();
    e.preventDefault();
    close();
  }
}} />
<div class="options">
  <strong>{(check.required_tokens - (check.context_tokens ?? 0)).toLocaleString()} tokens short</strong>
  <button class="btn" bind:this={trigger} aria-expanded={!!review}
    onclick={() => review || pending ? close() : inspect()}>{review || pending ? "Close options" : "Review options"}</button>
  <div role="status">{message}</div>
  {#each review?.options ?? [] as o}
    <div class="option">
      <strong>{o.alias}{o.preview ? " · Preview" : ""}</strong> · {o.installation === "download" ? "Download needed" : o.installation}
      <p>{reasons[o.decision]}{o.usable_tokens != null ? " · " + o.usable_tokens.toLocaleString() + " usable tokens" : ""}</p>
      {#if o.cap_tokens !== null}<p>Cap {o.cap_tokens.toLocaleString()} · Maximum {o.max_tokens?.toLocaleString() ?? "unknown"}</p>{/if}
      {#if o.alias === check.model && o.decision === "eligible"}
        <p>Current server · A new allocation would require a restart.</p>
      {:else if o.installation === "installed" && o.decision === "eligible"}
        <button class="btn" aria-disabled={!!pending} onclick={() => !pending && inspect(o.alias)}>Check {o.alias}</button>
      {/if}
    </div>
  {/each}
</div>
<style>
  .options { margin-block: 10px; overflow-wrap: anywhere; }
  .option { border-top: 1px solid var(--separator); padding: 8px 0; }
  .btn { margin: 4px; }
  p { margin: 4px 0; }
</style>
