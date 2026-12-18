<script lang="ts">
  // Files waiting to be sent (020 US1): name and token count, each removable; refusals stay in
  // view with their reason until dismissed (SC-003: never silent).
  import { tokens } from "../lib/format";
  import type { Attachment } from "../lib/types";
  import Symbol from "./Symbol.svelte";

  let {
    disabled = false,
    items,
    refused,
    onremove,
    ondismiss,
  }: {
    disabled?: boolean;
    items: Attachment[];
    refused: { name: string; reason: string }[];
    onremove: (index: number) => void;
    ondismiss: () => void;
  } = $props();
</script>

{#if items.length || refused.length}
  <div role="group" class="attachments" aria-label="Attached files">
    {#each items as a, i (a.name + i)}
      <span class="chip" class:picture={a.image} title="{a.name} · {a.bytes.toLocaleString('en-US')} bytes">
        {#if a.image}
          <img class="thumb" src="data:{a.image.media};base64,{a.image.data}" alt="" />
        {:else}
          <Symbol name="doc" size={13} />
        {/if}
        <span class="name">{a.name}</span>
        <span class="count num">{a.estimated ? "about " : ""}{tokens(a.tokens)} {a.tokens === 1 ? "token" : "tokens"}</span>
        <button {disabled} type="button" class="x" onclick={() => onremove(i)} aria-label="Remove {a.name}"><Symbol name="xmark" size={10} weight={2} /></button>
      </span>
    {/each}
    {#each refused as r, i (r.name + i)}
      <span class="chip refused" role="alert">
        <Symbol name="warning" size={13} />
        <span class="name">{r.name}</span>
        <span class="count">{r.reason}</span>
      </span>
    {/each}
    {#if refused.length}
      <button {disabled} type="button" class="btn plain small" onclick={ondismiss}>Dismiss</button>
    {/if}
  </div>
{/if}

<style>
  .thumb {
    width: 28px;
    height: 28px;
    border-radius: 5px;
    object-fit: cover;
    margin: -2px 0 -2px -5px;
    box-shadow: 0 0 0 0.5px var(--separator, rgba(0, 0, 0, 0.15));
  }
  .attachments {
    flex-basis: 100%;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    padding: 0 0 8px;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    max-width: 100%;
    padding: 4px 6px 4px 9px;
    border-radius: 8px;
    background: var(--surface);
    border: 0.5px solid var(--separator);
    font-size: 12px;
  }
  .name {
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 220px;
  }
  .count {
    color: var(--muted);
  }
  .refused {
    border-color: color-mix(in srgb, var(--attention-fill) 60%, transparent);
    padding-right: 9px;
  }
  .refused .count {
    color: var(--attention);
  }
  .x {
    display: grid;
    place-items: center;
    width: 24px;
    height: 24px;
    flex: none;
    border: none;
    border-radius: 50%;
    background: var(--fill);
    color: var(--muted);
  }
  .x:hover {
    background: var(--fill-2);
    color: var(--text);
  }
  .small {
    height: 24px;
    font-size: 12px;
  }
</style>
