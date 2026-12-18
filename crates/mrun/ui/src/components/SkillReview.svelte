<script lang="ts">
  import type { Attachment } from "../lib/types";
  import { tokens } from "../lib/format";
  import Symbol from "./Symbol.svelte";

  let { item, disabled, onremove }: { item: Attachment; disabled: boolean; onremove: () => void } = $props();
  let reader: HTMLDialogElement;
  let body: HTMLPreElement;

  function review() {
    reader.showModal();
    body.scrollTop = 0;
    body.focus();
  }

  function remove() {
    if (disabled) return;
    reader.close();
    onremove();
  }
</script>

<div class="skill">
  <button type="button" class="open" aria-haspopup="dialog" onclick={review}>
    <strong>{item.name}</strong>
    <span>Review instructions · about {tokens(item.tokens)} tokens</span>
  </button>
  <button type="button" class="btn plain icon" aria-label="Remove {item.name}" {disabled} onclick={remove}>
    <Symbol name="xmark" size={12} />
  </button>
</div>

<!-- Keep Chat shortcuts, including Escape to stop generation, outside the reader. -->
<dialog bind:this={reader} aria-label={item.name} onkeydown={(event) => event.stopPropagation()}>
  <header>
    <h2>{item.name}</h2>
    <p>Sent as user text and kept with this conversation. Enabled tools still apply.</p>
  </header>
  <!-- The reader is a keyboard-scrollable region. Tab and Shift-Tab must reach it. -->
  <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
  <pre bind:this={body} tabindex="0" role="region" aria-label="Instructions to send">{item.text}</pre>
  <footer>
    <button type="button" class="btn plain" {disabled} onclick={remove}>Remove skill</button>
    <button type="button" class="btn primary" onclick={() => reader.close()}>Done</button>
  </footer>
</dialog>

<style>
  .skill {
    flex: 1 0 100%;
    display: flex;
    align-items: center;
    min-width: 0;
    padding: 4px;
    background: var(--surface-2);
    border-radius: 10px;
  }
  .open {
    flex: 1;
    min-width: 0;
    text-align: left;
    background: none;
    color: var(--text);
    border: 0;
    padding: 4px 8px;
    border-radius: 6px;
    overflow-wrap: anywhere;
    cursor: pointer;
  }
  .open span { display: block; color: var(--accent-ink); font-size: 12px; }
  dialog {
    width: min(620px, calc(100vw - 24px));
    max-height: 90dvh;
    padding: 0;
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--separator);
    border-radius: var(--r-xl);
    box-shadow: var(--shadow-sheet);
    overflow-wrap: anywhere;
  }
  dialog[open] { display: flex; flex-direction: column; }
  dialog::backdrop { background: rgb(0 0 0 / 32%); }
  header, footer { padding: 16px; }
  h2 { margin: 0; font-size: 17px; }
  p { margin: 6px 0 0; color: var(--text-2); }
  pre {
    margin: 0 6px;
    padding: 12px;
    background: var(--surface-2);
    border-radius: 8px;
    white-space: pre-wrap;
    font: 14px/1.55 var(--font);
    overflow: auto;
    user-select: text;
    -webkit-user-select: text;
  }
  pre:focus-visible { outline: 2px solid var(--focus); }
  footer { display: flex; justify-content: space-between; gap: 8px; }
</style>
