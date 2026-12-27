<script lang="ts">
  // The window's confirmation sheet (see lib/ask): a question, Cancel and what can be done. Enter
  // presses the focused button: the action, or Cancel when the action is destructive.
  import { asking } from "../lib/ask.svelte";
  import { modal } from "../lib/modal";

  const q = $derived(asking.question);
</script>

{#if q}
  <dialog class="ask glass" role="alertdialog" use:modal={() => q.answer(null)} aria-labelledby="ask-title" aria-describedby={q.detail ? "ask-detail" : undefined}>
    <h2 id="ask-title">{q.title}</h2>
    {#if q.detail}<p id="ask-detail">{q.detail}</p>{/if}
    <div class="buttons">
      <!-- svelte-ignore a11y_autofocus -->
      <button class="btn" autofocus={q.destructive} onclick={() => q.answer(null)}>Cancel</button>
      {#each q.choices as choice, i (choice)}
        {@const main = i === q.choices.length - 1}
        <!-- svelte-ignore a11y_autofocus -->
        <button class="btn" class:primary={main && !q.destructive} class:danger={main && q.destructive} autofocus={main && !q.destructive} onclick={() => q.answer(choice)}>{choice}</button>
      {/each}
    </div>
  </dialog>
{/if}

<style>
  .ask {
    position: fixed;
    left: 50%;
    top: 96px;
    transform: translateX(-50%);
    width: min(400px, calc(100vw - 32px));
    padding: 20px 20px 16px;
    border-radius: var(--r-xl);
    border: 0.5px solid var(--glass-edge);
    box-shadow: var(--shadow-sheet);
  }
  h2 {
    margin: 0 0 6px;
    font: 650 15px var(--display);
  }
  p {
    margin: 0;
    font-size: 13px;
    color: var(--text-2);
    line-height: 1.4;
  }
  .buttons {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
    margin-top: 18px;
  }
</style>
