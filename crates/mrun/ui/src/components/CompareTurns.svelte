<script lang="ts">
  import { tick } from "svelte";
  import { freeze, differences, measures, type Turn } from "../lib/compare";
  import { live } from "../lib/live.svelte";

  let rows = $state.raw<Turn[]>([]);
  let selected = $state.raw<Turn[]>([]);
  let message = $state("");
  let trigger: HTMLButtonElement;
  let picker = $state<HTMLDivElement>();
  const delta = $derived(selected.length === 2 ? differences(selected[0]!, selected[1]!) : null);
  const identity = $derived(JSON.stringify([live.app?.server.port, live.status?.generation, live.status?.model?.identity,
    live.status?.model?.id, live.reachable, live.status?.turn_diagnostics, !!live.status?.pool, live.remote, live.status?.remote]));
  let source = $state("");
  $effect(() => {
    if (source && identity !== source) close("Server changed. Select a new pair.");
  });

  function close(reason = "") {
    source = "";
    message = reason;
    rows = [];
    selected = [];
    trigger?.focus();
  }
  async function toggle() {
    if (rows.length) return close();
    const snapshot = live.reachable ? freeze(live.status) : [];
    if (snapshot.length < 2) {
      message = "Need two recent local requests with timing enabled.";
      return;
    }
    source = identity;
    rows = snapshot;
    message = "List frozen. Choose turn A.";
    await tick();
    picker?.querySelector("button")?.focus();
  }
  function select(pair: Turn[]) {
    selected = pair;
    message = pair.length === 2 ? `A #${pair[0]!.id}, B #${pair[1]!.id}. ${delta ? "Showing B minus A." : "Differences unavailable."}`
      : pair.length ? "Choose turn B." : "Choose turn A.";
  }
  const display = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });
  function value(n: number | null, key: string, signed = false) {
    return n == null ? "—" : (signed && n > 0 ? "+" : "") + display.format(key.endsWith("_us") ? n / 1000 : n);
  }
</script>

<svelte:window onkeydown={e => {
  if (rows.length && e.key === "Escape" && (picker?.contains(document.activeElement) || document.activeElement === trigger)) {
    e.preventDefault();
    close();
  }
}} />
<div class="comparison">
  <button class="btn" bind:this={trigger} aria-expanded={rows.length > 0} onclick={toggle}>{rows.length ? "Close comparison" : "Compare turns"}</button>
  <span role="status">{message}</span>
  {#if rows.length}
    <div bind:this={picker}>
      <div class="choices">
        {#each rows as row (row.id)}
          {@const index = selected.indexOf(row)}
          <button class="btn" aria-pressed={index >= 0} class:primary={index >= 0} disabled={index < 0 && selected.length === 2}
            onclick={() => select(index >= 0 ? selected.filter(r => r !== row) : [...selected, row])}>
            {index === 0 ? "A · " : index === 1 ? "B · " : ""}#{row.id} · {row.terminal}
          </button>
        {/each}
      </div>
      {#if selected.length === 2}
        <div class="summary">
          <button class="btn" onclick={() => select([...selected].reverse())}>Swap turns</button>
        {#each selected as r, i}
          <p>{i ? "B" : "A"} #{r.id} · {r.protocol} · {r.terminal} · {r.cached} of {r.prompt} cached</p>
        {/each}
        </div>
        <table class="num">
          <caption>Server timing and token counts</caption>
          <thead><tr><th>Measure</th><th>A</th><th>B</th><th>B − A</th></tr></thead>
          <tbody>
            {#each measures as [key,label]}
              <tr><th scope="row">{label} ({key.endsWith("_us") ? "ms" : "tokens"})</th>
                {#each selected as row}<td>{value(row[key], key)}</td>{/each}
                <td>{value(delta?.[key] ?? null, key, true)}</td></tr>
            {/each}
          </tbody>
        </table>
        <p>Descriptive only. Worker first token includes prefill. — means unavailable.</p>
      {/if}
    </div>
  {/if}
</div>

<style>
  .comparison { margin-block: 8px 14px; overflow-wrap: anywhere; }
  [role=status] { margin-inline-start: 6px; }
  .choices { display: flex; flex-wrap: wrap; gap: 6px; margin-block: 10px; }
  table { width: 100%; border-collapse: collapse; table-layout: fixed; }
  th, td { padding: 6px 2px; text-align: right; border-bottom: 1px solid var(--separator); }
  th:first-child { text-align: left; width: 32%; }
  .summary { border-block: 1px solid var(--separator); padding: 6px 0; }
  .summary button { float: right; margin: 6px 0 6px 8px; }
  .summary p { margin: 4px 0; }
  p, caption { text-align: left; margin-block: 8px; }
  @media (max-width: 550px) {
    table, thead, tbody, caption { display: block; }
    tr { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); }
    th:first-child { grid-column: 1/-1; width: auto; border: 0; }
  }
</style>
