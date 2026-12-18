import type { Finished, Status } from "./types";

export const measures = [
  ["total_us", "Server total"], ["queue_us", "Queue"], ["prefill_us", "Prefill"],
  ["worker_first_us", "Worker first token"], ["processed", "Prompt processed"], ["generated", "Generated"],
] as const;

const count = (n: number) => Number.isSafeInteger(n) && n >= 0;

// Never retain the live object. It also contains miss and verification details.
function project(f: Finished) {
  const t = f.timing;
  if (!t || ![f.prompt_tokens, f.cached, f.processed, f.generated].every(count)
      || f.cached + f.processed !== f.prompt_tokens
      || ![t.total_us, t.queue_us, t.prefill_us, t.worker_ttft_us].every(n => n == null || count(n))) return null;
  return {
    id: f.id, terminal: f.stop && ["end", "stopped", "error"].includes(f.stop) ? f.stop : "unknown",
    protocol: ["chat", "messages", "responses"].includes(f.api) ? f.api : "unknown",
    prompt: f.prompt_tokens, cached: f.cached, processed: f.processed, generated: f.generated,
    total_us: t.total_us ?? null, queue_us: t.queue_us ?? null, prefill_us: t.prefill_us ?? null,
    worker_first_us: t.worker_ttft_us ?? null,
  };
}
export type Turn = NonNullable<ReturnType<typeof project>>;

export function freeze(s: Status | null) {
  const rows = s?.finished;
  if (!s?.model?.id || s.schema_version !== 1 || s.turn_diagnostics !== true || s.pool || s.pod || s.remote ||
      typeof s.generation !== "string" || !/^[1-9]\d{0,19}$/.test(s.generation) || BigInt(s.generation) > 18446744073709551615n ||
      !Array.isArray(rows) || rows.length < 2 || rows.length > 20 ||
      rows.some(r => !r || !count(r.id) || !r.id) || new Set(rows.map(r => r.id)).size !== rows.length) return [];
  return rows.map(project).filter((r): r is Turn => !!r);
}

export function differences(a: Turn, b: Turn) {
  if ([a,b].some(r => r.terminal !== "end" || r.protocol === "unknown" || r.total_us == null)) return null;
  return Object.fromEntries(measures.map(([k]) => [k, a[k] == null || b[k] == null ? null : b[k] - a[k]]));
}
