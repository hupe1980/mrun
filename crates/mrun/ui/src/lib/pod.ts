// The rented GPU: every way to stop it asks the same and ends its billing.

import { ask } from "./ask.svelte";
import { jobs } from "./jobs.svelte";

/** Asks, then runs `mrun cloud down`; resolves with what went wrong, if anything. */
export async function stopPod(): Promise<string | undefined> {
  if (!(await ask("Stop the pod?", "Stop Pod", { detail: "Billing ends; the model loads again next time.", destructive: true }))) return;
  const job = await jobs.run("cloud-down", "", true);
  if (job.state === "failed") return job.error ?? "The pod did not stop.";
}
