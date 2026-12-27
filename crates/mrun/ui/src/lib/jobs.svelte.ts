// Actions the user starts (pull, use, connect, …) run as the CLI's own commands in the UI host
//; the page starts them and follows their jobs.

import { host } from "./api";
import { live } from "./live.svelte";
import type { Job } from "./types";

class Jobs {
  /** The latest job per `kind:target`. */
  byKey = $state<Record<string, Job>>({});

  key(kind: string, target: string): string {
    return `${kind}:${target}`;
  }

  of(kind: string, target: string): Job | undefined {
    return this.byKey[this.key(kind, target)];
  }

  /** The latest running job of `kind`, whatever its target (a cloud start). */
  active(kind: string): Job | undefined {
    return Object.values(this.byKey).find((j) => j.kind === kind && j.state === "running");
  }

  running(kind: string, target: string): boolean {
    return this.of(kind, target)?.state === "running";
  }

  /** Starts an action and follows it until it ends; resolves with the final job. */
  async run(kind: string, target: string, confirm = false, secret?: string): Promise<Job> {
    const { job: started } = await host.act(kind, target, confirm, secret);
    const job = await this.follow(started);
    await live.tick();
    if (kind === "pull" || kind === "remove" || kind === "use" || kind === "start" || kind === "stop") await live.refreshModels();
    if (kind === "connect" || kind === "disconnect") await live.refreshAgents().catch(() => {});
    if (kind.startsWith("cloud-")) await live.refreshCloud();
    return job;
  }

  /** Cancels a running action and resolves once it has ended (a cloud start gives its pod back
   *  first). */
  async cancel(kind: string, target: string): Promise<Job | undefined> {
    const key = this.key(kind, target);
    if (this.byKey[key]?.state === "running") this.byKey[key] = await this.follow(await host.cancel(this.byKey[key].id));
    return this.byKey[key];
  }

  /** Polls a job until it ends. */
  private async follow(job: Job): Promise<Job> {
    const key = this.key(job.kind, job.target);
    this.byKey[key] = job;
    while (job.state === "running") {
      await new Promise((r) => setTimeout(r, 400));
      job = await host.job(job.id);
      this.byKey[key] = job;
    }
    return job;
  }
}

export const jobs = new Jobs();
