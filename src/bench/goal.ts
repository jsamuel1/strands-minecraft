/**
 * 🎯 When was the goal reached? Judged from world evidence stamped with the time
 * it was READ, never with the time the checking finished.
 *
 * A sample is taken after every acting tool call, once a second, and at the end
 * of every step. It reads the body synchronously. A task that also needs the
 * server's crafting count sends that request in the same tick: the server
 * handles a client's packets in order, so the answer describes the world as of
 * the request, however late it arrives. A slow answer therefore cannot turn a
 * goal reached in time into a wall-cap failure, and nothing done after the
 * deadline can count.
 */
import type { Body } from './body.js';
import { applyMarks, type Marks, type Task } from './tasks.js';

const SAMPLE_MS = 1_000;

export class GoalWatch {
  /** Seconds into the episode at the first sample that met the goal in time, or null. */
  reachedAt: number | null = null;
  progress = 0;
  /**
   * A sample taken in time got no answer from the server, and no later answer
   * proved the goal was still unmet then. Neither a success nor a miss is proven.
   */
  unverified = false;
  private readonly marks: Marks = {};
  private crafted: Record<string, number> = {};
  private pending: Promise<void> = Promise.resolve();
  private readonly timer: ReturnType<typeof setInterval>;

  constructor(private readonly task: Task, private readonly body: Pick<Body, 'state' | 'stats'>, private readonly elapsed: () => number) {
    this.sample(); // the clock before the brain acts
    this.timer = setInterval(() => { try { this.sample(); } catch { /* between connections: the next sample reads it */ } }, SAMPLE_MS);
    this.timer.unref();
  }

  /** Read the world now. Judged in order, so an earlier sample is never overtaken by a later one. */
  sample(): void {
    if (this.reachedAt !== null) return;
    const s = this.body.state();
    const at = this.elapsed();
    const asked = this.task.needsCrafted ? this.body.stats() : null;
    this.pending = this.pending.then(async () => {
      const stats = asked && await asked;
      if (this.reachedAt !== null) return;
      if (stats) this.crafted = stats.crafted;
      const [done, progress] = this.task.check(applyMarks({ inv: s.inv, timeOfDay: s.timeOfDay, counters: { deaths: s.counters.deaths } }, this.marks, this.crafted));
      this.progress = progress;
      const inTime = at <= this.task.maxWallS;
      if (done) { if (inTime) this.reachedAt = at; return; }
      // The server's counts only rise: an answer short of the goal settles every sample before it.
      if (stats) this.unverified = false;
      else if (asked && inTime) this.unverified = true;
    });
  }

  /** Take one more sample and wait until every sample so far is judged. */
  async settle(): Promise<void> {
    this.sample();
    await this.pending;
  }

  stop(): void { clearInterval(this.timer); }
}
