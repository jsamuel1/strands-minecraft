/**
 * 🎯 When was the goal reached? Judged only from world evidence that is known to
 * predate the deadline, never from when a question was asked.
 *
 * A sample is taken after every acting tool call, once a second, and at the end
 * of every step. It reads the body synchronously, so a bag, clock or death count
 * is evidence for the moment it is read. A task that also needs the server's
 * crafting count sends a request. The server counts at some unknown moment
 * between the request and the arrival of its answer (it may first have a queue
 * to work through) and does not say when. So:
 *
 *   - answer arrived in time, goal met: a success, timed at the arrival;
 *   - asked in time, arrived too late, goal met: nobody can say which side of
 *     the deadline it was met on, so the episode is unverified, not scored;
 *   - asked too late: cannot be a success.
 *
 * Nothing here makes the brain wait. `sample()` returns at once, answers are
 * judged as they arrive, and only the end of the episode waits for the rest.
 */
import type { Body, BodySnapshot, PlayerStats } from './body.js';
import { applyMarks, type Marks, type Task } from './tasks.js';

const SAMPLE_MS = 1_000;

export class GoalWatch {
  /** Seconds into the episode by which the goal was proven met, or null. */
  reachedAt: number | null = null;
  progress = 0;
  /**
   * The server's answer to a request made in time never came, or came too late
   * to place before the deadline, and no later answer proved the goal unmet.
   * Neither a success nor a miss is proven.
   */
  get unverified(): boolean { return this.unsettled > this.unmet; }
  /** The latest sample taken in time that proved nothing, and the latest that proved the goal unmet. */
  private unsettled = -1;
  private unmet = -1;
  /** The latest sample `progress` was read from. */
  private newest = -1;
  private readonly marks: Marks = {};
  private crafted: Record<string, number> = {};
  private samples = 0;
  private pending: Promise<unknown> = Promise.resolve();
  private readonly timer: ReturnType<typeof setInterval>;
  private step: { cancel: AbortController; firstSample: number } | null = null;

  constructor(private readonly task: Task, private readonly body: Pick<Body, 'state' | 'stats'>, private readonly elapsed: () => number) {
    this.sample(); // the clock before the brain acts
    this.timer = setInterval(() => { try { this.sample(); } catch { /* between connections: the next sample reads it */ } }, SAMPLE_MS);
    this.timer.unref();
  }

  /** Read the world now, without waiting. An answer is judged when it arrives, whatever older ones are outstanding. */
  sample(): void {
    if (this.reachedAt !== null) return;
    const n = this.samples++;
    const s = this.body.state();
    const from = this.elapsed();
    if (!this.task.needsCrafted) { this.judge(n, s, from, from); return; }
    this.pending = Promise.all([this.pending, this.body.stats().then((stats) => this.judge(n, s, from, this.elapsed(), stats))]);
  }

  /** Judge one sample, observed at some moment in [from, by]. `stats` is null when the server did not answer. */
  private judge(n: number, s: BodySnapshot, from: number, by: number, stats?: PlayerStats | null): void {
    if (this.reachedAt !== null) return;
    if (stats) this.crafted = stats.crafted; // absolute counts, and they only rise
    const [done, progress] = this.task.check(applyMarks({ inv: s.inv, timeOfDay: s.timeOfDay, counters: { deaths: s.counters.deaths } }, this.marks, this.crafted));
    if (n > this.newest) { this.newest = n; this.progress = progress; }
    if (done && by <= this.task.maxWallS) {
      this.reachedAt = by;
      this.progress = progress;
      if (this.step && n < this.step.firstSample) this.step.cancel.abort();
      return;
    }
    // Counts only rise, so an answer short of the goal also settles every sample before it.
    if (stats && !done) this.unmet = Math.max(this.unmet, n);
    else if (stats !== undefined && from <= this.task.maxWallS) this.unsettled = Math.max(this.unsettled, n);
  }

  /**
   * The cancel signal for a step starting now: the deadline, or the arrival of
   * proof that the goal was already met before the step began. Proof from
   * within the step does not cut it short.
   */
  stepSignal(deadline: AbortSignal): AbortSignal {
    if (!this.task.needsCrafted) return deadline; // judged at once, so no proof can be outstanding
    const cancel = new AbortController();
    this.step = { cancel, firstSample: this.samples };
    if (deadline.aborted) cancel.abort(deadline.reason);
    else deadline.addEventListener('abort', () => cancel.abort(deadline.reason), { once: true });
    return cancel.signal;
  }

  /** Take one more sample and wait until every sample so far is judged. For the end of the episode only: it can take seconds. */
  async settle(): Promise<void> {
    this.sample();
    await this.pending;
  }

  stop(): void { clearInterval(this.timer); }
}
