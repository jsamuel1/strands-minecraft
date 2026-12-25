/**
 * ⚖️ One budget for every scored arm, charged where the work really happens.
 *
 * A policy step is one model call that runs a macro-action (one to many tool
 * calls). An agent step is up to four model calls, each free to request several
 * tools. Counting "steps" therefore gave the two kinds different budgets under
 * one number. These are the shared units:
 *
 *   - action: one call to a tool that is not read-only, charged at the tool
 *     dispatch (`budgetTools`). A call past the cap is refused and never runs.
 *   - model call: one answered model request. SDK throttle retries are not charged.
 *   - state chars: `pyJson` length of what the model is shown about the world and
 *     its own past. Policy: the decision state plus the offered options, whose
 *     descriptions carry positions, counts and distances. Agent: the message
 *     history. Bounded on every request. Fixed interface text is not state: the
 *     question wording (policy), system prompt and tool specs (agent).
 *   - wall seconds: `task.maxWallS`. The loops stop at it, no model request
 *     (first try or retry) and no tool call of an arm starts after it, and no
 *     acting call is waited for past it.
 */
import { Message, TextBlock, ToolResultBlock, type Model, type StreamOptions, type Tool, type ToolContext, type ToolStreamGenerator } from '@strands-agents/sdk';
import { UNCAPPED_STEPS, type Task } from './tasks.js';

/** v3's agent ceiling: four model calls per step. Both kinds now get that many calls, and as many actions. */
export const CALLS_PER_STEP = 4;

const DEFAULT_STATE_CHARS = 7_500;

/** Room for a full set of options and the facts that are never trimmed. */
const MIN_STATE_CHARS = 4_000;

/** The shared state cap. 7,500 is what strands-decider's 4,096-token window holds, so every arm gets that. */
export function stateCharsCap(env: NodeJS.ProcessEnv = process.env): number {
  const raw = env.BENCH_STATE_CHARS;
  if (!raw) return DEFAULT_STATE_CHARS;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < MIN_STATE_CHARS) throw new Error(`BENCH_STATE_CHARS must be an integer of at least ${MIN_STATE_CHARS}, got ${JSON.stringify(raw)}`);
  return n;
}

/** Tools that only read the world or the bot's notes. Everything else is charged, including tools added later. */
export const READ_ONLY_TOOLS: ReadonlySet<string> = new Set([
  'get_status', 'look_around', 'find_blocks', 'inspect_block', 'list_inventory', 'find_player', 'read_hud', 'check_darkness', 'recall_places',
]);

export interface BudgetLimits {
  /** null = uncapped (night: the wall clock binds). */
  actions: number | null;
  modelCalls: number | null;
  stateChars: number;
  wallS: number;
}

export function limitsFor(task: Task, stateChars = stateCharsCap()): BudgetLimits {
  const calls = task.maxSteps < UNCAPPED_STEPS ? task.maxSteps * CALLS_PER_STEP : null;
  return { actions: calls, modelCalls: calls, stateChars, wallS: task.maxWallS };
}

export class EpisodeBudget {
  actions = 0;
  /** Acting calls asked for after the cap or the deadline. They did not run. */
  refused = 0;
  modelCalls = 0;
  /** The largest state any request carried. */
  maxStateChars = 0;

  /** Called as each acting call ends, so its effect is read while it is fresh. */
  onActed: () => void = () => {};
  /** Aborts at the episode deadline. */
  signal: AbortSignal | null = null;
  private late: () => boolean = () => false;

  constructor(readonly limits: BudgetLimits) {}

  /** The episode deadline as a signal, and as a clock for when the signal's timer runs late. */
  bindDeadline(signal: AbortSignal, late: () => boolean): void {
    this.signal = signal;
    this.late = late;
  }

  expired(): boolean { return this.signal?.aborted === true || this.late(); }

  /**
   * Ask to start one tool call, and charge it unless it is read-only. False = past
   * the deadline or over the cap: do not run it. A read is free but not timeless:
   * one that starts late would make a step of a turn that did nothing in time.
   */
  tryAction(tool: string): boolean {
    const free = READ_ONLY_TOOLS.has(tool);
    if (this.expired()) { if (!free) this.refused += 1; return false; }
    if (free) return true;
    if (this.limits.actions !== null && this.actions >= this.limits.actions) { this.refused += 1; return false; }
    this.actions += 1;
    return true;
  }

  refusal(tool: string): string {
    return this.expired() ? `The episode time is over: '${tool}' was not run.` : `Action budget exhausted: '${tool}' was not run.`;
  }

  /** Check a request's state against the cap at the point it is sent. */
  checkState(chars: number): void {
    if (chars > this.limits.stateChars) throw new Error(`request state is ${chars} chars, over the shared ${this.limits.stateChars} cap`);
    this.maxStateChars = Math.max(this.maxStateChars, chars);
  }

  callsLeft(): number {
    return this.limits.modelCalls === null ? Infinity : Math.max(0, this.limits.modelCalls - this.modelCalls);
  }

  exhausted(): 'actions' | 'model_calls' | null {
    if (this.limits.actions !== null && this.actions >= this.limits.actions) return 'actions';
    return this.callsLeft() === 0 ? 'model_calls' : null;
  }

  /** What every arm is told about its budget. null = no limit. */
  view(steps: number, usedS: number, progress: number): Record<string, unknown> {
    return {
      steps_used: steps,
      actions_used: this.actions,
      action_cap: this.limits.actions,
      model_calls_used: this.modelCalls,
      model_call_cap: this.limits.modelCalls,
      seconds_used: Math.round(usedS),
      seconds_cap: this.limits.wallS,
      progress,
    };
  }
}

const ABANDONED = Symbol('deadline');

/** `work`, or ABANDONED once the signal aborts. No body tool honours a cancel signal, so waiting must stop here. */
async function untilDeadline<R>(work: Promise<R>, signal: AbortSignal | null | undefined): Promise<R | typeof ABANDONED> {
  if (!signal) return work;
  let onAbort!: () => void;
  const aborted = new Promise<typeof ABANDONED>((resolve) => { onAbort = () => resolve(ABANDONED); });
  if (signal.aborted) onAbort(); else signal.addEventListener('abort', onAbort, { once: true });
  // `work` first: a call that finished as the signal fired still reports its own result.
  try { return await Promise.race([work, aborted]); } finally { signal.removeEventListener('abort', onAbort); work.catch(() => undefined); }
}

const abandoned = (tool: string) => `The episode time ran out while '${tool}' was running; its result is unknown.`;

/**
 * The tools as an arm gets them: every call asks the budget as it is dispatched,
 * on both SDK execution paths (`stream` and `invoke`), with nothing awaited between
 * the answer and the tool. SDK hooks are too early for this: middleware runs after
 * them. An acting call is not waited for past the episode deadline.
 */
export function budgetTools<T extends Tool>(tools: T[], current: () => EpisodeBudget | null): T[] {
  return tools.map((t) => new Proxy(t, {
    get(obj, prop) {
      const name = obj.toolSpec.name;
      const v = Reflect.get(obj, prop, obj) as unknown;
      if (prop === 'stream') {
        return async function* (context: ToolContext): ToolStreamGenerator {
          const failed = (text: string) => new ToolResultBlock({ toolUseId: context.toolUse.toolUseId, status: 'error', content: [new TextBlock(text)], error: new Error(text) });
          const budget = current();
          if (budget && !budget.tryAction(name)) return failed(budget.refusal(name));
          if (!budget || READ_ONLY_TOOLS.has(name)) return yield* obj.stream(context);
          const source = obj.stream(context);
          for (;;) {
            const next = await untilDeadline(source.next(), budget.signal);
            if (next === ABANDONED) {
              void source.return(undefined as unknown as ToolResultBlock).catch(() => undefined);
              return failed(abandoned(name));
            }
            if (next.done) { budget.onActed(); return next.value; }
            yield next.value;
          }
        };
      }
      if (prop === 'invoke' && typeof v === 'function') {
        return async (...args: unknown[]) => {
          const budget = current();
          if (budget && !budget.tryAction(name)) throw new Error(budget.refusal(name));
          const work = Promise.resolve((v as (...a: unknown[]) => unknown).apply(obj, args));
          if (!budget || READ_ONLY_TOOLS.has(name)) return work;
          const out = await untilDeadline(work, budget.signal);
          if (out === ABANDONED) throw new Error(abandoned(name));
          budget.onActed();
          return out;
        };
      }
      return typeof v === 'function' ? (v as (...a: unknown[]) => unknown).bind(obj) : v;
    },
  }));
}

/**
 * JSON text in Python `json.dumps(v, ensure_ascii=False)` default form (`, ` and
 * `: ` separators). v3 measured its state budget with exactly this, so the
 * budget here means the same number of characters.
 */
export function pyJson(v: unknown): string {
  if (v === null || v === undefined) return 'null';
  if (Array.isArray(v)) return `[${v.map(pyJson).join(', ')}]`;
  if (typeof v === 'object') return `{${Object.entries(v as Record<string, unknown>).filter(([, x]) => x !== undefined).map(([k, x]) => `${JSON.stringify(k)}: ${pyJson(x)}`).join(', ')}}`;
  if (typeof v === 'number' && Number.isInteger(v) && !Object.is(v, -0)) return String(v);
  return JSON.stringify(v);
}

/** State chars of an agent request: role and content of every message, measured as the policy state is. */
export const messageChars = (messages: Message[]): number =>
  pyJson(messages.map((m) => { const d = m.toJSON(); return { role: d.role, content: d.content }; })).length;

const isPrompt = (m: Message) => m.role === 'user' && !m.content.some((b) => b.type === 'toolResultBlock');

const clip = (s: string, n: number) => (s.length <= n ? s : `${s.slice(0, n)}…[clipped]`);

/** Shorten the free text of a message. Tool ids, names and inputs stay, so tool use/result pairs remain valid. */
function clipMessage(m: Message, n: number): Message {
  return new Message({
    role: m.role,
    content: m.content.map((b) => {
      if (b.type === 'textBlock') return new TextBlock(clip(b.text, n));
      if (b.type !== 'toolResultBlock') return b;
      const text = b.content.map((c) => (c.type === 'textBlock' ? c.text : pyJson(c.toJSON()))).join(' | ');
      return new ToolResultBlock({ toolUseId: b.toolUseId, status: b.status, content: [new TextBlock(clip(text, n))] });
    }),
  });
}

/** The longest per-text clip of `messages` that fits, or null when even empty texts do not. */
function clipToFit(messages: Message[], cap: number): Message[] | null {
  const at = (n: number) => messages.map((m) => clipMessage(m, n));
  if (messageChars(at(0)) > cap) return null;
  let [lo, hi] = [0, cap];
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (messageChars(at(mid)) <= cap) lo = mid; else hi = mid - 1;
  }
  return at(lo);
}

/**
 * The newest history that fits the cap, always a valid conversation: it starts
 * at a user prompt and never splits a tool use from its result. Whole older
 * steps go first, then the oldest tool rounds of the current step, then text is
 * clipped. The agent's own history is not modified.
 */
export function fitMessages(messages: Message[], cap: number): Message[] {
  if (messageChars(messages) <= cap) return messages;
  const prompts = messages.flatMap((m, i) => (isPrompt(m) ? [i] : []));
  for (const start of prompts) {
    const suffix = messages.slice(start);
    if (messageChars(suffix) <= cap) return suffix;
  }
  const last = prompts.at(-1);
  if (last === undefined) throw new Error('agent request has no user prompt to keep');
  const prompt = messages[last];
  const rounds = messages.slice(last + 1);
  let newest: Message[] = [];
  for (let i = 0; i < rounds.length; i++) {
    if (rounds[i].role !== 'assistant') continue;
    newest = [prompt, ...rounds.slice(i)];
    if (messageChars(newest) <= cap) return newest;
  }
  const fitted = (newest.length ? clipToFit(newest, cap) : null) ?? clipToFit([prompt], cap);
  if (!fitted) throw new Error(`agent request cannot fit the shared ${cap}-char state cap`);
  return fitted;
}

/**
 * The agent's model with the shared state cap on every request, every answer
 * charged, and nothing sent after the deadline. The SDK calls `stream` once per
 * attempt, so retries are checked too. `onSend` runs as each request goes out;
 * what it returns runs when the request ends. `onLate` runs when one is refused.
 */
export function budgetedModel(model: Model, budget: EpisodeBudget, onSend: () => () => void = () => () => {}, onLate: () => void = () => {}): Model {
  return new Proxy(model, {
    get(obj, prop) {
      if (prop === 'stream') {
        return async function* (messages: Message[], options?: StreamOptions) {
          const fitted = fitMessages(messages, budget.limits.stateChars);
          const chars = messageChars(fitted);
          // Checked last, with no work between here and the request. Not sent: not a call, as for a policy arm.
          options?.cancelSignal?.throwIfAborted();
          if (budget.expired()) { onLate(); throw new Error('The episode time is over: the model was not called.'); }
          budget.checkState(chars);
          const ended = onSend();
          try { yield* obj.stream(fitted, options); } finally { ended(); }
          budget.modelCalls += 1;
        };
      }
      const v = Reflect.get(obj, prop, obj) as unknown;
      // streamAggregated must run on the proxy, so its `this.stream` is the budgeted one.
      return typeof v === 'function' && prop !== 'streamAggregated' ? (v as (...a: unknown[]) => unknown).bind(obj) : v;
    },
  });
}
