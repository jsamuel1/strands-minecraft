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
 *     its own past: the decision state (policy) or the message history (agent).
 *     Bounded on every request. The interface is not state for either kind: option
 *     ids and descriptions (policy), system prompt and tool specs (agent).
 *   - wall seconds: `task.maxWallS`, enforced by the loops.
 */
import { Message, TextBlock, ToolResultBlock, type Model, type StreamOptions, type Tool, type ToolContext, type ToolStreamGenerator } from '@strands-agents/sdk';
import { UNCAPPED_STEPS, type Task } from './tasks.js';

/** v3's agent ceiling: four model calls per step. Both kinds now get that many calls, and as many actions. */
export const CALLS_PER_STEP = 4;

const DEFAULT_STATE_CHARS = 7_500;

/** The shared state cap. 7,500 is what strands-decider's 4,096-token window holds, so every arm gets that. */
export function stateCharsCap(env: NodeJS.ProcessEnv = process.env): number {
  const raw = env.BENCH_STATE_CHARS;
  if (!raw) return DEFAULT_STATE_CHARS;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 1_000) throw new Error(`BENCH_STATE_CHARS must be an integer of at least 1000, got ${JSON.stringify(raw)}`);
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
  /** Acting calls asked for after the cap. They did not run. */
  refused = 0;
  modelCalls = 0;
  /** The largest state any request carried. */
  maxStateChars = 0;

  constructor(readonly limits: BudgetLimits) {}

  /** Charge one tool call before it runs. False = over the cap: do not run it. */
  tryAction(tool: string): boolean {
    if (READ_ONLY_TOOLS.has(tool)) return true;
    if (this.limits.actions !== null && this.actions >= this.limits.actions) { this.refused += 1; return false; }
    this.actions += 1;
    return true;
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

const refusal = (tool: string) => `Action budget exhausted: '${tool}' was not run.`;

/** Charge every acting call at dispatch, on both SDK execution paths (`stream` and `invoke`). */
export function budgetTools<T extends Tool>(tools: T[], current: () => EpisodeBudget | null): T[] {
  const allowed = (tool: string) => current()?.tryAction(tool) ?? true;
  return tools.map((t) => new Proxy(t, {
    get(obj, prop) {
      const name = obj.toolSpec.name;
      const v = Reflect.get(obj, prop, obj) as unknown;
      if (prop === 'stream') {
        return async function* (context: ToolContext): ToolStreamGenerator {
          if (!allowed(name)) {
            return new ToolResultBlock({ toolUseId: context.toolUse.toolUseId, status: 'error', content: [new TextBlock(refusal(name))], error: new Error(refusal(name)) });
          }
          return yield* obj.stream(context);
        };
      }
      if (prop === 'invoke' && typeof v === 'function') {
        return async (...args: unknown[]) => {
          if (!allowed(name)) throw new Error(refusal(name));
          return (v as (...a: unknown[]) => unknown).apply(obj, args);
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

/** The agent's model with the shared state cap on every request and every answer charged. */
export function budgetedModel(model: Model, budget: EpisodeBudget): Model {
  return new Proxy(model, {
    get(obj, prop) {
      if (prop === 'stream') {
        return async function* (messages: Message[], options?: StreamOptions) {
          const fitted = fitMessages(messages, budget.limits.stateChars);
          budget.checkState(messageChars(fitted));
          yield* obj.stream(fitted, options);
          budget.modelCalls += 1;
        };
      }
      const v = Reflect.get(obj, prop, obj) as unknown;
      // streamAggregated must run on the proxy, so its `this.stream` is the budgeted one.
      return typeof v === 'function' && prop !== 'streamAggregated' ? (v as (...a: unknown[]) => unknown).bind(obj) : v;
    },
  });
}
