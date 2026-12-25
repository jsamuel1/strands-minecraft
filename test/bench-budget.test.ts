/**
 * Every scored arm gets the same action, model-call and state budget, enforced
 * where a tool runs and where a request is sent. The agent tests use the real
 * SDK Agent, which runs tools through `stream(ToolContext)`.
 */
import { test, type TestContext } from 'node:test';
import assert from 'node:assert/strict';
import {
  Agent, AfterToolCallEvent, AfterToolsEvent, BeforeModelCallEvent, BeforeToolsEvent, DefaultModelRetryStrategy, ExecuteToolStage, FunctionTool, Message, Model, ModelThrottledError, TextBlock, ToolResultBlock, ToolUseBlock,
  DecisionModel, type DecisionCallOptions, type DecisionInput, type DecisionResult, type ModelStreamEvent, type Question, type StreamOptions,
} from '@strands-agents/sdk';
import { FakeWorld, fakeBot } from './fake-bot.js';
import { budgetTools, budgetedModel, EpisodeBudget, fitMessages, limitsFor, messageChars, pyJson, READ_ONLY_TOOLS, stateCharsCap } from '../src/bench/budget.js';
import { GoalWatch } from '../src/bench/goal.js';
import { buildAgent, runAgent, runPolicy } from '../src/bench/loops.js';
import { applyStatistics, countingTools, Rig, type MountedTool } from '../src/bench/rig.js';
import { decisionState, INSTRUCTION, PolicyBrain, PROFILES, sleep, type Observation } from '../src/bench/policy.js';
import { SelfHostedDecisionModel } from '../src/bench/decider.js';
import type { Body } from '../src/bench/body.js';
import { TASKS } from '../src/bench/tasks.js';
import { newEpisode } from '../src/bench/episode.js';
import type { LiveBody } from '../src/body.js';

type Call = [name: string, input?: Record<string, unknown>];

/** Requests the same tool calls on every turn and records what it was sent. */
class ToolCaller extends Model {
  requests: Message[][] = [];
  constructor(private readonly calls: Call[], private readonly fail?: (n: number) => Error | undefined) { super(); }
  updateConfig() {}
  getConfig() { return { modelId: 'tool-caller' }; }
  async *stream(messages: Message[], _o?: StreamOptions): AsyncIterable<ModelStreamEvent> {
    this.requests.push(messages);
    const err = this.fail?.(this.requests.length);
    if (err) throw err;
    yield { type: 'modelMessageStartEvent', role: 'assistant' };
    for (const [i, [name, input]] of this.calls.entries()) {
      yield { type: 'modelContentBlockStartEvent', start: { type: 'toolUseStart', name, toolUseId: `${name}-${this.requests.length}-${i}` } };
      yield { type: 'modelContentBlockDeltaEvent', delta: { type: 'toolUseInputDelta', input: JSON.stringify(input ?? {}) } };
      yield { type: 'modelContentBlockStopEvent' };
    }
    if (!this.calls.length) {
      yield { type: 'modelContentBlockStartEvent' };
      yield { type: 'modelContentBlockDeltaEvent', delta: { type: 'textDelta', text: 'thinking' } };
      yield { type: 'modelContentBlockStopEvent' };
    }
    yield { type: 'modelMessageStopEvent', stopReason: this.calls.length ? 'toolUse' : 'endTurn' };
    yield { type: 'modelMetadataEvent', usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 }, metrics: { latencyMs: 1 } };
  }
}

const tool = (name: string, run: () => string) => new FunctionTool({ name, description: name, inputSchema: { type: 'object' }, callback: run }) as unknown as MountedTool;

/** The real Rig over the fake bot. `extra` tools go through the same budget as the bot's own. */
function rigWith(extra: MountedTool[] = []): Rig {
  const { bot } = fakeBot(new FakeWorld(), { position: [0, 64, 0], blockNames: ['stone', 'dirt'] });
  const rig = new Rig({ bot, onEachBot: (w: (b: unknown) => void) => w(bot), epoch: () => 0, retire: () => {} } as unknown as LiveBody, { rails: false });
  const budget = () => (rig as unknown as { budget: EpisodeBudget | null }).budget;
  (rig.tools as MountedTool[]).push(...budgetTools(extra, budget));
  return rig;
}

const episode = (kind: 'policy' | 'agent') => newEpisode({ run_id: 'r', arm: kind, kind, model_label: 'm', task: 'logs16', episode: 1, seed: '1', mc_version: 'x', brain_commit: null, strands_sdk: '1.24.0' });
const still = { now: () => 0 };
const one = { ...TASKS.logs16, maxSteps: 1 };

test('limits: both arm kinds derive one budget from the task; night is uncapped for both', () => {
  assert.deepEqual(limitsFor(TASKS.logs16, 7500), { actions: 80, modelCalls: 80, stateChars: 7500, wallS: 420 });
  assert.deepEqual(limitsFor(TASKS.night, 7500), { actions: null, modelCalls: null, stateChars: 7500, wallS: 660 });
  assert.equal(PROFILES.decider.stateChars, PROFILES.jev.stateChars);
  assert.equal(PROFILES.decider.historySteps, PROFILES.jev.historySteps);
  assert.equal(stateCharsCap({ BENCH_STATE_CHARS: '9000' }), 9000);
  for (const bad of ['lots', '1000']) assert.throws(() => stateCharsCap({ BENCH_STATE_CHARS: bad }), /BENCH_STATE_CHARS/);
});

test('every read-only name is a real tool, and every other mounted tool is charged', () => {
  const names = rigWith().tools.map((t) => t.toolSpec.name);
  for (const n of READ_ONLY_TOOLS) assert.ok(names.includes(n), n);
  const b = new EpisodeBudget({ actions: null, modelCalls: null, stateChars: 7500, wallS: 1 });
  for (const n of names) b.tryAction(n);
  assert.equal(b.actions, names.length - READ_ONLY_TOOLS.size);
});

test('agent: several tool calls in one turn are charged one by one and stop at the cap', async () => {
  let ran = 0;
  const rig = rigWith([tool('act', () => { ran += 1; return 'acted'; })]);
  const model = new ToolCaller([['act'], ['act'], ['act'], ['look_around'], ['act'], ['act'], ['act']]);
  const ep = episode('agent');
  await runAgent(ep, buildAgent(model, rig.tools, 'test'), one, rig, still);
  assert.equal(ran, 4, 'six acting calls in one turn, four allowed');
  assert.deepEqual([ep.actions_used, ep.actions_refused, ep.action_budget], [4, 2, 4]);
  assert.equal(model.requests.length, 1, 'no further model call once the actions are spent');
  assert.deepEqual([ep.budget_hit, ep.cap_hit, ep.steps], ['actions', 'steps', 1]);
});

test('policy: the same cap binds a macro-action part-way through its tool calls', async () => {
  class First extends DecisionModel {
    protected async _ask<const Q extends Record<string, Question>>(_s: DecisionInput, q: Q, _o: DecisionCallOptions): Promise<DecisionResult<Q>> {
      return { answers: { next_action: (q.next_action.choices as readonly string[])[0] } as never, metadata: { latencyMs: 1 } };
    }
  }
  const rig = rigWith();
  const ep = episode('policy');
  await runPolicy(ep, new First(), PROFILES.jev, one, rig, still, { wait: async () => {} });
  assert.deepEqual([ep.actions_used, ep.action_budget, ep.budget_hit], [4, 4, 'actions']);
  const acted = Object.entries(rig.toolCounts).filter(([n]) => !READ_ONLY_TOOLS.has(n)).reduce((t, [, c]) => t + c, 0);
  assert.equal(acted, 4, 'the body ran exactly the charged calls');
});

test('agent: answered model calls share the cap; reading the world is free but costs the call', async () => {
  const rig = rigWith();
  const ep = episode('agent');
  await runAgent(ep, buildAgent(new ToolCaller([['get_status']]), rig.tools, 'test'), one, rig, still);
  assert.deepEqual([ep.model_calls, ep.actions_used, ep.budget_hit], [4, 0, 'model_calls']);
});

test('agent: a turn that calls no tool still spends its model call, so a talking agent ends', async () => {
  const ep = episode('agent');
  await runAgent(ep, buildAgent(new ToolCaller([]), [], 'test'), one, rigWith(), still);
  assert.deepEqual([ep.model_calls, ep.steps, ep.budget_hit], [4, 4, 'model_calls']);
});

test('budgetedModel: a failed request is not charged as a model call', async () => {
  const budget = new EpisodeBudget({ actions: 4, modelCalls: 4, stateChars: 7500, wallS: 1 });
  const model = budgetedModel(new ToolCaller([], (n) => (n === 1 ? new ModelThrottledError('slow down') : undefined)), budget);
  const ask = async () => { for await (const _ of model.stream([new Message({ role: 'user', content: [new TextBlock('hi')] })])) { /* drain */ } };
  await assert.rejects(ask, /slow down/);
  assert.equal(budget.modelCalls, 0);
  await ask();
  assert.equal(budget.modelCalls, 1);
});

test('budgetTools: a refused call does not run by stream or by invoke', async () => {
  let ran = 0;
  const budget = new EpisodeBudget({ actions: 0, modelCalls: null, stateChars: 7500, wallS: 1 });
  const [t] = budgetTools([tool('act', () => { ran += 1; return 'acted'; })], () => budget);
  await assert.rejects(async () => t.invoke!({}), /was not run/);
  const r = await t.stream({ toolUse: { name: 'act', toolUseId: 'a', input: {} } } as never).next();
  assert.equal(r.done && r.value.status, 'error');
  assert.deepEqual([ran, budget.refused, budget.actions], [0, 2, 0]);
});

// ── the state cap ────────────────────────────────────────────────────────────

/** Every tool result answers a tool use in the message before it, and the request opens with a user prompt. */
function assertValid(messages: Message[]) {
  assert.equal(messages[0].role, 'user');
  assert.ok(!messages[0].content.some((b) => b.type === 'toolResultBlock'));
  messages.forEach((m, i) => {
    if (i) assert.notEqual(m.role, messages[i - 1].role, 'roles alternate');
    const results = m.content.flatMap((b) => (b.type === 'toolResultBlock' ? [b.toolUseId] : []));
    const uses = i ? messages[i - 1].content.flatMap((b) => (b.type === 'toolUseBlock' ? [b.toolUseId] : [])) : [];
    assert.deepEqual(results, uses);
  });
}

test('agent: every request the provider receives is within the shared state cap', async () => {
  const rig = rigWith([tool('act', () => 'x'.repeat(5_000))]);
  const model = new ToolCaller([['act'], ['act']]);
  const agent = buildAgent(model, rig.tools, 'test');
  const ep = episode('agent');
  await runAgent(ep, agent, { ...TASKS.logs16, maxSteps: 4 }, rig, still);
  assert.equal(model.requests.length, 8, '16 actions, two per call');
  for (const m of model.requests) { assert.ok(messageChars(m) <= 7_500, String(messageChars(m))); assertValid(m); }
  assert.ok(ep.state_chars_max! > 5_000 && ep.state_chars_max! <= ep.state_chars_budget!);
  assert.match(JSON.stringify(model.requests.at(-1)), /Collect 16 logs/, 'the goal survives trimming');
  assert.ok(messageChars(agent.messages) > 7_500, 'only the request is trimmed');
});

test('fitMessages: drops old steps, then old tool rounds, then clips; never splits a tool pair', () => {
  const prompt = (t: string) => new Message({ role: 'user', content: [new TextBlock(t)] });
  const round = (id: string, chars: number) => [
    new Message({ role: 'assistant', content: [new ToolUseBlock({ name: 'act', toolUseId: id, input: {} })] }),
    new Message({ role: 'user', content: [new ToolResultBlock({ toolUseId: id, status: 'success', content: [new TextBlock(id.repeat(chars))] })] }),
  ];
  const say = (t: string) => new Message({ role: 'assistant', content: [new TextBlock(t)] });
  const small = [prompt('p1'), say('ok')];
  assert.equal(fitMessages(small, 1_000), small);
  const steps = fitMessages([prompt('p1'), ...round('a', 900), say('ok'), prompt('p2'), ...round('b', 100)], 1_000);
  assert.deepEqual(steps[0].content.map((b) => (b as TextBlock).text), ['p2']);
  const rounds = fitMessages([prompt('p1'), ...round('a', 900), ...round('b', 100)], 1_000);
  assert.equal(rounds.length, 3);
  assertValid(rounds);
  const clipped = fitMessages([prompt('p1'), ...round('a', 5_000)], 1_000);
  assertValid(clipped);
  assert.ok(messageChars(clipped) <= 1_000 && messageChars(clipped) > 900, 'keeps as much as fits');
  assert.match(JSON.stringify(clipped), /\[clipped\]/);
});

test('policy: an oversized state with no history is trimmed under the cap, facts that matter last', () => {
  const near = (block: string, n: number) => Array.from({ length: n }, (_, i) => ({ position: { x: i, y: 64, z: i }, distance: i + 1, veinSize: 5, exposed: true, block }));
  const ob = {
    state: { pos: { x: 0, y: 64, z: 0 }, health: 20, food: 20, inv: Object.fromEntries(Array.from({ length: 60 }, (_, i) => [`some_long_item_name_${i}`, 64])), foodPortions: 0, timeOfDay: 1000, isDay: true, threats: [], counters: { toolCalls: 0, toolErrors: 0, deaths: 0, reconnects: 0 } },
    trees: near('oak_log', 40), stone: near('stone', 40), coal: [], iron: [], tables: [], furnaces: [], entities: [], drops: 0, standingOn: 'grass_block',
    events: Array.from({ length: 30 }, (_, i) => `${i} ${'e'.repeat(110)}`),
  } as unknown as Observation;
  const before = structuredClone(ob);
  const at = (stateChars: number) => decisionState('Collect 16 logs', ob, [], { action_cap: 80 }, { ...PROFILES.decider, stateChars });
  assert.ok(pyJson(at(1e9)).length > 7_500, 'over the cap before trimming');
  const s = at(7_500);
  assert.ok(pyJson(s).length <= 7_500);
  assert.equal(Object.keys(s.inventory as object).length, 60, 'the bag outlives old events');
  assert.equal((s.nearby as { trees: string[] }).trees.length, 40);
  const tight = at(1_000);
  assert.ok(pyJson(tight).length <= 1_000);
  assert.deepEqual([tight.goal, (tight.budget as { action_cap: number }).action_cap], ['Collect 16 logs', 80]);
  assert.throws(() => at(50), /cannot fit the shared 50-char cap/);
  assert.deepEqual(ob, before, 'the observation is not modified');
});

// ── options are world state, and share the cap ───────────────────────────────

/** A busy scene: every list full, so the options carry many positions and counts. */
function busyBody(): Body {
  const at = (block: string, n: number) => ({ position: { x: 10 + n, y: 64, z: -n }, distance: 4 + n, veinSize: 5 + n, exposed: true, block });
  const inv = { ...Object.fromEntries(Array.from({ length: 80 }, (_, i) => [`some_long_item_name_${i}`, 64])), stone_pickaxe: 1, oak_log: 9, cobblestone: 40, beef: 1 };
  return {
    state: () => ({ pos: { x: 0, y: 64, z: 0 }, health: 20, food: 10, inv, foodPortions: 1, timeOfDay: 1000, isDay: true, threats: [], counters: { toolCalls: 0, toolErrors: 0, deaths: 0, reconnects: 0 } }),
    call: async (tool, args = {}) => {
      const name = String(args.name);
      const data = tool === 'look_around' ? { entities: [{ name: 'zombie', distance: 9, position: { x: 9, y: 64, z: 0 } }, { name: 'cow', distance: 5, position: { x: 5, y: 64, z: 0 } }], standingOn: 'grass_block' }
        : name.includes('oak_log') ? [at('oak_log', 1), at('oak_log', 2)] : name.includes('coal_ore') ? [at('coal_ore', 3), at('iron_ore', 4)] : name.includes('stone') ? [at('stone', 5)] : [];
      return { ok: true, text: '', data };
    },
    blocks: () => [], stats: async () => ({ crafted: {} }), drainEvents: () => [], setBusy: () => {}, setBudget: () => {},
  };
}

test('policy: the request on the wire, options included, is within the state cap', async () => {
  let wire: { state: string; questions: { next_action: { criteria: Record<string, string> } } } | undefined;
  const fetch = (async (_url: unknown, init: { body: string }) => {
    wire = JSON.parse(init.body);
    const ids = Object.keys(wire!.questions.next_action.criteria);
    return new Response(JSON.stringify({ model: 'm', answers: { next_action: { type: 'choice', choice: 'wait', probabilities: Object.fromEntries(ids.map((i) => [i, i === 'wait' ? 1 : 0])), confidence: 1 } } }), { headers: { 'content-type': 'application/json' } });
  }) as unknown as typeof globalThis.fetch;
  const cap = 4_000;
  const brain = new PolicyBrain(new SelfHostedDecisionModel({ baseUrl: 'http://h', fetch }), busyBody(), 'Collect 16 logs', { profile: { ...PROFILES.decider, stateChars: cap }, wait: async () => {} });
  const d = await brain.step();
  const options = pyJson(wire!.questions.next_action.criteria).length;
  const state = pyJson(JSON.parse(wire!.state)).length;
  assert.match(JSON.stringify(wire!.questions), /oak_log tree \(6 logs\) at \(11, 64, -1\)/, 'options carry world facts');
  assert.ok(options > 1_000);
  assert.ok(state + options <= cap, `${state} + ${options}`);
  assert.deepEqual([d.stateChars, d.optionChars], [state, options], 'what is recorded is what was sent');
});

test('policy: options folded into the question text share the same cap', async () => {
  let sent: { state: string; question: string } | undefined;
  class Capture extends DecisionModel {
    protected async _ask<const Q extends Record<string, Question>>(state: DecisionInput, q: Q, _o: DecisionCallOptions): Promise<DecisionResult<Q>> {
      sent = { state: state as string, question: q.next_action.question };
      return { answers: { next_action: 'wait' } as never, metadata: { latencyMs: 1 } };
    }
  }
  const cap = 4_000;
  await new PolicyBrain(new Capture(), busyBody(), 'Collect 16 logs', { profile: { ...PROFILES.jev, stateChars: cap }, wait: async () => {} }).step();
  assert.match(sent!.question, /oak_log tree \(6 logs\)/);
  assert.ok(pyJson(JSON.parse(sent!.state)).length + sent!.question.length - INSTRUCTION.length <= cap);
});

// ── the deadline ─────────────────────────────────────────────────────────────

/** Answers every question with its first option, after `before` has run. */
class Answers extends DecisionModel {
  constructor(private readonly before: () => void = () => {}, private readonly pick?: string) { super(); }
  protected async _ask<const Q extends Record<string, Question>>(_s: DecisionInput, q: Q, _o: DecisionCallOptions): Promise<DecisionResult<Q>> {
    this.before();
    return { answers: { next_action: this.pick ?? (q.next_action.choices as readonly string[])[0] } as never, metadata: { latencyMs: 1 } };
  }
}

const acted = (rig: Rig) => Object.keys(rig.toolCounts).filter((n) => !READ_ONLY_TOOLS.has(n));

test('policy: an answer that arrives after the deadline runs nothing', async () => {
  const rig = rigWith();
  const c = new AbortController();
  const ep = episode('policy');
  await runPolicy(ep, new Answers(() => c.abort()), PROFILES.decider, TASKS.logs16, rig, still, { wait: async () => {}, timeoutSignal: () => c.signal });
  assert.deepEqual(acted(rig), []);
  assert.deepEqual([ep.steps, ep.actions_used, ep.actions_refused, ep.budget_hit], [0, 0, 0, 'wall']);
  assert.deepEqual(ep.provider_errors, {});
  assert.equal(ep.latency_p50_ms !== null, true, 'the call was answered, so its latency counts');
  assert.match(String(ep.decisions[0].check), /after the episode wall deadline/);
});

test('policy: the clock alone stops a late answer, when the signal timer has not fired', async () => {
  const rig = rigWith();
  const clock = { t: 0, now() { return this.t; } };
  await runPolicy(episode('policy'), new Answers(() => { clock.t = 421; }), PROFILES.decider, TASKS.logs16, rig, clock, { wait: async () => {}, timeoutSignal: () => new AbortController().signal });
  assert.deepEqual(acted(rig), []);
});

test('policy: a deadline between the tool calls of one action stops the rest', async () => {
  const c = new AbortController();
  const ran: string[] = [];
  const body = busyBody();
  const call = body.call.bind(body);
  body.call = async (tool, args) => {
    if (READ_ONLY_TOOLS.has(tool)) return call(tool, args);
    ran.push(tool);
    if (tool === 'dig_vein') c.abort();
    return { ok: true, text: 'ok', data: null };
  };
  const ep = episode('policy');
  await runPolicy(ep, new Answers(undefined, 'fell_tree_0'), PROFILES.decider, TASKS.logs16, body, still, { wait: async () => {}, timeoutSignal: () => c.signal });
  assert.deepEqual(ran, ['dig_vein'], 'collect_ground_items never started');
  assert.deepEqual([ep.steps, ep.budget_hit], [1, 'wall'], 'the action that ran is still a step');
});

/** One policy episode on the real Rig, capped at 2 s, that picks `action` at 1.999 s. `at` sees every tool call before it is dispatched. */
async function pickedInTime(action: string, by: 'signal' | 'clock', at: (tool: string, args: Record<string, unknown>, expire: () => void, ran: string[]) => void, wait: (expire: () => void) => void = () => {}) {
  const rig = rigWith();
  const c = new AbortController();
  const clock = { t: 0, now() { return this.t; } };
  // 'clock': the time is up, but the signal's timer has not fired.
  const expire = () => { if (by === 'signal') c.abort(new DOMException('timeout', 'TimeoutError')); else clock.t = 2.001; };
  const state = rig.state.bind(rig);
  rig.state = () => ({ ...state(), inv: { crafting_table: 1 } });
  const ran: string[] = [];
  const call = rig.call.bind(rig);
  rig.call = async (tool, args = {}) => {
    if (clock.t > 0) at(tool, args, expire, ran);
    const out = await call(tool, args);
    if (!READ_ONLY_TOOLS.has(tool) && !out.notRun) ran.push(tool);
    return out;
  };
  const ep = episode('policy');
  await runPolicy(ep, new Answers(() => { clock.t = 1.999; }, action), PROFILES.decider, capped('logs16', 2), rig, clock, { wait: async () => wait(expire), timeoutSignal: () => c.signal });
  return { ep, ran };
}

for (const by of ['signal', 'clock'] as const) {
  for (const action of ['explore_north', 'place_crafting_table', 'wait']) {
    for (const [where, first] of [['while checking the world first', (tool: string) => READ_ONLY_TOOLS.has(tool)], ['as the first tool is dispatched', (tool: string) => !READ_ONLY_TOOLS.has(tool)]] as const) {
      test(`policy: ${action} stopped by the ${by} ${where} is an answered call, not a step`, async () => {
        const { ep, ran } = await pickedInTime(action, by, (tool, _args, expire) => { if (first(tool)) expire(); });
        assert.deepEqual(ran, []);
        assert.deepEqual([ep.steps, ep.actions_used, ep.actions, ep.budget_hit], [0, 0, ['timeout:no_effect'], 'wall']);
        assert.deepEqual([ep.model_calls, ep.call_latencies_ms.length, ep.provider_errors, ep.error], [1, 1, {}, null]);
        assert.ok(String(ep.decisions[0].check).includes(`'${action}' was chosen in time`));
      });
    }
  }

  test(`policy: an action interrupted by the ${by} after a tool started is still a step`, async () => {
    // The first spot fails, and the time is over before the second is dispatched.
    const place = await pickedInTime('place_crafting_table', by, (_tool, _args, expire, ran) => { if (ran.length === 1) expire(); });
    assert.deepEqual(place.ran, ['place_block']);
    // stop_moving ran, and the time is over during the wait that follows it.
    const wait = await pickedInTime('wait', by, () => {}, (expire) => expire());
    assert.deepEqual(wait.ran, ['stop_moving']);
    for (const [action, { ep }] of Object.entries({ place_crafting_table: place, wait })) {
      assert.deepEqual([ep.steps, ep.actions_used, ep.model_calls, ep.budget_hit], [1, 1, 1, 'wall'], action);
      assert.match(ep.actions[0], new RegExp(`^${action}:`));
    }
  });

  // 0.25 of a step is one model call: the turn then ends at that limit instead of being cancelled.
  // Middleware is the last thing the SDK runs before the tool itself, after every hook.
  for (const maxSteps of [20, 0.25]) for (const name of ['stop_moving', 'get_status']) for (const where of ['before the tool hooks', 'after the tool hooks']) {
    test(`agent: ${name} stopped by the ${by} ${where} is an answered call, not a step (${maxSteps * 4} calls allowed)`, async () => {
      const rig = rigWith();
      const c = new AbortController();
      const clock = { t: 0, now() { return this.t; } };
      const agent = buildAgent(new ToolCaller([[name]], () => { clock.t = 1.999; return undefined; }), rig.tools, 'test');
      const expire = () => { if (by === 'signal') c.abort(); else clock.t = 2.001; };
      if (where === 'before the tool hooks') agent.addHook(BeforeToolsEvent, expire);
      else agent.addMiddleware(ExecuteToolStage.Input, async (ctx) => { expire(); return ctx; });
      const ep = episode('agent');
      await runAgent(ep, agent, { ...capped('logs16', 2), maxSteps }, rig, clock, { timeoutSignal: () => c.signal });
      assert.deepEqual(rig.toolCounts, {});
      assert.deepEqual([ep.steps, ep.actions_used, ep.model_calls, ep.call_latencies_ms.length, ep.provider_errors, ep.error], [0, 0, 1, 1, {}, null]);
    });
  }
}

for (const by of ['signal', 'clock'] as const) for (const path of ['stream', 'invoke'] as const) for (const name of ['act', 'get_status']) {
  test(`budgetTools: ${name} by ${path} starts before the ${by} deadline or not at all`, async () => {
    const c = new AbortController();
    let late = false;
    const expire = () => { if (by === 'signal') c.abort(); else late = true; };
    const budget = new EpisodeBudget({ actions: null, modelCalls: null, stateChars: 7500, wallS: 1 });
    budget.bindDeadline(c.signal, () => late);
    const counters = { toolCalls: 0, toolErrors: 0 };
    let ran = 0;
    // The time runs out while the first call is running.
    const [t] = budgetTools(countingTools([tool(name, () => { ran += 1; expire(); return 'done'; })], counters, {}), () => budget);
    const call = async () => {
      if (path === 'invoke') return String(await t.invoke!({}));
      const r = await t.stream({ toolUse: { name, toolUseId: 'a', input: {} } } as never).next();
      return JSON.stringify(r.value);
    };
    await call().catch(() => undefined);
    assert.deepEqual([ran, counters.toolCalls], [1, 1], 'a call that started counts');
    assert.match(await call().catch(String), /time is over: .* was not run/);
    assert.deepEqual([ran, counters.toolCalls], [1, 1], 'a late call neither runs nor counts');
    assert.deepEqual([budget.actions, budget.refused], name === 'act' ? [1, 1] : [0, 0]);
  });
}

test('rig: after the deadline a model cannot read the world with its tools, but the harness can', async () => {
  const rig = rigWith();
  const budget = new EpisodeBudget(limitsFor(TASKS.logs16));
  budget.bindDeadline(AbortSignal.abort(), () => true);
  rig.setBudget(budget);
  for (const name of READ_ONLY_TOOLS) {
    const t = rig.tools.find((x) => x.toolSpec.name === name)!;
    const r = await t.stream({ toolUse: { name, toolUseId: 'a', input: {} } } as never).next();
    assert.match(JSON.stringify(r.value), /was not run/, name);
  }
  assert.deepEqual(rig.toolCounts, {});
  assert.match((await rig.call('find_blocks', { name: 'stone', maxDistance: 4, count: 1 })).text, /No 'stone' found/);
  assert.deepEqual(rig.toolCounts, { find_blocks: 1 });
});

test('agent: a turn interrupted after a read-only tool ran is still a step', async () => {
  const rig = rigWith();
  const clock = { t: 0, now() { return this.t; } };
  const agent = buildAgent(new ToolCaller([['get_status']]), rig.tools, 'test');
  agent.addHook(AfterToolCallEvent, () => { clock.t = 2.001; });
  const ep = episode('agent');
  await runAgent(ep, agent, capped('logs16', 2), rig, clock, { timeoutSignal: never });
  assert.deepEqual([rig.toolCounts, ep.steps, ep.actions_used, ep.model_calls, ep.budget_hit], [{ get_status: 1 }, 1, 0, 1, 'wall']);
});

test('waiting stops at the deadline', async () => {
  const c = new AbortController();
  setTimeout(() => c.abort(), 5);
  const t0 = Date.now();
  await sleep(10_000, c.signal);
  await sleep(10_000, c.signal);
  assert.ok(Date.now() - t0 < 2_000);
});

test('a tool still running at the deadline is not waited for: rig.call and the real SDK Agent', async () => {
  const hang = () => tool('hang', (() => new Promise(() => {})) as never);
  const soon = () => { const c = new AbortController(); setTimeout(() => c.abort(), 20); return c.signal; };
  const direct = rigWith([hang()]);
  const budget = new EpisodeBudget(limitsFor(TASKS.logs16));
  budget.bindDeadline(soon(), () => false);
  direct.setBudget(budget);
  const out = await direct.call('hang');
  assert.equal(out.ok, false);
  assert.match(out.text, /cancelled|ran out while 'hang' was running/);
  assert.equal((await direct.call('get_status')).text.includes('episode time'), false, 'the world can still be read for the verdict');
  assert.match((await direct.call('stop_moving')).text, /time is over|cancelled/);

  const rig = rigWith([hang()]);
  const ep = episode('agent');
  await runAgent(ep, buildAgent(new ToolCaller([['hang']]), rig.tools, 'test'), TASKS.logs16, rig, still, { timeoutSignal: soon });
  assert.deepEqual([ep.budget_hit, ep.actions_used], ['wall', 1]);
});

// ── server statistics ────────────────────────────────────────────────────────

test('statistics: crafted counts are absolute, and unlisted items keep their value', () => {
  const s = { crafted: {} };
  const name = (id: number) => ({ 332: 'crafting_table', 913: 'wooden_pickaxe' })[id];
  applyStatistics(s, { entries: [{ categoryId: 2, statisticId: 332, value: 1 }, { categoryId: 8, statisticId: 332, value: 99 }] }, name);
  assert.deepEqual(s, { crafted: {} }, 'a found table that was placed is not a crafted one');
  applyStatistics(s, { entries: [{ categoryId: 1, statisticId: 332, value: 2 }, { categoryId: 1, statisticId: 5, value: 1 }] }, name);
  applyStatistics(s, { entries: [] }, name);
  assert.deepEqual(s, { crafted: { crafting_table: 2 } });
});

/** A Rig whose connection answers statistics requests only when told to. */
async function rigWithServer() {
  const { EventEmitter } = await import('node:events');
  const { bot } = fakeBot(new FakeWorld(), { position: [0, 64, 0], blockNames: ['stone'] });
  const writes: unknown[] = [];
  const connect = () => {
    const client = Object.assign(new EventEmitter(), { write: (name: string, data: unknown) => { writes.push([name, data]); } });
    Object.assign(bot, { _client: client });
    return client;
  };
  let client = connect();
  (bot as unknown as { registry: { items: Record<number, { name: string }> } }).registry.items[7] = { name: 'crafting_table' };
  let reconnect!: () => void;
  const rig = new Rig({ bot, onEachBot: (w: (b: unknown) => void) => { w(bot); reconnect = () => { client = connect(); w(bot); }; }, epoch: () => 0, retire: () => {} } as unknown as LiveBody, { rails: false });
  return { rig, writes, reconnect, answer: (value: number) => client.emit('statistics', { entries: [{ categoryId: 1, statisticId: 7, value }] }) };
}

test('rig.stats: each request gets its own answer, in order, and no answer is null', async () => {
  const { rig, writes, reconnect, answer } = await rigWithServer();
  const [first, second] = [rig.stats(), rig.stats()];
  answer(1);
  answer(2);
  assert.deepEqual([(await first)!.crafted, (await second)!.crafted], [{ crafting_table: 1 }, { crafting_table: 2 }]);
  assert.deepEqual(writes[0], ['client_command', { actionId: 1 }]);
  assert.equal(await rig.stats(10), null, 'no answer is not an old answer');
  const next = rig.stats();
  answer(3); // belongs to the request that timed out
  answer(4);
  assert.deepEqual((await next)!.crafted, { crafting_table: 4 });
  const lost = rig.stats();
  reconnect();
  const fresh = rig.stats();
  answer(5);
  assert.equal(await lost, null, 'a dropped connection never answers');
  assert.deepEqual((await fresh)?.crafted, { crafting_table: 5 }, 'and its requests do not take the new one\'s answers');
});

// ── the goal counts from when the world showed it ────────────────────────────

/** A body whose bag and clock the test sets. Every statistics request costs `delay` of clock time. */
function slowServer(delay: number, o: { silent?: boolean } = {}) {
  const w = { t: 0, inv: {} as Record<string, number>, crafted: {} as Record<string, number>, asked: 0 };
  const base = busyBody();
  const body: Body = {
    ...base,
    state: () => ({ ...base.state(), inv: { ...w.inv } }),
    stats: async () => { w.asked += 1; const then = { ...w.crafted }; w.t += delay; return o.silent ? null : { crafted: then }; },
  };
  return { w, body, clock: { now: () => w.t } };
}

const capped = (id: string, maxWallS: number) => ({ ...TASKS[id], maxWallS });
const never = () => new AbortController().signal;

for (const [when, success] of [[1.75, true], [2.25, false]] as const) {
  test(`policy: a goal reached at ${when} s of 2 s ${success ? 'counts' : 'does not count'}, however slow the checking is`, async () => {
    const { w, body, clock } = slowServer(5);
    const call = body.call.bind(body);
    body.call = async (tool, args) => { if (tool === 'dig_vein') { w.t = when; w.inv = { oak_log: 16 }; } return call(tool, args); };
    const ep = episode('policy');
    await runPolicy(ep, new Answers(undefined, 'fell_tree_0'), PROFILES.decider, capped('logs16', 2), body, clock, { wait: async () => {}, timeoutSignal: never });
    assert.equal(ep.success, success);
    assert.deepEqual([ep.progress, ep.time_to_goal_s], [1, success ? 1.8 : null]);
    assert.equal(ep.budget_hit, success ? null : 'wall');
    assert.equal(w.asked, 0, 'logs16 never asks the server for crafting counts');
  });

  test(`agent: a goal reached at ${when} s of 2 s ${success ? 'counts' : 'does not count'}, though the turn ends later`, async () => {
    const clock = { t: 0, now() { return this.t; } };
    const rig = rigWith([tool('act', () => { clock.t = when; inv.oak_log = 16; return 'acted'; })]);
    const inv: Record<string, number> = {};
    const state = rig.state.bind(rig);
    rig.state = () => ({ ...state(), inv: { ...inv } });
    const model = new ToolCaller([['act']], (n) => { if (n === 2) clock.t = 3; return undefined; });
    const ep = episode('agent');
    await runAgent(ep, buildAgent(model, rig.tools, 'test'), capped('logs16', 2), rig, clock, { timeoutSignal: never });
    assert.deepEqual([ep.success, ep.time_to_goal_s], [success, success ? 1.8 : null]);
  });
}

const BOTH = { crafting_table: 1, wooden_pickaxe: 1 };

/**
 * A server on its own virtual clock. It works through its queue in order: a craft
 * or a statistics request takes effect when it is HANDLED, and an answer lands
 * some time after that. `until(t)` plays everything that falls due on the way,
 * so time passes for the brain and the server together, whoever is waiting.
 */
function virtualServer() {
  const due: Array<{ at: number; run: () => void }> = [];
  const crafted: Record<string, number> = {};
  const w = {
    t: 0,
    asked: 0,
    /** Seconds from the n-th request to its handling, and from there to its arrival. */
    delay: (_n: number): [handled: number, delivered: number] => [0, 0],
    at(at: number, run: () => void) { due.push({ at, run }); due.sort((a, b) => a.at - b.at); },
    craft(item: string, at: number) { w.at(at, () => { crafted[item] = 1; }); },
    stats: () => new Promise<{ crafted: Record<string, number> }>((resolve) => {
      const [handled, delivered] = w.delay(++w.asked);
      w.at(w.t + handled, () => { const then = { ...crafted }; w.at(w.t + delivered, () => resolve({ crafted: then })); });
    }),
    async until(t: number) {
      for (;;) {
        while (due.length && due[0].at <= t) { const e = due.shift()!; w.t = Math.max(w.t, e.at); e.run(); }
        await new Promise((r) => setImmediate(r)); // let whoever was waiting react at this moment
        if (!due.length || due[0].at > t) break;
      }
      w.t = Math.max(w.t, t);
    },
  };
  return w;
}

for (const [when, handled, delivered, reachedAt, unverified] of [
  ['counted and answered in time, slowly', 0.05, 0.1, 1.9, false],
  ['counted in time, answered after the deadline', 0.05, 0.45, null, true],
  ['asked in time, but crafted and counted after the deadline', 0.5, 0, null, true],
] as const) {
  test(`wood_tools: ${when}: ${reachedAt === null ? 'unverified, never a success' : 'a success'}`, async () => {
    const w = virtualServer();
    const goal = new GoalWatch(capped('wood_tools', 2), { state: busyBody().state, stats: w.stats }, () => w.t);
    await w.until(1.7);
    w.craft('crafting_table', 1.75 + handled); // queued ahead of the request, handled with it
    w.craft('wooden_pickaxe', 1.75 + handled);
    await w.until(1.75);
    w.delay = () => [handled, delivered];
    goal.sample();
    await w.until(2.5);
    w.delay = () => [0, 0];
    const settled = goal.settle();
    await w.until(2.6);
    await settled;
    goal.stop();
    assert.deepEqual([goal.reachedAt === null ? null : +goal.reachedAt.toFixed(2), goal.unverified], [reachedAt, unverified]);
  });
}

test('wood_tools: crafted after the deadline is a miss', async () => {
  const late = slowServer(0);
  const missed = new GoalWatch(capped('wood_tools', 2), late.body, () => late.w.t);
  late.w.t = 2.5;
  late.w.crafted = BOTH;
  await missed.settle();
  missed.stop();
  assert.deepEqual([missed.reachedAt, missed.unverified], [null, false]);
});

/**
 * One wood_tools episode of either arm on the virtual server, capped at 2 s. Each
 * acting call takes 0.9 s; the first crafts the table, the second the pickaxe.
 */
async function craftEpisode(kind: 'policy' | 'agent', delay: (n: number) => [number, number], o: { think?: number; t?: TestContext } = {}) {
  const w = virtualServer();
  o.t?.mock.method(performance, 'now', () => w.t * 1_000); // model calls are timed on the same clock
  w.delay = delay;
  const items = ['crafting_table', 'wooden_pickaxe'];
  const ran: string[] = [];
  const act = async () => { await w.until(w.t + 0.9); const item = items.shift() ?? 'extra'; ran.push(item); w.craft(item, w.t); await w.until(w.t); return 'acted'; };
  const think = async () => { if (ran.length === 2) await w.until(w.t + (o.think ?? 0)); };
  const task = capped('wood_tools', 2);
  const clock = { now: () => w.t };
  const ep = episode(kind);
  // The end of the episode may wait for answers: keep time moving while it does.
  const idle = setInterval(() => { void w.until(w.t + 0.05); }, 20);
  try {
    if (kind === 'policy') {
      const body = { ...busyBody(), stats: w.stats };
      const call = body.call.bind(body);
      body.call = async (tool, args) => { if (tool === 'dig_vein') await act(); return call(tool, args); };
      class Thinks extends Answers {
        protected override async _ask<const Q extends Record<string, Question>>(s: DecisionInput, q: Q, c: DecisionCallOptions): Promise<DecisionResult<Q>> { await think(); c.cancelSignal?.throwIfAborted(); return super._ask(s, q, c); }
      }
      await runPolicy(ep, new Thinks(undefined, 'fell_tree_0'), PROFILES.decider, task, body, clock, { wait: async () => {}, timeoutSignal: never });
    } else {
      const rig = rigWith([tool('act', act as never)]);
      rig.stats = w.stats as never;
      // One acting call per turn, then a closing answer: the next act needs a new turn.
      const model = new ToolCaller([['act']]);
      const talk = new ToolCaller([]);
      const stream = model.stream.bind(model);
      model.stream = async function* (m, opts) {
        if (m.at(-1)!.content.some((b) => b.type === 'toolResultBlock')) { yield* talk.stream(m, opts); return; }
        await think();
        yield* stream(m, opts);
      };
      await runAgent(ep, buildAgent(model, rig.tools, 'test'), task, rig, clock, { timeoutSignal: never });
    }
  } finally { clearInterval(idle); }
  return { ran, ep };
}

for (const kind of ['policy', 'agent'] as const) {
  test(`${kind}: a slow answer that settles nothing costs no play time`, async () => {
    const outcome = async (slow: number) => {
      // Requests made up to the first craft get their answers late, the rest at once.
      const table = kind === 'policy' ? 2 : 3;
      const { ran, ep } = await craftEpisode(kind, (n) => [0, n > 1 && n <= table ? slow : 0]);
      return { ran, success: ep.success, steps: ep.steps, goal: ep.time_to_goal_s, loop: ep.loop_s, hit: ep.budget_hit, error: ep.error };
    };
    const prompt = await outcome(0);
    assert.deepEqual(prompt, { ran: ['crafting_table', 'wooden_pickaxe'], success: true, steps: 2, goal: 1.8, loop: 1.8, hit: null, error: null });
    assert.deepEqual(await outcome(0.75), prompt, 'same actions, same result');
  });

  test(`${kind}: an answer that straddles the deadline is infrastructure, and waiting for it is not loop time`, async () => {
    const { ran, ep } = await craftEpisode(kind, (n) => [0, n > 1 ? 0.75 : 0], { think: 0.3 });
    assert.deepEqual(ran, ['crafting_table', 'wooden_pickaxe']);
    assert.deepEqual([ep.success, ep.time_to_goal_s], [false, null]);
    assert.match(ep.error!, /VerificationUnavailable/);
    assert.ok(ep.loop_s! < 2.3, String(ep.loop_s));
  });

  test(`${kind}: proof that arrives during the next step ends it, and the step is not counted`, async (t) => {
    const { ran, ep } = await craftEpisode(kind, (n) => [0, n > 1 ? 0.1 : 0], { think: 0.15, t });
    assert.deepEqual(ran, ['crafting_table', 'wooden_pickaxe'], 'nothing is done after the goal');
    assert.deepEqual([ep.success, ep.steps, ep.time_to_goal_s, ep.error], [true, 2, 1.9, null]);
    assert.deepEqual(ep.provider_errors, {});
    if (kind === 'policy') assert.equal(ep.decisions.length, 2);
    // Two steps are two calls for a policy and four for an agent. The last call was sent and then cancelled.
    assert.deepEqual(ep.call_latencies_ms, [...Array(kind === 'policy' ? 2 : 4).fill(0), 150]);
    assert.deepEqual([ep.model_calls, ep.decide_s], [ep.call_latencies_ms.length, 0.15], 'the same wait is the same decision time for both arms');
  });
}

// ── what the latency numbers cover ───────────────────────────────────────────

/** What becomes of a request 100 ms after it was sent. */
const OUTCOMES: Record<string, (deadline: AbortController) => void> = {
  answered: () => {},
  'failed by the provider': () => { throw new ModelThrottledError('slow down'); },
  'cancelled at the deadline': (deadline) => { deadline.abort(new DOMException('timeout', 'TimeoutError')); throw deadline.signal.reason; },
};

for (const kind of ['policy', 'agent'] as const) {
  for (const [outcome, end] of Object.entries(OUTCOMES)) {
    test(`${kind}: every request ${outcome} is timed`, async (t) => {
      let ms = 0;
      let sent = 0;
      t.mock.method(performance, 'now', () => ms);
      const deadline = new AbortController();
      const request = () => { sent += 1; ms += 100; end(deadline); };
      const ep = episode(kind);
      const timeoutSignal = () => deadline.signal;
      if (kind === 'policy') await runPolicy(ep, new Answers(request), PROFILES.decider, one, rigWith(), still, { wait: async () => {}, timeoutSignal });
      // Without the SDK's own throttle retries: they wait for seconds, and a policy arm has none.
      else await runAgent(ep, new Agent({ model: new ToolCaller([], () => { request(); return undefined; }), printer: false, retryStrategy: null }), one, rigWith(), still, { timeoutSignal });
      assert.ok(sent > 0);
      assert.deepEqual(ep.call_latencies_ms, Array(sent).fill(100));
      assert.deepEqual([ep.model_calls, ep.decide_s, ep.latency_p50_ms, ep.latency_p95_ms], [sent, sent / 10, 100, 100]);
      const failed = outcome === 'failed by the provider';
      assert.deepEqual([ep.provider_errors, ep.throttles], failed ? [{ ModelThrottledError: 1 }, 1] : [{}, 0]);
    });
  }

  for (const by of ['signal', 'clock'] as const) test(`${kind}: a request is not sent, and is not a call, once the ${by} says the time is over`, async () => {
    const deadline = new AbortController();
    const clock = { t: 0, now() { return this.t; } };
    // 'clock': the time is up, but the signal's timer has not fired.
    const cancel = () => { if (by === 'signal') deadline.abort(new DOMException('timeout', 'TimeoutError')); else clock.t = one.maxWallS + 0.001; };
    let sent = 0;
    const ep = episode(kind);
    const rig = rigWith();
    const timeoutSignal = () => deadline.signal;
    if (kind === 'policy') {
      const call = rig.call.bind(rig);
      rig.call = async (name, args) => { cancel(); return call(name, args); }; // while it looks around
      await runPolicy(ep, new Answers(() => { sent += 1; }), PROFILES.decider, one, rig, clock, { wait: async () => {}, timeoutSignal });
    } else {
      const agent = buildAgent(new ToolCaller([], () => { sent += 1; return undefined; }), [], 'test');
      agent.addHook(BeforeModelCallEvent, cancel);
      await runAgent(ep, agent, one, rig, clock, { timeoutSignal });
    }
    assert.deepEqual([sent, ep.model_calls, ep.call_latencies_ms, ep.decide_s, ep.latency_p95_ms], [0, 0, [], 0, null]);
    assert.deepEqual([ep.provider_errors, ep.error_samples, ep.budget_hit], [{}, {}, 'wall']);
    assert.deepEqual([ep.steps, ep.state_chars_max, ep.error], [0, 0, null]);
  });

  test(`${kind}: a throttle is counted even if the deadline comes before a retry could`, async () => {
    const deadline = new AbortController();
    const throttle = () => new ModelThrottledError('slow down');
    const ep = episode(kind);
    const timeoutSignal = () => deadline.signal;
    if (kind === 'policy') await runPolicy(ep, new Answers(() => { throw throttle(); }), PROFILES.decider, one, rigWith(), still, { wait: async () => {}, timeoutSignal });
    else {
      // The deadline arrives while the SDK waits to try again.
      const retryStrategy = new DefaultModelRetryStrategy({ backoff: { nextDelay: () => { setTimeout(() => deadline.abort(), 5); return 60_000; } } });
      await runAgent(ep, new Agent({ model: new ToolCaller([], throttle), printer: false, retryStrategy }), one, rigWith(), still, { timeoutSignal });
    }
    assert.deepEqual([ep.model_calls, ep.provider_errors, ep.throttles], [1, { ModelThrottledError: 1 }, 1]);
    assert.equal(ep.steps, 0);
    assert.match(ep.error_samples.ModelThrottledError, /slow down/);
    // What ended the episode differs: a policy arm has no retry, so its first failure is final.
    assert.equal(ep.budget_hit, kind === 'policy' ? null : 'wall');
  });
}

test('agent: a retry is not sent once the clock is past the deadline, though the signal has not fired', async () => {
  const clock = { t: 0, now() { return this.t; } };
  const model = new ToolCaller([], () => new ModelThrottledError('slow down'));
  const retryStrategy = new DefaultModelRetryStrategy({ backoff: { nextDelay: () => { clock.t = one.maxWallS; return 0; } } });
  const ep = episode('agent');
  await runAgent(ep, new Agent({ model, printer: false, retryStrategy }), one, rigWith(), clock, { timeoutSignal: never });
  assert.equal(model.requests.length, 1);
  assert.deepEqual([ep.model_calls, ep.throttles, ep.provider_errors, ep.steps, ep.budget_hit], [1, 1, { ModelThrottledError: 1 }, 0, 'wall']);
});

test('agent: a turn whose tool uses up the time keeps its step and sends nothing more', async () => {
  const clock = { t: 0, now() { return this.t; } };
  const rig = rigWith();
  const model = new ToolCaller([['stop_moving']]);
  const ep = episode('agent');
  const agent = buildAgent(model, rig.tools, 'test');
  agent.addHook(AfterToolsEvent, () => { clock.t = TASKS.logs16.maxWallS; });
  await runAgent(ep, agent, TASKS.logs16, rig, clock, { timeoutSignal: never });
  assert.equal(model.requests.length, 1);
  assert.deepEqual([ep.model_calls, ep.actions_used, ep.steps, ep.provider_errors, ep.budget_hit], [1, 1, 1, {}, 'wall']);
});

test('agent: the pause before an SDK throttle retry is not model time', async (t) => {
  let ms = 0;
  t.mock.method(performance, 'now', () => ms);
  const model = new ToolCaller([], (n) => { ms += 100; return n === 1 ? new ModelThrottledError('slow down') : undefined; });
  const retryStrategy = new DefaultModelRetryStrategy({ backoff: { nextDelay: () => { ms += 4_000; return 0; } } });
  const ep = episode('agent');
  await runAgent(ep, new Agent({ model, printer: false, retryStrategy }), one, rigWith(), still);
  assert.equal(ms, 4_500, 'one failed request, one pause, four answers');
  assert.deepEqual([ep.call_latencies_ms, ep.decide_s, ep.throttles], [Array(5).fill(100), 0.5, 1]);
});

test('policy: placing a table is checked from the spots around the body, without asking the server', async () => {
  const body = busyBody();
  let asked = 0;
  body.stats = async () => { asked += 1; return null; };
  const state = body.state();
  body.state = () => ({ ...state, inv: { crafting_table: 1 } });
  const world = new Map<string, string>();
  const at = (p: { x: number; y: number; z: number }) => `${p.x},${p.y},${p.z}`;
  body.blocks = (ps) => ps.map((p) => ({ ...p, name: world.get(at(p)) ?? 'air', solid: false }));
  const call = body.call.bind(body);
  let works = true;
  body.call = async (tool, args = {}) => {
    if (tool !== 'place_block') return call(tool, args);
    if (args.x === 1 && args.z === 0) return { ok: false, text: 'occupied', data: null };
    if (works) world.set(at(args as never), 'crafting_table');
    return { ok: true, text: 'Placed crafting_table.', data: null };
  };
  const brain = new PolicyBrain(new Answers(undefined, 'place_crafting_table'), body, 'g', { profile: PROFILES.decider, wait: async () => {} });
  assert.equal((await brain.step()).verdict, 'done');
  assert.deepEqual([...world.keys()], ['-1,64,0']);
  works = false;
  assert.equal((await brain.step()).verdict, 'no_effect', 'the tool said so, but no spot changed');
  assert.equal(asked, 0);
});

test('wood_tools: a server that does not answer is infrastructure, not a miss', async () => {
  const { body, clock } = slowServer(1, { silent: true });
  const ep = episode('policy');
  await runPolicy(ep, new Answers(undefined, 'wait'), PROFILES.decider, capped('wood_tools', 2), body, clock, { wait: async () => {}, timeoutSignal: never });
  assert.equal(ep.success, false);
  assert.match(ep.error!, /VerificationUnavailable/);
});

test('an unanswered check in time stays unproven when only a late answer shows the goal', async () => {
  const w = { t: 0, crafted: {} as Record<string, number>, answers: true };
  const body = { state: busyBody().state, stats: async () => (w.answers ? { crafted: { ...w.crafted } } : null) };
  const goal = new GoalWatch(capped('wood_tools', 2), body, () => w.t);
  w.answers = false;
  w.t = 1.9;
  await goal.settle();
  assert.equal(goal.unverified, true);
  w.answers = true;
  w.t = 2.5;
  w.crafted = BOTH;
  await goal.settle();
  assert.deepEqual([goal.reachedAt, goal.unverified], [null, true]);
  w.crafted = {};
  await goal.settle();
  goal.stop();
  assert.equal(goal.unverified, false, 'counts only rise, so a later shortfall proves the miss');
});

test('night: a dawn during a long model call counts, and the watch stops with the episode', async () => {
  let t = 0;
  let tick = 23_900;
  const body = { ...busyBody(), state: () => ({ ...busyBody().state(), timeOfDay: tick }) };
  class Slow extends DecisionModel {
    protected async _ask(): Promise<never> {
      t = 100; tick = 300;
      await new Promise((r) => setTimeout(r, 1_200)); // one real sampling interval
      t = 700; tick = 9_000;
      throw new Error('provider gone');
    }
  }
  const ep = episode('policy');
  await runPolicy(ep, new Slow(), PROFILES.decider, TASKS.night, body, { now: () => t }, { wait: async () => {}, timeoutSignal: never });
  assert.deepEqual([ep.success, ep.time_to_goal_s, ep.budget_hit], [true, 100, null]);
});
