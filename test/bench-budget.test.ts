/**
 * Every scored arm gets the same action, model-call and state budget, enforced
 * where a tool runs and where a request is sent. The agent tests use the real
 * SDK Agent, which runs tools through `stream(ToolContext)`.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  FunctionTool, Message, Model, ModelThrottledError, TextBlock, ToolResultBlock, ToolUseBlock,
  DecisionModel, type DecisionCallOptions, type DecisionInput, type DecisionResult, type ModelStreamEvent, type Question, type StreamOptions,
} from '@strands-agents/sdk';
import { FakeWorld, fakeBot } from './fake-bot.js';
import { budgetTools, budgetedModel, EpisodeBudget, fitMessages, limitsFor, messageChars, pyJson, READ_ONLY_TOOLS, stateCharsCap } from '../src/bench/budget.js';
import { buildAgent, runAgent, runPolicy } from '../src/bench/loops.js';
import { Rig, type MountedTool } from '../src/bench/rig.js';
import { decisionState, PROFILES, type Observation } from '../src/bench/policy.js';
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
  assert.throws(() => stateCharsCap({ BENCH_STATE_CHARS: 'lots' }), /BENCH_STATE_CHARS/);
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
  await runAgent(ep, buildAgent(model, rig.tools, 'test'), one, rig, {}, still);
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
  await runPolicy(ep, new First(), PROFILES.jev, one, rig, {}, still, { wait: async () => {} });
  assert.deepEqual([ep.actions_used, ep.action_budget, ep.budget_hit], [4, 4, 'actions']);
  const acted = Object.entries(rig.toolCounts).filter(([n]) => !READ_ONLY_TOOLS.has(n)).reduce((t, [, c]) => t + c, 0);
  assert.equal(acted, 4, 'the body ran exactly the charged calls');
});

test('agent: answered model calls share the cap; reading the world is free but costs the call', async () => {
  const rig = rigWith();
  const ep = episode('agent');
  await runAgent(ep, buildAgent(new ToolCaller([['get_status']]), rig.tools, 'test'), one, rig, {}, still);
  assert.deepEqual([ep.model_calls, ep.actions_used, ep.budget_hit], [4, 0, 'model_calls']);
});

test('agent: a turn that calls no tool still spends its model call, so a talking agent ends', async () => {
  const ep = episode('agent');
  await runAgent(ep, buildAgent(new ToolCaller([]), [], 'test'), one, rigWith(), {}, still);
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
  await runAgent(ep, agent, { ...TASKS.logs16, maxSteps: 4 }, rig, {}, still);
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
