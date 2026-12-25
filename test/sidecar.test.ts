/**
 * The body sidecar's contract, without a Minecraft server: the MCP surface
 * lists the tools' own generated schemas and calls them, results convert the
 * way the SDK's FunctionTool would, and the event ring stays bounded while
 * telling a lagging poller exactly how much it missed.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { z } from 'zod';
import { tool, ImageBlock, Tool, TextBlock, ToolResultBlock, ToolStreamEvent, type ToolContext, type ToolSpec, type ToolStreamGenerator } from '@strands-agents/sdk';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { EventLog, mcpServerFor, toMcpResult } from '../src/sidecar.js';
import { guardTools } from '../src/tools/connection-guard.js';
import { FakeWorld, fakeBot } from './fake-bot.js';
import { allTools } from '../src/tools/index.js';

const echo = tool({
  name: 'echo_status',
  description: 'returns what it was given',
  inputSchema: z.object({ n: z.number().default(3) }),
  callback: ({ n }) => ({ n, ok: true }),
});
const boom = tool({
  name: 'boom',
  description: 'fails with advice',
  inputSchema: z.object({}),
  callback: () => { throw new Error('missing 2 sticks — gather then re-call'); },
});

async function connect(tools: unknown[]) {
  const rig = { tools: tools as never, counters: { toolCalls: 0, toolErrors: 0, deaths: 0, reconnects: 0, chat: 0, reflexAsks: 0 }, toolCounts: {} as Record<string, number>, inFlight: 0 };
  const server = mcpServerFor(rig);
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  const client = new Client({ name: 'test', version: '0' });
  await client.connect(b);
  return { client, rig };
}

test('MCP lists every tool with the schema the SDK generated from its zod definition', async () => {
  const { client } = await connect([echo, boom]);
  const { tools } = await client.listTools();
  assert.deepEqual(tools.map((t) => t.name), ['echo_status', 'boom']);
  const schema = tools[0]!.inputSchema as { properties?: Record<string, { type?: string; default?: unknown }> };
  assert.equal(schema.properties?.n?.type, 'number');
  assert.equal(schema.properties?.n?.default, 3);
});

test('the full game roster crosses the wire unchanged (count pinned by docs/numbers.json)', async () => {
  const { bot } = fakeBot(new FakeWorld());
  const game = allTools(bot as never);
  const { client } = await connect(game);
  const { tools } = await client.listTools();
  assert.equal(tools.length, game.length);
  assert.ok(tools.some((t) => t.name === 'dig_vein') && tools.some((t) => t.name === 'craft_item'));
});

test('calls run the tool (zod defaults applied) and count themselves', async () => {
  const { client, rig } = await connect([echo, boom]);
  const r = await client.callTool({ name: 'echo_status', arguments: {} });
  assert.deepEqual(JSON.parse((r.content as Array<{ text: string }>)[0]!.text), { n: 3, ok: true });
  assert.equal(rig.counters.toolCalls, 1);
  assert.equal(rig.toolCounts.echo_status, 1);
  assert.equal(rig.inFlight, 0, 'in-flight is released after the call');
});

test('a tool that throws returns isError with its advice, never a transport failure', async () => {
  const { client, rig } = await connect([boom]);
  const r = await client.callTool({ name: 'boom', arguments: {} });
  assert.equal(r.isError, true);
  assert.match((r.content as Array<{ text: string }>)[0]!.text, /missing 2 sticks/);
  assert.equal(rig.counters.toolErrors, 1);
  const missing = await client.callTool({ name: 'nope', arguments: {} });
  assert.equal(missing.isError, true);
});

test('result conversion: images become MCP image content, empty strings never become empty text (#39)', () => {
  const img = toMcpResult(new ImageBlock({ format: 'png', source: { bytes: new Uint8Array([1, 2, 3]) } }));
  assert.equal(img.content[0]!.type, 'image');
  assert.equal((img.content[0] as { mimeType: string }).mimeType, 'image/png');
  assert.equal((toMcpResult('') .content[0] as { text: string }).text, '(empty result)');
  assert.equal((toMcpResult(undefined).content[0] as { text: string }).text, 'null');
  assert.equal((toMcpResult(7).content[0] as { text: string }).text, '7');
});

test('event ring: bounded, seq survives eviction, a lagging poller is told what it missed', () => {
  const log = new EventLog(3, () => 1000);
  for (let i = 1; i <= 5; i++) log.push('note', `(sentinel) note ${i}`);
  assert.equal(log.size, 3);
  assert.equal(log.dropped, 2);
  const { events, last, missed } = log.since(0);
  assert.deepEqual(events.map((e) => e.seq), [3, 4, 5]);
  assert.equal(last, 5);
  assert.equal(missed, 2);
  assert.equal(log.since(5).events.length, 0);
  assert.equal(log.since(4).missed, 0);
});

test('event ring refuses a wordless event — the empty-text brick one hop earlier (#39)', () => {
  const log = new EventLog(10);
  assert.equal(log.push('note', '   '), undefined);
  assert.equal(log.size, 0);
});

test('long-poll wakes on the next push instead of sleeping out its window', async () => {
  const log = new EventLog(10);
  const t0 = Date.now();
  const waiting = log.wait(0, 5_000);
  setTimeout(() => log.push('chat', 'hello', 'Cagatay'), 20);
  await waiting;
  assert.ok(Date.now() - t0 < 1_000, 'woke on push');
  assert.equal(log.since(0).events[0]!.name, 'Cagatay');
});

/**
 * A Tool that implements ONLY the SDK 1.24 contract, `stream(ToolContext)`:
 * no `invoke`. The sidecar must execute it the way the SDK Agent would.
 */
class StreamOnly extends Tool {
  name: string;
  description = 'stream-only SDK Tool';
  toolSpec: ToolSpec;
  contexts: ToolContext[] = [];
  returned = false;
  constructor(name: string, private body: (ctx: ToolContext) => ToolStreamGenerator) {
    super();
    this.name = name;
    this.toolSpec = { name, description: this.description, inputSchema: { type: 'object', properties: {} } };
  }
  stream(ctx: ToolContext): ToolStreamGenerator {
    this.contexts.push(ctx);
    const inner = this.body(ctx);
    const self = this;
    return (async function* () {
      try { return yield* inner; } finally { self.returned = true; }
    })();
  }
}

const progressed = new StreamOnly('progressed', async function* (ctx) {
  yield new ToolStreamEvent({ data: 'step 1' });
  yield new ToolStreamEvent({ data: { pct: 50 } });
  return new ToolResultBlock({ toolUseId: ctx.toolUse.toolUseId, status: 'success', content: [new TextBlock(`got ${JSON.stringify(ctx.toolUse.input)}`)] });
});
const failing = new StreamOnly('failing', async function* (ctx) {
  return new ToolResultBlock({
    toolUseId: ctx.toolUse.toolUseId, status: 'error',
    content: [new TextBlock('Error: no crafting table within 4 blocks')],
    error: new Error('no crafting table within 4 blocks'),
  });
});

test('stream-only SDK Tool: MCP call succeeds through Tool.stream with a real ToolContext', async () => {
  const { client, rig } = await connect([progressed]);
  const r = await client.callTool({ name: 'progressed', arguments: { n: 2 } });
  assert.notEqual(r.isError, true, JSON.stringify(r));
  assert.equal((r.content as Array<{ text: string }>)[0]!.text, 'got {"n":2}');
  const ctx = progressed.contexts.at(-1)!;
  assert.equal(ctx.toolUse.name, 'progressed');
  assert.deepEqual(ctx.toolUse.input, { n: 2 });
  assert.ok(ctx.toolUse.toolUseId.length > 0);
  assert.ok(ctx.cancelSignal instanceof AbortSignal);
  assert.deepEqual(ctx.invocationState, {});
  assert.equal(rig.counters.toolCalls, 1);
  assert.equal(rig.counters.toolErrors, 0);
  assert.equal(rig.inFlight, 0);
});

test('stream-only SDK Tool: an error ToolResultBlock becomes isError with the tool\'s advice', async () => {
  const { client, rig } = await connect([failing]);
  const r = await client.callTool({ name: 'failing', arguments: {} });
  assert.equal(r.isError, true);
  const text = (r.content as Array<{ text: string }>)[0]!.text;
  assert.equal(text, 'no crafting table within 4 blocks');
  assert.doesNotMatch(text, /invoke is not a function/);
  assert.equal(rig.counters.toolErrors, 1);
});

test('stream-only SDK Tool: ToolStreamEvents arrive as MCP progress notifications', async () => {
  const { client } = await connect([progressed]);
  const seen: Array<{ progress: number; message?: string }> = [];
  const r = await client.callTool({ name: 'progressed', arguments: {} }, undefined, {
    onprogress: (p) => { seen.push({ progress: p.progress, ...(p.message ? { message: p.message } : {}) }); },
  });
  assert.notEqual(r.isError, true);
  assert.deepEqual(seen, [{ progress: 1, message: 'step 1' }, { progress: 2, message: '{"pct":50}' }]);
});

test('stream-only SDK Tool: a cancelled MCP request aborts the ToolContext signal and closes the stream', async () => {
  let release!: () => void;
  const gate = new Promise<void>((r) => { release = r; });
  const slow = new StreamOnly('slow', async function* (ctx) {
    yield new ToolStreamEvent({ data: 'started' });
    await gate;
    yield new ToolStreamEvent({ data: 'late' });
    return new ToolResultBlock({ toolUseId: ctx.toolUse.toolUseId, status: 'success', content: [new TextBlock('late')] });
  });
  const { client, rig } = await connect([slow]);
  const ac = new AbortController();
  const call = client.callTool({ name: 'slow', arguments: {} }, undefined, {
    signal: ac.signal,
    onprogress: () => { ac.abort(); },
  });
  await assert.rejects(call);
  const ctx = slow.contexts.at(-1)!;
  for (let i = 0; i < 50 && !ctx.cancelSignal.aborted; i++) await new Promise((r) => setTimeout(r, 5));
  assert.equal(ctx.cancelSignal.aborted, true, 'the client\'s cancel reached the tool');
  release();
  for (let i = 0; i < 50 && rig.inFlight > 0; i++) await new Promise((r) => setTimeout(r, 5));
  assert.equal(rig.inFlight, 0);
  assert.equal(slow.returned, true, 'the generator was closed, not left running');
});

test('stream-only SDK Tool through guardTools (the rigBody mount) runs over MCP', async () => {
  const guarded = guardTools([progressed], { epoch: () => 1, pollMs: 5 });
  const { client } = await connect(guarded);
  const r = await client.callTool({ name: 'progressed', arguments: { n: 1 } });
  assert.notEqual(r.isError, true, JSON.stringify(r));
  assert.equal((r.content as Array<{ text: string }>)[0]!.text, 'got {"n":1}');
});

test('real game tools run over MCP by Tool.stream (zod defaults applied, JSON parity with invoke)', async () => {
  const world = new FakeWorld();
  world.set(2, 64, 0, 'oak_log');
  const { bot } = fakeBot(world, { position: [0, 64, 0], blockNames: ['oak_log', 'stone', 'dirt'] });
  const game = guardTools(allTools(bot as never), { epoch: () => 0, pollMs: 5 });
  const find = game.find((t) => t.toolSpec.name === 'find_blocks')!;
  const viaInvoke = await (find as unknown as { invoke: (a: unknown) => Promise<unknown> }).invoke({ name: 'oak_log' });
  const hidden = game.map((t) => new Proxy(t, { get: (o, p) => (p === 'invoke' ? undefined : Reflect.get(o, p, o)) }));
  const { client } = await connect(hidden);
  const r = await client.callTool({ name: 'find_blocks', arguments: { name: 'oak_log' } });
  assert.notEqual(r.isError, true, JSON.stringify(r));
  assert.deepEqual(JSON.parse((r.content as Array<{ text: string }>)[0]!.text), viaInvoke);
});

test('legacy invoke-only entry still runs (fallback when there is no stream)', async () => {
  const legacy = { toolSpec: { name: 'legacy' }, invoke: async () => 'old path' };
  const { client } = await connect([legacy]);
  const r = await client.callTool({ name: 'legacy', arguments: {} });
  assert.equal((r.content as Array<{ text: string }>)[0]!.text, 'old path');
});
