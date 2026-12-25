/**
 * Run an SDK Tool outside an Agent turn, by its real contract.
 *
 * SDK 1.24's `Tool` contract is `stream(ToolContext)`: zero or more
 * ToolStreamEvents, then exactly one ToolResultBlock. `invoke` belongs to the
 * optional `InvokableTool` extension. A direct executor (the MCP sidecar, the
 * benchmark rig's policy steps) that only calls `invoke` silently breaks on any
 * stream-only tool, including one wrapped by `guardTools`. These helpers are
 * the one place a non-Agent caller turns a Tool call into a result.
 */
import { randomUUID } from 'node:crypto';
import type {
  InvokableTool,
  JSONValue,
  LocalAgent,
  Tool,
  ToolContext,
  ToolResultBlock,
  ToolStreamEvent,
} from '@strands-agents/sdk';

/** Build the ToolContext a direct (non-Agent) caller hands to `Tool.stream`. */
export function directToolContext(
  name: string,
  input: unknown,
  o: { toolUseId?: string; cancelSignal?: AbortSignal; agent?: LocalAgent } = {},
): ToolContext {
  return {
    toolUse: { name, toolUseId: o.toolUseId ?? `direct-${randomUUID()}`, input: input as JSONValue },
    // No SDK Agent owns this call. Tools in this repo do not read it; a tool
    // that does gets an empty object rather than a crash on `undefined`.
    agent: o.agent ?? ({} as LocalAgent),
    invocationState: {},
    cancelSignal: o.cancelSignal ?? new AbortController().signal,
    interrupt: () => { throw new Error(`tool ${name} requested an interrupt outside an SDK Agent turn`); },
  } as ToolContext;
}

/**
 * Drive `tool.stream(context)` to its terminal ToolResultBlock, reporting each
 * progress event. Cancellation is checked between events: once the signal
 * aborts, the generator is asked to return and the call throws.
 */
export async function runToolStream(
  tool: Pick<Tool, 'stream'>,
  context: ToolContext,
  onEvent?: (event: ToolStreamEvent, index: number) => void | Promise<void>,
): Promise<ToolResultBlock> {
  const stream = tool.stream(context);
  let index = 0;
  for (;;) {
    if (context.cancelSignal.aborted) {
      void stream.return(undefined as unknown as ToolResultBlock).catch(() => undefined);
      throw new Error(`tool ${context.toolUse.name} was cancelled`);
    }
    const next = await stream.next();
    if (next.done) return next.value;
    await onEvent?.(next.value, index++);
  }
}

const blockValue = (block: { type?: string; text?: string; json?: JSONValue }): unknown => {
  if (block.type === 'textBlock') return block.text ?? '';
  if (block.type === 'jsonBlock') {
    // FunctionTool wraps a bare array as { $value: array } (Bedrock JSON rule);
    // undo exactly that so stream and invoke agree on the raw value.
    const j = block.json as Record<string, unknown> | null;
    if (j && typeof j === 'object' && !Array.isArray(j) && Object.keys(j).length === 1 && Array.isArray(j.$value)) return j.$value;
    return block.json;
  }
  return block;
};

/** The error text a failed ToolResultBlock carries, without the SDK's "Error: " prefix. */
export function toolResultErrorText(result: ToolResultBlock): string {
  if (result.error?.message) return result.error.message;
  const text = result.content
    .map(blockValue)
    .map((v) => (typeof v === 'string' ? v : JSON.stringify(v)))
    .join(' | ');
  return text.replace(/^Error:\s*/, '') || 'tool failed';
}

/**
 * The raw value `invoke` would have returned: one block unwraps to its value,
 * several stay a list. An error result throws, as `invoke` would.
 */
export function toolResultValue(result: ToolResultBlock): unknown {
  if (result.status === 'error') throw result.error ?? new Error(toolResultErrorText(result));
  const values = result.content.map(blockValue);
  return values.length === 1 ? values[0] : values;
}

/** An SDK Tool as a direct caller sees it; `invoke` is the optional extension. */
export type DirectTool = Pick<Tool, 'toolSpec'> & Partial<Pick<Tool, 'stream'>> & Partial<Pick<InvokableTool<unknown, unknown>, 'invoke'>>;

/** Receives MCP-style progress: a 1-based event count plus the event's data as text. */
export type ProgressSink = (progress: number, message?: string) => Promise<void>;

const progressText = (data: unknown): string | undefined => {
  if (data === undefined || data === null) return undefined;
  return typeof data === 'string' ? data : JSON.stringify(data);
};

/**
 * Run one tool the way the SDK Agent does: `Tool.stream` with a real
 * ToolContext and the caller's cancel signal, reduced to the raw value
 * `invoke` would have returned. An error result throws, so a stream-only tool
 * and an invoke-only legacy tool fail the same way. `invoke` is used only when
 * the entry has no `stream`.
 */
export async function executeDirectTool(
  tool: DirectTool,
  input: unknown,
  o: { cancelSignal?: AbortSignal; toolUseId?: string; onProgress?: ProgressSink } = {},
): Promise<unknown> {
  const name = tool.toolSpec.name;
  if (typeof tool.stream === 'function') {
    const context = directToolContext(name, input, { cancelSignal: o.cancelSignal, toolUseId: o.toolUseId });
    const result = await runToolStream(tool as Pick<Tool, 'stream'>, context, async (event, i) => {
      await o.onProgress?.(i + 1, progressText(event.data));
    });
    return toolResultValue(result);
  }
  if (typeof tool.invoke === 'function') return tool.invoke(input);
  throw new Error(`Tool '${name}' has neither stream nor invoke.`);
}
