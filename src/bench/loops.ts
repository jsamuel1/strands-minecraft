/**
 * The episode loops — pure over a `Body`, a model, and a clock, so tests drive
 * them with fakes. One EpisodeBudget (budget.ts) binds both arm kinds: the same
 * caps on body actions, answered model calls and state chars per request, and
 * `task.maxWallS` seconds of brain loop time, checked before each step and
 * enforced inside it by an abort signal. `steps` stays v3's telemetry field
 * (a policy decision or an agent turn); it is not a budget.
 *
 * Success is `task.check()` over WORLD evidence known to predate the deadline
 * (goal.ts), never the model's claim. The loops never wait for that evidence
 * while the clock runs: a step starts whether or not the server has answered,
 * and only the end of the episode, after `loop_s` is taken, waits for the rest.
 * The agent arm gets at most 4 model calls per step, as v3.
 */
import { Agent, AfterModelCallEvent, AfterToolsEvent, BeforeToolCallEvent, type DecisionModel, type Model, type ToolList } from '@strands-agents/sdk';
import type { Body } from './body.js';
import type { Task } from './tasks.js';
import { GoalWatch } from './goal.js';
import { budgetedModel, CALLS_PER_STEP, EpisodeBudget, limitsFor, READ_ONLY_TOOLS } from './budget.js';
import { PolicyBrain, type ContextProfile } from './policy.js';
import { decisionRow, pct, recordCalls, recordLimits, recordProviderError, type Episode } from './episode.js';

export interface Clock { now(): number }
export const realClock: Clock = { now: () => performance.now() / 1000 };

/** Start charging this episode: record the shared caps and hand the budget to the body. */
function openBudget(ep: Episode, task: Task, body: Body): EpisodeBudget {
  const budget = new EpisodeBudget(limitsFor(task));
  recordLimits(ep, budget.limits);
  body.setBudget(budget);
  return budget;
}

/** Record the outcome, what was used and which budget ended the episode. A provider failure is not a budget hit. */
function closeEpisode(ep: Episode, budget: EpisodeBudget, goal: GoalWatch, terminalFailure: boolean): void {
  ep.progress = goal.progress;
  if (goal.reachedAt !== null) {
    ep.success = true;
    ep.time_to_goal_s = +goal.reachedAt.toFixed(1);
  } else if (goal.unverified) {
    // Not a miss: nobody could check. Reported as infrastructure, never as the arm's failure.
    ep.error = 'VerificationUnavailable: the server\'s crafting count did not arrive in time to show whether the goal was reached before the deadline';
  }
  ep.actions_used = budget.actions;
  ep.actions_refused = budget.refused;
  ep.state_chars_max = budget.maxStateChars;
  if (ep.success || terminalFailure) return;
  ep.budget_hit = budget.exhausted() ?? 'wall';
  ep.cap_hit = ep.budget_hit === 'wall' ? 'wall' : 'steps';
}

export async function runPolicy(ep: Episode, model: DecisionModel, profile: ContextProfile, task: Task, body: Body, clock: Clock = realClock, brainOpts: { wait?: (ms: number, signal?: AbortSignal) => Promise<void>; timeoutSignal?: (ms: number) => AbortSignal } = {}): Promise<void> {
  const { timeoutSignal = AbortSignal.timeout, ...policyOpts } = brainOpts;
  const budget = openBudget(ep, task, body);
  const shared = { ...profile, stateChars: budget.limits.stateChars };
  const brain = new PolicyBrain(model, body, task.goal, { profile: shared, now: () => clock.now(), ...policyOpts });
  let terminalFailure = false;
  ep.history_steps_budget = shared.historySteps;
  ep.context_profile = { ...shared };
  ep.option_rendering = brain.rendering;
  const sentMs: number[] = [];
  const srv: number[] = [];
  const t0 = clock.now();
  const goal = new GoalWatch(task, body, () => clock.now() - t0);
  budget.onActed = () => goal.sample();
  try {
    while (!budget.exhausted()) {
      const used = clock.now() - t0;
      if (used >= task.maxWallS) break;
      brain.budget = budget.view(ep.steps, used, ep.progress);
      // Bound every provider by the episode's remaining wall budget. Provider
      // defaults (or a hung custom fetch) must not let one decision overrun it.
      const signal = goal.stepSignal(timeoutSignal(Math.max(1, Math.floor((task.maxWallS - used) * 1000))));
      const late = () => clock.now() - t0 >= task.maxWallS;
      budget.bindDeadline(signal, late);
      const d = await brain.step(signal, late);
      if (d.asked) {
        sentMs.push(d.latencyMs);
        budget.checkState(d.stateChars + d.optionChars);
      }
      if (d.timedOut && d.error !== null) {
        // Episode-owned cancellation is budget exhaustion, not provider failure.
        // Keep decision evidence, but do not blame the model or consume a body step.
      } else if (d.action === 'error' && d.error) {
        terminalFailure = true;
        recordProviderError(ep, d.error.split(':')[0], d.error);
      } else {
        budget.modelCalls += 1;
        if (d.serverLatencyMs !== null) srv.push(d.serverLatencyMs);
        if (d.modelId && !ep.answering_models.includes(d.modelId)) ep.answering_models.push(d.modelId);
      }
      ep.tokens_in += d.usage.inputTokens ?? 0;
      ep.tokens_out += d.usage.outputTokens ?? 0;
      // Proof arrived that the goal was met before this decision: it was never needed, so it is not a step.
      if (d.timedOut && goal.reachedAt !== null) break;
      ep.actions.push(`${d.action}:${d.verdict}`);
      ep.decisions.push(decisionRow(d));
      if (d.timedOut || terminalFailure) break;
      ep.steps += 1;
      goal.sample();
      ep.progress = goal.progress;
      if (goal.reachedAt !== null || budget.expired()) break;
    }
    ep.loop_s = +(clock.now() - t0).toFixed(1);
    // The last step may have ended without a check, and answers may still be on their way.
    await goal.settle();
  } finally { goal.stop(); }
  recordCalls(ep, sentMs);
  ep.server_latency_p50_ms = pct(srv, 50);
  closeEpisode(ep, budget, goal, terminalFailure);
}

/**
 * Time every request the agent sends and count the ones its provider failed.
 * A request is timed from where it goes out to where its stream ends, so the
 * SDK's pause before a throttle retry is not in it. A stream cancelled between two
 * events is simply dropped and never ends; the SDK's After hook closes that one.
 *
 * The SDK decides whether an attempt failed or was cancelled at the moment it
 * ends, and says so in the error's type. The hook may run much later, after the
 * pause before a retry, so it must not look at the cancel signal itself: a
 * deadline during that pause does not undo the failure that caused it.
 */
function instrumentAgent(ep: Episode, agent: Agent, budget: EpisodeBudget): number[] {
  const sentMs: number[] = [];
  let end = () => {};
  agent.model = budgetedModel(agent.model, budget, () => {
    const sentAt = performance.now();
    let open = true;
    end = () => { if (open) sentMs.push(performance.now() - sentAt); open = false; };
    return end;
  }, () => agent.cancel()); // out of time: end the turn as the deadline signal would, had its timer fired
  agent.addHook(AfterModelCallEvent, (e) => {
    end();
    if (e.error && e.error.name !== 'CancelledError') recordProviderError(ep, e.error.name || 'Error', e.error.message);
  });
  return sentMs;
}

export const AGENT_FIRST_PROMPT = (goal: string) =>
  `Your goal: ${goal} This is a benchmark: the goal is verified from your inventory and body, so actually do it. ` +
  'Work step by step with your tools. Use the composite tools (find_blocks, dig_vein, craft_item). ' +
  'Do not start journeys or hire workers — just act.';

export async function runAgent(ep: Episode, agent: Agent, task: Task, body: Body & { digest?: () => string }, clock: Clock = realClock, opts: { timeoutSignal?: (ms: number) => AbortSignal } = {}): Promise<void> {
  const timeoutSignal = opts.timeoutSignal ?? AbortSignal.timeout;
  const budget = openBudget(ep, task, body);
  // Once the actions are spent, end the turn after its tools instead of buying another model call.
  agent.addHook(AfterToolsEvent, (e) => { if (budget.exhausted() === 'actions') e.endTurn = 'Action budget exhausted.'; });
  // The budget refuses late acting calls. A late look around must not start either, or it would make a step of a
  // turn that did nothing in time. The harness's own reads do not come through here: the verdict needs them.
  agent.addHook(BeforeToolCallEvent, (e) => { if (READ_ONLY_TOOLS.has(e.toolUse.name) && budget.expired()) e.cancel = budget.refusal(e.toolUse.name); });
  const sentMs = instrumentAgent(ep, agent, budget);
  let terminalFailure = false;
  const t0 = clock.now();
  const goal = new GoalWatch(task, body, () => clock.now() - t0);
  budget.onActed = () => goal.sample();
  try {
    while (!budget.exhausted()) {
      const used = clock.now() - t0;
      if (used >= task.maxWallS) break;
      const ask = ep.steps === 0 ? AGENT_FIRST_PROMPT(task.goal) : `Status:\n${body.digest?.() ?? ''}\nContinue toward the goal: ${task.goal}`;
      const prompt = `${ask}\nBudget: ${JSON.stringify(budget.view(ep.steps, used, ep.progress))}`;
      const remainingMs = Math.max(1, Math.floor((task.maxWallS - used) * 1000));
      const signal = goal.stepSignal(timeoutSignal(remainingMs));
      budget.bindDeadline(signal, () => clock.now() - t0 >= task.maxWallS);
      let cancelled = false;
      let invocationFailed = false;
      const toolCallsBefore = body.state().counters.toolCalls;
      body.setBusy(true);
      try {
        const r = await agent.invoke(prompt, { limits: { turns: Math.min(CALLS_PER_STEP, budget.callsLeft()) }, cancelSignal: signal });
        const u = r.metrics?.latestAgentInvocation?.usage;
        if (u) {
          ep.tokens_in += u.inputTokens ?? 0;
          ep.tokens_out += u.outputTokens ?? 0;
          ep.cache_read_tokens += u.cacheReadInputTokens ?? 0;
          ep.cache_write_tokens += u.cacheWriteInputTokens ?? 0;
        }
        cancelled = r.stopReason === 'cancelled';
      } catch (err) {
        invocationFailed = true;
        terminalFailure = true;
        const n = err instanceof Error ? err.name : 'Error';
        ep.error_samples[n] ??= (err instanceof Error ? err.message : String(err)).slice(0, 300);
      } finally {
        body.setBusy(false);
      }
      const actionAttempted = body.state().counters.toolCalls > toolCallsBefore;
      // Provider failure or deadline cancellation before any tool ran is not an
      // embodied step. If tools already ran, retain one world-checked step even
      // when the invocation later fails or the deadline cancels the turn. A turn
      // on its last allowed model call ends at that limit, not as cancelled, so
      // the deadline is read too.
      if (!actionAttempted && (invocationFailed || cancelled || budget.expired())) break;
      ep.steps += 1;
      // A turn can start inside the budget and finish after it. A goal it reached
      // in time counts; one reached after the shared deadline does not.
      goal.sample();
      ep.progress = goal.progress;
      if (goal.reachedAt !== null || cancelled || invocationFailed || budget.expired()) break;
    }
    ep.loop_s = +(clock.now() - t0).toFixed(1);
    await goal.settle();
  } finally { goal.stop(); }
  // A model/provider failure is neither a step nor wall-cap hit. The error
  // sample/provider counter carries that terminal cause.
  closeEpisode(ep, budget, goal, terminalFailure);
  recordCalls(ep, sentMs);
}

/** The agent arm: an SDK Agent with the body's tools, the upstream system prompt, one model. */
export function buildAgent(model: Model, tools: unknown[], systemPrompt: string): Agent {
  return new Agent({ model, tools: tools as ToolList, systemPrompt, printer: false });
}
