/**
 * The human results table — v3's `mcbench report`, ported: per arm × task,
 * median (min–max) per episode, budgets starred. A row of the table is one run
 * directory, one harness version and one set of budgets: episodes from
 * different ones are never pooled, whatever the directories are called.
 *
 * Columns: budget, n, success, fail, decisions, actions, decide s, elapsed s, decide %.
 * - decisions: model requests sent, answered or not (policy: one per step; agent: up to four).
 * - actions: charged body actions (budget.ts); – for harnesses that did not charge them.
 * - decide s: exact time in those same requests, including ones that failed or were cancelled (`decide_s`).
 * - elapsed s: brain loop time, first step to goal or budget (`loop_s`).
 * - `*` on a max: at least one episode in the row hit that budget (decisions → model-call or step cap, actions → action cap, elapsed → wall cap).
 * - budget: the caps these episodes ran under, as recorded: actions/model calls/state chars/seconds.
 * - fail counts goal-not-reached; infrastructure failures show as `+N infra`.
 */
import { existsSync, readFileSync } from 'node:fs';
import { basename, join, resolve, sep } from 'node:path';
import { SUITE } from './tasks.js';

type Row = Record<string, any> & { _run: string; _dir?: string; _manifest?: Record<string, any> };

export function loadRun(dir: string, label?: string): Row[] {
  const _dir = resolve(dir);
  const manifest = join(_dir, 'run.json');
  const _manifest = existsSync(manifest) ? JSON.parse(readFileSync(manifest, 'utf8')) : undefined;
  return readFileSync(join(_dir, 'episodes.jsonl'), 'utf8').split('\n').filter((l) => l.trim())
    .map((l) => ({ ...JSON.parse(l), _run: label ?? basename(_dir), _dir, _manifest }));
}

const dirOf = (r: Row) => r._dir ?? r._run;
const harnessOf = (r: Row) => String(r.harness ?? 'not recorded');
const cap = (n: unknown) => (n === null ? '∞' : n ?? '?');

/**
 * The budgets this episode ran under, from its own row or its run's manifest.
 * Never from today's defaults. A recorded budget always has a state cap: without
 * one, the nulls mean "failed before they were set", not "uncapped".
 */
function budgetOf(r: Row): string {
  const m = r._manifest?.task_budgets?.[r.task] ?? {};
  const text = (...caps: unknown[]) => caps.map(cap).join('/');
  if ('action_budget' in r && typeof r.state_chars_budget === 'number') return text(r.action_budget, r.model_call_budget, r.state_chars_budget, r.wall_budget_s ?? m.wall_s);
  if ('actions' in m) return text(m.actions, m.model_calls, m.state_chars, m.wall_s);
  return 'steps' in m ? `${m.steps >= 10_000 ? '∞' : m.steps} steps/${cap(m.wall_s)}` : 'not recorded';
}

/** A label per run directory: its name, with parent folders added where two directories share it. */
function runLabels(rows: Row[]): Map<string, string> {
  const dirs = new Map(rows.map((r) => [dirOf(r), r._run]));
  return new Map([...dirs].map(([dir, name]) => {
    const twins = [...dirs].filter(([d, n]) => d !== dir && n === name).map(([d]) => d.split(sep));
    if (!twins.length) return [dir, name];
    const parts = dir.split(sep);
    let k = 1;
    while (k < parts.length && twins.some((t) => t.slice(-k).join('/') === parts.slice(-k).join('/'))) k++;
    return [dir, parts.slice(-k).join('/')];
  }));
}

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

const f = (x: number, digits: number) => x.toFixed(digits);
const cell = (xs: number[], digits: number, starred: boolean) =>
  `${f(median(xs), digits)} (${f(Math.min(...xs), digits)}–${f(Math.max(...xs), digits)}${starred ? '*' : ''})`;

export function table(rows: Row[]): string {
  const labels = runLabels(rows);
  // cohort (run directory + harness + arm) → task and budgets → episodes
  const cohorts = new Map<string, Map<string, Row[]>>();
  for (const r of rows) {
    const c = JSON.stringify([dirOf(r), harnessOf(r), r.arm]);
    const groups = cohorts.get(c) ?? new Map<string, Row[]>();
    cohorts.set(c, groups);
    const g = JSON.stringify([r.task, budgetOf(r)]);
    groups.set(g, [...(groups.get(g) ?? []), r]);
  }
  const out = ['| arm | run | harness | task | budget | n | success | fail | decisions | actions | decide s | elapsed s | decide % |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|'];
  const taskOrder = (id: string) => SUITE.findIndex((t) => t.id === id);
  for (const groups of cohorts.values()) {
    for (const g of [...groups.values()].sort((a, b) => taskOrder(a[0].task) - taskOrder(b[0].task))) {
      const { arm, task } = g[0];
      const run = labels.get(dirOf(g[0]));
      const harness = harnessOf(g[0]);
      const head = `| ${arm} | ${run} | ${harness} | ${task} | ${budgetOf(g[0])} | ${g.length} |`;
      const ok = g.filter((r) => !r.error);
      const infra = g.length - ok.length;
      const fail = `${ok.filter((r) => !r.success).length}${infra ? `+${infra} infra` : ''}`;
      if (!ok.length) {
        out.push(`${head} 0 | ${fail} | – | – | – | – | – |`);
        continue;
      }
      // Rows from before budget_hit say only 'steps' or 'wall'.
      const caps = ok.filter((r) => !r.success).map((r) => r.budget_hit ?? r.cap_hit);
      const acts = ok.every((r) => typeof r.actions_used === 'number') ? cell(ok.map((r) => Number(r.actions_used)), 0, caps.includes('actions')) : '–';
      const dec = ok.map((r) => Number(r.decide_s ?? 0));
      const ela = ok.map((r) => Number(r.loop_s ?? 0));
      const share = ela.reduce((a, b) => a + b, 0) ? (100 * dec.reduce((a, b) => a + b, 0)) / ela.reduce((a, b) => a + b, 0) : 0;
      out.push(`${head} ${ok.filter((r) => r.success).length} | ${fail} | `
        + `${cell(ok.map((r) => Number(r.model_calls)), 0, caps.includes('steps') || caps.includes('model_calls'))} | ${acts} | ${cell(dec, 1, false)} | `
        + `${cell(ela, 0, caps.includes('wall'))} | ${share.toFixed(1)}% |`);
    }
  }
  const commits = [...new Set(rows.map((r) => `${harnessOf(r)}@${r.brain_commit ?? '?'} sdk ${r.strands_sdk ?? r.strands_commit ?? '?'}`))].join('; ');
  out.push('', 'Cells: median (min–max) per episode. `*` on a max: an episode hit that budget.', 'Budget: actions/model calls/state chars/seconds, as recorded with the run.', `Harness: ${commits}.`);
  if (rows.some((r) => !/^\d+\/|^∞\/|^\?\//.test(budgetOf(r)))) {
    out.push('', 'Rows with a budget in steps, or none recorded, are from before the shared budget. A step was one decision for a policy arm and up to four model calls for an agent, so those arms did not have equal budgets.');
  }
  return out.join('\n');
}
