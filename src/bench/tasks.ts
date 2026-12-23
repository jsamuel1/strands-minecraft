/**
 * The fixed task suite — v3's five goals, setups and wall caps
 * (brain/src/mcbench/tasks.py on feat/bench-v3). Two checks are stricter about
 * evidence than v3's, so those rows are not directly comparable with it:
 *   - wood_tools reads what the server says the player crafted. v3 accepted any
 *     table that came within reach, including one already in the world.
 *   - night accepts the first clock read of the morning. v3 needed a read in the
 *     first 1,000 ticks (50 s), so a long step could miss a survived night.
 * Every goal counts from the moment the world showed it (goal.ts). v3 looked
 * only at the end of a step.
 *
 * Every goal is VERIFIED FROM BODY STATE by code, never from the model's
 * say-so. `check(state) → [done, progress]` reads the harness's world snapshot.
 */

export interface BodyState {
  inv: Record<string, number>;
  timeOfDay: number | null;
  counters: { deaths: number };
  /** Harness marks (world truth the harness measured, never the model). */
  _crafted?: Record<string, number>;
  _passedNight?: boolean;
  /** Last day clock that was read. */
  _lastTimeOfDay?: number;
}

export interface Task {
  id: string;
  goal: string;
  check: (s: BodyState) => [boolean, number];
  /** v3's step number. Not a cap here: the shared action and model-call caps derive from it (budget.ts). UNCAPPED_STEPS = none. */
  maxSteps: number;
  maxWallS: number;
  /** `check` reads `_crafted`: ask the server for it. Other tasks never wait for the server. */
  needsCrafted?: true;
  /** RCON commands that shape the world before the bot acts. Never gives items. */
  setup: readonly string[];
}

/** This large means "no count limit": the wall-clock cap binds. Shown to the model as null. */
export const UNCAPPED_STEPS = 10_000;

const sum = (s: BodyState, pred: (n: string) => boolean) =>
  Object.entries(s.inv ?? {}).reduce((t, [n, c]) => t + (pred(n) ? c : 0), 0);

export const countLogs = (s: BodyState) => sum(s, (n) => n.endsWith('_log'));
export const countCobble = (s: BodyState) => sum(s, (n) => n === 'cobblestone' || n === 'cobbled_deepslate');
export const countIron = (s: BodyState) => sum(s, (n) => ['raw_iron', 'iron_ore', 'deepslate_iron_ore', 'iron_ingot'].includes(n));

const ratio = (n: number, of: number): [boolean, number] => [n >= of, +Math.min(1, n / of).toFixed(3)];

function woodTools(s: BodyState): [boolean, number] {
  // The goal is to CRAFT both. A table or pickaxe that was found does not count,
  // and one that was made still does after it is placed, lost or worn out.
  const made = s._crafted ?? {};
  const table = (made.crafting_table ?? 0) > 0;
  const pick = (made.wooden_pickaxe ?? 0) > 0 || (made.stone_pickaxe ?? 0) > 0;
  return [table && pick, +((table ? 0.5 : Math.min(0.4, countLogs(s) / 10)) + (pick ? 0.5 : 0)).toFixed(3)];
}

function survive(s: BodyState): [boolean, number] {
  const deaths = s.counters?.deaths ?? 0;
  // A missing clock keeps the last one seen; it is never dawn.
  const t = s.timeOfDay ?? s._lastTimeOfDay ?? 0;
  const done = deaths === 0 && !!s._passedNight;
  return [done, done ? 1 : deaths ? 0 : +Math.min(1, Math.max(0, t - 13000) / 10000).toFixed(3)];
}

export const SUITE: readonly Task[] = [
  { id: 'logs16', goal: 'Collect 16 logs (any wood type).', check: (s) => ratio(countLogs(s), 16), maxSteps: 20, maxWallS: 420, setup: [] },
  { id: 'wood_tools', goal: 'Craft a crafting table and a wooden pickaxe.', check: woodTools, needsCrafted: true, maxSteps: 24, maxWallS: 480, setup: [] },
  { id: 'cobble8', goal: 'Get a pickaxe and mine 8 cobblestone.', check: (s) => ratio(countCobble(s), 8), maxSteps: 32, maxWallS: 600, setup: [] },
  { id: 'iron1', goal: 'Obtain at least one iron ore (needs a stone pickaxe).', check: (s) => ratio(countIron(s), 1), maxSteps: 48, maxWallS: 900, setup: [] },
  // Wall-clock binds, never steps: night is 11,500 ticks (575 s) from 12500 (v3 rationale).
  { id: 'night', goal: 'Survive the night without dying.', check: survive, maxSteps: UNCAPPED_STEPS, maxWallS: 660, setup: ['time set 12500', 'difficulty easy'] },
];

export const TASKS: Readonly<Record<string, Task>> = Object.freeze(Object.fromEntries(SUITE.map((t) => [t.id, t])));

/** Night runs to tick 24000 and the clock then restarts at 0. */
const NIGHTFALL = 12_000;
const MORNING_END = 6_000;

export interface Marks { passedNight?: boolean; lastTimeOfDay?: number }

/** Harness marks from world truth: items crafted, night passed. Mutates `marks`; pure over its inputs. */
export function applyMarks(
  s: Omit<BodyState, '_crafted' | '_passedNight' | '_lastTimeOfDay'>,
  marks: Marks,
  crafted: Record<string, number>,
): BodyState {
  const t = s.timeOfDay;
  // Only a clock that was read can prove night or dawn. A missing sample changes
  // nothing. Reads can be far apart (one long step), so any morning tick after a
  // night tick proves the clock went round; the wall cap ends well before noon.
  if (typeof t === 'number' && Number.isFinite(t)) {
    if (marks.lastTimeOfDay !== undefined && marks.lastTimeOfDay >= NIGHTFALL && t < MORNING_END) marks.passedNight = true;
    marks.lastTimeOfDay = t;
  }
  return { ...s, _crafted: crafted, _passedNight: !!marks.passedNight, _lastTimeOfDay: marks.lastTimeOfDay };
}
