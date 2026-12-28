"""Per arm × task: actions taken, deciding time vs elapsed time. Read-only over episodes.jsonl.

Definitions (stated in the table footer too):
- decisions: model calls that picked what to do next. Policy arms: one Choice per step. Agent arms:
  LLM model calls, which include turns that only read state.
- cells are median (min–max) per episode across the row's n episodes.
- decide s: time spent waiting on the model. Policy arms: exact, the sum of per-decision round trips.
  Agent arms: model calls × p50 latency, an estimate (~), because per-call times were not persisted.
- elapsed s: from the brain's first step until the goal (time_to_goal_s, exact). A failed episode ran
  to its step or time cap and has no goal time, so it uses wall_s minus the per-episode setup/teardown
  measured on successes (≈).
- decide %: decide s ÷ elapsed s, over the episodes in the row.
Night rows are included, but elapsed there is bounded by the night length (~575 s), not the model.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "brain" / "src"))
from mcbench.tasks import BY_ID  # noqa: E402 - the caps come from the suite, never restated here

RUNS = {
    "v2": ("bench-results/2026-09-28-v2/episodes.jsonl", {"jev", "kev", "clm"}),
    "v1": ("bench-results/2026-09-26-v1/episodes.jsonl", {"sonnet5", "terra"}),
}
ARMS = ["jev", "kev", "clm", "sonnet5", "terra"]
TASKS = ["logs16", "wood_tools", "cobble8", "iron1", "night"]


def load(root: Path) -> list[dict]:
    out = []
    for run, (path, arms) in RUNS.items():
        p = root / path
        if p.exists():
            out += [dict(json.loads(line), _run=run) for line in p.open() if json.loads(line)["arm"] in arms]
    return out


def decisions(r: dict) -> int:
    return int(r["model_calls"])


def decide_s(r: dict) -> tuple[float, bool]:
    if r["kind"] == "policy":
        return sum(d["ms"] for d in r["decisions"]) / 1000, True
    return r["model_calls"] * (r["latency_p50_ms"] or 0) / 1000, False


def main(root: Path) -> None:
    rows = load(root)
    setup = [r["wall_s"] - r["time_to_goal_s"] for r in rows if r["success"]]
    boot = st.median(setup) if setup else 0.0
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["task"])].append(r)
    def mmm(xs: list[float], fmt: str = ".0f", capped: bool = False) -> str:
        return f"{st.median(xs):{fmt}} ({min(xs):{fmt}}–{max(xs):{fmt}}{'*' if capped else ''})"

    def cap(r: dict) -> str | None:
        """Which task budget ended a failed episode: its step cap, or its wall-clock cap."""
        if r["success"] or r.get("error"):
            return None
        return "steps" if r["steps"] >= BY_ID[r["task"]].max_steps else "wall"

    print("| arm | run | task | n | success | fail | decisions | decide s | elapsed s | decide % |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        for task in TASKS:
            g = groups.get((arm, task))
            if not g:
                continue
            dec = [decide_s(r) for r in g]
            ela = [(r["time_to_goal_s"], True) if r["success"] else (max(0.0, r["wall_s"] - boot), False) for r in g]
            d_tot, e_tot = sum(d for d, _ in dec), sum(e for e, _ in ela)
            dmark = "" if all(x for _, x in dec) else "~"
            emark = "" if all(x for _, x in ela) else "≈"
            infra = sum(bool(r.get("error")) for r in g)
            fail = f"{sum(not r['success'] and not r.get('error') for r in g)}" + (f"+{infra} infra" if infra else "")
            print(
                f"| {arm} | {g[0]['_run']} | {task} | {len(g)} | {sum(r['success'] for r in g)} | {fail} | "
                f"{mmm([decisions(r) for r in g], capped=any(cap(r) == 'steps' for r in g))} | "
                f"{dmark}{mmm([d for d, _ in dec], '.1f')} | {emark}{mmm([e for e, _ in ela], capped=any(cap(r) == 'wall' for r in g))} | {dmark}{100 * d_tot / e_tot:.1f}% |"
            )
    print(
        f"\n~ agent arms: calls × p50, an estimate. ≈ includes failed episodes, whose elapsed is wall_s − {boot:.0f} s setup "
        f"(the median across {len(setup)} successful episodes).\n"
        "* on a max: at least one episode in the row ran out of that task budget. On decisions it hit the step cap "
        f"({', '.join(f'{t.id} {t.max_steps}' for t in BY_ID.values())}); on elapsed it hit the wall-clock cap "
        f"({', '.join(f'{t.id} {t.max_wall_s}s' for t in BY_ID.values())})."
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
