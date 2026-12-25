"""The System One brain: a decision model picks the next macro-action; code executes it.

A System One model (Jev, Kev, CLM) returns typed judgments, not tool calls. So the harness
splits the work the way the TypeSafe guidance says to:

- **Facts are code.** ``observe()`` reads the body (state + a few perception tools) and
  ``candidates()`` builds only the macro-actions that are LEGAL and GROUNDED right now:
  "fell the oak_log tree at (12,70,-3)" exists only when find_blocks saw one; "craft a
  wooden_pickaxe" only when the bag can pay for it (or a table is in reach for 3×3 recipes).
  Illegal options never dilute the Choice's distribution.
- **Judgment is the model.** One ``Choice`` over those candidate ids (plus ``wait``) asks
  which action best advances the goal from this state. Each option carries a description.
- **Execution is code.** A macro-action is one to three sidecar tool calls (the same 54 tools
  the LLM brain calls, the same composite ones the turn-economy doctrine recommends).

Every decision is recorded (state size, options, answer distribution, confidence, model id,
latency, usage) so the benchmark can compare the System One models to an LLM *on the same
alphabet* (``LLMDecisionModel``), separating "which model" from "picker vs free tool calling".
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from strands.experimental.decisions import Choice, DecisionModel

from .config import cfg
from .sidecar import Body, ToolOutcome

Step = tuple[str, dict[str, Any]]

LOGS = ("oak_log", "birch_log", "spruce_log", "jungle_log", "acacia_log", "dark_oak_log", "mangrove_log", "cherry_log")
STONE = ("stone", "cobblestone", "deepslate", "andesite", "diorite", "granite")
COAL = ("coal_ore", "deepslate_coal_ore")
IRON = ("iron_ore", "deepslate_iron_ore")
FOOD_MOBS = ("cow", "pig", "sheep", "chicken", "rabbit")
HOSTILE = (
    "zombie",
    "skeleton",
    "spider",
    "creeper",
    "husk",
    "drowned",
    "stray",
    "witch",
    "cave_spider",
    "slime",
    "phantom",
    "enderman",
)
PICKS = ("netherite_pickaxe", "diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe")
SWORDS = ("netherite_sword", "diamond_sword", "iron_sword", "stone_sword", "wooden_sword")
AXES = ("netherite_axe", "diamond_axe", "iron_axe", "stone_axe", "wooden_axe")
PLANKS_SUFFIX = "_planks"


@dataclass
class Observation:
    state: dict[str, Any]
    trees: list[dict[str, Any]] = field(default_factory=list)
    stone: list[dict[str, Any]] = field(default_factory=list)
    coal: list[dict[str, Any]] = field(default_factory=list)
    iron: list[dict[str, Any]] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    furnaces: list[dict[str, Any]] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    drops: int = 0
    obs_ms: float = 0.0

    @property
    def inv(self) -> dict[str, int]:
        return dict(self.state.get("inv") or {})

    @property
    def pos(self) -> dict[str, float]:
        return self.state.get("pos") or {"x": 0, "y": 0, "z": 0}


def _clusters(out: ToolOutcome) -> list[dict[str, Any]]:
    return [c for c in out.data if isinstance(c, dict) and "position" in c] if isinstance(out.data, list) else []


def observe(body: Body) -> Observation:
    """Facts, from code. Four find_blocks + one look_around; each is cheap and read-only."""
    t0 = time.perf_counter()
    state = body.state()
    r = cfg.policy.search_radius
    ob = Observation(state=state)
    ob.trees = _clusters(body.call("find_blocks", name=",".join(LOGS), maxDistance=r, count=3))
    ob.stone = _clusters(body.call("find_blocks", name=",".join(STONE), maxDistance=min(r, 24), count=3))
    ores = _clusters(body.call("find_blocks", name=",".join(COAL + IRON), maxDistance=min(r, 32), count=6))
    ob.coal = [c for c in ores if c.get("block") in COAL][:2]
    ob.iron = [c for c in ores if c.get("block") in IRON][:2]
    stations = _clusters(body.call("find_blocks", name="crafting_table,furnace", maxDistance=24, count=4))
    ob.tables = [c for c in stations if c.get("block") == "crafting_table"]
    ob.furnaces = [c for c in stations if c.get("block") == "furnace"]
    around = body.call("look_around", radius=16)
    ents = around.data.get("entities", []) if isinstance(around.data, dict) else []
    ob.entities = [e for e in ents if isinstance(e, dict)]
    # Only drops collect_ground_items can reach (radius 8): v1 counted look_around's 16 and
    # offered pickups that could only fail (CLM iron1, 2026-09-26: collect_drops! loops).
    ob.drops = sum(1 for e in ob.entities if e.get("name") == "item" and float(e.get("distance", 99)) <= 8)
    ob.obs_ms = (time.perf_counter() - t0) * 1000
    return ob


def _has(inv: dict[str, int], names: tuple[str, ...]) -> str | None:
    return next((n for n in names if inv.get(n, 0) > 0), None)


def _count(inv: dict[str, int], pred: Callable[[str], bool]) -> int:
    return sum(c for n, c in inv.items() if pred(n))


def _fmt(p: dict[str, Any]) -> str:
    return f"({int(p['x'])}, {int(p['y'])}, {int(p['z'])})"


def _near_table(ob: Observation) -> dict[str, Any] | None:
    return next((t for t in ob.tables if float(t.get("distance", 99)) <= 4.0), None)


def _craftable(ob: Observation, item: str) -> bool:
    """A conservative, code-owned affordability check (craft_item itself is the final word)."""
    inv = ob.inv
    logs = _count(inv, lambda n: n.endswith("_log"))
    planks = _count(inv, lambda n: n.endswith(PLANKS_SUFFIX)) + 4 * logs
    sticks = inv.get("stick", 0) + 2 * planks  # 2 planks → 4 sticks
    cobble = inv.get("cobblestone", 0) + inv.get("cobbled_deepslate", 0)
    table = _near_table(ob) is not None
    need = {
        "crafting_table": planks >= 4,
        "stick": planks >= 2,
        "wooden_pickaxe": table and planks >= 5,
        "wooden_sword": table and planks >= 3,
        "wooden_axe": table and planks >= 5,
        "stone_pickaxe": table and cobble >= 3 and sticks >= 2,
        "stone_sword": table and cobble >= 2 and sticks >= 1,
        "furnace": table and cobble >= 8,
        "torch": inv.get("coal", 0) + inv.get("charcoal", 0) >= 1 and sticks >= 1,
    }
    return need.get(item, False)


@dataclass(frozen=True)
class MacroAction:
    """One legal next move: an id the model picks, a description it reads, the tool steps code runs."""

    id: str
    description: str
    steps: tuple[Step, ...] = ()
    #: Placement that searches a ring of spots around the body instead of one fixed offset.
    #: The 2026-09-26 run placed at +1x only and failed 24× in a row wherever a trunk or leaf
    #: stood there — a harness defect every model then "chose"; see ``place_near``.
    place_ring: bool = False
    #: Keep going past a failed step (a shaft meets air pockets); the bag decides success.
    tolerant: bool = False
    #: Seconds of game time this action spends after its steps (only `wait`).
    wait_s: float = 0.0

    def run(self, body: Body) -> list[ToolOutcome]:
        """Run the steps in order; stop at the first failure (its advice is the outcome)."""
        if self.place_ring:
            return [place_near(body, "crafting_table")]
        outs: list[ToolOutcome] = []
        for tool, args in self.steps:
            out = body.call(tool, **args)
            outs.append(out if out.ok or not self.tolerant else ToolOutcome(ok=True, text=f"(skipped: {out.short(80)})", data=None))
            if not out.ok and not self.tolerant:
                break
        if self.wait_s:
            time.sleep(self.wait_s)
        return outs


#: Placement ring: the 8 neighbours at foot level, then one block up, nearest first.
RING: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dy in (0, 1) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
)


def place_near(body: Body, item: str) -> ToolOutcome:
    """Place ``item`` at the first free spot in RING; the last refusal is the outcome."""
    p = body.state().get("pos") or {"x": 0, "y": 0, "z": 0}
    # floor, not int(): int(-3.5) is -3, one block east of a body standing at x=-3.5.
    x0, y0, z0 = math.floor(p["x"]), math.floor(p["y"]), math.floor(p["z"])
    last = ToolOutcome(ok=False, text="no spot tried", data=None)
    for dx, dy, dz in RING:
        last = body.call("place_block", item=item, x=x0 + dx, y=y0 + dy, z=z0 + dz)
        if last.ok:
            return last
    return last


def _dig_column(pos: dict[str, Any], depth: int) -> tuple[Step, ...]:
    """dig_block steps for a 1×1 shaft offset one block east (never dig the block you stand on)."""
    x, y, z = math.floor(pos["x"]) + 1, math.floor(pos["y"]), math.floor(pos["z"])
    return tuple(("dig_block", {"x": x, "y": y - d, "z": z}) for d in range(0, depth + 1))


def _xyz(p: dict[str, Any]) -> dict[str, Any]:
    return {"x": p["x"], "y": p["y"], "z": p["z"]}


COLLECT: Step = ("collect_ground_items", {"radius": 8})
#: Macro-actions whose success is measured by the bag, not by the tool's return.
GATHERS = ("fell_tree", "mine_", "dig_down", "hunt_animal", "collect_drops")
#: POLICY_WAIT_S lives in config; mirrored here for the MacroAction default.
WAIT_S = float(cfg.policy.wait_s)
CRAFT_ORDER = ("crafting_table", "wooden_pickaxe", "wooden_sword", "stone_pickaxe", "stone_sword", "furnace", "torch", "wooden_axe")
SHELTER_BLOCKS = ("cobblestone", "dirt", "cobbled_deepslate")


def _tree_actions(ob: Observation, axe: str | None) -> list[MacroAction]:
    equip: tuple[Step, ...] = (("equip_item", {"item": axe}),) if axe else ()
    return [
        MacroAction(
            f"fell_tree_{i}",
            f"Fell the {t.get('block')} tree ({t.get('veinSize')} logs) at {_fmt(t['position'])}, {t.get('distance')} blocks away, and pick up the logs.",
            (*equip, ("dig_vein", {**_xyz(t["position"]), "maxBlocks": 24}), COLLECT),
        )
        for i, t in enumerate(ob.trees[:2])
    ]


def _craft_actions(ob: Observation) -> list[MacroAction]:
    out: list[MacroAction] = []
    for item in CRAFT_ORDER:
        if ob.inv.get(item, 0) and item != "torch":
            continue  # one of each tool/station is enough for this suite
        if item == "crafting_table" and _near_table(ob):
            continue  # one in reach already: a second is a wasted step (all three models took it, 2026-09-26 ablation)
        if not _craftable(ob, item):
            continue
        count = 4 if item == "torch" else 1
        out.append(
            MacroAction(
                f"craft_{item}",
                f"Craft {count} {item} (intermediates such as planks and sticks are chained automatically).",
                (("craft_item", {"item": item, "count": count}),),
            )
        )
    return out


def _table_actions(ob: Observation) -> list[MacroAction]:
    if _near_table(ob):
        return []
    out: list[MacroAction] = []
    if ob.inv.get("crafting_table", 0):
        out.append(
            MacroAction(
                "place_crafting_table",
                "Place a crafting table next to you so 3×3 recipes (pickaxes, swords, furnace) become craftable here.",
                (),
                place_ring=True,
            )
        )
    if ob.tables:
        t = ob.tables[0]
        out.append(
            MacroAction(
                "walk_to_table",
                f"Walk to the crafting table at {_fmt(t['position'])} ({t.get('distance')} blocks) to use 3×3 recipes.",
                (("go_to", {**_xyz(t["position"]), "range": 2}),),
            )
        )
    return out


def _mining_actions(ob: Observation, pick: str | None) -> list[MacroAction]:
    if not pick:
        return []  # no pickaxe, no mining: stone drops nothing by hand
    equip: Step = ("equip_item", {"item": pick})
    out: list[MacroAction] = []
    exposed = [s for s in ob.stone if s.get("exposed")]
    if exposed:
        s = exposed[0]
        out.append(
            MacroAction(
                "mine_stone",
                f"Mine the exposed {s.get('block')} patch ({s.get('veinSize')} blocks) at {_fmt(s['position'])} with the {pick} and pick up the cobblestone.",
                (equip, ("dig_vein", {**_xyz(s["position"]), "also": "cobblestone,andesite,diorite,granite", "maxBlocks": 12}), COLLECT),
            )
        )
    elif ob.stone:
        # Buried stone: dig_vein from the surface cannot reach it (it digs nothing and says
        # "is the position right?" — 2026-09-26, 27× in one episode). Dig the column down to
        # it instead: dig_block walks into range per block, and each dug stone drops cobble.
        out.append(
            MacroAction(
                "dig_down_to_stone",
                f"Dig straight down through the ground under you with the {pick} to reach the buried stone ~{int(ob.pos['y'] - ob.stone[0]['position']['y'])} blocks below, collecting what drops.",
                (equip, *_dig_column(ob.pos, depth=6), COLLECT),
                tolerant=True,
            )
        )
    for kind, veins in (("coal", ob.coal), ("iron", ob.iron)):
        if kind == "iron" and pick == "wooden_pickaxe":
            continue  # a wooden pick drops nothing from iron ore — a fact, not a preference
        out += [
            MacroAction(
                f"mine_{kind}",
                f"Mine the {v.get('block')} vein ({v.get('veinSize')} blocks, exposed={v.get('exposed')}) at {_fmt(v['position'])}, {v.get('distance')} blocks away, with the {pick}.",
                (equip, ("dig_vein", {**_xyz(v["position"]), "also": v.get("block"), "maxBlocks": 16}), COLLECT),
            )
            # Buried ore is unreachable to dig_vein from the surface (same zero-dig as stone);
            # only exposed veins are offered. A shaft or exploration gets to the rest.
            for v in [v for v in veins if v.get("exposed")][:1]
        ]
    return out


def _nearest(ob: Observation, names: tuple[str, ...]) -> dict[str, Any] | None:
    hits = sorted((e for e in ob.entities if e.get("name") in names), key=lambda e: float(e.get("distance", 99)))
    return hits[0] if hits else None


def _danger_actions(ob: Observation, sword: str | None) -> list[MacroAction]:
    h = _nearest(ob, HOSTILE)
    if h is None:
        return []
    out: list[MacroAction] = []
    if h.get("name") != "creeper":  # punching a primed creeper is the death creeper_flee exists to avoid
        out.append(
            MacroAction(
                "fight_hostile",
                f"Fight the {h.get('name')} {h.get('distance')} blocks away until it dies (auto-equips your best weapon{'' if sword else ' — you have no sword'}).",
                (("attack_entity", {"entity": str(h.get("name")), "until": "dead", "minHealth": 8, "timeoutSec": 20}),),
            )
        )
    me = ob.pos
    hp = h.get("position") or me
    dx, dz = me["x"] - hp["x"], me["z"] - hp["z"]
    norm = max(1e-6, (dx * dx + dz * dz) ** 0.5)
    away = {"x": round(me["x"] + 14 * dx / norm), "y": round(me["y"]), "z": round(me["z"] + 14 * dz / norm), "range": 3}
    out.append(MacroAction("flee_hostile", f"Run ~14 blocks directly away from the {h.get('name')}.", (("go_to", away),)))
    return out


def _food_actions(ob: Observation) -> list[MacroAction]:
    out: list[MacroAction] = []
    food = float(ob.state.get("food") or 20)
    has_meal = bool(ob.state.get("foodPortions"))
    a = _nearest(ob, FOOD_MOBS)
    if a is not None and (food < 16 or not has_meal):
        out.append(
            MacroAction(
                "hunt_animal",
                f"Kill the {a.get('name')} {a.get('distance')} blocks away for food and pick up the drop.",
                (("attack_entity", {"entity": str(a.get("name")), "until": "dead", "timeoutSec": 20}), COLLECT),
            )
        )
    if has_meal and food <= 16:
        out.append(MacroAction("eat", "Eat the best food in your bag.", (("eat", {}),)))
    return out


def _shelter_action(ob: Observation) -> list[MacroAction]:
    inv = ob.inv
    usable = {n: c for n, c in inv.items() if n in SHELTER_BLOCKS or n.endswith(PLANKS_SUFFIX)}
    if sum(usable.values()) < 28 or ob.state.get("isDay") is not False:
        return []
    item = max(usable, key=lambda n: usable[n])
    me = ob.pos
    anchor = {"x": math.floor(me["x"]) - 1, "y": math.floor(me["y"]), "z": math.floor(me["z"]) - 1}
    return [
        MacroAction(
            "build_shelter",
            f"Build a 3×3×3 {item} box shelter around yourself for the night (no door).",
            (("build_structure", {"shape": "box", "item": item, "anchor": anchor, "width": 3, "depth": 3, "height": 3, "door": "none"}),),
        )
    ]


def _movement_actions(ob: Observation) -> list[MacroAction]:
    me = ob.pos
    out = [
        MacroAction(
            f"explore_{label}",
            f"Walk ~24 blocks {label} to find new resources.",
            (("go_to", {"x": round(me["x"] + dx), "y": round(me["y"]), "z": round(me["z"] + dz), "range": 4}),),
        )
        for label, dx, dz in (("north", 0, -24), ("east", 24, 0))
    ]
    # `wait` passes game time (≈5 s): a no-op step is instantaneous, so the night task's
    # decision budget ran out long before dawn for any arm that waited correctly (2026-09-26 run).
    out.append(
        MacroAction(
            "wait",
            "Do nothing this step (only when every other option is worse, e.g. safe inside a shelter at night).",
            (("stop_moving", {}),),
            wait_s=WAIT_S,
        )
    )
    return out


def candidates(ob: Observation) -> list[MacroAction]:
    """Only the actions that are legal and grounded in THIS observation, most urgent first."""
    inv = ob.inv
    pick, sword, axe = _has(inv, PICKS), _has(inv, SWORDS), _has(inv, AXES)
    drops: list[MacroAction] = (
        [MacroAction("collect_drops", f"Pick up the {ob.drops} dropped item(s) lying within 8 blocks.", (COLLECT,))] if ob.drops else []
    )
    ordered = [
        *_danger_actions(ob, sword),
        *_food_actions(ob),
        *_tree_actions(ob, axe),
        *_craft_actions(ob),
        *_table_actions(ob),
        *_mining_actions(ob, pick),
        *drops,
        *_shelter_action(ob),
    ]
    tail = _movement_actions(ob)  # explore + wait always survive the cap
    return ordered[: max(0, cfg.policy.max_candidates - len(tail))] + tail


def decision_state(goal: str, ob: Observation, history: list[str]) -> dict[str, Any]:
    """The compact, observable projection the model judges from (bounded by POLICY_STATE_CHARS)."""
    s = ob.state
    state: dict[str, Any] = {
        "goal": goal,
        "vitals": {
            "health": s.get("health"),
            "food": s.get("food"),
            "day": s.get("isDay"),
            "timeOfDay": s.get("timeOfDay"),
        },
        "position": ob.pos,
        "inventory": ob.inv,
        "nearby": {
            "trees": [f"{t.get('block')} x{t.get('veinSize')} at {t.get('distance')}m" for t in ob.trees],
            "stone": [f"{t.get('block')} x{t.get('veinSize')} at {t.get('distance')}m" for t in ob.stone],
            "ores": [
                f"{t.get('block')} x{t.get('veinSize')} at {t.get('distance')}m exposed={t.get('exposed')}" for t in ob.coal + ob.iron
            ],
            "crafting_table": [f"{t.get('distance')}m" for t in ob.tables],
            "mobs": [f"{e.get('name')} {e.get('distance')}m" for e in ob.entities if e.get("name") not in ("item", "player")][:6],
        },
        "threats": s.get("threats") or [],
        "recent_actions": history[-4:],
    }
    text = json.dumps(state, ensure_ascii=False)
    recent: list[str] = list(history[-4:])
    while len(text) > cfg.policy.state_chars and recent:
        recent = recent[1:]
        state["recent_actions"] = recent
        text = json.dumps(state, ensure_ascii=False)
    return state


#: The instruction every policy arm gets — ONE string for all models, so the comparison is fair.
#: Ablation 2026-09-26 (4 fixed scenes, same request per model):
#: long → Jev 3/4, Kev 3/4, CLM 1/4 (CLM collapsed to `wait` at 0.8); short → 3/4, 3/4, 4/4.
#: A contrastive encoder is sensitive to instruction text that shares words with an option
#: ("Stay alive first…" vs the `wait` description); Jev and Kev were not.
INSTRUCTION_VARIANTS: dict[str, str] = {
    "short": "Which action best advances the `goal`?",
    "long": (
        "You control a Minecraft survival bot. Given its `goal`, `vitals`, `inventory`, `nearby` resources and `recent_actions`, "
        "choose the ONE next action that most directly advances the goal. Stay alive first: handle close threats and hunger when they matter. "
        "Follow the tech tree (logs → crafting table → wooden pickaxe → cobblestone → stone tools → coal/iron). Avoid repeating an action that just failed."
    ),
}
INSTRUCTIONS = INSTRUCTION_VARIANTS.get(cfg.policy.instructions, INSTRUCTION_VARIANTS["short"])


@dataclass
class Decision:
    step: int
    action: str
    confidence: float | None
    top: list[tuple[str, float]]
    model_id: str | None
    latency_ms: float
    server_latency_ms: float | None
    usage: dict[str, int]
    options: int
    state_chars: int
    outcome: str = ""
    ok: bool = True
    error: str | None = None


class PolicyBrain:
    """Observe → candidates → one Choice → execute. One decision per ``step()``."""

    def __init__(self, model: DecisionModel, body: Body, goal: str) -> None:
        self.model = model
        self.body = body
        self.goal = goal
        self.history: list[str] = []
        self.decisions: list[Decision] = []

    def _dead_ends(self) -> set[str]:
        """Actions whose last TWO attempts both failed: a fact the world already stated twice."""
        tail = self.decisions[-2:]
        if len(tail) == 2 and tail[0].action == tail[1].action and not tail[0].ok and not tail[1].ok:
            return {tail[0].action}
        return set()

    async def step(self) -> Decision:
        ob = observe(self.body)
        dead = self._dead_ends()
        acts = [a for a in candidates(ob) if a.id not in dead]
        state = decision_state(self.goal, ob, self.history)
        q = {"next_action": Choice(instructions=INSTRUCTIONS, options={a.id: a.description for a in acts})}
        t0 = time.perf_counter()
        try:
            resp = await self.model.ask(state, q)
        except Exception as err:  # noqa: BLE001 - a failed decision is data, not a crash
            d = Decision(
                len(self.decisions) + 1,
                "error",
                None,
                [],
                None,
                (time.perf_counter() - t0) * 1000,
                None,
                {},
                len(acts),
                len(json.dumps(state)),
                ok=False,
                error=f"{type(err).__name__}: {err}"[:300],
            )
            self.decisions.append(d)
            return d
        latency = (time.perf_counter() - t0) * 1000
        ans = resp.answers["next_action"]
        top = sorted(ans.probabilities.items(), key=lambda kv: -kv[1])[:3]  # type: ignore[union-attr]
        usage = dict(resp.usage) if resp.usage else {}
        d = Decision(
            step=len(self.decisions) + 1,
            action=ans.choice,  # type: ignore[union-attr]
            confidence=ans.confidence,
            top=[(k, round(v, 4)) for k, v in top],
            model_id=resp.model_id,
            latency_ms=round(latency, 1),
            server_latency_ms=getattr(self.model, "last_server_latency_ms", None),
            usage={k: int(v) for k, v in usage.items() if isinstance(v, (int, float))},
            options=len(acts),
            state_chars=len(json.dumps(state)),
        )
        act = next((a for a in acts if a.id == d.action), None)
        if act is None:
            d.ok, d.error = False, f"model chose {d.action!r}, not one of the offered ids"
        else:
            before = ob.inv
            self.body.set_busy(True)
            try:
                outs = act.run(self.body)
            finally:
                self.body.set_busy(False)
            d.ok = all(o.ok for o in outs)
            d.outcome = " | ".join(o.short(160) for o in outs)[:400]
            if d.ok and act.id.startswith(GATHERS):
                # A gather that gathered nothing did not succeed, whatever the transport said
                # (2026-09-26: 27 "ok" mine_stone steps from a wedged body, bag unchanged).
                after = dict(self.body.state().get("inv") or {})
                gained = {n: c - before.get(n, 0) for n, c in after.items() if c > before.get(n, 0)}
                if not gained:
                    d.ok = False
                    d.outcome = f"no items gained — {d.outcome}"[:400]
        verdict = "ok" if d.ok else "FAILED"
        said = re.sub(r"\s+", " ", d.outcome or d.error or "")[:140]
        self.history.append(f"{d.action}: {verdict} — {said}")
        self.decisions.append(d)
        return d
