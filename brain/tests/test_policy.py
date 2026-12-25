"""The System One policy: legal-only candidates, one Choice, code executes."""

from __future__ import annotations

from mcbrain.policy import Observation, PolicyBrain, candidates, decision_state

from .fakes import FakeBody, ScriptedDecision

TREE = [{"position": {"x": 5, "y": 64, "z": 3}, "distance": 6.1, "veinSize": 5, "exposed": True, "block": "oak_log"}]
STONE = [{"position": {"x": 2, "y": 62, "z": 1}, "distance": 3.0, "veinSize": 30, "exposed": True, "block": "stone"}]
IRON = [{"position": {"x": 9, "y": 40, "z": 9}, "distance": 25.0, "veinSize": 4, "exposed": True, "block": "iron_ore"}]


def ob(inv: dict[str, int] | None = None, **kw: object) -> Observation:
    state = {
        "pos": {"x": 0, "y": 64, "z": 0},
        "health": 20,
        "food": 20,
        "inv": inv or {},
        "foodPortions": 0,
        "isDay": True,
    }
    return Observation(state=state, **kw)  # type: ignore[arg-type]


def ids(o: Observation) -> list[str]:
    return [a.id for a in candidates(o)]


def test_fresh_spawn_offers_trees_and_exploration_but_no_tools() -> None:
    got = ids(ob(trees=TREE))
    assert "fell_tree_0" in got and "explore_north" in got and "wait" in got
    assert not any(i.startswith("craft_") for i in got), "nothing is affordable with an empty bag"
    assert "mine_stone" not in got, "no pickaxe, no mining"


def test_crafting_is_only_offered_when_affordable_and_3x3_needs_a_table() -> None:
    got = ids(ob({"oak_log": 3}))
    assert "craft_crafting_table" in got and "craft_wooden_pickaxe" not in got
    with_table = ob(
        {"oak_log": 3, "crafting_table": 1},
        tables=[{"position": {"x": 1, "y": 64, "z": 0}, "distance": 1.5, "block": "crafting_table"}],
    )
    got = ids(with_table)
    assert "craft_wooden_pickaxe" in got and "place_crafting_table" not in got


def test_carrying_a_table_without_one_nearby_offers_to_place_it() -> None:
    assert "place_crafting_table" in ids(ob({"crafting_table": 1}))


def test_buried_stone_is_reached_by_a_shaft_not_an_unreachable_vein() -> None:
    """2026-09-26: dig_vein at buried stone dug 0 blocks, 27 times in one episode."""
    buried = [{**STONE[0], "exposed": False}]
    got = ids(ob({"wooden_pickaxe": 1}, stone=buried))
    assert "mine_stone" not in got and "dig_down_to_stone" in got
    shaft = next(a for a in candidates(ob({"wooden_pickaxe": 1}, stone=buried)) if a.id == "dig_down_to_stone")
    digs = [args for tool, args in shaft.steps if tool == "dig_block"]
    assert shaft.tolerant and all(a["x"] == 1 and a["z"] == 0 for a in digs), "one block east, never underfoot"


def test_a_wooden_pick_is_never_offered_iron() -> None:
    got = ids(ob({"wooden_pickaxe": 1}, stone=STONE, iron=IRON))
    assert "mine_stone" in got and "mine_iron" not in got
    assert "mine_iron" in ids(ob({"stone_pickaxe": 1}, iron=IRON))


def test_creepers_are_fled_never_fought() -> None:
    got = ids(ob(entities=[{"name": "creeper", "distance": 4, "position": {"x": 3, "y": 64, "z": 0}}]))
    assert "flee_hostile" in got and "fight_hostile" not in got


def test_state_is_bounded_and_carries_the_goal() -> None:
    s = decision_state("collect 16 logs", ob(trees=TREE), ["x" * 3000] * 10)
    assert s["goal"] == "collect 16 logs"
    import json

    assert len(json.dumps(s)) <= 6000 or not s["recent_actions"]


def _tools() -> dict[str, object]:
    return {
        "find_blocks": lambda b, name, **_: TREE if "log" in name else "No 'x' found within 48 blocks.",
        "look_around": {"entities": []},
        "dig_vein": "Dug 5 block(s) of oak_log (vein exhausted). Inventory change: +5 oak_log.",
        "collect_ground_items": "No dropped items nearby.",
    }


async def test_one_step_observes_asks_once_and_executes_the_choice() -> None:
    tools = _tools()

    def dig(b: FakeBody, **_: object) -> str:
        b._state["inv"] = {"oak_log": 5}  # the world really changed
        return "Dug 5 block(s) of oak_log (vein exhausted). Inventory change: +5 oak_log."

    tools["dig_vein"] = dig
    body = FakeBody(tools=tools)
    model = ScriptedDecision(["fell_tree_0"])
    brain = PolicyBrain(model, body, "collect 16 logs")  # type: ignore[arg-type]
    d = await brain.step()
    assert d.action == "fell_tree_0" and d.ok and d.confidence == 0.6
    assert d.server_latency_ms == 1.5 and d.usage["inputTokens"] == 100
    ((state, questions),) = model.requests
    assert set(questions) == {"next_action"}
    assert "fell_tree_0" in questions["next_action"].options  # type: ignore[union-attr]
    assert ("dig_vein", {"x": 5, "y": 64, "z": 3, "maxBlocks": 24}) in body.calls
    assert body.busy == [True, False], "the body is told a deliberate action is in flight"
    assert brain.history[-1].startswith("fell_tree_0: ok")


async def test_placement_walks_a_ring_instead_of_failing_on_one_blocked_spot() -> None:
    """2026-09-26: a fixed +1x spot inside a trunk failed 24× in a row for every model."""
    from mcbrain.policy import place_near
    from mcbrain.sidecar import ToolOutcome

    def place(b: FakeBody, item: str, x: int, y: int, z: int) -> ToolOutcome:
        if (x, z) == (-3, 5):  # only the spot WEST of a body at x=-3.5 is free
            return ToolOutcome(ok=True, text=f"Placed {item}", data=None)
        return ToolOutcome(ok=False, text="occupied by oak_log", data=None)

    body = FakeBody(state={"pos": {"x": -3.5, "y": 64, "z": 5.2}}, tools={"place_block": place})
    out = place_near(body, "crafting_table")  # type: ignore[arg-type]
    assert out.ok
    tried = [(a["x"], a["z"]) for _, a in body.calls]
    assert tried[0] == (-3, 5), "floor(-3.5)=-4, so +1x is -3 — int() would have said -2"


async def test_an_action_that_failed_twice_running_is_withheld_once() -> None:
    from mcbrain.sidecar import ToolOutcome

    tools = {**_tools(), "dig_vein": ToolOutcome(ok=False, text="out of reach", data=None)}
    model = ScriptedDecision(["fell_tree_0", "fell_tree_0", "explore_north"])
    brain = PolicyBrain(model, FakeBody(tools=tools), "logs")  # type: ignore[arg-type]
    await brain.step()
    await brain.step()
    await brain.step()
    third = model.requests[2][1]["next_action"].options  # type: ignore[union-attr]
    assert "fell_tree_0" not in third and "explore_north" in third


async def test_a_gather_that_gains_nothing_is_a_failure_whatever_the_tool_said() -> None:
    body = FakeBody(tools=_tools())  # dig_vein says "+5 oak_log" but the fake bag never changes
    brain = PolicyBrain(ScriptedDecision(["fell_tree_0"]), body, "logs")  # type: ignore[arg-type]
    d = await brain.step()
    assert not d.ok and d.outcome.startswith("no items gained")


def test_wait_spends_game_time_so_a_night_can_pass() -> None:
    w = next(a for a in candidates(ob()) if a.id == "wait")
    assert w.wait_s > 0 and w.steps == (("stop_moving", {}),)


async def test_a_failed_decision_is_recorded_not_raised() -> None:
    brain = PolicyBrain(ScriptedDecision([RuntimeError("503")]), FakeBody(tools=_tools()), "g")  # type: ignore[arg-type]
    d = await brain.step()
    assert d.action == "error" and not d.ok and "503" in (d.error or "")
