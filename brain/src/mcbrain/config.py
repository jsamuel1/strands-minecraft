"""Every tunable in one registry — the Python twin of ``src/config.ts`` (see HARDCODING.md).

Class-(b) knobs only: budgets, windows, cadences a deployment may want to turn. Each
has an env override and a one-line reason for its default. Protocol constants stay next
to the code that speaks the protocol; per-situation decisions belong to the model.

Values are read at import, like the TS registry. Tests that need different numbers
construct the objects that take them (``NoteQueue(cap=…)``) instead of re-importing.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field


def num(name: str, fallback: float) -> float:
    """Env number with fallback; empty or garbage falls back rather than NaN-ing a timer."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return fallback
    try:
        value = float(raw)
    except ValueError:
        return fallback
    return value if math.isfinite(value) else fallback


def integer(name: str, fallback: int) -> int:
    return int(num(name, fallback))


def string(name: str, fallback: str) -> str:
    raw = os.environ.get(name)
    return raw.strip() if raw and raw.strip() else fallback


def flag(name: str, fallback: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return fallback
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def names(name: str, fallback: tuple[str, ...] = ()) -> tuple[str, ...]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return fallback
    parts = tuple(p.strip() for p in raw.split(",") if p.strip())
    return parts or fallback


@dataclass(frozen=True)
class SessionCfg:
    #: SESSION_WINDOW — 120 messages; floor 8, below which one agentic exchange cannot fit.
    window: int = field(default_factory=lambda: max(8, integer("SESSION_WINDOW", 120)))
    #: THROTTLE_RETRY_MS — one jittered retry after a throttle on a shared quota, then out.
    throttle_retry_ms: int = field(default_factory=lambda: max(0, integer("THROTTLE_RETRY_MS", 2_000)))
    #: HISTORY_AUDIT — walk the whole history after every fold/trim (issue #14 hunting).
    audit: bool = field(default_factory=lambda: flag("HISTORY_AUDIT"))


@dataclass(frozen=True)
class NotesCfg:
    #: NOTES_CAP — 40 pending notes; beyond it sightings are evicted before consequences.
    cap: int = field(default_factory=lambda: integer("NOTES_CAP", 40))
    #: NOTES_FRESH_MS — 30s verbatim; older notes are stamped with their age.
    fresh_ms: int = field(default_factory=lambda: integer("NOTES_FRESH_MS", 30_000))
    #: NOTES_USABLE_MS — 120s: a perishable note past this never reaches the mind.
    usable_ms: int = field(default_factory=lambda: integer("NOTES_USABLE_MS", 120_000))


@dataclass(frozen=True)
class JourneyCfg:
    #: JOURNEY_MAX_ITERATIONS — runaway guard; hit only when lost.
    max_iterations: int = field(default_factory=lambda: integer("JOURNEY_MAX_ITERATIONS", 500))
    #: JOURNEY_MAX_WALL_MS — 2h: longer than any real errand, short enough to notice a loop.
    max_wall_ms: int = field(default_factory=lambda: integer("JOURNEY_MAX_WALL_MS", 2 * 60 * 60 * 1000))
    #: JOURNEY_COOLDOWN_MS — 3s between steps: a journey must not monopolise the model.
    cooldown_ms: int = field(default_factory=lambda: integer("JOURNEY_COOLDOWN_MS", 3_000))
    #: JOURNEY_YIELD_MAX_MS — 60s max a step defers to live turns before proceeding anyway.
    yield_max_ms: int = field(default_factory=lambda: integer("JOURNEY_YIELD_MAX_MS", 60_000))
    #: JOURNEY_MAX_WAITS — 6 consecutive [WAITING:] steps before patience reads as a stall.
    max_consecutive_waits: int = field(default_factory=lambda: integer("JOURNEY_MAX_WAITS", 6))
    #: JOURNEY_WAIT_COOLDOWN_MS — 15s: a waiting step should not buy a model call in 3s.
    wait_cooldown_ms: int = field(default_factory=lambda: integer("JOURNEY_WAIT_COOLDOWN_MS", 15_000))
    #: JOURNEY_KEEP — newest journeys worth keeping on disk.
    keep: int = field(default_factory=lambda: integer("JOURNEY_KEEP", 10))


@dataclass(frozen=True)
class ThinkerCfg:
    #: THINKER_INTERVAL_MS — 90s idle-reflection cadence.
    interval_ms: int = field(default_factory=lambda: integer("THINKER_INTERVAL_MS", 90_000))
    #: THINKER_DISABLED — calm the idle mind (shared quota, benchmarks).
    disabled: bool = field(default_factory=lambda: flag("THINKER_DISABLED"))


@dataclass(frozen=True)
class ReflexCfg:
    #: REFLEX_COOLDOWN_MS — 15s: a burst of danger buys one focused turn, not a fork storm.
    cooldown_ms: int = field(default_factory=lambda: integer("REFLEX_COOLDOWN_MS", 15_000))
    #: REFLEX_DISABLED — no urgent turns from the body (the body's own spinal cord still runs).
    disabled: bool = field(default_factory=lambda: flag("REFLEX_DISABLED"))


@dataclass(frozen=True)
class SidecarCfg:
    #: SIDECAR_URL — the Node body sidecar (src/sidecar.ts); loopback by default.
    url: str = field(default_factory=lambda: string("SIDECAR_URL", "http://127.0.0.1:3010"))
    #: SIDECAR_POLL_MS — 20s long-poll: under the sidecar's 25s ceiling.
    poll_ms: int = field(default_factory=lambda: integer("SIDECAR_POLL_MS", 20_000))
    #: SIDECAR_TOOL_TIMEOUT_S — 180s: dig_vein/attack defaults run up to 90s, plus headroom.
    tool_timeout_s: int = field(default_factory=lambda: integer("SIDECAR_TOOL_TIMEOUT_S", 180))


@dataclass(frozen=True)
class PolicyCfg:
    #: POLICY_CANDIDATES — 12 macro-actions per decision: enough to cover the tech step
    #: in reach, few enough that a Choice's confidence still means something.
    max_candidates: int = field(default_factory=lambda: integer("POLICY_CANDIDATES", 12))
    #: POLICY_STEP_COOLDOWN_MS — 250ms between decisions: the body needs a tick to settle.
    step_cooldown_ms: int = field(default_factory=lambda: integer("POLICY_STEP_COOLDOWN_MS", 250))
    #: POLICY_SEARCH_RADIUS — 48 blocks: past the loaded view at VIEW_DISTANCE 6 finds nothing.
    search_radius: int = field(default_factory=lambda: integer("POLICY_SEARCH_RADIUS", 48))
    #: POLICY_STATE_CHARS — 6000 chars ≈ 1.5k tokens: under CLM's 2,048 and Kev's 8,192 row limits.
    state_chars: int = field(default_factory=lambda: integer("POLICY_STATE_CHARS", 6_000))
    #: POLICY_WAIT_S — 5s of game time per `wait` (≈100 ticks): a night is ~7 min, so a waiting
    #: arm spends ~80 decisions on it at 5s — enough to get to dawn inside the night task's budget.
    wait_s: float = field(default_factory=lambda: num("POLICY_WAIT_S", 5.0))
    #: POLICY_INSTRUCTIONS — short | long: short is equal-or-best for Jev, Kev and CLM in the
    #: 2026-09-26 ablation (policy.py INSTRUCTION_VARIANTS); every arm gets the same one.
    instructions: str = field(default_factory=lambda: string("POLICY_INSTRUCTIONS", "short"))


@dataclass(frozen=True)
class Config:
    session: SessionCfg = field(default_factory=SessionCfg)
    notes: NotesCfg = field(default_factory=NotesCfg)
    journey: JourneyCfg = field(default_factory=JourneyCfg)
    thinker: ThinkerCfg = field(default_factory=ThinkerCfg)
    reflex: ReflexCfg = field(default_factory=ReflexCfg)
    sidecar: SidecarCfg = field(default_factory=SidecarCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    #: PEER_BOTS — crew bots whose chat is logged, never answered.
    peer_bots: tuple[str, ...] = field(default_factory=lambda: names("PEER_BOTS"))


cfg = Config()
