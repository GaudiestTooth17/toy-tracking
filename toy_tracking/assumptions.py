"""Assumption tracking.

An *assumption* is any callable ``fn(agent, environment) -> float`` returning
a value in ``[0, 1]``: 1 means the assumption fully holds, 0 means it is
fully broken. The tracker evaluates every assumption for every agent once per
tick and records the history. A value below the assumption's ``threshold``
counts as broken.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .agent import Agent
from .environment import Cell, Environment

AssumptionFn = Callable[[Agent, Environment], float]


@dataclass
class Assumption:
    name: str
    fn: AssumptionFn
    threshold: float = 1.0


@dataclass
class AssumptionHistory:
    ticks: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    first_broken_tick: int | None = None
    broken_ticks: int = 0

    @property
    def latest(self) -> float | None:
        return self.values[-1] if self.values else None

    @property
    def minimum(self) -> float | None:
        return min(self.values) if self.values else None

    @property
    def mean(self) -> float | None:
        return sum(self.values) / len(self.values) if self.values else None


@dataclass
class AssumptionSummary:
    """One assumption's statistics for one agent over one run."""

    min: float | None = None
    mean: float | None = None
    final: float | None = None
    threshold: float | None = None
    first_broken_tick: int | None = None
    broken_ticks: int | None = None

    @property
    def ever_broken(self) -> bool:
        return self.first_broken_tick is not None


class AssumptionTracker:
    def __init__(self, assumptions: list[Assumption] | None = None):
        self.assumptions: list[Assumption] = list(assumptions or [])
        # history[agent_name][assumption_name]
        self.history: dict[str, dict[str, AssumptionHistory]] = {}

    def add(self, name: str, fn: AssumptionFn, threshold: float = 1.0) -> None:
        self.assumptions.append(Assumption(name, fn, threshold))

    def assumption(self, name: str | None = None, threshold: float = 1.0):
        """Decorator form of :meth:`add`."""

        def register(fn: AssumptionFn) -> AssumptionFn:
            self.add(name or fn.__name__, fn, threshold)
            return fn

        return register

    def update(self, tick: int, agents: list[Agent], env: Environment) -> None:
        for agent in agents:
            per_agent = self.history.setdefault(agent.name, {})
            for a in self.assumptions:
                value = float(a.fn(agent, env))
                if not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"Assumption {a.name!r} returned {value}; must be in [0, 1]"
                    )
                h = per_agent.setdefault(a.name, AssumptionHistory())
                h.ticks.append(tick)
                h.values.append(value)
                if value < a.threshold:
                    h.broken_ticks += 1
                    if h.first_broken_tick is None:
                        h.first_broken_tick = tick

    def is_broken(self, agent_name: str, assumption_name: str) -> bool:
        """Whether the assumption is broken at the latest evaluated tick."""
        a = next(a for a in self.assumptions if a.name == assumption_name)
        h = self.history.get(agent_name, {}).get(assumption_name)
        return h is not None and h.latest is not None and h.latest < a.threshold

    def ever_broken(self, agent_name: str) -> dict[str, int]:
        """Assumption name -> first tick it broke, for one agent."""
        return {
            name: h.first_broken_tick
            for name, h in self.history.get(agent_name, {}).items()
            if h.first_broken_tick is not None
        }

    def reset(self) -> None:
        self.history.clear()


# --------------------------------------------------------------------------
# Example assumptions. Replace or extend these with your own.


def planned_path_clear(agent: Agent, env: Environment) -> float:
    """Fraction of the agent's remaining planned poses that are actually free."""
    path = agent.planned_path
    if not path:
        return 1.0
    clear = sum(env.footprint_free(p.x, p.y, agent.size) for p in path)
    return clear / len(path)


def has_power_for_plan(agent: Agent, env: Environment) -> float:
    """Ratio of remaining power to the power the remaining plan needs (capped at 1)."""
    plan = getattr(agent, "plan", None)
    if not plan:
        return 1.0
    needed = sum(agent.power_config.action_cost(a) for a in plan)
    return min(1.0, agent.power / needed) if needed > 0 else 1.0


def belief_matches_world(agent: Agent, env: Environment) -> float:
    """1 if every cell the agent has observed still matches the real world,
    falling towards 0 as the number of stale cells approaches the agent's body
    area (16 cells). Unobserved cells don't count."""
    belief = getattr(agent, "belief", None)
    if belief is None:
        return 1.0
    known = belief.grid != Cell.UNKNOWN
    mismatched = int((known & (belief.grid != env.grid)).sum())
    return max(0.0, 1.0 - mismatched / (agent.size * agent.size))


def power_above_reserve(agent: Agent, env: Environment) -> float:
    """1 while power stays above 20% of capacity, scaling to 0 at empty."""
    reserve = 0.2 * agent.power_config.capacity
    return min(1.0, max(0.0, agent.power / reserve)) if reserve > 0 else 1.0


def default_tracker() -> AssumptionTracker:
    tracker = AssumptionTracker()
    tracker.add("planned_path_clear", planned_path_clear)
    tracker.add("has_power_for_plan", has_power_for_plan)
    tracker.add("belief_matches_world", belief_matches_world)
    tracker.add("power_above_reserve", power_above_reserve)
    return tracker
