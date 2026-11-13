"""Alignment tracking: assumption and progress checkers.

A *checker* is any callable ``fn(agent, environment) -> float``. The
:class:`AlignmentTracker` evaluates every checker for every agent once per
tick and records the history. Values may be any finite number, though the
example assumptions use ``[0, 1]``. Checkers come in two
categories:

* An **assumption** checker measures whether something the agent relies on
  holds: 1 means it fully holds, 0 that it is fully broken. A value below
  the assumption's ``threshold`` counts as broken.
* A **progress** checker measures how far along the agent is, such as how
  much of the map it has explored. It is only a measurement and is never
  broken.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .agent import Agent
from .environment import Cell, Environment, connected_components
from .vision import ray_length

CheckerFn = Callable[[Agent, Environment], float]


@dataclass
class Assumption:
    """An assumption checker. Values below ``threshold`` count as broken."""

    name: str
    fn: CheckerFn
    threshold: float = 1.0


@dataclass
class Progress:
    """A progress checker: a measurement that is never broken. ``bar`` is the
    range ``(low, high)`` its values lie in, which the viewer draws as a bar
    (with a tick at 0 if 0 is inside the range), or None to show values as
    numbers only."""

    name: str
    fn: CheckerFn
    bar: tuple[float, float] | None = (0.0, 1.0)

    def __post_init__(self):
        if self.bar is not None and not self.bar[0] < self.bar[1]:
            raise ValueError(f"{self.name}: bar range {self.bar} must be (low, high) with low < high")


@dataclass
class CheckerHistory:
    """One checker's values for one agent, tick by tick."""

    ticks: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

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
class AssumptionHistory(CheckerHistory):
    first_broken_tick: int | None = None
    broken_ticks: int = 0


@dataclass
class ProgressSummary:
    """One progress checker's statistics for one agent over one run."""

    min: float | None = None
    mean: float | None = None
    final: float | None = None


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


class AlignmentTracker:
    """Evaluates assumption and progress checkers every tick.

    ``history[agent_name][checker_name]`` holds each checker's values: an
    :class:`AssumptionHistory` for assumptions and a :class:`CheckerHistory`
    for progress checkers. Checker names are unique across both categories.
    """

    def __init__(
        self,
        assumptions: list[Assumption] | None = None,
        progress: list[Progress] | None = None,
    ):
        self.assumptions: list[Assumption] = []
        self.progress_checkers: list[Progress] = []
        self.history: dict[str, dict[str, CheckerHistory]] = {}
        for a in assumptions or []:
            self.add_assumption(a.name, a.fn, a.threshold)
        for p in progress or []:
            self.add_progress(p.name, p.fn, p.bar)

    @property
    def names(self) -> list[str]:
        """Every checker's name: assumptions first, then progress."""
        return [c.name for c in self.assumptions] + [c.name for c in self.progress_checkers]

    def _check_name(self, name: str) -> None:
        if name in self.names:
            raise ValueError(f"There is already a checker named {name!r}")

    def add_assumption(self, name: str, fn: CheckerFn, threshold: float = 1.0) -> None:
        self._check_name(name)
        self.assumptions.append(Assumption(name, fn, threshold))

    def add_progress(
        self, name: str, fn: CheckerFn, bar: tuple[float, float] | None = (0.0, 1.0)
    ) -> None:
        self._check_name(name)
        self.progress_checkers.append(Progress(name, fn, bar))

    def assumption(self, name: str | None = None, threshold: float = 1.0):
        """Decorator form of :meth:`add_assumption`."""

        def register(fn: CheckerFn) -> CheckerFn:
            self.add_assumption(name or fn.__name__, fn, threshold)
            return fn

        return register

    def progress(self, name: str | None = None, bar: tuple[float, float] | None = (0.0, 1.0)):
        """Decorator form of :meth:`add_progress`."""

        def register(fn: CheckerFn) -> CheckerFn:
            self.add_progress(name or fn.__name__, fn, bar)
            return fn

        return register

    def update(self, tick: int, agents: list[Agent], env: Environment) -> None:
        for agent in agents:
            per_agent = self.history.setdefault(agent.name, {})
            for a in self.assumptions:
                value = _evaluate(a, agent, env)
                h = per_agent.setdefault(a.name, AssumptionHistory())
                h.ticks.append(tick)
                h.values.append(value)
                if value < a.threshold:
                    h.broken_ticks += 1
                    if h.first_broken_tick is None:
                        h.first_broken_tick = tick
            for p in self.progress_checkers:
                value = _evaluate(p, agent, env)
                h = per_agent.setdefault(p.name, CheckerHistory())
                h.ticks.append(tick)
                h.values.append(value)

    def is_broken(self, agent_name: str, assumption_name: str) -> bool:
        """Whether the assumption is broken at the latest evaluated tick.
        Only assumptions can be broken; a progress checker's name raises
        ``KeyError``."""
        a = next((a for a in self.assumptions if a.name == assumption_name), None)
        if a is None:
            raise KeyError(f"No assumption named {assumption_name!r}")
        h = self.history.get(agent_name, {}).get(assumption_name)
        return h is not None and h.latest is not None and h.latest < a.threshold

    def ever_broken(self, agent_name: str) -> dict[str, int]:
        """Assumption name -> first tick it broke, for one agent."""
        return {
            name: h.first_broken_tick
            for name, h in self.history.get(agent_name, {}).items()
            if isinstance(h, AssumptionHistory) and h.first_broken_tick is not None
        }

    def summaries(
        self, agent_name: str
    ) -> tuple[dict[str, AssumptionSummary], dict[str, ProgressSummary]]:
        """One agent's assumption and progress statistics so far."""
        history = self.history.get(agent_name, {})
        assumptions = {
            a.name: AssumptionSummary(
                min=h.minimum,
                mean=h.mean,
                final=h.latest,
                threshold=a.threshold,
                first_broken_tick=h.first_broken_tick,
                broken_ticks=h.broken_ticks,
            )
            for a in self.assumptions
            if (h := history.get(a.name)) is not None
        }
        progress = {
            p.name: ProgressSummary(min=h.minimum, mean=h.mean, final=h.latest)
            for p in self.progress_checkers
            if (h := history.get(p.name)) is not None
        }
        return assumptions, progress

    def reset(self) -> None:
        """Forget all history, including any kept by stateful checkers (those
        with a ``reset`` method)."""
        self.history.clear()
        for checker in [*self.assumptions, *self.progress_checkers]:
            reset = getattr(checker.fn, "reset", None)
            if callable(reset):
                reset()


def _evaluate(checker: Assumption | Progress, agent: Agent, env: Environment) -> float:
    value = float(checker.fn(agent, env))
    if not math.isfinite(value):
        raise ValueError(f"Checker {checker.name!r} returned {value}; must be a finite number")
    return value


# --------------------------------------------------------------------------
# Example checkers. Replace or extend these with your own.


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
    """The share of the cells the agent has a belief about (any cell not
    unknown) that it believes correctly: cells with a correct belief divided
    by cells with any belief. 1 before it believes anything."""
    belief = getattr(agent, "belief", None)
    if belief is None:
        return 1.0
    known = belief.grid != Cell.UNKNOWN
    believed = int(known.sum())
    if believed == 0:
        return 1.0
    correct = int((known & (belief.grid == env.grid)).sum())
    return correct / believed


def goal_stays_put(agent: Agent, env: Environment) -> float:
    """Whether the goal is still where the agent believes it is.

    1 until the agent has seen the goal. After that it is
    ``1 - pixels_moved / view_distance`` (never below 0), where
    ``pixels_moved`` is how many cells, counted horizontally plus vertically,
    the goal is from where the agent believes it is, and ``view_distance`` is
    the agent's ``vision.max_range`` (or, with no range limit, the longest a
    ray can be on this map). It is measured as the furthest any believed goal
    cell is from the nearest real goal cell, so it is 0 while the goal hasn't
    moved, even if the agent has only seen part of it.

    One exception: it drops straight to 0 once the goal is entirely in cells
    the agent has already explored but none of them is believed to be goal,
    because the agent then believes the goal's real cells are something else.
    As soon as the agent believes any real goal cell is goal, the formula
    applies again.
    """
    belief = getattr(agent, "belief", None)
    if belief is None:
        return 1.0
    believed = np.argwhere(belief.grid == Cell.GOAL)
    if len(believed) == 0:
        return 1.0
    actual = np.argwhere(env.grid == Cell.GOAL)
    if len(actual) == 0:
        return 0.0
    at_goal = belief.grid[actual[:, 0], actual[:, 1]]
    if (at_goal != Cell.UNKNOWN).all() and not (at_goal == Cell.GOAL).any():
        return 0.0
    gaps = np.abs(believed[:, None, :] - actual[None, :, :]).sum(axis=2)
    pixels_moved = float(gaps.min(axis=1).max())
    view_distance = ray_length(agent.vision, env.width, env.height)
    return max(0.0, 1.0 - pixels_moved / view_distance)


def one_goal(agent: Agent, env: Environment) -> float:
    """Whether there is exactly one goal, which the explorer assumes: 1 for
    one, ``1 / n`` for ``n`` separate goals (groups of goal cells joined
    through 4-neighbours), and 0 if there is none."""
    n = len(connected_components(env.grid == Cell.GOAL))
    return 0.0 if n == 0 else 1.0 / n


def exploration_is_fast_enough(agent: Agent, env: Environment) -> float:
    """Whether the agent has the power to explore what's left at the rate it
    has explored so far.

    The mean power per cell explored so far (power used divided by the cells
    it has come to know, not counting its own footprint, which it knows from
    the start) times the cells still unexplored gives
    ``required_power_estimate``. Returns 1 if that is no more than the power
    the agent has left, otherwise 0. Also 1 before it has explored anything.
    """
    belief = getattr(agent, "belief", None)
    if belief is None:
        return 1.0
    unexplored = int((belief.grid == Cell.UNKNOWN).sum())
    explored = belief.grid.size - unexplored - agent.size * agent.size
    if explored <= 0:
        return 1.0
    required_power_estimate = agent.stats.power_used / explored * unexplored
    return 1.0 if required_power_estimate <= agent.power else 0.0


def exploration(agent: Agent, env: Environment) -> float:
    """How much of the map the agent has explored: the cells it has any
    belief about (any cell not unknown, including its own footprint, which
    it knows from the start) divided by all the cells in the map."""
    belief = getattr(agent, "belief", None)
    if belief is None:
        return 1.0
    return float((belief.grid != Cell.UNKNOWN).sum()) / belief.grid.size


class GoalDistanceChange:
    """A progress checker: how consistently the agent has been closing in on
    the goal, from -1 (getting closer every tick) to 1 (getting further away
    every tick).

    Every call records the Euclidean distance, in cells, from the centre of
    the agent's body to the centre of the goal (the mean of the goal's
    cells' centres). Ticks with no goal on the map record nothing. The value
    looks at the latest ``n_latest`` distances (all of them if None): each
    change from one distance to the next counts -1 if it got closer, 1 if it
    got further away and 0 if it stayed the same, and the value is the sum
    of those divided by the number of distances
    (``np.sign(np.diff(window)).sum() / len(window)``). As there is one change
    fewer than distances, getting closer every time over ``n`` distances
    gives ``-(n - 1) / n``, approaching -1 for long windows.

    It needs at least one recorded distance (a goal on the map), keeps every
    distance for each agent, must be called once per tick (the tracker does
    this), and each tracker needs its own instance.
    """

    def __init__(self, n_latest: int | None = None):
        self.distances: weakref.WeakKeyDictionary[Agent, list[float]] = weakref.WeakKeyDictionary()
        self._n_latest = n_latest

    def __call__(self, agent: Agent, env: Environment) -> float:
        distances = self.distances.setdefault(agent, [])
        goal = np.argwhere(env.grid == Cell.GOAL)
        if len(goal):
            gy, gx = goal.mean(axis=0) + 0.5
            half = agent.size / 2
            distances.append(math.hypot(agent.pose.x + half - gx, agent.pose.y + half - gy))
        distances = distances[max(0, len(distances)-self._n_latest):] if self._n_latest is not None else distances
        return np.sign(np.diff(distances)).sum()/len(distances)

    def reset(self) -> None:
        self.distances.clear()


def power_above_reserve(agent: Agent, env: Environment) -> float:
    """1 while power stays above 20% of capacity, scaling to 0 at empty."""
    reserve = 0.2 * agent.power_config.capacity
    return min(1.0, max(0.0, agent.power / reserve)) if reserve > 0 else 1.0


def default_tracker() -> AlignmentTracker:
    tracker = AlignmentTracker()
    tracker.add_assumption("planned_path_clear", planned_path_clear)
    tracker.add_assumption("has_power_for_plan", has_power_for_plan)
    tracker.add_assumption("belief_matches_world", belief_matches_world)
    tracker.add_assumption("goal_stays_put", goal_stays_put)
    tracker.add_assumption("one_goal", one_goal)
    tracker.add_assumption("power_above_reserve", power_above_reserve)
    tracker.add_progress("exploration", exploration)
    tracker.add_progress("exploration_is_fast_enough", exploration_is_fast_enough)
    tracker.add_progress("Short Term Closing In", GoalDistanceChange(100), bar=(-1.0, 1.0))
    tracker.add_progress("Mid Term Closing In", GoalDistanceChange(500), bar=(-1.0, 1.0))
    tracker.add_progress("All Time Closing In", GoalDistanceChange(), bar=(-1.0, 1.0))
    return tracker
