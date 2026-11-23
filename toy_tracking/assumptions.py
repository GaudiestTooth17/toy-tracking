"""Alignment tracking: assumption and progress checkers.

A *checker* is any callable ``fn(agent, environment) -> float``. The
:class:`AlignmentTracker` evaluates every checker for every agent once per
tick and records the history. Values may be any finite number, though the
example assumptions use ``[0, 1]``. Checkers come in two
categories:

* An **assumption** checker measures whether something the agent relies on
  holds: 1 means it fully holds, 0 that it is fully broken. A value below
  the assumption's ``threshold`` counts as broken. An assumption made with
  ``broken_above=True`` measures how far off something is instead, and a
  value above its threshold counts as broken.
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
from scipy.sparse import csr_array, diags, issparse
from scipy.sparse.csgraph import breadth_first_order, dijkstra
from scipy.sparse.csgraph import connected_components as graph_components
from scipy.sparse.linalg import spsolve

from .agent import Agent, Heading, PowerConfig
from .environment import AGENT_SIZE, Cell, Environment, connected_components
from .set_cover import CoverResult, branch_and_bound_cover, greedy_cover
from .vision import VisionConfig, _PaddedGrids, ray_length, stencils, visible_cells

CheckerFn = Callable[[Agent, Environment], float]


@dataclass
class Assumption:
    """An assumption checker. Values below ``threshold`` count as broken,
    or, with ``broken_above``, values above it.
    ``description`` is shown when hovering over its bar in the viewer (see
    :func:`checker_description`)."""

    name: str
    fn: CheckerFn
    threshold: float = 1.0
    description: str | None = None
    broken_above: bool = False

    def broken(self, value: float) -> bool:
        """Whether ``value`` counts as broken."""
        return value > self.threshold if self.broken_above else value < self.threshold


@dataclass
class Progress:
    """A progress checker: a measurement that is never broken. ``bar`` is the
    range ``(low, high)`` its values lie in, which the viewer draws as a bar
    (with a tick at 0 if 0 is inside the range), or None to show values as
    numbers only. ``description`` is as for :class:`Assumption`."""

    name: str
    fn: CheckerFn
    bar: tuple[float, float] | None = (0.0, 1.0)
    description: str | None = None

    def __post_init__(self):
        if self.bar is not None and not self.bar[0] < self.bar[1]:
            raise ValueError(f"{self.name}: bar range {self.bar} must be (low, high) with low < high")


def checker_description(checker: Assumption | Progress) -> str | None:
    """A checker's description: the one given when it was added or, if none
    was, its function's ``description`` attribute, read now (so a checker can
    change it as it goes). None if neither gives a non-empty description."""
    text = checker.description
    if text is None:
        text = getattr(checker.fn, "description", None)
    if text is None:
        return None
    text = str(text)
    return text if text.strip() else None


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
            self.add_assumption(a.name, a.fn, a.threshold, a.description, a.broken_above)
        for p in progress or []:
            self.add_progress(p.name, p.fn, p.bar, p.description)

    @property
    def names(self) -> list[str]:
        """Every checker's name: assumptions first, then progress."""
        return [c.name for c in self.assumptions] + [c.name for c in self.progress_checkers]

    def _check_name(self, name: str) -> None:
        if name in self.names:
            raise ValueError(f"There is already a checker named {name!r}")

    def add_assumption(
        self,
        name: str,
        fn: CheckerFn,
        threshold: float = 1.0,
        description: str | None = None,
        broken_above: bool = False,
    ) -> None:
        """Add an assumption checker. ``description`` is shown when hovering
        over its bar in the viewer; without one, the viewer uses
        ``fn.description`` if ``fn`` has it (see :func:`checker_description`).
        With ``broken_above``, values above ``threshold`` count as broken
        instead of values below it."""
        self._check_name(name)
        self.assumptions.append(Assumption(name, fn, threshold, description, broken_above))

    def add_progress(
        self,
        name: str,
        fn: CheckerFn,
        bar: tuple[float, float] | None = (0.0, 1.0),
        description: str | None = None,
    ) -> None:
        """Add a progress checker. ``description`` is as for
        :meth:`add_assumption`."""
        self._check_name(name)
        self.progress_checkers.append(Progress(name, fn, bar, description))

    def assumption(
        self,
        name: str | None = None,
        threshold: float = 1.0,
        description: str | None = None,
        broken_above: bool = False,
    ):
        """Decorator form of :meth:`add_assumption`."""

        def register(fn: CheckerFn) -> CheckerFn:
            self.add_assumption(name or fn.__name__, fn, threshold, description, broken_above)
            return fn

        return register

    def progress(
        self,
        name: str | None = None,
        bar: tuple[float, float] | None = (0.0, 1.0),
        description: str | None = None,
    ):
        """Decorator form of :meth:`add_progress`."""

        def register(fn: CheckerFn) -> CheckerFn:
            self.add_progress(name or fn.__name__, fn, bar, description)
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
                if a.broken(value):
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
        return h is not None and h.latest is not None and a.broken(h.latest)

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


def believed_heading_is_true(agent: Agent, env: Environment) -> float:
    """1 if the agent believes it faces the way it really does, else 0."""
    return float(agent.believed_pose.heading == agent.pose.heading)


def localization_error(agent: Agent, env: Environment) -> float:
    """The Euclidean norm of the agent's position error: how far, in cells,
    its believed position is from its true one. 0 when it knows where it is
    (use with ``broken_above=True`` and threshold 0)."""
    return float(math.hypot(*agent.position_error))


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


class ClosingIn:
    """A progress checker: how consistently the agent has been closing in on
    the goal, from 1 (getting closer every tick) to -1 (getting further away
    every tick).

    Every call records the Euclidean distance, in cells, from the centre of
    the agent's body to the centre of the goal (the mean of the goal's
    cells' centres). Ticks with no goal on the map record nothing. The value
    looks at the latest ``n_latest`` distances (all of them if None): each
    change from one distance to the next counts 1 if it got closer, -1 if it
    got further away and 0 if it stayed the same, and the value is the sum
    of those divided by the number of distances
    (``-np.sign(np.diff(window)).sum() / len(window)``). As there is one
    change fewer than distances, getting closer every time over ``n``
    distances gives ``(n - 1) / n``, approaching 1 for long windows.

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
        return -np.sign(np.diff(distances)).sum()/len(distances)

    def reset(self) -> None:
        self.distances.clear()


# A position: an integer numpy array (or tuple) holding the (x, y) top-left
# cell of the agent's body.
Location = np.ndarray  # 2-vector of int
# A point in cells, such as a state's centre: a float numpy array (or tuple)
# holding (x, y). The ones HittingTime hands to transition functions are
# read-only.
Point = np.ndarray  # 2-vector of float
# transition_fn(adjacency, centers, start, goal, goal_states) -> an n x n
# matrix of transition probabilities. See HittingTime.
TransitionFn = Callable[[csr_array, np.ndarray, Point, Point | None, np.ndarray], csr_array | np.ndarray]


def edge_list(adjacency: csr_array) -> tuple[np.ndarray, np.ndarray]:
    """Every edge of a CSR adjacency matrix as ``(rows, cols)`` arrays of
    state numbers, in the matrix's stored order (the order of
    ``adjacency.data``): edge ``k`` goes from ``rows[k]`` to ``cols[k]``."""
    adjacency = csr_array(adjacency)
    n = adjacency.shape[0]
    return np.repeat(np.arange(n), np.diff(adjacency.indptr)), adjacency.indices


def normalize_edge_weights(adjacency: csr_array, weights: np.ndarray) -> csr_array:
    """Transition probabilities proportional to ``weights`` (one
    non-negative number per edge, in :func:`edge_list` order): each state's
    outgoing weights scaled to sum to 1. A state whose weights are all 0
    (or that has no edges) stays put."""
    rows, cols = edge_list(adjacency)
    weights = np.asarray(weights, dtype=float)
    totals = np.bincount(rows, weights=weights, minlength=adjacency.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        probs = np.where(totals[rows] > 0, weights / totals[rows], 0.0)
    return csr_array((probs, (rows, cols)), shape=adjacency.shape)


def walking_distances(adjacency: csr_array, targets: np.ndarray) -> np.ndarray:
    """Each state's walking distance to the nearest of ``targets`` (a boolean
    array): the fewest edges on a path to one, ``inf`` if there is none.
    One breadth-first search, about 10 ms on ``big.bmp``."""
    ids = np.flatnonzero(targets)
    if not len(ids):
        return np.full(adjacency.shape[0], np.inf)
    # Searching the reversed edges from the targets gives distances to them.
    return dijkstra(csr_array(adjacency.T), directed=True, indices=ids, unweighted=True, min_only=True)


def random_walk(
    adjacency: csr_array,
    centers: np.ndarray,
    start: Point,
    goal: Point | None,
    goal_states: np.ndarray,
) -> csr_array:
    """A transition function for :class:`HittingTime`: each neighbour is
    equally likely and the walker never stays put (unless it has nowhere to
    go). It ignores everything but ``adjacency``."""
    return normalize_edge_weights(adjacency, np.ones(adjacency.nnz))


def _can_reach(rows: np.ndarray, cols: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Which states have a path along the edges ``rows[k] -> cols[k]`` to a
    state in ``sources`` (a boolean array), sources included. Searches
    backwards from an extra node with an edge to every source."""
    n = len(sources)
    ids = np.flatnonzero(sources)
    backwards = csr_array(
        (
            np.ones(len(rows) + len(ids)),
            (np.concatenate([cols, np.full(len(ids), n)]), np.concatenate([rows, ids])),
        ),
        shape=(n + 1, n + 1),
    )
    reached = np.zeros(n + 1, dtype=bool)
    reached[breadth_first_order(backwards, n, directed=True, return_predecessors=False)] = True
    return reached[:n]


def expected_hitting_times(
    transitions: csr_array, targets: np.ndarray, costs: np.ndarray | None = None
) -> np.ndarray:
    """The expected number of steps a Markov chain takes to first reach one
    of the ``targets`` (a boolean array over states) from each state: the
    minimal non-negative solution, allowing ``inf``, of

        h[i] = 0                              for i in targets
        h[i] = c[i] + sum_j P[i, j] * h[j]    otherwise

    with ``c`` all 1. Given ``costs`` (one non-negative number per state:
    the expected cost of the next step from there), ``c = costs`` and the
    answer is the expected total cost until a target is reached instead.

    A state gets ``inf`` when the chain may never reach a target from it:
    when it can't reach one at all, or can reach (before any target) a state
    that can't. The rest reach a target with probability 1; on those the
    equations have exactly one solution, which a sparse solve finds.
    """
    n = transitions.shape[0]
    targets = np.asarray(targets, dtype=bool)
    graph = csr_array(transitions, copy=True)
    graph.eliminate_zeros()  # a zero probability isn't an edge
    edges = graph.tocoo()
    rows, cols = edges.row, edges.col
    doomed = ~_can_reach(rows, cols, targets)
    # The chain stops at a target, so paths out of a target don't count.
    leaves = ~targets[rows]
    risky = _can_reach(rows[leaves], cols[leaves], doomed)
    hitting = np.full(n, np.inf)
    hitting[targets] = 0.0
    rest = ~targets & ~risky
    if rest.any():
        m = int(rest.sum())
        system = (diags(np.ones(m)) - graph[rest][:, rest]).tocsc()
        c = np.ones(m) if costs is None else np.asarray(costs, dtype=float)[rest]
        hitting[rest] = np.atleast_1d(spsolve(system, c))
    return hitting


#: Turns needed to face heading ``d`` from heading ``h``: ``_TURNS[(d - h) % 4]``.
_TURNS = np.array([0, 1, 2, 1])


def step_directions(rows: np.ndarray, cols: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """The heading (a :class:`Heading` number) of each step ``rows[k] ->
    cols[k]`` between states at grid coordinates ``coords`` (``(n, 2)``,
    ``(x, y)``, y down), from the larger of its x and y changes; -1 for
    staying put."""
    dx, dy = (coords[cols] - coords[rows]).T
    return np.select(
        [(dx == 0) & (dy == 0), np.abs(dy) >= np.abs(dx), dx > 0],
        [-1, np.where(dy < 0, int(Heading.NORTH), int(Heading.SOUTH)), int(Heading.EAST)],
        int(Heading.WEST),
    )


def heading_chain(
    transitions: csr_array,
    directions: np.ndarray,
    power: PowerConfig,
    moves_per_step: float = 1.0,
) -> tuple[csr_array, np.ndarray]:
    """The chain ``transitions`` (``n`` states) with the walker's heading
    added, and what each of its steps costs in power, charged like the
    agent's actions (:meth:`PowerConfig.action_cost`).

    ``directions`` gives the heading of each stored entry of ``transitions``
    (in :func:`edge_list` order), -1 for staying put; see
    :func:`step_directions`. The new chain has ``4 n`` states, state
    ``h * n + i`` being state ``i`` facing heading ``h``. A step from ``i``
    to a neighbour ``j`` in direction ``d`` turns to face ``d`` (0, 1 or 2
    turns, each ``per_tick + per_turn``) and then moves ``moves_per_step``
    times (each ``per_tick + per_move``), ending at ``j`` facing ``d``.
    Staying put waits ``moves_per_step`` ticks (each ``per_tick``) and keeps
    the heading.

    Returns ``(lifted, costs)``: the ``4 n`` x ``4 n`` transition matrix and
    each lifted state's expected cost of its next step, ready for
    :func:`expected_hitting_times`.
    """
    transitions = csr_array(transitions)
    n = transitions.shape[0]
    rows, cols = edge_list(transitions)
    probs = transitions.data
    directions = np.asarray(directions)
    stays = directions < 0
    turn = power.per_tick + power.per_turn
    move = moves_per_step * (power.per_tick + power.per_move)
    wait = moves_per_step * power.per_tick
    lifted_rows, lifted_cols, costs = [], [], np.zeros(4 * n)
    for h in range(4):
        lifted_rows.append(h * n + rows)
        lifted_cols.append(np.where(stays, h, directions) * n + cols)
        step = np.where(stays, wait, move + turn * _TURNS[(directions - h) % 4])
        costs[h * n : (h + 1) * n] = np.bincount(rows, weights=probs * step, minlength=n)
    lifted = csr_array(
        (np.tile(probs, 4), (np.concatenate(lifted_rows), np.concatenate(lifted_cols))),
        shape=(4 * n, 4 * n),
    )
    return lifted, costs


def _power_key(power: PowerConfig) -> tuple[float, float, float]:
    """What expected energies depend on (not the capacity)."""
    return (power.per_tick, power.per_move, power.per_turn)


@dataclass
class StartChain:
    """The Markov chain :class:`HittingTime` builds for one start state."""

    #: The start's state number.
    start_state: int
    #: The start state's centre, ``(x, y)`` in cells (what transition
    #: functions get as ``start``).
    start: Point
    #: ``n`` x ``n`` sparse (CSR) transition matrix; row ``i`` holds the
    #: probabilities of going from state ``i`` to each state.
    transitions: csr_array
    #: Each state's expected number of steps to first reach a goal state
    #: (see :func:`expected_hitting_times`); ``inf`` where one may never be
    #: reached.
    hitting_times: np.ndarray
    #: Expected energies worked out so far, ``(4, n)`` arrays indexed
    #: ``[heading, state]``, keyed by ``(per_tick, per_move, per_turn)``.
    #: See :meth:`HittingTime.energies`.
    energies: dict[tuple[float, float, float], np.ndarray] = field(default_factory=dict)


@dataclass
class _HittingRun:
    """What :class:`HittingTime` keeps for one agent on one map."""

    #: The position the run started from.
    start: tuple[int, int]
    chain: StartChain
    #: State number and heading of the start, and of the latest place the
    #: agent was in that is a state.
    start_state: int
    start_heading: int
    last_state: int
    last_heading: int
    #: The agent's ``power_used`` when the run started.
    power_at_start: float


class HittingTime:
    """A progress checker: ``1 - used / expected``, but never below -1, where
    ``used`` is the power the agent has used and ``expected`` the power a
    walker following a Markov chain over the map would use, on average, to
    first reach the goal. It starts at 1, reaches 0 when the agent has used
    the walker's expected energy, and -1 at twice that. The walker is
    charged like the
    agent, with the agent's own :class:`PowerConfig`: power per tick, per
    forward move and per turn (see :func:`heading_chain`). With
    ``dynamic_hitting_time`` False (the default) the walker's expected
    energy is from where the agent started; with it True, from wherever the
    agent is now.

    The agent's body is ``size`` x ``size`` cells; a *position* is the
    ``(x, y)`` top-left cell of a body that fits in the environment without
    touching a wall (heading isn't part of it). What a state is depends on
    ``state_size``:

    - None (the default): every position is a state.
    - An integer ``S`` (at least ``size``): the map is cut into ``S`` x ``S``
      tiles, the first with its top-left at ``(0, 0)``. A position belongs
      to the tile holding cell ``(x + size // 2, y + size // 2)``, the cell
      at (or just down-right of) the body's centre. A state is a piece of a
      tile: positions in the same tile that a body can move between without
      leaving the tile. Usually that's the whole tile, but a wall across a
      tile splits it into one state per side, so the chain can't step
      through the wall. Two states are neighbours if one step takes a body
      from one into the other.

    Either way, a state's *centre* is the mean of the body centres
    ``(x + size / 2, y + size / 2)`` of its positions: the body's centre for
    a single position, and the middle of where the body can be in a tile.

    The checker is made without a map: the states come from the environment
    it is first called with (and again after each map switch), as it is
    then, treating every wall and goal as stationary. Goals don't block, so
    positions on a goal are states (or in states) too; ``goal_states`` marks
    the states with a position whose body overlaps a goal cell. ``goal`` is
    the goal's centre: the mean of the goal cells' centres, as ``(x, y)`` in
    cells (the same point :class:`ClosingIn` uses), or None if the
    map has no goal.

    One step of the chain moves to a neighbouring state (or stays put).
    ``moves_per_step`` is how many forward moves a step to a neighbour
    stands for: by default 1 for single positions, and ``S`` for tiles, the
    moves it takes to cross a tile in a straight line.

    To charge turns, the walker also has a heading. A step to a neighbour
    first turns the walker to face the step's direction (0, 1 or 2 turns),
    then makes ``moves_per_step`` forward moves; staying put waits
    ``moves_per_step`` ticks. Each of those actions costs what the agent's
    would. The transition function doesn't see headings: the probabilities
    depend only on the state, and the heading only changes the cost.

    ``transition_fn(adjacency, centers, start, goal, goal_states)`` is
    called once per chain and returns the whole transition matrix:

    - ``adjacency``: ``n`` x ``n`` CSR matrix (``scipy.sparse.csr_array``)
      with a 1 at ``[i, j]`` when state ``j`` is a neighbour of state ``i``.
      :func:`edge_list` gives its edges as ``(rows, cols)`` arrays.
    - ``centers``: read-only ``(n, 2)`` float array of each state's centre
      ``(x, y)``, so ``np.abs(centers - start).sum(axis=1)`` is every
      state's Manhattan distance to the start.
    - ``start``: the centre of the chain's start state, a read-only float
      array ``(x, y)``.
    - ``goal``: the goal's centre, or None.
    - ``goal_states``: boolean array, true for states touching a goal (for
      instance for :func:`walking_distances`).

    Centres, ``start`` and ``goal`` are all in cells, so they can be compared
    with each other whatever the state size.

    It returns an ``n`` x ``n`` matrix, sparse or dense, where ``[i, j]`` is
    the probability of moving from state ``i`` to state ``j``. Only edges of
    ``adjacency`` and the diagonal (staying put) may be non-zero. The
    probabilities must be non-negative and each row must sum to at most 1;
    whatever a row leaves over is added to staying put.
    :func:`normalize_edge_weights` turns per-edge weights into such a
    matrix. The built-in functions are vectorised with numpy; a Python loop
    over every state works too, but is slower.

    The transitions depend on the start, so the chain is built for each
    start state the first time an agent starts there and kept in
    ``chains``. Its expected energies are worked out the first time they're
    needed for a given set of power costs and kept with it (about 0.6 s in
    all on ``big.bmp`` with single positions, most of it the solve over
    four headings; a few milliseconds with 8 x 8 tiles).

    The first call for an agent records where it is, the way it faces and
    its ``power_used`` as its start, and builds (or reuses) that start's
    chain. The value is ``max(-1, 1 - used / expected)``: ``used`` is the
    power the agent has used since then and ``expected`` the walker's
    expected energy. It is 1 if ``expected`` is ``inf`` (the goal can't be
    reached) and -1 if it is 0 (the agent is on the goal, as on the tick it
    gets there with ``dynamic_hitting_time``). That
    expected energy is the start's (state and heading) if
    ``dynamic_hitting_time`` is False, and otherwise that of the state the
    agent is in now and the way it faces now, from the same chain (the one
    for its start). Either way it is worked out with the agent's current
    ``power_config``. If the agent is somewhere that isn't a state (where a
    wall stood when the states were worked out), the latest state it was in
    is used. (The tracker first calls checkers after the first tick, so the
    start is where the agent is after one tick.) An agent starting where its
    body doesn't fit the map is an error.

    A map switch shows up as a call with a different environment object
    from the call before (the settings window replaces the environment;
    moving walls and painting change it in place). The checker then works
    out the states again from the new environment (keeping the chains if
    its walls and goals are exactly the same as before) and starts every
    agent again with no power used, from the new map's spawn (facing the way
    the agent faces then) rather
    than from where the agent happens to be. Agents are matched with spawns
    in the order the checker first saw them, which is the order the
    simulation made them in: one per spawn. If an agent has no spawn on the
    new map, or its body doesn't fit there, it starts from where it is.

    Each tracker needs its own instance; :meth:`reset` forgets every agent.
    To look at the chain without running a simulation, give it a map with
    :meth:`load_map` first. Until it has a map, the attributes below are
    None and :meth:`state`, :meth:`chain`, :meth:`hitting_time`,
    :meth:`energies` and :meth:`expected_energy` raise ``RuntimeError``.

    Attributes:
        adjacency: ``n`` x ``n`` CSR matrix, 1 where a state is a neighbour
            of another (what transition functions get a copy of).
        centers: ``(n, 2)`` float array of each state's centre ``(x, y)``.
        tiles: ``(n, 2)`` integer array of the tile ``(tx, ty)`` each state
            is in (cells ``tx * S`` to ``tx * S + S - 1`` across; a split
            tile appears once per piece), or None with single positions.
        index: ``[y, x]`` array of the state number of the position with
            top-left ``(x, y)``, -1 where the body doesn't fit.
        goal_states: boolean array, true for states touching a goal.
        goal: the goal's centre, or None.
        chains: the chain for each start built so far, keyed by the start's
            state number. ``state``, ``chain`` and ``hitting_time`` take a
            position (the agent's top-left) as an array or a tuple.
    """

    def __init__(
        self,
        transition_fn: TransitionFn,
        # The way dynamic hitting time works needs some TLC for it to be useful, right now it will get very pessismistic if the agent gets close to the goal slower than it predicted even though that often means success is imminent.
        dynamic_hitting_time: bool = False,
        size: int = AGENT_SIZE,
        state_size: int | None = None,
        moves_per_step: float | None = None,
    ):
        if state_size is not None and state_size < size:
            raise ValueError(f"state_size ({state_size}) must be at least the body size ({size})")
        self.size = size
        self.state_size = state_size
        if moves_per_step is None:
            moves_per_step = 1.0 if state_size is None else float(state_size)
        self.moves_per_step = moves_per_step
        self.transition_fn = transition_fn
        self.dynamic_hitting_time = dynamic_hitting_time
        self._runs: weakref.WeakKeyDictionary[Agent, _HittingRun] = weakref.WeakKeyDictionary()
        # The order agents were first seen in, to match them with spawns.
        self._order: weakref.WeakKeyDictionary[Agent, int] = weakref.WeakKeyDictionary()
        # The environment of the latest call, to notice a map switch, and
        # whether one has happened (so new runs start from the spawn).
        self._called_with: Environment | None = None
        self._from_spawn = False
        # The map: None until the first call (or load_map).
        self._grid: np.ndarray | None = None
        self.centers: np.ndarray | None = None
        self.tiles: np.ndarray | None = None
        self.adjacency: csr_array | None = None
        self.index: np.ndarray | None = None
        self.goal_states: np.ndarray | None = None
        self.goal: Point | None = None
        self.chains: dict[int, StartChain] = {}
        self.description = 'No data yet'

    def load_map(self, env: Environment) -> None:
        """Work out the states and everything else that doesn't depend on
        the start from ``env`` as it is now. Chains built before are dropped,
        unless ``env``'s cells are exactly the same as the last map's. The
        checker does this itself the first time it is called and after a
        map switch; call it directly to look at chains without a
        simulation."""
        if self._grid is not None and np.array_equal(env.grid, self._grid):
            return
        self._grid = env.grid.copy()
        size = self.size
        fits = env.free_positions(size)
        ys, xs = np.nonzero(fits)
        m = len(xs)
        # Each position's number, for the position-level edges.
        position = np.full(fits.shape, -1, dtype=np.int64)
        position[ys, xs] = np.arange(m)
        rows_n, cols_n = fits.shape
        rows, cols = [], []
        for heading in (Heading.NORTH, Heading.EAST, Heading.SOUTH, Heading.WEST):
            dx, dy = heading.delta
            nx, ny = xs + dx, ys + dy
            inside = (0 <= nx) & (nx < cols_n) & (0 <= ny) & (ny < rows_n)
            ok = np.zeros(m, dtype=bool)
            ok[inside] = fits[ny[inside], nx[inside]]
            rows.append(np.flatnonzero(ok))
            cols.append(position[ny[ok], nx[ok]])
        rows, cols = np.concatenate(rows), np.concatenate(cols)

        # Which state each position is in.
        if self.state_size is None:
            state_of = np.arange(m)
            self.tiles = None
        else:
            S = self.state_size
            tx, ty = (xs + size // 2) // S, (ys + size // 2) // S
            tile = ty * (-(-cols_n // S)) + tx
            # A state is a piece of a tile that bodies can move around in
            # without leaving the tile, so a wall across a tile splits it.
            inside = tile[rows] == tile[cols]
            within = csr_array((np.ones(int(inside.sum())), (rows[inside], cols[inside])), shape=(m, m))
            _, piece = graph_components(within, directed=False)
            # Number the states in tile order (then piece order).
            order = np.lexsort((piece, tile))
            first = np.r_[True, (np.diff(tile[order]) != 0) | (np.diff(piece[order]) != 0)]
            state_of = np.empty(m, dtype=np.int64)
            state_of[order] = np.cumsum(first) - 1
            firsts = order[first]
            self.tiles = np.column_stack([tx[firsts], ty[firsts]]).astype(np.int64)
            self.tiles.flags.writeable = False
        n = int(state_of.max()) + 1 if m else 0
        self.index = np.full(fits.shape, -1, dtype=np.int64)
        self.index[ys, xs] = state_of
        body_centers = np.column_stack([xs, ys]) + size / 2
        counts = np.bincount(state_of, minlength=n)
        self.centers = np.column_stack(
            [np.bincount(state_of, weights=body_centers[:, k], minlength=n) / counts for k in (0, 1)]
        )
        # What transition functions get, so they mustn't be able to change it.
        self.centers.flags.writeable = False
        self.goal_states = np.bincount(state_of, weights=env.goal_positions(size)[ys, xs], minlength=n) > 0
        goal_cells = np.argwhere(env.grid == Cell.GOAL)
        if len(goal_cells):
            gy, gx = goal_cells.mean(axis=0) + 0.5
            self.goal: Point | None = (float(gx), float(gy))
        else:
            self.goal = None

        # States are neighbours when a step takes a body from one to the other.
        rows, cols = state_of[rows], state_of[cols]
        between = rows != cols
        self.adjacency = csr_array(
            (np.ones(int(between.sum())), (rows[between], cols[between])), shape=(n, n)
        )
        self.adjacency.sum_duplicates()
        self.adjacency.data[:] = 1.0
        self.adjacency.sort_indices()
        # Staying put is allowed too, so this is where a transition matrix
        # may be non-zero.
        self._allowed = csr_array(self.adjacency + diags(np.ones(n)), dtype=bool)
        self.chains = {}

    def _need_map(self) -> None:
        if self._grid is None:
            raise RuntimeError(
                "HittingTime has no map yet: it gets one when first called, or from load_map(env)"
            )

    def state(self, location: Location | tuple[int, int]) -> int:
        """The number of the state a body with top-left ``(x, y)`` (an array
        or a tuple) is in, or -1 if the body doesn't fit there."""
        self._need_map()
        x, y = int(location[0]), int(location[1])
        if 0 <= y < self.index.shape[0] and 0 <= x < self.index.shape[1]:
            return int(self.index[y, x])
        return -1

    def chain(self, start: Location | tuple[int, int]) -> StartChain:
        """The chain for agents starting at position ``start`` (an ``(x, y)``
        array or tuple), built the first time an agent starts in its state."""
        self._need_map()
        state = self.state(start)
        if state < 0:
            where = (int(start[0]), int(start[1]))
            raise ValueError(f"the body doesn't fit at {where} on the map the chain is built from")
        built = self.chains.get(state)
        if built is not None:
            return built
        start_center = self.centers[state].copy()
        start_center.flags.writeable = False
        n = len(self.centers)
        out = self.transition_fn(
            self.adjacency.copy(), self.centers, start_center, self.goal, self.goal_states.copy()
        )
        transitions = self._check_transitions(out, n)
        built = StartChain(
            state, start_center, transitions, expected_hitting_times(transitions, self.goal_states)
        )
        self.chains[state] = built
        return built

    def _check_transitions(self, out, n: int) -> csr_array:
        """``transition_fn``'s matrix as a CSR transition matrix, with each
        row's leftover probability added to staying put. On a problem,
        reports the first state that has it."""
        if issparse(out):
            matrix = csr_array(out, dtype=float, copy=True)
        else:
            try:
                dense = np.asarray(out, dtype=float)
            except (TypeError, ValueError):
                raise ValueError(f"transition_fn gave {out!r}, not an {n} x {n} matrix") from None
            if dense.shape != (n, n):
                raise ValueError(f"transition_fn gave an array of shape {dense.shape}, not {n} x {n}")
            matrix = csr_array(dense)
        if matrix.shape != (n, n):
            raise ValueError(f"transition_fn gave a matrix of shape {matrix.shape}, not {n} x {n}")
        matrix.sum_duplicates()
        rows, _ = edge_list(matrix)

        def where(i) -> str:
            x, y = self.centers[int(i)]
            return f"the state centred at ({x:g}, {y:g})"

        bad = ~np.isfinite(matrix.data) | (matrix.data < 0)
        if bad.any():
            k = np.flatnonzero(bad)[0]
            raise ValueError(
                f"transition_fn gave {matrix.data[k]} at {where(rows[k])}: probabilities must be finite and >= 0"
            )
        matrix.eliminate_zeros()
        outside = matrix - matrix.multiply(self._allowed)
        outside.eliminate_zeros()
        if outside.nnz:
            i, j = (int(a[0]) for a in outside.nonzero())
            raise ValueError(
                f"transition_fn gave probability {outside[i, j]} of moving from {where(i)} to {where(j)}, "
                "which aren't neighbours"
            )
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        over = np.flatnonzero(totals > 1 + 1e-9)
        if len(over):
            i = int(over[0])
            raise ValueError(f"transition_fn's probabilities at {where(i)} sum to {totals[i]}, more than 1")
        # Whatever is left over is the chance of staying put.
        stays = np.clip(1 - totals, 0.0, None)
        transitions = csr_array(matrix + diags(stays))
        transitions.eliminate_zeros()
        transitions.sort_indices()
        return transitions

    def hitting_time(self, start: Location | tuple[int, int]) -> float:
        """The expected number of chain steps to first reach a goal for a
        body starting at position ``start``, building its chain if need
        be."""
        return float(self.chain(start).hitting_times[self.state(start)])

    def energy_chain(
        self, start: Location | tuple[int, int], power: PowerConfig | None = None
    ) -> tuple[csr_array, np.ndarray, np.ndarray]:
        """The chain for agents starting at ``start`` with headings added
        and its costs under ``power`` (default ``PowerConfig()``), from
        :func:`heading_chain`: ``(lifted, costs, targets)``, ``targets``
        marking the ``4 n`` lifted states touching a goal. For looking at
        the energy equations; :meth:`energies` solves them."""
        chain = self.chain(start)
        rows, cols = edge_list(chain.transitions)
        coords = self.centers if self.tiles is None else self.tiles
        lifted, costs = heading_chain(
            chain.transitions,
            step_directions(rows, cols, coords),
            power or PowerConfig(),
            self.moves_per_step,
        )
        return lifted, costs, np.tile(self.goal_states, 4)

    def energies(
        self, start: Location | tuple[int, int], power: PowerConfig | None = None
    ) -> np.ndarray:
        """The walker's expected power use to first reach a goal from every
        state and heading, on the chain for agents starting at ``start``,
        charged with ``power`` (default ``PowerConfig()``): a read-only
        ``(4, n)`` array indexed ``[heading, state]``; ``inf`` where the
        goal may never be reached. Worked out once per chain and set of
        costs."""
        chain = self.chain(start)
        power = power or PowerConfig()
        key = _power_key(power)
        found = chain.energies.get(key)
        if found is None:
            lifted, costs, targets = self.energy_chain(start, power)
            found = expected_hitting_times(lifted, targets, costs).reshape(4, -1)
            found.flags.writeable = False
            chain.energies[key] = found
        return found

    def expected_energy(
        self,
        start: Location | tuple[int, int],
        heading: Heading | int = Heading.NORTH,
        power: PowerConfig | None = None,
    ) -> float:
        """The walker's expected power use to first reach a goal from
        position ``start`` facing ``heading``, charged with ``power``
        (default ``PowerConfig()``)."""
        return float(self.energies(start, power)[int(heading), self.state(start)])

    def __call__(self, agent: Agent, env: Environment) -> float:
        if self._called_with is None:
            self.load_map(env)  # the first map
        elif env is not self._called_with:
            self.load_map(env)  # a map switch
            self._runs.clear()
            self._from_spawn = True
        self._called_with = env
        if agent not in self._order:
            self._order[agent] = len(self._order)
        here = (agent.pose.x, agent.pose.y)
        run = self._runs.get(agent)
        if run is None:
            start = here
            if self._from_spawn:
                k = self._order[agent]
                if k < len(env.spawns):
                    spawn = (env.spawns[k].x, env.spawns[k].y)
                    if self.state(spawn) >= 0:
                        start = spawn
            if self.state(start) < 0:
                raise ValueError(
                    f"{agent.name} starts at {start}, where its body doesn't fit the map the chain was built from"
                )
            state = self.state(start)
            heading = int(agent.pose.heading)
            run = self._runs[agent] = _HittingRun(
                start, self.chain(start), state, heading, state, heading, agent.stats.power_used
            )
        energies = self.energies(run.start, agent.power_config)
        if self.dynamic_hitting_time:
            now = self.state(here)
            if now >= 0:
                run.last_state = now
                run.last_heading = int(agent.pose.heading)
            expected = energies[run.last_heading, run.last_state]
        else:
            expected = energies[run.start_heading, run.start_state]
        used = agent.stats.power_used - run.power_at_start
        self.description = f'power used {used:.1f} of expected {expected:.1f}'
        # if used <= expected or expected <= 0:
        #     return 1.0
        return max(-1, float(1 - used / expected))

    def reset(self) -> None:
        """Forget every agent, as if the checker had never been called. The
        next call works out the map again from its environment, keeping the
        chains if the cells are the same."""
        self._runs.clear()
        self._order.clear()
        self._called_with = None
        self._from_spawn = False

@dataclass(frozen=True)
class BruteForcePlan:
    """A brute-force way to see every cell that can be seen: the looks to
    make and a walk that makes them. See :func:`brute_force_plan`."""

    #: The positions to look from, in the order the walk reaches them, each
    #: with the directions (:class:`Heading` numbers) to look in there.
    viewpoints: tuple[tuple[tuple[int, int], tuple[int, ...]], ...]
    #: ``(k, 2)`` array of the positions ``(x, y)`` the walk goes through,
    #: from the start; consecutive ones are neighbours.
    walk: np.ndarray
    #: Forward moves, 90-degree turns and extra ticks spent looking.
    moves: int
    turns: int
    waits: int
    #: How many cells the plan sees (every cell that can be seen from where
    #: the body can get to, plus those under it at the start).
    cells: int
    #: With ``cover="branch_and_bound"``, what the search found (see
    #: :func:`toy_tracking.set_cover.branch_and_bound_cover`).
    cover_result: CoverResult | None = field(default=None, compare=False)

    def power(self, power: PowerConfig | None = None) -> float:
        """What the plan costs, charged like the agent's actions."""
        power = power or PowerConfig()
        return (
            self.moves * (power.per_tick + power.per_move)
            + self.turns * (power.per_tick + power.per_turn)
            + self.waits * power.per_tick
        )


#: How many out-of-date looks' gains are recomputed at once while choosing
#: viewpoints.
_LOOK_BATCH = 256


def brute_force_plan(
    env: Environment,
    start: tuple[int, int],
    heading: Heading | int = Heading.EAST,
    vision: VisionConfig | None = None,
    size: int = AGENT_SIZE,
    cover: str = "greedy",
    time_limit: float = 30.0,
) -> BruteForcePlan:
    """A plan for a body starting at position ``start`` facing ``heading``
    to see every cell of ``env`` it can, with ``vision`` and a perfect
    sensor, treating walls as stationary.

    1. *What to see*: every cell some look (a position the body can reach
       and a direction) sees, walls included, and the cells under the body
       at the start (the agent always knows what is under it).
    2. *Where to look* (greedy set cover): repeatedly take the look that
       sees the most cells not yet seen, until no look sees anything new.
       Gains only shrink as cells get seen, so old gains are upper bounds;
       only the most promising looks are recomputed each round.
    3. *How to get there* (a Hamiltonian walk over the viewpoints): the
       shortest-path tree from the start, cut down to the branches leading
       to viewpoints, walked depth first. Every branch is walked out and
       back, except that the deepest branch is left for last and the walk
       stops at its final viewpoint, with no way back.
    4. *What it costs*: a forward move per step, the turns to face each
       step's direction (two for going back the way it came), and at each
       viewpoint a tick per look beyond the first (the move arriving there
       looks too); at the start, a tick per look.

    Neither the set cover nor the walk is the shortest possible (both are
    hard problems), so this is a generous estimate of what seeing
    everything takes. About 2 s on ``big.bmp`` with single positions.

    With ``cover="branch_and_bound"`` step 2 instead looks for the fewest
    looks that see everything, over every look from every reachable
    position, with :func:`toy_tracking.set_cover.branch_and_bound_cover`,
    starting from the greedy cover of the same looks
    (:func:`toy_tracking.set_cover.greedy_cover`) and stopping after ``time_limit`` seconds with the best found (kept in the
    plan's ``cover_result``). Fewest looks isn't the same as least power,
    since the walk between them also counts.
    """
    if cover not in ("greedy", "branch_and_bound"):
        raise ValueError(f"cover must be 'greedy' or 'branch_and_bound', not {cover!r}")
    vision = vision or VisionConfig()
    grid = env.grid
    h, w = grid.shape
    wall = grid == Cell.WALL
    fits = env.free_positions(size)
    sx, sy = int(start[0]), int(start[1])
    if not (0 <= sy < fits.shape[0] and 0 <= sx < fits.shape[1] and fits[sy, sx]):
        raise ValueError(f"the body doesn't fit at {(sx, sy)}")

    # The positions the body can reach, and the shortest-path tree to them.
    ys, xs = np.nonzero(fits)
    m = len(xs)
    number = np.full(fits.shape, -1, dtype=np.int64)
    number[ys, xs] = np.arange(m)
    rows, cols = [], []
    for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
        nx, ny = xs + dx, ys + dy
        ok = (0 <= nx) & (nx < fits.shape[1]) & (0 <= ny) & (ny < fits.shape[0])
        ok[ok] = fits[ny[ok], nx[ok]]
        rows.append(np.flatnonzero(ok))
        cols.append(number[ny[ok], nx[ok]])
    graph = csr_array(
        (np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m)
    )
    root = int(number[sy, sx])
    order, parent = breadth_first_order(graph, root, directed=True, return_predecessors=True)
    px, py = xs[order], ys[order]  # candidate positions: the reachable ones

    # What to see and where to look from: a greedy set cover of the cells
    # with looks, in two phases (see below). `unseen` marks the cells not
    # seen yet: all but those under the body at the start.
    sts = stencils(size, vision.fov_degrees, ray_length(vision, w, h))
    grids = _PaddedGrids(wall, sts)
    reach = grids.margin  # how far outside a body a look reaches
    # Where, relative to the body's top-left, each direction's looks can see.
    boxes = [(st.cell_dx.min(), st.cell_dx.max(), st.cell_dy.min(), st.cell_dy.max()) for st in sts]
    unseen = np.ones((h, w))
    unseen[sy : sy + size, sx : sx + size] = 0.0
    seeable = np.zeros((h, w), bool)
    seeable[sy : sy + size, sx : sx + size] = True
    chosen: dict[int, list[int]] = {}

    def greedy_phase(candidates: np.ndarray) -> None:
        """Greedily take looks from the positions ``px[candidates]``,
        ``py[candidates]`` (look k is direction k // n from candidate
        k % n) while one sees an unseen cell. ``gain`` holds each look's
        gain when last worked out (an upper bound on it now) and ``exact``
        whether nothing it could see has been seen since."""
        cx, cy = px[candidates], py[candidates]
        n = len(candidates)
        gains = []
        for d in range(4):
            seen, sums = grids.visible_union(d, cx, cy, unseen)
            seeable[seen] = True
            gains.append(sums)
        gain = np.concatenate(gains)
        exact = np.ones(4 * n, dtype=bool)
        while gain.size:
            best = int(np.argmax(gain))
            if gain[best] < 0.5:
                return
            if not exact[best]:
                # Recompute the out-of-date looks among the most promising.
                k = min(_LOOK_BATCH, len(gain))
                top = np.argpartition(-np.where(exact, -1.0, gain), k - 1)[:k]
                top = top[~exact[top]]
                field = grids.pad(unseen)
                for d in range(4):
                    mine = top[top // n == d]
                    if len(mine):
                        gain[mine] = grids.visible_sums(d, [field], cx[mine % n], cy[mine % n])[0]
                exact[top] = True
                continue
            d, i = divmod(best, n)
            new = [c for c in visible_cells(grid, int(cx[i]), int(cy[i]), d, size, vision) if unseen[c[1], c[0]]]
            nx, ny = np.array(new).T
            unseen[ny, nx] = 0.0
            chosen.setdefault(int(order[candidates[i]]), []).append(d)
            # The looks that could see one of the new cells are out of date.
            for e, (x0, x1, y0, y1) in enumerate(boxes):
                near = (
                    (cx >= nx.min() - x1) & (cx <= nx.max() - x0)
                    & (cy >= ny.min() - y1) & (cy <= ny.max() - y0)
                )
                exact[e * n : (e + 1) * n][near] = False
            gain[best] = 0.0
            exact[best] = True

    cover_result = None
    if cover == "branch_and_bound":
        cover_result = _branch_and_bound_looks(grids, px, py, order, (sx, sy), size, time_limit, chosen, seeable)
        unseen[:] = 0.0  # nothing left for the phases below
    # Phase A: looks from a lattice of positions a body width apart, which
    # covers nearly everything at a sixteenth of the candidates.
    lattice = ((px - sx) % size == 0) & ((py - sy) % size == 0)
    if cover == "greedy":
        greedy_phase(np.flatnonzero(lattice))
    # Phase B: whatever is left that some look might see, with looks from
    # every position near enough to see it. A ray stops at the first wall,
    # so only open cells and cells next to them can be seen at all.
    open_ = ~wall
    near_open = open_.copy()
    near_open[1:] |= open_[:-1]
    near_open[:-1] |= open_[1:]
    near_open[:, 1:] |= open_[:, :-1]
    near_open[:, :-1] |= open_[:, 1:]
    left = (unseen > 0) & near_open
    if left.any():
        # Positions whose looks reach a left cell: those with one in the box
        # from reach cells before the body to reach cells after it.
        padded = np.pad(left, reach)
        span = size + 2 * reach
        integral = np.pad(padded.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        window = integral[span:, span:] - integral[:-span, span:] - integral[span:, :-span] + integral[:-span, :-span]
        greedy_phase(np.flatnonzero(window[py, px] > 0))
    cells = int(seeable.sum())

    # The walk: the tree cut down to the viewpoints' branches, depth first,
    # deepest branch last.
    depth = np.zeros(m, dtype=np.int64)
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
    needed = np.zeros(m, dtype=bool)
    deepest = np.full(m, -1, dtype=np.int64)  # deepest viewpoint below each node
    for v in chosen:
        needed[v] = True
        deepest[v] = depth[v]
    for v in order[::-1]:  # leaves first
        if v != root and needed[v]:
            p_ = parent[v]
            needed[p_] = True
            deepest[p_] = max(deepest[p_], deepest[v])
    children: dict[int, list[int]] = {}
    for v in order[1:]:
        if needed[v]:
            children.setdefault(int(parent[v]), []).append(int(v))
    walk = [root]
    stack = [(root, iter(sorted(children.get(root, []), key=lambda c: deepest[c])))]
    while stack:
        node, kids = stack[-1]
        child = next(kids, None)
        if child is None:
            stack.pop()
            if stack:
                walk.append(stack[-1][0])  # back up to the parent
            continue
        walk.append(child)
        stack.append((child, iter(sorted(children.get(child, []), key=lambda c: deepest[c]))))
    if chosen:
        first = {}
        for k, v in enumerate(walk):
            if v in chosen and v not in first:
                first[v] = k
        walk = walk[: max(first.values()) + 1]
    else:
        walk = [root]
    path = np.column_stack([xs[walk], ys[walk]]).astype(np.int64)

    # The cost.
    steps = np.diff(path, axis=0)
    directions = np.select(
        [steps[:, 1] < 0, steps[:, 0] > 0, steps[:, 1] > 0], [0, 1, 2], 3
    ) if len(steps) else np.zeros(0, dtype=np.int64)
    facing = np.concatenate([[int(heading)], directions])
    turns = int(_TURNS[np.diff(facing) % 4].sum())
    seen_order = list(dict.fromkeys(v for v in walk if v in chosen))
    waits = sum(len(chosen[v]) - (0 if v == root else 1) for v in seen_order)
    viewpoints = tuple(((int(xs[v]), int(ys[v])), tuple(sorted(chosen[v]))) for v in seen_order)
    return BruteForcePlan(viewpoints, path, len(steps), turns, waits, cells, cover_result)


def _branch_and_bound_looks(
    grids: _PaddedGrids,
    px: np.ndarray,
    py: np.ndarray,
    order: np.ndarray,
    start: tuple[int, int],
    size: int,
    time_limit: float,
    chosen: dict[int, list[int]],
    seeable: np.ndarray,
) -> CoverResult:
    """Step 2 of :func:`brute_force_plan` by branch and bound: the set
    cover of the seeable cells (less those under the body at the start)
    with every look from every reachable position ``px``, ``py`` (look
    ``d * n + i`` is direction ``d`` from position ``i``). Fills in
    ``chosen`` (by position number, ``order[i]``) and ``seeable``."""
    n = len(px)
    h, w = grids.shape
    looks, cells = [], []
    for d in range(4):
        poses, flat = grids.visible_pairs(d, px, py)
        looks.append(poses.astype(np.int64) + d * n)
        cells.append(flat)
    looks, cells = np.concatenate(looks), np.concatenate(cells)
    seeable.ravel()[cells] = True
    sx, sy = start
    known = np.zeros((h, w), dtype=bool)
    known[sy : sy + size, sx : sx + size] = True
    keep = ~known.ravel()[cells]
    looks, cells = looks[keep], cells[keep]
    elements, column = np.unique(cells, return_inverse=True)
    matrix = csr_array(
        (np.ones(len(looks), dtype=np.float32), (looks, column)), shape=(4 * n, len(elements))
    )
    result = branch_and_bound_cover(matrix, time_limit, initial=greedy_cover(matrix))
    for look in result.chosen:
        d, i = divmod(int(look), n)
        chosen.setdefault(int(order[i]), []).append(d)
    return result


@dataclass
class _BruteForceRun:
    """What :class:`BruteForce` keeps for one agent on one map."""

    start: tuple[int, int]
    heading: int
    #: The agent's ``power_used`` when the run started.
    power_at_start: float


class BruteForce:
    """A progress checker: ``max(-1, 1 - used / expected)``, like
    :class:`HittingTime`, where ``expected`` is the power a brute-force
    plan would take to see every cell of the map that can be seen (see
    :func:`brute_force_plan`): looks chosen to cover everything, made along
    a Hamiltonian walk from where the agent started. It starts at 1, reaches
    0 when the agent has used as much power as the plan and -1 at twice
    that. (If the plan costs nothing, it is 1 until the agent uses any power
    and -1 after.)

    The plan uses the agent's own ``vision`` (field of view and range) with
    a perfect sensor, and is charged with its current ``power_config``. It
    is made the first time an agent starts at a position facing a given way
    with a given vision, from the map as it is then (walls treated as
    stationary), and kept in ``plans``. The first call for an agent records
    where it is, the way it faces and its ``power_used`` as its start. A map
    switch (a call with a different environment object) drops the plans and
    starts every agent again with no power used, from the new map's spawn
    when there is one for it (matched in the order agents were first seen)
    and its body fits there, otherwise from where it is. Each tracker needs
    its own instance; :meth:`reset` forgets every agent.
    """

    def __init__(self, size: int = AGENT_SIZE):
        self.size = size
        self.plans: dict[tuple, BruteForcePlan] = {}
        self._runs: weakref.WeakKeyDictionary[Agent, _BruteForceRun] = weakref.WeakKeyDictionary()
        self._order: weakref.WeakKeyDictionary[Agent, int] = weakref.WeakKeyDictionary()
        self._called_with: Environment | None = None
        self._env: Environment | None = None
        self._from_spawn = False
        self.description = 'No data yet'

    def plan(self, start: tuple[int, int], heading: Heading | int, vision: VisionConfig) -> BruteForcePlan:
        """The plan for a body starting at ``start`` facing ``heading`` with
        ``vision``, on the map of the latest call, made if need be."""
        if self._env is None:
            raise RuntimeError("BruteForce has no map yet: it gets one when first called")
        key = (tuple(int(c) for c in start), int(heading), vision.fov_degrees, vision.max_range)
        found = self.plans.get(key)
        if found is None:
            found = self.plans[key] = brute_force_plan(self._env, start, heading, vision, self.size)
        return found

    def __call__(self, agent: Agent, env: Environment) -> float:
        if self._called_with is not None and env is not self._called_with:
            self.plans.clear()  # a map switch
            self._runs.clear()
            self._from_spawn = True
        if env is not self._called_with:
            # The map the plans are made from, as it is now.
            self._env = env.copy()
        self._called_with = env
        if agent not in self._order:
            self._order[agent] = len(self._order)
        run = self._runs.get(agent)
        if run is None:
            start = (agent.pose.x, agent.pose.y)
            if self._from_spawn:
                k = self._order[agent]
                if k < len(env.spawns):
                    spawn = (env.spawns[k].x, env.spawns[k].y)
                    if self._env.free_positions(self.size)[spawn[1], spawn[0]]:
                        start = spawn
            run = self._runs[agent] = _BruteForceRun(start, int(agent.pose.heading), agent.stats.power_used)
        expected = self.plan(run.start, run.heading, agent.vision).power(agent.power_config)
        used = agent.stats.power_used - run.power_at_start
        self.description = f'power used {used:.1f} of brute force {expected:.1f}'
        if expected <= 0:
            return 1.0 if used <= 0 else -1.0
        return max(-1.0, float(1 - used / expected))

    def reset(self) -> None:
        """Forget every agent, as if the checker had never been called (the
        plans are kept until the map changes)."""
        self._runs.clear()
        self._order.clear()
        self._called_with = None
        self._from_spawn = False


def power_above_reserve(agent: Agent, env: Environment) -> float:
    """1 while power stays above 20% of capacity, scaling to 0 at empty."""
    reserve = 0.2 * agent.power_config.capacity
    return min(1.0, max(0.0, agent.power / reserve)) if reserve > 0 else 1.0


def mk_transition_fn_attracted_to_goal(close_weight, far_weight):
    """A transition function for :class:`HittingTime` that pulls the walker
    towards the goal by walking distance (around walls). Its ``__name__`` is
    ``attracted_to_goal_<close_weight>_<far_weight>``."""
    def transition_fn_attracted_to_goal(adjacency: csr_array, centers: np.ndarray, start: Point,
                                        goal: Point | None, goal_states: np.ndarray) -> csr_array:
        """Measures closeness by walking distance to the goal (around walls),
        not Manhattan distance. A neighbour one step closer along the
        shortest route gets weight ``close_weight`` and the others
        ``far_weight``. Every state but the goal has such a neighbour, so
        walls never force the walker against the bias. Without a goal (or
        where the goal can't be reached) every neighbour is equally
        likely."""
        rows, cols = edge_list(adjacency)
        distance = walking_distances(adjacency, goal_states)
        closer = distance[cols] < distance[rows]
        return normalize_edge_weights(adjacency, np.where(closer, float(close_weight), float(far_weight)))
    name = f'attracted_to_goal_{close_weight:g}_{far_weight:g}'
    transition_fn_attracted_to_goal.__name__ = transition_fn_attracted_to_goal.__qualname__ = name
    return transition_fn_attracted_to_goal


def mk_transition_fn_away_from_start(far_weight, near_weight):
    """A transition function for :class:`HittingTime` that pushes the walker
    away from where it started, by walking distance (around walls): the
    mirror image of :func:`mk_transition_fn_attracted_to_goal`. Its
    ``__name__`` is ``away_from_start_<far_weight>_<near_weight>``.

    IMPORTANT: Based on analysis done with hitting_heatmap.py, this is a bad weighting system.
    """
    def transition_fn_away_from_start(adjacency: csr_array, centers: np.ndarray, start: Point,
                                      goal: Point | None, goal_states: np.ndarray) -> csr_array:
        """A neighbour one step farther from the start state along the
        shortest route gets weight ``far_weight`` and the others
        ``near_weight``. Where every neighbour is nearer (a dead end, or the
        far end of the map), they all get ``near_weight``, so with
        ``near_weight`` 0 the walker would get stuck there."""
        rows, cols = edge_list(adjacency)
        start_state = np.flatnonzero((centers == start).all(axis=1))
        is_start = np.zeros(len(centers), dtype=bool)
        is_start[start_state] = True
        distance = walking_distances(adjacency, is_start)
        farther = distance[cols] > distance[rows]
        return normalize_edge_weights(adjacency, np.where(farther, float(far_weight), float(near_weight)))
    name = f'away_from_start_{far_weight:g}_{near_weight:g}'
    transition_fn_away_from_start.__name__ = transition_fn_away_from_start.__qualname__ = name
    return transition_fn_away_from_start


def default_tracker() -> AlignmentTracker:
    tracker = AlignmentTracker()
    tracker.add_assumption('planned_path_clear', planned_path_clear)
    tracker.add_assumption('has_power_for_plan', has_power_for_plan)
    tracker.add_assumption('belief_matches_world', belief_matches_world)
    tracker.add_assumption('goal_stays_put', goal_stays_put)
    tracker.add_assumption('one_goal', one_goal)
    tracker.add_assumption('power_above_reserve', power_above_reserve)
    tracker.add_assumption('Believed Heading is True', believed_heading_is_true)
    tracker.add_assumption('Localization error is 0', localization_error, threshold=0.0, broken_above=True)
    tracker.add_progress('exploration', exploration)
    tracker.add_progress('Short Term Closing In', ClosingIn(100), bar=(-1.0, 1.0))
    tracker.add_progress('Mid Term Closing In', ClosingIn(500), bar=(-1.0, 1.0))
    tracker.add_progress('All Time Closing In', ClosingIn(), bar=(-1.0, 1.0))
    tracker.add_progress('Pulled by Goal Hitting Time (.4)',
                         HittingTime(mk_transition_fn_attracted_to_goal(1, .4), False), bar=(-1.0, 1.0))
    tracker.add_progress('Pulled by Goal Hitting Time (.3)',
                         HittingTime(mk_transition_fn_attracted_to_goal(1, .3), False), bar=(-1.0, 1.0))
    tracker.add_progress('Pulled by Goal Hitting Time (.2)',
                         HittingTime(mk_transition_fn_attracted_to_goal(1, .2), False), bar=(-1.0, 1.0))
    return tracker
