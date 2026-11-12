"""Agents and planners.

Agents only *decide* what to do; the :class:`~toy_tracking.simulation.Simulation`
executes actions against the true environment, charges power, enforces walls
and delivers observations. This keeps physics and perception in one place so
multiple agents can share a world.

An action is the product of a movement (forward, turn left/right, wait) and a
direction to look in (north/east/south/west, i.e. up/right/down/left).
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import TYPE_CHECKING

import numpy as np

from .environment import AGENT_SIZE, Cell, Environment, connected_components
from .vision import GainTracker, VisionConfig
from .vision import look_gains as vision_look_gains

if TYPE_CHECKING:
    from .sensing import Observation


class Heading(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3

    @property
    def delta(self) -> tuple[int, int]:
        return _DELTAS[self]

    def left(self) -> Heading:
        return Heading((self - 1) % 4)

    def right(self) -> Heading:
        return Heading((self + 1) % 4)


_DELTAS = {
    Heading.NORTH: (0, -1),
    Heading.EAST: (1, 0),
    Heading.SOUTH: (0, 1),
    Heading.WEST: (-1, 0),
}


class Move(Enum):
    FORWARD = "forward"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    WAIT = "wait"


@dataclass(frozen=True)
class Action:
    move: Move
    look: Heading


class AgentStatus(Enum):
    ACTIVE = "active"
    REACHED_GOAL = "reached_goal"
    OUT_OF_POWER = "out_of_power"
    STUCK = "stuck"


@dataclass(frozen=True)
class Pose:
    """Top-left corner of the agent's body plus the direction it faces."""

    x: int
    y: int
    heading: Heading

    def apply(self, move: Move) -> Pose:
        if move is Move.FORWARD:
            dx, dy = self.heading.delta
            return Pose(self.x + dx, self.y + dy, self.heading)
        if move is Move.TURN_LEFT:
            return Pose(self.x, self.y, self.heading.left())
        if move is Move.TURN_RIGHT:
            return Pose(self.x, self.y, self.heading.right())
        return self


@dataclass(frozen=True)
class PowerConfig:
    capacity: float = 1000.0
    per_tick: float = 0.1
    per_move: float = 1.0
    per_turn: float = 0.5

    def action_cost(self, action: Action | Move) -> float:
        """Power charged for performing ``action`` (including the tick).
        Looking is free."""
        move = action.move if isinstance(action, Action) else action
        cost = self.per_tick
        if move is Move.FORWARD:
            cost += self.per_move
        elif move in (Move.TURN_LEFT, Move.TURN_RIGHT):
            cost += self.per_turn
        return cost


@dataclass
class AgentStats:
    ticks: int = 0
    moves: int = 0
    turns: int = 0
    waits: int = 0
    bumps: int = 0
    replans: int = 0
    power_used: float = 0.0
    goal_seen_tick: int | None = None


class Agent:
    """Base agent. Subclasses implement :meth:`decide` and usually
    :meth:`observe`."""

    size = AGENT_SIZE

    def __init__(
        self,
        pose: Pose,
        power_config: PowerConfig | None = None,
        name: str = "agent",
        vision: VisionConfig | None = None,
    ):
        self.pose = pose
        self.vision = vision or VisionConfig()
        self.look = pose.heading
        self.power_config = power_config or PowerConfig()
        self.power = self.power_config.capacity
        self.name = name
        self.status = AgentStatus.ACTIVE
        self.stats = AgentStats()
        self.last_observation: Observation | None = None

    @property
    def active(self) -> bool:
        return self.status is AgentStatus.ACTIVE

    @property
    def planned_path(self) -> list[Pose]:
        """Poses the agent intends to visit, for visualisation and assumptions."""
        return []

    @property
    def observed_fraction(self) -> float | None:
        """Fraction of the world the agent has observed, if it keeps a belief."""
        return None

    def decide(self) -> Action:
        raise NotImplementedError

    def observe(self, observation: Observation) -> None:
        """Receive what the agent perceived after its action this tick."""
        self.last_observation = observation

    def on_blocked(self) -> None:
        """Called when a FORWARD move was refused by the simulation (after the
        bump has been delivered through :meth:`observe`)."""


class Mode(Enum):
    EXPLORE = "explore"
    GO_TO_GOAL = "go_to_goal"


class ExplorerAgent(Agent):
    """Starts knowing nothing but the grid size and its own footprint.

    Every belief cell has an *exploration value*: 1 for a cell never seen,
    and for a seen cell a value that grows with the time since it was last
    seen, ``stale_weight * (1 - exp(-age / stale_time))``. Because
    ``stale_weight`` is well below 1, unseen cells always dominate, but once
    nothing unseen is in sight the agent goes back to recheck the cells it
    saw longest ago (the world may have changed since).

    * EXPLORE: moves only through cells it believes are empty, heading for
      the pose with the best ratio of observable value to power cost, and
      each tick looks in whichever direction observes the most value, so it
      rechecks cells on the way.
    * GO_TO_GOAL: once a goal cell has been seen, plans A* to it, treating
      unseen cells as passable. It always looks where it is heading, never
      steps into an unseen cell without looking at it first, and replans if
      what it sees blocks the path. If its belief says the goal can't be
      reached, it goes back to exploring (and rechecking) and retries A*
      whenever its belief changes.

    It assumes there is exactly one goal: when it sees goal cells, it forgets
    any goal cells it believed in elsewhere (they become unknown), and it
    replans whenever where it believes the goal is changes.
    """

    def __init__(
        self,
        pose: Pose,
        width: int,
        height: int,
        power_config: PowerConfig | None = None,
        name: str = "explorer",
        cost_offset: float = 5.0,
        stale_weight: float = 0.05,
        stale_time: float = 200.0,
        vision: VisionConfig | None = None,
    ):
        super().__init__(pose, power_config, name, vision)
        self.belief = Environment(np.full((height, width), Cell.UNKNOWN, dtype=np.uint8))
        self.belief.clear(pose.x, pose.y, self.size, self.size)
        # Tick each cell was last observed; -1 for never.
        self.last_seen = np.full((height, width), -1, dtype=np.int64)
        self.last_seen[pose.y : pose.y + self.size, pose.x : pose.x + self.size] = 0
        self.mode = Mode.EXPLORE
        # Added to path cost when scoring exploration targets, so a nearby
        # small gain doesn't always beat a slightly further large one.
        self.cost_offset = cost_offset
        self.stale_weight = stale_weight
        self.stale_time = stale_time
        self.plan: deque[Move] = deque()
        self._path: deque[Pose] = deque()
        self.target: Pose | None = None
        self._target_gain = 0.0
        self.needs_replan = True
        # Straight rays are cheap to evaluate from scratch every tick; fans
        # are kept up to date incrementally instead.
        self._gain_tracker = (
            GainTracker(self.size, self.vision, stale_weight, stale_time)
            if self.vision.fov_degrees > 0
            else None
        )

    @property
    def planned_path(self) -> list[Pose]:
        return list(self._path)

    @property
    def observed_fraction(self) -> float:
        return self.belief.known_fraction()

    @property
    def blocking(self) -> frozenset[Cell]:
        if self.mode is Mode.EXPLORE:
            return frozenset({Cell.WALL, Cell.UNKNOWN})
        return frozenset({Cell.WALL})

    def staleness(self) -> np.ndarray:
        """How out of date each cell is: 0 if seen this tick, rising towards 1
        as ``1 - exp(-age / stale_time)``; 1 if never seen."""
        unseen = self.last_seen < 0
        result = np.ones(self.last_seen.shape)
        if self.stale_time > 0:
            age = self.stats.ticks - self.last_seen[~unseen]
            result[~unseen] = -np.expm1(-age / self.stale_time)
        return result

    def cell_values(self) -> np.ndarray:
        """Exploration value of every cell: 1 if never seen, otherwise
        rising from 0 towards ``stale_weight`` with time since last seen."""
        values = self.stale_weight * self.staleness()
        values[self.last_seen < 0] = 1.0
        return values

    def gains(self) -> np.ndarray:
        """``gains[direction, y, x]``: the exploration value the agent would
        see from each pose, as :func:`look_gains` with :meth:`cell_values`."""
        if self._gain_tracker is None:
            return look_gains(self.belief, self.size, self.cell_values(), self.vision)
        return self._gain_tracker.gains(self.belief.grid, self.last_seen, self.stats.ticks)

    # ---------------------------------------------------------------- decide
    def decide(self) -> Action:
        p = self.pose
        # Standing somewhere is as good as observing it: it's empty (if the
        # goal were here the run would be over, so a goal believed here moved).
        self.last_seen[p.y : p.y + self.size, p.x : p.x + self.size] = self.stats.ticks
        footprint = self.belief.region(p.x, p.y, self.size, self.size)
        if (footprint != Cell.EMPTY).any():
            if (footprint == Cell.GOAL).any():
                self.needs_replan = True
            self.belief.clear(p.x, p.y, self.size, self.size)

        gains = self.gains() if self.mode is Mode.EXPLORE else None
        if (
            self.needs_replan
            or not self.path_valid()
            or (gains is not None and self._target_exhausted(gains))
        ):
            self.replan(gains)
            if self.mode is Mode.GO_TO_GOAL:
                gains = None
            elif gains is None:
                gains = self.gains()

        if len(self.plan) == 0:
            if gains is not None and gains[:, p.y, p.x].max() > 0:
                # The best place to look from is right here.
                return self._act(Move.WAIT, gains)
            self.status = AgentStatus.STUCK
            return Action(Move.WAIT, self.look)

        move = self.plan[0]
        if move is Move.FORWARD and self._front_unknown():
            # Never walk into the unknown: look first.
            return Action(Move.WAIT, self.pose.heading)
        self.plan.popleft()
        self._path.popleft()
        return self._act(move, gains)

    def _act(self, move: Move, gains: np.ndarray | None) -> Action:
        nxt = self.pose.apply(move)
        if gains is None:
            look = nxt.heading
        else:
            per_dir = gains[:, nxt.y, nxt.x]
            # Prefer looking where we'll face when gains tie.
            look = nxt.heading if per_dir[nxt.heading] == per_dir.max() else Heading(int(per_dir.argmax()))
        return Action(move, look)

    def _front_unknown(self) -> bool:
        x, y, w, h = front_rect(self.pose, self.size, 1)
        return bool((self.belief.region(x, y, w, h) == Cell.UNKNOWN).any())

    def _target_exhausted(self, gains: np.ndarray) -> bool:
        """The target is no longer worth going to once looking on the way
        has collected at least half of what made it attractive."""
        t = self.target
        if t is None:
            return True
        current = gains[:, t.y, t.x].max()
        return current <= 0 or current < 0.5 * self._target_gain

    # --------------------------------------------------------------- planning
    def replan(self, gains: np.ndarray | None = None) -> None:
        self.stats.replans += 1
        self.needs_replan = False
        result = None
        if (self.belief.grid == Cell.GOAL).any():
            self.mode = Mode.GO_TO_GOAL
            result = plan_path(
                self.belief, self.pose, self.power_config, self.size, self.blocking
            )
        if result is None:
            # No goal seen yet, or the belief says it can't be reached.
            self.mode = Mode.EXPLORE
            if gains is None:
                gains = self.gains()
            best = gains.max(axis=0)
            result = plan_exploration(
                self.belief, self.pose, self.power_config, best, self.size, self.cost_offset
            )
            if result is not None:
                target = result[1][-1] if result[1] else self.pose
                self._target_gain = float(best[target.y, target.x])
        if result is None:
            self.plan, self._path, self.target = deque(), deque(), None
        else:
            self.plan, self._path = deque(result[0]), deque(result[1])
            self.target = result[1][-1] if result[1] else self.pose

    def path_valid(self) -> bool:
        blocking = list(self.blocking)
        return all(
            p.x >= 0
            and p.y >= 0
            and not np.isin(self.belief.region(p.x, p.y, self.size, self.size), blocking).any()
            for p in self._path
        )

    # ------------------------------------------------------------- perception
    def observe(self, observation: Observation) -> None:
        super().observe(observation)
        if not len(observation):
            return
        self.last_seen[observation.ys, observation.xs] = self.stats.ticks
        believed = self.belief.grid[observation.ys, observation.xs]
        if np.array_equal(believed, observation.values):
            return
        goal_before = self.belief.grid == Cell.GOAL
        self.belief.set_cells(observation.xs, observation.ys, observation.values)
        seen_goal = observation.values == Cell.GOAL
        if seen_goal.any():
            self._forget_other_goals(observation.xs[seen_goal], observation.ys[seen_goal])
            if self.stats.goal_seen_tick is None:
                self.stats.goal_seen_tick = self.stats.ticks
        if self.mode is Mode.GO_TO_GOAL and not np.array_equal(
            goal_before, self.belief.grid == Cell.GOAL
        ):
            # The goal is somewhere else (or gone): the plan leads to the old spot.
            self.needs_replan = True
        if (self.belief.grid == Cell.GOAL).any() and self.mode is Mode.EXPLORE:
            # New information may have opened a way to a known goal.
            self.mode = Mode.GO_TO_GOAL
            self.needs_replan = True
        if not self.path_valid():
            self.needs_replan = True

    def on_blocked(self) -> None:
        self.needs_replan = True

    def _forget_other_goals(self, xs: np.ndarray, ys: np.ndarray) -> None:
        """Keep the believed goal cells joined to the ones just seen at
        ``(xs, ys)`` and mark any others unknown: there's only one goal."""
        goal = self.belief.grid == Cell.GOAL
        seen = set(zip(ys.tolist(), xs.tolist()))
        stale = [
            g for g in connected_components(goal) if not seen.intersection(map(tuple, g.tolist()))
        ]
        if stale:
            ys_, xs_ = np.concatenate(stale).T
            self.belief.set_cells(xs_, ys_, np.full(len(xs_), Cell.UNKNOWN, dtype=np.uint8))


def front_rect(pose: Pose, size: int, depth: int) -> tuple[int, int, int, int]:
    """``(x, y, width, height)`` of the ``depth``-deep strip in front of a body."""
    x, y = pose.x, pose.y
    if pose.heading is Heading.NORTH:
        return x, y - depth, size, depth
    if pose.heading is Heading.SOUTH:
        return x, y + size, size, depth
    if pose.heading is Heading.EAST:
        return x + size, y, depth, size
    return x - depth, y, depth, size


# --------------------------------------------------------------------------
# Planning


_MOVES = (Move.FORWARD, Move.TURN_LEFT, Move.TURN_RIGHT)


def plan_path(
    env: Environment,
    start: Pose,
    power: PowerConfig,
    size: int = AGENT_SIZE,
    blocking: frozenset[Cell] | None = None,
) -> tuple[list[Move], list[Pose]] | None:
    """A* over ``(x, y, heading)`` to any pose touching a goal cell,
    minimising total power. Cells in ``blocking`` (default: walls) can't be
    entered.

    Returns the moves and the pose reached after each one, or ``None`` if no
    goal is reachable.
    """
    free = env.free_positions(size, blocking)
    goals = env.goal_positions(size)
    if not goals.any():
        return None
    if goals[start.y, start.x]:
        return [], []

    # Manhattan distance to the nearest goal-touching position, scaled by the
    # cheapest cost of advancing one cell: admissible since turns cost >= 0.
    step_cost = power.per_move + power.per_tick
    h_map = _l1_distance_transform(goals) * step_cost
    return _search(free, start, power, lambda p: goals[p.y, p.x], lambda p: h_map[p.y, p.x])


def plan_exploration(
    belief: Environment,
    start: Pose,
    power: PowerConfig,
    gain: np.ndarray,
    size: int = AGENT_SIZE,
    cost_offset: float = 5.0,
) -> tuple[list[Move], list[Pose]] | None:
    """Dijkstra over known-empty poses, choosing the one that maximises
    ``gain / (cost + cost_offset)`` where ``gain[y, x]`` is the exploration
    value observable from that position (see :func:`look_gains`).

    Returns the moves to reach it (possibly none, if the best spot is where
    the agent stands), or ``None`` if no reachable pose can observe anything.
    """
    free = belief.free_positions(size, frozenset({Cell.WALL, Cell.UNKNOWN}))
    rows, cols = free.shape
    costs = {m: power.action_cost(m) for m in _MOVES}
    counter = itertools.count()
    best_g: dict[Pose, float] = {start: 0.0}
    parent: dict[Pose, tuple[Pose, Move]] = {}
    heap = [(0.0, next(counter), start)]
    best_score, best_pose = 0.0, None

    while heap:
        g, _, pose = heapq.heappop(heap)
        if g > best_g[pose]:
            continue
        score = gain[pose.y, pose.x] / (g + cost_offset)
        if score > best_score:
            best_score, best_pose = score, pose
        for move in _MOVES:
            nxt = pose.apply(move)
            if not (0 <= nxt.x < cols and 0 <= nxt.y < rows and free[nxt.y, nxt.x]):
                continue
            ng = g + costs[move]
            if ng < best_g.get(nxt, float("inf")):
                best_g[nxt] = ng
                parent[nxt] = (pose, move)
                heapq.heappush(heap, (ng, next(counter), nxt))

    if best_pose is None:
        return None
    return _reconstruct(parent, start, best_pose)


def look_gains(
    belief: Environment,
    size: int = AGENT_SIZE,
    values: np.ndarray | None = None,
    vision: VisionConfig | None = None,
) -> np.ndarray:
    """``gains[direction, y, x]``: total exploration value a body at top-left
    ``(x, y)`` could observe by looking in ``direction``, with ``vision``'s
    field of view (default: straight rays with no range limit).

    ``values[y, x]`` is the value of observing each cell (default: 1 for
    unknown cells, 0 otherwise). Sight stops at the first *known* wall, which
    is counted, so it is an optimistic estimate (an unknown cell may turn out
    to be a wall). See :mod:`toy_tracking.vision`.
    """
    return vision_look_gains(belief.grid, size, values, vision)


def _search(free, start, power, is_goal, heuristic):
    rows, cols = free.shape
    costs = {m: power.action_cost(m) for m in _MOVES}
    counter = itertools.count()
    best: dict[Pose, float] = {start: 0.0}
    parent: dict[Pose, tuple[Pose, Move]] = {}
    heap = [(heuristic(start), next(counter), 0.0, start)]

    while heap:
        _, _, g, pose = heapq.heappop(heap)
        if g > best.get(pose, float("inf")):
            continue
        if is_goal(pose):
            return _reconstruct(parent, start, pose)
        for move in _MOVES:
            nxt = pose.apply(move)
            if not (0 <= nxt.x < cols and 0 <= nxt.y < rows and free[nxt.y, nxt.x]):
                continue
            ng = g + costs[move]
            if ng < best.get(nxt, float("inf")):
                best[nxt] = ng
                parent[nxt] = (pose, move)
                heapq.heappush(heap, (ng + heuristic(nxt), next(counter), ng, nxt))
    return None


def _reconstruct(parent, start: Pose, end: Pose) -> tuple[list[Move], list[Pose]]:
    moves, poses = [], []
    pose = end
    while pose != start:
        prev, move = parent[pose]
        moves.append(move)
        poses.append(pose)
        pose = prev
    return moves[::-1], poses[::-1]


def _l1_distance_transform(mask: np.ndarray) -> np.ndarray:
    """Exact Manhattan distance from every cell to the nearest True cell."""
    big = mask.shape[0] + mask.shape[1] + 1
    dist = np.where(mask, 0, big).astype(np.int64)
    for axis in (1, 0):
        idx = np.arange(dist.shape[axis])
        idx = idx[None, :] if axis == 1 else idx[:, None]
        fwd = np.minimum.accumulate(dist - idx, axis=axis) + idx
        rev = np.flip(np.minimum.accumulate(np.flip(dist + idx, axis), axis=axis), axis)
        dist = np.minimum(fwd, rev - idx)
    return dist
