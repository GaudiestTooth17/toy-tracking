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

from .environment import AGENT_SIZE, Cell, Environment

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
    ):
        self.pose = pose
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

    * EXPLORE: moves only through cells it knows are empty, heading for the
      pose with the best ratio of observable unknown cells to power cost, and
      each tick looks in whichever direction reveals the most unknown cells.
    * GO_TO_GOAL: as soon as any goal cell has been seen, plans A* to it,
      treating unknown cells as passable. It always looks where it is heading
      and never steps into an unknown cell without looking at it first, then
      replans if what it sees blocks the path.
    """

    def __init__(
        self,
        pose: Pose,
        width: int,
        height: int,
        power_config: PowerConfig | None = None,
        name: str = "explorer",
        cost_offset: float = 5.0,
    ):
        super().__init__(pose, power_config, name)
        self.belief = Environment(np.full((height, width), Cell.UNKNOWN, dtype=np.uint8))
        self.belief.clear(pose.x, pose.y, self.size, self.size)
        self.mode = Mode.EXPLORE
        # Added to path cost when scoring exploration targets, so a nearby
        # small gain doesn't always beat a slightly further large one.
        self.cost_offset = cost_offset
        self.plan: deque[Move] = deque()
        self._path: deque[Pose] = deque()
        self.target: Pose | None = None
        self.needs_replan = True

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

    # ---------------------------------------------------------------- decide
    def decide(self) -> Action:
        gains = look_gains(self.belief, self.size) if self.mode is Mode.EXPLORE else None
        if (
            self.needs_replan
            or not self.path_valid()
            or (gains is not None and self._target_exhausted(gains))
        ):
            self.replan(gains)

        if not self.plan:
            if gains is not None and gains[:, self.pose.y, self.pose.x].max() > 0:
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
        t = self.target
        return t is None or gains[:, t.y, t.x].max() == 0

    # --------------------------------------------------------------- planning
    def replan(self, gains: np.ndarray | None = None) -> None:
        self.stats.replans += 1
        self.needs_replan = False
        if self.mode is Mode.GO_TO_GOAL:
            result = plan_path(
                self.belief, self.pose, self.power_config, self.size, self.blocking
            )
        else:
            if gains is None:
                gains = look_gains(self.belief, self.size)
            result = plan_exploration(
                self.belief,
                self.pose,
                self.power_config,
                gains.max(axis=0),
                self.size,
                self.cost_offset,
            )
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
        believed = self.belief.grid[observation.ys, observation.xs]
        if np.array_equal(believed, observation.values):
            return
        self.belief.set_cells(observation.xs, observation.ys, observation.values)
        if (observation.values == Cell.GOAL).any():
            if self.stats.goal_seen_tick is None:
                self.stats.goal_seen_tick = self.stats.ticks
            if self.mode is Mode.EXPLORE:
                self.mode = Mode.GO_TO_GOAL
                self.needs_replan = True
        if not self.path_valid():
            self.needs_replan = True

    def on_blocked(self) -> None:
        self.needs_replan = True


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
    ``gain / (cost + cost_offset)`` where ``gain[y, x]`` is the number of
    unknown cells observable from that position.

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


def look_gains(belief: Environment, size: int = AGENT_SIZE) -> np.ndarray:
    """``gains[direction, y, x]``: how many unknown cells a body at top-left
    ``(x, y)`` could see by looking in ``direction``.

    Each ray counts unknown cells until the first *known* wall, so it is an
    optimistic estimate (an unknown cell may turn out to be a wall).
    """
    grid = belief.grid
    h, w = grid.shape
    unknown = grid == Cell.UNKNOWN
    wall = grid == Cell.WALL
    # ray[y, x] for rays travelling east, starting at (x, y); padded with a
    # zero column at x = w for rays that start off the grid.
    east = _ray_counts(unknown, wall)
    west = _ray_counts(unknown[:, ::-1], wall[:, ::-1])[:, ::-1]
    south = _ray_counts(unknown.T, wall.T).T
    north = _ray_counts(unknown[::-1].T, wall[::-1].T).T[::-1]

    rows, cols = h - size + 1, w - size + 1
    gains = np.zeros((4, rows, cols), dtype=np.int64)
    zero_col = np.zeros((h, 1), dtype=np.int64)
    zero_row = np.zeros((1, w), dtype=np.int64)
    east_p = np.hstack([east, zero_col])  # index x + size may equal w
    west_p = np.hstack([zero_col, west])  # index x - 1 may be -1 -> shift by 1
    south_p = np.vstack([south, zero_row])
    north_p = np.vstack([zero_row, north])
    for i in range(size):
        gains[Heading.EAST] += east_p[i : i + rows, size : size + cols]
        gains[Heading.WEST] += west_p[i : i + rows, 0:cols]
        gains[Heading.SOUTH] += south_p[size : size + rows, i : i + cols]
        gains[Heading.NORTH] += north_p[0:rows, i : i + cols]
    return gains


def _ray_counts(unknown: np.ndarray, wall: np.ndarray) -> np.ndarray:
    """For rays travelling in +x from each cell: number of unknown cells from
    that cell up to (not including) the first known wall."""
    h, w = unknown.shape
    # suffix[y, x] = unknown cells in [x, w)
    suffix = np.zeros((h, w + 1), dtype=np.int64)
    suffix[:, :w] = np.cumsum(unknown[:, ::-1], axis=1)[:, ::-1]
    # next_wall[y, x] = first index >= x holding a wall (w if none)
    idx = np.where(wall, np.arange(w), w)
    next_wall = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]
    return suffix[:, :w] - np.take_along_axis(suffix, next_wall, axis=1)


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
