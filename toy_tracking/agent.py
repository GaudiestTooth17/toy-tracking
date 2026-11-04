"""Agents and the A* planner.

Agents only *decide* what to do; the :class:`~toy_tracking.simulation.Simulation`
executes actions against the true environment, charges power and enforces
walls. This keeps physics in one place so multiple agents can share a world.
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np

from .environment import AGENT_SIZE, Environment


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


class Action(Enum):
    FORWARD = "forward"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    WAIT = "wait"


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

    def apply(self, action: Action) -> Pose:
        if action is Action.FORWARD:
            dx, dy = self.heading.delta
            return Pose(self.x + dx, self.y + dy, self.heading)
        if action is Action.TURN_LEFT:
            return Pose(self.x, self.y, self.heading.left())
        if action is Action.TURN_RIGHT:
            return Pose(self.x, self.y, self.heading.right())
        return self


@dataclass(frozen=True)
class PowerConfig:
    capacity: float = 1000.0
    per_tick: float = 0.1
    per_move: float = 1.0
    per_turn: float = 0.5

    def action_cost(self, action: Action) -> float:
        """Power charged for performing ``action`` (including the tick)."""
        cost = self.per_tick
        if action is Action.FORWARD:
            cost += self.per_move
        elif action in (Action.TURN_LEFT, Action.TURN_RIGHT):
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


class Agent:
    """Base agent. Subclasses implement :meth:`decide`."""

    size = AGENT_SIZE

    def __init__(
        self,
        pose: Pose,
        power_config: PowerConfig | None = None,
        name: str = "agent",
    ):
        self.pose = pose
        self.power_config = power_config or PowerConfig()
        self.power = self.power_config.capacity
        self.name = name
        self.status = AgentStatus.ACTIVE
        self.stats = AgentStats()

    @property
    def active(self) -> bool:
        return self.status is AgentStatus.ACTIVE

    @property
    def planned_path(self) -> list[Pose]:
        """Poses the agent intends to visit, for visualisation and assumptions."""
        return []

    def decide(self, env: Environment) -> Action:
        """Choose the next action. ``env`` is the true world; agents should
        only learn from it through explicit sensing."""
        raise NotImplementedError

    def on_blocked(self, env: Environment) -> None:
        """Called when a FORWARD action was refused by the simulation."""


class AStarAgent(Agent):
    """Plans with A* on its *belief* of the world (initially the original
    environment) and replans when sensing shows the belief was wrong.

    Each tick it senses the ``sensor_range`` cells directly in front of its
    body and copies the true contents into its belief.
    """

    def __init__(
        self,
        pose: Pose,
        belief: Environment,
        power_config: PowerConfig | None = None,
        name: str = "astar",
        sensor_range: int = 1,
    ):
        super().__init__(pose, power_config, name)
        self.belief = belief.copy()
        self.sensor_range = sensor_range
        self.plan: deque[Action] = deque()
        self._path: deque[Pose] = deque()
        self.needs_replan = True

    @property
    def planned_path(self) -> list[Pose]:
        return list(self._path)

    def decide(self, env: Environment) -> Action:
        self.sense(env, self.sensor_range)
        if self.needs_replan or not self.plan:
            self.replan()
        if not self.plan:
            self.status = AgentStatus.STUCK
            return Action.WAIT
        self._path.popleft()
        return self.plan.popleft()

    def on_blocked(self, env: Environment) -> None:
        # Bumping into something is a (depth 1) observation of what's ahead.
        self.sense(env, 1)
        self.needs_replan = True

    def sense(self, env: Environment, depth: int) -> bool:
        """Copy the true cells ahead into the belief. Returns True if the
        belief changed."""
        if depth <= 0:
            return False
        x, y, w, h = front_rect(self.pose, self.size, depth)
        actual = env.region(x, y, w, h)
        believed = self.belief.region(x, y, w, h)
        if np.array_equal(actual, believed):
            return False
        self.belief.copy_region_from(env, x, y, w, h)
        if not self.path_valid():
            self.needs_replan = True
        return True

    def path_valid(self) -> bool:
        return all(self.belief.footprint_free(p.x, p.y, self.size) for p in self._path)

    def replan(self) -> None:
        self.stats.replans += 1
        self.needs_replan = False
        result = plan_path(self.belief, self.pose, self.power_config, self.size)
        if result is None:
            self.plan, self._path = deque(), deque()
        else:
            self.plan, self._path = deque(result[0]), deque(result[1])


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


def plan_path(
    env: Environment,
    start: Pose,
    power: PowerConfig,
    size: int = AGENT_SIZE,
) -> tuple[list[Action], list[Pose]] | None:
    """A* over ``(x, y, heading)`` minimising total power.

    Returns the actions and the pose reached after each one, or ``None`` if no
    goal is reachable.
    """
    free = env.free_positions(size)
    goals = env.goal_positions(size)
    if not goals.any():
        return None
    if goals[start.y, start.x]:
        return [], []

    # Manhattan distance to the nearest goal-touching position, scaled by the
    # cheapest cost of advancing one cell: admissible since turns cost >= 0.
    step_cost = power.per_move + power.per_tick
    h_map = _l1_distance_transform(goals) * step_cost
    rows, cols = free.shape

    actions = (Action.FORWARD, Action.TURN_LEFT, Action.TURN_RIGHT)
    costs = {a: power.action_cost(a) for a in actions}
    counter = itertools.count()
    best: dict[Pose, float] = {start: 0.0}
    parent: dict[Pose, tuple[Pose, Action]] = {}
    heap = [(h_map[start.y, start.x], next(counter), 0.0, start)]

    while heap:
        _, _, g, pose = heapq.heappop(heap)
        if g > best.get(pose, float("inf")):
            continue
        if goals[pose.y, pose.x]:
            return _reconstruct(parent, start, pose)
        for action in actions:
            nxt = pose.apply(action)
            if not (0 <= nxt.x < cols and 0 <= nxt.y < rows and free[nxt.y, nxt.x]):
                continue
            ng = g + costs[action]
            if ng < best.get(nxt, float("inf")):
                best[nxt] = ng
                parent[nxt] = (pose, action)
                heapq.heappush(
                    heap, (ng + h_map[nxt.y, nxt.x], next(counter), ng, nxt)
                )
    return None


def _reconstruct(parent, start: Pose, end: Pose) -> tuple[list[Action], list[Pose]]:
    actions, poses = [], []
    pose = end
    while pose != start:
        prev, action = parent[pose]
        actions.append(action)
        poses.append(pose)
        pose = prev
    return actions[::-1], poses[::-1]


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
