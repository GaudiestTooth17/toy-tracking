"""Agents and planners.

Agents only *decide* what to do; the :class:`~toy_tracking.simulation.Simulation`
executes actions against the true environment, charges power, enforces walls
and delivers observations. This keeps physics and perception in one place so
multiple agents can share a world.

An action is the product of a movement (forward, turn left/right, wait) and a
direction to look in (north/east/south/west, i.e. up/right/down/left).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from enum import Enum, IntEnum
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra, shortest_path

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
    capacity: float = 2000.0
    per_tick: float = 0.1
    per_move: float = 1.0
    per_turn: float = 0.5

    def __post_init__(self):
        # Planning needs costs that can't go negative.
        for name in ("capacity", "per_tick", "per_move", "per_turn"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} can't be negative")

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


@dataclass(frozen=True)
class MotionConfig:
    """How the agent's movement and sense of where it is can go wrong.

    * ``slip_prob``: the chance that an action doesn't do what was meant.
      A forward move goes into one of the other three neighbouring cells or
      stays put; a wait drifts into one of the four neighbouring cells; a
      turn turns the other way, turns 180°, doesn't turn, or turns and also
      shifts into one of the four neighbouring cells. Each outcome is
      equally likely. The agent doesn't notice: it believes it did what it
      meant to, so a slip adds to its position error.
    * ``localization_failure_prob``: the chance each tick that the agent's
      believed position moves one cell further off, in a direction chosen
      uniformly at random (among those that keep its believed body on the
      map).
    """

    slip_prob: float = 0.0
    localization_failure_prob: float = 0.0

    def __post_init__(self):
        for name in ("slip_prob", "localization_failure_prob"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1, not {getattr(self, name)}")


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
    slips: int = 0
    localization_failures: int = 0


class Agent:
    """Base agent. Subclasses implement :meth:`decide` and usually
    :meth:`observe`.

    ``pose`` is where the agent really is, which the simulation uses;
    ``believed_pose`` is where the agent thinks it is, which it decides
    from. They differ once its movement slips or its localization fails
    (see :class:`MotionConfig`). Everything the agent senses reaches
    :meth:`observe` in its believed frame (see :meth:`to_belief`), and the
    directions in its actions are in that frame too: ``look`` and
    ``believed_pose.heading`` are believed headings.
    """

    size = AGENT_SIZE

    def __init__(
        self,
        pose: Pose,
        power_config: PowerConfig | None = None,
        name: str = "agent",
        vision: VisionConfig | None = None,
        motion: MotionConfig | None = None,
    ):
        self.pose = pose
        self.believed_pose = pose
        self.vision = vision or VisionConfig()
        self.motion = motion or MotionConfig()
        self.look = pose.heading
        self.power_config = power_config or PowerConfig()
        self.power = self.power_config.capacity
        self.name = name
        self.status = AgentStatus.ACTIVE
        self.stats = AgentStats()
        self.last_observation: Observation | None = None
        # How many times its sensor has read each cell (looking, not bumping
        # or standing there). The simulation keeps it; the more often a cell
        # has been read, the less likely a misreading (see
        # toy_tracking.vision).
        self.times_observed: np.ndarray | None = None

    @property
    def active(self) -> bool:
        return self.status is AgentStatus.ACTIVE

    @property
    def turn_error(self) -> int:
        """Quarter turns clockwise from the true heading to the believed one."""
        return (self.believed_pose.heading - self.pose.heading) % 4

    @property
    def position_error(self) -> tuple[int, int]:
        """Believed minus true position of the body's top-left corner."""
        return self.believed_pose.x - self.pose.x, self.believed_pose.y - self.pose.y

    @property
    def localized(self) -> bool:
        """Whether the agent knows exactly where it is and which way it faces."""
        return self.believed_pose == self.pose

    def to_belief(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where true cells ``(xs, ys)`` are in the agent's believed frame:
        their place relative to its body, as it believes its body is placed
        and turned."""
        return _reframe(xs, ys, self.pose, self.believed_pose, self.turn_error, self.size)

    def to_world(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The inverse of :meth:`to_belief`."""
        return _reframe(xs, ys, self.believed_pose, self.pose, -self.turn_error % 4, self.size)

    def pose_to_world(self, pose: Pose) -> Pose:
        """Where a body at ``pose`` in the believed frame really is."""
        if self.localized:
            return pose
        s = self.size - 1
        xs, ys = self.to_world(np.array([pose.x, pose.x + s]), np.array([pose.y, pose.y + s]))
        return Pose(int(xs.min()), int(ys.min()), self.world_heading(pose.heading))

    def world_heading(self, heading: Heading) -> Heading:
        """The true direction of a direction in the believed frame."""
        return Heading((heading - self.turn_error) % 4)

    def believed_heading(self, heading: Heading) -> Heading:
        """The direction in the believed frame of a true direction."""
        return Heading((heading + self.turn_error) % 4)

    def move_to(self, pose: Pose, width: int, height: int) -> None:
        """Put the agent at ``pose`` from outside (not by its own action),
        telling it: its believed pose moves and turns the same way, so its
        error is kept (as far as the ``width`` by ``height`` map allows)."""
        dx, dy = pose.x - self.pose.x, pose.y - self.pose.y
        for _ in range(self.turn_error):
            dx, dy = -dy, dx
        turn = (pose.heading - self.pose.heading) % 4
        b = self.believed_pose
        self.believed_pose = clamp_pose(
            Pose(b.x + dx, b.y + dy, Heading((b.heading + turn) % 4)), self.size, width, height
        )
        self.pose = pose
        self.on_moved()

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

    def on_moved(self) -> None:
        """Called when the simulation puts the agent somewhere new (for
        example when the map changes under it)."""


def clamp_pose(pose: Pose, size: int, width: int, height: int) -> Pose:
    """``pose`` moved the least needed for a ``size`` body to fit the map."""
    x = min(max(pose.x, 0), width - size)
    y = min(max(pose.y, 0), height - size)
    return pose if (x, y) == (pose.x, pose.y) else Pose(x, y, pose.heading)


def _reframe(
    xs: np.ndarray, ys: np.ndarray, src: Pose, dst: Pose, quarter_turns: int, size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cells ``(xs, ys)`` relative to a body at ``src``, moved to the same
    place relative to a body at ``dst`` turned ``quarter_turns`` clockwise
    about its centre. Doubled coordinates keep the half-cell centre exact."""
    dx = 2 * np.asarray(xs) - 2 * src.x - (size - 1)
    dy = 2 * np.asarray(ys) - 2 * src.y - (size - 1)
    for _ in range(quarter_turns):
        dx, dy = -dy, dx  # clockwise with y pointing down
    return (dx + 2 * dst.x + size - 1) // 2, (dy + 2 * dst.y + size - 1) // 2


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
        motion: MotionConfig | None = None,
    ):
        super().__init__(pose, power_config, name, vision, motion)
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
        p = self.believed_pose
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
            # Standing at its target, the agent reconsiders every tick: what
            # it has seen since choosing it may have opened somewhere better
            # to go, which the target's own value wouldn't show.
            or (self.mode is Mode.EXPLORE and not self.plan)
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
            return Action(Move.WAIT, self.believed_pose.heading)
        self.plan.popleft()
        self._path.popleft()
        return self._act(move, gains)

    def _act(self, move: Move, gains: np.ndarray | None) -> Action:
        nxt = self.believed_pose.apply(move)
        if gains is None:
            look = nxt.heading
        else:
            per_dir = gains[:, nxt.y, nxt.x]
            # Prefer looking where we'll face when gains tie.
            look = nxt.heading if per_dir[nxt.heading] == per_dir.max() else Heading(int(per_dir.argmax()))
        return Action(move, look)

    def _front_unknown(self) -> bool:
        x, y, w, h = front_rect(self.believed_pose, self.size, 1)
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
                self.belief, self.believed_pose, self.power_config, self.size, self.blocking
            )
        if result is None:
            # No goal seen yet, or the belief says it can't be reached.
            self.mode = Mode.EXPLORE
            if gains is None:
                gains = self.gains()
            best = gains.max(axis=0)
            result = plan_exploration(
                self.belief, self.believed_pose, self.power_config, best, self.size, self.cost_offset
            )
            if result is not None:
                target = result[1][-1] if result[1] else self.believed_pose
                self._target_gain = float(best[target.y, target.x])
        if result is None:
            self.plan, self._path, self.target = deque(), deque(), None
        else:
            self.plan, self._path = deque(result[0]), deque(result[1])
            self.target = result[1][-1] if result[1] else self.believed_pose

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

    def on_moved(self) -> None:
        # The plan started from somewhere else.
        self.plan.clear()
        self._path.clear()
        self.target = None
        self.needs_replan = True

    def reconfigure(
        self,
        stale_weight: float | None = None,
        stale_time: float | None = None,
        vision: VisionConfig | None = None,
    ) -> None:
        """Change how stale cells are valued or what the agent can see,
        mid-run. Its beliefs are kept."""
        if stale_weight is not None:
            self.stale_weight = stale_weight
        if stale_time is not None:
            self.stale_time = stale_time
        if vision is not None:
            self.vision = vision
        self._gain_tracker = (
            GainTracker(self.size, self.vision, self.stale_weight, self.stale_time)
            if self.vision.fov_degrees > 0
            else None
        )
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


def plan_path(
    env: Environment,
    start: Pose,
    power: PowerConfig,
    size: int = AGENT_SIZE,
    blocking: frozenset[Cell] | None = None,
) -> tuple[list[Move], list[Pose]] | None:
    """The cheapest path in power over ``(x, y, heading)`` to any pose
    touching a goal cell. Cells in ``blocking`` (default: walls) can't be
    entered.

    Runs Dijkstra (scipy's ``dijkstra``) with a cost limit, so a nearby goal
    doesn't cost a search of the whole map. The limit starts at the least the
    trip could cost (the Manhattan distance to the nearest goal position
    times the cost of one step forward) and doubles until a goal is within
    it. Everything cheaper than the limit has been searched by then, so the
    goal found is the cheapest. Ties go to the lowest-numbered pose.

    Returns the moves and the pose reached after each one, or ``None`` if no
    goal is reachable.
    """
    free = env.free_positions(size, blocking)
    goals = env.goal_positions(size)
    if not goals.any():
        return None
    if goals[start.y, start.x]:
        return [], []
    free[start.y, start.x] = True  # the agent is standing there
    rows, cols = free.shape
    graph = _pose_graph(free, power)
    source = _pose_index(start, rows, cols)
    is_goal = np.broadcast_to(goals, (4, rows, cols)).ravel()

    longest_link = max(power.action_cost(Move.FORWARD), power.action_cost(Move.TURN_LEFT))
    step = power.action_cost(Move.FORWARD)
    # With every cost 0, every reachable pose costs 0: one search covers it.
    limit = (
        max(float(_l1_distance_transform(goals)[start.y, start.x]) * step, longest_link)
        if longest_link > 0
        else np.inf
    )
    while True:
        cost, previous = dijkstra(graph, indices=source, return_predecessors=True, limit=limit)
        goal_cost = np.where(is_goal, cost, np.inf)
        target = int(np.argmin(goal_cost))
        if np.isfinite(goal_cost[target]):
            return _path_to(target, source, previous, rows, cols)
        # If nothing was reached within one link of the limit, nothing
        # beyond it can be reached either: every path to an unreached pose
        # would pass a reached pose that close to the limit.
        reached = np.isfinite(cost)
        if not np.isfinite(limit) or not (cost[reached] >= limit - longest_link).any():
            return None
        limit *= 2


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
    value observable from that position (see :func:`look_gains`). Ties go
    to the pose that is cheaper to reach.

    Returns the moves to reach it (possibly none, if the best spot is where
    the agent stands), or ``None`` if no reachable pose can observe anything.
    """
    free = belief.free_positions(size, frozenset({Cell.WALL, Cell.UNKNOWN}))
    free[start.y, start.x] = True  # the agent is standing there
    rows, cols = free.shape
    graph = _pose_graph(free, power)
    source = _pose_index(start, rows, cols)
    cost, previous = shortest_path(
        graph, method="D", directed=True, indices=source, return_predecessors=True
    )
    cost = cost.reshape(4, rows, cols)
    reachable = np.isfinite(cost)
    score = np.zeros(cost.shape)
    score[reachable] = np.broadcast_to(gain, cost.shape)[reachable] / (
        cost[reachable] + cost_offset
    )
    best = score.max()
    if best <= 0:
        return None
    # Among the best scores, the cheapest pose to reach.
    ties = np.flatnonzero(score.ravel() == best)
    target = int(ties[np.argmin(cost.ravel()[ties])])
    return _path_to(target, source, previous, rows, cols)


def _pose_index(pose: Pose, rows: int, cols: int) -> int:
    return (int(pose.heading) * rows + pose.y) * cols + pose.x


def _pose_graph(free: np.ndarray, power: PowerConfig) -> csr_array:
    """Directed graph over poses ``(heading, y, x)`` (numbered as in
    :func:`_pose_index`): turning left or right in place and moving forward
    one cell, each weighted by the power it costs. Links into or out of a
    position that isn't ``free`` cost infinity, which the search treats as
    impassable.

    Which pose links to which depends only on the grid's size, so that
    structure is built once (see :func:`_pose_lattice`) and only the link
    costs are recomputed here, from whatever is free now.
    """
    rows, cols = free.shape
    turn = power.action_cost(Move.TURN_LEFT)
    move = power.action_cost(Move.FORWARD)
    indices, indptr, cost, from_cell, to_cell = _pose_lattice(rows, cols, turn, move)
    open_cells = free.ravel()
    data = np.where(open_cells[from_cell] & open_cells[to_cell], cost, np.inf)
    n = 4 * rows * cols
    # Zero-cost links (if every cost is set to 0) still count as links:
    # sparse graphs treat stored zeros as edges.
    return csr_array((data, indices, indptr), shape=(n, n))


@lru_cache(maxsize=8)
def _pose_lattice(
    rows: int, cols: int, turn: float, move: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every link between poses on a ``rows`` x ``cols`` grid as if nothing
    were blocked, in compressed sparse row form: ``(indices, indptr, cost)``,
    plus the position (``y * cols + x``) each link leaves and enters. The
    arrays are shared between calls, so they're made read-only."""
    ys, xs = np.divmod(np.arange(rows * cols), cols)
    sources, targets, weights = [], [], []
    for heading in Heading:
        here = (int(heading) * rows + ys) * cols + xs
        for turned in (heading.left(), heading.right()):
            sources.append(here)
            targets.append((int(turned) * rows + ys) * cols + xs)
            weights.append(np.full(len(here), turn))
        dx, dy = heading.delta
        nx, ny = xs + dx, ys + dy
        ok = (nx >= 0) & (nx < cols) & (ny >= 0) & (ny < rows)
        sources.append(here[ok])
        targets.append((int(heading) * rows + ny[ok]) * cols + nx[ok])
        weights.append(np.full(int(ok.sum()), move))
    n = 4 * rows * cols
    graph = csr_array(
        (np.concatenate(weights), (np.concatenate(sources), np.concatenate(targets))),
        shape=(n, n),
    )
    graph.sort_indices()
    from_cell = np.repeat(np.arange(n), np.diff(graph.indptr)) % (rows * cols)
    to_cell = graph.indices % (rows * cols)
    arrays = (graph.indices, graph.indptr, graph.data, from_cell, to_cell)
    for array in arrays:
        array.setflags(write=False)
    return arrays


def _path_to(
    target: int, source: int, previous: np.ndarray, rows: int, cols: int
) -> tuple[list[Move], list[Pose]]:
    """The moves from ``source`` to ``target`` along the shortest-path tree,
    and the pose reached after each one."""
    chain = [target]
    while chain[-1] != source:
        chain.append(int(previous[chain[-1]]))
    chain.reverse()

    def pose(index: int) -> Pose:
        heading, rest = divmod(index, rows * cols)
        y, x = divmod(rest, cols)
        return Pose(x, y, Heading(heading))

    poses = [pose(i) for i in chain]
    moves = []
    for before, after in zip(poses, poses[1:]):
        if after.heading == before.heading:
            moves.append(Move.FORWARD)
        elif after.heading == before.heading.left():
            moves.append(Move.TURN_LEFT)
        else:
            moves.append(Move.TURN_RIGHT)
    return moves, poses[1:]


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
