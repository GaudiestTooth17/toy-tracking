"""Walls and goals that move.

A :class:`MovingBody` is a rigid group of cells with a constant speed. Each
tick it moves one cell at a time, first along x and then along y, so a fast
body can't jump through a thin wall. When the next cell is blocked, the
velocity along that axis reverses: it bounces. The true grid is the only
record of where things are, so a move rewrites the cells it leaves and
enters, and sensing, collisions and the viewer need nothing special.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .environment import Cell, Environment, connected_components

if TYPE_CHECKING:
    from .agent import Agent

# Cells a moving body bounces off (besides the map edge and its own cells).
_SOLID = (Cell.WALL, Cell.GOAL)


@dataclass(eq=False)
class MovingBody:
    """A group of cells of one kind (a wall or the goal) moving together.

    ``cells`` holds the ``(y, x)`` of every cell the body covers now.
    ``vx`` and ``vy`` are in cells per tick, and ``fx`` and ``fy`` hold the
    part of a cell travelled but not yet moved.
    """

    cells: np.ndarray
    vx: float
    vy: float
    kind: Cell
    # Whether agents' bodies block it. Moving walls bounce off agents; the
    # goal doesn't, because the goal touching an agent means it was reached.
    bounce_off_agents: bool
    fx: float = 0.0
    fy: float = 0.0
    _members: set[tuple[int, int]] = field(default_factory=set, repr=False)
    # The cells it covered when it started moving, and its direction in
    # radians (kept so a body slowed to 0 can speed up the same way).
    origin: np.ndarray = field(default=None, repr=False)
    direction: float = 0.0

    def __post_init__(self):
        self.cells = np.asarray(self.cells, dtype=np.int64).reshape(-1, 2)
        self._members = set(map(tuple, self.cells.tolist()))
        if self.origin is None:
            self.origin = self.cells.copy()
        if self.vx or self.vy:
            self.direction = math.atan2(self.vy, self.vx)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def set_speed(self, speed: float) -> None:
        """Change speed, keeping the current direction of travel."""
        if self.vx or self.vy:
            self.direction = math.atan2(self.vy, self.vx)
        self.vx, self.vy = speed * math.cos(self.direction), speed * math.sin(self.direction)

    @property
    def alive(self) -> bool:
        return len(self.cells) > 0

    def move(self, env: Environment, agents: Iterable[Agent]) -> None:
        """Advance one tick, bouncing off whatever is in the way."""
        self._sync(env)
        if not self.alive:
            return
        agents = list(agents) if self.bounce_off_agents else []
        self.vx, self.fx = self._advance(env, agents, self.vx, self.fx, 1, 0)
        self.vy, self.fy = self._advance(env, agents, self.vy, self.fy, 0, 1)

    def _advance(self, env, agents, v, f, ux, uy) -> tuple[float, float]:
        f += v
        step = 1 if f > 0 else -1
        while abs(f) >= 1:
            if not self._step(env, agents, step * ux, step * uy):
                return -v, 0.0
            f -= step
        return v, f

    def _step(self, env: Environment, agents: list[Agent], dx: int, dy: int) -> bool:
        moved = self.cells + np.array([dy, dx])
        entering = [tuple(c) for c in moved.tolist() if tuple(c) not in self._members]
        h, w = env.grid.shape
        for y, x in entering:
            if not (0 <= y < h and 0 <= x < w) or env.grid[y, x] in _SOLID:
                return False
            for a in agents:
                if a.pose.x <= x < a.pose.x + a.size and a.pose.y <= y < a.pose.y + a.size:
                    return False
        moved_members = set(map(tuple, moved.tolist()))
        leaving = [c for c in self._members if c not in moved_members]
        if leaving:
            ys, xs = np.array(leaving).T
            env.set_cells(xs, ys, np.full(len(leaving), Cell.EMPTY, dtype=env.grid.dtype))
        ys, xs = np.array(entering).T
        env.set_cells(xs, ys, np.full(len(entering), self.kind, dtype=env.grid.dtype))
        self.cells, self._members = moved, moved_members
        return True

    def _sync(self, env: Environment) -> None:
        """Forget cells that are no longer this body's kind, such as wall cells
        erased in the viewer. What's left keeps moving as one piece."""
        ys, xs = self.cells[:, 0], self.cells[:, 1]
        keep = env.grid[ys, xs] == self.kind
        if not keep.all():
            self.cells = self.cells[keep]
            self._members = set(map(tuple, self.cells.tolist()))


def random_velocity(rng: np.random.Generator, speed: float) -> tuple[float, float]:
    """A velocity of ``speed`` cells per tick in a uniformly random direction."""
    angle = rng.uniform(0, 2 * math.pi)
    return speed * math.cos(angle), speed * math.sin(angle)


def moving_walls(
    env: Environment,
    rng: np.random.Generator,
    fraction: float,
    speed: float,
    exclude: np.ndarray | None = None,
) -> tuple[list[MovingBody], str]:
    """Pick walls to move and give each a random direction.

    A wall is a group of wall cells joined through 4-neighbours. Walls that
    touch the edge of the map (its boundary) never move. The others are
    taken in random order, each one chosen if the cells chosen so far plus
    its own stay within ``fraction`` of all the cells of walls that could
    move. Walls containing any cell marked in ``exclude`` (such as walls
    painted in the viewer) never move either. Returns the bodies and a
    description for the change log.
    """
    h, w = env.grid.shape
    candidates = [
        g
        for g in connected_components(env.grid == Cell.WALL)
        if not ((g[:, 0] == 0) | (g[:, 0] == h - 1) | (g[:, 1] == 0) | (g[:, 1] == w - 1)).any()
        and (exclude is None or not exclude[g[:, 0], g[:, 1]].any())
    ]
    available = sum(len(g) for g in candidates)
    target = fraction * available
    chosen, total = [], 0
    for i in rng.permutation(len(candidates)):
        if total + len(candidates[i]) <= target + 1e-9:
            chosen.append(candidates[i])
            total += len(candidates[i])
    bodies = [
        MovingBody(g, *random_velocity(rng, speed), Cell.WALL, bounce_off_agents=True)
        for g in chosen
    ]
    return bodies, (
        f"{len(bodies)} walls moving at {speed:g} cells/tick "
        f"({total} of {available} cells of walls not on the boundary)"
    )


def moving_goal(
    env: Environment, rng: np.random.Generator, speed: float
) -> tuple[MovingBody | None, str]:
    """All goal cells as one body moving at ``speed`` in a random direction."""
    cells = np.argwhere(env.grid == Cell.GOAL)
    if len(cells) == 0:
        return None, "no goal to move"
    vx, vy = random_velocity(rng, speed)
    heading = math.degrees(math.atan2(vy, vx)) % 360
    body = MovingBody(cells, vx, vy, Cell.GOAL, bounce_off_agents=False)
    return body, f"goal moving at {speed:g} cells/tick, heading {heading:.0f}° (0° = east, 90° = south)"
