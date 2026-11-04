"""What an agent can perceive of the true environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .agent import Heading, Pose
from .environment import Cell, Environment


@dataclass(frozen=True)
class Observation:
    """Cells an agent perceived this tick and their true contents."""

    xs: np.ndarray
    ys: np.ndarray
    values: np.ndarray

    @classmethod
    def from_cells(cls, env: Environment, cells: list[tuple[int, int]]) -> Observation:
        xs = np.array([c[0] for c in cells], dtype=np.intp)
        ys = np.array([c[1] for c in cells], dtype=np.intp)
        return cls(xs, ys, env.grid[ys, xs].copy())

    def __len__(self) -> int:
        return len(self.xs)


def look(env: Environment, pose: Pose, direction: Heading, size: int) -> Observation:
    """Everything in a straight line from the body's edge in ``direction``.

    The body casts one ray per row/column it spans (``size`` rays). Each ray
    continues until it leaves the grid or hits a wall; the wall itself is seen
    but nothing behind it.
    """
    dx, dy = direction.delta
    if direction is Heading.EAST:
        starts = [(pose.x + size, pose.y + i) for i in range(size)]
    elif direction is Heading.WEST:
        starts = [(pose.x - 1, pose.y + i) for i in range(size)]
    elif direction is Heading.NORTH:
        starts = [(pose.x + i, pose.y - 1) for i in range(size)]
    else:
        starts = [(pose.x + i, pose.y + size) for i in range(size)]

    cells = []
    for x, y in starts:
        while env.in_bounds(x, y):
            cells.append((x, y))
            if env.grid[y, x] == Cell.WALL:
                break
            x, y = x + dx, y + dy
    return Observation.from_cells(env, cells)


def touch(env: Environment, pose: Pose, size: int) -> Observation:
    """The cells directly in front of the body, felt when bumping into them."""
    dx, dy = pose.heading.delta
    if dx:
        x = pose.x + size if dx > 0 else pose.x - 1
        cells = [(x, pose.y + i) for i in range(size)]
    else:
        y = pose.y + size if dy > 0 else pose.y - 1
        cells = [(pose.x + i, y) for i in range(size)]
    return Observation.from_cells(env, [c for c in cells if env.in_bounds(*c)])
