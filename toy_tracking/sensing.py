"""What an agent can perceive of the true environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .agent import Heading, Pose
from .environment import Cell, Environment
from .vision import VisionConfig, perceived_cells, visible_cells


@dataclass(frozen=True)
class Observation:
    """Cells an agent perceived this tick and what it perceived there.

    ``read`` marks the cells the sensor actually read. The others (only
    after a wall was misread as empty) are believed empty without being
    looked at, so they don't count as readings. None means every cell was
    read.
    """

    xs: np.ndarray
    ys: np.ndarray
    values: np.ndarray
    read: np.ndarray | None = None

    @property
    def read_mask(self) -> np.ndarray:
        """``read`` as a mask over the cells, all True if not given."""
        return np.ones(len(self.xs), bool) if self.read is None else self.read

    @classmethod
    def from_cells(cls, env: Environment, cells: list[tuple[int, int]], edge: bool = False) -> Observation:
        """The true contents of ``cells``. With ``edge``, cells off the map
        may be included, and read as walls."""
        xs = np.array([c[0] for c in cells], dtype=np.intp)
        ys = np.array([c[1] for c in cells], dtype=np.intp)
        if not edge:
            return cls(xs, ys, env.grid[ys, xs].copy())
        inside = (xs >= 0) & (ys >= 0) & (xs < env.width) & (ys < env.height)
        values = np.full(len(xs), Cell.WALL, dtype=env.grid.dtype)
        values[inside] = env.grid[ys[inside], xs[inside]]
        return cls(xs, ys, values)

    def on_map(self, width: int, height: int) -> np.ndarray:
        """A mask over the cells: whether each is on a ``width`` x ``height``
        map (cells off it stand for the map's edge, seen as a wall)."""
        return (self.xs >= 0) & (self.ys >= 0) & (self.xs < width) & (self.ys < height)

    def __len__(self) -> int:
        return len(self.xs)


def look(
    env: Environment,
    pose: Pose,
    direction: Heading,
    size: int,
    vision: VisionConfig | None = None,
    rng: np.random.Generator | None = None,
    times_read: np.ndarray | None = None,
    edge: bool = False,
) -> Observation:
    """What the body sees looking out of its side facing ``direction``.

    One ray leaves each cell along that side and the rays fan out by
    ``vision.fov_degrees`` (default 0: straight ahead, one ray per row or
    column of the body). Each ray continues until it leaves the grid, hits a
    wall (which is seen, but nothing behind it) or has crossed
    ``vision.max_range`` cells. If ``vision.sensor_malf_prob`` is above 0,
    cells can be misread, using ``rng`` (a new generator if not given): a
    cell read for the ``k``-th time (``times_read[y, x]`` is how many times
    before) is misread with probability ``sensor_malf_prob ** k``. See
    :mod:`toy_tracking.vision`.

    With ``edge``, the edge of the map is seen as a wall: a ray reaching it
    within range reports the first cell past it, off the map, as a wall.
    """
    vision = vision or VisionConfig()
    if vision.sensor_malf_prob == 0:
        cells = visible_cells(env.grid, pose.x, pose.y, int(direction), size, vision, edge)
        return Observation.from_cells(env, cells, edge)
    rng = rng if rng is not None else np.random.default_rng()
    read = perceived_cells(
        env.grid, pose.x, pose.y, int(direction), size, vision, rng, times_read, edge
    )
    return Observation(
        np.array([c[0] for c in read], dtype=np.intp),
        np.array([c[1] for c in read], dtype=np.intp),
        np.array([c[2] for c in read], dtype=env.grid.dtype),
        np.array([c[3] for c in read], dtype=bool),
    )


def touch(env: Environment, pose: Pose, size: int, edge: bool = False) -> Observation:
    """The cells directly in front of the body, felt when bumping into them.
    With ``edge``, cells past the edge of the map are included, felt as
    walls."""
    dx, dy = pose.heading.delta
    if dx:
        x = pose.x + size if dx > 0 else pose.x - 1
        cells = [(x, pose.y + i) for i in range(size)]
    else:
        y = pose.y + size if dy > 0 else pose.y - 1
        cells = [(pose.x + i, y) for i in range(size)]
    if edge:
        return Observation.from_cells(env, cells, edge=True)
    return Observation.from_cells(env, [c for c in cells if env.in_bounds(*c)])
