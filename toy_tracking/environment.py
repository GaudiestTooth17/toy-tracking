"""Grid world environment.

Each pixel of a source BMP is one grid cell:

* white  -> empty
* black  -> wall
* green  -> goal
* blue   -> agent spawn (each spawn must be a solid 4x4 square)

Coordinates are ``(x, y)`` with the origin in the top-left corner and ``y``
growing downwards, matching image coordinates. Internally the grid is a
``numpy`` array indexed ``grid[y, x]``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from .agent import Agent
    from .simulation import Simulation

AGENT_SIZE = 4


class Cell(IntEnum):
    EMPTY = 0
    WALL = 1
    GOAL = 2
    # Only appears in an agent's belief: a cell it has never observed.
    UNKNOWN = 3
    # Future cell types (e.g. TRAP) slot in here; add a colour to PALETTE and
    # decide whether they block movement in Environment.BLOCKING.


PALETTE: dict[Cell, tuple[int, int, int]] = {
    Cell.EMPTY: (255, 255, 255),
    Cell.WALL: (0, 0, 0),
    Cell.GOAL: (0, 255, 0),
    Cell.UNKNOWN: (48, 16, 72),
}
# Cell types that may appear in a map file.
MAP_CELLS = (Cell.EMPTY, Cell.WALL, Cell.GOAL)
SPAWN_COLOR = (0, 0, 255)

# Max squared RGB distance for a pixel to count as a palette colour. Allows
# for slightly-off colours from image editors while rejecting anything else.
_COLOR_TOLERANCE_SQ = 60**2


@dataclass(frozen=True)
class Spawn:
    x: int
    y: int


class Entity:
    """Base class for future non-cell objects (traps, interactables, ...).

    Entities occupy a rectangle and receive hooks from the simulation. Nothing
    in the starter project subclasses this yet.
    """

    def __init__(self, x: int, y: int, width: int = 1, height: int = 1):
        self.x, self.y, self.width, self.height = x, y, width, height

    def overlaps(self, x: int, y: int, width: int, height: int) -> bool:
        return (
            self.x < x + width
            and x < self.x + self.width
            and self.y < y + height
            and y < self.y + self.height
        )

    def blocks(self, agent: Agent) -> bool:
        """Whether this entity prevents ``agent`` from entering its area."""
        return False

    def on_tick(self, sim: Simulation) -> None:
        pass

    def on_agent_enter(self, agent: Agent, sim: Simulation) -> None:
        pass


class Environment:
    """A mutable grid world. Modify it with the ``set``/``fill_rect`` helpers
    so that ``version`` is bumped and views know to redraw."""

    BLOCKING = frozenset({Cell.WALL})

    def __init__(self, grid: np.ndarray, spawns: list[Spawn] | None = None):
        self.grid = np.asarray(grid, dtype=np.uint8).copy()
        self.spawns: list[Spawn] = list(spawns or [])
        self.entities: list[Entity] = []
        self.version = 0

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_bmp(cls, path: str | Path) -> Environment:
        with Image.open(path) as img:
            return cls.from_image(img)

    @classmethod
    def from_image(cls, img: Image.Image) -> Environment:
        rgb = np.asarray(img.convert("RGB"), dtype=np.int32)
        h, w, _ = rgb.shape
        colors = [*((c, PALETTE[c]) for c in MAP_CELLS), (None, SPAWN_COLOR)]
        dists = np.stack(
            [((rgb - np.array(c)) ** 2).sum(axis=2) for _, c in colors], axis=0
        )
        nearest = dists.argmin(axis=0)
        if (dists.min(axis=0) > _COLOR_TOLERANCE_SQ).any():
            ys, xs = np.nonzero(dists.min(axis=0) > _COLOR_TOLERANCE_SQ)
            raise ValueError(
                f"Unrecognised colour {tuple(rgb[ys[0], xs[0]])} at "
                f"({xs[0]}, {ys[0]}); expected white, black, green or blue"
            )

        grid = np.zeros((h, w), dtype=np.uint8)
        for i, (cell, _) in enumerate(colors[:-1]):
            grid[nearest == i] = cell
        spawn_mask = nearest == len(colors) - 1
        return cls(grid, _find_spawns(spawn_mask))

    def copy(self) -> Environment:
        env = Environment(self.grid, self.spawns)
        env.entities = list(self.entities)
        return env

    # --------------------------------------------------------------- inspection
    @property
    def width(self) -> int:
        return self.grid.shape[1]

    @property
    def height(self) -> int:
        return self.grid.shape[0]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def get(self, x: int, y: int) -> Cell:
        return Cell(self.grid[y, x])

    def region(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        """The cells of a rectangle, clipped to the grid (empty if it's
        wholly off the grid)."""
        return self.grid[window(self.grid.shape, x, y, width, height)]

    def footprint_free(self, x: int, y: int, size: int = AGENT_SIZE) -> bool:
        if x < 0 or y < 0 or x + size > self.width or y + size > self.height:
            return False
        if np.isin(self.region(x, y, size, size), list(self.BLOCKING)).any():
            return False
        return True

    def overlaps_goal(self, x: int, y: int, size: int = AGENT_SIZE) -> bool:
        return bool((self.region(x, y, size, size) == Cell.GOAL).any())

    def free_positions(
        self, size: int = AGENT_SIZE, blocking: frozenset[Cell] | None = None
    ) -> np.ndarray:
        """Boolean ``[y, x]`` mask of top-left positions where a ``size`` x
        ``size`` body fits without touching a blocking cell. ``blocking``
        defaults to :attr:`BLOCKING`."""
        blocking = self.BLOCKING if blocking is None else blocking
        return _window_count(np.isin(self.grid, list(blocking)), size) == 0

    def known_fraction(self) -> float:
        """Fraction of cells that are not UNKNOWN."""
        return float((self.grid != Cell.UNKNOWN).mean())

    def goal_positions(self, size: int = AGENT_SIZE) -> np.ndarray:
        """Boolean ``[y, x]`` mask of top-left positions where a ``size`` x
        ``size`` body overlaps at least one goal cell."""
        return _window_count(self.grid == Cell.GOAL, size) > 0

    def goal_cells(self) -> np.ndarray:
        """``(N, 2)`` array of goal cell ``(x, y)`` coordinates."""
        ys, xs = np.nonzero(self.grid == Cell.GOAL)
        return np.stack([xs, ys], axis=1)

    def diff(self, other: Environment) -> np.ndarray:
        """``(N, 2)`` array of ``(x, y)`` cells that differ from ``other``."""
        ys, xs = np.nonzero(self.grid != other.grid)
        return np.stack([xs, ys], axis=1)

    def entities_overlapping(self, x: int, y: int, width: int, height: int):
        return [e for e in self.entities if e.overlaps(x, y, width, height)]

    # -------------------------------------------------------------- modification
    def set(self, x: int, y: int, cell: Cell) -> None:
        self.grid[y, x] = cell
        self.version += 1

    def fill_rect(self, x: int, y: int, width: int, height: int, cell: Cell) -> None:
        self.region(x, y, width, height)[:] = cell
        self.version += 1

    def set_cells(self, xs: np.ndarray, ys: np.ndarray, values: np.ndarray) -> None:
        self.grid[ys, xs] = values
        self.version += 1

    def copy_region_from(
        self, other: Environment, x: int, y: int, width: int, height: int
    ) -> None:
        self.region(x, y, width, height)[:] = other.region(x, y, width, height)
        self.version += 1

    def add_wall(self, x: int, y: int, width: int = 1, height: int = 1) -> None:
        self.fill_rect(x, y, width, height, Cell.WALL)

    def clear(self, x: int, y: int, width: int = 1, height: int = 1) -> None:
        self.fill_rect(x, y, width, height, Cell.EMPTY)

    def add_entity(self, entity: Entity) -> None:
        self.entities.append(entity)
        self.version += 1

    # ----------------------------------------------------------------- export
    def to_image(self, include_spawns: bool = True) -> Image.Image:
        rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for cell, color in PALETTE.items():
            rgb[self.grid == cell] = color
        if include_spawns:
            for s in self.spawns:
                rgb[s.y : s.y + AGENT_SIZE, s.x : s.x + AGENT_SIZE] = SPAWN_COLOR
        return Image.fromarray(rgb)

    def save_bmp(self, path: str | Path) -> None:
        self.to_image().save(path, format="BMP")


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Groups of ``True`` cells joined through 4-neighbours (cells touching
    only at a corner are separate). Each group is an ``(n, 2)`` array of
    ``(y, x)``, in the order found scanning row by row."""
    h, w = mask.shape
    seen = np.zeros(mask.shape, bool)
    groups = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        stack, cells = [(int(y), int(x))], []
        while stack:
            cy, cx = stack.pop()
            cells.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        groups.append(np.array(sorted(cells)))
    return groups


def window(shape: tuple[int, ...], x: int, y: int, width: int, height: int) -> tuple[slice, slice]:
    """Index of a rectangle into an array of ``shape`` (rows, columns),
    clipped to it. Unlike plain slicing, a rectangle partly or wholly past
    the top or left edge doesn't wrap around to the other side."""
    rows, cols = shape[0], shape[1]
    y0, x0 = min(max(y, 0), rows), min(max(x, 0), cols)
    return slice(y0, max(y0, min(y + height, rows))), slice(x0, max(x0, min(x + width, cols)))


def _window_count(mask: np.ndarray, size: int) -> np.ndarray:
    """Number of true cells in every ``size`` x ``size`` window of ``mask``,
    indexed by the window's top-left corner."""
    integral = np.pad(mask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = mask.shape[0] - size + 1, mask.shape[1] - size + 1
    if h <= 0 or w <= 0:
        return np.zeros((max(h, 0), max(w, 0)), dtype=np.int32)
    return (
        integral[size:, size:]
        - integral[:h, size:]
        - integral[size:, :w]
        + integral[:h, :w]
    )


def _find_spawns(mask: np.ndarray) -> list[Spawn]:
    """Group spawn pixels into 4-connected components, each of which must be
    exactly a solid AGENT_SIZE x AGENT_SIZE square."""
    seen = np.zeros_like(mask, dtype=bool)
    spawns = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        component = []
        queue = deque([(y0, x0)])
        seen[y0, x0] = True
        while queue:
            y, x = queue.popleft()
            component.append((y, x))
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if (
                    0 <= ny < mask.shape[0]
                    and 0 <= nx < mask.shape[1]
                    and mask[ny, nx]
                    and not seen[ny, nx]
                ):
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        ys = [p[0] for p in component]
        xs = [p[1] for p in component]
        top, left = min(ys), min(xs)
        if (
            len(component) != AGENT_SIZE * AGENT_SIZE
            or max(ys) - top + 1 != AGENT_SIZE
            or max(xs) - left + 1 != AGENT_SIZE
        ):
            raise ValueError(
                f"Spawn at ({left}, {top}) must be a solid {AGENT_SIZE}x{AGENT_SIZE} "
                f"square of blue pixels (found {len(component)} pixels)"
            )
        spawns.append(Spawn(int(left), int(top)))
    return spawns
