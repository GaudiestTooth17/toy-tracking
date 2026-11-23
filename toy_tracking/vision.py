"""What a body can see: the field of view shared by sensing and planning.

A body looks out of one of its four sides. One ray starts at each cell along
that side (one per row or column of the body) and rays fan out up to
``fov_degrees / 2`` either side of straight ahead. A ray moves from cell to
cell sideways or forwards, never diagonally, so two walls that touch only at
their corners block it. It stops at the first wall, which it sees, or after
``max_range`` cells: range counts the cells a ray passes through, starting
with the first cell outside the body. ``fov_degrees=0`` gives today's straight
beam, as wide as the body.

The sensor can malfunction, misreading empty space as a wall and a wall or
goal as empty space. With ``sensor_malf_prob`` ``p``, a cell the sensor is
reading for the ``k``-th time is misread with probability ``p ** k``, so the
more often a body has looked at a cell, the more reliable its reading. A
cell misread as a wall blocks the ray like a real wall. A real wall misread
as empty lets the ray carry on, and every cell behind it on that ray reads
as empty. Those cells aren't really looked at, so they don't count as
readings of them.

The rays are worked out once per body size, field of view and range, as a
prefix tree of cells (rays that start the same way share nodes), and reused
by :func:`visible_cells`, :func:`look_gains` and :class:`GainTracker`.
Directions are numbered like :class:`~toy_tracking.agent.Heading`: north 0,
east 1, south 2, west 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .environment import Cell

NORTH, EAST, SOUTH, WEST = range(4)

# Angle between neighbouring rays, as a fraction of a cell at the end of the
# range. At 1, every cell that a fan ten times denser reaches is still on some
# ray; denser fans only add more lines past obstacles, at a much higher cost.
_RAY_SPACING = 1.0

# Elements per array in a vectorised visibility pass, to bound memory.
_CHUNK_ELEMENTS = 2_000_000

# Gains this close to zero are rounding error (the smallest real value of a
# seen cell is stale_weight * (1 - exp(-1 / stale_time))).
_ZERO = 1e-9


@dataclass(frozen=True)
class VisionConfig:
    """How far and how wide an agent sees.

    ``fov_degrees`` is the full angle of the fan, from 0 (straight rays) to
    180 (everything in front). ``max_range`` is how many cells a ray passes
    through before it stops, or ``None`` for no limit. A fan needs a range:
    the number of distinct lines of sight, and so the cost of planning where
    to look, grows with the square of the range.
    """

    fov_degrees: float = 0.0
    max_range: int | None = None
    # Chance that each cell in a look is misread (see the module docstring).
    sensor_malf_prob: float = 0.0

    def __post_init__(self):
        if not 0 <= self.fov_degrees <= 180:
            raise ValueError(f"fov_degrees must be between 0 and 180, not {self.fov_degrees}")
        if self.max_range is not None and self.max_range < 1:
            raise ValueError(f"max_range must be at least 1 or None, not {self.max_range}")
        if not 0 <= self.sensor_malf_prob <= 1:
            raise ValueError(
                f"sensor_malf_prob must be between 0 and 1, not {self.sensor_malf_prob}"
            )
        if self.fov_degrees > 0 and self.max_range is None:
            raise ValueError(
                "A field of view wider than 0 degrees needs a max_range (--view-distance): "
                "without one the agent would consider every line of sight across the map"
            )


def ray_length(vision: VisionConfig, width: int, height: int) -> int:
    """How many cells a ray needs on a ``width`` x ``height`` grid: the range,
    or, without one, the most cells a ray can cross on the grid."""
    longest = max(width, height) if vision.fov_degrees == 0 else width + height
    if vision.max_range is None:
        return longest
    return min(vision.max_range, longest)


# ---------------------------------------------------------------- stencils


@dataclass(frozen=True, eq=False)
class Stencil:
    """The rays a body casts when looking in one direction, as a prefix tree.

    Nodes are cells relative to the body's top-left corner. A cell can appear
    in several nodes (reached by different rays). ``nodes`` lists them in
    depth-first order, so a node's subtree is ``range(i + 1, end)``, for
    walking one pose. The arrays list them grouped by cell instead, for
    walking many poses at once.
    """

    # (dx, dy, end) per node in depth-first order, as Python ints.
    nodes: tuple[tuple[int, int, int], ...]
    # Per node, grouped by cell: offset, and the first node of each cell.
    dx: np.ndarray
    dy: np.ndarray
    cell_starts: np.ndarray
    roots: np.ndarray
    # (nodes, their parents) for each depth from 1, for walking a level at a time.
    levels: tuple[tuple[np.ndarray, np.ndarray], ...]
    # The distinct cells, in the same order as the groups.
    cell_dx: np.ndarray
    cell_dy: np.ndarray

    @property
    def margin(self) -> int:
        """How far outside the body the stencil reaches."""
        return int(max(np.abs(self.dx).max(), np.abs(self.dy).max()))


@lru_cache(maxsize=16)
def stencils(size: int, fov_degrees: float, length: int) -> tuple[Stencil, ...]:
    """The stencil for each direction (indexed north, east, south, west)."""
    rays = _east_rays(size, fov_degrees, length)
    out = []
    for direction in (NORTH, EAST, SOUTH, WEST):
        turned = [[_rotate(x, y, size, direction) for x, y in ray] for ray in rays]
        # Order rays by where they start, so straight beams list cells in the
        # same order as walking each row or column of the body in turn.
        turned.sort(key=lambda ray: ray[0])
        out.append(_build_stencil(turned))
    return tuple(out)


def _east_rays(size: int, fov_degrees: float, length: int) -> list[list[tuple[int, int]]]:
    half = math.radians(fov_degrees) / 2
    if half == 0:
        angles = [0.0]
    else:
        n = math.ceil(2 * half * length / _RAY_SPACING) + 1
        angles = [-half + 2 * half * k / (n - 1) for k in range(n)]
    return [_trace(size, row, angle, length) for row in range(size) for angle in angles]


def _trace(size: int, row: int, angle: float, length: int) -> list[tuple[int, int]]:
    """Cells crossed by a ray leaving the east side of a body at the middle
    of ``row``, at ``angle`` radians from east (positive is south)."""
    cos, sin = math.cos(angle), abs(math.sin(angle))
    step_y = 1 if angle > 0 else -1
    # Ray parameter at the next vertical / horizontal cell boundary.
    dt_x = 1 / cos if cos > 1e-12 else math.inf
    dt_y = 1 / sin if sin > 1e-12 else math.inf
    t_x, t_y = dt_x, dt_y / 2
    x, y = size, row
    cells = [(x, y)]
    while len(cells) < length:
        # On an exact corner, step forwards first: rays never move diagonally.
        if t_x <= t_y:
            x, t_x = x + 1, t_x + dt_x
        else:
            y, t_y = y + step_y, t_y + dt_y
        cells.append((x, y))
    return cells


def _rotate(x: int, y: int, size: int, direction: int) -> tuple[int, int]:
    """Turn an east-facing offset to face ``direction``, about the body's centre."""
    # Twice the cell centre's offset from the body centre, so it's an integer.
    u, v = 2 * x + 1 - size, 2 * y + 1 - size
    u, v = {EAST: (u, v), SOUTH: (-v, u), WEST: (-u, -v), NORTH: (v, -u)}[direction]
    return (u + size - 1) // 2, (v + size - 1) // 2


def _build_stencil(rays: list[list[tuple[int, int]]]) -> Stencil:
    # Prefix tree: node 0 is a virtual root above the rays' first cells.
    children: list[list[int]] = [[]]
    cells: list[tuple[int, int]] = [(0, 0)]
    lookup: dict[tuple[int, tuple[int, int]], int] = {}
    for ray in rays:
        node = 0
        for cell in ray:
            child = lookup.get((node, cell))
            if child is None:
                child = lookup[(node, cell)] = len(cells)
                cells.append(cell)
                children.append([])
                children[node].append(child)
            node = child

    # Depth-first order, recording each node's parent and depth.
    order, parent, depth = [], [], []
    stack = [(child, -1, 0) for child in reversed(children[0])]
    while stack:
        node, up, d = stack.pop()
        index = len(order)
        order.append(node)
        parent.append(up)
        depth.append(d)
        stack.extend((child, index, d + 1) for child in reversed(children[node]))
    subtree = [1] * len(order)
    for i in range(len(order) - 1, -1, -1):
        if parent[i] >= 0:
            subtree[parent[i]] += subtree[i]

    dx = np.array([cells[n][0] for n in order], dtype=np.int64)
    dy = np.array([cells[n][1] for n in order], dtype=np.int64)
    end = np.arange(len(order)) + np.array(subtree)
    nodes = tuple(zip(dx.tolist(), dy.tolist(), end.tolist()))

    # Regroup by cell, so a cell's visibility is an OR over a contiguous run.
    distinct, cell_id = np.unique(np.stack([dx, dy], axis=1), axis=0, return_inverse=True)
    cell_id = cell_id.ravel()
    perm = np.argsort(cell_id, kind="stable")
    new_index = np.empty_like(perm)
    new_index[perm] = np.arange(len(perm))
    parent_arr = np.array(parent)
    parent_new = np.where(parent_arr >= 0, new_index[np.maximum(parent_arr, 0)], -1)[perm]
    depth_arr = np.array(depth)[perm]
    levels = tuple(
        (level, parent_new[level])
        for d in range(1, depth_arr.max() + 1)
        if len(level := np.flatnonzero(depth_arr == d))
    )
    return Stencil(
        nodes=nodes,
        dx=dx[perm],
        dy=dy[perm],
        cell_starts=np.flatnonzero(np.r_[True, np.diff(cell_id[perm]) != 0]),
        roots=np.flatnonzero(depth_arr == 0),
        levels=levels,
        cell_dx=distinct[:, 0],
        cell_dy=distinct[:, 1],
    )


# -------------------------------------------------------------- one pose


def visible_cells(
    grid: np.ndarray,
    x: int,
    y: int,
    direction: int,
    size: int,
    vision: VisionConfig,
    edge: bool = False,
) -> list[tuple[int, int]]:
    """Cells a body with top-left corner ``(x, y)`` sees looking in
    ``direction``, given which cells of ``grid`` are walls. Each cell is listed
    once, walls included.

    With ``edge``, a ray that reaches the edge of the grid within its range
    also lists the first cell past the edge, off the grid: the edge is seen
    like a wall there."""
    h, w = grid.shape
    nodes = stencils(size, vision.fov_degrees, ray_length(vision, w, h))[direction].nodes
    wall = Cell.WALL
    seen: dict[tuple[int, int], None] = {}
    i, n = 0, len(nodes)
    while i < n:
        dx, dy, end = nodes[i]
        cx, cy = x + dx, y + dy
        if not (0 <= cx < w and 0 <= cy < h):
            if edge:
                seen[(cx, cy)] = None
            i = end  # rays only move away from the body, so they don't come back
            continue
        seen[(cx, cy)] = None
        i = end if grid[cy, cx] == wall else i + 1
    return list(seen)


def perceived_cells(
    grid: np.ndarray,
    x: int,
    y: int,
    direction: int,
    size: int,
    vision: VisionConfig,
    rng: np.random.Generator,
    times_read: np.ndarray | None = None,
    edge: bool = False,
) -> list[tuple[int, int, int, bool]]:
    """Like :func:`visible_cells`, but through a sensor that can misread
    cells. Returns ``(x, y, value read, really read)`` for each cell, once
    each: ``really read`` is False for a cell reached only past a missed
    wall, which reads as empty without the sensor looking at it.

    ``times_read[y, x]`` is how many times the sensor has read each cell
    before (none if not given). With ``p = vision.sensor_malf_prob``, a cell
    being read for the ``k``-th time (``k = times_read + 1``) is misread
    with probability ``p ** k``.

    Each cell is read once per look, so every ray crossing it agrees. A ray
    stops at a cell read as a wall. A ray that passes a real wall (read as
    empty) carries on, and the cells it reaches after that read as empty;
    a cell some other ray reaches directly is read normally instead.

    ``edge`` is as for :func:`visible_cells`: the first cell past the edge
    of the grid reads as a wall (never misread, and not counted as a
    reading of any cell), unless the ray had already passed a real wall.
    """
    h, w = grid.shape
    nodes = stencils(size, vision.fov_degrees, ray_length(vision, w, h))[direction].nodes
    p = vision.sensor_malf_prob
    wall, goal, empty = int(Cell.WALL), int(Cell.GOAL), int(Cell.EMPTY)
    readings: dict[tuple[int, int], int] = {}  # cells reached directly
    behind: dict[tuple[int, int], None] = {}  # cells reached only past a real wall
    # Ancestors of the current node as (end of subtree, passed a real wall).
    path: list[tuple[int, bool]] = []
    i, n = 0, len(nodes)
    while i < n:
        while path and i >= path[-1][0]:
            path.pop()
        past_wall = path[-1][1] if path else False
        dx, dy, end = nodes[i]
        cx, cy = x + dx, y + dy
        if not (0 <= cx < w and 0 <= cy < h):
            if edge and not past_wall:
                readings[(cx, cy)] = wall
            i = end
            continue
        cell = (cx, cy)
        if past_wall:
            behind.setdefault(cell, None)
            path.append((end, True))
            i += 1
            continue
        reading = readings.get(cell)
        if reading is None:
            truth = int(grid[cy, cx])
            reading = truth
            k = 1 if times_read is None else int(times_read[cy, cx]) + 1
            if p and rng.random() < p**k:
                reading = wall if truth == empty else empty if truth in (wall, goal) else truth
            readings[cell] = reading
        if reading == wall:
            i = end
        else:
            path.append((end, int(grid[cy, cx]) == wall))
            i += 1
    out = [(cx, cy, v, True) for (cx, cy), v in readings.items()]
    out += [(cx, cy, empty, False) for cell in behind if cell not in readings for cx, cy in [cell]]
    return out


# ------------------------------------------------------------- all poses


def look_gains(
    grid: np.ndarray,
    size: int,
    values: np.ndarray | None = None,
    vision: VisionConfig | None = None,
) -> np.ndarray:
    """``gains[direction, y, x]``: the total value of the cells a body with
    top-left corner ``(x, y)`` would see looking in ``direction``.

    ``values[y, x]`` is the value of seeing each cell (default: 1 for unknown
    cells). Known walls block sight and unknown cells don't, so this is an
    optimistic estimate: an unknown cell may turn out to be a wall.
    """
    vision = vision or VisionConfig()
    h, w = grid.shape
    if values is None:
        values = (grid == Cell.UNKNOWN).astype(np.float64)
    wall = grid == Cell.WALL
    length = ray_length(vision, w, h)
    if vision.fov_degrees == 0:
        return _straight_gains(values, wall, size, length)

    rows, cols = h - size + 1, w - size + 1
    py, px = np.divmod(np.arange(rows * cols), cols)
    grids = _PaddedGrids(wall, stencils(size, vision.fov_degrees, length))
    gains = np.zeros((4, rows, cols))
    for d in range(4):
        gains[d] = grids.visible_sums(d, [values], px, py)[0].reshape(rows, cols)
    return gains


def _straight_gains(values: np.ndarray, wall: np.ndarray, size: int, length: int) -> np.ndarray:
    """:func:`look_gains` for straight rays, using running sums along rows and
    columns instead of walking rays."""
    h, w = values.shape
    east = _ray_sums(values, wall, length)
    west = _ray_sums(values[:, ::-1], wall[:, ::-1], length)[:, ::-1]
    south = _ray_sums(values.T, wall.T, length).T
    north = _ray_sums(values[::-1].T, wall[::-1].T, length).T[::-1]

    rows, cols = h - size + 1, w - size + 1
    gains = np.zeros((4, rows, cols))
    zero_col = np.zeros((h, 1))
    zero_row = np.zeros((1, w))
    east_p = np.hstack([east, zero_col])  # index x + size may equal w
    west_p = np.hstack([zero_col, west])  # index x - 1 may be -1 -> shift by 1
    south_p = np.vstack([south, zero_row])
    north_p = np.vstack([zero_row, north])
    for i in range(size):
        gains[EAST] += east_p[i : i + rows, size : size + cols]
        gains[WEST] += west_p[i : i + rows, 0:cols]
        gains[SOUTH] += south_p[size : size + rows, i : i + cols]
        gains[NORTH] += north_p[0:rows, i : i + cols]
    return gains


def _ray_sums(values: np.ndarray, wall: np.ndarray, length: int) -> np.ndarray:
    """For rays travelling in +x from each cell: the sum of ``values`` from
    that cell up to and including the first wall, over at most ``length``
    cells."""
    h, w = values.shape
    # suffix[y, x] = sum of values in [x, w); two zero columns so that
    # last + 1 is always a valid index.
    suffix = np.zeros((h, w + 2))
    suffix[:, :w] = np.cumsum(values[:, ::-1], axis=1)[:, ::-1]
    # next_wall[y, x] = first index >= x holding a wall (w if none)
    idx = np.where(wall, np.arange(w), w)
    next_wall = np.minimum.accumulate(idx[:, ::-1], axis=1)[:, ::-1]
    last = np.minimum(next_wall, np.arange(w) + length - 1)
    return suffix[:, :w] - np.take_along_axis(suffix, last + 1, axis=1)


class _PaddedGrids:
    """The grid padded on every side by the stencils' reach and flattened,
    so a cell offset from any pose is a single index (padding is off-grid:
    it blocks sight and isn't seen)."""

    def __init__(self, wall: np.ndarray, sts: tuple[Stencil, ...]):
        self.stencils = sts
        self.margin = m = max(st.margin for st in sts)
        self.shape = wall.shape
        self.width = wall.shape[1] + 2 * m
        self.open = np.pad(~wall, m, constant_values=False).ravel()
        self.inside = np.pad(np.ones(wall.shape, bool), m, constant_values=False).ravel()

    def pad(self, field: np.ndarray) -> np.ndarray:
        return np.pad(field, self.margin, constant_values=0).ravel()

    def visible_sums(
        self, direction: int, fields: list[np.ndarray], px: np.ndarray, py: np.ndarray
    ) -> np.ndarray:
        """For each pose ``(px[i], py[i])`` and each field, the sum of the field
        over the distinct cells visible looking in ``direction``. Fields are
        unpadded ``(height, width)`` arrays or already-padded flat ones."""
        st = self.stencils[direction]
        flat_fields = [f if f.ndim == 1 else self.pad(f) for f in fields]
        base = ((py + self.margin) * self.width + (px + self.margin)).astype(np.int32)
        node_index = (st.dy * self.width + st.dx).astype(np.int32)
        cell_index = (st.cell_dy * self.width + st.cell_dx).astype(np.int32)
        out = np.zeros((len(fields), len(px)))
        chunk = max(16, _CHUNK_ELEMENTS // len(node_index))
        for s in range(0, len(px), chunk):
            b = base[s : s + chunk]
            at = node_index[:, None] + b[None, :]
            opened = self.open[at]
            # A node is reached if its parent is reached and open (on the
            # grid and not a wall); a ray's first cell is always reached.
            reach = np.empty(at.shape, bool)
            reach[st.roots] = True
            for nodes, parents in st.levels:
                reach[nodes] = reach[parents] & opened[parents]
            visible = reach & self.inside[at]
            # A cell is visible if any of its nodes is.
            cell_visible = np.logical_or.reduceat(visible, st.cell_starts, axis=0)
            cells = cell_index[:, None] + b[None, :]
            for f, field in enumerate(flat_fields):
                out[f, s : s + chunk] = np.einsum("kp,kp->p", field[cells], cell_visible)
        return out

    def visible_union(
        self, direction: int, px: np.ndarray, py: np.ndarray, field: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(seen, sums)``: a boolean ``(height, width)`` mask of the cells
        any pose ``(px[i], py[i])`` sees looking in ``direction``, and for
        each pose the sum of ``field`` (unpadded) over the cells it sees, as
        :meth:`visible_sums` gives."""
        st = self.stencils[direction]
        base = ((py + self.margin) * self.width + (px + self.margin)).astype(np.int32)
        node_index = (st.dy * self.width + st.dx).astype(np.int32)
        cell_index = (st.cell_dy * self.width + st.cell_dx).astype(np.int32)
        seen = np.zeros(len(self.open), bool)
        flat = self.pad(field)
        sums = np.zeros(len(px))
        chunk = max(16, _CHUNK_ELEMENTS // len(node_index))
        for s in range(0, len(px), chunk):
            b = base[s : s + chunk]
            at = node_index[:, None] + b[None, :]
            opened = self.open[at]
            reach = np.empty(at.shape, bool)
            reach[st.roots] = True
            for nodes, parents in st.levels:
                reach[nodes] = reach[parents] & opened[parents]
            visible = reach & self.inside[at]
            cell_visible = np.logical_or.reduceat(visible, st.cell_starts, axis=0)
            cells = cell_index[:, None] + b[None, :]
            seen[cells[cell_visible]] = True
            sums[s : s + chunk] = np.einsum("kp,kp->p", flat[cells], cell_visible)
        m = self.margin
        return seen.reshape(-1, self.width)[m : m + self.shape[0], m : m + self.shape[1]], sums

    def visible_pairs(
        self, direction: int, px: np.ndarray, py: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Every (pose, cell) pair where pose ``(px[i], py[i])`` sees the cell
        looking in ``direction``: ``(poses, cells)`` int32 arrays, a cell
        given as its flat index ``y * width + x`` in the unpadded grid."""
        st = self.stencils[direction]
        base = ((py + self.margin) * self.width + (px + self.margin)).astype(np.int32)
        node_index = (st.dy * self.width + st.dx).astype(np.int32)
        # Each distinct cell's offset in the unpadded grid.
        w = self.shape[1]
        cell_offset = (st.cell_dy * w + st.cell_dx).astype(np.int32)
        flat_base = (py * w + px).astype(np.int32)
        poses, cells = [], []
        chunk = max(16, _CHUNK_ELEMENTS // len(node_index))
        for s in range(0, len(px), chunk):
            b = base[s : s + chunk]
            at = node_index[:, None] + b[None, :]
            opened = self.open[at]
            reach = np.empty(at.shape, bool)
            reach[st.roots] = True
            for nodes, parents in st.levels:
                reach[nodes] = reach[parents] & opened[parents]
            visible = reach & self.inside[at]
            cell_visible = np.logical_or.reduceat(visible, st.cell_starts, axis=0)
            k, p = np.nonzero(cell_visible)
            poses.append((p + s).astype(np.int32))
            cells.append(cell_offset[k] + flat_base[s + p])
        if not poses:
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        return np.concatenate(poses), np.concatenate(cells)


# ------------------------------------------------------------ incremental


class GainTracker:
    """Look gains for every pose, kept up to date between ticks.

    A cell's value is 1 if it has never been seen, otherwise
    ``w * (1 - exp(-(t - s) / T))`` where ``s`` is when it was last seen,
    ``w`` is ``stale_weight`` and ``T`` is ``stale_time``. That equals
    ``w - w * exp(-t / T) * exp(s / T)``, so a pose's gain is
    ``U + w * S - w * exp(-t / T) * E``, where ``U`` counts the unseen cells it
    can see, ``S`` the seen ones and ``E`` sums ``exp(s / T)`` over them. None
    of the three depends on ``t``, so they only change for poses that can see
    a cell whose last-seen time changed, or whose rays cross a cell that
    became or stopped being a wall. Each update recomputes those poses and
    reuses the rest. This is what keeps wide fields of view affordable.
    """

    # Times are measured from t0 so that exp(s / T) can't overflow; t0 moves
    # forward (and everything is recomputed) once t - t0 exceeds this many T.
    _MAX_SPAN = 20.0

    def __init__(self, size: int, vision: VisionConfig, stale_weight: float, stale_time: float):
        self.size = size
        self.vision = vision
        self.stale_weight = stale_weight
        self.stale_time = stale_time
        self._timed = stale_weight != 0 and stale_time > 0
        self._wall: np.ndarray | None = None
        self._last_seen: np.ndarray | None = None
        self._sums: np.ndarray | None = None  # (U, S, E) x direction x y x x
        self._t0 = 0
        self._cached: tuple[int, np.ndarray] | None = None
        self.recomputed = 0  # poses recomputed so far, for measuring

    def gains(self, grid: np.ndarray, last_seen: np.ndarray, tick: int) -> np.ndarray:
        """The same as ``look_gains(grid, size, values, vision)`` with the
        values described above at time ``tick``."""
        wall = grid == Cell.WALL
        h, w = grid.shape
        rows, cols = h - self.size + 1, w - self.size + 1
        full = (
            self._sums is None
            or self._sums.shape[2:] != (rows, cols)
            or (self._timed and (tick - self._t0) / self.stale_time > self._MAX_SPAN)
        )
        if full:
            self._t0 = tick
            self._sums = np.zeros((3, 4, rows, cols))
            changed = None
        else:
            changed = (wall != self._wall) | (last_seen != self._last_seen)
            if not changed.any() and self._cached is not None and self._cached[0] == tick:
                return self._cached[1]

        sts = stencils(self.size, self.vision.fov_degrees, ray_length(self.vision, w, h))
        affected = [self._affected(changed, st, rows, cols) for st in sts]
        if any(len(px) for px, _ in affected):
            grids = _PaddedGrids(wall, sts)
            seen = last_seen >= 0
            fields = [grids.pad((~seen).astype(np.float64)), grids.pad(seen.astype(np.float64))]
            if self._timed:
                e = np.zeros(last_seen.shape)
                e[seen] = np.exp((last_seen[seen] - self._t0) / self.stale_time)
                fields.append(grids.pad(e))
            for d, (px, py) in enumerate(affected):
                if len(px):
                    self._sums[: len(fields), d, py, px] = grids.visible_sums(d, fields, px, py)
                    self.recomputed += len(px)
        self._wall, self._last_seen = wall, last_seen.copy()

        unseen_sum, seen_sum, e_sum = self._sums
        gains = unseen_sum + self.stale_weight * seen_sum
        if self._timed:
            decay = math.exp(-(tick - self._t0) / self.stale_time)
            gains -= self.stale_weight * decay * e_sum
        gains[gains < _ZERO] = 0.0
        self._cached = (tick, gains)
        return gains

    @staticmethod
    def _affected(
        changed: np.ndarray | None, st: Stencil, rows: int, cols: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Poses whose stencil covers a changed cell (all poses if ``changed``
        is None)."""
        if changed is None:
            py, px = np.divmod(np.arange(rows * cols), cols)
            return px, py
        cy, cx = np.nonzero(changed)
        if len(cy) == 0:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        mask = np.zeros((rows, cols), bool)
        if len(cy) * len(st.cell_dx) <= _CHUNK_ELEMENTS:
            # Few changes: mark pose = cell - offset for every pair.
            py = (cy[:, None] - st.cell_dy[None, :]).ravel()
            px = (cx[:, None] - st.cell_dx[None, :]).ravel()
            ok = (px >= 0) & (px < cols) & (py >= 0) & (py < rows)
            mask[py[ok], px[ok]] = True
        else:
            # Many changes: a pose is affected if the cell at any stencil
            # offset from it changed, so OR the shifted change map per offset.
            m = st.margin
            padded = np.pad(changed, m, constant_values=False)
            for dx, dy in zip(st.cell_dx.tolist(), st.cell_dy.tolist()):
                mask |= padded[m + dy : m + dy + rows, m + dx : m + dx + cols]
        py, px = np.nonzero(mask)
        return px, py
