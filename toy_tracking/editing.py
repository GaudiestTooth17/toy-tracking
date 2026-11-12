"""Interactive wall painting, kept free of any GUI dependency."""

from __future__ import annotations

from collections.abc import Callable

from .environment import Cell, Environment


class WallBrush:
    """Click-and-drag wall editing.

    The cell under the initial press decides the stroke's mode: pressing on a
    wall erases walls for the rest of the stroke, pressing anywhere else lays
    walls down. Cells for which ``is_protected(x, y)`` is true (goal cells,
    agent bodies, ...) are never changed.
    """

    def __init__(self, env: Environment, is_protected: Callable[[int, int], bool]):
        self.env = env
        self.is_protected = is_protected
        self.mode: Cell | None = None
        self.changed = 0
        # (x, y) of the cells this stroke changed.
        self.cells: list[tuple[int, int]] = []
        self._last: tuple[int, int] | None = None

    @property
    def active(self) -> bool:
        return self.mode is not None

    def begin(self, x: int, y: int) -> bool:
        """Start a stroke at grid cell ``(x, y)``. Returns False (and starts
        nothing) if the cell is outside the grid or protected."""
        if not self.env.in_bounds(x, y) or self.is_protected(x, y):
            return False
        self.mode = Cell.EMPTY if self.env.get(x, y) == Cell.WALL else Cell.WALL
        self.changed = 0
        self.cells = []
        self._last = (x, y)
        self._paint(x, y)
        return True

    def drag_to(self, x: int, y: int) -> None:
        """Continue the stroke to ``(x, y)``, painting every cell on the line
        from the previous position so fast drags leave no gaps. ``(x, y)``
        may lie outside the grid; only in-bounds cells are painted."""
        if not self.active or self._last == (x, y):
            return
        for cx, cy in _line(*self._last, x, y):
            self._paint(cx, cy)
        self._last = (x, y)

    def end(self) -> int:
        """Finish the stroke. Returns how many cells it changed."""
        changed = self.changed
        self.mode, self._last, self.changed = None, None, 0
        return changed

    def _paint(self, x: int, y: int) -> None:
        env = self.env
        if (
            env.in_bounds(x, y)
            and not self.is_protected(x, y)
            and env.get(x, y) != Cell.GOAL
            and env.get(x, y) != self.mode
        ):
            env.set(x, y, self.mode)
            self.changed += 1
            self.cells.append((x, y))


def _line(x0: int, y0: int, x1: int, y1: int):
    """Grid cells on the line from ``(x0, y0)`` to ``(x1, y1)`` (Bresenham)."""
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x1 > x0 else -1), (1 if y1 > y0 else -1)
    err = dx + dy
    while True:
        yield x0, y0
        if (x0, y0) == (x1, y1):
            return
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
