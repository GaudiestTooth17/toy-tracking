"""Generate the example maps in ``maps/``.

Run with ``uv run python tools/make_maps.py``.
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw

WHITE, BLACK, GREEN, BLUE = (255, 255, 255), (0, 0, 0), (0, 255, 0), (0, 0, 255)
MAPS = Path(__file__).resolve().parent.parent / "maps"


def canvas(width: int, height: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), WHITE)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width - 1, height - 1], outline=BLACK)
    return img, draw


def rect(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, color) -> None:
    draw.rectangle([x, y, x + w - 1, y + h - 1], fill=color)


def one_wall() -> Image.Image:
    """A single wall between the spawn and the goal; the agent goes around it."""
    img, draw = canvas(48, 32)
    rect(draw, 23, 6, 2, 20, BLACK)
    rect(draw, 4, 14, 4, 4, BLUE)
    rect(draw, 40, 14, 4, 4, GREEN)
    return img


def turns() -> Image.Image:
    """A serpentine corridor that forces several turns."""
    img, draw = canvas(48, 56)
    rect(draw, 0, 13, 40, 2, BLACK)  # opening on the right
    rect(draw, 8, 27, 40, 2, BLACK)  # opening on the left
    rect(draw, 0, 41, 40, 2, BLACK)  # opening on the right
    rect(draw, 2, 5, 4, 4, BLUE)
    rect(draw, 2, 47, 4, 4, GREEN)
    return img


def _lines(size: int, cells: int, wall: int) -> list[int]:
    """Where each of the ``cells + 1`` grid lines of a ``size``-wide map
    starts, the last one ending on the map's far edge."""
    return [round(i * (size - wall) / cells) for i in range(cells + 1)]


def _spanning_tree(cells: int, rng: random.Random) -> set[frozenset]:
    """Openings between neighbouring cells of a ``cells`` x ``cells`` grid
    forming a random spanning tree (a depth-first maze: long winding
    passages, many dead ends). Each opening is ``frozenset({a, b})``."""
    seen, stack, open_ = {(0, 0)}, [(0, 0)], set()
    while stack:
        x, y = stack[-1]
        nxt = [
            (x + dx, y + dy)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= x + dx < cells and 0 <= y + dy < cells and (x + dx, y + dy) not in seen
        ]
        if not nxt:
            stack.pop()
            continue
        n = rng.choice(nxt)
        seen.add(n)
        open_.add(frozenset({(x, y), n}))
        stack.append(n)
    return open_


def _neighbours(cells: int) -> list[frozenset]:
    """Every pair of neighbouring cells."""
    return [
        frozenset({(x, y), (x + dx, y + dy)})
        for x in range(cells)
        for y in range(cells)
        for dx, dy in ((1, 0), (0, 1))
        if x + dx < cells and y + dy < cells
    ]


def _grid_walls(draw, lines: list[int], wall: int, gaps) -> None:
    """Draw the wall between each pair of neighbouring cells, leaving
    ``gaps(pair, x, y, w, h)`` to cut doorways (it returns a list of
    rectangles to draw instead of the whole wall, or None for no wall)."""
    cells = len(lines) - 1
    size = lines[-1] + wall
    rect(draw, 0, 0, size, wall, BLACK)
    rect(draw, 0, size - wall, size, wall, BLACK)
    rect(draw, 0, 0, wall, size, BLACK)
    rect(draw, size - wall, 0, wall, size, BLACK)
    for pair in _neighbours(cells):
        (ax, ay), (bx, by) = sorted(pair)
        if bx > ax:  # side by side: a vertical wall
            x, y, w, h = lines[bx], lines[ay], wall, lines[ay + 1] - lines[ay] + wall
        else:
            x, y, w, h = lines[ax], lines[by], lines[ax + 1] - lines[ax] + wall, wall
        for r in gaps(pair, x, y, w, h) or ():
            rect(draw, *r, BLACK)


def labyrinth(
    cells: int = 12,
    wall: int = 2,
    loops: float = 0.0,
    pillars: int = 20,
    seed: int = 1,
    size: int = 200,
) -> Image.Image:
    """A depth-first maze of ``cells`` x ``cells`` cells with corridors about
    ``size / cells`` wide. A share ``loops`` of the remaining walls between
    cells is opened too, so there's more than one way round. ``pillars``
    cells, chosen at random, get a 3x3 pillar in the middle. The spawn is
    in the top-left cell, the goal in the bottom-right one.

    Maze walls are joined to the outer wall, so they stay put; pillars, and
    pieces left standing free by opening walls for loops, can move.

    With the defaults, about 63% of runs with ``run-batches.bash``'s
    settings reach a goal placed at random (91 of 144)."""
    rng = random.Random(seed)
    lines = _lines(size, cells, wall)
    open_ = _spanning_tree(cells, rng)
    closed = [p for p in _neighbours(cells) if p not in open_]
    open_ |= set(rng.sample(closed, round(loops * len(closed))))
    img = Image.new("RGB", (size, size), WHITE)
    draw = ImageDraw.Draw(img)
    _grid_walls(draw, lines, wall, lambda pair, *r: None if pair in open_ else [r])
    others = [(x, y) for x in range(cells) for y in range(cells) if (x, y) != (0, 0)]
    for x, y in rng.sample(others, pillars):
        cx, cy = (lines[x] + wall + lines[x + 1]) // 2, (lines[y] + wall + lines[y + 1]) // 2
        rect(draw, cx - 1, cy - 1, 3, 3, BLACK)
    rect(draw, wall + 3, wall + 3, 4, 4, BLUE)
    rect(draw, size - wall - 7, size - wall - 7, 4, 4, GREEN)
    return img


def warren(
    rooms: int = 6,
    wall: int = 2,
    door: int = 6,
    extra_doors: float = 0.0,
    clutter: int = 4,
    seed: int = 2,
    size: int = 200,
) -> Image.Image:
    """A ``rooms`` x ``rooms`` grid of rooms joined by ``door``-wide doorways:
    a random spanning tree of them (so most rooms are on a dead-end branch)
    plus a share ``extra_doors`` of the other walls. Each room but the
    spawn's holds up to ``clutter`` free-standing pillars or short walls,
    which block the view and can move; they keep 5 cells from the room's
    walls and each other, so the agent (4 cells) can always get round. The
    spawn is in the top-left room, the goal in the bottom-right one.

    With the defaults, about 53% of runs with ``run-batches.bash``'s
    settings reach a goal placed at random (76 of 144)."""
    rng = random.Random(seed)
    lines = _lines(size, rooms, wall)
    doors = _spanning_tree(rooms, rng)
    closed = [p for p in _neighbours(rooms) if p not in doors]
    doors |= set(rng.sample(closed, round(extra_doors * len(closed))))

    def with_door(pair, x, y, w, h):
        if pair not in doors:
            return [(x, y, w, h)]
        if w == wall:  # vertical wall: the door is a gap in y
            at = y + rng.randint(wall + 2, h - door - wall - 2)
            return [(x, y, w, at - y), (x, at + door, w, y + h - at - door)]
        at = x + rng.randint(wall + 2, w - door - wall - 2)
        return [(x, y, at - x, h), (at + door, y, x + w - at - door, h)]

    img = Image.new("RGB", (size, size), WHITE)
    draw = ImageDraw.Draw(img)
    _grid_walls(draw, lines, wall, with_door)
    margin = 5
    for rx in range(rooms):
        for ry in range(rooms):
            if (rx, ry) == (0, 0):
                continue
            x0, y0 = lines[rx] + wall + margin, lines[ry] + wall + margin
            x1, y1 = lines[rx + 1] - margin, lines[ry + 1] - margin
            placed: list[tuple[int, int, int, int]] = []
            for _ in range(50):
                if len(placed) == clutter:
                    break
                kind = rng.random()
                w, h = (rng.randint(3, 5),) * 2 if kind < 0.4 else (
                    (rng.randint(6, 12), 2) if kind < 0.7 else (2, rng.randint(6, 12))
                )
                if x1 - x0 < w or y1 - y0 < h:
                    continue
                x, y = rng.randint(x0, x1 - w), rng.randint(y0, y1 - h)
                if all(
                    x + w + margin <= px or px + pw + margin <= x or y + h + margin <= py or py + ph + margin <= y
                    for px, py, pw, ph in placed
                ):
                    placed.append((x, y, w, h))
                    rect(draw, x, y, w, h, BLACK)
    rect(draw, wall + 3, wall + 3, 4, 4, BLUE)
    rect(draw, size - wall - 7, size - wall - 7, 4, 4, GREEN)
    return img


if __name__ == "__main__":
    MAPS.mkdir(exist_ok=True)
    for name, build in (("one_wall", one_wall), ("turns", turns), ("labyrinth", labyrinth), ("warren", warren)):
        path = MAPS / f"{name}.bmp"
        build().save(path, format="BMP")
        print(f"wrote {path}")
