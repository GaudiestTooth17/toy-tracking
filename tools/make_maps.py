"""Generate the example maps in ``maps/``.

Run with ``uv run python tools/make_maps.py``.
"""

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


if __name__ == "__main__":
    MAPS.mkdir(exist_ok=True)
    for name, build in (("one_wall", one_wall), ("turns", turns)):
        path = MAPS / f"{name}.bmp"
        build().save(path, format="BMP")
        print(f"wrote {path}")
