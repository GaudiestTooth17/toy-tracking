"""Draw the expected energy to the goal of every location as a heatmap over a map.

Fill in ``TRANSITION_FNS``, ``MAPS`` and ``STATE_SIZES`` below, then run from
the repository root:

    python tools/hitting_heatmap.py [--out DIR] [--alpha A]

One PNG is written for each (transition function, map, state size)
combination. Each location is
coloured by the expected power a walker following the transition function
uses to first reach the goal from there, charged with ``POWER`` like the
agent (the expected energies of :class:`toy_tracking.HittingTime`), on a log
scale. The walker's energy also depends on the way it faces; each location
shows its cheapest heading. The chain is built for a
walker that started at the map's first spawn, which is what the function's
``start`` argument is. Colours are:

- viridis, dark purple (fast) to yellow (slow), for finite hitting times;
- red where the goal may never be reached (an infinite hitting time);
- no overlay where the body touches the goal (energy 0: touching it
  counts as reaching it) or where the body doesn't fit.

A location is the top-left cell of the agent's body; its colour (its state's
energy) is drawn on the cell nearest the body's centre, so the heatmap
lines up with where the agent is. With tile states (a ``STATE_SIZES`` entry
that isn't None) every location in a tile gets the tile's colour, so the map
shows blocks.

If the linear solve couldn't be trusted (its answer doesn't satisfy the
equations, or gives negative times), the image says UNRELIABLE and the numbers
in it are meaningless. That happens when the true energies are too large
for 64-bit floats, e.g. a walker strongly biased away from the goal.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import diags

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from toy_tracking import HittingTime, PowerConfig  # noqa: E402
from toy_tracking.assumptions import (  # noqa: E402
    TransitionFn,
    mk_transition_fn_attracted_to_goal,
    mk_transition_fn_away_from_start
)
from toy_tracking.environment import Environment  # noqa: E402

# ---------------------------------------------------------------- fill these in
#: Transition functions to compare. Each image is titled with the function's
#: ``__name__``.
TRANSITION_FNS: list[tuple[TransitionFn, str | None]] = [
    (mk_transition_fn_attracted_to_goal(1, .4), 'Attracted-1,.4'),
    (mk_transition_fn_attracted_to_goal(1, .3), 'Attracted-1,.3'),
    (mk_transition_fn_attracted_to_goal(1, .2), 'Attracted-1,.2'),
    (mk_transition_fn_away_from_start(1, .4),   'Repulsed-1,.4'),
    (mk_transition_fn_away_from_start(1, .3),   'Repulsed-1,.3'),
    (mk_transition_fn_away_from_start(1, .2),   'Repulsed-1,.2'),
]
#: Map files, relative to the repository root or absolute, e.g. 'maps/big.bmp'.
MAPS: list[str | Path] = ['maps/big.bmp', 'maps/big_alt1.bmp', 'maps/big_alt2.bmp']
#: HittingTime state sizes: None for one state per body position, or a tile
#: size in cells (at least the body size, 4).
STATE_SIZES: list[int | None] = [None]
#: Power costs the walker is charged with (what the agent's PowerConfig would be).
POWER = PowerConfig()
# ------------------------------------------------------------------------------

#: How opaque the heatmap is: 0 shows only the map, 1 only the heatmap.
ALPHA = 0.6
#: The image is scaled up so its longer side is about this many pixels.
TARGET_PX = 800
#: A solve whose equations are off by more than this (in power) is unreliable.
MAX_RESIDUAL = 0.5

INF_COLOR = (220, 30, 30)
VIRIDIS = np.array(
    [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)], dtype=float
)
LEGEND_BG = (255, 255, 255)
LEGEND_TEXT = (0, 0, 0)
WARNING_TEXT = (200, 0, 0)


def viridis(t: np.ndarray) -> np.ndarray:
    '''RGB colours for values of ``t`` in [0, 1].'''
    pos = np.clip(t, 0.0, 1.0) * (len(VIRIDIS) - 1)
    lo = np.minimum(pos.astype(int), len(VIRIDIS) - 2)
    frac = (pos - lo)[..., None]
    return VIRIDIS[lo] * (1 - frac) + VIRIDIS[lo + 1] * frac


def fn_name(fn) -> str:
    return getattr(fn, '__name__', None) or repr(fn)


def residual(energies: np.ndarray, transitions, costs: np.ndarray, targets: np.ndarray) -> float:
    '''The largest error, in power, of the solved equations
    h = c + P h over the states with a finite, non-target energy.'''
    rest = np.isfinite(energies) & ~targets
    if not rest.any():
        return 0.0
    # Finite states can't reach infinite ones and targets contribute 0, so
    # the restriction to `rest` is the whole equation.
    system = diags(np.ones(int(rest.sum()))) - transitions[rest][:, rest]
    return float(np.abs(system @ energies[rest] - costs[rest]).max())


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow without FreeType
        return ImageFont.load_default()


def fmt(ticks: float) -> str:
    if not math.isfinite(ticks):
        return 'inf'
    if abs(ticks) < 1e5:
        return f'{ticks:,.0f}'
    return f'{ticks:.2e}'


def render(
    fn: TransitionFn, map_path: Path, alpha: float, state_size: int | None = None
) -> tuple[Image.Image, str]:
    '''The heatmap image for one function on one map with one state size,
    and a one-line summary.'''
    env = Environment.from_bmp(map_path)
    if not env.spawns:
        raise ValueError(f'{map_path} has no spawn to start the walker from')
    spawn = env.spawns[0]
    start = (spawn.x, spawn.y)

    checker = HittingTime(fn, state_size=state_size)
    checker.load_map(env)
    by_heading = checker.energies(start, POWER)  # [heading, state]
    times = by_heading.min(axis=0)  # the cheapest heading
    ys, xs = np.nonzero(checker.index >= 0)

    lifted, costs, targets = checker.energy_chain(start, POWER)
    error = residual(by_heading.ravel(), lifted, costs, targets)
    negative = int((by_heading < 0).sum())
    unreliable = error > MAX_RESIDUAL or negative > 0

    # Per-cell values, at the cell nearest each body's centre.
    off = (checker.size - 1) // 2
    h, w = env.grid.shape
    values = np.full((h, w), np.nan)
    values[ys + off, xs + off] = times[checker.index[ys, xs]]

    finite = np.isfinite(values) & (values > 0)
    infinite = np.isinf(values)
    if finite.any():
        logs = np.log10(values[finite])
        lo, hi = float(logs.min()), float(logs.max())
    else:
        lo = hi = 0.0
    span = hi - lo if hi > lo else 1.0

    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    a = round(255 * alpha)
    overlay[finite, :3] = viridis((np.log10(values[finite]) - lo) / span).round().astype(np.uint8)
    overlay[finite, 3] = a
    overlay[infinite, :3] = INF_COLOR
    overlay[infinite, 3] = a

    with Image.open(map_path) as img:
        base = img.convert('RGBA')
    scale = max(1, TARGET_PX // max(w, h))
    size = (w * scale, h * scale)
    picture = Image.alpha_composite(base, Image.fromarray(overlay)).resize(
        size, Image.NEAREST
    )

    # Legend: title, colour bar, numbers.
    pad, bar_h = 10, 18
    title_font, text_font = font(18), font(14)
    width = max(size[0], 520)
    legend_h = 2 * pad + 24 + bar_h + 24 + 22 + (22 if unreliable else 0)
    out = Image.new('RGB', (width, size[1] + legend_h), LEGEND_BG)
    out.paste(picture.convert('RGB'), (0, 0))
    draw = ImageDraw.Draw(out)

    y = size[1] + pad
    states = 'one state per position' if state_size is None else f'{state_size}x{state_size} tiles'
    draw.text((pad, y), f'{fn_name(fn)}  on  {map_path.name},  {states}', fill=LEGEND_TEXT, font=title_font)
    y += 24
    bar_w = width - 2 * pad - 70
    gradient = viridis(np.linspace(0, 1, bar_w)).round().astype(np.uint8)
    out.paste(Image.fromarray(np.repeat(gradient[None], bar_h, axis=0)), (pad, y))
    draw.rectangle([width - pad - 60, y, width - pad - 40, y + bar_h], fill=INF_COLOR)
    draw.text((width - pad - 34, y + 1), 'inf', fill=LEGEND_TEXT, font=text_font)
    y += bar_h + 4
    draw.text((pad, y), fmt(10**lo) if finite.any() else '-', fill=LEGEND_TEXT, font=text_font)
    hi_text = fmt(10**hi) if finite.any() else '-'
    draw.text(
        (pad + bar_w - draw.textlength(hi_text, font=text_font), y),
        hi_text,
        fill=LEGEND_TEXT,
        font=text_font,
    )
    mid = 'expected power to the goal (log scale)'
    draw.text(
        (pad + (bar_w - draw.textlength(mid, font=text_font)) / 2, y),
        mid,
        fill=LEGEND_TEXT,
        font=text_font,
    )
    y += 24
    from_spawn = times[checker.state(start)]
    draw.text(
        (pad, y),
        f'start {start}: {fmt(from_spawn)} power   |   {len(times)} states   |   solve error {error:.1e}',
        fill=LEGEND_TEXT,
        font=text_font,
    )
    if unreliable:
        y += 22
        why = f'{negative} negative times' if negative else f'equations off by {error:.1e}'
        draw.text(
            (pad, y),
            f'UNRELIABLE: the solve failed ({why}); these numbers are meaningless',
            fill=WARNING_TEXT,
            font=text_font,
        )

    summary = (
        f'{fn_name(fn)} on {map_path.name} ({states}): {fmt(from_spawn)} power from {start}'
        + ('  [UNRELIABLE]' if unreliable else '')
    )
    return out, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=ROOT / 'hitting_heatmaps',
                        help='directory for the PNGs (default: hitting_heatmaps/)')
    parser.add_argument('--alpha', type=float, default=ALPHA,
                        help=f'heatmap opacity, 0 to 1 (default: {ALPHA})')
    args = parser.parse_args()

    if not TRANSITION_FNS or not MAPS or not STATE_SIZES:
        sys.exit('Fill in TRANSITION_FNS, MAPS and STATE_SIZES at the top of tools/hitting_heatmap.py')
    args.out.mkdir(parents=True, exist_ok=True)
    for map_entry in MAPS:
        map_path = Path(map_entry)
        if not map_path.is_absolute():
            map_path = ROOT / map_path
        for fn, name in TRANSITION_FNS:
            for state_size in STATE_SIZES:
                image, summary = render(fn, map_path, args.alpha, state_size)
                suffix = '' if state_size is None else f'__S{state_size}'
                path = args.out / f'{map_path.stem}__{name or fn_name(fn)}{suffix}.png'
                image.save(path)
                print(f'{summary}\n  -> {path}')


if __name__ == '__main__':
    main()
