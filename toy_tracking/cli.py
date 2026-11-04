"""Command line interface, used by the ``view.py`` and ``batch.py`` scripts.

    python view.py maps/one_wall.bmp --block-at 10
    python batch.py maps/turns.bmp --runs 100 --random-walls 4 --out results.csv
"""

from __future__ import annotations

import argparse

import numpy as np

from .agent import Heading, PowerConfig
from .batch import run_batch, summarize, write_csv
from .scenarios import ScenarioConfig, build_simulation


def _add_scenario_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("map", help="BMP map file")
    p.add_argument("--capacity", type=float, default=1000.0, help="starting power")
    p.add_argument("--tick-cost", type=float, default=0.1, help="power per tick")
    p.add_argument("--move-cost", type=float, default=1.0, help="power per forward move")
    p.add_argument("--turn-cost", type=float, default=0.5, help="power per 90° turn")
    p.add_argument(
        "--heading",
        choices=[h.name.lower() for h in Heading],
        default="east",
        help="initial facing",
    )
    p.add_argument(
        "--stale-weight",
        type=float,
        default=0.05,
        help="max exploration value of a seen cell relative to an unseen one "
        "(0 disables rechecking)",
    )
    p.add_argument(
        "--stale-time",
        type=float,
        default=200.0,
        help="ticks for a seen cell's value to reach ~63%% of --stale-weight",
    )
    p.add_argument(
        "--random-walls",
        type=int,
        default=0,
        help="random wall segments added to the modified environment",
    )
    p.add_argument(
        "--block-at",
        type=int,
        default=None,
        help="tick at which to drop a wall onto the agent's planned path",
    )
    p.add_argument("--max-ticks", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)


def _config(args: argparse.Namespace) -> ScenarioConfig:
    return ScenarioConfig(
        map_path=args.map,
        power=PowerConfig(args.capacity, args.tick_cost, args.move_cost, args.turn_cost),
        heading=Heading[args.heading.upper()],
        stale_weight=args.stale_weight,
        stale_time=args.stale_time,
        random_walls=args.random_walls,
        block_at=args.block_at,
        max_ticks=args.max_ticks,
    )


def view(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="view.py", description="Real-time visualisation")
    _add_scenario_args(parser)
    parser.add_argument("--cell-size", type=int, default=None, help="pixels per cell")
    args = parser.parse_args(argv)
    config = _config(args)

    from .viewer import run_viewer  # imported lazily: needs OpenGL

    run_viewer(
        lambda: build_simulation(config, np.random.default_rng(args.seed)),
        cell_size=args.cell_size,
    )


def batch(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="batch.py", description="Run many simulations headlessly"
    )
    _add_scenario_args(parser)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out", default=None, help="write per-run results to CSV")
    args = parser.parse_args(argv)
    config = _config(args)

    results = run_batch(
        lambda i, rng: build_simulation(config, rng), args.runs, seed=args.seed
    )
    print(summarize(results))
    if args.out:
        write_csv(results, args.out)
        print(f"wrote {args.out}")
