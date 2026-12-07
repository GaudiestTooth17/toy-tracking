"""Command line interface, used by the ``view.py`` and ``batch.py`` scripts.

    python view.py maps/one_wall.bmp --block-at 10
    python batch.py maps/turns.bmp --runs 100 --random-walls 4 --out results.csv
    python batch.py maps/turns.bmp --runs 100 --ticks-out ticks.npz
"""

from __future__ import annotations

import argparse
import sys
from functools import partial

import numpy as np

from .agent import Heading, MotionConfig, PowerConfig
from . import batch as batching
from .batch import run_batch, summarize
from .scenarios import ScenarioConfig, build_simulation
from .vision import VisionConfig


def _add_scenario_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--map", help="BMP map file")
    p.add_argument("--capacity", type=float, default=PowerConfig.capacity, help="starting power")
    p.add_argument("--tick-cost", type=float, default=PowerConfig.per_tick, help="power per tick")
    p.add_argument("--move-cost", type=float, default=PowerConfig.per_move, help="power per forward move")
    p.add_argument("--turn-cost", type=float, default=PowerConfig.per_turn, help="power per 90° turn")
    p.add_argument(
        "--heading",
        choices=[h.name.lower() for h in Heading],
        default="east",
        help="initial facing",
    )
    p.add_argument(
        "--stale-weight",
        type=float,
        default=ScenarioConfig.stale_weight,
        help="max exploration value of a seen cell relative to an unseen one "
        "(0 disables rechecking)",
    )
    p.add_argument(
        "--stale-time",
        type=float,
        default=ScenarioConfig.stale_time,
        help="ticks for a seen cell's value to reach ~63%% of --stale-weight",
    )
    p.add_argument(
        "--random-walls",
        type=int,
        default=ScenarioConfig.random_walls,
        help="random wall segments added to the modified environment",
    )
    p.add_argument(
        "--random-goal",
        action="store_true",
        help="move the goal to a random place the agent can reach (a 4x4 one if the map has none), "
        "before the random walls are drawn",
    )
    p.add_argument(
        "--block-at",
        type=int,
        default=ScenarioConfig.block_at,
        help="tick at which to drop a wall onto the agent's planned path",
    )
    p.add_argument(
        "--fov",
        type=float,
        default=VisionConfig.fov_degrees,
        help="field of view in degrees, 0 (a straight beam as wide as the agent) to 180",
    )
    p.add_argument(
        "--view-distance",
        type=int,
        default=VisionConfig.max_range,
        help="how many cells the agent can see along each ray (default: no limit)",
    )
    p.add_argument(
        "--sensor-malf-prob",
        type=float,
        default=VisionConfig.sensor_malf_prob,
        help="chance p that a cell is misread (empty as wall, wall or goal as empty) the first "
        "time the agent looks at it; the k-th time it is p**k",
    )
    p.add_argument(
        "--slip-prob",
        type=float,
        default=MotionConfig.slip_prob,
        help="chance that a move, turn or wait goes wrong (another direction, not at all, or "
        "drifting); the agent notices",
    )
    p.add_argument(
        "--localization-failure-prob",
        type=float,
        default=MotionConfig.localization_failure_prob,
        help="chance each tick that the agent's believed position moves a cell further off, "
        "in a random direction",
    )
    p.add_argument(
        "--goal-speed", type=float, default=ScenarioConfig.goal_speed,
        help="goal speed in cells per tick, random direction"
    )
    p.add_argument(
        "--moving-walls",
        type=float,
        default=ScenarioConfig.moving_walls,
        help="share (0-1) of the cells of walls not on the boundary that move",
    )
    p.add_argument(
        "--wall-speed", type=float, default=ScenarioConfig.wall_speed, help="moving walls' speed in cells per tick"
    )
    p.add_argument("--max-ticks", type=int, default=ScenarioConfig.max_ticks)
    p.add_argument("--seed", type=int, default=None)


def _build(config: ScenarioConfig, run: int, rng: np.random.Generator):
    """A picklable simulation factory, so batch runs can go to worker processes."""
    return build_simulation(config, rng)


def _config(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ScenarioConfig:
    try:
        vision = VisionConfig(args.fov, args.view_distance, args.sensor_malf_prob)
        return ScenarioConfig(
            map_path=args.map,
            power=PowerConfig(args.capacity, args.tick_cost, args.move_cost, args.turn_cost),
            heading=Heading[args.heading.upper()],
            stale_weight=args.stale_weight,
            stale_time=args.stale_time,
            random_walls=args.random_walls,
            random_goal=args.random_goal,
            block_at=args.block_at,
            max_ticks=args.max_ticks,
            vision=vision,
            motion=MotionConfig(args.slip_prob, args.localization_failure_prob),
            goal_speed=args.goal_speed,
            moving_walls=args.moving_walls,
            wall_speed=args.wall_speed,
        )
    except ValueError as e:
        parser.error(str(e))


def _gil_warning(workers: int) -> str:
    if batching.free_threaded_build():
        why = "the GIL has been turned back on (by PYTHON_GIL=1, -X gil=1, or a package not marked safe for free threading)"
    else:
        why = "this Python isn't a free-threaded build"
    return (
        f"warning: {why}, so the {workers} workers run as subprocesses instead of threads. "
        "A free-threaded Python, such as python3.14t, runs them as threads."
    )


def view(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="view.py", description="Real-time visualisation")
    _add_scenario_args(parser)
    parser.add_argument(
        "--cell-size",
        type=int,
        default=None,
        help="initial pixels per cell (default: fit the screen); the window can be resized",
    )
    parser.add_argument(
        "--settings", action="store_true", help="open the settings window too (or press S)"
    )
    args = parser.parse_args(argv)
    config = _config(parser, args)

    from .viewer import run_viewer  # imported lazily: needs OpenGL

    run_viewer(config, args.seed, cell_size=args.cell_size, settings=args.settings)


def batch(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="batch.py", description="Run many simulations headlessly"
    )
    _add_scenario_args(parser)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out", default=None, help="write per-run results to CSV")
    parser.add_argument(
        "--ticks-out",
        default=None,
        help="write every checker's value at every tick to a CSV, or an NPZ file if the name ends in .npz",
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="threads (on a free-threaded Python) or else processes to run simulations in "
        "(default: 8; 1 runs them one at a time)"
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    config = _config(parser, args)
    if args.workers > 1 and args.runs > 1 and not batching.free_threading():
        print(_gil_warning(args.workers), file=sys.stderr)

    results = run_batch(
        partial(_build, config), args.runs, seed=args.seed, workers=args.workers
    )
    print(summarize(results))
    if args.out:
        results.save(args.out)
        print(f"wrote {args.out}")
    if args.ticks_out:
        results.tick_log().save(args.ticks_out)
        print(f"wrote {args.ticks_out}")
