"""Reusable environment modifications and a simulation builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from .agent import Heading, MotionConfig, PowerConfig, plan_path
from .assumptions import AlignmentTracker, default_tracker
from .environment import AGENT_SIZE, Cell, Environment
from .dynamics import moving_goal, moving_walls
from .simulation import Simulation, default_agents
from .vision import VisionConfig


def random_walls(
    env: Environment,
    rng: np.random.Generator,
    count: int,
    max_length: int = 8,
) -> list[str]:
    """Add ``count`` random 1-thick wall segments, never covering a spawn or
    goal cell. Returns a description of each segment."""
    protected = env.grid == Cell.GOAL
    for s in env.spawns:
        protected[s.y : s.y + AGENT_SIZE, s.x : s.x + AGENT_SIZE] = True

    added = []
    for _ in range(count):
        length = int(rng.integers(2, max_length + 1))
        horizontal = bool(rng.integers(2))
        w, h = (length, 1) if horizontal else (1, length)
        x = int(rng.integers(0, env.width - w + 1))
        y = int(rng.integers(0, env.height - h + 1))
        mask = ~protected[y : y + h, x : x + w]
        env.region(x, y, w, h)[mask] = Cell.WALL
        env.version += 1
        added.append(f"wall {w}x{h} at ({x}, {y})")
    return added


def random_goal(env: Environment, rng: np.random.Generator, size: int = AGENT_SIZE) -> str:
    """Move the goal to a random place. Its cells keep their shape; a map
    without a goal gets a ``size`` x ``size`` square. The new place covers
    only empty cells, no spawn, and is somewhere a ``size`` x ``size`` body
    can touch starting from every spawn (with the map as it is now). Raises
    ``ValueError`` if there is no such place. Returns a description."""
    goal = env.grid == Cell.GOAL
    if goal.any():
        ys, xs = np.nonzero(goal)
        offsets = np.stack([ys - ys.min(), xs - xs.min()], axis=1)
    else:
        offsets = np.argwhere(np.ones((size, size), bool))
    env.grid[goal] = Cell.EMPTY
    h, w = offsets.max(axis=0) + 1
    ny, nx = env.height - h + 1, env.width - w + 1
    if ny <= 0 or nx <= 0:
        raise ValueError("The goal doesn't fit on the map")

    # Cells the goal may cover, and per spawn the cells its body can touch.
    allowed = ~np.isin(env.grid, list(env.BLOCKING))
    reachable = []
    free = env.free_positions(size)
    components, _ = ndimage.label(free)  # 4-neighbour connectivity
    for s in env.spawns:
        allowed[s.y : s.y + size, s.x : s.x + size] = False
        label = components[s.y, s.x] if free[s.y, s.x] else -1
        body = components == label
        touched = np.zeros(env.grid.shape, bool)
        for dy in range(size):
            for dx in range(size):
                touched[dy : dy + body.shape[0], dx : dx + body.shape[1]] |= body
        reachable.append(touched)

    ok = np.ones((ny, nx), bool)
    for dy, dx in offsets:
        ok &= allowed[dy : dy + ny, dx : dx + nx]
    for touched in reachable:
        hit = np.zeros((ny, nx), bool)
        for dy, dx in offsets:
            hit |= touched[dy : dy + ny, dx : dx + nx]
        ok &= hit
    places = np.argwhere(ok)
    if len(places) == 0:
        raise ValueError("There's no empty place for the goal that the agent can reach")
    y, x = places[rng.integers(len(places))]
    env.grid[offsets[:, 0] + y, offsets[:, 1] + x] = Cell.GOAL
    env.version += 1
    return f"goal {w}x{h} at ({x}, {y})"


def block_planned_path(sim: Simulation, steps_ahead: int = 8, agent_index: int = 0) -> str:
    """Drop an agent-sized wall block onto the agent's planned path, at least
    ``steps_ahead`` moves ahead and clear of the agent's body and the goal.

    If the agent's current plan is too short (e.g. it is still exploring),
    the true shortest path to the goal is blocked instead."""
    agent = sim.agents[agent_index]
    # Where the plan really leads, if the agent is lost.
    path = [agent.pose_to_world(p) for p in agent.planned_path]
    if len(path) <= steps_ahead:
        planned = plan_path(sim.environment, agent.pose, agent.power_config, agent.size)
        path = planned[1] if planned else []

    s = agent.size
    env = sim.environment
    for pose in path[steps_ahead:]:
        overlaps_agent = abs(pose.x - agent.pose.x) < s and abs(pose.y - agent.pose.y) < s
        if overlaps_agent or env.overlaps_goal(pose.x, pose.y, s):
            continue
        env.add_wall(pose.x, pose.y, s, s)
        return f"blocked path at ({pose.x}, {pose.y})"
    return "no path to block"


@dataclass
class ScenarioConfig:
    map_path: Path
    power: PowerConfig = PowerConfig()
    heading: Heading = Heading.EAST
    stale_weight: float = 0.05
    stale_time: float = 200.0
    random_walls: int = 0
    # Move the goal (or a 4x4 one, if the map has none) to a random place the
    # agent can reach, before the random walls are drawn.
    random_goal: bool = False
    block_at: int | None = None
    max_ticks: int = 10_000
    vision: VisionConfig = VisionConfig()
    motion: MotionConfig = MotionConfig()
    # Cells per tick, in a random direction. 0 keeps the goal still.
    goal_speed: float = 0.0
    # Share of the cells of walls not on the map's boundary that move, and
    # their speed in cells per tick (each in its own random direction).
    moving_walls: float = 0.0
    wall_speed: float = 0.0

    def __post_init__(self):
        self.map_path = Path(self.map_path)
        if not 0 <= self.moving_walls <= 1:
            raise ValueError(f"moving_walls must be between 0 and 1, not {self.moving_walls}")
        if self.goal_speed < 0 or self.wall_speed < 0:
            raise ValueError("goal_speed and wall_speed can't be negative")


def build_simulation(
    config: ScenarioConfig,
    rng: np.random.Generator | None = None,
    tracker: AlignmentTracker | None = None,
) -> Simulation:
    """Load a map and apply the configured modifications to the true world.
    Agents start knowing nothing about either."""
    rng = rng if rng is not None else np.random.default_rng()
    # Sensor noise, mid-run setting changes and motion malfunctions get their
    # own streams, so they don't shift the draws below. (Spawning a third
    # leaves the first two as they were.)
    sensor_rng, settings_rng, motion_rng = rng.spawn(3)
    original = Environment.from_bmp(config.map_path)
    # Part of the map rather than a change to it, so the original has it too.
    setup = [random_goal(original, rng)] if config.random_goal else []
    agents = default_agents(
        original,
        config.power,
        config.heading,
        config.stale_weight,
        config.stale_time,
        config.vision,
        config.motion,
    )
    sim = Simulation(
        original,
        agents=agents,
        tracker=tracker or default_tracker(),
        max_ticks=config.max_ticks,
        config=config,
        sensor_rng=sensor_rng,
        settings_rng=settings_rng,
        motion_rng=motion_rng,
    )
    for desc in setup + random_walls(sim.environment, rng, config.random_walls):
        sim.change_log.append(f"setup: {desc}")
    # Drawn after the random walls, so turning movement on doesn't change them.
    if config.moving_walls > 0 and config.wall_speed > 0:
        walls, desc = moving_walls(sim.environment, rng, config.moving_walls, config.wall_speed)
        sim.bodies.extend(walls)
        sim.change_log.append(f"setup: {desc}")
    if config.goal_speed > 0:
        goal, desc = moving_goal(sim.environment, rng, config.goal_speed)
        if goal is not None:
            sim.bodies.append(goal)
        sim.change_log.append(f"setup: {desc}")
    if config.block_at is not None:
        sim.schedule(config.block_at, block_planned_path, "block planned path")
    return sim
