"""Changing settings, in code or from the settings window.

Every command-line setting is a field of :class:`ScenarioConfig`, named here
by its path: ``"goal_speed"``, ``"power.capacity"``, ``"vision.fov_degrees"``.
:func:`update_settings` (also :meth:`Simulation.update_config`) changes them
on a running simulation:

* Most take effect at once (see the README for what each one does).
* The map can be switched for another of the same size. The true world
  becomes the new map as drawn, random walls are drawn on it again, and each
  agent stays where it is unless that would overlap a wall, in which case it
  moves to the nearest place that doesn't. Agents keep their beliefs. The map
  is switched before any other change is applied, so that settings such as
  the share of moving walls are applied once, to the new map.
* Changing the share of moving walls stops every wall, then chooses walls
  again the same way as at the start. Walls painted by hand never move.
* ``heading``, ``random_walls`` and ``random_goal`` only matter when a run
  starts, so they take effect on the next restart (except that a map switch
  places the goal and draws random walls with the new settings).

Each change is recorded in ``sim.config_changes`` so a run can be replayed
exactly (see :func:`toy_tracking.batch.replay`).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from types import NoneType
from typing import TYPE_CHECKING, Any, get_args, get_type_hints

import numpy as np

from .agent import AgentStatus, ExplorerAgent, Pose
from .dynamics import moving_goal, moving_walls
from .environment import Cell, Environment
from .scenarios import ScenarioConfig, block_planned_path, random_goal, random_walls

if TYPE_CHECKING:
    from .simulation import Simulation

# Settings that only matter when a run starts.
RESTART_ONLY = frozenset({"heading", "random_walls", "random_goal"})
# Restart-only settings that a map switch applies.
_MAP_SETTINGS = frozenset({"random_walls", "random_goal"})


@dataclass
class SettingsUpdate:
    """What an update did: settings applied now, settings that wait for a
    restart, and a description of each step (also added to the change log)."""

    applied: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)


# ------------------------------------------------------------ setting names


def flat_settings(config: Any, prefix: str = "") -> dict[str, Any]:
    """Every setting of a :class:`ScenarioConfig` as ``{path: value}``."""
    out = {}
    for f in fields(config):
        value = getattr(config, f.name)
        if is_dataclass(value):
            out.update(flat_settings(value, f"{prefix}{f.name}."))
        else:
            out[f"{prefix}{f.name}"] = value
    return out


def setting_type(path: str) -> Any:
    """The type annotation of a setting, such as ``int | None``."""
    cls: Any = ScenarioConfig
    *parents, leaf = path.split(".")
    for part in parents:
        cls = get_type_hints(cls)[part]
    hints = get_type_hints(cls)
    if leaf not in hints or is_dataclass(hints[leaf]):
        raise ValueError(f"Unknown setting {path!r}")
    return hints[leaf]


def coerce(path: str, value: Any) -> Any:
    """Convert ``value`` (typed, or text as typed in a form) to the setting's
    type. Empty text means ``None`` for optional settings."""
    hint = setting_type(path)
    types = get_args(hint) or (hint,)
    if value is None or (isinstance(value, str) and not value.strip()):
        if NoneType in types:
            return None
        raise ValueError(f"{path} needs a value")
    base = next(t for t in types if t is not NoneType)
    try:
        if isinstance(base, type) and issubclass(base, Enum):
            if isinstance(value, base):
                return value
            if isinstance(value, str):
                return base[value.strip().upper()]
            return base(value)
        if base is bool:
            if isinstance(value, str):
                text = value.strip().lower()
                if text not in _BOOL_TEXT:
                    raise ValueError
                return _BOOL_TEXT[text]
            return bool(value)
        if base is int:
            if isinstance(value, str):
                value = value.strip()
            number = float(value)
            if not number.is_integer():
                raise ValueError
            return int(number)
        if base is float:
            return float(value)
        if base is Path:
            return Path(str(value).strip())
    except (KeyError, ValueError, TypeError):
        raise ValueError(f"{path}: {value!r} isn't a valid {getattr(base, '__name__', base)}") from None
    return value


_BOOL_TEXT = {"yes": True, "true": True, "on": True, "1": True, "no": False, "false": False, "off": False, "0": False}


def with_changes(config: Any, changes: Mapping[str, Any], _prefix: str = "") -> Any:
    """``config`` with the settings in ``changes`` replaced (values are
    converted with :func:`coerce`). Raises ``ValueError`` for an unknown
    setting or an invalid value."""
    hints = get_type_hints(type(config))
    updates: dict[str, Any] = {}
    nested: dict[str, dict[str, Any]] = {}
    for path, value in changes.items():
        head, _, rest = path.partition(".")
        hint = hints.get(head)
        if hint is None or (rest and not is_dataclass(hint)):
            raise ValueError(f"Unknown setting {_prefix + path!r}")
        if not is_dataclass(hint):
            updates[head] = coerce(_prefix + head, value)
        elif rest:
            nested.setdefault(head, {})[rest] = value
        elif isinstance(value, hint):
            updates[head] = value
        else:
            raise ValueError(f"{_prefix + head} must be a {hint.__name__}")
    for head, sub in nested.items():
        updates[head] = with_changes(updates.get(head, getattr(config, head)), sub, f"{_prefix}{head}.")
    return replace(config, **updates)


def to_json_value(value: Any) -> Any:
    """A setting's value as JSON-friendly data (for logs)."""
    if isinstance(value, Enum):
        return value.name.lower()
    if isinstance(value, Path):
        return value.as_posix()
    return value


# ------------------------------------------------------------ updating


def update_settings(sim: Simulation, changes: Mapping[str, Any] | ScenarioConfig) -> SettingsUpdate:
    """Apply ``changes`` to a running simulation (see the module docstring).

    Everything is checked before anything changes: if a value is invalid or
    the new map doesn't fit, ``ValueError`` is raised and the simulation is
    left as it was.
    """
    if sim.config is None:
        raise ValueError("This simulation wasn't built from a ScenarioConfig")
    new = changes if isinstance(changes, ScenarioConfig) else with_changes(sim.config, changes)
    before, after = flat_settings(sim.config), flat_settings(new)
    changed = [k for k in after if after[k] != before[k]]
    update = SettingsUpdate()
    if not changed:
        return update

    # Random choices are made on a copy, kept only if the update succeeds,
    # so a rejected change doesn't alter what happens next.
    rng = copy.deepcopy(sim.settings_rng)
    map_changed = "map_path" in changed
    prepared = _prepare_map(sim, new, rng) if map_changed else None

    # Nothing below can fail: from here on the simulation changes.
    say = update.messages.append
    if prepared is not None:
        _switch_map(sim, new, prepared, say)
    _apply_power(sim, new, changed)
    _apply_agent_settings(sim, new, changed)
    _apply_moving_walls(sim, new, changed, map_changed, rng, say)
    _apply_goal(sim, new, changed, map_changed, rng, say)
    if "max_ticks" in changed:
        sim.max_ticks = new.max_ticks
    if "block_at" in changed:
        _reschedule_block(sim, new.block_at, say)

    for path in changed:
        restart = path in RESTART_ONLY and not (path in _MAP_SETTINGS and map_changed)
        (update.deferred if restart else update.applied).append(path)
        word = "on restart" if restart else "now"
        say(f"{path}: {to_json_value(before[path])} -> {to_json_value(after[path])} ({word})")

    sim.note_motion()  # walls chosen to move now
    sim.config = new
    sim.settings_rng = rng
    sim.config_changes.append((sim.tick, {k: to_json_value(after[k]) for k in changed}))
    sim.change_log.extend(f"tick {sim.tick}: settings: {m}" for m in update.messages)
    return update


@dataclass
class _PreparedMap:
    original: Environment
    world: Environment
    walls: list[str]
    poses: list[Pose]


def _prepare_map(sim: Simulation, config: ScenarioConfig, rng: np.random.Generator) -> _PreparedMap:
    """Load the new map, draw its random walls and work out where each agent
    goes, without touching the simulation."""
    try:
        original = Environment.from_bmp(config.map_path)
    except (OSError, ValueError) as e:
        raise ValueError(f"Can't load map {config.map_path}: {e}") from None
    if original.grid.shape != sim.original.grid.shape:
        h, w = sim.original.grid.shape
        nh, nw = original.grid.shape
        raise ValueError(f"The new map is {nw}x{nh}; it must be the same size as the current one ({w}x{h})")
    walls = []
    if config.random_goal:
        try:
            walls.append(random_goal(original, rng))
        except ValueError as e:
            raise ValueError(f"Can't load map {config.map_path}: {e}") from None
    world = original.copy()
    walls += random_walls(world, rng, config.random_walls)
    poses: list[Pose] = []
    for agent in sim.agents:
        poses.append(_place(world, agent.pose, agent.size, poses, [a.size for a in sim.agents]))
    return _PreparedMap(original, world, walls, poses)


def _place(world: Environment, pose: Pose, size: int, others: list[Pose], sizes: list[int]) -> Pose:
    """``pose`` if the body there overlaps no wall (or agent already placed),
    otherwise the nearest position that doesn't (straight-line distance,
    ties to the topmost, then leftmost), facing the same way."""
    free = world.free_positions(size, frozenset({Cell.WALL})).copy()
    rows, cols = free.shape
    for other, other_size in zip(others, sizes):
        y0, x0 = max(0, other.y - size + 1), max(0, other.x - size + 1)
        free[y0 : other.y + other_size, x0 : other.x + other_size] = False
    if free[pose.y, pose.x]:
        return pose
    ys, xs = np.nonzero(free)
    if len(ys) == 0:
        raise ValueError("There's no room for the agent on the new map")
    distance = (xs - pose.x) ** 2 + (ys - pose.y) ** 2
    best = np.lexsort((xs, ys, distance))[0]
    return Pose(int(xs[best]), int(ys[best]), pose.heading)


def _switch_map(sim: Simulation, config: ScenarioConfig, prepared: _PreparedMap, say) -> None:
    say(f"switched to map {config.map_path.as_posix()}")
    sim.original = prepared.original
    sim.environment = prepared.world
    sim.bodies = []  # moving walls and goal are chosen again below
    sim.painted = np.zeros(prepared.world.grid.shape, bool)
    sim.moved = np.zeros(prepared.world.grid.shape, bool)
    for desc in prepared.walls:
        say(f"random {desc}")  # the goal too, if it was placed at random
    for agent, pose in zip(sim.agents, prepared.poses):
        if (pose.x, pose.y) != (agent.pose.x, agent.pose.y):
            say(f"{agent.name} moved from ({agent.pose.x}, {agent.pose.y}) to ({pose.x}, {pose.y}): a wall was in the way")
            agent.move_to(pose, prepared.world.width, prepared.world.height)
        sim.sense_footprint(agent)
        if agent.active and prepared.world.overlaps_goal(pose.x, pose.y, agent.size):
            agent.status = AgentStatus.REACHED_GOAL
            say(f"{agent.name} is on the goal in the new map: reached")


def _apply_power(sim: Simulation, config: ScenarioConfig, changed: list[str]) -> None:
    if any(k.startswith("power.") for k in changed):
        for agent in sim.agents:
            # The agent keeps the power it has left, even if capacity changes.
            agent.power_config = config.power


def _apply_agent_settings(sim: Simulation, config: ScenarioConfig, changed: list[str]) -> None:
    if any(k.startswith("motion.") for k in changed):
        for agent in sim.agents:
            agent.motion = config.motion
    stale = any(k in changed for k in ("stale_weight", "stale_time"))
    vision = any(k.startswith("vision.") for k in changed)
    if not (stale or vision):
        return
    for agent in sim.agents:
        if isinstance(agent, ExplorerAgent):
            agent.reconfigure(config.stale_weight, config.stale_time, config.vision)
        else:
            agent.vision = config.vision


def _apply_moving_walls(sim, config, changed, map_changed, rng, say) -> None:
    walls = [b for b in sim.bodies if b.kind == Cell.WALL]
    if map_changed or "moving_walls" in changed or ("wall_speed" in changed and not walls):
        # Stop every wall, then choose again the same way as at the start.
        sim.bodies = [b for b in sim.bodies if b.kind != Cell.WALL]
        if config.moving_walls > 0:
            chosen, desc = moving_walls(
                sim.environment, rng, config.moving_walls, config.wall_speed, exclude=sim.painted
            )
            sim.bodies = chosen + sim.bodies
            say(desc)
        elif walls:
            say("all walls stopped")
    elif "wall_speed" in changed:
        for body in walls:
            body.set_speed(config.wall_speed)


def _apply_goal(sim, config, changed, map_changed, rng, say) -> None:
    goals = [b for b in sim.bodies if b.kind == Cell.GOAL]
    if map_changed or ("goal_speed" in changed and not goals):
        sim.bodies = [b for b in sim.bodies if b.kind != Cell.GOAL]
        if config.goal_speed > 0:
            goal, desc = moving_goal(sim.environment, rng, config.goal_speed)
            if goal is not None:
                sim.bodies.append(goal)
            say(desc)
    elif "goal_speed" in changed:
        for body in goals:
            body.set_speed(config.goal_speed)


def _reschedule_block(sim: Simulation, block_at: int | None, say) -> None:
    sim.scheduled = [
        c for c in sim.scheduled if not (c.apply is block_planned_path and c.tick >= sim.tick)
    ]
    if block_at is None:
        return
    if block_at < sim.tick:
        say(f"block_at {block_at} is already past (tick {sim.tick}): no block")
        return
    sim.schedule(block_at, block_planned_path, "block planned path")


# ------------------------------------------------------------ the form


@dataclass(frozen=True)
class FormField:
    path: str
    label: str
    group: str
    choices: tuple[str, ...] = ()
    restart_only: bool = False
    is_file: bool = False


FORM_FIELDS: tuple[FormField, ...] = (
    FormField("map_path", "Map (same size)", "Map", is_file=True),
    FormField("random_walls", "Random walls", "Map", restart_only=True),
    FormField("random_goal", "Random goal place", "Map", ("no", "yes"), restart_only=True),
    FormField("block_at", "Block path at tick (blank: never)", "Map"),
    FormField("seed", "Seed", "Map", restart_only=True),
    FormField("power.capacity", "Capacity", "Power"),
    FormField("power.per_tick", "Power per tick", "Power"),
    FormField("power.per_move", "Power per move", "Power"),
    FormField("power.per_turn", "Power per turn", "Power"),
    FormField("heading", "Starting heading", "Agent", ("north", "east", "south", "west"), restart_only=True),
    FormField("stale_weight", "Stale weight", "Agent"),
    FormField("stale_time", "Stale time", "Agent"),
    FormField("vision.fov_degrees", "Field of view (degrees)", "Vision"),
    FormField("vision.max_range", "View distance (blank: no limit)", "Vision"),
    FormField("vision.sensor_malf_prob", "Sensor malfunction chance", "Vision"),
    FormField("motion.slip_prob", "Slip chance", "Malfunctions"),
    FormField("motion.localization_failure_prob", "Localization failure chance", "Malfunctions"),
    FormField("goal_speed", "Goal speed", "Moving things"),
    FormField("moving_walls", "Share of moving walls", "Moving things"),
    FormField("wall_speed", "Wall speed", "Moving things"),
    FormField("max_ticks", "Max ticks", "Run"),
)


def form_values(config: ScenarioConfig, seed: int) -> dict[str, str]:
    """The settings as the text shown in the settings window."""
    values = {k: _text(v) for k, v in flat_settings(config).items()}
    values["seed"] = str(seed)
    return values


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, Enum):
        return value.name.lower()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, float) and value.is_integer():
        return f"{value:g}"
    return str(value)


def parse_form(
    values: Mapping[str, str], config: ScenarioConfig, seed: int
) -> tuple[dict[str, Any], int]:
    """The settings changed in the form, as ``(changes, seed)``. Raises
    ``ValueError`` naming the field if one can't be read or is invalid."""
    current = form_values(config, seed)
    changes = {k: v for k, v in values.items() if k != "seed" and v.strip() != current.get(k, "").strip()}
    new_seed = seed
    if values.get("seed", "").strip() != str(seed):
        try:
            new_seed = int(values["seed"])
        except ValueError:
            raise ValueError(f"seed: {values['seed']!r} isn't a whole number") from None
    with_changes(config, changes)  # check the values
    return changes, new_seed


def error_field(message: str) -> str | None:
    """The form field an error message is about, so the settings window can
    show the message next to it, or None if it isn't about one field."""
    head = message.split(":", 1)[0].strip()
    paths = [f.path for f in FORM_FIELDS]
    if head in paths:
        return head
    if message.startswith(("Can't load map", "The new map", "There's no room")):
        return "map_path"
    # Validation errors from the settings classes name the field, such as
    # "fov_degrees must be between 0 and 180".
    for path in paths:
        leaf = path.rsplit(".", 1)[-1]
        if message.startswith(leaf + " ") or f" {leaf} " in f" {message} ":
            return path
    return None


# Each setting's command-line option and argparse destination.
_FLAGS = {
    "map_path": ("--map", "map"),
    "power.capacity": ("--capacity", "capacity"),
    "power.per_tick": ("--tick-cost", "tick_cost"),
    "power.per_move": ("--move-cost", "move_cost"),
    "power.per_turn": ("--turn-cost", "turn_cost"),
    "heading": ("--heading", "heading"),
    "stale_weight": ("--stale-weight", "stale_weight"),
    "stale_time": ("--stale-time", "stale_time"),
    "random_walls": ("--random-walls", "random_walls"),
    "random_goal": ("--random-goal", "random_goal"),
    "block_at": ("--block-at", "block_at"),
    "max_ticks": ("--max-ticks", "max_ticks"),
    "vision.fov_degrees": ("--fov", "fov"),
    "vision.max_range": ("--view-distance", "view_distance"),
    "vision.sensor_malf_prob": ("--sensor-malf-prob", "sensor_malf_prob"),
    "motion.slip_prob": ("--slip-prob", "slip_prob"),
    "motion.localization_failure_prob": ("--localization-failure-prob", "localization_failure_prob"),
    "goal_speed": ("--goal-speed", "goal_speed"),
    "moving_walls": ("--moving-walls", "moving_walls"),
    "wall_speed": ("--wall-speed", "wall_speed"),
}


def command_line(config: ScenarioConfig, seed: int, script: str = "view.py") -> str:
    """The command that starts a run with these settings. Options equal to
    the command line's defaults are left out."""
    import argparse

    from .cli import _add_scenario_args

    parser = argparse.ArgumentParser()
    _add_scenario_args(parser)
    parts = ["python", script]
    for path, value in flat_settings(config).items():
        flag, dest = _FLAGS[path]
        default = parser.get_default(dest)
        text = _text(value)
        if path != "map_path" and (value is None or text == _text(default)):
            continue
        if isinstance(value, bool):  # an on/off flag
            parts.append(flag)
            continue
        parts += [flag, f'"{text}"' if " " in text else text]
    if seed != parser.get_default("seed"):
        parts += ["--seed", str(seed)]
    return " ".join(parts)


__all__ = [
    "FORM_FIELDS",
    "RESTART_ONLY",
    "SettingsUpdate",
    "command_line",
    "error_field",
    "flat_settings",
    "form_values",
    "parse_form",
    "update_settings",
    "with_changes",
]

