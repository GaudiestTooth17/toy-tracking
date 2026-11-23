"""Simulation loop: executes agent actions against the true environment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .agent import (
    Action,
    Agent,
    AgentStatus,
    ExplorerAgent,
    Heading,
    MotionConfig,
    Move,
    Pose,
    PowerConfig,
)
import numpy as np

from .assumptions import AlignmentTracker, AssumptionHistory, AssumptionSummary, ProgressSummary
from .dynamics import MovingBody
from .environment import Cell, Environment
from .sensing import Observation, look, touch
from .vision import VisionConfig

if TYPE_CHECKING:
    from .scenarios import ScenarioConfig
    from .settings import SettingsUpdate

# May return a string describing what it did, which is added to the change log.
ChangeFn = Callable[["Simulation"], str | None]


@dataclass
class ScheduledChange:
    tick: int
    apply: ChangeFn
    description: str = ""
    # Settings changes log themselves, so they skip the generic log line.
    logged: bool = True


@dataclass
class AgentResult:
    name: str
    status: AgentStatus
    power_used: float
    power_remaining: float
    moves: int
    turns: int
    waits: int
    bumps: int
    replans: int
    goal_seen_tick: int | None = None
    observed_fraction: float | None = None
    # Actions that slipped, and ticks its believed position moved further off.
    slips: int = 0
    localization_failures: int = 0

    @property
    def success(self) -> bool:
        return self.status is AgentStatus.REACHED_GOAL


@dataclass
class TickValues:
    """One checker's value for one agent at each tick it was evaluated."""

    #: "assumption" or "progress".
    category: str
    ticks: np.ndarray
    values: np.ndarray


@dataclass
class SimulationResult:
    ticks: int
    agents: list[AgentResult]
    # assumptions[agent_name][assumption_name]: the assumption checkers.
    assumptions: dict[str, dict[str, AssumptionSummary]] = field(default_factory=dict)
    changes: list[str] = field(default_factory=list)
    # The settings the run was built from, if it was built from a ScenarioConfig.
    config: ScenarioConfig | None = None
    # The batch seed, if it was run by run_batch. See batch.run_rng.
    seed: int | None = None
    # Settings changed during the run: (tick, {setting: new value}), in order.
    # A change at tick t was made after t ticks, before the next one.
    config_changes: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    # progress[agent_name][checker_name]: the progress checkers.
    progress: dict[str, dict[str, ProgressSummary]] = field(default_factory=dict)
    # history[agent_name][checker_name]: each checker's per-tick values. Only
    # the per-tick log (Dataset.tick_log) saves these, so they're left out of
    # comparisons: a run loaded from the per-run log still equals the original.
    history: dict[str, dict[str, TickValues]] = field(default_factory=dict, compare=False, repr=False)

    @property
    def success(self) -> bool:
        return all(a.success for a in self.agents)


class Simulation:
    """Holds the original environment, the (modifiable) true environment,
    the agents and the assumption tracker.

    Each tick, every agent decides an action (a move plus a look direction);
    the move is executed against the true environment, then the agent
    receives what it sees in the look direction.

    The original environment is never mutated. Modify ``sim.environment``
    directly, or with :meth:`schedule` to apply a change at a given tick.

    ``bodies`` are walls and goals that move (see :mod:`toy_tracking.dynamics`).
    They move at the start of each tick, before the agents act. ``sensor_rng``
    drives sensor malfunctions, if the agents' vision has any,
    ``motion_rng`` slips and localization failures, if the agents' motion
    settings have any (see :class:`~toy_tracking.agent.MotionConfig`), and
    ``settings_rng`` the random choices made when settings change mid-run.

    ``config`` is the current settings and :meth:`update_config` changes
    them; ``initial_config`` is what the run started with.
    """

    def __init__(
        self,
        original: Environment,
        agents: list[Agent] | None = None,
        tracker: AlignmentTracker | None = None,
        environment: Environment | None = None,
        max_ticks: int = 10_000,
        config: ScenarioConfig | None = None,
        bodies: list[MovingBody] | None = None,
        sensor_rng: np.random.Generator | None = None,
        settings_rng: np.random.Generator | None = None,
        motion_rng: np.random.Generator | None = None,
    ):
        self.original = original
        self.environment = environment if environment is not None else original.copy()
        self.agents = agents if agents is not None else default_agents(original)
        for agent in self.agents:
            if agent.times_observed is None:
                agent.times_observed = np.zeros(self.environment.grid.shape, dtype=np.int64)
        self.tracker = tracker or AlignmentTracker()
        self.max_ticks = max_ticks
        self.config = config
        self.initial_config = config
        self.config_changes: list[tuple[int, dict[str, Any]]] = []
        self.bodies = list(bodies or [])
        self.sensor_rng = sensor_rng if sensor_rng is not None else np.random.default_rng()
        self.settings_rng = settings_rng if settings_rng is not None else np.random.default_rng()
        self.motion_rng = motion_rng if motion_rng is not None else np.random.default_rng()
        # Wall cells painted by hand, which never start moving.
        self.painted = np.zeros(self.environment.grid.shape, bool)
        # Cells a moving wall has covered (including where it started), even
        # if it has since stopped. A difference from the original map there
        # comes from movement, not from an edit, so the viewer doesn't
        # highlight it. Painting a cell by hand clears it.
        self.moved = np.zeros(self.environment.grid.shape, bool)
        self.note_motion()
        self.tick = 0
        self.scheduled: list[ScheduledChange] = []
        self.change_log: list[str] = []

    def schedule(self, tick: int, apply: ChangeFn, description: str = "") -> None:
        self.scheduled.append(ScheduledChange(tick, apply, description))

    def schedule_config(self, tick: int, changes=None, /, **settings) -> None:
        """Change settings at the start of ``tick`` (as :meth:`update_config`).
        Unlike a :meth:`schedule` call doing the same, it adds nothing to the
        change log beyond the settings change itself, so replays match."""
        changes = dict(changes or {}, **settings)
        self.scheduled.append(
            ScheduledChange(tick, lambda sim: sim.update_config(changes) and None, logged=False)
        )

    def update_config(self, changes=None, /, **settings) -> SettingsUpdate:
        """Change settings mid-run, by name (``"vision.fov_degrees"`` for a
        nested one) or with a whole new :class:`ScenarioConfig`. See
        :func:`toy_tracking.settings.update_settings`."""
        from .settings import update_settings

        if changes is None:
            changes = settings
        elif settings:
            raise TypeError("Pass changes either as a mapping or as keywords, not both")
        return update_settings(self, changes)

    def mark_painted(self, cells: list[tuple[int, int]], wall: bool) -> None:
        """Record ``(x, y)`` cells painted as walls (``wall=True``) or erased."""
        if cells:
            xs, ys = np.array(cells).T
            self.painted[ys, xs] = wall
            self.moved[ys, xs] = False  # an edit now, whatever moved there before

    def note_motion(self) -> None:
        """Add the cells moving walls cover now, and where they started, to
        :attr:`moved`."""
        for body in self.bodies:
            if body.kind == Cell.WALL:
                for cells in (body.cells, body.origin):
                    self.moved[cells[:, 0], cells[:, 1]] = True

    @property
    def done(self) -> bool:
        return self.tick >= self.max_ticks or not any(a.active for a in self.agents)

    def step(self) -> bool:
        """Advance one tick. Returns False once the simulation is over."""
        if self.done:
            return False

        for change in [c for c in self.scheduled if c.tick == self.tick]:
            detail = change.apply(self)
            if not change.logged:
                continue
            text = change.description or "change"
            if isinstance(detail, str) and detail:
                text = f"{text} ({detail})"
            self.change_log.append(f"tick {self.tick}: {text}")

        for entity in list(self.environment.entities):
            entity.on_tick(self)

        if self.bodies:
            for body in self.bodies:
                body.move(self.environment, self.agents)
            self.bodies = [b for b in self.bodies if b.alive]
            self.note_motion()
            # The goal touching an agent counts however it happened.
            for agent in self.agents:
                if agent.active and self.environment.overlaps_goal(
                    agent.pose.x, agent.pose.y, agent.size
                ):
                    agent.status = AgentStatus.REACHED_GOAL

        for agent in self.agents:
            if agent.active:
                self._execute(agent, agent.decide())

        self.tick += 1
        self.tracker.update(self.tick, self.agents, self.environment)
        return not self.done

    def run(self) -> SimulationResult:
        while self.step():
            pass
        return self.result()

    def _execute(self, agent: Agent, action: Action) -> None:
        cfg = agent.power_config
        cost = cfg.action_cost(action)
        agent.stats.ticks += 1
        move = action.move
        env = self.environment
        bumped = False

        if move is Move.FORWARD:
            agent.stats.moves += 1
        elif move in (Move.TURN_LEFT, Move.TURN_RIGHT):
            agent.stats.turns += 1
        else:
            agent.stats.waits += 1

        start = agent.pose
        slip = self._slip(agent, move)
        if slip is None:
            if move is Move.FORWARD:
                target = agent.pose.apply(move)
                if self._can_occupy(agent, target):
                    self._enter(agent, target)
                else:
                    # Didn't move forward, so only the tick is charged.
                    bumped = True
                    cost = cfg.per_tick
                    agent.stats.moves -= 1
                    agent.stats.bumps += 1
            else:
                agent.pose = agent.pose.apply(move)
        else:
            # Power is charged as for the action meant, and a blocked slip
            # just leaves the agent where it is.
            agent.stats.slips += 1
            turn, shift = slip
            p = agent.pose
            agent.pose = Pose(p.x, p.y, Heading((p.heading + turn) % 4))
            if shift is not None:
                target = Pose(p.x + shift[0], p.y + shift[1], agent.pose.heading)
                if self._can_occupy(agent, target):
                    self._enter(agent, target)

        # The agent knows how it moved, so its believed pose follows its true
        # one (off by its position error, kept on the map).
        agent.keep_belief_on_map(env.width, env.height)
        self._lose_localization(agent)
        if slip is not None and agent.pose != start.apply(move):
            agent.on_moved()  # it noticed the slip: its plan started elsewhere

        if bumped:
            agent.observe(self.to_agent(agent, touch(env, agent.pose, agent.size, edge=True)))
            agent.on_blocked()

        # The agent always knows what is under it.
        self.sense_footprint(agent)
        agent.look = action.look
        seen = look(
            env,
            agent.pose,
            action.look,
            agent.size,
            agent.vision,
            self.sensor_rng,
            agent.times_observed,
            edge=True,
        )
        # Cells believed empty past a misread wall weren't really read, and
        # the map's edge (off the map) isn't a cell.
        read = seen.read_mask & seen.on_map(env.width, env.height)
        agent.times_observed[seen.ys[read], seen.xs[read]] += 1
        agent.observe(self.to_agent(agent, seen))

        agent.power -= cost
        agent.stats.power_used += cost

        if env.overlaps_goal(agent.pose.x, agent.pose.y, agent.size):
            agent.status = AgentStatus.REACHED_GOAL
        elif agent.power <= 0:
            agent.power = 0.0
            agent.status = AgentStatus.OUT_OF_POWER

    def _enter(self, agent: Agent, target: Pose) -> None:
        agent.pose = target
        for entity in self.environment.entities_overlapping(target.x, target.y, agent.size, agent.size):
            entity.on_agent_enter(agent, self)

    def _slip(self, agent: Agent, move: Move) -> tuple[int, tuple[int, int] | None] | None:
        """What happens instead of ``move`` if it slips, as ``(quarter turns
        clockwise, (dx, dy) shift or None)``, or None if it doesn't slip.
        Each alternative is equally likely (see
        :class:`~toy_tracking.agent.MotionConfig`)."""
        p = agent.motion.slip_prob
        if p == 0 or self.motion_rng.random() >= p:
            return None
        options = slip_options(agent.pose.heading, move)
        return options[int(self.motion_rng.integers(len(options)))]

    def _lose_localization(self, agent: Agent) -> None:
        """With the agent's ``localization_failure_prob``, move its believed
        position a cell further off, in a random direction that keeps its
        believed body on the map."""
        p = agent.motion.localization_failure_prob
        if p == 0 or self.motion_rng.random() >= p:
            return
        env, b, s = self.environment, agent.believed_pose, agent.size
        options = [
            (b.x + dx, b.y + dy)
            for dx, dy in (h.delta for h in Heading)
            if 0 <= b.x + dx <= env.width - s and 0 <= b.y + dy <= env.height - s
        ]
        if options:
            x, y = options[int(self.motion_rng.integers(len(options)))]
            agent.position_error = (x - agent.pose.x, y - agent.pose.y)
            agent.stats.localization_failures += 1

    def to_agent(self, agent: Agent, observation: Observation) -> Observation:
        """``observation`` (of true cells) as the agent perceives it: moved
        into its believed frame, without the cells that fall off the map.

        The map's edge comes as cells just off the map, read as walls. An
        agent that knows where it is drops them, as it knows where the edge
        is; a lost one believes the edge is elsewhere, so it can land on the
        map in its frame, where the agent sees it as a wall."""
        env = self.environment
        if agent.localized:
            xs, ys = observation.xs, observation.ys
        else:
            xs, ys = agent.to_belief(observation.xs, observation.ys)
        keep = (xs >= 0) & (ys >= 0) & (xs < env.width) & (ys < env.height)
        if agent.localized and keep.all():
            return observation
        return Observation(
            xs[keep].astype(np.intp),
            ys[keep].astype(np.intp),
            observation.values[keep],
            None if observation.read is None else observation.read[keep],
        )

    def sense_footprint(self, agent: Agent) -> None:
        """Give the agent the true contents of the cells its body covers.
        This is never wrong and doesn't count as a sensor reading."""
        s = agent.size
        cells = [(agent.pose.x + i, agent.pose.y + j) for j in range(s) for i in range(s)]
        agent.observe(self.to_agent(agent, Observation.from_cells(self.environment, cells)))

    def _can_occupy(self, agent: Agent, pose: Pose) -> bool:
        s = agent.size
        if not self.environment.footprint_free(pose.x, pose.y, s):
            return False
        if any(e.blocks(agent) for e in self.environment.entities_overlapping(pose.x, pose.y, s, s)):
            return False
        for other in self.agents:
            if other is not agent and (
                pose.x < other.pose.x + other.size
                and other.pose.x < pose.x + s
                and pose.y < other.pose.y + other.size
                and other.pose.y < pose.y + s
            ):
                return False
        return True

    def result(self) -> SimulationResult:
        agents = [
            AgentResult(
                name=a.name,
                status=a.status,
                power_used=round(a.stats.power_used, 6),
                power_remaining=round(a.power, 6),
                moves=a.stats.moves,
                turns=a.stats.turns,
                waits=a.stats.waits,
                bumps=a.stats.bumps,
                replans=a.stats.replans,
                goal_seen_tick=a.stats.goal_seen_tick,
                observed_fraction=a.observed_fraction,
                slips=a.stats.slips,
                localization_failures=a.stats.localization_failures,
            )
            for a in self.agents
        ]
        summaries = {a.name: self.tracker.summaries(a.name) for a in self.agents}
        assumptions = {name: s[0] for name, s in summaries.items()}
        progress = {name: s[1] for name, s in summaries.items()}
        history = {
            a.name: {
                name: TickValues(
                    "assumption" if isinstance(h, AssumptionHistory) else "progress",
                    np.array(h.ticks, dtype=np.int64),
                    np.array(h.values, dtype=np.float64),
                )
                for name, h in self.tracker.history.get(a.name, {}).items()
            }
            for a in self.agents
        }
        return SimulationResult(
            self.tick,
            agents,
            assumptions,
            list(self.change_log),
            self.initial_config,
            config_changes=list(self.config_changes),
            progress=progress,
            history=history,
        )


def slip_options(heading: Heading, move: Move) -> list[tuple[int, tuple[int, int] | None]]:
    """What ``move`` can do instead when it slips, facing ``heading``, as
    ``(quarter turns clockwise, (dx, dy) shift or None)``."""
    shifts = [h.delta for h in Heading]
    if move is Move.FORWARD:
        return [(0, d) for d in shifts if d != heading.delta] + [(0, None)]
    if move is Move.WAIT:
        return [(0, d) for d in shifts]
    meant = 3 if move is Move.TURN_LEFT else 1
    return [(t, None) for t in range(4) if t != meant] + [(meant, d) for d in shifts]


def default_agents(
    env: Environment,
    power_config: PowerConfig | None = None,
    heading: Heading = Heading.EAST,
    stale_weight: float = 0.05,
    stale_time: float = 200.0,
    vision: VisionConfig | None = None,
    motion: MotionConfig | None = None,
) -> list[Agent]:
    """One explorer per spawn. Explorers only know the grid's size."""
    if not env.spawns:
        raise ValueError("Environment has no agent spawn")
    return [
        ExplorerAgent(
            Pose(s.x, s.y, heading),
            env.width,
            env.height,
            power_config=power_config,
            name=f"agent{i}" if len(env.spawns) > 1 else "agent",
            stale_weight=stale_weight,
            stale_time=stale_time,
            vision=vision,
            motion=motion,
        )
        for i, s in enumerate(env.spawns)
    ]
