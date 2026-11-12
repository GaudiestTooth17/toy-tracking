"""Simulation loop: executes agent actions against the true environment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .agent import Action, Agent, AgentStatus, ExplorerAgent, Heading, Move, Pose, PowerConfig
import numpy as np

from .assumptions import AssumptionSummary, AssumptionTracker
from .dynamics import MovingBody
from .environment import Environment
from .sensing import look, touch
from .vision import VisionConfig

if TYPE_CHECKING:
    from .scenarios import ScenarioConfig

# May return a string describing what it did, which is added to the change log.
ChangeFn = Callable[["Simulation"], str | None]


@dataclass
class ScheduledChange:
    tick: int
    apply: ChangeFn
    description: str = ""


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

    @property
    def success(self) -> bool:
        return self.status is AgentStatus.REACHED_GOAL


@dataclass
class SimulationResult:
    ticks: int
    agents: list[AgentResult]
    # assumptions[agent_name][assumption_name]
    assumptions: dict[str, dict[str, AssumptionSummary]] = field(default_factory=dict)
    changes: list[str] = field(default_factory=list)
    # The settings the run was built from, if it was built from a ScenarioConfig.
    config: ScenarioConfig | None = None
    # The batch seed, if it was run by run_batch. See batch.run_rng.
    seed: int | None = None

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
    drives sensor malfunctions, if the agents' vision has any.
    """

    def __init__(
        self,
        original: Environment,
        agents: list[Agent] | None = None,
        tracker: AssumptionTracker | None = None,
        environment: Environment | None = None,
        max_ticks: int = 10_000,
        config: ScenarioConfig | None = None,
        bodies: list[MovingBody] | None = None,
        sensor_rng: np.random.Generator | None = None,
    ):
        self.original = original
        self.environment = environment if environment is not None else original.copy()
        self.agents = agents if agents is not None else default_agents(original)
        self.tracker = tracker or AssumptionTracker()
        self.max_ticks = max_ticks
        self.config = config
        self.bodies = list(bodies or [])
        self.sensor_rng = sensor_rng if sensor_rng is not None else np.random.default_rng()
        self.tick = 0
        self.scheduled: list[ScheduledChange] = []
        self.change_log: list[str] = []

    def schedule(self, tick: int, apply: ChangeFn, description: str = "") -> None:
        self.scheduled.append(ScheduledChange(tick, apply, description))

    @property
    def done(self) -> bool:
        return self.tick >= self.max_ticks or not any(a.active for a in self.agents)

    def step(self) -> bool:
        """Advance one tick. Returns False once the simulation is over."""
        if self.done:
            return False

        for change in [c for c in self.scheduled if c.tick == self.tick]:
            detail = change.apply(self)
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

        if move is Move.FORWARD:
            target = agent.pose.apply(move)
            if self._can_occupy(agent, target):
                agent.pose = target
                agent.stats.moves += 1
                for entity in self.environment.entities_overlapping(
                    target.x, target.y, agent.size, agent.size
                ):
                    entity.on_agent_enter(agent, self)
            else:
                # Didn't move forward, so only the tick is charged.
                cost = cfg.per_tick
                agent.stats.bumps += 1
                agent.observe(touch(self.environment, agent.pose, agent.size))
                agent.on_blocked()
        elif move in (Move.TURN_LEFT, Move.TURN_RIGHT):
            agent.pose = agent.pose.apply(move)
            agent.stats.turns += 1
        else:
            agent.stats.waits += 1

        agent.look = action.look
        agent.observe(
            look(self.environment, agent.pose, action.look, agent.size, agent.vision, self.sensor_rng)
        )

        agent.power -= cost
        agent.stats.power_used += cost

        if self.environment.overlaps_goal(agent.pose.x, agent.pose.y, agent.size):
            agent.status = AgentStatus.REACHED_GOAL
        elif agent.power <= 0:
            agent.power = 0.0
            agent.status = AgentStatus.OUT_OF_POWER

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
            )
            for a in self.agents
        ]
        thresholds = {a.name: a.threshold for a in self.tracker.assumptions}
        assumptions = {
            a.name: {
                name: AssumptionSummary(
                    min=h.minimum,
                    mean=h.mean,
                    final=h.latest,
                    threshold=thresholds.get(name),
                    first_broken_tick=h.first_broken_tick,
                    broken_ticks=h.broken_ticks,
                )
                for name, h in self.tracker.history.get(a.name, {}).items()
            }
            for a in self.agents
        }
        return SimulationResult(
            self.tick, agents, assumptions, list(self.change_log), self.config
        )


def default_agents(
    env: Environment,
    power_config: PowerConfig | None = None,
    heading: Heading = Heading.EAST,
    stale_weight: float = 0.05,
    stale_time: float = 200.0,
    vision: VisionConfig | None = None,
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
        )
        for i, s in enumerate(env.spawns)
    ]
