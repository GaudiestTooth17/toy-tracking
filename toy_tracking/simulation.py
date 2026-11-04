"""Simulation loop: executes agent actions against the true environment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .agent import Action, Agent, AgentStatus, AStarAgent, Heading, Pose, PowerConfig
from .assumptions import AssumptionTracker
from .environment import Environment

ChangeFn = Callable[["Simulation"], None]


@dataclass
class ScheduledChange:
    tick: int
    apply: ChangeFn
    description: str = ""


@dataclass
class AgentResult:
    name: str
    status: str
    power_used: float
    power_remaining: float
    moves: int
    turns: int
    waits: int
    bumps: int
    replans: int


@dataclass
class SimulationResult:
    ticks: int
    agents: list[AgentResult]
    # assumptions[agent_name][assumption_name] -> summary stats
    assumptions: dict[str, dict[str, dict]] = field(default_factory=dict)
    changes: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return all(a.status == AgentStatus.REACHED_GOAL.value for a in self.agents)


class Simulation:
    """Holds the original environment, the (modifiable) true environment,
    the agents and the assumption tracker.

    The original environment is never mutated. Modify ``sim.environment``
    directly, or with :meth:`schedule` to apply a change at a given tick.
    """

    def __init__(
        self,
        original: Environment,
        agents: list[Agent] | None = None,
        tracker: AssumptionTracker | None = None,
        environment: Environment | None = None,
        max_ticks: int = 10_000,
    ):
        self.original = original
        self.environment = environment if environment is not None else original.copy()
        self.agents = agents if agents is not None else default_agents(original)
        self.tracker = tracker or AssumptionTracker()
        self.max_ticks = max_ticks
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
            change.apply(self)
            self.change_log.append(f"tick {self.tick}: {change.description or 'change'}")

        for entity in list(self.environment.entities):
            entity.on_tick(self)

        for agent in self.agents:
            if agent.active:
                self._execute(agent, agent.decide(self.environment))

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

        if action is Action.FORWARD:
            target = agent.pose.apply(action)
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
                agent.on_blocked(self.environment)
        elif action in (Action.TURN_LEFT, Action.TURN_RIGHT):
            agent.pose = agent.pose.apply(action)
            agent.stats.turns += 1
        else:
            agent.stats.waits += 1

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
                status=a.status.value,
                power_used=round(a.stats.power_used, 6),
                power_remaining=round(a.power, 6),
                moves=a.stats.moves,
                turns=a.stats.turns,
                waits=a.stats.waits,
                bumps=a.stats.bumps,
                replans=a.stats.replans,
            )
            for a in self.agents
        ]
        thresholds = {a.name: a.threshold for a in self.tracker.assumptions}
        assumptions = {
            agent_name: {
                name: {
                    "min": h.minimum,
                    "mean": h.mean,
                    "final": h.latest,
                    "threshold": thresholds.get(name),
                    "first_broken_tick": h.first_broken_tick,
                    "broken_ticks": h.broken_ticks,
                }
                for name, h in per_agent.items()
            }
            for agent_name, per_agent in self.tracker.history.items()
        }
        return SimulationResult(self.tick, agents, assumptions, list(self.change_log))


def default_agents(
    env: Environment,
    power_config: PowerConfig | None = None,
    heading: Heading = Heading.EAST,
    sensor_range: int = 1,
) -> list[Agent]:
    """One A* agent per spawn, each believing the given environment."""
    if not env.spawns:
        raise ValueError("Environment has no agent spawn")
    return [
        AStarAgent(
            Pose(s.x, s.y, heading),
            belief=env,
            power_config=power_config,
            name=f"agent{i}" if len(env.spawns) > 1 else "agent",
            sensor_range=sensor_range,
        )
        for i, s in enumerate(env.spawns)
    ]
