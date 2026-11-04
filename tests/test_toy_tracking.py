from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from toy_tracking import (
    Action,
    AgentStatus,
    AssumptionTracker,
    Cell,
    Environment,
    Heading,
    Pose,
    PowerConfig,
    ScenarioConfig,
    Simulation,
    build_simulation,
    default_agents,
    plan_path,
    run_batch,
    write_csv,
)
from toy_tracking.agent import _l1_distance_transform

MAPS = Path(__file__).resolve().parent.parent / "maps"
WHITE, BLACK, GREEN, BLUE = (255, 255, 255), (0, 0, 0), (0, 255, 0), (0, 0, 255)


def make_env(width=20, height=10, spawn=(1, 3), goal=(15, 3), walls=()):
    img = Image.new("RGB", (width, height), WHITE)
    px = img.load()
    for x, y, w, h in walls:
        for i in range(x, x + w):
            for j in range(y, y + h):
                px[i, j] = BLACK
    for i in range(4):
        for j in range(4):
            px[spawn[0] + i, spawn[1] + j] = BLUE
            px[goal[0] + i, goal[1] + j] = GREEN
    return Environment.from_image(img)


# ------------------------------------------------------------------ environment


def test_example_maps_load():
    for name in ("one_wall", "turns"):
        env = Environment.from_bmp(MAPS / f"{name}.bmp")
        assert len(env.spawns) == 1
        assert env.goal_cells().size > 0


def test_spawn_must_be_4x4():
    img = Image.new("RGB", (10, 10), WHITE)
    for i in range(3):
        for j in range(4):
            img.putpixel((i, j), BLUE)
    with pytest.raises(ValueError, match="4x4"):
        Environment.from_image(img)


def test_unknown_colour_rejected():
    img = Image.new("RGB", (10, 10), WHITE)
    img.putpixel((3, 3), (255, 0, 0))
    with pytest.raises(ValueError, match="Unrecognised"):
        Environment.from_image(img)


def test_spawn_pixels_become_empty():
    env = make_env()
    assert env.spawns[0].x == 1 and env.spawns[0].y == 3
    assert (env.region(1, 3, 4, 4) == Cell.EMPTY).all()


def test_free_positions_matches_footprint_free():
    env = make_env(walls=[(8, 0, 1, 6), (3, 8, 5, 1)])
    mask = env.free_positions()
    for y in range(env.height):
        for x in range(env.width):
            in_mask = y < mask.shape[0] and x < mask.shape[1] and mask[y, x]
            assert in_mask == env.footprint_free(x, y)


def test_modification_and_copy():
    env = make_env()
    copy = env.copy()
    v = env.version
    env.add_wall(10, 0, 1, 10)
    assert env.version > v
    assert env.get(10, 5) == Cell.WALL
    assert copy.get(10, 5) == Cell.EMPTY
    assert len(env.diff(copy)) == 10


def test_distance_transform_exact():
    rng = np.random.default_rng(1)
    mask = rng.random((9, 13)) < 0.05
    mask[4, 6] = True
    dist = _l1_distance_transform(mask)
    ys, xs = np.nonzero(mask)
    for y in range(9):
        for x in range(13):
            assert dist[y, x] == min(abs(y - yy) + abs(x - xx) for yy, xx in zip(ys, xs))


# ---------------------------------------------------------------------- planner


def test_straight_path_has_no_turns():
    env = make_env()
    actions, poses = plan_path(env, Pose(1, 3, Heading.EAST), PowerConfig())
    assert set(actions) == {Action.FORWARD}
    assert env.overlaps_goal(poses[-1].x, poses[-1].y)


def test_planner_turns_when_facing_away():
    env = make_env()
    actions, _ = plan_path(env, Pose(1, 3, Heading.WEST), PowerConfig())
    assert actions[:2] in (
        [Action.TURN_LEFT, Action.TURN_LEFT],
        [Action.TURN_RIGHT, Action.TURN_RIGHT],
    )


def _uniform_cost(env, start, cfg):
    """Reference Dijkstra over (x, y, heading) without a heuristic."""
    import heapq

    free, goals = env.free_positions(), env.goal_positions()
    best, heap = {start: 0.0}, [(0.0, 0, start)]
    n = 1
    while heap:
        g, _, pose = heapq.heappop(heap)
        if goals[pose.y, pose.x]:
            return g
        if g > best[pose]:
            continue
        for action in (Action.FORWARD, Action.TURN_LEFT, Action.TURN_RIGHT):
            nxt = pose.apply(action)
            if 0 <= nxt.y < free.shape[0] and 0 <= nxt.x < free.shape[1] and free[nxt.y, nxt.x]:
                ng = g + cfg.action_cost(action)
                if ng < best.get(nxt, float("inf")):
                    best[nxt] = ng
                    heapq.heappush(heap, (ng, n, nxt))
                    n += 1
    return None


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("per_turn", [0.0, 0.5, 5.0])
def test_planner_is_power_optimal(seed, per_turn):
    rng = np.random.default_rng(seed)
    walls = [
        (int(rng.integers(0, 28)), int(rng.integers(0, 18)), int(rng.integers(1, 3)), int(rng.integers(1, 8)))
        for _ in range(10)
    ]
    env = make_env(width=30, height=20, spawn=(1, 1), goal=(25, 15))
    for x, y, w, h in walls:
        mask = env.region(x, y, w, h) != Cell.GOAL
        env.region(x, y, w, h)[mask] = Cell.WALL
    env.clear(1, 1, 4, 4)
    cfg = PowerConfig(per_turn=per_turn)
    start = Pose(1, 1, Heading.EAST)
    result = plan_path(env, start, cfg)
    reference = _uniform_cost(env, start, cfg)
    if reference is None:
        assert result is None
    else:
        assert sum(cfg.action_cost(a) for a in result[0]) == pytest.approx(reference)


def test_unreachable_returns_none():
    env = make_env(walls=[(10, 0, 1, 10)])
    assert plan_path(env, Pose(1, 3, Heading.EAST), PowerConfig()) is None


# ------------------------------------------------------------------- simulation


@pytest.mark.parametrize("name", ["one_wall", "turns"])
def test_reaches_goal_and_never_enters_walls(name):
    env = Environment.from_bmp(MAPS / f"{name}.bmp")
    sim = Simulation(env)
    agent = sim.agents[0]
    while sim.step():
        assert env.footprint_free(agent.pose.x, agent.pose.y)
    assert agent.status is AgentStatus.REACHED_GOAL


def test_power_accounting():
    cfg = PowerConfig(capacity=500, per_tick=0.25, per_move=2.0, per_turn=3.0)
    env = Environment.from_bmp(MAPS / "turns.bmp")
    sim = Simulation(env, agents=default_agents(env, cfg))
    sim.run()
    a = sim.agents[0]
    expected = a.stats.ticks * 0.25 + a.stats.moves * 2.0 + a.stats.turns * 3.0
    assert a.stats.power_used == pytest.approx(expected)
    assert a.power == pytest.approx(500 - expected)
    assert a.stats.turns >= 4


def test_runs_out_of_power():
    env = Environment.from_bmp(MAPS / "one_wall.bmp")
    sim = Simulation(env, agents=default_agents(env, PowerConfig(capacity=10)))
    sim.run()
    assert sim.agents[0].status is AgentStatus.OUT_OF_POWER
    assert sim.agents[0].power == 0


def test_agent_believes_original_and_replans():
    env = make_env(width=30, height=14, spawn=(1, 5), goal=(25, 5))
    sim = Simulation(env)
    # Block the straight route in the true world only.
    sim.environment.add_wall(14, 4, 2, 6)
    agent = sim.agents[0]
    result = sim.run()
    assert agent.status is AgentStatus.REACHED_GOAL
    assert agent.stats.replans >= 2
    assert agent.stats.turns > 0
    assert (agent.belief.region(14, 4, 1, 6) == Cell.WALL).any()
    assert (sim.original.region(14, 4, 2, 6) == Cell.EMPTY).all()
    assert result.success


def test_scheduled_change_and_blocked_path_scenario():
    sim = build_simulation(
        ScenarioConfig(MAPS / "one_wall.bmp", block_at=10), tracker=None
    )
    result = sim.run()
    assert result.success
    assert any("block" in c for c in result.changes)
    stats = result.assumptions["agent"]["planned_path_clear"]
    assert stats["first_broken_tick"] is not None


# ------------------------------------------------------------------ assumptions


def test_tracker_records_first_break():
    env = make_env()
    tracker = AssumptionTracker()

    @tracker.assumption(threshold=0.5)
    def far_from_goal(agent, environment):
        return 1.0 if agent.pose.x < 8 else 0.0

    sim = Simulation(env, tracker=tracker)
    sim.run()
    h = tracker.history["agent"]["far_from_goal"]
    assert h.first_broken_tick == 7  # moved from x=1 to x=8 after 7 ticks
    assert tracker.ever_broken("agent") == {"far_from_goal": 7}


def test_tracker_rejects_out_of_range():
    tracker = AssumptionTracker()
    tracker.add("bad", lambda a, e: 2.0)
    sim = Simulation(make_env(), tracker=tracker)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        sim.step()


# ------------------------------------------------------------------------ batch


def test_batch_is_reproducible(tmp_path):
    config = ScenarioConfig(MAPS / "one_wall.bmp", random_walls=4)
    make = lambda i, rng: build_simulation(config, rng)
    a = run_batch(make, 5, seed=3)
    b = run_batch(make, 5, seed=3)
    assert [r.ticks for r in a] == [r.ticks for r in b]
    assert [r.changes for r in a] == [r.changes for r in b]
    out = tmp_path / "results.csv"
    write_csv(a, out)
    assert len(out.read_text().splitlines()) == 6
