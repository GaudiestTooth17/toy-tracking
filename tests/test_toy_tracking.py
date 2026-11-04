from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from toy_tracking import (
    Move,
    AgentStatus,
    AssumptionTracker,
    Cell,
    Environment,
    Heading,
    Mode,
    Pose,
    PowerConfig,
    ScenarioConfig,
    Simulation,
    build_simulation,
    default_agents,
    default_tracker,
    look,
    look_gains,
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
    assert set(actions) == {Move.FORWARD}
    assert env.overlaps_goal(poses[-1].x, poses[-1].y)


def test_planner_turns_when_facing_away():
    env = make_env()
    actions, _ = plan_path(env, Pose(1, 3, Heading.WEST), PowerConfig())
    assert actions[:2] in (
        [Move.TURN_LEFT, Move.TURN_LEFT],
        [Move.TURN_RIGHT, Move.TURN_RIGHT],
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
        for action in (Move.FORWARD, Move.TURN_LEFT, Move.TURN_RIGHT):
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
        # It only ever stands on cells it has observed.
        body = agent.belief.region(agent.pose.x, agent.pose.y, 4, 4)
        assert not np.isin(body, [Cell.UNKNOWN, Cell.WALL]).any()
    assert agent.status is AgentStatus.REACHED_GOAL
    assert agent.stats.goal_seen_tick is not None
    assert agent.stats.goal_seen_tick <= agent.stats.ticks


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


def test_explorer_starts_knowing_only_its_footprint():
    env = make_env()
    agent = Simulation(env).agents[0]
    assert (agent.belief.region(1, 3, 4, 4) == Cell.EMPTY).all()
    assert int((agent.belief.grid != Cell.UNKNOWN).sum()) == 16
    assert not (agent.belief.grid == Cell.GOAL).any()


def test_look_stops_at_walls():
    env = make_env(walls=[(10, 3, 1, 2)])
    obs = look(env, Pose(1, 3, Heading.EAST), Heading.EAST, 4)
    seen = set(zip(obs.xs.tolist(), obs.ys.tolist()))
    # Rows 3-4 are blocked at x=10: the wall is seen, nothing behind it.
    assert (10, 3) in seen and (11, 3) not in seen
    assert (9, 4) in seen and (11, 4) not in seen
    # Rows 5-6 are open to the edge of the grid and see the goal.
    assert {(x, 5) for x in range(5, 20)} <= seen
    assert Cell.GOAL in obs.values.tolist()
    # Nothing outside the 4-wide beam.
    assert all(3 <= y <= 6 for _, y in seen)


def test_look_gains_match_brute_force():
    rng = np.random.default_rng(0)
    grid = rng.choice([Cell.EMPTY, Cell.WALL, Cell.UNKNOWN], size=(12, 15), p=[0.5, 0.15, 0.35])
    belief = Environment(grid)
    values = rng.random(grid.shape)
    gains = look_gains(belief, 4, values)

    def ray(x, y, d):
        # Sum values along the ray up to and including the first wall.
        dx, dy = d.delta
        n = 0.0
        while belief.in_bounds(x, y):
            n += values[y, x]
            if belief.grid[y, x] == Cell.WALL:
                break
            x, y = x + dx, y + dy
        return n

    for y in range(gains.shape[1]):
        for x in range(gains.shape[2]):
            starts = {
                Heading.EAST: [(x + 4, y + i) for i in range(4)],
                Heading.WEST: [(x - 1, y + i) for i in range(4)],
                Heading.SOUTH: [(x + i, y + 4) for i in range(4)],
                Heading.NORTH: [(x + i, y - 1) for i in range(4)],
            }
            for d, cells in starts.items():
                expected = sum(ray(cx, cy, d) for cx, cy in cells)
                assert gains[d, y, x] == pytest.approx(expected), (d, x, y)

    # Default values count unknown cells only.
    unknown = look_gains(belief, 4)
    weighted = look_gains(belief, 4, (grid == Cell.UNKNOWN).astype(float))
    assert np.array_equal(unknown, weighted)


def test_explorer_searches_then_goes_to_goal():
    # The goal is behind the agent and round a corner, so it must explore.
    env = make_env(width=30, height=20, spawn=(12, 1), goal=(1, 15), walls=[(0, 10, 20, 1)])
    sim = Simulation(env)
    agent = sim.agents[0]
    modes = []
    while sim.step():
        modes.append(agent.mode)
    assert agent.status is AgentStatus.REACHED_GOAL
    assert modes[0] is Mode.EXPLORE and modes[-1] is Mode.GO_TO_GOAL
    assert agent.stats.goal_seen_tick > 1
    assert agent.stats.bumps == 0


def test_explorer_stuck_when_goal_unreachable_without_rechecking():
    env = make_env(walls=[(10, 0, 1, 10)])
    sim = Simulation(env, agents=default_agents(env, stale_weight=0.0))
    result = sim.run()
    agent = sim.agents[0]
    assert agent.status is AgentStatus.STUCK
    assert agent.mode is Mode.EXPLORE
    assert agent.stats.goal_seen_tick is None
    # It explored its whole side of the wall but nothing beyond.
    assert (agent.belief.region(0, 0, 10, 10) != Cell.UNKNOWN).all()
    assert (agent.belief.region(11, 0, 9, 10) == Cell.UNKNOWN).all()
    assert result.agents[0].observed_fraction < 0.6


def test_explorer_keeps_rechecking_when_goal_unreachable():
    env = make_env(walls=[(10, 0, 1, 10)])
    sim = Simulation(env, agents=default_agents(env, PowerConfig(capacity=300)))
    sim.run()
    agent = sim.agents[0]
    assert agent.status is AgentStatus.OUT_OF_POWER
    assert (agent.belief.region(11, 0, 9, 10) == Cell.UNKNOWN).all()


def test_rechecks_stale_wall_and_finds_new_hole():
    # Only route to the goal is closed; the agent sees the wall, then a hole
    # opens in a part of the wall it has already seen.
    env = make_env(width=40, height=20, spawn=(2, 8), goal=(33, 8), walls=[(20, 0, 2, 20)])
    sim = Simulation(env, max_ticks=2000)
    agent = sim.agents[0]
    for _ in range(100):
        sim.step()
    assert (agent.belief.region(20, 8, 1, 6) == Cell.WALL).all()
    sim.environment.clear(20, 8, 2, 6)
    sim.run()
    assert agent.status is AgentStatus.REACHED_GOAL
    assert agent.stats.goal_seen_tick > 100


def test_cell_values_prefer_unseen_then_oldest():
    env = make_env()
    agent = default_agents(env, stale_weight=0.1, stale_time=10)[0]
    agent.last_seen[:] = -1
    agent.last_seen[0, 0] = 0
    agent.last_seen[0, 1] = 95
    agent.last_seen[0, 2] = 100
    agent.stats.ticks = 100
    v = agent.cell_values()
    assert v[5, 5] == 1.0
    assert v[0, 2] == 0.0
    assert 0 < v[0, 1] < v[0, 0] < 0.1
    assert v[0, 0] == pytest.approx(0.1, rel=1e-3)
    staleness = agent.staleness()
    assert staleness[5, 5] == 1.0 and staleness[0, 2] == 0.0
    assert np.allclose(v[0, :3], 0.1 * staleness[0, :3])


def test_replans_when_path_blocked_after_goal_seen():
    env = make_env(width=30, height=14, spawn=(1, 5), goal=(25, 5))
    sim = Simulation(env, tracker=default_tracker())  # facing east: sees the goal at once
    agent = sim.agents[0]
    sim.step()
    assert agent.mode is Mode.GO_TO_GOAL
    sim.environment.add_wall(14, 4, 2, 6)
    result = sim.run()
    assert agent.status is AgentStatus.REACHED_GOAL
    assert agent.stats.turns > 0
    assert (agent.belief.region(14, 4, 1, 6) == Cell.WALL).any()
    assert result.success
    assert result.assumptions["agent"]["planned_path_clear"]["first_broken_tick"] is not None


def test_scheduled_block_scenario():
    sim = build_simulation(ScenarioConfig(MAPS / "one_wall.bmp", block_at=10))
    result = sim.run()
    assert result.success
    assert any("blocked path" in c for c in result.changes)


# ------------------------------------------------------------------ assumptions


def test_tracker_records_first_break():
    env = make_env()
    tracker = AssumptionTracker()

    @tracker.assumption(threshold=0.5)
    def early(agent, environment):
        return 1.0 if agent.stats.ticks < 5 else 0.0

    sim = Simulation(env, tracker=tracker)
    sim.run()
    h = tracker.history["agent"]["early"]
    assert h.values[:4] == [1.0] * 4
    assert h.first_broken_tick == 5
    assert tracker.ever_broken("agent") == {"early": 5}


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


# ---------------------------------------------------------------------- editing


def test_brush_lays_walls_along_drag_without_gaps():
    from toy_tracking.editing import WallBrush

    env = make_env()
    brush = WallBrush(env, lambda x, y: False)
    assert brush.begin(6, 0)
    brush.drag_to(12, 0)  # jump several cells in one event
    brush.drag_to(12, 2)
    assert brush.end() == 9
    assert (env.region(6, 0, 7, 1) == Cell.WALL).all()
    assert (env.region(12, 0, 1, 3) == Cell.WALL).all()


def test_brush_mode_is_set_by_first_cell():
    from toy_tracking.editing import WallBrush

    env = make_env(walls=[(6, 0, 3, 1)])
    brush = WallBrush(env, lambda x, y: False)
    assert brush.begin(6, 0)  # starts on a wall: erase mode
    brush.drag_to(10, 0)  # (9, 0) and (10, 0) are empty and stay empty
    assert brush.end() == 3
    assert (env.region(6, 0, 5, 1) == Cell.EMPTY).all()


def test_brush_skips_protected_goal_and_out_of_bounds():
    from toy_tracking.editing import WallBrush

    env = make_env()
    protected = lambda x, y: x == 3
    brush = WallBrush(env, protected)
    assert not brush.begin(3, 0)
    assert not brush.begin(-1, 0)
    assert brush.begin(0, 1)
    brush.drag_to(-5, 1)  # leaves the grid
    brush.drag_to(19, 4)  # crosses the protected column and the goal
    assert brush.end() > 0
    assert (env.region(3, 0, 1, env.height) == Cell.EMPTY).all()
    assert (env.region(15, 3, 4, 4) == Cell.GOAL).all()
    assert env.get(0, 1) == Cell.WALL and env.get(19, 4) == Cell.WALL
