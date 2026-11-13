from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from toy_tracking import (
    AgentResult,
    AssumptionSummary,
    Dataset,
    SimulationResult,
    Move,
    AgentStatus,
    AlignmentTracker,
    ProgressSummary,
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
    load_dataset,
    run_rng,
    summarize,
    VisionConfig,
)
from toy_tracking.agent import _l1_distance_transform
from toy_tracking.vision import ray_length, stencils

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


def _reference_cost(env, start, power, blocking=None):
    """Plain Dijkstra over (x, y, heading) to the cheapest goal-touching
    pose, or None if there is none reachable."""
    import heapq

    free, goals = env.free_positions(4, blocking), env.goal_positions(4)
    best, heap, n = {start: 0.0}, [(0.0, 0, start)], 1
    while heap:
        g, _, pose = heapq.heappop(heap)
        if g > best[pose]:
            continue
        if goals[pose.y, pose.x]:
            return g
        for move in (Move.FORWARD, Move.TURN_LEFT, Move.TURN_RIGHT):
            nxt = pose.apply(move)
            if 0 <= nxt.y < free.shape[0] and 0 <= nxt.x < free.shape[1] and (
                free[nxt.y, nxt.x] or (nxt.x, nxt.y) == (start.x, start.y)
            ):
                ng = g + power.action_cost(move)
                if ng < best.get(nxt, float("inf")):
                    best[nxt] = ng
                    heapq.heappush(heap, (ng, n, nxt))
                    n += 1
    return None


@pytest.mark.parametrize("seed", range(12))
def test_plan_path_matches_a_reference_search(seed):
    rng = np.random.default_rng(seed)
    h, w = (int(v) for v in rng.integers(14, 32, size=2))
    p = [[0.85, 0.1, 0.05], [0.6, 0.3, 0.1], [0.7, 0.05, 0.25]][seed % 3]
    grid = rng.choice([Cell.EMPTY, Cell.WALL, Cell.UNKNOWN], size=(h, w), p=p).astype(np.uint8)
    gx, gy = int(rng.integers(0, w - 3)), int(rng.integers(0, h - 3))
    grid[gy : gy + 4, gx : gx + 4] = Cell.GOAL
    env = Environment(grid)
    blocking = [None, frozenset({Cell.WALL}), frozenset({Cell.WALL, Cell.UNKNOWN})][seed % 3]
    free = env.free_positions(4, blocking)
    ys, xs = np.nonzero(free)
    power = PowerConfig(
        per_tick=[0.0, 0.1][seed % 2], per_move=[1.0, 0.0, 2.5][seed % 3], per_turn=[0.5, 0.0, 3.0][seed % 3]
    )
    for k in rng.choice(len(ys), size=min(6, len(ys)), replace=False):
        start = Pose(int(xs[k]), int(ys[k]), Heading(int(rng.integers(4))))
        expected = _reference_cost(env, start, power, blocking)
        result = plan_path(env, start, power, 4, blocking)
        if expected is None:
            assert result is None
            continue
        moves, poses = result
        pose = start
        for move, after in zip(moves, poses):
            pose = pose.apply(move)
            assert pose == after and (free[pose.y, pose.x] or (pose.x, pose.y) == (start.x, start.y))
        assert env.goal_positions(4)[pose.y, pose.x]
        assert sum(power.action_cost(m) for m in moves) == pytest.approx(expected)


def test_plan_path_handles_zero_costs_and_unreachable_goals():
    env = make_env(width=30, height=12, spawn=(1, 4), goal=(22, 4))
    start = Pose(1, 4, Heading.EAST)
    free = PowerConfig(per_tick=0.0, per_move=0.0, per_turn=0.0)
    moves, _ = plan_path(env, start, free)
    assert moves  # found, without looping on a limit that never grows
    walled = env.copy()
    walled.fill_rect(20, 2, 1, 8, Cell.WALL)
    walled.fill_rect(20, 2, 8, 1, Cell.WALL)
    walled.fill_rect(20, 9, 8, 1, Cell.WALL)
    walled.fill_rect(27, 2, 1, 8, Cell.WALL)
    assert plan_path(walled, start, free) is None
    assert plan_path(walled, start, PowerConfig()) is None


def test_pose_graph_matches_one_built_from_scratch():
    from scipy.sparse import csr_array
    from scipy.sparse.csgraph import shortest_path

    from toy_tracking.agent import _pose_graph, _pose_index

    def from_scratch(free, power):
        rows, cols = free.shape
        src, dst, cost = [], [], []
        for y, x in zip(*np.nonzero(free)):
            for heading in Heading:
                here = Pose(int(x), int(y), heading)
                for move in (Move.FORWARD, Move.TURN_LEFT, Move.TURN_RIGHT):
                    nxt = here.apply(move)
                    if 0 <= nxt.y < rows and 0 <= nxt.x < cols and free[nxt.y, nxt.x]:
                        src.append(_pose_index(here, rows, cols))
                        dst.append(_pose_index(nxt, rows, cols))
                        cost.append(power.action_cost(move))
        n = 4 * rows * cols
        return csr_array((cost, (src, dst)), shape=(n, n))

    rng = np.random.default_rng(0)
    for trial in range(15):
        h, w = (int(v) for v in rng.integers(6, 20, size=2))
        free = rng.random((h, w)) < [0.5, 0.8, 0.95][trial % 3]
        power = PowerConfig(per_tick=[0.0, 0.1][trial % 2], per_move=[0.0, 1.0, 2.5][trial % 3], per_turn=[0.0, 0.5, 3.0][trial % 3])
        ys, xs = np.nonzero(free)
        k = int(rng.integers(len(ys)))
        source = _pose_index(Pose(int(xs[k]), int(ys[k]), Heading(int(rng.integers(4)))), h, w)
        cached = shortest_path(_pose_graph(free, power), method="D", indices=source)
        scratch = shortest_path(from_scratch(free, power), method="D", indices=source)
        assert np.array_equal(cached, scratch), trial


def test_pose_graph_cache_is_unchanged_by_use():
    from toy_tracking.agent import _pose_graph, _pose_lattice

    rng = np.random.default_rng(1)
    first, second = rng.random((20, 25)) < 0.8, rng.random((20, 25)) < 0.5
    before = _pose_graph(first, PowerConfig()).data.copy()
    _pose_graph(second, PowerConfig())
    assert np.array_equal(_pose_graph(first, PowerConfig()).data, before)
    indices, indptr, cost, _, _ = _pose_lattice(20, 25, 0.6, 1.1)
    with pytest.raises(ValueError):
        cost[0] = 99.0  # shared between calls, so it can't be modified


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(
    "costs", [(0.1, 1.0, 0.5), (0.0, 1.0, 5.0), (0.0, 0.0, 0.0)], ids=["default", "pricey-turns", "free"]
)
def test_exploration_planner_picks_the_best_target(seed, costs):
    import heapq

    from toy_tracking import plan_exploration

    rng = np.random.default_rng(seed)
    grid = rng.choice([Cell.EMPTY, Cell.WALL, Cell.UNKNOWN], size=(18, 24), p=[0.85, 0.04, 0.11])
    belief = Environment(grid.astype(np.uint8))
    free = belief.free_positions(4, frozenset({Cell.WALL, Cell.UNKNOWN}))
    ys, xs = np.nonzero(free)
    k = int(rng.integers(len(ys)))
    start = Pose(int(xs[k]), int(ys[k]), Heading(int(rng.integers(4))))
    power = PowerConfig(per_tick=costs[0], per_move=costs[1], per_turn=costs[2])
    gain = look_gains(belief, 4).max(axis=0)

    # Reference: plain Dijkstra over every reachable pose.
    best, heap, n = {start: 0.0}, [(0.0, 0, start)], 1
    while heap:
        g, _, pose = heapq.heappop(heap)
        if g > best[pose]:
            continue
        for move in (Move.FORWARD, Move.TURN_LEFT, Move.TURN_RIGHT):
            nxt = pose.apply(move)
            if 0 <= nxt.y < free.shape[0] and 0 <= nxt.x < free.shape[1] and free[nxt.y, nxt.x]:
                ng = g + power.action_cost(move)
                if ng < best.get(nxt, float("inf")):
                    best[nxt] = ng
                    heapq.heappush(heap, (ng, n, nxt))
                    n += 1
    top = max(gain[p.y, p.x] / (g + 5.0) for p, g in best.items())

    moves, poses = plan_exploration(belief, start, power, gain, 4, 5.0)
    pose = start
    for move, expected in zip(moves, poses):
        pose = pose.apply(move)
        assert pose == expected and free[pose.y, pose.x]
    spent = sum(power.action_cost(m) for m in moves)
    assert spent == pytest.approx(best[pose])  # a cheapest way there
    assert gain[pose.y, pose.x] / (spent + 5.0) == pytest.approx(top)  # the best target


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


# ---------------------------------------------------------------- moving things


def _corridor(width=20, height=7):
    grid = np.full((height, width), Cell.EMPTY, dtype=np.uint8)
    grid[0, :] = grid[-1, :] = Cell.WALL
    grid[:, 0] = grid[:, -1] = Cell.WALL
    return Environment(grid)


def test_connected_components_ignore_corners():
    from toy_tracking.environment import connected_components

    mask = np.zeros((5, 5), bool)
    mask[0, 0] = mask[1, 1] = True  # touch at a corner only
    mask[3, 1:4] = mask[4, 3] = True  # joined through edges
    sizes = sorted(len(g) for g in connected_components(mask))
    assert sizes == [1, 1, 4]


def test_moving_wall_bounces_off_walls_without_passing_through():
    from toy_tracking.dynamics import MovingBody

    env = _corridor()
    env.set(5, 3, Cell.WALL)
    body = MovingBody([(3, 5)], vx=3.0, vy=0.0, kind=Cell.WALL, bounce_off_agents=True)
    xs = []
    for _ in range(12):
        body.move(env, [])
        xs.append(int(body.cells[0, 1]))
    # Fast enough to cross the corridor in a few ticks, but it can't skip a
    # cell: it reaches the right wall, bounces, and comes back.
    assert max(xs) == 18 and min(xs[3:]) < 18
    assert all(1 <= x <= 18 for x in xs)
    assert (env.grid == Cell.WALL).sum() == (_corridor().grid == Cell.WALL).sum() + 1


def test_moving_wall_bounces_off_agents_and_goal():
    from toy_tracking.dynamics import MovingBody

    env = make_env(width=30, height=12, spawn=(20, 4), goal=(2, 4))
    sim = Simulation(env)
    agent = sim.agents[0]
    body = MovingBody([(5, 12), (6, 12)], vx=1.0, vy=0.0, kind=Cell.WALL, bounce_off_agents=True)
    sim.environment.fill_rect(12, 5, 1, 2, Cell.WALL)
    for _ in range(40):
        body.move(sim.environment, [agent])
        x = int(body.cells[0, 1])
        assert x < agent.pose.x  # never enters the agent
        assert x > 5  # never enters the goal (x 2..5)


def test_goal_touching_an_agent_reaches_it():
    from toy_tracking import Agent, Action, Move
    from toy_tracking.dynamics import MovingBody

    class Waiter(Agent):
        def decide(self):
            return Action(Move.WAIT, self.pose.heading)

    env = make_env(width=30, height=10, spawn=(20, 3), goal=(4, 3))
    agent = Waiter(Pose(20, 3, Heading.WEST))
    goal = MovingBody(np.argwhere(env.grid == Cell.GOAL), 1.0, 0.0, Cell.GOAL, bounce_off_agents=False)
    sim = Simulation(env, agents=[agent], bodies=[goal])
    result = sim.run()
    assert result.success and result.ticks < 20


def test_moving_walls_choose_whole_walls_off_the_boundary():
    from toy_tracking.dynamics import moving_walls

    env = Environment.from_bmp(MAPS / "big.bmp")
    for fraction in (0.0, 0.3, 0.5, 1.0):
        bodies, _ = moving_walls(env, np.random.default_rng(3), fraction, 0.5)
        moved = sum(len(b.cells) for b in bodies)
        assert moved <= fraction * (env.grid == Cell.WALL).sum()
        for b in bodies:
            assert b.kind == Cell.WALL and np.hypot(b.vx, b.vy) == pytest.approx(0.5)
    assert sum(len(b.cells) for b in moving_walls(env, np.random.default_rng(3), 1.0, 0.5)[0]) == 1066

    # The boundary never moves, nor walls touching it.
    framed = Environment.from_bmp(MAPS / "turns.bmp")
    assert moving_walls(framed, np.random.default_rng(0), 1.0, 0.5)[0] == []


def test_moving_things_keep_their_cells():
    config = ScenarioConfig(MAPS / "big.bmp", moving_walls=0.5, wall_speed=0.7, goal_speed=0.6, max_ticks=60)
    sim = build_simulation(config, np.random.default_rng(0))
    walls = (sim.environment.grid == Cell.WALL).sum()
    start = sim.environment.grid.copy()
    sim.run()
    assert (sim.environment.grid == Cell.WALL).sum() == walls
    assert (sim.environment.grid == Cell.GOAL).sum() == 16
    assert not np.array_equal(sim.environment.grid, start)
    assert any("walls moving" in c for c in sim.change_log)


def test_explorer_catches_a_moving_goal():
    config = ScenarioConfig(MAPS / "one_wall.bmp", goal_speed=0.5)
    result = build_simulation(config, np.random.default_rng(0)).run()
    assert result.success


# ---------------------------------------------------------------- sensor noise


def test_noise_free_sensor_reads_the_truth():
    env = make_env(walls=[(10, 3, 1, 2)])
    pose = Pose(1, 3, Heading.EAST)
    exact = look(env, pose, Heading.EAST, 4)
    noisy = look(env, pose, Heading.EAST, 4, VisionConfig(sensor_malf_prob=0.0), np.random.default_rng(0))
    assert np.array_equal(exact.xs, noisy.xs) and np.array_equal(exact.values, noisy.values)


def test_misread_empty_cells_block_like_walls():
    env = Environment(np.full((10, 20), Cell.EMPTY, dtype=np.uint8))
    obs = look(env, Pose(1, 3, Heading.EAST), Heading.EAST, 4, VisionConfig(sensor_malf_prob=1.0))
    # Every first cell reads as a wall, which stops its ray.
    assert sorted(zip(obs.xs.tolist(), obs.ys.tolist())) == [(5, y) for y in range(3, 7)]
    assert (obs.values == Cell.WALL).all()


def test_rays_past_a_misread_wall_report_empty_space():
    grid = np.full((10, 20), Cell.EMPTY, dtype=np.uint8)
    grid[3:7, 5] = Cell.WALL  # right in front of the agent
    grid[4, 9] = Cell.WALL
    grid[5, 12] = Cell.GOAL
    env = Environment(grid)
    obs = look(env, Pose(1, 3, Heading.EAST), Heading.EAST, 4, VisionConfig(sensor_malf_prob=1.0))
    read = {(x, y): v for x, y, v in zip(obs.xs.tolist(), obs.ys.tolist(), obs.values.tolist())}
    assert all(read[(5, y)] == Cell.EMPTY for y in range(3, 7))  # walls misread
    # The rays carry on to the edge and everything behind reads as empty,
    # including the real wall and goal there.
    assert all(read[(x, y)] == Cell.EMPTY for x in range(6, 20) for y in range(3, 7))


def test_each_cell_is_read_once_per_look():
    env = Environment.from_bmp(MAPS / "turns.bmp")
    vision = VisionConfig(120, 12, sensor_malf_prob=0.3)
    rng = np.random.default_rng(5)
    for heading in Heading:
        obs = look(env, Pose(4, 4, heading), heading, 4, vision, rng)
        assert len(set(zip(obs.xs.tolist(), obs.ys.tolist()))) == len(obs)
    wrong = 0
    total = 0
    for _ in range(50):
        obs = look(env, Pose(10, 4, Heading.SOUTH), Heading.SOUTH, 4, vision, rng)
        truth = env.grid[obs.ys, obs.xs]
        total += len(obs)
        wrong += int((obs.values != truth).sum())
    assert 0.15 < wrong / total < 0.6  # roughly the malfunction rate


def test_misreads_get_rarer_the_more_often_a_cell_is_read():
    # One row of empty cells in front of the body: the first cell in front
    # is read on every look, whatever happened to the others.
    env = make_env(width=30, height=10, spawn=(1, 3), goal=(25, 3))
    pose, vision, rng = Pose(1, 3, Heading.EAST), VisionConfig(sensor_malf_prob=0.5), np.random.default_rng(2)
    for k in (1, 2, 3):
        times_read = np.full(env.grid.shape, k - 1)
        misread = sum(
            look(env, pose, Heading.EAST, 4, vision, rng, times_read).values[0] == Cell.WALL
            for _ in range(4000)
        )
        assert misread / 4000 == pytest.approx(0.5**k, abs=0.03)
    # p = 1 always misreads, however often the cell has been read.
    certain = VisionConfig(sensor_malf_prob=1.0)
    obs = look(env, pose, Heading.EAST, 4, certain, rng, np.full(env.grid.shape, 9))
    assert obs.values[0] == Cell.WALL


def test_simulation_counts_sensor_reads_and_footprint_is_always_right():
    env = make_env(width=30, height=10, spawn=(1, 3), goal=(25, 3))
    sim = Simulation(env, sensor_rng=np.random.default_rng(0))
    agent = sim.agents[0]
    agent.vision = VisionConfig(sensor_malf_prob=1.0)  # every reading is wrong
    assert agent.times_observed.shape == env.grid.shape and not agent.times_observed.any()
    for _ in range(5):
        before = agent.times_observed.copy()
        sim.step()
        seen = agent.last_observation
        assert (agent.times_observed - before)[seen.ys, seen.xs].tolist() == [1] * len(seen)
        assert (agent.times_observed - before).sum() == len(seen)  # nothing else counted
        p = agent.pose
        body = np.s_[p.y : p.y + agent.size, p.x : p.x + agent.size]
        assert (agent.belief.grid[body] == env.grid[body]).all()

    # However wrong its belief about where it stands, the next tick puts it
    # right, whether it moved or not.
    sim = Simulation(env)
    agent = sim.agents[0]
    for _ in range(20):
        p = agent.pose
        agent.belief.fill_rect(p.x, p.y, agent.size, agent.size, Cell.WALL)
        sim.step()
        p = agent.pose
        body = np.s_[p.y : p.y + agent.size, p.x : p.x + agent.size]
        assert (agent.belief.grid[body] == env.grid[body]).all()
    assert agent.pose.x > 1  # it did move


def test_cells_past_a_missed_wall_are_believed_empty_but_not_counted():
    from toy_tracking.agent import Action

    # A wall 6 cells in front of the agent, then open space.
    env = make_env(width=30, height=10, spawn=(1, 3), goal=(25, 3), walls=[(10, 3, 1, 4)])
    sim = Simulation(env, sensor_rng=np.random.default_rng(0))
    agent = sim.agents[0]
    agent.vision = VisionConfig(sensor_malf_prob=0.5)
    # Every cell has been read many times, so only the wall, read for the
    # first time, is likely to be misread.
    agent.times_observed[:] = 60
    agent.times_observed[3:7, 10] = 0
    rows = np.s_[3:7]
    for _ in range(50):
        before = agent.times_observed.copy()
        sim._execute(agent, Action(Move.WAIT, Heading.EAST))
        seen = agent.last_observation
        if (seen.xs > 10).any():
            break
    else:
        pytest.fail("the wall was never misread")
    past = seen.xs > 10
    assert (seen.values[past] == Cell.EMPTY).all() and not seen.read[past].any()
    assert (agent.belief.grid[seen.ys[past], seen.xs[past]] == Cell.EMPTY).all()  # believed
    added = agent.times_observed - before
    assert not added[rows, 11:].any()  # not counted
    assert (added[rows, 5:10] == 1).all()  # cells really read are counted
    missed = seen.ys[(seen.xs == 10) & (seen.values == Cell.EMPTY)]
    assert len(missed) and (added[missed, 10] == 1).all()  # and so is the missed wall


# ---------------------------------------------------------------- live settings


def _scenario(tmp_path=None, **kw):
    kw.setdefault("max_ticks", 400)
    return build_simulation(ScenarioConfig(MAPS / "big.bmp", **kw), np.random.default_rng(0))


def test_live_settings_take_effect():
    sim = _scenario(vision=VisionConfig(60, 10))
    for _ in range(30):
        sim.step()
    agent = sim.agents[0]
    power_left = agent.power
    update = sim.update_config(
        {"power.capacity": 50, "power.per_move": 2, "stale_time": 50, "vision.max_range": 6, "max_ticks": 77}
    )
    assert set(update.applied) == {"power.capacity", "power.per_move", "stale_time", "vision.max_range", "max_ticks"}
    assert agent.power == power_left  # capacity doesn't refill or drain the battery
    assert agent.power_config.per_move == 2 and agent.power_config.capacity == 50
    assert agent.stale_time == 50 and agent.vision == VisionConfig(60, 6)
    assert agent._gain_tracker.vision == VisionConfig(60, 6)  # started over for the new view
    assert sim.max_ticks == 77 and sim.config.max_ticks == 77
    assert sim.initial_config.max_ticks == 400
    sim.update_config({"vision.fov_degrees": 0})
    assert agent._gain_tracker is None  # straight beams don't need it
    assert any("settings: power.per_move: 1 -> 2" in c or "power.per_move: 1.0 -> 2" in c for c in sim.change_log)


def test_restart_only_settings_wait_for_a_restart():
    sim = _scenario()
    update = sim.update_config(heading="north", random_walls=5)
    assert update.applied == [] and set(update.deferred) == {"heading", "random_walls"}
    assert sim.config.heading is Heading.NORTH and sim.agents[0].pose.heading is Heading.EAST


def test_invalid_settings_change_nothing():
    sim = _scenario()
    before = sim.config
    for bad in [{"vision.fov_degrees": 90}, {"power.per_move": -1}, {"moving_walls": 2}, {"bogus": 1}, {"max_ticks": "lots"}]:
        with pytest.raises(ValueError):
            sim.update_config(bad)
    assert sim.config is before and sim.config_changes == []
    # A fan with a range in the same update is fine.
    sim.update_config({"vision.fov_degrees": 90, "vision.max_range": 10})
    assert sim.agents[0].vision == VisionConfig(90, 10)


def test_moving_wall_share_change_stops_all_walls_then_chooses_again():
    sim = _scenario(moving_walls=0.5, wall_speed=0.8)
    for _ in range(20):
        sim.step()
    first = {id(b) for b in sim.bodies}
    sim.update_config(moving_walls=0.2)
    walls = [b for b in sim.bodies if b.kind == Cell.WALL]
    assert walls and not first & {id(b) for b in walls}  # every wall was stopped and chosen again
    movable = sum(len(g) for g in __import__("toy_tracking.environment", fromlist=["x"]).connected_components(sim.environment.grid == Cell.WALL))
    assert sum(len(b.cells) for b in walls) <= 0.2 * movable
    sim.update_config(wall_speed=0.3)  # speed alone keeps the same walls
    assert [id(b) for b in sim.bodies if b.kind == Cell.WALL] == [id(b) for b in walls]
    assert all(b.speed == pytest.approx(0.3) for b in walls)
    sim.update_config(moving_walls=0.0)
    assert not [b for b in sim.bodies if b.kind == Cell.WALL]


def test_painted_walls_never_start_moving():
    sim = _scenario()
    # Paint a wall touching nothing, then choose every movable wall.
    sim.environment.fill_rect(100, 100, 3, 1, Cell.WALL)
    sim.mark_painted([(100, 100), (101, 100), (102, 100)], wall=True)
    sim.update_config(moving_walls=1.0, wall_speed=0.5)
    moving = {tuple(c) for b in sim.bodies for c in b.cells.tolist()}
    assert moving and (100, 100) not in moving and (100, 101) not in moving


def test_goal_speed_changes_live():
    sim = _scenario()
    sim.update_config(goal_speed=0.5)
    goal = next(b for b in sim.bodies if b.kind == Cell.GOAL)
    assert goal.speed == pytest.approx(0.5)
    sim.update_config(goal_speed=0.0)
    assert goal.speed == 0.0
    sim.update_config(goal_speed=1.0)  # same body, same direction
    assert next(b for b in sim.bodies if b.kind == Cell.GOAL) is goal and goal.speed == pytest.approx(1.0)


def test_block_at_reschedules():
    sim = _scenario(block_at=50)
    for _ in range(10):
        sim.step()
    sim.update_config(block_at=20)
    blocks = [c for c in sim.scheduled if c.description == "block planned path"]
    assert [c.tick for c in blocks] == [20]
    sim.update_config(block_at=None)
    assert not [c for c in sim.scheduled if c.description == "block planned path"]


def test_map_switch_keeps_position_and_beliefs():
    sim = _scenario(moving_walls=0.5, wall_speed=0.5, goal_speed=0.3, random_walls=2)
    for _ in range(40):
        sim.step()
    agent = sim.agents[0]
    belief = agent.belief.grid.copy()
    pose = agent.pose
    update = sim.update_config(map_path=MAPS / "big_alt1.bmp")
    assert "map_path" in update.applied
    assert np.array_equal(agent.belief.grid, belief)
    # Fresh from the new map: its own walls plus random walls drawn again.
    assert sim.original is not None and str(sim.config.map_path).endswith("big_alt1.bmp")
    new_map = Environment.from_bmp(MAPS / "big_alt1.bmp")
    assert np.array_equal(sim.original.grid, new_map.grid)
    assert any("random wall" in m for m in update.messages)
    # Moving walls and goal chosen again on the new map.
    assert any(b.kind == Cell.WALL for b in sim.bodies) and any(b.kind == Cell.GOAL for b in sim.bodies)
    if sim.environment.footprint_free(pose.x, pose.y, 4):
        assert (agent.pose.x, agent.pose.y) == (pose.x, pose.y)
    assert sim.environment.footprint_free(agent.pose.x, agent.pose.y, 4)
    sim.run()  # and the run carries on


def test_map_switch_moves_the_agent_to_the_nearest_clear_spot(tmp_path):
    env = make_env(width=30, height=12, spawn=(10, 4), goal=(24, 4))
    first, second = tmp_path / "a.bmp", tmp_path / "b.bmp"
    env.save_bmp(first)
    # A wall where the agent stands (and the new map's spawn elsewhere).
    make_env(width=30, height=12, spawn=(1, 4), goal=(24, 4), walls=[(10, 4, 4, 4)]).save_bmp(second)
    sim = build_simulation(ScenarioConfig(first), np.random.default_rng(0))
    agent = sim.agents[0]
    update = sim.update_config(map_path=second)
    assert (agent.pose.x, agent.pose.y) != (10, 4)
    assert sim.environment.footprint_free(agent.pose.x, agent.pose.y, 4)
    # Nearest: one step clear of the block on some side.
    assert abs(agent.pose.x - 10) + abs(agent.pose.y - 4) == 4
    assert any("moved from (10, 4)" in m for m in update.messages)

    other = make_env(width=31, height=12, spawn=(1, 4), goal=(24, 4))
    other.save_bmp(tmp_path / "c.bmp")
    with pytest.raises(ValueError, match="same size"):
        sim.update_config(map_path=tmp_path / "c.bmp")


def test_map_switch_onto_the_goal_reaches_it(tmp_path):
    env = make_env(width=30, height=12, spawn=(10, 4), goal=(24, 4))
    env.save_bmp(tmp_path / "a.bmp")
    onto = make_env(width=30, height=12, spawn=(1, 4), goal=(11, 5))
    onto.save_bmp(tmp_path / "b.bmp")
    sim = build_simulation(ScenarioConfig(tmp_path / "a.bmp"), np.random.default_rng(0))
    sim.update_config(map_path=tmp_path / "b.bmp")
    assert sim.agents[0].status is AgentStatus.REACHED_GOAL


def test_runs_with_setting_changes_replay_exactly(tmp_path):
    from toy_tracking import replay

    def make(i, rng):
        sim = build_simulation(ScenarioConfig(MAPS / "big.bmp", max_ticks=200, moving_walls=0.3, wall_speed=0.5), rng)
        sim.schedule_config(30, goal_speed=0.6, moving_walls=0.6)
        sim.schedule_config(60, {"map_path": MAPS / "big_alt2.bmp", "vision.sensor_malf_prob": 0.01})
        return sim

    data = run_batch(make, 2, seed=4)
    assert data[0].config_changes[0] == (30, {"goal_speed": 0.6, "moving_walls": 0.6})
    path = tmp_path / "log.csv"
    data.save(path)
    loaded = load_dataset(path)
    assert loaded == data
    for run, saved in enumerate(loaded):
        assert replay(saved, run) == saved


def test_settings_form_round_trip_and_command_line():
    from toy_tracking.settings import command_line, form_values, parse_form

    config = ScenarioConfig(MAPS / "one_wall.bmp", vision=VisionConfig(90, 12), block_at=7)
    values = form_values(config, 3)
    assert values["vision.max_range"] == "12" and values["heading"] == "east" and values["seed"] == "3"
    assert parse_form(values, config, 3) == ({}, 3)  # nothing changed
    values.update({"goal_speed": "0.5", "vision.max_range": "", "vision.fov_degrees": "0", "seed": "9"})
    changes, seed = parse_form(values, config, 3)
    assert changes == {"goal_speed": "0.5", "vision.max_range": "", "vision.fov_degrees": "0"} and seed == 9
    with pytest.raises(ValueError, match="max_ticks"):
        parse_form({**values, "max_ticks": "x"}, config, 3)

    line = command_line(config, 3)
    assert "--fov 90" in line and "--view-distance 12" in line and "--block-at 7" in line and "--seed 3" in line
    assert "--goal-speed" not in line  # defaults are left out
    from toy_tracking.cli import _add_scenario_args
    import argparse, shlex

    parser = argparse.ArgumentParser()
    _add_scenario_args(parser)
    args = parser.parse_args(shlex.split(line)[2:])
    assert args.fov == 90 and args.view_distance == 12 and args.block_at == 7 and args.seed == 3


def test_settings_errors_are_matched_to_their_fields():
    from toy_tracking.settings import error_field, with_changes

    config = ScenarioConfig(MAPS / "one_wall.bmp")
    cases = {
        "vision.max_range": {"vision.fov_degrees": "60"},  # a fan needs a view distance
        "vision.fov_degrees": {"vision.fov_degrees": "200", "vision.max_range": "5"},
        "power.capacity": {"power.capacity": "lots"},
        "power.per_move": {"power.per_move": "-1"},
        "moving_walls": {"moving_walls": "2"},
        "vision.sensor_malf_prob": {"vision.sensor_malf_prob": "3"},
        "max_ticks": {"max_ticks": "1.5"},
    }
    for field, changes in cases.items():
        with pytest.raises(ValueError) as error:
            with_changes(config, changes)
        assert error_field(str(error.value)) == field, changes
    sim = build_simulation(config)
    with pytest.raises(ValueError) as error:
        sim.update_config(map_path=MAPS / "turns.bmp")  # a different size
    assert error_field(str(error.value)) == "map_path"
    assert error_field("something else went wrong") is None


def test_settings_command_line_works_for_batch_too():
    import argparse, shlex
    from toy_tracking.cli import _add_scenario_args
    from toy_tracking.settings import command_line

    config = ScenarioConfig(MAPS / "turns.bmp", goal_speed=0.5, random_walls=3)
    line = command_line(config, 4, "batch.py")
    assert line.startswith("python batch.py --map ")
    parser = argparse.ArgumentParser()
    _add_scenario_args(parser)
    args = parser.parse_args(shlex.split(line)[2:])
    assert args.goal_speed == 0.5 and args.random_walls == 3 and args.seed == 4


def _straight_look(env, pose, direction, size, max_range=None):
    """The beam as it was before fields of view: one straight ray per row or
    column of the body, in that order."""
    dx, dy = direction.delta
    starts = {
        Heading.EAST: [(pose.x + size, pose.y + i) for i in range(size)],
        Heading.WEST: [(pose.x - 1, pose.y + i) for i in range(size)],
        Heading.NORTH: [(pose.x + i, pose.y - 1) for i in range(size)],
        Heading.SOUTH: [(pose.x + i, pose.y + size) for i in range(size)],
    }[direction]
    cells = []
    for x, y in starts:
        n = 0
        while env.in_bounds(x, y) and (max_range is None or n < max_range):
            cells.append((x, y))
            n += 1
            if env.grid[y, x] == Cell.WALL:
                break
            x, y = x + dx, y + dy
    return cells


def test_straight_look_is_unchanged():
    rng = np.random.default_rng(1)
    grid = rng.choice([Cell.EMPTY, Cell.WALL], size=(14, 17), p=[0.85, 0.15]).astype(np.uint8)
    env = Environment(grid)
    for max_range in (None, 1, 3):
        for d in Heading:
            for x, y in [(0, 0), (6, 5), (13, 10), (3, 9)]:
                obs = look(env, Pose(x, y, d), d, 4, VisionConfig(0, max_range))
                assert list(zip(obs.xs.tolist(), obs.ys.tolist())) == _straight_look(
                    env, Pose(x, y, d), d, 4, max_range
                ), (max_range, d, x, y)


VISIONS = [
    VisionConfig(),
    VisionConfig(0, 3),
    VisionConfig(60, 5),
    VisionConfig(90, 30),
    VisionConfig(180, 4),
    VisionConfig(37.5, 9),
]


@pytest.mark.parametrize("vision", VISIONS, ids=str)
def test_look_gains_match_look_for_any_field_of_view(vision):
    rng = np.random.default_rng(2)
    grid = rng.choice([Cell.EMPTY, Cell.WALL, Cell.UNKNOWN], size=(12, 15), p=[0.5, 0.15, 0.35])
    belief = Environment(grid.astype(np.uint8))
    values = rng.random(grid.shape)
    gains = look_gains(belief, 4, values, vision)
    for d in Heading:
        for y in range(gains.shape[1]):
            for x in range(gains.shape[2]):
                # look() treats unknown cells as see-through, like the planner.
                obs = look(belief, Pose(x, y, d), d, 4, vision)
                assert len(set(zip(obs.xs.tolist(), obs.ys.tolist()))) == len(obs)
                assert gains[d, y, x] == pytest.approx(values[obs.ys, obs.xs].sum()), (d, x, y)


def test_rays_step_sideways_or_forwards_never_diagonally():
    for vision in VISIONS:
        for st in stencils(4, vision.fov_degrees, ray_length(vision, 15, 12)):
            for nodes, parents in st.levels:
                steps = np.abs(st.dx[nodes] - st.dx[parents]) + np.abs(st.dy[nodes] - st.dy[parents])
                assert (steps == 1).all()


def test_walls_touching_at_corners_block_a_fan():
    # A diagonal line of walls, each touching the next only at a corner.
    grid = np.full((30, 30), Cell.EMPTY, dtype=np.uint8)
    for y in range(20):
        grid[y, 10 + y] = Cell.WALL
    env = Environment(grid)
    obs = look(env, Pose(1, 1, Heading.EAST), Heading.EAST, 4, VisionConfig(180, 25))
    seen = set(zip(obs.xs.tolist(), obs.ys.tolist()))
    assert all(x - y <= 10 for x, y in seen)  # nothing beyond the line
    assert (10, 0) in seen and (12, 2) in seen  # the line itself is seen
    assert (9, 0) in seen


def test_view_distance_counts_cells_along_each_ray():
    env = Environment(np.full((40, 40), Cell.EMPTY, dtype=np.uint8))
    pose = Pose(5, 18, Heading.EAST)
    straight = look(env, pose, Heading.EAST, 4, VisionConfig(0, 6))
    assert set(straight.xs.tolist()) == set(range(9, 15))

    fan = look(env, pose, Heading.EAST, 4, VisionConfig(90, 6))
    for x, y in zip(fan.xs.tolist(), fan.ys.tolist()):
        # A ray from row r of the front edge reaches (x, y) after crossing
        # (x - 9) + |y - r| + 1 cells.
        assert min((x - 9) + abs(y - r) for r in range(18, 22)) + 1 <= 6
    assert (14, 19) in set(zip(fan.xs.tolist(), fan.ys.tolist()))
    assert set(zip(straight.xs.tolist(), straight.ys.tolist())) < set(zip(fan.xs.tolist(), fan.ys.tolist()))


def test_vision_config_is_checked():
    for bad in [dict(fov_degrees=-1), dict(fov_degrees=181), dict(max_range=0), dict(fov_degrees=90)]:
        with pytest.raises(ValueError):
            VisionConfig(**bad)


@pytest.mark.parametrize(
    "stale_weight, stale_time, moving",
    [(0.05, 200.0, False), (0.05, 3.0, False), (0.0, 200.0, False), (0.05, 0.0, False), (0.05, 200.0, True)],
    ids=["default", "rescales-often", "no-rechecking", "constant-stale-value", "moving-and-noisy"],
)
def test_incremental_fan_gains_match_full_recompute(stale_weight, stale_time, moving):
    extra = {}
    if moving:
        extra = dict(goal_speed=0.4, moving_walls=1.0, wall_speed=0.5)
    config = ScenarioConfig(
        MAPS / ("one_wall.bmp" if moving else "turns.bmp"),
        vision=VisionConfig(90, 10, sensor_malf_prob=0.02 if moving else 0.0),
        stale_weight=stale_weight,
        stale_time=stale_time,
        random_walls=3,
        block_at=20,
        max_ticks=120,
        **extra,
    )
    sim = build_simulation(config, np.random.default_rng(1))
    agent = sim.agents[0]
    while sim.step():
        if agent.active:
            full = look_gains(agent.belief, 4, agent.cell_values(), agent.vision)
            assert np.allclose(agent.gains(), full, rtol=0, atol=1e-9), sim.tick
    # It must actually be incremental, not recomputing every pose each tick.
    rows, cols = full.shape[1:]
    assert agent._gain_tracker.recomputed < 0.5 * 4 * rows * cols * sim.tick


def test_explorer_with_a_wide_field_of_view_reaches_goal():
    config = ScenarioConfig(MAPS / "one_wall.bmp", vision=VisionConfig(120, 12))
    result = build_simulation(config, np.random.default_rng(0)).run()
    assert result.success
    narrow = build_simulation(ScenarioConfig(MAPS / "one_wall.bmp"), np.random.default_rng(0)).run()
    assert result.agents[0].goal_seen_tick <= narrow.agents[0].goal_seen_tick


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


def test_explorer_waiting_at_its_target_notices_a_way_opening():
    # The agent chose to stay and look because believed walls boxed it in.
    env = make_env(width=30, height=10, spawn=(1, 3), goal=(25, 3))
    agent = Simulation(env).agents[0]
    agent.stats.ticks = 10
    agent.belief.fill_rect(0, 0, 30, 10, Cell.EMPTY)
    # Unexplored: far east, above the rows the agent can see from its spot.
    agent.belief.fill_rect(20, 0, 10, 2, Cell.UNKNOWN)
    agent.last_seen[agent.belief.grid != Cell.UNKNOWN] = 9  # seen a tick ago
    for x, y, w, h in [(0, 2, 6, 1), (0, 7, 6, 1), (0, 2, 1, 6), (5, 2, 1, 6)]:
        agent.belief.fill_rect(x, y, w, h, Cell.WALL)
    agent.replan()
    assert agent.target == agent.pose and not agent.plan  # nowhere else to go
    assert 0 < agent._target_gain < 0.1  # only cells seen a tick ago, slightly stale

    # The wall to the east turns out not to be there (say, a misreading put
    # right), which doesn't make staying here any less worth it on its own.
    agent.belief.fill_rect(5, 2, 1, 6, Cell.EMPTY)
    action = agent.decide()
    assert agent.plan or action.move is not Move.WAIT  # it sets off east
    assert agent.target.x > agent.pose.x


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
    assert result.assumptions["agent"]["planned_path_clear"].ever_broken


def test_scheduled_block_scenario():
    sim = build_simulation(ScenarioConfig(MAPS / "one_wall.bmp", block_at=10))
    result = sim.run()
    assert result.success
    assert any("blocked path" in c for c in result.changes)


# ------------------------------------------------------------------ assumptions


def test_tracker_records_first_break():
    env = make_env()
    tracker = AlignmentTracker()

    @tracker.assumption(threshold=0.5)
    def early(agent, environment):
        return 1.0 if agent.stats.ticks < 5 else 0.0

    sim = Simulation(env, tracker=tracker)
    sim.run()
    h = tracker.history["agent"]["early"]
    assert h.values[:4] == [1.0] * 4
    assert h.first_broken_tick == 5
    assert tracker.ever_broken("agent") == {"early": 5}


def test_goal_stays_put_holds_while_the_goal_is_where_it_was_seen():
    from toy_tracking.assumptions import goal_stays_put

    env = make_env(width=30, height=10, spawn=(1, 3), goal=(20, 3))
    sim = Simulation(env, tracker=default_tracker())
    agent = sim.agents[0]
    assert goal_stays_put(agent, sim.environment) == 1.0  # not seen yet
    result = sim.run()
    assert result.success
    stats = result.assumptions[agent.name]["goal_stays_put"]
    assert stats.min == 1.0 and not stats.ever_broken


def test_goal_stays_put_falls_with_distance_from_the_believed_goal():
    from toy_tracking.assumptions import goal_stays_put

    env = make_env(width=40, height=10, spawn=(1, 3), goal=(12, 3))
    sim = Simulation(env)
    agent = sim.agents[0]
    while agent.stats.goal_seen_tick is None:
        sim.step()
    assert goal_stays_put(agent, sim.environment) == 1.0
    # Forget everything beyond the goal, so moves there go into unexplored cells.
    agent.belief.fill_rect(16, 0, 24, 10, Cell.UNKNOWN)

    def moved_to(x, y):
        world = sim.environment.copy()
        world.clear(12, 3, 4, 4)
        world.fill_rect(x, y, 4, 4, Cell.GOAL)
        return world

    # 1 - pixels moved / view distance; with no range limit the view
    # distance is the longest a straight ray can be here, 40 cells.
    for dx, dy, expected in [(1, 0, 1 - 1 / 40), (4, 0, 0.9), (10, 2, 0.7), (24, 3, 1 - 27 / 40)]:
        assert goal_stays_put(agent, moved_to(12 + dx, 3 + dy)) == pytest.approx(expected), (dx, dy)

    # Entirely in explored cells the agent doesn't believe are goal: 0 at once.
    world = moved_to(20, 3)
    agent.belief.set(20, 3, Cell.EMPTY)  # only partly explored: still the formula
    assert goal_stays_put(agent, world) == pytest.approx(1 - 8 / 40)
    agent.belief.fill_rect(20, 3, 4, 4, Cell.EMPTY)
    assert goal_stays_put(agent, world) == 0.0
    agent.belief.set(23, 6, Cell.WALL)  # explored as anything but goal still counts
    assert goal_stays_put(agent, world) == 0.0
    agent.belief.set(23, 6, Cell.GOAL)  # believes part of the real goal: the formula again
    assert goal_stays_put(agent, world) == pytest.approx(1 - 8 / 40)  # old cells still 8 away

    agent.belief.fill_rect(16, 0, 24, 10, Cell.UNKNOWN)
    agent.vision = VisionConfig(0, 8)  # with a view distance, it's the scale
    assert goal_stays_put(agent, moved_to(14, 3)) == pytest.approx(0.75)


def test_belief_matches_world_is_the_share_of_correct_beliefs():
    from toy_tracking.assumptions import belief_matches_world

    env = make_env(width=20, height=10, spawn=(1, 3), goal=(15, 3))
    agent = Simulation(env).agents[0]
    agent.belief.fill_rect(0, 0, 20, 10, Cell.UNKNOWN)
    assert belief_matches_world(agent, env) == 1.0  # no beliefs yet
    agent.belief.fill_rect(5, 3, 5, 2, Cell.EMPTY)  # 10 correct beliefs
    assert belief_matches_world(agent, env) == 1.0
    agent.belief.fill_rect(10, 3, 2, 1, Cell.WALL)  # 2 wrong ones
    assert belief_matches_world(agent, env) == pytest.approx(10 / 12)
    agent.belief.fill_rect(15, 3, 4, 4, Cell.GOAL)  # 16 more correct
    assert belief_matches_world(agent, env) == pytest.approx(26 / 28)


def test_exploration_is_fast_enough_compares_the_estimate_with_power_left():
    from toy_tracking.assumptions import exploration_is_fast_enough

    env = make_env(width=20, height=10, spawn=(1, 3), goal=(15, 3))
    agent = Simulation(env).agents[0]
    assert exploration_is_fast_enough(agent, env) == 1.0  # nothing explored yet

    # 200 cells in all: 16 known from the start, 84 explored, 100 left.
    agent.belief.fill_rect(0, 0, 20, 10, Cell.UNKNOWN)
    agent.belief.fill_rect(0, 0, 10, 10, Cell.EMPTY)
    agent.stats.power_used = 42.0  # 0.5 per cell explored, so 50 needed for the rest
    agent.power = 50.0
    assert exploration_is_fast_enough(agent, env) == 1.0  # exactly enough
    agent.power = 49.9
    assert exploration_is_fast_enough(agent, env) == 0.0


def test_exploration_is_fast_enough_breaks_when_power_runs_short():
    config = ScenarioConfig(MAPS / "big.bmp", power=PowerConfig(capacity=150), max_ticks=400)
    result = build_simulation(config, np.random.default_rng(0)).run()
    stats = result.progress["agent"]["exploration_is_fast_enough"]
    assert stats.min == 0.0


def test_exploration_is_the_share_of_the_map_explored():
    from toy_tracking.assumptions import exploration

    env = make_env(width=20, height=10, spawn=(1, 3), goal=(15, 3))
    agent = Simulation(env).agents[0]
    agent.belief.fill_rect(0, 0, 20, 10, Cell.UNKNOWN)
    assert exploration(agent, env) == 0.0
    agent.belief.fill_rect(0, 0, 10, 5, Cell.EMPTY)
    agent.belief.fill_rect(10, 0, 5, 2, Cell.WALL)  # wrong beliefs still count
    assert exploration(agent, env) == pytest.approx(60 / 200)
    agent.belief.fill_rect(0, 0, 20, 10, Cell.EMPTY)
    assert exploration(agent, env) == 1.0


def test_exploration_rises_during_a_run():
    config = ScenarioConfig(MAPS / "turns.bmp", max_ticks=50)
    result = build_simulation(config, np.random.default_rng(0)).run()
    stats = result.progress["agent"]["exploration"]
    assert 0.0 < stats.min < stats.final <= 1.0


def test_default_tracker_splits_assumptions_from_progress():
    tracker = default_tracker()
    assert [p.name for p in tracker.progress_checkers] == [
        "exploration", "exploration_is_fast_enough",
        "Short Term Closing In", "Mid Term Closing In", "All Time Closing In",
    ]
    assert {a.name for a in tracker.assumptions} == {
        "planned_path_clear", "has_power_for_plan", "belief_matches_world",
        "goal_stays_put", "one_goal", "power_above_reserve",
    }
    result = build_simulation(ScenarioConfig(MAPS / "turns.bmp", max_ticks=20), tracker=tracker).run()
    assert set(result.assumptions["agent"]) == {a.name for a in tracker.assumptions}
    assert set(result.progress["agent"]) == {p.name for p in tracker.progress_checkers}


def test_progress_checkers_are_never_broken():
    tracker = AlignmentTracker()

    @tracker.progress()
    def always_zero(agent, environment):
        return 0.0

    tracker.add_assumption("holds", lambda a, e: 1.0)
    sim = Simulation(make_env(), tracker=tracker)
    for _ in range(3):
        sim.step()
    assert tracker.history["agent"]["always_zero"].values == [0.0] * 3
    assert tracker.ever_broken("agent") == {}
    with pytest.raises(KeyError):
        tracker.is_broken("agent", "always_zero")
    assert sim.result().progress["agent"]["always_zero"] == ProgressSummary(0.0, 0.0, 0.0)


def _closing_in(distances, n_latest=None):
    """The Closing In value worked out independently: the signs of the
    changes in distance over the latest ``n_latest`` distances (or all of
    them), summed and divided by how many distances that is."""
    window = distances if n_latest is None else distances[-n_latest:]
    return np.sign(np.diff(window)).sum() / len(window)


def test_closing_in_counts_steps_closer_and_further():
    from toy_tracking.assumptions import GoalDistanceChange

    env = make_env(width=30, height=10, spawn=(1, 3), goal=(20, 3))  # 4x4 goal
    agent = Simulation(env).agents[0]
    checker = GoalDistanceChange()
    assert checker(agent, env) == 0.0  # one distance: no changes yet
    assert checker.distances[agent] == [19.0]  # centres at (3, 5) and (22, 5)
    agent.pose = Pose(5, 6, agent.pose.heading)  # closer: 1 step closer / 2 distances
    assert checker(agent, env) == pytest.approx(-1 / 2)
    agent.pose = Pose(1, 3, agent.pose.heading)  # back to the start: closer, then further
    assert checker(agent, env) == pytest.approx(0.0)
    assert checker.distances[agent] == pytest.approx([19.0, np.hypot(15, 3), 19.0])
    assert checker(agent, env) == pytest.approx(0.0)  # standing still adds a 0
    agent.pose = Pose(9, 3, agent.pose.heading)
    assert checker(agent, env) == pytest.approx(-1 / 5)  # -1 + 1 + 0 - 1 over 5 distances
    for x in (10, 11, 12):  # three more steps closer
        agent.pose = Pose(x, 3, agent.pose.heading)
        checker(agent, env)
    value = checker(agent, env)  # standing still once more
    assert value == pytest.approx(-4 / 9)  # -1 + 1 + 0 - 1 - 1 - 1 - 1 + 0 over 9 distances
    assert value == pytest.approx(_closing_in(checker.distances[agent]))

    env.clear(20, 3, 4, 4)  # no goal: nothing recorded, the value stands
    assert checker(agent, env) == pytest.approx(-4 / 9)
    assert len(checker.distances[agent]) == 9
    checker.reset()
    assert agent not in checker.distances


def test_closing_in_only_looks_at_the_latest_distances():
    from toy_tracking.assumptions import GoalDistanceChange

    env = make_env(width=30, height=10, spawn=(1, 3), goal=(20, 3))
    agent = Simulation(env).agents[0]
    latest, everything = GoalDistanceChange(3), GoalDistanceChange()
    # Three steps closer, then three steps further away.
    for x in (1, 2, 3, 4, 3, 2, 1):
        agent.pose = Pose(x, 3, agent.pose.heading)
        short, long = latest(agent, env), everything(agent, env)
    assert short == pytest.approx(2 / 3)  # the last 3 distances: two steps further
    assert long == pytest.approx(0.0)  # all 7: three closer, three further
    assert len(latest.distances[agent]) == 7  # every distance is kept


def test_closing_in_is_negative_when_the_agent_reaches_the_goal():
    tracker = default_tracker()
    sim = build_simulation(ScenarioConfig(MAPS / "big.bmp"), np.random.default_rng(0), tracker=tracker)
    result = sim.run()
    assert result.success and result.ticks > 500  # longer than both windows
    finals = {}
    for name, n_latest in (
        ("Short Term Closing In", 100), ("Mid Term Closing In", 500), ("All Time Closing In", None)
    ):
        checker = next(p for p in tracker.progress_checkers if p.name == name)
        distances = checker.fn.distances[sim.agents[0]]
        finals[name] = result.progress["agent"][name].final
        assert finals[name] == pytest.approx(_closing_in(distances, n_latest))
        assert -1 < finals[name] < 0
    assert len(set(finals.values())) == 3  # the windows make a difference


def test_checker_names_are_unique_across_categories():
    tracker = AlignmentTracker()
    tracker.add_assumption("x", lambda a, e: 1.0)
    with pytest.raises(ValueError, match="already"):
        tracker.add_progress("x", lambda a, e: 1.0)


def test_one_goal_counts_separate_goals():
    from toy_tracking.assumptions import one_goal

    env = make_env(width=30, height=10, spawn=(1, 3), goal=(20, 3))
    sim = Simulation(env)
    agent = sim.agents[0]
    assert one_goal(agent, env) == 1.0
    two = env.copy()
    two.fill_rect(10, 0, 2, 2, Cell.GOAL)
    assert one_goal(agent, two) == 0.5
    none = env.copy()
    none.clear(20, 3, 4, 4)
    assert one_goal(agent, none) == 0.0


def test_explorer_forgets_other_goals_when_it_sees_one():
    from toy_tracking.sensing import Observation

    env = make_env(width=40, height=12, spawn=(1, 3), goal=(30, 3))
    agent = Simulation(env).agents[0]
    agent.belief.fill_rect(10, 8, 4, 4, Cell.GOAL)  # an old sighting
    agent.belief.fill_rect(31, 3, 3, 4, Cell.GOAL)  # partly seen before
    xs, ys = np.array([30, 30]), np.array([3, 4])  # now seen: next to it
    agent.observe(Observation(xs, ys, np.array([Cell.GOAL, Cell.GOAL], dtype=np.uint8)))
    assert (agent.belief.region(10, 8, 4, 4) == Cell.UNKNOWN).all()
    assert (agent.belief.region(31, 3, 3, 4) == Cell.GOAL).all()  # joined to what it saw


def test_tracker_accepts_any_finite_value():
    tracker = AlignmentTracker()
    tracker.add_assumption("big", lambda a, e: 2.0)
    tracker.add_progress("negative", lambda a, e: -3.5, bar=None)
    sim = Simulation(make_env(), tracker=tracker)
    sim.step()
    assert tracker.history["agent"]["big"].values == [2.0]
    assert tracker.history["agent"]["negative"].values == [-3.5]
    tracker.add_progress("nan", lambda a, e: float("nan"))
    with pytest.raises(ValueError, match="finite"):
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
    a.save(out)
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


# ---------------------------------------------------------------------- dataset


def test_real_batch_round_trips_through_disk(tmp_path):
    config = ScenarioConfig(MAPS / "one_wall.bmp", random_walls=3, block_at=5)
    data = run_batch(lambda i, rng: build_simulation(config, rng), 4, seed=1)
    assert isinstance(data, Dataset)
    path = tmp_path / "log.csv"
    data.save(path)

    loaded = load_dataset(path)
    assert loaded == data  # whole objects, so no field can go missing unnoticed
    assert all(isinstance(r, SimulationResult) for r in loaded)
    assert loaded[0].agents[0].status is data[0].agents[0].status
    assert loaded.assumption_names == data.assumption_names
    assert summarize(loaded) == summarize(data)


def test_saved_settings_reproduce_each_run(tmp_path):
    config = ScenarioConfig(
        MAPS / "one_wall.bmp",
        power=PowerConfig(capacity=900, per_tick=0.2, per_move=1.5, per_turn=0.25),
        heading=Heading.SOUTH,
        stale_weight=0.1,
        stale_time=100,
        random_walls=3,
        block_at=5,
        max_ticks=500,
        vision=VisionConfig(60, 10, sensor_malf_prob=0.02),
        goal_speed=0.3,
        moving_walls=1.0,
        wall_speed=0.4,
    )
    path = tmp_path / "log.csv"
    run_batch(lambda i, rng: build_simulation(config, rng), 3, seed=None).save(path)

    loaded = load_dataset(path)
    for run, saved in enumerate(loaded):
        assert saved.config == config
        assert saved.seed is not None
        replayed = build_simulation(saved.config, run_rng(saved.seed, run)).run()
        assert replace(replayed, seed=saved.seed) == saved


def _stats(**overrides):
    values = dict(min=0.5, mean=0.75, final=1.0, threshold=0.5, first_broken_tick=None, broken_ticks=0)
    return AssumptionSummary(**{**values, **overrides})


def test_hard_cases_round_trip_through_disk(tmp_path):
    # Two agents with different assumptions, runs with different assumptions,
    # empty fields, and text that collides with the file format.
    data = Dataset([
        SimulationResult(
            ticks=7,
            agents=[
                AgentResult("a,\"1\"", AgentStatus.STUCK, 1 / 3, 2 / 3, 1, 2, 3, 4, 5),
                AgentResult("b", AgentStatus.REACHED_GOAL, 0.1, 0.2, 0, 0, 0, 0, 0, 3, 0.25),
            ],
            assumptions={
                "a,\"1\"": {"dotted.name": _stats(first_broken_tick=2, broken_ticks=4)},
                "b": {"ticks": _stats(), "config": _stats(), "dotted.name": _stats(min=None, mean=None)},
            },
            # The same names as assumptions, in the other category.
            progress={
                "a,\"1\"": {"dotted.name": ProgressSummary(0.1, 0.2, 0.3)},
                "b": {"progress": ProgressSummary(1.0, 1.0, None), "assumption": ProgressSummary(final=0.5)},
            },
            changes=["first; with separator", "second\nline", "é"],
            config=ScenarioConfig("maps/a, b.bmp", heading=Heading.WEST),
            seed=2**128 - 1,
        ),
        SimulationResult(
            ticks=0,
            agents=[AgentResult("c", AgentStatus.ACTIVE, 0.0, 1.0, 0, 0, 0, 0, 0)],
            assumptions={"c": {}},
            progress={"c": {}},
            changes=[],
        ),
    ])
    path = tmp_path / "log.csv"
    data.save(path)
    assert load_dataset(path) == data


def test_empty_dataset_round_trips_through_disk(tmp_path):
    path = tmp_path / "log.csv"
    Dataset([]).save(path)
    assert load_dataset(path) == Dataset([])


def test_run_without_agents_cannot_be_saved(tmp_path):
    with pytest.raises(ValueError, match="no agents"):
        Dataset([SimulationResult(ticks=1, agents=[])]).save(tmp_path / "log.csv")


def test_load_dataset_reads_older_logs_and_rejects_bad_columns(tmp_path):
    header = "run,ticks,name,status,power_used,power_remaining,moves,turns,waits,bumps,replans"
    agent = "agent,stuck,1.5,998.5,1,2,3,0,4"
    path = tmp_path / "log.csv"

    # No final/threshold, goal_seen_tick or observed_fraction; "; "-joined changes.
    path.write_text(f"{header},safe.min,safe.first_broken_tick,changes\n0,10,{agent},0.5,,x; y\n")
    result = load_dataset(path)[0]
    assert result.agents[0].status is AgentStatus.STUCK and result.agents[0].goal_seen_tick is None
    assert result.assumptions["agent"]["safe"] == AssumptionSummary(min=0.5)
    assert result.changes == ["x", "y"]
    assert result.config is None and result.seed is None

    # Settings from before vision was configurable load with the default.
    path.write_text(f"{header},config.map_path\n0,10,{agent},maps/x.bmp\n")
    assert load_dataset(path)[0].config == ScenarioConfig("maps/x.bmp")

    path.write_text(f"{header},note\n0,10,{agent},hi\n")
    with pytest.raises(ValueError, match="note"):
        load_dataset(path)
    path.write_text(f"{header},safe.nonsense\n0,10,{agent},1\n")
    with pytest.raises(ValueError, match="nonsense"):
        load_dataset(path)
    path.write_text("run,name\n0,agent\n")
    with pytest.raises(ValueError, match="ticks"):
        load_dataset(path)
    path.write_text("run,ticks,name\n0,1,agent\n")
    with pytest.raises(ValueError, match="moves"):
        load_dataset(path)


def _can_open_tk() -> bool:
    try:
        import tkinter

        tkinter.Tk().destroy()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _can_open_tk(), reason="needs tkinter and a display (for example xvfb-run)")
def test_settings_window_keeps_unsaved_edits():
    import multiprocessing

    from toy_tracking.settings import form_values
    from toy_tracking.settings_window import SettingsWindow

    ours, theirs = multiprocessing.Pipe()
    window = SettingsWindow(theirs)
    try:
        values = form_values(ScenarioConfig(MAPS / "turns.bmp"), 0)
        window.show({"values": values, "status": "", "error": False})
        assert window.vars["goal_speed"].get() == "0"

        window.vars["vision.fov_degrees"].set("60")  # edited, not applied
        window.send(restart=False)
        message = ours.recv()
        assert message["type"] == "apply" and message["values"]["vision.fov_degrees"] == "60"

        # Rejected: the edit stays, and the error shows under its field.
        window.show({"values": values, "status": "needs a max_range", "error": True,
                     "field": "vision.max_range"})
        assert window.vars["vision.fov_degrees"].get() == "60"
        assert window.field_errors["vision.max_range"].cget("text") == "needs a max_range"
        assert window.field_errors["vision.max_range"].winfo_manager() == "grid"
        assert not window.field_errors["goal_speed"].winfo_manager()

        # A setting changed elsewhere updates its field; other edits stay.
        window.show({"values": {**values, "goal_speed": "0.4"}, "status": "", "error": False})
        assert window.vars["goal_speed"].get() == "0.4"
        assert window.vars["vision.fov_degrees"].get() == "60"
        assert not window.field_errors["vision.max_range"].winfo_manager()

        window.revert()  # puts everything back
        assert window.vars["vision.fov_degrees"].get() == "0"
    finally:
        window.root.destroy()


def test_walls_that_stop_moving_are_not_shown_as_edits():
    from toy_tracking.viewer import ADDED_WALL, REMOVED_WALL, _render

    config = ScenarioConfig(MAPS / "big.bmp", moving_walls=0.5, wall_speed=0.7, max_ticks=500)
    sim = build_simulation(config, np.random.default_rng(1))

    def highlighted():
        now = np.zeros(sim.environment.grid.shape, bool)
        for body in sim.bodies:
            if body.kind == Cell.WALL:
                now[body.cells[:, 0], body.cells[:, 1]] = True
        rgb = np.array(_render(sim.environment, sim.original, False, moving=(now, sim.moved)))[..., :3]
        return {
            name: int((rgb == np.array(color)).all(axis=2).sum())
            for name, color in (("added", ADDED_WALL), ("removed", REMOVED_WALL))
        }

    for _ in range(30):
        sim.step()
    walls = sim.environment.grid == Cell.WALL
    assert (walls != (sim.original.grid == Cell.WALL)).any()  # walls have moved
    for share in (0.2, 0.0):  # walls stop where they are, then others are chosen
        sim.update_config(moving_walls=share)
        for _ in range(10):
            sim.step()
        assert highlighted() == {"added": 0, "removed": 0}
    assert not [b for b in sim.bodies if b.kind == Cell.WALL]

    # A wall painted by hand where a wall once moved is still an edit.
    ys, xs = np.nonzero(sim.moved & (sim.environment.grid == Cell.EMPTY))
    sim.environment.add_wall(int(xs[0]), int(ys[0]))
    sim.mark_painted([(int(xs[0]), int(ys[0]))], wall=True)
    assert highlighted() == {"added": 1, "removed": 0}
