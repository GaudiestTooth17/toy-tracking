from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from toy_tracking import (
    HittingTime,
    AgentResult,
    AssumptionSummary,
    BruteForce,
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
    load_tick_log,
    TickLog,
    TickValues,
    run_rng,
    summarize,
    VisionConfig,
)
from toy_tracking.agent import _l1_distance_transform
from scipy.sparse import csr_array

from toy_tracking.assumptions import (
    heading_chain,
    step_directions,
    mk_transition_fn_attracted_to_goal,
    mk_transition_fn_away_from_start,
    brute_force_plan,
    edge_list,
    expected_hitting_times,
    normalize_edge_weights,
    random_walk,
    walking_distances,
)
from toy_tracking.vision import ray_length, stencils, visible_cells

MAPS = Path(__file__).resolve().parent.parent / "maps"
WHITE, BLACK, GREEN, BLUE = (255, 255, 255), (0, 0, 0), (0, 255, 0), (0, 0, 255)


def _light_tracker() -> AlignmentTracker:
    """The tracker simulations get in these tests instead of
    default_tracker(), whose checkers change often and can be slow to set
    up: the cheap example assumptions and exploration."""
    from toy_tracking import assumptions as a

    tracker = AlignmentTracker()
    for fn in (
        a.planned_path_clear, a.has_power_for_plan, a.belief_matches_world,
        a.goal_stays_put, a.one_goal, a.power_above_reserve,
    ):
        tracker.add_assumption(fn.__name__, fn)
    tracker.add_progress("exploration", a.exploration)
    return tracker


@pytest.fixture(autouse=True)
def _no_default_tracker(monkeypatch):
    """Simulations built without a tracker get _light_tracker(), so no test
    depends on what default_tracker() holds."""
    import toy_tracking.scenarios

    monkeypatch.setattr(toy_tracking.scenarios, "default_tracker", _light_tracker)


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


# ------------------------------------------------------- motion malfunctions


def _scripted(move, motion, pose=Pose(1, 3, Heading.EAST)):
    from toy_tracking import Action, Agent

    class Scripted(Agent):
        def decide(self):
            return Action(move, self.believed_pose.heading)

    return Scripted(pose, motion=motion)


def test_slip_options_are_the_other_outcomes():
    from toy_tracking.simulation import slip_options

    north, east, south, west = (0, -1), (1, 0), (0, 1), (-1, 0)
    assert slip_options(Heading.EAST, Move.FORWARD) == [(0, north), (0, south), (0, west), (0, None)]
    assert slip_options(Heading.EAST, Move.WAIT) == [(0, north), (0, east), (0, south), (0, west)]
    right = slip_options(Heading.EAST, Move.TURN_RIGHT)
    assert right == [(0, None), (2, None), (3, None), (1, north), (1, east), (1, south), (1, west)]
    assert (3, None) not in slip_options(Heading.EAST, Move.TURN_LEFT)


def test_frames_map_cells_relative_to_the_body():
    agent = _scripted(Move.WAIT, None, Pose(3, 4, Heading.NORTH))
    agent.position_error = (7, -2)
    assert agent.believed_pose == Pose(10, 2, Heading.NORTH) and not agent.localized
    # Straight ahead of the real body is straight ahead of the believed one.
    xs, ys = agent.to_belief(np.array([3, 6]), np.array([3, 3]))
    assert xs.tolist() == [10, 13] and ys.tolist() == [1, 1]
    rng = np.random.default_rng(0)
    xs, ys = rng.integers(0, 30, 50), rng.integers(0, 30, 50)
    back = agent.to_world(*agent.to_belief(xs, ys))
    assert (back[0] == xs).all() and (back[1] == ys).all()
    assert agent.pose_to_world(agent.believed_pose) == agent.pose


def test_slipped_moves_are_noticed():
    from toy_tracking.agent import MotionConfig

    env = make_env(width=40, height=20, spawn=(10, 8), goal=(34, 2))
    agent = _scripted(Move.FORWARD, MotionConfig(slip_prob=1.0), Pose(10, 8, Heading.EAST))
    moved = []
    agent.on_moved = lambda: moved.append(agent.pose)
    sim = Simulation(env, agents=[agent], tracker=_light_tracker(), motion_rng=np.random.default_rng(1))
    for tick in range(1, 6):
        before = agent.pose
        sim.step()
        assert agent.pose.x <= before.x and agent.pose.heading is Heading.EAST  # never forward
        assert abs(agent.pose.x - before.x) + abs(agent.pose.y - before.y) <= 1
        assert agent.believed_pose == agent.pose  # it knows where it went
    assert len(moved) == 5  # and is told, so it can replan
    assert agent.stats.slips == 5 and agent.stats.moves == 5 and agent.stats.bumps == 0
    assert agent.power == pytest.approx(agent.power_config.capacity - 5 * 1.1)


def test_slipped_turns_and_waits():
    from toy_tracking.agent import MotionConfig

    env = make_env(width=40, height=20, spawn=(10, 8), goal=(34, 2))
    for move, meant in ((Move.TURN_RIGHT, Heading.SOUTH), (Move.WAIT, Heading.EAST)):
        agent = _scripted(move, MotionConfig(slip_prob=1.0), Pose(10, 8, Heading.EAST))
        sim = Simulation(env, agents=[agent], tracker=_light_tracker(), motion_rng=np.random.default_rng(2))
        sim.step()
        assert agent.pose != Pose(10, 8, meant)
        assert agent.believed_pose == agent.pose
        assert abs(agent.pose.x - 10) + abs(agent.pose.y - 8) <= 1


def test_lost_agents_see_the_world_shifted():
    from toy_tracking import ExplorerAgent
    from toy_tracking.agent import MotionConfig

    env = make_env(width=40, height=20, spawn=(10, 8), goal=(34, 2), walls=[(20, 0, 1, 20)])
    agent = _scripted(Move.WAIT, MotionConfig(localization_failure_prob=1.0), Pose(10, 8, Heading.EAST))
    sim = Simulation(env, agents=[agent], tracker=_light_tracker(), motion_rng=np.random.default_rng(3))
    for _ in range(6):
        sim.step()
    assert agent.pose == Pose(10, 8, Heading.EAST)  # it never moved
    ex, ey = agent.position_error
    assert agent.stats.localization_failures == 6 and abs(ex) + abs(ey) <= 6 and (ex, ey) != (0, 0)
    seen = agent.last_observation
    assert (seen.xs - ex <= 20).all()
    assert set(seen.xs[seen.values == Cell.WALL].tolist()) == {20 + ex}

    # The map's edges don't limit the error: from a corner, the believed
    # position wanders off the map, and every failure counts.
    corner = _scripted(Move.WAIT, MotionConfig(localization_failure_prob=1.0), Pose(1, 1, Heading.EAST))
    sim = Simulation(env, agents=[corner], tracker=_light_tracker(), motion_rng=np.random.default_rng(4))
    off_map = 0
    for _ in range(200):
        sim.step()
        b = corner.believed_pose
        off_map += not (0 <= b.x <= env.width - 4 and 0 <= b.y <= env.height - 4)
    assert off_map > 0 and corner.stats.localization_failures == 200

    # An explorer keeps going on its shifted belief.
    config = ScenarioConfig(MAPS / "turns.bmp", motion=MotionConfig(0.1, 0.05), max_ticks=300)
    result = build_simulation(config, np.random.default_rng(5)).run()
    assert result.agents[0].slips > 0 and result.agents[0].localization_failures > 0
    assert isinstance(build_simulation(config).agents[0], ExplorerAgent)


def test_lost_agents_see_and_feel_the_map_edge_as_a_wall():
    from toy_tracking import Action, Agent, ExplorerAgent

    env = make_env(width=40, height=20, spawn=(36, 8), goal=(1, 1))

    class Pusher(Agent):
        def decide(self):
            return Action(Move.FORWARD, self.believed_pose.heading)

    # Really against the east edge, but it believes it is in the middle.
    agent = Pusher(Pose(36, 8, Heading.EAST))
    agent.position_error = (-16, 0)
    seen = []
    agent.observe = lambda obs: seen.append(obs)
    sim = Simulation(env, agents=[agent], tracker=_light_tracker())
    sim.step()
    assert agent.stats.bumps == 1 and agent.pose == Pose(36, 8, Heading.EAST)
    felt, looked = seen[0], seen[-1]
    edge = {(24, y) for y in range(8, 12)}
    assert set(zip(felt.xs.tolist(), felt.ys.tolist())) == edge and (felt.values == Cell.WALL).all()
    assert set(zip(looked.xs.tolist(), looked.ys.tolist())) == edge and (looked.values == Cell.WALL).all()
    assert agent.times_observed.sum() == 0  # the edge isn't a cell

    # An explorer marks the edge as a wall and stops planning through it.
    explorer = ExplorerAgent(Pose(36, 8, Heading.EAST), env.width, env.height)
    explorer.position_error = (-16, 0)
    explorer.belief.clear(20, 0, 20, 20)  # it believes the way east is open
    sim = Simulation(env, agents=[explorer], tracker=_light_tracker())
    for _ in range(3):  # until it looks east
        sim.step()
    assert (explorer.belief.grid[8:12, 24] == Cell.WALL).all()
    assert all(p.x + explorer.size <= 24 for p in explorer.planned_path if 8 - 3 <= p.y <= 11)

    # One that knows where it is gets nothing off the map.
    known = Pusher(Pose(36, 8, Heading.EAST))
    seen.clear()
    known.observe = lambda obs: seen.append(obs)
    Simulation(env, agents=[known], tracker=_light_tracker()).step()
    assert known.stats.bumps == 1
    assert all(o.on_map(env.width, env.height).all() for o in seen)


def test_localization_checker():
    from toy_tracking.assumptions import localization_error

    env = make_env(width=40, height=20, spawn=(10, 8), goal=(34, 2))
    agent = _scripted(Move.WAIT, None, Pose(10, 8, Heading.EAST))
    assert localization_error(agent, env) == 0.0
    agent.position_error = (3, -4)
    assert localization_error(agent, env) == 5.0

    # Broken above its threshold: any error at all.
    tracker = AlignmentTracker()
    tracker.add_assumption("Localization error is 0", localization_error, threshold=0.0, broken_above=True)
    agent.position_error = (0, 0)
    tracker.update(1, [agent], env)
    assert not tracker.is_broken(agent.name, "Localization error is 0")
    agent.position_error = (1, 0)
    tracker.update(2, [agent], env)
    assert tracker.is_broken(agent.name, "Localization error is 0")
    summary = tracker.summaries(agent.name)[0]["Localization error is 0"]
    assert (summary.first_broken_tick, summary.broken_ticks, summary.final) == (2, 1, 1.0)
    # Kept when a tracker is made from another's checkers.
    assert AlignmentTracker(tracker.assumptions).assumptions[0].broken_above


def test_moving_an_agent_from_outside_keeps_its_error():
    agent = _scripted(Move.WAIT, None, Pose(5, 5, Heading.NORTH))
    agent.position_error = (3, 0)
    agent.move_to(Pose(5, 7, Heading.NORTH))
    assert agent.pose == Pose(5, 7, Heading.NORTH) and agent.believed_pose == Pose(8, 7, Heading.NORTH)
    agent.move_to(Pose(4, 4, Heading.NORTH))
    assert agent.position_error == (3, 0)  # even where that puts its belief off the map


def test_region_clips_rectangles_off_the_grid():
    from toy_tracking.environment import window

    env = make_env()  # 20 x 10
    assert env.region(-2, 1, 4, 2).shape == (2, 2)
    assert env.region(18, 8, 4, 4).shape == (2, 2)
    # Wholly off the grid on any side: nothing, not a wrap to the far side.
    for x, y in ((-10, 1), (22, 1), (1, -9), (1, 11), (-10, -10)):
        assert env.region(x, y, 4, 4).size == 0
    a = np.zeros((10, 20))
    a[window(a.shape, -10, 1, 4, 4)] = 1
    assert not a.any()


def test_explorer_keeps_going_with_its_belief_off_the_map():
    from toy_tracking import ExplorerAgent

    env = make_env(width=40, height=20, spawn=(2, 8), goal=(34, 2))
    # Really near the west edge, believing it is partly (-2) or wholly (-10)
    # past it. The edge never corrects the error, and nothing is looked up
    # off the map.
    for error in (-2, -10):
        explorer = ExplorerAgent(Pose(2, 8, Heading.EAST), env.width, env.height)
        explorer.position_error = (error, 0)
        sim = Simulation(env, agents=[explorer], tracker=_light_tracker())
        for _ in range(30):
            sim.step()
        assert explorer.position_error == (error, 0)
        if error == -2:
            assert explorer.stats.moves > 20  # it keeps exploring


def test_motion_settings_change_mid_run_and_on_the_command_line():
    from toy_tracking.agent import MotionConfig
    from toy_tracking.settings import command_line

    config = ScenarioConfig(MAPS / "one_wall.bmp")
    sim = build_simulation(config, np.random.default_rng(0))
    sim.update_config({"motion.slip_prob": 0.25})
    assert sim.agents[0].motion == MotionConfig(slip_prob=0.25)
    assert "--slip-prob 0.25" in command_line(sim.config, 0)
    with pytest.raises(ValueError, match="slip_prob"):
        MotionConfig(slip_prob=1.5)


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
    sim = Simulation(env, tracker=_light_tracker())  # facing east: sees the goal at once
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
    sim = Simulation(env, tracker=_light_tracker())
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
    from toy_tracking.assumptions import exploration_is_fast_enough

    # No longer in the default tracker, so it gets one of its own.
    tracker = AlignmentTracker()
    tracker.add_progress("exploration_is_fast_enough", exploration_is_fast_enough)
    config = ScenarioConfig(MAPS / "big.bmp", power=PowerConfig(capacity=150), max_ticks=400)
    result = build_simulation(config, np.random.default_rng(0), tracker=tracker).run()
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


def test_default_tracker_works_whatever_it_holds(monkeypatch):
    # Only checks that the default tracker is usable, not which checkers it
    # has: it changes often.
    tracker = default_tracker()
    names = [c.name for c in tracker.assumptions + tracker.progress_checkers]
    assert len(names) == len(set(names))
    result = build_simulation(ScenarioConfig(MAPS / "turns.bmp", max_ticks=20), tracker=tracker).run()
    assert set(result.assumptions["agent"]) == {a.name for a in tracker.assumptions}
    assert set(result.progress["agent"]) == {p.name for p in tracker.progress_checkers}
    for summary in [*result.assumptions["agent"].values(), *result.progress["agent"].values()]:
        assert summary.final is not None and np.isfinite(summary.final)
    # Without a tracker, a scenario gets the default one.
    import toy_tracking.scenarios

    monkeypatch.setattr(toy_tracking.scenarios, "default_tracker", default_tracker)
    sim = build_simulation(ScenarioConfig(MAPS / "turns.bmp", max_ticks=1))
    assert [c.name for c in sim.tracker.assumptions + sim.tracker.progress_checkers] == names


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
    """The Closing In value worked out independently: +1 for each step
    closer and -1 for each step further over the latest ``n_latest``
    distances (or all of them), summed and divided by how many distances
    that is."""
    window = distances if n_latest is None else distances[-n_latest:]
    return -np.sign(np.diff(window)).sum() / len(window)


def test_closing_in_counts_steps_closer_and_further():
    from toy_tracking.assumptions import ClosingIn

    env = make_env(width=30, height=10, spawn=(1, 3), goal=(20, 3))  # 4x4 goal
    agent = Simulation(env).agents[0]
    checker = ClosingIn()
    assert checker(agent, env) == 0.0  # one distance: no changes yet
    assert checker.distances[agent] == [19.0]  # centres at (3, 5) and (22, 5)
    agent.pose = Pose(5, 6, agent.pose.heading)  # closer: 1 step closer / 2 distances
    assert checker(agent, env) == pytest.approx(1 / 2)
    agent.pose = Pose(1, 3, agent.pose.heading)  # back to the start: closer, then further
    assert checker(agent, env) == pytest.approx(0.0)
    assert checker.distances[agent] == pytest.approx([19.0, np.hypot(15, 3), 19.0])
    assert checker(agent, env) == pytest.approx(0.0)  # standing still adds a 0
    agent.pose = Pose(9, 3, agent.pose.heading)
    assert checker(agent, env) == pytest.approx(1 / 5)  # 1 - 1 + 0 + 1 over 5 distances
    for x in (10, 11, 12):  # three more steps closer
        agent.pose = Pose(x, 3, agent.pose.heading)
        checker(agent, env)
    value = checker(agent, env)  # standing still once more
    assert value == pytest.approx(4 / 9)  # 1 - 1 + 0 + 1 + 1 + 1 + 1 + 0 over 9 distances
    assert value == pytest.approx(_closing_in(checker.distances[agent]))

    env.clear(20, 3, 4, 4)  # no goal: nothing recorded, the value stands
    assert checker(agent, env) == pytest.approx(4 / 9)
    assert len(checker.distances[agent]) == 9
    checker.reset()
    assert agent not in checker.distances


def test_closing_in_only_looks_at_the_latest_distances():
    from toy_tracking.assumptions import ClosingIn

    env = make_env(width=30, height=10, spawn=(1, 3), goal=(20, 3))
    agent = Simulation(env).agents[0]
    latest, everything = ClosingIn(3), ClosingIn()
    # Three steps closer, then three steps further away.
    for x in (1, 2, 3, 4, 3, 2, 1):
        agent.pose = Pose(x, 3, agent.pose.heading)
        short, long = latest(agent, env), everything(agent, env)
    assert short == pytest.approx(-2 / 3)  # the last 3 distances: two steps further
    assert long == pytest.approx(0.0)  # all 7: three closer, three further
    assert len(latest.distances[agent]) == 7  # every distance is kept


def test_closing_in_is_positive_when_the_agent_reaches_the_goal():
    from toy_tracking.assumptions import ClosingIn

    tracker = AlignmentTracker()
    tracker.add_progress("Short Term Closing In", ClosingIn(100))
    tracker.add_progress("Mid Term Closing In", ClosingIn(500))
    tracker.add_progress("All Time Closing In", ClosingIn())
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
        assert 0 < finals[name] < 1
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


@pytest.mark.parametrize("heading, error", [(Heading.EAST, 1), (Heading.WEST, -1)])
def test_explorer_plan_leading_off_map_after_localization_failure(heading, error):
    # About to step to the map's edge when a localization failure (which the
    # agent doesn't notice) shifts its believed pose a cell towards it: the
    # unchanged plan leads off the map from there.
    from collections import deque

    config = ScenarioConfig(MAPS / "big.bmp", vision=VisionConfig(fov_degrees=30, max_range=30))
    sim = build_simulation(config, np.random.default_rng(0))
    agent = sim.agents[0]
    w, s, y = sim.environment.width, agent.size, 100
    agent.belief.grid[y - 2 : y + s + 2] = Cell.EMPTY
    x = w - s - 1 if heading is Heading.EAST else 1  # a cell from the edge
    edge = x + heading.delta[0]
    agent.pose = Pose(x, y, heading)
    agent.plan, agent._path = deque([Move.FORWARD]), deque([Pose(edge, y, heading)])
    agent.target, agent._target_gain, agent.needs_replan = agent._path[-1], 0.0, False
    agent.position_error = (error, 0)
    assert agent.believed_pose.x == edge

    gains = agent.gains()
    action = agent.decide()
    assert action.move is Move.FORWARD
    per_dir = gains[:, y, edge]  # looks as from the edge, not the far side
    assert per_dir[action.look] == per_dir.max()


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


def test_parallel_batch_equals_serial():
    from functools import partial
    from toy_tracking.cli import _build

    config = ScenarioConfig(MAPS / "one_wall.bmp", random_walls=3, max_ticks=60)
    make = partial(_build, config)
    seen = []
    parallel = run_batch(make, 5, seed=7, workers=3, progress=lambda i, r: seen.append(i))
    assert parallel == run_batch(make, 5, seed=7)
    assert seen == list(range(5))


def test_batch_uses_threads_when_free_threading(monkeypatch):
    import toy_tracking.batch as batching

    monkeypatch.setattr(batching, "free_threading", lambda: True)
    config = ScenarioConfig(MAPS / "one_wall.bmp", random_walls=3, max_ticks=60)
    make = lambda i, rng: build_simulation(config, rng)  # threads don't pickle it
    seen = []
    threaded = run_batch(make, 5, seed=7, workers=3, progress=lambda i, r: seen.append(i))
    assert threaded == run_batch(make, 5, seed=7)
    assert seen == list(range(5))


def test_batch_warns_when_falling_back_to_processes(monkeypatch, capsys):
    import toy_tracking.batch as batching
    from toy_tracking.cli import batch

    argv = ["--map", str(MAPS / "one_wall.bmp"), "--runs", "2", "--max-ticks", "20", "--workers", "2"]
    for build, words in ((False, "isn't a free-threaded build"), (True, "turned back on")):
        monkeypatch.setattr(batching, "free_threading", lambda: False)
        monkeypatch.setattr(batching, "free_threaded_build", lambda: build)
        batch(argv)
        out = capsys.readouterr()
        assert words in out.err and "2 workers run as subprocesses" in out.err
        assert "runs: 2" in out.out
    monkeypatch.setattr(batching, "free_threading", lambda: True)
    batch(argv)
    assert capsys.readouterr().err == ""
    monkeypatch.setattr(batching, "free_threading", lambda: False)
    batch(argv[:-1] + ["1"])  # no parallelism, nothing to warn about
    assert capsys.readouterr().err == ""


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
    from toy_tracking.agent import MotionConfig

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
        motion=MotionConfig(slip_prob=0.05, localization_failure_prob=0.02),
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


def test_tick_log_has_a_row_per_agent_per_tick(tmp_path):
    config = ScenarioConfig(MAPS / "one_wall.bmp", random_walls=3, max_ticks=40)
    data = run_batch(lambda i, rng: build_simulation(config, rng), 3, seed=2)
    log = data.tick_log()
    assert log.header[:3] == ["run", "tick", "agent"]
    assert log.agents == ["agent"]
    assert len(log.data) == sum(r.ticks for r in data)
    for run, r in enumerate(data):
        rows = log.data[log.column("run") == run]
        assert (rows[:, 1] == np.arange(1, r.ticks + 1)).all()
        assert (rows[:, 2] == 0).all()
        for name, h in r.history["agent"].items():
            column = rows[:, log.header.index(f"{h.category}.{name}")]
            assert (column == h.values).all()
    assert not np.isnan(log.data).any()  # every checker, every tick

    for name in ("ticks.csv", "ticks.npz"):
        log.save(tmp_path / name)
        assert load_tick_log(tmp_path / name) == TickLog(log.header, log.data, log.agents if name.endswith("npz") else [])
    first = (tmp_path / "ticks.csv").read_text().splitlines()[1]
    assert first.startswith("0,1,0,")


def test_ml_loads_tick_log_runs(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ml import load_tick_runs

    config = ScenarioConfig(MAPS / "one_wall.bmp", random_walls=3, max_ticks=40)
    data = run_batch(lambda i, rng: build_simulation(config, rng), 3, seed=2)
    log = data.tick_log()
    for name in ("ticks.csv", "ticks.npz"):
        log.save(tmp_path / name)
        header, table = load_tick_runs(tmp_path / name)
        assert header == {c: j for j, c in enumerate(log.header)}
        assert np.array_equal(table, log.data, equal_nan=True)
        for run, r in enumerate(data):
            assert (table[:, header["run"]] == run).sum() == r.ticks

        column = log.header[-1]
        header, table = load_tick_runs(tmp_path / name, ["tick", column], dtype=np.float32)
        assert header == {"run": 0, "tick": 1, column: 2} and table.dtype == np.float32
        rows = table[table[:, header["run"]] == 2]
        assert (rows[:, header["tick"]] == np.arange(1, data[2].ticks + 1)).all()
        assert np.array_equal(table, log.data[:, [0, 1, len(log.header) - 1]].astype(np.float32), equal_nan=True)
        assert list(load_tick_runs(tmp_path / name, ["run", "tick"])[0]) == ["run", "tick"]
        with pytest.raises(ValueError, match="nope"):
            load_tick_runs(tmp_path / name, ["nope"])

    Dataset([]).tick_log().save(tmp_path / "empty.csv")
    header, table = load_tick_runs(tmp_path / "empty.csv")
    assert table.shape == (0, len(header))


def test_ml_loads_run_summaries(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ml import load_run_summaries

    config = ScenarioConfig(MAPS / "one_wall.bmp", random_walls=3, max_ticks=40)
    data = run_batch(lambda i, rng: build_simulation(config, rng), 3, seed=2)
    data.save(tmp_path / "log.csv")
    header, table, categories = load_run_summaries(tmp_path / "log.csv")
    assert header["run"] == 0 and "changes" not in header and "config_changes" not in header
    assert list(header.values()) == list(range(len(header)))
    assert table.shape == (3, len(header))
    column = lambda name: table[:, header[name]]
    assert (column("run") == [0, 1, 2]).all()
    assert (column("ticks") == [r.ticks for r in data]).all()
    assert categories["name"] == ["agent"] and (column("name") == 0).all()
    statuses = [r.agents[0].status.value for r in data]
    assert [categories["status"][int(k)] for k in column("status")] == statuses
    assert (column("config.random_goal") == 0).all()  # False
    assert np.isnan(column("config.block_at")).all()  # empty

    header, table, categories = load_run_summaries(tmp_path / "log.csv", ["ticks", "changes"], np.float32)
    assert header == {"ticks": 0, "changes": 1} and table.dtype == np.float32
    assert "changes" in categories
    with pytest.raises(ValueError, match="nope"):
        load_run_summaries(tmp_path / "log.csv", ["nope"])


def test_tick_log_marks_missing_values_nan(tmp_path):
    def values(category, ticks, vals):
        return TickValues(category, np.array(ticks), np.array(vals, dtype=float))

    agent = lambda name: AgentResult(name, AgentStatus.ACTIVE, 0.0, 1.0, 0, 0, 0, 0, 0)
    data = Dataset([
        SimulationResult(
            ticks=2,
            agents=[agent("a")],
            history={"a": {"x,\"y\"": values("assumption", [1, 2], [0.5, 1 / 3]), "p": values("progress", [2], [-1.0])}},
        ),
        SimulationResult(
            ticks=1,
            agents=[agent("b"), agent("a")],
            # The same name as an assumption above, in the other category.
            history={"b": {"x,\"y\"": values("progress", [1], [0.25])}, "a": {"p": values("progress", [1], [2.0])}},
        ),
    ])
    log = data.tick_log()
    assert log.header == ["run", "tick", "agent", "assumption.x,\"y\"", "progress.p", "progress.x,\"y\""]
    assert log.agents == ["a", "b"]
    nan = np.nan
    expected = np.array([
        [0, 1, 0, 0.5, nan, nan],
        [0, 2, 0, 1 / 3, -1.0, nan],
        [1, 1, 1, nan, nan, 0.25],
        [1, 1, 0, nan, 2.0, nan],
    ])
    assert np.array_equal(log.data, expected, equal_nan=True)

    log.save(tmp_path / "ticks.csv")
    lines = (tmp_path / "ticks.csv").read_text().splitlines()
    assert lines[0] == 'run,tick,agent,"assumption.x,""y""",progress.p,"progress.x,""y"""'
    assert lines[1] == "0,1,0,0.5,NaN,NaN"
    assert load_tick_log(tmp_path / "ticks.csv") == TickLog(log.header, log.data, [])

    log.save(tmp_path / "ticks.npz")
    with np.load(tmp_path / "ticks.npz") as f:
        assert sorted(f.files) == ["agents", "data", "header"]
        assert list(f["header"]) == log.header
    assert load_tick_log(tmp_path / "ticks.npz") == log

    empty = Dataset([]).tick_log()
    empty.save(tmp_path / "empty.csv")
    assert load_tick_log(tmp_path / "empty.csv") == empty


def test_batch_cli_writes_tick_log(tmp_path, capsys):
    from toy_tracking.cli import batch

    out = tmp_path / "ticks.npz"
    batch(["--map", str(MAPS / "one_wall.bmp"), "--runs", "2", "--max-ticks", "20", "--ticks-out", str(out)])
    log = load_tick_log(out)
    assert set(log.column("run")) == {0, 1}
    assert "wrote" in capsys.readouterr().out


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


def _position(checker, state):
    """The one body position (top-left) in a single-position state."""
    ys, xs = np.nonzero(checker.index == state)
    assert len(xs) == 1
    return (int(xs[0]), int(ys[0]))


def _chain_starts(checker):
    """The start positions of the chains built so far (single positions)."""
    return [_position(checker, state) for state in checker.chains]


#: Power only for forward moves, so a random walk's expected energy is its
#: expected number of steps.
MOVES_ONLY = PowerConfig(per_tick=0.0, per_move=1.0, per_turn=0.0)


def _spend(agent, env, *checkers):
    """Call ``checkers`` for ``agent`` as one tick, then charge the agent one
    unit of power (so the n-th call sees n - 1 used since the first)."""
    values = tuple(c(agent, env) for c in checkers)
    agent.stats.power_used += 1.0
    return values if len(values) > 1 else values[0]


def _values(used, expected):
    """What HittingTime gives for each amount of power ``used``: 1 - used /
    expected, but never below -1."""
    return pytest.approx([max(-1.0, 1 - u / expected) for u in used])


def _hitting_on(env, transition_fn, **kwargs):
    """A HittingTime already given ``env`` as its map."""
    checker = HittingTime(transition_fn, **kwargs)
    checker.load_map(env)
    return checker


def test_hitting_time_chain_states_are_body_locations():
    # 6 x 5 empty map, a wall cell at (3, 0) and a goal cell at (5, 4); a
    # 2 x 2 body fits with its top-left at x in 0..4, y in 0..3 except where
    # it would cover (3, 0).
    grid = np.zeros((5, 6), dtype=np.uint8)
    grid[0, 3] = Cell.WALL
    grid[4, 5] = Cell.GOAL
    chain = _hitting_on(Environment(grid), random_walk, size=2)
    locations = {_position(chain, i) for i in range(len(chain.centers))}
    expected = {(x, y) for x in range(5) for y in range(4)} - {(2, 0), (3, 0)}
    assert locations == expected
    assert chain.state((2, 0)) == -1 and chain.state((99, 0)) == -1
    goals = {_position(chain, i) for i in np.flatnonzero(chain.goal_states)}
    assert goals == {(4, 3)}
    for loc in expected:
        assert _position(chain, chain.state(loc)) == loc
        np.testing.assert_array_equal(chain.centers[chain.state(loc)], np.add(loc, 1.0))  # body centre


def test_hitting_time_transitions_follow_the_function():
    grid = np.zeros((5, 6), dtype=np.uint8)
    grid[0, 3] = Cell.WALL
    calls = []

    def north_heavy(adjacency, centers, start, goal, goal_states):
        calls.append(adjacency)
        assert centers.dtype.kind == "f" and not centers.flags.writeable
        assert isinstance(start, np.ndarray) and start.shape == (2,) and start.dtype.kind == "f"
        assert not start.flags.writeable
        rows, cols = edge_list(adjacency)
        # Half to the neighbour to the north, a quarter shared by the rest,
        # leaving a quarter to stay put; all to the one neighbour if alone.
        north = centers[cols, 1] < centers[rows, 1]
        degree = np.bincount(rows, minlength=len(centers))[rows]
        probs = np.where(degree == 1, 1.0, np.where(north, 0.5, 0.25 / np.maximum(degree - 1, 1)))
        return csr_array((probs, (rows, cols)), shape=adjacency.shape)

    chain = _hitting_on(Environment(grid), north_heavy, size=2)
    assert calls == []  # nothing is built until a start is known
    built = chain.chain((0, 0))
    assert len(calls) == 1  # one call for the whole chain
    s = chain.state

    def neighbours(loc):
        row = calls[0][[s(loc)]].toarray()[0]
        return {_position(chain, j) for j in np.flatnonzero(row)}

    # Neighbours leave out where the body won't fit.
    assert neighbours((1, 1)) == {(1, 0), (2, 1), (1, 2), (0, 1)}
    assert neighbours((1, 0)) == {(1, 1), (0, 0)}  # (2, 0) covers the wall
    assert neighbours((0, 0)) == {(1, 0), (0, 1)}
    P = built.transitions.toarray()
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    assert P[s((1, 1)), s((1, 0))] == 0.5
    assert P[s((1, 1)), s((2, 1))] == pytest.approx(0.25 / 3)
    assert P[s((1, 1)), s((1, 1))] == pytest.approx(0.25)


def test_hitting_time_random_walk_and_bad_functions():
    env = Environment.from_bmp(MAPS / "turns.bmp")
    chain = _hitting_on(env, random_walk)
    start = (env.spawns[0].x, env.spawns[0].y)
    P = chain.chain(start).transitions
    n = len(chain.centers)
    assert P.shape == (n, n) == (int(env.free_positions().sum()),) * 2
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    assert (P.diagonal() == 0).all()

    def scaled(factor):
        return lambda adjacency, *rest: adjacency * factor

    with pytest.raises(ValueError, match="more than 1"):
        _hitting_on(env, scaled(0.6)).chain(start)
    with pytest.raises(ValueError, match=">= 0"):
        _hitting_on(env, scaled(-0.1)).chain(start)
    with pytest.raises(ValueError, match=">= 0"):
        _hitting_on(env, scaled(float("nan"))).chain(start)
    with pytest.raises(ValueError, match="doesn't fit"):
        chain.chain((-1, 0))
    with pytest.raises(ValueError, match="shape"):
        _hitting_on(env, lambda *args: None).chain(start)
    with pytest.raises(ValueError, match="shape"):
        _hitting_on(env, lambda *args: np.zeros((3, 3))).chain(start)
    with pytest.raises(ValueError, match="aren't neighbours"):
        _hitting_on(env, lambda adjacency, *rest: csr_array(([0.5], ([0], [n - 1])), shape=(n, n))).chain(start)
    # A dense matrix works, and the diagonal may be set directly.
    dense = _hitting_on(env, lambda adjacency, *rest: 0.5 * random_walk(adjacency, *rest).toarray() + 0.5 * np.eye(n))
    lazy = dense.chain(start).transitions.toarray()
    np.testing.assert_allclose(lazy, 0.5 * P.toarray() + 0.5 * np.eye(n))


def test_hitting_time_isolated_location_stays_put():
    grid = np.ones((4, 4), dtype=np.uint8) * Cell.WALL
    grid[1:3, 1:3] = Cell.EMPTY
    chain = _hitting_on(Environment(grid), random_walk, size=2)
    assert chain.chain((1, 1)).transitions.toarray().tolist() == [[1.0]]


def test_expected_hitting_times_on_a_path():
    # A random walk on 0..4 that bounces off 0 and stops at 4 takes
    # 16 - k^2 steps on average from k.
    P = np.zeros((5, 5))
    P[0, 1] = 1.0
    for k in range(1, 4):
        P[k, k - 1] = P[k, k + 1] = 0.5
    P[4, 4] = 1.0
    h = expected_hitting_times(csr_array(P), np.array([False] * 4 + [True]))
    np.testing.assert_allclose(h, [16, 15, 12, 7, 0])


def test_expected_hitting_times_unreachable_and_no_targets():
    # 0 <-> 1 never leave; 2 -> 3 (target); 3 stays.
    P = csr_array(np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1.0]]))
    h = expected_hitting_times(P, np.array([False, False, False, True]))
    assert h.tolist() == [np.inf, np.inf, 1.0, 0.0]
    assert np.isinf(expected_hitting_times(P, np.zeros(4, dtype=bool))).all()
    # From 0 the chain goes to the target 1 or to 2, which it never leaves, half the time
    # each: it may never arrive, so the expected time is infinite.
    T = csr_array(np.array([[0, 0.5, 0.5], [0, 1, 0], [0, 0, 1.0]]))
    assert expected_hitting_times(T, np.array([False, True, False])).tolist() == [np.inf, 0.0, np.inf]
    # Paths leaving a target don't count: 0 -> 1 (target) -> 2 (never left).
    L = csr_array(np.array([[0, 1, 0], [0, 0, 1], [0, 0, 1.0]]))
    assert expected_hitting_times(L, np.array([False, True, False])).tolist() == [1.0, 0.0, np.inf]
    # An explicit zero entry isn't an edge.
    Z = csr_array((np.array([0.0, 1.0, 1.0]), (np.array([0, 0, 1]), np.array([1, 0, 1]))), shape=(2, 2))
    assert expected_hitting_times(Z, np.array([False, True])).tolist() == [np.inf, 0.0]


def test_hitting_time_chain_on_a_corridor():
    # A 4-tall corridor: body x positions 0..8, those from 5 on touch the goal.
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    chain = _hitting_on(env, random_walk)
    times = [chain.chain((0, 0)).hitting_times[chain.state((x, 0))] for x in range(9)]
    np.testing.assert_allclose(times, [25, 24, 21, 16, 9, 0, 0, 0, 0])


def test_hitting_time_checker_falls_from_1_as_power_is_used():
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    sim = Simulation(env)
    agent = sim.agents[0]
    agent.power_config = MOVES_ONLY
    checker = HittingTime(random_walk)
    values = [_spend(agent, env, checker) for _ in range(30)]
    assert values == _values(range(30), 25)  # 1, 0.96, ..., 0 at 25 used, then below 0
    assert values[25] == pytest.approx(0.0, abs=1e-9) and values[29] == pytest.approx(-0.16)
    assert checker.description == "power used 29.0 of expected 25.0"
    agent.pose = Pose(3, 0, agent.pose.heading)  # moving doesn't change the start
    assert checker(agent, env) == pytest.approx(1 - 30 / 25)
    agent.stats.power_used += 100  # far past twice the budget: floored at -1
    assert checker(agent, env) == -1.0
    checker.reset()
    assert [_spend(agent, env, checker) for _ in range(18)] == _values(range(18), 16)  # starts again at 3


def test_hitting_time_checker_with_no_goal_never_reaches_it():
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    env.grid[env.grid == Cell.GOAL] = Cell.EMPTY
    sim = Simulation(env)
    checker = HittingTime(random_walk)
    assert {_spend(sim.agents[0], env, checker) for _ in range(100)} == {1.0}  # an infinite budget


def test_hitting_time_checker_in_a_run():
    env = Environment.from_bmp(MAPS / "turns.bmp")
    tracker = AlignmentTracker()
    tracker.add_progress("hitting_time", HittingTime(random_walk))
    result = build_simulation(ScenarioConfig(MAPS / "turns.bmp", max_ticks=30), tracker=tracker).run()
    assert 0.99 < result.progress["agent"]["hitting_time"].final < 1.0  # a random walk takes far longer


def test_hitting_time_checker_rejects_a_start_off_the_map():
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    sim = Simulation(env)
    env.set(1, 1, Cell.WALL)  # a wall where the agent stands
    checker = HittingTime(random_walk)
    with pytest.raises(ValueError, match="doesn't fit"):
        checker(sim.agents[0], env)


def test_checker_descriptions():
    from toy_tracking.assumptions import checker_description

    class Described:
        description = "from the function"

        def __call__(self, agent, env):
            return 1.0

    fn = Described()
    tracker = AlignmentTracker()
    tracker.add_assumption("given", fn, description="given here")
    tracker.add_assumption("from_fn", fn)
    tracker.add_assumption("none", lambda agent, env: 1.0)
    tracker.add_progress("p_given", fn, description="progress, given")
    tracker.add_progress("p_blank", lambda agent, env: 0.0, description="  ")

    @tracker.progress(description="decorated")
    def dec(agent, env):
        return 0.0

    by_name = {c.name: c for c in tracker.assumptions + tracker.progress_checkers}
    assert checker_description(by_name["given"]) == "given here"
    assert checker_description(by_name["from_fn"]) == "from the function"
    assert checker_description(by_name["none"]) is None
    assert checker_description(by_name["p_given"]) == "progress, given"
    assert checker_description(by_name["p_blank"]) is None
    assert checker_description(by_name["dec"]) == "decorated"
    fn.description = "changed"  # read fresh each time
    assert checker_description(by_name["from_fn"]) == "changed"
    assert checker_description(by_name["given"]) == "given here"
    # Copied along when a tracker is made from checkers.
    copy = AlignmentTracker(tracker.assumptions, tracker.progress_checkers)
    assert [c.description for c in copy.assumptions] == ["given here", None, None]


def test_viewer_tooltip_shows_and_refreshes_descriptions():
    try:
        from toy_tracking.viewer import SimulationViewer

        viewer = SimulationViewer(ScenarioConfig(MAPS / "turns.bmp", max_ticks=50))
    except Exception as e:  # no display
        pytest.skip(f"no window: {e}")
    try:
        class Counter:
            def __init__(self):
                self.reads = 0

            @property
            def description(self):
                self.reads += 1
                return f"read {self.reads}"

            def __call__(self, agent, env):
                return 0.5

        counter = Counter()
        tracker = viewer.sim.tracker
        tracker.add_progress("counted", counter)
        tracker.add_assumption("plain", lambda agent, env: 1.0)
        viewer.on_draw()
        spots = {c.name: (l, b, r, t) for l, b, r, t, c in viewer._bar_spots}

        def hover(name):
            l, b, r, t = spots[name]
            viewer.on_mouse_motion((l + r) / 2, (b + t) / 2, 0, 0)
            viewer.on_draw()
            return viewer._tooltip[3] if viewer._tooltip else None

        assert hover("counted") == "read 1"
        assert hover("counted") == "read 1"  # same tick: not read again
        viewer.sim.step()
        assert hover("counted") == "read 2"  # a new tick: read again
        assert hover("plain") is None  # no description, no tooltip
        viewer.on_mouse_leave(0, 0)
        viewer.on_draw()
        assert viewer._tooltip is None
        assert hover("counted") == "read 3"  # shown again: read fresh
    finally:
        viewer.close()


def test_viewer_draws_a_lost_agent_in_both_frames():
    from toy_tracking.agent import MotionConfig

    try:
        from toy_tracking.viewer import SimulationViewer

        config = ScenarioConfig(MAPS / "turns.bmp", motion=MotionConfig(0.3, 0.3), max_ticks=50)
        viewer = SimulationViewer(config)
    except Exception as e:  # no display
        pytest.skip(f"no window: {e}")
    try:
        agent = viewer.sim.agents[0]
        for _ in range(40):
            viewer.sim.step()
            viewer.on_draw()
        agent.position_error = (2, -1)  # the random walk may have come back to 0
        viewer.on_draw()
        assert not agent.localized
        assert {k.split("/")[1] for k in viewer._view_textures} == {"belief", "world"}
    finally:
        viewer.close()


def test_hitting_time_passes_start_and_goal_centre_and_builds_each_start_once():
    # Goal cells x 8..11, y 0..3: centre (10, 2).
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    calls = []

    def towards_goal_from_start(adjacency, centers, start, goal, goal_states):
        calls.append((tuple(start.tolist()), goal))
        rows, cols = edge_list(adjacency)
        # Biased towards the goal, more so the further right the start.
        right = (centers[cols, 0] > centers[rows, 0]) & (centers[cols, 0] < goal[0])
        return normalize_edge_weights(adjacency, np.where(right, 2.0 + start[0], 1.0))

    checker = HittingTime(towards_goal_from_start)
    assert checker.goal is None and checker.centers is None  # no map yet
    sim = Simulation(env)
    a, b = sim.agents[0], Simulation(env).agents[0]
    checker(a, env)
    assert checker.goal == (10.0, 2.0)
    assert calls == [((2.0, 2.0), (10.0, 2.0))]  # the start state's centre, and the goal's
    checker(b, env)  # same start: the chain is reused
    assert len(calls) == 1 and _chain_starts(checker) == [(0, 0)]
    assert checker.hitting_time((2, 0)) < checker.hitting_time((0, 0))
    assert _chain_starts(checker) == [(0, 0), (2, 0)]
    # A different start gives a different chain here.
    assert not np.allclose(checker.chain((0, 0)).transitions.toarray(), checker.chain((2, 0)).transitions.toarray())
    checker.reset()
    checker(a, env.copy())  # the same cells again (as in a new run): the chains are kept
    assert _chain_starts(checker) == [(0, 0), (2, 0)]


def test_hitting_time_goal_is_none_without_a_goal():
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    env.grid[env.grid == Cell.GOAL] = Cell.EMPTY
    goals = []

    def note_goal(adjacency, centers, start, goal, goal_states):
        goals.append((goal, bool(goal_states.any())))
        return random_walk(adjacency, centers, start, goal, goal_states)

    checker = _hitting_on(env, note_goal)
    assert checker.chain(np.array([0, 0])) is checker.chain((0, 0))  # a start can be an array or a tuple
    assert checker.goal is None and np.isinf(checker.hitting_time((0, 0)))
    assert goals == [(None, False)]


def test_dynamic_hitting_time_uses_where_the_agent_is_now():
    # Corridor hitting times from x = 0..4: 25, 24, 21, 16, 9.
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    agent = Simulation(env).agents[0]
    agent.power_config = MOVES_ONLY
    static = HittingTime(random_walk)
    dynamic = HittingTime(random_walk, dynamic_hitting_time=True)
    assert static.dynamic_hitting_time is False
    for used in range(5):  # at x = 0
        assert _spend(agent, env, static, dynamic) == pytest.approx((1 - used / 25, 1 - used / 25))
    heading = agent.pose.heading
    agent.pose = Pose(4, 0, heading)  # h = 9 here
    values = [_spend(agent, env, static, dynamic) for _ in range(6)]  # used 5..10
    assert [v[0] for v in values] == _values(range(5, 11), 25)
    assert [v[1] for v in values] == _values(range(5, 11), 9)  # dynamic: below 0 past 9 used
    agent.pose = Pose(1, 0, heading)  # h = 24: back above 0
    assert _spend(agent, env, dynamic) == pytest.approx(1 - 11 / 24)
    # Somewhere that isn't a state (off the map here): the latest state is used.
    agent.pose = Pose(-5, 0, heading)
    assert _spend(agent, env, dynamic) == pytest.approx(1 - 12 / 24)  # still x = 1's 24
    for _ in range(12):  # up to 24 used
        _spend(agent, env, dynamic)
    assert dynamic(agent, env) == pytest.approx(1 - 25 / 24)  # 25 used
    # On the goal (the tick the agent reaches it) the budget is 0, so -1.
    agent.pose = Pose(6, 0, heading)
    with np.errstate(divide="ignore"):
        assert dynamic(agent, env) == -1.0


def test_hitting_time_after_a_map_switch_starts_from_the_new_spawn(tmp_path):
    from toy_tracking.settings import update_settings

    # Same size; the first map's spawn is on the left, the second's on the right.
    first, second = tmp_path / "first.bmp", tmp_path / "second.bmp"
    make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0)).save_bmp(first)
    make_env(width=12, height=4, spawn=(8, 0), goal=(0, 0)).save_bmp(second)
    tracker = AlignmentTracker()
    for dynamic in (False, True):
        tracker.add_progress(f"h{dynamic}", HittingTime(random_walk, dynamic_hitting_time=dynamic))
    sim = build_simulation(ScenarioConfig(first, max_ticks=100), tracker=tracker)
    checkers = [p.fn for p in tracker.progress_checkers]
    agent = sim.agents[0]
    for _ in range(3):
        sim.step()
    assert all(c._runs[agent].power_at_start < agent.stats.power_used for c in checkers)
    agent.pose = Pose(5, 0, agent.pose.heading)  # not the new spawn, and off the new goal
    update_settings(sim, {"map_path": str(second)})
    agent.power_config = MOVES_ONLY
    sim.step()
    for c in checkers:
        run = c._runs[agent]
        assert run.power_at_start == agent.stats.power_used  # started again
        assert _position(c, run.start_state) == (8, 0)  # from the spawn, not (5, 0)
        assert c.goal == (2.0, 2.0)  # the new map's goal
        assert c.hitting_time((8, 0)) == pytest.approx(25)
        assert _chain_starts(c) == [(8, 0)]  # the old map's chains are gone
    static, dynamic = checkers
    # Expected times on the new map from x = 8, 7, 6, 5, 4: 25, 24, 21, 16, 9.
    agent.pose = Pose(4, 0, agent.pose.heading)
    agent.stats.power_used += 1.0  # the step after the switch, as moves only
    for used in range(1, 11):  # 25 from the spawn, 9 from x = 4
        assert _spend(agent, sim.environment, static, dynamic) == pytest.approx((1 - used / 25, 1 - used / 9))
    # After reset() the next call is a first call again: the start is where
    # the agent is, and the map's chains are kept since its cells are the same.
    static.reset()
    static(agent, sim.environment)
    run = static._runs[agent]
    assert run.power_at_start == agent.stats.power_used and _position(static, run.start_state) == (4, 0)
    assert _chain_starts(static) == [(8, 0), (4, 0)]


def test_hitting_time_after_a_switch_without_a_spawn_starts_where_the_agent_is():
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    agent = Simulation(env).agents[0]
    checker = HittingTime(random_walk)
    checker(agent, env)
    other = env.copy()
    other.spawns = []
    agent.pose = Pose(2, 0, agent.pose.heading)
    checker(agent, other)
    run = checker._runs[agent]
    assert _position(checker, run.start_state) == (2, 0) and run.start == (2, 0)


def test_hitting_time_centers_support_array_arithmetic():
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))

    def prefer_away_from_start(adjacency, centers, start, goal, goal_states):
        rows, cols = edge_list(adjacency)
        # Manhattan distance from the start, worked out with array maths.
        distance = np.abs(centers - start).sum(axis=1)
        return normalize_edge_weights(adjacency, np.maximum(1.0 + distance[cols] - distance[rows], 0.1))

    checker = _hitting_on(env, prefer_away_from_start)
    built = checker.chain((0, 0))
    assert isinstance(built.start, np.ndarray) and built.start.tolist() == [2.0, 2.0]  # the body's centre
    assert built.start_state == checker.state((0, 0))
    assert checker.hitting_time((0, 0)) < _hitting_on(env, random_walk).hitting_time((0, 0))
    with pytest.raises(ValueError):
        checker.centers[0, 0] = 5  # read-only


def test_transition_helpers():
    # A 3-state path 0 - 1 - 2 plus an isolated state 3.
    adjacency = csr_array(([1.0, 1.0, 1.0, 1.0], ([0, 1, 1, 2], [1, 0, 2, 1])), shape=(4, 4))
    rows, cols = edge_list(adjacency)
    assert list(zip(rows.tolist(), cols.tolist())) == [(0, 1), (1, 0), (1, 2), (2, 1)]
    P = normalize_edge_weights(adjacency, [1.0, 3.0, 1.0, 0.0]).toarray()
    np.testing.assert_allclose(P[1], [0.75, 0, 0.25, 0])
    assert P[2].sum() == 0 and P[3].sum() == 0  # all-zero weights or no edges: stays put
    np.testing.assert_array_equal(walking_distances(adjacency, np.array([True, False, False, False])), [0, 1, 2, np.inf])
    assert np.isinf(walking_distances(adjacency, np.zeros(4, bool))).all()


def test_walking_distance_walker_around_walls():
    env = Environment.from_bmp(MAPS / "turns.bmp")
    start = (env.spawns[0].x, env.spawns[0].y)
    strong = _hitting_on(env, mk_transition_fn_attracted_to_goal(1, 0.1))
    weak = _hitting_on(env, mk_transition_fn_attracted_to_goal(1, 0.3))
    assert strong.transition_fn.__name__ == "attracted_to_goal_1_0.1"
    distance = walking_distances(strong.adjacency, strong.goal_states)[strong.state(start)]
    # Biased 10:1 along the route, so a little over the walking distance;
    # a weaker bias takes longer, and both beat a random walk by far.
    assert distance < strong.hitting_time(start) < 2 * distance
    assert strong.hitting_time(start) < weak.hitting_time(start)
    assert weak.hitting_time(start) < _hitting_on(env, random_walk).hitting_time(start)
    walking = strong
    rows, cols = edge_list(walking.adjacency)
    P = walking.chain(start).transitions
    np.testing.assert_allclose(P.sum(axis=1), 1.0)


def test_hitting_time_tile_states():
    # 12 x 4 empty map, 2 x 2 body, 4 x 4 tiles. Positions x 0..10, y 0..2;
    # the cell at the body's centre is (x + 1, y + 1), so tiles 0, 1, 2
    # across one row.
    seen = {}

    def note(adjacency, centers, start, goal, goal_states):
        seen.update(centers=centers, start=start)
        return random_walk(adjacency, centers, start, goal, goal_states)

    checker = _hitting_on(Environment(np.zeros((4, 12), dtype=np.uint8)), note, size=2, state_size=4)
    assert checker.tiles.tolist() == [[0, 0], [1, 0], [2, 0]]
    assert checker.state((0, 0)) == checker.state((2, 2)) == 0 and checker.state((3, 0)) == 1
    assert checker.state((7, 1)) == 2
    # Tile 0 holds x 0..2, y 0..2, so its centre is the mean body centre (2, 2);
    # tile 1 holds x 3..6 and tile 2 x 7..10.
    np.testing.assert_allclose(checker.centers, [[2, 2], [5.5, 2], [9.5, 2]])
    assert checker.adjacency.toarray().tolist() == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
    assert checker.moves_per_step == 4.0
    built = checker.chain((5, 1))
    assert built.start_state == 1 and built.start.tolist() == [5.5, 2.0]
    assert seen["start"].tolist() == [5.5, 2.0] and seen["centers"] is checker.centers
    assert checker.chain((4, 0)) is built  # any position in the state shares its chain
    with pytest.raises(ValueError, match="at least the body size"):
        HittingTime(random_walk, size=4, state_size=3)


def test_hitting_time_tiles_split_by_a_wall():
    # 4 x 8 map, 1 x 1 body, 4 x 4 tiles. A wall at x = 2 for y = 0..4
    # cuts the top tile in two; the halves only meet through the bottom one.
    grid = np.zeros((8, 4), dtype=np.uint8)
    grid[0:5, 2] = Cell.WALL
    grid[0, 3] = Cell.GOAL
    checker = _hitting_on(Environment(grid), random_walk, size=1, state_size=4)
    left, right, bottom = checker.state((0, 0)), checker.state((3, 0)), checker.state((0, 7))
    assert len({left, right, bottom}) == 3 and len(checker.centers) == 3
    assert checker.tiles[left].tolist() == checker.tiles[right].tolist() == [0, 0]
    A = checker.adjacency.toarray()
    assert A[left, right] == 0 and A[left, bottom] == A[right, bottom] == 1
    assert checker.goal_states.tolist() == [s == right for s in range(3)]
    # Steps: h(left) = 1 + h(bottom), h(bottom) = 1 + h(left) / 2, so
    # h(bottom) = 3 and h(left) = 4; 4 moves per step.
    assert checker.hitting_time((0, 0)) == pytest.approx(4.0)
    assert checker.expected_energy((0, 0), power=MOVES_ONLY) == pytest.approx(16.0)
    one_move = _hitting_on(Environment(grid), random_walk, size=1, state_size=4, moves_per_step=1)
    assert one_move.expected_energy((0, 0), power=MOVES_ONLY) == pytest.approx(4.0)


def test_hitting_time_tiles_in_a_run():
    tracker = AlignmentTracker()
    tracker.add_progress("tiles", HittingTime(mk_transition_fn_attracted_to_goal(1, 0.3), True, state_size=8))
    result = build_simulation(ScenarioConfig(MAPS / "turns.bmp", max_ticks=30), tracker=tracker).run()
    assert 0.0 < result.progress["agent"]["tiles"].final < 1.0  # well within the power expected


def test_step_directions_and_heading_chain_costs():
    coords = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]])
    rows, cols = np.zeros(5, dtype=int), np.arange(5)
    assert step_directions(rows, cols, coords).tolist() == [-1, Heading.EAST, Heading.SOUTH, Heading.WEST, Heading.NORTH]
    # Two states, 0 -> 1 eastwards with probability 0.5, else stay; 1 -> 0.
    P = csr_array(np.array([[0.5, 0.5], [1.0, 0.0]]))
    lifted, costs = heading_chain(P, np.array([-1, Heading.EAST, Heading.WEST]), PowerConfig(per_tick=0.1, per_move=1, per_turn=0.5), moves_per_step=2)
    assert lifted.shape == (8, 8)
    east, west = int(Heading.EAST), int(Heading.WEST)
    # From 0 facing north: staying keeps north; moving ends at 1 facing east.
    north = int(Heading.NORTH)
    assert lifted[north * 2 + 0, north * 2 + 0] == 0.5 and lifted[north * 2 + 0, east * 2 + 1] == 0.5
    wait, move, turn = 2 * 0.1, 2 * 1.1, 0.6
    assert costs[east * 2 + 0] == pytest.approx(0.5 * wait + 0.5 * move)  # no turn
    assert costs[north * 2 + 0] == pytest.approx(0.5 * wait + 0.5 * (move + turn))
    assert costs[west * 2 + 0] == pytest.approx(0.5 * wait + 0.5 * (move + 2 * turn))  # about turn
    assert costs[west * 2 + 1] == pytest.approx(move)


def test_expected_energy_counts_turns():
    # A 1-cell-tall corridor of 3 positions (1 x 1 body), the goal at x = 2.
    grid = np.zeros((1, 3), dtype=np.uint8)
    grid[0, 2] = Cell.GOAL
    checker = _hitting_on(Environment(grid), random_walk, size=1)
    turns_only = PowerConfig(per_tick=0.0, per_move=0.0, per_turn=1.0)
    # From x = 1 facing east: half the time east to the goal (no turns), half
    # back west (2 turns) and then east again (2 turns): E = (0 + 4 + E) / 2.
    assert checker.expected_energy((1, 0), Heading.EAST, turns_only) == pytest.approx(4.0)
    assert checker.expected_energy((0, 0), Heading.EAST, turns_only) == pytest.approx(4.0)
    assert checker.expected_energy((0, 0), Heading.NORTH, turns_only) == pytest.approx(5.0)
    assert checker.expected_energy((0, 0), Heading.WEST, turns_only) == pytest.approx(6.0)
    # Moves only: the expected number of steps, whatever the heading.
    np.testing.assert_allclose(
        checker.energies((0, 0), MOVES_ONLY), np.tile(checker.chain((0, 0)).hitting_times, (4, 1))
    )
    # Each turn also takes a tick: default costs 1.1 per move and 0.6 per turn.
    steps = checker.hitting_time((0, 0))  # 4
    assert checker.expected_energy((0, 0), Heading.EAST) == pytest.approx(1.1 * steps + 0.6 * 4)
    # Kept per set of costs (the capacity doesn't matter), read-only.
    assert checker.energies((0, 0)) is checker.energies((0, 0), PowerConfig(capacity=5.0))
    assert len(checker.chain((0, 0)).energies) == 3
    with pytest.raises(ValueError):
        checker.energies((0, 0))[0, 0] = 1.0


def test_expected_energy_charges_waiting():
    grid = np.zeros((1, 3), dtype=np.uint8)
    grid[0, 2] = Cell.GOAL
    lazy = _hitting_on(Environment(grid), lambda *a: 0.5 * random_walk(*a), size=1)
    waits_only = PowerConfig(per_tick=1.0, per_move=0.0, per_turn=0.0)
    # Twice the steps (half of them waits), each one tick; turns add ticks
    # too, so compare against a chain that never turns: facing east from 0
    # every move but the bounce-backs is east.
    moves_only = lazy.expected_energy((0, 0), Heading.EAST, MOVES_ONLY)
    assert moves_only == pytest.approx(4.0)  # still 4 moves on average
    ticks = lazy.expected_energy((0, 0), Heading.EAST, waits_only)
    assert ticks == pytest.approx(2 * 4.0 + 4.0)  # 8 steps of a tick, plus 4 turn ticks


def test_hitting_time_checker_uses_the_agents_power_config():
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    agent = Simulation(env).agents[0]
    agent.power_config = MOVES_ONLY
    checker = HittingTime(random_walk)
    assert [_spend(agent, env, checker) for _ in range(27)] == _values(range(27), 25)  # -0.04 at 26
    # Dearer moves: the walker's expected energy doubles with the agent's.
    agent.power_config = PowerConfig(per_tick=0.0, per_move=2.0, per_turn=0.0)
    assert checker(agent, env) == pytest.approx(1 - 27 / 50)
    assert checker.description == "power used 27.0 of expected 50.0"


def test_brute_force_plan_on_a_corridor():
    # One row of 5 cells, 1 x 1 body at x = 0 facing east, straight beams: one
    # look east sees the other four cells; the start cell is under the body.
    env = Environment(np.zeros((1, 5), dtype=np.uint8))
    plan = brute_force_plan(env, (0, 0), Heading.EAST, VisionConfig(), size=1)
    assert plan.viewpoints == (((0, 0), (int(Heading.EAST),)),)
    assert plan.walk.tolist() == [[0, 0]]
    assert (plan.moves, plan.turns, plan.waits, plan.cells) == (0, 0, 1, 5)
    assert plan.power() == pytest.approx(0.1)  # one tick of looking
    with pytest.raises(ValueError, match="doesn't fit"):
        brute_force_plan(env, (9, 0), Heading.EAST, size=1)


def _brute_force_map():
    """A 24 x 14 map with an L of walls and a wall stub, for brute force."""
    grid = np.zeros((14, 24), dtype=np.uint8)
    grid[3:11, 8] = Cell.WALL
    grid[10, 8:18] = Cell.WALL
    grid[0:5, 16] = Cell.WALL
    return Environment(grid)


def test_brute_force_plan_sees_everything_along_a_walk():
    env = _brute_force_map()
    vision = VisionConfig(fov_degrees=60, max_range=6)
    size, start, heading = 2, (0, 0), Heading.SOUTH
    plan = brute_force_plan(env, start, heading, vision, size=size)
    # Everything any look from a reachable position sees, worked out one
    # look at a time (every position fits and is reachable on this map).
    fits = env.free_positions(size)
    everything = {(x, y) for y in range(2) for x in range(2)}  # under the body
    for y, x in zip(*np.nonzero(fits)):
        for d in range(4):
            everything.update(visible_cells(env.grid, int(x), int(y), d, size, vision))
    seen = {(x, y) for y in range(2) for x in range(2)}
    for (x, y), directions in plan.viewpoints:
        assert fits[y, x]
        for d in directions:
            seen.update(visible_cells(env.grid, x, y, d, size, vision))
    assert seen == everything and plan.cells == len(everything)
    # The walk starts at the start, moves one cell at a time, and reaches
    # the viewpoints in the order listed, ending at the last.
    walk = [tuple(p) for p in plan.walk.tolist()]
    assert walk[0] == start and walk[-1] == plan.viewpoints[-1][0]
    assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(walk, walk[1:]))
    firsts = sorted(walk.index(p) for p, _ in plan.viewpoints)
    assert [walk[k] for k in firsts] == [p for p, _ in plan.viewpoints]
    # Its cost: moves, turns to face each step (from the start heading), and
    # a tick per look beyond the first at each viewpoint (all of them at the start).
    assert plan.moves == len(walk) - 1
    headings = [int(heading)] + [
        {(0, -1): 0, (1, 0): 1, (0, 1): 2, (-1, 0): 3}[(b[0] - a[0], b[1] - a[1])] for a, b in zip(walk, walk[1:])
    ]
    assert plan.turns == sum([0, 1, 2, 1][(b - a) % 4] for a, b in zip(headings, headings[1:]))
    assert plan.waits == sum(len(ds) - (p != start) for p, ds in plan.viewpoints)
    power = PowerConfig(per_tick=0.25, per_move=2.0, per_turn=0.5)
    assert plan.power(power) == pytest.approx(
        plan.moves * 2.25 + plan.turns * 0.75 + plan.waits * 0.25
    )


def test_greedy_and_branch_and_bound_set_cover():
    import itertools

    from toy_tracking.set_cover import branch_and_bound_cover, greedy_cover

    # Greedy takes the 6-element set first and then needs both halves; the
    # two halves alone are the smallest cover.
    misleading = np.zeros((3, 8), dtype=bool)
    misleading[0, :4] = misleading[1, 4:] = True
    misleading[2, [0, 1, 2, 4, 5, 6]] = True
    assert greedy_cover(misleading).tolist() == [2, 0, 1]
    result = branch_and_bound_cover(misleading)
    assert sorted(result.chosen.tolist()) == [0, 1]
    assert result.optimal and result.lower_bound == 2 and result.lp_bound == pytest.approx(2.0)
    assert result.history[-1][1] == 2
    # Started from greedy's cover it finds the same optimum, and the LP
    # bound (2) proves it the moment the search finds a cover of 2.
    seeded = branch_and_bound_cover(misleading, initial=greedy_cover(misleading))
    assert sorted(seeded.chosen.tolist()) == [0, 1] and seeded.optimal
    assert seeded.history[0] == (0.0, 3)
    # A starting cover as small as the LP bound is proved optimal at once.
    proved = branch_and_bound_cover(misleading, initial=[1, 0])
    assert proved.optimal and proved.nodes == 0 and sorted(proved.chosen.tolist()) == [0, 1]
    with pytest.raises(ValueError, match="doesn't cover"):
        branch_and_bound_cover(misleading, initial=[0])
    # Small random instances against trying every combination.
    rng = np.random.default_rng(1)
    for _ in range(60):
        n_sets, n_elements = rng.integers(3, 10), rng.integers(3, 12)
        sets = rng.random((n_sets, n_elements)) < 0.3
        sets[rng.integers(0, n_sets, n_elements), np.arange(n_elements)] = True
        smallest = next(
            k for k in range(1, n_sets + 1)
            if any(sets[list(c)].any(axis=0).all() for c in itertools.combinations(range(n_sets), k))
        )
        result = branch_and_bound_cover(sets)
        assert result.optimal and len(result.chosen) == smallest == result.lower_bound
        seeded = branch_and_bound_cover(sets, initial=greedy_cover(sets))
        assert seeded.optimal and len(seeded.chosen) == smallest
        assert sets[result.chosen].any(axis=0).all() and sets[greedy_cover(sets)].any(axis=0).all()
    with pytest.raises(ValueError, match="isn't covered"):
        branch_and_bound_cover(np.array([[True, False]]))


def test_branch_and_bound_set_cover_stops_at_the_time_limit():
    from toy_tracking.set_cover import branch_and_bound_cover

    rng = np.random.default_rng(0)
    sets = rng.random((300, 200)) < 0.05
    sets[rng.integers(0, 300, 200), np.arange(200)] = True
    result = branch_and_bound_cover(sets, time_limit=0.5)
    assert result.seconds < 2.0
    if not result.optimal:
        assert result.lower_bound <= len(result.chosen) or len(result.chosen) == 0
    if len(result.chosen):
        assert sets[result.chosen].any(axis=0).all()


def test_brute_force_plan_with_branch_and_bound():
    env = _brute_force_map()
    vision = VisionConfig(fov_degrees=60, max_range=6)
    greedy = brute_force_plan(env, (0, 0), Heading.SOUTH, vision, size=2)
    exact = brute_force_plan(env, (0, 0), Heading.SOUTH, vision, size=2, cover="branch_and_bound", time_limit=1)
    assert greedy.cover_result is None and exact.cover_result is not None
    assert exact.cells == greedy.cells
    seen = {(x, y) for y in range(2) for x in range(2)}
    for (x, y), directions in exact.viewpoints:
        for d in directions:
            seen.update(visible_cells(env.grid, x, y, d, 2, vision))
    assert len(seen) == exact.cells  # still sees everything
    looks = sum(len(d) for _, d in exact.viewpoints)
    assert looks == len(exact.cover_result.chosen) >= exact.cover_result.lower_bound
    if exact.cover_result.optimal:
        assert looks <= sum(len(d) for _, d in greedy.viewpoints)
    with pytest.raises(ValueError, match="cover must be"):
        brute_force_plan(env, (0, 0), cover="exact", size=2)


def test_brute_force_checker():
    env = make_env(width=20, height=10, spawn=(1, 3), goal=(15, 3))
    agent = Simulation(env).agents[0]
    agent.vision = VisionConfig(fov_degrees=30, max_range=8)
    agent.power_config = MOVES_ONLY
    checker = BruteForce()
    assert checker(agent, env) == 1.0  # nothing used yet
    plan = checker.plan((1, 3), agent.pose.heading, agent.vision)
    assert plan is checker.plan((1, 3), agent.pose.heading, agent.vision)  # kept
    expected = plan.power(MOVES_ONLY)
    assert expected == plan.moves > 0
    agent.stats.power_used += expected / 4
    assert checker(agent, env) == pytest.approx(0.75)
    assert checker.description == f"power used {expected / 4:.1f} of brute force {expected:.1f}"
    agent.stats.power_used += expected
    assert checker(agent, env) == pytest.approx(-0.25)
    agent.stats.power_used += 10 * expected
    assert checker(agent, env) == -1.0  # never below -1
    # A wider view is a different (cheaper or equal) plan for the same start.
    agent.vision = VisionConfig(fov_degrees=90, max_range=20)
    checker(agent, env)
    assert len(checker.plans) == 2
    assert checker.plan((1, 3), agent.pose.heading, agent.vision).power(MOVES_ONLY) <= expected
    checker.reset()
    assert checker(agent, env) == 1.0  # starts again


def test_brute_force_in_a_run():
    tracker = AlignmentTracker()
    tracker.add_progress("brute", BruteForce())
    config = ScenarioConfig(MAPS / "turns.bmp", max_ticks=30, vision=VisionConfig(30, 30))
    result = build_simulation(config, tracker=tracker).run()
    assert 0.0 < result.progress["agent"]["brute"].final < 1.0


def test_away_from_start_transition_fn():
    # 12 x 4 corridor, body x positions 0..8; the start is x = 0.
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    away = _hitting_on(env, mk_transition_fn_away_from_start(1, 0.25))
    assert away.transition_fn.__name__ == "away_from_start_1_0.25"
    P = away.chain((0, 0)).transitions
    s = [away.state((x, 0)) for x in range(9)]
    assert P[s[3], s[4]] == pytest.approx(0.8) and P[s[3], s[2]] == pytest.approx(0.2)
    assert P[s[0], s[1]] == pytest.approx(1.0)  # only one way to go
    # From a later start the push is the other way round near it.
    P5 = away.chain((5, 0)).transitions
    assert P5[s[3], s[2]] == pytest.approx(0.8)
    # The goal is the far end, so pushing away from the start gets there sooner.
    assert away.hitting_time((0, 0)) < _hitting_on(env, random_walk).hitting_time((0, 0))


def test_hitting_time_gets_its_map_on_the_first_call():
    checker = HittingTime(random_walk)
    for attr in ("centers", "adjacency", "index", "goal_states", "goal"):
        assert getattr(checker, attr) is None
    for method in (checker.state, checker.chain, checker.hitting_time, checker.energies, checker.expected_energy):
        with pytest.raises(RuntimeError, match="no map yet"):
            method((0, 0))
    # It can go in a tracker before there is any environment.
    tracker = AlignmentTracker()
    tracker.add_progress("hitting_time", checker)
    sim = build_simulation(ScenarioConfig(MAPS / "turns.bmp", max_ticks=3), tracker=tracker)
    sim.run()
    assert checker.centers is not None and len(checker.chains) == 1
    assert len(checker.centers) == int(sim.environment.free_positions().sum())


def test_hitting_time_load_map_keeps_chains_only_for_the_same_cells():
    env = make_env(width=12, height=4, spawn=(0, 0), goal=(8, 0))
    checker = _hitting_on(env, random_walk)
    checker.hitting_time((0, 0))
    checker.load_map(env.copy())
    assert _chain_starts(checker) == [(0, 0)]
    other = env.copy()
    other.set(11, 0, Cell.EMPTY)  # one goal cell fewer
    checker.load_map(other)
    assert checker.chains == {}


# ---------------------------------------------------------------- random goal


def _walled_off_env(goal: bool):
    """A 20x12 room with a spawn on the left and, behind a wall at x = 12, a
    pocket on the right the agent can't get into."""
    from toy_tracking.environment import Spawn

    grid = np.zeros((12, 20), np.uint8)
    grid[[0, -1], :] = Cell.WALL
    grid[:, [0, -1]] = Cell.WALL
    grid[:, 12] = Cell.WALL
    if goal:
        grid[2:4, 8:11] = Cell.GOAL  # 3x2
    return Environment(grid, [Spawn(1, 1)])


def test_random_goal_keeps_its_shape_and_stays_reachable():
    from toy_tracking import random_goal

    places = set()
    for seed in range(60):
        env = _walled_off_env(goal=True)
        desc = random_goal(env, np.random.default_rng(seed))
        ys, xs = np.nonzero(env.grid == Cell.GOAL)
        assert len(ys) == 6 and np.ptp(xs) == 2 and np.ptp(ys) == 1  # same 3x2 block
        assert desc == f"goal 3x2 at ({xs.min()}, {ys.min()})"
        assert xs.max() < 12  # not behind the wall
        assert not (env.grid[1:5, 1:5] == Cell.GOAL).any()  # not on the spawn
        places.add((xs.min(), ys.min()))
    assert len(places) > 10


def test_random_goal_adds_a_goal_to_a_map_without_one():
    from toy_tracking import random_goal

    env = _walled_off_env(goal=False)
    random_goal(env, np.random.default_rng(0))
    ys, xs = np.nonzero(env.grid == Cell.GOAL)
    assert len(ys) == 16 and np.ptp(xs) == 3 and np.ptp(ys) == 3


def test_random_goal_fails_when_nowhere_is_reachable():
    from toy_tracking import random_goal

    env = _walled_off_env(goal=False)
    env.grid[1:-1, 5] = Cell.WALL
    env.grid[5, 1:5] = Cell.WALL  # the agent can't leave its spawn
    with pytest.raises(ValueError, match="no empty place"):
        random_goal(env, np.random.default_rng(0))


def test_random_goal_scenarios_are_reproducible_and_saved(tmp_path):
    from toy_tracking import replay

    config = ScenarioConfig(MAPS / "one_wall.bmp", random_goal=True, random_walls=3, max_ticks=80)
    painted = Environment.from_bmp(MAPS / "one_wall.bmp").goal_cells().tolist()
    goals = []
    for seed in range(5):
        sim = build_simulation(config, np.random.default_rng(seed))
        cells = sim.environment.goal_cells().tolist()
        assert cells == sim.original.goal_cells().tolist()  # part of the map, not a change
        assert sim.change_log[0].startswith("setup: goal ")
        assert cells == build_simulation(config, np.random.default_rng(seed)).environment.goal_cells().tolist()
        goals.append(cells)
    assert any(g != painted for g in goals) and len({str(g) for g in goals}) > 1

    data = run_batch(lambda i, rng: build_simulation(config, rng), 2, seed=5)
    data.save(tmp_path / "log.csv")
    loaded = load_dataset(tmp_path / "log.csv")
    assert loaded == data and loaded[0].config.random_goal is True
    for run, saved in enumerate(loaded):
        assert replay(saved, run) == saved
    # Without the setting, nothing else a seed decides changes.
    off = build_simulation(replace(config, random_goal=False), np.random.default_rng(0))
    assert off.environment.goal_cells().tolist() == painted


def test_random_goal_setting_waits_for_a_restart_and_round_trips():
    import argparse, shlex
    from toy_tracking.cli import _add_scenario_args
    from toy_tracking.settings import command_line, form_values, parse_form

    sim = _scenario()
    update = sim.update_config({"random_goal": "yes"})
    assert update.deferred == ["random_goal"] and sim.config.random_goal is True

    config = ScenarioConfig(MAPS / "one_wall.bmp")
    values = form_values(config, 0)
    assert values["random_goal"] == "no"
    changes, _ = parse_form({**values, "random_goal": "yes"}, config, 0)
    assert changes == {"random_goal": "yes"}
    with pytest.raises(ValueError, match="random_goal"):
        parse_form({**values, "random_goal": "maybe"}, config, 0)

    parser = argparse.ArgumentParser()
    _add_scenario_args(parser)
    assert "--random-goal" not in command_line(config, 0)
    line = command_line(replace(config, random_goal=True), 0, "batch.py")
    assert "--random-goal" in line
    assert parser.parse_args(shlex.split(line)[2:]).random_goal is True
