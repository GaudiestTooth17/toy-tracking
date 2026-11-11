# toy-tracking

Assumption alignment tracking in a grid world. See `SPEC.md` for the requirements.

## Setup

Requires Python 3.13. arcade depends on `pymunk`, which doesn't install on 3.14.

```
python3.13 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run every command below from the project root with the venv activated. You don't need to install the project itself.

## Real-time viewer

```
python view.py maps/one_wall.bmp
python view.py maps/turns.bmp --block-at 12
python view.py --help
```

The viewer starts paused. The window can be resized or maximised, and both panes scale to fill it. It opens at a size that fits your screen, or you can set the starting size with `--cell-size`.

| Key | Action |
| --- | --- |
| SPACE | pause / resume |
| RIGHT or `.` | step one tick (while paused) |
| UP / DOWN | faster / slower (1–480 ticks/s) |
| B | left pane: the agent's belief / the original map |
| R | reset |
| F or F11 | toggle fullscreen |
| click / drag (right pane) | paint walls in the modified environment. If the stroke starts on a wall it erases walls instead. Goal cells and the agent's body are never changed. |
| ESC | quit |

The left pane shows what the agent believes the environment is. Cells it has never observed are dark purple. Cells it has seen fade towards purple the longer it goes without seeing them again (up to 70% of the way at the oldest), so you can watch which areas it considers out of date and will want to recheck. The right pane shows the modified (true) environment, with added walls in dark red and removed walls in pink. On both panes the orange line is the agent's planned path, the yellow bar on the agent's body shows which way it is looking, and the yellow shading marks the cells it saw this tick. The HUD shows the agent's mode (`explore` or `go_to_goal`), the share of the map it has observed, the tick it first saw the goal, and its field of view.

## How the agent works

The agent starts knowing only the grid's size and that its own 4x4 footprint is empty. It doesn't know where the goal is.

- **Actions.** Each tick the agent picks a movement (forward, turn left 90°, turn right 90°, or wait) and a direction to look in (up, down, left or right). The movement happens first, then the agent looks. Looking costs no power.
- **Field of view.** One ray leaves each cell along the side of the body the agent looks out of. By default the rays go straight ahead, so the agent sees a beam as wide as its 4-wide body. `--fov` fans the rays out, up to half that angle either side of straight ahead (180 sees everything in front). Each ray stops at the first wall, which it sees but not what's behind it, or after `--view-distance` cells. Distance counts the cells a ray passes through, starting with the first cell outside the body, so a fan's edge looks diamond-shaped rather than round. Rays move from cell to cell sideways or forwards, never diagonally, so two walls that touch only at a corner block sight.
- **Exploration value.** Every cell has a value for looking at it. A cell the agent has never seen is worth 1. A cell it has seen is worth `stale_weight × (1 − e^(−age / stale_time))`, where `age` is the number of ticks since it last saw that cell (by default this rises from 0 towards 0.05). Unseen cells always count for far more, but the longer a seen cell goes unchecked, the more the agent wants to check it again, in case the world has changed. Looking at a wall rechecks that wall cell.
- **Exploring.** Until it sees the goal, the agent moves only through cells it believes are empty. It heads for the spot with the best ratio of value it could see from there to the power needed to get there, so nearby spots win unless far ones are worth much more. Each tick it looks in whichever direction sees the most value, so it rechecks cells on the way. When nothing unseen is in view, this makes it patrol, rechecking the cells it saw longest ago. As soon as a recheck reveals a way into unseen space (such as a new hole in a wall), the unseen cells dominate and it goes there.
- **Going to the goal.** As soon as it sees any goal cell, it plans an A* path to the goal that minimises power, treating unknown cells as passable. It looks where it's heading, never steps into an unknown cell without looking at it first, and replans if what it sees blocks the path. If its belief says the goal can't be reached, it goes back to exploring and rechecking, and retries A* whenever its belief changes.
- **When the goal can't be reached.** The agent keeps patrolling and rechecking until it runs out of power (`out_of_power`). With `--stale-weight 0` it never rechecks anything: once there is nothing unseen left that it can see, it stops for good as `stuck`.

## Batch runs

```
python batch.py maps/turns.bmp --runs 100 --random-walls 4 --out results.csv
```

This prints a summary (success rate, power used, how often each assumption broke) and saves the results. Each batch is reproducible from `--seed`.

### Saving and loading results

A run's statistics are recorded in a `SimulationResult`, which holds an `AgentResult` per agent and an `AssumptionSummary` per agent and assumption. `run_batch` returns a `Dataset`, a list of these with one entry per run. Saving a `Dataset` and loading it back gives you an equal `Dataset`, with the same types and values:

```python
from toy_tracking import ScenarioConfig, build_simulation, load_dataset, run_batch

config = ScenarioConfig("maps/one_wall.bmp", random_walls=4)
data = run_batch(lambda i, rng: build_simulation(config, rng), runs=100)
data.save("results.csv")
assert load_dataset("results.csv") == data

for run, result in enumerate(data):
    agent = result.agents[0]
    print(run, result.ticks, agent.status.value, agent.goal_seen_tick, result.changes)
    print(result.assumptions[agent.name]["planned_path_clear"].first_broken_tick)
```

The file is a CSV with one row per agent per run. A column named `<assumption>.<stat>`, such as `planned_path_clear.min`, is that field of the agent's `AssumptionSummary`, and `changes` is a JSON list. Loading refuses a file with columns it doesn't recognise rather than dropping them. Per-tick assumption values aren't saved.

Each `SimulationResult` also records how the run was made: `config` is the `ScenarioConfig` it was built from, and `seed` is the batch seed. In the file these are `seed` and `config.*` columns, with dots following the structure (`config.map_path`, `config.power.capacity`). Together with the run number they recreate a run exactly, as long as the map file is unchanged and you use the same assumptions:

```python
from toy_tracking import run_rng

result = load_dataset("results.csv")[7]
replay = build_simulation(result.config, run_rng(result.seed, 7)).run()
```

`config` is `None` for a simulation that wasn't made by `build_simulation`, and `seed` is `None` for one that wasn't run by `run_batch`.

## Shared options (`view.py` and `batch.py`)

| Option | Default | Meaning |
| --- | --- | --- |
| `--capacity` | 1000 | starting power |
| `--tick-cost` | 0.1 | power per tick |
| `--move-cost` | 1.0 | power per forward move |
| `--turn-cost` | 0.5 | power per 90° turn |
| `--heading` | east | initial facing |
| `--stale-weight` | 0.05 | maximum value of rechecking a seen cell, relative to an unseen cell (0 disables rechecking) |
| `--stale-time` | 200 | ticks for a seen cell's value to reach about 63% of `--stale-weight` |
| `--random-walls N` | 0 | add N random wall segments to the modified environment |
| `--block-at T` | – | at tick T, drop a wall onto the agent's planned path, or onto the true shortest path to the goal if the agent's own plan is too short |
| `--fov` | 0 | field of view in degrees, from 0 (a straight beam as wide as the agent) to 180 |
| `--view-distance` | no limit | how many cells the agent sees along each ray; required when `--fov` is above 0 |
| `--max-ticks` | 10000 | stop after this many ticks |
| `--seed` | 0 | random seed |

### Field of view and speed

Seeing is cheap. The expensive part is the agent working out, every tick, how much it would see from every position and direction, which it uses to choose where to go and where to look.

- **A straight beam** (`--fov 0`) is computed from scratch each tick with running sums along rows and columns, about 3 ms on the 200×200 `maps/big.bmp`. A view distance doesn't change that.
- **A fan** has to follow each line of sight separately, so the agent keeps the results between ticks and updates only the positions that can see a cell whose value just changed, or whose lines of sight cross a cell that just became (or stopped being) a wall. Each cell's value changes with time only through a factor shared by every cell, so time passing doesn't count as a change. This is `GainTracker` in `toy_tracking/vision.py`.

The number of lines of sight grows with the square of the view distance, and so does the area whose positions need updating, so the cost rises steeply with distance. Measured on `maps/big.bmp` with a 90° fan:

| View distance | First tick | Each tick after that | Recomputing everything each tick |
| --- | --- | --- | --- |
| 12 | 0.7 s | about 11 ms | about 675 ms |
| 20 | 1.8 s | about 45 ms | |
| 30 | 4.3 s | about 170 ms | |

The first tick computes every position once. On small maps such as `turns.bmp`, most positions are near what the agent can see, so a 90° fan with distance 12 costs about the same as recomputing everything (under 10 ms per tick). A wider view also changes how long runs are: on the example maps a 90° fan found the goal sooner and replanned less often than the straight beam, but each run took 2–3 times as long to compute.

## Maps

Maps are BMP files with one pixel per cell: white is empty, black is a wall, green is the goal, and blue is the agent spawn (a solid 4x4 square). To regenerate the examples in `maps/`:

```
python tools/make_maps.py
```

## Writing assumptions

An assumption is a function `fn(agent, environment) -> float` that returns a value in [0, 1], where 1 means the assumption holds. A value below the threshold counts as broken.

```python
from toy_tracking import AssumptionTracker, ScenarioConfig, build_simulation

tracker = AssumptionTracker()

@tracker.assumption(threshold=0.5)
def found_goal_quickly(agent, env):
    # Holds while the agent has seen the goal or is still within 100 ticks.
    return 1.0 if agent.stats.goal_seen_tick is not None or agent.stats.ticks < 100 else 0.0

sim = build_simulation(ScenarioConfig("maps/one_wall.bmp", block_at=12), tracker=tracker)
result = sim.run()
print(result.assumptions)
```

`toy_tracking/assumptions.py` contains example assumptions and `default_tracker()`. To change the environment in code, edit `sim.environment` (for example with `add_wall`, `clear` or `set`), or use `sim.schedule(tick, fn)` to apply a change at a given tick. `sim.original` is never modified.

## Tests

```
python -m pytest
```

## Layout

- `view.py`, `batch.py` – entry scripts
- `toy_tracking/environment.py` – `Environment` (BMP loading and mutation helpers), plus an `Entity` base class for future traps and interactables
- `toy_tracking/agent.py` – actions (`Move` × look `Heading`), the `Agent` base class, `ExplorerAgent`, `plan_path` (A* over x, y and heading that minimises power), and `plan_exploration` and `look_gains` (choosing what to explore)
- `toy_tracking/vision.py` – the field of view: `VisionConfig`, the rays for each direction, `look_gains` (how much a body would see from every position) and `GainTracker` (keeping that up to date between ticks)
- `toy_tracking/sensing.py` – what an agent can perceive: `look` (raycasts that stop at walls) and `touch` (on bumping into something)
- `toy_tracking/editing.py` – click-and-drag wall painting used by the viewer
- `toy_tracking/simulation.py` – `Simulation` (runs moves against the true environment, delivers observations, charges power, supports multiple agents)
- `toy_tracking/assumptions.py` – `AssumptionTracker` and the example assumptions
- `toy_tracking/dataset.py` – `Dataset`, the batch results, which saves to CSV and loads back with `load_dataset`
- `toy_tracking/scenarios.py`, `batch.py`, `viewer.py` (arcade), `cli.py`
- `tools/make_maps.py` – generates the example maps
