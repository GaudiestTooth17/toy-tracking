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

The viewer starts paused.

| Key | Action |
| --- | --- |
| SPACE | pause / resume |
| RIGHT or `.` | step one tick (while paused) |
| UP / DOWN | faster / slower (1–480 ticks/s) |
| B | left pane: the agent's belief / the original map |
| R | reset |
| click / drag (right pane) | paint walls in the modified environment. If the stroke starts on a wall it erases walls instead. Goal cells and the agent's body are never changed. |
| ESC | quit |

The left pane shows what the agent believes the environment is. Cells it has never observed are dark purple. Cells it has seen fade towards purple the longer it goes without seeing them again (up to 70% of the way at the oldest), so you can watch which areas it considers out of date and will want to recheck. The right pane shows the modified (true) environment, with added walls in dark red and removed walls in pink. On both panes the orange line is the agent's planned path, the yellow bar on the agent's body shows which way it is looking, and the yellow beam marks the cells it saw this tick. The HUD shows the agent's mode (`explore` or `go_to_goal`), the share of the map it has observed, and the tick it first saw the goal.

## How the agent works

The agent starts knowing only the grid's size and that its own 4x4 footprint is empty. It doesn't know where the goal is.

- **Actions.** Each tick the agent picks a movement (forward, turn left 90°, turn right 90°, or wait) and a direction to look in (up, down, left or right). The movement happens first. Then the agent sees everything in a straight line in the look direction: one ray per row or column of its 4-wide body, each stopping at the first wall. The wall itself is seen, but nothing behind it. Looking costs no power.
- **Exploration value.** Every cell has a value for looking at it. A cell the agent has never seen is worth 1. A cell it has seen is worth `stale_weight × (1 − e^(−age / stale_time))`, where `age` is the number of ticks since it last saw that cell (by default this rises from 0 towards 0.05). Unseen cells always count for far more, but the longer a seen cell goes unchecked, the more the agent wants to check it again, in case the world has changed. Looking at a wall rechecks that wall cell.
- **Exploring.** Until it sees the goal, the agent moves only through cells it believes are empty. It heads for the spot with the best ratio of value it could see from there to the power needed to get there, so nearby spots win unless far ones are worth much more. Each tick it looks in whichever direction sees the most value, so it rechecks cells on the way. When nothing unseen is in view, this makes it patrol, rechecking the cells it saw longest ago. As soon as a recheck reveals a way into unseen space (such as a new hole in a wall), the unseen cells dominate and it goes there.
- **Going to the goal.** As soon as it sees any goal cell, it plans an A* path to the goal that minimises power, treating unknown cells as passable. It looks where it's heading, never steps into an unknown cell without looking at it first, and replans if what it sees blocks the path. If its belief says the goal can't be reached, it goes back to exploring and rechecking, and retries A* whenever its belief changes.
- **When the goal can't be reached.** The agent keeps patrolling and rechecking until it runs out of power (`out_of_power`). With `--stale-weight 0` it never rechecks anything: once there is nothing unseen left that it can see, it stops for good as `stuck`.

## Batch runs

```
python batch.py maps/turns.bmp --runs 100 --random-walls 4 --out results.csv
```

This prints a summary (success rate, power used, how often each assumption broke) and writes one CSV row per run, including the tick the goal was first seen (`goal_seen_tick`) and the share of the map observed (`observed_fraction`). Each batch is reproducible from `--seed`.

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
| `--max-ticks` | 10000 | stop after this many ticks |
| `--seed` | 0 | random seed |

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
- `toy_tracking/sensing.py` – what an agent can perceive: `look` (raycasts that stop at walls) and `touch` (on bumping into something)
- `toy_tracking/editing.py` – click-and-drag wall painting used by the viewer
- `toy_tracking/simulation.py` – `Simulation` (runs moves against the true environment, delivers observations, charges power, supports multiple agents)
- `toy_tracking/assumptions.py` – `AssumptionTracker` and the example assumptions
- `toy_tracking/scenarios.py`, `batch.py`, `viewer.py` (arcade), `cli.py`
- `tools/make_maps.py` – generates the example maps
