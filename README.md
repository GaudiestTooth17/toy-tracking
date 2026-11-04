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
| B | left pane: original map / the agent's belief |
| R | reset |
| click (right pane) | add or remove a wall in the modified environment |
| ESC | quit |

The left pane shows the original environment. The right pane shows the modified (true) environment, with added walls in dark red and removed walls in pink. The orange line is the agent's planned path, and the yellow outline marks the cells its sensor sees.

## Batch runs

```
python batch.py maps/turns.bmp --runs 100 --random-walls 4 --out results.csv
```

This prints a summary (success rate, power used, how often each assumption broke) and writes one CSV row per run. Each batch is reproducible from `--seed`.

## Shared options (`view.py` and `batch.py`)

| Option | Default | Meaning |
| --- | --- | --- |
| `--capacity` | 1000 | starting power |
| `--tick-cost` | 0.1 | power per tick |
| `--move-cost` | 1.0 | power per forward move |
| `--turn-cost` | 0.5 | power per 90° turn |
| `--heading` | east | initial facing |
| `--sensor-range` | 1 | how many cells ahead the agent senses |
| `--random-walls N` | 0 | add N random wall segments to the modified environment |
| `--block-at T` | – | at tick T, drop a wall onto the agent's planned path |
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
def path_unchanged(agent, env):
    return 1.0 if (agent.belief.grid == env.grid).all() else 0.0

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
- `toy_tracking/agent.py` – the `Agent` base class, `AStarAgent` (plans on its belief, which starts as the original map, senses ahead and replans), and `plan_path` (A* over x, y and heading that minimises power)
- `toy_tracking/simulation.py` – `Simulation` (runs actions against the true environment, charges power, supports multiple agents)
- `toy_tracking/assumptions.py` – `AssumptionTracker` and the example assumptions
- `toy_tracking/scenarios.py`, `batch.py`, `viewer.py` (arcade), `cli.py`
- `tools/make_maps.py` – generates the example maps
