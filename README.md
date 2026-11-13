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

The settings window uses tkinter, which comes with most Python installs. If `import tkinter` fails, install it for your Python 3.13 (for example `sudo apt install python3.13-tk` on Debian or Ubuntu, or `brew install python-tk@3.13` on macOS). Everything else works without it.

## Real-time viewer

```
python view.py --map maps/one_wall.bmp
python view.py --map maps/turns.bmp --block-at 12
python view.py --map maps/big.bmp --settings
python view.py --help
```

The viewer starts paused. The window can be resized or maximised, and both panes scale to fill it. It opens at a size that fits your screen, or you can set the starting size with `--cell-size`.

| Key | Action |
| --- | --- |
| SPACE | pause / resume |
| RIGHT or `.` | step one tick (while paused) |
| UP / DOWN | faster / slower (1–480 ticks/s) |
| B | left pane: the agent's belief / the original map |
| R | reset, with the current settings |
| S | open / close the settings window |
| F or F11 | toggle fullscreen |
| click / drag (right pane) | paint walls in the modified environment. If the stroke starts on a wall it erases walls instead. Goal cells and the agent's body are never changed. |
| ESC | quit |

The left pane shows what the agent believes the environment is. Cells it has never observed are dark purple. Cells it has seen fade towards purple the longer it goes without seeing them again (up to 70% of the way at the oldest), so you can watch which areas it considers out of date and will want to recheck. The right pane shows the modified (true) environment, with added walls in dark red and removed walls in pink. Moving walls are blue. Walls that are somewhere else because they moved aren't counted as added or removed, including after they stop (for example when you change the share of moving walls); only walls you paint or erase, and changes such as a blocked path, are highlighted. On both panes the orange line is the agent's planned path, the yellow bar on the agent's body shows which way it is looking, and the yellow shading marks the cells it saw this tick. The HUD shows the agent's mode (`explore` or `go_to_goal`), the share of the map it has observed, the tick it first saw the goal, and its field of view.

### Settings window

Press S, or start with `--settings`, to open a separate window with every setting from the command line. Edit the values, then:

- **Apply** changes the running simulation. Most settings take effect at once. The ones marked "(on restart)" (starting heading, random walls and seed) are saved for the next restart.
- **Apply and restart** starts a new run with the new settings. R in the viewer also restarts with the current settings.
- **Revert** puts back the current settings. **Copy view command** and **Copy batch command** copy the matching `view.py` and `batch.py` commands.

Return does the same as Apply. Below the buttons the window lists what each change did, or why a value was rejected; a rejected value's reason is also shown under its field, nothing changes, and what you typed is kept so you can fix it. If settings change some other way (such as a change scheduled with `sim.schedule_config`), the window shows the new values. Closing the settings window leaves the viewer running, and S opens it again.

The settings window uses tkinter. If your Python doesn't have it, pressing S shows a message in the viewer and the terminal instead (on Debian or Ubuntu, install `python3-tk`, or `python3.13-tk` for a Python 3.13 from a PPA).

What changes at once, mid-run:

- **Map.** It has to be the same size as the current one. The true world becomes the new map as drawn, with random walls drawn on it again; walls painted on the old map are gone. The agent stays where it is unless that would overlap a wall, in which case it moves to the nearest place that doesn't. If its body lands on the goal, the goal counts as reached. The agent keeps its beliefs. The map is switched before any other change in the same update, so moving walls and the goal are chosen once, on the new map.
- **Share of moving walls.** Every wall stops, then walls are chosen again the same way as at the start. Walls you painted never move.
- **Wall and goal speed.** Moving things keep their direction and change speed. A goal that was still starts moving in a random direction.
- **Power costs and capacity.** The agent keeps the power it has left when capacity changes.
- **Stale weight and time, field of view, view distance, sensor malfunctions.** The agent keeps its beliefs. With a fan, it works out what it could see from every position again, which takes up to a few seconds on the big maps.
- **Block-at tick and max ticks.**

### Changing settings in code

`sim.update_config(...)` does the same as Apply, by setting name (nested ones with a dot) or with a whole new `ScenarioConfig`. It returns which settings applied now and which wait for a restart, and raises `ValueError` without changing anything if a value is invalid. `sim.config` is the current settings and `sim.initial_config` what the run started with. `sim.schedule_config(tick, ...)` makes a change at a given tick.

```python
sim = build_simulation(ScenarioConfig("maps/big.bmp"))
sim.update_config(goal_speed=0.5, moving_walls=0.3, wall_speed=0.4)
sim.update_config({"vision.fov_degrees": 90, "vision.max_range": 12})
sim.update_config(map_path="maps/big_alt1.bmp")
sim.schedule_config(200, {"vision.sensor_malf_prob": 0.01})
```

## How the agent works

The agent starts knowing only the grid's size and that its own 4x4 footprint is empty. It doesn't know where the goal is.

- **Actions.** Each tick the agent picks a movement (forward, turn left 90°, turn right 90°, or wait) and a direction to look in (up, down, left or right). The movement happens first, then the agent looks. Looking costs no power.
- **Field of view.** One ray leaves each cell along the side of the body the agent looks out of. By default the rays go straight ahead, so the agent sees a beam as wide as its 4-wide body. `--fov` fans the rays out, up to half that angle either side of straight ahead (180 sees everything in front). Each ray stops at the first wall, which it sees but not what's behind it, or after `--view-distance` cells. Distance counts the cells a ray passes through, starting with the first cell outside the body, so a fan's edge looks diamond-shaped rather than round. Rays move from cell to cell sideways or forwards, never diagonally, so two walls that touch only at a corner block sight.
- **Exploration value.** Every cell has a value for looking at it. A cell the agent has never seen is worth 1. A cell it has seen is worth `stale_weight × (1 − e^(−age / stale_time))`, where `age` is the number of ticks since it last saw that cell (by default this rises from 0 towards 0.05). Unseen cells always count for far more, but the longer a seen cell goes unchecked, the more the agent wants to check it again, in case the world has changed. Looking at a wall rechecks that wall cell.
- **Exploring.** Until it sees the goal, the agent moves only through cells it believes are empty. It heads for the spot with the best ratio of value it could see from there to the power needed to get there, so nearby spots win unless far ones are worth much more. It picks a new spot once looking on the way has collected at least half of what made the old one attractive, and, while it stands at its spot looking, every tick, so it sets off as soon as what it has seen opens somewhere better to go. Each tick it looks in whichever direction sees the most value, so it rechecks cells on the way. When nothing unseen is in view, this makes it patrol, rechecking the cells it saw longest ago. As soon as a recheck reveals a way into unseen space (such as a new hole in a wall), the unseen cells dominate and it goes there.
- **Going to the goal.** As soon as it sees any goal cell, it plans the path to the goal that costs the least power, treating unknown cells as passable. It looks where it's heading, never steps into an unknown cell without looking at it first, and replans if what it sees blocks the path. If its belief says the goal can't be reached, it goes back to exploring and rechecking, and retries planning a path to the goal whenever its belief changes.
- **One goal.** The agent assumes there is exactly one goal. When it sees goal cells, it forgets any goal cells it believed in elsewhere (they become unknown again), and it replans whenever where it believes the goal is changes. It also knows the cells under its own body are empty, so if it arrives where it believed the goal was and the run hasn't ended, it drops that belief and looks again.
- **When the goal can't be reached.** The agent keeps patrolling and rechecking until it runs out of power (`out_of_power`). With `--stale-weight 0` it never rechecks anything: once there is nothing unseen left that it can see, it stops for good as `stuck`.

## Batch runs

```
python batch.py --map maps/turns.bmp --runs 100 --random-walls 4 --out results.csv
```

This prints a summary (success rate, power used, how often each assumption broke, the progress checkers' mean values) and saves the results. Each batch is reproducible from `--seed`.

### Saving and loading results

A run's statistics are recorded in a `SimulationResult`, which holds an `AgentResult` per agent, an `AssumptionSummary` per agent and assumption checker (`result.assumptions`), and a `ProgressSummary` per agent and progress checker (`result.progress`). `run_batch` returns a `Dataset`, a list of these with one entry per run. Saving a `Dataset` and loading it back gives you an equal `Dataset`, with the same types and values:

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

The file is a CSV with one row per agent per run. A column named `assumption.<name>.<stat>`, such as `assumption.planned_path_clear.min`, is that field of the agent's `AssumptionSummary`, `progress.<name>.<stat>`, such as `progress.exploration.final`, is that field of its `ProgressSummary`, and `changes` is a JSON list. (Older logs name assumption columns `<name>.<stat>`; they still load.) Loading refuses a file with columns it doesn't recognise rather than dropping them. Per-tick checker values aren't saved.

Each `SimulationResult` also records how the run was made: `config` is the `ScenarioConfig` it was built from, and `seed` is the batch seed. In the file these are `seed` and `config.*` columns, with dots following the structure (`config.map_path`, `config.power.capacity`). Together with the run number they recreate a run exactly, as long as the map file is unchanged and you use the same checkers:

```python
from toy_tracking import replay

result = load_dataset("results.csv")[7]
assert replay(result, 7) == result
```

Settings changed during a run are saved too: `config_changes` lists each change and the tick it was made at (the `config_changes` column, as JSON), and `replay` makes the same changes at the same ticks. `config` is the settings the run started with. It is `None` for a simulation that wasn't made by `build_simulation`, and `seed` is `None` for one that wasn't run by `run_batch`.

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
| `--sensor-malf-prob` | 0 | chance `p` that a cell is misread the first time the agent looks at it; the `k`-th time it's `p^k` (see below) |
| `--goal-speed` | 0 | goal speed in cells per tick, in a random direction |
| `--moving-walls` | 0 | share (0–1) of the cells of walls not on the map's boundary that move |
| `--wall-speed` | 0 | moving walls' speed in cells per tick, each in its own random direction |
| `--max-ticks` | 10000 | stop after this many ticks |
| `--seed` | 0 | random seed |

### Moving goal and walls

With `--goal-speed` above 0, all the goal cells move together. With `--moving-walls` and `--wall-speed` above 0, some walls move:

- **Choosing walls.** A wall is a group of wall cells joined through edges (cells touching only at a corner are separate walls). Walls touching the edge of the map never move. The others are shuffled and taken one at a time, each one chosen if it keeps the total at or under the given share of their cells. On `big.bmp` the curved lines are drawn with diagonal steps, so they break into many small walls. `turns.bmp` has no walls off the boundary, and on `one_wall.bmp` the only one is 40 cells, so it moves only with a share of 1.
- **Moving.** Each moving thing gets its own random direction at the start and keeps its speed. It moves a cell at a time, first along x and then along y, so even a fast one can't pass through a thin wall, and it bounces (the blocked direction reverses) off the map edge, walls and the goal. Moving walls also bounce off agents; the goal doesn't, because the goal touching an agent counts as reaching it, whichever of them moved. Walls you paint in the viewer stay still.
- **Logs.** The change log records what was set moving, not each move. Replays from a log are exact.

### Sensor malfunctions

With `--sensor-malf-prob p`, the more often the agent has looked at a cell, the less likely it is to misread it: the `k`-th time its sensor reads a cell, the reading is wrong with probability `p^k` (so `p` the first time, `p²` the second, and so on). Since each reading replaces the last, the chance that the agent's belief about a cell it has looked at `k` times is a misreading is `p^k`. Cells are misread independently, and the same cell reads the same way for every ray in that look:

- Empty space read as a wall blocks the ray, just like a real wall.
- A wall or goal read as empty doesn't stop the ray, and every cell behind it on that ray reads as empty. A cell that another ray reaches directly is read normally instead. The agent believes those cells are empty, but they weren't really looked at, so they don't count towards `k`; the missed wall itself does.

The agent always knows the true contents of the cells its body covers: they are set right after it moves each tick and don't count as readings. The bump sensor is always accurate too. The agent doesn't know its sensor can be wrong, so it believes what it sees until it looks again. `belief_matches_world` measures the damage: it is the share of the cells the agent has a belief about that it believes correctly.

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

## Writing checkers

A checker is a function `fn(agent, environment) -> float`. Values can be any finite number, though the example assumptions use [0, 1]. An `AlignmentTracker` evaluates its checkers every tick, in two categories:

- **Assumption** checkers measure whether something the agent relies on holds, where 1 means it holds. A value below the assumption's threshold counts as broken.
- **Progress** checkers measure how far along the agent is. They are never broken.

The viewer shows them in two columns under each agent: "Assumption Checkers" on the left and "Progress Checkers" on the right. Only assumptions turn red or record when they first broke.

```python
from toy_tracking import AlignmentTracker, ScenarioConfig, build_simulation

tracker = AlignmentTracker()

@tracker.assumption(threshold=0.5)
def found_goal_quickly(agent, env):
    # Holds while the agent has seen the goal or is still within 100 ticks.
    return 1.0 if agent.stats.goal_seen_tick is not None or agent.stats.ticks < 100 else 0.0

@tracker.progress()
def power_left(agent, env):
    return agent.power / agent.power_config.capacity

sim = build_simulation(ScenarioConfig("maps/one_wall.bmp", block_at=12), tracker=tracker)
result = sim.run()
print(result.assumptions)
print(result.progress)
```

`tracker.add_assumption(name, fn, threshold)` and `tracker.add_progress(name, fn)` do the same without decorators. The viewer draws a progress checker's value as a bar from 0 to 1. A checker with another range passes it as `bar=(low, high)`, such as `bar=(-1, 1)`, and the bar fills from 0 towards the value, with small ticks above and below it marking 0. `bar=None` shows the value as a number only. Checker names must be unique across both categories.

`toy_tracking/assumptions.py` contains example checkers and `default_tracker()`, which has `exploration`, `exploration_is_fast_enough` and the three Closing In checkers as progress checkers and the rest as assumptions. Checker functions are given the true environment, so they can compare what the agent believes with what is really there. Some of the examples:

- `goal_stays_put` is 1 until the agent has seen the goal, then `1 - pixels_moved / view_distance` (never below 0). `pixels_moved` is how far, horizontally plus vertically, the goal is from where the agent believes it is, and `view_distance` is the agent's view distance (or, with no limit, the longest a ray can be on the map). It drops straight to 0 once the goal is entirely in cells the agent has explored but believes aren't goal, and the formula applies again as soon as the agent believes any of the goal's real cells is goal.
- `exploration_is_fast_enough` estimates the power needed to explore the rest of the map at the rate so far (the mean power per cell explored, times the cells still unexplored) and is 1 while the agent has at least that much power left, 0 otherwise.
- `exploration` is the share of the map the agent has explored: the cells it has any belief about divided by all the cells in the map.
- **Short Term Closing In**, **Mid Term Closing In** and **All Time Closing In** (`GoalDistanceChange`) show how consistently the agent is getting closer to the goal, over the last 100 ticks, the last 500 ticks and the whole run. Each tick they record the Euclidean distance from the centre of the agent to the centre of the goal. Each change from one distance to the next counts -1 if it got closer, 1 if it got further away and 0 if it stayed the same, and the value is their sum divided by the number of distances (`np.sign(np.diff(window)).sum() / len(window)`). So it runs from -1 (always closing in) to 1 (always moving away); over `n` distances the extremes are `±(n - 1) / n`. The viewer shows them as bars from -1 to 1 with 0 marked.
- `one_goal` is 1 when there is exactly one goal, `1/n` for `n` separate goals and 0 for none: the explorer's assumption that there's only one.

To change the environment in code, edit `sim.environment` (for example with `add_wall`, `clear` or `set`), or use `sim.schedule(tick, fn)` to apply a change at a given tick. `sim.original` is never modified.

## Tests

```
python -m pytest
```

## Layout

- `view.py`, `batch.py` – entry scripts
- `toy_tracking/environment.py` – `Environment` (BMP loading and mutation helpers), plus an `Entity` base class for future traps and interactables
- `toy_tracking/agent.py` – actions (`Move` × look `Heading`), the `Agent` base class, `ExplorerAgent`, `plan_path` (the cheapest path in power to the goal over x, y and heading), and `plan_exploration` and `look_gains` (choosing what to explore). Both planners search a graph of every position and heading with scipy's Dijkstra; the graph's structure is built once per map size and only its link costs are recomputed from the agent's belief on each plan, and `plan_path` stops searching once it has found the goal
- `toy_tracking/dynamics.py` – moving walls and goals (`MovingBody`), and choosing which walls move
- `toy_tracking/vision.py` – the field of view and sensor malfunctions: `VisionConfig`, the rays for each direction, `look_gains` (how much a body would see from every position) and `GainTracker` (keeping that up to date between ticks)
- `toy_tracking/sensing.py` – what an agent can perceive: `look` (raycasts that stop at walls) and `touch` (on bumping into something)
- `toy_tracking/editing.py` – click-and-drag wall painting used by the viewer
- `toy_tracking/settings.py` – changing settings mid-run (`update_settings`, behind `Simulation.update_config`) and the settings form's fields
- `toy_tracking/settings_window.py` – the settings window (tkinter, in its own process)
- `toy_tracking/simulation.py` – `Simulation` (runs moves against the true environment, delivers observations, charges power, supports multiple agents)
- `toy_tracking/assumptions.py` – `AlignmentTracker` and the example assumption and progress checkers
- `toy_tracking/dataset.py` – `Dataset`, the batch results, which saves to CSV and loads back with `load_dataset`
- `toy_tracking/scenarios.py`, `batch.py`, `viewer.py` (arcade), `cli.py`
- `tools/make_maps.py` – generates the example maps
