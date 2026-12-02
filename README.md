# toy-tracking

Assumption alignment tracking in a grid world. Most of this document has to do with data production and simulation viewing.

## Machine Learning
All the machine learning code is in ml.py along with code for loading data from disk into RAM.

## Setup

Requires free-threaded Python 3.14 (`python3.14t`), on which `batch.py` runs its workers as threads to produce a dataset of assumption alignment and progress measurements.

```
python3.13 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

For free threading, make the venv with `python3.14t -m venv venv` (or `uv venv --python 3.14t venv`) instead. arcade needs `pymunk` 6.9, which has no free-threaded wheels, so pip downloads its source from PyPI and builds it. That needs a C compiler and Python's headers (`Python.h`). Pythons from uv, pyenv or python.org include the headers; with a Linux distribution's Python, install its `-dev` package too, such as `python3.14-nogil-dev`. Every other package installs from a wheel, and none of them turn the GIL back on.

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

- **Apply** changes the running simulation. Most settings take effect at once. The ones marked "(on restart)" (starting heading, random walls, random goal place and seed) are saved for the next restart.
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

This prints a summary (success rate, power used, how often each assumption broke, the progress checkers' mean values) and saves the results. Each batch is reproducible from `--seed`. Runs are spread over 8 workers by default (`--workers N`, or `--workers 1` to run them one at a time); the results are the same for any number of workers. On a free-threaded Python (such as `python3.14t`) with the GIL off, the workers are threads. Otherwise `batch.py` prints a warning saying why and runs them as subprocesses. In code, `run_batch(..., workers=N)` makes the same choice (`free_threading()` tells you which it will be) without the warning. With threads, each call of the factory has to build its own objects, such as its own tracker, since runs share memory; with processes, the factory has to be picklable, so not a lambda.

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

The file is a CSV with one row per agent per run. A column named `assumption.<name>.<stat>`, such as `assumption.planned_path_clear.min`, is that field of the agent's `AssumptionSummary`, `progress.<name>.<stat>`, such as `progress.exploration.final`, is that field of its `ProgressSummary`, and `changes` is a JSON list. (Older logs name assumption columns `<name>.<stat>`; they still load.) Loading refuses a file with columns it doesn't recognise rather than dropping them. This file doesn't hold per-tick checker values; the tick log below does.

Each `SimulationResult` also records how the run was made: `config` is the `ScenarioConfig` it was built from, and `seed` is the batch seed. In the file these are `seed` and `config.*` columns, with dots following the structure (`config.map_path`, `config.power.capacity`). Together with the run number they recreate a run exactly, as long as the map file is unchanged and you use the same checkers:

```python
from toy_tracking import replay

result = load_dataset("results.csv")[7]
assert replay(result, 7) == result
```

Settings changed during a run are saved too: `config_changes` lists each change and the tick it was made at (the `config_changes` column, as JSON), and `replay` makes the same changes at the same ticks. `config` is the settings the run started with. It is `None` for a simulation that wasn't made by `build_simulation`, and `seed` is `None` for one that wasn't run by `run_batch`.

### Per-tick log

Each `SimulationResult` also keeps every checker's value at every tick (`result.history[agent][checker]`, a `TickValues`). `Dataset.tick_log()` gathers these into a `TickLog`, a table with one row per agent per tick per run, and `--ticks-out` writes it from `batch.py`:

```
python batch.py --map maps/turns.bmp --runs 100 --out results.csv --ticks-out ticks.npz
```

```python
from toy_tracking import load_tick_log

data.tick_log().save("ticks.csv")   # or "ticks.npz"
log = load_tick_log("ticks.npz")
exploration = log.column("progress.exploration")
first_run = log.data[log.column("run") == 0]
```

The columns are `run` (the run's number in the batch), `tick` (from 1), `agent` (an index into `log.agents`), then one column per checker, named `assumption.<name>` or `progress.<name>`. A value a run or agent doesn't have, such as a checker another run used, is NaN. A name ending in `.npz` saves a compressed NumPy file with the arrays `data` (the rows, as floats), `header` (the column names) and `agents` (the agent names). Any other name saves a CSV with a header row and `NaN` in empty cells. The CSV has no agent names: `agent` numbers them in the order they first appear in the batch, the same order as in the per-run log, and a loaded CSV's `agents` is empty. The tick log isn't part of `load_dataset`'s results: a `SimulationResult` loaded from the per-run log has an empty `history`.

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
| `--random-goal` | off | move the goal, keeping its shape, to a random place (a 4x4 goal if the map has none). The place covers only empty cells, no spawn, and the agent's body can reach it from every spawn on the map as drawn. It's placed before the random walls, which never cover it but can still cut it off. It counts as part of the map, so the original environment shows it too. A map switch places it again on the new map, reachable from that map's spawns |
| `--block-at T` | – | at tick T, drop a wall onto the agent's planned path, or onto the true shortest path to the goal if the agent's own plan is too short |
| `--fov` | 0 | field of view in degrees, from 0 (a straight beam as wide as the agent) to 180 |
| `--view-distance` | no limit | how many cells the agent sees along each ray; required when `--fov` is above 0 |
| `--sensor-malf-prob` | 0 | chance `p` that a cell is misread the first time the agent looks at it; the `k`-th time it's `p^k` (see below) |
| `--slip-prob` | 0 | chance that a move, turn or wait goes wrong (see below) |
| `--localization-failure-prob` | 0 | chance each tick that the agent's believed position moves a cell further off (see below) |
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

### Slips and localization failures

The agent has a true pose (`agent.pose`), which the simulation moves, and a believed pose (`agent.believed_pose`), which it plans from: the true pose shifted by `agent.position_error`, which starts at (0, 0). The agent always knows which way it faces, so only its position can be wrong. Two malfunctions are set by `MotionConfig` (`ScenarioConfig.motion`):

- **Slips** (`--slip-prob`). With this chance, an action does something else instead, each alternative equally likely. A forward move goes into one of the other three neighbouring cells or stays put. A wait drifts into one of the four neighbouring cells. A turn turns the other way, turns 180°, doesn't turn, or makes the turn meant and also shifts into one of the four neighbouring cells. A slip blocked by a wall or another agent leaves the agent where it is. The agent notices: its believed pose follows what really happened (so a slip doesn't add to its position error), and it replans. It is still charged for the action it meant.
- **Localization failures** (`--localization-failure-prob`). With this chance each tick, the believed position moves one cell further off, in a direction chosen uniformly at random. The agent doesn't notice. The error is kept as the agent moves: the map's edges never limit or correct it, so the believed body can be partly or wholly off the map. The agent then plans from, and looks up how much it would see from, the nearest pose on the map, and only the part of its believed body on the map counts as where it stands.

Everything the agent senses (what it sees, bumps into and stands on) reaches it in its believed frame: each cell is placed where it is relative to the real body, as the agent believes its body is placed, and cells that would land off the map are dropped. The edge of the map is sensed as a wall: a ray that reaches it within range sees a wall just past it, and bumping into it feels one. An agent that knows where it is gains nothing from this, but a lost one believes the edge is somewhere else, so it marks a wall there in its belief and stops planning through it. A lost agent therefore builds a shifted map, and `belief_matches_world` falls. `agent.position_error` and `agent.localized` say how far off it is. Each run's `AgentResult` counts `slips` and `localization_failures`.

In the viewer, the belief pane draws the agent, what it saw and its planned path where it believes they are, and the truth pane draws them where they really are. Moving the agent from outside (a map switch putting it somewhere else) keeps its position error.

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

- **Assumption** checkers measure whether something the agent relies on holds, where 1 means it holds. A value below the assumption's threshold counts as broken. An assumption added with `broken_above=True` measures how far off something is instead: a value above its threshold counts as broken, and the viewer shows it as a number (red while broken) rather than a bar. The default tracker has one about localization (see Slips and localization failures): `Localization error is 0` (the Euclidean norm of its position error in cells, `broken_above=True` with threshold 0, so broken whenever it is lost).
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

Hovering over a checker's bar in the viewer (or its number, for `bar=None`) shows a tooltip with its description. Pass one as `description="..."` to `add_assumption`, `add_progress` or the decorators. Without one, the viewer uses the checker function's `description` attribute if it has one, read when the tooltip appears and again every tick while it stays up, so a checker can describe what it is seeing as it goes. A checker with neither has no tooltip.

`toy_tracking/assumptions.py` contains example checkers and `default_tracker()`, which has `exploration`, the three Closing In checkers and three static Hitting Time checkers, **Pulled by Goal Hitting Time (.4)**, **(.3)** and **(.2)** (for `mk_transition_fn_attracted_to_goal(1, w)`, with `w` = 0.4, 0.3, 0.2), as progress checkers and the rest as assumptions. `BruteForce` and `HittingTime` with `mk_transition_fn_away_from_start` are available but not in it. Checker functions are given the true environment, so they can compare what the agent believes with what is really there. Some of the examples:

- `goal_stays_put` is 1 until the agent has seen the goal, then `1 - pixels_moved / view_distance` (never below 0). `pixels_moved` is how far, horizontally plus vertically, the goal is from where the agent believes it is, and `view_distance` is the agent's view distance (or, with no limit, the longest a ray can be on the map). It drops straight to 0 once the goal is entirely in cells the agent has explored but believes aren't goal, and the formula applies again as soon as the agent believes any of the goal's real cells is goal.
- `exploration_is_fast_enough` estimates the power needed to explore the rest of the map at the rate so far (the mean power per cell explored, times the cells still unexplored) and is 1 while the agent has at least that much power left, 0 otherwise. It isn't in `default_tracker()`; add it with `tracker.add_progress("exploration_is_fast_enough", exploration_is_fast_enough)`.
- `exploration` is the share of the map the agent has explored: the cells it has any belief about divided by all the cells in the map.
- **Short Term Closing In**, **Mid Term Closing In** and **All Time Closing In** (`ClosingIn`) show how consistently the agent is getting closer to the goal, over the last 100 ticks, the last 500 ticks and the whole run. Each tick they record the Euclidean distance from the centre of the agent to the centre of the goal. Each change from one distance to the next counts 1 if it got closer, -1 if it got further away and 0 if it stayed the same, and the value is their sum divided by the number of distances (`-np.sign(np.diff(window)).sum() / len(window)`). So it runs from 1 (always closing in) to -1 (always moving away); over `n` distances the extremes are `±(n - 1) / n`. The viewer shows them as bars from -1 to 1 with 0 marked.
- `HittingTime(transition_fn)` builds a Markov chain over the places the agent's body fits (location only, walls and goals treated as stationary). It takes no map: it works the places out from the environment the first time it is called, and again after a map switch, so it can be added to a tracker before any environment exists. By default every place the body can be is a state; `state_size=S` (at least the body size) cuts the map into S x S tiles instead, with the agent in the tile holding its body's centre. A tile with a wall across it becomes one state per side, so the chain can't step through walls. Tiles make far fewer states (681 instead of 33,290 on `big.bmp` with S = 8, a couple of milliseconds per chain) at the cost of detail. One step of the chain to a neighbour stands for `moves_per_step` forward moves: 1 by default, and S for tiles (the moves it takes to cross one). `transition_fn(adjacency, centers, start, goal, goal_states)` is called once per chain and returns the whole transition matrix: `adjacency` is an n x n sparse matrix with a 1 where one place neighbours another (north, east, south or west), `centers` a read-only `(n, 2)` float array of each state's centre `(x, y)` in cells (the body's centre for a single place, the middle of where the body can be for a tile), `start` the centre of the agent's starting state (a read-only float array), `goal` the goal's centre `(x, y)` (None if there's no goal) and `goal_states` a boolean array of the states touching the goal. All the points are in cells, so they compare directly whatever the state size. It returns an n x n matrix (sparse or dense) of probabilities, non-zero only between neighbours and on the diagonal, with each row summing to at most 1; what's left over is the chance of staying put. Work on every place at once, such as `np.abs(centers - start).sum(axis=1)` for every Manhattan distance from the start. The helpers `edge_list(adjacency)` (every edge as `rows`, `cols` arrays), `normalize_edge_weights(adjacency, weights)` (one weight per edge to probabilities) and `walking_distances(adjacency, goal_states)` (fewest moves to the goal around walls) cover most needs. Built-in functions: `random_walk` (every neighbour equally likely) and `mk_transition_fn_attracted_to_goal(close_weight, far_weight)`, which makes a transition function giving `close_weight` to the neighbour one step closer to the goal along the shortest route and `far_weight` to the others (named `attracted_to_goal_<close>_<far>`), and `mk_transition_fn_away_from_start(far_weight, near_weight)`, its mirror image, which pushes the walker away from its start by walking distance (named `away_from_start_<far>_<near>`). The checker measures power, not time: the walker is charged like the agent, with the agent's own `PowerConfig`. To charge turns the walker also has a heading (the transition function doesn't see it): a step to a neighbour turns it to face the step's direction (0, 1 or 2 turns at `per_tick + per_turn` each), then makes `moves_per_step` forward moves at `per_tick + per_move` each; staying put waits `moves_per_step` ticks at `per_tick` each. Because the probabilities depend on the start, the chain is built the first time an agent starts in a state and reused for later agents starting there; its expected energies are solved once per set of power costs (about 0.6 s on `big.bmp` with one state per place, the solve covering four headings per state). They give the walker's expected power use to first reach the goal from every place and heading (`inf` where the chain may never get there). As a checker its value is `max(-1, 1 - used / expected)`, where `used` is the power the agent has used since it started and `expected` the walker's expected energy from where it started, facing the way it faced then: it starts at 1, reaches 0 when the agent has used the walker's budget and -1 at twice it (1 if the goal can't be reached, so the budget is infinite; -1 when the budget is 0, which happens with `dynamic_hitting_time=True` on the tick the agent reaches the goal). With `dynamic_hitting_time=True` it compares the power used so far with the expected energy from where the agent is now and the way it faces now (from the same chain), so the budget moves as the agent gets closer or further away. After a map switch it works out the chain again for the new map, counting each agent's power again from the switch, starting from the new map's spawn rather than where the agent is. Add it with `tracker.add_progress("hitting_time", HittingTime(random_walk))`. To look at chains without a simulation, call `checker.load_map(env)` first, then `checker.chain(start)`, `checker.hitting_time(start)` (expected chain steps), `checker.expected_energy(start, heading, power)` or `checker.energies(start, power)` (a `[heading, state]` array). The module functions `step_directions` and `heading_chain` build the chain with headings and its step costs, and `expected_hitting_times(transitions, targets, costs)` solves for expected total cost. `docs/hitting-times.pdf` is a tutorial on the maths and the code. `tools/hitting_heatmap.py` draws the walker's expected energy from every place (its cheapest heading) as a heatmap over each map, charged with the `POWER` costs set at its top, for the transition functions, maps and state sizes listed there (`python tools/hitting_heatmap.py`, PNGs in `hitting_heatmaps/`); it marks results the solver couldn't compute reliably.
- `BruteForce()` measures the agent against a brute-force exploration plan: the power it would take to see every cell of the map that can be seen, with the agent's own field of view and range and a perfect sensor, along a Hamiltonian walk from where the agent started. `brute_force_plan(env, start, heading, vision)` makes the plan (walls treated as stationary): it chooses looks (a position and a direction) by greedy set cover until nothing seeable is left unseen (first from positions a body width apart, then from any position near whatever is left), then walks the shortest-path tree from the start cut down to the viewpoints' branches, depth first with the deepest branch last and no return. The plan (`BruteForcePlan`) lists the viewpoints with their look directions and the walk, and counts moves, turns (to face each step) and extra ticks spent looking (one per look beyond the first at each viewpoint); `plan.power(power_config)` charges them like the agent's actions. Neither the cover nor the walk is optimal, so it is a generous estimate: with a 30° field of view and range 30 it is about 13,000 power on `big.bmp` (about 1.5 s to plan) and 650 on `turns.bmp`. As a checker its value is `max(-1, 1 - used / expected)` like `HittingTime`, with `expected` the plan's power under the agent's current `power_config`; plans are kept per start, heading and vision, and a map switch restarts every agent from the new map's spawn.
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
- `toy_tracking/dataset.py` – `Dataset`, the batch results, which saves to CSV and loads back with `load_dataset`; `TickLog`, the per-tick checker values, which saves to CSV or NPZ and loads back with `load_tick_log`
- `toy_tracking/scenarios.py`, `batch.py`, `viewer.py` (arcade), `cli.py`
- `tools/make_maps.py` – generates the example maps
