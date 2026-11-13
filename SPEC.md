# Overview
Use Python. This project is to explore assumption alignment tracking in a grid world environment. The environment contains an agent, walls, and a goal. The agent takes up a 4x4 space on the grid. Grids are stored as BMPs where each pixel is a space. White is empty space, black is a wall, green is the goal, blue is the agent spawn. The agent spawn must be 4x4 pixels. The goal of the agent is to navigate to the goal. Create a real time visualization and a way to run batches of simulations. The real time simulation should be pausable and have adjustable speed.


# Agent
Implement a starter agent that finds the cheapest path in power to the goal. It should also consume a configurable amount of power each tick and a configurable amount of power for each space it moves forward and every turn it makes. The agent can only turn at 90 degree angles.

There is another object that inspects the agent and environment every tick and tracks if any assumptions about the agent or environment have been broken. I will write the assumptions as functions that take an agent and environment object and output a number between 0 and 1.

Agents cannot move through walls.


# Environment
Make an environment class so that the environment can be programmatically changed after it has been loaded.

The simulation viewer should have a view for the original environment and a view for the modified environment.


# Environment
Create two example environments. One has 1 wall between the agent and the goal. The other requires the agent to make several turns.


# Future Features
Do not implement these, but leave the architecture open for them:
- Traps
- Interactables
- Multiple agents


# Clarifications
- Agent knowledge (revised): the agent starts knowing only the grid size and its own footprint, and doesn't know where the goal is. The modified environment is ground truth. While searching, it tries to observe as much of the environment as possible. Once it sees the goal, it plans the cheapest path in power there and replans when new observations block that path.
- Rechecking: cells the agent has already seen gain exploration value again as time passes since it last saw them, and nearby cells are preferred over distant ones (by the power needed to reach a viewpoint). That way the agent rechecks old cells, and cells along the way, in case the world has changed. Unseen cells always have the highest value, so once a recheck reveals a way into unexplored space, the agent goes there.
- Actions (revised): an action is a movement (forward, turn left, turn right, wait) combined with a look direction (up, down, left, right). Each tick the movement happens first, then the agent looks. The agent can't see through walls, and looking costs no power.
- Field of view: one ray leaves each cell along the side of the body the agent looks out of. The field of view is configurable in degrees: 0 (the default) is a straight beam as wide as the body, and wider values fan the rays out up to half the angle either side of straight ahead, up to 180. Each ray stops at the first wall (which is seen) or at the maximum view distance, which counts the cells a ray passes through. Rays never move diagonally, so walls that touch only at a corner block sight. A field of view wider than 0 needs a view distance.
- Moving goal: the goal has a configurable speed (default 0) in a random direction and bounces off walls and the map edge. If the goal touches an agent for any reason, the goal is reached.
- Moving walls: a configurable share of wall pixels move, counted only among walls that don't touch the map's boundary (those never move). A wall is a group of pixels joined through 4-neighbours and moves as one unit. Walls are taken in random order and chosen greedily without exceeding the share. Each gets a direction drawn uniformly from 0 to 2π and the same configurable speed (default 0). Walls bounce off the goal, other walls, the map edge and (for now) agents. Walls painted in the viewer are static.
- One goal: the agent assumes there is exactly one goal and forgets an old goal position once it sees the goal elsewhere. `goal_stays_put` is 1 before the goal is seen, then 1 - pixels_moved / view_distance, except that it drops straight to 0 while the goal is entirely in explored cells none of which the agent believes is goal (once the agent believes any real goal cell is goal, the formula applies); `one_goal` checks there is exactly one goal.
- Settings: every command-line setting can be changed in code and from a separate settings window in the viewer, mid-run or with a restart. The map can be changed mid-run only to one of the same size: the true world becomes the new map as drawn (random walls redrawn), the agent keeps its position unless that would overlap a wall (then the nearest position that doesn't), reaching the goal if it lands on it, and keeps its beliefs. The map switch happens before the other changes in the same update. Changing the share of moving walls stops all walls and then chooses walls again with the same algorithm; painted walls never move. Changes are recorded so runs replay exactly.
- Sensor fidelity (`sensor-malf-prob`): with probability `p`, the `k`-th time the agent observes a cell it misreads it (independently of other cells), so the probability that its belief about a cell observed `k` times is false is `p^k`. A misreading turns empty space into a wall and walls or goals into empty space. Past a wall misread as empty, the agent believes every cell on the ray is empty, but those cells don't count as observations for `k`. The agent always has the correct belief about the cells it occupies. A hallucinated wall blocks line of sight like a real one.
- Checkers: the tracker (`AlignmentTracker`) has two categories of checker, both functions of an agent and the environment returning a number (any finite number; the example assumptions use 0 to 1). Assumption checkers can be broken (a value below the threshold). Progress checkers measure how far along the agent is and are never broken; `exploration` (cells the agent has explored / all cells in the map), `exploration_is_fast_enough` and the Short Term, Mid Term and All Time Closing In checkers (over the latest 100 distances, 500 distances and all of them: the signs of the changes in the Euclidean distance from the agent to the goal, recorded each tick, summed and divided by the number of distances, so -1 means always closing in) are progress checkers. The viewer draws the Closing In checkers as bars from -1 to 1 with tick marks at 0. The viewer shows the two categories side by side, titled "Assumption Checkers" (left) and "Progress Checkers" (right).
- Viewer (revised): the left pane shows what the agent believes the environment is, with unobserved cells in dark purple. The right pane shows the modified environment.
- Visualizer: use the `arcade` library.
- Path cost: the cheapest path in power. The search state is (x, y, heading); cost = move cost + turn cost (+ per-tick cost per action).
- Movement: move forward 1 cell, turn left 90°, turn right 90°, or wait. Each takes one tick. The goal is reached when the agent's 4x4 body overlaps any goal pixel.
