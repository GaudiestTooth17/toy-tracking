# Overview
Use Python. This project is to explore assumption alignment tracking in a grid world environment. The environment contains an agent, walls, and a goal. The agent takes up a 4x4 space on the grid. Grids are stored as BMPs where each pixel is a space. White is empty space, black is a wall, green is the goal, blue is the agent spawn. The agent spawn must be 4x4 pixels. The goal of the agent is to navigate to the goal. Create a real time visualization and a way to run batches of simulations. The real time simulation should be pausable and have adjustable speed.


# Agent
Implement a starter agent that uses the A* algorithm to find the shortest path to the goal. It should also consume a configurable amount of power each tick and a configurable amount of power for each space it moves forward and every turn it makes. The agent can only turn at 90 degree angles.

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
- Agent knowledge (revised): the agent starts knowing only the grid size and its own footprint, and doesn't know where the goal is. The modified environment is ground truth. While searching, it tries to observe as much of the environment as possible. Once it sees the goal, it uses A* to plan a path there and replans when new observations block that path.
- Rechecking: cells the agent has already seen gain exploration value again as time passes since it last saw them, and nearby cells are preferred over distant ones (by the power needed to reach a viewpoint). That way the agent rechecks old cells, and cells along the way, in case the world has changed. Unseen cells always have the highest value, so once a recheck reveals a way into unexplored space, the agent goes there.
- Actions (revised): an action is a movement (forward, turn left, turn right, wait) combined with a look direction (up, down, left, right). Each tick the movement happens first, then the agent sees everything in a straight line in the look direction: one ray per row or column of its 4-wide body, each stopping at the first wall. The agent can't see through walls, and looking costs no power.
- Viewer (revised): the left pane shows what the agent believes the environment is, with unobserved cells in dark purple. The right pane shows the modified environment.
- Visualizer: use the `arcade` library.
- A* cost: optimize total power. The search state is (x, y, heading); cost = move cost + turn cost (+ per-tick cost per action).
- Movement: move forward 1 cell, turn left 90°, turn right 90°, or wait. Each takes one tick. The goal is reached when the agent's 4x4 body overlaps any goal pixel.
