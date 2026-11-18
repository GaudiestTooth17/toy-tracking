# Assumptions
## Replacing "Environment is Static"
One assumption that is being made is that the probability of a cell in the environment having changed raises with time. Another way of phrasing that is that the longer we go without viewing a cell, the less sure we are the cell hasn't changed.
- I think that this might mean that probability a cell changes is IID since we don't take into account that IRL changes are likely to be higher if there is a change nearby

## Power
I need an assumption that the agent has enough power to navigate the environment. This is tricky because I don't know how many obstacles there are or how they are arranged.
### Ideas
- Enough power to zig zag across every square in the map (possibles times some multiplier)
- Enough power to go directly to the goal (times some multiplier)

# Progress Checker
- If the current mean of the ratio of power expended to percentage of map explored continues, will the agent be able to explore the whole map?
- Is distance to goal shrinking or growing? At what rate?
- The hitting time for a random walk on big.bmp is so large that a progress checker using it is useless.

# Hitting Time as an Upper Bound (2026-11-17)
## The idea
The HittingTime progress checker uses a Markov chain over the map as a reference walker. The expected power that walker uses to first reach the goal is an upper bound on how much the agent should need. An agent that is doing its job should beat a walker that moves with no plan. So if the agent has used more power than the walker's expected energy, it isn't making progress. The checker's value is max(-1, 1 - used / expected): it starts at 1, reaches 0 when the agent has used the walker's budget, and -1 at twice it.
- The transition function decides how naive the reference walker is. A more naive walker gives a looser (larger) bound.
- The bound is only useful if it's tight enough to trip before the agent's power or the run's patience runs out.
- It measures power rather than ticks, so the bound is in the same units as the agent's budget (capacity) and charges what the agent pays for: moves and turns, not just time.

## How it's computed
- States: by default, every position where the agent's body fits. With `state_size=S`, S x S tiles instead (a tile cut by a wall is one state per side, so the walker can't step through walls).
- A step to a neighbour stands for `moves_per_step` forward moves: 1 for single positions, S for tiles (crossing a tile in a straight line).
- The walker is charged with the agent's own `PowerConfig`. To charge turns, the walker gets a heading (the transition function doesn't see it; it only changes the cost). A step turns the walker to face the step's direction (0, 1 or 2 turns, each `per_tick + per_turn`), then makes `moves_per_step` forward moves (each `per_tick + per_move`). Staying put waits `moves_per_step` ticks (each `per_tick`).
- Expected energy: the minimal non-negative solution of E = 0 on the goal, E = c + P E elsewhere, over (state, heading) pairs, where c is the expected cost of the next step (`inf` where the walker may never reach the goal). docs/hitting-times.pdf has the details.
- The checker compares the power the agent has used since it started with the expected energy from its start state and heading (static), or from where it is and the way it faces now (dynamic).

## Why tiles tighten the bound
A random walk on single positions wastes most of its time shuffling back and forth inside small areas. A random walk on tiles can't do that: every step moves a whole tile, and the walker is charged for S moves per step, as if it crossed the tile in a straight line. It's a random walk at a coarser scale, so it's a less naive reference walker. That gives a tighter bound and is still a fair one for an agent that is at least moving purposefully over short distances.

## Results from the spawn (expected power, default costs: 0.1 per tick, 1 per move, 0.5 per turn; facing east)
| Walker | Single positions | 4x4 tiles | 8x8 tiles | 16x16 tiles |
|---|---|---|---|---|
| random_walk, big.bmp | 1,896,316 | 255,470 | 82,343 | 29,943 |
| random_walk, turns.bmp | 121,081 | 19,647 | 8,217 | 1,548 |
| attracted_to_goal (1 : 0.1), big.bmp | 805 | 669 | 633 | 590 |
| attracted_to_goal (1 : 0.1), turns.bmp | 376 | 308 | 305 | 224 |
| attracted_to_goal (1 : 0.3), big.bmp | 1,573 | 1,272 | 1,177 | 1,103 |
| attracted_to_goal (1 : 0.3), turns.bmp | 781 | 586 | 518 | 337 |

attracted_to_goal is `mk_transition_fn_attracted_to_goal(close, far)`: weight `close` for the neighbour one step closer to the goal by walking distance, `far` for the others. The default tracker uses 1 : 0.3.

Shortest walkable route from the spawn: 389 moves on big.bmp, 184 on turns.bmp.

What the explorer actually uses (stale time 1000, 30° FOV, view distance 30, unlimited power, no malfunctions, static map; same result on 5 seeds):
- big.bmp: 1,252 power (1,167 ticks). The best random-walk bound (16x16 tiles, 29,943) is about 24x that; single positions are about 1,500x.
- turns.bmp: 208 power (194 ticks). The best random-walk bound (16x16 tiles, 1,548) is about 7x that. The explorer beats both walking-distance walkers at single positions (376 and 781), which know the map.

Earlier (step/tick-based) numbers, for reference: random walk 1,110,957 / 203,440 / 69,799 / 26,234 ticks on big.bmp and 70,626 / 15,560 / 6,917 / 1,347 on turns.bmp. Switching to power changed the ratios to the explorer very little.

## Takeaways
- Even with 16x16 tiles, the random-walk bound is still much too loose to be a useful progress check.
- Biasing the walker by Manhattan distance (away from the start, or toward the goal) made things worse, not better. Walls force the route against the bias, the expected cost grows roughly like (bias ratio)^(forced steps), and on big.bmp and turns.bmp it overflowed what a 64-bit float solve can compute (the solver returned negative or garbage values; the heatmap tool flags these as UNRELIABLE). Those walkers have since been removed.
- The walking-distance walker gives a tight number, close to the shortest route, but it uses the true map (where the walls are and where the goal is). An agent that has to explore doesn't have that, so it isn't a fair bound for the explorer. It's closer to what a well-informed agent would use, though the bias leaves room for mistakes: with 1 : 0.3 the explorer beats it on both maps (1,252 vs 1,573; 208 vs 781), and with 1 : 0.1 it beats it on turns.bmp (208 vs 376) but not on big.bmp (1,252 vs 805).
- So the useful bound sits somewhere between a random walk (too loose) and a walker that knows the map (not fair). Open question: what reference walker uses only what the agent could know?

# Modeling Ideas
- Can I think of the agent as a Markov Process? Yes, see TODO section.

# Agent Behavior
Increasing stale time from 200 to 1000 (--stale-time 1000) made the robot explore slightly more. I think this is the correct parameter to vary to increase exploration, but also the higher it goes, the more we assume the environment doesn't meaningfully change.

# Notable Configurations
## The Baseline for testing how things work (I've been running with different versions of `big`)
python view.py --stale-time 1000 --fov 30 --view-distance 30 --sensor-malf-prob .5 --moving-walls .1 --wall-speed .1 --map maps/big.bmp
## Testing the Hitting Time Progress Checkers
python view.py --stale-time 1000 --fov 30 --view-distance 30 --sensor-malf-prob .05 --map maps/big.bmp
## Other
python view.py --capacity 5000 --stale-time 500 --fov 30 --view-distance 30 --sensor-malf-prob .003 --goal-speed .1 --moving-walls 1 --wall-speed .1 --map maps/one_wall.bmp

# Performance
## HittingTime: building and solving the chain (big.bmp, random_walk, 33,290 states, 2026-11-16)
Profiled one chain build from the spawn (1, 1). Expected hitting time from there is about 1.1 million ticks.
- Building P (Python loop calling transition_fn once per state): 0.22 s. This is the biggest cost.
- expected_hitting_times: 0.10 s in total
  - Graph searches for states that may never reach the goal: 0.003 s (negligible)
  - spsolve (direct sparse LU solve of (I - Q)h = 1): 0.07 s
- The code already uses a linear equation solver (spsolve), not matrix inversion, so switching to "a linear solver" gains nothing.
- Iterative solvers are worse here. With h around 10^6 the system is badly conditioned, so they converge slowly. After 300 iterations neither had converged:
  - bicgstab: 0.28 s, 4.7% max relative error
  - gmres: 5.8 s, 57% max relative error
- The reachability safeguard is still needed on the starting maps. big.bmp has one location where the body fits but which is walled off from the goal. Without the searches, spsolve reports the matrix as exactly singular and returns NaN everywhere. A transition_fn that gives some neighbours probability 0 (one-way moves) can create more such locations.
- If chain building ever needs to be faster, the place to work on is the Python loop (e.g. a vectorised transition_fn), not the solver.
- Follow-up (2026-11-16): moved the checks and matrix assembly out of the per-state loop (bulk numpy checks, edge list precomputed in the constructor). Building P went from 206 ms to 14 ms with an identical matrix; a full chain is now about 136 ms, most of it the spsolve.

# TODO
- Add another agent with minimal communication
- Add sensor localization noise
- Think about how classification of the black box is different than just determining if a cell if occupied
- Just keep the goal stationary
- Implement theorem 1.3.2 from Markov Chains for a progress checker (time elapsed/time for random walk to find goal)
- I think that a progress checker inspired by prequential coding (see 3B1B Compression is Intelligence part 3) that constantly gets better at predicting the agent's actions would be interesting to work on
