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

# Brute Force as an Upper Bound (2026-11-20)
## The idea
The BruteForce progress checker compares the agent's power use with the power a brute-force search would take to see every cell of the map that can be seen, using the agent's field of view and range with a perfect sensor. Like HittingTime, its value is max(-1, 1 - used / expected): 1 at the start, 0 when the agent has used as much power as the brute-force plan, -1 at twice that. Unlike the walking-distance walker, it doesn't use where the goal is, since a brute-force search just looks everywhere.

## How it's computed (`brute_force_plan`)
1. What to see: every cell some look (a reachable body position plus a direction) can see, walls included. The cells under the body at the start count as already seen.
2. Where to look from: a greedy set cover. It keeps taking the look that sees the most unseen cells until nothing seeable is left. For speed it first uses positions one body width apart, then any position near what's left.
3. How to get there: a Hamiltonian walk. The shortest-path tree from the start is cut down to the branches leading to viewpoints and walked depth first. The deepest branch goes last, and the walk ends there without coming back.
4. What it costs: moves, turns (to face each step; 2 for going back the way it came) and an extra tick for each look beyond the first at a viewpoint, charged with the agent's PowerConfig. About 1.5 s to plan on big.bmp with a 30° field of view and range 30, and about 4 s with straight beams of unlimited range.

## It's a very loose upper bound
Power from the spawn (default costs: 0.1 per tick, 1 per move, 0.5 per turn), stale time 1000, 30° field of view, range 30:

| Map | Brute-force plan | What the explorer used | Ratio |
|---|---|---|---|
| big.bmp | 13,075 (344 looks, 11,208 moves) | 1,252 | about 10x |
| turns.bmp | 646 (42 looks) | 208 | about 3x |

On big.bmp that's tighter than the random walk on 16x16 tiles (29,943, about 24x), but still far too loose to be a useful progress check: the agent would have to waste about ten times its real need before the value even reaches 0. Some of the looseness is built into the idea and some comes from the approximations:
- It sees everything, while the explorer stops once it finds the goal.
- Neither the cover nor the walk is optimal. Choosing the fewest looks (set cover) and the shortest walk through them are both NP-hard, so both are approximations.
- Like the walking-distance walker, it uses the true map to choose looks and routes, which a real brute-force searcher wouldn't have. That makes it optimistic in one way while the approximations make it pessimistic in others.

## Tightening it is very expensive
I tried finding the smallest set of looks exactly instead of greedily (2026-11-20). The set cover instances are large: about 133,000 looks and 40,000 cells on big.bmp (19 to 28 million look-cell pairs), and 6,432 looks and 2,662 cells on turns.bmp.

| Case | Current cover | Plain greedy, full matrix | Own branch and bound, seeded with greedy (30 s) | HiGHS MIP (scipy.optimize.milp) | Proven lower bound |
|---|---|---|---|---|---|
| turns.bmp, straight beams | 120 looks | 111 | 111, proved optimal at once (LP bound = 111) | - | 111 |
| turns.bmp, 30° / 30 | 42 | 39 | 39, not proved | 31 after 5 min, not proved | 23 |
| big.bmp, straight beams | 634 | 435 | 435, not proved | 370 after 10 min, not proved | 345 (LP 344.2) |
| big.bmp, 30° / 30 | 344 | 311 | 311, not proved | ran out of memory (6 GB) | 129 (combinatorial only) |

- Proving the optimum is out of reach. My own branch and bound only proved one case, the one where greedy happened to match the LP lower bound. On big.bmp each search node took about 25 ms, and its cheap lower bounds (67 and 129) were far below HiGHS's LP bound of 344. HiGHS managed 133 nodes in 10 minutes on big.bmp and was still 6.8% from proving anything. On big.bmp with the 30°/30 vision it needed more than the machine's 6 GB of RAM.
- Just building the full look-cell matrix takes 4 to 7 s on big.bmp, longer than the whole current plan.
- Even the best covers found only cut the number of looks by about 15 to 25%, and fewer looks doesn't mean less power. The power also depends on how spread out the viewpoints are. With straight beams, greedy's cover lowered the plan's power (391 vs 591 on turns.bmp, 13,035 vs 14,056 on big.bmp). With the 30°/30 vision it raised it (719 vs 646, 15,670 vs 13,075). An optimal cover of looks wouldn't come close to closing a 10x gap.
- To really tighten the bound, the objective would have to count viewpoints and walking (closer to a covering tour problem), which is harder still.

## Takeaways
- Brute force is a fair but very loose upper bound: about 10x on big.bmp and 3x on turns.bmp.
- The cheap greedy plan is the right trade-off for a progress checker. Exact or near-exact covers cost minutes and gigabytes and barely move the bound.
- Faster or stronger solvers exist outside the current dependencies (OR-Tools CP-SAT, SCIP, highspy, and commercial Gurobi, CPLEX and Xpress), but the hard part is proving lower bounds, and even an optimal cover leaves most of the gap.

# Modeling Ideas
- Can I think of the agent as a Markov Process? Yes, see TODO section.

# Agent Behavior
Increasing stale time from 200 to 1000 (--stale-time 1000) made the robot explore slightly more. I think this is the correct parameter to vary to increase exploration, but also the higher it goes, the more we assume the environment doesn't meaningfully change.

# Notable Configurations
## The Baseline for testing how things work (I've been running with different versions of `big`)
python view.py --stale-time 1000 --fov 30 --view-distance 30 --sensor-malf-prob .5 --moving-walls .1 --wall-speed .1 --map maps/big.bmp
## Testing the Hitting Time Progress Checkers
python view.py --stale-time 1000 --fov 30 --view-distance 30 --sensor-malf-prob .05 --map maps/big.bmp
python view.py --stale-time 1000 --fov 30 --view-distance 30 --sensor-malf-prob .05 --moving-walls .1 --wall-speed .1 --map maps/big.bmp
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

# ML Notes
PCA and TSNE didn't turn up any obvious clusters. I tried by looking at ticks 50 and 500. I think I need to start aggregating multiple ticks of data together.

I came up with a list of simple metrics to calculate about the time series of alignment trackers using LogisticRegression. Training on data from one map generalizes well to the other maps except for warren. That one generalizes very poorly to the others. Actually, it's so bad that it makes me wonder if I'm loading in the labels backwards for that map somehow. UPDATE: I wasn't reading them out of order, but the integer label was a function of the order the text labels appeared in. That is fixed now. Things still typically generalize well, but not as well as I would hope and warren is still hard to generalize to and from.

SGDClassifier with hinge loss is crap. Log loss seems decent.

## 30 Nov 2026
I've been doing some experiments using the LogisticRegression classifier and changing the preprocessing step. It looks like the gains from adding mean and variance on top of min max stats for each column are very modest. Using only mean works some of the time, but it doesn't seem to have enough information. Variance does shockingly well, except when trained on warren. It has decent training accuracy on warren, but it seems like variance must mean something different on warren than on other maps. When only the variance data is passed through on all the datasets, the resulting predictor is almost indistinguishable in accuracy from a predictor that always chooses the majority vote of whichever outcome was most likely in the training data (even though it doesn't have access to that vote).

## 1 Dec 2026
It look's like labyrinth is the most similar to the rest of the environments because it has the lowest total FVU when I train an autoencoder on it and validate against the rest of the data from ticks 50 to 100 with latent_dim=4. This also holds when I change latent_dim to 3. Actually, it has a very slightly lower FVU.


# TODO
## Immediately
- Figure out why autoencoding makes the algorithm work better. I think it probably reduces overfitting, but I want to have a better reason to believe that.
- Figure out why there is an asymmetry in autoencoding reconstruction error and ML prediction power.
- Look at some simulations running on warren and labyrinth and try to figure out what is different about them. I think the agent might get stuck in some of warren's rooms because of the moving obstacles.
  - The agent doesn't get stuck because of moving obstacles. Actually, not many of the obstacles move at all. The agent back tracks a lot on warren. I think it's because the obstacles are very densely packed and the doors between squares are very small, so when the agent slips it easily loses track of the narrow passage ways it needs to move forwards. Labyrinth, on the other hand, lets the agent move forward very smoothly. There's comparatively a lot of open space so there's more room for the sensors to malfunction. I hypothesize that the assumption "belief_matches_world" is more important on warren than on other maps.

## Later
- Add another agent with minimal communication
- Add sensor localization noise
- Think about how classification of the black box is different than just determining if a cell if occupied
- Just keep the goal stationary
- Implement theorem 1.3.2 from Markov Chains for a progress checker (time elapsed/time for random walk to find goal)
- I think that a progress checker inspired by prequential coding (see 3B1B Compression is Intelligence part 3) that constantly gets better at predicting the agent's actions would be interesting to work on
