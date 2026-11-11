# Assumptions
## Replacing "Environment is Static"
One assumption that is being made is that the probability of a cell in the environment having changed raises with time. Another way of phrasing that is that the longer we go without viewing a cell, the less sure we are the cell hasn't changed.
- I think that this might mean that probability a cell changes is IID since we don't take into account that IRL changes are likely to be higher if there is a change nearby

## Power
I need an assumption that the agent has enough power to navigate the environment. This is tricky because I don't know how many obstacles there are or how they are arranged.
### Ideas
- Enough power to zig zag across every square in the map (possibles times some multiplier)
- Enough power to go directly to the goal (times some multiplier)


# Modeling Ideas
- Can I think of the agent as a Markov Process?

# Agent Behavior
Increasing stale time from 200 to 1000 (--stale-time 1000) made the robot explore slightly more. I think this is the correct parameter to vary to increase exploration, but also the higher it goes, the more we assume the environment doesn't meaningfully change.
