"""Headless batch runs."""

from __future__ import annotations

from collections.abc import Callable
from statistics import mean

import numpy as np

from .dataset import Dataset
from .simulation import Simulation, SimulationResult

SimulationFactory = Callable[[int, np.random.Generator], Simulation]


def run_rng(seed: int, run: int) -> np.random.Generator:
    """The generator :func:`run_batch` gave run number ``run``."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(run,)))


def run_batch(
    make_simulation: SimulationFactory,
    runs: int,
    seed: int | None = 0,
    progress: Callable[[int, SimulationResult], None] | None = None,
) -> Dataset:
    """Run ``runs`` simulations built by ``make_simulation(run_index, rng)``.

    Each run gets its own generator derived from ``seed`` so a batch is
    reproducible. Each result records the seed, including the one chosen if
    ``seed`` is None, and :func:`run_rng` recreates a run's generator from it.
    """
    entropy = np.random.SeedSequence(seed).entropy
    results = []
    for i in range(runs):
        result = make_simulation(i, run_rng(entropy, i)).run()
        result.seed = entropy
        results.append(result)
        if progress:
            progress(i, result)
    return Dataset(results)


def summarize(results: Dataset) -> str:
    if not results:
        return "No runs."
    agents = [a for r in results for a in r.agents]
    lines = [
        f"runs: {len(results)}",
        f"success rate: {sum(r.success for r in results) / len(results):.1%}",
        f"mean ticks: {mean(r.ticks for r in results):.1f}",
        f"mean power used: {mean(a.power_used for a in agents):.2f}",
        f"mean replans: {mean(a.replans for a in agents):.2f}",
        "statuses: "
        + ", ".join(
            f"{s}={sum(a.status.value == s for a in agents)}"
            for s in sorted({a.status.value for a in agents})
        ),
        "assumptions (broken in % of agent-runs, mean first broken tick):",
    ]
    names = list(
        dict.fromkeys(n for r in results for per in r.assumptions.values() for n in per)
    )
    for name in names:
        firsts = [
            per[name].first_broken_tick
            for r in results
            for per in r.assumptions.values()
            if name in per
        ]
        broken = [t for t in firsts if t is not None]
        first = f"{mean(broken):.1f}" if broken else "-"
        lines.append(f"  {name}: {len(broken) / len(firsts):.1%}, {first}")
    return "\n".join(lines)
