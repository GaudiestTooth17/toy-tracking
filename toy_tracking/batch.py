"""Headless batch runs."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean

import numpy as np

from .assumptions import AlignmentTracker
from .dataset import Dataset
from .scenarios import build_simulation
from .simulation import Simulation, SimulationResult

SimulationFactory = Callable[[int, np.random.Generator], Simulation]


def run_rng(seed: int, run: int) -> np.random.Generator:
    """The generator :func:`run_batch` gave run number ``run``."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(run,)))


def replay(result: SimulationResult, run: int, tracker: AlignmentTracker | None = None) -> SimulationResult:
    """Run number ``run`` of a batch again from its saved settings, seed and
    mid-run setting changes. With the same map files and assumptions, the
    result equals the saved one."""
    if result.config is None or result.seed is None:
        raise ValueError("Replaying needs the run's settings and seed")
    sim = build_simulation(result.config, run_rng(result.seed, run), tracker)
    pending = list(result.config_changes)
    while True:
        while pending and pending[0][0] <= sim.tick:
            sim.update_config(pending.pop(0)[1])
        if not sim.step():
            break
    out = sim.result()
    out.seed = result.seed
    return out


def _run_one(make_simulation: SimulationFactory, entropy: int, i: int) -> SimulationResult:
    result = make_simulation(i, run_rng(entropy, i)).run()
    result.seed = entropy
    return result


def run_batch(
    make_simulation: SimulationFactory,
    runs: int,
    seed: int | None = 0,
    progress: Callable[[int, SimulationResult], None] | None = None,
    workers: int = 1,
) -> Dataset:
    """Run ``runs`` simulations built by ``make_simulation(run_index, rng)``.

    Each run gets its own generator derived from ``seed`` so a batch is
    reproducible. Each result records the seed, including the one chosen if
    ``seed`` is None, and :func:`run_rng` recreates a run's generator from it.

    With ``workers`` above 1 the runs are spread over that many processes.
    ``make_simulation`` must then be picklable (a module-level function or a
    :func:`functools.partial` of one, not a lambda). Results come back in run
    order and equal those of a single-process batch; ``progress`` is called
    in run order too, as results arrive.
    """
    entropy = np.random.SeedSequence(seed).entropy
    run = partial(_run_one, make_simulation, entropy)
    results = []
    if workers > 1 and runs > 1:
        with ProcessPoolExecutor(max_workers=min(workers, runs)) as pool:
            outcomes = pool.map(run, range(runs))
            for i, result in enumerate(outcomes):
                results.append(result)
                if progress:
                    progress(i, result)
    else:
        for i in range(runs):
            result = run(i)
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
    progress = list(dict.fromkeys(n for r in results for per in r.progress.values() for n in per))
    if progress:
        lines.append("progress (mean final value, mean minimum):")
    for name in progress:
        stats = [per[name] for r in results for per in r.progress.values() if name in per]
        finals = [s.final for s in stats if s.final is not None]
        minima = [s.min for s in stats if s.min is not None]
        final = f"{mean(finals):.5f}" if finals else "-"
        minimum = f"{mean(minima):.5f}" if minima else "-"
        lines.append(f"  {name}: {final}, {minimum}")
    return "\n".join(lines)
