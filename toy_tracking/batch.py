"""Headless batch runs."""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path
from statistics import mean

import numpy as np

from .simulation import Simulation, SimulationResult

SimulationFactory = Callable[[int, np.random.Generator], Simulation]


def run_batch(
    make_simulation: SimulationFactory,
    runs: int,
    seed: int | None = 0,
    progress: Callable[[int, SimulationResult], None] | None = None,
) -> list[SimulationResult]:
    """Run ``runs`` simulations built by ``make_simulation(run_index, rng)``.

    Each run gets its own generator derived from ``seed`` so a batch is
    reproducible and individual runs can be replayed.
    """
    seeds = np.random.SeedSequence(seed).spawn(runs)
    results = []
    for i, s in enumerate(seeds):
        result = make_simulation(i, np.random.default_rng(s)).run()
        results.append(result)
        if progress:
            progress(i, result)
    return results


def result_rows(results: list[SimulationResult]) -> list[dict]:
    """One flat row per (run, agent), with assumption stats as columns."""
    rows = []
    for run, r in enumerate(results):
        for a in r.agents:
            row = {"run": run, "ticks": r.ticks, **vars(a)}
            for name, stats in r.assumptions.get(a.name, {}).items():
                for key in ("min", "mean", "first_broken_tick", "broken_ticks"):
                    row[f"{name}.{key}"] = stats[key]
            row["changes"] = "; ".join(r.changes)
            rows.append(row)
    return rows


def write_csv(results: list[SimulationResult], path: str | Path) -> None:
    rows = result_rows(results)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(results: list[SimulationResult]) -> str:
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
            f"{s}={sum(a.status == s for a in agents)}"
            for s in sorted({a.status for a in agents})
        ),
        "assumptions (broken in % of agent-runs, mean first broken tick):",
    ]
    names = list(
        dict.fromkeys(n for r in results for per in r.assumptions.values() for n in per)
    )
    for name in names:
        firsts = [
            per[name]["first_broken_tick"]
            for r in results
            for per in r.assumptions.values()
            if name in per
        ]
        broken = [t for t in firsts if t is not None]
        first = f"{mean(broken):.1f}" if broken else "-"
        lines.append(f"  {name}: {len(broken) / len(firsts):.1%}, {first}")
    return "\n".join(lines)
