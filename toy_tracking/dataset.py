"""The record of a batch of simulations, in memory and on disk.

A :class:`Dataset` is a list of :class:`SimulationResult`, one per run.
:func:`run_batch` returns one, :meth:`Dataset.save` writes it to a CSV and
:func:`load_dataset` reads it back, equal to what was saved::

    data = run_batch(make_simulation, runs=100)
    data.save("log.csv")
    assert load_dataset("log.csv") == data

The CSV has one row per agent per run. ``config.*`` columns are the run's
:class:`ScenarioConfig`, with dots following its structure (``config.power.
capacity``). A column named ``assumption.<name>.<stat>`` is that field of the
agent's :class:`AssumptionSummary` for that assumption checker, and
``progress.<name>.<stat>`` that field of its :class:`ProgressSummary` for that
progress checker. (Logs from before the two categories name assumption
columns ``<name>.<stat>``; those still load as assumptions.) The rest are
run-level values or fields of :class:`AgentResult`. Columns are matched to those dataclasses' fields, so a
field added to any of them is saved and loaded automatically. A file with columns that match nothing is rejected rather
than partly loaded.

The per-run log leaves out each checker's value at each tick. :meth:`Dataset.
tick_log` gathers those into a :class:`TickLog`, a table with one row per
agent per tick per run, which saves to a CSV or an NPZ file (see
:meth:`TickLog.save`) and loads back with :func:`load_tick_log`.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import MISSING, dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from types import NoneType
from typing import Any, get_args, get_type_hints

import numpy as np

from .assumptions import AssumptionSummary, ProgressSummary
from .scenarios import ScenarioConfig
from .simulation import AgentResult, SimulationResult

Row = dict[str, str]

_RUN_COLUMNS = frozenset({"run", "seed", "ticks", "changes", "config_changes"})


@dataclass
class Dataset:
    """Results of a batch. A run's number is its position in ``results``."""

    results: list[SimulationResult]

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[SimulationResult]:
        return iter(self.results)

    def __getitem__(self, index: int) -> SimulationResult:
        return self.results[index]

    @property
    def assumption_names(self) -> list[str]:
        """Every assumption checker in the dataset, in first-seen order."""
        return list(
            dict.fromkeys(n for r in self.results for per in r.assumptions.values() for n in per)
        )

    @property
    def progress_names(self) -> list[str]:
        """Every progress checker in the dataset, in first-seen order."""
        return list(
            dict.fromkeys(n for r in self.results for per in r.progress.values() for n in per)
        )

    def save(self, path: str | Path) -> None:
        """Write to a CSV that :func:`load_dataset` reads back unchanged."""
        rows = [row for run, r in enumerate(self.results) for row in _to_rows(run, r)]
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def tick_log(self) -> TickLog:
        """Every checker's value for every agent at every tick of every run,
        as a :class:`TickLog`."""
        agents = list(dict.fromkeys(name for r in self.results for name in r.history))
        columns = list(
            dict.fromkeys(
                f"{h.category}.{name}"
                for r in self.results
                for per in r.history.values()
                for name, h in per.items()
            )
        )
        index = {c: i for i, c in enumerate(TICK_LOG_COLUMNS + columns)}
        blocks = []
        for run, r in enumerate(self.results):
            for agent, per in r.history.items():
                ticks = np.unique(np.concatenate([h.ticks for h in per.values()] or [[]]))
                block = np.full((len(ticks), len(index)), np.nan)
                block[:, 0] = run
                block[:, 1] = ticks
                block[:, 2] = agents.index(agent)
                for name, h in per.items():
                    block[np.searchsorted(ticks, h.ticks), index[f"{h.category}.{name}"]] = h.values
                blocks.append(block)
        data = np.concatenate(blocks) if blocks else np.empty((0, len(index)))
        return TickLog(TICK_LOG_COLUMNS + columns, data, agents)


#: The tick log's first columns; the rest are ``<category>.<checker name>``.
TICK_LOG_COLUMNS = ["run", "tick", "agent"]


@dataclass(eq=False)
class TickLog:
    """Checker values tick by tick: ``data`` has one row per agent per tick
    per run, and a column for each name in ``header``.

    - ``run``: the run's number in the batch.
    - ``tick``: the tick, counted from 1 (the first values are taken after
      the first tick).
    - ``agent``: the agent, as an index into ``agents``.
    - ``assumption.<name>`` and ``progress.<name>``: that checker's value.

    A value the run or agent doesn't have, such as a checker another run
    used but this one didn't, is NaN.
    """

    header: list[str]
    data: np.ndarray
    agents: list[str]

    def column(self, name: str) -> np.ndarray:
        """The column named ``name``."""
        return self.data[:, self.header.index(name)]

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, TickLog)
            and self.header == other.header
            and self.agents == other.agents
            and self.data.shape == other.data.shape
            and bool(np.array_equal(self.data, other.data, equal_nan=True))
        )

    def save(self, path: str | Path) -> None:
        """Write to ``path``, as an NPZ file if it ends in ``.npz``, else as a
        CSV. :func:`load_tick_log` reads either back unchanged.

        - *NPZ*: arrays ``data`` (floats), ``header`` (the column names) and
          ``agents`` (the agent names ``agent`` indexes).
        - *CSV*: a header row, then the rows of ``data``, with ``NaN`` in
          empty cells. Agent names aren't in the CSV; ``agent`` indexes them
          in the order they first appear in the batch, which is also their
          order in the per-run log.
        """
        if Path(path).suffix.lower() == ".npz":
            np.savez_compressed(
                path,
                data=self.data,
                header=np.array(self.header, dtype=str),
                agents=np.array(self.agents, dtype=str),
            )
            return
        whole = [i for i, c in enumerate(self.header) if c in TICK_LOG_COLUMNS]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.header)
            for row in self.data:
                writer.writerow(
                    "NaN" if v != v else str(int(v)) if i in whole else repr(float(v))
                    for i, v in enumerate(row)
                )


def load_tick_log(path: str | Path) -> TickLog:
    """Read a file written by :meth:`TickLog.save`. A CSV has no agent names,
    so its ``agents`` is empty."""
    if Path(path).suffix.lower() == ".npz":
        with np.load(path) as f:
            return TickLog([str(c) for c in f["header"]], f["data"], [str(a) for a in f["agents"]])
    header = tick_log_header(path)
    return TickLog(header, read_tick_csv(path, len(header)), [])


def tick_log_header(path: str | Path) -> list[str]:
    """The column names of a tick log CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


def read_tick_csv(
    path: str | Path, n_columns: int, usecols: list[int] | None = None, dtype: Any = np.float64
) -> np.ndarray:
    """The rows of a tick log CSV, straight into an array (only the
    ``usecols`` columns, if given), without a Python object per value."""
    import warnings

    width = n_columns if usecols is None else len(usecols)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a log with no rows
        data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=usecols, dtype=dtype, ndmin=2)
    return data.reshape(-1, width)


def _flatten(config: Any, prefix: str) -> dict[str, Any]:
    """A dataclass's fields as ``{"<prefix>.<field>": value}``, recursively."""
    row = {}
    for f in fields(config):
        key, value = f"{prefix}.{f.name}", getattr(config, f.name)
        if is_dataclass(value):
            row.update(_flatten(value, key))
        else:
            row[key] = value.name if isinstance(value, Enum) else value
    return row


# Config columns are matched by their full names, so they can't be mistaken
# for checker columns.
_CONFIG_COLUMNS = frozenset(_flatten(ScenarioConfig(""), "config"))


def load_dataset(path: str | Path) -> Dataset:
    """Read a CSV written by :meth:`Dataset.save`."""
    runs: dict[str, list[Row]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            missing = sorted({"run", "ticks"} - row.keys())
            if missing:
                raise ValueError(f"Row is missing required column(s): {', '.join(missing)}")
            runs.setdefault(row["run"], []).append(row)
    return Dataset([_from_rows(rows) for rows in runs.values()])


def _to_rows(run: int, result: SimulationResult) -> Iterator[dict[str, Any]]:
    # Rows exist per agent, so a run without agents couldn't be read back.
    if not result.agents:
        raise ValueError(f"Run {run} has no agents, so it can't be saved")
    for agent in result.agents:
        row = {
            "run": run,
            "seed": result.seed,
            "ticks": result.ticks,
            **vars(agent),
            "status": agent.status.value,
        }
        for name, stats in result.assumptions.get(agent.name, {}).items():
            row.update({f"assumption.{name}.{key}": value for key, value in vars(stats).items()})
        for name, stats in result.progress.get(agent.name, {}).items():
            row.update({f"progress.{name}.{key}": value for key, value in vars(stats).items()})
        row["changes"] = json.dumps(result.changes)
        row["config_changes"] = json.dumps(result.config_changes)
        if result.config is not None:
            row.update(_flatten(result.config, "config"))
        yield row


def _from_rows(rows: list[Row]) -> SimulationResult:
    """Rebuild one run from its rows, which repeat the run-level columns."""
    agents = []
    assumptions = {}
    progress = {}
    for row in rows:
        columns, groups = _split_columns(row)
        agent = AgentResult(**_parse_columns(AgentResult, columns - _RUN_COLUMNS, row))
        agents.append(agent)
        # A row has empty cells for checkers only other agents or runs have.
        assumptions[agent.name], progress[agent.name] = (
            {
                name: cls(**_parse_columns(cls, group.keys(), group))
                for (kind, name), group in groups.items()
                if kind == category and any(group.values())
            }
            for category, cls in (("assumption", AssumptionSummary), ("progress", ProgressSummary))
        )
    return SimulationResult(
        ticks=int(rows[0]["ticks"]),
        agents=agents,
        assumptions=assumptions,
        changes=_changes(rows[0].get("changes", "")),
        config=_config(rows[0]),
        seed=_parse(rows[0].get("seed", ""), int | None),
        config_changes=[
            (int(tick), changes) for tick, changes in json.loads(rows[0].get("config_changes") or "[]")
        ],
        progress=progress,
    )


def _config(row: Row) -> ScenarioConfig | None:
    """The run's settings, or None if the log doesn't have them."""
    columns = {key.removeprefix("config."): row[key] for key in _CONFIG_COLUMNS & row.keys()}
    if not any(columns.values()):
        return None
    return _parse_nested(ScenarioConfig, columns)


def _parse_nested(cls: type, columns: Row) -> Any:
    """Build dataclass ``cls`` from columns named after its fields, where a
    nested dataclass field ``f`` has columns ``f.<its fields>``. Nested
    settings missing from the file (older logs) take their defaults."""
    hints = get_type_hints(cls)
    nested = {}
    for f in fields(cls):
        if is_dataclass(hints[f.name]):
            prefix = f"{f.name}."
            sub = {k.removeprefix(prefix): v for k, v in columns.items() if k.startswith(prefix)}
            if sub:
                nested[f.name] = _parse_nested(hints[f.name], sub)
    flat = {k: v for k, v in columns.items() if "." not in k}
    return cls(**nested, **_parse_columns(cls, flat.keys(), flat))


def _split_columns(row: Row) -> tuple[set[str], dict[tuple[str, str], Row]]:
    """Separate a row's plain column names from its checker columns, grouped
    by ``(category, checker name)``.

    Checker columns are ``<category>.<name>.<stat>``, split at the first and
    last dots, as checker names may contain dots. Older logs' ``<name>.<stat>``
    columns are assumptions."""
    columns = set()
    groups: dict[tuple[str, str], Row] = {}
    for key, value in row.items():
        if key in _CONFIG_COLUMNS:
            continue
        name, _, stat = key.rpartition(".")
        if not name:
            columns.add(key)
            continue
        category, _, rest = name.partition(".")
        if category not in ("assumption", "progress") or not rest:
            category, rest = "assumption", name
        groups.setdefault((category, rest), {})[stat] = value
    return columns, groups


def _parse_columns(cls: type, names: set[str], row: Row) -> dict[str, Any]:
    """Constructor arguments for dataclass ``cls`` from the ``names`` columns
    of ``row``, converted to the fields' types."""
    hints = get_type_hints(cls)
    unknown = sorted(names - hints.keys())
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} column(s): {', '.join(unknown)}")
    parsed = {}
    missing = []
    for f in fields(cls):
        if f.name in names and row[f.name] is not None:
            parsed[f.name] = _parse(row[f.name], hints[f.name])
        elif f.default is MISSING and f.default_factory is MISSING:
            missing.append(f.name)
    if missing:
        raise ValueError(f"Row is missing required column(s): {', '.join(missing)}")
    return parsed


def _parse(value: str, hint: Any) -> Any:
    """Convert one cell to the type ``hint``, or ``T | None`` (empty is None)."""
    types = get_args(hint) or (hint,)
    if value == "" and NoneType in types:
        return None
    base = next(t for t in types if t is not NoneType)
    if base is bool:
        if value not in ("True", "False"):
            raise ValueError(f"Expected True or False, not {value!r}")
        return value == "True"
    if issubclass(base, Enum) and value in base.__members__:
        return base[value]
    return base(value)


def _changes(value: str) -> list[str]:
    # Logs from before changes were stored as JSON joined them with "; ".
    if value.startswith("["):
        return json.loads(value)
    return [c for c in value.split("; ") if c]
