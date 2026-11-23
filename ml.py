from collections.abc import Sequence
from pathlib import Path

import numpy as np

from toy_tracking.dataset import load_dataset, read_tick_csv, tick_log_header


def load_tick_runs(
    path: str | Path,
    columns: Sequence[str] | None = None,
    dtype: type = np.float64,
) -> tuple[list[str], list[np.ndarray]]:
    """Read a tick log saved by ``batch.py --ticks-out`` (CSV or NPZ) as one
    array per run: ``runs[i]`` holds run ``i``'s rows, one per agent per
    tick, with a column for each name in the returned header. The ``run``
    column is left out, as the list position gives it. Missing values are
    NaN.

    To save memory:

    - The arrays are views into one block of memory, not copies. (Copying
      one keeps the whole block alive only until the views are gone.)
    - ``columns`` keeps only those columns (``tick`` and ``agent`` too if
      wanted), such as ``["tick", "progress.exploration"]``.
    - ``dtype=np.float32`` halves the memory, at about 7 significant digits.
      Ticks stay exact up to 16,777,216.

    A CSV is read with only the wanted columns and straight into ``dtype``.
    An NPZ's ``data`` array is loaded whole first, so its peak is the full
    float64 table plus the part kept, if that's smaller.
    """
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path) as f:
            header = [str(c) for c in f["header"]]
            data = f["data"]
    else:
        header = tick_log_header(path)
        data = None
    wanted = [c for c in header if c != "run"] if columns is None else list(columns)
    missing = sorted(set(wanted) - set(header))
    if missing:
        raise ValueError(f"Not in the tick log: {', '.join(missing)}")
    usecols = [header.index("run")] + [header.index(c) for c in wanted]
    if data is None:
        table = read_tick_csv(path, len(header), usecols, dtype)
    elif usecols == list(range(len(header))) and data.dtype == dtype:
        table = data
    else:
        # Column by column, so there's no intermediate copy of the table.
        table = np.empty((len(data), len(usecols)), dtype=dtype)
        for j, c in enumerate(usecols):
            table[:, j] = data[:, c]
        del data  # free the full table before splitting
    run = table[:, 0]
    if len(run) and (np.diff(run) < 0).any():
        raise ValueError("Rows aren't grouped by run in order")
    # Runs are stored one after another, so each is a slice of the table.
    n_runs = int(run[-1]) + 1 if len(run) else 0
    starts = np.searchsorted(run, np.arange(n_runs + 1))
    body = table[:, 1:]
    return wanted, [body[a:b] for a, b in zip(starts[:-1], starts[1:])]


def main():
    dataset = load_dataset('log.csv')
    print(len(dataset))
    row = dataset[0]
    print(', '.join(x for x in dir(row) if not x.startswith('__')))
    breakpoint()


if __name__ == '__main__':
    main()
