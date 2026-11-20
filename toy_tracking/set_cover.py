"""Set cover solvers for brute-force exploration plans.

An instance is a sparse boolean matrix with one row per *set* (for
:func:`toy_tracking.assumptions.brute_force_plan`, a look: a position and a
direction) and one column per *element* (a cell to be seen); entry ``[s, e]``
is true when set ``s`` covers element ``e``. A cover is a list of rows that
together cover every column. Every column must be covered by some row.

- :func:`greedy_cover`: the classic greedy algorithm, which repeatedly takes
  the set covering the most uncovered elements. Fast, and within a factor of
  about ``ln(elements)`` of the smallest cover.
- :func:`branch_and_bound_cover`: an exact search for the smallest cover,
  stopped after ``time_limit`` seconds with the best cover found so far.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_array

#: Most uncovered elements the per-node independent-element bound looks at.
_INDEPENDENT_CAP = 1000


@dataclass
class CoverResult:
    """What :func:`branch_and_bound_cover` found."""

    #: Row numbers of the best cover found, in the order they were chosen.
    chosen: np.ndarray
    #: Whether the search finished, proving no smaller cover exists.
    optimal: bool
    #: The best proven lower bound on the size of a cover (``len(chosen)``
    #: when ``optimal``).
    lower_bound: int
    #: The LP relaxation's optimum (a lower bound), or None if it wasn't
    #: solved in its share of the time.
    lp_bound: float | None
    #: Search nodes visited, and seconds taken in all and for the LP.
    nodes: int
    seconds: float
    lp_seconds: float
    #: ``(seconds, size)`` each time a smaller cover was found.
    history: list[tuple[float, int]] = field(default_factory=list)


def _as_matrix(sets) -> csr_array:
    matrix = csr_array(sets, dtype=np.float32)
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    matrix.eliminate_zeros()
    if (np.bincount(matrix.indices, minlength=matrix.shape[1]) == 0).any():
        raise ValueError("some element isn't covered by any set")
    return matrix


def greedy_cover(sets) -> np.ndarray:
    """The greedy cover: repeatedly the set covering the most uncovered
    elements (the lowest-numbered one on a tie)."""
    matrix = _as_matrix(sets)
    by_element = csr_array(matrix.T)
    gain = np.diff(matrix.indptr).astype(np.int64)
    covered = np.zeros(matrix.shape[1], dtype=bool)
    chosen = []
    while not covered.all():
        best = int(np.argmax(gain))
        cells = matrix.indices[matrix.indptr[best] : matrix.indptr[best + 1]]
        new = cells[~covered[cells]]
        covered[new] = True
        chosen.append(best)
        # Every set covering a newly covered element gains one less.
        starts, ends = by_element.indptr[new], by_element.indptr[new + 1]
        hit = np.concatenate([by_element.indices[a:b] for a, b in zip(starts, ends)])
        gain -= np.bincount(hit, minlength=len(gain))
    return np.array(chosen, dtype=np.int64)


def _lp_bound(matrix: csr_array, time_limit: float) -> float | None:
    """The LP relaxation's optimum: the least total weight of sets, each
    weighted between 0 and 1, covering every element at least once. Any
    cover is at least this big. None if HiGHS doesn't solve it in time."""
    if time_limit <= 0:
        return None
    n_sets, n_elements = matrix.shape
    result = linprog(
        np.ones(n_sets),
        A_ub=-csr_array(matrix.T),
        b_ub=-np.ones(n_elements),
        bounds=(0, 1),
        method="highs",
        options={"time_limit": time_limit},
    )
    return float(result.fun) if result.status == 0 else None


def branch_and_bound_cover(sets, time_limit: float = 30.0, initial=None) -> CoverResult:
    """The smallest cover, by depth-first branch and bound, or the best
    found in ``time_limit`` seconds.

    ``initial`` is a cover to start from (row numbers of ``sets``), such as
    :func:`greedy_cover`'s: the search then only looks for smaller ones, so
    the result is never worse, and it prunes from the start. It is the
    first entry in ``history``, at 0 seconds.

    - *Preprocessing*: duplicate sets are dropped, and the LP relaxation is
      solved (with HiGHS, given at most a third of the time) for a lower
      bound on the whole problem.
    - *Branching*: take the uncovered element covered by the fewest sets
      still allowed. Some set covering it must be in the cover, so try each
      of them in turn, the one covering the most uncovered elements first.
      Once a set's branch is done it is excluded from the later branches,
      so no cover is looked at twice.
    - *Bounding*: a branch is dropped unless it could beat the best cover
      found so far. Below a node at least ``max(ceil(uncovered / most any
      allowed set covers), independent)`` more sets are needed, where
      ``independent`` counts uncovered elements no two of which share an
      allowed set (found greedily among the rarest ones), as each needs a
      set of its own.

    The search finishing proves the cover optimal, as does a cover as
    small as the LP bound (rounded up), which stops the search at once
    (before it starts, if ``initial`` is). Otherwise the result's
    ``lower_bound`` is the best of the LP bound (rounded up) and the root
    node's bound, so ``len(chosen) - lower_bound`` bounds how far from
    optimal the cover can be.
    """
    started = time.perf_counter()
    deadline = started + time_limit
    matrix = _as_matrix(sets)
    n_sets, n_elements = matrix.shape

    # Drop duplicate sets, remembering the original row numbers.
    seen: dict[bytes, int] = {}
    keep = []
    for s in range(n_sets):
        key = matrix.indices[matrix.indptr[s] : matrix.indptr[s + 1]].tobytes()
        if key not in seen:
            seen[key] = s
            keep.append(s)
    original = np.array(keep, dtype=np.int64)
    kept_as = {key: k for k, key in enumerate(seen)}  # row key -> kept row number
    start_cover = None
    if initial is not None:
        rows = [int(r) for r in initial]
        covers = np.zeros(n_elements, dtype=bool)
        for r in rows:
            covers[matrix.indices[matrix.indptr[r] : matrix.indptr[r + 1]]] = True
        if not covers.all():
            raise ValueError("initial doesn't cover every element")
        # Each row as the kept copy of it, once each.
        start_cover = list(dict.fromkeys(
            kept_as[matrix.indices[matrix.indptr[r] : matrix.indptr[r + 1]].tobytes()] for r in rows
        ))
    matrix = csr_array(matrix[original])
    n_sets = matrix.shape[0]
    by_element = csr_array(matrix.T)

    lp_started = time.perf_counter()
    lp = _lp_bound(matrix, min(time_limit / 3, deadline - lp_started))
    lp_seconds = time.perf_counter() - lp_started

    covered = np.zeros(n_elements, dtype=np.int32)
    excluded = np.zeros(n_sets, dtype=bool)
    degree = np.diff(by_element.indptr).astype(np.int64)  # allowed sets per element
    chosen: list[int] = []
    best: list[int] | None = start_cover
    history: list[tuple[float, int]] = [] if best is None else [(0.0, len(best))]
    lp_ceiling = math.ceil(lp - 1e-6) if lp is not None else 0
    # proved: a cover as small as the LP bound, so no smaller one exists.
    state = {"nodes": 0, "timed_out": False, "root_bound": 0, "proved": best is not None and len(best) <= lp_ceiling}

    def cells_of(s: int) -> np.ndarray:
        return matrix.indices[matrix.indptr[s] : matrix.indptr[s + 1]]

    def sets_of(e: int) -> np.ndarray:
        return by_element.indices[by_element.indptr[e] : by_element.indptr[e + 1]]

    def bound(uncovered: np.ndarray) -> tuple[int, np.ndarray]:
        """A lower bound on how many more sets are needed, and each allowed
        set's number of uncovered elements."""
        gains = matrix @ uncovered.astype(np.float32)
        gains[excluded] = 0.0
        count = int(uncovered.sum())
        most = float(gains.max())
        if most <= 0:
            return math.inf, gains
        by_count = math.ceil(count / most - 1e-9)
        # Uncovered elements pairwise sharing no allowed set, rarest first.
        rarest = np.flatnonzero(uncovered)
        rarest = rarest[np.argsort(degree[rarest], kind="stable")][:_INDEPENDENT_CAP]
        blocked = np.zeros(n_sets, dtype=bool)
        independent = 0
        for e in rarest:
            mine = sets_of(e)
            mine = mine[~excluded[mine]]
            if not blocked[mine].any():
                blocked[mine] = True
                independent += 1
        return max(by_count, independent), gains

    def search() -> None:
        nonlocal best
        if state["proved"]:
            return
        state["nodes"] += 1
        if time.perf_counter() > deadline:
            state["timed_out"] = True
            return
        uncovered = covered == 0
        if not uncovered.any():
            if best is None or len(chosen) < len(best):
                best = list(chosen)
                history.append((time.perf_counter() - started, len(best)))
                state["proved"] = len(best) <= lp_ceiling
            return
        rarity = np.where(uncovered, degree, np.iinfo(np.int64).max)
        e = int(np.argmin(rarity))
        if rarity[e] == 0:
            return  # an element no allowed set covers: no cover down here
        needed, gains = bound(uncovered)
        if state["nodes"] == 1:
            state["root_bound"] = needed
        if best is not None and len(chosen) + needed >= len(best):
            return
        options = sets_of(e)
        options = options[~excluded[options]]
        options = options[np.argsort(-gains[options], kind="stable")]
        tried = []
        for s in options:
            if best is not None and len(chosen) + max(needed, 1) >= len(best):
                break
            cells = cells_of(s)
            covered[cells] += 1
            chosen.append(int(s))
            search()
            chosen.pop()
            covered[cells] -= 1
            if state["timed_out"] or state["proved"]:
                break
            excluded[s] = True
            degree[cells] -= 1
            tried.append(s)
        for s in tried:
            excluded[s] = False
            degree[cells_of(s)] += 1

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, n_elements + 1000))
    try:
        search()
    finally:
        sys.setrecursionlimit(limit)

    optimal = best is not None and (state["proved"] or not state["timed_out"])
    root = state["root_bound"] if math.isfinite(state["root_bound"]) else 0
    lower = len(best) if optimal else max(lp_ceiling, root)
    return CoverResult(
        chosen=original[np.array(best if best is not None else [], dtype=np.int64)],
        optimal=optimal,
        lower_bound=lower,
        lp_bound=lp,
        nodes=state["nodes"],
        seconds=time.perf_counter() - started,
        lp_seconds=lp_seconds,
        history=history,
    )
