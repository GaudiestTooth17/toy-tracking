from collections.abc import Sequence
from collections import defaultdict
from pathlib import Path
from typing import Callable
import csv
import itertools as it

from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import hinge_loss, log_loss, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from toy_tracking.dataset import load_dataset, read_tick_csv, tick_log_header
from toy_tracking.agent import AgentStatus


DATASETS = {
    'colossal-cave': ('per_run_colossal-cave-adventure.bmp_seed1.csv',
                      'per_tick_colossal-cave-adventure.bmp_seed1.csv'),
    'labyrinth': ('per_run_labyrinth.bmp_seed1.csv', 'per_tick_labyrinth.bmp_seed1.csv'),
    'warren': ('per_run_warren.bmp_seed1.csv', 'per_tick_warren.bmp_seed1.csv'),
    'big': ('per_run_big.bmp_seed1.csv', 'per_tick_big.bmp_seed1.csv'),
}
# RNG = np.random.default_rng(42)
# KERNELS = RNG.uniform(-1, 1, size=(100, 10))


def load_tick_runs(
    path: str | Path,
    columns: Sequence[str] | None = None,
    dtype: type = np.float64,
) -> tuple[dict[str, int], np.ndarray]:
    """Read a tick log saved by ``batch.py --ticks-out`` (CSV or NPZ) as one
    2D array, with a row per agent per tick per run. The returned header maps
    each column's name to its index, so ``data[:, header["tick"]]`` is the
    ``tick`` column. ``run`` is always kept, as column 0. Rows are in the
    file's order: grouped by run, then agent, then tick. Missing values are
    NaN.

    To save memory:

    - ``columns`` keeps only those columns (plus ``run``), such as
      ``["tick", "progress.exploration"]``.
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
    wanted = header if columns is None else ["run"] + [c for c in columns if c != "run"]
    missing = sorted(set(wanted) - set(header))
    if missing:
        raise ValueError(f"Not in the tick log: {', '.join(missing)}")
    usecols = [header.index(c) for c in wanted]
    if data is None:
        table = read_tick_csv(path, len(header), usecols, dtype)
    elif usecols == list(range(len(header))) and data.dtype == dtype:
        table = data
    else:
        # Column by column, so there's no intermediate copy of the table.
        table = np.empty((len(data), len(usecols)), dtype=dtype)
        for j, c in enumerate(usecols):
            table[:, j] = data[:, c]
    return {c: j for j, c in enumerate(wanted)}, table


#: Per-run log columns left out by default: JSON lists of free text.
RUN_SUMMARY_TEXT_COLUMNS = ("changes", "config_changes")


def load_run_summaries(
    path: str | Path,
    columns: Sequence[str] | None = None,
    dtype: type = np.float64,
) -> tuple[dict[str, int], np.ndarray, dict[str, list[str]]]:
    """Read a per-run log saved by ``Dataset.save`` (``batch.py``'s CSV) as
    one array, with a row per agent per run and a column for each name in the
    returned header, ``run`` first. Use ``load_dataset`` instead for the
    results as objects.

    Cells become numbers so the table can feed a model:

    - Numbers stay numbers, and empty cells (such as an assumption that
      never broke) are NaN.
    - ``True``/``False`` are 1 and 0.
    - Other text, such as ``name``, ``status`` or ``config.heading``, is a
      code: an index into that column's list in the returned dict, in the
      order the values first appear. So ``name`` codes match the tick log's
      ``agent`` indexes.

    ``columns`` keeps only those columns (``run`` too if wanted). By
    default every column is kept except ``changes`` and ``config_changes``,
    which are lists of free text.
    """
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    if columns is None:
        wanted = [c for c in header if c not in RUN_SUMMARY_TEXT_COLUMNS]
    else:
        wanted = list(columns)
    missing = set(wanted) - set(header)
    if len(missing) > 0:
        raise ValueError(f"Not in the per-run log: {', '.join(missing)}")

    data = np.empty((len(rows), len(wanted)), dtype=dtype)
    categories = {}
    wanted = {x: i for i, x in enumerate(wanted)}
    for name, j in wanted.items():
        i = header.index(name)
        cells = [row[i] for row in rows]
        given = {c for c in cells if c != ""}
        if given <= {"True", "False"}:
            values = [np.nan if c == "" else float(c == "True") for c in cells]
        else:
            try:
                values = [float(c) if c != "" else np.nan for c in cells]
            except ValueError:
                labels = list(dict.fromkeys(c for c in cells if c != ""))
                code = {c: k for k, c in enumerate(labels)} if name != 'status' else\
                        {k: AgentStatus.integer_value(AgentStatus(k)) for k in labels}
                values = [code.get(c, np.nan) for c in cells]
                categories[name] = labels
        data[:, j] = values
    return wanted, data, categories


def get_data_for_training(tick_range: tuple[int, int],
                          process_time_series: Callable[[dict[str, int], np.ndarray], np.ndarray],
                          which):
    run_hdr, run_data, run_categories = load_run_summaries(
        DATASETS[which][0], ['run', 'status']
    )
    tick_hdr, tick_data = load_tick_runs(DATASETS[which][1])
    relevant_rows = tick_data[(tick_data[:, tick_hdr['tick']] >= tick_range[0]) &
                              (tick_data[:, tick_hdr['tick']] < tick_range[1])]
    statistics_cols = ~np.isin(np.arange(len(tick_hdr)),
                               [tick_hdr['run'], tick_hdr['tick'], tick_hdr['agent']])
    runs_to_keep = run_data[
        np.isin(run_data[:, run_hdr['run']], relevant_rows[:, tick_hdr['run']])
    ]

    processed_time_series = []
    for run, status in runs_to_keep:
        mask = relevant_rows[:, tick_hdr['run']] == run
        processed = process_time_series(tick_hdr, relevant_rows[mask][:, statistics_cols])
        processed_time_series.append(processed)

    return np.array(processed_time_series), runs_to_keep[:, run_hdr['status']]


def get_elementary_statistics_from_time_series(hdr, series):
    """
    Can be used as the process_time_series argment for get_data_for_training
    """
    ddof = len(series) != 1
    return np.array([[np.min(column), np.max(column), np.mean(column), np.var(column, ddof=ddof)]
                     for column in series.T]).flatten()


def get_min_max_from_time_series(hdr, series):
    """
    Can be used as the process_time_series argment for get_data_for_training
    """
    return np.array([[np.min(column), np.max(column)] for column in series.T]).flatten()


def get_mean_from_time_series(hdr, series):
    """
    Can be used as the process_time_series argment for get_data_for_training
    """
    return np.array([np.mean(column) for column in series.T])


def main():
    def most_common_guess_score(labels):
        s = labels.mean()
        if s < .5:
            s = 1 - s
        return s

    tick_lb = 50
    tick_ubs = [100, 150, 200, 250, 300]
    all_datasets = set(DATASETS.keys())

    # process_time_series = get_elementary_statistics_from_time_series
    # process_time_series = get_min_max_from_time_series
    process_time_series = get_mean_from_time_series
    dataset_cache = {}
    def get_cached_data(tick_bound, name):
        k = tick_bound, name
        if k not in dataset_cache:
            dataset = get_data_for_training(tick_bound, process_time_series, name)
            dataset_cache[k] = dataset
        return dataset_cache[k]

    def do_analysis(training):
        training_scores = []
        majority_vote_scores = []
        validation_scores = defaultdict(list)
        validation_maj_vote_scores = defaultdict(list)
        for tick_ub in tick_ubs:
            tick_bound = (tick_lb, tick_ub)
            X, y = get_cached_data(tick_bound, training)
            clf = LogisticRegression(random_state=0, max_iter=1000)
            # clf = SGDClassifier(loss='log_loss', random_state=0, max_iter=1000)
            clf.fit(X, y)
            training_scores.append(clf.score(X, y))
            majority_vote_scores.append(most_common_guess_score(y))

            for validation in all_datasets - {training}:
                val_X, val_y = get_cached_data(tick_bound, validation)
                validation_scores[validation].append(clf.score(val_X, val_y))
                validation_maj_vote_scores[validation].append(most_common_guess_score(val_y))

            # plot_error_contours(clf, hinge_loss, X, y)

        fig, (training_ax, validation_ax) = plt.subplots(1, 2, figsize=(12, 6))
        p = training_ax.plot(tick_ubs, training_scores, label='Training Accuracy')
        training_ax.plot(tick_ubs, majority_vote_scores,
                         linestyle='dashed', c=p[0].get_color(), label='Majority Vote Accuracy')
        training_ax.legend()
        training_ax.set_ylim(0, 1)
        for validation in all_datasets - {training}:
            p = validation_ax.plot(tick_ubs, validation_scores[validation],
                                   label=f'Accuracy on {validation}')
            validation_ax.plot(tick_ubs, validation_maj_vote_scores[validation],
                               linestyle='dashed', c=p[0].get_color(),
                               label=f'Majority vote accuracy on {validation}')
        validation_ax.legend()
        validation_ax.set_ylim(0, 1)
        fig.suptitle(f'Training Set "{training}"')
        plt.savefig(f'training-on-{training}.png', dpi=600)
        plt.close(fig)

    # Parallel(n_jobs=4)(delayed(do_analysis)(training) for training in all_datasets)
    for training in tqdm(all_datasets):
        do_analysis(training)


def plot_error_contours(clf, loss, X, y):
    coeff_deltas = np.linspace(-10, 10, 31)
    coeffs = clf.coef_
    for i, j in it.combinations(range(coeffs.shape[1]), r=2):
        experiment_coeffs = np.copy(coeffs)
        losses = np.empty((len(coeff_deltas), len(coeff_deltas)))
        coeffs_i = experiment_coeffs[i] + coeff_deltas
        coeffs_j = experiment_coeffs[j] + coeff_deltas
        for (ii, ci), (jj, cj) in it.product(enumerate(coeffs_i), enumerate(coeffs_j)):
            experiment_coeffs[i] = ci
            experiment_coeffs[j] = cj
            clf.coef_ = experiment_coeffs
            f = clf.decision_function(X)
            losses[ii, jj] = loss(y, f)


def view_projection_of_data():
    """
    I wrote this to check for obvious patterns in the data, but none turned up
    """
    run_hdr, run_data, run_categories = load_run_summaries(
        DATASETS['labyrinth'][0], ['run', 'status']
    )
    tick_hdr, tick_data = load_tick_runs(DATASETS['labyrinth'][1])
    relevant_rows = tick_data[tick_data[:, tick_hdr['tick']] == 50]
    meta_data_cols = np.isin(np.arange(len(tick_hdr)),
                             [tick_hdr['run'], tick_hdr['tick'], tick_hdr['agent']])
    scaled_data = StandardScaler().fit_transform(relevant_rows[:, ~meta_data_cols])
    print(f'{run_data.shape=}')
    run_data = run_data[np.isin(run_data[:, 0], relevant_rows[:, tick_hdr['run']])]
    print(f'{run_data.shape=}')
    n_comps = 3
    pca = PCA(n_components=n_comps)
    tsne = TSNE(n_components=n_comps, perplexity=30, init="pca", random_state=0)
    # Z = pca.fit_transform(scaled_data)
    # print(f'{pca.explained_variance_ratio_=}')
    Z = tsne.fit_transform(scaled_data)
    views = list(it.combinations(range(n_comps), r=2))
    fig, axes = plt.subplots(len(views)//2, 2, figsize=(12, 6))
    axes = axes.flatten()
    for ax, (i, j) in zip(axes, views):
        ax.scatter(Z[:, i], Z[:, j], c=run_data[:, 1], cmap='tab10', s=8)
        ax.set_title(f'Components {i} and {j}')
    plt.show()


if __name__ == '__main__':
    main()
