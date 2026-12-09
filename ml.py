from collections.abc import Sequence
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable
import argparse
import csv
import hashlib
import inspect
import itertools as it
import os
import sys
import threading

from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifierCV
from sklearn.manifold import TSNE
from sklearn.metrics import hinge_loss, log_loss, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sktime.classification.kernel_based import RocketClassifier
from sktime.pipeline import make_pipeline
from sktime.transformations.panel.padder import PaddingTransformer
from tqdm import tqdm
if __name__ == '__main__':  # only go into non interactive mode if this script wasn't imported
    import matplotlib
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
sys.modules['triton'] = None  # Hide Triton from PyTorch so I don't see a bunch of warnings and can keep using freethreading
import torch

from toy_tracking.agent import AgentStatus
from toy_tracking.assumptions import default_tracker
from toy_tracking.dataset import load_dataset, read_tick_csv, tick_log_header

AUTOENCODERS = {}
#: Trained autoencoders saved by load_or_train_autoencoder, so a later run
#: with the same data and code loads them instead of training them again.
AUTOENCODER_CACHE_DIR = Path('autoencoder-cache')
TRAINING_DATASETS = {
    'colossal-cave': ('per_run_colossal-cave-adventure.bmp_seed1.csv',
                      'per_tick_colossal-cave-adventure.bmp_seed1.csv'),
    'labyrinth': ('per_run_labyrinth.bmp_seed1.csv', 'per_tick_labyrinth.bmp_seed1.csv'),
    'warren': ('per_run_warren.bmp_seed1.csv', 'per_tick_warren.bmp_seed1.csv'),
    'big': ('per_run_big.bmp_seed1.csv', 'per_tick_big.bmp_seed1.csv'),
}
TESTING_DATASETS = {
    'colossal-cave': ('per_run_colossal-cave-adventure.bmp_seed0.csv',
                      'per_tick_colossal-cave-adventure.bmp_seed0.csv'),
    'labyrinth': ('per_run_labyrinth.bmp_seed0.csv', 'per_tick_labyrinth.bmp_seed0.csv'),
    'warren': ('per_run_warren.bmp_seed0.csv', 'per_tick_warren.bmp_seed0.csv'),
    'big': ('per_run_big.bmp_seed0.csv', 'per_tick_big.bmp_seed0.csv'),
}
MAPS = {
    'colossal-cave': 'maps/colossal-cave-adventure.bmp',
    'labyrinth': 'maps/labyrinth.bmp',
    'warren': 'maps/warren.bmp',
    'big': 'maps/big.bmp',
}
COLORS = {
    'colossal-cave': 'orange',
    'labyrinth': 'green',
    'warren': 'red',
    'big': 'blue',
}
METADATA_COLS = {'run', 'tick', 'agent'}
DUMMY_TRACKER = default_tracker()
TRACKER_SUBSET = {'all': list(METADATA_COLS) +
                         [f'assumption.{x.name}' for x in DUMMY_TRACKER.assumptions] +
                         [f'progress.{x.name}' for x in DUMMY_TRACKER.progress_checkers]}
TRACKER_SUBSET.update({'assumption': [x for x in TRACKER_SUBSET['all']
                                      if x.startswith('assumption') or x in METADATA_COLS],
                       'progress': [x for x in TRACKER_SUBSET['all']
                                    if x.startswith('progress') or x in METADATA_COLS]})
TRACKER_SUBSET.update({'exploration': [x for x in TRACKER_SUBSET['progress']
                                       if 'exploration' in x or x in METADATA_COLS],
                       'closing-in': [x for x in TRACKER_SUBSET['progress']
                                      if 'Closing In' in x or x in METADATA_COLS],
                       'hitting-time': [x for x in TRACKER_SUBSET['progress']
                                        if 'Hitting Time' in x or x in METADATA_COLS]})


def load_tick_runs(
    path: str | Path,
    columns: Sequence[str] | None = None,
    dtype: type = np.float32,
) -> tuple[dict[str, int], np.ndarray]:
    """
    Read a tick log saved by ``batch.py --ticks-out`` (CSV or NPZ) as one
    2D array, with a row per agent per tick per run. The returned header maps
    each column's name to its index, so ``data[:, header["tick"]]`` is the
    ``tick`` column. ``run`` is always kept, as column 0. Rows are in the
    file's order: grouped by run, then agent, then tick. Missing values are
    NaN.

    To save memory:

    - ``columns`` keeps only those columns (plus ``run``), such as
      ``["tick", "progress.exploration"]``.
    - The default ``dtype=np.float32`` takes half the memory of float64, at
      about 7 significant digits. Ticks stay exact up to 16,777,216. Pass
      ``dtype=np.float64`` for full precision.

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
    dtype: type = np.float32,
) -> tuple[dict[str, int], np.ndarray]:
    """Read a per-run log saved by ``Dataset.save`` (``batch.py``'s CSV) as
    one array, with a row per agent per run and a column for each name in the
    returned header, ``run`` first. Use ``load_dataset`` instead for the
    results as objects.

    Cells become numbers so the table can feed a model:

    - Numbers stay numbers, and empty cells (such as an assumption that
      never broke) are NaN.
    - ``True``/``False`` are 1 and 0.
    - ``status`` is coded by ``AgentStatus.integer_value``: 1 for
      ``reached_goal``, 0 for ``out_of_power`` or ``stuck``, the same in
      every file.
    - Other text, such as ``name`` or ``config.heading``, is a code: 0 for
      the first value to appear, 1 for the next new one, and so on. So
      ``name`` codes match the tick log's ``agent`` indexes, but other codes
      can differ between files.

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
        data[:, j] = values
    return wanted, data


def name_autoencoder_file(training_map: str, tick_range: tuple[int, int], file_ext: str):
    return f'{training_map}-ticks-{tick_range[0]}-{tick_range[1]}{file_ext}'


def load_data_from_disk(tick_range: tuple[int, int],
                        process_time_series: None | Callable[[dict[str, int], np.ndarray], np.ndarray],
                        which: str, for_testing: bool, use_autoencoder: bool, training_map: str,
                        cols: Sequence[str]):
    dataset = TESTING_DATASETS if for_testing else TRAINING_DATASETS
    run_hdr, run_data = load_run_summaries(dataset[which][0], ['run', 'status'])
    tick_hdr, tick_data = load_tick_runs(dataset[which][1], cols)
    relevant_rows = tick_data[(tick_data[:, tick_hdr['tick']] >= tick_range[0]) &
                              (tick_data[:, tick_hdr['tick']] < tick_range[1])]
    runs_to_keep = run_data[
        np.isin(run_data[:, run_hdr['run']], relevant_rows[:, tick_hdr['run']])
    ]

    if process_time_series is None:
        # return relevant_rows, runs_to_keep[:, run_hdr['status']]
        return relevant_rows, tick_hdr

    # NOTE: It is vital that the statistics columns all come after the metadata columns.
    #       If this isn't the case, the hstack will break tick_hdr's indices
    statistics_cols = ~np.isin(np.arange(len(tick_hdr)),
                               [tick_hdr['run'], tick_hdr['tick'], tick_hdr['agent']])
    if use_autoencoder:
        # need a new autoencoder from the current data since we are training on the current map
        if which == training_map and not for_testing:
            AUTOENCODERS[tick_range, training_map] = load_or_train_autoencoder(
                relevant_rows[:, statistics_cols],
                # One autoencoder per map and tick range: name both, so
                # each loss plot gets its own file.
                name=name_autoencoder_file(training_map, tick_range, '.pt')
            )
        encoded_data = AUTOENCODERS[tick_range, training_map].encode(
            torch.from_numpy(relevant_rows[:, statistics_cols])
        ).numpy()
        relevant_rows = np.hstack((relevant_rows[:, ~statistics_cols], encoded_data))
        statistics_cols = statistics_cols[:relevant_rows.shape[1]]

    processed_time_series = []
    for run, status in runs_to_keep:
        mask = relevant_rows[:, tick_hdr['run']] == run
        processed = process_time_series(tick_hdr, relevant_rows[mask][:, statistics_cols])
        processed_time_series.append(processed)

    if processed_time_series and processed_time_series[0].ndim == 1:
        # Summary features (elementary, minmax, ...): a table for scikit-learn
        processed_time_series = np.array(processed_time_series)
    else:
        # Time series (nothing, truncate9), which can differ in length: rows
        # are ticks, columns are checkers. Always a list of DataFrames, even
        # when the lengths match, as sktime reads a 3D array as (runs,
        # checkers, ticks), the other way round.
        processed_time_series = [pd.DataFrame(xs) for xs in processed_time_series]
    return processed_time_series, runs_to_keep[:, run_hdr['status']]


def get_elementary_statistics_from_time_series(hdr, series):
    """
    Can be used as the process_time_series argment for load_data_from_disk
    """
    ddof = len(series) != 1
    return np.array([[np.min(column), np.max(column), np.mean(column), np.var(column, ddof=ddof)]
                     for column in series.T]).flatten()


def get_min_max_from_time_series(hdr, series):
    """
    Can be used as the process_time_series argment for load_data_from_disk
    """
    return np.array([[np.min(column), np.max(column)] for column in series.T]).flatten()


def get_mean_from_time_series(hdr, series):
    """
    Can be used as the process_time_series argment for load_data_from_disk
    """
    return np.array([np.mean(column) for column in series.T])


def get_var_from_time_series(hdr, series):
    """
    Can be used as the process_time_series argment for load_data_from_disk
    """
    return np.array([np.var(column) for column in series.T])


def calc_false_rates(clf, X, y):
    """
    - false positive rate: of the runs that failed, the share predicted to succeed, FP / (FP + TN)
    - false negative rate: of the runs that succeeded, the share predicted to fail, FN / (FN + TP)

    A rate is NaN when its class has no runs
    """
    actual = y == 1
    predicted = clf.predict(X) == 1
    fp = (predicted & ~actual).sum()
    fn = (~predicted & actual).sum()
    negatives = (~actual).sum()
    positives = actual.sum()
    fpr = fp / negatives if negatives > 0 else np.nan
    fnr = fn / positives if positives > 0 else np.nan
    return fpr, fnr


class AE(torch.nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        hidden_dim = in_dim // 2
        latent_dim = 3
        self.encoder = torch.nn.Sequential(torch.nn.Linear(in_dim, hidden_dim), torch.nn.ReLU(),
                                           torch.nn.Linear(hidden_dim, hidden_dim), torch.nn.ReLU(),
                                           torch.nn.Linear(hidden_dim, latent_dim))
        self.decoder = torch.nn.Sequential(torch.nn.Linear(latent_dim, hidden_dim), torch.nn.ReLU(),
                                           torch.nn.Linear(hidden_dim, hidden_dim), torch.nn.ReLU(),
                                           torch.nn.Linear(hidden_dim, in_dim))
        # Identity until fitted. Buffers, not parameters: saved with the model
        # and moved by .to(), but not trained.
        self.register_buffer('mean', torch.zeros(in_dim))
        self.register_buffer('std', torch.ones(in_dim))

    def fit_standardization(self, data: np.ndarray) -> None:
        data = np.asarray(data, dtype=np.float64)  # float32 sums lose precision
        std = data.std(axis=0)
        std[std == 0] = 1.0
        self.mean.copy_(torch.from_numpy(data.mean(axis=0)))
        self.std.copy_(torch.from_numpy(std))

    def standardize(self, x):
        return (x - self.mean) / self.std

    def unstandardize(self, x):
        return x * self.std + self.mean

    def forward(self, x):
        encoded = self.encoder(self.standardize(x))
        return self.decoder(encoded), encoded

    @torch.no_grad()
    def encode(self, x):
        return self.encoder(self.standardize(x))

    @torch.no_grad()
    def reconstruct(self, x):
        if isinstance(x, np.ndarray):
            return self.unstandardize(self.decoder(self.encode(torch.from_numpy(x)))).numpy()
        return self.unstandardize(self.decoder(self.encode(x)))


def fraction_of_variance_unexplained(x: np.ndarray, x_hat: np.ndarray) -> float:
    # use float64 for more precision
    x = np.asarray(x, dtype=np.float64)
    x_hat = np.asarray(x_hat, dtype=np.float64)
    return float(((x - x_hat) ** 2).sum() / ((x - x.mean(axis=0)) ** 2).sum())


def train_autoencoder(autoencoder: AE, data: np.ndarray,
                      validation_data: list[tuple[str, np.ndarray]],
                      n_epochs=2048,
                      *, name='ae', seed=67):
    torch_data = torch.from_numpy(data)
    # Scale by the training data only; the autoencoder keeps these statistics
    # and applies them to whatever it encodes later.
    autoencoder.fit_standardization(data)
    # The loss compares standardized values, so every column counts alike
    # rather than the ones with the largest ranges dominating.
    target = autoencoder.standardize(torch_data)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    torch.manual_seed(seed)
    # Our dataset is small, so we can do full batch gradient descent
    losses = []
    for epoch in tqdm(range(n_epochs)):
        autoencoder.train()
        data_hat, _ = autoencoder(torch_data)
        loss = loss_fn(data_hat, target)
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    plot_training_losses(losses, name)

    autoencoder.eval()
    data_hat = autoencoder.reconstruct(torch_data).numpy()
    training_fvu = fraction_of_variance_unexplained(data, data_hat)
    print(f'# {name}')
    print(f'{training_fvu=}')
    total_val_fvu = 0
    for vname, vdata in validation_data:
        vdata_hat = autoencoder.reconstruct(torch.from_numpy(vdata)).numpy()
        val_fvu = fraction_of_variance_unexplained(vdata, vdata_hat)
        print(f'{vname}: {val_fvu=}')
        total_val_fvu += val_fvu
    print(f'{total_val_fvu=}')
    print()

    return autoencoder, losses


def plot_training_losses(losses: list[float], name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.set_title('Autoencoder training losses')
    ax.plot(losses)
    # Save this figure (not whatever pyplot thinks is current) and close it,
    # so the figures don't pile up in memory, one per autoencoder.
    fig.savefig(f'{name}-training-losses.png', dpi=400)
    plt.close(fig)


def load_or_train_autoencoder(data: np.ndarray, *,
                              name: str, cache_dir='autoencoder-cache', n_epochs=2048, seed=67) -> AE:
    """
    Train an autoencoder on data, or load the one a previous run trained, from AUTOENCODER_CACHE_DIR.
    Either way, its loss plot is saved as <name>-training-losses.png.

    A saved autoencoder is reused only if everything that decides its weights matches: the data's
    bytes, shape and type, the epochs, the seed, and the source code of AE and train_autoencoder.
    Change any of them and it trains a new one. Delete the directory to clear the cache.

    Not thread safe: seeding sets PyTorch's global random state, so it must be called while holding
    a lock if it is called by a separate thread
    """
    data = np.ascontiguousarray(data)
    key = hashlib.sha256()
    key.update(repr((data.shape, str(data.dtype), n_epochs, seed)).encode())
    key.update(inspect.getsource(AE).encode())
    key.update(inspect.getsource(train_autoencoder).encode())
    key.update(data.tobytes())
    cache_dir = Path(cache_dir)
    path = cache_dir / f'{name}-{key.hexdigest()[:16]}.pt'

    if path.exists():
        return load_autoencoder(path, data.shape[1], name)

    autoencoder = AE(data.shape[1])
    # The seed decides the initial weights, so set it before building the
    # autoencoder that gets trained.
    autoencoder, losses = train_autoencoder(AE(data.shape[1]), data, [], n_epochs,
                                            name=name, seed=seed)
    cache_dir.mkdir(exist_ok=True)
    # Write then rename, so an interrupted run can't leave a half-written file.
    tmp = path.with_suffix('.tmp')
    torch.save({'state_dict': autoencoder.state_dict(), 'losses': losses}, tmp)
    tmp.replace(path)
    return autoencoder


def load_autoencoder(path: os.PathLike, in_dim_size: int, name: str = ''):
    autoencoder = AE(in_dim_size)
    saved = torch.load(path)
    autoencoder.load_state_dict(saved['state_dict'])
    autoencoder.eval()
    if name != '':
        plot_training_losses(saved['losses'], name)
        print(f'# {name}: loaded from {path}')
    return autoencoder


def main():
    preprocessors = {
        'elementary': get_elementary_statistics_from_time_series,
        'minmax': get_min_max_from_time_series,
        'mean': get_mean_from_time_series,
        'var': get_var_from_time_series,
        'nothing': lambda hdr, series: series,
        'truncate9': lambda hdr, series: series[-9:],
        'truncate32': lambda hdr, series: series[-32:],
    }

    # autoencoder evaluation
    # def get_stats_cols(rows, hdr):
    #     statistics_cols = ~np.isin(np.arange(len(hdr)), [hdr['run'], hdr['tick'], hdr['agent']])
    #     return rows[:, statistics_cols]
    #
    # ae_datasets = {
    #     name: get_stats_cols(*load_data_from_disk((50, 100),
    #                                               None,
    #                                               name, False, False, ''))
    #     for name in TRAINING_DATASETS
    # }
    # for name, dataset in ae_datasets.items():
    #     train_autoencoder(AE(dataset.shape[1]), dataset,
    #                       [(nm, xs) for nm, xs in ae_datasets.items() if nm != name],
    #                       seed=67,
    #                       name=name)
    # exit()

    parser = argparse.ArgumentParser()
    parser.add_argument('--preprocess', type=str, choices=list(preprocessors), required=True)
    parser.add_argument('--cols', type=str, choices=list(TRACKER_SUBSET), default='all')
    parser.add_argument('--autoencode', default=False, action='store_true')
    args = parser.parse_args()

    def mk_clf():
        if args.preprocess in {'elementary', 'minmax', 'mean', 'var'}:
            return LogisticRegression(random_state=0, max_iter=1000)
        elif args.preprocess == 'nothing' or 'truncate' in args.preprocess:
            pad_length = None
            if 'truncate' in args.preprocess:
                pad_length = int(args.preprocess.replace('truncate', ''))
            return PaddingTransformer(pad_length=pad_length, fill_value=0) *\
                   RocketClassifier(rocket_transform='minirocket', num_kernels=100, n_jobs=4)
        raise ValueError(f'Unexpected value {args.preprocess}')

    def most_common_guess_score(labels):
        s = labels.mean()
        if s < .5:
            s = 1 - s
        return s

    tick_lb = 50
    tick_ubs = [100, 125, 150, 175, 200, 225, 250, 275, 300]
    all_datasets = sorted(TRAINING_DATASETS.keys())

    process_time_series = preprocessors[args.preprocess]
    cached_data_lock = threading.Lock()
    dataset_cache = {}
    def get_cached_data(tick_bound, name, for_testing, training_map: str):
        with cached_data_lock:
            # The data depends on the training map only when it goes through
            # that map's autoencoder; otherwise share it between training maps.
            k = tick_bound, name, for_testing, training_map if args.autoencode else None
            if k not in dataset_cache:
                dataset = load_data_from_disk(tick_bound, process_time_series, name, for_testing,
                                              args.autoencode, training_map, TRACKER_SUBSET[args.cols])
                dataset_cache[k] = dataset
            return dataset_cache[k]

    def do_analysis(training):
        # TODO: Make sure error distribution is approx normally distributed
        # TODO: check how well only using the progress checkers works
        training_scores = []
        majority_vote_scores = []
        validation_scores = defaultdict(list)
        validation_false_positive_rate = defaultdict(list)
        validation_false_negative_rate = defaultdict(list)
        testing_scores = defaultdict(list)
        testing_false_positive_rate = defaultdict(list)
        testing_false_negative_rate = defaultdict(list)
        validation_maj_vote_scores = defaultdict(list)
        testing_maj_vote_scores = defaultdict(list)
        for tick_ub in tick_ubs:
            tick_bound = (tick_lb, tick_ub)
            X, y = get_cached_data(tick_bound, training, False, training)
            clf = mk_clf()
            # clf = SGDClassifier(loss='log_loss', random_state=0, max_iter=1000)
            clf.fit(X, y)
            training_scores.append(clf.score(X, y))
            majority_vote_scores.append(most_common_guess_score(y))

            for map_name in all_datasets:
                if map_name != training:
                    val_X, val_y = get_cached_data(tick_bound, map_name, False, training)
                    validation_scores[map_name].append(clf.score(val_X, val_y))
                    validation_maj_vote_scores[map_name].append(most_common_guess_score(val_y))

                    fpr, fnr = calc_false_rates(clf, val_X, val_y)
                    validation_false_positive_rate[map_name].append(fpr)
                    validation_false_negative_rate[map_name].append(fnr)

                test_X, test_y = get_cached_data(tick_bound, map_name, True, training)
                testing_scores[map_name].append(clf.score(test_X, test_y))
                testing_maj_vote_scores[map_name].append(most_common_guess_score(test_y))

                fpr, fnr = calc_false_rates(clf, test_X, test_y)
                testing_false_positive_rate[map_name].append(fpr)
                testing_false_negative_rate[map_name].append(fnr)

            # plot_error_contours(clf, hinge_loss, X, y)

        def save_plots():
            fig, ((training_ax, val_mistake_rate_ax, validation_ax), (testing_ax, testing_mistake_rate_ax, map_ax)) =\
                plt.subplots(2, 3, figsize=(24, 12))
            for ax in [training_ax, val_mistake_rate_ax, validation_ax, testing_ax, testing_mistake_rate_ax]:
                ax.set_xlabel(f'Upper Bound Ticks (lower bound is {tick_lb})')
                ax.set_ylim(0, 1)
            for ax in [training_ax, validation_ax, testing_ax]:
                ax.set_ylabel('Model Accuracy')
            for ax in [val_mistake_rate_ax, testing_mistake_rate_ax]:
                ax.set_ylabel('Rate')

            training_ax.plot(tick_ubs, training_scores, label='Training Accuracy', c=COLORS[training])
            training_ax.plot(tick_ubs, majority_vote_scores,
                             linestyle='dashed', c=COLORS[training], label='Majority Vote Accuracy')
            training_ax.set_title('Training')
            training_ax.legend()
            for map_name in all_datasets:
                if map_name != training:
                    validation_ax.plot(tick_ubs, validation_scores[map_name], label=f'Accuracy on {map_name}',
                                       c=COLORS[map_name])
                    validation_ax.plot(tick_ubs, validation_maj_vote_scores[map_name],
                                       linestyle='dashed', c=COLORS[map_name],
                                       label=f'Majority vote accuracy on {map_name}')
                    val_mistake_rate_ax.plot(tick_ubs, validation_false_positive_rate[map_name],
                                             label=f'False Positive Rate on {map_name}',
                                             c=COLORS[map_name], linestyle=(0, (1, 1)))
                    val_mistake_rate_ax.plot(tick_ubs, validation_false_negative_rate[map_name],
                                             label=f'False Negative Rate on {map_name}',
                                             c=COLORS[map_name], linestyle=(5, (10, 3)))

                testing_ax.plot(tick_ubs, testing_scores[map_name], label=f'Accuracy on {map_name}', c=COLORS[map_name])
                testing_ax.plot(tick_ubs, testing_maj_vote_scores[map_name],
                                linestyle='dashed', c=COLORS[map_name], label=f'Majority vote accuracy on {map_name}')
                testing_mistake_rate_ax.plot(tick_ubs, testing_false_positive_rate[map_name],
                                             label=f'False Positive Rate on {map_name}',
                                             c=COLORS[map_name], linestyle=(0, (1, 1)))
                testing_mistake_rate_ax.plot(tick_ubs, testing_false_negative_rate[map_name],
                                             label=f'False Negative Rate on {map_name}',
                                             c=COLORS[map_name], linestyle=(5, (10, 3)))

            map_ax.imshow(plt.imread(MAPS[training]))
            map_ax.set_title(f'Render of "{training}"')

            validation_ax.legend()
            validation_ax.set_title('Validation Accuracy')
            val_mistake_rate_ax.legend()
            val_mistake_rate_ax.set_title('False Positive/Negative Rates on Validation Set')
            testing_ax.legend()
            testing_mistake_rate_ax.legend()
            testing_mistake_rate_ax.set_title('False Positive/Negative Rates on Testing Set')
            testing_ax.set_title('Tests on the same maps with a different seed')
            fig.suptitle(f'Training Set "{training}" with preprocessor {args.preprocess}' + (' (pre-autoencoded)' if args.autoencode else ''))
            plt.savefig(f'training-on-{training}.png', dpi=600)
            plt.close(fig)
        return save_plots

    with ThreadPoolExecutor(max_workers=4) as ex:
        save_plot_functions = list(ex.map(do_analysis, all_datasets))
    # save_plot_functions = list(map(do_analysis, all_datasets))
    for func in save_plot_functions:
        func()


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
    run_hdr, run_data = load_run_summaries(
        TRAINING_DATASETS['labyrinth'][0], ['run', 'status']
    )
    tick_hdr, tick_data = load_tick_runs(TRAINING_DATASETS['labyrinth'][1])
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
