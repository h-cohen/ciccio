"""TSCIL benchmark data, class orders, task streams and row splits.

The benchmark is the task-incremental time-series dataset collection of Qiao et
al. (KDD 2024).  The loader reads the upstream *preprocessed* pickles verbatim
(no value is altered) and only transposes ``(N, L, C) -> (N, C, L)``.

Directory layout under ``$CICCIO_DATA_ROOT`` (default ``data/tscil``)::

    <root>/<dataset_dir>/x_train.pkl
    <root>/<dataset_dir>/state_train.pkl
    <root>/<dataset_dir>/x_test.pkl
    <root>/<dataset_dir>/state_test.pkl

Protocol facts reproduced here:

* class order of run ``o`` is ``np.random.RandomState(1234 + o).permutation(C)``;
* two classes per task, ``n_classes // 2`` tasks, official test split only for
  evaluation;
* every task's *training* classes are split per class into 80 % fit / 10 %
  early-stop / 10 % validation rows (the early-stop block is unused by the
  closed-form heads but kept so the split is the protocol's split).

The input normalisation reproduces the fixed, non-fitted per-sample layers of
the benchmark models: LayerNorm over channels (HAR, DailySports), InstanceNorm
over time (UWave), identity (WISDM).  GrabMyo is identity in this pipeline: the
per-time-step channel LayerNorm of the benchmark removes exactly the
cross-channel amplitude information the EMG features rely on.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

DATA_ROOT_ENV = "CICCIO_DATA_ROOT"
DEFAULT_DATA_ROOT = Path("data") / "tscil"
SEED_BASE = 1234
CLASSES_PER_TASK = 2
EPS = 1e-5

DATASETS = {
    "har": dict(dir="HAR_inertial", n_classes=6, n_tasks=3,
                length=128, channels=9, norm="layer"),
    "uwave": dict(dir="UWave", n_classes=8, n_tasks=4,
                  length=315, channels=3, norm="instance"),
    "dailysports": dict(dir="DailySports", n_classes=18, n_tasks=9,
                        length=125, channels=45, norm="layer"),
    "wisdm": dict(dir="WISDM", n_classes=18, n_tasks=9,
                  length=200, channels=3, norm="none"),
    "grabmyo": dict(dir="GRABMyo", n_classes=16, n_tasks=8,
                    length=128, channels=28, norm="none"),
}

for _info in DATASETS.values():
    _info["classes_per_task"] = _info["n_classes"] // _info["n_tasks"]


def data_root() -> Path:
    return Path(os.environ.get(DATA_ROOT_ENV, DEFAULT_DATA_ROOT))


def dataset_info(name: str) -> dict:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return DATASETS[name]


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _load_pickle(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; download the benchmark pickles into "
            f"{data_root()} (see README, 'Data')")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _as_samples(x, name: str, expected: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 3:
        raise AssertionError(f"{name}: expected a 3-D array, got {arr.shape}")
    if tuple(arr.shape[1:]) != expected:
        raise AssertionError(
            f"{name}: expected (N, {expected[0]}, {expected[1]}), got {arr.shape}")
    arr = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr).all():
        raise AssertionError(f"{name}: non-finite values")
    return np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))


def _as_labels(y, name: str, n_classes: int) -> np.ndarray:
    arr = np.asarray(y).reshape(-1)
    if not np.all(np.mod(arr, 1) == 0):
        raise AssertionError(f"{name}: non-integer labels")
    arr = arr.astype(np.int64)
    if arr.size == 0:
        raise AssertionError(f"{name}: empty labels")
    if arr.min() < 0 or arr.max() >= n_classes:
        raise AssertionError(f"{name}: labels outside [0, {n_classes})")
    return arr


def load_dataset(name: str):
    """``(X_train, y_train, X_test, y_test)``, float32 ``(N, C, L)`` / int64."""
    info = dataset_info(name)
    root = data_root() / info["dir"]
    shape = (info["length"], info["channels"])
    X_tr = _as_samples(_load_pickle(root / "x_train.pkl"),
                       f"{name}/train", shape)
    y_tr = _as_labels(_load_pickle(root / "state_train.pkl"),
                      f"{name}/train", info["n_classes"])
    X_te = _as_samples(_load_pickle(root / "x_test.pkl"),
                       f"{name}/test", shape)
    y_te = _as_labels(_load_pickle(root / "state_test.pkl"),
                      f"{name}/test", info["n_classes"])
    if len(X_tr) != len(y_tr) or len(X_te) != len(y_te):
        raise AssertionError(f"{name}: sample/label count mismatch")
    return X_tr, y_tr, X_te, y_te


# --------------------------------------------------------------------------- #
# input normalisation (fixed, not fitted)
# --------------------------------------------------------------------------- #
def _layer_norm_channels(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=1, keepdims=True)
    var = X.var(axis=1, keepdims=True)
    return (X - mean) / np.sqrt(var + EPS)


def _instance_norm_time(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=2, keepdims=True)
    var = X.var(axis=2, keepdims=True)
    return (X - mean) / np.sqrt(var + EPS)


def normalize_input(X: np.ndarray, dataset: str) -> np.ndarray:
    """Apply the dataset's fixed per-sample input normalisation to ``(N, C, L)``."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or not np.isfinite(X).all():
        raise AssertionError("expected a finite (N, C, L) array")
    mode = dataset_info(dataset)["norm"]
    if mode == "layer":
        out = _layer_norm_channels(X)
    elif mode == "instance":
        out = _instance_norm_time(X)
    elif mode == "none":
        out = X
    else:  # pragma: no cover - guarded by the table
        raise ValueError(mode)
    return np.ascontiguousarray(out, dtype=np.float32)


# --------------------------------------------------------------------------- #
# class order and tasks
# --------------------------------------------------------------------------- #
def class_order(dataset: str, order_idx: int, seed: int = SEED_BASE) -> list[int]:
    """Class arrival order of run ``order_idx``."""
    info = dataset_info(dataset)
    if order_idx < 0:
        raise ValueError("order_idx must be non-negative")
    return [int(c) for c in
            np.random.RandomState(int(seed) + int(order_idx)).permutation(
                info["n_classes"])]


def task_classes(dataset: str, order: list[int]) -> list[list[int]]:
    """Group a class order into per-task class lists."""
    info = dataset_info(dataset)
    if sorted(order) != list(range(info["n_classes"])):
        raise ValueError("order must be a permutation of 0..C-1")
    k = info["classes_per_task"]
    return [list(order[i:i + k]) for i in range(0, len(order), k)]


# --------------------------------------------------------------------------- #
# row splits
# --------------------------------------------------------------------------- #
def split_indices(y: np.ndarray, classes, rng) -> tuple[np.ndarray, ...]:
    """Stratified per-class 80/10/10 split into fit / early-stop / val rows."""
    fit, early, val = [], [], []
    for c in classes:
        idx = np.flatnonzero(y == c)
        if idx.size < 3:
            raise AssertionError(f"class {c} has only {idx.size} train samples")
        idx = idx[rng.permutation(idx.size)]
        n_fit = int(0.8 * idx.size)
        n_early = int(0.1 * idx.size)
        fit.append(idx[:n_fit])
        early.append(idx[n_fit:n_fit + n_early])
        val.append(idx[n_fit + n_early:])
    return (np.sort(np.concatenate(fit)), np.sort(np.concatenate(early)),
            np.sort(np.concatenate(val)))


def dev_split(dataset: str, seed: int, X_tr=None, y_tr=None, X_te=None,
              y_te=None) -> dict:
    """Whole-dataset fit / val / test blocks (branch-G input stream)."""
    if X_tr is None:
        X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    n_classes = int(dataset_info(dataset)["n_classes"])
    rng = np.random.default_rng(int(seed))
    fit_idx, _early, val_idx = split_indices(y_tr, list(range(n_classes)), rng)
    test_idx = np.arange(y_te.size)
    return {
        "X_fit": X_tr[fit_idx], "y_fit": y_tr[fit_idx],
        "X_val": X_tr[val_idx], "y_val": y_tr[val_idx],
        "X_tst": X_te[test_idx], "y_tst": y_te[test_idx],
        "n_classes": n_classes,
    }


def task_split(dataset: str, order_idx: int, seed: int, X_tr=None, y_tr=None,
               X_te=None, y_te=None) -> dict:
    """Per-task fit / early-stop / val / test row indices of one run."""
    if y_tr is None:
        X_tr, y_tr, X_te, y_te = load_dataset(dataset)
    info = dataset_info(dataset)
    n_classes = int(info["n_classes"])
    order = class_order(dataset, int(order_idx))
    tasks = task_classes(dataset, order)
    pos = np.full(n_classes, -1, dtype=np.int64)
    for i, c in enumerate(order):
        pos[c] = i
    rng = np.random.default_rng(int(seed))
    fit_idx, early_idx, val_idx = [], [], []
    for classes in tasks:
        f, e, v = split_indices(y_tr, classes, rng)
        fit_idx.append(f)
        early_idx.append(e)
        val_idx.append(v)
    test_idx = [np.flatnonzero(np.isin(y_te, c)) for c in tasks]
    return {
        "order": [int(c) for c in order],
        "tasks": tasks,
        "pos_of_class": pos,
        "fit_idx": fit_idx,
        "early_idx": early_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "n_classes": n_classes,
        "n_seen": [int(v) for v in np.cumsum([len(t) for t in tasks])],
    }
