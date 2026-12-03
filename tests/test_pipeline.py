"""Leakage guards, fusion transforms and protocol metrics."""

import numpy as np
import pytest

from ciccio import branch_g, branch_r, data as tsdata, fusion, protocol


def _synthetic(n_per_class=6, n_classes=8, n_test=3, C=3, L=315, seed=0):
    rng = np.random.default_rng(seed)
    y_tr = np.repeat(np.arange(n_classes), n_per_class)
    y_te = np.repeat(np.arange(n_classes), n_test)
    X_tr = rng.standard_normal((y_tr.size, C, L)).astype(np.float32)
    X_te = rng.standard_normal((y_te.size, C, L)).astype(np.float32)
    return X_tr, y_tr, X_te, y_te


def _blocks(X_tr, y_tr, X_te, y_te, seed=0):
    return tsdata.dev_split("uwave", seed, X_tr=X_tr, y_tr=y_tr,
                            X_te=X_te, y_te=y_te)


def test_task0_row_guard_rejects_foreign_labels():
    y = np.array([0, 0, 1, 1, 2, 2])
    rows = branch_g.task0_rows(y, [0, 1])
    assert np.array_equal(rows, np.array([0, 1, 2, 3]))
    # a caller-supplied row set that carries a later class is refused
    with pytest.raises(AssertionError):
        branch_g.assert_task0_rows(y, [0, 1, 4], [0, 1])
    # ... and so is a set that misses one of the task-0 classes
    with pytest.raises(AssertionError):
        branch_g.assert_task0_rows(y, [0, 1], [0, 1])


def test_zca_reads_only_the_given_rows():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((60, 3, 40)).astype(np.float32)
    rows0 = np.arange(20)
    W1, mu1 = branch_g.fit_zca_task0(X, rows0)
    Z = X.copy()
    Z[20:] += 100.0                     # every non-task-0 row corrupted
    W2, mu2 = branch_g.fit_zca_task0(Z, rows0)
    np.testing.assert_array_equal(W1, W2)
    np.testing.assert_array_equal(mu1, mu2)


def test_branch_g_fitted_statistics_use_task0_rows_only():
    X_tr, y_tr, X_te, y_te = _synthetic()
    blocks = _blocks(X_tr, y_tr, X_te, y_te)
    rows0 = branch_g.task0_rows(blocks["y_fit"],
                                tsdata.task_classes(
                                    "uwave", tsdata.class_order("uwave", 0))[0])
    feats1 = branch_g.build_features("uwave", 0, 0, blocks, n_kernels=84, p=4)

    corrupted = dict(blocks)
    mask = np.ones(len(blocks["y_fit"]), dtype=bool)
    mask[rows0] = False
    X = blocks["X_fit"].copy()
    X[mask] += 37.0
    corrupted["X_fit"] = X
    feats2 = branch_g.build_features("uwave", 0, 0, corrupted, n_kernels=84,
                                     p=4)

    # the fitted quantities are identical ...
    np.testing.assert_array_equal(feats1["mean"], feats2["mean"])
    np.testing.assert_array_equal(feats1["std"], feats2["std"])
    np.testing.assert_array_equal(feats1["V"], feats2["V"])
    np.testing.assert_array_equal(feats1["params"].biases,
                                  feats2["params"].biases)
    # ... and so are the projected task-0 rows and every test row
    np.testing.assert_array_equal(feats1["Z"]["fit"][rows0],
                                  feats2["Z"]["fit"][rows0])
    np.testing.assert_array_equal(feats1["Z"]["tst"], feats2["Z"]["tst"])
    # the corrupted rows do change (the guard is not vacuous)
    assert not np.array_equal(feats1["Z"]["fit"][mask],
                              feats2["Z"]["fit"][mask])


def test_branch_r_fitted_statistics_use_task0_rows_only():
    X_tr, y_tr, X_te, y_te = _synthetic()
    sp = tsdata.task_split("uwave", 0, 0, y_tr=y_tr, y_te=y_te)
    rows0 = np.asarray(sp["fit_idx"][0], dtype=np.int64)
    feats1 = branch_r.build_features("uwave", 0, 0, n_kernels=84,
                                     data=(X_tr, y_tr, X_te, y_te))
    mask = np.ones(y_tr.size, dtype=bool)
    mask[rows0] = False
    X = X_tr.copy()
    X[mask] -= 21.0
    feats2 = branch_r.build_features("uwave", 0, 0, n_kernels=84,
                                     data=(X, y_tr, X_te, y_te))

    np.testing.assert_array_equal(feats1["mean"], feats2["mean"])
    np.testing.assert_array_equal(feats1["std"], feats2["std"])
    np.testing.assert_array_equal(feats1["params"].biases,
                                  feats2["params"].biases)
    np.testing.assert_array_equal(feats1["Z_fit"][rows0],
                                  feats2["Z_fit"][rows0])
    np.testing.assert_array_equal(feats1["Z_tst"], feats2["Z_tst"])
    assert not np.array_equal(feats1["Z_fit"][mask], feats2["Z_fit"][mask])


def test_zscore_fusion_is_per_row_and_rank_fusion_is_a_borda_count():
    rng = np.random.default_rng(0)
    S = rng.standard_normal((9, 4))
    alone = np.vstack([fusion.zscore_rows(S[i:i + 1]) for i in range(9)])
    np.testing.assert_array_equal(alone, fusion.zscore_rows(S))
    flat = np.zeros((2, 3))
    np.testing.assert_array_equal(fusion.zscore_rows(flat), flat)

    s_g = np.array([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0]])
    s_r = np.array([[3.0, 1.0, 2.0], [2.0, 1.0, 3.0]])
    fused = fusion.rank_fusion(s_g, s_r)
    # first row: class 0 ranks 1 in both -> best; second row: classes 1,2 tie
    assert fused[0].argmax() == 0
    assert fusion.fuse("z", s_g, s_r, w=0.75).shape == s_g.shape
    with pytest.raises(AssertionError):
        fusion.fuse("z", s_g, s_r, w=1.5)


def test_metrics_matrix_and_summary_of_a_perfect_predictor():
    rng = np.random.default_rng(1)
    n_tasks, per_task, n_test = 3, 2, 5
    y = np.repeat(np.arange(n_tasks * per_task), n_test)
    test_task = np.repeat(np.arange(n_tasks), per_task * n_test)
    preds, seen = [], []
    for t in range(n_tasks):
        seen_t = np.sort(np.unique(y[test_task <= t]))
        preds.append(y.copy())          # perfect predictions
        seen.append(seen_t)
    idx = [np.flatnonzero(test_task == t) for t in range(n_tasks)]
    acc = protocol.accuracy_matrix(preds, seen, idx, y)
    out = protocol.summarize(acc["acc_matrix"], acc["pooled_steps"])
    assert out["final_acc"] == pytest.approx(100.0)
    assert out["forgetting"] == pytest.approx(0.0)
    assert out["avg_inc_acc"] == pytest.approx(100.0)
    assert acc["acc_matrix"].shape == (n_tasks, n_tasks)
    del rng
