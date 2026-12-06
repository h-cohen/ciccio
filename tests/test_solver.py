"""Recursive ridge state, packed Gram and GCV rules (fast toy problems)."""

import numpy as np
import pytest
import torch

from ciccio import branch_r

N_TASKS, PER_TASK = 3, 2
N_FIT, IN_DIM, M, SEED = 12, 6, 20, 7


def _toy(n_tasks=N_TASKS, per_task=PER_TASK, n_fit=N_FIT, in_dim=IN_DIM,
         seed=SEED, scale=1.0):
    rng = np.random.default_rng(seed)
    n_classes = n_tasks * per_task
    centers = rng.standard_normal((n_classes, in_dim)) * 1.5
    Z, y = [], []
    for c in range(n_classes):
        Z.append(centers[c] + rng.standard_normal((n_fit, in_dim)))
        y.append(np.full(n_fit, c))
    return (np.vstack(Z).astype(np.float32) * np.float32(scale),
            np.concatenate(y), n_classes)


def _task_rows(t, n_fit=N_FIT, per_task=PER_TASK):
    lo = t * per_task * n_fit
    return np.arange(lo, lo + per_task * n_fit)


def test_recursive_state_equals_joint_ridge():
    """Folding tasks into (G, C) gives the joint ridge of all rows seen."""
    Z, y, n_classes = _toy()
    solver = branch_r.PrimalLiftRidge(IN_DIM, n_classes, M, SEED,
                                      gram_dtype=np.float64)
    seen = 0
    for t in range(N_TASKS):
        rows = _task_rows(t)
        solver.add_task(Z[rows], y[rows], (t + 1) * PER_TASK)
        seen = rows[-1] + 1

        # the retained state equals the from-scratch joint (G, C)
        Phi = solver.lift(Z[:seen])
        Y = np.zeros((seen, n_classes))
        Y[np.arange(seen), y[:seen]] = 1.0
        G_joint = (Phi.T.double() @ Phi.double()).cpu().numpy()
        C_joint = (Phi.T.double() @ torch.from_numpy(Y)).cpu().numpy()
        np.testing.assert_allclose(solver.dense_gram(), G_joint,
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(solver.C, C_joint, rtol=1e-10, atol=1e-10)

        # the recursive solve is the joint ridge at the same lambda
        lam, W, diag = solver.solve()
        assert diag["lambda"] == lam
        n_seen = (t + 1) * PER_TASK
        W_joint = np.linalg.solve(
            G_joint + lam * np.eye(M + 1), C_joint[:, :n_seen])
        np.testing.assert_allclose(W, W_joint, rtol=1e-8, atol=1e-10)

        # identical predictions on a held-out batch
        S = (solver.lift(Z[:seen]) @ torch.from_numpy(
            W.astype(np.float32))).double().numpy()
        S_j = (Phi.double().numpy() @ W_joint)
        np.testing.assert_array_equal(S.argmax(axis=1), S_j.argmax(axis=1))


def test_packed_gram_is_bit_identical_to_the_dense_accumulation():
    """The packed upper triangle reconstructs the dense fp32 state exactly."""
    Z, y, n_classes = _toy()
    solver = branch_r.PrimalLiftRidge(IN_DIM, n_classes, M, SEED)
    assert solver.gram_dtype == np.dtype(np.float32)
    d = solver.d
    dense = np.zeros((d, d), dtype=np.float32)
    for t in range(N_TASKS):
        rows = _task_rows(t)
        Phi = solver.lift(Z[rows])
        for j0 in range(0, d, branch_r.GRAM_CHUNK):
            j1 = min(j0 + branch_r.GRAM_CHUNK, d)
            dense[:, j0:j1] += (Phi.T @ Phi[:, j0:j1]).cpu().numpy()
        solver.add_task(Z[rows], y[rows], (t + 1) * PER_TASK)
        # exact equality, float32 and its exact float64 conversion
        np.testing.assert_array_equal(solver.dense_gram(np.float32), dense)
        np.testing.assert_array_equal(solver.dense_gram(np.float64),
                                      dense.astype(np.float64))
    assert solver.G.ndim == 1
    assert solver.G.size == d * (d + 1) // 2
    assert solver.state_mib() < solver.state_mib_dense()


def test_packed_layout_roundtrip():
    rng = np.random.default_rng(1)
    d = 7
    A = rng.standard_normal((d, d)).astype(np.float32)
    A = A + A.T
    packed = np.zeros(branch_r.gram_packed_size(d), dtype=np.float32)
    for j0, width in ((0, 3), (3, 4)):
        branch_r.gram_packed_add(packed, np.ascontiguousarray(A[:, j0:j0 + width]),
                                 d, j0)
    assert packed[0] == A[0, 0] and packed[1] == A[0, 1]
    np.testing.assert_array_equal(branch_r.gram_packed_dense(packed, d), A)


def test_no_past_task_rows_are_retained():
    """No retained array has a row axis; no lift matrix is retained either."""
    Z, y, n_classes = _toy()
    solver = branch_r.PrimalLiftRidge(IN_DIM, n_classes, M, SEED)
    assert not hasattr(solver, "phi")
    seen = 0
    for t in range(N_TASKS):
        rows = _task_rows(t)
        assert solver.add_task(Z[rows], y[rows], (t + 1) * PER_TASK) is None
        solver.solve()
        seen = rows[-1] + 1
        for name, value in vars(solver).items():
            shape = None
            if isinstance(value, np.ndarray):
                shape = value.shape
            elif torch.is_tensor(value):
                shape = tuple(value.shape)
            if shape is not None:
                assert int(shape[0]) != seen, (name, shape)
    # no lift matrix is retained either, and (d, K) is the only row axis left
    assert not hasattr(solver, "R")
    assert solver.C.shape == (M + 1, n_classes)


def test_gcv_tie_picks_the_smallest_lambda():
    """A tie in the GCV curve selects the first (smallest) grid point."""
    assert branch_r.select_lambda_index(np.array([5.0, 1.0, 1.0, 3.0])) == 1
    assert branch_r.select_lambda_index(np.array([2.0, 2.0])) == 0
    Z, y, n_classes = _toy(n_tasks=1, per_task=2, n_fit=20)
    grid = np.array([1e-3, 1e-3])
    solver = branch_r.PrimalLiftRidge(IN_DIM, 2, M, SEED, grid=grid)
    solver.add_task(Z, y, 2)
    lam, _W, diag = solver.solve()
    assert diag["lambda_idx"] == 0 and lam == grid[0]


def test_lambda_guard_band_and_masked_selection():
    """The band is [0.8, 1.25] of n/d; in it RSS/||Y||_F^2 < 1e-5 is
    inadmissible; the masked argmin keeps the smallest-lambda tie rule."""
    rss = np.array([1e-9, 1e-6, 1e-5, 1e-3])
    # the band boundaries are inside, one step out of them is not
    assert branch_r.lambda_guard_mask(4, 5, rss, 4.0) is not None      # 0.80
    assert branch_r.lambda_guard_mask(5, 4, rss, 5.0) is not None      # 1.25
    assert branch_r.lambda_guard_mask(4, 6, rss, 4.0) is None         # 0.67
    assert branch_r.lambda_guard_mask(7, 4, rss, 7.0) is None         # 1.75
    np.testing.assert_array_equal(branch_r.lambda_guard_mask(4, 5, rss, 1.0),
                                  [False, False, True, True])
    # masked argmin: the edge minimum is inadmissible, an admissible tie
    # selects the smaller lambda, an empty mask is the unguarded argmin
    gcv = np.array([0.05, 0.10, 0.10, 0.30])
    assert branch_r.select_lambda_index(gcv) == 0
    mask = np.array([False, True, True, True])
    assert branch_r.select_lambda_index(gcv, admissible=mask) == 1
    assert branch_r.select_lambda_index(
        gcv, admissible=np.zeros(gcv.size, dtype=bool)) == 0


def _unguarded_curves(solver):
    """The exact GCV curves recomputed from the solver's retained state."""
    n = int(solver.n_samples)
    G = solver.dense_gram(np.float64)
    S, U = branch_r.eigh_primal(G)
    S = np.clip(S, 0.0, None)
    B = U.T @ np.ascontiguousarray(solver.C[:, :solver.n_seen])
    return branch_r.gcv_curves_primal(S, B, n, branch_r.GCV_GRID), n


def test_lambda_guard_moves_an_edge_minimum_to_the_interior():
    """In band, an interpolating fit whose unguarded GCV minimum sits on the
    round-off edge of the grid (residual ~2e-7 of ``||Y||_F^2``) is guarded:
    the edge points are ruled inadmissible and the choice moves inside."""
    Z, y, _nc = _toy(n_tasks=1, per_task=2, n_fit=10, scale=10.0)
    solver = branch_r.PrimalLiftRidge(IN_DIM, 2, M, SEED)      # d = M + 1 = 21
    solver.add_task(Z, y, 2)
    curves, n = _unguarded_curves(solver)
    assert 0.8 <= n / solver.d <= 1.25                        # n = 20, d = 21
    unguarded = branch_r.select_lambda_index(curves["gcv"])
    assert unguarded == 0                                     # the grid edge
    assert curves["rss"][unguarded] / float(n) < branch_r.GUARD_RSS_REL

    lam, _W, diag = solver.solve()
    idx = int(diag["lambda_idx"])
    assert diag["lambda_guard"] is True
    assert diag["guard_inadmissible"] == 4
    assert idx > unguarded                                   # moved inside
    assert curves["rss"][idx] / float(n) >= branch_r.GUARD_RSS_REL
    assert lam == float(branch_r.GCV_GRID[idx])


def test_lambda_guard_out_of_band_leaves_the_selection_untouched():
    """Out of the band the guard is off: solve() returns the unguarded argmin."""
    Z, y, _nc = _toy(n_tasks=1, per_task=2, n_fit=20)         # n = 40 > 1.25 d
    solver = branch_r.PrimalLiftRidge(IN_DIM, 2, M, SEED)
    solver.add_task(Z, y, 2)
    curves, n = _unguarded_curves(solver)
    assert n / solver.d > 1.25
    _lam, _W, diag = solver.solve()
    assert diag["lambda_guard"] is False
    assert diag["guard_inadmissible"] is None
    assert diag["lambda_idx"] == branch_r.select_lambda_index(curves["gcv"])


def test_lift_matrix_is_regenerated_not_retained():
    """R is regenerated from the seed per lift, freed after, and bit-identical
    to the resident-matrix path."""
    Z, y, n_classes = _toy()
    solver = branch_r.PrimalLiftRidge(IN_DIM, n_classes, M, SEED)
    assert not hasattr(solver, "R")

    # the old resident-matrix construction: same generator, same draw
    rng = np.random.default_rng(SEED)
    R = rng.standard_normal((IN_DIM, M), dtype=np.float64)
    R /= np.sqrt(float(IN_DIM))
    resident = torch.from_numpy(np.ascontiguousarray(R, dtype=np.float32))
    regen = solver._lift_matrix()
    assert torch.equal(regen, resident)
    assert torch.equal(solver._lift_matrix(), regen)      # every regeneration

    # lifted features are bit-identical to the resident-matrix lift
    Phi = solver.lift(Z)
    manual = torch.empty((Z.shape[0], solver.d), dtype=torch.float32)
    for i0 in range(0, Z.shape[0], branch_r.LIFT_CHUNK):
        i1 = min(i0 + branch_r.LIFT_CHUNK, Z.shape[0])
        Zb = torch.from_numpy(np.ascontiguousarray(Z[i0:i1]))
        manual[i0:i1, :M] = torch.relu(Zb @ resident)
        manual[i0:i1, M:] = 1.0
    assert torch.equal(Phi, manual)
    assert torch.equal(solver.lift(Z), Phi)

    # nothing shaped like the lift matrix is retained after a lift
    for value in vars(solver).values():
        assert not (torch.is_tensor(value)
                    and tuple(value.shape) == (IN_DIM, M))


def test_rss0_rule_follows_dimension_and_data_guard():
    """``n <= d`` without duplicate evidence uses the interpolating identity."""
    rng = np.random.default_rng(0)
    n, d = 6, 9
    B = rng.standard_normal((d, 2))
    S = np.concatenate([np.linspace(10.0, 1.0, n), np.zeros(d - n)])
    cur = branch_r.gcv_curves_primal(S, B, n, branch_r.GCV_GRID)
    assert cur["rss0_mode"] == "zero-identity" and cur["rss0"] == 0.0
    cur = branch_r.gcv_curves_primal(S, B, n, branch_r.GCV_GRID,
                                     rank_deficient_evidence=True)
    assert cur["rss0_mode"] == "spectrum" and "rss0" not in cur
    # n > d: the residual outside the span is real whatever the guard says
    S2 = np.linspace(10.0, 1.0, d)
    cur = branch_r.gcv_curves_primal(S2, rng.standard_normal((d, 2)), 12,
                                     branch_r.GCV_GRID)
    assert cur["rss0_mode"] == "spectrum"


def test_data_guard_counts_duplicates_and_multiples():
    rng = np.random.default_rng(5)
    Z = rng.standard_normal((24, 6)).astype(np.float32)
    assert branch_r.duplicate_row_count(Z) == 0
    Zp = Z.copy()
    Zp[7] = np.float32(2.5) * Zp[3]
    assert branch_r.duplicate_row_count(Zp) == 1
    Zn = Z.copy()
    Zn[5] = np.float32(-3.0) * Zn[1]
    assert branch_r.duplicate_row_count(Zn) == 0
    Zz = Z.copy()
    Zz[4] = 0.0
    assert branch_r.duplicate_row_count(Zz) == 1

    y = (np.arange(24) % 2).astype(np.int64)
    solver = branch_r.PrimalLiftRidge(6, 4, 40, 5)
    solver.add_task(Zp, y, 2)
    _lam, _W, diag = solver.solve()
    assert solver.rank_deficient_evidence is True
    assert diag["rss0_mode"] == "spectrum" and diag["dup_rows_in_task"] == 1


def test_memory_accounting_packed_versus_dense():
    m, d = 400, 401
    mem = branch_r.memory_accounting(m=m, n_classes=6, d_raw=504)
    assert mem["gram_storage"] == "packed_upper_fp32"
    assert mem["mib_G"] == pytest.approx(d * (d + 1) / 2 * 4 / 2 ** 20)
    assert mem["state_mib"] == pytest.approx(mem["mib_G"])
    assert mem["mib_G_dense"] == pytest.approx(d * d * 4 / 2 ** 20)
    assert mem["state_mib"] < mem["state_mib_dense"]
    assert mem["mib_total_state"] is None
    assert mem["mib_lift_weights"] == pytest.approx(504 * m * 4 / 2 ** 20)
