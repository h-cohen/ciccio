"""Task-incremental protocol: one cell, its accuracy matrix and metrics.

One cell = one (dataset, class order, seed) run of the full method: branch G and
branch R over the same task stream, fused per sample, evaluated on the official
test split after every task.  The class order of run ``o`` is
``RandomState(1234 + o).permutation(C)``; two classes arrive per task.
"""

from __future__ import annotations

import time

import numpy as np

from ciccio import branch_g, branch_r, data as tsdata, fusion


def accuracy_matrix(preds: list[np.ndarray], seen_steps: list[np.ndarray],
                    test_idx: list[np.ndarray], y_test: np.ndarray) -> dict:
    """After-task accuracy matrix ``(T, T)`` and pooled seen-class accuracy."""
    y_test = np.asarray(y_test, dtype=np.int64)
    T = len(preds)
    assert len(seen_steps) == len(test_idx) == T
    a = np.full((T, T), np.nan, dtype=np.float64)
    pooled: list[float] = []
    for t in range(T):
        pred = np.asarray(preds[t], dtype=np.int64)
        assert pred.shape == (y_test.size,)
        assert np.isin(seen_steps[t], pred).all()
        for s in range(t + 1):
            idx = np.asarray(test_idx[s], dtype=np.int64)
            a[t, s] = float(np.mean(pred[idx] == y_test[idx]) * 100.0)
        mask = np.isin(y_test, np.asarray(seen_steps[t], dtype=np.int64))
        assert mask.any()
        pooled.append(float(np.mean(pred[mask] == y_test[mask]) * 100.0))
    assert np.isfinite(a[np.tril_indices(T)]).all()
    return {"acc_matrix": a, "pooled_steps": pooled}


def summarize(a: np.ndarray, pooled_steps: list[float]) -> dict:
    """Final accuracy ``A_T``, average incremental accuracy and forgetting."""
    a = np.asarray(a, dtype=np.float64)
    T = a.shape[0]
    assert a.shape == (T, T) and T > 0
    assert np.isfinite(a[np.tril_indices(T)]).all()
    final_per_task = a[T - 1].copy()
    best_per_task = np.array([np.nanmax(a[t:, t]) for t in range(T)])
    assert np.isfinite(best_per_task).all()
    return {
        "final_acc": float(final_per_task.mean()),
        "pooled_acc": float(pooled_steps[-1]),
        "avg_inc_acc": float(np.mean(pooled_steps)),
        "forgetting": float(np.mean(best_per_task - final_per_task)),
        "per_task_final": [float(v) for v in final_per_task],
        "per_task_best": [float(v) for v in best_per_task],
    }


def run_cell(dataset: str, order: int, seed: int, m: int = branch_r.LIFT_M,
             k: int = branch_g.K_FIXED, g_input: str = "full",
             kind: str = "z", w: float = fusion.W,
             n_kernels: int = branch_g.N_KERNELS, p: int = branch_g.P_PCA,
             device: str = "cpu", verbose: bool = False) -> dict:
    """Run one cell and return its metrics record plus per-step scores."""
    dataset = str(dataset)
    order, seed, m = int(order), int(seed), int(m)
    assert dataset in tsdata.DATASETS, dataset
    assert g_input in branch_g.G_INPUTS, g_input
    assert kind in fusion.FUSIONS, kind
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    bg = branch_g.run(dataset, order, seed, g_input=g_input, k_fixed=int(k),
                      n_kernels=int(n_kernels), p=int(p), device=device,
                      verbose=verbose)
    t_bg = time.perf_counter() - t0

    t0 = time.perf_counter()
    br = branch_r.run(dataset, order, seed, m=int(m),
                      n_kernels=int(n_kernels), device=device,
                      erase_past_rows=True, verbose=verbose)
    t_br = time.perf_counter() - t0

    tasks = br["tasks"]
    y_test = np.asarray(br["y_test"], dtype=np.int64)
    assert np.array_equal(y_test, np.asarray(bg["y_test"], dtype=np.int64))
    seen_steps = [np.asarray(s, dtype=np.int64) for s in br["seen_steps"]]
    T = len(tasks)
    assert len(seen_steps) == T
    for a, b in zip(seen_steps, bg["seen_steps"]):
        assert np.array_equal(a, np.asarray(b, dtype=np.int64)), "seen order"
    test_idx = [np.flatnonzero(np.isin(y_test, np.asarray(t, dtype=np.int64)))
                for t in tasks]
    assert np.unique(np.concatenate(test_idx)).size == y_test.size
    task_of_row = np.empty(y_test.size, dtype=np.int64)
    for t, idx in enumerate(test_idx):
        task_of_row[idx] = t

    t0 = time.perf_counter()
    preds = fusion.predictions(kind, bg["scores"], br["scores"], seen_steps,
                               w=float(w))
    acc = accuracy_matrix(preds, seen_steps, test_idx, y_test)
    summ = summarize(acc["acc_matrix"], acc["pooled_steps"])
    t_fuse = time.perf_counter() - t0

    memory = dict(br["memory"])
    memory["mib_G_branch"] = float(bg["retained_mib"])
    memory["mib_total_state"] = float(memory["mib_state_R"]
                                      + memory["mib_G_branch"])
    memory["mib_total_deployment"] = float(memory["mib_total_state"]
                                           + memory["mib_lift_weights"])

    return {
        "run_id": f"{dataset}_o{order}_s{seed}",
        "dataset": dataset, "order": order, "seed": seed,
        "m": int(m), "k": int(k), "g_input": g_input, "fusion": kind,
        "w": float(w), "n_kernels": int(n_kernels), "p": int(p),
        "device": str(device), "status": "ok",
        "n_classes": int(br["n_classes"]), "n_tasks": T,
        "class_order": [int(c) for c in np.asarray(tasks).ravel()],
        "tasks": [[int(c) for c in t] for t in tasks],
        "n_test": int(y_test.size),
        "d_raw_R": int(br["d_raw"]), "d_raw_G": int(bg["d_raw"]),
        "n_ch_G": int(bg["n_ch"]), "tau": br["tau"],
        "lambdas": [float(v) for v in br["lambdas"]],
        "gcv_diags": br["gcv_diags"],
        "metrics": {
            "final_acc": summ["final_acc"],
            "avg_inc_acc": summ["avg_inc_acc"],
            "forgetting": summ["forgetting"],
            "per_task_final": summ["per_task_final"],
            "acc_matrix": [[float(v) for v in row] for row in acc["acc_matrix"]],
            "pooled_steps": [float(v) for v in acc["pooled_steps"]],
            "retained_mib": memory["mib_total_state"],
        },
        "branches": {
            "G": {"g_input": g_input, "retained_mib": float(bg["retained_mib"]),
                  "d_raw": int(bg["d_raw"]), "n_ch": int(bg["n_ch"]),
                  "K_mean": float(bg["K_mean"]),
                  "n_fit": int(bg["n_fit"]),
                  "time_feat_sec": float(bg["time_feat_sec"]),
                  "time_head_sec": float(bg["time_head_sec"]),
                  "time_sec": float(bg["time_sec"])},
            "R": {"m": int(m), "retained_mib": float(br["retained_mib"]),
                  "state_bytes": int(br["state_bytes"]),
                  "gram_storage": str(memory["gram_storage"]),
                  "d_raw": int(br["d_raw"]), "tau": br["tau"],
                  "lambdas": [float(v) for v in br["lambdas"]],
                  "n_fit": int(br["n_fit"]),
                  "time_feat_sec": float(br["time_sec"]
                                         - br["time_head_sec"]),
                  "time_head_sec": float(br["time_head_sec"]),
                  "time_sec": float(br["time_sec"])},
        },
        "memory": memory,
        "state_mib": memory["state_mib"],
        "state_mib_dense": memory["state_mib_dense"],
        "time_sec": {"branch_G": float(t_bg), "branch_R": float(t_br),
                     "fuse": float(t_fuse),
                     "total": float(time.perf_counter() - t_all)},
        "scores": {"G": bg["scores"], "R": br["scores"]},
        "y_test": y_test,
        "test_task": task_of_row,
    }
