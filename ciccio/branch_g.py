"""Branch G: task-0-whitened bias-free MiniRocket MPV0 + per-class full GMM.

Pipeline (every fitted statistic reads the first task's fit rows only, once):

    input      TSCIL per-sample normalisation; channels
               ``[x_w, |x|, MA(|x|, 8)]`` with ``x_w = W (x - mu)``, ``W`` the
               Ledoit-Wolf ZCA whitening of the channel covariance of the
               first task's fit rows, ``|x|`` and ``MA(|x|, 8)`` of the
               unwhitened channels;
    transform  MiniRocket parameters fitted on those rows, bias-free
               threshold 0, MPV0 pooling (one column per kernel x dilation);
    projection per-feature standardiser + PCA to ``p = 64`` on those rows;
    head       one full-covariance Gaussian mixture per class, ``K = 32``
               capped at ``floor(n_c / 10)``, Ledoit-Wolf-shrunk EM, fitted
               once when the class arrives and never updated; equal class
               priors, score = mixture log-likelihood.

The ``--g-input`` ablation arms change only the channel block that feeds
MiniRocket (``full`` is the method):

    full        [x_w, |x|, MA(|x|, 8)]     (no whitening removed)
    no_whiten   [x, |x|, MA(|x|, 8)]
    xw          [x_w]
    x           [x]
"""

from __future__ import annotations

import time

import numpy as np

from ciccio import data as tsdata
from ciccio import features as ft

N_KERNELS = 10_000
P_PCA = 64
K_FIXED = 32
CAP_DIV = 10
MAX_ITER = 10
EM_TOL = 5e-4
G_INPUTS = ("full", "no_whiten", "xw", "x")
SPLITS = ("fit", "val", "tst")


# --------------------------------------------------------------------------- #
# numeric helpers
# --------------------------------------------------------------------------- #
def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def _chol_logdet(cov: np.ndarray):
    """Cholesky factor and log-determinant with a tiny adaptive jitter."""
    p = cov.shape[0]
    scale = max(float(np.trace(cov)) / p, 1e-12)
    jitter = 0.0
    for _ in range(10):
        mat = cov + jitter * np.eye(p)
        try:
            L = np.linalg.cholesky(mat)
            return L, 2.0 * float(np.sum(np.log(np.diag(L))))
        except np.linalg.LinAlgError:
            jitter = max(jitter * 10.0, 1e-9 * scale)
    raise np.linalg.LinAlgError("GMM covariance not positive definite")


def kmeans(X: np.ndarray, k: int, seed: int, max_iter: int = 100,
           tol: float = 1e-8):
    """Seeded k-means++ initialisation + Lloyd iterations."""
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    k = int(min(k, n))
    rng = np.random.default_rng(int(seed))
    centers = np.empty((k, p), dtype=np.float64)
    centers[0] = X[rng.integers(n)]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for j in range(1, k):
        s = float(d2.sum())
        idx = int(rng.integers(n)) if s <= 0 else int(rng.choice(n, p=d2 / s))
        centers[j] = X[idx]
        d2 = np.minimum(d2, ((X - centers[j]) ** 2).sum(axis=1))
    labels = None
    for _ in range(int(max_iter)):
        d = (X * X).sum(axis=1)[:, None] - 2.0 * (X @ centers.T) \
            + (centers * centers).sum(axis=1)[None, :]
        new_labels = d.argmin(axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        mind = d[np.arange(n), labels]
        new_centers = centers.copy()
        for j in range(k):
            sel = labels == j
            if sel.any():
                new_centers[j] = X[sel].mean(axis=0)
            else:
                new_centers[j] = X[int(np.argmax(mind))]
        shift = float(np.abs(new_centers - centers).max())
        centers = new_centers
        if shift <= tol:
            break
    d = (X * X).sum(axis=1)[:, None] - 2.0 * (X @ centers.T) \
        + (centers * centers).sum(axis=1)[None, :]
    labels = d.argmin(axis=1)
    return centers, labels, float(d[np.arange(n), labels].sum())


def _ledoit_wolf_from_moments(n: int, mean, cov, s4: float, v3,
                              sxx) -> float:
    """Ledoit-Wolf shrinkage of one component's covariance from the moments."""
    p = mean.size
    m2 = float(mean @ mean)
    tr_sxx = float(np.trace(sxx))
    s4_c = (float(s4) - 4.0 * float(mean @ v3) + 2.0 * m2 * tr_sxx
            + 4.0 * float(mean @ sxx @ mean) - 3.0 * n * m2 ** 2)
    s4_c = max(s4_c, 0.0)
    delta_ = float(np.sum(cov * cov))
    mu = float(np.trace(cov)) / p
    beta = (s4_c / n - delta_) / (p * n)
    delta = (delta_ - p * mu ** 2) / p
    if delta <= 0:
        return 0.0
    return float(min(max(beta, 0.0), delta) / delta)


def class_cap(n_c: int) -> int:
    """Per-class component cap ``floor(n_c / 10)``, at least 1."""
    return max(int(n_c) // CAP_DIV, 1)


def model_k(n_c: int, k_fixed: int = K_FIXED) -> int:
    return int(min(int(k_fixed), class_cap(n_c)))


# --------------------------------------------------------------------------- #
# head: per-class full-covariance GMM
# --------------------------------------------------------------------------- #
class GMMHead:
    """One full-covariance Gaussian mixture, fitted once on one class's rows."""

    def __init__(self, n_classes: int, k: int, seed: int = 0,
                 max_iter: int = MAX_ITER, tol: float = EM_TOL):
        self.n_classes = int(n_classes)
        self.K = int(k)
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.weights: list = [None] * self.n_classes
        self.means: list = [None] * self.n_classes
        self.chols: list = [None] * self.n_classes
        self.logdets: list = [None] * self.n_classes
        self.fitted: list = []

    def _component_logpdf(self, X, weights, means, covs):
        n = X.shape[0]
        lp = np.empty((n, self.K), dtype=np.float64)
        for k in range(self.K):
            diff = X - means[k]
            L, logdet = _chol_logdet(covs[k])
            z = np.linalg.solve(L, diff.T)
            maha = np.einsum("ij,ij->j", z, z)
            lp[:, k] = np.log(max(float(weights[k]), 1e-300)) \
                - 0.5 * (logdet + maha)
        assert np.isfinite(lp).all()
        return lp

    def _m_step(self, X, resp):
        n, p = X.shape
        nk = np.maximum(resp.sum(axis=0), 1e-9)
        weights = nk / float(n)
        means = (resp.T @ X) / nk[:, None]
        n2 = np.einsum("ij,ij->i", X, X)
        covs = []
        for k in range(self.K):
            diff = X - means[k]
            w = resp[:, k]
            sxx = (w[:, None] * diff).T @ diff
            cov = sxx / nk[k]
            sxx_abs = (w[:, None] * X).T @ X
            s4 = float(np.sum(w * n2 * n2))
            v3 = (w * n2) @ X
            shrink = _ledoit_wolf_from_moments(
                float(nk[k]), means[k], cov, s4, v3, sxx_abs)
            mu = float(np.trace(cov)) / p
            cov = (1.0 - shrink) * cov + shrink * mu * np.eye(p)
            cov = 0.5 * (cov + cov.T)
            tr = float(np.trace(cov)) / p
            covs.append(cov + max(1e-8 * tr, 1e-10) * np.eye(p))
        return weights, means, covs

    def _component_init(self, X: np.ndarray, c: int):
        n, p = X.shape
        centers, labels, _ = kmeans(X, self.K, self.seed + 1000 * int(c))
        Xd = np.asarray(X, dtype=np.float64)
        mu = Xd.mean(axis=0)
        cov0 = (Xd - mu).T @ (Xd - mu) / float(n)
        cov0 = 0.5 * (cov0 + cov0.T)
        tr = float(np.trace(cov0)) / p
        c0 = cov0 + max(1e-6 * tr, 1e-10) * np.eye(p)
        covs = [c0.copy() for _ in range(self.K)]
        resp = np.zeros((n, self.K), dtype=np.float64)
        resp[np.arange(n), labels] = 1.0
        return centers.copy(), resp, covs

    def fit_class(self, c: int, X: np.ndarray) -> None:
        c = int(c)
        assert 0 <= c < self.n_classes
        assert c not in self.fitted, "a class is fitted once and never updated"
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        assert n > self.K, (c, n, self.K)
        means, resp, covs = self._component_init(X, c)
        weights = np.full(self.K, 1.0 / self.K)
        ll = -np.inf
        for it in range(self.max_iter):
            lp = self._component_logpdf(X, weights, means, covs)
            cur_ll = float(_logsumexp(lp).mean())
            m = lp.max(axis=1, keepdims=True)
            resp = np.exp(lp - m)
            resp /= resp.sum(axis=1, keepdims=True)
            weights, means, covs = self._m_step(X, resp)
            if it > 2 and cur_ll - ll < self.tol:
                break
            ll = cur_ll
        self.weights[c] = weights
        self.means[c] = means
        Ls, lds = [], []
        for cov in covs:
            L, logdet = _chol_logdet(cov)
            Ls.append(L)
            lds.append(logdet)
        self.chols[c] = np.stack(Ls)
        self.logdets[c] = np.array(lds)
        self.fitted.append(c)
        self.fitted.sort()

    def _class_loglik(self, X: np.ndarray, c: int, chunk: int = 2048):
        out = np.empty(X.shape[0], dtype=np.float64)
        for i in range(0, X.shape[0], chunk):
            j = min(i + chunk, X.shape[0])
            B = X[i:j]
            lp = np.empty((j - i, self.K), dtype=np.float64)
            for k in range(self.K):
                diff = B - self.means[c][k]
                z = np.linalg.solve(self.chols[c][k], diff.T)
                maha = np.einsum("ij,ij->j", z, z)
                lp[:, k] = np.log(max(float(self.weights[c][k]), 1e-300)) \
                    - 0.5 * (self.logdets[c][k] + maha)
            out[i:j] = _logsumexp(lp)
        return out

    def scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        out = np.empty((X.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            out[:, j] = self._class_loglik(X, c)
        assert np.isfinite(out).all()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted)[self.scores(X).argmax(axis=1)]

    def state_bytes(self) -> int:
        total = 0
        for c in self.fitted:
            total += (self.weights[c].size + self.means[c].size
                      + self.chols[c].size)
        return int(total * 4)


class PerClassMix:
    """One GMM per class, each fitted once when its class arrives."""

    def __init__(self, n_classes: int, k_fixed: int, seed: int,
                 max_iter: int = MAX_ITER):
        self.n_classes = int(n_classes)
        self.k_fixed = int(k_fixed)
        self.seed = int(seed)
        self.max_iter = int(max_iter)
        self.heads: dict[int, GMMHead] = {}
        self.ks: dict[int, int] = {}
        self.fitted: list[int] = []

    def fit_class(self, c: int, X: np.ndarray) -> int:
        c = int(c)
        assert c not in self.heads, "a class is fitted once and never updated"
        X = np.asarray(X, dtype=np.float32)
        assert X.ndim == 2 and X.shape[0] > 1
        k = model_k(X.shape[0], self.k_fixed)
        assert X.shape[0] > k, (c, X.shape[0], k)
        head = GMMHead(self.n_classes, k, seed=self.seed,
                       max_iter=self.max_iter)
        head.fit_class(c, X)
        self.heads[c] = head
        self.ks[c] = int(k)
        self.fitted.append(c)
        self.fitted.sort()
        return int(k)

    def scores(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        assert X.ndim == 2 and len(self.fitted) > 0
        out = np.empty((X.shape[0], len(self.fitted)), dtype=np.float64)
        for j, c in enumerate(self.fitted):
            out[:, j] = self.heads[c].scores(X)[:, 0]
        assert np.isfinite(out).all()
        return out

    def state_bytes(self) -> int:
        return int(sum(self.heads[c].state_bytes() for c in self.fitted))


# --------------------------------------------------------------------------- #
# input channels: whitening + ablation arms
# --------------------------------------------------------------------------- #
def fit_zca_task0(X_fit: np.ndarray, rows0) -> tuple[np.ndarray, np.ndarray]:
    """``(W, mu)`` with ``W = Sigma^(-1/2)`` from the given (task-0) rows."""
    rows0 = np.asarray(rows0, dtype=np.int64)
    X0 = np.asarray(X_fit, dtype=np.float32)[rows0]
    C = int(X0.shape[1])
    V = X0.astype(np.float64).transpose(0, 2, 1).reshape(-1, C)
    mu = V.mean(axis=0)
    Vc = V - mu
    assert Vc.shape[0] > C + 1
    from sklearn.covariance import ledoit_wolf

    cov, _ = ledoit_wolf(Vc, assume_centered=True)
    cov = np.asarray(cov, dtype=np.float64)
    assert cov.shape == (C, C)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, max(float(evals.max()) * 1e-10, 1e-12))
    W = (evecs / np.sqrt(evals)) @ evecs.T
    W = 0.5 * (W + W.T)
    assert np.isfinite(W).all()
    return W.astype(np.float32), mu.astype(np.float32)


def apply_zca(X: np.ndarray, W: np.ndarray, mu: np.ndarray,
              chunk: int = 4096) -> np.ndarray:
    """``x_w = W (x - mu)`` at every time step, chunked over samples."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and W.shape == (X.shape[1], X.shape[1])
    assert mu.shape == (X.shape[1],)
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, X.shape[0], chunk):
        j = min(i + chunk, X.shape[0])
        out[i:j] = np.einsum("ab,nbt->nat", W, X[i:j] - mu[None, :, None],
                             optimize=True)
    assert np.isfinite(out).all()
    return out


def channel_blocks(norm: dict, arm: str, W=None, mu=None) -> dict:
    """Channel stack of every split for one ``--g-input`` arm."""
    assert arm in G_INPUTS, arm
    out = {}
    for split in SPLITS:
        X = np.asarray(norm[f"X_{split}"], dtype=np.float32)
        if arm == "x":
            A = X
        else:
            Xw = apply_zca(X, W, mu)
            if arm == "xw":
                A = Xw
            else:
                amp, env = ft.envelope_channels(X)
                A = Xw if arm == "full" else X
                A = np.concatenate([A, amp, env], axis=1)
        A = np.ascontiguousarray(A, dtype=np.float32)
        assert np.isfinite(A).all()
        out[split] = A
    return out


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
def assert_task0_rows(y_fit: np.ndarray, rows0, tasks0) -> np.ndarray:
    """Check that ``rows0`` are unique fit rows carrying only task-0 labels."""
    y_fit = np.asarray(y_fit, dtype=np.int64).reshape(-1)
    rows0 = np.asarray(rows0, dtype=np.int64).reshape(-1)
    assert rows0.size > 1, "task-0 row set is empty"
    assert rows0.min() >= 0 and rows0.max() < y_fit.size
    assert np.unique(rows0).size == rows0.size, "duplicate task-0 rows"
    t0 = np.sort(np.unique(np.asarray(tasks0, dtype=np.int64)))
    seen = np.unique(y_fit[rows0])
    assert np.isin(seen, t0).all(), (seen, t0)
    assert seen.size == t0.size, (seen, t0)
    return rows0


def task0_rows(y_fit: np.ndarray, tasks0) -> np.ndarray:
    """Fit rows carrying only the first task's classes (guarded)."""
    y_fit = np.asarray(y_fit, dtype=np.int64)
    tasks0 = np.asarray(tasks0, dtype=np.int64)
    rows0 = np.flatnonzero(np.isin(y_fit, tasks0))
    return assert_task0_rows(y_fit, rows0, tasks0)


def build_features(dataset: str, order_idx: int, seed: int,
                   blocks: dict | None = None, g_input: str = "full",
                   n_kernels: int = N_KERNELS, p: int = P_PCA,
                   device: str = "cpu", batch: int = 64) -> dict:
    """Channels -> MPV0 -> frozen task-0 standardiser + PCA."""
    if blocks is None:
        blocks = tsdata.dev_split(dataset, seed)
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    tasks = tsdata.task_classes(dataset, tsdata.class_order(dataset, order_idx))
    rows0 = task0_rows(y_fit, tasks[0])

    norm = {"n_classes": int(blocks["n_classes"])}
    for split in SPLITS:
        norm[f"X_{split}"] = tsdata.normalize_input(blocks[f"X_{split}"],
                                                    dataset)
    W = mu = None
    if g_input != "x":
        W, mu = fit_zca_task0(norm["X_fit"], rows0)
    chans = channel_blocks(norm, g_input, W, mu)
    n_ch = int(chans["fit"].shape[1])
    del norm
    params = ft.fit_params(chans["fit"][rows0], n_kernels=int(n_kernels),
                           seed=int(seed))
    raw = {s: ft.mpv0(chans[s], params, device=device, batch=batch)
           for s in SPLITS}
    del chans
    d_raw = int(raw["fit"].shape[1])
    mean, std = ft.fit_standardizer(raw["fit"][rows0])
    V = ft.fit_pca(ft.apply_standardizer(raw["fit"][rows0], mean, std), int(p))
    Z = {s: ft.project(raw[s], mean, std, V, device=device) for s in SPLITS}
    del raw
    assert Z["fit"].shape[1] == int(p)
    return {"Z": Z, "params": params, "mean": mean, "std": std, "V": V,
            "rows0": rows0, "tasks": tasks, "d_raw": d_raw, "p": int(p),
            "n_ch": n_ch, "g_input": g_input,
            "n_task0_fit": int(rows0.size)}


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def run(dataset: str, order: int, seed: int, g_input: str = "full",
        k_fixed: int = K_FIXED, n_kernels: int = N_KERNELS, p: int = P_PCA,
        device: str = "cpu", batch: int = 64, verbose: bool = False) -> dict:
    """One branch-G run: per-step test score matrices and retained MiB."""
    t_all = time.perf_counter()
    dataset = str(dataset)
    order, seed = int(order), int(seed)
    tsdata.dataset_info(dataset)
    blocks = tsdata.dev_split(dataset, seed)
    y_fit = np.asarray(blocks["y_fit"], dtype=np.int64)
    y_tst = np.asarray(blocks["y_tst"], dtype=np.int64)
    t_feat = time.perf_counter()
    feats = build_features(dataset, order, seed, blocks, g_input=g_input,
                           n_kernels=n_kernels, p=p, device=device,
                           batch=batch)
    sec_feat = time.perf_counter() - t_feat
    del blocks
    tasks = feats["tasks"]
    n_classes = int(np.unique(y_fit).size)
    Z = feats["Z"]
    assert Z["tst"].shape[0] == y_tst.size

    t0 = time.perf_counter()
    mix = PerClassMix(n_classes, int(k_fixed), int(seed))
    seen: list[int] = []
    scores: list[np.ndarray] = []
    for classes in tasks:
        for c in classes:
            sel = y_fit == int(c)
            assert sel.sum() > 0
            mix.fit_class(int(c), Z["fit"][sel])
            seen.append(int(c))
        assert mix.fitted == sorted(seen)
        S = mix.scores(Z["tst"])
        assert S.shape == (y_tst.size, len(seen))
        scores.append(np.ascontiguousarray(S, dtype=np.float64))
        if verbose:
            print(f"[G] {dataset} o{order} s{seed} t{len(scores)}/{len(tasks)} "
                  f"n_seen={len(seen)} ({time.perf_counter() - t0:.0f}s)",
                  flush=True)
    sec_head = time.perf_counter() - t0

    state_bytes = int(mix.state_bytes())
    frozen_bytes = int(feats["V"].size + feats["mean"].size
                       + feats["std"].size) * 4
    return {
        "scores": scores,
        "seen_steps": [sorted(int(c) for c in sum(tasks[:t + 1], []))
                       for t in range(len(tasks))],
        "tasks": [list(t) for t in tasks],
        "y_test": y_tst,
        "n_classes": n_classes,
        "d_raw": int(feats["d_raw"]), "p": int(feats["p"]),
        "n_ch": int(feats["n_ch"]), "g_input": g_input,
        "n_kernels": int(n_kernels),
        "n_dilations": int(feats["params"].n_dilations),
        "mini_bytes": int(feats["params"].nbytes()),
        "state_bytes": state_bytes,
        "retained_bytes": int(state_bytes + frozen_bytes),
        "retained_mib": float(state_bytes + frozen_bytes) / 2 ** 20,
        "K_mean": float(np.mean(list(mix.ks.values()))),
        "n_task0_fit": int(feats["n_task0_fit"]),
        "n_fit": int(y_fit.size),
        "time_feat_sec": float(sec_feat),
        "time_head_sec": float(sec_head),
        "time_sec": float(time.perf_counter() - t_all),
    }
