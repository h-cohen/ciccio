"""Branch R: MiniRocket PPV/MPV + EMG blocks + ReLU lift + recursive ridge.

Pipeline (every fitted statistic reads the first task's fit rows only):

    input      TSCIL per-sample normalisation; channels ``[x, |x|, MA(|x|, 8)]``
    features   MiniRocket parameters fitted on the first task's fit rows,
               PPV and MPV pooled at those biases, plus the classic EMG block
               (8 per channel) and the channel-covariance block
               (``log(x x^T / L + eps I)`` upper triangle);
    standardiser per-feature mean/std of the first task's fit rows, frozen;
    lift       ``phi(z) = [relu(z R), 1]`` with ``R`` a fixed Gaussian matrix,
               entries ``N(0, 1/d)``, no bias; ``R`` is regenerated from its
               seed whenever rows are lifted and freed right after (never
               part of the retained state);
    head       exact recursive ridge on the lifted rows, retained as the packed
               upper triangle of ``G = sum phi phi^T`` (float32), ``C = sum phi
               y^T`` (float64) and the per-class counts; the ridge penalty is
               re-selected after every task by exact GCV computed from that
               state (``logspace(-3, 7, 41)``, smallest lambda on ties); near
               the interpolation threshold, ``0.8 <= n/d <= 1.25`` with ``n``
               the rows seen and ``d = M + 1``, grid points whose residual falls
               below ``1e-5`` of ``||Y||_F^2`` are inadmissible (the unguarded
               argmin if none is admissible).

No lifted row of a past task is retained: the task's rows are folded into
``(G, C)`` and erased.  The lift matrix is likewise never kept between tasks
(it is regenerated from its seed for every lift and freed right after).  ``G``
is stored as the packed upper triangle ``(M+1)(M+2)/2`` float32 entries, i.e.
half the dense ``(M+1)^2`` block, and reconstructed to a dense matrix only
transiently for the eigendecomposition of the solve.
"""

from __future__ import annotations

import time

import numpy as np

from ciccio import data as tsdata
from ciccio import features as ft

N_KERNELS = 10_000
LIFT_M = 18_500
GCV_GRID = np.logspace(-3, 7, 41)
#: near-interpolation band of ``n/d`` (rows seen / lifted dimension) that arms
#: the GCV lambda guard
GUARD_BAND = (0.8, 1.25)
#: ``RSS(lambda)/||Y||_F^2`` below which an in-band grid point is inadmissible
GUARD_RSS_REL = 1e-5
LIFT_CHUNK = 2048
GRAM_CHUNK = 4096
STATE_DTYPE = np.float32
EIGH_DRIVER = "evr"
GRAM_STORAGE = "packed_upper_fp32"


def mib(nbytes: float) -> float:
    return float(nbytes) / 2 ** 20


# --------------------------------------------------------------------------- #
# packed upper triangle of the symmetric Gram
# --------------------------------------------------------------------------- #
def gram_packed_size(d: int) -> int:
    d = int(d)
    assert d > 0, d
    return d * (d + 1) // 2


def gram_packed_add(packed: np.ndarray, blk: np.ndarray, d: int,
                    j0: int) -> None:
    """Add the upper triangle of a dense column block to the packed Gram.

    ``blk`` holds the columns ``j0 .. j0 + width - 1`` of the task block
    ``Phi^T Phi``.  The packed layout is row-major: position
    ``i*d - i*(i-1)/2 + (j - i)`` holds ``G[i, j]``.  The float32 adds are the
    ones the dense state would do, element by element and in the same order.
    """
    packed = np.asarray(packed)
    blk = np.asarray(blk)
    d, j0 = int(d), int(j0)
    assert packed.ndim == 1 and packed.size == gram_packed_size(d), (
        packed.shape, d)
    assert blk.ndim == 2 and blk.shape[0] == d and blk.shape[1] > 0, blk.shape
    assert j0 >= 0 and j0 + blk.shape[1] <= d, (j0, blk.shape, d)
    assert np.result_type(packed) == np.result_type(blk), (
        packed.dtype, blk.dtype)
    j1 = j0 + int(blk.shape[1])
    for i in range(j1):
        c0 = j0 if j0 > i else i
        base = i * d - i * (i - 1) // 2 + (c0 - i)
        n = j1 - c0
        packed[base:base + n] += blk[i, c0 - j0:j1 - j0]


def gram_packed_dense(packed: np.ndarray, d: int, dtype=None) -> np.ndarray:
    """Transient dense reconstruction (upper triangle mirrored, no arithmetic)."""
    packed = np.asarray(packed)
    d = int(d)
    dtype = np.dtype(packed.dtype if dtype is None else dtype)
    assert packed.ndim == 1 and packed.size == gram_packed_size(d), (
        packed.shape, d)
    G = np.empty((d, d), dtype=dtype)
    off = 0
    for i in range(d):
        n = d - i
        row = packed[off:off + n]
        off += n
        G[i, i:] = row
        G[i:, i] = row
    assert off == packed.size, (off, packed.size)
    return G


def eigh_primal(G: np.ndarray, device: str = "cpu"):
    """Float64 eigendecomposition of the symmetric state ``G``."""
    a = np.ascontiguousarray(G, dtype=np.float64)
    assert a.ndim == 2 and a.shape[0] == a.shape[1], a.shape
    n = int(a.shape[0])
    if str(device).startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            try:
                t = torch.from_numpy(a).to(device)
                S, U = torch.linalg.eigh(t)
                return S.cpu().numpy(), U.cpu().numpy()
            except torch.OutOfMemoryError:            # pragma: no cover
                torch.cuda.empty_cache()
    import scipy.linalg as sla

    w, v = sla.eigh(a, driver=EIGH_DRIVER, check_finite=False, overwrite_a=True)
    assert w.shape == (n,) and v.shape == (n, n)
    assert np.isfinite(w).all() and np.isfinite(v).all()
    return np.ascontiguousarray(w), np.ascontiguousarray(v)


def signal_directions(S: np.ndarray, n: int) -> np.ndarray:
    """Eigenvalues the state can carry: at most ``n`` positive directions."""
    S = np.asarray(S, dtype=np.float64)
    n = int(n)
    assert S.ndim == 1 and S.size > 0 and n > 1
    assert S.max() > 0.0
    pos = S > 0.0
    assert pos.any()
    if int(pos.sum()) > n:
        keep = np.argsort(S)[::-1][:n]
        pos = np.zeros(S.size, dtype=bool)
        pos[keep] = True
    assert int(pos.sum()) <= n
    return pos


def duplicate_row_count(Z: np.ndarray, chunk: int = 4096) -> int:
    """Rows that add no new lift direction: duplicates, multiples, zeros.

    Every row is normalised to unit norm, rounded to ``1e-6`` and hashed; a row
    whose hash was already seen is an exact duplicate or a positive multiple of
    an earlier row.  All-zero rows are counted too.  Negative multiples are not
    flagged (``relu(-a z R)`` is not proportional to ``relu(z R)``).  Only the
    integer count is kept by the caller -- never rows or hashes.
    """
    import hashlib

    Z = np.asarray(Z)
    assert Z.ndim == 2 and Z.shape[0] > 0, Z.shape
    assert np.isfinite(Z).all()
    n_rows = int(Z.shape[0])
    chunk = max(1, int(chunk))
    nrm = np.empty(n_rows, dtype=np.float64)
    for i0 in range(0, n_rows, chunk):
        i1 = min(i0 + chunk, n_rows)
        blk = Z[i0:i1].astype(np.float64)
        nrm[i0:i1] = np.sqrt(np.einsum("ij,ij->i", blk, blk))
    zero = ~(nrm > 0.0)
    n_dup = int(zero.sum())
    seen: set[bytes] = set()
    for i0 in range(0, n_rows, chunk):
        i1 = min(i0 + chunk, n_rows)
        sel = np.flatnonzero(~zero[i0:i1]) + i0
        if sel.size == 0:
            continue
        U = Z[sel].astype(np.float64) / nrm[sel][:, None]
        U = np.round(U, 6) + 0.0
        for row in U:
            key = hashlib.blake2b(np.ascontiguousarray(row).tobytes(),
                                  digest_size=16).digest()
            if key in seen:
                n_dup += 1
            else:
                seen.add(key)
    assert 0 <= n_dup <= n_rows, (n_dup, n_rows)
    return n_dup


# --------------------------------------------------------------------------- #
# exact GCV from the primal eigensystem
# --------------------------------------------------------------------------- #
def select_lambda_index(gcv: np.ndarray, admissible=None) -> int:
    """Grid index of the GCV minimum; the smallest lambda wins a tie.

    With ``admissible`` (a boolean mask over the grid) the argmin runs over
    the admissible points only, still preferring the smallest lambda on a
    tie; an all-inadmissible grid falls back to the unguarded argmin.
    """
    gcv = np.asarray(gcv, dtype=np.float64).reshape(-1)
    assert gcv.size > 0 and np.isfinite(gcv).all()
    if admissible is not None:
        admissible = np.asarray(admissible, dtype=bool).reshape(-1)
        assert admissible.size == gcv.size
        keep = np.flatnonzero(admissible)
        if keep.size > 0:
            return int(keep[np.argmin(gcv[keep])])
    return int(np.argmin(gcv))


def lambda_guard_mask(n: int, d: int, rss: np.ndarray,
                      y_norm_sq: float) -> np.ndarray | None:
    """Admissible grid points, or ``None`` when the guard is off.

    Near the interpolation threshold, ``0.8 <= n/d <= 1.25`` with ``n`` the
    rows seen and ``d = M + 1``, the exact-GCV curve can bottom out on a
    round-off edge of the grid: the fit interpolates the targets, the residual
    at the smallest lambdas is float noise, and the argmin lands on whatever
    grid point that noise happens to favour.  In the band, grid points whose
    residual is below ``GUARD_RSS_REL`` of ``||Y||_F^2`` are therefore
    inadmissible; outside the band the guard is off and ``None`` is returned,
    leaving the selection untouched.
    """
    n, d = int(n), int(d)
    assert n > 1 and d > 0
    ratio = float(n) / float(d)
    lo, hi = GUARD_BAND
    if not (lo <= ratio <= hi):
        return None
    rss = np.asarray(rss, dtype=np.float64).reshape(-1)
    assert rss.size > 0 and np.isfinite(rss).all() and (rss >= 0.0).all()
    assert float(y_norm_sq) > 0.0
    return rss / float(y_norm_sq) >= GUARD_RSS_REL


def gcv_curves_primal(S: np.ndarray, B: np.ndarray, n: int, grid,
                      rank_deficient_evidence: bool = False) -> dict:
    """Exact GCV curves from the primal eigensystem (``G = U diag(S) U^T``).

    ``RSS_0`` (the least-squares residual outside the state's span) is the
    interpolating identity ``0`` when ``n <= d`` (more lift outputs than fit
    rows, the lift full row rank almost surely) and the data guard saw no
    duplicate / positive-multiple / zero row in any task; otherwise the
    residual is real and estimated from the spectrum.
    """
    S = np.asarray(S, dtype=np.float64).reshape(-1)
    B = np.asarray(B, dtype=np.float64)
    assert S.size == B.shape[0] and n > 1
    assert (S >= 0.0).all()
    n = int(n)
    d = int(S.size)
    pos = signal_directions(S, n)
    Sp, Bp = S[pos], B[pos]
    if n <= d and not bool(rank_deficient_evidence):
        curves = _curves_interpolating(Sp, Bp, n, grid)
        curves["rss0_mode"] = "zero-identity"
        curves["rss0_reason"] = "n<=d, no-dup-evidence"
        return curves
    curves = _curves_stable(Sp, Bp, n, grid)
    curves["rss0_mode"] = "spectrum"
    curves["rss0_reason"] = "n>d" if n > d else "dup-evidence"
    return curves


def _curves_interpolating(S: np.ndarray, B: np.ndarray, n: int, grid) -> dict:
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    assert S.ndim == 1 and B.ndim == 2 and B.shape[0] == S.size
    assert (S > 0.0).all() and n > 1
    assert grid.size > 0 and (grid > 0).all()
    rank = int(S.size)
    assert 0 < rank <= n
    B2 = B * B
    rss = np.empty(grid.size, dtype=np.float64)
    gap = np.empty(grid.size, dtype=np.float64)
    for i, lam in enumerate(grid):
        inv = 1.0 / (S + lam)
        scale = (lam * lam * inv * inv / S)[:, None]
        rss[i] = float(np.sum(B2 * scale))
        gap[i] = float(n - rank) + float(np.sum(lam * inv))
    assert np.isfinite(rss).all() and (rss >= 0.0).all()
    assert np.isfinite(gap).all() and (gap > 0.0).all()
    df = float(n) - gap
    gcv = float(n) * rss / gap ** 2
    assert np.isfinite(gcv).all()
    return {"rss": rss, "df": df, "gcv": gcv, "rss0": 0.0}


def _curves_stable(S: np.ndarray, B: np.ndarray, n: int, grid) -> dict:
    """Stable RSS / df / GCV from any eigensystem, residual from the spectrum."""
    grid = np.asarray(grid, dtype=np.float64).reshape(-1)
    assert S.ndim == 1 and B.ndim == 2 and B.shape[0] == S.size
    assert n > 1 and grid.size > 0 and (grid > 0).all()
    B2 = B * B
    smax = float(S.max())
    assert smax > 0.0
    pos = S > smax * 1e-10
    Sp = np.asarray(S[pos], dtype=np.float64)
    B2p = B2[pos]
    rank = int(Sp.size)
    assert rank > 0
    off = np.longdouble(n) - np.sum(
        B2p.astype(np.longdouble) / Sp.astype(np.longdouble)[:, None])
    rss0 = max(float(off), 0.0)
    rss = np.empty(grid.size, dtype=np.float64)
    gap = np.empty(grid.size, dtype=np.float64)
    for i, lam in enumerate(grid):
        inv = 1.0 / (Sp + lam)
        scale = (lam * lam * inv * inv / Sp)[:, None]
        rss[i] = rss0 + float(np.sum(B2p * scale))
        gap[i] = float(n - rank) + float(np.sum(lam * inv))
    assert np.isfinite(rss).all() and (rss >= 0.0).all()
    assert np.isfinite(gap).all() and (gap > 0.0).all()
    df = float(n) - gap
    gcv = float(n) * rss / gap ** 2
    assert np.isfinite(gcv).all()
    return {"rss": rss, "df": df, "gcv": gcv}


# --------------------------------------------------------------------------- #
# memory accounting
# --------------------------------------------------------------------------- #
def memory_accounting(*, m: int, n_classes: int, d_raw: int,
                      params_bytes: int | None = None,
                      mean: np.ndarray | None = None,
                      std: np.ndarray | None = None,
                      mib_g_branch: float | None = None) -> dict:
    """Retained-state breakdown of branch R (and deployment with branch G).

    ``mib_state_R`` = packed Gram + ``C`` + standardiser + MiniRocket
    parameters + counts, i.e. everything branch R keeps between two tasks.  The
    lift projection matrix is regenerated from its seed whenever rows are
    lifted and freed right after -- 0 MiB retained, its transient peak
    reported as ``mib_lift_weights`` (``mib_total_deployment`` is the
    hypothetical total if the matrix were held instead of regenerated).
    """
    m, n_classes, d_raw = int(m), int(n_classes), int(d_raw)
    d = m + 1
    g_bytes = gram_packed_size(d) * 4
    g_dense_bytes = d * d * 4
    c_bytes = d * n_classes * 8
    if mean is not None and std is not None:
        std_bytes = int(np.asarray(mean).nbytes) + int(np.asarray(std).nbytes)
        std_source = "measured"
    else:
        std_bytes = 2 * d_raw * 8
        std_source = "formula (2 x d_raw float64)"
    counts_bytes = n_classes * 8 + n_classes * n_classes * 8
    mini = None if params_bytes is None else mib(int(params_bytes))
    state = float(mib(g_bytes) + mib(c_bytes) + mib(std_bytes)
                  + mib(counts_bytes) + (mini or 0.0))
    return {
        "gram_storage": GRAM_STORAGE,
        "mib_G": mib(g_bytes),
        "mib_G_dense": mib(g_dense_bytes),
        "mib_C": mib(c_bytes),
        "mib_standardizer": mib(std_bytes),
        "standardizer_source": std_source,
        "mib_minirocket": mini,
        "mib_labels_counts": mib(counts_bytes),
        "mib_state_R": state,
        "mib_lift_weights": mib(d_raw * m * 4),
        "mib_G_branch": None if mib_g_branch is None else float(mib_g_branch),
        "mib_total_state": (None if mib_g_branch is None
                            else float(state + mib_g_branch)),
        "mib_total_deployment": (None if mib_g_branch is None else float(
            state + mib_g_branch + mib(d_raw * m * 4))),
        "state_mib": mib(g_bytes),
        "state_mib_dense": mib(g_dense_bytes),
        "d": d, "n_classes": n_classes, "d_raw": d_raw,
    }


# --------------------------------------------------------------------------- #
# the head
# --------------------------------------------------------------------------- #
class PrimalLiftRidge:
    """Exact-recursive ridge over a fixed ReLU lift, retained as (G, C, n).

    The lift matrix itself is never retained: it is regenerated from its seed
    (same generator, same draw) whenever rows are lifted and freed right after,
    so the retained state is the packed Gram ``G``, the cross-product ``C``
    and the counts only.
    """

    def __init__(self, in_dim: int, n_classes: int, m: int, seed: int,
                 grid=GCV_GRID, device="cpu", gram_dtype=STATE_DTYPE,
                 eigh_device: str = "cpu"):
        import torch

        assert in_dim > 0 and n_classes > 0 and m > 0
        self.in_dim = int(in_dim)
        self.n_classes = int(n_classes)
        self.m = int(m)
        self.seed = int(seed)
        self.d = self.m + 1
        self.grid = np.asarray(grid, dtype=np.float64)
        self.device = torch.device(device)
        self.gram_dtype = np.dtype(gram_dtype)
        self.eigh_device = str(eigh_device)
        self.gram_storage = GRAM_STORAGE
        self.G = np.zeros(gram_packed_size(self.d), dtype=self.gram_dtype)
        self.C = np.zeros((self.d, self.n_classes), dtype=np.float64)
        self.class_counts = np.zeros(self.n_classes, dtype=np.int64)
        self.n_samples = 0
        self.n_seen = 0
        self.rank_deficient_evidence = False
        self.dup_rows: list[int] = []
        self.lambdas: list[float] = []
        self.gcv_diags: list[dict] = []
        self.sec = {"lift": 0.0, "gram": 0.0, "solve": 0.0}

    def _lift_matrix(self):
        """``(in_dim, M)`` lift matrix, regenerated from the seed.

        Same generator and same draw as the one-shot construction of the
        resident-matrix path, so every regeneration is bit-identical; the
        caller frees the matrix after the lift.
        """
        import torch

        rng = np.random.default_rng(self.seed)
        R = rng.standard_normal((self.in_dim, self.m), dtype=np.float64)
        R /= np.sqrt(float(self.in_dim))
        return torch.from_numpy(
            np.ascontiguousarray(R, dtype=np.float32)).to(self.device)

    def lift(self, Z: np.ndarray):
        """``[relu(z R), 1]``, float32 on the device.

        ``R`` is regenerated from the seed for this lift and freed right
        after; it is not part of the retained state.
        """
        import torch

        Z = np.asarray(Z, dtype=np.float32)
        assert Z.ndim == 2 and Z.shape[1] == self.in_dim, Z.shape
        R = self._lift_matrix()
        out = torch.empty((Z.shape[0], self.d), dtype=torch.float32,
                          device=self.device)
        for i0 in range(0, Z.shape[0], LIFT_CHUNK):
            i1 = min(i0 + LIFT_CHUNK, Z.shape[0])
            Zb = torch.from_numpy(np.ascontiguousarray(Z[i0:i1])).to(self.device)
            out[i0:i1, :self.m] = torch.relu(Zb @ R)
            out[i0:i1, self.m] = 1.0
        del R
        assert out.shape == (Z.shape[0], self.d)
        assert bool(torch.isfinite(out).all())
        return out

    def add_task(self, Z: np.ndarray, labels: np.ndarray, n_seen_after: int,
                 return_rows: bool = False, chunk: int = GRAM_CHUNK):
        """Fold one task's rows into ``(G, C)``; return them only if asked.

        The task must introduce its classes (the protocol guarantees it),
        which is what makes the zero old-row block of ``C`` exact.  The
        duplicate-row data guard runs on the pre-lift rows.
        """
        import torch

        labels = np.asarray(labels, dtype=np.int64).reshape(-1)
        n_seen_after = int(n_seen_after)
        n_prev = self.n_seen
        assert labels.size > 0
        assert n_seen_after >= n_prev
        assert labels.min() >= n_prev, "a task re-used an already seen class"
        assert labels.max() < n_seen_after, (labels.max(), n_seen_after)
        assert Z.shape[0] == labels.size, (Z.shape, labels.size)
        dup = duplicate_row_count(Z)
        self.dup_rows.append(int(dup))
        if dup > 0:
            self.rank_deficient_evidence = True
        t0 = time.perf_counter()
        Phi = self.lift(Z)
        self.sec["lift"] += time.perf_counter() - t0
        n_t = int(Phi.shape[0])
        assert Phi.shape == (labels.size, self.d), Phi.shape

        Y = np.zeros((n_t, n_seen_after), dtype=np.float64)
        Y[np.arange(n_t), labels] = 1.0
        assert np.array_equal(Y.sum(axis=1), np.ones(n_t))

        t0 = time.perf_counter()
        d = self.d
        Yt = torch.from_numpy(Y).to(self.device)
        C_blk = np.empty((d, n_seen_after), dtype=np.float64)
        for i0 in range(0, d, int(chunk)):
            i1 = min(i0 + int(chunk), d)
            C_blk[i0:i1] = (Phi[:, i0:i1].double().T @ Yt).cpu().numpy()
        if n_prev > 0:
            assert not C_blk[:, :n_prev].any(), \
                "non-zero old-row block in C: targets are not 0/1 one-hot"
        self.C[:, :n_seen_after] += C_blk
        del C_blk, Yt
        for j0 in range(0, d, int(chunk)):
            j1 = min(j0 + int(chunk), d)
            if self.gram_dtype == np.float64:
                g = (Phi.T.double() @ Phi[:, j0:j1].double()).cpu().numpy()
            else:
                g = (Phi.T @ Phi[:, j0:j1]).cpu().numpy()
            gram_packed_add(self.G, g, d, j0)
            del g
        self.sec["gram"] += time.perf_counter() - t0

        self.n_samples += n_t
        self.n_seen = n_seen_after
        self.class_counts[:n_seen_after] += np.bincount(
            labels, minlength=n_seen_after)
        assert np.array_equal(self.C[-1, :n_seen_after],
                              self.class_counts[:n_seen_after].astype(
                                  np.float64))
        assert not self.C[-1, n_seen_after:].any()
        assert np.isfinite(self.C).all() and np.isfinite(self.G).all()
        if return_rows:
            return Phi
        del Phi
        return None

    def dense_gram(self, dtype=None) -> np.ndarray:
        return gram_packed_dense(self.G, self.d, dtype=dtype)

    def solve(self, grid=None):
        """Choose lambda by exact GCV over the admissible grid points.

        The near-interpolation guard (``lambda_guard_mask``) is always on: it
        rules grid points inadmissible only when ``n/d`` sits in the band.
        Returns float64 weights (d' x n_seen).
        """
        grid = self.grid if grid is None else np.asarray(grid, dtype=np.float64)
        n = int(self.n_samples)
        assert n > 1 and self.n_seen > 0
        t0 = time.perf_counter()
        G_dense = self.dense_gram(dtype=np.float64)
        try:
            S, U = eigh_primal(G_dense, device=self.eigh_device)
        finally:
            del G_dense
        S = np.clip(S, 0.0, None)
        assert float(S.max()) > 0.0, "Gram state has no positive eigenvalue"
        C = np.ascontiguousarray(self.C[:, :self.n_seen])
        B = U.T @ C
        curves = gcv_curves_primal(
            S, B, n, grid,
            rank_deficient_evidence=bool(self.rank_deficient_evidence))
        # the targets are one-hot, so ||Y||_F^2 is exactly the rows seen
        admissible = lambda_guard_mask(n, self.d, curves["rss"], float(n))
        idx = select_lambda_index(curves["gcv"], admissible=admissible)
        lam = float(grid[idx])
        pos = signal_directions(S, n)
        inv = np.zeros_like(S)
        inv[pos] = 1.0 / (S[pos] + lam)
        W = np.ascontiguousarray(U @ (B * inv[:, None]), dtype=np.float64)
        diag = {
            "lambda": lam, "lambda_idx": idx,
            "gcv_min": float(curves["gcv"][idx]),
            "lambda_guard": bool(admissible is not None),
            "guard_inadmissible": (None if admissible is None
                                   else int(np.count_nonzero(~admissible))),
            "rss": float(curves["rss"][idx]), "df": float(curves["df"][idx]),
            "rss0": (None if "rss0" not in curves else float(curves["rss0"])),
            "rss0_mode": str(curves["rss0_mode"]),
            "rss0_reason": str(curves.get("rss0_reason", "")),
            "dup_rows_in_task": int(self.dup_rows[-1]),
            "rank_deficient_evidence": bool(self.rank_deficient_evidence),
            "n": n, "n_seen": int(self.n_seen), "rank": int(pos.sum()),
            "gram_storage": GRAM_STORAGE,
            "G_solve_mib": mib(self.d * self.d * 4),
            "G_packed_mib": mib(self.G.nbytes),
        }
        self.sec["solve"] += time.perf_counter() - t0
        self.lambdas.append(lam)
        self.gcv_diags.append(diag)
        assert np.isfinite(W).all()
        return lam, W, diag

    def state_bytes(self) -> int:
        return int(self.G.nbytes + self.C.nbytes + self.class_counts.nbytes)

    def state_mib(self) -> float:
        return mib(self.state_bytes())

    def state_mib_dense(self) -> float:
        return mib(self.d * self.d * self.gram_dtype.itemsize
                   + self.C.nbytes + self.class_counts.nbytes)


# --------------------------------------------------------------------------- #
# features: F2 = [PPV, classic EMG, channel covariance, MPV]
# --------------------------------------------------------------------------- #
def _apply_standardizer_chunked(raw, mean, std, chunk: int = 4096):
    out = np.empty(tuple(raw.shape), dtype=np.float32)
    for i0 in range(0, raw.shape[0], chunk):
        i1 = min(i0 + chunk, raw.shape[0])
        out[i0:i1] = ((np.asarray(raw[i0:i1], dtype=np.float64) - mean)
                      / std).astype(np.float32)
    assert np.isfinite(out).all()
    return out


def f2_dim(n_channels: int, n_kernels: int = N_KERNELS) -> int:
    """Branch-R feature dimension before the lift: ``[PPV, EMG, cov, MPV]``.

    ``2 * n_features`` pooling columns (``n_features = 84 * (n_kernels // 84)``
    at the fixed MiniRocket column count) + ``8 C`` classic EMG columns +
    ``C (C + 1) / 2`` channel-covariance columns.
    """
    C = int(n_channels)
    n_features = 84 * (int(n_kernels) // 84)
    return int(2 * n_features + 8 * C + C * (C + 1) // 2)


def build_features(dataset: str, order_idx: int, seed: int,
                   n_kernels: int = N_KERNELS, device: str = "cpu",
                   batch: int = 64, data=None) -> dict:
    """F2 fit/test blocks + the frozen task-0 standardiser.

    ``data`` optionally overrides ``load_dataset(dataset)`` (tests only).
    """
    dataset = str(dataset)
    X_tr, y_tr, X_te, y_te = tsdata.load_dataset(dataset) if data is None else data
    sp = tsdata.task_split(dataset, order_idx, seed, y_tr=y_tr, y_te=y_te)
    rows0 = np.asarray(sp["fit_idx"][0], dtype=np.int64)
    Xn_fit = tsdata.normalize_input(X_tr, dataset)
    Xn_tst = tsdata.normalize_input(X_te, dataset)
    A_fit = ft.emg_channels(Xn_fit)
    A_tst = ft.emg_channels(Xn_tst)
    params = ft.fit_params(A_fit[rows0], n_kernels=int(n_kernels),
                           seed=int(seed))

    def _f2(Xn, A):
        pools = ft.transform_poolings(A, params, poolings=("ppv", "mpv"),
                                      device=device, batch=batch)
        classic = ft.classic_emg_features(Xn)
        cov = ft.cov_tangent_features(Xn)
        blk = np.hstack([pools["ppv"], classic, cov, pools["mpv"]])
        blk = np.ascontiguousarray(blk, dtype=np.float32)
        assert blk.shape == (Xn.shape[0], int(params.n_features) * 2
                             + classic.shape[1] + cov.shape[1])
        assert np.isfinite(blk).all()
        return blk

    blk_fit = _f2(Xn_fit, A_fit)
    blk_tst = _f2(Xn_tst, A_tst)
    mean, std = ft.fit_standardizer(blk_fit[rows0].astype(np.float64),
                                    dtype=np.float64)
    Z_fit = _apply_standardizer_chunked(blk_fit, mean, std)
    Z_tst = _apply_standardizer_chunked(blk_tst, mean, std)
    del blk_fit, blk_tst, A_fit, A_tst, Xn_fit, Xn_tst, X_tr, X_te
    assert Z_fit.shape[0] == int(y_tr.size) and Z_tst.shape[0] == int(y_te.size)
    return {"Z_fit": Z_fit, "Z_tst": Z_tst, "sp": sp, "params": params,
            "mean": mean, "std": std, "y_tr": y_tr, "y_te": y_te}


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def run(dataset: str, order: int, seed: int, m: int = LIFT_M,
        n_kernels: int = N_KERNELS, device: str = "cpu",
        erase_past_rows: bool = True, verbose: bool = False) -> dict:
    """One branch-R run: per-step test score matrices, lambdas and state MiB."""
    import torch

    t_all = time.perf_counter()
    feats = build_features(dataset, order, seed, n_kernels=n_kernels,
                           device=device)
    sp = feats["sp"]
    Z_fit, Z_tst = feats["Z_fit"], feats["Z_tst"]
    y_tr, y_te = feats["y_tr"], feats["y_te"]
    tasks = sp["tasks"]
    n_classes = int(sp["n_classes"])
    T = len(tasks)
    d_raw = int(Z_fit.shape[1])
    assert len(tasks[0]) * T == n_classes

    pos = np.asarray(sp["pos_of_class"], dtype=np.int64)
    fit_idx = [np.asarray(f, dtype=np.int64) for f in sp["fit_idx"]]
    test_idx = [np.asarray(g, dtype=np.int64) for g in sp["test_idx"]]
    labels_fit = [pos[np.asarray(y_tr)[idx]] for idx in fit_idx]
    flat_ids = [int(c) for c in sp["order"]]
    n_test = int(y_te.size)

    mem = PrimalLiftRidge(d_raw, n_classes, int(m), int(seed),
                          grid=GCV_GRID, device=device)
    test_phi = [mem.lift(Z_tst[test_idx[t]]) for t in range(T)]
    del Z_tst

    scores: list[np.ndarray | None] = [None] * T
    seen_steps: list[np.ndarray] = []
    lambdas: list[float] = []
    tau = None
    t0 = time.perf_counter()
    for t in range(T):
        rows = mem.add_task(Z_fit[fit_idx[t]], labels_fit[t],
                            int(sp["n_seen"][t]), return_rows=(t == 0))
        if erase_past_rows:
            Z_fit[fit_idx[t]] = 0.0
        lam, W, _diag = mem.solve()
        lambdas.append(float(lam))
        Wf = torch.from_numpy(np.ascontiguousarray(
            W.astype(np.float32))).to(device)
        n_seen_t = int(sp["n_seen"][t])
        S_arr = np.zeros((n_test, n_seen_t), dtype=np.float64)
        for s in range(t + 1):
            sc = (test_phi[s] @ Wf).double().cpu().numpy()
            assert sc.shape == (test_idx[s].size, n_seen_t)
            S_arr[test_idx[s], :] = sc
        order_ids = np.asarray(flat_ids[:n_seen_t], dtype=np.int64)
        perm = np.argsort(order_ids, kind="stable")
        scores[t] = np.ascontiguousarray(S_arr[:, perm])
        seen_steps.append(order_ids[perm])
        if t == 0:
            assert rows is not None
            fit0 = (rows @ Wf).double().cpu().numpy()
            tau = float(np.std(fit0))
            assert tau > 0.0 and np.isfinite(tau)
            del rows, fit0
        del Wf, S_arr
        if verbose:
            print(f"[R] {dataset} o{order} s{seed} t{t + 1}/{T}: "
                  f"lambda={lam:.4g} n={mem.n_samples} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    assert all(s is not None for s in scores)
    sec_head = time.perf_counter() - t0
    if erase_past_rows:
        assert not np.any(Z_fit[np.concatenate(fit_idx)]), \
            "pre-lift rows of a past task were not erased"
    del test_phi

    memory = memory_accounting(
        m=m, n_classes=n_classes, d_raw=d_raw,
        params_bytes=int(feats["params"].nbytes()), mean=feats["mean"],
        std=feats["std"])
    assert memory["mib_state_R"] > 0.0
    return {
        "scores": scores,
        "seen_steps": [s.tolist() for s in seen_steps],
        "tasks": [list(t) for t in tasks],
        "y_test": y_te,
        "n_classes": n_classes, "d_raw": d_raw,
        "n_fit": int(sum(f.size for f in fit_idx)),
        "n_task0_fit": int(fit_idx[0].size),
        "retained_mib": float(mem.state_mib()),
        "state_bytes": int(mem.state_bytes()),
        "lambdas": lambdas, "tau": tau,
        "gcv_diags": mem.gcv_diags,
        "rank_deficient_evidence": bool(mem.rank_deficient_evidence),
        "dup_rows": [int(v) for v in mem.dup_rows],
        "memory": memory,
        "time_head_sec": float(sec_head),
        "time_sec": float(time.perf_counter() - t_all),
    }
