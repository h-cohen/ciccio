"""Per-sample fusion of the two branches' class scores.

At task step ``t`` both branches return a score matrix ``(n_rows, n_seen)`` whose
columns are the class ids seen so far, in ascending order.  The fused score of
a sample is computed from that row alone (no fitted state, no test statistic):

    z      f = w z(s_G) + (1 - w) z(s_R)
    rank   f = -(rank_G + rank_R), ties broken by the row-normalised s_R

``z`` is the per-sample standardisation across the seen-class columns (mean and
SD over the row, ddof = 0); a row whose SD is below ``SD_FLOOR`` is centred but
not scaled.
"""

from __future__ import annotations

import numpy as np

FUSIONS = ("z", "rank")
W = 0.75
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
SD_FLOOR = 1e-12
RANK_SCALE = 1000.0


def zscore_rows(S: np.ndarray) -> np.ndarray:
    """Per-sample standardisation across the seen-class columns."""
    S = np.asarray(S, dtype=np.float64)
    assert S.ndim == 2 and S.shape[1] >= 2, S.shape
    assert np.isfinite(S).all()
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    sd = np.where(sd < SD_FLOOR, 1.0, sd)
    out = (S - mu) / sd
    assert out.shape == S.shape and np.isfinite(out).all()
    return out


def ranks_rows(S: np.ndarray) -> np.ndarray:
    """Competition rank per row (1 = highest score)."""
    S = np.asarray(S, dtype=np.float64)
    assert S.ndim == 2 and S.shape[1] >= 2 and np.isfinite(S).all()
    asc = np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1,
                     kind="stable").astype(np.int64)
    return (S.shape[1] - asc).astype(np.int64)


def rank_fusion(s_g: np.ndarray, s_r: np.ndarray) -> np.ndarray:
    """``-(rank_G + rank_R)``, ties broken by the row-normalised ``s_R``."""
    s_g = np.asarray(s_g, dtype=np.float64)
    s_r = np.asarray(s_r, dtype=np.float64)
    assert s_g.shape == s_r.shape and s_g.ndim == 2 and s_g.shape[1] >= 2
    assert np.isfinite(s_g).all() and np.isfinite(s_r).all()
    total = (ranks_rows(s_g) + ranks_rows(s_r)).astype(np.float64)
    lo = s_r.min(axis=1, keepdims=True)
    ptp = s_r.max(axis=1, keepdims=True) - lo
    frac = (s_r - lo) / np.where(ptp > 0.0, ptp, 1.0)
    return -total * RANK_SCALE + frac


def fuse(kind: str, s_g: np.ndarray, s_r: np.ndarray,
         w: float = W) -> np.ndarray:
    """Fused per-sample class scores (higher = better)."""
    assert kind in FUSIONS, kind
    if kind == "rank":
        out = rank_fusion(s_g, s_r)
    else:
        w = float(w)
        assert 0.0 <= w <= 1.0, w
        out = w * zscore_rows(s_g) + (1.0 - w) * zscore_rows(s_r)
    assert np.isfinite(out).all()
    return out


def predictions(kind: str, scores_g: list, scores_r: list, seen_steps: list,
                w: float = W) -> list[np.ndarray]:
    """Class-id predictions at every task step."""
    assert len(scores_g) == len(scores_r) == len(seen_steps)
    out = []
    for t, seen in enumerate(seen_steps):
        fused = fuse(kind, scores_g[t], scores_r[t], w=w)
        assert fused.shape == (fused.shape[0], len(seen))
        out.append(np.asarray(seen, dtype=np.int64)[np.argmax(fused, axis=1)])
    return out


def accuracy(score: np.ndarray, seen: np.ndarray, y: np.ndarray) -> float:
    """Accuracy of the argmax over the ``seen`` columns against labels ``y``."""
    score = np.asarray(score, dtype=np.float64)
    seen = np.asarray(seen, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    assert score.shape == (y.size, seen.size), (score.shape, y.size, seen.size)
    return float(np.mean(seen[np.argmax(score, axis=1)] == y) * 100.0)
