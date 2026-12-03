"""Fixed random-kernel features: MiniRocket convolution, poolings, EMG blocks.

Everything here is training-free except the MiniRocket *parameters* (channel
combinations, dilations and quantile biases), which are fitted once on the
first task's fit rows and frozen.  The convolution itself is the exact
MiniRocket transform (84 fixed length-9 kernels with weights {-1 x 6, +2 x 3}
at the C(9, 3) alpha positions), re-implemented in torch so that the pooling
step can be chosen:

    PPV    fraction of convolution values above the fitted bias
    MPV    mean of the positive values above the fitted bias
    MPV0   bias-free mean of the positive values (threshold 0)

``PPV`` and ``MPV`` use aeon's per-(kernel, dilation, bias) column layout and
its padding parity; ``MPV0`` keeps one column per (kernel, dilation).  The
convolution is checked against the reference shifted-cumulative-sum
implementation and the poolings against a direct elementwise computation in the
test suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

N_KERNELS = 84                    # MiniRocket always uses 84 fixed kernels
MAX_DILATIONS = 32
KERNEL_LENGTH = 9
KERNEL_INDICES = np.array(list(combinations(np.arange(KERNEL_LENGTH), 3)),
                          dtype=np.int64)
POOLINGS = ("ppv", "mpv")
ENV_WINDOW = 8
N_BANDS = 4
COV_EPS = 1e-6
LOG_EPS = 1e-12


# --------------------------------------------------------------------------- #
# fitted MiniRocket parameters
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    """MiniRocket parameters plus the gather tables they imply."""

    channels_per_comb: np.ndarray
    channel_indices: np.ndarray
    dilations: np.ndarray
    n_features_per_dilation: np.ndarray
    biases: np.ndarray
    n_channels: int
    n_timepoints: int

    def __post_init__(self):
        D = int(self.dilations.size)
        ncmax = int(self.channels_per_comb.max())
        chan_pad = np.zeros((D, N_KERNELS, ncmax), dtype=np.int64)
        mask = np.zeros((D, N_KERNELS, ncmax), dtype=bool)
        pos = 0
        for j in range(D):
            for k in range(N_KERNELS):
                nc = int(self.channels_per_comb[j * N_KERNELS + k])
                chan_pad[j, k, :nc] = self.channel_indices[pos:pos + nc]
                mask[j, k, :nc] = True
                pos += nc
        assert pos == self.channel_indices.size
        self.chan_pad = chan_pad
        self.chan_mask = mask
        self.bias_blocks = []
        off = 0
        for j in range(D):
            nf = int(self.n_features_per_dilation[j])
            self.bias_blocks.append(np.ascontiguousarray(
                self.biases[off:off + N_KERNELS * nf],
                dtype=np.float32).reshape(N_KERNELS, nf))
            off += N_KERNELS * nf
        assert off == self.biases.size

    @property
    def n_dilations(self) -> int:
        return int(self.dilations.size)

    @property
    def n_features(self) -> int:
        return int(N_KERNELS * self.n_features_per_dilation.sum())

    def nbytes(self) -> int:
        total = 0
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                total += int(value.nbytes)
            elif isinstance(value, list):
                total += sum(int(np.asarray(v).nbytes) for v in value)
        return total


def fit_params(X_fit: np.ndarray, n_kernels: int = 10_000,
               max_dilations: int = MAX_DILATIONS, seed: int = 0) -> Params:
    """Fit the MiniRocket parameters on the given rows (aeon's routine)."""
    from aeon.transformations.collection.convolution_based import MiniRocket

    X = np.asarray(X_fit, dtype=np.float32)
    assert X.ndim == 3 and X.shape[0] > 0 and X.shape[2] >= KERNEL_LENGTH
    assert np.isfinite(X).all()
    tr = MiniRocket(n_kernels=int(n_kernels),
                    max_dilations_per_kernel=int(max_dilations),
                    n_jobs=1, random_state=int(seed))
    tr.fit(X)
    ncc, ci, dil, nfpd, bias = tr.parameters
    params = Params(channels_per_comb=np.asarray(ncc, dtype=np.int64),
                    channel_indices=np.asarray(ci, dtype=np.int64),
                    dilations=np.asarray(dil, dtype=np.int64),
                    n_features_per_dilation=np.asarray(nfpd, dtype=np.int64),
                    biases=np.asarray(bias, dtype=np.float32),
                    n_channels=int(X.shape[1]), n_timepoints=int(X.shape[2]))
    nk = max(int(n_kernels), N_KERNELS)
    assert params.n_features == N_KERNELS * (nk // N_KERNELS), \
        (params.n_features, nk)
    return params


# --------------------------------------------------------------------------- #
# convolution (one conv1d per dilation; same values as MiniRocket's cumsum)
# --------------------------------------------------------------------------- #
def _kernel_weights(params: Params, j: int, device) -> torch.Tensor:
    """``(84, C, 9)`` float32 kernel bank of dilation ``j`` (cached on params)."""
    dev = torch.device(device)
    cache = params.__dict__.setdefault("_kernel_weights", {})
    key = (int(j), str(dev))
    if key in cache:
        return cache[key]
    C = int(params.n_channels)
    W = np.zeros((N_KERNELS, C, KERNEL_LENGTH), dtype=np.float32)
    chp = np.asarray(params.chan_pad[int(j)], dtype=np.int64)
    ncomb = np.asarray(params.channels_per_comb[int(j) * N_KERNELS:
                                               (int(j) + 1) * N_KERNELS],
                       dtype=np.int64)
    for k in range(N_KERNELS):
        nc = int(ncomb[k])
        assert 1 <= nc <= chp.shape[1]
        chans = chp[k, :nc]
        W[k, chans, :] = -1.0
        W[k, chans[:, None], KERNEL_INDICES[k][None, :]] = 2.0
    Wt = torch.from_numpy(W).to(dev)
    assert bool(torch.isfinite(Wt).all())
    cache[key] = Wt
    return Wt


def conv_blocks(xb: torch.Tensor, params: Params, device=None) -> list:
    """One bias-free convolution block ``(B, 84, L)`` per dilation.

    Each MiniRocket kernel is ``-1`` on its channel subset and ``+2`` at three
    alpha positions, so its convolution is ``-sum_all + 3 sum_alpha`` with zero
    padding of ``4 d`` around the input; one ``conv1d`` per dilation computes
    the whole bank.  Column and dilation order match the reference
    implementation.
    """
    if device is None:
        device = xb.device
    dev = torch.device(device)
    assert xb.ndim == 3 and xb.shape[1] == params.n_channels
    assert xb.shape[2] == params.n_timepoints
    xb = xb.to(dev)
    blocks = []
    for j in range(int(params.n_dilations)):
        d = int(params.dilations[j])
        W = _kernel_weights(params, j, dev)
        pad = 4 * d
        xp = F.pad(xb, (pad, pad))
        y = F.conv1d(xp, W, dilation=d)
        assert y.shape == (xb.shape[0], N_KERNELS, xb.shape[2]), y.shape
        blocks.append(y)
    return blocks


def _pool_block(C, biases, window=None, chunk: int = 16):
    """PPV / MPV of one dilation block, aeon semantics (strict ``>``)."""
    if window is not None:
        lo, hi = int(window[0]), int(window[1])
        assert 0 <= lo < hi <= C.shape[2], (lo, hi, C.shape[2])
        Cw = C[:, :, lo:hi]
    else:
        Cw = C
    Bn, K, Lw = Cw.shape
    M = int(biases.shape[1])
    ppv = torch.empty((Bn, K, M), dtype=torch.float32, device=C.device)
    mpv = torch.empty_like(ppv)
    for m0 in range(0, M, int(chunk)):
        m1 = min(m0 + int(chunk), M)
        b = biases[:, m0:m1].unsqueeze(0).unsqueeze(-1)      # (1, K, m, 1)
        vals = Cw.unsqueeze(2)                               # (Bn, K, 1, Lw)
        pos = vals > b                                       # strict
        ppv[:, :, m0:m1] = pos.to(torch.float32).mean(dim=-1)
        s = torch.where(pos, vals, torch.zeros((), dtype=vals.dtype,
                                               device=vals.device)).sum(-1)
        cnt = pos.sum(dim=-1)
        mpv[:, :, m0:m1] = s / cnt.clamp(min=1).to(s.dtype)
        del pos, vals
    return ppv, mpv


def transform_poolings(X: np.ndarray, params: Params,
                       poolings=POOLINGS, device="cpu", batch: int = 64,
                       bias_chunk: int = 16) -> dict:
    """PPV / MPV blocks at the fitted biases, aeon column order."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and X.shape[0] > 0 and np.isfinite(X).all()
    assert X.shape[1:] == (params.n_channels, params.n_timepoints)
    for p in poolings:
        assert p in POOLINGS, p
    n, D = int(X.shape[0]), int(params.n_dilations)
    out = {p: [np.empty((n, N_KERNELS * int(params.n_features_per_dilation[j])),
                        dtype=np.float32) for j in range(D)]
           for p in ("ppv", "mpv")}
    dev = torch.device(device)
    bias_blocks = [torch.as_tensor(np.asarray(params.bias_blocks[j]),
                                   dtype=torch.float32, device=dev)
                   for j in range(D)]
    for i0 in range(0, n, int(batch)):
        i1 = min(i0 + int(batch), n)
        xb = torch.from_numpy(np.ascontiguousarray(X[i0:i1])).to(dev)
        blocks = conv_blocks(xb, params, dev)
        assert len(blocks) == D
        for j, Csum in enumerate(blocks):
            d = int(params.dilations[j])
            padding = (KERNEL_LENGTH - 1) * d // 2
            ppv_full, mpv_full = _pool_block(Csum, bias_blocks[j], None,
                                             bias_chunk)
            pad0 = j % 2
            parity = ((pad0 + np.arange(N_KERNELS)) % 2) == 1
            ppv, mpv = ppv_full, mpv_full
            if bool(parity.any()):
                ppv_sl, mpv_sl = _pool_block(
                    Csum, bias_blocks[j], (padding, Csum.shape[2] - padding),
                    bias_chunk)
                sel = torch.as_tensor(parity, device=dev).view(1, -1, 1)
                ppv = torch.where(sel, ppv_sl, ppv_full)
                mpv = torch.where(sel, mpv_sl, mpv_full)
                del ppv_sl, mpv_sl
            out["ppv"][j][i0:i1] = ppv.reshape(ppv.shape[0], -1).cpu().numpy()
            out["mpv"][j][i0:i1] = mpv.reshape(mpv.shape[0], -1).cpu().numpy()
            del ppv_full, mpv_full, ppv, mpv, Csum
        del xb, blocks
    res = {p: np.concatenate(out[p], axis=1) for p in ("ppv", "mpv")}
    for p in res:
        assert res[p].shape == (n, int(params.n_features)), (p, res[p].shape)
        assert np.isfinite(res[p]).all(), p
    return {p: res[p] for p in poolings}


def mpv0(X: np.ndarray, params: Params, device="cpu",
         batch: int = 64) -> np.ndarray:
    """Bias-free MPV0 block, ``(N, 84 * n_dilations)`` float32."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and X.shape[0] > 0 and np.isfinite(X).all()
    assert X.shape[1:] == (params.n_channels, params.n_timepoints)
    cols = int(params.n_dilations) * N_KERNELS
    out = np.empty((X.shape[0], cols), dtype=np.float32)
    dev = torch.device(device)
    for i0 in range(0, X.shape[0], int(batch)):
        i1 = min(i0 + int(batch), X.shape[0])
        xb = torch.from_numpy(np.ascontiguousarray(X[i0:i1])).to(dev)
        parts = []
        for C in conv_blocks(xb, params, dev):
            p1 = torch.clamp_min(C, 0.0).sum(dim=-1) / float(C.shape[2])
            parts.append(p1.to(torch.float32))
        out[i0:i1] = torch.cat(parts, dim=1).cpu().numpy()
        del xb, parts
    assert out.shape == (X.shape[0], cols) and np.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# channel stacks and per-sample EMG blocks (no fitted state)
# --------------------------------------------------------------------------- #
def envelope_channels(X: np.ndarray, window: int = ENV_WINDOW):
    """``|x|`` and its centred moving average over ``window`` samples."""
    from scipy.ndimage import uniform_filter1d

    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and window >= 1
    amp = np.abs(X)
    env = uniform_filter1d(amp, size=int(window), axis=2, mode="nearest")
    assert amp.shape == env.shape == X.shape
    return amp, env.astype(np.float32)


def emg_channels(X: np.ndarray, window: int = ENV_WINDOW) -> np.ndarray:
    """``[x, |x|, MA(|x|, window)]`` stacked on the channel axis."""
    X = np.asarray(X, dtype=np.float32)
    assert X.ndim == 3 and np.isfinite(X).all()
    amp, env = envelope_channels(X, window)
    A = np.concatenate([X, amp, env], axis=1)
    assert A.shape == (X.shape[0], 3 * X.shape[1], X.shape[2])
    assert np.isfinite(A).all()
    return A


def classic_emg_features(X: np.ndarray) -> np.ndarray:
    """Eight classic EMG features per channel, data free: ``(n, 8 C)``."""
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 3 and np.isfinite(X).all()
    n, C, L = X.shape
    assert n > 0 and C > 0 and L >= 2 * N_BANDS
    log_power = np.log(np.mean(X ** 2, axis=2) + LOG_EPS)
    mean_abs = np.mean(np.abs(X), axis=2)
    waveform_len = np.sum(np.abs(np.diff(X, axis=2)), axis=2)
    zcr = np.mean((X[..., 1:] * X[..., :-1]) < 0.0, axis=2)
    spec = np.fft.rfft(X, axis=2)
    power = spec.real ** 2 + spec.imag ** 2
    bands = np.array_split(np.arange(power.shape[2]), N_BANDS)
    assert len(bands) == N_BANDS and all(b.size > 0 for b in bands)
    band_log = np.stack([np.log(power[:, :, b].sum(axis=2) + LOG_EPS)
                         for b in bands], axis=2)
    feats = np.concatenate([log_power[..., None], mean_abs[..., None],
                            waveform_len[..., None], zcr[..., None],
                            band_log], axis=2)
    out = feats.reshape(n, C * (4 + N_BANDS))
    assert out.shape == (n, 8 * C) and np.isfinite(out).all()
    return out


def matrix_log_spd(C: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Symmetric matrix logarithm of SPD matrices ``(..., d, d)``."""
    C = np.asarray(C, dtype=np.float64)
    d = C.shape[-1]
    assert C.ndim >= 2 and C.shape[-1] == C.shape[-2]
    assert np.allclose(C, np.swapaxes(C, -1, -2), rtol=0.0, atol=1e-10)
    flat = C.reshape(-1, d, d)
    outs = []
    for i in range(0, flat.shape[0], chunk):
        evals, evecs = np.linalg.eigh(flat[i:i + chunk])
        assert evals.size > 0 and evals.min() > 0.0, "matrix is not SPD"
        lg = (evecs * np.log(evals)[..., None, :]) @ np.swapaxes(evecs, -1, -2)
        outs.append(0.5 * (lg + np.swapaxes(lg, -1, -2)))
    out = np.concatenate(outs, axis=0).reshape(C.shape)
    assert np.isfinite(out).all()
    return out


def cov_tangent_features(X: np.ndarray, eps: float = COV_EPS) -> np.ndarray:
    """Per-sample ``log(x x^T / L + eps I)`` upper triangle, ``(n, C(C+1)/2)``."""
    X = np.asarray(X, dtype=np.float64)
    assert X.ndim == 3 and np.isfinite(X).all()
    n, C, L = X.shape
    cov = (X @ np.swapaxes(X, 1, 2)) / float(L)
    cov += eps * np.eye(C, dtype=np.float64)[None, :, :]
    log_cov = matrix_log_spd(cov)
    iu = np.triu_indices(C)
    out = log_cov[:, iu[0], iu[1]]
    assert out.shape == (n, C * (C + 1) // 2) and np.isfinite(out).all()
    return out


# --------------------------------------------------------------------------- #
# frozen task-0 standardiser and PCA
# --------------------------------------------------------------------------- #
def fit_standardizer(P0: np.ndarray, dtype=np.float32):
    """Per-feature mean / std of the given rows (a zero std becomes 1)."""
    P0 = np.asarray(P0, dtype=np.float64)
    assert P0.ndim == 2 and P0.shape[0] > 1
    mean = P0.mean(axis=0)
    std = P0.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    assert np.isfinite(mean).all() and (std > 0).all()
    return mean.astype(dtype), std.astype(dtype)


def apply_standardizer(P: np.ndarray, mean, std) -> np.ndarray:
    P = np.asarray(P, dtype=np.float32)
    assert P.ndim == 2 and P.shape[1] == mean.size
    out = (P - mean) / std
    assert np.isfinite(out).all()
    return out


def fit_pca(Z0: np.ndarray, p: int) -> np.ndarray:
    """``(d, p_eff)`` PCA basis of already-standardised rows, via the Gram.

    ``p_eff = min(p, n - 1, d)`` largest eigenpairs; float64 on the CPU, which
    accepts the Gram sizes of the largest dataset.
    """
    Z0 = np.asarray(Z0)
    assert Z0.ndim == 2 and Z0.shape[0] > 1 and Z0.shape[1] > 0
    assert np.isfinite(Z0).all(), "PCA input has NaN/Inf entries"
    n, d = Z0.shape
    p_eff = int(min(int(p), n - 1, d))
    assert p_eff > 0, (p, n, d)
    Z = np.ascontiguousarray(Z0, dtype=np.float64)
    gram = Z @ Z.T
    assert np.isfinite(gram).all(), "Gram matrix has NaN/Inf entries"
    S, U = np.linalg.eigh(gram)
    S = S[::-1][:p_eff].clip(min=0.0)
    U = U[:, ::-1][:, :p_eff]
    V = (Z.T @ U) / np.sqrt(np.clip(S, 1e-12, None))[None, :]
    V = V.astype(np.float32)
    assert V.shape == (d, p_eff) and np.isfinite(V).all()
    return V


def project(P: np.ndarray, mean, std, V: np.ndarray, device="cpu",
            chunk: int = 4096) -> np.ndarray:
    """Standardise then project with a frozen basis."""
    Z = apply_standardizer(P, mean, std)
    dev = torch.device(device)
    Vt = torch.from_numpy(np.ascontiguousarray(V)).to(dev)
    out = np.empty((Z.shape[0], V.shape[1]), dtype=np.float32)
    for i in range(0, Z.shape[0], int(chunk)):
        j = min(i + int(chunk), Z.shape[0])
        out[i:j] = (torch.from_numpy(np.ascontiguousarray(Z[i:j])).to(dev)
                    @ Vt).cpu().numpy()
    assert np.isfinite(out).all()
    return out
