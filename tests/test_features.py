"""The conv1d kernel path against the reference shifted-cumsum implementation."""

import numpy as np
import torch

from ciccio import features as ft


def _reference_conv(xb: torch.Tensor, params, j: int) -> torch.Tensor:
    """MiniRocket's ``-sum_all + 3 sum_alpha`` via shifted cumulative sums."""
    dilation = int(params.dilations[j])
    B, C, L = xb.shape
    A = -xb
    G = 3.0 * xb
    padding = (ft.KERNEL_LENGTH - 1) * dilation // 2
    C_alpha = A.clone()
    C_gamma = torch.zeros((ft.KERNEL_LENGTH, B, C, L), dtype=A.dtype)
    C_gamma[4] = G
    end, start = L - padding, dilation
    for gi in range(4):
        C_alpha[:, :, L - end:] = C_alpha[:, :, L - end:] + A[:, :, :end]
        C_gamma[gi, :, :, L - end:] = G[:, :, :end]
        end += dilation
    for gi in range(5, 9):
        C_alpha[:, :, :L - start] = C_alpha[:, :, :L - start] + A[:, :, start:]
        C_gamma[gi, :, :, :L - start] = G[:, :, start:]
        start += dilation
    chp = torch.as_tensor(params.chan_pad[j])
    mask = torch.as_tensor(params.chan_mask[j], dtype=torch.float32)
    ncmax = chp.shape[1]
    a_sel = C_alpha.index_select(1, chp.reshape(-1)).view(
        B, ft.N_KERNELS, ncmax, -1)
    Cgf = C_gamma.permute(1, 0, 2, 3).reshape(B, 9 * C, -1)
    terms = []
    for gpos in range(3):
        idx = torch.as_tensor(ft.KERNEL_INDICES)[:, gpos][:, None] * C + chp
        terms.append(Cgf.index_select(1, idx.reshape(-1)).view(
            B, ft.N_KERNELS, ncmax, -1))
    T = ((a_sel + terms[0]) + terms[1]) + terms[2]
    Tm = T * mask.unsqueeze(0).unsqueeze(-1)
    out = Tm[:, :, 0, :].clone()
    for c in range(1, ncmax):
        out = out + Tm[:, :, c, :]
    return out


def test_conv1d_matches_reference_cumsum_and_pools_directly():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((16, 3, 48)).astype(np.float32)
    params = ft.fit_params(X, n_kernels=84, seed=0)
    xb = torch.from_numpy(X[:6].copy())
    blocks = ft.conv_blocks(xb, params)
    assert len(blocks) == params.n_dilations
    for j, got in enumerate(blocks):
        ref = _reference_conv(xb, params, j)
        scale = float(ref.abs().max())
        assert float((got - ref).abs().max()) <= 1e-5 * max(scale, 1.0)

    # PPV / MPV of the first dilation against a direct elementwise pooling
    # (same per-kernel padding parity as aeon: odd kernels of dilation 0 use
    # the window sliced by 4 * dilation on both sides)
    out = ft.transform_poolings(X[:6], params, ("ppv", "mpv"), batch=6)
    j = 0
    C = blocks[j]
    biases = params.bias_blocks[j]
    nf = int(params.n_features_per_dilation[j])
    padding = (ft.KERNEL_LENGTH - 1) * int(params.dilations[j]) // 2
    ppv_cols, mpv_cols = [], []
    for k in range(ft.N_KERNELS):
        col = C[:, k]
        if (k % 2) == 1:
            col = col[:, padding:col.shape[1] - padding]
        for b in biases[k]:
            pos = col > b
            ppv_cols.append(pos.float().mean(dim=-1).numpy())
            mpv_cols.append(
                (col * pos).sum(dim=-1).numpy()
                / np.maximum(pos.sum(dim=-1).numpy(), 1))
    ppv = np.stack(ppv_cols, axis=1)
    mpv = np.stack(mpv_cols, axis=1)
    assert ppv.shape == (6, ft.N_KERNELS * nf)
    np.testing.assert_allclose(out["ppv"][:, :ppv.shape[1]], ppv, rtol=1e-6,
                               atol=1e-7)
    np.testing.assert_allclose(out["mpv"][:, :mpv.shape[1]], mpv, rtol=1e-5,
                               atol=1e-6)

    # MPV0 is the bias-free mean of the positive part, per (kernel, dilation)
    block0 = ft.mpv0(X[:6], params, batch=6)
    direct = np.concatenate(
        [np.clip(b.numpy(), 0.0, None).sum(axis=-1) / b.shape[-1]
         for b in blocks], axis=1)
    np.testing.assert_allclose(block0, direct, rtol=1e-6, atol=1e-7)
