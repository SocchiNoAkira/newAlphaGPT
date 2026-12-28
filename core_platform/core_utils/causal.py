"""Strictly causal rolling & masked cross-sectional operators + automated look-ahead detector.

All time-series tensors follow shape [N_assets, T_days] (float32/float64).
ZERO circular torch.roll(), ZERO full-series statistics!
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch


def _safe_pad_left(x: torch.Tensor, pad_len: int, fill_value: float = 0.0) -> torch.Tensor:
    if pad_len <= 0:
        return x
    pad = torch.full((*x.shape[:-1], pad_len), fill_value, dtype=x.dtype, device=x.device)
    return torch.cat([pad, x], dim=-1)


def ts_delay(x: torch.Tensor, d: int, fill_value: float = 0.0) -> torch.Tensor:
    if d <= 0:
        return x
    t = x.shape[-1]
    if d >= t:
        return torch.full_like(x, fill_value)
    pad = torch.full((*x.shape[:-1], d), fill_value, dtype=x.dtype, device=x.device)
    return torch.cat([pad, x[..., :-d]], dim=-1)


def ts_delta(x: torch.Tensor, d: int) -> torch.Tensor:
    return x - ts_delay(x, d, fill_value=0.0)


def ts_mean(x: torch.Tensor, window: int) -> torch.Tensor:
    """Strictly causal rolling mean using only t-window+1 .. t (supports [N, T] and [B, N, T])."""
    if window <= 1:
        return x
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    padded = _safe_pad_left(x_clean, window - 1, fill_value=0.0)
    wins = padded.unfold(-1, window, 1)
    return wins.mean(dim=-1)


def ts_std(x: torch.Tensor, window: int, eps: float = 1e-6) -> torch.Tensor:
    if window <= 1:
        return torch.zeros_like(x)
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    padded = _safe_pad_left(x_clean, window - 1, fill_value=0.0)
    wins = padded.unfold(-1, window, 1)
    return wins.std(dim=-1, unbiased=False) + eps


def ts_max(x: torch.Tensor, window: int) -> torch.Tensor:
    if window <= 1:
        return x
    x_clean = torch.nan_to_num(x, nan=-1e6, posinf=1e6, neginf=-1e6)
    padded = _safe_pad_left(x_clean, window - 1, fill_value=-1e6)
    wins = padded.unfold(-1, window, 1)
    return wins.max(dim=-1).values


def ts_decay_linear(x: torch.Tensor, window: int) -> torch.Tensor:
    """Linearly weighted moving average giving highest weight to most recent bar t."""
    if window <= 1:
        return x
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    padded = _safe_pad_left(x_clean, window - 1, fill_value=0.0)
    wins = padded.unfold(-1, window, 1)
    w = torch.arange(1, window + 1, dtype=x.dtype, device=x.device)
    w = w / w.sum()
    return (wins * w).sum(dim=-1)


def ts_rank(x: torch.Tensor, window: int) -> torch.Tensor:
    """True causal rolling percentile rank in [0, 1] of x[t] inside [t-window+1, ..., t]."""
    if window <= 1:
        return torch.full_like(x, 0.5)
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    padded = _safe_pad_left(x_clean, window - 1, fill_value=float("nan"))
    wins = padded.unfold(-1, window, 1)
    curr = wins[..., -1:]
    valid = ~torch.isnan(wins)
    valid_cnt = valid.sum(dim=-1).clamp(min=1).to(x.dtype)
    less_eq = ((wins <= curr) & valid).sum(dim=-1).to(x.dtype)
    rank = less_eq / valid_cnt
    rank = torch.where(valid.sum(dim=-1) <= 1, torch.full_like(rank, 0.5), rank)
    return rank


def rolling_mad_norm(x: torch.Tensor, window: int = 120, clamp_val: float = 5.0, eps: float = 1e-6) -> torch.Tensor:
    """Strictly causal rolling MAD normalization (replaces original AlphaGPT's look-ahead full-series norm)."""
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    padded = _safe_pad_left(x_clean, window - 1, fill_value=float("nan"))
    wins = padded.unfold(-1, window, 1)
    med = torch.nanmedian(wins, dim=-1).values
    mad = torch.nanmedian((wins - med.unsqueeze(-1)).abs(), dim=-1).values + eps
    norm = (x_clean - med) / mad
    norm = torch.nan_to_num(norm, nan=0.0, posinf=clamp_val, neginf=-clamp_val)
    return torch.clamp(norm, -clamp_val, clamp_val)


def rolling_zscore(x: torch.Tensor, window: int = 60, clamp_val: float = 5.0, eps: float = 1e-6) -> torch.Tensor:
    mean = ts_mean(x, window)
    std = ts_std(x, window, eps=eps)
    z = (torch.nan_to_num(x, nan=0.0) - mean) / std
    return torch.clamp(torch.nan_to_num(z, nan=0.0), -clamp_val, clamp_val)


def rolling_slope_r2(close: torch.Tensor, window: int = 20, eps: float = 1e-8) -> torch.Tensor:
    """Classic smooth-momentum score: OLS slope of log(price) * R^2 over past `window` days."""
    log_c = torch.log(torch.clamp(close, min=eps))
    padded = _safe_pad_left(log_c, window - 1, fill_value=0.0)
    wins = padded.unfold(-1, window, 1)
    x_idx = torch.arange(window, dtype=close.dtype, device=close.device)
    x_c = x_idx - x_idx.mean()
    xx = (x_c * x_c).sum() + eps

    y_mean = wins.mean(dim=-1, keepdim=True)
    y_c = wins - y_mean
    xy = (y_c * x_c).sum(dim=-1)
    yy = (y_c * y_c).sum(dim=-1) + eps
    slope = xy / xx
    r2 = (xy * xy) / (xx * yy)
    score = slope * r2 * float(window)  # scale to approx window-period smooth log-return
    # Zero out warmup bars where left-padding contaminates regression
    score[..., : window - 1] = 0.0
    return torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


def rolling_downside_vol(ret: torch.Tensor, window: int = 20, eps: float = 1e-6) -> torch.Tensor:
    neg_sq = torch.clamp(torch.nan_to_num(ret, nan=0.0), max=0.0) ** 2
    padded = _safe_pad_left(neg_sq, window - 1, fill_value=0.0)
    wins = padded.unfold(-1, window, 1)
    return torch.sqrt(wins.mean(dim=-1) + eps) * float(np.sqrt(252.0))


def rolling_drawdown(close: torch.Tensor, window: int = 20, eps: float = 1e-8) -> torch.Tensor:
    """Returns <= 0 drawdown relative to trailing `window`-day high (0 = at peak)."""
    peak = ts_max(close, window)
    dd = (close - peak) / (peak + eps)
    return torch.clamp(torch.nan_to_num(dd, nan=0.0), -1.0, 0.0)


def cs_rank(x: torch.Tensor, tradable_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Pure PyTorch O(N log N * T) masked cross-sectional exact average-tie percentile rank in [0, 1].

    Supports both 2D [N, T] and 3D [B, N, T]. Zero Python loops and zero CPU-GPU transfers;
    executes identically on CPU and CUDA GPU.
    """
    squeeze = (x.ndim == 2)
    if squeeze:
        m3 = None if tradable_mask is None else tradable_mask.unsqueeze(0)
        return cs_rank(x.unsqueeze(0), m3).squeeze(0)
    if x.ndim != 3:
        raise ValueError(f"cs_rank expects 2D [N, T] or 3D [B, N, T], got shape {tuple(x.shape)}")

    b, n, t = x.shape
    device = x.device
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if tradable_mask is None:
        mask = torch.ones((b, n, t), dtype=torch.bool, device=device)
    elif tradable_mask.ndim == 2:
        mask = tradable_mask.to(device=device, dtype=torch.bool).unsqueeze(0).expand(b, n, t)
    else:
        mask = tradable_mask.to(device=device, dtype=torch.bool)
    if n == 0:
        return torch.zeros_like(x_clean)
    if n == 1:
        return torch.where(mask, torch.full_like(x_clean, 0.5), torch.zeros_like(x_clean))

    # Push masked entries to +inf so they sort strictly past all valid entries.
    sentinel = torch.full_like(x_clean, float("inf"))
    x_masked = torch.where(mask, x_clean, sentinel)

    pos = torch.arange(n, dtype=x.dtype, device=device).view(1, n, 1).expand(b, n, t)

    # Forward stable sort along asset dim=1: tie group starting at p gets p, p+1, ..., p+k-1.
    _, order_fwd = torch.sort(x_masked, dim=1, stable=True)
    rank_fwd = torch.empty((b, n, t), dtype=x.dtype, device=device)
    rank_fwd.scatter_(1, order_fwd, pos)

    # Reversed-input stable sort: same tie group gets p+k-1, ..., p+1, p.
    _, order_rev = torch.sort(x_masked.flip(1), dim=1, stable=True)
    orig_idx_rev = (n - 1) - order_rev
    rank_rev = torch.empty((b, n, t), dtype=x.dtype, device=device)
    rank_rev.scatter_(1, orig_idx_rev, pos)

    avg_pos = 0.5 * (rank_fwd + rank_rev)
    cnt = mask.sum(dim=1, keepdim=True)
    denom = (cnt - 1).clamp(min=1).to(x.dtype)
    rank = avg_pos / denom
    rank = torch.where(cnt == 1, torch.full_like(rank, 0.5), rank)
    rank = torch.where(mask, rank, torch.zeros_like(rank))
    return torch.clamp(rank, 0.0, 1.0)


def cs_zscore(x: torch.Tensor, tradable_mask: torch.Tensor | None = None, clamp_val: float = 4.0, eps: float = 1e-6) -> torch.Tensor:
    """Masked cross-sectional z-score across tradable assets at each date t (supports [N, T] and [B, N, T])."""
    squeeze = (x.ndim == 2)
    if squeeze:
        m3 = None if tradable_mask is None else tradable_mask.unsqueeze(0)
        return cs_zscore(x.unsqueeze(0), m3, clamp_val=clamp_val, eps=eps).squeeze(0)
    if x.ndim != 3:
        raise ValueError(f"cs_zscore expects 2D [N, T] or 3D [B, N, T], got shape {tuple(x.shape)}")

    b, n, t = x.shape
    x_clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if tradable_mask is None:
        mask = torch.ones((b, n, t), dtype=torch.bool, device=x.device)
    elif tradable_mask.ndim == 2:
        mask = tradable_mask.to(device=x.device, dtype=torch.bool).unsqueeze(0).expand(b, n, t)
    else:
        mask = tradable_mask.to(device=x.device, dtype=torch.bool)
    m_f = mask.to(x.dtype)
    cnt = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (x_clean * m_f).sum(dim=1, keepdim=True) / cnt
    var = (((x_clean - mean) * m_f) ** 2).sum(dim=1, keepdim=True) / cnt
    std = torch.sqrt(var + eps)
    z = (x_clean - mean) / std
    z = torch.where(mask, torch.clamp(z, -clamp_val, clamp_val), torch.zeros_like(z))
    return z


def assert_no_lookahead(
    compute_fn: Callable[[dict[str, torch.Tensor], torch.Tensor], torch.Tensor],
    raw_dict: dict[str, torch.Tensor],
    tradable_mask: torch.Tensor,
    check_idx: int | None = None,
    atol: float = 1e-5,
) -> dict[str, object]:
    """Automated anti-look-ahead test: mutates future bars (> check_idx) violently and checks
    that features at t <= check_idx are 100% invariant.
    """
    t_total = next(iter(raw_dict.values())).shape[1]
    if check_idx is None:
        check_idx = min(max(300, t_total // 2), t_total - 20)

    # 1) Baseline up to full series
    base_feat = compute_fn(raw_dict, tradable_mask)

    # 2) Truncated prefix up to check_idx + 1
    trunc_raw = {k: v[:, : check_idx + 1].clone() for k, v in raw_dict.items()}
    trunc_mask = tradable_mask[:, : check_idx + 1].clone()
    trunc_feat = compute_fn(trunc_raw, trunc_mask)

    # 3) Wildly mutated future (> check_idx)
    mut_raw = {k: v.clone() for k, v in raw_dict.items()}
    gen = torch.Generator(device=tradable_mask.device).manual_seed(42)
    for k in mut_raw:
        noise = (torch.rand(mut_raw[k][:, check_idx + 1 :].shape, generator=gen, device=mut_raw[k].device) * 4.5 + 0.2)
        mut_raw[k][:, check_idx + 1 :] = mut_raw[k][:, check_idx + 1 :] * noise
    mut_feat = compute_fn(mut_raw, tradable_mask.clone())

    diff_trunc = float((base_feat[:, :, : check_idx + 1] - trunc_feat).abs().max().item())
    diff_mut = float((base_feat[:, :, : check_idx + 1] - mut_feat[:, :, : check_idx + 1]).abs().max().item())
    max_diff = max(diff_trunc, diff_mut)
    passed = max_diff <= atol
    return {
        "passed": passed,
        "check_idx": int(check_idx),
        "max_diff_trunc": round(diff_trunc, 8),
        "max_diff_mutated_future": round(diff_mut, 8),
        "atol": atol,
    }
