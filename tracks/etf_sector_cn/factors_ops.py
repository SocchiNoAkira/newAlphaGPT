"""Specialist 12 CN-sector ETF factors (excess momentum + crowding!) + 14 ops for Track 1B."""
from __future__ import annotations

import torch

from core_platform.core_utils.causal import (
    cs_rank,
    cs_zscore,
    rolling_drawdown,
    rolling_mad_norm,
    rolling_slope_r2,
    rolling_zscore,
    ts_decay_linear,
    ts_delta,
    ts_mean,
    ts_rank,
    ts_std,
)
from core_platform.core_utils.vm_core import FormulaVocab, OperatorSpec

FEATURE_NAMES = (
    "EXCESS_RET_10",
    "EXCESS_RET_20",
    "EXCESS_RET_60",
    "REL_ACCEL",
    "TREND_SCORE_20",
    "TREND_SCORE_60",
    "AMT_SHARE_Z",
    "AMT_RATIO",
    "MA_DEV_20",
    "VOL_20",
    "DD_20",
    "SHARPE_20",
)

FEATURE_CN = {
    "EXCESS_RET_10": "相对沪深300的10日超额收益",
    "EXCESS_RET_20": "相对沪深300的20日超额收益",
    "EXCESS_RET_60": "相对沪深300的60日超额收益",
    "REL_ACCEL": "相对强弱加速度(10日-前10日)",
    "TREND_SCORE_20": "20日平滑爬坡分(斜率×R²)",
    "TREND_SCORE_60": "60日平滑爬坡分(斜率×R²)",
    "AMT_SHARE_Z": "板块成交占比拥挤度Z值(高防见顶)",
    "AMT_RATIO": "相对20日均额放量倍数",
    "MA_DEV_20": "偏离20日均线幅度",
    "VOL_20": "20日波动率",
    "DD_20": "近20日距高点回撤",
    "SHARPE_20": "20日风险性价比",
}

OPERATORS = (
    OperatorSpec("ADD", 2, lambda x, y: x + y, cn_template="({0} + {1})"),
    OperatorSpec("SUB", 2, lambda x, y: x - y, cn_template="({0} - {1})"),
    OperatorSpec("MUL", 2, lambda x, y: x * y, cn_template="({0} × {1})"),
    OperatorSpec("DIV", 2, lambda x, y: x / torch.where(y >= 0, torch.clamp(y, min=1e-4), torch.clamp(y, max=-1e-4)), cn_template="({0} ÷ {1})"),
    OperatorSpec("NEG", 1, lambda x: -x, cn_template="反向[{0}]"),
    OperatorSpec("ABS", 1, torch.abs, cn_template="绝对值[{0}]"),
    OperatorSpec("GATE", 3, lambda c, x, y: torch.where(c > 0, x, y), cn_template="若({0}>0)取({1})否则取({2})"),
    OperatorSpec("DELTA_5", 1, lambda x: ts_delta(x, 5), cn_template="({0})的5日变化"),
    OperatorSpec("TS_MEAN_5", 1, lambda x: ts_mean(x, 5), cn_template="({0})的5日均值"),
    OperatorSpec("TS_MEAN_10", 1, lambda x: ts_mean(x, 10), cn_template="({0})的10日均值"),
    OperatorSpec("DECAY_5", 1, lambda x: ts_decay_linear(x, 5), cn_template="({0})的5日衰减加权"),
    OperatorSpec("TS_RANK_20", 1, lambda x: ts_rank(x, 20), cn_template="({0})的20日历史分位"),
    OperatorSpec("CS_RANK", 1, lambda x, tradable_mask=None: cs_rank(x, tradable_mask), uses_mask=True, cn_template="行业内横向排名[{0}]"),
    OperatorSpec("CS_ZSCORE", 1, lambda x, tradable_mask=None: cs_zscore(x, tradable_mask), uses_mask=True, cn_template="行业内横向强弱[{0}]"),
)

VOCAB_1B = FormulaVocab(feature_names=FEATURE_NAMES, feature_cn=FEATURE_CN, operators=OPERATORS)


def _safe_log_ret(close: torch.Tensor, lag: int) -> torch.Tensor:
    prev = close.clone()
    if lag > 0:
        prev[:, lag:] = close[:, :-lag]
        prev[:, :lag] = close[:, :1]
    return torch.log(torch.clamp(close, min=1e-6) / torch.clamp(prev, min=1e-6))


def _fill_pre_ipo_first(t: torch.Tensor) -> torch.Tensor:
    out = t.clone()
    for i in range(out.shape[0]):
        row = out[i]
        fin = torch.isfinite(row) & (row > 0)
        if fin.any():
            first_idx = int(fin.nonzero(as_tuple=False)[0].item())
            fv = float(row[first_idx].item())
            if first_idx > 0:
                out[i, :first_idx] = fv
            out[i] = torch.nan_to_num(out[i], nan=fv, posinf=fv, neginf=fv)
        else:
            out[i] = 1.0
    return out


def compute_features_1b(
    raw_dict: dict[str, torch.Tensor],
    tradable_mask: torch.Tensor,
    benchmark_idx: int = 13,
    sector_count: int | None = None,
) -> torch.Tensor:
    """Compute [N, 12, T] strictly causal CN-sector features (excludes benchmark & cash ETF from crowding!)."""
    c = _fill_pre_ipo_first(raw_dict["hfq_close"])
    h = _fill_pre_ipo_first(raw_dict["hfq_high"])
    l = _fill_pre_ipo_first(raw_dict["hfq_low"])
    amt = torch.nan_to_num(raw_dict["amount"], nan=0.0, posinf=0.0, neginf=0.0)

    # Mask strictly to real sector ETFs (never let cash harbor 511880 or benchmark distort turnover share!)
    cs_mask = tradable_mask.clone().bool()
    if cs_mask.shape[0] > benchmark_idx:
        cs_mask[benchmark_idx, :] = False
    if sector_count is not None and sector_count < cs_mask.shape[0]:
        cs_mask[sector_count:, :] = False
    elif cs_mask.shape[0] > benchmark_idx + 1:
        cs_mask[benchmark_idx + 1 :, :] = False

    ret_1 = _safe_log_ret(c, 1)
    ret_10 = _safe_log_ret(c, 10)
    ret_20 = _safe_log_ret(c, 20)
    ret_60 = _safe_log_ret(c, 60)

    # Excess return relative to CSI300 benchmark
    b_ret_10 = ret_10[benchmark_idx : benchmark_idx + 1, :]
    b_ret_20 = ret_20[benchmark_idx : benchmark_idx + 1, :]
    b_ret_60 = ret_60[benchmark_idx : benchmark_idx + 1, :]
    excess_10 = ret_10 - b_ret_10
    excess_20 = ret_20 - b_ret_20
    excess_60 = ret_60 - b_ret_60
    rel_accel = excess_10 - (excess_20 - excess_10)

    # Sector crowding indicator: share of total SECTOR turnover only (excludes cash ETF!)
    m_f = cs_mask.to(amt.dtype)
    tot_amt = (amt * m_f).sum(dim=0, keepdim=True).clamp(min=1.0)
    amt_share = (amt * m_f) / tot_amt
    amt_share_z = rolling_zscore(amt_share, window=60)

    amt_ma20 = ts_mean(amt, 20)
    amt_ratio = amt / (amt_ma20 + 1.0) - 1.0

    trend_score_20 = rolling_slope_r2(c, window=20)
    trend_score_60 = rolling_slope_r2(c, window=60)
    ma20 = ts_mean(c, 20)
    ma_dev_20 = (c - ma20) / (ma20 + 1e-6)
    vol_20 = ts_std(ret_1, 20) * (252.0 ** 0.5)
    sharpe_20 = ret_20 / (vol_20 + 1e-4)
    dd_20 = rolling_drawdown(c, 20)

    feats = torch.stack([
        rolling_mad_norm(excess_10, window=120),
        rolling_mad_norm(excess_20, window=120),
        rolling_mad_norm(excess_60, window=120),
        rolling_mad_norm(rel_accel, window=120),
        rolling_mad_norm(trend_score_20, window=120),
        rolling_mad_norm(trend_score_60, window=120),
        amt_share_z,
        rolling_mad_norm(amt_ratio, window=120),
        rolling_mad_norm(ma_dev_20, window=120),
        rolling_mad_norm(vol_20, window=120),
        rolling_mad_norm(dd_20, window=120),
        rolling_mad_norm(sharpe_20, window=120),
    ], dim=1)

    feats = torch.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)
    return feats * tradable_mask.unsqueeze(1).to(feats.dtype)
