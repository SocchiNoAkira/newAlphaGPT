"""Specialist 12 strictly-causal ETF factors + 14 curated operators for Track 1A (etf_global_macro)."""
from __future__ import annotations

import torch

from core_platform.core_utils.causal import (
    cs_rank,
    cs_zscore,
    rolling_downside_vol,
    rolling_drawdown,
    rolling_mad_norm,
    rolling_slope_r2,
    ts_decay_linear,
    ts_delay,
    ts_delta,
    ts_mean,
    ts_rank,
    ts_std,
)
from core_platform.core_utils.vm_core import FormulaVocab, OperatorSpec

FEATURE_NAMES = (
    "RET_5",
    "RET_20",
    "RET_60",
    "TREND_SCORE_20",
    "MA_DEV_20",
    "MA_DEV_60",
    "VOL_20",
    "DOWN_VOL_20",
    "SHARPE_20",
    "DD_20",
    "AMT_RATIO",
    "CLOSE_POS",
)

FEATURE_CN = {
    "RET_5": "近5日涨幅",
    "RET_20": "近20日涨幅",
    "RET_60": "近60日涨幅",
    "TREND_SCORE_20": "20日稳步爬坡分(斜率×R²)",
    "MA_DEV_20": "偏离20日均线幅度",
    "MA_DEV_60": "偏离60日均线幅度",
    "VOL_20": "20日波动率",
    "DOWN_VOL_20": "20日下行波动率",
    "SHARPE_20": "20日风险性价比",
    "DD_20": "近20日距高点回撤",
    "AMT_RATIO": "相对20日均额放量倍数",
    "CLOSE_POS": "尾盘收盘强弱位置",
}

OPERATORS = (
    OperatorSpec("ADD", 2, lambda x, y: x + y, cn_template="({0} + {1})"),
    OperatorSpec("SUB", 2, lambda x, y: x - y, cn_template="({0} - {1})"),
    OperatorSpec("MUL", 2, lambda x, y: x * y, cn_template="({0} × {1})"),
    OperatorSpec("DIV", 2, lambda x, y: x / (torch.abs(y) + 1.0), cn_template="({0} ÷ (|{1}|+1))"),
    OperatorSpec("NEG", 1, lambda x: -x, cn_template="反向[{0}]"),
    OperatorSpec("ABS", 1, torch.abs, cn_template="绝对值[{0}]"),
    OperatorSpec("GATE", 3, lambda c, x, y: torch.where(c > 0, x, y), cn_template="若({0}>0)取({1})否则取({2})"),
    OperatorSpec("DELTA_5", 1, lambda x: ts_delta(x, 5), cn_template="({0})的5日变化"),
    OperatorSpec("TS_MEAN_10", 1, lambda x: ts_mean(x, 10), cn_template="({0})的10日均值"),
    OperatorSpec("DECAY_5", 1, lambda x: ts_decay_linear(x, 5), cn_template="({0})的5日衰减加权"),
    OperatorSpec("TS_RANK_20", 1, lambda x: ts_rank(x, 20), cn_template="({0})在过去20日分位"),
    OperatorSpec("CS_RANK", 1, lambda x, tradable_mask=None: cs_rank(x, tradable_mask), uses_mask=True, cn_template="全池横向排名[{0}]"),
    OperatorSpec("CS_ZSCORE", 1, lambda x, tradable_mask=None: cs_zscore(x, tradable_mask), uses_mask=True, cn_template="全池横向强弱[{0}]"),
)

# Add 14th op: DELAY_5 for clean lagged momentum comparisons (true t-5 value!)
OPERATORS = OPERATORS + (
    OperatorSpec("DELAY_5", 1, lambda x: ts_delay(x, 5), cn_template="5日前的({0})"),
)

VOCAB_1A = FormulaVocab(feature_names=FEATURE_NAMES, feature_cn=FEATURE_CN, operators=OPERATORS)


def _safe_log_ret(close: torch.Tensor, lag: int) -> torch.Tensor:
    prev = close.clone()
    if lag > 0:
        prev[:, lag:] = close[:, :-lag]
        prev[:, :lag] = close[:, :1]
    return torch.log(torch.clamp(close, min=1e-6) / torch.clamp(prev, min=1e-6))


def _fill_pre_ipo_with_first_valid(t: torch.Tensor) -> torch.Tensor:
    """Replace pre-IPO NaNs per row with that asset's own first valid price (never 1.0!)."""
    out = t.clone()
    n = out.shape[0]
    for i in range(n):
        row = out[i]
        fin = torch.isfinite(row) & (row > 0)
        if fin.any():
            first_idx = int(fin.nonzero(as_tuple=False)[0].item())
            first_val = float(row[first_idx].item())
            if first_idx > 0:
                out[i, :first_idx] = first_val
            out[i] = torch.nan_to_num(out[i], nan=first_val, posinf=first_val, neginf=first_val)
        else:
            out[i] = 1.0
    return out


def compute_features_1a(raw_dict: dict[str, torch.Tensor], tradable_mask: torch.Tensor) -> torch.Tensor:
    """Compute [N, 12, T] strictly causal & anonymous features (zero pre-IPO 1.0 jump!)."""
    c = _fill_pre_ipo_with_first_valid(raw_dict["hfq_close"])
    h = _fill_pre_ipo_with_first_valid(raw_dict["hfq_high"])
    l = _fill_pre_ipo_with_first_valid(raw_dict["hfq_low"])
    amt = torch.nan_to_num(raw_dict["amount"], nan=0.0, posinf=0.0, neginf=0.0)

    ret_1 = _safe_log_ret(c, 1)
    ret_5 = _safe_log_ret(c, 5)
    ret_20 = _safe_log_ret(c, 20)
    ret_60 = _safe_log_ret(c, 60)

    trend_score_20 = rolling_slope_r2(c, window=20)
    ma20 = ts_mean(c, 20)
    ma60 = ts_mean(c, 60)
    ma_dev_20 = (c - ma20) / (ma20 + 1e-6)
    ma_dev_60 = (c - ma60) / (ma60 + 1e-6)

    vol_20 = ts_std(ret_1, 20) * (252.0 ** 0.5)
    down_vol_20 = rolling_downside_vol(ret_1, 20)
    sharpe_20 = ret_20 / (vol_20 + 1e-4)
    dd_20 = rolling_drawdown(c, 20)

    amt_ma20 = ts_mean(amt, 20)
    amt_ratio = amt / (amt_ma20 + 1.0) - 1.0
    close_pos = (c - l) / (h - l + 1e-6) - 0.5

    # V2: Masked cross-sectional z-score across tradable ETFs (preserves ranking, zero look-ahead!)
    raw_feats = [
        ret_5, ret_20, ret_60, trend_score_20, ma_dev_20, ma_dev_60,
        vol_20, down_vol_20, sharpe_20, dd_20, amt_ratio, close_pos,
    ]
    feats = torch.stack(
        [cs_zscore(f, tradable_mask=tradable_mask, clamp_val=3.5) for f in raw_feats],
        dim=1,
    )

    feats = torch.nan_to_num(feats, nan=0.0, posinf=3.5, neginf=-3.5)
    mask_f = tradable_mask.unsqueeze(1).to(feats.dtype)
    return feats * mask_f


def compute_overheat_z_1a(
    raw_dict: dict[str, torch.Tensor],
    tradable_mask: torch.Tensor,
    window: int = 120,
) -> torch.Tensor:
    """Optional strictly-causal self-thermal overheat brake (outer throttle, separate from ranking features)."""
    c = _fill_pre_ipo_with_first_valid(raw_dict["hfq_close"])
    ret_20 = _safe_log_ret(c, 20)
    z = rolling_mad_norm(ret_20, window=window, clamp_val=5.0)
    return torch.nan_to_num(z, nan=0.0) * tradable_mask.to(z.dtype)
