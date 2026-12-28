"""Track 4A (Bond ETF Duration Rotation) causal factor pack & vocabulary."""
from __future__ import annotations

import numpy as np
import torch

from core_platform.core_utils.causal import (
    cs_rank,
    cs_zscore,
    rolling_drawdown,
    rolling_mad_norm,
    ts_delay,
    ts_mean,
    ts_rank,
    ts_std,
)
from core_platform.core_utils.vm_core import FormulaVocab, OperatorSpec

FEATURE_NAMES_4A = (
    "RET_120", "RET_20", "RET_60", "MA_DEV_60",
    "VOL_SPIKE", "DD_20", "EQUITY_SEESAW_20", "DURATION_SPREAD_20",
)
FEATURE_CN_4A = {
    "RET_120": "债券120日宏观周期趋势",
    "RET_20": "债券20日涨幅",
    "RET_60": "债券60日趋势",
    "MA_DEV_60": "偏离60日均线",
    "VOL_SPIKE": "波动率突变预警",
    "DD_20": "近20日回撤",
    "EQUITY_SEESAW_20": "股债跷跷板信号",
    "DURATION_SPREAD_20": "长债相对现金强弱",
}
OPERATORS_4A = (
    OperatorSpec("ADD", 2, lambda a, b: a + b, cn_template="({} + {})"),
    OperatorSpec("SUB", 2, lambda a, b: a - b, cn_template="({} - {})"),
    OperatorSpec("MUL", 2, lambda a, b: a * b, cn_template="({} × {})"),
    OperatorSpec("DIV", 2, lambda a, b: a / (torch.abs(b) + 1.0), cn_template="({} ÷ (|{}|+1))"),
    OperatorSpec("NEG", 1, lambda a: -a, cn_template="反向({})"),
    OperatorSpec("ABS", 1, lambda a: a.abs(), cn_template="绝对值({})"),
    OperatorSpec("TS_DELAY_5", 1, lambda a: ts_delay(a, 5), cn_template="5日前的({})"),
    OperatorSpec("TS_MEAN_10", 1, lambda a: ts_mean(a, 10), cn_template="({})的10日均值"),
    OperatorSpec("TS_MEAN_20", 1, lambda a: ts_mean(a, 20), cn_template="({})的20日均值"),
    OperatorSpec("TS_RANK_20", 1, lambda a: ts_rank(a, 20), cn_template="({})的20日分位"),
    OperatorSpec("CS_RANK", 1, lambda a, tradable_mask=None: cs_rank(a, tradable_mask), uses_mask=True, cn_template="债池横截面排名({})"),
    OperatorSpec("CS_ZSCORE", 1, lambda a, tradable_mask=None: cs_zscore(a, tradable_mask), uses_mask=True, cn_template="债池横截面强弱({})"),
)
VOCAB_4A = FormulaVocab(feature_names=FEATURE_NAMES_4A, feature_cn=FEATURE_CN_4A, operators=OPERATORS_4A)


def compute_features_4a(
    raw_dict: dict[str, torch.Tensor],
    tradable_mask: torch.Tensor,
    long_idx: int = 1,
    cash_idx: int = 6,
) -> torch.Tensor:
    eps = 1e-6
    close = torch.clamp(raw_dict["hfq_close"], min=eps)
    eq = torch.clamp(raw_dict["eq_hfq_close"], min=eps)
    n = close.shape[0]
    first_c = close[:, :1]
    ret_1 = close / torch.clamp(ts_delay(close, 1, fill_value=1.0), min=eps) - 1.0
    ret_1[:, 0] = 0.0
    ret_120 = close / torch.clamp(torch.where(torch.arange(close.shape[1], device=close.device) >= 120, ts_delay(close, 120), first_c), min=eps) - 1.0
    ret_20 = close / torch.clamp(torch.where(torch.arange(close.shape[1], device=close.device) >= 20, ts_delay(close, 20), first_c), min=eps) - 1.0
    ret_60 = close / torch.clamp(torch.where(torch.arange(close.shape[1], device=close.device) >= 60, ts_delay(close, 60), first_c), min=eps) - 1.0
    ma60 = ts_mean(close, 60)
    ma_dev_60 = (close - ma60) / torch.clamp(ma60, min=eps)
    vol5 = ts_std(ret_1, 5)
    vol60 = ts_std(ret_1, 60)
    vol_spike = vol5 / (vol60 + 1e-4) - 1.0
    dd_20 = rolling_drawdown(close, 20)

    m_f = tradable_mask.to(vol60.dtype)
    v_mean = (vol60 * m_f).sum(dim=0, keepdim=True) / m_f.sum(dim=0, keepdim=True).clamp(min=1.0)
    dur_proxy = torch.clamp(vol60 / (v_mean + 1e-6), 0.1, 4.0)

    eq_first = eq[:1, :1]
    eq_ret_20 = eq / torch.clamp(torch.where(torch.arange(eq.shape[1], device=eq.device) >= 20, ts_delay(eq, 20), eq_first), min=eps) - 1.0
    seesaw = (-eq_ret_20).expand(n, -1) * dur_proxy
    dur_spread = (ret_20[long_idx : long_idx + 1] - ret_20[cash_idx : cash_idx + 1]).expand(n, -1) * dur_proxy

    feats = [ret_120, ret_20, ret_60, ma_dev_60, vol_spike, dd_20, seesaw, dur_spread]
    normed = [cs_zscore(f, tradable_mask=tradable_mask, clamp_val=3.5) for f in feats]
    out = torch.stack(normed, dim=1)
    return torch.nan_to_num(out, nan=0.0, posinf=3.5, neginf=-3.5) * tradable_mask.unsqueeze(1).to(out.dtype)
