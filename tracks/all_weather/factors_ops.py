"""Track 5B (All-Weather 5-ETF) causal factor pack & operator vocabulary."""
from __future__ import annotations

import numpy as np
import torch

from core_platform.core_utils.causal import (
    _safe_pad_left,
    cs_rank,
    cs_zscore,
    rolling_drawdown,
    rolling_mad_norm,
    rolling_slope_r2,
    ts_delay,
    ts_mean,
    ts_rank,
    ts_std,
)
from core_platform.core_utils.vm_core import FormulaVocab, OperatorSpec

FEATURE_NAMES_5B = (
    "RET_20", "RET_60", "SLOPE_R2_20", "MA_DEV_60",
    "VOL_20", "VOL_60", "DD_60", "CORR_TO_EQUITY_60", "SHARPE_60",
)
FEATURE_CN_5B = {
    "RET_20": "20日涨幅",
    "RET_60": "60日涨幅",
    "SLOPE_R2_20": "20日平滑趋势",
    "MA_DEV_60": "偏离60日均线",
    "VOL_20": "20日波动率",
    "VOL_60": "60日波动率",
    "DD_60": "60日回撤",
    "CORR_TO_EQUITY_60": "与A股60日相关性(避险度)",
    "SHARPE_60": "60日收益风险比",
}
OPERATORS_5B = (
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
    OperatorSpec("CS_RANK", 1, lambda a, tradable_mask=None: cs_rank(a, tradable_mask), uses_mask=True, cn_template="五虎将排名({})"),
    OperatorSpec("CS_ZSCORE", 1, lambda a, tradable_mask=None: cs_zscore(a, tradable_mask), uses_mask=True, cn_template="五虎将强弱({})"),
)
VOCAB_5B = FormulaVocab(feature_names=FEATURE_NAMES_5B, feature_cn=FEATURE_CN_5B, operators=OPERATORS_5B)


def compute_features_5b(raw_dict: dict[str, torch.Tensor], tradable_mask: torch.Tensor, eq_idx: int = 0) -> torch.Tensor:
    eps = 1e-6
    close = torch.clamp(raw_dict["hfq_close"], min=eps)
    t_idx = torch.arange(close.shape[1], device=close.device)
    f0 = close[:, :1]
    ret_1 = close / torch.clamp(torch.where(t_idx >= 1, ts_delay(close, 1), f0), min=eps) - 1.0
    ret_20 = close / torch.clamp(torch.where(t_idx >= 20, ts_delay(close, 20), f0), min=eps) - 1.0
    ret_60 = close / torch.clamp(torch.where(t_idx >= 60, ts_delay(close, 60), f0), min=eps) - 1.0
    slope = rolling_slope_r2(close, 20)
    ma60 = ts_mean(close, 60)
    ma_dev = (close - ma60) / torch.clamp(ma60, min=eps)
    vol20 = ts_std(ret_1, 20) * float(np.sqrt(252.0))
    vol60 = ts_std(ret_1, 60) * float(np.sqrt(252.0))
    dd60 = rolling_drawdown(close, 60)
    sharpe60 = ts_mean(ret_1, 60) / (ts_std(ret_1, 60) + 1e-4) * float(np.sqrt(252.0))

    # Strictly causal 60D correlation to CSI300
    eq_r = ret_1[eq_idx : eq_idx + 1].expand_as(ret_1)
    wa = _safe_pad_left(torch.nan_to_num(ret_1, nan=0.0), 59, 0.0).unfold(1, 60, 1)
    wb = _safe_pad_left(torch.nan_to_num(eq_r, nan=0.0), 59, 0.0).unfold(1, 60, 1)
    am = wa - wa.mean(dim=-1, keepdim=True)
    bm = wb - wb.mean(dim=-1, keepdim=True)
    corr_eq = torch.clamp((am * bm).sum(dim=-1) / torch.sqrt((am * am).sum(dim=-1) * (bm * bm).sum(dim=-1) + eps), -1.0, 1.0)

    feats = [ret_20, ret_60, slope, ma_dev, vol20, vol60, dd60, corr_eq, sharpe60]
    normed = [cs_zscore(f, tradable_mask=tradable_mask, clamp_val=3.5) for f in feats]
    out = torch.stack(normed, dim=1)
    return torch.nan_to_num(out, nan=0.0, posinf=3.5, neginf=-3.5) * tradable_mask.unsqueeze(1).to(out.dtype)
