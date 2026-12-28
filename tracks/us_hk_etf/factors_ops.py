"""Track 5A (US/Overseas ETFs) causal factor pack with VIX panic & Treasury yield spread."""
from __future__ import annotations

import numpy as np
import torch

from core_platform.core_utils.causal import (
    cs_rank,
    cs_zscore,
    rolling_drawdown,
    rolling_mad_norm,
    rolling_slope_r2,
    rolling_zscore,
    ts_delay,
    ts_delta,
    ts_mean,
    ts_rank,
    ts_std,
)
from core_platform.core_utils.vm_core import FormulaVocab, OperatorSpec

FEATURE_NAMES_5A = (
    "SLOPE_R2_20", "RET_20", "RET_60", "MA_DEV_60", "VOL_20",
    "DD_20", "VIX_LEVEL", "VIX_CHG_5", "YIELD_SPREAD", "VOL_RATIO",
)
FEATURE_CN_5A = {
    "SLOPE_R2_20": "20日平滑趋势(斜率×R²)",
    "RET_20": "20日涨幅",
    "RET_60": "60日涨幅",
    "MA_DEV_60": "偏离60日均线",
    "VOL_20": "20日年化波动率",
    "DD_20": "近20日回撤",
    "VIX_LEVEL": "VIX恐慌指数相对高位",
    "VIX_CHG_5": "VIX恐慌5日变化",
    "YIELD_SPREAD": "美债期限利差(10Y-3M)",
    "VOL_RATIO": "成交额放量比",
}
OPERATORS_5A = (
    OperatorSpec("ADD", 2, lambda a, b: a + b, cn_template="({} + {})"),
    OperatorSpec("SUB", 2, lambda a, b: a - b, cn_template="({} - {})"),
    OperatorSpec("MUL", 2, lambda a, b: a * b, cn_template="({} × {})"),
    OperatorSpec("DIV", 2, lambda a, b: a / (torch.abs(b) + 1.0), cn_template="({} ÷ (|{}|+1))"),
    OperatorSpec("NEG", 1, lambda a: -a, cn_template="反向({})"),
    OperatorSpec("ABS", 1, lambda a: a.abs(), cn_template="绝对值({})"),
    OperatorSpec("TS_DELAY_5", 1, lambda a: ts_delay(a, 5), cn_template="5日前的({})"),
    OperatorSpec("TS_DELTA_5", 1, lambda a: ts_delta(a, 5), cn_template="({})的5日变化"),
    OperatorSpec("TS_MEAN_10", 1, lambda a: ts_mean(a, 10), cn_template="({})的10日均值"),
    OperatorSpec("TS_MEAN_20", 1, lambda a: ts_mean(a, 20), cn_template="({})的20日均值"),
    OperatorSpec("TS_STD_20", 1, lambda a: ts_std(a, 20), cn_template="({})的20日波动"),
    OperatorSpec("TS_RANK_20", 1, lambda a: ts_rank(a, 20), cn_template="({})的20日分位"),
    OperatorSpec("CS_RANK", 1, lambda a, tradable_mask=None: cs_rank(a, tradable_mask), uses_mask=True, cn_template="美股池排名({})"),
    OperatorSpec("CS_ZSCORE", 1, lambda a, tradable_mask=None: cs_zscore(a, tradable_mask), uses_mask=True, cn_template="美股池强弱({})"),
)
VOCAB_5A = FormulaVocab(feature_names=FEATURE_NAMES_5A, feature_cn=FEATURE_CN_5A, operators=OPERATORS_5A)


def compute_features_5a(raw_dict: dict[str, torch.Tensor], tradable_mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    close = torch.clamp(raw_dict["hfq_close"], min=eps)
    amt = torch.clamp(raw_dict["amount"], min=0.0)
    vix = raw_dict["vix"]
    tnx = raw_dict["tnx"]
    irx = raw_dict["irx"]
    n = close.shape[0]
    t_idx = torch.arange(close.shape[1], device=close.device)
    f0 = close[:, :1]

    slope = rolling_slope_r2(close, 20)
    ret_1 = close / torch.clamp(torch.where(t_idx >= 1, ts_delay(close, 1), f0), min=eps) - 1.0
    ret_20 = close / torch.clamp(torch.where(t_idx >= 20, ts_delay(close, 20), f0), min=eps) - 1.0
    ret_60 = close / torch.clamp(torch.where(t_idx >= 60, ts_delay(close, 60), f0), min=eps) - 1.0
    ma60 = ts_mean(close, 60)
    ma_dev_60 = (close - ma60) / torch.clamp(ma60, min=eps)
    vol_20 = ts_std(ret_1, 20) * float(np.sqrt(252.0))
    dd_20 = rolling_drawdown(close, 20)
    m_f = tradable_mask.to(vol_20.dtype)
    v_mean = (vol_20 * m_f).sum(dim=0, keepdim=True) / m_f.sum(dim=0, keepdim=True).clamp(min=1.0)
    risk_proxy = torch.clamp(vol_20 / (v_mean + 1e-6), 0.1, 4.0)

    vix_lvl = rolling_zscore(vix, 60).expand(n, -1) * risk_proxy
    vix_chg = ts_delta(vix, 5).expand(n, -1) * risk_proxy
    yspread = (tnx - irx).expand(n, -1) * risk_proxy
    vol_ratio = amt / (ts_mean(amt, 20) + 1.0) - 1.0

    feats = [slope, ret_20, ret_60, ma_dev_60, vol_20, dd_20, vix_lvl, vix_chg, yspread, vol_ratio]
    normed = [cs_zscore(f, tradable_mask=tradable_mask, clamp_val=3.5) for f in feats]
    out = torch.stack(normed, dim=1)
    return torch.nan_to_num(out, nan=0.0, posinf=3.5, neginf=-3.5) * tradable_mask.unsqueeze(1).to(out.dtype)
