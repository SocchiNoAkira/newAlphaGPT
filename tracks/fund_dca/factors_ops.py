"""Track 4C (Mutual Fund Smart DCA & Slow Rotation) causal factor pack."""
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

FEATURE_NAMES_4C = (
    "RET_20", "RET_60", "RET_120", "MA_DEV_60",
    "MA_DEV_250", "NAV_RANK_250", "VOL_60", "DD_120",
)
FEATURE_CN_4C = {
    "RET_20": "近1月净值涨幅",
    "RET_60": "近3月净值涨幅",
    "RET_120": "近6月净值趋势",
    "MA_DEV_60": "偏离60日均线",
    "MA_DEV_250": "偏离年线(估值温度)",
    "NAV_RANK_250": "近1年净值分位(越高越贵)",
    "VOL_60": "近60日波动率",
    "DD_120": "近半年回撤幅度",
}
OPERATORS_4C = (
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
    OperatorSpec("CS_RANK", 1, lambda a, tradable_mask=None: cs_rank(a, tradable_mask), uses_mask=True, cn_template="基金池排名({})"),
    OperatorSpec("CS_ZSCORE", 1, lambda a, tradable_mask=None: cs_zscore(a, tradable_mask), uses_mask=True, cn_template="基金池强弱({})"),
)
VOCAB_4C = FormulaVocab(feature_names=FEATURE_NAMES_4C, feature_cn=FEATURE_CN_4C, operators=OPERATORS_4C)


def compute_features_4c(raw_dict: dict[str, torch.Tensor], tradable_mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    nav = torch.clamp(raw_dict["hfq_close"], min=eps)
    t_idx = torch.arange(nav.shape[1], device=nav.device)
    f0 = nav[:, :1]
    ret_1 = nav / torch.clamp(torch.where(t_idx >= 1, ts_delay(nav, 1), f0), min=eps) - 1.0
    ret_20 = nav / torch.clamp(torch.where(t_idx >= 20, ts_delay(nav, 20), f0), min=eps) - 1.0
    ret_60 = nav / torch.clamp(torch.where(t_idx >= 60, ts_delay(nav, 60), f0), min=eps) - 1.0
    ret_120 = nav / torch.clamp(torch.where(t_idx >= 120, ts_delay(nav, 120), f0), min=eps) - 1.0
    ma60 = ts_mean(nav, 60)
    ma250 = ts_mean(nav, 250)
    ma_dev_60 = (nav - ma60) / torch.clamp(ma60, min=eps)
    ma_dev_250 = (nav - ma250) / torch.clamp(ma250, min=eps)
    nav_rank_250 = ts_rank(nav, 250) - 0.5
    vol_60 = ts_std(ret_1, 60) * float(np.sqrt(252.0))
    dd_120 = rolling_drawdown(nav, 120)

    feats = [ret_20, ret_60, ret_120, ma_dev_60, ma_dev_250, nav_rank_250, vol_60, dd_120]
    normed = [cs_zscore(f, tradable_mask=tradable_mask, clamp_val=3.5) for f in feats]
    out = torch.stack(normed, dim=1)
    return torch.nan_to_num(out, nan=0.0, posinf=3.5, neginf=-3.5) * tradable_mask.unsqueeze(1).to(out.dtype)
