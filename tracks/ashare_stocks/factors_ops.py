"""Track 3 (A-Share Stocks) 12 hybrid price-volume + valuation factors & cross-sectional ops."""
from __future__ import annotations

import numpy as np
import torch

from core_platform.core_utils.causal import (
    _safe_pad_left,
    cs_rank,
    cs_zscore,
    ts_delay,
    ts_mean,
    ts_rank,
    ts_std,
)
from core_platform.core_utils.vm_core import FormulaVocab, OperatorSpec


def _pv_corr_10(close: torch.Tensor, amt: torch.Tensor, window: int = 10, eps: float = 1e-6) -> torch.Tensor:
    wc = _safe_pad_left(torch.nan_to_num(close.double(), nan=0.0), window - 1, 0.0).unfold(1, window, 1)
    wa = _safe_pad_left(torch.nan_to_num(amt.double(), nan=0.0), window - 1, 0.0).unfold(1, window, 1)
    cm = wc - wc.mean(dim=-1, keepdim=True)
    am = wa - wa.mean(dim=-1, keepdim=True)
    cov = (cm * am).sum(dim=-1)
    den = torch.sqrt((cm * cm).sum(dim=-1) * (am * am).sum(dim=-1) + eps)
    return torch.clamp(cov / den, -1.0, 1.0).to(close.dtype)


FEATURE_NAMES_3 = (
    "RET_1", "RET_5", "RET_20", "VOL_20", "HL_RANGE", "CLOSE_POS",
    "TURNOVER_RATIO", "PV_CORR_10", "EP", "BP", "LOG_AMT_20", "MA_DEV_20",
)
FEATURE_CN_3 = {
    "RET_1": "1日涨跌幅",
    "RET_5": "5日涨跌幅(短期反转)",
    "RET_20": "20日涨跌幅",
    "VOL_20": "20日年化波动率",
    "HL_RANGE": "日内振幅",
    "CLOSE_POS": "收盘在日内高低位置",
    "TURNOVER_RATIO": "换手率放量倍数",
    "PV_CORR_10": "10日量价相关性",
    "EP": "盈利收益率(1/PE)",
    "BP": "账面市值比(1/PB)",
    "LOG_AMT_20": "20日对数成交额(流动性)",
    "MA_DEV_20": "偏离20日均线乖离",
}
OPERATORS_3 = (
    OperatorSpec("ADD", 2, lambda a, b: a + b, cn_template="({} + {})"),
    OperatorSpec("SUB", 2, lambda a, b: a - b, cn_template="({} - {})"),
    OperatorSpec("MUL", 2, lambda a, b: a * b, cn_template="({} × {})"),
    OperatorSpec("DIV", 2, lambda a, b: a / (b.abs() + 0.5) * b.sign(), cn_template="({} ÷ {})"),
    OperatorSpec("NEG", 1, lambda a: -a, cn_template="反向({})"),
    OperatorSpec("ABS", 1, lambda a: a.abs(), cn_template="绝对值({})"),
    OperatorSpec("TS_DELAY_5", 1, lambda a: ts_delay(a, 5), cn_template="5日前的({})"),
    OperatorSpec("TS_DELTA_5", 1, lambda a: ts_delay(a, 0) - ts_delay(a, 5), cn_template="({})的5日变化"),
    OperatorSpec("TS_MEAN_10", 1, lambda a: ts_mean(a, 10), cn_template="({})的10日均值"),
    OperatorSpec("TS_MEAN_20", 1, lambda a: ts_mean(a, 20), cn_template="({})的20日均值"),
    OperatorSpec("TS_STD_20", 1, lambda a: ts_std(a, 20), cn_template="({})的20日波动"),
    OperatorSpec("TS_RANK_20", 1, lambda a: ts_rank(a, 20), cn_template="({})的20日分位"),
    OperatorSpec("CS_RANK", 1, lambda a, tradable_mask=None: cs_rank(a, tradable_mask), uses_mask=True, cn_template="全池横向排名({})"),
    OperatorSpec("CS_ZSCORE", 1, lambda a, tradable_mask=None: cs_zscore(a, tradable_mask), uses_mask=True, cn_template="全池横向强弱({})"),
)
VOCAB_3 = FormulaVocab(feature_names=FEATURE_NAMES_3, feature_cn=FEATURE_CN_3, operators=OPERATORS_3)


def compute_features_3(raw_dict: dict[str, torch.Tensor], tradable_mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    close = torch.clamp(raw_dict["hfq_close"], min=eps)
    high = torch.clamp(raw_dict["hfq_high"], min=eps)
    low = torch.clamp(raw_dict["hfq_low"], min=eps)
    amt = torch.clamp(raw_dict["amount"], min=0.0)
    turn = torch.clamp(raw_dict["turn"], min=0.0)
    pe = raw_dict["pe"]
    pb = raw_dict["pb"]

    t_idx = torch.arange(close.shape[1], device=close.device)
    first_c = close[:, :1]
    prev_1 = torch.where(t_idx >= 1, ts_delay(close, 1), first_c)
    prev_5 = torch.where(t_idx >= 5, ts_delay(close, 5), first_c)
    prev_20 = torch.where(t_idx >= 20, ts_delay(close, 20), first_c)

    ret_1 = close / torch.clamp(prev_1, min=eps) - 1.0
    ret_5 = close / torch.clamp(prev_5, min=eps) - 1.0
    ret_20 = close / torch.clamp(prev_20, min=eps) - 1.0
    vol_20 = ts_std(ret_1, 20) * float(np.sqrt(252.0))
    hl_range = (high - low) / torch.clamp(close, min=eps)
    close_pos = (close - low) / (high - low + eps)
    turn_ratio = turn / (ts_mean(turn, 20) + 0.05) - 1.0
    pv_corr = _pv_corr_10(close, amt, 10)
    ep = torch.where(pe > 0.0, 1.0 / torch.clamp(pe, min=2.0, max=300.0), torch.zeros_like(pe))
    bp = torch.where(pb > 0.0, 1.0 / torch.clamp(pb, min=0.2, max=50.0), torch.zeros_like(pb))
    log_amt_20 = torch.log(ts_mean(amt, 20) + 1.0)
    ma20 = ts_mean(close, 20)
    ma_dev_20 = (close - ma20) / torch.clamp(ma20, min=eps)

    feats = [ret_1, ret_5, ret_20, vol_20, hl_range, close_pos, turn_ratio, pv_corr, ep, bp, log_amt_20, ma_dev_20]
    normed = [cs_zscore(f, tradable_mask=tradable_mask, clamp_val=3.5) for f in feats]
    return torch.stack(normed, dim=1)
