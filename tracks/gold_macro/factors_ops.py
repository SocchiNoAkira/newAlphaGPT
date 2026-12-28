"""Track 2 (Gold Macro) causal factor pack & RPN operator vocabulary."""
from __future__ import annotations

import numpy as np
import torch

from core_platform.core_utils.causal import (
    _safe_pad_left,
    rolling_mad_norm,
    rolling_zscore,
    ts_delay,
    ts_delta,
    ts_mean,
    ts_rank,
    ts_std,
)
from core_platform.core_utils.vm_core import FormulaVocab, OperatorSpec


def _ts_corr_20(a: torch.Tensor, b: torch.Tensor, window: int = 20, eps: float = 1e-6) -> torch.Tensor:
    ac = torch.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    bc = torch.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
    wa = _safe_pad_left(ac, window - 1, 0.0).unfold(-1, window, 1)
    wb = _safe_pad_left(bc, window - 1, 0.0).unfold(-1, window, 1)
    am = wa - wa.mean(dim=-1, keepdim=True)
    bm = wb - wb.mean(dim=-1, keepdim=True)
    cov = (am * bm).sum(dim=-1)
    denom = torch.sqrt((am * am).sum(dim=-1) * (bm * bm).sum(dim=-1) + eps)
    return torch.clamp(cov / denom, -1.0, 1.0)


FEATURE_NAMES_2 = (
    "GOLD_RET_5",
    "GOLD_RET_20",
    "GOLD_MA_DEV_60",
    "GOLD_VOL_20",
    "DXY_CHG_10",
    "US10Y_CHG_10",
    "USDCNY_CHG_10",
    "CN_US_SPREAD",
    "GOLD_OVER_EQUITY",
    "GOLD_OVER_BOND",
    "VOL_RATIO",
)

FEATURE_CN_2 = {
    "GOLD_RET_5": "黄金5日涨幅",
    "GOLD_RET_20": "黄金20日涨幅",
    "GOLD_MA_DEV_60": "金价偏离60日均线",
    "GOLD_VOL_20": "黄金20日波动率",
    "DXY_CHG_10": "美元指数10日变化",
    "US10Y_CHG_10": "美债10Y利率10日变化",
    "USDCNY_CHG_10": "人民币汇率10日变化",
    "CN_US_SPREAD": "国内金价相对国际溢价偏离",
    "GOLD_OVER_EQUITY": "黄金相对沪深300强弱(20日)",
    "GOLD_OVER_BOND": "黄金相对10年国债强弱(20日)",
    "VOL_RATIO": "黄金成交额放量比",
}

OPERATORS_2 = (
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
    OperatorSpec("TS_CORR_20", 2, lambda a, b: _ts_corr_20(a, b, 20), cn_template="({})与({})的20日相关性"),
)

VOCAB_2 = FormulaVocab(feature_names=FEATURE_NAMES_2, feature_cn=FEATURE_CN_2, operators=OPERATORS_2)


def compute_features_2(raw_dict: dict[str, torch.Tensor], tradable_mask: torch.Tensor) -> torch.Tensor:
    """Compute strictly causal [1, 10, T] factor tensor for Track 2."""
    eps = 1e-6
    gc = torch.clamp(raw_dict["gold_hfq_close"], min=eps)
    graw = torch.clamp(raw_dict["gold_raw_close"], min=eps)
    gamt = torch.clamp(raw_dict["gold_amount"], min=0.0)
    eq = torch.clamp(raw_dict["eq_hfq_close"], min=eps)
    us_gc = torch.clamp(torch.nan_to_num(raw_dict["us_gc"], nan=1800.0), min=eps)
    us_dxy = torch.clamp(torch.nan_to_num(raw_dict["us_dxy"], nan=100.0), min=eps)
    us_tnx = torch.nan_to_num(raw_dict["us_tnx"], nan=3.0)
    us_cny = torch.clamp(torch.nan_to_num(raw_dict["us_cny"], nan=7.0), min=eps)

    ret_1 = gc / torch.clamp(ts_delay(gc, 1, fill_value=float(gc[0, 0].item())), min=eps) - 1.0
    ret_5 = gc / torch.clamp(ts_delay(gc, 5, fill_value=float(gc[0, 0].item())), min=eps) - 1.0
    ret_20 = gc / torch.clamp(ts_delay(gc, 20, fill_value=float(gc[0, 0].item())), min=eps) - 1.0
    ma60 = ts_mean(gc, 60)
    ma_dev_60 = (gc - ma60) / torch.clamp(ma60, min=eps)
    vol_20 = ts_std(ret_1, 20) * float(np.sqrt(252.0))

    dxy_chg_10 = us_dxy / torch.clamp(ts_delay(us_dxy, 10, fill_value=float(us_dxy[0, 0].item())), min=eps) - 1.0
    tnx_chg_10 = ts_delta(us_tnx, 10)
    cny_chg_10 = us_cny / torch.clamp(ts_delay(us_cny, 10, fill_value=float(us_cny[0, 0].item())), min=eps) - 1.0

    # Domestic vs lagged international implied CNY gold price spread (normalized causally via rolling z-score)
    intl_cny_per_g = us_gc * us_cny / 31.1035
    log_spread = torch.log(graw) - torch.log(torch.clamp(intl_cny_per_g, min=eps))
    cn_us_spread = rolling_zscore(log_spread, window=60)

    eq_ret_20 = eq / torch.clamp(ts_delay(eq, 20, fill_value=float(eq[0, 0].item())), min=eps) - 1.0
    gold_over_eq = ret_20 - eq_ret_20
    bd = torch.clamp(raw_dict.get("bond_hfq_close", eq), min=eps)
    bd_ret_20 = bd / torch.clamp(ts_delay(bd, 20, fill_value=float(bd[0, 0].item())), min=eps) - 1.0
    gold_over_bd = ret_20 - bd_ret_20
    vol_ratio = gamt / (ts_mean(gamt, 20) + 1.0) - 1.0

    raw_feats = [
        ret_5, ret_20, ma_dev_60, vol_20,
        dxy_chg_10, tnx_chg_10, cny_chg_10,
        cn_us_spread, gold_over_eq, gold_over_bd, vol_ratio,
    ]
    normed = [rolling_mad_norm(f, window=120, clamp_val=4.0) for f in raw_feats]
    return torch.stack(normed, dim=1)  # [1, 10, T]
