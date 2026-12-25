"""Track 4B (Convertible Bonds) 9 CB-specific factors & masked cross-sectional ops."""
from __future__ import annotations

import torch

from core_platform.core_utils.causal import cs_rank, cs_zscore, ts_delay, ts_mean, ts_rank
from core_platform.core_utils.vm_core import FormulaVocab, OperatorSpec

FEATURE_NAMES_4B = (
    "NEG_DOUBLE_LOW", "NEG_PREM_RATE", "NEG_CB_PRICE", "NEG_LOG_SCALE",
    "STOCK_RET_5", "STOCK_RET_20", "CB_VS_STOCK_5", "CB_RET_10", "CB_VOL_RATIO",
)
FEATURE_CN_4B = {
    "NEG_DOUBLE_LOW": "低双低值优势(越低越好)",
    "NEG_PREM_RATE": "低转股溢价优势",
    "NEG_CB_PRICE": "低债价安全垫",
    "NEG_LOG_SCALE": "小盘转债弹性",
    "STOCK_RET_5": "正股5日动量",
    "STOCK_RET_20": "正股20日动量",
    "CB_VS_STOCK_5": "正股强于转债(补涨潜能)",
    "CB_RET_10": "转债10日动量",
    "CB_VOL_RATIO": "转债成交放量比",
}
OPERATORS_4B = (
    OperatorSpec("ADD", 2, lambda a, b: a + b, cn_template="({} + {})"),
    OperatorSpec("SUB", 2, lambda a, b: a - b, cn_template="({} - {})"),
    OperatorSpec("MUL", 2, lambda a, b: a * b, cn_template="({} × {})"),
    OperatorSpec("DIV", 2, lambda a, b: a / (b.abs() + 0.5) * b.sign(), cn_template="({} ÷ {})"),
    OperatorSpec("NEG", 1, lambda a: -a, cn_template="反向({})"),
    OperatorSpec("ABS", 1, lambda a: a.abs(), cn_template="绝对值({})"),
    OperatorSpec("TS_DELAY_5", 1, lambda a: ts_delay(a, 5), cn_template="5日前的({})"),
    OperatorSpec("TS_DELTA_5", 1, lambda a: a - ts_delay(a, 5), cn_template="({})的5日变化"),
    OperatorSpec("TS_MEAN_10", 1, lambda a: ts_mean(a, 10), cn_template="({})的10日均值"),
    OperatorSpec("TS_MEAN_20", 1, lambda a: ts_mean(a, 20), cn_template="({})的20日均值"),
    OperatorSpec("TS_RANK_20", 1, lambda a: ts_rank(a, 20), cn_template="({})的20日分位"),
    OperatorSpec("CS_RANK", 1, lambda a, tradable_mask=None: cs_rank(a, tradable_mask), uses_mask=True, cn_template="转债池排名({})"),
    OperatorSpec("CS_ZSCORE", 1, lambda a, tradable_mask=None: cs_zscore(a, tradable_mask), uses_mask=True, cn_template="转债池强弱({})"),
)
VOCAB_4B = FormulaVocab(feature_names=FEATURE_NAMES_4B, feature_cn=FEATURE_CN_4B, operators=OPERATORS_4B)


def compute_features_4b(raw_dict: dict[str, torch.Tensor], tradable_mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    cb_c = torch.clamp(raw_dict["cb_close"], min=eps)
    cb_amt = torch.clamp(raw_dict["cb_amt"], min=0.0)
    stk_c = torch.clamp(raw_dict["stk_hfq"], min=eps)
    dl = raw_dict["double_low"]
    prem = raw_dict["prem_rate"]
    scale = torch.clamp(raw_dict["rem_scale"], min=0.1)

    t_idx = torch.arange(cb_c.shape[1], device=cb_c.device)
    s_p5 = torch.where(t_idx >= 5, ts_delay(stk_c, 5), stk_c[:, :1])
    s_p20 = torch.where(t_idx >= 20, ts_delay(stk_c, 20), stk_c[:, :1])
    c_p5 = torch.where(t_idx >= 5, ts_delay(cb_c, 5), cb_c[:, :1])
    c_p10 = torch.where(t_idx >= 10, ts_delay(cb_c, 10), cb_c[:, :1])

    s_ret5 = stk_c / torch.clamp(s_p5, min=eps) - 1.0
    s_ret20 = stk_c / torch.clamp(s_p20, min=eps) - 1.0
    c_ret5 = cb_c / torch.clamp(c_p5, min=eps) - 1.0
    c_ret10 = cb_c / torch.clamp(c_p10, min=eps) - 1.0
    cb_vs_stk = s_ret5 - c_ret5  # positive = underlying moved ahead of CB!
    vol_ratio = cb_amt / (ts_mean(cb_amt, 20) + 1.0) - 1.0

    feats = [-dl, -prem, -cb_c, -torch.log(scale), s_ret5, s_ret20, cb_vs_stk, c_ret10, vol_ratio]
    normed = [cs_zscore(f, tradable_mask=tradable_mask, clamp_val=3.5) for f in feats]
    return torch.stack(normed, dim=1)
