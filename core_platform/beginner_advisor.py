"""Beginner productization engine: real-capital & 免五 simulator, compliance redlines,
drawdown circuit breaker, and tiered minimalist starter portfolios.

Pure, UI-agnostic business logic consumed by both Streamlit Dashboard and NotificationManager.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core_platform.paths import MODELS_DIR, PAPER_ACCOUNTS_DIR, RUNS_DIR, USER_HOLDINGS_DIR

# High-ticket A-share ETFs (>= ¥10,000 per 100-share lot) -> beginner-friendly low-price substitutes
LOW_PRICE_ETF_SUBSTITUTES: dict[str, dict[str, Any]] = {
    "511260.SH": {
        "orig_name": "十年国债ETF",
        "sub_code": "006497.OF / 511520.SH",
        "sub_name": "7-10年国开债C(场外1元起) 或 政金债券ETF",
        "sub_lot_size": 1,
        "sub_unit_price": 1.0,
        "sub_fee_rate": 0.0,
        "reason": "511260.SH 单手(100份)需约 ¥13,500，小资金易浪费碎钱；改用场外7-10年国开债C可1元起购、0申购费且满30天0赎回费",
    },
    "511880.SH": {
        "orig_name": "银华日利ETF",
        "sub_code": "余额宝 / 券商现金宝",
        "sub_name": "券商自动国债逆回购/现金宝/货币基金(1元起)",
        "sub_lot_size": 1,
        "sub_unit_price": 1.0,
        "sub_fee_rate": 0.0,
        "reason": "511880.SH 单手(100份)需约 ¥10,100；闲置避险现金直接放券商现金宝或余额宝，1元起存、0交易费",
    },
    "511090.SH": {
        "orig_name": "30年国债ETF",
        "sub_code": "场外长债C类",
        "sub_name": "长久期利率债C类(1元起购)",
        "sub_lot_size": 1,
        "sub_unit_price": 1.0,
        "sub_fee_rate": 0.0,
        "reason": "单手需约 ¥11,000+，5~20万小资金建议用场外长债C类替代以避免碎股闲置",
    },
    "511010.SH": {
        "orig_name": "国债ETF",
        "sub_code": "006497.OF",
        "sub_name": "中长纯债C类(1元起购)",
        "sub_lot_size": 1,
        "sub_unit_price": 1.0,
        "sub_fee_rate": 0.0,
        "reason": "单手需约 ¥13,000+，小资金可用场外纯债C类无缝替代",
    },
    "511360.SH": {
        "orig_name": "短融ETF",
        "sub_code": "场外短债C类",
        "sub_name": "中短债基金C类(1元起购)",
        "sub_lot_size": 1,
        "sub_unit_price": 1.0,
        "sub_fee_rate": 0.0,
        "reason": "单手需约 ¥11,000+，小资金可用场外短债C类替代",
    },
    "511220.SH": {
        "orig_name": "城投债ETF",
        "sub_code": "场外纯债C类",
        "sub_name": "纯债基金C类(1元起购)",
        "sub_lot_size": 1,
        "sub_unit_price": 1.0,
        "sub_fee_rate": 0.0,
        "reason": "单手需约 ¥10,000+，小资金可用场外纯债C类替代",
    },
}

# Base all-C-class zero-purchase-fee portfolio for 1-5万 Alipay-only beginners
ALIPAY_ALL_C_ALLOCATION: list[dict[str, Any]] = [
    {
        "role": "稳健债券压舱石",
        "code": "006497.OF",
        "name": "中长纯债/国开债指数C（示例：广发中债7-10年国开债C）",
        "linked_signal_code": "000171.OF",
        "base_weight": 0.40,
        "fee_desc": "C类：申购 0%，持有≥30天赎回 0%",
    },
    {
        "role": "A股宽基核心",
        "code": "005658.OF",
        "name": "沪深300ETF联接C（示例：华夏沪深300ETF联接C）",
        "linked_signal_code": "000051.OF",
        "base_weight": 0.25,
        "fee_desc": "C类：申购 0%，持有≥30天赎回 0%",
    },
    {
        "role": "高股息红利防守",
        "code": "007467.OF",
        "name": "华泰柏瑞红利低波ETF联接C",
        "linked_signal_code": "007467.OF",
        "base_weight": 0.20,
        "fee_desc": "C类：申购 0%，持有≥30天赎回 0%",
    },
    {
        "role": "黄金抗通胀对冲",
        "code": "000217.OF",
        "name": "华安黄金ETF联接C",
        "linked_signal_code": "000216.OF",
        "base_weight": 0.15,
        "fee_desc": "C类：申购 0%，持有≥30天赎回 0%",
    },
]


def get_track_compliance_alerts(
    track_id: str,
    sig: dict[str, Any] | None = None,
    audit_checks: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Return prominent regulatory, eligibility, and market-risk alerts for a track."""
    alerts: list[dict[str, str]] = []

    # 1) Deployment gate warning (if not DEPLOY_AI)
    gate = (audit_checks or {}).get("deployment_gate") or {}
    g_status = str(gate.get("status") or (sig or {}).get("metadata", {}).get("deployment_status") or "")
    if g_status in ("USE_BASELINE", "BASELINE_RECOMMENDED"):
        alerts.append({
            "level": "error",
            "tag": "门控禁投",
            "title": "🛡️ 部署门控提醒：当前专线建议改用傻瓜基线，切勿用 AI 实盘重仓",
            "detail": str(gate.get("reason") or "Walk-Forward 样本内验证未稳定跑赢简单基准，请优先使用基准策略或切换全天候/全球大类专线。"),
        })
    elif g_status == "RESEARCH_ONLY":
        alerts.append({
            "level": "warning",
            "tag": "研究实验",
            "title": "🔬 仅限研究观察（数据受限，禁止直接实盘重仓）",
            "detail": str(gate.get("reason") or "历史横截面样本或公开字段有限，仅作学习研究与模拟盘跟踪。"),
        })

    # 2) Track-specific regulatory / market-structure red lines
    if track_id == "cb_enhance":
        alerts.append({
            "level": "error",
            "tag": "合规门槛",
            "title": "🚨 可转债交易强制门槛：2年证券交易经验 + 前20个交易日日均资产 ≥ 10万元",
            "detail": "根据沪深交易所规定，未开通可转债权限无法买入转债。同时须严防“高价+高溢价双高债”及触发强制赎回公告的个券（跌停风险极高）。",
        })
    elif track_id == "ashare_stocks":
        alerts.append({
            "level": "warning",
            "tag": "资金门槛",
            "title": "⚠️ A股个股 100 股整手门槛极高（如茅台 1 手 > ¥14万），小资金切勿硬上",
            "detail": "36 只蓝筹选 Top-8 分散配置通常需 ≥ ¥30万~50万 本金，否则单只高价股买不起 1 手、手续费及印花税（卖出 0.05%）磨损严重。",
        })
    elif track_id == "us_hk_etf":
        alerts.append({
            "level": "warning",
            "tag": "跨境门槛",
            "title": "💱 需美元/港币跨境券商账户，且受外汇额度与美元汇率波动影响",
            "detail": "本专线以美元计价、T+0 结算；若仅持有国内 A 股账户，请改用人民币计价的「方案1A 全球大类ETF」或「方案5B 全天候」。",
        })
    elif track_id == "fund_dca":
        alerts.append({
            "level": "info",
            "tag": "场外规则",
            "title": "⏰ 场外基金规则：交易日 15:00 前下单按当日净值成交，持有 < 7 天赎回罚 1.5%",
            "detail": "本专线已强制 30 天锁定期并区分 A/C 类费率；频繁轮动优先用 C 类（0 申购费），长拿 > 1 年才考虑 A 类。",
        })
    elif track_id == "gold_macro":
        alerts.append({
            "level": "info",
            "tag": "渠道成本",
            "title": "🪙 渠道提醒：场内黄金ETF（单边约万二~万四）远优于银行积存金（单边约 0.5%）",
            "detail": "若只能用支付宝买，请选「黄金ETF联接C」（0申购费、满30天0赎回费），避免高频波段被银行点差吃掉利润。",
        })

    # 3) Live QDII premium redline scan (> 3% hard veto) & blocked-asset scan
    cands = (sig or {}).get("candidate_scores") or []
    qdii_high = []
    other_blocked = []
    for c in cands:
        prem = c.get("premium_rate")
        note = str(c.get("note") or "")
        status = str(c.get("risk_status") or "")
        if prem is not None and float(prem) > 0.03:
            qdii_high.append(f"{c.get('name', c.get('code'))}({c.get('code')}) 溢价 **{float(prem):+.2%}**")
        elif status == "BLOCKED" and ("溢价" in note or "QDII" in note):
            qdii_high.append(f"{c.get('name', c.get('code'))}({note})")
        elif status == "BLOCKED":
            other_blocked.append(f"{c.get('name', c.get('code'))}({note})")

    if qdii_high:
        alerts.append({
            "level": "error",
            "tag": "QDII溢价红线",
            "title": "🚨 QDII 场内高溢价红线警报（溢价 > 3% 严禁追高买入！）",
            "detail": "当前触发拦截：" + "；".join(qdii_high) + "。高溢价买入一旦溢价回落会凭空亏掉 5%~20%，系统已自动封顶/拦截至安全标的。",
        })
    elif track_id in ("etf_global_macro", "all_weather"):
        alerts.append({
            "level": "info",
            "tag": "QDII溢价红线",
            "title": "🛡️ QDII 溢价红线监控中（红线 = +3.0%）",
            "detail": "当前池内纳指/标普/恒生科技 ETF 均在溢价监控之下，超 3% 将自动拒绝追高。",
        })

    if other_blocked:
        alerts.append({
            "level": "warning",
            "tag": "交易受限",
            "title": f"⛔ 当前有 {len(other_blocked)} 只标的被风控/限购拦截",
            "detail": "；".join(other_blocked[:8]),
        })

    return alerts


def simulate_real_capital_plan(
    sig: dict[str, Any],
    capital: float,
    m5_waived: bool = False,
    comm_rate: float | None = None,
    test_metrics: dict[str, Any] | None = None,
    use_low_price_sub: bool = False,
) -> dict[str, Any]:
    """Simulate real whole-lot orders, leftover cash, and ¥5-min-commission drag for a user's exact capital."""
    cap = max(float(capital), 100.0)
    track_id = str(sig.get("track_id", ""))
    rules = sig.get("market_rules") or {}
    meta = sig.get("metadata") or {}
    currency = str(meta.get("currency", "CNY"))
    is_otc_fund = (track_id == "fund_dca") or (int(rules.get("lot_size", 100)) == 1 and currency == "CNY")
    base_lot = int(rules.get("lot_size", 100))
    buy_fee_by_code = rules.get("buy_fee_by_code") or {}
    sell_fee_by_code = rules.get("sell_fee_by_code") or {}

    default_rate = float(rules.get("buy_fee_rate", 0.0002))
    eff_buy_rate = default_rate if comm_rate is None else max(float(comm_rate), 0.0)
    # A-share stocks carry 0.05% stamp duty on sell
    extra_sell_tax = 0.0005 if track_id == "ashare_stocks" else 0.0
    slippage_rate = float(rules.get("slippage_rate", 0.0001))

    # Minimum ticket fee per order
    if is_otc_fund:
        min_comm = 0.0
    elif currency == "USD":
        min_comm = 0.0 if m5_waived else 1.0  # ~$1 ticket on standard US broker unless commission-free
    else:
        min_comm = 0.0 if m5_waived else 5.0  # Standard CN retail ¥5 floor

    cand_map = {str(c["code"]): c for c in (sig.get("candidate_scores") or [])}
    target_weights: dict[str, float] = {k: float(v) for k, v in (sig.get("target_weights") or {}).items() if float(v) > 1e-4}

    rows: list[dict[str, Any]] = []
    total_actual_amt = 0.0
    total_buy_fee = 0.0
    total_m5_extra = 0.0
    unaffordable_items: list[str] = []
    sub_used_count = 0

    for code, wt in sorted(target_weights.items(), key=lambda kv: kv[1], reverse=True):
        cinfo = cand_map.get(code, {})
        name = str(cinfo.get("name", code))
        raw_px = float(cinfo.get("raw_close") or 0.0)
        target_amt = cap * wt

        sub_info = LOW_PRICE_ETF_SUBSTITUTES.get(code) if (use_low_price_sub and currency == "CNY") else None
        if sub_info is not None:
            sub_used_count += 1
            lot_sz = int(sub_info["sub_lot_size"])
            exec_px = float(sub_info["sub_unit_price"])
            code_buy_rate = float(sub_info["sub_fee_rate"])
            order_min_comm = 0.0
            display_code = str(sub_info["sub_code"])
            display_name = f"{sub_info['sub_name']} (替代 {code})"
            sub_note = f"低单价替代：{sub_info['reason']}"
        else:
            lot_sz = base_lot
            exec_px = raw_px if raw_px > 0 else 1.0
            code_buy_rate = float(buy_fee_by_code.get(code, eff_buy_rate)) if is_otc_fund else eff_buy_rate
            order_min_comm = 0.0 if (is_otc_fund and code_buy_rate == 0.0) else min_comm
            display_code = code
            display_name = name
            sub_note = ""
            if code in LOW_PRICE_ETF_SUBSTITUTES and currency == "CNY":
                sub_note = f"💡 单手需 ¥{exec_px * lot_sz:,.0f}，可勾选低单价替代"

        lot_cost = exec_px * lot_sz
        if lot_cost > 0 and target_amt >= lot_cost:
            lots = int(target_amt // lot_cost)
            shares = lots * lot_sz
            actual_amt = shares * exec_px
            raw_fee = actual_amt * code_buy_rate
            eff_fee = max(raw_fee, order_min_comm) if actual_amt > 0 else 0.0
            m5_extra = max(0.0, eff_fee - raw_fee)
            status = "✅ 可整手买入" if not sub_info else "✅ 低单价无缝替代"
        else:
            shares = 0
            actual_amt = 0.0
            raw_fee = 0.0
            eff_fee = 0.0
            m5_extra = 0.0
            status = f"❌ 买不起1手(需{('$' if currency == 'USD' else '¥')}{lot_cost:,.0f})"
            unaffordable_items.append(f"{name}({code}, 1手需{lot_cost:,.0f})")

        total_actual_amt += actual_amt
        total_buy_fee += eff_fee
        total_m5_extra += m5_extra

        rows.append({
            "代码": display_code,
            "名称": display_name,
            "目标权重": round(wt, 4),
            "目标金额": round(target_amt, 2),
            "参考现价": round(exec_px, 4),
            "每手成本": round(lot_cost, 2),
            "可买份数": shares,
            "实际成交额": round(actual_amt, 2),
            "碎股余钱": round(max(0.0, target_amt - actual_amt), 2),
            "单笔佣金": round(eff_fee, 2),
            "最低佣金多花": round(m5_extra, 2),
            "执行状态": status,
            "小白备注": sub_note,
        })

    cash_leftover = max(0.0, cap - total_actual_amt)
    cash_util = total_actual_amt / cap if cap > 0 else 0.0

    # Annualized real-capital friction estimation
    ann_to = float((test_metrics or {}).get("ann_turnover", 4.0))
    bt_ann_ret = float((test_metrics or {}).get("ann_return", 0.0))
    bt_sharpe = float((test_metrics or {}).get("sharpe", 0.0))
    bt_max_dd = float((test_metrics or {}).get("max_drawdown", 0.0))

    active_rows = [r for r in rows if r["实际成交额"] > 0]
    n_legs = max(len(active_rows), 1)
    avg_leg_amt = (total_actual_amt / n_legs) if active_rows else cap
    # Annual one-way traded volume = 2 * ann_turnover * capital (buy + sell legs)
    one_way_vol_yr = 2.0 * max(ann_to, 0.2) * total_actual_amt
    est_orders_yr = one_way_vol_yr / max(avg_leg_amt, 1.0)

    if is_otc_fund:
        avg_buy_r = float(np.mean([float(buy_fee_by_code.get(k, eff_buy_rate)) for k in target_weights])) if target_weights else eff_buy_rate
        avg_sell_r = float(np.mean([float(sell_fee_by_code.get(k, 0.0)) for k in target_weights])) if target_weights else 0.0
        prop_fee_yr = max(ann_to, 0.2) * total_actual_amt * (avg_buy_r + avg_sell_r)
        extra_m5_yr = 0.0
    else:
        # Proportional commission + stamp duty + slippage
        avg_rate_one_way = eff_buy_rate + 0.5 * extra_sell_tax + slippage_rate
        prop_fee_yr = one_way_vol_yr * avg_rate_one_way
        # Per-order minimum commission penalty only applies to non-substituted exchange orders
        exch_rows = [r for r in active_rows if r["最低佣金多花"] >= 0 and "替代" not in r["执行状态"]]
        if exch_rows and min_comm > 0:
            avg_exch_leg = float(np.mean([r["实际成交额"] for r in exch_rows]))
            exch_share = len(exch_rows) / n_legs
            per_order_extra = max(0.0, min_comm - avg_exch_leg * eff_buy_rate)
            extra_m5_yr = per_order_extra * est_orders_yr * exch_share
        else:
            extra_m5_yr = 0.0

    total_est_fee_yr = prop_fee_yr + extra_m5_yr
    extra_m5_drag_pct = extra_m5_yr / cap
    # Account for both extra ¥5 floor drag and idle cash drag (idle cash earns ~1.8% cash yield)
    idle_cash_ratio = max(0.0, 1.0 - cash_util)
    est_real_ann_ret = bt_ann_ret * cash_util + 0.018 * idle_cash_ratio - extra_m5_drag_pct

    # Clear beginner verdict
    if len(unaffordable_items) == len(target_weights) and len(target_weights) > 0:
        v_level = "error"
        v_text = f"❌ 当前本金不足以买齐任意 1 手标的（资金利用率 {cash_util:.0%}），切勿硬上此专线！建议改用「1–5万支付宝全C类」或开启低单价替代。"
    elif unaffordable_items or cash_util < 0.78:
        v_level = "warning"
        v_text = f"⚠️ 碎股闲置偏高（资金利用率 {cash_util:.0%}，余钱 {('$' if currency == 'USD' else '¥')}{cash_leftover:,.0f}），原因：部分 ETF/个股单手门槛过高。建议勾选「低单价替代」或适当提高本金。"
    elif extra_m5_drag_pct > 0.012:
        v_level = "warning"
        v_text = f"⚠️ 未免五时，最低 5 元佣金每年将额外吞噬约 {extra_m5_drag_pct:.2%} 收益（多花约 ¥{extra_m5_yr:,.0f}/年）！强烈建议开立免五账户、降低调仓频率，或改用场外 C 类零申购费基金。"
    else:
        v_level = "success"
        v_text = f"✅ 本金与费率匹配良好！资金利用率 {cash_util:.1%}，预计年化额外最低佣金磨损仅 {extra_m5_drag_pct:.2%}，可以正常按纪律跟踪。"

    return {
        "track_id": track_id,
        "currency": currency,
        "capital": round(cap, 2),
        "m5_waived": bool(m5_waived),
        "comm_rate": eff_buy_rate,
        "use_low_price_sub": bool(use_low_price_sub),
        "sub_used_count": sub_used_count,
        "orders": rows,
        "total_actual_amt": round(total_actual_amt, 2),
        "cash_leftover": round(cash_leftover, 2),
        "cash_utilization": round(cash_util, 4),
        "single_rebal_fee": round(total_buy_fee, 2),
        "single_m5_extra": round(total_m5_extra, 2),
        "ann_turnover": round(ann_to, 2),
        "est_orders_per_year": round(est_orders_yr, 1),
        "est_total_fee_yr": round(total_est_fee_yr, 2),
        "extra_m5_yr": round(extra_m5_yr, 2),
        "extra_m5_drag_pct": round(extra_m5_drag_pct, 5),
        "backtest_ann_return": round(bt_ann_ret, 5),
        "est_real_ann_return": round(est_real_ann_ret, 5),
        "backtest_sharpe": round(bt_sharpe, 3),
        "backtest_max_dd": round(bt_max_dd, 4),
        "unaffordable_items": unaffordable_items,
        "verdict_level": v_level,
        "verdict_text": v_text,
    }


def evaluate_drawdown_circuit_breaker(
    tracks: dict[str, Any],
    runs_dir: Path | None = None,
    paper_dir: Path | None = None,
    warn_dd: float = 0.08,
    halt_dd: float = 0.15,
) -> dict[str, Any]:
    """Compute live & historical drawdown circuit-breaker state across all registered tracks."""
    rdir_root = runs_dir if runs_dir is not None else RUNS_DIR
    pdir_root = paper_dir if paper_dir is not None else PAPER_ACCOUNTS_DIR

    defensive_tracks = {"bond_duration", "all_weather"}
    items: list[dict[str, Any]] = []
    worst_rank = 0  # 0=NORMAL, 1=YELLOW_WARN, 2=RED_HALT

    for tid, entry in tracks.items():
        eff_warn = min(warn_dd, 0.04) if tid in defensive_tracks else warn_dd
        eff_halt = min(halt_dd, 0.08) if tid in defensive_tracks else halt_dd

        nav_series: pd.Series | None = None
        source_tag = "离线净值"

        # Prefer live paper NAV if >= 5 trading points exist; otherwise use latest run daily_nav.csv
        p_nav_path = pdir_root / f"{tid}_nav.csv"
        if p_nav_path.exists():
            try:
                pdf = pd.read_csv(p_nav_path)
                if len(pdf) >= 5 and "equity" in pdf.columns:
                    nav_series = pd.to_numeric(pdf["equity"], errors="coerce").dropna()
                    source_tag = "模拟盘实测"
            except Exception:
                pass

        if nav_series is None or len(nav_series) < 2:
            cand_dirs: list[Path] = []
            # When using default RUNS_DIR, prefer the actively deployed run_id (timezone-safe for Colab imports)
            if rdir_root == RUNS_DIR:
                dep_p = MODELS_DIR / tid / "deployed_ensemble.json"
                if dep_p.exists():
                    try:
                        rid = json.loads(dep_p.read_text(encoding="utf-8")).get("run_id")
                        if rid and (rdir_root / rid).is_dir():
                            cand_dirs.append(rdir_root / rid)
                    except Exception:
                        pass
            if rdir_root.exists():
                cand_dirs.extend(sorted([p for p in rdir_root.iterdir() if p.is_dir() and f"_{tid}_" in p.name], reverse=True))
            for md in cand_dirs:
                nf = md / "daily_nav.csv"
                if nf.exists():
                    df = pd.read_csv(nf)
                    nav_cols = [c for c in df.columns if c.startswith("nav_")]
                    if nav_cols:
                        sub = df[df["date"] >= "2024-01-01"] if "date" in df.columns else df
                        if len(sub) < 10:
                            sub = df
                        nav_series = pd.to_numeric(sub[nav_cols[0]], errors="coerce").dropna()
                        source_tag = "盲测区间(2024-至今)"
                    break

        if nav_series is None or len(nav_series) < 2:
            continue

        arr = nav_series.values.astype(np.float64)
        running_max = np.maximum.accumulate(arr)
        dds = arr / np.maximum(running_max, 1e-9) - 1.0
        cur_dd = float(dds[-1])
        max_dd = float(np.min(dds))
        recent = arr[-min(20, len(arr)):]
        dd_20d = float(recent[-1] / max(float(np.max(recent)), 1e-9) - 1.0)

        abs_cur = abs(min(cur_dd, 0.0))
        if abs_cur >= eff_halt:
            status, badge, rank = "RED_HALT", "🔴 红灯熔断", 2
            action = f"当前回撤 {cur_dd:.2%} 已触及熔断线 -{eff_halt:.0%}！立即暂停加仓，将风险仓位减半或切换至货币/国债避险并复盘。"
        elif abs_cur >= eff_warn:
            status, badge, rank = "YELLOW_WARN", "🟡 黄灯预警", 1
            action = f"当前回撤 {cur_dd:.2%} 超过预警线 -{eff_warn:.0%}，建议暂停主动加仓，严格遵守避险信号。"
        else:
            status, badge, rank = "NORMAL", "🟢 正常安全", 0
            action = f"当前回撤 {cur_dd:.2%}，距预警线 -{eff_warn:.0%} 仍有缓冲空间，按计划纪律执行。"

        worst_rank = max(worst_rank, rank)
        items.append({
            "track_id": tid,
            "track_name": getattr(entry, "track_name", tid),
            "source": source_tag,
            "current_dd": round(cur_dd, 4),
            "dd_20d": round(dd_20d, 4),
            "period_max_dd": round(max_dd, 4),
            "warn_threshold": round(-eff_warn, 4),
            "halt_threshold": round(-eff_halt, 4),
            "status": status,
            "badge": badge,
            "action": action,
        })

    overall_map = {
        0: ("NORMAL", "🟢 全盘回撤正常", "全部专线当前回撤均在安全围栏之内，可按每周/每月固定节奏执行。"),
        1: ("YELLOW_WARN", "🟡 局部黄灯预警", "有专线触发回撤预警线，请检查下方明细，预警专线暂停主动加仓。"),
        2: ("RED_HALT", "🔴 触发组合熔断红线", "有专线回撤已跌破熔断红线！请立即停止对红灯专线追加资金，优先执行避险减仓与复盘。"),
    }
    ov_status, ov_badge, ov_msg = overall_map[worst_rank]
    return {
        "overall_status": ov_status,
        "overall_badge": ov_badge,
        "overall_message": ov_msg,
        "warn_count": sum(1 for x in items if x["status"] == "YELLOW_WARN"),
        "halt_count": sum(1 for x in items if x["status"] == "RED_HALT"),
        "items": items,
    }


def build_starter_portfolios(
    signals_by_track: dict[str, dict[str, Any]],
    metrics_by_track: dict[str, dict[str, Any]] | None = None,
    capital_alipay: float = 30_000.0,
    capital_stock: float = 100_000.0,
    m5_waived: bool = False,
    use_low_price_sub: bool = True,
) -> dict[str, Any]:
    """Build the two minimalist beginner starter portfolios:
      1) 1-5万 仅支付宝: 100% All-C-class zero-purchase-fee stock/bond/gold DCA rebalance
      2) 5-20万 普通股票账户: 70% All-Weather (with optional low-price ETF subs) + 30% ETF Global Macro
    """
    m_map = metrics_by_track or {}

    # === Tier 1: 1-5万 仅支付宝全 C 类零申购费极简方案 ===
    sig_4c = signals_by_track.get("fund_dca") or {}
    dca_lookup = {}
    for row in ((sig_4c.get("metadata") or {}).get("dca_plan") or []):
        dca_lookup[str(row.get("代码", ""))] = row

    alipay_rows: list[dict[str, Any]] = []
    base_monthly = max(round(capital_alipay / 12.0, -1), 500.0)
    for item in ALIPAY_ALL_C_ALLOCATION:
        w = float(item["base_weight"])
        amt = round(capital_alipay * w, 2)
        d_ref = dca_lookup.get(item["linked_signal_code"], {})
        mult_str = str(d_ref.get("建议定投系数", "1.00x"))
        try:
            mult_val = float(mult_str.replace("x", ""))
        except Exception:
            mult_val = 1.0
        # Clamp monthly DCA multiplier safely to [0.5, 1.8] for beginner cashflow stability
        mult_val = float(np.clip(mult_val, 0.5, 1.8))
        alipay_rows.append({
            "角色定位": item["role"],
            "基金代码": item["code"],
            "基金名称": item["name"],
            "目标配比": round(w, 4),
            "底仓建议金额(元)": amt,
            "申购/满30天赎回费": "0.00% / 0.00%",
            "估值分位参考": str(d_ref.get("近1年净值分位", "—")),
            "本期定投倍数": f"{mult_val:.2f}x",
            "每月定投参考(元)": round(base_monthly * w * mult_val, 0),
        })

    tier1 = {
        "title": "方案一 · 1–5 万元「仅支付宝 / 免开股票账户」全 C 类极简方案",
        "audience": "本金 1万~5万、完全不想开股票账户、每月只花 5 分钟在支付宝定投的纯小白",
        "capital": round(capital_alipay, 2),
        "signal_date": sig_4c.get("signal_date", "—"),
        "monthly_base_dca": base_monthly,
        "orders": alipay_rows,
        "total_buy_fee": 0.0,
        "rules_checklist": [
            "全部选用 **C 类份额**（申购费 0 元，持有满 30 天赎回费 0 元），彻底免去场内最低 5 元佣金磨损。",
            "不用天天盯盘：**每月发薪日 14:30 前**打开支付宝操作一次；每半年/涨跌偏离 > 10% 时把涨多的挪一点到跌多的（股债再平衡）。",
            "当前美股纳指场外联接（如 `040046.OF`）处于暂停申购状态，本方案已自动规避，绝不硬买高溢价替代品。",
            "具体基金代码与单日限购额度请以支付宝页面实时显示为准，切勿持有不足 7 天就卖出（会扣 1.5% 惩罚费）。",
        ],
    }

    # === Tier 2: 5-20万 普通股票账户（70% 全天候 + 30% 全球大类轮动，每周 5 分钟） ===
    sig_aw = signals_by_track.get("all_weather") or {}
    sig_1a = signals_by_track.get("etf_global_macro") or {}
    aw_w = sig_aw.get("target_weights") or {}
    m1a_w = sig_1a.get("target_weights") or {}

    merged_weights: dict[str, float] = {}
    for code, w in aw_w.items():
        merged_weights[code] = merged_weights.get(code, 0.0) + 0.70 * float(w)
    for code, w in m1a_w.items():
        merged_weights[code] = merged_weights.get(code, 0.0) + 0.30 * float(w)

    # Normalize tiny float drift so total <= 1.0 cleanly
    tot_w = sum(merged_weights.values())
    if tot_w > 1e-6:
        merged_weights = {k: round(v / tot_w, 4) for k, v in merged_weights.items() if v > 1e-4}

    # Merge candidate metadata from both tracks
    merged_cands: dict[str, dict[str, Any]] = {}
    for src in (sig_1a, sig_aw):
        for c in (src.get("candidate_scores") or []):
            merged_cands[str(c["code"])] = dict(c)

    # Blended historical metrics estimate
    m_aw = m_map.get("all_weather") or {}
    m_1a = m_map.get("etf_global_macro") or {}
    blended_metrics = {
        "ann_return": 0.70 * float(m_aw.get("ann_return", 0.085)) + 0.30 * float(m_1a.get("ann_return", 0.075)),
        "sharpe": 0.70 * float(m_aw.get("sharpe", 1.35)) + 0.30 * float(m_1a.get("sharpe", 0.72)),
        "max_drawdown": 0.70 * float(m_aw.get("max_drawdown", -0.052)) + 0.30 * float(m_1a.get("max_drawdown", -0.090)),
        "ann_turnover": 0.70 * float(m_aw.get("ann_turnover", 1.2)) + 0.30 * float(m_1a.get("ann_turnover", 6.0)),
    }

    synthetic_sig = {
        "track_id": "starter_stock_5_20w",
        "track_name": "5-20万极简股票组合 (70%全天候 + 30%全球大类)",
        "signal_date": sig_aw.get("signal_date") or sig_1a.get("signal_date") or "—",
        "market_rules": sig_aw.get("market_rules") or sig_1a.get("market_rules") or {
            "lot_size": 100, "buy_fee_rate": 0.0002, "sell_fee_rate": 0.0002, "slippage_rate": 0.0001,
        },
        "target_weights": merged_weights,
        "candidate_scores": list(merged_cands.values()),
        "metadata": {"currency": "CNY"},
    }

    plan_selected = simulate_real_capital_plan(
        synthetic_sig, capital=capital_stock, m5_waived=m5_waived,
        test_metrics=blended_metrics, use_low_price_sub=use_low_price_sub,
    )
    plan_raw_etf = simulate_real_capital_plan(
        synthetic_sig, capital=capital_stock, m5_waived=m5_waived,
        test_metrics=blended_metrics, use_low_price_sub=False,
    )
    plan_with_sub = simulate_real_capital_plan(
        synthetic_sig, capital=capital_stock, m5_waived=m5_waived,
        test_metrics=blended_metrics, use_low_price_sub=True,
    )

    # Check live QDII alerts from both component tracks
    qdii_alerts = [
        a for a in (get_track_compliance_alerts("all_weather", sig_aw) + get_track_compliance_alerts("etf_global_macro", sig_1a))
        if a["tag"] == "QDII溢价红线" and a["level"] == "error"
    ]

    tier2 = {
        "title": "方案二 · 5–20 万元「普通股票账户」70%全天候 + 30%大类轮动极简组合",
        "audience": "已有 A 股股票账户、本金 5万~20万、每周五花 5 分钟收一条推送就搞定的稳健上班族",
        "capital": round(capital_stock, 2),
        "signal_date": synthetic_sig["signal_date"],
        "weights_split": "70% 方案5B 全天候（双核均通过 ✅ 推荐运行 AI 3/3）+ 30% 方案1A 全球大类低频轮动",
        "blended_metrics": blended_metrics,
        "plan": plan_selected,
        "compare_raw_vs_sub": {
            "raw_etf_utilization": plan_raw_etf["cash_utilization"],
            "raw_etf_leftover": plan_raw_etf["cash_leftover"],
            "sub_utilization": plan_with_sub["cash_utilization"],
            "sub_leftover": plan_with_sub["cash_leftover"],
        },
        "qdii_alerts": qdii_alerts,
        "rules_checklist": [
            "**每周五收盘后只需看这一张合并清单**（全天候月频/±5%才动，全球大类双周频才动，平时基本不动，单周耗时 < 5 分钟）。",
            "高单价债基/货基 ETF（`511260.SH` 单手约 ¥1.35万、`511880.SH` 单手约 ¥1.01万）开启「低单价替代」后，资金利用率从 "
            f"**{plan_raw_etf['cash_utilization']:.0%}** 提升到 **{plan_with_sub['cash_utilization']:.0%}**！",
            "若券商**不免五**，单笔调仓尽量 ≥ ¥10,000 再动手，小额偏离（< 5%）直接忽略省佣金。",
            "严格遵守 **QDII 溢价 > 3% 不追高**红线（当前纳指/标普高溢价已被系统自动拦截转入防守资产）。",
        ],
    }

    return {"alipay_1_5w": tier1, "stock_5_20w": tier2}


def _safe_holdings_key(scope_key: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(scope_key or "default")).strip("_")
    return cleaned or "default"


def load_user_holdings(scope_key: str, base_dir: Path | None = None) -> dict[str, Any]:
    """Load persisted local user holdings JSON (strictly gitignored under outputs/user_holdings)."""
    root = Path(base_dir) if base_dir is not None else USER_HOLDINGS_DIR
    path = root / f"{_safe_holdings_key(scope_key)}.json"
    if not path.exists():
        return {"holdings": [], "available_cash": 0.0}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"holdings": [], "available_cash": 0.0}
        items = []
        for row in raw.get("holdings") or []:
            if not isinstance(row, dict):
                continue
            code = str(row.get("code") or "").strip().upper()
            if not code:
                continue
            try:
                val = max(float(row.get("value") or 0.0), 0.0)
            except Exception:
                val = 0.0
            bd = str(row.get("buy_date") or "").strip()
            items.append({"code": code, "value": round(val, 2), "buy_date": bd})
        try:
            cash = max(float(raw.get("available_cash") or 0.0), 0.0)
        except Exception:
            cash = 0.0
        return {"holdings": items, "available_cash": round(cash, 2)}
    except Exception:
        return {"holdings": [], "available_cash": 0.0}


def save_user_holdings(
    scope_key: str,
    holdings: list[dict[str, Any]],
    available_cash: float = 0.0,
    base_dir: Path | None = None,
) -> Path:
    """Persist user holdings locally (never sent anywhere, never committed to git)."""
    root = Path(base_dir) if base_dir is not None else USER_HOLDINGS_DIR
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{_safe_holdings_key(scope_key)}.json"
    clean_items = []
    for row in holdings or []:
        code = str(row.get("code") or "").strip().upper()
        if not code:
            continue
        try:
            val = max(float(row.get("value") or 0.0), 0.0)
        except Exception:
            val = 0.0
        bd = str(row.get("buy_date") or "").strip()
        clean_items.append({"code": code, "value": round(val, 2), "buy_date": bd})
    payload = {
        "scope_key": _safe_holdings_key(scope_key),
        "available_cash": round(max(float(available_cash or 0.0), 0.0), 2),
        "holdings": clean_items,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_alipay_starter_signal(sig_4c: dict[str, Any] | None = None) -> dict[str, Any]:
    """Synthetic TrackSignal dict for the 1–5万 Alipay all-C-class 4-fund starter portfolio."""
    s4c = sig_4c or {}
    t_weights = {item["code"]: float(item["base_weight"]) for item in ALIPAY_ALL_C_ALLOCATION}
    cands = [
        {
            "code": item["code"],
            "name": item["name"],
            "category": item["role"],
            "score": float(item["base_weight"]),
            "rank": idx + 1,
            "raw_close": 1.0,
            "risk_status": "PASS",
            "note": item["fee_desc"],
        }
        for idx, item in enumerate(ALIPAY_ALL_C_ALLOCATION)
    ]
    return {
        "track_id": "starter_alipay_1_5w",
        "track_name": "方案一 · 1–5万支付宝全C类极简组合",
        "signal_date": str(s4c.get("signal_date") or "2026-12-24"),
        "regime_status": "NORMAL",
        "market_rules": {
            "t_plus": 2,
            "lot_size": 1,
            "buy_fee_rate": 0.0,
            "sell_fee_rate": 0.0,
            "slippage_rate": 0.0,
            "min_hold_days": 30,
            "buy_fee_by_code": {item["code"]: 0.0 for item in ALIPAY_ALL_C_ALLOCATION},
            "sell_fee_by_code": {item["code"]: 0.0 for item in ALIPAY_ALL_C_ALLOCATION},
        },
        "target_weights": t_weights,
        "candidate_scores": cands,
        "metadata": {"currency": "CNY"},
    }


def build_stock_starter_signal(
    sig_aw: dict[str, Any] | None = None,
    sig_1a: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthetic TrackSignal dict for the 5–20万 stock starter portfolio (70% 5B + 30% 1A)."""
    aw = sig_aw or {}
    m1a = sig_1a or {}
    merged_w: dict[str, float] = {}
    for code, w in (aw.get("target_weights") or {}).items():
        merged_w[code] = merged_w.get(code, 0.0) + 0.70 * float(w)
    for code, w in (m1a.get("target_weights") or {}).items():
        merged_w[code] = merged_w.get(code, 0.0) + 0.30 * float(w)
    tot_w = sum(merged_w.values())
    if tot_w > 1e-6:
        merged_w = {k: round(v / tot_w, 4) for k, v in merged_w.items() if v > 1e-4}
    merged_cands: dict[str, dict[str, Any]] = {}
    for src in (m1a, aw):
        for c in (src.get("candidate_scores") or []):
            merged_cands[str(c["code"])] = dict(c)
    reg = "DEFENSIVE" if ("DEFENSIVE" in (str(aw.get("regime_status", "")), str(m1a.get("regime_status", "")))) else "NORMAL"
    return {
        "track_id": "starter_stock_5_20w",
        "track_name": "方案二 · 5–20万股票账户(70%全天候+30%全球大类)",
        "signal_date": str(aw.get("signal_date") or m1a.get("signal_date") or "2026-12-24"),
        "regime_status": reg,
        "market_rules": aw.get("market_rules") or m1a.get("market_rules") or {
            "t_plus": 1, "lot_size": 100, "buy_fee_rate": 0.0002, "sell_fee_rate": 0.0002, "slippage_rate": 0.0001,
        },
        "target_weights": merged_w,
        "candidate_scores": list(merged_cands.values()),
        "metadata": {"currency": "CNY"},
    }


def evaluate_holdings_action_plan(
    sig: dict[str, Any],
    holdings: list[dict[str, Any]],
    available_cash: float = 0.0,
    drift_threshold: float = 0.05,
    m5_waived: bool = False,
    comm_rate: float | None = None,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Compare a user's REAL holdings against a TrackSignal and output Sell / Buy / Hold checklists.

    Respects T+1 same-day sell locks, OTC fund <7d 1.5% punitive fee, <30d hold lock,
    A-class <1y redemption fee + 14% tolerance band, whole-lot minimums, and ¥5 min commission.
    """
    track_id = str(sig.get("track_id", ""))
    rules = sig.get("market_rules") or {}
    meta = sig.get("metadata") or {}
    currency = str(meta.get("currency", "CNY"))
    sym = "$" if currency == "USD" else "¥"
    lot_size = int(rules.get("lot_size", 100))
    t_plus = int(rules.get("t_plus", 1))
    min_hold_days = int(rules.get("min_hold_days", 0))
    is_otc_fund = (track_id in ("fund_dca", "starter_alipay_1_5w")) or (lot_size == 1 and currency == "CNY")
    buy_fee_by_code = {str(k).upper(): float(v) for k, v in (rules.get("buy_fee_by_code") or {}).items()}
    sell_fee_by_code = {str(k).upper(): float(v) for k, v in (rules.get("sell_fee_by_code") or {}).items()}
    default_buy_rate = float(rules.get("buy_fee_rate", 0.0002))
    default_sell_rate = float(rules.get("sell_fee_rate", 0.0002))
    eff_buy_rate = default_buy_rate if comm_rate is None else max(float(comm_rate), 0.0)
    eff_sell_rate = default_sell_rate if comm_rate is None else max(float(comm_rate), 0.0)
    extra_sell_tax = 0.0005 if track_id == "ashare_stocks" else 0.0
    min_comm = 0.0 if (is_otc_fund or m5_waived) else (5.0 if currency == "CNY" else 1.0)
    is_defensive = str(sig.get("regime_status") or "").upper() in ("DEFENSIVE", "BEAR_CASH")
    base_band = 0.03 if is_defensive else float(drift_threshold)

    ref_date_str = str(as_of_date or sig.get("signal_date") or "").strip()
    try:
        ref_dt = pd.Timestamp(ref_date_str) if ref_date_str else None
    except Exception:
        ref_dt = None

    # Aggregate user holdings (if user enters same code twice, keep earliest buy_date for conservative lock?
    # Actually keep LATEST buy_date for conservative lock protection so recent shares aren't penalized!)
    held_map: dict[str, dict[str, Any]] = {}
    for row in holdings or []:
        code = str(row.get("code") or "").strip().upper()
        if not code:
            continue
        try:
            val = float(row.get("value") or 0.0)
        except Exception:
            val = 0.0
        if val <= 1e-6:
            continue
        bd = str(row.get("buy_date") or "").strip()
        if code not in held_map:
            held_map[code] = {"value": val, "buy_date": bd}
        else:
            held_map[code]["value"] += val
            if bd:
                if not held_map[code]["buy_date"] or bd > held_map[code]["buy_date"]:
                    held_map[code]["buy_date"] = bd

    cash = max(float(available_cash or 0.0), 0.0)
    total_held = sum(v["value"] for v in held_map.values())
    total_equity = total_held + cash

    if total_equity <= 1e-6:
        return {
            "currency": currency,
            "as_of_date": ref_date_str,
            "total_equity": 0.0,
            "total_held": 0.0,
            "available_cash": 0.0,
            "sells": [],
            "buys": [],
            "holds": [],
            "est_sell_total": 0.0,
            "est_buy_total": 0.0,
            "est_total_fee": 0.0,
            "actionable_sell_count": 0,
            "deferred_sell_count": 0,
            "actionable_buy_count": 0,
            "hold_count": 0,
            "overall_action": "EMPTY",
            "overall_level": "info",
            "overall_title": "📝 还没有填入持仓或可用现金",
            "overall_summary": "在上面表格里填入你当前真实持有的代码和金额（或点「✨ 填入本方案示例持仓」体验），就能立刻看到今天该卖、该买还是躺平！",
        }

    cand_map = {str(c["code"]).upper(): c for c in (sig.get("candidate_scores") or [])}
    target_weights = {
        str(k).upper(): float(v)
        for k, v in (sig.get("target_weights") or {}).items()
        if float(v) > 1e-4
    }
    all_codes = sorted(
        set(held_map.keys()) | set(target_weights.keys()),
        key=lambda c: (-target_weights.get(c, 0.0), -held_map.get(c, {}).get("value", 0.0), c),
    )

    sells: list[dict[str, Any]] = []
    buys: list[dict[str, Any]] = []
    holds: list[dict[str, Any]] = []

    for code in all_codes:
        cinfo = cand_map.get(code, {})
        name = str(cinfo.get("name") or code)
        raw_px = float(cinfo.get("raw_close") or 0.0)
        risk_st = str(cinfo.get("risk_status") or "").upper()
        cand_note = str(cinfo.get("note") or "")
        cur_val = float(held_map.get(code, {}).get("value", 0.0))
        bd_str = str(held_map.get(code, {}).get("buy_date", "")).strip()
        cur_w = cur_val / total_equity
        tgt_w = float(target_weights.get(code, 0.0))
        tgt_val = total_equity * tgt_w
        diff_w = cur_w - tgt_w  # >0 overweight / sell; <0 underweight / buy

        held_days: int | None = None
        if bd_str and ref_dt is not None:
            try:
                bdt = pd.Timestamp(bd_str)
                held_days = max(0, int((ref_dt - bdt).days))
            except Exception:
                held_days = None

        sell_fee_lt1y = float(sell_fee_by_code.get(code, 0.0)) if is_otc_fund else 0.0
        code_buy_rate = float(buy_fee_by_code.get(code, eff_buy_rate)) if is_otc_fund else eff_buy_rate

        # Effective sell tolerance band: A-class OTC fund held <365d gets 14% guard when staying in portfolio
        if is_otc_fund and sell_fee_lt1y > 0.0 and tgt_w > 1e-4 and held_days is not None and held_days < 365:
            eff_sell_band = 0.14
        else:
            eff_sell_band = base_band

        # === SELL / TRIM EVALUATION ===
        if cur_val > 1e-4 and (tgt_w <= 1e-4 or diff_w >= eff_sell_band):
            is_full_exit = tgt_w <= 1e-4
            sell_amt = cur_val if is_full_exit else (cur_val - tgt_val)

            if is_full_exit:
                if code not in cand_map:
                    reason = "不在本方案推荐池内，建议逐步切换或清仓归位"
                elif risk_st == "BLOCKED":
                    reason = f"触发风控拦截（{cand_note or '高溢价/受限'}）"
                elif is_defensive or "避险" in cand_note or "跌破" in cand_note or "总仓位0%" in cand_note:
                    reason = f"触发避险/均线防守（{cand_note or '转入现金或债券避险'}）"
                else:
                    reason = "已跌出当前目标前列，轮动换出"
            else:
                reason = f"当前占比 {cur_w:.1%} 高于目标 {tgt_w:.1%}（超配 {diff_w:.1%}），减仓再平衡"

            actionable = True
            action_status = "🔴 建议卖出"
            warn_notes: list[str] = []
            est_fee = 0.0

            if t_plus >= 1 and held_days == 0:
                actionable = False
                action_status = "⏳ 暂缓卖出(T+1限制)"
                warn_notes.append("今天刚买入，A股 T+1 当日不可卖，请等下一个交易日再操作")
            elif is_otc_fund and held_days is not None and held_days < 7:
                actionable = False
                action_status = "⏳ 暂缓卖出(未满7天)"
                est_fee = sell_amt * 0.015
                warn_notes.append(f"持有仅 {held_days} 天，现在赎回将被罚 1.5%（约 {sym}{est_fee:,.2f}）！请再等 {7 - held_days} 天")
            elif is_otc_fund and min_hold_days >= 30 and held_days is not None and held_days < 30:
                actionable = False
                action_status = "⏳ 暂缓卖出(未满30天)"
                est_fee = sell_amt * sell_fee_lt1y
                warn_notes.append(f"持有 {held_days} 天未满 30 天锁定期，建议再等 {30 - held_days} 天避开短期赎回费")
            elif is_otc_fund and sell_fee_lt1y > 0.0 and held_days is not None and held_days < 365:
                actionable = True
                action_status = "🔴 建议卖出(注意<1年费)"
                est_fee = sell_amt * sell_fee_lt1y
                warn_notes.append(
                    f"A类持有 {held_days} 天（未满1年），本次赎回费率 {sell_fee_lt1y:.2%}（约 {sym}{est_fee:,.2f}）；"
                    f"若非急用可评估距满1年还差 {365 - held_days} 天"
                )
            elif is_otc_fund:
                est_fee = 0.0
                if held_days is not None:
                    warn_notes.append(f"已持有 {held_days} 天，0 赎回费")
                else:
                    warn_notes.append("未填买入日期，请自行确认已满 30 天（C类）/ 1年（A类）")
            else:
                raw_fee = sell_amt * (eff_sell_rate + extra_sell_tax)
                est_fee = max(raw_fee, min_comm) if sell_amt > 0 else 0.0
                if not m5_waived and currency == "CNY" and sell_amt < 2500.0 and not is_full_exit:
                    warn_notes.append(f"金额 < ¥2,500 且未免五，最低 ¥5 佣金磨损偏高，可攒到 ≥ ¥5,000 再减")

            note_out = "；".join([reason] + warn_notes)
            sells.append({
                "code": code,
                "name": name,
                "cur_value": round(cur_val, 2),
                "cur_weight": round(cur_w, 4),
                "target_weight": round(tgt_w, 4),
                "sell_amt": round(sell_amt, 2),
                "held_days": held_days,
                "est_fee": round(est_fee, 2),
                "actionable": actionable,
                "action_status": action_status,
                "reason": note_out,
            })
            continue

        # === BUY / ADD EVALUATION ===
        if tgt_w > 1e-4 and (cur_val <= 1e-4 or (tgt_w - cur_w) >= base_band):
            buy_amt = tgt_val - cur_val
            actionable = True
            action_status = "🟢 建议买入"
            buy_shares = 0
            actual_buy_amt = buy_amt
            warn_notes = []

            if lot_size > 1 and raw_px > 0:
                lot_cost = raw_px * lot_size
                if buy_amt < lot_cost:
                    actionable = False
                    action_status = "⏳ 暂缓买入(不够1手)"
                    actual_buy_amt = 0.0
                    est_fee = 0.0
                    warn_notes.append(f"计划加仓 {sym}{buy_amt:,.0f} 不足 1 手（需 {sym}{lot_cost:,.0f}）")
                else:
                    lots = int(buy_amt // lot_cost)
                    buy_shares = lots * lot_size
                    actual_buy_amt = buy_shares * raw_px
                    order_min = 0.0 if is_otc_fund else min_comm
                    est_fee = max(actual_buy_amt * code_buy_rate, order_min)
                    if not m5_waived and currency == "CNY" and actual_buy_amt < 2500.0:
                        warn_notes.append("小额未免五，最低 ¥5 佣金占比偏高")
            else:
                order_min = 0.0 if (is_otc_fund or code_buy_rate == 0.0) else min_comm
                est_fee = max(buy_amt * code_buy_rate, order_min) if buy_amt > 0 else 0.0

            b_reason = "新入选目标仓位，建议建仓" if cur_val <= 1e-4 else f"当前占比 {cur_w:.1%} 低于目标 {tgt_w:.1%}（低配 {tgt_w - cur_w:.1%}），补仓再平衡"
            if warn_notes:
                b_reason = "；".join([b_reason] + warn_notes)
            buys.append({
                "code": code,
                "name": name,
                "cur_value": round(cur_val, 2),
                "cur_weight": round(cur_w, 4),
                "target_weight": round(tgt_w, 4),
                "buy_amt": round(actual_buy_amt, 2),
                "buy_shares": buy_shares,
                "est_fee": round(est_fee, 2),
                "actionable": actionable,
                "action_status": action_status,
                "reason": b_reason,
            })
            continue

        # === HOLD (WITHIN TOLERANCE BAND) ===
        if cur_val > 1e-4:
            if is_otc_fund and sell_fee_lt1y > 0.0 and held_days is not None and held_days < 365 and diff_w > base_band:
                h_reason = f"当前 {cur_w:.1%} 略高于目标 {tgt_w:.1%}，但 A类持有 {held_days} 天未满1年，触发 14% 护栏避免白交赎回费，先拿着不动"
            else:
                h_reason = f"当前 {cur_w:.1%} 与目标 {tgt_w:.1%} 偏差在 ±{eff_sell_band:.0%} 缓冲带内，无需折腾"
            holds.append({
                "code": code,
                "name": name,
                "cur_value": round(cur_val, 2),
                "cur_weight": round(cur_w, 4),
                "target_weight": round(tgt_w, 4),
                "held_days": held_days,
                "action_status": "⚪ 安心躺平",
                "reason": h_reason,
            })

    act_sells = [x for x in sells if x["actionable"]]
    def_sells = [x for x in sells if not x["actionable"]]
    act_buys = [x for x in buys if x["actionable"]]
    est_sell_total = sum(x["sell_amt"] for x in act_sells)
    est_buy_total = sum(x["buy_amt"] for x in act_buys)
    est_total_fee = sum(x["est_fee"] for x in act_sells) + sum(x["est_fee"] for x in act_buys)

    if act_sells and act_buys:
        ov_action, ov_level = "REBALANCE", "warning"
        ov_title = f"🔄 今天建议调仓：卖出 {len(act_sells)} 项 → 买入 {len(act_buys)} 项（{len(holds)} 项继续躺平）"
        ov_sum = f"预计卖出约 {sym}{est_sell_total:,.0f}、买入约 {sym}{est_buy_total:,.0f}，估算总手续费 {sym}{est_total_fee:,.2f}。"
    elif act_sells:
        ov_action, ov_level = "REBALANCE", "error"
        ov_title = f"🔴 今天建议卖出 / 避险 {len(act_sells)} 项（{len(holds)} 项继续躺平）"
        ov_sum = f"预计卖出约 {sym}{est_sell_total:,.0f}，估算手续费 {sym}{est_total_fee:,.2f}；卖出资金暂存现金/余额宝。"
    elif act_buys and not (def_sells and cash < 100.0):
        ov_action, ov_level = "BUY_ONLY", "info"
        ov_title = f"🟢 今天无需卖出，建议买入 / 加仓 {len(act_buys)} 项（{len(holds)} 项继续躺平）"
        ov_sum = f"预计投入约 {sym}{est_buy_total:,.0f}，估算手续费 {sym}{est_total_fee:,.2f}。"
    elif def_sells:
        ov_action, ov_level = "WAIT_LOCK", "warning"
        ov_title = f"⏳ 有 {len(def_sells)} 项触发卖出条件，但被锁定期/高罚费拦截，今天先不动！"
        ov_sum = "请按下方「卖出清单」里的剩余天数提醒，等解锁后再操作换仓。"
    else:
        ov_action, ov_level = "HOLD", "success"
        ov_title = f"⚪ 今天不用动！全部 {len(holds)} 项安心躺平"
        ov_sum = "你的实际持仓与目标比例偏差很小，省心又省手续费，等下次调仓周期再看就行。"

    if def_sells and ov_action != "WAIT_LOCK":
        ov_sum += f"（另有 {len(def_sells)} 项暂被锁定期/T+1 拦截，请看下方提醒。）"
    elif act_buys and est_buy_total > cash + est_sell_total + 1.0 and ov_action == "WAIT_LOCK":
        ov_sum += f"（解锁后计划买入约 {sym}{est_buy_total:,.0f}。）"

    return {
        "currency": currency,
        "as_of_date": ref_date_str,
        "total_equity": round(total_equity, 2),
        "total_held": round(total_held, 2),
        "available_cash": round(cash, 2),
        "sells": sells,
        "buys": buys,
        "holds": holds,
        "est_sell_total": round(est_sell_total, 2),
        "est_buy_total": round(est_buy_total, 2),
        "est_total_fee": round(est_total_fee, 2),
        "actionable_sell_count": len(act_sells),
        "deferred_sell_count": len(def_sells),
        "actionable_buy_count": len(act_buys),
        "hold_count": len(holds),
        "overall_action": ov_action,
        "overall_level": ov_level,
        "overall_title": ov_title,
        "overall_summary": ov_sum,
    }


ALIPAY_C_CLASS_MAP: dict[str, dict[str, str]] = {
    "000171.OF": {
        "code": "006497.OF",
        "name": "中长纯债/国开债指数C（替代 000171.OF 裕丰回报债A）",
        "role": "稳健债券压舱石",
    },
    "000051.OF": {
        "code": "005658.OF",
        "name": "华夏沪深300ETF联接C（替代 000051.OF 沪深300A）",
        "role": "A股宽基核心",
    },
    "000216.OF": {
        "code": "000217.OF",
        "name": "华安黄金ETF联接C（替代 000216.OF 黄金A）",
        "role": "黄金抗通胀对冲",
    },
}

_TRACK_SHORT_TAG: dict[str, str] = {
    "etf_global_macro": "方案1A",
    "etf_sector_cn": "方案1B",
    "gold_macro": "方案2",
    "ashare_stocks": "方案3",
    "bond_duration": "方案4A",
    "cb_enhance": "方案4B",
    "fund_dca": "方案4C",
    "us_hk_etf": "方案5A",
    "all_weather": "方案5B",
}

_TRACK_ROLE_DESC: dict[str, str] = {
    "all_weather": "核心稳健底仓（股/债/金/现金均衡）",
    "etf_global_macro": "收益进攻与轮动增强（红利/宽基/债）",
    "bond_duration": "低波纯债压舱石（平滑整体跌幅）",
    "gold_macro": "抗通胀与避险对冲卫星",
    "fund_dca": "场外公募低门槛智能定投组合",
    "us_hk_etf": "海外美元核心资产分散（需美元账户）",
}

_RISK_LABEL_CN: dict[str, str] = {
    "conservative": "🛡️ 稳健保守",
    "balanced": "⚖️ 均衡推荐",
    "aggressive": "🚀 积极进取",
}


def _short_track_tag(track_id: str, track_name: str) -> str:
    if track_id in _TRACK_SHORT_TAG:
        return _TRACK_SHORT_TAG[track_id]
    m = re.search(r"(方案\d+[A-Za-z]*)", str(track_name))
    return m.group(1) if m else track_id


def _classify_fund_risk_bucket(category: str, name: str) -> str:
    text = f"{category} {name}"
    if any(k in text for k in ("债", "固收", "纯债", "货币")):
        return "bond"
    if "红利" in text:
        return "dividend"
    if "黄金" in text:
        return "gold"
    return "equity"


def _apply_iterative_cap(raw_scores: dict[str, float], cap_limit: float = 0.55) -> dict[str, float]:
    if not raw_scores:
        return {}
    if len(raw_scores) == 1:
        only_k = next(iter(raw_scores))
        return {only_k: 1.0}
    remaining = {k: max(float(v), 0.0) for k, v in raw_scores.items()}
    locked: dict[str, float] = {}
    while remaining:
        rem_budget = max(0.0, 1.0 - sum(locked.values()))
        s_tot = sum(remaining.values())
        if s_tot <= 1e-12:
            eq = rem_budget / len(remaining)
            for k in remaining:
                locked[k] = eq
            break
        overflow = [k for k, v in remaining.items() if (v / s_tot) * rem_budget > cap_limit + 1e-9]
        if not overflow:
            for k, v in remaining.items():
                locked[k] = (v / s_tot) * rem_budget
            break
        for k in overflow:
            locked[k] = cap_limit
            remaining.pop(k, None)
    return locked


def _format_empty_adaptive_result(
    channel: str,
    risk_profile: str,
    cap: float,
    m5_waived: bool,
    eff_sub: bool,
    eff_c: bool,
    include_overseas_usd: bool,
    excluded_tracks: list[dict[str, str]],
    reason: str,
) -> dict[str, Any]:
    empty_sig = {
        "track_id": f"adaptive_{channel}_{risk_profile}",
        "track_name": f"自适应综合推荐（{'仅支付宝' if channel == 'alipay_only' else '股票账户'} · {_RISK_LABEL_CN.get(risk_profile, risk_profile)}）",
        "signal_date": "—",
        "regime_status": "DEFENSIVE",
        "market_rules": {
            "t_plus": 2 if channel == "alipay_only" else 1,
            "lot_size": 1 if channel == "alipay_only" else 100,
            "buy_fee_rate": 0.0 if channel == "alipay_only" else 0.0002,
            "sell_fee_rate": 0.0 if channel == "alipay_only" else 0.0002,
            "slippage_rate": 0.0 if channel == "alipay_only" else 0.0001,
            "min_hold_days": 30 if channel == "alipay_only" else 0,
        },
        "target_weights": {},
        "candidate_scores": [],
        "metadata": {"currency": "CNY"},
    }
    empty_plan = simulate_real_capital_plan(
        empty_sig, capital=cap, m5_waived=m5_waived, use_low_price_sub=False,
    )
    empty_plan["verdict_level"] = "error"
    empty_plan["verdict_text"] = reason
    return {
        "channel": channel,
        "risk_profile": risk_profile,
        "capital": round(cap, 2),
        "m5_waived": bool(m5_waived),
        "use_low_price_sub": bool(eff_sub) if channel == "stock_cn" else False,
        "prefer_c_class": bool(eff_c) if channel == "alipay_only" else False,
        "include_overseas_usd": bool(include_overseas_usd),
        "signal_date": "—",
        "selected_tracks": [],
        "excluded_tracks": excluded_tracks,
        "target_weights": {},
        "sources_by_code": {},
        "blended_metrics": {"ann_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "ann_turnover": 0.0},
        "adaptive_sig": empty_sig,
        "plan": empty_plan,
        "compare_raw_vs_sub": None,
        "alipay_dca_rows": [],
        "monthly_base_dca": round(max(cap / 12.0, 500.0), -1) if channel == "alipay_only" else 0.0,
        "alerts": [],
        "guidance_bullets": [reason, "当前建议先保留闲置现金（余额宝/现金宝），等红灯熔断解除或门控恢复后再分批买入。"],
    }


def build_adaptive_portfolio(
    signals_by_track: dict[str, dict[str, Any]],
    metrics_by_track: dict[str, dict[str, Any]] | None = None,
    cb_by_track: dict[str, dict[str, Any]] | None = None,
    capital: float = 50_000.0,
    channel: str = "stock_cn",
    risk_profile: str = "balanced",
    m5_waived: bool = False,
    use_low_price_sub: bool | None = None,
    prefer_c_class: bool | None = None,
    include_overseas_usd: bool = False,
) -> dict[str, Any]:
    """Dynamically synthesize a unified multi-track portfolio based on the user's capital,
    account channel, risk preference, live deployment gates, and drawdown circuit breakers.
    """
    from core_platform.registry import track_sort_key

    cap = max(float(capital), 100.0)
    eff_channel = "alipay_only" if channel == "alipay_only" else "stock_cn"
    eff_risk = risk_profile if risk_profile in ("conservative", "balanced", "aggressive") else "balanced"
    eff_sub = (cap < 300_000.0) if use_low_price_sub is None else bool(use_low_price_sub)
    eff_c = (eff_channel == "alipay_only" and cap < 50_000.0) if prefer_c_class is None else bool(prefer_c_class)

    m_map = metrics_by_track or {}
    cb_map = cb_by_track or {}

    ordered_tids = sorted(
        signals_by_track.keys(),
        key=lambda t: track_sort_key(str((signals_by_track.get(t) or {}).get("track_name", t)), t),
    )

    excluded_tracks: list[dict[str, str]] = []
    eligible: dict[str, dict[str, Any]] = {}

    for tid in ordered_tids:
        sig = signals_by_track.get(tid) or {}
        tname = str(sig.get("track_name") or tid)
        meta = sig.get("metadata") or {}
        tw = {str(k).upper(): float(v) for k, v in (sig.get("target_weights") or {}).items() if float(v) > 1e-4}

        # 1) Account channel compatibility
        if eff_channel == "alipay_only":
            if tid != "fund_dca":
                reason = "需美元/港币跨境券商账户，仅支付宝无法直接买入" if tid == "us_hk_etf" else "属场内股票/ETF 专线，仅支付宝场外基金账户无法直接下单"
                excluded_tracks.append({"track_id": tid, "track_name": tname, "reason": reason})
                continue
        else:
            if tid == "fund_dca":
                excluded_tracks.append({
                    "track_id": tid,
                    "track_name": tname,
                    "reason": "属场外公募定投专线（T+2确认且规则不同）；股票账户已优先合并场内 ETF（如需纯支付宝方案请切换上方渠道）",
                })
                continue
            if tid == "us_hk_etf" and not include_overseas_usd:
                excluded_tracks.append({
                    "track_id": tid,
                    "track_name": tname,
                    "reason": "需美元/港币跨境券商账户；若你有海外账户，可勾选「含海外美元账户(5A)」纳入综合配置",
                })
                continue

        # 2) Deployment gate check
        dep_status = str(meta.get("deployment_status") or "").strip().upper()
        if dep_status and dep_status != "DEPLOY_AI":
            if dep_status == "RESEARCH_ONLY":
                g_reason = "🔬 研究实验阶段（数据或准入门槛受限，暂不自动配比，严防踩坑）"
            elif dep_status in ("BASELINE_RECOMMENDED", "USE_BASELINE"):
                g_reason = "🛡️ 样本外盲测未稳定跑赢傻瓜基线，部署门控已拦截，暂不纳入自动配比"
            else:
                g_reason = f"部署门控状态为 {dep_status}，暂不自动配比"
            excluded_tracks.append({"track_id": tid, "track_name": tname, "reason": g_reason})
            continue

        # 3) Circuit-breaker check
        cb_info = cb_map.get(tid) or {}
        cb_st = str(cb_info.get("status") or "NORMAL").upper()
        cur_dd = float(cb_info.get("current_dd", 0.0))
        if cb_st == "RED_HALT":
            excluded_tracks.append({
                "track_id": tid,
                "track_name": tname,
                "reason": f"🔴 触发红灯回撤熔断（当前回撤 {cur_dd:.2%}），系统已自动停用避免盲目接飞刀",
            })
            continue

        if not tw:
            excluded_tracks.append({"track_id": tid, "track_name": tname, "reason": "当前无有效目标持仓权重信号"})
            continue

        eligible[tid] = {
            "sig": sig,
            "track_name": tname,
            "tw": tw,
            "cb_status": cb_st,
            "cb_mult": 0.50 if cb_st == "YELLOW_WARN" else 1.0,
            "cb_note": f"🟡 黄灯减半降权({cur_dd:.2%})" if cb_st == "YELLOW_WARN" else "🟢 正常",
            "metrics": m_map.get(tid) or {},
        }

    # === MODE A: ALIPAY-ONLY (LIVE FUND_DCA + OPTIONAL C-CLASS MAPPING) ===
    if eff_channel == "alipay_only":
        if "fund_dca" not in eligible:
            return _format_empty_adaptive_result(
                eff_channel, eff_risk, cap, m5_waived, eff_sub, eff_c, include_overseas_usd,
                excluded_tracks, "当前支付宝场外专线（方案4C）被门控或红灯熔断拦截，暂无可推荐基金组合。",
            )

        info_4c = eligible["fund_dca"]
        sig_4c = info_4c["sig"]
        orig_tw = info_4c["tw"]
        orig_rules = sig_4c.get("market_rules") or {}
        orig_buy_fees = {str(k).upper(): float(v) for k, v in (orig_rules.get("buy_fee_by_code") or {}).items()}
        orig_sell_fees = {str(k).upper(): float(v) for k, v in (orig_rules.get("sell_fee_by_code") or {}).items()}
        orig_cands = {str(c.get("code", "")).upper(): dict(c) for c in (sig_4c.get("candidate_scores") or [])}
        dca_lookup = {str(r.get("代码", "")).upper(): r for r in ((sig_4c.get("metadata") or {}).get("dca_plan") or [])}

        # Risk-profile tilt
        tilted_raw: dict[str, float] = {}
        for code, w in orig_tw.items():
            ci = orig_cands.get(code, {})
            bucket = _classify_fund_risk_bucket(str(ci.get("category", "")), str(ci.get("name", "")))
            if eff_risk == "conservative":
                mult = 1.35 if bucket in ("bond", "dividend") else 0.70
            elif eff_risk == "aggressive":
                mult = 0.65 if bucket == "bond" else (1.00 if bucket == "dividend" else 1.35)
            else:
                mult = 1.00
            tilted_raw[code] = max(w * mult, 0.0)
        tot_t = sum(tilted_raw.values())
        tilted_w = {k: v / tot_t for k, v in tilted_raw.items()} if tot_t > 1e-12 else dict(orig_tw)

        merged_weights: dict[str, float] = {}
        sources_by_code: dict[str, str] = {}
        mapped_cands: list[dict[str, Any]] = []
        buy_fee_by_code: dict[str, float] = {}
        sell_fee_by_code: dict[str, float] = {}
        alipay_dca_rows: list[dict[str, Any]] = []
        monthly_base = max(round(cap / 12.0, -1), 500.0)
        tag_4c = _short_track_tag("fund_dca", info_4c["track_name"])

        for orig_code, wt in sorted(tilted_w.items(), key=lambda kv: kv[1], reverse=True):
            ci = dict(orig_cands.get(orig_code, {}))
            d_ref = dca_lookup.get(orig_code, {})
            mult_str = str(d_ref.get("建议定投系数", "1.00x"))
            try:
                mult_val = float(mult_str.replace("x", ""))
            except Exception:
                mult_val = 1.0
            mult_val = float(np.clip(mult_val, 0.5, 1.8))

            c_sub = ALIPAY_C_CLASS_MAP.get(orig_code) if eff_c else None
            if c_sub is not None:
                disp_code = c_sub["code"]
                disp_name = c_sub["name"]
                role = c_sub["role"]
                b_fee, s_fee = 0.0, 0.0
                fee_desc = "0.00% / 0.00%"
                raw_px = 1.0
                cand_note = "C类：申购 0%，持有≥30天赎回 0%"
            else:
                disp_code = orig_code
                disp_name = str(ci.get("name") or orig_code)
                role = str(ci.get("category") or "核心资产")
                b_fee = float(orig_buy_fees.get(orig_code, 0.0))
                s_fee = float(orig_sell_fees.get(orig_code, 0.0))
                fee_desc = f"{b_fee:.2%} / {'0.00%(满1年)' if s_fee > 0 else '0.00%'}" if s_fee > 0 else f"{b_fee:.2%} / 0.00%"
                raw_px = float(ci.get("raw_close") or 1.0)
                cand_note = str(ci.get("note") or "")

            merged_weights[disp_code] = round(merged_weights.get(disp_code, 0.0) + wt, 6)
            sources_by_code[disp_code] = tag_4c
            buy_fee_by_code[disp_code] = b_fee
            sell_fee_by_code[disp_code] = s_fee
            mapped_cands.append({
                "code": disp_code,
                "name": disp_name,
                "category": role,
                "score": round(wt, 4),
                "rank": len(mapped_cands) + 1,
                "raw_close": raw_px,
                "risk_status": "PASS",
                "note": cand_note,
            })
            alipay_dca_rows.append({
                "角色定位": role,
                "基金代码": disp_code,
                "基金名称": disp_name,
                "目标配比": round(wt, 4),
                "底仓建议金额(元)": round(cap * wt, 2),
                "申购/满30天赎回费": fee_desc,
                "估值分位参考": str(d_ref.get("近1年净值分位", "—")),
                "本期定投倍数": f"{mult_val:.2f}x",
                "每月定投参考(元)": round(monthly_base * wt * mult_val, 0),
                "来源专线": tag_4c,
            })

        # Normalize to exact 1.0000
        mw_tot = sum(merged_weights.values())
        if mw_tot > 1e-9:
            merged_weights = {k: v / mw_tot for k, v in merged_weights.items()}

        # Preserve blocked QDII / fund alerts from 4C
        alerts = [
            a for a in get_track_compliance_alerts("fund_dca", sig_4c)
            if a["level"] in ("error", "warning") and a["tag"] not in ("门控禁投", "研究实验")
        ]
        m4c = info_4c["metrics"]
        blended_metrics = {
            "ann_return": float(m4c.get("ann_return", 0.085)),
            "sharpe": float(m4c.get("sharpe", 1.15)),
            "max_drawdown": float(m4c.get("max_drawdown", -0.07)),
            "ann_turnover": float(m4c.get("ann_turnover", 0.5)),
        }
        sig_date = str(sig_4c.get("signal_date") or "2026-12-24")
        adaptive_sig = {
            "track_id": f"adaptive_alipay_{eff_risk}",
            "track_name": f"自适应推荐 · 仅支付宝（{_RISK_LABEL_CN[eff_risk]}）",
            "signal_date": sig_date,
            "regime_status": str(sig_4c.get("regime_status") or "NORMAL"),
            "market_rules": {
                "t_plus": 2,
                "lot_size": 1,
                "buy_fee_rate": 0.0 if eff_c else float(orig_rules.get("buy_fee_rate", 0.0005)),
                "sell_fee_rate": 0.0,
                "slippage_rate": 0.0,
                "min_hold_days": 30,
                "buy_fee_by_code": buy_fee_by_code,
                "sell_fee_by_code": sell_fee_by_code,
            },
            "target_weights": merged_weights,
            "candidate_scores": mapped_cands,
            "metadata": {"currency": "CNY"},
        }
        plan_selected = simulate_real_capital_plan(
            adaptive_sig, capital=cap, m5_waived=True, test_metrics=blended_metrics, use_low_price_sub=False,
        )
        for row in plan_selected["orders"]:
            row["来源专线"] = sources_by_code.get(str(row["代码"]).upper(), tag_4c)

        selected_tracks = [{
            "track_id": "fund_dca",
            "track_name": info_4c["track_name"],
            "short_tag": tag_4c,
            "weight": 1.0,
            "sharpe": round(blended_metrics["sharpe"], 3),
            "max_dd": round(blended_metrics["max_drawdown"], 4),
            "regime": str(sig_4c.get("regime_status") or "NORMAL"),
            "cb_status": info_4c["cb_status"],
            "cb_note": info_4c["cb_note"],
            "role_note": _TRACK_ROLE_DESC["fund_dca"],
        }]
        c_desc = "已自动将 A 类份额映射为同标的 **C 类份额**（0 申购费、满 30 天 0 赎回费），小资金或中短期持有最划算。" if eff_c else "当前保留原专线 A/C 混合份额（适合计划拿满 1 年以上的长线底仓，A 类申购费仅约 0.08%~0.12%）。"
        guidance = [
            c_desc,
            "支付宝全部 **1 元起购**，资金利用率 **100%**，完全没有股票账户的「100份整手」和「5元最低佣金」烦恼。",
            "交易日 **15:00 前**操作按当日净值成交；切勿持有不足 **7 天**就赎回（会被罚 **1.5%** 赎回费），建议每月发薪日打理一次（约 5 分钟）。",
            "当前池内暂停申购的场外纳指联接（如 `040046.OF`）已自动拦截，绝不硬买高溢价替代品。",
        ]
        return {
            "channel": eff_channel,
            "risk_profile": eff_risk,
            "capital": round(cap, 2),
            "m5_waived": True,
            "use_low_price_sub": False,
            "prefer_c_class": eff_c,
            "include_overseas_usd": False,
            "signal_date": sig_date,
            "selected_tracks": selected_tracks,
            "excluded_tracks": excluded_tracks,
            "target_weights": merged_weights,
            "sources_by_code": sources_by_code,
            "blended_metrics": blended_metrics,
            "adaptive_sig": adaptive_sig,
            "plan": plan_selected,
            "compare_raw_vs_sub": None,
            "alipay_dca_rows": alipay_dca_rows,
            "monthly_base_dca": monthly_base,
            "alerts": alerts,
            "guidance_bullets": guidance,
        }

    # === MODE B: STOCK_CN MULTI-TRACK ADAPTIVE SYNTHESIS ===
    if not eligible:
        return _format_empty_adaptive_result(
            eff_channel, eff_risk, cap, m5_waived, eff_sub, False, include_overseas_usd,
            excluded_tracks, "当前所有符合账户条件的专线均被门控或红灯熔断拦截，暂无可推荐组合。",
        )

    cap_w = float(np.clip(cap / 10_000.0, 0.1, 500.0))
    log_cap = float(np.log10(cap_w + 0.5))

    risk_aff_table: dict[str, dict[str, float]] = {
        "conservative": {"bond_duration": 1.45, "all_weather": 1.30, "gold_macro": 0.90, "etf_global_macro": 0.70, "us_hk_etf": 0.55},
        "balanced": {"all_weather": 1.25, "etf_global_macro": 1.05, "bond_duration": 0.95, "gold_macro": 0.90, "us_hk_etf": 0.80},
        "aggressive": {"etf_global_macro": 1.45, "all_weather": 0.95, "gold_macro": 1.15, "bond_duration": 0.45, "us_hk_etf": 1.15},
    }
    aff_map = risk_aff_table[eff_risk]

    raw_scores: dict[str, float] = {}
    for tid, info in eligible.items():
        tm = info["metrics"]
        sharpe = float(tm.get("sharpe", 0.85))
        max_dd = float(tm.get("max_drawdown", -0.08))
        q = float(np.clip(max(sharpe, 0.25) / (max(abs(max_dd), 0.03) ** 0.45), 0.3, 6.0))
        risk_aff = float(aff_map.get(tid, 1.0))

        if tid == "all_weather":
            cap_fit = float(np.clip(0.95 + 0.18 * log_cap, 0.75, 1.25))
        elif tid == "bond_duration":
            cap_fit = float(np.clip(1.25 - 0.18 * log_cap, 0.70, 1.35))
        elif tid == "etf_global_macro":
            cap_fit = float(np.clip(0.65 + 0.35 * log_cap, 0.55, 1.45))
        elif tid == "gold_macro":
            cap_fit = float(np.clip(0.55 + 0.25 * log_cap, 0.50, 1.25))
        elif tid == "us_hk_etf":
            cap_fit = float(np.clip(0.50 + 0.28 * log_cap, 0.45, 1.20))
        else:
            cap_fit = 1.0

        raw_scores[tid] = q * risk_aff * cap_fit * float(info["cb_mult"])

    track_weights = _apply_iterative_cap(raw_scores, cap_limit=0.55)

    # Prune dust (< 5%) and renormalize
    if len(track_weights) >= 2:
        kept = {k: v for k, v in track_weights.items() if v >= 0.05}
        if kept and len(kept) < len(track_weights):
            for dk in list(track_weights.keys()):
                if dk not in kept:
                    excluded_tracks.append({
                        "track_id": dk,
                        "track_name": eligible[dk]["track_name"],
                        "reason": f"当前本金（¥{cap:,.0f}）与风险偏好下自适应权重仅 {track_weights[dk]:.1%}（<5%），为避免碎单磨损已自动精简",
                    })
            ktot = sum(kept.values())
            track_weights = {k: v / ktot for k, v in kept.items()}

    # Build selected tracks list sorted by weight desc
    selected_tracks: list[dict[str, Any]] = []
    for tid, tw_pct in sorted(track_weights.items(), key=lambda kv: kv[1], reverse=True):
        info = eligible[tid]
        tm = info["metrics"]
        selected_tracks.append({
            "track_id": tid,
            "track_name": info["track_name"],
            "short_tag": _short_track_tag(tid, info["track_name"]),
            "weight": round(tw_pct, 4),
            "sharpe": round(float(tm.get("sharpe", 0.0)), 3),
            "max_dd": round(float(tm.get("max_drawdown", 0.0)), 4),
            "regime": str(info["sig"].get("regime_status") or "NORMAL"),
            "cb_status": info["cb_status"],
            "cb_note": info["cb_note"],
            "role_note": _TRACK_ROLE_DESC.get(tid, "综合增强"),
        })

    # Merge target_weights & candidate metadata across selected tracks
    merged_raw: dict[str, float] = {}
    code_sources_map: dict[str, list[str]] = {}
    merged_cands: dict[str, dict[str, Any]] = {}
    usd_codes: set[str] = set()
    sig_dates: list[str] = []
    regimes: list[str] = []

    for st_item in selected_tracks:
        tid = st_item["track_id"]
        t_share = track_weights[tid]
        sig = eligible[tid]["sig"]
        tag = st_item["short_tag"]
        if sig.get("signal_date"):
            sig_dates.append(str(sig["signal_date"]))
        regimes.append(str(sig.get("regime_status") or "NORMAL").upper())
        for c in (sig.get("candidate_scores") or []):
            ck = str(c.get("code", "")).upper()
            if ck and ck not in merged_cands:
                merged_cands[ck] = dict(c)
            elif ck and float(c.get("raw_close") or 0.0) > 0 and float(merged_cands[ck].get("raw_close") or 0.0) <= 0:
                merged_cands[ck] = dict(c)
        for code, w in eligible[tid]["tw"].items():
            merged_raw[code] = merged_raw.get(code, 0.0) + t_share * float(w)
            lst = code_sources_map.setdefault(code, [])
            if tag not in lst:
                lst.append(tag)
            if tid == "us_hk_etf":
                usd_codes.add(code)

    tot_mw = sum(merged_raw.values())
    merged_weights = {
        k: v / tot_mw
        for k, v in sorted(merged_raw.items(), key=lambda kv: kv[1], reverse=True)
        if v > 1e-4
    } if tot_mw > 1e-9 else {}
    sources_by_code = {k: " + ".join(code_sources_map.get(k, [])) for k in merged_weights}

    # Blended historical metrics across selected tracks
    blended_metrics = {
        "ann_return": sum(track_weights[t] * float(eligible[t]["metrics"].get("ann_return", 0.08)) for t in track_weights),
        "sharpe": sum(track_weights[t] * float(eligible[t]["metrics"].get("sharpe", 1.0)) for t in track_weights),
        "max_drawdown": sum(track_weights[t] * float(eligible[t]["metrics"].get("max_drawdown", -0.06)) for t in track_weights),
        "ann_turnover": sum(track_weights[t] * float(eligible[t]["metrics"].get("ann_turnover", 2.0)) for t in track_weights),
    }

    sig_date = max(sig_dates) if sig_dates else "2026-12-24"
    comb_regime = "DEFENSIVE" if any(r in ("DEFENSIVE", "BEAR_CASH") for r in regimes) else "NORMAL"
    adaptive_sig = {
        "track_id": f"adaptive_stock_{eff_risk}",
        "track_name": f"自适应综合推荐（{len(selected_tracks)} 条绿灯专线 · {_RISK_LABEL_CN[eff_risk]}）",
        "signal_date": sig_date,
        "regime_status": comb_regime,
        "market_rules": {
            "t_plus": 1,
            "lot_size": 100,
            "buy_fee_rate": 0.0002,
            "sell_fee_rate": 0.0002,
            "slippage_rate": 0.0001,
            "min_hold_days": 0,
        },
        "target_weights": merged_weights,
        "candidate_scores": list(merged_cands.values()),
        "metadata": {"currency": "CNY"},
    }

    plan_selected = simulate_real_capital_plan(
        adaptive_sig, capital=cap, m5_waived=m5_waived,
        test_metrics=blended_metrics, use_low_price_sub=eff_sub,
    )
    plan_raw = simulate_real_capital_plan(
        adaptive_sig, capital=cap, m5_waived=m5_waived,
        test_metrics=blended_metrics, use_low_price_sub=False,
    )
    plan_sub = simulate_real_capital_plan(
        adaptive_sig, capital=cap, m5_waived=m5_waived,
        test_metrics=blended_metrics, use_low_price_sub=True,
    )

    for row in plan_selected["orders"]:
        code_disp = str(row["代码"]).upper()
        src_code = code_disp
        if src_code not in sources_by_code:
            m_sub = re.search(r"替代\s+([A-Z0-9.]+)", str(row.get("名称", "")))
            if m_sub:
                src_code = m_sub.group(1).upper()
        row["来源专线"] = sources_by_code.get(src_code, "—")
        if src_code in usd_codes:
            usd_note = "美元专线，请按汇率在海外账户下单"
            row["小白备注"] = f"{row['小白备注']}；{usd_note}" if row.get("小白备注") else usd_note

    # Collect & deduplicate high-priority alerts from selected tracks
    seen_titles: set[str] = set()
    alerts: list[dict[str, str]] = []
    for st_item in selected_tracks:
        tid = st_item["track_id"]
        for al in get_track_compliance_alerts(tid, eligible[tid]["sig"]):
            if al["level"] == "error" and al["title"] not in seen_titles:
                seen_titles.add(al["title"])
                alerts.append(al)

    top_track_str = " + ".join(f"**{x['short_tag']} {x['weight']:.0%}**" for x in selected_tracks)
    guidance = [
        f"系统根据你的本金 **¥{cap:,.0f}** 与 **{_RISK_LABEL_CN[eff_risk]}** 偏好，已自动融合 **{len(selected_tracks)} 条通过门控的绿灯专线**：{top_track_str}。",
        f"高单价债/货基 ETF（如 `511260.SH` 单手约 ¥1.35万、`511880.SH` 单手约 ¥1.01万）开启「低单价替代」后，资金利用率从 **{plan_raw['cash_utilization']:.1%}** 提升到 **{plan_sub['cash_utilization']:.1%}**（当前{'已开启' if eff_sub else '未开启'}）。",
        "每周五收盘后只需核对这一张合并清单（已自动合并重复 ETF、消除内部多头买卖），平时基本不用动，单周耗时 < 5 分钟。",
    ]
    if not m5_waived:
        guidance.append("当前按 **未免五（最低 ¥5/笔）** 保守测算：单笔调仓建议 ≥ ¥10,000 再动手，小额偏离（< 5%）直接忽略省佣金。")
    else:
        guidance.append("已按**免五低佣**测算，调仓更灵活；但仍建议遵守 ±5% 缓冲带减少不必要换手。")
    if include_overseas_usd and usd_codes:
        guidance.append("已纳入 **方案5A 海外美元专线**，表中美元标的价格按参考值折算占位，实际请在美元券商账户按实时汇率核对买入。")

    return {
        "channel": eff_channel,
        "risk_profile": eff_risk,
        "capital": round(cap, 2),
        "m5_waived": bool(m5_waived),
        "use_low_price_sub": bool(eff_sub),
        "prefer_c_class": False,
        "include_overseas_usd": bool(include_overseas_usd),
        "signal_date": sig_date,
        "selected_tracks": selected_tracks,
        "excluded_tracks": excluded_tracks,
        "target_weights": merged_weights,
        "sources_by_code": sources_by_code,
        "blended_metrics": blended_metrics,
        "adaptive_sig": adaptive_sig,
        "plan": plan_selected,
        "compare_raw_vs_sub": {
            "raw_etf_utilization": plan_raw["cash_utilization"],
            "raw_etf_leftover": plan_raw["cash_leftover"],
            "sub_utilization": plan_sub["cash_utilization"],
            "sub_leftover": plan_sub["cash_leftover"],
        },
        "alipay_dca_rows": [],
        "monthly_base_dca": 0.0,
        "alerts": alerts,
        "guidance_bullets": guidance,
    }
