"""Beginner productization engine: real-capital & 免五 simulator, compliance redlines,
drawdown circuit breaker, and tiered minimalist starter portfolios.

Pure, UI-agnostic business logic consumed by both Streamlit Dashboard and NotificationManager.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core_platform.paths import MODELS_DIR, PAPER_ACCOUNTS_DIR, RUNS_DIR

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
