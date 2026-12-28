"""Unified multi-track Streamlit monitoring dashboard — Beginner-First Fintech UI + Interactive Glossary."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core_platform.beginner_advisor import (
    build_adaptive_portfolio,
    evaluate_drawdown_circuit_breaker,
    evaluate_holdings_action_plan,
    get_track_compliance_alerts,
    load_user_holdings,
    save_user_holdings,
    simulate_real_capital_plan,
)
from core_platform.glossary import (
    GLOSSARY_CATEGORIES,
    GlossaryTerm,
    search_glossary,
)
from core_platform.notifier import NotificationManager
from core_platform.paper_broker import PaperBroker
from core_platform.paths import (
    MODELS_DIR,
    NOTIFICATIONS_DIR,
    PAPER_ACCOUNTS_DIR,
    RUNS_DIR,
    SIGNALS_DIR,
    TRACKS_DIR,
)
from core_platform.registry import discover_tracks, track_sort_key

st.set_page_config(
    page_title="newAlphaGPT 个人理财量化指挥台",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===== Modern Clean Fintech Design System CSS =====
st.markdown(
    """
<style>
  :root {
    --bg-canvas: #f4f7fb;
    --bg-card: #ffffff;
    --border-soft: #e2e8f0;
    --text-main: #0f172a;
    --text-muted: #475569;
    --accent-blue: #2563eb;
    --accent-teal: #0f766e;
  }

  .stApp {
    background-color: var(--bg-canvas);
    font-family: "PingFang SC", "Microsoft YaHei", "Segoe UI", system-ui, sans-serif;
  }

  /* Clean sidebar styling */
  section[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid var(--border-soft);
  }
  section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem;
  }

  /* Main content spacing */
  .main .block-container,
  div[data-testid="stMainBlockContainer"] {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    padding-left: 1.8rem;
    padding-right: 1.8rem;
    max-width: 100% !important;
  }

  /* Hero Header Card */
  .hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
    color: #ffffff;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
  }
  .hero-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.2px;
    margin-bottom: 8px;
  }
  .hero-title {
    font-size: 24px;
    font-weight: 700;
    margin: 0 0 6px 0;
    line-height: 1.3;
  }
  .hero-sub {
    font-size: 14px;
    color: rgba(241, 245, 249, 0.92);
    margin: 0;
    line-height: 1.55;
  }

  /* Responsive KPI Cards — NEVER truncates numbers with "..." */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px;
    margin: 10px 0 16px 0;
  }
  .kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    transition: transform 0.12s ease, box-shadow 0.12s ease;
  }
  .kpi-card:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.07);
  }
  .kpi-label {
    font-size: 12.5px;
    color: var(--text-muted);
    font-weight: 600;
    margin-bottom: 6px;
  }
  .kpi-value {
    font-size: 22px;
    font-weight: 800;
    color: var(--text-main);
    line-height: 1.25;
    word-break: break-word;
  }
  .kpi-sub {
    display: inline-block;
    margin-top: 6px;
    font-size: 12px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .tone-good { background: #ecfdf5; color: #047857; }
  .tone-warn { background: #fffbeb; color: #b45309; }
  .tone-bad  { background: #fef2f2; color: #b91c1c; }
  .tone-info { background: #eff6ff; color: #1d4ed8; }
  .tone-neutral { background: #f1f5f9; color: #475569; }

  /* Beginner 3-Step Strip */
  .step-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
    margin: 6px 0 16px 0;
  }
  .step-card {
    background: #ffffff;
    border: 1px solid #dbeafe;
    border-left: 4px solid #2563eb;
    border-radius: 12px;
    padding: 12px 14px;
  }
  .step-title {
    font-size: 13.5px;
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 4px;
  }
  .step-desc {
    font-size: 12.5px;
    color: #475569;
    line-height: 1.5;
  }

  /* Clean Status / Alert Cards */
  .callout-card {
    border-radius: 12px;
    padding: 13px 16px;
    margin: 8px 0 12px 0;
    border: 1px solid transparent;
    line-height: 1.6;
  }
  .callout-good { background: #ecfdf5; border-color: #a7f3d0; color: #065f46; }
  .callout-warn { background: #fffbeb; border-color: #fde68a; color: #92400e; }
  .callout-bad  { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
  .callout-info { background: #eff6ff; border-color: #bfdbfe; color: #1e40af; }
  .callout-title {
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 4px;
  }
  .callout-body {
    font-size: 13px;
  }

  /* Section Card Container */
  .section-title {
    font-size: 17px;
    font-weight: 700;
    color: #0f172a;
    margin: 14px 0 8px 0;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  /* Glossary Card (used inside modal dialog, inline popovers, and glossary page) */
  .gloss-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #2563eb;
    border-radius: 12px;
    padding: 12px 15px;
    margin-bottom: 10px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
  }
  .gloss-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 6px;
  }
  .gloss-term {
    font-size: 15px;
    font-weight: 800;
    color: #0f172a;
  }
  .gloss-cat {
    font-size: 11.5px;
    font-weight: 600;
    background: #eff6ff;
    color: #1d4ed8;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .gloss-short {
    font-size: 13.5px;
    font-weight: 600;
    color: #1e293b;
    margin-bottom: 6px;
    line-height: 1.5;
  }
  .gloss-analogy {
    font-size: 13px;
    color: #475569;
    margin-bottom: 6px;
    line-height: 1.55;
  }
  .gloss-tip {
    font-size: 12.5px;
    color: #065f46;
    background: #ecfdf5;
    border-radius: 8px;
    padding: 7px 10px;
    line-height: 1.5;
  }

  /* Clean Responsive Fintech Table — wraps text & never clips the rightmost column */
  .clean-tbl-wrap {
    width: 100%;
    overflow-x: auto;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    margin: 4px 0 14px 0;
    box-sizing: border-box;
  }
  .clean-tbl-wrap.scrollable-y {
    max-height: 460px;
    overflow-y: auto;
  }
  table.clean-tbl {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 12px;
    line-height: 1.45;
    color: #0f172a;
    font-variant-numeric: tabular-nums;
  }
  table.clean-tbl thead th {
    background: #f8fafc;
    color: #334155;
    font-weight: 700;
    font-size: 11.5px;
    text-align: left;
    padding: 8px 4.5px;
    border-bottom: 1.5px solid #cbd5e1;
    white-space: nowrap;
    vertical-align: bottom;
    line-height: 1.35;
    position: sticky;
    top: 0;
    z-index: 2;
  }
  table.clean-tbl tbody td {
    padding: 7px 4.5px;
    border-bottom: 1px solid #eef2f7;
    vertical-align: top;
    white-space: nowrap;
  }
  table.clean-tbl tbody tr:last-child td {
    border-bottom: none;
  }
  table.clean-tbl tbody tr:nth-child(even) td {
    background: #fbfdff;
  }
  table.clean-tbl tbody tr:hover td {
    background: #eff6ff;
  }
  table.clean-tbl th:first-child,
  table.clean-tbl td:first-child {
    padding-left: 8px;
  }
  table.clean-tbl th:last-child,
  table.clean-tbl td:last-child {
    padding-right: 10px;
  }
  table.clean-tbl td.col-wrap-wide {
    white-space: normal;
    word-break: break-word;
    overflow-wrap: anywhere;
    min-width: 145px;
    max-width: 340px;
  }
  table.clean-tbl td.col-wrap {
    white-space: normal;
    word-break: break-word;
    overflow-wrap: anywhere;
    min-width: 96px;
    max-width: 210px;
  }
  table.clean-tbl td.col-wrap-sm {
    white-space: normal;
    word-break: break-word;
    overflow-wrap: anywhere;
    min-width: 56px;
  }
  table.clean-tbl td.col-code {
    white-space: normal;
    word-break: keep-all;
    overflow-wrap: normal;
    min-width: 68px;
  }
  table.clean-tbl thead th.col-num,
  table.clean-tbl tbody td.col-num {
    text-align: right;
  }

  /* Clean Tabs */
  button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 10px 16px !important;
  }
</style>
""",
    unsafe_allow_html=True,
)


# ===== UI Rendering Helpers =====
def _esc(text: Any) -> str:
    return html.escape(str(text))


def render_hero(pill: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-pill">{_esc(pill)}</div>
          <div class="hero-title">{_esc(title)}</div>
          <p class="hero-sub">{_esc(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


_WRAP_WIDE_COLS = {
    "小白提示", "原因与提醒", "说明与建议", "未入选原因", "建议动作",
    "交易原因", "分年收益", "说明", "备注", "摘要",
}
_WRAP_MED_COLS = {
    "标的名称", "标的 / 替代品名称", "基金名称", "专线名称", "专线", "组合角色",
    "策略名称", "最强基线", "基金", "渠道", "份额费用",
}
_WRAP_SM_COLS = {
    "来源专线", "状态", "动作状态", "部署评级", "熔断状态", "回撤熔断",
    "执行状态", "角色定位", "验证区间", "推荐参考代码", "名称",
}
_NUM_COL_KEYWORDS = (
    "金额", "成交", "余钱", "佣金", "手续费", "现价", "门槛", "份数",
    "配比", "权重", "占比", "收益", "波动", "夏普", "索提诺", "回撤",
    "卡尔玛", "胜率", "换手", "笔数", "得分", "排名", "天数", "买入",
    "卖出", "均价", "市值", "盈亏", "比例", "分位", "倍数", "公式数",
    "均值", "成本", "最新价", "溢价率", "净值", "投入", "参考",
)


def render_clean_table(df: pd.DataFrame, max_height: int | None = None) -> None:
    """Render a full-width, text-wrapping HTML table that never clips the rightmost column."""
    if df is None or df.empty:
        st.caption("暂无可展示的数据。")
        return

    cols = [str(c) for c in df.columns]
    n_cols = len(cols)
    th_classes: list[str] = []
    td_classes: list[str] = []

    for idx, col_name in enumerate(cols):
        is_last = idx == n_cols - 1
        max_len = int(df.iloc[:, idx].map(lambda v: len(str(v)) if pd.notna(v) else 0).max()) if len(df) else 0
        if col_name == "代码":
            td_classes.append("col-code")
            th_classes.append("")
        elif col_name in _WRAP_WIDE_COLS or (is_last and max_len > 10):
            td_classes.append("col-wrap-wide")
            th_classes.append("")
        elif col_name in _WRAP_MED_COLS:
            td_classes.append("col-wrap")
            th_classes.append("")
        elif col_name in _WRAP_SM_COLS:
            td_classes.append("col-wrap-sm")
            th_classes.append("")
        elif any(kw in col_name for kw in _NUM_COL_KEYWORDS):
            td_classes.append("col-num")
            th_classes.append("col-num")
        else:
            td_classes.append("col-wrap-sm" if max_len > 14 else "")
            th_classes.append("")

    use_scroll_y = (max_height is not None) or (len(df) > 15)
    wrap_cls = "clean-tbl-wrap scrollable-y" if use_scroll_y else "clean-tbl-wrap"
    style_attr = f' style="max-height:{int(max_height)}px"' if max_height is not None else ""

    parts: list[str] = [f'<div class="{wrap_cls}"{style_attr}><table class="clean-tbl"><thead><tr>']
    for col_name, tcls in zip(cols, th_classes):
        cls_attr = f' class="{tcls}"' if tcls else ""
        parts.append(f"<th{cls_attr}>{_esc(col_name)}</th>")
    parts.append("</tr></thead><tbody>")

    for row in df.itertuples(index=False, name=None):
        parts.append("<tr>")
        for val, dcls in zip(row, td_classes):
            txt = "—" if (val is None or (isinstance(val, float) and pd.isna(val)) or str(val) == "") else str(val)
            cls_attr = f' class="{dcls}"' if dcls else ""
            parts.append(f"<td{cls_attr}>{_esc(txt)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_kpi_row(cards: list[dict[str, str]]) -> None:
    parts = ['<div class="kpi-grid">']
    for c in cards:
        tone = c.get("tone", "neutral")
        sub_html = f'<div class="kpi-sub tone-{tone}">{_esc(c["sub"])}</div>' if c.get("sub") else ""
        parts.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{_esc(c["label"])}</div>'
            f'<div class="kpi-value">{_esc(c["value"])}</div>'
            f"{sub_html}"
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _fmt_bold_safe(txt: Any) -> str:
    safe = html.escape(str(txt))
    parts = safe.split("**")
    return "".join(f"<strong>{p}</strong>" if idx % 2 == 1 else p for idx, p in enumerate(parts))


def render_callout(level: str, title: str, body: str) -> None:
    cls_map = {"success": "callout-good", "good": "callout-good", "warning": "callout-warn", "error": "callout-bad", "info": "callout-info"}
    cls = cls_map.get(level, "callout-info")
    st.markdown(
        f"""
        <div class="callout-card {cls}">
          <div class="callout-title">{_fmt_bold_safe(title)}</div>
          <div class="callout-body">{_fmt_bold_safe(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_glossary_card_html(item: GlossaryTerm) -> str:
    return (
        f'<div class="gloss-card">'
        f'  <div class="gloss-head">'
        f'    <span class="gloss-term">📘 {_esc(item.term)}</span>'
        f'    <span class="gloss-cat">{_esc(item.category)}</span>'
        f"  </div>"
        f'  <div class="gloss-short">📌 一句话秒懂：{_fmt_bold_safe(item.short)}</div>'
        f'  <div class="gloss-analogy">💡 大白话比喻：{_fmt_bold_safe(item.analogy)}</div>'
        f'  <div class="gloss-tip">✅ 小白怎么用：{_fmt_bold_safe(item.action_tip)}</div>'
        f"</div>"
    )


@st.dialog("📖 小白大白话金融词典（随时查不懂的词）", width="large")
def open_glossary_dialog() -> None:
    st.caption("完全不懂金融和量化也没关系！输入任意看不懂的词（例如：免五、整手、夏普、QDII、回撤、C类），秒看生活大白话解释。")
    q = st.text_input("🔍 搜索金融名词", placeholder="试试输入：免五 / 整手 / 溢价 / 夏普 / 回撤 / C类 / 强赎 ...", key="dlg_gloss_q")
    cat_choices = ["全部", *GLOSSARY_CATEGORIES]
    sel_cat = st.pills("按分类筛选", cat_choices, default="全部", key="dlg_gloss_cat")
    hits = search_glossary(q, category=sel_cat or "全部")
    st.caption(f"共找到 **{len(hits)}** 个词条")
    if not hits:
        st.info("没搜到完全匹配的词条，换个简短关键词试试（如「佣金」「回撤」「基金」「均线」）。")
        return
    st.markdown("".join(_render_glossary_card_html(t) for t in hits), unsafe_allow_html=True)


def style_plotly(fig: go.Figure, height: int = 380, bottom_margin: int = 72) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(y=0.96, yanchor="top", x=0.01, xanchor="left", font=dict(size=14, color="#0f172a")),
        margin=dict(l=20, r=20, t=52, b=bottom_margin),
        paper_bgcolor="rgba(255,255,255,1)",
        plot_bgcolor="rgba(248,250,252,0.7)",
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=12)),
        font=dict(family="PingFang SC, Microsoft YaHei, sans-serif", size=12, color="#1e293b"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e2e8f0", gridwidth=1)
    fig.update_yaxes(showgrid=True, gridcolor="#e2e8f0", gridwidth=1)
    return fig


def _format_order_df(orders: list[dict[str, Any]], currency: str = "CNY", show_source: bool = False) -> pd.DataFrame:
    sym = "$" if currency == "USD" else "¥"
    formatted = []
    for o in orders:
        row: dict[str, Any] = {
            "代码": o["代码"],
            "标的名称": o["名称"],
        }
        if show_source:
            row["来源专线"] = o.get("来源专线", "—")
        row.update({
            "目标配比": f"{o['目标权重']:.1%}",
            "计划金额": f"{sym}{o['目标金额']:,.0f}",
            "参考现价": f"{sym}{o['参考现价']:.3f}",
            "每手门槛": f"{sym}{o['每手成本']:,.0f}",
            "可买份数": f"{o['可买份数']:,}",
            "实际成交": f"{sym}{o['实际成交额']:,.0f}",
            "碎股余钱": f"{sym}{o['碎股余钱']:,.0f}",
            "本次佣金": f"{sym}{o['单笔佣金']:.2f}",
            "状态": o["执行状态"],
            "小白提示": o["小白备注"] or "—",
        })
        formatted.append(row)
    return pd.DataFrame(formatted)


def _format_alipay_df(orders: list[dict[str, Any]]) -> pd.DataFrame:
    formatted = []
    for o in orders:
        row: dict[str, Any] = {
            "角色定位": o["角色定位"],
            "推荐参考代码": o["基金代码"],
            "基金名称": o["基金名称"],
            "目标配比": f"{o['目标配比']:.0%}",
            "底仓建议投入": f"¥{o['底仓建议金额(元)']:,.0f}",
            "申购/满30天赎回费": o["申购/满30天赎回费"],
            "近1年估值分位": o["估值分位参考"],
            "本期定投倍数": o["本期定投倍数"],
            "每月定投参考": f"¥{o['每月定投参考(元)']:,.0f}",
        }
        if "来源专线" in o:
            row["来源专线"] = o["来源专线"]
        formatted.append(row)
    return pd.DataFrame(formatted)


def _format_candidates_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    formatted = []
    for c in rows:
        prem = c.get("premium_rate")
        st_raw = str(c.get("risk_status", "")).upper()
        st_cn = "✅ 合格" if st_raw == "PASS" else ("🚫 已拦截" if st_raw == "BLOCKED" else st_raw)
        formatted.append({
            "代码": c.get("code", ""),
            "名称": c.get("name", ""),
            "分类": c.get("category", ""),
            "排名": c.get("rank", ""),
            "综合得分": round(float(c.get("score", 0.0)), 4) if c.get("score") is not None else "—",
            "最新价": round(float(c.get("raw_close", 0.0)), 3) if c.get("raw_close") is not None else "—",
            "溢价率": f"{float(prem):+.2%}" if prem is not None else "—",
            "风控状态": st_cn,
            "说明与建议": c.get("note", "") or "—",
        })
    return pd.DataFrame(formatted)


def _format_metrics_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    formatted = []
    for m in rows:
        yr = m.get("yearly_returns") or {}
        yr_str = " / ".join(f"{k}:{float(v):+.1%}" for k, v in sorted(yr.items())) if isinstance(yr, dict) and yr else "—"
        formatted.append({
            "策略名称": m.get("label", ""),
            "开始日期": m.get("start_date", ""),
            "结束日期": m.get("end_date", ""),
            "交易天数": m.get("days", ""),
            "总收益": f"{float(m.get('total_return', 0.0)):+.2%}",
            "年化收益": f"{float(m.get('ann_return', 0.0)):+.2%}",
            "年化波动": f"{float(m.get('ann_vol', 0.0)):.2%}",
            "夏普比率": round(float(m.get("sharpe", 0.0)), 3),
            "索提诺": round(float(m.get("sortino", 0.0)), 3),
            "最大回撤": f"{float(m.get('max_drawdown', 0.0)):.2%}",
            "卡尔玛": round(float(m.get("calmar", 0.0)), 3),
            "日胜率": f"{float(m.get('daily_win_rate', 0.0)):.1%}",
            "年化换手": f"{float(m.get('ann_turnover', 0.0)):.1f}x",
            "单品最高占比": f"{float(m.get('dominance_ratio', 0.0)):.1%}",
            "成交笔数": m.get("total_trades", 0),
            "分年收益": yr_str,
        })
    return pd.DataFrame(formatted)


def _format_folds_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    formatted = []
    for r in rows:
        item: dict[str, Any] = {
            "验证折次": r.get("name", ""),
            "验证区间": r.get("val_range", ""),
            "AI 收益": f"{float(r.get('ai_return', 0.0)):+.2%}",
            "AI 夏普": round(float(r.get("ai_sharpe", 0.0)), 3),
            "AI 换手": f"{float(r.get('ai_turnover', 0.0)):.1f}x",
        }
        if "bl_return" in r:
            item["基线收益"] = f"{float(r.get('bl_return', 0.0)):+.2%}"
        if "bl_sharpe" in r:
            item["基线夏普"] = round(float(r.get("bl_sharpe", 0.0)), 3)
        formatted.append(item)
    return pd.DataFrame(formatted)


def _format_seeds_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    formatted = []
    for r in rows:
        item: dict[str, Any] = {
            "随机种子": r.get("seed", ""),
            "滚动综合分": round(float(r.get("wf_score", 0.0)), 3) if r.get("wf_score") is not None else "—",
            "验证夏普": round(float(r.get("val_sharpe", 0.0)), 3) if r.get("val_sharpe") is not None else "—",
            "入选公式数": r.get("ensemble_size", "—"),
        }
        if "test_return" in r:
            item["盲测收益"] = f"{float(r['test_return']):+.2%}"
        formatted.append(item)
    return pd.DataFrame(formatted)


def _format_positions_df(rows: list[dict[str, Any]], cur_sym: str = "¥") -> pd.DataFrame:
    formatted = []
    for p in rows:
        formatted.append({
            "代码": p.get("code", ""),
            "名称": p.get("name", ""),
            "持仓份数": f"{int(p.get('shares', 0)):,}",
            "成本均价": f"{cur_sym}{float(p.get('avg_cost', 0.0)):.3f}",
            "最新价": f"{cur_sym}{float(p.get('last_price', 0.0)):.3f}",
            "当前市值": f"{cur_sym}{float(p.get('market_value', 0.0)):,.2f}",
            "浮动盈亏": f"{cur_sym}{float(p.get('unrealized_pnl', 0.0)):+,.2f}",
            "盈亏比例": f"{float(p.get('unrealized_pnl_pct', 0.0)):+.2%}",
            "建仓日期": p.get("entry_date", "—"),
        })
    return pd.DataFrame(formatted)


def _format_trades_df(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {
        "signal_date": "信号日期",
        "exec_date": "成交日期",
        "side": "买卖方向",
        "code": "代码",
        "name": "名称",
        "exec_price": "成交价",
        "shares": "成交份数",
        "gross_amount": "成交金额",
        "fee": "手续费",
        "target_weight": "目标仓位",
        "reason": "交易原因",
    }
    ordered = [c for c in col_map if c in df.columns] + [c for c in df.columns if c not in col_map]
    out = df[ordered].copy()
    if "side" in out.columns:
        out["side"] = out["side"].map(lambda x: "🟢 买入" if str(x).upper() == "BUY" else ("🔴 卖出" if str(x).upper() == "SELL" else str(x)))
    if "target_weight" in out.columns:
        out["target_weight"] = out["target_weight"].map(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
    return out.rename(columns=col_map)


def render_holdings_checkup_panel(
    scope_key: str,
    sig: dict[str, Any],
    cur_sym: str = "¥",
    default_m5: bool = False,
) -> None:
    """Reusable 'My Real Holdings -> Sell / Buy / Hold?' advisor panel (local JSON persistence)."""
    rows_key = f"uh_rows_{scope_key}"
    cash_key = f"uh_cash_{scope_key}"
    ver_key = f"uh_ver_{scope_key}"

    if rows_key not in st.session_state:
        saved = load_user_holdings(scope_key)
        st.session_state[rows_key] = saved["holdings"]
        st.session_state[cash_key] = float(saved["available_cash"])
        st.session_state[ver_key] = 0

    cand_list = sig.get("candidate_scores") or []
    cand_codes = [str(c["code"]) for c in cand_list if c.get("code")]
    rules = sig.get("market_rules") or {}
    currency = str((sig.get("metadata") or {}).get("currency", "CNY"))
    is_otc = (str(sig.get("track_id", "")) in ("fund_dca", "starter_alipay_1_5w")) or (int(rules.get("lot_size", 100)) == 1 and currency == "CNY")

    st.markdown('<div class="section-title">🩺 我的真实持仓体检 · 今天该卖 / 该买 / 还是躺平？</div>', unsafe_allow_html=True)
    st.caption(f"填入你**真实账户**里的持仓金额和买入日期（只保存在你本地电脑 `outputs/user_holdings/`，不会上传、不会自动下单）。参考快照日：`{sig.get('signal_date', '—')}`")

    btn1, btn2, btn3 = st.columns([2.2, 1.8, 1.0])
    with btn1:
        if st.button("✨ 填入本方案示例持仓（点我快速体验）", key=f"btn_sample_{scope_key}", width="stretch"):
            tw = {str(k): float(v) for k, v in (sig.get("target_weights") or {}).items() if float(v) > 1e-4}
            sample_rows: list[dict[str, Any]] = []
            tot_demo = 30000.0 if is_otc else 100000.0
            sorted_tw = sorted(tw.items(), key=lambda kv: kv[1], reverse=True)
            for idx_s, (code, wt) in enumerate(sorted_tw[:3]):
                # Slightly overweight #1 and keep #2 within tolerance so user immediately sees Hold + Rebalance/Buy!
                mult = 1.25 if idx_s == 0 else (0.95 if idx_s == 1 else 0.70)
                sample_rows.append({"code": code, "value": round(tot_demo * wt * mult, -1), "buy_date": "2026-06-01"})
            # Add one non-target candidate as a demo sell trigger if available
            extra_c = next((c for c in cand_codes if c not in tw), None)
            if extra_c:
                sample_rows.append({"code": extra_c, "value": round(tot_demo * 0.12, -1), "buy_date": "2026-12-20" if is_otc else "2026-11-01"})
            st.session_state[rows_key] = sample_rows
            st.session_state[cash_key] = round(tot_demo * 0.10, -1)
            st.session_state[ver_key] += 1
            st.rerun()

    saved_hint = st.empty()
    with btn3:
        if st.button("🧹 清空", key=f"btn_clear_{scope_key}", width="stretch"):
            st.session_state[rows_key] = []
            st.session_state[cash_key] = 0.0
            st.session_state[ver_key] += 1
            save_user_holdings(scope_key, [], 0.0)
            st.rerun()

    with st.container(border=True):
        init_df = pd.DataFrame(st.session_state[rows_key] or [{"code": "", "value": 0.0, "buy_date": ""}])
        edited_df = st.data_editor(
            init_df,
            key=f"uh_ed_{scope_key}_{st.session_state[ver_key]}",
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "code": st.column_config.TextColumn("标的代码", help="如 510300.SH、007467.OF；也可以填池外的代码做清仓体检"),
                "value": st.column_config.NumberColumn(f"当前持有金额 ({cur_sym})", min_value=0.0, step=1000.0, format="%.2f"),
                "buy_date": st.column_config.TextColumn("买入日期(选填)", help="格式 YYYY-MM-DD，如 2026-10-01；用于检查 T+1 / 基金 7天1.5%罚费 / 30天锁定期 / A类1年赎回费"),
            },
        )
        if cand_codes:
            st.caption("本方案常用代码参考：" + "、".join(f"`{c}`" for c in cand_codes[:10]) + (" 等" if len(cand_codes) > 10 else ""))

        ctrl_a, ctrl_b, ctrl_c = st.columns([2.0, 1.4, 1.4], vertical_alignment="center")
        with ctrl_a:
            avail_cash = st.number_input(
                f"💵 账上闲置可用现金 ({cur_sym})",
                min_value=0.0, max_value=10_000_000.0,
                value=float(st.session_state[cash_key]),
                step=1000.0,
                key=f"uh_cash_in_{scope_key}_{st.session_state[ver_key]}",
                help="还没买进基金/ETF、准备跟着本次方案一起调配的现金",
            )
        with ctrl_b:
            drift_pct = st.slider("容忍偏差带 (%)", min_value=2, max_value=15, value=5, step=1, key=f"uh_drift_{scope_key}", help="实际占比和目标占比差不到这个比例时，建议躺平省手续费")
        with ctrl_c:
            m5_flag = st.toggle(
                "已开通「免五」" if currency == "CNY" else "美股免最低费",
                value=default_m5,
                disabled=is_otc,
                key=f"uh_m5_{scope_key}",
            )

    clean_rows = []
    for _, r in edited_df.iterrows():
        c_str = str(r.get("code") or "").strip().upper()
        if not c_str or c_str == "NAN":
            continue
        try:
            v_num = float(r.get("value") or 0.0)
        except Exception:
            v_num = 0.0
        bd_str = str(r.get("buy_date") or "").strip()
        if bd_str.upper() in ("NAN", "NONE"):
            bd_str = ""
        if v_num > 0:
            clean_rows.append({"code": c_str, "value": round(v_num, 2), "buy_date": bd_str})

    with btn2:
        if st.button("💾 保存我的持仓到本地", key=f"btn_save_{scope_key}", type="primary", width="stretch"):
            st.session_state[rows_key] = clean_rows
            st.session_state[cash_key] = float(avail_cash)
            save_user_holdings(scope_key, clean_rows, float(avail_cash))
            saved_hint.success("✅ 已保存到本地，下次打开自动读取！")

    plan = evaluate_holdings_action_plan(
        sig,
        clean_rows,
        available_cash=float(avail_cash),
        drift_threshold=drift_pct / 100.0,
        m5_waived=bool(m5_flag),
    )

    render_callout(plan["overall_level"], plan["overall_title"], plan["overall_summary"])

    if plan["overall_action"] != "EMPTY":
        render_kpi_row([
            {"label": "持仓+现金总资产", "value": f"{cur_sym}{plan['total_equity']:,.0f}", "sub": f"现金 {cur_sym}{plan['available_cash']:,.0f}", "tone": "info"},
            {"label": "建议卖出总额", "value": f"{cur_sym}{plan['est_sell_total']:,.0f}", "sub": f"可执行 {plan['actionable_sell_count']} 项 · 暂缓 {plan['deferred_sell_count']} 项", "tone": "bad" if plan["actionable_sell_count"] > 0 else ("warn" if plan["deferred_sell_count"] > 0 else "neutral")},
            {"label": "建议买入总额", "value": f"{cur_sym}{plan['est_buy_total']:,.0f}", "sub": f"可执行 {plan['actionable_buy_count']} 项", "tone": "good" if plan["actionable_buy_count"] > 0 else "neutral"},
            {"label": "预估总手续费", "value": f"{cur_sym}{plan['est_total_fee']:,.2f}", "sub": f"另有 {plan['hold_count']} 项安心躺平", "tone": "neutral"},
        ])

        if plan["sells"]:
            st.markdown('<div class="section-title">🔴 今天建议卖出 / 减仓（含锁定期与赎回费提醒）</div>', unsafe_allow_html=True)
            sell_df = pd.DataFrame([{
                "代码": x["code"],
                "名称": x["name"],
                "当前金额": f"{cur_sym}{x['cur_value']:,.0f}",
                "当前占比": f"{x['cur_weight']:.1%}",
                "目标占比": f"{x['target_weight']:.1%}",
                "建议卖出": f"{cur_sym}{x['sell_amt']:,.0f}",
                "预估手续费": f"{cur_sym}{x['est_fee']:.2f}",
                "动作状态": x["action_status"],
                "原因与提醒": x["reason"],
            } for x in plan["sells"]])
            render_clean_table(sell_df)

        if plan["buys"]:
            st.markdown('<div class="section-title">🟢 今天建议买入 / 加仓</div>', unsafe_allow_html=True)
            buy_df = pd.DataFrame([{
                "代码": x["code"],
                "名称": x["name"],
                "当前占比": f"{x['cur_weight']:.1%}",
                "目标占比": f"{x['target_weight']:.1%}",
                "建议买入": f"{cur_sym}{x['buy_amt']:,.0f}",
                "参考份数": f"{x['buy_shares']:,}" if x["buy_shares"] > 0 else "按金额申购",
                "预估手续费": f"{cur_sym}{x['est_fee']:.2f}",
                "动作状态": x["action_status"],
                "原因与提醒": x["reason"],
            } for x in plan["buys"]])
            render_clean_table(buy_df)

        if plan["holds"]:
            st.markdown('<div class="section-title">⚪ 继续拿着不动（安心躺平）</div>', unsafe_allow_html=True)
            hold_df = pd.DataFrame([{
                "代码": x["code"],
                "名称": x["name"],
                "当前金额": f"{cur_sym}{x['cur_value']:,.0f}",
                "当前占比": f"{x['cur_weight']:.1%}",
                "目标占比": f"{x['target_weight']:.1%}",
                "动作状态": x["action_status"],
                "原因与提醒": x["reason"],
            } for x in plan["holds"]])
            render_clean_table(hold_df)


# ===== Cached Data Loading (avoids re-reading 45+ YAML/JSON/CSV files on every UI click) =====
broker = PaperBroker(base_dir=PAPER_ACCOUNTS_DIR)
notifier = NotificationManager(archive_dir=NOTIFICATIONS_DIR)


def _find_latest_run_dir(track_id: str) -> Path | None:
    dep_path = MODELS_DIR / track_id / "deployed_ensemble.json"
    if dep_path.exists():
        try:
            rid = json.loads(dep_path.read_text(encoding="utf-8")).get("run_id")
            if rid:
                d = RUNS_DIR / rid
                if (d / "run_meta.json").exists():
                    return d
        except Exception:
            pass
    if not RUNS_DIR.exists():
        return None
    for d in sorted([p for p in RUNS_DIR.iterdir() if p.is_dir() and f"_{track_id}_" in p.name], reverse=True):
        if (d / "run_meta.json").exists():
            return d
    return None


@st.cache_data(ttl=60, show_spinner=False)
def _load_dashboard_snapshot_bundle() -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, dict[str, Any]],
    dict[str, str],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    track_map = discover_tracks(TRACKS_DIR)
    track_names: dict[str, str] = {}
    track_currencies: dict[str, str] = {}
    all_signals: dict[str, dict[str, Any]] = {}
    all_run_dirs: dict[str, str] = {}
    all_run_metas: dict[str, dict[str, Any]] = {}
    all_metrics_summary: dict[str, dict[str, Any]] = {}
    all_audits: dict[str, dict[str, Any]] = {}
    all_test_metrics: dict[str, dict[str, Any]] = {}

    for tid, entry in track_map.items():
        track_names[tid] = entry.track_name
        sig_path = SIGNALS_DIR / f"{tid}_latest.json"
        if sig_path.exists():
            sig = json.loads(sig_path.read_text(encoding="utf-8"))
            all_signals[tid] = sig
        else:
            sig = None

        if sig and isinstance(sig.get("metadata"), dict) and sig["metadata"].get("currency"):
            track_currencies[tid] = str(sig["metadata"]["currency"])
        else:
            cfg = entry.load_config()
            track_currencies[tid] = str((cfg.get("rules") or {}).get("currency", "CNY"))

        rdir = _find_latest_run_dir(tid)
        if rdir is None:
            continue
        all_run_dirs[tid] = str(rdir)
        all_run_metas[tid] = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
        ms_path = rdir / "metrics_summary.json"
        if ms_path.exists():
            ms = json.loads(ms_path.read_text(encoding="utf-8"))
            all_metrics_summary[tid] = ms
            if ms.get("test"):
                all_test_metrics[tid] = ms["test"][0]
        au_path = rdir / "audit_checks.json"
        if au_path.exists():
            all_audits[tid] = json.loads(au_path.read_text(encoding="utf-8"))

    return (
        track_names,
        track_currencies,
        all_signals,
        all_run_dirs,
        all_run_metas,
        all_metrics_summary,
        all_audits,
        all_test_metrics,
    )


@st.cache_data(ttl=60, show_spinner=False)
def _load_cb_status_cached(warn_dd: float, halt_dd: float) -> dict[str, Any]:
    return evaluate_drawdown_circuit_breaker(
        tracks=discover_tracks(TRACKS_DIR),
        runs_dir=RUNS_DIR,
        paper_dir=PAPER_ACCOUNTS_DIR,
        warn_dd=warn_dd,
        halt_dd=halt_dd,
    )


@st.cache_data(ttl=60, show_spinner=False)
def _load_track_run_artifacts(run_dir_str: str) -> tuple[pd.DataFrame | None, list[dict[str, Any]], pd.DataFrame | None, int]:
    rdir = Path(run_dir_str)
    nav_path = rdir / "daily_nav.csv"
    nav_df = pd.read_csv(nav_path) if nav_path.exists() else None
    fo_path = rdir / "ensemble_formulas.json"
    formulas = json.loads(fo_path.read_text(encoding="utf-8")) if fo_path.exists() else []
    tr_path = rdir / "trade_ledger.csv"
    if tr_path.exists() and tr_path.stat().st_size > 10:
        tdf = pd.read_csv(tr_path)
        total_trades = len(tdf)
        trades_tail = tdf.tail(200).copy()
    else:
        total_trades = 0
        trades_tail = None
    return nav_df, formulas, trades_tail, total_trades


(
    track_names,
    track_currencies,
    all_signals,
    all_run_dirs,
    all_run_metas,
    all_metrics_summary,
    all_audits,
    all_test_metrics,
) = _load_dashboard_snapshot_bundle()


# ===== Sidebar Navigation & Global Glossary Modal Button =====
st.sidebar.markdown("## 🧭 newAlphaGPT 理财台")
st.sidebar.caption("零基础友好版 · 9 条独立专线 + 大白话词典")

# Prominent 1-click Glossary Modal Launcher available from ANY page
if st.sidebar.button("📖 打开大白话金融词典（点我查词）", type="primary", width="stretch"):
    open_glossary_dialog()

st.sidebar.markdown("---")
st.sidebar.markdown("**🛡️ 回撤熔断警戒线**", help="当某条专线从近期最高点跌破黄灯/红灯比例时，系统会自动亮灯提醒停止加仓或避险。")
warn_dd_pct = st.sidebar.slider("🟡 黄灯预警回撤 (%)", min_value=3, max_value=15, value=8, step=1, help="超过此跌幅亮黄灯，提醒暂停主动加仓（债券/全天候自动收紧至 4%）")
halt_dd_pct = st.sidebar.slider("🔴 红灯熔断回撤 (%)", min_value=6, max_value=25, value=15, step=1, help="超过此跌幅亮红灯，提醒立即停止追加并优先避险复盘（债券/全天候自动收紧至 8%）")
if halt_dd_pct <= warn_dd_pct:
    halt_dd_pct = warn_dd_pct + 3

cb_status = _load_cb_status_cached(warn_dd_pct / 100.0, halt_dd_pct / 100.0)
cb_by_track = {item["track_id"]: item for item in cb_status["items"]}

sorted_track_ids = sorted(track_names.keys(), key=lambda tid: track_sort_key(track_names[tid], tid))

st.sidebar.markdown("---")
options = ["多专线总览"] + sorted_track_ids
label_map = {
    "多专线总览": "🌐 9 大专线体检总览",
}
for _k in sorted_track_ids:
    _dot = "🟢"
    if _k in cb_by_track:
        _st = cb_by_track[_k]["status"]
        _dot = "🔴" if _st == "RED_HALT" else ("🟡" if _st == "YELLOW_WARN" else "🟢")
    label_map[_k] = f"{_dot} {track_names[_k]}"

selected = st.sidebar.selectbox(
    "切换页面 / 查看单条专线",
    options,
    index=None,
    placeholder="当前：自适应推荐首页（点此切换）",
    format_func=lambda x: label_map.get(x, x),
    help="每次打开或刷新浏览器默认回到「自适应推荐首页」；这里按「总览 → 方案1A~5B」排列。",
)
st.sidebar.caption("💡 刷新页面可随时回到「自适应推荐首页」")

st.sidebar.markdown("---")
ext_chs = notifier.configured_external_channels()
st.sidebar.caption(f"📨 推送状态：{'已接 ' + ', '.join(ext_chs) if ext_chs else '本地归档预览（未接外部推送）'}")
if st.sidebar.button("🔄 重新读取本地最新数据", width="stretch"):
    st.cache_data.clear()
    st.rerun()


def _render_circuit_breaker_banner() -> None:
    lvl = "error" if cb_status["overall_status"] == "RED_HALT" else ("warning" if cb_status["overall_status"] == "YELLOW_WARN" else "success")
    render_callout(
        lvl,
        f"🛡️ 全盘回撤熔断巡检：{cb_status['overall_badge']}（黄灯 {cb_status['warn_count']} 条 · 红灯 {cb_status['halt_count']} 条）",
        f"{cb_status['overall_message']}（小提醒：亮红灯的专线只作研究观察，新手优先用「全天候 + 全球大类 / 支付宝全C类」即可）",
    )


def _render_alerts(alerts: list[dict[str, str]]) -> None:
    for al in alerts:
        render_callout(al["level"], f"[{al['tag']}] {al['title']}", al["detail"])


# ==============================================================================
# DEFAULT LANDING VIEW: ADAPTIVE MULTI-TRACK PORTFOLIO RECOMMENDER (not in dropdown)
# ==============================================================================
if selected is None:
    render_hero(
        "🧭 多专线自适应推荐首页 · 离线可溯源验证版",
        "不设死方案一 / 方案二，填本金自动综合配比",
        "只需输入你准备投入的真实金额、账户类型和风险偏好，系统会自动从全部 9 条专线中筛掉门控未过或红灯熔断的专线，再融合绿灯专线生成唯一一份合并操作清单。",
    )

    st.markdown(
        """
        <div class="step-grid">
          <div class="step-card">
            <div class="step-title">第 1 步 · 填本金 & 选账户</div>
            <div class="step-desc">点快捷档位或直接输入 ¥1,000 ~ ¥500 万，选股票账户还是仅支付宝。</div>
          </div>
          <div class="step-card">
            <div class="step-title">第 2 步 · 自动筛选与动态配比</div>
            <div class="step-desc">系统按资金规模、风险偏好、夏普/回撤及熔断状态自动分配多条绿灯专线。</div>
          </div>
          <div class="step-card">
            <div class="step-title">第 3 步 · 一张清单执行 + 持仓体检</div>
            <div class="step-desc">自动合并重复 ETF 并标注来源专线；切到「持仓体检」就能看该买、该卖还是躺平。</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_circuit_breaker_banner()

    # === Unified Adaptive Controls ===
    _CAP_PRESETS: dict[str, int] = {
        "1万": 10_000,
        "3万": 30_000,
        "5万": 50_000,
        "10万": 100_000,
        "30万": 300_000,
        "100万": 1_000_000,
    }
    _RISK_OPTIONS: dict[str, str] = {
        "conservative": "🛡️ 稳健保守",
        "balanced": "⚖️ 均衡推荐",
        "aggressive": "🚀 积极进取",
    }

    if "adap_cap_val" not in st.session_state:
        st.session_state["adap_cap_val"] = 50_000
        st.session_state["adap_cap_ver"] = 0
        st.session_state["adap_sub_ver"] = 0
        st.session_state["adap_last_sub_def"] = True
        st.session_state["adap_c_ver"] = 0
        st.session_state["adap_last_c_def"] = False

    with st.container(border=True):
        top_ctrl1, top_ctrl2 = st.columns([2.1, 1.9], vertical_alignment="center")
        with top_ctrl1:
            cur_cap = int(st.session_state["adap_cap_val"])
            preset_default = next((k for k, v in _CAP_PRESETS.items() if v == cur_cap), None)
            picked_pill = st.pills(
                "⚡ 快捷资产档位（点一下快速切换）",
                list(_CAP_PRESETS.keys()),
                default=preset_default,
                key=f"adap_cap_pill_{st.session_state['adap_cap_ver']}",
            )
            if picked_pill is not None and _CAP_PRESETS[picked_pill] != cur_cap:
                st.session_state["adap_cap_val"] = _CAP_PRESETS[picked_pill]
                st.session_state["adap_cap_ver"] += 1
                st.rerun()

            typed_cap = st.number_input(
                "💰 输入你的真实计划投入总额（元）",
                min_value=1_000,
                max_value=5_000_000,
                value=cur_cap,
                step=5_000 if cur_cap < 100_000 else 10_000,
                key=f"adap_cap_num_{st.session_state['adap_cap_ver']}",
                help="支持 ¥1,000 ~ ¥5,000,000 任意金额；系统会随金额平滑调整各专线权重与低单价替代建议。",
            )
            if int(typed_cap) != cur_cap:
                st.session_state["adap_cap_val"] = int(typed_cap)
                st.session_state["adap_cap_ver"] += 1
                st.rerun()

        with top_ctrl2:
            ch_label = st.radio(
                "🏦 你用什么账户买？",
                ["stock_cn", "alipay_only"],
                format_func=lambda k: "🏦 股票 / ETF 账户（多专线自适应）" if k == "stock_cn" else "📱 仅支付宝 / 场外基金（1元起投）",
                horizontal=False,
                key="adap_channel",
            )
            risk_key = st.radio(
                "🎚️ 你的风险承受偏好",
                list(_RISK_OPTIONS.keys()),
                format_func=lambda k: _RISK_OPTIONS[k],
                index=1,
                horizontal=True,
                key="adap_risk",
            )

        # Smart toggle defaults that auto-refresh only when capital crosses key thresholds
        eff_sub_def = cur_cap < 300_000
        if eff_sub_def != st.session_state["adap_last_sub_def"]:
            st.session_state["adap_last_sub_def"] = eff_sub_def
            st.session_state["adap_sub_ver"] += 1

        eff_c_def = (ch_label == "alipay_only") and (cur_cap < 50_000)
        if eff_c_def != st.session_state["adap_last_c_def"]:
            st.session_state["adap_last_c_def"] = eff_c_def
            st.session_state["adap_c_ver"] += 1

        if ch_label == "stock_cn":
            tg1, tg2, tg3 = st.columns([1.4, 2.0, 1.8], vertical_alignment="center")
            with tg1:
                m5_flag = st.toggle(
                    "券商已开通「免五」",
                    value=False,
                    key="adap_m5",
                    help="【免五】指免除每笔最低 5 元佣金起步价；不确定就保持关闭，按最保守情况测算。",
                )
            with tg2:
                sub_flag = st.toggle(
                    "高价债/货基 ETF 用低单价替代（<30万默认开）",
                    value=eff_sub_def,
                    key=f"adap_sub_{st.session_state['adap_sub_ver']}",
                    help="511260/511880 单手超 1 万元，小资金容易剩碎钱；打开后自动换成 1 元起购的等价场外 C 类债基 / 现金宝。",
                )
            with tg3:
                usd_flag = st.toggle(
                    "含海外美元账户（方案5A）",
                    value=False,
                    key="adap_usd",
                    help="仅当你已开通美元/港币跨境券商账户时打开；默认仅纳入人民币境内可买绿灯专线。",
                )
            c_flag = False
        else:
            tg1, tg2 = st.columns([2.2, 2.8], vertical_alignment="center")
            with tg1:
                c_flag = st.toggle(
                    "优先全 C 类零申购费（<5万默认开）",
                    value=eff_c_def,
                    key=f"adap_c_{st.session_state['adap_c_ver']}",
                    help="将 A 类份额自动映射为同标的 C 类份额（0 申购费、满 30 天 0 赎回费）；打算拿满 1 年以上可关掉省管理费。",
                )
            with tg2:
                st.caption("💡 仅支付宝模式下无「免五」和「100份整手」限制，全程 1 元起投、资金利用率 100%。")
            m5_flag = True
            sub_flag = False
            usd_flag = False

    adaptive = build_adaptive_portfolio(
        signals_by_track=all_signals,
        metrics_by_track=all_test_metrics,
        cb_by_track=cb_by_track,
        capital=float(cur_cap),
        channel=str(ch_label),
        risk_profile=str(risk_key),
        m5_waived=bool(m5_flag),
        use_low_price_sub=bool(sub_flag) if ch_label == "stock_cn" else None,
        prefer_c_class=bool(c_flag) if ch_label == "alipay_only" else None,
        include_overseas_usd=bool(usd_flag),
    )

    tab_rec, tab_check = st.tabs([
        "🧭 自适应智能推荐清单",
        "🩺 我的持仓体检（买/卖/躺平）",
    ])

    with tab_rec:
        st.markdown(
            f'<div class="section-title">🎯 ¥{adaptive["capital"]:,.0f} 动态多专线综合方案（{_esc(_RISK_OPTIONS[adaptive["risk_profile"]])}）</div>',
            unsafe_allow_html=True,
        )

        if adaptive["alerts"]:
            _render_alerts(adaptive["alerts"][:2])

        plan_a = adaptive["plan"]
        sel_tracks = adaptive["selected_tracks"]
        mix_desc = " + ".join(f"{x['short_tag']} {x['weight']:.0%}" for x in sel_tracks) if sel_tracks else "暂无入选专线"
        render_callout(
            plan_a["verdict_level"],
            f"本次自动配比：{mix_desc}（信号快照日：{adaptive['signal_date']}）",
            plan_a["verdict_text"],
        )

        util_tone = "good" if plan_a["cash_utilization"] >= 0.90 else ("warn" if plan_a["cash_utilization"] >= 0.78 else "bad")
        if ch_label == "alipay_only":
            fee_kpi = {
                "label": "本次买入申购费",
                "value": f"¥{plan_a['single_rebal_fee']:.2f}",
                "sub": "全 C 类零申购费" if adaptive["prefer_c_class"] else "A/C 混合长拿底仓",
                "tone": "good" if plan_a["single_rebal_fee"] <= 0.01 else "info",
            }
        else:
            m5_tone = "good" if plan_a["extra_m5_drag_pct"] <= 0.003 else ("warn" if plan_a["extra_m5_drag_pct"] <= 0.012 else "bad")
            fee_kpi = {
                "label": "本次建仓佣金",
                "value": f"¥{plan_a['single_rebal_fee']:.2f}",
                "sub": "已享免五低费" if m5_flag else f"含5元起步多花 ¥{plan_a['single_m5_extra']:.2f}",
                "tone": "good" if m5_flag else m5_tone,
            }

        render_kpi_row([
            {
                "label": "自动入选专线",
                "value": f"{len(sel_tracks)} 条",
                "sub": f"已拦截 {len(adaptive['excluded_tracks'])} 条不适用/未过审",
                "tone": "info" if sel_tracks else "bad",
            },
            {
                "label": "真实资金利用率",
                "value": f"{plan_a['cash_utilization']:.1%}",
                "sub": f"碎股余钱 ¥{plan_a['cash_leftover']:,.0f}",
                "tone": util_tone,
            },
            fee_kpi,
            {
                "label": "理论盲测混合年化",
                "value": f"{plan_a['backtest_ann_return']:+.2%}",
                "sub": f"混合夏普 ~{plan_a['backtest_sharpe']:.2f}",
                "tone": "info",
            },
            {
                "label": "扣除磨损估算年化",
                "value": f"{plan_a['est_real_ann_return']:+.2%}",
                "sub": f"年总费 ~¥{plan_a['est_total_fee_yr']:,.0f}/年",
                "tone": "good" if plan_a["est_real_ann_return"] > 0.05 else "warn",
            },
        ])

        cmp_a = adaptive["compare_raw_vs_sub"]
        if cmp_a:
            st.caption(
                f"💡 **省钱对比（低单价替代效果）**：纯买场内高价 ETF 资金利用率 **{cmp_a['raw_etf_utilization']:.1%}**"
                f"（闲置碎钱 ¥{cmp_a['raw_etf_leftover']:,.0f}）；打开「低单价替代」后提升到 **{cmp_a['sub_utilization']:.1%}**"
                f"（仅余 ¥{cmp_a['sub_leftover']:,.0f}）。"
            )

        if sel_tracks:
            col_pie, col_sel = st.columns([0.85, 1.55])
            with col_pie:
                df_mix = pd.DataFrame([
                    {"专线": f"{x['short_tag']}", "配比": x["weight"]}
                    for x in sel_tracks
                ])
                fig_mix = px.pie(
                    df_mix,
                    names="专线",
                    values="配比",
                    hole=0.46,
                    title="动态多专线资金配比",
                    color_discrete_sequence=["#2563eb", "#0f766e", "#d97706", "#7c3aed", "#ec4899"],
                )
                fig_mix.update_traces(
                    textinfo="percent",
                    textposition="inside",
                    textfont=dict(size=13, color="#ffffff"),
                    hovertemplate="<b>%{label}</b><br>配比：%{percent}<extra></extra>",
                )
                fig_mix = style_plotly(fig_mix, height=340, bottom_margin=82)
                fig_mix.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5, font=dict(size=12)))
                st.plotly_chart(fig_mix, width="stretch")

            with col_sel:
                st.markdown('<div class="section-title">🎯 本次自动入选的专线与配比</div>', unsafe_allow_html=True)
                sel_df = pd.DataFrame([{
                    "专线": x["track_name"],
                    "自适应配比": f"{x['weight']:.1%}",
                    "盲测夏普": f"{x['sharpe']:.2f}",
                    "最大回撤": f"{x['max_dd']:.2%}",
                    "熔断状态": x["cb_note"],
                    "组合角色": x["role_note"],
                } for x in sel_tracks])
                render_clean_table(sel_df)

        if adaptive["excluded_tracks"]:
            with st.expander(f"🔍 为什么没选另外 {len(adaptive['excluded_tracks'])} 条专线？（点击展开看透明原因）", expanded=False):
                exc_df = pd.DataFrame([{
                    "专线": x["track_name"],
                    "未入选原因": x["reason"],
                } for x in adaptive["excluded_tracks"]])
                render_clean_table(exc_df)

        if plan_a["orders"]:
            st.markdown('<div class="section-title">📋 合并后的唯一操作清单（已自动合并重复标的并标注来源专线）</div>', unsafe_allow_html=True)
            render_clean_table(_format_order_df(plan_a["orders"], currency="CNY", show_source=True))

        if adaptive["alipay_dca_rows"]:
            with st.expander(f"📅 查看每月定投参考金额（基准 ¥{adaptive['monthly_base_dca']:,.0f}/月，含估值分位与倍数）", expanded=True):
                render_clean_table(_format_alipay_df(adaptive["alipay_dca_rows"]))

        st.markdown('<div class="section-title">✅ 小白必须遵守的极简执行纪律</div>', unsafe_allow_html=True)
        for bullet in adaptive["guidance_bullets"]:
            st.markdown(f"- {bullet}")

    with tab_check:
        st.caption(
            f"当前体检基准已自动同步上方选项：**{'仅支付宝' if ch_label == 'alipay_only' else '股票/ETF账户'} · "
            f"{_RISK_OPTIONS[adaptive['risk_profile']]} · ¥{adaptive['capital']:,.0f}**"
        )
        render_holdings_checkup_panel(
            f"adaptive_{ch_label}_{risk_key}",
            adaptive["adaptive_sig"],
            cur_sym="¥",
            default_m5=bool(m5_flag),
        )

    with st.expander("⚠️ 新手必看三大保命红线（点击展开）", expanded=False):
        st.markdown(
            """
- **🚨 可转债准入门槛**：开通可转债权限需同时满足 **2年证券交易经验 + 开通前20个交易日日均资产 ≥ 10万元**；且本系统可转债专线当前为 `🔬 研究实验`，新手请勿盲目重仓。
- **🚨 QDII 场内溢价红线（> +3.0% 禁止追高）**：纳指 ETF（513100）、标普500 ETF（513500）情绪狂热时溢价可达 10%~20%，溢价回落会凭空亏钱，系统已强制拦截。
- **🛡️ 远离高波动个股专线**：`ashare_stocks` 盲测大亏且 100 股一手门槛极高（如茅台一手超 15 万），普通个人投资者老老实实用全天候 / 宽基 ETF / 场外 C 类基金更稳妥。
            """
        )


# ==============================================================================
# VIEW 2: OVERVIEW OF ALL 9 SPECIALIST TRACKS
# ==============================================================================
elif selected == "多专线总览":
    render_hero(
        "🌐 全品类独立专线总览 · 2024–至今 100% 样本外闭卷考",
        "全部 9 条独立专线真实盲测体检表",
        "每条理财赛道完全独立训练与记账，绝不互相妥协。所有收益均已扣除真实手续费与滑点，并强制和“不用 AI 的最简单傻瓜基线”同场对比。",
    )

    _render_circuit_breaker_banner()

    accounts = broker.list_accounts()
    if accounts:
        cny_accts = [a for a in accounts if track_currencies.get(a.track_id, "CNY") == "CNY"]
        usd_accts = [a for a in accounts if track_currencies.get(a.track_id, "CNY") == "USD"]
        cny_eq = sum(a.total_equity for a in cny_accts)
        cny_init = sum(a.initial_capital for a in cny_accts)
        usd_eq = sum(a.total_equity for a in usd_accts)
        usd_init = sum(a.initial_capital for a in usd_accts)
        cny_ret = (cny_eq / cny_init - 1) if cny_init else 0.0
        usd_ret = (usd_eq / usd_init - 1) if usd_init else 0.0
        render_kpi_row([
            {"label": "独立理财专线", "value": f"{len(track_names)} 条", "sub": "互不干扰 · 独立精训", "tone": "info"},
            {"label": "人民币模拟盘总资产", "value": f"¥{cny_eq:,.0f}", "sub": f"累计 {cny_ret:+.2%}", "tone": "good" if cny_ret >= 0 else "bad"},
            {"label": "美元模拟盘总资产", "value": f"${usd_eq:,.0f}", "sub": f"累计 {usd_ret:+.2%}", "tone": "good" if usd_ret >= 0 else "bad"},
            {"label": "外部推送状态", "value": f"{len(ext_chs)} 个渠道", "sub": "离线模拟归档中" if not ext_chs else ", ".join(ext_chs), "tone": "neutral"},
        ])

    rows = []
    for tid in sorted_track_ids:
        meta = all_run_metas.get(tid)
        sig = all_signals.get(tid)
        ms = all_metrics_summary.get(tid) or {}
        ac = all_audits.get(tid) or {}
        test_m, base_m = {}, {}
        gate_lbl, seed_stat_str = "—", "—"
        if ms.get("test"):
            test_m = ms["test"][0]
            if len(ms["test"]) > 1:
                base_m = max(ms["test"][1:], key=lambda x: float(x.get("sharpe", -999.0)))
        if ac:
            gate_lbl = (ac.get("deployment_gate") or {}).get("label", "—")
            sr = ac.get("seed_stability") or []
            if sr:
                s_rets = [float(x.get("test_return", 0.0)) for x in sr]
                s_mean = sum(s_rets) / len(s_rets)
                s_std = (sum((v - s_mean) ** 2 for v in s_rets) / len(s_rets)) ** 0.5
                seed_stat_str = f"{s_mean:+.1%} ± {s_std:.1%}"
        excess = (test_m.get("ann_return", 0.0) - base_m.get("ann_return", 0.0)) if (test_m and base_m) else None
        cb_item = cb_by_track.get(tid)
        rows.append({
            "专线名称": track_names[tid],
            "部署评级": gate_lbl,
            "回撤熔断": cb_item["badge"] if cb_item else "—",
            "当前回撤": f"{cb_item['current_dd']:.2%}" if cb_item else "—",
            "盲测年化": f"{test_m['ann_return']:+.2%}" if test_m else "未训练",
            "盲测夏普": f"{test_m['sharpe']:.2f}" if test_m else "—",
            "最大回撤": f"{test_m['max_drawdown']:.2%}" if test_m else "—",
            "3种子均值": seed_stat_str,
            "相对最强基线": f"{excess:+.2%}" if excess is not None else "—",
            "最强基线": base_m.get("label", "—") if base_m else "—",
            "训练硬件": meta.get("device_used", "—") if meta else "—",
            "最新信号日": sig["signal_date"] if sig else "—",
        })

    st.markdown('<div class="section-title">📊 9 条专线真实盲测成绩单（2024–至今 · 样本外）</div>', unsafe_allow_html=True)
    render_clean_table(pd.DataFrame(rows))

    with st.expander("🛡️ 展开查看 9 条专线回撤熔断明细表", expanded=(cb_status["overall_status"] != "NORMAL")):
        if cb_status["items"]:
            cb_df = pd.DataFrame([{
                "专线": x["track_name"],
                "熔断状态": x["badge"],
                "当前回撤": f"{x['current_dd']:.2%}",
                "近20日回撤": f"{x['dd_20d']:.2%}",
                "区间最大回撤": f"{x['period_max_dd']:.2%}",
                "预警/熔断线": f"{x['warn_threshold']:.0%} / {x['halt_threshold']:.0%}",
                "建议动作": x["action"],
            } for x in cb_status["items"]])
            render_clean_table(cb_df)

    with st.expander("📨 查看最新统一中文日报全文", expanded=False):
        brief_path = NOTIFICATIONS_DIR / "latest_brief.md"
        if brief_path.exists():
            st.markdown(brief_path.read_text(encoding="utf-8"))
        else:
            st.info("暂未生成日报，运行 `python -m core_platform.cli run-daily --all --offline` 即可生成。")


# ==============================================================================
# VIEW 4: SINGLE TRACK DETAIL VIEW
# ==============================================================================
else:
    tid = selected
    cur = track_currencies.get(tid, "CNY")
    cur_sym = "$" if cur == "USD" else "¥"
    rdir_str = all_run_dirs.get(tid)
    meta = all_run_metas.get(tid)
    sig = all_signals.get(tid)
    acct_path = PAPER_ACCOUNTS_DIR / f"{tid}.json"
    acct = json.loads(acct_path.read_text(encoding="utf-8")) if acct_path.exists() else None

    dev_str = (meta or {}).get("device_used", "离线验证")
    render_hero(
        f"🎯 独立专线详情 · {tid} · 训练硬件：{dev_str}",
        track_names[tid],
        (meta or {}).get("strategy_summary", "独立精训策略专线，所有收益已扣除真实手续费与滑点。"),
    )

    if rdir_str is None:
        st.warning(f"专线 `{tid}` 尚未完成训练，请先运行 `python -m core_platform.cli train --track {tid}`。")
        st.stop()

    ms = all_metrics_summary.get(tid) or {}
    test_main = ms["test"][0] if ms.get("test") else {}
    audit = all_audits.get(tid) or {}
    gate_info = audit.get("deployment_gate") or {}
    nav_df_cached, formulas_cached, trades_tail_cached, total_trades_cached = _load_track_run_artifacts(rdir_str)

    if gate_info:
        g_lvl = "success" if gate_info.get("status") == "DEPLOY_AI" else ("warning" if gate_info.get("status") in ("WATCHLIST", "RESEARCH_ONLY") else "error")
        render_callout(g_lvl, f"部署门控评级：{gate_info.get('label', '')}", str(gate_info.get("reason", "")))

    # Prominent Compliance & Market Risk Redlines
    alerts = get_track_compliance_alerts(tid, sig=sig, audit_checks=audit)
    alerts_non_gate = [a for a in alerts if a["tag"] not in ("门控禁投", "研究实验")]
    if alerts_non_gate:
        _render_alerts(alerts_non_gate)

    # Drawdown circuit-breaker banner for this track
    cb_me = cb_by_track.get(tid)
    if cb_me:
        cb_lvl = "error" if cb_me["status"] == "RED_HALT" else ("warning" if cb_me["status"] == "YELLOW_WARN" else "success")
        render_callout(cb_lvl, f"本专线回撤熔断状态：{cb_me['badge']}", cb_me["action"])

    ann_v = float(test_main.get("ann_return", 0.0))
    sh_v = float(test_main.get("sharpe", 0.0))
    dd_v = float(test_main.get("max_drawdown", 0.0))
    la_ok = bool(audit.get("lookahead_test", {}).get("passed"))
    render_kpi_row([
        {"label": "盲测年化收益", "value": f"{ann_v:+.2%}", "sub": f"总收益 {test_main.get('total_return', 0):+.2%}", "tone": "good" if ann_v > 0 else "bad"},
        {"label": "盲测夏普比率", "value": f"{sh_v:.2f}", "sub": "性价比 >1.0 为优秀", "tone": "good" if sh_v >= 1.0 else ("warn" if sh_v >= 0.4 else "bad")},
        {"label": "盲测最大回撤", "value": f"{dd_v:.2%}", "sub": "历史最惨缩水幅度", "tone": "good" if abs(dd_v) <= 0.08 else ("warn" if abs(dd_v) <= 0.16 else "bad")},
        {"label": "未来函数防作弊安检", "value": "通过 ✅" if la_ok else "失败 ❌", "sub": "严格因果零偷看", "tone": "good" if la_ok else "bad"},
        {
            "label": f"模拟盘当前权益 ({cur})",
            "value": f"{cur_sym}{acct['total_equity']:,.0f}" if acct else "—",
            "sub": f"累计 {acct['total_return']:+.2%}" if acct else "未建账",
            "tone": "info",
        },
    ])

    tab1, tab2, tab_check, tab_calc, tab3, tab4, tab5 = st.tabs([
        "📈 净值与基线对比",
        "🎯 最新信号与持仓",
        "🩺 持仓体检(买/卖/不动)",
        "💰 本金与免五实盘试算器",
        "🧠 V2 裁判配权与专家公式",
        "🧾 逐笔交易流水",
        "📨 日报预览",
    ])

    with tab1:
        nav_df = nav_df_cached
        if nav_df is not None and not nav_df.empty:
            palette = ["#2563eb", "#94a3b8", "#f59e0b", "#10b981", "#8b5cf6", "#ec4899"]
            fig = go.Figure()
            for idx_c, col in enumerate([c for c in nav_df.columns if c.startswith("nav_")]):
                fig.add_trace(go.Scatter(
                    x=nav_df["date"], y=nav_df[col], mode="lines",
                    name=col[4:],
                    line=dict(
                        width=3.0 if idx_c == 0 else 1.6,
                        color=palette[idx_c % len(palette)],
                        dash="solid" if idx_c == 0 else "dot",
                    ),
                ))
            fig.update_layout(title="全区间净值曲线（蓝实线=本策略，虚线=不用 AI 的傻瓜基线）", hovermode="x unified")
            st.plotly_chart(style_plotly(fig, height=430), width="stretch")

            main_col = [c for c in nav_df.columns if c.startswith("nav_")][0]
            dd = (nav_df[main_col] / nav_df[main_col].cummax() - 1.0) * 100.0
            fig_dd = px.area(x=nav_df["date"], y=dd, labels={"x": "日期", "y": "回撤 (%)"}, title="主策略历史水下回撤（越浅越安心）")
            fig_dd.update_traces(line_color="#dc2626", fillcolor="rgba(220,38,38,0.16)")
            st.plotly_chart(style_plotly(fig_dd, height=260), width="stretch")

        st.markdown('<div class="section-title">📋 盲测集核心指标对比（2024–至今 · 样本外）</div>', unsafe_allow_html=True)
        render_clean_table(_format_metrics_df(ms.get("test", [])))

        wf_info = audit.get("walk_forward") or {}
        if wf_info.get("fold_details"):
            st.markdown(f'<div class="section-title">🔁 三折滚动验证（Walk-Forward vs {wf_info.get("baseline_label", "基准")}）</div>', unsafe_allow_html=True)
            render_clean_table(_format_folds_df(wf_info["fold_details"]))
        seed_rows = audit.get("seed_stability") or []
        if seed_rows:
            st.markdown(f'<div class="section-title">🎲 {len(seed_rows)} 种子稳健性检验（看结果是不是蒙出来的）</div>', unsafe_allow_html=True)
            render_clean_table(_format_seeds_df(seed_rows))

    with tab2:
        if sig:
            render_callout(
                "info",
                f"最新信号日期：{sig['signal_date']} ｜ 市场状态：{sig['regime_status']} ｜ 执行时机：{sig['execute_timing']}",
                sig["summary_text"],
            )
            smeta = sig.get("metadata") or {}

            if smeta.get("dca_plan"):
                st.markdown('<div class="section-title">💰 智能定投倍数建议（支付宝 15:00 截止前操作）</div>', unsafe_allow_html=True)
                render_clean_table(pd.DataFrame(smeta["dca_plan"]))

            if smeta.get("risk_parity_weights"):
                st.markdown('<div class="section-title">⚖️ 纯风险平价基线 vs AI 安全围栏微调</div>', unsafe_allow_html=True)
                rp = smeta["risk_parity_weights"]
                tw = sig.get("target_weights", {})
                all_codes = sorted(set(rp.keys()) | set(tw.keys()))
                comp_rows = (
                    [{"代码": c, "类型": "风险平价基线(无AI)", "权重": float(rp.get(c, 0.0))} for c in all_codes]
                    + [{"代码": c, "类型": "AI围栏微调目标", "权重": float(tw.get(c, 0.0))} for c in all_codes]
                )
                fig_aw = px.bar(
                    pd.DataFrame(comp_rows), x="代码", y="权重", color="类型", barmode="group",
                    title="权重微调对比", color_discrete_sequence=["#94a3b8", "#2563eb"],
                )
                st.plotly_chart(style_plotly(fig_aw, height=340), width="stretch")

            if smeta.get("channel_comparison"):
                st.markdown('<div class="section-title">🪙 黄金投资渠道成本与收益对比</div>', unsafe_allow_html=True)
                render_clean_table(pd.DataFrame(smeta["channel_comparison"]))

            blocked_items = [c for c in sig["candidate_scores"] if c.get("risk_status") == "BLOCKED"]
            if blocked_items:
                render_callout(
                    "warning",
                    f"🛡️ 风控已自动拦截 {len(blocked_items)} 个高风险 / 受限标的",
                    "；".join(f"{c['name']}({c['note']})" for c in blocked_items[:10]),
                )

            st.markdown('<div class="section-title">📑 全部候选标的打分明细</div>', unsafe_allow_html=True)
            render_clean_table(_format_candidates_df(sig["candidate_scores"]), max_height=460)
            if sig["target_weights"]:
                pie_df = pd.DataFrame([{"代码": k, "目标权重": v} for k, v in sig["target_weights"].items()])
                fig_pie = px.pie(pie_df, names="代码", values="目标权重", hole=0.46, title="最新目标仓位分布")
                fig_pie.update_traces(
                    textinfo="percent",
                    textposition="inside",
                    hovertemplate="<b>%{label}</b><br>目标权重：%{percent}<extra></extra>",
                )
                fig_pie = style_plotly(fig_pie, height=340, bottom_margin=82)
                fig_pie.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5, font=dict(size=12)))
                st.plotly_chart(fig_pie, width="stretch")
        if acct and acct.get("positions"):
            st.markdown('<div class="section-title">📦 模拟盘当前持仓（按最新真实市价估值）</div>', unsafe_allow_html=True)
            render_clean_table(_format_positions_df(list(acct["positions"].values()), cur_sym=cur_sym))

    with tab_check:
        if not sig:
            st.info("暂无最新信号，请先运行 `python -m core_platform.cli run-daily --all --offline`。")
        else:
            render_holdings_checkup_panel(tid, sig, cur_sym=cur_sym)

    with tab_calc:
        st.markdown('<div class="section-title">💰 按你的实际本金 + 是否免五 实盘整手与费率试算</div>', unsafe_allow_html=True)

        if not sig:
            st.info("暂无最新信号，请先运行 `python -m core_platform.cli run-daily --all --offline`。")
        else:
            def_cap = 20000 if cur == "USD" else (300000 if tid == "ashare_stocks" else 50000)
            with st.container(border=True):
                cc1, cc2, cc3, cc4 = st.columns([1.9, 1.3, 1.3, 1.6], vertical_alignment="center")
                with cc1:
                    user_cap = st.number_input(
                        f"你的实际投入本金 ({cur_sym})",
                        min_value=1000, max_value=5000000, value=def_cap,
                        step=5000 if cur == "CNY" else 1000, key=f"cap_{tid}",
                        help="输入你准备实际投进这条专线的资金数额",
                    )
                with cc2:
                    user_m5 = st.toggle(
                        "已开通「免五」" if cur == "CNY" else "美股免单笔最低费",
                        value=False, key=f"m5_{tid}",
                        help="【免五】指免除券商每笔最低收 5 元手续费的起步价；不确定就保持关闭（按最严格情况算）",
                    )
                with cc3:
                    comm_bp = st.number_input(
                        "单边佣金率 (万分之几)",
                        min_value=0.0, max_value=30.0, value=2.0, step=0.5, key=f"comm_{tid}",
                        help="国内 ETF 常见佣金为万分之 1 ~ 万分之 3（即填 1.0 ~ 3.0）",
                    )
                with cc4:
                    use_sub = st.toggle(
                        "高价债/货基用低单价替代",
                        value=(tid in ("all_weather", "etf_global_macro", "bond_duration")),
                        key=f"sub_{tid}",
                        disabled=(cur == "USD" or tid == "fund_dca"),
                        help="将单手超过 1 万元的国债/货基 ETF 替换为 1 元起购的等价场外 C 类/现金宝",
                    )

            plan = simulate_real_capital_plan(
                sig,
                capital=float(user_cap),
                m5_waived=bool(user_m5),
                comm_rate=(comm_bp / 10000.0) if tid != "fund_dca" else None,
                test_metrics=test_main,
                use_low_price_sub=bool(use_sub),
            )

            render_callout(plan["verdict_level"], "实盘可行性体检结论", plan["verdict_text"])

            u_tone = "good" if plan["cash_utilization"] >= 0.90 else ("warn" if plan["cash_utilization"] >= 0.78 else "bad")
            m_tone = "good" if plan["extra_m5_drag_pct"] <= 0.003 else ("warn" if plan["extra_m5_drag_pct"] <= 0.012 else "bad")
            render_kpi_row([
                {"label": "真实资金利用率", "value": f"{plan['cash_utilization']:.1%}", "sub": f"碎股余钱 {cur_sym}{plan['cash_leftover']:,.0f}", "tone": u_tone},
                {"label": "本次建仓佣金", "value": f"{cur_sym}{plan['single_rebal_fee']:.2f}", "sub": f"5元起步多花 {cur_sym}{plan['single_m5_extra']:.2f}", "tone": m_tone},
                {"label": "预计年化换手", "value": f"{plan['ann_turnover']:.1f}x", "sub": f"约 {plan['est_orders_per_year']:.0f} 笔/年", "tone": "neutral"},
                {"label": "理论盲测年化", "value": f"{plan['backtest_ann_return']:+.2%}", "sub": "忽略最低5元门槛", "tone": "info"},
                {"label": "扣除磨损后估算年化", "value": f"{plan['est_real_ann_return']:+.2%}", "sub": f"年总费 {cur_sym}{plan['est_total_fee_yr']:,.0f}", "tone": "good" if plan["est_real_ann_return"] > 0 else "bad"},
            ])

            render_clean_table(_format_order_df(plan["orders"], currency=cur))

    with tab3:
        st.markdown('<div class="section-title">🧠 V2 裁判配权与冠军专家团公式（透明可解释，绝不黑箱）</div>', unsafe_allow_html=True)

        ref_live = audit.get("v2_referee_live") or {}
        if ref_live.get("weights"):
            rw = ref_live["weights"]
            r_sh = ref_live.get("oof_mean_sharpes") or {}
            render_kpi_row([
                {"label": "选手 A · 短公式 RL 权重", "value": f"{rw.get('A', 0):.1%}", "sub": f"OOF 夏普 {r_sh.get('A', 0):+.2f}", "tone": "info"},
                {"label": "选手 B · Ridge+GBDT 权重", "value": f"{rw.get('B', 0):.1%}", "sub": f"OOF 夏普 {r_sh.get('B', 0):+.2f}", "tone": "good"},
                {"label": "选手 C · 经典先验 权重", "value": f"{rw.get('C', 0):.1%}", "sub": f"OOF 夏普 {r_sh.get('C', 0):+.2f}", "tone": "warn"},
                {"label": "单选手封顶上限", "value": f"{ref_live.get('max_weight', 1.0):.0%}", "sub": "防押宝单一选手", "tone": "neutral"},
            ])
            render_callout("info", "⚖️ 轻量数学裁判结论（零神经网络元模型）", str(ref_live.get("explanation_cn", "")))

            c_oos = audit.get("v2_contestants_oos_test") or {}
            if c_oos:
                st.markdown('<div class="section-title">🏁 2024–至今 滚动盲测 · 三选手同台成绩单</div>', unsafe_allow_html=True)
                c_name_map = {
                    "V2_blend": "V2 裁判融合总策略",
                    "A_rl_short": "选手 A: 短公式 RL (OOS)",
                    "B_ridge_gbdt": "选手 B: Ridge+GBDT (OOS)",
                    "C_prior_same_shell": "选手 C: 经典先验 (同壳)",
                }
                c_rows = []
                for ck in ("V2_blend", "A_rl_short", "B_ridge_gbdt", "C_prior_same_shell"):
                    cm = c_oos.get(ck)
                    if not cm:
                        continue
                    c_rows.append({
                        "选手": c_name_map.get(ck, ck),
                        "盲测总收益": f"{cm.get('total_return', 0):+.2%}",
                        "盲测年化": f"{cm.get('ann_return', 0):+.2%}",
                        "盲测夏普": round(float(cm.get('sharpe', 0)), 3),
                        "最大回撤": f"{cm.get('max_drawdown', 0):.2%}",
                        "年化换手": f"{cm.get('ann_turnover', 0):.1f}x",
                    })
                render_clean_table(pd.DataFrame(c_rows))

            ref_hist = audit.get("v2_referee_history") or []
            if ref_hist:
                st.markdown('<div class="section-title">🗓️ 逐年滚动裁判权重演变（严格仅看该年份之前数据）</div>', unsafe_allow_html=True)
                rh_rows = []
                for h_item in ref_hist:
                    hw = h_item.get("weights") or {}
                    hs = h_item.get("oof_mean_sharpes") or {}
                    rh_rows.append({
                        "OOS年份": h_item.get("oos_year"),
                        "训练截止": h_item.get("fit_end_date"),
                        "A权重": f"{hw.get('A', 0):.1%}",
                        "B权重": f"{hw.get('B', 0):.1%}",
                        "C权重": f"{hw.get('C', 0):.1%}",
                        "OOF夏普(A/B/C)": f"{hs.get('A', 0):+.2f} / {hs.get('B', 0):+.2f} / {hs.get('C', 0):+.2f}",
                        "A公式数": h_item.get("ensemble_a_size", 0),
                    })
                render_clean_table(pd.DataFrame(rh_rows))

            ph = audit.get("phase_robustness") or {}
            if ph:
                st.caption(
                    f"⏱️ 双周相位防撞运气检验：单周相位 {ph.get('biweekly_phase0_ret', 0):+.2%} (夏普 {ph.get('biweekly_phase0_sharpe', 0):.2f}) "
                    f"｜ 双周相位 {ph.get('biweekly_phase1_ret', 0):+.2%} (夏普 {ph.get('biweekly_phase1_sharpe', 0):.2f}) "
                    f"｜ 相位极差 {ph.get('phase_return_spread', 0):.2%} "
                    f"｜ 交错双周 {ph.get('staggered_ret', 0):+.2%} (夏普 {ph.get('staggered_sharpe', 0):.2f})"
                )

        st.markdown('<div class="section-title">🔬 选手 A · 实盘短公式专家团</div>', unsafe_allow_html=True)
        for i, fo in enumerate(formulas_cached, 1):
            with st.expander(
                f"专家 #{i} ｜ 投票权重 {fo['weight']:.0%} ｜ 验证夏普 {fo['val_metrics'].get('sharpe', 0):.2f} ｜ 盲测夏普 {fo['test_metrics'].get('sharpe', 0):.2f}",
                expanded=True,
            ):
                st.code(fo["readable_expr"], language="text")
                st.markdown(f"💬 **大白话解读**：{fo['chinese_explanation']}")

    with tab4:
        if trades_tail_cached is not None and not trades_tail_cached.empty:
            st.caption(f"共记录 **{total_trades_cached}** 笔按真实未复权成交价核算的历史调仓流水（展示最近 200 笔）：")
            render_clean_table(_format_trades_df(trades_tail_cached), max_height=480)
        else:
            st.info("无历史交易流水。")

    with tab5:
        bp = NOTIFICATIONS_DIR / "latest_brief.md"
        if bp.exists():
            st.markdown(bp.read_text(encoding="utf-8"))
        else:
            st.info("尚未生成日报，点击 CLI 运行 `run-daily --all --offline`。")
