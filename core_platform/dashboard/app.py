"""Unified multi-track Streamlit monitoring dashboard — Beginner-First Fintech UI + Interactive Glossary."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core_platform.beginner_advisor import (
    build_starter_portfolios,
    evaluate_drawdown_circuit_breaker,
    get_track_compliance_alerts,
    simulate_real_capital_plan,
)
from core_platform.glossary import (
    GLOSSARY_CATEGORIES,
    GLOSSARY_TERMS,
    GlossaryTerm,
    get_terms_by_keys,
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
from core_platform.registry import discover_tracks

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
  .main .block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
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


def render_inline_glossary_popover(button_label: str, term_keys: list[str], intro: str = "") -> None:
    """Click-to-open inline popover explaining the exact financial terms used in this section."""
    with st.popover(button_label, use_container_width=False):
        if intro:
            st.caption(intro)
        terms = get_terms_by_keys(term_keys)
        html_blocks = "".join(_render_glossary_card_html(t) for t in terms)
        st.markdown(html_blocks, unsafe_allow_html=True)
        st.caption("💡 想查更多金融词汇？点击左侧栏「📖 打开大白话词典弹窗」随时搜索！")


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


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        paper_bgcolor="rgba(255,255,255,1)",
        plot_bgcolor="rgba(248,250,252,0.7)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        font=dict(family="PingFang SC, Microsoft YaHei, sans-serif", size=12, color="#1e293b"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e2e8f0", gridwidth=1)
    fig.update_yaxes(showgrid=True, gridcolor="#e2e8f0", gridwidth=1)
    return fig


def _format_order_df(orders: list[dict[str, Any]], currency: str = "CNY") -> pd.DataFrame:
    sym = "$" if currency == "USD" else "¥"
    formatted = []
    for o in orders:
        formatted.append({
            "代码": o["代码"],
            "标的 / 替代品名称": o["名称"],
            "目标配比": f"{o['目标权重']:.1%}",
            "计划金额": f"{sym}{o['目标金额']:,.0f}",
            "参考现价": f"{sym}{o['参考现价']:.3f}",
            "每手(最低买入门槛)": f"{sym}{o['每手成本']:,.0f}",
            "可买份数": f"{o['可买份数']:,}",
            "实际成交": f"{sym}{o['实际成交额']:,.0f}",
            "碎股余钱": f"{sym}{o['碎股余钱']:,.0f}",
            "本次佣金": f"{sym}{o['单笔佣金']:.2f}",
            "状态": o["执行状态"],
            "小白提示": o["小白备注"] or "—",
        })
    return pd.DataFrame(formatted)


def _format_alipay_df(orders: list[dict[str, Any]]) -> pd.DataFrame:
    formatted = []
    for o in orders:
        formatted.append({
            "角色定位": o["角色定位"],
            "推荐参考代码": o["基金代码"],
            "基金名称": o["基金名称"],
            "目标配比": f"{o['目标配比']:.0%}",
            "底仓建议投入": f"¥{o['底仓建议金额(元)']:,.0f}",
            "申购/满30天赎回费": o["申购/满30天赎回费"],
            "近1年估值分位": o["估值分位参考"],
            "本期定投倍数": o["本期定投倍数"],
            "每月定投参考": f"¥{o['每月定投参考(元)']:,.0f}",
        })
    return pd.DataFrame(formatted)


# ===== Data Loading =====
broker = PaperBroker(base_dir=PAPER_ACCOUNTS_DIR)
notifier = NotificationManager(archive_dir=NOTIFICATIONS_DIR)
tracks = discover_tracks(TRACKS_DIR)


def load_latest_run(track_id: str) -> tuple[Path | None, dict | None]:
    # Prefer actively deployed run_id (avoids UTC vs local-timezone sorting mismatch with Colab)
    dep_path = MODELS_DIR / track_id / "deployed_ensemble.json"
    if dep_path.exists():
        try:
            rid = json.loads(dep_path.read_text(encoding="utf-8")).get("run_id")
            if rid:
                d = RUNS_DIR / rid
                mp = d / "run_meta.json"
                if mp.exists():
                    with open(mp, "r", encoding="utf-8") as f:
                        return d, json.load(f)
        except Exception:
            pass
    if not RUNS_DIR.exists():
        return None, None
    matches = sorted([p for p in RUNS_DIR.iterdir() if p.is_dir() and f"_{track_id}_" in p.name], reverse=True)
    for d in matches:
        mp = d / "run_meta.json"
        if mp.exists():
            with open(mp, "r", encoding="utf-8") as f:
                return d, json.load(f)
    return None, None


def load_latest_signal(track_id: str) -> dict | None:
    p = SIGNALS_DIR / f"{track_id}_latest.json"
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _track_currency(track_id: str) -> str:
    sig = load_latest_signal(track_id)
    if sig and isinstance(sig.get("metadata"), dict) and sig["metadata"].get("currency"):
        return str(sig["metadata"]["currency"])
    cfg = tracks[track_id].load_config() if track_id in tracks else {}
    return str((cfg.get("rules") or {}).get("currency", "CNY"))


all_signals: dict[str, dict] = {}
all_test_metrics: dict[str, dict] = {}
for _tid in tracks:
    _s = load_latest_signal(_tid)
    if _s:
        all_signals[_tid] = _s
    _rdir, _ = load_latest_run(_tid)
    if _rdir and (_rdir / "metrics_summary.json").exists():
        _ms = json.loads((_rdir / "metrics_summary.json").read_text(encoding="utf-8"))
        if _ms.get("test"):
            all_test_metrics[_tid] = _ms["test"][0]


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

cb_status = evaluate_drawdown_circuit_breaker(
    tracks=tracks,
    runs_dir=RUNS_DIR,
    paper_dir=PAPER_ACCOUNTS_DIR,
    warn_dd=warn_dd_pct / 100.0,
    halt_dd=halt_dd_pct / 100.0,
)
cb_by_track = {item["track_id"]: item for item in cb_status["items"]}

st.sidebar.markdown("---")
options = ["新手极简起步", "多专线总览", "大白话金融词典"] + list(tracks.keys())
label_map = {
    "新手极简起步": "🧭 新手极简起步（推荐先看）",
    "多专线总览": "🌐 9 大专线体检总览",
    "大白话金融词典": "📖 大白话金融词典（全览）",
}
for _k, _v in tracks.items():
    _dot = "🟢"
    if _k in cb_by_track:
        _st = cb_by_track[_k]["status"]
        _dot = "🔴" if _st == "RED_HALT" else ("🟡" if _st == "YELLOW_WARN" else "🟢")
    label_map[_k] = f"{_dot} {_v.track_name}"

selected = st.sidebar.selectbox("切换页面 / 查看单条专线", options, format_func=lambda x: label_map.get(x, x))

st.sidebar.markdown("---")
ext_chs = notifier.configured_external_channels()
st.sidebar.caption(f"📨 推送状态：{'已接 ' + ', '.join(ext_chs) if ext_chs else '本地归档预览（未接外部推送）'}")
if st.sidebar.button("🔄 重新读取本地最新数据", width="stretch"):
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
# VIEW 1: BEGINNER MINIMALIST STARTER PORTFOLIOS
# ==============================================================================
if selected == "新手极简起步":
    render_hero(
        "🧭 零基础个人理财首页 · 离线可溯源验证版",
        "不懂金融和代码？看这一页就够了",
        "不需要同时管 9 条复杂策略！按你手头的实际资金和有没有股票账户，在下面二选一，每周或每月花 5 分钟对照清单即可。遇到任何不懂的金融名词，点旁边的「❓」气泡就能秒看大白话解释。",
    )

    st.markdown(
        """
        <div class="step-grid">
          <div class="step-card">
            <div class="step-title">第 1 步 · 选你的资金档位</div>
            <div class="step-desc">1–5 万只用支付宝选左边；5–20 万有股票账户选右边。</div>
          </div>
          <div class="step-card">
            <div class="step-title">第 2 步 · 填本金 & 点问号查词</div>
            <div class="step-desc">输入你的真实预算，系统自动算清买几手、花多少手续费；不懂的词点 ❓ 秒懂。</div>
          </div>
          <div class="step-card">
            <div class="step-title">第 3 步 · 先观察再小额起步</div>
            <div class="step-desc">本工具绝不自动动你的钱，先用模拟盘或零钱观察 1~2 个月，踏实了再跟。</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cb_col1, cb_col2 = st.columns([4, 1.5], vertical_alignment="center")
    with cb_col1:
        _render_circuit_breaker_banner()
    with cb_col2:
        render_inline_glossary_popover(
            "❓ 啥是回撤与熔断？",
            ["max_dd", "circuit_breaker", "deploy_gate"],
            intro="看懂顶部的绿灯/黄灯/红灯代表什么：",
        )

    tab_alipay, tab_stock = st.tabs([
        "📱 方案一：1–5 万 · 仅支付宝（全 C 类零申购费）",
        "🏦 方案二：5–20 万 · 普通股票账户（70%全天候 + 30%大类轮动）",
    ])

    with tab_alipay:
        top_a1, top_a2 = st.columns([3.5, 1.8], vertical_alignment="center")
        with top_a1:
            st.markdown('<div class="section-title">📱 不用开股票账户 · 支付宝全 C 类极简股债金定投</div>', unsafe_allow_html=True)
        with top_a2:
            render_inline_glossary_popover(
                "❓ 啥是 C 类基金 / 定投倍数？",
                ["fund_c_vs_a", "dca_multiplier", "t_plus"],
                intro="搞懂支付宝买基金最容易踩坑的 3 个概念：",
            )

        c_in1, c_in2 = st.columns([2, 3], vertical_alignment="center")
        with c_in1:
            cap_alipay = st.number_input(
                "💰 输入你的支付宝计划投入本金（元）",
                min_value=5000, max_value=100000, value=30000, step=5000,
                key="cap_alipay",
                help="按你准备长期用来理财、至少 1 年不急用的闲钱填写",
            )
        starters_1 = build_starter_portfolios(all_signals, all_test_metrics, capital_alipay=float(cap_alipay))
        t1 = starters_1["alipay_1_5w"]
        with c_in2:
            render_callout(
                "info",
                f"适用人群：{t1['audience']}",
                f"最新信号快照日期：{t1['signal_date']} ｜ 全程 1 元起投，没有股票账户的「100份整手」和「5元最低佣金」烦恼！",
            )

        render_kpi_row([
            {"label": "计划总本金", "value": f"¥{t1['capital']:,.0f}", "sub": "闲钱分批配置", "tone": "info"},
            {"label": "买入申购费", "value": "¥0.00", "sub": "全 C 类零申购费", "tone": "good"},
            {"label": "每月基准定投参考", "value": f"¥{t1['monthly_base_dca']:,.0f}", "sub": "跌多买多 · 涨多买少", "tone": "info"},
            {"label": "打理耗时", "value": "5 分钟/月", "sub": "发薪日 14:30 前操作", "tone": "neutral"},
        ])

        st.markdown('<div class="section-title">📋 一键照抄清单（全 C 类零申购费股债金平衡）</div>', unsafe_allow_html=True)
        st.dataframe(_format_alipay_df(t1["orders"]), width="stretch", hide_index=True)

        col_chart, col_rules = st.columns([1.05, 1])
        with col_chart:
            df_t1_raw = pd.DataFrame(t1["orders"])
            fig_p1 = px.pie(
                df_t1_raw, names="角色定位", values="目标配比", hole=0.45,
                title="1–5万支付宝极简资产比例",
                color_discrete_sequence=["#2563eb", "#0f766e", "#d97706", "#7c3aed"],
            )
            fig_p1.update_traces(textinfo="label+percent", textposition="outside")
            st.plotly_chart(style_plotly(fig_p1, height=340), width="stretch")
        with col_rules:
            st.markdown('<div class="section-title">✅ 小白必须遵守的 4 条简单纪律</div>', unsafe_allow_html=True)
            for bullet in t1["rules_checklist"]:
                st.markdown(f"- {bullet}")

    with tab_stock:
        top_s1, top_s2 = st.columns([3.2, 2.1], vertical_alignment="center")
        with top_s1:
            st.markdown('<div class="section-title">🏦 普通股票账户 · 70%全天候 + 30%全球大类合并清单</div>', unsafe_allow_html=True)
        with top_s2:
            render_inline_glossary_popover(
                "❓ 啥是「免五」「整手」「低单价替代」？",
                ["m5", "lot_size", "leftover_cash", "low_price_sub", "all_weather", "qdii_premium"],
                intro="点击下面每个词条，10 秒彻底搞懂股票账户买 ETF 的门道：",
            )

        with st.container(border=True):
            ctrl1, ctrl2, ctrl3 = st.columns([2, 1.3, 1.7], vertical_alignment="center")
            with ctrl1:
                cap_stock = st.number_input(
                    "💰 你的股票账户实际本金（元）",
                    min_value=20000, max_value=500000, value=100000, step=10000,
                    key="cap_stock",
                    help="输入你准备用来跑这套极简 ETF 组合的实际本金",
                )
            with ctrl2:
                m5_stock = st.toggle(
                    "券商已开通「免五」",
                    value=False, key="m5_stock",
                    help="【免五】指取消“单笔交易最低收 5 元佣金”的起步价。不清楚自己有没有免五？默认先关着，按最保守的最低 5 元来算！",
                )
            with ctrl3:
                sub_stock = st.toggle(
                    "高价债/货基ETF用低单价替代",
                    value=True, key="sub_stock",
                    help="十年国债ETF(511260)买1手(100份)要¥1.35万、银华日利(511880)买1手要¥1.01万，小资金容易浪费碎钱；打开后自动换成1元起购的场外C类债基和现金宝！",
                )

        starters_2 = build_starter_portfolios(
            all_signals, all_test_metrics,
            capital_stock=float(cap_stock), m5_waived=bool(m5_stock), use_low_price_sub=bool(sub_stock),
        )
        t2 = starters_2["stock_5_20w"]
        plan2 = t2["plan"]
        cmp2 = t2["compare_raw_vs_sub"]

        if t2["qdii_alerts"]:
            _render_alerts(t2["qdii_alerts"][:1])

        render_callout(
            plan2["verdict_level"],
            f"核心配比：{t2['weights_split']}（信号日：{t2['signal_date']}）",
            plan2["verdict_text"],
        )

        util_tone = "good" if plan2["cash_utilization"] >= 0.90 else ("warn" if plan2["cash_utilization"] >= 0.78 else "bad")
        m5_tone = "good" if plan2["extra_m5_drag_pct"] <= 0.003 else ("warn" if plan2["extra_m5_drag_pct"] <= 0.012 else "bad")
        render_kpi_row([
            {
                "label": "真实资金利用率",
                "value": f"{plan2['cash_utilization']:.1%}",
                "sub": f"碎股余钱 ¥{plan2['cash_leftover']:,.0f}",
                "tone": util_tone,
            },
            {
                "label": "本次建仓佣金",
                "value": f"¥{plan2['single_rebal_fee']:.2f}",
                "sub": "已享免五低费" if m5_stock else f"含5元起步多花 ¥{plan2['single_m5_extra']:.2f}",
                "tone": "good" if m5_stock else m5_tone,
            },
            {
                "label": "估算全年总手续费",
                "value": f"¥{plan2['est_total_fee_yr']:,.0f}/年",
                "sub": f"额外5元磨损 {plan2['extra_m5_drag_pct']:.2%}",
                "tone": m5_tone,
            },
            {
                "label": "理论盲测混合年化",
                "value": f"{plan2['backtest_ann_return']:+.2%}",
                "sub": f"混合夏普 ~{plan2['backtest_sharpe']:.2f}",
                "tone": "info",
            },
            {
                "label": "扣除磨损后估算年化",
                "value": f"{plan2['est_real_ann_return']:+.2%}",
                "sub": "结合你实际本金测算",
                "tone": "good" if plan2["est_real_ann_return"] > 0.05 else "warn",
            },
        ])

        st.caption(
            f"💡 **省钱对比（为什么推荐打开低单价替代）**：纯买场内高价 ETF 资金利用率只有 **{cmp2['raw_etf_utilization']:.1%}**（闲置碎钱 ¥{cmp2['raw_etf_leftover']:,.0f}）；"
            f"打开「低单价替代」后直接拉升到 **{cmp2['sub_utilization']:.1%}**（仅余 ¥{cmp2['sub_leftover']:,.0f}）。"
        )

        st.markdown('<div class="section-title">📋 每周 5 分钟 · 合并后的唯一操作清单（已自动合并重复 ETF）</div>', unsafe_allow_html=True)
        st.dataframe(_format_order_df(plan2["orders"], currency="CNY"), width="stretch", hide_index=True)

        st.markdown('<div class="section-title">✅ 5–20 万账户极简纪律</div>', unsafe_allow_html=True)
        for bullet in t2["rules_checklist"]:
            st.markdown(f"- {bullet}")

    with st.expander("⚠️ 新手必看三大保命红线（点击展开）", expanded=False):
        st.markdown(
            """
- **🚨 可转债准入门槛**：开通可转债权限需同时满足 **2年证券交易经验 + 开通前20个交易日日均资产 ≥ 10万元**；且本系统可转债专线当前为 `🔬 研究实验`，新手请勿盲目重仓。
- **🚨 QDII 场内溢价红线（> +3.0% 禁止追高）**：纳指 ETF（513100）、标普500 ETF（513500）情绪狂热时溢价可达 10%~20%，溢价回落会凭空亏钱，系统已强制拦截。
- **🛡️ 远离高波动个股专线**：`ashare_stocks` 盲测大亏且 100 股一手门槛极高（如茅台一手超 15 万），普通个人投资者老老实实用全天候 / 宽基 ETF / 场外 C 类基金更稳妥。
            """
        )


# ==============================================================================
# VIEW 2: FULL GLOSSARY PAGE
# ==============================================================================
elif selected == "大白话金融词典":
    render_hero(
        f"📖 零基础必备 · 共收录 {len(GLOSSARY_TERMS)} 个高频词条",
        "大白话金融与量化名词词典",
        "所有你在大屏里看到的陌生金融术语（免五、整手、夏普比率、最大回撤、QDII溢价、C类基金、强赎……），这里全部用生活里的日常例子讲明白。",
    )
    q_col, cat_col = st.columns([2.2, 2.8], vertical_alignment="bottom")
    with q_col:
        q_page = st.text_input("🔍 输入关键词快速查找", placeholder="例如：免五、整手、夏普、QDII、回撤、C类 ...", key="page_gloss_q")
    with cat_col:
        cat_page = st.pills("按主题分类浏览", ["全部", *GLOSSARY_CATEGORIES], default="全部", key="page_gloss_cat")

    hits = search_glossary(q_page, category=cat_page or "全部")
    st.caption(f"当前展示 **{len(hits)}** / {len(GLOSSARY_TERMS)} 个词条")
    if not hits:
        st.info("未找到匹配词条，试试换一个更短的词（比如「手」「费」「回撤」「基金」）。")
    else:
        left_c, right_c = st.columns(2)
        for idx, item in enumerate(hits):
            target = left_c if idx % 2 == 0 else right_c
            with target:
                st.markdown(_render_glossary_card_html(item), unsafe_allow_html=True)


# ==============================================================================
# VIEW 3: OVERVIEW OF ALL 9 SPECIALIST TRACKS
# ==============================================================================
elif selected == "多专线总览":
    render_hero(
        "🌐 全品类独立专线总览 · 2024–至今 100% 样本外闭卷考",
        "全部 9 条独立专线真实盲测体检表",
        "每条理财赛道完全独立训练与记账，绝不互相妥协。所有收益均已扣除真实手续费与滑点，并强制和“不用 AI 的最简单傻瓜基线”同场对比。",
    )

    ov_c1, ov_c2 = st.columns([4, 1.8], vertical_alignment="center")
    with ov_c1:
        _render_circuit_breaker_banner()
    with ov_c2:
        render_inline_glossary_popover(
            "❓ 看不懂表里的指标？点我秒查",
            ["blind_test", "sharpe", "max_dd", "baseline", "seed_stability", "circuit_breaker"],
            intro="看懂下面这张成绩单只需了解这 6 个词：",
        )

    accounts = broker.list_accounts()
    if accounts:
        cny_accts = [a for a in accounts if _track_currency(a.track_id) == "CNY"]
        usd_accts = [a for a in accounts if _track_currency(a.track_id) == "USD"]
        cny_eq = sum(a.total_equity for a in cny_accts)
        cny_init = sum(a.initial_capital for a in cny_accts)
        usd_eq = sum(a.total_equity for a in usd_accts)
        usd_init = sum(a.initial_capital for a in usd_accts)
        cny_ret = (cny_eq / cny_init - 1) if cny_init else 0.0
        usd_ret = (usd_eq / usd_init - 1) if usd_init else 0.0
        render_kpi_row([
            {"label": "独立理财专线", "value": f"{len(tracks)} 条", "sub": "互不干扰 · 独立精训", "tone": "info"},
            {"label": "人民币模拟盘总资产", "value": f"¥{cny_eq:,.0f}", "sub": f"累计 {cny_ret:+.2%}", "tone": "good" if cny_ret >= 0 else "bad"},
            {"label": "美元模拟盘总资产", "value": f"${usd_eq:,.0f}", "sub": f"累计 {usd_ret:+.2%}", "tone": "good" if usd_ret >= 0 else "bad"},
            {"label": "外部推送状态", "value": f"{len(ext_chs)} 个渠道", "sub": "离线模拟归档中" if not ext_chs else ", ".join(ext_chs), "tone": "neutral"},
        ])

    rows = []
    for tid, entry in tracks.items():
        rdir, meta = load_latest_run(tid)
        sig = all_signals.get(tid)
        cur = _track_currency(tid)
        test_m, base_m = {}, {}
        gate_lbl, seed_stat_str = "—", "—"
        if rdir and (rdir / "metrics_summary.json").exists():
            ms = json.loads((rdir / "metrics_summary.json").read_text(encoding="utf-8"))
            if ms.get("test"):
                test_m = ms["test"][0]
                if len(ms["test"]) > 1:
                    base_m = max(ms["test"][1:], key=lambda x: float(x.get("sharpe", -999.0)))
        if rdir and (rdir / "audit_checks.json").exists():
            ac = json.loads((rdir / "audit_checks.json").read_text(encoding="utf-8"))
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
            "专线名称": entry.track_name,
            "部署评级": gate_lbl,
            "回撤熔断": cb_item["badge"] if cb_item else "—",
            "当前回撤": f"{cb_item['current_dd']:.2%}" if cb_item else "—",
            "盲测年化": f"{test_m['ann_return']:+.2%}" if test_m else "未训练",
            "盲测夏普": f"{test_m['sharpe']:.2f}" if test_m else "—",
            "最大回撤": f"{test_m['max_drawdown']:.2%}" if test_m else "—",
            "3种子均值": seed_stat_str,
            "相对最强基线": f"{excess:+.2%}" if excess is not None else "—",
            "最强基线": base_m.get("label", "—") if base_m else "—",
            "训练硬件": meta.get("device_used", "cpu") if meta else "—",
            "最新信号日": sig["signal_date"] if sig else "—",
        })

    st.markdown('<div class="section-title">📊 9 条专线真实盲测成绩单（2024–至今 · 样本外）</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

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
            st.dataframe(cb_df, width="stretch", hide_index=True)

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
    entry = tracks[tid]
    cur = _track_currency(tid)
    cur_sym = "$" if cur == "USD" else "¥"
    rdir, meta = load_latest_run(tid)
    sig = all_signals.get(tid)
    acct_path = PAPER_ACCOUNTS_DIR / f"{tid}.json"
    acct = json.loads(acct_path.read_text(encoding="utf-8")) if acct_path.exists() else None

    dev_str = (meta or {}).get("device_used", "离线验证")
    render_hero(
        f"🎯 独立专线详情 · {tid} · 训练硬件：{dev_str}",
        entry.track_name,
        (meta or {}).get("strategy_summary", "独立精训策略专线，所有收益已扣除真实手续费与滑点。"),
    )

    if rdir is None:
        st.warning(f"专线 `{tid}` 尚未完成训练，请先运行 `python -m core_platform.cli train --track {tid}`。")
        st.stop()

    ms = json.loads((rdir / "metrics_summary.json").read_text(encoding="utf-8"))
    test_main = ms["test"][0] if ms.get("test") else {}
    audit = json.loads((rdir / "audit_checks.json").read_text(encoding="utf-8"))
    gate_info = audit.get("deployment_gate") or {}

    h_left, h_right = st.columns([4, 1.8], vertical_alignment="center")
    with h_left:
        if gate_info:
            g_lvl = "success" if gate_info.get("status") == "DEPLOY_AI" else ("warning" if gate_info.get("status") in ("WATCHLIST", "RESEARCH_ONLY") else "error")
            render_callout(g_lvl, f"部署门控评级：{gate_info.get('label', '')}", str(gate_info.get("reason", "")))
    with h_right:
        render_inline_glossary_popover(
            "❓ 看不懂本页专业名词？点我",
            ["ann_return", "sharpe", "max_dd", "blind_test", "ma60_shield", "deploy_gate", "walk_forward"],
            intro="本页核心体检指标的大白话解释：",
        )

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

    tab1, tab2, tab_calc, tab3, tab4, tab5 = st.tabs([
        "📈 净值与基线对比",
        "🎯 最新信号与持仓",
        "💰 本金与免五实盘试算器",
        "🧠 V2 裁判配权与专家公式",
        "🧾 逐笔交易流水",
        "📨 日报预览",
    ])

    with tab1:
        nav_df = pd.read_csv(rdir / "daily_nav.csv")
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
        st.dataframe(pd.DataFrame(ms.get("test", [])), width="stretch", hide_index=True)

        wf_info = audit.get("walk_forward") or {}
        if wf_info.get("fold_details"):
            st.markdown(f'<div class="section-title">🔁 三折滚动验证（Walk-Forward vs {wf_info.get("baseline_label", "基准")}）</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(wf_info["fold_details"]), width="stretch", hide_index=True)
        seed_rows = audit.get("seed_stability") or []
        if seed_rows:
            st.markdown('<div class="section-title">🎲 3 种子稳健性检验（看结果是不是蒙出来的）</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(seed_rows), width="stretch", hide_index=True)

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
                st.dataframe(pd.DataFrame(smeta["dca_plan"]), width="stretch", hide_index=True)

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
                st.dataframe(pd.DataFrame(smeta["channel_comparison"]), width="stretch", hide_index=True)

            blocked_items = [c for c in sig["candidate_scores"] if c.get("risk_status") == "BLOCKED"]
            if blocked_items:
                render_callout(
                    "warning",
                    f"🛡️ 风控已自动拦截 {len(blocked_items)} 个高风险 / 受限标的",
                    "；".join(f"{c['name']}({c['note']})" for c in blocked_items[:10]),
                )

            st.markdown('<div class="section-title">📑 全部候选标的打分明细</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(sig["candidate_scores"]), width="stretch", hide_index=True)
            if sig["target_weights"]:
                pie_df = pd.DataFrame([{"代码": k, "目标权重": v} for k, v in sig["target_weights"].items()])
                fig_pie = px.pie(pie_df, names="代码", values="目标权重", hole=0.45, title="最新目标仓位分布")
                st.plotly_chart(style_plotly(fig_pie, height=320), width="stretch")
        if acct and acct.get("positions"):
            st.markdown('<div class="section-title">📦 模拟盘当前持仓（按最新真实市价估值）</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(list(acct["positions"].values())), width="stretch", hide_index=True)

    with tab_calc:
        calc_h1, calc_h2 = st.columns([3.2, 2.1], vertical_alignment="center")
        with calc_h1:
            st.markdown(f'<div class="section-title">💰 按你的实际本金 + 是否免五 实盘整手与费率试算</div>', unsafe_allow_html=True)
        with calc_h2:
            render_inline_glossary_popover(
                "❓ 啥是「免五」「整手」「低单价替代」？",
                ["m5", "lot_size", "leftover_cash", "low_price_sub", "fee_slippage", "turnover"],
                intro="完全看不懂这几个词？点开秒看大白话生活比喻：",
            )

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

            st.dataframe(_format_order_df(plan["orders"], currency=cur), width="stretch", hide_index=True)

    with tab3:
        f_h1, f_h2 = st.columns([3.5, 1.8], vertical_alignment="center")
        with f_h1:
            st.markdown('<div class="section-title">🧠 V2 裁判配权与冠军专家团公式（透明可解释，绝不黑箱）</div>', unsafe_allow_html=True)
        with f_h2:
            render_inline_glossary_popover(
                "❓ 啥是三选手与数学裁判？",
                ["v2_referee", "staggered_rebal", "ai_ensemble", "blind_test", "baseline"],
                intro="看懂 V2 架构如何防过拟合与分配投票权：",
            )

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
                st.dataframe(pd.DataFrame(c_rows), width="stretch", hide_index=True)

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
                st.dataframe(pd.DataFrame(rh_rows), width="stretch", hide_index=True)

            ph = audit.get("phase_robustness") or {}
            if ph:
                st.caption(
                    f"⏱️ 双周相位防撞运气检验：单周相位 {ph.get('biweekly_phase0_ret', 0):+.2%} (夏普 {ph.get('biweekly_phase0_sharpe', 0):.2f}) "
                    f"｜ 双周相位 {ph.get('biweekly_phase1_ret', 0):+.2%} (夏普 {ph.get('biweekly_phase1_sharpe', 0):.2f}) "
                    f"｜ 相位极差 {ph.get('phase_return_spread', 0):.2%} "
                    f"｜ 交错双周 {ph.get('staggered_ret', 0):+.2%} (夏普 {ph.get('staggered_sharpe', 0):.2f})"
                )

        st.markdown('<div class="section-title">🔬 选手 A · 实盘短公式专家团</div>', unsafe_allow_html=True)
        formulas = json.loads((rdir / "ensemble_formulas.json").read_text(encoding="utf-8"))
        for i, fo in enumerate(formulas, 1):
            with st.expander(
                f"专家 #{i} ｜ 投票权重 {fo['weight']:.0%} ｜ 验证夏普 {fo['val_metrics'].get('sharpe', 0):.2f} ｜ 盲测夏普 {fo['test_metrics'].get('sharpe', 0):.2f}",
                expanded=True,
            ):
                st.code(fo["readable_expr"], language="text")
                st.markdown(f"💬 **大白话解读**：{fo['chinese_explanation']}")

    with tab4:
        tr_path = rdir / "trade_ledger.csv"
        if tr_path.exists() and tr_path.stat().st_size > 10:
            tdf = pd.read_csv(tr_path)
            st.caption(f"共记录 **{len(tdf)}** 笔按真实未复权成交价核算的历史调仓流水（展示最近 200 笔）：")
            st.dataframe(tdf.tail(200), width="stretch", hide_index=True)
        else:
            st.info("无历史交易流水。")

    with tab5:
        bp = NOTIFICATIONS_DIR / "latest_brief.md"
        if bp.exists():
            st.markdown(bp.read_text(encoding="utf-8"))
        else:
            st.info("尚未生成日报，点击 CLI 运行 `run-daily --all --offline`。")
