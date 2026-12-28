"""Unified pluggable notification gateway (WeCom, ServerChan, Feishu, DingTalk, Email + Local Archive)."""
from __future__ import annotations

import json
import os
import smtplib
from abc import ABC, abstractmethod
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

import requests

from core_platform.beginner_advisor import (
    build_adaptive_portfolio,
    evaluate_drawdown_circuit_breaker,
)
from core_platform.contracts import PaperTrade, TrackSignal
from core_platform.paths import MODELS_DIR, NOTIFICATIONS_DIR, RUNS_DIR
from core_platform.registry import discover_tracks, track_sort_key


class BaseNotifier(ABC):
    channel_name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required credentials/webhook are present."""

    @abstractmethod
    def send(self, title: str, markdown_body: str) -> dict[str, Any]:
        """Dispatch message and return status dict."""


class LocalArchiveNotifier(BaseNotifier):
    """Always-available offline preview writer so notifications work immediately without keys."""

    channel_name = "local_archive"

    def __init__(self, archive_dir: str | Path | None = None) -> None:
        self.archive_dir = Path(archive_dir) if archive_dir is not None else NOTIFICATIONS_DIR
        self.archive_dir.mkdir(parents=True, exist_ok=True)

    def is_configured(self) -> bool:
        return True

    def send(self, title: str, markdown_body: str) -> dict[str, Any]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.archive_dir / f"brief_{ts}.md"
        latest_path = self.archive_dir / "latest_brief.md"
        content = f"# {title}\n\n_生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_\n\n{markdown_body}\n"
        out_path.write_text(content, encoding="utf-8")
        latest_path.write_text(content, encoding="utf-8")
        return {"channel": self.channel_name, "ok": True, "path": str(out_path)}


class WeComNotifier(BaseNotifier):
    channel_name = "wecom"

    def __init__(self, webhook_url: str | None = None) -> None:
        self.webhook_url = webhook_url if webhook_url is not None else os.getenv("WECOM_WEBHOOK_URL", "")

    def is_configured(self) -> bool:
        return bool(self.webhook_url)

    def send(self, title: str, markdown_body: str) -> dict[str, Any]:
        payload = {"msgtype": "markdown", "markdown": {"content": f"## {title}\n{markdown_body}"}}
        r = requests.post(self.webhook_url, json=payload, timeout=10)
        return {"channel": self.channel_name, "ok": r.status_code == 200, "status": r.status_code, "resp": r.text[:200]}


class ServerChanNotifier(BaseNotifier):
    channel_name = "serverchan"

    def __init__(self, sendkey: str | None = None) -> None:
        self.sendkey = sendkey if sendkey is not None else os.getenv("SERVERCHAN_SENDKEY", "")

    def is_configured(self) -> bool:
        return bool(self.sendkey)

    def send(self, title: str, markdown_body: str) -> dict[str, Any]:
        url = f"https://sctapi.ftqq.com/{self.sendkey}.send"
        r = requests.post(url, data={"title": title, "desp": markdown_body}, timeout=10)
        return {"channel": self.channel_name, "ok": r.status_code == 200, "status": r.status_code, "resp": r.text[:200]}


class FeishuNotifier(BaseNotifier):
    channel_name = "feishu"

    def __init__(self, webhook_url: str | None = None) -> None:
        self.webhook_url = webhook_url if webhook_url is not None else os.getenv("FEISHU_WEBHOOK_URL", "")

    def is_configured(self) -> bool:
        return bool(self.webhook_url)

    def send(self, title: str, markdown_body: str) -> dict[str, Any]:
        payload = {"msg_type": "text", "content": {"text": f"{title}\n\n{markdown_body}"}}
        r = requests.post(self.webhook_url, json=payload, timeout=10)
        return {"channel": self.channel_name, "ok": r.status_code == 200, "status": r.status_code, "resp": r.text[:200]}


class DingTalkNotifier(BaseNotifier):
    channel_name = "dingtalk"

    def __init__(self, webhook_url: str | None = None) -> None:
        self.webhook_url = webhook_url if webhook_url is not None else os.getenv("DINGTALK_WEBHOOK_URL", "")

    def is_configured(self) -> bool:
        return bool(self.webhook_url)

    def send(self, title: str, markdown_body: str) -> dict[str, Any]:
        payload = {"msgtype": "markdown", "markdown": {"title": title, "text": f"## {title}\n{markdown_body}"}}
        r = requests.post(self.webhook_url, json=payload, timeout=10)
        return {"channel": self.channel_name, "ok": r.status_code == 200, "status": r.status_code, "resp": r.text[:200]}


class EmailNotifier(BaseNotifier):
    channel_name = "email"

    def __init__(self) -> None:
        self.host = os.getenv("SMTP_HOST", "")
        self.port = int(os.getenv("SMTP_PORT", "465") or "465")
        self.user = os.getenv("SMTP_USER", "")
        self.password = os.getenv("SMTP_PASSWORD", "")
        self.to_addr = os.getenv("SMTP_TO", "")

    def is_configured(self) -> bool:
        return all([self.host, self.user, self.password, self.to_addr])

    def send(self, title: str, markdown_body: str) -> dict[str, Any]:
        msg = MIMEText(markdown_body, "plain", "utf-8")
        msg["Subject"] = title
        msg["From"] = self.user
        msg["To"] = self.to_addr
        with smtplib.SMTP_SSL(self.host, self.port, timeout=15) as srv:
            srv.login(self.user, self.password)
            srv.sendmail(self.user, [self.to_addr], msg.as_string())
        return {"channel": self.channel_name, "ok": True, "to": self.to_addr}


class NotificationManager:
    """Formats unified Chinese briefings across multiple tracks and fans out to configured channels."""

    def __init__(self, archive_dir: str | Path | None = None) -> None:
        self.archive = LocalArchiveNotifier(archive_dir=archive_dir)
        self.channels: list[BaseNotifier] = [
            WeComNotifier(),
            ServerChanNotifier(),
            FeishuNotifier(),
            DingTalkNotifier(),
            EmailNotifier(),
        ]

    def configured_external_channels(self) -> list[str]:
        return [c.channel_name for c in self.channels if c.is_configured()]

    @staticmethod
    def format_daily_brief(signals: list[TrackSignal], trades_by_track: dict[str, list[PaperTrade]] | None = None) -> tuple[str, str]:
        date_label = signals[0].signal_date if signals else datetime.now().strftime("%Y-%m-%d")
        title = f"newAlphaGPT 每日量化策略日报（{date_label}）"
        lines: list[str] = []

        # === Top Adaptive Multi-Track Beginner Summary + Circuit Breaker ===
        sig_dicts = {s.track_id: s.to_dict() for s in signals}
        cb_by_track: dict[str, dict[str, Any]] = {}
        try:
            cb = evaluate_drawdown_circuit_breaker(discover_tracks())
            cb_by_track = {item["track_id"]: item for item in cb.get("items", [])}
            lines.append(f"## 🛡️ 组合回撤熔断巡检：{cb['overall_badge']}")
            lines.append(f"- {cb['overall_message']}（黄灯 {cb['warn_count']} 条 / 红灯 {cb['halt_count']} 条）")
            lines.append("")
        except Exception:
            pass

        if sig_dicts:
            try:
                metrics_by_track: dict[str, dict[str, Any]] = {}
                for tid in sig_dicts:
                    dep_p = MODELS_DIR / tid / "deployed_ensemble.json"
                    if not dep_p.exists():
                        continue
                    rid = json.loads(dep_p.read_text(encoding="utf-8")).get("run_id")
                    ms_p = RUNS_DIR / rid / "metrics_summary.json" if rid else None
                    if ms_p and ms_p.exists():
                        ms = json.loads(ms_p.read_text(encoding="utf-8"))
                        if ms.get("test"):
                            metrics_by_track[tid] = ms["test"][0]

                lines.append("## 🧭 多专线自适应综合推荐（均衡偏好参考）")
                for cap_ref in (50_000.0, 100_000.0):
                    ad = build_adaptive_portfolio(
                        sig_dicts,
                        metrics_by_track=metrics_by_track,
                        cb_by_track=cb_by_track,
                        capital=cap_ref,
                        channel="stock_cn",
                        risk_profile="balanced",
                    )
                    if ad["selected_tracks"]:
                        mix_s = " + ".join(f"{x['short_tag']} {x['weight']:.0%}" for x in ad["selected_tracks"])
                        lines.append(
                            f"- **股票/ETF ¥{cap_ref:,.0f}**（{mix_s}，利用率 **{ad['plan']['cash_utilization']:.1%}**，"
                            f"估算年化 **{ad['plan']['est_real_ann_return']:+.2%}**）"
                        )
                ad_ali = build_adaptive_portfolio(
                    sig_dicts,
                    metrics_by_track=metrics_by_track,
                    cb_by_track=cb_by_track,
                    capital=30_000.0,
                    channel="alipay_only",
                    risk_profile="balanced",
                )
                if ad_ali["alipay_dca_rows"]:
                    a_str = "、".join(
                        f"{o['角色定位']}({o['基金代码']} **{o['目标配比']:.0%}**, 定投{o['本期定投倍数']})"
                        for o in ad_ali["alipay_dca_rows"]
                    )
                    fee_tag = "全C类零申购费" if ad_ali["prefer_c_class"] else "A/C混合底仓"
                    lines.append(f"- **仅支付宝 ¥30,000（{fee_tag}）**：{a_str}")
                lines.append("- **合规红线**：可转债需 2年经验+10万资产（且当前仅研究）；QDII 溢价 > 3% 严禁追高；门控未过或红灯熔断专线已自动隔离。")
                lines.append("")
                lines.append("---")
                lines.append("")
            except Exception:
                pass

        for sig in sorted(signals, key=lambda s: track_sort_key(s.track_name, s.track_id)):
            meta = sig.metadata or {}
            dep_lbl = str(meta.get("deployment_label") or "").strip()
            dep_txt = f" | 部署评级：**{dep_lbl}**" if dep_lbl else ""
            lines.append(f"### 📌 {sig.track_name} (`{sig.track_id}`)")
            lines.append(f"- 市场状态：`{sig.regime_status}` | 执行时机：`{sig.execute_timing}`{dep_txt}")
            lines.append(f"- **核心结论**：{sig.summary_text}")
            if sig.target_weights:
                name_map = {c.code: c.name for c in sig.candidate_scores}
                wt_str = "、".join(f"{name_map.get(k, k)}({k}) **{v:.0%}**" for k, v in sig.target_weights.items())
                lines.append(f"- **目标持仓**：{wt_str}")
            blocked = [c for c in sig.candidate_scores if c.risk_status == "BLOCKED"]
            if blocked:
                b_str = "；".join(f"{c.name}({c.note})" for c in blocked)
                lines.append(f"- **风控拦截**：{b_str}")
            shielded = [c for c in sig.candidate_scores if c.risk_status == "PASS" and ("跌破" in (c.note or "") or "避险拦截" in (c.note or ""))]
            if shielded:
                sh_str = "；".join(f"{c.name}({c.note})" for c in shielded[:5])
                lines.append(f"- **避险切仓说明**：{sh_str}")
            currency = str(meta.get("currency", "CNY"))
            fee_unit = "USD" if currency == "USD" else "元"
            lines.append("- **排名前 5**：")
            for c in sorted(sig.candidate_scores, key=lambda x: x.rank)[:5]:
                prem = f" | 溢价 {c.premium_rate:+.2%}" if c.premium_rate is not None else ""
                note_txt = f" | {c.note}" if c.note else ""
                lines.append(f"  {c.rank}. {c.name} `{c.code}` — 得分 `{c.score:+.3f}` | 现价 `{c.raw_close:.3f}`{prem} | `{c.risk_status}`{note_txt}")
            if trades_by_track and trades_by_track.get(sig.track_id):
                lines.append("- **模拟盘调仓记录**：")
                for tr in trades_by_track[sig.track_id]:
                    lines.append(f"  - [{tr.side}] {tr.name} `{tr.shares}` 份 @ `{tr.exec_price:.3f}`（手续费 {tr.fee:.2f} {fee_unit}，{tr.reason}）")
            if meta.get("dca_plan_text"):
                lines.append(f"- **智能定投建议**：{meta['dca_plan_text']}")
            if meta.get("rp_vs_ai_text"):
                lines.append(f"- **风险平价 vs AI微调**：{meta['rp_vs_ai_text']}")
            if meta.get("channel_note"):
                lines.append(f"- **渠道提示**：{meta['channel_note']}")
            lines.append("")
        lines.append("> 提醒：当前为离线/模拟盘验证阶段，未开启真实自动下单，仅作理性研究参考。")
        return title, "\n".join(lines)

    def dispatch(self, title: str, markdown_body: str, dry_run: bool = False) -> list[dict[str, Any]]:
        results = [self.archive.send(title, markdown_body)]
        if dry_run:
            return results
        for ch in self.channels:
            if not ch.is_configured():
                continue
            try:
                results.append(ch.send(title, markdown_body))
            except Exception as exc:
                results.append({"channel": ch.channel_name, "ok": False, "error": str(exc)})
        return results
