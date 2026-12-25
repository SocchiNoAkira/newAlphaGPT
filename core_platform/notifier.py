"""Unified pluggable notification gateway (WeCom, ServerChan, Feishu, DingTalk, Email + Local Archive)."""
from __future__ import annotations

import os
import smtplib
from abc import ABC, abstractmethod
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

import requests

from core_platform.beginner_advisor import build_starter_portfolios, evaluate_drawdown_circuit_breaker
from core_platform.contracts import PaperTrade, TrackSignal
from core_platform.paths import NOTIFICATIONS_DIR
from core_platform.registry import discover_tracks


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

        # === Top Minimalist Beginner Action Card + Circuit Breaker Summary ===
        sig_dicts = {s.track_id: s.to_dict() for s in signals}
        try:
            cb = evaluate_drawdown_circuit_breaker(discover_tracks())
            lines.append(f"## 🛡️ 组合回撤熔断巡检：{cb['overall_badge']}")
            lines.append(f"- {cb['overall_message']}（黄灯 {cb['warn_count']} 条 / 红灯 {cb['halt_count']} 条）")
            lines.append("")
        except Exception:
            pass

        if "all_weather" in sig_dicts or "etf_global_macro" in sig_dicts or "fund_dca" in sig_dicts:
            try:
                starters = build_starter_portfolios(sig_dicts, capital_alipay=30_000.0, capital_stock=100_000.0, m5_waived=False, use_low_price_sub=True)
                t2 = starters["stock_5_20w"]
                t1 = starters["alipay_1_5w"]
                lines.append("## 🧭 新手极简起步统一清单（每周 5 分钟看这里就够）")
                if t2["plan"]["orders"]:
                    ord_str = "、".join(f"{o['名称'].split(' (')[0]} `{o['代码']}` **{o['目标权重']:.0%}**" for o in t2["plan"]["orders"])
                    lines.append(f"- **5–20 万股票账户（70%全天候 + 30%全球大类，低单价替代）**：{ord_str}")
                    lines.append(f"  - 10 万本金资金利用率 **{t2['plan']['cash_utilization']:.1%}**；{t2['plan']['verdict_text']}")
                if t1["orders"]:
                    a_str = "、".join(f"{o['角色定位']}({o['基金代码']} **{o['目标配比']:.0%}**, 定投{o['本期定投倍数']})" for o in t1["orders"])
                    lines.append(f"- **1–5 万仅支付宝（全C类零申购费）**：{a_str}")
                lines.append("- **合规红线**：可转债需 2年经验+10万资产（且当前仅研究）；QDII 溢价 > 3% 严禁追高；A股个股专线当前门控建议改用傻瓜基线。")
                lines.append("")
                lines.append("---")
                lines.append("")
            except Exception:
                pass

        for sig in signals:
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
