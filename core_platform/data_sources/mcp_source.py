"""Pluggable external Finance MCP (Model Context Protocol) data source adapter.

Supports both:
  1) HTTP JSON-RPC 2.0 MCP endpoints (e.g. remote/local MCP server exposing POST /mcp)
  2) Stdio MCP servers spawned via subprocess command (JSON-RPC 2.0 over stdin/stdout)
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import requests

from .base import STANDARD_COLUMNS, BaseMarketDataSource, normalize_code


class MCPFinanceDataSource(BaseMarketDataSource):
    """Connects newAlphaGPT to any external financial MCP server implementing a history tool."""

    source_name = "mcp"

    def __init__(
        self,
        transport: str | None = None,
        endpoint: str | None = None,
        command: str | None = None,
        api_key: str | None = None,
        tool_name: str = "get_etf_history",
        field_map: dict[str, str] | None = None,
        timeout: int = 20,
    ) -> None:
        self.transport = (transport or os.getenv("FINANCE_MCP_TRANSPORT", "http")).lower()
        self.endpoint = endpoint or os.getenv("FINANCE_MCP_ENDPOINT", "")
        self.command = command or os.getenv("FINANCE_MCP_COMMAND", "")
        self.api_key = api_key or os.getenv("FINANCE_MCP_API_KEY", "")
        self.tool_name = tool_name
        self.timeout = timeout
        self.field_map = field_map or {
            "date": "date",
            "raw_open": "open",
            "raw_high": "high",
            "raw_low": "low",
            "raw_close": "close",
            "hfq_open": "hfq_open",
            "hfq_high": "hfq_high",
            "hfq_low": "hfq_low",
            "hfq_close": "hfq_close",
            "volume_lots": "volume",
            "amount": "amount",
            "nav": "nav",
            "ljjz": "ljjz",
            "premium_rate": "premium_rate",
        }

    def _build_rpc_request(self, arguments: dict[str, Any], req_id: int = 1) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": self.tool_name,
                "arguments": arguments,
            },
        }

    def _parse_mcp_result(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        if "error" in response:
            raise RuntimeError(f"MCP error: {response['error']}")
        result = response.get("result", {})
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            if "rows" in result and isinstance(result["rows"], list):
                return result["rows"]
            if "data" in result and isinstance(result["data"], list):
                return result["data"]
            content = result.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parsed = json.loads(item["text"])
                        if isinstance(parsed, list):
                            return parsed
                        if isinstance(parsed, dict):
                            return parsed.get("rows") or parsed.get("data") or []
        raise ValueError(f"Unsupported MCP tools/call result shape: {str(result)[:200]}")

    def _call_http(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.endpoint:
            raise ValueError("FINANCE_MCP_ENDPOINT is not configured for http MCP transport.")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.post(
            self.endpoint,
            json=self._build_rpc_request(arguments),
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def _call_stdio(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.command:
            raise ValueError("FINANCE_MCP_COMMAND is not configured for stdio MCP transport.")
        cmd = shlex.split(self.command, posix=(os.name != "nt"))
        init_msg = json.dumps({
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "newAlphaGPT", "version": "0.1.0"}},
        }) + "\n"
        initialized_notif = json.dumps({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }) + "\n"
        call_msg = json.dumps(self._build_rpc_request(arguments, req_id=1)) + "\n"
        proc = subprocess.run(
            cmd,
            input=init_msg + initialized_notif + call_msg,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"MCP stdio server exited {proc.returncode}: {proc.stderr[:300]}")
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            obj = json.loads(line)
            if obj.get("id") == 1:
                return obj
        raise RuntimeError("No matching JSON-RPC response (id=1) from MCP stdio server.")

    def fetch_etf_history(
        self,
        code: str,
        start_date: str,
        end_date: str,
        include_nav: bool = True,
    ) -> pd.DataFrame:
        norm = normalize_code(code)
        args = {"code": norm, "start_date": start_date, "end_date": end_date, "include_nav": include_nav}
        if self.transport == "stdio":
            rpc_resp = self._call_stdio(args)
        else:
            rpc_resp = self._call_http(args)
        rows = self._parse_mcp_result(rpc_resp)
        if not rows:
            raise RuntimeError(f"MCP tool '{self.tool_name}' returned empty rows for {norm}")
        df = pd.DataFrame(rows)
        rename = {src: dst for dst, src in self.field_map.items() if src in df.columns and dst not in df.columns}
        df = df.rename(columns=rename)
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        for col in ("open", "high", "low", "close"):
            if f"hfq_{col}" not in df.columns:
                df[f"hfq_{col}"] = df[f"raw_{col}"]
        for col in ("amount", "nav", "ljjz", "premium_rate"):
            if col not in df.columns:
                df[col] = np.nan
        df["code"] = norm
        return df[STANDARD_COLUMNS].sort_values("date").reset_index(drop=True)
