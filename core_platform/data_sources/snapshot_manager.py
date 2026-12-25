"""Immutable offline Parquet snapshot manager with SHA256 manifests & 30-day online overlap check."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core_platform.paths import SNAPSHOTS_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class SnapshotManager:
    """Freezes verified real market data into local Parquet snapshots with tamper-evident manifests."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else SNAPSHOTS_DIR
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def snapshot_dir(self, snapshot_id: str) -> Path:
        return self.base_dir / snapshot_id

    def save_snapshot(
        self,
        snapshot_id: str,
        data_by_code: dict[str, pd.DataFrame],
        metadata_by_code: dict[str, dict[str, Any]],
        validation_reports: dict[str, dict[str, Any]],
        source_name: str,
        start_date: str,
        end_date: str,
    ) -> dict[str, Any]:
        sdir = self.snapshot_dir(snapshot_id)
        sdir.mkdir(parents=True, exist_ok=True)

        files_manifest: dict[str, dict[str, Any]] = {}
        combined_hasher = hashlib.sha256()

        for code in sorted(data_by_code):
            df = data_by_code[code].sort_values("date").reset_index(drop=True)
            fname = f"{code.replace('.', '_')}.parquet"
            fpath = sdir / fname
            df.to_parquet(fpath, index=False)
            fhash = sha256_file(fpath)
            combined_hasher.update(fhash.encode("utf-8"))
            files_manifest[code] = {
                "file": fname,
                "sha256": fhash,
                "rows": int(len(df)),
                "start_date": str(df["date"].min()),
                "end_date": str(df["date"].max()),
                "meta": metadata_by_code.get(code, {}),
                "validation": validation_reports.get(code, {}),
            }

        all_passed = all(v.get("passed", False) for v in validation_reports.values())
        manifest = {
            "snapshot_id": snapshot_id,
            "source_name": source_name,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "requested_start": start_date,
            "requested_end": end_date,
            "symbol_count": len(files_manifest),
            "integrity_passed": all_passed,
            "combined_sha256": combined_hasher.hexdigest(),
            "symbols": files_manifest,
        }
        with open(sdir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        return manifest

    def load_manifest(self, snapshot_id: str) -> dict[str, Any]:
        mpath = self.snapshot_dir(snapshot_id) / "manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"Snapshot manifest not found: {mpath}")
        with open(mpath, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_snapshot(self, snapshot_id: str, verify_hashes: bool = True) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
        sdir = self.snapshot_dir(snapshot_id)
        manifest = self.load_manifest(snapshot_id)
        data: dict[str, pd.DataFrame] = {}
        for code, info in manifest["symbols"].items():
            fpath = sdir / info["file"]
            if not fpath.exists():
                raise FileNotFoundError(f"Snapshot file missing: {fpath}")
            if verify_hashes:
                actual = sha256_file(fpath)
                if actual != info["sha256"]:
                    raise ValueError(f"SHA256 mismatch for {code}: expected {info['sha256']}, got {actual}")
            df = pd.read_parquet(fpath)
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            data[code] = df.sort_values("date").reset_index(drop=True)
        return data, manifest

    @staticmethod
    def verify_online_overlap(
        local_df: pd.DataFrame,
        online_df: pd.DataFrame,
        overlap_days: int = 30,
        tol: float = 0.002,
    ) -> dict[str, Any]:
        """Safety gate before switching from offline snapshot to online daily append.

        Checks `raw_close` relative diff AND daily `hfq_close` return diff (immune to
        Yahoo `adjclose` full-history re-anchoring whenever a stock/ETF pays a dividend!).
        """
        l_work = local_df.sort_values("date").copy()
        r_work = online_df.sort_values("date").copy()
        l_work["hfq_ret"] = pd.to_numeric(l_work["hfq_close"], errors="coerce").pct_change()
        r_work["hfq_ret"] = pd.to_numeric(r_work["hfq_close"], errors="coerce").pct_change()

        left = l_work.tail(overlap_days)[["date", "raw_close", "hfq_ret"]].copy()
        right = r_work[["date", "raw_close", "hfq_ret"]].copy()
        merged = left.merge(right, on="date", suffixes=("_local", "_online"))
        if merged.empty:
            return {"passed": False, "overlap_rows": 0, "reason": "NO_OVERLAP_DATES"}
        raw_diff = float(((merged["raw_close_local"] - merged["raw_close_online"]).abs() / merged["raw_close_online"].replace(0, np.nan)).max())
        ret_pair = merged[["hfq_ret_local", "hfq_ret_online"]].dropna()
        hfq_ret_diff = float((ret_pair["hfq_ret_local"] - ret_pair["hfq_ret_online"]).abs().max()) if not ret_pair.empty else 0.0
        passed = (raw_diff <= tol) and (hfq_ret_diff <= tol)
        return {
            "passed": passed,
            "overlap_rows": int(len(merged)),
            "max_raw_rel_diff": round(raw_diff, 6),
            "max_hfq_ret_diff": round(hfq_ret_diff, 6),
            "tolerance": tol,
        }

    @staticmethod
    def summarize_manifest_crosscheck(manifest: dict[str, Any]) -> dict[str, Any]:
        """Return honest cross-source verification stats directly from a snapshot manifest."""
        syms = manifest.get("symbols") or {}
        total = len(syms)
        checked = 0
        sources: set[str] = set()
        src_name = str(manifest.get("source_name", ""))
        for info in syms.values():
            cc = (info.get("validation") or {}).get("cross_check") or {}
            if cc.get("checked"):
                checked += 1
                cs = str(cc.get("source") or "").strip()
                if cs and cs != "none":
                    sources.add(cs)
        # Detect single-source self-checks honestly
        if src_name == "yahoo" and (not sources or sources == {"external_ref"} or sources == {"yahoo"}):
            label = f"Yahoo单源({checked}/{total},无外部双源)"
        elif src_name == "eastmoney_lsjz" and checked == 0:
            label = f"天天基金单源(0/{total})"
        elif sources:
            label = f"双源核验 {checked}/{total} ({','.join(sorted(sources))})"
        elif checked > 0:
            label = f"交叉核验 {checked}/{total}"
        else:
            label = f"单源校验 0/{total} ({src_name})"
        return {
            "checked_count": checked,
            "total_count": total,
            "source_name": src_name,
            "external_sources": sorted(sources),
            "label": label,
            "is_dual_source": (checked > 0 and not (src_name == "yahoo" and (not sources or sources <= {"yahoo", "external_ref"}))),
        }

    @staticmethod
    def refresh_snapshot_tail_in_memory(
        data_by_code: dict[str, pd.DataFrame],
        fetch_tail_fn,
        overlap_days: int = 30,
        tol: float = 0.002,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
        """Append strictly overlap-verified online tail bars in memory without mutating frozen snapshots."""
        out: dict[str, pd.DataFrame] = {}
        report: dict[str, Any] = {"updated": 0, "skipped": 0, "failed": 0, "details": {}}
        for code, local_df in data_by_code.items():
            try:
                online_df = fetch_tail_fn(code, local_df)
                if online_df is None or online_df.empty:
                    out[code] = local_df
                    report["skipped"] += 1
                    continue
                chk = SnapshotManager.verify_online_overlap(local_df, online_df, overlap_days=overlap_days, tol=tol)
                report["details"][code] = chk
                if not chk["passed"]:
                    out[code] = local_df
                    report["failed"] += 1
                    continue
                last_local = str(local_df["date"].max())
                new_rows = online_df[online_df["date"] > last_local].copy()
                if new_rows.empty:
                    out[code] = local_df
                    report["skipped"] += 1
                else:
                    # Rescale online hfq_* to match local snapshot anchor smoothly on dividend-reanchored feeds
                    ov = local_df[["date", "hfq_close"]].merge(online_df[["date", "hfq_close"]], on="date", suffixes=("_l", "_o"))
                    if not ov.empty and float(ov.iloc[-1]["hfq_close_o"]) > 0:
                        scale = float(ov.iloc[-1]["hfq_close_l"]) / float(ov.iloc[-1]["hfq_close_o"])
                        for col in ("hfq_open", "hfq_high", "hfq_low", "hfq_close"):
                            if col in new_rows.columns:
                                new_rows[col] = pd.to_numeric(new_rows[col], errors="coerce") * scale
                    out[code] = pd.concat([local_df, new_rows], ignore_index=True).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
                    report["updated"] += 1
            except Exception as exc:
                out[code] = local_df
                report["failed"] += 1
                report["details"][code] = {"passed": False, "error": str(exc)}
        return out, report
