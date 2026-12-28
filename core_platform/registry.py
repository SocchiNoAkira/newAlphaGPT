"""Unified track registry decoupling core_platform CLI/scheduler/dashboard from track internals."""
from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core_platform.paths import TRACKS_DIR


def track_sort_key(track_name: str, track_id: str = "") -> tuple[int, str, str]:
    """Canonical display order: 方案1A -> 1B -> 2 -> 3 -> 4A -> 4B -> 4C -> 5A -> 5B."""
    m = re.search(r"方案(\d+)([A-Za-z]*)", str(track_name))
    if m:
        return (int(m.group(1)), m.group(2).upper(), str(track_id))
    return (999, "", str(track_id))


@dataclass
class TrackEntry:
    track_id: str
    track_name: str
    package: str
    config_path: Path

    def load_config(self) -> dict[str, Any]:
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def module(self, submodule: str):
        return importlib.import_module(f"{self.package}.{submodule}")


def discover_tracks(tracks_root: str | Path | None = None) -> dict[str, TrackEntry]:
    root = Path(tracks_root) if tracks_root is not None else TRACKS_DIR
    entries: dict[str, TrackEntry] = {}
    if not root.exists():
        return entries
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        cfg = child / "config.yaml"
        if not cfg.exists():
            continue
        with open(cfg, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        tid = data.get("track_id", child.name)
        tname = data.get("track_name", tid)
        entries[tid] = TrackEntry(
            track_id=tid,
            track_name=tname,
            package=f"tracks.{child.name}",
            config_path=cfg,
        )
    ordered = sorted(entries.items(), key=lambda kv: track_sort_key(kv[1].track_name, kv[0]))
    return dict(ordered)
