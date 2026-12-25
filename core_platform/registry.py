"""Unified track registry decoupling core_platform CLI/scheduler/dashboard from track internals."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core_platform.paths import TRACKS_DIR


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
    return entries
