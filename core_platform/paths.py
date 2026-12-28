"""Unified project-root absolute path resolution for newAlphaGPT.

Ensures every module (CLI, trainers, signal generators, paper broker, notifier,
snapshot manager, Streamlit dashboard, Colab sync) resolves paths relative to
the project root regardless of the current working directory.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_STORE_DIR: Path = PROJECT_ROOT / "data_store"
SNAPSHOTS_DIR: Path = DATA_STORE_DIR / "snapshots"
MANUAL_CSV_DIR: Path = DATA_STORE_DIR / "manual_csv"

TRACKS_DIR: Path = PROJECT_ROOT / "tracks"
COLAB_DIR: Path = PROJECT_ROOT / "colab"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
RUNS_DIR: Path = OUTPUTS_DIR / "runs"
MODELS_DIR: Path = OUTPUTS_DIR / "models"
SIGNALS_DIR: Path = OUTPUTS_DIR / "signals"
PAPER_ACCOUNTS_DIR: Path = OUTPUTS_DIR / "paper_accounts"
NOTIFICATIONS_DIR: Path = OUTPUTS_DIR / "notifications"
COLAB_OUT_DIR: Path = OUTPUTS_DIR / "colab"
USER_HOLDINGS_DIR: Path = OUTPUTS_DIR / "user_holdings"


def resolve_project_path(path: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if it is not already absolute."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
