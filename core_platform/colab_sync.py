"""Zero-friction packaging & importing utilities for Google Colab GPU training."""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from typing import Any

from core_platform.paths import (
    COLAB_OUT_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    SNAPSHOTS_DIR,
)

SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv", "node_modules"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".tmp"}


def pack_colab_bundle(output_zip: str | Path | None = None) -> dict[str, Any]:
    """Pack core_platform, tracks, tests, and verified offline snapshots into one compact zip."""
    COLAB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_zip) if output_zip is not None else (COLAB_OUT_DIR / "newAlphaGPT_colab_bundle.zip")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    include_dirs = ["core_platform", "tracks", "tests", "data_store/snapshots"]
    include_files = ["requirements.txt", "README.md", ".env.example"]

    file_count = 0
    snapshot_ids: list[str] = []
    if SNAPSHOTS_DIR.exists():
        for d in sorted(SNAPSHOTS_DIR.iterdir()):
            if d.is_dir() and (d / "manifest.json").exists():
                snapshot_ids.append(d.name)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel_dir in include_dirs:
            src_dir = PROJECT_ROOT / rel_dir
            if not src_dir.exists():
                continue
            for root, dirs, files in os.walk(src_dir):
                dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIR_NAMES]
                for fn in sorted(files):
                    fp = Path(root) / fn
                    if fp.suffix.lower() in SKIP_SUFFIXES:
                        continue
                    arcname = fp.relative_to(PROJECT_ROOT).as_posix()
                    zf.write(fp, arcname)
                    file_count += 1

        for rel_file in include_files:
            fp = PROJECT_ROOT / rel_file
            if fp.is_file():
                zf.write(fp, fp.relative_to(PROJECT_ROOT).as_posix())
                file_count += 1

    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    return {
        "bundle_path": str(out_path),
        "size_mb": size_mb,
        "file_count": file_count,
        "snapshot_count": len(snapshot_ids),
        "snapshots": snapshot_ids,
    }


def pack_colab_results(output_zip: str | Path | None = None, track_ids: list[str] | None = None) -> dict[str, Any]:
    """Pack trained runs & deployed models on Colab into a compact zip ready for local import."""
    COLAB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(output_zip) if output_zip is not None else (COLAB_OUT_DIR / "outputs_colab_results.zip")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    target_set = set(track_ids) if track_ids else None
    included_runs: list[str] = []
    included_models: list[str] = []
    file_count = 0

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        if MODELS_DIR.exists():
            for td in sorted(MODELS_DIR.iterdir()):
                if not td.is_dir():
                    continue
                if target_set is not None and td.name not in target_set:
                    continue
                dep = td / "deployed_ensemble.json"
                if dep.exists():
                    included_models.append(td.name)
                    zf.write(dep, dep.relative_to(PROJECT_ROOT).as_posix())
                    file_count += 1
                    try:
                        rid = json.loads(dep.read_text(encoding="utf-8")).get("run_id")
                        if rid and (RUNS_DIR / rid).is_dir():
                            included_runs.append(rid)
                    except Exception:
                        pass

        # Include all matching run folders (prefer deployed runs; include all if no models filter)
        run_dirs = [RUNS_DIR / r for r in sorted(set(included_runs))] if included_runs else (
            sorted([p for p in RUNS_DIR.iterdir() if p.is_dir()]) if RUNS_DIR.exists() else []
        )
        for rdir in run_dirs:
            if not rdir.is_dir():
                continue
            for root, dirs, files in os.walk(rdir):
                dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIR_NAMES]
                for fn in sorted(files):
                    fp = Path(root) / fn
                    zf.write(fp, fp.relative_to(PROJECT_ROOT).as_posix())
                    file_count += 1

    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    return {
        "results_zip": str(out_path),
        "size_mb": size_mb,
        "file_count": file_count,
        "models": included_models,
        "runs": sorted(set(included_runs)),
    }


def import_colab_results(results_zip: str | Path, refresh_daily: bool = True) -> dict[str, Any]:
    """Safely extract outputs/runs and outputs/models from a Colab results zip into local workspace."""
    zpath = Path(results_zip)
    if not zpath.exists():
        raise FileNotFoundError(f"Colab results zip not found: {zpath}")

    extracted_files = 0
    imported_tracks: list[str] = []
    imported_runs: set[str] = set()
    allowed_prefixes = ("outputs/runs/", "outputs/models/")

    with zipfile.ZipFile(zpath, "r") as zf:
        for member in zf.infolist():
            norm = member.filename.replace("\\", "/").lstrip("/")
            if ".." in Path(norm).parts or not norm.startswith(allowed_prefixes):
                continue
            if member.is_dir():
                continue
            dest = (PROJECT_ROOT / norm).resolve()
            # Strict zip-slip boundary check
            if not str(dest).startswith(str(OUTPUTS_DIR.resolve())):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(dest, "wb") as dst:
                dst.write(src.read())
            extracted_files += 1
            parts = Path(norm).parts
            if len(parts) >= 3 and parts[1] == "runs":
                imported_runs.add(parts[2])
            if len(parts) >= 4 and parts[1] == "models" and parts[3] == "deployed_ensemble.json":
                imported_tracks.append(parts[2])

    summaries: list[dict[str, Any]] = []
    for tid in sorted(set(imported_tracks)):
        dep_path = MODELS_DIR / tid / "deployed_ensemble.json"
        if not dep_path.exists():
            continue
        dep = json.loads(dep_path.read_text(encoding="utf-8"))
        rid = dep.get("run_id", "")
        meta = dep.get("run_meta", {})
        gate = (dep.get("deployment_gate") or {}).get("label", "—")
        test_m = {}
        ms_path = RUNS_DIR / rid / "metrics_summary.json"
        if rid and ms_path.exists():
            ms = json.loads(ms_path.read_text(encoding="utf-8"))
            if ms.get("test"):
                test_m = ms["test"][0]
        summaries.append({
            "track_id": tid,
            "run_id": rid,
            "device_used": meta.get("device_used", "unknown"),
            "deployment_gate": gate,
            "test_total_return": test_m.get("total_return"),
            "test_sharpe": test_m.get("sharpe"),
            "test_max_dd": test_m.get("max_drawdown"),
        })

    daily_info = None
    if refresh_daily and imported_tracks:
        from core_platform.scheduler import run_daily_cycle

        daily_info = run_daily_cycle(track_ids=sorted(set(imported_tracks)), offline_only=True, send_notifications=False)

    return {
        "extracted_files": extracted_files,
        "imported_runs": sorted(imported_runs),
        "imported_tracks": sorted(set(imported_tracks)),
        "summaries": summaries,
        "daily_refreshed": daily_info is not None,
    }
