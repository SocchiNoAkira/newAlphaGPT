"""Tests for GPU-vectorized operators, trainer_base, absolute PROJECT_ROOT paths, and Colab sync."""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from core_platform.colab_sync import import_colab_results, pack_colab_bundle, pack_colab_results
from core_platform.core_utils.causal import cs_rank
from core_platform.data_sources.snapshot_manager import SnapshotManager
from core_platform.paths import COLAB_DIR, PROJECT_ROOT, SNAPSHOTS_DIR
from core_platform.registry import discover_tracks
from core_platform.trainer_base import resolve_device, train_rl_arch


def _ref_cs_rank(x: torch.Tensor, mask: torch.Tensor | None) -> np.ndarray:
    """Reference column-by-column exact average-tie rank in [0, 1]."""
    arr = np.nan_to_num(x.numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    n, t = arr.shape
    m = np.ones((n, t), dtype=bool) if mask is None else mask.numpy().astype(bool)
    out = np.zeros((n, t), dtype=np.float32)
    for col in range(t):
        valid = np.where(m[:, col])[0]
        cnt = len(valid)
        if cnt == 0:
            continue
        if cnt == 1:
            out[valid[0], col] = 0.5
            continue
        vals = arr[valid, col]
        order = np.argsort(vals, kind="mergesort")
        svals = vals[order]
        i = 0
        denom = float(cnt - 1)
        while i < cnt:
            j = i + 1
            while j < cnt and svals[j] == svals[i]:
                j += 1
            avg_rk = 0.5 * (i + j - 1) / denom
            out[valid[order[i:j]], col] = avg_rk
            i = j
    return out


def test_vectorized_cs_rank_matches_exact_ties_and_masks():
    rng = np.random.default_rng(123)
    # Mix continuous values, heavy ties, all-ties, 1-valid, 0-valid, NaNs and Infs
    x = torch.tensor(rng.integers(-3, 4, size=(15, 40)).astype(np.float32))
    x[:, 0] = 5.0  # all tied
    x[0, 1] = float("nan")
    x[1, 1] = float("inf")
    x[2, 1] = float("-inf")
    mask = torch.tensor(rng.random((15, 40)) > 0.25, dtype=torch.bool)
    mask[:, 2] = False  # 0 valid
    mask[:, 3] = False
    mask[7, 3] = True   # 1 valid

    got = cs_rank(x, mask).numpy()
    ref = _ref_cs_rank(x, mask)
    assert np.allclose(got, ref, atol=1e-6), f"Max diff={np.max(np.abs(got - ref))}"


def test_fast_rank_icir_tensor_causal_and_informative():
    from tracks.ashare_stocks.backtest import fast_rank_icir, fast_rank_icir_tensor
    from tracks.ashare_stocks.data_fetcher import load_aligned_panel

    panel = load_aligned_panel(offline_only=True)
    n, t_len = panel["hfq_close"].shape
    rng = np.random.default_rng(7)
    score = rng.standard_normal((n, t_len)).astype(np.float32)

    s_np = fast_rank_icir(score, panel, 100, 700)
    s_t = fast_rank_icir_tensor(torch.tensor(score), panel, 100, 700)
    assert abs(s_np - s_t) < 1e-6

    # Mutate strictly after train_e -> reward must be 100% invariant
    score_mut = score.copy()
    score_mut[:, 700:] = 999.0
    s_mut = fast_rank_icir_tensor(torch.tensor(score_mut), panel, 100, 700)
    assert abs(s_t - s_mut) < 1e-6


def test_fast_cb_icir_tensor_causal():
    from tracks.cb_enhance.backtest import fast_cb_icir, fast_cb_icir_tensor
    from tracks.cb_enhance.data_fetcher import load_aligned_panel

    panel = load_aligned_panel(offline_only=True)
    n, t_len = panel["cb_close"].shape
    rng = np.random.default_rng(9)
    score = rng.standard_normal((n, t_len)).astype(np.float32)

    s_np = fast_cb_icir(score, panel, 100, 600)
    s_t = fast_cb_icir_tensor(torch.tensor(score), panel, 100, 600)
    assert abs(s_np - s_t) < 1e-6

    score_mut = score.copy()
    score_mut[:, 600:] = -999.0
    assert abs(s_t - fast_cb_icir_tensor(torch.tensor(score_mut), panel, 100, 600)) < 1e-6


def test_absolute_paths_work_from_any_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    tracks = discover_tracks()
    assert len(tracks) == 9
    sm = SnapshotManager()
    assert sm.base_dir == SNAPSHOTS_DIR
    # Signal generator should still locate deployed model regardless of CWD
    sig = tracks["etf_global_macro"].module("signal_generator").generate_signal(offline_only=True)
    assert sig.track_id == "etf_global_macro"
    assert len(sig.target_weights) >= 1


def test_trainer_base_device_and_smoke():
    from tracks.all_weather.backtest import fast_score_aw
    from tracks.all_weather.data_fetcher import load_aligned_panel
    from tracks.all_weather.factors_ops import VOCAB_5B, compute_features_5b
    from tracks.all_weather.train import _build_raw_tensors

    dev = resolve_device("auto")
    assert dev.type in ("cpu", "cuda")

    panel = load_aligned_panel(offline_only=True)
    raw_dict, mask_t = _build_raw_tensors(panel)
    eq_idx = panel["codes"].index(panel["cfg"]["equity_ref_code"])
    feat_t = compute_features_5b(raw_dict, mask_t, eq_idx=eq_idx)

    tcfg = dict(panel["cfg"]["training"])
    tcfg["batch_size"] = 16
    top, info = train_rl_arch(
        track_tag="5B_smoke", arch="looped", vocab=VOCAB_5B, feat_t=feat_t, mask_t=mask_t,
        tr_s=100, tr_e=600, tcfg=tcfg, seed=42, steps=2,
        score_fn=lambda arr, _r, _d: fast_score_aw(arr, panel, 100, 600),
        device="cpu", top_n=5, log_every=2,
    )
    assert len(top) >= 1
    assert "cpu" in info["device"]


def test_colab_notebook_valid_json_and_sync_zip_slip_guard(tmp_path: Path):
    nb_path = COLAB_DIR / "train_on_colab_gpu.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"].get("accelerator") == "GPU"
    assert len(nb["cells"]) >= 4

    # Pack bundle into tmp_path and inspect
    b_zip = tmp_path / "bundle.zip"
    info = pack_colab_bundle(b_zip)
    assert b_zip.exists()
    assert info["snapshot_count"] == 9
    assert info["size_mb"] < 30.0

    # Verify zip-slip protection in import_colab_results
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../evil.txt", "pwned")
        zf.writestr("random_dir/other.txt", "ignored")
    res = import_colab_results(evil_zip, refresh_daily=False)
    assert res["extracted_files"] == 0
    assert not (PROJECT_ROOT.parent / "evil.txt").exists()
