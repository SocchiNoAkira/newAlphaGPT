"""Tests for Colab GPU-only enforcement, 3D batched causal ops & DAG VM, fused multi-seed
Transformer, all 9 batched GPU scorers, vectorized validation/metrics, and Colab sync.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from core_platform.colab_sync import import_colab_results, pack_colab_bundle
from core_platform.core_utils.causal import (
    cs_rank,
    cs_zscore,
    rolling_mad_norm,
    rolling_slope_r2,
    ts_decay_linear,
    ts_max,
    ts_mean,
    ts_rank,
    ts_std,
)
from core_platform.core_utils.metrics import compute_metrics
from core_platform.core_utils.neural_blocks import (
    BatchedAlphaGPTGenerator,
    BatchedNewtonSchulzLowRankDecay,
    BatchedStableRankMonitor,
)
from core_platform.core_utils.v2_engine import ContestantBModel, compute_forward_rank_target
from core_platform.core_utils.validation import (
    _average_rank_1d,
    rank_average_scores,
    score_matrix_corr,
    select_diverse_ensemble,
)
from core_platform.core_utils.vm_core import RPNStackVM
from core_platform.data_sources.snapshot_manager import SnapshotManager
from core_platform.paths import COLAB_DIR, MODELS_DIR, PROJECT_ROOT, SNAPSHOTS_DIR
from core_platform.registry import discover_tracks
from core_platform.trainer_base import (
    ColabGpuRequiredError,
    require_cuda_device,
    train_rl_population_gpu,
)


def _ref_cs_rank(x: torch.Tensor, mask: torch.Tensor | None) -> np.ndarray:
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


def test_colab_gpu_only_enforcement(monkeypatch: pytest.MonkeyPatch):
    # Reject explicit cpu & auto unconditionally
    with pytest.raises(ColabGpuRequiredError):
        require_cuda_device("cpu")
    with pytest.raises(ColabGpuRequiredError):
        require_cuda_device("auto")
    with pytest.raises(ColabGpuRequiredError):
        require_cuda_device(torch.device("cpu"))

    # Reject cuda when CUDA is unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ColabGpuRequiredError):
        require_cuda_device("cuda")

    from tracks.all_weather.factors_ops import VOCAB_5B
    with pytest.raises(ColabGpuRequiredError):
        train_rl_population_gpu(
            track_tag="5B_refuse",
            arch="looped",
            vocab=VOCAB_5B,
            feat_t=torch.zeros((5, 9, 40)),
            mask_t=torch.ones((5, 40), dtype=torch.bool),
            tr_s=0, tr_e=30,
            tcfg={"formula_len": 5, "batch_size": 16, "lr": 1e-3, "lord_decay": 1e-3, "entropy_coef": 0.02},
            seeds=[42], steps=1,
            batch_tensor_score_fn=lambda m, _d, _r: torch.zeros(m.shape[0]),
            device="cuda",
        )

    # CLI argparse strictly rejects --device cpu
    res_cpu = subprocess.run(
        [sys.executable, "-m", "core_platform.cli", "train", "--track", "all_weather", "--device", "cpu"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_cpu.returncode != 0

    # CLI train fails cleanly with Colab message when no CUDA host GPU is visible
    env_no_cuda = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    res_nocuda = subprocess.run(
        [sys.executable, "-m", "core_platform.cli", "train", "--track", "all_weather"],
        cwd=str(PROJECT_ROOT),
        env=env_no_cuda,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res_nocuda.returncode != 0
    combined = res_nocuda.stdout + res_nocuda.stderr
    assert "Colab" in combined or "CUDA" in combined


def test_vectorized_cs_rank_2d_and_3d_matches_exact_ties_and_masks():
    rng = np.random.default_rng(123)
    x = torch.tensor(rng.integers(-3, 4, size=(15, 40)).astype(np.float32))
    x[:, 0] = 5.0
    x[0, 1] = float("nan")
    x[1, 1] = float("inf")
    x[2, 1] = float("-inf")
    mask = torch.tensor(rng.random((15, 40)) > 0.25, dtype=torch.bool)
    mask[:, 2] = False
    mask[:, 3] = False
    mask[7, 3] = True

    got = cs_rank(x, mask).numpy()
    ref = _ref_cs_rank(x, mask)
    assert np.allclose(got, ref, atol=1e-6), f"Max diff={np.max(np.abs(got - ref))}"

    # 3D batch check with broadcast 2D mask
    x3 = torch.stack([x, -x, x * 2.0 + 1.0], dim=0)
    got3 = cs_rank(x3, mask).numpy()
    for b in range(3):
        assert np.allclose(got3[b], _ref_cs_rank(x3[b], mask), atol=1e-6)


def test_3d_causal_ops_and_batched_vm_parity():
    from tracks.etf_global_macro.factors_ops import VOCAB_1A
    from tracks.gold_macro.factors_ops import VOCAB_2

    rng = np.random.default_rng(11)
    x3 = torch.tensor(rng.uniform(0.5, 5.0, size=(4, 7, 130)).astype(np.float32))
    mask = torch.tensor(rng.random((7, 130)) > 0.1, dtype=torch.bool)

    for fn in (
        lambda t: ts_mean(t, 10),
        lambda t: ts_std(t, 12),
        lambda t: ts_max(t, 8),
        lambda t: ts_decay_linear(t, 5),
        lambda t: ts_rank(t, 15),
        lambda t: rolling_mad_norm(t, 30, clamp_val=4.0),
        lambda t: rolling_slope_r2(t, 20),
        lambda t: cs_zscore(t, mask, clamp_val=3.5),
    ):
        g3 = fn(x3)
        for b in range(4):
            g2 = fn(x3[b])
            assert torch.allclose(g3[b], g2, atol=1e-5), f"3D/2D mismatch in {fn}"

    # Batched DAG RPN VM parity + sub-expression cache hit check
    vm = RPNStackVM(VOCAB_1A)
    feat = torch.randn(7, VOCAB_1A.feature_count, 80)
    f_off = VOCAB_1A.operator_offset
    op_idx = {op.name: f_off + i for i, op in enumerate(VOCAB_1A.operators)}
    formulas = [
        [0, 1, op_idx["SUB"], op_idx["TS_MEAN_10"]],
        [0, 1, op_idx["SUB"], op_idx["CS_RANK"]],
        [2, 3, op_idx["DIV"], op_idx["ABS"]],
        [0, 1, op_idx["ADD"], op_idx["DECAY_5"], op_idx["TS_RANK_20"]],
        [op_idx["ADD"]],  # invalid formula -> skipped cleanly
        [0, op_idx["CS_ZSCORE"]],
    ]
    cache: dict[tuple, torch.Tensor] = {}
    mask_80 = mask[:, :80]
    mats1, valid1 = vm.execute_batch(formulas, feat, tradable_mask=mask_80, subexpr_cache=cache, max_cache_size=64)
    assert valid1 == [0, 1, 2, 3, 5]
    assert len(cache) > 0
    for row_i, fi in enumerate(valid1):
        ref = vm.execute(formulas[fi], feat, tradable_mask=mask_80)
        assert ref is not None
        assert torch.allclose(mats1[row_i], ref, atol=1e-5), f"VM batch mismatch on formula {fi}"

    # Cache hit pass must produce identical tensors
    mats2, valid2 = vm.execute_batch(formulas, feat, tradable_mask=mask_80, subexpr_cache=cache, max_cache_size=64)
    assert valid2 == valid1
    assert torch.allclose(mats1, mats2, atol=1e-6)

    # Track 2 _ts_corr_20 3D check via VOCAB_2
    vm2 = RPNStackVM(VOCAB_2)
    feat2 = torch.randn(1, VOCAB_2.feature_count, 60)
    f2_off = VOCAB_2.operator_offset
    corr_id = f2_off + [op.name for op in VOCAB_2.operators].index("TS_CORR_20")
    fs2 = [[0, 1, corr_id], [2, 3, corr_id]]
    m2, v2 = vm2.execute_batch(fs2, feat2, tradable_mask=torch.ones((1, 60), dtype=torch.bool))
    assert v2 == [0, 1]
    for ri, fi in enumerate(v2):
        assert torch.allclose(m2[ri], vm2.execute(fs2[fi], feat2), atol=1e-5)


def test_batched_transformer_lord_and_rank_monitor():
    model = BatchedAlphaGPTGenerator(
        n_policies=3, vocab_size=26, max_len=7, d_model=32, n_head=4, num_layers=2, d_ff=64,
        arch="looped", num_loops=2, dropout=0.0, seeds=[11, 22, 33],
    )
    mon = BatchedStableRankMonitor(model)
    r0 = mon.compute()
    assert np.isfinite(r0) and r0 > 0.0

    idx = torch.randint(0, 26, (3, 8, 4))
    logits = model(idx)
    assert logits.shape == (3, 8, 26)
    assert logits.dtype == torch.float32

    # Zero loss weight on policy 0 -> policy 0 gradient strictly zero, policy 1 non-zero!
    loss = logits[1].sum()
    loss.backward()
    assert model.head_actor.grad is not None
    assert float(model.head_actor.grad[0].abs().max().item()) == 0.0
    assert float(model.head_actor.grad[1].abs().max().item()) > 0.0
    assert float(model.head_actor.grad[2].abs().max().item()) == 0.0

    # LoRD step runs cleanly on 3D q_proj/k_proj params
    lord = BatchedNewtonSchulzLowRankDecay(model.named_parameters(), decay_rate=1e-2)
    assert len(lord.params) > 0
    lord.step()
    assert np.isfinite(mon.compute())


def test_all_9_batch_scorers_shape_causal_and_finite():
    from tracks.all_weather.backtest import batch_score_aw_tensor
    from tracks.all_weather.data_fetcher import load_aligned_panel as load_5b
    from tracks.ashare_stocks.backtest import batch_score_3_tensor
    from tracks.ashare_stocks.data_fetcher import load_aligned_panel as load_3
    from tracks.bond_duration.backtest import batch_score_bond_tensor
    from tracks.bond_duration.data_fetcher import load_aligned_panel as load_4a
    from tracks.cb_enhance.backtest import batch_score_4b_tensor
    from tracks.cb_enhance.data_fetcher import load_aligned_panel as load_4b
    from tracks.etf_global_macro.backtest import batch_score_1a_tensor
    from tracks.etf_global_macro.data_fetcher import load_aligned_panel as load_1a
    from tracks.etf_sector_cn.backtest import batch_score_1b_tensor
    from tracks.etf_sector_cn.data_fetcher import load_aligned_panel as load_1b
    from tracks.fund_dca.backtest import batch_score_fund_tensor
    from tracks.fund_dca.data_fetcher import load_aligned_panel as load_4c
    from tracks.gold_macro.backtest import batch_score_gold_tensor
    from tracks.gold_macro.data_fetcher import load_aligned_panel as load_2
    from tracks.us_hk_etf.backtest import batch_score_us_tensor
    from tracks.us_hk_etf.data_fetcher import load_aligned_panel as load_5a

    rng = np.random.default_rng(77)

    def _check(name: str, panel: dict, n: int, tr_s: int, tr_e: int, fn, mut_from: int, check_const_icir: bool = False):
        t_len = len(panel["dates"])
        sc = torch.tensor(rng.standard_normal((5, n, t_len)).astype(np.float32))
        if check_const_icir:
            sc_c = torch.zeros((1, n, t_len), dtype=torch.float32)
            assert float(fn(sc_c).item()) == -5.0, f"{name} constant should be -5.0"
        out1 = fn(sc)
        assert out1.shape == (5,), f"{name} bad shape {out1.shape}"
        assert torch.isfinite(out1).all(), f"{name} non-finite output {out1}"
        sc_mut = sc.clone()
        sc_mut[:, :, mut_from:] = 999.0
        out2 = fn(sc_mut)
        assert torch.allclose(out1, out2, atol=1e-6), f"{name} look-ahead leak! diff={(out1 - out2).abs().max().item()}"

    p1a = load_1a(offline_only=True)
    _check("1A", p1a, len(p1a["codes"]), 100, 700, lambda s: batch_score_1a_tensor(s, p1a, 100, 700, rebalance_freq="staggered_biweekly"), 700)
    p1b = load_1b(offline_only=True)
    _check("1B", p1b, len(p1b["codes"]), 100, 700, lambda s: batch_score_1b_tensor(s, p1b, 100, 700, rebalance_freq="staggered_biweekly"), 700)
    p2 = load_2(offline_only=True)
    _check("2", p2, 1, 100, 700, lambda s: batch_score_gold_tensor(s, p2, 100, 700, min_hold_days=5), 701)
    p3 = load_3(offline_only=True)
    _check("3", p3, len(p3["codes"]), 100, 700, lambda s: batch_score_3_tensor(s, p3, 100, 700), 700, check_const_icir=True)
    p4a = load_4a(offline_only=True)
    _check("4A", p4a, len(p4a["codes"]), 100, 700, lambda s: batch_score_bond_tensor(s, p4a, 100, 700), 701)
    p4b = load_4b(offline_only=True)
    _check("4B", p4b, len(p4b["codes"]), 100, 600, lambda s: batch_score_4b_tensor(s, p4b, 100, 600), 600, check_const_icir=True)
    p4c = load_4c(offline_only=True)
    _check("4C", p4c, len(p4c["codes"]), 100, 700, lambda s: batch_score_fund_tensor(s, p4c, 100, 700), 701)
    p5a = load_5a(offline_only=True)
    _check("5A", p5a, len(p5a["codes"]), 100, 700, lambda s: batch_score_us_tensor(s, p5a, 100, 700), 701)
    p5b = load_5b(offline_only=True)
    _check("5B", p5b, len(p5b["codes"]), 100, 700, lambda s: batch_score_aw_tensor(s, p5b, 100, 700), 701)


def test_vectorized_rank_avg_corr_simplex_metrics_and_eval_cache():
    from tracks.all_weather.backtest import (
        project_box_simplex,
        project_box_simplex_batch_np,
        project_box_simplex_batch_tensor,
    )

    rng = np.random.default_rng(5)
    mats = [rng.integers(-2, 3, size=(12, 50)).astype(np.float64) for _ in range(3)]
    mask = rng.random((12, 50)) > 0.2
    got = rank_average_scores(mats, mask)
    ref = np.zeros_like(got)
    for arr in mats:
        for t in range(50):
            m = mask[:, t]
            if m.sum() == 1:
                ref[m, t] += 0.5
            elif m.sum() > 1:
                ref[m, t] += _average_rank_1d(arr[m, t])
    ref /= len(mats)
    assert np.allclose(got, ref, atol=1e-6)

    # Box-simplex batch parity
    w_min = np.array([0.05, 0.05, 0.15, 0.05, 0.05])
    w_max = np.array([0.45, 0.35, 0.65, 0.30, 0.35])
    w_in = rng.uniform(0.0, 0.6, size=(20, 5))
    b_np = project_box_simplex_batch_np(w_in, w_min, w_max)
    b_pt = project_box_simplex_batch_tensor(
        torch.tensor(w_in, dtype=torch.float32),
        torch.tensor(w_min, dtype=torch.float32),
        torch.tensor(w_max, dtype=torch.float32),
    ).numpy()
    for i in range(20):
        r1 = project_box_simplex(w_in[i], w_min, w_max)
        assert np.allclose(b_np[i], r1, atol=1e-6)
        assert np.allclose(b_pt[i], r1, atol=1e-5)

    # Constant cross-section correlation guard
    assert score_matrix_corr(np.full((8, 40), 2.0), rng.normal(size=(8, 40)), np.ones((8, 40), dtype=bool), 0, 39) == 1.0

    # select_diverse_ensemble eval_cache deduplicates calls
    calls = {"n": 0}
    def _eval_fn(_m):
        calls["n"] += 1
        return {"wf_score": 0.5, "mean_sharpe": 0.5, "val_metrics": {}, "val_rets": np.sin(np.arange(40))}
    cands = [{"tokens": [0], "arch": "looped", "train_score": 1.0, "mat": rng.normal(size=(6, 40))}]
    ec: dict = {}
    select_diverse_ensemble(cands, _eval_fn, lambda ms: np.mean(ms, axis=0), None, 0, 39, eval_cache=ec)
    select_diverse_ensemble(cands, _eval_fn, lambda ms: np.mean(ms, axis=0), None, 0, 39, eval_cache=ec)
    assert calls["n"] == 1

    # Fast compute_metrics matches pandas fallback across multi-year series
    dates = pd.bdate_range("2023-01-02", periods=600).strftime("%Y-%m-%d").tolist()
    nav = pd.Series(np.cumprod(1.0 + rng.normal(0.0005, 0.01, size=600)), index=dates)
    m_fast = compute_metrics(nav, "fast")
    nav_ts = nav.copy()
    nav_ts.index = pd.to_datetime(nav_ts.index)
    m_slow = compute_metrics(nav_ts, "slow")
    assert m_fast.yearly_returns == m_slow.yearly_returns
    assert m_fast.start_date == m_slow.start_date and m_fast.end_date == m_slow.end_date


def test_absolute_paths_work_from_any_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    tracks = discover_tracks()
    assert len(tracks) == 9
    sm = SnapshotManager()
    assert sm.base_dir == SNAPSHOTS_DIR
    panel = tracks["etf_global_macro"].module("data_fetcher").load_aligned_panel(offline_only=True)
    assert len(panel["codes"]) >= 3
    if (MODELS_DIR / "etf_global_macro" / "deployed_ensemble.json").exists():
        sig = tracks["etf_global_macro"].module("signal_generator").generate_signal(offline_only=True)
        assert sig.track_id == "etf_global_macro"
        assert len(sig.target_weights) >= 1


def test_colab_notebook_valid_json_and_sync_zip_slip_guard(tmp_path: Path):
    nb_path = COLAB_DIR / "train_on_colab_gpu.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert nb["metadata"].get("accelerator") == "GPU"
        assert len(nb["cells"]) >= 4
        code_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code")
        assert '"--device", "cuda"' in code_src
        assert "--gpu-monitor" in code_src
        assert 'DEVICE = "auto"' not in code_src

    b_zip = tmp_path / "bundle.zip"
    info = pack_colab_bundle(b_zip)
    assert b_zip.exists()
    assert info["snapshot_count"] == 9
    assert info["size_mb"] < 30.0

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../evil.txt", "pwned")
        zf.writestr("random_dir/other.txt", "ignored")
    res = import_colab_results(evil_zip, refresh_daily=False)
    assert res["extracted_files"] == 0
    assert not (PROJECT_ROOT.parent / "evil.txt").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Colab CUDA GPU required")
def test_real_cuda_population_training_and_gbdt_smoke():
    from tracks.all_weather.backtest import batch_score_aw_tensor
    from tracks.all_weather.data_fetcher import load_aligned_panel
    from tracks.all_weather.factors_ops import FEATURE_NAMES_5B, VOCAB_5B, compute_features_5b
    from tracks.all_weather.train import _build_raw_tensors

    panel = load_aligned_panel(offline_only=True)
    raw_dict, mask_t = _build_raw_tensors(panel)
    eq_idx = panel["codes"].index(panel["cfg"]["equity_ref_code"])
    feat_t = compute_features_5b(raw_dict, mask_t, eq_idx=eq_idx)
    tcfg = dict(panel["cfg"]["training"])
    tcfg["batch_size"] = 64

    tops, infos = train_rl_population_gpu(
        track_tag="5B_cuda_smoke",
        arch="looped",
        vocab=VOCAB_5B,
        feat_t=feat_t,
        mask_t=mask_t,
        tr_s=100, tr_e=600,
        tcfg=tcfg,
        seeds=[42, 1025],
        steps=2,
        batch_tensor_score_fn=lambda m, _d, _r: batch_score_aw_tensor(m, panel, 100, 600),
        device="cuda",
        top_n=5, log_every=2,
    )
    assert len(tops) == 2 and all(len(t) >= 1 for t in tops)
    assert all("cuda" in inf["device"] for inf in infos)

    # CUDA GBDT split finder smoke test
    hfq_open = panel["hfq_open"].values.T.astype(np.float64)
    tgt, vmask = compute_forward_rank_target(hfq_open, panel["tradable_mask"], horizons=(20,), weights=(1.0,))
    mb = ContestantBModel.fit(
        feat_t.numpy(), panel["tradable_mask"], tgt, vmask, 100, 600,
        FEATURE_NAMES_5B, purge_days=22, seed=42, device="cuda",
    )
    pred = mb.predict_rank_matrix(feat_t.numpy(), panel["tradable_mask"])
    assert np.isfinite(pred).all()
