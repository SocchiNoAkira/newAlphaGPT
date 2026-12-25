"""Automated anti-look-ahead tests for ALL 9 specialist tracks."""
from functools import partial

import torch

from core_platform.core_utils.causal import assert_no_lookahead
from tracks.all_weather.factors_ops import compute_features_5b
from tracks.ashare_stocks.factors_ops import compute_features_3
from tracks.bond_duration.factors_ops import compute_features_4a
from tracks.cb_enhance.factors_ops import compute_features_4b
from tracks.etf_global_macro.factors_ops import compute_features_1a
from tracks.etf_sector_cn.factors_ops import compute_features_1b
from tracks.fund_dca.factors_ops import compute_features_4c
from tracks.gold_macro.factors_ops import compute_features_2
from tracks.us_hk_etf.factors_ops import compute_features_5a


def _make_dummy_panel(n: int = 9, t: int = 420):
    g = torch.Generator().manual_seed(123)
    steps = torch.randn((n, t), generator=g) * 0.015 + 0.0003
    close = torch.exp(torch.cumsum(steps, dim=1)) * 10.0
    high = close * (1.0 + torch.rand((n, t), generator=g) * 0.02)
    low = close * (1.0 - torch.rand((n, t), generator=g) * 0.02)
    amount = (torch.rand((n, t), generator=g) * 5e8 + 5e7)
    mask = torch.ones((n, t), dtype=torch.bool)
    if n > 3:
        mask[3, :120] = False
    return {"hfq_close": close, "hfq_high": high, "hfq_low": low, "amount": amount}, mask


def test_track_1a_no_lookahead():
    raw, mask = _make_dummy_panel(9, 420)
    assert assert_no_lookahead(compute_features_1a, raw, mask, check_idx=260, atol=1e-5)["passed"]


def test_track_1b_no_lookahead():
    raw, mask = _make_dummy_panel(15, 420)
    assert assert_no_lookahead(partial(compute_features_1b, benchmark_idx=13), raw, mask, check_idx=260, atol=1e-5)["passed"]


def test_track_2_gold_no_lookahead():
    t = 420
    g = torch.Generator().manual_seed(7)
    gc = torch.exp(torch.cumsum(torch.randn((1, t), generator=g) * 0.01, dim=1)) * 5.0
    raw = {
        "gold_hfq_close": gc,
        "gold_raw_close": gc * 1.1,
        "gold_amount": torch.rand((1, t), generator=g) * 1e9 + 1e7,
        "eq_hfq_close": torch.exp(torch.cumsum(torch.randn((1, t), generator=g) * 0.012, dim=1)) * 4.0,
        "bond_hfq_close": torch.exp(torch.cumsum(torch.randn((1, t), generator=g) * 0.002, dim=1)) * 120.0,
        "us_gc": torch.exp(torch.cumsum(torch.randn((1, t), generator=g) * 0.01, dim=1)) * 2000.0,
        "us_dxy": torch.exp(torch.cumsum(torch.randn((1, t), generator=g) * 0.005, dim=1)) * 100.0,
        "us_tnx": torch.rand((1, t), generator=g) * 2.0 + 2.0,
        "us_cny": torch.rand((1, t), generator=g) * 0.5 + 6.8,
    }
    mask = torch.ones((1, t), dtype=torch.bool)
    rep = assert_no_lookahead(compute_features_2, raw, mask, check_idx=260, atol=1e-5)
    assert rep["passed"], f"Track 2 leaked future data: {rep}"
    # Also verify legacy callers omitting bond_hfq_close still work safely
    raw_legacy = {k: v for k, v in raw.items() if k != "bond_hfq_close"}
    assert assert_no_lookahead(compute_features_2, raw_legacy, mask, check_idx=260, atol=1e-5)["passed"]


def test_track_3_ashare_no_lookahead():
    raw, mask = _make_dummy_panel(20, 380)
    g = torch.Generator().manual_seed(9)
    raw.update({
        "turn": torch.rand((20, 380), generator=g) * 3.0 + 0.2,
        "pe": torch.rand((20, 380), generator=g) * 40.0 + 5.0,
        "pb": torch.rand((20, 380), generator=g) * 5.0 + 0.5,
    })
    rep = assert_no_lookahead(compute_features_3, raw, mask, check_idx=240, atol=1e-4)
    assert rep["passed"] and rep["max_diff_mutated_future"] == 0.0, f"Track 3 leaked future data: {rep}"


def test_track_4a_bond_no_lookahead():
    raw, mask = _make_dummy_panel(7, 380)
    g = torch.Generator().manual_seed(11)
    bd_raw = {
        "hfq_close": raw["hfq_close"],
        "eq_hfq_close": torch.exp(torch.cumsum(torch.randn((1, 380), generator=g) * 0.01, dim=1)) * 4.0,
    }
    rep = assert_no_lookahead(partial(compute_features_4a, long_idx=1, cash_idx=6), bd_raw, mask, check_idx=240, atol=1e-5)
    assert rep["passed"], f"Track 4A leaked future data: {rep}"


def test_track_4b_cb_no_lookahead():
    t = 360
    g = torch.Generator().manual_seed(13)
    cb_raw = {
        "cb_close": torch.rand((18, t), generator=g) * 40.0 + 100.0,
        "cb_amt": torch.rand((18, t), generator=g) * 1e8 + 1e6,
        "stk_hfq": torch.exp(torch.cumsum(torch.randn((18, t), generator=g) * 0.02, dim=1)) * 15.0,
        "double_low": torch.rand((18, t), generator=g) * 50.0 + 115.0,
        "prem_rate": torch.rand((18, t), generator=g) * 0.4 + 0.05,
        "rem_scale": torch.rand((18, t), generator=g) * 10.0 + 2.0,
    }
    mask = torch.ones((18, t), dtype=torch.bool)
    rep = assert_no_lookahead(compute_features_4b, cb_raw, mask, check_idx=220, atol=1e-5)
    assert rep["passed"], f"Track 4B leaked future data: {rep}"


def test_track_4c_fund_dca_no_lookahead():
    raw, mask = _make_dummy_panel(6, 400)
    rep = assert_no_lookahead(compute_features_4c, {"hfq_close": raw["hfq_close"]}, mask, check_idx=260, atol=1e-5)
    assert rep["passed"], f"Track 4C leaked future data: {rep}"


def test_track_5a_us_etf_no_lookahead():
    raw, mask = _make_dummy_panel(7, 400)
    g = torch.Generator().manual_seed(17)
    us_raw = {
        "hfq_close": raw["hfq_close"],
        "amount": raw["amount"],
        "vix": torch.rand((1, 400), generator=g) * 20.0 + 12.0,
        "tnx": torch.rand((1, 400), generator=g) * 2.0 + 2.0,
        "irx": torch.rand((1, 400), generator=g) * 2.0 + 1.0,
    }
    rep = assert_no_lookahead(compute_features_5a, us_raw, mask, check_idx=260, atol=1e-5)
    assert rep["passed"], f"Track 5A leaked future data: {rep}"


def test_track_5b_all_weather_no_lookahead():
    raw, mask = _make_dummy_panel(5, 400)
    rep = assert_no_lookahead(partial(compute_features_5b, eq_idx=0), {"hfq_close": raw["hfq_close"]}, mask, check_idx=260, atol=1e-5)
    assert rep["passed"], f"Track 5B leaked future data: {rep}"


def test_real_snapshot_and_vm_end_to_end_no_lookahead():
    """End-to-end check on REAL snapshots mutating future prices AND tradable_mask AND executing RPNStackVM."""
    from core_platform.core_utils.vm_core import RPNStackVM
    from tracks.etf_global_macro.data_fetcher import load_aligned_panel as load_1a
    from tracks.etf_global_macro.factors_ops import VOCAB_1A
    from tracks.etf_global_macro.train import _build_raw_tensors as raw_1a
    from tracks.etf_sector_cn.data_fetcher import load_aligned_panel as load_1b
    from tracks.etf_sector_cn.factors_ops import VOCAB_1B
    from tracks.etf_sector_cn.train import _build_raw_tensors as raw_1b
    from tracks.gold_macro.data_fetcher import load_aligned_panel as load_2
    from tracks.gold_macro.factors_ops import VOCAB_2
    from tracks.gold_macro.train import _build_raw_tensors as raw_2

    check_idx = 800
    for name, loader, raw_fn, feat_fn, vocab in (
        ("1A", load_1a, raw_1a, compute_features_1a, VOCAB_1A),
        ("1B", load_1b, raw_1b, None, VOCAB_1B),
        ("2", load_2, raw_2, compute_features_2, VOCAB_2),
    ):
        panel = loader(offline_only=True)
        raw, mask = raw_fn(panel)
        eff_feat_fn = partial(compute_features_1b, benchmark_idx=panel["codes"].index(panel["cfg"]["benchmark_code"])) if feat_fn is None else feat_fn
        f_base = eff_feat_fn(raw, mask)
        raw_mut = {k: v.clone() for k, v in raw.items()}
        for k in raw_mut:
            raw_mut[k][..., check_idx + 1 :] = raw_mut[k][..., check_idx + 1 :] * 3.7 + 1.5
        mask_mut = mask.clone()
        mask_mut[..., check_idx + 1 :] = ~mask_mut[..., check_idx + 1 :]
        f_mut = eff_feat_fn(raw_mut, mask_mut)
        diff_f = float((f_base[..., : check_idx + 1] - f_mut[..., : check_idx + 1]).abs().max().item())
        assert diff_f <= 1e-5, f"Real snapshot {name} features leaked future! diff={diff_f}"

        vm = RPNStackVM(vocab)
        # Execute representative multi-op RPN formulas using TS_MEAN/TS_RANK/CS_RANK/DELAY
        op_names = {op.name: vocab.feature_count + idx for idx, op in enumerate(vocab.operators)}
        sample_toks = [0, op_names.get("TS_MEAN_10", op_names.get("TS_MEAN_20", vocab.feature_count))]
        if "TS_RANK_20" in op_names:
            sample_toks.append(op_names["TS_RANK_20"])
        if "CS_RANK" in op_names:
            sample_toks.append(op_names["CS_RANK"])
        s1 = vm.execute(sample_toks, f_base, tradable_mask=mask)
        s2 = vm.execute(sample_toks, f_mut, tradable_mask=mask_mut)
        assert s1 is not None and s2 is not None
        diff_vm = float((s1[:, : check_idx + 1] - s2[:, : check_idx + 1]).abs().max().item())
        assert diff_vm <= 1e-5, f"Real snapshot {name} RPNStackVM leaked future! diff={diff_vm}"
