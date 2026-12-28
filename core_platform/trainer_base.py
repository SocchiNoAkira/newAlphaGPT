"""Unified GPU-accelerated REINFORCE + LoRD trainer base & 6-file traceable bundle writer.

Consolidates duplicated neural search, device management (CPU / CUDA GPU), seeding,
and traceable artifact output across all 9 specialist tracks while keeping every
track's custom factors, operators, backtester, and trading rules 100% independent.
"""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

from core_platform.core_utils.neural_blocks import (
    AlphaGPTGenerator,
    NewtonSchulzLowRankDecay,
    StableRankMonitor,
)
from core_platform.core_utils.vm_core import FormulaVocab, RPNActionMasker, RPNStackVM, strip_eos
from core_platform.paths import MODELS_DIR, RUNS_DIR
from core_platform.report_builder import build_offline_report_html


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve training device ('auto' -> CUDA GPU when available, else CPU)."""
    if isinstance(device, torch.device):
        return device
    req = str(device or "auto").strip().lower()
    if req in ("auto", "gpu"):
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(req)
        print(f"[Device] Requested '{req}' but CUDA is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device("cpu")


def describe_device(dev: torch.device) -> str:
    """Human-readable device tag recorded in run_meta.json."""
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        return f"cuda:{idx} ({props.name}, {vram_gb:.1f}GB)"
    return f"cpu ({torch.get_num_threads()} threads)"


def date_idx(dates: list[str], target: str, is_end: bool = False) -> int:
    """Find inclusive start/end index in sorted YYYY-MM-DD date list."""
    if is_end:
        idxs = [i for i, d in enumerate(dates) if d <= target]
        return idxs[-1] if idxs else len(dates) - 1
    idxs = [i for i, d in enumerate(dates) if d >= target]
    return idxs[0] if idxs else 0


def seed_everything(seed: int) -> np.random.Generator:
    """Deterministically seed Python, NumPy, and PyTorch (CPU + CUDA)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    return np.random.default_rng(seed)


def train_rl_arch(
    *,
    track_tag: str,
    arch: str,
    vocab: FormulaVocab,
    feat_t: torch.Tensor,
    mask_t: torch.Tensor,
    tr_s: int,
    tr_e: int,
    tcfg: dict[str, Any],
    seed: int,
    steps: int,
    score_fn: Callable[[np.ndarray, np.random.Generator, bool], float] | None = None,
    tensor_score_fn: Callable[[torch.Tensor], float] | None = None,
    device: str | torch.device = "auto",
    is_1d: bool = False,
    dropout_prob: float = 0.0,
    top_n: int = 45,
    log_every: int = 15,
    metric_label: str = "best",
    track_ranks: bool = False,
    allow_eos: bool = False,
    min_len: int = 2,
    length_penalty: float = 0.0,
    min_cs_std: float = 1e-4,
) -> tuple[list[tuple[float, list[int]]], dict[str, Any]]:
    """Run REINFORCE + optional LoRD formula search on CPU or CUDA GPU.

    Either `tensor_score_fn` (zero-copy on-device PyTorch scorer, fastest on GPU)
    or `score_fn` (NumPy stateful backtest scorer) must be supplied.
    """
    if score_fn is None and tensor_score_fn is None:
        raise ValueError("Either score_fn or tensor_score_fn must be provided")

    rng = seed_everything(seed)
    dev = resolve_device(device)
    f_len = int(tcfg["formula_len"])
    bs = int(tcfg["batch_size"])

    feat_dev = feat_t.to(dev, non_blocking=(dev.type == "cuda"))
    mask_dev = mask_t.to(dev, non_blocking=(dev.type == "cuda"))

    act_vocab_size = vocab.size + 1 if allow_eos else vocab.size
    model = AlphaGPTGenerator(
        vocab_size=act_vocab_size,
        max_len=f_len,
        d_model=64,
        n_head=4,
        num_layers=2,
        d_ff=128,
        arch=arch,
        num_loops=2 if arch == "looped" else 1,
        dropout=0.1,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]))
    lord = (
        NewtonSchulzLowRankDecay(model.named_parameters(), decay_rate=float(tcfg["lord_decay"]))
        if arch == "looped"
        else None
    )
    rank_mon = StableRankMonitor(model) if track_ranks else None
    masker = RPNActionMasker(vocab, max_len=f_len, device=dev, allow_eos=allow_eos, min_len=min_len)
    vm = RPNStackVM(vocab)

    seen_cache: dict[tuple[int, ...], float] = {}
    hall_of_fame: dict[tuple[int, ...], float] = {}
    ranks_hist: list[float] = []
    ent_coef = float(tcfg["entropy_coef"])
    mask_slice = mask_dev[:, tr_s:tr_e]

    def _has_signal_variance(mat: torch.Tensor) -> bool:
        if is_1d:
            return float(mat[0, tr_s:tr_e].std().item()) >= min_cs_std
        sub = mat[:, tr_s:tr_e]
        m_f = mask_slice.to(sub.dtype)
        cnt = m_f.sum(dim=0, keepdim=True)
        valid_col = (cnt.squeeze(0) >= 2.0)
        if not bool(valid_col.any().item()):
            return float(sub.std().item()) >= min_cs_std
        cnt_s = cnt.clamp(min=1.0)
        mean = (sub * m_f).sum(dim=0, keepdim=True) / cnt_s
        var = (((sub - mean) * m_f) ** 2).sum(dim=0, keepdim=True) / cnt_s
        cs_std = torch.sqrt(var.squeeze(0).clamp(min=0.0))[valid_col].mean()
        return float(cs_std.item()) >= min_cs_std

    def _eval_mat(mat: torch.Tensor, use_drp: bool) -> float:
        if tensor_score_fn is not None:
            return float(tensor_score_fn(mat))
        arr = mat[0].detach().cpu().numpy() if is_1d else mat.detach().cpu().numpy()
        return float(score_fn(arr, rng, use_drp))  # type: ignore[misc]

    for step in range(steps):
        stack_h = torch.zeros(bs, dtype=torch.long, device=dev)
        finished = torch.zeros(bs, dtype=torch.bool, device=dev)
        inp = torch.full((bs, 1), model.bos_token_id, dtype=torch.long, device=dev)
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        active_masks: list[torch.Tensor] = []
        tokens_seq: list[torch.Tensor] = []

        for s in range(f_len):
            active_now = ~finished
            logits = model(inp)
            mask = masker.build_mask(stack_h, s, finished=finished) if allow_eos else masker.build_mask(stack_h, s)
            dist = Categorical(logits=logits + mask)
            act = dist.sample()
            log_probs.append(dist.log_prob(act))
            entropies.append(dist.entropy())
            active_masks.append(active_now)
            tokens_seq.append(act)
            inp = torch.cat([inp, act.unsqueeze(1)], dim=1)
            stack_h = masker.update_heights(stack_h, act)
            if allow_eos:
                finished = finished | (act == masker.eos_token_id)

        seqs_cpu = torch.stack(tokens_seq, dim=1).detach().cpu().tolist()
        rewards_list = [0.0] * bs

        unique_map: dict[tuple[int, ...], list[int]] = {}
        for i, seq in enumerate(seqs_cpu):
            clean = strip_eos(seq, vocab) if allow_eos else [int(x) for x in seq]
            key = tuple(clean)
            unique_map.setdefault(key, []).append(i)

        use_dropout = (dropout_prob > 0.0) and (rng.random() < dropout_prob)
        for key, idxs in unique_map.items():
            if not key:
                r_val = -5.0
            elif not use_dropout and key in seen_cache:
                r_val = seen_cache[key]
            else:
                mat = vm.execute(list(key), feat_dev, tradable_mask=mask_dev)
                if mat is None or not _has_signal_variance(mat):
                    r_val = -5.0
                else:
                    r_val = _eval_mat(mat, use_dropout)
                    if length_penalty > 0.0 and r_val > -4.5:
                        r_val -= length_penalty * max(0, len(key) - min_len)
                if not use_dropout:
                    seen_cache[key] = r_val
                    if r_val > hall_of_fame.get(key, -1e9):
                        hall_of_fame[key] = r_val
                elif mat is not None and key not in seen_cache and r_val > -1.0:
                    # Do NOT discard strong formulas discovered on dropout steps!
                    clean_r = _eval_mat(mat, False)
                    if length_penalty > 0.0 and clean_r > -4.5:
                        clean_r -= length_penalty * max(0, len(key) - min_len)
                    seen_cache[key] = clean_r
                    if clean_r > hall_of_fame.get(key, -1e9):
                        hall_of_fame[key] = clean_r
            for idx_b in idxs:
                rewards_list[idx_b] = r_val

        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=dev)
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
        active_f = torch.stack(active_masks, dim=1).to(torch.float32)
        seq_lp = (torch.stack(log_probs, dim=1) * active_f).sum(dim=1)
        seq_ent = (torch.stack(entropies, dim=1) * active_f).sum(dim=1)
        pg_loss = -(seq_lp * adv).mean()
        # Sum entropy over active steps (fixes 7x accidental shrinkage from .mean()!)
        ent_loss = -ent_coef * seq_ent.mean()
        loss = pg_loss + ent_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if lord is not None:
            lord.step()

        if step % log_every == 0 or step == steps - 1:
            top_score = max(hall_of_fame.values()) if hall_of_fame else -5.0
            if rank_mon is not None:
                rk = rank_mon.compute()
                ranks_hist.append(rk)
                print(
                    f"  [{track_tag} {arch}] step {step+1:3d}/{steps} | "
                    f"avg_rew={rewards.mean().item():.3f} | {metric_label}={top_score:.3f} | "
                    f"unique={len(hall_of_fame)} | rank={rk:.2f}"
                )
            else:
                print(
                    f"  [{track_tag} {arch}] step {step+1:3d}/{steps} | "
                    f"{metric_label}={top_score:.3f} | unique={len(hall_of_fame)}"
                )

    top_items = sorted(((sc, list(k)) for k, sc in hall_of_fame.items()), key=lambda x: x[0], reverse=True)
    info = {
        "arch": arch,
        "device": describe_device(dev),
        "unique_evaluated": len(hall_of_fame),
        "ranks": ranks_hist,
    }
    return top_items[:top_n], info


def save_track_bundle(
    *,
    track_id: str,
    track_name: str,
    seed: int,
    run_meta: dict[str, Any],
    audit_checks: dict[str, Any],
    ensemble_formulas: list[dict[str, Any]],
    metrics_by_split: dict[str, Any],
    nav_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    split_dates: dict[str, Any],
    gate: dict[str, Any],
    run_id: str | None = None,
    extra_deploy_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the complete 6-file traceable bundle + report.html + deployed_ensemble.json."""
    rid = run_id or f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{track_id}_s{seed}"
    run_meta = dict(run_meta)
    run_meta["run_id"] = rid

    run_dir: Path = RUNS_DIR / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "audit_checks.json").write_text(json.dumps(audit_checks, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "ensemble_formulas.json").write_text(json.dumps(ensemble_formulas, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "metrics_summary.json").write_text(json.dumps(metrics_by_split, ensure_ascii=False, indent=2), encoding="utf-8")
    nav_df.to_csv(run_dir / "daily_nav.csv", index=False, encoding="utf-8-sig")
    trades_df.to_csv(run_dir / "trade_ledger.csv", index=False, encoding="utf-8-sig")

    report_html = build_offline_report_html(
        track_name=track_name,
        run_meta=run_meta,
        audit_checks=audit_checks,
        ensemble_formulas=ensemble_formulas,
        nav_df=nav_df,
        metrics_by_split=metrics_by_split,
        trades_df=trades_df,
        split_dates=split_dates,
    )
    (run_dir / "report.html").write_text(report_html, encoding="utf-8")

    model_dir: Path = MODELS_DIR / track_id
    model_dir.mkdir(parents=True, exist_ok=True)
    deploy_payload: dict[str, Any] = {
        "run_id": rid,
        "run_meta": run_meta,
        "ensemble_formulas": ensemble_formulas,
        "deployment_gate": gate,
    }
    if extra_deploy_fields:
        deploy_payload.update(extra_deploy_fields)
    (model_dir / "deployed_ensemble.json").write_text(json.dumps(deploy_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "run_dir": str(run_dir),
        "run_meta": run_meta,
        "audit_checks": audit_checks,
        "ensemble_formulas": ensemble_formulas,
        "metrics_by_split": metrics_by_split,
    }
