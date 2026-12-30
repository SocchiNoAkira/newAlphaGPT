"""Colab CUDA GPU-only fused multi-seed REINFORCE + LoRD trainer base & 6-file traceable bundle writer.

Policy (hard requirement):
  - All neural formula search & model training MUST run on a Google Colab CUDA GPU.
  - Local CPU training code paths and automatic CPU fallbacks have been completely removed.
  - Trains all `P` seeds simultaneously in ONE fused batched Transformer + DAG-cached RPN VM
    + batched pure-PyTorch GPU scorer pass to saturate Colab T4 / L4 / A100 GPUs.
"""
from __future__ import annotations

import json
import math
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

from core_platform.core_utils.neural_blocks import (
    BatchedAlphaGPTGenerator,
    BatchedNewtonSchulzLowRankDecay,
    BatchedStableRankMonitor,
)
from core_platform.core_utils.vm_core import FormulaVocab, RPNActionMasker, RPNStackVM, strip_eos
from core_platform.paths import MODELS_DIR, RUNS_DIR
from core_platform.report_builder import build_offline_report_html


class ColabGpuRequiredError(RuntimeError):
    """Raised whenever training is attempted without a Google Colab / CUDA GPU."""


_COLAB_MSG = (
    "本项目已禁用本地 CPU 训练，所有训练必须在 Google Colab CUDA GPU 上执行。\n"
    "请按以下 3 步运行：\n"
    "  1) 本地打包数据：python -m core_platform.cli pack-colab\n"
    "  2) 打开 colab/train_on_colab_gpu.ipynb（选择 T4 / L4 / A100 GPU）全部运行\n"
    "  3) 本地一键导入结果：python -m core_platform.cli import-colab outputs/colab/outputs_colab_results.zip"
)


def configure_cuda_performance() -> None:
    """Enable TF32 tensor cores and high-throughput cuDNN/matmul settings on CUDA GPUs."""
    if not torch.cuda.is_available():
        return
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def require_cuda_device(device: str | torch.device = "cuda") -> torch.device:
    """Strictly validate CUDA GPU availability and reject 'cpu' / 'auto' / missing CUDA."""
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ColabGpuRequiredError(f"拒绝使用非 CUDA 设备 '{device}'。\n{_COLAB_MSG}")
        req = str(device)
    else:
        req = str(device or "").strip().lower()
        if not req.startswith("cuda"):
            raise ColabGpuRequiredError(f"拒绝使用训练设备 '{device}'（仅允许 'cuda' 或 'cuda:<idx>'）。\n{_COLAB_MSG}")
    if not torch.cuda.is_available():
        raise ColabGpuRequiredError(f"当前环境未检测到可用 CUDA GPU（请求设备='{req}'）。\n{_COLAB_MSG}")
    dev = torch.device(req)
    configure_cuda_performance()
    return dev


def describe_device(dev: torch.device) -> str:
    """Human-readable CUDA GPU device tag recorded in run_meta.json."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise ColabGpuRequiredError(f"无法描述非 CUDA 训练设备 '{dev}'。\n{_COLAB_MSG}")
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    vram_gb = props.total_memory / (1024 ** 3)
    return f"cuda:{idx} ({props.name}, {vram_gb:.1f}GB)"


def _read_host_ram_gb() -> float:
    """Best-effort host RAM detection (Linux /proc/meminfo on Colab, fallback 12.0 GB)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return kb / (1024.0 * 1024.0)
        except Exception:
            pass
    return 12.0


def get_gpu_runtime_profile(
    dev: torch.device,
    active_workers: int | None = None,
) -> dict[str, Any]:
    """Auto-tune parallel track concurrency, batch size per seed, cache cap & bf16 AMP for Colab GPUs."""
    dev = require_cuda_device(dev)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    vram_gb = props.total_memory / (1024 ** 3)
    sm_count = int(getattr(props, "multi_processor_count", 0))
    cpu_count = int(os.cpu_count() or 2)
    ram_gb = _read_host_ram_gb()

    rec_parallel = min(9, max(1, int(vram_gb // 2.2)), max(1, int(ram_gb // 2.4)))
    if active_workers is None:
        workers = max(1, int(os.environ.get("NEWALPHAGPT_GPU_WORKERS", "1") or "1"))
    else:
        workers = max(1, int(active_workers))

    if workers <= 2:
        bs_per_seed = 512 if vram_gb >= 20.0 else 384
        cache_max = 2048 if vram_gb >= 20.0 else 768
    elif workers <= 5:
        bs_per_seed = 384 if vram_gb >= 20.0 else 256
        cache_max = 1024 if vram_gb >= 20.0 else 384
    else:
        bs_per_seed = 384 if vram_gb >= 35.0 else 256
        cache_max = 1024 if vram_gb >= 35.0 else 512

    use_bf16 = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
    return {
        "device": describe_device(dev),
        "vram_gb": round(vram_gb, 2),
        "sm_count": sm_count,
        "cpu_count": cpu_count,
        "host_ram_gb": round(ram_gb, 2),
        "active_workers": workers,
        "recommended_parallel_tracks": rec_parallel,
        "batch_size_per_seed": bs_per_seed,
        "subexpr_cache_max": cache_max,
        "use_bf16": use_bf16,
    }


def date_idx(dates: list[str], target: str, is_end: bool = False) -> int:
    """Find inclusive start/end index in sorted YYYY-MM-DD date list."""
    if is_end:
        idxs = [i for i, d in enumerate(dates) if d <= target]
        return idxs[-1] if idxs else len(dates) - 1
    idxs = [i for i, d in enumerate(dates) if d >= target]
    return idxs[0] if idxs else 0


def seed_everything(seed: int) -> np.random.Generator:
    """Deterministically seed Python, NumPy, and PyTorch (CUDA + host RNG)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    return np.random.default_rng(seed)


def _has_signal_variance_batch(
    mats: torch.Tensor,
    mask_slice: torch.Tensor,
    tr_s: int,
    tr_e: int,
    is_1d: bool,
    min_cs_std: float,
) -> torch.Tensor:
    """Pure-GPU batched signal variance filter returning bool tensor [U] with zero host syncs."""
    u = mats.shape[0]
    if u == 0:
        return torch.empty(0, dtype=torch.bool, device=mats.device)
    if is_1d:
        return mats[:, 0, tr_s:tr_e].std(dim=1) >= min_cs_std
    sub = mats[:, :, tr_s:tr_e]  # [U, N, L]
    m_f = mask_slice.to(sub.dtype).unsqueeze(0)  # [1, N, L]
    cnt = m_f.sum(dim=1, keepdim=True)  # [1, 1, L]
    valid_col = cnt.squeeze(0).squeeze(0) >= 2.0  # [L]
    if not bool(valid_col.any().item()):
        return sub.reshape(u, -1).std(dim=1) >= min_cs_std
    cnt_s = cnt.clamp(min=1.0)
    mean = (sub * m_f).sum(dim=1, keepdim=True) / cnt_s
    var = (((sub - mean) * m_f) ** 2).sum(dim=1, keepdim=True) / cnt_s
    cs_std = torch.sqrt(var.squeeze(1).clamp(min=0.0))[:, valid_col].mean(dim=1)
    return cs_std >= min_cs_std


def train_rl_population_gpu(
    *,
    track_tag: str,
    arch: str,
    vocab: FormulaVocab,
    feat_t: torch.Tensor,
    mask_t: torch.Tensor,
    tr_s: int,
    tr_e: int,
    tcfg: dict[str, Any],
    seeds: list[int],
    steps: int,
    batch_tensor_score_fn: Callable[[torch.Tensor, bool, np.random.Generator], torch.Tensor],
    device: str | torch.device = "cuda",
    is_1d: bool = False,
    dropout_prob: float = 0.0,
    top_n: int = 40,
    log_every: int = 15,
    metric_label: str = "best",
    track_ranks: bool = False,
    allow_eos: bool = True,
    min_len: int = 2,
    length_penalty: float = 0.03,
    min_cs_std: float = 1e-4,
    subexpr_cache: dict[tuple, torch.Tensor] | None = None,
) -> tuple[list[list[tuple[float, list[int]]]], list[dict[str, Any]]]:
    """Fused multi-seed REINFORCE + LoRD formula search running strictly on CUDA GPU.

    Trains all `P = len(seeds)` independent policies simultaneously in one batched Transformer
    forward/backward pass, deduplicates formulas across the entire `[P, B]` population, executes
    all unique formulas via DAG-cached `vm.execute_batch`, and scores them in ONE GPU tensor call.
    Per-seed `hall_of_fame[p]` stays strictly isolated to formulas sampled by policy `p`.
    """
    dev = require_cuda_device(device)
    profile = get_gpu_runtime_profile(dev)
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    p_cnt = len(seed_list)
    rng = seed_everything(seed_list[0])
    f_len = int(tcfg["formula_len"])
    bs = max(int(tcfg.get("batch_size", 128)), int(profile["batch_size_per_seed"]))
    if int(profile["active_workers"]) >= 6 and float(profile["vram_gb"]) < 35.0 and p_cnt >= 4:
        bs = min(bs, max(128, 960 // p_cnt))
    cache_max = int(profile["subexpr_cache_max"])
    use_bf16 = bool(profile["use_bf16"])

    feat_dev = feat_t.to(dev, non_blocking=True)
    mask_dev = mask_t.to(dev, non_blocking=True)
    mask_slice = mask_dev[:, tr_s:tr_e]

    act_vocab_size = vocab.size + 1 if allow_eos else vocab.size
    model = BatchedAlphaGPTGenerator(
        n_policies=p_cnt,
        vocab_size=act_vocab_size,
        max_len=f_len,
        d_model=64,
        n_head=4,
        num_layers=2,
        d_ff=128,
        arch=arch,
        num_loops=2 if arch == "looped" else 1,
        dropout=0.1,
        seeds=seed_list,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]))
    lord = (
        BatchedNewtonSchulzLowRankDecay(model.named_parameters(), decay_rate=float(tcfg["lord_decay"]))
        if arch == "looped"
        else None
    )
    rank_mon = BatchedStableRankMonitor(model) if track_ranks else None
    masker = RPNActionMasker(vocab, max_len=f_len, device=dev, allow_eos=allow_eos, min_len=min_len)
    vm = RPNStackVM(vocab)

    seen_cache: dict[tuple[int, ...], float] = {}
    halls: list[dict[tuple[int, ...], float]] = [{} for _ in range(p_cnt)]
    ranks_hist: list[float] = []
    ent_coef = float(tcfg["entropy_coef"])
    grad_clip = float(math.sqrt(max(p_cnt, 1)))
    total_samples = p_cnt * bs
    dev_str = describe_device(dev)

    for step in range(steps):
        stack_h = torch.zeros(total_samples, dtype=torch.long, device=dev)
        finished = torch.zeros(total_samples, dtype=torch.bool, device=dev)
        inp = torch.full((p_cnt, bs, 1), model.bos_token_id, dtype=torch.long, device=dev)
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        active_masks: list[torch.Tensor] = []
        tokens_seq: list[torch.Tensor] = []

        for s in range(f_len):
            active_now = ~finished
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_pb = model(inp)
            else:
                logits_pb = model(inp)
            logits_flat = logits_pb.reshape(total_samples, act_vocab_size)
            mask = (
                masker.build_mask(stack_h, s, finished=finished)
                if allow_eos
                else masker.build_mask(stack_h, s)
            )
            dist = Categorical(logits=logits_flat + mask)
            act = dist.sample()
            log_probs.append(dist.log_prob(act))
            entropies.append(dist.entropy())
            active_masks.append(active_now)
            tokens_seq.append(act)
            inp = torch.cat([inp, act.view(p_cnt, bs, 1)], dim=2)
            stack_h = masker.update_heights(stack_h, act)
            if allow_eos:
                finished = finished | (act == masker.eos_token_id)

        # Single host transfer of sampled token IDs per step
        seqs_cpu = torch.stack(tokens_seq, dim=1).detach().cpu().tolist()
        unique_map: dict[tuple[int, ...], list[int]] = {}
        policy_keys: list[set[tuple[int, ...]]] = [set() for _ in range(p_cnt)]
        for flat_i, seq in enumerate(seqs_cpu):
            clean = strip_eos(seq, vocab) if allow_eos else [int(x) for x in seq]
            key = tuple(clean)
            unique_map.setdefault(key, []).append(flat_i)
            policy_keys[flat_i // bs].add(key)

        use_dropout = (dropout_prob > 0.0) and (rng.random() < dropout_prob)
        unique_rewards: dict[tuple[int, ...], float] = {}
        to_eval_keys: list[tuple[int, ...]] = []
        to_eval_seqs: list[list[int]] = []

        for key in unique_map:
            if not key:
                unique_rewards[key] = -5.0
            elif not use_dropout and key in seen_cache:
                unique_rewards[key] = seen_cache[key]
            else:
                to_eval_keys.append(key)
                to_eval_seqs.append(list(key))

        if to_eval_seqs:
            mats, valid_idxs = vm.execute_batch(
                to_eval_seqs,
                feat_dev,
                tradable_mask=mask_dev,
                subexpr_cache=subexpr_cache,
                max_cache_size=cache_max,
            )
            eval_r_map: dict[int, float] = {}
            drop_recheck_pos: list[int] = []
            drop_recheck_idx: list[int] = []

            if mats.shape[0] > 0:
                var_ok = _has_signal_variance_batch(mats, mask_slice, tr_s, tr_e, is_1d, min_cs_std)
                ok_pos = torch.nonzero(var_ok, as_tuple=False).squeeze(1)
                if ok_pos.numel() > 0:
                    mats_ok = mats.index_select(0, ok_pos)
                    raw_scores = batch_tensor_score_fn(mats_ok, use_dropout, rng).to(torch.float32)
                    if length_penalty > 0.0:
                        ok_pos_cpu = ok_pos.detach().cpu().tolist()
                        lens_t = torch.tensor(
                            [max(0, len(to_eval_seqs[valid_idxs[pos]]) - min_len) for pos in ok_pos_cpu],
                            dtype=torch.float32,
                            device=dev,
                        )
                        scores_pen = torch.where(raw_scores > -4.5, raw_scores - length_penalty * lens_t, raw_scores)
                    else:
                        ok_pos_cpu = ok_pos.detach().cpu().tolist()
                        scores_pen = raw_scores

                    # Single GPU->CPU reward transfer per step
                    scores_cpu = scores_pen.detach().cpu().tolist()
                    for j_local, pos in enumerate(ok_pos_cpu):
                        orig_i = valid_idxs[pos]
                        rv = float(scores_cpu[j_local])
                        eval_r_map[orig_i] = rv
                        if use_dropout and to_eval_keys[orig_i] not in seen_cache and rv > -1.0:
                            drop_recheck_pos.append(pos)
                            drop_recheck_idx.append(orig_i)

                # Batch re-evaluate strong formulas discovered during dropout steps cleanly (no drop)
                if drop_recheck_pos:
                    rc_pos_t = torch.tensor(drop_recheck_pos, dtype=torch.long, device=dev)
                    clean_scores = batch_tensor_score_fn(mats.index_select(0, rc_pos_t), False, rng).to(torch.float32)
                    if length_penalty > 0.0:
                        lens_rc = torch.tensor(
                            [max(0, len(to_eval_seqs[oi]) - min_len) for oi in drop_recheck_idx],
                            dtype=torch.float32,
                            device=dev,
                        )
                        clean_scores = torch.where(clean_scores > -4.5, clean_scores - length_penalty * lens_rc, clean_scores)
                    clean_cpu = clean_scores.detach().cpu().tolist()
                    for oi, cr in zip(drop_recheck_idx, clean_cpu):
                        k_rc = to_eval_keys[oi]
                        cr_f = float(cr)
                        seen_cache[k_rc] = cr_f
                        for p_idx in range(p_cnt):
                            if k_rc in policy_keys[p_idx] and cr_f > halls[p_idx].get(k_rc, -1e9):
                                halls[p_idx][k_rc] = cr_f

            for orig_i, key in enumerate(to_eval_keys):
                rv = eval_r_map.get(orig_i, -5.0)
                unique_rewards[key] = rv
                if not use_dropout:
                    seen_cache[key] = rv
                    for p_idx in range(p_cnt):
                        if key in policy_keys[p_idx] and rv > halls[p_idx].get(key, -1e9):
                            halls[p_idx][key] = rv

        rewards_list = [0.0] * total_samples
        for key, idxs in unique_map.items():
            rv = unique_rewards[key]
            for idx_b in idxs:
                rewards_list[idx_b] = rv

        rewards_mat = torch.tensor(rewards_list, dtype=torch.float32, device=dev).view(p_cnt, bs)
        adv = (rewards_mat - rewards_mat.mean(dim=1, keepdim=True)) / (rewards_mat.std(dim=1, keepdim=True) + 1e-5)
        active_f = torch.stack(active_masks, dim=1).to(torch.float32)
        seq_lp = (torch.stack(log_probs, dim=1) * active_f).sum(dim=1).view(p_cnt, bs)
        seq_ent = (torch.stack(entropies, dim=1) * active_f).sum(dim=1).view(p_cnt, bs)
        # Sum across independent policies so each policy retains identical gradient magnitude
        pg_loss = -(seq_lp * adv).mean(dim=1).sum()
        ent_loss = -ent_coef * seq_ent.mean(dim=1).sum()
        loss = pg_loss + ent_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if lord is not None:
            lord.step()

        if step % log_every == 0 or step == steps - 1:
            bests = [max(h.values()) if h else -5.0 for h in halls]
            uniq_tot = sum(len(h) for h in halls)
            if rank_mon is not None:
                rk = rank_mon.compute()
                ranks_hist.append(rk)
                print(
                    f"  [{track_tag} {arch} P={p_cnt}x{bs}] step {step+1:3d}/{steps} | "
                    f"avg_rew={rewards_mat.mean().item():.3f} | {metric_label}={max(bests):.3f} | "
                    f"unique={len(seen_cache)}(sum={uniq_tot}) | rank={rk:.2f}",
                    flush=True,
                )
            else:
                print(
                    f"  [{track_tag} {arch} P={p_cnt}x{bs}] step {step+1:3d}/{steps} | "
                    f"{metric_label}={max(bests):.3f} | unique={len(seen_cache)}(sum={uniq_tot})",
                    flush=True,
                )

    per_seed_tops: list[list[tuple[float, list[int]]]] = []
    per_seed_infos: list[dict[str, Any]] = []
    for p_idx, sd in enumerate(seed_list):
        top_items = sorted(((sc, list(k)) for k, sc in halls[p_idx].items()), key=lambda x: x[0], reverse=True)
        per_seed_tops.append(top_items[:top_n])
        per_seed_infos.append({
            "arch": arch,
            "seed": sd,
            "device": dev_str,
            "batch_size_per_seed": bs,
            "fused_policies": p_cnt,
            "unique_evaluated": len(halls[p_idx]),
            "ranks": ranks_hist if track_ranks else [],
        })
    return per_seed_tops, per_seed_infos


def run_fresh_rl_enrichment_gpu(
    *,
    track_tag: str,
    vocab: FormulaVocab,
    feat_dev: torch.Tensor,
    mask_dev: torch.Tensor,
    mask_np: np.ndarray | None,
    fit_s: int,
    in_folds: list[dict[str, Any]],
    tcfg: dict[str, Any],
    seeds: list[int],
    steps: int,
    batch_tensor_score_fn_factory: Callable[[int], Callable[[torch.Tensor, bool, np.random.Generator], torch.Tensor]],
    sim_single_fold_fn: Callable[[np.ndarray, dict[str, Any]], dict[str, Any]],
    combine_fn: Callable[[list[np.ndarray]], np.ndarray],
    chosen_s1: list[dict[str, Any]],
    device: str | torch.device = "cuda",
    is_1d: bool = False,
    dropout_prob: float = 0.0,
    metric_label: str = "best",
    max_total: int = 6,
    max_fresh_add: int = 2,
    max_score_corr: float = 0.72,
    min_fresh_sharpe: float = 0.10,
    subexpr_cache: dict[tuple, torch.Tensor] | None = None,
) -> list[dict[str, Any]]:
    """Leak-free Stage-2 fresh Contestant A RL refit on `[fit_s .. in_folds[-1]['train_e']]`.

    Eliminates 3-year formula staleness while remaining 100% out-of-sample on `in_folds[-1]`
    (strictly purged by 21d before `in_folds[-1]['val_s']`, never touching blind test bars).
    """
    from core_platform.core_utils.validation import enrich_fresh_contestant_a

    if len(in_folds) < 2:
        return chosen_s1
    rl_end_s1 = int(in_folds[0]["train_e"])
    fresh_rl_end = int(in_folds[-1]["train_e"])
    if fresh_rl_end <= rl_end_s1 + 30:
        return chosen_s1

    fresh_steps = max(15, int(steps) // 2)
    fresh_score_fn = batch_tensor_score_fn_factory(fresh_rl_end)
    tops_l, _ = train_rl_population_gpu(
        track_tag=f"{track_tag}-fresh", arch="looped", vocab=vocab, feat_t=feat_dev, mask_t=mask_dev,
        tr_s=fit_s, tr_e=fresh_rl_end, tcfg=tcfg, seeds=[sd + 307 for sd in seeds], steps=fresh_steps,
        batch_tensor_score_fn=fresh_score_fn, device=device, is_1d=is_1d, dropout_prob=dropout_prob,
        top_n=30, log_every=max(fresh_steps, 10), metric_label=metric_label,
        allow_eos=True, min_len=2, length_penalty=0.03, subexpr_cache=subexpr_cache,
    )
    tops_s, _ = train_rl_population_gpu(
        track_tag=f"{track_tag}-fresh", arch="standard", vocab=vocab, feat_t=feat_dev, mask_t=mask_dev,
        tr_s=fit_s, tr_e=fresh_rl_end, tcfg=tcfg, seeds=[sd + 409 for sd in seeds], steps=fresh_steps,
        batch_tensor_score_fn=fresh_score_fn, device=device, is_1d=is_1d, dropout_prob=dropout_prob,
        top_n=30, log_every=max(fresh_steps, 10), metric_label=metric_label,
        allow_eos=True, min_len=2, length_penalty=0.03, subexpr_cache=subexpr_cache,
    )

    vm = RPNStackVM(vocab)
    all_keys: list[tuple[int, ...]] = []
    seen_k: set[tuple[int, ...]] = set()
    for tops in (tops_l, tops_s):
        for top_list in tops:
            for _, toks in top_list:
                ct = tuple(strip_eos(toks, vocab))
                if ct and ct not in seen_k:
                    seen_k.add(ct)
                    all_keys.append(ct)
    if not all_keys:
        return chosen_s1

    mat_cache: dict[tuple[int, ...], np.ndarray] = {}
    mats_top, v_idxs = vm.execute_batch([list(k) for k in all_keys], feat_dev, tradable_mask=mask_dev, subexpr_cache=subexpr_cache)
    if mats_top.shape[0] > 0:
        mats_np = mats_top.detach().cpu().numpy()
        for j_m, oi in enumerate(v_idxs):
            mat_cache[all_keys[oi]] = mats_np[j_m][:1] if is_1d else mats_np[j_m]

    fresh_cands: list[dict[str, Any]] = []
    for p_idx, sd in enumerate(seeds):
        for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in tops_l[p_idx]] + [(sc, t, "standard") for sc, t in tops_s[p_idx]]:
            clean_t = strip_eos(toks, vocab)
            key = tuple(clean_t)
            if not key or key not in mat_cache:
                continue
            fresh_cands.append({
                "tokens": clean_t, "arch": arch_n, "train_score": round(float(tr_sc), 4),
                "mat": mat_cache[key], "seed": sd,
            })

    return enrich_fresh_contestant_a(
        chosen_s1, fresh_cands, in_folds[-1], sim_single_fold_fn, combine_fn, mask_np,
        max_total=max_total, max_fresh_add=max_fresh_add, max_score_corr=max_score_corr,
        min_fresh_sharpe=min_fresh_sharpe,
    )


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
