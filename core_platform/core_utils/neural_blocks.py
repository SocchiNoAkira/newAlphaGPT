"""Fixed Transformer building blocks for AlphaGPT specialists.

Fixes all bugs identified in upstream AlphaGPT:
  1) QKNorm is ACTUALLY called inside CausalSelfAttention (explicit q_proj/k_proj/v_proj/o_proj).
  2) StableRankMonitor targets real q_proj / k_proj weights and reports genuine non-zero rank!
  3) Supports both 'looped' (LoopedTransformer + LoRD) and 'standard' lightweight Transformer for A/B racing.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_gate_val = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_out = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v, g = self.w_gate_val(x).chunk(2, dim=-1)
        return self.w_out(self.dropout(v * F.silu(g)))


class CausalSelfAttention(nn.Module):
    """Explicit Q/K/V/O causal self-attention with WORKING per-head QK-Norm."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1, use_qk_norm: bool = True) -> None:
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.use_qk_norm = use_qk_norm

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        else:
            self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
            scale = torch.clamp(self.logit_scale.exp(), max=50.0) / math.sqrt(self.head_dim)
            scores = (q @ k.transpose(-2, -1)) * scale
        else:
            scores = (q @ k.transpose(-2, -1)) * self.scale

        causal_mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).contiguous().view(b, t, c)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, num_loops: int = 1, dropout: float = 0.1, use_qk_norm: bool = True) -> None:
        super().__init__()
        self.num_loops = num_loops
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout=dropout, use_qk_norm=use_qk_norm)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.num_loops):
            x = x + self.drop(self.attn(self.norm1(x)))
            x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class AlphaGPTGenerator(nn.Module):
    """Unified clean generator supporting both Looped+QK-Norm and Standard architectures."""

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_model: int = 64,
        n_head: int = 4,
        num_layers: int = 2,
        d_ff: int = 128,
        arch: str = "looped",
        num_loops: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.arch = arch

        # BOS token index = vocab_size (distinct from feature token 0!)
        self.bos_token_id = vocab_size
        self.token_emb = nn.Embedding(vocab_size + 1, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len + 1, d_model))

        loops = num_loops if arch == "looped" else 1
        use_qk = arch == "looped"
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_head, d_ff, num_loops=loops, dropout=dropout, use_qk_norm=use_qk)
            for _ in range(num_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.head_actor = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        x = self.token_emb(idx) + self.pos_emb[:, :t, :]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        return self.head_actor(x[:, -1, :])


class NewtonSchulzLowRankDecay:
    """LoRD regularizer targeting real q_proj / k_proj matrices via Newton-Schulz iterations."""

    def __init__(self, named_parameters, decay_rate: float = 1e-3, num_iterations: int = 5, target_keywords: tuple[str, ...] = ("q_proj", "k_proj")) -> None:
        self.decay_rate = decay_rate
        self.num_iterations = num_iterations
        self.params: list[tuple[str, torch.Tensor]] = [
            (n, p) for n, p in named_parameters if p.requires_grad and p.ndim == 2 and any(k in n for k in target_keywords)
        ]

    @torch.no_grad()
    def step(self) -> None:
        for _, w in self.params:
            orig_dtype = w.dtype
            x = w.float()
            r, c = x.shape
            transposed = False
            if r > c:
                x = x.T
                transposed = True
            norm = x.norm() + 1e-8
            y = x / norm
            eye = torch.eye(y.shape[-1], device=y.device, dtype=y.dtype)
            for _ in range(self.num_iterations):
                y = 0.5 * y @ (3.0 * eye - y.T @ y)
            if transposed:
                y = y.T
            w.sub_(self.decay_rate * y.to(orig_dtype))


class StableRankMonitor:
    """Monitors real effective rank ||W||_F^2 / ||W||_2^2 on q_proj / k_proj weights."""

    def __init__(self, model: nn.Module, target_keywords: tuple[str, ...] = ("q_proj", "k_proj")) -> None:
        self.model = model
        self.target_keywords = target_keywords

    @torch.no_grad()
    def compute(self) -> float:
        ranks: list[float] = []
        for name, param in self.model.named_parameters():
            if param.ndim != 2 or not any(k in name for k in self.target_keywords):
                continue
            s = torch.linalg.svdvals(param.detach().float())
            if s.numel() > 0 and s[0].item() > 1e-9:
                ranks.append(float((s.norm() ** 2 / (s[0] ** 2 + 1e-9)).item()))
        return round(sum(ranks) / len(ranks), 4) if ranks else 0.0
