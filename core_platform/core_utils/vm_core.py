"""Reusable RPN StackVM, exact grammar action masker (100% valid formulas), and Chinese explainer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    arity: int
    fn: Callable[..., torch.Tensor]
    uses_mask: bool = False
    cn_template: str = ""


@dataclass(frozen=True)
class FormulaVocab:
    feature_names: tuple[str, ...]
    feature_cn: dict[str, str]
    operators: tuple[OperatorSpec, ...]

    @property
    def feature_count(self) -> int:
        return len(self.feature_names)

    @property
    def operator_offset(self) -> int:
        return self.feature_count

    @property
    def token_names(self) -> tuple[str, ...]:
        return self.feature_names + tuple(op.name for op in self.operators)

    @property
    def size(self) -> int:
        return len(self.token_names)

    @property
    def arity_list(self) -> list[int]:
        return [0] * self.feature_count + [op.arity for op in self.operators]


def strip_eos(tokens: list[int], vocab: FormulaVocab) -> list[int]:
    """Truncate token list at first <EOS> (>= vocab.size) or negative sentinel."""
    out: list[int] = []
    vsize = vocab.size
    for t in tokens:
        tid = int(t)
        if tid < 0 or tid >= vsize:
            break
        out.append(tid)
    return out


class RPNActionMasker:
    """Tracks stack height `h` to guarantee 100.0% syntactically valid fixed- or variable-length (<EOS>) RPN formulas."""

    def __init__(
        self,
        vocab: FormulaVocab,
        max_len: int,
        device: torch.device | str | None = None,
        allow_eos: bool = False,
        min_len: int = 2,
    ) -> None:
        self.vocab = vocab
        self.max_len = max_len
        self.allow_eos = bool(allow_eos)
        self.min_len = max(1, min(int(min_len), max_len))
        self.eos_token_id = vocab.size
        self.action_size = vocab.size + 1 if self.allow_eos else vocab.size
        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.arities = torch.tensor(vocab.arity_list, dtype=torch.long, device=dev)
        # Delta to stack height when emitting token j: features +1, unary 0, binary -1, ternary -2
        self.deltas = 1 - self.arities
        self._max_drop = int((self.arities - 1).clamp(min=0).max().item())

    def to(self, device: torch.device | str) -> "RPNActionMasker":
        dev = torch.device(device)
        self.arities = self.arities.to(dev)
        self.deltas = self.deltas.to(dev)
        return self

    def build_mask(
        self,
        stack_heights: torch.Tensor,
        step: int,
        finished: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return additive logit mask [B, V] (or [B, V+1] when allow_eos=True) with 0 for legal and -1e9 for illegal."""
        device = stack_heights.device
        if self.arities.device != device:
            self.arities = self.arities.to(device)
            self.deltas = self.deltas.to(device)
        arities = self.arities
        deltas = self.deltas
        max_drop = self._max_drop
        rem_after = (self.max_len - 1) - step

        b = stack_heights.shape[0]
        h = stack_heights.unsqueeze(1)  # [B, 1]
        a = arities.unsqueeze(0)        # [1, V]
        d = deltas.unsqueeze(0)         # [1, V]

        can_pop = h >= a
        new_h = h + d
        can_finish = (new_h - max_drop * rem_after <= 1) & (new_h >= 1)

        if rem_after == 0:
            legal_toks = can_pop & (new_h == 1)
        else:
            legal_toks = can_pop & can_finish

        if not self.allow_eos:
            mask = torch.full((b, self.vocab.size), -1e9, device=device, dtype=torch.float32)
            mask = torch.where(legal_toks, torch.zeros_like(mask), mask)
            broken = ~legal_toks.any(dim=1)
            if broken.any():
                mask[broken, : self.vocab.feature_count] = 0.0
            return mask

        # Variable-length <EOS> mode: action space = [0..V-1, EOS=V]
        mask = torch.full((b, self.action_size), -1e9, device=device, dtype=torch.float32)
        fin = (
            torch.zeros(b, dtype=torch.bool, device=device)
            if finished is None
            else finished.to(device=device, dtype=torch.bool)
        )
        active = ~fin
        eos_ok = active & (stack_heights == 1) & (step >= self.min_len)
        legal_full = torch.cat([legal_toks & active.unsqueeze(1), (fin | eos_ok).unsqueeze(1)], dim=1)
        mask = torch.where(legal_full, torch.zeros_like(mask), mask)
        broken = ~legal_full.any(dim=1)
        if broken.any():
            fix_eos = broken & (stack_heights == 1)
            fix_feat = broken & (stack_heights != 1)
            if fix_eos.any():
                mask[fix_eos, self.eos_token_id] = 0.0
            if fix_feat.any():
                mask[fix_feat, : self.vocab.feature_count] = 0.0
        return mask

    def update_heights(self, stack_heights: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if self.deltas.device != stack_heights.device:
            self.deltas = self.deltas.to(stack_heights.device)
        if not self.allow_eos:
            return stack_heights + self.deltas[actions]
        safe_act = actions.clamp(max=self.vocab.size - 1)
        d = torch.where(actions < self.vocab.size, self.deltas[safe_act], torch.zeros_like(stack_heights))
        return stack_heights + d


class RPNStackVM:
    """Executes token sequences [t0, t1, ...] against feature tensor [N, F, T]."""

    def __init__(self, vocab: FormulaVocab) -> None:
        self.vocab = vocab
        self.feat_offset = vocab.operator_offset
        self.ops = {self.feat_offset + i: spec for i, spec in enumerate(vocab.operators)}

    @torch.no_grad()
    def execute(
        self,
        tokens: list[int],
        feat_tensor: torch.Tensor,
        tradable_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        stack: list[torch.Tensor] = []
        mask_dev = tradable_mask.to(feat_tensor.device) if (tradable_mask is not None and tradable_mask.device != feat_tensor.device) else tradable_mask
        clean = strip_eos(tokens, self.vocab)
        if not clean:
            return None
        try:
            for tok in clean:
                tid = int(tok)
                if tid < self.feat_offset:
                    if tid < 0 or tid >= feat_tensor.shape[1]:
                        return None
                    stack.append(feat_tensor[:, tid, :])
                elif tid in self.ops:
                    spec = self.ops[tid]
                    if len(stack) < spec.arity:
                        return None
                    args = [stack.pop() for _ in range(spec.arity)]
                    args.reverse()
                    if spec.uses_mask:
                        res = spec.fn(*args, tradable_mask=mask_dev)
                    else:
                        res = spec.fn(*args)
                    res = torch.nan_to_num(res, nan=0.0, posinf=5.0, neginf=-5.0)
                    res = torch.clamp(res, -20.0, 20.0)
                    stack.append(res)
                else:
                    return None
            if len(stack) != 1:
                return None
            return stack[0]
        except Exception:
            return None


def tokens_to_rpn_str(tokens: list[int], vocab: FormulaVocab) -> str:
    names = vocab.token_names
    return " ".join(names[t] for t in strip_eos(tokens, vocab) if 0 <= t < len(names))


def decode_rpn(tokens: list[int], vocab: FormulaVocab) -> str:
    """Convert RPN integer tokens into readable nested expression e.g. SUB(CS_RANK(A), VOL_20)."""
    clean = strip_eos(tokens, vocab)
    stack: list[str] = []
    for t in clean:
        tid = int(t)
        if tid < vocab.feature_count:
            stack.append(vocab.feature_names[tid])
        else:
            spec = vocab.operators[tid - vocab.operator_offset]
            if len(stack) < spec.arity:
                return f"INVALID({tokens_to_rpn_str(clean, vocab)})"
            args = [stack.pop() for _ in range(spec.arity)]
            args.reverse()
            stack.append(f"{spec.name}({', '.join(args)})")
    return stack[0] if len(stack) == 1 else f"INVALID({tokens_to_rpn_str(clean, vocab)})"


def explain_formula_cn(tokens: list[int], vocab: FormulaVocab) -> str:
    """Translate an RPN formula into beginner-friendly plain Chinese."""
    clean = strip_eos(tokens, vocab)
    stack: list[str] = []
    for t in clean:
        tid = int(t)
        if tid < vocab.feature_count:
            fname = vocab.feature_names[tid]
            stack.append(vocab.feature_cn.get(fname, fname))
        else:
            spec = vocab.operators[tid - vocab.operator_offset]
            if len(stack) < spec.arity:
                return "无效公式"
            args = [stack.pop() for _ in range(spec.arity)]
            args.reverse()
            if spec.cn_template:
                try:
                    stack.append(spec.cn_template.format(*args))
                except Exception:
                    stack.append(f"{spec.name}({', '.join(args)})")
            else:
                stack.append(f"{spec.name}({', '.join(args)})")
    return stack[0] if len(stack) == 1 else "无效公式"
