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


class RPNActionMasker:
    """Tracks stack height `h` to guarantee 100.0% syntactically valid fixed-length RPN formulas."""

    def __init__(self, vocab: FormulaVocab, max_len: int, device: torch.device | str | None = None) -> None:
        self.vocab = vocab
        self.max_len = max_len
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

    def build_mask(self, stack_heights: torch.Tensor, step: int) -> torch.Tensor:
        """Return additive logit mask [B, V] with 0 for legal tokens and -1e9 for illegal tokens.

        Mathematical invariant to finish with h == 1 at step == max_len:
          remaining_after = (max_len - 1) - step
          Each remaining step can decrease h by at most 2 (if ternary op exists) and increase by at most 1.
          Specifically, after emitting token j with new_h = h + delta_j:
            - Must satisfy new_h >= 1 (cannot pop empty stack; actually need h >= arity_j)
            - Minimum achievable final height: new_h - max_drop * remaining_after <= 1
            - Maximum achievable final height: new_h + 1 * remaining_after >= 1
        """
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

        # Enough operands currently on stack?
        can_pop = h >= a
        new_h = h + d

        # Exact feasibility check:
        # 1) Never dip below 1 operand
        # 2) Can still shrink down to exactly 1 within remaining steps
        can_finish = (new_h - max_drop * rem_after <= 1) & (new_h >= 1)

        if rem_after == 0:
            # Final token MUST leave stack height exactly 1
            legal = can_pop & (new_h == 1)
        else:
            legal = can_pop & can_finish

        mask = torch.full((b, self.vocab.size), -1e9, device=device, dtype=torch.float32)
        mask = torch.where(legal, torch.zeros_like(mask), mask)
        # Safety fallback (should never fire for max_len >= 1)
        broken = (~legal.any(dim=1))
        if broken.any():
            mask[broken, : self.vocab.feature_count] = 0.0
        return mask

    def update_heights(self, stack_heights: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if self.deltas.device != stack_heights.device:
            self.deltas = self.deltas.to(stack_heights.device)
        return stack_heights + self.deltas[actions]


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
        try:
            for tok in tokens:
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
    return " ".join(names[t] for t in tokens if 0 <= t < len(names))


def decode_rpn(tokens: list[int], vocab: FormulaVocab) -> str:
    """Convert RPN integer tokens into readable nested expression e.g. SUB(CS_RANK(A), VOL_20)."""
    stack: list[str] = []
    for t in tokens:
        tid = int(t)
        if tid < vocab.feature_count:
            stack.append(vocab.feature_names[tid])
        else:
            spec = vocab.operators[tid - vocab.operator_offset]
            if len(stack) < spec.arity:
                return f"INVALID({tokens_to_rpn_str(tokens, vocab)})"
            args = [stack.pop() for _ in range(spec.arity)]
            args.reverse()
            stack.append(f"{spec.name}({', '.join(args)})")
    return stack[0] if len(stack) == 1 else f"INVALID({tokens_to_rpn_str(tokens, vocab)})"


def explain_formula_cn(tokens: list[int], vocab: FormulaVocab) -> str:
    """Translate an RPN formula into beginner-friendly plain Chinese."""
    stack: list[str] = []
    for t in tokens:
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
