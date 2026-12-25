"""Verify RPNActionMasker guarantees 100.0% valid formulas and neural QKNorm/StableRank work."""
import torch
from torch.distributions import Categorical

from core_platform.core_utils.neural_blocks import (
    AlphaGPTGenerator,
    NewtonSchulzLowRankDecay,
    StableRankMonitor,
)
from core_platform.core_utils.vm_core import (
    RPNActionMasker,
    RPNStackVM,
    decode_rpn,
    explain_formula_cn,
)
from tracks.etf_global_macro.factors_ops import VOCAB_1A
from tracks.etf_sector_cn.factors_ops import VOCAB_1B


def test_masker_100pct_valid_formulas_1a_and_1b():
    for vocab in (VOCAB_1A, VOCAB_1B):
        for f_len in (5, 7, 9):
            masker = RPNActionMasker(vocab, max_len=f_len)
            vm = RPNStackVM(vocab)
            bs = 128
            h = torch.zeros(bs, dtype=torch.long)
            seqs = []
            for s in range(f_len):
                mask = masker.build_mask(h, s)
                logits = torch.zeros((bs, vocab.size)) + mask
                act = Categorical(logits=logits).sample()
                seqs.append(act)
                h = masker.update_heights(h, act)
            seqs_t = torch.stack(seqs, dim=1)
            dummy_feat = torch.randn((8, vocab.feature_count, 80))
            dummy_mask = torch.ones((8, 80), dtype=torch.bool)
            for i in range(bs):
                toks = seqs_t[i].tolist()
                res = vm.execute(toks, dummy_feat, tradable_mask=dummy_mask)
                assert res is not None, f"Invalid formula slipped through mask: {toks}"
                assert not decode_rpn(toks, vocab).startswith("INVALID")
                assert explain_formula_cn(toks, vocab) != "无效公式"


def test_qknorm_and_stable_rank_monitor_nonzero():
    model = AlphaGPTGenerator(VOCAB_1A.size, max_len=7, arch="looped", num_loops=2)
    mon = StableRankMonitor(model)
    rank_before = mon.compute()
    assert rank_before > 0.0, f"Expected real non-zero stable rank, got {rank_before}"
    lord = NewtonSchulzLowRankDecay(model.named_parameters(), decay_rate=1e-2)
    assert len(lord.params) > 0
    x = torch.full((4, 1), model.bos_token_id, dtype=torch.long)
    out = model(x)
    assert out.shape == (4, VOCAB_1A.size)
    lord.step()
    rank_after = mon.compute()
    assert rank_after > 0.0
