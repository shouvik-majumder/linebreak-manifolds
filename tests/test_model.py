"""Suffix forward passes, prefix caches, and per-head norm gains on tiny random-init models."""
import copy

import numpy as np
import pytest
import torch

from lbm import heads as H
from lbm.model import Hooks, prefix_cache, run_suffix


def tiny(kind: str):
    import transformers

    common = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    if kind == "qwen3":
        cfg = transformers.Qwen3Config(head_dim=8, **common)
        cls = transformers.Qwen3ForCausalLM
    else:
        cfg = transformers.Qwen2Config(**common)
        cls = transformers.Qwen2ForCausalLM
    torch.manual_seed(0)
    model = cls(cfg).float().eval()
    if kind == "qwen3":                     # non-trivial per-head gains
        for blk in model.model.layers:
            blk.self_attn.q_norm.weight.data.uniform_(0.5, 1.5)
            blk.self_attn.k_norm.weight.data.uniform_(0.5, 1.5)
    return model


@pytest.mark.parametrize("kind", ["qwen2", "qwen3"])
def test_run_suffix_matches_full_forward(kind):
    model = tiny(kind)
    ids = torch.randint(0, 64, (1, 12))
    hooks = Hooks(model, capture_blocks=range(4))
    with torch.no_grad():
        full = model(input_ids=ids).logits
    h1 = hooks.blocks[1]
    for start, h in ((0, model.model.embed_tokens(ids)), (2, h1)):
        out = run_suffix(model, h.repeat(3, 1, 1), start)
        assert torch.allclose(out, full.expand(3, -1, -1), atol=1e-5)
    hooks.remove()


@pytest.mark.parametrize("kind", ["qwen2", "qwen3"])
def test_run_suffix_applies_block_edits(kind):
    model = tiny(kind)
    ids = torch.randint(0, 64, (1, 10))
    hooks = Hooks(model, capture_blocks=range(4))
    edit = {2: lambda h: h * 0.5}
    with torch.no_grad(), hooks.edit_blocks(edit):
        full = model(input_ids=ids).logits
    h1 = hooks.blocks[1]
    with hooks.edit_blocks(edit):
        out = run_suffix(model, h1, 2)
    assert torch.allclose(out, full, atol=1e-5)
    hooks.remove()


@pytest.mark.parametrize("kind", ["qwen2", "qwen3"])
def test_prefix_cache_matches_full_forward(kind):
    model = tiny(kind)
    ids = torch.randint(0, 64, (1, 15))
    with torch.no_grad():
        full = model(input_ids=ids).logits[0, -2:]
        cache = prefix_cache(model, ids[:, :-2], 3)
        out = model(input_ids=ids[:, -2:].repeat(3, 1), past_key_values=copy.deepcopy(cache),
                    use_cache=True).logits
    assert torch.allclose(out, full.expand(3, -1, -1), atol=1e-5)


def test_head_norm_gains_qk_map_matches_model():
    """With q_norm and k_norm gains, the mapped directions are parallel to the model's q and k."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm  # noqa: F401

    model = tiny("qwen3")
    att = model.model.layers[1].self_attn
    ln = model.model.layers[1].input_layernorm
    g = ln.weight.detach().numpy()
    qg, kg = H.head_norm_gains(att)
    assert qg is not None and kg is not None
    x = torch.randn(5, 32)
    with torch.no_grad():
        n = ln(x)
        q = att.q_norm(att.q_proj(n).view(5, 4, 8))          # [5, heads, head_dim]
        k = att.k_norm(att.k_proj(n).view(5, 2, 8))
    Wq, Wk = att.q_proj.weight.detach().numpy(), att.k_proj.weight.detach().numpy()
    for h in range(4):
        mq = H.qk_map(x.numpy(), Wq, g, h, 8, qg)
        cos = np.sum(mq * q[:, h].numpy(), 1) / (np.linalg.norm(mq, axis=1)
                                                   * np.linalg.norm(q[:, h].numpy(), axis=1))
        assert np.allclose(cos, 1, atol=1e-5)
        # without the per-head gain the directions differ
        m0 = H.qk_map(x.numpy(), Wq, g, h, 8)
        cos0 = np.sum(m0 * q[:, h].numpy(), 1) / (np.linalg.norm(m0, axis=1)
                                                    * np.linalg.norm(q[:, h].numpy(), axis=1))
        assert not np.allclose(cos0, 1, atol=1e-3)
    mk = H.qk_map(x.numpy(), Wk, g, 1, 8, kg)
    cos = np.sum(mk * k[:, 1].numpy(), 1) / (np.linalg.norm(mk, axis=1) * np.linalg.norm(k[:, 1].numpy(), axis=1))
    assert np.allclose(cos, 1, atol=1e-5)


def test_head_norm_gains_absent_in_qwen2():
    model = tiny("qwen2")
    assert H.head_norm_gains(model.model.layers[0].self_attn) == (None, None)
