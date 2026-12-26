import pytest
import torch
from safetensors.torch import save_file

import llm_scratch.pretrained as pretrained
from llm_scratch.generate import generate


def fake_gpt2_weights(cfg):
    """Random tensors with the names and shapes of the published GPT-2 files."""
    d = cfg["emb_dim"]
    shapes = {
        "wte.weight": (cfg["vocab_size"], d), "wpe.weight": (cfg["context_length"], d),
        "ln_f.weight": (d,), "ln_f.bias": (d,),
    }
    for i in range(cfg["n_layers"]):
        for name, inputs, outputs in (
            ("attn.c_attn", d, 3 * d), ("attn.c_proj", d, d),
            ("mlp.c_fc", d, 4 * d), ("mlp.c_proj", 4 * d, d),
        ):
            shapes[f"h.{i}.{name}.weight"] = (inputs, outputs)
            shapes[f"h.{i}.{name}.bias"] = (outputs,)
        for norm in ("ln_1", "ln_2"):
            shapes[f"h.{i}.{norm}.weight"] = shapes[f"h.{i}.{norm}.bias"] = (d,)
        # The published file also holds a causal mask, which must be ignored
        shapes[f"h.{i}.attn.bias"] = (1, 1, cfg["context_length"], cfg["context_length"])
    return {name: torch.randn(shape) for name, shape in shapes.items()}


@pytest.fixture
def fake_download(cfg, tmp_path, monkeypatch):
    cfg = {**cfg, "qkv_bias": True}
    weights = fake_gpt2_weights(cfg)
    save_file(weights, tmp_path / "gpt2-tiny.safetensors")
    monkeypatch.setitem(pretrained.GPT2_MODELS, "tiny", (cfg, "unused"))
    return weights, tmp_path


def test_weights_land_in_the_right_layers(fake_download):
    weights, cache_dir = fake_download
    model = pretrained.load_gpt2("tiny", cache_dir=cache_dir)
    x = torch.randn(3, 32)
    query, key, value = (x @ weights["h.1.attn.c_attn.weight"] + weights["h.1.attn.c_attn.bias"]).chunk(3, dim=-1)
    att = model.trf_blocks[1].att
    torch.testing.assert_close(att.W_query(x), query)
    torch.testing.assert_close(att.W_key(x), key)
    torch.testing.assert_close(att.W_value(x), value)
    assert torch.equal(model.out_head.weight, model.tok_emb.weight)
    assert not model.training


def test_mismatched_config_is_rejected(fake_download):
    with pytest.raises(RuntimeError):
        pretrained.load_gpt2("tiny", cache_dir=fake_download[1], qkv_bias=False)


def test_unknown_size_is_rejected():
    with pytest.raises(ValueError):
        pretrained.load_gpt2("1T")


def test_top_k_one_is_greedy_even_when_sampling(model):
    prompt = torch.randint(0, 128, (1, 4))
    greedy = generate(model, prompt, 8, context_size=16)
    assert torch.equal(generate(model, prompt, 8, context_size=16, temperature=2.0, top_k=1), greedy)
