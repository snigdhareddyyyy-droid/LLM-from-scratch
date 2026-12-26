import pytest
import torch

from llm_scratch.inspect_model import inspect_model


def test_attention_rows_are_probabilities_over_earlier_tokens(model, cfg):
    result = inspect_model(model, torch.randint(0, 128, (1, 7)))
    assert result.attention.shape == (cfg["n_layers"], cfg["n_heads"], 7, 7)
    torch.testing.assert_close(result.attention.sum(-1), torch.ones(cfg["n_layers"], cfg["n_heads"], 7))
    assert result.attention.triu(diagonal=1).abs().sum() == 0


def test_last_layer_guess_is_the_real_prediction(model):
    idx = torch.randint(0, 128, (1, 7))
    result = inspect_model(model, idx, k=3)
    expected = torch.softmax(model(idx)[0], dim=-1).topk(3)
    assert torch.equal(result.top_ids[-1], expected.indices)
    torch.testing.assert_close(result.top_probs[-1], expected.values)


def test_inspecting_leaves_the_model_as_it_was(model):
    model.train()
    idx = torch.randint(0, 128, (1, 5))
    before = model(idx)
    inspect_model(model, idx)
    assert model.training
    assert not any(m._forward_hooks for m in model.modules())
    assert torch.equal(model(idx), before)


def test_only_one_text_at_a_time(model):
    with pytest.raises(ValueError):
        inspect_model(model, torch.zeros(2, 4, dtype=torch.long))
