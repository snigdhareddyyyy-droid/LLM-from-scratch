import pytest
import torch

from llm_scratch import GPT_CONFIG_124M, GPTModel
from llm_scratch.model import GELU, LayerNorm, MultiHeadAttention


def test_output_shape(model, cfg):
    assert model(torch.zeros(2, 5, dtype=torch.long)).shape == (2, 5, cfg["vocab_size"])


def test_future_tokens_do_not_change_earlier_predictions(model):
    a = torch.randint(0, 128, (1, 10))
    b = a.clone()
    b[0, 6:] = (b[0, 6:] + 1) % 128
    torch.testing.assert_close(model(a)[:, :6], model(b)[:, :6])
    assert not torch.allclose(model(a)[:, 6:], model(b)[:, 6:])


def test_first_token_attends_to_itself():
    # Masking the diagonal too would leave the first token nothing to attend to
    att = MultiHeadAttention(8, 8, context_length=6, dropout=0.0, num_heads=2)
    assert torch.isfinite(att(torch.rand(2, 6, 8))).all()


def test_heads_must_divide_output_size():
    with pytest.raises(ValueError):
        MultiHeadAttention(8, 7, context_length=4, dropout=0.0, num_heads=2)


def test_layernorm_matches_pytorch():
    x = torch.randn(2, 3, 16)
    torch.testing.assert_close(LayerNorm(16)(x), torch.nn.LayerNorm(16)(x))


def test_gelu_matches_pytorch():
    x = torch.linspace(-3, 3, 50)
    torch.testing.assert_close(GELU()(x), torch.nn.functional.gelu(x, approximate="tanh"))


def test_124m_parameter_count():
    with torch.device("meta"):  # count without allocating 600 MB
        model = GPTModel(GPT_CONFIG_124M)
    assert sum(p.numel() for p in model.parameters()) == 163_009_536
