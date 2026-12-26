import pytest
import torch

from llm_scratch import GPTModel


class CharTokenizer:
    """One token per character, so the tests need no downloads."""

    def encode(self, text, allowed_special=None):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


@pytest.fixture
def tokenizer():
    return CharTokenizer()


@pytest.fixture
def cfg():
    return dict(
        vocab_size=128, context_length=16, emb_dim=32, n_heads=4, n_layers=2,
        drop_rate=0.0, qkv_bias=False,
    )


@pytest.fixture
def model(cfg):
    torch.manual_seed(123)
    return GPTModel(cfg).eval()
