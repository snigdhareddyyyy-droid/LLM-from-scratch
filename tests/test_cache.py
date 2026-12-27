import pytest
import torch

from llm_scratch.generate import generate
from llm_scratch.lora import add_lora


def test_reading_in_pieces_gives_the_same_scores(model, cfg):
    idx = torch.randint(0, cfg["vocab_size"], (2, 9))
    cache = model.new_cache()
    pieces = [model(part, cache) for part in (idx[:, :4], idx[:, 4:5], idx[:, 5:])]
    torch.testing.assert_close(torch.cat(pieces, dim=1), model(idx))
    assert [len(layer) for layer in cache] == [9] * cfg["n_layers"]


@pytest.mark.parametrize("lora", [False, True])
def test_generation_is_the_same_with_and_without_the_cache(model, cfg, lora):
    if lora:
        add_lora(model, rank=2)
    idx = torch.randint(0, cfg["vocab_size"], (2, 3))
    # Long enough to run past the end of the context
    settings = {"max_new_tokens": cfg["context_length"] + 5, "context_size": cfg["context_length"]}
    with_cache = generate(model, idx, **settings)
    assert torch.equal(with_cache, generate(model, idx, **settings, use_cache=False))


def test_the_cache_means_only_new_tokens_are_read(model, cfg):
    lengths = []
    model.tok_emb.register_forward_hook(lambda module, inputs, output: lengths.append(output.shape[1]))
    generate(model, torch.zeros(1, 4, dtype=torch.long), 3, cfg["context_length"])
    assert lengths == [4, 1, 1]
