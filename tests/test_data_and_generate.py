import pytest
import torch

from llm_scratch.data import GPTDataset, create_dataloader, split_text
from llm_scratch.generate import generate, text_to_token_ids, token_ids_to_text


def test_targets_are_inputs_shifted_by_one(tokenizer):
    dataset = GPTDataset("abcdefghij", tokenizer, max_length=4, stride=2)
    assert len(dataset) == 3
    assert [tokenizer.decode(t.tolist()) for t in dataset[1]] == ["cdef", "defg"]


def test_text_that_is_too_short_is_rejected(tokenizer):
    with pytest.raises(ValueError):
        GPTDataset("abcd", tokenizer, max_length=4, stride=1)


def test_dataloader_batch_shape(tokenizer):
    loader = create_dataloader("a" * 50, tokenizer, batch_size=2, max_length=8, stride=8)
    assert next(iter(loader))[0].shape == (2, 8)


def test_split_keeps_all_text():
    train, val = split_text("0123456789")
    assert (train, val) == ("012345678", "9")


def test_text_round_trip(tokenizer):
    assert token_ids_to_text(text_to_token_ids("hello", tokenizer), tokenizer) == "hello"


def test_generate_keeps_prompt_and_can_exceed_context(model, cfg):
    prompt = torch.randint(0, 128, (1, 10))
    out = generate(model, prompt, max_new_tokens=12, context_size=cfg["context_length"])
    assert out.shape == (1, 22)
    assert torch.equal(out[:, :10], prompt)
    assert out[0, 10] == model(prompt)[0, -1].argmax()
