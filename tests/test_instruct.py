import json

import pytest
import torch

from llm_scratch import GPTModel, instruct
from llm_scratch.generate import generate


@pytest.fixture(autouse=True)
def small_end_id(monkeypatch):
    monkeypatch.setattr(instruct, "END_ID", 0)  # the test model's vocabulary is tiny


def entry(instruction, output, input_text=""):
    return {"instruction": instruction, "input": input_text, "output": output}


def test_repeated_instructions_are_dropped(tmp_path):
    data = [entry("a", "1"), entry("a", "2"), entry("a", "3", "x")]
    (tmp_path / "instruction-data.json").write_text(json.dumps(data))
    assert instruct.load_instructions(tmp_path) == [data[0], data[2]]


def test_split_keeps_every_entry_once():
    data = [entry(str(i), "") for i in range(100)]
    train, val, test = instruct.split_instructions(data)
    assert [len(train), len(val), len(test)] == [85, 5, 10]
    assert sorted(e["instruction"] for e in train + val + test) == sorted(str(i) for i in range(100))


def test_only_the_response_and_its_end_are_targets(tokenizer):
    data = [entry("Say hi", "hi"), entry("Say hello", "hello there", "politely")]
    inputs, targets = next(iter(instruct.make_loader(data, tokenizer, batch_size=2)))
    assert inputs.shape == targets.shape
    for row, e in zip(targets, data):
        assert tokenizer.decode(row[row != instruct.IGNORE].tolist()) == e["output"] + "\0"
    # Each target is the token that follows its input
    known = targets[0] != instruct.IGNORE
    start = known.nonzero()[0].item()
    assert inputs[0, start + 1] == targets[0, start]


def test_generation_stops_at_the_end_token(model):
    prompt = torch.randint(1, 128, (1, 4))
    first = generate(model, prompt, 1, context_size=16)[0, -1].item()
    assert generate(model, prompt, 10, context_size=16, eos_id=first).shape == (1, 4)


@pytest.mark.parametrize("method,lr", [("full", 3e-3), ("lora", 3e-2)])
def test_training_teaches_a_response(cfg, tokenizer, method, lr):
    torch.manual_seed(123)
    model = instruct.prepare_instruct(GPTModel({**cfg, "context_length": 256}), method)
    loader = instruct.make_loader([entry("Say hi", "hi")] * 8, tokenizer, batch_size=4)
    device = torch.device("cpu")
    before = instruct.evaluate_loss(model, loader, device)
    instruct.train_instruct(model, loader, loader, device, num_epochs=20, lr=lr)
    assert instruct.evaluate_loss(model, loader, device) < before / 2
    if method == "full":
        assert instruct.respond(model, tokenizer, "Say hi", max_new_tokens=5) == "hi"
