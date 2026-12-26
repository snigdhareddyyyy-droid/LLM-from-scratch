import pytest
import torch

from llm_scratch.lora import LoRALinear, add_lora, merge_lora


def test_adding_lora_changes_nothing_at_first(model):
    x = torch.randint(0, 128, (2, 8))
    before = model(x)
    torch.testing.assert_close(add_lora(model, rank=4)(x), before)


def test_only_the_small_matrices_train(model, cfg):
    add_lora(model, rank=4)
    trained = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    assert all(n.endswith((".A", ".B")) for n in trained)
    # query and value, in every block, each with A and B of size emb_dim x rank
    assert sum(trained.values()) == 2 * cfg["n_layers"] * 2 * cfg["emb_dim"] * 4


def test_merging_keeps_the_trained_output(model):
    add_lora(model, rank=4)
    for module in model.modules():
        if isinstance(module, LoRALinear):
            torch.nn.init.normal_(module.B)
    x = torch.randint(0, 128, (2, 8))
    trained = model(x)
    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    torch.testing.assert_close(model(x), trained, atol=1e-4, rtol=1e-4)


def test_training_leaves_frozen_weights_alone(model):
    add_lora(model, rank=4)
    layer = model.trf_blocks[0].att.W_query
    frozen = layer.linear.weight.clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1)
    for _ in range(2):
        model(torch.randint(0, 128, (2, 8))).square().mean().backward()
        optimizer.step()
    assert torch.equal(layer.linear.weight, frozen)
    assert layer.B.abs().sum() > 0


def test_unknown_target_is_rejected(model):
    with pytest.raises(ValueError):
        add_lora(model, targets=("nope",))
