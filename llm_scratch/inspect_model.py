"""Looks inside the model: attention maps and the prediction after each layer."""

from dataclasses import dataclass

import torch


@dataclass
class Inspection:
    # How much each token (row) looks at each earlier token (column)
    attention: torch.Tensor  # (layers, heads, tokens, tokens)
    # The best guesses for the next token if the model stopped after each layer
    top_ids: torch.Tensor  # (layers, tokens, k)
    top_probs: torch.Tensor  # (layers, tokens, k)


@torch.no_grad()
def inspect_model(model, idx, k=5):
    """Run idx, of shape (1, tokens), and record what happens in every layer.

    Hooks read the values as they pass through, so the model itself is unchanged.
    Each layer's guess applies the final norm and output layer to that layer's
    result, a technique known as the logit lens.
    """
    if idx.shape[0] != 1:
        raise ValueError("Inspect one text at a time")
    attention, top_ids, top_probs = [], [], []

    def record_attention(module, inputs, output):
        attention.append(inputs[0][0].cpu())

    def record_guess(module, inputs, output):
        probs = torch.softmax(model.out_head(model.final_norm(output[0])), dim=-1)
        top = torch.topk(probs, min(k, probs.shape[-1]), dim=-1)
        top_ids.append(top.indices.cpu())
        top_probs.append(top.values.cpu())

    was_training = model.training
    model.eval()
    hooks = []
    try:
        for block in model.trf_blocks:
            # The attention weights are exactly what goes into this dropout layer
            hooks.append(block.att.dropout.register_forward_hook(record_attention))
            hooks.append(block.register_forward_hook(record_guess))
        model(idx)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    return Inspection(torch.stack(attention), torch.stack(top_ids), torch.stack(top_probs))
