"""LoRA (low-rank adaptation) from scratch.

Finetuning normally changes a layer's whole weight matrix W. LoRA freezes W and
learns a small correction instead: W + (alpha / rank) * A @ B, where A and B are
thin matrices. For a 768 x 768 layer and rank 8, that is 12,288 trained numbers
instead of 589,824.
"""

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """A frozen linear layer plus a small trainable correction."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be at least 1")
        self.linear = linear
        for param in linear.parameters():
            param.requires_grad = False
        self.scale = alpha / rank
        weight = linear.weight
        self.A = nn.Parameter(weight.new_empty(linear.in_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # B starts at zero, so the model begins exactly as it was before LoRA
        self.B = nn.Parameter(weight.new_zeros(rank, linear.out_features))

    def forward(self, x):
        return self.linear(x) + self.scale * (x @ self.A @ self.B)

    def merge(self):
        """Return one ordinary linear layer with the correction added in."""
        with torch.no_grad():
            # nn.Linear stores its weight as (outputs, inputs), hence the transpose
            self.linear.weight += self.scale * (self.A @ self.B).T
        return self.linear


def add_lora(model, rank=8, alpha=16, targets=("W_query", "W_value")):
    """Freeze the model and add LoRA to the named layers of every block, in place."""
    for param in model.parameters():
        param.requires_grad = False
    layers = [
        (parent, name, child)
        for parent in model.trf_blocks.modules()
        for name, child in parent.named_children()
        if name in targets and isinstance(child, nn.Linear)
    ]
    if not layers:
        raise ValueError(f"No linear layers named {targets}")
    for parent, name, child in layers:
        setattr(parent, name, LoRALinear(child, rank, alpha))
    return model


def merge_lora(model):
    """Fold every LoRA correction into its layer, so generation has no extra cost."""
    layers = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, LoRALinear)
    ]
    for parent, name, child in layers:
        setattr(parent, name, child.merge())
    return model
