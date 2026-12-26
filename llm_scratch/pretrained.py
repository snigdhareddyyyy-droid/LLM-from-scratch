"""Loads OpenAI's pretrained GPT-2 weights into our GPTModel."""

from pathlib import Path

import torch

from llm_scratch.config import GPT2_CONFIG_124M, GPT2_CONFIG_355M
from llm_scratch.model import GPTModel

# Size -> (config, download URL)
GPT2_MODELS = {
    "124M": (
        GPT2_CONFIG_124M,
        "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors",
    ),
    "355M": (
        GPT2_CONFIG_355M,
        "https://huggingface.co/openai-community/gpt2-medium/resolve/main/model.safetensors",
    ),
}


def convert_gpt2_weights(gpt2, n_layers):
    """Rename and reshape GPT-2's published tensors to match GPTModel's layers.

    GPT-2 stores its linear weights as (inputs, outputs), the transpose of
    nn.Linear, and keeps query, key and value together in one tensor.
    """
    ours = {
        "tok_emb.weight": gpt2["wte.weight"],
        "pos_emb.weight": gpt2["wpe.weight"],
        "out_head.weight": gpt2["wte.weight"],  # GPT-2 reuses the token embeddings
        "final_norm.scale": gpt2["ln_f.weight"],
        "final_norm.shift": gpt2["ln_f.bias"],
    }
    linear_layers = {
        "attn.c_proj": "att.out_proj",
        "mlp.c_fc": "ff.layers.0",
        "mlp.c_proj": "ff.layers.2",
    }
    for i in range(n_layers):
        src, dst = f"h.{i}", f"trf_blocks.{i}"

        weights = gpt2[f"{src}.attn.c_attn.weight"].T.chunk(3, dim=0)
        biases = gpt2[f"{src}.attn.c_attn.bias"].chunk(3, dim=0)
        for name, weight, bias in zip(("W_query", "W_key", "W_value"), weights, biases):
            ours[f"{dst}.att.{name}.weight"] = weight
            ours[f"{dst}.att.{name}.bias"] = bias

        for theirs, name in linear_layers.items():
            ours[f"{dst}.{name}.weight"] = gpt2[f"{src}.{theirs}.weight"].T
            ours[f"{dst}.{name}.bias"] = gpt2[f"{src}.{theirs}.bias"]

        for n in (1, 2):
            ours[f"{dst}.norm{n}.scale"] = gpt2[f"{src}.ln_{n}.weight"]
            ours[f"{dst}.norm{n}.shift"] = gpt2[f"{src}.ln_{n}.bias"]
    return ours


def load_gpt2(size="124M", cache_dir="checkpoints", **overrides):
    """Return a GPTModel holding GPT-2's weights, downloading them on first use.

    overrides change the config, for example drop_rate=0.0 for finetuning.
    """
    from safetensors.torch import load_file

    if size not in GPT2_MODELS:
        raise ValueError(f"Unknown size {size!r}; choose from {', '.join(GPT2_MODELS)}")
    base_cfg, url = GPT2_MODELS[size]
    path = Path(cache_dir) / f"gpt2-{size}.safetensors"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path))

    model = GPTModel({**base_cfg, **overrides})
    weights = convert_gpt2_weights(load_file(path), base_cfg["n_layers"])
    # The causal masks are fixed values that we build ourselves, so they are the
    # only entries allowed to be missing.
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [name for name in missing if not name.endswith("att.mask")]
    if missing or unexpected:
        raise RuntimeError(f"Weights do not match: missing {missing}, unexpected {unexpected}")
    return model.eval()
