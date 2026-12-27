"""Export GPT-2 and the two LoRA adapters for the browser demo.

Run from the repository root after training with --method lora (and --disguise --vary for spam):
    pip install -r requirements-demo.txt
    python -m scripts.export_browser

The model is written once. Each adapter's small matrices are inputs to it, so
one download serves the original GPT-2, the spam classifier and the instruction
follower.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from llm_scratch.pretrained import load_gpt2

PART_BYTES = 45_000_000  # GitHub refuses files over 100 MB, so the model is split


class BrowserGPT(nn.Module):
    """GPTModel's computation, with LoRA matrices and earlier tokens as inputs.

    Reusing the keys and values of earlier tokens (a "KV cache") means each new
    word only costs one token of work, not the whole text again.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.embedding = model.tok_emb.weight

    def forward(self, ids, lora_a, lora_b, past_keys, past_values, layers):
        model = self.model
        new, past = ids.shape[1], past_keys.shape[2]
        positions = torch.arange(past, past + new)
        x = nn.functional.embedding(ids, self.embedding) + model.pos_emb(positions)
        mask = torch.triu(torch.ones(new, past + new), diagonal=past + 1).bool()

        attention, keys, values, results = [], [], [], []
        for i, block in enumerate(model.trf_blocks):
            att, h = block.att, block.norm1(x)
            split = lambda t: t.view(1, -1, att.num_heads, att.head_dim).transpose(1, 2)  # noqa: E731
            query = split(att.W_query(h) + h @ lora_a[2 * i] @ lora_b[2 * i])
            value = split(att.W_value(h) + h @ lora_a[2 * i + 1] @ lora_b[2 * i + 1])
            key = torch.cat((past_keys[i : i + 1], split(att.W_key(h))), dim=2)
            value = torch.cat((past_values[i : i + 1], value), dim=2)
            scores = (query @ key.transpose(2, 3)).masked_fill(mask, float("-inf"))
            weights = torch.softmax(scores / att.head_dim**0.5, dim=-1)
            x = x + att.out_proj((weights @ value).transpose(1, 2).reshape(1, -1, att.d_out))
            x = x + block.ff(block.norm2(x))

            attention.append(weights)
            keys.append(key)
            values.append(value)
            results.append(model.final_norm(x[:, -1]))

        results = torch.cat(results)  # the last token after each layer
        logits = results[layers] @ self.embedding.T
        return logits, results, torch.cat(attention), torch.cat(keys), torch.cat(values)


def no_adapter(cfg_layers, emb_dim, rank):
    return torch.zeros(2 * cfg_layers, emb_dim, rank), torch.zeros(2 * cfg_layers, rank, emb_dim)


def export_float(model, path, rank):
    n_layers, emb_dim = len(model.trf_blocks), model.tok_emb.embedding_dim
    heads, head_dim = model.trf_blocks[0].att.num_heads, model.trf_blocks[0].att.head_dim
    past = torch.zeros(n_layers, heads, 3, head_dim)
    example = (
        torch.zeros(1, 5, dtype=torch.long), *no_adapter(n_layers, emb_dim, rank),
        past, past, torch.arange(n_layers),
    )
    torch.onnx.export(
        BrowserGPT(model).eval(), example, str(path), opset_version=17, dynamo=False,
        input_names=["ids", "lora_a", "lora_b", "past_keys", "past_values", "layers"],
        output_names=["logits", "results", "attention", "keys", "values"],
        dynamic_axes={
            "ids": {1: "new"}, "past_keys": {2: "past"}, "past_values": {2: "past"},
            "layers": {0: "shown"}, "logits": {0: "shown"},
            "attention": {2: "new", 3: "total"}, "keys": {2: "total"}, "values": {2: "total"},
        },
    )


def shrink(path, block=32):
    """Store the weights in 8 bits, with one scale for every 32 numbers."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    onnx_model = onnx.load(str(path))
    graph = onnx_model.graph
    embedding = next(t for t in graph.initializer if t.name == "embedding")
    vocab, emb_dim = embedding.dims
    # The exporter writes the output layer as a second, transposed copy
    output = next(t for t in graph.initializer if list(t.dims) == [emb_dim, vocab])

    blocks = numpy_helper.to_array(embedding).reshape(vocab, emb_dim // block, block)
    scale = (np.abs(blocks).max(axis=2, keepdims=True) / 127).astype(np.float16)
    small = np.round(blocks / scale.astype(np.float32)).clip(-127, 127).astype(np.int8)
    rebuild = [
        helper.make_node("Cast", ["emb_int8"], ["emb_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["emb_scale"], ["scale_f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["emb_f", "scale_f"], ["emb_blocks"]),
        helper.make_node("Reshape", ["emb_blocks", "emb_shape"], ["embedding"]),
        helper.make_node("Transpose", ["embedding"], [output.name], perm=[1, 0]),
    ]
    graph.initializer.remove(embedding)
    graph.initializer.remove(output)
    graph.initializer.extend([
        numpy_helper.from_array(small, "emb_int8"),
        numpy_helper.from_array(scale, "emb_scale"),
        numpy_helper.from_array(np.array([vocab, emb_dim]), "emb_shape"),
    ])
    nodes = rebuild + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)

    quantizer = MatMulNBitsQuantizer(
        onnx_model, bits=8, block_size=block, is_symmetric=True, accuracy_level=4
    )
    quantizer.process()
    return quantizer.model.model.SerializeToString()


def adapter_arrays(checkpoint, n_layers):
    """LoRA matrices in the order the exported model expects, then any output layer."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["method"] != "lora":
        raise ValueError(f"{checkpoint} was not trained with --method lora")
    weights, scale = saved["weights"], saved["alpha"] / saved["rank"]
    names = [f"trf_blocks.{i}.att.{q}" for i in range(n_layers) for q in ("W_query", "W_value")]
    arrays = [
        torch.stack([weights[f"{n}.A"] for n in names]),
        torch.stack([weights[f"{n}.B"] for n in names]) * scale,
    ]
    if "out_head.weight" in weights:
        arrays += [weights["out_head.weight"], weights["out_head.bias"]]
    return arrays


def main():
    parser = argparse.ArgumentParser(description="Export the model for the browser demo.")
    parser.add_argument("--spam", default="checkpoints/spam_lora_disguise_vary.pth")
    parser.add_argument("--instruct", default="checkpoints/instruct_lora.pth")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--out", default="demo/model")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = load_gpt2(drop_rate=0.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gpt2.onnx"
        export_float(model, path, args.rank)
        data = shrink(path)
    for old in out.glob("gpt2.onnx.*"):
        old.unlink()
    for i, start in enumerate(range(0, len(data), PART_BYTES)):
        (out / f"gpt2.onnx.{i}").write_bytes(data[start : start + PART_BYTES])
    print(f"Model: {len(data) / 1e6:.0f} MB in {i + 1} parts")

    for name, checkpoint in (("spam_vary", args.spam), ("instruct", args.instruct)):
        arrays = adapter_arrays(checkpoint, len(model.trf_blocks))
        raw = np.concatenate([a.numpy().ravel() for a in arrays]).astype("<f4").tobytes()
        (out / f"{name}.bin").write_bytes(raw)
        print(f"{name} adapter: {len(raw) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
