"""Text generation and conversion between text and token ids."""

import torch


def text_to_token_ids(text, tokenizer):
    ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(ids).unsqueeze(0)  # add the batch dimension


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


@torch.no_grad()
def generate(model, idx, max_new_tokens, context_size):
    """Greedy decoding: repeatedly append the most likely next token.

    Call model.eval() first, or dropout makes the output random.
    """
    for _ in range(max_new_tokens):
        logits = model(idx[:, -context_size:])  # keep only what fits in the context
        idx_next = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
