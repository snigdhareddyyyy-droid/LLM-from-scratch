"""Text generation and conversion between text and token ids."""

import torch


def text_to_token_ids(text, tokenizer):
    ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(ids).unsqueeze(0)  # add the batch dimension


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


@torch.no_grad()
def generate(
    model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None, use_cache=True
):
    """Repeatedly append one new token to idx, of shape (batch, tokens).

    temperature=0 always picks the most likely token. Higher values sample more
    freely, and top_k limits the choice to the k most likely tokens.
    Generation stops early once every text in the batch produces eos_id.
    use_cache=False rereads the whole text for every new token, which gives the
    same result more slowly. Call model.eval() first, or dropout makes the output random.
    """
    cache = None
    for _ in range(max_new_tokens):
        if use_cache and idx.shape[1] <= context_size:
            new = idx if cache is None else idx[:, -1:]
            cache = cache or model.new_cache()
            logits = model(new, cache)[:, -1, :]
        else:
            # Once the text is too long, dropping its first token moves every other
            # token to a new position, so nothing in the cache would still be right
            logits = model(idx[:, -context_size:])[:, -1, :]
        if top_k is not None:
            kth_largest = torch.topk(logits, min(top_k, logits.shape[-1])).values[:, -1:]
            logits = logits.masked_fill(logits < kth_largest, -torch.inf)
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if eos_id is not None and (idx_next == eos_id).all():
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx
