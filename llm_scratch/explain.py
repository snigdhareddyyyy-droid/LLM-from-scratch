"""Explains a spam verdict by removing one word at a time and scoring again."""

import re

import torch

from llm_scratch.spam import classify_logits, make_loader


@torch.no_grad()
def spam_log_odds(model, texts, tokenizer, device="cpu", max_length=256, batch_size=16):
    """How strongly each text looks like spam: above 0 means spam.

    Unlike a probability, this keeps changing when the model is nearly certain.
    """
    model.eval()
    loader = make_loader([(text, 0) for text in texts], tokenizer, max_length, batch_size)
    logits = [classify_logits(model, ids.to(device), last.to(device)) for ids, last, _ in loader]
    logits = torch.cat(logits)
    return (logits[:, 1] - logits[:, 0]).tolist()


def split_words(text):
    return re.findall(r"\S+", text)


def explain(model, text, tokenizer, device="cpu", max_length=256):
    """Return (log-odds of spam, [(word, effect), ...]).

    A word's effect is how far the log-odds fall when it is removed. Positive
    words pushed towards spam and negative ones away from it.
    """
    words = split_words(text)
    if not words:
        raise ValueError("The message is empty")
    shorter = [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
    full, *without = spam_log_odds(model, [" ".join(words), *shorter], tokenizer, device, max_length)
    return full, [(word, full - score) for word, score in zip(words, without)]
