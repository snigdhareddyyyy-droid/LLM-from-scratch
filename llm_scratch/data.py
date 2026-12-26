"""Turns raw text into batches of (input, target) token ids for pretraining."""

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


def get_tokenizer():
    """GPT-2's byte-pair tokenizer. Downloads its vocabulary on first use."""
    return tiktoken.get_encoding("gpt2")


class GPTDataset(Dataset):
    """Overlapping windows of tokens; each target is its input shifted by one."""

    def __init__(self, text, tokenizer, max_length, stride):
        token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        if len(token_ids) <= max_length:
            raise ValueError(
                f"Text has {len(token_ids)} tokens; it needs more than max_length ({max_length})"
            )
        starts = range(0, len(token_ids) - max_length, stride)
        self.input_ids = [torch.tensor(token_ids[i : i + max_length]) for i in starts]
        self.target_ids = [torch.tensor(token_ids[i + 1 : i + max_length + 1]) for i in starts]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(
    text, tokenizer, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True
):
    dataset = GPTDataset(text, tokenizer, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def split_text(text, train_ratio=0.9):
    split_idx = int(train_ratio * len(text))
    return text[:split_idx], text[split_idx:]
