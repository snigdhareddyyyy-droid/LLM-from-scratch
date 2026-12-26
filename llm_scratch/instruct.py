"""Finetunes GPT-2 to follow instructions."""

import json
import random
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from llm_scratch.generate import generate
from llm_scratch.lora import add_lora

DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
    "ch07/01_main-chapter-code/instruction-data.json"
)
METHODS = ("full", "lora")
END_ID = 50256  # <|endoftext|>, which marks the end of a response
IGNORE = -100  # positions with this target don't count towards the loss


def load_instructions(data_dir="data"):
    """Return entries with "instruction", "input" and "output", without repeats."""
    path = Path(data_dir) / "instruction-data.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            path.write_bytes(response.read())
    unique = {}
    for entry in json.loads(path.read_text(encoding="utf-8")):
        unique.setdefault((entry["instruction"], entry["input"]), entry)
    return list(unique.values())


def split_instructions(entries, train_frac=0.85, test_frac=0.1, seed=123):
    """Return shuffled train, validation and test lists."""
    entries = list(entries)
    random.Random(seed).shuffle(entries)
    train_end = int(len(entries) * train_frac)
    test_end = train_end + int(len(entries) * test_frac)
    return entries[:train_end], entries[test_end:], entries[train_end:test_end]


def format_prompt(instruction, input_text=""):
    """The Alpaca prompt style, up to the point where the response starts."""
    prompt = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{instruction}"
    )
    if input_text:
        prompt += f"\n\n### Input:\n{input_text}"
    return prompt + "\n\n### Response:\n"


def make_loader(entries, tokenizer, batch_size=8, max_length=512, shuffle=False):
    """Batches of (inputs, targets), where only the response counts as a target."""

    def encode(entry):
        prompt = tokenizer.encode(format_prompt(entry["instruction"], entry["input"]))
        response = tokenizer.encode(entry["output"]) + [END_ID]
        ids = (prompt + response)[: max_length + 1]
        targets = ([IGNORE] * (len(prompt) - 1) + response)[:max_length]
        return ids[:-1], targets

    def collate(batch):
        pairs = [encode(entry) for entry in batch]
        longest = max(len(inputs) for inputs, _ in pairs)
        inputs = [i + [END_ID] * (longest - len(i)) for i, _ in pairs]
        targets = [t + [IGNORE] * (longest - len(t)) for _, t in pairs]
        return torch.tensor(inputs), torch.tensor(targets)

    return DataLoader(entries, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def prepare_instruct(model, method="full", rank=8, alpha=16):
    """Choose what to train: every weight, or small LoRA matrices."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {', '.join(METHODS)}")
    return add_lora(model, rank, alpha) if method == "lora" else model


def response_loss(model, inputs, targets):
    """Loss summed over the response tokens, and how many there are."""
    logits = model(inputs)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE, reduction="sum"
    )
    return loss, (targets != IGNORE).sum()


@torch.no_grad()
def evaluate_loss(model, loader, device):
    """Average loss per response token."""
    model.eval()
    total, count = 0.0, 0
    for inputs, targets in loader:
        loss, tokens = response_loss(model, inputs.to(device), targets.to(device))
        total += loss.item()
        count += tokens.item()
    return total / count


def train_instruct(model, train_loader, val_loader, device, num_epochs=2, lr=5e-5):
    """Train and return one dict of losses per epoch."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.1)
    history = []
    for epoch in range(1, num_epochs + 1):
        model.train()
        total, count = 0.0, 0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            loss, tokens = response_loss(model, inputs.to(device), targets.to(device))
            (loss / tokens).backward()
            optimizer.step()
            total += loss.item()
            count += tokens.item()
        val_loss = evaluate_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": total / count, "val_loss": val_loss})
        print(f"Epoch {epoch}: train loss {total / count:.3f}, val loss {val_loss:.3f}", flush=True)
    return history


def respond(model, tokenizer, instruction, input_text="", max_new_tokens=60, **sampling):
    """Answer one instruction. sampling takes temperature and top_k."""
    model.eval()
    device = next(model.parameters()).device
    prompt = torch.tensor([tokenizer.encode(format_prompt(instruction, input_text))], device=device)
    out = generate(
        model, prompt, max_new_tokens, context_size=model.pos_emb.weight.shape[0],
        eos_id=END_ID, **sampling,
    )
    return tokenizer.decode(out[0, prompt.shape[1]:].tolist()).strip()
