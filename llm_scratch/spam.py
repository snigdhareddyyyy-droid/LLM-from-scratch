"""Finetunes GPT-2 to classify SMS messages as spam or not spam."""

import io
import random
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from llm_scratch.lora import add_lora

SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
LABELS = ("not spam", "spam")
METHODS = ("last_block", "full", "lora")
PAD_ID = 50256  # <|endoftext|>


def load_messages(data_dir="data"):
    """Return unique (text, label) pairs, downloading the dataset on first use.

    The dataset repeats several hundred messages. Duplicates are dropped so that
    no test message has already been seen in training.
    """
    path = Path(data_dir) / "SMSSpamCollection"
    if not path.exists():
        with urllib.request.urlopen(SPAM_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read("SMSSpamCollection"))

    messages = {}
    # split("\n"), because splitlines() would also break on characters inside messages
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            label, text = line.split("\t", 1)
            messages.setdefault(text.strip(), int(label == "spam"))
    return list(messages.items())


def balanced_split(messages, train_frac=0.7, val_frac=0.1, seed=123):
    """Return train, validation, test and leftover lists.

    The first three hold equal numbers of spam and normal messages overall. The
    leftover normal messages are never trained on, so they can measure how often
    ordinary messages are wrongly flagged.
    """
    rng = random.Random(seed)
    spam = [m for m in messages if m[1] == 1]
    ham = [m for m in messages if m[1] == 0]
    rng.shuffle(ham)
    balanced = spam + ham[: len(spam)]
    rng.shuffle(balanced)
    train_end = int(len(balanced) * train_frac)
    val_end = train_end + int(len(balanced) * val_frac)
    return balanced[:train_end], balanced[train_end:val_end], balanced[val_end:], ham[len(spam):]


def make_loader(messages, tokenizer, max_length, batch_size=8, shuffle=False, change=None):
    """Batches of (padded token ids, position of each last real token, labels).

    change(text, label), if given, rewrites each text every time it is loaded.
    """

    def collate(batch):
        texts = [change(text, label) if change else text for text, label in batch]
        ids = [tokenizer.encode(text)[:max_length] or [PAD_ID] for text in texts]
        longest = max(len(seq) for seq in ids)
        padded = torch.tensor([seq + [PAD_ID] * (longest - len(seq)) for seq in ids])
        last = torch.tensor([len(seq) - 1 for seq in ids])
        return padded, last, torch.tensor([label for _, label in batch])

    return DataLoader(messages, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def prepare_classifier(model, method="last_block", rank=8, alpha=16):
    """Swap the vocabulary output for two classes and choose what to train.

    method is "last_block" (the last transformer block and final norm), "full"
    (every weight) or "lora" (small matrices beside frozen weights). The new
    output layer is always trained.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {', '.join(METHODS)}")
    if method == "lora":
        add_lora(model, rank, alpha)
    else:
        for param in model.parameters():
            param.requires_grad = method == "full"
    if method == "last_block":
        for module in (model.trf_blocks[-1], model.final_norm):
            for param in module.parameters():
                param.requires_grad = True
    model.out_head = torch.nn.Linear(model.tok_emb.embedding_dim, len(LABELS))
    return model


def classify_logits(model, ids, last):
    """Scores from each message's last real token, the only one that sees it all."""
    return model(ids)[torch.arange(len(ids), device=ids.device), last]


def train_classifier(model, train_loader, val_loader, device, num_epochs=5, lr=5e-5):
    """Train and return one dict of losses and accuracy per epoch."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.1)
    history = []
    for epoch in range(1, num_epochs + 1):
        model.train()
        total, count = 0.0, 0
        for ids, last, labels in train_loader:
            optimizer.zero_grad()
            logits = classify_logits(model, ids.to(device), last.to(device))
            loss = torch.nn.functional.cross_entropy(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
            count += len(labels)
        val = evaluate_classifier(model, val_loader, device)
        history.append(
            {"epoch": epoch, "train_loss": total / count,
             "val_loss": val["loss"], "val_accuracy": val["accuracy"]}
        )
        print(
            f"Epoch {epoch}: train loss {total / count:.3f}, "
            f"val loss {val['loss']:.3f}, val accuracy {val['accuracy']:.1%}", flush=True,
        )
    return history


@torch.no_grad()
def evaluate_classifier(model, loader, device):
    """Loss, accuracy and the four outcome counts, with spam as the positive class."""
    model.eval()
    total_loss = 0.0
    counts = {"true_spam": 0, "false_spam": 0, "true_ham": 0, "false_ham": 0}
    for ids, last, labels in loader:
        labels = labels.to(device)
        logits = classify_logits(model, ids.to(device), last.to(device))
        total_loss += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        predicted = logits.argmax(dim=-1)
        counts["true_spam"] += ((predicted == 1) & (labels == 1)).sum().item()
        counts["false_spam"] += ((predicted == 1) & (labels == 0)).sum().item()
        counts["true_ham"] += ((predicted == 0) & (labels == 0)).sum().item()
        counts["false_ham"] += ((predicted == 0) & (labels == 1)).sum().item()
    n = sum(counts.values())
    return {
        "loss": total_loss / n,
        "accuracy": (counts["true_spam"] + counts["true_ham"]) / n,
        **counts,
    }


@torch.no_grad()
def spam_probability(model, text, tokenizer, device="cpu", max_length=256):
    model.eval()
    ids = tokenizer.encode(text)[:max_length]
    if not ids:
        raise ValueError("The message is empty")
    logits = model(torch.tensor([ids], device=device))[0, -1]
    return torch.softmax(logits, dim=-1)[1].item()


def save_classifier(model, path, size="124M", method="last_block", rank=8, alpha=16):
    """Save only the trained weights; the rest are the public GPT-2 ones."""
    trained = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    settings = {"size": size, "method": method, "rank": rank, "alpha": alpha}
    torch.save({**settings, "weights": trained}, path)


def load_classifier(path, cache_dir="checkpoints"):
    from llm_scratch.pretrained import load_gpt2

    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = prepare_classifier(
        load_gpt2(saved["size"], cache_dir, drop_rate=0.0),
        saved.get("method", "last_block"), saved.get("rank", 8), saved.get("alpha", 16),
    )
    unexpected = model.load_state_dict(saved["weights"], strict=False).unexpected_keys
    if unexpected:
        raise RuntimeError(f"Unexpected weights in {path}: {unexpected}")
    return model.eval()
