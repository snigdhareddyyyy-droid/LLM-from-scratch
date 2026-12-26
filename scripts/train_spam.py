"""Finetune GPT-2 as a spam classifier and report its results.

Run from the repository root: python -m scripts.train_spam
"""

import argparse
import json
import time
from pathlib import Path

import torch

from llm_scratch.data import get_tokenizer
from llm_scratch.pretrained import load_gpt2
from llm_scratch.spam import (
    balanced_split, evaluate_classifier, load_messages, make_loader, prepare_classifier,
    save_classifier, train_classifier,
)


def main():
    parser = argparse.ArgumentParser(description="Finetune GPT-2 as a spam classifier.")
    parser.add_argument("--train-all", action="store_true", help="train every weight, not only the last block")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--results", default="results/spam_last_block.json")
    parser.add_argument("--weights", default="checkpoints/spam_last_block.pth")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer()
    train, val, test, leftover = balanced_split(load_messages(), seed=args.seed)

    def loader(messages, shuffle=False):
        return make_loader(messages, tokenizer, args.max_length, args.batch_size, shuffle)

    model = prepare_classifier(load_gpt2(drop_rate=0.0), args.train_all).to(device)
    start = time.time()
    history = train_classifier(model, loader(train, True), loader(val), device, args.epochs, args.lr)
    seconds = time.time() - start

    results = {
        "trained": "all weights" if args.train_all else "last block",
        "trained_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epochs": args.epochs, "seed": args.seed, "device": str(device),
        "training_seconds": round(seconds),
        "messages": {"train": len(train), "validation": len(val), "test": len(test)},
        "history": history,
        "test": evaluate_classifier(model, loader(test), device),
        "unseen_normal_messages": evaluate_classifier(model, loader(leftover), device),
    }
    path = Path(args.results)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    save_classifier(model, args.weights)
    print(json.dumps({k: results[k] for k in ("test", "unseen_normal_messages")}, indent=2))


if __name__ == "__main__":
    main()
