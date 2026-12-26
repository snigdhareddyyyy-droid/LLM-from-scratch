"""Finetune GPT-2 to follow instructions and compare it with the original.

Run from the repository root: python -m scripts.train_instruct --method lora
"""

import argparse
import json
import time
from pathlib import Path

import torch

from llm_scratch.data import get_tokenizer
from llm_scratch.instruct import (
    METHODS, evaluate_loss, load_instructions, make_loader, prepare_instruct, respond,
    split_instructions, train_instruct,
)
from llm_scratch.pretrained import GPT2_MODELS, load_gpt2


def answer_all(model, tokenizer, entries):
    return [respond(model, tokenizer, e["instruction"], e["input"]) for e in entries]


def exact_matches(answers, entries):
    return sum(a.strip().lower() == e["output"].strip().lower() for a, e in zip(answers, entries))


def main():
    parser = argparse.ArgumentParser(description="Finetune GPT-2 to follow instructions.")
    parser.add_argument("--method", choices=METHODS, default="full", help="which weights to train")
    parser.add_argument("--size", choices=GPT2_MODELS, default="124M")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--alpha", type=float, default=16, help="LoRA scaling")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, help="default: 5e-4 for LoRA, 5e-5 otherwise")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 5e-4 if args.method == "lora" else 5e-5

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer()
    train, val, test = split_instructions(load_instructions(), seed=args.seed)
    val_loader = make_loader(val, tokenizer, args.batch_size)
    test_loader = make_loader(test, tokenizer, args.batch_size)

    model = load_gpt2(args.size, drop_rate=0.0).to(device)
    before = {"test_loss": evaluate_loss(model, test_loader, device)}
    before_answers = answer_all(model, tokenizer, test)

    model = prepare_instruct(model, args.method, args.rank, args.alpha)
    torch.manual_seed(args.seed)
    train_loader = make_loader(train, tokenizer, args.batch_size, shuffle=True)
    start = time.time()
    history = train_instruct(model, train_loader, val_loader, device, args.epochs, args.lr)
    seconds = time.time() - start
    after = {"test_loss": evaluate_loss(model, test_loader, device)}
    after_answers = answer_all(model, tokenizer, test)

    name = f"instruct_{args.method}" + ("" if args.size == "124M" else f"_{args.size}")
    weights = Path("checkpoints") / f"{name}.pth"
    weights.parent.mkdir(parents=True, exist_ok=True)
    trained = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    settings = {"size": args.size, "method": args.method, "rank": args.rank, "alpha": args.alpha}
    torch.save({**settings, "weights": trained}, weights)

    before["exact_answers"] = exact_matches(before_answers, test)
    after["exact_answers"] = exact_matches(after_answers, test)
    results = {
        "method": args.method, "size": args.size, "learning_rate": args.lr,
        "epochs": args.epochs, "seed": args.seed, "device": str(device),
        "trained_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_seconds": round(seconds),
        "saved_megabytes": round(weights.stat().st_size / 1e6, 1),
        "entries": {"train": len(train), "validation": len(val), "test": len(test)},
        "history": history, "before": before, "after": after,
        "test_answers": [
            {**entry, "before": b, "after": a}
            for entry, b, a in zip(test, before_answers, after_answers)
        ],
    }
    path = Path("results") / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"before": before, "after": after}, indent=2))


if __name__ == "__main__":
    main()
