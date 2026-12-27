"""Finetune GPT-2 as a spam classifier and report its results.

Run from the repository root: python -m scripts.train_spam
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

from llm_scratch.data import get_tokenizer
from llm_scratch.disguise import TRAINED, randomly_disguise
from llm_scratch.pretrained import load_gpt2
from llm_scratch.spam import (
    METHODS, balanced_split, evaluate_classifier, load_messages, make_loader, prepare_classifier,
    save_classifier, train_classifier,
)
from llm_scratch.vary import Varier


def peak_memory_megabytes():
    """Highest memory use so far: GPU memory if there is a GPU, else the process's.

    Returns None on Windows without a GPU, where Python can't measure it.
    """
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e6
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def main():
    parser = argparse.ArgumentParser(description="Finetune GPT-2 as a spam classifier.")
    parser.add_argument("--method", choices=METHODS, default="last_block", help="which weights to train")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--alpha", type=float, default=16, help="LoRA scaling")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, help="default: 5e-4 for LoRA, 5e-5 otherwise")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--disguise", action="store_true",
                        help="disguise half the training messages, of both kinds, differently each epoch")
    parser.add_argument("--vary", action="store_true",
                        help="vary the length and numbers of half the training messages")
    parser.add_argument("--results", help="default: results/spam_<method>[_disguise][_vary].json")
    parser.add_argument("--weights", help="default: checkpoints/spam_<method>[_disguise][_vary].pth")
    args = parser.parse_args()
    name = f"spam_{args.method}" + ("_disguise" if args.disguise else "") + ("_vary" if args.vary else "")
    if args.lr is None:
        # LoRA's correction starts at zero and needs larger steps to grow
        args.lr = 5e-4 if args.method == "lora" else 5e-5

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer()
    train, val, test, leftover = balanced_split(load_messages(), seed=args.seed)

    def loader(messages, shuffle=False, change=None):
        return make_loader(messages, tokenizer, args.max_length, args.batch_size, shuffle, change)

    model = prepare_classifier(load_gpt2(drop_rate=0.0), args.method, args.rank, args.alpha).to(device)
    torch.manual_seed(args.seed)  # so every method sees the messages in the same order
    rng = random.Random(args.seed)
    varier = Varier(train, rng=rng)

    def change(text, label):
        text = varier(text, label) if args.vary else text
        return randomly_disguise(text, rng=rng) if args.disguise else text

    start = time.time()
    history = train_classifier(
        model, loader(train, True, change), loader(val), device, args.epochs, args.lr
    )
    seconds = time.time() - start
    peak_memory = peak_memory_megabytes()

    results = {
        "method": args.method,
        "disguises_trained_on": list(TRAINED) if args.disguise else [],
        "varied_length_and_numbers": args.vary,
        "learning_rate": args.lr,
        "trained_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "epochs": args.epochs, "seed": args.seed, "device": str(device),
        "training_seconds": round(seconds),
        "peak_memory_megabytes": peak_memory and round(peak_memory),
        "messages": {"train": len(train), "validation": len(val), "test": len(test)},
        "history": history,
        "test": evaluate_classifier(model, loader(test), device),
        "unseen_normal_messages": evaluate_classifier(model, loader(leftover), device),
    }
    weights = args.weights or f"checkpoints/{name}.pth"
    save_classifier(model, weights, method=args.method, rank=args.rank, alpha=args.alpha)
    results["saved_megabytes"] = round(Path(weights).stat().st_size / 1e6, 1)
    path = Path(args.results or f"results/{name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: results[k] for k in ("test", "unseen_normal_messages")}, indent=2))


if __name__ == "__main__":
    main()
