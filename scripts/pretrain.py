"""Pretrain the 124M GPT model on a text file.

Run from the repository root: python -m scripts.pretrain --epochs 10
"""

import argparse
from pathlib import Path

import torch

from llm_scratch import GPT_CONFIG_124M, GPTModel
from llm_scratch.data import create_dataloader, get_tokenizer, split_text
from llm_scratch.train import plot_losses, train_model


def main():
    parser = argparse.ArgumentParser(description="Pretrain the 124M GPT model on a text file.")
    parser.add_argument("--text", default="the-verdict.txt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--out", default="checkpoints")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {**GPT_CONFIG_124M, "context_length": args.context_length}
    tokenizer = get_tokenizer()

    train_text, val_text = split_text(Path(args.text).read_text(encoding="utf-8"))
    loader_args = dict(
        batch_size=args.batch_size, max_length=args.context_length, stride=args.context_length
    )
    train_loader = create_dataloader(train_text, tokenizer, **loader_args)
    val_loader = create_dataloader(
        val_text, tokenizer, shuffle=False, drop_last=False, **loader_args
    )

    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    train_losses, val_losses, tokens_seen = train_model(
        model, train_loader, val_loader, optimizer, device, args.epochs,
        eval_freq=5, eval_iter=5, start_context="Every effort moves you", tokenizer=tokenizer,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "model_state_dict": model.state_dict()}, out / "pretrained.pth")
    plot_losses(tokens_seen, train_losses, val_losses, out / "losses.png")
    print(f"Saved weights and loss chart to {out}/")


if __name__ == "__main__":
    main()
