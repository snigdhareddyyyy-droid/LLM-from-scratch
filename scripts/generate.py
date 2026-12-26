"""Generate text with pretrained GPT-2 weights in our model.

Run from the repository root: python -m scripts.generate "Every effort moves you"
"""

import argparse

import torch

from llm_scratch.data import get_tokenizer
from llm_scratch.generate import generate, text_to_token_ids, token_ids_to_text
from llm_scratch.pretrained import GPT2_MODELS, load_gpt2


def main():
    parser = argparse.ArgumentParser(description="Generate text with GPT-2 weights.")
    parser.add_argument("prompt")
    parser.add_argument("--size", choices=GPT2_MODELS, default="124M")
    parser.add_argument("--max-new-tokens", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 always picks the likeliest token")
    parser.add_argument("--top-k", type=int, default=None, help="sample only from the k likeliest tokens")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer()
    model = load_gpt2(args.size).to(device)
    out = generate(
        model, text_to_token_ids(args.prompt, tokenizer).to(device), args.max_new_tokens,
        context_size=model.pos_emb.weight.shape[0],
        temperature=args.temperature, top_k=args.top_k,
    )
    print(token_ids_to_text(out, tokenizer))


if __name__ == "__main__":
    main()
