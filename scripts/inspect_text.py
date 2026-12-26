"""Print what GPT-2 would predict after each of its layers.

Run from the repository root: python -m scripts.inspect_text "The Eiffel Tower is in the city of"
"""

import argparse

from llm_scratch.data import get_tokenizer
from llm_scratch.generate import text_to_token_ids
from llm_scratch.inspect_model import inspect_model
from llm_scratch.pretrained import GPT2_MODELS, load_gpt2


def main():
    parser = argparse.ArgumentParser(description="Show GPT-2's prediction after each layer.")
    parser.add_argument("text")
    parser.add_argument("--size", choices=GPT2_MODELS, default="124M")
    parser.add_argument("--k", type=int, default=3, help="guesses to show per layer")
    args = parser.parse_args()

    tokenizer = get_tokenizer()
    result = inspect_model(load_gpt2(args.size), text_to_token_ids(args.text, tokenizer), args.k)
    for layer, (ids, probs) in enumerate(zip(result.top_ids[:, -1], result.top_probs[:, -1]), 1):
        guesses = "  ".join(f"{tokenizer.decode([i])!r} {p:.1%}" for i, p in zip(ids.tolist(), probs.tolist()))
        print(f"Layer {layer:2}: {guesses}")


if __name__ == "__main__":
    main()
