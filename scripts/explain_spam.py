"""Check one message for spam and show which words drove the verdict.

Run from the repository root:
    python -m scripts.explain_spam "Claim your free prize now"
"""

import argparse
import math

from llm_scratch.data import get_tokenizer
from llm_scratch.explain import explain
from llm_scratch.spam import load_classifier


def main():
    parser = argparse.ArgumentParser(description="Explain a spam verdict word by word.")
    parser.add_argument("message")
    parser.add_argument("--weights", default="checkpoints/spam_lora_disguise_vary.pth")
    args = parser.parse_args()

    score, effects = explain(load_classifier(args.weights), args.message, get_tokenizer())
    verdict = "spam" if score > 0 else "not spam"
    print(f"{verdict} ({1 / (1 + math.exp(-score)):.1%} chance of spam)\n")
    longest = max(len(word) for word, _ in effects)
    scale = max(abs(effect) for _, effect in effects) or 1
    for word, effect in effects:
        bar = ("+" if effect > 0 else "-") * round(20 * abs(effect) / scale)
        print(f"{word:<{longest}}  {effect:+6.2f}  {bar}")
    print("\n+ pushed towards spam, - pushed away from it")


if __name__ == "__main__":
    main()
