"""Test spam classifiers on disguised, short and number-free messages, and check
that explanations hold up.

Run from the repository root after training plain, with --disguise and with
--disguise --vary:
    python -m scripts.check_spam_robustness
"""

import argparse
import json
import random
from pathlib import Path

from llm_scratch.data import get_tokenizer
from llm_scratch.disguise import DISGUISES, HELD_OUT, disguise
from llm_scratch.explain import explain, spam_log_odds, split_words
from llm_scratch.spam import balanced_split, load_classifier, load_messages
from llm_scratch.vary import drop_numbers, has_digit


def outcomes(model, messages, tokenizer):
    scores = spam_log_odds(model, [text for text, _ in messages], tokenizer)
    spam = [score > 0 for score, (_, label) in zip(scores, messages) if label == 1]
    normal = [score > 0 for score, (_, label) in zip(scores, messages) if label == 0]
    return {
        "spam_caught": sum(spam), "spam_total": len(spam),
        "normal_flagged": sum(normal), "normal_total": len(normal),
    }


def first_words(text, n=8):
    return " ".join(split_words(text)[:n])


def shortcut_tests(test, leftover):
    """Messages where length or numbers would point to the wrong answer."""
    spam = [text for text, label in test if label == 1]
    normal = [text for text, _ in leftover]
    return {
        "spam_without_numbers": [(drop_numbers(t), 1) for t in spam],
        "spam_first_8_words": [(first_words(t), 1) for t in spam],
        "spam_first_8_words_without_numbers": [(first_words(drop_numbers(t)), 1) for t in spam],
        "normal_with_numbers": [(t, 0) for t in normal if any(map(has_digit, split_words(t)))],
        "normal_25_words_or_more": [(t, 0) for t in normal if len(split_words(t)) >= 25],
        "all_other_normal": leftover,
    }


def faithfulness(model, messages, tokenizer, remove=3, seed=0):
    """Do the words we highlight matter more than any others?

    Takes spam that the model catches, deletes its strongest words and, for
    comparison, the same number picked at random, and counts how often the
    verdict flips to "not spam".
    """
    rng = random.Random(seed)
    top_versions, random_versions = [], []
    for text, label in messages:
        words = split_words(text)
        if label != 1 or len(words) <= 2 * remove:
            continue
        score, effects = explain(model, text, tokenizer)
        if score <= 0:
            continue
        strongest = sorted(range(len(words)), key=lambda i: -effects[i][1])[:remove]
        for chosen, versions in (
            (strongest, top_versions), (rng.sample(range(len(words)), remove), random_versions)
        ):
            versions.append(" ".join(w for i, w in enumerate(words) if i not in chosen))
    flips = lambda texts: sum(s <= 0 for s in spam_log_odds(model, texts, tokenizer))  # noqa: E731
    return {
        "words_removed": remove, "messages": len(top_versions),
        "flipped_by_strongest": flips(top_versions), "flipped_by_random": flips(random_versions),
    }


def main():
    parser = argparse.ArgumentParser(description="Test spam classifiers on messages made to fool them.")
    parser.add_argument("--weights", nargs="+", default=[
        "checkpoints/spam_lora.pth", "checkpoints/spam_lora_disguise.pth",
        "checkpoints/spam_lora_disguise_vary.pth"])
    parser.add_argument("--results", default="results/spam_robustness.json")
    args = parser.parse_args()
    tokenizer = get_tokenizer()
    _, _, test, leftover = balanced_split(load_messages())

    results = {"disguises_never_trained_on": list(HELD_OUT), "models": {}}
    for weights in args.weights:
        model = load_classifier(weights)
        report = {"plain": outcomes(model, test, tokenizer)}
        for kind in DISGUISES:
            rng = random.Random(0)  # every model sees the same disguised messages
            changed = [(disguise(text, kind, rng), label) for text, label in test]
            report[kind] = outcomes(model, changed, tokenizer)
        for name, messages in shortcut_tests(test, leftover).items():
            report[name] = outcomes(model, messages, tokenizer)
        report["explanations"] = faithfulness(model, test, tokenizer)
        results["models"][Path(weights).stem] = report
        print(weights, json.dumps(report, indent=2), flush=True)
    Path(args.results).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
