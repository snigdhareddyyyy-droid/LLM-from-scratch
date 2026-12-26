"""Test spam classifiers on disguised messages, and check that explanations hold up.

Run from the repository root after training with and without --disguise:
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


def outcomes(model, messages, tokenizer):
    scores = spam_log_odds(model, [text for text, _ in messages], tokenizer)
    spam = [score > 0 for score, (_, label) in zip(scores, messages) if label == 1]
    normal = [score > 0 for score, (_, label) in zip(scores, messages) if label == 0]
    return {
        "spam_caught": sum(spam), "spam_total": len(spam),
        "normal_flagged": sum(normal), "normal_total": len(normal),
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
    parser = argparse.ArgumentParser(description="Test spam classifiers on disguised messages.")
    parser.add_argument("--weights", nargs="+", default=[
        "checkpoints/spam_lora.pth", "checkpoints/spam_lora_disguise.pth"])
    parser.add_argument("--results", default="results/spam_disguises.json")
    args = parser.parse_args()
    tokenizer = get_tokenizer()
    test = balanced_split(load_messages())[2]

    results = {"disguises_never_trained_on": list(HELD_OUT), "models": {}}
    for weights in args.weights:
        model = load_classifier(weights)
        report = {"plain": outcomes(model, test, tokenizer)}
        for kind in DISGUISES:
            rng = random.Random(0)  # every model sees the same disguised messages
            changed = [(disguise(text, kind, rng), label) for text, label in test]
            report[kind] = outcomes(model, changed, tokenizer)
        report["explanations"] = faithfulness(model, test, tokenizer)
        results["models"][Path(weights).stem] = report
        print(weights, json.dumps(report, indent=2), flush=True)
    Path(args.results).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
