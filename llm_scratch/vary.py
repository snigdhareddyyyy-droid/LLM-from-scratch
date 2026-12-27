"""Varies training messages so that length and numbers don't give the answer away.

In the SMS Spam Collection, 94% of spam contains a digit and most of it is 20 to
30 words long, while normal messages are usually short and have no digits. A model
can score well by noticing only that, and then misses short spam without a number.
"""

import random

from llm_scratch.explain import split_words


def has_digit(word):
    return any(character.isdigit() for character in word)


def excerpt(text, rng=random, shortest=5, longest=12):
    """A run of consecutive words, or the whole text if it is already short."""
    words = split_words(text)
    length = rng.randint(shortest, longest)
    start = rng.randint(0, max(0, len(words) - length))
    return " ".join(words[start : start + length])


def drop_numbers(text):
    """Remove every word with a digit, unless nothing would be left."""
    return " ".join(w for w in split_words(text) if not has_digit(w)) or text


class Varier:
    """Changes a message without changing its label.

    Spam is shortened, loses its numbers, or both. Normal messages are shortened,
    joined into longer ones, or given numbers taken from spam.
    """

    def __init__(self, messages, probability=0.5, rng=random):
        self.normal = [text for text, label in messages if label == 0]
        self.numbers = [w for text, label in messages if label == 1 for w in split_words(text) if has_digit(w)]
        self.probability, self.rng = probability, rng

    def __call__(self, text, label):
        rng = self.rng
        if rng.random() >= self.probability:
            return text
        if label == 1:
            kind = rng.choice(("short", "no numbers", "both"))
            text = text if kind == "short" else drop_numbers(text)
            return text if kind == "no numbers" else excerpt(text, rng)
        kind = rng.choice(("short", "long", "numbers"))
        if kind == "short":
            return excerpt(text, rng)
        if kind == "long":
            return " ".join([text, *rng.sample(self.normal, 2)])
        words = split_words(text)
        for number in rng.sample(self.numbers, rng.randint(1, 2)):
            words.insert(rng.randint(0, len(words)), number)
        return " ".join(words)
