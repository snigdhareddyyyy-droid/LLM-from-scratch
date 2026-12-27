"""Rewrites messages the way spammers do to slip past filters."""

import random
import re

LEET = str.maketrans("aeiostAEIOST", "431057431057")
# Cyrillic letters that look the same as Latin ones but are different characters
LOOKALIKE = str.maketrans("aceiopxyACEHIKMOPTX", "асеіорхуАСЕНІКМОРТХ")

DISGUISES = {
    "digits": lambda word: word.translate(LEET),         # free -> fr33
    "spaces": lambda word: " ".join(word),               # free -> f r e e
    "dots": lambda word: ".".join(word),                 # free -> f.r.e.e
    "lookalikes": lambda word: word.translate(LOOKALIKE),  # free -> frее, with Cyrillic е
}
# Training uses only these, so the other two test whether the model copes with
# tricks it has never seen
TRAINED = ("digits", "spaces")
HELD_OUT = ("dots", "lookalikes")


def disguise(text, kind, rng=random, share=0.7):
    """Disguise about `share` of the words with three or more letters.

    Phone numbers, codes and links are left alone, because changing them would
    break them for the person receiving the message.
    """
    def change(match):
        return DISGUISES[kind](match[0]) if rng.random() < share else match[0]

    return re.sub(r"(?<![\w./@])[A-Za-z]{3,}(?![\w/@]|\.\w|://)", change, text)


def randomly_disguise(text, kinds=TRAINED, probability=0.5, rng=random):
    """For training. Apply it to both classes, so that a disguise alone never
    gives the answer away."""
    return disguise(text, rng.choice(kinds), rng) if rng.random() < probability else text
