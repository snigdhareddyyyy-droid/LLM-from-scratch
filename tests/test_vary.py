import random

from llm_scratch.vary import Varier, drop_numbers, excerpt, has_digit

MESSAGES = [("win 500 cash now call 0906", 1), ("see you soon", 0), ("on my way", 0), ("ok then", 0)]


def test_excerpt_is_a_run_of_words_from_the_message():
    text = " ".join(f"w{i}" for i in range(30))
    for seed in range(50):
        short = excerpt(text, random.Random(seed))
        assert short in text and 5 <= len(short.split()) <= 12
    assert excerpt("too short") == "too short"


def test_drop_numbers_never_leaves_an_empty_message():
    assert drop_numbers("win 500 cash 4u") == "win cash"
    assert drop_numbers("500 600") == "500 600"


def test_spam_only_loses_words():
    vary = Varier(MESSAGES, probability=1, rng=random.Random(0))
    text = MESSAGES[0][0]
    for _ in range(50):
        assert set(vary(text, 1).split()) <= set(text.split())


def test_normal_messages_can_gain_length_and_numbers():
    vary = Varier(MESSAGES, probability=1, rng=random.Random(0))
    results = [vary("see you soon", 0) for _ in range(50)]
    assert any(has_digit(text) for text in results)
    assert any(len(text.split()) > 5 for text in results)


def test_probability_zero_changes_nothing():
    assert Varier(MESSAGES, probability=0)("see you soon", 0) == "see you soon"
