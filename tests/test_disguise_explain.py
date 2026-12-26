import random

import pytest
import torch

from llm_scratch import GPTModel, spam
from llm_scratch.disguise import DISGUISES, HELD_OUT, TRAINED, disguise, randomly_disguise
from llm_scratch.explain import explain, spam_log_odds


@pytest.fixture
def classifier(cfg, monkeypatch):
    monkeypatch.setattr(spam, "PAD_ID", 0)
    torch.manual_seed(123)
    return spam.prepare_classifier(GPTModel(cfg), "full")


@pytest.mark.parametrize(
    "kind, expected",
    [("digits", "fr33 c45h"), ("spaces", "f r e e c a s h"), ("dots", "f.r.e.e c.a.s.h")],
)
def test_disguises(kind, expected):
    assert disguise("free cash", kind, share=1) == expected


def test_lookalikes_look_the_same_but_are_different_characters():
    changed = disguise("price", "lookalikes", share=1)
    assert len(changed) == 5 and changed != "price" and not changed.isascii()


@pytest.mark.parametrize("kind", DISGUISES)
def test_numbers_and_links_are_left_alone(kind):
    text = "09061701461 www.win.com A21B me@mail.com http://win.com/now"
    assert disguise(text, kind, share=1) == text


def test_training_never_uses_the_held_out_disguises():
    assert set(TRAINED).isdisjoint(HELD_OUT) and set(TRAINED + HELD_OUT) == set(DISGUISES)
    rng = random.Random(0)
    seen = {randomly_disguise("free", rng=rng) for _ in range(200)}
    assert seen == {"free", "fr33", "f r e e"}


def test_effect_is_the_change_from_removing_the_word(classifier, tokenizer):
    full, effects = explain(classifier, "win free  cash", tokenizer)
    assert [word for word, _ in effects] == ["win", "free", "cash"]
    whole, without = spam_log_odds(classifier, ["win free cash", "win cash"], tokenizer)
    assert full == pytest.approx(whole, abs=1e-5)
    assert effects[1][1] == pytest.approx(whole - without, abs=1e-5)


def test_one_word_and_empty_messages(classifier, tokenizer):
    assert len(explain(classifier, "win", tokenizer)[1]) == 1
    with pytest.raises(ValueError):
        explain(classifier, "  ", tokenizer)
