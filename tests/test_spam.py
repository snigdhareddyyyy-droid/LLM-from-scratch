import pytest
import torch

from llm_scratch import GPTModel, pretrained, spam
from tests.test_pretrained import fake_gpt2_weights
from safetensors.torch import save_file


@pytest.fixture(autouse=True)
def small_pad_id(monkeypatch):
    monkeypatch.setattr(spam, "PAD_ID", 0)  # the test model's vocabulary is tiny


@pytest.fixture
def classifier(cfg):
    torch.manual_seed(123)
    return spam.prepare_classifier(GPTModel(cfg), "full")


def test_load_messages_drops_duplicates(tmp_path):
    (tmp_path / "SMSSpamCollection").write_text("ham\thi\nspam\tWIN\tnow\nham\thi\n", encoding="utf-8")
    assert spam.load_messages(tmp_path) == [("hi", 0), ("WIN\tnow", 1)]


def test_split_is_balanced_and_never_overlaps():
    messages = [(f"s{i}", 1) for i in range(50)] + [(f"h{i}", 0) for i in range(200)]
    train, val, test, leftover = spam.balanced_split(messages)
    assert [len(p) for p in (train, val, test, leftover)] == [70, 10, 20, 150]
    assert sum(label for _, label in train + val + test) == 50
    assert sorted(train + val + test + leftover) == sorted(messages)


def test_padding_does_not_change_the_prediction(classifier, tokenizer):
    classifier.eval()
    ids, last, _ = next(iter(spam.make_loader([("hey", 0), ("a longer text", 1)], tokenizer, 16, 2)))
    batched = torch.softmax(spam.classify_logits(classifier, ids, last), -1)[:, 1]
    alone = [spam.spam_probability(classifier, t, tokenizer) for t in ("hey", "a longer text")]
    torch.testing.assert_close(batched, torch.tensor(alone))


def test_only_the_last_block_trains_by_default(cfg):
    model = spam.prepare_classifier(GPTModel(cfg))
    names = {n.rsplit(".", 1)[0] for n, p in model.named_parameters() if p.requires_grad}
    assert all(n.startswith(("trf_blocks.1.", "final_norm", "out_head")) for n in names)
    assert not model.tok_emb.weight.requires_grad


def test_classifier_learns(classifier, tokenizer):
    data = [(f"win cash {i}", 1) for i in range(16)] + [(f"see you {i}", 0) for i in range(16)]
    loader = spam.make_loader(data, tokenizer, 16, shuffle=True)
    history = spam.train_classifier(classifier, loader, loader, torch.device("cpu"), 8, lr=3e-3)
    assert history[-1]["val_accuracy"] == 1.0
    result = spam.evaluate_classifier(classifier, loader, torch.device("cpu"))
    assert (result["true_spam"], result["true_ham"]) == (16, 16)


def test_empty_message_is_rejected(classifier, tokenizer):
    with pytest.raises(ValueError):
        spam.spam_probability(classifier, "", tokenizer)


@pytest.mark.parametrize("method", spam.METHODS)
def test_save_and_load_round_trip(method, cfg, tokenizer, tmp_path, monkeypatch):
    cfg = {**cfg, "qkv_bias": True}
    save_file(fake_gpt2_weights(cfg), tmp_path / "gpt2-tiny.safetensors")
    monkeypatch.setitem(pretrained.GPT2_MODELS, "tiny", (cfg, "unused"))
    model = spam.prepare_classifier(pretrained.load_gpt2("tiny", tmp_path), method, rank=4)
    with torch.no_grad():  # stand in for training
        for param in model.parameters():
            if param.requires_grad:
                param += 0.1 * torch.randn_like(param)
    spam.save_classifier(model, tmp_path / "spam.pth", size="tiny", method=method, rank=4)
    loaded = spam.load_classifier(tmp_path / "spam.pth", cache_dir=tmp_path)
    assert spam.spam_probability(loaded, "hello", tokenizer) == spam.spam_probability(model, "hello", tokenizer)
