import torch

from llm_scratch.spam import prepare_classifier, save_classifier
from scripts.export_browser import BrowserGPT, adapter_arrays, no_adapter


def run(browser, ids, cfg, adapter, past=None):
    if past is None:
        empty = torch.zeros(cfg["n_layers"], cfg["n_heads"], 0, cfg["emb_dim"] // cfg["n_heads"])
        past = (empty, empty)
    return browser(ids, *adapter, *past, torch.arange(cfg["n_layers"]))


def test_browser_model_matches_with_and_without_the_cache(model, cfg):
    model.out_head.weight = model.tok_emb.weight  # as in GPT-2
    browser = BrowserGPT(model)
    adapter = no_adapter(cfg["n_layers"], cfg["emb_dim"], rank=4)
    ids = torch.randint(0, 128, (1, 9))
    logits, _, _, keys, values = run(browser, ids[:, :6], cfg, adapter)
    torch.testing.assert_close(logits[-1], model(ids[:, :6])[0, -1])
    continued = run(browser, ids[:, 6:], cfg, adapter, (keys, values))
    torch.testing.assert_close(continued[0][-1], model(ids)[0, -1])
    assert continued[2].shape == (cfg["n_layers"], cfg["n_heads"], 3, 9)


def test_exported_adapter_gives_the_trained_answer(model, cfg, tmp_path):
    browser = BrowserGPT(model)
    vocabulary_head = model.out_head
    prepare_classifier(model, "lora", rank=4)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param += 0.1 * torch.randn_like(param)
    save_classifier(model, tmp_path / "spam.pth", method="lora", rank=4)
    ids = torch.randint(0, 128, (1, 7))
    expected = model(ids)[0, -1]

    # The browser model starts from the frozen layers, without the trained ones
    for block in model.trf_blocks:
        block.att.W_query, block.att.W_value = block.att.W_query.linear, block.att.W_value.linear
    model.out_head = vocabulary_head
    a, b, weight, bias = adapter_arrays(tmp_path / "spam.pth", cfg["n_layers"])
    results = run(browser, ids, cfg, (a, b))[1]
    torch.testing.assert_close(results[-1] @ weight.T + bias, expected)
