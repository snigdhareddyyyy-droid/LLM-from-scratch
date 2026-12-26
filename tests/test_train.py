import math

import torch

from llm_scratch.data import create_dataloader
from llm_scratch.train import calc_loss_loader, evaluate_model, plot_losses, train_model


def test_training_learns_and_records_real_losses(model, tokenizer, tmp_path):
    torch.manual_seed(123)
    text = "the cat sat on the mat. " * 12
    loader = create_dataloader(text, tokenizer, batch_size=4, max_length=16, stride=16)
    device = torch.device("cpu")
    before = calc_loss_loader(loader, model, device)

    train_losses, val_losses, tokens_seen = train_model(
        model, loader, loader, torch.optim.AdamW(model.parameters(), lr=3e-3), device,
        num_epochs=5, eval_freq=2, eval_iter=2, start_context="the", tokenizer=tokenizer,
    )

    assert calc_loss_loader(loader, model.eval(), device) < before / 2
    assert len(train_losses) == len(val_losses) == len(tokens_seen) > 1
    # The validation list must hold losses, not token counts
    assert all(0 < loss < 2 * math.log(128) for loss in val_losses)
    assert tokens_seen[0] == 4 * 16 and tokens_seen == sorted(tokens_seen)

    plot_losses(tokens_seen, train_losses, val_losses, tmp_path / "losses.png")
    assert (tmp_path / "losses.png").stat().st_size > 0


def test_loss_of_empty_loader_is_nan(model):
    assert math.isnan(calc_loss_loader([], model, torch.device("cpu")))


def test_evaluation_leaves_model_in_training_mode(model, tokenizer):
    loader = create_dataloader("a" * 80, tokenizer, batch_size=2, max_length=16, stride=16)
    evaluate_model(model, loader, loader, torch.device("cpu"), eval_iter=1)
    assert model.training
