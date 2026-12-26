# LLM from scratch

A GPT model built from scratch in PyTorch, following Sebastian Raschka's book
*Build a Large Language Model (From Scratch)*. A full README comes later; this
page covers setup.

## Setup

```bash
pip install -r requirements-dev.txt
python -m pytest                          # run the tests
python -m scripts.pretrain --epochs 10    # train on the-verdict.txt
```

## Layout

| Path | Contents |
|---|---|
| `llm_scratch/` | Model, data loading, training and text generation |
| `scripts/pretrain.py` | Trains the model and saves the weights and loss chart |
| `tests/` | Tests, which need no downloads |
| `first.ipynb` | The learning notebook, building each piece step by step |

## Credit and license

Parts of the code are adapted from
[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
(Apache License 2.0). See [NOTICE](NOTICE) and [LICENSE](LICENSE).
