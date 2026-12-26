# LLM from scratch

A GPT model built from scratch in PyTorch, following Sebastian Raschka's book
*Build a Large Language Model (From Scratch)*. A full README comes later; this
page covers setup.

## Setup

```bash
pip install -r requirements-dev.txt
python -m pytest                          # run the tests
python -m scripts.pretrain --epochs 10    # train on the-verdict.txt
python -m scripts.generate "Every effort moves you"   # GPT-2 weights, downloads 550 MB once
python -m scripts.train_spam              # finetune as a spam classifier, about 4 minutes on 4 CPU cores
```

## Layout

| Path | Contents |
|---|---|
| `llm_scratch/` | Model, data loading, training and text generation, GPT-2 weight loading, spam classification |
| `scripts/pretrain.py` | Trains the model and saves the weights and loss chart |
| `scripts/generate.py` | Generates text with GPT-2's pretrained weights |
| `scripts/train_spam.py` | Finetunes the spam classifier and saves its results |
| `results/` | Measured results from the training scripts |
| `tests/` | Tests, which need no downloads |
| `first.ipynb` | The learning notebook, building each piece step by step |

## Credit and license

Parts of the code are adapted from
[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
(Apache License 2.0). See [NOTICE](NOTICE) and [LICENSE](LICENSE).
