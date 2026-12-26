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
python -m scripts.inspect_text "The Eiffel Tower is in the city of"   # the prediction after each layer
python -m scripts.train_spam              # finetune as a spam classifier, about 4 minutes on 4 CPU cores
```

## LoRA compared with full finetuning

LoRA, written from scratch in `llm_scratch/lora.py`, freezes GPT-2 and trains
small matrices beside its query and value layers. All three methods below were
trained on the same spam data for 5 epochs on 4 CPU cores.

| Method | Weights trained | Time | Peak memory | Saved file | Test accuracy |
|---|---|---|---|---|---|
| Full finetuning | 124,441,346 | 9.9 min | 5.9 GB | 498 MB | 98.4% |
| LoRA (rank 8) | 296,450 | 4.9 min | 3.7 GB | 1.2 MB | 99.2% |
| Last block only | 7,090,946 | 2.9 min | 1.8 GB | 28 MB | 98.4% |

The accuracies are effectively equal: each is one run on 258 test messages, so
0.8 points is two messages. LoRA used a learning rate of 5e-4 and the others
5e-5. Reproduce a row with `python -m scripts.train_spam --method lora` (or
`full`, or `last_block`).

## Layout

| Path | Contents |
|---|---|
| `llm_scratch/` | Model, data loading, training and text generation, GPT-2 weight loading, spam classification, LoRA |
| `scripts/pretrain.py` | Trains the model and saves the weights and loss chart |
| `scripts/generate.py` | Generates text with GPT-2's pretrained weights |
| `scripts/inspect_text.py` | Shows how GPT-2's prediction forms, layer by layer |
| `scripts/train_spam.py` | Finetunes the spam classifier and saves its results |
| `results/` | Measured results from the training scripts |
| `tests/` | Tests, which need no downloads |
| `first.ipynb` | The learning notebook, building each piece step by step |

## Credit and license

Parts of the code are adapted from
[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
(Apache License 2.0). See [NOTICE](NOTICE) and [LICENSE](LICENSE).
