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

## Browser demo

**[Try it live](https://snigdhareddyyyy-droid.github.io/LLM-from-scratch/)** (a 142 MB download, best on a computer).

`demo/` runs the model in the visitor's browser: continue a text, follow an
instruction (next to the original GPT-2's answer), check a message for spam, and
see each layer's guess and attention. To build it, train both adapters with
`--method lora`, then:

```bash
pip install -r requirements-demo.txt
python -m scripts.export_browser            # writes 142 MB to demo/model
python -m http.server --directory demo      # open http://localhost:8000
```

The live site is served from the `gh-pages` branch, which holds the contents of
`demo/` including the model files.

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

## Following instructions

`python -m scripts.train_instruct --method lora` teaches GPT-2 to answer
instructions, using 913 examples and about 5 minutes of training on 4 CPU cores.
On 107 held-out instructions:

| | Original GPT-2 | After finetuning |
|---|---|---|
| Loss on the reference answers | 3.54 | 1.44 |
| Answers matching the reference exactly | 0 | 4 |

It learns to answer in the right form, where the original mostly repeats the
question. Its facts and arithmetic are still often wrong, which is a limit of
the 124M model. `results/instruct_lora.json` has every answer, before and after.

## Layout

| Path | Contents |
|---|---|
| `llm_scratch/` | Model, data loading, training and text generation, GPT-2 weight loading, spam classification, LoRA, instruction following |
| `scripts/pretrain.py` | Trains the model and saves the weights and loss chart |
| `scripts/generate.py` | Generates text with GPT-2's pretrained weights |
| `scripts/inspect_text.py` | Shows how GPT-2's prediction forms, layer by layer |
| `scripts/train_spam.py` | Finetunes the spam classifier and saves its results |
| `scripts/train_instruct.py` | Finetunes the instruction follower and compares it with GPT-2 |
| `results/` | Measured results from the training scripts |
| `demo/` | The browser demo; `scripts/export_browser.py` prepares its model |
| `tests/` | Tests, which need no downloads |
| `first.ipynb` | The learning notebook, building each piece step by step |

## Credit and license

Parts of the code are adapted from
[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
(Apache License 2.0). See [NOTICE](NOTICE) and [LICENSE](LICENSE).
