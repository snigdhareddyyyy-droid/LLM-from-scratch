# LLM from scratch

GPT-2 built from scratch in PyTorch, finetuned to spot spam and follow
instructions, and opened up so you can watch it think.

**[Try the live demo](https://snigdhareddyyyy-droid.github.io/LLM-from-scratch/)** ·
**[Read how it works](https://snigdhareddyyyy-droid.github.io/LLM-from-scratch/explainer.html)**

The demo runs the model entirely in your browser, with no server. It downloads
142 MB once and works best on a computer.

![The model's best guess after each of its 12 layers, beside the words it paid attention to](docs/look-inside.png)

*The guess for "The Eiffel Tower is in the city of" moves from "the" to "Rome",
"London" and finally "Paris".*

## What's different here

The project starts from Sebastian Raschka's book *Build a Large Language Model
(From Scratch)*, then adds:

- **A look inside the model.** Every attention map and the best guess after each
  layer, recorded with hooks and without changing the model
  ([`inspect_model.py`](llm_scratch/inspect_model.py)).
- **LoRA from scratch**, compared with two other finetuning methods on accuracy,
  time, memory and file size ([`lora.py`](llm_scratch/lora.py)).
- **Spam verdicts that explain themselves**, and a spam checker tested on
  disguised messages such as "fr33" and "f r e e", including tricks it never
  trained on ([`explain.py`](llm_scratch/explain.py),
  [`disguise.py`](llm_scratch/disguise.py)).
- **A demo with no server.** One 8-bit model takes the LoRA weights as inputs, so
  a single download serves GPT-2, the spam checker and the instruction follower
  ([`export_browser.py`](scripts/export_browser.py)).
- **Cleaner evaluation.** Repeated messages and instructions are removed before
  splitting, so no test example has been seen in training.

## Results

All runs used the 124M model on 4 CPU cores. Full numbers, including every
instruction answer, are in [`results/`](results).

### Spam: LoRA compared with full finetuning

| Method | Weights trained | Time | Peak memory | Saved file | Test accuracy | Normal messages wrongly flagged |
|---|---|---|---|---|---|---|
| Full finetuning | 124,441,346 | 9.9 min | 5.9 GB | 498 MB | 98.4% | 39 of 3,876 |
| LoRA, rank 8 | 296,450 | 4.9 min | 3.7 GB | 1.2 MB | 99.2% | 46 of 3,876 |
| Last block only | 7,090,946 | 2.9 min | 1.8 GB | 28 MB | 98.4% | 61 of 3,876 |

The accuracies are effectively equal: each is one run on 258 messages, so 0.8
points is two messages. LoRA used a learning rate of 5e-4 and the others 5e-5.

### Disguised spam

A second LoRA version trained with half its messages disguised, both spam and
normal, so that a disguise alone doesn't decide the answer. Both versions were
then tested on the same 143 spam and 115 normal messages:

| Test messages | Spam caught: standard | with disguises | Normal flagged: standard | with disguises |
|---|---|---|---|---|
| Unchanged | 142 | 143 | 1 | 6 |
| Digits: fr33 | 143 | 140 | 43 | 7 |
| Spaces: f r e e | 122 | 140 | 0 | 5 |
| Dots: f.r.e.e (never trained on) | 133 | 140 | 2 | 0 |
| Cyrillic lookalikes (never trained on) | 130 | 137 | 0 | 2 |

The cost is more false alarms on ordinary messages: 98 of the 3,876 other normal
messages, up from 46. The demo uses this version. These are single runs, so
differences of a few messages don't mean much.

### Which words drove the verdict

Each word is removed in turn, and the change in the model's score is that word's
effect. To check that this reflects the model, the three strongest words were
deleted from each spam message it had caught. With the second version, that
turned 15 of 139 verdicts to "not spam", compared with 1 of 139 when deleting
three random words. Most verdicts survive because spam usually has several giveaways.

### Instructions: before and after finetuning

LoRA, 913 training examples, about 5 minutes, tested on 107 held-out instructions:

| | Original GPT-2 | After finetuning |
|---|---|---|
| Loss on the reference answers | 3.54 | 1.44 |
| Answers matching the reference exactly | 0 | 4 |

It learns to answer in the right form, where the original mostly repeats the
question.

### Known limits

- Facts and arithmetic are often wrong. This is a small model from 2019.
- The spam checker leans on numbers, because 94% of the spam in the dataset
  contains a digit. Short spam without one gets through, even undisguised ("You
  have won a free prize, call now"), and genuine one-time passwords can be flagged.
- The demo has been tested in Chromium only.

## How it fits together

```mermaid
flowchart LR
    W[GPT-2 weights] --> M[GPT model<br>model.py]
    M --> G[Generate text]
    M --> I[Look inside<br>inspect_model.py]
    M --> S[Spam checker<br>spam.py]
    M --> F[Instruction follower<br>instruct.py]
    L[LoRA<br>lora.py] --> S
    L --> F
    M --> X[8-bit export]
    S --> X
    F --> X
    X --> D[Browser demo]
```

## Run it yourself

You need Python 3.10 or newer. Run every command from the repository's folder.

```bash
pip install -r requirements-dev.txt
python -m pytest
```

| To | Run |
|---|---|
| Generate text (downloads 550 MB once) | `python -m scripts.generate "Every effort moves you" --temperature 0.8 --top-k 40` |
| See the guess after each layer | `python -m scripts.inspect_text "The Eiffel Tower is in the city of"` |
| Train the spam checker | `python -m scripts.train_spam --method lora` (or `full`, `last_block`) |
| Train it on disguised messages too | `python -m scripts.train_spam --method lora --disguise` |
| See which words drove a verdict | `python -m scripts.explain_spam "Claim your free prize now"` |
| Compare both versions on disguised spam | `python -m scripts.check_spam_robustness` |
| Train the instruction follower | `python -m scripts.train_instruct --method lora` (or `full`) |
| Train from random weights on one story | `python -m scripts.pretrain --epochs 10` |

A GPU is used if there is one, but isn't needed.

### Build the browser demo

First train the spam checker with `--method lora --disguise` and the instruction
follower with `--method lora`, then:

```bash
pip install -r requirements-demo.txt
python -m scripts.export_browser
python -m http.server --directory demo
```

Open http://localhost:8000. The live site is served from the `gh-pages` branch,
which holds the contents of `demo/` including the model files.

## Layout

| Path | Contents |
|---|---|
| [`first.ipynb`](first.ipynb) | The learning notebook, building each piece step by step |
| [`llm_scratch/`](llm_scratch) | The model, data loading, training, finetuning, LoRA and inspection |
| [`scripts/`](scripts) | Commands for the table above |
| [`demo/`](demo) | The browser demo and the page explaining how it works |
| [`results/`](results) | Measured results written by the training scripts |
| [`tests/`](tests) | Tests, which need no downloads |

## Credit and license

Parts of the code are adapted from
[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (Apache
License 2.0), and the instruction dataset comes from there too. The pretrained
weights are OpenAI's GPT-2. Spam messages are from the
[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
This project is under the same license: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
