# LLM from scratch

[![Tests](https://github.com/snigdhareddyyyy-droid/LLM-from-scratch/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/snigdhareddyyyy-droid/LLM-from-scratch/actions/workflows/tests.yml)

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
- **A spam checker that was tested on messages made to fool it.** It learned to rely on length and
  numbers, so the training was changed to stop that. It explains each verdict, and it
  copes with disguises such as "fr33" and "f r e e", including tricks it never
  trained on ([`explain.py`](llm_scratch/explain.py),
  [`disguise.py`](llm_scratch/disguise.py)).
- **A KV cache from scratch**, which makes generation up to 7.9 times faster in the
  test below without changing the text ([`LayerCache`](llm_scratch/model.py)).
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

### Finding and fixing the spam checker's shortcuts

The 99.2% above hides a problem. The first version missed "You have won a free
prize, call now". In this dataset, 94% of spam contains a digit, and only 4% of the
spam used for training has 10 words or fewer, against 47% of the normal messages.
The model had learned to use both as shortcuts.

Two changes to the training messages, each applied to a random half of them:

- **Disguises:** words written as "fr33" or "f r e e", in both spam and normal messages.
- **Length and numbers:** spam is shortened or loses its numbers. Normal messages
  are shortened, joined together or given numbers ([`vary.py`](llm_scratch/vary.py)).

| Out of 143 spam messages, caught | First version | + disguises | + length and numbers |
|---|---|---|---|
| Unchanged | 142 | 143 | 143 |
| Numbers removed | 128 | 134 | 142 |
| First 8 words only | 82 | 99 | 132 |
| First 8 words, numbers removed | 54 | 81 | 132 |
| Digits: fr33 | 143 | 140 | 142 |
| Spaces: f r e e | 122 | 140 | 140 |
| Dots: f.r.e.e (never trained on) | 133 | 140 | 139 |
| Cyrillic lookalikes (never trained on) | 130 | 137 | 137 |

| Normal messages wrongly flagged | First version | + disguises | + length and numbers |
|---|---|---|---|
| Unseen messages | 46 of 3,876 | 98 of 3,876 | 114 of 3,876 |
| Those with 25 words or more | 15 of 590 | 38 of 590 | 24 of 590 |
| Test messages written like "fr33" | 43 of 115 | 7 of 115 | 7 of 115 |

The cost is more false alarms, 2.9% of ordinary messages instead of 1.2%. The demo
uses the last version. These are single runs, so differences of a few messages don't
mean much. The shortened test messages are made in a similar way to the training
ones, so real short spam may be harder.

### Which words drove the verdict

Each word is removed in turn, and the change in the model's score is that word's
effect. To check that this reflects the model, the three strongest words were
deleted from each spam message it had caught, and compared with deleting three
random words:

| Verdicts turned to "not spam" | First version | + disguises | + length and numbers |
|---|---|---|---|
| Three strongest words deleted | 20 of 138 | 15 of 139 | 5 of 139 |
| Three random words deleted | 2 of 138 | 1 of 139 | 1 of 139 |

The highlighted words matter more than random ones, but few verdicts hang on three
words. The latest version spreads its decision over more of the message.

### Instructions: before and after finetuning

LoRA, 913 training examples, about 5 minutes, tested on 107 held-out instructions:

| | Original GPT-2 | After finetuning |
|---|---|---|
| Loss on the reference answers | 3.54 | 1.44 |
| Answers matching the reference exactly | 0 | 4 |

It learns to answer in the right form, where the original mostly repeats the
question.

### Speed: with and without the KV cache

Without a cache, the model rereads the whole text for every new token. With one, it
keeps each earlier token's keys and values and reads only the new token:

| New tokens | Without | With | Speed-up |
|---|---|---|---|
| 25 | 1.24 s | 0.54 s | 2.3× |
| 50 | 2.65 s | 0.99 s | 2.7× |
| 100 | 6.91 s | 1.98 s | 3.5× |
| 200 | 19.7 s | 4.19 s | 4.7× |
| 400 | 69.2 s | 8.72 s | 7.9× |

The text was identical each time. Beyond 1,024 tokens, the model's limit, the cache
stops helping: the oldest token is dropped, every position shifts, and the text has
to be reread.

### Known limits

- Facts and arithmetic are often wrong. This is a small model from 2019.
- The spam checker still misses some disguised spam without a number, such as "Y0u
  h4ve w0n a fr33 pr1ze, c4ll n0w", and can flag genuine one-time passwords.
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
| Time generation with and without the cache | `python -m scripts.time_generation` |
| See the guess after each layer | `python -m scripts.inspect_text "The Eiffel Tower is in the city of"` |
| Train the spam checker | `python -m scripts.train_spam --method lora` (or `full`, `last_block`) |
| Train the version in the demo | `python -m scripts.train_spam --method lora --disguise --vary` |
| See which words drove a verdict | `python -m scripts.explain_spam "Claim your free prize now"` |
| Compare the versions on messages made to fool them | `python -m scripts.check_spam_robustness` |
| Train the instruction follower | `python -m scripts.train_instruct --method lora` (or `full`) |
| Train from random weights on one story | `python -m scripts.pretrain --epochs 10` |

A GPU is used if there is one, but isn't needed.

### Build the browser demo

First train the spam checker with `--method lora --disguise --vary` and the
instruction follower with `--method lora`, then:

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
| [`tests/`](tests) | Tests, which need no downloads and run on GitHub for every change |

## Credit and license

Parts of the code are adapted from
[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (Apache
License 2.0), and the instruction dataset comes from there too. The pretrained
weights are OpenAI's GPT-2. Spam messages are from the
[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
This project is under the same license: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
