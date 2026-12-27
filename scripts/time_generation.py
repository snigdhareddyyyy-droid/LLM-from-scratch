"""Time text generation with and without the KV cache.

Run from the repository root: python -m scripts.time_generation
"""

import argparse
import json
import time
from pathlib import Path

import torch

from llm_scratch.data import get_tokenizer
from llm_scratch.generate import generate, text_to_token_ids
from llm_scratch.pretrained import load_gpt2


def main():
    parser = argparse.ArgumentParser(description="Time generation with and without the KV cache.")
    parser.add_argument("--prompt", default="Every effort moves you")
    parser.add_argument("--lengths", type=int, nargs="+", default=[25, 50, 100, 200, 400])
    parser.add_argument("--repeats", type=int, default=3, help="the fastest run counts")
    parser.add_argument("--results", default="results/kv_cache.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_gpt2(drop_rate=0.0).to(device).eval()
    idx = text_to_token_ids(args.prompt, get_tokenizer()).to(device)

    def run(length, use_cache):
        start = time.perf_counter()
        out = generate(model, idx, length, context_size=1024, use_cache=use_cache)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start, out

    run(5, True)  # warm up
    rows = []
    for length in args.lengths:
        seconds, texts = {}, {}
        for name, use_cache in (("without_cache", False), ("with_cache", True)):
            runs = [run(length, use_cache) for _ in range(args.repeats)]
            seconds[name] = round(min(time_taken for time_taken, _ in runs), 2)
            texts[name] = runs[0][1]
        rows.append({
            "new_tokens": length, "seconds": seconds,
            "speed_up": round(seconds["without_cache"] / seconds["with_cache"], 1),
            "same_text": torch.equal(texts["without_cache"], texts["with_cache"]),
        })
        print(json.dumps(rows[-1]), flush=True)
    results = {"device": str(device), "cpu_threads": torch.get_num_threads(), "runs": rows}
    Path(args.results).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
