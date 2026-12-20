"""Train the TinyStories BPE vocabulary on the training split only."""

import argparse
from pathlib import Path
from time import perf_counter

import yaml

from cs336_basics.bpe import train_bpe

EOS = "<|endoftext|>"
TRAIN_TEXT = Path("data/TinyStoriesV2-GPT4-train.txt")
VALID_TEXT = Path("data/TinyStoriesV2-GPT4-valid.txt")
TOKENIZER = Path("data/tinystories.yaml")


def save_tokenizer_yaml(vocab, merges, fname):
    Path(fname).parent.mkdir(parents=True, exist_ok=True)
    with open(fname, "w", encoding="utf-8") as f:
        yaml.safe_dump({"vocab": vocab, "merges": merges}, f, sort_keys=False)


def load_tokenizer_yaml(fname):
    with open(fname, encoding="utf-8") as f:
        data = yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    return {int(k): v for k, v in data["vocab"].items()}, [tuple(pair) for pair in data["merges"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TRAIN_TEXT)
    parser.add_argument("--output", type=Path, default=TOKENIZER)
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    start = perf_counter()
    vocab, merges = train_bpe(args.input, args.vocab_size, [EOS], workers=args.workers)
    save_tokenizer_yaml(vocab, merges, args.output)
    print(f"{args.output}: {len(vocab)} tokens, {len(merges)} merges, {perf_counter() - start:.1f}s")
