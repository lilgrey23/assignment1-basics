"""Encode both TinyStories splits into ordered uint16 token streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from cs336_basics.bpe import Tokenizer
from cs336_basics.pretokenization_example import document_chunks, read_chunk
from cs336_basics.run_bpe import EOS, TOKENIZER, TRAIN_TEXT, VALID_TEXT, load_tokenizer_yaml


def _init_worker(tokenizer_path):
    global tokenizer
    vocab, merges = load_tokenizer_yaml(tokenizer_path)
    if EOS.encode() not in vocab.values() or min(vocab) < 0 or max(vocab) > np.iinfo(np.uint16).max:
        raise ValueError("Expected an EOS token and IDs that fit in uint16")
    tokenizer = Tokenizer(vocab, merges, [EOS])


def _encode_chunk(chunk):
    text = read_chunk(chunk)
    ids = tokenizer.encode(text)
    if tokenizer.decode(ids) != text:
        raise ValueError(f"Tokenizer round-trip failed at byte {chunk[1]}")
    return np.asarray(ids, dtype=np.uint16)


def prepare_data(train, valid, tokenizer_path, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(tokenizer_path,)) as pool:
        for name, path in (("valid", valid), ("train", train)):
            start = perf_counter()
            chunks = document_chunks(path, EOS.encode())
            dest = output / f"{name}.bin"
            tmp = dest.with_suffix(".bin.tmp")
            with tmp.open("wb") as f:
                # Keep the original document order and limit in-flight data.
                for i in range(0, len(chunks), workers * 4):
                    for ids in pool.map(_encode_chunk, chunks[i : i + workers * 4]):
                        ids.tofile(f)
            tmp.replace(dest)
            print(f"{dest}: {dest.stat().st_size // 2:,} tokens, {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_TEXT)
    parser.add_argument("--valid", type=Path, default=VALID_TEXT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare_data(args.train, args.valid, args.tokenizer, args.output, args.workers)
