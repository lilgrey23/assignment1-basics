"""Evaluate a saved checkpoint on every next-token target in a validation split."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from cs336_basics.decode import load_model
from cs336_basics.run import open_tokens
from cs336_basics.transformer import cross_entropy_loss


@torch.inference_mode()
def evaluate_all(model, data, batch_size):
    """Use non-overlapping context windows and count the final partial window too."""
    if batch_size < 1 or len(data) < 2:
        raise ValueError("Expected a positive batch size and at least two tokens")
    device = next(model.parameters()).device
    model.eval()
    context = model.context_length
    n_targets = len(data) - 1
    total = torch.zeros((), dtype=torch.float64, device=device)
    start = 0
    while start < n_targets:
        remaining = n_targets - start
        rows = max(1, min(batch_size, remaining // context))
        width = min(remaining, context)
        count = rows * width
        ids = torch.from_numpy(np.asarray(data[start : start + count + 1], dtype=np.int64)).to(device)
        logits = model(ids[:-1].view(rows, width))
        loss = cross_entropy_loss(logits, ids[1:].view(rows, width))
        total += loss.double() * count
        start += count
    return total.item() / n_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/tinystories/best.pt"))
    parser.add_argument("--valid-data", type=Path, default=Path("data/valid.bin"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model, tokenizer, step = load_model(args.checkpoint, args.device)
    data = open_tokens(args.valid_data, len(tokenizer.vocab), model.context_length)
    loss = evaluate_all(model, data, args.batch_size)
    result = json.dumps(dict(step=step, targets=len(data) - 1, loss=loss, perplexity=math.exp(loss)), indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
