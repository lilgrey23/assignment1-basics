"""Generate a continuation using the tokenizer and weights in a training checkpoint."""

import argparse
from pathlib import Path

import torch

from cs336_basics.bpe import Tokenizer
from cs336_basics.run_bpe import EOS
from cs336_basics.transformer import TransformerLM, decode


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = state["metadata"]
    tokenizer = Tokenizer(metadata["vocab"], metadata["merges"], [EOS])
    model = TransformerLM(**metadata["model_config"], device=device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, tokenizer, state["iteration"]


def generate(model, tokenizer, prompt, max_new_tokens=256, temperature=0.8, top_p=0.95):
    eos_id = tokenizer.vocab_to_id[EOS.encode()]
    # An empty prompt starts a new document. Hide that synthetic prefix.
    prefix = tokenizer.encode(prompt) or [eos_id]
    ids = decode(model, prefix, max_new_tokens, temperature, top_p, eos_id)
    generated = ids[len(prefix) :]
    return tokenizer.decode(generated), len(generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/tinystories/best.pt"))
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Write the prompt and continuation as UTF-8")
    args = parser.parse_args()
    model, tokenizer, step = load_model(args.checkpoint, args.device)
    torch.manual_seed(args.seed)
    continuation, count = generate(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_p)
    text = args.prompt + continuation
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(f"step {step} | {count} new tokens | temperature {args.temperature} | top-p {args.top_p}")
    print(text)


if __name__ == "__main__":
    main()
