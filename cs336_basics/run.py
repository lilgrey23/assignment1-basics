"""Train the Transformer LM on memory-mapped uint16 token IDs."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cs336_basics.run_bpe import EOS, TOKENIZER, load_tokenizer_yaml
from cs336_basics.transformer import (
    AdamW,
    TransformerLM,
    cross_entropy_loss,
    data_loading,
    gradient_clipping,
    load_checkpoint,
    lr_schedule,
    save_checkpoint,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", default="data/train.bin")
    parser.add_argument("--valid-data", default="data/valid.bin")
    parser.add_argument("--tokenizer", default=str(TOKENIZER))
    parser.add_argument("--out-dir", default="runs/tinystories")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="Resume latest.pt using this run's saved configuration")
    parser.add_argument("--stop-after", type=int, help="Pause at this step without shortening the LR schedule")
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--theta", type=float, default=10_000)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--iterations", type=int, help="Default budget is 327,680,000 tokens")
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--min-lr", type=float)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--betas", type=float, nargs=2, default=[0.9, 0.95])
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    args = parser.parse_args(argv)
    if args.resume:
        saved = json.loads((Path(args.out_dir) / "config.json").read_text(encoding="utf-8"))
        for key in ("device", "out_dir", "resume", "stop_after"):
            saved.pop(key, None)
        vars(args).update(saved)
    if (
        min(
            args.batch_size,
            args.context_length,
            args.d_model,
            args.num_heads,
            args.d_ff,
            args.num_layers,
            args.log_every,
            args.eval_every,
            args.eval_batches,
            args.save_every,
        )
        < 1
    ):
        parser.error("Sizes and logging intervals must be positive")
    if args.d_model % (2 * args.num_heads):
        parser.error("Each RoPE head must have an even dimension")
    if args.grad_clip <= 0 or args.theta <= 0:
        parser.error("Gradient clip threshold and RoPE theta must be positive")
    if args.iterations is None:
        args.iterations = max(1, round(327_680_000 / (args.batch_size * args.context_length)))
    if args.warmup is None:
        args.warmup = min(1000, args.iterations // 20)
    if args.min_lr is None:
        args.min_lr = args.lr * 0.1
    if not 0 <= args.warmup < args.iterations or not 0 <= args.min_lr <= args.lr:
        parser.error("Invalid warmup, iterations or LR range")
    if args.stop_after is not None and not 0 < args.stop_after <= args.iterations:
        parser.error("--stop-after must be within the training run")
    if args.precision == "auto":
        bf16 = torch.device(args.device).type == "cuda" and torch.cuda.is_bf16_supported()
        args.precision = "bf16" if bf16 else "fp32"
    return args


def open_tokens(path, vocab_size, context_length):
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    if len(tokens) <= context_length or tokens.max() >= vocab_size:
        raise ValueError(f"Insufficient data or out-of-vocabulary token in {path}")
    return tokens


def batch_loss(model, data, args, rng):
    inputs, targets = data_loading(data, args.batch_size, args.context_length, args.device, rng=rng)
    with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
        logits = model(inputs)
    return cross_entropy_loss(logits, targets)


@torch.no_grad()
def evaluate(model, data, args):
    # Compare the same validation windows each time without disturbing training samples.
    rng = np.random.default_rng(args.seed + 1)
    was_training = model.training
    model.eval()
    try:
        return torch.stack([batch_loss(model, data, args, rng) for _ in range(args.eval_batches)]).mean().item()
    finally:
        model.train(was_training)


def train(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    log = out / "metrics.csv"
    if not args.resume and (log.exists() or latest.exists() or (out / "best.pt").exists()):
        raise FileExistsError(f"{out} already has a run. Use --resume or choose a different --out-dir.")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vocab, merges = load_tokenizer_yaml(args.tokenizer)
    if EOS.encode() not in vocab.values() or set(vocab) != set(range(len(vocab))):
        raise ValueError("Expected a contiguous vocabulary with <|endoftext|>")
    train_data = open_tokens(args.train_data, len(vocab), args.context_length)
    valid_data = open_tokens(args.valid_data, len(vocab), args.context_length)
    model_config = dict(
        vocab_size=len(vocab),
        context_length=args.context_length,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        theta=args.theta,
        d_ff=args.d_ff,
    )
    model = TransformerLM(**model_config, device=args.device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=args.betas, eps=args.eps)
    metadata = dict(model_config=model_config, vocab=vocab, merges=merges, elapsed=0.0, best_loss=float("inf"))
    first = 0
    if args.resume:
        first = load_checkpoint(latest, model, optimizer, metadata=metadata)
        if (metadata["vocab"], metadata["merges"], metadata["model_config"]) != (vocab, merges, model_config):
            raise ValueError("Checkpoint, tokenizer or model configuration changed")
        rng.bit_generator.state = metadata["rng"]
        # Drop metrics after the last complete checkpoint if a run was interrupted.
        rows = log.read_text(encoding="utf-8").splitlines()
        kept = [rows[0]]
        for row in rows[1:]:
            if not row or int(row.split(",")[0]) > first:
                break
            kept.append(row)
        if len(kept) != len(rows):
            log.write_text("\n".join(kept) + "\n", encoding="utf-8")
    else:
        (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
        log.write_text("step,tokens,seconds,lr,train_loss,valid_loss,perplexity,grad_norm\n", encoding="utf-8")

    def checkpoint(name, step):
        metadata.update(elapsed=previous_time + perf_counter() - start, rng=rng.bit_generator.state)
        tmp = out / f"{name}.tmp"
        save_checkpoint(model, optimizer, step, tmp, metadata=metadata)
        tmp.replace(out / name)

    stop = args.stop_after or args.iterations
    tokens_per_step = args.batch_size * args.context_length
    previous_time = metadata["elapsed"]
    start = perf_counter()
    print(
        f"{args.device} {args.precision} | {sum(p.numel() for p in model.parameters()):,} parameters | "
        f"steps {first} -> {stop} / {args.iterations} | {tokens_per_step:,} tokens/step",
        flush=True,
    )
    total_loss = torch.zeros((), device=args.device)
    last_log = first
    model.train()
    for step in range(first + 1, stop + 1):
        lr = lr_schedule(step, args.lr, args.min_lr, args.warmup, args.iterations)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, train_data, args, rng)
        loss.backward()
        norm = gradient_clipping(model.parameters(), args.grad_clip)
        optimizer.step()
        total_loss += loss.detach()

        do_eval = step % args.eval_every == 0 or step == stop
        do_save = step % args.save_every == 0 or step == stop
        if step == 1 or step % args.log_every == 0 or do_eval or do_save:
            train_loss = total_loss.item() / (step - last_log)
            total_loss.zero_()
            last_log = step
            val = evaluate(model, valid_data, args) if do_eval else None
            if not math.isfinite(train_loss) or not math.isfinite(norm.item()) or (do_eval and not math.isfinite(val)):
                raise FloatingPointError(f"Non-finite value at step {step}, check the learning rate")
            seconds = previous_time + perf_counter() - start
            ppl = math.exp(val) if do_eval else None
            with log.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([step, step * tokens_per_step, seconds, lr, train_loss, val, ppl, norm.item()])
            summary = f"step {step:5d} | {seconds:.1f}s | lr {lr:.6g} | train {train_loss:.4f}"
            if do_eval:
                summary += f" | valid {val:.4f} | perplexity {ppl:.3f}"
            print(summary, flush=True)
            if do_eval and val < metadata["best_loss"]:
                metadata["best_loss"] = val
                checkpoint("best.pt", step)
            if do_save:
                checkpoint("latest.pt", step)


if __name__ == "__main__":
    train(parse_args())
