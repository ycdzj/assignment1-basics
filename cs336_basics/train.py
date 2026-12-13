import argparse
import time

import numpy as np
import torch

from cs336_basics.checkpoint import save_checkpoint
from cs336_basics.data import get_batch
from cs336_basics.loss import cross_entropy
from cs336_basics.optimizer import AdamW, clip_gradients, cosine_lr
from cs336_basics.transformer_lm import TransformerLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Transformer LM")
    parser.add_argument("--train-path", type=str, required=True)
    parser.add_argument("--valid-path", type=str, required=True)
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-iters", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--cosine-iters", type=int, default=1000)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--checkpoint-path", type=str, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--eval-interval", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=1)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


@torch.no_grad()
def evaluate(model: TransformerLM, data: np.ndarray, args: argparse.Namespace) -> float:
    model.eval()
    total = 0
    for _ in range(args.eval_batches):
        x, y = get_batch(data, args.batch_size, args.context_length, args.device)
        total += cross_entropy(model(x), y).item()
    model.train()
    return total / args.eval_batches


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    train = np.load(args.train_path, mmap_mode="r")
    valid = np.load(args.valid_path, mmap_mode="r")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=tuple(args.betas),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    start = time.time()
    for it in range(args.max_iters):
        x, y = get_batch(train, args.batch_size, args.context_length, args.device)
        loss = cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        clip_gradients(model.parameters(), args.max_grad_norm)
        for group in optimizer.param_groups:
            group["lr"] = cosine_lr(
                it,
                args.lr,
                args.min_lr,
                args.warmup_iters,
                args.cosine_iters,
            )
        optimizer.step()

        if args.log_interval and it % args.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start
            print(
                f"it {it} loss {loss.item():.4f} lr {lr:.3e} " f"elapsed {elapsed:.1f}s"
            )

        if args.eval_interval and it % args.eval_interval == 0:
            print(f"it {it} valid loss {evaluate(model, valid, args):.4f}")

        if (
            args.checkpoint_path
            and args.checkpoint_interval
            and (it + 1) % args.checkpoint_interval == 0
        ):
            save_checkpoint(model, optimizer, it + 1, out=args.checkpoint_path)

    if args.save_path:
        save_checkpoint(model, optimizer, args.max_iters, out=args.save_path)


if __name__ == "__main__":
    main()
