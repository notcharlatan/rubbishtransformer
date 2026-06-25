from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from data import CharTokenizer, PairBatchLoader, read_lcqmc
from embedding_baseline import (
    EmbeddingBaselineConfig,
    EmbeddingSentenceEncoder,
    binary_cross_entropy_with_logits,
    sigmoid,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "LCQMC"
MODEL_DIR = Path(__file__).resolve().parent / "checkpoints"
DEFAULT_MODEL_PATH = MODEL_DIR / "embedding_baseline.npz"


def evaluate(
    model: EmbeddingSentenceEncoder,
    samples,
    tokenizer: CharTokenizer,
    batch_size: int,
    max_len: int,
    limit: int,
) -> tuple[float, float]:
    eval_samples = samples[:limit]
    loader = PairBatchLoader(
        samples=eval_samples,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_len=max_len,
        shuffle=False,
    )

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for batch in loader:
        logits, _, _ = model.predict_logits(batch.ids_a, batch.mask_a, batch.ids_b, batch.mask_b)
        probs = sigmoid(logits)
        loss = binary_cross_entropy_with_logits(logits, batch.labels)
        total_loss += loss * len(batch.labels)
        total_correct += int(np.sum((probs >= 0.5) == (batch.labels >= 0.5)))
        total_count += len(batch.labels)

    return total_loss / max(1, total_count), total_correct / max(1, total_count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny NumPy sentence embedding baseline.")
    parser.add_argument("--train-limit", type=int, default=5000)
    parser.add_argument("--dev-limit", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--max-vocab-size", type=int, default=4000)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_samples = read_lcqmc(DATA_DIR / "train.tsv", limit=args.train_limit)
    dev_samples = read_lcqmc(DATA_DIR / "dev.csv", limit=args.dev_limit)
    tokenizer = CharTokenizer.build(
        train_samples,
        min_freq=1,
        max_vocab_size=args.max_vocab_size,
    )
    config = EmbeddingBaselineConfig(
        vocab_size=len(tokenizer),
        d_model=args.d_model,
        seed=123,
        logit_scale=10.0,
    )
    model = EmbeddingSentenceEncoder(config)

    print("=== Train embedding baseline ===")
    print(f"train samples: {len(train_samples)}")
    print(f"dev samples: {len(dev_samples)}")
    print(f"vocab size: {len(tokenizer)}")
    print(f"d_model: {args.d_model}")
    print(f"batch size: {args.batch_size}")
    print(f"max_len: {args.max_len}")
    print(f"learning rate: {args.learning_rate}")
    print()

    for epoch in range(1, args.epochs + 1):
        started_at = time.time()
        loader = PairBatchLoader(
            samples=train_samples,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            max_len=args.max_len,
            shuffle=True,
            seed=42 + epoch,
        )

        running_loss = 0.0
        running_acc = 0.0
        step = 0
        for step, batch in enumerate(loader, start=1):
            loss, acc = model.train_step(
                batch.ids_a,
                batch.mask_a,
                batch.ids_b,
                batch.mask_b,
                batch.labels,
                learning_rate=args.learning_rate,
            )
            running_loss += loss
            running_acc += acc

            if step % 50 == 0:
                print(
                    f"epoch {epoch} step {step}: "
                    f"loss={running_loss / step:.4f}, acc={running_acc / step:.4f}"
                )

        train_loss = running_loss / max(1, step)
        train_acc = running_acc / max(1, step)
        dev_loss, dev_acc = evaluate(
            model=model,
            samples=dev_samples,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            max_len=args.max_len,
            limit=args.dev_limit,
        )
        elapsed = time.time() - started_at
        print(
            f"epoch {epoch} done in {elapsed:.1f}s: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"dev_loss={dev_loss:.4f}, dev_acc={dev_acc:.4f}"
        )
        print()

    model.save(args.model_path, tokenizer.token_to_id)
    print(f"saved model: {args.model_path}")


if __name__ == "__main__":
    main()
