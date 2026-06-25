from __future__ import annotations

from pathlib import Path

import numpy as np

from data import CharTokenizer, PairBatchLoader, read_lcqmc
from model import EncoderConfig, NumpyTransformerEncoder, cosine_similarity


DATA_DIR = Path(__file__).resolve().parents[1] / "LCQMC"


def print_array_summary(name: str, array: np.ndarray) -> None:
    print(f"{name}:")
    print(f"  shape: {array.shape}")
    print(f"  dtype: {array.dtype}")
    print(f"  min/max: {array.min():.6f} / {array.max():.6f}")
    print()


def main() -> None:
    train_path = DATA_DIR / "train.tsv"
    samples = read_lcqmc(train_path, limit=1000)
    tokenizer = CharTokenizer.build(samples)

    max_len = 24
    loader = PairBatchLoader(
        samples=samples[:4],
        tokenizer=tokenizer,
        batch_size=4,
        max_len=max_len,
        shuffle=False,
    )
    batch = next(iter(loader))

    config = EncoderConfig(
        vocab_size=len(tokenizer),
        max_len=max_len,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=1,
        seed=123,
    )
    encoder = NumpyTransformerEncoder(config)

    trace_a = encoder.forward(batch.ids_a, batch.mask_a)
    trace_b = encoder.forward(batch.ids_b, batch.mask_b)
    similarities = cosine_similarity(trace_a.sentence_vectors, trace_b.sentence_vectors)

    print("=== NumPy Transformer encoder forward check ===")
    print(f"batch size: {batch.ids_a.shape[0]}")
    print(f"sequence length: {batch.ids_a.shape[1]}")
    print(f"vocab size: {len(tokenizer)}")
    print(f"d_model: {config.d_model}")
    print(f"num_heads: {config.num_heads}")
    print(f"head_dim: {config.d_model // config.num_heads}")
    print()

    print("Input:")
    print_array_summary("ids_a", batch.ids_a)
    print_array_summary("mask_a", batch.mask_a)

    print("Embedding step:")
    print_array_summary("token_vectors", trace_a.token_vectors)
    print_array_summary("position_vectors", trace_a.position_vectors)
    print_array_summary("x_after_embedding", trace_a.x_after_embedding)

    print("Encoder layer 0:")
    print_array_summary("attention_scores", trace_a.attention_scores[0])
    print_array_summary("attention_weights", trace_a.attention_weights[0])
    print_array_summary("token_outputs", trace_a.token_outputs)

    print("Sentence vector and similarity:")
    print_array_summary("sentence_vectors_a", trace_a.sentence_vectors)
    print_array_summary("sentence_vectors_b", trace_b.sentence_vectors)

    print("First sample attention, head 0:")
    print("rows are query positions, columns are key positions")
    print(np.round(trace_a.attention_weights[0][0, 0, :8, :8], 3))
    print()

    for row in range(len(batch.labels)):
        print(f"sample {row}")
        print(f"text_a: {batch.text_a[row]}")
        print(f"text_b: {batch.text_b[row]}")
        print(f"label: {int(batch.labels[row])}")
        print(f"cosine similarity from random encoder: {similarities[row]:.6f}")
        print()

    print("Data flow now:")
    print("ids -> token vectors + position vectors -> self-attention -> feed-forward")
    print("-> contextual token vectors -> masked mean pooling -> sentence vector")


if __name__ == "__main__":
    main()
