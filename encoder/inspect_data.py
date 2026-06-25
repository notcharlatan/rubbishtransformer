from __future__ import annotations

from pathlib import Path

from data import CharTokenizer, PairBatchLoader, read_lcqmc


DATA_DIR = Path(__file__).resolve().parents[1] / "LCQMC"


def main() -> None:
    train_path = DATA_DIR / "train.tsv"
    samples = read_lcqmc(train_path, limit=1000)
    tokenizer = CharTokenizer.build(samples)
    loader = PairBatchLoader(
        samples=samples[:8],
        tokenizer=tokenizer,
        batch_size=4,
        max_len=24,
        shuffle=False,
    )
    batch = next(iter(loader))

    print("=== LCQMC first-stage data check ===")
    print(f"samples used to build vocab: {len(samples)}")
    print(f"vocab size: {len(tokenizer)}")
    print(f"batch ids_a shape: {batch.ids_a.shape}")
    print(f"batch mask_a shape: {batch.mask_a.shape}")
    print(f"batch ids_b shape: {batch.ids_b.shape}")
    print(f"labels shape: {batch.labels.shape}")
    print()

    for row in range(len(batch.labels)):
        print(f"sample {row}")
        print(f"text_a: {batch.text_a[row]}")
        print(f"text_b: {batch.text_b[row]}")
        print(f"label: {int(batch.labels[row])}")
        print(f"ids_a:  {batch.ids_a[row].tolist()}")
        print(f"mask_a: {batch.mask_a[row].astype(int).tolist()}")
        print(f"decode ids_a: {tokenizer.decode(batch.ids_a[row])}")
        print()

    print("Data flow:")
    print("raw text -> character ids -> padding -> mask -> encoder input matrix")
    print("For retrieval later:")
    print("sentence A ids -> encoder -> vector A")
    print("sentence B ids -> same encoder -> vector B")
    print("vector A and vector B -> cosine similarity -> train with LCQMC label")


if __name__ == "__main__":
    main()
