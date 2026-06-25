from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data import CharTokenizer, read_lcqmc, pad_sequences
from embedding_baseline import EmbeddingSentenceEncoder
from train_embedding_baseline import DATA_DIR, DEFAULT_MODEL_PATH


def build_candidate_sentences(limit: int) -> list[str]:
    samples = read_lcqmc(DATA_DIR / "train.tsv", limit=limit)
    candidates = []
    seen = set()
    for sample in samples:
        for text in (sample.text_a, sample.text_b):
            if text not in seen:
                seen.add(text)
                candidates.append(text)
    return candidates


def encode_texts(
    model: EmbeddingSentenceEncoder,
    tokenizer: CharTokenizer,
    texts: list[str],
    max_len: int,
    batch_size: int,
) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = [tokenizer.encode(text, max_len) for text in batch_texts]
        ids, mask = pad_sequences(encoded, tokenizer.pad_id, max_len)
        vectors.append(model.encode_batch(ids, mask).sentence_vectors)
    return np.vstack(vectors).astype(np.float32)


def search(
    query: str,
    model: EmbeddingSentenceEncoder,
    tokenizer: CharTokenizer,
    candidate_texts: list[str],
    candidate_vectors: np.ndarray,
    max_len: int,
    top_k: int,
) -> list[tuple[float, str]]:
    ids, mask = pad_sequences([tokenizer.encode(query, max_len)], tokenizer.pad_id, max_len)
    query_vector = model.encode_batch(ids, mask).sentence_vectors[0]
    scores = candidate_vectors @ query_vector
    top_indices = np.argsort(-scores)[:top_k]
    return [(float(scores[idx]), candidate_texts[idx]) for idx in top_indices]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search similar sentences with the tiny embedding baseline.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--candidate-limit", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(f"model not found: {args.model_path}")

    model, token_to_id = EmbeddingSentenceEncoder.load(args.model_path)
    tokenizer = CharTokenizer(token_to_id)
    candidates = build_candidate_sentences(args.candidate_limit)
    candidate_vectors = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=candidates,
        max_len=args.max_len,
        batch_size=args.batch_size,
    )

    print("=== Similar sentence search demo ===")
    print(f"model: {args.model_path}")
    print(f"candidate sentences: {len(candidates)}")
    print("Type an empty line to quit.")
    print()

    if args.query:
        queries = [args.query]
    else:
        queries = []
        while True:
            query = input("query> ").strip()
            if not query:
                break
            queries.append(query)

    for query in queries:
        print(f"query: {query}")
        results = search(
            query=query,
            model=model,
            tokenizer=tokenizer,
            candidate_texts=candidates,
            candidate_vectors=candidate_vectors,
            max_len=args.max_len,
            top_k=args.top_k,
        )
        for rank, (score, text) in enumerate(results, start=1):
            print(f"{rank}. score={score:.4f}  {text}")
        print()


if __name__ == "__main__":
    main()
