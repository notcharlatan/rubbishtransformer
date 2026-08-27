from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EmbeddingBaselineConfig:
    vocab_size: int
    d_model: int = 64
    seed: int = 123
    logit_scale: float = 10.0


@dataclass
class EmbeddingForwardCache:
    ids: np.ndarray
    mask: np.ndarray
    mean_vectors: np.ndarray
    sentence_vectors: np.ndarray
    counts: np.ndarray
    norms: np.ndarray


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def binary_cross_entropy_with_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(np.float32)
    # Stable form of: -y * log(sigmoid(x)) - (1-y) * log(1-sigmoid(x)).
    loss = np.maximum(logits, 0.0) - logits * labels + np.log1p(np.exp(-np.abs(logits)))
    return float(np.mean(loss))


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    norms = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    safe_norms = np.maximum(norms, eps)
    return x / safe_norms, safe_norms


class EmbeddingSentenceEncoder:
    """Small trainable sentence encoder.

    This baseline intentionally skips self-attention. A sentence vector is the
    normalized mean of its character embeddings. It is simple enough for manual
    gradient descent and still demonstrates the training/retrieval loop.
    """

    def __init__(
        self,
        config: EmbeddingBaselineConfig,
        embedding: np.ndarray | None = None,
    ):
        self.config = config
        if embedding is None:
            rng = np.random.default_rng(config.seed)
            embedding = rng.normal(
                loc=0.0,
                scale=0.02,
                size=(config.vocab_size, config.d_model),
            ).astype(np.float32)
            embedding[0] = 0.0
        self.embedding = embedding.astype(np.float32)

    def encode_batch(self, ids: np.ndarray, mask: np.ndarray) -> EmbeddingForwardCache:
        token_vectors = self.embedding[ids]
        mask_3d = mask[..., None].astype(np.float32)
        counts = np.maximum(np.sum(mask_3d, axis=1), 1.0)
        mean_vectors = np.sum(token_vectors * mask_3d, axis=1) / counts
        sentence_vectors, norms = l2_normalize(mean_vectors)
        return EmbeddingForwardCache(
            ids=ids,
            mask=mask.astype(np.float32),
            mean_vectors=mean_vectors,
            sentence_vectors=sentence_vectors,
            counts=counts,
            norms=norms,
        )

    def predict_logits(
        self,
        ids_a: np.ndarray,
        mask_a: np.ndarray,
        ids_b: np.ndarray,
        mask_b: np.ndarray,
    ) -> tuple[np.ndarray, EmbeddingForwardCache, EmbeddingForwardCache]:
        cache_a = self.encode_batch(ids_a, mask_a)
        cache_b = self.encode_batch(ids_b, mask_b)
        cosine = np.sum(cache_a.sentence_vectors * cache_b.sentence_vectors, axis=-1)
        logits = self.config.logit_scale * cosine
        return logits.astype(np.float32), cache_a, cache_b

    def train_step(
        self,
        ids_a: np.ndarray,
        mask_a: np.ndarray,
        ids_b: np.ndarray,
        mask_b: np.ndarray,
        labels: np.ndarray,
        learning_rate: float,
    ) -> tuple[float, float]:
        logits, cache_a, cache_b = self.predict_logits(ids_a, mask_a, ids_b, mask_b)
        labels = labels.astype(np.float32)
        loss = binary_cross_entropy_with_logits(logits, labels)
        probs = sigmoid(logits)
        accuracy = float(np.mean((probs >= 0.5) == (labels >= 0.5)))


        batch_size = max(1, labels.shape[0])
        dlogits = (probs - labels) / batch_size
        dcosine = dlogits[:, None] * self.config.logit_scale

        grad_sentence_a = dcosine * cache_b.sentence_vectors
        grad_sentence_b = dcosine * cache_a.sentence_vectors

        grad_mean_a = grad_through_l2_normalize(
            grad_sentence_a,
            cache_a.sentence_vectors,
            cache_a.norms,
        )
        grad_mean_b = grad_through_l2_normalize(
            grad_sentence_b,
            cache_b.sentence_vectors,
            cache_b.norms,
        )

        grad_embedding = np.zeros_like(self.embedding)
        accumulate_mean_pool_grad(grad_embedding, cache_a, grad_mean_a)
        accumulate_mean_pool_grad(grad_embedding, cache_b, grad_mean_b)

        self.embedding -= learning_rate * grad_embedding
        self.embedding[0] = 0.0
        return loss, accuracy

    def save(self, path: str | Path, token_to_id: dict[str, int]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "d_model": self.config.d_model,
            "seed": self.config.seed,
            "logit_scale": self.config.logit_scale,
            "token_to_id": token_to_id,
        }
        np.savez_compressed(
            path,
            embedding=self.embedding,
            metadata=np.array(json.dumps(metadata, ensure_ascii=False)),
        )

    @classmethod
    def load(cls, path: str | Path) -> tuple["EmbeddingSentenceEncoder", dict[str, int]]:
        data = np.load(Path(path), allow_pickle=False)
        embedding = data["embedding"].astype(np.float32)
        metadata = json.loads(str(data["metadata"]))
        token_to_id = {str(token): int(idx) for token, idx in metadata["token_to_id"].items()}
        config = EmbeddingBaselineConfig(
            vocab_size=embedding.shape[0],
            d_model=int(metadata["d_model"]),
            seed=int(metadata["seed"]),
            logit_scale=float(metadata["logit_scale"]),
        )
        return cls(config=config, embedding=embedding), token_to_id


def grad_through_l2_normalize(
    grad_normalized: np.ndarray,
    normalized: np.ndarray,
    norms: np.ndarray,
) -> np.ndarray:
    dot = np.sum(grad_normalized * normalized, axis=-1, keepdims=True)
    return (grad_normalized - normalized * dot) / norms


def accumulate_mean_pool_grad(
    grad_embedding: np.ndarray,
    cache: EmbeddingForwardCache,
    grad_mean: np.ndarray,
) -> None:
    batch_size, seq_len = cache.ids.shape
    for row in range(batch_size):
        token_grad = grad_mean[row] / cache.counts[row, 0]
        for col in range(seq_len):
            if cache.mask[row, col] > 0:
                token_id = int(cache.ids[row, col])
                grad_embedding[token_id] += token_grad
