from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int
    max_len: int
    d_model: int = 32
    num_heads: int = 4
    d_ff: int = 64
    num_layers: int = 1
    seed: int = 123

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")


@dataclass
class EncoderLayerWeights:
    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray
    w_1: np.ndarray
    b_1: np.ndarray
    w_2: np.ndarray
    b_2: np.ndarray
    norm1_gamma: np.ndarray
    norm1_beta: np.ndarray
    norm2_gamma: np.ndarray
    norm2_beta: np.ndarray


@dataclass
class EncoderWeights:
    token_embedding: np.ndarray
    position_embedding: np.ndarray
    layers: list[EncoderLayerWeights]


@dataclass
class EncoderForwardTrace:
    token_vectors: np.ndarray
    position_vectors: np.ndarray
    x_after_embedding: np.ndarray
    attention_scores: list[np.ndarray]
    attention_weights: list[np.ndarray]
    token_outputs: np.ndarray
    sentence_vectors: np.ndarray


def init_encoder_weights(config: EncoderConfig) -> EncoderWeights:
    rng = np.random.default_rng(config.seed)

    def normal(shape: tuple[int, ...], scale: float = 0.02) -> np.ndarray:
        return rng.normal(loc=0.0, scale=scale, size=shape).astype(np.float32) #正态分布均值loc=0，标准差=scale

    layers = []
    for _ in range(config.num_layers):
        layers.append(
            EncoderLayerWeights(
                w_q=normal((config.d_model, config.d_model)),
                w_k=normal((config.d_model, config.d_model)),
                w_v=normal((config.d_model, config.d_model)),
                w_o=normal((config.d_model, config.d_model)),
                w_1=normal((config.d_model, config.d_ff)),
                b_1=np.zeros((config.d_ff,), dtype=np.float32),
                w_2=normal((config.d_ff, config.d_model)),
                b_2=np.zeros((config.d_model,), dtype=np.float32),
                norm1_gamma=np.ones((config.d_model,), dtype=np.float32),
                norm1_beta=np.zeros((config.d_model,), dtype=np.float32),
                norm2_gamma=np.ones((config.d_model,), dtype=np.float32),
                norm2_beta=np.zeros((config.d_model,), dtype=np.float32),
            )
        )

    return EncoderWeights(
        token_embedding=normal((config.vocab_size, config.d_model)),
        position_embedding=normal((config.max_len, config.d_model)),
        layers=layers,
    )


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=axis, keepdims=True)).astype(np.float32)


def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normalized = (x - mean) / np.sqrt(var + eps)
    return normalized * gamma + beta


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def split_heads(x: np.ndarray, num_heads: int) -> np.ndarray:
    batch_size, seq_len, d_model = x.shape
    head_dim = d_model // num_heads
    x = x.reshape(batch_size, seq_len, num_heads, head_dim)
    return x.transpose(0, 2, 1, 3)


def combine_heads(x: np.ndarray) -> np.ndarray:
    batch_size, num_heads, seq_len, head_dim = x.shape
    x = x.transpose(0, 2, 1, 3)
    return x.reshape(batch_size, seq_len, num_heads * head_dim)


def masked_self_attention(
    x: np.ndarray,
    mask: np.ndarray,
    layer: EncoderLayerWeights,
    num_heads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = split_heads(x @ layer.w_q, num_heads)
    k = split_heads(x @ layer.w_k, num_heads)
    v = split_heads(x @ layer.w_v, num_heads)

    head_dim = q.shape[-1]
    scores = (q @ k.transpose(0, 1, 3, 2)) / np.float32(np.sqrt(head_dim))

    key_mask = mask[:, None, None, :]
    scores = np.where(key_mask > 0, scores, -1e9)
    attention_weights = softmax(scores, axis=-1)

    context = attention_weights @ v
    merged = combine_heads(context)
    output = merged @ layer.w_o
    return output, scores, attention_weights


def feed_forward(x: np.ndarray, layer: EncoderLayerWeights) -> np.ndarray:
    hidden = relu(x @ layer.w_1 + layer.b_1)
    return hidden @ layer.w_2 + layer.b_2


def masked_mean_pool(token_outputs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mask_3d = mask[..., None]
    summed = np.sum(token_outputs * mask_3d, axis=1)
    counts = np.maximum(np.sum(mask_3d, axis=1), 1.0)
    return summed / counts


class NumpyTransformerEncoder:
    def __init__(self, config: EncoderConfig, weights: EncoderWeights | None = None):
        self.config = config
        self.weights = weights if weights is not None else init_encoder_weights(config)

    def forward(self, ids: np.ndarray, mask: np.ndarray) -> EncoderForwardTrace:
        batch_size, seq_len = ids.shape
        if seq_len > self.config.max_len:
            raise ValueError("input sequence length exceeds config.max_len")

        positions = np.arange(seq_len)
        token_vectors = self.weights.token_embedding[ids]
        position_vectors = self.weights.position_embedding[positions][None, :, :]
        x = (token_vectors + position_vectors) * mask[..., None]

        attention_scores = []
        attention_weights = []
        for layer in self.weights.layers:
            attention_output, scores, weights = masked_self_attention(
                x=x,
                mask=mask,
                layer=layer,
                num_heads=self.config.num_heads,
            )
            x = layer_norm(x + attention_output, layer.norm1_gamma, layer.norm1_beta)
            x = x * mask[..., None]

            ff_output = feed_forward(x, layer)
            x = layer_norm(x + ff_output, layer.norm2_gamma, layer.norm2_beta)
            x = x * mask[..., None]

            attention_scores.append(scores)
            attention_weights.append(weights)

        sentence_vectors = masked_mean_pool(x, mask)
        return EncoderForwardTrace(
            token_vectors=token_vectors,
            position_vectors=position_vectors,
            x_after_embedding=(token_vectors + position_vectors) * mask[..., None],
            attention_scores=attention_scores,
            attention_weights=attention_weights,
            token_outputs=x,
            sentence_vectors=sentence_vectors,
        )


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    numerator = np.sum(a * b, axis=-1)
    a_norm = np.sqrt(np.sum(a * a, axis=-1))
    b_norm = np.sqrt(np.sum(b * b, axis=-1))
    return numerator / np.maximum(a_norm * b_norm, eps)
