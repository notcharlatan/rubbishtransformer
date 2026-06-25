from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"


@dataclass(frozen=True)
class SentencePair:
    text_a: str
    text_b: str
    label: int


class CharTokenizer:
    """A tiny Chinese character tokenizer.

    The encoder will not see raw text. It sees integer token ids. This class is
    the boundary between human text and model input.
    """

    def __init__(self, token_to_id: dict[str, int]):
        self.token_to_id = token_to_id
        self.id_to_token = {idx: token for token, idx in token_to_id.items()}
        self.pad_id = token_to_id[PAD_TOKEN]
        self.unk_id = token_to_id[UNK_TOKEN]

    @classmethod
    def build(
        cls,
        samples: list[SentencePair],
        min_freq: int = 1,
        max_vocab_size: int | None = None,
    ) -> "CharTokenizer":
        counts: dict[str, int] = {}
        for sample in samples:
            for text in (sample.text_a, sample.text_b):
                for char in text:
                    counts[char] = counts.get(char, 0) + 1

        chars = [
            char
            for char, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            if count >= min_freq
        ]
        if max_vocab_size is not None:
            # Reserve two ids for PAD and UNK.
            chars = chars[: max(0, max_vocab_size - 2)]

        token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for char in chars:
            token_to_id[char] = len(token_to_id)
        return cls(token_to_id)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.token_to_id.get(char, self.unk_id) for char in text[:max_len]]
        return ids

    def decode(self, ids: list[int] | np.ndarray) -> str:
        chars = []
        for idx in ids:
            token = self.id_to_token.get(int(idx), UNK_TOKEN)
            if token != PAD_TOKEN:
                chars.append(token)
        return "".join(chars)

    def __len__(self) -> int:
        return len(self.token_to_id)


def read_lcqmc(path: str | Path, limit: int | None = None) -> list[SentencePair]:
    """Read LCQMC files.

    The local files use tab-separated rows even when the filename ends in .csv.
    Each row is: sentence_a, sentence_b, label.
    """

    samples: list[SentencePair] = []
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        for row in reader:
            if len(row) != 3:
                continue
            text_a, text_b, raw_label = row
            try:
                label = int(raw_label)
            except ValueError:
                continue
            samples.append(SentencePair(text_a=text_a, text_b=text_b, label=label))
            if limit is not None and len(samples) >= limit:
                break
    return samples


def pad_sequences(
    sequences: list[list[int]],
    pad_id: int,
    max_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert variable-length token id lists into a dense batch matrix.

    ids shape:  [batch_size, sequence_length]
    mask shape: [batch_size, sequence_length], 1 for real tokens and 0 for PAD.
    """

    if max_len is None:
        max_len = max((len(seq) for seq in sequences), default=0)

    ids = np.full((len(sequences), max_len), pad_id, dtype=np.int64)
    mask = np.zeros((len(sequences), max_len), dtype=np.float32)
    for row, seq in enumerate(sequences):
        length = min(len(seq), max_len)
        if length == 0:
            continue
        ids[row, :length] = seq[:length]
        mask[row, :length] = 1.0
    return ids, mask


@dataclass
class PairBatch:
    ids_a: np.ndarray
    mask_a: np.ndarray
    ids_b: np.ndarray
    mask_b: np.ndarray
    labels: np.ndarray
    text_a: list[str]
    text_b: list[str]


class PairBatchLoader:
    """Create mini-batches for a bi-encoder.

    In the final encoder data flow, sentence A and sentence B pass through the
    same encoder separately. Their resulting sentence vectors are compared with
    cosine similarity.
    """

    def __init__(
        self,
        samples: list[SentencePair],
        tokenizer: CharTokenizer,
        batch_size: int,
        max_len: int,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_len = max_len
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __iter__(self) -> Iterator[PairBatch]:
        indices = list(range(len(self.samples)))
        if self.shuffle:
            self.rng.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            batch_samples = [self.samples[idx] for idx in batch_indices]

            encoded_a = [self.tokenizer.encode(sample.text_a, self.max_len) for sample in batch_samples]
            encoded_b = [self.tokenizer.encode(sample.text_b, self.max_len) for sample in batch_samples]

            ids_a, mask_a = pad_sequences(encoded_a, self.tokenizer.pad_id, self.max_len)
            ids_b, mask_b = pad_sequences(encoded_b, self.tokenizer.pad_id, self.max_len)
            labels = np.array([sample.label for sample in batch_samples], dtype=np.float32)

            yield PairBatch(
                ids_a=ids_a,
                mask_a=mask_a,
                ids_b=ids_b,
                mask_b=mask_b,
                labels=labels,
                text_a=[sample.text_a for sample in batch_samples],
                text_b=[sample.text_b for sample in batch_samples],
            )
